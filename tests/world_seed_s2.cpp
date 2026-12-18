#include "bike_physics.hpp"
#include "flight_aero.hpp"
#include "human_physics.hpp"
#include "planet_ecosystem.hpp"
#include "planet_flight_feel.hpp"
#include "planet_ocean.hpp"
#include "planet_runner.hpp"
#include "world_seed_json.hpp"
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>

using namespace planet;
namespace {
void check(bool pass, const char *message) {
  if (!pass)
    throw std::runtime_error(message);
}

void verifyHeroBitExact(const Geography &geo) {
  // Binary32 samples from the pre-WorldSeed Release executable (4f8c967);
  // desert fine elevation updated in Pass 8 for wind-scooped crescent dune tiers
  // (coarse atlas sample, jungle, mountain, and face5 stay bit-exact).
  constexpr uint32_t expected[][5]{{0xc0d9070c, 0x42824f50, 0x3f800000, 0, 0},
                                   {0x43b21d89, 0x4397cc15, 0, 0x3f800000, 0},
                                   {0x4514edfe, 0x45248b88, 0, 0, 0x3f800000},
                                   {0xc1b4ea70, 0xc201bb35, 0, 0, 0}};
  int i = 0;
  for (auto d : {jungleRegion(), desertRegion(), mountainRegion(),
                 cubeDirection(5, .23f, -.45f)}) {
    auto s = geo.sample(d);
    float actual[]{geo.ground(d), s.h, s.wet, s.dry, s.belt};
    check(std::memcmp(actual, expected[i++], sizeof(actual)) == 0,
          "Canonical hero terrain differs from bit-exact baseline");
  }
}

struct FlightMetrics {
  float diveSpeed = 0;
  float glideSink = 0;
};

FlightMetrics measureFlight() {
  RunnerWorld environment;
  environment.column = [](Axis, double) {
    GroundColumn c;
    c.solid = 0;
    c.water = -1e9;
    return c;
  };
  environment.breeze = 0;
  check(PlanetRunner::density(0) == world.seed.atmosphereDensity,
        "Runner sea-level atmospheric density mismatch");

  // Steep dive peak speed (terminal-velocity regime).
  PlanetRunner diver;
  diver.spawn(environment, {0, 0, 1}, {0, 1, 0}, 1000);
  cliff_flight::Input dive;
  dive.pitch = -1;
  float peak = 0;
  for (int i = 0; i < 3000 && diver.around.clearance > 250; ++i) {
    diver.step(dive, 0);
    peak = std::max(peak, diver.state.speed);
  }

  // Steady shallow glide sink rate (lift vs gravity equilibrium).
  PlanetRunner glider;
  glider.spawn(environment, {0, 0, 1}, {0, 1, 0}, 1000);
  cliff_flight::Input glide;
  glide.pitch = .1f;
  double startAlt = glider.around.altitude;
  int steps = 0;
  for (int i = 0; i < 600 && glider.around.clearance > 100; ++i) {
    glider.step(glide, 0);
    if (i == 200)
      startAlt = glider.around.altitude;
    if (i >= 200)
      ++steps;
  }
  const double elapsed = double(std::max(1, steps)) * double(cliff_flight::dt);
  const float sink = float((startAlt - glider.around.altitude) / elapsed);
  return {peak, sink};
}

float measureJump() {
  human_char::HumanState actor;
  human_char::HumanInput in;
  in.jumpPressed = true;
  const float dt = 1.f / actor.simulationHz;
  actor.step(dt, in);
  float apex = actor.position.y;
  for (int i = 0; i < 2400; ++i) {
    actor.step(dt, {});
    apex = std::max(apex, actor.position.y);
  }
  return apex;
}

float measureBikeLoad() {
  survey_bike::BikeState bike;
  for (int i = 0; i < 1000; ++i)
    bike.step(1.f / bike.simulationHz, {});
  float load = 0;
  for (const auto &wheel : bike.wheels)
    load += wheel.groundLoadN;
  return load;
}

} // namespace

int main(int argc, char **argv) {
  try {
    check(argc == 3, "Usage: world_seed_s2_test <selector> <relief.pgm>");
    const auto decoded = seed_io::selectManifest(argv[1]);
    const auto &s = decoded.seed;
    SelectedWorld::lock(s);

    // Locked manifest round-trip & hash check.
    const std::string lockedJson =
        seed_io::encodeLocked(s, decoded.outpostManifest);
    const auto roundTrip = seed_io::decodeManifest(lockedJson);
    check(roundTrip.locked, "Locked flag did not round-trip");
    check(roundTrip.contentHash == seed_io::contentHash(s),
          "Content hash did not round-trip");
    check(seed_io::encode(roundTrip.seed) == seed_io::encode(s),
          "Locked JSON encode/decode round-trip mismatch");

    massif::load(argv[2]);
    watershed::Terrain terrain;
    terrain.bake();
    Geography geo(terrain);

    const bool hero =
        seed_io::encode(s) == seed_io::encode(WorldSeed::canonical());
    if (hero)
      verifyHeroBitExact(geo);

    // Sample global ocean fraction, elevation, biome distribution, canopy density.
    field::Ecology eco;
    double ocean = 0, elevation = 0;
    double rainforest = 0, xeric = 0, canopySum = 0, treeHeightSum = 0;
    int landCount = 0;
    constexpr int count = 4096;
    for (int i = 0; i < count; ++i) {
      double z = 1. - 2. * (i + .5) / count;
      double r = std::sqrt(1. - z * z);
      double phi = i * 2.399963229728653;
      V3 dir{float(r * std::cos(phi)), float(r * std::sin(phi)), float(z)};
      auto p = geo.sample(dir);
      ocean += p.h < 0.f;
      elevation += p.h;
      if (p.h > 4.f) {
        ++landCount;
        field::vec3 pos{dir.x, dir.y, dir.z};
        auto soil = eco.evaluateSoil(pos, pos, p.h, .12f, 0.f, p.wet, p.dry,
                                     p.belt, -p.h);
        auto biome = eco.evaluateBiome(soil, p.h, .12f, -p.h, p.dry, .55f, .5f);
        rainforest += biome.rainforest;
        xeric += biome.xerophyte;
        float j = eco.forestJungle(p.wet, p.h, 0.f);
        float t = eco.forestTemperate(p.dry, p.belt, dir.y, 0.f);
        canopySum += eco.forestDensity(t, j, .55f, p.h);
        treeHeightSum += eco.forestTreeHeight(j, .55f, .7f, 0.f, false, 0);
      }
    }
    const double landDenom = double(std::max(1, landCount));

    // Ocean wave dispersion: phase speed c = omega / k = sqrt(g / k).
    const auto packet = ocean::Packet(2000.);
    const auto m = packet.modes[0];
    const double k = std::hypot(double(m.x), double(m.y));
    const double phaseSpeed = double(m.z) / k;
    const double expectedPhaseSpeed = std::sqrt(s.surfaceGravity / k);
    check(std::abs(phaseSpeed - expectedPhaseSpeed) < 1e-4,
          "Ocean wave phase speed does not follow sqrt(g/k)");
    ocean::SeaState seaState(geo);
    double swellEnergy = 0;
    for (int id = 0; id < 64; ++id)
      swellEnergy += seaState.gain(id, 2000.);
    swellEnergy /= 64.;

    // Audio / weather wind & storm intensity baseline at active storm eyewall.
    AirSampler sampler([&](V3 d) {
      auto p = geo.sample(d);
      return surfaceMoisture(p.h, p.wet, p.dry);
    });
    const V3 stormDir = stormDirection(2000., 0);
    const Air stormAir = sampler.at(stormDir, 200., 200., 2000.);
    const Air highAir = sampler.at(stormDir, 8000., 8000., 2000.);
    FlightFeel feel;
    const WindMix stormWind = feel.wind(stormAir);
    const V3 u10 = surfaceWind(stormDir, 2000.);
    const float windSpeed = std::sqrt(dot(u10, u10));

    // Placement & strata determinism fingerprint.
    uint64_t fingerprint = 0;
    field::SiteField sites;
    for (int i = 0; i < 64; ++i) {
      int face = i % 6, ring = i % 4, x = 728 + 31 * i, y = 405 + 19 * i;
      auto rock = sites.siteCell(face, ring, x, y);
      auto tree = runner_obstacles::bioSeedAt(x, y, face, ring);
      float h = geo.terrain.ground(rock.dir, 0.f).h;
      uint32_t bits;
      std::memcpy(&bits, &h, sizeof(bits));
      fingerprint =
          mixWorldBits(fingerprint ^ (uint64_t(rock.hash) << 32) ^ tree ^ bits);
    }

    const float jump = measureJump();
    const float load = measureBikeLoad();
    const auto flight = measureFlight();

    if (hero) {
      constexpr uint32_t baseline[]{0x3f8a96c3, 0x45159a3c, 0x4207ec12};
      const float actual[]{jump, load, flight.diveSpeed};
      check(std::memcmp(actual, baseline, sizeof(actual)) == 0,
            "Canonical hero physics differs from bit-exact baseline");
      // Updated in Desert Pass 8 for wind-scooped foreground crescent dune tiers.
      check(fingerprint == UINT64_C(14088000945414570253),
            "Canonical hero placement fingerprint differs from baseline");
    }

    std::cout << std::setprecision(12) << s.surfaceGravity << ' '
              << ocean / count << ' ' << elevation / count << ' '
              << rainforest / landDenom << ' ' << xeric / landDenom << ' '
              << canopySum / landDenom << ' ' << treeHeightSum / landDenom << ' '
              << phaseSpeed << ' ' << swellEnergy << ' '
              << flight.diveSpeed << ' ' << flight.glideSink << ' '
              << windSpeed << ' ' << stormWind.ambient << ' '
              << highAir.density << ' ' << world.erosionScale << ' '
              << world.reposeScale << ' ' << fingerprint << '\n';
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
