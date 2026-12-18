#include "bike_physics.hpp"
#include "human_physics.hpp"
#include "planet_ocean.hpp"
#include "planet_runner.hpp"
#include "world_seed_json.hpp"
#include <cstring>
#include <iomanip>
#include <iostream>

using namespace planet;
namespace {
void check(bool pass, const char *message) {
  if (!pass)
    throw std::runtime_error(message);
}
void heroSamples(const Geography &geo) {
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
          "Hero terrain differs from baseline");
  }
}
float jumpHeight() {
  human_char::HumanState actor;
  human_char::HumanInput in;
  in.jumpPressed = true;
  const float dt = 1.f / actor.simulationHz;
  actor.step(dt, in);
  float v = actor.velocity.y;
  actor.step(dt, {});
  check(std::abs((v - actor.velocity.y) / dt - world.gravity) < .001f,
        "Human fall acceleration");
  float apex = actor.position.y;
  // Long enough for the apex at the lowest supported gravity (0.5 m/s^2).
  for (int i = 0; i < 2400; ++i) {
    actor.step(dt, {});
    apex = std::max(apex, actor.position.y);
  }
  check(std::abs(apex - 4.65f * 4.65f / (2 * world.gravity)) < .03f,
        "Human jump apex");
  return apex;
}
float bikeLoad() {
  survey_bike::BikeState bike;
  for (int i = 0; i < 1000; ++i)
    bike.step(1.f / bike.simulationHz, {});
  float load = 0;
  for (const auto &wheel : bike.wheels)
    load += wheel.groundLoadN;
  check(std::abs(load / world.gravity - 244.f) < 1.f,
        "Suspension does not support world weight");
  // An airborne tick isolates aerodynamic forces from tyres and suspension.
  bike.reset({0, 100, 0});
  bike.velocity = {0, 0, 30};
  const float dt = 1.f / bike.simulationHz;
  bike.step(dt, {});
  const float pressure = world.seed.atmosphereDensity * 30.f * 30.f;
  check(bike.groundedWheels == 0 &&
            std::abs((30.f - bike.velocity.z) / dt - .62f * pressure / 244.f) < .001f &&
            std::abs(-bike.velocity.y / dt - world.gravity -
                     std::max(.15f * (pressure - 900.f), -.3f * 244.f * world.gravity) /
                         244.f) < .001f,
        "Airborne bike drag and downforce");
  return load;
}
float diveSpeed() {
  RunnerWorld environment;
  environment.column = [](Axis, double) {
    GroundColumn c;
    c.solid = 0;
    c.water = -1e9;
    return c;
  };
  environment.breeze = 0;
  check(PlanetRunner::density(0) == world.seed.atmosphereDensity,
        "Runner atmospheric density");
  PlanetRunner runner;
  runner.spawn(environment, {0, 0, 1}, {0, 1, 0}, 1000);
  cliff_flight::Input dive;
  dive.pitch = -1;
  float peak = 0;
  for (int i = 0; i < 3000 && runner.around.clearance > 250; ++i) {
    runner.step(dive, 0);
    peak = std::max(peak, runner.state.speed);
  }
  return peak;
}
} // namespace
int main(int argc, char **argv) {
  try {
    check(argc == 3, "Expected seed and relief map");
    const auto s = seed_io::select(argv[1]);
    SelectedWorld::lock(s);
    check(seed_io::encode(seed_io::decode(seed_io::encode(s))) ==
              seed_io::encode(s),
          "JSON round trip");
    massif::load(argv[2]);
    watershed::Terrain terrain;
    terrain.bake();
    Geography geo(terrain);
    const bool hero = seed_io::encode(s) == seed_io::encode(WorldSeed::canonical());
    if (hero)
      heroSamples(geo);
    double wet = 0, dry = 0, water = 0, elevation = 0;
    constexpr int count = 8192;
    for (int i = 0; i < count; ++i) {
      double z = 1 - 2. * (i + .5) / count, r = std::sqrt(1 - z * z),
             phi = i * 2.399963229728653;
      auto p = geo.sample(
          {float(r * std::cos(phi)), float(r * std::sin(phi)), float(z)});
      water += p.h < 0;
      wet += p.wet;
      dry += p.dry;
      elevation += p.h;
    }
    // Re-opened manifests must regenerate the same placement cells and strata.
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
    const auto m = ocean::Packet(2000).modes[0];
    double k = std::hypot(m.x, m.y);
    check(std::abs(m.z * m.z / k - s.surfaceGravity) < .00001,
          "Ocean wave dispersion");
    const float jump = jumpHeight(), load = bikeLoad(), dive = diveSpeed();
    if (hero) {
      // Fixed-step results and 64 placement cells from the same pre-seed build.
      constexpr uint32_t baseline[]{0x3f8a96c3, 0x45159a3c, 0x4207ec12};
      const float actual[]{jump, load, dive};
      check(std::memcmp(actual, baseline, sizeof(actual)) == 0,
            "Hero movement differs from baseline");
      // Updated in Desert Pass 8 for wind-scooped foreground crescent dune tiers.
      check(fingerprint == UINT64_C(14088000945414570253),
            "Hero placement and strata differ from baseline");
    }
    std::cout << std::setprecision(12) << water / count << ' ' << wet / count
              << ' ' << dry / count << ' ' << elevation / count << ' '
              << jump << ' ' << load << ' ' << dive << ' '
              << fingerprint << '\n';
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
