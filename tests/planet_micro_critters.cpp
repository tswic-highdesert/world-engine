#define PLANET_MICRO_CRITTERS_CPU_ONLY
#include "planet_micro_critters.hpp"
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

using namespace planet::micro_critters;

namespace {

void check(bool cond, const char *msg) {
  if (!cond)
    throw std::runtime_error(std::string("planet_micro_critters_test failed: ") + msg);
}

bool finiteVec3f(Vec3f v) {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool finiteVec3d(Vec3d v) {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

void testDistanceFadeAndNaNGuards() {
  check(critterDistanceFade(0.0f) == 0.0f, "fade at 0 m must be 0.0");
  check(critterDistanceFade(0.5f) == 1.0f, "fade at 0.5 m must be 1.0");
  check(critterDistanceFade(3.2f) == 1.0f, "fade at 3.2 m start must be 1.0");

  float prev = 1.0f;
  for (int i = 1; i < 13; ++i) {
    float d = 3.2f + float(i) * 0.1f;
    float w = critterDistanceFade(d);
    check(w < prev && w > 0.f, "fade across (3.2 m, 4.5 m) must strictly decrease");
    prev = w;
  }
  check(critterDistanceFade(4.5f) == 0.0f, "fade at 4.5 m must be strictly 0.0");
  check(critterDistanceFade(9.0f) == 0.0f, "fade beyond 4.5 m must be strictly 0.0");
  check(critterDistanceFade(-1.0f) == 0.0f, "fade for negative distance must be 0.0");
  check(critterDistanceFade(std::numeric_limits<float>::quiet_NaN()) == 0.0f,
        "fade for NaN must be 0.0");
}

void testBiomeGatingPredicates() {
  // 1. Dry desert dune: zero water striders, zero dragonflies; allows beetles, ants, skinks
  EcologyProbe desert{};
  desert.groundH = 140.f;
  desert.waterH = 0.f;
  desert.waterCalm = 0.9f;
  desert.slope = 0.06f;
  desert.moisture = 0.05f;
  desert.sunExposure = 0.95f;
  desert.biome.desert = 0.95f;
  check(!canSpawnWaterStrider(desert), "no water striders in dry desert");
  check(!canSpawnDragonfly(desert), "no dragonflies in dry desert");
  check(canSpawnGroundBeetle(desert), "desert sand/rock allows ground beetles");
  check(canSpawnAntTrail(desert), "desert sand allows ant trails");
  check(canSpawnSkink(desert), "desert sand allows tiny skinks");

  // 2. Calm shallow riparian creek/pool: allows water striders & dragonflies; zero skinks/beetles/ants underwater
  EcologyProbe shallowWater{};
  shallowWater.groundH = -0.25f;
  shallowWater.waterH = 0.0f;
  shallowWater.waterCalm = 0.95f;
  shallowWater.slope = 0.02f;
  shallowWater.moisture = 1.0f;
  shallowWater.biome.riparianCoast = 0.92f;
  check(canSpawnWaterStrider(shallowWater), "calm shallow riparian water must allow water striders");
  check(canSpawnDragonfly(shallowWater), "calm shallow riparian water must allow dragonflies");
  check(!canSpawnGroundBeetle(shallowWater), "no ground beetles underwater");
  check(!canSpawnAntTrail(shallowWater), "no ant trails underwater");
  check(!canSpawnSkink(shallowWater), "no skinks underwater");

  // 3. Heavy surf / storm ocean: strictly suppresses water striders
  EcologyProbe stormSurf = shallowWater;
  stormSurf.waterCalm = 0.12f;
  check(!canSpawnWaterStrider(stormSurf), "heavy surf/storm must suppress water striders");

  EcologyProbe deepOcean = shallowWater;
  deepOcean.groundH = -18.0f;
  deepOcean.waterH = 0.0f;
  check(!canSpawnWaterStrider(deepOcean), "deep open ocean must suppress water striders");

  // 4. Heavy snow suppresses warm-weather micro-critters
  EcologyProbe snowyWoodland{};
  snowyWoodland.groundH = 50.f;
  snowyWoodland.waterH = 0.f;
  snowyWoodland.biome.woodland = 0.90f;
  snowyWoodland.biome.snow = 0.85f;
  check(!canSpawnButterfly(snowyWoodland), "heavy snow must suppress butterflies");
  check(!canSpawnSkink(snowyWoodland), "heavy snow must suppress skinks");
  check(!canSpawnGroundBeetle(snowyWoodland), "heavy snow must suppress ground beetles");
}

void testDeterministicSeedingAndClearanceZeroCost() {
  auto woodlandProbe = [](int, double uM, double vM) -> EcologyProbe {
    EcologyProbe e{};
    // Half calm shallow creek (uM < 10.0), half woodland bank (uM >= 10.0)
    e.waterH = 12.0f;
    e.groundH = (uM < 10.0) ? 11.72f : (12.25f + 0.08f * float(std::sin(vM * 0.5)));
    e.waterCalm = 0.92f;
    e.slope = 0.05f;
    e.moisture = 0.72f;
    e.sunExposure = 0.80f;
    e.biome.woodland = 0.88f;
    e.biome.riparianCoast = 0.65f;
    e.surfNormal = {0.f, 1.f, 0.f};
    return e;
  };
  auto woodlandHeight = [&](int f, double uM, double vM, float &gH, float &wH, Vec3f &n) {
    auto e = woodlandProbe(f, uM, vM);
    gH = e.groundH;
    wH = e.waterH;
    n = e.surfNormal;
  };

  const CubeCellCoord eye{2, 10.2, -4.5};
  CritterBubbleSim simA, simB;
  simA.step(eye, 0.40, 0.65, 0.f, 12.5, woodlandProbe, woodlandHeight);
  simB.step(eye, 0.40, 0.65, 0.f, 12.5, woodlandProbe, woodlandHeight);

  check(simA.activeCount() > 15, "mixed riparian/woodland bubble must spawn rich micro-critters");
  check(simA.activeCount() == simB.activeCount(), "deterministic seeding must match count");

  int striderCount = 0, midgeCount = 0, beetleOrAntCount = 0, airCount = 0;
  for (size_t i = 0; i < simA.agents.size(); ++i) {
    const auto &a = simA.agents[i];
    const auto &b = simB.agents[i];
    check(a.kind == b.kind && a.idHash == b.idHash, "deterministic kind & hash must match");
    check(std::abs(a.uM - b.uM) < 1e-9 && std::abs(a.vM - b.vM) < 1e-9,
          "deterministic world positions must match");
    check(finiteVec3d(a.worldPos) && finiteVec3f(a.right) &&
              finiteVec3f(a.up) && finiteVec3f(a.forward),
          "all transforms must stay strictly finite");
    if (a.kind == CritterKind::WaterStrider) {
      ++striderCount;
      check(std::abs(a.altM - 12.0045f) < 0.005f,
            "water strider altitude must lock strictly to water surface");
    }
    if (a.kind == CritterKind::SunMidge || a.kind == CritterKind::Hoverfly)
      ++midgeCount;
    if (a.kind == CritterKind::GroundBeetle || a.kind == CritterKind::Ant ||
        a.kind == CritterKind::Skink) {
      ++beetleOrAntCount;
      check(a.altM > 12.0f, "land critters must never spawn underwater");
    }
    if (a.kind == CritterKind::Butterfly || a.kind == CritterKind::Dragonfly)
      ++airCount;
  }
  check(striderCount > 0, "calm shallow riparian creek must spawn water striders");
  check(midgeCount > 0, "sunlit woodland clearing must spawn midge/hoverfly swirls");
  check(beetleOrAntCount > 0, "woodland bank must spawn ground critters");
  check(airCount > 0, "riparian woodland clearing must spawn butterflies/dragonflies");

  // Hard vista/standing clearance gate (> 5.0 m): strictly 0 active instances!
  simA.step(eye, 5.10, 5.35, 0.016f, 12.6, woodlandProbe, woodlandHeight);
  check(simA.activeCount() == 0, "above 5.0 m clearance must clear to strictly 0 critters");

  // Underwater camera gate (< -0.05 m water clearance): strictly 0 active instances!
  simB.step(eye, 0.30, -0.25, 0.016f, 12.6, woodlandProbe, woodlandHeight);
  check(simB.activeCount() == 0, "underwater camera must clear to strictly 0 air/surface critters");
}

void testProximityFleeAndZeroNaNStepping() {
  auto landProbe = [](int, double, double) -> EcologyProbe {
    EcologyProbe e{};
    e.groundH = 42.0f;
    e.waterH = 0.0f;
    e.waterCalm = 0.9f;
    e.slope = 0.04f;
    e.moisture = 0.55f;
    e.sunExposure = 0.85f;
    e.biome.woodland = 0.75f;
    e.biome.desert = 0.35f;
    e.surfNormal = {0.f, 1.f, 0.f};
    return e;
  };
  auto landHeight = [&](int f, double uM, double vM, float &gH, float &wH, Vec3f &n) {
    auto e = landProbe(f, uM, vM);
    gH = e.groundH;
    wH = e.waterH;
    n = e.surfNormal;
  };

  CritterBubbleSim sim;
  const CubeCellCoord eyeFar{4, 100.0, 200.0};
  sim.step(eyeFar, 0.45, 42.45, 0.f, 5.0, landProbe, landHeight);

  // Inject deterministic test beetle & skink right at 0.70 m from eye to test proximity flee
  CritterAgent beetle{};
  beetle.kind = CritterKind::GroundBeetle;
  beetle.state = BehaviorState::Active;
  beetle.idHash = 0x12345678u;
  beetle.face = 4;
  beetle.uM = beetle.homeUM = 100.65;
  beetle.vM = beetle.homeVM = 200.10;
  beetle.coverUM = 101.20;
  beetle.coverVM = 200.15;
  beetle.altM = 42.0005f;
  beetle.tuckScale = 1.0f;
  beetle.surfNormal = {0.f, 1.f, 0.f};
  sim.updateTransform(beetle);

  CritterAgent skink = beetle;
  skink.kind = CritterKind::Skink;
  skink.idHash = 0x87654321u;
  skink.uM = skink.homeUM = 100.55;
  skink.vM = skink.homeVM = 199.75;
  skink.coverUM = 101.25;
  skink.coverVM = 199.55;
  sim.updateTransform(skink);

  const size_t beetleIdx = sim.agents.size();
  sim.agents.push_back(beetle);
  const size_t skinkIdx = sim.agents.size();
  sim.agents.push_back(skink);

  bool beetleFled = false, skinkFled = false;
  double t = 5.0;
  for (int step = 0; step < 90; ++step) {
    t += 0.025;
    sim.step(eyeFar, 0.45, 42.45, 0.025f, t, landProbe, landHeight);
    if (sim.agents[beetleIdx].state == BehaviorState::Fleeing)
      beetleFled = true;
    if (sim.agents[skinkIdx].state == BehaviorState::Fleeing)
      skinkFled = true;
    for (const auto &a : sim.agents) {
      check(finiteVec3d(a.worldPos) && finiteVec3f(a.right) &&
                finiteVec3f(a.up) && finiteVec3f(a.forward) &&
                std::isfinite(a.animPhase) && std::isfinite(a.tuckScale),
            "multi-step simulation must stay 100% NaN-free");
    }
  }
  check(beetleFled, "ground beetle within 1.25 m must trigger flee toward cover");
  check(skinkFled, "skink within 1.25 m must trigger flee toward cover");
  check(sim.agents[beetleIdx].state == BehaviorState::Tucked &&
            sim.agents[beetleIdx].tuckScale < 0.05f,
        "fleeing ground beetle must reach cover and tuck out of sight");
  check(sim.agents[skinkIdx].state == BehaviorState::Tucked &&
            sim.agents[skinkIdx].tuckScale < 0.05f,
        "fleeing skink must reach cover and tuck out of sight");
}

} // namespace

int main() {
  testDistanceFadeAndNaNGuards();
  testBiomeGatingPredicates();
  testDeterministicSeedingAndClearanceZeroCost();
  testProximityFleeAndZeroNaNStepping();
  std::printf("planet_micro_critters_test: ALL PASS\n");
  return 0;
}
