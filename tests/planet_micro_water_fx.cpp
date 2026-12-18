// Micro-World Stage 5 / 5B unit & strict-GL test:
// Covers biome/wetness gating, deterministic world-cell stability & bucket
// hysteresis, drip-to-ripple coupling, altitude cull (> 6.0 m -> 0 draw calls),
// A/B disable toggle, and strict-GL shader compilation + SSBO upload (GL 0x0,
// empty shader/program info logs). Stage 5B adds the leaf-end reader, the
// rule that every bead hangs from a real leaf end (none without foliage, none
// in the litter, none above 6 m) and the irregular rain cadence.
#define main outcrop_main
#include "main.cpp"
#undef main

#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using namespace planet::micro_water_fx;

void check(bool cond, const char *msg) {
  if (!cond)
    throw std::runtime_error(std::string("planet_micro_water_fx_test failed: ") + msg);
}

bool finiteVec3f(Vec3f v) {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool finiteVec3d(Vec3d v) {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

double dist3(Vec3d a, Vec3d b) {
  return std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) +
                   (a.z - b.z) * (a.z - b.z));
}

Vec3d sub3(Vec3d a, Vec3d b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
double dotd(Vec3d a, Vec3d b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

// Distance from p to the segment ab.
double segmentDistance(Vec3d p, Vec3d a, Vec3d b) {
  const Vec3d ab = sub3(b, a);
  const double l2 = dotd(ab, ab);
  const double t = l2 > 0.0 ? std::clamp(dotd(sub3(p, a), ab) / l2, 0.0, 1.0) : 0.0;
  return dist3(p, {a.x + ab.x * t, a.y + ab.y * t, a.z + ab.z * t});
}

// Damp mossy bank for u >= 20 m, calm shallow creek below.
WaterFxProbe mixedProbe(int, double uM, double vM) {
  WaterFxProbe e{};
  e.waterH = 10.0f;
  e.groundH = (uM < 20.0) ? 9.70f : (10.18f + 0.05f * float(std::sin(vM * 0.6)));
  e.waterCalm = 0.90f;
  e.slope = 0.04f;
  e.moisture = 0.78f;
  e.rainIntensity = 0.35f;
  e.waterfallSpray = 0.15f;
  e.sunExposure = 0.82f;
  e.sunElevation = 0.52f;
  e.windStrength = 0.45f;
  e.biome.riparianCoast = 0.75f;
  e.biome.jungle = 0.80f;
  e.biome.woodland = 0.45f;
  e.surfNormal = {0.f, 1.f, 0.f};
  return e;
}

// A tuft of three leaf ends: an arching blade end 25 cm up, a near level
// leaf end 18 cm up and a blade end lying in the litter 4 mm up.
const std::vector<planet::foliage_tips::Tip> &testTips() {
  static const std::vector<planet::foliage_tips::Tip> tips{
      {{0.05f, 0.25f, 0.f}, 0.50f, {0.03f, 0.19f, 0.f}, 0.28f, 0.004f},
      {{0.20f, 0.18f, 0.02f}, 0.40f, {0.12f, 0.185f, 0.01f}, 0.22f, 0.010f},
      {{0.10f, 0.004f, 0.f}, 0.30f, {0.06f, 0.003f, 0.f}, 0.18f, 0.004f}};
  return tips;
}

// Undergrowth instances standing on the damp bank around (u, v).
std::vector<DewAnchorInstance> bankAnchors(const WaterFxBubbleSim &sim, double u0, double v0,
                                           int n) {
  std::vector<DewAnchorInstance> out;
  for (int i = 0; i < n; ++i) {
    const double u = u0 + 0.35 * double(i % 6);
    const double v = v0 - 1.0 + 0.40 * double(i / 6);
    const WaterFxProbe e = mixedProbe(2, u, v);
    Vec3f up{};
    const Vec3d foot = sim.toWorldPos(2, u, v, e.groundH, &up);
    const Vec3d du = sim.toWorldPos(2, u + 0.01, v, e.groundH);
    Vec3f right{float(du.x - foot.x), float(du.y - foot.y), float(du.z - foot.z)};
    right = norm3(right);
    const Vec3f back{right.y * up.z - right.z * up.y, right.z * up.x - right.x * up.z,
                     right.x * up.y - right.y * up.x};
    DewAnchorInstance a{};
    a.foot = foot;
    a.right = right;
    a.up = up;
    a.back = back;
    a.scale = 1.f + 0.1f * float(i % 3);
    a.phase = 0.13f * float(i);
    a.sway = planet::foliage_tips::Sway::Woodland;
    a.kindTag = 64u + 12u;
    a.tips = &testTips();
    out.push_back(a);
  }
  return out;
}

Vec3d expectedAttach(const WaterFxBubbleSim &sim, const DewSource &ds, double t) {
  using namespace planet::foliage_tips;
  auto world = [&](P3 local, float flex) {
    const P3 b = bend(ds.sway, local, ds.scale, flex, ds.phase, float(t), sim.windStrength);
    return Vec3d{ds.foot.x + double(ds.right.x * b.x + ds.up.x * b.y + ds.back.x * b.z),
                 ds.foot.y + double(ds.right.y * b.x + ds.up.y * b.y + ds.back.y * b.z),
                 ds.foot.z + double(ds.right.z * b.x + ds.up.z * b.y + ds.back.z * b.z)};
  };
  const Vec3d tip = world(ds.tip.tip, ds.tip.tipFlex);
  const Vec3d back = world(ds.tip.back, ds.tip.backFlex);
  const double len = dist3(tip, back);
  const double k = len > 0.0 ? std::min(double(ds.alongM), 0.9 * len) / len : 0.0;
  return {tip.x + (back.x - tip.x) * k, tip.y + (back.y - tip.y) * k,
          tip.z + (back.z - tip.z) * k};
}

void testDistanceFadeAndNaNGuards() {
  check(waterFxDistanceFade(0.0f, 0.03f, 0.10f, 4.4f, 6.0f) == 0.0f,
        "fade at 0 m must be 0.0");
  check(waterFxDistanceFade(1.0f, 0.03f, 0.10f, 4.4f, 6.0f) == 1.0f,
        "fade at 1.0 m must be 1.0");
  check(waterFxDistanceFade(4.4f, 0.03f, 0.10f, 4.4f, 6.0f) == 1.0f,
        "fade at fadeStart must be 1.0");
  float prev = 1.0f;
  for (int i = 1; i < 16; ++i) {
    float d = 4.4f + float(i) * 0.1f;
    float w = waterFxDistanceFade(d, 0.03f, 0.10f, 4.4f, 6.0f);
    check(w < prev && w > 0.f, "fade across (4.4 m, 6.0 m) must strictly decrease");
    prev = w;
  }
  check(waterFxDistanceFade(6.0f, 0.03f, 0.10f, 4.4f, 6.0f) == 0.0f,
        "fade at 6.0 m must be strictly 0.0");
  check(waterFxDistanceFade(12.0f, 0.03f, 0.10f, 4.4f, 6.0f) == 0.0f,
        "fade beyond 6.0 m must be strictly 0.0");
  check(waterFxDistanceFade(-1.0f, 0.03f, 0.10f, 4.4f, 6.0f) == 0.0f,
        "negative distance must yield 0.0");
  check(waterFxDistanceFade(std::numeric_limits<float>::quiet_NaN(), 0.03f, 0.10f, 4.4f, 6.0f) == 0.0f,
        "NaN distance must yield 0.0");
}

void testBiomeAndWetnessGating() {
  // 1. Dry desert sand: strictly 0 across all 4 predicates
  WaterFxProbe desert{};
  desert.groundH = 120.f;
  desert.waterH = 0.f;
  desert.waterCalm = 0.9f;
  desert.slope = 0.05f;
  desert.moisture = 0.04f;
  desert.rainIntensity = 0.0f;
  desert.waterfallSpray = 0.0f;
  desert.sunExposure = 0.95f;
  desert.sunElevation = 0.65f;
  desert.biome.desert = 0.96f;
  check(!canSpawnWaterRipple(desert), "no water ripples on dry desert sand");
  check(!canSpawnPuddleRipple(desert), "no puddle ripples on dry desert sand");
  check(!canSpawnDewDrop(desert), "no dew-drops on dry desert sand");
  check(!canSpawnDampMist(desert), "no damp mist on dry desert sand");

  // 2. Evaporite salt flats: strictly 0 across all 4 predicates (even wet/shallow)
  WaterFxProbe saltFlat = desert;
  saltFlat.biome.desert = 0.50f;
  saltFlat.biome.saltPan = 0.85f;
  saltFlat.rainIntensity = 0.45f;
  saltFlat.moisture = 0.60f;
  check(!canSpawnWaterRipple(saltFlat), "no water ripples on salt flats");
  check(!canSpawnPuddleRipple(saltFlat), "no puddle ripples on salt flats");
  check(!canSpawnDewDrop(saltFlat), "no dew-drops on salt flats");
  check(!canSpawnDampMist(saltFlat), "no damp mist on salt flats");

  // 3. Steep cliff: strictly 0 puddles, dew, mist
  WaterFxProbe cliff{};
  cliff.groundH = 220.f;
  cliff.waterH = 0.f;
  cliff.slope = 0.72f;
  cliff.moisture = 0.65f;
  cliff.rainIntensity = 0.80f;
  cliff.biome.woodland = 0.60f;
  check(!canSpawnWaterRipple(cliff), "no water ripples on steep cliff");
  check(!canSpawnPuddleRipple(cliff), "no puddle ripples on steep cliff");
  check(!canSpawnDewDrop(cliff), "no dew-drops on sheer cliff");
  check(!canSpawnDampMist(cliff), "no damp mist on sheer cliff");

  // 4. Heavy snowpack: strictly 0 across all 4 predicates
  WaterFxProbe snow{};
  snow.groundH = 85.f;
  snow.waterH = 0.f;
  snow.slope = 0.06f;
  snow.moisture = 0.80f;
  snow.rainIntensity = 0.50f;
  snow.biome.woodland = 0.80f;
  snow.biome.snow = 0.85f;
  check(!canSpawnWaterRipple(snow), "no water ripples on snow");
  check(!canSpawnPuddleRipple(snow), "no puddle ripples on snow");
  check(!canSpawnDewDrop(snow), "no dew-drops on snow");
  check(!canSpawnDampMist(snow), "no damp mist on snow");

  // 5. Deep open ocean & heavy surf: strictly 0
  WaterFxProbe deepOcean{};
  deepOcean.groundH = -16.0f;
  deepOcean.waterH = 0.0f;
  deepOcean.waterCalm = 0.90f;
  deepOcean.rainIntensity = 0.80f;
  deepOcean.biome.riparianCoast = 0.50f;
  check(!canSpawnWaterRipple(deepOcean), "no ripples on deep open ocean");
  check(!canSpawnDewDrop(deepOcean), "no dew-drops underwater");
  check(!canSpawnDampMist(deepOcean), "no damp mist over deep ocean");

  WaterFxProbe heavySurf = deepOcean;
  heavySurf.groundH = -0.35f;
  heavySurf.waterCalm = 0.12f;
  check(!canSpawnWaterRipple(heavySurf), "no ripples in heavy open surf");

  // 6. Calm shallow riparian creek/pool: allows water ripples
  WaterFxProbe calmShallow{};
  calmShallow.groundH = -0.28f;
  calmShallow.waterH = 0.0f;
  calmShallow.waterCalm = 0.92f;
  calmShallow.slope = 0.02f;
  calmShallow.moisture = 1.0f;
  calmShallow.rainIntensity = 0.0f;
  calmShallow.biome.riparianCoast = 0.88f;
  check(canSpawnWaterRipple(calmShallow), "calm shallow riparian pool must allow water ripples");
  check(!canSpawnDewDrop(calmShallow), "no dew-drops submerged underwater");

  // 7. Rain-slicked low-slope woodland / jungle floor: allows puddles, dew & sunlit mist
  WaterFxProbe dampWoodland{};
  dampWoodland.groundH = 24.0f;
  dampWoodland.waterH = 0.0f;
  dampWoodland.waterCalm = 0.85f;
  dampWoodland.slope = 0.08f;
  dampWoodland.moisture = 0.62f;
  dampWoodland.rainIntensity = 0.45f;
  dampWoodland.sunExposure = 0.72f;
  dampWoodland.sunElevation = 0.42f;
  dampWoodland.windStrength = 0.55f;
  dampWoodland.biome.woodland = 0.86f;
  check(canSpawnPuddleRipple(dampWoodland), "rain-slicked low-slope woodland must allow puddle ripples");
  check(canSpawnDewDrop(dampWoodland), "damp woodland must allow hanging dew-drops");
  check(canSpawnDampMist(dampWoodland), "sunlit damp woodland must allow subtle damp mist");

  // Waterfall spray also activates puddle ripples without rain
  WaterFxProbe sprayBank = dampWoodland;
  sprayBank.rainIntensity = 0.0f;
  sprayBank.waterfallSpray = 0.50f;
  check(canSpawnPuddleRipple(sprayBank), "waterfall spray mist must allow low-slope puddle ripples");

  // Night & extreme storm suppress sun-warmed damp mist
  WaterFxProbe nightWood = dampWoodland;
  nightWood.sunElevation = -0.15f;
  check(!canSpawnDampMist(nightWood), "nighttime must suppress sun-warmed damp mist");

  WaterFxProbe stormWood = dampWoodland;
  stormWood.extremeStorm = true;
  check(!canSpawnDampMist(stormWood), "extreme storm must suppress delicate damp mist");
}

void testDeterministicSeedingHysteresisAndDripCoupling() {
  const CubeCellCoord eye{2, 20.15, -8.40};
  WaterFxBubbleSim simA, simB;
  for (WaterFxBubbleSim *sim : {&simA, &simB}) {
    sim->dewAnchors = bankAnchors(*sim, 20.45, -8.40, 24);
    sim->eyeWorld = sim->toWorldPos(2, eye.uM, eye.vM, 10.18f + 0.38f);
    sim->windStrength = 0.6f;
  }
  simA.evaluate(eye, 0.38, 0.56, 14.25, 0.35f, mixedProbe);
  simB.evaluate(eye, 0.38, 0.56, 14.25, 0.35f, mixedProbe);

  check(!simA.activeRipples.empty(), "mixed damp creek/bank must spawn capillary ripples");
  check(!simA.activeDews.empty(), "mixed damp bank must spawn hanging dew-drops");
  check(!simA.activeMists.empty(), "sunlit damp bank must spawn subtle mist wisps");
  check(simA.activeRipples.size() == simB.activeRipples.size() &&
            simA.activeDews.size() == simB.activeDews.size() &&
            simA.activeMists.size() == simB.activeMists.size(),
        "deterministic seeding must produce identical counts");

  for (size_t i = 0; i < simA.activeRipples.size(); ++i) {
    const auto &a = simA.activeRipples[i];
    const auto &b = simB.activeRipples[i];
    check(a.idHash == b.idHash &&
              std::abs(a.worldPos.x - b.worldPos.x) < 1e-9 &&
              std::abs(a.worldPos.y - b.worldPos.y) < 1e-9 &&
              std::abs(a.worldPos.z - b.worldPos.z) < 1e-9,
          "ripple positions and hashes must be deterministic");
    check(finiteVec3d(a.worldPos) && finiteVec3f(a.surfUp), "ripple transforms must be finite");
  }
  for (size_t i = 0; i < simA.activeDews.size(); ++i) {
    const auto &a = simA.activeDews[i];
    const auto &b = simB.activeDews[i];
    check(a.idHash == b.idHash &&
              std::abs(a.worldPos.x - b.worldPos.x) < 1e-9,
          "dew-drop positions and hashes must be deterministic");
    check(finiteVec3d(a.worldPos) && finiteVec3f(a.radialUp) &&
              a.radiusM >= 0.0002f && a.radiusM <= 0.0030f,
          "dew-drop radii and transforms must stay physical and finite");
  }

  // Bucket hysteresis: moving < 0.72 m must NOT trigger a cell rebuild
  const uint32_t buildsBefore = simA.rebuildCount;
  CubeCellCoord eyeSmallShift{2, 20.15 + 0.35, -8.40 + 0.20};
  simA.evaluate(eyeSmallShift, 0.38, 0.56, 14.35, 0.35f, mixedProbe);
  check(simA.rebuildCount == buildsBefore,
        "camera movement within bucket hysteresis must not rebuild cells");

  // Moving > 0.72 m MUST trigger a rebuild
  CubeCellCoord eyeLargeShift{2, 20.15 + 1.15, -8.40};
  simA.evaluate(eyeLargeShift, 0.38, 0.56, 14.45, 0.35f, mixedProbe);
  check(simA.rebuildCount == buildsBefore + 1,
        "camera movement beyond hysteresis radius must rebuild cells");

  // Sweep time to confirm occasional falling drip beads trigger landing micro-rings!
  bool sawFallingBead = false;
  bool sawDripLandingRing = false;
  for (int step = 0; step < 120; ++step) {
    simA.evaluate(eyeLargeShift, 0.38, 0.56, 15.0 + double(step) * 0.08, 0.35f, mixedProbe);
    for (const auto &d : simA.activeDews) {
      if (d.falling)
        sawFallingBead = true;
    }
    for (const auto &r : simA.activeRipples) {
      if (r.fromDrip)
        sawDripLandingRing = true;
    }
    if (sawFallingBead && sawDripLandingRing)
      break;
  }
  check(sawFallingBead, "drip cycle must occasionally detach falling gravity-stretched droplets");
  check(sawDripLandingRing, "falling drip droplet must trigger a landing micro-ring");

  // Hard altitude cull (> 6.0 m): strictly 0 active instances
  simA.evaluate(eyeLargeShift, 6.05, 6.23, 16.0, 0.35f, mixedProbe);
  check(simA.totalActiveCount() == 0, "above 6.0 m clearance must produce strictly 0 instances");

  // Underwater cull (< -0.05 m water clearance): strictly 0 active instances
  simB.evaluate(eye, 0.25, -0.20, 16.0, 0.35f, mixedProbe);
  check(simB.totalActiveCount() == 0, "underwater camera must produce strictly 0 instances");
}

// The leaf-end reader finds one end per blade in the real woodland meshes,
// and none on a berry, on bark or on a stiff mesh.
void testFoliageTipReader() {
  using namespace planet;
  woodland_foliage::MeshBuilder mb;
  mb.buildAll();
  auto pos = [](const woodland_foliage::Vertex &v) {
    return foliage_tips::P3{v.pos.x, v.pos.y, v.pos.z};
  };
  auto flex = [](const woodland_foliage::Vertex &v) { return v.extra.y; };
  auto leafy = [](const woodland_foliage::Vertex &v) {
    const int mat = int(v.uvMat.z + 0.5f);
    return mat != 0 && mat != 18;
  };
  auto tipsOf = [&](woodland_foliage::MeshKind k) {
    return foliage_tips::extract(mb.vertices, mb.indices, mb.slices[k].firstIndex,
                                 mb.slices[k].indexCount, pos, flex, leafy);
  };
  const auto grass = tipsOf(woodland_foliage::FineGrassTuft);
  check(grass.size() == 30, "FineGrassTuft: one leaf end per blade (30)");
  for (const auto &t : grass) {
    check(t.tipFlex > t.backFlex, "a blade end bends more than the row behind it");
    check(t.tip.y > t.back.y && t.tip.y > 0.05f, "grass blade ends stand above their stems");
    check(t.span < 0.01f, "a grass blade ends in a narrow point");
  }
  check(tipsOf(woodland_foliage::HeroAmberBlades).size() == 8,
        "HeroAmberBlades: one leaf end per blade (8)");
  check(tipsOf(woodland_foliage::AutumnFernTuft).size() == 9,
        "AutumnFernTuft: one leaf end per frond (9)");
  check(tipsOf(woodland_foliage::VelvetMossCushion).empty(), "a stiff moss cushion has no leaf end");

  // No berry: the blackberry ends are cane and leaf ends, never inside a drupelet.
  const auto &berrySlice = mb.slices[woodland_foliage::BlackberrySprig];
  std::vector<foliage_tips::P3> drupelets;
  for (uint32_t i = berrySlice.firstIndex; i < berrySlice.firstIndex + berrySlice.indexCount; ++i) {
    const auto &v = mb.vertices[mb.indices[i]];
    if (int(v.uvMat.z + 0.5f) == 18)
      drupelets.push_back(pos(v));
  }
  for (const auto &t : tipsOf(woodland_foliage::BlackberrySprig)) {
    float nearest = 1e9f;
    for (const auto &d : drupelets)
      nearest = std::min(nearest, foliage_tips::length(d - t.tip));
    check(nearest > 0.002f, "no blackberry leaf end sits inside a berry");
  }

  // A closed sphere of even flex is a whole part, not an end.
  struct V { foliage_tips::P3 p; float f; };
  std::vector<V> sphere;
  std::vector<uint32_t> idx;
  constexpr int rings = 6, secs = 8;
  for (int j = 0; j <= rings; ++j)
    for (int k = 0; k <= secs; ++k) {
      const float th = 3.14159f * float(j) / rings, ph = 6.28318f * float(k % secs) / secs;
      sphere.push_back({{std::sin(th) * std::cos(ph) * 0.01f, std::cos(th) * 0.01f,
                         std::sin(th) * std::sin(ph) * 0.01f}, 0.15f});
      if (j > 0 && k > 0) {
        const uint32_t q = uint32_t(j * (secs + 1) + k);
        idx.insert(idx.end(), {q - secs - 2, q - 1, q, q - secs - 2, q, q - secs - 1});
      }
    }
  check(foliage_tips::extract(sphere, idx, 0, uint32_t(idx.size()),
                              [](const V &v) { return v.p; }, [](const V &v) { return v.f; },
                              [](const V &) { return true; })
            .empty(),
        "an evenly flexing berry has no free end");
}

// Every bead hangs from a real leaf end: its neck is on the bent leaf, its
// body is below that point and clear of the ground; a leaf end in the litter
// and a bank with no foliage carry none.
void testAnchoredDewHangsFromLeafEnds() {
  const CubeCellCoord eye{2, 20.80, -8.40};
  WaterFxBubbleSim sim;
  sim.dewAnchors = bankAnchors(sim, 20.45, -8.40, 30);
  sim.eyeWorld = sim.toWorldPos(2, eye.uM, eye.vM, 10.18f + 0.40f);
  sim.windStrength = 1.4f;

  size_t beadsSeen = 0;
  bool sawAlong = false;
  for (int step = 0; step < 40; ++step) {
    const double t = 20.0 + double(step) * 0.37;
    sim.evaluate(eye, 0.40, 0.58, t, 0.35f, mixedProbe);
    check(sim.dewRowCount > 0, "a damp bank with undergrowth must carry dew rows");
    for (const auto &d : sim.activeDews) {
      const DewSource *src = nullptr;
      for (const auto &ds : sim.dewSources)
        if (ds.idHash == d.idHash)
          src = &ds;
      check(src != nullptr, "every active bead comes from a leaf-end source");
      check(src->tip.tip.y > 0.05f, "no bead hangs from a leaf end lying in the litter");
      const Vec3d want = expectedAttach(sim, *src, t);
      check(dist3(d.attachPos, want) < 2e-5, "the bead neck follows the leaf as it bends");
      // The neck lies on the leaf between its end and the row behind it.
      using namespace planet::foliage_tips;
      auto world = [&](P3 local, float flex) {
        const P3 b = bend(src->sway, local, src->scale, flex, src->phase, float(t), sim.windStrength);
        return Vec3d{src->foot.x + double(src->right.x * b.x + src->up.x * b.y + src->back.x * b.z),
                     src->foot.y + double(src->right.y * b.x + src->up.y * b.y + src->back.y * b.z),
                     src->foot.z + double(src->right.z * b.x + src->up.z * b.y + src->back.z * b.z)};
      };
      check(segmentDistance(d.attachPos, world(src->tip.tip, src->tip.tipFlex),
                            world(src->tip.back, src->tip.backFlex)) < 1e-5,
            "the bead neck lies on the leaf, never in open air");
      sawAlong = sawAlong || src->alongM > 0.f;
      if (!d.falling) {
        const double hang = double(kDewNeckOffset * d.radiusM * d.aspect);
        check(std::abs(dist3(d.worldPos, d.attachPos) - hang) < 1e-6,
              "a hanging bead's centre sits one neck length below the leaf");
        const double alt = std::sqrt(dotd(d.worldPos, d.worldPos)) - sim.planetRadiusM;
        check(alt - hang > double(src->baseSurfH), "a hanging bead clears the ground");
      }
      check(d.canopyGate == 0.f && d.anchorFade == 1.f, "anchored beads need no canopy gate");
      ++beadsSeen;
    }
  }
  check(beadsSeen > 0, "the damp bank must show beads");
  check(sawAlong, "near level leaves carry beads along their underside too");

  // Deterministic: a second bubble over the same foliage hangs the same beads.
  WaterFxBubbleSim twin;
  twin.dewAnchors = bankAnchors(twin, 20.45, -8.40, 30);
  twin.eyeWorld = sim.eyeWorld;
  twin.windStrength = sim.windStrength;
  sim.evaluate(eye, 0.40, 0.58, 31.0, 0.35f, mixedProbe);
  twin.evaluate(eye, 0.40, 0.58, 31.0, 0.35f, mixedProbe);
  check(sim.activeDews.size() == twin.activeDews.size(), "same foliage, same bead count");
  for (size_t i = 0; i < sim.activeDews.size(); ++i)
    check(sim.activeDews[i].idHash == twin.activeDews[i].idHash &&
              dist3(sim.activeDews[i].worldPos, twin.activeDews[i].worldPos) < 1e-9,
          "same foliage, same bead positions");

  // Same damp bank, no foliage: no dew at all.
  WaterFxBubbleSim bare;
  bare.eyeWorld = sim.eyeWorld;
  for (int step = 0; step < 6; ++step) {
    bare.evaluate(eye, 0.40, 0.58, 20.0 + double(step), 0.35f, mixedProbe);
    check(bare.activeDews.empty() && bare.dewSources.empty(),
          "a bank without foliage must carry zero dew beads");
  }

  // Foliage arriving later re-hangs the dew without waiting for the eye to move.
  const uint32_t builds = bare.rebuildCount;
  bare.dewAnchors = bankAnchors(bare, 20.45, -8.40, 30);
  bare.evaluate(eye, 0.40, 0.58, 27.0, 0.35f, mixedProbe);
  check(bare.rebuildCount == builds + 1 && !bare.dewSources.empty(),
        "new foliage near the eye must re-hang the dew");

  // A dry desert habitat keeps no dew even with foliage present.
  auto dry = [](int f, double u, double v) {
    WaterFxProbe e = mixedProbe(f, u, v);
    e.biome = {};
    e.biome.desert = 0.9f;
    e.moisture = 0.05f;
    e.rainIntensity = 0.f;
    e.waterfallSpray = 0.f;
    return e;
  };
  WaterFxBubbleSim desert;
  desert.dewAnchors = bankAnchors(desert, 20.45, -8.40, 30);
  desert.eyeWorld = sim.eyeWorld;
  desert.evaluate(eye, 0.40, 0.58, 20.0, 0.f, dry);
  check(desert.activeDews.empty(), "dry desert foliage carries no dew");

  // Above 6 m: no work and no beads, anchors or not.
  sim.evaluate(eye, 6.2, 6.4, 40.0, 0.35f, mixedProbe);
  check(sim.totalActiveCount() == 0 && sim.dewSources.empty(),
        "above 6.0 m clearance there are strictly 0 beads");
}

// Rain does not keep time: drops skip slots, land at uneven times and differ
// in size and strength.
void testIrregularRainCadence() {
  const CubeCellCoord eye{2, 14.0, -8.40}; // over the calm creek
  WaterFxBubbleSim sim;
  sim.eyeWorld = sim.toWorldPos(2, eye.uM, eye.vM, 10.0f + 0.4f);
  sim.evaluate(eye, 0.40, 0.40, 50.0, 0.35f, mixedProbe);
  check(!sim.rippleSources.empty(), "the rainy creek must have ripple sources");
  float minS = 1e9f, maxS = 0.f, minR = 1e9f, maxR = 0.f;
  size_t live = 0, samples = 0;
  for (int step = 0; step < 60; ++step) {
    sim.evaluate(eye, 0.40, 0.40, 50.0 + double(step) * 0.29, 0.35f, mixedProbe);
    for (const auto &r : sim.activeRipples) {
      if (r.fromDrip)
        continue;
      minS = std::min(minS, r.strength);
      maxS = std::max(maxS, r.strength);
      minR = std::min(minR, r.maxRadiusM);
      maxR = std::max(maxR, r.maxRadiusM);
      ++live;
    }
    samples += sim.rippleSources.size();
  }
  check(live > 0, "rain rings must appear");
  check(double(live) < 0.80 * double(samples), "some rain slots must stay empty");
  check(maxS > 1.8f * minS, "drop strengths must vary (many small, a few large)");
  check(maxR > 1.6f * minR, "ring sizes must vary with drop size");
}

void testStrictGlCompileUploadAndVistaCull() {
  setenv("OUTCROP_STRICT_SHADER_LOG", "1", 1);
  Display display;
  Options options;
  options.width = 64;
  options.height = 64;
  options.capture = "hidden";
  display.open(options);

  // Clear any startup GL state
  while (glGetError() != GL_NO_ERROR) {}

  massif::load(std::string(WORLD_DATA_DIR) + "/teton_relief/relief.pgm");
  watershed::Terrain terrain;
  terrain.bake();
  planet::Geography geo(terrain);
  planet::SeasonState season{};
  season.climate.snowpackM = 0.f;

  MicroWaterFxRenderer renderer;
  renderer.enabled = true;

  // Position right on the monsoon jungle floor (humid, vegetated, low clearance)
  using planet::Axis;
  using planet::RenderFrame;
  V3 center = planet::jungleRegion();
  V3 east = unit(cross({0, 0, 1}, center));
  V3 north = cross(center, east);
  Axis eyeDir = planet::normalized(
      Axis{center.x, center.y, center.z} +
      Axis{east.x, east.y, east.z} * (262.24 / double(planet::radius)) +
      Axis{north.x, north.y, north.z} * (4801.37 / double(planet::radius)));
  const float baseH = geo.elevation(eyeDir);
  auto groundFn = [baseH, eyeDir, east](Axis d) -> float {
    // Half shallow calm pool, half damp vegetated bank around eyeDir
    const double side = planet::inner(d - eyeDir, Axis{east.x, east.y, east.z});
    return baseH + (side >= 0.0 ? 0.18f : -0.22f);
  };
  auto waterFn = [baseH](Axis) -> float { return baseH + 0.05f; };

  RenderFrame frame{};
  frame.eyeD = eyeDir * (double(planet::radius) + double(baseH) + 0.42);
  frame.eye = frame.eyeD.render();
  frame.forward = north;
  frame.right = east;
  frame.up = eyeDir.render();
  frame.sun = unit(eyeDir.render() * 0.65f + north * 0.55f + east * 0.52f);
  frame.time = 12.5;

  // Undergrowth on the bank beside the eye, as the foliage renderers report it.
  using Tip = planet::foliage_tips::Tip;
  static const std::vector<Tip> tips{
      {{0.04f, 0.26f, 0.f}, 0.5f, {0.02f, 0.20f, 0.f}, 0.3f, 0.004f},
      {{0.18f, 0.20f, 0.03f}, 0.4f, {0.11f, 0.205f, 0.02f}, 0.2f, 0.010f},
      {{-0.12f, 0.22f, 0.05f}, 0.45f, {-0.07f, 0.17f, 0.03f}, 0.25f, 0.006f}};
  auto gather = [&](std::vector<DewAnchorInstance> &out) {
    for (int i = 0; i < 40; ++i) {
      const double ox = 0.15 + 0.30 * double(i % 8), oz = -1.2 + 0.45 * double(i / 8);
      Axis d = planet::normalized(eyeDir + Axis{east.x, east.y, east.z} * (ox / double(planet::radius)) +
                                  Axis{north.x, north.y, north.z} * (oz / double(planet::radius)));
      const Axis foot = d * (double(planet::radius) + double(groundFn(d)));
      DewAnchorInstance a{};
      a.foot = {foot.x, foot.y, foot.z};
      const V3 up = d.render();
      a.up = {up.x, up.y, up.z};
      a.right = {east.x, east.y, east.z};
      const V3 bk = cross(east, up);
      a.back = {bk.x, bk.y, bk.z};
      a.kindTag = 64u + uint32_t(i % 3);
      a.tips = &tips;
      out.push_back(a);
    }
  };

  // 0) Without foliage there is no dew, however damp the ground.
  renderer.prepare(frame, 0.42, geo, groundFn, waterFn, season, 0.55f, 0.25f, 0.45f, false);
  check(glGetError() == GL_NO_ERROR, "strict-GL compile & SSBO upload produced GL error");
  check(renderer.dewCount() == 0, "no foliage near the eye must mean zero dew beads");

  // 1) Active close-up prepare: compiles all 3 strict-GL shaders + uploads SSBOs
  renderer.prepare(frame, 0.42, geo, groundFn, waterFn, season, 0.55f, 0.25f, 0.45f, false,
                   gather);
  check(glGetError() == GL_NO_ERROR, "strict-GL compile & SSBO upload produced GL error");
  check(renderer.drawing(), "active damp micro view must produce drawable instances");
  check(renderer.rippleCount() > 0, "damp rain/shallow micro view must upload ripples");
  check(renderer.dewCount() > 0, "damp jungle/woodland micro view must upload dew-drops");
  check(renderer.mistCount() > 0, "sunlit damp micro view must upload mist wisps");

  // 2) Altitude cull (> 6.0 m): strictly 0 draw calls
  frame.eyeD = eyeDir * (double(planet::radius) + double(baseH) + 6.25);
  frame.eye = frame.eyeD.render();
  renderer.prepare(frame, 6.25, geo, groundFn, waterFn, season, 0.55f, 0.25f, 0.45f, false,
                   gather);
  check(!renderer.drawing() && renderer.rippleCount() == 0 &&
            renderer.dewCount() == 0 && renderer.mistCount() == 0,
        "altitude > 6.0 m must cull to strictly 0 draw calls");

  // 3) A/B disable toggle: strictly 0 draw calls even at 0.42 m clearance
  frame.eyeD = eyeDir * (double(planet::radius) + double(baseH) + 0.42);
  frame.eye = frame.eyeD.render();
  renderer.enabled = false;
  renderer.prepare(frame, 0.42, geo, groundFn, waterFn, season, 0.55f, 0.25f, 0.45f, false,
                   gather);
  check(!renderer.drawing(), "disabled toggle must produce strictly 0 draw calls");

  check(glGetError() == GL_NO_ERROR, "planet_micro_water_fx GL test ended with GL error");
}

} // namespace

int main() {
  try {
    testDistanceFadeAndNaNGuards();
    testBiomeAndWetnessGating();
    testDeterministicSeedingHysteresisAndDripCoupling();
    testFoliageTipReader();
    testAnchoredDewHangsFromLeafEnds();
    testIrregularRainCadence();
    testStrictGlCompileUploadAndVistaCull();
    std::printf("planet_micro_water_fx_test: ALL PASS\n");
    return 0;
  } catch (const std::exception &err) {
    std::fprintf(stderr, "%s\n", err.what());
    return 1;
  }
}
