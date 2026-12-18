#define PLANET_MICRO_GOSSAMER_CPU_ONLY
#include "planet_micro_gossamer.hpp"
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

using namespace planet::micro_gossamer;

namespace {

void check(bool cond, const char *msg) {
  if (!cond)
    throw std::runtime_error(std::string("planet_micro_gossamer_test failed: ") + msg);
}

bool finiteVec3f(Vec3f v) {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

bool finiteVec3d(Vec3d v) {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

void testDistanceFadeAndNaNGuards() {
  check(gossamerDistanceFade(0.0f) == 0.0f, "fade at 0 m must be 0.0");
  check(gossamerDistanceFade(0.04f) == 0.0f, "fade below 0.05 m must be 0.0");
  check(gossamerDistanceFade(0.5f) == 1.0f, "fade at 0.5 m must be 1.0");
  check(gossamerDistanceFade(3.2f) == 1.0f, "fade at 3.2 m start must be 1.0");

  float prev = 1.0f;
  for (int i = 1; i < 13; ++i) {
    const float d = 3.2f + float(i) * 0.1f;
    const float w = gossamerDistanceFade(d);
    check(w < prev && w > 0.f, "fade across (3.2 m, 4.5 m) must strictly decrease");
    prev = w;
  }
  check(gossamerDistanceFade(4.5f) == 0.0f, "fade at 4.5 m must be strictly 0.0");
  check(gossamerDistanceFade(12.0f) == 0.0f, "fade beyond 4.5 m must be strictly 0.0");
  check(gossamerDistanceFade(-1.0f) == 0.0f, "fade for negative distance must be 0.0");
  check(gossamerDistanceFade(std::numeric_limits<float>::quiet_NaN()) == 0.0f,
        "fade for NaN must be 0.0");
}

void testBiomeAndMoistureGating() {
  // 1. Humid woodland floor -> ALLOW
  WebEcologyProbe woodland{};
  woodland.groundH = 22.0f;
  woodland.waterH = 0.0f;
  woodland.slope = 0.08f;
  woodland.moisture = 0.62f;
  woodland.windStrength = 0.45f;
  woodland.biome.woodland = 0.85f;
  check(canSpawnOrbWeb(woodland), "humid woodland floor must allow orb webs");

  // 2. Jungle undergrowth -> ALLOW
  WebEcologyProbe jungle{};
  jungle.groundH = 14.0f;
  jungle.waterH = 0.0f;
  jungle.slope = 0.12f;
  jungle.moisture = 0.88f;
  jungle.windStrength = 0.35f;
  jungle.biome.jungle = 0.92f;
  check(canSpawnOrbWeb(jungle), "jungle undergrowth must allow orb webs");

  // 3. Damp riparian sedges/mangrove roots above waterline -> ALLOW
  WebEcologyProbe riparian{};
  riparian.groundH = 0.35f;
  riparian.waterH = 0.0f;
  riparian.slope = 0.06f;
  riparian.moisture = 0.78f;
  riparian.windStrength = 0.50f;
  riparian.biome.riparianCoast = 0.82f;
  check(canSpawnOrbWeb(riparian), "damp riparian sedge bank must allow orb webs");

  // 4. Sheltered damp highland rock overhang -> ALLOW
  WebEcologyProbe overhang{};
  overhang.groundH = 420.0f;
  overhang.waterH = 0.0f;
  overhang.slope = 0.40f;
  overhang.moisture = 0.48f;
  overhang.windStrength = 0.55f;
  overhang.biome.highlands = 0.76f;
  check(canSpawnOrbWeb(overhang), "sheltered damp rock overhang must allow orb webs");

  // 5. Open water / underwater -> REJECT
  WebEcologyProbe openWater = riparian;
  openWater.groundH = -0.30f;
  openWater.waterH = 0.0f;
  check(!canSpawnOrbWeb(openWater), "open water/underwater must never spawn orb webs");

  WebEcologyProbe splashLine = riparian;
  splashLine.groundH = 0.015f;
  splashLine.waterH = 0.0f;
  check(!canSpawnOrbWeb(splashLine), "below 0.025 m water clearance must reject orb webs");

  // 6. Dry desert & salt flats / brine lagoons -> REJECT
  WebEcologyProbe desert{};
  desert.groundH = 140.0f;
  desert.waterH = 0.0f;
  desert.slope = 0.05f;
  desert.moisture = 0.05f;
  desert.biome.desert = 0.94f;
  check(!canSpawnOrbWeb(desert), "dry desert must reject orb webs");

  WebEcologyProbe saltFlat = desert;
  saltFlat.moisture = 0.55f;
  saltFlat.biome.riparianCoast = 0.45f;
  saltFlat.biome.saltPan = 0.40f;
  check(!canSpawnOrbWeb(saltFlat), "brine/salt flat must reject orb webs");

  // 7. High alpine bare snow -> REJECT
  WebEcologyProbe alpineSnow = woodland;
  alpineSnow.biome.snow = 0.65f;
  check(!canSpawnOrbWeb(alpineSnow), "alpine snow must reject orb webs");

  // 8. Extreme storm or gale wind -> REJECT
  WebEcologyProbe stormy = woodland;
  stormy.extremeStorm = true;
  check(!canSpawnOrbWeb(stormy), "extreme storm must reject orb webs");

  WebEcologyProbe gale = woodland;
  gale.windStrength = 2.8f;
  check(!canSpawnOrbWeb(gale), "gale wind must reject orb webs");

  // 9. Bone-dry barren ground -> REJECT
  WebEcologyProbe aridWood = woodland;
  aridWood.moisture = 0.08f;
  check(!canSpawnOrbWeb(aridWood), "low moisture barren patch must reject orb webs");
}

void testDeterminismHeightClampingAndClearanceCutoff() {
  auto forestProbe = [](int, double uM, double vM) -> WebEcologyProbe {
    WebEcologyProbe e{};
    e.waterH = 8.0f;
    // Left half damp woodland bank, right half calm creek (uM >= 14.0 -> water)
    e.groundH = (uM < 14.0) ? (8.35f + 0.12f * float(std::sin(vM * 0.4))) : 7.60f;
    e.slope = 0.09f;
    e.moisture = 0.76f;
    e.sunExposure = 0.72f;
    e.windStrength = 0.42f;
    e.biome.woodland = 0.84f;
    e.biome.riparianCoast = 0.58f;
    e.surfNormal = {0.f, 1.f, 0.f};
    return e;
  };

  const CubeCellCoord eye{2, 12.0, -3.5};
  GossamerBubbleSim simA, simB;
  simA.update(eye, 0.36, 0.71, forestProbe);
  simB.update(eye, 0.36, 0.71, forestProbe);

  check(simA.activeCount() >= 4, "humid woodland/riparian bubble must spawn orb webs");
  check(simA.activeCount() == simB.activeCount(), "deterministic cell seeding must match count");

  int spiderCount = 0;
  for (size_t i = 0; i < simA.webs.size(); ++i) {
    const auto &a = simA.webs[i];
    const auto &b = simB.webs[i];
    check(a.idHash == b.idHash && a.archetype == b.archetype && a.hasSpider == b.hasSpider,
          "deterministic hash, archetype, and spider flag must match");
    check(std::abs(a.uM - b.uM) < 1e-9 && std::abs(a.vM - b.vM) < 1e-9,
          "deterministic world coordinates must match");
    check(a.uM < 14.0, "webs must never spawn over open water cells");
    check(a.radiusM >= kMinWebRadiusM - 1e-5f && a.radiusM <= kMaxWebRadiusM + 1e-5f,
          "web radius must remain in physical bounds");
    check(a.minAnchorAglM >= kMinAnchorAglM - 1e-4f,
          "lowest anchor must remain >= 0.08 m above ground");
    check(a.maxAnchorAglM <= kMaxAnchorAglM + 1e-4f,
          "highest anchor must remain <= 1.45 m above ground");
    check(finiteVec3d(a.hubWorldPos) && finiteVec3f(a.right) &&
              finiteVec3f(a.up) && finiteVec3f(a.normal),
          "all web transforms must stay finite");
    check(std::abs(dot3(a.right, a.right) - 1.f) < 1e-4f &&
              std::abs(dot3(a.up, a.up) - 1.f) < 1e-4f &&
              std::abs(dot3(a.normal, a.normal) - 1.f) < 1e-4f,
          "web basis vectors must be unit length");
    check(std::abs(dot3(a.right, a.up)) < 1e-4f &&
              std::abs(dot3(a.right, a.normal)) < 1e-4f &&
              std::abs(dot3(a.up, a.normal)) < 1e-4f,
          "web basis vectors must be mutually orthogonal");
    if (a.hasSpider)
      ++spiderCount;
  }
  check(spiderCount > 0, "at least one hero web in bubble should host an orb-weaver spider");

  // Strict zero-draw clearance cutoff beyond 5.0 m!
  simA.update(eye, 5.05, 5.40, forestProbe);
  check(simA.activeCount() == 0, "above 5.0 m clearance must strictly clear to 0 webs");

  // Strict underwater camera cutoff (< -0.05 m water clearance)!
  simB.update(eye, 0.40, -0.15, forestProbe);
  check(simB.activeCount() == 0, "underwater camera must strictly clear to 0 webs");
}

void testProceduralGeometryFinitenessAndTopology() {
  const WebCatalogData cat = buildWebCatalogCpu();
  check(!cat.silkVerts.empty() && !cat.silkIndices.empty(), "silk catalog must be non-empty");
  check(!cat.dewVerts.empty() && !cat.dewIndices.empty(), "dew bead catalog must be non-empty");
  check(cat.silkIndices.size() % 3 == 0 && cat.dewIndices.size() % 3 == 0,
        "indices must form complete triangles");

  for (int a = 0; a < kArchetypeCount; ++a) {
    const auto &sl = cat.slices[size_t(a)];
    check(sl.silkIndexCount > 1000, "each web archetype must contain rich spoke + spiral geometry");
    check(sl.dewIndexCount >= 120, "each web archetype must contain morning-dew beads");
    check(size_t(sl.silkFirstIndex) + size_t(sl.silkIndexCount) <= cat.silkIndices.size(),
          "silk slice bounds must stay within index buffer");
    check(size_t(sl.dewFirstIndex) + size_t(sl.dewIndexCount) <= cat.dewIndices.size(),
          "dew slice bounds must stay within index buffer");
  }

  bool sawTaperedAnchor = false;
  bool sawFineCaptureSpiral = false;
  for (const auto &v : cat.silkVerts) {
    check(finiteVec3f(v.pos) && finiteVec3f(v.tangent), "silk vertex pos/tangent must be finite");
    check(std::abs(v.pos.x) <= 1.45f && std::abs(v.pos.y) <= 1.45f && std::abs(v.pos.z) <= 0.25f,
          "silk vertex must stay inside normalized anchor envelope");
    check(std::abs(dot3(v.tangent, v.tangent) - 1.f) < 1e-3f,
          "silk tangent must be unit length");
    check(v.physRad >= kMinSilkPhysRadM - 1e-7f && v.physRad <= kMaxSilkPhysRadM + 1e-7f,
          "silk physical half-width must be hair-fine sub-100um gossamer scale");
    check(v.flex >= 0.f && v.flex <= 1.f && v.tipFade >= 0.f && v.tipFade <= 1.f,
          "silk flex and tipFade must remain in [0,1]");
    if (v.kind < 0.5f && v.tipFade <= 0.01f)
      sawTaperedAnchor = true;
    if (v.kind > 1.5f && v.kind < 2.5f && v.physRad <= 0.000040f)
      sawFineCaptureSpiral = true;
  }
  check(sawTaperedAnchor, "outer anchor guy-lines must smoothly taper tipFade to 0");
  check(sawFineCaptureSpiral, "capture spiral strands must use hair-fine <= 40um physical half-width");
  for (uint32_t idx : cat.silkIndices)
    check(idx < cat.silkVerts.size(), "silk index out of bounds");

  bool sawMicroDroplet = false;
  bool sawPrimaryPearl = false;
  for (const auto &d : cat.dewVerts) {
    check(finiteVec3f(d.center) && std::isfinite(d.flex) &&
              std::isfinite(d.radiusM) && std::isfinite(d.seed),
          "dew vertex must be finite");
    check(std::abs(d.center.x) <= 1.25f && std::abs(d.center.y) <= 1.25f,
          "dew bead must sit on web spokes/spiral");
    check(d.radiusM >= kMinDewRadM - 1e-6f && d.radiusM <= kMaxDewRadM + 1e-6f,
          "dew bead radius must remain in multi-scale crystal droplet bounds");
    check(d.flex >= 0.f && d.flex <= 1.f && d.seed >= 0.f && d.seed <= 1.f,
          "dew flex and seed must remain in [0,1]");
    if (d.radiusM < 0.00035f)
      sawMicroDroplet = true;
    if (d.radiusM > 0.00065f)
      sawPrimaryPearl = true;
  }
  check(sawMicroDroplet && sawPrimaryPearl,
        "dew catalog must span both fine micro-droplets and primary optical pearls");
  for (uint32_t idx : cat.dewIndices)
    check(idx < cat.dewVerts.size(), "dew index out of bounds");

  const SpiderMeshData spider = buildSpiderMeshCpu();
  check(spider.verts.size() > 900 && spider.indices.size() > 3000 && spider.indices.size() % 3 == 0,
        "macro-grade articulated orb-weaver spider mesh must be richly tessellated");
  for (const auto &v : spider.verts) {
    check(finiteVec3f(v.pos) && finiteVec3f(v.normal) && finiteVec3f(v.uvMat) &&
              std::isfinite(v.ax) && std::isfinite(v.ay) &&
              std::isfinite(v.az) && std::isfinite(v.aw),
          "spider vertex attributes must be strictly finite");
    check(std::abs(v.pos.x) < 0.03f && std::abs(v.pos.y) < 0.03f && std::abs(v.pos.z) < 0.02f,
          "spider mesh must remain true millimetre orb-weaver scale");
    check(std::abs(dot3(v.normal, v.normal) - 1.f) < 1e-3f,
          "spider normal must be unit length");
  }
  for (uint32_t idx : spider.indices)
    check(idx < spider.verts.size(), "spider index out of bounds");
}

void testMacroHeroWebSelectionAndFraming() {
  OrbWebPlacement a{}, b{};
  a.hasSpider = false;
  a.hubWorldPos = {0.0, 600010.35, 1.0};
  a.right = {1.f, 0.f, 0.f};
  a.up = {0.f, 1.f, 0.f};
  a.normal = {0.f, 0.f, 1.f};
  a.radiusM = 0.12f;

  b = a;
  b.hasSpider = true;
  b.hubWorldPos = {0.05, 600010.35, 1.25};

  std::vector<OrbWebPlacement> webs{a, b};
  OrbWebPlacement picked{};
  const Vec3d refEye{0.0, 600010.30, 0.0};
  const Vec3f refFwd{0.f, 0.f, 1.f};
  check(selectHeroWebNear(webs, refEye, refFwd, picked),
        "selectHeroWebNear must locate a foreground orb web");
  check(picked.hasSpider,
        "selectHeroWebNear must prefer a spider-occupied foreground hero web");

  const MacroWebFraming f = computeMacroWebFraming(picked, refEye, 0.235f, 0.24f, -0.08f);
  check(finiteVec3d(f.eyeWorldPos) && finiteVec3d(f.targetWorldPos),
        "macro framing coordinates must be finite");
  const double dx = f.eyeWorldPos.x - picked.hubWorldPos.x;
  const double dy = f.eyeWorldPos.y - picked.hubWorldPos.y;
  const double dz = f.eyeWorldPos.z - picked.hubWorldPos.z;
  const double eyeHubDist = std::sqrt(dx * dx + dy * dy + dz * dz);
  check(std::abs(eyeHubDist - 0.235) < 1e-3,
        "macro camera must sit at requested 0.235 m inspection distance from hub");
  // Camera must remain on the same side of the web as the reference woodland-floor eye
  check(dz < 0.0, "macro camera must frame the web from the reference-eye side");
}

} // namespace

int main() {
  testDistanceFadeAndNaNGuards();
  testBiomeAndMoistureGating();
  testDeterminismHeightClampingAndClearanceCutoff();
  testProceduralGeometryFinitenessAndTopology();
  testMacroHeroWebSelectionAndFraming();
  std::printf("planet_micro_gossamer_test: ALL PASS\n");
  return 0;
}
