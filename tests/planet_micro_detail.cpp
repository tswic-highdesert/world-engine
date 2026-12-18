#define PLANET_POST_CPU_ONLY
#define PLANET_MICRO_DETAIL_CPU_ONLY
#define PLANET_MICRO_SPECIMEN_PACKAGES
#include "planet_post.hpp"
#include "planet_micro_detail.hpp"
#include "planet_drawn_ground.hpp"
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <vector>

using namespace planet;
using namespace planet::micro_detail;

namespace {

void check(bool cond, const char *msg) {
  if (!cond)
    throw std::runtime_error(std::string("planet_micro_detail_test failed: ") + msg);
}

void testDeterministicCellHashing() {
  const uint32_t h0 = hashWorldCell(2, 1048576, -987654, 0u);
  const uint32_t h1 = hashWorldCell(2, 1048576, -987654, 0u);
  check(h0 == h1, "identical cell coords must hash identically");

  const uint32_t hDiffSlot = hashWorldCell(2, 1048576, -987654, 1u);
  const uint32_t hDiffX = hashWorldCell(2, 1048577, -987654, 0u);
  const uint32_t hDiffZ = hashWorldCell(2, 1048576, -987653, 0u);
  const uint32_t hDiffFace = hashWorldCell(3, 1048576, -987654, 0u);
  check(h0 != hDiffSlot && h0 != hDiffX && h0 != hDiffZ && h0 != hDiffFace,
        "distinct cell coordinates/slots/faces must produce distinct hashes");

  // Uniformity sanity check across 4096 cells
  double mean = 0.0;
  for (int64_t cx = -32; cx < 32; ++cx) {
    for (int64_t cz = -32; cz < 32; ++cz) {
      float u = hashFloat01(hashWorldCell(4, cx, cz, 0u), 0u);
      check(u >= 0.f && u < 1.f, "hashFloat01 must stay in [0, 1)");
      mean += double(u);
    }
  }
  mean /= 4096.0;
  check(mean > 0.46 && mean < 0.54, "cell hash distribution must stay well-balanced");

  // Cube-face projection round-trip accuracy across all 6 faces
  const std::array<std::array<double, 3>, 6> dirs{{
      {0.92, 0.25, -0.30}, {-0.88, -0.31, 0.36}, {0.22, 0.94, -0.26},
      {-0.18, -0.95, 0.25}, {0.28, -0.24, 0.93}, {-0.26, 0.30, -0.92},
  }};
  for (const auto &raw : dirs) {
    double len = std::sqrt(raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2]);
    double dx = raw[0] / len, dy = raw[1] / len, dz = raw[2] / len;
    auto c = projectToCubeMetres(dx, dy, dz, 600000.0);
    double ox, oy, oz;
    unprojectFromCubeMetres(c.face, c.uM, c.vM, 600000.0, ox, oy, oz);
    double errM = std::sqrt((dx - ox) * (dx - ox) + (dy - oy) * (dy - oy) +
                            (dz - oz) * (dz - oz)) *
                  600000.0;
    check(errM < 1e-4, "cube-face project/unproject round-trip must preserve sub-mm accuracy");
  }
}

void testDistanceFadeWeights() {
  check(distanceFadeWeight(0.0f) == 1.0f, "fade at 0 m must be 1.0");
  check(distanceFadeWeight(0.5f) == 1.0f, "fade at 0.5 m must be 1.0");
  check(distanceFadeWeight(3.0f) == 1.0f, "fade at 3.0 m start must be 1.0");

  float prev = 1.0f;
  for (int i = 1; i < 12; ++i) {
    float d = 3.0f + float(i) * 0.1f;
    float w = distanceFadeWeight(d);
    check(w < prev && w > 0.f, "fade across (3.0 m, 4.2 m) must strictly decrease");
    prev = w;
  }
  const float mid = distanceFadeWeight(3.6f);
  check(std::abs(mid - 0.5f) < 1e-4f, "fade midpoint at 3.6 m must be 0.5");

  check(distanceFadeWeight(4.2f) == 0.0f, "fade at 4.2 m must be strictly 0.0");
  check(distanceFadeWeight(8.0f) == 0.0f, "fade beyond 4.2 m must be strictly 0.0");
  check(distanceFadeWeight(-0.5f) == 0.0f, "fade for negative distance must be 0.0");
  check(distanceFadeWeight(std::numeric_limits<float>::quiet_NaN()) == 0.0f,
        "fade for NaN must be 0.0");
}

void testBiomeGatedSelection() {
  // 1. Woodland floor: must emit woodland micro-props (needles/twigs, bark,
  //    fungi, moss sporophytes, damp pebbles, dew sprouts), zero desert salt/shells.
  BiomeFactors wl{};
  wl.woodland = 0.95f;
  int wlCount = 0, wlDewCount = 0;
  for (int i = 0; i < 600; ++i) {
    uint32_t h = hashWorldCell(4, i, i * 3 - 7, 0u);
    auto sel = selectMicroProp(h, wl, 0.05f, 0.72f, 0.65f, 25.f);
    if (!sel.valid) continue;
    ++wlCount;
    check(sel.kind != MeshKind::DesiccationCurl &&
              sel.kind != MeshKind::GritPebbleScatter &&
              sel.kind != MeshKind::ShellBarnacleCluster &&
              sel.kind != MeshKind::WetRiverPebbleCluster,
          "woodland floor must not spawn desert or coastal micro-props");
    if (sel.dewStrength > 0.2f)
      ++wlDewCount;
  }
  check(wlCount > 200, "woodland floor must spawn dense micro-detail");
  check(wlDewCount > 25, "moist sunlit woodland must produce micro dew-bead glints");

  // 2. Desert salt pan: must strongly emit crystalline halite desiccation curls.
  BiomeFactors salt{};
  salt.desert = 0.95f;
  salt.saltPan = 0.92f;
  int saltCount = 0, saltCurls = 0;
  for (int i = 0; i < 600; ++i) {
    uint32_t h = hashWorldCell(1, i - 200, i * 5, 0u);
    auto sel = selectMicroProp(h, salt, 0.02f, 0.05f, 0.85f, 40.f);
    if (!sel.valid) continue;
    ++saltCount;
    check(sel.kind != MeshKind::PineNeedleTwigCluster &&
              sel.kind != MeshKind::MiniShelfFungiSprout &&
              sel.kind != MeshKind::ShellBarnacleCluster,
          "desert salt pan must not spawn woodland or coastal micro-props");
    if (sel.kind == MeshKind::DesiccationCurl && sel.saltMode > 0.8f)
      ++saltCurls;
  }
  check(saltCount > 150 && saltCurls > saltCount / 2,
        "halite salt pan must strongly select crystalline salt desiccation curls");

  // 3. Highlands steep rock ledge: must emit rock lichen flecks.
  BiomeFactors hl{};
  hl.highlands = 0.92f;
  int lichenCount = 0;
  for (int i = 0; i < 500; ++i) {
    uint32_t h = hashWorldCell(0, i + 40, -i * 2, 0u);
    auto sel = selectMicroProp(h, hl, 0.45f, 0.25f, 0.70f, 800.f);
    if (sel.valid && sel.kind == MeshKind::LichenFleckCluster)
      ++lichenCount;
  }
  check(lichenCount > 80, "steep highland rock ledges must spawn lichen flecks");

  // 4. Riparian/coast wet waterline: wet river pebbles & shell/barnacles; zero deep underwater.
  BiomeFactors rip{};
  rip.riparianCoast = 0.95f;
  int ripPebbles = 0, ripShells = 0;
  for (int i = 0; i < 600; ++i) {
    uint32_t h = hashWorldCell(2, i, -i - 10, 0u);
    auto sub = selectMicroProp(h, rip, 0.04f, 0.95f, 0.50f, -0.25f);
    check(!sub.valid, "deep underwater cells must reject land micro-props");
    auto sel = selectMicroProp(h, rip, 0.05f, 0.92f, 0.55f, 0.08f);
    if (!sel.valid) continue;
    check(sel.kind == MeshKind::WetRiverPebbleCluster ||
              sel.kind == MeshKind::ShellBarnacleCluster,
          "wet waterline edge must strictly spawn wet pebbles or shells/barnacles");
    if (sel.kind == MeshKind::WetRiverPebbleCluster) ++ripPebbles;
    if (sel.kind == MeshKind::ShellBarnacleCluster) ++ripShells;
  }
  check(ripPebbles > 100 && ripShells > 60,
        "riparian shoreline must spawn both wet river pebbles and shell/barnacle clusters");

  // 5. Heavy snow suppresses ground scatter density sharply.
  BiomeFactors snowy = wl;
  snowy.snow = 1.0f;
  int snowCount = 0;
  for (int i = 0; i < 600; ++i) {
    uint32_t h = hashWorldCell(4, i, i * 3 - 7, 0u);
    if (selectMicroProp(h, snowy, 0.05f, 0.4f, 0.5f, 25.f).valid)
      ++snowCount;
  }
  check(snowCount < wlCount / 4, "heavy snowpack must strongly thin micro-detail scatter");
}

void testMacroDofActivationThreshold() {
  // Guaranteed strictly 0.0 at >= 1.0 m (and >= 0.85 m threshold) for standing/walking/flight!
  check(macroDofActivation(1.0f) == 0.0f, "macro DoF must be strictly 0.0 at 1.0 m");
  check(macroDofActivation(1.5f) == 0.0f, "macro DoF must be strictly 0.0 at 1.5 m");
  check(macroDofActivation(5.0f) == 0.0f, "macro DoF must be strictly 0.0 at 5.0 m");
  check(macroDofActivation(250.0f) == 0.0f, "macro DoF must be strictly 0.0 at vista distance");
  check(macroDofActivation(0.85f) == 0.0f, "macro DoF must be strictly 0.0 at 0.85 m threshold");
  check(macroDofActivation(0.0f) == 0.0f, "macro DoF must be 0.0 at 0.0 m");
  check(macroDofActivation(-2.0f) == 0.0f, "macro DoF must be 0.0 for negative distance");
  check(macroDofActivation(std::numeric_limits<float>::quiet_NaN()) == 0.0f,
        "macro DoF must be 0.0 for NaN");

  // Smooth monotonic ramp strictly below 0.85 m down to 0.24 m.
  float w75 = macroDofActivation(0.75f);
  float w55 = macroDofActivation(0.55f);
  float w35 = macroDofActivation(0.35f);
  float w20 = macroDofActivation(0.20f);
  check(w75 > 0.0f && w75 < 0.20f, "macro DoF at 0.75 m should be subtle > 0");
  check(w55 > w75 && w55 < 0.65f, "macro DoF at 0.55 m should ramp smoothly");
  check(w35 > w55 && w35 < 1.0f, "macro DoF at 0.35 m should continue ramping smoothly");
  check(w20 == 1.0f, "macro DoF at 0.20 m should reach full 1.0 activation");
}

void testSpecimenMapping() {
  // Each cooked specimen replaces exactly the stamps it was built for.
  check(specimenFor(MeshKind::GritPebbleScatter, 0.f) == int(SpecimenId::DesertPebbleCluster),
        "desert grit must map to the desert pebble cluster");
  check(specimenFor(MeshKind::DesiccationCurl, 1.f) == int(SpecimenId::CrackedSaltPlate),
        "halite curls must map to the cracked salt plate");
  check(specimenFor(MeshKind::DesiccationCurl, 0.f) == -1,
        "mud desiccation curls must stay procedural");
  check(specimenFor(MeshKind::BarkChipFlake, 0.f) == int(SpecimenId::WoodlandBarkFlake),
        "bark chips must map to the bark flake");
  check(specimenFor(MeshKind::MiniShelfFungiSprout, 0.f) == int(SpecimenId::MicroShelfFungus),
        "mini fungi must map to the shelf fungus");
  check(specimenFor(MeshKind::MiniShelfFungiSprout, 0.f, 0.75f) == -1,
        "half the mini fungi clusters must stay capped mushrooms");
  check(specimenFor(MeshKind::GritPebbleScatter, 0.f, 0.75f) ==
            int(SpecimenId::DesertPebbleCluster),
        "the fungus variant split must not touch other specimens");
  check(specimenFor(MeshKind::WetRiverPebbleCluster, 0.f) == int(SpecimenId::RiverCobbleWet) &&
            specimenFor(MeshKind::DampPebbleCluster, 0.f) == int(SpecimenId::RiverCobbleWet),
        "wet and damp pebbles must map to the river cobbles");
  for (MeshKind k : {MeshKind::PineNeedleTwigCluster, MeshKind::MossSporophyteStalks,
                     MeshKind::DewBladeSprout, MeshKind::LichenFleckCluster,
                     MeshKind::DryGrassHusk, MeshKind::ShellBarnacleCluster})
    check(specimenFor(k, 1.f) == -1, "soft or foliage stamps must stay procedural");

  // Fallback: with no specimen loaded every instance draws its procedural stamp.
  for (int k = 0; k < kMeshKindCount; ++k)
    for (float d : {0.2f, 1.0f, 2.5f, 4.1f})
      check(drawBucket(MeshKind(k), 1.f, d, 0u) == k,
            "missing specimens must fall back to the procedural stamp");

  // Loaded specimens switch LOD at the published distance.
  const uint32_t all = (1u << kSpecimenCount) - 1u;
  const int pebble = int(SpecimenId::DesertPebbleCluster);
  check(drawBucket(MeshKind::GritPebbleScatter, 0.f, 0.6f, all) ==
            kMeshKindCount + pebble * kSpecimenLods,
        "near specimens must draw LOD0");
  check(drawBucket(MeshKind::GritPebbleScatter, 0.f, kSpecimenLod1DistM + 0.1f, all) ==
            kMeshKindCount + pebble * kSpecimenLods + 1,
        "far specimens must draw LOD1");
  check(drawBucket(MeshKind::GritPebbleScatter, 0.f, 0.6f, all & ~(1u << pebble)) ==
            int(MeshKind::GritPebbleScatter),
        "one missing specimen must not affect the others' fallback");
  for (int k = 0; k < kMeshKindCount; ++k)
    for (float d : {0.2f, 3.9f}) {
      const int b = drawBucket(MeshKind(k), 1.f, d, all);
      check(b >= 0 && b < kDrawBucketCount, "draw bucket must stay in range");
    }
}

// Validates the committed packages when they exist; a checkout without the
// LFS payloads still passes on the procedural fallback.
void testCookedSpecimenPackages(const std::filesystem::path &root) {
  namespace fs = std::filesystem;
  const fs::path dir = root / "assets/micro-world/cooked";
  int found = 0;
  for (int s = 0; s < kSpecimenCount; ++s) {
    const fs::path path = specimenPath(dir, s);
    if (!fs::exists(path))
      continue;
    std::ifstream probe(path, std::ios::binary);
    char magic[8]{};
    probe.read(magic, 8);
    if (std::string(magic, 7) != "CWEPBR1")
      continue; // Git LFS pointer, not the payload
    const auto pkg = pbr_asset::Package::load(path, false);
    const std::string why = specimenPackageProblem(pkg, false);
    if (!why.empty())
      throw std::runtime_error(std::string("planet_micro_detail_test failed: ") +
                               kSpecimenSpecs[size_t(s)].slug + ": " + why);
    const float fit = specimenFitScale(pkg, s);
    check(fit > 0.2f && fit < 5.f, "specimen footprint fit must be a modest rescale");

    // Place LOD0 the way the bubble does: specimenLocal, then the left-handed
    // instance frame from populate(). Triangles must stay front-facing outward,
    // or gl_FrontFacing flips every normal and the specimen renders black.
    const V3 up = unit(V3{0.3f, 1.f, 0.2f});
    const V3 right = unit(cross(V3{0.f, 0.f, 1.f}, up));
    const V3 fwd = cross(up, right);
    auto place = [&](V3 v) {
      const V3 l = specimenLocal(v);
      return right * l.x + up * l.y + fwd * l.z;
    };
    int outward = 0, total = 0;
    const auto &lod0 = pkg.lods[0];
    for (uint32_t m = 0; m < lod0.submeshCount; ++m) {
      const auto &sm = pkg.submeshes[lod0.firstSubmesh + m];
      for (uint32_t t = 0; t + 2 < sm.indexCount; t += 3) {
        const auto &a = pkg.vertices[pkg.indices[sm.firstIndex + t]];
        const auto &b = pkg.vertices[pkg.indices[sm.firstIndex + t + 1]];
        const auto &c = pkg.vertices[pkg.indices[sm.firstIndex + t + 2]];
        const V3 face = cross(place(b.pos) - place(a.pos), place(c.pos) - place(a.pos));
        const V3 n = place(a.normal) + place(b.normal) + place(c.normal);
        outward += dot(face, n) > 0.f;
        ++total;
      }
    }
    check(total > 0 && outward * 10 > total * 9,
          "placed specimen triangles must wind counter-clockwise around their normals");
    ++found;
  }
  std::printf("planet_micro_detail_test: %d/%d cooked specimens validated\n", found,
              kSpecimenCount);
}

void testMicroPomDistanceFade() {
  // Strictly 1.0 at <= 3.5 m, smooth monotonic decay across (3.5 m, 6.0 m),
  // and strictly 0.0 at >= 6.0 m (and 6.5 m+) for zero vista cost/drift.
  check(pomDistanceFade(0.0f) == 1.0f, "POM fade at 0.0 m must be 1.0");
  check(pomDistanceFade(0.35f) == 1.0f, "POM fade at 0.35 m must be 1.0");
  check(pomDistanceFade(3.5f) == 1.0f, "POM fade at 3.5 m start must be 1.0");

  float prev = 1.0f;
  for (int i = 1; i < 25; ++i) {
    float d = 3.5f + float(i) * 0.1f;
    float w = pomDistanceFade(d);
    check(w < prev && w > 0.0f, "POM fade across (3.5 m, 6.0 m) must strictly decrease");
    prev = w;
  }
  check(std::abs(pomDistanceFade(4.75f) - 0.5f) < 1e-4f,
        "POM fade midpoint at 4.75 m must be 0.5");
  check(pomDistanceFade(5.9f) > 0.0f && pomDistanceFade(5.9f) < 0.05f,
        "POM fade at 5.9 m must stay active > 0");
  check(pomDistanceFade(6.0f) == 0.0f, "POM fade at 6.0 m must be strictly 0.0");
  check(pomDistanceFade(6.5f) == 0.0f, "POM fade at 6.5 m must be strictly 0.0");
  check(pomDistanceFade(25.0f) == 0.0f, "POM fade at vista range must be strictly 0.0");
  check(pomDistanceFade(-1.0f) == 0.0f, "POM fade for negative distance must be 0.0");
  check(pomDistanceFade(std::numeric_limits<float>::quiet_NaN()) == 0.0f,
        "POM fade for NaN must be 0.0");
}

void testMicroPomRaymarchStabilityAndBounds() {
  const std::array<PomBiomeWeights, 5> profiles{{
      {1.f, 0.f, 0.f, 0.f}, // desert sand
      {0.f, 1.f, 0.f, 0.f}, // desert salt
      {0.f, 0.f, 1.f, 0.f}, // riparian shore
      {0.f, 0.f, 0.f, 1.f}, // woodland/jungle floor
      {0.25f, 0.25f, 0.25f, 0.25f}, // blended transition
  }};

  // Beyond 6.0 m must early-out as inactive with zero offset and flat normal.
  for (const auto &w : profiles) {
    auto farRes = marchMicroPom(1.2f, -0.8f, 6.5f, 0.6f, 0.4f, 0.5f, w);
    check(!farRes.active && farRes.du == 0.f && farRes.dv == 0.f && farRes.ny == 1.f,
          "POM beyond 6.0 m must early-out cleanly");
  }

  // Sweep close ranges and steep-to-grazing view angles (including extreme grazing).
  const std::array<float, 4> ranges{0.30f, 1.5f, 4.2f, 5.8f};
  const std::array<float, 4> cosines{0.92f, 0.48f, 0.18f, 0.05f};
  for (const auto &w : profiles) {
    for (float r : ranges) {
      for (float nv : cosines) {
        float vt = std::sqrt(std::max(0.f, 1.f - nv * nv));
        auto res = marchMicroPom(2.37f, -4.11f, r, vt * 0.8f, vt * 0.6f, nv, w);
        check(res.active, "POM within < 6.0 m and valid grazing angle must be active");
        check(std::isfinite(res.hitT) && res.hitT >= 0.f && res.hitT <= 1.f,
              "POM raymarch hitT must stay strictly within [0, 1]");
        check(std::isfinite(res.height) && res.height >= 0.f && res.height <= 1.f,
              "POM sampled height must stay within [0, 1]");
        // Max parallax offset must stay tightly bounded even at extreme grazing view!
        float shiftLen = std::hypot(res.du, res.dv);
        float maxBound = (kPomDepthSaltM / kPomMinViewCos) * 1.05f;
        check(std::isfinite(shiftLen) && shiftLen <= maxBound,
              "POM parallax UV offset must stay strictly bounded at grazing view");
        float nLen = std::sqrt(res.nx * res.nx + res.ny * res.ny + res.nz * res.nz);
        check(std::isfinite(nLen) && std::abs(nLen - 1.f) < 1e-4f && res.ny > 0.f,
              "POM micro-normal must stay unit-length and upper-hemisphere");
        check(res.cavityAo >= 0.15f && res.cavityAo <= 1.2f,
              "POM cavity AO must stay in physical range");
      }
    }
  }
}

void testMicroPomBiomeProfiles() {
  // 1. Desert sand: organic sinuous bifurcating ripples with non-trivial relief
  //    variance, asymmetric windward vs leeward slopes, and zero straight-line periodicity.
  PomBiomeWeights sandW{1.f, 0.f, 0.f, 0.f};
  float sandMin = 1.f, sandMax = 0.f;
  float maxPosSlope = 0.f, maxNegSlope = 0.f;
  for (int i = 0; i < 400; ++i) {
    float v = float(i) * 0.0025f;
    float h0 = evaluatePomSurface(0.35f, v, sandW, 1.f, 0.f).height;
    float h1 = evaluatePomSurface(0.35f, v + 0.0025f, sandW, 1.f, 0.f).height;
    sandMin = std::min(sandMin, h0);
    sandMax = std::max(sandMax, h0);
    float dh = (h1 - h0) / 0.0025f;
    maxPosSlope = std::max(maxPosSlope, dh);
    maxNegSlope = std::max(maxNegSlope, -dh);
  }
  check(sandMax - sandMin > 0.30f, "desert sand POM must have crisp ripple height amplitude");
  check(std::abs(maxPosSlope - maxNegSlope) > 0.20f * std::min(maxPosSlope, maxNegSlope),
        "desert sand ripples must be genuinely asymmetric (windward vs leeward slope)");
  // Non-periodicity check: heights along a straight line parallel to mean crest must vary organically.
  float crestDiffSum = 0.f;
  for (int i = 0; i < 120; ++i) {
    float v = float(i) * 0.01f;
    float a = evaluatePomSurface(0.20f, v, sandW, 1.f, 0.f).height;
    float b = evaluatePomSurface(0.75f, v, sandW, 1.f, 0.f).height;
    crestDiffSum += std::abs(a - b);
  }
  check(crestDiffSum / 120.f > 0.08f,
        "desert sand ripples must meander/bifurcate organically (no straight ruler periodicity)");

  // 2. Desert salt flat: must produce recessed low-height high-fissure mud-crack seams
  //    contrasting sharply against raised crystalline salt crust plates.
  PomBiomeWeights saltW{0.f, 1.f, 0.f, 0.f};
  int seamCount = 0, plateCount = 0;
  float seamHeightSum = 0.f, plateHeightSum = 0.f;
  float seamAoSum = 0.f, plateAoSum = 0.f;
  for (int j = 0; j < 24; ++j) {
    for (int i = 0; i < 24; ++i) {
      auto d = evaluatePomSurface(float(i) * 0.025f, float(j) * 0.025f, saltW);
      if (d.fissure > 0.55f) {
        ++seamCount;
        seamHeightSum += d.height;
        seamAoSum += d.cavityAo;
      } else if (d.fissure < 0.05f) {
        ++plateCount;
        plateHeightSum += d.height;
        plateAoSum += d.cavityAo;
      }
    }
  }
  check(seamCount > 15 && plateCount > 200,
        "salt flat POM must generate polygonal evaporite crack seams and crust plates");
  check((seamHeightSum / float(seamCount)) < (plateHeightSum / float(plateCount)) - 0.30f,
        "salt mud-crack seams must be deeply recessed below salt crust plates");
  check((seamAoSum / float(seamCount)) < (plateAoSum / float(plateCount)) - 0.35f,
        "salt mud-crack seams must have strong recessed cavity darkening");

  // 3. Riparian shore: damp silt ripples & wet recessed hollows must correlate
  //    glossy meniscus pooling strictly with lower heights.
  PomBiomeWeights ripW{0.f, 0.f, 1.f, 0.f};
  int menCount = 0, dryRidgeCount = 0;
  float menHSum = 0.f, ridgeHSum = 0.f;
  for (int j = 0; j < 20; ++j) {
    for (int i = 0; i < 20; ++i) {
      auto d = evaluatePomSurface(float(i) * 0.022f, float(j) * 0.022f, ripW, 1.f, 0.f, 0.f, 0.85f);
      if (d.meniscus > 0.6f) {
        ++menCount;
        menHSum += d.height;
      } else if (d.meniscus < 0.05f) {
        ++dryRidgeCount;
        ridgeHSum += d.height;
      }
    }
  }
  check(menCount > 20 && dryRidgeCount > 40,
        "riparian POM must balance glossy meniscus depressions with raised wet silt/gravel");
  check((menHSum / float(menCount)) < (ridgeHSum / float(dryRidgeCount)) - 0.15f,
        "riparian meniscus specular must pool strictly inside recessed micro-depressions");

  // 4. Woodland / jungle floor: rich humus/moss height & cavity AO contrast.
  PomBiomeWeights forW{0.f, 0.f, 0.f, 1.f};
  float fMin = 1.f, fMax = 0.f, aoMin = 2.f, aoMax = 0.f;
  for (int j = 0; j < 20; ++j) {
    for (int i = 0; i < 20; ++i) {
      auto d = evaluatePomSurface(float(i) * 0.028f, float(j) * 0.028f, forW, 1.f, 0.f, 0.5f, 0.7f);
      fMin = std::min(fMin, d.height);
      fMax = std::max(fMax, d.height);
      aoMin = std::min(aoMin, d.cavityAo);
      aoMax = std::max(aoMax, d.cavityAo);
    }
  }
  check(fMax - fMin > 0.35f && aoMax - aoMin > 0.35f,
        "woodland/jungle floor POM must produce tactile humus/moss depth & cavity AO range");
}

// Painted brine on evaporite pans is pigment, not water. The scatter tests a
// conservative CPU copy of the shader's brine mask so no plate rests on it.
void testDryCrustGate() {
  // The quantized dune-wind axes give the shader a whole-metre chart origin.
  const float oU = 181248.f, oV = -402432.f;
  const float grainSteps[3]{0.f, .5f, 1.f};

  // The copied lattice noise and polygon cells stay in range and repeat exactly.
  for (int i = 0; i < 400; ++i) {
    const float x = -37.f + .731f * float(i), y = 19.f - .417f * float(i);
    const float g = crustGrowthVal(x, y);
    check(g >= 0.f && g <= 1.f && g == crustGrowthVal(x, y), "crust lattice noise must be stable in [0, 1]");
    const CrustCell c = crustHaliteCell(x, y, oU, oV, .23f);
    check(c.edgeM >= 0.f && c.edgeM < 8.f && c.mineral >= 0.f && c.mineral <= 1.f,
          "crust polygon cell must return a bounded seam distance and hash");
  }

  // Survey a 48 m square of pan. It must hold both brine and dry crust, and
  // the bound must cover the mask for every value the grain texture can take.
  const float stepM = .08f;
  const int side = 600;
  int wet = 0, dryBound = 0;
  float wettestU = 0.f, wettestV = 0.f, wettest = -1.f;
  for (int j = 0; j < side; ++j)
    for (int i = 0; i < side; ++i) {
      const float u = stepM * float(i), v = stepM * float(j);
      const float nominal = evaporiteBrineMask(oU, oV, u, v, CrustGrain{});
      const float bound = evaporiteBrineBound(oU, oV, u, v);
      wet += nominal > kBrineVisibleMask;
      dryBound += bound <= kBrineRejectMask;
      if (nominal > wettest) {
        wettest = nominal;
        wettestU = u;
        wettestV = v;
      }
      if ((i + 3 * j) % 7 == 0)
        for (float crystal : grainSteps)
          for (float powder : grainSteps)
            check(evaporiteBrineMask(oU, oV, u, v, CrustGrain{crystal, crystal, powder}) <=
                      bound + 1e-5f,
                  "the brine bound must cover the mask for every grain value");
    }
  const float cells = float(side) * float(side);
  check(float(wet) > .03f * cells && float(wet) < .60f * cells,
        "the surveyed pan must hold open brine and dry crust");
  check(float(dryBound) > .25f * cells, "the conservative bound must leave dry crust to build on");
  check(wettest > .9f && !evaporiteCrustIsDry(oU, oV, wettestU, wettestV, 0.f),
        "a point in open brine must fail the dry-crust gate");

  // Replay the scatter lattice with the largest cooked salt plate. Every
  // plate that passes the gate must have no visible brine anywhere under it,
  // both where the chart lies flat on the ground and where it foreshortens it.
  const float plateR = propFootprintRadiusM(MeshKind::DesiccationCurl, 1.f, 1.42f);
  check(plateR >= .5f * 1.42f * kSpecimenSpecs[size_t(SpecimenId::CrackedSaltPlate)].footprintM,
        "the gate radius must cover the cooked salt plate at full scale");
  const CrustGroundAxes charts[2]{{}, {.62f, .31f, -.28f, .55f}};
  for (const CrustGroundAxes &ground : charts) {
    int kept = 0, rejected = 0;
    for (int64_t cz = 0; cz < 110; ++cz)
      for (int64_t cx = 0; cx < 110; ++cx)
        for (uint32_t slot = 0; slot < 2u; ++slot) {
          const uint32_t h = hashWorldCell(2, cx, cz, slot);
          const float u = float((double(cx) + .08 + .84 * double(hashFloat01(h, 10u))) * kCellSizeM);
          const float v = float((double(cz) + .08 + .84 * double(hashFloat01(h, 11u))) * kCellSizeM);
          if (!evaporiteCrustIsDry(oU, oV, u, v, plateR, ground)) {
            ++rejected;
            continue;
          }
          ++kept;
          for (int ring = 0; ring <= 4; ++ring) {
            const float r = plateR * float(ring) / 4.f;
            const int spokes = ring == 0 ? 1 : 16;
            for (int k = 0; k < spokes; ++k) {
              const float a = 6.2831853f * (float(k) + .37f * float(ring)) / float(spokes);
              const float ca = r * std::cos(a), sa = r * std::sin(a);
              const float su = u + ca * ground.aU + sa * ground.bU;
              const float sv = v + ca * ground.aV + sa * ground.bV;
              // The mask peaks at one of the two grain extremes: widest gaps or fullest lagoons.
              check(evaporiteBrineMask(oU, oV, su, sv, CrustGrain{1.f, 1.f, 1.f}) < kBrineVisibleMask &&
                        evaporiteBrineMask(oU, oV, su, sv, CrustGrain{0.f, 0.f, 1.f}) < kBrineVisibleMask,
                    "a salt plate that passes the dry-crust gate must not overlap visible brine");
            }
          }
        }
    check(rejected > (kept + rejected) / 20, "the dry-crust gate must reject plates over brine");
    check(kept > (kept + rejected) / 4, "the dry-crust gate must keep plates on dry crust");
    std::printf("planet_micro_detail_test: dry-crust gate kept %d of %d salt plates\n", kept,
                kept + rejected);
  }
}

// Salt plates on a pan: each on the middle of its own crust tile, clear of the
// fissures between tiles and of painted brine, and still plentiful.
void testSaltPlateSeating() {
  const float oU = 181248.f, oV = -402432.f;
  const float footprintM = kSpecimenSpecs[size_t(SpecimenId::CrackedSaltPlate)].footprintM;

  // The copied tile lattice. Walking to a tile's seed must arrive on it, and
  // the seed must be the point the shader's own seam distance calls the
  // middle: as far from the nearest fissure as half the way to a neighbour.
  int nearFissure = 0, probes = 0;
  for (int i = 0; i < 4000; ++i) {
    const double u = double(oU) + 3.1 + .0731 * i, v = double(oV) - 7.7 + .0419 * i;
    const SaltTile tile = saltTileAt(saltLatticeAt(u, v));
    check(tile.edgeM >= 0.f && tile.inradiusM > 0.f && tile.inradiusM < .2f &&
              tile.hash >= 0.f && tile.hash <= 1.f,
          "a salt tile must report bounded seam distances and hash");
    double cu = u, cv = v;
    check(saltTileCentre(tile, cu, cv), "the walk to a salt tile's seed must converge");
    check(std::hypot(cu - u, cv - v) < .30, "a salt tile's seed must lie within a tile of the point");
    const SaltLattice at = saltLatticeAt(cu, cv);
    check(std::hypot(at.x - tile.seedX, at.y - tile.seedY) < .0006 * kSaltTilesPerM,
          "the walk must end within half a millimetre of the seed");
    const SaltTile there = saltTileAt(at);
    check(there.cellX == tile.cellX && there.cellY == tile.cellY,
          "the seed of a salt tile must lie on that tile");
    check(std::abs(there.edgeM - tile.inradiusM) < .0007f,
          "at its seed a tile's seam distance must equal its inradius");
    const float sink = saltTileTopBelowMeshM(tile);
    check(sink >= 0.f && sink <= kSaltReliefDepthM, "a tile's top must lie within the relief depth");
    nearFissure += tile.edgeM < .02f;
    ++probes;
  }
  check(nearFissure > probes / 5,
        "untreated spots must often fall near a fissure, or seating has nothing to fix");

  // Replay the scatter over 28 m of pan the way populate() does: up to
  // kCrustSeatAttempts spots per slot, one plate per tile.
  for (int attempts : {1, kCrustSeatAttempts}) {
    std::vector<uint64_t> taken;
    int slots = 0, kept = 0, shrunk = 0;
    for (int64_t cz = 0; cz < 110; ++cz)
      for (int64_t cx = 0; cx < 110; ++cx)
        for (uint32_t slot = 0; slot < 2u; ++slot) {
          const uint32_t h = hashWorldCell(2, cx, cz, slot);
          const float scale = .80f + .62f * hashFloat01(h, 2u);
          ++slots;
          for (int attempt = 0; attempt < attempts; ++attempt) {
            double fx, fz;
            scatterSlotSpot(h, attempt, fx, fz);
            check(fx >= .08 && fx <= .92 && fz >= .08 && fz <= .92,
                  "every spot a slot tries must stay inside its scatter cell");
            const double u = double(oU) + (double(cx) + fx) * kCellSizeM;
            const double v = double(oV) + (double(cz) + fz) * kCellSizeM;
            SaltPlateSeat seat;
            if (!seatSaltPlate(u, v, footprintM, scale, seat) ||
                std::find(taken.begin(), taken.end(), seat.tile) != taken.end())
              continue;
            const float su = float(seat.chartU - double(oU)), sv = float(seat.chartV - double(oV));
            const float plateR = propFootprintRadiusM(MeshKind::DesiccationCurl, 1.f, seat.scale);
            if (!evaporiteCrustIsDry(oU, oV, su, sv, plateR))
              continue;
            taken.push_back(seat.tile);
            ++kept;
            shrunk += seat.scale < scale;

            const SaltTile tile = saltTileAt(saltLatticeAt(seat.chartU, seat.chartV));
            check(seat.scale >= kSaltPlateMinScale && seat.scale <= scale,
                  "a seated plate must keep a scale between the floor and its own");
            check(.5f * footprintM * seat.scale <= tile.inradiusM + kSaltPlateOverhangM + 1e-4f,
                  "a seated plate must not reach past the fissure around its tile");
            check(tile.edgeM > .5f * footprintM * kSaltPlateMinScale - kSaltPlateOverhangM - .001f,
                  "a seated plate's centre must stand clear of every fissure");
            check(seat.sinkM >= 0.f && seat.sinkM <= .012f,
                  "a seated plate must rest on the top of its tile, not in a fissure");
            for (int ring = 0; ring <= 4; ++ring) {
              const float r = plateR * float(ring) / 4.f;
              const int spokes = ring == 0 ? 1 : 16;
              for (int k = 0; k < spokes; ++k) {
                const float a = 6.2831853f * (float(k) + .37f * float(ring)) / float(spokes);
                const float pu = su + r * std::cos(a), pv = sv + r * std::sin(a);
                check(evaporiteBrineMask(oU, oV, pu, pv, CrustGrain{1.f, 1.f, 1.f}) < kBrineVisibleMask &&
                          evaporiteBrineMask(oU, oV, pu, pv, CrustGrain{0.f, 0.f, 1.f}) < kBrineVisibleMask,
                      "a seated salt plate must not overlap visible brine");
              }
            }
            break;
          }
        }
    std::sort(taken.begin(), taken.end());
    check(std::adjacent_find(taken.begin(), taken.end()) == taken.end(),
          "no salt tile may carry two plates");
    std::printf("planet_micro_detail_test: salt plates seated on %d of %d slots with %d attempt(s), "
                "%d fitted to a smaller tile\n", kept, slots, attempts, shrunk);
    if (attempts == 1)
      check(kept > slots / 6, "one attempt must already seat plates on dry tiles");
    else
      check(kept > slots / 3, "the extra attempts must bring plate density back");
  }
}

// Woodland humus inside the POM range: crisp crumbs, crevices and fibres that
// neither repeat nor outlive the pixel that can show them.
void testHumusDetail() {
  // Gone before the POM itself fades (6 m is a footprint of about 6.5 mm at
  // 1080p), and the fibres are gone before the crumbs.
  for (float u = -3.f; u < 3.f; u += 0.37f) {
    const HumusDetail far = evaluateHumusDetail(u, 1.3f * u + 0.2f, kHumusCrumbFadeEndM);
    check(far.mm == 0.f && far.slopeU == 0.f && far.slopeV == 0.f && far.crevice == 0.f &&
              far.crumb == 0.f && far.fibre == 0.f,
          "humus detail must be gone once a pixel is wider than a crumb");
    check(evaluateHumusDetail(u, 0.4f - u, kHumusFibreFadeEndM).fibre == 0.f,
          "needles must be gone once a pixel is wider than three of them");
  }

  // A 24 cm square from 0.3 m away, sampled every quarter millimetre.
  const float footprint = 0.0004f, step = 0.00025f;
  const int n = 960;
  std::vector<float> relief(size_t(n) * n);
  double crevice = 0., crumb = 0., fibre = 0., steep = 0., slopeSq = 0.;
  double slopeMiss = 0.;
  int slopeProbes = 0;
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const float u = 17.25f + step * i, v = -8.5f + step * j;
      const HumusDetail d = evaluateHumusDetail(u, v, footprint);
      check(d.mm >= 0.f && d.mm <= kHumusMaxReliefMm, "humus relief must stay within its few millimetres");
      check(d.crevice >= 0.f && d.crevice <= 1.f && d.crumb >= 0.f && d.crumb <= 1.f &&
                d.fibre >= 0.f && d.fibre <= 1.f && d.tone >= 0.f && d.tone <= 1.f,
            "humus masks must stay in range");
      relief[size_t(j) * n + i] = d.mm;
      crevice += d.crevice > 0.5f;
      crumb += d.crumb > 0.5f;
      fibre += d.fibre > 0.5f;
      const double slope = std::hypot(double(d.slopeU), double(d.slopeV));
      steep += slope > 0.8;
      slopeSq += slope * slope;
      // The slope the shader shades with must be the slope of the relief.
      if ((i % 7) == 3 && (j % 7) == 5) {
        const float e = 2e-5f;
        const float du = (evaluateHumusDetail(u + e, v, footprint).mm -
                          evaluateHumusDetail(u - e, v, footprint).mm) / (2.f * e) * 0.001f;
        const float dv = (evaluateHumusDetail(u, v + e, footprint).mm -
                          evaluateHumusDetail(u, v - e, footprint).mm) / (2.f * e) * 0.001f;
        slopeMiss += std::hypot(double(du - d.slopeU), double(dv - d.slopeV)) > 0.25;
        ++slopeProbes;
      }
    }
  const double area = double(n) * n;
  std::printf("  humus: crumb tops %.0f%%, crevices %.0f%%, fibres %.0f%%, slope over 0.8 on %.0f%%, "
              "rms slope %.2f, slope off its relief on %.1f%% of probes\n",
              100. * crumb / area, 100. * crevice / area, 100. * fibre / area, 100. * steep / area,
              std::sqrt(slopeSq / area), 100. * slopeMiss / slopeProbes);
  check(crumb / area > 0.25, "crumb tops must cover a good part of the woodland floor");
  check(crevice / area > 0.04 && crevice / area < 0.35, "crevices must part the crumbs without flooding them");
  check(fibre / area > 0.03 && fibre / area < 0.35, "needles must lie across the floor without matting it");
  // Crisp: a soft lobe 4 cm across and a centimetre tall never reaches 0.8.
  check(steep / area > 0.08 && std::sqrt(slopeSq / area) > 0.45, "humus relief must be crisp at a hand's height");
  // Kinks at crevices, spines and cell walls are the only places a centred
  // difference may disagree with the closed form.
  check(slopeMiss / slopeProbes < 0.06, "the humus slope must be the slope of its relief");

  // No period: the relief correlates with no shifted copy of itself, at the
  // cell sizes, at powers of two, or across a 1024 m material origin.
  double mean = 0.;
  for (float h : relief)
    mean += h;
  mean /= area;
  double var = 0.;
  for (float h : relief)
    var += (h - mean) * (h - mean);
  var /= area;
  check(var > 0.05, "humus relief must have contrast");
  const float shifts[] = {1.f / 118.f, 1.f / 45.f, 1.f / 28.f, 1.f / 340.f * 8.f, 0.0625f,
                          0.125f, 0.25f, 0.5f, 1.f, 2.f, 4.f, 16.f, 64.f, 1024.f};
  double worst = 0.;
  for (float shift : shifts)
    for (int axis = 0; axis < 4; ++axis) {
      // Along u, along v, and along the rows of both rotated cell lattices.
      const float su = axis == 0 ? shift : axis == 1 ? 0.f : axis == 2 ? 0.81915f * shift : 0.42262f * shift;
      const float sv = axis == 0 ? 0.f : axis == 1 ? shift : axis == 2 ? -0.57358f * shift : 0.90631f * shift;
      double cov = 0.;
      int count = 0;
      for (int j = 0; j < n; j += 5)
        for (int i = 0; i < n; i += 5) {
          const float u = 17.25f + step * i, v = -8.5f + step * j;
          cov += (double(relief[size_t(j) * n + i]) - mean) *
                 (double(evaluateHumusDetail(u + su, v + sv, footprint).mm) - mean);
          ++count;
        }
      worst = std::max(worst, std::abs(cov / count / var));
    }
  std::printf("  humus: worst correlation with a shifted copy %.3f\n", worst);
  check(worst < 0.2, "humus relief must not repeat");
}

// --- Seating on the drawn ground -------------------------------------------
// An independent rebuild of what the globe pass rasterises, in doubles and in
// three dimensions: the vertex shader's tileLookup() and meshHeight(), the
// triangles of Surface::grid(), and the ray from the planet's centre through
// one point of the face. drawn_ground::Patch must agree with it.
namespace drawn_reference {

constexpr double kRadius = 600000.;

struct P3 {
  double x, y, z;
};
P3 operator-(P3 a, P3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
P3 operator*(P3 a, double k) { return {a.x * k, a.y * k, a.z * k}; }
double dotP(P3 a, P3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
P3 crossP(P3 a, P3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
P3 unitP(P3 a) { return a * (1. / std::sqrt(dotP(a, a))); }
// cubeAxis() for face 4.
P3 chart(double u, double v) { return unitP({u, -v, 1.}); }

// texture(tileHeight, st): GL_LINEAR, GL_CLAMP_TO_EDGE, 128 texels a side.
double texel(const std::vector<float> &t, double s, double q) {
  const double x = std::clamp(s * 128. - .5, 0., 127.), y = std::clamp(q * 128. - .5, 0., 127.);
  const int i = std::min(int(std::floor(x)), 126), j = std::min(int(std::floor(y)), 126);
  const double fx = x - i, fy = y - j;
  auto at = [&](int a, int b) { return double(t[size_t(b * 128 + a)]); };
  return (at(i, j) * (1. - fx) + at(i + 1, j) * fx) * (1. - fy) +
         (at(i, j + 1) * (1. - fx) + at(i + 1, j + 1) * fx) * fy;
}

// meshHeight() at grid vertex (i, j) of a 48-cell mesh.
double vertex(const std::vector<float> &t, int i, int j, const drawn_ground::Window &w) {
  const double step = 1. / 48., gx = i / 48., gy = j / 48.;
  const double rx = gx > .001 && gx < .999 ? .75 * step : 0.;
  const double ry = gy > .001 && gy < .999 ? .75 * step : 0.;
  double sum = 0.;
  for (int dj = -1; dj <= 1; ++dj)
    for (int di = -1; di <= 1; ++di) {
      const double sx = gx + di * rx, sy = gy + dj * ry;
      sum += double((2 - std::abs(di)) * (2 - std::abs(dj))) *
             texel(t, (double(w.x) + sx * double(w.scale)) * (127. / 128.) + .5 / 128.,
                   (double(w.y) + sy * double(w.scale)) * (127. / 128.) + .5 / 128.);
    }
  return sum / 16.;
}

struct Hit {
  bool found = false;
  double height = 0.;
  P3 normal{};
  double inside = 0.; // smallest barycentric weight: 0 on an edge
};

// Moller-Trumbore from the planet's centre.
bool strike(P3 dir, P3 a, P3 b, P3 c, Hit &hit) {
  const P3 e1 = b - a, e2 = c - a, pv = crossP(dir, e2);
  const double det = dotP(e1, pv);
  if (std::abs(det) < 1e-30)
    return false;
  const P3 tv = a * -1.;
  const double bu = dotP(tv, pv) / det;
  const P3 qv = crossP(tv, e1);
  const double bv = dotP(dir, qv) / det;
  if (bu < -1e-9 || bv < -1e-9 || bu + bv > 1. + 1e-9)
    return false;
  hit.found = true;
  hit.inside = std::min({bu, bv, 1. - bu - bv});
  hit.height = dotP(e2, qv) / det - kRadius;
  P3 n = unitP(crossP(e1, e2));
  hit.normal = dotP(n, dir) < 0. ? n * -1. : n;
  return true;
}

// The drawn triangle over (u, v) of a leaf at (u0, v0) spanning `span`.
Hit ground(const std::vector<double> &heights, double u0, double v0, double span, double u, double v) {
  const P3 dir = chart(u, v);
  const int ci = std::clamp(int((u - u0) / span * 48.), 0, 47);
  const int cj = std::clamp(int((v - v0) / span * 48.), 0, 47);
  Hit hit;
  for (int j = std::max(cj - 1, 0); j <= std::min(cj + 1, 47) && !hit.found; ++j)
    for (int i = std::max(ci - 1, 0); i <= std::min(ci + 1, 47) && !hit.found; ++i) {
      auto corner = [&](int a, int b) {
        return chart(u0 + span * a / 48., v0 + span * b / 48.) *
               (kRadius + heights[size_t(b * 49 + a)]);
      };
      const P3 a = corner(i, j), b = corner(i + 1, j), c = corner(i, j + 1), d = corner(i + 1, j + 1);
      // Surface::grid(): the diagonal turns from quad to quad.
      if ((i + j) & 1)
        strike(dir, a, b, c, hit) || strike(dir, b, d, c, hit);
      else
        strike(dir, a, b, d, hit) || strike(dir, a, d, c, hit);
    }
  return hit;
}

} // namespace drawn_reference

struct DrawnCase {
  const char *name;
  double u0, v0, span;         // the leaf
  drawn_ground::Window window; // the part of the baked layer it reads
  bool saltPan;
};

void testDrawnGroundSeating(const DrawnCase &tile) {
  using namespace drawn_reference;
  // The square of the face the baked layer covers: the leaf itself, or the
  // ancestor it borrows from.
  const double bakeSpan = tile.span / double(tile.window.scale);
  const double bakeU = tile.u0 - double(tile.window.x) * bakeSpan;
  const double bakeV = tile.v0 - double(tile.window.y) * bakeSpan;
  const double texelM = bakeSpan * kRadius / 127.;

  // Relief over metres on the face from the corner of the bake. `resolved`
  // is what a bake at this texel keeps; `fine` is the rest of what the field
  // tells navigation.
  auto resolved = [&](double x, double y) {
    x -= bakeU * kRadius;
    y -= bakeV * kRadius;
    if (tile.saltPan) // level pan, centimetre pressure ridges on a polygon net
      return 412. + .022 * std::pow(std::abs(std::sin(x * 2.9 + 1.3 * std::sin(y * 1.1)) *
                                             std::sin(y * 3.3 + 1.7 * std::sin(x * .9))), .35);
    return 1480. + .42 * x + .19 * y + .31 * std::sin(x / 1.7) * std::cos(y / 2.3) +
           .06 * std::sin(x * 3.1 + y * 1.3); // 24 degree hillside, cobble swell
  };
  auto fine = [&](double x, double y) {
    return (tile.saltPan ? .018 : .034) * std::sin(x * 61. + 2. * std::sin(y * 17.)) *
           std::cos(y * 53. - x * 9.);
  };

  std::vector<float> texels(128 * 128);
  for (int j = 0; j < 128; ++j)
    for (int i = 0; i < 128; ++i)
      texels[size_t(j * 128 + i)] = float(resolved((bakeU + bakeSpan * i / 127.) * kRadius,
                                                   (bakeV + bakeSpan * j / 127.) * kRadius));

  drawn_ground::Patch patch;
  patch.build(4, tile.u0, tile.v0, tile.span, texels.data(), tile.window);
  std::vector<double> reference(49 * 49);
  for (int j = 0; j < 49; ++j)
    for (int i = 0; i < 49; ++i)
      reference[size_t(j * 49 + i)] = vertex(texels, i, j, tile.window);

  double worstHeight = 0., worstTilt = 0., worstField = 0.;
  auto probe = [&](double fx, double fy) {
    const double u = tile.u0 + tile.span * fx, v = tile.v0 + tile.span * fy;
    check(patch.contains(4, u, v), "a point of the leaf must lie in its patch");
    const Hit hit = ground(reference, tile.u0, tile.v0, tile.span, u, v);
    check(hit.found, "the reference mesh must cover every point of the leaf");
    const auto at = patch.sample(u, v);
    const auto n = patch.normal(at, u, v, kRadius, chart);
    worstHeight = std::max(worstHeight, std::abs(double(at.height) - hit.height));
    // On an edge either neighbour is the drawn triangle; heights agree there,
    // normals need not.
    if (hit.inside > 1e-4)
      worstTilt = std::max(worstTilt, 1. - (double(n.x) * hit.normal.x + double(n.y) * hit.normal.y +
                                            double(n.z) * hit.normal.z));
    worstField = std::max(worstField, std::abs(resolved(u * kRadius, v * kRadius) +
                                               fine(u * kRadius, v * kRadius) - hit.height));
  };
  // Vertices, edges and both diagonals of every kind of cell, then a scatter.
  for (int j = 0; j <= 48; ++j)
    for (int i = 0; i <= 48; ++i) {
      probe(i / 48., j / 48.);
      if (i < 48 && j < 48) {
        probe((i + .5) / 48., (j + .5) / 48.);
        probe((i + .25) / 48., (j + .75) / 48.);
        probe((i + .75) / 48., (j + .25) / 48.);
        probe((i + .5) / 48., j / 48.);
      }
    }
  for (uint32_t k = 0; k < 20000u; ++k)
    probe(double(hashFloat01(k, 21u)), double(hashFloat01(k, 22u)));

  std::printf("  drawn ground, %s: texel %.3f m, sampler off the drawn triangle by %.4f mm, "
              "normal by %.5f deg, field off it by %.1f mm\n",
              tile.name, texelM, worstHeight * 1e3,
              std::acos(std::clamp(1. - worstTilt, -1., 1.)) * 57.29577951, worstField * 1e3);
  check(worstHeight < 5e-4, "a prop seated on the patch must stand within half a millimetre of the drawn triangle");
  // A float height at 1.5 km is good to a tenth of a millimetre, which over
  // a 0.2 m triangle is a tenth of a degree.
  check(worstTilt < 1e-5, "the patch normal must be the normal of the drawn triangle to a quarter degree");
  // The reason for the patch: the field navigation asks stands centimetres off.
  check(worstField > .015, "the unfiltered field must stand centimetres off the drawn mesh in this case");
}

void testDrawnGroundSeating() {
  const double leaf = std::ldexp(2., -16); // 18.3 m at the middle of a face
  // Salt pan in the middle of the face, reading its own bake.
  testDrawnGroundSeating({"salt pan", 37. * leaf, -112. * leaf, leaf, {}, true});
  // Hillside toward a cube corner, where the chart is most stretched.
  testDrawnGroundSeating({"hillside", 23991. * leaf, -22007. * leaf, leaf, {}, false});
  // Both again on a leaf that still borrows a corner of its grandparent's bake.
  testDrawnGroundSeating({"salt pan, borrowed bake", 38. * leaf, -111. * leaf, leaf, {.5f, .25f, .25f}, true});
  testDrawnGroundSeating({"hillside, borrowed bake", 23990. * leaf, -22005. * leaf, leaf, {.5f, .75f, .25f}, false});

  // One baked layer read two ways gives the same ground on a shared edge
  // only where both read the same texels: the mesh hash must tell them apart.
  drawn_ground::Patch flat;
  std::vector<float> level(128 * 128, 7.25f);
  flat.build(2, -.25, .5, .125, level.data());
  const auto at = flat.sample(-.2, .55);
  check(at.height == 7.25f && at.slopeU == 0.f && at.slopeV == 0.f,
        "a level bake must give a level patch");
  const auto up = flat.normal(at, -.2, .55, drawn_reference::kRadius, [](double u, double v) {
    return drawn_reference::unitP({u, 1., v});
  });
  const auto dir = drawn_reference::unitP({-.2, 1., .55});
  check(double(up.x) * dir.x + double(up.y) * dir.y + double(up.z) * dir.z > 1. - 1e-9,
        "level ground faces straight out from the planet");
  check(!flat.contains(2, -.26, .55) && !flat.contains(3, -.2, .55) && flat.contains(2, -.125, .625),
        "a patch holds its own square of its own face only");
}

} // namespace

void testCellWindowKeepsScatteredCells() {
  using Window = CellWindow<int>;
  Window window;
  Window::Conditions calm{7u, {0.5f, 0.5f, 0.5f, 0.5f, 0.5f}};
  check(!window.keep(calm), "a new window has nothing to keep");
  check(window.keep(calm), "unchanged conditions must keep the window");

  auto &cell = window.claim(2, 1000, -37);
  cell.items[size_t(cell.count++)] = 41;
  const auto *found = window.find(2, 1000, -37);
  check(found && found->count == 1 && found->items[0] == 41,
        "a claimed cell must be found with what it holds");
  check(!window.find(3, 1000, -37) && !window.find(2, 1001, -37) &&
            !window.find(2, 1000, -36),
        "a cell must match on face and both coordinates");
  check(window.indexOf(*found) < Window::kCells &&
            window.indexOf(*found) != window.indexOf(window.claim(2, 1001, -37)),
        "two cells of one bubble must have their own places");

  // A cell one window span away shares the place and replaces the old cell.
  window.claim(2, 1000 + Window::kSpan, -37);
  check(!window.find(2, 1000, -37) && window.find(2, 1000 + Window::kSpan, -37),
        "a cell that wraps onto an occupied place must replace it");
  check(window.find(2, 1000 + Window::kSpan, -37)->count == 0,
        "a claimed cell must start empty");

  // Every cell of one bubble has its own place, on both sides of zero.
  for (int64_t cz = -Window::kSpan / 2; cz < Window::kSpan / 2; ++cz)
    for (int64_t cx = -Window::kSpan / 2; cx < Window::kSpan / 2; ++cx)
      window.claim(0, cx, cz).count = 1;
  for (int64_t cz = -Window::kSpan / 2; cz < Window::kSpan / 2; ++cz)
    for (int64_t cx = -Window::kSpan / 2; cx < Window::kSpan / 2; ++cx)
      check(window.find(0, cx, cz) != nullptr, "cells of one bubble must not collide");
  check(window.keep(calm) && window.find(0, 0, 0),
        "unchanged conditions must keep every cell");

  // The cells hold exact readings, so any change of the ground or of the
  // water drops them.
  auto dropsCells = [&](Window::Conditions next, const char *msg) {
    window.keep(calm);
    window.claim(0, 5, 5);
    check(!window.keep(next) && !window.find(0, 5, 5), msg);
    check(window.keep(next), "the new conditions must become the reference");
  };
  auto dug = calm;
  dug.groundRevision += 1;
  dropsCells(dug, "a ground edit must drop the cells");
  auto rebaked = calm;
  rebaked.drawnMesh += 1;
  dropsCells(rebaked, "a new drawn mesh under the bubble must drop the cells");
  auto recharted = calm;
  recharted.chart += 1;
  dropsCells(recharted, "a new chart for the kept results must drop the cells");
  for (size_t probe = 0; probe < calm.water.size(); ++probe) {
    auto tide = calm;
    tide.water[probe] = std::nextafter(tide.water[probe], 1.f);
    dropsCells(tide, "the smallest change of a water reading must drop the cells");
  }
}

// A kept cell is surveyed again only when another mesh draws its own ground.
// The check may never keep a cell one of whose points changed mesh.
void testCellGroundStandsWhileItsMeshDoes() {
  // Drawn meshes are squares of a cube face: a quadtree of leaves, 8 m wide
  // here, each with its own number. `none` holds leaves that draw no ground.
  struct Ground {
    std::map<std::pair<int64_t, int64_t>, uint64_t> rebaked;
    std::map<std::pair<int64_t, int64_t>, bool> none;
    bool at(int face, double uM, double vM, uint64_t &mesh) const {
      const std::pair<int64_t, int64_t> leaf{int64_t(std::floor(uM / 8.)),
                                             int64_t(std::floor(vM / 8.))};
      auto bake = rebaked.find(leaf);
      mesh = uint64_t(face) * 1000003u + uint64_t(leaf.first * 7919 + leaf.second * 104729) +
             (bake == rebaked.end() ? 0u : bake->second << 40);
      return none.find(leaf) == none.end();
    }
  };
  uint32_t seed = 12345u;
  auto roll = [&seed] {
    seed = seed * 1664525u + 1013904223u;
    return double(seed >> 8) / double(1u << 24);
  };
  int kept = 0, dropped = 0, straddling = 0;
  for (int trial = 0; trial < 4000; ++trial) {
    Ground before;
    if (trial % 7 == 0)
      before.none[{0, 0}] = true;
    // A cell near the corner where four leaves meet asks at a few points.
    CellGroundRecord cell;
    check(cell.stands([&](int, double, double, uint64_t &) { return false; }),
          "a cell that asked nothing reads nothing from the mesh");
    struct Point {
      double u, v;
      uint64_t mesh;
      bool drawn;
    };
    std::vector<Point> asked;
    const double cu = -1.5 + 3. * roll(), cv = -1.5 + 3. * roll();
    const int points = 1 + int(roll() * 6.);
    for (int i = 0; i < points; ++i) {
      Point p{cu + .9 * roll(), cv + .9 * roll(), 0, false};
      p.drawn = before.at(2, p.u, p.v, p.mesh);
      cell.note(p.drawn, p.mesh, 2, p.u, p.v);
      asked.push_back(p);
    }
    check(cell.mixed == std::any_of(asked.begin(), asked.end(),
                                    [&](const Point &p) {
                                      return p.drawn != asked[0].drawn ||
                                             (p.drawn && p.mesh != asked[0].mesh);
                                    }),
          "a cell is mixed exactly when its answers differ");
    straddling += cell.mixed;
    auto drawnBy = [](const Ground &g) {
      return [&g](int face, double uM, double vM, uint64_t &mesh) {
        return g.at(face, uM, vM, mesh);
      };
    };
    check(cell.mixed || cell.stands(drawnBy(before)),
          "a cell on one mesh must stand while nothing changes");
    // One of the four leaves gets a new bake, or stops or starts drawing.
    Ground after = before;
    const std::pair<int64_t, int64_t> leaf{roll() < .5 ? -1 : 0, roll() < .5 ? -1 : 0};
    if (trial % 5 == 0) {
      if (after.none.erase(leaf) == 0)
        after.none[leaf] = true;
    } else {
      after.rebaked[leaf] = 1u + uint64_t(trial);
    }
    bool changed = false;
    for (const Point &p : asked) {
      uint64_t mesh = 0;
      const bool drawn = after.at(2, p.u, p.v, mesh);
      changed = changed || drawn != p.drawn || (drawn && mesh != p.mesh);
    }
    const bool stands = cell.stands(drawnBy(after));
    check(!(stands && changed), "a cell must not be kept when a point it read changed mesh");
    check(stands || changed || cell.mixed,
          "a cell on one mesh must be kept when its mesh did not change");
    kept += stands;
    dropped += !stands;
  }
  check(kept > 400 && dropped > 400 && straddling > 100,
        "the trials must keep some cells, drop some and straddle some");
  // An answer on another face cannot be boxed with the rest.
  CellGroundRecord edge;
  edge.note(true, 5, 2, 1., 1.);
  edge.note(true, 5, 4, 1., 1.);
  check(edge.mixed, "answers from two faces must mark the cell mixed");
}

// The spots a salt-pan slot tried are kept between populates. Reading them
// back must seat every slot exactly where trying them afresh does, whatever
// tiles the other slots hold, and must not try a spot twice.
void testSaltSeatTriesAreKept() {
  using Tries = std::array<SaltSeatVerdict, kCrustSeatAttempts>;
  constexpr int slots = 400;
  // What slot `s` finds at each of its spots: fixed, as on real ground.
  auto verdictOf = [](int s, int attempt) {
    const uint32_t h = hashWorldCell(3, s, attempt, 5u);
    SaltSeatVerdict v;
    const uint32_t before = h % 16u;
    v.before = before == 0 && attempt > 0 ? SaltSeatVerdict::NoMoreSpots
               : before == 1              ? SaltSeatVerdict::NoGround
               : before <= 3              ? SaltSeatVerdict::NoTile
                                          : SaltSeatVerdict::Candidate;
    v.tile = (h >> 4) % 120u; // few tiles, so slots compete for them
    const uint32_t after = (h >> 12) % 8u;
    v.after = after == 0 ? SaltSeatVerdict::NoCentre
              : after <= 3 ? SaltSeatVerdict::Wet
                           : SaltSeatVerdict::Seated;
    return v;
  };
  struct Outcome {
    std::vector<int> seat; // the attempt each slot seated on, or -1
    SaltSeatCounts counts;
    int proposed = 0, settled = 0;
  };
  // One populate over the slots from `first`, in order, as the bubble moves.
  auto populate = [&](std::vector<Tries> &tries, int first, int count, bool plates) {
    Outcome out;
    std::unordered_set<uint64_t> taken;
    for (int s = first; s < first + count; ++s) {
      auto &mine = tries[size_t(s)];
      auto *seat = firstSaltSeat(
          mine, plates, taken, out.counts,
          [&](SaltSeatVerdict &t, int attempt) {
            ++out.proposed;
            const auto v = verdictOf(s, attempt);
            t.before = v.before;
            t.tile = v.tile;
          },
          [&](SaltSeatVerdict &t) {
            ++out.settled;
            t.after = verdictOf(s, int(&t - mine.data())).after;
          });
      out.seat.push_back(seat ? int(seat - mine.data()) : -1);
      check(!seat || (seat->before == SaltSeatVerdict::Candidate &&
                      seat->after == SaltSeatVerdict::Seated),
            "a slot must seat only on a dry candidate spot");
    }
    return out;
  };
  for (bool plates : {true, false}) {
    std::vector<Tries> kept(slots);
    int proposedSoFar = 0, settledSoFar = 0, seatedOnce = 0;
    // The bubble slides over the slots, so which slots compete changes.
    for (int first : {0, 0, 40, 41, 120, 119, 200, 0, 250}) {
      std::vector<Tries> fresh(slots);
      const Outcome a = populate(kept, first, 150, plates);
      const Outcome b = populate(fresh, first, 150, plates);
      check(a.seat == b.seat, "kept tries must seat every slot where fresh tries do");
      check(a.counts.slots == b.counts.slots && a.counts.seated == b.counts.seated &&
                a.counts.noTile == b.counts.noTile && a.counts.taken == b.counts.taken &&
                a.counts.wet == b.counts.wet,
            "kept tries must turn spots down for the same reasons");
      check(a.proposed <= b.proposed && a.settled <= b.settled,
            "kept tries must not cost more than fresh ones");
      proposedSoFar += a.proposed;
      settledSoFar += a.settled;
      seatedOnce += a.counts.seated;
      if (!plates) // nothing competes: the same slots seat on the same spots
        check(a.counts.taken == 0, "only plates claim tiles");
    }
    check(proposedSoFar <= slots * kCrustSeatAttempts && settledSoFar <= slots * kCrustSeatAttempts,
          "a spot must be tried once however often its slot is populated");
    check(seatedOnce > 0, "the test ground must seat some props");
    // A second pass over ground already tried asks nothing of the ground.
    const Outcome again = populate(kept, 0, 150, plates);
    const Outcome first = populate(kept, 0, 150, plates);
    check(again.seat == first.seat && first.proposed == 0 && first.settled == 0,
          "a populate over tried ground must read every verdict back");
  }
  // A plate passes over a taken tile without settling there, and settles
  // on it later when the tile is free.
  Tries one{};
  std::unordered_set<uint64_t> taken{77u};
  SaltSeatCounts counts;
  int settles = 0;
  auto propose = [](SaltSeatVerdict &t, int attempt) {
    t.before = SaltSeatVerdict::Candidate;
    t.tile = attempt == 0 ? 77u : 78u;
  };
  auto settle = [&](SaltSeatVerdict &t) {
    ++settles;
    t.after = SaltSeatVerdict::Seated;
  };
  auto *seat = firstSaltSeat(one, true, taken, counts, propose, settle);
  check(seat == &one[1] && settles == 1 && counts.taken == 1 && taken.count(78u) == 1 &&
            one[0].after == SaltSeatVerdict::Unsettled,
        "a plate must pass over a taken tile and claim the next");
  taken.clear();
  seat = firstSaltSeat(one, true, taken, counts, propose, settle);
  check(seat == &one[0] && settles == 2 && taken.count(77u) == 1 && taken.count(78u) == 0,
        "a plate must settle on its first tile once that tile is free");
}

int main(int argc, char **argv) {
  testDeterministicCellHashing();
  testDistanceFadeWeights();
  testBiomeGatedSelection();
  testMacroDofActivationThreshold();
  testSpecimenMapping();
  testCookedSpecimenPackages(argc > 1 ? std::filesystem::path(argv[1])
                                      : std::filesystem::current_path());
  testMicroPomDistanceFade();
  testMicroPomRaymarchStabilityAndBounds();
  testMicroPomBiomeProfiles();
  testDryCrustGate();
  testCellWindowKeepsScatteredCells();
  testCellGroundStandsWhileItsMeshDoes();
  testSaltSeatTriesAreKept();
  testSaltPlateSeating();
  testHumusDetail();
  testDrawnGroundSeating();
  std::printf("planet_micro_detail_test: ALL PASS\n");
  return 0;
}
