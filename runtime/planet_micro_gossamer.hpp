#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#ifdef PLANET_MICRO_GOSSAMER_CPU_ONLY
#ifndef PLANET_MICRO_DETAIL_CPU_ONLY
#define PLANET_MICRO_DETAIL_CPU_ONLY
#endif
#endif

#include "planet_micro_detail.hpp"

// Stage 4 + Stage 7: Hair-Fine Translucent & Iridescent Orb-Weaver Gossamer
// Silk Webs, Macro Optical Refractive Dew Beads & Articulated Hub Orb-Weaver
// Spiders inside the camera-local 0.05 m - 4.5 m micro-world bubble. Zero
// planet-wide memory, strictly 0 draw calls / 0.000 ms GPU beyond 5.0 m
// ground/water clearance, +0 extra fragment samplers on existing
// terrain/foliage shaders, and zero edits to planet_surface_shaders.hpp.
namespace planet::micro_gossamer {

using micro_detail::BiomeFactors;
using micro_detail::CubeCellCoord;
using micro_detail::hashFloat01;
using micro_detail::hashWorldCell;
using micro_detail::projectToCubeMetres;
using micro_detail::smoothstep01;
using micro_detail::unprojectFromCubeMetres;

inline constexpr float kMinDistM = 0.05f;
inline constexpr float kFadeStartM = 3.2f;
inline constexpr float kFadeEndM = 4.5f;
inline constexpr double kMaxEyeClearanceM = 5.0;
inline constexpr double kCellSizeM = 0.94;
inline constexpr float kMinAnchorAglM = 0.08f;
inline constexpr float kMaxAnchorAglM = 1.45f;
inline constexpr float kMinWebRadiusM = 0.075f;
inline constexpr float kMaxWebRadiusM = 0.175f;
inline constexpr float kMinSilkPhysRadM = 0.000018f;
inline constexpr float kMaxSilkPhysRadM = 0.000075f;
inline constexpr float kMinDewRadM = 0.00016f;
inline constexpr float kMaxDewRadM = 0.00110f;
inline constexpr float kMacroDepthCutoffM = 0.88f;
inline constexpr int kArchetypeCount = 3;
inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kTwoPi = 6.28318530717958647692f;

struct Vec3f {
  float x = 0.f, y = 0.f, z = 0.f;
};

struct Vec3d {
  double x = 0.0, y = 0.0, z = 0.0;
};

inline Vec3f operator+(Vec3f a, Vec3f b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3f operator-(Vec3f a, Vec3f b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3f operator*(Vec3f a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot3(Vec3f a, Vec3f b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3f cross3(Vec3f a, Vec3f b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Vec3f norm3(Vec3f a, Vec3f fallback = {0.f, 1.f, 0.f}) {
  float l2 = dot3(a, a);
  if (!(l2 > 1e-12f) || !std::isfinite(l2))
    return fallback;
  return a * (1.f / std::sqrt(l2));
}

inline bool envGossamerEnabled() {
  const char *v = std::getenv("OUTCROP_NO_MICRO_GOSSAMER");
  if (!v || v[0] == '\0')
    return true;
  if (v[0] == '0' && v[1] == '\0')
    return true;
  return false;
}

inline float gossamerDistanceFade(float distM, float fadeStartM = kFadeStartM,
                                  float fadeEndM = kFadeEndM) {
  if (!(distM >= 0.f) || !std::isfinite(distM))
    return 0.f;
  if (distM < kMinDistM)
    return 0.f;
  const float nearIn = smoothstep01(kMinDistM, kMinDistM + 0.11f, distM);
  if (distM <= fadeStartM)
    return nearIn;
  if (distM >= fadeEndM)
    return 0.f;
  return nearIn * (1.f - smoothstep01(fadeStartM, fadeEndM, distM));
}

struct WebEcologyProbe {
  float groundH = 0.f;
  float waterH = -10.f;
  float slope = 0.f;
  float moisture = 0.5f;
  float sunExposure = 0.7f;
  float windStrength = 0.4f;
  bool extremeStorm = false;
  BiomeFactors biome{};
  Vec3f surfNormal{0.f, 1.f, 0.f};
};

// Pure-CPU ecological gating predicate: spawn ONLY in humid/vegetated
// undergrowth (woodland, jungle, damp riparian sedges/mangrove roots) and
// sheltered damp rock-shelf overhangs. Strictly forbid open water, underwater,
// brine/salt pans, dry desert, snow/alpine ice, and extreme storm gales.
inline bool canSpawnOrbWeb(const WebEcologyProbe &e) {
  if (!std::isfinite(e.groundH) || !std::isfinite(e.waterH) ||
      !std::isfinite(e.slope) || !std::isfinite(e.moisture) ||
      !std::isfinite(e.windStrength))
    return false;
  const float waterClear = e.groundH - e.waterH;
  if (waterClear < 0.025f)
    return false;
  if (e.biome.snow > 0.20f)
    return false;
  if (e.biome.desert > 0.35f || e.biome.saltPan > 0.10f)
    return false;
  if (e.extremeStorm || e.windStrength > 2.2f)
    return false;
  if (e.moisture < 0.20f)
    return false;
  if (e.slope > 0.74f)
    return false;

  const bool woodlandNiche = (e.biome.woodland > 0.14f && e.slope < 0.58f);
  const bool jungleNiche = (e.biome.jungle > 0.14f && e.slope < 0.62f);
  // Keep riparian webs cleanly above waterline (waterClear >= 0.025 m -> damp sedge/reed bank)
  const bool riparianNiche =
      (e.biome.riparianCoast > 0.12f && e.moisture >= 0.24f &&
       waterClear >= 0.025f && waterClear <= 4.2f && e.slope < 0.52f);
  const bool overhangNiche =
      (e.biome.highlands > 0.14f && e.slope >= 0.22f && e.slope <= 0.72f &&
       e.moisture >= 0.30f);

  return woodlandNiche || jungleNiche || riparianNiche || overhangNiche;
}

struct OrbWebPlacement {
  uint32_t idHash = 0;
  uint8_t archetype = 0;
  bool hasSpider = false;

  int face = 0;
  double uM = 0.0;
  double vM = 0.0;
  float groundH = 0.f;
  float hubAglM = 0.35f;
  float minAnchorAglM = 0.12f;
  float maxAnchorAglM = 0.62f;
  float radiusM = 0.13f;
  float dewDensity = 0.75f;
  float windPhase = 0.f;
  float yawRad = 0.f;
  float tiltRad = 0.f;
  float spiderScale = 1.f;
  float spiderTint = 0.5f;

  Vec3d hubWorldPos{0.0, 0.0, 0.0};
  Vec3f right{1.f, 0.f, 0.f};
  Vec3f up{0.f, 1.f, 0.f};
  Vec3f normal{0.f, 0.f, 1.f};
};

// Pure-CPU camera-local deterministic orb-weaver web bubble.
class GossamerBubbleSim {
public:
  using ProbeFn = std::function<WebEcologyProbe(int face, double uM, double vM)>;

  double planetRadiusM = 600000.0;
  std::vector<OrbWebPlacement> webs;

  void clear() {
    webs.clear();
    cachedFace = -1;
    cachedBucketX = INT64_MIN;
    cachedBucketZ = INT64_MIN;
  }

  size_t activeCount() const { return webs.size(); }

  void computeTransform(OrbWebPlacement &w) const {
    double ux = 0.0, uy = 1.0, uz = 0.0;
    unprojectFromCubeMetres(w.face, w.uM, w.vM, planetRadiusM, ux, uy, uz);
    const Vec3f radial{float(ux), float(uy), float(uz)};

    double uxU = 0.0, uyU = 0.0, uzU = 0.0;
    unprojectFromCubeMetres(w.face, w.uM + 0.25, w.vM, planetRadiusM, uxU, uyU, uzU);
    Vec3f east = norm3({float(uxU - ux), float(uyU - uy), float(uzU - uz)}, {1.f, 0.f, 0.f});
    Vec3f north = norm3(cross3(radial, east), {0.f, 0.f, 1.f});
    east = norm3(cross3(north, radial), {1.f, 0.f, 0.f});

    const float cy = std::cos(w.yawRad), sy = std::sin(w.yawRad);
    Vec3f webRight = norm3(east * cy + north * sy, east);
    Vec3f horizNormal = norm3(cross3(webRight, radial), north);

    // Tilt the web plane naturally between undergrowth stems/twigs (±10..34 deg)
    const float ct = std::cos(w.tiltRad), st = std::sin(w.tiltRad);
    Vec3f webUp = norm3(radial * ct + horizNormal * st, radial);
    Vec3f webNormal = norm3(cross3(webRight, webUp), horizNormal);
    // Deterministically orient the web's dorsal (+normal) face toward the open
    // skyward hemisphere so perched orb-weavers present their sculpted dorsal
    // markings and arched legs toward natural skylight (zero camera dependence).
    if (dot3(webNormal, radial) < 0.f) {
      webNormal = webNormal * -1.f;
    }
    webRight = norm3(cross3(webUp, webNormal), webRight);

    w.right = webRight;
    w.up = webUp;
    w.normal = webNormal;

    const double r = planetRadiusM + double(w.groundH) + double(w.hubAglM);
    w.hubWorldPos = {ux * r, uy * r, uz * r};
  }

  void rebuildBubble(const CubeCellCoord &eyeCube, const ProbeFn &probeFn) {
    webs.clear();
    const int64_t cx0 = int64_t(std::floor(eyeCube.uM / kCellSizeM));
    const int64_t cz0 = int64_t(std::floor(eyeCube.vM / kCellSizeM));
    const int halfCells = int(std::ceil(5.2 / kCellSizeM));
    const double maxR2 = 5.2 * 5.2;

    for (int dz = -halfCells; dz <= halfCells; ++dz) {
      for (int dx = -halfCells; dx <= halfCells; ++dx) {
        const int64_t cx = cx0 + dx;
        const int64_t cz = cz0 + dz;
        const double cellU = (double(cx) + 0.5) * kCellSizeM;
        const double cellV = (double(cz) + 0.5) * kCellSizeM;
        const double du = cellU - eyeCube.uM;
        const double dv = cellV - eyeCube.vM;
        if (du * du + dv * dv > maxR2)
          continue;

        const uint32_t h = hashWorldCell(eyeCube.face, cx, cz, 0x47u, 0xa93e6d1fu);
        const double jU = (double(cx) + 0.16 + 0.68 * double(hashFloat01(h, 0u))) * kCellSizeM;
        const double jV = (double(cz) + 0.16 + 0.68 * double(hashFloat01(h, 1u))) * kCellSizeM;

        const WebEcologyProbe eco = probeFn(eyeCube.face, jU, jV);
        if (!canSpawnOrbWeb(eco))
          continue;

        // Spawn probability scales naturally with habitat richness (restrained
        // natural distribution: 1-3 delicate webs in undergrowth, never clutter).
        const float habitatWeight = std::clamp(
            eco.biome.jungle * 0.92f + eco.biome.woodland * 0.85f +
                eco.biome.riparianCoast * 0.72f + eco.biome.highlands * 0.45f,
            0.f, 1.f);
        const float moistureBoost = 0.62f + 0.38f * std::clamp(eco.moisture, 0.f, 1.f);
        const float prob = std::clamp(0.38f * habitatWeight * moistureBoost, 0.10f, 0.39f);
        if (hashFloat01(h, 2u) >= prob)
          continue;

        OrbWebPlacement w{};
        w.idHash = h;
        w.archetype = uint8_t(int(hashFloat01(h, 3u) * float(kArchetypeCount)) % kArchetypeCount);
        w.face = eyeCube.face;
        w.uM = jU;
        w.vM = jV;
        w.groundH = eco.groundH;

        w.yawRad = hashFloat01(h, 5u) * kTwoPi;
        // Tilt between 8 deg and 32 deg so webs lean naturally between stems/ferns/boulders
        const float tiltSign = (hashFloat01(h, 6u) < 0.5f) ? -1.f : 1.f;
        w.tiltRad = tiltSign * (0.14f + 0.40f * hashFloat01(h, 7u));

        // 86% low undergrowth stratum (hugging ferns, sedges, logs, low twigs),
        // 14% mid-shrub stratum (only in dense forest/jungle understory, capped <= 0.88 m)
        const float strataRoll = hashFloat01(h, 8u);
        const bool lowStratum =
            (strataRoll < 0.86f) ||
            (eco.biome.riparianCoast > 0.35f && eco.biome.jungle < 0.25f);
        const float jungleSize = 1.0f + 0.10f * std::clamp(eco.biome.jungle, 0.f, 1.f);
        const float rawRad = lowStratum
                                 ? (0.078f + 0.052f * hashFloat01(h, 4u))
                                 : (0.115f + 0.055f * hashFloat01(h, 4u));
        w.radiusM = std::clamp(rawRad * jungleSize, kMinWebRadiusM, kMaxWebRadiusM);

        // Outer anchor guy-lines reach up to 1.38 * radiusM along local web up axis.
        const float vertReach = w.radiusM * 1.38f * std::abs(std::cos(w.tiltRad));
        const float minHub = kMinAnchorAglM + vertReach;
        const float maxHub = kMaxAnchorAglM - vertReach;
        float desiredHub = lowStratum
                               ? (minHub + 0.20f * hashFloat01(h, 9u))
                               : (0.46f + 0.42f * hashFloat01(h, 9u));

        w.hubAglM = std::clamp(desiredHub, minHub, maxHub);
        w.minAnchorAglM = w.hubAglM - vertReach;
        w.maxAnchorAglM = w.hubAglM + vertReach;

        // Dew richness driven by humidity/moisture & biome
        const float dewBase = std::clamp(
            0.48f + 0.44f * eco.moisture + 0.18f * std::max(eco.biome.jungle, eco.biome.riparianCoast),
            0.35f, 1.0f);
        w.dewDensity = std::clamp(dewBase * (0.76f + 0.34f * hashFloat01(h, 10u)), 0.32f, 1.0f);
        w.windPhase = hashFloat01(h, 11u) * kTwoPi;

        // ~68% of webs host a perched millimeter orb-weaver spider at the hub
        w.hasSpider = (hashFloat01(h, 12u) < 0.68f);
        w.spiderScale = 0.88f + 0.36f * hashFloat01(h, 13u);
        w.spiderTint = hashFloat01(h, 14u);

        computeTransform(w);
        webs.push_back(w);
      }
    }
  }

  // Strictly zero work and zero webs beyond kMaxEyeClearanceM (5.0 m) or underwater!
  void update(const CubeCellCoord &eyeCube, double eyeClearanceM,
              double waterClearanceM, const ProbeFn &probeFn) {
    const double effectiveClearance = std::min(eyeClearanceM, waterClearanceM);
    if (!std::isfinite(eyeClearanceM) || !std::isfinite(waterClearanceM) ||
        effectiveClearance > kMaxEyeClearanceM || eyeClearanceM < -0.5 ||
        waterClearanceM < -0.05) {
      if (!webs.empty())
        clear();
      return;
    }

    constexpr double kBucketM = 0.85;
    const int64_t bx = int64_t(std::floor(eyeCube.uM / kBucketM));
    const int64_t bz = int64_t(std::floor(eyeCube.vM / kBucketM));
    if (eyeCube.face != cachedFace || bx != cachedBucketX || bz != cachedBucketZ) {
      cachedFace = eyeCube.face;
      cachedBucketX = bx;
      cachedBucketZ = bz;
      rebuildBubble(eyeCube, probeFn);
    }
  }

private:
  int cachedFace = -1;
  int64_t cachedBucketX = INT64_MIN;
  int64_t cachedBucketZ = INT64_MIN;
};

// Deterministically select the best foreground hero orb-weaver web along a
// reference sightline (preferring webs with a perched hub spider well-centered
// in front of the reference eye within [0.35 m, 3.2 m]). Pure CPU, zero state.
inline bool selectHeroWebNear(const std::vector<OrbWebPlacement> &webs,
                              Vec3d refEyeWorld, Vec3f refForward,
                              OrbWebPlacement &outWeb) {
  const Vec3f fwd = norm3(refForward, {0.f, 0.f, 1.f});
  bool found = false;
  double bestScore = 1e30;
  for (const auto &w : webs) {
    Vec3f rel{float(w.hubWorldPos.x - refEyeWorld.x),
              float(w.hubWorldPos.y - refEyeWorld.y),
              float(w.hubWorldPos.z - refEyeWorld.z)};
    const float dist = std::sqrt(dot3(rel, rel));
    if (dist < 0.30f || dist > 3.4f)
      continue;
    const Vec3f dir = rel * (1.f / dist);
    const float align = dot3(dir, fwd);
    if (align < 0.55f)
      continue;
    // Prefer spider-occupied webs close to the reference sightline with a face-on
    // orientation so macro framing captures both the orb and the perched spider.
    const float faceCos = std::abs(dot3(w.normal, dir));
    double score = double(dist) * (1.45 - double(align)) +
                   (w.hasSpider ? 0.0 : 4.0) +
                   (faceCos < 0.35f ? 1.5 : 0.0);
    if (!found || score < bestScore) {
      bestScore = score;
      outWeb = w;
      found = true;
    }
  }
  return found;
}

// Pure-CPU macro camera framing helper for an orb-weaver web at true macro
// distance (0.20..0.28 m), slightly angled off the web normal for 3D depth.
struct MacroWebFraming {
  Vec3d eyeWorldPos{0.0, 0.0, 0.0};
  Vec3d targetWorldPos{0.0, 0.0, 0.0};
  float distanceM = 0.24f;
};

inline MacroWebFraming computeMacroWebFraming(const OrbWebPlacement &w,
                                              Vec3d refEyeWorld,
                                              float distanceM = 0.225f,
                                              float sideAngleRad = -0.14f,
                                              float elevAngleRad = -0.05f) {
  // Build a level horizon frame anchored to the reference woodland-floor sightline
  // so macro framing looks cleanly through the web into the cathedral woodland
  // backdrop (ferns, mossy log, backlit birch shafts & bokeh motes) rather than
  // pitching into the ground when a web leans obliquely.
  const Vec3f radialUp = norm3({float(w.hubWorldPos.x), float(w.hubWorldPos.y),
                                float(w.hubWorldPos.z)},
                               w.up);
  Vec3f toRef{float(refEyeWorld.x - w.hubWorldPos.x),
              float(refEyeWorld.y - w.hubWorldPos.y),
              float(refEyeWorld.z - w.hubWorldPos.z)};
  Vec3f horizToRef = toRef - radialUp * dot3(toRef, radialUp);
  Vec3f frontH = norm3(horizToRef, w.normal);
  Vec3f sideR = norm3(cross3(radialUp, frontH), w.right);

  // Blend toward the web normal horizontally so we stay nearly face-on to the
  // orb & dorsal spider while keeping the lush woodland cathedral directly behind.
  const float nSign = (dot3(w.normal, frontH) >= 0.f) ? 1.f : -1.f;
  Vec3f webNH = w.normal * nSign;
  webNH = norm3(webNH - radialUp * dot3(webNH, radialUp), frontH);
  Vec3f baseH = norm3(frontH * 0.45f + webNH * 0.55f, frontH);
  sideR = norm3(cross3(radialUp, baseH), sideR);

  const Vec3f camDir = norm3(
      baseH * (std::cos(sideAngleRad) * std::cos(elevAngleRad)) +
          sideR * (std::sin(sideAngleRad) * std::cos(elevAngleRad)) +
          radialUp * std::sin(elevAngleRad),
      baseH);

  const float clampedDist = std::clamp(distanceM, 0.19f, 0.30f);
  // Center the spider & glistening inner spiral cleanly inside the macro focal
  // band against the deep emerald moss & golden chanterelle bokeh backdrop.
  const Vec3f targetOff =
      sideR * (-w.radiusM * 0.01f) + radialUp * (w.radiusM * 0.05f);
  MacroWebFraming out{};
  out.distanceM = clampedDist;
  out.targetWorldPos = {w.hubWorldPos.x + double(targetOff.x),
                        w.hubWorldPos.y + double(targetOff.y),
                        w.hubWorldPos.z + double(targetOff.z)};
  out.eyeWorldPos = {w.hubWorldPos.x + double(camDir.x * clampedDist),
                     w.hubWorldPos.y + double(camDir.y * clampedDist),
                     w.hubWorldPos.z + double(camDir.z * clampedDist)};
  return out;
}

// =============================================================================
// Pure-CPU Procedural Orb-Web Filaments, Dew Beads & Orb-Weaver Spider Geometry
// (Shared directly by both CPU unit tests and the OpenGL 4.6 GPU renderer!)
// =============================================================================

struct SilkVertex {
  Vec3f pos;     // Local normalized web coords (x,y in [-1.38,1.38], z sag)
  Vec3f tangent; // Unit tangent along silk strand in local web space
  float side;    // -1 or +1 across camera-facing ribbon
  float physRad; // Physical filament half-width in metres
  float kind;    // 0=anchor/frame, 1=spoke, 2=capture spiral, 3=hub/stabilimentum
  float flex;    // 0=pinned anchor tip -> 1=hub max wind bow
  float alongU;  // Distance along filament (for micro-viscid bead shimmer)
  float tipFade; // Smooth opacity taper at anchor tips
};
static_assert(sizeof(SilkVertex) == 48);

struct DewVertex {
  Vec3f center;  // Exact local web point on spoke/spiral
  float flex;    // Exact matching wind flex weight
  float cornerX; // -1 or +1 billboard corner
  float cornerY; // -1 or +1 billboard corner
  float radiusM; // Physical water droplet radius in metres (0.00055..0.0019)
  float seed;    // [0..1] density threshold & glint phase
};
static_assert(sizeof(DewVertex) == 32);

struct SpiderVertex {
  Vec3f pos;
  Vec3f normal;
  Vec3f uvMat; // u, v, partMat (0=abdomen, 1=cephalothorax, 2=leg/palp, 3=eye)
  float ax, ay, az, aw; // side, flexWeight, legPairId, ao
};
static_assert(sizeof(SpiderVertex) == 52);

struct WebArchetypeSlice {
  uint32_t silkFirstIndex = 0;
  uint32_t silkIndexCount = 0;
  uint32_t dewFirstIndex = 0;
  uint32_t dewIndexCount = 0;
};

struct WebCatalogData {
  std::vector<SilkVertex> silkVerts;
  std::vector<uint32_t> silkIndices;
  std::vector<DewVertex> dewVerts;
  std::vector<uint32_t> dewIndices;
  std::array<WebArchetypeSlice, kArchetypeCount> slices{};
};

struct SpiderMeshData {
  std::vector<SpiderVertex> verts;
  std::vector<uint32_t> indices;
};

inline WebCatalogData buildWebCatalogCpu() {
  WebCatalogData out{};

  auto addSilkSeg = [&](Vec3f p0, Vec3f p1, float physRad0, float physRad1,
                        float kind, float flex0, float flex1,
                        float u0, float u1, float fade0, float fade1) {
    Vec3f d = p1 - p0;
    float len = std::sqrt(dot3(d, d));
    if (!(len > 1e-5f) || !std::isfinite(len))
      return;
    Vec3f tan = d * (1.f / len);
    uint32_t base = uint32_t(out.silkVerts.size());
    out.silkVerts.push_back({p0, tan, -1.f, physRad0, kind, flex0, u0, fade0});
    out.silkVerts.push_back({p0, tan, +1.f, physRad0, kind, flex0, u0, fade0});
    out.silkVerts.push_back({p1, tan, +1.f, physRad1, kind, flex1, u1, fade1});
    out.silkVerts.push_back({p1, tan, -1.f, physRad1, kind, flex1, u1, fade1});
    out.silkIndices.push_back(base + 0);
    out.silkIndices.push_back(base + 1);
    out.silkIndices.push_back(base + 2);
    out.silkIndices.push_back(base + 0);
    out.silkIndices.push_back(base + 2);
    out.silkIndices.push_back(base + 3);
  };

  auto addDewBead = [&](Vec3f c, float flex, float radM, float seed) {
    uint32_t base = uint32_t(out.dewVerts.size());
    out.dewVerts.push_back({c, flex, -1.f, -1.f, radM, seed});
    out.dewVerts.push_back({c, flex, +1.f, -1.f, radM, seed});
    out.dewVerts.push_back({c, flex, +1.f, +1.f, radM, seed});
    out.dewVerts.push_back({c, flex, -1.f, +1.f, radM, seed});
    out.dewIndices.push_back(base + 0);
    out.dewIndices.push_back(base + 1);
    out.dewIndices.push_back(base + 2);
    out.dewIndices.push_back(base + 0);
    out.dewIndices.push_back(base + 2);
    out.dewIndices.push_back(base + 3);
  };

  for (int arch = 0; arch < kArchetypeCount; ++arch) {
    const uint32_t silkStart = uint32_t(out.silkIndices.size());
    const uint32_t dewStart = uint32_t(out.dewIndices.size());
    const uint32_t ah = hashWorldCell(arch, 17, 31, uint32_t(arch + 1), 0x5c31e24bu);

    const int numSpokes = (arch == 0) ? 17 : ((arch == 1) ? 15 : 19);
    const int numTurns = (arch == 0) ? 15 : ((arch == 1) ? 13 : 16);
    const int numAnchors = (arch == 1) ? 5 : 6;
    const bool hasOpenSector = (arch == 1);
    const bool hasStabilimentum = (arch == 2);

    // Keep hub strictly at local (0, 0, 0) so perched spiders grip the exact hub;
    // shift outer frame slightly downward/asymmetric (wider lower orb, like real Araneidae).
    const float frameOffX = (hashFloat01(ah, 0u) - 0.5f) * 0.08f;
    const float frameOffY = -(0.06f + 0.05f * hashFloat01(ah, 1u));

    // 1. Irregular polygon of outer twig/stem anchor points (radius 1.12 .. 1.36)
    std::vector<Vec3f> anchors(static_cast<size_t>(numAnchors), Vec3f{});
    std::vector<Vec3f> frameCorners(static_cast<size_t>(numAnchors), Vec3f{});
    for (int i = 0; i < numAnchors; ++i) {
      float baseAng = (float(i) + 0.25f) * kTwoPi / float(numAnchors);
      float ang = baseAng + (hashFloat01(ah, uint32_t(10 + i)) - 0.5f) * 0.34f;
      float frameR = 0.90f + 0.14f * hashFloat01(ah, uint32_t(20 + i));
      float anchorR = 1.12f + 0.18f * hashFloat01(ah, uint32_t(30 + i));
      float zOff = (hashFloat01(ah, uint32_t(40 + i)) - 0.5f) * 0.045f;
      frameCorners[size_t(i)] = {frameOffX + std::cos(ang) * frameR,
                                 frameOffY + std::sin(ang) * frameR, zOff * 0.45f};
      anchors[size_t(i)] = {frameOffX + std::cos(ang) * anchorR,
                            frameOffY + std::sin(ang) * anchorR, zOff};
    }

    // Draw outer anchor mooring guy-lines (4 smooth catenary segments tapering
    // organically in both physical radius and opacity down to 0 at twig anchor tip!)
    for (int i = 0; i < numAnchors; ++i) {
      const Vec3f &fc = frameCorners[size_t(i)];
      const Vec3f &an = anchors[size_t(i)];
      const int aSegs = 4;
      Vec3f prev = fc;
      for (int s = 1; s <= aSegs; ++s) {
        float t0 = float(s - 1) / float(aSegs);
        float t1 = float(s) / float(aSegs);
        Vec3f cur = fc * (1.f - t1) + an * t1;
        cur.y -= 0.018f * 4.f * t1 * (1.f - t1);
        float f0 = 0.16f * std::pow(1.f - t0, 1.5f);
        float f1 = 0.16f * std::pow(1.f - t1, 1.5f);
        float r0 = 0.000056f * (1.f - 0.60f * t0);
        float r1 = 0.000056f * (1.f - 0.60f * t1);
        float fade0 = 1.f - smoothstep01(0.28f, 1.0f, t0);
        float fade1 = 1.f - smoothstep01(0.28f, 1.0f, t1);
        addSilkSeg(prev, cur, r0, r1, 0.f, f0, f1, t0, t1, fade0, fade1);
        prev = cur;
      }

      // Grounding dew pearl near outer frame-anchor junction (moist twig/fern tip)
      const uint32_t jh = hashWorldCell(arch, i, 7, 51u, 0x2e81b47du);
      if (hashFloat01(jh, 0u) < 0.50f) {
        float rJ = 0.00038f + 0.00046f * std::pow(hashFloat01(jh, 1u), 1.5f);
        Vec3f jp = fc;
        jp.y -= rJ * 1.65f;
        addDewBead(jp, 0.16f, std::clamp(rJ, kMinDewRadM, kMaxDewRadM), hashFloat01(jh, 2u));
      }
    }

    // Draw bridge/frame perimeter threads (5 segments per span with organic inward catenary tension)
    for (int i = 0; i < numAnchors; ++i) {
      const Vec3f &a = frameCorners[size_t(i)];
      const Vec3f &b = frameCorners[size_t((i + 1) % numAnchors)];
      const int segs = 5;
      Vec3f prev = a;
      for (int s = 1; s <= segs; ++s) {
        float t0 = float(s - 1) / float(segs);
        float t1 = float(s) / float(segs);
        Vec3f p = a * (1.f - t1) + b * t1;
        float bowIn = 4.f * t1 * (1.f - t1);
        Vec3f toHub = norm3({-p.x, -p.y, 0.f});
        p = p + toHub * (0.062f * bowIn);
        p.y -= 0.015f * bowIn;
        float f0 = 0.16f + 0.14f * 4.f * t0 * (1.f - t0);
        float f1 = 0.16f + 0.14f * bowIn;
        addSilkSeg(prev, p, 0.000050f, 0.000050f, 0.f, f0, f1, t0, t1, 0.94f, 0.94f);
        prev = p;
      }
    }

    // Helper: intersect ray from hub (0,0) at angle theta with the slightly bowed frame polygon
    auto frameRadiusAt = [&](float theta) -> Vec3f {
      float bestT = 0.92f;
      bool found = false;
      Vec3f dir{std::cos(theta), std::sin(theta), 0.f};
      for (int i = 0; i < numAnchors; ++i) {
        Vec3f a = frameCorners[size_t(i)];
        Vec3f b = frameCorners[size_t((i + 1) % numAnchors)];
        float ex = b.x - a.x, ey = b.y - a.y;
        float denom = dir.x * ey - dir.y * ex;
        if (std::abs(denom) < 1e-6f)
          continue;
        float tRay = (a.x * ey - a.y * ex) / denom;
        float uSeg = (a.x * dir.y - a.y * dir.x) / denom;
        if (tRay > 0.15f && uSeg >= -0.002f && uSeg <= 1.002f) {
          float uCl = std::clamp(uSeg, 0.f, 1.f);
          float bowIn = 4.f * uCl * (1.f - uCl);
          Vec3f hit = a * (1.f - uCl) + b * uCl;
          Vec3f toHub = norm3({-hit.x, -hit.y, 0.f});
          hit = hit + toHub * (0.062f * bowIn);
          hit.y -= 0.015f * bowIn;
          float dHit = std::hypot(hit.x, hit.y);
          if (!found || dHit < bestT) {
            bestT = dHit;
            found = true;
          }
        }
      }
      bestT = std::clamp(bestT, 0.62f, 1.06f);
      return {dir.x * bestT, dir.y * bestT, 0.f};
    };

    // 2. Radial spokes with subtle organic angular irregularity & gentle 3D drape
    std::vector<float> spokeAng(static_cast<size_t>(numSpokes), 0.f);
    std::vector<Vec3f> spokeTip(static_cast<size_t>(numSpokes), Vec3f{});
    std::vector<float> spokeZBow(static_cast<size_t>(numSpokes), 0.f);
    const float spokeStep = kTwoPi / float(numSpokes);
    for (int i = 0; i < numSpokes; ++i) {
      float jitter = (hashFloat01(ah, uint32_t(60 + i)) - 0.5f) * spokeStep * 0.26f;
      spokeAng[size_t(i)] = float(i) * spokeStep + jitter;
      spokeTip[size_t(i)] = frameRadiusAt(spokeAng[size_t(i)]);
      spokeZBow[size_t(i)] = (hashFloat01(ah, uint32_t(90 + i)) - 0.5f) * 0.016f;
    }

    auto spokePoint = [&](int si, float frac) -> Vec3f {
      Vec3f tip = spokeTip[size_t(si)];
      Vec3f p = tip * frac;
      // Subtle parabolic gravity drape & micro 3D bow; exact (0,0,0) at hub for spider feet
      const float drape = frac * (1.f - frac);
      p.y -= 0.010f * drape;
      p.z += spokeZBow[size_t(si)] * drape;
      return p;
    };

    auto flexAt = [](float frac) -> float {
      return std::clamp(1.0f - 0.80f * std::pow(std::clamp(frac, 0.f, 1.f), 1.45f), 0.16f, 1.0f);
    };

    for (int i = 0; i < numSpokes; ++i) {
      const int sub = 7;
      for (int s = 0; s < sub; ++s) {
        float t0 = float(s) / float(sub);
        float t1 = float(s + 1) / float(sub);
        Vec3f p0 = spokePoint(i, t0);
        Vec3f p1 = spokePoint(i, t1);
        // Slightly thicker near outer frame attachment, hair-fine toward hub
        float r0 = 0.000038f + 0.000008f * t0;
        float r1 = 0.000038f + 0.000008f * t1;
        addSilkSeg(p0, p1, r0, r1, 1.f, flexAt(t0), flexAt(t1), t0, t1, 1.f, 1.f);

        // Occasional glistening dew beads perched along structural radial spokes
        const uint32_t bh = hashWorldCell(arch, i, s, 91u, 0x3a91c5d7u);
        if (s >= 1 && s <= 5 && hashFloat01(bh, 0u) < 0.24f) {
          float tf = t0 + (t1 - t0) * (0.20f + 0.60f * hashFloat01(bh, 1u));
          float rBead = 0.00024f + 0.00046f * std::pow(hashFloat01(bh, 2u), 1.7f);
          Vec3f bp = spokePoint(i, tf);
          bp.y -= rBead * 1.55f;
          addDewBead(bp, flexAt(tf), std::clamp(rBead, kMinDewRadM, kMaxDewRadM),
                     hashFloat01(bh, 3u));
        }
      }
    }

    // 3. Delicate inner hub stabilizing rings (radius 0.050 .. 0.110 — airy around perched spider)
    for (int ring = 0; ring < 3; ++ring) {
      float rBase = 0.050f + float(ring) * 0.030f;
      for (int i = 0; i < numSpokes; ++i) {
        int ni = (i + 1) % numSpokes;
        float f0 = rBase + 0.005f * float(i) / float(numSpokes);
        float f1 = rBase + 0.005f * float(i + 1) / float(numSpokes);
        Vec3f p0 = spokePoint(i, f0);
        Vec3f p1 = spokePoint(ni, f1);
        addSilkSeg(p0, p1, 0.000030f, 0.000030f, 3.f, flexAt(f0), flexAt(f1),
                   0.f, 0.25f, 0.68f, 0.68f);
      }
    }

    // Optional delicate silk stabilimentum ribbon zigzag near hub (Archetype 2)
    if (hasStabilimentum) {
      for (float dirY : {-1.f, 1.f}) {
        Vec3f prev{0.f, dirY * 0.068f, 0.f};
        for (int z = 1; z <= 5; ++z) {
          float f = 0.068f + float(z) * 0.036f;
          float sideX = (z % 2 == 0 ? 1.f : -1.f) * (0.013f + 0.003f * float(z % 3));
          Vec3f cur{sideX, dirY * f, 0.f};
          addSilkSeg(prev, cur, 0.000052f, 0.000052f, 3.f, flexAt(f - 0.03f), flexAt(f),
                     0.f, 1.f, 0.40f, 0.40f);
          prev = cur;
        }
      }
    }

    // 4. Catenary-sagging logarithmic capture spiral (catSub=5 for silky smooth macro arcs!)
    const float rInner = 0.175f;
    const float rOuter = 0.905f;
    const int openSectorIdx = 3; // Upper-right signal-thread gap on archetype 1
    for (int turn = 0; turn < numTurns; ++turn) {
      for (int i = 0; i < numSpokes; ++i) {
        // Leave organic open sector on archetype 1 & slight natural wear on outer rim
        if (hasOpenSector && i == openSectorIdx && turn >= 2)
          continue;
        const uint32_t sh = hashWorldCell(arch, turn, i, 123u, 0x7b4e19a3u);
        if (turn >= numTurns - 2 && hashFloat01(sh, 0u) < 0.16f)
          continue;

        int ni = (i + 1) % numSpokes;
        float t0 = (float(turn) + float(i) / float(numSpokes)) / float(numTurns);
        float t1 = (float(turn) + float(i + 1) / float(numSpokes)) / float(numTurns);
        if (t1 > 1.0f)
          continue;
        // Organic logarithmic pitch expansion outward with subtle hand-spun jitter
        float turnJit0 = (hashFloat01(ah, uint32_t(130 + turn * 2)) - 0.5f) * 0.007f;
        float turnJit1 = (hashFloat01(ah, uint32_t(131 + turn * 2)) - 0.5f) * 0.007f;
        float f0 = std::clamp(rInner + (rOuter - rInner) * std::pow(t0, 1.15f) + turnJit0,
                              rInner * 0.92f, 0.94f);
        float f1 = std::clamp(rInner + (rOuter - rInner) * std::pow(t1, 1.15f) + turnJit1,
                              rInner * 0.92f, 0.94f);

        Vec3f pA = spokePoint(i, f0);
        Vec3f pB = spokePoint(ni, f1);
        Vec3f span = pB - pA;
        float spanLen = std::sqrt(dot3(span, span));

        // Catenary sag scales with span length + natural dew-weight droop + subtle 3D wave
        const float weightBias = 0.85f + 0.40f * hashFloat01(sh, 19u);
        float sagAmp = std::clamp((spanLen * 0.19f + spanLen * spanLen * 0.30f) * weightBias,
                                  0.005f, 0.048f);
        float zWave = (hashFloat01(sh, 18u) - 0.5f) * 0.010f;

        auto evalSpiralPoint = [&](float s) -> Vec3f {
          Vec3f cur = pA * (1.f - s) + pB * s;
          // True cosh-like weighted catenary curve: slightly fuller belly than pure parabola
          float arch = 4.f * s * (1.f - s);
          float cat = arch * (0.86f + 0.14f * arch);
          cur.y -= sagAmp * cat;
          Vec3f radialDir = norm3({cur.x, cur.y, 0.f});
          cur = cur - radialDir * (sagAmp * 0.24f * cat);
          cur.z += zWave * arch;
          return cur;
        };

        const int catSub = 9;
        Vec3f prev = pA;
        float prevFlex = flexAt(f0);
        float prevU = float(i) + float(turn) * 3.1f;

        for (int cs = 1; cs <= catSub; ++cs) {
          float s = float(cs) / float(catSub);
          float fCur = f0 + (f1 - f0) * s;
          Vec3f cur = evalSpiralPoint(s);
          float curFlex = flexAt(fCur);
          float curU = prevU + s;
          addSilkSeg(prev, cur, 0.000028f, 0.000028f, 2.f, prevFlex, curFlex,
                     prevU, curU, 1.f, 1.f);
          prev = cur;
          prevFlex = curFlex;
        }

        // Plateau-Rayleigh morning-dew pearl necklace along catenary spiral spans:
        // jewel-sized optical droplets near sag bottom + tiny flanking micro-droplets!
        const float beadRoll = hashFloat01(sh, 1u);
        if (beadRoll < 0.50f) {
          // Primary crystal pearl near lower catenary belly (0.42 .. 1.06 mm radius)
          float sMain = 0.30f + 0.40f * hashFloat01(sh, 4u);
          float fMain = f0 + (f1 - f0) * sMain;
          Vec3f bp = evalSpiralPoint(sMain);
          float archMain = 4.f * sMain * (1.f - sMain);
          float sizeBias = 0.80f + 0.36f * archMain;
          float rMain =
              (0.00042f + 0.00062f * std::pow(hashFloat01(sh, 8u), 1.60f)) * sizeBias;
          rMain = std::clamp(rMain, 0.00038f, 0.00106f);
          // Gravity pulls droplet center slightly below silk line so thread pierces top third
          bp.y -= rMain * 1.60f;
          addDewBead(bp, flexAt(fMain), rMain, hashFloat01(sh, 12u) * 0.78f);

          // 1 to 3 crisp flanking satellite micro-droplets along the same spiral span
          const int microCnt = (beadRoll < 0.16f && turn >= 2) ? 3
                               : ((beadRoll < 0.36f) ? 2 : 1);
          for (int mi = 0; mi < microCnt; ++mi) {
            float offset = (mi == 0) ? -0.22f : ((mi == 1) ? 0.22f : (sMain > 0.5f ? -0.36f : 0.36f));
            float sMic = std::clamp(sMain + offset + (hashFloat01(sh, uint32_t(20 + mi)) - 0.5f) * 0.08f,
                                    0.10f, 0.90f);
            float fMic = f0 + (f1 - f0) * sMic;
            Vec3f mp = evalSpiralPoint(sMic);
            float rMic = 0.00018f + 0.00024f * std::pow(hashFloat01(sh, uint32_t(26 + mi)), 1.45f);
            rMic = std::clamp(rMic, kMinDewRadM, 0.00044f);
            mp.y -= rMic * 1.45f;
            float micSeed = 0.12f + 0.84f * hashFloat01(sh, uint32_t(32 + mi));
            addDewBead(mp, flexAt(fMic), rMic, micSeed);
          }
        }
      }
    }

    out.slices[size_t(arch)] = {
        silkStart, uint32_t(out.silkIndices.size()) - silkStart,
        dewStart, uint32_t(out.dewIndices.size()) - dewStart};
  }

  return out;
}

// Build a macro-grade sculpted articulated millimeter Garden Orb-Weaver Spider
// perched head-down (-Y) at the web hub (z = +0.002 m facing outward from web plane).
inline SpiderMeshData buildSpiderMeshCpu() {
  SpiderMeshData out{};

  auto addVert = [&](Vec3f p, Vec3f n, float u, float v, float mat,
                     float ax, float ay, float az, float ao) -> uint32_t {
    uint32_t idx = uint32_t(out.verts.size());
    out.verts.push_back({p, norm3(n), {u, v, mat}, ax, ay, az, ao});
    return idx;
  };
  auto addQuad = [&](uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    out.indices.push_back(a);
    out.indices.push_back(b);
    out.indices.push_back(c);
    out.indices.push_back(a);
    out.indices.push_back(c);
    out.indices.push_back(d);
  };

  auto addEllipsoid = [&](Vec3f center, Vec3f radii, float mat,
                          int segU, int segV, int sculptMode) {
    // sculptMode: 0 = plain, 1 = orb-weaver heart/pear abdomen with shoulder humps
    // and dorsal sigilla dimples, 2 = prosoma carapace with thoracic fovea & ocular ridge
    auto evalSurf = [&](float th, float phi) -> Vec3f {
      float cp = std::cos(phi), sp = std::sin(phi);
      float ct = std::cos(th), st = std::sin(th);
      float x = cp * ct * radii.x;
      float y = sp * radii.y;
      float z = cp * st * radii.z;
      if (sculptMode == 1) {
        // Tapered posterior spinneret apex (+Y) + broad anterior shoulders (-Y)
        float taper = 1.0f - 0.42f * std::max(0.f, sp) +
                      0.22f * std::exp(-std::pow((sp + 0.28f) * 2.5f, 2.f)) -
                      0.14f * std::exp(-std::pow((sp + 0.88f) * 3.8f, 2.f));
        x *= taper;
        z *= taper;
        // Twin subtle Araneus anterior dorsal shoulder tubercles
        float dorsal = std::max(0.f, st);
        float hump = 0.00072f * std::exp(-std::pow((sp + 0.24f) * 3.1f, 2.f)) *
                     std::pow(std::abs(ct), 1.5f) * dorsal;
        // Subtle recessed dorsal sigilla (4 tiny muscle dimples on upper abdomen)
        float sig1 = std::exp(-std::pow((sp + 0.05f) * 7.5f, 2.f) -
                              std::pow((std::abs(ct) - 0.34f) * 8.0f, 2.f));
        float sig2 = std::exp(-std::pow((sp - 0.28f) * 8.0f, 2.f) -
                              std::pow((std::abs(ct) - 0.26f) * 8.5f, 2.f));
        float dimple = -0.00018f * (sig1 + 0.8f * sig2) * dorsal;
        // Gently flatten ventral underside facing web plane
        if (st < 0.f)
          z *= 0.82f;
        z += hump + dimple;
      } else if (sculptMode == 2) {
        // Cephalothorax narrows slightly anteriorly toward eyes (-Y), gently domes dorsally
        float narrow = 1.0f - 0.20f * std::max(0.f, -sp) + 0.08f * std::exp(-std::pow((sp - 0.15f) * 2.5f, 2.f));
        x *= narrow;
        float dorsal = std::max(0.f, st);
        // Subtle thoracic fovea depression & raised anterior ocular tubercle
        float fovea = -0.00022f * std::exp(-std::pow((sp - 0.12f) * 5.0f, 2.f) -
                                           std::pow(ct * 4.5f, 2.f)) * dorsal;
        float ocular = 0.00032f * std::exp(-std::pow((sp + 0.78f) * 4.2f, 2.f)) *
                       std::exp(-std::pow(ct * 2.4f, 2.f)) * dorsal;
        z += fovea + ocular;
      }
      return {center.x + x, center.y + y, center.z + z};
    };

    std::vector<uint32_t> grid(size_t((segV + 1) * (segU + 1)));
    const float eps = 0.015f;
    for (int iv = 0; iv <= segV; ++iv) {
      float vf = float(iv) / float(segV);
      float phi = (-0.492f + 0.984f * vf) * kPi;
      for (int iu = 0; iu <= segU; ++iu) {
        float uf = float(iu % segU) / float(segU);
        float th = uf * kTwoPi;
        Vec3f p = evalSurf(th, phi);
        Vec3f pU1 = evalSurf(th + eps, phi);
        Vec3f pU0 = evalSurf(th - eps, phi);
        Vec3f pV1 = evalSurf(th, std::min(phi + eps, 0.498f * kPi));
        Vec3f pV0 = evalSurf(th, std::max(phi - eps, -0.498f * kPi));
        Vec3f dU = pU1 - pU0;
        Vec3f dV = pV1 - pV0;
        Vec3f n = norm3(cross3(dV, dU),
                        norm3({std::cos(phi) * std::cos(th), std::sin(phi),
                               std::cos(phi) * std::sin(th)}));
        // Ensure outward normal
        Vec3f outHint{std::cos(phi) * std::cos(th), std::sin(phi),
                      std::cos(phi) * std::sin(th)};
        if (dot3(n, outHint) < 0.f)
          n = n * -1.f;
        float ao = std::clamp(0.42f + 0.58f * (0.5f + 0.5f * std::sin(th)), 0.34f, 1.f);
        grid[size_t(iv * (segU + 1) + iu)] =
            addVert(p, n, uf, vf, mat, 0.f, sculptMode == 1 ? 1.f : 0.f, 0.f, ao);
      }
    }
    for (int iv = 0; iv < segV; ++iv) {
      for (int iu = 0; iu < segU; ++iu) {
        addQuad(grid[size_t(iv * (segU + 1) + iu)],
                grid[size_t(iv * (segU + 1) + iu + 1)],
                grid[size_t((iv + 1) * (segU + 1) + iu + 1)],
                grid[size_t((iv + 1) * (segU + 1) + iu)]);
      }
    }
  };

  // Smooth parallel-transport tube builder with zero knee twist pinching
  auto addLimb = [&](const std::vector<Vec3f> &pts, const std::vector<float> &rad,
                     int sides, float mat, float sideSign, float pairId) {
    if (pts.size() < 2)
      return;
    std::vector<uint32_t> grid(pts.size() * size_t(sides + 1));
    Vec3f prevDir = norm3(pts[1] - pts[0], {0.f, 1.f, 0.f});
    Vec3f ref = std::abs(prevDir.z) < 0.88f ? Vec3f{0.f, 0.f, 1.f} : Vec3f{1.f, 0.f, 0.f};
    Vec3f side = norm3(cross3(prevDir, ref), {1.f, 0.f, 0.f});
    Vec3f binorm = norm3(cross3(side, prevDir), {0.f, 0.f, 1.f});

    for (size_t i = 0; i < pts.size(); ++i) {
      float t = float(i) / float(pts.size() - 1);
      Vec3f dir;
      if (i == 0)
        dir = norm3(pts[1] - pts[0], prevDir);
      else if (i + 1 == pts.size())
        dir = norm3(pts[i] - pts[i - 1], prevDir);
      else
        dir = norm3(pts[i + 1] - pts[i - 1], prevDir);

      // Parallel-transport frame along the articulated leg so knee joints stay smooth
      Vec3f projSide = side - dir * dot3(side, dir);
      if (dot3(projSide, projSide) > 1e-8f) {
        side = norm3(projSide, side);
        binorm = norm3(cross3(side, dir), binorm);
      }
      prevDir = dir;

      float ao = std::clamp(0.48f + 0.52f * (1.f - 0.28f * t), 0.35f, 1.f);
      // Flex peaks near mid-knee (stays pinned at thorax root and tarsal claw tip!)
      float flexW = 4.f * t * (1.f - t);
      for (int s = 0; s <= sides; ++s) {
        float u = float(s % sides) / float(sides);
        float a = u * kTwoPi;
        Vec3f n = side * std::cos(a) + binorm * std::sin(a);
        Vec3f p = pts[i] + n * rad[i];
        grid[i * size_t(sides + 1) + size_t(s)] =
            addVert(p, n, u, t, mat, sideSign, flexW, pairId, ao);
      }
    }
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
      for (int s = 0; s < sides; ++s) {
        addQuad(grid[i * size_t(sides + 1) + size_t(s)],
                grid[i * size_t(sides + 1) + size_t(s + 1)],
                grid[(i + 1) * size_t(sides + 1) + size_t(s + 1)],
                grid[(i + 1) * size_t(sides + 1) + size_t(s)]);
      }
    }
  };

  // Head-down orientation in web plane:
  // +Y = posterior (abdomen up), -Y = anterior (cephalothorax/head down), +Z = dorsal outward
  const float baseZ = 0.0022f;
  // Sculpted orb-weaver abdomen (opisthosoma) with heart shoulders & sigilla dimples
  addEllipsoid({0.f, +0.0046f, baseZ + 0.0019f}, {0.0041f, 0.0056f, 0.0036f}, 0.f, 22, 14, 1);
  // Subtle narrow waist pedicel bridging abdomen and prosoma
  addEllipsoid({0.f, +0.0002f, baseZ + 0.0007f}, {0.0011f, 0.0011f, 0.0009f}, 1.f, 10, 6, 0);
  // Posterior spinneret apex cluster gripping anchor silk
  addEllipsoid({0.f, +0.0098f, baseZ + 0.0006f}, {0.00085f, 0.0011f, 0.00075f}, 1.f, 10, 6, 0);
  // Sculpted glossy cephalothorax (prosoma) with thoracic fovea & ocular tubercle
  addEllipsoid({0.f, -0.0023f, baseZ + 0.0006f}, {0.0025f, 0.0031f, 0.0019f}, 1.f, 16, 10, 2);

  // Pair of glossy dark-amber chelicerae (jaw bases) + 8 glistening obsidian eyes!
  for (float s : {-1.f, 1.f}) {
    addEllipsoid({s * 0.00068f, -0.0051f, baseZ - 0.0001f}, {0.00058f, 0.00085f, 0.00055f}, 1.f, 8, 6, 0);
    // Anterior median eye (largest front pair)
    addEllipsoid({s * 0.00048f, -0.00525f, baseZ + 0.00115f}, {0.00034f, 0.00034f, 0.00034f}, 3.f, 8, 5, 0);
    // Posterior median eye (slightly above & behind)
    addEllipsoid({s * 0.00058f, -0.00470f, baseZ + 0.00160f}, {0.00028f, 0.00028f, 0.00028f}, 3.f, 6, 4, 0);
    // Anterior & posterior lateral eye triad pair on front corners
    addEllipsoid({s * 0.00138f, -0.00472f, baseZ + 0.00092f}, {0.00024f, 0.00024f, 0.00024f}, 3.f, 6, 4, 0);
    addEllipsoid({s * 0.00150f, -0.00428f, baseZ + 0.00118f}, {0.00022f, 0.00022f, 0.00022f}, 3.f, 6, 4, 0);
  }

  // Pair of curved sensory pedipalps + 8 articulated 10-station anatomical spider legs
  // (smoothly curved femur -> rounded patella knee -> slender tibia -> metatarsus -> fine tarsus claw!)
  for (float s : {-1.f, 1.f}) {
    // Pedipalp (6 stations, 8 sides)
    addLimb({{s * 0.0010f, -0.0044f, baseZ + 0.0001f},
             {s * 0.0018f, -0.0054f, baseZ + 0.0007f},
             {s * 0.0023f, -0.0067f, baseZ + 0.0008f},
             {s * 0.0023f, -0.0079f, baseZ + 0.0003f},
             {s * 0.0018f, -0.0089f, baseZ - 0.0005f},
             {s * 0.0012f, -0.0095f, 0.00025f}},
            {0.00040f, 0.00038f, 0.00034f, 0.00029f, 0.00022f, 0.00013f}, 8, 2.f, s, 0.f);

    // Leg Pair I (longest anterior pair reaching gracefully down-outward along lower spokes)
    addLimb({{s * 0.0018f, -0.0031f, baseZ + 0.0003f},
             {s * 0.0042f, -0.0048f, baseZ + 0.0028f},
             {s * 0.0066f, -0.0069f, baseZ + 0.0049f},
             {s * 0.0079f, -0.0084f, baseZ + 0.0056f}, // Femur apex
             {s * 0.0088f, -0.0098f, baseZ + 0.0053f}, // Patella knee bulge
             {s * 0.0102f, -0.0119f, baseZ + 0.0041f}, // Upper tibia
             {s * 0.0114f, -0.0144f, baseZ + 0.0027f}, // Lower tibia
             {s * 0.0118f, -0.0165f, baseZ + 0.0017f}, // Distal tibia joint
             {s * 0.0108f, -0.0191f, baseZ + 0.0007f}, // Metatarsus
             {s * 0.0094f, -0.0216f, 0.00015f}},       // Tarsal claw gripping silk
            {0.00064f, 0.00062f, 0.00056f, 0.00049f, 0.00053f, 0.00042f, 0.00034f, 0.00030f, 0.00020f, 0.00010f},
            10, 2.f, s, 1.f);

    // Leg Pair II (front-lateral gripping mid-lower spokes)
    addLimb({{s * 0.0020f, -0.0022f, baseZ + 0.0003f},
             {s * 0.0048f, -0.0028f, baseZ + 0.0025f},
             {s * 0.0076f, -0.0037f, baseZ + 0.0044f},
             {s * 0.0093f, -0.0044f, baseZ + 0.0049f},
             {s * 0.0104f, -0.0054f, baseZ + 0.0045f},
             {s * 0.0120f, -0.0068f, baseZ + 0.0033f},
             {s * 0.0134f, -0.0085f, baseZ + 0.0021f},
             {s * 0.0141f, -0.0100f, baseZ + 0.0013f},
             {s * 0.0137f, -0.0120f, baseZ + 0.0005f},
             {s * 0.0129f, -0.0138f, 0.00015f}},
            {0.00060f, 0.00058f, 0.00052f, 0.00045f, 0.00049f, 0.00038f, 0.00031f, 0.00027f, 0.00018f, 0.00010f},
            10, 2.f, s, 2.f);

    // Leg Pair III (shorter lateral stabilizing legs)
    addLimb({{s * 0.0020f, -0.0010f, baseZ + 0.0002f},
             {s * 0.0042f, -0.0001f, baseZ + 0.0020f},
             {s * 0.0064f, +0.0008f, baseZ + 0.0036f},
             {s * 0.0076f, +0.0014f, baseZ + 0.0038f},
             {s * 0.0086f, +0.0020f, baseZ + 0.0031f},
             {s * 0.0097f, +0.0027f, baseZ + 0.0019f},
             {s * 0.0104f, +0.0035f, baseZ + 0.0010f},
             {s * 0.0099f, +0.0045f, baseZ + 0.0004f},
             {s * 0.0092f, +0.0053f, 0.00015f}},
            {0.00052f, 0.00050f, 0.00045f, 0.00040f, 0.00043f, 0.00031f, 0.00024f, 0.00016f, 0.00009f},
            8, 2.f, s, 3.f);

    // Leg Pair IV (long rear-up legs anchoring upper hub spokes)
    addLimb({{s * 0.0018f, +0.0002f, baseZ + 0.0003f},
             {s * 0.0040f, +0.0029f, baseZ + 0.0026f},
             {s * 0.0062f, +0.0056f, baseZ + 0.0045f},
             {s * 0.0074f, +0.0072f, baseZ + 0.0050f},
             {s * 0.0083f, +0.0086f, baseZ + 0.0046f},
             {s * 0.0094f, +0.0108f, baseZ + 0.0034f},
             {s * 0.0102f, +0.0131f, baseZ + 0.0022f},
             {s * 0.0104f, +0.0149f, baseZ + 0.0014f},
             {s * 0.0095f, +0.0173f, baseZ + 0.0006f},
             {s * 0.0084f, +0.0195f, 0.00015f}},
            {0.00060f, 0.00058f, 0.00052f, 0.00045f, 0.00049f, 0.00038f, 0.00031f, 0.00027f, 0.00018f, 0.00010f},
            10, 2.f, s, 4.f);
  }

  return out;
}

#ifndef PLANET_MICRO_GOSSAMER_CPU_ONLY

// =============================================================================
// GPU Shaders & Dedicated Camera-Local Gossamer Silk + Dew + Spider Renderer
// =============================================================================

struct WebGpuInstance {
  V3 hubRel;       // Eye-relative hub position (metres)
  float radiusM;   // Web orb radius (metres)
  V3 right;        // Web plane right unit vector
  float dewDensity;
  V3 up;           // Web plane up unit vector
  float windPhase;
  V3 normal;       // Web plane normal (wind bow axis)
  float seed;      // [0..1] subtle silk iridescence / species tint
};
static_assert(sizeof(WebGpuInstance) == 64);

struct SpiderGpuInstance {
  V3 hubRel;
  float radiusM;
  V3 right;
  float spiderScale;
  V3 up;
  float windPhase;
  V3 normal;
  float speciesTint;
};
static_assert(sizeof(SpiderGpuInstance) == 64);

// Shared GLSL wind-bow + subtle strand micro-flutter displacement so silk
// threads, dew beads, and perched hub spider stay 100% locked together!
inline const std::string gossamerWindGLSL = R"GLSL(
vec3 evalWebWindOffset(vec3 webNormal, vec3 webUp, vec3 localPos, float radiusM,
                       float windPhase, float flexWeight,
                       float simTime, float windAmp) {
  float gust1 = sin(simTime * 1.35 + windPhase);
  float gust2 = sin(simTime * 2.95 + windPhase * 2.31) * 0.40;
  float strandPhase = localPos.x * 5.2 + localPos.y * 4.1;
  float flutter = sin(simTime * 9.8 + windPhase * 4.3 + strandPhase) * 0.16 +
                  sin(simTime * 15.4 + windPhase * 2.7 - strandPhase * 1.3) * 0.07;
  float bow = (0.24 + 0.50 * (0.5 + 0.5 * gust1) + 0.20 * gust2 + flutter) *
              windAmp * radiusM * 0.15 * flexWeight;
  float droop = abs(bow) * 0.16 * flexWeight;
  return webNormal * bow - webUp * droop;
}
)GLSL";

// Anti-aliased sub-pixel hair-fine silk filament vertex shader with exact
// linear coverage conservation and smooth screen-space thinning.
inline const std::string gossamerSilkVertexSource =
    std::string("#version 460 core\n") + gossamerWindGLSL + R"GLSL(
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aTangent;
layout(location = 2) in vec4 aMeta; // side, physRad, kind, flex
layout(location = 3) in vec2 aExtra; // alongU, tipFade

struct WebInstance {
  vec4 hubRadius;   // hubRel.xyz, radiusM
  vec4 rightDew;    // right.xyz, dewDensity
  vec4 upPhase;     // up.xyz, windPhase
  vec4 normSeed;    // normal.xyz, seed
};

layout(std430, binding = 0) readonly buffer WebInstances {
  WebInstance instances[];
};

uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir;
uniform int baseInstanceOffset;
uniform vec2 fadeRange;
uniform float simTime;
uniform float windAmp;
uniform float pixelScalePerM; // (2.0 * tanHalfFov) / viewportHeight

out vec3 vRel;
out vec3 vTangentW;
out float vAcross;
out float vCoverage;
out float vFade;
out float vKind;
out float vAlongU;
out float vSeed;
out float vPixRatio;

void main() {
  WebInstance inst = instances[baseInstanceOffset + gl_InstanceID];
  vec3 hubRel = inst.hubRadius.xyz;
  float radiusM = inst.hubRadius.w;
  float dist = length(hubRel);
  float fade = smoothstep(0.05, 0.15, dist) *
               (1.0 - smoothstep(fadeRange.x, fadeRange.y, dist));

  vec3 R = inst.rightDew.xyz;
  vec3 U = inst.upPhase.xyz;
  vec3 N = inst.normSeed.xyz;
  float windPhase = inst.upPhase.w;
  float flexW = aMeta.w;

  vec3 localScaled = aPos * radiusM;
  vec3 windOff = evalWebWindOffset(N, U, aPos, radiusM, windPhase, flexW, simTime, windAmp);
  vec3 relCenter = hubRel + R * localScaled.x + U * localScaled.y + N * localScaled.z + windOff;
  vec3 tanW = normalize(R * aTangent.x + U * aTangent.y + N * aTangent.z);

  vec3 viewDir = normalize(-relCenter);
  vec3 ribbonPerp = cross(tanW, viewDir);
  float pLen = length(ribbonPerp);
  ribbonPerp = (pLen > 1e-4) ? (ribbonPerp / pLen) : rightDir;

  float zCam = max(dot(relCenter, forwardDir), 0.05);
  float pixelWorldM = zCam * pixelScalePerM;
  float physHalfW = aMeta.y;
  // Rasterize at >= 0.72 px half-width to avoid sub-pixel dropout/aliasing,
  // while linearly attenuating optical coverage to true hair-fine silk width.
  float minHalfW = 0.72 * pixelWorldM;
  float renderHalfW = max(physHalfW, minHalfW);
  float planeFacing = smoothstep(0.10, 0.48, abs(dot(N, viewDir)));
  float coverage = clamp(physHalfW / max(renderHalfW, 1e-7), 0.0, 1.0) * planeFacing;

  vec3 rel = relCenter + ribbonPerp * (aMeta.x * renderHalfW);

  vRel = rel;
  vTangentW = tanW;
  vAcross = aMeta.x;
  vCoverage = coverage;
  vFade = fade * aExtra.y;
  vKind = aMeta.z;
  vAlongU = aExtra.x;
  vSeed = inst.normSeed.w;
  vPixRatio = physHalfW / max(pixelWorldM, 1e-7);

  vec3 camPos = vec3(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir));
  gl_Position = projection * vec4(camPos, 1.0);
}
)GLSL";

inline const std::string gossamerSilkFragmentSource =
    std::string("#version 460 core\n") + pbrGLSL + skyProbeGLSL + shadowGLSL +
    farShadowGLSL + terrainLightGLSL + R"GLSL(
uniform vec3 radialUp;
uniform int macroDepthMode;

in vec3 vRel;
in vec3 vTangentW;
in float vAcross;
in float vCoverage;
in float vFade;
in float vKind;
in float vAlongU;
in float vSeed;
in float vPixRatio;

layout(location = 0) out vec4 color;

void main() {
  if (vFade < 0.008)
    discard;

  // Screen-space fwidth-coupled hair-fine cylindrical cross-section:
  // razor-thin luminous core with silky AA edge rolloff (zero blocky stairsteps!).
  float ax = abs(vAcross);
  float dx = max(fwidth(vAcross), 0.18);
  float edgeAA = smoothstep(1.0, max(0.0, 1.0 - dx * 1.50), ax);
  float coreTight = mix(9.2, 6.2, clamp(vPixRatio, 0.0, 1.0));
  float core = exp(-ax * ax * coreTight);
  float profile = edgeAA * (0.14 + 0.86 * core);
  if (profile < 0.012)
    discard;

  vec3 up = normalize(radialUp);
  vec3 V = normalize(-vRel);
  vec3 T = normalize(vTangentW);

  // Strictly shadow-coupled lighting (terrainShadow + forestSample):
  // shaded silk stays whisper-faint; sunlit grazing/backlit silk ignites!
  vec3 sunCol = sunColorAt(up, 0.0);
  float volumeShare = 0.0;
  float lit = dot(sunCol, vec3(1.0)) > 0.0
                  ? terrainShadow(vRel, up, up, 0.0, volumeShare)
                  : 0.0;
  ForestLight stand = forestSample(vRel, up);
  lit *= mix(1.0, stand.sunT, volumeShare);

  // Cylindrical fiber Marschner / Kajiya-Kay diffraction & backlit grazing optics
  float TdotL = dot(T, sun);
  float TdotV = dot(T, V);
  float sinTL = sqrt(max(0.0, 1.0 - TdotL * TdotL));
  float sinTV = sqrt(max(0.0, 1.0 - TdotV * TdotV));

  vec3 Lperp = sun - T * TdotL;
  vec3 Vperp = V - T * TdotV;
  float LpLen = length(Lperp);
  float VpLen = length(Vperp);
  float cosPhi = (LpLen > 1e-4 && VpLen > 1e-4)
                     ? clamp(dot(Lperp / LpLen, Vperp / VpLen), -1.0, 1.0)
                     : 0.0;

  // Forward cathedral backlight + organic cylindrical specular along filament
  float backLight = pow(max(dot(-V, sun), 0.0), 3.2);
  float azimForward = 0.28 + 0.72 * pow(max(0.0, -cosPhi), 2.0);
  float grazingScatter = pow(sinTL * sinTV, 1.05) * azimForward;

  vec3 H = normalize(V + sun);
  float TdotH = dot(T, H);
  float sinTH = sqrt(max(0.0, 1.0 - TdotH * TdotH));
  // Subtle twist/micro-tension shimmer along strand prevents rigid vertical bars
  float twistMod = 0.58 + 0.42 * sin(vAlongU * 11.0 + vSeed * 6.283 + TdotV * 5.0);
  float specGlint = pow(sinTH, 36.0) * sinTL * twistMod;
  float wideSpec = pow(sinTH, 9.0) * sinTL;

  // Band-limited microscopic viscid glue-bead shimmer on sticky capture spirals (kind == 2)
  float microBead = 1.0;
  if (vKind > 1.5 && vKind < 2.5) {
    float freq = 52.0;
    float du = max(fwidth(vAlongU) * freq, 1e-4);
    float aa = 1.0 - smoothstep(0.28, 1.10, du);
    float pulse = pow(max(0.0, sin(vAlongU * freq * 6.2831853)), 4.0);
    microBead = 1.0 + aa * 0.45 * pulse;
  }

  // Subtle thin-film prismatic diffraction iridescence (champagne-silver,
  // rose-gold, pale turquoise-violet shimmer ONLY in sunlit grazing/backlight)
  float iridPhase = TdotV * 13.0 + TdotL * 7.0 + vAlongU * 8.6 + vSeed * 6.283;
  vec3 prismatic = vec3(1.04, 0.98, 0.92) +
                   0.42 * cos(iridPhase + vec3(0.0, 2.094, 4.188));
  float iridMix = clamp(0.30 + 0.65 * backLight + 0.55 * specGlint, 0.0, 0.92);
  vec3 silkTint = mix(vec3(0.95, 0.94, 0.90), prismatic, iridMix);

  // Shaded silk stays a whisper-delicate cool silver ghost (never chalky ivory!)
  float skyVis = max(stand.skyT, 0.24);
  vec3 skyAmb = (skyIrradiance(up, up, sun) * 0.065 + stand.bounce * 0.075) *
                skyVis * vec3(0.78, 0.86, 0.93);

  vec3 cylN = normalize(cross(T, cross(V, T)) + up * 1e-4);
  vec3 skyGlint = min(skyReflection(reflect(-V, cylN), up, sun, 0.14), vec3(2.8)) *
                  skyVis * (0.14 + 0.24 * pow(sinTV, 1.7)) * microBead;

  // Energy-bounded sunlit silk radiance so highlights glisten warm-silver +
  // delicate prismatic colors instead of clipping AgX into bloomed white bars!
  float kindGain = (vKind > 2.5) ? 0.86 : ((vKind > 1.5) ? 1.18 : 1.02);
  vec3 directSilk = min(sunCol * lit, vec3(3.8)) * silkTint * kindGain * microBead *
                    (0.45 * grazingScatter + 0.52 * wideSpec +
                     1.85 * backLight * sinTL + 1.65 * specGlint);

  vec3 radiance = skyAmb + skyGlint + directSilk;

  // Strict linear sub-pixel optical coverage conservation (no sqrt inflation!):
  // shaded or distant threads become whisper-fine; sunlit macro silk sparkles!
  float sunCatch = lit * clamp(0.32 * grazingScatter + 0.55 * wideSpec +
                               1.25 * backLight * sinTL + 1.30 * specGlint,
                               0.0, 1.35);
  float glintFactor = clamp(sunCatch, 0.0, 1.0);
  float dist = length(vRel);
  float macroPresence = mix(1.85, 0.95, smoothstep(0.32, 1.65, dist));
  float baseAlpha = mix(0.14, 0.78, glintFactor);
  float alpha = clamp(baseAlpha * vCoverage * profile * vFade * macroPresence,
                      0.0, mix(0.56, 0.34, smoothstep(0.40, 1.50, dist)));
  if (macroDepthMode != 0 && alpha < 0.018)
    discard;
  if (alpha < 0.005)
    discard;

  color = vec4(radiance, alpha);
}
)GLSL";

// Crystal morning-dew beads strung along silk strands (macro ball-lens sphere impostor!)
inline const std::string gossamerDewVertexSource =
    std::string("#version 460 core\n") + gossamerWindGLSL + R"GLSL(
layout(location = 0) in vec4 aCenterFlex; // center.xyz, flexWeight
layout(location = 1) in vec4 aCornerRad;  // cornerX, cornerY, radiusM, seed

struct WebInstance {
  vec4 hubRadius;
  vec4 rightDew;
  vec4 upPhase;
  vec4 normSeed;
};

layout(std430, binding = 0) readonly buffer WebInstances {
  WebInstance instances[];
};

uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir;
uniform int baseInstanceOffset;
uniform vec2 fadeRange;
uniform float simTime;
uniform float windAmp;
uniform float pixelScalePerM;

out vec3 vRel;
out vec2 vQuad;
out float vCoverage;
out float vFade;
out float vSeed;
out float vRadiusPx;

void main() {
  WebInstance inst = instances[baseInstanceOffset + gl_InstanceID];
  vec3 hubRel = inst.hubRadius.xyz;
  float radiusM = inst.hubRadius.w;
  float dewDensity = inst.rightDew.w;
  float beadSeed = aCornerRad.w;

  // Smoothly cull excess beads in drier micro-sites via per-bead seed threshold
  float dewActive = smoothstep(beadSeed - 0.06, beadSeed + 0.08, dewDensity);

  float dist = length(hubRel);
  float fade = dewActive * smoothstep(0.05, 0.15, dist) *
               (1.0 - smoothstep(fadeRange.x, fadeRange.y, dist));

  vec3 R = inst.rightDew.xyz;
  vec3 U = inst.upPhase.xyz;
  vec3 N = inst.normSeed.xyz;
  float windPhase = inst.upPhase.w;
  float flexW = aCenterFlex.w;

  vec3 localScaled = aCenterFlex.xyz * radiusM;
  vec3 windOff = evalWebWindOffset(N, U, aCenterFlex.xyz, radiusM, windPhase, flexW, simTime, windAmp);
  vec3 relCenter = hubRel + R * localScaled.x + U * localScaled.y + N * localScaled.z + windOff;

  float zCam = max(dot(relCenter, forwardDir), 0.05);
  float pixelWorldM = zCam * pixelScalePerM;
  float physRad = aCornerRad.z * (0.90 + 0.24 * dewDensity);
  vec3 viewDir = normalize(-relCenter);
  float planeFacing = smoothstep(0.08, 0.42, abs(dot(N, viewDir)));
  float minRad = 1.10 * pixelWorldM;
  float renderRad = max(physRad, minRad) * step(0.01, fade * planeFacing);
  float coverage = clamp(physRad / max(renderRad, 1e-7), 0.0, 1.0) * planeFacing;

  // Pull droplet center slightly toward camera so it sits cleanly over its host silk strand
  vec2 q = aCornerRad.xy;
  vec3 rel = relCenter + viewDir * (renderRad * 0.45) +
             rightDir * (q.x * renderRad) + upDir * (q.y * renderRad);

  vRel = rel;
  vQuad = q;
  vCoverage = coverage;
  vFade = fade;
  vSeed = beadSeed;
  vRadiusPx = physRad / max(pixelWorldM, 1e-7);

  vec3 camPos = vec3(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir));
  gl_Position = projection * vec4(camPos, 1.0);
}
)GLSL";

inline const std::string gossamerDewFragmentSource =
    std::string("#version 460 core\n") + pbrGLSL + skyProbeGLSL + shadowGLSL +
    farShadowGLSL + terrainLightGLSL + R"GLSL(
uniform vec3 radialUp;
uniform vec3 rightDir, upDir;
uniform int macroDepthMode;

in vec3 vRel;
in vec2 vQuad;
in float vCoverage;
in float vFade;
in float vSeed;
in float vRadiusPx;

layout(location = 0) out vec4 color;

void main() {
  float r = length(vQuad);
  if (r > 1.0 || vFade < 0.01)
    discard;

  float edgeAA = max(fwidth(r), 0.05);
  float sphereMask = 1.0 - smoothstep(1.0 - edgeAA * 1.15, 1.0 + edgeAA * 0.15, r);
  if (sphereMask < 0.02)
    discard;
  if (macroDepthMode != 0 && r > 0.96)
    discard;

  vec3 up = normalize(radialUp);
  vec3 V = normalize(-vRel);
  float nz = sqrt(max(0.0, 1.0 - r * r));
  vec3 n = normalize(rightDir * vQuad.x + upDir * vQuad.y + V * nz);

  float NoV = clamp(dot(n, V), 0.001, 1.0);
  float NoL = max(dot(n, sun), 0.0);
  vec3 H = normalize(V + sun);
  float NoH = max(dot(n, H), 0.0);
  float VoH = max(dot(V, H), 0.0);

  vec3 sunCol = sunColorAt(up, 0.0);
  float volumeShare = 0.0;
  float lit = dot(sunCol, vec3(1.0)) > 0.0
                  ? terrainShadow(vRel, n, up, 0.0, volumeShare)
                  : 0.0;
  ForestLight stand = forestSample(vRel, n);
  lit *= mix(1.0, stand.sunT, volumeShare);

  // Miniature Optical Ball-Lens Water Droplet (IOR = 1.333, F0 = 0.021):
  // Real macro water droplets are 85% dark/translucent refractive glass with a
  // crisp dark TIR meniscus ring, localized inverted sky/foliage caustic belly,
  // and a razor-sharp pinpoint sunlit diamond glint (never opaque white pearls!).
  float rough = mix(0.022, 0.011, smoothstep(1.2, 4.0, vRadiusPx));
  float alpha2 = rough * rough;
  vec3 F = fresnelSchlick(vec3(0.021), VoH);
  vec3 specPinpoint = (NoL > 0.0 && lit > 0.001)
                          ? F * PI * distributionGGX(NoH, alpha2) * visibilityGGX(NoV, NoL, alpha2)
                          : vec3(0.0);
  specPinpoint = min(specPinpoint, vec3(14.0));

  // Secondary tiny internal back-wall reflection spark opposite primary glint
  vec3 Hback = normalize(V - sun);
  float backSpark = pow(max(dot(n, -Hback), 0.0), 110.0) * smoothstep(0.28, 0.76, r);

  // Optical ball-lens inversion: lower belly refracts sky opening; upper belly
  // refracts dark emerald-amber woodland floor/moss (capped well below AgX clip!)
  vec3 refrDir = normalize(-V - n * 1.52);
  float refrUp = dot(refrDir, up);
  float skyVis = max(stand.skyT, 0.34);
  vec3 invSky = min(skyReflection(normalize(refrDir + up * 0.22), up, sun, 0.05), vec3(2.8)) *
                skyVis * 0.34;
  vec3 invFoliage = (stand.bounce * vec3(0.36, 0.58, 0.22) +
                     vec3(0.012, 0.032, 0.010)) * skyVis;
  float invHorizon = smoothstep(-0.24, 0.28, refrUp);
  vec3 refrInterior = mix(invFoliage, invSky, invHorizon);

  // Localized refracted sun caustic crescent ONLY on the opposite-sun belly
  // with subtle RGB chromatic dispersion (no uniform white flood across sphere!)
  float rimBand = smoothstep(0.34, 0.86, r) * (1.0 - smoothstep(0.91, 0.99, r));
  float causticCoreR = pow(max(dot(n, normalize(-sun + rightDir * 0.06)), 0.0), 7.0);
  float causticCoreG = pow(max(dot(n, -sun), 0.0), 7.5);
  float causticCoreB = pow(max(dot(n, normalize(-sun - rightDir * 0.06)), 0.0), 8.0);
  vec3 dispCaustic = vec3(causticCoreR * 1.28, causticCoreG * 1.00, causticCoreB * 0.82) * rimBand;
  // Also refract ambient sky-opening caustic into lower belly even under dappled shade
  float skyCaustic = pow(max(dot(n, -up), 0.0), 3.6) * rimBand;
  float backCrescent = pow(max(dot(-V, sun), 0.0), 3.4) *
                       pow(max(dot(n, -up), 0.0), 2.0) * rimBand;
  vec3 sunCapped = min(sunCol * lit, vec3(4.2));
  vec3 caustic = sunCapped * (1.45 * dispCaustic + 0.65 * backCrescent * vec3(1.10, 0.96, 0.76)) +
                 sunCapped * backSpark * 1.20 +
                 invSky * skyCaustic * 1.35;

  // Signature dark Fresnel / Total Internal Reflection (TIR) glass meniscus ring
  // around r in [0.68, 0.94] + razor-thin specular Fresnel sky-mirror outer edge
  float tirRing = smoothstep(0.62, 0.82, r) * (1.0 - smoothstep(0.91, 0.99, r));
  float outerRim = smoothstep(0.88, 0.98, r);
  float fresnelRim = 0.021 + 0.979 * pow(1.0 - NoV, 4.0);
  vec3 skyRefl = min(skyReflection(reflect(-V, n), up, sun, 0.02), vec3(2.8)) * skyVis * 0.62;
  vec3 darkMeniscus = vec3(0.005, 0.011, 0.007) + invFoliage * 0.14;

  vec3 glassBody = mix(refrInterior, darkMeniscus, tirRing * 0.88);
  vec3 radiance = mix(glassBody, skyRefl, clamp(fresnelRim * 0.74 + outerRim * 0.36, 0.0, 0.88)) +
                  sunCapped * specPinpoint * 0.95 + caustic;

  // Clear crystal optical alpha: translucent tinted glass center, crisp opaque
  // dark TIR meniscus contour, luminous caustic belly & diamond pinpoint spark!
  float macroWeight = smoothstep(1.1, 3.2, vRadiusPx);
  float specMask = clamp(dot(specPinpoint, vec3(0.33)) * 0.34 * lit, 0.0, 0.96);
  float causticMask = clamp(dot(caustic, vec3(0.33)) * 0.55, 0.0, 0.86);
  float lensCoreAlpha = mix(0.16, 0.44, macroWeight);
  float rimAlpha = tirRing * mix(0.48, 0.82, macroWeight) + fresnelRim * 0.44 + outerRim * 0.28;
  float alpha = clamp((lensCoreAlpha + rimAlpha + specMask + causticMask) *
                          vCoverage * sphereMask * vFade,
                      0.0, 0.96);
  if (alpha < 0.015)
    discard;

  color = vec4(radiance, alpha);
}
)GLSL";

// Articulated Orb-Weaver Spider perched at hero web hubs (writes opaque GBuffer
// so it receives crisp macro DoF, real shadows, velvet rim fuzz, and backlit amber legs!)
inline const std::string gossamerSpiderVertexSource =
    std::string("#version 460 core\n") + gossamerWindGLSL + R"GLSL(
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aUvMat;
layout(location = 3) in vec4 aAnim; // side, flexWeight, legPairId, ao

struct SpiderInstance {
  vec4 hubRadius;   // hubRel.xyz, radiusM
  vec4 rightScale;  // right.xyz, spiderScale
  vec4 upPhase;     // up.xyz, windPhase
  vec4 normTint;    // normal.xyz, speciesTint
};

layout(std430, binding = 0) readonly buffer SpiderInstances {
  SpiderInstance instances[];
};

uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir;
uniform vec2 fadeRange;
uniform float simTime;
uniform float windAmp;

out vec3 vRel;
out vec3 vNormal;
out vec2 vUV;
out float vAO;
out float vTint;
flat out int vMat;

void main() {
  SpiderInstance inst = instances[gl_InstanceID];
  vec3 hubRel = inst.hubRadius.xyz;
  float radiusM = inst.hubRadius.w;
  float dist = length(hubRel);
  float fade = smoothstep(0.05, 0.15, dist) *
               (1.0 - smoothstep(fadeRange.x, fadeRange.y, dist));

  vec3 R = inst.rightScale.xyz;
  vec3 U = inst.upPhase.xyz;
  vec3 N = inst.normTint.xyz;
  float planeFacing = smoothstep(0.06, 0.24, abs(dot(N, normalize(-hubRel))));
  float sc = inst.rightScale.w * fade * planeFacing;
  float windPhase = inst.upPhase.w;
  int matId = int(aUvMat.z + 0.5);

  vec3 lp = aPos;
  // Subtle living abdominal respiration & wind-coupled knee tension micro-tremor
  if (matId == 0) {
    float breath = 1.0 + 0.036 * sin(simTime * 2.4 + windPhase * 2.0);
    lp.x *= breath;
    lp.z *= breath;
  } else if (matId == 2 && aAnim.y > 0.01) {
    float tremor = sin(simTime * 6.5 + windPhase * 3.1 + aAnim.z * 1.4) *
                   (0.00024 + 0.00040 * windAmp) * aAnim.y;
    lp.z += tremor;
  }

  lp *= sc;
  // Exact same hub wind displacement (localPos = 0, flexWeight = 1.0) so spider stays glued to web hub!
  vec3 hubWind = evalWebWindOffset(N, U, vec3(0.0), radiusM, windPhase, 1.0, simTime, windAmp);
  vec3 rel = hubRel + hubWind + R * lp.x + U * lp.y + N * lp.z;
  vec3 nW = normalize(R * aNormal.x + U * aNormal.y + N * aNormal.z);

  vRel = rel;
  vNormal = nW;
  vUV = aUvMat.xy;
  vAO = aAnim.w;
  vTint = inst.normTint.w;
  vMat = matId;

  vec3 camPos = vec3(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir));
  gl_Position = projection * vec4(camPos, 1.0);
}
)GLSL";

inline const std::string gossamerSpiderFragmentSource =
    std::string("#version 460 core\n") + gbuffer::outputs + pbrGLSL +
    skyProbeGLSL + shadowGLSL + farShadowGLSL + terrainLightGLSL + R"GLSL(
uniform vec3 radialUp;

in vec3 vRel;
in vec3 vNormal;
in vec2 vUV;
in float vAO;
in float vTint;
flat in int vMat;

layout(location = 0) out vec4 color;

void main() {
  vec3 up = normalize(radialUp);
  vec3 V = normalize(-vRel);
  vec3 n = normalize(vNormal);
  if (!gl_FrontFacing)
    n = -n;

  float NoV = clamp(dot(n, V), 0.001, 1.0);
  float signedNoL = dot(n, sun);
  float NoL = max(signedNoL, 0.0);
  vec3 H = normalize(V + sun);
  float NoH = max(dot(n, H), 0.0);
  float VoH = max(dot(V, H), 0.0);

  // Garden orb-weaver palette (Araneus diadematus: rich burnt-chestnut / honey-amber /
  // deep espresso-black chitin calibrated for crisp macro contrast in sun or dappled shade!)
  vec3 baseWarm = mix(vec3(0.115, 0.032, 0.005), vec3(0.195, 0.068, 0.010), vTint);
  vec3 baseDark = mix(vec3(0.005, 0.002, 0.001), vec3(0.011, 0.004, 0.001), vTint);
  vec3 creamMark = vec3(0.68, 0.58, 0.36);

  vec3 albedo = baseWarm;
  float rough = 0.52;
  vec3 f0 = vec3(0.036);
  float velvetRim = 0.0;
  float legTrans = 0.0;
  float abdTrans = 0.0;

  if (vMat == 0) {
    // Crisp Araneus diadematus dorsal cross of delicate elliptical ivory flecks
    // over a rich chestnut-mahogany scalloped folium + fine velvety seta grain!
    float du = abs(fract(vUV.x - 0.25 + 0.5) - 0.5) * 2.0; // 0 = dorsal ridge, 1 = ventral center
    float velvetNoise = fract(sin(dot(floor(vUV * vec2(260.0, 220.0)), vec2(127.1, 311.7))) * 43758.5453);
    float setaGrain = 0.88 + 0.14 * velvetNoise;
    // Scalloped dark-chocolate folium flanking the dorsal midline
    float foliumEdge = 0.24 + 0.055 * sin(vUV.y * 28.0) - 0.10 * smoothstep(0.55, 0.92, vUV.y);
    float foliumInner = smoothstep(0.05, 0.14, du) * (1.0 - smoothstep(foliumEdge - 0.04, foliumEdge + 0.05, du));
    float foliumRim = exp(-pow((du - foliumEdge) * 28.0, 2.0)) *
                      smoothstep(0.16, 0.30, vUV.y) * (1.0 - smoothstep(0.80, 0.94, vUV.y));
    // Crisp Araneus cross: 4 delicate elongated dorsal ivory spots + 2 flanking lateral spots
    float spot1 = exp(-pow(du * 22.0, 2.0) - pow((vUV.y - 0.26) * 22.0, 2.0));
    float spot2 = exp(-pow(du * 20.0, 2.0) - pow((vUV.y - 0.42) * 19.0, 2.0));
    float spot3 = exp(-pow(du * 24.0, 2.0) - pow((vUV.y - 0.58) * 22.0, 2.0));
    float spot4 = exp(-pow(du * 28.0, 2.0) - pow((vUV.y - 0.72) * 26.0, 2.0));
    float sideCross = exp(-pow((du - 0.13) * 22.0, 2.0) - pow((vUV.y - 0.35) * 24.0, 2.0));
    float crossFlecks = smoothstep(0.28, 0.72, clamp(spot1 + spot2 + spot3 * 0.9 + spot4 * 0.75 + sideCross * 0.95, 0.0, 1.0));
    // 4 recessed dark dorsal sigilla dimple spots
    float sigilla = (exp(-pow((vUV.y - 0.44) * 22.0, 2.0)) +
                     exp(-pow((vUV.y - 0.60) * 22.0, 2.0))) *
                    exp(-pow((du - 0.14) * 22.0, 2.0));
    // Ventral Araneus dark velvet shield with twin pale ochre comma brackets
    float ventShield = smoothstep(0.64, 0.84, du);
    float ventBracket = exp(-pow((abs(du - 0.74)) * 20.0, 2.0)) *
                        smoothstep(0.24, 0.38, vUV.y) * (1.0 - smoothstep(0.70, 0.84, vUV.y));
    albedo = mix(baseWarm, baseDark, clamp(foliumInner * 0.72 + sigilla * 0.85 + ventShield * 0.86, 0.0, 0.95));
    albedo = mix(albedo, creamMark, clamp(crossFlecks * 0.92 + foliumRim * 0.38 + ventBracket * 0.58, 0.0, 0.92));
    albedo *= setaGrain;
    rough = 0.76;
    velvetRim = 0.28;
    abdTrans = 0.07;
  } else if (vMat == 1) {
    // Glossy dark mahogany prosoma carapace with fine pale median thoracic stripe
    float duC = abs(fract(vUV.x - 0.25 + 0.5) - 0.5) * 2.0;
    float midLine = exp(-pow(duC * 16.0, 2.0)) * smoothstep(0.25, 0.75, vUV.y);
    albedo = mix(baseDark * 1.4, baseWarm * 0.95, 0.35 + 0.45 * midLine);
    rough = 0.28;
    f0 = vec3(0.048);
    velvetRim = 0.16;
  } else if (vMat == 2) {
    // Crisp non-overlapping Araneus tiger-banded translucent legs: 4 distinct
    // dark espresso-black joint bands alternating cleanly with glowing honey-amber!
    float ringWave = cos(vUV.y * 6.2831853 * 4.0 - 1.65);
    float tipDark = smoothstep(0.87, 0.97, vUV.y);
    float darkBand = clamp(smoothstep(0.18, 0.56, ringWave) + tipDark, 0.0, 1.0);
    vec3 amberJoint = mix(vec3(0.24, 0.088, 0.010), vec3(0.35, 0.142, 0.016), vTint);
    albedo = mix(amberJoint, baseDark * 0.34, darkBand);
    rough = mix(0.26, 0.40, darkBand);
    f0 = vec3(0.042);
    velvetRim = 0.15;
    legTrans = mix(0.95, 0.0, darkBand);
  } else {
    // Wet glistening obsidian anterior spider eyes
    albedo = vec3(0.003, 0.003, 0.004);
    rough = 0.030;
    f0 = vec3(0.088);
  }

  vec3 sunCol = sunColorAt(up, 0.0);
  float volumeShare = 0.0;
  float lit = dot(sunCol, vec3(1.0)) > 0.0
                  ? terrainShadow(vRel, n, up, 0.0, volumeShare)
                  : 0.0;
  ForestLight stand = forestSample(vRel, n);
  lit *= mix(1.0, stand.sunT, volumeShare);
  vec3 directLight = sunCol * lit;

  float alpha = max(rough * rough, 0.003);
  vec3 F = fresnelSchlick(f0, VoH);
  vec3 spec = (NoL > 0.0 && lit > 0.0001)
                  ? F * PI * distributionGGX(NoH, alpha) * visibilityGGX(NoV, NoL, alpha)
                  : vec3(0.0);

  float ao = clamp(vAO, 0.35, 1.0);
  float occ = ao * stand.skyT;
  vec3 skyDiff = skyIrradiance(n, up, sun) * occ * 0.55;
  // Attenuate open-sky mirror reflection under woodland understory canopy so
  // espresso leg bands, dark mahogany carapace & obsidian eyes never wash grey!
  vec3 skySpec = min(skyReflection(reflect(-V, n), up, sun, rough), vec3(1.2));
  vec2 dfg = textureLod(iblBRDF, vec2(NoV, rough), 0.0).rg;
  vec3 mirror = f0 * dfg.x + dfg.y;
  float specEnvScale = (vMat == 3) ? 0.06 : 0.14;

  vec3 radiance = albedo * (1.0 - mirror * 0.35) * (skyDiff + stand.bounce * 0.42 * ao) +
                  mirror * skySpec * occ * specEnvScale * (1.0 - rough * 0.55);
  radiance += directLight * (NoL * (albedo * (1.0 - F) + min(spec, vec3(3.2))));

  // Fine arachnid velvet micro-hair sheen (delicate warm peach-gold grazing halo)
  float rim = pow(1.0 - NoV, 2.7);
  vec3 velvetCol = vec3(0.96, 0.72, 0.38);
  radiance += velvetCol * velvetRim * rim *
              (min(directLight, vec3(3.0)) * 0.18 + skyIrradiance(up, up, sun) * 0.10 * occ);

  // Backlit translucent honey-amber legs (strictly suppressed inside dark espresso bands!)
  float back = pow(max(dot(-V, sun), 0.0), 2.4);
  if (legTrans > 0.01) {
    float wrapBack = clamp(0.48 - 0.52 * signedNoL, 0.0, 1.0);
    radiance += vec3(1.28, 0.42, 0.03) * legTrans *
                (min(directLight, vec3(3.0)) * (0.14 * wrapBack + 0.30 * back) +
                 skyIrradiance(up, up, sun) * 0.06 * occ * (0.4 + 0.6 * rim));
  }
  if (abdTrans > 0.01) {
    radiance += vec3(0.92, 0.28, 0.04) * abdTrans * rim *
                (min(directLight, vec3(3.0)) * (0.16 + 0.38 * back) +
                 skyIrradiance(up, up, sun) * 0.05 * occ);
  }

  radiance += headlampSurface(vRel, n, V, albedo, rough, f0);
  // Write matte-clamped roughness to GBuffer so screen-space open-sky SSR does
  // not wash out dark understory chitin or jet-black obsidian eyes.
  storeMaterial(albedo, n, max(rough, 0.78));
  color = vec4(radiance, 1.0);
}
)GLSL";

class MicroGossamerRenderer {
  GossamerBubbleSim sim;
  std::unique_ptr<Program> silkProg;
  std::unique_ptr<Program> dewProg;
  std::unique_ptr<Program> spiderProg;

  GLuint silkVao = 0, silkVbo = 0, silkEbo = 0;
  GLuint dewVao = 0, dewVbo = 0, dewEbo = 0;
  GLuint spiderVao = 0, spiderVbo = 0, spiderEbo = 0;
  GLuint webSsbo = 0, spiderSsbo = 0;
  size_t webCap = 0, spiderCap = 0;

  std::array<WebArchetypeSlice, kArchetypeCount> slices{};
  uint32_t spiderIndexCount = 0;

  std::vector<WebGpuInstance> webUpload;
  std::array<uint32_t, kArchetypeCount> archOffsets{};
  std::array<uint32_t, kArchetypeCount> archCounts{};
  std::vector<SpiderGpuInstance> spiderUpload;

  float cachedWindAmp = 0.35f;
  float minWebDistM = 1e9f;
  bool active = false;
  bool initialized = false;

  static V3 toV3(Vec3f v) { return {v.x, v.y, v.z}; }
  static Vec3f fromV3(V3 v) { return {v.x, v.y, v.z}; }

  void ensureInit() {
    if (initialized)
      return;

    const WebCatalogData webCat = buildWebCatalogCpu();
    const SpiderMeshData spiderMesh = buildSpiderMeshCpu();
    slices = webCat.slices;
    spiderIndexCount = uint32_t(spiderMesh.indices.size());

    glCreateVertexArrays(1, &silkVao);
    glCreateVertexArrays(1, &dewVao);
    glCreateVertexArrays(1, &spiderVao);
    glCreateBuffers(1, &silkVbo);
    glCreateBuffers(1, &silkEbo);
    glCreateBuffers(1, &dewVbo);
    glCreateBuffers(1, &dewEbo);
    glCreateBuffers(1, &spiderVbo);
    glCreateBuffers(1, &spiderEbo);
    glCreateBuffers(1, &webSsbo);
    glCreateBuffers(1, &spiderSsbo);

    // Silk filaments VAO
    glNamedBufferData(silkVbo, GLsizeiptr(webCat.silkVerts.size() * sizeof(SilkVertex)),
                      webCat.silkVerts.data(), GL_STATIC_DRAW);
    glNamedBufferData(silkEbo, GLsizeiptr(webCat.silkIndices.size() * sizeof(uint32_t)),
                      webCat.silkIndices.data(), GL_STATIC_DRAW);
    glVertexArrayVertexBuffer(silkVao, 0, silkVbo, 0, sizeof(SilkVertex));
    glVertexArrayElementBuffer(silkVao, silkEbo);
    glEnableVertexArrayAttrib(silkVao, 0);
    glVertexArrayAttribFormat(silkVao, 0, 3, GL_FLOAT, GL_FALSE, 0);
    glVertexArrayAttribBinding(silkVao, 0, 0);
    glEnableVertexArrayAttrib(silkVao, 1);
    glVertexArrayAttribFormat(silkVao, 1, 3, GL_FLOAT, GL_FALSE, 12);
    glVertexArrayAttribBinding(silkVao, 1, 0);
    glEnableVertexArrayAttrib(silkVao, 2);
    glVertexArrayAttribFormat(silkVao, 2, 4, GL_FLOAT, GL_FALSE, 24);
    glVertexArrayAttribBinding(silkVao, 2, 0);
    glEnableVertexArrayAttrib(silkVao, 3);
    glVertexArrayAttribFormat(silkVao, 3, 2, GL_FLOAT, GL_FALSE, 40);
    glVertexArrayAttribBinding(silkVao, 3, 0);

    // Dew beads VAO
    glNamedBufferData(dewVbo, GLsizeiptr(webCat.dewVerts.size() * sizeof(DewVertex)),
                      webCat.dewVerts.data(), GL_STATIC_DRAW);
    glNamedBufferData(dewEbo, GLsizeiptr(webCat.dewIndices.size() * sizeof(uint32_t)),
                      webCat.dewIndices.data(), GL_STATIC_DRAW);
    glVertexArrayVertexBuffer(dewVao, 0, dewVbo, 0, sizeof(DewVertex));
    glVertexArrayElementBuffer(dewVao, dewEbo);
    glEnableVertexArrayAttrib(dewVao, 0);
    glVertexArrayAttribFormat(dewVao, 0, 4, GL_FLOAT, GL_FALSE, 0);
    glVertexArrayAttribBinding(dewVao, 0, 0);
    glEnableVertexArrayAttrib(dewVao, 1);
    glVertexArrayAttribFormat(dewVao, 1, 4, GL_FLOAT, GL_FALSE, 16);
    glVertexArrayAttribBinding(dewVao, 1, 0);

    // Orb-weaver spider VAO
    glNamedBufferData(spiderVbo, GLsizeiptr(spiderMesh.verts.size() * sizeof(SpiderVertex)),
                      spiderMesh.verts.data(), GL_STATIC_DRAW);
    glNamedBufferData(spiderEbo, GLsizeiptr(spiderMesh.indices.size() * sizeof(uint32_t)),
                      spiderMesh.indices.data(), GL_STATIC_DRAW);
    glVertexArrayVertexBuffer(spiderVao, 0, spiderVbo, 0, sizeof(SpiderVertex));
    glVertexArrayElementBuffer(spiderVao, spiderEbo);
    glEnableVertexArrayAttrib(spiderVao, 0);
    glVertexArrayAttribFormat(spiderVao, 0, 3, GL_FLOAT, GL_FALSE, 0);
    glVertexArrayAttribBinding(spiderVao, 0, 0);
    glEnableVertexArrayAttrib(spiderVao, 1);
    glVertexArrayAttribFormat(spiderVao, 1, 3, GL_FLOAT, GL_FALSE, 12);
    glVertexArrayAttribBinding(spiderVao, 1, 0);
    glEnableVertexArrayAttrib(spiderVao, 2);
    glVertexArrayAttribFormat(spiderVao, 2, 3, GL_FLOAT, GL_FALSE, 24);
    glVertexArrayAttribBinding(spiderVao, 2, 0);
    glEnableVertexArrayAttrib(spiderVao, 3);
    glVertexArrayAttribFormat(spiderVao, 3, 4, GL_FLOAT, GL_FALSE, 36);
    glVertexArrayAttribBinding(spiderVao, 3, 0);

    webCap = 64;
    spiderCap = 64;
    glNamedBufferData(webSsbo, GLsizeiptr(webCap * sizeof(WebGpuInstance)),
                      nullptr, GL_DYNAMIC_DRAW);
    glNamedBufferData(spiderSsbo, GLsizeiptr(spiderCap * sizeof(SpiderGpuInstance)),
                      nullptr, GL_DYNAMIC_DRAW);

    silkProg = std::make_unique<Program>(gossamerSilkVertexSource.c_str(),
                                         gossamerSilkFragmentSource.c_str());
    dewProg = std::make_unique<Program>(gossamerDewVertexSource.c_str(),
                                        gossamerDewFragmentSource.c_str());
    spiderProg = std::make_unique<Program>(gossamerSpiderVertexSource.c_str(),
                                           gossamerSpiderFragmentSource.c_str());
    initialized = true;
  }

public:
  bool enabled = envGossamerEnabled();

  MicroGossamerRenderer() { sim.planetRadiusM = double(radius); }
  MicroGossamerRenderer(const MicroGossamerRenderer &) = delete;
  ~MicroGossamerRenderer() {
    if (initialized) {
      GLuint bufs[]{silkVbo, silkEbo, dewVbo, dewEbo, spiderVbo, spiderEbo, webSsbo, spiderSsbo};
      glDeleteBuffers(8, bufs);
      GLuint vaos[]{silkVao, dewVao, spiderVao};
      glDeleteVertexArrays(3, vaos);
    }
  }

  bool drawingSpiders() const { return active && !spiderUpload.empty(); }
  bool drawingWebs() const { return active && !webUpload.empty(); }

  static GossamerBubbleSim::ProbeFn makeEcologyProbe(
      const Geography &land,
      const std::function<float(Axis)> &groundFn,
      const std::function<float(Axis)> &waterFn,
      float snowpackM, V3 sunDir, float windStrength, bool extremeStorm) {
    return [&land, groundFn, waterFn, snowpackM, sunDir, windStrength,
            extremeStorm](int face, double uM, double vM) -> WebEcologyProbe {
      WebEcologyProbe e{};
      double ux = 0.0, uy = 1.0, uz = 0.0;
      unprojectFromCubeMetres(face, uM, vM, double(radius), ux, uy, uz);
      const Axis pDir{ux, uy, uz};
      const V3 pDirF = pDir.render();
      e.groundH = groundFn(pDir);
      e.waterH = waterFn(pDir);

      constexpr double epsM = 0.10;
      double ux2 = 0.0, uy2 = 0.0, uz2 = 0.0, vx2 = 0.0, vy2 = 0.0, vz2 = 0.0;
      unprojectFromCubeMetres(face, uM + epsM, vM, double(radius), ux2, uy2, uz2);
      unprojectFromCubeMetres(face, uM, vM + epsM, double(radius), vx2, vy2, vz2);
      const Axis dU{ux2, uy2, uz2}, dV{vx2, vy2, vz2};
      const Axis pC = pDir * (double(radius) + double(e.groundH));
      const Axis pU = dU * (double(radius) + double(groundFn(dU)));
      const Axis pV = dV * (double(radius) + double(groundFn(dV)));
      V3 n = cross((pU - pC).render(), (pV - pC).render());
      float l2 = dot(n, n);
      n = l2 > 1e-12f ? n * (1.f / std::sqrt(l2)) : pDirF;
      if (dot(n, pDirF) < 0.f)
        n = n * -1.f;
      e.surfNormal = fromV3(n);
      e.slope = std::clamp(1.f - dot(n, pDirF), 0.f, 1.f);

      const float waterClear = e.groundH - e.waterH;
      const auto gs = land.groundSample(pDir, 0.25f);
      e.sunExposure = std::clamp(dot(n, sunDir), 0.f, 1.f);
      e.windStrength = windStrength;
      e.extremeStorm = extremeStorm;
      e.biome = micro_detail::classifyBiome(
          std::abs(pDirF.z), dot(pDirF, jungleRegion()),
          dot(pDirF, mountainRegion()), std::max(e.groundH, e.waterH), waterClear,
          gs.zone.x, gs.zone.y, gs.zone.z, gs.cover.z, gs.cover.x,
          e.slope, snowpackM);
      // Effective micro-understory humidity: gully/coastal wetness + temperate
      // woodland/jungle canopy humidity + riparian bank proximity (suppressed in dry desert!)
      const float nonArid = 1.f - std::clamp(gs.zone.y, 0.f, 1.f);
      const float canopyHum =
          nonArid * 0.68f * std::clamp(std::max(e.biome.woodland, e.biome.jungle), 0.f, 1.f);
      const float bankHum =
          nonArid * 0.74f * e.biome.riparianCoast *
          (1.f - smoothstep01(1.6f, 4.4f, std::max(0.f, waterClear)));
      e.moisture = std::clamp(
          std::max({gs.trait.z, gs.zone.x * 0.85f, canopyHum, bankHum}), 0.f, 1.f);
      return e;
    };
  }

  void prepare(const RenderFrame &frame, double eyeClearanceM,
               const Geography &land,
               const std::function<float(Axis)> &groundFn,
               const std::function<float(Axis)> &waterFn,
               const SeasonState &season, float windStrength,
               bool extremeStorm) {
    active = false;
    minWebDistM = 1e9f;
    webUpload.clear();
    spiderUpload.clear();
    archCounts.fill(0);

    if (!enabled || eyeClearanceM < -0.5)
      return;

    const Axis eyeDir = normalized(frame.eyeD);
    const double eyeAlt = std::sqrt(inner(frame.eyeD, frame.eyeD)) - double(radius);
    const float eyeWaterH = waterFn(eyeDir);
    const double waterClearanceM = eyeAlt - double(eyeWaterH);
    const double effectiveClearance = std::min(eyeClearanceM, waterClearanceM);

    // Strictly zero CPU/GPU work beyond 5.0 m ground/water clearance or underwater!
    if (effectiveClearance > kMaxEyeClearanceM || waterClearanceM < -0.05) {
      if (sim.activeCount() > 0)
        sim.clear();
      return;
    }

    ensureInit();
    cachedWindAmp = std::clamp(windStrength, 0.15f, 1.85f);
    const auto probeEcology = makeEcologyProbe(
        land, groundFn, waterFn, season.climate.snowpackM, frame.sun,
        windStrength, extremeStorm);

    const CubeCellCoord eyeCube =
        projectToCubeMetres(eyeDir.x, eyeDir.y, eyeDir.z, double(radius));
    sim.update(eyeCube, eyeClearanceM, waterClearanceM, probeEcology);

    if (sim.webs.empty())
      return;

    const float maxDist2 = (kFadeEndM + 0.20f) * (kFadeEndM + 0.20f);
    std::array<std::vector<WebGpuInstance>, kArchetypeCount> byArch{};

    for (const auto &w : sim.webs) {
      const Axis wPos{w.hubWorldPos.x, w.hubWorldPos.y, w.hubWorldPos.z};
      const V3 rel = (wPos - frame.eyeD).render();
      const float d2 = dot(rel, rel);
      if (d2 > maxDist2 || d2 < 0.0025f)
        continue;
      if (dot(rel, frame.forward) < -w.radiusM * 1.5f)
        continue;
      minWebDistM = std::min(minWebDistM, std::sqrt(d2));

      const size_t ai = size_t(w.archetype) % size_t(kArchetypeCount);
      byArch[ai].push_back({rel, w.radiusM, toV3(w.right), w.dewDensity,
                            toV3(w.up), w.windPhase, toV3(w.normal), w.spiderTint});
      if (w.hasSpider) {
        spiderUpload.push_back({rel, w.radiusM, toV3(w.right), w.spiderScale,
                                toV3(w.up), w.windPhase, toV3(w.normal), w.spiderTint});
      }
    }

    for (int a = 0; a < kArchetypeCount; ++a) {
      archOffsets[size_t(a)] = uint32_t(webUpload.size());
      archCounts[size_t(a)] = uint32_t(byArch[size_t(a)].size());
      webUpload.insert(webUpload.end(), byArch[size_t(a)].begin(), byArch[size_t(a)].end());
    }

    if (webUpload.empty())
      return;

    if (webUpload.size() > webCap) {
      webCap = std::max<size_t>(webUpload.size() + 32, webCap * 2);
      glNamedBufferData(webSsbo, GLsizeiptr(webCap * sizeof(WebGpuInstance)),
                        nullptr, GL_DYNAMIC_DRAW);
    }
    glNamedBufferSubData(webSsbo, 0,
                         GLsizeiptr(webUpload.size() * sizeof(WebGpuInstance)),
                         webUpload.data());

    if (!spiderUpload.empty()) {
      if (spiderUpload.size() > spiderCap) {
        spiderCap = std::max<size_t>(spiderUpload.size() + 32, spiderCap * 2);
        glNamedBufferData(spiderSsbo, GLsizeiptr(spiderCap * sizeof(SpiderGpuInstance)),
                          nullptr, GL_DYNAMIC_DRAW);
      }
      glNamedBufferSubData(spiderSsbo, 0,
                           GLsizeiptr(spiderUpload.size() * sizeof(SpiderGpuInstance)),
                           spiderUpload.data());
    }

    active = true;
  }

  // Pass 1 (Opaque GBuffer): Articulated Orb-Weaver spiders perched at web hubs
  void drawSpiders(const RenderFrame &frame, const SurfaceLighting &light) const {
    if (!active || spiderUpload.empty() || spiderIndexCount == 0)
      return;

    const Matrix proj = sceneProjection(frame);
    gbuffer::drawTargets(true);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(sceneDepthFunc(frame));
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);

    spiderProg->use();
    light.apply(*spiderProg, 0);
    spiderProg->set("projection", proj);
    spiderProg->set("forwardDir", frame.forward);
    spiderProg->set("rightDir", frame.right);
    spiderProg->set("upDir", frame.up);
    spiderProg->set("radialUp", normalized(frame.eyeD).render());
    spiderProg->set("fadeRange", kFadeStartM, kFadeEndM);
    spiderProg->set("simTime", float(frame.time));
    spiderProg->set("windAmp", cachedWindAmp);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, spiderSsbo);
    glBindVertexArray(spiderVao);
    glDrawElementsInstanced(GL_TRIANGLES, GLsizei(spiderIndexCount),
                            GL_UNSIGNED_INT, nullptr,
                            GLsizei(spiderUpload.size()));
    glBindVertexArray(0);
    gbuffer::drawTargets(false);
  }

  // Pass 2 (Post-Water HDR sceneFbo): Anti-aliased backlit silk filaments + crystal dew beads
  void drawWebs(const RenderFrame &frame, const SurfaceLighting &light,
                int viewportW, int viewportH) const {
    (void)viewportW;
    if (!active || webUpload.empty())
      return;

    const Matrix proj = sceneProjection(frame);
    const float pixelScalePerM =
        (2.0f * std::tan(frame.fov * 0.5f)) / float(std::max(viewportH, 1));
    const V3 rUp = normalized(frame.eyeD).render();
    const bool macroDepth = (minWebDistM < kMacroDepthCutoffM);

    gbuffer::drawTargets(false);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(macroDepth ? (frame.reversedZ ? GL_GEQUAL : GL_LEQUAL)
                           : sceneDepthFunc(frame));
    glDepthMask(macroDepth ? GL_TRUE : GL_FALSE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glDisable(GL_CULL_FACE);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, webSsbo);

    // 2a. Gossamer silk filaments (in < 0.88 m macro mode write depth cleanly on
    // visible filament cores so hair-fine silk stays razor-sharp over macro DoF bokeh!)
    silkProg->use();
    light.apply(*silkProg, 0);
    silkProg->set("projection", proj);
    silkProg->set("forwardDir", frame.forward);
    silkProg->set("rightDir", frame.right);
    silkProg->set("upDir", frame.up);
    silkProg->set("radialUp", rUp);
    silkProg->set("fadeRange", kFadeStartM, kFadeEndM);
    silkProg->set("simTime", float(frame.time));
    silkProg->set("windAmp", cachedWindAmp);
    silkProg->set("pixelScalePerM", pixelScalePerM);
    silkProg->set("macroDepthMode", macroDepth ? 1 : 0);

    glBindVertexArray(silkVao);
    for (int a = 0; a < kArchetypeCount; ++a) {
      const uint32_t cnt = archCounts[size_t(a)];
      const auto &sl = slices[size_t(a)];
      if (cnt == 0 || sl.silkIndexCount == 0)
        continue;
      silkProg->set("baseInstanceOffset", int(archOffsets[size_t(a)]));
      glDrawElementsInstanced(
          GL_TRIANGLES, GLsizei(sl.silkIndexCount), GL_UNSIGNED_INT,
          reinterpret_cast<void *>(size_t(sl.silkFirstIndex) * sizeof(uint32_t)),
          GLsizei(cnt));
    }

    // 2b. Crystal morning-dew beads (write optical sphere depth in < 0.88 m macro
    // mode so beads stay tack-sharp against shallow macro DoF bokeh!)
    dewProg->use();
    light.apply(*dewProg, 0);
    dewProg->set("projection", proj);
    dewProg->set("forwardDir", frame.forward);
    dewProg->set("rightDir", frame.right);
    dewProg->set("upDir", frame.up);
    dewProg->set("radialUp", rUp);
    dewProg->set("fadeRange", kFadeStartM, kFadeEndM);
    dewProg->set("simTime", float(frame.time));
    dewProg->set("windAmp", cachedWindAmp);
    dewProg->set("pixelScalePerM", pixelScalePerM);
    dewProg->set("macroDepthMode", macroDepth ? 1 : 0);

    glBindVertexArray(dewVao);
    for (int a = 0; a < kArchetypeCount; ++a) {
      const uint32_t cnt = archCounts[size_t(a)];
      const auto &sl = slices[size_t(a)];
      if (cnt == 0 || sl.dewIndexCount == 0)
        continue;
      dewProg->set("baseInstanceOffset", int(archOffsets[size_t(a)]));
      glDrawElementsInstanced(
          GL_TRIANGLES, GLsizei(sl.dewIndexCount), GL_UNSIGNED_INT,
          reinterpret_cast<void *>(size_t(sl.dewFirstIndex) * sizeof(uint32_t)),
          GLsizei(cnt));
    }

    glBindVertexArray(0);
    glDisable(GL_BLEND);
    glDepthMask(GL_TRUE);
  }
};

#endif // PLANET_MICRO_GOSSAMER_CPU_ONLY
} // namespace planet::micro_gossamer
