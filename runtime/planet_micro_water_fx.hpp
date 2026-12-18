#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#ifdef PLANET_MICRO_WATER_FX_CPU_ONLY
#ifndef PLANET_MICRO_DETAIL_CPU_ONLY
#define PLANET_MICRO_DETAIL_CPU_ONLY
#endif
#endif

#include "planet_foliage_tips.hpp"
#include "planet_micro_detail.hpp"

// Stage 5: Camera-Local Micro Water & Dew Life (0.05 m - 6.0 m).
// Zero-conflict dedicated procedural pass:
//  1) Concentric capillary rain-rings & drip ripples on calm shallow water,
//     creek shallows, intertidal pools, and wet rain-slicked low-slope films.
//  2) Hanging gravity-stretched teardrop dew-drops (1.5-4.0 mm) with analytical
//     ray-teardrop water refraction, dark TIR glass rim, pinpoint GGX sun
//     sparkle (rough ~ 0.02), backlit caustic highlight, and occasional falling
//     drip beads that trigger a landing micro-ring.
//  3) Subtle sun-warmed damp micro-mist wisps (0.15-0.90 m tall) rising from
//     sunlit damp riparian banks, mossy woodland floors/logs, and jungle floors.
//
// Stage 5B: every dew bead hangs from a real leaf, blade, frond or twig end
// (`DewAnchorInstance`, read from the foliage meshes by planet_foliage_tips),
// and follows it in the wind. A cell with no foliage end in reach has no dew.
// Rain and drip rings fall at an irregular cadence with uneven drop sizes and
// shade as a perturbed reflection of the water rather than as painted rings.
//
// Strictly zero CPU/GPU draw calls when camera ground/water clearance > 6.0 m
// or in dry desert / salt pan / snow / steep cliff / deep open surf, +0 extra
// fragment samplers on existing terrain/foliage shaders, and A/B toggleable via
// OUTCROP_NO_MICRO_WATER_FX=1.
namespace planet::micro_water_fx {

using micro_detail::BiomeFactors;
using micro_detail::CubeCellCoord;
using micro_detail::hashFloat01;
using micro_detail::hashWorldCell;
using micro_detail::projectToCubeMetres;
using micro_detail::smoothstep01;
using micro_detail::unprojectFromCubeMetres;

inline constexpr float kMinDistM = 0.05f;
inline constexpr float kRippleFadeStartM = 4.4f;
inline constexpr float kRippleFadeEndM = 6.0f;
inline constexpr float kDewNearStartM = 0.24f;
inline constexpr float kDewNearFullM = 0.48f;
inline constexpr float kDewFadeStartM = 3.2f;
inline constexpr float kDewFadeEndM = 4.5f;
inline constexpr float kMistNearStartM = 0.35f;
inline constexpr float kMistNearFullM = 0.95f;
inline constexpr float kMistFadeStartM = 4.2f;
inline constexpr float kMistFadeEndM = 6.0f;
inline constexpr double kMaxEyeClearanceM = 6.0;
inline constexpr double kCellSizeM = 1.0;
inline constexpr double kBucketHysteresisM = 0.72;
inline constexpr float kPi = 3.14159265358979323846f;
inline constexpr float kTwoPi = 6.28318530717958647692f;
inline constexpr float kGravityMps2 = 9.81f;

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
inline Vec3f norm3(Vec3f a, Vec3f fallback = {0.f, 1.f, 0.f}) {
  const float l2 = dot3(a, a);
  if (!(l2 > 1e-12f) || !std::isfinite(l2))
    return fallback;
  return a * (1.f / std::sqrt(l2));
}

inline bool isEnvDisabled() {
  const char *v = std::getenv("OUTCROP_NO_MICRO_WATER_FX");
  if (!v || v[0] == '\0')
    return false;
  return !(v[0] == '0' && v[1] == '\0');
}

inline float waterFxDistanceFade(float distM, float nearStartM, float nearFullM,
                                 float fadeStartM, float fadeEndM) {
  if (!(distM >= 0.f) || !std::isfinite(distM))
    return 0.f;
  if (distM <= nearStartM || distM >= fadeEndM)
    return 0.f;
  const float nearIn = smoothstep01(nearStartM, nearFullM, distM);
  if (distM <= fadeStartM)
    return nearIn;
  return nearIn * (1.f - smoothstep01(fadeStartM, fadeEndM, distM));
}

struct WaterFxProbe {
  float groundH = 0.f;
  float waterH = -10.f;
  float waterCalm = 1.f;      // 0 = storm/surf, 1 = glassy calm
  float slope = 0.f;          // 1 - dot(surfNormal, radialUp) in [0, 1]
  float moisture = 0.5f;      // [0, 1] soil/habitat moisture
  float rainIntensity = 0.f;  // [0, 1] live drizzle/rain/monsoon intensity
  float waterfallSpray = 0.f; // [0, 1] nearby creek/waterfall spray mist
  float sunExposure = 0.7f;   // dot(surfNormal, sun) clamped [0, 1]
  float sunElevation = 0.45f; // dot(radialUp, sun)
  float windStrength = 0.4f;
  bool extremeStorm = false;
  BiomeFactors biome{};
  Vec3f surfNormal{0.f, 1.f, 0.f};
};

// Pure-CPU biome & wetness gating predicates (verified directly by unit tests).

// 1a) Calm shallow water, creek shallows & intertidal pools.
inline bool canSpawnWaterRipple(const WaterFxProbe &e) {
  const float waterDepth = e.waterH - e.groundH;
  if (waterDepth < 0.010f || waterDepth > 3.2f)
    return false;
  if (e.waterCalm < 0.22f)
    return false;
  if (e.biome.snow > 0.25f || e.biome.saltPan > 0.20f)
    return false;
  if (e.biome.desert > 0.35f && e.rainIntensity < 0.20f)
    return false;
  const float wetSignal = std::max(e.rainIntensity, e.waterfallSpray);
  if (wetSignal > 0.06f)
    return true;
  return (e.biome.riparianCoast > 0.04f || e.biome.woodland > 0.08f ||
          e.biome.jungle > 0.08f);
}

// 1b) Wet rain-slicked low-slope ground puddles & damp shoreline films.
inline bool canSpawnPuddleRipple(const WaterFxProbe &e) {
  const float waterClear = e.groundH - e.waterH;
  if (waterClear < 0.0f)
    return false;
  const float wetDrive = std::max(e.rainIntensity, e.waterfallSpray);
  const float maxSlope = wetDrive >= 0.30f ? 0.30f : 0.24f;
  if (e.slope > maxSlope)
    return false;
  if (e.biome.snow > 0.25f || e.biome.saltPan > 0.15f)
    return false;
  if (e.biome.desert > 0.35f && e.rainIntensity < 0.28f)
    return false;
  if (wetDrive >= 0.12f)
    return true;
  // Calm damp shoreline film right alongside water in humid biomes
  if (waterClear <= 0.32f && e.waterCalm >= 0.25f && e.moisture >= 0.30f &&
      (e.biome.riparianCoast > 0.06f || e.biome.woodland > 0.10f ||
       e.biome.jungle > 0.10f)) {
    return true;
  }
  return false;
}

// 2) Hanging gravity-stretched dew-drops & occasional falling drip beads.
inline bool canSpawnDewDrop(const WaterFxProbe &e) {
  const float waterClear = e.groundH - e.waterH;
  if (waterClear < 0.015f)
    return false;
  if (e.slope > 0.56f)
    return false;
  if (e.biome.desert > 0.25f || e.biome.saltPan > 0.10f || e.biome.snow > 0.25f)
    return false;
  const float veg = e.biome.woodland + e.biome.jungle + e.biome.riparianCoast;
  if (veg < 0.15f)
    return false;
  const float damp = std::max({e.moisture, e.rainIntensity, e.waterfallSpray,
                               e.biome.jungle * 0.65f, e.biome.woodland * 0.45f,
                               e.biome.riparianCoast * 0.45f});
  return damp >= 0.28f;
}

// 3) Subtle sun-warmed damp micro-mist wisps.
inline bool canSpawnDampMist(const WaterFxProbe &e) {
  const float waterClear = e.groundH - e.waterH;
  if (waterClear < -0.10f)
    return false;
  if (e.slope > 0.44f)
    return false;
  if (e.biome.desert > 0.25f || e.biome.saltPan > 0.10f || e.biome.snow > 0.20f)
    return false;
  if (e.sunElevation < 0.05f || e.sunExposure < 0.10f || e.extremeStorm ||
      e.windStrength > 2.4f) {
    return false;
  }
  if (e.biome.riparianCoast > 0.10f && waterClear <= 1.6f && e.moisture >= 0.25f)
    return true;
  const float humidFloor = std::max(e.biome.woodland, e.biome.jungle);
  const float damp = std::max({e.moisture, e.rainIntensity, e.waterfallSpray,
                               e.biome.jungle * 0.65f, e.biome.woodland * 0.45f});
  return humidFloor > 0.22f && damp >= 0.34f;
}

// Cached deterministic cell-seeded source entries (world-anchored on cube face).
struct RippleSource {
  uint32_t idHash = 0;
  int face = 0;
  double baseUM = 0.0;
  double baseVM = 0.0;
  float altM = 0.f;
  float periodSec = 1.2f;
  float phaseOffset = 0.f;
  float maxRadiusM = 0.18f;
  float strength = 0.7f;
  float hasCrown = 0.5f;
  float isPuddleFilm = 0.f;
  float ringFreq = 26.f;
  float waterCalm = 0.85f;
  float jitterSpanM = 0.35f;
  float skipChance = 0.3f; // share of cadence slots with no drop at all
  Vec3f surfUp{0.f, 1.f, 0.f};
};

// One drawn undergrowth instance near the eye that has free leaf ends.
// `tips` holds those ends in mesh space and must outlive the rebuild that
// reads it (the foliage renderers keep theirs for the life of the program).
struct DewAnchorInstance {
  Vec3d foot{};                         // planet-centred metres
  Vec3f right{1.f, 0.f, 0.f}, up{0.f, 1.f, 0.f}, back{0.f, 0.f, 1.f};
  float scale = 1.f;
  float phase = 0.f;                    // the phase its vertex shader reads
  foliage_tips::Sway sway = foliage_tips::Sway::Woodland;
  uint32_t kindTag = 0;                 // renderer and mesh kind, for stable ids
  float beadScale = 1.f;                // millimetre props carry smaller beads
  int maxBeadsPerRow = 4;
  const std::vector<foliage_tips::Tip> *tips = nullptr;
};

inline uint32_t mixHash(uint32_t h, uint32_t v) {
  h ^= v + 0x9e3779b9u + (h << 6) + (h >> 2);
  h ^= h >> 16;
  h *= 0x7feb352du;
  h ^= h >> 15;
  return h;
}

// Stable id of an instance: its kind and its foot to the millimetre.
inline uint32_t anchorInstanceHash(const DewAnchorInstance &a) {
  uint32_t h = mixHash(0x2c7e5a91u, a.kindTag);
  for (double c : {a.foot.x, a.foot.y, a.foot.z}) {
    const int64_t q = int64_t(std::llround(c * 1000.0));
    h = mixHash(h, uint32_t(uint64_t(q) & 0xffffffffu));
    h = mixHash(h, uint32_t(uint64_t(q) >> 32));
  }
  return h;
}

// A bead on a leaf end. Its position comes from the bent leaf every frame.
struct DewSource {
  uint32_t idHash = 0;
  // The leaf end it hangs from.
  Vec3d foot{};
  Vec3f right{1.f, 0.f, 0.f}, up{0.f, 1.f, 0.f}, back{0.f, 0.f, 1.f};
  float scale = 1.f;
  float phase = 0.f;
  foliage_tips::Sway sway = foliage_tips::Sway::Woodland;
  foliage_tips::Tip tip{};
  float alongM = 0.f;      // hanging point, metres back from the end toward the stem
  // Where a falling bead lands.
  int face = 0;
  double landUM = 0.0;
  double landVM = 0.0;
  float baseSurfH = 0.f;   // ground or water under the leaf end
  float radiusM = 0.0014f;
  float baseAspect = 1.46f;
  float lushness = 0.6f;
  float seed = 0.f;
  bool canDrip = false;
  bool landOnWater = false;
  float dripPeriodSec = 6.0f;
  float dripPhaseOffset = 0.f;
  Vec3f radialUp{0.f, 1.f, 0.f};
  Vec3f landNormal{0.f, 1.f, 0.f};
};

struct MistSource {
  uint32_t idHash = 0;
  int face = 0;
  double uM = 0.0;
  double vM = 0.0;
  float altM = 0.f;
  float heightM = 0.48f;
  float widthM = 0.36f;
  float opacity = 0.10f;
  float riseSpeed = 0.16f;
  float phaseOffset = 0.f;
  float windLean = 0.08f;
  float seed = 0.f;
  Vec3f radialUp{0.f, 1.f, 0.f};
};

// Evaluated per-frame active instances (pure CPU, ready for tests & GPU upload).
struct ActiveRipple {
  uint32_t idHash = 0;
  Vec3d worldPos{};
  Vec3f surfUp{0.f, 1.f, 0.f};
  float maxRadiusM = 0.18f;
  float ageNorm = 0.f;
  float strength = 0.7f;
  float hasCrown = 0.5f;
  float isPuddleFilm = 0.f;
  float ringFreq = 26.f;
  float waterCalm = 0.85f;
  float phaseSeed = 0.f;
  bool fromDrip = false;
};

struct ActiveDewDrop {
  uint32_t idHash = 0;
  Vec3d worldPos{};          // bead centre
  Vec3d attachPos{};         // the point on the leaf it hangs from
  Vec3f radialUp{0.f, 1.f, 0.f};
  float radiusM = 0.0014f;
  float aspect = 1.46f;
  float lushness = 0.6f;
  float canopyGate = 0.f;
  float anchorFade = 1.f;    // the leaf's own distance fade (micro props shrink away)
  float seed = 0.f;
  bool falling = false;
};

// Teardrop geometry of the dew shader: the quad centre sits this many
// radius * aspect below the neck where the bead meets the leaf.
inline constexpr float kDewNeckOffset = 0.94f;
// Dew rows per rebuild and per instance; bead heights above the ground.
inline constexpr int kMaxDewRows = 260;
inline constexpr int kMaxMicroDewRows = 110; // of those, on millimetre props
inline constexpr int kMaxRowsPerInstance = 14;
inline constexpr float kMaxDewAnchorAglM = 2.4f;
inline constexpr float kDewGroundGapM = 0.006f;

struct ActiveMistWisp {
  uint32_t idHash = 0;
  Vec3d worldPos{};
  Vec3f radialUp{0.f, 1.f, 0.f};
  float heightM = 0.48f;
  float widthM = 0.36f;
  float opacity = 0.10f;
  float risePhase = 0.f;
  float windLean = 0.08f;
  float seed = 0.f;
};

// Pure-CPU camera-local deterministic simulation bubble for Stage 5 water FX.
class WaterFxBubbleSim {
public:
  using ProbeFn = std::function<WaterFxProbe(int face, double uM, double vM)>;

  double planetRadiusM = 600000.0;
  std::vector<RippleSource> rippleSources;
  std::vector<DewSource> dewSources;
  std::vector<MistSource> mistSources;

  std::vector<ActiveRipple> activeRipples;
  std::vector<ActiveDewDrop> activeDews;
  std::vector<ActiveMistWisp> activeMists;

  // Leaf ends near the eye, set by the caller before evaluate. Dew hangs only
  // from these: with none, there is no dew.
  std::vector<DewAnchorInstance> dewAnchors;
  Vec3d eyeWorld{};          // planet-centred eye, for the micro prop fade
  float windStrength = 0.f;  // the strength the foliage shaders bend with

  uint32_t rebuildCount = 0;
  uint32_t dewRowCount = 0;  // leaf ends that carry dew after the last rebuild
  std::array<uint32_t, 4> dewRowsBySway{}; // the same, per foliage_tips::Sway

  void clear() {
    rippleSources.clear();
    dewSources.clear();
    mistSources.clear();
    activeRipples.clear();
    activeDews.clear();
    activeMists.clear();
    cachedFace = -1;
    cachedCenterU = 0.0;
    cachedCenterV = 0.0;
    cachedRainBucket = -1;
    cachedAnchorSig = 0;
    dewRowCount = 0;
  }

  // Changes whenever an instance joins or leaves the anchor set.
  static uint64_t anchorSignature(const std::vector<DewAnchorInstance> &anchors) {
    uint64_t sum = 0x9e3779b97f4a7c15ull ^ uint64_t(anchors.size());
    for (const auto &a : anchors)
      sum += uint64_t(anchorInstanceHash(a)) * 0x100000001b3ull + (a.tips ? a.tips->size() : 0u);
    return sum;
  }

  // World position of a leaf end bent by the wind at simTimeSec.
  Vec3d bentPoint(const DewSource &ds, foliage_tips::P3 local, float flex, double simTimeSec,
                  float *outFade = nullptr) const {
    const bool micro = ds.sway == foliage_tips::Sway::MicroDetail;
    float fade = 1.f;
    if (micro) {
      const double dx = ds.foot.x - eyeWorld.x, dy = ds.foot.y - eyeWorld.y,
                   dz = ds.foot.z - eyeWorld.z;
      fade = foliage_tips::microDetailFade(float(std::sqrt(dx * dx + dy * dy + dz * dz)),
                                           micro_detail::kFadeStartM, micro_detail::kFadeEndM);
    }
    if (outFade)
      *outFade = fade;
    const float windTime = micro ? float(std::fmod(simTimeSec, 1000.0)) : float(simTimeSec);
    const foliage_tips::P3 b = foliage_tips::bend(ds.sway, local, ds.scale * fade, flex, ds.phase,
                                                  windTime, windStrength, fade);
    return {ds.foot.x + double(ds.right.x * b.x + ds.up.x * b.y + ds.back.x * b.z),
            ds.foot.y + double(ds.right.y * b.x + ds.up.y * b.y + ds.back.y * b.z),
            ds.foot.z + double(ds.right.z * b.x + ds.up.z * b.y + ds.back.z * b.z)};
  }

  // The point on the leaf a bead hangs from at simTimeSec.
  Vec3d attachPoint(const DewSource &ds, double simTimeSec, float *outFade = nullptr) const {
    const Vec3d t = bentPoint(ds, ds.tip.tip, ds.tip.tipFlex, simTimeSec, outFade);
    if (ds.alongM <= 0.f)
      return t;
    const Vec3d b = bentPoint(ds, ds.tip.back, ds.tip.backFlex, simTimeSec);
    const double dx = b.x - t.x, dy = b.y - t.y, dz = b.z - t.z;
    const double len = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (len < 1e-6)
      return t;
    const double k = std::min(double(ds.alongM), 0.9 * len) / len;
    return {t.x + dx * k, t.y + dy * k, t.z + dz * k};
  }

  size_t totalActiveCount() const {
    return activeRipples.size() + activeDews.size() + activeMists.size();
  }

  Vec3d toWorldPos(int face, double uM, double vM, float altM,
                   Vec3f *outRadialUp = nullptr) const {
    double ux = 0.0, uy = 1.0, uz = 0.0;
    unprojectFromCubeMetres(face, uM, vM, planetRadiusM, ux, uy, uz);
    if (outRadialUp)
      *outRadialUp = {float(ux), float(uy), float(uz)};
    const double r = planetRadiusM + double(altM);
    return {ux * r, uy * r, uz * r};
  }

  void rebuildBubble(const CubeCellCoord &eyeCube, const ProbeFn &probeFn) {
    rippleSources.clear();
    dewSources.clear();
    mistSources.clear();
    ++rebuildCount;

    const int64_t cx0 = int64_t(std::floor(eyeCube.uM / kCellSizeM));
    const int64_t cz0 = int64_t(std::floor(eyeCube.vM / kCellSizeM));
    // Cover 6.0 m bubble + 0.72 m bucket hysteresis margin -> 7 cells each way.
    const int halfCells = int(std::ceil((double(kRippleFadeEndM) + kBucketHysteresisM) / kCellSizeM));
    const double maxR2 = (double(kRippleFadeEndM) + kBucketHysteresisM) *
                         (double(kRippleFadeEndM) + kBucketHysteresisM);

    for (int dz = -halfCells; dz <= halfCells; ++dz) {
      for (int dx = -halfCells; dx <= halfCells; ++dx) {
        const int64_t cx = cx0 + dx;
        const int64_t cz = cz0 + dz;
        const double cellCenterU = (double(cx) + 0.5) * kCellSizeM;
        const double cellCenterV = (double(cz) + 0.5) * kCellSizeM;
        const double du = cellCenterU - eyeCube.uM;
        const double dv = cellCenterV - eyeCube.vM;
        const double dist2 = du * du + dv * dv;
        if (dist2 > maxR2)
          continue;

        const uint32_t cellH = hashWorldCell(eyeCube.face, cx, cz, 0x51u, 0x6b2f91a3u);
        const double jU = (double(cx) + 0.16 + 0.68 * double(hashFloat01(cellH, 0u))) * kCellSizeM;
        const double jV = (double(cz) + 0.16 + 0.68 * double(hashFloat01(cellH, 1u))) * kCellSizeM;
        const WaterFxProbe eco = probeFn(eyeCube.face, jU, jV);

        Vec3f cellRadial{0.f, 1.f, 0.f};
        (void)toWorldPos(eyeCube.face, jU, jV, eco.groundH, &cellRadial);

        // 1) Concentric Capillary Rain-Rings & Shallow Water Ripples
        const float wetDrive = std::max(eco.rainIntensity, eco.waterfallSpray);
        if (canSpawnWaterRipple(eco)) {
          // Calm shallow water: 1-2 gentle habitat drip/seep rings, scaling up
          // to 6 lively raindrop rings per m^2 during drizzle/rain/monsoon.
          const int count = wetDrive > 0.08f
                                ? (3 + int(std::round(wetDrive * 3.8f)))
                                : (hashFloat01(cellH, 2u) < 0.72f ? 2 : 1);
          for (int ri = 0; ri < count; ++ri) {
            const uint32_t rh = hashWorldCell(eyeCube.face, cx, cz, uint32_t(10 + ri), 0x41c8e27bu);
            const double sU = (double(cx) + 0.12 + 0.76 * double(hashFloat01(rh, 0u))) * kCellSizeM;
            const double sV = (double(cz) + 0.12 + 0.76 * double(hashFloat01(rh, 1u))) * kCellSizeM;
            const WaterFxProbe sub = (ri == 0) ? eco : probeFn(eyeCube.face, sU, sV);
            if (!canSpawnWaterRipple(sub))
              continue;
            Vec3f subRadial{0.f, 1.f, 0.f};
            (void)toWorldPos(eyeCube.face, sU, sV, sub.waterH, &subRadial);
            RippleSource src{};
            src.idHash = rh;
            src.face = eyeCube.face;
            src.baseUM = sU;
            src.baseVM = sV;
            src.altM = sub.waterH + 0.0028f;
            src.periodSec = wetDrive > 0.08f
                                ? (0.68f + 0.78f * hashFloat01(rh, 2u) - 0.18f * wetDrive)
                                : (1.75f + 1.45f * hashFloat01(rh, 2u));
            src.periodSec = std::max(0.45f, src.periodSec);
            src.phaseOffset = hashFloat01(rh, 3u) * src.periodSec;
            src.maxRadiusM = 0.13f + 0.15f * hashFloat01(rh, 4u);
            // Chop from the storm wind does not weaken a raindrop's own ring.
            src.strength = (0.64f + 0.36f * std::max(wetDrive, 0.32f)) * (0.85f + 0.15f * sub.waterCalm);
            src.hasCrown = wetDrive > 0.08f ? 1.0f : (hashFloat01(rh, 5u) < 0.45f ? 0.65f : 0.25f);
            src.isPuddleFilm = 0.f;
            src.ringFreq = 25.f + 11.f * hashFloat01(rh, 6u);
            src.waterCalm = sub.waterCalm;
            src.jitterSpanM = 0.30f;
            src.skipChance = wetDrive > 0.08f ? 0.16f : 0.42f;
            src.surfUp = subRadial;
            rippleSources.push_back(src);
          }
        } else if (canSpawnPuddleRipple(eco)) {
          const int count = wetDrive >= 0.12f
                                ? (2 + int(std::round(wetDrive * 3.0f)))
                                : (hashFloat01(cellH, 3u) < 0.55f ? 1 : 0);
          for (int ri = 0; ri < count; ++ri) {
            const uint32_t rh = hashWorldCell(eyeCube.face, cx, cz, uint32_t(30 + ri), 0x89a341d7u);
            const double sU = (double(cx) + 0.14 + 0.72 * double(hashFloat01(rh, 0u))) * kCellSizeM;
            const double sV = (double(cz) + 0.14 + 0.72 * double(hashFloat01(rh, 1u))) * kCellSizeM;
            const WaterFxProbe sub = (ri == 0) ? eco : probeFn(eyeCube.face, sU, sV);
            if (!canSpawnPuddleRipple(sub))
              continue;
            Vec3f subRadial{0.f, 1.f, 0.f};
            (void)toWorldPos(eyeCube.face, sU, sV, sub.groundH, &subRadial);
            Vec3f n = norm3(sub.surfNormal, subRadial);
            if (dot3(n, subRadial) < 0.f)
              n = n * -1.f;
            RippleSource src{};
            src.idHash = rh;
            src.face = eyeCube.face;
            src.baseUM = sU;
            src.baseVM = sV;
            src.altM = sub.groundH + 0.0028f;
            src.periodSec = wetDrive >= 0.12f
                                ? (0.72f + 0.85f * hashFloat01(rh, 2u))
                                : (2.10f + 1.60f * hashFloat01(rh, 2u));
            src.phaseOffset = hashFloat01(rh, 3u) * src.periodSec;
            src.maxRadiusM = 0.085f + 0.105f * hashFloat01(rh, 4u);
            src.strength = (0.56f + 0.40f * std::max(wetDrive, 0.25f)) * std::max(0.45f, 1.f - sub.slope * 1.4f);
            src.hasCrown = wetDrive >= 0.12f ? 0.95f : 0.35f;
            src.isPuddleFilm = 1.f;
            src.ringFreq = 28.f + 11.f * hashFloat01(rh, 5u);
            src.waterCalm = 0.90f;
            src.jitterSpanM = 0.28f;
            src.skipChance = wetDrive >= 0.12f ? 0.20f : 0.45f;
            src.surfUp = n;
            rippleSources.push_back(src);
          }
        }

        // 3) Subtle Sun-Warmed Damp Micro-Mist Wisps (0.15-0.90 m tall)
        if (canSpawnDampMist(eco)) {
          const uint32_t mh = hashWorldCell(eyeCube.face, cx, cz, 220u, 0x9e37c41du);
          const float mistProb = (eco.biome.riparianCoast > 0.15f || eco.biome.jungle > 0.35f)
                                     ? 0.42f
                                     : 0.30f;
          if (hashFloat01(mh, 0u) < mistProb) {
            MistSource ms{};
            ms.idHash = mh;
            ms.face = eyeCube.face;
            ms.uM = jU + (double(hashFloat01(mh, 1u)) - 0.5) * 0.42;
            ms.vM = jV + (double(hashFloat01(mh, 2u)) - 0.5) * 0.42;
            ms.altM = std::max(eco.groundH, eco.waterH) + 0.03f;
            ms.heightM = 0.24f + 0.64f * hashFloat01(mh, 3u); // 0.24 - 0.88 m
            ms.widthM = 0.22f + 0.32f * hashFloat01(mh, 4u);
            const float dampBoost = std::clamp(
                0.60f + 0.40f * std::max({eco.moisture, eco.rainIntensity, eco.biome.jungle * 0.7f}),
                0.4f, 1.0f);
            ms.opacity = (0.032f + 0.028f * hashFloat01(mh, 5u)) * dampBoost;
            ms.riseSpeed = 0.12f + 0.10f * hashFloat01(mh, 6u);
            ms.phaseOffset = hashFloat01(mh, 7u) * 19.3f;
            ms.windLean = std::clamp(eco.windStrength * 0.14f, 0.f, 0.28f);
            ms.seed = hashFloat01(mh, 8u);
            ms.radialUp = cellRadial;
            mistSources.push_back(ms);
          }
        }
      }
    }

    rebuildDew(eyeCube, probeFn);
  }

  // 2) Hanging dew-drops on real leaf ends (<= 4.5 m + hysteresis). Each
  // chosen end carries a pendant bead at its tip and up to a few smaller
  // beads under the blade behind it; an end too close to the ground, under
  // water or outside a damp vegetated habitat carries none.
  void rebuildDew(const CubeCellCoord &eyeCube, const ProbeFn &probeFn) {
    dewSources.clear();
    dewRowCount = 0;
    dewRowsBySway = {};
    if (dewAnchors.empty())
      return;
    Vec3d eye = eyeWorld;
    if (eye.x == 0.0 && eye.y == 0.0 && eye.z == 0.0) {
      const WaterFxProbe e = probeFn(eyeCube.face, eyeCube.uM, eyeCube.vM);
      eye = toWorldPos(eyeCube.face, eyeCube.uM, eyeCube.vM, std::max(e.groundH, e.waterH));
    }
    const double reach = double(kDewFadeEndM) + kBucketHysteresisM;
    auto dist = [](Vec3d a, Vec3d b) {
      return std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) +
                       (a.z - b.z) * (a.z - b.z));
    };
    auto cubeOf = [this](Vec3d w) {
      const double l = std::sqrt(w.x * w.x + w.y * w.y + w.z * w.z);
      return projectToCubeMetres(w.x / l, w.y / l, w.z / l, planetRadiusM);
    };

    // Nearest instances first, so the row cap drops the far ones.
    std::vector<std::pair<double, size_t>> order;
    order.reserve(dewAnchors.size());
    for (size_t i = 0; i < dewAnchors.size(); ++i) {
      const auto &a = dewAnchors[i];
      if (!a.tips || a.tips->empty() || !(a.scale > 0.f))
        continue;
      const double d = dist(a.foot, eye);
      if (d <= reach + 3.0)
        order.push_back({d, i});
    }
    std::sort(order.begin(), order.end());

    int rows = 0, microRows = 0;
    for (const auto &[instDist, ai] : order) {
      if (rows >= kMaxDewRows)
        break;
      const DewAnchorInstance &a = dewAnchors[ai];
      const uint32_t ih = anchorInstanceHash(a);
      const bool micro = a.sway == foliage_tips::Sway::MicroDetail;
      if (micro && microRows >= kMaxMicroDewRows)
        continue;
      const double fl = std::sqrt(a.foot.x * a.foot.x + a.foot.y * a.foot.y + a.foot.z * a.foot.z);
      const Vec3f radial{float(a.foot.x / fl), float(a.foot.y / fl), float(a.foot.z / fl)};
      const float upDot = dot3(norm3(a.up), radial);

      // Rest pose (no wind) of an end, at the scale the prop is drawn now.
      float fade = 1.f;
      if (micro)
        fade = foliage_tips::microDetailFade(float(instDist), micro_detail::kFadeStartM,
                                             micro_detail::kFadeEndM);
      if (fade < 0.05f)
        continue;
      const float sc = a.scale * fade;
      auto rest = [&](foliage_tips::P3 q) -> Vec3d {
        return {a.foot.x + double((a.right.x * q.x + a.up.x * q.y + a.back.x * q.z) * sc),
                a.foot.y + double((a.right.y * q.x + a.up.y * q.y + a.back.y * q.z) * sc),
                a.foot.z + double((a.right.z * q.x + a.up.z * q.y + a.back.z * q.z) * sc)};
      };

      bool probed = false;
      WaterFxProbe eco{};
      float lush = 0.f, wetDrive = 0.f, rowProb = 0.f;
      int rowsHere = 0;
      const auto &tips = *a.tips;
      for (size_t ti = 0; ti < tips.size() && rows < kMaxDewRows && rowsHere < kMaxRowsPerInstance;
           ++ti) {
        const uint32_t th = mixHash(ih, uint32_t(ti) * 0x85ebca6bu + 0x51u);
        const float roll = hashFloat01(th, 0u);
        if (roll >= 0.72f) // never more than about 7 ends in 10, whatever the habitat
          continue;
        const foliage_tips::Tip &tip = tips[ti];
        const Vec3d tipW = rest(tip.tip);
        if (dist(tipW, eye) > reach)
          continue;
        if (!probed) {
          probed = true;
          const CubeCellCoord c = cubeOf(a.foot);
          eco = probeFn(c.face, c.uM, c.vM);
          if (!canSpawnDewDrop(eco))
            break;
          lush = std::clamp(eco.biome.jungle * 1.0f + eco.biome.woodland * 0.60f +
                                eco.biome.riparianCoast * 0.35f,
                            0.f, 1.f);
          wetDrive = std::max(eco.rainIntensity, eco.waterfallSpray);
          const float damp = std::max({eco.moisture, wetDrive, lush * 0.8f});
          rowProb = std::clamp(0.16f + 0.26f * lush + 0.22f * damp + 0.12f * wetDrive, 0.f, 0.72f) *
                    (micro ? 0.55f : 1.f);
        }
        if (roll >= rowProb)
          continue;

        // The end must hang in the air: above the ground and the water.
        const CubeCellCoord tc = micro ? cubeOf(a.foot) : cubeOf(tipW);
        const WaterFxProbe under = micro ? eco : probeFn(tc.face, tc.uM, tc.vM);
        const float surfH = std::max(under.groundH, under.waterH);
        const double tl = std::sqrt(tipW.x * tipW.x + tipW.y * tipW.y + tipW.z * tipW.z);
        const float tipAgl = float(tl - planetRadiusM) - surfH;
        // Height above the instance's own foot, which stands on the drawn ground.
        const float footAgl = (tip.tip.y * upDot) * sc;
        const float agl = micro ? footAgl : std::min(tipAgl, footAgl + 0.05f);

        const float tipR = std::clamp((0.00118f + 0.00090f * hashFloat01(th, 1u)) * a.beadScale,
                                      0.00045f, 0.00235f);
        const float tipAspect = 1.44f + 0.26f * hashFloat01(th, 2u);
        const float hang = 2.f * kDewNeckOffset * tipR * tipAspect;
        if (agl < hang + kDewGroundGapM || agl > kMaxDewAnchorAglM ||
            (!micro && tipAgl < hang * 0.5f))
          continue;
        if (under.waterH > float(tl - planetRadiusM) - hang)
          continue;

        // Blade direction at rest decides whether beads can sit along it.
        const Vec3d backW = rest(tip.back);
        Vec3f seg{float(backW.x - tipW.x), float(backW.y - tipW.y), float(backW.z - tipW.z)};
        const float segLen = std::sqrt(dot3(seg, seg));
        const float steep = segLen > 1e-6f ? std::abs(dot3(seg * (1.f / segLen), radial)) : 1.f;
        int extra = 0;
        float spacing = 0.009f + 0.007f * hashFloat01(th, 3u);
        // On an upright stalk or blade the bead clings a little below the end
        // instead of hanging off its point.
        const float firstAlong =
            steep >= 0.78f ? std::min(segLen * (0.22f + 0.30f * hashFloat01(th, 5u)), 0.02f) : 0.f;
        if (steep < 0.78f && a.maxBeadsPerRow > 1) {
          const float room = std::min(segLen * 0.85f, 0.048f);
          const int fit = int(room / spacing);
          extra = std::min({a.maxBeadsPerRow - 1, fit, int(hashFloat01(th, 4u) * 4.f)});
        }

        Vec3f landN = norm3(under.surfNormal, radial);
        if (dot3(landN, radial) < 0.f)
          landN = landN * -1.f;
        const bool onWater = under.waterH > under.groundH - 0.02f;
        for (int bi = 0; bi <= extra; ++bi) {
          const uint32_t bh = mixHash(th, uint32_t(100 + bi));
          DewSource ds{};
          ds.idHash = bh;
          ds.foot = a.foot;
          ds.right = a.right;
          ds.up = a.up;
          ds.back = a.back;
          ds.scale = a.scale;
          ds.phase = a.phase;
          ds.sway = a.sway;
          ds.tip = tip;
          ds.alongM = bi == 0 ? firstAlong
                              : spacing * (float(bi) + 0.35f * (hashFloat01(bh, 0u) - 0.5f));
          ds.face = tc.face;
          ds.landUM = tc.uM;
          ds.landVM = tc.vM;
          ds.baseSurfH = surfH;
          ds.radiusM = bi == 0 ? tipR
                               : std::clamp((0.00068f + 0.00062f * hashFloat01(bh, 1u)) *
                                                a.beadScale,
                                            0.00035f, 0.0016f);
          ds.baseAspect = bi == 0 ? tipAspect : 1.12f + 0.20f * hashFloat01(bh, 2u);
          ds.lushness = lush;
          ds.seed = hashFloat01(bh, 3u);
          // The tip bead of some rows swells, falls and rings where it lands.
          ds.canDrip = bi == 0 && !micro &&
                       hashFloat01(bh, 4u) < (0.26f + 0.34f * wetDrive);
          ds.landOnWater = onWater;
          ds.dripPeriodSec = std::max(2.6f, (4.4f + 4.2f * hashFloat01(bh, 5u)) *
                                                (1.0f - 0.38f * wetDrive));
          ds.dripPhaseOffset = hashFloat01(bh, 6u) * ds.dripPeriodSec;
          ds.radialUp = radial;
          ds.landNormal = onWater ? radial : landN;
          dewSources.push_back(ds);
        }
        ++rows;
        ++rowsHere;
        microRows += micro ? 1 : 0;
        ++dewRowsBySway[size_t(a.sway)];
        if (micro && microRows >= kMaxMicroDewRows)
          break;
      }
    }
    dewRowCount = uint32_t(rows);
  }

  // Evaluate deterministic active ripples, dew-drops (with gravity drip + landing
  // micro-ring coupling), and mist wisps at simTimeSec.
  // Strictly zero work when effective camera clearance > 6.0 m or underwater!
  void evaluate(const CubeCellCoord &eyeCube, double eyeClearanceM,
                double waterClearanceM, double simTimeSec,
                float rainIntensity, const ProbeFn &probeFn) {
    activeRipples.clear();
    activeDews.clear();
    activeMists.clear();

    const double effectiveClearance = std::min(eyeClearanceM, waterClearanceM);
    if (!std::isfinite(eyeClearanceM) || !std::isfinite(waterClearanceM) ||
        !std::isfinite(simTimeSec) || effectiveClearance > kMaxEyeClearanceM ||
        eyeClearanceM < -0.5 || waterClearanceM < -0.05) {
      if (!rippleSources.empty() || !dewSources.empty() || !mistSources.empty())
        clear();
      return;
    }

    const int rainBucket = int(std::floor(std::clamp(rainIntensity, 0.f, 1.f) * 8.f));
    const double movedM = std::hypot(eyeCube.uM - cachedCenterU, eyeCube.vM - cachedCenterV);
    const uint64_t anchorSig = anchorSignature(dewAnchors);
    if (eyeCube.face != cachedFace || movedM > kBucketHysteresisM ||
        rainBucket != cachedRainBucket) {
      cachedFace = eyeCube.face;
      cachedCenterU = eyeCube.uM;
      cachedCenterV = eyeCube.vM;
      cachedRainBucket = rainBucket;
      cachedAnchorSig = anchorSig;
      rebuildBubble(eyeCube, probeFn);
    } else if (anchorSig != cachedAnchorSig) {
      // The foliage near the eye changed: re-hang the dew only.
      cachedAnchorSig = anchorSig;
      ++rebuildCount;
      rebuildDew(eyeCube, probeFn);
    }

    const double safeT = std::max(0.0, simTimeSec);

    // 1) Evaluate periodic rain & calm-shallow capillary ripples
    activeRipples.reserve(rippleSources.size() + 32);
    for (const auto &src : rippleSources) {
      const double shifted = safeT + double(src.phaseOffset);
      const double cycleIdxD = std::floor(shifted / double(src.periodSec));
      const uint32_t cycleIdx = uint32_t(int64_t(cycleIdxD) & 0x7fffffffll);
      const float slotU = float((shifted - cycleIdxD * double(src.periodSec)) / double(src.periodSec));

      // Re-jitter each raindrop cycle deterministically so impacts vary organically
      const uint32_t ch = src.idHash ^ (cycleIdx * 0x9e3779b9u);
      // Rain does not keep time: some slots stay empty, and a drop lands
      // anywhere in the first part of its slot and rings for a varied time.
      if (hashFloat01(ch, 4u) < src.skipChance)
        continue;
      const float startU = 0.42f * hashFloat01(ch, 5u);
      const float lifeU = (1.f - startU) * (0.55f + 0.45f * hashFloat01(ch, 6u));
      const float ageNorm = (slotU - startU) / lifeU;
      if (ageNorm <= 0.002f || ageNorm >= 0.995f)
        continue;
      // Most drops are small; a few large ones ring wide and strong.
      const float size = hashFloat01(ch, 2u);
      const float big = size * size;
      const double jU = src.baseUM + (double(hashFloat01(ch, 0u)) - 0.5) * double(src.jitterSpanM);
      const double jV = src.baseVM + (double(hashFloat01(ch, 1u)) - 0.5) * double(src.jitterSpanM);

      ActiveRipple r{};
      r.idHash = ch;
      r.worldPos = toWorldPos(src.face, jU, jV, src.altM);
      r.surfUp = src.surfUp;
      r.maxRadiusM = src.maxRadiusM * (0.55f + 0.85f * big);
      r.ageNorm = ageNorm;
      r.strength = src.strength * (0.50f + 0.70f * big);
      r.hasCrown = src.hasCrown * (0.35f + 0.65f * size);
      r.isPuddleFilm = src.isPuddleFilm;
      r.ringFreq = src.ringFreq * (0.86f + 0.28f * hashFloat01(ch, 7u));
      r.waterCalm = src.waterCalm;
      r.phaseSeed = hashFloat01(ch, 3u);
      r.fromDrip = false;
      activeRipples.push_back(r);
    }

    // 2) Evaluate hanging dew-drops on their bent leaf ends, falling drip
    // beads and their landing rings.
    activeDews.reserve(dewSources.size());
    for (const auto &ds : dewSources) {
      float anchorFade = 1.f;
      const Vec3d attach = attachPoint(ds, safeT, &anchorFade);
      if (anchorFade < 0.02f)
        continue;
      const double al = std::sqrt(attach.x * attach.x + attach.y * attach.y + attach.z * attach.z);
      const float attachAgl = float(al - planetRadiusM) - ds.baseSurfH;
      float radM = ds.radiusM;
      float aspect = ds.baseAspect;
      float dropM = 0.f; // fall below the hanging position
      bool falling = false;

      if (ds.canDrip && ds.dripPeriodSec > 1.2f) {
        const float fallH = std::max(0.02f, attachAgl);
        const float fallDuration = std::sqrt(2.f * fallH / kGravityMps2);
        const float ringDuration = 0.68f;
        const float reformStart = std::min(ds.dripPeriodSec - 0.2f, fallDuration + ringDuration);
        const float tCyc = float(std::fmod(safeT + double(ds.dripPhaseOffset), double(ds.dripPeriodSec)));
        const float detachAt = std::max(0.4f, ds.dripPeriodSec - fallDuration - ringDuration - 0.35f);

        if (tCyc < detachAt) {
          // Gradually swell & stretch slightly under gravity before detaching
          const float swellU = std::clamp(tCyc / std::max(detachAt, 0.1f), 0.f, 1.f);
          const float preDrop = smoothstep01(0.75f, 1.0f, swellU);
          radM = ds.radiusM * (0.72f + 0.44f * swellU);
          aspect = ds.baseAspect + 0.42f * preDrop;
        } else if (tCyc < detachAt + fallDuration) {
          // Free-fall under gravity: stretch into sleek teardrop streak!
          const float tFall = tCyc - detachAt;
          dropM = std::min(0.5f * kGravityMps2 * tFall * tFall, std::max(0.f, fallH - 0.004f));
          radM = ds.radiusM * 1.12f;
          aspect = 2.05f + 1.35f * std::clamp(tFall / std::max(fallDuration, 0.05f), 0.f, 1.f);
          falling = true;
        } else if (tCyc < detachAt + reformStart) {
          // Droplet has landed -> trigger localized capillary micro-ring at landing point!
          const float tRing = (tCyc - (detachAt + fallDuration)) / ringDuration;
          if (tRing > 0.005f && tRing < 0.995f) {
            ActiveRipple dr{};
            dr.idHash = ds.idHash ^ 0x5f31a49bu;
            dr.worldPos = toWorldPos(ds.face, ds.landUM, ds.landVM, ds.baseSurfH + 0.0028f);
            dr.surfUp = ds.landNormal;
            dr.maxRadiusM = ds.landOnWater ? 0.120f : 0.070f;
            dr.ageNorm = tRing;
            dr.strength = ds.landOnWater ? 0.58f : 0.36f;
            dr.hasCrown = 0.70f;
            dr.isPuddleFilm = ds.landOnWater ? 0.f : 1.f;
            dr.ringFreq = 30.f;
            dr.waterCalm = 0.92f;
            dr.phaseSeed = ds.seed;
            dr.fromDrip = true;
            activeRipples.push_back(dr);
          }
          // Tiny nascent bead beginning to reform at the leaf tip
          const float reformU = std::clamp(tRing, 0.f, 1.f);
          radM = ds.radiusM * (0.38f + 0.34f * reformU);
          aspect = ds.baseAspect * 0.92f;
        } else {
          // Reform back to starting hang bead
          const float tailU = std::clamp(
              (tCyc - (detachAt + reformStart)) / std::max(0.15f, ds.dripPeriodSec - (detachAt + reformStart)),
              0.f, 1.f);
          radM = ds.radiusM * (0.68f + 0.06f * tailU);
        }
      }

      // The neck of the teardrop touches the leaf; the body hangs below it.
      const double below = double(kDewNeckOffset * radM * aspect) + double(dropM);
      ActiveDewDrop d{};
      d.idHash = ds.idHash;
      d.attachPos = attach;
      d.worldPos = {attach.x - double(ds.radialUp.x) * below,
                    attach.y - double(ds.radialUp.y) * below,
                    attach.z - double(ds.radialUp.z) * below};
      d.radialUp = ds.radialUp;
      d.radiusM = radM;
      d.aspect = aspect;
      d.lushness = ds.lushness;
      d.canopyGate = 0.f;
      d.anchorFade = anchorFade;
      d.seed = ds.seed;
      d.falling = falling;
      activeDews.push_back(d);
    }

    // 3) Evaluate subtle sun-warmed damp micro-mist wisps
    activeMists.reserve(mistSources.size());
    for (const auto &ms : mistSources) {
      ActiveMistWisp w{};
      w.idHash = ms.idHash;
      w.worldPos = toWorldPos(ms.face, ms.uM, ms.vM, ms.altM);
      w.radialUp = ms.radialUp;
      w.heightM = ms.heightM;
      w.widthM = ms.widthM;
      w.opacity = ms.opacity;
      w.risePhase = float(std::fmod(safeT * double(ms.riseSpeed) + double(ms.phaseOffset), 1000.0));
      w.windLean = ms.windLean;
      w.seed = ms.seed;
      activeMists.push_back(w);
    }
  }

private:
  int cachedFace = -1;
  double cachedCenterU = 0.0;
  double cachedCenterV = 0.0;
  int cachedRainBucket = -1;
  uint64_t cachedAnchorSig = 0;
};

#ifndef PLANET_MICRO_WATER_FX_CPU_ONLY

// ============================================================================
// GPU Shaders & Dedicated Zero-Conflict Pass (MicroWaterFxRenderer)
// Uses existing lighting/shadow helpers (pbrGLSL, skyProbeGLSL, shadowGLSL,
// farShadowGLSL, terrainLightGLSL) with +0 extra fragment samplers on terrain
// or foliage shaders and strictly 0 draw calls above 6.0 m clearance.
// ============================================================================

inline const std::string rippleVertexSource = R"GLSL(#version 460 core
struct RippleInstance {
  vec4 relRadius;    // rel.xyz, maxRadiusM
  vec4 upAge;        // surfUp.xyz, ageNorm
  vec4 meta;         // strength, hasCrown, isPuddleFilm, phaseSeed
  vec4 fadeFreqCalm; // distFade, ringFreq, waterCalm, pad
};

layout(std430, binding = 0) readonly buffer RippleInstances {
  RippleInstance instances[];
};

uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir;

out vec3 vRel;
out vec3 vUp;
out vec2 vUv;
out float vAge;
out vec4 vMeta;
out vec3 vFadeFreqCalm;

void main() {
  const vec2 corners[6] = vec2[6](
      vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
      vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0));
  vec2 q = corners[gl_VertexID];
  RippleInstance inst = instances[gl_InstanceID];

  vec3 up = normalize(inst.upAge.xyz);
  vec3 refA = abs(up.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
  vec3 e0 = normalize(cross(refA, up));
  vec3 n0 = cross(up, e0);

  float rad = inst.relRadius.w;
  vec3 rel = inst.relRadius.xyz + e0 * (q.x * rad) + n0 * (q.y * rad);

  vRel = rel;
  vUp = up;
  vUv = q;
  vAge = inst.upAge.w;
  vMeta = inst.meta;
  vFadeFreqCalm = inst.fadeFreqCalm.xyz;

  vec3 camPos = vec3(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir));
  gl_Position = projection * vec4(camPos, 1.0);
}
)GLSL";

inline const std::string rippleFragmentSource =
    std::string("#version 460 core\n") + pbrGLSL + skyProbeGLSL + shadowGLSL +
    farShadowGLSL + terrainLightGLSL + R"GLSL(
in vec3 vRel;
in vec3 vUp;
in vec2 vUv;
in float vAge;
in vec4 vMeta;
in vec3 vFadeFreqCalm;

layout(location = 0) out vec4 color;

float mwfx_ggxD(float ndoth, float rough) {
  float a = max(rough * rough, 0.0004);
  float a2 = a * a;
  float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
  return a2 / max(3.14159265 * denom * denom, 1e-6);
}

void main() {
  float r = length(vUv);
  float distFade = vFadeFreqCalm.x;
  if (r > 1.0 || distFade < 0.005)
    discard;

  float strength = vMeta.x;
  float hasCrown = vMeta.y;
  float isPuddle = vMeta.z;
  float phaseSeed = vMeta.w;
  float ringFreq = vFadeFreqCalm.y;
  float waterCalm = vFadeFreqCalm.z;

  float life = smoothstep(0.0, 0.055, vAge) * (1.0 - smoothstep(0.50, 1.0, vAge));
  if (life < 0.004)
    discard;

  // Expanding capillary wave train: two or three crests, not a target. Short
  // capillary waves run ahead of the front and longer ones trail it, so the
  // spacing tightens outward; the train thins as it spreads.
  float rFront = mix(0.05, 0.86, pow(clamp(vAge, 0.0, 1.0), 0.72));
  float dr = r - rFront;
  float sigma = mix(0.065, 0.17, vAge);
  float packet = exp(-(dr * dr) / (2.0 * sigma * sigma));
  float outerEnv = smoothstep(1.0, 0.70, r) * smoothstep(0.0, 0.045, r);
  float k = ringFreq * (1.0 + 0.85 * clamp(dr, -0.3, 0.3));
  float spread = sqrt(0.14 / max(rFront, 0.14));
  // Wind and surface drift break the ring's symmetry a little.
  float az = atan(vUv.y, vUv.x);
  float azMod = 0.80 + 0.20 * sin(3.0 * az + phaseSeed * 17.0) *
                           sin(5.0 * az - phaseSeed * 9.0 + vAge * 2.3);
  float primarySlope = -sin(dr * k + phaseSeed * 6.2831853) * packet;
  float secondarySlope =
      -0.22 * sin(dr * k * 1.85 - 0.95) * exp(-(dr * dr) / (sigma * sigma * 0.60));
  float radialSlope = (primarySlope + secondarySlope) * outerEnv * spread * azMod;

  // Small Worthington bead and crown right after impact of the larger drops
  float crownFade = (1.0 - smoothstep(0.02, 0.12, vAge)) * hasCrown;
  float crownDot = exp(-r * r * 320.0) * crownFade;
  float crownLip = exp(-pow((r - 0.085) * 28.0, 2.0)) * crownFade * 0.45;

  float waveMag = abs(radialSlope) + crownDot * 0.80 + crownLip * 0.45;
  if (waveMag < 0.02)
    discard;

  vec3 up = normalize(vUp);
  vec3 view = normalize(-vRel);
  vec3 refA = abs(up.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
  vec3 e0 = normalize(cross(refA, up));
  vec3 n0 = cross(up, e0);
  vec2 radDir = r > 1e-4 ? (vUv / r) : vec2(1.0, 0.0);

  float slopeAmp = mix(0.42, 0.26, isPuddle) * (0.85 + 0.15 * waterCalm) *
                   (1.0 - 0.45 * vAge);
  vec3 n = normalize(up + (e0 * radDir.x + n0 * radDir.y) * (radialSlope * slopeAmp));

  vec3 sunCol = sunColorAt(up, 0.0);
  float volShare = 0.0;
  float lit = dot(sunCol, vec3(1.0)) > 0.0
                  ? terrainShadow(vRel, up, up, 0.0, volShare)
                  : 0.0;
  ForestLight stand = forestSample(vRel, up);
  lit *= mix(1.0, stand.sunT, volShare);
  float skyVis = max(stand.skyT, 0.30);

  // A ripple only tilts the water: it moves the reflection and shifts its
  // Fresnel weight. Shade the tilted surface and the flat one the same way
  // and draw the ripple in proportion to how much it changes what is seen.
  float ndotvP = max(dot(n, view), 0.0);
  float ndotvF = max(dot(up, view), 0.0);
  float fresP = 0.02 + 0.98 * pow(1.0 - ndotvP, 5.0);
  float fresF = 0.02 + 0.98 * pow(1.0 - ndotvF, 5.0);
  vec3 skyP = skyReflection(reflect(-view, n), up, sun, 0.04) * skyVis;
  vec3 skyF = skyReflection(reflect(-view, up), up, sun, 0.04) * skyVis;
  vec3 body = mix(vec3(0.010, 0.016, 0.017), vec3(0.016, 0.017, 0.015), isPuddle) *
              (skyIrradiance(up, up, sun) * 0.35 + stand.bounce * 0.6 + vec3(0.02));
  vec3 H = normalize(view + sun);
  float spec = min(mwfx_ggxD(max(dot(n, H), 0.0), 0.06) * 0.012, 4.0) * lit * fresP * 4.0;
  vec3 seenP = body * (1.0 - fresP) + skyP * fresP + sunCol * spec;
  vec3 seenF = body * (1.0 - fresF) + skyF * fresF;
  float lumP = dot(seenP, vec3(0.2126, 0.7152, 0.0722));
  float lumF = dot(seenF, vec3(0.2126, 0.7152, 0.0722));
  float change = clamp(abs(lumP - lumF) / max(lumF, 0.025), 0.0, 1.0);

  float crownSpark = (crownDot * 1.10 + crownLip * 0.45) *
                     (0.40 * skyVis + 1.20 * lit);
  // Our water colour is only an estimate of the pixel underneath, so carry
  // the ripple as the change it makes to that estimate, a little amplified.
  // Faces turned toward the eye see higher, brighter sky; faces turned away
  // see the darker water body. Under a flat storm sky this light and dark
  // banding is most of what shows of the rings.
  vec3 viewFlat = view - up * dot(view, up);
  float tilt = dot(n - up, length(viewFlat) > 1e-4 ? normalize(viewFlat) : e0);
  vec3 col = max(seenF + (seenP - seenF) * 1.8, vec3(0.0)) *
                 (1.0 + 3.0 * clamp(tilt, -0.3, 0.3)) +
             max(skyP, skyIrradiance(up, up, sun) * 0.6) * skyVis * 0.85 *
                 smoothstep(0.0, 0.22, tilt) +
             (skyP * 0.6 + sunCol * 0.9) * crownSpark;

  float wave = clamp(abs(radialSlope) * 4.0, 0.0, 1.0);
  float baseAlpha = (wave * (0.62 + 0.70 * change) * mix(1.0, 0.80, isPuddle) +
                     crownDot * 0.55 + crownLip * 0.28) *
                    strength * life * distFade;
  float alpha = clamp(baseAlpha, 0.0, 0.70);
  if (alpha < 0.010)
    discard;
  color = vec4(col, alpha);
}
)GLSL";

// Hanging gravity-stretched teardrop dew-drops & falling drip beads
inline const std::string dewVertexSource = R"GLSL(#version 460 core
struct DewInstance {
  vec4 relRadius; // rel.xyz, radiusM
  vec4 upAspect;  // radialUp.xyz, verticalAspect
  vec4 meta;      // distFade, lushness, isFalling, seed
};

layout(std430, binding = 0) readonly buffer DewInstances {
  DewInstance instances[];
};

uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir;

out vec3 vRel;
out vec3 vUp;
out vec3 vSide;
out vec3 vHangUp;
out vec3 vToCam;
out vec2 vQuad;
out vec4 vMeta;
out float vAspect;

void main() {
  const vec2 corners[6] = vec2[6](
      vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
      vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0));
  vec2 q = corners[gl_VertexID];
  DewInstance inst = instances[gl_InstanceID];

  vec3 relAnchor = inst.relRadius.xyz;
  float rad = inst.relRadius.w;
  vec3 up = normalize(inst.upAspect.xyz);
  float aspect = inst.upAspect.w;
  vec3 toCam = normalize(-relAnchor);

  // Gravity-aligned teardrop basis (always hangs vertically along -up)
  vec3 projUp = up - toCam * dot(up, toCam);
  vec3 hangUp = length(projUp) > 0.08 ? normalize(projUp) : upDir;
  vec3 side = normalize(cross(hangUp, toCam));
  hangUp = normalize(cross(toCam, side));

  float pad = 1.15;
  vec3 rel = relAnchor + side * (q.x * rad * pad) + hangUp * (q.y * rad * aspect * pad);

  vRel = rel;
  vUp = up;
  vSide = side;
  vHangUp = hangUp;
  vToCam = toCam;
  vQuad = q * pad;
  vMeta = inst.meta;
  vAspect = aspect;

  vec3 camPos = vec3(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir));
  gl_Position = projection * vec4(camPos, 1.0);
}
)GLSL";

inline const std::string dewFragmentSource =
    std::string("#version 460 core\n") + pbrGLSL + skyProbeGLSL + shadowGLSL +
    farShadowGLSL + terrainLightGLSL + R"GLSL(
in vec3 vRel;
in vec3 vUp;
in vec3 vSide;
in vec3 vHangUp;
in vec3 vToCam;
in vec2 vQuad;
in vec4 vMeta;
in float vAspect;

layout(location = 0) out vec4 color;

float mwfx_ggxD(float ndoth, float rough) {
  float a = max(rough * rough, 0.00025);
  float a2 = a * a;
  float denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
  return a2 / max(3.14159265 * denom * denom, 1e-6);
}

// Analytical gravity-stretched pendant teardrop half-width profile for u in [0, 1]
// u = 0 is plump spherical bottom tip, u = 1 is capillary stem attachment at top.
float mwfx_dropHalfWidth(float u) {
  float uc = clamp(u, 0.0, 1.0);
  float base = sqrt(max(0.0, uc * (1.0 - uc))) * 2.0;
  float taper = pow(max(1.0 - uc, 0.0), 0.44);
  return (base * taper) / 0.785;
}

void main() {
  float distFade = vMeta.x;
  if (distFade < 0.008)
    discard;

  float u = (vQuad.y + 0.94) / 1.88;
  if (u <= 0.0 || u >= 1.0)
    discard;

  float halfW = mwfx_dropHalfWidth(u);
  float ax = abs(vQuad.x);
  if (ax > halfW + 0.05)
    discard;

  float edgeDist = halfW - ax;
  float aa = max(fwidth(edgeDist), 0.045);
  float mask = smoothstep(0.0, aa, edgeDist) * smoothstep(0.0, 0.045, u) *
               smoothstep(1.0, 0.92, u);
  if (mask < 0.01)
    discard;

  // Analytical 3D normal of teardrop surface of revolution
  float nx = clamp(vQuad.x / max(halfW, 1e-4), -0.985, 0.985);
  float nz = sqrt(max(0.03, 1.0 - nx * nx));
  float eps = 0.025;
  float wPlus = mwfx_dropHalfWidth(min(u + eps, 0.999));
  float wMinus = mwfx_dropHalfWidth(max(u - eps, 0.001));
  float dwdy = (wPlus - wMinus) / (2.0 * eps * 1.88);
  vec3 nLocal = normalize(vec3(nx, -dwdy * nz / max(vAspect, 0.8), nz));

  vec3 side = normalize(vSide);
  vec3 hangUp = normalize(vHangUp);
  vec3 toCam = normalize(vToCam);
  vec3 N = normalize(side * nLocal.x + hangUp * nLocal.y + toCam * nLocal.z);
  vec3 up = normalize(vUp);
  vec3 view = normalize(-vRel);

  vec3 sunCol = sunColorAt(up, 0.0);
  float volShare = 0.0;
  float lit = dot(sunCol, vec3(1.0)) > 0.0
                  ? terrainShadow(vRel, up, up, 0.0, volShare)
                  : 0.0;
  ForestLight stand = forestSample(vRel, up);
  lit *= mix(1.0, stand.sunT, volShare);

  // Gate high overhang drops to real canopy/fronds so drops never float in empty open sky
  float canopyGate = vMeta.z;
  float canopyVis = mix(1.0, smoothstep(0.90, 0.45, stand.skyT), canopyGate);
  if (canopyVis < 0.02)
    discard;

  // Two-surface analytical ray-teardrop refraction (water IOR = 1.333)
  vec3 rIn = refract(-view, N, 0.75018);
  vec3 nBack = normalize(side * (-nLocal.x * 0.84) + hangUp * (-nLocal.y * 0.84) -
                         toCam * nLocal.z);
  vec3 rOut = refract(rIn, -nBack, 1.333);
  float tirFlag = 0.0;
  if (dot(rOut, rOut) < 0.01) {
    rOut = reflect(rIn, -nBack);
    tirFlag = 1.0;
  } else {
    rOut = normalize(rOut);
  }

  float lush = vMeta.y;
  float skyHem = smoothstep(-0.14, 0.35, dot(rOut, up));
  float skyVis = max(stand.skyT, 0.38);
  vec3 refrSky = max(skyReflection(rOut, up, sun, 0.03),
                     skyIrradiance(up, up, sun) * 0.45) * skyVis;
  vec3 foliageTint = mix(vec3(0.035, 0.052, 0.034), vec3(0.022, 0.095, 0.030), lush);
  vec3 refrFol = foliageTint * (skyIrradiance(up, up, sun) * skyVis * 0.95 +
                                stand.bounce * 1.65 + sunCol * lit * 0.55);

  // Refractive lens concentration in lower spherical bulb (cool translucent glass even in shade!)
  float ndotv = max(dot(N, view), 0.0);
  float lensBulb = smoothstep(0.56, 0.10, u) * smoothstep(0.18, 0.76, ndotv);
  vec3 refracted = mix(refrFol, refrSky * (0.68 + 0.85 * lensBulb), clamp(skyHem * 0.78 + lensBulb * 0.35, 0.0, 1.0));

  // Dark TIR refractive glass rim: deep crystal outline so drops read as real glass, never white stickers
  float rimBand = smoothstep(0.60, 0.14, ndotv);
  float darkRimMask = clamp(rimBand + tirFlag * 0.42, 0.0, 1.0);
  vec3 darkGlass = refrFol * 0.20 + vec3(0.005, 0.012, 0.011);

  // Crisp Fresnel sky reflection & pinpoint GGX sun sparkle (rough ~ 0.02)
  float fres = 0.02 + 0.98 * pow(1.0 - ndotv, 5.0);
  vec3 reflSky = max(skyReflection(reflect(-view, N), up, sun, 0.02),
                     skyIrradiance(up, up, sun) * 0.55) * skyVis * 1.15;

  // Delicate upper-hemisphere skylight catch-dot so shaded drops still gleam like glass
  vec3 skyH = normalize(view + normalize(up + vec3(0.15, 0.0, 0.15)));
  float skyCatch = pow(max(dot(N, skyH), 0.0), 42.0) * skyVis * 0.55;

  vec3 H = normalize(view + sun);
  float ggxSparkle = min(mwfx_ggxD(max(dot(N, H), 0.0), 0.020) * 0.028, 28.0) * lit;

  // Backlit internal caustic lens focus on lower/exit rim of the droplet
  float causticBeam = pow(max(dot(rOut, sun), 0.0), 14.0);
  float backView = 0.32 + 0.68 * pow(max(dot(-view, sun), 0.0), 2.0);
  float caustic = (causticBeam * 2.40 + lensBulb * 0.95 * backView) * lit;

  vec3 bodyCol = mix(refracted, darkGlass, darkRimMask * 0.82);
  vec3 col = mix(bodyCol, reflSky, fres * 0.85) +
             reflSky * skyCatch +
             sunCol * (ggxSparkle + caustic * vec3(1.16, 1.04, 0.86));

  // Crystal-clear translucent interior (alpha ~ 0.34), crisp dark TIR rim (~0.84),
  // cool skylight catch-dot, and blazing HDR pinpoint sun sparkle / caustic!
  float sparkAlpha = clamp(ggxSparkle * 0.50 + caustic * 0.48 + skyCatch * 0.55, 0.0, 1.0);
  float alpha = mix(0.34, 0.84, clamp(darkRimMask * 0.80 + fres * 0.70 + lensBulb * 0.28, 0.0, 1.0));
  alpha = max(alpha, mix(0.34, 0.96, sparkAlpha)) * mask * distFade * canopyVis;
  if (alpha < 0.015)
    discard;
  color = vec4(col, alpha);
}
)GLSL";

// Subtle sun-warmed damp micro-mist wisps (delicate rising thermal vapor curls)
inline const std::string mistVertexSource = R"GLSL(#version 460 core
struct MistInstance {
  vec4 relHeight; // relBase.xyz, heightM
  vec4 upWidth;   // radialUp.xyz, widthM
  vec4 meta;      // opacity, risePhase, windLean, seed
  vec4 fadePad;   // distFade, 0, 0, 0
};

layout(std430, binding = 0) readonly buffer MistInstances {
  MistInstance instances[];
};

uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir;

out vec3 vRel;
out vec3 vUp;
out vec2 vUv; // x in [-1, 1], y in [0, 1]
out vec4 vMeta;
out float vFade;

void main() {
  const vec2 corners[6] = vec2[6](
      vec2(-1.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0),
      vec2(-1.0, 0.0), vec2(1.0, 1.0), vec2(-1.0, 1.0));
  vec2 q = corners[gl_VertexID];
  MistInstance inst = instances[gl_InstanceID];

  vec3 baseRel = inst.relHeight.xyz;
  float hM = inst.relHeight.w;
  vec3 up = normalize(inst.upWidth.xyz);
  float wM = inst.upWidth.w;

  vec3 toCam = normalize(-baseRel);
  vec3 side = cross(up, toCam);
  side = length(side) > 0.08 ? normalize(side) : rightDir;

  float lean = inst.meta.z * q.y * q.y;
  vec3 rel = baseRel + side * (q.x * wM * 0.5 + lean) + up * (q.y * hM);

  vRel = rel;
  vUp = up;
  vUv = q;
  vMeta = inst.meta;
  vFade = inst.fadePad.x;

  vec3 camPos = vec3(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir));
  gl_Position = projection * vec4(camPos, 1.0);
}
)GLSL";

inline const std::string mistFragmentSource =
    std::string("#version 460 core\n") + pbrGLSL + skyProbeGLSL + shadowGLSL +
    farShadowGLSL + terrainLightGLSL + R"GLSL(
in vec3 vRel;
in vec3 vUp;
in vec2 vUv;
in vec4 vMeta;
in float vFade;

layout(location = 0) out vec4 color;

float mwfx_hash2(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * 0.1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}

float mwfx_noise2(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  vec2 u = f * f * (3.0 - 2.0 * f);
  float a = mwfx_hash2(i);
  float b = mwfx_hash2(i + vec2(1.0, 0.0));
  float c = mwfx_hash2(i + vec2(0.0, 1.0));
  float d = mwfx_hash2(i + vec2(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float mwfx_fbm2(vec2 p) {
  float v = 0.0;
  v += 0.62 * mwfx_noise2(p);
  v += 0.38 * mwfx_noise2(p * 2.13 + vec2(11.7, 5.3));
  return v;
}

void main() {
  if (vFade < 0.008)
    discard;

  float opacity = vMeta.x;
  float phase = vMeta.y;
  float seed = vMeta.w;

  // Delicate rising thermal vapor curls (sinuous vertical filaments, never a milky blob)
  float sway = 0.24 * sin(vUv.y * 4.6 - phase * 1.15 + seed * 6.2831853);
  float xWarp = vUv.x + sway;
  float envX = pow(max(0.0, 1.0 - abs(xWarp)), 1.75);
  float envY = smoothstep(0.0, 0.28, vUv.y) * smoothstep(1.0, 0.18, vUv.y);
  if (envX * envY < 0.02)
    discard;

  vec2 nCoord = vec2(xWarp * 2.6 + seed * 9.7, vUv.y * 2.8 - phase * 0.55);
  float warp = (mwfx_noise2(nCoord * 1.55 + vec2(3.1, 7.4)) - 0.5) * 0.62;
  float curlField = mwfx_fbm2(nCoord + vec2(warp, -warp * 0.45));
  float wisps = smoothstep(0.45, 0.88, curlField);
  float density = wisps * envX * envY;
  if (density < 0.015)
    discard;

  vec3 up = normalize(vUp);
  vec3 view = normalize(-vRel);
  vec3 sunCol = sunColorAt(up, 0.0);
  float volShare = 0.0;
  float lit = dot(sunCol, vec3(1.0)) > 0.0
                  ? terrainShadow(vRel, up, up, 0.0, volShare)
                  : 0.0;
  ForestLight stand = forestSample(vRel, up);
  lit *= mix(1.0, stand.sunT, volShare);

  // Strictly shadow-coupled: sunlit vapor curls glow warm silver-gold, shade drops to near-zero
  float sunGate = smoothstep(0.04, 0.42, lit);
  if (sunGate < 0.01)
    discard;

  // Forward-scattering Henyey-Greenstein phase (g = 0.55)
  float cosTheta = dot(view, -sun);
  float g = 0.55;
  float hg = (1.0 - g * g) / max(4.0 * 3.14159265 * pow(max(1.0 + g * g - 2.0 * g * cosTheta, 0.05), 1.5), 1e-4);
  float forwardBoost = clamp(0.55 + hg * 1.15, 0.55, 1.85);

  vec3 skyCol = skyIrradiance(up, up, sun) * max(stand.skyT, 0.25) * 0.36;
  vec3 col = skyCol + sunCol * (0.48 * forwardBoost * lit);

  float alpha = clamp(density * opacity * sunGate * vFade, 0.0, 0.085);
  if (alpha < 0.005)
    discard;
  color = vec4(col, alpha);
}
)GLSL";

class MicroWaterFxRenderer {
  struct RippleGpuInstance {
    V3 rel;
    float maxRadiusM;
    V3 up;
    float ageNorm;
    float strength;
    float hasCrown;
    float isPuddleFilm;
    float phaseSeed;
    float distFade;
    float ringFreq;
    float waterCalm;
    float pad0;
  };
  static_assert(sizeof(RippleGpuInstance) == 64);

  struct DewGpuInstance {
    V3 rel;
    float radiusM;
    V3 up;
    float aspect;
    float distFade;
    float lushness;
    float isFalling;
    float seed;
  };
  static_assert(sizeof(DewGpuInstance) == 48);

  struct MistGpuInstance {
    V3 relBase;
    float heightM;
    V3 up;
    float widthM;
    float opacity;
    float risePhase;
    float windLean;
    float seed;
    float distFade;
    float pad0;
    float pad1;
    float pad2;
  };
  static_assert(sizeof(MistGpuInstance) == 64);

  WaterFxBubbleSim sim;
  std::unique_ptr<Program> rippleProg;
  std::unique_ptr<Program> dewProg;
  std::unique_ptr<Program> mistProg;

  GLuint emptyVao = 0;
  GLuint rippleSsbo = 0, dewSsbo = 0, mistSsbo = 0;
  size_t rippleCap = 0, dewCap = 0, mistCap = 0;

  std::vector<RippleGpuInstance> rippleUpload;
  std::vector<DewGpuInstance> dewUpload;
  std::vector<MistGpuInstance> mistUpload;

  bool active = false;
  bool initialized = false;

  static V3 toV3(Vec3f v) { return {v.x, v.y, v.z}; }
  static Vec3f fromV3(V3 v) { return {v.x, v.y, v.z}; }

  void ensureInit() {
    if (initialized)
      return;
    glCreateVertexArrays(1, &emptyVao);
    glCreateBuffers(1, &rippleSsbo);
    glCreateBuffers(1, &dewSsbo);
    glCreateBuffers(1, &mistSsbo);

    rippleCap = 256;
    dewCap = 512;
    mistCap = 128;
    glNamedBufferData(rippleSsbo, GLsizeiptr(rippleCap * sizeof(RippleGpuInstance)),
                      nullptr, GL_DYNAMIC_DRAW);
    glNamedBufferData(dewSsbo, GLsizeiptr(dewCap * sizeof(DewGpuInstance)),
                      nullptr, GL_DYNAMIC_DRAW);
    glNamedBufferData(mistSsbo, GLsizeiptr(mistCap * sizeof(MistGpuInstance)),
                      nullptr, GL_DYNAMIC_DRAW);

    rippleProg = std::make_unique<Program>(rippleVertexSource.c_str(),
                                           rippleFragmentSource.c_str());
    dewProg = std::make_unique<Program>(dewVertexSource.c_str(),
                                        dewFragmentSource.c_str());
    mistProg = std::make_unique<Program>(mistVertexSource.c_str(),
                                         mistFragmentSource.c_str());
    initialized = true;
  }

public:
  bool enabled = !isEnvDisabled();

  MicroWaterFxRenderer() { sim.planetRadiusM = double(radius); }
  MicroWaterFxRenderer(const MicroWaterFxRenderer &) = delete;
  ~MicroWaterFxRenderer() {
    if (initialized) {
      GLuint bufs[]{rippleSsbo, dewSsbo, mistSsbo};
      glDeleteBuffers(3, bufs);
      glDeleteVertexArrays(1, &emptyVao);
    }
  }

  bool drawing() const {
    return active && (!rippleUpload.empty() || !dewUpload.empty() || !mistUpload.empty());
  }

  size_t rippleCount() const { return rippleUpload.size(); }
  size_t dewCount() const { return dewUpload.size(); }
  size_t mistCount() const { return mistUpload.size(); }
  const WaterFxBubbleSim &simulation() const { return sim; }

  // Fills the leaf ends near the eye that dew may hang from.
  using DewAnchorGather = std::function<void(std::vector<DewAnchorInstance> &)>;

  // `windStrength` must be the strength the foliage shaders bend with, so the
  // beads follow their leaves. `gatherDewAnchors` runs only inside the 6 m
  // bubble; without it there is no dew.
  void prepare(const RenderFrame &frame, double eyeClearanceM,
               const Geography &land,
               const std::function<float(Axis)> &groundFn,
               const std::function<float(Axis)> &waterFn,
               const SeasonState &season, float rainIntensity,
               float waterfallSpray, float windStrength, bool extremeStorm,
               const DewAnchorGather &gatherDewAnchors = {}) {
    active = false;
    rippleUpload.clear();
    dewUpload.clear();
    mistUpload.clear();

    if (!enabled || eyeClearanceM < -0.5)
      return;

    const Axis eyeDir = normalized(frame.eyeD);
    const double eyeAlt = std::sqrt(inner(frame.eyeD, frame.eyeD)) - double(radius);
    const float eyeWaterH = waterFn(eyeDir);
    const double waterClearanceM = eyeAlt - double(eyeWaterH);
    const double effectiveClearance = std::min(eyeClearanceM, waterClearanceM);

    // Strictly zero CPU/GPU work beyond 6.0 m clearance or underwater!
    if (effectiveClearance > kMaxEyeClearanceM || waterClearanceM < -0.05) {
      if (sim.totalActiveCount() > 0)
        sim.clear();
      return;
    }

    ensureInit();

    const float clampedRain = std::clamp(rainIntensity, 0.f, 1.f);
    const float clampedSpray = std::clamp(waterfallSpray, 0.f, 1.f);
    const float weatherCalm =
        1.f - std::clamp(clampedRain * 0.42f + (extremeStorm ? 0.65f : 0.f) +
                             std::max(0.f, windStrength - 1.1f) * 0.28f,
                         0.f, 1.f);
    const float snowpackM = season.climate.snowpackM;
    const V3 sunDir = frame.sun;

    auto probeWaterFx = [&](int face, double uM, double vM) -> WaterFxProbe {
      WaterFxProbe e{};
      double ux = 0.0, uy = 1.0, uz = 0.0;
      unprojectFromCubeMetres(face, uM, vM, double(radius), ux, uy, uz);
      const Axis pDir{ux, uy, uz};
      const V3 pDirF = pDir.render();
      e.groundH = groundFn(pDir);
      e.waterH = waterFn(pDir);

      constexpr double epsM = 0.10;
      double ux2 = 0.0, uy2 = 1.0, uz2 = 0.0, vx2 = 0.0, vy2 = 1.0, vz2 = 0.0;
      unprojectFromCubeMetres(face, uM + epsM, vM, double(radius), ux2, uy2, uz2);
      unprojectFromCubeMetres(face, uM, vM + epsM, double(radius), vx2, vy2, vz2);
      const Axis dU{ux2, uy2, uz2}, dV{vx2, vy2, vz2};
      const Axis pC = pDir * (double(radius) + double(e.groundH));
      const Axis pU = dU * (double(radius) + double(groundFn(dU)));
      const Axis pV = dV * (double(radius) + double(groundFn(dV)));
      V3 n = cross((pU - pC).render(), (pV - pC).render());
      const float l2 = dot(n, n);
      n = l2 > 1e-12f ? n * (1.f / std::sqrt(l2)) : pDirF;
      if (dot(n, pDirF) < 0.f)
        n = n * -1.f;
      e.surfNormal = fromV3(n);

      const float waterClear = e.groundH - e.waterH;
      e.slope = std::clamp(1.f - dot(n, pDirF), 0.f, 1.f);
      const auto gs = land.groundSample(pDir, 0.25f);
      e.moisture = std::clamp(std::max(gs.trait.z, gs.zone.x * 0.72f), 0.f, 1.f);
      e.rainIntensity = clampedRain;
      e.waterfallSpray = clampedSpray;
      e.sunExposure = std::clamp(dot(n, sunDir), 0.f, 1.f);
      e.sunElevation = dot(pDirF, sunDir);
      e.windStrength = windStrength;
      e.extremeStorm = extremeStorm;

      const float biomeClear =
          (waterClear < 0.f && waterClear > -3.5f) ? 0.04f : waterClear;
      e.biome = micro_detail::classifyBiome(
          std::abs(pDirF.z), dot(pDirF, jungleRegion()),
          dot(pDirF, mountainRegion()), std::max(e.groundH, e.waterH), biomeClear,
          gs.zone.x, gs.zone.y, gs.zone.z, gs.cover.z, gs.cover.x,
          e.slope, snowpackM);

      const float depthCalm = 1.f - smoothstep01(1.5f, 3.2f, std::max(0.f, -waterClear));
      e.waterCalm = weatherCalm * (0.45f + 0.55f * depthCalm);
      return e;
    };

    const CubeCellCoord eyeCube = projectToCubeMetres(
        eyeDir.x, eyeDir.y, eyeDir.z, double(radius));
    sim.eyeWorld = {frame.eyeD.x, frame.eyeD.y, frame.eyeD.z};
    sim.windStrength = windStrength;
    sim.dewAnchors.clear();
    if (gatherDewAnchors)
      gatherDewAnchors(sim.dewAnchors);
    const uint32_t buildsBefore = sim.rebuildCount;
    sim.evaluate(eyeCube, eyeClearanceM, waterClearanceM, frame.time,
                 clampedRain, probeWaterFx);
    // OUTCROP_DEW_ANCHOR_STATS logs, per rebuild, how many leaf ends were in
    // reach and how many carry dew.
    static const bool dewStats = std::getenv("OUTCROP_DEW_ANCHOR_STATS") != nullptr;
    if (dewStats && sim.rebuildCount != buildsBefore) {
      size_t ends = 0;
      for (const auto &a : sim.dewAnchors)
        ends += a.tips ? a.tips->size() : 0u;
      std::fprintf(stderr,
                   "dew anchors: %zu instances, %zu leaf ends, %u rows (woodland %u, jungle %u, "
                   "riparian %u, micro %u), %zu beads\n",
                   sim.dewAnchors.size(), ends, sim.dewRowCount, sim.dewRowsBySway[0],
                   sim.dewRowsBySway[1], sim.dewRowsBySway[2], sim.dewRowsBySway[3],
                   sim.dewSources.size());
    }

    if (sim.totalActiveCount() == 0)
      return;

    // Pack ripples (0.05 m - 6.0 m)
    for (const auto &r : sim.activeRipples) {
      const Axis wPos{r.worldPos.x, r.worldPos.y, r.worldPos.z};
      const V3 rel = (wPos - frame.eyeD).render();
      const float dist = std::sqrt(dot(rel, rel));
      const float fade = waterFxDistanceFade(dist, kMinDistM * 0.6f, kMinDistM * 2.0f,
                                             kRippleFadeStartM, kRippleFadeEndM);
      if (fade <= 0.005f || dot(rel, frame.forward) < -(r.maxRadiusM + 0.15f))
        continue;
      rippleUpload.push_back({rel, r.maxRadiusM, toV3(r.surfUp), r.ageNorm,
                              r.strength, r.hasCrown, r.isPuddleFilm, r.phaseSeed,
                              fade, r.ringFreq, r.waterCalm, 0.f});
    }

    // Pack hanging dew-drops & falling drip beads (0.05 m - 4.5 m, near-faded inside 0.30-0.60 m)
    for (const auto &d : sim.activeDews) {
      const Axis wPos{d.worldPos.x, d.worldPos.y, d.worldPos.z};
      const V3 rel = (wPos - frame.eyeD).render();
      const float dist = std::sqrt(dot(rel, rel));
      const float fade = waterFxDistanceFade(dist, kDewNearStartM, kDewNearFullM,
                                             kDewFadeStartM, kDewFadeEndM) *
                         d.anchorFade;
      if (fade <= 0.008f || dot(rel, frame.forward) < 0.05f)
        continue;
      // OUTCROP_DEW_DEBUG_SCALE enlarges every bead about its neck, to check
      // where the beads hang in a capture.
      static const float debugScale = [] {
        const char *v = std::getenv("OUTCROP_DEW_DEBUG_SCALE");
        return v ? std::clamp(float(std::atof(v)), 1.f, 20.f) : 1.f;
      }();
      if (debugScale != 1.f) {
        const float lift = kDewNeckOffset * d.radiusM * d.aspect * (debugScale - 1.f);
        dewUpload.push_back({rel - toV3(d.radialUp) * lift, d.radiusM * debugScale,
                             toV3(d.radialUp), d.aspect, fade, d.lushness, d.canopyGate, d.seed});
        continue;
      }
      dewUpload.push_back({rel, d.radiusM, toV3(d.radialUp), d.aspect,
                           fade, d.lushness, d.canopyGate, d.seed});
    }

    // Pack subtle sun-warmed damp micro-mist wisps (0.25 m - 6.0 m)
    for (const auto &m : sim.activeMists) {
      const Axis wPos{m.worldPos.x, m.worldPos.y, m.worldPos.z};
      const V3 rel = (wPos - frame.eyeD).render();
      const float dist = std::sqrt(dot(rel, rel));
      const float fade = waterFxDistanceFade(dist, kMistNearStartM, kMistNearFullM,
                                             kMistFadeStartM, kMistFadeEndM);
      if (fade <= 0.008f || dot(rel, frame.forward) < -(m.widthM + 0.20f))
        continue;
      mistUpload.push_back({rel, m.heightM, toV3(m.radialUp), m.widthM,
                            m.opacity, m.risePhase, m.windLean, m.seed,
                            fade, 0.f, 0.f, 0.f});
    }

    if (rippleUpload.empty() && dewUpload.empty() && mistUpload.empty())
      return;

    if (!rippleUpload.empty()) {
      if (rippleUpload.size() > rippleCap) {
        rippleCap = std::max<size_t>(rippleUpload.size() + 64, rippleCap * 2);
        glNamedBufferData(rippleSsbo, GLsizeiptr(rippleCap * sizeof(RippleGpuInstance)),
                          nullptr, GL_DYNAMIC_DRAW);
      }
      glNamedBufferSubData(rippleSsbo, 0,
                           GLsizeiptr(rippleUpload.size() * sizeof(RippleGpuInstance)),
                           rippleUpload.data());
    }
    if (!dewUpload.empty()) {
      if (dewUpload.size() > dewCap) {
        dewCap = std::max<size_t>(dewUpload.size() + 128, dewCap * 2);
        glNamedBufferData(dewSsbo, GLsizeiptr(dewCap * sizeof(DewGpuInstance)),
                          nullptr, GL_DYNAMIC_DRAW);
      }
      glNamedBufferSubData(dewSsbo, 0,
                           GLsizeiptr(dewUpload.size() * sizeof(DewGpuInstance)),
                           dewUpload.data());
    }
    if (!mistUpload.empty()) {
      if (mistUpload.size() > mistCap) {
        mistCap = std::max<size_t>(mistUpload.size() + 64, mistCap * 2);
        glNamedBufferData(mistSsbo, GLsizeiptr(mistCap * sizeof(MistGpuInstance)),
                          nullptr, GL_DYNAMIC_DRAW);
      }
      glNamedBufferSubData(mistSsbo, 0,
                           GLsizeiptr(mistUpload.size() * sizeof(MistGpuInstance)),
                           mistUpload.data());
    }

    active = true;
  }

  // Dedicated post-water transparent pass into sceneFbo (0 draw calls when inactive).
  void draw(const RenderFrame &frame, const SurfaceLighting &light) const {
    if (!drawing())
      return;

    const Matrix proj = sceneProjection(frame);
    gbuffer::drawTargets(false);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(sceneDepthFunc(frame));
    glDepthMask(GL_FALSE);
    glDisable(GL_CULL_FACE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    glBindVertexArray(emptyVao);

    // 1) Concentric capillary rain-rings & drip ripples
    if (!rippleUpload.empty()) {
      rippleProg->use();
      light.apply(*rippleProg, 0);
      rippleProg->set("projection", proj);
      rippleProg->set("forwardDir", frame.forward);
      rippleProg->set("rightDir", frame.right);
      rippleProg->set("upDir", frame.up);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, rippleSsbo);
      glDrawArraysInstanced(GL_TRIANGLES, 0, 6, GLsizei(rippleUpload.size()));
    }

    // 2) Hanging gravity-stretched teardrop dew-drops & falling drip beads
    if (!dewUpload.empty()) {
      dewProg->use();
      light.apply(*dewProg, 0);
      dewProg->set("projection", proj);
      dewProg->set("forwardDir", frame.forward);
      dewProg->set("rightDir", frame.right);
      dewProg->set("upDir", frame.up);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, dewSsbo);
      glDrawArraysInstanced(GL_TRIANGLES, 0, 6, GLsizei(dewUpload.size()));
    }

    // 3) Subtle sun-warmed damp micro-mist wisps
    if (!mistUpload.empty()) {
      mistProg->use();
      light.apply(*mistProg, 0);
      mistProg->set("projection", proj);
      mistProg->set("forwardDir", frame.forward);
      mistProg->set("rightDir", frame.right);
      mistProg->set("upDir", frame.up);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, mistSsbo);
      glDrawArraysInstanced(GL_TRIANGLES, 0, 6, GLsizei(mistUpload.size()));
    }

    glBindVertexArray(0);
    glDisable(GL_BLEND);
    glDepthMask(GL_TRUE);
  }
};

#endif // PLANET_MICRO_WATER_FX_CPU_ONLY
} // namespace planet::micro_water_fx
