#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#ifdef PLANET_MICRO_CRITTERS_CPU_ONLY
#ifndef PLANET_MICRO_DETAIL_CPU_ONLY
#define PLANET_MICRO_DETAIL_CPU_ONLY
#endif
#endif

#include "planet_micro_detail.hpp"

// Stage 3: Procedural Micro-Critter Life inside the camera-local 0.05 m - 4.5 m
// micro-world bubble. Zero planet-wide memory, zero Tripo blobs, zero canned
// loops, strictly zero CPU/GPU cost beyond 5.0 m ground/water clearance, and
// +0 extra fragment samplers on existing terrain/foliage shaders.
namespace planet::micro_critters {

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
inline constexpr double kCellSizeM = 0.88;
inline constexpr float kFleeTriggerM = 1.25f;
inline constexpr float kAirFlushTriggerM = 1.40f;
inline constexpr float kStriderFlushTriggerM = 1.20f;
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

inline float critterDistanceFade(float distM, float fadeStartM = kFadeStartM,
                                 float fadeEndM = kFadeEndM) {
  if (!(distM >= 0.f) || !std::isfinite(distM))
    return 0.f;
  if (distM < kMinDistM * 0.6f)
    return 0.f;
  float nearIn = smoothstep01(kMinDistM * 0.6f, kMinDistM * 1.4f, distM);
  if (distM <= fadeStartM)
    return nearIn;
  if (distM >= fadeEndM)
    return 0.f;
  return nearIn * (1.f - smoothstep01(fadeStartM, fadeEndM, distM));
}

enum class CritterKind : uint8_t {
  WaterStrider = 0,
  Butterfly,
  Dragonfly,
  GroundBeetle,
  Ant,
  Skink,
  SunMidge,
  Hoverfly,
  Count
};

inline constexpr int kCritterKindCount = int(CritterKind::Count);
inline constexpr int kArticulatedKindCount = 6; // WaterStrider .. Skink

enum class BehaviorState : uint8_t {
  Active = 0,
  Perched,
  Hovering,
  Darting,
  Fleeing,
  Tucked
};

struct EcologyProbe {
  float groundH = 0.f;
  float waterH = -10.f;
  float waterCalm = 1.f; // 0 = storm/surf, 1 = glassy calm
  float slope = 0.f;
  float moisture = 0.5f;
  float sunExposure = 0.7f;
  BiomeFactors biome{};
  Vec3f surfNormal{0.f, 1.f, 0.f};
};

// Pure-CPU ecological gating predicates (verified directly by unit tests).
inline bool canSpawnWaterStrider(const EcologyProbe &e) {
  const float waterDepth = e.waterH - e.groundH;
  if (waterDepth < 0.012f || waterDepth > 3.4f)
    return false;
  if (e.waterCalm < 0.25f)
    return false;
  if (e.biome.desert > 0.40f || e.biome.snow > 0.35f)
    return false;
  return (e.biome.riparianCoast > 0.04f || e.biome.woodland > 0.08f ||
          e.biome.jungle > 0.08f);
}

inline bool canSpawnDragonfly(const EcologyProbe &e) {
  const float waterClear = e.groundH - e.waterH;
  if (waterClear < -2.6f || waterClear > 4.2f)
    return false;
  if (e.waterCalm < 0.20f || e.biome.desert > 0.35f || e.biome.snow > 0.25f)
    return false;
  return (e.biome.riparianCoast > 0.05f ||
          (std::max(e.biome.woodland, e.biome.jungle) > 0.08f &&
           waterClear < 2.8f));
}

inline bool canSpawnButterfly(const EcologyProbe &e) {
  const float waterClear = e.groundH - e.waterH;
  if (waterClear < -0.45f)
    return false;
  if (e.biome.snow > 0.25f || e.biome.saltPan > 0.20f)
    return false;
  return (e.biome.woodland + e.biome.jungle + e.biome.riparianCoast) > 0.12f;
}

inline bool canSpawnSunMidge(const EcologyProbe &e) {
  const float waterClear = e.groundH - e.waterH;
  if (waterClear < -0.8f || e.biome.snow > 0.35f)
    return false;
  if (e.biome.saltPan > 0.45f)
    return false;
  return (e.biome.woodland + e.biome.jungle + e.biome.riparianCoast) > 0.08f ||
         (e.biome.desert > 0.20f && e.biome.saltPan < 0.15f);
}

inline bool canSpawnGroundBeetle(const EcologyProbe &e) {
  const float waterClear = e.groundH - e.waterH;
  if (waterClear < 0.035f || e.slope > 0.62f || e.biome.snow > 0.35f)
    return false;
  if (e.biome.saltPan > 0.60f)
    return false;
  return (e.biome.woodland + e.biome.jungle + e.biome.riparianCoast +
          e.biome.highlands + e.biome.desert) > 0.08f;
}

inline bool canSpawnAntTrail(const EcologyProbe &e) {
  const float waterClear = e.groundH - e.waterH;
  if (waterClear < 0.05f || e.slope > 0.55f || e.biome.snow > 0.30f)
    return false;
  if (e.biome.saltPan > 0.50f)
    return false;
  return (e.biome.woodland + e.biome.jungle + e.biome.riparianCoast +
          e.biome.desert + e.biome.highlands) > 0.10f;
}

inline bool canSpawnSkink(const EcologyProbe &e) {
  const float waterClear = e.groundH - e.waterH;
  if (waterClear < 0.075f || e.slope > 0.52f || e.biome.snow > 0.25f)
    return false;
  if (e.biome.saltPan > 0.45f)
    return false;
  const float habitat = e.biome.desert * (1.f - 0.85f * e.biome.saltPan) +
                        e.biome.woodland + e.biome.jungle + e.biome.highlands +
                        e.biome.riparianCoast * 0.35f;
  return habitat > 0.12f;
}

struct CritterAgent {
  CritterKind kind = CritterKind::GroundBeetle;
  BehaviorState state = BehaviorState::Active;
  uint32_t idHash = 0;

  int face = 0;
  double uM = 0.0;
  double vM = 0.0;
  double homeUM = 0.0;
  double homeVM = 0.0;
  double targetUM = 0.0;
  double targetVM = 0.0;
  double coverUM = 0.0;
  double coverVM = 0.0;

  float altM = 0.f;       // Planet elevation (metres)
  float aglM = 0.f;       // Height above local ground/water (airborne)
  float targetAglM = 0.f;
  float velU = 0.f;
  float velV = 0.f;
  float velY = 0.f;
  float headingRad = 0.f; // Angle in (uM, vM) plane
  float pitchRad = 0.f;
  float bankRad = 0.f;

  float scale = 1.f;
  float tuckScale = 1.f;  // 1 = exposed, 0 = tucked out of sight under cover
  float animPhase = 0.f;
  float gaitAmp = 0.f;    // Leg/wing/tail amplitude [0..1]
  float stateTimer = 0.f;
  float strokeTimer = 0.f;
  float rippleAge = 0.5f; // Seconds since last water strider power stroke
  float speciesTint = 0.f;
  float biomeDryness = 0.f;
  float trailOffset = 0.f;
  float trailYaw = 0.f;
  float swarmRadius = 0.25f;

  Vec3f surfNormal{0.f, 1.f, 0.f};
  Vec3d worldPos{0.0, 0.0, 0.0};
  Vec3f right{1.f, 0.f, 0.f};
  Vec3f up{0.f, 1.f, 0.f};
  Vec3f forward{0.f, 0.f, 1.f};
};

// Pure-CPU camera-local deterministic micro-critter simulation bubble.
// Usable directly in unit tests with mock height/ecology samplers AND in the
// live planetary renderer with real Geography + ground/water samplers.
class CritterBubbleSim {
public:
  using ProbeFn = std::function<EcologyProbe(int face, double uM, double vM)>;
  using HeightFn = std::function<void(int face, double uM, double vM,
                                      float &groundH, float &waterH,
                                      Vec3f &surfNormal)>;

  double planetRadiusM = 600000.0;
  std::vector<CritterAgent> agents;

  void clear() {
    agents.clear();
    cachedFace = -1;
    cachedBucketX = INT64_MIN;
    cachedBucketZ = INT64_MIN;
  }

  size_t activeCount() const { return agents.size(); }

  // Compute deterministic world orientation & position for an agent.
  void updateTransform(CritterAgent &a) const {
    double ux, uy, uz;
    unprojectFromCubeMetres(a.face, a.uM, a.vM, planetRadiusM, ux, uy, uz);
    const Vec3f radial{float(ux), float(uy), float(uz)};

    // Local cube-face tangent basis aligned to increasing uM and vM.
    double uxU, uyU, uzU, uxV, uyV, uzV;
    unprojectFromCubeMetres(a.face, a.uM + 0.25, a.vM, planetRadiusM, uxU, uyU, uzU);
    unprojectFromCubeMetres(a.face, a.uM, a.vM + 0.25, planetRadiusM, uxV, uyV, uzV);
    Vec3f east = norm3({float(uxU - ux), float(uyU - uy), float(uzU - uz)});
    Vec3f north = norm3(cross3(radial, east));
    east = norm3(cross3(north, radial));

    const bool isGround = (a.kind == CritterKind::GroundBeetle ||
                           a.kind == CritterKind::Ant ||
                           a.kind == CritterKind::Skink);
    Vec3f upAxis = isGround ? norm3(a.surfNormal, radial) : radial;
    if (dot3(upAxis, radial) < 0.f)
      upAxis = upAxis * -1.f;

    const float ch = std::cos(a.headingRad), sh = std::sin(a.headingRad);
    Vec3f fwdFlat = east * ch + north * sh;
    // Project forward onto tangent plane orthogonal to upAxis.
    Vec3f fwd = norm3(fwdFlat - upAxis * dot3(fwdFlat, upAxis), east);

    // Apply pitch & roll bank for airborne butterflies/dragonflies.
    if (a.kind == CritterKind::Butterfly || a.kind == CritterKind::Dragonfly) {
      const float cp = std::cos(a.pitchRad), sp = std::sin(a.pitchRad);
      Vec3f pitchedFwd = norm3(fwd * cp + upAxis * sp, fwd);
      Vec3f pitchedUp = norm3(upAxis * cp - fwd * sp, upAxis);
      Vec3f baseRight = norm3(cross3(pitchedFwd, pitchedUp), east);
      const float cb = std::cos(a.bankRad), sb = std::sin(a.bankRad);
      a.right = norm3(baseRight * cb + pitchedUp * sb, baseRight);
      a.up = norm3(cross3(a.right, pitchedFwd), pitchedUp);
      a.forward = pitchedFwd;
    } else {
      a.right = norm3(cross3(fwd, upAxis), east);
      a.forward = norm3(cross3(upAxis, a.right), fwd);
      a.up = upAxis;
    }

    const double r = planetRadiusM + double(a.altM);
    a.worldPos = {ux * r, uy * r, uz * r};
  }

  void rebuildBubble(const CubeCellCoord &eyeCube, const ProbeFn &probeFn,
                     double simTimeSec) {
    agents.clear();
    const int64_t cx0 = int64_t(std::floor(eyeCube.uM / kCellSizeM));
    const int64_t cz0 = int64_t(std::floor(eyeCube.vM / kCellSizeM));
    // Cover 4.5 m bubble + 0.85 m bucket shift margin = 5.35 m -> ~5 cells each way.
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

        const uint32_t baseH = hashWorldCell(eyeCube.face, cx, cz, 0x73u, 0x9c41f27du);
        const double jU = (double(cx) + 0.14 + 0.72 * double(hashFloat01(baseH, 0u))) * kCellSizeM;
        const double jV = (double(cz) + 0.14 + 0.72 * double(hashFloat01(baseH, 1u))) * kCellSizeM;
        const EcologyProbe eco = probeFn(eyeCube.face, jU, jV);
        const float waterDepth = eco.waterH - eco.groundH;
        const float waterClear = eco.groundH - eco.waterH;

        // 1) Water Striders on calm shallow water & creek pools
        if (canSpawnWaterStrider(eco)) {
          const float uRoll = hashFloat01(baseH, 2u);
          const float prob = (waterDepth < 1.5f ? 0.76f : 0.48f) * eco.waterCalm;
          if (uRoll < prob) {
            const int count = (waterDepth < 1.1f && hashFloat01(baseH, 3u) < 0.48f) ? 2 : 1;
            for (int si = 0; si < count; ++si) {
              const uint32_t h = hashWorldCell(eyeCube.face, cx, cz, uint32_t(10 + si), 0x3b71a911u);
              CritterAgent a{};
              a.kind = CritterKind::WaterStrider;
              a.state = BehaviorState::Active;
              a.idHash = h;
              a.face = eyeCube.face;
              const double offU = (double(hashFloat01(h, 0u)) - 0.5) * 0.48;
              const double offV = (double(hashFloat01(h, 1u)) - 0.5) * 0.48;
              a.uM = a.homeUM = jU + offU;
              a.vM = a.homeVM = jV + offV;
              const EcologyProbe sub = (si == 0) ? eco : probeFn(eyeCube.face, a.uM, a.vM);
              if (!canSpawnWaterStrider(sub))
                continue;
              a.altM = sub.waterH + 0.0045f;
              a.headingRad = hashFloat01(h, 2u) * kTwoPi;
              a.scale = 1.05f + 0.42f * hashFloat01(h, 3u);
              a.speciesTint = hashFloat01(h, 4u);
              a.strokeTimer = 0.15f + 0.75f * hashFloat01(h, 5u);
              a.rippleAge = std::fmod(float(simTimeSec * 0.85) + hashFloat01(h, 6u) * 0.75f, 0.82f);
              a.animPhase = float(simTimeSec * 2.5) + hashFloat01(h, 7u) * kTwoPi;
              a.gaitAmp = 0.55f + 0.45f * std::exp(-a.rippleAge * 3.5f);
              a.surfNormal = {0.f, 1.f, 0.f};
              updateTransform(a);
              agents.push_back(a);
            }
          }
        }

        // 2) Iridescent Dragonflies near reeds, calm shallows & woodland/jungle creeks
        if (canSpawnDragonfly(eco)) {
          const uint32_t h = hashWorldCell(eyeCube.face, cx, cz, 20u, 0x41a82e95u);
          if (hashFloat01(h, 0u) < 0.22f) {
            CritterAgent a{};
            a.kind = CritterKind::Dragonfly;
            a.idHash = h;
            a.face = eyeCube.face;
            a.uM = a.homeUM = jU;
            a.vM = a.homeVM = jV;
            const float baseSurf = std::max(eco.groundH, eco.waterH);
            const float agl = 0.16f + 0.56f * hashFloat01(h, 1u);
            a.aglM = a.targetAglM = agl;
            a.altM = baseSurf + agl;
            a.headingRad = hashFloat01(h, 2u) * kTwoPi;
            a.scale = 0.92f + 0.34f * hashFloat01(h, 3u);
            a.speciesTint = hashFloat01(h, 4u);
            a.state = (hashFloat01(h, 5u) < 0.65f) ? BehaviorState::Hovering : BehaviorState::Darting;
            a.stateTimer = 0.45f + 1.45f * hashFloat01(h, 6u);
            a.targetUM = a.homeUM + (double(hashFloat01(h, 7u)) - 0.5) * 1.4;
            a.targetVM = a.homeVM + (double(hashFloat01(h, 8u)) - 0.5) * 1.4;
            a.animPhase = float(simTimeSec * 32.0) + hashFloat01(h, 9u) * kTwoPi;
            a.gaitAmp = 1.0f;
            updateTransform(a);
            agents.push_back(a);
          }
        }

        // 3) Butterflies fluttering & perching in woodland, jungle & riparian clearings
        if (canSpawnButterfly(eco)) {
          const uint32_t h = hashWorldCell(eyeCube.face, cx, cz, 30u, 0x62f14c3bu);
          const float prob = 0.17f + 0.12f * std::max(eco.biome.woodland, eco.biome.jungle);
          if (hashFloat01(h, 0u) < prob) {
            CritterAgent a{};
            a.kind = CritterKind::Butterfly;
            a.idHash = h;
            a.face = eyeCube.face;
            a.homeUM = jU;
            a.homeVM = jV;
            const float tPhase = float(simTimeSec) + hashFloat01(h, 1u) * 31.4f;
            const float orbitR = 0.22f + 0.36f * hashFloat01(h, 2u);
            a.uM = a.homeUM + double(std::sin(tPhase * 0.72f) * orbitR);
            a.vM = a.homeVM + double(std::sin(tPhase * 1.44f) * orbitR * 0.62f);
            const float baseSurf = std::max(eco.groundH, eco.waterH);
            const bool perched = hashFloat01(h, 3u) < 0.22f && waterClear > 0.08f;
            a.state = perched ? BehaviorState::Perched : BehaviorState::Active;
            a.aglM = perched ? (0.12f + 0.26f * hashFloat01(h, 4u))
                             : (0.28f + 0.85f * hashFloat01(h, 4u) + 0.06f * std::sin(tPhase * 3.2f));
            a.targetAglM = a.aglM;
            a.altM = baseSurf + a.aglM;
            a.headingRad = std::atan2(std::cos(tPhase * 1.44f) * 1.44f * 0.62f,
                                      std::cos(tPhase * 0.72f) * 0.72f);
            a.scale = 0.90f + 0.36f * hashFloat01(h, 5u);
            // Bias butterfly species by biome: jungle -> morpho/amber, woodland -> monarch/brimstone
            float rawTint = hashFloat01(h, 6u);
            if (eco.biome.jungle > 0.35f && rawTint > 0.45f)
              a.speciesTint = 0.55f + 0.22f * hashFloat01(h, 10u); // Morpho iridescent teal-cobalt
            else
              a.speciesTint = rawTint;
            a.stateTimer = 0.9f + 2.2f * hashFloat01(h, 7u);
            a.animPhase = float(simTimeSec * (perched ? 1.8 : 7.8)) + hashFloat01(h, 8u) * kTwoPi;
            a.gaitAmp = perched ? 0.38f : 1.0f;
            a.bankRad = perched ? 0.0f : 0.22f * std::sin(tPhase * 1.44f);
            updateTransform(a);
            agents.push_back(a);
          }
        }

        // 4) Sun-Patch Midge / Pollen Swirls & Tiny Hoverflies (0.3 m - 2.4 m)
        if (canSpawnSunMidge(eco)) {
          const uint32_t h = hashWorldCell(eyeCube.face, cx, cz, 40u, 0x8a2c7d19u);
          const float desertTrim = (eco.biome.desert > 0.35f && eco.biome.woodland < 0.1f &&
                                    eco.biome.jungle < 0.1f && eco.biome.riparianCoast < 0.1f)
                                       ? 0.20f
                                       : 1.0f;
          if (hashFloat01(h, 0u) < 0.48f * desertTrim) {
            const float baseSurf = std::max(eco.groundH, eco.waterH);
            const float anchorAgl = 0.34f + 1.55f * hashFloat01(h, 1u);
            const int swarmN = 5 + int(hashFloat01(h, 2u) * 4.99f);
            for (int mi = 0; mi < swarmN; ++mi) {
              const uint32_t mh = hashWorldCell(eyeCube.face, cx, cz, uint32_t(100 + mi), 0x1e9b5c43u);
              CritterAgent a{};
              a.kind = (mi == 0 && hashFloat01(mh, 0u) < 0.65f && desertTrim > 0.5f)
                           ? CritterKind::Hoverfly
                           : CritterKind::SunMidge;
              a.state = (a.kind == CritterKind::Hoverfly) ? BehaviorState::Hovering : BehaviorState::Active;
              a.idHash = mh;
              a.face = eyeCube.face;
              a.homeUM = jU;
              a.homeVM = jV;
              a.swarmRadius = 0.16f + 0.34f * hashFloat01(mh, 1u);
              const float ph = float(simTimeSec * (0.9 + 0.8 * hashFloat01(mh, 2u))) +
                               hashFloat01(mh, 3u) * kTwoPi;
              const float phi2 = ph * 1.6180339f + hashFloat01(mh, 4u) * kTwoPi;
              a.uM = a.homeUM + double(std::cos(ph) * a.swarmRadius);
              a.vM = a.homeVM + double(std::sin(phi2) * a.swarmRadius);
              a.aglM = std::clamp(anchorAgl + 0.22f * std::sin(ph * 0.73f + phi2 * 0.5f),
                                  0.22f, 2.55f);
              a.targetAglM = a.aglM;
              a.altM = baseSurf + a.aglM;
              a.headingRad = ph;
              a.scale = (a.kind == CritterKind::Hoverfly)
                            ? (0.95f + 0.30f * hashFloat01(mh, 5u))
                            : (0.72f + 0.62f * hashFloat01(mh, 5u));
              a.speciesTint = hashFloat01(mh, 6u);
              a.animPhase = ph;
              a.stateTimer = 0.6f + 1.6f * hashFloat01(mh, 7u);
              a.gaitAmp = 1.0f;
              updateTransform(a);
              agents.push_back(a);
            }
          }
        }

        // 5) Ground Beetles (surface-conforming + dart to cover when approached)
        if (canSpawnGroundBeetle(eco)) {
          const uint32_t h = hashWorldCell(eyeCube.face, cx, cz, 50u, 0x5d19b307u);
          const float prob = 0.34f + 0.16f * std::max(eco.biome.woodland, eco.biome.jungle);
          if (hashFloat01(h, 0u) < prob) {
            CritterAgent a{};
            a.kind = CritterKind::GroundBeetle;
            a.state = BehaviorState::Active;
            a.idHash = h;
            a.face = eyeCube.face;
            a.uM = a.homeUM = jU + (double(hashFloat01(h, 1u)) - 0.5) * 0.65;
            a.vM = a.homeVM = jV + (double(hashFloat01(h, 2u)) - 0.5) * 0.65;
            const EcologyProbe sub = probeFn(eyeCube.face, a.uM, a.vM);
            if (canSpawnGroundBeetle(sub)) {
              a.altM = sub.groundH + 0.0005f;
              a.surfNormal = sub.surfNormal;
              a.headingRad = hashFloat01(h, 3u) * kTwoPi;
              // Deterministic nearest stone/bark/grass cover anchor 0.42-0.75 m away.
              const float covAng = hashFloat01(h, 4u) * kTwoPi;
              const double covR = 0.42 + 0.34 * double(hashFloat01(h, 5u));
              a.coverUM = a.homeUM + std::cos(double(covAng)) * covR;
              a.coverVM = a.homeVM + std::sin(double(covAng)) * covR;
              a.scale = 0.88f + 0.42f * hashFloat01(h, 6u);
              a.speciesTint = hashFloat01(h, 7u);
              a.biomeDryness = std::clamp(sub.biome.desert, 0.f, 1.f);
              a.animPhase = float(simTimeSec * 8.0) + hashFloat01(h, 8u) * kTwoPi;
              a.gaitAmp = 0.85f;
              a.stateTimer = 0.5f + 1.8f * hashFloat01(h, 9u);
              updateTransform(a);
              agents.push_back(a);
            }
          }
        }

        // 6) Coherent Ant Trails (5-7 ants marching nose-to-tail along a curve)
        if (canSpawnAntTrail(eco)) {
          const uint32_t h = hashWorldCell(eyeCube.face, cx, cz, 60u, 0x2f8e41a5u);
          if (hashFloat01(h, 0u) < 0.20f) {
            const float trailYaw = hashFloat01(h, 1u) * kTwoPi;
            const double cosT = std::cos(double(trailYaw));
            const double sinT = std::sin(double(trailYaw));
            const int antN = 5 + int(hashFloat01(h, 2u) * 2.99f);
            for (int ai = 0; ai < antN; ++ai) {
              const uint32_t ah = hashWorldCell(eyeCube.face, cx, cz, uint32_t(200 + ai), 0x7a4d2c91u);
              CritterAgent a{};
              a.kind = CritterKind::Ant;
              a.state = BehaviorState::Active;
              a.idHash = ah;
              a.face = eyeCube.face;
              a.homeUM = jU;
              a.homeVM = jV;
              a.trailYaw = trailYaw;
              const float spacing = 0.048f;
              a.trailOffset = (float(ai) - 0.5f * float(antN - 1)) * spacing +
                              std::fmod(float(simTimeSec) * 0.032f, 0.48f) - 0.24f;
              const float wave = 0.038f * std::sin(a.trailOffset * 8.5f + hashFloat01(h, 3u) * kTwoPi);
              a.uM = jU + cosT * double(a.trailOffset) - sinT * double(wave);
              a.vM = jV + sinT * double(a.trailOffset) + cosT * double(wave);
              const EcologyProbe sub = probeFn(eyeCube.face, a.uM, a.vM);
              if (!canSpawnAntTrail(sub))
                continue;
              a.altM = sub.groundH + 0.0003f;
              a.surfNormal = sub.surfNormal;
              const float dWave = 0.038f * 8.5f * std::cos(a.trailOffset * 8.5f + hashFloat01(h, 3u) * kTwoPi);
              a.headingRad = trailYaw + std::atan2(dWave, 1.0f);
              a.scale = 0.88f + 0.30f * hashFloat01(ah, 0u);
              a.speciesTint = hashFloat01(ah, 1u);
              a.biomeDryness = std::clamp(sub.biome.desert, 0.f, 1.f);
              a.animPhase = float(simTimeSec * 14.0) + float(ai) * 1.15f;
              a.gaitAmp = 1.0f;
              updateTransform(a);
              agents.push_back(a);
            }
          }
        }

        // 7) Tiny Skinks / Lizards (desert sand/rocks, woodland floor, jungle moss)
        if (canSpawnSkink(eco)) {
          const uint32_t h = hashWorldCell(eyeCube.face, cx, cz, 70u, 0x91e46b2du);
          const float prob = 0.16f + 0.20f * eco.biome.desert * (1.f - 0.8f * eco.biome.saltPan);
          if (hashFloat01(h, 0u) < prob) {
            CritterAgent a{};
            a.kind = CritterKind::Skink;
            a.state = BehaviorState::Active;
            a.idHash = h;
            a.face = eyeCube.face;
            a.uM = a.homeUM = jU + (double(hashFloat01(h, 1u)) - 0.5) * 0.50;
            a.vM = a.homeVM = jV + (double(hashFloat01(h, 2u)) - 0.5) * 0.50;
            const EcologyProbe sub = probeFn(eyeCube.face, a.uM, a.vM);
            if (canSpawnSkink(sub)) {
              a.altM = sub.groundH + 0.0008f;
              a.surfNormal = sub.surfNormal;
              a.headingRad = hashFloat01(h, 3u) * kTwoPi;
              const float covAng = hashFloat01(h, 4u) * kTwoPi;
              const double covR = 0.52 + 0.42 * double(hashFloat01(h, 5u));
              a.coverUM = a.homeUM + std::cos(double(covAng)) * covR;
              a.coverVM = a.homeVM + std::sin(double(covAng)) * covR;
              a.scale = 0.88f + 0.34f * hashFloat01(h, 6u);
              a.speciesTint = hashFloat01(h, 7u);
              a.biomeDryness = std::clamp(sub.biome.desert, 0.f, 1.f);
              a.animPhase = float(simTimeSec * 4.5) + hashFloat01(h, 8u) * kTwoPi;
              a.gaitAmp = 0.45f;
              a.stateTimer = 0.8f + 2.0f * hashFloat01(h, 9u);
              updateTransform(a);
              agents.push_back(a);
            }
          }
        }
      }
    }
  }

  // Step the camera-local bubble. Strictly zero work above kMaxEyeClearanceM!
  void step(const CubeCellCoord &eyeCube, double eyeClearanceM,
            double waterClearanceM, float dt, double simTimeSec,
            const ProbeFn &probeFn, const HeightFn &heightFn) {
    // Hard vista/underwater gate: strictly zero active instances beyond 5.0 m!
    const double effectiveClearance = std::min(eyeClearanceM, waterClearanceM);
    if (!std::isfinite(eyeClearanceM) || !std::isfinite(waterClearanceM) ||
        effectiveClearance > kMaxEyeClearanceM || eyeClearanceM < -0.5 ||
        waterClearanceM < -0.05) {
      if (!agents.empty())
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
      rebuildBubble(eyeCube, probeFn, simTimeSec);
    }

    const float stepDt = std::clamp(std::isfinite(dt) ? dt : 0.f, 0.f, 0.05f);
    if (stepDt <= 0.f)
      return;

    for (auto &a : agents) {
      const float dxObs = float(a.uM - eyeCube.uM);
      const float dzObs = float(a.vM - eyeCube.vM);
      const float horizDist = std::hypot(dxObs, dzObs);
      const float obsDist3D = std::hypot(horizDist, float(std::max(0.0, eyeClearanceM - double(a.aglM))));

      switch (a.kind) {
        case CritterKind::WaterStrider: {
          a.strokeTimer -= stepDt;
          a.rippleAge += stepDt;
          // Proximity burst away from approaching observer
          if (obsDist3D < kStriderFlushTriggerM && a.strokeTimer > 0.12f) {
            a.strokeTimer = 0.f;
            if (horizDist > 1e-4f)
              a.headingRad = std::atan2(dzObs, dxObs) + (hashFloat01(a.idHash, 21u) - 0.5f) * 0.55f;
          }
          if (a.strokeTimer <= 0.f) {
            // Intermittent power stroke impulse followed by viscous coasting
            const float burst = (obsDist3D < kStriderFlushTriggerM) ? 0.54f : (0.28f + 0.18f * hashFloat01(a.idHash, uint32_t(simTimeSec * 3.0)));
            const float turn = (hashFloat01(a.idHash, uint32_t(simTimeSec * 5.0) + 7u) - 0.5f) * 0.95f;
            // Gentle tether back toward home calm pool if drifted > 0.9 m
            const double hdu = a.homeUM - a.uM;
            const double hdv = a.homeVM - a.vM;
            if (hdu * hdu + hdv * hdv > 0.85 * 0.85 && obsDist3D >= kStriderFlushTriggerM)
              a.headingRad = float(std::atan2(hdv, hdu)) + turn * 0.35f;
            else
              a.headingRad += turn;
            a.velU = std::cos(a.headingRad) * burst;
            a.velV = std::sin(a.headingRad) * burst;
            a.strokeTimer = (obsDist3D < kStriderFlushTriggerM)
                                ? 0.32f
                                : (0.68f + 0.72f * hashFloat01(a.idHash, uint32_t(simTimeSec * 2.0) + 13u));
            a.rippleAge = 0.f;
          }
          const float drag = std::exp(-3.4f * stepDt);
          a.velU *= drag;
          a.velV *= drag;
          const double nextU = a.uM + double(a.velU * stepDt);
          const double nextV = a.vM + double(a.velV * stepDt);
          float gH = 0.f, wH = 0.f;
          Vec3f nrm{0.f, 1.f, 0.f};
          heightFn(a.face, nextU, nextV, gH, wH, nrm);
          const float depth = wH - gH;
          if (depth >= 0.012f && depth <= 3.4f) {
            a.uM = nextU;
            a.vM = nextV;
            a.altM = wH + 0.0045f;
          } else {
            // Bounce smoothly back into calm shallow band
            a.headingRad += kPi * 0.82f;
            a.velU = -a.velU * 0.45f;
            a.velV = -a.velV * 0.45f;
          }
          a.animPhase += stepDt * (4.5f + 16.0f * std::hypot(a.velU, a.velV));
          a.gaitAmp = std::clamp(0.25f + 0.75f * std::exp(-a.rippleAge * 4.2f), 0.15f, 1.0f);
          break;
        }

        case CritterKind::Butterfly: {
          a.stateTimer -= stepDt;
          if (a.state == BehaviorState::Perched) {
            // Flush gently upward when camera approaches close!
            if (obsDist3D < kAirFlushTriggerM || a.stateTimer <= 0.f) {
              a.state = BehaviorState::Active;
              a.stateTimer = 2.4f + 2.2f * hashFloat01(a.idHash, 31u);
              a.targetAglM = 0.55f + 0.65f * hashFloat01(a.idHash, 32u);
              if (horizDist > 1e-4f)
                a.headingRad = std::atan2(dzObs, dxObs);
              a.velY = 0.38f;
            }
            a.animPhase += stepDt * 1.9f;
            a.gaitAmp = 0.35f;
            a.bankRad *= std::exp(-5.f * stepDt);
          } else {
            const float flapFreq = 7.2f + 2.2f * hashFloat01(a.idHash, 33u);
            a.animPhase += stepDt * flapFreq * kTwoPi;
            a.gaitAmp = 1.0f;
            // Erratic buoyant flutter curve with vertical lift coupled to wing downstroke
            const float wander = std::sin(float(simTimeSec) * 1.35f + hashFloat01(a.idHash, 34u) * kTwoPi) * 1.85f +
                                 std::cos(float(simTimeSec) * 2.65f + hashFloat01(a.idHash, 35u) * kTwoPi) * 1.15f;
            a.headingRad += wander * stepDt;
            const double hdu = a.homeUM - a.uM;
            const double hdv = a.homeVM - a.vM;
            if (hdu * hdu + hdv * hdv > 1.25 * 1.25) {
              const float homeAng = float(std::atan2(hdv, hdu));
              float diff = std::remainder(homeAng - a.headingRad, kTwoPi);
              a.headingRad += diff * std::min(1.f, stepDt * 2.5f);
            }
            const float speed = (obsDist3D < kAirFlushTriggerM) ? 0.72f : 0.42f;
            a.velU = std::cos(a.headingRad) * speed;
            a.velV = std::sin(a.headingRad) * speed;
            a.uM += double(a.velU * stepDt);
            a.vM += double(a.velV * stepDt);

            const float downstrokeLift = 0.14f * std::sin(a.animPhase);
            a.aglM = std::clamp(a.aglM + (a.targetAglM - a.aglM) * std::min(1.f, stepDt * 1.6f) +
                                    (downstrokeLift + a.velY) * stepDt,
                                0.14f, 1.95f);
            a.velY *= std::exp(-2.8f * stepDt);
            a.bankRad = std::clamp(wander * 0.14f, -0.42f, 0.42f);
            a.pitchRad = std::clamp(downstrokeLift * 1.1f, -0.25f, 0.25f);

            float gH = 0.f, wH = 0.f;
            Vec3f nrm{0.f, 1.f, 0.f};
            heightFn(a.face, a.uM, a.vM, gH, wH, nrm);
            a.altM = std::max(gH, wH) + a.aglM;

            if (a.stateTimer <= 0.f && obsDist3D > 1.8f && gH - wH > 0.08f) {
              a.state = BehaviorState::Perched;
              a.stateTimer = 1.6f + 2.2f * hashFloat01(a.idHash, 36u);
              a.aglM = std::min(a.aglM, 0.26f);
              a.altM = gH + a.aglM;
            }
          }
          break;
        }

        case CritterKind::Dragonfly: {
          a.stateTimer -= stepDt;
          a.animPhase += stepDt * 34.0f * kTwoPi;
          if (obsDist3D < kAirFlushTriggerM && a.state != BehaviorState::Darting) {
            a.state = BehaviorState::Darting;
            a.stateTimer = 0.42f;
            const float away = (horizDist > 1e-4f) ? std::atan2(dzObs, dxObs) : a.headingRad;
            a.targetUM = a.uM + std::cos(double(away)) * 1.15;
            a.targetVM = a.vM + std::sin(double(away)) * 1.15;
            a.targetAglM = std::clamp(a.aglM + 0.28f, 0.35f, 1.65f);
          }
          if (a.state == BehaviorState::Hovering) {
            // Crisp dead-still hover with tiny tremor
            a.velU *= std::exp(-12.f * stepDt);
            a.velV *= std::exp(-12.f * stepDt);
            a.gaitAmp = 1.0f;
            a.bankRad *= std::exp(-8.f * stepDt);
            a.pitchRad *= std::exp(-8.f * stepDt);
            if (a.stateTimer <= 0.f) {
              a.state = BehaviorState::Darting;
              a.stateTimer = 0.30f + 0.28f * hashFloat01(a.idHash, uint32_t(simTimeSec * 4.0) + 1u);
              const float ang = hashFloat01(a.idHash, uint32_t(simTimeSec * 4.0) + 2u) * kTwoPi;
              const double rad = 0.45 + 0.75 * double(hashFloat01(a.idHash, uint32_t(simTimeSec * 4.0) + 3u));
              a.targetUM = a.homeUM + std::cos(double(ang)) * rad;
              a.targetVM = a.homeVM + std::sin(double(ang)) * rad;
              a.targetAglM = 0.25f + 0.85f * hashFloat01(a.idHash, uint32_t(simTimeSec * 4.0) + 4u);
            }
          } else {
            // Swift linear dart to target then abrupt hover brake
            const double du = a.targetUM - a.uM;
            const double dv = a.targetVM - a.vM;
            const double dist = std::hypot(du, dv);
            if (dist < 0.06 || a.stateTimer <= 0.f) {
              a.state = BehaviorState::Hovering;
              a.stateTimer = 0.95f + 1.45f * hashFloat01(a.idHash, uint32_t(simTimeSec * 3.0) + 9u);
            } else {
              const float dartSpeed = 1.65f;
              const float ux = float(du / dist), uz = float(dv / dist);
              a.velU = ux * dartSpeed;
              a.velV = uz * dartSpeed;
              a.uM += double(a.velU * stepDt);
              a.vM += double(a.velV * stepDt);
              a.headingRad = std::atan2(uz, ux);
              a.aglM += (a.targetAglM - a.aglM) * std::min(1.f, stepDt * 6.f);
              a.pitchRad = -0.10f;
              a.bankRad = 0.14f * std::sin(float(simTimeSec) * 8.f);
              float gH = 0.f, wH = 0.f;
              Vec3f nrm{0.f, 1.f, 0.f};
              heightFn(a.face, a.uM, a.vM, gH, wH, nrm);
              a.altM = std::max(gH, wH) + a.aglM;
            }
          }
          break;
        }

        case CritterKind::SunMidge:
        case CritterKind::Hoverfly: {
          if (a.kind == CritterKind::Hoverfly) {
            a.stateTimer -= stepDt;
            a.animPhase += stepDt * 42.0f;
            if (a.stateTimer <= 0.f) {
              // Quick 14 cm snap to new sunbeam hover spot
              const float ang = hashFloat01(a.idHash, uint32_t(simTimeSec * 5.0) + 3u) * kTwoPi;
              const float r = a.swarmRadius * (0.4f + 0.6f * hashFloat01(a.idHash, uint32_t(simTimeSec * 5.0) + 4u));
              a.targetUM = a.homeUM + std::cos(double(ang)) * double(r);
              a.targetVM = a.homeVM + std::sin(double(ang)) * double(r);
              a.stateTimer = 0.85f + 1.35f * hashFloat01(a.idHash, uint32_t(simTimeSec * 5.0) + 5u);
            }
            a.uM += (a.targetUM - a.uM) * double(std::min(1.f, stepDt * 8.5f));
            a.vM += (a.targetVM - a.vM) * double(std::min(1.f, stepDt * 8.5f));
            a.altM += 0.015f * std::sin(float(simTimeSec) * 6.0f + a.speciesTint * kTwoPi) * stepDt;
          } else {
            // Coherent curl-like 3D orbital micro-swarm motion
            const float freq = 0.95f + 0.75f * hashFloat01(a.idHash, 2u);
            a.animPhase += stepDt * freq;
            const float phi2 = a.animPhase * 1.6180339f + hashFloat01(a.idHash, 4u) * kTwoPi;
            a.uM = a.homeUM + double(std::cos(a.animPhase) * a.swarmRadius);
            a.vM = a.homeVM + double(std::sin(phi2) * a.swarmRadius);
            float gH = 0.f, wH = 0.f;
            Vec3f nrm{0.f, 1.f, 0.f};
            heightFn(a.face, a.homeUM, a.homeVM, gH, wH, nrm);
            const float vertOff = 0.22f * std::sin(a.animPhase * 0.73f + phi2 * 0.5f);
            a.aglM = std::clamp(a.targetAglM + vertOff, 0.22f, 2.55f);
            a.altM = std::max(gH, wH) + a.aglM;
          }
          break;
        }

        case CritterKind::GroundBeetle:
        case CritterKind::Skink: {
          const bool isSkink = (a.kind == CritterKind::Skink);
          const float fleeSpeed = isSkink ? 0.92f : 0.48f;
          const float roamSpeed = isSkink ? 0.24f : 0.11f;

          // Proximity reaction: dart swiftly toward nearest cover and tuck out of sight!
          if (a.state != BehaviorState::Fleeing && a.state != BehaviorState::Tucked &&
              obsDist3D < kFleeTriggerM) {
            a.state = BehaviorState::Fleeing;
            // Pick deterministic cover biased away from camera so critter never runs toward player.
            const double cdu = a.coverUM - a.uM;
            const double cdv = a.coverVM - a.vM;
            if (cdu * double(dxObs) + cdv * double(dzObs) < 0.0 && horizDist > 1e-4f) {
              const double awayU = double(dxObs / horizDist);
              const double awayV = double(dzObs / horizDist);
              const double covR = isSkink ? 0.68 : 0.52;
              a.coverUM = a.uM + awayU * covR;
              a.coverVM = a.vM + awayV * covR;
            }
          }

          if (a.state == BehaviorState::Tucked) {
            a.tuckScale = std::max(0.f, a.tuckScale - stepDt * 5.0f);
            a.gaitAmp = 0.f;
            // Re-emerge gently once observer steps well clear (> 2.2 m)
            if (obsDist3D > 2.2f) {
              a.stateTimer -= stepDt;
              if (a.stateTimer <= 0.f) {
                a.state = BehaviorState::Active;
                a.stateTimer = 1.2f;
              }
            }
          } else if (a.state == BehaviorState::Fleeing) {
            const double du = a.coverUM - a.uM;
            const double dv = a.coverVM - a.vM;
            const double distCov = std::hypot(du, dv);
            if (distCov < 0.055) {
              a.state = BehaviorState::Tucked;
              a.stateTimer = 2.5f;
              a.gaitAmp = 0.f;
            } else {
              const float ux = float(du / distCov), uz = float(dv / distCov);
              const double nextU = a.uM + double(ux * fleeSpeed * stepDt);
              const double nextV = a.vM + double(uz * fleeSpeed * stepDt);
              float gH = 0.f, wH = 0.f;
              Vec3f nrm{0.f, 1.f, 0.f};
              heightFn(a.face, nextU, nextV, gH, wH, nrm);
              if (gH - wH > 0.03f) {
                a.uM = nextU;
                a.vM = nextV;
                a.altM = gH + (isSkink ? 0.0008f : 0.0005f);
                a.surfNormal = nrm;
                a.headingRad = std::atan2(uz, ux);
              } else {
                a.state = BehaviorState::Tucked;
                a.stateTimer = 2.5f;
              }
              a.animPhase += stepDt * (isSkink ? 24.0f : 28.0f);
              a.gaitAmp = 1.0f;
              // Begin smoothly tucking as critter slides under cover edge
              if (distCov < 0.16)
                a.tuckScale = std::clamp(float(distCov / 0.16), 0.f, 1.f);
            }
          } else {
            // Calm foraging / basking / short scuttle bursts
            a.tuckScale = std::min(1.f, a.tuckScale + stepDt * 2.5f);
            a.stateTimer -= stepDt;
            const bool moving = (a.stateTimer > 0.45f);
            if (a.stateTimer <= 0.f) {
              a.stateTimer = 0.85f + 1.85f * hashFloat01(a.idHash, uint32_t(simTimeSec * 2.0) + 5u);
              a.headingRad += (hashFloat01(a.idHash, uint32_t(simTimeSec * 2.0) + 6u) - 0.5f) * 1.4f;
              const double hdu = a.homeUM - a.uM;
              const double hdv = a.homeVM - a.vM;
              if (hdu * hdu + hdv * hdv > 0.55 * 0.55)
                a.headingRad = float(std::atan2(hdv, hdu));
            }
            if (moving) {
              const double nextU = a.uM + std::cos(double(a.headingRad)) * double(roamSpeed * stepDt);
              const double nextV = a.vM + std::sin(double(a.headingRad)) * double(roamSpeed * stepDt);
              float gH = 0.f, wH = 0.f;
              Vec3f nrm{0.f, 1.f, 0.f};
              heightFn(a.face, nextU, nextV, gH, wH, nrm);
              if (gH - wH > 0.04f) {
                a.uM = nextU;
                a.vM = nextV;
                a.altM = gH + (isSkink ? 0.0008f : 0.0005f);
                a.surfNormal = nrm;
              } else {
                a.headingRad += kPi * 0.75f;
              }
              a.animPhase += stepDt * (isSkink ? 10.5f : 12.5f);
              a.gaitAmp = 0.75f;
            } else {
              a.gaitAmp *= std::exp(-8.f * stepDt);
            }
          }
          break;
        }

        case CritterKind::Ant: {
          // March smoothly along deterministic sinusoidal trail
          a.trailOffset += stepDt * 0.036f;
          if (a.trailOffset > 0.28f)
            a.trailOffset -= 0.56f;
          const double cosT = std::cos(double(a.trailYaw));
          const double sinT = std::sin(double(a.trailYaw));
          const float phaseOff = hashFloat01(a.idHash, 3u) * kTwoPi;
          const float wave = 0.038f * std::sin(a.trailOffset * 8.5f + phaseOff);
          const double nextU = a.homeUM + cosT * double(a.trailOffset) - sinT * double(wave);
          const double nextV = a.homeVM + sinT * double(a.trailOffset) + cosT * double(wave);
          float gH = 0.f, wH = 0.f;
          Vec3f nrm{0.f, 1.f, 0.f};
          heightFn(a.face, nextU, nextV, gH, wH, nrm);
          if (gH - wH > 0.035f) {
            a.uM = nextU;
            a.vM = nextV;
            a.altM = gH + 0.0003f;
            a.surfNormal = nrm;
          }
          const float dWave = 0.038f * 8.5f * std::cos(a.trailOffset * 8.5f + phaseOff);
          a.headingRad = a.trailYaw + std::atan2(dWave, 1.0f);
          a.animPhase += stepDt * 16.0f;
          a.gaitAmp = 1.0f;
          break;
        }

        default:
          break;
      }

      updateTransform(a);
    }
  }

private:
  int cachedFace = -1;
  int64_t cachedBucketX = INT64_MIN;
  int64_t cachedBucketZ = INT64_MIN;
};

#ifndef PLANET_MICRO_CRITTERS_CPU_ONLY

// =============================================================================
// Procedural Articulated Micro-Critter Meshes, Shaders & GPU Renderer
// =============================================================================

struct CritterVertex {
  V3 pos;
  V3 normal;
  V3 uvMat;   // u, v, partMatId
  float ax, ay, az, aw; // side/spineT, flexWeight, group, ao
};
static_assert(sizeof(CritterVertex) == 52);

struct CritterGpuInstance {
  V3 rel;
  float scale;
  V3 right;
  float animPhase;
  V3 up;
  float gaitAmp;
  V3 forward;
  float speciesTint;
  float kindId;
  float biomeDryness;
  float rippleAge;
  float pad0;
};
static_assert(sizeof(CritterGpuInstance) == 80);

struct CritterMeshSlice {
  uint32_t firstIndex = 0;
  uint32_t indexCount = 0;
};

struct CritterMeshBuilder {
  std::vector<CritterVertex> verts;
  std::vector<uint32_t> indices;

  uint32_t addVert(V3 p, V3 n, float u, float v, float mat,
                   float ax, float ay, float az, float ao) {
    uint32_t idx = uint32_t(verts.size());
    float l2 = dot(n, n);
    V3 nn = l2 > 1e-12f ? n * (1.f / std::sqrt(l2)) : V3{0.f, 1.f, 0.f};
    verts.push_back({p, nn, {u, v, mat}, ax, ay, az, ao});
    return idx;
  }

  void addTri(uint32_t a, uint32_t b, uint32_t c) {
    indices.push_back(a);
    indices.push_back(b);
    indices.push_back(c);
  }

  void addQuad(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    addTri(a, b, c);
    addTri(a, c, d);
  }

  // Sculpted smooth ellipsoid body segment (head, thorax, abdomen, elytra).
  void addSegment(V3 center, V3 radii, float mat, float ax, float ay, float az,
                  int segU = 8, int segV = 5, float dorsalGroove = 0.f) {
    std::vector<uint32_t> grid((segV + 1) * (segU + 1));
    for (int iv = 0; iv <= segV; ++iv) {
      float vf = float(iv) / float(segV);
      float phi = (-0.48f + 0.96f * vf) * kPi;
      float cp = std::cos(phi), sp = std::sin(phi);
      for (int iu = 0; iu <= segU; ++iu) {
        float uf = float(iu % segU) / float(segU);
        float th = uf * kTwoPi;
        float ct = std::cos(th), st = std::sin(th);
        // Optional centerline elytra suture indentation along top (+Y, x=0)
        float groove = (dorsalGroove > 0.f && sp > 0.2f)
                           ? dorsalGroove * std::exp(-std::abs(ct) * 14.f) * sp
                           : 0.f;
        V3 p{center.x + cp * ct * radii.x,
             center.y + (sp * radii.y - groove),
             center.z + cp * st * radii.z};
        V3 n{cp * ct / std::max(radii.x, 1e-5f),
             sp / std::max(radii.y, 1e-5f),
             cp * st / std::max(radii.z, 1e-5f)};
        float ao = std::clamp(0.45f + 0.55f * (0.5f + 0.5f * sp), 0.35f, 1.f);
        // For skink spine undulation (ax == 99 sentinel), write normalized z into ax
        float vertAx = (ax > 50.f) ? p.z : ax;
        grid[size_t(iv * (segU + 1) + iu)] =
            addVert(p, n, uf, vf, mat, vertAx, ay, az, ao);
      }
    }
    for (int iv = 0; iv < segV; ++iv) {
      for (int iu = 0; iu < segU; ++iu) {
        uint32_t a = grid[size_t(iv * (segU + 1) + iu)];
        uint32_t b = grid[size_t(iv * (segU + 1) + iu + 1)];
        uint32_t c = grid[size_t((iv + 1) * (segU + 1) + iu + 1)];
        uint32_t d = grid[size_t((iv + 1) * (segU + 1) + iu)];
        addQuad(a, b, c, d);
      }
    }
  }

  // Tapered articulated tubular limb / antenna / skink tail / dragonfly abdomen.
  void addArticulatedTube(const std::vector<V3> &pts, const std::vector<float> &rad,
                          int sides, float mat, float sideSign, float groupId,
                          bool weightByLength = true, bool spineMode = false) {
    if (pts.size() < 2)
      return;
    std::vector<uint32_t> grid(pts.size() * size_t(sides + 1));
    for (size_t i = 0; i < pts.size(); ++i) {
      float t = float(i) / float(pts.size() - 1);
      V3 dir = (i + 1 < pts.size()) ? (pts[i + 1] - pts[i]) : (pts[i] - pts[i - 1]);
      float dl = std::sqrt(std::max(dot(dir, dir), 1e-12f));
      dir = dir * (1.f / dl);
      V3 ref = std::abs(dir.y) < 0.88f ? V3{0.f, 1.f, 0.f} : V3{1.f, 0.f, 0.f};
      V3 side = unit(cross(dir, ref));
      V3 binorm = cross(side, dir);
      float ao = std::clamp(0.48f + 0.52f * (1.f - 0.3f * t), 0.35f, 1.f);
      float w = weightByLength ? (t * t) : 0.f;
      for (int s = 0; s <= sides; ++s) {
        float u = float(s % sides) / float(sides);
        float a = u * kTwoPi;
        V3 n = side * std::cos(a) + binorm * std::sin(a);
        V3 p = pts[i] + n * rad[i];
        float ax = spineMode ? p.z : sideSign;
        float ay = spineMode ? std::clamp(-p.z / 0.085f, 0.f, 1.2f) : w;
        grid[i * size_t(sides + 1) + size_t(s)] =
            addVert(p, n, u, t, mat, ax, ay, groupId, ao);
      }
    }
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
      for (int s = 0; s < sides; ++s) {
        uint32_t a = grid[i * size_t(sides + 1) + size_t(s)];
        uint32_t b = grid[i * size_t(sides + 1) + size_t(s + 1)];
        uint32_t c = grid[(i + 1) * size_t(sides + 1) + size_t(s + 1)];
        uint32_t d = grid[(i + 1) * size_t(sides + 1) + size_t(s)];
        addQuad(a, b, c, d);
      }
    }
  }

  // Sculpted curved 4-wing surface for butterflies and dragonflies (with hinge weight).
  void addSculptedWing(float side, bool forewing, bool isDragonfly, float mat) {
    const int segR = 5, segC = 3;
    std::vector<uint32_t> grid((segR + 1) * (segC + 1));
    const float rootX = side * 0.0016f;
    const float rootY = isDragonfly ? 0.0038f : 0.0022f;
    const float rootZ = isDragonfly ? (forewing ? 0.0055f : 0.0005f)
                                    : (forewing ? 0.0025f : -0.0025f);
    const float span = isDragonfly ? (forewing ? 0.042f : 0.039f)
                                   : (forewing ? 0.027f : 0.0195f);

    for (int ir = 0; ir <= segR; ++ir) {
      float rf = float(ir) / float(segR); // 0 at thorax hinge -> 1 at wingtip
      // Wing chord envelope (leading edge zLead, trailing edge zTrail)
      float zLead = 0.f, zTrail = 0.f;
      if (isDragonfly) {
        // High-aspect slender gossamer dragonfly wing
        float widen = std::sin(std::pow(rf, 0.65f) * kPi);
        zLead = (forewing ? 0.0042f : 0.0036f) * (0.28f + 0.72f * widen) + rf * (forewing ? 0.0032f : -0.0022f);
        zTrail = -(forewing ? 0.0048f : 0.0068f) * (0.25f + 0.75f * widen) + rf * (forewing ? 0.0010f : -0.0045f);
      } else if (forewing) {
        // Swept graceful butterfly forewing with rounded apex
        float sweep = 0.0165f * std::pow(rf, 0.82f);
        float width = 0.0165f * std::sin(std::clamp(rf * 0.92f + 0.08f, 0.f, 1.f) * kPi);
        zLead = sweep + 0.0045f * std::sin(rf * kPi);
        zTrail = sweep * 0.35f - width * 0.72f;
      } else {
        // Rounded scalloped butterfly hindwing
        float droop = -0.0155f * std::pow(rf, 0.75f);
        float width = 0.0145f * std::sin(std::clamp(rf * 0.90f + 0.10f, 0.f, 1.f) * kPi);
        zLead = 0.0015f - 0.0045f * rf;
        zTrail = droop - width * 0.68f;
      }

      for (int ic = 0; ic <= segC; ++ic) {
        float cf = float(ic) / float(segC); // 0 = leading edge -> 1 = trailing edge
        float scallop = (!isDragonfly && ic == segC)
                            ? (0.0012f * std::sin(rf * 15.f))
                            : 0.f;
        float lx = rootX + side * span * rf * (1.f - 0.06f * cf * cf);
        float lz = rootZ + zLead + (zTrail - zLead) * cf - scallop;
        // Subtle anatomical camber & vein arch
        float camber = (isDragonfly ? 0.0007f : 0.0016f) * std::sin(cf * kPi) * std::sin(rf * kPi);
        float ly = rootY + camber + (forewing ? 0.0005f : -0.0004f) * rf;
        V3 n = unit(V3{side * -0.06f * rf, 1.f, (cf - 0.5f) * 0.14f});
        float ao = 0.68f + 0.32f * rf;
        // az = 0 for forewing, 1 for hindwing; ay = rf (0 at hinge -> 1 at tip)
        grid[size_t(ir * (segC + 1) + ic)] =
            addVert({lx, ly, lz}, n, rf, cf, mat, side, rf, forewing ? 0.f : 1.f, ao);
      }
    }
    for (int ir = 0; ir < segR; ++ir) {
      for (int ic = 0; ic < segC; ++ic) {
        uint32_t a = grid[size_t(ir * (segC + 1) + ic)];
        uint32_t b = grid[size_t((ir + 1) * (segC + 1) + ic)];
        uint32_t c = grid[size_t((ir + 1) * (segC + 1) + ic + 1)];
        uint32_t d = grid[size_t(ir * (segC + 1) + ic + 1)];
        addQuad(a, b, c, d);
      }
    }
  }

  std::array<CritterMeshSlice, kArticulatedKindCount> buildCatalog() {
    std::array<CritterMeshSlice, kArticulatedKindCount> slices{};
    auto finish = [&](CritterKind k, uint32_t startIdx) {
      slices[int(k)] = {startIdx, uint32_t(indices.size()) - startIdx};
    };

    // 0: WaterStrider — slender 6-legged pond skater suspended 4.8 mm above water
    {
      uint32_t s = uint32_t(indices.size());
      const float by = 0.0048f;
      // Head, slender thorax, tapered abdomen
      addSegment({0.f, by + 0.0004f, 0.0095f}, {0.0014f, 0.0012f, 0.0022f}, 0.f, 0.f, 0.f, 0.f, 6, 4);
      addSegment({0.f, by, 0.0025f}, {0.0021f, 0.0016f, 0.0058f}, 0.f, 0.f, 0.f, 0.f, 7, 4);
      addSegment({0.f, by - 0.0002f, -0.0075f}, {0.0016f, 0.0013f, 0.0068f}, 0.f, 0.f, 0.f, 0.f, 7, 4);
      // Forward delicate antennae + 6 articulated 2-segment legs touching water (y = 0)
      for (float side : {-1.f, 1.f}) {
        addArticulatedTube({{side * 0.0008f, by + 0.0008f, 0.0110f},
                            {side * 0.0032f, by + 0.0026f, 0.0155f},
                            {side * 0.0058f, by + 0.0014f, 0.0195f}},
                           {0.00042f, 0.00030f, 0.00018f}, 3, 1.f, side, 0.f, false);
        // Foreleg (short, tucked forward for balance)
        addArticulatedTube({{side * 0.0015f, by, 0.0065f},
                            {side * 0.0068f, by + 0.0012f, 0.0125f},
                            {side * 0.0095f, 0.0002f, 0.0165f}},
                           {0.00055f, 0.00042f, 0.00026f}, 4, 1.f, side, 0.f, true);
        // Middle propulsion leg (iconic long rowing span sweeping out to ±36 mm)
        addArticulatedTube({{side * 0.0018f, by, 0.0008f},
                            {side * 0.0190f, by + 0.0042f, 0.0042f},
                            {side * 0.0365f, 0.0002f, -0.0025f}},
                           {0.00062f, 0.00046f, 0.00028f}, 4, 1.f, side, 1.f, true);
        // Hind steering leg (long trailing rudder sweeping back)
        addArticulatedTube({{side * 0.0016f, by - 0.0002f, -0.0045f},
                            {side * 0.0145f, by + 0.0028f, -0.0170f},
                            {side * 0.0255f, 0.0002f, -0.0305f}},
                           {0.00058f, 0.00044f, 0.00026f}, 4, 1.f, side, 2.f, true);
      }
      finish(CritterKind::WaterStrider, s);
    }

    // 1: Butterfly — crisp articulated 4-wing geometry + dark velvety body & clubbed antennae
    {
      uint32_t s = uint32_t(indices.size());
      addSegment({0.f, 0.0020f, 0.0075f}, {0.0015f, 0.0015f, 0.0018f}, 2.f, 0.f, 0.f, 0.f, 6, 4);
      addSegment({0.f, 0.0020f, 0.0018f}, {0.0022f, 0.0020f, 0.0048f}, 2.f, 0.f, 0.f, 0.f, 7, 4);
      addSegment({0.f, 0.0012f, -0.0075f}, {0.0016f, 0.0015f, 0.0068f}, 2.f, 0.f, 0.f, 0.f, 7, 4);
      for (float side : {-1.f, 1.f}) {
        addArticulatedTube({{side * 0.0007f, 0.0028f, 0.0088f},
                            {side * 0.0032f, 0.0056f, 0.0138f},
                            {side * 0.0052f, 0.0068f, 0.0172f}},
                           {0.00032f, 0.00024f, 0.00045f}, 3, 2.f, side, 0.f, false);
        addSculptedWing(side, true, false, 3.f);  // Forewing
        addSculptedWing(side, false, false, 4.f); // Hindwing
      }
      finish(CritterKind::Butterfly, s);
    }

    // 2: Dragonfly — jewel-eyed head, armored thorax, 6-segment needle abdomen & 4 gossamer wings
    {
      uint32_t s = uint32_t(indices.size());
      // Wide compound-eye head
      addSegment({0.f, 0.0028f, 0.0135f}, {0.0036f, 0.0028f, 0.0026f}, 5.f, 0.f, 0.f, 0.f, 8, 5);
      // Sculpted metallic thorax
      addSegment({0.f, 0.0024f, 0.0050f}, {0.0032f, 0.0034f, 0.0062f}, 5.f, 0.f, 0.f, 0.f, 8, 5);
      // Long slender segmented needle abdomen
      addArticulatedTube({{0.f, 0.0020f, -0.0010f}, {0.f, 0.0018f, -0.0120f},
                          {0.f, 0.0014f, -0.0250f}, {0.f, 0.0010f, -0.0390f},
                          {0.f, 0.0008f, -0.0520f}, {0.f, 0.0012f, -0.0570f}},
                         {0.0020f, 0.0016f, 0.00145f, 0.00135f, 0.00125f, 0.0006f},
                         6, 5.f, 0.f, 0.f, false);
      // 4 crisp slender gossamer wings
      for (float side : {-1.f, 1.f}) {
        addSculptedWing(side, true, true, 6.f);
        addSculptedWing(side, false, true, 6.f);
      }
      finish(CritterKind::Dragonfly, s);
    }

    // 3: GroundBeetle — domed split iridescent elytra, pronotum, mandibles & 6 articulated legs
    {
      uint32_t s = uint32_t(indices.size());
      // Split domed elytra carapace (with crisp dorsal seam groove)
      addSegment({0.f, 0.0044f, -0.0028f}, {0.0058f, 0.0038f, 0.0076f}, 7.f, 0.f, 0.f, 0.f, 10, 5, 0.00065f);
      // Pronotum shield
      addSegment({0.f, 0.0040f, 0.0056f}, {0.0045f, 0.0029f, 0.0032f}, 7.f, 0.f, 0.f, 0.f, 8, 4);
      // Head
      addSegment({0.f, 0.0034f, 0.0096f}, {0.0028f, 0.0021f, 0.0022f}, 8.f, 0.f, 0.f, 0.f, 7, 4);
      for (float side : {-1.f, 1.f}) {
        // Curved antennae
        addArticulatedTube({{side * 0.0016f, 0.0038f, 0.0112f},
                            {side * 0.0046f, 0.0044f, 0.0148f},
                            {side * 0.0068f, 0.0032f, 0.0176f}},
                           {0.00045f, 0.00032f, 0.00020f}, 3, 8.f, side, 0.f, false);
        // 6 articulated tripod-gait legs touching y = 0
        addArticulatedTube({{side * 0.0036f, 0.0028f, 0.0060f},
                            {side * 0.0086f, 0.0044f, 0.0092f},
                            {side * 0.0112f, 0.0002f, 0.0118f}},
                           {0.00072f, 0.00055f, 0.00035f}, 4, 8.f, side, 0.f, true);
        addArticulatedTube({{side * 0.0046f, 0.0028f, 0.0008f},
                            {side * 0.0108f, 0.0046f, 0.0002f},
                            {side * 0.0136f, 0.0002f, -0.0012f}},
                           {0.00076f, 0.00058f, 0.00036f}, 4, 8.f, side, 1.f, true);
        addArticulatedTube({{side * 0.0042f, 0.0026f, -0.0048f},
                            {side * 0.0104f, 0.0044f, -0.0088f},
                            {side * 0.0134f, 0.0002f, -0.0128f}},
                           {0.00076f, 0.00058f, 0.00036f}, 4, 8.f, side, 2.f, true);
      }
      finish(CritterKind::GroundBeetle, s);
    }

    // 4: Ant — crisp 3-part silhouette (gaster, narrow petiole, thorax, head, antennae & 6 legs)
    {
      uint32_t s = uint32_t(indices.size());
      // Gaster (abdomen)
      addSegment({0.f, 0.0024f, -0.0038f}, {0.0017f, 0.0015f, 0.0026f}, 9.f, 0.f, 0.f, 0.f, 7, 4);
      // Narrow waist petiole
      addSegment({0.f, 0.0020f, -0.0008f}, {0.00065f, 0.00065f, 0.0009f}, 9.f, 0.f, 0.f, 0.f, 5, 3);
      // Thorax
      addSegment({0.f, 0.0022f, 0.0016f}, {0.00115f, 0.00110f, 0.0020f}, 9.f, 0.f, 0.f, 0.f, 6, 4);
      // Head
      addSegment({0.f, 0.0023f, 0.0046f}, {0.00135f, 0.00115f, 0.00135f}, 9.f, 0.f, 0.f, 0.f, 6, 4);
      for (float side : {-1.f, 1.f}) {
        addArticulatedTube({{side * 0.0007f, 0.0026f, 0.0056f},
                            {side * 0.0022f, 0.0034f, 0.0074f},
                            {side * 0.0032f, 0.0022f, 0.0092f}},
                           {0.00024f, 0.00018f, 0.00014f}, 3, 9.f, side, 0.f, false);
        addArticulatedTube({{side * 0.0009f, 0.0018f, 0.0026f},
                            {side * 0.0034f, 0.0026f, 0.0042f},
                            {side * 0.0050f, 0.0001f, 0.0058f}},
                           {0.00032f, 0.00024f, 0.00018f}, 3, 9.f, side, 0.f, true);
        addArticulatedTube({{side * 0.0010f, 0.0018f, 0.0008f},
                            {side * 0.0042f, 0.0028f, 0.0002f},
                            {side * 0.0060f, 0.0001f, -0.0008f}},
                           {0.00034f, 0.00026f, 0.00018f}, 3, 9.f, side, 1.f, true);
        addArticulatedTube({{side * 0.0009f, 0.0018f, -0.0008f},
                            {side * 0.0042f, 0.0028f, -0.0036f},
                            {side * 0.0062f, 0.0001f, -0.0062f}},
                           {0.00034f, 0.00026f, 0.00018f}, 3, 9.f, side, 2.f, true);
      }
      finish(CritterKind::Ant, s);
    }

    // 5: Skink — sleek tapered snout, scaled torso, 4 splayed articulated legs & long undulating whip tail
    {
      uint32_t s = uint32_t(indices.size());
      // Continuous spine tube from snout (+0.044 m) through torso to whip tail tip (-0.082 m)
      // spineMode=true encodes longitudinal z in ax and tail-flex weight in ay!
      addArticulatedTube(
          {{0.f, 0.0052f, 0.044f}, {0.f, 0.0064f, 0.036f}, {0.f, 0.0068f, 0.025f},
           {0.f, 0.0072f, 0.012f}, {0.f, 0.0070f, -0.004f}, {0.f, 0.0062f, -0.018f},
           {0.f, 0.0050f, -0.032f}, {0.f, 0.0038f, -0.048f}, {0.f, 0.0026f, -0.065f},
           {0.f, 0.0014f, -0.082f}},
          {0.0016f, 0.0046f, 0.0052f, 0.0066f, 0.0068f, 0.0054f,
           0.0040f, 0.0028f, 0.0018f, 0.0007f},
          8, 10.f, 0.f, 0.f, false, true);
      // 4 splayed articulated bent legs (front z=+0.016, hind z=-0.014)
      for (float side : {-1.f, 1.f}) {
        // Foreleg (group 0)
        addArticulatedTube({{side * 0.0052f, 0.0052f, 0.016f},
                            {side * 0.0125f, 0.0056f, 0.020f},
                            {side * 0.0165f, 0.0004f, 0.025f}},
                           {0.0020f, 0.0015f, 0.0012f}, 5, 11.f, side, 0.f, true, false);
        // Hindleg (group 2)
        addArticulatedTube({{side * 0.0052f, 0.0050f, -0.014f},
                            {side * 0.0142f, 0.0058f, -0.018f},
                            {side * 0.0195f, 0.0004f, -0.010f}},
                           {0.0024f, 0.0017f, 0.0013f}, 5, 11.f, side, 2.f, true, false);
      }
      finish(CritterKind::Skink, s);
    }

    return slices;
  }
};

// Articulated micro-critter vertex shader: handles wing dihedral flap (butterfly
// & dragonfly), alternating tripod/diagonal leg gait (beetle, ant, skink),
// water strider rowing sweep, and skink sinusoidal spine/tail S-wave undulation!
inline const std::string critterVertexSource = R"GLSL(#version 460 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aUvMat;
layout(location = 3) in vec4 aAnim;

struct CritterInstance {
  vec4 relScale;     // rel.xyz, scale
  vec4 rightPhase;   // right.xyz, animPhase
  vec4 upGait;       // up.xyz, gaitAmp
  vec4 fwdTint;      // forward.xyz, speciesTint
  vec4 kindMeta;     // kindId, biomeDryness, rippleAge, pad
};

layout(std430, binding = 0) readonly buffer CritterInstances {
  CritterInstance instances[];
};

uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir;
uniform int baseInstanceOffset;
uniform vec2 fadeRange; // (3.2, 4.5)

out vec3 vRel;
out vec3 vNormal;
out vec3 vUp;
out vec3 vLocalPos;
out vec2 vUV;
out float vAO;
out float vTint;
out float vDry;
flat out int vMat;
flat out int vKind;

void main() {
  CritterInstance inst = instances[baseInstanceOffset + gl_InstanceID];
  vec3 relAnchor = inst.relScale.xyz;
  float dist = length(relAnchor);
  int kind = int(inst.kindMeta.x + 0.5);
  float nearLo = (kind == 1 || kind == 2) ? 0.30 : 0.03;
  float nearHi = (kind == 1 || kind == 2) ? 0.48 : 0.07;
  float fade = (1.0 - smoothstep(fadeRange.x, fadeRange.y, dist)) *
               smoothstep(nearLo, nearHi, dist);
  float sc = inst.relScale.w * fade;
  int matId = int(aUvMat.z + 0.5);
  float phase = inst.rightPhase.w;
  float gait = inst.upGait.w;

  vec3 lp = aPos;
  vec3 ln = aNormal;

  if (kind == 0) {
    // Water Strider: middle rowing legs sweep fore-and-aft during stroke burst!
    if (matId == 1 && aAnim.z > 0.5 && aAnim.z < 1.5 && aAnim.y > 0.01) {
      float stroke = exp(-inst.kindMeta.z * 5.0) * sin(inst.kindMeta.z * 14.0);
      lp.z -= stroke * 0.014 * aAnim.y;
      lp.y += max(0.0, stroke) * 0.0022 * aAnim.y;
    }
    lp.y += sin(phase * 1.5) * 0.0005 * gait;
  } else if (kind == 1 && (matId == 3 || matId == 4)) {
    // Butterfly: smooth dihedral 4-wing flap around thorax hinge with hindwing lag
    float side = aAnim.x;
    float wingR = aAnim.y;
    float lag = aAnim.z * 0.24;
    float flapAng = mix(0.28, 1.05, gait) * sin(phase - lag) + 0.22;
    // Gentle wingtip aero-camber lag
    flapAng -= 0.16 * wingR * wingR * cos(phase - lag) * gait;
    float hingeX = side * 0.0016;
    float hingeY = 0.0022;
    vec2 d = vec2((lp.x - hingeX) * side, lp.y - hingeY);
    float c = cos(flapAng), s = sin(flapAng);
    vec2 r = vec2(d.x * c - d.y * s, d.x * s + d.y * c);
    lp.x = hingeX + r.x * side;
    lp.y = hingeY + r.y;
    vec2 rn = vec2(ln.x * side * c - ln.y * s, ln.x * side * s + ln.y * c);
    ln.x = rn.x * side;
    ln.y = rn.y;
  } else if (kind == 2 && matId == 6) {
    // Dragonfly: high-frequency counter-phase 4-wing hover buzz!
    float side = aAnim.x;
    float lag = aAnim.z * 1.35;
    float flapAng = 0.42 * gait * sin(phase - lag) + 0.05;
    float hingeX = side * 0.0016;
    float hingeY = 0.0038;
    vec2 d = vec2((lp.x - hingeX) * side, lp.y - hingeY);
    float c = cos(flapAng), s = sin(flapAng);
    vec2 r = vec2(d.x * c - d.y * s, d.x * s + d.y * c);
    lp.x = hingeX + r.x * side;
    lp.y = hingeY + r.y;
    vec2 rn = vec2(ln.x * side * c - ln.y * s, ln.x * side * s + ln.y * c);
    ln.x = rn.x * side;
    ln.y = rn.y;
  } else if ((kind == 3 || kind == 4) && aAnim.y > 0.01) {
    // Ground Beetle & Ant: alternating tripod 6-leg stride gait!
    float tripod = (aAnim.x > 0.0 ? 0.0 : 3.14159265) + aAnim.z * 3.14159265;
    float stride = sin(phase + tripod) * gait;
    float lift = max(0.0, cos(phase + tripod)) * gait;
    float amp = (kind == 3) ? 0.0026 : 0.0013;
    lp.z += stride * amp * aAnim.y;
    lp.y += lift * amp * 0.55 * aAnim.y;
  } else if (kind == 5) {
    // Tiny Skink: sinusoidal S-wave spine/tail undulation + diagonal 4-leg crawl!
    if (matId == 10) {
      float spineZ = aAnim.x;
      float flex = aAnim.y;
      float wave = sin(phase - spineZ * 62.0) * gait;
      float lat = wave * (0.0022 + 0.0115 * flex * flex);
      lp.x += lat;
    } else if (matId == 11 && aAnim.y > 0.01) {
      float diag = (aAnim.x > 0.0 ? 0.0 : 3.14159265) + (aAnim.z > 1.0 ? 3.14159265 : 0.0);
      lp.z += sin(phase + diag) * 0.0048 * gait * aAnim.y;
      lp.y += max(0.0, cos(phase + diag)) * 0.0026 * gait * aAnim.y;
    }
  }

  lp *= sc;
  vec3 R = inst.rightPhase.xyz;
  vec3 U = inst.upGait.xyz;
  vec3 F = inst.fwdTint.xyz;

  vec3 rel = relAnchor + R * lp.x + U * lp.y + F * lp.z;
  vec3 nW = normalize(R * ln.x + U * ln.y + F * ln.z);

  vRel = rel;
  vNormal = nW;
  vUp = U;
  vLocalPos = aPos;
  vUV = aUvMat.xy;
  vAO = aAnim.w;
  vTint = inst.fwdTint.w;
  vDry = inst.kindMeta.y;
  vMat = matId;
  vKind = kind;

  vec3 camPos = vec3(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir));
  gl_Position = projection * vec4(camPos, 1.0);
}
)GLSL";

inline std::string buildCritterFragmentSource(bool writeGBuffer) {
  std::string src = "#version 460 core\n";
  if (writeGBuffer)
    src += gbuffer::outputs;
  src += std::string(pbrGLSL) + skyProbeGLSL + shadowGLSL + farShadowGLSL + terrainLightGLSL;
  src += writeGBuffer ? "#define CRITTERS_WRITE_GBUFFER 1\n"
                      : "#define CRITTERS_WRITE_GBUFFER 0\n";
  src += R"GLSL(
in vec3 vRel;
in vec3 vNormal;
in vec3 vUp;
in vec3 vLocalPos;
in vec2 vUV;
in float vAO;
in float vTint;
in float vDry;
flat in int vMat;
flat in int vKind;

layout(location = 0) out vec4 color;

void main() {
  vec3 up = normalize(vUp);
  vec3 view = normalize(-vRel);
  vec3 n = normalize(vNormal);
  if (!gl_FrontFacing)
    n = -n;

  float NoV = clamp(dot(n, view), 0.001, 1.0);
  float signedNoL = dot(n, sun);
  float NoL = max(signedNoL, 0.0);
  vec3 H = normalize(view + sun);
  float NoH = max(dot(n, H), 0.0);
  float VoH = max(dot(view, H), 0.0);

  vec3 albedo = vec3(0.12);
  float rough = 0.42;
  vec3 f0 = vec3(0.04);
  float transmission = 0.0;
  vec3 sssTint = vec3(1.1);
  float iridStrength = 0.0;
  vec3 iridBase = vec3(0.10, 0.55, 0.42);
  float wingAlpha = 1.0;

  if (vMat == 0 || vMat == 1) {
    // Water Strider: hydrophobic bronze-charcoal velvet body & slender legs
    albedo = mix(vec3(0.032, 0.028, 0.022), vec3(0.095, 0.072, 0.045), vTint);
    if (vMat == 1)
      albedo *= 0.72;
    rough = 0.34;
    f0 = vec3(0.055);
  } else if (vMat == 2) {
    // Butterfly velvet thorax/abdomen/antennae
    albedo = vec3(0.028, 0.024, 0.020);
    rough = 0.72;
  } else if (vMat == 3 || vMat == 4) {
    // Butterfly sculpted 4 wings: species patterns + veins + backlit translucency!
    float r = vUV.x;
    float c = vUV.y;
    float margin = smoothstep(0.76, 0.94, r) + smoothstep(0.84, 0.98, c) * 0.65;
    float veins = smoothstep(0.88, 0.98, abs(sin((c * 6.5 + r * 2.2) * 3.14159)));
    float dots = smoothstep(0.82, 0.94, sin(c * 24.0) * sin(r * 28.0)) * smoothstep(0.80, 0.95, r);

    vec3 wCol;
    if (vTint < 0.33) {
      // Monarch amber-tangerine with dark veined border & white marginal dots
      wCol = mix(vec3(0.88, 0.34, 0.04), vec3(0.96, 0.56, 0.09), r * 0.6 + c * 0.4);
      wCol = mix(wCol, vec3(0.025, 0.020, 0.018), clamp(margin * 0.92 + veins * 0.55, 0.0, 1.0));
      wCol = mix(wCol, vec3(0.95, 0.93, 0.88), dots * 0.85);
      sssTint = vec3(1.55, 0.78, 0.16);
    } else if (vTint < 0.55) {
      // Woodland brimstone sunlit lemon-cream
      wCol = mix(vec3(0.76, 0.78, 0.22), vec3(0.95, 0.91, 0.44), r);
      wCol = mix(wCol, vec3(0.24, 0.20, 0.08), veins * 0.35 + margin * 0.28);
      sssTint = vec3(1.45, 1.40, 0.48);
    } else if (vTint < 0.80) {
      // Iridescent jungle morpho azure-teal
      wCol = mix(vec3(0.04, 0.32, 0.62), vec3(0.10, 0.68, 0.84), smoothstep(0.15, 0.82, r));
      wCol = mix(wCol, vec3(0.025, 0.024, 0.032), clamp(margin * 0.92 + veins * 0.30, 0.0, 1.0));
      iridStrength = 0.85 * (1.0 - clamp(margin, 0.0, 1.0));
      iridBase = vec3(0.08, 0.58, 0.92);
      sssTint = vec3(0.32, 1.05, 1.55);
    } else {
      // Swallowtail warm ivory-gold & charcoal
      wCol = mix(vec3(0.86, 0.80, 0.56), vec3(0.94, 0.88, 0.68), c);
      wCol = mix(wCol, vec3(0.035, 0.032, 0.028), clamp(margin * 0.85 + veins * 0.58, 0.0, 1.0));
      sssTint = vec3(1.38, 1.24, 0.72);
    }
    albedo = wCol;
    rough = 0.54;
    transmission = 0.78 * (1.0 - clamp(margin * 0.65, 0.0, 0.85));
  } else if (vMat == 5) {
    // Iridescent Dragonfly armored chitin body (emerald-teal / cobalt / bronze)
    vec3 em = vec3(0.04, 0.38, 0.24);
    vec3 sap = vec3(0.04, 0.24, 0.52);
    vec3 br = vec3(0.28, 0.22, 0.06);
    vec3 base = vTint < 0.5 ? mix(em, sap, vTint * 2.0) : mix(sap, br, (vTint - 0.5) * 2.0);
    float segRing = 0.78 + 0.22 * cos(vUV.y * 38.0);
    albedo = base * segRing;
    rough = 0.18;
    f0 = vec3(0.24, 0.42, 0.38);
    iridStrength = 0.95;
    iridBase = base * 1.6;
  } else if (vMat == 6) {
    // Dragonfly gossamer veined wings with dark pterostigma near leading tip
    float edgeVein = smoothstep(0.08, 0.0, vUV.y) + smoothstep(0.92, 1.0, vUV.y) * 0.4;
    float stigma = smoothstep(0.76, 0.82, vUV.x) * (1.0 - smoothstep(0.90, 0.95, vUV.x)) *
                   (1.0 - smoothstep(0.22, 0.35, vUV.y));
    float net = smoothstep(0.84, 0.98, max(abs(sin(vUV.x * 34.0)), abs(sin(vUV.y * 16.0))));
    albedo = mix(vec3(0.46, 0.54, 0.56), vec3(0.06, 0.05, 0.04), clamp(edgeVein * 0.7 + stigma * 0.9 + net * 0.32, 0.0, 1.0));
    rough = 0.14;
    f0 = vec3(0.14, 0.18, 0.20);
    transmission = 0.82;
    sssTint = vec3(1.15, 1.32, 1.28);
    iridStrength = 0.55;
    iridBase = vec3(0.45, 0.75, 0.88);
  } else if (vMat == 7 || vMat == 8) {
    // Ground Beetle: glossy metallic emerald-bronze or obsidian-indigo carapace
    vec3 emerald = vec3(0.035, 0.22, 0.095);
    vec3 bronze = vec3(0.20, 0.12, 0.032);
    vec3 obsidian = vec3(0.028, 0.032, 0.044);
    vec3 car = mix(emerald, bronze, vTint);
    car = mix(car, obsidian, smoothstep(0.35, 0.85, vDry));
    albedo = (vMat == 7) ? car : vec3(0.028, 0.024, 0.022);
    rough = (vMat == 7) ? 0.14 : 0.32;
    f0 = (vMat == 7) ? mix(vec3(0.22, 0.36, 0.20), vec3(0.08), vDry) : vec3(0.05);
    iridStrength = (vMat == 7) ? (0.80 * (1.0 - 0.65 * vDry)) : 0.0;
    iridBase = mix(vec3(0.12, 0.68, 0.34), vec3(0.75, 0.48, 0.14), vTint);
  } else if (vMat == 9) {
    // Ant: glossy reddish-mahogany / dark chitin
    albedo = mix(vec3(0.045, 0.018, 0.008), vec3(0.11, 0.036, 0.012), vTint);
    rough = 0.24;
    f0 = vec3(0.055);
  } else {
    // Tiny Skink / Lizard: smooth micro-scaled reptile sheen with dorsolateral stripes
    float dorsalStripe = exp(-pow(abs(abs(vUV.x - 0.5) - 0.14) * 14.0, 2.0));
    float scaleMicro = 0.90 + 0.10 * sin(vUV.x * 50.0) * sin(vUV.y * 85.0);
    vec3 forestSkink = mix(vec3(0.095, 0.082, 0.044), vec3(0.24, 0.19, 0.08), dorsalStripe * 0.85);
    vec3 desertSkink = mix(vec3(0.34, 0.24, 0.14), vec3(0.56, 0.44, 0.26), dorsalStripe * 0.72);
    // Subtle iridescent blue-bronze shimmer along slender whip tail tip
    float tailMask = smoothstep(0.62, 0.96, vUV.y);
    albedo = mix(forestSkink, desertSkink, vDry) * scaleMicro;
    albedo = mix(albedo, mix(vec3(0.08, 0.24, 0.36), vec3(0.42, 0.30, 0.18), vDry), tailMask * 0.45);
    rough = 0.28;
    f0 = vec3(0.065);
    iridStrength = 0.35 * (1.0 - 0.5 * vDry);
    iridBase = vec3(0.28, 0.48, 0.42);
  }

  vec3 sunCol = sunColorAt(up, 0.0);
  float volumeShare = 0.0;
  float lit = dot(sunCol, vec3(1.0)) > 0.0
                  ? terrainShadow(vRel, n, up, 0.0, volumeShare)
                  : 0.0;
  ForestLight stand = forestSample(vRel, n);
  lit *= mix(1.0, stand.sunT, volumeShare);
  vec3 directLight = sunCol * lit;

  float alpha = max(rough * rough, 0.004);
  vec3 F = fresnelSchlick(f0, VoH);
  vec3 spec = (NoL > 0.0 && lit > 0.0001)
                  ? F * PI * distributionGGX(NoH, alpha) * visibilityGGX(NoV, NoL, alpha)
                  : vec3(0.0);

  if (iridStrength > 0.01) {
    float phase = (1.0 - NoV) * 5.2 + vTint * 4.0;
    vec3 shift = 0.65 + 0.55 * cos(phase + vec3(0.0, 2.094, 4.188));
    vec3 sheen = iridBase * shift * pow(1.0 - NoV, 1.8) * iridStrength;
    albedo += sheen * 0.35;
    spec *= mix(vec3(1.0), shift * 1.45, iridStrength * 0.75);
  }

  float ao = clamp(vAO, 0.35, 1.0);
  float occ = ao * stand.skyT;
  vec3 skyDiff = skyIrradiance(n, up, sun) * occ;
  vec3 skySpec = skyReflection(reflect(-view, n), up, sun, rough);
  vec2 dfg = textureLod(iblBRDF, vec2(NoV, rough), 0.0).rg;
  vec3 mirror = f0 * dfg.x + dfg.y;

  vec3 radiance = albedo * (1.0 - mirror) * (skyDiff + stand.bounce * 0.50 * ao) +
                  mirror * skySpec * occ * (1.0 - rough * 0.45);
  radiance += directLight * (NoL * (albedo * (1.0 - F) + spec));

  // Sun-catching backlit translucent wing glow
  if (transmission > 0.01) {
    float back = pow(max(-signedNoL, 0.0), 0.85);
    float fwd = pow(max(dot(view, -sun), 0.0), 2.8);
    vec3 through = pow(max(albedo, vec3(0.02)), vec3(0.65)) * sssTint;
    radiance += through * transmission *
                (directLight * (0.65 * back + 1.25 * fwd) +
                 skyIrradiance(up, up, sun) * 0.22 * occ);
  }

  radiance += headlampSurface(vRel, n, view, albedo, rough, f0);
#if CRITTERS_WRITE_GBUFFER
  storeMaterial(albedo, n, rough);
#endif
  color = vec4(radiance, wingAlpha);
}
)GLSL";
  return src;
}

// Analytic capillary meniscus dimples & expanding ring ripples under Water Striders.
inline const std::string meniscusVertexSource = R"GLSL(#version 460 core
struct CritterInstance {
  vec4 relScale;     // rel.xyz, scale
  vec4 rightPhase;   // right.xyz, animPhase
  vec4 upGait;       // up.xyz, gaitAmp
  vec4 fwdTint;      // forward.xyz, speciesTint
  vec4 kindMeta;     // kindId, biomeDryness, rippleAge, pad
};

layout(std430, binding = 0) readonly buffer MeniscusInstances {
  CritterInstance instances[];
};

uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir;
uniform vec2 fadeRange;

out vec3 vRel;
out vec3 vUp;
out vec2 vLocalM; // metres in strider horizontal plane (x = right, y = forward)
out float vRippleAge;
out float vFade;

void main() {
  const vec2 corners[6] = vec2[6](
      vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
      vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0));
  vec2 q = corners[gl_VertexID];
  CritterInstance inst = instances[gl_InstanceID];
  vec3 relAnchor = inst.relScale.xyz;
  float dist = length(relAnchor);
  float fade = (1.0 - smoothstep(fadeRange.x, fadeRange.y, dist)) *
               smoothstep(0.03, 0.07, dist);
  float halfExt = 0.095 * max(inst.relScale.w, 0.5);
  vec2 localM = q * halfExt;

  vec3 R = inst.rightPhase.xyz;
  vec3 U = inst.upGait.xyz;
  vec3 F = inst.fwdTint.xyz;
  // Seat cleanly on water surface right beneath strider tarsi (zero z-fight with water)
  vec3 rel = relAnchor + R * localM.x + F * localM.y - U * 0.0008;

  vRel = rel;
  vUp = U;
  vLocalM = localM / max(inst.relScale.w, 0.25);
  vRippleAge = inst.kindMeta.z;
  vFade = fade;

  vec3 camPos = vec3(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir));
  gl_Position = projection * vec4(camPos, 1.0);
}
)GLSL";

inline const std::string meniscusFragmentSource =
    std::string("#version 460 core\n") + pbrGLSL + skyProbeGLSL + shadowGLSL +
    farShadowGLSL + terrainLightGLSL + R"GLSL(
in vec3 vRel;
in vec3 vUp;
in vec2 vLocalM;
in float vRippleAge;
in float vFade;

layout(location = 0) out vec4 color;

void main() {
  if (vFade < 0.01)
    discard;

  // Exact 6 tarsal contact coordinates matching WaterStrider procedural mesh!
  const vec2 feet[6] = vec2[6](
      vec2(-0.0095,  0.0165), vec2( 0.0095,  0.0165),
      vec2(-0.0365, -0.0025), vec2( 0.0365, -0.0025),
      vec2(-0.0255, -0.0305), vec2( 0.0255, -0.0305));

  float darkBowl = 0.0;
  float rimGlow = 0.0;
  vec2 tilt = vec2(0.0);

  for (int i = 0; i < 6; ++i) {
    vec2 d = vLocalM - feet[i];
    float r = length(d);
    float rad = (i < 2) ? 0.0046 : 0.0064;
    // Dark capillary depression bowl + bright curved surface-tension meniscus rim!
    darkBowl = max(darkBowl, exp(-pow(r / (rad * 0.78), 2.0)) * 0.72);
    float ring = exp(-pow((r - rad * 0.92) / (rad * 0.36), 2.0));
    rimGlow = max(rimGlow, ring * 0.85);
    if (r > 1e-5 && r < rad * 2.2)
      tilt += (d / r) * ring * 0.42;
  }

  // Subtle expanding concentric capillary ring ripples radiating from middle rowing legs!
  float age = clamp(vRippleAge, 0.0, 1.15);
  float ageEnv = smoothstep(0.0, 0.04, age) * (1.0 - smoothstep(0.18, 1.05, age));
  float rippleBand = 0.0;
  if (ageEnv > 0.01) {
    float ringR = 0.009 + age * 0.068;
    for (int side = 0; side < 2; ++side) {
      vec2 orig = (side == 0) ? vec2(-0.034, -0.004) : vec2(0.034, -0.004);
      vec2 d = vLocalM - orig;
      float r = length(d);
      float w1 = exp(-pow((r - ringR) / 0.0045, 2.0));
      float w2 = 0.55 * exp(-pow((r - max(0.004, ringR - 0.013)) / 0.0038, 2.0));
      float wave = (w1 + w2) * ageEnv;
      rippleBand = max(rippleBand, wave);
      if (r > 1e-5 && wave > 0.01)
        tilt += (d / r) * wave * 0.32;
    }
  }

  float edgeMask = 1.0 - smoothstep(0.068, 0.092, length(vLocalM));
  float alpha = clamp((darkBowl * 0.44 + rimGlow * 0.54 + rippleBand * 0.34) * edgeMask * vFade, 0.0, 0.64);
  if (alpha < 0.015)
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

  // Build perturbed capillary normal in tangent plane for delicate sky/sun meniscus glint
  vec3 refA = abs(up.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
  vec3 e0 = normalize(cross(refA, up));
  vec3 n0 = cross(up, e0);
  vec3 n = normalize(up + e0 * tilt.x + n0 * tilt.y);
  vec3 skySpec = skyReflection(reflect(-view, n), up, sun, 0.08);
  vec3 H = normalize(view + sun);
  float sunGlint = pow(max(dot(n, H), 0.0), 48.0) * lit;

  vec3 darkWater = vec3(0.008, 0.016, 0.018);
  vec3 brightRim = skySpec * 1.05 * max(stand.skyT, 0.30) + sunCol * (0.24 * lit + 1.45 * sunGlint);
  float brightW = clamp((rimGlow + rippleBand * 0.85) / max(darkBowl + rimGlow + rippleBand, 1e-4), 0.0, 1.0);
  vec3 col = mix(darkWater, brightRim, brightW);
  color = vec4(col, alpha);
}
)GLSL";

// Shadow-coupled sunlit midge/pollen swirls & tiny hoverflies (glow warm gold in
// direct sunbeams, dim cleanly to faint translucent flecks in canopy shade!).
inline const std::string midgeVertexSource = R"GLSL(#version 460 core
struct MidgeInstance {
  vec4 relScale;     // rel.xyz, radiusM
  vec4 phaseMeta;    // animPhase, isHoverfly (0/1), speciesTint, pad
};

layout(std430, binding = 0) readonly buffer MidgeInstances {
  MidgeInstance instances[];
};

uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir;
uniform vec2 fadeRange;

out vec3 vRel;
out vec2 vQuad;
out float vPhase;
out float vIsHoverfly;
out float vTint;
out float vFade;

void main() {
  const vec2 corners[6] = vec2[6](
      vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
      vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0));
  vec2 q = corners[gl_VertexID];
  MidgeInstance inst = instances[gl_InstanceID];
  vec3 relAnchor = inst.relScale.xyz;
  float dist = length(relAnchor);
  float fade = (1.0 - smoothstep(fadeRange.x, fadeRange.y, dist)) *
               smoothstep(0.05, 0.14, dist);
  float rad = inst.relScale.w * fade;
  vec3 rel = relAnchor + rightDir * (q.x * rad) + upDir * (q.y * rad);

  vRel = rel;
  vQuad = q;
  vPhase = inst.phaseMeta.x;
  vIsHoverfly = inst.phaseMeta.y;
  vTint = inst.phaseMeta.z;
  vFade = fade;

  vec3 camPos = vec3(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir));
  gl_Position = projection * vec4(camPos, 1.0);
}
)GLSL";

inline const std::string midgeFragmentSource =
    std::string("#version 460 core\n") + pbrGLSL + skyProbeGLSL + shadowGLSL +
    farShadowGLSL + terrainLightGLSL + R"GLSL(
uniform vec3 radialUp;

in vec3 vRel;
in vec2 vQuad;
in float vPhase;
in float vIsHoverfly;
in float vTint;
in float vFade;

layout(location = 0) out vec4 color;

void main() {
  float r = length(vQuad);
  if (r > 1.0 || vFade < 0.01)
    discard;

  vec3 up = normalize(radialUp);
  vec3 view = normalize(-vRel);
  vec3 sunCol = sunColorAt(up, 0.0);
  float volShare = 0.0;
  float lit = dot(sunCol, vec3(1.0)) > 0.0
                  ? terrainShadow(vRel, up, up, 0.0, volShare)
                  : 0.0;
  ForestLight stand = forestSample(vRel, up);
  lit *= mix(1.0, stand.sunT, volShare);

  // Backlit forward-scatter boost when looking toward sunbeams!
  float fwd = pow(max(dot(view, -sun), 0.0), 3.0);
  float sunCatch = lit * (0.65 + 1.55 * fwd);

  if (vIsHoverfly > 0.5) {
    // Crisp tiny yellow-and-black striped hoverfly with shimmering translucent wings!
    vec2 bp = vec2(vQuad.x * 2.6, vQuad.y * 5.2);
    float body = smoothstep(1.05, 0.72, length(bp));
    float stripe = smoothstep(0.1, 0.6, sin(vQuad.x * 22.0));
    vec3 bodyCol = mix(vec3(0.03, 0.025, 0.015), vec3(0.95, 0.72, 0.08), stripe);

    // Pair of fast-beating blurred translucent wing arcs above body
    float wingFlick = 0.55 + 0.45 * abs(sin(vPhase * 2.5));
    vec2 wL = vec2((vQuad.x + 0.28) * 2.0, (vQuad.y - 0.30) * 2.6);
    vec2 wR = vec2((vQuad.x - 0.28) * 2.0, (vQuad.y - 0.30) * 2.6);
    float wingMask = (smoothstep(1.0, 0.35, length(wL)) + smoothstep(1.0, 0.35, length(wR))) * 0.55 * wingFlick;

    vec3 litBody = bodyCol * (sunCol * (0.18 + 0.85 * lit) + skyIrradiance(up, up, sun) * stand.skyT * 0.65);
    vec3 wingCol = mix(vec3(0.55, 0.65, 0.72), vec3(2.4, 1.95, 1.15), clamp(sunCatch, 0.0, 1.0));
    vec3 col = mix(wingCol, litBody, body);
    float alpha = clamp((body * 0.94 + wingMask * (0.28 + 0.52 * clamp(sunCatch, 0.0, 1.0))) * vFade, 0.0, 0.96);
    if (alpha < 0.015)
      discard;
    color = vec4(col, alpha);
  } else {
    // Sun-patch midge / pollen bokeh mote: blazing warm gold in direct sun, dim in shade!
    float wingGlint = 0.72 + 0.28 * sin(vPhase * 9.0 + vTint * 18.0);
    float core = exp(-r * r * 11.5);
    float halo = exp(-r * r * 2.8) * 0.45;
    float shape = (core + halo) * wingGlint;

    vec3 warmGold = mix(vec3(2.55, 1.88, 0.76), vec3(2.85, 2.30, 1.25), vTint);
    vec3 shadeSpeck = vec3(0.18, 0.22, 0.20) * skyIrradiance(up, up, sun) * stand.skyT;
    vec3 col = mix(shadeSpeck, warmGold * max(sunCol, vec3(0.35)), smoothstep(0.03, 0.35, lit));
    float alpha = shape * mix(0.08, 0.78, clamp(sunCatch, 0.0, 1.0)) * vFade;
    if (alpha < 0.012)
      discard;
    color = vec4(col, alpha);
  }
}
)GLSL";

class MicroCritterRenderer {
  struct MidgeGpuInstance {
    V3 rel;
    float radiusM;
    float phase;
    float isHoverfly;
    float tint;
    float pad0;
  };
  static_assert(sizeof(MidgeGpuInstance) == 32);

  CritterBubbleSim sim;
  std::unique_ptr<Program> opaqueProg;
  std::unique_ptr<Program> waterStriderProg;
  std::unique_ptr<Program> meniscusProg;
  std::unique_ptr<Program> midgeProg;

  GLuint vao = 0, vbo = 0, ebo = 0, instSsbo = 0;
  GLuint emptyVao = 0, meniscusSsbo = 0, midgeSsbo = 0;
  size_t instCap = 0, meniscusCap = 0, midgeCap = 0;

  std::array<CritterMeshSlice, kArticulatedKindCount> slices{};
  std::vector<CritterGpuInstance> opaqueUpload;
  std::array<uint32_t, kArticulatedKindCount> gpuOffsets{};
  std::array<uint32_t, kArticulatedKindCount> gpuCounts{};
  std::vector<CritterGpuInstance> striderUpload;
  std::vector<MidgeGpuInstance> midgeUpload;

  bool active = false;
  bool initialized = false;

  static V3 toV3(Vec3f v) { return {v.x, v.y, v.z}; }
  static Vec3f fromV3(V3 v) { return {v.x, v.y, v.z}; }

  void ensureInit() {
    if (initialized)
      return;
    CritterMeshBuilder builder;
    slices = builder.buildCatalog();

    glCreateVertexArrays(1, &vao);
    glCreateVertexArrays(1, &emptyVao);
    glCreateBuffers(1, &vbo);
    glCreateBuffers(1, &ebo);
    glCreateBuffers(1, &instSsbo);
    glCreateBuffers(1, &meniscusSsbo);
    glCreateBuffers(1, &midgeSsbo);

    glNamedBufferData(vbo, GLsizeiptr(builder.verts.size() * sizeof(CritterVertex)),
                      builder.verts.data(), GL_STATIC_DRAW);
    glNamedBufferData(ebo, GLsizeiptr(builder.indices.size() * sizeof(uint32_t)),
                      builder.indices.data(), GL_STATIC_DRAW);

    glVertexArrayVertexBuffer(vao, 0, vbo, 0, sizeof(CritterVertex));
    glVertexArrayElementBuffer(vao, ebo);
    glEnableVertexArrayAttrib(vao, 0);
    glVertexArrayAttribFormat(vao, 0, 3, GL_FLOAT, GL_FALSE, 0);
    glVertexArrayAttribBinding(vao, 0, 0);
    glEnableVertexArrayAttrib(vao, 1);
    glVertexArrayAttribFormat(vao, 1, 3, GL_FLOAT, GL_FALSE, 12);
    glVertexArrayAttribBinding(vao, 1, 0);
    glEnableVertexArrayAttrib(vao, 2);
    glVertexArrayAttribFormat(vao, 2, 3, GL_FLOAT, GL_FALSE, 24);
    glVertexArrayAttribBinding(vao, 2, 0);
    glEnableVertexArrayAttrib(vao, 3);
    glVertexArrayAttribFormat(vao, 3, 4, GL_FLOAT, GL_FALSE, 36);
    glVertexArrayAttribBinding(vao, 3, 0);

    instCap = 256;
    meniscusCap = 64;
    midgeCap = 256;
    glNamedBufferData(instSsbo, GLsizeiptr(instCap * sizeof(CritterGpuInstance)),
                      nullptr, GL_DYNAMIC_DRAW);
    glNamedBufferData(meniscusSsbo, GLsizeiptr(meniscusCap * sizeof(CritterGpuInstance)),
                      nullptr, GL_DYNAMIC_DRAW);
    glNamedBufferData(midgeSsbo, GLsizeiptr(midgeCap * sizeof(MidgeGpuInstance)),
                      nullptr, GL_DYNAMIC_DRAW);

    const std::string fragGBuf = buildCritterFragmentSource(true);
    const std::string fragNoGBuf = buildCritterFragmentSource(false);
    opaqueProg = std::make_unique<Program>(critterVertexSource.c_str(), fragGBuf.c_str());
    waterStriderProg = std::make_unique<Program>(critterVertexSource.c_str(), fragNoGBuf.c_str());
    meniscusProg = std::make_unique<Program>(meniscusVertexSource.c_str(), meniscusFragmentSource.c_str());
    midgeProg = std::make_unique<Program>(midgeVertexSource.c_str(), midgeFragmentSource.c_str());
    initialized = true;
  }

public:
  bool enabled = std::getenv("OUTCROP_NO_MICRO_CRITTERS") == nullptr;

  MicroCritterRenderer() { sim.planetRadiusM = double(radius); }
  MicroCritterRenderer(const MicroCritterRenderer &) = delete;
  ~MicroCritterRenderer() {
    if (initialized) {
      GLuint bufs[]{vbo, ebo, instSsbo, meniscusSsbo, midgeSsbo};
      glDeleteBuffers(5, bufs);
      GLuint vaos[]{vao, emptyVao};
      glDeleteVertexArrays(2, vaos);
    }
  }

  bool drawingOpaque() const { return active && !opaqueUpload.empty(); }
  bool drawingWaterOrAirFx() const {
    return active && (!striderUpload.empty() || !midgeUpload.empty());
  }

  void prepare(const RenderFrame &frame, double eyeClearanceM, float dt,
               const Geography &land,
               const std::function<float(Axis)> &groundFn,
               const std::function<float(Axis)> &waterFn,
               const SeasonState &season, float rainWetness,
               float windStrength, bool extremeStorm) {
    active = false;
    opaqueUpload.clear();
    striderUpload.clear();
    midgeUpload.clear();
    gpuCounts.fill(0);

    if (!enabled || eyeClearanceM < -0.5)
      return;

    const Axis eyeDir = normalized(frame.eyeD);
    const double eyeAlt = std::sqrt(inner(frame.eyeD, frame.eyeD)) - double(radius);
    const float eyeWaterH = waterFn(eyeDir);
    const double waterClearanceM = eyeAlt - double(eyeWaterH);
    const double effectiveClearance = std::min(eyeClearanceM, waterClearanceM);

    // Strictly zero CPU/GPU work beyond 5.0 m clearance or underwater!
    if (effectiveClearance > kMaxEyeClearanceM || waterClearanceM < -0.05) {
      if (sim.activeCount() > 0)
        sim.clear();
      return;
    }

    ensureInit();

    const float weatherCalm =
        1.f - std::clamp(rainWetness * 0.72f + (extremeStorm ? 0.85f : 0.f) +
                             std::max(0.f, windStrength - 0.9f) * 0.32f,
                         0.f, 1.f);
    const float snowpackM = season.climate.snowpackM;
    const V3 sunDir = frame.sun;

    auto sampleHeight = [&](int face, double uM, double vM, float &gH, float &wH,
                            Vec3f &surfN) {
      double ux, uy, uz;
      unprojectFromCubeMetres(face, uM, vM, double(radius), ux, uy, uz);
      const Axis pDir{ux, uy, uz};
      const V3 pDirF = pDir.render();
      gH = groundFn(pDir);
      wH = waterFn(pDir);
      constexpr double epsM = 0.08;
      double ux2, uy2, uz2, vx2, vy2, vz2;
      unprojectFromCubeMetres(face, uM + epsM, vM, double(radius), ux2, uy2, uz2);
      unprojectFromCubeMetres(face, uM, vM + epsM, double(radius), vx2, vy2, vz2);
      const Axis dU{ux2, uy2, uz2}, dV{vx2, vy2, vz2};
      const Axis pC = pDir * (double(radius) + double(gH));
      const Axis pU = dU * (double(radius) + double(groundFn(dU)));
      const Axis pV = dV * (double(radius) + double(groundFn(dV)));
      V3 n = cross((pU - pC).render(), (pV - pC).render());
      float l2 = dot(n, n);
      n = l2 > 1e-12f ? n * (1.f / std::sqrt(l2)) : pDirF;
      if (dot(n, pDirF) < 0.f)
        n = n * -1.f;
      surfN = fromV3(n);
    };

    auto probeEcology = [&](int face, double uM, double vM) -> EcologyProbe {
      EcologyProbe e{};
      sampleHeight(face, uM, vM, e.groundH, e.waterH, e.surfNormal);
      double ux, uy, uz;
      unprojectFromCubeMetres(face, uM, vM, double(radius), ux, uy, uz);
      const Axis pDir{ux, uy, uz};
      const V3 pDirF = pDir.render();
      const float waterClear = e.groundH - e.waterH;
      e.slope = std::clamp(1.f - dot(toV3(e.surfNormal), pDirF), 0.f, 1.f);
      const auto gs = land.groundSample(pDir, 0.25f);
      e.sunExposure = std::clamp(dot(toV3(e.surfNormal), sunDir), 0.f, 1.f);
      e.moisture = std::clamp(std::max(gs.trait.z, gs.zone.x * 0.72f), 0.f, 1.f);
      // Classify surrounding biome using non-negative shoreline clearance when
      // probing shallow water cells so calm estuaries, creeks & tidepools
      // retain their riparian/woodland/jungle identity instead of zeroing out!
      const float biomeClear =
          (waterClear < 0.f && waterClear > -3.5f) ? 0.04f : waterClear;
      e.biome = micro_detail::classifyBiome(
          std::abs(pDirF.z), dot(pDirF, jungleRegion()),
          dot(pDirF, mountainRegion()), std::max(e.groundH, e.waterH), biomeClear,
          gs.zone.x, gs.zone.y, gs.zone.z, gs.cover.z, gs.cover.x,
          e.slope, snowpackM);
      // Calm water in sheltered shallows/creeks/estuaries; damped in deeper open water
      const float depthCalm = 1.f - smoothstep01(1.6f, 3.4f, std::max(0.f, -waterClear));
      e.waterCalm = weatherCalm * (0.42f + 0.58f * depthCalm);
      return e;
    };

    const CubeCellCoord eyeCube = projectToCubeMetres(
        eyeDir.x, eyeDir.y, eyeDir.z, double(radius));
    sim.step(eyeCube, eyeClearanceM, waterClearanceM, dt, frame.time,
             probeEcology, sampleHeight);

    if (sim.agents.empty())
      return;

    const float maxDist2 = (kFadeEndM + 0.08f) * (kFadeEndM + 0.08f);
    std::array<std::vector<CritterGpuInstance>, kArticulatedKindCount> byKind{};

    for (const auto &a : sim.agents) {
      if (a.tuckScale <= 0.01f)
        continue;
      const Axis wPos{a.worldPos.x, a.worldPos.y, a.worldPos.z};
      const V3 rel = (wPos - frame.eyeD).render();
      const float d2 = dot(rel, rel);
      if (d2 > maxDist2 || d2 < 0.001f)
        continue;
      if (dot(rel, frame.forward) < -0.35f)
        continue;

      if (a.kind == CritterKind::SunMidge || a.kind == CritterKind::Hoverfly) {
        const bool isHf = (a.kind == CritterKind::Hoverfly);
        const float radM = (isHf ? 0.0155f : 0.0072f) * a.scale;
        midgeUpload.push_back({rel, radM, a.animPhase, isHf ? 1.f : 0.f,
                               a.speciesTint, 0.f});
      } else if (a.kind == CritterKind::WaterStrider) {
        striderUpload.push_back({rel, a.scale * a.tuckScale, toV3(a.right),
                                 a.animPhase, toV3(a.up), a.gaitAmp,
                                 toV3(a.forward), a.speciesTint, 0.f,
                                 a.biomeDryness, a.rippleAge, 0.f});
      } else {
        const int ki = int(a.kind);
        byKind[ki].push_back({rel, a.scale * a.tuckScale, toV3(a.right),
                              a.animPhase, toV3(a.up), a.gaitAmp,
                              toV3(a.forward), a.speciesTint, float(ki),
                              a.biomeDryness, a.rippleAge, 0.f});
      }
    }

    // Pack land/air opaque articulated critters (indices 1..5)
    for (int k = 1; k < kArticulatedKindCount; ++k) {
      gpuOffsets[k] = uint32_t(opaqueUpload.size());
      gpuCounts[k] = uint32_t(byKind[k].size());
      opaqueUpload.insert(opaqueUpload.end(), byKind[k].begin(), byKind[k].end());
    }

    if (opaqueUpload.empty() && striderUpload.empty() && midgeUpload.empty())
      return;

    if (!opaqueUpload.empty()) {
      if (opaqueUpload.size() > instCap) {
        instCap = std::max<size_t>(opaqueUpload.size() + 64, instCap * 2);
        glNamedBufferData(instSsbo, GLsizeiptr(instCap * sizeof(CritterGpuInstance)),
                          nullptr, GL_DYNAMIC_DRAW);
      }
      glNamedBufferSubData(instSsbo, 0,
                           GLsizeiptr(opaqueUpload.size() * sizeof(CritterGpuInstance)),
                           opaqueUpload.data());
    }
    if (!striderUpload.empty()) {
      if (striderUpload.size() > meniscusCap) {
        meniscusCap = std::max<size_t>(striderUpload.size() + 32, meniscusCap * 2);
        glNamedBufferData(meniscusSsbo, GLsizeiptr(meniscusCap * sizeof(CritterGpuInstance)),
                          nullptr, GL_DYNAMIC_DRAW);
      }
      glNamedBufferSubData(meniscusSsbo, 0,
                           GLsizeiptr(striderUpload.size() * sizeof(CritterGpuInstance)),
                           striderUpload.data());
    }
    if (!midgeUpload.empty()) {
      if (midgeUpload.size() > midgeCap) {
        midgeCap = std::max<size_t>(midgeUpload.size() + 64, midgeCap * 2);
        glNamedBufferData(midgeSsbo, GLsizeiptr(midgeCap * sizeof(MidgeGpuInstance)),
                          nullptr, GL_DYNAMIC_DRAW);
      }
      glNamedBufferSubData(midgeSsbo, 0,
                           GLsizeiptr(midgeUpload.size() * sizeof(MidgeGpuInstance)),
                           midgeUpload.data());
    }

    active = true;
  }

  // Pass 1 (Opaque GBuffer): Butterflies, Dragonflies, Ground Beetles, Ants & Skinks
  void drawOpaque(const RenderFrame &frame, const SurfaceLighting &light) const {
    if (!active || opaqueUpload.empty())
      return;
    const Matrix proj = sceneProjection(frame);
    gbuffer::drawTargets(true);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(sceneDepthFunc(frame));
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);

    opaqueProg->use();
    light.apply(*opaqueProg, 0);
    opaqueProg->set("projection", proj);
    opaqueProg->set("forwardDir", frame.forward);
    opaqueProg->set("rightDir", frame.right);
    opaqueProg->set("upDir", frame.up);
    opaqueProg->set("fadeRange", kFadeStartM, kFadeEndM);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, instSsbo);
    glBindVertexArray(vao);
    for (int k = 1; k < kArticulatedKindCount; ++k) {
      if (gpuCounts[k] == 0 || slices[k].indexCount == 0)
        continue;
      opaqueProg->set("baseInstanceOffset", int(gpuOffsets[k]));
      glDrawElementsInstanced(
          GL_TRIANGLES, GLsizei(slices[k].indexCount), GL_UNSIGNED_INT,
          reinterpret_cast<void *>(size_t(slices[k].firstIndex) * sizeof(uint32_t)),
          GLsizei(gpuCounts[k]));
    }
    glBindVertexArray(0);
    gbuffer::drawTargets(false);
  }

  // Pass 2 (Post-Water sceneFbo): Water Striders + Capillary Meniscus Ripples +
  // Shadow-Coupled Sun-Patch Midge/Pollen Swirls & Hoverflies.
  void drawWaterAndAirFx(const RenderFrame &frame,
                         const SurfaceLighting &light) const {
    if (!active || (striderUpload.empty() && midgeUpload.empty()))
      return;
    const Matrix proj = sceneProjection(frame);
    gbuffer::drawTargets(false);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(sceneDepthFunc(frame));
    glDisable(GL_CULL_FACE);

    // 2a. Water Strider 6-legged opaque bodies directly atop rendered water surface
    if (!striderUpload.empty() && slices[int(CritterKind::WaterStrider)].indexCount > 0) {
      glDepthMask(GL_TRUE);
      glDisable(GL_BLEND);
      waterStriderProg->use();
      light.apply(*waterStriderProg, 0);
      waterStriderProg->set("projection", proj);
      waterStriderProg->set("forwardDir", frame.forward);
      waterStriderProg->set("rightDir", frame.right);
      waterStriderProg->set("upDir", frame.up);
      waterStriderProg->set("fadeRange", kFadeStartM, kFadeEndM);
      waterStriderProg->set("baseInstanceOffset", 0);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, meniscusSsbo);
      glBindVertexArray(vao);
      const auto &sl = slices[int(CritterKind::WaterStrider)];
      glDrawElementsInstanced(
          GL_TRIANGLES, GLsizei(sl.indexCount), GL_UNSIGNED_INT,
          reinterpret_cast<void *>(size_t(sl.firstIndex) * sizeof(uint32_t)),
          GLsizei(striderUpload.size()));
      glBindVertexArray(0);

      // 2b. Capillary meniscus contact dimples & expanding ring ripples
      glDepthMask(GL_FALSE);
      glEnable(GL_BLEND);
      glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
      meniscusProg->use();
      light.apply(*meniscusProg, 0);
      meniscusProg->set("projection", proj);
      meniscusProg->set("forwardDir", frame.forward);
      meniscusProg->set("rightDir", frame.right);
      meniscusProg->set("upDir", frame.up);
      meniscusProg->set("fadeRange", kFadeStartM, kFadeEndM);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, meniscusSsbo);
      glBindVertexArray(emptyVao);
      glDrawArraysInstanced(GL_TRIANGLES, 0, 6, GLsizei(striderUpload.size()));
      glBindVertexArray(0);
    }

    // 2c. Shadow-coupled sun-patch midge/pollen swirls & tiny hoverflies
    if (!midgeUpload.empty()) {
      glDepthMask(GL_FALSE);
      glEnable(GL_BLEND);
      glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
      midgeProg->use();
      light.apply(*midgeProg, 0);
      midgeProg->set("projection", proj);
      midgeProg->set("forwardDir", frame.forward);
      midgeProg->set("rightDir", frame.right);
      midgeProg->set("upDir", frame.up);
      midgeProg->set("radialUp", normalized(frame.eyeD).render());
      midgeProg->set("fadeRange", kFadeStartM, kFadeEndM);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, midgeSsbo);
      glBindVertexArray(emptyVao);
      glDrawArraysInstanced(GL_TRIANGLES, 0, 6, GLsizei(midgeUpload.size()));
      glBindVertexArray(0);
    }

    glDisable(GL_BLEND);
    glDepthMask(GL_TRUE);
  }
};

#endif // PLANET_MICRO_CRITTERS_CPU_ONLY
} // namespace planet::micro_critters
