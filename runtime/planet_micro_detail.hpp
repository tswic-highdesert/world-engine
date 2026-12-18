#pragma once
#include "asset_paths.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#ifndef PLANET_MICRO_DETAIL_CPU_ONLY
#include "planet_foliage_tips.hpp"
#include "planet_geography.hpp"
#include "planet_seasons.hpp"
#include "planet_surface_shaders.hpp"
#endif
#if !defined(PLANET_MICRO_DETAIL_CPU_ONLY) || defined(PLANET_MICRO_SPECIMEN_PACKAGES)
#include "pbr_asset.hpp"
#include <filesystem>
#endif

// Stage 2: Camera-local 0.05 m - 4.0 m deterministic procedural micro-detail
// scatter bubble & macro surface optics. Zero planet-wide memory: every cell
// inside the 4.2 m ring around the camera is hashed deterministically from
// world cube-face coordinates, biome factors, slope, moisture and sun exposure,
// with smooth distance scale fade-out (3.0 m - 4.2 m) for zero pop-in.
namespace planet::micro_detail {

inline constexpr float kBubbleMinDistM = 0.05f;
inline constexpr float kFadeStartM = 3.0f;
inline constexpr float kFadeEndM = 4.2f;
inline constexpr double kCellSizeM = 0.26;
inline constexpr double kMaxEyeClearanceM = 4.65;

enum class MeshKind : uint8_t {
  PineNeedleTwigCluster = 0,
  BarkChipFlake,
  MiniShelfFungiSprout,
  MossSporophyteStalks,
  DampPebbleCluster,
  DewBladeSprout,
  GritPebbleScatter,
  DesiccationCurl,
  LichenFleckCluster,
  DryGrassHusk,
  WetRiverPebbleCluster,
  ShellBarnacleCluster,
  Count
};

inline constexpr int kMeshKindCount = int(MeshKind::Count);

struct BiomeFactors {
  float woodland = 0.f;
  float jungle = 0.f;
  float desert = 0.f;
  float highlands = 0.f;
  float riparianCoast = 0.f;
  float saltPan = 0.f;
  float snow = 0.f;
};

struct MicroPropSelection {
  MeshKind kind = MeshKind::DampPebbleCluster;
  float scale = 1.f;
  float wetness = 0.f;
  float dewStrength = 0.f;
  float tintSeed = 0.f;
  float saltMode = 0.f;   // 0 = warm mud curl, 1 = bright crystalline halite salt curl
  float alignToNormal = 0.9f;
  float yawRad = 0.f;
  float sinkM = 0.002f;
  bool valid = false;
};

inline float smoothstep01(float lo, float hi, float v) {
  if (hi <= lo)
    return v >= hi ? 1.f : 0.f;
  float t = std::clamp((v - lo) / (hi - lo), 0.f, 1.f);
  return t * t * (3.f - 2.f * t);
}

// Smooth distance fade-out weight: 1.0 inside fadeStartM, strictly 0.0 at >= fadeEndM.
inline float distanceFadeWeight(float distM, float fadeStartM = kFadeStartM,
                                float fadeEndM = kFadeEndM) {
  if (!(distM >= 0.f))
    return 0.f;
  if (distM <= fadeStartM)
    return 1.f;
  if (distM >= fadeEndM)
    return 0.f;
  return 1.f - smoothstep01(fadeStartM, fadeEndM, distM);
}

// Deterministic SplitMix32 / Murmur3 finalizer for world-anchored cell hashing.
inline uint32_t mixHash32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

inline uint32_t hashWorldCell(int face, int64_t cx, int64_t cz, uint32_t slot,
                              uint32_t seed = 0x51a7c391u) {
  uint64_t ux = uint64_t(cx);
  uint64_t uz = uint64_t(cz);
  uint32_t h = seed ^ (uint32_t(face & 7) * 0x9e3779b9u) ^ (slot * 0x85ebca6bu);
  h = mixHash32(h ^ uint32_t(ux) ^ uint32_t(ux >> 32) * 0xc2b2ae35u);
  h = mixHash32(h ^ (uint32_t(uz) * 0x27d4eb2fu) ^ uint32_t(uz >> 32));
  return h;
}

inline float hashFloat01(uint32_t h, uint32_t channel) {
  uint32_t v = mixHash32(h ^ (channel * 0x9e3779b9u + 0x165667b1u));
  return float(v >> 8) * (1.f / 16777216.f);
}

// Deterministic cube-face tangent coordinates (in metres on a sphere of radiusR).
struct CubeCellCoord {
  int face = 0;
  double uM = 0.0;
  double vM = 0.0;
};

inline CubeCellCoord projectToCubeMetres(double dx, double dy, double dz,
                                         double radiusM) {
  double ax = std::abs(dx), ay = std::abs(dy), az = std::abs(dz);
  CubeCellCoord c{};
  if (ax >= ay && ax >= az) {
    c.face = dx >= 0.0 ? 0 : 1;
    double inv = radiusM / std::max(ax, 1e-12);
    c.uM = (dx >= 0.0 ? -dz : dz) * inv;
    c.vM = dy * inv;
  } else if (ay >= ax && ay >= az) {
    c.face = dy >= 0.0 ? 2 : 3;
    double inv = radiusM / std::max(ay, 1e-12);
    c.uM = dx * inv;
    c.vM = (dy >= 0.0 ? -dz : dz) * inv;
  } else {
    c.face = dz >= 0.0 ? 4 : 5;
    double inv = radiusM / std::max(az, 1e-12);
    c.uM = (dz >= 0.0 ? dx : -dx) * inv;
    c.vM = dy * inv;
  }
  return c;
}

inline void unprojectFromCubeMetres(int face, double uM, double vM,
                                    double radiusM, double &ox, double &oy,
                                    double &oz) {
  double u = uM / std::max(radiusM, 1.0);
  double v = vM / std::max(radiusM, 1.0);
  double x = 0.0, y = 0.0, z = 0.0;
  switch (face) {
    case 0: x = 1.0; y = v; z = -u; break;
    case 1: x = -1.0; y = v; z = u; break;
    case 2: x = u; y = 1.0; z = -v; break;
    case 3: x = u; y = -1.0; z = v; break;
    case 4: x = u; y = v; z = 1.0; break;
    default: x = -u; y = v; z = -1.0; break;
  }
  double invLen = 1.0 / std::sqrt(x * x + y * y + z * z);
  ox = x * invLen;
  oy = y * invLen;
  oz = z * invLen;
}

// Compute biome factors from planetary sample values (matches terrain shader law).
inline BiomeFactors classifyBiome(float latAbs, float jungleAlign,
                                  float highlandAlign, float elevationM,
                                  float waterClearanceM, float wet, float dry,
                                  float belt, float evaporiteCover,
                                  float duneCover, float slope, float snowpackM) {
  BiomeFactors b{};
  b.snow = smoothstep01(0.015f, 0.08f, snowpackM);

  const float aboveSea = smoothstep01(-0.08f, 0.25f, waterClearanceM);
  const float nearWater =
      smoothstep01(-0.08f, 0.02f, waterClearanceM) *
      (1.f - smoothstep01(1.8f, 5.2f, waterClearanceM));
  b.riparianCoast = nearWater * (1.f - 0.85f * b.snow);

  const float tropical = smoothstep01(0.92f, 0.985f, jungleAlign);
  b.jungle = tropical * smoothstep01(0.22f, 0.55f, wet) *
             (1.f - smoothstep01(700.f, 1250.f, elevationM)) * aboveSea *
             (1.f - b.snow);

  const float arid = std::max(smoothstep01(0.46f, 0.76f, dry), duneCover * 0.85f);
  b.desert = arid * smoothstep01(1.5f, 9.f, elevationM) * aboveSea * (1.f - b.snow);
  b.saltPan = b.desert * smoothstep01(0.14f, 0.50f, evaporiteCover) *
              (1.f - smoothstep01(0.18f, 0.42f, slope));

  const float alpine = smoothstep01(0.84f, 0.95f, highlandAlign) *
                       smoothstep01(0.08f, 0.24f, belt);
  b.highlands = std::max(alpine, smoothstep01(680.f, 1080.f, elevationM) *
                                     (1.f - b.desert) * (1.f - b.jungle)) *
                aboveSea * (1.f - 0.75f * b.snow);

  const float north = smoothstep01(0.40f, 0.55f, latAbs);
  const float montane = std::max(
      smoothstep01(720.f, 940.f, elevationM) * smoothstep01(0.40f, 0.60f, wet),
      smoothstep01(860.f, 1020.f, elevationM) * (1.f - smoothstep01(0.15f, 0.40f, dry)));
  b.woodland = std::max(north, montane) * (1.f - alpine) * (1.f - tropical) *
               (1.f - smoothstep01(0.46f, 0.62f, dry)) *
               smoothstep01(2.5f, 16.f, elevationM) *
               (1.f - smoothstep01(1220.f, 1460.f, elevationM)) *
               aboveSea * (1.f - b.snow);

  // Fallback for temperate mundane spots outside named zones so every patch of
  // ordinary dry/moist earth gets subtle natural micro-detail.
  float total = b.woodland + b.jungle + b.desert + b.highlands + b.riparianCoast;
  if (total < 0.25f && aboveSea > 0.2f) {
    float fill = (0.25f - total) * aboveSea * (1.f - b.snow);
    if (dry > wet)
      b.desert += fill * 0.6f, b.highlands += fill * 0.4f;
    else
      b.woodland += fill;
  }
  return b;
}

// Deterministic biome-gated micro-prop selection from cell hash & local ecology.
inline MicroPropSelection selectMicroProp(uint32_t h, const BiomeFactors &b,
                                          float slope, float moisture,
                                          float sunExposure,
                                          float waterClearanceM) {
  MicroPropSelection out{};
  if (waterClearanceM < -0.07f || slope > 0.78f)
    return out;

  const float uOcc = hashFloat01(h, 0u);
  const float uPick = hashFloat01(h, 1u);
  const float uScale = hashFloat01(h, 2u);
  const float uYaw = hashFloat01(h, 3u);
  const float uTint = hashFloat01(h, 4u);

  const float damp = std::clamp(moisture, 0.f, 1.f);
  const float sun = std::clamp(sunExposure, 0.f, 1.f);
  const float flat = 1.f - smoothstep01(0.20f, 0.52f, slope);
  const float steepRock = smoothstep01(0.22f, 0.56f, slope);

  // Snow thins out ground scatter to sparse exposed twigs/lichen.
  const float snowKeep = 1.f - 0.88f * b.snow;
  const float baseDensity =
      std::clamp(0.46f + 0.34f * std::max({b.woodland, b.jungle, b.riparianCoast}) +
                     0.26f * std::max(b.desert, b.highlands) + 0.12f * b.saltPan,
                 0.22f, 0.92f) *
      snowKeep * (0.45f + 0.55f * flat + 0.25f * steepRock);
  if (uOcc > baseDensity)
    return out;

  // Compute non-negative weights per MeshKind gated strictly by biome & ecology.
  std::array<float, kMeshKindCount> w{};
  const float forestW = std::max(b.woodland, b.jungle);
  const float dryFloor = smoothstep01(0.06f, 0.35f, waterClearanceM);

  // Woodland / Jungle micro-props
  if (forestW > 0.02f && dryFloor > 0.02f) {
    const float fw = forestW * dryFloor;
    w[int(MeshKind::PineNeedleTwigCluster)] =
        fw * flat * (1.15f * b.woodland + 0.75f * b.jungle);
    w[int(MeshKind::BarkChipFlake)] =
        fw * flat * (0.85f * b.woodland + 0.95f * b.jungle);
    w[int(MeshKind::MiniShelfFungiSprout)] =
        fw * (0.35f + 1.10f * damp) * (0.55f + 0.45f * (1.f - sun)) *
        (0.55f * b.woodland + 1.05f * b.jungle);
    w[int(MeshKind::MossSporophyteStalks)] =
        fw * (0.40f + 1.25f * damp) * (0.80f * b.woodland + 1.15f * b.jungle);
    w[int(MeshKind::DampPebbleCluster)] =
        fw * flat * (0.55f + 0.55f * damp);
    w[int(MeshKind::DewBladeSprout)] =
        fw * flat * (0.35f + 0.95f * damp) * (0.50f + 0.75f * sun);
  }

  // Desert / Highlands micro-props
  if (b.desert > 0.02f && dryFloor > 0.02f) {
    const float nonSalt = 1.f - smoothstep01(0.12f, 0.42f, b.saltPan);
    const float saltOnly = smoothstep01(0.14f, 0.45f, b.saltPan);
    w[int(MeshKind::GritPebbleScatter)] +=
        b.desert * flat * (1.25f * nonSalt + 0.35f * saltOnly);
    // Curled crystalline salt-crust flakes on evaporite pans (never boxy dishes on pure dune sand!).
    w[int(MeshKind::DesiccationCurl)] +=
        b.desert * flat * (2.65f * saltOnly + 0.06f * nonSalt * damp);
    w[int(MeshKind::DryGrassHusk)] +=
        b.desert * flat * (0.48f * nonSalt) * (1.f - smoothstep01(0.08f, 0.25f, b.saltPan));
    w[int(MeshKind::LichenFleckCluster)] +=
        b.desert * steepRock * 0.70f * nonSalt;
  }
  if (b.highlands > 0.02f && dryFloor > 0.02f) {
    w[int(MeshKind::GritPebbleScatter)] += b.highlands * flat * 1.05f;
    w[int(MeshKind::LichenFleckCluster)] +=
        b.highlands * (0.45f + 1.55f * steepRock);
    w[int(MeshKind::DryGrassHusk)] += b.highlands * flat * 0.65f;
    w[int(MeshKind::MossSporophyteStalks)] += b.highlands * damp * 0.35f;
  }
  // Steep rock ledges in woodland/jungle also host lichen flecks.
  if (forestW > 0.05f && steepRock > 0.15f) {
    w[int(MeshKind::LichenFleckCluster)] += forestW * steepRock * 1.15f;
  }

  // Riparian / Coast micro-props
  if (b.riparianCoast > 0.02f) {
    const float edgeZone =
        smoothstep01(-0.07f, 0.05f, waterClearanceM) *
        (1.f - smoothstep01(1.4f, 4.2f, waterClearanceM));
    w[int(MeshKind::WetRiverPebbleCluster)] +=
        b.riparianCoast * (0.85f + 1.35f * edgeZone) * (0.45f + 0.55f * flat);
    w[int(MeshKind::ShellBarnacleCluster)] +=
        b.riparianCoast * (0.45f + 1.15f * edgeZone + 0.55f * steepRock);
    if (waterClearanceM > 0.12f) {
      w[int(MeshKind::DampPebbleCluster)] += b.riparianCoast * flat * 0.45f;
      w[int(MeshKind::DesiccationCurl)] +=
          b.riparianCoast * flat * (1.f - damp) * 0.25f;
    }
  }

  float sumW = 0.f;
  for (float v : w)
    sumW += v;
  if (sumW <= 1e-5f)
    return out;

  float target = uPick * sumW;
  int chosen = 0;
  float accum = 0.f;
  for (int i = 0; i < kMeshKindCount; ++i) {
    accum += w[i];
    if (target <= accum || i == kMeshKindCount - 1) {
      chosen = i;
      break;
    }
  }

  out.kind = MeshKind(chosen);
  out.yawRad = uYaw * 6.2831853f;
  out.tintSeed = uTint;
  out.saltMode =
      (out.kind == MeshKind::DesiccationCurl)
          ? smoothstep01(0.12f, 0.48f, b.saltPan)
          : 0.f;
  out.wetness = std::clamp(
      std::max(damp * (1.f - 0.65f * b.desert),
               b.riparianCoast * (1.f - smoothstep01(0.25f, 2.2f, waterClearanceM))),
      0.f, 1.f);
  out.dewStrength =
      (out.kind == MeshKind::MossSporophyteStalks ||
       out.kind == MeshKind::DewBladeSprout ||
       out.kind == MeshKind::MiniShelfFungiSprout)
          ? std::clamp((0.35f + 0.65f * damp) * (0.45f + 0.55f * sun) * (1.f - b.desert),
                       0.f, 1.f)
          : 0.f;

  switch (out.kind) {
    case MeshKind::PineNeedleTwigCluster:
      out.scale = 0.78f + 0.58f * uScale;
      out.alignToNormal = 0.94f;
      out.sinkM = 0.002f;
      break;
    case MeshKind::BarkChipFlake:
      out.scale = 0.72f + 0.65f * uScale;
      out.alignToNormal = 0.96f;
      out.sinkM = 0.002f;
      break;
    case MeshKind::MiniShelfFungiSprout:
      out.scale = 0.70f + 0.62f * uScale;
      out.alignToNormal = 0.30f; // Grow mostly upright toward sky
      out.sinkM = 0.003f;
      break;
    case MeshKind::MossSporophyteStalks:
      out.scale = 0.76f + 0.54f * uScale;
      out.alignToNormal = 0.45f;
      out.sinkM = 0.003f;
      break;
    case MeshKind::DampPebbleCluster:
      out.scale = 0.72f + 0.66f * uScale;
      out.alignToNormal = 0.92f;
      out.sinkM = 0.004f;
      break;
    case MeshKind::DewBladeSprout:
      out.scale = 0.75f + 0.55f * uScale;
      out.alignToNormal = 0.28f;
      out.sinkM = 0.002f;
      break;
    case MeshKind::GritPebbleScatter:
      out.scale = 0.62f + 0.58f * uScale;
      out.alignToNormal = 0.96f;
      out.sinkM = 0.0045f; // Half-embedded in windblown sand ripples!
      break;
    case MeshKind::DesiccationCurl:
      out.scale = 0.80f + 0.62f * uScale;
      out.alignToNormal = 0.98f;
      out.sinkM = 0.0000f; // Skirt tucks into pan; dish center stays solidly above ground
      break;
    case MeshKind::LichenFleckCluster:
      out.scale = 0.72f + 0.62f * uScale;
      out.alignToNormal = 1.0f;
      out.sinkM = 0.001f;
      break;
    case MeshKind::DryGrassHusk:
      out.scale = 0.78f + 0.56f * uScale;
      out.alignToNormal = 0.35f;
      out.sinkM = 0.002f;
      break;
    case MeshKind::WetRiverPebbleCluster:
      out.scale = 0.88f + 0.78f * uScale;
      out.alignToNormal = 0.96f;
      out.sinkM = 0.005f;
      break;
    case MeshKind::ShellBarnacleCluster:
      out.scale = 0.82f + 0.68f * uScale;
      out.alignToNormal = 0.96f;
      out.sinkM = 0.0025f;
      break;
    default:
      break;
  }
  out.valid = true;
  return out;
}

// =============================================================================
// Stage 2B: cooked photogrammetry micro-specimens
// =============================================================================
// Five compact specimens cooked by scripts/cook_micro_specimens.py replace the
// matching procedural stamps. Each package carries two LODs and one material
// with albedo, normal and ORM maps. A missing or invalid package leaves its
// procedural stamp in place, so headless runs and tests never depend on it.
enum class SpecimenId : uint8_t {
  DesertPebbleCluster = 0,
  CrackedSaltPlate,
  WoodlandBarkFlake,
  MicroShelfFungus,
  RiverCobbleWet,
  Count
};

inline constexpr int kSpecimenCount = int(SpecimenId::Count);
inline constexpr int kSpecimenLods = 2;
// LOD0 inside this distance, LOD1 out to the end of the bubble.
inline constexpr float kSpecimenLod1DistM = 1.4f;
// Cooked vertices use material ids from here up: 16 + 2 * specimen + tangent sign bit.
inline constexpr int kSpecimenMaterialBase = 16;
inline constexpr uint32_t kSpecimenLod0MinTris = 600, kSpecimenLod0MaxTris = 1800;
inline constexpr uint32_t kSpecimenLod1MinTris = 200, kSpecimenLod1MaxTris = 500;
inline constexpr int kDrawBucketCount = kMeshKindCount + kSpecimenCount * kSpecimenLods;

struct SpecimenSpec {
  const char *slug;
  float footprintM; // widest horizontal extent at instance scale 1.0
};

inline constexpr std::array<SpecimenSpec, kSpecimenCount> kSpecimenSpecs{{
    {"desert-pebble-cluster", 0.072f},
    {"cracked-salt-plate", 0.105f},
    {"woodland-bark-flake", 0.100f},
    {"micro-shelf-fungus", 0.115f},
    {"river-cobble-wet", 0.120f},
}};

// Kept-stamp share for mini fungi: half the clusters stay capped mushrooms so
// the floor keeps both forms; the rest become bracket fungus on bark.
inline constexpr float kFungusSpecimenShare = 0.5f;

// Which specimen replaces a procedural stamp, or -1 to keep the stamp.
// Mud desiccation curls stay procedural; only halite curls become salt plates.
// `variant` is the instance's uniform hash in [0, 1).
inline int specimenFor(MeshKind kind, float saltMode, float variant = 0.f) {
  switch (kind) {
  case MeshKind::GritPebbleScatter:
    return int(SpecimenId::DesertPebbleCluster);
  case MeshKind::DesiccationCurl:
    return saltMode >= 0.5f ? int(SpecimenId::CrackedSaltPlate) : -1;
  case MeshKind::BarkChipFlake:
    return int(SpecimenId::WoodlandBarkFlake);
  case MeshKind::MiniShelfFungiSprout:
    return variant < kFungusSpecimenShare ? int(SpecimenId::MicroShelfFungus) : -1;
  case MeshKind::WetRiverPebbleCluster:
  case MeshKind::DampPebbleCluster:
    return int(SpecimenId::RiverCobbleWet);
  default:
    return -1;
  }
}

inline int specimenLod(float distM) { return distM < kSpecimenLod1DistM ? 0 : 1; }

// Draw bucket for one instance: its procedural kind, or a specimen LOD when
// that specimen loaded (bit set in readyMask).
inline int drawBucket(MeshKind kind, float saltMode, float distM, uint32_t readyMask,
                      float variant = 0.f) {
  const int s = specimenFor(kind, saltMode, variant);
  if (s >= 0 && ((readyMask >> unsigned(s)) & 1u))
    return kMeshKindCount + s * kSpecimenLods + specimenLod(distM);
  return int(kind);
}

#if !defined(PLANET_MICRO_DETAIL_CPU_ONLY) || defined(PLANET_MICRO_SPECIMEN_PACKAGES)
inline std::filesystem::path specimenPath(const std::filesystem::path &root, int specimen) {
  return root / (std::string(kSpecimenSpecs[size_t(specimen)].slug) + ".pbrbin");
}

inline uint32_t specimenLodTris(const pbr_asset::Package &pkg, size_t lod) {
  if (lod >= pkg.lods.size())
    return 0;
  uint32_t tris = 0;
  const auto &range = pkg.lods[lod];
  for (uint32_t i = 0; i < range.submeshCount; ++i)
    tris += pkg.submeshes[range.firstSubmesh + i].indexCount / 3u;
  return tris;
}

// Empty when the package can drive the cooked path; otherwise the reason.
inline std::string specimenPackageProblem(const pbr_asset::Package &pkg, bool needTextures) {
  if (pkg.lods.size() < size_t(kSpecimenLods))
    return "needs two LODs";
  const uint32_t t0 = specimenLodTris(pkg, 0), t1 = specimenLodTris(pkg, 1);
  if (t0 < kSpecimenLod0MinTris || t0 > kSpecimenLod0MaxTris)
    return "LOD0 has " + std::to_string(t0) + " triangles";
  if (t1 < kSpecimenLod1MinTris || t1 > kSpecimenLod1MaxTris)
    return "LOD1 has " + std::to_string(t1) + " triangles";
  if (pkg.materials.size() != 1)
    return "needs exactly one material";
  const auto &m = pkg.materials[0];
  const int32_t maps[3]{m.albedoTex, m.normalTex, m.ormTex};
  for (int32_t t : maps)
    if (t < 0 || size_t(t) >= pkg.textures.size())
      return "needs albedo, normal and ORM maps";
  const auto &first = pkg.textures[size_t(maps[0])];
  for (int32_t t : maps) {
    const auto &tex = pkg.textures[size_t(t)];
    if (tex.width != first.width || tex.height != first.height || tex.width == 0 ||
        (tex.width & (tex.width - 1)) != 0 || tex.width != tex.height)
      return "maps must share one square power-of-two size";
    if (needTextures && tex.pngBytes.empty())
      return "texture payload missing";
  }
  const float wx = pkg.boundsHigh.x - pkg.boundsLow.x;
  const float wz = pkg.boundsHigh.z - pkg.boundsLow.z;
  if (!(std::max(wx, wz) > 0.005f && std::max(wx, wz) < 1.f))
    return "bounds are not a centimetre-scale specimen";
  return {};
}

// Instance frames are left-handed (forward = up x right), so package space is
// mirrored on z before it is placed. Applies to positions, normals and tangents.
inline V3 specimenLocal(V3 v) { return {v.x, v.y, -v.z}; }

// Uniform scale that fits a cooked package to its stamp footprint.
inline float specimenFitScale(const pbr_asset::Package &pkg, int specimen) {
  const float wx = pkg.boundsHigh.x - pkg.boundsLow.x;
  const float wz = pkg.boundsHigh.z - pkg.boundsLow.z;
  return kSpecimenSpecs[size_t(specimen)].footprintM / std::max(std::max(wx, wz), 1e-4f);
}
#endif

// =============================================================================
// Stage 2A: Close-Range (< 6.0 m) Procedural POM & Micro-Relief CPU Mirror
// Mirrors the pure-ALU GLSL POM kernel in runtime/planet_surface_shaders.hpp
// for deterministic unit verification of distance gating, raymarch bounds,
// grazing-angle stability, and biome micro-relief profiles.
// =============================================================================
inline constexpr float kPomFadeStartM = 3.5f;
inline constexpr float kPomFadeEndM = 6.0f;
inline constexpr float kPomMinViewCos = 0.34f;
inline constexpr float kPomDepthSandM = 0.017f;
inline constexpr float kPomDepthSaltM = 0.024f;
inline constexpr float kPomDepthRiparianM = 0.020f;
inline constexpr float kPomDepthForestM = 0.024f;

inline float pomDistanceFade(float distM) {
  if (!(distM >= 0.f))
    return 0.f;
  if (distM <= kPomFadeStartM)
    return 1.f;
  if (distM >= kPomFadeEndM)
    return 0.f;
  return 1.f - smoothstep01(kPomFadeStartM, kPomFadeEndM, distM);
}

struct PomBiomeWeights {
  float sand = 0.f;
  float salt = 0.f;
  float riparian = 0.f;
  float forest = 0.f;
};

struct PomSurfaceDetail {
  float height = 0.5f;
  float cavityAo = 1.f;
  float fissure = 0.f;
  float meniscus = 0.f;
  float crest = 0.f;
};

struct PomMarchResult {
  bool active = false;
  float hitT = 0.f;
  float height = 0.5f;
  float du = 0.f;
  float dv = 0.f;
  float nx = 0.f;
  float ny = 1.f;
  float nz = 0.f;
  float cavityAo = 1.f;
  float fissure = 0.f;
  float meniscus = 0.f;
  float crest = 0.f;
};

inline uint32_t pomHash2D(int32_t ix, int32_t iy, uint32_t salt = 0x51a7c391u) {
  uint32_t hx = uint32_t(ix) * 0x9e3779b9u ^ salt;
  uint32_t hy = uint32_t(iy) * 0x85ebca6bu ^ (salt * 0x27d4eb2fu);
  return mixHash32(hx ^ mixHash32(hy));
}

inline float pomValNoise(float x, float y) {
  float fx = std::floor(x), fy = std::floor(y);
  int32_t ix = int32_t(fx), iy = int32_t(fy);
  float tx = x - fx, ty = y - fy;
  auto q = [](float t) { return t * t * t * (t * (t * 6.f - 15.f) + 10.f); };
  float ux = q(tx), uy = q(ty);
  auto c = [](int32_t ax, int32_t ay) {
    return float(pomHash2D(ax, ay) & 1023u) * (1.f / 1023.f);
  };
  float a = c(ix, iy), b = c(ix + 1, iy), d = c(ix, iy + 1), e = c(ix + 1, iy + 1);
  return (a + (b - a) * ux) + ((d + (e - d) * ux) - (a + (b - a) * ux)) * uy;
}

struct PomVoronoi {
  float edge = 0.5f;
  float dist = 0.5f;
  float cellHash = 0.5f;
};

inline PomVoronoi pomVoronoi(float x, float y) {
  float fx = std::floor(x), fy = std::floor(y);
  int32_t bx = int32_t(fx), by = int32_t(fy);
  float lx = x - fx, ly = y - fy;
  float nearest = 8.f, runnerUp = 9.f, hMin = 0.5f;
  float nearX = 0.f, nearY = 0.f, nextX = 0.f, nextY = 0.f;
  for (int j = -1; j <= 1; ++j) {
    for (int i = -1; i <= 1; ++i) {
      uint32_t h1 = pomHash2D(bx + i, by + j, 0x632be59bu);
      uint32_t h2 = mixHash32(h1 ^ 0x85ebca6bu);
      float jx = float(h1 & 1023u) * (1.f / 1023.f);
      float jy = float(h2 & 1023u) * (1.f / 1023.f);
      float vx = float(i) + 0.12f + 0.76f * jx - lx;
      float vy = float(j) + 0.12f + 0.76f * jy - ly;
      float dd = vx * vx + vy * vy;
      if (dd < nearest) {
        runnerUp = nearest;
        nextX = nearX;
        nextY = nearY;
        nearest = dd;
        nearX = vx;
        nearY = vy;
        hMin = jx;
      } else if (dd < runnerUp) {
        runnerUp = dd;
        nextX = vx;
        nextY = vy;
      }
    }
  }
  float ax = nearX - nextX, ay = nearY - nextY;
  float invL = 1.f / std::max(0.001f, std::sqrt(ax * ax + ay * ay));
  return {0.5f * (runnerUp - nearest) * invL, std::sqrt(nearest), hMin};
}

inline PomSurfaceDetail evaluatePomSurface(float u, float v,
                                           const PomBiomeWeights &rawW,
                                           float windX = 1.f, float windY = 0.f,
                                           float mossAmt = 0.35f,
                                           float wetness = 0.65f) {
  float sum = std::max(0.f, rawW.sand) + std::max(0.f, rawW.salt) +
              std::max(0.f, rawW.riparian) + std::max(0.f, rawW.forest);
  if (sum <= 1e-5f)
    return {};
  float inv = 1.f / sum;
  float wSand = std::max(0.f, rawW.sand) * inv;
  float wSalt = std::max(0.f, rawW.salt) * inv;
  float wRip = std::max(0.f, rawW.riparian) * inv;
  float wFor = std::max(0.f, rawW.forest) * inv;

  // Irrational rotated coordinates matching GLSL kPmRot1 / kPmRot2.
  float r1x = 0.81915f * u - 0.57358f * v;
  float r1y = 0.57358f * u + 0.81915f * v;
  float r2x = 0.42262f * u + 0.90631f * v;
  float r2y = -0.90631f * u + 0.42262f * v;

  PomSurfaceDetail out{};
  out.height = 0.f;
  out.cavityAo = 0.f;
  out.fissure = 0.f;
  out.meniscus = 0.f;
  out.crest = 0.f;

  if (wSand > 1e-4f) {
    float wl = std::max(1e-5f, std::sqrt(windX * windX + windY * windY));
    float wx = windX / wl, wy = windY / wl;
    float cx = -wy, cy = wx;
    float wpx = u * wx + v * wy;
    float wpy = u * cx + v * cy;
    float warp1x = pomValNoise(r1x * 2.f, r1y * 2.f) - 0.5f;
    float warp1y = pomValNoise(r1x * 2.f + 17.1f, r1y * 2.f - 9.3f) - 0.5f;
    float warp2x = pomValNoise(r2x * 7.f + 11.3f, r2y * 7.f - 4.7f) - 0.5f;
    float warp2y = pomValNoise(r2x * 7.f - 13.7f, r2y * 7.f + 21.4f) - 0.5f;
    float sandBend = pomValNoise(r1x - 11.4f, r1y + 5.8f) - 0.5f;
    float pkt = 0.26f + 0.74f * smoothstep01(0.18f, 0.82f,
                    pomValNoise(r2x * 2.f + 0.95f * warp1x, r2y * 2.f + 0.95f * warp1y));
    float forkMix = smoothstep01(0.14f, 0.86f,
                    pomValNoise(r1x * 2.f + 7.2f + 0.85f * warp1x,
                                r1y * 2.f - 3.9f + 0.85f * warp1y));
    float bendA = 1.05f * sandBend + 0.44f * warp1x + 0.14f * warp2x;
    float bendB = -0.88f * sandBend + 0.38f * warp1y - 0.15f * warp2y;
    float phA = 6.2831853f * (3.f * wpx + 9.f * wpy + bendA);
    float phB = 6.2831853f * (-2.f * wpx + 11.f * wpy + bendB);
    float wA = 0.22f + 0.78f * forkMix;
    float wB = 0.22f + 0.78f * (1.f - forkMix);
    float zx = wA * std::cos(phA) + wB * std::cos(phB);
    float zy = wA * std::sin(phA) + wB * std::sin(phB);
    float amp = std::sqrt(zx * zx + zy * zy);
    float invAmp = 1.f / std::max(amp, 1e-4f);
    float ux = zx * invAmp, uy = zy * invAmp;
    float skew = 0.52f * uy;
    float asym = uy * std::cos(skew) + ux * std::sin(skew);
    float env = smoothstep01(0.16f, 0.82f, amp) * pkt;
    float rip = 0.5f + 0.5f * asym * env;
    float gMid = pomValNoise(r1x * 48.f, r1y * 48.f);
    float gFine = pomValNoise(r2x * 140.f, r2y * 140.f);
    float h = std::clamp(0.12f + 0.76f * rip +
                             0.046f * (gMid - 0.5f) + 0.024f * (gFine - 0.5f),
                         0.f, 1.f);
    float ao = std::clamp(0.70f + 0.34f * h, 0.68f, 1.06f);
    out.height += wSand * h;
    out.cavityAo += wSand * ao;
    out.crest += wSand * std::clamp((0.5f + 0.5f * asym) * env, 0.f, 1.f);
  }

  if (wSalt > 1e-4f) {
    float wx1 = pomValNoise(r1x * 2.4f, r1y * 2.4f) - 0.5f;
    float wy1 = pomValNoise(r1x * 2.4f + 17.1f, r1y * 2.4f - 9.3f) - 0.5f;
    float wx2 = pomValNoise(r2x * 8.5f, r2y * 8.5f) - 0.5f;
    float wy2 = pomValNoise(r2x * 8.5f - 13.7f, r2y * 8.5f + 21.4f) - 0.5f;
    PomVoronoi v1 = pomVoronoi((r1x + 0.048f * wx1 + 0.015f * wx2) * 5.4f,
                               (r1y + 0.048f * wy1 + 0.015f * wy2) * 5.4f);
    PomVoronoi v2 = pomVoronoi((r2x + 0.022f * wx2) * 14.5f,
                               (r2y + 0.022f * wy2) * 14.5f);
    float crack1 = 1.f - smoothstep01(0.016f, 0.068f, v1.edge);
    float crack2 = (1.f - smoothstep01(0.014f, 0.058f, v2.edge)) * 0.72f;
    float fiss = std::max(crack1, crack2);
    float rim1 = smoothstep01(0.045f, 0.115f, v1.edge) *
                 (1.f - smoothstep01(0.115f, 0.28f, v1.edge));
    float rim2 = smoothstep01(0.038f, 0.095f, v2.edge) *
                 (1.f - smoothstep01(0.095f, 0.24f, v2.edge)) * 0.55f;
    float rim = std::clamp(std::max(rim1, rim2) * (1.f - fiss), 0.f, 1.f);
    float cr1 = std::abs(pomValNoise(r1x * 38.f, r1y * 38.f) - 0.5f) * 2.f;
    float cr2 = std::abs(pomValNoise(r2x * 115.f, r2y * 115.f) - 0.5f) * 2.f;
    float plateH = 0.54f + 0.12f * v1.cellHash + 0.28f * rim + 0.11f * cr1 + 0.05f * cr2;
    float h = std::clamp(plateH * (1.f - fiss) + (0.04f + 0.07f * cr2) * fiss, 0.f, 1.f);
    float ao = std::clamp(1.f - 0.76f * fiss + 0.08f * rim, 0.22f, 1.08f);
    out.height += wSalt * h;
    out.cavityAo += wSalt * ao;
    out.fissure += wSalt * fiss;
    out.crest += wSalt * rim;
  }

  if (wRip > 1e-4f) {
    float wa = pomValNoise(r1x * 2.6f, r1y * 2.6f) - 0.5f;
    float wb = pomValNoise(r2x * 6.2f + 7.4f, r2y * 6.2f - 5.1f) - 0.5f;
    float siltPh = 6.2831853f * ((r1x + 0.09f * wa + 0.03f * wb) * 8.5f);
    float silt = 0.5f + 0.5f * std::sin(siltPh + 0.35f * std::sin(siltPh));
    float pocket = smoothstep01(0.30f, 0.76f, pomValNoise(r2x * 2.8f, r2y * 2.8f));
    PomVoronoi pv = pomVoronoi((r1x + 0.008f * wb) * 24.f, (r1y + 0.008f * wa) * 24.f);
    float peb = smoothstep01(0.46f, 0.14f, pv.dist);
    float pebCrev = 1.f - smoothstep01(0.02f, 0.11f, pv.edge);
    float grit = pomValNoise(r2x * 92.f, r2y * 92.f);
    float h = std::clamp(0.14f + 0.42f * silt + 0.36f * peb * (0.32f + 0.68f * pocket) -
                             0.14f * pebCrev * pocket + 0.08f * grit,
                         0.f, 1.f);
    float waterThresh = 0.28f + 0.16f * std::clamp(wetness, 0.f, 1.f);
    float men = 1.f - smoothstep01(waterThresh - 0.08f, waterThresh + 0.05f, h);
    float ao = std::clamp(0.58f + 0.46f * h - 0.18f * pebCrev * pocket, 0.36f, 1.06f);
    out.height += wRip * h;
    out.cavityAo += wRip * ao;
    out.meniscus += wRip * men;
  }

  if (wFor > 1e-4f) {
    float wa = pomValNoise(r1x * 3.1f, r1y * 3.1f) - 0.5f;
    float wb = pomValNoise(r2x * 7.8f + 5.3f, r2y * 7.8f - 11.2f) - 0.5f;
    float hummock = pomValNoise(r1x * 5.5f + 0.6f * wa, r1y * 5.5f + 0.6f * wb);
    float sA = 1.f - std::abs(pomValNoise(r1x * 11.f + 0.9f * wb, r1y * 11.f - 0.7f * wa) * 2.f - 1.f);
    float sB = 1.f - std::abs(pomValNoise(r2x * 18.5f - 0.6f * wa, r2y * 18.5f + 0.8f * wb) * 2.f - 1.f);
    float strand = std::max(sA * sA * sA, sB * sB * sB * 0.85f);
    float mossTuft = 0.55f * pomValNoise(r2x * 18.f, r2y * 18.f) +
                     0.45f * pomValNoise(r1x * 68.f, r1y * 68.f);
    float crumbs = 0.60f * pomValNoise(r1x * 28.f, r1y * 28.f) +
                   0.40f * pomValNoise(r2x * 78.f, r2y * 78.f);
    float fineCrumb = pomValNoise(r1x * 195.f, r1y * 195.f);
    float mW = std::clamp(mossAmt + 0.35f * smoothstep01(0.45f, 0.80f, hummock), 0.f, 1.f);
    float h = std::clamp(0.08f + 0.34f * hummock +
                             0.25f * (strand + (mossTuft - strand) * mW) +
                             0.23f * crumbs + 0.10f * fineCrumb,
                         0.f, 1.f);
    float ao = std::clamp(0.36f + 0.72f * smoothstep01(0.12f, 0.78f, h), 0.34f, 1.08f);
    out.height += wFor * h;
    out.cavityAo += wFor * ao;
    out.crest += wFor * strand;
  }

  return out;
}

inline PomMarchResult marchMicroPom(float u, float v, float rangeM,
                                    float viewTanX, float viewTanY,
                                    float viewDotN, const PomBiomeWeights &w,
                                    float windX = 1.f, float windY = 0.f,
                                    float mossAmt = 0.35f,
                                    float wetness = 0.65f) {
  PomMarchResult res{};
  const float fade = pomDistanceFade(rangeM);
  if (fade <= 0.f)
    return res;
  const float sum = std::max(0.f, w.sand) + std::max(0.f, w.salt) +
                    std::max(0.f, w.riparian) + std::max(0.f, w.forest);
  if (sum <= 1e-4f)
    return res;
  const float nv = std::max(0.f, viewDotN);
  const float graze = smoothstep01(0.04f, 0.24f, nv);
  if (graze <= 1e-4f)
    return res;

  const float inv = 1.f / sum;
  const float depth = (std::max(0.f, w.sand) * kPomDepthSandM +
                       std::max(0.f, w.salt) * kPomDepthSaltM +
                       std::max(0.f, w.riparian) * kPomDepthRiparianM +
                       std::max(0.f, w.forest) * kPomDepthForestM) *
                      inv * std::min(1.f, sum) * fade * graze;

  const float invCos = 1.f / std::max(nv, kPomMinViewCos);
  const float maxDu = -viewTanX * invCos * depth;
  const float maxDv = -viewTanY * invCos * depth;

  const int steps = int(std::round(12.f - 7.f * smoothstep01(1.2f, 5.5f, rangeM)));
  float lo = 0.f, hi = 1.f;
  float hHi = 0.f;
  for (int i = 1; i <= steps; ++i) {
    hi = float(i) / float(steps);
    hHi = evaluatePomSurface(u + hi * maxDu, v + hi * maxDv, w, windX, windY, mossAmt, wetness).height;
    if (1.f - hi <= hHi)
      break;
    lo = hi;
  }
  for (int i = 0; i < 3; ++i) {
    float mid = 0.5f * (lo + hi);
    float hm = evaluatePomSurface(u + mid * maxDu, v + mid * maxDv, w, windX, windY, mossAmt, wetness).height;
    if (1.f - mid > hm)
      lo = mid;
    else {
      hi = mid;
      hHi = hm;
    }
  }
  hi = std::clamp(hi, 0.f, 1.f);
  const float hitU = u + hi * maxDu;
  const float hitV = v + hi * maxDv;
  const PomSurfaceDetail hitDet = evaluatePomSurface(hitU, hitV, w, windX, windY, mossAmt, wetness);

  const float eps = 0.0025f;
  const float hL = evaluatePomSurface(hitU - eps, hitV, w, windX, windY, mossAmt, wetness).height;
  const float hR = evaluatePomSurface(hitU + eps, hitV, w, windX, windY, mossAmt, wetness).height;
  const float hD = evaluatePomSurface(hitU, hitV - eps, w, windX, windY, mossAmt, wetness).height;
  const float hU = evaluatePomSurface(hitU, hitV + eps, w, windX, windY, mossAmt, wetness).height;
  const float dHdu = (hR - hL) / (2.f * eps);
  const float dHdv = (hU - hD) / (2.f * eps);

  float nx = -dHdu * depth;
  float nz = -dHdv * depth;
  float ny = 1.f;
  float nLen = std::sqrt(nx * nx + ny * ny + nz * nz);
  res.active = true;
  res.hitT = hi;
  res.height = hitDet.height;
  res.du = hi * maxDu;
  res.dv = hi * maxDv;
  res.nx = nx / nLen;
  res.ny = ny / nLen;
  res.nz = nz / nLen;
  res.cavityAo = hitDet.cavityAo;
  res.fissure = hitDet.fissure;
  res.meniscus = hitDet.meniscus;
  res.crest = hitDet.crest;
  return res;
}

// =============================================================================
// Woodland humus detail: CPU mirror of pmHumus in planet_surface_shaders.hpp
// =============================================================================
// Inside the POM range the woodland floor carries round soil crumbs with damp
// shade between them, a crumbly grain, and needles and leaf stalks lying across them.
// The shader hashes with stampHash and shears the crumb cells with its slow
// warps; this copy keeps the same cells, sizes, profiles and fades so the
// tests can hold the shape of the relief to account.
inline constexpr float kHumusCrumbFadeStartM = 0.0018f; // pixel footprint
inline constexpr float kHumusCrumbFadeEndM = 0.0065f;
inline constexpr float kHumusFibreFadeStartM = 0.0009f;
inline constexpr float kHumusFibreFadeEndM = 0.0034f;
inline constexpr float kHumusMaxReliefMm = 2.4f + 0.42f + 0.45f + 0.80f;

struct HumusDetail {
  float mm = 0.f;                    // relief above the duff, millimetres
  float slopeU = 0.f, slopeV = 0.f;  // metres per metre along u and v
  float crevice = 0.f, crumb = 0.f, fibre = 0.f;
  float tone = 0.5f;
};

struct HumusCell {
  float edge = 0.f, gradX = 0.f, gradY = 0.f, hash = 0.5f;
};

// pmCrumb(): rounded crumbs, one to a hashed cell, each its own size and shape. `edge`
// is 1 on the crown of the crumb over the point and 0 at its rim.
inline HumusCell humusCrumb(float x, float y) {
  const float flx = std::floor(x), fly = std::floor(y);
  const int32_t bx = int32_t(flx), by = int32_t(fly);
  const float fx = x - flx, fy = y - fly;
  HumusCell best{-8.f, 0.f, 0.f, 0.5f};
  for (int j = -1; j <= 1; ++j)
    for (int i = -1; i <= 1; ++i) {
      const uint32_t h = pomHash2D(bx + i, by + j, 0x632be59bu);
      const float jx = float(h & 1023u) * (1.f / 1023.f);
      const float jy = float((h >> 10) & 1023u) * (1.f / 1023.f);
      const float mixed = jx * 5.37f + jy * 9.13f;
      const float pick = mixed - std::floor(mixed);
      if (pick < 0.2f)
        continue;
      const float sized = pick * 7.31f;
      float inv = 1.f / (0.30f + 0.30f * (sized - std::floor(sized)));
      inv *= inv;
      auto part = [pick](float k) { return pick * k - std::floor(pick * k); };
      float ax = part(13.7f) - 0.4993f, ay = part(29.3f) - 0.4993f;
      const float al = 1.f / std::sqrt(ax * ax + ay * ay);
      ax *= al;
      ay *= al;
      const float squash = 1.f / (0.58f + 0.42f * part(23.1f));
      const float vx = fx - float(i) - (0.10f + 0.80f * jx);
      const float vy = fy - float(j) - (0.10f + 0.80f * jy);
      const float qx = vx * ax + vy * ay, qy = (vy * ax - vx * ay) * squash;
      const float m = 1.f - (qx * qx + qy * qy) * inv;
      if (m > best.edge)
        best = {m, -2.f * inv * (ax * qx - ay * qy * squash), -2.f * inv * (ay * qx + ax * qy * squash), pick};
    }
  return best;
}

// pmNeedles(): one straight piece per hashed cell, round in section.
inline HumusCell humusNeedles(float x, float y, float halfWidth, float keep) {
  const float flx = std::floor(x), fly = std::floor(y);
  const int32_t bx = int32_t(flx), by = int32_t(fly);
  const float fx = x - flx, fy = y - fly;
  const float inv = 1.f / (halfWidth * halfWidth);
  HumusCell best{0.f, 0.f, 0.f, 0.5f};
  for (int j = -1; j <= 1; ++j)
    for (int i = -1; i <= 1; ++i) {
      const uint32_t h = pomHash2D(bx + i, by + j, 0x2f6b1d35u);
      const float rx = float(h & 1023u) * (1.f / 1023.f);
      const float ry = float((h >> 10) & 1023u) * (1.f / 1023.f);
      const float rz = float((h >> 20) & 1023u) * (1.f / 1023.f);
      if (rz > keep)
        continue;
      const uint32_t h2 = h * 0x9e3779b1u;
      float dx = float(h2 >> 22) * (1.f / 1023.f) - 0.4993f;
      float dy = float((h2 >> 12) & 1023u) * (1.f / 1023.f) - 0.4993f;
      const float dl = 1.f / std::sqrt(dx * dx + dy * dy);
      dx *= dl;
      dy *= dl;
      const float halfLen = 0.40f + 0.55f * rz / keep;
      const float px = fx - float(i) - rx, py = fy - float(j) - ry;
      const float along = std::clamp(px * dx + py * dy, -halfLen, halfLen);
      const float qx = px - dx * along, qy = py - dy * along;
      const float m = 1.f - (qx * qx + qy * qy) * inv;
      if (m > best.edge) {
        const float mixed = rx * 5.3f + ry * 3.7f;
        best = {m, -2.f * inv * qx, -2.f * inv * qy, mixed - std::floor(mixed)};
      }
    }
  return best;
}

// Relief of the woodland floor at (u, v) metres for a pixel `footprintM` wide.
inline HumusDetail evaluateHumusDetail(float u, float v, float footprintM) {
  const float wCrumb = 1.f - smoothstep01(kHumusCrumbFadeStartM, kHumusCrumbFadeEndM, footprintM);
  const float wFibre = 1.f - smoothstep01(kHumusFibreFadeStartM, kHumusFibreFadeEndM, footprintM);
  HumusDetail out{};
  if (!(wCrumb > 0.003f))
    return out;
  const float r1x = 0.81915f * u - 0.57358f * v, r1y = 0.57358f * u + 0.81915f * v;
  const float r2x = 0.42262f * u + 0.90631f * v, r2y = -0.90631f * u + 0.42262f * v;
  float g1x = 0.f, g1y = 0.f, g2x = 0.f, g2y = 0.f;

  const HumusCell c = humusCrumb(r1x * 118.f, r1y * 118.f);
  const float sized = c.hash * 7.31f, lifted = c.hash * 3.17f;
  const float tall = 3.2f * (0.30f + 0.30f * (sized - std::floor(sized))) *
                     (0.75f + 0.5f * (lifted - std::floor(lifted))) * wCrumb;
  out.mm += tall * std::max(c.edge, 0.f);
  if (c.edge > 0.f) {
    g1x += tall * 118.f * 0.001f * c.gradX;
    g1y += tall * 118.f * 0.001f * c.gradY;
  }
  out.crevice = (1.f - smoothstep01(-0.05f, 0.12f, c.edge)) * (1.f - smoothstep01(0.25f, 1.8f, -c.edge)) * wCrumb;
  out.crumb = smoothstep01(0.04f, 0.34f, c.edge) * wCrumb;
  const float toneHash = c.hash * 11.3f;
  out.tone = toneHash - std::floor(toneHash);

  if (wFibre > 0.003f) {
    // Grain: a ridge along the half-height contour of 3 mm value noise. The
    // slope comes from a centred difference; the shader has it in closed form.
    const float gx = r2x * 340.f, gy = r2y * 340.f, e = 0.01f;
    auto ridge = [](float a, float b) { return 1.f - std::abs(pomValNoise(a, b) * 2.f - 1.f); };
    out.mm += 0.42f * wFibre * ridge(gx, gy);
    g2x += 0.42f * wFibre * (ridge(gx + e, gy) - ridge(gx - e, gy)) / (2.f * e) * 340.f * 0.001f;
    g2y += 0.42f * wFibre * (ridge(gx, gy + e) - ridge(gx, gy - e)) / (2.f * e) * 340.f * 0.001f;

    const HumusCell nA = humusNeedles(r1x * 45.f + 3.1f, r1y * 45.f + 7.7f, 0.024f, 0.78f);
    const HumusCell nB = humusNeedles(r2x * 28.f - 5.4f, r2y * 28.f + 2.9f, 0.023f, 0.55f);
    out.mm += wFibre * (0.45f * nA.edge + 0.80f * nB.edge);
    g1x += wFibre * 0.45f * 45.f * 0.001f * nA.gradX;
    g1y += wFibre * 0.45f * 45.f * 0.001f * nA.gradY;
    g2x += wFibre * 0.80f * 28.f * 0.001f * nB.gradX;
    g2y += wFibre * 0.80f * 28.f * 0.001f * nB.gradY;
    const float lying = std::max(nA.edge, nB.edge);
    out.fibre = wFibre * smoothstep01(0.f, 0.30f, lying);
    if (lying > 0.f)
      out.tone = nB.edge > nA.edge ? 0.5f + 0.5f * nB.hash : 0.5f * nA.hash;
    out.crevice *= 1.f - out.fibre;
    out.crumb *= 1.f - out.fibre;
  }
  // Back from the two rotated frames to (u, v).
  out.slopeU = 0.81915f * g1x + 0.57358f * g1y + 0.42262f * g2x - 0.90631f * g2y;
  out.slopeV = -0.57358f * g1x + 0.81915f * g1y + 0.90631f * g2x + 0.42262f * g2y;
  return out;
}

// =============================================================================
// Dry-crust gate: CPU mirror of the painted evaporite brine mask
// =============================================================================
// The surface shader paints turquoise brine channels and lagoons between halite
// plates (the `brineMask` block in runtime/planet_surface_shaders.hpp). That
// brine is pigment, not water, so the water-depth test in the scatter never
// sees it. These functions repeat the shader's mask in the same chart, with the
// same hashes and constants, so the scatter can keep props off painted brine.
// Keep them in step with the shader block when either changes.

// Scatter cells on a pan this salty are tested against the brine mask.
inline constexpr float kBrineGateSaltPan = 0.02f;
// The shader starts tinting crust turquoise at this mask value.
inline constexpr float kBrineVisibleMask = 0.18f;
// A prop is rejected when the conservative mask under it exceeds this.
inline constexpr float kBrineRejectMask = 0.06f;
// Waterline softening the shader applies up close, and at the far edge of the bubble.
inline constexpr float kBrineLipMinAaM = 0.012f;
inline constexpr float kBrineLipAaM = 0.03f;
// Extra clearance around a prop's footprint for the waterline lip and for
// float differences between this mirror and the GPU.
inline constexpr float kBrineClearanceM = 0.05f;

// stampHash() in runtime/stochastic_material.hpp.
inline uint32_t crustStampHash(int32_t cx, int32_t cy) {
  uint32_t h = uint32_t(cx) * 1597334677u ^ uint32_t(cy) * 3812015801u;
  h ^= h >> 16;
  h *= 2246822519u;
  return h ^ (h >> 13);
}

// growthVal() in runtime/stochastic_material.hpp.
inline float crustGrowthVal(float px, float py) {
  const float fx = std::floor(px), fy = std::floor(py);
  const int32_t cx = int32_t(fx), cy = int32_t(fy);
  const float tx = px - fx, ty = py - fy;
  const float wx = tx * tx * (3.f - 2.f * tx), wy = ty * ty * (3.f - 2.f * ty);
  constexpr float k = 1.f / 4294967296.f;
  const float h00 = float(crustStampHash(cx, cy)) * k;
  const float h10 = float(crustStampHash(cx + 1, cy)) * k;
  const float h01 = float(crustStampHash(cx, cy + 1)) * k;
  const float h11 = float(crustStampHash(cx + 1, cy + 1)) * k;
  const float a = h00 + (h10 - h00) * wx, b = h01 + (h11 - h01) * wx;
  return a + (b - a) * wy;
}

struct CrustCell {
  float edgeM = 1.f;   // distance to the nearest polygon seam, metres
  float mineral = .5f; // per-polygon hash
};

// haliteCell() in runtime/planet_surface_shaders.hpp. The whole-metre chart
// origin stays split from the local metres, as in the shader.
inline CrustCell crustHaliteCell(float mx, float my, float ox, float oy, float scale) {
  const float bx = ox * scale, by = oy * scale;
  const float lx = mx * scale + (bx - std::floor(bx));
  const float ly = my * scale + (by - std::floor(by));
  const int32_t idx = int32_t(std::floor(bx)) + int32_t(std::floor(lx));
  const int32_t idy = int32_t(std::floor(by)) + int32_t(std::floor(ly));
  const float fx = lx - std::floor(lx), fy = ly - std::floor(ly);
  float nearX = 0.f, nearY = 0.f, nextX = 0.f, nextY = 0.f;
  float nearest = 8.f, runnerUp = 9.f, mineral = 0.f;
  for (int j = -1; j <= 1; ++j)
    for (int i = -1; i <= 1; ++i) {
      // shelfSeed()
      uint32_t a = (uint32_t(idx + i) * 2246822519u) ^ (uint32_t(idy + j) * 3266489917u);
      a = (a ^ (a >> 16)) * 2246822519u;
      a = (a ^ (a >> 13)) * 3266489917u;
      a ^= a >> 16;
      const float sx = float(a & 65535u) / 65535.f, sy = float(a >> 16) / 65535.f;
      const float vx = float(i) + .14f + .72f * sx - fx;
      const float vy = float(j) + .14f + .72f * sy - fy;
      const float dd = vx * vx + vy * vy;
      if (dd < nearest) {
        runnerUp = nearest;
        nextX = nearX;
        nextY = nearY;
        nearest = dd;
        nearX = vx;
        nearY = vy;
        mineral = sx;
      } else if (dd < runnerUp) {
        runnerUp = dd;
        nextX = vx;
        nextY = vy;
      }
    }
  const float ax = nearX - nextX, ay = nearY - nextY;
  const float invLen = 1.f / std::max(.001f, std::sqrt(ax * ax + ay * ay));
  return {.5f * (runnerUp - nearest) * invLen / scale, mineral};
}

// Values the shader reads from the grain texture, which the CPU does not have.
struct CrustGrain {
  float edgeCrystal = .5f; // crystal.r where it widens the brine gaps
  float poolCrystal = .5f; // crystal.r where it closes open lagoons
  float powder = .5f;      // powder.r, widens the widest gaps
};

// The shader's `brineMask` at one point of the dune-wind chart, seen from
// inside the micro-detail bubble (every seen* weight is 1, vistaW is 0, and
// the pan is fully halite). origin = dot(materialOrigin, ergU/ergV),
// metres = dot(surfacePoint, ergU/ergV).
inline float evaporiteBrineMask(float originU, float originV, float metresU, float metresV,
                                const CrustGrain &grain, float lipAaM = kBrineLipMinAaM) {
  const auto gv = crustGrowthVal;
  const float cu = originU + metresU, cv = originV + metresV;
  const float driftX = gv(cu * .031f, cv * .031f) - .5f;
  const float driftY = gv(cu * .043f + 32.f, cv * .043f + 32.f) - .5f;
  const float warpX = gv(cu * .13f + 11.3f + 2.2f * driftX, cv * .13f + 11.3f + 2.2f * driftY) - .5f;
  const float warpY = gv(cu * .17f + 47.1f - 2.f * driftX, cv * .17f + 47.1f - 2.f * driftY) - .5f;
  const float wrinkX = gv(cu * .52f + 1.4f * warpX, cv * .52f + 1.4f * warpY) - .5f;
  const float wrinkY = gv(cu * .69f + 7.f - 1.3f * warpX, cv * .69f + 7.f - 1.3f * warpY) - .5f;
  const float crinkX = gv(cu * 2.6f + 19.f, cv * 2.6f + 19.f) - .5f;
  const float crinkY = gv(cu * 3.3f + 43.f, cv * 3.3f + 43.f) - .5f;

  // rotA = mat2(.82, -.57, .57, .82), rotB = mat2(.36, .93, -.93, .36), column-major.
  auto rotA = [](float x, float y, float &rx, float &ry) {
    rx = .82f * x + .57f * y;
    ry = -.57f * x + .82f * y;
  };
  auto rotB = [](float x, float y, float &rx, float &ry) {
    rx = .36f * x - .93f * y;
    ry = .93f * x + .36f * y;
  };
  float pax, pay, oax, oay, pbx, pby, obx, oby;
  rotA(metresU + 5.4f * driftX + 2.1f * warpX + .55f * wrinkX,
       metresV + 5.4f * driftY + 2.1f * warpY + .55f * wrinkY, pax, pay);
  rotA(originU, originV, oax, oay);
  rotB(metresU + 2.6f * driftX + 1.35f * warpX + .42f * wrinkX,
       metresV + 2.6f * driftY + 1.35f * warpY + .42f * wrinkY, pbx, pby);
  rotB(originU, originV, obx, oby);
  const float pcx = (metresU + 1.15f * warpX + .30f * wrinkX + .08f * crinkX) * .88f;
  const float pcy = (metresV + 1.15f * warpY + .30f * wrinkY + .08f * crinkY) * 1.24f;

  const CrustCell plate = crustHaliteCell(pax, pay * 1.46f, oax, oay * 1.46f, .078f);
  const CrustCell subPlate =
      crustHaliteCell(pbx * 1.36f + 4.3f, pby * .82f - 2.7f, obx * 1.36f, oby * .82f, .23f);
  const CrustCell shard =
      crustHaliteCell(pcx - 1.9f, pcy + 3.1f, originU * .88f, originV * 1.24f, .62f);

  const float plateHash = .5f + (plate.mineral - .5f) * smoothstep01(0.f, .18f, plate.edgeM);
  const float subHash = .5f + (subPlate.mineral - .5f) * smoothstep01(0.f, .09f, subPlate.edgeM);
  const float lagoonA = gv(cu * .044f + 1.9f * driftX, cv * .044f + 1.9f * driftY);
  const float lagoonB = gv(cu * .115f + 1.5f * warpX + 19.4f, cv * .115f + 1.5f * warpY + 7.2f);
  const float shatter = smoothstep01(.22f, .84f, .58f * lagoonA + .42f * lagoonB);
  const float erodedEdge = .45f + 1.15f * grain.edgeCrystal + .48f * wrinkX + .22f * crinkX;
  const float gapA = (.035f + .13f * shatter) * erodedEdge *
                     (.48f + .52f * smoothstep01(.20f, .78f, grain.powder + .4f * plateHash));
  const float gapB = (.028f + .14f * shatter) * erodedEdge *
                     smoothstep01(.28f, .80f, lagoonB + .40f * (1.f - plateHash));
  const float gapC = (.020f + .10f * shatter) * erodedEdge *
                     smoothstep01(.46f, .88f, shatter + .32f * subHash);
  // Brine fills each gap to a waterline softened by the pixel footprint. Past
  // the gap a wider lip reads wetter, inside it a narrower one does; taking
  // both covers every footprint from the closest lip up to lipAaM.
  auto fill = [lipAaM](float gap, float floorM, float edgeM) {
    const float g = std::max(floorM, gap);
    return 1.f - std::min(smoothstep01(g - kBrineLipMinAaM, g + kBrineLipMinAaM, edgeM),
                          smoothstep01(g - lipAaM, g + lipAaM, edgeM));
  };
  const float brineA = fill(gapA, .025f, plate.edgeM);
  const float brineB = fill(gapB, .018f, subPlate.edgeM) *
                       smoothstep01(.28f, .78f, lagoonB + .34f * (1.f - plateHash));
  const float brineC = fill(gapC, .010f, shard.edgeM) *
                       smoothstep01(.44f, .84f, shatter + .28f * subHash);
  const float openPool = smoothstep01(.82f, .86f,
                                      .55f * lagoonA + .45f * lagoonB + .20f * (1.f - plateHash) -
                                          .18f * grain.poolCrystal);
  return std::clamp(std::max(std::max(brineA, .84f * brineB), std::max(.68f * brineC, openPool)),
                    0.f, 1.f);
}

// Upper bound of the mask over every grain-texture value: the gaps at their
// widest, the lagoons at their fullest, and the softest waterline in the bubble.
inline float evaporiteBrineBound(float originU, float originV, float metresU, float metresV) {
  return evaporiteBrineMask(originU, originV, metresU, metresV, CrustGrain{1.f, 0.f, 1.f},
                            kBrineLipAaM);
}

// Chart-space images of two perpendicular unit vectors on the ground. Away
// from the erg's centre the chart foreshortens the ground, so a round
// footprint on the ground is an ellipse in the chart.
struct CrustGroundAxes {
  float aU = 1.f, aV = 0.f;
  float bU = 0.f, bV = 1.f;
};

// True when a prop of this footprint radius rests on dry crust only: the
// conservative mask stays low at its centre and on three rings around it.
// The rings sit closer together than the narrowest brine channel is wide.
inline bool evaporiteCrustIsDry(float originU, float originV, float metresU, float metresV,
                                float footprintRadiusM, const CrustGroundAxes &ground = {}) {
  if (evaporiteBrineBound(originU, originV, metresU, metresV) > kBrineRejectMask)
    return false;
  const float outer = std::max(0.f, footprintRadiusM) + kBrineClearanceM;
  struct Ring {
    float radius;
    int samples;
  };
  constexpr Ring rings[]{{1.f, 16}, {.72f, 12}, {.42f, 8}};
  for (const Ring &ring : rings) {
    const float r = ring.radius * outer;
    for (int i = 0; i < ring.samples; ++i) {
      // Half-step offsets stagger the spokes of neighbouring rings.
      const float a = 6.2831853f * (float(i) + .5f * ring.radius * float(ring.samples)) /
                      float(ring.samples);
      const float ca = r * std::cos(a), sa = r * std::sin(a);
      if (evaporiteBrineBound(originU, originV, metresU + ca * ground.aU + sa * ground.bU,
                              metresV + ca * ground.aV + sa * ground.bV) > kBrineRejectMask)
        return false;
    }
  }
  return true;
}

// Ground radius a placed prop covers, for the dry-crust gate.
inline float propFootprintRadiusM(MeshKind kind, float saltMode, float scale, float variant = 0.f) {
  const int s = specimenFor(kind, saltMode, variant);
  // Specimens are fitted to their footprint width; the extra fifth covers the diagonal.
  const float widthM = s >= 0 ? 1.2f * kSpecimenSpecs[size_t(s)].footprintM : .14f;
  return .5f * widthM * std::max(scale, 0.f);
}
// The cells surveyed around the eye, kept between populates. A step of the
// eye then surveys only the strip of cells that entered the bubble. The
// window wraps: a cell lives at its coordinates modulo kSpan, and a cell that
// maps to an occupied place replaces what was there. kSpan cells must cover
// the bubble, so two cells of one bubble never share a place.
template <class Payload, int MaxPerCell = 2> class CellWindow {
public:
  static constexpr int kSpan = 64;
  struct Cell {
    int face = -1;
    int64_t cx = 0, cz = 0;
    int count = 0;
    std::array<Payload, MaxPerCell> items{};
  };
  // What every kept cell was surveyed under: the ground, the water level at
  // the eye and at the four corners of the bubble, the meshes the terrain
  // pass draws under the bubble, and the chart the caller lays its derived
  // results out in. A cell holds only what it read from these, so it stays
  // exact for as long as they do not change.
  struct Conditions {
    uint64_t groundRevision = 0;
    std::array<float, 5> water{};
    uint64_t drawnMesh = 0;
    uint64_t chart = 0;
  };

  const Cell *find(int face, int64_t cx, int64_t cz) const {
    const Cell &cell = cells[place(cx, cz)];
    return cell.face == face && cell.cx == cx && cell.cz == cz ? &cell : nullptr;
  }
  // The same cell for a caller that keeps derived results in its payload.
  Cell *find(int face, int64_t cx, int64_t cz) {
    return const_cast<Cell *>(std::as_const(*this).find(face, cx, cz));
  }
  // An empty cell for these coordinates, replacing whatever shared its place.
  Cell &claim(int face, int64_t cx, int64_t cz) {
    Cell &cell = cells[place(cx, cz)];
    cell.face = face;
    cell.cx = cx;
    cell.cz = cz;
    cell.count = 0;
    return cell;
  }
  void clear() {
    for (auto &cell : cells)
      cell.face = -1;
  }
  // A cell's place, for a caller that keeps something of its own per cell.
  static constexpr size_t kCells = size_t(kSpan) * kSpan;
  size_t indexOf(const Cell &cell) const { return size_t(&cell - cells.data()); }
  // Keeps the cells when `now` equals what they were surveyed under.
  // Otherwise drops them all and takes `now` as the new reference.
  bool keep(const Conditions &now) {
    if (stamped && now.groundRevision == held.groundRevision && now.water == held.water &&
        now.drawnMesh == held.drawnMesh && now.chart == held.chart)
      return true;
    clear();
    held = now;
    stamped = true;
    return false;
  }

private:
  static size_t place(int64_t cx, int64_t cz) {
    return size_t(cx & (kSpan - 1)) + size_t(kSpan) * size_t(cz & (kSpan - 1));
  }
  std::vector<Cell> cells = std::vector<Cell>(size_t(kSpan) * kSpan);
  Conditions held{};
  bool stamped = false;
};

// =============================================================================
// Halite tiles: CPU mirror of the salt relief in the parallax pass
// =============================================================================
// Up close the surface shader carves the pan into polygons a hand wide, parted
// by fissures: the `ctx.weights.y` branch of pmHeightFast() and pmEval() in
// runtime/planet_surface_shaders.hpp. A salt plate is about the size of one
// polygon. On a polygon's centre it reads as that polygon's crust lifted; on a
// fissure it reads as a slab bridging a crack. These functions repeat the
// shader's lattice in the same chart so the scatter can find the centre. Keep
// them in step with the shader branch when either changes.

inline constexpr double kSaltTilesPerM = 6.;      // pmVoronoi(ctx.oR1 * 6, ...)
inline constexpr float kSaltReliefDepthM = .019f; // the salt share of pmDepth
// A plate may reach this far past the centre line of the fissure around its tile.
inline constexpr float kSaltPlateOverhangM = .02f;
// Tiles too small for a plate at this instance scale stay bare.
inline constexpr float kSaltPlateMinScale = .65f;

// pmValC1() at the shader's oCell + p.
inline float pomValC1(double x, double y) {
  const double flx = std::floor(x), fly = std::floor(y);
  const int64_t cx = int64_t(flx), cy = int64_t(fly);
  const float tx = float(x - flx), ty = float(y - fly);
  const float wx = tx * tx * (3.f - 2.f * tx), wy = ty * ty * (3.f - 2.f * ty);
  auto corner = [](int64_t ix, int64_t iy) {
    constexpr uint32_t salt = 0x51a7c391u;
    return float(crustStampHash(int32_t(uint32_t(ix) ^ salt), int32_t(uint32_t(iy) ^ salt)) &
                 1023u) *
           (1.f / 1023.f);
  };
  const float a = corner(cx, cy), b = corner(cx + 1, cy);
  const float c = corner(cx, cy + 1), e = corner(cx + 1, cy + 1);
  const float ab = a + (b - a) * wx, ce = c + (e - c) * wx;
  return ab + (ce - ab) * wy;
}

// pmHash2(): where a lattice cell puts its seed.
inline void pomHash2(int64_t cx, int64_t cy, float &hx, float &hy) {
  const uint32_t h = crustStampHash(int32_t(uint32_t(cx) ^ 0x632be59bu),
                                    int32_t(uint32_t(cy) ^ 0x9e3779b9u));
  hx = float(h & 1023u) * (1.f / 1023.f);
  hy = float((h >> 10u) & 1023u) * (1.f / 1023.f);
}

// kPmRot1 and kPmRot2 with the shader's float constants. The chart origin is
// hundreds of kilometres out, where a double's extra digits would shift the
// lattice by millimetres.
inline constexpr double kPomRot1C = double(.81915f), kPomRot1S = double(.57358f);
inline constexpr double kPomRot2C = double(.42262f), kPomRot2S = double(.90631f);

// (r1 + saltWarp) * 6: the point of the tile lattice under one point of the
// dune-wind chart. `chartU`, `chartV` are dot(materialOrigin + surfacePoint,
// ergU / ergV), the sum the shader splits into ctx.oR1 and ctx.lR1.
struct SaltLattice {
  double x = 0., y = 0.;
};
inline SaltLattice saltLatticeAt(double chartU, double chartV) {
  const double r1x = kPomRot1C * chartU + kPomRot1S * chartV;
  const double r1y = -kPomRot1S * chartU + kPomRot1C * chartV;
  const double r2x = kPomRot2C * chartU - kPomRot2S * chartV;
  const double r2y = kPomRot2S * chartU + kPomRot2C * chartV;
  const float warp1X = pomValC1(2. * r1x, 2. * r1y) - .5f;
  const float warp1Y = pomValC1(2. * r1x + 17.1, 2. * r1y - 9.3) - .5f;
  const float warp2X = pomValC1(7. * r2x + 11.3, 7. * r2y - 4.7) - .5f;
  const float warp2Y = pomValC1(7. * r2x - 13.7, 7. * r2y + 21.4) - .5f;
  const float warp3X = pomValC1(19. * r1x + 4.2, 19. * r1y + 8.7) - .5f;
  const float warp3Y = pomValC1(19. * r1x - 9.1, 19. * r1y + 3.4) - .5f;
  return {kSaltTilesPerM * (r1x + double(.088f * warp1X + .028f * warp2X + .011f * warp3X)),
          kSaltTilesPerM * (r1y + double(.088f * warp1Y + .028f * warp2Y + .011f * warp3Y))};
}

struct SaltTile {
  int64_t cellX = 0, cellY = 0;  // lattice cell that owns the tile's seed
  double seedX = 0., seedY = 0.; // the seed, in lattice units
  float edgeM = 0.f;     // from the queried point to the nearest fissure centre line
  float inradiusM = 0.f; // from the seed to the nearest fissure centre line
  float hash = .5f;      // per-tile height hash, v1.z in the shader
};

// pmVoronoi() at one point of the tile lattice.
inline SaltTile saltTileAt(const SaltLattice &at) {
  const double flx = std::floor(at.x), fly = std::floor(at.y);
  const int64_t bx = int64_t(flx), by = int64_t(fly);
  const float fx = float(at.x - flx), fy = float(at.y - fly);
  float nearest = 8.f, runnerUp = 9.f;
  float nearX = 0.f, nearY = 0.f, nextX = 0.f, nextY = 0.f, seedX = 0.f, seedY = 0.f;
  int nearI = 0, nearJ = 0;
  for (int j = -1; j <= 1; ++j)
    for (int i = -1; i <= 1; ++i) {
      float hx, hy;
      pomHash2(bx + i, by + j, hx, hy);
      const float vx = float(i) + .12f + .76f * hx - fx;
      const float vy = float(j) + .12f + .76f * hy - fy;
      const float dd = vx * vx + vy * vy;
      if (dd < nearest) {
        runnerUp = nearest;
        nextX = nearX;
        nextY = nearY;
        nearest = dd;
        nearX = vx;
        nearY = vy;
        nearI = i;
        nearJ = j;
        seedX = hx;
        seedY = hy;
      } else if (dd < runnerUp) {
        runnerUp = dd;
        nextX = vx;
        nextY = vy;
      }
    }
  SaltTile tile;
  tile.cellX = bx + nearI;
  tile.cellY = by + nearJ;
  tile.seedX = double(tile.cellX) + double(.12f + .76f * seedX);
  tile.seedY = double(tile.cellY) + double(.12f + .76f * seedY);
  tile.hash = seedX;
  const float ax = nearX - nextX, ay = nearY - nextY;
  tile.edgeM = .5f * (runnerUp - nearest) / std::max(.001f, std::sqrt(ax * ax + ay * ay)) /
               float(kSaltTilesPerM);
  // Half the way from the seed to the closest of its neighbours.
  float closest = 16.f;
  for (int j = -1; j <= 1; ++j)
    for (int i = -1; i <= 1; ++i) {
      if (i == 0 && j == 0)
        continue;
      float hx, hy;
      pomHash2(tile.cellX + i, tile.cellY + j, hx, hy);
      const float dx = float(i) + .76f * (hx - seedX), dy = float(j) + .76f * (hy - seedY);
      closest = std::min(closest, dx * dx + dy * dy);
    }
  tile.inradiusM = .5f * std::sqrt(closest) / float(kSaltTilesPerM);
  return tile;
}

// How far the top of a tile lies under the drawn mesh at its seed: the plate
// height of pmHeightFast() at full relief strength.
inline float saltTileTopBelowMeshM(const SaltTile &tile) {
  const float edge = tile.inradiusM * float(kSaltTilesPerM);
  const float fissure = 1.f - smoothstep01(.014f, .112f, edge);
  const float rim = smoothstep01(.062f, .165f, edge) * (1.f - smoothstep01(.165f, .36f, edge)) *
                    (1.f - fissure);
  const float plateH = .50f + .12f * tile.hash + .24f * rim + .09f;
  const float height = std::clamp(plateH + (.06f - plateH) * fissure, 0.f, 1.f);
  return (1.f - height) * kSaltReliefDepthM;
}

// Moves a chart point onto the seed of `tile`. The warp bends the lattice by
// less than its own spacing, so stepping by what is left converges in a few
// rounds. False when it has not come within half a millimetre.
inline bool saltTileCentre(const SaltTile &tile, double &chartU, double &chartV) {
  for (int round = 0; round < 10; ++round) {
    const SaltLattice at = saltLatticeAt(chartU, chartV);
    const double dx = (tile.seedX - at.x) / kSaltTilesPerM;
    const double dy = (tile.seedY - at.y) / kSaltTilesPerM;
    if (dx * dx + dy * dy < .0005 * .0005)
      return true;
    chartU += kPomRot1C * dx - kPomRot1S * dy;
    chartV += kPomRot1S * dx + kPomRot1C * dy;
  }
  return false;
}

struct SaltPlateSeat {
  double chartU = 0., chartV = 0.; // the centre of the tile under the plate
  float scale = 1.f;               // instance scale that keeps the plate on it
  float sinkM = 0.f;               // top of the tile below the drawn mesh
  uint64_t tile = 0;               // identity of the tile: one plate each
};

// Seats a salt plate `footprintM` wide at scale 1, proposed at one chart
// point, on the tile under that point. False when the tile is too small.
inline bool seatSaltPlate(double chartU, double chartV, float footprintM, float scale,
                          SaltPlateSeat &out) {
  const SaltTile tile = saltTileAt(saltLatticeAt(chartU, chartV));
  const float fit = 2.f * (tile.inradiusM + kSaltPlateOverhangM) / footprintM;
  if (fit < kSaltPlateMinScale)
    return false;
  out.chartU = chartU;
  out.chartV = chartV;
  if (!saltTileCentre(tile, out.chartU, out.chartV))
    return false;
  out.scale = std::min(scale, fit);
  out.sinkM = saltTileTopBelowMeshM(tile);
  out.tile = (uint64_t(uint32_t(tile.cellX)) << 32) | uint64_t(uint32_t(tile.cellY));
  return true;
}

// Spots one scatter slot may try on a salt pan before it gives up.
inline constexpr int kCrustSeatAttempts = 3;

// Where slot `h` proposes its prop, as fractions of its scatter cell. Attempt
// 0 is the slot's own spot. On a salt pan the later ones are where it turns
// when that spot is wet or its tile is taken.
inline void scatterSlotSpot(uint32_t h, int attempt, double &fx, double &fz) {
  const uint32_t channel = attempt == 0 ? 10u : 40u + 2u * uint32_t(attempt);
  fx = 0.08 + 0.84 * double(hashFloat01(h, channel));
  fz = 0.08 + 0.84 * double(hashFloat01(h, channel + 1u));
}

// The drawn mesh a kept cell stood on. The terrain pass draws another mesh
// under part of the bubble whenever the eye comes up to the edge of a leaf or
// a leaf gets its own bake. A cell whose own ground is still drawn by the
// same mesh read nothing that changed, so only the others are surveyed again.
// Meshes are squares of the cube face, as cells are, so if the corners of the
// box around every point a cell asked about lie on one mesh, the points do.
struct CellGroundRecord {
  bool asked = false;  // the cell asked for drawn ground at least once
  bool mixed = false;  // its answers came from more than one mesh
  bool onMesh = false; // there was drawn ground where it asked
  uint64_t mesh = 0;   // the mesh that drew it
  int face = -1;
  double lo[2]{}, hi[2]{}; // cube metres: the box around every point asked
  // One answer the cell got: drawn ground or none at a point of a cube face.
  void note(bool drawn, uint64_t meshId, int atFace, double uM, double vM) {
    if (!asked) {
      asked = true;
      onMesh = drawn;
      mesh = drawn ? meshId : 0;
      face = atFace;
      lo[0] = hi[0] = uM;
      lo[1] = hi[1] = vM;
      return;
    }
    mixed = mixed || atFace != face || drawn != onMesh || (drawn && meshId != mesh);
    lo[0] = std::min(lo[0], uM);
    hi[0] = std::max(hi[0], uM);
    lo[1] = std::min(lo[1], vM);
    hi[1] = std::max(hi[1], vM);
  }
  // True when every point the cell asked about is still drawn by the mesh it
  // was. drawnAt(face, uM, vM, meshId) answers for the current frame.
  template <class DrawnAt> bool stands(DrawnAt &&drawnAt) const {
    if (!asked)
      return true;
    if (mixed)
      return false;
    for (int corner = 0; corner < 4; ++corner) {
      uint64_t now = 0;
      const bool drawn = drawnAt(face, corner & 1 ? hi[0] : lo[0], corner & 2 ? hi[1] : lo[1], now);
      if (drawn != onMesh || (drawn && now != mesh))
        return false;
    }
    return true;
  }
};

// What one spot a scatter slot tried on a salt pan came to. Finding the tile
// under a spot, walking to its middle and testing the crust there for brine
// is most of the cost of a populate on a pan, and none of it changes while
// the ground, the drawn mesh, the material origin and the prop the slot holds
// stay the same. So the answer is kept with the slot. Only whether another
// plate already took the tile is asked again at every populate.
struct SaltSeatVerdict {
  // Before the tile is claimed, and after.
  enum Before : uint8_t { Untried, NoMoreSpots, NoGround, NoTile, Candidate };
  enum After : uint8_t { Unsettled, NoCentre, Wet, Seated };
  Before before = Untried;
  After after = Unsettled;
  uint64_t tile = 0; // a plate's tile: one plate each
};
// Why spots were turned down, for OUTCROP_MICRO_SEAT_STATS.
struct SaltSeatCounts {
  int slots = 0, seated = 0, noTile = 0, taken = 0, wet = 0;
};
// The first of a slot's spots that seats its prop, or null. propose(try,
// attempt) fills `before` (and a plate's tile) and settle(try) fills `after`;
// each runs once for a try and its verdict is read from then on. A plate
// passes over a tile in `taken` without settling there, and claims the tile
// it seats on.
template <class Try, size_t N, class Propose, class Settle>
Try *firstSaltSeat(std::array<Try, N> &tries, bool plate, std::unordered_set<uint64_t> &taken,
                   SaltSeatCounts &counts, Propose &&propose, Settle &&settle) {
  ++counts.slots;
  for (size_t attempt = 0; attempt < N; ++attempt) {
    Try &t = tries[attempt];
    if (t.before == SaltSeatVerdict::Untried)
      propose(t, int(attempt));
    if (t.before == SaltSeatVerdict::NoMoreSpots)
      break;
    counts.noTile += t.before == SaltSeatVerdict::NoTile;
    if (t.before != SaltSeatVerdict::Candidate)
      continue;
    if (plate && taken.count(t.tile)) {
      ++counts.taken;
      continue;
    }
    if (t.after == SaltSeatVerdict::Unsettled)
      settle(t);
    counts.wet += t.after == SaltSeatVerdict::Wet;
    if (t.after != SaltSeatVerdict::Seated)
      continue;
    if (plate)
      taken.insert(t.tile);
    ++counts.seated;
    return &t;
  }
  return nullptr;
}

#ifndef PLANET_MICRO_DETAIL_CPU_ONLY

// A try with the place it stands for.
struct SaltSeatTry : SaltSeatVerdict {
  // Where the prop stands. A plate moves to the middle of its tile when it
  // settles; until then this is the proposed spot.
  Axis dir{};
  float height = 0.f;
  V3 normal{};
  float scale = 1.f;
  // The proposed spot in the dune-wind chart, and the tile's middle there.
  double chartU = 0., chartV = 0., centreU = 0., centreV = 0.;
  float plateScale = 1.f;
};
// The prop a slot's tries were made for. A slot whose prop changes with the
// sun or the snow tries its spots again.
struct SaltSeatKey {
  int kind = -1;
  float saltMode = 0.f, scale = 0.f;
  bool operator==(const SaltSeatKey &o) const {
    return kind == o.kind && saltMode == o.saltMode && scale == o.scale;
  }
};

// =============================================================================
// Procedural Millimeter-to-Centimeter 3D Micro-Mesh Builders & GPU Renderer
// =============================================================================

struct Vertex {
  V3 pos;
  V3 normal;
  V3 uvMat; // u, v, materialId
  V3 extra; // ao, windFlex, subPartSeed
};
static_assert(sizeof(Vertex) == 48);

struct GpuInstance {
  V3 rel;
  float scale;
  V3 right;
  float wetness;
  V3 up;
  float dewStrength;
  V3 forward;
  float tintSeed;
  float saltMode;
  float phase;
  float pad0;
  float pad1;
};
static_assert(sizeof(GpuInstance) == 80);

struct MeshSlice {
  uint32_t firstIndex = 0;
  uint32_t indexCount = 0;
};

struct MeshBuilder {
  std::vector<Vertex> verts;
  std::vector<uint32_t> indices;

  uint32_t addVert(V3 p, V3 n, float u, float v, float mat, float ao,
                   float flex, float seed) {
    uint32_t idx = uint32_t(verts.size());
    float l2 = dot(n, n);
    V3 nn = l2 > 1e-12f ? n * (1.f / std::sqrt(l2)) : V3{0.f, 1.f, 0.f};
    verts.push_back({p, nn, {u, v, mat}, {ao, flex, seed}});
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

  // Organic faceted pebble/ellipsoid with deterministic surface dents.
  void addPebble(V3 center, V3 radii, float yaw, float tiltX, float angularity,
                 float mat, float seed, int segU = 7, int segV = 4) {
    const float cy = std::cos(yaw), sy = std::sin(yaw);
    const float ct = std::cos(tiltX), st = std::sin(tiltX);
    auto xform = [&](V3 q) -> V3 {
      // Tilt around X then rotate around Y
      V3 r1{q.x, q.y * ct - q.z * st, q.y * st + q.z * ct};
      return {center.x + r1.x * cy + r1.z * sy, center.y + r1.y,
              center.z - r1.x * sy + r1.z * cy};
    };
    auto xformN = [&](V3 q) -> V3 {
      V3 r1{q.x, q.y * ct - q.z * st, q.y * st + q.z * ct};
      return {r1.x * cy + r1.z * sy, r1.y, -r1.x * sy + r1.z * cy};
    };

    std::vector<uint32_t> ring((segV + 1) * (segU + 1));
    for (int iv = 0; iv <= segV; ++iv) {
      float vf = float(iv) / float(segV);
      // Strictly stay in [-0.28 pi, +0.47 pi] so we NEVER fold past the north pole!
      float phi = (-0.28f + 0.75f * vf) * 3.14159265f;
      float cp = std::cos(phi), sp = std::sin(phi);
      for (int iu = 0; iu <= segU; ++iu) {
        float uf = float(iu % segU) / float(segU);
        float th = uf * 6.2831853f;
        float ctU = std::cos(th), stU = std::sin(th);
        float lump = 1.f + angularity * (0.20f * std::sin(th * 3.f + seed * 9.1f) * cp +
                                         0.14f * std::cos(th * 2.f - phi * 2.f + seed * 5.3f));
        V3 unitP{cp * ctU, sp, cp * stU};
        V3 localP{unitP.x * radii.x * lump,
                  std::max(-radii.y * 0.42f, unitP.y * radii.y * lump),
                  unitP.z * radii.z * lump};
        V3 nLocal{unitP.x / std::max(radii.x, 1e-4f),
                  unitP.y / std::max(radii.y, 1e-4f),
                  unitP.z / std::max(radii.z, 1e-4f)};
        float ao = std::clamp(0.45f + 0.55f * (0.5f + 0.5f * sp), 0.35f, 1.f);
        ring[size_t(iv * (segU + 1) + iu)] =
            addVert(xform(localP), xformN(nLocal), uf, vf, mat, ao, 0.f, seed);
      }
    }
    for (int iv = 0; iv < segV; ++iv) {
      for (int iu = 0; iu < segU; ++iu) {
        uint32_t a = ring[size_t(iv * (segU + 1) + iu)];
        uint32_t b = ring[size_t(iv * (segU + 1) + iu + 1)];
        uint32_t c = ring[size_t((iv + 1) * (segU + 1) + iu + 1)];
        uint32_t d = ring[size_t((iv + 1) * (segU + 1) + iu)];
        addQuad(a, b, c, d);
      }
    }
    // Smooth closed crown cap at the north pole (zero seam or pinch!).
    uint32_t crown = addVert(xform({0.f, radii.y, 0.f}), xformN({0.f, 1.f, 0.f}),
                             0.5f, 1.f, mat, 1.f, 0.f, seed);
    size_t topRow = size_t(segV * (segU + 1));
    for (int iu = 0; iu < segU; ++iu) {
      addTri(ring[topRow + size_t(iu)], ring[topRow + size_t(iu + 1)], crown);
    }
  }

  // Tapered polygonal tube (twigs, mushroom stems, sporophyte stalks).
  void addTube(const std::vector<V3> &pts, const std::vector<float> &rad,
               int sides, float mat, float flexBase, float flexTip,
               float seed, bool capTip = true) {
    if (pts.size() < 2)
      return;
    std::vector<uint32_t> grid(pts.size() * size_t(sides + 1));
    for (size_t i = 0; i < pts.size(); ++i) {
      float t = float(i) / float(pts.size() - 1);
      V3 dir = (i + 1 < pts.size()) ? (pts[i + 1] - pts[i])
                                    : (pts[i] - pts[i - 1]);
      float dl = std::sqrt(std::max(dot(dir, dir), 1e-12f));
      dir = dir * (1.f / dl);
      V3 ref = std::abs(dir.y) < 0.9f ? V3{0.f, 1.f, 0.f} : V3{1.f, 0.f, 0.f};
      V3 side = unit(cross(dir, ref));
      V3 binorm = cross(side, dir);
      float ao = std::clamp(0.42f + 0.58f * t, 0.4f, 1.f);
      float flex = flexBase + (flexTip - flexBase) * t * t;
      for (int s = 0; s <= sides; ++s) {
        float u = float(s % sides) / float(sides);
        float a = u * 6.2831853f;
        V3 n = side * std::cos(a) + binorm * std::sin(a);
        V3 p = pts[i] + n * rad[i];
        grid[i * size_t(sides + 1) + size_t(s)] =
            addVert(p, n, u, t, mat, ao, flex, seed);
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
    if (capTip) {
      V3 tip = pts.back();
      V3 dir = unit(pts.back() - pts[pts.size() - 2]);
      uint32_t cIdx = addVert(tip + dir * (rad.back() * 0.4f), dir, 0.5f, 1.f,
                              mat, 1.f, flexTip, seed);
      size_t row = (pts.size() - 1) * size_t(sides + 1);
      for (int s = 0; s < sides; ++s) {
        addTri(grid[row + size_t(s)], grid[row + size_t(s + 1)], cIdx);
      }
    }
  }

  // Curved thin blade / pine needle / grass husk / sprout leaflet.
  void addBlade(V3 base, float yaw, float length, float width, float archH,
                float droopY, float mat, float flexMax, float seed,
                bool withDewBead = false) {
    const float cy = std::cos(yaw), sy = std::sin(yaw);
    const V3 fwd{cy, 0.f, sy};
    const V3 side{-sy, 0.f, cy};
    const int segs = 3;
    uint32_t prevL = 0, prevR = 0;
    V3 tipPos = base;
    for (int i = 0; i <= segs; ++i) {
      float t = float(i) / float(segs);
      float w = width * std::sin(t * 2.65f + 0.25f) * (1.f - 0.72f * t * t);
      float y = archH * std::sin(t * 2.45f) + droopY * t * t;
      V3 c = base + fwd * (length * t) + V3{0.f, y, 0.f};
      tipPos = c;
      V3 tang = unit(fwd * length + V3{0.f, archH * 2.45f * std::cos(t * 2.45f) + 2.f * droopY * t, 0.f});
      V3 n = unit(cross(side, tang));
      if (n.y < 0.f) n = n * -1.f;
      float ao = std::clamp(0.45f + 0.55f * t, 0.4f, 1.f);
      float flex = flexMax * t * t;
      if (i == segs) {
        uint32_t tip = addVert(c, n, 0.5f, 1.f, mat, 1.f, flex, seed);
        addTri(prevL, prevR, tip);
      } else {
        uint32_t l = addVert(c - side * w, unit(n - side * 0.25f), 0.f, t, mat, ao, flex, seed);
        uint32_t r = addVert(c + side * w, unit(n + side * 0.25f), 1.f, t, mat, ao, flex, seed);
        if (i > 0)
          addQuad(prevL, prevR, r, l);
        prevL = l;
        prevR = r;
      }
    }
    if (withDewBead) {
      // Tiny crystal dew-bead perched near the arched tip (2.2 mm sphere!).
      V3 beadC = tipPos + V3{0.f, 0.0018f, 0.f} - fwd * (length * 0.06f);
      addPebble(beadC, {0.0024f, 0.0022f, 0.0024f}, yaw, 0.f, 0.0f, 7.f, seed + 0.31f, 6, 3);
    }
  }

  // Build all 12 lightweight procedural 3D millimeter-to-centimeter micro-meshes.
  std::array<MeshSlice, kMeshKindCount> buildCatalog() {
    std::array<MeshSlice, kMeshKindCount> slices{};
    auto finish = [&](MeshKind k, uint32_t startIdx) {
      slices[int(k)] = {startIdx, uint32_t(indices.size()) - startIdx};
    };

    // 0: PineNeedleTwigCluster — forked crooked barked twig + fanned 3D pine needles & leaf bits
    {
      uint32_t s = uint32_t(indices.size());
      addTube({{-0.055f, 0.002f, -0.015f}, {-0.018f, 0.008f, -0.004f},
               {0.022f, 0.006f, 0.005f}, {0.062f, 0.011f, 0.016f}},
              {0.0038f, 0.0034f, 0.0028f, 0.0016f}, 5, 0.f, 0.f, 0.f, 0.12f, true);
      addTube({{-0.004f, 0.007f, 0.001f}, {0.018f, 0.012f, -0.020f},
               {0.042f, 0.016f, -0.036f}},
              {0.0026f, 0.0020f, 0.0011f}, 4, 0.f, 0.f, 0.f, 0.37f, true);
      for (int i = 0; i < 11; ++i) {
        float a = float(i) * 0.571f + 0.18f;
        float r = 0.014f + 0.036f * std::fmod(float(i) * 0.618f, 1.f);
        V3 base{std::cos(a) * r, 0.0015f, std::sin(a) * r};
        addBlade(base, a + 0.85f * std::sin(float(i) * 1.9f),
                 0.048f + 0.024f * (float(i % 3) * 0.5f), 0.0019f,
                 0.0055f + 0.0035f * (float(i % 2)), -0.001f, 1.f, 0.f,
                 float(i) * 0.09f, false);
      }
      finish(MeshKind::PineNeedleTwigCluster, s);
    }

    // 1: BarkChipFlake — organic tapered, splintered dark cedar/walnut bark shards
    {
      uint32_t s = uint32_t(indices.size());
      auto addSplinter = [&](V3 off, float yaw, float sx, float sz, float thick, float arch, float seed) {
        const float cy = std::cos(yaw), sy = std::sin(yaw);
        const int sides = 8;
        uint32_t cT = addVert(off + V3{0.f, thick + arch * 0.45f, 0.f}, {0.f, 1.f, 0.f},
                              0.5f, 0.5f, 2.f, 0.92f, 0.f, seed);
        std::vector<uint32_t> rimT(size_t(sides + 1)), rimB(size_t(sides + 1));
        for (int i = 0; i <= sides; ++i) {
          float u = float(i % sides) / float(sides);
          float a = u * 6.2831853f;
          float jag = 0.70f + 0.36f * std::sin(a * 3.f + seed * 11.f) +
                      0.18f * std::cos(a * 5.f - seed * 7.f);
          float lx = std::cos(a) * sx * jag;
          float lz = std::sin(a) * sz * jag;
          float y = 0.001f + arch * (0.25f + 0.75f * (lx * lx) / std::max(sx * sx, 1e-4f));
          V3 pt{off.x + lx * cy + lz * sy, off.y + y + thick * (0.55f + 0.45f * std::abs(std::cos(a))),
                off.z - lx * sy + lz * cy};
          V3 pb{off.x + lx * cy + lz * sy, off.y + std::max(0.f, y - 0.001f),
                off.z - lx * sy + lz * cy};
          V3 nT = unit(V3{std::cos(a) * 0.25f * cy, 1.f, -std::cos(a) * 0.25f * sy});
          rimT[size_t(i)] = addVert(pt, nT, 0.5f + 0.5f * std::cos(a), 0.5f + 0.5f * std::sin(a),
                                    2.f, 0.78f, 0.f, seed);
          rimB[size_t(i)] = addVert(pb, unit(V3{std::cos(a), -0.25f, std::sin(a)}),
                                    0.5f + 0.5f * std::cos(a), 0.5f + 0.5f * std::sin(a),
                                    2.f, 0.36f, 0.f, seed);
        }
        for (int i = 0; i < sides; ++i) {
          addTri(cT, rimT[size_t(i)], rimT[size_t(i + 1)]);
          addQuad(rimT[size_t(i)], rimB[size_t(i)], rimB[size_t(i + 1)], rimT[size_t(i + 1)]);
        }
      };
      addSplinter({0.f, 0.f, 0.f}, 0.28f, 0.038f, 0.014f, 0.0038f, 0.0035f, 0.17f);
      addSplinter({-0.018f, 0.000f, 0.019f}, 1.32f, 0.026f, 0.010f, 0.0030f, 0.0028f, 0.64f);
      addSplinter({0.022f, 0.000f, -0.014f}, 2.45f, 0.019f, 0.008f, 0.0026f, 0.0022f, 0.88f);
      finish(MeshKind::BarkChipFlake, s);
    }

    // 2: MiniShelfFungiSprout — cluster of 4 delicate miniature woodland/jungle mushrooms
    {
      uint32_t s = uint32_t(indices.size());
      struct MushSpec { V3 base; float h, capR, leanX, leanZ, seed; };
      constexpr MushSpec specs[] = {
          {{0.000f, 0.f, 0.000f}, 0.036f, 0.019f, 0.005f, 0.003f, 0.12f},
          {{-0.017f, 0.f, 0.012f}, 0.026f, 0.014f, -0.006f, 0.004f, 0.44f},
          {{0.016f, 0.f, -0.011f}, 0.021f, 0.012f, 0.004f, -0.005f, 0.78f},
          {{0.006f, 0.f, 0.018f}, 0.014f, 0.008f, 0.002f, 0.004f, 0.91f},
      };
      for (const auto &m : specs) {
        V3 mid = m.base + V3{m.leanX * 0.45f, m.h * 0.55f, m.leanZ * 0.45f};
        V3 top = m.base + V3{m.leanX, m.h, m.leanZ};
        addTube({m.base - V3{0.f, 0.003f, 0.f}, mid, top},
                {m.capR * 0.22f, m.capR * 0.16f, m.capR * 0.14f}, 5, 4.f, 0.f, 0.12f, m.seed, false);
        // Scalloped dome cap + underside gills
        const int segs = 9;
        uint32_t apex = addVert(top + V3{0.f, m.capR * 0.48f, 0.f}, {0.f, 1.f, 0.f}, 0.5f, 1.f, 3.f, 1.f, 0.12f, m.seed);
        uint32_t gillCenter = addVert(top - V3{0.f, m.capR * 0.06f, 0.f}, {0.f, -1.f, 0.f}, 0.5f, 0.f, 4.f, 0.45f, 0.12f, m.seed);
        std::vector<uint32_t> midR(size_t(segs + 1)), rimR(size_t(segs + 1));
        for (int i = 0; i <= segs; ++i) {
          float u = float(i % segs) / float(segs);
          float a = u * 6.2831853f;
          float wave = 1.f + 0.10f * std::sin(a * 4.f + m.seed * 11.f);
          float r1 = m.capR * 0.58f * wave;
          float r2 = m.capR * wave;
          V3 d{std::cos(a), 0.f, std::sin(a)};
          V3 p1 = top + d * r1 + V3{0.f, m.capR * 0.30f, 0.f};
          V3 p2 = top + d * r2 + V3{0.f, -m.capR * 0.05f + 0.0012f * std::cos(a * 5.f), 0.f};
          midR[size_t(i)] = addVert(p1, unit(d * 0.55f + V3{0.f, 0.85f, 0.f}), u, 0.65f, 3.f, 0.92f, 0.12f, m.seed);
          rimR[size_t(i)] = addVert(p2, unit(d * 0.88f + V3{0.f, 0.32f, 0.f}), u, 0.20f, 3.f, 0.78f, 0.12f, m.seed);
        }
        for (int i = 0; i < segs; ++i) {
          addTri(apex, midR[size_t(i)], midR[size_t(i + 1)]);
          addQuad(midR[size_t(i)], rimR[size_t(i)], rimR[size_t(i + 1)], midR[size_t(i + 1)]);
          addTri(gillCenter, rimR[size_t(i + 1)], rimR[size_t(i)]);
        }
      }
      finish(MeshKind::MiniShelfFungiSprout, s);
    }

    // 3: MossSporophyteStalks — plush multi-lobed forest-emerald moss cushion + 10 copper sporophyte stalks + dew beads!
    {
      uint32_t s = uint32_t(indices.size());
      addPebble({0.000f, -0.001f, 0.000f}, {0.034f, 0.011f, 0.030f}, 0.3f, 0.f, 0.16f, 5.f, 0.21f, 8, 4);
      addPebble({0.022f, -0.002f, 0.012f}, {0.022f, 0.008f, 0.020f}, 1.2f, 0.f, 0.15f, 5.f, 0.52f, 7, 3);
      addPebble({-0.021f, -0.002f, -0.010f}, {0.023f, 0.008f, 0.019f}, 2.1f, 0.f, 0.15f, 5.f, 0.78f, 7, 3);
      addPebble({-0.008f, -0.002f, 0.020f}, {0.018f, 0.007f, 0.017f}, 0.8f, 0.f, 0.14f, 5.f, 0.91f, 6, 3);
      for (int i = 0; i < 10; ++i) {
        float a = float(i) * 2.39996f;
        float r = 0.005f + 0.024f * std::sqrt(float(i + 1) / 10.f);
        float h = 0.020f + 0.018f * std::fmod(float(i) * 0.618f, 1.f);
        V3 b{std::cos(a) * r, 0.006f, std::sin(a) * r};
        V3 mid = b + V3{std::cos(a) * 0.004f, h * 0.62f, std::sin(a) * 0.004f};
        V3 tip = b + V3{std::cos(a) * 0.009f, h, std::sin(a) * 0.009f};
        addTube({b, mid, tip}, {0.00085f, 0.00068f, 0.00052f}, 4, 6.f, 0.f, 0.55f, float(i) * 0.11f, false);
        addPebble(tip + V3{std::cos(a) * 0.0016f, 0.0004f, std::sin(a) * 0.0016f},
                  {0.0021f, 0.0014f, 0.0014f}, a, 0.35f, 0.08f, 6.f, float(i) * 0.13f, 5, 3);
        if (i % 3 == 0) {
          addPebble(tip + V3{-std::cos(a) * 0.0011f, 0.0017f, -std::sin(a) * 0.0011f},
                    {0.0021f, 0.0020f, 0.0021f}, a, 0.f, 0.f, 7.f, float(i) * 0.17f, 5, 3);
        }
      }
      finish(MeshKind::MossSporophyteStalks, s);
    }

    // 4: DampPebbleCluster — 4 rounded damp forest/soil pebbles
    {
      uint32_t s = uint32_t(indices.size());
      addPebble({0.000f, 0.002f, 0.000f}, {0.022f, 0.012f, 0.017f}, 0.4f, 0.10f, 0.24f, 8.f, 0.13f);
      addPebble({0.028f, 0.001f, 0.014f}, {0.014f, 0.008f, 0.012f}, 1.9f, -0.12f, 0.20f, 8.f, 0.49f);
      addPebble({-0.022f, 0.001f, 0.016f}, {0.016f, 0.009f, 0.011f}, 2.7f, 0.08f, 0.28f, 8.f, 0.77f);
      addPebble({-0.010f, 0.000f, -0.021f}, {0.011f, 0.007f, 0.009f}, 0.9f, 0.05f, 0.22f, 8.f, 0.93f);
      finish(MeshKind::DampPebbleCluster, s);
    }

    // 5: DewBladeSprout — 5 arched micro seedling blades tipped with crystal dew beads!
    {
      uint32_t s = uint32_t(indices.size());
      for (int i = 0; i < 5; ++i) {
        float a = float(i) * 1.2566f + 0.22f;
        float len = 0.036f + 0.020f * std::fmod(float(i) * 0.618f, 1.f);
        float w = 0.0042f + 0.0016f * float(i % 2);
        addBlade({std::cos(a) * 0.005f, 0.000f, std::sin(a) * 0.005f}, a, len, w,
                 0.022f + 0.008f * float(i % 3), -0.006f, 9.f, 0.45f,
                 float(i) * 0.19f, (i % 2 == 0));
      }
      finish(MeshKind::DewBladeSprout, s);
    }

    // 6: GritPebbleScatter — 5 angular wind-sorted desert/highlands grit stones
    {
      uint32_t s = uint32_t(indices.size());
      addPebble({0.000f, 0.001f, 0.000f}, {0.019f, 0.010f, 0.013f}, 0.2f, 0.14f, 0.42f, 10.f, 0.11f, 6, 3);
      addPebble({0.026f, 0.000f, -0.011f}, {0.013f, 0.007f, 0.009f}, 0.5f, -0.10f, 0.45f, 10.f, 0.37f, 6, 3);
      addPebble({-0.023f, 0.000f, 0.014f}, {0.011f, 0.006f, 0.008f}, 1.1f, 0.12f, 0.40f, 10.f, 0.63f, 5, 3);
      addPebble({0.009f, 0.000f, 0.025f}, {0.009f, 0.005f, 0.007f}, 2.4f, 0.08f, 0.38f, 10.f, 0.81f, 5, 3);
      addPebble({-0.017f, 0.000f, -0.020f}, {0.010f, 0.006f, 0.007f}, 0.7f, -0.09f, 0.46f, 10.f, 0.94f, 5, 3);
      finish(MeshKind::GritPebbleScatter, s);
    }

    // 7: DesiccationCurl — realistic upturned polygonal evaporite crust flakes & crystalline halite rims!
    {
      uint32_t s = uint32_t(indices.size());
      // Builds a solid, organic convex polygonal evaporite crust plate with a
      // proud textured floor (never clips hollow holes on curved terrain!),
      // upturned crystalline outer lip, thick fractured mineral bevel, and
      // grounded recessed shadowed undercut underneath the curled rim.
      auto addEvaporitePlate = [&](V3 off, float yaw, float rx, float rz,
                                   float lipH, int sides, float curlBiasAng,
                                   float seed) {
        const float cy = std::cos(yaw), sy = std::sin(yaw);
        auto xform = [&](float lx, float ly, float lz) -> V3 {
          return {off.x + lx * cy + lz * sy, off.y + ly, off.z - lx * sy + lz * cy};
        };
        auto xformN = [&](float nx, float ny, float nz) -> V3 {
          return unit(V3{nx * cy + nz * sy, ny, -nx * sy + nz * cy});
        };

        std::vector<float> cornerR(static_cast<size_t>(sides), 1.f);
        for (int k = 0; k < sides; ++k) {
          float ak = float(k) * 6.2831853f / float(sides);
          float wobble = 0.88f + 0.13f * std::sin(ak * 2.f + seed * 9.3f) +
                         0.08f * std::cos(ak * 3.f - seed * 5.7f);
          cornerR[size_t(k)] = wobble;
        }
        const int subPerEdge = 3;
        const int ringN = sides * subPerEdge;
        // Solid raised center (2.4 mm above ground) so dish never clips open holes
        uint32_t cT = addVert(xform(0.f, 0.0024f, 0.f), xformN(0.f, 1.f, 0.f),
                              0.5f, 0.18f, 11.f, 0.80f, 0.f, seed);

        std::vector<uint32_t> midT(static_cast<size_t>(ringN + 1));
        std::vector<uint32_t> rimT(static_cast<size_t>(ringN + 1));
        std::vector<uint32_t> rimEdge(static_cast<size_t>(ringN + 1));
        std::vector<uint32_t> underB(static_cast<size_t>(ringN + 1));

        for (int i = 0; i <= ringN; ++i) {
          int iWrap = i % ringN;
          int eIdx = iWrap / subPerEdge;
          int eNext = (eIdx + 1) % sides;
          float frac = float(iWrap % subPerEdge) / float(subPerEdge);

          float a0 = float(eIdx) * 6.2831853f / float(sides);
          float a1 = float(eNext) * 6.2831853f / float(sides);
          float p0x = std::cos(a0) * rx * cornerR[size_t(eIdx)];
          float p0z = std::sin(a0) * rz * cornerR[size_t(eIdx)];
          float p1x = std::cos(a1) * rx * cornerR[size_t(eNext)];
          float p1z = std::sin(a1) * rz * cornerR[size_t(eNext)];

          float lx = p0x + (p1x - p0x) * frac;
          float lz = p0z + (p1z - p0z) * frac;
          float ang = std::atan2(lz, lx);
          // Subtle jagged crystalline salt-crust micro-serration (no star cutouts!)
          float microChip = 1.f + 0.055f * std::sin(float(iWrap) * 2.3f + seed * 17.f) +
                            0.032f * std::cos(float(iWrap) * 4.1f - seed * 11.f);
          lx *= microChip;
          lz *= microChip;

          float bias = 0.5f + 0.5f * std::cos(ang - curlBiasAng);
          float crustBump = 0.0009f * std::sin(float(iWrap) * 3.1f + seed * 13.f);
          float edgeLift = lipH * (0.34f + 0.66f * bias * bias) + std::max(0.f, crustBump);
          float midLift = edgeLift * 0.28f;
          float thick = 0.0022f + 0.0012f * (1.f - bias);

          float outLen = std::max(std::hypot(lx, lz), 1e-4f);
          float dirX = lx / outLen, dirZ = lz / outLen;

          // Inner bumpy evaporite dish ring (r = 0.58)
          midT[size_t(i)] = addVert(
              xform(lx * 0.58f, 0.0027f + midLift + crustBump * 0.4f, lz * 0.58f),
              xformN(-dirX * (midLift / (outLen * 0.58f)) * 0.85f, 1.f,
                     -dirZ * (midLift / (outLen * 0.58f)) * 0.85f),
              0.5f + 0.30f * dirX, 0.45f, 11.f, 0.86f + 0.06f * bias, 0.f, seed);

          // Upturned crystalline alabaster rim lip (r = 1.0)
          float yTop = 0.0034f + edgeLift;
          float slopeTilt = std::clamp(edgeLift / std::max(outLen * 0.42f, 0.008f), 0.14f, 0.72f);
          rimT[size_t(i)] = addVert(
              xform(lx, yTop, lz),
              xformN(-dirX * slopeTilt, 1.f, -dirZ * slopeTilt),
              0.5f + 0.5f * dirX, 0.98f, 11.f, 1.0f, 0.f, seed);

          // Thick fractured crystalline mineral lip edge
          float yBot = std::max(0.0006f, yTop - thick);
          rimEdge[size_t(i)] = addVert(
              xform(lx * 0.975f, yBot, lz * 0.975f),
              xformN(dirX * 0.88f, -0.36f, dirZ * 0.88f),
              0.5f + 0.5f * dirX, 0.72f, 11.f, 0.52f, 0.f, seed);

          // Grounded warm shadowed undercut skirt dipping cleanly into pan (-2.2 mm)
          underB[size_t(i)] = addVert(
              xform(lx * 0.76f, -0.0022f, lz * 0.76f),
              xformN(dirX * 0.45f, -0.88f, dirZ * 0.45f),
              0.5f + 0.36f * dirX, 0.04f, 11.f, 0.24f, 0.f, seed);
        }

        for (int i = 0; i < ringN; ++i) {
          addTri(cT, midT[size_t(i)], midT[size_t(i + 1)]);
          addQuad(midT[size_t(i)], rimT[size_t(i)], rimT[size_t(i + 1)], midT[size_t(i + 1)]);
          addQuad(rimT[size_t(i)], rimEdge[size_t(i)], rimEdge[size_t(i + 1)], rimT[size_t(i + 1)]);
          addQuad(rimEdge[size_t(i)], underB[size_t(i)], underB[size_t(i + 1)], rimEdge[size_t(i + 1)]);
        }
      };

      // Three cleanly separated abutting polygonal evaporite crust flakes (zero self-intersection!)
      addEvaporitePlate({-0.018f, 0.f, 0.014f}, 0.22f, 0.042f, 0.034f, 0.0082f, 6, 0.45f, 0.19f);
      addEvaporitePlate({0.052f, 0.f, -0.014f}, 1.38f, 0.033f, 0.027f, 0.0070f, 5, 3.60f, 0.57f);
      addEvaporitePlate({-0.044f, 0.f, -0.042f}, 2.75f, 0.028f, 0.023f, 0.0062f, 5, 5.10f, 0.84f);
      finish(MeshKind::DesiccationCurl, s);
    }

    // 8: LichenFleckCluster — 3 scalloped foliose rock-lichen rosettes
    {
      uint32_t s = uint32_t(indices.size());
      auto addRosette = [&](V3 off, float rad, float seed) {
        const int lobes = 10;
        uint32_t c = addVert(off + V3{0.f, 0.0022f, 0.f}, {0.f, 1.f, 0.f}, 0.5f, 0.5f, 12.f, 0.72f, 0.f, seed);
        std::vector<uint32_t> rim(size_t(lobes + 1));
        for (int i = 0; i <= lobes; ++i) {
          float u = float(i % lobes) / float(lobes);
          float a = u * 6.2831853f;
          float scallop = 0.72f + 0.36f * std::abs(std::sin(a * 3.5f + seed * 7.f));
          float r = rad * scallop;
          float curlY = 0.0018f + 0.0028f * std::abs(std::sin(a * 3.5f + seed * 7.f));
          V3 p = off + V3{std::cos(a) * r, curlY, std::sin(a) * r};
          V3 n = unit(V3{-std::cos(a) * 0.25f, 1.f, -std::sin(a) * 0.25f});
          rim[size_t(i)] = addVert(p, n, 0.5f + 0.5f * std::cos(a), 0.5f + 0.5f * std::sin(a), 12.f, 0.98f, 0.f, seed);
        }
        for (int i = 0; i < lobes; ++i)
          addTri(c, rim[size_t(i)], rim[size_t(i + 1)]);
      };
      addRosette({0.000f, 0.f, 0.000f}, 0.032f, 0.14f);
      addRosette({0.028f, 0.f, 0.017f}, 0.020f, 0.56f);
      addRosette({-0.023f, 0.f, 0.015f}, 0.018f, 0.88f);
      finish(MeshKind::LichenFleckCluster, s);
    }

    // 9: DryGrassHusk — 5 slender bent arid grass stalks & split seed husks
    {
      uint32_t s = uint32_t(indices.size());
      for (int i = 0; i < 5; ++i) {
        float a = float(i) * 1.28f + 0.4f;
        float len = 0.055f + 0.032f * std::fmod(float(i) * 0.618f, 1.f);
        addBlade({std::cos(a) * 0.007f, 0.000f, std::sin(a) * 0.007f}, a, len,
                 0.0028f, 0.026f + 0.012f * float(i % 2), -0.010f, 13.f, 0.55f,
                 float(i) * 0.21f, false);
      }
      finish(MeshKind::DryGrassHusk, s);
    }

    // 10: WetRiverPebbleCluster — 5 smooth flattened ellipsoidal wet river cobbles
    {
      uint32_t s = uint32_t(indices.size());
      addPebble({0.000f, 0.002f, 0.000f}, {0.028f, 0.011f, 0.021f}, 0.3f, 0.04f, 0.10f, 8.f, 0.17f, 8, 4);
      addPebble({0.032f, 0.001f, 0.012f}, {0.020f, 0.008f, 0.015f}, 1.4f, -0.05f, 0.12f, 8.f, 0.43f, 7, 4);
      addPebble({-0.026f, 0.001f, 0.018f}, {0.018f, 0.008f, 0.014f}, 2.6f, 0.06f, 0.09f, 8.f, 0.69f, 7, 4);
      addPebble({-0.012f, 0.001f, -0.024f}, {0.015f, 0.007f, 0.012f}, 0.8f, 0.03f, 0.11f, 8.f, 0.85f, 6, 3);
      addPebble({0.016f, 0.000f, -0.022f}, {0.011f, 0.005f, 0.009f}, 2.0f, -0.04f, 0.10f, 8.f, 0.97f, 6, 3);
      finish(MeshKind::WetRiverPebbleCluster, s);
    }

    // 11: ShellBarnacleCluster — 2 curved ribbed broken bivalve shells + 4 conical barnacles
    {
      uint32_t s = uint32_t(indices.size());
      auto addShell = [&](V3 off, float yaw, float rad, bool cupUp, float seed) {
        const float cy = std::cos(yaw), sy = std::sin(yaw);
        const int segA = 7, segR = 3;
        std::vector<uint32_t> grid((segR + 1) * (segA + 1));
        for (int ir = 0; ir <= segR; ++ir) {
          float rf = float(ir) / float(segR);
          for (int ia = 0; ia <= segA; ++ia) {
            float af = float(ia) / float(segA);
            float ang = (af - 0.5f) * 2.15f;
            float r = rad * rf;
            float rib = 0.0009f * std::sin(af * 22.f) * rf;
            float dome = std::sin(rf * 2.4f) * rad * 0.28f;
            float y = cupUp ? (rad * 0.28f - dome + 0.0015f) : (dome + 0.0010f);
            float lx = std::cos(ang) * r;
            float lz = std::sin(ang) * r;
            V3 p{off.x + lx * cy + lz * sy, off.y + y + rib, off.z - lx * sy + lz * cy};
            V3 nLocal = unit(V3{std::cos(ang) * (cupUp ? -0.35f : 0.35f) * rf,
                                cupUp ? 1.f : 1.f,
                                std::sin(ang) * (cupUp ? -0.35f : 0.35f) * rf});
            V3 n{nLocal.x * cy + nLocal.z * sy, nLocal.y, -nLocal.x * sy + nLocal.z * cy};
            // Encode cupUp inside u (>0.5 vs <=0.5) via extra.z sign or v
            grid[size_t(ir * (segA + 1) + ia)] =
                addVert(p, n, af, cupUp ? (0.5f + 0.5f * rf) : (0.5f * rf), 14.f,
                        0.65f + 0.35f * rf, 0.f, seed);
          }
        }
        for (int ir = 0; ir < segR; ++ir) {
          for (int ia = 0; ia < segA; ++ia) {
            int i0 = ir * (segA + 1) + ia;
            addQuad(grid[size_t(i0)], grid[size_t(i0 + 1)],
                    grid[size_t(i0 + segA + 2)], grid[size_t(i0 + segA + 1)]);
          }
        }
      };
      addShell({-0.010f, 0.f, -0.004f}, 0.4f, 0.024f, true, 0.22f);
      addShell({0.020f, 0.f, 0.012f}, 2.4f, 0.018f, false, 0.68f);
      // 4 miniature conical ridged barnacles / algae bumps
      struct BarnSpec { V3 c; float r, h, seed; };
      constexpr BarnSpec barns[] = {
          {{0.006f, 0.f, -0.016f}, 0.0075f, 0.0068f, 0.15f},
          {{0.015f, 0.f, -0.012f}, 0.0058f, 0.0052f, 0.41f},
          {{-0.018f, 0.f, 0.014f}, 0.0065f, 0.0058f, 0.72f},
          {{-0.009f, 0.f, 0.019f}, 0.0050f, 0.0046f, 0.89f},
      };
      for (const auto &b : barns) {
        addTube({b.c - V3{0.f, 0.001f, 0.f}, b.c + V3{0.f, b.h * 0.55f, 0.f},
                 b.c + V3{0.f, b.h, 0.f}},
                {b.r, b.r * 0.72f, b.r * 0.36f}, 6, 15.f, 0.f, 0.f, b.seed, true);
      }
      finish(MeshKind::ShellBarnacleCluster, s);
    }

    return slices;
  }
};

inline const std::string microVertexSource = R"GLSL(#version 460 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aUvMat;
layout(location = 3) in vec3 aExtra;

struct MicroInstance {
  vec4 relScale;     // rel.xyz, scale
  vec4 rightWet;     // right.xyz, wetness
  vec4 upDew;        // up.xyz, dewStrength
  vec4 fwdTint;      // forward.xyz, tintSeed
  vec4 saltPhase;    // saltMode, phase, pad, pad
};

layout(std430, binding = 0) readonly buffer MicroInstances {
  MicroInstance instances[];
};

uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir;
uniform int baseInstanceOffset;
uniform float windTime;
uniform float windStrength;
uniform vec2 fadeRange; // (fadeStartM = 3.0, fadeEndM = 4.2)

out vec3 vRel;
out vec3 vNormal;
out vec3 vUp;
out vec3 vLocalPos;
out vec2 vUV;
out float vAO;
out float vWet;
out float vDew;
out float vTint;
out float vSaltMode;
out float vSubSeed;
out vec3 vTangent;
flat out int vMat;

void main() {
  MicroInstance inst = instances[baseInstanceOffset + gl_InstanceID];
  vec3 relAnchor = inst.relScale.xyz;
  float dist = length(relAnchor);
  float fade = 1.0 - smoothstep(fadeRange.x, fadeRange.y, dist);
  // Also protect ultra-near lens clip (< 0.05 m) smoothly.
  fade *= smoothstep(0.035, 0.075, dist);
  float sc = inst.relScale.w * fade;

  vec3 localP = aPos * sc;
  // Cooked specimens (material 16+) carry their tangent in aExtra and never sway.
  bool cooked = aUvMat.z > 15.5;
  // Gentle micro-breeze tremor strictly on flexible upright tips (sporophytes, sprouts, dry grass).
  if (!cooked && aExtra.y > 0.001 && fade > 0.01) {
    float gust = sin(windTime * 2.8 + inst.saltPhase.y * 6.2831853 + localP.x * 18.0) *
                 (0.55 + 0.45 * cos(windTime * 1.45 - inst.saltPhase.y * 3.7));
    float sway = aExtra.y * (0.0018 + 0.0032 * clamp(windStrength, 0.0, 2.0)) * gust * fade;
    localP.x += sway;
    localP.z += sway * 0.55;
  }

  vec3 R = inst.rightWet.xyz;
  vec3 U = inst.upDew.xyz;
  vec3 F = inst.fwdTint.xyz;

  vec3 rel = relAnchor + R * localP.x + U * localP.y + F * localP.z;
  vec3 nW = normalize(R * aNormal.x + U * aNormal.y + F * aNormal.z);

  vRel = rel;
  vNormal = nW;
  vUp = U;
  vLocalPos = aPos;
  vUV = aUvMat.xy;
  vAO = cooked ? 1.0 : aExtra.x;
  vTangent = cooked ? R * aExtra.x + U * aExtra.y + F * aExtra.z : vec3(0.0);
  vWet = inst.rightWet.w;
  vDew = inst.upDew.w;
  vTint = inst.fwdTint.w;
  vSaltMode = inst.saltPhase.x;
  vSubSeed = cooked ? 0.5 : aExtra.z;
  vMat = int(aUvMat.z + 0.5);

  vec3 camPos = vec3(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir));
  gl_Position = projection * vec4(camPos, 1.0);
}
)GLSL";

inline const std::string microFragmentSource =
    std::string("#version 460 core\n") + gbuffer::outputs + pbrGLSL +
    skyProbeGLSL + shadowGLSL + farShadowGLSL + terrainLightGLSL + R"GLSL(
uniform float rainWetness;
// Cooked specimen maps: layer 3 * specimen + {0 albedo (sRGB), 1 normal, 2 ORM}.
uniform sampler2DArray specimenMaps;

in vec3 vRel;
in vec3 vNormal;
in vec3 vUp;
in vec3 vLocalPos;
in vec2 vUV;
in float vAO;
in float vWet;
in float vDew;
in float vTint;
in float vSaltMode;
in float vSubSeed;
in vec3 vTangent;
flat in int vMat;

layout(location = 0) out vec4 color;

float mHash(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.x + p.y) * p.z);
}

float mNoise(vec3 p) {
  vec3 i = floor(p), f = p - i;
  f = f * f * (3.0 - 2.0 * f);
  const vec2 k = vec2(0.0, 1.0);
  float a = mix(mix(mHash(i), mHash(i + k.yxx), f.x),
                mix(mHash(i + k.xyx), mHash(i + k.yyx), f.x), f.y);
  float b = mix(mix(mHash(i + k.xxy), mHash(i + k.yxy), f.x),
                mix(mHash(i + k.xyy), mHash(i + k.yyy), f.x), f.y);
  return mix(a, b, f.z);
}

// Estevez & Kulla (2017) Charlie sheen NDF for velvet moss, lichen & bark micro-fuzz.
float charlieSheenD(float rough, float NoH) {
  float invR = 1.0 / max(rough, 0.08);
  float cos2h = NoH * NoH;
  float sin2h = max(1.0 - cos2h, 0.0078125);
  return (2.0 + invR) * pow(sin2h, invR * 0.5) / (2.0 * PI);
}

void main() {
  vec3 up = normalize(vUp);
  vec3 view = normalize(-vRel);
  vec3 n = normalize(vNormal);
  if (!gl_FrontFacing)
    n = -n;

  float wet = clamp(max(vWet, rainWetness * 0.75), 0.0, 1.0);
  float g1 = mNoise(vLocalPos * 140.0 + vec3(vTint * 19.0, vSubSeed * 27.0, 7.3));
  float g2 = mNoise(vLocalPos * 360.0 + vec3(vSubSeed * 41.0, vTint * 13.0, 19.1));
  float grain = 0.62 * g1 + 0.38 * g2;

  vec3 albedo = vec3(0.2);
  float rough = 0.80;
  vec3 f0 = vec3(0.036);
  float velvet = 0.0;
  vec3 velvetCol = vec3(0.16, 0.24, 0.08);
  float transmission = 0.0;
  vec3 sssTint = vec3(1.15, 0.85, 0.35);
  float coatWet = 0.0;
  float sparkleMask = 0.0;
  float nacre = 0.0;
  bool isDew = (vMat == 7);
  bool cooked = (vMat >= 16);
  float matAO = 1.0;

  if (cooked) {
    // Stage 2B photogrammetry specimen: baked albedo / normal / ORM, matte when dry.
    int code = vMat - 16;
    int sp = code >> 1;
    float layer = float(sp * 3);
    vec3 albedoTex = texture(specimenMaps, vec3(vUV, layer)).rgb;
    vec3 nTex = texture(specimenMaps, vec3(vUV, layer + 1.0)).xyz * 2.0 - 1.0;
    vec3 orm = texture(specimenMaps, vec3(vUV, layer + 2.0)).rgb;
    albedo = mix(albedoTex / 12.92, pow((albedoTex + 0.055) / 1.055, vec3(2.4)),
                 step(vec3(0.04045), albedoTex));
    // Per-instance tone drift so neighbouring clusters never read as clones.
    albedo *= 0.88 + 0.24 * vTint;
    matAO = orm.r;
    rough = orm.g;
    vec3 T = vTangent - n * dot(n, vTangent);
    if (dot(T, T) > 1e-10) {
      T = normalize(T);
      vec3 B = cross(n, T) * (((code & 1) == 1) ? -1.0 : 1.0);
      n = normalize(T * nTex.x + B * nTex.y + n * max(nTex.z, 0.05));
    }
    float porous = 1.0;
    if (sp == 0) {
      sparkleMask = 0.30; // quartz and mica grains in dry desert pebbles
    } else if (sp == 1) {
      sparkleMask = 1.0;  // halite crystal facets
      velvet = 0.10;
      velvetCol = vec3(0.85, 0.88, 0.92);
      porous = 0.4;
    } else if (sp == 2) {
      velvet = 0.18;
      velvetCol = vec3(0.12, 0.09, 0.05);
    } else if (sp == 3) {
      velvet = 0.32;
      velvetCol = albedo * 1.1;
      transmission = 0.30;
      sssTint = vec3(1.30, 0.90, 0.45);
    }
    // Water only from context (rain, damp floor, splash zone): porous
    // surfaces darken and take a thin film. Dry specimens stay matte.
    // River cobbles sit in the splash zone: never fully dry, and their warm
    // jasper tones mute under the water film.
    if (sp == 4) {
      wet = max(wet, 0.6);
      albedo = mix(vec3(dot(albedo, vec3(0.2126, 0.7152, 0.0722))), albedo, 0.6);
    }
    albedo *= mix(1.0, 0.55, wet * porous);
    rough = mix(rough, sp == 4 ? 0.10 : 0.24, wet * 0.85);
    coatWet = wet * (sp == 4 ? 0.85 : 0.45);
    if (sp == 4)
      sparkleMask = 0.25 * wet;
  } else if (vMat == 0) {
    // Weathered woodland twig / snapped branchlet
    vec3 darkBark = vec3(0.048, 0.030, 0.018);
    vec3 warmBark = vec3(0.165, 0.112, 0.068);
    albedo = mix(darkBark, warmBark, clamp(grain * 0.75 + vTint * 0.35, 0.0, 1.0));
    rough = mix(0.86, 0.32, wet * 0.72);
    velvet = 0.22 * (1.0 - wet * 0.6);
    velvetCol = vec3(0.18, 0.14, 0.09);
    coatWet = wet * 0.55;
  } else if (vMat == 1) {
    // Fallen pine needles & copper-russet forest litter bits
    vec3 pineRust = vec3(0.145, 0.056, 0.018);
    vec3 amberLeaf = vec3(0.265, 0.132, 0.034);
    vec3 oliveNeedle = vec3(0.088, 0.082, 0.028);
    vec3 baseCol = mix(pineRust, amberLeaf, vTint);
    albedo = mix(baseCol, oliveNeedle, smoothstep(0.55, 0.92, vSubSeed)) * (0.76 + 0.44 * grain);
    rough = mix(0.56, 0.20, wet * 0.78);
    transmission = 0.26;
    sssTint = vec3(1.35, 0.74, 0.24);
    coatWet = wet * 0.65;
  } else if (vMat == 2) {
    // Rich dark cedar/walnut fissured bark shard with subtle damp moss edge
    vec3 crevice = vec3(0.022, 0.014, 0.009);
    vec3 ridge = mix(vec3(0.115, 0.068, 0.036), vec3(0.165, 0.108, 0.062), vTint);
    float fiber = mNoise(vec3(vUV.x * 26.0, vUV.y * 5.0, vTint * 17.0));
    albedo = mix(crevice, ridge, smoothstep(0.24, 0.80, fiber * 0.65 + grain * 0.35));
    albedo = mix(albedo, vec3(0.035, 0.068, 0.016), wet * smoothstep(0.68, 0.94, grain) * 0.45);
    rough = mix(0.88, 0.34, wet * 0.70);
    velvet = 0.24 * (1.0 - wet * 0.55);
    velvetCol = vec3(0.12, 0.09, 0.05);
    coatWet = wet * 0.48;
  } else if (vMat == 3) {
    // Miniature mushroom / shelf-fungi cap (translucent cream-amber/terracotta)
    vec3 honeyCap = mix(vec3(0.52, 0.31, 0.12), vec3(0.76, 0.62, 0.38), vTint);
    vec3 paleCap = vec3(0.74, 0.68, 0.56);
    albedo = mix(honeyCap, paleCap, smoothstep(0.62, 0.96, vSubSeed)) * (0.78 + 0.36 * vUV.y);
    rough = mix(0.46, 0.18, wet * 0.70);
    transmission = 0.62;
    sssTint = vec3(1.42, 0.92, 0.42);
    velvet = 0.20;
    velvetCol = albedo * 1.15;
    coatWet = wet * 0.55;
  } else if (vMat == 4) {
    // Slender translucent mushroom stem & gills
    albedo = vec3(0.68, 0.60, 0.46) * (0.74 + 0.35 * vUV.y);
    rough = 0.52;
    transmission = 0.48;
    sssTint = vec3(1.30, 1.05, 0.68);
  } else if (vMat == 5) {
    // Plush dark forest-emerald velvet moss cushion dome
    vec3 deepMoss = vec3(0.012, 0.036, 0.007);
    vec3 brightMoss = vec3(0.046, 0.098, 0.015);
    albedo = mix(deepMoss, brightMoss, clamp(grain * 0.65 + vTint * 0.35, 0.0, 1.0));
    rough = 0.95;
    velvet = 0.95 * (1.0 - wet * 0.30);
    velvetCol = vec3(0.11, 0.22, 0.032);
    transmission = 0.16;
    sssTint = vec3(0.55, 1.25, 0.22);
  } else if (vMat == 6) {
    // Hair-thin copper-amber moss sporophyte stalks & spore capsules
    vec3 stalkCol = mix(vec3(0.32, 0.14, 0.03), vec3(0.48, 0.28, 0.05), vUV.y);
    albedo = mix(stalkCol, vec3(0.14, 0.26, 0.04), (1.0 - vUV.y) * 0.45);
    rough = 0.48;
    transmission = 0.58;
    sssTint = vec3(1.55, 0.88, 0.22);
    velvet = 0.35;
    velvetCol = vec3(0.44, 0.28, 0.08);
  } else if (vMat == 7) {
    // Crystal micro dew-bead droplet perched on moss/leaf tip!
    albedo = vec3(0.04, 0.06, 0.05);
    rough = 0.032;
    f0 = vec3(0.024);
    coatWet = 1.0;
    transmission = 0.85 * max(vDew, 0.25);
    sssTint = vec3(1.45, 1.65, 1.35);
  } else if (vMat == 8) {
    // Damp humus & wet river cobbles / pebbles
    vec3 darkSlate = vec3(0.038, 0.042, 0.046);
    vec3 warmGranite = vec3(0.18, 0.155, 0.13);
    vec3 ochreStone = vec3(0.24, 0.165, 0.095);
    vec3 pCol = mix(darkSlate, warmGranite, vSubSeed);
    pCol = mix(pCol, ochreStone, smoothstep(0.60, 0.95, vTint) * 0.65);
    albedo = pCol * (0.74 + 0.48 * grain);
    // Wet stones darken naturally and pick up a crisp thin-film mirror glaze.
    albedo *= mix(1.0, 0.54, wet);
    rough = mix(0.68, 0.12, wet);
    coatWet = 0.25 + 0.75 * wet;
    sparkleMask = 0.35 * wet;
  } else if (vMat == 9) {
    // Vibrant young woodland/jungle sprout leaflet
    vec3 deepLeaf = vec3(0.036, 0.125, 0.022);
    vec3 sunLeaf = vec3(0.145, 0.295, 0.042);
    albedo = mix(deepLeaf, sunLeaf, clamp(vUV.y * 0.65 + vTint * 0.35, 0.0, 1.0));
    rough = mix(0.42, 0.16, wet * 0.8);
    transmission = 0.64;
    sssTint = vec3(0.85, 1.55, 0.28);
    velvet = 0.26;
    velvetCol = vec3(0.16, 0.32, 0.05);
    coatWet = wet * 0.55;
  } else if (vMat == 10) {
    // Wind-sorted desert & highland angular grit / quartz pebbles
    vec3 basalt = vec3(0.095, 0.082, 0.072);
    vec3 sandstone = vec3(0.46, 0.30, 0.17);
    vec3 paleQuartz = vec3(0.66, 0.58, 0.45);
    vec3 gritCol = mix(sandstone, basalt, smoothstep(0.35, 0.85, vSubSeed));
    gritCol = mix(gritCol, paleQuartz, smoothstep(0.70, 0.96, vTint));
    albedo = gritCol * (0.78 + 0.42 * grain);
    rough = mix(0.76, 0.42, smoothstep(0.70, 0.96, vTint));
    sparkleMask = 0.65;
  } else if (vMat == 11) {
    // Upturned polygonal desiccation mud flake OR bright alabaster halite evaporite crust!
    float rimMask = smoothstep(0.42, 0.94, vUV.y);
    float undercut = smoothstep(0.32, 0.08, vUV.y) * smoothstep(0.55, 0.20, vAO);
    vec3 dryMudFloor = mix(vec3(0.30, 0.18, 0.10), vec3(0.46, 0.30, 0.17), vTint);
    vec3 dryMudRim = mix(dryMudFloor, vec3(0.62, 0.47, 0.30), rimMask * 0.65);
    vec3 dryMud = mix(dryMudRim, vec3(0.18, 0.11, 0.06), undercut) * (0.84 + 0.30 * grain);

    vec3 haliteDish = mix(vec3(0.82, 0.80, 0.75), vec3(0.91, 0.89, 0.84), grain * 0.6 + vTint * 0.4);
    vec3 haliteAlabaster = mix(vec3(0.95, 0.94, 0.90), vec3(1.00, 0.99, 0.96), grain * 0.5 + rimMask * 0.5);
    vec3 haliteUndercut = vec3(0.48, 0.40, 0.31) * (0.80 + 0.28 * grain);
    vec3 halite = mix(haliteDish, haliteAlabaster, rimMask);
    halite = mix(halite, haliteUndercut, undercut * 0.90);

    albedo = mix(dryMud, halite, vSaltMode);
    rough = mix(0.84, mix(0.64, 0.36, rimMask), vSaltMode);
    f0 = mix(vec3(0.036), vec3(0.048), vSaltMode * rimMask);
    sparkleMask = mix(0.20, 0.55 + 0.95 * rimMask, vSaltMode) * (1.0 - undercut);
    transmission = 0.38 * vSaltMode * rimMask;
    sssTint = vec3(1.18, 1.12, 1.02);
    velvet = 0.20 * vSaltMode * rimMask;
    velvetCol = vec3(0.94, 0.95, 0.97);
  } else if (vMat == 12) {
    // Crustose & foliose rock lichen rosette (chartreuse, sage, rust-orange)
    vec3 sage = vec3(0.26, 0.34, 0.20);
    vec3 chart = vec3(0.34, 0.40, 0.08);
    vec3 rust = vec3(0.46, 0.20, 0.05);
    vec3 lCol = vTint < 0.5 ? mix(sage, chart, vTint * 2.0)
                            : mix(chart, rust, (vTint - 0.5) * 2.0);
    albedo = lCol * (0.78 + 0.40 * grain);
    rough = 0.92;
    velvet = 0.68;
    velvetCol = lCol * 1.15;
  } else if (vMat == 13) {
    // Dry golden grass husks & arid stems
    albedo = mix(vec3(0.32, 0.23, 0.11), vec3(0.54, 0.41, 0.19), vUV.y * 0.6 + vTint * 0.4);
    rough = 0.68;
    transmission = 0.45;
    sssTint = vec3(1.45, 1.05, 0.42);
    velvet = 0.30;
    velvetCol = vec3(0.48, 0.38, 0.20);
  } else if (vMat == 14) {
    // Broken river/marine shell fragment (chalky cream-buff exterior, warm pearl-ivory inner cup)
    bool innerCup = (vUV.y >= 0.5);
    vec3 outerShell = mix(vec3(0.58, 0.52, 0.44), vec3(0.40, 0.36, 0.31), grain);
    vec3 innerPearl = vec3(0.76, 0.71, 0.64);
    albedo = innerCup ? innerPearl : outerShell;
    rough = innerCup ? mix(0.28, 0.14, wet) : mix(0.74, 0.30, wet);
    nacre = innerCup ? 1.0 : 0.0;
    coatWet = 0.25 + 0.55 * wet;
  } else {
    // Intertidal ridged conical barnacle & wet algae base
    vec3 algaeBase = vec3(0.032, 0.072, 0.026);
    vec3 barnChalk = vec3(0.56, 0.54, 0.49) * (0.78 + 0.38 * grain);
    albedo = mix(algaeBase, barnChalk, smoothstep(0.18, 0.58, vUV.y));
    rough = mix(0.28, 0.74, smoothstep(0.15, 0.65, vUV.y)) * mix(1.0, 0.45, wet);
    coatWet = wet * 0.75;
  }

  // Perturb normal slightly with organic micro-grain so tiny faces read tactile.
  vec3 dpx = dFdx(vRel), dpy = dFdy(vRel);
  float gx = dFdx(grain), gy = dFdy(grain);
  if (!isDew && !cooked) {
    vec3 bump = dpx * gx + dpy * gy;
    float bl = dot(bump, bump);
    if (bl > 1e-16)
      n = normalize(n - bump * inversesqrt(bl) * 0.06);
  }

  float NoV = clamp(dot(n, view), 0.001, 1.0);
  float signedNoL = dot(n, sun);
  float NoL = max(signedNoL, 0.0);
  vec3 H = normalize(view + sun);
  float NoH = max(dot(n, H), 0.0);
  float VoH = max(dot(view, H), 0.0);

  vec3 sunCol = sunColorAt(up, 0.0);
  float volumeShare = 0.0;
  float lit = dot(sunCol, vec3(1.0)) > 0.0
                  ? terrainShadow(vRel, n, up, 0.0, volumeShare)
                  : 0.0;
  ForestLight stand = forestSample(vRel, n);
  lit *= mix(1.0, stand.sunT, volumeShare);
  vec3 directLight = sunCol * lit;

  float alpha = max(rough * rough, 0.002);
  vec3 F = fresnelSchlick(f0, VoH);
  vec3 spec = (NoL > 0.0 && lit > 0.0001)
                  ? F * PI * distributionGGX(NoH, alpha) * visibilityGGX(NoV, NoL, alpha)
                  : vec3(0.0);

  // Subtle warm mother-of-pearl sheen on shell interiors (never electric blue).
  if (nacre > 0.5) {
    float iridPhase = (1.0 - NoV) * 4.2 + vTint * 3.14;
    vec3 irid = vec3(1.06, 0.98, 0.94) + 0.18 * cos(iridPhase + vec3(0.0, 2.094, 4.188));
    spec *= irid;
  }

  float ao = cooked ? clamp(matAO, 0.18, 1.0) : clamp(vAO, 0.30, 1.0);
  float occ = ao * stand.skyT;
  vec3 skyDiff = skyIrradiance(n, up, sun) * occ;
  vec3 skySpec = skyReflection(reflect(-view, n), up, sun, rough);
  vec2 dfg = textureLod(iblBRDF, vec2(NoV, rough), 0.0).rg;
  vec3 mirror = f0 * dfg.x + dfg.y;

  vec3 radiance = albedo * (1.0 - mirror) * (skyDiff + stand.bounce * 0.52 * ao) +
                  mirror * skySpec * occ * (1.0 - rough * 0.55);
  radiance += directLight * (NoL * (albedo * (1.0 - F) + spec));

  // Velvet grazing rim fuzz (Charlie sheen) on moss, lichen, bark & organic micro-props.
  if (velvet > 0.01) {
    float cD = charlieSheenD(0.44, NoH);
    float graze = pow(1.0 - NoV, 2.6);
    float wrapSun = max(0.0, (signedNoL + 0.38) / 1.38);
    radiance += velvetCol * velvet *
                (directLight * (0.28 * cD * wrapSun + 0.36 * graze * wrapSun) +
                 skyIrradiance(up, up, sun) * graze * 0.72 * occ);
  }

  // Wet thin-film clearcoat micro-specular & crystal dew-bead Fresnel glint!
  if (coatWet > 0.02) {
    float cRough = isDew ? 0.032 : mix(0.18, 0.055, coatWet);
    float cAlpha = cRough * cRough;
    float fCoat = 0.022 + 0.978 * pow(1.0 - NoV, 5.0);
    vec3 cSpec = (NoL > 0.0 && lit > 0.0001)
                     ? vec3(0.022 + 0.978 * pow(1.0 - VoH, 5.0)) * PI *
                           distributionGGX(NoH, cAlpha) * visibilityGGX(NoV, NoL, cAlpha) * NoL
                     : vec3(0.0);
    vec3 cSky = skyReflection(reflect(-view, n), up, sun, cRough);
    float dewBoost = isDew ? (1.15 + 1.35 * vDew) : 0.72;
    radiance += (directLight * cSpec * 1.15 + cSky * fCoat * occ) * coatWet * dewBoost;
  }

  // Band-limited crystalline micro-glint on salt curls, quartz grit & wet mica.
  if (sparkleMask > 0.02 && NoL > 0.0 && lit > 0.0001) {
    float px = max(length(dpx), length(dpy));
    float band = 1.0 - smoothstep(0.0025, 0.028, px);
    if (band > 0.01) {
      vec3 cell = floor(vLocalPos * 260.0 + vec3(vTint * 37.0, vSubSeed * 53.0, 11.0));
      float h1 = mHash(cell);
      float h2 = mHash(cell + 17.3);
      float h3 = mHash(cell + 43.1);
      vec3 microN = normalize(n + (vec3(h1, h2, h3) - 0.5) * 0.85);
      float glint = smoothstep(0.992, 0.9994, max(dot(microN, H), 0.0)) * step(0.45, h1);
      vec3 glintTint = mix(vec3(2.4, 1.9, 1.3), vec3(2.8, 3.0, 3.2), vSaltMode);
      radiance += directLight * glint * sparkleMask * band * glintTint * NoL;
    }
  }

  // Backlit subsurface translucency on mushrooms, dew beads, sprouts & dry husks.
  if (transmission > 0.01) {
    float back = pow(max(-signedNoL, 0.0), 0.9);
    float fwd = pow(max(dot(view, -sun), 0.0), isDew ? 6.0 : 3.0);
    vec3 through = isDew ? sssTint : pow(max(albedo, vec3(0.008)), vec3(0.68)) * sssTint;
    radiance += through * transmission *
                (directLight * (back * 0.72 + fwd * (isDew ? 2.4 : 1.15)) +
                 skyIrradiance(up, up, sun) * 0.16 * occ);
  }

  radiance += headlampSurface(vRel, n, view, albedo, rough, f0);
  storeMaterial(isDew ? vec3(0.45) : albedo, n, rough);
  color = vec4(radiance, 1.0);
}
)GLSL";

// The dune-wind chart the surface shader lays evaporite crust in: ergDivide,
// ergAlong and ergAcross from runtime/planet_surface.hpp.
struct CrustChart {
  V3 divide{};
  V3 along[2]{};
  V3 across[2]{};
};

// The terrain triangle the frame draws under one direction from the planet's
// centre: its height above the datum, its normal, and a number that changes
// when a different mesh comes to cover the place.
struct DrawnGround {
  float height = 0.f;
  V3 normal{0.f, 1.f, 0.f};
  uint64_t mesh = 0;
};
// False where the globe pass draws no ground and the field is to be trusted.
using DrawnGroundFn = std::function<bool(Axis, DrawnGround &)>;

class MicroDetailRenderer {
  struct CachedInstance {
    Axis worldPos;
    V3 right;
    V3 up;
    V3 forward;
    float scale;
    float wetness;
    float dewStrength;
    float tintSeed;
    float saltMode;
    float phase;
  };
  // What a prop slot reads from the ground and the water. The prop itself is
  // chosen again at every populate, because the sun and the snow move on.
  struct SurveyedSlot {
    uint32_t hash = 0;
    Axis dir{};
    float height = 0.f, water = 0.f, slope = 0.f;
    V3 normal{};
    field::TerrainField::Ground ground{};
    bool onMesh = false; // stands on the drawn mesh, not on the field
    // The spots this slot tried on a salt pan, for the prop in `seatFor`.
    SaltSeatKey seatFor{};
    std::array<SaltSeatTry, kCrustSeatAttempts> seatTries{};
  };
  CellWindow<SurveyedSlot> window;
  // The ground under each kept cell, and the last mesh change it was checked
  // against.
  struct CellGround : CellGroundRecord {
    uint64_t checked = 0;
  };
  std::vector<CellGround> cellGround = std::vector<CellGround>(decltype(window)::kCells);
  uint64_t meshEpoch = 1, windowMeshStamp = 0;
  uint64_t cellsScattered = 0;

  // Free stalk and blade ends of the upright props, for the dew. A blade that
  // already carries a modelled bead (material 7) keeps that one alone.
  std::array<std::vector<foliage_tips::Tip>, kMeshKindCount> dewTips{};
  void buildDewTips(const MeshBuilder &b, const std::array<MeshSlice, kMeshKindCount> &s) {
    auto pos = [](const Vertex &v) { return foliage_tips::P3{v.pos.x, v.pos.y, v.pos.z}; };
    for (MeshKind k : {MeshKind::MossSporophyteStalks, MeshKind::DewBladeSprout,
                       MeshKind::DryGrassHusk}) {
      const MeshSlice sl = s[size_t(k)];
      std::vector<foliage_tips::P3> beads;
      for (uint32_t i = sl.firstIndex; i < sl.firstIndex + sl.indexCount && i < b.indices.size(); ++i) {
        const Vertex &v = b.verts[b.indices[i]];
        if (int(v.uvMat.z + 0.5f) == 7)
          beads.push_back(pos(v));
      }
      auto tips = foliage_tips::extract(
          b.verts, b.indices, sl.firstIndex, sl.indexCount, pos,
          [](const Vertex &v) { return v.extra.y; },
          [](const Vertex &v) { return int(v.uvMat.z + 0.5f) != 7; });
      auto &out = dewTips[size_t(k)];
      for (const auto &t : tips) {
        bool beaded = false;
        for (const auto &p : beads)
          beaded = beaded || foliage_tips::length(p - t.tip) < 0.006f;
        if (!beaded)
          out.push_back(t);
      }
    }
  }

  // Texture unit for the specimen array; above every unit the planet passes bind.
  static constexpr GLint kSpecimenUnit = 40;

  std::unique_ptr<Program> prog;
  GLuint vao = 0, vbo = 0, ebo = 0, instSsbo = 0;
  GLuint specimenTex = 0;
  uint32_t specimenReady = 0; // bit per SpecimenId whose package loaded
  size_t instCapacity = 0;
  // Draw buckets: procedural kinds first, then specimen LOD0/LOD1 pairs.
  std::array<MeshSlice, kDrawBucketCount> slices{};
  std::array<std::vector<CachedInstance>, kMeshKindCount> byKind{};
  std::vector<GpuInstance> upload{};
  std::array<uint32_t, kDrawBucketCount> gpuOffsets{};
  std::array<uint32_t, kDrawBucketCount> gpuCounts{};
  std::array<std::vector<GpuInstance>, kDrawBucketCount> bucketScratch{};

  int cachedFace = -1;
  int64_t cachedBucketX = INT64_MIN;
  int64_t cachedBucketZ = INT64_MIN;
  float cachedSnow = -1.f;
  uint64_t cachedMeshStamp = 0;
  // Salt tiles that already carry a plate in this rebuild.
  std::unordered_set<uint64_t> saltTilesTaken;
  // The brine mask is laid out from the shader's 1024 m material origin.
  Axis cachedMaterialOrigin{0., 0., 0.};
  CrustChart crustChart{};
  bool hasCrustChart = false;
  bool active = false;
  bool initialized = false;

  // Appends one cooked package to the shared buffers: vertices fitted to the
  // stamp footprint, tangent in `extra`, tangent sign in the material id.
  void appendSpecimen(MeshBuilder &builder, const pbr_asset::Package &pkg, int s) {
    const float k = specimenFitScale(pkg, s);
    const V3 origin{(pkg.boundsLow.x + pkg.boundsHigh.x) * 0.5f, pkg.boundsLow.y,
                    (pkg.boundsLow.z + pkg.boundsHigh.z) * 0.5f};
    const uint32_t base = uint32_t(builder.verts.size());
    // The instance frame (right, up, forward) is left-handed, so the package's
    // right-handed glTF space is mirrored on local z first. The net transform
    // is then a rotation: winding, gl_FrontFacing and the tangent sign hold.
    for (const auto &v : pkg.vertices) {
      const float mat = float(kSpecimenMaterialBase + 2 * s + (v.tw < 0.f ? 1 : 0));
      builder.verts.push_back({specimenLocal((v.pos - origin) * k), specimenLocal(v.normal),
                               {v.u, v.v, mat}, specimenLocal(V3{v.tx, v.ty, v.tz})});
    }
    for (int lod = 0; lod < kSpecimenLods; ++lod) {
      const uint32_t first = uint32_t(builder.indices.size());
      const auto &range = pkg.lods[size_t(lod)];
      for (uint32_t i = 0; i < range.submeshCount; ++i) {
        const auto &sm = pkg.submeshes[range.firstSubmesh + i];
        for (uint32_t j = 0; j < sm.indexCount; ++j)
          builder.indices.push_back(base + pkg.indices[sm.firstIndex + j]);
      }
      slices[size_t(kMeshKindCount + s * kSpecimenLods + lod)] = {
          first, uint32_t(builder.indices.size()) - first};
    }
  }

  // Loads the cooked specimens. Any failure leaves that specimen's procedural
  // stamp in use; nothing here is fatal.
  void loadSpecimens(MeshBuilder &builder) {
    if (std::getenv("OUTCROP_NO_MICRO_SPECIMENS"))
      return;
    GLint maxUnits = 0;
    glGetIntegerv(GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS, &maxUnits);
    if (maxUnits <= kSpecimenUnit)
      return;
    namespace fs = std::filesystem;
    const fs::path root = fs::path(WORLD_DATA_DIR).parent_path() / "assets/micro-world/cooked";
    uint32_t size = 0;
    std::array<std::array<std::vector<uint8_t>, 3>, kSpecimenCount> maps{};
    for (int s = 0; s < kSpecimenCount; ++s) {
      const fs::path path = specimenPath(root, s);
      if (!fs::exists(path))
        continue;
      try {
        const auto pkg = pbr_asset::Package::load(path);
        if (const std::string why = specimenPackageProblem(pkg, true); !why.empty()) {
          std::fprintf(stderr, "micro specimen %s skipped: %s\n", kSpecimenSpecs[size_t(s)].slug,
                       why.c_str());
          continue;
        }
        const auto &m = pkg.materials[0];
        const int32_t ids[3]{m.albedoTex, m.normalTex, m.ormTex};
        std::array<std::vector<uint8_t>, 3> rgba{};
        bool sized = true;
        for (int i = 0; i < 3; ++i) {
          uint32_t w = 0, h = 0;
          rgba[size_t(i)] = pbr_asset::decodePngRgba(pkg.textures[size_t(ids[i])].pngBytes, w, h);
          if (size == 0)
            size = w;
          sized = sized && w == size && h == size;
        }
        if (!sized) {
          std::fprintf(stderr, "micro specimen %s skipped: map size differs from %u px\n",
                       kSpecimenSpecs[size_t(s)].slug, size);
          continue;
        }
        appendSpecimen(builder, pkg, s);
        maps[size_t(s)] = std::move(rgba);
        specimenReady |= 1u << unsigned(s);
      } catch (const std::exception &e) {
        std::fprintf(stderr, "micro specimen %s skipped: %s\n", kSpecimenSpecs[size_t(s)].slug,
                     e.what());
      }
    }
    std::fprintf(stderr, "micro specimens: %d/%d cooked packages loaded from %s\n",
                 __builtin_popcount(specimenReady), kSpecimenCount, root.string().c_str());
    if (!specimenReady)
      return;
    int levels = 1;
    while ((size >> levels) > 0)
      ++levels;
    glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &specimenTex);
    glTextureStorage3D(specimenTex, levels, GL_RGBA8, GLsizei(size), GLsizei(size),
                       GLsizei(kSpecimenCount * 3));
    for (int s = 0; s < kSpecimenCount; ++s)
      for (int i = 0; i < 3; ++i)
        if (!maps[size_t(s)][size_t(i)].empty())
          glTextureSubImage3D(specimenTex, 0, 0, 0, s * 3 + i, GLsizei(size), GLsizei(size), 1,
                              GL_RGBA, GL_UNSIGNED_BYTE, maps[size_t(s)][size_t(i)].data());
    glGenerateTextureMipmap(specimenTex);
    glTextureParameteri(specimenTex, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTextureParameteri(specimenTex, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTextureParameteri(specimenTex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(specimenTex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTextureParameterf(specimenTex, GL_TEXTURE_MAX_ANISOTROPY_EXT, 8.f);
  }

  void ensureInit() {
    if (initialized)
      return;
    MeshBuilder builder;
    const auto proceduralSlices = builder.buildCatalog();
    std::copy(proceduralSlices.begin(), proceduralSlices.end(), slices.begin());
    buildDewTips(builder, proceduralSlices);
    loadSpecimens(builder);

    glCreateVertexArrays(1, &vao);
    glCreateBuffers(1, &vbo);
    glCreateBuffers(1, &ebo);
    glCreateBuffers(1, &instSsbo);

    glNamedBufferData(vbo, GLsizeiptr(builder.verts.size() * sizeof(Vertex)),
                      builder.verts.data(), GL_STATIC_DRAW);
    glNamedBufferData(ebo, GLsizeiptr(builder.indices.size() * sizeof(uint32_t)),
                      builder.indices.data(), GL_STATIC_DRAW);

    glVertexArrayVertexBuffer(vao, 0, vbo, 0, sizeof(Vertex));
    glVertexArrayElementBuffer(vao, ebo);
    for (GLuint a = 0; a < 4; ++a) {
      glEnableVertexArrayAttrib(vao, a);
      glVertexArrayAttribFormat(vao, a, 3, GL_FLOAT, GL_FALSE,
                                GLuint(a * sizeof(V3)));
      glVertexArrayAttribBinding(vao, a, 0);
    }

    instCapacity = 4096;
    glNamedBufferData(instSsbo, GLsizeiptr(instCapacity * sizeof(GpuInstance)),
                      nullptr, GL_DYNAMIC_DRAW);

    prog = std::make_unique<Program>(microVertexSource.c_str(),
                                     microFragmentSource.c_str());
    initialized = true;
  }

  void populate(const Geography &land,
                const std::function<float(Axis)> &groundFn,
                const DrawnGroundFn &drawnFn,
                const std::function<float(Axis)> &waterFn,
                const CubeCellCoord &eyeCube, float snowpackM,
                V3 sunDir, Axis materialOrigin, float eyeWaterM, uint64_t groundRevision,
                uint64_t meshStamp) {
    for (auto &v : byKind)
      v.clear();
    saltTilesTaken.clear();
    const V3 materialOriginF = materialOrigin.render();
    // OUTCROP_MICRO_SEAT_STATS logs, for each rebuild, how many candidates
    // stood on the drawn mesh and how far the field stands from it. It surveys
    // every cell again at each rebuild, so the counts cover the whole bubble.
    static const bool seatStats = std::getenv("OUTCROP_MICRO_SEAT_STATS") != nullptr;
    int seatedOnMesh = 0, seatedOnField = 0;
    SaltSeatCounts pan;
    double gapSum = 0., gapMax = 0.;
    const auto seatStart = std::chrono::steady_clock::now();

    const int64_t cx0 = int64_t(std::floor(eyeCube.uM / kCellSizeM));
    const int64_t cz0 = int64_t(std::floor(eyeCube.vM / kCellSizeM));
    // Cover bubble radius + bucket shift margin (4.2 + 0.55 = 4.75 m)
    constexpr double reachM = 4.75;
    const int halfCells = int(std::ceil(reachM / kCellSizeM));
    const double maxR2 = reachM * reachM;

    // The salt seats kept with the slots are laid out from the material
    // origin in the crust chart.
    uint64_t chartStamp = (hasCrustChart ? 1u : 0u) | (drawnFn ? 2u : 0u);
    auto stampBytes = [&chartStamp](const void *data, size_t size) {
      const auto *bytes = static_cast<const unsigned char *>(data);
      for (size_t i = 0; i < size; ++i)
        chartStamp = (chartStamp ^ bytes[i]) * 0x100000001b3ull;
    };
    stampBytes(&materialOrigin, sizeof(materialOrigin));
    if (hasCrustChart) {
      stampBytes(&crustChart.divide, sizeof(V3));
      stampBytes(crustChart.along, sizeof(crustChart.along));
      stampBytes(crustChart.across, sizeof(crustChart.across));
    }
    decltype(window)::Conditions now{groundRevision, {eyeWaterM}, 0, chartStamp};
    for (int corner = 0; corner < 4; ++corner) {
      double x, y, z;
      unprojectFromCubeMetres(eyeCube.face, eyeCube.uM + (corner & 1 ? reachM : -reachM),
                              eyeCube.vM + (corner & 2 ? reachM : -reachM), double(radius),
                              x, y, z);
      now.water[size_t(corner) + 1] = waterFn(Axis{x, y, z});
    }
    window.keep(now);
    if (seatStats)
      window.clear();
    // Another mesh is drawn somewhere under the bubble. Each kept cell is
    // checked against its own ground before it is used again.
    if (meshStamp != windowMeshStamp) {
      windowMeshStamp = meshStamp;
      ++meshEpoch;
    }
    using Cell = decltype(window)::Cell;
    // drawnFn, with the answer noted against the cell that asked.
    auto drawnAt = [&](const Cell &cell, Axis dir, DrawnGround &g) {
      const bool drawn = drawnFn(dir, g);
      const CubeCellCoord at = projectToCubeMetres(dir.x, dir.y, dir.z, double(radius));
      cellGround[window.indexOf(cell)].note(drawn, g.mesh, at.face, at.uM, at.vM);
      return drawn;
    };
    auto standsAsSurveyed = [&](const Cell &cell) {
      CellGround &under = cellGround[window.indexOf(cell)];
      if (under.checked == meshEpoch)
        return true;
      if (!under.stands([&](int face, double uM, double vM, uint64_t &mesh) {
            double x, y, z;
            unprojectFromCubeMetres(face, uM, vM, double(radius), x, y, z);
            DrawnGround g;
            const bool drawn = drawnFn(Axis{x, y, z}, g);
            mesh = g.mesh;
            return drawn;
          }))
        return false;
      under.checked = meshEpoch;
      return true;
    };

    // Reads the ground and the water under a cell's slots. A slot that is
    // under water or too steep holds no prop and is left out.
    auto survey = [&](Cell &cell) {
      // Up to 2 deterministic jittered micro-prop slots per 26 cm cell.
      for (uint32_t slot = 0; slot < 2u; ++slot) {
        const uint32_t h = hashWorldCell(cell.face, cell.cx, cell.cz, slot);
        double jx, jz;
        scatterSlotSpot(h, 0, jx, jz);
        const double uM = (double(cell.cx) + jx) * kCellSizeM;
        const double vM = (double(cell.cz) + jz) * kCellSizeM;

        double ux, uy, uz;
        unprojectFromCubeMetres(cell.face, uM, vM, double(radius), ux, uy, uz);
        const Axis pDir{ux, uy, uz};
        const V3 pDirF = pDir.render();

        // Stand the prop on the triangle the terrain pass draws. The field
        // answers with relief finer than the mesh carries, and anything a
        // few centimetres tall sinks or floats on that difference.
        DrawnGround drawn;
        const bool onMesh = drawnFn && drawnAt(cell, pDir, drawn);
        const float hC = onMesh ? drawn.height : groundFn(pDir);
        if (seatStats) {
          ++(onMesh ? seatedOnMesh : seatedOnField);
          if (onMesh) {
            const double gap = std::abs(double(groundFn(pDir)) - double(hC));
            gapSum += gap;
            gapMax = std::max(gapMax, gap);
          }
        }
        const float wH = waterFn(pDir);
        const float waterClear = hC - wH;
        if (waterClear < -0.07f)
          continue;

        V3 surfN = drawn.normal;
        if (!onMesh) {
          // No globe mesh here (survey, dug ground): the field is what is
          // drawn, so take its slope over a hand's width.
          constexpr double epsM = 0.09;
          double ux2, uy2, uz2, vx2, vy2, vz2;
          unprojectFromCubeMetres(cell.face, uM + epsM, vM, double(radius), ux2, uy2, uz2);
          unprojectFromCubeMetres(cell.face, uM, vM + epsM, double(radius), vx2, vy2, vz2);
          const Axis dU{ux2, uy2, uz2}, dV{vx2, vy2, vz2};
          const float hU = groundFn(dU);
          const float hV = groundFn(dV);

          const Axis pC = pDir * (double(radius) + double(hC));
          const Axis pU = dU * (double(radius) + double(hU));
          const Axis pV = dV * (double(radius) + double(hV));
          const V3 tU = (pU - pC).render();
          const V3 tV = (pV - pC).render();
          surfN = cross(tU, tV);
          float nLen2 = dot(surfN, surfN);
          surfN = nLen2 > 1e-12f ? surfN * (1.f / std::sqrt(nLen2)) : pDirF;
          if (dot(surfN, pDirF) < 0.f)
            surfN = surfN * -1.f;
        }

        const float slope = std::clamp(1.f - dot(surfN, pDirF), 0.f, 1.f);
        if (slope > 0.78f)
          continue;

        cell.items[size_t(cell.count++)] = {h, pDir, hC, wH, slope, surfN,
                                            land.groundSample(pDir, 0.25f), onMesh};
      }
    };
    // Chooses the prop a surveyed slot holds under this sun and snow, and on a
    // salt pan the dry tile it stands on. The brine mask is laid out from the
    // material origin and a tile carries one plate per rebuild, so the seat is
    // found again at every populate.
    auto place = [&](const Cell &cell, SurveyedSlot &at) {
      const V3 pDirF = at.dir.render();
      const float waterClear = at.height - at.water;
      const auto &gs = at.ground;
      const float sunExp = std::clamp(dot(at.normal, sunDir), 0.f, 1.f);
      const float localMoisture = std::clamp(
          std::max(gs.trait.z, gs.zone.x * 0.72f), 0.f, 1.f);

      const BiomeFactors bf = classifyBiome(
          std::abs(pDirF.z), dot(pDirF, jungleRegion()),
          dot(pDirF, mountainRegion()), at.height, waterClear,
          gs.zone.x, gs.zone.y, gs.zone.z, gs.cover.z, gs.cover.x,
          at.slope, snowpackM);

      const MicroPropSelection sel = selectMicroProp(
          at.hash, bf, at.slope, localMoisture, sunExp, waterClear);
      if (!sel.valid)
        return;

      // Painted brine is pigment, not water: keep props on dry crust, and
      // a salt plate on the middle of one crust tile.
      Axis seatDir = at.dir;
      float hC = at.height;
      V3 surfN = at.normal;
      float seatScale = sel.scale, seatSinkM = sel.sinkM;
      const float hVariant = hashFloat01(at.hash, 12u);
      if (hasCrustChart && bf.saltPan > kBrineGateSaltPan) {
        const int erg = dot(pDirF, crustChart.divide) < 0.f ? 1 : 0;
        const V3 ergU = crustChart.along[erg], ergV = crustChart.across[erg];
        const float originU = dot(materialOriginF, ergU), originV = dot(materialOriginF, ergV);
        constexpr int plateSpecimen = int(SpecimenId::CrackedSaltPlate);
        const bool plate =
            at.onMesh && specimenFor(sel.kind, sel.saltMode, hVariant) == plateSpecimen;

        // One spot of ground in the dune-wind chart, with the chart images
        // of two perpendicular directions along the ground.
        struct Charted {
          V3 alongA, alongB;
          CrustGroundAxes axes;
          float u, v;
        };
        auto chartOf = [&](Axis dir, float height, V3 normal) {
          const V3 local = (dir * (double(radius) + double(height)) - materialOrigin).render();
          const V3 refAxis =
              std::abs(normal.z) < 0.92f ? V3{0.f, 0.f, 1.f} : V3{1.f, 0.f, 0.f};
          const V3 a = unit(cross(refAxis, normal)), b = cross(normal, a);
          return Charted{a, b, {dot(a, ergU), dot(a, ergV), dot(b, ergU), dot(b, ergV)},
                         dot(local, ergU), dot(local, ergV)};
        };
        // Where attempt `attempt` proposes the prop, and for a plate the tile
        // under that spot.
        auto propose = [&](SaltSeatTry &t, int attempt) {
          t.dir = at.dir;
          t.height = at.height;
          t.normal = at.normal;
          if (attempt > 0) {
            // That spot was wet or its tile taken: try another in the cell.
            if (!at.onMesh) {
              t.before = SaltSeatTry::NoMoreSpots;
              return;
            }
            double fx, fz, sx, sy, sz;
            scatterSlotSpot(at.hash, attempt, fx, fz);
            unprojectFromCubeMetres(cell.face, (double(cell.cx) + fx) * kCellSizeM,
                                    (double(cell.cz) + fz) * kCellSizeM, double(radius), sx, sy,
                                    sz);
            DrawnGround other;
            if (!drawnAt(cell, Axis{sx, sy, sz}, other)) {
              t.before = SaltSeatTry::NoGround;
              return;
            }
            t.dir = Axis{sx, sy, sz};
            t.height = other.height;
            t.normal = other.normal;
          }
          t.scale = sel.scale;
          if (plate) {
            const Charted chart = chartOf(t.dir, t.height, t.normal);
            t.chartU = double(originU) + double(chart.u);
            t.chartV = double(originV) + double(chart.v);
            SaltPlateSeat seat;
            if (!seatSaltPlate(t.chartU, t.chartV, kSpecimenSpecs[size_t(plateSpecimen)].footprintM,
                               sel.scale, seat)) {
              t.before = SaltSeatTry::NoTile;
              return;
            }
            t.tile = seat.tile;
            t.centreU = seat.chartU;
            t.centreV = seat.chartV;
            t.plateScale = seat.scale;
          }
          t.before = SaltSeatTry::Candidate;
        };
        // Stands the prop on its spot, a plate on the middle of its tile, and
        // tests the crust under it.
        auto settle = [&](SaltSeatTry &t) {
          Charted chart = chartOf(t.dir, t.height, t.normal);
          t.after = SaltSeatTry::NoCentre;
          if (plate) {
            // Walk along the ground to the middle of the tile and stand there.
            const float du = float(t.centreU - t.chartU), dv = float(t.centreV - t.chartV);
            const CrustGroundAxes &g = chart.axes;
            const float det = g.aU * g.bV - g.aV * g.bU;
            if (std::abs(det) < .05f)
              return;
            const V3 step = chart.alongA * ((du * g.bV - dv * g.bU) / det) +
                            chart.alongB * ((g.aU * dv - g.aV * du) / det);
            const Axis dir =
                normalized(t.dir * (double(radius) + double(t.height)) + axis(step));
            DrawnGround centre;
            if (!drawnAt(cell, dir, centre))
              return;
            t.dir = dir;
            t.height = centre.height;
            t.normal = centre.normal;
            chart = chartOf(t.dir, t.height, t.normal);
            t.scale = t.plateScale;
          }
          t.after = evaporiteCrustIsDry(
                        originU, originV, chart.u, chart.v,
                        propFootprintRadiusM(sel.kind, sel.saltMode, t.scale, hVariant),
                        chart.axes)
                        ? SaltSeatTry::Seated
                        : SaltSeatTry::Wet;
        };

        const SaltSeatKey seatFor{int(sel.kind), sel.saltMode, sel.scale};
        if (!(at.seatFor == seatFor)) {
          at.seatFor = seatFor;
          at.seatTries = {};
        }
        const SaltSeatTry *seat = firstSaltSeat(at.seatTries, plate, saltTilesTaken, pan,
                                                propose, settle);
        if (!seat)
          return;
        seatDir = seat->dir;
        hC = seat->height;
        surfN = seat->normal;
        seatScale = seat->scale;
      }

      // Blend surface normal with radial up according to ecological alignment.
      const V3 seatDirF = seatDir.render();
      V3 upAxis = unit(seatDirF * (1.f - sel.alignToNormal) + surfN * sel.alignToNormal);
      V3 refAxis = std::abs(upAxis.z) < 0.92f ? V3{0.f, 0.f, 1.f} : V3{1.f, 0.f, 0.f};
      V3 e0 = unit(cross(refAxis, upAxis));
      V3 n0 = cross(upAxis, e0);
      const float cy = std::cos(sel.yawRad), sy = std::sin(sel.yawRad);
      const V3 rightAxis = e0 * cy + n0 * sy;
      const V3 fwdAxis = n0 * cy - e0 * sy;

      const Axis anchor = seatDir * (double(radius) + double(hC) - double(seatSinkM));
      byKind[size_t(sel.kind)].push_back(
          {anchor, rightAxis, upAxis, fwdAxis, seatScale, sel.wetness,
           sel.dewStrength, sel.tintSeed, sel.saltMode, hVariant});
    };

    for (int dz = -halfCells; dz <= halfCells; ++dz) {
      for (int dx = -halfCells; dx <= halfCells; ++dx) {
        const int64_t cx = cx0 + dx;
        const int64_t cz = cz0 + dz;
        const double cellCenterU = (double(cx) + 0.5) * kCellSizeM;
        const double cellCenterV = (double(cz) + 0.5) * kCellSizeM;
        const double du = cellCenterU - eyeCube.uM;
        const double dv = cellCenterV - eyeCube.vM;
        if (du * du + dv * dv > maxR2)
          continue;

        auto *cell = window.find(eyeCube.face, cx, cz);
        if (cell && !standsAsSurveyed(*cell))
          cell = nullptr;
        if (!cell) {
          auto &fresh = window.claim(eyeCube.face, cx, cz);
          cellGround[window.indexOf(fresh)] = {};
          cellGround[window.indexOf(fresh)].checked = meshEpoch;
          survey(fresh);
          ++cellsScattered;
          cell = &fresh;
        }
        for (int i = 0; i < cell->count; ++i)
          place(*cell, cell->items[size_t(i)]);
      }
    }
    if (seatStats) {
      size_t placed = 0;
      for (const auto &v : byKind)
        placed += v.size();
      std::fprintf(stderr,
                   "micro seat: %zu props, %d candidates on the drawn mesh, %d on the field, "
                   "field off the mesh by %.1f mm mean and %.1f mm at most, %.2f ms\n",
                   placed, seatedOnMesh, seatedOnField,
                   seatedOnMesh ? 1e3 * gapSum / seatedOnMesh : 0., 1e3 * gapMax,
                   std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                             seatStart).count());
      if (pan.slots)
        std::fprintf(stderr,
                     "micro seat: salt pan seated %d of %d props; spots turned down: %d over "
                     "brine, %d on a tile already taken, %d on a tile too small\n",
                     pan.seated, pan.slots, pan.wet, pan.taken, pan.noTile);
    }
  }

public:
  bool enabled = std::getenv("OUTCROP_NO_MICRO_DETAIL") == nullptr;
  float reachScale = 1.f;

  MicroDetailRenderer() = default;
  MicroDetailRenderer(const MicroDetailRenderer &) = delete;
  ~MicroDetailRenderer() {
    if (initialized) {
      GLuint bufs[]{vbo, ebo, instSsbo};
      glDeleteBuffers(3, bufs);
      glDeleteVertexArrays(1, &vao);
      if (specimenTex)
        glDeleteTextures(1, &specimenTex);
    }
  }

  bool drawing() const { return active && !upload.empty(); }
  uint32_t specimensLoaded() const { return specimenReady; }
  // Every prop in the bubble that has free stalk or blade ends, with those
  // ends in mesh space: f(kind, worldPos, right, up, forward, scale, phase,
  // tips). The shader shrinks a prop with distance; see foliage_tips::bend.
  template <class F> void forEachDewAnchor(F &&f) const {
    if (!active)
      return;
    for (int k = 0; k < kMeshKindCount; ++k) {
      if (dewTips[size_t(k)].empty())
        continue;
      for (const auto &ci : byKind[size_t(k)])
        f(k, ci.worldPos, ci.right, ci.up, ci.forward, ci.scale, ci.phase, dewTips[size_t(k)]);
    }
  }
  void setCrustChart(const CrustChart &chart) {
    crustChart = chart;
    hasCrustChart = true;
  }
  // Cells scattered from the terrain so far (tests and profiling).
  uint64_t scatteredCellCount() const { return cellsScattered; }

  // `drawnFn` may be empty; props then stand on `groundFn` everywhere.
  void prepare(const RenderFrame &frame, double eyeClearanceM,
               const Geography &land,
               const std::function<float(Axis)> &groundFn,
               const DrawnGroundFn &drawnFn,
               const std::function<float(Axis)> &waterFn,
               const SeasonState &season, uint64_t groundRevision) {
    active = false;
    if (!enabled || eyeClearanceM > kMaxEyeClearanceM || eyeClearanceM < -0.5)
      return;

    const Axis eyeDir = normalized(frame.eyeD);
    const float groundH = groundFn(eyeDir);
    const float waterH = waterFn(eyeDir);
    if (groundH - waterH < -0.6f)
      return;

    ensureInit();
    const CubeCellCoord eyeCube = projectToCubeMetres(
        eyeDir.x, eyeDir.y, eyeDir.z, double(radius));
    // Re-populate only when camera steps into a new 0.48 m bucket or snow changes.
    constexpr double kBucketM = 0.48;
    const int64_t bx = int64_t(std::floor(eyeCube.uM / kBucketM));
    const int64_t bz = int64_t(std::floor(eyeCube.vM / kBucketM));
    const float snow = season.climate.snowpackM;
    // Same origin the surface shader receives as materialOrigin.
    const Axis materialOrigin{std::floor(frame.eyeD.x / 1024.) * 1024.,
                              std::floor(frame.eyeD.y / 1024.) * 1024.,
                              std::floor(frame.eyeD.z / 1024.) * 1024.};
    const bool originMoved = materialOrigin.x != cachedMaterialOrigin.x ||
                             materialOrigin.y != cachedMaterialOrigin.y ||
                             materialOrigin.z != cachedMaterialOrigin.z;

    // The mesh under the bubble changes without the eye moving when a tile
    // that borrowed its parent's heights gets its own bake. Nine probes across
    // the bubble see every leaf it can touch.
    uint64_t meshStamp = 0;
    if (drawnFn)
      for (int pz = -1; pz <= 1; ++pz)
        for (int px = -1; px <= 1; ++px) {
          double sx, sy, sz;
          unprojectFromCubeMetres(eyeCube.face, eyeCube.uM + 4.75 * px, eyeCube.vM + 4.75 * pz,
                                  double(radius), sx, sy, sz);
          DrawnGround probe;
          const uint64_t mesh = drawnFn(Axis{sx, sy, sz}, probe) ? probe.mesh : 0ull;
          meshStamp = (meshStamp ^ mesh) * 0x100000001b3ull + 0x9e3779b97f4a7c15ull;
        }

    if (eyeCube.face != cachedFace || bx != cachedBucketX || bz != cachedBucketZ ||
        std::abs(snow - cachedSnow) > 0.02f || originMoved || meshStamp != cachedMeshStamp) {
      cachedFace = eyeCube.face;
      cachedBucketX = bx;
      cachedBucketZ = bz;
      cachedSnow = snow;
      cachedMaterialOrigin = materialOrigin;
      cachedMeshStamp = meshStamp;
      populate(land, groundFn, drawnFn, waterFn, eyeCube, snow, frame.sun, materialOrigin, waterH,
               groundRevision, meshStamp);
    }

    upload.clear();
    for (auto &b : bucketScratch)
      b.clear();
    const float fadeEnd = kFadeEndM * std::clamp(reachScale, 0.25f, 1.f);
    const float maxDist2 = (fadeEnd + 0.05f) * (fadeEnd + 0.05f);
    const bool sparse = reachScale < 0.95f;
    for (int k = 0; k < kMeshKindCount; ++k) {
      size_t idx = 0;
      for (const auto &ci : byKind[k]) {
        if (sparse && ((idx++ & 1u) != 0u))
          continue;
        const V3 rel = (ci.worldPos - frame.eyeD).render();
        const float d2 = dot(rel, rel);
        if (d2 > maxDist2 || d2 < 0.0012f)
          continue;
        // Cheap behind-camera rejection (allow 0.35 m margin behind eye for wide FOV/edges).
        if (dot(rel, frame.forward) < -0.35f)
          continue;
        const int bucket = drawBucket(MeshKind(k), ci.saltMode, std::sqrt(d2), specimenReady,
                                      ci.phase);
        bucketScratch[size_t(bucket)].push_back({rel, ci.scale, ci.right, ci.wetness, ci.up,
                                                 ci.dewStrength, ci.forward, ci.tintSeed,
                                                 ci.saltMode, ci.phase, 0.f, 0.f});
      }
    }
    for (int b = 0; b < kDrawBucketCount; ++b) {
      gpuOffsets[size_t(b)] = uint32_t(upload.size());
      gpuCounts[size_t(b)] = uint32_t(bucketScratch[size_t(b)].size());
      upload.insert(upload.end(), bucketScratch[size_t(b)].begin(),
                    bucketScratch[size_t(b)].end());
    }

    if (upload.empty())
      return;

    if (upload.size() > instCapacity) {
      instCapacity = std::max<size_t>(upload.size() + 256, instCapacity * 2);
      glNamedBufferData(instSsbo, GLsizeiptr(instCapacity * sizeof(GpuInstance)),
                        nullptr, GL_DYNAMIC_DRAW);
    }
    glNamedBufferSubData(instSsbo, 0, GLsizeiptr(upload.size() * sizeof(GpuInstance)),
                         upload.data());
    active = true;
  }

  void drawOpaque(const RenderFrame &frame, const SurfaceLighting &light,
                  float windStrength) const {
    if (!active || upload.empty())
      return;
    const Matrix proj = sceneProjection(frame);
    gbuffer::drawTargets(true);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(sceneDepthFunc(frame));
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);

    prog->use();
    light.apply(*prog, 0);
    prog->set("projection", proj);
    prog->set("forwardDir", frame.forward);
    prog->set("rightDir", frame.right);
    prog->set("upDir", frame.up);
    prog->set("windTime", float(std::fmod(frame.time, 1000.0)));
    prog->set("windStrength", windStrength);
    const float rScale = std::clamp(reachScale, 0.25f, 1.f);
    prog->set("fadeRange", kFadeStartM * rScale, kFadeEndM * rScale);
    prog->set("rainWetness", light.sky.wetness);
    // The array sampler always points at its own unit so it never shares a
    // unit with a 2D sampler, even when no specimen loaded.
    glUniform1i(prog->loc("specimenMaps"), kSpecimenUnit);
    if (specimenTex)
      glBindTextureUnit(GLuint(kSpecimenUnit), specimenTex);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, instSsbo);
    glBindVertexArray(vao);
    for (int k = 0; k < kDrawBucketCount; ++k) {
      if (gpuCounts[size_t(k)] == 0 || slices[size_t(k)].indexCount == 0)
        continue;
      prog->set("baseInstanceOffset", int(gpuOffsets[size_t(k)]));
      glDrawElementsInstanced(
          GL_TRIANGLES, GLsizei(slices[size_t(k)].indexCount), GL_UNSIGNED_INT,
          reinterpret_cast<void *>(size_t(slices[size_t(k)].firstIndex) * sizeof(uint32_t)),
          GLsizei(gpuCounts[size_t(k)]));
    }
    glBindVertexArray(0);
    if (specimenTex)
      glBindTextureUnit(GLuint(kSpecimenUnit), 0);
    gbuffer::drawTargets(false);
  }
};

#endif // PLANET_MICRO_DETAIL_CPU_ONLY
} // namespace planet::micro_detail
