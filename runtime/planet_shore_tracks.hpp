#pragma once
#include "common.hpp"
#include "planet_frame.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace planet::shore_tracks {

inline constexpr GLuint kTrackSsboBinding = 20;
inline constexpr size_t kMaxTracks = 256;

enum class TrackKind : uint8_t {
  HumanBoot = 0,
  CliffRunnerPaw = 1,
  SurveyBikeTire = 2,
  WaderBirdPrint = 3,
  OtterWebbedPaw = 4,
  CrabScuttleMark = 5,
  DesertOryxHoof = 6,
  DuneFoxPaw = 7,
  CanyonLizardTailDrag = 8,
};

struct TrackRecord {
  Axis worldPos{};
  V3 forward{0, 0, -1};
  float lengthM = 0.28f;
  float widthM = 0.12f;
  float strength = 1.f;
  float depth = 1.f;
  float groundAlt = 0.f;
  float seed = 0.f;
  float ageSec = 0.f;
  float washAccumulator = 0.f;
  float windErosionAccumulator = 0.f;
  // Extra decay while the sea covers the track, from its latest reading of
  // the water level, and the simulation time of that reading.
  float washBoost = 0.f;
  double washSampledAt = 0.;
  bool washSampled = false;
  bool drySand = false;
  TrackKind kind = TrackKind::HumanBoot;
};

struct GpuTrackStamp {
  std::array<float, 4> posRad{};   // xyz: eye-relative metres, w: half-length (m)
  std::array<float, 4> dirWidth{}; // xyz: unit forward dir, w: half-width (m)
  std::array<float, 4> params{};   // x: strength, y: kind, z: depth, w: seed
};
static_assert(sizeof(GpuTrackStamp) == 48, "GpuTrackStamp must be 48 bytes");

// Zero-sampler, zero-tiling GLSL shader block shared by BOTH Watershed
// (runtime/world_shaders.hpp) and Globe (runtime/planet_surface_shaders.hpp).
inline const std::string shoreTracksGLSL = R"GLSL(
#define SHORE_TRACKS_ENABLED
struct ShoreTrackStamp {
  vec4 posRad;
  vec4 dirWidth;
  vec4 params;
};
layout(std430, binding = 20) readonly buffer ShoreTracksBuffer {
  ShoreTrackStamp shoreTracks[];
};
uniform int shoreTrackCount;

float trackHash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float trackNoise2(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = trackHash21(i);
  float b = trackHash21(i + vec2(1.0, 0.0));
  float c = trackHash21(i + vec2(0.0, 1.0));
  float d = trackHash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float trackSdSegment(vec2 p, vec2 a, vec2 b) {
  vec2 pa = p - a, ba = b - a;
  float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
  return length(pa - ba * h);
}

// Evaluate normalized track imprint height profile for one stamp in local
// coordinates u = (across / halfWidth, along / halfLength).
// Returns vec2(depression [0..1], rimHeight [0..1]).
vec2 evalTrackShape(vec2 u, float kind, float seed) {
  // Subtle organic mud-squelch warp unique per stamp (zero tiling).
  vec2 w = vec2(trackNoise2(u * 2.7 + seed * 17.3) - 0.5,
                trackNoise2(u * 2.7 + seed * 31.7 + 9.1) - 0.5) * 0.09;
  vec2 q = u + w;

  if (kind < 0.5) {
    // 0: Human boot print (forefoot + heel + arch waist + tread lug bars)
    float sole = length(vec2(q.x * 1.10, (q.y - 0.34) * 1.15)) - 0.56;
    float heel = length(vec2(q.x * 1.24, (q.y + 0.50) * 1.38)) - 0.45;
    float arch = length(vec2((q.x + 0.14 * sign(seed - 0.5)) * 1.48, q.y * 1.15)) - 0.48;
    float d = min(min(sole, heel), arch);
    float dep = 1.0 - smoothstep(-0.16, 0.08, d);
    float lug = 0.80 + 0.20 * smoothstep(-0.3, 0.3, sin(q.y * 22.0 + seed * 3.1));
    dep *= lug;
    float rim = smoothstep(-0.04, 0.14, d) * (1.0 - smoothstep(0.14, 0.44, d));
    return vec2(dep, rim);
  }
  if (kind < 1.5) {
    // 1: Cliff Runner clawed paw print (metacarpal pad + 3 splayed toes)
    float pad = length(vec2(q.x * 1.18, (q.y + 0.28) * 1.30)) - 0.42;
    float t0 = trackSdSegment(q, vec2(0.0, 0.06), vec2(0.0, 0.72)) - 0.17;
    float t1 = trackSdSegment(q, vec2(-0.22, -0.02), vec2(-0.56, 0.52)) - 0.15;
    float t2 = trackSdSegment(q, vec2(0.22, -0.02), vec2(0.56, 0.52)) - 0.15;
    float d = min(min(pad, t0), min(t1, t2));
    float dep = 1.0 - smoothstep(-0.12, 0.08, d);
    float rim = smoothstep(-0.02, 0.14, d) * (1.0 - smoothstep(0.14, 0.42, d));
    return vec2(dep, rim);
  }
  if (kind < 2.5) {
    // 2: Survey Bike tire groove (recessed U-channel + knobby V-chevron tread + twin berms)
    float alongEnv = 1.0 - smoothstep(0.74, 1.08, abs(q.y));
    float ax = abs(q.x);
    float groove = (1.0 - smoothstep(0.54, 0.96, ax)) * alongEnv;
    // Diagonal V-chevron tread blocks along the tire contact patch
    float chev = 0.68 + 0.32 * smoothstep(-0.25, 0.45,
                                          sin((q.y * 13.5 - ax * 5.2) + seed * 6.2831));
    float dep = groove * chev;
    float rim = smoothstep(0.76, 1.08, ax) * (1.0 - smoothstep(1.08, 1.62, ax)) * alongEnv;
    return vec2(dep, rim);
  }
  if (kind < 3.5) {
    // 3: Estuarine Wader Bird 3-toe tridactyl fan + subtle rear hallux
    float tMid = trackSdSegment(q, vec2(0.0, -0.18), vec2(0.0, 0.85)) - 0.10;
    float tL   = trackSdSegment(q, vec2(-0.04, -0.14), vec2(-0.66, 0.56)) - 0.095;
    float tR   = trackSdSegment(q, vec2(0.04, -0.14), vec2(0.66, 0.56)) - 0.095;
    float tBack= trackSdSegment(q, vec2(0.0, -0.18), vec2(0.0, -0.58)) - 0.085;
    float d = min(min(tMid, tBack), min(tL, tR));
    float dep = 1.0 - smoothstep(-0.06, 0.075, d);
    float rim = smoothstep(0.0, 0.11, d) * (1.0 - smoothstep(0.11, 0.32, d)) * 0.72;
    return vec2(dep, rim);
  }
  if (kind < 4.5) {
    // 4: Amphibious Creek Otter webbed paw print (5-toe webbed fan + broad heel pad)
    float web = length(vec2(q.x * 1.02, (q.y - 0.06) * 1.08)) - 0.68;
    float pad = length(vec2(q.x * 1.15, (q.y + 0.25) * 1.35)) - 0.42;
    float toes = 1e3;
    for (int i = -2; i <= 2; ++i) {
      float fi = float(i);
      vec2 tip = vec2(fi * 0.24, 0.58 - abs(fi) * 0.10);
      toes = min(toes, length(q - tip) - 0.13);
    }
    float d = min(min(pad, toes), max(web, -0.05));
    float dep = 1.0 - smoothstep(-0.14, 0.09, d);
    float rim = smoothstep(-0.02, 0.14, d) * (1.0 - smoothstep(0.14, 0.44, d));
    return vec2(dep, rim);
  }
  if (kind < 5.5) {
    // 5: Armored Mud-Skitterer Crab dual-row scuttle puncture stipples
    float d = 1e3;
    for (int i = -1; i <= 1; ++i) {
      float fi = float(i);
      vec2 a = vec2(-0.52 + 0.12 * sin(fi * 2.1 + seed * 6.0), fi * 0.48 - 0.14);
      vec2 b = vec2(-0.26, fi * 0.48 + 0.10);
      vec2 c = vec2(0.52 - 0.12 * cos(fi * 1.9 + seed * 5.0), fi * 0.48 + 0.08);
      vec2 e = vec2(0.26, fi * 0.48 - 0.12);
      d = min(d, min(trackSdSegment(q, a, b), trackSdSegment(q, c, e)) - 0.095);
    }
    float dep = 1.0 - smoothstep(-0.05, 0.08, d);
    float rim = smoothstep(0.0, 0.10, d) * (1.0 - smoothstep(0.10, 0.28, d)) * 0.65;
    return vec2(dep, rim);
  }
  if (kind < 6.5) {
    // 6: Erg Sand-Strider (DesertOryx) cloven twin-crescent antelope hoof print
    vec2 qa = vec2(abs(q.x), q.y);
    float outer = length(vec2((qa.x - 0.17) * 1.42, (qa.y + 0.04) * 1.05)) - 0.48;
    float tipTaper = length(vec2((qa.x - 0.13) * 1.90, (qa.y - 0.44) * 1.45)) - 0.30;
    float cleat = min(outer, tipTaper);
    float cleft = 0.085 + 0.045 * smoothstep(-0.35, 0.60, qa.y) - qa.x;
    float d = max(cleat, cleft);
    float dep = 1.0 - smoothstep(-0.22, 0.14, d);
    float rim = smoothstep(0.02, 0.22, d) * (1.0 - smoothstep(0.22, 0.56, d)) * 0.78;
    return vec2(dep, rim);
  }
  if (kind < 7.5) {
    // 7: Dune Kit-Fox (DuneFox) nimble 4-toe oval canid paw print
    float heelPad = length(vec2(q.x * 1.28, (q.y + 0.28) * 1.42)) - 0.31;
    float t1 = length(vec2((q.x + 0.36) * 1.72, (q.y - 0.12) * 1.40)) - 0.18;
    float t2 = length(vec2((q.x + 0.12) * 1.75, (q.y - 0.40) * 1.35)) - 0.19;
    float t3 = length(vec2((q.x - 0.12) * 1.75, (q.y - 0.40) * 1.35)) - 0.19;
    float t4 = length(vec2((q.x - 0.36) * 1.72, (q.y - 0.12) * 1.40)) - 0.18;
    float d = min(heelPad, min(min(t1, t2), min(t3, t4)));
    float dep = 1.0 - smoothstep(-0.18, 0.12, d);
    float rim = smoothstep(0.02, 0.20, d) * (1.0 - smoothstep(0.20, 0.52, d)) * 0.72;
    return vec2(dep, rim);
  }
  // 8: Canyon Frilled Monitor (CanyonLizard) sinuous central tail-drag furrow
  // flanked by alternating splayed clawed reptile foot impressions.
  float alongEnv = 1.0 - smoothstep(0.72, 1.05, abs(q.y));
  float tailX = 0.14 * sin(q.y * 4.0 + seed * 6.2831);
  float grooveD = abs(q.x - tailX) - 0.13;
  float grooveDep = (1.0 - smoothstep(-0.14, 0.16, grooveD)) * alongEnv * 0.78;
  float grooveRim = smoothstep(0.08, 0.26, grooveD) * (1.0 - smoothstep(0.26, 0.50, grooveD)) * alongEnv * 0.62;
  float pawD = 1e3;
  vec2 pL = q - vec2(-0.62, 0.26);
  vec2 pR = q - vec2(0.62, -0.26);
  pawD = min(pawD, trackSdSegment(pL, vec2(0.08, -0.08), vec2(-0.16, 0.20)) - 0.065);
  pawD = min(pawD, trackSdSegment(pL, vec2(0.08, -0.04), vec2(-0.22, 0.02)) - 0.060);
  pawD = min(pawD, trackSdSegment(pL, vec2(0.08, 0.00), vec2(-0.06, 0.24)) - 0.060);
  pawD = min(pawD, trackSdSegment(pR, vec2(-0.08, -0.08), vec2(0.16, 0.20)) - 0.065);
  pawD = min(pawD, trackSdSegment(pR, vec2(-0.08, -0.04), vec2(0.22, 0.02)) - 0.060);
  pawD = min(pawD, trackSdSegment(pR, vec2(-0.08, 0.00), vec2(0.06, 0.24)) - 0.060);
  float pawDep = (1.0 - smoothstep(-0.10, 0.12, pawD)) * alongEnv * 0.80;
  float pawRim = smoothstep(0.02, 0.18, pawD) * (1.0 - smoothstep(0.18, 0.40, pawD)) * alongEnv * 0.55;
  return vec2(max(grooveDep, pawDep), max(grooveRim, pawRim));
}

void applyShoreTracks(vec3 rel, vec3 up, float aboveWater, float footprint,
                      float substrateMask, inout vec3 albedo, inout vec3 normal,
                      inout float roughness, inout float cavity) {
  if (shoreTrackCount <= 0 || footprint > 0.55 || substrateMask < 0.01)
    return;
  float distFade = (1.0 - smoothstep(0.14, 0.55, footprint)) * substrateMask;
  if (distFade < 0.005)
    return;

  float totalDep = 0.0;
  float totalRim = 0.0;
  float desertKindWeight = 0.0;
  vec3 gradAccum = vec3(0.0);

  int count = min(shoreTrackCount, 256);
  for (int i = 0; i < count; ++i) {
    ShoreTrackStamp s = shoreTracks[i];
    float strength = s.params.x;
    if (strength <= 0.01)
      continue;
    vec3 delta = rel - s.posRad.xyz;
    float maxR = max(s.posRad.w, s.dirWidth.w) * 2.35;
    float d2 = dot(delta, delta);
    if (d2 > maxR * maxR)
      continue;
    // Project onto local tangent plane perpendicular to `up`.
    float vOff = abs(dot(delta, up));
    if (vOff > 0.85)
      continue;
    vec3 planar = delta - up * dot(delta, up);
    vec3 fwd = s.dirWidth.xyz - up * dot(s.dirWidth.xyz, up);
    float fwdLen = length(fwd);
    if (fwdLen < 1e-4)
      continue;
    fwd /= fwdLen;
    vec3 side = cross(up, fwd);

    float invL = 1.0 / max(s.posRad.w, 0.04);
    float invW = 1.0 / max(s.dirWidth.w, 0.03);
    vec2 u = vec2(dot(planar, side) * invW, dot(planar, fwd) * invL);
    if (abs(u.x) > 1.85 || abs(u.y) > 1.45)
      continue;

    float kind = s.params.y;
    float depthGain = s.params.z;
    float seed = s.params.w;
    vec2 sh = evalTrackShape(u, kind, seed);
    if (sh.x + sh.y <= 0.002)
      continue;

    // Finite-difference gradient in local print frame for crisp recessed 3D relief.
    const float eps = 0.085;
    vec2 shX = evalTrackShape(u + vec2(eps, 0.0), kind, seed);
    vec2 shY = evalTrackShape(u + vec2(0.0, eps), kind, seed);
    float h0 = (-sh.x + 0.36 * sh.y) * strength * depthGain;
    float hx = ((-shX.x + 0.36 * shX.y) * strength * depthGain - h0) / eps;
    float hy = ((-shY.x + 0.36 * shY.y) * strength * depthGain - h0) / eps;

    float wDep = sh.x * strength * depthGain;
    float wRim = sh.y * strength * depthGain;
    totalDep = max(totalDep, wDep);
    totalRim = max(totalRim, wRim);
    if (kind > 5.5)
      desertKindWeight = max(desertKindWeight, clamp(wDep + wRim, 0.0, 1.0));
    gradAccum += (side * (hx * 0.42) + fwd * (hy * 0.42));
  }

  if (totalDep <= 0.002 && totalRim <= 0.002)
    return;

  float dep = clamp(totalDep, 0.0, 1.0) * distFade;
  float rim = clamp(totalRim, 0.0, 1.0) * distFade;

  // Distinguish dry desert erg sand (high above sea level or desert track kinds 6..8)
  // from damp coastal shore mud so dry dunes get crisp matte shadowed indentations
  // with zero glossy water meniscus, while shorelines keep gleaming tidal puddles.
  float drySand = clamp(max(smoothstep(4.5, 12.0, aboveWater), desertKindWeight), 0.0, 1.0);
  float wetTable = (1.0 - smoothstep(0.05, 1.95, max(0.0, aboveWater))) * (1.0 - drySand);
  float puddle = smoothstep(0.28, 0.85, dep) * (0.35 + 0.65 * wetTable) * (1.0 - drySand);

  // Recessed bowl & raised sand/mud lip normal tilt (natural wind-carved sand relief)
  float tiltGain = mix(1.15, 1.48, drySand);
  vec3 tilted = normalize(normal - gradAccum * (tiltGain * distFade));
  // Deepest water-filled meniscus levels gently toward `up` for crisp sky/sun glints.
  normal = normalize(mix(tilted, up, puddle * 0.62));

  // Wet compacted mud darkens sharply; dry desert sand keeps natural warm golden
  // tone with subtle sub-surface shading & bright sunlit displaced sand rims.
  float cupDark = mix(mix(0.56, 0.36, wetTable), 0.78, drySand);
  albedo *= mix(1.0, cupDark, dep * mix(0.92, 0.78, drySand));
  albedo *= mix(1.0, mix(1.08, 1.11, drySand), rim * (1.0 - dep) * mix(0.55, 0.65, drySand));

  // Water-glinting coastal floor roughness vs matte granular dry desert sand.
  float bowlRough = mix(mix(0.22, 0.045, wetTable), 0.86, drySand);
  roughness = mix(roughness, bowlRough, clamp(dep * 0.92 + puddle * 0.5, 0.0, 1.0));
  roughness = mix(roughness, max(roughness, mix(0.72, 0.90, drySand)), rim * (1.0 - dep) * 0.58);

  // Micro-occlusion inside footprint recesses (natural sunlit sand shadow, never black ink)
  cavity *= mix(1.0, mix(0.54, 0.68, drySand), dep * 0.85);
}
)GLSL";

class TrackSystem {
  std::vector<TrackRecord> records;
  GLuint ssbo = 0;
  double lastStepTime = -1.e9;
  uint32_t seedCounter = 1u;

  struct TrailCursor {
    bool valid = false;
    Axis lastPos{};
    bool leftFoot = false;
  };
  TrailCursor playerCursor{};
  TrailCursor bikeCursor{};
  std::array<TrailCursor, 4> runnerPawCursor{};
  bool estuarySeeded = false;
  bool strandSeeded = false;
  bool desertSeeded = false;
  uint32_t desertSeededKey = 0u;
  int lastWindEroded = 0;

  float nextSeed() {
    seedCounter = seedCounter * 1664525u + 1013904223u;
    return float((seedCounter >> 8) & 0xFFFFu) * (1.f / 65536.f);
  }

public:
  ~TrackSystem() {
    if (ssbo)
      glDeleteBuffers(1, &ssbo);
  }

  void clear() {
    records.clear();
    playerCursor = {};
    bikeCursor = {};
    runnerPawCursor = {};
    estuarySeeded = false;
    strandSeeded = false;
    desertSeeded = false;
    desertSeededKey = 0u;
    lastWindEroded = 0;
  }

  size_t count() const { return records.size(); }
  int lastWindErodedCount() const { return lastWindEroded; }
  const std::vector<TrackRecord> &tracks() const { return records; }

  static bool isDesertTrackKind(TrackKind k) noexcept {
    return k == TrackKind::DesertOryxHoof || k == TrackKind::DuneFoxPaw ||
           k == TrackKind::CanyonLizardTailDrag;
  }

  // Stamp a single track if the surface is eligible soft shore mud / coastal sand.
  bool stamp(const Axis &worldPos, V3 forwardDir, TrackKind kind, float lengthM,
             float widthM, float depth, float groundAlt, float waterAlt,
             float initialStrength = 1.f, bool ignoreSubstrateRange = false,
             bool drySandSurface = false) {
    float above = groundAlt - waterAlt;
    if (!ignoreSubstrateRange && !drySandSurface &&
        (above < -0.22f || above > 3.8f))
      return false;
    if (!ignoreSubstrateRange && drySandSurface && above < 1.5f)
      return false;

    Axis radial = normalized(worldPos);
    V3 up = radial.render();
    V3 fwd = forwardDir - up * dot(forwardDir, up);
    float fLen = std::sqrt(dot(fwd, fwd));
    if (fLen < 1e-4f)
      fwd = unit(cross(up, std::abs(up.y) < 0.9f ? V3{0, 1, 0} : V3{1, 0, 0}));
    else
      fwd = fwd * (1.f / fLen);

    // Avoid redundant duplicate stamps stacked at the exact same spot.
    if (!records.empty()) {
      const auto &prev = records.back();
      Axis d = worldPos - prev.worldPos;
      if (prev.kind == kind && inner(d, d) < double(widthM * widthM) * 0.25)
        return false;
    }

    TrackRecord rec{};
    rec.worldPos = radial * (double(radius) + double(groundAlt));
    rec.forward = fwd;
    rec.lengthM = lengthM;
    rec.widthM = widthM;
    rec.strength = std::clamp(initialStrength, 0.f, 1.f);
    rec.depth = std::clamp(depth, 0.35f, 1.65f);
    rec.groundAlt = groundAlt;
    rec.seed = nextSeed();
    rec.drySand = drySandSurface || isDesertTrackKind(kind);
    rec.kind = kind;

    if (records.size() >= kMaxTracks) {
      // Replace oldest/weakest stamp
      auto it = std::min_element(records.begin(), records.end(),
                                 [](const TrackRecord &a, const TrackRecord &b) {
                                   return a.strength < b.strength;
                                 });
      *it = rec;
    } else {
      records.push_back(rec);
    }
    return true;
  }

  // Stamp a dry desert sand track (cloven oryx hoof, fox paw, lizard tail drag,
  // or surveyor boot/bike print on arid erg slopes) into the zero-sampler SSBO.
  bool stampDesertSand(const Axis &worldPos, V3 forwardDir, TrackKind kind,
                       float lengthM, float widthM, float depth,
                       float groundAlt, float sandMask = 1.f,
                       float initialStrength = 1.f) {
    if (sandMask < 0.18f || groundAlt < 2.f)
      return false;
    float scaledStrength =
        std::clamp(initialStrength * std::min(1.f, sandMask * 1.15f), 0.f, 1.f);
    return stamp(worldPos, forwardDir, kind, lengthM, widthM, depth, groundAlt,
                 0.f, scaledStrength, false, true);
  }

  // Record continuous locomotion from Human on foot (alternating L/R boots).
  void recordHumanStep(const Axis &footPosD, V3 velocityW, float groundAlt,
                       float waterAlt) {
    float speed = std::sqrt(dot(velocityW, velocityW));
    if (speed < 0.12f)
      return;
    V3 fwd = velocityW * (1.f / speed);
    if (playerCursor.valid) {
      Axis d = footPosD - playerCursor.lastPos;
      if (std::sqrt(inner(d, d)) < 0.62)
        return;
    }
    V3 up = normalized(footPosD).render();
    V3 side = unit(cross(up, fwd));
    float sideOff = playerCursor.leftFoot ? -0.11f : 0.11f;
    playerCursor.leftFoot = !playerCursor.leftFoot;
    playerCursor.lastPos = footPosD;
    playerCursor.valid = true;
    Axis printPos = footPosD + axis(side * sideOff);
    stamp(printPos, fwd, TrackKind::HumanBoot, 0.17f, 0.085f, 1.15f, groundAlt,
          waterAlt);
  }

  // Record continuous Survey Bike knobby tire groove segments.
  void recordBikeWheel(const Axis &wheelPosD, V3 velocityW, float groundAlt,
                       float waterAlt) {
    float speed = std::sqrt(dot(velocityW, velocityW));
    if (speed < 0.15f)
      return;
    V3 fwd = velocityW * (1.f / speed);
    if (bikeCursor.valid) {
      Axis d = wheelPosD - bikeCursor.lastPos;
      if (std::sqrt(inner(d, d)) < 0.24)
        return;
    }
    bikeCursor.lastPos = wheelPosD;
    bikeCursor.valid = true;
    stamp(wheelPosD, fwd, TrackKind::SurveyBikeTire, 0.26f, 0.105f, 1.25f,
          groundAlt, waterAlt);
  }

  // Record Cliff Runner paw prints.
  void recordRunnerPaw(int limbIndex, const Axis &pawPosD, V3 forwardW,
                       float groundAlt, float waterAlt) {
    if (limbIndex < 0 || limbIndex >= 4)
      return;
    auto &cur = runnerPawCursor[size_t(limbIndex)];
    if (cur.valid) {
      Axis d = pawPosD - cur.lastPos;
      if (std::sqrt(inner(d, d)) < 0.35)
        return;
    }
    cur.lastPos = pawPosD;
    cur.valid = true;
    stamp(pawPosD, forwardW, TrackKind::CliffRunnerPaw, 0.15f, 0.11f, 1.15f,
          groundAlt, waterAlt);
  }

  // Advance smooth time decay, accelerated tidal/wave wash-away on coasts, AND
  // wind/haboob sand-scour erosion on dry desert dune tracks.
  // Returns number of coastal tracks actively washed by water this step.
  template <class WaterLevelFn>
  int step(double dt, double simTime, WaterLevelFn &&waterAt,
           float haboobIntensity = 0.f) {
    if (dt <= 0.0)
      return 0;
    dt = std::min(dt, 0.5);
    int washedCount = 0;
    int windCount = 0;
    constexpr float shoreDecayRate = 0.0055f; // ~126 s half-life on damp upper mud
    constexpr float calmSandDecayRate = 0.0028f; // ~247 s half-life in calm desert air
    const float haboob = std::clamp(haboobIntensity, 0.f, 1.f);
    // A reading of the sea costs a full wave-field inversion. The swash moves
    // over seconds, so a track reads it ten times a second and holds the
    // result between readings. Each track keeps its own phase, which spreads
    // the readings evenly over the frames.
    constexpr double washSamplePeriod = 0.1;

    for (auto &rec : records) {
      rec.ageSec += float(dt);
      float rate = rec.drySand ? calmSandDecayRate : shoreDecayRate;
      if (rec.drySand) {
        if (haboob > 0.02f) {
          // Wind-driven saltation scours dry sand tracks dramatically faster
          // during active desert gusts and haboobs!
          float windBoost = haboob * (0.08f + 0.52f * haboob);
          rate += windBoost;
          rec.windErosionAccumulator += float(dt) * windBoost;
          ++windCount;
        }
      } else {
        if (!rec.washSampled || simTime < rec.washSampledAt ||
            simTime >= rec.washSampledAt + washSamplePeriod) {
          Axis dir = normalized(rec.worldPos);
          float waterH = waterAt(dir, simTime);
          float submerge = waterH - (rec.groundAlt - 0.05f);
          // Accelerated tidal & wave swash wash-away!
          rec.washBoost = submerge > 0.f
                              ? 0.18f + 0.62f * std::clamp(submerge * 2.5f, 0.f, 1.f)
                              : 0.f;
          // Keep the phase: advance by whole periods from the first reading.
          if (!rec.washSampled || simTime < rec.washSampledAt)
            rec.washSampledAt = simTime - washSamplePeriod * double(rec.seed);
          else
            rec.washSampledAt +=
                washSamplePeriod *
                std::floor((simTime - rec.washSampledAt) / washSamplePeriod);
          rec.washSampled = true;
        }
        if (rec.washBoost > 0.f) {
          rate += rec.washBoost;
          rec.washAccumulator += float(dt) * rec.washBoost;
          ++washedCount;
        }
      }
      rec.strength *= std::exp(-rate * float(dt));
    }

    records.erase(
        std::remove_if(records.begin(), records.end(),
                       [](const TrackRecord &r) { return r.strength < 0.015f; }),
        records.end());
    lastStepTime = simTime;
    lastWindEroded = windCount;
    return washedCount;
  }

  // Deterministically seed crisp desert erg hoof, kit-fox paw, and monitor lizard
  // tail-drag trails around a desert habitat chart (keyed by WorldSeed so runs
  // are 100% reproducible, then continuously reinforced & eroded dynamically).
  template <class GroundFn>
  void ensureDesertTracksSeeded(uint32_t worldSeed, const Axis &chartUp,
                                const Axis &chartRight, const Axis &chartAhead,
                                double centerX, double centerZ,
                                GroundFn &&groundAt) {
    if (desertSeeded && desertSeededKey == worldSeed)
      return;
    desertSeeded = true;
    desertSeededKey = worldSeed;

    auto pt = [&](double x, double z) -> Axis {
      return normalized(chartUp + chartRight * (x / double(radius)) +
                        chartAhead * (z / double(radius)));
    };
    auto hash01 = [&](uint32_t s) -> float {
      uint32_t h = s ^ (worldSeed * 0x9e3779b9u);
      h ^= h >> 16;
      h *= 0x7feb352du;
      h ^= h >> 15;
      h *= 0x846ca68bu;
      h ^= h >> 16;
      return float(h >> 8) * (1.f / 16777216.f);
    };
    auto addDesert = [&](double x, double z, double dx, double dz,
                         TrackKind kind, float lenM, float widM, float depth,
                         float strength) {
      Axis d = pt(x, z);
      float gH = groundAt(d);
      V3 fwd = unit(chartRight.render() * float(dx) +
                    chartAhead.render() * float(dz));
      stampDesertSand(d * (double(radius) + double(gH)), fwd, kind, lenM, widM,
                      depth, gH, 1.f, strength);
    };

    // 1. Erg Sand-Strider (DesertOryx) cloven hoof trails pacing across the sunlit erg trough
    for (int i = 0; i < 18; ++i) {
      double t = double(i) / 17.0;
      double jitter = (hash01(100u + uint32_t(i)) - 0.5f) * 0.08;
      double cx = centerX - 4.2 + 9.2 * t;
      double cz = centerZ - 1.8 + 2.4 * std::sin(t * 2.1) + jitter;
      double lat = (i % 2 == 0) ? -0.15 : 0.15;
      addDesert(cx, cz + lat, 0.96, 0.28 * std::cos(t * 2.1),
                TrackKind::DesertOryxHoof, 0.15f, 0.115f, 1.48f,
                float(0.98 - 0.16 * (1.0 - t)));
    }
    // 2. Dune Kit-Fox (DuneFox) nimble 4-toe paw trail angling up the leeward dune flank
    for (int i = 0; i < 16; ++i) {
      double t = double(i) / 15.0;
      double jitter = (hash01(200u + uint32_t(i)) - 0.5f) * 0.05;
      double cx = centerX + 1.8 + 4.4 * t;
      double cz = centerZ - 3.6 + 5.2 * t + 0.45 * std::sin(t * 3.4) + jitter;
      double lat = (i % 2 == 0) ? -0.075 : 0.075;
      addDesert(cx + lat, cz, 0.62, 0.78, TrackKind::DuneFoxPaw, 0.105f,
                0.082f, 1.42f, float(0.96 - 0.18 * (1.0 - t)));
    }
    // 3. Canyon Frilled Monitor (CanyonLizard) sinuous tail-drag & splayed claw trail
    for (int i = 0; i < 14; ++i) {
      double t = double(i) / 13.0;
      double cx = centerX - 3.0 + 4.8 * t;
      double cz = centerZ - 4.4 + 2.0 * t + 0.32 * std::sin(t * 4.5);
      addDesert(cx, cz, 0.90, 0.42 + 0.25 * std::cos(t * 4.5),
                TrackKind::CanyonLizardTailDrag, 0.22f, 0.145f, 1.38f,
                float(0.95 - 0.15 * (1.0 - t)));
    }
  }

  // Seed organic, natural shoreline tracks along Brackwater estuary mudbanks
  // and Rocky Intertidal Coast wet sand coves so shores immediately exhibit
  // realistic recent wildlife & survey tracks (which then fade and wash away
  // dynamically as tides/waves roll over them).
  template <class GroundFn, class WaterFn>
  void ensureShoreTracksSeeded(int activeStand, const Axis &standUp,
                               const Axis &standRight, const Axis &standAhead,
                               GroundFn &&groundAt, WaterFn &&waterAt) {
    auto pt = [&](double x, double z) -> Axis {
      return normalized(standUp + standRight * (x / double(radius)) +
                        standAhead * (z / double(radius)));
    };
    auto addTrackAt = [&](double x, double z, double dx, double dz,
                          TrackKind kind, float lenM, float widM, float depth,
                          float strength) {
      Axis d = pt(x, z);
      float gH = groundAt(d);
      float wH = waterAt(d);
      V3 fwd = unit(standRight.render() * float(dx) +
                    standAhead.render() * float(dz));
      stamp(d * (double(radius) + double(gH)), fwd, kind, lenM, widM, depth,
            gH, wH, strength, false);
    };

    if (activeStand == 0 && !estuarySeeded) {
      estuarySeeded = true;
      auto findWl = [&](double z) -> double {
        for (double x = -18.0; x <= 12.0; x += 0.25) {
          Axis d = pt(x, z);
          if (groundAt(d) - waterAt(d) >= 0.0f)
            return x;
        }
        return 0.0;
      };
      // Unobstructed glistening Brackwater mudflat strip (z = -10.5..-1.5) for
      // crisp raking-light player, Survey Bike, Cliff Runner, and wildlife tracks
      // running parallel to the glassy water's edge (with lowest shoreline tracks
      // softening/fading toward the waterline).
      // 1) Human surveyor boot prints (alternating L/R boots along damp mud)
      for (int i = 0; i < 14; ++i) {
        double t = double(i) / 13.0;
        double cz = -2.2 - 7.8 * t;
        double wl = findWl(cz);
        double cx = wl + 1.05 + 0.22 * std::sin(t * 3.8);
        double lat = (i % 2 == 0) ? -0.14 : 0.14;
        addTrackAt(cx + lat, cz, 0.08, -1.0, TrackKind::HumanBoot, 0.19f,
                   0.095f, 1.35f, float(0.98 - 0.18 * t));
      }
      // 2) Survey Bike knobby chevron tire groove curving along upper damp silt
      for (int i = 0; i < 34; ++i) {
        double t = double(i) / 33.0;
        double cz = -2.0 - 8.2 * t;
        double wl = findWl(cz);
        double cx = wl + 1.85 + 0.28 * std::cos(t * 3.2);
        addTrackAt(cx, cz, -0.06, -1.0, TrackKind::SurveyBikeTire, 0.28f,
                   0.12f, 1.42f, float(0.98 - 0.12 * t));
      }
      // 3) Cliff Runner clawed paw trail striding diagonally across damp bank
      for (int i = 0; i < 10; ++i) {
        double t = double(i) / 9.0;
        double cz = -2.6 - 6.8 * t;
        double wl = findWl(cz);
        double cx = wl + 2.45 - 0.35 * t;
        double lat = (i % 2 == 0) ? -0.17 : 0.17;
        addTrackAt(cx + lat, cz, -0.14, -0.99, TrackKind::CliffRunnerPaw, 0.17f,
                   0.12f, 1.32f, float(0.95 - 0.16 * t));
      }
      // 4) Estuarine Wader Bird 3-toe tracks right along the saturated wet margin
      //    (lowest tracks closer to water show partial tidal/wave softening!)
      for (int i = 0; i < 14; ++i) {
        double t = double(i) / 13.0;
        double cz = -2.5 - 7.4 * t;
        double wl = findWl(cz);
        double cx = wl + 0.22 + 0.16 * std::sin(t * 4.5);
        double lat = (i % 2 == 0) ? -0.10 : 0.10;
        addTrackAt(cx + lat, cz, 0.05, -1.0, TrackKind::WaderBirdPrint, 0.15f,
                   0.12f, 1.25f, float(0.88 - 0.32 * t));
      }
      // 5) Amphibious Creek Otter webbed paw prints climbing out of shallow water
      for (int i = 0; i < 10; ++i) {
        double t = double(i) / 9.0;
        double cz = -3.4 - 4.4 * t;
        double wl = findWl(cz);
        double cx = wl + 0.08 + 1.25 * t;
        double lat = (i % 2 == 0) ? -0.12 : 0.12;
        addTrackAt(cx + lat, cz, 0.32, -0.95, TrackKind::OtterWebbedPaw, 0.15f,
                   0.12f, 1.32f, float(0.65 + 0.33 * t));
      }
      // 6) Armored Mud-Skitterer Crab lateral scuttle stipple trails along wet mud
      for (int i = 0; i < 14; ++i) {
        double t = double(i) / 13.0;
        double cz = -3.2 - 3.6 * t + 0.35 * std::sin(t * 5.0);
        double wl = findWl(cz);
        double cx = wl + 0.45 + 1.15 * t;
        addTrackAt(cx, cz, 0.85, -0.52, TrackKind::CrabScuttleMark, 0.21f,
                   0.15f, 1.30f, float(0.95 - 0.18 * t));
      }
    } else if (activeStand == 1 && !strandSeeded) {
      strandSeeded = true;
      // Rocky Intertidal Coast: wader bird tracks + surveyor boots on the sleek
      // dark charcoal wet sand beach cove (around z = 17..26 m where waders walk!).
      for (int i = 0; i < 14; ++i) {
        double t = double(i) / 13.0;
        double cz = 17.5 + 8.0 * t;
        // Find approximate waterline x
        double wl = 4.0;
        for (double x = -8.0; x <= 20.0; x += 0.35) {
          Axis d = pt(x, cz);
          if (groundAt(d) - waterAt(d) >= 0.24f) {
            wl = x;
            break;
          }
        }
        double lat = (i % 2 == 0) ? -0.11 : 0.11;
        addTrackAt(wl + 0.95 + lat, cz, 0.1, 1.0, TrackKind::WaderBirdPrint,
                   0.14f, 0.11f, 1.15f, float(0.92 - 0.25 * t));
        if (i % 2 == 0) {
          addTrackAt(wl + 1.85 + lat * 1.4, cz, 0.08, 1.0, TrackKind::HumanBoot,
                     0.18f, 0.09f, 1.20f, float(0.90 - 0.22 * t));
        }
      }
    }
  }

  // Upload eye-relative track stamps into SSBO binding 20. Returns active count.
  int uploadAndBind(const Axis &eyeD) {
    if (records.empty())
      return 0;
    if (!ssbo)
      glCreateBuffers(1, &ssbo);
    std::array<GpuTrackStamp, kMaxTracks> packed{};
    int n = 0;
    for (const auto &r : records) {
      if (n >= int(kMaxTracks))
        break;
      Axis delta = r.worldPos - eyeD;
      // Only upload tracks within 160 m of camera so fragment loop stays tiny & fast!
      if (inner(delta, delta) > 160.0 * 160.0)
        continue;
      V3 rel = delta.render();
      packed[size_t(n)] = {
          {rel.x, rel.y, rel.z, r.lengthM},
          {r.forward.x, r.forward.y, r.forward.z, r.widthM},
          {r.strength, float(int(r.kind)), r.depth, r.seed},
      };
      ++n;
    }
    if (n > 0) {
      glNamedBufferData(ssbo, GLsizeiptr(size_t(n) * sizeof(GpuTrackStamp)),
                        packed.data(), GL_STREAM_DRAW);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, kTrackSsboBinding, ssbo);
    }
    return n;
  }
};

} // namespace planet::shore_tracks
