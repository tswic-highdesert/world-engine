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

#ifdef PLANET_MICRO_DISTURBANCE_CPU_ONLY
#ifndef PLANET_MICRO_DETAIL_CPU_ONLY
#define PLANET_MICRO_DETAIL_CPU_ONLY
#endif
#endif

#include "planet_micro_detail.hpp"

// Micro-World Stage 6: Reactive Biome Footstep & Movement Micro-Disturbance.
// Camera-local fixed ring buffer (0.05 m - 12.0 m) of biome-aware ground
// contact reactions: zero global planetary memory, +0 extra fragment samplers
// on terrain/foliage/water shaders, A/B toggle via OUTCROP_NO_MICRO_DISTURBANCE=1,
// and strictly 0 draw calls / 0.000 ms GPU when idle, at vista altitude, or
// underwater so static vistas stay bit-exact SSIM = 1.000000.
namespace planet::micro_disturbance {

using micro_detail::BiomeFactors;
using micro_detail::hashFloat01;
using micro_detail::mixHash32;
using micro_detail::smoothstep01;

inline constexpr float kMinDistM = 0.05f;
inline constexpr float kFadeStartM = 9.5f;
inline constexpr float kFadeEndM = 12.0f;
inline constexpr double kMaxEyeClearanceM = 14.0;
inline constexpr size_t kMaxParticles = 640;
inline constexpr size_t kMaxCrowns = 16;
inline constexpr size_t kMaxEvents = 32;
inline constexpr float kGravityMps2 = 9.81f;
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
inline Vec3d operator+(Vec3d a, Vec3d b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3d operator-(Vec3d a, Vec3d b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3d operator*(Vec3d a, double s) { return {a.x * s, a.y * s, a.z * s}; }

inline float dot3(Vec3f a, Vec3f b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline double dot3d(Vec3d a, Vec3d b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

inline Vec3f cross3(Vec3f a, Vec3f b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

inline bool isFinite3f(Vec3f v) {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline bool isFinite3d(Vec3d v) {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline Vec3f norm3(Vec3f a, Vec3f fallback = {0.f, 1.f, 0.f}) {
  if (!isFinite3f(a))
    return fallback;
  const float l2 = dot3(a, a);
  if (!(l2 > 1e-12f) || !std::isfinite(l2))
    return fallback;
  return a * (1.f / std::sqrt(l2));
}

inline void buildTangentBasis(Vec3f up, Vec3f &east, Vec3f &north) {
  Vec3f ref = std::abs(up.z) < 0.9f ? Vec3f{0.f, 0.f, 1.f} : Vec3f{1.f, 0.f, 0.f};
  east = norm3(cross3(ref, up), {1.f, 0.f, 0.f});
  north = norm3(cross3(up, east), {0.f, 0.f, 1.f});
}

inline float distanceFade(float distM, float fadeStartM = kFadeStartM,
                          float fadeEndM = kFadeEndM) {
  if (!(distM >= 0.f) || !std::isfinite(distM))
    return 0.f;
  if (distM < kMinDistM * 0.5f)
    return 0.f;
  const float nearIn = smoothstep01(kMinDistM * 0.5f, kMinDistM * 1.6f, distM);
  if (distM <= fadeStartM)
    return nearIn;
  if (distM >= fadeEndM)
    return 0.f;
  return nearIn * (1.f - smoothstep01(fadeStartM, fadeEndM, distM));
}

enum class SurfaceType : uint8_t {
  DrySand = 0,      // Dry desert dunes, canyon silt, warm erg floor
  LeafLitter = 1,   // Woodland & jungle leaf-litter, mossy humus, forest loam
  AlpineScree = 2,  // Alpine scree, gravel, basalt rock, bare stone/salt crust
  Snow = 3,         // Snowpack, glacier powder, alpine frost
  ShallowWater = 4, // Shallow water, puddles, wet shoreline film
  Count
};

enum class ContactKind : uint8_t {
  Footstep = 0,
  SprintStep = 1,
  Landing = 2,
  Takeoff = 3,
  WheelRoll = 4,
  WheelSkid = 5,
  PawStrike = 6,
  FaunaStep = 7,
  BrushFlush = 8,
};

enum class ParticleKind : uint8_t {
  PlumeWisp = 0,     // Procedural curl-warped dust/sand/snow/humus wisp
  BallisticGrain = 1,// Faceted sand grain, gravel chip, humus crumb, or ice crystal
  TumblingLeaf = 2,  // 3D tumbling curved fallen leaf bit with two-sided lighting
  SporeMote = 3,     // Shadow-coupled warm golden pollen/spore speck
  WaterDroplet = 4,  // Velocity-stretched refractive flying water droplet
  SplashRipple = 5,  // Expanding concentric capillary ripple + broken lacy foam ring
  Count
};

struct SurfaceProbe {
  BiomeFactors biome{};
  float waterDepthM = 0.f; // waterH - groundH (> 0 when in water)
  float wetness = 0.f;     // [0..1] rain/shore surface dampness
  float slope = 0.f;       // [0..1] 1 - dot(surfNormal, radialUp)
  float snowpackM = 0.f;   // metres of seasonal snowpack
  float elevationM = 0.f;  // metres above sea level (for permanent alpine snow)
  float sunExposure = 0.7f;
};

// Pure-CPU deterministic surface classification for reactive micro-disturbance.
inline SurfaceType classifySurface(const SurfaceProbe &p) {
  const float waterDepth = std::isfinite(p.waterDepthM) ? p.waterDepthM : 0.f;
  const float wet = std::isfinite(p.wetness) ? std::clamp(p.wetness, 0.f, 1.f) : 0.f;
  const float slope = std::isfinite(p.slope) ? std::clamp(p.slope, 0.f, 1.f) : 0.f;
  const float snowM = std::isfinite(p.snowpackM) ? std::max(0.f, p.snowpackM) : 0.f;
  const float elevM = std::isfinite(p.elevationM) ? p.elevationM : 0.f;

  // 1. Shallow water, puddles, or saturated wet shoreline film.
  if (waterDepth > 0.005f ||
      (waterDepth > -0.055f && wet > 0.78f && p.biome.riparianCoast > 0.25f))
    return SurfaceType::ShallowWater;

  // 2. Seasonal snowpack OR permanent high-altitude alpine snowfield/glacier.
  const bool alpineSnow = (p.biome.highlands > 0.35f && elevM > 620.f && slope < 0.36f);
  if (snowM > 0.015f || p.biome.snow > 0.42f || alpineSnow)
    return SurfaceType::Snow;

  // 3. Dry desert sand & canyon silt (steep rock walls fall through to scree).
  if (p.biome.desert > 0.34f && wet < 0.58f && slope < 0.45f &&
      p.biome.saltPan < 0.58f)
    return SurfaceType::DrySand;

  // 4. Alpine scree, basalt rock, steep talus, or crystalline salt crust.
  if ((p.biome.highlands > 0.34f && p.biome.woodland < 0.30f &&
       p.biome.jungle < 0.30f) ||
      slope > 0.38f || p.biome.saltPan >= 0.58f)
    return SurfaceType::AlpineScree;

  // 5. Woodland / jungle / vegetated riparian leaf-litter & humus.
  if (p.biome.woodland > 0.14f || p.biome.jungle > 0.14f ||
      p.biome.riparianCoast > 0.14f)
    return SurfaceType::LeafLitter;

  // 6. Fallbacks for transitional zones.
  if (p.biome.desert > 0.20f)
    return SurfaceType::DrySand;
  if (p.biome.highlands > 0.20f)
    return SurfaceType::AlpineScree;
  return SurfaceType::LeafLitter;
}

struct ContactEvent {
  Vec3d worldPos{};
  Vec3f velocity{};
  Vec3f up{0.f, 1.f, 0.f};
  SurfaceType surface = SurfaceType::LeafLitter;
  ContactKind kind = ContactKind::Footstep;
  float impulse = 0.65f;
  float wetness = 0.f;
  float waterDepthM = 0.f;
  float biomeWoodland = 0.f;
  float biomeJungle = 0.f;
  float biomeDesert = 0.f;
  float biomeHighlands = 0.f;
  uint32_t seed = 1u;
};

struct Particle {
  bool alive = false;
  ParticleKind kind = ParticleKind::PlumeWisp;
  SurfaceType surface = SurfaceType::DrySand;
  uint8_t bouncesLeft = 0;

  Vec3d worldPos{};     // Planet-centred metres
  Vec3d planeOrigin{};  // Reference point on contact ground/water plane
  Vec3f up{0.f, 1.f, 0.f};
  Vec3f vel{};          // World-space velocity (m/s)
  Vec3f spinAxis{0.f, 1.f, 0.f};
  Vec3f color{0.8f, 0.7f, 0.55f};

  float age = 0.f;
  float lifetime = 0.6f;
  float sizeStart = 0.04f;
  float sizeEnd = 0.12f;
  float baseAlpha = 0.35f;
  float angle = 0.f;
  float spinRate = 0.f;
  float drag = 1.5f;
  float gravityScale = 1.f;
  float windScale = 0.5f;
  float restitution = 0.3f;
  float seed = 0.f;
  float materialParam = 0.f; // plume: backlit boost; grain: sparkle; leaf: jungle share; ripple: foam intensity
};

struct SplashCrown {
  bool alive = false;
  Vec3d worldPos{};
  Vec3f up{0.f, 1.f, 0.f};
  float age = 0.f;
  float lifetime = 0.30f;
  float baseRadius = 0.042f;
  float endRadius = 0.130f;
  float peakHeight = 0.095f;
  float intensity = 0.78f;
  float seed = 0.f;
};

// Pure-CPU camera-local fixed-capacity ring-buffer simulator.
// Zero heap allocations during emit/step; deterministic from ContactEvent::seed.
class DisturbanceSim {
  std::array<Particle, kMaxParticles> particles_{};
  std::array<SplashCrown, kMaxCrowns> crowns_{};
  std::array<ContactEvent, kMaxEvents> recentEvents_{};
  size_t nextParticle_ = 0;
  size_t nextCrown_ = 0;
  size_t nextEvent_ = 0;
  size_t activeParticles_ = 0;
  size_t activeCrowns_ = 0;
  uint64_t totalEmitted_ = 0;
  bool enabled_ = true;

  Particle &allocParticle() {
    Particle &p = particles_[nextParticle_];
    nextParticle_ = (nextParticle_ + 1u) % kMaxParticles;
    if (!p.alive)
      ++activeParticles_;
    p = Particle{};
    p.alive = true;
    ++totalEmitted_;
    return p;
  }

  SplashCrown &allocCrown() {
    SplashCrown &c = crowns_[nextCrown_];
    nextCrown_ = (nextCrown_ + 1u) % kMaxCrowns;
    if (!c.alive)
      ++activeCrowns_;
    c = SplashCrown{};
    c.alive = true;
    return c;
  }

  static Vec3f lerp3(Vec3f a, Vec3f b, float t) {
    return a * (1.f - t) + b * t;
  }

  static void emitSporeFlushInternal(DisturbanceSim &self, const ContactEvent &ev,
                                     Vec3f up, Vec3f east, Vec3f north,
                                     int count, uint32_t salt, float boost) {
    for (int i = 0; i < count; ++i) {
      const uint32_t h = mixHash32(ev.seed ^ (uint32_t(i) * 0x9e3779b9u + salt));
      const float u0 = hashFloat01(h, 0u);
      const float u1 = hashFloat01(h, 1u);
      const float u2 = hashFloat01(h, 2u);
      const float u3 = hashFloat01(h, 3u);
      const float u4 = hashFloat01(h, 4u);

      const float ang = u0 * kTwoPi;
      const float rad = (0.04f + 0.22f * u1) * (0.85f + 0.30f * boost);
      const Vec3f radial = east * std::cos(ang) + north * std::sin(ang);

      Particle &p = self.allocParticle();
      p.kind = ParticleKind::SporeMote;
      p.surface = ev.surface;
      p.up = up;
      p.planeOrigin = ev.worldPos;
      const Vec3f off = radial * rad + up * (0.035f + 0.12f * u2);
      p.worldPos = ev.worldPos + Vec3d{off.x, off.y, off.z};
      const float vUp = (0.16f + 0.30f * u3) * (0.75f + 0.38f * boost);
      const float vOut = 0.08f + 0.20f * u4;
      p.vel = radial * vOut + up * vUp + ev.velocity * 0.07f;
      p.spinAxis = norm3(radial + up * 0.4f, up);
      p.color = lerp3({0.98f, 0.80f, 0.36f}, {1.00f, 0.92f, 0.56f}, u1);
      p.lifetime = 1.15f + 1.15f * u2;
      p.sizeStart = 0.0040f + 0.0042f * u3;
      p.sizeEnd = p.sizeStart * (1.18f + 0.30f * u4);
      p.baseAlpha = 0.52f + 0.30f * u0;
      p.angle = u4 * kTwoPi;
      p.spinRate = (u0 - 0.5f) * 3.5f;
      p.drag = 1.65f;
      p.gravityScale = -0.025f;
      p.windScale = 0.72f;
      p.seed = hashFloat01(h, 5u);
      p.materialParam = 0.75f + 0.25f * u1;
    }
  }

public:
  DisturbanceSim() = default;

  void setEnabled(bool on) {
    enabled_ = on;
    if (!enabled_)
      clear();
  }
  bool enabled() const { return enabled_; }

  void clear() {
    for (auto &p : particles_)
      p.alive = false;
    for (auto &c : crowns_)
      c.alive = false;
    activeParticles_ = 0;
    activeCrowns_ = 0;
  }

  size_t activeParticleCount() const { return activeParticles_; }
  size_t activeCrownCount() const { return activeCrowns_; }
  size_t activeCount() const { return activeParticles_ + activeCrowns_; }
  uint64_t totalEmitted() const { return totalEmitted_; }

  const std::array<Particle, kMaxParticles> &particles() const { return particles_; }
  const std::array<SplashCrown, kMaxCrowns> &crowns() const { return crowns_; }

  void emitContact(const ContactEvent &rawEv) {
    if (!enabled_)
      return;
    if (!isFinite3d(rawEv.worldPos) || !isFinite3f(rawEv.velocity) ||
        !isFinite3f(rawEv.up) || !std::isfinite(rawEv.impulse))
      return;

    ContactEvent ev = rawEv;
    ev.impulse = std::clamp(ev.impulse, 0.05f, 2.0f);
    ev.wetness = std::isfinite(ev.wetness) ? std::clamp(ev.wetness, 0.f, 1.f) : 0.f;
    ev.waterDepthM = std::isfinite(ev.waterDepthM) ? std::clamp(ev.waterDepthM, -5.f, 5.f) : 0.f;
    if (ev.seed == 0u)
      ev.seed = 0x51a7c391u;

    // Deep submerged foot (> 0.65 m underwater) does not eject air dust/droplets.
    if (ev.surface == SurfaceType::ShallowWater && ev.waterDepthM > 0.65f)
      return;

    recentEvents_[nextEvent_] = ev;
    nextEvent_ = (nextEvent_ + 1u) % kMaxEvents;

    const Vec3f up = norm3(ev.up, {0.f, 1.f, 0.f});
    Vec3f east{}, north{};
    buildTangentBasis(up, east, north);

    Vec3f horizVel = ev.velocity - up * dot3(ev.velocity, up);
    const float speed = std::sqrt(std::max(0.f, dot3(horizVel, horizVel)));
    const Vec3f moveDir = speed > 0.15f ? (horizVel * (1.f / speed)) : east;
    const Vec3f moveSide = norm3(cross3(up, moveDir), north);

    // Pure startled micro-flush (walking/brushing sunlit cover or damp bank).
    if (ev.kind == ContactKind::BrushFlush) {
      const uint32_t fh = mixHash32(ev.seed ^ 0x62f14c3bu);
      const int flushN = 2 + int(hashFloat01(fh, 0u) * 3.99f); // Strictly 2..5 specks
      emitSporeFlushInternal(*this, ev, up, east, north, flushN, 0x3b71a911u,
                             std::clamp(ev.impulse, 0.4f, 1.2f));
      return;
    }

    const float imp = ev.impulse;
    const bool isLanding = (ev.kind == ContactKind::Landing);
    const bool isSkid = (ev.kind == ContactKind::WheelSkid);
    const bool isWheel = (ev.kind == ContactKind::WheelRoll || isSkid);
    const bool isFauna = (ev.kind == ContactKind::FaunaStep);
    const float scaleBoost = isLanding ? 1.24f : isSkid ? 1.22f : isFauna ? 0.72f : 1.0f;
    const float countScale = std::clamp((0.55f + 0.50f * imp) * scaleBoost, 0.45f, 1.55f);

    auto kickDir = [&](float ang, float lift, float backBias) -> Vec3f {
      const Vec3f rad = moveDir * std::cos(ang) + moveSide * std::sin(ang);
      const Vec3f dir = rad - moveDir * backBias + up * lift;
      return norm3(dir, up);
    };

    switch (ev.surface) {
      case SurfaceType::DrySand: {
        // 1. Backlit golden-ochre sand-plume curl (4..7 physically scaled wisps).
        const int plumeN = std::clamp(int(std::lround(5.f * countScale)), 3, 8);
        for (int i = 0; i < plumeN; ++i) {
          const uint32_t h = mixHash32(ev.seed ^ (uint32_t(i) * 0x9e3779b9u + 0x101u));
          const float u0 = hashFloat01(h, 0u);
          const float u1 = hashFloat01(h, 1u);
          const float u2 = hashFloat01(h, 2u);
          const float u3 = hashFloat01(h, 3u);
          const float u4 = hashFloat01(h, 4u);

          const float ang = (float(i) + 0.35f + 0.60f * u0) * (kTwoPi / float(plumeN));
          const Vec3f rad = moveDir * std::cos(ang) + moveSide * std::sin(ang);
          const float initOff = 0.025f + 0.075f * u1;

          Particle &p = allocParticle();
          p.kind = ParticleKind::PlumeWisp;
          p.surface = SurfaceType::DrySand;
          p.up = up;
          p.planeOrigin = ev.worldPos;
          const Vec3f off = rad * initOff + up * (0.028f + 0.038f * u2);
          p.worldPos = ev.worldPos + Vec3d{off.x, off.y, off.z};
          const float vOut = (0.28f + 0.52f * u3) * (0.72f + 0.40f * imp);
          const float vUp = (0.24f + 0.42f * u4) * (0.75f + 0.38f * imp);
          p.vel = rad * vOut + up * vUp - moveDir * (isWheel ? 0.48f : 0.12f) +
                  horizVel * (isWheel ? 0.10f : 0.16f);
          // Warm backlit desert erg ochre/amber sand dust
          p.color = lerp3({0.86f, 0.60f, 0.30f}, {0.97f, 0.77f, 0.46f}, u1);
          p.lifetime = (0.56f + 0.50f * u2) * (0.85f + 0.22f * imp);
          p.sizeStart = 0.036f + 0.022f * u3;
          p.sizeEnd = (0.120f + 0.068f * u4) * scaleBoost;
          p.baseAlpha = std::clamp((0.40f + 0.14f * u0) * (0.82f + 0.25f * imp), 0.22f, 0.56f);
          p.angle = u0 * kTwoPi;
          p.spinRate = (u1 - 0.5f) * 2.4f;
          p.drag = 2.6f;
          p.gravityScale = 0.05f;
          p.windScale = 0.85f;
          p.seed = hashFloat01(h, 5u);
          p.materialParam = 1.45f; // warm golden backlit scatter rim
        }

        // 2. Bouncing fine golden-ochre sand & grit grains (18..30 grains).
        const int grainN = std::clamp(int(std::lround(26.f * countScale)), 14, 38);
        for (int i = 0; i < grainN; ++i) {
          const uint32_t h = mixHash32(ev.seed ^ (uint32_t(i) * 0x85ebca6bu + 0x207u));
          const float u0 = hashFloat01(h, 0u);
          const float u1 = hashFloat01(h, 1u);
          const float u2 = hashFloat01(h, 2u);
          const float u3 = hashFloat01(h, 3u);
          const float u4 = hashFloat01(h, 4u);

          const float ang = u0 * kTwoPi;
          const Vec3f dir = kickDir(ang, 0.60f + 0.95f * u1, isWheel ? 0.82f : 0.22f);
          const float spd = (0.85f + 1.55f * u2) * (0.76f + 0.40f * imp) * scaleBoost;

          Particle &p = allocParticle();
          p.kind = ParticleKind::BallisticGrain;
          p.surface = SurfaceType::DrySand;
          p.bouncesLeft = uint8_t(u3 < 0.65f ? 2 : 1);
          p.up = up;
          p.planeOrigin = ev.worldPos;
          const Vec3f rad = east * std::cos(ang) + north * std::sin(ang);
          const Vec3f off = rad * (0.02f + 0.07f * u4) + up * 0.015f;
          p.worldPos = ev.worldPos + Vec3d{off.x, off.y, off.z};
          p.vel = dir * spd + horizVel * 0.20f;
          // Rich sunlit golden-amber & burnt-ochre sand grains (never white dots!)
          p.color = lerp3({0.56f, 0.34f, 0.14f}, {0.88f, 0.62f, 0.30f}, u3);
          p.lifetime = 0.48f + 0.54f * u1;
          p.sizeStart = 0.0024f + 0.0030f * u4;
          p.sizeEnd = p.sizeStart * 0.85f;
          p.baseAlpha = 0.92f;
          p.angle = u0 * kTwoPi;
          p.spinRate = (u2 - 0.5f) * 14.0f;
          p.drag = 0.55f;
          p.gravityScale = 1.0f;
          p.windScale = 0.42f;
          p.restitution = 0.34f;
          p.seed = hashFloat01(h, 5u);
          p.materialParam = 0.20f; // subtle warm quartz glint
        }
        break;
      }

      case SurfaceType::LeafLitter: {
        const float jungleW = std::clamp(ev.biomeJungle, 0.f, 1.f);

        // 1. Kicked spinning curved fallen leaf bits (7..14 physically scaled leaves).
        const int leafN = std::clamp(int(std::lround(10.f * countScale)), 5, 16);
        for (int i = 0; i < leafN; ++i) {
          const uint32_t h = mixHash32(ev.seed ^ (uint32_t(i) * 0x9e3779b9u + 0x305u));
          const float u0 = hashFloat01(h, 0u);
          const float u1 = hashFloat01(h, 1u);
          const float u2 = hashFloat01(h, 2u);
          const float u3 = hashFloat01(h, 3u);
          const float u4 = hashFloat01(h, 4u);

          const float ang = (float(i) + 0.2f + 0.7f * u0) * (kTwoPi / float(leafN));
          const Vec3f dir = kickDir(ang, 0.60f + 0.85f * u1, isWheel ? 0.72f : 0.18f);
          const float spd = (0.68f + 1.15f * u2) * (0.76f + 0.36f * imp) * scaleBoost;

          Particle &p = allocParticle();
          p.kind = ParticleKind::TumblingLeaf;
          p.surface = SurfaceType::LeafLitter;
          p.bouncesLeft = 1;
          p.up = up;
          p.planeOrigin = ev.worldPos;
          const Vec3f rad = east * std::cos(ang) + north * std::sin(ang);
          const Vec3f off = rad * (0.025f + 0.085f * u3) + up * 0.018f;
          p.worldPos = ev.worldPos + Vec3d{off.x, off.y, off.z};
          p.vel = dir * spd + horizVel * 0.18f;
          p.spinAxis = norm3(east * (u0 * 2.f - 1.f) + north * (u1 * 2.f - 1.f) +
                             up * (0.35f + 0.5f * u2), up);
          // Rich organic forest-floor fallen leaf palette (chestnut, russet, weathered olive, amber)
          const Vec3f woodA = lerp3({0.28f, 0.14f, 0.05f}, {0.48f, 0.24f, 0.07f}, u3);
          const Vec3f woodB = lerp3({0.32f, 0.28f, 0.09f}, {0.58f, 0.36f, 0.10f}, u4);
          const Vec3f woodCol = lerp3(woodA, woodB, u1);
          const Vec3f jungCol = lerp3({0.11f, 0.22f, 0.06f}, {0.38f, 0.26f, 0.08f}, u3);
          p.color = lerp3(woodCol, jungCol, jungleW);
          p.lifetime = 0.78f + 0.70f * u4;
          p.sizeStart = 0.014f + 0.016f * u2; // 2.8..6.0 cm real fallen leaves
          p.sizeEnd = p.sizeStart;
          p.baseAlpha = 0.96f;
          p.angle = u4 * kTwoPi;
          p.spinRate = (u0 < 0.5f ? -1.f : 1.f) * (5.5f + 7.5f * u1);
          p.drag = 2.40f;
          p.gravityScale = 0.42f;
          p.windScale = 0.65f;
          p.restitution = 0.16f;
          p.seed = hashFloat01(h, 5u);
          p.materialParam = jungleW;
        }

        // 2. Tiny dark humus / bark / soil crumbs kicked with the leaves (8..14 crumbs).
        const int crumbN = std::clamp(int(std::lround(10.f * countScale)), 6, 16);
        for (int i = 0; i < crumbN; ++i) {
          const uint32_t h = mixHash32(ev.seed ^ (uint32_t(i) * 0x27d4eb2fu + 0x355u));
          const float u0 = hashFloat01(h, 0u);
          const float u1 = hashFloat01(h, 1u);
          const float u2 = hashFloat01(h, 2u);
          const float u3 = hashFloat01(h, 3u);
          const float ang = u0 * kTwoPi;
          const Vec3f dir = kickDir(ang, 0.45f + 0.75f * u1, 0.20f);
          const float spd = (0.65f + 1.15f * u2) * (0.75f + 0.35f * imp);

          Particle &p = allocParticle();
          p.kind = ParticleKind::BallisticGrain;
          p.surface = SurfaceType::LeafLitter;
          p.bouncesLeft = 1;
          p.up = up;
          p.planeOrigin = ev.worldPos;
          const Vec3f rad = east * std::cos(ang) + north * std::sin(ang);
          const Vec3f off = rad * (0.02f + 0.07f * u3) + up * 0.012f;
          p.worldPos = ev.worldPos + Vec3d{off.x, off.y, off.z};
          p.vel = dir * spd + horizVel * 0.16f;
          p.color = lerp3({0.14f, 0.09f, 0.05f}, {0.28f, 0.20f, 0.11f}, u3);
          p.lifetime = 0.40f + 0.42f * u1;
          p.sizeStart = 0.0022f + 0.0032f * u3;
          p.sizeEnd = p.sizeStart;
          p.baseAlpha = 0.92f;
          p.angle = u0 * kTwoPi;
          p.spinRate = (u2 - 0.5f) * 14.0f;
          p.drag = 0.65f;
          p.gravityScale = 1.0f;
          p.windScale = 0.20f;
          p.restitution = 0.18f;
          p.seed = hashFloat01(h, 5u);
          p.materialParam = 0.05f; // matte damp earth/humus
        }

        // 3. Shadow-coupled warm golden spore / pollen puff (glows ONLY inside sunbeams!).
        const int sporeN = std::clamp(int(std::lround(7.f * countScale)), 4, 12);
        emitSporeFlushInternal(*this, ev, up, east, north, sporeN, 0x41a82e95u, imp);

        // 4. Brief subtle warm humus earth wisp hugging the step (2..3 wisps).
        const int mistN = std::clamp(int(std::lround(2.5f * countScale)), 2, 3);
        for (int i = 0; i < mistN; ++i) {
          const uint32_t h = mixHash32(ev.seed ^ (uint32_t(i) * 0x27d4eb2fu + 0x399u));
          const float u0 = hashFloat01(h, 0u);
          const float u1 = hashFloat01(h, 1u);
          const float u2 = hashFloat01(h, 2u);
          const float ang = u0 * kTwoPi;
          const Vec3f rad = east * std::cos(ang) + north * std::sin(ang);

          Particle &p = allocParticle();
          p.kind = ParticleKind::PlumeWisp;
          p.surface = SurfaceType::LeafLitter;
          p.up = up;
          p.planeOrigin = ev.worldPos;
          const Vec3f off = rad * (0.025f + 0.06f * u1) + up * 0.025f;
          p.worldPos = ev.worldPos + Vec3d{off.x, off.y, off.z};
          p.vel = rad * (0.18f + 0.26f * u2) + up * (0.18f + 0.22f * u1);
          p.color = lerp3({0.34f, 0.26f, 0.16f}, {0.52f, 0.40f, 0.22f}, u1);
          p.lifetime = 0.40f + 0.30f * u2;
          p.sizeStart = 0.032f + 0.018f * u0;
          p.sizeEnd = 0.095f + 0.050f * u1;
          p.baseAlpha = 0.15f + 0.08f * u2;
          p.angle = u1 * kTwoPi;
          p.spinRate = (u0 - 0.5f) * 1.8f;
          p.drag = 3.0f;
          p.gravityScale = 0.02f;
          p.windScale = 0.60f;
          p.seed = hashFloat01(h, 5u);
          p.materialParam = 0.90f;
        }
        break;
      }

      case SurfaceType::AlpineScree: {
        // 1. Crisp pale mineral dust wisp (3..6 wisps).
        const int dustN = std::clamp(int(std::lround(5.f * countScale)), 3, 7);
        for (int i = 0; i < dustN; ++i) {
          const uint32_t h = mixHash32(ev.seed ^ (uint32_t(i) * 0x9e3779b9u + 0x501u));
          const float u0 = hashFloat01(h, 0u);
          const float u1 = hashFloat01(h, 1u);
          const float u2 = hashFloat01(h, 2u);
          const float u3 = hashFloat01(h, 3u);
          const float ang = (float(i) + 0.4f * u0) * (kTwoPi / float(dustN));
          const Vec3f rad = moveDir * std::cos(ang) + moveSide * std::sin(ang);

          Particle &p = allocParticle();
          p.kind = ParticleKind::PlumeWisp;
          p.surface = SurfaceType::AlpineScree;
          p.up = up;
          p.planeOrigin = ev.worldPos;
          const Vec3f off = rad * (0.03f + 0.08f * u1) + up * 0.032f;
          p.worldPos = ev.worldPos + Vec3d{off.x, off.y, off.z};
          p.vel = rad * (0.28f + 0.48f * u2) + up * (0.24f + 0.36f * u3) -
                  moveDir * (isWheel ? 0.48f : 0.12f);
          p.color = lerp3({0.58f, 0.55f, 0.50f}, {0.72f, 0.69f, 0.63f}, u1);
          p.lifetime = 0.46f + 0.38f * u2;
          p.sizeStart = 0.036f + 0.022f * u3;
          p.sizeEnd = (0.125f + 0.075f * u1) * scaleBoost;
          p.baseAlpha = std::clamp((0.26f + 0.14f * u0) * (0.78f + 0.28f * imp), 0.15f, 0.44f);
          p.angle = u0 * kTwoPi;
          p.spinRate = (u2 - 0.5f) * 2.4f;
          p.drag = 2.8f;
          p.gravityScale = 0.05f;
          p.windScale = 0.80f;
          p.seed = hashFloat01(h, 5u);
          p.materialParam = 0.85f;
        }

        // 2. Skittering angular stone / basalt gravel chips (16..26 chips).
        const int chipN = std::clamp(int(std::lround(20.f * countScale)), 10, 30);
        for (int i = 0; i < chipN; ++i) {
          const uint32_t h = mixHash32(ev.seed ^ (uint32_t(i) * 0x85ebca6bu + 0x577u));
          const float u0 = hashFloat01(h, 0u);
          const float u1 = hashFloat01(h, 1u);
          const float u2 = hashFloat01(h, 2u);
          const float u3 = hashFloat01(h, 3u);
          const float u4 = hashFloat01(h, 4u);

          const float ang = u0 * kTwoPi;
          const Vec3f dir = kickDir(ang, 0.44f + 0.82f * u1, isWheel ? 0.90f : 0.26f);
          const float spd = (1.00f + 1.85f * u2) * (0.75f + 0.45f * imp) * scaleBoost;

          Particle &p = allocParticle();
          p.kind = ParticleKind::BallisticGrain;
          p.surface = SurfaceType::AlpineScree;
          p.bouncesLeft = uint8_t(u3 < 0.72f ? 2 : 1);
          p.up = up;
          p.planeOrigin = ev.worldPos;
          const Vec3f rad = east * std::cos(ang) + north * std::sin(ang);
          const Vec3f off = rad * (0.025f + 0.08f * u4) + up * 0.016f;
          p.worldPos = ev.worldPos + Vec3d{off.x, off.y, off.z};
          p.vel = dir * spd + horizVel * 0.25f;
          p.color = lerp3({0.20f, 0.20f, 0.22f}, {0.54f, 0.50f, 0.45f}, u3);
          p.lifetime = 0.52f + 0.56f * u1;
          p.sizeStart = 0.0052f + 0.0075f * u4;
          p.sizeEnd = p.sizeStart;
          p.baseAlpha = 0.96f;
          p.angle = u0 * kTwoPi;
          p.spinRate = (u2 - 0.5f) * 18.0f;
          p.drag = 0.35f;
          p.gravityScale = 1.0f;
          p.windScale = 0.16f;
          p.restitution = 0.42f;
          p.seed = hashFloat01(h, 5u);
          p.materialParam = 0.22f;
        }
        break;
      }

      case SurfaceType::Snow: {
        // 1. Crisp backlit snow powder burst (5..8 wisps).
        const int powN = std::clamp(int(std::lround(6.f * countScale)), 4, 9);
        for (int i = 0; i < powN; ++i) {
          const uint32_t h = mixHash32(ev.seed ^ (uint32_t(i) * 0x9e3779b9u + 0x701u));
          const float u0 = hashFloat01(h, 0u);
          const float u1 = hashFloat01(h, 1u);
          const float u2 = hashFloat01(h, 2u);
          const float u3 = hashFloat01(h, 3u);
          const float u4 = hashFloat01(h, 4u);

          const float ang = (float(i) + 0.35f * u0) * (kTwoPi / float(powN));
          const Vec3f rad = moveDir * std::cos(ang) + moveSide * std::sin(ang);

          Particle &p = allocParticle();
          p.kind = ParticleKind::PlumeWisp;
          p.surface = SurfaceType::Snow;
          p.up = up;
          p.planeOrigin = ev.worldPos;
          const Vec3f off = rad * (0.03f + 0.08f * u1) + up * (0.032f + 0.038f * u2);
          p.worldPos = ev.worldPos + Vec3d{off.x, off.y, off.z};
          p.vel = rad * (0.38f + 0.65f * u3) + up * (0.34f + 0.54f * u4) -
                  moveDir * (isWheel ? 0.52f : 0.14f);
          p.color = lerp3({0.93f, 0.96f, 1.00f}, {1.00f, 1.00f, 1.00f}, u1);
          p.lifetime = 0.48f + 0.46f * u2;
          p.sizeStart = 0.036f + 0.022f * u3;
          p.sizeEnd = (0.125f + 0.068f * u4) * scaleBoost;
          p.baseAlpha = std::clamp((0.36f + 0.16f * u0) * (0.80f + 0.25f * imp), 0.20f, 0.54f);
          p.angle = u0 * kTwoPi;
          p.spinRate = (u1 - 0.5f) * 2.6f;
          p.drag = 2.8f;
          p.gravityScale = 0.14f;
          p.windScale = 0.80f;
          p.seed = hashFloat01(h, 5u);
          p.materialParam = 1.55f; // luminous sunlit ice-powder rim
        }

        // 2. Sparkling diamond-dust ice crystals & snow clumps (18..30 crystals).
        const int iceN = std::clamp(int(std::lround(24.f * countScale)), 12, 34);
        for (int i = 0; i < iceN; ++i) {
          const uint32_t h = mixHash32(ev.seed ^ (uint32_t(i) * 0x85ebca6bu + 0x777u));
          const float u0 = hashFloat01(h, 0u);
          const float u1 = hashFloat01(h, 1u);
          const float u2 = hashFloat01(h, 2u);
          const float u3 = hashFloat01(h, 3u);
          const float u4 = hashFloat01(h, 4u);

          const float ang = u0 * kTwoPi;
          const Vec3f dir = kickDir(ang, 0.60f + 0.92f * u1, isWheel ? 0.80f : 0.20f);
          const float spd = (0.80f + 1.65f * u2) * (0.75f + 0.42f * imp) * scaleBoost;

          Particle &p = allocParticle();
          p.kind = ParticleKind::BallisticGrain;
          p.surface = SurfaceType::Snow;
          p.bouncesLeft = uint8_t(u3 < 0.45f ? 1 : 0);
          p.up = up;
          p.planeOrigin = ev.worldPos;
          const Vec3f rad = east * std::cos(ang) + north * std::sin(ang);
          const Vec3f off = rad * (0.025f + 0.08f * u4) + up * 0.018f;
          p.worldPos = ev.worldPos + Vec3d{off.x, off.y, off.z};
          p.vel = dir * spd + horizVel * 0.20f;
          p.color = lerp3({0.90f, 0.96f, 1.00f}, {1.00f, 1.00f, 1.00f}, u3);
          p.lifetime = 0.46f + 0.54f * u1;
          p.sizeStart = 0.0014f + 0.0020f * u4;
          p.sizeEnd = p.sizeStart * 0.78f;
          p.baseAlpha = 0.94f;
          p.angle = u0 * kTwoPi;
          p.spinRate = (u2 - 0.5f) * 16.0f;
          p.drag = 0.72f;
          p.gravityScale = 0.92f;
          p.windScale = 0.55f;
          p.restitution = 0.22f;
          p.seed = hashFloat01(h, 5u);
          p.materialParam = 1.20f; // crisp diamond-dust specular sparkle
        }
        break;
      }

      case SurfaceType::ShallowWater: {
        const float waterLift = std::max(0.f, ev.waterDepthM);
        const Vec3d waterOrigin =
            ev.worldPos + Vec3d{up.x * double(waterLift), up.y * double(waterLift),
                                up.z * double(waterLift)};
        const bool standingWater = ev.waterDepthM > 0.010f;

        // 1. Translucent flared 3D splash crown (only in actual standing water!).
        if (standingWater) {
          const uint32_t ch = mixHash32(ev.seed ^ 0x91a2b3c4u);
          SplashCrown &c = allocCrown();
          c.worldPos = waterOrigin + Vec3d{up.x * 0.002, up.y * 0.002, up.z * 0.002};
          c.up = up;
          c.lifetime = 0.25f + 0.09f * std::min(1.2f, imp);
          c.baseRadius = 0.036f * scaleBoost;
          c.endRadius = (0.105f + 0.048f * imp) * scaleBoost;
          c.peakHeight = (0.052f + 0.038f * imp) * scaleBoost;
          c.intensity = std::clamp(0.48f + 0.30f * imp, 0.38f, 0.82f);
          c.seed = hashFloat01(ch, 0u);
        }

        // 2. Expanding concentric capillary ripple + delicate broken lacy foam ring.
        const int ripN = (standingWater && (imp > 0.75f || isLanding)) ? 2 : 1;
        for (int i = 0; i < ripN; ++i) {
          const uint32_t h = mixHash32(ev.seed ^ (uint32_t(i) * 0x51a7c391u + 0x905u));
          Particle &p = allocParticle();
          p.kind = ParticleKind::SplashRipple;
          p.surface = SurfaceType::ShallowWater;
          p.up = up;
          p.planeOrigin = waterOrigin;
          const double lift = 0.005 + 0.002 * double(i);
          p.worldPos = waterOrigin + Vec3d{up.x * lift, up.y * lift, up.z * lift};
          p.vel = {};
          p.color = {0.86f, 0.92f, 0.95f};
          p.lifetime = (0.85f + 0.32f * float(i)) * (0.88f + 0.20f * imp);
          p.sizeStart = 0.048f + 0.020f * float(i);
          p.sizeEnd = (standingWater ? (0.42f + 0.18f * imp) : 0.22f) * scaleBoost +
                      0.10f * float(i);
          p.baseAlpha = (standingWater ? 0.56f : 0.34f) - 0.10f * float(i);
          p.angle = hashFloat01(h, 0u) * kTwoPi;
          p.spinRate = 0.f;
          p.drag = 0.f;
          p.gravityScale = 0.f;
          p.windScale = 0.f;
          p.seed = hashFloat01(h, 1u);
          p.materialParam = standingWater ? std::clamp(0.55f + 0.30f * imp, 0.35f, 0.85f) : 0.25f;
        }

        // 3. Flying backlit refractive water droplets (18..30 beads).
        const int dropN = std::clamp(int(std::lround((standingWater ? 24.f : 14.f) * countScale)),
                                     10, 36);
        for (int i = 0; i < dropN; ++i) {
          const uint32_t h = mixHash32(ev.seed ^ (uint32_t(i) * 0x85ebca6bu + 0x933u));
          const float u0 = hashFloat01(h, 0u);
          const float u1 = hashFloat01(h, 1u);
          const float u2 = hashFloat01(h, 2u);
          const float u3 = hashFloat01(h, 3u);
          const float u4 = hashFloat01(h, 4u);

          const float ang = (float(i) + 0.5f * u0) * (kTwoPi / float(dropN));
          const Vec3f dir = kickDir(ang, 0.68f + 1.05f * u1, isWheel ? 0.72f : 0.14f);
          const float spd = (1.05f + 1.95f * u2) * (0.74f + 0.38f * imp) * scaleBoost;

          Particle &p = allocParticle();
          p.kind = ParticleKind::WaterDroplet;
          p.surface = SurfaceType::ShallowWater;
          p.bouncesLeft = 0;
          p.up = up;
          p.planeOrigin = waterOrigin;
          const Vec3f rad = east * std::cos(ang) + north * std::sin(ang);
          const Vec3f off = rad * (0.032f + 0.062f * u3) + up * (0.022f + 0.040f * u4);
          p.worldPos = waterOrigin + Vec3d{off.x, off.y, off.z};
          p.vel = dir * spd + horizVel * 0.22f;
          p.color = {0.88f, 0.95f, 1.00f};
          p.lifetime = 0.42f + 0.45f * u1;
          p.sizeStart = 0.0028f + 0.0045f * u4; // Crisp 5..14 mm liquid droplets
          p.sizeEnd = p.sizeStart * 0.72f;
          p.baseAlpha = 0.90f;
          p.angle = u0 * kTwoPi;
          p.spinRate = 0.f;
          p.drag = 0.48f;
          p.gravityScale = 1.0f;
          p.windScale = 0.32f;
          p.restitution = 0.0f;
          p.seed = hashFloat01(h, 5u);
          p.materialParam = 1.0f;
        }

        // 4. Damp-bank subtle startled micro-flush (2..4 backlit specks).
        if (ev.biomeWoodland > 0.12f || ev.biomeJungle > 0.12f) {
          const uint32_t fh = mixHash32(ev.seed ^ 0x4488cc11u);
          const int flushN = 2 + int(hashFloat01(fh, 0u) * 2.5f);
          emitSporeFlushInternal(*this, ev, up, east, north, flushN, 0x99552211u,
                                 0.65f * imp);
        }
        break;
      }

      default:
        break;
    }
  }

  void step(float dtRaw, Vec3d eyePos, Vec3f windWorld, double eyeClearanceM,
            double waterClearanceM) {
    if (!enabled_) {
      clear();
      return;
    }

    // Strictly zero CPU/GPU cost at high vista altitude or underwater.
    if (!std::isfinite(eyeClearanceM) || !std::isfinite(waterClearanceM) ||
        eyeClearanceM > kMaxEyeClearanceM || waterClearanceM < -0.05) {
      if (activeCount() > 0)
        clear();
      return;
    }

    if (activeCount() == 0)
      return;

    const float dt =
        (std::isfinite(dtRaw) && dtRaw > 0.f) ? std::min(dtRaw, 0.05f) : 0.f;
    if (dt <= 0.f)
      return;

    const Vec3f wind = isFinite3f(windWorld) ? windWorld : Vec3f{};
    const double maxDist2 = double(kFadeEndM + 1.5f) * double(kFadeEndM + 1.5f);

    size_t liveP = 0;
    for (auto &p : particles_) {
      if (!p.alive)
        continue;
      p.age += dt;
      if (p.age >= p.lifetime || !isFinite3d(p.worldPos) || !isFinite3f(p.vel)) {
        p.alive = false;
        continue;
      }

      if (isFinite3d(eyePos)) {
        const Vec3d d = p.worldPos - eyePos;
        if (dot3d(d, d) > maxDist2) {
          p.alive = false;
          continue;
        }
      }

      if (p.kind == ParticleKind::SplashRipple) {
        ++liveP;
        continue;
      }

      const Vec3f targetWind = wind * p.windScale;
      const float dragFactor = std::exp(-p.drag * dt);
      p.vel = targetWind + (p.vel - targetWind) * dragFactor;
      p.vel = p.vel - p.up * (kGravityMps2 * p.gravityScale * dt);

      if (p.kind == ParticleKind::TumblingLeaf) {
        Vec3f e{}, n{};
        buildTangentBasis(p.up, e, n);
        const float beat = p.age * (5.2f + 2.4f * p.seed) + p.seed * kTwoPi;
        const Vec3f flutter = (e * std::cos(beat) + n * std::sin(beat * 0.83f)) * (0.42f * dt);
        p.vel = p.vel + flutter;
      } else if (p.kind == ParticleKind::SporeMote) {
        Vec3f e{}, n{};
        buildTangentBasis(p.up, e, n);
        const float swirl = p.age * (2.6f + 1.8f * p.seed) + p.seed * kTwoPi;
        p.vel = p.vel + (e * std::cos(swirl) + n * std::sin(swirl)) * (0.18f * dt);
      }

      p.worldPos = p.worldPos + Vec3d{double(p.vel.x) * dt, double(p.vel.y) * dt,
                                      double(p.vel.z) * dt};
      p.angle += p.spinRate * dt;

      if (p.kind == ParticleKind::BallisticGrain ||
          p.kind == ParticleKind::TumblingLeaf ||
          p.kind == ParticleKind::WaterDroplet) {
        const Vec3d rel = p.worldPos - p.planeOrigin;
        const double hAbove = rel.x * double(p.up.x) + rel.y * double(p.up.y) +
                              rel.z * double(p.up.z);
        if (hAbove < 0.002) {
          const float vn = dot3(p.vel, p.up);
          if (vn < 0.f) {
            if (p.kind == ParticleKind::WaterDroplet) {
              p.alive = false;
              continue;
            }
            const double push = 0.003 - hAbove;
            p.worldPos = p.worldPos + Vec3d{double(p.up.x) * push,
                                            double(p.up.y) * push,
                                            double(p.up.z) * push};
            if (p.bouncesLeft > 0 && -vn > 0.25f) {
              --p.bouncesLeft;
              const Vec3f vTang = p.vel - p.up * vn;
              p.vel = vTang * 0.62f - p.up * (vn * p.restitution);
              p.spinRate *= 0.65f;
            } else {
              p.vel = p.vel * 0.12f;
              p.spinRate *= 0.2f;
              p.age = std::max(p.age, p.lifetime * 0.78f);
            }
          }
        }
      }

      ++liveP;
    }
    activeParticles_ = liveP;

    size_t liveC = 0;
    for (auto &c : crowns_) {
      if (!c.alive)
        continue;
      c.age += dt;
      if (c.age >= c.lifetime || !isFinite3d(c.worldPos)) {
        c.alive = false;
        continue;
      }
      if (isFinite3d(eyePos)) {
        const Vec3d d = c.worldPos - eyePos;
        if (dot3d(d, d) > maxDist2) {
          c.alive = false;
          continue;
        }
      }
      ++liveC;
    }
    activeCrowns_ = liveC;
  }
};

#ifndef PLANET_MICRO_DISTURBANCE_CPU_ONLY

// ============================================================================
// GPU Shaders (GLSL 460 Core, zero warnings under OUTCROP_STRICT_SHADER_LOG=1)
// ============================================================================

inline const std::string disturbanceParticleVertex = R"GLSL(#version 460 core
struct DisturbanceInstance {
  vec4 relSize;     // xyz = eye-relative metres, w = half-size (m)
  vec4 velAge;      // xyz = world velocity (m/s), w = normalized age [0..1]
  vec4 upSpin;      // xyz = local up/spin axis, w = angle (rad)
  vec4 colorAlpha;  // rgb = linear base albedo, a = alpha
  vec4 meta;        // x = particleKind (0..5), y = surfaceType (0..4), z = seed, w = materialParam
};

layout(std430, binding = 0) readonly buffer DisturbanceInstances {
  DisturbanceInstance instances[];
};

uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir;
uniform vec2 fadeRange;

out vec3 vRel;
out vec3 vNormal;
out vec3 vUp;
out vec2 vQuad;
out vec3 vColor;
out float vAlpha;
out float vAge;
out float vKind;
out float vSurface;
out float vSeed;
out float vParam;
out float vGroundAlt;

void main() {
  const vec2 corners[6] = vec2[6](
      vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
      vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0));
  vec2 q = corners[gl_VertexID];
  DisturbanceInstance inst = instances[gl_InstanceID];

  vec3 anchor = inst.relSize.xyz;
  float halfSize = inst.relSize.w;
  float dist = length(anchor);
  float distFade = (1.0 - smoothstep(fadeRange.x, fadeRange.y, dist)) *
                   smoothstep(0.03, 0.10, dist);
  float kind = inst.meta.x;
  float angle = inst.upSpin.w;
  vec3 localUp = normalize(inst.upSpin.xyz);

  // Cap plume angular footprint so ultra-close macro shots never suffer heavy overdraw.
  if (kind < 0.5)
    halfSize = min(halfSize, dist * 0.13);

  vec3 worldOffset = vec3(0.0);
  vec3 surfN = -forwardDir;

  if (kind > 4.5) {
    // SplashRipple: flat in the horizontal water tangent plane.
    vec3 refA = abs(localUp.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 e = normalize(cross(refA, localUp));
    vec3 n = cross(localUp, e);
    float ca = cos(angle), sa = sin(angle);
    vec3 ax = e * ca + n * sa;
    vec3 ay = -e * sa + n * ca;
    worldOffset = ax * (q.x * halfSize) + ay * (q.y * halfSize);
    surfN = localUp;
  } else if (kind > 1.5 && kind < 2.5) {
    // TumblingLeaf: genuine 3D tumbling orientation (not a flat camera billboard).
    vec3 spin = localUp;
    vec3 refA = abs(spin.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 a = normalize(cross(spin, refA));
    vec3 b = cross(spin, a);
    float ca = cos(angle), sa = sin(angle);
    vec3 lengthwise = spin;
    vec3 widthwise = a * ca + b * sa;
    surfN = normalize(cross(lengthwise, widthwise));
    float cup = (q.y * q.y) * 0.18 * halfSize;
    worldOffset = lengthwise * (q.x * halfSize) + widthwise * (q.y * halfSize * 0.56) +
                  surfN * cup;
  } else if (kind > 3.5 && kind < 4.5) {
    // WaterDroplet: subtle velocity-stretched glossy bead along screen trajectory.
    vec3 vel = inst.velAge.xyz;
    float vx = dot(vel, rightDir);
    float vy = dot(vel, upDir);
    float v2 = vx * vx + vy * vy;
    vec2 dir2 = v2 > 1e-4 ? vec2(vx, vy) * inversesqrt(v2) : vec2(0.0, 1.0);
    vec2 perp2 = vec2(-dir2.y, dir2.x);
    float stretch = 1.0 + clamp(sqrt(v2) * 0.38, 0.0, 1.25);
    vec3 ax = rightDir * perp2.x + upDir * perp2.y;
    vec3 ay = rightDir * dir2.x + upDir * dir2.y;
    worldOffset = ax * (q.x * halfSize) + ay * (q.y * halfSize * stretch);
    surfN = normalize(-anchor);
  } else {
    // PlumeWisp (0), BallisticGrain (1), SporeMote (3): camera-aligned rotated quad.
    float ca = cos(angle), sa = sin(angle);
    vec3 ax = rightDir * ca + upDir * sa;
    vec3 ay = -rightDir * sa + upDir * ca;
    worldOffset = ax * (q.x * halfSize) + ay * (q.y * halfSize);
    surfN = normalize(-anchor);
  }

  vec3 rel = anchor + worldOffset;
  if (kind < 0.5) {
    vec3 towardEye = normalize(-anchor);
    rel += towardEye * min(0.020, dist * 0.22);
  }

  vRel = rel;
  vNormal = surfN;
  vUp = localUp;
  vQuad = q;
  vColor = inst.colorAlpha.rgb;
  vAlpha = inst.colorAlpha.a * distFade;
  vAge = inst.velAge.w;
  vKind = kind;
  vSurface = inst.meta.y;
  vSeed = inst.meta.z;
  vParam = inst.meta.w;
  vGroundAlt = q.y * halfSize + halfSize * 0.85;

  vec3 camPos = vec3(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir));
  gl_Position = projection * vec4(camPos, 1.0);
}
)GLSL";

inline const std::string disturbanceParticleFragment =
    std::string("#version 460 core\n") + pbrGLSL + skyProbeGLSL + shadowGLSL +
    farShadowGLSL + terrainLightGLSL + R"GLSL(
uniform vec3 radialUp;

in vec3 vRel;
in vec3 vNormal;
in vec3 vUp;
in vec2 vQuad;
in vec3 vColor;
in float vAlpha;
in float vAge;
in float vKind;
in float vSurface;
in float vSeed;
in float vParam;
in float vGroundAlt;

layout(location = 0) out vec4 color;

float mdHash21(vec2 p) {
  p = fract(p * vec2(127.1, 311.7));
  p += dot(p, p + 34.23);
  return fract(p.x * p.y);
}

float mdNoise2(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  float a = mdHash21(i);
  float b = mdHash21(i + vec2(1.0, 0.0));
  float c = mdHash21(i + vec2(0.0, 1.0));
  float d = mdHash21(i + vec2(1.0, 1.0));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float mdFbm(vec2 p) {
  float v = 0.62 * mdNoise2(p);
  p = mat2(0.80, -0.60, 0.60, 0.80) * p * 2.07 + vec2(3.7, 1.9);
  v += 0.38 * mdNoise2(p);
  return v;
}

void evalShadowLight(vec3 rel, vec3 up, out vec3 sunCol, out float lit,
                     out vec3 skyAmb, out float skyT) {
  sunCol = sunColorAt(up, 0.0);
  float volShare = 0.0;
  lit = dot(sunCol, vec3(1.0)) > 0.0
            ? terrainShadow(rel, up, up, 0.0, volShare)
            : 0.0;
  ForestLight stand = forestSample(rel, up);
  lit *= mix(1.0, stand.sunT, volShare);
  skyT = max(stand.skyT, 0.25);
  skyAmb = skyIrradiance(up, up, sun) * skyT;
}

void main() {
  if (vAlpha < 0.004)
    discard;

  // Early-discard all geometry/shape masks BEFORE sampling shadow/forest/sky!
  // 0: PlumeWisp — procedural curl-warped wispy dust/sand/snow/humus puff
  if (vKind < 0.5) {
    float r = length(vQuad);
    if (r > 1.0)
      discard;
    float swirlAng = (1.0 - r) * (1.05 + 0.60 * vAge) * (vSeed > 0.5 ? 1.0 : -1.0);
    float cs = cos(swirlAng), sn = sin(swirlAng);
    vec2 p = mat2(cs, -sn, sn, cs) * vQuad;
    vec2 nUv = p * 2.25 + vec2(vSeed * 19.3, vSeed * 31.7 - vAge * 1.25);
    float f1 = mdFbm(nUv);
    float f2 = mdFbm(nUv * 1.65 + vec2(f1 * 0.85, -f1 * 0.72));
    float radialMask = 1.0 - smoothstep(0.24, 0.98, r + (f1 - 0.5) * 0.42);
    float wisp = smoothstep(0.28, 0.82, f2) * radialMask;
    float skirt = smoothstep(-0.012, 0.038, vGroundAlt);
    float alpha = wisp * skirt * vAlpha;
    if (alpha < 0.012)
      discard;

    vec3 up = normalize(radialUp);
    vec3 view = normalize(-vRel);
    vec3 sunCol, skyAmb;
    float lit, skyT;
    evalShadowLight(vRel, up, sunCol, lit, skyAmb, skyT);
    float fwdCos = max(dot(view, -sun), 0.0);
    float hgBack = pow(fwdCos, 3.0) * 0.75 + pow(fwdCos, 8.0) * 0.60;

    float crest = clamp(0.55 + 0.45 * vQuad.y + 0.28 * (f2 - 0.5), 0.15, 1.0);
    float rim = (1.0 - smoothstep(0.16, 0.72, wisp)) * (0.48 + 0.52 * hgBack);
    bool isSnow = (vSurface > 2.5 && vSurface < 3.5);
    vec3 direct = sunCol * lit * ((isSnow ? 1.25 : 0.66) * crest +
                                  vParam * (0.50 * hgBack + 0.46 * rim));
    vec3 snowBounce = (skyAmb * 1.90 + sunCol * (0.28 + 0.40 * lit)) * vec3(0.92, 0.97, 1.06);
    vec3 shadeCol = isSnow ? (skyAmb * vec3(1.12, 1.24, 1.40) + snowBounce) : skyAmb * 0.86;
    vec3 col = vColor * (shadeCol + direct);
    color = vec4(col, clamp(alpha, 0.0, 0.62));
    return;
  }

  // 1: BallisticGrain — crisp faceted sand grain, gravel chip, humus crumb, or ice crystal
  if (vKind < 1.5) {
    float r = length(vQuad);
    if (r > 1.02)
      discard;
    bool isIce = (vSurface > 2.5 && vSurface < 3.5);
    float ang = atan(vQuad.y, vQuad.x);
    float poly = isIce
                     ? (0.48 + 0.34 * abs(cos(2.0 * ang + vSeed * 6.2831)))
                     : (0.76 + 0.16 * cos(3.0 * ang + vSeed * 6.2831) +
                        0.10 * sin(5.0 * ang + vSeed * 11.7));
    float edge = fwidth(r) + 0.04;
    float mask = 1.0 - smoothstep(poly - edge, poly + edge, r);
    if (mask < 0.02)
      discard;

    vec3 up = normalize(radialUp);
    vec3 view = normalize(-vRel);
    vec3 sunCol, skyAmb;
    float lit, skyT;
    evalShadowLight(vRel, up, sunCol, lit, skyAmb, skyT);

    vec3 refA = abs(up.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 e = normalize(cross(refA, up));
    vec3 n0 = cross(up, e);
    vec3 facetN = normalize(up * 0.65 + e * (vQuad.x * 0.85) + n0 * (vQuad.y * 0.85));
    float ndl = max(dot(facetN, sun), 0.0);
    vec3 H = normalize(view + sun);
    float glintPow = isIce ? 26.0 : 28.0;
    float glint = pow(max(dot(facetN, H), 0.0), glintPow) * (isIce ? (0.85 + lit) : lit) * vParam * (isIce ? 2.85 : 1.85);
    float underside = isIce ? (0.90 + 0.10 * smoothstep(-0.6, 0.6, vQuad.y))
                            : (0.54 + 0.46 * smoothstep(-0.6, 0.6, vQuad.y));
    vec3 snowBounce = (skyAmb * 2.15 + sunCol * (0.35 + 0.45 * lit)) * vec3(0.94, 0.98, 1.08);
    vec3 ambCol = isIce ? (skyAmb * vec3(1.22, 1.32, 1.48) + snowBounce) : skyAmb * 0.74 * underside;
    vec3 glintTint = isIce ? vec3(1.12, 1.18, 1.28) * max(sunCol, skyAmb * 2.2)
                           : sunCol * mix(vColor, vec3(1.0), 0.35);
    vec3 col = vColor * (ambCol + sunCol * lit * (0.32 + 0.95 * ndl)) +
               glintTint * glint;
    color = vec4(col, mask * vAlpha);
    return;
  }

  // 2: TumblingLeaf — pointed curved 3D fallen leaf with midrib vein & backlit glow
  if (vKind < 2.5) {
    float along = vQuad.x * 0.5 + 0.5;
    float bladeWidth = sin(3.14159265 * pow(clamp(along, 0.0, 1.0), 0.74)) *
                       (0.95 - 0.20 * along);
    float edge = fwidth(vQuad.y) + 0.035;
    float mask = smoothstep(bladeWidth + edge, bladeWidth - edge, abs(vQuad.y)) *
                 step(0.03, along);
    if (mask < 0.02)
      discard;

    vec3 up = normalize(radialUp);
    vec3 view = normalize(-vRel);
    vec3 sunCol, skyAmb;
    float lit, skyT;
    evalShadowLight(vRel, up, sunCol, lit, skyAmb, skyT);

    float midrib = (1.0 - smoothstep(0.0, 0.11 + edge, abs(vQuad.y))) * 0.32;
    float edgeDry = smoothstep(0.55, 0.98, abs(vQuad.y) / max(bladeWidth, 0.08)) * 0.24;
    float mottle = (mdNoise2(vQuad * 4.5 + vSeed * 17.1) - 0.5) * 0.22;
    vec3 albedo = vColor * clamp(1.0 - midrib - edgeDry + mottle, 0.35, 1.20);

    vec3 n = normalize(vNormal);
    if (dot(n, view) < 0.0)
      n = -n;
    float ndlFront = max(dot(n, sun), 0.0);
    float ndlBack = max(dot(-n, sun), 0.0);
    vec3 sunDirect = sunCol * lit;
    vec3 through = pow(max(vColor, vec3(0.01)), vec3(0.75)) * vec3(0.98, 0.74, 0.34) * 0.38;
    vec3 col = albedo * (skyAmb * 0.72 + sunDirect * (0.12 + 0.88 * ndlFront)) +
               through * sunDirect * ndlBack * (1.0 - midrib);
    color = vec4(col, mask * vAlpha);
    return;
  }

  // 3: SporeMote — shadow-coupled golden pollen/spore puff (bright ONLY in sunbeams!)
  if (vKind < 3.5) {
    float r = length(vQuad);
    if (r > 1.0)
      discard;
    float core = exp(-r * r * 10.5);
    float halo = exp(-r * r * 2.8) * 0.36;
    float shape = core + halo;
    if (shape * vAlpha < 0.012)
      discard;

    vec3 up = normalize(radialUp);
    vec3 view = normalize(-vRel);
    vec3 sunCol, skyAmb;
    float lit, skyT;
    evalShadowLight(vRel, up, sunCol, lit, skyAmb, skyT);
    float fwdCos = max(dot(view, -sun), 0.0);
    float hgBack = pow(fwdCos, 3.0) * 0.70 + pow(fwdCos, 8.0) * 0.55;

    float sunCatch = lit * (0.72 + 1.65 * hgBack);
    float sunGate = smoothstep(0.04, 0.38, lit);
    vec3 warmGold = vColor * vec3(2.45, 1.92, 0.88) * max(sunCol, vec3(0.35));
    vec3 coolShade = vec3(0.14, 0.18, 0.17) * skyAmb;
    vec3 col = mix(coolShade, warmGold, sunGate);
    float alpha = shape * mix(0.05, 0.72, clamp(sunCatch, 0.0, 1.0)) * vAlpha;
    if (alpha < 0.01)
      discard;
    color = vec4(col, clamp(alpha, 0.0, 0.82));
    return;
  }

  // 4: WaterDroplet — glossy backlit refractive water bead
  if (vKind < 4.5) {
    float r2 = dot(vQuad, vQuad);
    if (r2 > 1.0)
      discard;
    float z = sqrt(max(0.0, 1.0 - r2));
    float edge = 1.0 - smoothstep(0.76, 1.0, sqrt(r2));

    vec3 up = normalize(radialUp);
    vec3 view = normalize(-vRel);
    vec3 sunCol, skyAmb;
    float lit, skyT;
    evalShadowLight(vRel, up, sunCol, lit, skyAmb, skyT);
    float fwdCos = max(dot(view, -sun), 0.0);
    float hgBack = pow(fwdCos, 3.0) * 0.70 + pow(fwdCos, 8.0) * 0.55;

    vec3 refA = abs(up.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 e = normalize(cross(refA, up));
    vec3 n0 = cross(up, e);
    vec3 dropN = normalize(view * z + e * vQuad.x + n0 * vQuad.y);
    float fresnel = pow(1.0 - max(dot(dropN, view), 0.0), 3.0);
    vec3 skyRefl = skyReflection(reflect(-view, dropN), up, sun, 0.04);
    vec3 H = normalize(view + sun);
    float spec = pow(max(dot(dropN, H), 0.0), 80.0) * lit;
    float causticRim = (0.30 + 0.70 * fresnel) * (0.28 + 1.40 * hgBack) * lit;
    vec3 refrCore = vec3(0.025, 0.055, 0.062) * max(skyAmb, vec3(0.14));
    vec3 col = mix(refrCore, skyRefl * 1.08, 0.28 + 0.72 * fresnel) +
               sunCol * (0.42 * causticRim + 2.60 * spec);
    float alpha = edge * (0.32 + 0.58 * fresnel + 0.38 * min(1.0, spec + causticRim)) * vAlpha;
    if (alpha < 0.015)
      discard;
    color = vec4(col, clamp(alpha, 0.0, 0.90));
    return;
  }

  // 5: SplashRipple — subtle expanding concentric capillary wave + delicate broken foam flecks
  float r = length(vQuad);
  if (r > 1.0)
    discard;
  float edgeFade = (1.0 - smoothstep(0.84, 1.0, r)) * smoothstep(0.08, 0.24, r);
  if (edgeFade < 0.01)
    discard;

  vec2 dir2 = r > 1e-4 ? (vQuad / r) : vec2(1.0, 0.0);
  float ang = atan(vQuad.y, vQuad.x);
  float wobble = 0.036 * sin(5.0 * ang + vSeed * 6.2831) +
                 0.022 * cos(9.0 * ang - vSeed * 13.1);
  float rW = r + wobble;

  float lead = 0.80;
  float w1 = exp(-pow((rW - lead) / 0.055, 2.0));
  float w2 = 0.58 * exp(-pow((rW - (lead - 0.18)) / 0.048, 2.0));
  float w3 = 0.30 * exp(-pow((rW - (lead - 0.34)) / 0.044, 2.0));
  float trough = exp(-pow((rW - (lead - 0.085)) / 0.042, 2.0)) * 0.55;
  float waveSum = w1 + w2 + w3;

  // Delicate broken lacy foam flecks only during the initial burst (never a solid white ring!).
  float foamNoise = mdFbm(vQuad * 10.5 + vec2(vSeed * 13.7, vAge * 2.2));
  float foamEnv = (1.0 - smoothstep(0.05, 0.45, vAge)) * vParam;
  float foam = smoothstep(0.56, 0.84, foamNoise + w1 * 0.26) * w1 * foamEnv;

  float alpha = clamp((waveSum * 0.34 + trough * 0.22 + foam * 0.44) * edgeFade * vAlpha, 0.0, 0.58);
  if (alpha < 0.012)
    discard;

  vec3 up = normalize(radialUp);
  vec3 view = normalize(-vRel);
  vec3 sunCol, skyAmb;
  float lit, skyT;
  evalShadowLight(vRel, up, sunCol, lit, skyAmb, skyT);
  float fwdCos = max(dot(view, -sun), 0.0);
  float hgBack = pow(fwdCos, 3.0) * 0.70;

  vec3 ripUp = normalize(vUp);
  vec3 refA = abs(ripUp.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
  vec3 e = normalize(cross(refA, ripUp));
  vec3 n0 = cross(ripUp, e);
  float slopeMag = (w1 * 0.46 + w2 * 0.28 + w3 * 0.15 - trough * 0.30) * (1.0 - 0.45 * vAge);
  vec3 ripN = normalize(ripUp + (e * dir2.x + n0 * dir2.y) * slopeMag);
  vec3 skyRefl = skyReflection(reflect(-view, ripN), up, sun, 0.06);
  vec3 H = normalize(view + sun);
  float sunGlint = pow(max(dot(ripN, H), 0.0), 64.0) * lit;

  vec3 darkTrough = vec3(0.015, 0.032, 0.036) * max(skyAmb, vec3(0.15));
  vec3 crestCol = skyRefl * 0.96 * max(skyT, 0.30) + sunCol * (0.16 * lit + 1.90 * sunGlint);
  vec3 rippleCol = mix(crestCol, darkTrough, clamp(trough / max(waveSum + trough, 1e-4), 0.0, 0.8));
  vec3 foamCol = vec3(0.88, 0.93, 0.95) * (skyAmb * 0.80 + sunCol * lit * (0.65 + 0.45 * hgBack));
  float foamMix = clamp(foam / max(waveSum * 0.65 + foam, 1e-4), 0.0, 0.78);
  vec3 col = mix(rippleCol, foamCol, foamMix);
  color = vec4(col, alpha);
}
)GLSL";

// Dedicated 3D flared fluted translucent splash crown sheet (16 radial flutes).
inline const std::string disturbanceCrownVertex = R"GLSL(#version 460 core
struct CrownInstance {
  vec4 relRadius;   // xyz = eye-relative water surface origin, w = current radius (m)
  vec4 upHeight;    // xyz = local up unit vector, w = current crown height (m)
  vec4 params;      // x = normalized age [0..1], y = intensity, z = seed, w = pad
};

layout(std430, binding = 0) readonly buffer CrownInstances {
  CrownInstance crowns[];
};

uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir;
uniform vec2 fadeRange;

out vec3 vRel;
out vec3 vNormal;
out vec3 vUp;
out vec2 vUv;
out float vAge;
out float vIntensity;
out float vSeed;
out float vFade;

void main() {
  const int kSegs = 16;
  int seg = gl_VertexID / 6;
  int triV = gl_VertexID % 6;
  const ivec2 quadOff[6] = ivec2[6](
      ivec2(0, 0), ivec2(1, 0), ivec2(1, 1),
      ivec2(0, 0), ivec2(1, 1), ivec2(0, 1));
  ivec2 qo = quadOff[triV];
  float u = float(seg + qo.x) / float(kSegs);
  float v = float(qo.y);

  CrownInstance inst = crowns[gl_InstanceID];
  vec3 origin = inst.relRadius.xyz;
  float dist = length(origin);
  float fade = (1.0 - smoothstep(fadeRange.x, fadeRange.y, dist)) *
               smoothstep(0.05, 0.14, dist);

  vec3 up = normalize(inst.upHeight.xyz);
  vec3 refA = abs(up.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
  vec3 e = normalize(cross(refA, up));
  vec3 n = cross(up, e);

  float ang = u * 6.2831853 + inst.params.z * 6.2831853;
  vec3 rad = e * cos(ang) + n * sin(ang);

  // Asymmetric organic 3-harmonic splash wall (never symmetrical or stamped).
  float asym = 0.82 + 0.24 * sin(ang * 2.0 + inst.params.z * 7.1) +
               0.18 * sin(ang * 5.0 - inst.params.z * 11.3) +
               0.12 * cos(ang * 11.0 + inst.params.z * 19.7);
  float baseR = inst.relRadius.w;
  float rimR = baseR * (1.22 + 0.45 * inst.params.x);
  float r = mix(baseR * 0.74, rimR, v) * (0.94 + 0.10 * v * asym);
  float h = inst.upHeight.w * v * max(0.35, asym);

  vec3 rel = origin + rad * r + up * h;
  vec3 surfN = normalize(rad * 0.85 - up * 0.52);

  vRel = rel;
  vNormal = surfN;
  vUp = up;
  vUv = vec2(u, v);
  vAge = inst.params.x;
  vIntensity = inst.params.y;
  vSeed = inst.params.z;
  vFade = fade;

  vec3 camPos = vec3(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir));
  gl_Position = projection * vec4(camPos, 1.0);
}
)GLSL";

inline const std::string disturbanceCrownFragment =
    std::string("#version 460 core\n") + pbrGLSL + skyProbeGLSL + shadowGLSL +
    farShadowGLSL + terrainLightGLSL + R"GLSL(
in vec3 vRel;
in vec3 vNormal;
in vec3 vUp;
in vec2 vUv;
in float vAge;
in float vIntensity;
in float vSeed;
in float vFade;

layout(location = 0) out vec4 color;

void main() {
  if (vFade < 0.01)
    discard;

  // Irregular fluted liquid fingers breaking cleanly into spray as age advances.
  float ang = vUv.x * 6.2831853;
  float jets = 0.48 + 0.28 * sin(ang * 7.0 + vSeed * 17.3) +
               0.16 * cos(ang * 13.0 - vSeed * 9.1) +
               0.08 * sin(ang * 23.0 + vSeed * 3.7);
  float rimCut = mix(0.94, 0.30, vAge) - (1.0 - jets) * (0.34 + 0.36 * vAge);
  float topMask = 1.0 - smoothstep(rimCut - 0.12, rimCut + 0.03, vUv.y);
  float baseMask = smoothstep(0.08, 0.32, vUv.y);
  float sheetBreak = smoothstep(0.20 + vAge * 0.55, 0.50 + vAge * 0.55,
                                jets * 0.72 + (1.0 - vUv.y) * 0.40);
  float env = smoothstep(0.0, 0.08, vAge) * (1.0 - smoothstep(0.42, 1.0, vAge));
  float mask = topMask * baseMask * sheetBreak * env;
  if (mask < 0.025)
    discard;

  vec3 up = normalize(vUp);
  vec3 view = normalize(-vRel);
  vec3 n = normalize(vNormal);
  float faceW = dot(n, view) < 0.0 ? 0.52 : 1.0;
  if (dot(n, view) < 0.0)
    n = -n;

  vec3 sunCol = sunColorAt(up, 0.0);
  float volShare = 0.0;
  float lit = dot(sunCol, vec3(1.0)) > 0.0
                  ? terrainShadow(vRel, up, up, 0.0, volShare)
                  : 0.0;
  ForestLight stand = forestSample(vRel, up);
  lit *= mix(1.0, stand.sunT, volShare);
  vec3 skyAmb = skyIrradiance(up, up, sun) * max(stand.skyT, 0.28);

  float fresnel = pow(1.0 - max(dot(n, view), 0.0), 2.8);
  vec3 skyRefl = skyReflection(reflect(-view, n), up, sun, 0.04);
  vec3 H = normalize(view + sun);
  float spec = pow(max(dot(n, H), 0.0), 72.0) * lit;
  float fwd = pow(max(dot(view, -sun), 0.0), 3.0);
  float rimBead = smoothstep(rimCut - 0.14, rimCut, vUv.y) * smoothstep(0.48, 0.85, jets);

  // Translucent dark-glass water sheet with sharp sky Fresnel & backlit rim beads (never milky!).
  vec3 darkWater = vec3(0.020, 0.048, 0.056) * max(skyAmb, vec3(0.14));
  vec3 sprayRim = vec3(0.84, 0.90, 0.94) * (skyAmb * 0.68 + sunCol * lit * (0.60 + 0.90 * fwd));
  vec3 sheetCol = mix(darkWater, skyRefl * 0.92, 0.26 + 0.74 * fresnel) +
                  sunCol * (0.24 * lit * (0.28 + 1.15 * fwd) + 2.10 * spec);
  vec3 col = mix(sheetCol, sprayRim, rimBead * 0.22 * faceW);
  float alpha = mask * faceW * (0.20 + 0.40 * fresnel + 0.16 * rimBead + 0.22 * min(1.0, spec)) *
                vIntensity * vFade;
  if (alpha < 0.015)
    discard;
  color = vec4(col, clamp(alpha, 0.0, 0.48));
}
)GLSL";

// ============================================================================
// GPU Renderer & Planetary Wiring Helper
// ============================================================================

class MicroDisturbanceRenderer {
  struct ParticleGpuInstance {
    V3 rel;
    float halfSize;
    V3 vel;
    float ageNorm;
    V3 upSpin;
    float angle;
    V3 color;
    float alpha;
    float kind;
    float surface;
    float seed;
    float param;
  };
  static_assert(sizeof(ParticleGpuInstance) == 80, "ParticleGpuInstance must be 80 bytes");

  struct CrownGpuInstance {
    V3 rel;
    float radius;
    V3 up;
    float height;
    float ageNorm;
    float intensity;
    float seed;
    float pad0;
  };
  static_assert(sizeof(CrownGpuInstance) == 48, "CrownGpuInstance must be 48 bytes");

  DisturbanceSim sim;
  std::unique_ptr<Program> particleProg;
  std::unique_ptr<Program> crownProg;

  GLuint emptyVao = 0;
  GLuint particleSsbo = 0;
  GLuint crownSsbo = 0;
  size_t particleCap = 0;
  size_t crownCap = 0;

  std::vector<ParticleGpuInstance> particleUpload;
  std::vector<CrownGpuInstance> crownUpload;

  uint32_t seenRunnerPaws = 0;
  float faunaStrideClock = 0.f;
  float demoRefreshKey = -1.f;
  uint32_t eventSeq = 1u;

  bool active = false;
  bool initialized = false;

  static Vec3f toVec3f(V3 v) { return {v.x, v.y, v.z}; }
  static Vec3d toVec3d(Axis a) { return {a.x, a.y, a.z}; }

  void ensureInit() {
    if (initialized)
      return;
    glCreateVertexArrays(1, &emptyVao);
    glCreateBuffers(1, &particleSsbo);
    glCreateBuffers(1, &crownSsbo);
    particleCap = kMaxParticles;
    crownCap = kMaxCrowns;
    glNamedBufferData(particleSsbo,
                      GLsizeiptr(particleCap * sizeof(ParticleGpuInstance)),
                      nullptr, GL_DYNAMIC_DRAW);
    glNamedBufferData(crownSsbo,
                      GLsizeiptr(crownCap * sizeof(CrownGpuInstance)),
                      nullptr, GL_DYNAMIC_DRAW);
    particleProg = std::make_unique<Program>(disturbanceParticleVertex.c_str(),
                                             disturbanceParticleFragment.c_str());
    crownProg = std::make_unique<Program>(disturbanceCrownVertex.c_str(),
                                          disturbanceCrownFragment.c_str());
    initialized = true;
  }

public:
  bool enabled = std::getenv("OUTCROP_NO_MICRO_DISTURBANCE") == nullptr;

  MicroDisturbanceRenderer() { sim.setEnabled(enabled); }
  MicroDisturbanceRenderer(const MicroDisturbanceRenderer &) = delete;
  ~MicroDisturbanceRenderer() {
    if (initialized) {
      GLuint bufs[]{particleSsbo, crownSsbo};
      glDeleteBuffers(2, bufs);
      glDeleteVertexArrays(1, &emptyVao);
    }
  }

  void clear() {
    sim.clear();
    particleUpload.clear();
    crownUpload.clear();
    active = false;
    demoRefreshKey = -1.f;
  }

  bool drawing() const {
    return active && (!particleUpload.empty() || !crownUpload.empty());
  }

  size_t activeParticleCount() const { return sim.activeParticleCount(); }
  size_t activeCrownCount() const { return sim.activeCrownCount(); }

  static SurfaceProbe probeSurfaceAt(Axis worldPos, const Geography &land,
                                     const std::function<float(Axis)> &groundFn,
                                     const std::function<float(Axis)> &waterFn,
                                     float snowpackM, float rainWetness,
                                     V3 sunDir, float &outGroundH,
                                     float &outWaterH, V3 &outUp) {
    const Axis pDir = normalized(worldPos);
    const V3 pDirF = pDir.render();
    outGroundH = groundFn(pDir);
    outWaterH = waterFn(pDir);

    V3 refA = std::abs(pDirF.z) < 0.9f ? V3{0.f, 0.f, 1.f} : V3{1.f, 0.f, 0.f};
    V3 e = unit(cross(refA, pDirF));
    V3 n0 = cross(pDirF, e);
    const double dAng = 0.12 / double(radius);
    const Axis dE = normalized(pDir + Axis{e.x * dAng, e.y * dAng, e.z * dAng});
    const Axis dN = normalized(pDir + Axis{n0.x * dAng, n0.y * dAng, n0.z * dAng});
    const float hE = groundFn(dE);
    const float hN = groundFn(dN);
    V3 surfN = unit(pDirF - e * ((hE - outGroundH) / 0.12f) -
                    n0 * ((hN - outGroundH) / 0.12f));
    if (dot(surfN, pDirF) < 0.f)
      surfN = surfN * -1.f;
    outUp = pDirF;

    const float waterClear = outGroundH - outWaterH;
    const float slope = std::clamp(1.f - dot(surfN, pDirF), 0.f, 1.f);
    const auto gs = land.groundSample(pDir, 0.25f);
    const float biomeClear =
        (waterClear < 0.f && waterClear > -3.5f) ? 0.04f : waterClear;

    SurfaceProbe probe{};
    probe.biome = micro_detail::classifyBiome(
        std::abs(pDirF.z), dot(pDirF, jungleRegion()),
        dot(pDirF, mountainRegion()), std::max(outGroundH, outWaterH),
        biomeClear, gs.zone.x, gs.zone.y, gs.zone.z, gs.cover.z, gs.cover.x,
        slope, snowpackM);
    probe.waterDepthM = outWaterH - outGroundH;
    probe.wetness = std::clamp(
        std::max({rainWetness, gs.trait.z,
                  waterClear < 0.25f ? smoothstep01(0.25f, -0.02f, waterClear) : 0.f}),
        0.f, 1.f);
    probe.slope = slope;
    probe.snowpackM = snowpackM;
    probe.elevationM = outGroundH;
    probe.sunExposure = std::clamp(dot(surfN, sunDir), 0.f, 1.f);
    return probe;
  }

  void emitContactAt(Axis worldPos, V3 velocity, ContactKind kind, float impulse,
                     const Geography &land,
                     const std::function<float(Axis)> &groundFn,
                     const std::function<float(Axis)> &waterFn,
                     float snowpackM, float rainWetness, V3 sunDir,
                     uint32_t seed = 0u) {
    if (!enabled)
      return;
    float gH = 0.f, wH = -10.f;
    V3 up{};
    const SurfaceProbe probe = probeSurfaceAt(
        worldPos, land, groundFn, waterFn, snowpackM, rainWetness, sunDir,
        gH, wH, up);
    const Axis dir = normalized(worldPos);
    const Axis snappedPos = dir * (double(radius) + double(gH));

    ContactEvent ev{};
    ev.worldPos = toVec3d(snappedPos);
    ev.velocity = toVec3f(velocity);
    ev.up = toVec3f(up);
    ev.surface = classifySurface(probe);
    ev.kind = kind;
    ev.impulse = impulse;
    ev.wetness = probe.wetness;
    ev.waterDepthM = probe.waterDepthM;
    ev.biomeWoodland = probe.biome.woodland;
    ev.biomeJungle = probe.biome.jungle;
    ev.biomeDesert = probe.biome.desert;
    ev.biomeHighlands = probe.biome.highlands;
    ev.seed = seed != 0u ? seed : mixHash32(0x61a2b3c5u ^ (++eventSeq * 0x9e3779b9u));
    sim.emitContact(ev);
  }

  void trackRunnerPaws(const cliff_flight::RunnerState &rs,
                       const std::function<Axis(V3)> &toWorldPoint,
                       const std::function<V3(V3)> &toWorldVec,
                       const Geography &land,
                       const std::function<float(Axis)> &groundFn,
                       const std::function<float(Axis)> &waterFn,
                       float snowpackM, float rainWetness, V3 sunDir) {
    if (!enabled)
      return;
    if (rs.pawEventCount < seenRunnerPaws)
      seenRunnerPaws = rs.pawEventCount;
    const V3 velW = toWorldVec(rs.velocity);
    for (const auto &pe : rs.pawEvents) {
      if (pe.seq > seenRunnerPaws && pe.seq <= rs.pawEventCount) {
        const Axis pawD = toWorldPoint(rs.limbs[pe.limb].worldGrip);
        const float imp = std::clamp(0.45f + 0.75f * pe.impulse, 0.35f, 1.8f);
        emitContactAt(pawD, velW, ContactKind::PawStrike, imp, land, groundFn,
                      waterFn, snowpackM, rainWetness, sunDir,
                      mixHash32(pe.seq * 0x9e3779b9u ^ uint32_t(pe.limb * 97)));
      }
    }
    seenRunnerPaws = rs.pawEventCount;
  }

  void trackFaunaStep(uint64_t actorId, Axis footPos, V3 velocity, float scale,
                      Axis eyeD, float dt, const Geography &land,
                      const std::function<float(Axis)> &groundFn,
                      const std::function<float(Axis)> &waterFn,
                      float snowpackM, float rainWetness, V3 sunDir) {
    if (!enabled || dt <= 0.f)
      return;
    const Axis rel = footPos - eyeD;
    const double d2 = inner(rel, rel);
    if (d2 > double(kFadeEndM) * double(kFadeEndM))
      return;
    const float speed = std::sqrt(std::max(0.f, dot(velocity, velocity)));
    if (speed < 0.75f)
      return;
    const float stridePeriod = std::clamp(0.58f / std::max(0.75f, speed * 0.42f), 0.16f, 0.55f);
    const float phaseOffset = float(mixHash32(uint32_t(actorId)) & 255u) / 255.f;
    const float t0 = faunaStrideClock / stridePeriod + phaseOffset;
    const float t1 = (faunaStrideClock + dt) / stridePeriod + phaseOffset;
    if (std::floor(t1) > std::floor(t0)) {
      const float imp = std::clamp(0.35f + 0.18f * speed * std::clamp(scale, 0.5f, 1.5f),
                                   0.30f, 1.15f);
      emitContactAt(footPos, velocity, ContactKind::FaunaStep, imp, land, groundFn,
                    waterFn, snowpackM, rainWetness, sunDir,
                    mixHash32(uint32_t(actorId) ^ uint32_t(std::floor(t1)) * 0x85ebca6bu));
    }
  }

  // Deterministic repeatable 3-step stride along the camera's visible ground/water
  // gaze intersection for headless `--micro-disturbance-demo` visual proofs.
  void seedDeterministicDemo(const RenderFrame &frame, double eyeClearanceM,
                             const Geography &land,
                             const std::function<float(Axis)> &groundFn,
                             const std::function<float(Axis)> &waterFn,
                             float snowpackM, float rainWetness, V3 windWorld) {
    if (!enabled || eyeClearanceM > kMaxEyeClearanceM)
      return;

    const Axis eyeDir = normalized(frame.eyeD);
    const V3 up = eyeDir.render();
    V3 fwdHoriz = frame.forward - up * dot(frame.forward, up);
    if (dot(fwdHoriz, fwdHoriz) < 1e-4f)
      fwdHoriz = frame.right;
    fwdHoriz = unit(fwdHoriz);
    const V3 rightHoriz = unit(cross(fwdHoriz, up));

    // Ray-march slightly below screen center to find the true visible ground/water
    // focal distance (works on both 0.30 m macro and sloped 1.55 m standing shots!).
    float centerRange = std::clamp(float(eyeClearanceM) * 2.2f, 0.72f, 3.8f);
    bool hitGround = false;
    const std::array<float, 3> biases =
        (eyeClearanceM > 0.85) ? std::array<float, 3>{0.28f, 0.18f, 0.36f}
                               : std::array<float, 3>{0.14f, 0.24f, 0.04f};
    for (float downBias : biases) {
      const V3 probeRay = unit(frame.forward - frame.up * downBias);
      for (int i = 1; i <= 60; ++i) {
        const float dM = 0.45f + float(i) * 0.16f;
        const Axis pt = frame.eyeD + Axis{probeRay.x * double(dM),
                                          probeRay.y * double(dM),
                                          probeRay.z * double(dM)};
        const Axis pDir = normalized(pt);
        const float ptAlt = float(std::sqrt(inner(pt, pt)) - double(radius));
        const float surfAlt = std::max(groundFn(pDir), waterFn(pDir));
        if (ptAlt <= surfAlt + 0.05f) {
          centerRange = std::clamp(dM, 0.68f, 5.2f);
          hitGround = true;
          break;
        }
      }
      if (hitGround)
        break;
    }

    sim.clear();

    struct DemoStep {
      float alongOffsetM;
      float sideM;
      float ageSec;
      float impulse;
      ContactKind kind;
      uint32_t seed;
    };
    const float strideSpan = std::clamp(centerRange * 0.24f, 0.16f, 0.52f);
    const std::array<DemoStep, 3> steps{{
        {-strideSpan, -0.18f, 0.24f, 0.88f, ContactKind::Footstep, 0x51a71001u},
        {0.0f, +0.16f, 0.11f, 0.98f, ContactKind::SprintStep, 0x51a71002u},
        {+strideSpan, -0.10f, 0.040f, 1.08f, ContactKind::Landing, 0x51a71003u},
    }};

    const V3 strideVel = fwdHoriz * 2.25f;
    const double invR = 1.0 / double(radius);

    auto findGroundOrShorePoint = [&](float alongM, float sideM, bool preferWater) -> Axis {
      auto dirAt = [&](float aM, float sM) -> Axis {
        const V3 delta = fwdHoriz * aM + rightHoriz * sM;
        return normalized(eyeDir + Axis{delta.x * invR, delta.y * invR, delta.z * invR});
      };
      Axis bestDir = dirAt(alongM, sideM);
      if (preferWater) {
        for (int k = 0; k <= 14; ++k) {
          const float sOff = sideM + (k % 2 == 0 ? 1.f : -1.f) * float((k + 1) / 2) * 0.12f;
          const Axis cand = dirAt(alongM, sOff);
          const float dW = waterFn(cand) - groundFn(cand);
          if (dW > 0.020f && dW < 0.32f) {
            bestDir = cand;
            break;
          }
        }
      }
      return bestDir * (double(radius) + double(groundFn(bestDir)));
    };

    constexpr int totalTicks = 15;
    constexpr float stepDt = 1.f / 60.f;
    std::array<bool, 3> fired{false, false, false};

    for (int tick = 0; tick <= totalTicks; ++tick) {
      const float elapsedFromStart = float(tick) * stepDt;
      const float remaining = float(totalTicks) * stepDt - elapsedFromStart;

      for (size_t si = 0; si < steps.size(); ++si) {
        if (!fired[si] && remaining <= steps[si].ageSec + 0.5f * stepDt) {
          fired[si] = true;
          const float alongM = std::max(0.56f, centerRange + steps[si].alongOffsetM);
          // Only step 2 seeks standing shallow water for a single crisp splash crown,
          // while step 1 lands near the waterline edge for expanding ripples & droplets.
          const bool preferWater = (si >= 1);
          const Axis pt = findGroundOrShorePoint(alongM, steps[si].sideM, preferWater);
          emitContactAt(pt, strideVel, steps[si].kind, steps[si].impulse, land,
                        groundFn, waterFn, snowpackM, rainWetness, frame.sun,
                        steps[si].seed);
          if (si == 1) {
            emitContactAt(pt, strideVel, ContactKind::BrushFlush, 0.85f, land,
                          groundFn, waterFn, snowpackM, rainWetness, frame.sun,
                          0x51a72099u);
          }
        }
      }

      if (tick < totalTicks) {
        const float eyeAlt = float(std::sqrt(inner(frame.eyeD, frame.eyeD)) - double(radius));
        const double waterClear = double(eyeAlt) - double(waterFn(eyeDir));
        sim.step(stepDt, toVec3d(frame.eyeD), toVec3f(windWorld), eyeClearanceM,
                 waterClear);
      }
    }
  }

  void prepare(const RenderFrame &frame, double eyeClearanceM, float dt,
               const Geography &land,
               const std::function<float(Axis)> &groundFn,
               const std::function<float(Axis)> &waterFn,
               const SeasonState &season, float rainWetness, V3 windWorld,
               bool demoMode = false) {
    active = false;
    particleUpload.clear();
    crownUpload.clear();

    sim.setEnabled(enabled);
    if (!enabled)
      return;

    const Axis eyeDir = normalized(frame.eyeD);
    const double eyeAlt = std::sqrt(inner(frame.eyeD, frame.eyeD)) - double(radius);
    const float eyeWaterH = waterFn(eyeDir);
    const double waterClearanceM = eyeAlt - double(eyeWaterH);

    if (eyeClearanceM > kMaxEyeClearanceM || waterClearanceM < -0.05) {
      if (sim.activeCount() > 0)
        sim.clear();
      return;
    }

    if (demoMode) {
      const float key = float(std::floor(frame.time * 10.0) * 0.1) +
                        frame.forward.x * 13.f + frame.forward.y * 7.f;
      if (sim.activeCount() == 0 || std::abs(key - demoRefreshKey) > 1e-3f) {
        seedDeterministicDemo(frame, eyeClearanceM, land, groundFn, waterFn,
                              season.climate.snowpackM, rainWetness, windWorld);
        demoRefreshKey = key;
      }
    } else if (dt > 0.f) {
      faunaStrideClock += std::min(dt, 0.05f);
      sim.step(dt, toVec3d(frame.eyeD), toVec3f(windWorld), eyeClearanceM,
               waterClearanceM);
    }

    if (sim.activeCount() == 0)
      return;

    const float maxDist2 = (kFadeEndM + 0.5f) * (kFadeEndM + 0.5f);

    for (const auto &p : sim.particles()) {
      if (!p.alive)
        continue;
      const Axis wPos{p.worldPos.x, p.worldPos.y, p.worldPos.z};
      const V3 rel = (wPos - frame.eyeD).render();
      const float d2 = dot(rel, rel);
      if (d2 > maxDist2 || d2 < 0.0008f)
        continue;
      if (dot(rel, frame.forward) < -0.65f)
        continue;

      const float ageNorm = std::clamp(p.age / std::max(1e-4f, p.lifetime), 0.f, 1.f);
      const float growCurve =
          (p.kind == ParticleKind::SplashRipple)
              ? std::pow(ageNorm, 0.65f)
              : (p.kind == ParticleKind::PlumeWisp ? std::pow(ageNorm, 0.55f) : ageNorm);
      const float size = p.sizeStart + (p.sizeEnd - p.sizeStart) * growCurve;

      float alphaEnv = 1.f;
      if (p.kind == ParticleKind::PlumeWisp) {
        alphaEnv = smoothstep01(0.f, 0.14f, ageNorm) *
                   (1.f - smoothstep01(0.32f, 1.f, ageNorm));
      } else if (p.kind == ParticleKind::SplashRipple) {
        alphaEnv = smoothstep01(0.f, 0.06f, ageNorm) *
                   (1.f - smoothstep01(0.22f, 1.f, ageNorm));
      } else if (p.kind == ParticleKind::SporeMote) {
        alphaEnv = smoothstep01(0.f, 0.16f, ageNorm) *
                   (1.f - smoothstep01(0.55f, 1.f, ageNorm));
      } else {
        alphaEnv = smoothstep01(0.f, 0.05f, ageNorm) *
                   (1.f - smoothstep01(0.70f, 1.f, ageNorm));
      }

      const float alpha = p.baseAlpha * alphaEnv;
      if (alpha < 0.005f)
        continue;

      const V3 upOrSpin = (p.kind == ParticleKind::TumblingLeaf)
                              ? V3{p.spinAxis.x, p.spinAxis.y, p.spinAxis.z}
                              : V3{p.up.x, p.up.y, p.up.z};

      particleUpload.push_back({
          rel,
          size,
          {p.vel.x, p.vel.y, p.vel.z},
          ageNorm,
          upOrSpin,
          p.angle,
          {p.color.x, p.color.y, p.color.z},
          alpha,
          float(p.kind),
          float(p.surface),
          p.seed,
          p.materialParam,
      });
    }

    for (const auto &c : sim.crowns()) {
      if (!c.alive)
        continue;
      const Axis wPos{c.worldPos.x, c.worldPos.y, c.worldPos.z};
      const V3 rel = (wPos - frame.eyeD).render();
      const float d2 = dot(rel, rel);
      if (d2 > maxDist2 || d2 < 0.001f)
        continue;
      if (dot(rel, frame.forward) < -0.5f)
        continue;

      const float ageNorm = std::clamp(c.age / std::max(1e-4f, c.lifetime), 0.f, 1.f);
      const float r = c.baseRadius + (c.endRadius - c.baseRadius) * std::pow(ageNorm, 0.62f);
      const float hEnv = std::sin(std::pow(ageNorm, 0.65f) * kPi);
      const float h = c.peakHeight * std::max(0.01f, hEnv);

      crownUpload.push_back({
          rel,
          r,
          {c.up.x, c.up.y, c.up.z},
          h,
          ageNorm,
          c.intensity,
          c.seed,
          0.f,
      });
    }

    if (particleUpload.empty() && crownUpload.empty())
      return;

    ensureInit();

    if (!particleUpload.empty()) {
      if (particleUpload.size() > particleCap) {
        particleCap = std::max<size_t>(particleUpload.size() + 64u, particleCap * 2u);
        glNamedBufferData(particleSsbo,
                          GLsizeiptr(particleCap * sizeof(ParticleGpuInstance)),
                          nullptr, GL_DYNAMIC_DRAW);
      }
      glNamedBufferSubData(particleSsbo, 0,
                           GLsizeiptr(particleUpload.size() * sizeof(ParticleGpuInstance)),
                           particleUpload.data());
    }

    if (!crownUpload.empty()) {
      if (crownUpload.size() > crownCap) {
        crownCap = std::max<size_t>(crownUpload.size() + 16u, crownCap * 2u);
        glNamedBufferData(crownSsbo,
                          GLsizeiptr(crownCap * sizeof(CrownGpuInstance)),
                          nullptr, GL_DYNAMIC_DRAW);
      }
      glNamedBufferSubData(crownSsbo, 0,
                           GLsizeiptr(crownUpload.size() * sizeof(CrownGpuInstance)),
                           crownUpload.data());
    }

    active = true;
  }

  void draw(const RenderFrame &frame, const SurfaceLighting &light) const {
    if (!drawing())
      return;
    const Matrix proj = sceneProjection(frame);
    gbuffer::drawTargets(false);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(sceneDepthFunc(frame));
    glDepthMask(GL_FALSE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glDisable(GL_CULL_FACE);

    const V3 radialUp = normalized(frame.eyeD).render();

    if (!particleUpload.empty()) {
      particleProg->use();
      light.apply(*particleProg, 0);
      particleProg->set("projection", proj);
      particleProg->set("forwardDir", frame.forward);
      particleProg->set("rightDir", frame.right);
      particleProg->set("upDir", frame.up);
      particleProg->set("radialUp", radialUp);
      particleProg->set("fadeRange", kFadeStartM, kFadeEndM);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, particleSsbo);
      glBindVertexArray(emptyVao);
      glDrawArraysInstanced(GL_TRIANGLES, 0, 6, GLsizei(particleUpload.size()));
      glBindVertexArray(0);
    }

    if (!crownUpload.empty()) {
      crownProg->use();
      light.apply(*crownProg, 0);
      crownProg->set("projection", proj);
      crownProg->set("forwardDir", frame.forward);
      crownProg->set("rightDir", frame.right);
      crownProg->set("upDir", frame.up);
      crownProg->set("fadeRange", kFadeStartM, kFadeEndM);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, crownSsbo);
      glBindVertexArray(emptyVao);
      glDrawArraysInstanced(GL_TRIANGLES, 0, 16 * 6, GLsizei(crownUpload.size()));
      glBindVertexArray(0);
    }

    glDisable(GL_BLEND);
    glDepthMask(GL_TRUE);
  }
};

#endif // PLANET_MICRO_DISTURBANCE_CPU_ONLY
} // namespace planet::micro_disturbance
