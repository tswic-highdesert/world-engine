#pragma once
#include "planet_dust.hpp"
#include "planet_frame.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace planet::extreme_weather {

enum class Kind : int { None = 0, Lightning = 1, Blizzard = 2, Sandstorm = 3 };

inline constexpr double kSpeedOfSoundMps = 343.0;
inline constexpr double kFlashDecaySec = 0.18;
inline constexpr float kDesertShelterThreshold = 0.35f;

inline Kind parseKind(std::string_view name) {
  if (name.empty() || name == "none" || name == "clear" || name == "off")
    return Kind::None;
  if (name == "lightning" || name == "supercell" || name == "storm")
    return Kind::Lightning;
  if (name == "blizzard" || name == "snow" || name == "whiteout")
    return Kind::Blizzard;
  if (name == "sandstorm" || name == "haboob" || name == "dust")
    return Kind::Sandstorm;
  throw std::runtime_error(
      "Unknown weather event (expected lightning|blizzard|sandstorm|none): " +
      std::string(name));
}

inline const char *kindName(Kind kind) noexcept {
  switch (kind) {
  case Kind::None:
    return "none";
  case Kind::Lightning:
    return "lightning";
  case Kind::Blizzard:
    return "blizzard";
  case Kind::Sandstorm:
    return "sandstorm";
  }
  return "none";
}

struct Config {
  Kind kind = Kind::None;
  float intensity = 0.f; // [0, 1]; 0 => strictly inert
  uint32_t seed = 0x5702a1u;

  bool active() const noexcept {
    return kind != Kind::None && std::isfinite(intensity) && intensity > 0.f;
  }
  float clampedIntensity() const noexcept {
    return active() ? std::clamp(intensity, 0.f, 1.f) : 0.f;
  }
};

// Audio snapshot passed from the weather simulation into FaunaAudioCue/WindAudio.
// All fields default to zero so inactive extreme weather changes nothing.
struct AudioCue {
  int kind = 0;
  float intensity = 0.f;
  uint32_t thunderSeq = 0;
  float thunderDistanceM = 0.f;
  float thunderPan = 0.f;
  float thunderGain = 0.f;
  float alpineWindMod = 0.f;
  float sandScourMod = 0.f;
};

// Pure deterministic physical & scaling helpers.
inline double thunderDelaySeconds(double distanceM) noexcept {
  return std::max(0.0, distanceM) / kSpeedOfSoundMps;
}

inline float windMultiplier(const Config &cfg) noexcept {
  const float I = cfg.clampedIntensity();
  if (I <= 0.f)
    return 1.f;
  switch (cfg.kind) {
  case Kind::Lightning:
    return 1.f + 1.15f * I;
  case Kind::Blizzard:
    return 1.f + 1.85f * I;
  case Kind::Sandstorm:
    return 1.f + 1.60f * I;
  case Kind::None:
    return 1.f;
  }
  return 1.f;
}

inline float rainBoost(const Config &cfg) noexcept {
  const float I = cfg.clampedIntensity();
  return cfg.kind == Kind::Lightning ? 0.85f * I : 0.f;
}

inline float blizzardExtinctionPerKm(const Config &cfg) noexcept {
  const float I = cfg.clampedIntensity();
  if (cfg.kind != Kind::Blizzard || I <= 0.f)
    return 0.f;
  return 0.22f * I + 0.72f * I * I;
}

inline float sandstormExtinctionPerKm(const Config &cfg) noexcept {
  const float I = cfg.clampedIntensity();
  if (cfg.kind != Kind::Sandstorm || I <= 0.f)
    return 0.f;
  return 0.18f * I + 0.65f * I * I;
}

inline float lightningHazeExtinctionPerKm(const Config &cfg) noexcept {
  const float I = cfg.clampedIntensity();
  if (cfg.kind != Kind::Lightning || I <= 0.f)
    return 0.f;
  return 0.12f * I + 0.28f * I * I;
}

// Meteorological optical range (KOSCHMIEDER ~ 3.0 / sigma_km * 1000 m).
inline float visibilityRangeM(const Config &cfg) noexcept {
  const float sigma = blizzardExtinctionPerKm(cfg) +
                      sandstormExtinctionPerKm(cfg) +
                      lightningHazeExtinctionPerKm(cfg);
  if (sigma <= 1e-6f)
    return 1.e6f;
  return std::clamp(3000.f / sigma, 120.f, 1.e6f);
}

inline float desertWildlifeShelterDrive(const Config &cfg,
                                        float localNaturalDust = 0.f) noexcept {
  const float natural = std::clamp(localNaturalDust, 0.f, 1.f);
  if (cfg.kind == Kind::Sandstorm && cfg.active())
    return std::clamp(std::max(natural, cfg.clampedIntensity()), 0.f, 1.f);
  return natural;
}

inline bool shouldDesertWildlifeShelter(const Config &cfg,
                                        float localNaturalDust = 0.f) noexcept {
  return desertWildlifeShelterDrive(cfg, localNaturalDust) >=
         kDesertShelterThreshold;
}

// Multi-stroke lightning flash curve: fast stepped-leader rise, ~0.18 s
// characteristic exponential decay, plus brief dart-leader re-strike flicker.
inline float flashEnvelope(double ageSec) noexcept {
  if (!std::isfinite(ageSec) || ageSec < 0.0 || ageSec > 1.35)
    return 0.f;
  const double rise = 1.0 - std::exp(-ageSec / 0.008);
  const double mainDecay = std::exp(-ageSec / kFlashDecaySec);
  const double restrike =
      0.38 * std::exp(-std::pow((ageSec - 0.088) / 0.020, 2.0));
  const double afterglow =
      0.12 * std::exp(-std::pow((ageSec - 0.24) / 0.11, 2.0));
  return float(std::clamp(rise * (mainDecay + restrike + afterglow), 0.0, 1.25));
}

// Deterministic PCG-style hash for zero repeating patterns.
inline uint32_t hashU32(uint32_t x) noexcept {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  return x ^ (x >> 16u);
}

inline float randUnit(uint32_t &state) noexcept {
  state = hashU32(state + 0x9e3779b9u);
  return float(state >> 8u) * (1.f / 16777216.f);
}

inline float randSigned(uint32_t &state) noexcept {
  return 2.f * randUnit(state) - 1.f;
}

// GPU-ready 48-byte std430 lightning segment (3 x vec4).
struct BoltSegment {
  float ax = 0.f, ay = 0.f, az = 0.f, radiusA = 1.f;
  float bx = 0.f, by = 0.f, bz = 0.f, radiusB = 1.f;
  float brightness = 1.f, orderNorm = 0.f, along = 0.f, seedHash = 0.f;
};
static_assert(sizeof(BoltSegment) == 48);

struct BoltGeometry {
  std::vector<BoltSegment> segments; // World-space offsets relative to origin
  Axis origin{};
  Axis cloudRoot{};
  Axis groundHit{};
  int maxOrder = 0;
  bool intracloud = false;
  uint32_t seed = 0;
};

namespace detail {
inline void buildBasis(Axis dir, Axis upHint, Axis &u, Axis &v) noexcept {
  Axis ref = std::abs(inner(dir, upHint)) < 0.92 ? upHint
                                                 : Axis{1.0, 0.0, 0.0};
  if (std::abs(inner(dir, ref)) > 0.96)
    ref = Axis{0.0, 1.0, 0.0};
  u = normalized(wedge(dir, ref));
  v = normalized(wedge(dir, u));
}

inline double lengthA(Axis a) noexcept {
  return std::sqrt(inner(a, a));
}

inline void subdividePath(Axis a, Axis b, Axis upHint, int depth,
                          double jitterRatio, uint32_t &rng,
                          std::vector<Axis> &outPoints) {
  if (depth <= 0) {
    outPoints.push_back(b);
    return;
  }
  Axis span = b - a;
  const double len = lengthA(span);
  if (len < 1.e-3) {
    outPoints.push_back(b);
    return;
  }
  Axis dir = span * (1.0 / len);
  Axis u{}, v{};
  buildBasis(dir, upHint, u, v);
  // Tortuous dielectric-breakdown displacement: non-periodic azimuth with
  // sharp stepped-leader dogleg kinks and fine high-order plasma crackle.
  const double angle = double(randUnit(rng)) * 6.283185307179586;
  const double r0 = double(randUnit(rng));
  const double kink = (r0 > 0.78) ? (1.15 + 0.55 * double(randUnit(rng))) : 1.0;
  const double mag = (0.24 + 0.76 * std::pow(r0, 0.58)) * jitterRatio * kink * len;
  const double alongShift = double(randSigned(rng)) * 0.16 * len;
  Axis mid = (a + b) * 0.5 + dir * alongShift +
             (u * std::cos(angle) + v * std::sin(angle)) * mag;
  subdividePath(a, mid, upHint, depth - 1, jitterRatio * 0.89, rng, outPoints);
  subdividePath(mid, b, upHint, depth - 1, jitterRatio * 0.89, rng, outPoints);
}
} // namespace detail

// Generates a jagged branching lightning bolt with 2-3 recursive branch orders.
// All segment coordinates are stored relative to `origin = startWorld` in metres
// so downstream conversion to eye-relative metres keeps full double precision.
inline BoltGeometry buildLightningBolt(Axis startWorld, Axis endWorld,
                                       Axis upDir, uint32_t seed,
                                       int maxOrder = 3,
                                       bool intracloud = false) {
  BoltGeometry geom;
  geom.origin = startWorld;
  geom.cloudRoot = startWorld;
  geom.groundHit = endWorld;
  geom.intracloud = intracloud;
  geom.seed = seed;
  maxOrder = std::clamp(maxOrder, 1, 3);
  uint32_t rng = hashU32(seed ^ (intracloud ? 0x2c1b3c6du : 0x517cc1b7u));

  struct BranchTask {
    Axis startRel;
    Axis endRel;
    int order;
    float baseRadius;
    float tipRadius;
    float brightness;
    int subdivDepth;
  };

  const Axis totalRel = endWorld - startWorld;
  const double totalLen = std::max(50.0, detail::lengthA(totalRel));
  const Axis downDir = normalized(totalRel);

  std::vector<BranchTask> queue;
  queue.reserve(140);
  // Razor-sharp incandescent return-stroke trunk with natural taper.
  queue.push_back({Axis{0.0, 0.0, 0.0}, totalRel, 0,
                   intracloud ? 0.42f : 0.54f, intracloud ? 0.11f : 0.24f,
                   intracloud ? 0.54f : 1.0f, intracloud ? 6 : 7});

  std::vector<Axis> pts;
  pts.reserve(160);

  for (size_t qi = 0; qi < queue.size(); ++qi) {
    const BranchTask task = queue[qi];
    geom.maxOrder = std::max(geom.maxOrder, task.order);
    pts.clear();
    pts.push_back(task.startRel);
    const double jitter = task.order == 0 ? 0.23 : (task.order == 1 ? 0.26 : 0.30);
    detail::subdividePath(task.startRel, task.endRel, upDir, task.subdivDepth,
                          jitter, rng, pts);

    const size_t segCount = pts.size() > 1 ? pts.size() - 1 : 0;
    for (size_t s = 0; s < segCount; ++s) {
      const float t0 = float(s) / float(segCount);
      const float t1 = float(s + 1) / float(segCount);
      // Concave radius taper: crisp slender plasma filament toward branch tips.
      const float r0 = task.baseRadius + (task.tipRadius - task.baseRadius) * std::pow(t0, 0.85f);
      const float r1 = task.baseRadius + (task.tipRadius - task.baseRadius) * std::pow(t1, 0.85f);
      // Keep main return stroke white-hot end-to-end (soft cloud entry at very top);
      // taper leader forks organically to delicate faint tips.
      float tipFade = 1.0f;
      if (task.order == 0) {
        const float cloudEntry = intracloud
            ? (std::clamp(t0 / 0.14f, 0.25f, 1.0f) * (1.0f - 0.65f * t0 * t0))
            : (std::clamp(t0 / 0.07f, 0.35f, 1.0f) * (1.0f - 0.06f * t0));
        tipFade = cloudEntry;
      } else {
        tipFade = std::pow(std::max(0.05f, 1.0f - 0.82f * t0), 1.25f);
      }
      BoltSegment seg;
      seg.ax = float(pts[s].x);
      seg.ay = float(pts[s].y);
      seg.az = float(pts[s].z);
      seg.radiusA = r0;
      seg.bx = float(pts[s + 1].x);
      seg.by = float(pts[s + 1].y);
      seg.bz = float(pts[s + 1].z);
      seg.radiusB = r1;
      seg.brightness = task.brightness * tipFade;
      seg.orderNorm = float(task.order) / 3.f;
      seg.along = 0.5f * (t0 + t1);
      seg.seedHash = randUnit(rng);
      geom.segments.push_back(seg);
    }

    if (task.order < maxOrder && segCount >= 4 && queue.size() < 128) {
      const int childOrder = task.order + 1;
      const int branchCount =
          task.order == 0 ? (intracloud ? 4 : 6)
                          : (task.order == 1 ? 2 : 2);
      Axis branchDir = normalized(task.endRel - task.startRel);
      Axis u{}, v{};
      detail::buildBasis(branchDir, upDir, u, v);
      const double parentLen = detail::lengthA(task.endRel - task.startRel);

      for (int b = 0; b < branchCount; ++b) {
        // Space forks organically along the parent without uniform intervals.
        const double fracMin = task.order == 0 ? 0.08 : 0.16;
        const double fracMax = task.order == 0 ? 0.82 : 0.78;
        const double baseFrac =
            fracMin + (fracMax - fracMin) *
                          (double(b) + 0.20 + 0.62 * double(randUnit(rng))) /
                          double(branchCount);
        const size_t idx =
            std::clamp<size_t>(size_t(baseFrac * double(segCount)), 1,
                               segCount - 1);
        const Axis forkStart = pts[idx];
        // Golden-angle azimuth + jitter spreads branches cleanly across sky silhouette.
        const double az = double(b) * 2.399963229728653 +
                          double(randSigned(rng)) * 0.52 +
                          double(task.order) * 1.17;
        const double spread = (task.order == 0 ? 0.44 : 0.56) +
                              0.34 * double(randUnit(rng));
        Axis outward = u * std::cos(az) + v * std::sin(az);
        // One prominent upper-mid fork reaches deeply downward like a real stepped leader.
        const bool majorFork = (!intracloud && task.order == 0 && b == 2);
        Axis childDir =
            normalized(branchDir * (majorFork ? 0.74 : (0.72 - 0.12 * double(childOrder))) +
                       outward * (majorFork ? spread * 0.78 : spread) +
                       downDir * (intracloud ? 0.06 : (majorFork ? 0.36 : 0.28)));
        const double lenScale = majorFork
            ? (0.48 + 0.14 * double(randUnit(rng)))
            : (task.order == 0 ? (0.24 + 0.24 * (1.0 - baseFrac))
                               : (0.36 + 0.24 * double(randUnit(rng))));
        const double childLen =
            std::clamp(parentLen * lenScale, 20.0, totalLen * 0.58);
        const float childR0 = task.baseRadius *
                              (majorFork ? 0.50f : (task.order == 0 ? 0.38f : 0.48f)) *
                              (1.0f - 0.20f * float(baseFrac));
        const float childR1 = std::max(0.035f, childR0 * 0.22f);
        const float childBright =
            task.brightness * (majorFork ? 0.62f
                               : childOrder == 1 ? 0.44f
                               : childOrder == 2 ? 0.42f
                                                 : 0.36f);
        const int childDepth = majorFork ? 5 : (childOrder == 1 ? 4 : (childOrder == 2 ? 3 : 2));
        queue.push_back({forkStart, forkStart + childDir * childLen, childOrder,
                         childR0, childR1, childBright, childDepth});
      }
    }
  }

  return geom;
}

struct PendingThunder {
  uint64_t strikeIndex = 0;
  double strikeTime = 0.0;
  double arrivalTime = 0.0;
  double distanceM = 0.0;
  float pan = 0.f;
  float gain = 0.f;
  uint32_t seed = 0;
};

struct FrameState {
  Config config{};
  float flashStrength = 0.f;
  float icFlashStrength = 0.f;
  V3 flashCloudKm{};
  V3 flashGroundKm{};
  double activeStrikeDistanceM = 0.0;
  double activeStrikeAgeSec = 0.0;
  uint64_t activeStrikeIndex = 0;
  bool hasBolt = false;
  std::vector<BoltSegment> eyeRelSegments;
  DustFront localHaboob{};
  bool hasLocalHaboob = false;
  AudioCue audio{};
};

// Stateful extreme-weather controller (one instance owned by PlanetScene/Weather).
// Strictly deterministic from (config, time, eye, forward, ground).
class Controller {
  Config config_{};
  bool epochAnchored_ = false;
  double epochTime_ = 0.0;
  double lastLocalTime_ = -1.0;

  bool boltCached_ = false;
  uint64_t cachedStrikeIndex_ = UINT64_MAX;
  uint32_t cachedSeed_ = 0;
  BoltGeometry cachedCgBolt_{};
  BoltGeometry cachedIcBolt_{};
  double cachedStrikeTime_ = 0.0;
  double cachedDistanceM_ = 0.0;
  float cachedPan_ = 0.f;

  bool haboobAnchored_ = false;
  Axis haboobAnchorEye_{};
  Axis haboobAnchorDir_{};
  Axis haboobWind_{};

  uint64_t lastScheduledStrike_ = UINT64_MAX;
  uint32_t thunderSeq_ = 0;
  std::deque<PendingThunder> thunderQueue_;
  FrameState lastFrame_{};

public:
  void configure(const Config &cfg) {
    if (cfg.kind != config_.kind || cfg.seed != config_.seed ||
        cfg.active() != config_.active()) {
      reset();
    }
    config_ = cfg;
    if (!config_.active()) {
      lastFrame_ = {};
      lastFrame_.config = config_;
    }
  }

  const Config &config() const noexcept { return config_; }
  bool active() const noexcept { return config_.active(); }
  const FrameState &lastFrame() const noexcept { return lastFrame_; }
  const std::deque<PendingThunder> &pendingThunder() const noexcept {
    return thunderQueue_;
  }

  void reset() {
    epochAnchored_ = false;
    epochTime_ = 0.0;
    lastLocalTime_ = -1.0;
    boltCached_ = false;
    cachedStrikeIndex_ = UINT64_MAX;
    cachedCgBolt_ = {};
    cachedIcBolt_ = {};
    haboobAnchored_ = false;
    lastScheduledStrike_ = UINT64_MAX;
    thunderQueue_.clear();
    lastFrame_ = {};
    lastFrame_.config = config_;
  }

  // Deterministic strike period and firing time for strike index `k`.
  static double strikePeriod(float intensity) noexcept {
    const float I = std::clamp(intensity, 0.f, 1.f);
    return 5.4 - 2.6 * double(I); // 5.4 s at low intensity -> 2.8 s at 1.0
  }

  static double strikeTimeFor(uint64_t strikeIndex, float intensity,
                              uint32_t baseSeed) noexcept {
    const double period = strikePeriod(intensity);
    if (strikeIndex == 0)
      return -0.022; // Peak flash at localTime == 0 for crisp initial captures.
    uint32_t rng = hashU32(baseSeed ^ uint32_t(strikeIndex * 2654435761u));
    const double jitter = (double(randUnit(rng)) - 0.5) * 0.34 * period;
    return double(strikeIndex) * period - 0.022 + jitter;
  }

  // Evaluate local Haboob front anchored upwind of the view so the towering
  // billowing ochre-amber wall sweeps behind foreground canyon walls & mesas
  // without burying the observer inside the opaque dust head.
  static DustFront buildLocalHaboob(Axis anchorEyeDir, Axis anchorFwdFlat,
                                    double localTime, float intensity,
                                    uint32_t seed) {
    Axis up = normalized(anchorEyeDir);
    Axis right = normalized(wedge(anchorFwdFlat, up));
    // Angle wind gently obliquely (~14 deg) across the canyon corridor so the
    // convective wall fills the entire vista and advances toward the observer.
    uint32_t rng = hashU32(seed ^ 0x6d2b79f5u);
    const double yaw = (randSigned(rng) * 0.06) + 0.22;
    Axis windDir = normalized(anchorFwdFlat * (-std::cos(yaw)) +
                              right * std::sin(yaw));
    // dustFieldGLSL places the leading turbulent front face ~4.4..7.2 km ahead
    // of `center`. Anchoring `center` ~9.0..10.2 km upwind keeps foreground
    // dunes/canyon crystal-clear while the sculpted billowing wall towers right
    // behind the canyon cliffs and advances steadily toward the eye at ~18 m/s.
    const double baseLeadM = 10400.0 - 1100.0 * double(intensity);
    const double advanceM = std::fmod(std::max(0.0, localTime) * 18.0, 2600.0);
    const double distM = std::max(6400.0, baseLeadM - advanceM);
    const double angle = distM / double(radius);
    Axis center = normalized(up * std::cos(angle) - windDir * std::sin(angle));
    Axis tangentWind =
        normalized(windDir - center * inner(windDir, center));
    return {center.render(), tangentWind.render(),
            std::clamp(intensity, 0.f, 1.f)};
  }

  // Advance simulation for this frame.
  // `floorAt` returns terrain/seabed elevation in metres for a unit sphere dir.
  const FrameState &update(
      double time, Axis eyeD, V3 forward, V3 right,
      const std::function<double(V3)> &floorAt = {}) {
    lastFrame_ = {};
    lastFrame_.config = config_;
    if (!config_.active())
      return lastFrame_;

    const float I = config_.clampedIntensity();
    if (!epochAnchored_ || time < epochTime_ - 1.0) {
      epochAnchored_ = true;
      epochTime_ = time;
      lastLocalTime_ = -1.0;
      boltCached_ = false;
      haboobAnchored_ = false;
      lastScheduledStrike_ = UINT64_MAX;
      thunderQueue_.clear();
    }
    const double localTime = std::max(0.0, time - epochTime_);
    const Axis up = normalized(eyeD);
    const Axis fwdA = axis(forward);
    Axis fwdFlat = fwdA - up * inner(fwdA, up);
    if (detail::lengthA(fwdFlat) < 1.e-4) {
      Axis ref = std::abs(up.z) < 0.9 ? Axis{0.0, 0.0, 1.0}
                                      : Axis{1.0, 0.0, 0.0};
      fwdFlat = wedge(ref, up);
    }
    fwdFlat = normalized(fwdFlat);
    const Axis rightFlat = normalized(wedge(fwdFlat, up));

    lastFrame_.audio.kind = int(config_.kind);
    lastFrame_.audio.intensity = I;
    lastFrame_.audio.thunderSeq = thunderSeq_;

    if (config_.kind == Kind::Blizzard) {
      lastFrame_.audio.alpineWindMod = I;
    } else if (config_.kind == Kind::Sandstorm) {
      lastFrame_.audio.sandScourMod = I;
      if (!haboobAnchored_ ||
          inner(up, haboobAnchorEye_) < 0.99999) {
        haboobAnchored_ = true;
        haboobAnchorEye_ = up;
        haboobAnchorDir_ = fwdFlat;
      }
      lastFrame_.localHaboob = buildLocalHaboob(
          haboobAnchorEye_, haboobAnchorDir_, localTime, I, config_.seed);
      lastFrame_.hasLocalHaboob = true;
    } else if (config_.kind == Kind::Lightning) {
      const double period = strikePeriod(I);
      uint64_t approxIdx =
          uint64_t(std::max(0.0, std::floor((localTime + 0.022) / period)));
      while (strikeTimeFor(approxIdx + 1, I, config_.seed) <= localTime)
        ++approxIdx;
      while (approxIdx > 0 &&
             strikeTimeFor(approxIdx, I, config_.seed) > localTime)
        --approxIdx;

      const double strikeTime = strikeTimeFor(approxIdx, I, config_.seed);
      const double age = localTime - strikeTime;

      if (!boltCached_ || cachedStrikeIndex_ != approxIdx ||
          cachedSeed_ != config_.seed) {
        uint32_t rng = hashU32(config_.seed ^
                               uint32_t((approxIdx + 1u) * 0x9e3779b1u));
        const double eyeAlt = detail::lengthA(eyeD) - double(radius);
        const bool lowSeaView = eyeAlt < 85.0;
        // Place hero strike #0 slightly right-of-center for dramatic framing;
        // subsequent strikes scatter organically across the view cone.
        const double distM = approxIdx == 0
            ? (lowSeaView ? 1240.0 : 1380.0)
            : (840.0 + 1150.0 * double(randUnit(rng)));
        const double lateralFrac =
            approxIdx == 0 ? (lowSeaView ? 0.12 : 0.15)
                           : (double(randSigned(rng)) * 0.42);
        const Axis horizOffset =
            fwdFlat * distM + rightFlat * (distM * lateralFrac);
        const Axis hitDir = normalized(eyeD + horizOffset);
        double groundAlt = 0.0;
        if (floorAt)
          groundAlt = std::max(0.0, floorAt(hitDir.render()));
        // Cloud base rises into the upper third of the frame so the brooding
        // dark storm anvil and full branching trunk both read clearly (also
        // adapts cleanly for low sea-level views like ocean-boat-storm).
        double cloudBaseAlt =
            std::max(groundAlt + 780.0, eyeAlt + 640.0) +
            140.0 * double(randUnit(rng));
        if (lowSeaView) {
          // For low sea-level views (e.g. ocean-boat-storm pitching over swells),
          // anchor the cloud belly cleanly inside the upper third of the camera's
          // vertical frustum so the anvil glow and full branching bolt frame heroically.
          const double pitchSine = inner(fwdA, up);
          const double targetTopElev = std::clamp(pitchSine + 0.19, 0.11, 0.28);
          cloudBaseAlt = std::max(groundAlt + 135.0,
                                  eyeAlt + distM * targetTopElev);
        }
        const double topShiftFwd = double(randSigned(rng)) * 110.0;
        const double topShiftRight =
            approxIdx == 0 ? -85.0 : (double(randSigned(rng)) * 210.0);
        const Axis rootDir = normalized(
            hitDir * double(radius) + fwdFlat * topShiftFwd +
            rightFlat * topShiftRight);
        const Axis cloudRoot = rootDir * (double(radius) + cloudBaseAlt);
        const Axis groundHit = hitDir * (double(radius) + groundAlt);

        const uint32_t boltSeed =
            hashU32(config_.seed + uint32_t(approxIdx * 747796405u + 2891336453u));
        cachedCgBolt_ = buildLightningBolt(cloudRoot, groundHit, hitDir,
                                           boltSeed, 3, false);

        // Secondary intracloud anvil crawler branching seamlessly out of the
        // upper CG discharge root across the dark storm cloud belly.
        const double icSpan = (lowSeaView ? 420.0 : 620.0) +
                              280.0 * double(randUnit(rng));
        const double icSide = (approxIdx % 2 == 0) ? -1.0 : 1.0;
        Axis icStart = cloudRoot;
        if (cachedCgBolt_.segments.size() > 14) {
          const auto &anchorSeg = cachedCgBolt_.segments[10];
          icStart = cloudRoot + Axis{double(anchorSeg.ax), double(anchorSeg.ay),
                                     double(anchorSeg.az)};
        }
        const double icDrop = lowSeaView ? 65.0 : 115.0;
        const Axis icEnd =
            normalized(rootDir * double(radius) +
                       rightFlat * (icSide * icSpan) +
                       fwdFlat * (85.0 * double(randSigned(rng)))) *
            (double(radius) + cloudBaseAlt - icDrop);
        cachedIcBolt_ = buildLightningBolt(icStart, icEnd, hitDir,
                                           boltSeed ^ 0xa5a55a5au, 2, true);

        const Axis midBolt = (cloudRoot + groundHit) * 0.5;
        const Axis toStrike = midBolt - eyeD;
        cachedDistanceM_ = std::max(50.0, detail::lengthA(toStrike));
        cachedPan_ = float(std::clamp(
            inner(toStrike, axis(right)) / cachedDistanceM_, -1.0, 1.0));
        cachedStrikeIndex_ = approxIdx;
        cachedSeed_ = config_.seed;
        cachedStrikeTime_ = strikeTime;
        boltCached_ = true;

        if (lastScheduledStrike_ != approxIdx) {
          lastScheduledStrike_ = approxIdx;
          PendingThunder pt;
          pt.strikeIndex = approxIdx;
          pt.strikeTime = strikeTime;
          pt.distanceM = cachedDistanceM_;
          pt.arrivalTime = strikeTime + thunderDelaySeconds(cachedDistanceM_);
          pt.pan = cachedPan_;
          pt.gain = std::clamp(
              I * float(1.0 / (1.0 + cachedDistanceM_ / 1800.0)), 0.12f, 1.0f);
          pt.seed = boltSeed;
          thunderQueue_.push_back(pt);
          while (thunderQueue_.size() > 16)
            thunderQueue_.pop_front();
        }
      }

      // Trigger any pending thunder whose speed-of-sound delay has elapsed.
      while (!thunderQueue_.empty() &&
             localTime >= thunderQueue_.front().arrivalTime) {
        const PendingThunder due = thunderQueue_.front();
        thunderQueue_.pop_front();
        ++thunderSeq_;
        lastFrame_.audio.thunderSeq = thunderSeq_;
        lastFrame_.audio.thunderDistanceM = float(due.distanceM);
        lastFrame_.audio.thunderPan = due.pan;
        lastFrame_.audio.thunderGain = due.gain;
      }

      const float env = flashEnvelope(age);
      const float icEnv = flashEnvelope(age + 0.014) * 0.72f;
      lastFrame_.flashStrength = env * I;
      lastFrame_.icFlashStrength = icEnv * I;
      lastFrame_.activeStrikeDistanceM = cachedDistanceM_;
      lastFrame_.activeStrikeAgeSec = age;
      lastFrame_.activeStrikeIndex = approxIdx;
      lastFrame_.flashCloudKm = (cachedCgBolt_.cloudRoot * 0.001).render();
      lastFrame_.flashGroundKm = (cachedCgBolt_.groundHit * 0.001).render();

      if (lastFrame_.flashStrength > 0.004f) {
        lastFrame_.hasBolt = true;
        const size_t totalSegs =
            cachedCgBolt_.segments.size() + cachedIcBolt_.segments.size();
        lastFrame_.eyeRelSegments.reserve(totalSegs);
        auto appendBolt = [&](const BoltGeometry &bolt, float scale) {
          const V3 baseRel = (bolt.origin - eyeD).render();
          for (const auto &s : bolt.segments) {
            BoltSegment out = s;
            out.ax += baseRel.x;
            out.ay += baseRel.y;
            out.az += baseRel.z;
            out.bx += baseRel.x;
            out.by += baseRel.y;
            out.bz += baseRel.z;
            out.brightness *= scale;
            lastFrame_.eyeRelSegments.push_back(out);
          }
        };
        appendBolt(cachedCgBolt_, lastFrame_.flashStrength);
        if (lastFrame_.icFlashStrength > 0.004f)
          appendBolt(cachedIcBolt_, lastFrame_.icFlashStrength);
      }
    }

    lastLocalTime_ = localTime;
    return lastFrame_;
  }
};

// ============================================================================
// GPU Shaders (GLSL 460 Core, zero warnings under OUTCROP_STRICT_SHADER_LOG=1)
// ============================================================================

inline constexpr char lightningBoltVertex[] = R"GLSL(#version 460 core
struct BoltSegment {
  vec4 a;    // xyz = eye-relative metres, w = radiusA
  vec4 b;    // xyz = eye-relative metres, w = radiusB
  vec4 meta; // x = brightness, y = orderNorm, z = along, w = seedHash
};
layout(std430, binding = 0) readonly buffer BoltSegments {
  BoltSegment segments[];
};
uniform vec3 forwardDir, rightVec, upVec;
uniform vec2 cameraJitter, viewport;
uniform float invX, invY, nearM;

out vec2 localPos;
flat out float segLen, radiusA, radiusB, brightness, orderNorm, seedHash;
out float eyeDepth;

void main() {
  BoltSegment seg = segments[gl_InstanceID];
  vec3 pA = seg.a.xyz;
  vec3 pB = seg.b.xyz;
  float zA = dot(pA, forwardDir);
  float zB = dot(pB, forwardDir);
  if (max(zA, zB) <= nearM * 1.05) {
    gl_Position = vec4(2., 2., 2., 1.);
    localPos = vec2(0.);
    segLen = 1.;
    radiusA = 1.;
    radiusB = 1.;
    brightness = 0.;
    orderNorm = 0.;
    seedHash = 0.;
    eyeDepth = 0.;
    return;
  }
  // Clip segment against near plane if it straddles the camera plane.
  float rA = seg.a.w;
  float rB = seg.b.w;
  if (zA < nearM * 1.1) {
    float t = clamp((nearM * 1.1 - zA) / max(1.e-4, zB - zA), 0., 1.);
    pA = mix(pA, pB, t);
    rA = mix(rA, rB, t);
    zA = dot(pA, forwardDir);
  } else if (zB < nearM * 1.1) {
    float t = clamp((nearM * 1.1 - zB) / max(1.e-4, zA - zB), 0., 1.);
    pB = mix(pB, pA, t);
    rB = mix(rB, rA, t);
    zB = dot(pB, forwardDir);
  }
  vec3 span = pB - pA;
  float len = length(span);
  vec3 tangent = len > 1.e-4 ? span / len : upVec;
  vec3 mid = .5 * (pA + pB);
  float midDist = max(1., length(mid));
  vec3 viewDir = mid / midDist;
  vec3 side = cross(tangent, viewDir);
  float sideLen = length(side);
  side = sideLen > 1.e-4 ? side / sideLen : rightVec;

  // Screen-space pixel footprint in metres at the segment midpoint keeps thin
  // branches anti-aliased and continuous without subpixel dropout.
  float pixelM = (2. * max(nearM, dot(mid, forwardDir))) / max(1., viewport.y * invY);
  float effA = max(rA, pixelM * (0.95 - .36 * seg.meta.y));
  float effB = max(rB, pixelM * (0.95 - .36 * seg.meta.y));
  float maxR = max(effA, effB);
  // Wide atmospheric corona envelope around the razor-sharp plasma core;
  // keep end-cap padding compact to prevent additive bead hotspots at vertices.
  float haloHalf = maxR * mix(22., 10., seg.meta.y);
  float capPad = min(haloHalf * .32, max(len * .22, maxR * 2.6));

  vec2 corners[4] = vec2[](vec2(0., -1.), vec2(0., 1.), vec2(1., -1.), vec2(1., 1.));
  vec2 c = corners[gl_VertexID];
  float u = mix(-capPad, len + capPad, c.x);
  float v = c.y * haloHalf;
  vec3 worldRel = pA + tangent * u + side * v;
  eyeDepth = dot(worldRel, forwardDir);
  if (eyeDepth <= nearM * .5) {
    gl_Position = vec4(2., 2., 2., 1.);
  } else {
    vec2 ndc = vec2(dot(worldRel, rightVec) * invX, dot(worldRel, upVec) * invY) / eyeDepth;
    ndc += cameraJitter;
    gl_Position = vec4(ndc, 0., 1.);
  }
  localPos = vec2(u, v);
  segLen = max(1.e-4, len);
  radiusA = effA;
  radiusB = effB;
  brightness = seg.meta.x;
  orderNorm = seg.meta.y;
  seedHash = seg.meta.w;
}
)GLSL";

inline constexpr char lightningBoltFragment[] = R"GLSL(#version 460 core
layout(binding = 0) uniform sampler2D sceneDepth;
layout(binding = 20) uniform sampler2D mediumMask;
uniform vec2 viewport;
uniform float nearM, farM, boltClock;
uniform int reversedZ, hasMedium;

in vec2 localPos;
flat in float segLen, radiusA, radiusB, brightness, orderNorm, seedHash;
in float eyeDepth;
out vec4 color;

void main() {
  if (brightness <= .0001 || eyeDepth <= 0.)
    discard;
  ivec2 px = ivec2(gl_FragCoord.xy);
  if (hasMedium != 0 && texelFetch(mediumMask, px, 0).r > .001)
    discard;
  float rawD = textureLod(sceneDepth, gl_FragCoord.xy / viewport, 0.).r;
  bool isSky = reversedZ != 0 ? rawD <= 0. : rawD >= 1.;
  float sceneZ = isSky ? 1.e9
                       : (reversedZ != 0 ? nearM / max(1.e-12, rawD)
                                         : nearM * farM / ((1. - rawD) * farM + rawD * nearM));
  // Soft depth occlusion lets foreground waves/canyon walls mask lower branches cleanly.
  float occ = smoothstep(-5., 9., sceneZ - eyeDepth);
  if (occ <= .001)
    discard;

  float uClamped = clamp(localPos.x, 0., segLen);
  float t = uClamped / segLen;
  float r = mix(radiusA, radiusB, t);
  float overU = abs(localPos.x - uClamped);
  float d = length(vec2(overU, localPos.y));
  float dn = d / max(r, 1.e-3);

  // Smooth joint overlap compensation prevents additive vertex beading along
  // dense fractal stepped-leader segments while preserving continuous core glow.
  float jointCore = exp(-pow(overU / max(r * 1.15, 1.e-3), 2.));
  float jointHalo = exp(-overU / max(r * 1.8, 1.e-3));
  float segNorm = clamp(segLen / max(r * 7.5, 1.e-3), .24, 1.);

  // Subtle high-frequency ionization shimmer along the plasma channel.
  float shimmer = .88 + .12 * sin(boltClock * 53. + seedHash * 62.83 + t * 11.7);

  // Natural atmospheric distance attenuation so distant leaders recede cleanly.
  float distAtten = 1. / (1. + eyeDepth * .00032);

  // Searing incandescent white-hot inner plasma core + electric cyan-violet
  // ionization sheath + soft violet-indigo atmospheric Mie corona scatter.
  float core = exp(-pow(dn, 2.25) * 3.6) * (.45 + .55 * jointCore);
  float innerCorona = exp(-dn * .56) * (1. - smoothstep(6., 18., dn)) * jointHalo * segNorm;
  float outerHalo = exp(-dn * .17) * (1. - smoothstep(11., 22., dn)) * jointHalo * segNorm;

  // Fine tertiary twigs stay razor-delicate with reduced wide bloom.
  float haloOrder = mix(1.0, 0.38, orderNorm);
  vec3 coreCol = vec3(58., 61., 74.);
  vec3 coronaCol = vec3(3.0, 3.6, 10.8) * haloOrder;
  vec3 haloCol = vec3(.22, .18, .78) * haloOrder;

  vec3 hdr = (coreCol * core + coronaCol * innerCorona + haloCol * outerHalo) *
             brightness * shimmer * occ * distAtten;
  // Reactive mask output in alpha (used via GL_ZERO, GL_ONE_MINUS_SRC_ALPHA).
  float reactive = clamp((core + .50 * innerCorona + .18 * outerHalo) * brightness * occ, 0., 1.);
  color = vec4(hdr, reactive);
}
)GLSL";

// Multi-depth 3D world-locked hashed particle pass for:
//   mode == 2: Highland Alpine Blizzard multi-depth wind-sheared snow & spindrift
//   mode == 3: Desert Haboob ground-hugging wind-whipped sand & grit streamers
// Zero repeating patterns: 3D integer PCG hash per cell + non-periodic curl gusts.
inline constexpr char extremeParticlesVertex[] = R"GLSL(#version 460 core
uniform vec3 forwardDir, rightVec, upVec, eyeUp;
uniform vec3 latticeEast, latticeNorth, latticeFall, eyeInLattice;
uniform float invX, invY, strength, clockSec;
uniform int mode; // 2 = blizzard snow, 3 = haboob sand streaks
uniform vec4 spacingZ, fallPhase;
uniform ivec4 fallCells;
uniform vec2 cameraJitter;

out float opacity, eyeDepth, grainType, layerNorm;
out vec2 quadUV;

uint scramble(uint s) {
  s ^= s >> 16u;
  s *= 2246822519u;
  s ^= s >> 13u;
  s *= 3266489917u;
  return s ^ (s >> 16u);
}
float rand(uint seed) { return float(scramble(seed) >> 8u) / 16777216.; }

void main() {
  int particle = gl_VertexID / 6;
  int vert = gl_VertexID % 6;
  const int perLayer = 16 * 16 * 12; // 3072 per layer * 4 layers = 12288 particles
  int i = particle % perLayer;
  int layer = min(3, particle / perLayer);
  layerNorm = float(layer) / 3.;
  ivec3 offset = ivec3(i % 16 - 8, (i / 16) % 16 - 8, i / 256 - 6);

  float cellZ = spacingZ[layer];
  vec3 spacing = (mode == 2 ? vec3(.78, .78, 1.0) : vec3(.68, .68, 1.0)) * cellZ;
  float shear = (mode == 2 ? .22 : .14) * (float(layer) - 1.5);
  vec3 flow = normalize(latticeFall + shear * latticeEast);

  vec3 eyeL = eyeInLattice;
  eyeL.x -= shear * eyeL.z;
  vec3 rel = eyeL / spacing - vec3(0., 0., fallPhase[layer]);
  ivec3 cell = ivec3(floor(rel)) + offset;
  ivec3 key = cell - ivec3(0, 0, fallCells[layer]);
  uint seed = uint(key.x) * 84361u ^ uint(key.y) * 18691u ^
              uint(key.z) * 67741u ^ uint(layer) * 83141u ^ uint(mode) * 19349663u;

  vec3 jitter = vec3(rand(seed), rand(seed + 47u), rand(seed + 369u));
  vec3 local = (vec3(offset) - fract(rel) + jitter) * spacing;

  // Non-periodic turbulent vortex gust field breaks up parallel velocity lines
  // and clusters flurries organically across wind gusts.
  float p1 = clockSec * (mode == 2 ? 2.15 : 3.6) + rand(seed + 521u) * 6.2831853;
  float p2 = clockSec * (mode == 2 ? 3.43 : 5.7) + rand(seed + 911u) * 6.2831853;
  float gustAngle = 0.;
  if (mode == 2) {
    float eddy = (.26 + .36 * rand(seed + 111u)) * sqrt(cellZ);
    local.x += eddy * (sin(p1) + .48 * cos(p2));
    local.y += eddy * (cos(p1 * 1.17) - .44 * sin(p2 * .83));
    gustAngle = (.24 * sin(p1 * .73 + local.z * .18) + .16 * cos(p2 * .61)) *
                (1. - .35 * layerNorm);
  } else {
    float gust = (.18 + .26 * rand(seed + 111u)) * sqrt(cellZ);
    local.y += gust * sin(p1 + .65 * cos(p2));
    gustAngle = .14 * sin(p1 * .85 + local.x * .21);
  }

  vec3 q = latticeEast * local.x + latticeNorth * local.y + flow * local.z;
  vec3 localFlow = normalize(flow + latticeNorth * gustAngle +
                             latticeEast * (.12 * cos(p2 + rand(seed + 223u) * 6.283)));
  float distM = length(q);
  vec3 toCam = normalize(q + vec3(1.e-5));
  vec3 side = cross(localFlow, toCam);
  float sideL = length(side);
  side = sideL > 1.e-4 ? side / sideL : rightVec;

  vec2 uvTable[6] = vec2[](vec2(-1., 0.), vec2(1., 0.), vec2(1., 1.),
                           vec2(-1., 0.), vec2(1., 1.), vec2(-1., 1.));
  quadUV = uvTable[vert];

  float sizeRand = rand(seed + 831u);
  float widthM, lenM;
  if (mode == 2) {
    // 4-depth cinema alpine blizzard snow:
    //  layer 0: delicate soft near-camera out-of-focus bokeh flakes
    //  layer 1-2: dense wind-sheared diagonal snowflakes (crisp organic flakes, not laser wires)
    //  layer 3: far blowing snow flurry & swirling spindrift wisps
    bool nearBokeh = (layer == 0 && sizeRand < .62);
    bool spindrift = (layer >= 2 && sizeRand > .68);
    grainType = nearBokeh ? 0. : (spindrift ? 1. : .5);
    if (nearBokeh) {
      float bokeh = (.012 + .020 * sizeRand) + .0006 * distM;
      widthM = bokeh;
      lenM = bokeh * (1.7 + 1.2 * strength);
    } else if (spindrift) {
      widthM = (.008 + .014 * sizeRand) * (1. + .22 * float(layer)) + .0009 * distM;
      lenM = (.16 + .28 * sizeRand) * sqrt(cellZ);
    } else {
      float flake = (.0065 + .0115 * sizeRand) * (1. + .18 * float(layer)) + .00075 * distM;
      widthM = flake;
      lenM = flake * (3.2 + 2.8 * sizeRand + 1.8 * strength);
    }
  } else {
    // Soft low-altitude dune-hugging wind-whipped desert sand wisps (zero bright sky scratches).
    grainType = sizeRand > .55 ? 1. : 0.;
    widthM = (.0045 + .0085 * sizeRand) * (1. + .22 * float(layer)) + .0008 * distM;
    lenM = (.14 + .26 * sizeRand) * sqrt(cellZ) * (.70 + .45 * strength);
  }

  q += side * quadUV.x * widthM + localFlow * (quadUV.y - .5) * lenM;
  eyeDepth = dot(q, forwardDir);

  float nearFade = layer == 0 ? smoothstep(.42, 1.85, distM)
                              : smoothstep(.70, 2.2, distM / cellZ);
  float farFade = 1. - smoothstep(3.8, 6.2, distM / cellZ);
  // Aperiodic spatial flurry clustering so snow/sand blows in organic gusts.
  float cluster = .5 + .5 * sin(dot(vec3(key), vec3(.19, .31, .13)) +
                                1.7 * sin(dot(vec3(key), vec3(.07, -.11, .23))));
  float densityMask = step(rand(seed + 1301u),
                           clamp((mode == 2 ? .48 : .28) + (.42 + .22 * cluster) * strength, 0., 1.));
  float layerAlpha;
  if (mode == 2) {
    layerAlpha = layer == 0 ? .32 : (layer == 1 ? .56 : (layer == 2 ? .48 : .36));
  } else {
    layerAlpha = layer == 0 ? .18 : (layer == 1 ? .22 : (layer == 2 ? .18 : .12));
  }
  opacity = densityMask * nearFade * farFade * layerAlpha *
            (.52 + .48 * rand(seed + 29u)) * (.72 + .46 * cluster);

  // Keep desert sand wisps strictly below the horizon hugging foreground dunes
  // so zero bright dashes ever streak across the dark haboob wall or turquoise sky.
  if (mode == 3) {
    float relUp = dot(q, eyeUp);
    float groundHug = 1. - smoothstep(-5.5, -0.4, relUp);
    opacity *= groundHug;
  }

  gl_Position = vec4(dot(q, rightVec) * invX, dot(q, upVec) * invY, 0., eyeDepth);
  gl_Position.xy += cameraJitter * eyeDepth;
}
)GLSL";

inline constexpr char extremeParticlesFragment[] = R"GLSL(#version 460 core
layout(binding = 0) uniform sampler2D sceneDepth;
layout(binding = 20) uniform sampler2D mediumMask;
uniform vec2 viewport;
uniform float nearM, farM, strength;
uniform int reversedZ, hasMedium, mode;
uniform vec3 tintPrimary, tintSecondary;

in float opacity, eyeDepth, grainType, layerNorm;
in vec2 quadUV;
out vec4 color;

void main() {
  if (opacity <= .001 || eyeDepth <= 0.)
    discard;
  ivec2 px = ivec2(gl_FragCoord.xy);
  if (hasMedium != 0 && texelFetch(mediumMask, px, 0).r > .001)
    discard;
  float rawD = textureLod(sceneDepth, gl_FragCoord.xy / viewport, 0.).r;
  bool isSky = reversedZ != 0 ? rawD <= 0. : rawD >= 1.;
  float sceneZ = isSky ? 1.e9
                       : (reversedZ != 0 ? nearM / max(1.e-12, rawD)
                                         : nearM * farM / ((1. - rawD) * farM + rawD * nearM));
  if (eyeDepth > sceneZ)
    discard;

  float softDepth = smoothstep(0., .55, sceneZ - eyeDepth);
  float shape;
  if (mode == 2 && grainType < .25) {
    // Soft translucent near-camera bokeh snowflake (never a harsh white dot).
    vec2 p = vec2(quadUV.x, quadUV.y * 2. - 1.);
    float r2 = dot(p, p);
    shape = exp(-2.4 * r2) * (1. - smoothstep(.42, 1., r2)) * .78;
  } else if (mode == 2) {
    // Crisp wind-sheared snow streak / spindrift wisp with soft aerodynamic taper.
    float across = exp(-3.4 * quadUV.x * quadUV.x) * (1. - smoothstep(.35, 1., abs(quadUV.x)));
    float along = smoothstep(0., .28, quadUV.y) * (1. - smoothstep(.62, 1., quadUV.y));
    shape = across * along;
  } else {
    // Delicate wind-whipped desert sand/silt streak hugging the foreground dunes.
    float across = exp(-3.8 * quadUV.x * quadUV.x) * (1. - smoothstep(.28, 1., abs(quadUV.x)));
    float along = smoothstep(0., .30, quadUV.y) * (1. - smoothstep(.58, 1., quadUV.y));
    shape = across * along;
  }

  float alpha = clamp(opacity * strength * shape * softDepth, 0., .72);
  if (alpha <= .002)
    discard;
  vec3 col = mix(tintPrimary, tintSecondary, clamp(grainType + .25 * layerNorm, 0., 1.));
  color = vec4(col, alpha);
}
)GLSL";

} // namespace planet::extreme_weather
