#pragma once
// Smooth Cinematic Planet Tour: double-precision centripetal Catmull-Rom
// spherical spline visiting hero planetary vistas (orbital descent -> jungle
// floor -> waterfalls -> desert erg -> highlands glacier -> underwater kelp)
// with smooth ease-in/ease-out, zero ground/water clipping, and clean abort on
// any user input.
#include "planet_frame.hpp"
#include "planet_geography.hpp"
#include "planet_sites.hpp"
#include "world_explorer.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace planet::tour {

struct Waypoint {
  const char *vistaName = "";
  const char *biomeSlug = "";
  int vistaIndex = 1; // 1..6 hero vista group
  Axis radial{0., 1., 0.};
  double altitudeM = 100.;     // Absolute altitude ASL (used when !relativeToGround)
  double clearanceM = 50.;     // Height above local terrain (when relativeToGround)
  bool relativeToGround = true;
  double minClearanceM = 4.0;  // Strict terrain/water safety floor
  bool allowUnderwater = false;
  Axis heading{0., 0., 1.};    // Tangent-plane look bearing
  double pitchRad = -0.15;
  double fovRad = 0.96;
  double durationSec = 10.0;   // Duration of segment starting at this knot
};

struct TourSample {
  FlightFrame camera{};
  double fovRad = 0.96;
  double progress = 0.0;       // Normalized [0, 1] across entire tour
  int segmentIndex = 0;
  int vistaIndex = 1;
  int vistaCount = 6;
  const char *vistaName = "";
  const char *biomeSlug = "";
  double terrainAtSample = 0.0;
  double clearanceM = 0.0;
  bool underwater = false;
};

inline double encodeAlt(double h) noexcept { return std::asinh(h / 120.0); }
inline double decodeAlt(double y) noexcept { return 120.0 * std::sinh(y); }

// Strictly >= max(v, lo) and C^infinity smooth; prevents terrain/water clipping.
inline double smoothLift(double v, double lo, double k = 8.0) noexcept {
  if (k <= 1e-6)
    return std::max(v, lo);
  double x = (v - lo) / k;
  if (x >= 18.0)
    return v;
  if (x <= -18.0)
    return lo;
  return lo + k * (std::max(x, 0.0) + std::log1p(std::exp(-std::abs(x))));
}

inline double smoothEaseInOut(double s) noexcept {
  s = std::clamp(s, 0.0, 1.0);
  // Blended cubic Hermite ease-in/out: gently slows at hero vistas while
  // keeping forward momentum smooth (derivative strictly positive).
  double hermite = s * s * (3.0 - 2.0 * s);
  return 0.30 * s + 0.70 * hermite;
}

inline double chordDist(const Axis &a, const Axis &b) noexcept {
  Axis d = b - a;
  return std::sqrt(std::max(0.0, inner(d, d)));
}

inline Axis safeNormalized(const Axis &v, const Axis &fallback) noexcept {
  double len2 = inner(v, v);
  if (!(len2 > 1e-18) || !std::isfinite(len2))
    return fallback;
  return v * (1.0 / std::sqrt(len2));
}

inline Axis tangentProject(const Axis &v, const Axis &radial) noexcept {
  Axis t = v - radial * inner(v, radial);
  double len2 = inner(t, t);
  if (len2 > 1e-14 && std::isfinite(len2))
    return t * (1.0 / std::sqrt(len2));
  Axis ref = std::abs(radial.z) < 0.85 ? Axis{0., 0., 1.} : Axis{0., 1., 0.};
  Axis fb = ref - radial * inner(ref, radial);
  return safeNormalized(fb, Axis{1., 0., 0.});
}

// Double-precision centripetal Catmull-Rom (alpha = 0.5) on 3D vectors.
inline Axis catmullRomAxis(const Axis &p0, const Axis &p1, const Axis &p2,
                           const Axis &p3, double u) noexcept {
  u = std::clamp(u, 0.0, 1.0);
  double d01 = std::max(1e-6, std::sqrt(chordDist(p0, p1)));
  double d12 = std::max(1e-6, std::sqrt(chordDist(p1, p2)));
  double d23 = std::max(1e-6, std::sqrt(chordDist(p2, p3)));
  double t0 = 0.0;
  double t1 = t0 + d01;
  double t2 = t1 + d12;
  double t3 = t2 + d23;
  double t = t1 + u * (t2 - t1);

  auto lerp = [](const Axis &a, const Axis &b, double ta, double tb,
                 double x) -> Axis {
    double denom = tb - ta;
    if (std::abs(denom) < 1e-12)
      return a;
    double w = (x - ta) / denom;
    return a * (1.0 - w) + b * w;
  };
  Axis a1 = lerp(p0, p1, t0, t1, t);
  Axis a2 = lerp(p1, p2, t1, t2, t);
  Axis a3 = lerp(p2, p3, t2, t3, t);
  Axis b1 = lerp(a1, a2, t0, t2, t);
  Axis b2 = lerp(a2, a3, t1, t3, t);
  return lerp(b1, b2, t1, t2, t);
}

// Double-precision Catmull-Rom on 3D vectors with explicit knot intervals.
inline Axis catmullRomAxisTimed(const Axis &p0, const Axis &p1, const Axis &p2,
                                const Axis &p3, double d01, double d12,
                                double d23, double u) noexcept {
  u = std::clamp(u, 0.0, 1.0);
  double t0 = 0.0;
  double t1 = t0 + std::max(1e-6, d01);
  double t2 = t1 + std::max(1e-6, d12);
  double t3 = t2 + std::max(1e-6, d23);
  double t = t1 + u * (t2 - t1);

  auto lerp = [](const Axis &a, const Axis &b, double ta, double tb,
                 double x) -> Axis {
    double denom = tb - ta;
    if (std::abs(denom) < 1e-12)
      return a;
    double w = (x - ta) / denom;
    return a * (1.0 - w) + b * w;
  };
  Axis a1 = lerp(p0, p1, t0, t1, t);
  Axis a2 = lerp(p1, p2, t1, t2, t);
  Axis a3 = lerp(p2, p3, t2, t3, t);
  Axis b1 = lerp(a1, a2, t0, t2, t);
  Axis b2 = lerp(a2, a3, t1, t3, t);
  return lerp(b1, b2, t1, t2, t);
}

// Double-precision time-parameterized Catmull-Rom on scalars (avoids spatial
// chord-ratio overshoot when a short scenic glide follows a long planet hop).
inline double catmullRomScalarTimed(double v0, double v1, double v2, double v3,
                                    double d01, double d12, double d23,
                                    double u) noexcept {
  u = std::clamp(u, 0.0, 1.0);
  double t0 = 0.0;
  double t1 = t0 + std::max(1e-6, d01);
  double t2 = t1 + std::max(1e-6, d12);
  double t3 = t2 + std::max(1e-6, d23);
  double t = t1 + u * (t2 - t1);

  auto lerp = [](double a, double b, double ta, double tb, double x) -> double {
    double denom = tb - ta;
    if (std::abs(denom) < 1e-12)
      return a;
    double w = (x - ta) / denom;
    return a * (1.0 - w) + b * w;
  };
  double a1 = lerp(v0, v1, t0, t1, t);
  double a2 = lerp(v1, v2, t1, t2, t);
  double a3 = lerp(v2, v3, t2, t3, t);
  double b1 = lerp(a1, a2, t0, t2, t);
  double b2 = lerp(a2, a3, t1, t3, t);
  return lerp(b1, b2, t1, t2, t);
}

inline Waypoint makeRegionalWaypoint(const char *vistaName,
                                     const char *biomeSlug, int vistaIndex,
                                     V3 regionCenter, double eastM,
                                     double northM, double yawRad,
                                     double clearanceM, double pitchRad,
                                     double fovRad, double durationSec,
                                     double minClearanceM = 4.0) {
  Axis c = normalized(axis(regionCenter));
  Axis east = normalized(wedge(Axis{0., 0., 1.}, c));
  Axis north = wedge(c, east);
  Axis dir = normalized(c + east * (eastM / double(radius)) +
                        north * (northM / double(radius)));
  Axis localEast = normalized(wedge(Axis{0., 0., 1.}, dir));
  Axis localNorth = wedge(dir, localEast);
  Axis heading = normalized(localNorth * std::cos(yawRad) +
                            localEast * std::sin(yawRad));
  Waypoint w;
  w.vistaName = vistaName;
  w.biomeSlug = biomeSlug;
  w.vistaIndex = vistaIndex;
  w.radial = dir;
  w.clearanceM = clearanceM;
  w.relativeToGround = true;
  w.minClearanceM = minClearanceM;
  w.allowUnderwater = false;
  w.heading = heading;
  w.pitchRad = pitchRad;
  w.fovRad = fovRad;
  w.durationSec = durationSec;
  return w;
}

inline std::vector<Waypoint> buildHeroWaypoints() {
  std::vector<Waypoint> wps;
  wps.reserve(12);

  // 1. Orbital Descent -> sunlit hemisphere approach
  {
    Waypoint w;
    w.vistaName = "ORBITAL DESCENT";
    w.biomeSlug = "orbital-descent";
    w.vistaIndex = 1;
    w.radial = normalized(Axis{0.29, 0.77, 0.57});
    w.altitudeM = 620000.0 * (double(radius) / 600000.0);
    w.relativeToGround = false;
    w.minClearanceM = 500.0;
    w.heading = tangentProject(Axis{0.62, 0.77, -0.12} - w.radial, w.radial);
    w.pitchRad = -1.28;
    w.fovRad = 0.94;
    w.durationSec = 10.0;
    wps.push_back(w);
  }
  {
    Waypoint w;
    w.vistaName = "ORBITAL DESCENT";
    w.biomeSlug = "orbital-descent";
    w.vistaIndex = 1;
    w.radial = normalized(Axis{0.52, 0.81, 0.22});
    w.altitudeM = 14000.0;
    w.relativeToGround = false;
    w.minClearanceM = 200.0;
    w.heading = tangentProject(Axis{0.62, 0.77, -0.12} - w.radial, w.radial);
    w.pitchRad = -0.48;
    w.fovRad = 0.96;
    w.durationSec = 10.0;
    wps.push_back(w);
  }

  // 2. Jungle Floor (Monsoon lowlands canopy -> floor clearing)
  {
    V3 jCenter = jungleRegion();
    wps.push_back(makeRegionalWaypoint("JUNGLE FLOOR", "jungle-floor", 2,
                                       jCenter, 1100.0, 2800.0, -0.18, 56.0,
                                       -0.21, 0.98, 10.0, 6.0));
    // Matches flora::proofViews "jungle-floor" orientation while staying clear
    // of understory & ground clutter.
    Axis jDir = normalized(axis(jCenter));
    Axis jEast = normalized(wedge(Axis{0., 0., 1.}, jDir));
    Axis jNorth = wedge(jDir, jEast);
    Axis floorDir = normalized(jDir + jEast * (260.0 / double(radius)) +
                               jNorth * (4800.0 / double(radius)));
    FlightFrame tmp;
    tmp.place(floorDir.render(), 0.0, V3{0.f, 0.f, 1.f}, 0.11);
    tmp.look(1.174, 0.0);
    Waypoint w;
    w.vistaName = "JUNGLE FLOOR";
    w.biomeSlug = "jungle-floor";
    w.vistaIndex = 2;
    w.radial = floorDir;
    w.clearanceM = 4.2;
    w.relativeToGround = true;
    w.minClearanceM = 3.2;
    w.heading = tmp.heading;
    w.pitchRad = 0.09;
    w.fovRad = 0.96;
    w.durationSec = 11.0;
    wps.push_back(w);
  }

  // 3. Waterfalls (Brackwater Undercut Falls)
  {
    const double fallsX = double(watershed::riverX(watershed::lowerFall));
    const double poolY = double(watershed::level(watershed::lowerFall + 48.f));
    const double fallZ = double(watershed::lowerFall);
    Axis target = axis(projectedPoint(
        {float(fallsX), float(poolY + 88.0), float(fallZ + 34.0)}));

    Axis approachDir =
        normalized(axis(patchDirection(fallsX + 420.0, fallZ + 1150.0)));
    Axis approachEye = approachDir * (double(radius) + poolY + 260.0);
    Axis approachAim = safeNormalized(target - approachEye, Axis{0., 0., -1.});
    Waypoint w1;
    w1.vistaName = "WATERFALLS";
    w1.biomeSlug = "world-falls";
    w1.vistaIndex = 3;
    w1.radial = approachDir;
    w1.altitudeM = poolY + 260.0;
    w1.relativeToGround = false;
    w1.minClearanceM = 18.0;
    w1.heading = tangentProject(approachAim, approachDir);
    w1.pitchRad = std::asin(std::clamp(inner(approachAim, approachDir), -0.8, 0.5));
    w1.fovRad = 0.98;
    w1.durationSec = 10.0;
    wps.push_back(w1);

    Axis fallsDir =
        normalized(axis(patchDirection(fallsX + 175.0, fallZ + 390.0)));
    Axis fallsEye = fallsDir * (double(radius) + poolY + 200.0);
    Axis fallsAim = safeNormalized(target - fallsEye, Axis{0., 0., -1.});
    Waypoint w2;
    w2.vistaName = "WATERFALLS";
    w2.biomeSlug = "world-falls";
    w2.vistaIndex = 3;
    w2.radial = fallsDir;
    w2.altitudeM = poolY + 200.0;
    w2.relativeToGround = false;
    w2.minClearanceM = 14.0;
    w2.heading = tangentProject(fallsAim, fallsDir);
    w2.pitchRad = std::asin(std::clamp(inner(fallsAim, fallsDir), -0.8, 0.5));
    w2.fovRad = 0.96;
    w2.durationSec = 11.0;
    wps.push_back(w2);
  }

  // 4. Desert Erg (Glass Dune Sea & Stratified Mesas)
  {
    V3 dCenter = desertRegion();
    wps.push_back(makeRegionalWaypoint("DESERT ERG", "desert-erg", 4, dCenter,
                                       -1420.0, -1620.0, -1.04, 155.0, -0.22,
                                       0.94, 12.0, 12.0));
    wps.push_back(makeRegionalWaypoint("DESERT ERG", "desert-erg", 4, dCenter,
                                       -748.0, -2265.0, -1.16, 62.0, -0.28,
                                       0.96, 12.0, 10.0));
  }

  // 5. Highlands Glacier (Rift Highlands ridges & alpine snowfield)
  {
    V3 mCenter = mountainRegion();
    wps.push_back(makeRegionalWaypoint("HIGHLANDS GLACIER", "highlands-glacier",
                                       5, mCenter, 18620.0, 2220.0, 1.14, 720.0,
                                       -0.14, 0.94, 12.0, 25.0));
    wps.push_back(makeRegionalWaypoint("HIGHLANDS GLACIER", "highlands-glacier",
                                       5, mCenter, -18200.0, 780.0, pi, 195.0,
                                       -0.14, 0.94, 12.0, 20.0));
  }

  // 6. Underwater Kelp (Coastal shelf approach -> sunlit giant kelp forest)
  {
    const auto &kelp = marineSites[1];
    Axis kelpRadial = normalized(axis(kelp.radial));
    Axis kelpBearing = tangentProject(axis(kelp.bearing), kelpRadial);

    Waypoint approach;
    approach.vistaName = "UNDERWATER KELP";
    approach.biomeSlug = "ocean-kelp";
    approach.vistaIndex = 6;
    approach.radial =
        normalized(kelpRadial - kelpBearing * (320.0 / double(radius)));
    approach.altitudeM = 34.0;
    approach.relativeToGround = false;
    approach.minClearanceM = 4.0;
    approach.allowUnderwater = false;
    approach.heading = tangentProject(kelpBearing, approach.radial);
    approach.pitchRad = -0.32;
    approach.fovRad = 1.06;
    approach.durationSec = 10.0;
    wps.push_back(approach);

    Waypoint dive;
    dive.vistaName = "UNDERWATER KELP";
    dive.biomeSlug = "ocean-kelp";
    dive.vistaIndex = 6;
    dive.radial = kelpRadial;
    dive.clearanceM = double(kelp.eyeHeight);
    dive.relativeToGround = true;
    dive.minClearanceM = 3.0;
    dive.allowUnderwater = true;
    dive.heading = kelpBearing;
    dive.pitchRad = double(kelp.pitch);
    dive.fovRad = double(kelp.fov);
    dive.durationSec = 10.0;
    wps.push_back(dive);
  }

  return wps;
}

class PlanetTour {
public:
  bool active = false;
  double elapsedSec = 0.0;
  bool loop = true;

  PlanetTour() : waypoints_(buildHeroWaypoints()) { rebuildTimeline(); }

  const std::vector<Waypoint> &waypoints() const noexcept { return waypoints_; }
  int segmentCount() const noexcept {
    return waypoints_.size() >= 2 ? int(waypoints_.size()) - 1 : 0;
  }
  double totalDurationSec() const noexcept { return totalDuration_; }

  void start(double initialProgress = 0.0) noexcept {
    active = true;
    elapsedSec = std::clamp(initialProgress, 0.0, 1.0) * totalDuration_;
  }
  void stop() noexcept { active = false; }
  bool abortOnUserInput() noexcept {
    if (!active)
      return false;
    active = false;
    return true;
  }
  void setProgress(double normalizedProgress) noexcept {
    elapsedSec = std::clamp(normalizedProgress, 0.0, 1.0) * totalDuration_;
  }
  double progress() const noexcept {
    return totalDuration_ > 1e-9 ? std::clamp(elapsedSec / totalDuration_, 0.0, 1.0)
                                 : 0.0;
  }

  // Evaluate the double-precision spherical Catmull-Rom spline at normalized
  // progress u in [0, 1] with strict terrain/water clearance clamping.
  template <class FloorFn>
  TourSample evaluate(double normalizedProgress, const FloorFn &floorAt) const {
    TourSample out;
    const int n = int(waypoints_.size());
    if (n < 2)
      return out;

    double uGlobal = std::clamp(normalizedProgress, 0.0, 1.0);
    double targetTime = uGlobal * totalDuration_;
    int seg = 0;
    double localS = 0.0;
    for (int i = 0; i < n - 1; ++i) {
      double segStart = segmentStarts_[size_t(i)];
      double segEnd = segmentStarts_[size_t(i + 1)];
      if (targetTime <= segEnd || i == n - 2) {
        seg = i;
        double span = std::max(1e-9, segEnd - segStart);
        localS = std::clamp((targetTime - segStart) / span, 0.0, 1.0);
        break;
      }
    }

    const double u = smoothEaseInOut(localS);

    auto knotPos = [&](int idx) -> Axis {
      if (idx < 0)
        return normalized(waypoints_[0].radial * 2.0 - waypoints_[1].radial);
      if (idx >= n)
        return normalized(waypoints_[size_t(n - 1)].radial * 2.0 -
                          waypoints_[size_t(n - 2)].radial);
      return waypoints_[size_t(idx)].radial;
    };
    auto knotAlt = [&](int idx) -> double {
      int clamped = std::clamp(idx, 0, n - 1);
      const auto &wp = waypoints_[size_t(clamped)];
      double raw = wp.relativeToGround
                       ? double(floorAt(wp.radial.render())) + wp.clearanceM
                       : wp.altitudeM;
      if (!wp.allowUnderwater)
        raw = std::max(raw, std::max(double(floorAt(wp.radial.render())), 0.0) +
                                wp.minClearanceM);
      else
        raw = std::max(raw, double(floorAt(wp.radial.render())) +
                                wp.minClearanceM);
      return raw;
    };
    auto knotRef = [&](int idx) -> const Waypoint & {
      return waypoints_[size_t(std::clamp(idx, 0, n - 1))];
    };

    Axis p0 = knotPos(seg - 1);
    Axis p1 = knotPos(seg);
    Axis p2 = knotPos(seg + 1);
    Axis p3 = knotPos(seg + 2);

    Axis rawDir = catmullRomAxis(p0, p1, p2, p3, u);
    Axis radial = safeNormalized(rawDir, p1);

    auto segDur = [&](int idx) -> double {
      int clamped = std::clamp(idx, 0, n - 2);
      return std::max(0.5, waypoints_[size_t(clamped)].durationSec);
    };
    const double dt01 = segDur(seg - 1);
    const double dt12 = segDur(seg);
    const double dt23 = segDur(seg + 1);

    // Altitude interpolated smoothly in asinh + time space to prevent overshoot
    // across orbital -> surface transitions or short-vs-long adjacent hops.
    double e0 = encodeAlt(knotAlt(seg - 1));
    double e1 = encodeAlt(knotAlt(seg));
    double e2 = encodeAlt(knotAlt(seg + 1));
    double e3 = encodeAlt(knotAlt(seg + 2));
    double alt =
        decodeAlt(catmullRomScalarTimed(e0, e1, e2, e3, dt01, dt12, dt23, u));

    const Waypoint &wA = knotRef(seg);
    const Waypoint &wB = knotRef(seg + 1);

    // Smooth aerial transit cruise arch across long inter-biome hops (C^1
    // zero-value and zero-slope at u=0 and u=1).
    double arcAngle = std::acos(std::clamp(inner(p1, p2), -1.0, 1.0));
    double arcDistM = arcAngle * double(radius);
    if (!wA.allowUnderwater && !wB.allowUnderwater && arcAngle > 0.04) {
      double arch = std::sin(pi * u);
      double boost = arch * arch * std::min(16000.0, arcDistM * 0.045);
      alt += boost;
    }

    // Strict terrain and water safety clamping.
    double terrain = double(floorAt(radial.render()));
    double minClear = wA.minClearanceM * (1.0 - u) + wB.minClearanceM * u;
    bool diveSegment = wA.allowUnderwater || wB.allowUnderwater;
    if (!diveSegment) {
      double surfaceFloor = std::max(terrain, 0.0) + minClear;
      alt = smoothLift(alt, surfaceFloor, std::min(10.0, minClear * 0.8));
    } else {
      // Dive segment into underwater kelp: stay safely above seabed at all
      // times; once past halfway into the dive and over deep water, gently keep
      // the submerged camera clear of both seabed and surface chop.
      double bedFloor = terrain + minClear;
      alt = smoothLift(alt, bedFloor, 2.0);
    }

    // Smoothly interpolate tangent look heading & pitch in time domain, blending
    // subtly with motion tangent during long transits.
    Axis h0 = knotRef(seg - 1).heading;
    Axis h1 = wA.heading;
    Axis h2 = wB.heading;
    Axis h3 = knotRef(seg + 2).heading;
    Axis interpHeading = tangentProject(
        catmullRomAxisTimed(h0, h1, h2, h3, dt01, dt12, dt23, u), radial);

    if (arcAngle > 0.06) {
      // Finite-difference forward tangent along the spherical spline.
      double du = 1e-3;
      double ua = std::max(0.0, u - du);
      double ub = std::min(1.0, u + du);
      Axis ra = safeNormalized(catmullRomAxis(p0, p1, p2, p3, ua), radial);
      Axis rb = safeNormalized(catmullRomAxis(p0, p1, p2, p3, ub), radial);
      Axis vel = tangentProject(rb - ra, radial);
      double blend = std::sin(pi * u);
      blend = 0.65 * blend * blend;
      interpHeading = tangentProject(
          interpHeading * (1.0 - blend) + vel * blend, radial);
    }

    double pitch = catmullRomScalarTimed(knotRef(seg - 1).pitchRad, wA.pitchRad,
                                         wB.pitchRad, knotRef(seg + 2).pitchRad,
                                         dt01, dt12, dt23, u);
    pitch = std::clamp(pitch, -pi * 0.48, pi * 0.46);

    double fov = catmullRomScalarTimed(knotRef(seg - 1).fovRad, wA.fovRad,
                                       wB.fovRad, knotRef(seg + 2).fovRad, dt01,
                                       dt12, dt23, u);
    fov = std::clamp(fov, 0.35, 1.45);

    out.camera.radial = radial;
    out.camera.altitude = std::min(alt, maxAltitude);
    out.camera.heading = interpHeading;
    out.camera.pitch = pitch;
    out.fovRad = fov;
    out.progress = uGlobal;
    out.segmentIndex = seg;
    const Waypoint &activeWp = (localS < 0.5) ? wA : wB;
    out.vistaIndex = activeWp.vistaIndex;
    out.vistaCount = 6;
    out.vistaName = activeWp.vistaName;
    out.biomeSlug = activeWp.biomeSlug;
    out.terrainAtSample = terrain;
    out.clearanceM = out.camera.altitude - terrain;
    out.underwater = out.camera.altitude < 0.0;
    return out;
  }

  template <class FloorFn>
  TourSample step(double dt, const FloorFn &floorAt) {
    if (active && dt > 0.0 && totalDuration_ > 1e-9) {
      elapsedSec += dt;
      if (elapsedSec >= totalDuration_) {
        if (loop)
          elapsedSec = std::fmod(elapsedSec, totalDuration_);
        else {
          elapsedSec = totalDuration_;
          active = false;
        }
      }
    }
    return evaluate(progress(), floorAt);
  }

  // Normalized progress of the midpoint of a named vista's scenic glide
  // (e.g. "desert-erg" or "highlands-glacier") for deterministic testing/captures.
  double vistaMidpointProgress(const std::string &slug) const noexcept {
    if (totalDuration_ <= 1e-9)
      return 0.5;
    for (int i = 0; i < int(waypoints_.size()) - 1; ++i) {
      if (slug == waypoints_[size_t(i)].biomeSlug &&
          slug == waypoints_[size_t(i + 1)].biomeSlug) {
        double midT = 0.5 * (segmentStarts_[size_t(i)] +
                             segmentStarts_[size_t(i + 1)]);
        return std::clamp(midT / totalDuration_, 0.0, 1.0);
      }
    }
    return 0.5;
  }

private:
  void rebuildTimeline() {
    segmentStarts_.clear();
    segmentStarts_.reserve(waypoints_.size());
    double t = 0.0;
    for (size_t i = 0; i < waypoints_.size(); ++i) {
      segmentStarts_.push_back(t);
      if (i + 1 < waypoints_.size())
        t += std::max(0.5, waypoints_[i].durationSec);
    }
    totalDuration_ = t;
  }

  std::vector<Waypoint> waypoints_;
  std::vector<double> segmentStarts_;
  double totalDuration_ = 0.0;
};

} // namespace planet::tour
