#pragma once

// Orbital-to-atmospheric scout flight model.
//
// Header-only, double precision, planet-centred. One ScoutController owns the
// craft's rigid-body state and fills ScoutTelemetry every step. The model is
// tuned for feel first: an IFCS that holds velocity targets in coupled mode,
// pure Newtonian thrust in decoupled mode, smooth transitions from the docking
// bay down through reentry to a VTOL landing, and back up again.
//
// Body frame (see scout_types.hpp): +X starboard, +Y dorsal, -Z nose.
// angularVel is the physical body-frame rate vector, so +x pitches the nose
// up, +y yaws the nose left and +z rolls the craft left. Pilot inputs use the
// cockpit convention (+yaw right, +roll right) and are mapped here.

#include "scout_types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace orbital_scout {

namespace scout_math {
using planet::Axis;

inline double clamp01(double x) { return std::clamp(x, 0.0, 1.0); }
inline double smoothstep(double e0, double e1, double x) {
  const double t = clamp01((x - e0) / (e1 - e0));
  return t * t * (3.0 - 2.0 * t);
}
inline double lerp(double a, double b, double t) { return a + (b - a) * t; }
inline Axis lerp(Axis a, Axis b, double t) { return a + (b - a) * t; }
inline double length(Axis a) { return std::sqrt(planet::inner(a, a)); }
inline Axis normalizedOr(Axis a, Axis fallback) {
  const double l = length(a);
  return l > 1e-9 ? a * (1.0 / l) : fallback;
}
// Remove the component of v along unit vector n.
inline Axis reject(Axis v, Axis n) { return v - n * planet::inner(v, n); }
inline Axis clampLength(Axis v, double maxLength) {
  const double l = length(v);
  return l > maxLength && l > 0.0 ? v * (maxLength / l) : v;
}
inline Axis clampComponents(Axis v, double limit) {
  return {std::clamp(v.x, -limit, limit), std::clamp(v.y, -limit, limit),
          std::clamp(v.z, -limit, limit)};
}
inline bool finite(Axis a) {
  return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z);
}
inline bool finite(const QuatD &q) {
  return std::isfinite(q.w) && std::isfinite(q.x) && std::isfinite(q.y) &&
         std::isfinite(q.z);
}
inline double approach(double current, double target, double maxDelta) {
  return current < target ? std::min(target, current + maxDelta)
                          : std::max(target, current - maxDelta);
}
// Exponential smoothing with time constant tau (seconds).
inline double smoothTo(double current, double target, double tau, double dt) {
  return target + (current - target) * std::exp(-dt / std::max(tau, 1e-6));
}
inline V3 toV3(Axis a) { return a.render(); }
inline double wobble(double t, double seed) {
  return 0.5 * std::sin(1.73 * t + seed) + 0.3 * std::sin(3.11 * t + 2.3 * seed) +
         0.2 * std::sin(7.70 * t + 0.7 * seed);
}
// Axis and angle (as a scaled vector) that rotates unit vector `from` onto `to`.
inline Axis rotationBetween(Axis from, Axis to, Axis flipAxis) {
  const double c = std::clamp(planet::inner(from, to), -1.0, 1.0);
  const double angle = std::acos(c);
  if (angle < 1e-9)
    return {0, 0, 0};
  return normalizedOr(planet::wedge(from, to), flipAxis) * angle;
}
} // namespace scout_math

// Aerodynamic coefficients for one S-foil configuration. The controller blends
// the closed and open profiles by sFoilDeploy.
struct AeroProfile {
  double wingArea = 34.0;       // m^2 reference area
  double cl0 = 0.0;             // symmetric supersonic airfoil (clean inverted & upright flight)
  double liftSlope = 3.4;       // CL per radian of attached flow
  double stallAlpha = 0.26;     // rad, onset of flow separation
  double postStallLift = 0.90;  // flat-plate CL amplitude (x sin 2a)
  double cd0 = 0.017;           // parasitic drag coefficient
  double inducedK = 0.095;      // CD += k CL^2
  double waveDrag = 0.06;       // transonic wave-drag peak
  double machLiftLoss = 0.24;   // fractional CL loss per Mach above 0.85
  double sideForceSlope = 1.8;  // CY per radian of sideslip (keel bite)
  double pitchStability = 0.030;// rad/s^2 per kPa per rad of excess alpha
  double yawStability = 0.095;  // rad/s^2 per kPa per rad of sideslip (weathercock)
  double rateDamping = 0.0055;  // 1/s per kPa aerodynamic rate damping
};

inline AeroProfile mix(const AeroProfile &a, const AeroProfile &b, double t) {
  using scout_math::lerp;
  AeroProfile p;
  p.wingArea = lerp(a.wingArea, b.wingArea, t);
  p.cl0 = lerp(a.cl0, b.cl0, t);
  p.liftSlope = lerp(a.liftSlope, b.liftSlope, t);
  p.stallAlpha = lerp(a.stallAlpha, b.stallAlpha, t);
  p.postStallLift = lerp(a.postStallLift, b.postStallLift, t);
  p.cd0 = lerp(a.cd0, b.cd0, t);
  p.inducedK = lerp(a.inducedK, b.inducedK, t);
  p.waveDrag = lerp(a.waveDrag, b.waveDrag, t);
  p.machLiftLoss = lerp(a.machLiftLoss, b.machLiftLoss, t);
  p.sideForceSlope = lerp(a.sideForceSlope, b.sideForceSlope, t);
  p.pitchStability = lerp(a.pitchStability, b.pitchStability, t);
  p.yawStability = lerp(a.yawStability, b.yawStability, t);
  p.rateDamping = lerp(a.rateDamping, b.rateDamping, t);
  return p;
}

inline AeroProfile closedFoilAero() { return {}; }
inline AeroProfile openFoilAero() {
  AeroProfile p;
  p.wingArea = 46.0;
  p.cl0 = 0.0;
  p.liftSlope = 4.8;
  p.stallAlpha = 0.33;
  p.postStallLift = 1.10;
  p.cd0 = 0.033;
  p.inducedK = 0.065;
  p.waveDrag = 0.13;
  p.machLiftLoss = 0.32;
  p.sideForceSlope = 3.4;
  p.pitchStability = 0.052;
  p.yawStability = 0.160;
  p.rateDamping = 0.0095;
  return p;
}

struct ScoutConfig {
  using Axis = planet::Axis;

  // Mass and propulsion. Thrust in newtons.
  double mass = 18000.0;
  double mainThrust = 1.35e6;     // ~7.6 g aft main engines (sea level rating)
  double retroThrust = 6.2e5;     // ~3.5 g forward-facing retros
  double strafeThrust = 4.4e5;    // ~2.5 g lateral RCS
  double heaveUpThrust = 1.6e5;   // ~0.9 g ventral RCS: holds hover in thin air only
  double heaveDownThrust = 3.2e5; // ~1.8 g dorsal RCS
  double vtolThrust = 5.6e5;      // ~3.2 g vectored nacelle lift at full VTOL
  double vacuumDriveMultiplier = 2.2; // main drive output above the atmosphere
  double atmoMainEfficiency = 0.86;   // main engine output at sea-level density
  double atmoThrusterEfficiency = 0.72; // RCS output at sea-level density
  double vtolMainShare = 0.75;    // fraction of main thrust vectored down at full VTOL
  double boostThrustMultiplier = 1.5;
  double boostSpeedMultiplier = 1.3;
  double boostDrainPerSec = 0.18;
  double boostRechargePerSec = 0.09;
  double boostRechargeDelay = 1.4;

  // Planet, gravity and atmosphere.
  double planetRadius = planet::radius;
  double g0 = planet::world.seed.surfaceGravity;               // surface gravity, falls off as (R/r)^2
  double seaLevelDensity = 1.225 * planet::world.seed.atmosphereDensity; // kg/m^3
  double scaleHeight = planet::world.seed.atmosphereScaleHeight;
  double atmosphereTop = 1000. * planet::world.airTopKm;
  double atmosphereFade = 6000. * planet::world.heightRatio; // smooth cutoff width below the top
  double seaLevelSoundSpeed = 340.0;
  double stratosphereSoundSpeed = 295.0;
  double tropopause = 11000.0;
  double reentryFloor = 12000.0;

  // Speed-limiter envelope (m/s at speedLimiter = 1). Interpolated in log
  // space between the low and high envelope altitudes.
  double atmoMaxSpeedClosed = 420.0;
  double atmoMaxSpeedOpen = 300.0;
  double orbitalMaxSpeed = 9000.0;
  double envelopeLowAlt = 1500.0;
  double envelopeHighAlt = 80000.0;
  double reverseFraction = 0.35;
  double lateralFraction = 0.3;
  double lateralMin = 25.0;
  double lateralMax = 600.0;
  double vtolMaxForward = 90.0;
  double vtolMaxVertical = 14.0;
  double dockingApproachSpeed = 60.0; // limiter cap close to the mothership
  double dockingZoneRadius = 5000.0;
  double shipFrameInner = 2000.0;     // IFCS reference frame = mothership inside this
  double shipFrameOuter = 8000.0;     // and blends to the planet frame by here

  // IFCS.
  double ifcsTauAtmo = 0.36;
  double ifcsTauVacuum = 1.1;
  double spacebrakeTau = 0.45;
  double gSafeAtmo = 9.0;   // linear and turn G limit in air
  double gSafeVacuum = 24.0;// linear G limit in vacuum (inertial dampers)
  double angularRateGain = 7.0;
  double angularRateGainAtmo = 11.5;
  double maxAngularRate = 6.0;
  Axis maxRateClosed{1.4, 0.9, 2.6}; // rad/s pitch, yaw, roll
  Axis maxRateOpen{1.9, 1.25, 3.4};
  Axis angularAccelClosed{4.5, 3.0, 7.0}; // RCS rad/s^2
  Axis angularAccelOpen{6.5, 4.5, 10.0};
  Axis aeroAuthorityClosed{3.2, 1.3, 4.8}; // extra rad/s^2 at aeroAuthorityQ
  Axis aeroAuthorityOpen{5.4, 2.1, 7.8};
  double aeroAuthorityQ = 18.0; // kPa
  double autoLevelGain = 1.6;

  // Aerodynamics.
  AeroProfile closedAero = closedFoilAero();
  AeroProfile openAero = openFoilAero();
  double turbulenceAccel = 2.5;   // m/s^2 at full turbulence
  double turbulenceAngular = 0.35;// rad/s^2 at full turbulence

  // Thermal.
  double heatRefSpeed = 1200.0;
  double heatMachStart = 2.2;
  double heatMachFull = 5.0;
  double heatGain = 0.12;
  double coolBase = 0.05;
  double coolAir = 0.22;
  double openCoolMultiplier = 2.2;
  double openHeatMultiplier = 1.1;

  // Rig animation travel times (seconds).
  double sFoilTime = 0.9;
  double vtolTime = 1.2;
  double gearTime = 1.6;

  // Landing gear (3-point) and hull contact.
  double hullBottom = 1.1;  // belly below the centre of mass
  double gearLength = 1.5;  // extra extension below the belly
  double strutTravel = 0.55;
  double strutStiffness = 2.4e5;  // N/m per strut
  double strutDamping = 7.0e4;    // N s/m per strut
  double bottomOutStiffness = 12.0;
  std::array<Axis, 3> gearPoints{{{0.0, 0.0, -4.2}, {-2.3, 0.0, 1.8}, {2.3, 0.0, 1.8}}};
  double groundFriction = 0.8;
  double groundAlignStiffness = 10.0;
  double groundAlignDamping = 5.0;
  double groundEffectHeight = 18.0;
  double groundEffectAccel = 1.2;
  double landingSlopeMax = 0.35;
  double settleTime = 0.5;
  double liftoffHopTime = 1.2;
  double liftoffHopSpeed = 3.0;
  double flareHeight = 40.0;
  double hullRestitution = 0.14;
  double hullFriction = 0.4;
  double autoVtolAltitude = 600.0;
  double autoVtolSpeed = 110.0;

  // Docking.
  double dockingRange = 120.0;
  double dockingMaxRelSpeed = 18.0;
  double separationSpeed = 5.0;
  double separationTime = 1.6;
  double undockCooldown = 2.0;

  double maxSubstep = 1.0 / 120.0;
  double maxStep = 0.25;
};

// ---- Environment helpers -------------------------------------------------

// Normalized air density: 1 at sea level, 0 above the atmosphere top.
inline double airDensityRatio(double altASL, const ScoutConfig &c = {}) {
  if (altASL >= c.atmosphereTop)
    return 0.0;
  const double cutoff =
      1.0 - scout_math::smoothstep(c.atmosphereTop - c.atmosphereFade, c.atmosphereTop, altASL);
  return std::exp(-std::max(altASL, -1000.0) / c.scaleHeight) * cutoff;
}

inline double speedOfSound(double altASL, const ScoutConfig &c = {}) {
  return scout_math::lerp(c.seaLevelSoundSpeed, c.stratosphereSoundSpeed,
                          scout_math::smoothstep(0.0, c.tropopause, altASL));
}

inline double gravityAt(double radius, const ScoutConfig &c = {}) {
  const double k = c.planetRadius / std::max(radius, 1.0);
  return c.g0 * k * k;
}

inline planet::Axis gravityVector(planet::Axis pos, const ScoutConfig &c = {}) {
  const double r = scout_math::length(pos);
  return scout_math::normalizedOr(pos, {0, 1, 0}) * -gravityAt(r, c);
}

// Speed-limiter envelope at speedLimiter = 1 (m/s): ~420 m/s in dense air,
// ~2 km/s at the edge of space, 9 km/s in high orbit.
inline double speedEnvelope(double altASL, double sFoilDeploy, const ScoutConfig &c = {}) {
  const double atmo = scout_math::lerp(c.atmoMaxSpeedClosed, c.atmoMaxSpeedOpen, sFoilDeploy);
  const double t = scout_math::smoothstep(c.envelopeLowAlt, c.envelopeHighAlt, altASL);
  return atmo * std::pow(c.orbitalMaxSpeed / atmo, t);
}

// ---- Mothership ----------------------------------------------------------

inline planet::Axis dockingPortWorldPos(const MothershipState &ship) {
  return ship.position + ship.orientation.rotate(ship.bayLocalOffset);
}

struct DockingStatus {
  double distance = 0.0;      // scout to docking port, metres
  double relativeSpeed = 0.0; // m/s
  bool inRange = false;
};

inline DockingStatus dockingStatus(const MothershipState &ship, planet::Axis scoutPos,
                                   planet::Axis scoutVel, const ScoutConfig &c = {}) {
  DockingStatus s;
  s.distance = scout_math::length(scoutPos - dockingPortWorldPos(ship));
  s.relativeSpeed = scout_math::length(scoutVel - ship.velocity);
  s.inRange = s.distance < c.dockingRange && s.relativeSpeed < c.dockingMaxRelSpeed;
  return s;
}

struct MothershipConfig {
  // Station-keeping anchor over Brackwater Reach (scanner landmark location).
  planet::Axis anchorDirection =
      scout_math::normalizedOr(planet::axis(planet::patchDirection(2350.0, 9900.0)), {0, 1, 0});
  planet::Axis headingHint{0.0, 0.0, -1.0};
  double altitude = 95000.0;
  bool orbiting = false;            // false: gentle stationary anchor
  planet::Axis orbitPole{1.0, 0.0, 0.0}; // orbit normal when orbiting (inclined allowed)
  double orbitAngularRate = 0.0;    // rad/s; 0 means the circular rate for this altitude
  double bobAmplitude = 3.0;        // metres of slow radial station-keeping drift
  double bobPeriod = 36.0;
  double beaconPeriod = 1.8;
};

class MothershipController {
public:
  explicit MothershipController(MothershipConfig config = {}, ScoutConfig scout = {})
      : cfg_(config), scout_(scout) {}

  const MothershipConfig &config() const { return cfg_; }
  double time() const { return time_; }

  MothershipState reset() {
    time_ = 0.0;
    MothershipState s;
    evaluate(s);
    return s;
  }

  void update(double dt, MothershipState &s) {
    time_ += std::max(0.0, dt);
    evaluate(s);
  }

  // Circular orbital angular rate at the configured altitude.
  double circularRate() const {
    const double r = scout_.planetRadius + cfg_.altitude;
    return std::sqrt(gravityAt(r, scout_) / r);
  }

private:
  void evaluate(MothershipState &s) const {
    using namespace scout_math;
    const double r0 = scout_.planetRadius + cfg_.altitude;
    const double w = 2.0 * planet::pi / std::max(cfg_.bobPeriod, 1.0);
    const double bob = cfg_.bobAmplitude * std::sin(w * time_);
    const double bobRate = cfg_.bobAmplitude * w * std::cos(w * time_);
    Axis radial = normalizedOr(cfg_.anchorDirection, {0, 1, 0});
    Axis forward{0, 0, -1};
    Axis velocity{0, 0, 0};
    if (cfg_.orbiting) {
      const Axis pole = normalizedOr(cfg_.orbitPole, {1, 0, 0});
      Axis start = normalizedOr(reject(radial, pole), normalizedOr(reject({0, 1, 0}, pole), {0, 0, 1}));
      const double rate = cfg_.orbitAngularRate != 0.0 ? cfg_.orbitAngularRate : circularRate();
      const double angle = rate * time_;
      const Axis along = planet::wedge(pole, start);
      radial = start * std::cos(angle) + along * std::sin(angle);
      forward = normalizedOr(planet::wedge(pole, radial) * (rate >= 0 ? 1.0 : -1.0), along);
      velocity = forward * (std::abs(rate) * (r0 + bob));
    } else {
      forward = normalizedOr(reject(cfg_.headingHint, radial),
                             normalizedOr(reject({0, 0, -1}, radial), {1, 0, 0}));
    }
    const Axis right = normalizedOr(planet::wedge(forward, radial), {1, 0, 0});
    s.position = radial * (r0 + bob);
    s.velocity = velocity + radial * bobRate;
    s.orientation = QuatD::fromBasis(right, radial, forward);
    s.orbitAltitude = cfg_.altitude + bob;
    const double phase = std::fmod(time_ / std::max(cfg_.beaconPeriod, 0.1), 1.0);
    s.beaconPulse = static_cast<float>(std::pow(std::max(0.0, 1.0 - phase * 4.0), 2.0));
  }

  MothershipConfig cfg_;
  ScoutConfig scout_;
  double time_ = 0.0;
};

// ---- Air sample ----------------------------------------------------------

struct AirSample {
  double altitude = 0.0;
  double densityRatio = 0.0;
  double density = 0.0;
  double soundSpeed = 340.0;
  planet::Axis airVel{0, 0, 0};  // craft velocity relative to the air (world)
  planet::Axis airDir{0, 0, 0};
  planet::Axis airBody{0, 0, 0}; // same, body frame
  double airspeed = 0.0;
  double alpha = 0.0;
  double beta = 0.0;
  double mach = 0.0;
  double q = 0.0; // Pa
};

inline AirSample sampleAir(const ScoutConfig &c, planet::Axis pos, planet::Axis vel,
                           const QuatD &orientation, planet::Axis wind) {
  using namespace scout_math;
  AirSample a;
  a.altitude = length(pos) - c.planetRadius;
  a.densityRatio = airDensityRatio(a.altitude, c);
  a.density = a.densityRatio * c.seaLevelDensity;
  a.soundSpeed = speedOfSound(a.altitude, c);
  a.airVel = vel - wind * (a.densityRatio > 0.0 ? 1.0 : 0.0);
  a.airspeed = length(a.airVel);
  a.airDir = a.airspeed > 1e-6 ? a.airVel * (1.0 / a.airspeed) : Axis{0, 0, 0};
  a.airBody = orientation.invRotate(a.airVel);
  if (a.airspeed > 0.5) {
    a.alpha = std::atan2(-a.airBody.y, -a.airBody.z);
    a.beta = std::atan2(a.airBody.x, std::sqrt(a.airBody.y * a.airBody.y + a.airBody.z * a.airBody.z));
  }
  a.mach = a.densityRatio > 1e-7 ? a.airspeed / a.soundSpeed : 0.0;
  a.q = 0.5 * a.density * a.airspeed * a.airspeed;
  return a;
}

inline double liftCoefficient(const AeroProfile &p, double alpha, double mach) {
  const double stall = scout_math::smoothstep(p.stallAlpha, p.stallAlpha + 0.14, std::abs(alpha));
  const double attached = p.cl0 + p.liftSlope * alpha;
  const double flat = p.postStallLift * std::sin(2.0 * alpha);
  const double machLoss = 1.0 / (1.0 + p.machLiftLoss * std::max(0.0, mach - 0.85));
  return (attached * (1.0 - stall) + flat * stall) * machLoss;
}

inline double dragCoefficient(const AeroProfile &p, double cl, double alpha, double beta, double mach) {
  using scout_math::smoothstep;
  const double wave = p.waveDrag * smoothstep(0.82, 1.02, mach) / (1.0 + 0.25 * std::max(0.0, mach - 1.2));
  const double sa = std::sin(alpha), sb = std::sin(beta);
  const double aft = std::max(0.0, -std::cos(alpha));
  return p.cd0 + p.inducedK * cl * cl + wave + 1.1 * sa * sa + 0.8 * sb * sb + 0.1 * aft * aft;
}

// ---- Scout controller ----------------------------------------------------

class ScoutController {
public:
  using Axis = planet::Axis;

  explicit ScoutController(ScoutConfig config = {}) : cfg_(config) {
    resetDocked(MothershipState{});
  }

  const ScoutConfig &config() const { return cfg_; }
  ScoutConfig &config() { return cfg_; }
  const ScoutTelemetry &telemetry() const { return tel_; }
  double simTime() const { return time_; }

  // Stowed in the mothership's ventral launch bay.
  void resetDocked(const MothershipState &ship) {
    clearTransient();
    tel_.regime = FlightRegime::Docked;
    tel_.sFoilsTarget = tel_.vtolTarget = tel_.gearTarget = false;
    tel_.sFoilDeploy = tel_.vtolDeploy = tel_.gearDeploy = 0.f;
    pinToShip(ship);
    refreshTelemetry(PlanetEnvironmentSample{}, ship, 0.0);
  }

  // Quick atmospheric, canyon or orbital test spawn.
  void resetInFlight(Axis worldPos, QuatD orientation, Axis worldVel, bool sFoilsOpen) {
    clearTransient();
    pos_ = worldPos;
    vel_ = worldVel;
    q_ = orientation.normalized();
    tel_.sFoilsTarget = sFoilsOpen;
    tel_.sFoilDeploy = sFoilsOpen ? 1.f : 0.f;
    tel_.vtolTarget = tel_.gearTarget = false;
    tel_.vtolDeploy = tel_.gearDeploy = 0.f;
    const double alt = scout_math::length(pos_) - cfg_.planetRadius;
    tel_.regime = alt >= cfg_.atmosphereTop ? FlightRegime::Orbital : FlightRegime::Atmospheric;
    refreshTelemetry(PlanetEnvironmentSample{}, MothershipState{}, 0.0);
  }

  // Parked on terrain with the gear down. surfacePos is the ground point.
  void resetLanded(Axis surfacePos, Axis surfaceNormal, Axis heading) {
    using namespace scout_math;
    clearTransient();
    const Axis radial = normalizedOr(surfacePos, {0, 1, 0});
    Axis n = normalizedOr(surfaceNormal, radial);
    if (planet::inner(n, radial) < 0.2)
      n = radial;
    const Axis forward = normalizedOr(reject(heading, n), normalizedOr(reject({0, 0, -1}, n), {1, 0, 0}));
    const Axis right = normalizedOr(planet::wedge(forward, n), {1, 0, 0});
    q_ = QuatD::fromBasis(right, n, forward);
    const double staticCompression =
        std::min(cfg_.strutTravel * 0.95, cfg_.mass * gravityAt(length(surfacePos), cfg_) / (3.0 * cfg_.strutStiffness));
    landedClearance_ = cfg_.hullBottom + cfg_.gearLength - staticCompression;
    landedCompression_ = static_cast<float>(staticCompression / cfg_.strutTravel);
    landedNormal_ = n;
    pos_ = surfacePos + n * landedClearance_;
    vel_ = {0, 0, 0};
    tel_.regime = FlightRegime::Landed;
    tel_.gearTarget = true;
    tel_.gearDeploy = 1.f;
    tel_.vtolTarget = false;
    tel_.vtolDeploy = 1.f; // nacelles parked vertical, ready to lift
    tel_.sFoilsTarget = false;
    tel_.sFoilDeploy = 0.f;
    tel_.gearCompression = landedCompression_;
    wowSmoothed_ = 1.0;
    PlanetEnvironmentSample env;
    env.terrainAltitude = static_cast<float>(length(surfacePos) - cfg_.planetRadius);
    env.terrainNormal = n;
    refreshTelemetry(env, MothershipState{}, 0.0);
  }

  void setCoupled(bool coupled) { tel_.coupled = coupled; }
  void setHullTemp(float t) { tel_.hullTemp = std::clamp(t, 0.f, 1.f); }

  void step(double dt, const ScoutInput &in, const PlanetEnvironmentSample &env,
            const MothershipState &ship) {
    if (!(dt > 0.0)) {
      refreshTelemetry(env, ship, 0.0);
      return;
    }
    dt = std::min(dt, cfg_.maxStep);
    handleToggles(in, ship);
    const int count = std::max(1, static_cast<int>(std::ceil(dt / cfg_.maxSubstep - 1e-9)));
    const double h = dt / count;
    properAccelSum_ = {0, 0, 0};
    for (int i = 0; i < count; ++i)
      substep(h, in, env, ship);
    prevIn_ = in;
    refreshTelemetry(env, ship, dt);
  }

private:
  struct Frame {
    Axis radial{0, 1, 0};
    Axis n{0, 1, 0};         // terrain normal (sanitized)
    Axis groundPoint{0, 0, 0};
    double radius = 0.0;
    double altitude = 0.0;
    double agl = 0.0;
    double clearance = 0.0;  // origin distance above the terrain plane
    double slope = 0.0;
    Axis vRef{0, 0, 0};      // IFCS reference-frame velocity
    Axis vRel{0, 0, 0};
    double portDistance = 1e12;
    AirSample air;
  };

  struct GearResult {
    Axis accel{0, 0, 0};
    double loadFraction = 0.0;
    double compression = 0.0; // mean, 0..1 of travel
    double closing = 0.0;     // max closing speed of a touching strut
    int contacts = 0;
  };

  struct AeroResult {
    Axis accel{0, 0, 0};
    Axis angular{0, 0, 0};
    AeroProfile profile;
    double cl = 0.0;
  };

  void clearTransient() {
    tel_ = ScoutTelemetry{};
    pos_ = tel_.position;
    vel_ = {0, 0, 0};
    omega_ = {0, 0, 0};
    q_ = QuatD::identity();
    separationTimer_ = undockCooldown_ = liftoffTimer_ = settleTimer_ = 0.0;
    airborneTimer_ = 10.0;
    boostIdle_ = 10.0;
    wowSmoothed_ = 0.0;
    lastG_ = 1.0;
    landedClearance_ = 0.0;
    landedCompression_ = 0.f;
    landedNormal_ = {0, 1, 0};
    throttleAtLanding_ = 0.f;
    prevIn_ = ScoutInput{};
    accelSmoothed_ = {0, 0, 0};
  }

  Frame sampleFrame(const PlanetEnvironmentSample &env, const MothershipState &ship) const {
    using namespace scout_math;
    Frame f;
    f.radius = std::max(length(pos_), 1.0);
    f.radial = pos_ * (1.0 / f.radius);
    f.altitude = f.radius - cfg_.planetRadius;
    Axis n = normalizedOr(env.terrainNormal, f.radial);
    if (!finite(n) || planet::inner(n, f.radial) < 0.2)
      n = f.radial;
    f.n = n;
    f.slope = std::acos(std::clamp(planet::inner(n, f.radial), -1.0, 1.0));
    f.groundPoint = f.radial * (cfg_.planetRadius + env.terrainAltitude);
    f.agl = f.altitude - env.terrainAltitude;
    f.clearance = planet::inner(pos_ - f.groundPoint, n);
    f.portDistance = length(pos_ - dockingPortWorldPos(ship));
    const double shipDistance = length(pos_ - ship.position);
    f.vRef = ship.velocity * (1.0 - smoothstep(cfg_.shipFrameInner, cfg_.shipFrameOuter, shipDistance));
    f.vRel = vel_ - f.vRef;
    f.air = sampleAir(cfg_, pos_, vel_, q_, env.windVelocity);
    return f;
  }

  void pinToShip(const MothershipState &ship) {
    pos_ = dockingPortWorldPos(ship);
    vel_ = ship.velocity;
    q_ = ship.orientation.normalized();
    omega_ = {0, 0, 0};
  }

  void handleToggles(const ScoutInput &in, const MothershipState &ship) {
    auto edge = [](bool now, bool before) { return now && !before; };
    const bool docked = tel_.regime == FlightRegime::Docked;
    const bool landed = tel_.regime == FlightRegime::Landed;
    if (edge(in.toggleCoupled, prevIn_.toggleCoupled))
      tel_.coupled = !tel_.coupled;
    if (!docked && edge(in.toggleSFoils, prevIn_.toggleSFoils)) {
      tel_.sFoilsTarget = !tel_.sFoilsTarget;
      ++tel_.sFoilSeq;
    }
    if (!docked && edge(in.toggleVtol, prevIn_.toggleVtol))
      tel_.vtolTarget = !tel_.vtolTarget;
    if (!docked && !landed && edge(in.toggleGear, prevIn_.toggleGear)) {
      tel_.gearTarget = !tel_.gearTarget;
      ++tel_.gearSeq;
    }
    if (edge(in.toggleUndock, prevIn_.toggleUndock)) {
      if (docked) {
        undock(ship);
      } else if (!landed && undockCooldown_ <= 0.0 &&
                 dockingStatus(ship, pos_, vel_, cfg_).inRange) {
        dock(ship);
      }
    }
    if (landed) {
      const bool climb = in.heave > 0.15f || in.surge > 0.15f || std::abs(in.strafe) > 0.5f ||
                         in.throttle > throttleAtLanding_ + 0.1f;
      if (climb)
        liftOff();
    }
  }

  void undock(const MothershipState &ship) {
    pinToShip(ship);
    const Axis shipDown = ship.orientation.up() * -1.0;
    vel_ = ship.velocity + shipDown * cfg_.separationSpeed;
    tel_.regime = FlightRegime::Orbital;
    tel_.sFoilsTarget = tel_.gearTarget = tel_.vtolTarget = false;
    separationTimer_ = cfg_.separationTime;
    undockCooldown_ = cfg_.undockCooldown;
    airborneTimer_ = 10.0;
    ++tel_.undockSeq;
  }

  void dock(const MothershipState &ship) {
    tel_.regime = FlightRegime::Docked;
    tel_.sFoilsTarget = tel_.gearTarget = tel_.vtolTarget = false;
    separationTimer_ = liftoffTimer_ = settleTimer_ = 0.0;
    pinToShip(ship);
  }

  void liftOff() {
    tel_.regime = FlightRegime::HoverVTOL;
    liftoffTimer_ = cfg_.liftoffHopTime;
    vel_ = landedNormal_ * 1.5;
    settleTimer_ = 0.0;
  }

  void enterLanded(const Frame &f, const GearResult &gear, float throttle) {
    tel_.regime = FlightRegime::Landed;
    vel_ = {0, 0, 0};
    omega_ = {0, 0, 0};
    landedNormal_ = f.n;
    landedClearance_ = planet::inner(pos_ - f.groundPoint, f.n);
    landedCompression_ = static_cast<float>(gear.compression);
    throttleAtLanding_ = throttle;
    wowSmoothed_ = 1.0;
  }

  void animateRig(double h, const Frame *f) {
    using scout_math::approach;
    const bool docked = tel_.regime == FlightRegime::Docked;
    const bool landed = tel_.regime == FlightRegime::Landed;
    bool autoVtol = tel_.vtolTarget;
    if (f && tel_.gearTarget && f->agl < cfg_.autoVtolAltitude &&
        scout_math::length(scout_math::reject(f->vRel, f->radial)) < cfg_.autoVtolSpeed)
      autoVtol = true;
    if (landed && tel_.gearTarget)
      autoVtol = true;
    const double foilTarget = (!docked && tel_.sFoilsTarget) ? 1.0 : 0.0;
    const double gearTarget = (!docked && tel_.gearTarget) ? 1.0 : 0.0;
    const double vtolTarget = (!docked && autoVtol) ? 1.0 : 0.0;
    tel_.sFoilDeploy = static_cast<float>(approach(tel_.sFoilDeploy, foilTarget, h / cfg_.sFoilTime));
    tel_.gearDeploy = static_cast<float>(approach(tel_.gearDeploy, gearTarget, h / cfg_.gearTime));
    tel_.vtolDeploy = static_cast<float>(approach(tel_.vtolDeploy, vtolTarget, h / cfg_.vtolTime));
  }

  void updateBoost(double h, const ScoutInput &in) {
    const bool flying = tel_.regime != FlightRegime::Docked && tel_.regime != FlightRegime::Landed;
    tel_.boostActive = flying && in.boost && tel_.boostFuel > 0.01f;
    if (tel_.boostActive) {
      tel_.boostFuel = static_cast<float>(std::max(0.0, tel_.boostFuel - cfg_.boostDrainPerSec * h));
      boostIdle_ = 0.0;
    } else {
      boostIdle_ += h;
      if (boostIdle_ > cfg_.boostRechargeDelay)
        tel_.boostFuel = static_cast<float>(std::min(1.0, tel_.boostFuel + cfg_.boostRechargePerSec * h));
    }
  }

  void updateThermal(double h, const AirSample &air) {
    using namespace scout_math;
    const double foil = tel_.sFoilDeploy;
    const double flux = std::sqrt(air.densityRatio) * std::pow(air.airspeed / cfg_.heatRefSpeed, 3.0) *
                        smoothstep(cfg_.heatMachStart, cfg_.heatMachFull, air.mach) *
                        lerp(1.0, cfg_.openHeatMultiplier, foil);
    tel_.reentryHeat = static_cast<float>(smoothTo(tel_.reentryHeat, clamp01(flux), 0.35, h));
    const double heating = cfg_.heatGain * std::min(flux, 3.0) * (1.0 - 0.6 * tel_.hullTemp);
    const double cooling = tel_.hullTemp *
                           (cfg_.coolBase + cfg_.coolAir * std::sqrt(air.densityRatio) * (1.0 - std::min(1.0, flux))) *
                           lerp(1.0, cfg_.openCoolMultiplier, foil);
    tel_.hullTemp = static_cast<float>(clamp01(tel_.hullTemp + (heating - cooling) * h));
  }

  AeroResult computeAero(const Frame &f, const PlanetEnvironmentSample &env) const {
    using namespace scout_math;
    AeroResult r;
    r.profile = mix(cfg_.closedAero, cfg_.openAero, tel_.sFoilDeploy);
    const AirSample &a = f.air;
    if (a.densityRatio <= 0.0 || a.airspeed < 0.05)
      return r;
    const AeroProfile &p = r.profile;
    r.cl = liftCoefficient(p, a.alpha, a.mach);
    const double cd = dragCoefficient(p, r.cl, a.alpha, a.beta, a.mach);
    const double betaStall = smoothstep(0.30, 0.50, std::abs(a.beta));
    const double cy = -(p.sideForceSlope * a.beta * (1.0 - betaStall) +
                        0.60 * std::sin(2.0 * a.beta) * betaStall);
    const Axis up = q_.up(), right = q_.right();
    const Axis liftDir = normalizedOr(reject(up, a.airDir), {0, 0, 0});
    const Axis sideDir = normalizedOr(reject(right, a.airDir), {0, 0, 0});
    const double qs = a.q * p.wingArea;
    const Axis force = liftDir * (qs * r.cl) + sideDir * (qs * cy) - a.airDir * (qs * cd);
    r.accel = force * (1.0 / cfg_.mass);

    // Weathercocking: sideslip always, alpha only beyond the trim band so
    // hands-off coupled cruise does not drift.
    const double qk = a.q / 1000.0;
    const double absA = std::abs(a.alpha);
    const double excessAlpha = std::copysign(std::max(0.0, std::min(absA, 1.2) - 0.5 * p.stallAlpha), a.alpha);
    r.angular.x = -p.pitchStability * qk * excessAlpha;
    r.angular.y = -p.yawStability * qk * std::clamp(a.beta, -1.2, 1.2);
    r.angular = r.angular - Axis{omega_.x, omega_.y, 2.0 * omega_.z} * (p.rateDamping * qk);

    if (env.turbulence > 0.f) {
      const double k = env.turbulence * std::min(1.5, qk / 15.0 + 0.2);
      const Axis gust{wobble(time_, 1.0), wobble(time_, 2.7), wobble(time_, 4.1)};
      r.accel = r.accel + gust * (cfg_.turbulenceAccel * k);
      r.angular = r.angular + Axis{wobble(time_, 5.3), wobble(time_, 6.9), wobble(time_, 8.2)} *
                                  (cfg_.turbulenceAngular * k);
    }
    return r;
  }

  double gearExtension() const { return cfg_.hullBottom + cfg_.gearLength * tel_.gearDeploy; }

  GearResult computeGear(const Frame &f, double h) const {
    using namespace scout_math;
    GearResult g;
    if (tel_.gearDeploy < 0.5f)
      return g;
    const double ext = gearExtension();
    double total = 0.0, compressionSum = 0.0;
    for (const Axis &gp : cfg_.gearPoints) {
      const Axis pb{gp.x, -ext, gp.z};
      const Axis pw = pos_ + q_.rotate(pb);
      const double x = -planet::inner(pw - f.groundPoint, f.n);
      if (x <= 0.0)
        continue;
      ++g.contacts;
      const Axis pointVel = vel_ + q_.rotate(planet::wedge(omega_, pb));
      const double closing = -planet::inner(pointVel, f.n);
      double force = cfg_.strutStiffness * std::min(x, cfg_.strutTravel) + cfg_.strutDamping * closing;
      if (x > cfg_.strutTravel)
        force += cfg_.strutStiffness * cfg_.bottomOutStiffness * (x - cfg_.strutTravel) +
                 cfg_.strutDamping * std::max(0.0, closing);
      force = std::max(0.0, force);
      total += force;
      compressionSum += std::min(x, cfg_.strutTravel) / cfg_.strutTravel;
      g.closing = std::max(g.closing, closing);
    }
    if (g.contacts == 0)
      return g;
    g.compression = compressionSum / 3.0;
    g.accel = f.n * (total / cfg_.mass);
    g.loadFraction = total / (cfg_.mass * gravityAt(f.radius, cfg_));
    // Wheel brakes: Coulomb friction against sliding over the surface.
    const Axis vt = reject(vel_, f.n);
    const double vtl = length(vt);
    if (vtl > 1e-6) {
      const double decel = std::min(vtl / h, cfg_.groundFriction * total / cfg_.mass);
      g.accel = g.accel - vt * (decel / vtl);
    }
    return g;
  }

  double speedLimit(const Frame &f, const ScoutInput &in) const {
    using namespace scout_math;
    double lim = speedEnvelope(f.altitude, tel_.sFoilDeploy, cfg_) *
                 std::clamp(static_cast<double>(in.speedLimiter), 0.05, 1.0);
    if (tel_.boostActive)
      lim *= cfg_.boostSpeedMultiplier;
    const double proximity = smoothstep(400.0, cfg_.dockingZoneRadius, f.portDistance);
    return std::min(lim, lerp(cfg_.dockingApproachSpeed, lim, proximity));
  }

  // Returns body-frame thrust acceleration (m/s^2) and fills throttle telemetry.
  Axis computeThrust(const ScoutInput &in, const Frame &f, const Axis &aExternal,
                     const MothershipState &ship) {
    using namespace scout_math;
    const double m = cfg_.mass;
    const double rho = f.air.densityRatio;
    const double vacuum = 1.0 - smoothstep(0.0, 0.004, rho);
    const double atmoMain = lerp(1.0, cfg_.atmoMainEfficiency, rho);
    const double eff = lerp(1.0, cfg_.atmoThrusterEfficiency, rho);
    const double boost = tel_.boostActive ? cfg_.boostThrustMultiplier : 1.0;
    const double vtol = tel_.vtolDeploy;
    const double mainNominal =
        cfg_.mainThrust / m * lerp(atmoMain, cfg_.vacuumDriveMultiplier, vacuum) * (1.0 - cfg_.vtolMainShare * vtol);
    const double mainAcc = mainNominal * boost;
    const double retroAcc = cfg_.retroThrust / m * eff;
    const double strafeAcc = cfg_.strafeThrust / m * eff;
    const double heaveUpAcc = cfg_.heaveUpThrust / m * eff;
    const double heaveDownAcc = cfg_.heaveDownThrust / m * eff;
    const double vtolFull = cfg_.vtolThrust / m * atmoMain;
    const double vtolAcc = vtolFull * vtol;
    const bool onGear = wowSmoothed_ > 0.05;

    const double fwd = std::clamp(static_cast<double>(in.surge) + in.throttle, -1.0, 1.0);
    Axis body{0, 0, 0};
    double spool = 1.0;

    if (tel_.coupled) {
      const bool climbCmd = in.heave > 0.05f || liftoffTimer_ > 0.0;
      if (!climbCmd)
        spool = 1.0 - wowSmoothed_;
      const double lim = speedLimit(f, in);
      const double vtolW = smoothstep(0.3, 0.9, vtol);
      // Aerodynamic forward-flight blend: 0 in vacuum / VTOL / landing flare,
      // ramps to 1 at aircraft speeds in dense air so wings & gravity carry real weight.
      const double aeroFlight =
          smoothstep(0.03, 0.22, rho) * smoothstep(45.0, 105.0, f.air.airspeed) *
          (1.0 - smoothstep(0.15, 0.65, vtol)) *
          ((tel_.gearTarget && f.agl < cfg_.flareHeight) ? 0.0 : 1.0);

      double lat = std::clamp(lim * cfg_.lateralFraction, cfg_.lateralMin, cfg_.lateralMax);
      const double fwdLim = lerp(lim, std::min(lim, cfg_.vtolMaxForward), vtolW);
      const double vertLim = lerp(lat, std::min(lat, cfg_.vtolMaxVertical), vtolW);
      lat = lerp(lat, std::min(lat, 0.5 * cfg_.vtolMaxForward), vtolW);

      double targetFwd = fwd >= 0.0 ? fwd * fwdLim : fwd * fwdLim * cfg_.reverseFraction;
      // In atmospheric flight, releasing W coasts/glides with natural aero drag instead
      // of slamming retro-thrusters to stop dead in midair like a hovering space drone.
      if (aeroFlight > 0.01 && std::abs(fwd) < 0.02 && !in.spacebrake && !onGear &&
          liftoffTimer_ <= 0.0) {
        const double coastFwd = std::clamp(-f.air.airBody.z, 0.0, fwdLim);
        targetFwd = lerp(targetFwd, coastFwd, aeroFlight);
      }

      const Axis bodyTarget{in.strafe * lat * lerp(1.0, 0.22, aeroFlight),
                            in.heave * vertLim * lerp(1.0, 0.35, aeroFlight),
                            -targetFwd};
      Axis target = q_.rotate(bodyTarget);
      if (separationTimer_ > 0.0)
        target = target - ship.orientation.up() * cfg_.separationSpeed;
      double radialTarget = planet::inner(target, f.radial);
      if (liftoffTimer_ > 0.0 && radialTarget < cfg_.liftoffHopSpeed) {
        target = target + f.radial * (cfg_.liftoffHopSpeed - radialTarget);
        radialTarget = cfg_.liftoffHopSpeed;
      }
      if (tel_.gearTarget && f.agl < cfg_.flareHeight) {
        const double gearAgl = std::max(0.0, f.clearance - gearExtension());
        const double floor = -(1.2 + 0.25 * gearAgl);
        if (radialTarget < floor)
          target = target + f.radial * (floor - radialTarget);
      }
      double tau = lerp(cfg_.ifcsTauVacuum, cfg_.ifcsTauAtmo, smoothstep(0.0, 0.02, rho));
      if (in.spacebrake) {
        target = {0, 0, 0};
        tau = cfg_.spacebrakeTau;
      }
      const Axis desiredBody = q_.invRotate((target - f.vRel) * (1.0 / tau));
      const Axis extBody = q_.invRotate(aExternal);

      // In space/VTOL, IFCS cancels external forces on all axes for crisp 6DOF hold.
      // In atmospheric forward flight, stop canceling wing lift & gravity so banking
      // pulls real aerodynamic G's, wings carve the turn, and airframe feels weighty!
      const double latCancel = lerp(1.0, 0.10, aeroFlight);
      const double vertCancel = lerp(1.0, 0.15, aeroFlight);
      const double fwdCancel = (std::abs(fwd) < 0.02 && !in.spacebrake)
                                   ? lerp(1.0, 0.0, aeroFlight)
                                   : lerp(1.0, 0.85, aeroFlight);
      body.x = desiredBody.x * lerp(1.0, 0.25, aeroFlight) - extBody.x * latCancel;
      // Only damp vertical body velocity gently in atmo (wings carry the real lift/turn).
      const double vertTrack = (std::abs(in.heave) > 0.05f || in.spacebrake)
                                   ? 1.0
                                   : lerp(1.0, 0.30, aeroFlight);
      body.y = desiredBody.y * vertTrack - extBody.y * vertCancel;
      body.z = desiredBody.z - extBody.z * fwdCancel;
      // When coasting with no throttle in atmospheric flight, cut main/retro thrust cleanly.
      if (aeroFlight > 0.05 && std::abs(fwd) < 0.02 && !in.spacebrake && !onGear &&
          liftoffTimer_ <= 0.0) {
        body.z *= (1.0 - aeroFlight);
      }

      const double gSafe = lerp(cfg_.gSafeVacuum, cfg_.gSafeAtmo, smoothstep(0.0, 0.02, rho)) * cfg_.g0;
      const double effStrafe = strafeAcc * lerp(1.0, 0.32, aeroFlight);
      body.x = std::clamp(body.x, -effStrafe, effStrafe);
      body.y = std::clamp(body.y, onGear ? 0.0 : -heaveDownAcc, (heaveUpAcc + vtolAcc) * spool);
      body.z = std::clamp(body.z, -mainAcc, retroAcc);
      body = clampLength(body, gSafe);
    } else {
      body.x = in.strafe * strafeAcc;
      body.y = in.heave > 0.f ? in.heave * (heaveUpAcc + vtolAcc) : in.heave * heaveDownAcc;
      body.z = fwd > 0.0 ? -fwd * mainAcc : -fwd * retroAcc;
      if (in.spacebrake) {
        body = q_.invRotate(f.vRel * (-1.0 / cfg_.spacebrakeTau));
        body.x = std::clamp(body.x, -strafeAcc, strafeAcc);
        body.y = std::clamp(body.y, -heaveDownAcc, heaveUpAcc + vtolAcc);
        body.z = std::clamp(body.z, -mainAcc, retroAcc);
      }
    }

    // Throttle and RCS channels for VFX/audio.
    const double vtolPart = body.y > 0.0 ? std::min(body.y, vtolAcc * spool) : 0.0;
    const double rcsY = body.y - vtolPart;
    mainThrottle_ = std::clamp(std::max(0.0, -body.z) / std::max(mainNominal, 1e-6), 0.0, 1.5);
    retroThrottle_ = clamp01(std::max(0.0, body.z) / retroAcc);
    vtolThrottle_ = clamp01(vtolPart / std::max(vtolFull, 1e-6));
    rcsLinear_ = {std::clamp(body.x / strafeAcc, -1.0, 1.0),
                  std::clamp(rcsY >= 0.0 ? rcsY / heaveUpAcc : rcsY / heaveDownAcc, -1.0, 1.0),
                  std::clamp(body.z / strafeAcc, -1.0, 1.0) * 0.5};
    return body;
  }

  Axis computeAngular(const ScoutInput &in, const Frame &f, const AeroResult &aero,
                      const GearResult &gear) {
    using namespace scout_math;
    const double foil = tel_.sFoilDeploy;
    const Axis rates = lerp(cfg_.maxRateClosed, cfg_.maxRateOpen, foil);
    const double qk = f.air.q / 1000.0;
    const Axis aeroAuth = lerp(cfg_.aeroAuthorityClosed, cfg_.aeroAuthorityOpen, foil) *
                          std::min(qk / cfg_.aeroAuthorityQ, 1.5);
    const Axis rcs = lerp(cfg_.angularAccelClosed, cfg_.angularAccelOpen, foil);
    const Axis limit = rcs + aeroAuth;

    Axis target{in.pitch * rates.x, -in.yaw * rates.y, -in.roll * rates.z};
    // G-safe: in air, cap pitch and yaw rates so the turn stays under the
    // G limit, and soften further if the pilot is already over it.
    const double dens = smoothstep(0.002, 0.05, f.air.densityRatio);
    if (f.air.airspeed > 1.0 && dens > 0.0) {
      const double cap = cfg_.gSafeAtmo * cfg_.g0 / f.air.airspeed;
      const double pitchCap = lerp(rates.x, std::min(rates.x, cap), dens);
      const double yawCap = lerp(rates.y, std::min(rates.y, 0.6 * cap), dens);
      double soften = 1.0;
      if (lastG_ > cfg_.gSafeAtmo)
        soften = lerp(1.0, cfg_.gSafeAtmo / lastG_, dens);
      target.x = std::clamp(target.x, -pitchCap, pitchCap) * soften;
      target.y = std::clamp(target.y, -yawCap, yawCap) * soften;
    }
    const bool levelAssist = (in.autoLevel || (tel_.gearTarget && tel_.coupled && f.agl < 60.0)) &&
                             (f.air.densityRatio > 0.001 || tel_.regime == FlightRegime::HoverVTOL);
    if (levelAssist) {
      const Axis err = q_.invRotate(rotationBetween(q_.up(), f.radial, q_.forward()));
      if (std::abs(in.pitch) < 0.1f)
        target.x += std::clamp(cfg_.autoLevelGain * err.x, -1.0, 1.0);
      if (std::abs(in.roll) < 0.1f)
        target.z += std::clamp(cfg_.autoLevelGain * err.z, -1.0, 1.0);
    }
    const double rateGain = lerp(cfg_.angularRateGain, cfg_.angularRateGainAtmo, dens);
    Axis cmd = (target - omega_) * rateGain;
    cmd = {std::clamp(cmd.x, -limit.x, limit.x), std::clamp(cmd.y, -limit.y, limit.y),
           std::clamp(cmd.z, -limit.z, limit.z)};
    rcsAngular_ = {cmd.x / limit.x, cmd.y / limit.y, cmd.z / limit.z};
    surfaces_ = {-cmd.z / limit.z, cmd.x / limit.x, -cmd.y / limit.y}; // aileron, elevator, rudder

    Axis total = cmd + aero.angular;
    if (gear.contacts > 0) {
      const double load = std::min(1.0, gear.loadFraction);
      const Axis err = q_.invRotate(rotationBetween(q_.up(), f.n, q_.forward()));
      total.x += (cfg_.groundAlignStiffness * err.x - cfg_.groundAlignDamping * omega_.x) * load;
      total.z += (cfg_.groundAlignStiffness * err.z - cfg_.groundAlignDamping * omega_.z) * load;
      total.y += -cfg_.groundAlignDamping * omega_.y * load;
    }
    return total;
  }

  // Push hull points out of the terrain plane; skid with restitution and friction.
  void resolveHull(const PlanetEnvironmentSample &env) {
    using namespace scout_math;
    const double r = std::max(length(pos_), 1.0);
    const Axis radial = pos_ * (1.0 / r);
    Axis n = normalizedOr(env.terrainNormal, radial);
    if (!finite(n) || planet::inner(n, radial) < 0.2)
      n = radial;
    const Axis ground = radial * (cfg_.planetRadius + env.terrainAltitude);
    const double foil = tel_.sFoilDeploy;
    const double span = 4.0 + 0.6 * foil, rise = 0.3 + 1.4 * foil;
    const std::array<Axis, 9> hull{{{0.0, -0.4, -6.6},
                                    {0.0, 0.2, 5.4},
                                    {0.0, -cfg_.hullBottom, 0.5},
                                    {0.0, 1.2, 0.0},
                                    {0.0, 1.0, -2.5},
                                    {-span, rise, 2.0},
                                    {span, rise, 2.0},
                                    {-span, -rise, 2.0},
                                    {span, -rise, 2.0}}};
    double minH = std::numeric_limits<double>::infinity();
    for (const Axis &p : hull)
      minH = std::min(minH, planet::inner(pos_ + q_.rotate(p) - ground, n));
    if (minH >= 0.0)
      return;
    hullContact_ = true;
    pos_ = pos_ + n * (-minH);
    const double vn = planet::inner(vel_, n);
    if (vn < 0.0) {
      const double closing = -vn;
      const double e = closing > 2.0 ? cfg_.hullRestitution : 0.0;
      vel_ = vel_ - n * (vn * (1.0 + e));
      const Axis vt = reject(vel_, n);
      const double vtl = length(vt);
      const double jt = cfg_.hullFriction * (1.0 + e) * closing;
      if (vtl > 1e-9)
        vel_ = vel_ - vt * (std::min(jt, vtl) / vtl);
      omega_ = omega_ * 0.72;
      if (airborneTimer_ > 0.3 && closing > 0.3)
        recordTouchdown(closing);
    }
  }

  void recordTouchdown(double closing) {
    tel_.touchdownImpulse = static_cast<float>(cfg_.mass * closing / 1000.0); // kN s
    ++tel_.touchdownSeq;
  }

  void classify(const Frame &f, int gearContacts) {
    if (tel_.regime == FlightRegime::Docked || tel_.regime == FlightRegime::Landed)
      return;
    const double speed = scout_math::length(f.vRel);
    const double verticalSpeed = planet::inner(vel_, f.radial);
    if (f.altitude >= cfg_.atmosphereTop) {
      tel_.regime = FlightRegime::Orbital;
    } else if ((tel_.vtolDeploy > 0.5f || gearContacts > 0 || hullContact_) && speed < 120.0 &&
               f.agl < 1500.0) {
      tel_.regime = FlightRegime::HoverVTOL;
    } else {
      const bool wasReentry = tel_.regime == FlightRegime::Reentry;
      const double threshold = wasReentry ? 0.06 : (verticalSpeed < 0.0 ? 0.12 : 0.35);
      tel_.regime = (f.altitude > cfg_.reentryFloor && tel_.reentryHeat > threshold)
                        ? FlightRegime::Reentry
                        : FlightRegime::Atmospheric;
    }
  }

  void substep(double h, const ScoutInput &in, const PlanetEnvironmentSample &env,
               const MothershipState &ship) {
    using namespace scout_math;
    time_ += h;
    separationTimer_ = std::max(0.0, separationTimer_ - h);
    undockCooldown_ = std::max(0.0, undockCooldown_ - h);
    liftoffTimer_ = std::max(0.0, liftoffTimer_ - h);
    updateBoost(h, in);
    const Axis vStart = vel_;
    const Axis gStart = gravityVector(pos_, cfg_);

    if (tel_.regime == FlightRegime::Docked) {
      animateRig(h, nullptr);
      pinToShip(ship);
      updateThermal(h, AirSample{});
      zeroChannels();
      properAccelSum_ = properAccelSum_ + (vel_ - vStart) - gStart * h;
      return;
    }
    if (tel_.regime == FlightRegime::Landed) {
      const Frame f = sampleFrame(env, ship);
      animateRig(h, &f);
      const double clearance = planet::inner(pos_ - f.groundPoint, f.n);
      if (std::abs(clearance - landedClearance_) > 0.01)
        pos_ = pos_ + f.n * (landedClearance_ - clearance);
      vel_ = {0, 0, 0};
      omega_ = {0, 0, 0};
      wowSmoothed_ = 1.0;
      tel_.gearCompression = landedCompression_;
      updateThermal(h, f.air);
      zeroChannels();
      properAccelSum_ = properAccelSum_ + (vel_ - vStart) - gStart * h;
      return;
    }

    const Frame f = sampleFrame(env, ship);
    animateRig(h, &f);
    const AeroResult aero = computeAero(f, env);
    const Axis aGrav = gStart;
    const GearResult gear = computeGear(f, h);
    wowSmoothed_ = smoothTo(wowSmoothed_, clamp01(gear.loadFraction), 0.6, h);
    if (gear.contacts > 0 && airborneTimer_ > 0.3 && gear.closing > 0.05)
      recordTouchdown(gear.closing);
    tel_.gearCompression = static_cast<float>(smoothTo(tel_.gearCompression, gear.compression, 0.03, h));

    Axis aGround{0, 0, 0};
    const double gearAgl = f.clearance - gearExtension();
    if (gear.contacts == 0 && gearAgl < cfg_.groundEffectHeight && gearAgl > -1.0) {
      const double k = 1.0 - std::max(0.0, gearAgl) / cfg_.groundEffectHeight;
      aGround = f.n * (cfg_.groundEffectAccel * k * k * (0.2 + 0.8 * tel_.vtolDeploy));
    }

    // IFCS sees gravity, aerodynamics and gear loads; ground effect and
    // gusts are unmodelled disturbances.
    const Axis known = aGrav + aero.accel + gear.accel;
    const Axis bodyThrust = computeThrust(in, f, known, ship);
    const Axis alphaTotal = computeAngular(in, f, aero, gear);

    omega_ = clampComponents(omega_ + alphaTotal * h, cfg_.maxAngularRate);
    const double turn = length(omega_) * h;
    if (turn > 0.0)
      q_ = (q_ * QuatD::fromAxisAngle(omega_, turn)).normalized();
    const Axis aThrust = q_.rotate(bodyThrust);
    vel_ = vel_ + (known + aThrust + aGround) * h;
    pos_ = pos_ + vel_ * h;

    hullContact_ = false;
    resolveHull(env);
    if (gear.contacts > 0 || hullContact_)
      airborneTimer_ = 0.0;
    else
      airborneTimer_ += h;

    updateThermal(h, f.air);
    properAccelSum_ = properAccelSum_ + (vel_ - vStart) - aGrav * h;

    // Settle into Landed once all three struts carry the craft quietly.
    const Frame after = sampleFrame(env, ship);
    const bool idle = in.heave <= 0.05f && in.surge <= 0.05f && std::abs(in.strafe) <= 0.05f &&
                      in.throttle <= 0.05f;
    if (liftoffTimer_ <= 0.0 && gear.contacts == 3 && tel_.gearDeploy >= 0.95f && idle &&
        length(after.vRel) < 0.6 && length(omega_) < 0.25 && after.slope <= cfg_.landingSlopeMax &&
        env.waterDepth <= 0.1f) {
      settleTimer_ += h;
      if (settleTimer_ >= cfg_.settleTime) {
        enterLanded(after, gear, in.throttle);
        return;
      }
    } else {
      settleTimer_ = 0.0;
    }
    classify(after, gear.contacts);
  }

  void zeroChannels() {
    mainThrottle_ = retroThrottle_ = vtolThrottle_ = 0.0;
    rcsLinear_ = rcsAngular_ = surfaces_ = {0, 0, 0};
  }

  void refreshTelemetry(const PlanetEnvironmentSample &env, const MothershipState &ship, double dt) {
    using namespace scout_math;
    if (!finite(pos_) || !finite(vel_) || !finite(q_) || !finite(omega_)) {
      // Never hand NaNs to the renderer: freeze in place.
      vel_ = {0, 0, 0};
      omega_ = {0, 0, 0};
      if (!finite(q_))
        q_ = QuatD::identity();
      if (!finite(pos_))
        pos_ = tel_.position;
    }
    const Frame f = sampleFrame(env, ship);
    const AirSample &a = f.air;
    tel_.position = pos_;
    tel_.velocity = vel_;
    tel_.angularVel = omega_;
    tel_.orientation = q_;
    const Axis body = q_.invRotate(f.vRel);
    tel_.bodyVelocity = toV3(body);
    tel_.speed = static_cast<float>(length(f.vRel));
    tel_.forwardSpeed = static_cast<float>(-body.z);
    tel_.verticalSpeed = static_cast<float>(planet::inner(vel_, f.radial));
    tel_.altitudeASL = static_cast<float>(f.altitude);
    tel_.altitudeAGL = static_cast<float>(f.agl);
    tel_.groundSlope = static_cast<float>(f.slope);
    tel_.safeToLand = f.slope <= cfg_.landingSlopeMax && env.waterDepth <= 0.1f &&
                      length(f.vRel) < 25.0 && f.agl < 500.0;

    tel_.airDensity = static_cast<float>(a.densityRatio);
    tel_.machNumber = static_cast<float>(a.mach);
    tel_.dynamicPressure = static_cast<float>(a.q / 1000.0);
    tel_.alphaRad = static_cast<float>(a.alpha);
    tel_.betaRad = static_cast<float>(a.beta);

    if (dt > 0.0) {
      const Axis accel = q_.invRotate(properAccelSum_ * (1.0 / dt)) * (1.0 / cfg_.g0);
      accelSmoothed_ = clampComponents(lerp(accelSmoothed_, accel, 1.0 - std::exp(-dt / 0.05)), 60.0);
      lastG_ = length(accelSmoothed_);
      const double qk = a.q / 1000.0;
      const AeroProfile p = mix(cfg_.closedAero, cfg_.openAero, tel_.sFoilDeploy);
      const double absA = std::abs(a.alpha);
      const double stall = smoothstep(0.85 * p.stallAlpha, 1.4 * p.stallAlpha, absA) * std::min(1.0, qk / 4.0);
      const double transonic =
          (smoothstep(0.85, 0.98, a.mach) - smoothstep(1.05, 1.25, a.mach)) * std::min(1.0, qk / 10.0) * 0.5;
      const double turb = env.turbulence * std::min(1.0, qk / 5.0) * 0.5;
      const double buffet = clamp01(stall + transonic + 0.7 * tel_.reentryHeat + turb);
      tel_.aeroBuffet = static_cast<float>(smoothTo(tel_.aeroBuffet, buffet, 0.1, dt));
      const double contrail = env.humidity * smoothstep(0.02, 0.15, a.densityRatio) *
                              clamp01(std::max(smoothstep(2.5, 6.0, lastG_), 0.55 * smoothstep(180.0, 420.0, a.airspeed))) *
                              (1.0 - tel_.reentryHeat);
      tel_.contrailIntensity = static_cast<float>(smoothTo(tel_.contrailIntensity, contrail, 0.2, dt));
      const double tint = std::max(0.85 * tel_.reentryHeat, 0.15 * (1.0 - a.densityRatio));
      tel_.canopyTint = static_cast<float>(smoothTo(tel_.canopyTint, tint, 0.3, dt));
      const double k = 1.0 - std::exp(-dt / 0.06);
      tel_.mainThrottle = static_cast<float>(lerp(tel_.mainThrottle, mainThrottle_, k));
      tel_.retroThrottle = static_cast<float>(lerp(tel_.retroThrottle, retroThrottle_, k));
      tel_.vtolThrottle = static_cast<float>(lerp(tel_.vtolThrottle, vtolThrottle_, k));
      tel_.rcsLinear = toV3(rcsLinear_);
      tel_.rcsAngular = toV3(rcsAngular_);
      tel_.aileron = static_cast<float>(lerp(tel_.aileron, surfaces_.x, k));
      tel_.elevator = static_cast<float>(lerp(tel_.elevator, surfaces_.y, k));
      tel_.rudder = static_cast<float>(lerp(tel_.rudder, surfaces_.z, k));
    }
    tel_.localAccelG = toV3(accelSmoothed_);
    tel_.spacebrakeActive = prevIn_.spacebrake && tel_.regime != FlightRegime::Docked &&
                            tel_.regime != FlightRegime::Landed;

    const Axis toShip = ship.position - pos_;
    tel_.mothershipDistKm = static_cast<float>(length(toShip) / 1000.0);
    tel_.mothershipDirWorld = toV3(normalizedOr(toShip, f.radial));
    tel_.inDockingRange = tel_.regime != FlightRegime::Docked && dockingStatus(ship, pos_, vel_, cfg_).inRange;
  }

  ScoutConfig cfg_;
  ScoutTelemetry tel_;
  Axis pos_{0, planet::radius + 95000.0, 0};
  Axis vel_{0, 0, 0};
  Axis omega_{0, 0, 0}; // body frame rad/s
  QuatD q_ = QuatD::identity();
  double time_ = 0.0;
  double separationTimer_ = 0.0, undockCooldown_ = 0.0, liftoffTimer_ = 0.0;
  double settleTimer_ = 0.0, airborneTimer_ = 10.0, boostIdle_ = 10.0;
  double wowSmoothed_ = 0.0, lastG_ = 1.0;
  double landedClearance_ = 0.0;
  Axis landedNormal_{0, 1, 0};
  float landedCompression_ = 0.f, throttleAtLanding_ = 0.f;
  bool hullContact_ = false;
  ScoutInput prevIn_;
  Axis properAccelSum_{0, 0, 0};
  Axis accelSmoothed_{0, 0, 0};
  double mainThrottle_ = 0.0, retroThrottle_ = 0.0, vtolThrottle_ = 0.0;
  Axis rcsLinear_{0, 0, 0}, rcsAngular_{0, 0, 0}, surfaces_{0, 0, 0};
};

} // namespace orbital_scout
