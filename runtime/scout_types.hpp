#pragma once

#include "common.hpp"
#include "planet_frame.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace orbital_scout {

// Double-precision unit quaternion for gimbal-lock-free 6DOF orbital and
// atmospheric flight across the 600 km spherical planet.
// Body frame convention (right-handed OpenGL):
//   +X = starboard (right)
//   +Y = dorsal (up)
//   -Z = nose (forward), +Z = aft (main engine nozzles)
struct QuatD {
  double w = 1.0, x = 0.0, y = 0.0, z = 0.0;

  static QuatD identity() { return {1.0, 0.0, 0.0, 0.0}; }

  double norm() const { return std::sqrt(w * w + x * x + y * y + z * z); }

  QuatD normalized() const {
    const double n = norm();
    if (n < 1e-12)
      return identity();
    const double inv = 1.0 / n;
    return {w * inv, x * inv, y * inv, z * inv};
  }

  QuatD conjugate() const { return {w, -x, -y, -z}; }

  static QuatD fromAxisAngle(planet::Axis axis, double radians) {
    const double len = std::sqrt(planet::inner(axis, axis));
    if (len < 1e-12 || std::abs(radians) < 1e-12)
      return identity();
    const double half = 0.5 * radians;
    const double s = std::sin(half) / len;
    return QuatD{std::cos(half), axis.x * s, axis.y * s, axis.z * s}.normalized();
  }

  static QuatD fromBasis(planet::Axis right, planet::Axis up, planet::Axis forward) {
    // Columns of rotation matrix R = [right, up, -forward]
    const planet::Axis back = forward * -1.0;
    const double m00 = right.x, m01 = up.x, m02 = back.x;
    const double m10 = right.y, m11 = up.y, m12 = back.y;
    const double m20 = right.z, m21 = up.z, m22 = back.z;
    const double trace = m00 + m11 + m22;
    QuatD q{};
    if (trace > 0.0) {
      const double s = 2.0 * std::sqrt(trace + 1.0);
      q.w = 0.25 * s;
      q.x = (m21 - m12) / s;
      q.y = (m02 - m20) / s;
      q.z = (m10 - m01) / s;
    } else if (m00 > m11 && m00 > m22) {
      const double s = 2.0 * std::sqrt(1.0 + m00 - m11 - m22);
      q.w = (m21 - m12) / s;
      q.x = 0.25 * s;
      q.y = (m01 + m10) / s;
      q.z = (m02 + m20) / s;
    } else if (m11 > m22) {
      const double s = 2.0 * std::sqrt(1.0 + m11 - m00 - m22);
      q.w = (m02 - m20) / s;
      q.x = (m01 + m10) / s;
      q.y = 0.25 * s;
      q.z = (m12 + m21) / s;
    } else {
      const double s = 2.0 * std::sqrt(1.0 + m22 - m00 - m11);
      q.w = (m10 - m01) / s;
      q.x = (m02 + m20) / s;
      q.y = (m12 + m21) / s;
      q.z = 0.25 * s;
    }
    return q.normalized();
  }

  planet::Axis rotate(planet::Axis v) const {
    const planet::Axis qv{x, y, z};
    const planet::Axis t = planet::wedge(qv, v) * 2.0;
    return v + t * w + planet::wedge(qv, t);
  }

  planet::Axis invRotate(planet::Axis v) const { return conjugate().rotate(v); }

  planet::Axis right() const { return rotate({1.0, 0.0, 0.0}); }
  planet::Axis up() const { return rotate({0.0, 1.0, 0.0}); }
  planet::Axis forward() const { return rotate({0.0, 0.0, -1.0}); }
};

inline QuatD operator*(QuatD a, QuatD b) {
  return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
          a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
          a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
          a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}

inline QuatD slerp(QuatD a, QuatD b, double t) {
  double d = a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
  if (d < 0.0) {
    b = {-b.w, -b.x, -b.y, -b.z};
    d = -d;
  }
  if (d > 0.9995) {
    return QuatD{a.w + (b.w - a.w) * t, a.x + (b.x - a.x) * t,
                 a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t}
        .normalized();
  }
  const double theta = std::acos(std::clamp(d, -1.0, 1.0));
  const double sinTheta = std::sin(theta);
  const double wa = std::sin((1.0 - t) * theta) / sinTheta;
  const double wb = std::sin(t * theta) / sinTheta;
  return QuatD{a.w * wa + b.w * wb, a.x * wa + b.x * wb,
               a.y * wa + b.y * wb, a.z * wa + b.z * wb}
      .normalized();
}

enum class FlightRegime : std::uint8_t {
  Docked = 0,     // Attached to orbital mothership bay
  Orbital = 1,    // High/low vacuum orbit (> 42 km ASL)
  Reentry = 2,    // Upper atmosphere thermal deceleration (12..42 km ASL, high dynamic pressure)
  Atmospheric = 3,// Aerodynamic lift + air-breathing flight (< 42 km ASL)
  HoverVTOL = 4,  // Low-speed VTOL hover / ground-effect flight
  Landed = 5      // Resting on planetary terrain via landing gear
};

// Pilot input commands fed every simulation step.
struct ScoutInput {
  float pitch = 0.f;      // [-1, 1] +1 nose up
  float yaw = 0.f;        // [-1, 1] +1 yaw right
  float roll = 0.f;       // [-1, 1] +1 roll right (clockwise)
  float surge = 0.f;      // [-1, 1] forward/retro thrust request
  float strafe = 0.f;     // [-1, 1] +1 starboard strafe
  float heave = 0.f;      // [-1, 1] +1 dorsal / vertical climb
  float throttle = 0.f;   // [0, 1] persistent cruise throttle lever (optional additive)
  bool boost = false;     // Afterburner / orbital boost
  bool spacebrake = false;// All-axis retro braking
  bool autoLevel = false; // Horizon leveling assist (atmosphere/hover)

  // Edge-triggered toggles (consumed or latched by controller):
  bool toggleCoupled = false;
  bool toggleSFoils = false;
  bool toggleVtol = false;
  bool toggleGear = false;
  bool toggleUndock = false;
  bool triggerScan = false;

  // Speed limiter (Star Citizen scroll-wheel style): 0..1 normalized envelope
  float speedLimiter = 0.65f;
};

// Terrain + atmosphere environment sample supplied to the physics solver.
struct PlanetEnvironmentSample {
  float terrainAltitude = 0.f;        // metres ASL directly beneath craft
  planet::Axis terrainNormal{0, 1, 0};// world-space surface normal
  planet::Axis windVelocity{0, 0, 0}; // world-space wind m/s
  float humidity = 0.35f;             // 0..1 for wingtip condensation / contrails
  float turbulence = 0.f;             // 0..1 storm/canyon turbulence
  float waterDepth = 0.f;             // >0 if over ocean/river/lake
};

// Orbital mothership anchor state (high orbit over planet).
struct MothershipState {
  planet::Axis position{0, planet::radius + 95000.0, 0}; // metres from planet center
  planet::Axis velocity{0, 0, 0};                        // orbital velocity m/s
  QuatD orientation = QuatD::identity();
  planet::Axis bayLocalOffset{0.0, -18.0, 0.0};          // ventral launch cradle offset (m)
  double orbitAltitude = 95000.0;                        // metres ASL
  float beaconPulse = 0.f;                               // 0..1 strobe animation
};

// Full craft state & rig telemetry shared across physics, camera, HUD, VFX, audio, and future mesh rig.
struct ScoutTelemetry {
  // World-space kinematics (planet-centered, double precision metres)
  planet::Axis position{0, planet::radius + 95000.0, 0};
  planet::Axis velocity{0, 0, 0};      // world m/s
  planet::Axis angularVel{0, 0, 0};    // body-frame rad/s (x=pitch, y=yaw, z=roll)
  QuatD orientation = QuatD::identity();

  // Derived local-frame kinematics
  V3 bodyVelocity{};       // m/s in craft body frame (+X right, +Y up, -Z forward)
  V3 localAccelG{};        // G-load felt by pilot in body frame
  float speed = 0.f;       // total speed m/s
  float forwardSpeed = 0.f;// -bodyVelocity.z
  float verticalSpeed = 0.f;// radial climb rate m/s
  float altitudeASL = 95000.f; // metres above sea level
  float altitudeAGL = 95000.f; // metres above terrain beneath craft
  float groundSlope = 0.f;     // radians from level
  bool safeToLand = false;     // low slope, dry ground, low speed

  // Atmosphere & aerodynamics
  float airDensity = 0.f;      // 0 (vacuum) to 1 (sea level normalized)
  float machNumber = 0.f;      // speed / local speed of sound (0 in vacuum)
  float dynamicPressure = 0.f; // kPa
  float alphaRad = 0.f;        // angle of attack
  float betaRad = 0.f;         // sideslip
  float reentryHeat = 0.f;     // 0..1 plasma bow-shock intensity
  float hullTemp = 0.f;        // 0..1 accumulated thermal load
  float aeroBuffet = 0.f;      // 0..1 stall/reentry airframe shake
  float contrailIntensity = 0.f;// 0..1 wingtip condensation ribbons

  // Craft configuration & animated rig channels (0..1)
  FlightRegime regime = FlightRegime::Docked;
  bool coupled = true;
  bool sFoilsTarget = false;   // false = cruise/stowed, true = X-wing deployed
  bool vtolTarget = false;
  bool gearTarget = false;
  bool boostActive = false;
  bool spacebrakeActive = false;

  float sFoilDeploy = 0.f;     // 0 (closed) .. 1 (full X split, ~26 deg half-angle)
  float vtolDeploy = 0.f;      // 0 (aft) .. 1 (vertical belly thrust vector)
  float gearDeploy = 0.f;      // 0 (retracted) .. 1 (extended)
  float gearCompression = 0.f; // 0..1 oleo strut compression on ground
  float canopyTint = 0.f;      // 0..1 glare/reentry darkening
  float aileron = 0.f;         // [-1, 1] animated aero surface
  float elevator = 0.f;        // [-1, 1]
  float rudder = 0.f;          // [-1, 1]

  // Propulsion channels for VFX & audio
  float mainThrottle = 0.f;    // 0..1.5 (>1 when boosting)
  float retroThrottle = 0.f;   // 0..1
  float vtolThrottle = 0.f;    // 0..1
  float boostFuel = 1.f;       // 0..1 rechargeable capacitor
  V3 rcsLinear{};              // [-1, 1] body-frame RCS linear firing
  V3 rcsAngular{};             // [-1, 1] body-frame RCS torque firing

  // Audio/VFX discrete event counters
  float touchdownImpulse = 0.f;
  std::uint32_t touchdownSeq = 0;
  std::uint32_t sFoilSeq = 0;
  std::uint32_t gearSeq = 0;
  std::uint32_t undockSeq = 0;

  // Mothership relative vector
  float mothershipDistKm = 0.f;
  V3 mothershipDirWorld{0, 1, 0};
  bool inDockingRange = false;
};

// Survey scanner ping & discovered point of interest
struct ScanContact {
  std::string name;
  std::string biome;
  planet::Axis position{0, 0, 0}; // planet-centered metres
  float elevationM = 0.f;
  float distanceM = 0.f;
  float signalStrength = 1.f;     // 0..1 fading highlight
  bool discovered = false;
  std::uint8_t kind = 0;          // 0=landmark, 1=cave, 2=watershed, 3=anomaly, 4=mothership
};

struct SurveyScanState {
  bool pulseActive = false;
  float pulseAge = 0.f;           // seconds since trigger
  float pulseRadiusM = 0.f;       // expanding holographic ping radius
  float pulseMaxRadiusM = 18000.f;
  planet::Axis pulseOrigin{0, 0, 0};
  std::uint32_t pulseSeq = 0;
  std::string currentBiome = "High Orbit";
  std::vector<ScanContact> contacts;
};

} // namespace orbital_scout
