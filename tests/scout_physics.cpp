#include "scout_physics.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>

namespace {

using namespace orbital_scout;
using planet::Axis;
constexpr double tick = 1.0 / 60.0;
const double R = planet::radius;

#define CHECK(condition)                                                                          \
  do {                                                                                            \
    if (!(condition))                                                                             \
      throw std::runtime_error(std::string(#condition) + " at line " + std::to_string(__LINE__));   \
  } while (false)

double len(Axis a) { return std::sqrt(planet::inner(a, a)); }
Axis unitAxis(Axis a) { return a * (1.0 / len(a)); }
double lenV(V3 v) { return std::sqrt(dot(v, v)); }

bool finiteV(V3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
bool finiteA(Axis a) { return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z); }

void checkTelemetry(const ScoutTelemetry &t) {
  CHECK(finiteA(t.position) && finiteA(t.velocity) && finiteA(t.angularVel));
  const QuatD &q = t.orientation;
  CHECK(std::isfinite(q.w) && std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z));
  CHECK(std::abs(q.norm() - 1.0) < 1e-6);
  CHECK(finiteV(t.bodyVelocity) && finiteV(t.localAccelG) && finiteV(t.rcsLinear) &&
        finiteV(t.rcsAngular) && finiteV(t.mothershipDirWorld));
  const float scalars[] = {t.speed, t.forwardSpeed, t.verticalSpeed, t.altitudeASL, t.altitudeAGL,
                           t.groundSlope, t.airDensity, t.machNumber, t.dynamicPressure, t.alphaRad,
                           t.betaRad, t.reentryHeat, t.hullTemp, t.aeroBuffet, t.contrailIntensity,
                           t.sFoilDeploy, t.vtolDeploy, t.gearDeploy, t.gearCompression,
                           t.canopyTint, t.aileron, t.elevator, t.rudder, t.mainThrottle,
                           t.retroThrottle, t.vtolThrottle, t.boostFuel, t.touchdownImpulse,
                           t.mothershipDistKm};
  for (float s : scalars)
    CHECK(std::isfinite(s));
  const float unitRange[] = {t.airDensity, t.reentryHeat, t.hullTemp, t.aeroBuffet,
                             t.contrailIntensity, t.sFoilDeploy, t.vtolDeploy, t.gearDeploy,
                             t.gearCompression, t.canopyTint, t.retroThrottle, t.vtolThrottle,
                             t.boostFuel};
  for (float s : unitRange)
    CHECK(s >= 0.f && s <= 1.f);
  CHECK(t.mainThrottle >= 0.f && t.mainThrottle <= 1.5f);
}

// Flat terrain directly beneath the craft at `terrainAlt` ASL; optional tilt.
PlanetEnvironmentSample flatEnv(const ScoutController &s, double terrainAlt, Axis tilt = {0, 0, 0}) {
  PlanetEnvironmentSample env;
  env.terrainAltitude = static_cast<float>(terrainAlt);
  env.terrainNormal = unitAxis(unitAxis(s.telemetry().position) + tilt);
  return env;
}

QuatD basisFrom(Axis forward, Axis up) {
  forward = unitAxis(forward);
  up = unitAxis(up - forward * planet::inner(up, forward));
  const Axis right = unitAxis(planet::wedge(forward, up));
  return QuatD::fromBasis(right, up, forward);
}

ScoutInput pulse(ScoutInput in, bool ScoutInput::*field) {
  in.*field = true;
  return in;
}

double clearanceAbove(const ScoutController &s, const PlanetEnvironmentSample &env) {
  const Axis p = s.telemetry().position;
  const Axis ground = unitAxis(p) * (R + env.terrainAltitude);
  return planet::inner(p - ground, env.terrainNormal);
}

// (a) Docked in the ventral bay, undock with a crisp drop, redock, then fly.
void dockUndockOrbit() {
  MothershipController mc;
  MothershipState ship = mc.reset();
  CHECK(std::abs(ship.orbitAltitude - 95000.0) < 10.0);
  CHECK(std::abs(len(ship.position) - (R + 95000.0)) < 10.0);
  ScoutController s;
  s.resetDocked(ship);
  const PlanetEnvironmentSample env;
  ScoutInput in;
  for (int i = 0; i < 60; ++i) {
    mc.update(tick, ship);
    s.step(tick, in, env, ship);
  }
  CHECK(s.telemetry().regime == FlightRegime::Docked);
  CHECK(len(s.telemetry().position - dockingPortWorldPos(ship)) < 1e-6);
  CHECK(!s.telemetry().gearTarget && !s.telemetry().sFoilsTarget);
  checkTelemetry(s.telemetry());

  mc.update(tick, ship);
  s.step(tick, pulse(in, &ScoutInput::toggleUndock), env, ship);
  CHECK(s.telemetry().regime == FlightRegime::Orbital);
  CHECK(s.telemetry().undockSeq == 1);
  for (int i = 0; i < 180; ++i) {
    mc.update(tick, ship);
    s.step(tick, in, env, ship);
    checkTelemetry(s.telemetry());
  }
  const Axis shipUp = ship.orientation.up();
  const Axis offset = s.telemetry().position - dockingPortWorldPos(ship);
  CHECK(planet::inner(offset, shipUp) < -6.0); // dropped clear, below the bay
  CHECK(len(s.telemetry().velocity - ship.velocity) < 8.0);
  CHECK(s.telemetry().inDockingRange);
  CHECK(s.telemetry().regime == FlightRegime::Orbital);

  mc.update(tick, ship);
  s.step(tick, pulse(in, &ScoutInput::toggleUndock), env, ship);
  CHECK(s.telemetry().regime == FlightRegime::Docked);
  CHECK(len(s.telemetry().position - dockingPortWorldPos(ship)) < 1e-6);

  // Toggles are edge-triggered: a held key does not undock again.
  mc.update(tick, ship);
  s.step(tick, pulse(in, &ScoutInput::toggleUndock), env, ship);
  CHECK(s.telemetry().regime == FlightRegime::Docked);
  mc.update(tick, ship);
  s.step(tick, in, env, ship);
  mc.update(tick, ship);
  s.step(tick, pulse(in, &ScoutInput::toggleUndock), env, ship);
  CHECK(s.telemetry().undockSeq == 2);
  for (int i = 0; i < 150; ++i) {
    mc.update(tick, ship);
    s.step(tick, in, env, ship);
  }
  in.surge = 1.f;
  for (int i = 0; i < 1200; ++i) {
    mc.update(tick, ship);
    s.step(tick, in, env, ship);
    checkTelemetry(s.telemetry());
  }
  const auto &t = s.telemetry();
  CHECK(t.regime == FlightRegime::Orbital);
  CHECK(t.speed > 100.f);
  CHECK(t.mainThrottle > 0.1f);
  CHECK(t.mothershipDistKm > 0.8f);
  CHECK(!t.inDockingRange);
  CHECK(std::abs(t.mothershipDistKm * 1000.0 - len(ship.position - t.position)) < 1.0);

  // An orbiting mothership: the IFCS holds station in the ship's frame.
  MothershipConfig orbitCfg;
  orbitCfg.orbiting = true;
  MothershipController orbiter(orbitCfg);
  MothershipState moving = orbiter.reset();
  CHECK(len(moving.velocity) > 2000.0);
  ScoutController o;
  o.resetDocked(moving);
  orbiter.update(tick, moving);
  o.step(tick, pulse(ScoutInput{}, &ScoutInput::toggleUndock), env, moving);
  for (int i = 0; i < 240; ++i) {
    orbiter.update(tick, moving);
    o.step(tick, ScoutInput{}, env, moving);
  }
  CHECK(len(o.telemetry().velocity - moving.velocity) < 8.0);
  CHECK(o.telemetry().inDockingRange);
}

// (b) Decoupled: rotating the craft never touches the world velocity vector.
void decoupledPreservesVelocity() {
  ScoutController s;
  const Axis p0 = unitAxis({1.0, 0.2, -0.4}) * (R + 80000.0);
  const Axis v0{-300.0, 1200.0, 150.0};
  s.resetInFlight(p0, basisFrom({0, 1, 0}, unitAxis(p0)), v0, false);
  s.setCoupled(false);
  const Axis f0 = s.telemetry().orientation.forward();
  Axis p = p0, v = v0;
  const PlanetEnvironmentSample env;
  for (int i = 0; i < 600; ++i) {
    ScoutInput in;
    in.pitch = static_cast<float>(std::sin(i * 0.013));
    in.yaw = static_cast<float>(std::cos(i * 0.021));
    in.roll = 1.f;
    s.step(tick, in, env, MothershipState{});
    for (int k = 0; k < 2; ++k) {
      v = v + gravityVector(p) * (tick / 2.0);
      p = p + v * (tick / 2.0);
    }
    checkTelemetry(s.telemetry());
    CHECK(lenV(s.telemetry().rcsLinear) == 0.f);
  }
  const auto &t = s.telemetry();
  CHECK(len(t.velocity - v) < 1e-6);
  CHECK(len(t.position - p) < 1e-4);
  CHECK(std::acos(std::clamp(planet::inner(f0, t.orientation.forward()), -1.0, 1.0)) > 1.0);
  CHECK(lenV(t.rcsAngular) > 0.f);
  CHECK(t.mainThrottle < 1e-4f && t.retroThrottle < 1e-4f);
  CHECK(t.regime == FlightRegime::Orbital);
}

// (c) Pole crossings: a ballistic orbit over the pole and a coupled,
// auto-levelled low pass across it. No longitude, no gimbal lock, no NaN.
void poleCrossing() {
  {
    ScoutController s;
    const double r = R + 50000.0;
    const double theta = 12.0 * planet::pi / 180.0;
    const Axis p0{-std::sin(theta) * r, std::cos(theta) * r, 0.0};
    const double v = std::sqrt(gravityAt(r) * r);
    const Axis v0 = Axis{std::cos(theta), std::sin(theta), 0.0} * v;
    s.resetInFlight(p0, basisFrom(v0, p0), v0, false);
    s.setCoupled(false);
    double maxPolar = 0.0;
    const int steps = static_cast<int>((2.0 * theta * r / v) / tick);
    for (int i = 0; i < steps; ++i) {
      ScoutInput in;
      in.pitch = static_cast<float>(std::sin(i * 0.01));
      in.roll = static_cast<float>(std::cos(i * 0.007));
      in.yaw = 0.3f;
      s.step(tick, in, PlanetEnvironmentSample{}, MothershipState{});
      const auto &t = s.telemetry();
      checkTelemetry(t);
      maxPolar = std::max(maxPolar, t.position.y / len(t.position));
      CHECK(std::abs(t.altitudeASL - 50000.f) < 1500.f);
    }
    CHECK(maxPolar > 0.99999);
    CHECK(s.telemetry().position.x > 0.8 * std::sin(theta) * r); // came out the far side
  }
  {
    ScoutController s;
    const double r = R + 8000.0;
    const double theta = 1.0 * planet::pi / 180.0;
    const Axis p0{0.0, std::cos(theta) * r, std::sin(theta) * r};
    const Axis forward{0.0, std::sin(theta), -std::cos(theta)};
    s.resetInFlight(p0, basisFrom(forward, p0), forward * 380.0, false);
    ScoutInput in;
    in.throttle = 1.f;
    in.speedLimiter = 0.9f;
    in.autoLevel = true;
    bool crossed = false;
    for (int i = 0; i < 60 * 60; ++i) {
      s.step(tick, in, flatEnv(s, 0.0), MothershipState{});
      const auto &t = s.telemetry();
      checkTelemetry(t);
      CHECK(std::abs(t.altitudeASL - 8000.f) < 600.f);
      if (t.position.z < -0.5 * std::sin(theta) * r)
        crossed = true;
    }
    CHECK(crossed);
    CHECK(s.telemetry().regime == FlightRegime::Atmospheric);
    const Axis up = s.telemetry().orientation.up();
    CHECK(planet::inner(up, unitAxis(s.telemetry().position)) > 0.99);
  }
}

// (d) Orbital dive into the atmosphere: plasma heating, aero deceleration,
// and S-foil drag and cooling differences.
void reentryDive() {
  {
    ScoutController s;
    const double gamma = -22.0 * planet::pi / 180.0;
    const Axis p0 = Axis{0.0, 0.0, 1.0} * (R + 70000.0);
    const Axis radial{0, 0, 1}, east{1, 0, 0};
    const Axis dir = east * std::cos(gamma) + radial * std::sin(gamma);
    s.resetInFlight(p0, basisFrom(dir, radial), dir * 3000.0, false);
    s.setCoupled(false);
    double peakHeat = 0.0, peakHull = 0.0, peakG = 0.0, peakSpeed = 0.0;
    bool sawReentry = false;
    for (int i = 0; i < 60 * 150 && s.telemetry().altitudeASL > 15000.f; ++i) {
      s.step(tick, ScoutInput{}, flatEnv(s, 0.0), MothershipState{});
      const auto &t = s.telemetry();
      checkTelemetry(t);
      peakHeat = std::max(peakHeat, double(t.reentryHeat));
      peakHull = std::max(peakHull, double(t.hullTemp));
      peakSpeed = std::max(peakSpeed, double(t.speed));
      if (t.altitudeASL < 42000.f)
        peakG = std::max(peakG, double(lenV(t.localAccelG)));
      sawReentry = sawReentry || t.regime == FlightRegime::Reentry;
    }
    const auto &t = s.telemetry();
    CHECK(t.altitudeASL <= 15000.f);
    CHECK(sawReentry);
    CHECK(peakHeat > 0.5);
    CHECK(peakHull > 0.15);
    CHECK(peakG > 1.5); // pure aerodynamic load: no thrust in this dive
    CHECK(t.speed < peakSpeed - 300.0);
    CHECK(t.airDensity > 0.05f && t.dynamicPressure > 10.f && t.machNumber > 2.f);
    CHECK(t.canopyTint > 0.f && t.aeroBuffet > 0.f);
  }
  // Drag: identical hypersonic state, S-foils closed vs open.
  double speedAfter[2] = {};
  for (int open = 0; open < 2; ++open) {
    ScoutController s;
    const Axis p0 = Axis{0.0, 0.0, 1.0} * (R + 20000.0);
    s.resetInFlight(p0, basisFrom({1, 0, 0}, {0, 0, 1}), Axis{1200.0, 0.0, 0.0}, open == 1);
    s.setCoupled(false);
    for (int i = 0; i < 120; ++i)
      s.step(tick, ScoutInput{}, flatEnv(s, 0.0), MothershipState{});
    checkTelemetry(s.telemetry());
    speedAfter[open] = s.telemetry().speed;
  }
  CHECK(speedAfter[0] < 1200.0 - 5.0);
  CHECK(speedAfter[1] < speedAfter[0] - 10.0);
  // Cooling: hot hull at 6 km, open foils shed heat faster.
  float hullAfter[2] = {};
  for (int open = 0; open < 2; ++open) {
    ScoutController s;
    const Axis p0 = Axis{0.0, 0.0, 1.0} * (R + 6000.0);
    s.resetInFlight(p0, basisFrom({1, 0, 0}, {0, 0, 1}), Axis{200.0, 0.0, 0.0}, open == 1);
    s.setHullTemp(0.8f);
    s.setCoupled(false);
    for (int i = 0; i < 300; ++i)
      s.step(tick, ScoutInput{}, flatEnv(s, 0.0), MothershipState{});
    hullAfter[open] = s.telemetry().hullTemp;
  }
  CHECK(hullAfter[0] < 0.6f);
  CHECK(hullAfter[1] < hullAfter[0] - 0.08f);
}

double bankAngle(const ScoutTelemetry &t) {
  const Axis radial = unitAxis(t.position);
  return std::atan2(-planet::inner(t.orientation.right(), radial),
                    planet::inner(t.orientation.up(), radial));
}

Axis horizontalHeading(const ScoutTelemetry &t) {
  const Axis radial = unitAxis(t.position);
  const Axis f = t.orientation.forward();
  return unitAxis(f - radial * planet::inner(f, radial));
}

// (e) Coupled cruise holds speed and altitude; a banked pull turns right.
void coupledBankingTurn() {
  ScoutController s;
  const Axis p0 = unitAxis({0.3, 0.2, 1.0}) * (R + 3000.0);
  const Axis radial = unitAxis(p0);
  const Axis forward = unitAxis(planet::wedge(radial, {0, 1, 0}));
  s.resetInFlight(p0, basisFrom(forward, radial), forward * 184.0, true);
  ScoutInput in;
  in.throttle = 1.f;
  in.speedLimiter = 0.6f;
  for (int i = 0; i < 8 * 60; ++i) {
    s.step(tick, in, flatEnv(s, 0.0), MothershipState{});
    checkTelemetry(s.telemetry());
  }
  {
    const auto &t = s.telemetry();
    CHECK(t.regime == FlightRegime::Atmospheric);
    CHECK(std::abs(t.altitudeASL - 3000.f) < 40.f);
    CHECK(std::abs(t.forwardSpeed - 184.f) < 15.f);
    CHECK(t.alphaRad > 0.f && t.alphaRad < 0.2f);
    CHECK(t.coupled && t.sFoilDeploy == 1.f);
  }
  const double alt0 = s.telemetry().altitudeASL;
  const Axis h0 = horizontalHeading(s.telemetry());
  in.roll = 1.f;
  int guard = 0;
  while (bankAngle(s.telemetry()) < 55.0 * planet::pi / 180.0 && guard++ < 120)
    s.step(tick, in, flatEnv(s, 0.0), MothershipState{});
  CHECK(guard < 120);
  CHECK(s.telemetry().aileron > 0.f);
  in.roll = 0.f;
  in.pitch = 0.1f;
  double maxBuffet = 0.0;
  for (int i = 0; i < 6 * 60; ++i) {
    s.step(tick, in, flatEnv(s, 0.0), MothershipState{});
    checkTelemetry(s.telemetry());
    maxBuffet = std::max(maxBuffet, double(s.telemetry().aeroBuffet));
  }
  const auto &t = s.telemetry();
  const Axis h1 = horizontalHeading(t);
  const double turned = std::acos(std::clamp(planet::inner(h0, h1), -1.0, 1.0));
  CHECK(planet::inner(planet::wedge(h0, h1), unitAxis(t.position)) < 0.0); // right turn
  CHECK(turned > 25.0 * planet::pi / 180.0);
  CHECK(std::abs(t.altitudeASL - alt0) < 600.0);
  CHECK(maxBuffet < 0.6);
  CHECK(lenV(t.localAccelG) > 1.3f); // pulling G in the turn
  CHECK(t.regime == FlightRegime::Atmospheric);
}

// (f) VTOL descent, gear down, settle into Landed, then lift off again.
void vtolLandingAndTakeoff() {
  ScoutController s;
  const double ground = 150.0;
  const Axis radial = unitAxis({-0.2, 0.9, 0.4});
  const Axis forward = unitAxis(planet::wedge(radial, {1, 0, 0}));
  s.resetInFlight(radial * (R + ground + 300.0), basisFrom(forward, radial), {0, 0, 0}, false);
  ScoutInput in;
  s.step(tick, pulse(in, &ScoutInput::toggleGear), flatEnv(s, ground), MothershipState{});
  CHECK(s.telemetry().gearTarget && s.telemetry().gearSeq == 1);
  in.heave = -1.f;
  int landedAt = -1;
  for (int i = 0; i < 90 * 60; ++i) {
    const auto env = flatEnv(s, ground);
    s.step(tick, in, env, MothershipState{});
    const auto &t = s.telemetry();
    checkTelemetry(t);
    CHECK(clearanceAbove(s, env) > 1.0);
    if (t.altitudeAGL < 40.f)
      in.heave = -0.4f;
    if (t.regime == FlightRegime::Landed) {
      landedAt = i;
      break;
    }
  }
  CHECK(landedAt > 0);
  const auto touchdownSeq = s.telemetry().touchdownSeq;
  CHECK(touchdownSeq == 1); // one clean contact, no bounce
  CHECK(s.telemetry().touchdownImpulse > 0.f && s.telemetry().touchdownImpulse < 60.f);
  CHECK(s.telemetry().gearDeploy == 1.f && s.telemetry().vtolDeploy > 0.5f);
  CHECK(s.telemetry().gearCompression > 0.2f && s.telemetry().gearCompression < 0.8f);
  CHECK(s.telemetry().safeToLand);
  const Axis parked = s.telemetry().position;
  in = {};
  for (int i = 0; i < 180; ++i) {
    s.step(tick, in, flatEnv(s, ground), MothershipState{});
    checkTelemetry(s.telemetry());
  }
  CHECK(s.telemetry().regime == FlightRegime::Landed);
  CHECK(len(s.telemetry().position - parked) < 0.01); // no sinking or creeping
  CHECK(std::abs(s.telemetry().localAccelG.y - 1.f) < 0.05f);
  CHECK(planet::inner(s.telemetry().orientation.up(), radial) > 0.995);
  // Gear is interlocked while parked.
  s.step(tick, pulse(in, &ScoutInput::toggleGear), flatEnv(s, ground), MothershipState{});
  CHECK(s.telemetry().gearTarget);

  in.heave = 1.f;
  for (int i = 0; i < 180; ++i) {
    s.step(tick, in, flatEnv(s, ground), MothershipState{});
    checkTelemetry(s.telemetry());
  }
  CHECK(s.telemetry().regime == FlightRegime::HoverVTOL);
  CHECK(s.telemetry().altitudeAGL > 10.f);
  CHECK(s.telemetry().vtolThrottle > 0.2f);
  CHECK(s.telemetry().touchdownSeq == touchdownSeq);

  // resetLanded parks directly and lifts off with forward stick too.
  ScoutController p;
  const Axis surface = radial * (R + ground);
  p.resetLanded(surface, radial, forward);
  CHECK(p.telemetry().regime == FlightRegime::Landed);
  for (int i = 0; i < 60; ++i)
    p.step(tick, ScoutInput{}, flatEnv(p, ground), MothershipState{});
  CHECK(p.telemetry().regime == FlightRegime::Landed);
  CHECK(p.telemetry().altitudeAGL > 2.0f && p.telemetry().altitudeAGL < 2.6f);
  ScoutInput go;
  go.surge = 0.5f;
  for (int i = 0; i < 120; ++i)
    p.step(tick, go, flatEnv(p, ground), MothershipState{});
  CHECK(p.telemetry().regime != FlightRegime::Landed);
  CHECK(p.telemetry().altitudeAGL > 3.5f);
  CHECK(p.telemetry().forwardSpeed > 5.f);
}

// (g) Gear up into terrain: skid and deflect, never under the surface.
void terrainCollisionGearUp() {
  struct Case {
    Axis tilt;
    double pitch;
    double sink;
  };
  const Case cases[] = {{{0, 0, 0}, 0.0, 25.0},
                        {{0.25, 0.0, 0.2}, 0.0, 30.0},
                        {{0, 0, 0}, -0.7, 60.0}};
  for (const Case &c : cases) {
    ScoutController s;
    const double ground = 400.0;
    const Axis radial = unitAxis({0.5, 0.5, -0.7});
    const Axis east = unitAxis(planet::wedge({0, 1, 0}, radial));
    const Axis forward = east * std::cos(c.pitch) + radial * std::sin(c.pitch);
    s.resetInFlight(radial * (R + ground + 60.0), basisFrom(forward, radial),
                    east * 80.0 - radial * c.sink, false);
    s.setCoupled(false);
    ScoutInput in;
    in.heave = -0.3f;
    for (int i = 0; i < 6 * 60; ++i) {
      const auto env = flatEnv(s, ground, c.tilt);
      s.step(tick, in, env, MothershipState{});
      checkTelemetry(s.telemetry());
      CHECK(clearanceAbove(s, env) > 0.4);
    }
    const auto &t = s.telemetry();
    const auto env = flatEnv(s, ground, c.tilt);
    CHECK(t.touchdownSeq >= 1);
    CHECK(planet::inner(t.velocity, env.terrainNormal) > -0.5);
    CHECK(t.regime != FlightRegime::Landed);
    CHECK(t.gearDeploy == 0.f);
  }
}

// (h) Climb from low atmosphere back to orbit under the coupled IFCS.
void climbToOrbit() {
  ScoutController s;
  const Axis radial = unitAxis({0.0, -0.6, 0.8});
  const Axis east = unitAxis(planet::wedge(radial, {1, 0, 0}));
  const double climb = 50.0 * planet::pi / 180.0;
  const Axis forward = east * std::cos(climb) + radial * std::sin(climb);
  s.resetInFlight(radial * (R + 5000.0), basisFrom(forward, radial), forward * 300.0, false);
  ScoutInput in;
  in.surge = 1.f;
  in.throttle = 1.f;
  in.speedLimiter = 1.f;
  in.boost = true;
  bool sawAtmo = false;
  int i = 0;
  for (; i < 200 * 60 && s.telemetry().regime != FlightRegime::Orbital; ++i) {
    s.step(tick, in, flatEnv(s, 0.0), MothershipState{});
    checkTelemetry(s.telemetry());
    sawAtmo = sawAtmo || s.telemetry().regime == FlightRegime::Atmospheric;
  }
  CHECK(sawAtmo);
  CHECK(s.telemetry().regime == FlightRegime::Orbital);
  CHECK(s.telemetry().altitudeASL >= 42000.f);
  CHECK(s.telemetry().airDensity == 0.f && s.telemetry().machNumber == 0.f);
  std::cout << "      reached orbit in " << i * tick << " s at " << s.telemetry().speed << " m/s\n";
}

void environmentModel() {
  CHECK(std::abs(airDensityRatio(0.0) - 1.0) < 1e-12);
  CHECK(std::abs(airDensityRatio(6800.0) - std::exp(-1.0)) < 1e-9);
  CHECK(airDensityRatio(42000.0) == 0.0 && airDensityRatio(90000.0) == 0.0);
  CHECK(airDensityRatio(41000.0) < airDensityRatio(35000.0));
  CHECK(std::abs(gravityAt(R) - 9.81) < 1e-9);
  CHECK(std::abs(gravityAt(2.0 * R) - 9.81 / 4.0) < 1e-9);
  const double low = speedEnvelope(0.0, 0.0), open = speedEnvelope(0.0, 1.0);
  const double orbit = speedEnvelope(95000.0, 0.0);
  CHECK(std::abs(low - 420.0) < 1e-6 && std::abs(open - 300.0) < 1e-6);
  CHECK(orbit > 4500.0 && orbit < 12000.0);
  double prev = 0.0;
  for (double alt = 0.0; alt <= 100000.0; alt += 500.0) {
    const double v = speedEnvelope(alt, 0.0);
    CHECK(v >= prev);
    prev = v;
  }
}

// (i) Atmospheric weight & non-floaty feel: releasing throttle glides instead of
// slamming midair UFO brakes, banking carves via wing lift, and sideslip damps fast.
void atmosphericWeightAndGlide() {
  ScoutController s;
  const Axis radial = unitAxis({0.2, 0.9, 0.3});
  const Axis forward = unitAxis(planet::wedge(radial, {1, 0, 0}));
  s.resetInFlight(radial * (R + 2000.0), basisFrom(forward, radial), forward * 220.0, true);
  // Release W in coupled atmo flight: should coast/glide cleanly, NOT retro-brake to 0!
  for (int i = 0; i < 90; ++i) {
    s.step(tick, ScoutInput{}, flatEnv(s, 0.0), MothershipState{});
    checkTelemetry(s.telemetry());
  }
  CHECK(s.telemetry().forwardSpeed > 150.f);
  CHECK(s.telemetry().retroThrottle < 0.05f);
  // Perturb with a lateral sideslip velocity: keel + weathercock should damp beta quickly.
  const Axis right = s.telemetry().orientation.right();
  s.resetInFlight(radial * (R + 2000.0), basisFrom(forward, radial),
                  forward * 210.0 + right * 45.0, true);
  const float beta0 = std::abs(s.telemetry().betaRad);
  ScoutInput cruise;
  cruise.throttle = 0.8f;
  cruise.speedLimiter = 0.8f;
  for (int i = 0; i < 120; ++i)
    s.step(tick, cruise, flatEnv(s, 0.0), MothershipState{});
  CHECK(std::abs(s.telemetry().betaRad) < beta0 * 0.25f);
}

} // namespace

int main() {
  struct Test {
    const char *name;
    void (*run)();
  };
  const Test tests[] = {
      {"density, gravity and speed envelope", environmentModel},
      {"(a) docked, undock separation, redock, orbital flight", dockUndockOrbit},
      {"(b) decoupled rotation preserves world velocity", decoupledPreservesVelocity},
      {"(c) pole crossings without NaN or gimbal lock", poleCrossing},
      {"(d) reentry heating, drag and S-foil differences", reentryDive},
      {"(e) coupled atmospheric cruise and banking turn", coupledBankingTurn},
      {"(f) VTOL descent, gear landing, takeoff", vtolLandingAndTakeoff},
      {"(g) gear-up terrain collision safety", terrainCollisionGearUp},
      {"(h) climb back to orbit", climbToOrbit},
      {"(i) atmospheric weight, coasting glide and keel bite", atmosphericWeightAndGlide},
  };

  int failed = 0;
  for (const auto &test : tests) {
    try {
      test.run();
      std::cout << "PASS  " << test.name << '\n';
    } catch (const std::exception &e) {
      ++failed;
      std::cerr << "FAIL  " << test.name << ": " << e.what() << '\n';
    }
  }
  std::cout << std::size(tests) - std::size_t(failed) << '/' << std::size(tests) << " tests passed\n";
  return failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
