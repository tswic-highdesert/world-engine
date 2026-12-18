#pragma once
#include "scout_types.hpp"
#include <functional>

namespace orbital_scout {

enum class CameraMode { Cockpit, Chase, OrbitInspect };

struct CameraPose {
  planet::Axis eyeD{};
  V3 forward{0, 0, -1}, right{1, 0, 0}, up{0, 1, 0};
  float fovRad = float(58 * planet::pi / 180);
  float rollShake = 0; // Radians, already included in the basis.
};

struct ScoutCameraInput {
  // Mouse displacement since the last frame, in radians. Positive = right/up.
  double yawDelta = 0, pitchDelta = 0;
  bool freeLook = false;
  double zoomStops = 0; // Positive scroll pulls the inspection camera back.
};

class ScoutCamera {
  using Axis = planet::Axis;
  static constexpr double degree = planet::pi / 180;
  CameraMode mode_ = CameraMode::Chase;
  CameraPose pose_;
  bool cut = true;
  double clock = 0, lookYaw = 0, lookPitch = 0, desiredYaw = 0,
         desiredPitch = 0;
  double orbitRadius = 28, jolt = 0, turn = 0, roll = 0;
  std::uint32_t touchdown = 0;
  Axis head{}, boom{}, boomVelocity{};
  QuatD chaseAttitude{};

  static double response(double rate, double dt) {
    return -std::expm1(-rate * dt);
  }

  void externalPose(Axis eye, Axis target, Axis up, Axis rightHint,
                    const ScoutTelemetry &t,
                    const std::function<double(V3)> &floorAt) {
    const Axis radial = planet::normalized(eye);
    const double terrain =
        floorAt ? floorAt(radial.render()) : t.altitudeASL - t.altitudeAGL;
    const double minRadius = planet::radius + terrain + planet::eyeClearance;
    if (planet::inner(eye, eye) < minRadius * minRadius)
      eye = radial * minRadius;
    Axis sight = target - eye;
    if (planet::inner(sight, sight) < 1e-8)
      sight = t.orientation.forward();
    const Axis forward = planet::normalized(sight);
    Axis right = planet::wedge(forward, up);
    if (planet::inner(right, right) < 1e-8)
      right = rightHint - forward * planet::inner(rightHint, forward);
    if (planet::inner(right, right) < 1e-8)
      right = planet::wedge(forward, std::abs(forward.y) < .9 ? Axis{0, 1, 0}
                                                              : Axis{1, 0, 0});
    right = planet::normalized(right);
    pose_.eyeD = eye;
    pose_.forward = forward.render();
    pose_.right = right.render();
    pose_.up = planet::wedge(right, forward).render();
  }

public:
  Axis cockpitEye{0, 1.05, -2.4};
  CameraMode mode() const { return mode_; }
  const CameraPose &pose() const { return pose_; }
  void setMode(CameraMode next) {
    if (next == mode_)
      return;
    mode_ = next;
    cut = true;
    desiredYaw = lookYaw = next == CameraMode::OrbitInspect ? .53 : 0.;
    desiredPitch = lookPitch = next == CameraMode::OrbitInspect ? .24 : 0.;
  }
  void cycleMode() {
    setMode(mode_ == CameraMode::Cockpit ? CameraMode::Chase
            : mode_ == CameraMode::Chase ? CameraMode::OrbitInspect
                                         : CameraMode::Cockpit);
  }

  // Supply PlanetScene::floorAt (metres ASL at the eye's radial direction)
  // for exact clearance on hilly terrain. Telemetry supplies a local flat
  // fallback.
  const CameraPose &update(double dt, const ScoutTelemetry &t,
                           const ScoutCameraInput &input = {},
                           const std::function<double(V3)> &floorAt = {}) {
    dt = std::clamp(dt, 0., .25);
    clock = std::fmod(clock + dt, 200 * planet::pi);
    const QuatD body = t.orientation.normalized();
    const Axis up = body.up(), forward = body.forward();
    const double speedKick = std::clamp(t.speed / 2200., 0., 1.);
    double fov = 58;
    pose_.rollShake = 0;
    if (mode_ == CameraMode::Cockpit) {
      if (input.freeLook) {
        desiredYaw = std::clamp(desiredYaw + input.yawDelta, -125 * degree,
                                125 * degree);
        desiredPitch = std::clamp(desiredPitch + input.pitchDelta, -72 * degree,
                                  78 * degree);
      } else {
        desiredYaw = desiredPitch = 0;
      }
      const double follow = response(input.freeLook ? 20 : 7, dt);
      lookYaw += (desiredYaw - lookYaw) * follow;
      lookPitch += (desiredPitch - lookPitch) * follow;
      const auto displacement = [](float g) {
        return -.018 * std::clamp(double(g), -5., 5.);
      };
      const Axis headTarget{displacement(t.localAccelG.x),
                            displacement(t.localAccelG.y),
                            displacement(t.localAccelG.z)};
      head = head + (headTarget - head) * response(8, dt);
      turn += (std::clamp(t.angularVel.y * .10, -.12, .12) - turn) *
              response(7, dt);
      roll += (std::clamp(t.angularVel.z * .045, -.075, .075) - roll) *
              response(6, dt);
      jolt *= std::exp(-12 * dt);
      if (!cut && t.touchdownSeq != touchdown)
        jolt = .035 + .09 * std::clamp(double(t.touchdownImpulse), 0., 1.);
      const double buffet =
          std::clamp(.8 * t.aeroBuffet + .35 * t.reentryHeat, 0., 1.);
      const double shake =
          buffet * (.003 * std::sin(73 * clock) + .002 * std::sin(49 * clock));
      pose_.rollShake = float(shake);
      const QuatD look =
          body * QuatD::fromAxisAngle({0, 1, 0}, turn - lookYaw) *
          QuatD::fromAxisAngle({1, 0, 0}, lookPitch + shake - jolt * .14) *
          QuatD::fromAxisAngle({0, 0, 1}, roll + shake);
      pose_.eyeD = t.position + body.rotate(cockpitEye + head +
                                            Axis{0, shake * 3 - jolt, 0});
      pose_.forward = look.forward().render();
      pose_.right = look.right().render();
      pose_.up = look.up().render();
      fov = 67 + 3 * speedKick;
    } else if (mode_ == CameraMode::Chase) {
      const double kick = std::max(speedKick, t.boostActive ? 1. : 0.);
      const double atmoTight = std::clamp(double(t.airDensity) * 4.0, 0., 1.);
      const double trail = 22 + 7 * kick + 3.5 * t.sFoilDeploy;
      const double attRate = 8.5 + 5.5 * atmoTight;
      chaseAttitude = cut ? body : slerp(chaseAttitude, body, response(attRate, dt));
      // Tactile G-load shift + high-q buffet tremor so banking turns feel weighty, not floaty.
      const double gShiftX = std::clamp(-double(t.localAccelG.x) * 0.22, -1.2, 1.2);
      const double gShiftY = std::clamp(-double(t.localAccelG.y - 1.f) * 0.18, -1.1, 1.1);
      const double gShiftZ = std::clamp(-double(t.localAccelG.z) * 0.22, -1.2, 1.6);
      const double buffet =
          std::clamp(.7 * t.aeroBuffet + .35 * t.reentryHeat +
                         .12 * std::clamp(t.dynamicPressure / 60.f, 0.f, 1.f),
                     0., 1.);
      const double shakeX = buffet * 0.09 * std::sin(67 * clock);
      const double shakeY = buffet * 0.09 * std::cos(53 * clock);
      const Axis target =
          chaseAttitude.rotate({gShiftX + shakeX, 5.4 + 1.8 * kick + gShiftY + shakeY,
                                trail + gShiftZ});
      if (cut) {
        boom = target;
        boomVelocity = {};
      }
      // Crisp critically damped spring in a translating craft-centred frame.
      const double springK = 14.0 + 6.0 * atmoTight;
      const Axis error = boom - target;
      const Axis c = boomVelocity + error * springK;
      const double decay = std::exp(-springK * dt);
      boom = target + (error + c * dt) * decay;
      boomVelocity = (boomVelocity - c * (springK * dt)) * decay;
      const Axis horizon = planet::normalized(t.position);
      externalPose(t.position + boom, t.position + forward * 5 + up * 0.9,
                   chaseAttitude.up() * .94 + horizon * .06,
                   chaseAttitude.right(), t, floorAt);
      fov += 16 * kick;
    } else {
      desiredYaw += input.yawDelta;
      desiredPitch = std::clamp(desiredPitch + input.pitchDelta, -89 * degree,
                                89 * degree);
      lookYaw += std::remainder(desiredYaw - lookYaw, 2 * planet::pi) *
                 response(16, dt);
      lookPitch += (desiredPitch - lookPitch) * response(16, dt);
      orbitRadius = std::clamp(
          orbitRadius * std::exp(.14 * std::clamp(input.zoomStops, -12., 12.)),
          15., 90.);
      const Axis arm{std::sin(lookYaw) * std::cos(lookPitch),
                     std::sin(lookPitch),
                     std::cos(lookYaw) * std::cos(lookPitch)};
      externalPose(t.position + body.rotate(arm) * orbitRadius, t.position, up,
                   body.right(), t, floorAt);
      fov = 49;
    }
    touchdown = t.touchdownSeq;
    pose_.fovRad +=
        float((fov * degree - pose_.fovRad) * (cut ? 1 : response(4, dt)));
    cut = false;
    return pose_;
  }
};

} // namespace orbital_scout
