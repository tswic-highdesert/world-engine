#pragma once
// Unified planetary gameplay mode state machine, spherical spring-damped camera
// handoff blender, continuous Living World Audio listener handoff, and minimal
// context-pill HUD formatting. Pure CPU / double-precision — zero GL or SDL
// runtime dependencies so headless CTests can verify every transition pair.

#include "planet_frame.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <sstream>
#include <string>
#include <string_view>

namespace planet::modes {

enum class GameplayMode : uint8_t {
  FreeCamera = 0,
  CliffRunner,
  HumanOnFoot,
  HumanOnBike,
  OutpostEditor,
  StripMineSurvey,
  Count
};

inline constexpr size_t modeCount = static_cast<size_t>(GameplayMode::Count);

inline const char *modeName(GameplayMode mode) noexcept {
  switch (mode) {
  case GameplayMode::FreeCamera:
    return "Free Camera";
  case GameplayMode::CliffRunner:
    return "Cliff Runner";
  case GameplayMode::HumanOnFoot:
    return "Human";
  case GameplayMode::HumanOnBike:
    return "Survey Bike";
  case GameplayMode::OutpostEditor:
    return "Outpost Editor";
  case GameplayMode::StripMineSurvey:
    return "Strip Mine";
  case GameplayMode::Count:
    break;
  }
  return "Unknown";
}

inline const char *modeBadge(GameplayMode mode) noexcept {
  switch (mode) {
  case GameplayMode::FreeCamera:
    return "FREE CAM";
  case GameplayMode::CliffRunner:
    return "CLIFF RUNNER";
  case GameplayMode::HumanOnFoot:
    return "HUMAN";
  case GameplayMode::HumanOnBike:
    return "SURVEY BIKE";
  case GameplayMode::OutpostEditor:
    return "OUTPOST EDITOR";
  case GameplayMode::StripMineSurvey:
    return "STRIP MINE";
  case GameplayMode::Count:
    break;
  }
  return "MODE";
}

inline constexpr bool isEntityMode(GameplayMode mode) noexcept {
  return mode == GameplayMode::HumanOnFoot || mode == GameplayMode::HumanOnBike;
}

inline constexpr bool isEditorOrSurveyMode(GameplayMode mode) noexcept {
  return mode == GameplayMode::OutpostEditor ||
         mode == GameplayMode::StripMineSurvey;
}

inline constexpr bool showsHudPill(GameplayMode mode) noexcept {
  return mode != GameplayMode::FreeCamera;
}

// Double-precision planet-centered camera pose for floating-origin-safe blends.
struct ModeCameraPose {
  Axis eyeD{0., 6371000., 0.};
  Axis forward{0., 0., 1.};
  Axis right{1., 0., 0.};
  Axis up{0., 1., 0.};
  float fov = 1.f;
  float nearZ = 0.24f;
};

namespace detail {

inline bool finiteAxis(Axis a) noexcept {
  return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z);
}

inline double lengthAxis(Axis a) noexcept {
  return std::sqrt(inner(a, a));
}

inline Axis safeNormalized(Axis a, Axis fallback) noexcept {
  if (!finiteAxis(a))
    return fallback;
  const double len = lengthAxis(a);
  if (!(len > 1e-12) || !std::isfinite(len))
    return fallback;
  return a * (1. / len);
}

inline Axis orthogonalFallback(Axis n) noexcept {
  Axis guess = std::abs(n.z) < 0.85 ? Axis{0., 0., 1.} : Axis{0., 1., 0.};
  return safeNormalized(guess - n * inner(guess, n), Axis{1., 0., 0.});
}

inline double smoothstep(double lo, double hi, double x) noexcept {
  const double t = std::clamp((x - lo) / std::max(1e-9, hi - lo), 0., 1.);
  return t * t * (3. - 2. * t);
}

struct QuatD {
  double w = 1., x = 0., y = 0., z = 0.;
};

inline QuatD normalizeQuat(QuatD q) noexcept {
  const double n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
  if (!(n > 1e-12) || !std::isfinite(n))
    return {1., 0., 0., 0.};
  const double inv = 1. / n;
  return {q.w * inv, q.x * inv, q.y * inv, q.z * inv};
}

inline QuatD conjugateQuat(QuatD q) noexcept {
  return {q.w, -q.x, -q.y, -q.z};
}

inline double dotQuat(QuatD a, QuatD b) noexcept {
  return a.w * b.w + a.x * b.x + a.y * b.y + a.z * b.z;
}

inline QuatD mulQuat(QuatD a, QuatD b) noexcept {
  return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
          a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
          a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
          a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}

inline Axis rotateQuat(QuatD q, Axis v) noexcept {
  const Axis u{q.x, q.y, q.z};
  const Axis t = wedge(u, v) * 2.;
  return v + t * q.w + wedge(u, t);
}

// Convert right-handed camera basis (columns: right, up, -forward) into QuatD.
inline QuatD quatFromBasis(Axis right, Axis up, Axis forward) noexcept {
  const Axis back = forward * -1.;
  // Rotation matrix columns are [right, up, back].
  const double m00 = right.x, m01 = up.x, m02 = back.x;
  const double m10 = right.y, m11 = up.y, m12 = back.y;
  const double m20 = right.z, m21 = up.z, m22 = back.z;
  const double trace = m00 + m11 + m22;
  QuatD q;
  if (trace > 0.) {
    const double s = std::sqrt(trace + 1.) * 2.;
    q.w = 0.25 * s;
    q.x = (m21 - m12) / s;
    q.y = (m02 - m20) / s;
    q.z = (m10 - m01) / s;
  } else if (m00 > m11 && m00 > m22) {
    const double s = std::sqrt(1. + m00 - m11 - m22) * 2.;
    q.w = (m21 - m12) / s;
    q.x = 0.25 * s;
    q.y = (m01 + m10) / s;
    q.z = (m02 + m20) / s;
  } else if (m11 > m22) {
    const double s = std::sqrt(1. + m11 - m00 - m22) * 2.;
    q.w = (m02 - m20) / s;
    q.x = (m01 + m10) / s;
    q.y = 0.25 * s;
    q.z = (m12 + m21) / s;
  } else {
    const double s = std::sqrt(1. + m22 - m00 - m11) * 2.;
    q.w = (m10 - m01) / s;
    q.x = (m02 + m20) / s;
    q.y = (m12 + m21) / s;
    q.z = 0.25 * s;
  }
  return normalizeQuat(q);
}

inline Axis logQuat(QuatD q) noexcept {
  q = normalizeQuat(q);
  if (q.w < 0.) {
    q.w = -q.w;
    q.x = -q.x;
    q.y = -q.y;
    q.z = -q.z;
  }
  const double sinHalf = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z);
  if (sinHalf < 1e-10)
    return {q.x * 2., q.y * 2., q.z * 2.};
  const double angle = 2. * std::atan2(sinHalf, std::clamp(q.w, -1., 1.));
  const double k = angle / sinHalf;
  return {q.x * k, q.y * k, q.z * k};
}

inline QuatD expQuat(Axis rotVec) noexcept {
  if (!finiteAxis(rotVec))
    return {1., 0., 0., 0.};
  const double angle = lengthAxis(rotVec);
  if (angle < 1e-10)
    return normalizeQuat({1., 0.5 * rotVec.x, 0.5 * rotVec.y, 0.5 * rotVec.z});
  const double half = 0.5 * angle;
  const double s = std::sin(half) / angle;
  return {std::cos(half), rotVec.x * s, rotVec.y * s, rotVec.z * s};
}

// Exact closed-form critically damped second-order spring step.
inline void springStep(double &x, double &v, double omega, double dt) noexcept {
  if (!std::isfinite(x))
    x = 0.;
  if (!std::isfinite(v))
    v = 0.;
  const double e = std::exp(-omega * dt);
  const double a = x;
  const double b = v + omega * x;
  x = (a + b * dt) * e;
  v = (v - omega * b * dt) * e;
}

} // namespace detail

inline bool poseIsFinite(const ModeCameraPose &p) noexcept {
  return detail::finiteAxis(p.eyeD) && detail::finiteAxis(p.forward) &&
         detail::finiteAxis(p.right) && detail::finiteAxis(p.up) &&
         std::isfinite(p.fov) && std::isfinite(p.nearZ) && p.fov > 0.f &&
         p.nearZ > 0.f && detail::lengthAxis(p.eyeD) > 1.;
}

inline void orthonormalizePose(ModeCameraPose &p) noexcept {
  if (!detail::finiteAxis(p.eyeD) || detail::lengthAxis(p.eyeD) < 1.)
    p.eyeD = Axis{0., double(radius) + 10., 0.};
  const Axis localUp = detail::safeNormalized(p.eyeD, Axis{0., 1., 0.});
  p.forward = detail::safeNormalized(p.forward, detail::orthogonalFallback(localUp));
  Axis upGuess = detail::finiteAxis(p.up) ? p.up : localUp;
  Axis right = wedge(p.forward, upGuess);
  if (detail::lengthAxis(right) < 1e-8) {
    right = wedge(p.forward, localUp);
    if (detail::lengthAxis(right) < 1e-8)
      right = detail::orthogonalFallback(p.forward);
  }
  p.right = detail::safeNormalized(right, Axis{1., 0., 0.});
  p.up = detail::safeNormalized(wedge(p.right, p.forward), localUp);
  p.fov = std::isfinite(p.fov) ? std::clamp(p.fov, 0.20f, 2.40f) : 1.0f;
  p.nearZ = std::isfinite(p.nearZ) ? std::clamp(p.nearZ, 0.01f, 5000.f) : 0.24f;
}

// Roll angle (radians) of camera `up` relative to spherical `localUp`, around `forward`.
inline double poseRollRad(const ModeCameraPose &p) noexcept {
  const Axis localUp = detail::safeNormalized(p.eyeD, Axis{0., 1., 0.});
  const Axis fwd = detail::safeNormalized(p.forward, detail::orthogonalFallback(localUp));
  Axis levelRight = wedge(fwd, localUp);
  if (detail::lengthAxis(levelRight) < 1e-6)
    return 0.;
  levelRight = detail::safeNormalized(levelRight, Axis{1., 0., 0.});
  const Axis levelUp = detail::safeNormalized(wedge(levelRight, fwd), localUp);
  const Axis u = detail::safeNormalized(p.up, levelUp);
  // Convention matching PlanetScene::cameraBasis:
  //   up = levelUp * cos(roll) + levelRight * sin(roll)
  return std::atan2(inner(u, levelRight), inner(u, levelUp));
}

inline void flightFrameFromPose(const ModeCameraPose &pose,
                                FlightFrame &out) noexcept {
  ModeCameraPose clean = pose;
  orthonormalizePose(clean);
  const double r = detail::lengthAxis(clean.eyeD);
  out.radial = clean.eyeD * (1. / r);
  out.altitude = r - double(radius);
  const double sinPitch = std::clamp(inner(clean.forward, out.radial), -1., 1.);
  out.pitch = std::clamp(std::asin(sinPitch), -pi * 0.498, pi * 0.495);
  Axis horiz = clean.forward - out.radial * sinPitch;
  if (detail::lengthAxis(horiz) < 1e-6) {
    // Looking nearly straight up/down: recover heading from camera up/right.
    Axis fallback = sinPitch < 0. ? clean.up : (clean.up * -1.);
    horiz = fallback - out.radial * inner(fallback, out.radial);
    if (detail::lengthAxis(horiz) < 1e-6)
      horiz = detail::orthogonalFallback(out.radial);
  }
  out.heading = detail::safeNormalized(horiz, detail::orthogonalFallback(out.radial));
}

inline ModeCameraPose poseFromFlightFrame(const FlightFrame &cam,
                                          float fov = 1.f,
                                          float nearZ = 0.24f,
                                          double rollRad = 0.) noexcept {
  ModeCameraPose p;
  const Axis radial = detail::safeNormalized(cam.radial, Axis{0., 1., 0.});
  const double alt = std::isfinite(cam.altitude) ? cam.altitude : 10.;
  const double pitch =
      std::isfinite(cam.pitch) ? std::clamp(cam.pitch, -pi * 0.498, pi * 0.495) : 0.;
  Axis heading = cam.heading - radial * inner(cam.heading, radial);
  heading = detail::safeNormalized(heading, detail::orthogonalFallback(radial));
  p.eyeD = radial * (double(radius) + alt);
  p.forward = detail::safeNormalized(
      heading * std::cos(pitch) + radial * std::sin(pitch), heading);
  Axis levelRight = detail::safeNormalized(wedge(heading, radial),
                                           detail::orthogonalFallback(p.forward));
  Axis levelUp = detail::safeNormalized(wedge(levelRight, p.forward), radial);
  const double cr = std::cos(rollRad), sr = std::sin(rollRad);
  p.right = levelRight * cr - levelUp * sr;
  p.up = levelUp * cr + levelRight * sr;
  p.fov = fov;
  p.nearZ = nearZ;
  orthonormalizePose(p);
  return p;
}

template <class RF>
inline ModeCameraPose fromRenderFrame(const RF &rf) noexcept {
  ModeCameraPose p;
  p.eyeD = rf.eyeD;
  p.forward = axis(rf.forward);
  p.right = axis(rf.right);
  p.up = axis(rf.up);
  p.fov = rf.fov;
  p.nearZ = rf.nearZ;
  orthonormalizePose(p);
  return p;
}

template <class RF>
inline void applyToRenderFrame(const ModeCameraPose &p, RF &rf) noexcept {
  ModeCameraPose clean = p;
  orthonormalizePose(clean);
  rf.eyeD = clean.eyeD;
  rf.eye = clean.eyeD.render();
  rf.forward = clean.forward.render();
  rf.right = clean.right.render();
  rf.up = clean.up.render();
  rf.fov = clean.fov;
  rf.nearZ = clean.nearZ;
}

// Preserved world-space parked entity snapshot when switching away from Human/Bike.
struct ParkedEntityState {
  bool hasHuman = false;
  Axis humanDir{0., 1., 0.};
  double humanAlt = 0.;
  float humanYaw = 0.f;
  int humanPerspective = 0; // 0=3PP-Near, 1=3PP-Far, 2=1PP
  bool wasMounted = false;

  bool hasBike = false;
  Axis bikeDir{0., 1., 0.};
  double bikeAlt = 0.;
  float bikeYaw = 0.f;
};

struct InputGrabState {
  bool relativeMouse = false;
  bool leftDrag = false;
  bool rightDrag = false;
  bool gizmoDrag = false;
  bool sculptActive = false;
  bool pendingBeat = false;
  bool pendingHop = false;
};

struct ModeOverlays {
  bool outpostEditor = false;
  bool stripMineHud = false;
  bool stripMineSite = false;
  bool runnerActive = false;
  bool humanActive = false;
  bool bikeMounted = false;
  bool hideHumanHead = false;
  bool humanShadowFocus = false;
};

struct TransitionResult {
  bool changed = false;
  GameplayMode from = GameplayMode::FreeCamera;
  GameplayMode to = GameplayMode::FreeCamera;
  bool releaseRelativeMouse = false;
  bool clearDragsAndPending = false;
  bool blendCamera = false;
  bool triggerAudioCrossfade = false;
  bool preserveEntityParked = false;
  bool restoreEntityState = false;
  double blendDurationSec = 0.35;
};

// Formal mutually exclusive state machine across all 6 live planetary modes.
class ModeStateMachine {
  GameplayMode current_ = GameplayMode::FreeCamera;
  GameplayMode returnMode_ = GameplayMode::FreeCamera;
  ParkedEntityState parked_{};
  InputGrabState grabs_{};
  ModeOverlays overlays_{};
  uint64_t transitions_ = 0;

  void rebuildOverlays() noexcept {
    overlays_ = {};
    overlays_.outpostEditor = (current_ == GameplayMode::OutpostEditor);
    overlays_.stripMineHud = (current_ == GameplayMode::StripMineSurvey);
    overlays_.stripMineSite = (current_ == GameplayMode::StripMineSurvey);
    overlays_.runnerActive = (current_ == GameplayMode::CliffRunner);
    overlays_.humanActive = isEntityMode(current_);
    overlays_.bikeMounted = (current_ == GameplayMode::HumanOnBike);
    overlays_.humanShadowFocus = overlays_.humanActive;
    overlays_.hideHumanHead =
        (current_ == GameplayMode::HumanOnFoot && parked_.humanPerspective == 2);
  }

public:
  GameplayMode current() const noexcept { return current_; }
  GameplayMode returnMode() const noexcept { return returnMode_; }
  const ParkedEntityState &parked() const noexcept { return parked_; }
  ParkedEntityState &parked() noexcept { return parked_; }
  const InputGrabState &grabs() const noexcept { return grabs_; }
  InputGrabState &grabs() noexcept { return grabs_; }
  const ModeOverlays &overlays() const noexcept { return overlays_; }
  uint64_t transitionCount() const noexcept { return transitions_; }

  bool isMutuallyExclusive() const noexcept {
    const int activeModes = int(overlays_.outpostEditor) +
                            int(overlays_.stripMineSite) +
                            int(overlays_.runnerActive) +
                            int(overlays_.humanActive);
    if (current_ == GameplayMode::FreeCamera) {
      if (activeModes != 0)
        return false;
    } else if (activeModes != 1) {
      return false;
    }
    if (overlays_.bikeMounted && current_ != GameplayMode::HumanOnBike)
      return false;
    if (overlays_.hideHumanHead && !overlays_.humanActive)
      return false;
    if (overlays_.humanShadowFocus != overlays_.humanActive)
      return false;
    if (grabs_.sculptActive && current_ != GameplayMode::FreeCamera)
      return false;
    if (grabs_.gizmoDrag && current_ != GameplayMode::OutpostEditor)
      return false;
    return true;
  }

  void setInitialMode(GameplayMode mode) noexcept {
    current_ = mode;
    if (!isEditorOrSurveyMode(mode))
      returnMode_ = mode;
    grabs_ = {};
    rebuildOverlays();
  }

  void recordEntityState(Axis humanDir, double humanAlt, float humanYaw,
                         int perspective, bool mounted, bool hasBike,
                         Axis bikeDir, double bikeAlt, float bikeYaw) noexcept {
    parked_.hasHuman = true;
    parked_.humanDir = detail::safeNormalized(humanDir, Axis{0., 1., 0.});
    parked_.humanAlt = std::isfinite(humanAlt) ? humanAlt : 0.;
    parked_.humanYaw = std::isfinite(humanYaw) ? humanYaw : 0.f;
    parked_.humanPerspective = std::clamp(perspective, 0, 2);
    parked_.wasMounted = mounted;
    parked_.hasBike = hasBike;
    if (hasBike) {
      parked_.bikeDir = detail::safeNormalized(bikeDir, parked_.humanDir);
      parked_.bikeAlt = std::isfinite(bikeAlt) ? bikeAlt : parked_.humanAlt;
      parked_.bikeYaw = std::isfinite(bikeYaw) ? bikeYaw : parked_.humanYaw;
    }
    if (overlays_.humanActive)
      overlays_.hideHumanHead =
          (current_ == GameplayMode::HumanOnFoot && parked_.humanPerspective == 2);
  }

  TransitionResult transitionTo(GameplayMode next, bool allowBlend = true) noexcept {
    TransitionResult r;
    r.from = current_;
    r.to = next;
    if (next == GameplayMode::Count || next == current_)
      return r;

    const GameplayMode prev = current_;
    if (!isEditorOrSurveyMode(prev) && isEditorOrSurveyMode(next))
      returnMode_ = prev;

    // Disengage all conflicting drags, grabs, sculpt states, and pending edges.
    grabs_.relativeMouse = false;
    grabs_.leftDrag = false;
    grabs_.rightDrag = false;
    grabs_.gizmoDrag = false;
    grabs_.sculptActive = false;
    grabs_.pendingBeat = false;
    grabs_.pendingHop = false;

    r.changed = true;
    r.releaseRelativeMouse = true;
    r.clearDragsAndPending = true;
    r.blendCamera = allowBlend;
    r.triggerAudioCrossfade = true;
    r.preserveEntityParked = isEntityMode(prev) && !isEntityMode(next);
    r.restoreEntityState = !isEntityMode(prev) && isEntityMode(next) && parked_.hasHuman;
    r.blendDurationSec =
        (isEntityMode(prev) && isEntityMode(next)) ? 0.28 : 0.35;

    if (r.preserveEntityParked)
      parked_.wasMounted = (prev == GameplayMode::HumanOnBike);

    current_ = next;
    rebuildOverlays();
    ++transitions_;
    return r;
  }

  TransitionResult toggleOutpostEditor(bool allowBlend = true) noexcept {
    if (current_ == GameplayMode::OutpostEditor)
      return transitionTo(returnMode_, allowBlend);
    return transitionTo(GameplayMode::OutpostEditor, allowBlend);
  }

  TransitionResult toggleStripMine(bool allowBlend = true) noexcept {
    if (current_ == GameplayMode::StripMineSurvey)
      return transitionTo(returnMode_, allowBlend);
    return transitionTo(GameplayMode::StripMineSurvey, allowBlend);
  }

  TransitionResult toggleCliffRunner(bool allowBlend = true) noexcept {
    if (current_ == GameplayMode::CliffRunner)
      return transitionTo(GameplayMode::FreeCamera, allowBlend);
    return transitionTo(GameplayMode::CliffRunner, allowBlend);
  }

  TransitionResult cycleExplorationMode(bool allowBlend = true) noexcept {
    switch (current_) {
    case GameplayMode::FreeCamera:
      return transitionTo(GameplayMode::HumanOnFoot, allowBlend);
    case GameplayMode::HumanOnFoot:
    case GameplayMode::HumanOnBike:
      return transitionTo(GameplayMode::CliffRunner, allowBlend);
    case GameplayMode::CliffRunner:
      return transitionTo(GameplayMode::FreeCamera, allowBlend);
    case GameplayMode::OutpostEditor:
    case GameplayMode::StripMineSurvey:
      return transitionTo(returnMode_, allowBlend);
    case GameplayMode::Count:
      break;
    }
    return {};
  }

  TransitionResult syncMountState(bool mounted, bool allowBlend = true) noexcept {
    if (!isEntityMode(current_))
      return {};
    const GameplayMode desired =
        mounted ? GameplayMode::HumanOnBike : GameplayMode::HumanOnFoot;
    if (desired == current_)
      return {};
    return transitionTo(desired, allowBlend);
  }
};

// Spherical local-up aware, critically-damped spring camera handoff (~0.35 s).
// Operates in double-precision planet-centered coordinates so floating-origin
// rebases in local tangent frames cause zero discontinuity.
class ModeCameraBlender {
  bool initialized_ = false;
  bool active_ = false;
  double elapsed_ = 0.;
  double duration_ = 0.35;
  double omega_ = 14.5;

  Axis curDir_{0., 1., 0.};
  double curAlt_ = 0.;
  Axis curVelDir_{}; // tangent angular velocity (rad/s)
  double curVelAlt_ = 0.;

  detail::QuatD curQuat_{};
  Axis curAngVel_{};
  double curRoll_ = 0.;
  double curRollVel_ = 0.;
  double curFov_ = 1.;
  double curFovVel_ = 0.;
  double curLogNear_ = -1.427;
  double curLogNearVel_ = 0.;

  ModeCameraPose lastOutput_{};

  void storePose(const ModeCameraPose &pose) noexcept {
    ModeCameraPose clean = pose;
    orthonormalizePose(clean);
    const double r = detail::lengthAxis(clean.eyeD);
    curDir_ = clean.eyeD * (1. / r);
    curAlt_ = r - double(radius);
    curQuat_ = detail::quatFromBasis(clean.right, clean.up, clean.forward);
    curRoll_ = poseRollRad(clean);
    curFov_ = double(clean.fov);
    curLogNear_ = std::log(double(std::max(0.01f, clean.nearZ)));
    lastOutput_ = clean;
    initialized_ = true;
  }

public:
  using GroundHeightFn = std::function<double(Axis unitDir)>;

  bool initialized() const noexcept { return initialized_; }
  bool active() const noexcept { return active_; }
  double elapsed() const noexcept { return elapsed_; }
  double duration() const noexcept { return duration_; }
  const ModeCameraPose &lastOutput() const noexcept { return lastOutput_; }

  void snapTo(const ModeCameraPose &pose) noexcept {
    storePose(pose);
    curVelDir_ = {};
    curVelAlt_ = 0.;
    curAngVel_ = {};
    curRollVel_ = 0.;
    curFovVel_ = 0.;
    curLogNearVel_ = 0.;
    active_ = false;
    elapsed_ = 0.;
  }

  // Start or retarget a smooth spring blend from the current pose (preserving
  // current velocity if already mid-blend so rapid mode switches never snap).
  void beginTransition(const ModeCameraPose &fromPose,
                       double durationSec = 0.35) noexcept {
    duration_ = std::clamp(std::isfinite(durationSec) ? durationSec : 0.35,
                           0.10, 1.50);
    // omega = 16.0 at 0.35 s => (1 + w*t)*exp(-w*t) ~ 0.024 (~97.6% settled at 0.35 s).
    omega_ = 16.0 * (0.35 / duration_);
    if (!initialized_ || !active_) {
      storePose(fromPose);
      curVelDir_ = {};
      curVelAlt_ = 0.;
      curAngVel_ = {};
      curRollVel_ = 0.;
      curFovVel_ = 0.;
      curLogNearVel_ = 0.;
    }
    active_ = true;
    elapsed_ = 0.;
  }

  // Planet-centered double-precision poses are inherently invariant across local
  // tangent-frame floating-origin rebases; expose this explicit hook for callers.
  void notifyFloatingOriginRebase() noexcept {}

  // Advance the camera blender toward `target` and return the safe orthonormal
  // camera pose for this frame. `groundHeight` prevents underground clipping.
  ModeCameraPose evaluate(const ModeCameraPose &targetIn, double dt,
                          const GroundHeightFn &groundHeight = {}) noexcept {
    ModeCameraPose target = targetIn;
    orthonormalizePose(target);
    if (!initialized_) {
      snapTo(target);
      return target;
    }
    if (!active_) {
      snapTo(target);
      return target;
    }
    const double stepDt =
        std::isfinite(dt) ? std::clamp(dt, 0., 0.05) : 0.;
    if (stepDt <= 1e-7)
      return lastOutput_;

    elapsed_ += stepDt;

    // 1. Decompose target position into spherical direction + altitude.
    const double targetR = detail::lengthAxis(target.eyeD);
    const Axis targetDir = target.eyeD * (1. / targetR);
    const double targetAlt = targetR - double(radius);

    // Express current direction as tangent exponential map around targetDir.
    const double cosTheta = std::clamp(inner(curDir_, targetDir), -1., 1.);
    const double theta = std::acos(cosTheta);
    Axis tangentErr{};
    if (theta > 1e-11) {
      Axis dirDiff = curDir_ - targetDir * cosTheta;
      if (detail::lengthAxis(dirDiff) < 1e-12)
        dirDiff = detail::orthogonalFallback(targetDir);
      tangentErr = detail::safeNormalized(dirDiff, Axis{1., 0., 0.}) * theta;
    }
    // Project velocity into target tangent plane to avoid radial drift.
    curVelDir_ = curVelDir_ - targetDir * inner(curVelDir_, targetDir);

    detail::springStep(tangentErr.x, curVelDir_.x, omega_, stepDt);
    detail::springStep(tangentErr.y, curVelDir_.y, omega_, stepDt);
    detail::springStep(tangentErr.z, curVelDir_.z, omega_, stepDt);

    const double newTheta = detail::lengthAxis(tangentErr);
    Axis newDir = targetDir;
    if (newTheta > 1e-11) {
      const Axis along = tangentErr * (1. / newTheta);
      newDir = detail::safeNormalized(
          targetDir * std::cos(newTheta) + along * std::sin(newTheta),
          targetDir);
    }

    double altErr = curAlt_ - targetAlt;
    detail::springStep(altErr, curVelAlt_, omega_, stepDt);
    double newAlt = targetAlt + altErr;

    // Terrain floor clearance guard: never clip underground during any transition.
    if (groundHeight) {
      const double floorAtNew = groundHeight(newDir);
      const double floorAtTarget = groundHeight(targetDir);
      if (std::isfinite(floorAtNew)) {
        const double targetClear =
            std::isfinite(floorAtTarget) ? std::max(0.12, targetAlt - floorAtTarget)
                                         : 0.35;
        const double minClear = std::min(0.35, targetClear);
        if (newAlt < floorAtNew + minClear) {
          newAlt = floorAtNew + minClear;
          if (curVelAlt_ < 0.)
            curVelAlt_ = 0.;
        }
      }
    }

    // 2. Orientation: shortest-arc quaternion spring + local spherical up roll lock.
    detail::QuatD targetQuat =
        detail::quatFromBasis(target.right, target.up, target.forward);
    if (detail::dotQuat(curQuat_, targetQuat) < 0.) {
      targetQuat.w = -targetQuat.w;
      targetQuat.x = -targetQuat.x;
      targetQuat.y = -targetQuat.y;
      targetQuat.z = -targetQuat.z;
    }
    Axis rotErr = detail::logQuat(detail::mulQuat(curQuat_, detail::conjugateQuat(targetQuat)));
    detail::springStep(rotErr.x, curAngVel_.x, omega_, stepDt);
    detail::springStep(rotErr.y, curAngVel_.y, omega_, stepDt);
    detail::springStep(rotErr.z, curAngVel_.z, omega_, stepDt);
    const detail::QuatD newQuat =
        detail::normalizeQuat(detail::mulQuat(detail::expQuat(rotErr), targetQuat));

    const Axis newFwd = detail::safeNormalized(
        detail::rotateQuat(newQuat, Axis{0., 0., -1.}), target.forward);
    const Axis rawUp = detail::safeNormalized(
        detail::rotateQuat(newQuat, Axis{0., 1., 0.}), newDir);

    // Spring-damp horizon roll relative to local spherical up (zero roll flip).
    const double targetRoll = poseRollRad(target);
    double rollErr = std::remainder(curRoll_ - targetRoll, 2. * pi);
    detail::springStep(rollErr, curRollVel_, omega_, stepDt);
    const double newRoll = targetRoll + rollErr;

    // Construct local-up stabilized basis; smoothly fall back to rawUp near
    // straight-down / straight-up gaze to avoid zenith/nadir singularity.
    const double poleDot = std::abs(inner(newFwd, newDir));
    const double poleMix = detail::smoothstep(0.95, 0.995, poleDot);
    Axis levelRight = wedge(newFwd, newDir);
    Axis finalRight, finalUp;
    if (detail::lengthAxis(levelRight) > 1e-6 && poleMix < 0.999) {
      levelRight = detail::safeNormalized(levelRight, target.right);
      const Axis levelUp = detail::safeNormalized(wedge(levelRight, newFwd), newDir);
      const double cr = std::cos(newRoll), sr = std::sin(newRoll);
      const Axis horizonUp = levelUp * cr + levelRight * sr;
      Axis blendedUp =
          detail::safeNormalized(horizonUp * (1. - poleMix) + rawUp * poleMix, rawUp);
      finalRight = detail::safeNormalized(wedge(newFwd, blendedUp), levelRight);
      finalUp = detail::safeNormalized(wedge(finalRight, newFwd), blendedUp);
    } else {
      finalRight = detail::safeNormalized(wedge(newFwd, rawUp), target.right);
      finalUp = detail::safeNormalized(wedge(finalRight, newFwd), rawUp);
    }

    // 3. FOV and log-space near plane.
    double fovErr = curFov_ - double(target.fov);
    detail::springStep(fovErr, curFovVel_, omega_, stepDt);
    const double newFov = std::clamp(double(target.fov) + fovErr, 0.20, 2.40);

    const double targetLogNear = std::log(double(std::max(0.01f, target.nearZ)));
    double nearErr = curLogNear_ - targetLogNear;
    detail::springStep(nearErr, curLogNearVel_, omega_, stepDt);
    const double newNear =
        std::clamp(std::exp(targetLogNear + nearErr), 0.01, 5000.0);

    // Commit blended state.
    curDir_ = newDir;
    curAlt_ = newAlt;
    curQuat_ = detail::quatFromBasis(finalRight, finalUp, newFwd);
    curRoll_ = newRoll;
    curFov_ = newFov;
    curLogNear_ = std::log(newNear);

    ModeCameraPose out;
    out.eyeD = newDir * (double(radius) + newAlt);
    out.forward = newFwd;
    out.right = finalRight;
    out.up = finalUp;
    out.fov = float(newFov);
    out.nearZ = float(newNear);
    orthonormalizePose(out);

    // Complete blend cleanly once position & angle residuals are negligible.
    const double posErrM = detail::lengthAxis(out.eyeD - target.eyeD);
    const double angErrRad = detail::lengthAxis(rotErr);
    if ((posErrM < 0.01 && angErrRad < 0.001 && std::abs(fovErr) < 0.001 &&
         elapsed_ >= duration_ * 0.5) ||
        elapsed_ >= std::max(0.75, duration_ * 2.5)) {
      snapTo(target);
      return target;
    }

    lastOutput_ = out;
    return out;
  }
};

// Continuous Living World Audio S2 listener & mode-foley gain crossfade tracker.
struct AudioListenerState {
  Axis positionD{0., 6371000., 0.};
  Axis velocityD{};
  Axis forward{0., 0., 1.};
  Axis right{1., 0., 0.};
  Axis up{0., 1., 0.};
  double altitudeM = 0.;
  double clearanceM = 0.;
  float submersionDepthM = 0.f;
  float submersionFactor = 0.f;
  bool submerged = false;
  GameplayMode mode = GameplayMode::FreeCamera;
};

class ModeAudioHandoff {
  bool initialized_ = false;
  AudioListenerState state_{};
  float humanFoleyGain_ = 0.f;
  float bikeEngineGain_ = 0.f;
  float runnerFoleyGain_ = 0.f;
  float crossfadeEnvelope_ = 1.f;
  float crossfadeTimer_ = 0.f;
  float crossfadeDuration_ = 0.10f;

  static float approachExp(float cur, float target, double dt,
                           double timeConstSec) noexcept {
    if (!std::isfinite(cur))
      cur = 0.f;
    if (!std::isfinite(target))
      target = 0.f;
    const double alpha =
        dt > 0. ? 1. - std::exp(-std::min(dt, 0.1) / std::max(0.005, timeConstSec))
                : 1.;
    return float(cur + (target - cur) * alpha);
  }

public:
  const AudioListenerState &listener() const noexcept { return state_; }
  float humanFoleyGain() const noexcept { return humanFoleyGain_; }
  float bikeEngineGain() const noexcept { return bikeEngineGain_; }
  float runnerFoleyGain() const noexcept { return runnerFoleyGain_; }
  float crossfadeGain() const noexcept { return crossfadeEnvelope_; }

  void triggerModeSwitch(float rampSec = 0.10f) noexcept {
    crossfadeDuration_ = std::clamp(std::isfinite(rampSec) ? rampSec : 0.10f,
                                    0.03f, 0.35f);
    crossfadeTimer_ = crossfadeDuration_;
  }

  void update(const ModeCameraPose &cameraPose, GameplayMode mode,
              double groundAltM, float waterDepthM, double dt,
              bool muted = false) noexcept {
    ModeCameraPose clean = cameraPose;
    orthonormalizePose(clean);
    const double r = detail::lengthAxis(clean.eyeD);
    const double altM = r - double(radius);
    const double safeGround = std::isfinite(groundAltM) ? groundAltM : 0.;
    const double stepDt = std::isfinite(dt) ? std::clamp(dt, 0., 0.1) : 0.;

    Axis vel{};
    if (initialized_ && stepDt > 1e-5) {
      const Axis delta = clean.eyeD - state_.positionD;
      const double dist = detail::lengthAxis(delta);
      // Reject teleports so Doppler/wind speed never spikes across global jumps.
      if (dist < 250. && std::isfinite(dist)) {
        const Axis rawVel = delta * (1. / stepDt);
        const double blend = 1. - std::exp(-stepDt / 0.04);
        vel = state_.velocityD + (rawVel - state_.velocityD) * blend;
      }
    }

    const float depthM =
        std::isfinite(waterDepthM) ? std::max(0.f, waterDepthM) : 0.f;
    const float targetSub = std::clamp(depthM * 4.f, 0.f, 1.f);

    state_.positionD = clean.eyeD;
    state_.velocityD = vel;
    state_.forward = clean.forward;
    state_.right = clean.right;
    state_.up = clean.up;
    state_.altitudeM = altM;
    state_.clearanceM = altM - safeGround;
    state_.submersionDepthM = depthM;
    state_.submersionFactor =
        initialized_ ? approachExp(state_.submersionFactor, targetSub, stepDt, 0.035)
                     : targetSub;
    state_.submerged = state_.submersionFactor > 0.02f || depthM > 0.005f;
    state_.mode = mode;
    initialized_ = true;

    const float muteScale = muted ? 0.f : 1.f;
    humanFoleyGain_ = approachExp(
        humanFoleyGain_,
        mode == GameplayMode::HumanOnFoot ? muteScale : 0.f, stepDt, 0.045);
    bikeEngineGain_ = approachExp(
        bikeEngineGain_,
        mode == GameplayMode::HumanOnBike ? muteScale : 0.f, stepDt, 0.045);
    runnerFoleyGain_ = approachExp(
        runnerFoleyGain_,
        mode == GameplayMode::CliffRunner ? muteScale : 0.f, stepDt, 0.045);

    if (crossfadeTimer_ > 0.f) {
      crossfadeTimer_ = std::max(0.f, crossfadeTimer_ - float(stepDt));
      // Smooth raised-cosine dip down to 0.72 and back to 1.0 (never drops to
      // silence, prevents transient step pops on abrupt mode switches).
      const float phase = 1.f - crossfadeTimer_ / std::max(0.01f, crossfadeDuration_);
      crossfadeEnvelope_ = 0.86f + 0.14f * std::cos(float(2. * pi) * phase);
    } else {
      crossfadeEnvelope_ = 1.f;
    }
  }
};

// Minimal, zero-narrator context HUD specification.
struct ModeHudContext {
  GameplayMode mode = GameplayMode::FreeCamera;
  bool visible = false;
  std::string badge;
  std::string metrics;
  std::string hints;
  int accent = 0; // 0=teal, 1=amber, 2=gold
};

struct ModeHudInputs {
  GameplayMode mode = GameplayMode::FreeCamera;
  // Human / Bike
  int humanPerspective = 0; // 0=3PP-Near, 1=3PP-Far, 2=1PP
  float speedKmh = 0.f;
  bool nearBike = false;
  bool canDismount = false;
  bool bikeTipped = false;
  const char *outfitTag = nullptr;
  const char *presetTag = nullptr;
  // Cliff Runner
  const char *runnerState = "GLIDE";
  // Outpost Editor
  bool gizmoRotate = false;
  double orbitDistanceM = 40.;
  // Strip Mine
  bool pumpOn = true;
  int benches = 4;
  int plannedBenches = 4;
  double pitWaterDepthM = 0.;
};

inline ModeHudContext buildModeHud(const ModeHudInputs &in) {
  ModeHudContext ctx;
  ctx.mode = in.mode;
  ctx.visible = showsHudPill(in.mode);
  if (!ctx.visible)
    return ctx;

  char buf[96]{};
  switch (in.mode) {
  case GameplayMode::HumanOnFoot: {
    static constexpr const char *views[3] = {"HUMAN 3PP", "HUMAN 3PP", "HUMAN 1PP"};
    ctx.badge = views[std::clamp(in.humanPerspective, 0, 2)];
    if (in.outfitTag && in.presetTag)
      std::snprintf(buf, sizeof(buf), "%d KM/H  %s  %s",
                    int(std::lround(std::max(0.f, in.speedKmh))), in.outfitTag, in.presetTag);
    else
      std::snprintf(buf, sizeof(buf), "%d KM/H", int(std::lround(std::max(0.f, in.speedKmh))));
    ctx.metrics = buf;
    if (in.outfitTag)
      ctx.hints = in.nearBike ? "V CAM / E MOUNT / O GEAR / P BODY" : "V CAM / O GEAR / P BODY / F6 EDIT";
    else
      ctx.hints = in.nearBike ? "V CAM / E MOUNT / F6 EDIT" : "V CAM / C RUNNER / F6 EDIT";
    ctx.accent = 0;
    break;
  }
  case GameplayMode::HumanOnBike: {
    ctx.badge = "SURVEY BIKE";
    std::snprintf(buf, sizeof(buf), "%d KM/H", int(std::lround(std::max(0.f, in.speedKmh))));
    ctx.metrics = buf;
    if (in.bikeTipped)
      ctx.hints = "R RECOVER / E DISMOUNT / F6 EDIT";
    else if (in.canDismount)
      ctx.hints = "E DISMOUNT / V CAM / F6 EDIT";
    else
      ctx.hints = "V CAM / SHIFT BOOST / F6 EDIT";
    ctx.accent = 1;
    break;
  }
  case GameplayMode::CliffRunner: {
    ctx.badge = "CLIFF RUNNER";
    ctx.metrics = in.runnerState ? in.runnerState : "GLIDE";
    ctx.hints = "SPACE BEAT / E HOP / C EXIT";
    ctx.accent = 0;
    break;
  }
  case GameplayMode::OutpostEditor: {
    ctx.badge = "OUTPOST EDITOR";
    if (in.orbitDistanceM >= 1000.)
      std::snprintf(buf, sizeof(buf), "%s  %.1f KM",
                    in.gizmoRotate ? "ROTATE" : "TRANSLATE",
                    in.orbitDistanceM * 0.001);
    else
      std::snprintf(buf, sizeof(buf), "%s  %.0f M",
                    in.gizmoRotate ? "ROTATE" : "TRANSLATE",
                    std::max(0., in.orbitDistanceM));
    ctx.metrics = buf;
    ctx.hints = "G MOVE / R ROT / N SNAP / S SAVE / F6 EXIT";
    ctx.accent = 2;
    break;
  }
  case GameplayMode::StripMineSurvey: {
    ctx.badge = "STRIP MINE";
    if (in.pitWaterDepthM > 0.1)
      std::snprintf(buf, sizeof(buf), "B %d/%d  WATER %.1f M",
                    in.benches, in.plannedBenches, in.pitWaterDepthM);
    else
      std::snprintf(buf, sizeof(buf), "B %d/%d  PUMP %s",
                    in.benches, in.plannedBenches, in.pumpOn ? "ON" : "OFF");
    ctx.metrics = buf;
    ctx.hints = "C CAM / P PUMP / B BENCH / F6 EDIT";
    ctx.accent = 1;
    break;
  }
  case GameplayMode::FreeCamera:
  case GameplayMode::Count:
    ctx.visible = false;
    break;
  }
  return ctx;
}

inline std::string formatUnifiedWindowTitle(const ModeHudContext &hud,
                                            std::string_view location) {
  std::ostringstream out;
  out << "Outcrop | " << (location.empty() ? "Planet" : location);
  if (hud.visible) {
    out << " | " << hud.badge;
    if (!hud.metrics.empty())
      out << " | " << hud.metrics;
    if (!hud.hints.empty())
      out << " | " << hud.hints;
  } else {
    out << " | Free Camera | Tab / Shift+1-6 Modes | C Runner | F6 Outpost";
  }
  return out.str();
}

} // namespace planet::modes
