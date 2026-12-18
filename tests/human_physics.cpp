#include "human_audio.hpp"
#include "human_physics.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using namespace human_char;
constexpr float tick = 1.f / HumanState::simulationHz;
#define CHECK(c)                                                                                             \
  do {                                                                                                       \
    if (!(c))                                                                                                \
      throw std::runtime_error(std::string(#c) + " at line " + std::to_string(__LINE__));                    \
  } while (false)

float distance(V3 a, V3 b) { return std::sqrt(dot(a - b, a - b)); }
bool near(float a, float b, float eps = .001f) { return std::abs(a - b) < eps; }
void run(HumanState &s, int ticks, HumanInput in = {}, const TerrainQueryFn &terrain = {}) {
  for (int i = 0; i < ticks; ++i)
    s.step(tick, in, terrain);
}
HumanInput forward() {
  HumanInput in;
  in.moveForward = 1.f;
  return in;
}
void toggle(HumanState &s) {
  HumanInput in;
  in.togglePerspectivePressed = true;
  s.step(tick, in);
  s.step(tick, {});
}
struct Camera {
  V3 eye, forward, up;
  float fov;
  explicit Camera(const HumanState &s) { s.computeCamera(eye, forward, up, fov); }
};

void gait() {
  HumanState s;
  HumanInput in = forward();
  in.walkToggle = true;
  run(s, 180, in);
  CHECK(near(s.speed, 1.45f));
  CHECK(s.anim.wWalk > .99f);
  in.walkToggle = false;
  s.step(tick, in);
  in.walkToggle = true;
  run(s, 180, in);
  CHECK(near(s.speed, 3.6f));
  CHECK(s.anim.wJog > .99f);
  in.walkToggle = false;
  in.sprint = true;
  s.step(tick, in);
  CHECK(s.speed > 3.6f && s.speed < 3.75f);
  run(s, 160, in);
  CHECK(near(s.speed, 6.4f, .04f));
  CHECK(s.audio.breathIntensity > .23f && s.stamina < .99f);
  int ticks = 0;
  while (s.speed > .001f && ticks < 100) {
    s.step(tick, {});
    ++ticks;
  }
  CHECK(ticks * tick > .22f && ticks * tick < .35f);
  in.crouch = true;
  run(s, 120, in);
  CHECK(near(s.speed, 1.35f) && s.anim.wCrouchWalk > .99f);
  in = {};
  in.moveRight = 1.f;
  in.aimHeld = true;
  run(s, 180, in);
  CHECK(near(s.velocity.x, -3.6f * .82f) && near(s.yaw, 0.f));
  in.moveForward = -1.f;
  in.moveRight = 0.f;
  run(s, 180, in);
  CHECK(near(s.velocity.z, -3.6f * .72f) && near(s.yaw, 0.f));
}

void pivotAndFrames() {
  HumanState s;
  HumanInput in = forward();
  run(s, 150, in);
  in.moveForward = -1.f;
  s.step(tick, in);
  CHECK(s.velocity.z > 3.f && s.velocity.z < 3.6f);
  bool stopped = false, banked = false;
  for (int i = 0; i < 120; ++i) {
    s.step(tick, in);
    stopped |= s.speed < .1f;
    banked |= std::abs(s.anim.leanBank) > .08f;
    if (s.velocity.z < -.3f)
      CHECK(std::cos(s.yaw) < -.80f);
  }
  CHECK(stopped && banked && near(s.velocity.z, -3.6f));

  HumanState a, b;
  in = forward();
  for (int i = 0; i < 90; ++i)
    a.step(1.f / 30, in);
  run(b, 360, in);
  CHECK(distance(a.position, b.position) < .0001f);
  CHECK(a.audio.stepSequenceL == b.audio.stepSequenceL);
  in.jumpPressed = true;
  a.step(tick * .4f, in);
  a.step(tick * .6f, {});
  CHECK(a.mode == LocomotionMode::Airborne);
  run(a, 200);
  CHECK(a.audio.landSequence == 1 && a.audio.lastLandImpact > .4f);
}

TerrainQueryFn slope(float grade) {
  return [grade](float, float z) {
    TerrainSample t;
    t.normal = unit({0.f, 1.f, -grade});
    t.height = grade * z;
    return t;
  };
}
void slopesAndWater() {
  HumanState s;
  run(s, 240, forward(), slope(.35f));
  CHECK(s.speed > 2.5f && s.speed < 3.3f && s.position.y > 1.f);
  s.reset({});
  run(s, 180, forward(), slope(1.2f));
  CHECK(s.velocity.z < -1.f && s.position.y < -1.f);
  CHECK(s.anim.leftFoot.groundNormal.z < -.7f);

  // Continuous shore, with a flat dry beach at either end. Water surface is y=0.
  const TerrainQueryFn beach = [](float, float z) {
    TerrainSample t;
    t.waterDepth = std::clamp(std::min(z, 28.f - z) * .45f, 0.f, 2.5f);
    t.height = -t.waterDepth;
    return t;
  };
  s.reset({});
  bool waded = false, swam = false, buoyant = false, exited = false;
  for (int i = 0; i < 3000 && s.position.z < 29.f; ++i) {
    s.step(tick, forward(), beach);
    if (!swam && s.audio.waterDepth > .91f && s.mode == LocomotionMode::Wading)
      waded |= s.speed < 1.85f && s.audio.surface == SurfaceKind::ShallowWater;
    if (s.mode == LocomotionMode::Swimming) {
      swam = true;
      CHECK(s.anim.wSwimForward > .9f);
      if (s.position.z > 8.f && s.position.z < 12.f)
        buoyant |= near(s.position.y, -1.25f, .012f);
    } else if (swam && s.mode == LocomotionMode::Wading) {
      CHECK(s.audio.waterDepth < .91f);
      exited = true;
    }
  }
  CHECK(waded && swam && buoyant && exited && s.mode == LocomotionMode::Grounded);
  CHECK(s.audio.strokeSequence > 2);
  s.reset({0, -1.25f, 12.f});
  run(s, 150, {}, beach);
  CHECK(s.mode == LocomotionMode::Swimming && s.anim.wSwimTread > .99f);
  HumanInput up;
  up.jumpPressed = true;
  s.step(tick, up, beach);
  CHECK(s.velocity.y > .5f);
}

void mantle() {
  const TerrainQueryFn ledge = [](float, float z) {
    TerrainSample t;
    t.height = z >= 1.f ? .9f : 0.f;
    return t;
  };
  HumanState s;
  run(s, 120, forward(), ledge);
  CHECK(s.position.z < 1.f && near(s.position.y, 0.f));
  HumanInput jump = forward();
  jump.jumpPressed = true;
  s.step(tick, jump, ledge);
  CHECK(s.mode == LocomotionMode::Vaulting && s.position.y < .02f);
  V3 prev = s.position;
  for (int i = 0; i < 90 && s.mode == LocomotionMode::Vaulting; ++i) {
    s.step(tick, {}, ledge);
    CHECK(distance(s.position, prev) < .09f);
    prev = s.position;
    CHECK(s.position.y + .001f >= ledge(0, s.position.z).height);
  }
  CHECK(s.mode == LocomotionMode::Grounded && near(s.position.y, .9f) && s.position.z >= 1.f);
  s.reset({});
  s.step(tick, jump, slope(.74f));
  CHECK(s.mode == LocomotionMode::Airborne);
  s.reset({});
  const TerrainQueryFn blocked = [](float, float z) {
    TerrainSample t;
    t.height = z > .20f && z < .40f ? 2.f : z >= .40f ? .9f : 0.f;
    return t;
  };
  s.step(tick, jump, blocked);
  CHECK(s.mode == LocomotionMode::Airborne);
}

void legs() {
  V3 hip{2.f, 3.f, -1.f}, knee, ankle;
  for (V3 delta : {V3{0, -.7f, .1f}, V3{.15f, -.3f, -.2f}, V3{0, -1.f, 0}, V3{}, V3{0, 0, 1.f}}) {
    solveTwoBoneIK(hip, hip + delta, {0, 0, 1}, .47f, .42f, knee, ankle);
    CHECK(near(distance(hip, knee), .47f));
    CHECK(near(distance(knee, ankle), .42f));
    CHECK(near(distance(hip, ankle), std::clamp(distance({}, delta), .05f, .89f)));
    if (distance({}, delta) > .05f && distance({}, delta) < .89f)
      CHECK(distance(ankle, hip + delta) < .001f);
  }
  solveTwoBoneIK(hip, hip, {}, .45f, .45f, knee, ankle);
  CHECK(near(distance(hip, knee), .45f) && distance(hip, ankle) < .001f);
  HumanState s;
  const TerrainQueryFn crossSlope = [](float x, float) {
    TerrainSample t;
    t.height = x * .7f;
    t.normal = unit({-.7f, 1, 0});
    return t;
  };
  run(s, 120, {}, crossSlope);
  CHECK(s.anim.pelvisDrop < -.06f);
  for (auto foot : {s.anim.leftFoot, s.anim.rightFoot}) {
    CHECK(near(foot.targetPos.y, crossSlope(foot.targetPos.x, foot.targetPos.z).height));
    CHECK(near(foot.ankle.y, foot.targetPos.y + .08f));
    CHECK(foot.lockWeight > .99f && foot.groundNormal.x < -.55f);
  }

  HumanInput in = forward();
  int locked = 0;
  for (int i = 0; i < 500; ++i) {
    const auto before = s.anim.leftFoot;
    s.step(tick, in, crossSlope);
    if (before.lockWeight > .98f && s.anim.leftFoot.lockWeight > .98f) {
      CHECK(distance(before.targetPos, s.anim.leftFoot.targetPos) < .0001f);
      ++locked;
    }
  }
  CHECK(locked > 40);
  CHECK(s.audio.stepSequenceL > 5 && s.audio.stepSequenceR > 5);
  s.reset({});
  const TerrainQueryFn cliff = [](float x, float) {
    TerrainSample t;
    t.height = x < -.08f ? -8.f : 0.f;
    return t;
  };
  run(s, 60, {}, cliff);
  CHECK(s.anim.pelvisDrop > -.27f && near(s.anim.rightFoot.targetPos.y, 0.f));
}

void camerasAndBike() {
  HumanState s;
  run(s, 180);
  Camera nearCam(s);
  CHECK(near(nearCam.eye.x, -.48f) && near(nearCam.eye.y, 1.58f) && near(nearCam.eye.z, -2.65f));
  HumanInput aim;
  aim.aimHeld = true;
  run(s, 180, aim);
  CHECK(near(Camera(s).eye.z, -1.55f) && Camera(s).fov < nearCam.fov - 8.f);
  toggle(s);
  CHECK(s.perspective == Perspective::ThirdPersonFar && Camera(s).eye.z > -2.4f);
  run(s, 180);
  CHECK(near(Camera(s).eye.z, -4.4f));
  toggle(s);
  CHECK(s.perspective == Perspective::FirstPerson && Camera(s).eye.z < -3.f);
  run(s, 180);
  CHECK(distance(Camera(s).eye, {0, 1.66f, 0}) < .002f);
  HumanInput crouch;
  crouch.crouch = true;
  run(s, 180, crouch);
  CHECK(near(Camera(s).eye.y, 1.16f));
  HumanInput look;
  look.lookPitchDelta = -3.f;
  look.lookYawDelta = 1.f;
  s.step(tick, look);
  run(s, 150);
  CHECK(near(s.yaw, 1.f));
  CHECK(near(Camera(s).forward.y, std::sin(-82.f * detail::pi / 180.f)));
  CHECK(std::abs(dot(Camera(s).forward, Camera(s).up)) < .001f);
  toggle(s);
  CHECK(s.perspective == Perspective::ThirdPersonNear);
  s.reset({});
  const TerrainQueryFn ridge = [](float, float z) {
    TerrainSample t;
    t.height = std::max(0.f, 2.f - std::abs(z + 1.1f) * 4.f);
    return t;
  };
  run(s, 60, {}, ridge);
  Camera blocked(s);
  CHECK(blocked.eye.z > -1.1f && blocked.eye.z < -.65f);
  CHECK(blocked.eye.y >= ridge(blocked.eye.x, blocked.eye.z).height + .159f);
  s.step(tick, {});
  CHECK(Camera(s).eye.z < blocked.eye.z && Camera(s).eye.z > blocked.eye.z - .3f);
  s.enterMountedBike({5, 2, 7}, 1.f);
  run(s, 120, forward());
  CHECK(s.mode == LocomotionMode::MountedBike && s.anim.wBikeRide == 1.f && near(s.speed, 0.f));
  s.enterMountedBike({6, 2, 8}, 1.2f);
  CHECK(near(s.lookYaw, 1.2f));
  s.velocity = {0, 0, 12.f};
  s.exitMountedBike({10, 0, 12}, .2f);
  CHECK(distance(s.velocity, {}) == 0.f && s.speed == 0.f);
  run(s, 30, forward());
  V3 planted = s.anim.leftFoot.targetPos, eye = Camera(s).eye, pos = s.position, vel = s.velocity;
  s.shiftOrigin(10, 12);
  V3 shift{10, 0, 12};
  CHECK(distance(planted - shift, s.anim.leftFoot.targetPos) < .0001f);
  CHECK(distance(eye - shift, Camera(s).eye) < .0001f && distance(pos - shift, s.position) < .0001f);
  CHECK(distance(vel, s.velocity) < .0001f);
}

void displayCadence() {
  for (bool walking : {false, true}) {
    for (int hz : {60, 75, 144, 165, 0}) {
      HumanState s;
      HumanInput in = forward();
      in.walkToggle = walking;
      run(s, 240, in); // Measure constant-speed travel after acceleration and spring settling.
      V3 previousRoot = s.renderPosition(), previousEye, view, up;
      float fov, previousRootSpeed = s.speed, previousEyeSpeed = s.speed;
      s.computeRenderCamera(previousEye, view, up, fov);
      float peakRoot = 0.f, peakEye = 0.f;
      float phase = s.renderStridePhase();
      for (int frame = 0; frame < 300; ++frame) {
        const float dt = hz ? 1.f / hz : (frame % 2 ? .011f : .007f);
        s.step(dt, in);
        const V3 root = s.renderPosition();
        V3 eye;
        s.computeRenderCamera(eye, view, up, fov);
        const float rootSpeed = distance(root, previousRoot) / dt;
        const float eyeSpeed = distance(eye, previousEye) / dt;
        peakRoot = std::max(peakRoot, std::abs(rootSpeed - previousRootSpeed) / s.speed);
        peakEye = std::max(peakEye, std::abs(eyeSpeed - previousEyeSpeed) / s.speed);
        CHECK(near(rootSpeed, s.speed, .02f * s.speed) && near(eyeSpeed, s.speed, .02f * s.speed));
        CHECK(eye.y >= .16f && std::abs(view.y) < .0001f);
        CHECK(near(std::remainder(s.renderStridePhase() - phase, 1.f), s.anim.strideSpeed * dt, .00001f));
        previousRoot = root;
        previousEye = eye;
        previousRootSpeed = rootSpeed;
        previousEyeSpeed = eyeSpeed;
        phase = s.renderStridePhase();
      }
      CHECK(peakRoot < .02f && peakEye < .02f);
      std::cout << (walking ? "Walk " : "Jog ") << hz << " Hz (0 = alternating 7/11 ms), peak speed change "
                << 100 * peakRoot << "% root, " << 100 * peakEye << "% camera\n";
    }
  }
}

void renderCameraTransitions() {
  HumanState s;
  V3 eye, view, up;
  float fov;
  s.reset({});
  HumanInput orbitLook;
  orbitLook.lookYawDelta = .08f;
  s.step(tick / 3, orbitLook);
  s.computeRenderCamera(eye, view, up, fov);
  CHECK(eye.x < -.53f && view.x > .03f); // eye and view turn together before a tick
  s.reset({}, detail::pi - .01f, Perspective::FirstPerson);
  HumanInput look;
  look.lookYawDelta = .08f;
  look.lookPitchDelta = .03f;
  s.step(tick / 3, look);
  s.computeRenderCamera(eye, view, up, fov);
  CHECK(near(s.interpolationAlpha(), 1.f / 3));
  CHECK(view.x < -.03f && view.y > .015f && std::abs(dot(view, up)) < .0001f);

  // Mount and dismount teleport the render root. Steering across +/-pi follows the short arc.
  s.enterMountedBike({10, 0, 12}, detail::pi - .04f);
  CHECK(distance(s.renderPosition(), s.position) < .0001f);
  s.step(tick, {}, {}, [](V3) { return 0.f; }, [&] { s.enterMountedBike({10, 0, 15}, -detail::pi + .05f); });
  CHECK(near(s.renderPosition().z, 13.f));
  CHECK(near(s.renderYaw(), detail::pi - .01f));
  s.computeRenderCamera(eye, view, up, fov);
  const V3 before = eye;
  s.shiftOrigin(9, 11);
  s.computeRenderCamera(eye, view, up, fov);
  CHECK(distance(s.renderPosition(), {1, 0, 2}) < .0001f && distance(before - eye, {9, 0, 11}) < .0001f);
  s.exitMountedBike({-5, 0, -17}, 0);
  CHECK(distance(s.renderPosition(), s.position) == 0);

  const TerrainQueryFn ridge = [](float x, float z) {
    return TerrainSample{std::max(0.f, 2.2f - 5.f * std::abs(z + 1.f + x))};
  };
  s.reset({});
  HumanInput orbit;
  orbit.lookYawDelta = .025f;
  for (int i = 0; i < 520; ++i) {
    s.step(i % 2 ? .007f : .011f, orbit, ridge);
    s.computeRenderCamera(eye, view, up, fov);
    CHECK(eye.y >= ridge(eye.x, eye.z).height + .1599f);
    CHECK(std::abs(up.x) < .0001f && near(up.y, 1.f));
  }
}

void sound() {
  static_assert(HumanAudioState::sampleRate == 48000 && HumanAudioState::channels == 2);
  using Buffer = std::array<float, 4096>;
  auto energy = [](const Buffer &buffer, int ear) {
    float sum = 0.f;
    for (std::size_t i = ear; i < buffer.size(); i += 2) {
      CHECK(std::isfinite(buffer[i]) && std::abs(buffer[i]) <= 1.f);
      sum += buffer[i] * buffer[i];
    }
    return sum;
  };
  Buffer samples{}, soil{};
  for (SurfaceKind kind : {SurfaceKind::Soil, SurfaceKind::Rock, SurfaceKind::Sand, SurfaceKind::Mud,
                           SurfaceKind::Grass, SurfaceKind::ShallowWater}) {
    HumanAudioState synth;
    HumanAudioTelemetry t;
    t.surface = kind;
    t.stepPulseL = 1.f;
    if (kind == SurfaceKind::ShallowWater)
      t.mode = LocomotionMode::Wading;
    synth.synthesize(samples.data(), 2048, t);
    float l = energy(samples, 0), r = energy(samples, 1);
    CHECK(l > .05f && l > r * 1.5f && r > .01f);
    if (kind == SurfaceKind::Soil)
      soil = samples;
    else
      CHECK(soil != samples);
    t.stepPulseL = 0.f;
    t.stepSequenceR = 1; // a callback that missed the physics pulse still hears contact
    synth.synthesize(samples.data(), 2048, t);
    CHECK(energy(samples, 1) > energy(samples, 0));
  }
  for (bool wading : {false, true}) {
    HumanState person;
    HumanAudioState voice;
    HumanInput in = forward();
    in.walkToggle = wading;
    in.sprint = !wading;
    const TerrainQueryFn soilOrWater = [wading](float, float) {
      TerrainSample t;
      t.waterDepth = wading ? .45f : 0.f;
      return t;
    };
    unsigned left = 0, right = 0;
    for (int i = 0; i < 600; ++i) {
      person.step(tick, in, soilOrWater);
      const auto &frame = person.audioTelemetry();
      if (frame.stepPulseL > 0.f || frame.stepPulseR > 0.f) {
        left += frame.stepPulseL > 0.f;
        right += frame.stepPulseR > 0.f;
        voice.synthesize(samples.data(), 2048, frame);
        CHECK(energy(samples, 0) > .05f && energy(samples, 1) > .05f);
      }
    }
    CHECK(left >= 4 && right >= 4);
    CHECK(left == person.audio.stepSequenceL && right == person.audio.stepSequenceR);
  }
  HumanAudioState synth;
  HumanAudioTelemetry t;
  synth.synthesize(samples.data(), 2048, t);
  CHECK(energy(samples, 0) == 0.f);
  t.mode = LocomotionMode::Swimming;
  t.swimStrokePulse = 1.f;
  t.breathIntensity = std::numeric_limits<float>::infinity();
  t.speed = std::numeric_limits<float>::quiet_NaN();
  synth.synthesize(samples.data(), 2048, t);
  CHECK(energy(samples, 0) > .1f);
  for (int i = 0; i < 50; ++i)
    synth.synthesize(samples.data(), 2048, t);
  CHECK(energy(samples, 0) < 1e-8f); // holding a snapshot never retriggers
  t.landImpact = .8f;
  synth.synthesize(samples.data(), 2048, t);
  CHECK(energy(samples, 0) > 1.f);
}

void nonFiniteInput() {
  HumanState s;
  s.reset({0, 0, 0});
  HumanInput in;
  in.moveForward = std::numeric_limits<float>::quiet_NaN();
  in.moveRight = std::numeric_limits<float>::infinity();
  run(s, 120, in);
  V3 eye, view, up;
  float fov;
  s.computeCamera(eye, view, up, fov);
  CHECK(std::isfinite(s.position.x) && std::isfinite(s.position.z) && std::isfinite(s.yaw));
  CHECK(std::isfinite(eye.x) && std::isfinite(eye.y) && std::isfinite(eye.z));
  CHECK(s.speed < .001f);
}

} // namespace

int main() {
  try {
    gait();
    pivotAndFrames();
    slopesAndWater();
    mantle();
    legs();
    camerasAndBike();
    displayCadence();
    renderCameraTransitions();
    sound();
    nonFiniteInput();
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
