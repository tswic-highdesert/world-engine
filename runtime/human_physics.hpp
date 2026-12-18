#pragma once
#include "world_seed.hpp"

#include "bike_physics.hpp" // shared spherical chart used when mounting the survey bike
#include "human_types.hpp"

namespace human_char {

using PlanetTangentFrame = survey_bike::PlanetTangentFrame;

namespace detail {
constexpr float pi = 3.14159265358979323846f;
constexpr V3 up{0, 1, 0};
inline float length(V3 v) { return std::sqrt(dot(v, v)); }
inline float saturate(float v) { return std::clamp(v, 0.f, 1.f); }
inline float smooth(float t) {
  t = saturate(t);
  return t * t * (3.f - 2.f * t);
}
inline float wrap(float a) { return std::remainder(a, 2.f * pi); }
inline float mixAngle(float from, float to, float t) { return wrap(from + wrap(to - from) * t); }

// Exact critically damped update for a target held over this simulation tick.
template <class T>
inline void spring(T &value, T &velocity, T target, float omega, float dt) {
  const T offset = value - target, slope = velocity + offset * omega;
  const float decay = std::exp(-omega * dt);
  value = target + (offset + slope * dt) * decay;
  velocity = (velocity - slope * (omega * dt)) * decay;
}
inline V3 forward(float yaw) { return {std::sin(yaw), 0, std::cos(yaw)}; }
inline V3 horizontal(V3 v) { return {v.x, 0, v.z}; }
inline V3 approach(V3 from, V3 to, float distance) {
  V3 delta = to - from;
  return from + delta * std::min(1.f, distance / std::max(.000001f, length(delta)));
}
inline TerrainSample ground(const TerrainQueryFn &terrain, V3 p) {
  TerrainSample t = terrain ? terrain(p.x, p.z) : TerrainSample{};
  if (!std::isfinite(t.height))
    t.height = 0.f;
  t.normal = unit(t.normal);
  if (!(t.normal.y >= 0.f && length(t.normal) > .99f))
    t.normal = up;
  t.waterDepth = std::max(0.f, t.waterDepth);
  t.grip = std::clamp(std::isfinite(t.grip) ? t.grip : 1.f, .1f, 1.5f);
  return t;
}
} // namespace detail

// poleHint is a bend direction in the same frame as hip and target.
inline void solveTwoBoneIK(V3 hip, V3 target, V3 poleHint, float upperLen, float lowerLen, V3 &outKnee,
                           V3 &outAnkle) {
  const V3 delta = target - hip;
  const float distance = detail::length(delta);
  const V3 axis = distance > 1e-7f && std::isfinite(distance) ? delta * (1.f / distance) : V3{0, -1, 0};
  const float a = std::max(0.f, upperLen), b = std::max(0.f, lowerLen);
  const float reach = std::clamp(std::isfinite(distance) ? distance : 0.f, std::abs(a - b), a + b);
  V3 bend = poleHint - axis * dot(axis, poleHint);
  if (!(dot(bend, bend) > 1e-8f))
    bend = cross(axis, std::abs(axis.x) < .8f ? V3{1, 0, 0} : detail::up);
  const float along = reach > 1e-7f ? std::clamp(.5f * (reach + (a - b) * (a + b) / reach), -a, a) : 0.f;
  outKnee = hip + axis * along + unit(bend) * std::sqrt(std::max(0.f, (a - along) * (a + along)));
  outAnkle = hip + axis * reach;
}

class HumanState {
public:
  static constexpr float simulationHz = 120.f;
  V3 position{}, velocity{}; // sole origin; metres and metres/second
  float yaw = 0.f, lookYaw = 0.f, lookPitch = 0.f, speed = 0.f, stamina = 1.f;
  V3 desiredVelocity{};
  float desiredYaw = 0.f;
  bool mocapSteps = false;
  Perspective perspective = Perspective::ThirdPersonNear;
  LocomotionMode mode = LocomotionMode::Grounded;
  AnimBlendState anim{};
  HumanAudioTelemetry audio{};
  const planet::SolidObstacleField *obstacles = nullptr;

private:
  static constexpr float dt = 1.f / simulationHz;
  static constexpr float thigh = .45f, shin = .44f, ankleHeight = .08f;
  double accumulator_ = 0.;
  bool lastWalk_ = false, lastToggle_ = false, lastJump_ = false, lastReset_ = false;
  bool walk_ = false, jumpPending_ = false, pivoting_ = false;
  float crouch_ = 0.f, yawRate_ = 0.f, strokePhase_ = 0.f;
  V3 vaultFrom_{}, vaultTo_{};
  float vaultTime_ = 0.f, vaultApproach_ = 0.f;
  struct Contact {
    V3 pin{}, liftOff{};
    bool initialized = false, stance = false;
    float releasePhase = 1.f, previousPhase = 0.f;
  };
  Contact contacts_[2]{};
  float armLength_ = 2.65f, shoulder_ = .48f, eyeHeight_ = 1.58f, fov_ = 65.f;
  float collisionFraction_ = 1.f, collisionVelocity_ = 0.f;
  V3 anchor_{0, 1.58f, 0}, anchorVelocity_{};
  V3 eye_{-.48f, 1.58f, -2.65f};

  V3 prevVelocity_{}, prevPosition_{}, prevEye_ = eye_;
  float prevYaw_ = 0.f, prevLookYaw_ = 0.f, prevLookPitch_ = 0.f, prevFov_ = fov_, prevStridePhase_ = 0.f;
  float yawResidual_ = 0.f, pitchResidual_ = 0.f;
  V3 prevAnchor_ = anchor_, renderEyeCorrection_{};
  float prevReach_ = armLength_, prevShoulder_ = shoulder_;

  void snapshot() {
    prevPosition_ = position;
    prevVelocity_ = velocity;
    prevYaw_ = yaw;
    prevEye_ = eye_;
    prevAnchor_ = anchor_;
    prevReach_ = collisionFraction_ * armLength_;
    prevShoulder_ = collisionFraction_ * shoulder_;
    prevLookYaw_ = lookYaw;
    prevLookPitch_ = lookPitch;
    prevFov_ = fov_;
    prevStridePhase_ = anim.stridePhase;
  }

  void relocateCamera(V3 to) {
    anchor_ = anchor_ + (to - position);
    eye_ = eye_ + (to - position);
    anchorVelocity_ = {};
    yawResidual_ = pitchResidual_ = 0.f;
    renderEyeCorrection_ = {};
  }

  bool supported() const {
    return mode == LocomotionMode::Grounded || mode == LocomotionMode::Crouching ||
           mode == LocomotionMode::Wading;
  }

  LocomotionMode surfaceMode(const TerrainSample &t, bool crouch) const {
    if (t.waterDepth > 1.15f || (mode == LocomotionMode::Swimming && t.waterDepth >= .90f))
      return LocomotionMode::Swimming;
    if (t.waterDepth >= .10f)
      return LocomotionMode::Wading;
    return crouch ? LocomotionMode::Crouching : LocomotionMode::Grounded;
  }

  void turn(const HumanInput &in, V3 desired) {
    const bool strafe = perspective == Perspective::FirstPerson || in.aimHeld;
    const float target =
        strafe ? lookYaw : (dot(desired, desired) > .001f ? std::atan2(desired.x, desired.z) : yaw);
    desiredYaw = target;
    const float error = detail::wrap(target - yaw);
    if (!strafe && speed > 1.f && std::abs(error) > .75f * detail::pi)
      pivoting_ = true;
    if (strafe || std::abs(error) < .45f || dot(desired, desired) < .001f)
      pivoting_ = false;
    const float rate = std::clamp(error * (strafe ? 18.f : 10.f), -8.f, 8.f);
    yawRate_ += std::clamp(rate - yawRate_, -55.f * dt, 55.f * dt);
    const float delta = std::clamp(yawRate_ * dt, -std::abs(error), std::abs(error));
    yaw = detail::wrap(yaw + delta);
  }

  void vault(const HumanInput &in, const TerrainQueryFn &terrain) {
    vaultTime_ += dt;
    const float t = detail::saturate(vaultTime_ / .58f);
    const V3 previous = position;
    // Lift before crossing the lip. Keep the sole clear of the vertical face.
    const float approach = vaultApproach_ * detail::smooth(t / .56f);
    const float transfer = (1.f - vaultApproach_) * detail::smooth((t - .56f) / .44f);
    V3 next = vaultFrom_ + (vaultTo_ - vaultFrom_) * (approach + transfer);
    next.y = vaultFrom_.y + (vaultTo_.y - vaultFrom_.y) * detail::smooth(t / .56f) +
             .12f * std::sin(detail::pi * t);
    position = next;
    velocity = (position - previous) * simulationHz;
    if (t >= 1.f) {
      position = vaultTo_;
      velocity = {};
      mode = surfaceMode(detail::ground(terrain, position), in.crouch);
    }
  }

  TerrainSample effectiveGround(const TerrainQueryFn &terrain, V3 p, float refY) const {
    TerrainSample t = detail::ground(terrain, p);
    if (obstacles && !obstacles->empty()) {
      float topY = 0.f;
      V3 topN{0, 1, 0};
      bool bark = false;
      if (obstacles->topSurfaceAt(p.x, p.z, refY, topY, topN, bark) && topY > t.height) {
        t.height = topY;
        t.normal = topN;
        t.waterDepth = 0.f;
        t.surface = bark ? SurfaceKind::Grass : SurfaceKind::Rock;
      }
    }
    return t;
  }

  bool beginVault(V3 direction, const TerrainSample &here, const TerrainQueryFn &terrain) {
    const V3 end = position + direction * .65f;
    const auto ledge = effectiveGround(terrain, end, here.height);
    const float rise = ledge.height - here.height;
    if (rise < .45f || rise > 1.35f || ledge.normal.y < .74f)
      return false;

    // Locate the face and check head-on clearance before committing to the arc.
    // A continuous walkable incline should still allow an ordinary jump.
    float approach = 0.f, previous = here.height;
    bool face = false, rising = false;
    for (int i = 1; i <= 12; ++i) {
      const float fraction = float(i) / 12.f;
      const V3 p = position + direction * (.65f * fraction);
      const float h = effectiveGround(terrain, p, here.height).height;
      if (h > ledge.height + .025f)
        return false;
      face |= h - previous > (.65f / 12.f) * .90f;
      rising |= h > here.height + .025f;
      if (!rising)
        approach = fraction;
      previous = h;
    }
    if (!face)
      return false;
    vaultApproach_ = approach;
    vaultFrom_ = position;
    vaultTo_ = {end.x, ledge.height, end.z};
    vaultTime_ = 0.f;
    mode = LocomotionMode::Vaulting;
    return true;
  }

  void move(const HumanInput &in, const TerrainQueryFn &terrain, bool jump) {
    const TerrainSample here = effectiveGround(terrain, position, position.y);
    // std::clamp passes NaN through. A bad stick sample must not poison the position.
    auto axis = [](float v) { return std::isfinite(v) ? std::clamp(v, -1.f, 1.f) : 0.f; };
    const float f = axis(in.moveForward), r = axis(in.moveRight);
    const V3 forward = detail::forward(lookYaw);
    const V3 input = forward * f + cross(forward, detail::up) * r;
    const float strength = detail::saturate(detail::length(input));
    const V3 direction = unit(input);
    turn(in, input);
    if (mode == LocomotionMode::Vaulting) {
      vault(in, terrain);
      return;
    }
    const bool inWater = here.waterDepth > 1.15f && position.y <= here.height + here.waterDepth - .35f;
    if (supported() && position.y > here.height + .25f && !inWater)
      mode = LocomotionMode::Airborne;
    if (mode != LocomotionMode::Airborne || inWater)
      mode = surfaceMode(here, in.crouch);

    if (jump && supported()) {
      if (strength > .15f && beginVault(direction, here, terrain)) {
        vault(in, terrain);
        return;
      }
      mode = LocomotionMode::Airborne;
      anim.takeoffPhase = 0.f;
      velocity.y = 4.65f;
    }

    const bool swimming = mode == LocomotionMode::Swimming;
    const bool sprint = in.sprint && !in.crouch && !in.aimHeld;
    float pace = in.crouch ? 1.35f : sprint ? 6.4f * (.93f + .07f * stamina) : walk_ ? 1.45f : 3.6f;
    if (in.aimHeld || perspective == Perspective::FirstPerson) {
      const float back = std::min(0.f, f);
      pace *= 1.f - (.28f * back * back + .18f * r * r) / std::max(.000001f, f * f + r * r);
    }
    V3 desired = direction * (pace * strength);
    const float grade = -dot(direction, detail::horizontal(here.normal)) / std::max(.1f, here.normal.y);
    if (supported()) {
      desired = desired * (1.f / (1.f + .75f * std::max(0.f, grade)));
      if (mode == LocomotionMode::Wading)
        desired = desired * (1.f - .52f * detail::saturate((here.waterDepth - .10f) / .85f));
      if (here.normal.y < .74f) {
        const V3 downhill = unit(detail::horizontal(here.normal));
        desired = downhill * (1.3f + 3.f * (1.f - here.normal.y)) + desired * .12f;
      } else if (pivoting_)
        desired = {};
    } else if (swimming)
      desired = direction * (1.7f * strength);

    desiredVelocity = desired;
    const float acceleration =
        swimming ? 3.f
        : supported()
            ? (dot(desired, desired) < dot(detail::horizontal(velocity), detail::horizontal(velocity))
                   ? 23.f
                   : 9.8f) *
                  here.grip
            : 2.f;
    const V3 planar = detail::approach(detail::horizontal(velocity), desired, acceleration * dt);
    velocity.x = planar.x;
    velocity.z = planar.z;
    V3 next = position + planar * dt;
    if (obstacles && !obstacles->empty()) {
      const auto hit = obstacles->resolveCapsule(next, .34f, 1.75f, .24f);
      if (hit.hit) {
        next = next + hit.push;
        const float vn = dot(V3{velocity.x, 0.f, velocity.z}, hit.normal);
        if (vn < 0.f) {
          velocity.x -= hit.normal.x * vn;
          velocity.z -= hit.normal.z * vn;
        }
      }
    }
    TerrainSample below = effectiveGround(terrain, next, std::max(position.y, here.height));
    const float headClearance = in.crouch ? 1.15f : 1.72f;
    const bool hasCeiling = std::isfinite(below.ceiling) && below.ceiling < 1e8f;
    // A discontinuous lip or too-low tunnel aperture blocks horizontal entry.
    if (below.height > std::max(position.y, here.height) + .28f ||
        (hasCeiling && below.ceiling - below.height < 1.05f)) {
      next = position;
      below = here;
      velocity.x = velocity.z = 0.f;
    }
    if (supported() && next.y > below.height + .25f)
      mode = LocomotionMode::Airborne;
    if (mode == LocomotionMode::Airborne) {
      velocity.y -= planet::world.gravity * dt;
      next.y += velocity.y * dt;
      if (hasCeiling && next.y + headClearance > below.ceiling) {
        next.y = std::max(below.height, below.ceiling - headClearance);
        velocity.y = std::min(0.f, velocity.y);
      }
      if (next.y <= below.height && velocity.y <= 0.f) {
        audio.lastLandImpact = detail::saturate(-velocity.y / 8.f);
        audio.landImpact = audio.lastLandImpact;
        ++audio.landSequence;
        anim.landingPhase = 0.f;
        mode = surfaceMode(below, in.crouch);
        velocity.y = 0.f;
        next.y = below.height;
      }
    } else if (swimming) {
      if (jump)
        velocity.y = std::max(.9f, velocity.y);
      const float level = below.height + std::max(0.f, below.waterDepth - 1.25f);
      velocity.y += (25.f * (level - position.y) - 9.f * velocity.y) * dt;
      next.y = std::max(below.height, position.y + velocity.y * dt);
      if (hasCeiling && next.y + 1.45f > below.ceiling) {
        next.y = std::max(below.height, below.ceiling - 1.45f);
        velocity.y = std::min(0.f, velocity.y);
      }
      mode = surfaceMode(below, in.crouch);
    } else {
      next.y = below.height;
      velocity.y = (next.y - position.y) * simulationHz;
      mode = surfaceMode(below, in.crouch);
    }
    position = next;
  }

  void feet(const TerrainQueryFn &terrain, float brace) {
    const V3 facing = detail::forward(yaw), left = cross(detail::up, facing);
    const V3 travel = unit(detail::horizontal(velocity));
    const bool grounded = supported(), moving = grounded && speed > .08f;
    const float stancePart = .61f - .21f * detail::saturate((speed - 1.45f) / 4.95f);
    const float halfStep = moving ? std::min(.57f, .5f * speed * stancePart / anim.strideSpeed) : 0.f;
    V3 hips[2];
    float drop = 0.f;
    for (int i = 0; i < 2; ++i) {
      auto &foot = i == 0 ? anim.leftFoot : anim.rightFoot;
      auto &contact = contacts_[i];
      const float phase = std::fmod(anim.stridePhase + (i == 0 ? .5f : 0.f), 1.f);
      const V3 center = position + left * ((i == 0 ? 1.f : -1.f) * (.105f + .06f * brace));
      hips[i] = center + detail::up * (.965f - .38f * crouch_ - .10f * brace);
      if (!moving || phase < contact.previousPhase)
        contact.releasePhase = 1.f;
      if (moving && contact.stance && phase < stancePart) {
        const V3 offset = detail::horizontal(contact.pin - hips[i]);
        const float dy = std::max(0.f, hips[i].y - .26f - (foot.targetPos.y + ankleHeight));
        if (dy * dy + dot(offset, offset) > (thigh + shin) * (thigh + shin))
          contact.releasePhase = std::min(contact.releasePhase, phase);
      }
      contact.previousPhase = phase;
      const float release = std::min(stancePart, contact.releasePhase);
      const bool stance = grounded && (!moving || phase < release);
      const V3 strike = center + travel * halfStep;
      V3 target = center;
      foot.stepHeight = 0.f;
      if (stance) {
        // During stance the sole stays in the tangent frame as the root moves.
        // Replant an idle foot after a stationary body turn.
        if (!contact.initialized || !contact.stance ||
            (!moving && detail::length(detail::horizontal(contact.pin - center)) > .19f)) {
          contact.pin = strike;
          if (moving && contact.initialized && !contact.stance &&
              !(mocapSteps && (mode == LocomotionMode::Grounded || mode == LocomotionMode::Wading))) {
            if (i == 0) {
              audio.stepPulseL = 1.f;
              ++audio.stepSequenceL;
            } else {
              audio.stepPulseR = 1.f;
              ++audio.stepSequenceR;
            }
          }
        }
        target = contact.pin;
      } else if (moving) {
        if (!contact.initialized || contact.stance)
          contact.liftOff = contact.initialized ? contact.pin : center;
        const float swing = detail::saturate((phase - release) / (1.f - release));
        // Predict body travel to touchdown so the swing meets the next pin.
        const float remaining = (1.f - phase) / anim.strideSpeed;
        const V3 landing = strike + detail::horizontal(velocity) * remaining;
        target = contact.liftOff + (landing - contact.liftOff) * detail::smooth(swing);
        foot.stepHeight = (.075f + .012f * speed) * std::sin(detail::pi * swing);
      }
      TerrainSample surface = detail::ground(terrain, target);
      // A foot reaching across a cliff can see terrain far below the supporting
      // leg. Find a reachable foothold back toward the body before lowering the hips.
      const V3 probe = target;
      for (int j = 1; grounded && j <= 4; ++j) {
        const float lowHip = hips[i].y - .27f;
        const float dy = std::max(0.f, lowHip - (surface.height + ankleHeight));
        const V3 offset = detail::horizontal(target - hips[i]);
        if (dy * dy + dot(offset, offset) <= (thigh + shin) * (thigh + shin) &&
            surface.height <= position.y + .40f)
          break;
        target = probe + (position - probe) * (float(j) / 4.f);
        surface = detail::ground(terrain, target);
        if (stance)
          contact.pin = target;
      }
      target.y = grounded ? surface.height + foot.stepHeight : center.y;
      foot.targetPos = target;
      foot.poleHint = facing;
      foot.groundNormal = unit(foot.groundNormal + (surface.normal - foot.groundNormal) * .20f);
      foot.lockWeight += ((stance ? 1.f : 0.f) - foot.lockWeight) * .23f;
      contact.initialized = grounded;
      contact.stance = stance;
      const V3 ankle = target + detail::up * ankleHeight;
      const V3 offset = detail::horizontal(ankle - hips[i]);
      const float span = thigh + shin;
      const float verticalReach = std::sqrt(std::max(0.f, span * span - dot(offset, offset)));
      if (grounded)
        drop = std::min(drop, ankle.y + verticalReach - hips[i].y);
    }
    // Lower immediately when reach demands it. Ease back up after clearing a lip.
    anim.pelvisDrop = std::min(drop, anim.pelvisDrop + .055f * (drop - anim.pelvisDrop));
    for (int i = 0; i < 2; ++i) {
      auto &foot = i == 0 ? anim.leftFoot : anim.rightFoot;
      solveTwoBoneIK(hips[i] + detail::up * anim.pelvisDrop, foot.targetPos + detail::up * ankleHeight,
                     foot.poleHint, thigh, shin, foot.knee, foot.ankle);
    }
  }

  void animate(const HumanInput &in, const TerrainQueryFn &terrain, float previousSpeed) {
    speed = detail::length(detail::horizontal(velocity));
    const bool swim = mode == LocomotionMode::Swimming, bike = mode == LocomotionMode::MountedBike;
    const bool exerting = supported() && in.sprint && speed > 4.5f;
    stamina = detail::saturate(stamina + (exerting ? -.032f : .055f) * dt);
    audio.breathIntensity += ((exerting ? 1.f : 0.f) - audio.breathIntensity) * dt * (exerting ? .32f : .20f);
    audio.speed = speed;
    const TerrainSample below = detail::ground(terrain, position);
    audio.waterDepth = below.waterDepth;
    audio.mode = mode;
    audio.surface = mode == LocomotionMode::Wading ? SurfaceKind::ShallowWater
                    : swim                         ? SurfaceKind::DeepWater
                                                   : below.surface;
    crouch_ += ((in.crouch && supported() ? 1.f : 0.f) - crouch_) * .12f;
    const float movement = detail::saturate(speed / .8f);
    const float jog = detail::saturate((speed - 1.45f) / 2.15f);
    const float sprint = detail::saturate((speed - 3.6f) / 2.8f);
    const float stand = supported() ? 1.f - crouch_ : 0.f;
    const float turnWeight = stand * (1.f - movement) * detail::saturate(std::abs(yawRate_) / 5.f);
    anim.wIdle = stand * (1.f - movement) - turnWeight;
    anim.wTurnLeft = yawRate_ > 0.f ? turnWeight : 0.f;
    anim.wTurnRight = yawRate_ < 0.f ? turnWeight : 0.f;
    anim.wWalk = stand * movement * (1.f - jog);
    anim.wJog = stand * movement * (jog - sprint);
    anim.wSprint = stand * movement * sprint;
    anim.wCrouchIdle = supported() ? crouch_ * (1.f - movement) : 0.f;
    anim.wCrouchWalk = supported() ? crouch_ * movement : 0.f;
    anim.wAir = mode == LocomotionMode::Vaulting || mode == LocomotionMode::Airborne ? 1.f : 0.f;
    anim.takeoffPhase = std::min(1.f, anim.takeoffPhase + dt / .22f);
    anim.landingPhase = std::min(1.f, anim.landingPhase + dt / .28f);
    anim.wJumpStart = mode == LocomotionMode::Airborne ? 1.f - detail::smooth(anim.takeoffPhase) : 0.f;
    anim.wJumpLand = supported() ? (1.f - detail::smooth(anim.landingPhase)) * audio.lastLandImpact : 0.f;
    // Metres per complete right-to-right cycle, measured on the retargeted mannequin.
    const float uprightStride = 1.2713f * (1.f - jog) + 2.3614f * (jog - sprint) + 2.2969f * sprint;
    const float stride = uprightStride * (1.f - crouch_) + 1.1419f * crouch_;
    anim.strideSpeed = supported() && speed > .08f ? speed / stride : 0.f;
    anim.stridePhase = std::fmod(anim.stridePhase + anim.strideSpeed * dt, 1.f);
    anim.wBikeRide = bike ? 1.f : 0.f;
    anim.wSwimForward = swim ? movement : 0.f;
    anim.wSwimTread = swim ? 1.f - movement : 0.f;
    if (swim) {
      strokePhase_ += (.48f + .55f * movement) * dt;
      if (strokePhase_ >= 1.f) {
        strokePhase_ -= 1.f;
        audio.swimStrokePulse = 1.f;
        ++audio.strokeSequence;
      }
    } else
      strokePhase_ = 0.f;
    anim.headAimYaw = std::clamp(detail::wrap(lookYaw - yaw), -1.25f, 1.25f);
    anim.headAimPitch = lookPitch;
    const float acceleration = (speed - previousSpeed) * simulationHz;
    anim.leanForward +=
        (std::clamp(.014f * acceleration + .018f * speed, -.24f, .28f) - anim.leanForward) * .10f;
    anim.leanBank +=
        (std::clamp(.025f * yawRate_ * std::max(speed, pivoting_ ? 2.f : 0.f), -.30f, .30f) - anim.leanBank) *
        .12f;
    feet(terrain, supported() ? detail::saturate((.74f - below.normal.y) * 8.f) : 0.f);
  }

  V3 viewForward() const {
    return detail::forward(lookYaw) * std::cos(lookPitch) + detail::up * std::sin(lookPitch);
  }

  template <class HeightAt>
  static float armLimit(V3 anchor, V3 arm, const HeightAt &heightAt) {
    // Sweep the entire offset, including the shoulder, against the height field.
    // Refine the first hit; the eye must stay on the character's side of a ridge.
    const int samples = std::max(1, int(std::ceil(detail::length(arm) / .12f)));
    auto clear = [&](float u) {
      V3 p = anchor + arm * u;
      return p.y >= heightAt(p) + .16f;
    };
    for (int i = 1; i <= samples; ++i) {
      float high = float(i) / samples;
      if (clear(high))
        continue;
      float low = float(i - 1) / samples;
      for (int j = 0; j < 6; ++j) {
        float mid = .5f * (low + high);
        if (clear(mid))
          low = mid;
        else
          high = mid;
      }
      return low;
    }
    return 1.f;
  }

  void renderDirections(V3 &heading, V3 &forward) const {
    const float alpha = interpolationAlpha();
    heading = detail::forward(detail::mixAngle(prevLookYaw_, lookYaw, alpha) - yawResidual_);
    const float pitch = prevLookPitch_ + (lookPitch - prevLookPitch_) * alpha - pitchResidual_;
    forward = heading * std::cos(pitch) + detail::up * std::sin(pitch);
  }

  template <class HeightAt>
  void camera(const HumanInput &in, const HeightAt &heightAt) {
    const bool first = perspective == Perspective::FirstPerson,
               far = perspective == Perspective::ThirdPersonFar;
    const bool aim = in.aimHeld && !first && !far;
    const float height = (first ? 1.66f
                          : far ? 1.72f
                                : 1.58f) -
                         .50f * crouch_ - (mode == LocomotionMode::MountedBike ? .82f : 0.f);
    eyeHeight_ += (height - eyeHeight_) * .10f;
    armLength_ += ((first ? 0.f : far ? 4.4f : aim ? 1.55f : 2.65f) - armLength_) * .08f;
    shoulder_ += ((first ? 0.f : far ? .35f : aim ? .52f : .48f) - shoulder_) * .08f;
    fov_ += ((aim ? 52.f : first ? 72.f : far ? 68.f : 65.f) + 4.f * anim.wSprint - fov_) * .08f;
    const V3 target = position + detail::up * eyeHeight_;
    detail::spring(anchor_, anchorVelocity_, target, first ? 26.f : 16.f, dt);
    if (first) {
      anchor_.x = position.x;
      anchor_.z = position.z;
      anchorVelocity_.x = anchorVelocity_.z = 0.f;
    }
    const V3 right = cross(detail::forward(lookYaw), detail::up);
    const V3 arm = right * shoulder_ - viewForward() * armLength_;
    const float limit = armLimit(anchor_, arm, heightAt);
    // The collision limit is a hard constraint. Ease outward only when clear.
    detail::spring(collisionFraction_, collisionVelocity_, limit, 11.f, dt);
    if (collisionFraction_ > limit) {
      collisionFraction_ = limit;
      collisionVelocity_ = 0.f;
    }
    eye_ = anchor_ + arm * collisionFraction_;
    eye_.y = std::max(eye_.y, heightAt(eye_) + .16f);
  }

public:
  void reset(V3 at, float heading = 0.f, Perspective initial = Perspective::ThirdPersonNear) {
    const auto *keepObstacles = obstacles;
    *this = HumanState{};
    obstacles = keepObstacles;
    position = at;
    perspective = initial;
    if (initial == Perspective::FirstPerson) {
      armLength_ = shoulder_ = 0.f;
      eyeHeight_ = 1.66f;
      fov_ = 72.f;
    } else if (initial == Perspective::ThirdPersonFar) {
      armLength_ = 4.4f;
      shoulder_ = .35f;
      eyeHeight_ = 1.72f;
      fov_ = 68.f;
    }
    desiredYaw = yaw = lookYaw = heading;
    anchor_ = position + detail::up * eyeHeight_;
    eye_ = anchor_ - detail::forward(yaw) * armLength_ +
           cross(detail::forward(yaw), detail::up) * shoulder_;
    snapshot();
  }

  void step(float elapsed, const HumanInput &in, const TerrainQueryFn &terrain = {}) {
    step(elapsed, in, terrain, [&](V3 p) { return detail::ground(terrain, p).height; }, [] {});
  }

  // The rider and vehicle advance on the same clock, even on zero-tick display frames.
  template <class HeightAt, class BeforeTick>
  void step(float elapsed, const HumanInput &in, const TerrainQueryFn &terrain, const HeightAt &heightAt,
            BeforeTick beforeTick) {
    if (in.reset && !lastReset_) {
      V3 at = position;
      at.y = detail::ground(terrain, at).height;
      reset(at, yaw);
    }
    if (in.walkToggle && !lastWalk_)
      walk_ = !walk_;
    if (in.togglePerspectivePressed && !lastToggle_)
      perspective = perspective == Perspective::ThirdPersonNear  ? Perspective::ThirdPersonFar
                    : perspective == Perspective::ThirdPersonFar ? Perspective::FirstPerson
                                                                 : Perspective::ThirdPersonNear;
    jumpPending_ |= in.jumpPressed && !lastJump_;
    lastJump_ = in.jumpPressed;
    lastWalk_ = in.walkToggle;
    lastToggle_ = in.togglePerspectivePressed;
    lastReset_ = in.reset;
    const float frameDt = std::clamp(std::isfinite(elapsed) ? elapsed : 0.f, 0.f, .25f);
    const float mouseYaw = std::isfinite(in.lookYawDelta) ? detail::wrap(in.lookYawDelta) : 0.f;
    const float oldPitch = lookPitch;
    lookYaw = detail::wrap(lookYaw + mouseYaw);
    if (std::isfinite(in.lookPitchDelta))
      lookPitch =
          std::clamp(lookPitch + in.lookPitchDelta, -82.f * detail::pi / 180.f, 82.f * detail::pi / 180.f);
    // Input belongs to this display frame. Shift both tick endpoints, then
    // spread a small part of the input over the next few milliseconds.
    prevLookYaw_ = detail::wrap(prevLookYaw_ + mouseYaw);
    prevLookPitch_ += lookPitch - oldPitch;
    const float decay = std::exp(-frameDt / .009f);
    yawResidual_ = (yawResidual_ + .5f * mouseYaw) * decay;
    pitchResidual_ = (pitchResidual_ + .5f * (lookPitch - oldPitch)) * decay;
    audio.stepPulseL = audio.stepPulseR = audio.swimStrokePulse = audio.landImpact = 0.f;
    accumulator_ += frameDt;
    constexpr double tick = 1.0 / simulationHz;
    while (accumulator_ + 1e-8 >= tick) {
      accumulator_ = std::max(0., accumulator_ - tick);
      snapshot();
      beforeTick();
      const float previousSpeed = speed;
      if (mode != LocomotionMode::MountedBike)
        move(in, terrain, jumpPending_);
      jumpPending_ = false;
      animate(in, terrain, previousSpeed);
      camera(in, heightAt);
    }
    // Orbit immediately about the interpolated anchor, including on frames with
    // no tick. Sweep a changed orbit before exposing the eye to the renderer.
    const float alpha = interpolationAlpha();
    const V3 eye = prevEye_ + (eye_ - prevEye_) * alpha;
    const V3 anchor = prevAnchor_ + (anchor_ - prevAnchor_) * alpha;
    const float reach = prevReach_ + (armLength_ * collisionFraction_ - prevReach_) * alpha;
    const float shoulder = prevShoulder_ + (shoulder_ * collisionFraction_ - prevShoulder_) * alpha;
    V3 heading, forward;
    renderDirections(heading, forward);
    const V3 arm = cross(heading, detail::up) * shoulder - forward * reach;
    V3 safe = eye;
    const V3 offset = (anchor + arm) - eye;
    if (dot(offset, offset) > 1e-10f)
      safe = anchor + arm * armLimit(anchor, arm, heightAt);
    // The chord between two clear samples may still cut across a terrain lip.
    safe.y = std::max(safe.y, heightAt(safe) + .16f);
    renderEyeCorrection_ = safe - eye;
  }

  float interpolationAlpha() const { return detail::saturate(float(accumulator_ * simulationHz)); }
  V3 renderPosition() const { return prevPosition_ + (position - prevPosition_) * interpolationAlpha(); }
  V3 renderCameraAnchor() const { return prevAnchor_ + (anchor_ - prevAnchor_) * interpolationAlpha(); }
  V3 renderVelocity() const { return prevVelocity_ + (velocity - prevVelocity_) * interpolationAlpha(); }
  float renderYaw() const { return detail::mixAngle(prevYaw_, yaw, interpolationAlpha()); }
  float renderStridePhase() const {
    const float delta = std::remainder(anim.stridePhase - prevStridePhase_, 1.f);
    const float phase = prevStridePhase_ + delta * interpolationAlpha();
    return phase - std::floor(phase);
  }
  void computeRenderCamera(V3 &outEye, V3 &outForward, V3 &outUp, float &outFovDeg) const {
    const float alpha = interpolationAlpha();
    outEye = prevEye_ + (eye_ - prevEye_) * alpha + renderEyeCorrection_;
    V3 heading;
    renderDirections(heading, outForward);
    outUp = cross(cross(heading, detail::up), outForward);
    outFovDeg = prevFov_ + (fov_ - prevFov_) * alpha;
  }

  const HumanAudioTelemetry &audioTelemetry() const { return audio; }

  void computeCamera(V3 &outEye, V3 &outForward, V3 &outUp, float &outFovDeg) const {
    outEye = eye_;
    outForward = viewForward();
    outUp = cross(cross(detail::forward(lookYaw), detail::up), outForward);
    outFovDeg = fov_;
  }

  // While riding, call with the updated seat pose before each step.
  void enterMountedBike(V3 seatPos, float bikeYaw) {
    const bool mounting = mode != LocomotionMode::MountedBike;
    if (mounting) {
      lookYaw = bikeYaw;
      anim = {};
      anim.wIdle = 0.f;
      anim.wBikeRide = 1.f;
      contacts_[0] = contacts_[1] = {};
    } else
      lookYaw = detail::wrap(lookYaw + detail::wrap(bikeYaw - yaw));
    mode = LocomotionMode::MountedBike;
    audio.mode = mode;
    if (mounting)
      relocateCamera(seatPos);
    position = seatPos;
    yaw = bikeYaw;
    velocity = {};
    speed = yawRate_ = 0.f;
    pivoting_ = false;
    if (mounting)
      snapshot();
  }

  void exitMountedBike(V3 dismountPos, float heading) {
    relocateCamera(dismountPos);
    position = dismountPos;
    velocity = {};
    speed = 0.f;
    desiredYaw = yaw = lookYaw = heading;
    mode = LocomotionMode::Grounded;
    audio.mode = mode;
    anim = {};
    contacts_[0] = contacts_[1] = {};
    snapshot();
  }

  void shiftOrigin(float dx, float dz) {
    const V3 offset{dx, 0.f, dz};
    prevPosition_ = prevPosition_ - offset;
    prevEye_ = prevEye_ - offset;
    prevAnchor_ = prevAnchor_ - offset;
    anchor_ = anchor_ - offset;
    position = position - offset;
    eye_ = eye_ - offset;
    vaultFrom_ = vaultFrom_ - offset;
    vaultTo_ = vaultTo_ - offset;
    for (auto &c : contacts_) {
      c.pin = c.pin - offset;
      c.liftOff = c.liftOff - offset;
    }
    for (auto *foot : {&anim.leftFoot, &anim.rightFoot}) {
      foot->targetPos = foot->targetPos - offset;
      foot->knee = foot->knee - offset;
      foot->ankle = foot->ankle - offset;
    }
  }
};

} // namespace human_char
