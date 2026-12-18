#pragma once

#include "human_physics.hpp"
#include "motion_matching.hpp"
#include <optional>

namespace human_char {

struct RiderContacts {
  V3 leftWrist, rightWrist, leftSole, rightSole; // rider model space
};

// Model-space corrections use the authored joint lengths and the rest ankle's
// height above the sole. Descendants (including garment joints) follow each edit.
class HumanRig {
  using Pose = pbr_asset::BonePose;
  enum Joint {
    Hips,
    Spine,
    Spine1,
    Spine2,
    Neck,
    Head,
    ShoulderL,
    UpperArmL,
    ForearmL,
    HandL,
    ShoulderR,
    UpperArmR,
    ForearmR,
    HandR,
    ThighL,
    ShinL,
    FootL,
    ToeL,
    ThighR,
    ShinR,
    FootR,
    ToeR,
    JointCount
  };
  const pbr_asset::Package &pkg;
  std::array<int, JointCount> bones;
  enum Action {
    Idle,
    Walk,
    Jog,
    Sprint,
    TurnLeft,
    TurnRight,
    Air,
    CrouchIdle,
    CrouchWalk,
    Tread,
    Swim,
    Bike,
    Takeoff,
    Landing,
    ActionCount
  };
  std::array<int, ActionCount> clips;
  std::array<float, ActionCount> smoothed{};
  std::array<V3, 2> terrainNormals{detail::up, detail::up};
  std::array<float, 2> terrainOffsets{};
  bool snapTerrain = true;
  double previousTime = -1.;
  std::optional<motion_matching::MotionMatcher> matcher;
  std::array<int, motion_matching::BoneCount> motionBones{};
  std::array<V3, motion_matching::BoneCount> motionBindOffset{};
  motion_matching::Inertializer switchSpring;
  motion_matching::Pose displayed{}, lastTarget{};
  motion_matching::Velocity displayedVelocity{};
  bool havePose = false, active = false, changedSpace = false;
  float transitionAge = 10.f;
  std::array<std::vector<int>, JointCount> descendants;
  const std::vector<Pose> restLocal;
  std::vector<Pose> local, sample;
  std::vector<Matrix> model, bind, footPose;

  static V3 origin(const Matrix &m) { return {m.e[12], m.e[13], m.e[14]}; }
  V3 joint(Joint j) const { return origin(model[bones[j]]); }

  void rotate(Joint j, Matrix rotation) {
    const V3 pivot = joint(j);
    const Matrix around =
        pbr_asset::translationMatrix(pivot) * rotation * pbr_asset::translationMatrix(pivot * -1.f);
    for (int child : descendants[j])
      model[child] = around * model[child];
  }

  void align(Joint j, V3 from, V3 to, float weight) {
    from = unit(from);
    to = unit(to);
    V3 axis = cross(from, to);
    float sine = detail::length(axis), cosine = dot(from, to);
    if (sine < .00001f) {
      if (cosine >= 0.f)
        return;
      axis = cross(from, std::abs(from.x) < .8f ? V3{1, 0, 0} : V3{0, 1, 0});
    }
    rotate(j, pbr_asset::rotationAxisMatrix(axis, weight * std::atan2(sine, cosine)));
  }

  void reach(Joint upper, Joint lower, Joint end, V3 target, V3 pole, float weight) {
    const V3 a = joint(upper), b = joint(lower), c = joint(end);
    V3 bend, tip;
    solveTwoBoneIK(a, target, pole, detail::length(b - a), detail::length(c - b), bend, tip);
    align(upper, b - a, bend - a, weight);
    align(lower, joint(end) - joint(lower), tip - bend, weight);
  }

  void alignRestDirection(Joint j, V3 rest, V3 target, float weight) {
    const Matrix skin = model[bones[j]] * pkg.bones[bones[j]].inverseBindMatrix;
    align(j, survey_bike::detail::transformVector(skin, rest), target, weight);
  }

  struct Contact {
    Joint thigh, shin, ankle;
    V3 target, normal;
    float weight, dy;
  };

  Contact contact(const HumanState &h, const TerrainQueryFn &ground, Joint thigh, Joint shin, Joint ankle,
                  Joint toe, float damping, bool grounded) {
    const V3 foot = joint(ankle), tip = joint(toe);
    const V3 forward = detail::forward(h.yaw), left = cross(detail::up, forward);
    // Off the ground, ease any terrain offset back to the sampled FK instead of dropping it in one frame.
    TerrainSample surface{h.position.y};
    if (grounded)
      surface = detail::ground(ground, h.position + left * foot.x + forward * foot.z);
    const V3 normal{dot(surface.normal, left), surface.normal.y, dot(surface.normal, forward)};
    const float lift = std::min(foot.y - origin(bind[bones[ankle]]).y, tip.y - origin(bind[bones[toe]]).y);
    const float weight = detail::smooth((.14f - lift) / .12f);
    // The bake already grounds the rolled heel/toe on a plane. Add only the
    // terrain displacement so a flat surface produces exactly the sampled FK.
    const size_t index = ankle == FootL ? 0 : 1;
    auto &height = terrainOffsets[index];
    auto &slope = terrainNormals[index];
    height += (std::clamp(surface.height - h.position.y, -.35f, .35f) - height) * damping;
    slope = unit(slope + (normal - slope) * damping);
    // Tilting the sole about the ankle requires a small rise on a steep grade.
    const float ankleRise = foot.y * (1.f / std::max(.7f, slope.y) - 1.f);
    const float dy = std::clamp(height + ankleRise, -.35f, .35f) * weight;
    return {thigh, shin, ankle, foot + detail::up * dy, slope, weight, dy};
  }

  void plant(const Contact &c) {
    if (detail::length(joint(c.ankle) - c.target) > .0001f) {
      // Keep the animated knee plane and restore the animated ankle orientation after reaching.
      const auto &footBones = descendants[c.ankle];
      footPose.clear();
      for (int bone : footBones)
        footPose.push_back(model[bone]);
      const V3 oldAnkle = joint(c.ankle);
      V3 pole = joint(c.shin) - joint(c.thigh);
      const V3 axis = unit(joint(c.ankle) - joint(c.thigh));
      pole = pole - axis * dot(pole, axis);
      if (dot(pole, pole) < .000025f)
        pole = {0, 0, 1};
      reach(c.thigh, c.shin, c.ankle, c.target, pole, 1.f);
      const V3 shift = joint(c.ankle) - oldAnkle;
      for (size_t i = 0; i < footBones.size(); ++i) {
        auto &m = model[footBones[i]] = footPose[i];
        m.e[12] += shift.x;
        m.e[13] += shift.y;
        m.e[14] += shift.z;
      }
    }
    align(c.ankle, detail::up, c.normal, c.weight);
  }

  // Recover the corrected local joints (including saddle, footpegs and terrain IK)
  // so a source switch can start from the pose actually visible on screen.
  static motion_matching::Quat rigidRotation(const Matrix &m) {
    const auto &v = m.e;
    const float trace = v[0] + v[5] + v[10];
    if (trace > 0.f) {
      float s = 2.f * std::sqrt(1.f + trace);
      return {(v[6] - v[9]) / s, (v[8] - v[2]) / s, (v[1] - v[4]) / s, .25f * s};
    }
    const int i = v[0] >= v[5] && v[0] >= v[10] ? 0 : v[5] >= v[10] ? 1 : 2;
    const int j = (i + 1) % 3, k = (i + 2) % 3;
    const float s = 2.f * std::sqrt(1.f + v[5 * i] - v[5 * j] - v[5 * k]);
    motion_matching::Quat q{};
    q[i] = .25f * s;
    q[j] = (v[4 * i + j] + v[4 * j + i]) / s;
    q[k] = (v[4 * i + k] + v[4 * k + i]) / s;
    q[3] = (v[4 * j + k] - v[4 * k + j]) / s;
    return q;
  }

  void blendSource(bool useMotion, float dt, std::vector<Matrix> &palette) {
    using namespace motion_matching;
    const bool change = havePose && (active != useMotion || changedSpace);
    motion_matching::Pose target;
    Velocity velocity{};
    for (int i = 0; i < BoneCount; ++i) {
      const int bone = motionBones[i], parent = pkg.bones[bone].parentIndex;
      const Matrix m =
          parent < 0 ? model[bone] : survey_bike::detail::inverseRigid(model[parent]) * model[bone];
      target[i] = {origin(m), rigidRotation(m), local[bone].scale};
      if (havePose && !change && dt > 1e-6f) {
        velocity[i].linear = (target[i].pos - lastTarget[i].pos) * (1.f / dt);
        velocity[i].angular = logRotation(product(target[i].rot, inverse(lastTarget[i].rot))) * (1.f / dt);
      }
    }
    lastTarget = target;
    if (change) {
      switchSpring.transition(displayed, displayedVelocity, target, velocity);
      transitionAge = 0.f;
    }
    // The first sample of a new source exactly reproduces the outgoing pose.
    if (transitionAge < 1.5f) {
      switchSpring.update(change ? 0.f : dt, target, velocity);
      for (int i = 0; i < BoneCount; ++i)
        local[motionBones[i]] = target[i];
      pbr_asset::evaluateSkinMatrices(pkg, local, palette, model);
      transitionAge += change ? 0.f : dt;
    }
    displayed = target;
    displayedVelocity = velocity;
    havePose = true;
    active = useMotion;
    changedSpace = false;
  }

public:
  // Mounts change coordinate frames. Keep only the outgoing local pose for the new transition.
  void reset(bool retainPose = false) {
    havePose = retainPose && havePose;
    changedSpace = true;
    transitionAge = 10.f;
    active = false;
    switchSpring = {};
    if (matcher)
      matcher->reset({}, 0.f);
    previousTime = -1.;
    snapTerrain = true;
    terrainOffsets = {};
    terrainNormals = {detail::up, detail::up};
  }

  void shift(float dx, float dz) {
    if (matcher)
      matcher->shift(dx, dz);
  }

  bool hasMotion() const { return matcher.has_value(); }
  const motion_matching::MotionMatcher *motion() const { return active ? &*matcher : nullptr; }
  V3 ankle(bool right) const { return joint(right ? FootR : FootL); }

  explicit HumanRig(const pbr_asset::Package &package, const motion_matching::Database *database = nullptr)
      : pkg(package), restLocal(package.bindPose()) {
    const char *names[] = {"hips",       "spine",       "spine1",    "spine2", "neck",       "head",
                           "shoulder_l", "upper_arm_l", "forearm_l", "hand_l", "shoulder_r", "upper_arm_r",
                           "forearm_r",  "hand_r",      "thigh_l",   "shin_l", "foot_l",     "toe_l",
                           "thigh_r",    "shin_r",      "foot_r",    "toe_r"};
    const char *actions[] = {"idle",         "walk",      "jog",         "sprint",      "turn_left",
                             "turn_right",   "jump_air",  "crouch_idle", "crouch_walk", "swim_tread",
                             "swim_forward", "bike_ride", "jump_start",  "jump_land"};
    for (size_t j = 0; j < bones.size(); ++j) {
      bones[j] = pkg.findBone(names[j]);
      if (bones[j] < 0)
        throw std::runtime_error(std::string("Missing human joint: ") + names[j]);
      for (size_t i = 0; i < pkg.bones.size(); ++i)
        for (int parent = int(i); parent >= 0; parent = pkg.bones[parent].parentIndex)
          if (parent == bones[j]) {
            descendants[j].push_back(int(i));
            break;
          }
    }
    for (size_t i = 0; i < clips.size(); ++i)
      clips[i] = pkg.findClip(actions[i]); // A fitted outfit may carry only the rest pose.
    if (database) {
      for (size_t i = 0; i < motionBones.size(); ++i) {
        const int jointIndex = pkg.findBone(database->names[i]);
        const int p = database->parents[i];
        if (jointIndex < 0 || pkg.bones[jointIndex].parentIndex != (p < 0 ? -1 : motionBones[p]))
          throw std::runtime_error("Incompatible motion hierarchy: " + database->names[i]);
        motionBones[i] = jointIndex;
        motionBindOffset[i] = restLocal[jointIndex].pos - database->bind[i].pos;
      }
      matcher.emplace(*database);
    }
    std::vector<Matrix> palette;
    pbr_asset::evaluateSkinMatrices(pkg, restLocal, palette, bind);
  }

  void evaluate(const HumanState &h, double clock, std::vector<Matrix> &palette,
                const RiderContacts *rider = nullptr, const TerrainQueryFn &ground = {}) {
    const auto &a = h.anim;
    const float weights[] = {a.wIdle,
                             a.wWalk,
                             a.wJog,
                             a.wSprint,
                             a.wTurnLeft,
                             a.wTurnRight,
                             a.wAir * (1.f - (clips[Takeoff] >= 0 ? a.wJumpStart : 0.f)),
                             a.wCrouchIdle,
                             a.wCrouchWalk,
                             a.wSwimTread,
                             a.wSwimForward,
                             a.wBikeRide,
                             a.wJumpStart,
                             a.wJumpLand};
    const float dt = previousTime < 0. ? 0.f : float(std::max(0., clock - previousTime));
    const bool useMotion =
        matcher && (h.mode == LocomotionMode::Grounded || h.mode == LocomotionMode::Wading);
    const float damping = previousTime < 0. ? 1.f : -std::expm1(-dt / .10f);
    previousTime = clock;
    float total = 0.f;
    for (size_t i = 0; i < clips.size(); ++i) {
      const float land = clips[Landing] >= 0 && i < Takeoff ? 1.f - a.wJumpLand : 1.f;
      smoothed[i] += (weights[i] * land - smoothed[i]) * damping;
      const float w = smoothed[i];
      if (useMotion || w < .0001f || clips[i] < 0)
        continue;
      const bool stride = (i >= Walk && i <= Sprint) || i == CrouchWalk;
      const float duration = pkg.clips[clips[i]].duration;
      const float t = stride         ? a.stridePhase * duration
                      : i == Takeoff ? a.takeoffPhase * duration
                      : i == Landing ? a.landingPhase * duration
                                     : clock;
      pbr_asset::sampleClip(pkg, clips[i], t, i < Takeoff, sample);
      total += w;
      if (total == w)
        local = sample;
      else
        pbr_asset::blendPoses(local, sample, w / total, local);
    }
    if (total == 0.f)
      local = restLocal;
    if (useMotion) {
      motion_matching::RootTransform root{h.position, h.yaw, h.velocity};
      if (!active || changedSpace)
        matcher->reset(root.position, root.yaw);
      matcher->update(dt, h.desiredVelocity, h.desiredYaw, &root);
      for (size_t i = 0; i < motionBones.size(); ++i) {
        auto &bone = local[motionBones[i]] = matcher->pose[i];
        bone.pos = bone.pos + motionBindOffset[i];
      }
    }
    pbr_asset::evaluateSkinMatrices(pkg, local, palette, model, [&](std::vector<Matrix> &) {
      using pbr_asset::rotationAxisMatrix;
      const float lean = useMotion ? .35f : 1.f;
      rotate(Spine, rotationAxisMatrix({0, 0, 1}, -lean * a.leanBank) *
                        rotationAxisMatrix({1, 0, 0}, lean * a.leanForward));
      const float aim = useMotion && h.perspective != Perspective::FirstPerson ? .4f : 1.f;
      for (auto [joint, fraction] : {std::pair{Spine2, .20f}, {Neck, .34f}, {Head, .46f}})
        rotate(joint, rotationAxisMatrix({0, 1, 0}, fraction * aim * a.headAimYaw) *
                          rotationAxisMatrix({1, 0, 0}, -fraction * aim * a.headAimPitch));
      if (rider) {
        const float grip = detail::smooth(smoothed[Bike]);
        auto hand = [&](Joint arm, Joint forearm, Joint wrist, V3 to, float side) {
          reach(arm, forearm, wrist, to, {side, -.7f, -.6f}, grip);
          alignRestDirection(wrist, {0, -1, 0}, {0, -.65f, .76f}, grip);
        };
        auto foot = [&](Joint thigh, Joint shin, Joint ankle, V3 sole, float side) {
          reach(thigh, shin, ankle, sole + detail::up * origin(bind[bones[ankle]]).y, {side * .38f, 0, 1},
                grip);
          alignRestDirection(ankle, detail::up, detail::up, grip);
        };
        hand(UpperArmL, ForearmL, HandL, rider->leftWrist, 1.f);
        hand(UpperArmR, ForearmR, HandR, rider->rightWrist, -1.f);
        foot(ThighL, ShinL, FootL, rider->leftSole, 1.f);
        foot(ThighR, ShinR, FootR, rider->rightSole, -1.f);
      } else if (ground) {
        const bool grounded = h.mode == LocomotionMode::Grounded || h.mode == LocomotionMode::Wading ||
                              h.mode == LocomotionMode::Crouching;
        const float terrainDamping = grounded && snapTerrain ? 1.f : 1.f - std::pow(1.f - damping, 2.f);
        const auto l = contact(h, ground, ThighL, ShinL, FootL, ToeL, terrainDamping, grounded);
        const auto r = contact(h, ground, ThighR, ShinR, FootR, ToeR, terrainDamping, grounded);
        const float drop = std::min({0.f, l.dy, r.dy});
        for (int child : descendants[Hips])
          model[child].e[13] += drop;
        plant(l);
        plant(r);
        snapTerrain = snapTerrain && !grounded;
      }
    });
    if (matcher)
      blendSource(useMotion, dt, palette);
  }
};
} // namespace human_char
