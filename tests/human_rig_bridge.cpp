#include "human_rig.hpp"
#include <iostream>

using namespace human_char;

static void require(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}
static void checkClips(const pbr_asset::Package &pkg) {
  std::vector<pbr_asset::BonePose> pose;
  std::vector<Matrix> palette, model, start;
  for (std::string name :
       {"idle", "walk", "jog", "sprint", "crouch_idle", "crouch_walk", "jump_start", "jump_air", "jump_land",
        "swim_tread", "swim_forward", "bike_ride", "turn_left", "turn_right", "interact"}) {
    const int id = pkg.findClip(name);
    require(id >= 0, name.c_str());
    const auto &c = pkg.clips[id];
    require(c.duration > 0.f && c.frameCount > 1, "Empty animation");
    const bool loop = name != "jump_start" && name != "jump_land" && name != "interact";
    const bool gait = name == "walk" || name == "jog" || name == "sprint" || name == "crouch_walk";
    for (int f = 0; f <= 64; ++f) {
      // Sample the actual end key, bypassing the sampler's modulo operation.
      pbr_asset::sampleClip(pkg, id, c.duration * (float(f) / 64.f), false, pose);
      pbr_asset::evaluateSkinMatrices(pkg, pose, palette, model);
      if (f == 0)
        start = model;
      for (size_t j = 0; j < model.size(); ++j)
        for (size_t k = 0; k < 16; ++k) {
          require(std::isfinite(model[j].e[k]), "Nonfinite animation key");
          if (loop && f == 64)
            require(std::abs(start[j].e[k] - model[j].e[k]) < .001f, "Loop seam");
        }
      auto joint = [&](const std::string &key) {
        const auto &m = model[pkg.findBone(key)];
        return V3{m.e[12], m.e[13], m.e[14]};
      };
      if (gait && (f == 0 || f == 32)) {
        const float side = f == 0 ? 1.f : -1.f;
        require(side * (joint("foot_r").z - joint("foot_l").z) > .025f, "Foot-strike phase mismatch");
        if (name != "crouch_walk")
          require(side * (joint("hand_l").z - joint("hand_r").z) > .12f, "Arm swing out of phase");
      }
      for (std::string side : {"_l", "_r"}) {
        const V3 thigh = joint("thigh" + side), knee = joint("shin" + side), ankle = joint("foot" + side);
        const V3 arm = joint("upper_arm" + side), elbow = joint("forearm" + side),
                 wrist = joint("hand" + side);
        if (gait || name == "idle" || name == "bike_ride") {
          require(cross(unit(knee - thigh), unit(ankle - knee)).x > -.05f, "Inverted knee");
          require((side == "_l" ? wrist.x : -wrist.x) > .10f, "Wrist crosses torso");
        }
        if (name == "idle" || name == "walk")
          require(arm.y - elbow.y > .18f && elbow.y - wrist.y > .1f, "Arm stuck in bind pose");
      }
    }
  }
}

static void checkStride(const pbr_asset::Package &pkg, const std::string &name) {
  HumanState h;
  HumanInput input;
  input.moveForward = 1;
  input.walkToggle = name == "walk";
  input.crouch = name == "crouch_walk";
  input.sprint = name == "sprint";
  for (int i = 0; i < 180; ++i)
    h.step(1.f / 120.f, input);
  const float stride = h.speed / h.anim.strideSpeed;
  const int clip = pkg.findClip(name);
  std::vector<pbr_asset::BonePose> pose;
  std::vector<Matrix> skin, model;
  for (int side = 0; side < 2; ++side) {
    const std::string suffix = side == 0 ? "_r" : "_l";
    const float x = side == 0 ? -.113f : .113f;
    std::array<V3, 2> previous{};
    float drift = 0;
    int contacts = 0;
    for (int tick = 0; tick <= 60; ++tick) {
      const float phase = .5f * side + tick / 120.f;
      pbr_asset::sampleClip(pkg, clip, phase * pkg.clips[clip].duration, true, pose);
      pbr_asset::evaluateSkinMatrices(pkg, pose, skin, model);
      auto probe = [&](const std::string &bone, float z) {
        const auto &m = skin[pkg.findBone(bone + suffix)];
        return survey_bike::detail::transformVector(m, {x, 0, z}) +
               V3{m.e[12], m.e[13], m.e[14] + phase * stride};
      };
      const std::array<V3, 2> sole{probe("foot", -.09f), probe("toe", .186f)};
      const int j = sole[0].y < sole[1].y ? 0 : 1;
      if (tick && sole[j].y < .015f && previous[j].y < .015f) {
        ++contacts;
        drift += sole[j].z - previous[j].z;
        require(std::abs(drift) < .035f, "Stance travel diverges from ground speed");
      }
      previous = sole;
    }
    require(contacts > 15, "No sustained sole contact");
  }
}

static void checkTerrain(const pbr_asset::Package &pkg) {
  HumanState h;
  h.position = {7, 2, -5};
  h.yaw = .62f;
  h.anim.wIdle = 0;
  h.anim.wWalk = 1;
  h.anim.stridePhase = .21f;
  std::vector<Matrix> fk, flat, grade, bind, unused;
  pbr_asset::evaluateSkinMatrices(pkg, pkg.bindPose(), unused, bind);
  HumanRig(pkg).evaluate(h, 0, fk);
  auto ankle = [&](const std::vector<Matrix> &palette, const char *name) {
    const int j = pkg.findBone(name);
    const auto m = palette[j] * bind[j];
    return V3{m.e[12], m.e[13], m.e[14]};
  };
  int queries = 0;
  const V3 forward = detail::forward(h.yaw), left = cross(detail::up, forward);
  HumanRig(pkg).evaluate(h, 0, flat, nullptr, [&](float x, float z) {
    const auto foot = ankle(fk, queries++ == 0 ? "foot_l" : "foot_r");
    const auto expected = h.position + left * foot.x + forward * foot.z;
    require(std::hypot(expected.x - x, expected.z - z) < .001f, "Terrain query misses animated ankle");
    return TerrainSample{h.position.y};
  });
  require(queries == 2, "Expected two ankle queries");
  for (size_t j = 0; j < fk.size(); ++j)
    for (size_t k = 0; k < 16; ++k)
      require(std::abs(flat[j].e[k] - fk[j].e[k]) < .0001f, "Flat terrain overrides the animation");
  HumanRig(pkg).evaluate(h, 0, grade, nullptr, [&](float x, float) {
    return TerrainSample{h.position.y + .25f * (x - h.position.x), unit({-.25f, 1, 0})};
  });
  for (auto name : {"foot_l", "foot_r"}) {
    const auto d = ankle(grade, name) - ankle(fk, name);
    require(std::hypot(d.x, d.z) < .001f, "Terrain IK displaced the foot horizontally");
  }
  // Leaving the ground eases the terrain offset out; a reset clears it at once.
  const TerrainQueryFn slope = [&](float x, float) {
    return TerrainSample{h.position.y + .25f * (x - h.position.x), unit({-.25f, 1, 0})};
  };
  HumanRig rig(pkg);
  std::vector<Matrix> planted, takeoff, cleared;
  rig.evaluate(h, 0, planted, nullptr, slope);
  h.mode = LocomotionMode::Airborne;
  rig.evaluate(h, 1.f / 120.f, takeoff, nullptr, slope);
  float offset = 0.f;
  for (auto name : {"foot_l", "foot_r"}) {
    const float held = ankle(planted, name).y - ankle(fk, name).y;
    const float eased = ankle(takeoff, name).y - ankle(fk, name).y;
    offset = std::max(offset, std::abs(held));
    require(std::abs(eased - held) < .25f * std::abs(held) + .0005f, "Foot IK pops at takeoff");
  }
  require(offset > .01f, "Slope produced no foot offset");
  rig.reset();
  rig.evaluate(h, 2.f / 120.f, cleared, nullptr, slope);
  for (auto name : {"foot_l", "foot_r"})
    require(detail::length(ankle(cleared, name) - ankle(fk, name)) < .0005f, "Reset kept stale foot IK");
  h.mode = LocomotionMode::Grounded;
}

int main(int argc, char **argv) {
  if (argc < 2 || !std::filesystem::exists(argv[1]))
    return 77;
  const auto pkg = pbr_asset::Package::load(argv[1]);
  if (argc == 3 && std::string(argv[2]) == "--clips") {
    checkClips(pkg);
    checkTerrain(pkg);
    for (auto gait : {"walk", "jog", "sprint", "crouch_walk"})
      checkStride(pkg, gait);
    return 0;
  }
  require(pkg.bones.size() == 22 && pkg.clips.size() == 15, "Incomplete mannequin");
  for (const auto &b : pkg.bones)
    require(bool(b.flags & pbr_asset::kBoneFlagHeadMask) == (b.name == "head" || b.name == "neck"),
            "First-person mask mismatch");
  HumanRig rig(pkg);
  std::vector<Matrix> palette;
  int tick = 0;
  HumanState h;
  const RiderContacts contacts{
      {.36f, 1.023f, .434f}, {-.36f, 1.023f, .434f}, {.25f, -.03f, .15f}, {-.25f, -.03f, .15f}};
  auto exercise = [&](HumanInput in, const TerrainQueryFn &terrain = {}) {
    for (int i = 0; i < 160; ++i) {
      h.step(1.f / 120.f, in, terrain);
      rig.evaluate(h, float(++tick) / 120.f, palette,
                   h.mode == LocomotionMode::MountedBike ? &contacts : nullptr);
      require(palette.size() == pkg.bones.size(), "Incomplete palette");
      for (const auto &m : palette) {
        for (auto x : m.e)
          require(std::isfinite(x), "Nonfinite skin matrix");
        const V3 x{m.e[0], m.e[1], m.e[2]}, y{m.e[4], m.e[5], m.e[6]}, z{m.e[8], m.e[9], m.e[10]};
        require(std::abs(dot(cross(x, y), z) - 1.f) < .005f, "Collapsed or scaled skin matrix");
      }
    }
  };
  HumanInput in;
  exercise(in);
  require(h.anim.wIdle == 1.f, "Expected idle");
  auto standing = palette;
  in.moveForward = 1.f;
  in.walkToggle = true;
  exercise(in);
  require(h.anim.wWalk > .95f, "Expected walk");
  in.walkToggle = false;
  in.sprint = true;
  exercise(in);
  require(h.anim.wSprint > .9f, "Expected sprint");
  in.sprint = false;
  in.crouch = true;
  exercise(in);
  require(h.anim.wCrouchWalk > .95f, "Expected crouch");
  exercise(in, [](float, float) {
    TerrainSample t;
    t.waterDepth = 2;
    return t;
  });
  require(h.anim.wSwimForward > .95f, "Expected swim");
  h.enterMountedBike({0, 1, 0}, 0);
  exercise({});
  require(h.anim.wBikeRide == 1.f, "Expected seated pose");
  const int shin = pkg.findBone("shin_l");
  require(std::abs(palette[shin].e[6] - standing[shin].e[6]) > .1f, "Seated leg did not animate");
  std::vector<Matrix> rest, unused;
  pbr_asset::evaluateSkinMatrices(pkg, pkg.bindPose(), unused, rest);
  for (auto [name, target] : {std::pair{"hand_l", contacts.leftWrist}, {"hand_r", contacts.rightWrist}}) {
    const int joint = pkg.findBone(name);
    Matrix posed = palette[joint] * rest[joint];
    require(detail::length(V3{posed.e[12], posed.e[13], posed.e[14]} - target) < .005f,
            "Lost handlebar contact");
  }
  for (auto [name, target] : {std::pair{"foot_l", contacts.leftSole}, {"foot_r", contacts.rightSole}}) {
    const int j = pkg.findBone(name);
    Matrix foot = palette[j] * rest[j];
    require(detail::length(V3{foot.e[12], foot.e[13] - rest[j].e[13], foot.e[14]} - target) < .005f,
            "Lost footpeg contact");
  }
  std::cout << "22-bone mannequin: gait, crouch, swim, ride, head mask passed\n";
}
