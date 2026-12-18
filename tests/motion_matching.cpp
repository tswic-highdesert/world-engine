#include "human_rig.hpp"
#include <iostream>
#include <set>

using namespace motion_matching;

static void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}
static void validate(const Pose &pose) {
  for (auto &b : pose) {
    require(std::isfinite(dot(b.pos, b.pos)) && std::isfinite(dot(b.scale, b.scale)), "Nonfinite pose");
    float n = 0;
    for (float v : b.rot)
      n += v * v;
    require(std::abs(n - 1) < .0001f, "Nonunit joint quaternion");
  }
}
static void checkRig(const Database &db, const char *packagePath) {
  // The package cooker can adjust joint axes during import. Compare both
  // transforms and package indices rather than merely checking bone names.
  if (std::filesystem::exists(packagePath)) {
    const auto pkg = pbr_asset::Package::load(packagePath);
    require(pkg.bones.size() == BoneCount, "Package joint count");
    for (int i = 0; i < BoneCount; ++i) {
      auto &b = pkg.bones[i];
      auto &bind = db.bind[i];
      require(b.name == db.names[i] && b.parentIndex == db.parents[i], "Package hierarchy mismatch");
      require(magnitude(b.bindPos - bind.pos) < 1e-4f &&
                  magnitude(logRotation(product(b.bindRot, inverse(bind.rot)))) < .001f &&
                  magnitude(b.bindScale - bind.scale) < 1e-4f,
              "Package bind mismatch: " + b.name);
    }
    for (size_t f = 0; f < db.frames.size(); f += 211) {
      auto &pose = db.frames[f].pose;
      std::vector<BonePose> localPose(pose.begin(), pose.end());
      std::vector<Matrix> skin, model;
      pbr_asset::evaluateSkinMatrices(pkg, localPose, skin, model);
      auto expected = modelPose(db, pose);
      for (int i = 0; i < BoneCount; ++i) {
        V3 origin{model[i].e[12], model[i].e[13], model[i].e[14]};
        require(magnitude(origin - expected.position[i]) < .0001f, "Skinning FK mismatch");
        for (float v : skin[i].e)
          require(std::isfinite(v), "Nonfinite skin palette");
      }
    }
  }
  require(db.hasTag("walk-pivot") && !db.hasTag("crouch-walk"), "Unexpected gait tags");
  float worstKnee = 1, worstElbow = 1, maxAbduction = 0;
  for (size_t r = 0; r < db.ranges.size(); r += 2) {
    auto clip = db.ranges[r];
    const auto &mirror = db.ranges.at(r + 1);
    require(mirror.name == clip.name + "/mirror" && mirror.end - mirror.begin == clip.end - clip.begin,
            "Mirrored range mismatch");
    for (uint32_t f = clip.begin; f < clip.end; ++f) {
      const auto &left = db.frames[f];
      const auto &right = db.frames[mirror.begin + f - clip.begin];
      auto original = modelPose(db, left.pose), reflected = modelPose(db, right.pose);
      for (int i = 0; i < BoneCount; ++i) {
        std::string name = db.names[i];
        if (name.size() > 2 && name[name.size() - 2] == '_')
          name.back() = name.back() == 'l' ? 'r' : 'l';
        V3 target = original.position[i];
        target.x = -target.x;
        require(magnitude(reflected.position[db.joint(name)] - target) < .0002f, "Mirrored joint mismatch");
      }
      require(std::abs(left.delta.x + right.delta.x) + std::abs(left.delta.z - right.delta.z) +
                      std::abs(left.deltaYaw + right.deltaYaw) <
                  1e-4f,
              "Mirrored root mismatch");
      require(left.contacts == ((right.contacts & 1) * 2 + ((right.contacts >> 1) & 1)),
              "Mirrored contact mismatch");
    }
  }
  auto rest = modelPose(db, db.bind);
  float maximumClavicle = 0;
  int head = db.joint("head");
  for (const auto &range : db.ranges) {
    std::vector<float> gaze;
    for (uint32_t i = range.begin; i < range.end; ++i) {
      auto m = modelPose(db, db.frames[i].pose);
      auto forward = rotate(product(m.rotation[head], inverse(rest.rotation[head])), {0, 0, 1});
      gaze.push_back(std::asin(std::clamp(forward.y, -1.f, 1.f)));
      for (int shoulder : {db.joint("shoulder_l"), db.joint("shoulder_r")}) {
        auto offset = product(db.frames[i].pose[shoulder].rot, inverse(db.bind[shoulder].rot));
        maximumClavicle = std::max(maximumClavicle, magnitude(logRotation(offset)));
      }
    }
    std::sort(gaze.begin(), gaze.end());
    const float median = .5f * (gaze[gaze.size() / 2] + gaze[(gaze.size() - 1) / 2]);
    if (range.name.rfind("idle/", 0) == 0)
      require(std::abs(median) < .001f, "Idle gaze is not level");
    else
      require(median >= -8.f * Pi / 180 - .0001f && median <= 3.f * Pi / 180 + .0001f,
              "Sustained moving gaze outside -8 to +3 degrees");
  }
  require(maximumClavicle < 10.01f * Pi / 180, "Clavicle exceeded relaxed range");
  for (auto &f : db.frames) {
    validate(f.pose);
    auto m = modelPose(db, f.pose);
    V3 lateral = m.position[db.joint("thigh_l")] - m.position[db.joint("thigh_r")];
    lateral.y = 0;
    lateral = unit(lateral);
    for (std::string suffix : {"_l", "_r"}) {
      auto at = [&](const char *name) { return m.position[db.joint(name + suffix)]; };
      float knee = dot(cross(unit(at("shin") - at("thigh")), unit(at("foot") - at("shin"))), lateral);
      worstKnee = std::min(worstKnee, knee);
      float elbow = -dot(cross(unit(at("forearm") - at("upper_arm")), unit(at("hand") - at("forearm"))),
                         unit(m.position[db.joint("thigh_l")] - m.position[db.joint("thigh_r")]));
      worstElbow = std::min(worstElbow, elbow);
      maxAbduction = std::max(maxAbduction, std::abs(unit(at("forearm") - at("upper_arm")).x));
    }
  }
  std::cout << "Minimum signed knee sine " << worstKnee << ", max arm abduction "
            << std::asin(maxAbduction) * 180 / Pi << " deg\n";
  require(worstElbow >= 0, "Reversed elbow in database");
  require(worstKnee >= 0.f, "Inverted knee in database");
  require(maxAbduction < std::sin(48 * Pi / 180), "Abducted T-pose arms");
  const auto &idle = db.ranges.front();
  float shift = 0;
  for (uint32_t i = idle.begin; i < idle.end; ++i) {
    shift = std::max(shift, magnitude(logRotation(product(db.frames[i].pose[0].rot,
                                                          inverse(db.frames[idle.begin].pose[0].rot)))));
  }
  require(shift > .005f, "Frozen idle");
}

static void trajectoryFeatures(const Database &db) {
  for (auto &clip : db.ranges) {
    for (uint32_t start = clip.begin; start + 36 < clip.end; start += 7) {
      auto raw = [&](int j) { return db.features[start][j] * db.deviation[j] + db.mean[j]; };
      V3 position{};
      float yaw = 0;
      for (int f = 0; f < 36; ++f) {
        auto &sample = db.frames[start + f];
        position = position + turn(sample.delta, yaw);
        yaw += sample.deltaYaw;
        if ((f + 1) % 12 == 0) {
          int k = f / 12 * 2;
          require(std::hypot(position.x - raw(15 + k), position.z - raw(16 + k)) < .0001f,
                  "Feature trajectory disagrees with root motion");
          require(std::hypot(std::sin(yaw) - raw(21 + k), std::cos(yaw) - raw(22 + k)) < .0001f,
                  "Facing feature disagrees with root rotation");
        }
      }
    }
  }
}

static void continuity() {
  // A large, noncommuting rotation with three independent angular velocity
  // components exposes the error of treating angle-axis rates as angular rates.
  Pose a{}, b{};
  Velocity va{}, vb{};
  a[0].pos = {1, 2, 3};
  a[0].rot = expRotation({.8f, -1.1f, .5f});
  va[0] = {{.3f, -.6f, .8f}, {1.5f, -.8f, .4f}};
  b[0].pos = {.5f, 3, 2};
  b[0].rot = expRotation({-.2f, .6f, 1.1f});
  vb[0] = {{-.6f, .2f, .3f}, {-.9f, .2f, 1.f}};
  Inertializer in;
  in.transition(a, va, b, vb);
  Pose zero = b;
  Velocity vz = vb;
  in.update(0, zero, vz);
  require(magnitude(zero[0].pos - a[0].pos) < 1e-6f &&
              magnitude(logRotation(product(zero[0].rot, inverse(a[0].rot)))) < 1e-6f,
          "Pose discontinuity");
  require(magnitude(vz[0].angular - va[0].angular) < 1e-5f && magnitude(vz[0].linear - va[0].linear) < 1e-6f,
          "Velocity discontinuity");
  constexpr float h = .0001f;
  b[0].pos = b[0].pos + vb[0].linear * h;
  b[0].rot = product(expRotation(vb[0].angular * h), b[0].rot);
  in.update(h, b, vb);
  require(magnitude((b[0].pos - a[0].pos) * (1 / h) - va[0].linear) < .02f &&
              magnitude(logRotation(product(b[0].rot, inverse(a[0].rot))) * (1 / h) - va[0].angular) < .025f,
          "C1 finite-difference derivative");
}

static Pose local(const MotionMatcher &player) {
  Pose out;
  std::copy(player.pose.begin(), player.pose.end(), out.begin());
  return out;
}

static void playback(const Database &db) {
  MotionMatcher player(db);
  std::array<V3, 2> anchors{};
  uint8_t lastContacts = 0;
  float maxDrift = 0, maxLocalCut = 0, maxModelCut = 0, peak = 0, finalSpeed = 0;
  unsigned longestStance = 0, stance[2]{}, contactFrames = 0, maxCuts = 0;
  std::array<unsigned, 60> cutsHistory{};
  std::set<std::string> ranges;
  auto previous = local(player);
  auto previousModel = modelPose(db, previous);
  auto olderModel = previousModel;
  float maxResidual = 0, worstKnee = 1, maxAddedTravel = 0;
  int continuationCount = 0, boundaryCount = 0;
  float boundaryResidual = 0;
  V3 priorDesired{};
  float priorHeading = 0;
  std::array<float, 4> phaseSpeed{};
  std::array<unsigned, 4> phaseSamples{};
  float turn90 = 0, turn180 = 0;
  bool brakingRange = false, turnRange = false;
  for (int tick = 0; tick < 1080; ++tick) {
    float t = tick / 60.f;
    float heading = t < 3 ? 0.f : t < 5 ? Pi / 2 : -Pi / 2;
    float speed = t < 1 ? 0 : t < 7 ? 1.45f : t < 10 ? 3.4f : t < 12 ? 6.2f : 0;
    auto cuts = player.transitions;
    MotionMatcher continuation = player;
    player.update(1 / Hz, turn({0, 0, speed}, heading), heading);
    auto p = local(player);
    validate(p);
    require(std::isfinite(dot(player.position, player.position)) && std::isfinite(player.yaw),
            "Nonfinite root");
    auto m = modelPose(db, p);
    if (cuts != player.transitions) {
      continuation.searchInterval = std::numeric_limits<float>::infinity();
      continuation.update(1 / Hz, priorDesired, priorHeading);
      auto uninterrupted = modelPose(db, local(continuation));
      bool recordedContinuation = continuation.transitions == cuts;
      if (recordedContinuation)
        ++continuationCount;
      else
        ++boundaryCount;
      for (int j = 0; j < BoneCount; ++j) {
        maxLocalCut = std::max(maxLocalCut, magnitude(p[j].pos - previous[j].pos));
        if (recordedContinuation)
          maxAddedTravel = std::max(maxAddedTravel, magnitude(m.position[j] - uninterrupted.position[j]));
        V3 expected = previousModel.position[j] * 2 - olderModel.position[j];
        if (!recordedContinuation)
          boundaryResidual = std::max(boundaryResidual, magnitude(m.position[j] - expected));
        maxResidual = std::max(maxResidual, magnitude(m.position[j] - expected));
        maxModelCut = std::max(maxModelCut, magnitude(m.position[j] - previousModel.position[j]));
      }
    }
    maxCuts = std::max(maxCuts, player.transitions - cutsHistory[tick % 60]);
    cutsHistory[tick % 60] = player.transitions;
    if (tick % 60 == 59) {
      std::cout << "  " << t << "s " << player.range().name << " yaw " << player.yaw * 180 / Pi << " speed "
                << magnitude(player.velocity) << "\n";
    }
    V3 lateral = m.position[db.joint("thigh_l")] - m.position[db.joint("thigh_r")];
    lateral.y = 0;
    lateral = unit(lateral);
    for (std::string side : {"_l", "_r"}) {
      auto at = [&](const char *name) { return m.position[db.joint(name + side)]; };
      worstKnee = std::min(
          worstKnee, dot(cross(unit(at("shin") - at("thigh")), unit(at("foot") - at("shin"))), lateral));
    }
    const auto &tag = player.range().name;
    if (t >= 3 && t < 7 &&
        (tag.find("turn") != std::string::npos || tag.find("pivot") != std::string::npos ||
         tag.find("cut") != std::string::npos))
      turnRange = true;
    if (t >= 12 && tag.find("stop") != std::string::npos)
      brakingRange = true;
    if (tick == 299)
      turn90 = std::abs(std::remainder(player.yaw - Pi / 2, 2 * Pi));
    if (tick == 419)
      turn180 = std::abs(std::remainder(player.yaw + Pi / 2, 2 * Pi));
    int phase = t < 1 ? 0 : t >= 2 && t < 3 ? 1 : t >= 8 && t < 10 ? 2 : t >= 11 && t < 12 ? 3 : -1;
    if (phase >= 0) {
      phaseSpeed[phase] += magnitude(player.velocity);
      ++phaseSamples[phase];
    }
    ranges.insert(player.range().name.substr(0, player.range().name.find('/')));
    peak = std::max(peak, magnitude(player.velocity));
    if (tick > 1020)
      finalSpeed = std::max(finalSpeed, magnitude(player.velocity));
    for (int i = 0; i < 2; ++i) {
      V3 at = player.position + turn(m.position[db.joint(i == 0 ? "foot_l" : "foot_r")], player.yaw);
      if (player.contacts & (1 << i)) {
        if (player.strikes[i] || !(lastContacts & (1 << i)))
          anchors[i] = at;
        maxDrift = std::max(maxDrift, std::hypot(at.x - anchors[i].x, at.z - anchors[i].z));
        longestStance = std::max(longestStance, ++stance[i]);
        ++contactFrames;
      } else
        stance[i] = 0;
    }
    priorDesired = turn({0, 0, speed}, heading);
    priorHeading = heading;
    lastContacts = player.contacts;
    previous = p;
    olderModel = previousModel;
    previousModel = m;
  }
  std::cout << "1080 ticks, " << player.transitions << " cuts, max " << maxCuts << "/s, " << ranges.size()
            << " range types, peak " << peak << " m/s, final " << finalSpeed << " m/s\n"
            << "Max local joint translation on cut tick " << maxLocalCut * 100 << " cm, "
            << "model-space travel including recorded limb swing " << maxModelCut * 100 << " cm\n"
            << "Max planted ankle XZ drift " << maxDrift * 1000 << " mm across " << contactFrames
            << " foot samples, longest stance " << longestStance << " ticks\n";
  std::cout << "Cut tick deviation from prior model-space velocity " << maxResidual * 100
            << " cm, runtime knee minimum " << worstKnee << "\n";
  for (int i = 0; i < 4; ++i)
    phaseSpeed[i] /= phaseSamples[i];
  std::cout << "Mean idle/walk/jog/sprint speeds";
  for (auto value : phaseSpeed)
    std::cout << " " << value;
  std::cout << "\n";
  std::cout << "Maximum cut-induced displacement relative to uninterrupted playback " << maxAddedTravel * 100
            << " cm on " << continuationCount << " cuts; " << boundaryCount
            << " cuts at end of recording, boundary extrapolation error " << boundaryResidual * 100
            << " cm\n";
  require(worstKnee > -.0005f, "Inverted knee in playback");
  require(boundaryResidual < .045f, "Joint pop at recording boundary");
  require(maxAddedTravel < .045f && continuationCount > 10, "Joint pop against recorded continuation");
  require(turn90 < .25f && turn180 < .25f && turnRange, "Missing requested turns");
  require(brakingRange && player.range().name.rfind("idle/", 0) == 0, "Missing braking or settled idle");
  require(phaseSpeed[0] < .2f && phaseSpeed[1] > 1.15f && phaseSpeed[1] < 1.65f && phaseSpeed[2] > 2.8f &&
              phaseSpeed[2] < 4.f && phaseSpeed[3] > 5.2f && phaseSpeed[3] < 6.8f,
          "Requested gait speed");
  require(peak > 5.2f && finalSpeed < .2f && ranges.size() >= 6, "Missing locomotion coverage");
  require(maxCuts < 15 && player.transitions > 5, "Motion search chatter");
  require(maxLocalCut < .045f, "Local joint translation jumped on cut");
  require(contactFrames > 100 && longestStance > 10 && maxDrift < .002f, "Foot lock drift");
}

// Drive the same externally resolved root supplied by HumanRig. Compare the
// captured trajectory with the command in body space, including reversed and
// lateral travel. The physics root itself would agree by construction.
static void directionalPlayback(const Database &db) {
  struct Scenario {
    const char *name;
    V3 velocity;
    float turnRate;
  };
  bool slowedDown = false, spedUp = false;
  for (auto scenario :
       {Scenario{"stroll", {0, 0, .9f}, 0}, Scenario{"walk", {0, 0, 1.35f}, 0},
        Scenario{"curve left", {0, 0, 1.f}, .72f}, Scenario{"curve right", {0, 0, 1.f}, -.72f},
        Scenario{"strafe left", {1.25f, 0, 0}, 0}, Scenario{"strafe right", {-1.25f, 0, 0}, 0},
        Scenario{"backpedal", {0, 0, -1.2f}, 0}, Scenario{"diagonal back left", {.65f, 0, -.65f}, 0},
        Scenario{"diagonal back right", {-.65f, 0, -.65f}, 0},
        Scenario{"diagonal forward left", {.65f, 0, .65f}, 0},
        Scenario{"diagonal forward right", {-.65f, 0, .65f}, 0},
        Scenario{"between gaits", {0, 0, 2.2f}, 0}}) {
    MotionMatcher player(db);
    RootTransform root{{}, 0};
    std::array<unsigned, 60> cuts{};
    unsigned peakCuts = 0, contactSamples = 0;
    std::array<V3, 2> anchors{};
    float maxDrift = 0, alignment = 0, forwardSpeed = 0, headingRate = 0;
    int lastCut = -60, elapsed = 0;
    uint32_t startFrame = player.frame();
    const int samples = 480;
    for (int i = 0; i < samples; ++i) {
      root.yaw += scenario.turnRate / Hz;
      V3 desired = turn(scenario.velocity, root.yaw);
      root.velocity = desired * std::min(1.f, (i + 1) / 24.f);
      root.position = root.position + *root.velocity * (1 / Hz);
      unsigned priorCuts = player.transitions;
      bool atBoundary = player.frame() + 3 >= player.range().end;
      player.update(1 / Hz, desired, root.yaw, &root);
      if (player.transitions != priorCuts) {
        require(atBoundary || i - lastCut >= 7, "Cut inside minimum hold");
        lastCut = i;
        startFrame = player.frame();
        elapsed = 0;
      } else {
        ++elapsed;
        // Integer frame() hides up to one fractional frame at either endpoint.
        float advanced = float(player.frame() - startFrame);
        require(advanced >= elapsed * .85f - 1.f && advanced <= elapsed * 1.18f + 1.f,
                "Playback cadence outside warp limits");
        slowedDown |= advanced < elapsed - 1.f;
        spedUp |= advanced > elapsed + 1.f;
      }
      auto pose = local(player);
      validate(pose);
      auto m = modelPose(db, pose);
      for (int side = 0; side < 2; ++side) {
        if (!(player.contacts & (1 << side)))
          continue;
        V3 p = root.position + turn(m.position[db.joint(side ? "foot_r" : "foot_l")], root.yaw);
        if (i == 0 || player.strikes[side])
          anchors[side] = p;
        maxDrift = std::max(maxDrift, std::hypot(p.x - anchors[side].x, p.z - anchors[side].z));
        ++contactSamples;
      }
      if (i >= 120) {
        peakCuts = std::max(peakCuts, player.transitions - cuts[i % 60]);
        V3 recorded = db.frames[player.frame()].delta * Hz;
        alignment += dot(unit(recorded), unit(scenario.velocity));
        forwardSpeed += dot(turn(player.rootDelta * Hz, -root.yaw), unit(scenario.velocity));
        headingRate += db.frames[player.frame()].deltaYaw * Hz;
      }
      cuts[i % 60] = player.transitions;
    }
    alignment /= samples - 120;
    forwardSpeed /= samples - 120;
    headingRate /= samples - 120;
    std::cout << scenario.name << " peak cuts/s " << peakCuts << ", travel alignment " << alignment
              << ", speed " << forwardSpeed << " m/s, recorded yaw rate " << headingRate
              << " rad/s, stance drift " << maxDrift * 1000 << " mm\n";
    require(peakCuts <= 4, std::string("Chatter during ") + scenario.name);
    require(contactSamples > 100 && maxDrift < .002f, std::string("Foot drift during ") + scenario.name);
    require(alignment > .80f && std::abs(forwardSpeed - magnitude(scenario.velocity)) < .36f,
            std::string("Wrong travel during ") + scenario.name);
    if (scenario.turnRate != 0)
      require(headingRate / scenario.turnRate > .50f, "Curve played as straight walk");
  }
  require(slowedDown && spedUp, "Missing slower or faster captured playback");
}

static void stationaryTurns(const Database &db) {
  for (float sign : {-1.f, 1.f}) {
    MotionMatcher player(db);
    float target = sign * Pi / 2;
    int steppedFrames = 0, strikes = 0;
    for (int i = 0; i < 180; ++i) {
      player.update(1 / Hz, {}, target);
      validate(local(player));
      if (player.range().name.rfind("stand-turn/", 0) == 0) {
        steppedFrames += player.contacts == 1 || player.contacts == 2;
        strikes += player.strikes[0] + player.strikes[1];
      }
    }
    require(steppedFrames > 10 && strikes > 0, "Standing turn did not step");
    require(std::abs(player.yaw - target) < .20f && magnitude(player.position) < .25f,
            "Standing turn missed heading or travelled");
    require(player.range().name.rfind("idle/", 0) == 0, "Standing turn did not settle");

    // In first person the body can already be aligned at each physics tick.
    // Sustained camera rotation still needs captured steps.
    for (float cameraRate : {.25f, 1.f}) {
      player.reset({}, 0);
      RootTransform root{{}, 0, V3{}};
      int steps = 0;
      for (int i = 0; i < int(2.5f * Hz / cameraRate); ++i) {
        root.yaw += sign * cameraRate / Hz;
        player.update(1 / Hz, {}, root.yaw, &root);
        if (player.range().name.rfind("stand-turn/", 0) == 0)
          steps += player.strikes[0] + player.strikes[1];
      }
      require(steps > 0, "Slow camera turn did not step");
    }
  }
}

static void capturedContinuity(const Database &db) {
  float maxPosition = 0, maxRotation = 0, maxLinear = 0, maxAngular = 0;
  auto velocity = [&](uint32_t index, float rate) {
    Velocity out;
    for (int j = 0; j < BoneCount; ++j) {
      auto &a = db.frames[index].pose[j], &b = db.frames[index + 1].pose[j];
      out[j] = {(b.pos - a.pos) * (Hz * rate), logRotation(product(b.rot, inverse(a.rot))) * (Hz * rate)};
    }
    return out;
  };
  for (size_t i = 0; i < db.ranges.size(); ++i) {
    const auto &from = db.ranges[i], &to = db.ranges[(i + 17) % db.ranges.size()];
    auto a = (from.begin + from.end) / 2, b = (to.begin + to.end) / 2;
    Velocity outgoing = velocity(a, .85f), incoming = velocity(b, 1.18f);
    Pose pose = db.frames[b].pose;
    Inertializer spring;
    spring.halfLife = i % 2 ? .09f : .16f;
    spring.transition(db.frames[a].pose, outgoing, pose, incoming);
    spring.update(0, pose, incoming);
    for (int j = 0; j < BoneCount; ++j) {
      auto &before = db.frames[a].pose[j];
      maxPosition = std::max(maxPosition, magnitude(pose[j].pos - before.pos));
      maxRotation = std::max(maxRotation, magnitude(logRotation(product(pose[j].rot, inverse(before.rot)))));
      maxLinear = std::max(maxLinear, magnitude(incoming[j].linear - outgoing[j].linear));
      maxAngular = std::max(maxAngular, magnitude(incoming[j].angular - outgoing[j].angular));
    }
  }
  std::cout << "C1 cut residuals across " << db.ranges.size() << " ranges: " << maxPosition << " m, "
            << maxRotation << " rad, " << maxLinear << " m/s, " << maxAngular << " rad/s\n";
  require(maxPosition < 1e-5f && maxRotation < 1e-5f && maxLinear < 1e-5f && maxAngular < 1e-4f,
          "Captured cut lost pose or first derivative");
}

static void subframePlayback(const Database &db) {
  MotionMatcher a(db), b(db);
  a.reset({5, 1, -3}, .8f);
  b.reset({5, 1, -3}, .8f);
  a.update(.002f, {}, .8f);
  auto first = a.pose;
  a.update(.002f, {}, .8f);
  b.update(.004f, {}, .8f);
  require(magnitude(logRotation(product(first[0].rot, inverse(a.pose[0].rot)))) > 1e-8f,
          "Subframe sampling frozen");
  require(magnitude(a.position - b.position) < 2e-6f && std::abs(a.yaw - b.yaw) < 1e-6f,
          "Subframe root integration depends on partition");
  for (int j = 0; j < BoneCount; ++j)
    require(magnitude(logRotation(product(a.pose[j].rot, inverse(b.pose[j].rot)))) < .001f,
            "Subframe pose depends on partition");
  MotionMatcher physical(db);
  RootTransform root{{2, .3f, -1}, .2f};
  physical.reset(root.position, root.yaw);
  V3 anchor[2]{};
  uint8_t contacts = 0;
  unsigned stanceSamples = 0;
  for (int i = 0; i < 420; ++i) {
    float dt = 1.f / 120;
    V3 desired = i < 60 ? V3{} : turn({0, 0, 1.35f}, root.yaw);
    root.position = root.position + desired * dt;
    if (i == 150) {
      const V3 offset{2000, 0, -750};
      physical.shift(offset.x, offset.z);
      root.position = root.position - offset;
      for (auto &p : anchor)
        p = p - offset;
    }
    physical.update(dt, desired, root.yaw, &root);
    require(magnitude(physical.position - root.position) < 1e-6f, "Physics root mismatch");
    auto model = modelPose(db, local(physical));
    for (int foot = 0; foot < 2; ++foot) {
      V3 p = root.position + turn(model.position[db.joint(foot ? "foot_r" : "foot_l")], root.yaw);
      if (physical.contacts & (1 << foot)) {
        if (physical.strikes[foot] || !(contacts & (1 << foot)))
          anchor[foot] = p;
        require(std::hypot(anchor[foot].x - p.x, anchor[foot].z - p.z) < .002f, "Physics-space foot lock");
        ++stanceSamples;
      }
    }
    contacts = physical.contacts;
  }
  require(stanceSamples > 100, "Missing physics-space contacts");
  auto trajectory = predictTrajectory({3, 0, 0}, Pi / 2, 0, {3, 0, 0}, Pi / 2);
  for (int i = 0; i < 3; ++i) {
    require(magnitude(trajectory.position[i] - V3{0, 0, .6f * (i + 1)}) < 1e-5f,
            "Steady trajectory integration");
    require(magnitude(trajectory.facing[i] - V3{0, 0, 1}) < 1e-5f, "Facing space");
  }
}

// Source switches must preserve the previous final palette, including rider
// contacts and slope IK. Flat-ground matcher tests cannot catch these pops.
static void sourceSwitches(const Database &db, const char *packagePath) {
  using namespace human_char;
  if (!std::filesystem::exists(packagePath))
    return;
  const auto pkg = pbr_asset::Package::load(packagePath);
  HumanRig rig(pkg, &db);
  HumanState state;
  state.reset({}, .3f);
  TerrainQueryFn slope = [](float x, float) { return TerrainSample{.1f * x, unit({-.1f, 1, 0})}; };
  RiderContacts grips{{.3f, .9f, .35f}, {-.3f, .9f, .35f}, {.2f, .2f, -.2f}, {-.2f, .2f, -.2f}};
  std::vector<Matrix> palette;
  double clock = 0.;
  auto render = [&] {
    clock += 1. / 144.;
    rig.evaluate(state, clock, palette, state.mode == LocomotionMode::MountedBike ? &grips : nullptr, slope);
  };
  render();
  for (auto mode : {LocomotionMode::Airborne, LocomotionMode::Grounded, LocomotionMode::Crouching,
                    LocomotionMode::Wading, LocomotionMode::Swimming, LocomotionMode::Grounded,
                    LocomotionMode::MountedBike, LocomotionMode::Grounded, LocomotionMode::Vaulting}) {
    const auto before = palette;
    const bool mounted = mode == LocomotionMode::MountedBike;
    if (mounted || state.mode == LocomotionMode::MountedBike)
      rig.reset(true);
    state.mode = mode;
    state.anim = {};
    state.anim.wIdle = 0;
    state.anim.wAir = mode == LocomotionMode::Airborne || mode == LocomotionMode::Vaulting;
    state.anim.wCrouchIdle = mode == LocomotionMode::Crouching;
    state.anim.wSwimForward = mode == LocomotionMode::Swimming;
    state.anim.wBikeRide = mounted;
    render();
    require(bool(rig.motion()) == (mode == LocomotionMode::Wading || mode == LocomotionMode::Grounded),
            "Wrong locomotion source");
    for (size_t j = 0; j < palette.size(); ++j)
      for (int k = 0; k < 16; ++k)
        require(std::abs(palette[j].e[k] - before[j].e[k]) < .001f, "Pop switching corrected poses");
    for (int i = 0; i < 144; ++i)
      render();
  }
  state.reset({1000, 0, -500}, .9f);
  rig.reset();
  render();
  require(rig.motion() && magnitude(state.position - rig.motion()->position) < 1e-5f &&
              rig.motion()->strikes == std::array<unsigned, 2>{},
          "Teleport retained old contacts");
}

int main(int argc, char **argv) {
  if (argc != 3)
    return 1;
  if (!std::filesystem::exists(argv[1]))
    return 77;
  try {
    Database db = Database::load(argv[1]);
    checkRig(db, argv[2]);
    sourceSwitches(db, argv[2]);
    trajectoryFeatures(db);
    continuity();
    playback(db);
    capturedContinuity(db);
    stationaryTurns(db);
    directionalPlayback(db);
    subframePlayback(db);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
