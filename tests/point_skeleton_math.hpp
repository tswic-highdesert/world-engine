#pragma once
#include "flight_locomotion.hpp"
#include "point_skeleton.hpp"
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace skeleton_math_test {
using namespace creature;
inline void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(std::string("skeleton math: ") + message);
}
inline void close(V3 a, V3 b, float tolerance, const char *message) {
  require(length(a - b) <= tolerance, message);
}

inline void abi() {
  auto spider = spiderDef(), runner = runnerDef();
  require(runner.hash() == 0x6d21b5661ca66fb5ull, "Runner bind ABI changed");
  require(spider.hash() == 0x237e0da5e7225519ull, "spider bind ABI changed");
  require(runner.joints.size() == 19 && runner.limbs.size() == 4,
          "Runner landmarks missing");
  for (const auto *def : {&spider, &runner}) {
    require(def->joints.size() <= maxJoints && def->limbs.size() <= maxLimbs,
            "definition exceeds ABI");
    for (int i = 0; i < int(def->joints.size()); ++i) {
      const auto &joint = def->joints[i];
      require((i == 0 && joint.parent == -1) ||
                  (joint.parent >= 0 && joint.parent < i),
              "joint order");
      require(joint.name[0] && std::memchr(joint.name, 0, sizeof joint.name),
              "invalid joint name");
      for (int j = 0; j < i; ++j)
        require(std::strcmp(joint.name, def->joints[j].name),
                "duplicate joint identity");
    }
    for (int i = 0; i < int(def->limbs.size()); ++i) {
      const auto &l = def->limbs[i];
      require(l.count >= 3 && l.count <= maxChain &&
                  def->limbs[l.mirror].mirror == i,
              "limb topology");
      float reach = 0;
      for (int k = 0; k < l.count; ++k) {
        const auto &joint = def->joints.at(l.joints[k]);
        require(joint.limb == i, "limb membership");
        if (k) {
          require(joint.parent == l.joints[k - 1], "disconnected limb chain");
          reach += length(joint.rest);
        }
      }
      require(std::abs(reach - l.reach) < 1e-5f, "incorrect limb reach");
    }
  }
  runner.joints.front().rest.x += .000001f;
  require(runner.hash() == runnerDef().hash(),
          "subquantum rest jitter changed hash");
  runner.joints.front().rest.x += .00001f;
  require(runner.hash() != runnerDef().hash(), "rest edit missing from hash");

  static_assert(std::is_trivially_copyable_v<CreatureFrame>);
  static_assert(offsetof(CreatureFrame, jointCount) == 120 &&
                offsetof(CreatureFrame, footCount) == 121);
  static_assert(offsetof(CreatureFrame, behaviour) == 2044 &&
                offsetof(CreatureFrame, behaviourClock) == 2048);
  static_assert(offsetof(FootState, contactSeq) == 64 &&
                offsetof(FootState, state) == 68);
  CreatureFrame f;
  forwardKinematics(spider, f);
  auto baseline = frameHash(f);
  f.feet[0].target.y += .000001f;
  require(frameHash(f) == baseline, "subquantum frame jitter changed hash");
  ++f.feet[0].contactSeq;
  require(frameHash(f) != baseline, "contact event missing from hash");
  Rng rng{17, 8, 121};
  float a = rng.uniform(0), b = rng.uniform(12);
  require(a >= 0 && a < 1 && b != a && rng.uniform(0) == a,
          "counter RNG stream ordering");
  ++rng.tick;
  require(rng.uniform(0) != a, "RNG tick ignored");
}

inline void transforms() {
  for (float yaw : {0.f, 1.3f, cliff_flight::pi})
    for (float pitch : {0.f, -.7f, cliff_flight::pi})
      for (float roll : {0.f, .84f, cliff_flight::pi}) {
        auto f = BodyFrame::fromYawPitchBank(yaw, pitch, roll);
        auto g = Quat::fromFrame(f).toFrame();
        close(f.right, g.right, 1e-6f, "quaternion right axis");
        close(f.up, g.up, 1e-6f, "quaternion up axis");
        close(f.forward, g.forward, 1e-6f, "quaternion forward axis");
      }

  auto d = runnerDef();
  CreatureFrame f;
  f.body.position = {32, .25f, -48};
  f.body.frame = BodyFrame::fromYawPitchBank(.35f, -.2f, .78f);
  Rotations local{};
  int shoulder = d.limbs[0].joints[0], foot = d.limbs[0].joints[2];
  local[shoulder] = Quat::fromFrame(BodyFrame::fromYawPitchBank(1.2f, .1f, 0));
  forwardKinematics(d, f, local);
  auto &rig = cliff_flight::RestRig::root;
  V3 expected = rig[0] + local[shoulder].toFrame().toWorldDir(
                             d.limbs[0].restFoot - rig[0]);
  close(f.joint[foot], f.body.frame.toWorldPoint(f.body.position, expected),
        1e-5f, "FK did not carry child through shoulder");
  ChartKey chart = planet::RunnerAnchor::at({.3, .5, -.8}, {1, 0, 0}, 1800);
  Axis east, up, north;
  chart.frame(f.body.position.x, f.body.position.z, east, up, north);
  Axis eye = chart.point(f.body.position) + Axis{.0003, -.0002, .0001};
  std::array<Mat34, maxJoints> paletteOut{};
  palette(d, f, chart, eye, paletteOut);
  auto rotate = [&](V3 v) { return east * v.x + up * v.y - north * v.z; };
  V3 chartJoint = f.joint[foot] - f.body.position;
  V3 want = (chart.point(f.body.position) - eye + rotate(chartJoint)).render();
  close(paletteOut[foot].point(d.limbs[0].restFoot), want, 1e-6f,
        "palette bind point or eye subtraction");
  V3 offset{.01f, .02f, -.03f};
  want = want + rotate(f.rotation[foot].toFrame().toWorldDir(offset)).render();
  close(paletteOut[foot].point(d.limbs[0].restFoot + offset), want, 1e-6f,
        "palette skinned vertex rotation");
}

inline void fabrik() {
  const std::array<float, maxChain - 1> bones{.071f, .145f, .137f, .064f};
  Rng r{11, 42, 0};
  for (int count = 3; count <= 5; ++count) {
    float reach = 0, longest = 0;
    for (int i = 0; i < count - 1; ++i) {
      reach += bones[i];
      longest = std::max(longest, bones[i]);
    }
    float minimum = std::max(0.f, 2.f * longest - reach);
    std::array<V3, maxChain> p{};
    const V3 root{.24f, -.32f, .66f}, up = safeUnit({-.3f, 1, .4f});
    p[0] = root;
    for (int i = 1; i < count; ++i)
      p[i] = p[i - 1] + V3{bones[i - 1], 0, 0};
    for (r.tick = 0; r.tick < 512; ++r.tick) {
      V3 dir = safeUnit(
          {r.uniform(1) - .5f, r.uniform(2) - .5f, r.uniform(3) - .5f});
      float fraction = r.tick == 0 ? .99999f : r.uniform(4);
      V3 target = root + dir * (minimum + (reach - minimum) * fraction);
      auto result = solveFabrik(p, bones, count, target, up);
      require(result.iterations <= 10 && result.error < .001f,
              "reachable FABRIK target");
      close(root, p[0], 0, "FABRIK root moved");
      close(target, p[count - 1], .001f, "FABRIK foot missed");
      V3 normal = safeUnit(cross(dir, up));
      for (int i = 1; i < count; ++i) {
        V3 bone = p[i] - p[i - 1];
        require(std::abs(length(bone) - bones[i - 1]) < 1e-5f,
                "FABRIK bone length");
        require(std::abs(dot(safeUnit(bone), normal)) < .00872f,
                "FABRIK constraint plane");
      }
    }
    // Construct targets by forward kinematics of legally bent chains. This
    // exercises limits even near extension and after switching elbow branches.
    for (float limit : {.7f, 1.8f, 2.7f}) {
      for (r.tick = 0; r.tick < 256; ++r.tick) {
        float angle = r.uniform(8) * 2.f * cliff_flight::pi;
        V3 target = root;
        for (int i = 0; i < count - 1; ++i) {
          if (i)
            angle += (2 * r.uniform(i) - 1) * limit;
          target = target + V3{std::cos(angle), std::sin(angle), 0} * bones[i];
        }
        solveFabrik(p, bones, count, target, {0, 1, 0}, limit);
        close(p[count - 1], target, .001f, "reachable joint-limited target");
        for (int i = 1; i < count; ++i) {
          V3 d = p[i] - p[i - 1];
          require(std::abs(length(d) - bones[i - 1]) < 1e-5f,
                  "limited bone length");
          if (i > 1)
            require(dot(safeUnit(d), safeUnit(p[i - 1] - p[i - 2])) >=
                        std::cos(limit) - 1e-5f,
                    "limited joint exceeded bend");
        }
      }
    }
    V3 far = root + up * 2;
    auto unreachable = solveFabrik(p, bones, count, far, up);
    require(unreachable.error > 1,
            "unreachable FABRIK target reported success");
    for (int i = 1; i < count; ++i)
      close(p[i] - p[i - 1], up * bones[i - 1], 1e-6f,
            "unreachable chain not straight");
    solveFabrik(p, bones, count, root, up, .65f);
    for (int i = 2; i < count; ++i) {
      float cosine =
          dot(safeUnit(p[i] - p[i - 1]), safeUnit(p[i - 1] - p[i - 2]));
      require(cosine >= std::cos(.65f) - 1e-5f, "FABRIK exceeded joint limit");
    }
  }
}

inline void runner() {
  using Rig = cliff_flight::RestRig;
  cliff_flight::RunnerState state;
  state.pos = {1, 2, 3};
  state.frame = BodyFrame::fromYawPitchBank(.54f, -.12f, .91f);
  for (int i = 0; i < 4; ++i) {
    V3 travel{.011f, -.003f, .002f};
    V3 root = Rig::root[i] + travel, rest = Rig::end[i] - Rig::root[i];
    float upper = length(Rig::mid[i] - Rig::root[i]),
          lower = length(Rig::end[i] - Rig::mid[i]);
    for (V3 target :
         {root, Rig::end[i], root + rest * 3, root + Rig::pole[i] * .05f,
          root + V3{.02f, -.09f, -.03f}}) {
      V3 n{.2f, .8f, -.3f};
      cliff_flight::LimbState original;
      cliff_flight::loco::solveTwoBoneIK(i, target, n, original, travel);
      auto &out = state.limbs[i];
      solveTwoBoneIK(root, rest, Rig::pole[i], upper, lower, target, n, out);
      close(out.localRoot, original.localRoot, 1e-6f, "two-bone socket");
      close(out.localMid, original.localMid, 1e-6f, "two-bone knee");
      close(out.localEnd, original.localEnd, 1e-6f, "two-bone sole");
      close(out.localNormal, original.localNormal, 1e-6f,
            "two-bone sole normal");
    }
    auto &l = state.limbs[i];
    l.worldGrip = state.frame.toWorldPoint(state.pos, l.localEnd);
    l.swingTarget = l.worldGrip + V3{.01f, 0, 0};
    l.planted = (i % 2 == 0);
    l.load = .5f;
    state.emitPawEvent(i, l.worldGrip, l.gripNormal, .3f, SurfaceKind::Rock);
  }
  auto d = runnerDef();
  auto f = fromRunner(state, ChartKey{});
  require(f.eventSeq == 4 && f.footCount == 4 && f.jointCount == 19,
          "Runner adapter counts");
  for (int i = 0; i < 4; ++i) {
    auto &l = state.limbs[i];
    close(f.joint[d.limbs[i].joints[2]], l.worldGrip, 1e-6f,
          "Runner pose mapping");
    close(f.feet[i].contact, l.worldGrip, 0, "Runner pin mapping");
    close(f.feet[i].target, l.swingTarget, 0, "Runner foothold mapping");
    require(f.feet[i].contactSeq == uint32_t(i + 1) &&
                (f.feet[i].state == FootPhase::Planted) == l.planted &&
                f.feet[i].load == (l.planted ? .5f * d.mass * 9.81f : 0),
            "Runner foot telemetry");
  }
  for (int i = 0; i < state.maxEvents; ++i)
    state.emitPawEvent(2, {}, {0, 1, 0}, .4f, SurfaceKind::Rock);
  auto next = fromRunner(state, ChartKey{}, &f);
  require(next.feet[0].contactSeq == f.feet[0].contactSeq &&
              next.feet[2].contactSeq == state.pawEventCount,
          "touchdown event ring wrapped");
}

inline void loads() {
  // Shuffle a rectangle, add an interior point and a duplicate vertex.
  V3 points[] = {{1, 0, 1},  {-1, 0, -1}, {.2f, 0, 0},
                 {1, 0, -1}, {-1, 0, 1},  {1, 0, 1}};
  V3 up{0, 1, 0}, com{.25f, .7f, -.35f};
  auto polygon = supportPolygon(points, 6, com, up, up);
  require(polygon.count == 4 && std::abs(polygon.margin - .65f) < 1e-6f,
          "signed interior margin");
  auto corner = supportPolygon(points, 6, {2, 1, 2}, up, up);
  require(std::abs(corner.margin + std::sqrt(2.f)) < 1e-6f,
          "signed exterior margin");
  auto slope = BodyFrame::fromYawPitchBank(.3f, -.48f, .7f);
  V3 slopePins[6]{};
  for (int i = 0; i < 6; ++i)
    slopePins[i] = slope.toWorldDir(points[i]);
  V3 ground = slope.toWorldDir({com.x, 0, com.z});
  auto tilted = supportPolygon(slopePins, 6, ground + up * 1.7f, slope.up, up);
  close(tilted.projectedCom, ground, 1e-6f, "COM must project along gravity");
  require(std::abs(tilted.margin - .65f) < 1e-6f, "sloped support margin");

  std::array<LoadContact, 4> contact{};
  V3 square[] = {{-1, 0, -1}, {1, 0, -1}, {1, 0, 1}, {-1, 0, 1}};
  for (int i = 0; i < 4; ++i)
    contact[i] = {square[i], up, 0};
  auto solve = [&](V3 centre, V3 force) {
    return solveLoads(contact.data(), 4, centre, force);
  };
  constexpr float weight = 137.34f;
  auto centre = solve({0, .7f, 0}, up * weight);
  for (int i = 0; i < 4; ++i)
    require(std::abs(centre.force[i] - .25f * weight) < 1e-5f,
            "minimum-norm loads at centre");
  // Away from the centre, equilibrium needs an unequal load split. Near
  // the corner the unconstrained optimum would pull on the opposite foot.
  for (V3 p : {com, V3{.83f, .7f, .7f}}) {
    auto out = solve(p, up * weight);
    V3 f{}, moment{};
    for (int i = 0; i < 4; ++i) {
      require(out.force[i] >= 0, "unbonded foot pulling");
      V3 supported = up * out.force[i];
      f = f + supported;
      moment = moment + cross(square[i] - p, supported);
    }
    close(f, up * weight, 1e-4f, "load sum");
    close(moment, {}, 1e-4f, "contact moment");
    close(out.residualForce, {}, 1e-4f, "force residual");
    close(out.residualMoment, {}, 1e-4f, "moment residual");
    if (p.x > .8f)
      require(out.limited[0] && out.force[0] == 0,
              "corner foot failed to unload");
  }

  for (auto &pin : contact)
    pin.adhesionN = 2;
  auto pull = solve({0, -.7f, 0}, up * -6);
  for (int i = 0; i < 4; ++i)
    require(std::abs(pull.force[i] + 1.5f) < 1e-5f, "adhesion pull");
  auto slip = solve({0, -.7f, 0}, up * -10);
  for (int i = 0; i < 4; ++i)
    require(slip.limited[i] && slip.force[i] == -2,
            "pull-off capacity exceeded");
  close(slip.residualForce, up * -2, 1e-6f, "unmet pull hidden");

  // Six independent force/torque directions. Equilibrium combines normals
  // from different faces rather than distributing only a scalar normal load.
  LoadContact spatial[] = {
      {{0, 1, 0}, {1, 0, 0}, 12}, {{0, -1, 0}, {1, 0, 0}, 12},
      {{0, 0, 1}, {0, 1, 0}, 12}, {{0, 0, -1}, {0, 1, 0}, 12},
      {{1, 0, 0}, {0, 0, 1}, 12}, {{-1, 0, 0}, {0, 0, 1}, 12}};
  V3 desired{3, 15, -5};
  auto mixed = solveLoads(spatial, 6, {.2f, .1f, .24f}, desired);
  close(mixed.residualForce, {}, 1e-4f, "mixed normal force");
  close(mixed.residualMoment, {}, 1e-4f, "mixed normal moment");
}

inline void crab() {
  BodyState b;
  b.velocity = b.frame.right;
  require(std::abs(crabAngle(b) - .5f * cliff_flight::pi) < .01746f,
          "strafe angle");
  b.velocity = b.facing * 2;
  require(crabAngle(b) < .03491f, "straight angle");
  b.gravityUp = safeUnit({1, 1, 1});
  b.facing = safeUnit({1, -1, 0});
  b.velocity = b.facing + b.gravityUp * 3;
  require(crabAngle(b) < .03491f, "crab angle used chart Y");
  b.velocity = cross(b.gravityUp, b.facing) - b.gravityUp;
  require(std::abs(crabAngle(b) - .5f * cliff_flight::pi) < .01746f,
          "radial strafe");
  b.velocity = b.gravityUp * 3;
  require(crabAngle(b) == 0, "zero tangent velocity");
  // The overlay sizes its crab arc from this angle. Non-finite input must
  // not reach an integer step count.
  const float nan = std::numeric_limits<float>::quiet_NaN(),
              inf = std::numeric_limits<float>::infinity();
  for (V3 v : {V3{nan, 0, 0}, V3{inf, 0, inf}, V3{0, 0, -inf}}) {
    b.velocity = v;
    require(crabAngle(b) == 0, "non-finite velocity crab angle");
  }
  b.velocity = {1, 0, 0};
  b.facing = {nan, nan, nan};
  require(crabAngle(b) == 0, "non-finite facing crab angle");
}

// Degenerate geometry from a bad hit or a collapsed leg must stay finite.
inline void degenerate() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  auto finite = [](V3 v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
  };
  V3 pins[] = {{-1, 0, -1}, {1, 0, -1}, {1, 0, 1}, {-1, 0, 1}};
  for (V3 n : {V3{}, V3{nan, nan, nan}, V3{0, -1, 0}}) {
    auto p = supportPolygon(pins, 4, {0, .5f, 0}, n, {0, 1, 0});
    require(p.count == 4 && finite(p.projectedCom) && p.margin == 1,
            "degenerate support normal");
  }
  // A vertical wall is parallel to gravity: no static margin, finite COM.
  auto wall = supportPolygon(pins, 4, {0, .5f, 0}, {0, 1, 0}, {1, 0, 0});
  require(finite(wall.projectedCom) && std::isinf(wall.margin) &&
              wall.margin < 0,
          "wall support margin");
  require(supportPolygon(pins, 0, {}, {0, 1, 0}, {0, 1, 0}).count == 0 &&
              supportPolygon(pins, maxLimbs + 1, {}, {0, 1, 0}, {0, 1, 0})
                      .count == 0,
          "support pin count bounds");

  std::array<LoadContact, 4> contact{};
  for (V3 n : {V3{}, V3{nan, 0, 0}}) {
    for (int i = 0; i < 4; ++i)
      contact[i] = {pins[i], n, 6};
    auto l = solveLoads(contact.data(), 4, {0, .5f, 0}, {0, 11.7f, 0});
    for (int i = 0; i < 4; ++i)
      require(std::isfinite(l.force[i]), "degenerate load normal");
    require(finite(l.residualForce) && finite(l.residualMoment),
            "degenerate load residual");
  }

  std::array<V3, maxChain> chain{};
  const std::array<float, maxChain - 1> gaps{0, .1f, 0, .1f}, none{};
  auto bent = solveFabrik(chain, gaps, 5, {.1f, .05f, 0}, {0, 1, 0}, 2.7f);
  require(bent.error < .001f, "zero-length FABRIK segment");
  chain = {};
  auto collapsed = solveFabrik(chain, none, 5, {.1f, 0, 0}, {0, 1, 0});
  require(std::abs(collapsed.error - .1f) < 1e-6f, "zero-length FABRIK chain");
  for (V3 up : {V3{}, V3{nan, 0, 0}}) {
    chain = {};
    solveFabrik(chain, gaps, 5, {.1f, .05f, 0}, up);
    for (V3 p : chain)
      require(finite(p), "degenerate FABRIK pole");
  }
  chain = {};
  solveFabrik(chain, gaps, 5, {nan, 0, 0}, {0, 1, 0});
  for (V3 p : chain)
    require(finite(p), "non-finite FABRIK target");
}

// Every diagnostic vector stays within a few body lengths of the creature.
inline void overlaySizing() {
  using namespace overlay;
  const float body = .45f, nan = std::numeric_limits<float>::quiet_NaN();
  const V3 p{1, 2, 3}, dir = safeUnit({.3f, .1f, -1});
  float previous = 0;
  for (float speed : {.05f, .2f, .5f, 1.f, 4.f, 9.f, 30.f, 1e4f, 1e30f}) {
    auto v = velocityArrow(p, dir * speed, body);
    float shown = length(v.delta);
    require(shown <= 1.4f * body + 1e-5f, "velocity arrow exceeds cap");
    require(shown >= previous, "velocity arrow not monotonic");
    require(dot(v.delta, dir) > 0 && v.radius >= .013f * body - 1e-7f &&
                v.radius <= .0234f * body + 1e-7f,
            "velocity arrow direction or thickness");
    close(v.start, p, 0, "velocity arrow start");
    previous = shown;
  }
  require(std::abs(length(velocityArrow(p, dir * .1f, body).delta) - .05f) <
              .0005f,
          "walking velocity arrow not proportional");
  for (V3 v : {V3{}, V3{nan, 0, 0},
               V3{std::numeric_limits<float>::infinity(), 0, 0}})
    require(length(velocityArrow(p, v, body).delta) == 0,
            "degenerate velocity drew an arrow");

  const V3 contact{0, 1, 0}, n{0, 0, 1};
  const float weight = 1.2f * 9.81f, spider = .28f, pin = .01f;
  auto even = loadArrow(contact, n, .25f * weight, weight, spider, pin);
  require(std::abs(length(even.delta) - .175f * spider) < .002f,
          "quarter-weight load not proportional");
  for (float share : {.5f, 1.f, 2.f, 8.f, 1e6f}) {
    auto push = loadArrow(contact, n, share * weight, weight, spider, pin);
    require(length(push.delta) <= .9f * spider + 1e-6f &&
                dot(push.delta, n) > 0,
            "push load arrow");
    close(push.start, contact, 0, "push load starts at contact");
    auto pull = loadArrow(contact, n, -share * weight, weight, spider, pin);
    require(length(pull.delta) <= .9f * spider + 1e-6f &&
                dot(pull.delta, n) < 0,
            "pull load arrow");
    close(pull.start + pull.delta, contact, 1e-6f,
          "pull load must end at the contact, outside the surface");
  }
  require(length(loadArrow(contact, n, 0, weight, spider, pin).delta) == 0,
          "unloaded pad drew an arrow");
  require(length(loadArrow(contact, n, nan, weight, spider, pin).delta) == 0,
          "non-finite load drew an arrow");
  auto bad = loadArrow(contact, {nan, nan, nan}, weight, weight, spider, pin);
  require(std::isfinite(bad.delta.x + bad.delta.y + bad.delta.z),
          "non-finite load normal");

  require(showsBalance({0, 1, 0}, {0, 1, 0}) &&
              showsBalance(safeUnit({0, 1, .9f}), {0, 1, 0}),
          "walkable balance hidden");
  for (V3 steep : {V3{1, 0, 0}, V3{0, -1, 0}, safeUnit({1, .3f, 0})})
    require(!showsBalance(steep, {0, 1, 0}),
            "wall or overhang shows gravity projection");
}
} // namespace skeleton_math_test

inline void testSkeletonMath() {
  skeleton_math_test::abi();
  skeleton_math_test::transforms();
  skeleton_math_test::fabrik();
  skeleton_math_test::runner();
  skeleton_math_test::loads();
  skeleton_math_test::crab();
  skeleton_math_test::degenerate();
  skeleton_math_test::overlaySizing();
}
