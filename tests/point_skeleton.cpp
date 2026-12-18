#include "creature_spider.hpp"
#include "point_skeleton_math.hpp"
#include <chrono>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using namespace creature;
using Face = CreatureWorld::Face;
constexpr V3 up{0, 1, 0}, forward{0, 0, -1};

void check(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

// The winding agrees with the contact mesh normals, including under the lip.
void quad(std::vector<Face> &faces, V3 a, V3 b, V3 c, V3 d, bool bark = false) {
  V3 normal = unit(cross(b - a, c - a));
  faces.push_back({a, b, c, normal, bark});
  faces.push_back({a, c, d, normal, bark});
}
std::vector<Face> wall(float height, bool top = false) {
  std::vector<Face> faces;
  quad(faces, {-2, 0, 0}, {2, 0, 0}, {2, height, 0}, {-2, height, 0});
  if (top) {
    quad(faces, {-2, height, 0}, {2, height, 0}, {2, height, -4},
         {-2, height, -4});
    quad(faces, {2, 0, 0}, {2, 0, -4}, {2, height, -4}, {2, height, 0});
    quad(faces, {-2, 0, -4}, {-2, 0, 0}, {-2, height, 0}, {-2, height, -4});
    quad(faces, {2, 0, -4}, {-2, 0, -4}, {-2, height, -4}, {2, height, -4});
  }
  return faces;
}
std::vector<Face> trunk() {
  std::vector<Face> faces;
  constexpr int sides = 32;
  auto edge = [](int i) {
    float a = 2 * cliff_flight::pi * (i % sides) / sides;
    return V3{.6f * std::cos(a), 0, .6f * std::sin(a)};
  };
  for (int i = 0; i < sides; ++i) {
    V3 a = edge(i), b = edge(i + 1);
    quad(faces, a, a + up * 6, b + up * 6, b, true);
  }
  return faces;
}

struct Walk {
  CreatureWorld world;
  SkeletonDef def = spiderDef();
  CreatureFrame frame{};
  LeggedDrive drive;
  explicit Walk(std::vector<Face> faces = {}, V3 start = {}, V3 n = up,
                V3 facing = forward) {
    world.heightSource = [](float, float) { return 0.f; };
    world.setFaces(std::move(faces));
    world.refresh(start);
    drive.initialize(def, frame, world, start, n, facing);
  }
  void step(V3 waypoint, float speed = .4f) {
    world.refresh(frame.body.position);
    drive.stepToward(def, frame, world, waypoint, speed);
  }
  int planted() const {
    return int(std::count_if(
        frame.feet.begin(), frame.feet.begin() + frame.footCount,
        [](const FootState &f) { return f.state == FootPhase::Planted; }));
  }
};

void flatWalk() {
  Walk w;
  for (int tick = 0; tick < 1200; ++tick) {
    auto previous = w.frame.feet;
    w.step({0, 0, -10});
    check(w.planted() >= 4, "flat gait lost its four-foot support");
    for (int i = 0; i < 8; ++i) {
      const auto &foot = w.frame.feet[i];
      check(foot.state != FootPhase::Missed, "flat foothold missed");
      if (foot.state == FootPhase::Planted) {
        if (previous[i].contactSeq == foot.contactSeq)
          check(length(previous[i].contact - foot.contact) < .002f,
                "stance pin drifted");
        int tip = w.def.limbs[i].joints[4];
        check(length(w.frame.joint[tip] - foot.contact) < .002f,
              "flat planted toe left pin");
      } else if (i >= 2) {
        check(w.frame.feet[i - 2].state == FootPhase::Planted,
              "adjacent legs in swing");
      }
    }
  }
  for (const auto &foot : w.frame.feet)
    check(foot.contactSeq > 8, "flat foot failed to cycle");
  check(std::abs(-w.frame.body.position.z / 10.f - .4f) < .04f,
        "flat speed outside 10%");
}

void concaveCorner() {
  Walk w(wall(5), {0, 0, .85f});
  int consecutive = 0;
  for (int tick = 0; tick < 1700; ++tick) {
    w.step({0, 4, 0});
    const auto &b = w.frame.body;
    check(b.position.y > .08f && b.position.z >= -.015f,
          "body fell through floor or wall");
    int onWall = 0;
    for (const auto &foot : w.frame.feet)
      if (foot.state == FootPhase::Planted &&
          foot.surface == SurfaceKind::Rock && foot.contactNormal.z > .98f)
        ++onWall;
    bool attached = onWall >= 4 &&
                    b.frame.up.z >= std::cos(10.f * cliff_flight::pi / 180) &&
                    w.drive.adhesionMargin(w.def, w.frame) >= 1;
    consecutive = attached ? consecutive + 1 : 0;
    if (consecutive >= 360 && b.position.y > 1.5f)
      return;
  }
  check(false, "floor-to-wall transition failed to hold for 3 seconds");
}

void adhesionFailure() {
  Walk w(wall(5), {0, 2, 0}, {0, 0, 1}, up);
  for (auto &leg : w.def.limbs)
    leg.adhesionN = 0;
  w.step({0, 3, 0});
  check(w.planted() == 0, "wall supported spider after loss of adhesion");
  for (int i = 0; i < 20; ++i)
    w.step({0, 3, 0});
  check(w.frame.body.position.y < 1.95f, "detached body did not fall");
}

void convexLip() {
  Walk w(wall(1.3f, true), {0, .45f, 0}, {0, 0, 1}, up);
  bool wrapped = false;
  for (int tick = 0; tick < 1100; ++tick) {
    auto before = w.frame.feet;
    w.step({0, 1.3f, -1.5f});
    int frontFace = 0, top = 0;
    for (int i = 0; i < 8; ++i) {
      const auto &f = w.frame.feet[i];
      check(f.slip < .005f, "lip pin slipped");
      if (f.state == FootPhase::Planted) {
        check(length(w.frame.joint[w.def.limbs[i].joints[4]] - f.contact) <
                  .005f,
              "planted toe left lip contact");
        if (before[i].contactSeq == f.contactSeq)
          check(length(before[i].contact - f.contact) < .005f,
                "lip contact moved");
        if (f.surface == SurfaceKind::Rock) {
          frontFace += f.contactNormal.z > .98f;
          top += f.contactNormal.y > .98f;
        }
      }
    }
    wrapped |= frontFace && top;
    if (wrapped && w.frame.body.position.z < -.55f &&
        w.frame.body.frame.up.y > .98f)
      return;
  }
  check(false, "box crest failed to transfer support from face to top");
}

void barkClimb() {
  Walk w(trunk(), {.6f, .4f, 0}, {1, 0, 0}, up);
  for (int tick = 0; tick < 1250; ++tick) {
    w.step({.6f, 4.2f, 0});
    V3 p = w.frame.body.position;
    V3 radial = unit({p.x, 0, p.z});
    check(dot(radial, w.frame.body.frame.up) >
              std::cos(15.f * cliff_flight::pi / 180),
          "trunk body up left the radial");
    check(w.planted() >= 4, "lost trunk support");
    for (const auto &f : w.frame.feet)
      if (f.state == FootPhase::Planted)
        check(f.surface == SurfaceKind::Bark, "pin left bark");
    if (p.y >= 3.4f)
      return;
  }
  check(false, "spider failed to climb 3 m of trunk");
}

void chartWalk() {
  Walk w;
  V3 target{0, 0, -502};
  auto start = ChartKey(w.world.anchor).point({});
  bool moved = false;
  for (int tick = 0; tick < 160000; ++tick) {
    w.step(target);
    const auto &b = w.frame.body;
    if (!moved && b.position.z < -250 && w.planted() < 8) {
      CreatureFrame before = w.frame;
      ChartKey old(w.world.anchor);
      V3 shift{b.position.x, 0, b.position.z};
      w.world.anchor.move(shift.x, shift.z, shift.y);
      shiftCreatureFrame(w.frame, shift);
      w.world.invalidate();
      target = target - shift;
      ChartKey after(w.world.anchor);
      auto jump = [&](V3 a, V3 c) {
        auto diff = old.point(a) - after.point(c);
        return std::sqrt(inner(diff, diff));
      };
      check(jump(before.body.position, b.position) < .001,
            "body jumped during recentre");
      auto facingWorld = [](const ChartKey &key, const BodyState &body) {
        planet::Axis e, u, n;
        key.frame(body.position.x, body.position.z, e, u, n);
        return e * body.facing.x + u * body.facing.y - n * body.facing.z;
      };
      auto a = facingWorld(old, before.body), c = facingWorld(after, b);
      check(std::atan2(std::sqrt(inner(wedge(a, c), wedge(a, c))),
                       inner(a, c)) < 1e-4,
            "facing rotated during recentre");
      for (int i = 0; i < 8; ++i) {
        check(jump(before.feet[i].contact, w.frame.feet[i].contact) < .001,
              "pin jumped during recentre");
        check(jump(before.feet[i].target, w.frame.feet[i].target) < .001,
              "swing target jumped during recentre");
      }
      for (int i = 0; i < before.jointCount; ++i)
        check(jump(before.joint[i], w.frame.joint[i]) < .001,
              "joint jumped during recentre");
      moved = true;
    }
    if (moved && target.z - b.position.z > -2.f) {
      auto end = ChartKey(w.world.anchor).point(b.position);
      double arc =
          planet::radius *
          std::atan2(std::sqrt(inner(wedge(start, end), wedge(start, end))),
                     inner(start, end));
      check(std::abs(arc - 500.) < .01 && w.frame.chartEpoch == 1,
            "great-circle distance mismatch");
      return;
    }
  }
  check(false, "500 m walk failed to finish");
}

// The session recentres the chart whenever the body leaves the runner
// range, including halfway up a face. Recentring by the full body offset
// (height included) must not move any pin, nor end the climb.
void climbRecentre() {
  auto faces = wall(4);
  Walk w(faces, {0, 0, .8f});
  V3 offset{}, goal{0, 3.6f, 0};
  bool moved = false;
  for (int tick = 0; tick < 6000; ++tick) {
    w.step(goal - offset);
    const auto &b = w.frame.body;
    if (!moved && b.position.y > 1.2f && w.planted() >= 4) {
      CreatureFrame before = w.frame;
      ChartKey old(w.world.anchor);
      V3 shift = b.position;
      w.world.anchor.move(shift.x, shift.z, shift.y);
      shiftCreatureFrame(w.frame, shift);
      offset = offset + shift;
      // A metre-scale move: chart curvature over the wall is below 1e-6 m.
      std::vector<Face> movedFaces = faces;
      for (auto &f : movedFaces) {
        f.a = f.a - offset;
        f.b = f.b - offset;
        f.c = f.c - offset;
      }
      w.world.heightSource = [y = -offset.y](float, float) { return y; };
      w.world.setFaces(std::move(movedFaces));
      w.world.invalidate();
      ChartKey after(w.world.anchor);
      auto jump = [&](V3 a, V3 c) {
        auto diff = old.point(a) - after.point(c);
        return std::sqrt(inner(diff, diff));
      };
      for (int i = 0; i < 8; ++i)
        check(jump(before.feet[i].contact, w.frame.feet[i].contact) < .001,
              "wall pin jumped during recentre");
      check(w.frame.chartEpoch == 1, "climb recentre epoch");
      moved = true;
      continue;
    }
    if (moved) {
      check(w.planted() >= 4, "climb lost support after recentre");
      if (b.position.y + offset.y > 3.f)
        return;
    }
  }
  check(false, moved ? "climb stalled after recentre"
                     : "climb never reached the recentre height");
}

void determinism() {
  auto faces = wall(1.3f, true);
  Walk a(faces, {0, 0, .85f});
  std::shuffle(faces.begin(), faces.end(), std::mt19937(71023));
  Walk b(faces, {0, 0, .85f});
  for (int tick = 0; tick < 2000; ++tick) {
    V3 goal = tick < 530 ? V3{0, 1.3f, 0} : V3{0, 1.3f, -2};
    a.step(goal);
    b.step(goal);
    check(frameHash(a.frame) == frameHash(b.frame),
          "shuffled geometry changed per-tick hash");
  }
}

void benchmark() {
  Walk w(wall(4), {0, 0, .8f});
  auto begin = std::chrono::steady_clock::now();
  constexpr int ticks = 6000;
  for (int i = 0; i < ticks; ++i)
    w.step({0, float(1 + (i / 600) % 3), 0});
  auto elapsed = std::chrono::duration<double, std::micro>(
      std::chrono::steady_clock::now() - begin);
  std::cout << "Spider mean " << elapsed.count() / ticks << " us/tick ("
            << ticks << " ticks, 80 us target), final tick " << w.frame.tick
            << '\n';
}
} // namespace

int main() {
  try {
    testSkeletonMath();
    flatWalk();
    concaveCorner();
    adhesionFailure();
    convexLip();
    barkClimb();
    chartWalk();
    climbRecentre();
    determinism();
    benchmark();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
