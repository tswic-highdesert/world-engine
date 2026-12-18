#pragma once
#include "planet_fauna_macro.hpp"
#include <functional>

namespace planet::skeleton {
using S = SpeciesId;
inline double magnitude(Axis a) { return std::sqrt(inner(a, a)); }
inline Axis direction(Axis a, Axis fallback) {
  const double d = magnitude(a);
  return d > 1e-8 ? a * (1. / d) : fallback;
}
inline Axis tangent(Axis a, Axis up) {
  Axis t = a - up * inner(a, up);
  if (inner(t, t) < 1e-12)
    t = wedge(std::abs(up.z) < .9 ? Axis{0, 0, 1} : Axis{1, 0, 0}, up);
  return normalized(t);
}

// Fixed skinning slots. Limbs run front to back, left then right. A species
// may omit slots; LOD, age, gait and renderer never renumber them.
enum class JointId : int {
  Pelvis,
  Spine,
  Chest,
  Neck,
  Head,
  Snout,
  TailBase,
  TailMid,
  TailTip,
  CrownLeft,
  CrownRight,
  LeftShoulder,
  LeftElbow,
  LeftWrist,
  LeftTip,
  RightShoulder,
  RightElbow,
  RightWrist,
  RightTip,
  LeftFluke,
  RightFluke,
  Leg0Hip,
  LeftDigit1 = Leg0Hip + 8 * 3,
  LeftDigit2,
  LeftDigit3,
  RightDigit1,
  RightDigit2,
  RightDigit3,
  Count,
  Abdomen = Pelvis,
  Cephalothorax = Chest
};
constexpr int slots = int(JointId::Count);
constexpr int legSlot(int leg) { return int(JointId::Leg0Hip) + leg * 3; }

struct RigTemplate {
  int legs;
  float bodyLength, bodyHeight, width, neck, tail;
  V3 color;
  std::array<int, slots> parent{};
};
inline const RigTemplate &rigFor(S species) {
  static const auto rigs = [] {
    std::array<RigTemplate, 12> r{
        {{4, 1.65f, 1.48f, .32f, 1.10f, .76f, {.12f, .39f, .32f}},
         {4, 1.15f, .73f, .31f, .46f, .37f, {.28f, .36f, .43f}},
         {6, 1.44f, .51f, .54f, .36f, .39f, {.55f, .32f, .09f}},
         {0, 1.32f, .12f, .19f, .2f, .72f, {.035f, .52f, .42f}},
         {8, 1.09f, .42f, .27f, .19f, .25f, {.31f, .075f, .035f}},
         {4, 1.43f, .71f, .235f, .38f, 1.04f, {.28f, .092f, .055f}},
         {0, 2.9f, .24f, .24f, .36f, 1.75f, {.045f, .24f, .47f}},
         {4, 1.26f, .32f, .25f, .42f, .99f, {.28f, .44f, .19f}},
         {2, 1.55f, .38f, .32f, .43f, .83f, {.20f, .23f, .50f}},
         {0, 9.6f, .85f, 1.14f, 1.15f, 5.6f, {.10f, .33f, .38f}},
         {2, 1.04f, .24f, .21f, .37f, .62f, {.41f, .16f, .082f}},
         {6, .44f, .13f, .11f, .09f, .18f, {.39f, .31f, .13f}}}};
    for (int i = 0; i < 12; ++i) {
      auto &p = r[i].parent;
      p.fill(-2); // absent
      p[0] = -1;
      p[1] = 0;
      p[2] = 1;
      p[3] = 2;
      p[4] = 3;
      p[5] = 4;
      p[6] = 0;
      p[7] = 6;
      p[8] = 7;
      p[9] = p[10] = 4;
      auto habitat = traits(S(i)).habitat;
      if (habitat == Habitat::Air || habitat == Habitat::Marine) {
        for (int start : {11, 15}) {
          p[start] = 2;
          for (int j = 1; j <= 3; ++j)
            p[start + j] = start + j - 1;
        }
        p[19] = p[20] = 8;
        for (int side = 0; side < 2; ++side)
          for (int k = 0; k < 3; ++k)
            p[int(JointId::LeftDigit1) + side * 3 + k] =
                12 + 4 * side + (k > 0);
      }
      if (S(i) == S::CragArachnid)
        p[6] = p[7] = p[8] = -2;
      for (int l = 0; l < r[i].legs; ++l) {
        int j = legSlot(l);
        p[j] = S(i) == S::CragArachnid || l < r[i].legs / 2 ? 2 : 0;
        p[j + 1] = j;
        p[j + 2] = j + 1;
      }
    }
    return r;
  }();
  return rigs[int(species)];
}

struct Hit {
  Axis point{}, normal{0, 1, 0};
  bool bark = false;
};
using SurfaceProbe =
    std::function<Hit(Axis, Axis)>; // desired point, support normal
struct Foot {
  Hit desired{}, planted{};
  Axis start{};
  bool stance = true, initialized = false;
};
struct Joint {
  Axis point{};
  float radius = 0;
};
struct Pose {
  std::array<Joint, slots> joints{};
  std::array<Foot, 8> feet{};
  Axis origin{}, facing{}, normal{}, velocity{};
  bool planted(int leg) const {
    const auto &foot = feet[leg];
    return foot.initialized && foot.stance &&
           magnitude(joints[legSlot(leg) + 2].point - foot.planted.point) < .02;
  }
  int supportCount() const {
    int count = 0;
    for (int i = 0; i < int(feet.size()); ++i)
      count += planted(i);
    return count;
  }
  int barkSupportCount() const {
    int count = 0;
    for (int i = 0; i < int(feet.size()); ++i)
      count += planted(i) && feet[i].planted.bark;
    return count;
  }
  double maxPlantedError() const {
    double worst = 0.;
    for (int i = 0; i < int(feet.size()); ++i)
      if (feet[i].initialized && feet[i].stance)
        worst = std::max(
            worst, magnitude(joints[legSlot(i) + 2].point - feet[i].planted.point));
    return worst;
  }
};
struct TwoBone {
  Axis knee, end;
};
// Law of cosines on the plane containing the goal and the bend pole.
inline TwoBone solveLeg(Axis hip, Axis goal, Axis pole, double upper,
                        double lower) {
  Axis delta = goal - hip;
  Axis along = direction(delta, {0, -1, 0});
  double d = std::clamp(magnitude(delta), std::abs(upper - lower) + 1e-7,
                        upper + lower - 1e-7);
  double x = (upper * upper - lower * lower + d * d) / (2 * d);
  double h = std::sqrt(std::max(0., upper * upper - x * x));
  return {hip + along * x + tangent(pole, along) * h, hip + along * d};
}
struct Motion {
  Axis base{}, up{}, heading{}, velocity{};
  double phase = 0, time = 0;
  float scale = 1, lowerHead = 0, bank = 0, soar = 0;
};

inline void articulate(Pose &pose, S s, const Motion &m,
                       const SurfaceProbe &probe) {
  const auto &r = rigFor(s);
  const bool spider = s == S::CragArachnid;
  const bool shell = s == S::DuneShell || s == S::SporeCrawler;
  const bool bird = traits(s).habitat == Habitat::Air;
  const bool fish = traits(s).habitat == Habitat::Marine;
  Axis up = m.up, forward = tangent(m.heading, up);
  if (fish || bird) {
    forward = direction(m.heading, forward);
    up = tangent(up, forward);
  }
  Axis right = normalized(wedge(forward, up));
  if (bird) {
    up = up * std::cos(m.bank) + right * std::sin(m.bank);
    right = normalized(wedge(forward, up));
  }
  pose.origin = m.base;
  pose.normal = up;
  pose.facing = forward;
  pose.velocity = m.velocity;
  auto place = [&](int j, float x, float y, float z, float radiusM) {
    if (fish)
      x += float(std::sin(m.time * 3.4 + z * 2 / r.bodyLength)) *
           (.04f + .19f * std::max(0.f, -z / r.bodyLength)) * r.bodyLength;
    pose.joints[j] = {m.base + (right * x + up * y + forward * z) * m.scale,
                      radiusM * m.scale};
  };
  const float L = r.bodyLength, H = r.bodyHeight, W = r.width, N = r.neck;
  float drop = m.lowerHead;
  float chest = H * (1.f - .18f * drop);
  place(0, 0, H, -.35f * L, W * (spider ? 1.18f : .67f));
  place(1, 0, H * 1.04f, 0, W * (shell ? 1.18f : .83f));
  place(2, 0, chest, .33f * L, W * (spider ? .85f : .76f));
  float headY = (bird || fish || spider || shell ? .22f : .88f) * N + chest;
  headY = headY * (1 - drop) + .19f * H * drop;
  place(3, 0, (headY + chest) * .5f, .41f * L + .38f * N, W * .42f);
  place(4, 0, headY, .42f * L + N * (.61f + .35f * drop), W * .63f);
  place(5, 0, headY - .11f * W,
        .42f * L + N * (.61f + .35f * drop) + W * (bird ? 1.5f : 1.13f),
        W * .32f);
  for (int k = 0; k < 3; ++k) {
    float t = (k + 1) / 3.f;
    place(6 + k, float(std::sin(m.time * 2.2 + t * 2)) * r.tail * t * .11f,
          H * (1 - t * .37f), -.4f * L - t * r.tail, W * (.55f - .38f * t));
  }
  for (int side = 0; side < 2; ++side) {
    float sign = side ? 1.f : -1.f;
    place(9 + side,
          sign * W *
              (fish     ? 1.f
               : spider ? .74f
                        : .63f),
          headY + W * (fish     ? .1f
                       : spider ? -.5f
                                : 1.05f),
          .42f * L + N * (.61f + .35f * drop) + (spider ? .26f : -.16f) * W,
          W * .16f);
    if (bird || fish) {
      int root = 11 + 4 * side;
      float span = bird ? L * 1.92f : L * .50f;
      float flap = (1 - m.soar) * float(std::sin(m.time * 5.2)) * .52f;
      for (int k = 0; k < 4; ++k) {
        float t = k / 3.f;
        place(root + k, sign * (W * .7f + span * t),
              H + span * (fish ? -.28f * t
                               : t * flap + .22f * float(std::sin(pi * t)) +
                                     .04f * t),
              L * (.22f - .12f * t - .51f * t * t), W * (.38f - .28f * t));
      }
      place(19 + side, sign * (fish ? .56f : .26f) * L, H * .55f,
            -.4f * L - r.tail - .17f * L, W * .19f);
      for (int k = 0; k < 3; ++k) {
        float t = .28f + .24f * k;
        place(int(JointId::LeftDigit1) + side * 3 + k,
              sign * (W * .7f + span * t),
              H + span * (fish ? -.28f * t
                               : t * flap + .18f * float(std::sin(pi * t))),
              L * (-.49f - .27f * t), W * .075f);
      }
    }
  }
  for (int leg = 0; leg < r.legs; ++leg) {
    int j = legSlot(leg), row = leg / 2;
    float sign = (leg % 2) ? 1.f : -1.f;
    float longitudinal = 1.f - 2.f * row / std::max(1, r.legs / 2 - 1);
    float hipZ = longitudinal * L * .34f;
    place(j, sign * W * .74f, H * .89f, hipZ, W * .35f);
    Axis hip = pose.joints[j].point;
    Axis foot, pole;
    float spread = spider ? 1.20f * L : shell ? .52f * L : .42f * W;
    double stride = std::max(.20f, H * .77f) * m.scale;
    float width = W * .74f + spread;
    double baseLength = std::hypot(H * .90, spread);
    // Spider knees rise about half a metre above the hip-to-toe line rather
    // than vaulting a full body length into open air.
    double bone = m.scale * (spider  ? baseLength * .58f + .05f * L
                             : shell ? baseLength * .65f + .08f * L
                                     : baseLength * .57f + .035f * L);
    double maxReach = 2. * bone - .005;
    auto probeReachable = [&](Axis targetPoint) {
      Hit hit = probe(targetPoint, up);
      if (!spider || magnitude(hit.point - hip) <= maxReach)
        return hit;
      // On curved bark trunks or narrow basalt columns, contract the outer
      // reach inward toward the hip until the foothold lies within IK reach.
      for (double shrink : {.72, .48, .25, 0.}) {
        Hit close = probe(hip + (targetPoint - hip) * shrink, up);
        if (magnitude(close.point - hip) <= maxReach)
          return close;
      }
      return hit;
    };
    if (bird) {
      foot = hip + (up * (-H * .78) + forward * (-L * .23)) * m.scale;
      pole = forward;
    } else {
      auto &f = pose.feet[leg];
      // The two diagonals (or tripods/waves) overlap briefly at handoff.
      double phase = m.phase + .5 * ((row + leg % 2) % 2);
      phase -= std::floor(phase);
      bool moving = magnitude(m.velocity) > .035;
      bool stance = !moving || phase < .60;
      Axis neutral =
          m.base +
          (right * (sign * width) +
           forward * (hipZ + (spider ? .36f * longitudinal * L : 0.f))) *
              m.scale;
      Axis travel = direction(m.velocity, forward);
      Axis target = neutral + travel * (moving ? stride * .35 : 0.);
      f.desired = probeReachable(target);
      if (!f.initialized) {
        f.planted = probeReachable(neutral);
        f.start = f.planted.point;
        f.initialized = true;
      } else if (stance && !f.stance) {
        f.planted = f.desired;
      } else if (!stance && f.stance)
        f.start = f.planted.point;
      f.stance = stance;
      double t = stance ? 0. : (phase - .60) / .40;
      foot = stance ? f.planted.point
                    : f.start * (1 - t) + f.desired.point * t +
                          up * (std::sin(pi * t) * .19 * stride);
      // Spider knees splay outward as much as they rise, so a short reach
      // onto a ledge folds the leg sideways instead of jabbing it skyward.
      pole = spider  ? up * .6 + right * (sign * .8)
             : shell ? up + right * sign * .25
                     : forward * (row == 0 ? 1. : -1.) + right * (.12 * sign);
    }
    // At a convex lip the body turns onto the cap while trailing toes are
    // still on the wall. Transfer an unreachable anchor to a real contact
    // before the IK solve, preserving the other stance feet.
    auto &plant = pose.feet[leg];
    if (spider && plant.stance && magnitude(foot - hip) > maxReach) {
      auto next = plant.desired;
      if (magnitude(next.point - hip) > maxReach)
        next = probeReachable(hip);
      if (magnitude(next.point - hip) <= maxReach) {
        plant.planted = next;
        foot = next.point;
      }
    }
    auto solved = solveLeg(hip, foot, pole, bone, bone);
    pose.joints[j + 1] = {solved.knee, W * .255f * m.scale};
    pose.joints[j + 2] = {solved.end, W * .155f * m.scale};
  }
}
} // namespace planet::skeleton
