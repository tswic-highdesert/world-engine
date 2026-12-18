#pragma once
#include "creature_world.hpp"
#include "point_skeleton.hpp"
#include <cstdio>

namespace creature {

inline SkeletonDef spiderDef() {
  SkeletonDef d{};
  d.species = "spider";
  d.mass = 1.2f;
  d.bodyLength = .28f;
  d.standHeight = .145f;
  auto joint = [&](const char *name, int parent, Role role, int leg,
                   float radius, V3 offset) {
    JointDef j{};
    std::snprintf(j.name, sizeof j.name, "%s", name);
    j.parent = int8_t(parent);
    j.role = role;
    j.limb = int8_t(leg);
    j.radius = radius;
    j.rest = offset;
    d.joints.push_back(j);
    return int8_t(d.joints.size() - 1);
  };
  joint("cephalothorax", -1, Role::Root, -1, .063f, {});
  joint("abdomen", 0, Role::Pelvis, -1, .078f, {0, .012f, .13f});

  constexpr float splay[] = {-.70f, -.29f, .21f, .69f};
  constexpr float hipZ[] = {-.092f, -.053f, -.007f, .038f};
  constexpr const char *names[] = {"coxa", "femur", "tibia", "metatarsus",
                                   "tarsus"};
  constexpr Role roles[] = {Role::Coxa, Role::Femur, Role::Tibia, Role::Tarsus,
                            Role::Foot};
  constexpr float radii[] = {.018f, .016f, .014f, .010f, .008f};
  for (int i = 0; i < 8; ++i) {
    const int pair = i / 2, side = i % 2;
    const float sign = side ? 1.f : -1.f;
    V3 lateral{sign * std::cos(splay[pair]), 0, std::sin(splay[pair])};
    V3 hip{sign * .068f, 0, hipZ[pair]};
    float reach = pair == 0 ? .48f : .42f;
    V3 foot = hip + lateral * (reach * .72f) + V3{0, -d.standHeight, 0};
    V3 shoulder = hip + lateral * .049f + V3{0, .012f, 0};
    V3 ankle = foot - lateral * .032f + V3{0, .051f, 0};
    // Split the two long segments around a raised knee, keeping the measured
    // reach.
    V3 chord = ankle - shoulder;
    float longBone = .5f * (reach - cliff_flight::length(shoulder - hip) -
                            cliff_flight::length(ankle - foot));
    V3 kneeUp = unit(V3{0, 1, 0} - chord * (chord.y / dot(chord, chord)));
    V3 knee = (shoulder + ankle) * .5f +
              kneeUp * std::sqrt(std::max(0.f, longBone * longBone -
                                                   .25f * dot(chord, chord)));
    V3 points[] = {hip, shoulder, knee, ankle, foot};
    LimbDef limb{};
    limb.count = 5;
    limb.side = uint8_t(side);
    limb.mirror = int8_t(i ^ 1);
    limb.reach = reach;
    limb.restFoot = foot;
    limb.adhesionN = 6.f;
    for (int j = 0; j < 5; ++j) {
      char name[16]{};
      std::snprintf(name, sizeof name, "%c%d.%s", side ? 'R' : 'L', pair + 1,
                    names[j]);
      limb.joints[j] = joint(name, j ? limb.joints[j - 1] : 0, roles[j], i,
                             radii[j], points[j] - (j ? points[j - 1] : V3{}));
    }
    d.limbs.push_back(limb);
  }
  return d;
}

// Swing origins and destinations live in the frame. Shifting both preserves
// the in-flight curve when the chart recentres.
inline void shiftCreatureFrame(CreatureFrame &f, V3 offset) {
  f.body.position = f.body.position - offset;
  for (int i = 0; i < f.jointCount; ++i)
    f.joint[i] = f.joint[i] - offset;
  for (int i = 0; i < f.footCount; ++i) {
    f.feet[i].contact = f.feet[i].contact - offset;
    f.feet[i].target = f.feet[i].target - offset;
  }
  ++f.chartEpoch;
}

class LeggedDrive : public Drive {
  static constexpr float dt = cliff_flight::dt;
  static constexpr float g = 9.81f;
  static constexpr V3 up{0, 1, 0};
  std::array<float, maxLimbs> lift_{}, duration_{};
  float gait_ = 0;
  V3 padAcceleration_{};

  static V3 tangent(V3 v, V3 n) { return v - n * dot(v, n); }
  static float len(V3 v) { return cliff_flight::length(v); }
  static V3 normalized(V3 v, V3 fallback) {
    return cliff_flight::safeUnit(v, fallback);
  }
  static bool planted(const FootState &f) {
    return f.state == FootPhase::Planted;
  }
  static V3 hip(const SkeletonDef &d, const CreatureFrame &f, int leg) {
    return f.body.frame.toWorldPoint(f.body.position,
                                     d.joints[d.limbs[leg].joints[0]].rest);
  }

  // Fit z = ax + by + c in the tangent coordinates of the contact normals.
  // This avoids the singular chart-Y regression for vertical walls.
  static V3 support(const CreatureFrame &f, V3 &centre, int &count) {
    centre = {};
    count = 0;
    for (int i = 0; i < f.footCount; ++i) {
      const auto &foot = f.feet[i];
      if (planted(foot)) {
        centre = centre + foot.contact;
        ++count;
      }
    }
    if (!count)
      return f.body.surfaceUp;
    centre = centre * (1.f / count);
    // Walk the left flank front-to-back, then the right flank back-to-front.
    // Each adjacent pair shares a triangle of the support area around centre.
    int ring[maxLimbs], ringCount = 0;
    for (int i = 0; i < f.footCount; i += 2)
      if (planted(f.feet[i]))
        ring[ringCount++] = i;
    for (int i = f.footCount - 1; i >= 1; i -= 2)
      if (planted(f.feet[i]))
        ring[ringCount++] = i;
    V3 normals{}, fallback{};
    for (int k = 0; k < ringCount; ++k) {
      const auto &a = f.feet[ring[k]];
      const auto &b = f.feet[ring[(k + 1) % ringCount]];
      float area = len(cross(a.contact - centre, b.contact - centre));
      normals = normals + (a.contactNormal + b.contactNormal) * area;
      fallback = fallback + a.contactNormal;
    }
    V3 n = normalized(normals, normalized(fallback, f.body.surfaceUp));
    V3 x = normalized(tangent(f.body.frame.right, n), f.body.frame.forward);
    V3 y = cross(n, x);
    float xx = 0, xy = 0, yy = 0, xz = 0, yz = 0;
    for (int i = 0; i < f.footCount; ++i) {
      if (!planted(f.feet[i]))
        continue;
      V3 p = f.feet[i].contact - centre;
      float a = dot(p, x), b = dot(p, y), h = dot(p, n);
      xx += a * a;
      xy += a * b;
      yy += b * b;
      xz += a * h;
      yz += b * h;
    }
    float det = xx * yy - xy * xy;
    if (det < 1e-7f)
      return n;
    V3 plane = normalized(n - x * ((yy * xz - xy * yz) / det) -
                              y * ((xx * yz - xy * xz) / det),
                          n);
    return normalized(n * .7f + plane * .3f, n);
  }

  static float adhesion(const SkeletonDef &d, const CreatureFrame &f,
                        int except) {
    float capacity = 0, span = 0;
    for (int i = 0; i < f.footCount; ++i) {
      if (i == except || !planted(f.feet[i]))
        continue;
      capacity += d.limbs[i].adhesionN;
      for (int j = 0; j < i; ++j)
        if (j != except && planted(f.feet[j]))
          span = std::max(span, len(f.feet[i].contact - f.feet[j].contact));
    }
    float cosSlope =
        std::clamp(dot(f.body.surfaceUp, f.body.gravityUp), -1.f, 1.f);
    float required = d.mass * g *
                     (std::max(0.f, -cosSlope) +
                      d.standHeight * std::sqrt(1 - cosSlope * cosSlope) /
                          std::max(.01f, span));
    return capacity / std::max(.001f, required);
  }

  static bool mayLift(const SkeletonDef &d, const CreatureFrame &f, int leg) {
    for (int j : {leg - 2, leg + 2})
      if (j >= 0 && j < f.footCount && !planted(f.feet[j]))
        return false;
    std::array<V3, maxLimbs> pins{};
    int count = 0, sides[2]{};
    for (int i = 0; i < f.footCount; ++i) {
      if (i == leg || !planted(f.feet[i]))
        continue;
      pins[count++] = f.feet[i].contact;
      if (d.limbs[i].side < 2)
        ++sides[d.limbs[i].side];
    }
    if (count < 4)
      return false;
    bool wall = false;
    for (int i = 0; i < f.footCount; ++i)
      wall |= planted(f.feet[i]) &&
              dot(f.feet[i].contactNormal, f.body.gravityUp) <= .5f;
    if (wall || dot(f.body.surfaceUp, f.body.gravityUp) <= .5f)
      return sides[0] >= 2 && sides[1] >= 2 && adhesion(d, f, leg) >= 1.5f;
    return supportPolygon(pins.data(), count, f.body.position, f.body.surfaceUp,
                          f.body.gravityUp)
               .margin >= .04f;
  }

  static Hit foothold(const SkeletonDef &d, const CreatureFrame &f, int leg,
                      const CreatureWorld &w, V3 lead, V3 &ideal) {
    const auto &limb = d.limbs[leg];
    const auto &b = f.body;
    V3 root = hip(d, f, leg);
    V3 neutral =
        b.frame.toWorldDir(limb.restFoot - d.joints[limb.joints[0]].rest);
    V3 n = b.frame.up, forward = b.frame.forward;
    V3 spread = tangent(neutral, n), lateral = unit(spread),
       fore = cross(n, lateral);
    float gravityCos = dot(n, b.gravityUp);
    // On a walkable slope the gravity line intersects the stance plane
    // downhill of the thorax. Centre the next support polygon there.
    V3 balance = gravityCos > .5f ? tangent(b.gravityUp, n) * (-d.standHeight / gravityCos) : V3{};
    V3 aimed = spread + tangent(lead, n) + balance;
    // The coxa can yaw at most 35 degrees away from the neutral leg plane.
    float yaw = std::clamp(std::atan2(dot(aimed, fore), dot(aimed, lateral)),
                           -.611f, .611f);
    aimed = (lateral * std::cos(yaw) + fore * std::sin(yaw)) * len(aimed);
    ideal = root + aimed + n * dot(neutral, n);
    auto accepts = [&](const Hit &h) {
      return h.hit && h.surface != cliff_flight::SurfaceKind::Water &&
             dot(h.normal, n) > -.35f &&
             len(h.point - root) < (h.surface == cliff_flight::SurfaceKind::Bark
                                        ? .88f * limb.reach
                                        : limb.reach - .001f);
    };
    // A floor ray can pass behind a wall. Clip the path from the body first,
    // folding any remaining forward distance onto the face at the corner.
    V3 approach = ideal + n * d.standHeight - b.position;
    float distance = len(approach);
    if (distance > .01f) {
      Hit corner = w.ray(b.position, approach * (1.f / distance), distance);
      if (corner.hit && dot(corner.normal, n) < .65f &&
          dot(approach, corner.normal) < -.015f) {
        float overshoot = -dot(ideal - corner.point, corner.normal);
        V3 along = normalized(tangent(n, corner.normal), forward);
        V3 probe = ideal + corner.normal * (overshoot + .08f) +
                   along * (std::max(0.f, overshoot) + d.standHeight);
        Hit wall = w.ray(probe, corner.normal * -1.f, .18f);
        if (accepts(wall))
          return wall;
      }
    }
    // On a narrow trunk an outer toe can lie beyond full extension.
    // Contract its lateral placement before committing the swing.
    for (float scale : {1.f, .83f, .65f}) {
      V3 trial = ideal - aimed * (1 - scale);
      V3 origin = trial + n * .25f;
      Hit down = w.ray(origin, n * -1.f, .6f);
      if (accepts(down) && dot(down.normal, n) > .643f)
        return down;
      for (float sign : {-1.f, 1.f}) {
        for (int j = 1; j <= 7; ++j) {
          float angle = float(j) * cliff_flight::pi / 14.f;
          V3 dir = n * -std::cos(angle) + forward * (sign * std::sin(angle));
          Hit hit = w.ray(origin, dir, .6f);
          if (accepts(hit))
            return hit;
        }
      }
      if (accepts(down))
        return down;
    }
    return {};
  }

  static void touch(CreatureFrame &f, FootState &foot, const Hit &h) {
    foot.contact = foot.target = h.point;
    foot.contactNormal = foot.targetNormal = h.normal;
    foot.surface = h.surface;
    foot.state = FootPhase::Planted;
    foot.swingT = foot.slip = 0;
    ++foot.contactSeq;
    ++f.eventSeq;
  }

  void swing(const SkeletonDef &d, CreatureFrame &f, const CreatureWorld &w,
             int i, V3 lead, float swingSeconds, bool walking) {
    FootState &foot = f.feet[i];
    if (planted(foot)) {
      if (!walking || foot.phase < 1 - swingSeconds / cycle_ ||
          !mayLift(d, f, i))
        return;
    }
    if (planted(foot) || foot.state == FootPhase::Missed ||
        foot.state == FootPhase::Slipping) {
      V3 ideal{};
      Hit h = foothold(d, f, i, w, lead, ideal);
      if (!h.hit) {
        foot.target = ideal;
        foot.targetNormal = f.body.surfaceUp;
        foot.state = FootPhase::Missed;
        foot.load = 0;
        return;
      }
      foot.target = h.point;
      foot.targetNormal = h.normal;
      V3 mid = (foot.contact + foot.target) * .5f;
      V3 n = normalized(foot.contactNormal + h.normal, h.normal);
      Hit obstruction = w.ray(mid + n * .35f, n * -1.f, .4f);
      lift_[i] = std::max(
          .06f, obstruction.hit ? .4f * dot(obstruction.point - mid, n) : 0.f);
      duration_[i] = std::max(.09f, swingSeconds);
      foot.swingT = foot.load = foot.slip = 0;
      foot.state = FootPhase::Lifting;
    }
    if (foot.state == FootPhase::Reaching) {
      foot.swingT += dt;
      float extension = std::min(.04f, (foot.swingT - 1.f) * .4f);
      Hit h = w.ray(foot.target + foot.targetNormal * .02f,
                    foot.targetNormal * -1.f, .02f + extension);
      if (h.hit && h.surface != cliff_flight::SurfaceKind::Water &&
          len(h.point - hip(d, f, i)) < d.limbs[i].reach - .002f)
        touch(f, foot, h);
      else if (foot.swingT >= 1.1f)
        foot.state = FootPhase::Missed;
      return;
    }
    if (foot.swingT > 0)
      foot.state = FootPhase::Swinging;
    foot.swingT = std::min(1.f, foot.swingT + dt / duration_[i]);
    if (foot.swingT == 1.f) {
      Hit h = w.nearest(foot.target, .02f);
      if (h.hit && h.surface != cliff_flight::SurfaceKind::Water &&
          len(h.point - hip(d, f, i)) < d.limbs[i].reach - .002f)
        touch(f, foot, h);
      else
        foot.state = FootPhase::Reaching;
    }
  }

  float cycle_ = .5f;

  // A planted leg constrains the reachable position of its hip. Solve those
  // balls together before advancing the gait, so the torso waits at a corner
  // while the rear feet catch up. Keep a small reserve for the ankle bend.
  static void constrainStance(const SkeletonDef &d, CreatureFrame &f) {
    V3 start = f.body.position;
    for (int pass = 0; pass < 4; ++pass) {
      bool changed = false;
      for (int i = 0; i < f.footCount; ++i) {
        const auto &foot = f.feet[i];
        if (!planted(foot))
          continue;
        V3 delta = foot.contact - hip(d, f, i);
        float span = len(delta), maximum = d.limbs[i].reach - .002f;
        if (span > maximum) {
          f.body.position = f.body.position + delta * ((span - maximum) / span);
          changed = true;
        }
      }
      if (!changed)
        break;
    }
    f.body.velocity = f.body.velocity + (f.body.position - start) * (1.f / dt);
  }

  static void distributeLoads(const SkeletonDef &d, CreatureFrame &f,
                              V3 acceleration) {
    std::array<LoadContact, maxLimbs> contacts{};
    std::array<int, maxLimbs> indices{};
    int count = 0;
    for (int i = 0; i < f.footCount; ++i) {
      auto &foot = f.feet[i];
      foot.load = 0;
      if (!planted(foot))
        continue;
      indices[count] = i;
      contacts[count++] = {foot.contact, foot.contactNormal,
                           d.limbs[i].adhesionN};
    }
    if (!count)
      return;
    bool overloaded = dot(f.body.surfaceUp, f.body.gravityUp) <= .5f &&
                      adhesion(d, f, -1) < 1.f;
    V3 reaction = (f.body.gravityUp * g + acceleration) * d.mass;
    // Adhesive pads carry shear as well as pull. Remove their supported
    // tangent component before solving for forces along the contact normals.
    V3 share = reaction * (1.f / count);
    float spare[maxLimbs]{};
    for (int k = 0; k < count; ++k) {
      V3 shear = tangent(share, contacts[k].normal);
      float limit = contacts[k].adhesionN +
                    .65f * std::max(0.f, dot(share, contacts[k].normal));
      spare[k] = std::max(0.f, limit - len(shear));
      reaction =
          reaction - shear * std::min(1.f, limit / std::max(.001f, len(shear)));
    }
    auto loads = solveLoads(contacts.data(), count, f.body.position, reaction);
    V3 residual = loads.residualForce;
    for (int k = 0; k < count; ++k) {
      V3 shear = tangent(residual, contacts[k].normal);
      residual = residual -
                 shear * std::min(1.f, spare[k] / std::max(.001f, len(shear)));
    }
    for (int k = 0; k < count; ++k) {
      auto &foot = f.feet[indices[k]];
      foot.load = loads.force[k];
      // Wall normals alone cannot resolve the gravitational pitch moment.
      // A grasp below the moment/pull-off threshold loses its pins together.
      if (overloaded ||
          (loads.limited[k] && dot(residual, foot.contactNormal) < -.01f)) {
        foot.state = FootPhase::Slipping;
        foot.load = 0;
      }
    }
  }

  void pose(const SkeletonDef &d, CreatureFrame &f) const {
    const auto &b = f.body;
    f.joint[0] = b.position;
    f.rotation[0] = Quat::fromFrame(b.frame);
    // The abdomen follows the back contacts as the front legs roll over a lip.
    V3 hind{};
    for (int i = 4; i < f.footCount; ++i)
      if (planted(f.feet[i]))
        hind = hind + f.feet[i].contactNormal;
    auto abdomen = b.frame;
    float pitch =
        .45f *
        std::asin(std::clamp(dot(normalized(hind, b.frame.up), b.frame.forward),
                             -.7f, .7f));
    abdomen.forward =
        cliff_flight::rotateAroundAxis(abdomen.forward, abdomen.right, pitch);
    abdomen.up = unit(cross(abdomen.right, abdomen.forward));
    f.joint[1] = abdomen.toWorldPoint(b.position, d.joints[1].rest);
    f.rotation[1] = Quat::fromFrame(abdomen);
    for (int i = 0; i < f.footCount; ++i) {
      const auto &l = d.limbs[i];
      auto &foot = f.feet[i];
      V3 target = planted(foot) ? foot.contact : swingPoint(foot, i, foot.swingT);
      if (foot.state == FootPhase::Missed)
        target = cliff_flight::lerp(hip(d, f, i), foot.target, .82f) +
                 b.frame.up * .05f;
      if (foot.state == FootPhase::Reaching)
        target = foot.target -
                 foot.targetNormal * std::min(.04f, .4f * (foot.swingT - 1.f));
      std::array<V3, maxChain> chain{};
      std::array<float, maxChain - 1> lengths{};
      chain[0] = hip(d, f, i);
      for (int j = 1; j < l.count; ++j) {
        V3 rest = d.joints[l.joints[j]].rest;
        chain[j] = chain[j - 1] + b.frame.toWorldDir(rest);
        lengths[j - 1] = len(rest);
      }
      auto ik = solveFabrik(chain, lengths, l.count, target, b.frame.up, 2.7f);
      if (ik.error > .001f && len(target - chain[0]) < l.reach) {
        auto closed = chain;
        solveFabrik(closed, lengths, l.count, target, b.frame.up);
        bool withinLimits = true;
        for (int j = 1; j < l.count - 1; ++j)
          withinLimits &=
              dot(closed[j] - closed[j - 1], closed[j + 1] - closed[j]) >=
              -.905f * lengths[j - 1] * lengths[j]; // cos(2.7 rad)
        if (withinLimits)
          chain = closed;
      }
      if (planted(foot) && len(target - chain[0]) > l.reach + .002f) {
        foot.slip = len(chain[l.count - 1] - foot.contact);
        foot.state = FootPhase::Slipping;
        foot.load = 0;
      }
      for (int j = 0; j < l.count; ++j) {
        int index = l.joints[j];
        f.joint[index] = chain[j];
        // Zero bend preserves the torso rotation. Rotate each rest bone onto
        // the posed bone so a bound skin sees the same pose as the debug lines.
        auto local = b.frame;
        int bone = std::min(j + 1, int(l.count) - 1);
        V3 rest = unit(b.frame.toWorldDir(d.joints[l.joints[bone]].rest));
        V3 posed = unit(chain[bone] - chain[bone - 1]);
        V3 axis = cross(rest, posed);
        float sine = len(axis);
        if (sine > 1e-6f) {
          axis = axis * (1.f / sine);
          float angle = std::atan2(sine, dot(rest, posed));
          local.right =
              cliff_flight::rotateAroundAxis(local.right, axis, angle);
          local.up = cliff_flight::rotateAroundAxis(local.up, axis, angle);
          local.forward =
              cliff_flight::rotateAroundAxis(local.forward, axis, angle);
        }
        f.rotation[index] = Quat::fromFrame(local);
      }
    }
  }

public:
  V3 swingPoint(const FootState &foot, int leg, float t) const {
    V3 n =
        normalized(foot.contactNormal + foot.targetNormal, foot.targetNormal);
    t = std::clamp(t, 0.f, 1.f);
    return cliff_flight::lerp(foot.contact, foot.target, t * t * (3 - 2 * t)) +
           n * (4 * t * (1 - t) * lift_[leg]);
  }

  float adhesionMargin(const SkeletonDef &d, const CreatureFrame &f) const {
    return adhesion(d, f, -1);
  }

  void initialize(const SkeletonDef &d, CreatureFrame &f,
                  const CreatureWorld &w, V3 surfacePoint, V3 normal,
                  V3 forward) {
    *this = LeggedDrive{};
    f = CreatureFrame{};
    auto &b = f.body;
    b.surfaceUp = b.frame.up = normalized(normal, up);
    b.frame.forward = normalized(
        tangent(forward, b.surfaceUp),
        unit(cross(b.surfaceUp,
                   std::abs(b.surfaceUp.x) < .8f ? V3{1, 0, 0} : V3{0, 0, 1})));
    b.frame.orthonormalize();
    b.facing = b.frame.forward;
    b.position = surfacePoint + b.surfaceUp * d.standHeight;
    b.gravityUp = w.gravityUp(b.position);
    f.footCount = uint8_t(d.limbs.size());
    f.jointCount = uint8_t(d.joints.size());
    for (int i = 0; i < f.footCount; ++i) {
      auto &foot = f.feet[i];
      V3 ideal{};
      Hit h = foothold(d, f, i, w, {}, ideal);
      if (h.hit)
        touch(f, foot, h);
      else {
        foot.state = FootPhase::Missed;
        foot.contact = foot.target = ideal;
        foot.targetNormal = foot.contactNormal = b.surfaceUp;
      }
    }
    pose(d, f);
  }

  void step(const SkeletonDef &d, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &w) override {
    auto &b = f.body;
    ++f.tick;
    f.behaviourClock += dt;
    b.gravityUp = w.gravityUp(b.position);
    V3 centre;
    int pins;
    V3 n = support(f, centre, pins);
    b.surfaceUp = n;
    bool corner = false, missed = false, reaching = false;
    for (int i = 0; i < f.footCount; ++i) {
      corner |= i < 2 && planted(f.feet[i]) &&
                dot(f.feet[i].contactNormal, b.frame.up) < .7f;
      missed |= f.feet[i].state == FootPhase::Missed;
      reaching |= f.feet[i].state == FootPhase::Reaching;
    }
    V3 oldUp = b.frame.up;
    V3 roll = cross(oldUp, n);
    float sine = len(roll);
    if (sine > 1e-6f) {
      V3 axis = roll * (1.f / sine);
      float angle = std::atan2(sine, dot(oldUp, n)) *
                    (1 - std::exp(-(corner ? 14 : 8) * dt));
      b.frame.up = cliff_flight::rotateAroundAxis(oldUp, axis, angle);
      b.frame.forward =
          cliff_flight::rotateAroundAxis(b.frame.forward, axis, angle);
    }
    V3 heading =
        normalized(tangent(intent.desiredFacing, b.frame.up), b.frame.forward);
    float yaw = std::atan2(dot(cross(b.frame.forward, heading), b.frame.up),
                           dot(b.frame.forward, heading));
    float turn = std::clamp(yaw, -4.f * dt, 4.f * dt);
    b.frame.forward =
        cliff_flight::rotateAroundAxis(b.frame.forward, b.frame.up, turn);
    b.frame.orthonormalize();
    b.facing = b.frame.forward;
    b.angularVelocity =
        cross(oldUp, b.frame.up) * (1.f / dt) + b.frame.up * (turn / dt);

    float speed = len(intent.desiredVelocity) * (missed ? .5f : 1.f);
    if (reaching)
      speed = std::min(speed, .6f);
    V3 ride = n;
    // In a concave corner, continuing to spring toward the floor cancels
    // the climb. Transfer the body spring to the face the leading feet hold
    // once that face reaches the torso. Rear feet can then unload in order.
    for (int i = 0; i < 4 && i < f.footCount; ++i) {
      const auto &foot = f.feet[i];
      if (!planted(foot) || dot(foot.contactNormal, n) > .96f ||
          dot(foot.contactNormal, intent.desiredFacing) >= -.025f)
        continue;
      Hit wall =
          w.ray(b.position, foot.contactNormal * -1.f, d.standHeight + .055f);
      if (wall.hit && dot(wall.normal, foot.contactNormal) > .95f) {
        ride = wall.normal;
        break;
      }
    }
    V3 desired = normalized(tangent(intent.desiredVelocity, ride),
                            normalized(tangent(n, ride), b.facing)) *
                 speed;
    V3 prev = b.velocity;
    if (pins) {
      Hit floor =
          w.ray(b.position + ride * .05f, ride * -1.f, d.standHeight + .25f);
      float height = dot(b.position - centre, ride);
      if (floor.hit && floor.surface != cliff_flight::SurfaceKind::Water)
        height = dot(b.position - floor.point, ride);
      float normalV = dot(b.velocity, ride);
      float spring = 324.f * (d.standHeight - height) - 28.8f * normalV;
      b.velocity = cliff_flight::lerp(tangent(b.velocity, ride), desired,
                                      1 - std::exp(-15.f * dt)) +
                   ride * (normalV + spring * dt);
    } else {
      b.velocity = b.velocity - b.gravityUp * (g * dt);
    }
    // Keep the torso outside a newly encountered face while the rear legs
    // still support it on the floor. The projected approach becomes a climb.
    if (pins && speed > .001f) {
      V3 travel = normalized(desired, b.frame.forward);
      Hit ahead = w.ray(b.position, travel, d.standHeight * 1.6f);
      if (ahead.hit && dot(ahead.normal, travel) < -.1f) {
        float gap = dot(b.position - ahead.point, ahead.normal);
        float inward = dot(b.velocity, ahead.normal);
        float limit = (d.standHeight - gap) * 12.f;
        if (inward < limit)
          b.velocity = b.velocity + ahead.normal * (limit - inward);
      }
    }
    if (!pins && dot(b.velocity, b.gravityUp) < 0.f) {
      // Detached pads cannot sustain a climb. Sweep the falling thorax so a
      // long fall can land and replant instead of tunnelling through the floor.
      float fall = -dot(b.velocity, b.gravityUp) * dt;
      Hit landing = w.ray(b.position, b.gravityUp * -1.f, d.standHeight + fall);
      if (landing.hit && dot(landing.normal, b.gravityUp) > .5f &&
          landing.surface != SurfaceKind::Water) {
        b.position = landing.point + landing.normal * d.standHeight;
        b.velocity = tangent(b.velocity, landing.normal);
        b.surfaceUp = b.frame.up = landing.normal;
        b.frame.orthonormalize();
      }
    }
    b.position = b.position + b.velocity * dt;
    constrainStance(d, f);

    float run = std::clamp((speed - .3f) / .7f, 0.f, 1.f);
    float duty = .62f - .07f * run;
    cycle_ = (.2f + .12f * run) / std::max(.05f, speed);
    gait_ += dt / cycle_;
    gait_ -= std::floor(gait_);
    V3 lead = tangent(b.velocity, n) * ((1.f - .5f * duty) * cycle_) +
              (tangent(b.velocity, n) - desired) * .05f;
    for (int i = 0; i < f.footCount; ++i) {
      float phase = gait_ + ((i / 2 + i % 2) % 2) * .5f;
      f.feet[i].phase = phase - std::floor(phase);
      swing(d, f, w, i, lead, (1.f - duty) * cycle_, speed > .005f);
    }
    // The contact patch spreads a constraint impulse over its settling time.
    padAcceleration_ =
        cliff_flight::lerp(padAcceleration_, (b.velocity - prev) * (1.f / dt),
                           1.f - std::exp(-18.f * dt));
    distributeLoads(d, f, padAcceleration_);
    pose(d, f);
  }

  void stepToward(const SkeletonDef &d, CreatureFrame &f,
                  const CreatureWorld &w, V3 waypoint, float speed = .4f) {
    const auto &b = f.body;
    V3 delta = waypoint - (b.position - b.surfaceUp * d.standHeight);
    V3 heading = normalized(tangent(delta, b.surfaceUp), b.facing);
    Intent intent{};
    intent.desiredFacing = heading;
    // Keep the out-of-plane component until the drive selects its support
    // face. Projecting twice at a concave corner removes the climb command.
    intent.desiredVelocity = normalized(delta, heading) * std::min(speed, len(delta) * 3.f);
    step(d, f, intent, w);
  }

  void stepCourse(const SkeletonDef &d, CreatureFrame &f,
                  const CreatureWorld &w, const std::vector<V3> &waypoints,
                  size_t &waypoint, float speed = .4f) {
    if (waypoints.empty()) {
      stepToward(d, f, w, f.body.position - f.body.surfaceUp * d.standHeight,
                 0);
      return;
    }
    waypoint = std::min(waypoint, waypoints.size() - 1);
    V3 surface = f.body.position - f.body.surfaceUp * d.standHeight;
    if (waypoint + 1 < waypoints.size() &&
        len(surface - waypoints[waypoint]) < d.bodyLength)
      ++waypoint;
    if (f.behaviour != uint16_t(waypoint)) {
      f.behaviour = uint16_t(waypoint);
      f.behaviourClock = 0;
    }
    if (waypoint + 1 == waypoints.size() && len(surface - waypoints.back()) < .09f)
      speed = 0;
    stepToward(d, f, w, waypoints[waypoint], speed);
  }
};

} // namespace creature
