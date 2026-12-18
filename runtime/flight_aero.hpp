#pragma once
#include "world_seed.hpp"
#include "flight_shader.hpp"
#include "flight_state.hpp"

namespace cliff_flight {
struct FlightTransition {
  enum class Event {
    None,
    CaughtBark,
    LandedShelf,
    LandedGround,
    SplashedWater,
    HitBoundary
  };
  Event event = Event::None;
  V3 impactVel{};
  V3 impactPoint{};
  V3 impactNormal{0, 1, 0};
  int treeIdx = -1;
  SurfaceKind surface = SurfaceKind::None;
};

namespace aero {
struct Approach {
  float distance = 4.f;
  V3 point{}, normal{};
  SurfaceKind surface = SurfaceKind::None;
  int tree = -1;
};

inline int treeAt(V3 point) {
  for (int i = 0; i < 2; ++i) {
    auto p = perch(i);
    if (std::hypot(point.x - p.center.x, point.z - p.center.z) <
        p.radius + 1.6f)
      return i;
  }
  return -1;
}

inline Approach probe(const RunnerState &s, V3 dir, const ContactMesh *mesh) {
  Approach closest;
  for (int i = 0; i < 2; ++i) {
    if (s.releaseTime > 0 && s.tree == i)
      continue;
    auto p = perch(i);
    V3 d = s.pos - p.center;
    if (dir.y < -.001f) {
      float t = -d.y / dir.y;
      V3 hit = d + dir * t;
      if (t >= 0 && t <= closest.distance &&
          std::hypot(hit.x, hit.z) <= p.radius)
        closest = {t, p.center + hit, {0, 1, 0}, SurfaceKind::Shelf, i};
    }
    float a = dir.x * dir.x + dir.z * dir.z;
    float b = dir.x * d.x + dir.z * d.z;
    float c = d.x * d.x + d.z * d.z - p.radius * p.radius;
    float discr = b * b - a * c;
    if (a > 1e-5f && b < 0 && discr >= 0) {
      float t = (-b - std::sqrt(discr)) / a;
      V3 hit = d + dir * t;
      if (t >= 0 && t <= closest.distance && hit.y <= 0)
        closest = {t, p.center + hit, safeUnit({hit.x, 0, hit.z}),
                   SurfaceKind::Bark, i};
    }
  }
  if (!mesh)
    return closest;

  // A segment/triangle intersection sees even narrow forks between sample
  // points.
  V3 end = s.pos + dir * closest.distance;
  for (int x = ContactMesh::cell(std::min(s.pos.x, end.x));
       x <= ContactMesh::cell(std::max(s.pos.x, end.x)); ++x) {
    for (int z = ContactMesh::cell(std::min(s.pos.z, end.z));
         z <= ContactMesh::cell(std::max(s.pos.z, end.z)); ++z) {
      auto cell = mesh->cells.find({x, z});
      if (cell == mesh->cells.end())
        continue;
      for (auto index : cell->second) {
        const auto &f = mesh->faces[index];
        if (std::min(end.y, s.pos.y) > std::max({f.a.y, f.b.y, f.c.y}) ||
            std::max(end.y, s.pos.y) < std::min({f.a.y, f.b.y, f.c.y}))
          continue;
        float facing = dot(dir, f.normal);
        if (std::abs(facing) < .0001f)
          continue;
        float t = dot(f.a - s.pos, f.normal) / facing;
        if (t < 0 || t >= closest.distance)
          continue;
        V3 hit = s.pos + dir * t;
        if (dot(cross(f.b - f.a, hit - f.a), f.normal) < 0 ||
            dot(cross(f.c - f.b, hit - f.b), f.normal) < 0 ||
            dot(cross(f.a - f.c, hit - f.c), f.normal) < 0)
          continue;
        int tree = f.bark ? treeAt(hit) : -1;
        if (f.bark && s.releaseTime > 0 && tree == s.tree)
          continue;
        closest = {t, hit, f.normal * (facing > 0 ? -1.f : 1.f),
                   f.bark ? SurfaceKind::Bark : SurfaceKind::Rock, tree};
      }
    }
  }
  return closest;
}

inline void stepBeat(RunnerState &s, Input in) {
  if (in.beat && !s.flapping) {
    s.flapping = true;
    s.phase = 0;
  }
  s.effort += (float(s.flapping) - s.effort) * dt * (s.flapping ? 20.f : 10.f);
  s.spread += (1.f - s.spread) * dt * 17.f;
  if (s.flapping) {
    s.phase += dt * 2 * pi * 2.15f;
    if (s.phase >= 2 * pi) {
      s.phase = std::fmod(s.phase, 2 * pi);
      s.flapping = in.beat;
    }
  }
  s.stroke = s.effort * std::max(0.f, std::sin(s.phase));
}

inline void stepAirframe(RunnerState &s, Input in, float time, float wind) {
  stepBeat(s, in);
  s.air = windAt(s.pos, time, wind);
  V3 relative = s.velocity - s.air;
  s.speed = length(relative);
  V3 flow = safeUnit(relative, s.forward());
  V3 right = s.right();
  s.braking += (float(in.flare) - s.braking) * dt * 9.f;
  float tuck = !in.flare && !s.flapping ? ease((-in.pitch - .15f) / .43f) *
                                              ease((s.speed - 9.f) / 4.f)
                                        : 0.f;
  s.wingSweep += (tuck - s.wingSweep) * dt * (tuck > s.wingSweep ? 3.8f : 16.f);

  float flowPitch = std::asin(clampUnit(flow.y));
  float command =
      .015f + (in.pitch < 0 ? .80f : .60f) * in.pitch + .43f * s.braking;
  float trim = command + .11f * (flowPitch - command) - .12f * s.separation;
  float stiffness = 32.f + std::min(26.f, 1.7f * s.speed);
  s.pitchRate += ((trim - s.pitch) * stiffness -
                  1.55f * std::sqrt(stiffness) * s.pitchRate) *
                 dt;
  s.pitch += s.pitchRate * dt;
  float alpha = s.pitch - flowPitch;
  float stall = ease((alpha - .34f) / .47f);
  s.separation +=
      (stall - s.separation) * dt * (stall > s.separation ? 16.f : 8.f);

  // At toe-off sample the span the wings are opening into. Once deployed,
  // the two aerodynamic probes follow the actual articulated spars.
  V3 span = s.frame.right * .75f;
  float deployed = ease(s.spread);
  V3 leftTip = lerp(s.pos - span, wingTipWorld(s, -1.f), deployed);
  V3 rightTip = lerp(s.pos + span, wingTipWorld(s, 1.f), deployed);
  s.gustRoll = windAt(leftTip, time, wind).y - windAt(rightTip, time, wind).y;
  float rollTarget = 1.12f * in.bank + .46f * s.gustRoll;
  float buffet = s.separation *
                 (std::sin(time * 67.f) + .42f * std::sin(time * 91.f + .7f));
  s.rollRate += ((rollTarget - s.bank) * (19.f + 9.f * s.wingSweep) -
                 s.rollRate * 5.2f + 1.6f * buffet) *
                dt;
  s.bank += s.rollRate * dt;
  float slip = dot(flow, right);
  s.yaw += (std::sin(s.bank) * std::min(s.load, 2.f) * planet::world.gravity /
                std::max(4.f, s.speed) +
            slip * 1.8f) *
           dt;
  V3 across = safeUnit(cross(flow, {0, 1, 0}), right);
  V3 liftAxis = safeUnit(cross(across, flow) * std::cos(s.bank) +
                         across * std::sin(s.bank));

  float clearance = s.pos.y - sea;
  bool overWater = clearance > .16f && clearance < 1.35f &&
                   outcrop_terrain::height(s.pos.x, s.pos.z) < sea;
  s.groundEffect = overWater ? ease((1.35f - clearance) / 1.19f) : 0;
  s.skimSpray =
      overWater ? ease((.55f - clearance) / .39f) * ease((s.speed - 6.f) / 4.f)
                : 0;

  float lift = std::clamp(.64f + 3.1f * alpha, -.8f, 1.65f) *
               (1.f - .65f * s.separation);
  float recovery = s.effort * std::max(0.f, -std::sin(s.phase));
  float q = .145f * planet::world.seed.atmosphereDensity * s.speed * s.speed;
  float parasitic =
      .077f * (1.f - .27f * s.wingSweep) * (1.f - .18f * recovery);
  float induced = .068f * lift * lift * (1.f - .36f * s.wingSweep) *
                  (1.f - .15f * s.groundEffect);
  float drag = parasitic + induced + .62f * s.separation + .86f * s.braking;
  float sail =
      q * lift * (1.f - .19f * s.wingSweep) * (1.f + .28f * s.groundEffect);
  float bite = planet::world.seed.atmosphereDensity == 1.f
                   ? 1.f
                   : std::sqrt(planet::world.seed.atmosphereDensity);
  float support = sail + 21.f * s.stroke * bite;
  s.load = std::max(0.f, support / planet::world.gravity);
  V3 acceleration = liftAxis * support - flow * (q * drag) +
                    s.forward() * (15.5f * s.stroke * bite) -
                    right * (slip * s.speed * .8f * planet::world.seed.atmosphereDensity) +
                    V3{0, -planet::world.gravity, 0};
  s.velocity = s.velocity + acceleration * dt;
  float pose = s.pitch + .34f * ease(s.releaseTime / .5f) +
               .12f * s.effort * std::sin(s.phase - .45f);
  s.bodyPitchRate +=
      ((pose - s.bodyPitch) * 195.f - s.bodyPitchRate * 17.f) * dt;
  s.bodyPitch += s.bodyPitchRate * dt;
  s.bodyYaw +=
      std::remainder(s.yaw - s.bodyYaw, 2 * pi) * (1.f - std::exp(-13.f * dt));
  s.frame = BodyFrame::fromYawPitchBank(s.bodyYaw, s.bodyPitch, s.bank);
  s.rig.wingAero = {s.wingSweep, std::clamp((s.load - .8f) * .65f, -.3f, 1.5f),
                    s.separation};
  s.wingTrim +=
      (clampUnit(.74f * in.bank + .36f * s.gustRoll) - s.wingTrim) * dt * 10.f;
  s.tailTurn += (s.wingTrim * .55f + s.bank * .60f - s.tailTurn) * dt * 4.1f;
}

inline void stepHop(RunnerState &s, Input in, float time, float wind) {
  s.air = windAt(s.pos, time, wind);
  s.flapping = false;
  s.effort = 0.f;
  s.stroke = 0.f;
  s.braking += (float(in.flare) - s.braking) * dt * 8.f;
  s.wingSweep += (0.f - s.wingSweep) * dt * 10.f;
  s.separation += (0.f - s.separation) * dt * 10.f;
  s.groundEffect = 0.f;
  s.skimSpray = 0.f;
  s.gustRoll = 0.f;
  s.load = 0.f;

  // Wings stay folded with a subtle balance flare during athletic leaps.
  float spreadTarget =
      .18f + .10f * ease(std::abs(in.bank) + std::max(0.f, -s.velocity.y) / 6.f);
  s.spread += (spreadTarget - s.spread) * dt * 12.f;

  // Subtle air control so leaps can be guided onto boulders or cliff faces.
  V3 steerFwd = in.cameraRelative
                    ? V3{std::sin(in.cameraYaw), 0.f, -std::cos(in.cameraYaw)}
                    : s.forward();
  V3 steerRight = in.cameraRelative
                      ? V3{std::cos(in.cameraYaw), 0.f, std::sin(in.cameraYaw)}
                      : s.right();
  float bankTarget = 0.f;
  if (in.cameraRelative) {
    V3 wish = steerFwd * in.pitch + steerRight * in.bank;
    float wishLen = length(wish);
    float wishMag = std::min(1.f, wishLen);
    if (wishMag > .08f) {
      V3 wishDir = wish * (1.f / wishLen);
      float targetYaw = std::atan2(wishDir.x, -wishDir.z);
      float dyaw = std::remainder(targetYaw - s.yaw, 2 * pi);
      s.yaw += std::clamp(dyaw, -2.2f * dt, 2.2f * dt) * wishMag;
      s.velocity = s.velocity + wishDir * (3.6f * wishMag * dt);
      bankTarget = std::clamp(dot(wishDir, s.right()) * .32f * wishMag, -.35f, .35f);
    }
  } else {
    s.yaw += in.bank * 1.9f * dt;
    V3 airNudge = s.forward() * (in.pitch * 3.4f) + s.right() * (in.bank * 2.2f);
    s.velocity = s.velocity + airNudge * dt;
    bankTarget = std::clamp(in.bank * .32f, -.35f, .35f);
  }

  // Crisp athletic ballistic arc: gravity ~10.8 m/s^2, low air drag.
  float dragRate = in.flare ? 1.1f : .22f;
  V3 dragAccel = {-s.velocity.x * dragRate, -s.velocity.y * .08f,
                  -s.velocity.z * dragRate};
  s.velocity = s.velocity + (V3{0.f, -10.8f * (planet::world.gravity / 9.81f), 0.f} + dragAccel) * dt;
  s.speed = length(s.velocity);

  // Smooth forward-pitched arc orientation (nose-up on rise, reaching down on drop).
  float hSpd = std::hypot(s.velocity.x, s.velocity.z);
  float arcPitch =
      std::clamp(std::atan2(s.velocity.y, std::max(hSpd, 2.8f)) * .85f, -.62f, .52f);
  s.pitchRate += ((arcPitch - s.pitch) * 48.f - 10.f * s.pitchRate) * dt;
  s.pitch += s.pitchRate * dt;
  s.bodyPitchRate +=
      ((s.pitch - s.bodyPitch) * 140.f - 16.f * s.bodyPitchRate) * dt;
  s.bodyPitch += s.bodyPitchRate * dt;
  s.rollRate += ((bankTarget - s.bank) * 26.f - 7.5f * s.rollRate) * dt;
  s.bank += s.rollRate * dt;
  s.bodyYaw +=
      std::remainder(s.yaw - s.bodyYaw, 2 * pi) * (1.f - std::exp(-14.f * dt));
  s.frame = BodyFrame::fromYawPitchBank(s.bodyYaw, s.bodyPitch, s.bank);
  s.rig.wingAero = {0.f, 0.f, 0.f};
  s.wingTrim += (clampUnit(s.bank * 1.4f) - s.wingTrim) * dt * 10.f;
  s.tailTurn += (s.bank * .75f - s.tailTurn) * dt * 5.5f;
}
} // namespace aero

inline FlightTransition stepFlight(RunnerState &s, Input in, float time,
                                   float wind, const ContactMesh *obstacles) {
  using Event = FlightTransition::Event;
  s.surfaceKind = SurfaceKind::None;

  if (s.hopping) {
    s.hopTime += dt;
    bool beatUnfold =
        (in.beat && s.hopTime > .16f) || (in.beat && !s.beatHeld);
    bool fallUnfold = false;
    if (s.velocity.y < -6.8f) {
      bool openClearance = (s.pos.y - floorAt(s.pos)) > 1.8f;
      if (openClearance && obstacles) {
        auto below = aero::probe(s, {0.f, -1.f, 0.f}, obstacles);
        if (below.surface != SurfaceKind::None && below.distance < 1.8f)
          openClearance = false;
      }
      fallUnfold = openClearance;
    }
    if (beatUnfold || fallUnfold) {
      s.hopping = false;
      s.hopTime = 0.f;
      s.spread = 1.f;
      s.flapping = true;
      s.phase = .25f;
      s.effort = std::max(s.effort, .85f);
      s.stroke = s.effort * std::sin(s.phase);
      s.releaseTime = std::max(s.releaseTime, .35f);
      s.cameraShake = std::max(s.cameraShake, .32f);
      float liftKick = 1.8f + 1.4f * ease((-s.velocity.y - 2.f) / 6.f);
      s.velocity = s.velocity + s.forward() * 1.4f + V3{0.f, liftKick, 0.f};
      float spd = length(s.velocity);
      s.pitch = spd > .5f ? std::asin(clampUnit(s.velocity.y / spd)) + .08f : .1f;
      s.pitchRate = 0.f;
      s.emitVocal(1);
    }
  }

  if (s.hopping)
    aero::stepHop(s, in, time, wind);
  else
    aero::stepAirframe(s, in, time, wind);

  V3 next = s.pos + s.velocity * dt;
  V3 direction = safeUnit(s.velocity, s.forward());
  auto ahead = aero::probe(s, direction, obstacles);
  bool landing = ahead.surface == SurfaceKind::Shelf ||
                 ahead.surface == SurfaceKind::Bark ||
                 (ahead.surface == SurfaceKind::Rock &&
                  (ahead.normal.y <= .75f || s.velocity.y < 0.f));
  if (landing)
    s.landingTarget = ahead.point;
  float reach = landing ? ease(1.f - ahead.distance / 4.f) : 0.f;
  s.landingAnticipation += (reach - s.landingAnticipation) * dt * 16.f;

  // Use the actual incoming world velocity for the grab and pendulum. Wind
  // changes sail load and grip airspeed, but the bark is fixed in the world.
  auto stop = [&](Event event, Contact contact, SurfaceKind surface, int tree,
                  V3 point, V3 normal) {
    bool wasHopping = s.hopping;
    FlightTransition transition{event,  s.velocity, point,
                                normal, tree,       surface};
    s.tree = tree;
    s.surfaceKind = surface;
    s.contact = contact;
    s.velocity = {};
    s.hopping = false;
    s.hopTime = 0.f;
    if (event == Event::CaughtBark || event == Event::LandedShelf) {
      s.lastCatch = wasHopping ? .22f : .45f;
      s.impact = std::clamp(s.speed / 11.f, wasHopping ? .18f : .28f, 1.f);
      s.cameraShake = s.impact * (wasHopping ? .35f : .65f);
      s.gripNormal = normal;
      if (event == Event::CaughtBark)
        s.yaw = std::atan2(-normal.x, normal.z);
    }
    return transition;
  };
  auto canGrip = [&](V3 normal) {
    return (in.flare && s.speed < 14.5f) ||
           (s.speed < 8.5f && dot(direction, normal) < -.25f);
  };
  for (int i = 0; i < 2; ++i) {
    auto p = perch(i);
    if ((s.releaseTime > 0 && s.tree == i) || next.y > p.center.y + .16f)
      continue;
    V3 radial{next.x - p.center.x, 0, next.z - p.center.z};
    float radius = length(radial);
    if (radius > p.radius + .10f)
      continue;
    if (s.pos.y >= p.center.y + .11f && s.velocity.y <= 0) {
      s.pos = {next.x, p.center.y + .16f, next.z};
      return stop(Event::LandedShelf, Contact::Shelf, SurfaceKind::Shelf, i,
                  {next.x, p.center.y, next.z}, {0, 1, 0});
    }
    V3 normal = safeUnit(radial, s.forward() * -1.f);
    V3 point{p.center.x + normal.x * p.radius, next.y,
             p.center.z + normal.z * p.radius};
    next = point + normal * .15f;
    if (s.hopping || canGrip(normal)) {
      s.pos = next;
      return stop(Event::CaughtBark, Contact::Bark, SurfaceKind::Bark, i, point,
                  normal);
    }
    s.velocity =
        s.velocity - normal * (1.22f * std::min(0.f, dot(s.velocity, normal)));
    break;
  }

  if (obstacles) {
    auto hit = obstacles->query(next, .15f);
    // The centre can cross a thin facet in a single high-speed step.
    if (ahead.surface != SurfaceKind::None &&
        ahead.distance <= length(s.velocity) * dt)
      hit = {ahead.point, ahead.normal, ahead.surface == SurfaceKind::Bark,
             true};
    if (hit.found) {
      if (dot(hit.normal, s.pos - hit.point) < 0)
        hit.normal = hit.normal * -1.f;
      int tree = hit.bark ? aero::treeAt(hit.point) : -1;
      next = hit.point + hit.normal * .151f;
      bool locked = s.releaseTime > 0 && tree == s.tree;
      if (s.hopping) {
        bool leavingTakeoffWall =
            !hit.bark && s.hopTime < .10f && dot(s.velocity, hit.normal) > .1f;
        if (hit.normal.y < .65f && !(hit.bark && locked) &&
            !leavingTakeoffWall) {
          s.pos = next;
          return stop(Event::CaughtBark, Contact::Bark,
                      hit.bark ? SurfaceKind::Bark : SurfaceKind::Rock, tree,
                      hit.point, hit.normal);
        }
        if (hit.normal.y >= .65f && dot(s.velocity, hit.normal) < 0) {
          s.pos = next;
          if (hit.bark && tree >= 0 && hit.normal.y > .80f &&
              std::abs(hit.point.y - perch(tree).center.y) < .18f)
            return stop(Event::LandedShelf, Contact::Shelf, SurfaceKind::Shelf,
                        tree, hit.point, hit.normal);
          return stop(Event::LandedGround, Contact::Ground,
                      hit.bark ? SurfaceKind::Bark : SurfaceKind::Rock, -1,
                      hit.point, hit.normal);
        }
      } else {
        if (hit.bark && !locked && canGrip(hit.normal)) {
          s.pos = next;
          if (tree >= 0 && hit.normal.y > .80f &&
              std::abs(hit.point.y - perch(tree).center.y) < .18f)
            return stop(Event::LandedShelf, Contact::Shelf, SurfaceKind::Shelf,
                        tree, hit.point, hit.normal);
          return stop(Event::CaughtBark, Contact::Bark, SurfaceKind::Bark, tree,
                      hit.point, hit.normal);
        }
        if (!hit.bark && hit.normal.y <= .75f && canGrip(hit.normal)) {
          s.pos = next;
          return stop(Event::CaughtBark, Contact::Bark, SurfaceKind::Rock, -1,
                      hit.point, hit.normal);
        }
        if (!hit.bark && hit.normal.y > .75f && dot(s.velocity, hit.normal) < 0) {
          s.pos = next;
          return stop(Event::LandedGround, Contact::Ground, SurfaceKind::Rock,
                      -1, hit.point, hit.normal);
        }
      }
      s.velocity =
          s.velocity -
          hit.normal * (1.18f * std::min(0.f, dot(s.velocity, hit.normal)));
    }
  }
  s.pos = next;
  if (next.z > 89.f || next.z < -635.f || std::abs(next.x) > 621.f) {
    V3 normal = std::abs(next.x) > 621.f ? V3{next.x > 0 ? -1.f : 1.f, 0, 0}
                                         : V3{0, 0, next.z > 89.f ? -1.f : 1.f};
    return stop(Event::HitBoundary, Contact::Boundary, SurfaceKind::None, -1,
                next, normal);
  }
  float floor = floorAt(next);
  if (next.y <= floor + .16f &&
      !(s.hopping && s.hopTime < .05f && s.velocity.y > 0.f)) {
    bool water = outcrop_terrain::height(next.x, next.z) < sea;
    s.pos.y = floor + .16f;
    V3 n = water ? V3{0, 1, 0}
                 : safeUnit({floorAt(next - V3{.1f, 0, 0}) -
                                 floorAt(next + V3{.1f, 0, 0}),
                             .2f,
                             floorAt(next - V3{0, 0, .1f}) -
                                 floorAt(next + V3{0, 0, .1f})});
    if (!water && s.hopping && n.y < .65f) {
      V3 hitPt{next.x, floor, next.z};
      s.pos = hitPt + n * .151f;
      return stop(Event::CaughtBark, Contact::Bark, SurfaceKind::Rock, -1,
                  hitPt, n);
    }
    return stop(water ? Event::SplashedWater : Event::LandedGround,
                water ? Contact::Water : Contact::Ground,
                water ? SurfaceKind::Water : SurfaceKind::Ground, -1,
                {next.x, floor, next.z}, n);
  }
  return {};
}

inline void updateWingtips(RunnerState &s) {
  s.wingTipL = wingTipWorld(s, -1.f);
  s.wingTipR = wingTipWorld(s, 1.f);
}

inline void stepCamera(RunnerState &s, const ContactMesh *obstacles) {
  bool wingedFlight = s.contact == Contact::Air && !s.hopping;
  bool hopping = s.contact == Contact::Air && s.hopping;
  s.cameraCarry = lerp(s.cameraCarry, s.velocity, dt * 5.3f);

  V3 horizVel{s.velocity.x, 0.f, s.velocity.z};
  float hSpeed = length(horizVel);
  float runSpeed = (hopping || s.contact == Contact::Water)
                       ? std::max(s.groundSpeed, hSpeed)
                       : s.groundSpeed;

  float climbBlend = 0.f;
  if (!wingedFlight && !hopping &&
      (s.contact == Contact::Bark ||
       (s.contact == Contact::Ground && s.gripNormal.y < .85f))) {
    climbBlend = ease((.85f - s.gripNormal.y) / .48f);
  }

  float lensTarget =
      wingedFlight ? s.speed : (.35f * runSpeed * (1.f - climbBlend));
  s.lensSpeed += (lensTarget - s.lensSpeed) * dt * 3.8f;

  // Toe-off and first paw contact each kick the boom once.
  if (wingedFlight && s.releaseTime == .5f)
    s.cameraShake = std::max(s.cameraShake, .48f);
  else if (s.lastCatch < .45f)
    s.cameraShake *= std::exp(-dt * 12.f);
  if (s.cameraShake < 1e-4f)
    s.cameraShake = 0.f;

  // Crisp damped multi-axis micro-impulse (stateless, deterministic from decay).
  float shakeY = 0.f, shakeLat = 0.f, shakeRoll = 0.f;
  if (s.cameraShake > 0.f) {
    float shake = std::clamp(s.cameraShake, 0.f, 1.f);
    float phi = -std::log(std::max(shake, 1e-4f));
    shakeY = (-.052f + .022f * std::sin(phi * 3.6f)) * shake;
    shakeLat = .032f * std::cos(phi * 4.9f) * shake;
    shakeRoll = .026f * std::sin(phi * 4.4f + .9f) * shake;
  }

  float rollTarget =
      (wingedFlight ? std::clamp(s.bank * .14f, -.18f, .18f) : 0.f) + shakeRoll;
  s.cameraRoll +=
      (rollTarget - s.cameraRoll) * dt * (s.cameraShake > .02f ? 14.f : 6.f);

  // Track manual orbit idle time; ground/shelf/water/climb angles persist
  // indefinitely, and winged flight waits 2.8s before gently recentering so
  // free-look works smoothly in both running and flight.
  if (s.orbiting)
    s.orbitIdle = 0.f;
  else
    s.orbitIdle = std::min(s.orbitIdle + dt, 60.f);

  if (wingedFlight && !s.orbiting && s.orbitIdle > 2.8f) {
    float center = std::exp(-dt * 1.1f);
    s.orbitYaw = std::remainder(s.orbitYaw, 2 * pi) * center;
    s.orbitPitch *= center;
  }

  V3 direction = s.forward();
  V3 arm{};
  V3 focus{};

  if (wingedFlight) {
    if (s.speed > 3.f)
      direction = safeUnit(direction * .64f +
                               unit({s.velocity.x, 0.f, s.velocity.z}) * .36f,
                           direction);
    float range = 1.46f + .036f * std::min(s.lensSpeed, 24.f);
    float sag = .06f * ease((s.load - 1.2f) / 1.7f);
    float height =
        .62f + .31f * s.spread + .12f * s.braking - sag + shakeY;
    arm = direction * -range + s.right() * (.38f - .21f * s.bank + shakeLat) +
          V3{0.f, height, 0.f};
  } else {
    float sprintT = ease((runSpeed - .6f) / 4.8f);
    float lookT = ease((runSpeed - .35f) / 5.0f);
    V3 groundDir = direction;
    if (hSpeed > .45f) {
      float velW = (hopping ? .30f : .24f) * ease((hSpeed - .45f) / 3.2f);
      groundDir =
          safeUnit(groundDir * (1.f - velW) + horizVel * (velW / hSpeed),
                   groundDir);
    }
    float orbitMag = std::abs(std::remainder(s.orbitYaw, 2 * pi));
    float sideFade = 1.f - ease((orbitMag - .12f) / .30f);
    float sideFraming = ease((orbitMag - .20f) / .45f);
    float groundRange = 1.22f + .30f * sprintT + (hopping ? .08f : 0.f);
    float groundHeight =
        (hopping ? .48f : .44f) + .04f * sprintT + shakeY;
    float groundSide = (.08f - .18f * s.bank) * sideFade + shakeLat;
    V3 groundArm = groundDir * -groundRange + s.right() * groundSide +
                   V3{0.f, groundHeight, 0.f};

    float groundLead = (.08f + .34f * lookT) * (1.f - .65f * sideFraming);
    float latSpeed = dot(horizVel, s.right());
    float turnPeek =
        std::clamp(s.bank * .26f + latSpeed * .045f, -.24f, .24f) *
        (.25f + .75f * sprintT) * (1.f - .75f * sideFraming);
    V3 groundFocus =
        s.pos + groundDir * groundLead + s.right() * (turnPeek + shakeLat * .35f) +
        V3{0.f, .065f + .09f * std::sin(s.pitch) + shakeY * .30f, 0.f};

    if (climbBlend > 1e-4f) {
      // Smoothly damped climb-direction intent from torso pitch and vertical velocity.
      float climbIntent =
          clampUnit(.55f * clampUnit(s.frame.forward.y) +
                    .45f * clampUnit(s.cameraCarry.y / 1.8f));
      float upT = ease(climbIntent);
      float downT = ease(-climbIntent);
      V3 outside =
          safeUnit({s.gripNormal.x, 0.f, s.gripNormal.z}, groundDir * -1.f);
      V3 wallRight = safeUnit(cross({0.f, 1.f, 0.f}, outside), s.right());
      float climbDist = 1.32f + .08f * upT;
      float climbSide = .48f + .06f * (1.f - .4f * upT) + shakeLat;
      float climbEyeY = .26f - .20f * upT + .22f * downT + shakeY;
      V3 climbArm =
          outside * climbDist + wallRight * climbSide + V3{0.f, climbEyeY, 0.f};

      float wallLatVel = std::clamp(
          dot({s.cameraCarry.x, 0.f, s.cameraCarry.z}, wallRight) * .14f, -.24f,
          .24f);
      float climbFocusY = .10f + .32f * upT - .28f * downT + shakeY * .30f;
      V3 climbFocus = s.pos - outside * .08f +
                      wallRight * (wallLatVel + shakeLat * .35f) +
                      V3{0.f, climbFocusY, 0.f};

      arm = lerp(groundArm, climbArm, climbBlend);
      focus = lerp(groundFocus, climbFocus, climbBlend);
    } else {
      arm = groundArm;
      focus = groundFocus;
    }
  }

  float boom = length(arm) * std::clamp(s.cameraZoom, .60f, 2.6f);
  float bearing = std::atan2(arm.x, arm.z) + s.orbitYaw;
  float elevation =
      std::clamp(std::atan2(arm.y, std::hypot(arm.x, arm.z)) + s.orbitPitch,
                 -1.13f, 1.33f);
  arm = V3{std::sin(bearing) * std::cos(elevation), std::sin(elevation),
           std::cos(bearing) * std::cos(elevation)} *
        std::max(boom, .98f);
  auto clearArm = [&](V3 offset) {
    V3 goal = s.pos + offset;
    goal.y = std::max(goal.y, floorAt(goal) + .26f);
    for (int i = 0; i < 2; ++i) {
      auto p = perch(i);
      if (std::hypot(goal.x - p.center.x, goal.z - p.center.z) <
          p.radius + .10f)
        goal.y = std::max(goal.y, p.center.y + .29f);
    }
    offset = goal - s.pos;
    if (obstacles) {
      int samples = std::max(6, int(std::ceil(length(offset) / .17f)));
      for (int i = 1; i <= samples; ++i) {
        if (obstacles->query(s.pos + offset * (float(i) / samples), .095f)
                .found)
          return offset * (float(i - 1) / samples);
      }
    }
    return offset;
  };
  V3 best = clearArm(arm);
  constexpr float angles[]{0, .70f, -.70f, 1.35f, -1.35f, 2.10f, -2.10f, pi};
  if (length(best) < 1.1f) {
    auto detour = [&](int i) {
      return clearArm(rotateAroundAxis(arm, {0, 1, 0}, angles[i]) +
                      V3{0, .22f, 0});
    };
    if (s.cameraDetour) {
      V3 last = detour(s.cameraDetour);
      if (length(last) > length(best))
        best = last;
    }
    for (int i = 1; length(best) < 1.1f && i < int(std::size(angles)); ++i) {
      V3 candidate = detour(i);
      if (length(candidate) > length(best)) {
        best = candidate;
        s.cameraDetour = i;
      }
    }
  } else {
    s.cameraDetour = 0;
  }

  V3 old = s.eye + s.cameraCarry * dt - s.pos;
  float oldAzimuth = std::atan2(old.x, old.z);
  float turn = std::remainder(std::atan2(best.x, best.z) - oldAzimuth, 2 * pi);
  float follow = 1.f - std::exp(-dt * 11.f);
  float azimuth = oldAzimuth + std::clamp(turn * follow, -dt * 6.f, dt * 6.f);
  float radius = std::hypot(old.x, old.z);
  radius += (std::hypot(best.x, best.z) - radius) * follow;
  V3 orbit{radius * std::sin(azimuth), old.y + (best.y - old.y) * follow,
           radius * std::cos(azimuth)};
  V3 reachable = clearArm(orbit);
  if (length(reachable) + .16f < length(orbit)) {
    V3 previous = clearArm(old);
    if (length(previous) > length(reachable))
      reachable = previous;
  }

  constexpr float travel = .233f, clearance = .98f;
  if (length(reachable) < clearance && length(best) >= clearance) {
    // The old shoulder may be entirely hidden after a mantle. Lift the
    // boom over the fork before resuming the preferred clear sightline.
    V3 lifted = clearArm(orbit + V3{0, .38f, 0});
    reachable = length(lifted) >= clearance ? lifted : best;
  }
  V3 wanted = s.pos + safeUnit(reachable, safeUnit(old)) *
                          std::max(clearance, length(reachable));
  V3 move = wanted - s.eye;
  V3 eye =
      s.eye + move * std::min(1.f, travel / std::max(.0001f, length(move)));
  if (length(eye - s.pos) < clearance) {
    V3 offset = s.eye - s.pos;
    // Spend any remaining travel moving around the subject. Cutting a
    // chord inside this radius would leave the camera stuck at one angle.
    float r = length(offset);
    V3 from = safeUnit(offset, safeUnit(old));
    V3 to = safeUnit(wanted - s.pos, from);
    float radial = std::clamp(clearance - r, -travel, travel);
    float newRadius = r + radial;
    V3 axis = cross(from, to);
    float angle =
        std::min(std::atan2(length(axis), dot(from, to)),
                 (travel - std::abs(radial)) / std::max(newRadius, .01f));
    axis = safeUnit(axis, safeUnit(cross(from, {0, 1, 0}), {1, 0, 0}));
    eye = s.pos + rotateAroundAxis(from, axis, angle) * newRadius;
  }
  s.eye = eye;
  if (wingedFlight) {
    float lead = .62f * ease(length(s.eye - s.pos) / 1.5f);
    focus = s.pos + direction * lead + s.right() * (shakeLat * .40f) +
            V3{0.f, .065f + .09f * std::sin(s.pitch) + shakeY * .35f, 0.f};
  }
  s.look = lerp(s.look + s.velocity * dt, focus, 1.f - std::exp(-dt * 16.f));
}
} // namespace cliff_flight
