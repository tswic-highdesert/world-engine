#pragma once
#include "cliff_flight.hpp"

namespace cliff_flight {
// A pilot for the same four controls as the player. Leg changes require wood
// contact inside the destination, so a near miss cannot advance the demo.
struct DemoPilot {
  int leg = 0;
  float shelfTime = -1.f;

  Input controls(const Runner &s, float t) {
    Input in;
    auto island = perch(1).center;
    bool outbound = leg == 0;
    auto dest = perch(outbound ? 1 : 0).center;
    if (s.contact != Contact::Air) {
      bool onWood = s.contact == Contact::Shelf || s.contact == Contact::Bark ||
                    (s.contact == Contact::Ground && s.tree == -1);
      if (!onWood)
        return in;
      if (leg < 2 && std::hypot(dest.x - s.pos.x, dest.z - s.pos.z) < 3.8f) {
        ++leg;
        shelfTime = -1.f;
      }
      if (s.contact == Contact::Bark) {
        in.pitch = 1.f;
        return in;
      }
      if (leg == 2)
        return in;
      if (shelfTime < 0)
        shelfTime = t;
      outbound = leg == 0;
      auto p = perch(outbound ? 0 : 1);
      float radius = std::hypot(s.pos.x - p.center.x, s.pos.z - p.center.z);
      float departure = outbound ? -.14f
                                 : std::atan2(p.center.x - s.pos.x,
                                              s.pos.z - p.center.z - 3.f);
      float error = std::remainder(departure - s.yaw, 2 * pi);
      in.bank = clampUnit(error * 2.3f);
      bool aimed = std::abs(error) < .14f;
      if (aimed && radius < p.radius - .15f)
        in.pitch = .85f;
      bool atLip = radius >= p.radius - .22f;
      in.beat = aimed && (atLip || t - shelfTime >= (outbound ? .65f : .8f));
      return in;
    }

    float dx = dest.x - s.pos.x, dz = dest.z - s.pos.z;
    float range = std::hypot(dx, dz);
    float sign = outbound ? -1.f : 1.f;
    // Look ahead on a bowed path. West of the island the return leg passes
    // through the rising air and leaves room between the flier and the fork.
    float vz = sign * std::max(5.f, std::abs(s.velocity.z));
    float along = s.pos.z - island.z + vz * .15f;
    float u = pi * std::clamp(along / 60.f, 0.f, 1.f);
    float bow = outbound ? 4.7f : -5.2f;
    float offset = (outbound ? .7f : 0.f) + bow * std::sin(u) * std::sin(u);
    float slope = bow * (pi / 60.f) * std::sin(2 * u);
    float curvature = 2 * bow * (pi / 60.f) * (pi / 60.f) * std::cos(2 * u);
    float vx = slope * vz + .40f * (dx + offset);
    float response =
        1.1f + (outbound ? 0.f : .30f * ease(std::abs(s.air.x) / 1.5f));
    float ax = curvature * vz * vz + response * (vx - s.velocity.x);
    in.bank =
        clampUnit(-sign * std::atan(ax / planet::world.gravity) / 1.12f - .23f * s.rollRate);

    float targetY =
        dest.y + (outbound ? -3.1f + .25f * range : -.8f - .20f * range);
    float delta = targetY - s.pos.y;
    in.pitch = clampUnit((outbound ? -.50f : .11f) + delta * .22f -
                         s.velocity.y * .08f);
    in.beat = outbound ? t - shelfTime < 1.0f : delta > -.30f && range > 4.f;
    in.flare = range < (outbound ? 5.1f : 4.7f);
    if (in.flare)
      in.bank *= .22f;
    return in;
  }
};
} // namespace cliff_flight
