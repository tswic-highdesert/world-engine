#pragma once
#include "planet_frame.hpp"
#include <algorithm>
#include <array>

namespace planet::marine {
constexpr double tick = 1. / 120., rho = 1025.;
inline const double &gravity = planet::world.seed.surfaceGravity;
inline double magnitude(Axis v) { return std::sqrt(inner(v, v)); }
struct Basis {
  Axis x{1, 0, 0}, y{0, 1, 0}, z{0, 0, 1};
  Axis apply(Axis a) const { return x * a.x + y * a.y + z * a.z; }
  Axis inverse(Axis a) const { return {inner(x, a), inner(y, a), inner(z, a)}; }
  void advance(Axis omega) {
    x = normalized(x + wedge(omega, x) * tick);
    z = normalized(wedge(x, y + wedge(omega, y) * tick));
    y = wedge(z, x);
  }
};
// The imported swimmers use -Z forward, +Y dorsal. Choose a stable second
// axis even when a current carries an animal straight up or down.
inline Basis swimHeading(Axis velocity) {
  Basis b;
  b.z = normalized(magnitude(velocity) > .0001 ? velocity : Axis{0,0,-1}) * -1.;
  Axis up = std::abs(b.z.y) < .999 ? Axis{0,1,0} : Axis{0,0,1};
  b.x = normalized(wedge(up,b.z));
  b.y = wedge(b.z,b.x);
  return b;
}
struct Fluid {
  double height = 0;
  Axis normal{0, 1, 0}, velocity{};
};
struct Controls {
  double throttle = 0, rudder = 0, planes = 0, ballast = 0, trim = 0;
};
struct Hull {
  bool sub = false, bowClear = false;
  unsigned slamEvents = 0;
  Basis axes;
  Axis pos{}, vel{}, omega{}, reaction{};
  double ballast = 0, pressure = 0, rating = 3.1e6, bowWet = 0, slam = 0,
         wake = 0;
  bool overstressed() const { return pressure > rating; }
  // Six paired sections. The loaded surface vessel displaces half of
  // its section volume at its design waterline. The sub displaces all of it.
  template <class Water> void step(Water &&water, const Controls &control) {
    const double volume = sub ? 84. : 112., halfHeight = sub ? 1.25 : 1.55;
    ballast += std::clamp(control.ballast - ballast, -tick * .06, tick * .06);
    const double mass = rho * volume * (sub ? 1. + .065 * ballast : .5);
    Axis force{0, -mass * gravity, 0}, torque{};
    auto apply = [&](Axis arm, Axis f) {
      force = force + f;
      torque = torque + wedge(arm, f);
    };
    reaction = {};
    double bow = 0, entry = 0, dragWork = 0;
    for (int row = 0; row < 6; ++row)
      for (int side : {-1, 1}) {
        double longitudinal = (row - 2.5) / 2.5;
        Axis arm =
            axes.apply({side * (sub ? .78 : 1.72) *
                            (1. - .3 * longitudinal * longitudinal),
                        sub ? .22 : 0., longitudinal * (sub ? 5.7 : 7.2)});
        Axis point = pos + arm;
        Fluid fluid = water(point);
        double immersion = fluid.height - point.y;
        double wet = std::clamp(.5 + immersion / (2. * halfHeight), 0., 1.);
        Axis relative = vel + wedge(omega, arm) - fluid.velocity;
        Axis v = axes.inverse(relative);
        double scale = wet * rho / 24.;
        Axis drag = axes.apply({-scale * 3.2 * v.x * std::abs(v.x) -
                                    rho * (volume / 12.) * wet * .16 * v.x,
                                -scale * 5.8 * v.y * std::abs(v.y) -
                                    rho * (volume / 12.) * wet * 1.15 * v.y,
                                -scale * .24 * v.z * std::abs(v.z)});
        // Pressure on the forward chine turns incident flow downwards. Lift
        // acts perpendicular to that flow and disappears as the chine dries.
        if (!sub && row < 4 && v.z < -.1 && wet > 0.) {
          Axis inflow = relative * (1. / magnitude(relative));
          Axis lift = axes.y - inflow * inner(axes.y, inflow);
          double incidence = std::clamp(.04 - inner(axes.y, inflow), 0., .32);
          drag = drag + lift * (.5 * rho * v.z * v.z * 2.4 * incidence * wet);
        }
        reaction = reaction - drag * tick;
        apply(arm, drag + Axis{0, rho * gravity * volume * wet / 12., 0});
        if (row == 0) {
          bow += .5 * wet;
          entry += .5 * std::max(0., -inner(relative, fluid.normal));
        }
        dragWork += magnitude(drag);
        if (sub && row == 5) {
          double speed = magnitude(relative);
          if (speed > .01) {
            Axis along = relative * (1. / speed);
            Axis lift = axes.y - along * inner(axes.y, along);
            double cl =
                std::clamp(control.planes - .9 * v.y / speed, -.85, .85);
            apply(arm, lift * (.5 * rho * speed * speed * 1.8 * cl * wet));
            Axis turn = axes.x - along * inner(axes.x, along);
            apply(arm,
                  turn * (.5 * rho * speed * speed * control.rudder * wet));
          }
        }
      }
    if (bow < .22)
      bowClear = true;
    slam = 0.;
    if (!sub && bowClear && bow > .25 && bow > bowWet && entry > .65) {
      slam = std::min((bow - bowWet) * entry * volume * rho / 6.,
                      mass * entry * .08);
      ++slamEvents;
      bowClear = false;
    }
    if (slam > 0)
      apply(axes.z * -6., {0, slam / tick, 0});
    bowWet = bow;
    wake =
        std::min(4., dragWork / (mass * gravity) * 3. + slam / (mass * tick));
    apply(axes.z * 5.,
          axes.z * (-mass * .56 * control.throttle) +
              axes.x *
                  (sub ? 0. : mass * .11 * control.rudder * magnitude(vel)));
    if (sub)
      torque = torque + wedge(axes.z * (control.trim * 2.),
                              {0, -mass * .025 * gravity, 0});
    Axis inertia{mass * 15., mass * 16., mass * 2.2};
    Axis w = axes.inverse(omega),
         L{inertia.x * w.x, inertia.y * w.y, inertia.z * w.z};
    Axis t = axes.inverse(torque) - wedge(w, L);
    omega =
        omega +
        axes.apply({t.x / inertia.x, t.y / inertia.y, t.z / inertia.z}) * tick;
    axes.advance(omega);
    vel = vel + force * (tick / mass);
    pos = pos + vel * tick;
    pressure = rho * gravity * std::max(0., water(pos).height - pos.y);
  }
};

inline double noise(unsigned n) {
  n ^= n >> 16;
  n *= 0x7feb352du;
  n ^= n >> 15;
  n *= 0x846ca68bu;
  n ^= n >> 16;
  return double(n) / 4294967296.;
}
struct Fish {
  Axis p{}, v{};
  double scale = 1;
};
struct School {
  static constexpr int count = 84;
  std::array<Fish, count> fish{};
  Axis home{};
  void seed(Axis center) {
    home = center;
    for (unsigned i = 0; i < count; ++i) {
      Axis p{(noise(9 * i) - .5) * 13., (noise(9 * i + 1) - .5) * 3.,
             (noise(9 * i + 2) - .5) * 5.};
      fish[i] = {center + p, {1.1, 0, -.18}, .68 + .74 * noise(9 * i + 3)};
    }
  }
  void step(double dt, double time, Axis flow, Axis diver, Axis hull,
            double bed) {
    auto old = fish;
    for (int i = 0; i < count; ++i) {
      auto &a = fish[i];
      Axis separation{}, align{}, group{};
      int neighbors = 0;
      for (auto &b : old) {
        Axis d = b.p - a.p;
        double r2 = inner(d, d);
        if (r2 < 1e-9 || r2 > 5.)
          continue;
        separation = separation - d * (.52 / (.08 + r2 * r2));
        align = align + b.v;
        group = group + d;
        ++neighbors;
      }
      Axis target =
          home + Axis{3. * std::sin(.21 * time), .5 * std::sin(.51 * time),
                      2. * std::cos(.27 * time)};
      Axis acc = (target - a.p) * .18 + separation + (flow - a.v) * .35;
      if (neighbors)
        acc = acc + group * (.24 / neighbors) +
              (align * (1. / neighbors) - a.v) * .95;
      for (Axis obstacle : {diver, hull}) {
        Axis away = a.p - obstacle;
        double d = magnitude(away);
        if (d < 4.)
          acc = acc + away * (1.8 * (4. - d) / std::max(.12, d));
      }
      a.v = a.v + acc * dt;
      a.v = a.v * (1. / std::max(1., magnitude(a.v) / 2.5));
      a.p = a.p + a.v * dt;
      a.p.y = std::clamp(a.p.y, bed + .4, std::max(bed + .4, -.55));
    }
  }
};
struct Nodule {
  Axis p;
  double mass;
};
struct Sediment {
  struct Puff {
    Axis p{};
    double suspended = 0, deposit = 0, spread = .48;
    Axis dustCenter{};
  };
  std::array<Nodule, 32> nodules{};
  std::array<Puff, 12> clouds{};
  unsigned next = 0;
  double recovered = 0, buried = 0;
  template <class Bed> void seed(Axis center, Bed &&bed) {
    *this = {};
    for (unsigned i = 0; i < nodules.size(); ++i) {
      Axis p = center + Axis{(noise(4 * i + 2) - .5) * 7., 0,
                             (noise(4 * i + 3) - .5) * 5.};
      p.y = bed(p) + .09;
      nodules[i] = {p, 1. + 2. * noise(4 * i + 1)};
    }
  }
  bool dredge(Axis intake) {
    Nodule *closest = nullptr;
    double range = 3.;
    for (auto &n : nodules) {
      double d = magnitude(n.p - intake);
      if (d < range && n.mass > 0) {
        closest = &n;
        range = d;
      }
    }
    if (!closest)
      return false;
    // A retired cloud must have finished settling before its slot is reused.
    auto &c = clouds[next % clouds.size()];
    if (c.suspended + c.deposit > .001)
      return false;
    double mass = closest->mass;
    recovered += mass * .65;
    buried += c.suspended + c.deposit;
    c = {closest->p + Axis{0, .50, 0}, mass * .35, 0, .48, closest->p};
    closest->mass = 0;
    ++next;
    return true;
  }
  template <class Bed> void step(double dt, Axis current, Bed &&bed) {
    for (auto &c : clouds) {
      if (c.suspended + c.deposit <= 0)
        continue;
      double floor = bed(c.p);
      if (c.suspended > .0001) {
        c.p = c.p + current * dt;
        c.p.y =
            std::max(floor + .16, c.p.y + (.16 / (1. + c.spread) - .08) * dt);
        c.spread = std::min(3., c.spread + .11 * dt);
      }
      double settles =
          c.suspended *
          (1. - std::exp(-dt / (5. + 3. * std::max(0., c.p.y - floor))));
      c.suspended -= settles;
      double remains = c.deposit * std::exp(-dt / 26.);
      buried += c.deposit - remains;
      Axis landing = {c.p.x, bed(c.p) + .16, c.p.z};
      if (settles > 0)
        c.dustCenter = (c.dustCenter * remains + landing * settles) *
                       (1. / (remains + settles));
      c.deposit = remains + settles;
    }
  }
};
} // namespace planet::marine
