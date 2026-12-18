#pragma once
#include "world_seed.hpp"

namespace planet {
inline const float &radius = world.seaRadius;
constexpr double pi = 3.14159265358979323846;

// Store the navigation frame in double precision. Only the render interface
// converts to floats. No longitude, polar chart switch or preferred east axis
// participates in motion.
struct Axis {
  double x, y, z;
  Axis operator+(Axis b) const { return {x + b.x, y + b.y, z + b.z}; }
  Axis operator-(Axis b) const { return {x - b.x, y - b.y, z - b.z}; }
  Axis operator*(double k) const { return {x * k, y * k, z * k}; }
  V3 render() const { return {float(x), float(y), float(z)}; }
};
inline Axis axis(V3 v) { return {v.x, v.y, v.z}; }
inline double inner(Axis a, Axis b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline Axis wedge(Axis a, Axis b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Axis normalized(Axis a) { return a * (1. / std::sqrt(inner(a, a))); }
inline V3 patchDirection(double x, double z) {
  return normalized({x, radius, z}).render();
}
inline V3 projectedPoint(V3 local) {
  return patchDirection(local.x, local.z) * (radius + local.y);
}

struct FlightFrame {
  Axis radial{0, 1, 0};
  Axis heading{0, 0, 1};
  double altitude = 0;
  double pitch = 0;

  void place(V3 location, double height, V3 bearing, double elevation) {
    radial = normalized(axis(location));
    Axis guess = axis(bearing);
    Axis tangent = guess - radial * inner(guess, radial);
    if (inner(tangent, tangent) < 1e-12) {
      guess = std::abs(radial.z) < .85 ? Axis{0, 0, 1} : Axis{0, 1, 0};
      tangent = guess - radial * inner(guess, radial);
    }
    heading = normalized(tangent);
    altitude = height;
    pitch = elevation;
  }
  Axis starboard() const { return normalized(wedge(heading, radial)); }
  V3 eye() const { return (radial * (radius + altitude)).render(); }
  V3 forward() const {
    return (heading * std::cos(pitch) + radial * std::sin(pitch)).render();
  }
  V3 right() const { return starboard().render(); }
  V3 up() const { return unit(cross(right(), forward())); }
  void look(double yawDelta, double pitchDelta) {
    heading = normalized(heading * std::cos(yawDelta) +
                         starboard() * std::sin(yawDelta));
    pitch = std::clamp(pitch + pitchDelta, -pi / 2, pi * .497);
  }

  // Exponential map on the sphere. The parallel-transported bearing lets a
  // pilot hold forward across either pole and arrive back on the same course.
  void arc(double forwardMetres, double rightMetres) {
    double distance = std::hypot(forwardMetres, rightMetres);
    if (distance == 0)
      return;
    Axis along =
        (heading * forwardMetres + starboard() * rightMetres) * (1. / distance);
    double angle = distance / (radius + altitude);
    double c = std::cos(angle), s = std::sin(angle);
    Axis newAlong = along * c - radial * s;
    heading = normalized(heading + (newAlong - along) * inner(heading, along));
    radial = normalized(radial * c + along * s);
  }
};

constexpr double eyeClearance = 2.2;
inline const double &maxAltitude = world.ceiling;

struct FlightInput {
  double ahead = 0, sideways = 0, climb = 0;
  double multiplier = 1;
};

inline double flightSpeed(double clearance) {
  return 95. + std::max(0., clearance) * .58;
}
inline double orbitalPitch(double height) {
  double x = std::clamp((height - 800.) / 90000., 0., 1.);
  return -(pi / 2 - .115) * (x * x * (3. - 2. * x));
}

// Step size shrinks near the surface and inside passages. Flight tests the
// swept route, including the roof over a cave, for radial zoom as well as WASD.
template <class Floor, class CanOccupy>
void advance(FlightFrame &frame, double ahead, double side, double climb,
             const Floor &floor, const CanOccupy &canOccupy) {
  double remaining = std::sqrt(ahead * ahead + side * side + climb * climb);
  if (remaining < 1e-8)
    return;
  ahead /= remaining;
  side /= remaining;
  climb /= remaining;
  while (remaining > 1e-6) {
    double terrain = floor(frame.radial.render());
    double clearance = frame.altitude - terrain;
    double step = std::min(remaining, std::clamp(.20 * clearance, 2.5, 24000.));
    FlightFrame trial = frame;
    trial.arc(ahead * step, side * step);
    trial.altitude = std::min(maxAltitude, frame.altitude + climb * step);
    if (canOccupy(trial.radial.render(), trial.altitude)) {
      frame = trial;
    } else {
      // Allow sliding along a passage or an exposed surface. Never lift an
      // underground camera through the ceiling to find a legal position.
      FlightFrame slide = trial;
      slide.altitude = frame.altitude;
      if ((ahead != 0 || side != 0) &&
          canOccupy(slide.radial.render(), slide.altitude)) {
        frame = slide;
      } else if (canOccupy(frame.radial.render(), trial.altitude) &&
                 std::abs(trial.altitude - frame.altitude) > 1e-7) {
        frame.altitude = trial.altitude;
      } else if ((ahead != 0 || side != 0) && clearance >= eyeClearance - .1) {
        double ground = floor(slide.radial.render());
        slide.altitude = ground + eyeClearance;
        if (slide.altitude < frame.altitude ||
            slide.altitude - frame.altitude > step * .85 ||
            !canOccupy(slide.radial.render(), slide.altitude))
          break;
        frame = slide;
      } else {
        break;
      }
    }
    remaining -= step;
  }
}

template <class Floor, class CanOccupy>
void fly(FlightFrame &frame, FlightInput keys, double dt, const Floor &floor,
         const CanOccupy &canOccupy) {
  double clearance = frame.altitude - floor(frame.radial.render());
  double flightPitch =
      frame.pitch * (1. - std::clamp((clearance - 4000.) / 20000., 0., 1.));
  double x = keys.ahead * std::cos(flightPitch),
         y = keys.ahead * std::sin(flightPitch) + keys.climb;
  double length =
      std::max(1., std::sqrt(x * x + y * y + keys.sideways * keys.sideways));
  double stride = dt * flightSpeed(clearance) * keys.multiplier / length;
  advance(frame, stride * x, stride * keys.sideways, stride * y, floor,
          canOccupy);
}

template <class Floor, class CanOccupy>
void dolly(FlightFrame &frame, double outwardStops, const Floor &floor,
           const CanOccupy &canOccupy) {
  double aboveSurface = frame.altitude - floor(frame.radial.render());
  double clearance = std::max(0., aboveSurface);
  double before = frame.altitude;
  double delta =
      (clearance + 95.) * std::expm1(std::clamp(outwardStops, -2., 2.));
  advance(frame, 0., 0.,
          std::clamp(delta,
                     aboveSurface < 0 ? -95.
                                      : std::min(0., eyeClearance - clearance),
                     maxAltitude - before),
          floor, canOccupy);
  frame.look(0., orbitalPitch(frame.altitude) - orbitalPitch(before));
}
} // namespace planet
