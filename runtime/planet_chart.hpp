#pragma once
#include "planet_frame.hpp"

namespace planet {
// What one radius of the planet meets near a reference altitude, in metres
// above the datum.
struct GroundColumn {
  double solid = 0;     // top of the rock, sand or ice under the reference
  double water = -1e9;  // surface of open water; far below where there is none
  double ceiling = 1e9; // underside of rock overhead: a soffit or a cave roof
  bool wet() const { return water > solid; }
  double surface() const { return std::max(solid, water); }
};

// A tangent chart: unit axes at one point of the sphere, and the altitude of
// local y = 0.
struct RunnerAnchor {
  Axis radial{0, 1, 0}, east{1, 0, 0}, north{0, 0, -1};
  double base = 0;

  static RunnerAnchor at(Axis direction, Axis heading, double base) {
    RunnerAnchor a;
    a.radial = normalized(direction);
    Axis level = heading - a.radial * inner(heading, a.radial);
    if (inner(level, level) < 1e-12) {
      Axis guess = std::abs(a.radial.z) < .85 ? Axis{0, 0, 1} : Axis{0, 1, 0};
      level = guess - a.radial * inner(guess, a.radial);
    }
    a.north = normalized(level);
    a.east = wedge(a.north, a.radial);
    a.base = base;
    return a;
  }
  // The exponential map: walk the great circle that leaves the anchor toward
  // (x, z) for that many metres.
  Axis direction(double x, double z) const {
    double d = std::hypot(x, z);
    Axis level = east * x - north * z;
    if (d < 1e-6)
      return normalized(radial + level * (1. / radius));
    double angle = d / radius;
    return radial * std::cos(angle) + level * (std::sin(angle) / d);
  }
  // Its inverse.
  void locate(Axis direction, double &x, double &z) const {
    double c = inner(direction, radial);
    Axis level = direction - radial * c;
    double s = std::sqrt(inner(level, level));
    double scale = s < 1e-15 ? radius : std::atan2(s, c) * radius / s;
    x = inner(level, east) * scale;
    z = -inner(level, north) * scale;
  }
  // The local axes carried to (x, z) along that great circle without turning.
  void frame(double x, double z, Axis &e, Axis &up, Axis &n) const {
    double d = std::hypot(x, z);
    if (d < 1e-6) {
      e = east, up = direction(x, z), n = north;
      return;
    }
    Axis along = (east * x - north * z) * (1. / d);
    double angle = d / radius, c = std::cos(angle), s = std::sin(angle);
    Axis turned = along * c - radial * s;
    up = radial * c + along * s;
    e = east + (turned - along) * inner(east, along);
    n = north + (turned - along) * inner(north, along);
  }
  // Move the anchor to (x, z) and raise the datum.
  void move(double x, double z, double rise) {
    Axis e, up, n;
    frame(x, z, e, up, n);
    radial = normalized(up);
    east = normalized(e - radial * inner(e, radial));
    north = wedge(radial, east);
    base += rise;
  }
};

} // namespace planet
