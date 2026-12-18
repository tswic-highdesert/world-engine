#pragma once
#include "planet_geography.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

// A fixed equal-angle cube-sphere grid for streamed scatter. Cell ids, cell
// corners, seeds and the tangent frames built from them depend only on world
// position, so a prop placed from a cell lands on the same spot no matter where
// the observer stands or how often its layer repopulates.
namespace planet::world_grid {

struct Cell {
  int face = -1, x = 0, y = 0;
  bool valid() const { return face >= 0; }
  bool operator==(const Cell &o) const {
    return face == o.face && x == o.x && y == o.y;
  }
  bool operator!=(const Cell &o) const { return !(*this == o); }
  bool operator<(const Cell &o) const {
    if (face != o.face) return face < o.face;
    if (x != o.x) return x < o.x;
    return y < o.y;
  }
};

// Cells per face edge for a nominal spacing in metres at the face centre.
inline int cellsPerFace(double spacingM) {
  return std::max(1, int(std::round(0.5 * pi * double(radius) / spacingM)));
}

// Equal-angle face coordinates in [-1, 1] of `d` on `face`, matching cubeAxis.
// Returns false when `d` is not in front of the face.
inline bool faceCoords(Axis d, int face, double &a, double &b) {
  const double n[] = {d.x, -d.x, d.y, -d.y, d.z, -d.z};
  const double u[] = {-d.z, d.z, d.x, d.x, d.x, -d.x};
  const double v[] = {-d.y, -d.y, d.z, -d.z, -d.y, -d.y};
  if (!(n[face] > 1e-9))
    return false;
  a = std::atan(u[face] / n[face]) * (4. / pi);
  b = std::atan(v[face] / n[face]) * (4. / pi);
  return true;
}

inline int dominantFace(Axis d) {
  double x = std::abs(d.x), y = std::abs(d.y), z = std::abs(d.z);
  if (x >= y && x >= z)
    return d.x > 0 ? 0 : 1;
  if (y >= z)
    return d.y > 0 ? 2 : 3;
  return d.z > 0 ? 4 : 5;
}

// Fractional cell coordinates of `d` on `face` (cell units, 0..cells).
inline bool cellCoords(Axis d, int face, int cells, double &fx, double &fy) {
  double a = 0, b = 0;
  if (!faceCoords(d, face, a, b))
    return false;
  fx = (a * .5 + .5) * cells;
  fy = (b * .5 + .5) * cells;
  return true;
}

inline Cell cellOf(Axis d, int cells) {
  Cell c;
  c.face = dominantFace(d);
  double fx = 0, fy = 0;
  cellCoords(d, c.face, cells, fx, fy);
  c.x = std::clamp(int(std::floor(fx)), 0, cells - 1);
  c.y = std::clamp(int(std::floor(fy)), 0, cells - 1);
  return c;
}

// A point inside `c`; (fx, fy) in [0, 1] run across the cell.
inline Axis pointIn(const Cell &c, int cells, double fx, double fy) {
  double u = ((double(c.x) + fx) / double(cells) - .5) * 2.;
  double v = ((double(c.y) + fy) / double(cells) - .5) * 2.;
  return cubeAxis(c.face, std::tan(u * (.25 * pi)), std::tan(v * (.25 * pi)));
}

inline Axis centreOf(const Cell &c, int cells) { return pointIn(c, cells, .5, .5); }

// True while `d` stays inside `held` grown by `margin` cell widths. Layers keep
// their populated cell until the observer is clearly inside a neighbour, so a
// position on a cell edge never flips the key from frame to frame.
inline bool holds(const Cell &held, Axis d, int cells, double margin) {
  if (!held.valid())
    return false;
  double fx = 0, fy = 0;
  if (!cellCoords(d, held.face, cells, fx, fy))
    return false;
  fx -= held.x;
  fy -= held.y;
  return fx > -margin && fx < 1. + margin && fy > -margin && fy < 1. + margin;
}

// The cell under `d`, keeping `held` while `d` is within `margin` of it.
inline Cell track(const Cell &held, Axis d, int cells, double margin = .15) {
  return holds(held, d, cells, margin) ? held : cellOf(d, cells);
}

// Visit each cell whose centre lies within `reachM` of `center`, on every face
// the cap touches. f(cell, centreDirection).
template <class F>
inline void forEachCellNear(Axis center, int cells, double reachM, F &&f) {
  Axis d = normalized(center);
  const double n[] = {d.x, -d.x, d.y, -d.y, d.z, -d.z};
  const double u[] = {-d.z, d.z, d.x, d.x, d.x, -d.x};
  const double v[] = {-d.y, -d.y, d.z, -d.z, -d.y, -d.y};
  const double s = std::min(.1, (reachM + 1.) / (double(radius) - 500.));
  const double reach2 = (reachM / double(radius)) * (reachM / double(radius));
  for (int face = 0; face < 6; ++face) {
    double a = n[face];
    if (a < .54)
      continue;
    auto interval = [&](double b) {
      double den = a * a - s * s;
      double c = a * b / den;
      double r = s * std::sqrt(std::max(0., a * a + b * b - s * s)) / den;
      auto cell = [&](double t) {
        return (std::atan(t) * (2. / pi) + .5) * cells;
      };
      return std::array<int, 2>{
          std::clamp(int(std::floor(cell(c - r))), 0, cells),
          std::clamp(int(std::ceil(cell(c + r))), 0, cells)};
    };
    auto xs = interval(u[face]), ys = interval(v[face]);
    for (int y = ys[0]; y < ys[1]; ++y)
      for (int x = xs[0]; x < xs[1]; ++x) {
        Cell c{face, x, y};
        Axis cd = centreOf(c, cells);
        // A centre on a seam belongs to the face it projects onto most.
        if (dominantFace(cd) != face)
          continue;
        Axis diff = cd - d;
        if (inner(diff, diff) > reach2)
          continue;
        f(c, cd);
      }
  }
}

inline uint32_t mix(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

inline uint32_t seedOf(const Cell &c, uint32_t salt) {
  return mix(uint32_t(c.x) * 0x9e3779b9u ^
             mix(uint32_t(c.y) * 0x85ebca6bu ^
                 mix(uint32_t(c.face) * 0xc2b2ae35u ^ salt)));
}

// A tangent frame at `up` built from fixed planet axes only.
inline void tangentFrame(Axis up, Axis &east, Axis &north) {
  Axis ref = std::abs(up.z) < .92 ? Axis{0, 0, 1} : Axis{1, 0, 0};
  east = normalized(wedge(ref, up));
  north = wedge(up, east);
}

// Regional square grids (a fixed chart with metre coordinates) use the same
// hysteresis: keep `held` while (x, z) stays within `margin` metres of it.
inline bool holdsSquare(int heldI, int heldJ, double x, double z, double spacing,
                        double margin) {
  double lx = x - heldI * spacing, lz = z - heldJ * spacing;
  return lx > -margin && lx < spacing + margin && lz > -margin &&
         lz < spacing + margin;
}

} // namespace planet::world_grid
