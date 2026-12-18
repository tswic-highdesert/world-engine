#pragma once
#include "common.hpp"
#include <limits>
#include <stdexcept>

// Orthographic two-slab impostors. Positions, frames and depths are all in
// specimen space. No species, terrain or OpenGL state enters the baker.
namespace impostor {
constexpr int cells = 8, side = cells + 1, views = side * side, slices = 2;
constexpr int triangles = 2 * cells * cells, corners = 8, resolution = 160;
struct Point {
  float x, y;
};
struct Frame {
  V3 right, up, front;
};
struct View {
  std::array<float, 4> right, up, front, extent;
};
using Hull = std::array<Point, corners>;
struct Chart {
  // Packed vec4 lanes match std430. Each point lies on the cell plane.
  std::array<std::array<float, 4>, corners> point;
};
struct Atlas {
  std::array<View, views> view;
  // Colour cards blend three views. Each cell chart encloses all of them.
  std::array<Chart, triangles * slices> chart;
  // Shadow cards take one view and every slab, centred on its mid plane.
  std::array<Chart, views> outline;
};
static_assert(sizeof(Atlas) ==
              64 * views + 16 * corners * (triangles * slices + views));
// Slab s of a view spans depth front.w + (2s - slices + {0, 2}) extent.z.
inline float slabCentre(const View &v, int s) {
  return v.front[3] + (2 * s + 1 - slices) * v.extent[2];
}

inline Point encode(V3 d) {
  float l1 = std::abs(d.x) + std::max(0.f, d.y) + std::abs(d.z);
  if (l1 < 1.e-10f)
    return {0, 0};
  return {(d.x + d.z) / l1, (d.x - d.z) / l1};
}
inline V3 decode(Point q) {
  return unit({.5f * (q.x + q.y), 1.f - std::max(std::abs(q.x), std::abs(q.y)),
               .5f * (q.x - q.y)});
}
inline V3 direction(int id) {
  return decode({2.f * (id % side) / cells - 1, 2.f * (id / side) / cells - 1});
}
inline Frame frame(V3 front) {
  V3 right = unit(cross({0, 1, 0}, front));
  if (dot(right, right) < .5f)
    right = {1, 0, 0};
  return {right, cross(front, right), front};
}
inline bool flip(int x, int y) { return (x < cells / 2) != (y < cells / 2); }
inline std::array<int, 3> nodes(int triangle) {
  int cell = triangle / 2, x = cell % cells, y = cell / cells;
  int step = flip(x, y) ? -side : side;
  int a = y * side + x + (step < 0 ? side : 0);
  return {a, a + (triangle % 2 ? step : 1), a + 1 + step};
}
// A view contributing less than this skips its texture fetches. The C1
// fade over [minimumWeight, 2 minimumWeight] keeps the blend free of steps.
// At .15 a tree blends 1.9 views on average instead of 3, and the band
// stays clear of the edge-continuity samples in the CPU test.
constexpr float minimumWeight = .15f;
struct Lookup {
  int triangle;
  V3 barycentric, weights;
};
inline Lookup lookup(Point q) {
  float u = std::clamp((q.x + 1) * (.5f * cells), 0.f, float(cells));
  float v = std::clamp((q.y + 1) * (.5f * cells), 0.f, float(cells));
  int x = std::min(int(u), cells - 1), y = std::min(int(v), cells - 1);
  u -= x;
  v -= y;
  if (flip(x, y))
    v = 1 - v;
  V3 b{1 - std::max(u, v), std::abs(u - v), std::min(u, v)};
  // Cubic vertex interpolation plus the missing interior Bernstein term.
  // On each edge the normal derivative is zero. The two incident cells
  // share the same cubic curve and tangential derivative along that edge.
  float ac = b.x * b.z, bubble = 6 * ac * b.y;
  float diagonal = ac / std::max(ac + b.y * (b.x + b.z), 1.e-20f);
  auto cubic = [](float t) { return t * t * (3 - 2 * t); };
  V3 w{cubic(b.x) + .5f * bubble * diagonal, cubic(b.y) + bubble * (1 - diagonal),
       cubic(b.z) + .5f * bubble * diagonal};
  auto keep = [&](float t) {
    return t * cubic(std::clamp(t / minimumWeight - 1, 0.f, 1.f));
  };
  w = {keep(w.x), keep(w.y), keep(w.z)};
  // The largest weight is at least 1/3, so the sum never vanishes.
  return {2 * (y * cells + x) + int(u < v), b, w * (1 / (w.x + w.y + w.z))};
}

inline Point project(V3 p, const Frame &f) {
  return {dot(p, f.right), dot(p, f.up)};
}
inline V3 lift(Point p, const Frame &f, float depth) {
  return f.right * p.x + f.up * p.y + f.front * depth;
}
// Keep a finer outline while combining the three source views. Coarsen
// only the final raster polygon, removing the least costly support plane
// each time. Intersections of retained half-spaces always enclose the mesh.
constexpr int supports = 32;
using Outline = std::array<Point, supports>;
inline const Outline &supportNormals() {
  static const Outline normals = [] {
    Outline n{};
    for (int i = 0; i < supports; ++i) {
      float a = i * (6.28318530718f / supports);
      n[i] = {std::cos(a), std::sin(a)};
    }
    return n;
  }();
  return normals;
}
struct Silhouette {
  std::array<float, supports> support;
  Silhouette() { support.fill(-std::numeric_limits<float>::infinity()); }
  void include(Point p) {
    const auto &n = supportNormals();
    for (int i = 0; i < supports; ++i)
      support[i] = std::max(support[i], n[i].x * p.x + n[i].y * p.y);
  }
  template <int Count> std::array<Point, Count> polygon(float pad) const {
    const auto &n = supportNormals();
    auto intersection = [&](int i, int j) {
      float a = support[i] + pad, b = support[j] + pad;
      float det = n[i].x * n[j].y - n[i].y * n[j].x;
      return Point{(a * n[j].y - b * n[i].y) / det,
                   (b * n[i].x - a * n[j].x) / det};
    };
    std::array<int, supports> planes;
    for (int i = 0; i < supports; ++i)
      planes[i] = i;
    for (int size = supports; size > Count; --size) {
      float minimum = std::numeric_limits<float>::infinity();
      int least = 0;
      for (int i = 0; i < size; ++i) {
        int prev = planes[(i + size - 1) % size], id = planes[i],
            next = planes[(i + 1) % size];
        if (id % (supports / 4) == 0)
          continue; // retain the four bounding-box edges
        Point a = intersection(prev, id), b = intersection(id, next),
              c = intersection(prev, next);
        float extra =
            std::abs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x));
        if (extra < minimum) {
          minimum = extra;
          least = i;
        }
      }
      std::move(planes.begin() + least + 1, planes.begin() + size,
                planes.begin() + least);
    }
    std::array<Point, Count> result;
    for (int i = 0; i < Count; ++i)
      result[i] = intersection(planes[i], planes[(i + 1) % Count]);
    return result;
  }
};
inline Atlas bake(const std::vector<V3> &points,
                  const std::vector<unsigned> &indices) {
  if (indices.empty() || indices.size() % 3 ||
      std::any_of(indices.begin(), indices.end(),
                  [&](unsigned i) { return i >= points.size(); }))
    throw std::invalid_argument("Impostor bake needs indexed triangles");
  for (V3 p : points)
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
      throw std::invalid_argument("Non-finite impostor vertex");
  Atlas atlas{};
  std::array<std::array<Outline, slices>, views> outlines;
  for (int id = 0; id < views; ++id) {
    auto f = frame(direction(id));
    V3 hi{-INFINITY, -INFINITY, -INFINITY}, lo{INFINITY, INFINITY, INFINITY};
    std::vector<V3> projected;
    projected.reserve(points.size());
    for (auto p : points) {
      Point xy = project(p, f);
      float z = dot(p, f.front);
      hi = {std::max(hi.x, xy.x), std::max(hi.y, xy.y), std::max(hi.z, z)};
      lo = {std::min(lo.x, xy.x), std::min(lo.y, xy.y), std::min(lo.z, z)};
      projected.push_back({xy.x, xy.y, z});
    }
    float mid = .5f * (lo.z + hi.z), halfSlab = .5f * (hi.z - lo.z) / slices;
    float pad =
        std::max({hi.x - lo.x, hi.y - lo.y, .001f}) * (2.f / resolution);
    auto &v = atlas.view[id];
    v = {{f.right.x, f.right.y, f.right.z, lo.x - pad},
         {f.up.x, f.up.y, f.up.z, lo.y - pad},
         {f.front.x, f.front.y, f.front.z, mid},
         {hi.x - lo.x + 2 * pad, hi.y - lo.y + 2 * pad, halfSlab, 0}};
    std::array<Silhouette, slices> silhouette;
    Silhouette whole;
    // A vertex on a split, or anywhere in a flat specimen, joins every
    // slab it touches. No slab is left without support.
    float tolerance = 1.e-6f * std::max(1.f, hi.z - lo.z);
    for (auto q : projected) {
      for (int s = 0; s < slices; ++s)
        if (q.z >= lo.z + 2 * halfSlab * s - tolerance &&
            q.z <= lo.z + 2 * halfSlab * (s + 1) + tolerance)
          silhouette[s].include({q.x, q.y});
      whole.include({q.x, q.y});
    }
    // Include the clipped triangle edges at each slab split. Vertices on
    // their own miss long branches that cross a split.
    for (int k = 1; k < slices; ++k) {
      float split = lo.z + 2 * halfSlab * k;
      for (size_t i = 0; i < indices.size(); i += 3)
        for (int e = 0; e < 3; ++e) {
          V3 a = projected[indices[i + e]],
             b = projected[indices[i + (e + 1) % 3]];
          if ((a.z > split) == (b.z > split))
            continue;
          V3 p = a + (b - a) * ((split - a.z) / (b.z - a.z));
          silhouette[k - 1].include({p.x, p.y});
          silhouette[k].include({p.x, p.y});
        }
    }
    for (int s = 0; s < slices; ++s)
      outlines[id][s] = silhouette[s].polygon<supports>(pad);
    auto shadow = whole.polygon<corners>(pad);
    for (int i = 0; i < corners; ++i) {
      V3 p = lift(shadow[i], f, mid);
      atlas.outline[id].point[i] = {p.x, p.y, p.z, 0};
    }
  }
  for (int t = 0; t < triangles; ++t) {
    auto ids = nodes(t);
    Frame cell =
        frame(unit(direction(ids[0]) + direction(ids[1]) + direction(ids[2])));
    for (int s = 0; s < slices; ++s) {
      Silhouette envelope;
      float plane = 0;
      for (int id : ids) {
        auto &v = atlas.view[id];
        plane += slabCentre(v, s) / (3 * dot(direction(id), cell.front));
      }
      for (int id : ids) {
        Frame source = frame(direction(id));
        auto &v = atlas.view[id];
        float depth = slabCentre(v, s);
        for (Point xy : outlines[id][s]) {
          V3 p = lift(xy, source, depth);
          // A ray in the cell is a positive combination of these three
          // rays. Its intersection lies in their convex hull (the common
          // plane denominator is positive throughout this octahedron face).
          for (int ray : ids) {
            V3 d = direction(ray);
            V3 hit =
                p + d * ((plane - dot(p, cell.front)) / dot(d, cell.front));
            envelope.include(project(hit, cell));
          }
        }
      }
      auto hull = envelope.polygon<corners>(.0001f);
      auto &chart = atlas.chart[t * slices + s];
      for (int i = 0; i < corners; ++i) {
        V3 p = lift(hull[i], cell, plane);
        chart.point[i] = {p.x, p.y, p.z, 0};
      }
    }
  }
  return atlas;
}
} // namespace impostor
