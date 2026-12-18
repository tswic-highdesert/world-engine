#pragma once
#include "planet_runner.hpp"
#include <numeric>
#include <tuple>

namespace creature {
using cliff_flight::SurfaceKind;
struct Hit {
  bool hit = false;
  V3 point{}, normal{0, 1, 0};
  float distance = 0;
  SurfaceKind surface = SurfaceKind::None;
};

// Sliding, demand-filled window. Keep overlapping vertices when the origin
// moves. Coordinates tag the toroidal slots, including on the negative side of
// the chart.
class LocalHeights {
  static constexpr int size = 96;
  struct VertexHeight {
    int x = INT32_MIN, z = INT32_MIN;
    float y = 0;
  };
  mutable std::array<VertexHeight, size * size> vertices{};
  int cx = 0, cz = 0;

public:
  static constexpr float spacing = .25f;
  void refresh(V3 p) {
    if (std::hypot(p.x - cx * spacing, p.z - cz * spacing) >= 6.f) {
      cx = int(std::round(p.x / spacing));
      cz = int(std::round(p.z / spacing));
    }
  }
  void invalidate() { vertices.fill({}); }
  template <class Sample>
  float vertex(int x, int z, const Sample &sample) const {
    if (std::abs(x - cx) >= size / 2 || std::abs(z - cz) >= size / 2)
      return sample(x * spacing, z * spacing);
    auto &v =
        vertices[((z % size + size) % size) * size + (x % size + size) % size];
    if (v.x != x || v.z != z)
      v = {x, z, sample(x * spacing, z * spacing)};
    return v.y;
  }
};

struct CreatureWorld {
  using Face = cliff_flight::ContactMesh::Face;
  planet::RunnerAnchor anchor;
  LocalHeights heights;
  std::function<float(float, float)> heightSource;
  std::function<planet::GroundColumn(planet::Axis, double, double)>
      columnSource;
  const planet::Geography *geography = nullptr;
  const planet::PlanetVoxels *ground = nullptr;
  double seconds = 0;
  float reference = 0;

  V3 gravityUp(V3 p) const {
    auto d = anchor.direction(p.x, p.z);
    return {float(inner(d, anchor.east)), float(inner(d, anchor.radial)),
            float(-inner(d, anchor.north))};
  }
  planet::GroundColumn column(float x, float z) const {
    if (columnSource) {
      auto c = columnSource(anchor.direction(x, z), anchor.base + reference,
                            seconds);
      c.solid -= anchor.base;
      c.water -= anchor.base;
      c.ceiling -= anchor.base;
      return c;
    }
    return {heightSource ? heightSource(x, z) : 0.f};
  }
  planet::PlanetRunner::Pose pose(V3 p) const {
    planet::PlanetRunner::Pose result;
    anchor.frame(p.x, p.z, result.east, result.up, result.north);
    result.origin = result.up * (planet::radius + anchor.base + p.y);
    return result;
  }

  // A canonical triangle order also resolves equal-distance edge hits.
  void setFaces(std::vector<Face> faces) {
    auto key = [](const Face &f) {
      return std::tie(f.a.x, f.a.y, f.a.z, f.b.x, f.b.y, f.b.z, f.c.x, f.c.y,
                      f.c.z, f.bark);
    };
    std::sort(faces.begin(), faces.end(),
              [&](const Face &a, const Face &b) { return key(a) < key(b); });
    triangles = std::move(faces);
    order.resize(triangles.size());
    std::iota(order.begin(), order.end(), 0u);
    nodes.clear();
    if (!order.empty())
      split(0, unsigned(order.size()));
  }
  void invalidate() {
    heights.invalidate();
    built = false;
  }
  void refresh(V3 p) {
    reference = p.y;
    heights.refresh(p);
    if (!geography || (built && cliff_flight::length(p - buildCentre) < 10.f))
      return;
    if (!eco)
      eco = std::make_unique<planet::EcosystemQuery>(*geography);
    cliff_flight::ContactMesh mesh;
    planet::runner_obstacles::build(mesh, pose(p), p, *geography, *eco, true, nullptr, nullptr, 34., ground);
    setFaces(std::move(mesh.faces));
    buildCentre = p;
    built = true;
  }
  Hit ray(V3 origin, V3 direction, float range) const {
    if (!(range > 0) || dot(direction, direction) < 1e-10f)
      return {};
    direction = unit(direction);
    float limit = range;
    Hit best{};
    V3 end = origin + direction * range;
    V3 lo = minimum(origin, end), hi = maximum(origin, end);
    unsigned bestId = UINT32_MAX;
    visit(lo, hi, [&](unsigned id, const Face &f) {
      float den = dot(f.normal, direction);
      if (std::abs(den) < 1e-6f)
        return;
      float t = dot(f.a - origin, f.normal) / den;
      if (t < 0 || t > limit || (t == limit && id >= bestId))
        return;
      V3 p = origin + direction * t;
      if (!inside(f, p))
        return;
      best = {true, p, den > 0 ? f.normal * (-1.f) : f.normal, t,
              f.bark ? SurfaceKind::Bark : SurfaceKind::Rock};
      bestId = id;
      limit = t;
    });
    // Visit each crossed grid cell. Each terrain facet is a plane, so a
    // near-horizontal ray cannot step through a narrow ridge between samples.
    int x = cell(origin.x), z = cell(origin.z);
    const int sx = direction.x < 0 ? -1 : 1, sz = direction.z < 0 ? -1 : 1;
    float stepX = direction.x == 0
                      ? INFINITY
                      : LocalHeights::spacing / std::abs(direction.x);
    float stepZ = direction.z == 0
                      ? INFINITY
                      : LocalHeights::spacing / std::abs(direction.z);
    float nextX =
        direction.x == 0
            ? INFINITY
            : ((x + (sx > 0)) * LocalHeights::spacing - origin.x) / direction.x;
    float nextZ =
        direction.z == 0
            ? INFINITY
            : ((z + (sz > 0)) * LocalHeights::spacing - origin.z) / direction.z;
    for (;;) {
      for (const Face &f : facets(x, z)) {
        float den = dot(direction, f.normal);
        if (std::abs(den) < 1e-7f)
          continue;
        float t = dot(f.a - origin, f.normal) / den;
        if (t < 0 || t > limit)
          continue;
        V3 p = origin + direction * t;
        if (dot(cross(f.b - f.a, p - f.a), f.normal) < -1e-7f ||
            dot(cross(f.c - f.b, p - f.b), f.normal) < -1e-7f ||
            dot(cross(f.a - f.c, p - f.c), f.normal) < -1e-7f)
          continue;
        best = groundHit(p, f.normal, t);
        limit = t;
      }
      if (std::min(nextX, nextZ) > limit)
        break;
      if (nextX <= nextZ) {
        x += sx;
        nextX += stepX;
      } else {
        z += sz;
        nextZ += stepZ;
      }
    }
    return best;
  }
  Hit nearest(V3 p, float range) const {
    if (!(range > 0))
      return {};
    Hit best{};
    float dist = range;
    V3 extent{range, range, range};
    unsigned bestId = UINT32_MAX;
    visit(p - extent, p + extent, [&](unsigned id, const Face &f) {
      V3 q = cliff_flight::ContactMesh::nearest(p, f);
      float d = cliff_flight::length(p - q);
      if (d > dist || (d == dist && id >= bestId))
        return;
      best = {true, q, d > 1e-5f ? (p - q) * (1.f / d) : f.normal, d,
              f.bark ? SurfaceKind::Bark : SurfaceKind::Rock};
      bestId = id;
      dist = d;
    });
    for (int z = cell(p.z - dist); z <= cell(p.z + dist); ++z)
      for (int x = cell(p.x - dist); x <= cell(p.x + dist); ++x)
        for (const Face &f : facets(x, z)) {
          V3 q = cliff_flight::ContactMesh::nearest(p, f);
          float d = cliff_flight::length(p - q);
          if (d <= dist) {
            dist = d;
            best = groundHit(q, f.normal, d);
          }
        }
    return best;
  }

private:
  // The runner uses four-metre cells. Thousands of bark triangles can share
  // one such cell; short foot rays traverse a local bounding-volume tree.
  struct Node {
    V3 lo, hi;
    unsigned first, end, right;
  };
  std::vector<Face> triangles;
  std::vector<unsigned> order;
  std::vector<Node> nodes;
  static V3 minimum(V3 a, V3 b) {
    return {std::min(a.x, b.x), std::min(a.y, b.y), std::min(a.z, b.z)};
  }
  static V3 maximum(V3 a, V3 b) {
    return {std::max(a.x, b.x), std::max(a.y, b.y), std::max(a.z, b.z)};
  }
  static bool inside(const Face &f, V3 p) {
    return dot(cross(f.b - f.a, p - f.a), f.normal) >= -1e-7f &&
           dot(cross(f.c - f.b, p - f.b), f.normal) >= -1e-7f &&
           dot(cross(f.a - f.c, p - f.c), f.normal) >= -1e-7f;
  }
  unsigned split(unsigned first, unsigned end) {
    V3 lo = triangles[order[first]].a, hi = lo;
    for (unsigned i = first; i < end; ++i) {
      auto &f = triangles[order[i]];
      lo = minimum(lo, minimum(f.a, minimum(f.b, f.c)));
      hi = maximum(hi, maximum(f.a, maximum(f.b, f.c)));
    }
    auto index = unsigned(nodes.size());
    nodes.push_back({lo, hi, first, end, 0});
    if (end - first > 8) {
      V3 span = hi - lo;
      int axis = span.y > span.x ? 1 : 0;
      if (span.z > std::max(span.x, span.y))
        axis = 2;
      auto center = [&](unsigned i) {
        auto &f = triangles[i];
        V3 p = f.a + f.b + f.c;
        return axis == 0 ? p.x : axis == 1 ? p.y : p.z;
      };
      unsigned mid = first + (end - first) / 2;
      std::nth_element(order.begin() + first, order.begin() + mid,
                       order.begin() + end, [&](unsigned a, unsigned b) {
                         return std::make_pair(center(a), a) <
                                std::make_pair(center(b), b);
                       });
      split(first, mid);
      nodes[index].right = split(mid, end);
    }
    return index;
  }
  template <class Visitor>
  void visit(V3 lo, V3 hi, const Visitor &visitor) const {
    if (nodes.empty())
      return;
    // Median splitting bounds the stack by log2(face count).
    std::array<unsigned, 64> stack{};
    int count = 1;
    while (count) {
      unsigned id = stack[--count];
      const auto &node = nodes[id];
      if (hi.x < node.lo.x || hi.y < node.lo.y || hi.z < node.lo.z ||
          lo.x > node.hi.x || lo.y > node.hi.y || lo.z > node.hi.z)
        continue;
      if (node.right) {
        stack[count++] = node.right;
        stack[count++] = id + 1;
      } else
        for (unsigned i = node.first; i < node.end; ++i)
          visitor(order[i], triangles[order[i]]);
    }
  }

  std::unique_ptr<planet::EcosystemQuery> eco;
  V3 buildCentre{};
  bool built = false;
  static int cell(float a) {
    return int(std::floor(a / LocalHeights::spacing));
  }
  Hit groundHit(V3 p, V3 n, float d) const {
    bool wet = columnSource && column(p.x, p.z).water > p.y;
    return {true, p, n, d, wet ? SurfaceKind::Water : SurfaceKind::Ground};
  }
  std::array<Face, 2> facets(int x, int z) const {
    auto sample = [&](float u, float v) { return float(column(u, v).solid); };
    auto vertex = [&](int i, int j) {
      return V3{i * LocalHeights::spacing, heights.vertex(i, j, sample),
                j * LocalHeights::spacing};
    };
    auto face = [](V3 a, V3 b, V3 c) {
      return Face{a, b, c, unit(cross(b - a, c - a)), false};
    };
    V3 a = vertex(x, z), b = vertex(x + 1, z), c = vertex(x, z + 1),
       d = vertex(x + 1, z + 1);
    if ((x + z) & 1)
      return {face(a, c, b), face(b, c, d)};
    return {face(a, d, b), face(a, c, d)};
  }
};
} // namespace creature
