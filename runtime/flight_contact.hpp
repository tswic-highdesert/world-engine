#pragma once
#include "common.hpp"
#include <map>
#include <utility>

// A small horizontal grid keeps contact queries local to the player and
// camera. The triangles come from the same wood and rock the coast draws.
namespace cliff_flight {
struct ContactMesh {
  struct Face {
    V3 a, b, c, normal;
    bool bark;
    // Part of a closed, outward-wound solid: a point behind the face is
    // inside, so contact pushes out along the face normal.
    bool closed = false;
  };
  struct Hit {
    V3 point, normal;
    bool bark = false, found = false;
  };
  std::vector<Face> faces;
  std::map<std::pair<int, int>, std::vector<unsigned>> cells;
  static int cell(float x) { return int(std::floor(x / 4.f)); }
  void build(const std::vector<Vertex> &mesh) {
    for (size_t i = 0; i + 2 < mesh.size(); i += 3) {
      int kind = int(mesh[i].kind);
      bool bark = kind == 6 || kind == 7;
      if (!bark && kind != 11 && kind != 0)
        continue;
      V3 a = mesh[i].pos, b = mesh[i + 1].pos, c = mesh[i + 2].pos;
      auto n = cross(b - a, c - a);
      if (dot(n, n) < 1e-12f)
        continue;
      unsigned index = unsigned(faces.size());
      faces.push_back({a, b, c, unit(n), bark});
      for (int x = cell(std::min({a.x, b.x, c.x}));
           x <= cell(std::max({a.x, b.x, c.x})); ++x)
        for (int z = cell(std::min({a.z, b.z, c.z}));
             z <= cell(std::max({a.z, b.z, c.z})); ++z)
          cells[{x, z}].push_back(index);
    }
  }
  static V3 nearest(V3 p, const Face &f) {
    V3 ab = f.b - f.a, bc = f.c - f.b, ca = f.a - f.c;
    V3 q = p - f.normal * dot(p - f.a, f.normal);
    if (dot(cross(ab, q - f.a), f.normal) >= 0 &&
        dot(cross(bc, q - f.b), f.normal) >= 0 &&
        dot(cross(ca, q - f.c), f.normal) >= 0)
      return q;
    auto edge = [&](V3 a, V3 d) {
      return a + d * std::clamp(dot(p - a, d) / std::max(1e-12f, dot(d, d)),
                                0.f, 1.f);
    };
    V3 best = edge(f.a, ab);
    for (V3 candidate : {edge(f.b, bc), edge(f.c, ca)})
      if (dot(candidate - p, candidate - p) < dot(best - p, best - p))
        best = candidate;
    return best;
  }
  Hit query(V3 p, float radius, bool onlyBark = false) const {
    Hit hit;
    float distance2 = radius * radius;
    for (int x = cell(p.x - radius); x <= cell(p.x + radius); ++x)
      for (int z = cell(p.z - radius); z <= cell(p.z + radius); ++z) {
        auto it = cells.find({x, z});
        if (it == cells.end())
          continue;
        for (auto i : it->second) {
          const auto &f = faces[i];
          if ((onlyBark && !f.bark) ||
              p.y + radius < std::min({f.a.y, f.b.y, f.c.y}) ||
              p.y - radius > std::max({f.a.y, f.b.y, f.c.y}))
            continue;
          V3 q = nearest(p, f), d = p - q;
          float n = dot(d, d);
          if (n < distance2) {
            distance2 = n;
            hit = {q, n > 1e-10f && !(f.closed && dot(d, f.normal) < 0.f) ? unit(d) : f.normal,
                   f.bark, true};
          }
        }
      }
    return hit;
  }
};
} // namespace cliff_flight
