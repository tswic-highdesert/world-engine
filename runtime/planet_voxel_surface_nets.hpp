#pragma once
#include "planet_voxels.hpp"

namespace planet {
struct VoxelVertex {
  V3 p, normal;
  float depth, material, ao;
};
struct VoxelMesh {
  std::vector<VoxelVertex> vertices;
  std::vector<uint32_t> indices;
  // The negative-side halo supplies the four cell vertices around each owned
  // lattice edge. Neighbours compute identical centroids from identical nodes.
  static VoxelMesh build(const PlanetVoxels &layer, PlanetVoxels::Key key) {
    constexpr int n = PlanetVoxels::cells, side = n + 2,
                  count = side * side * side;
    constexpr double step = PlanetVoxels::spacing;
    const auto &chunk = layer.chunks().at(key);
    auto &nodes = chunk.nodes;
    std::array<int, count> vertex;
    vertex.fill(-1);
    auto at = [](int x, int y, int z) {
      return ((z + 1) * side + y + 1) * side + x + 1;
    };
    Axis origin = PlanetVoxels::origin(key);
    auto rock = layer.geology(normalized(origin));
    const auto &ids = chunk.edits;
    // Cache the radial base on a cube-face grid. Every chunk reads the same
    // directional samples, including across chunk faces and negative axes.
    std::map<std::array<int, 3>, double> heights;
    auto elevation = [&](Axis d) {
      int axis = std::abs(d.x) > std::abs(d.y) ? 0 : 1;
      double v[3]{d.x, d.y, d.z};
      if (std::abs(d.z) > std::abs(v[axis]))
        axis = 2;
      int a = (axis + 1) % 3, b = (axis + 2) % 3, sgn = v[axis] > 0 ? 1 : -1;
      double u = v[a] / std::abs(v[axis]) * radius / step,
             w = v[b] / std::abs(v[axis]) * radius / step;
      int i = int(std::floor(u)), j = int(std::floor(w));
      double h = 0;
      for (int dz = 0; dz < 2; ++dz)
        for (int dx = 0; dx < 2; ++dx) {
          std::array<int, 3> k{(axis + 1) * sgn, i + dx, j + dz};
          auto [it, fresh] = heights.try_emplace(k, 0);
          if (fresh) {
            double t[3];
            t[axis] = sgn * radius;
            t[a] = k[1] * step;
            t[b] = k[2] * step;
            it->second = layer.base(normalized({t[0], t[1], t[2]}));
          }
          h += it->second * (dx ? u - i : 1 - u + i) * (dz ? w - j : 1 - w + j);
        }
      return h;
    };
    auto eval = [&](Axis p) {
      return layer.evaluate(p, elevation(normalized(p)), rock, &ids);
    };
    if (nodes.empty()) {
      nodes.resize(count);
      for (int z = -1; z <= n; ++z)
        for (int y = -1; y <= n; ++y)
          for (int x = -1; x <= n; ++x)
            nodes[at(x, y, z)] =
                eval(origin + Axis{x * step, y * step, z * step});
    }
    VoxelMesh mesh;
    for (int z = -1; z < n; ++z)
      for (int y = -1; y < n; ++y)
        for (int x = -1; x < n; ++x) {
          int k = at(x, y, z), stride[3]{1, side, side * side};
          Axis sum{};
          int edges = 0;
          for (int c = 0; c < 8; ++c) {
            int bits[3]{c & 1, (c >> 1) & 1, c >> 2};
            int corner = k + bits[0] + bits[1] * side + bits[2] * side * side;
            float s = nodes[corner].sdf;
            for (int d = 0; d < 3; ++d)
              if (!bits[d]) {
                float t = nodes[corner + stride[d]].sdf;
                if ((s < 0) == (t < 0))
                  continue;
                double p[3]{double(x + bits[0]), double(y + bits[1]),
                            double(z + bits[2])};
                p[d] += s / (s - t);
                sum = sum + Axis{p[0], p[1], p[2]};
                ++edges;
              }
          }
          if (!edges)
            continue;
          Axis local = sum * (step / edges), p = origin + local;
          auto df = [&](Axis v) { return eval(p + v).sdf - eval(p - v).sdf; };
          constexpr double delta = .23;
          V3 gradient{df({delta, 0, 0}), df({0, delta, 0}), df({0, 0, delta})};
          V3 normal = dot(gradient, gradient) > 1.e-10 ? unit(gradient)
                                                       : normalized(p).render();
          auto s = eval(p);
          // At the outer lattice cell the edited surface is procedural again.
          // Snap its radial coordinate to the base rather than leaving a
          // Surface Nets centroid hovering over a curved or triangular terrain
          // facet.
          Axis dir = normalized(p);
          double base = layer.base(dir);
          auto boundary =
              layer.evaluate(dir * (radius + base), base, rock, &ids);
          if (std::abs(s.depth) < step && std::abs(boundary.sdf) < .001f &&
              dot(normal, dir.render()) > .12f)
            local = dir * (radius + base) - origin;
          float ao = std::clamp(
              1.f - .06f * std::max(0.f, s.depth) *
                        (1.f - .45f * dot(normal, dir.render())),
              .30f, 1.f);
          // True subterranean sky-occlusion: when solid rock overhangs a vertex
          // (cave walls, vaults, floors under roofs), trace a 7-ray upper
          // hemisphere through the voxel SDF so deep cavern interiors go dark
          // while portals and skylight shafts produce smooth penumbrae.
          if (s.depth > .4f || dot(normal, dir.render()) < .25f) {
            Axis probeStart = p + axis(normal) * .55;
            auto fastSdf = [&](Axis q) {
              auto it = layer.chunks().find(PlanetVoxels::key(q));
              double hq = elevation(normalized(q));
              return layer
                  .evaluate(q, hq, rock,
                            it == layer.chunks().end() ? nullptr
                                                       : &it->second.edits)
                  .sdf;
            };
            auto rayEscapes = [&](Axis rayDir) {
              double dist = 1.4;
              for (int stepIdx = 0; stepIdx < 6; ++stepIdx) {
                Axis q = probeStart + rayDir * dist;
                float sd = fastSdf(q);
                if (sd < -.05f)
                  return false;
                if (PlanetVoxels::altitude(q) > base + 1.0 && dist > 3.5)
                  return true;
                dist += std::clamp(double(sd) * .90, 1.8, 4.8);
                if (dist > 24.0)
                  return true;
              }
              return true;
            };
            bool straightUpOpen = rayEscapes(dir);
            if (!straightUpOpen) {
              Axis refAxis =
                  std::abs(dir.z) < .85 ? Axis{0, 0, 1} : Axis{0, 1, 0};
              Axis tangE = normalized(wedge(refAxis, dir));
              Axis tangN = wedge(dir, tangE);
              int openRays = 0;
              constexpr double tiltSin = 0.6427876; // sin(40 deg)
              constexpr double tiltCos = 0.7660444; // cos(40 deg)
              for (int r = 0; r < 6; ++r) {
                double ang = r * (3.14159265358979323846 / 3.0);
                Axis ray = normalized(dir * tiltCos +
                                      (tangE * std::cos(ang) +
                                       tangN * std::sin(ang)) *
                                          tiltSin);
                if (rayEscapes(ray))
                  ++openRays;
              }
              float skyFrac = float(openRays) / 7.f;
              float hemi = .50f + .50f * std::max(0.f, dot(normal, dir.render()));
              ao = std::clamp(.022f + .88f * skyFrac * hemi, .02f, .92f);
            }
          }
          vertex[k] = int(mesh.vertices.size());
          mesh.vertices.push_back(
              {local.render(), normal, s.depth, float(s.material), ao});
        }
    for (int z = 0; z < n; ++z)
      for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
          int k = at(x, y, z), stride[3]{1, side, side * side};
          for (int d = 0; d < 3; ++d) {
            bool solid = nodes[k].sdf < 0;
            if (solid == (nodes[k + stride[d]].sdf < 0))
              continue;
            int a = stride[(d + 1) % 3], b = stride[(d + 2) % 3];
            uint32_t q[4]{uint32_t(vertex[k]), uint32_t(vertex[k - a]),
                          uint32_t(vertex[k - a - b]), uint32_t(vertex[k - b])};
            if (!solid)
              std::swap(q[1], q[3]);
            mesh.indices.insert(mesh.indices.end(),
                                {q[0], q[1], q[2], q[0], q[2], q[3]});
          }
        }
    return mesh;
  }
};
} // namespace planet
