#pragma once

#include "landscape.hpp"
#include <limits>
#include <stdexcept>

namespace creek_bed {
// Cell centres coincide with the texel centres in the renderer's flow maps.
// Rows increase downstream, from the head of the gorge to the open pool.
struct Bed {
  static constexpr float minX = -7.f, minZ = -44.f, dx = .20f;
  static constexpr float width = 21.f, length = 68.f;
  static constexpr int nx = int(width / dx + .5f), nz = int(length / dx + .5f);
  static constexpr float maxX = minX + nx * dx, maxZ = minZ + nz * dx;
  static constexpr float x(int column) { return minX + (column + .5f) * dx; }
  static constexpr float z(int row) { return minZ + (row + .5f) * dx; }
  std::vector<float> height;
};

// The rendered top surface of every projected triangle competes at each cell
// centre. Winding is immaterial; steep-sided rocks share the same test as soil.
inline Bed bake(const std::vector<Vertex> &scene) {
  Bed bed;
  bed.height.assign(Bed::nx * Bed::nz, -std::numeric_limits<float>::infinity());
  for (size_t i = 0; i + 2 < scene.size(); i += 3) {
    const auto &first = scene[i];
    int material = int(first.kind + .5f);
    bool soil = material == 3 || material == 14 || material == 48;
    bool rock =
        material == 11 || material == 17 || (material == 24 && first.v < 1.5f);
    bool wood = material == 6 || material == 7 || material == 19 ||
                (material >= 30 && material <= 32);
    if (!(soil || rock || wood))
      continue;
    V3 a = first.pos, b = scene[i + 1].pos, c = scene[i + 2].pos;
    // A depth-averaged river runs beneath the fallen bridge and its hanging
    // roots. Only wood and moss within reach of the creek enter the
    // heightfield.
    constexpr float woodCeiling = outcrop_terrain::seaLevel + .65f;
    if (wood && std::min({a.y, b.y, c.y}) > woodCeiling)
      continue;
    int x0 = std::max(
        0, int(std::ceil((std::min({a.x, b.x, c.x}) - Bed::x(0)) / Bed::dx)));
    int x1 = std::min(
        Bed::nx - 1,
        int(std::floor((std::max({a.x, b.x, c.x}) - Bed::x(0)) / Bed::dx)));
    int z0 = std::max(
        0, int(std::ceil((std::min({a.z, b.z, c.z}) - Bed::z(0)) / Bed::dx)));
    int z1 = std::min(
        Bed::nz - 1,
        int(std::floor((std::max({a.z, b.z, c.z}) - Bed::z(0)) / Bed::dx)));
    if (x1 < x0 || z1 < z0)
      continue;
    V3 ab = b - a, ac = c - a;
    float det = ab.x * ac.z - ab.z * ac.x;
    if (std::abs(det) < 1.e-10f)
      continue;
    float inverse = 1.f / det;
    for (int j = z0; j <= z1; ++j) {
      float dz = Bed::z(j) - a.z;
      for (int k = x0; k <= x1; ++k) {
        float dx = Bed::x(k) - a.x;
        float u = (dx * ac.z - dz * ac.x) * inverse,
              v = (dz * ab.x - dx * ab.z) * inverse;
        if (u < -1.e-5f || v < -1.e-5f || u + v > 1.00001f)
          continue;
        float y = a.y + u * ab.y + v * ac.y;
        if (wood && y > woodCeiling)
          continue;
        float &at = bed.height[j * Bed::nx + k];
        at = std::max(at, y);
      }
    }
  }
  if (std::any_of(bed.height.begin(), bed.height.end(),
                  [](float y) { return !std::isfinite(y); }))
    throw std::runtime_error("Creek bathymetry has uncovered terrain cells");
  return bed;
}
} // namespace creek_bed
