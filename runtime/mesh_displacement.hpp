#pragma once
#include "common.hpp"
#include <cstdint>
#include <fstream>
#include <map>
#include <stdexcept>

// Low-pass displacement from the same registered tile the fragment material
// samples. One texel is roughly the size of a mesh cell on the hero asset.
namespace mesh_displacement {
struct Tile {
  static constexpr int side = 32;
  std::array<uint8_t, side * side> texels{};
  bool present = false;
  explicit Tile(const std::filesystem::path &path) {
    if (!std::filesystem::exists(path))
      return; // Older material packs.
    std::ifstream f(path, std::ios::binary);
    if (!f.read(reinterpret_cast<char *>(texels.data()), texels.size()) ||
        f.peek() != EOF)
      throw std::runtime_error("Invalid mesh displacement tile: " +
                               path.string());
    present = true;
  }
  float sample(float u, float v) const {
    if (!present)
      return 0;
    float x = u * side - .5f, y = v * side - .5f;
    int i = int(std::floor(x)), j = int(std::floor(y));
    float s = x - i, t = y - j;
    auto at = [&](int dx, int dy) {
      return texels[((j + dy) & (side - 1)) * side + ((i + dx) & (side - 1))] /
             255.f;
    };
    return ((1 - s) * at(0, 0) + s * at(1, 0)) * (1 - t) +
           ((1 - s) * at(0, 1) + s * at(1, 1)) * t - .5f;
  }
};

struct ScanPair {
  Tile bark, wood;
  ScanPair(const std::filesystem::path &barkFile, const std::filesystem::path &woodFile)
      : bark(barkFile), wood(woodFile) {}
  explicit ScanPair(const std::filesystem::path &dir)
      : ScanPair(dir / "willow.r8", dir / "wood.r8") {}
};

// Move coincident copies together at UV boundaries, hard edges and between
// different materials. The change in geometric normal is shared while the
// original smooth/creased normal split survives.
template <class Offset>
inline void displace(std::vector<Vertex> &vertices, Offset offset) {
  struct Point {
    V3 shift{}, tilt{};
    int count = 0;
    float area = 0;
  };
  std::map<std::array<int, 3>, size_t> ids;
  std::vector<Point> points;
  std::vector<size_t> index;
  index.reserve(vertices.size());
  for (const auto &v : vertices) {
    std::array<int, 3> key = {int(std::lround(v.pos.x * 100000)),
                              int(std::lround(v.pos.y * 100000)),
                              int(std::lround(v.pos.z * 100000))};
    auto [it, inserted] = ids.try_emplace(key, points.size());
    if (inserted)
      points.emplace_back();
    auto &p = points[it->second];
    p.shift = p.shift + v.normal * offset(v);
    ++p.count;
    index.push_back(it->second);
  }
  for (auto &p : points)
    p.shift = p.shift * (1.f / p.count);
  for (size_t i = 0; i < vertices.size(); i += 3) {
    V3 a = vertices[i].pos, b = vertices[i + 1].pos, c = vertices[i + 2].pos;
    auto before = cross(b - a, c - a);
    auto updated = [&](int k) {
      return vertices[i + k].pos + points[index[i + k]].shift;
    };
    auto after = cross(updated(1) - updated(0), updated(2) - updated(0));
    float area = std::sqrt(dot(before, before));
    auto tilt = unit(after) * area - before;
    for (int k = 0; k < 3; ++k) {
      auto &p = points[index[i + k]];
      p.tilt = p.tilt + tilt;
      p.area += area;
    }
  }
  for (size_t i = 0; i < vertices.size(); ++i) {
    auto &v = vertices[i];
    const auto &p = points[index[i]];
    v.pos = v.pos + p.shift;
    v.normal = unit(v.normal + p.tilt * (1.f / std::max(1.e-8f, p.area)));
  }
}
} // namespace mesh_displacement
