#pragma once
#include "world_terrain.hpp"

namespace watershed {
// Each gallery doubles back through a coastal spur. Its first and last rings
// lie out in the valley air. The intervening rings pass beneath solid rock.
struct Gallery {
  static constexpr int steps = 256;
  struct Ring {
    float x, y, rx, ry;
  };
  float start, length, side;
  std::array<Ring, steps + 1> rings;
  Gallery(float startZ, float run, float bankSide, float penetration,
          float altitude, float span = 1)
      : start(startZ), length(run), side(bankSide) {
    for (int i = 0; i <= steps; ++i) {
      float t = float(i) / steps, z = start + length * t;
      float bow = std::sin(3.14159265f * t), chamber = bell((t - .5f) / .16f);
      float x = riverX(z) + side * (std::max(0.f, bankWidth(z, side) - 310) +
                                    penetration * bow);
      float y = level(start + length) + altitude + 8 * std::sin(t * 6.28f);
      rings[i] = {x, y,
                  span * (36 + 21 * chamber + 4 * std::sin(t * 27) +
                          3 * std::sin(t * 53)),
                  span * (25 + 18 * chamber + 3 * std::sin(t * 19))};
    }
  }
  Ring at(float z) const {
    float f = std::clamp((z - start) * steps / length, 0.f, float(steps));
    int i = std::min(int(f), steps - 1);
    float t = f - i;
    auto a = rings[i], b = rings[i + 1];
    return {a.x + t * (b.x - a.x), a.y + t * (b.y - a.y),
            a.rx + t * (b.rx - a.rx), a.ry + t * (b.ry - a.ry)};
  }
  V3 center(float t) const {
    float z = start + length * t;
    auto r = at(z);
    return {r.x, r.y, z};
  }
  // Fractures scale an elliptical section radially. Angular terms form a
  // broken vault, two sloping walls and an uneven passage floor.
  static float section(float a, float t) {
    return 1 + .109f * std::cos(3 * a + .7f) +
           .068f * std::sin(5 * a + t * 13) + .040f * std::cos(8 * a - t * 21) +
           .046f * std::sin(2 * a + t * 34) +
           .022f * std::abs(std::sin(7 * a + t * 86));
  }
  bool contains(V3 p, float margin = 0) const {
    if (p.z < start || p.z > start + length)
      return false;
    auto r = at(p.z);
    float x = (p.x - r.x) / (r.rx - margin), y = (p.y - r.y) / (r.ry - margin);
    float radius = section(std::atan2(y, x), (p.z - start) / length);
    return x * x + y * y < radius * radius;
  }
};
inline const std::array<Gallery, 3> caves{
    {{lowerFall + 96, 1488, -1, 1030, 66},
     {8832, 2304, 1, 1620, 80},
     {-12048, 1560, -1, 1110, 99, 1.65f}}};
inline bool clear(const Terrain &terrain, V3 p) {
  if (p.y >= terrain.ground(p.x, p.z) + 1.5f)
    return true;
  for (const auto &c : caves)
    if (c.contains(p, 1.5f))
      return true;
  return false;
}
} // namespace watershed
