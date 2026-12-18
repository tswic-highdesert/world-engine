#pragma once
#include "landscape.hpp"
#include <cstdint>

namespace watershed {
// A periodic 1.5-km bank of bedrock detail. Coarse elevation bends the sample
// coordinates to break repetition. The same texels drive mesh, cave cuts and
// navigation. At its native resolution each sample represents three metres.
struct RockDetail {
  static constexpr int side = 512;
  std::vector<float> texels;
  void bake() {
    texels.resize(side * side);
    auto octave = [](int x, int z, int step, int salt) {
      int i = x / step, j = z / step, n = side / step;
      auto h = [&](int u, int v) {
        return outcrop_terrain::random01(uint32_t((u + n) % n) * 11717u +
                                         uint32_t((v + n) % n) * 8071u + salt);
      };
      float a = outcrop_terrain::smooth(float(x % step) / step),
            b = outcrop_terrain::smooth(float(z % step) / step);
      return (1 - b) * ((1 - a) * h(i, j) + a * h(i + 1, j)) +
             b * ((1 - a) * h(i, j + 1) + a * h(i + 1, j + 1));
    };
    for (int z = 0; z < side; ++z)
      for (int x = 0; x < side; ++x) {
        float seam = std::abs(2 * octave(x, z, 16, 19) - 1);
        texels[z * side + x] = .66f * (seam - .34f) +
                               .56f * (octave(x, z, 8, 131) - .5f) +
                               .25f * (octave(x, z, 4, 17) - .5f) +
                               .12f * (octave(x, z, 2, 571) - .5f);
      }
  }
  float sample(float x, float z, float y) const {
    float u = (x + .29f * z + .18f * y) / 3, v = (z - .23f * x - .21f * y) / 3;
    int i = int(std::floor(u)), j = int(std::floor(v));
    u -= i;
    v -= j;
    auto at = [&](int a, int b) {
      return texels[(b & (side - 1)) * side + (a & (side - 1))];
    };
    return (1 - v) * ((1 - u) * at(i, j) + u * at(i + 1, j)) +
           v * ((1 - u) * at(i, j + 1) + u * at(i + 1, j + 1));
  }
};
} // namespace watershed
