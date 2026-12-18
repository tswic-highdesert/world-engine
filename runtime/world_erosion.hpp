#pragma once
#include "common.hpp"
#include <cstdint>

namespace watershed {
// Route rainfall to the steepest downhill neighbour. Donor counts give a
// topological order, so the discharge at a confluence includes both catchments.
// Incision depends on discharge and slope. Widening the incision one cell on
// either side leaves talus at the foot of the cut instead of one-cell trenches.
inline std::vector<uint8_t>
erodeWatershed(std::vector<float> &height, int n, float metres,
               const std::vector<uint8_t> &erodibility) {
  const int size = n * n;
  std::vector<int> receiver(size, -1), ready;
  std::vector<uint8_t> donors(size);
  std::vector<float> discharge(size, 1.f), cut(size);
  for (int z = 1; z < n - 1; ++z)
    for (int x = 1; x < n - 1; ++x) {
      int i = z * n + x;
      float steepest = 0;
      for (int dz = -1; dz <= 1; ++dz)
        for (int dx = -1; dx <= 1; ++dx) {
          int j = i + dz * n + dx;
          float fall = (height[i] - height[j]) * (dx && dz ? .7071068f : 1.f);
          if (fall > steepest) {
            steepest = fall;
            receiver[i] = j;
          }
        }
      if (receiver[i] >= 0)
        ++donors[receiver[i]];
    }
  ready.reserve(size / 3);
  for (int i = 0; i < size; ++i)
    if (!donors[i])
      ready.push_back(i);
  while (!ready.empty()) {
    int i = ready.back();
    ready.pop_back();
    int j = receiver[i];
    if (j < 0)
      continue;
    discharge[j] += discharge[i];
    if (--donors[j] == 0)
      ready.push_back(j);
  }
  std::vector<uint8_t> runoff(size);
  for (int i = 0; i < size; ++i) {
    int j = receiver[i];
    float logArea = std::log2(discharge[i]);
    runoff[i] = uint8_t(255 * std::min(1.f, logArea / 11));
    if (j < 0)
      continue;
    float slope = std::clamp((height[i] - height[j]) / metres, 0.f, 1.6f);
    cut[i] =
        std::min(92.f, (1.6f + 6 * slope) * logArea) * erodibility[i] / 255.f;
  }
  for (int z = 1; z < n - 1; ++z)
    for (int x = 1; x < n - 1; ++x) {
      int i = z * n + x;
      float apron = .18f * (cut[i - n] + cut[i + n] + cut[i - 1] + cut[i + 1]);
      height[i] -= (.54f * cut[i] + apron) * erodibility[i] / 255.f;
    }
  return runoff;
}
} // namespace watershed
