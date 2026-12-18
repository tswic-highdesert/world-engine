#pragma once

#include "common.hpp"
#include <cstdint>
#include <fstream>
#include <stdexcept>

// World north points towards the western escarpment. The raster holds source
// elevations in metres, independent of the horizontal and vertical art scales.
namespace massif {
inline constexpr int side = 768;
inline std::vector<uint16_t> elevations;

inline void load(const std::filesystem::path &path) {
  std::ifstream file(path, std::ios::binary);
  std::string magic;
  int width = 0, height = 0, maximum = 0;
  if (!(file >> magic >> width >> height >> maximum) || magic != "P5" ||
      width != side || height != side || maximum != 65535 || file.get() != '\n')
    throw std::runtime_error("Invalid alpine elevation map: " + path.string());
  std::vector<unsigned char> bytes(2 * side * side);
  if (!file.read(reinterpret_cast<char *>(bytes.data()), bytes.size()))
    throw std::runtime_error("Incomplete alpine elevation map: " +
                             path.string());
  elevations.resize(side * side);
  for (size_t i = 0; i < elevations.size(); ++i)
    elevations[i] = uint16_t(bytes[2 * i] * 256 + bytes[2 * i + 1]);
}

inline float relief(float x, float z) {
  if (elevations.empty())
    return 0.f;
  const float px = 416.7f + (z + 290.f) * 1.65f;
  const float py = 498.7f - (x + 35.f) * 1.05f;
  if (px < 0 || py < 0 || px >= side - 1 || py >= side - 1)
    return 0.f;
  int i = int(px), j = int(py);
  auto horizontal = [&](int row) {
    int index = row * side + i;
    return elevations[index] +
           (px - i) * (float(elevations[index + 1]) - elevations[index]);
  };
  float a = horizontal(j);
  float metres = a + (py - j) * (horizontal(j + 1) - a);
  float margin = std::min({px, py, side - 1 - px, side - 1 - py});
  return std::max(0.f, metres - 2180.f) * .057f *
         std::clamp(margin / 24.f, 0.f, 1.f);
}
} // namespace massif
