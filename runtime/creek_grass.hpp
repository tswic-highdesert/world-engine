#pragma once

#include "root_vault.hpp"

namespace creek_grass {
using root_vault::Buffer;
using root_vault::hash;
using root_vault::random01;

inline void append(Buffer &out) {
  for (int side : {-1, 1}) {
    for (int colony = 0; colony < 56; ++colony) {
      uint32_t seed = hash(11923u + 313u * colony + 46349u * (side + 1));
      // Rhizomes follow moist contours. Long interrupted runs give way to
      // open gravel, shaded roots and sparse recruits at the higher margins.
      float centerZ = 18.f - 56.f * (colony + random01(seed)) / 56.f;
      float offset = .47f + 2.65f * std::pow(random01(seed + 1), 1.5f);
      float span = .69f + 1.72f * random01(seed + 2);
      float breadth = .32f + .53f * random01(seed + 3);
      float vigor = .62f + .54f * random01(seed + 4);
      int members = centerZ > -15.f ? 19 : 10;
      for (int j = 0; j < members; ++j) {
        uint32_t k = hash(seed + j * 239u);
        float angle = root_vault::tau * random01(k);
        float radial = std::sqrt(random01(k + 1));
        float z = centerZ + span * radial * std::sin(angle);
        float margin = offset + breadth * radial * std::cos(angle) +
                       .15f * std::sin(1.5f * z);
        float x = root_vault::streamCenter(z) +
                  side * (root_vault::streamWidth(z) + margin);
        float h = root_vault::height(x, z);
        if (h < root_vault::waterY + .19f || margin < .23f ||
            (side < 0 && z > 3.f && z < 8.8f && margin < 1.40f))
          continue;
        float sx = (root_vault::height(x + .16f, z) -
                    root_vault::height(x - .16f, z)) /
                   .32f;
        float sz = (root_vault::height(x, z + .16f) -
                    root_vault::height(x, z - .16f)) /
                   .32f;
        if (sx * sx + sz * sz > 1.25f * 1.25f)
          continue;
        float age = random01(k + 2);
        float size = vigor * (.24f + .32f * age + .13f * (1.f - radial));
        bool flowering = age > .74f && j % 9 == 0;
        // The seed's lower bits select straw and seed-head phenology in the
        // shared generator. Only mature members lift a head above each colony.
        uint32_t growth = flowering ? (k & ~7u) : (k | 1u);
        outcrop_terrain::addSedge(out, x, z, size, growth,
                                  z < -15.f ? 4 : 5 + int(3 * age),
                                  root_vault::height);
      }
    }
  }
}
} // namespace creek_grass
