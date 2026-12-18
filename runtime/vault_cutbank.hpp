#pragma once

#include "root_vault_bank.hpp"

// This short alluvial shelf follows the outside of the creek bend. The profile
// folds back underneath its lip, so a grazing view can see into the recess.
namespace vault_cutbank {
using root_vault::Buffer;
using root_vault::noise;
using root_vault::random01;
using root_vault::smooth;

inline V3 profile(float z, int band) {
  float shore = root_vault::streamCenter(z) - root_vault::streamWidth(z);
  float end = smooth((z - 3.0f) / .92f) * smooth((8.8f - z) / 1.13f);
  float ripple = noise(z * 1.4f, .56f);
  float edge =
      shore - .08f + .32f * (ripple - .5f) + .13f * std::sin(z * 2.31f);
  float crown = root_vault::height(edge - 1.03f, z) + .22f * ripple;
  // Profile runs from the buried top inland, over the projecting lip, around
  // the underside, and back out to the sediment at the waterline.
  constexpr float dx[] = {-1.42f, -.82f, -.36f, -.07f, .03f,
                          -.13f,  -.51f, -.53f, -.27f, .14f};
  constexpr float drop[] = {0,    .015f, .019f, .050f, .16f,
                            .24f, .31f,  .62f,  .80f,  1.13f};
  // Slumped sections interrupt the rim where saturated soil gave way.
  float slump = smooth((noise(z * 1.55f, 6.1f) - .31f) / .37f);
  float weathering = noise(z * 8.3f, band * .39f) - .5f;
  float x = edge + dx[band] - .36f * slump + .079f * weathering;
  float ground = root_vault::height(x, z);
  float y = crown - .38f * slump - drop[band] * (.78f + .29f * ripple) +
            .081f * weathering;
  if (band == 0 || band == 9)
    y = ground - .085f;
  return {x, ground - .085f + end * (y - ground + .085f), z};
}

// Find the soil under a crown or a fallen blade on the projecting shelf.
// Upright blades can grow above the recess while the undercut stays open.
inline float shelfHeight(float x, float z) {
  float ground = root_vault::height(x, z);
  V3 left = profile(z, 0);
  for (int band = 1; band <= 3; ++band) {
    V3 right = profile(z, band);
    if (x >= left.x && x <= right.x) {
      float t = (x - left.x) / (right.x - left.x);
      return std::max(ground, left.y + t * (right.y - left.y));
    }
    left = right;
  }
  return ground;
}

inline void append(Buffer &out, bool dressed, uint32_t stoneSeed = 0) {
  constexpr int segments = 78, bands = 10;
  for (int j = 0; j < segments; ++j) {
    float z = 3.f + 5.8f * float(j) / segments;
    float next = 3.f + 5.8f * float(j + 1) / segments;
    for (int b = 0; b + 1 < bands; ++b) {
      auto vertex = [&](float at, int i) {
        V3 tangent = profile(at + .01f, i) - profile(at - .01f, i);
        V3 side =
            unit(profile(at, std::min(i + 1, bands - 1)) - profile(at, i)) +
            unit(profile(at, i) - profile(at, std::max(0, i - 1)));
        V3 n = unit(cross(tangent, side));
        V3 p = profile(at, i);
        // The damp soil exposed beneath the moss has its own cut face.
        float material = b < 3 ? 19.f : 48.f;
        return Vertex{p, n, .53f, .75f, material};
      };
      root_vault::quad(out, vertex(z, b), vertex(next, b), vertex(next, b + 1),
                       vertex(z, b + 1));
    }
  }
  if (!dressed)
    return;

  for (unsigned i = 0; i < 230; ++i) {
    uint32_t key = root_vault::hash(43651u + i);
    float z = 3.35f + 5.04f * random01(key);
    float across = random01(key + 1);
    float cover = noise(z * 1.17f, across * 1.2f + 3.f);
    if (cover < .33f || std::abs(z - 5.22f) < .40f)
      continue;
    float lip = profile(z, 3).x;
    float x = lip - .09f - across * .78f;
    outcrop_terrain::addSedge(out, x, z, .19f + .26f * cover, key, 5, shelfHeight);
  }

  auto pocket = profile(5.22f, 7);
  creek_stone::append(out, pocket + V3{.30f, -.32f, 0}, {.83f, .56f, .96f},
                           .72f, 11143u ^ stoneSeed);
  for (int i = 0; i < 28; ++i) {
    unsigned seed = root_vault::hash(i + 3761);
    float z = 4.0f + 3.88f * random01(seed);
    V3 p = profile(z, 1);
    // Plants root on the damp shelf. Leave the exposed stone and eroded face
    // bare.
    if (std::abs(z - pocket.z) > .52f)
      root_vault_bank::dividedFronds(out, p, .24f + .48f * random01(seed + 1),
                                     seed);
    V3 inclusion = profile(z, 6);
    float r = .022f + .068f * random01(seed + 4);
    creek_stone::append(out, inclusion + V3{.03f, -.04f, 0},
                      {r, .73f * r, 1.2f * r},
                      random01(seed + 5) * root_vault::tau, seed ^ stoneSeed);
    V3 top = profile(z, 5);
    float length = .11f + .32f * random01(seed + 2);
    float hook = .11f * (random01(seed + 3) - .5f);
    std::array<V3, 4> path{top + V3{-.04f, .07f, 0}, top,
                           top + V3{.02f, -length * .42f, hook},
                           top + V3{-.025f, -length, hook + .025f}};
    outcrop_forest::limb(
        out, path, std::array<float, 4>{.014f, .010f, .006f, .0017f}, z, 6);
  }
}
} // namespace vault_cutbank
