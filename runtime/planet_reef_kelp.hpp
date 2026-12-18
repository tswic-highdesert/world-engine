#pragma once
#include "pbr_asset.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace planet::reef {
// Giant kelp hangs from the inner span of a basalt arch. The curtain is
// generated in the arch's own model space from the underside of its cooked
// mesh, so the same seat and scale place both. Fronds gather against the
// piers and leave the middle of the opening clear. Each blade carries its
// distance from the holdfast in v; the vertex shader sways it from there.
struct KelpCurtainShape {
  int bins = 0;
  float x0 = 0, step = 0, floorCut = 0;
  std::array<float, 96> under{};
  int first = -1, last = -1;
  float zMid = 0, slab = 0;
  float at(float x) const {
    float f = std::clamp((x - x0) / step - .5f, float(first), float(last));
    int i = int(f), j = std::min(i + 1, last);
    float t = f - float(i);
    return under[size_t(i)] + (under[size_t(j)] - under[size_t(i)]) * t;
  }
};

inline KelpCurtainShape measureArch(const pbr_asset::Package &arch) {
  KelpCurtainShape s;
  s.bins = int(s.under.size());
  V3 low = arch.boundsLow, high = arch.boundsHigh;
  float height = high.y - low.y;
  if (height <= 0 || high.x <= low.x || arch.vertices.empty())
    return s;
  s.x0 = low.x;
  s.step = (high.x - low.x) / float(s.bins);
  s.floorCut = low.y + .16f * height;
  s.zMid = .5f * (low.z + high.z);
  s.slab = .32f * (high.z - low.z);
  const float empty = high.y + height;
  s.under.fill(empty);
  for (const auto &v : arch.vertices) {
    if (v.pos.y <= s.floorCut || std::abs(v.pos.z - s.zMid) > s.slab)
      continue;
    int i = std::clamp(int((v.pos.x - low.x) / s.step), 0, s.bins - 1);
    s.under[size_t(i)] = std::min(s.under[size_t(i)], v.pos.y);
  }
  // The opening is the widest run of bins whose lowest stone stands well
  // above the bed but still under the span.
  auto open = [&](int i) {
    float u = s.under[size_t(i)];
    return u < empty && u > low.y + .42f * height;
  };
  int bestFirst = -1, bestLast = -1;
  for (int i = 0; i < s.bins;) {
    if (!open(i)) {
      ++i;
      continue;
    }
    int j = i;
    while (j + 1 < s.bins && open(j + 1))
      ++j;
    if (j - i > bestLast - bestFirst)
      bestFirst = i, bestLast = j;
    i = j + 1;
  }
  if (bestFirst < 0 || bestLast - bestFirst < 4)
    return s;
  // Smooth the measured underside so blade roots follow the vault.
  std::array<float, 96> smooth = s.under;
  for (int i = bestFirst; i <= bestLast; ++i) {
    float sum = 0, weight = 0;
    for (int k = -2; k <= 2; ++k) {
      int j = std::clamp(i + k, bestFirst, bestLast);
      float w = 3.f - std::abs(float(k));
      sum += w * s.under[size_t(j)];
      weight += w;
    }
    smooth[size_t(i)] = sum / weight;
  }
  s.under = smooth;
  s.first = bestFirst;
  s.last = bestLast;
  return s;
}

// The package and its decoded blade texture. The texture blob carries no
// PNG bytes; the GPU upload takes the decoded pixels directly.
struct KelpCurtainMesh {
  pbr_asset::Package package;
  uint32_t width = 0, height = 0;
  std::vector<uint8_t> rgba;
};

inline KelpCurtainMesh kelpCurtain(const pbr_asset::Package &arch) {
  KelpCurtainMesh upload;
  auto shape = measureArch(arch);
  if (shape.first < 0)
    return upload;
  auto &pkg = upload.package;
  uint32_t state = 0x9e3779b9u;
  auto rand = [&] {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return float(state >> 8) / 16777216.f;
  };
  float left = shape.x0 + shape.step * float(shape.first),
        right = shape.x0 + shape.step * float(shape.last + 1);
  float centre = .5f * (left + right), half = .5f * (right - left);
  float bedY = arch.boundsLow.y;
  const int along = 26;
  for (int frond = 0; frond < 32; ++frond) {
    float side = frond % 2 ? 1.f : -1.f;
    // Lush golden-amber kelp curtains drape down both inner arch shoulders
    // while leaving the central sunlit portal clear for the ribbon swimmer.
    float wall = std::pow(rand(), .32f);
    float x = centre + side * half * (.36f + .52f * wall);
    float roof = shape.at(x);
    float z = shape.zMid + (rand() * 2.f - 1.f) * shape.slab * .85f;
    float drop = (roof - bedY) * (.26f + .44f * wall + .10f * rand());
    int blades = 2 + int(rand() * 2.6f);
    for (int b = 0; b < blades; ++b) {
      float length = drop * (.74f + .30f * rand());
      float width = .26f + .24f * rand();
      float curl = side * -(.04f + .10f * rand()) * length;
      float lean = (rand() - .35f) * .30f * length;
      float facing = (rand() - .5f) * 1.1f, twist = (rand() - .5f) * 2.4f;
      float wobble = 6.f + 5.f * rand(), phase = rand() * 6.2832f;
      V3 root{x + (rand() - .5f) * .22f, roof + .30f, z + (rand() - .5f) * .3f};
      uint32_t base = uint32_t(pkg.vertices.size());
      for (int k = 0; k <= along; ++k) {
        float t = float(k) / along;
        V3 c = root + V3{curl * std::pow(t, 1.6f) +
                             .07f * length * t * std::sin(wobble * t + phase),
                         -length * t,
                         lean * t * t +
                             .05f * length * t * std::cos(.8f * wobble * t + phase)};
        float dt = 1.f / along;
        V3 next = root + V3{curl * std::pow(t + dt, 1.6f) +
                                .07f * length * (t + dt) *
                                    std::sin(wobble * (t + dt) + phase),
                            -length * (t + dt),
                            lean * (t + dt) * (t + dt) +
                                .05f * length * (t + dt) *
                                    std::cos(.8f * wobble * (t + dt) + phase)};
        V3 tangent = unit(next - c);
        float theta = facing + twist * t;
        V3 across = unit(V3{std::cos(theta), 0, std::sin(theta)});
        across = unit(across - tangent * dot(across, tangent));
        V3 normal = unit(cross(across, tangent));
        // A narrow stipe opens into a long blade that tapers at the tip.
        float w = width * (.18f + .82f * std::min(1.f, t / .14f)) *
                  (1.f - .45f * t * t) *
                  (1.f - .78f * std::max(0.f, (t - .86f) / .14f));
        for (int e = -1; e <= 1; ++e) {
          float ruffle = std::abs(float(e)) * .035f * std::min(1.f, t * 5.f) *
                         std::sin(41.f * t + phase + 1.7f * float(e));
          pbr_asset::PbrVertex v;
          v.pos = c + across * (.5f * w * float(e)) + normal * ruffle;
          v.normal = normal;
          v.tx = across.x, v.ty = across.y, v.tz = across.z, v.tw = 1.f;
          v.u = .5f + .5f * float(e);
          v.v = t;
          pkg.vertices.push_back(v);
        }
        if (k)
          for (uint32_t e = 0; e < 2; ++e) {
            uint32_t a = base + uint32_t(k - 1) * 3 + e, c0 = a + 3;
            pkg.indices.insert(pkg.indices.end(), {a, a + 1, c0, a + 1, c0 + 1, c0});
          }
      }
    }
  }
  V3 lo{1e9f, 1e9f, 1e9f}, hi{-1e9f, -1e9f, -1e9f};
  for (const auto &v : pkg.vertices) {
    lo = {std::min(lo.x, v.pos.x), std::min(lo.y, v.pos.y), std::min(lo.z, v.pos.z)};
    hi = {std::max(hi.x, v.pos.x), std::max(hi.y, v.pos.y), std::max(hi.z, v.pos.z)};
  }
  pkg.boundsLow = lo;
  pkg.boundsHigh = hi;
  pkg.center = (lo + hi) * .5f;
  pkg.radius = std::sqrt(dot(hi - lo, hi - lo)) * .5f;
  pkg.parts.push_back({"kelp-curtain", -1, {}, lo, hi});
  pbr_asset::Material blade;
  blade.name = "kelp-blade";
  blade.roughness = .42f;
  blade.alphaMode = pbr_asset::AlphaMode::Mask;
  blade.alphaCutoff = .5f;
  blade.doubleSided = true;
  blade.albedoTex = 0;
  pkg.materials.push_back(blade);
  pkg.submeshes.push_back({0, 0, 0, 0, uint32_t(pkg.indices.size())});
  pkg.lods.push_back({0, 1});
  // Blade albedo: golden olive with a darker midrib, fine longitudinal
  // veins, bullate blisters and a ruffled, slightly ragged margin.
  constexpr uint32_t W = 64, H = 512;
  auto &tex = upload;
  tex.width = W;
  tex.height = H;
  tex.rgba.resize(W * H * 4);
  auto hash = [](uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return float((x ^ (x >> 16)) >> 8) / 16777216.f;
  };
  auto noise = [&](float p, uint32_t key) {
    float i = std::floor(p), f = p - i;
    f = f * f * (3 - 2 * f);
    return hash(uint32_t(int(i)) * 2654435761u ^ key) * (1 - f) +
           hash(uint32_t(int(i) + 1) * 2654435761u ^ key) * f;
  };
  for (uint32_t y = 0; y < H; ++y) {
    float v = (y + .5f) / H;
    float rag = .80f + .14f * noise(v * 70.f, 11u) + .06f * noise(v * 190.f, 29u);
    for (uint32_t x = 0; x < W; ++x) {
      float u = (x + .5f) / W, across = std::abs(2.f * u - 1.f);
      float rib = std::exp(-across * across * 60.f);
      float vein = .5f + .5f * std::sin(u * 46.f + 3.f * noise(v * 9.f, 7u));
      float blister = noise(v * 120.f + 17.f * u, 3u) * noise(u * 9.f + v * 40.f, 5u);
      float shade = (.86f + .20f * blister + .05f * vein) * (1.f - .28f * rib);
      float tip = std::min(1.f, v * 1.4f);
      float r = (.48f + .14f * tip) * shade, g = (.38f + .10f * tip) * shade,
            b = (.11f + .02f * tip) * shade;
      uint8_t *p = &tex.rgba[(y * W + x) * 4];
      p[0] = uint8_t(std::clamp(r, 0.f, 1.f) * 255.f);
      p[1] = uint8_t(std::clamp(g, 0.f, 1.f) * 255.f);
      p[2] = uint8_t(std::clamp(b, 0.f, 1.f) * 255.f);
      p[3] = across < rag ? 255 : 0;
    }
  }
  pbr_asset::TextureBlob blob;
  blob.width = W;
  blob.height = H;
  blob.isSrgb = true;
  pkg.textures.push_back(std::move(blob));
  return upload;
}
} // namespace planet::reef
