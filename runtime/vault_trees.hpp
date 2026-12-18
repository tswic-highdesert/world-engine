#pragma once
#include "root_vault.hpp"
#include "tree_bundle.hpp"

namespace vault_trees {
inline std::filesystem::path file(const std::filesystem::path &dir, int seed) {
  return dir / ("vault-tree-" + std::to_string(seed) + ".bin");
}

// Conform only the lower roots to the bank. Apply the inverse transpose
// of the same vertical warp to normals, including its height derivative.
inline void plant(tree_bundle::Bundle &dest, const std::filesystem::path &path,
                  int host) {
  if (!std::filesystem::exists(path) || dest.sectors.count(host))
    return;
  tree_bundle::Bundle source;
  source.load(path, 1, 0);
  if (source.sites.size() != 1 || source.materials != dest.materials)
    throw std::runtime_error("Incompatible whole-tree package: " +
                             path.string());
  auto site = source.sites.front();
  const auto &landmark = root_vault::landmarks[host];
  const float base = root_vault::height(landmark.x, landmark.z);
  const float scale = landmark.h / site.high.y;
  V3 low{1.e6f, 1.e6f, 1.e6f}, high{-1.e6f, -1.e6f, -1.e6f};
  for (auto &v : source.vertices) {
    V3 p = v.pos * scale;
    p.x += landmark.x;
    p.z += landmark.z;
    float t = std::clamp(p.y / 8.f, 0.f, 1.f);
    float weight = 1.f - t * t * (3.f - 2.f * t);
    float ground = 0;
    if (weight > 0) {
      ground = root_vault::height(p.x, p.z) - base;
      constexpr float e = .025f;
      float dx = (root_vault::height(p.x + e, p.z) -
                  root_vault::height(p.x - e, p.z)) /
                 (2 * e);
      float dz = (root_vault::height(p.x, p.z + e) -
                  root_vault::height(p.x, p.z - e)) /
                 (2 * e);
      float ny = v.normal.y / (1.f - 6.f * t * (1.f - t) * ground / 8.f);
      v.normal = unit(
          {v.normal.x - ny * weight * dx, ny, v.normal.z - ny * weight * dz});
    }
    p.y += base + weight * ground;
    v.pos = p;
    low = {std::min(low.x, p.x), std::min(low.y, p.y), std::min(low.z, p.z)};
    high = {std::max(high.x, p.x), std::max(high.y, p.y),
            std::max(high.z, p.z)};
  }
  site.low = low;
  site.high = high;
  site.host = host;
  site.wholeTree = true;
  for (auto &draw : site.levels) {
    draw.firstVertex += int(dest.vertices.size());
    draw.firstIndex += dest.indices.size();
  }
  dest.vertices.insert(dest.vertices.end(), source.vertices.begin(),
                       source.vertices.end());
  dest.indices.insert(dest.indices.end(), source.indices.begin(),
                      source.indices.end());
  dest.sectors.emplace(host, -1);
  dest.sites.push_back(site);
}
} // namespace vault_trees
