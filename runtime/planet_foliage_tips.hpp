#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <vector>

// Free ends of real leaves, blades, fronds and twigs, read once from the
// foliage meshes so the Stage 5 dew-drops can hang from them.
//
// A tip is found in the mesh itself: the wind flex of a blade rises from its
// stem to its free end, so the outermost row of a blade is a connected group
// of vertices whose flex no neighbour exceeds. The row behind it gives the
// direction back toward the stem. Nothing here touches GL.
namespace planet::foliage_tips {

struct P3 {
  float x = 0.f, y = 0.f, z = 0.f;
};

inline P3 operator+(P3 a, P3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline P3 operator-(P3 a, P3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline P3 operator*(P3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float length(P3 a) { return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }

// Which vertex shader bends the mesh in the wind. `bend` below copies each.
enum class Sway : uint8_t { Woodland, Jungle, Riparian, MicroDetail };

// One free end in mesh space (before the instance scale).
struct Tip {
  P3 tip;              // the outermost point of the blade, frond or twig
  float tipFlex = 0.f; // its wind flex
  P3 back;             // centre of the vertex row behind it, toward the stem
  float backFlex = 0.f;
  float span = 0.f;    // width of the outermost row
};

struct Limits {
  float minFlex = 0.02f;    // stiffer ends are stems and trunks
  float maxSpan = 0.32f;    // wider rows are not a free end
  size_t maxRowVerts = 40;  // larger plateaus are whole parts, not an end
  float minSegment = 0.0015f;
};

// Reads the tips of one mesh slice. `pos(v)` returns a vertex position as
// P3, `flex(v)` its wind flex and `usable(v)` whether its material may carry
// dew (leaves, blades, fronds, twigs; not berries, bark or rock).
template <class Vertex, class Pos, class Flex, class Usable>
std::vector<Tip> extract(const std::vector<Vertex> &verts,
                         const std::vector<uint32_t> &indices, uint32_t firstIndex,
                         uint32_t indexCount, Pos pos, Flex flex, Usable usable,
                         Limits lim = {}) {
  std::vector<Tip> out;
  const size_t end = std::min<size_t>(indices.size(), size_t(firstIndex) + indexCount);
  std::unordered_map<uint32_t, std::vector<uint32_t>> adj;
  auto link = [&](uint32_t a, uint32_t b) {
    if (a == b)
      return;
    adj[a].push_back(b);
    adj[b].push_back(a);
  };
  for (size_t i = firstIndex; i + 3 <= end; i += 3) {
    const uint32_t a = indices[i], b = indices[i + 1], c = indices[i + 2];
    if (a >= verts.size() || b >= verts.size() || c >= verts.size())
      continue;
    link(a, b);
    link(b, c);
    link(c, a);
  }
  std::vector<uint32_t> keys;
  keys.reserve(adj.size());
  for (auto &kv : adj) {
    auto &n = kv.second;
    std::sort(n.begin(), n.end());
    n.erase(std::unique(n.begin(), n.end()), n.end());
    keys.push_back(kv.first);
  }
  std::sort(keys.begin(), keys.end()); // stable order, so tips come out deterministic

  auto isPeak = [&](uint32_t v) {
    const auto &V = verts[v];
    const float f = flex(V);
    if (!usable(V) || !(f >= lim.minFlex))
      return false;
    for (uint32_t n : adj[v])
      if (flex(verts[n]) > f + 1e-6f)
        return false;
    return true;
  };

  std::unordered_map<uint32_t, int> seen; // 1 = in a group already
  for (uint32_t seed : keys) {
    if (seen.count(seed) || !isPeak(seed))
      continue;
    const float f0 = flex(verts[seed]);
    const float tol = 1e-5f * std::max(1.f, f0);
    std::vector<uint32_t> group{seed};
    seen[seed] = 1;
    for (size_t g = 0; g < group.size(); ++g) {
      for (uint32_t n : adj[group[g]]) {
        if (seen.count(n))
          continue;
        if (std::abs(flex(verts[n]) - f0) <= tol && usable(verts[n])) {
          seen[n] = 1;
          group.push_back(n);
        }
      }
    }
    if (group.size() > lim.maxRowVerts)
      continue;
    P3 c{};
    for (uint32_t v : group)
      c = c + pos(verts[v]);
    c = c * (1.f / float(group.size()));
    float span = 0.f;
    for (uint32_t v : group)
      span = std::max(span, 2.f * length(pos(verts[v]) - c));
    if (span > lim.maxSpan)
      continue;
    // The row behind: neighbours of the group with less flex.
    P3 b{};
    float bf = 0.f;
    int nb = 0;
    std::vector<uint32_t> ring;
    for (uint32_t v : group)
      for (uint32_t n : adj[v])
        if (flex(verts[n]) < f0 - tol)
          ring.push_back(n);
    std::sort(ring.begin(), ring.end());
    ring.erase(std::unique(ring.begin(), ring.end()), ring.end());
    for (uint32_t n : ring) {
      b = b + pos(verts[n]);
      bf += flex(verts[n]);
      ++nb;
    }
    if (nb == 0)
      continue;
    b = b * (1.f / float(nb));
    bf /= float(nb);
    // A wide row (a frond card) ends in its middle vertex, not its sagging mean.
    P3 t = c;
    if (span > 0.04f) {
      float best = 1e30f;
      for (uint32_t v : group) {
        const float d = length(pos(verts[v]) - c);
        if (d < best) {
          best = d;
          t = pos(verts[v]);
        }
      }
    }
    if (length(t - b) < lim.minSegment)
      continue;
    out.push_back({t, f0, b, bf, span});
  }
  return out;
}

inline float smooth01(float lo, float hi, float v) {
  const float t = std::clamp((v - lo) / (hi - lo), 0.f, 1.f);
  return t * t * (3.f - 2.f * t);
}

// The prop scale the micro scatter's vertex shader applies with distance.
inline float microDetailFade(float distM, float fadeStartM, float fadeEndM) {
  return (1.f - smooth01(fadeStartM, fadeEndM, distM)) * smooth01(0.035f, 0.075f, distM);
}

// CPU copies of the foliage vertex shaders' wind bend. Each returns the bent
// local position in metres (scale applied), which the instance basis then
// turns into the world. Keep each in step with its shader:
//   Woodland    planet_woodland_foliage.hpp  foliageVertexSource
//   Jungle      planet_jungle_foliage.hpp    scene vertex shader
//   Riparian    planet_riparian_foliage.hpp  vertexSource
//   MicroDetail planet_micro_detail.hpp      micro vertex shader (scale is
//               the faded scale, `fade` the distance fade)
inline P3 bend(Sway sway, P3 inPos, float scale, float flex, float phase,
               float windTime, float windStrength, float fade = 1.f) {
  P3 p = inPos * scale;
  switch (sway) {
  case Sway::Woodland:
    if (flex > 0.001f && windStrength > 0.001f) {
      const float ph = windTime * 1.8f + phase * 6.28318f +
                       (inPos.x * 0.7f + inPos.y * 0.4f + inPos.z * 0.6f);
      const float s = windStrength * flex * (0.045f + 0.025f * std::sin(ph * 1.9f));
      p.x += std::sin(ph) * s;
      p.z += std::cos(ph * 0.83f) * s * 0.7f;
    }
    break;
  case Sway::Jungle:
    if (flex > 0.001f && windStrength > 0.001f) {
      const float ph = windTime * 1.65f + phase + p.y * 0.22f + p.x * 0.31f;
      const float s = std::sin(ph) * 0.65f + std::sin(ph * 2.13f + 1.1f) * 0.35f;
      const float amp = windStrength * flex * 0.14f * std::min(scale, 2.2f);
      p.x += s * amp;
      p.z += std::cos(ph * 0.87f + 0.6f) * amp * 0.72f;
    }
    break;
  case Sway::Riparian:
    if (flex > 0.001f) {
      const float gust = std::sin(windTime * 1.75f + phase * 6.283f + p.x * 0.65f + p.z * 0.55f);
      const float flutter = std::sin(windTime * 4.3f + phase * 13.7f + p.y * 2.1f);
      const float amp = (0.045f + 0.095f * windStrength) * flex * std::min(scale, 2.2f);
      p.x += (gust * 0.72f + flutter * 0.28f) * amp;
      p.z += (gust * 0.45f - flutter * 0.22f) * amp;
    }
    break;
  case Sway::MicroDetail:
    if (flex > 0.001f && fade > 0.01f) {
      const float gust = std::sin(windTime * 2.8f + phase * 6.2831853f + p.x * 18.f) *
                         (0.55f + 0.45f * std::cos(windTime * 1.45f - phase * 3.7f));
      const float s = flex * (0.0018f + 0.0032f * std::clamp(windStrength, 0.f, 2.f)) * gust * fade;
      p.x += s;
      p.z += s * 0.55f;
    }
    break;
  }
  return p;
}

} // namespace planet::foliage_tips
