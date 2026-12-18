#pragma once
#include "pbr_asset.hpp"
#include "planet_frame.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <vector>

// Solid biome props that Cliff Runner and other climbers collide with.
//
// Each biome layer (woodland trees and props, highlands, desert, shore and
// riparian scatter) publishes the solid part of what it draws whenever it
// repopulates: a world anchor, the same right/up/back basis and scale the
// renderer uses, and a collision shape in the prop's model space. Contact-mesh
// builders read the registry instead of re-running every biome's scatter, so
// collision always matches the rendered placement exactly.
//
// The registry is main-thread state, like the layers that fill it.
namespace planet::solid_props {

enum class Source : uint8_t {
  WoodlandTrees,
  WoodlandProps,
  Highlands,
  Desert,
  Shore,
  Riparian,
  Count
};

// What the surface is made of. Bark can be climbed and perched on; rock and
// ice are solid walls and floors.
enum class Surface : uint8_t { Bark, Rock, Ice };

// Collision triangles in model space (three points per triangle).
struct Shape {
  std::vector<V3> tris;
  V3 lo{1e9f, 1e9f, 1e9f}, hi{-1e9f, -1e9f, -1e9f};
  // Horizontal (x/z) radius of every point about the model origin.
  float bound = 0.f;
  // Signed enclosed volume: positive when the triangles wind outward.
  float volume = 0.f;

  void add(V3 a, V3 b, V3 c) {
    volume += dot(a, cross(b, c)) * (1.f / 6.f);
    for (V3 p : {a, b, c}) {
      tris.push_back(p);
      lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
      hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
      bound = std::max(bound, std::sqrt(p.x * p.x + p.z * p.z));
    }
  }
  size_t triangles() const { return tris.size() / 3; }
};

struct Solid {
  Axis foot{};  // Model origin, planet-centred metres.
  Axis dir{};   // normalized(foot), kept for fast range tests.
  V3 right{1, 0, 0}, up{0, 1, 0}, back{0, 0, 1};
  float scale = 1.f;
  float reach = 1.f; // Horizontal metres from `foot` that cover the solid.
  Surface surface = Surface::Rock;
  uint16_t kind = 0; // Species or mesh kind in the publishing layer.
  std::shared_ptr<const Shape> shape;

  // Model-space point to planet-centred metres.
  Axis point(V3 p) const {
    return foot + axis(right * (p.x * scale) + up * (p.y * scale) +
                       back * (p.z * scale));
  }
};

inline Solid make(Axis foot, V3 right, V3 up, V3 back, float scale,
                  Surface surface, uint16_t kind,
                  std::shared_ptr<const Shape> shape) {
  Solid s;
  s.foot = foot;
  s.dir = normalized(foot);
  s.right = right;
  s.up = up;
  s.back = back;
  s.scale = scale;
  s.surface = surface;
  s.kind = kind;
  float vertical = shape ? std::max(std::abs(shape->lo.y), std::abs(shape->hi.y)) : 0.f;
  s.reach = shape ? (shape->bound + vertical) * scale + .5f : scale;
  s.shape = std::move(shape);
  return s;
}

// The coarsest cooked LOD of a prop package, with part transforms applied.
inline std::shared_ptr<const Shape> fromPackage(const pbr_asset::Package &pkg) {
  auto shape = std::make_shared<Shape>();
  if (pkg.lods.empty() || pkg.vertices.empty())
    return shape;
  const auto &lod = pkg.lods.back();
  const auto parts = pkg.evaluateParts();
  for (uint32_t sm = 0; sm < lod.submeshCount; ++sm) {
    const auto &sub = pkg.submeshes[lod.firstSubmesh + sm];
    if (sub.partIndex >= parts.size())
      continue;
    const auto &m = parts[sub.partIndex].e;
    auto at = [&](uint32_t idx) {
      const V3 v = pkg.vertices[pkg.indices[idx]].pos;
      return V3{m[0] * v.x + m[4] * v.y + m[8] * v.z + m[12],
                m[1] * v.x + m[5] * v.y + m[9] * v.z + m[13],
                m[2] * v.x + m[6] * v.y + m[10] * v.z + m[14]};
    };
    for (uint32_t k = sub.firstIndex; k + 2 < sub.firstIndex + sub.indexCount; k += 3)
      shape->add(at(k), at(k + 1), at(k + 2));
  }
  return shape;
}

// One shape per cooked asset, shared by every instance of it. The weak
// reference notices an asset that was unloaded and another allocated at the
// same address. `Asset` is pbr_asset::GpuAsset (anything with a cooked `pkg`);
// a template keeps this header free of the GL asset types.
template <class Asset>
std::shared_ptr<const Shape> shapeFor(const std::shared_ptr<Asset> &asset) {
  struct Entry {
    std::weak_ptr<Asset> owner;
    std::shared_ptr<const Shape> shape;
  };
  static std::map<const Asset *, Entry> cache;
  if (!asset)
    return nullptr;
  auto it = cache.find(asset.get());
  if (it != cache.end() && !it->second.owner.expired())
    return it->second.shape;
  for (auto e = cache.begin(); e != cache.end();)
    e = e->second.owner.expired() ? cache.erase(e) : std::next(e);
  auto shape = fromPackage(asset->pkg);
  cache[asset.get()] = {asset, shape};
  return shape;
}

// A trunk as a stack of rings (centre and radius at each height), closed on
// top. Eight sides keep the contact mesh small while holding the bole shape.
struct Ring {
  V3 centre;
  float radius;
};
inline std::shared_ptr<const Shape> trunk(const std::vector<Ring> &rings,
                                          int sides = 8) {
  auto shape = std::make_shared<Shape>();
  if (rings.size() < 2)
    return shape;
  auto at = [&](const Ring &r, int k) {
    float a = 2.f * float(pi) * float(k) / float(sides);
    return r.centre + V3{std::cos(a), 0.f, std::sin(a)} * r.radius;
  };
  for (size_t j = 0; j + 1 < rings.size(); ++j)
    for (int k = 0; k < sides; ++k) {
      V3 a = at(rings[j], k), b = at(rings[j], k + 1);
      V3 c = at(rings[j + 1], k + 1), d = at(rings[j + 1], k);
      shape->add(a, c, b); // Outward winding.
      shape->add(a, d, c);
    }
  const Ring &top = rings.back();
  for (int k = 0; k < sides; ++k)
    shape->add(top.centre, at(top, k + 1), at(top, k));
  return shape;
}

// Trace a trunk through bark vertices (model space, y up): walk up in 0.5 m
// slabs, follow the centroid of nearby bark and take the median radius, then
// keep one ring per 1.5 m. `startReach` is how far from the origin the base
// slab looks for bark (wider for stilt-rooted trees).
inline std::shared_ptr<const Shape> traceTrunk(const std::vector<V3> &bark,
                                               float startReach = 1.32f,
                                               float maxHeight = 40.f) {
  std::vector<Ring> rings;
  V3 centre{0, 0, 0};
  float reachR = startReach;
  constexpr float step = 0.5f;
  std::vector<float> dist;
  for (float y = 0.f; y < maxHeight; y += step) {
    V3 sum{0, 0, 0};
    int n = 0;
    for (V3 p : bark) {
      if (p.y < y || p.y >= y + step) continue;
      float dx = p.x - centre.x, dz = p.z - centre.z;
      if (dx * dx + dz * dz > reachR * reachR) continue;
      sum = sum + V3{p.x, 0.f, p.z};
      ++n;
    }
    if (n < 6) break;
    V3 c{sum.x / float(n), y + 0.5f * step, sum.z / float(n)};
    dist.clear();
    for (V3 p : bark) {
      if (p.y < y || p.y >= y + step) continue;
      float dx = p.x - c.x, dz = p.z - c.z;
      float d2 = dx * dx + dz * dz;
      if (d2 <= reachR * reachR) dist.push_back(std::sqrt(d2));
    }
    if (dist.empty()) break;
    std::nth_element(dist.begin(), dist.begin() + ptrdiff_t(dist.size() / 2), dist.end());
    float r = dist[dist.size() / 2];
    if (r < 0.04f) break;
    if (rings.empty())
      rings.push_back({{c.x, -0.6f, c.z}, r});
    rings.push_back({c, r});
    centre = c;
    reachR = std::max(0.9f, 2.2f * r);
  }
  // Thin the stack: one ring per 1.5 m holds the taper and lean.
  std::vector<Ring> thin;
  for (size_t i = 0; i < rings.size(); ++i)
    if (i == 0 || i + 1 == rings.size() || rings[i].centre.y - thin.back().centre.y >= 1.5f)
      thin.push_back(rings[i]);
  return trunk(thin);
}

// An axis-aligned model-space box with outward faces (the bottom is left
// open; it sits in the ground).
inline std::shared_ptr<const Shape> box(V3 lo, V3 hi) {
  auto shape = std::make_shared<Shape>();
  V3 p[8];
  for (int i = 0; i < 8; ++i)
    p[i] = {i & 1 ? hi.x : lo.x, i & 2 ? hi.y : lo.y, i & 4 ? hi.z : lo.z};
  const V3 mid = (lo + hi) * .5f;
  // -x, +x, -z, +z, +y
  const int quads[5][4] = {{0, 2, 6, 4}, {1, 3, 7, 5}, {0, 1, 3, 2},
                           {4, 5, 7, 6}, {2, 3, 7, 6}};
  for (const auto &q : quads) {
    V3 a = p[q[0]], b = p[q[1]], c = p[q[2]], d = p[q[3]];
    V3 n = cross(b - a, c - a);
    if (dot(n, (a + c) * .5f - mid) < 0.f)
      std::swap(b, d);
    shape->add(a, b, c);
    shape->add(a, c, d);
  }
  return shape;
}

class Registry {
  std::array<std::vector<Solid>, size_t(Source::Count)> sources;
  std::array<uint64_t, size_t(Source::Count)> stamps{};
  uint64_t changes = 0;

public:
  // Replace everything one layer has published.
  void publish(Source source, std::vector<Solid> solids) {
    sources[size_t(source)] = std::move(solids);
    ++stamps[size_t(source)];
    ++changes;
  }
  void clear(Source source) {
    if (sources[size_t(source)].empty())
      return;
    sources[size_t(source)].clear();
    ++stamps[size_t(source)];
    ++changes;
  }
  void clearAll() {
    for (size_t i = 0; i < sources.size(); ++i)
      clear(Source(i));
  }
  uint64_t revision() const { return changes; }
  uint64_t revision(Source source) const { return stamps[size_t(source)]; }
  const std::vector<Solid> &all(Source source) const {
    return sources[size_t(source)];
  }
  size_t size() const {
    size_t n = 0;
    for (const auto &s : sources)
      n += s.size();
    return n;
  }

  // Visit every solid whose footprint comes within `reachM` of `centre`.
  template <class F> void forEachNear(Axis centre, double reachM, F &&f) const {
    Axis c = normalized(centre);
    for (const auto &list : sources)
      for (const Solid &s : list) {
        Axis diff = s.dir - c;
        double m = (reachM + s.reach) / double(radius);
        if (inner(diff, diff) <= m * m)
          f(s);
      }
  }
};

inline Registry &registry() {
  static Registry r;
  return r;
}

} // namespace planet::solid_props
