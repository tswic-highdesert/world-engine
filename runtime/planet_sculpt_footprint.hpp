#pragma once
#include "planet_geography.hpp"
#include "planet_voxels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace planet {
// A terrain shadow caster discards the fragments that stand inside a player
// edit. The test walks the whole brush log for every fragment, so a tile that
// no edit can reach should draw with the depth-only program instead. This
// file answers that question on the CPU, conservatively: a tile reported as
// untouched has no fragment the shader would discard.

// voxelSkin() in planet_voxel_gpu.hpp discards below this distance.
inline constexpr double sculptCutLevel = .66;

// The largest distance from the a-b segment of an edit at which the shader's
// skinDistance() can still fall below sculptCutLevel. Each branch mirrors the
// matching branch of the GLSL, with every roughness term at full amplitude.
inline double sculptCutReach(const PlanetVoxels::Edit &e) {
  const double cut = sculptCutLevel, rough = std::max(0., e.rough);
  double reach;
  switch (e.kind) {
  case PlanetVoxels::Box:
    reach = std::sqrt(inner(e.half, e.half)) + cut;
    break;
  case PlanetVoxels::Flatten:
    reach = std::hypot(std::max(0., e.brush + cut), std::max(0., e.half.y + cut));
    break;
  case PlanetVoxels::CarveBench:
  case PlanetVoxels::AddBench: {
    double aspect = e.half.z > .01 ? e.half.z : 1.;
    double h = std::max(.01, e.half.y);
    double slope = (e.half.x - e.brush) / h;
    double rho = std::max(e.brush, e.half.x) +
                 (cut + rough) * std::sqrt(1. + slope * slope) /
                     std::min(1., aspect);
    reach = std::hypot(std::max(0., rho) * std::max(1., aspect), h + cut);
    break;
  }
  case PlanetVoxels::AddRamp: {
    double batter = std::max(0., e.half.x);
    double deep = std::max(.5, e.half.y) + cut;
    double lat = e.brush + deep * batter + cut * std::sqrt(1. + batter * batter);
    double end = .35 * e.brush + cut;
    reach = std::sqrt(deep * deep + lat * lat + end * end);
    break;
  }
  default:
    reach = e.brush + rough + cut;
    break;
  }
  // The shader works in eye-relative floats. One metre covers their rounding.
  return std::max(reach, e.reach()) + 1.;
}

// The directions a quadtree tile covers: every vertex of the tile, skirt
// included, stands on a ray whose unit direction is within `chord` of `dir`.
struct TileCap {
  Axis dir;
  double chord;
};
inline TileCap tileCap(int face, double u, double v, double span) {
  Axis c = cubeAxis(face, u + .5 * span, v + .5 * span);
  double r2 = 0;
  // The tile is bounded by four great-circle arcs, so its farthest direction
  // from the centre is a corner.
  for (int i = 0; i < 4; ++i) {
    Axis d = cubeAxis(face, u + (i & 1 ? span : 0.), v + (i & 2 ? span : 0.)) - c;
    r2 = std::max(r2, inner(d, d));
  }
  return {c, std::sqrt(r2)};
}

// Every edit, projected onto the unit sphere and padded by its angular reach.
class SculptFootprints {
  struct Item {
    Axis a, ab;
    double inverse, pad;
  };
  struct Group {
    Axis centre;
    double radius;
  };
  static constexpr size_t groupSize = 8;
  std::vector<Item> items;
  std::vector<Group> groups;
  uint64_t signature = 0;
  bool built = false;

  static uint64_t spread(uint64_t x) {
    x &= 0x1fffff;
    x = (x | x << 32) & UINT64_C(0x1f00000000ffff);
    x = (x | x << 16) & UINT64_C(0x1f0000ff0000ff);
    x = (x | x << 8) & UINT64_C(0x100f00f00f00f00f);
    x = (x | x << 4) & UINT64_C(0x10c30c30c30c30c3);
    x = (x | x << 2) & UINT64_C(0x1249249249249249);
    return x;
  }
  static uint64_t morton(Axis p) {
    auto cell = [](double x) {
      return uint64_t(std::clamp((x * .5 + .5) * 2097151., 0., 2097151.));
    };
    return spread(cell(p.x)) | spread(cell(p.y)) << 1 | spread(cell(p.z)) << 2;
  }
  static uint64_t fingerprint(const std::vector<PlanetVoxels::Edit> &edits) {
    uint64_t h = UINT64_C(14695981039346656037) ^ edits.size();
    auto mix = [&](double x) {
      uint64_t bits;
      std::memcpy(&bits, &x, sizeof bits);
      h = (h ^ bits) * UINT64_C(1099511628211);
    };
    for (auto &e : edits) {
      mix(double(e.kind));
      for (Axis p : {e.a, e.b, e.half}) {
        mix(p.x);
        mix(p.y);
        mix(p.z);
      }
      mix(e.brush);
      mix(e.rough);
    }
    return h;
  }

public:
  bool ready() const { return built; }
  size_t size() const { return items.size(); }
  // Rebuilds only when the edit log has changed. Returns true on a rebuild.
  bool sync(const std::vector<PlanetVoxels::Edit> &edits) {
    uint64_t next = fingerprint(edits);
    if (built && next == signature)
      return false;
    signature = next;
    built = true;
    items.clear();
    groups.clear();
    struct Keyed {
      uint64_t code;
      Item item;
    };
    std::vector<Keyed> keyed;
    keyed.reserve(edits.size());
    for (auto &e : edits) {
      Axis span = e.b - e.a;
      double la = std::sqrt(inner(e.a, e.a)), lb = std::sqrt(inner(e.b, e.b));
      double reach = sculptCutReach(e);
      // No point of the segment is nearer the planet centre than this.
      double low = std::min(la, lb) - .5 * std::sqrt(inner(span, span));
      Item item{};
      if (low <= 2. * reach) {
        // An edit this close to the centre has no useful angular bound.
        item.a = la > 0 ? e.a * (1. / la) : Axis{1, 0, 0};
        item.pad = 4.;
      } else {
        Axis a = e.a * (1. / la), b = e.b * (1. / lb);
        item.a = a;
        item.ab = b - a;
        double l2 = inner(item.ab, item.ab);
        item.inverse = l2 > 0 ? 1. / l2 : 0.;
        // A point within `reach` of a segment point s is seen from the centre
        // within asin(reach/|s|) of it. With sin <= 1/2 the chord of that
        // angle is below 1.05 sin. The last terms bound how far the projected
        // arc bows away from its own chord, and the rounding of all this.
        item.pad = 1.05 * reach / low + .25 * l2 + 1e-9;
      }
      keyed.push_back({morton(item.a + item.ab * .5), item});
    }
    std::sort(keyed.begin(), keyed.end(),
              [](const Keyed &x, const Keyed &y) { return x.code < y.code; });
    items.reserve(keyed.size());
    for (auto &k : keyed)
      items.push_back(k.item);
    for (size_t first = 0; first < items.size(); first += groupSize) {
      size_t last = std::min(items.size(), first + groupSize);
      Axis centre{};
      for (size_t i = first; i < last; ++i)
        centre = centre + items[i].a + items[i].ab * .5;
      centre = centre * (1. / double(last - first));
      double radius = 0;
      for (size_t i = first; i < last; ++i) {
        Axis da = items[i].a - centre, db = da + items[i].ab;
        radius = std::max(radius, std::sqrt(std::max(inner(da, da), inner(db, db))) +
                                      items[i].pad);
      }
      groups.push_back({centre, radius});
    }
    return true;
  }
  // False only when no edit can cut the ground anywhere in the radial column
  // over the directions within `chord` of the unit vector `dir`.
  bool touches(Axis dir, double chord) const {
    for (size_t g = 0; g < groups.size(); ++g) {
      Axis d = dir - groups[g].centre;
      double r = chord + groups[g].radius;
      if (inner(d, d) > r * r)
        continue;
      size_t last = std::min(items.size(), (g + 1) * groupSize);
      for (size_t i = g * groupSize; i < last; ++i) {
        const Item &it = items[i];
        Axis q = dir - it.a;
        double t = std::clamp(inner(q, it.ab) * it.inverse, 0., 1.);
        q = q - it.ab * t;
        r = chord + it.pad;
        if (inner(q, q) <= r * r)
          return true;
      }
    }
    return false;
  }
  bool touches(const TileCap &cap) const { return touches(cap.dir, cap.chord); }
};
} // namespace planet
