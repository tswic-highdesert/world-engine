#pragma once
#include "planet_render_state.hpp"

namespace planet {
inline constexpr int shadowMapSize = 2048;

// Light-space XY is snapped in double precision. A map is rendered from the
// current eye, then sampled from this same fixed world-space projection until
// the next refresh. Moving the eye never requires modifying its stored matrix.
struct CascadePlacement {
  Axis origin{};
  V3 sun{};
  float radius = 0;
  Matrix projection{};

  static CascadePlacement fit(Axis centre, V3 sun, float r,
                              int mapSize = shadowMapSize) {
    Axis z = normalized(axis(sun));
    Axis x = normalized(
        wedge(std::abs(z.z) < .99999 ? Axis{0, 0, 1} : Axis{0, 1, 0}, z));
    Axis y = wedge(z, x);
    double texel = 2. * r / double(std::max(1, mapSize));
    auto snap = [texel](double v) { return std::floor(v / texel) * texel; };
    Axis origin = x * snap(inner(centre, x)) + y * snap(inner(centre, y)) +
                  z * inner(centre, z);
    float depth = 2.6f * r + 800;
    V3 a = x.render() * (1.f / r), b = y.render() * (1.f / r),
       c = z.render() * (-1.f / depth);
    return {origin,
            z.render(),
            r,
            {{a.x, b.x, c.x, 0, a.y, b.y, c.y, 0, a.z, b.z, c.z, 0, 0, 0,
              (1.5f * r + 400) / depth, 1}}};
  }
  V3 eyeOffset(Axis eye) const { return (eye - origin).render(); }
  Matrix fromEye(Axis eye) const {
    Matrix m = projection;
    V3 d = eyeOffset(eye);
    for (int k = 0; k < 3; ++k)
      m.e[12 + k] += m.e[k] * d.x + m.e[4 + k] * d.y + m.e[8 + k] * d.z;
    return m;
  }
  bool covers(const CascadePlacement &next,
              int mapSize = shadowMapSize) const {
    // Reserve half of the 0.84..0.97 blend band for motion or scale
    // changes. Checking the fitted centre includes turns as well as travel.
    Axis shift = next.origin - origin;
    double margin = .065 * radius - std::abs(next.radius - radius);
    V3 deltaSun = sun - next.sun;
    double halfTexel = radius / double(std::max(1, mapSize));
    double lever = 2.2 * radius + 2500.; // furthest collected caster
    return margin > 0 && inner(shift, shift) < margin * margin &&
           dot(deltaSun, deltaSun) * lever * lever <= halfTexel * halfTexel;
  }
};

// Quarter-octave steps of the clearance scale. Between steps a climbing or
// descending eye keeps every cascade radius, so the cached maps stay valid
// instead of refitting each frame. The held step resists flicker when the
// eye hovers near a boundary. Below 55 m the scale is exactly one.
struct CascadeScale {
  int step = 0;
  float update(double clearance) {
    double level = 4. * std::log2(std::clamp(clearance / 55., 1., 16.));
    if (std::abs(level - step) > .625)
      step = int(std::lround(level));
    return float(std::exp2(step * .25));
  }
};

// Keep revision sources independent. Adding counters could hide a nursery
// change when a streamed prop leaves on the same frame.
struct ObstacleStamp {
  static constexpr size_t kCapacity = 12;
  std::array<uint64_t, kCapacity> values{};
  uint64_t generation = 0;
  uint64_t update(const std::array<uint64_t, kCapacity> &next, bool cut) {
    if (!generation || cut || next != values) {
      values = next;
      ++generation;
    }
    return generation;
  }
  template <size_t N>
  uint64_t update(const std::array<uint64_t, N> &next, bool cut) {
    static_assert(N <= kCapacity, "ObstacleStamp capacity exceeded");
    std::array<uint64_t, kCapacity> padded{};
    for (size_t i = 0; i < N; ++i)
      padded[i] = next[i];
    return update(padded, cut);
  }
};

// Caster generations split by how promptly the cached maps must follow
// them. Edits (terrain digging, placed props, the weathering fixture) refill
// every map at once. Streamed casters (foliage nurseries, habitat and reef
// props, settling cliff nodes) arrive and leave at the edge of their range.
// They refill the two inner maps at once and reach the far map on its own
// four-frame cadence, so scrolling strips during travel never force it.
// The far map holds no foliage or habitat props at all.
struct CasterRevisions {
  uint64_t edits = 0, streamed = 0;
};

struct CascadeCache {
  // Why each layer last refreshed, for OUTCROP_SHADOW_PROFILE.
  enum Reason : unsigned { cold = 1, cut = 2, edit = 4, streamed = 8, cadence = 16, fit = 32 };
  std::array<CascadePlacement, 3> maps{};
  std::array<unsigned, 3> reasons{};
  CasterRevisions revision{};
  bool valid = false;

  static constexpr unsigned innerLayers = 3u;
  unsigned schedule(const std::array<CascadePlacement, 3> &wanted,
                    uint64_t frame, CasterRevisions casters, bool cameraCut,
                    bool daylight, int quality = 2,
                    int mapSize = shadowMapSize) {
    unsigned mask = 0;
    reasons = {};
    if (daylight) {
      // High: middle on odd frames, far every 4th.
      // Medium/Low: progressively stagger updates across frames to reduce per-frame CSM cost.
      const int q = std::clamp(quality, 0, 2);
      constexpr int periods[3][3]{{3, 6, 12}, {2, 4, 8}, {1, 2, 4}};
      constexpr int phases[3][3]{{0, 2, 5}, {0, 1, 3}, {0, 1, 2}};
      const unsigned streamedLayers = (q == 0) ? 1u : innerLayers;
      for (int i = 0; i < 3; ++i) {
        unsigned why = (!valid ? cold : 0u) | (cameraCut ? cut : 0u) |
                       (revision.edits != casters.edits ? edit : 0u) |
                       (revision.streamed != casters.streamed && (streamedLayers >> i & 1u) ? streamed : 0u) |
                       (frame % unsigned(periods[q][i]) == unsigned(phases[q][i]) ? cadence : 0u);
        if (!why && !maps[i].covers(wanted[i], mapSize))
          why = fit;
        if (why) {
          maps[i] = wanted[i];
          mask |= 1u << i;
        }
        reasons[i] = why;
      }
    }
    revision = casters;
    valid = daylight;
    return mask;
  }
  static constexpr unsigned foliageLayers(unsigned scheduled) {
    return scheduled & innerLayers;
  }
};
} // namespace planet
