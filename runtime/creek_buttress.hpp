#pragma once
#include "forest.hpp"
#include "mesh_displacement.hpp"

// A replacement sector for a tree loft. The input is the actual seated trunk
// mesh: its edge positions, bark UVs and smooth normals form the splice.
namespace creek_buttress {
using outcrop_forest::Buffer;
using outcrop_terrain::smooth;
constexpr int bark = 30, sapwood = 31, heartwood = 32;
constexpr int first = 1, last = 13, bands = 5;
constexpr float seam = 7.f;
inline float mix(float a, float b, float t) {
  return t == 1.f ? b : a + (b - a) * t;
}
inline float bell(float x) { return std::exp(-x * x); }

struct Patch {
  Vertex node[bands + 1][last - first + 1];
  V3 axis;
  float (*soil)(float, float);

  Patch(const Buffer &host, V3 axis, float (*soil)(float, float),
        int start = first)
      : axis(axis), soil(soil) {
    for (int y = 0; y < bands; ++y)
      for (int x = first; x < last; ++x) {
        const auto *q =
            &host[(y * outcrop_forest::nearTrunkSides + start + x - first) * 6];
        auto k = x - first;
        node[y][k] = q[0];
        node[y + 1][k] = q[1];
        node[y + 1][k + 1] = q[2];
        node[y][k + 1] = q[5];
      }
  }

  Vertex host(float x, float y) const {
    x = std::clamp(x, float(first), float(last)) - first;
    y = std::clamp(y, 0.f, float(bands));
    int i = std::min(int(x), last - first - 1), j = std::min(int(y), bands - 1);
    float s = x - i, t = y - j;
    auto interp = [](Vertex a, Vertex b, float f) {
      return Vertex{a.pos + (b.pos - a.pos) * f,
                    a.normal + (b.normal - a.normal) * f, mix(a.u, b.u, f),
                    mix(a.v, b.v, f), 6};
    };
    return interp(interp(node[j][i], node[j][i + 1], s),
                  interp(node[j + 1][i], node[j + 1][i + 1], s), t);
  }

  static float border(float x, float y) {
    return smooth((x - first) * .95f) * smooth((last - x) * .95f) *
           smooth((bands - y) * 1.7f);
  }

  // The front splits into two strands as the mass turns downhill. The toe
  // follows the change in soil height between the old and new footprints.
  V3 position(float x, float y, float depth = 0) const {
    V3 p = host(x, y).pos;
    V3 radial = unit({p.x - axis.x, 0, p.z - axis.z});
    float mask = border(x, y);
    float strand = x - 5.7f - .40f * std::sin(.96f * y);
    float toe =
        (.86f * bell(strand / 1.02f) + .41f * bell((strand + 1.48f) / .66f)) *
        (1 - smooth((y - .80f) / 2.9f)) * mask;
    float bed =
        soil(p.x + radial.x * toe, p.z + radial.z * toe) - soil(p.x, p.z);
    float grain = x + .27f * std::sin(y * 1.4f + x * .6f) +
                  .080f * std::sin(y * 3.8f + x);
    float cords = .085f * std::cos(grain * 4.1f) +
                  .034f * std::cos(grain * 9.7f + .5f * y) +
                  .014f * std::sin(17.2f * grain + 1.2f * std::sin(y));
    p.y += bed * (1 - smooth((y - .72f) / 2.85f));
    V3 weatherFace =
        unit(unit(host(x, y).normal) * .40f + V3{.47f, .03f, .88f} * .60f);
    return p + radial * (toe + cords * mask) + weatherFace * depth;
  }

  Vertex skin(float x, float y, float depth = 0) const {
    Vertex v = host(x, y);
    v.pos = position(x, y, depth);
    float mask = border(x, y);
    auto n = unit(cross(position(x, y + .008f) - position(x, y - .008f),
                        position(x + .015f, y) - position(x - .015f, y)));
    v.normal = unit(v.normal * (1 - mask) + n * mask);
    // The low quarter of the material lane carries the local blend weight.
    // Integer material classification remains shared with the shadow pass.
    v.kind = bark + .25f * mask;
    return v;
  }
};

struct Wound {
  float center, width, opening;
};
constexpr float bottom = 2.70f, top = 3.60f;
inline Wound wound(float y) {
  float t = std::clamp((y - bottom) / (top - bottom), 0.f, 1.f);
  float s = std::max(0.f, 4 * t * (1 - t));
  float envelope = smooth(y - 1.1f) * smooth((4.95f - y) * 1.3f);
  float center =
      seam + envelope * (.21f + 1.35f * t + .13f * std::sin(6.1f * t) +
                         .13f * std::sin(y * 3));
  float width =
      std::pow(s, .84f) * (.66f + .19f * (1 - t) + .06f * std::sin(t * 10) +
                           .042f * std::sin(t * 38));
  return {center, width, s};
}

// Emit a sampled chart. Collapsed ends become triangle fans. Finite
// differences on the chart give separate normals to the two faces of a tear.
template <class Sample>
inline void sheet(Buffer &out, int across, int along, Sample sample,
                  bool chartNormals = false, bool reverse = false) {
  std::vector<Vertex> row((across + 1) * (along + 1));
  auto at = [&](int x, int y) -> Vertex & { return row[y * (across + 1) + x]; };
  for (int y = 0; y <= along; ++y)
    for (int x = 0; x <= across; ++x)
      at(x, y) = sample(float(x) / across, float(y) / along);
  if (chartNormals)
    for (int y = 0; y <= along; ++y)
      for (int x = 0; x <= across; ++x) {
        V3 du =
            at(std::min(x + 1, across), y).pos - at(std::max(x - 1, 0), y).pos;
        V3 dv =
            at(x, std::min(y + 1, along)).pos - at(x, std::max(y - 1, 0)).pos;
        V3 n = cross(dv, du) * (reverse ? -1.f : 1.f);
        if (dot(n, n) > 1.e-13f)
          at(x, y).normal = unit(n);
      }
  auto tri = [&](Vertex a, Vertex b, Vertex c) {
    auto area = cross(b.pos - a.pos, c.pos - a.pos);
    if (dot(area, area) > 1.e-16f) {
      if (reverse)
        std::swap(b, c);
      out.insert(out.end(), {a, b, c});
    }
  };
  for (int y = 0; y < along; ++y)
    for (int x = 0; x < across; ++x) {
      tri(at(x, y), at(x, y + 1), at(x + 1, y + 1));
      tri(at(x, y), at(x + 1, y + 1), at(x + 1, y));
    }
}

// Hinge at u=1. The outside, fibrous underside and broken free edge all
// enclose volume. The two longitudinal tips return to their parent surface.
struct Peel {
  float x, low, high, width, lift, drift, phase;
  bool lip;
};
struct Sampling {
  int halfWidth, rows, wall, lip, flake, peelRows;
};
constexpr Sampling close{72, 32, 4, 14, 6, 34}, flight{30, 13, 2, 8, 3, 18},
    distant{12, 5, 1, 4, 2, 9};

inline void peel(Buffer &out, const Patch &p, Peel strip, const Sampling &res) {
  auto vertex = [&](float u, float t, bool inner) {
    float y = mix(strip.low, strip.high, t);
    auto w = wound(y);
    float s = std::max(0.f, 4 * t * (1 - t));
    float hinge = strip.lip ? w.center + w.width + .28f : strip.x;
    hinge += strip.drift * (t - .5f) + .11f * std::sin(5 * t + strip.phase);
    float torn = 1 + .15f * std::sin(12 * t + strip.phase) +
                 .09f * std::sin(29 * t) + .045f * std::sin(61 * t);
    float free = 1 - u, width = strip.width * std::pow(s, .72f) * torn;
    float curl =
        strip.lip ? std::pow(std::max(0.f, 2.f * free - 1.f), 2.f) : 0.f;
    float x = hinge - (free - .65f * curl) * width;
    float lift = strip.lift * std::pow(s, .81f) *
                 (free * (.35f + .65f * free) + .34f * curl);
    float thick = (.016f + .037f * free) * s;
    // A little of the hinge is embedded, eliminating a floating decal edge.
    float depth = lift - .025f + (inner ? -thick : 0);
    Vertex v = p.skin(x, y, depth);
    if (inner) {
      v.kind = sapwood;
      v.u = x * .69f;
      v.v = y * 1.9f;
    }
    return v;
  };
  sheet(
      out, strip.lip ? res.lip : res.flake, res.peelRows,
      [&](float u, float t) { return vertex(u, t, false); }, true);
  sheet(
      out, strip.lip ? res.lip : res.flake, res.peelRows,
      [&](float u, float t) { return vertex(u, t, true); }, true, true);
  sheet(
      out, 1, res.peelRows,
      [&](float u, float t) {
        Vertex v = vertex(0, t, u < .5f);
        auto wood = vertex(0, t, true);
        v.kind = sapwood;
        v.u = wood.u + .014f * u;
        v.v = wood.v;
        return v;
      },
      true);
}

inline void sculpt(Buffer &out, const Patch &p, const Sampling &res) {
  // Every original host level, both tear tips and the upper splice are grid
  // rows. The top also contains every host column for a watertight boundary.
  constexpr float level[] = {0, 1, 2, bottom, 3, top, 4, 5};
  for (int side : {-1, 1}) {
    for (int j = 1; j < int(std::size(level)); ++j) {
      float low = level[j - 1], high = level[j];
      sheet(out, res.halfWidth,
            std::max(3, int(std::ceil(res.rows * (high - low)))),
            [&](float u, float t) {
              float y = mix(low, high, t);
              auto w = wound(y);
              float x = side < 0 ? mix(first, w.center - w.width, u)
                                 : mix(w.center + w.width, last, u);
              return p.skin(x, y);
            });
    }
  }

  // Cross-section of a blind pocket. The first and last wall turn under the
  // lip before widening into the eroded chamber. Its floor is continuous.
  constexpr float span[] = {-1,   -1.12f, -1.19f, -.81f, -.28f,
                            .26f, .83f,   1.16f,  1.10f, 1};
  constexpr float recess[] = {0,     -.055f, -.27f, -.53f,  -.72f,
                              -.78f, -.58f,  -.31f, -.085f, 0};
  // Match shell row positions at every join, including intermediate host rows.
  for (int j = 4; j <= 5; ++j) {
    float low = level[j - 1], high = level[j];
    for (int k = 1; k < int(std::size(span)); ++k) {
      sheet(
          out, res.wall, std::max(3, int(std::ceil(res.rows * (high - low)))),
          [&](float u, float t) {
            float y = mix(low, high, t);
            auto w = wound(y);
            float a = mix(span[k - 1], span[k], u),
                  d = mix(recess[k - 1], recess[k], u);
            float x = w.center + w.width * a;
            float depth = d * std::pow(w.opening, .75f) *
                          (1 + .07f * std::sin(9 * y + 2 * a));
            Vertex v = p.skin(x, y, depth);
            v.kind =
                (k == 1 || k == 9)
                    ? sapwood
                    : heartwood + .25f * std::clamp(-depth / .78f, 0.f, 1.f);
            v.u = .75f * a + .15f * y;
            v.v = y * 3.3f;
            return v;
          },
          true);
    }
  }
  constexpr Peel flakes[] = {
      {0, 2.65f, 3.63f, 1.48f, .43f, -.11f, 1.7f, true},
      {5.70f, 2.12f, 3.05f, .45f, .12f, .49f, 2.1f, false},
      {5.15f, 3.38f, 4.47f, .38f, .13f, -.13f, .8f, false},
      {9.51f, 2.23f, 3.23f, .39f, .17f, -.72f, 3.8f, false},
      {8.49f, 3.69f, 4.66f, .31f, .10f, -.40f, 1.3f, false},
      {4.62f, 1.39f, 2.57f, .55f, .10f, .48f, 2.4f, false}};
  for (auto flake : flakes)
    peel(out, p, flake, res);
}

inline void displace(Buffer &asset, const mesh_displacement::ScanPair &scans) {
  mesh_displacement::displace(asset, [&](const Vertex &v) {
    if (int(v.kind) == bark)
      return .085f * 4.f * (v.kind - bark) *
             scans.bark.sample(v.u * 1.95f, v.v * 1.04f);
    if (int(v.kind) != sapwood && int(v.kind) != heartwood)
      return 0.f;
    return .023f * scans.wood.sample(v.u * .87f, v.v * 1.19f);
  });
}

inline Buffer build(const Patch &p, const mesh_displacement::ScanPair &scans,
                    const Sampling &res = close) {
  Buffer asset;
  sculpt(asset, p, res);
  displace(asset, scans);
  return asset;
}

inline void splice(Buffer &out, const Buffer &host, const Buffer &asset,
                   int start = first) {
  constexpr int stride = outcrop_forest::nearTrunkSides * 6;
  for (int row = 0; row < bands; ++row) {
    auto begin = host.begin() + row * stride;
    out.insert(out.end(), begin, begin + start * 6);
    out.insert(out.end(), begin + (start + last - first) * 6, begin + stride);
  }
  out.insert(out.end(), host.begin() + bands * stride, host.end());
  out.insert(out.end(), asset.begin(), asset.end());
}
} // namespace creek_buttress
