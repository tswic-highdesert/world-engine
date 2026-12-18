#pragma once

#include "landscape.hpp"

// Rounded fracture planes survive abrasion on the broad faces. The direction
// domain is shared across all six cube patches, including their edges.
namespace creek_stone {
using outcrop_terrain::noise;
using outcrop_terrain::random01;
using outcrop_terrain::smooth;

struct Shape {
  V3 center, radii;
  float cs, sn, mineral, rounding, phase, colony;
  std::array<V3, 3> planes;
  std::array<float, 3> limits;

  Shape(V3 p, V3 r, float yaw, uint32_t seed)
      : center(p), radii(r), cs(std::cos(yaw)), sn(std::sin(yaw)),
        mineral(random01(seed + 39)),
        rounding(.22f + .43f * random01(seed + 3)),
        phase(29.f * random01(seed + 4)), colony(random01(seed + 89)) {
    for (unsigned i = 0; i < planes.size(); ++i) {
      float a = phase + i * 2.4f;
      planes[i] = unit(
          {std::cos(a), -.65f + 1.6f * random01(seed + i + 5), std::sin(a)});
      limits[i] = .65f + .29f * random01(seed + i + 12);
    }
  }

  Vertex surface(V3 d) const {
    // Interpolate between a round pebble and its parent block. Soft clipping
    // leaves a broad worn face on one shoulder and a narrow edge on another.
    V3 squared{d.x * d.x, d.y * d.y, d.z * d.z};
    float box = std::sqrt(std::sqrt(dot(squared, squared)));
    float invRadius = rounding + (1.f - rounding) * box;
    for (unsigned i = 0; i < planes.size(); ++i) {
      float cut = dot(d, planes[i]) / limits[i];
      float blend = std::max(.14f - std::abs(cut - invRadius), 0.f);
      invRadius = std::max(invRadius, cut) + blend * blend / .56f;
    }
    float chatter = noise(phase + 2.4f * d.x + d.y, 2.7f * d.z - d.y);
    V3 q = d * ((1.f + .065f * (chatter - .5f)) / invRadius);
    float x = radii.x * (q.x + .14f * q.y + .085f * q.z * q.z);
    float y = radii.y * (q.y + .12f * q.x - .08f * q.z);
    float z = radii.z * (q.z - .11f * q.x * q.y);
    V3 p = center + V3{cs * x - sn * z, y, sn * x + cs * z};

    // A stable, exposed stone holds moss above the scour line. Colonies
    // follow adjacent shoulders and thicken into cushions as they mature.
    V3 outward = unit({d.x / radii.x, d.y / radii.y, d.z / radii.z});
    float dampSide = .12f * (d.x * cs - d.z * sn);
    float patch =
        .70f * noise(phase + 1.6f * d.x + .8f * d.y, 1.7f * d.z - .4f * d.y) +
        .30f * noise(phase + 4.4f * d.x, 4.3f * d.z + d.y);
    float cover = smooth((.38f * outward.y + dampSide + 1.35f * patch +
                          .82f * colony - 1.10f) /
                         .30f) *
                  smooth((outward.y + .14f) / .46f) *
                  smooth((p.y - outcrop_terrain::seaLevel - .013f) / .14f) *
                  smooth((std::max(radii.x, radii.z) - .06f) / .22f);
    float nap = noise(phase + p.x * 16.f, p.z * 16.f + p.y * 6.f);
    V3 growth{cs * outward.x - sn * outward.z, outward.y,
              sn * outward.x + cs * outward.z};
    p = p + growth *
                (cover * std::min(.054f, .14f * radii.y) * (.40f + .60f * nap));
    // The spare material fraction carries distance to a single mineral plane.
    float vein = std::clamp(
        .5f + .30f * dot(q, unit({.72f - mineral, .43f, .85f})), 0.f, 1.f);
    return {p, {}, mineral, cover, 24.f + .25f * vein};
  }
};

// Short leaf fans break the edge of established cushions in the foreground.
// Sample the rendered triangle so every shoot starts on the displaced surface.
inline void shoots(std::vector<Vertex> &out, const Vertex &a, const Vertex &b,
                   const Vertex &c, uint32_t seed) {
  float u = .09f + .56f * random01(seed), v = (1.f - u) * random01(seed + 1);
  float w = 1.f - u - v, cover = a.v * u + b.v * v + c.v * w;
  if (cover < .63f || random01(seed + 2) > .62f)
    return;
  V3 pos = a.pos * u + b.pos * v + c.pos * w;
  V3 n = unit(a.normal * u + b.normal * v + c.normal * w);
  V3 right = unit(cross(std::abs(n.y) > .95f ? V3{1, 0, 0} : V3{0, 1, 0}, n));
  V3 along = cross(n, right);
  for (unsigned stem = 0; stem < 5; ++stem) {
    uint32_t k = seed + 19u * stem;
    float turn = 6.283185f * random01(k + 5);
    V3 run = right * std::cos(turn) + along * std::sin(turn);
    V3 tipward = unit(n + run * (.24f + .48f * random01(k + 7)));
    float length = .008f + .011f * random01(k + 9);
    V3 foot = pos + run * (.008f * random01(k + 10)) - n * .002f;
    for (unsigned leaf = 0; leaf < 5; ++leaf) {
      float angle = turn + leaf * 2.40f;
      V3 side = right * std::cos(angle) + along * std::sin(angle);
      V3 brim =
          cross(tipward, side) * (.0015f + .001f * random01(k + leaf + 12));
      V3 base = foot + tipward * (length * .14f * leaf);
      V3 tip = base + side * (length * .44f) + tipward * (length * .37f);
      out.insert(out.end(), {{base - brim, n, a.u, 2.f, 24.f},
                             {base + brim, n, a.u, 2.3f, 24.f},
                             {tip, unit(n + side * .33f), a.u, 3.f, 24.f}});
    }
  }
}

inline void append(std::vector<Vertex> &out, V3 p, V3 radii, float yaw,
                   uint32_t seed) {
  Shape shape(p, radii, yaw, seed);
  float size = std::max(radii.x, radii.z);
  int steps = size < .16f ? 4 : size < .40f ? 5 : 8;
  std::array<Vertex, 81> face;
  const std::array<V3, 6> axes{
      {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}}};
  unsigned cell = 0;
  for (V3 axis : axes) {
    V3 u = std::abs(axis.y) > .5f ? V3{1, 0, 0} : V3{0, 1, 0};
    V3 v = cross(axis, u);
    for (int j = 0; j <= steps; ++j) {
      for (int i = 0; i <= steps; ++i) {
        V3 d = unit(axis + u * ((2 * i - steps) / float(steps)) +
                    v * ((2 * j - steps) / float(steps)));
        Vertex at = shape.surface(d);
        V3 t = unit(cross(std::abs(d.y) < .9f ? V3{0, 1, 0} : V3{1, 0, 0}, d));
        V3 b = cross(d, t);
        constexpr float h = .018f;
        V3 dt = shape.surface(unit(d + t * h)).pos -
                shape.surface(unit(d - t * h)).pos;
        V3 db = shape.surface(unit(d + b * h)).pos -
                shape.surface(unit(d - b * h)).pos;
        auto normal = cross(dt, db);
        at.normal =
            normal * (1.f / std::max(1e-15f, std::sqrt(dot(normal, normal))));
        face[j * (steps + 1) + i] = at;
      }
    }
    for (int j = 0; j < steps; ++j) {
      for (int i = 0; i < steps; ++i) {
        int a = j * (steps + 1) + i, b = a + 1, c = b + steps + 1, d = c - 1;
        out.insert(out.end(),
                   {face[a], face[b], face[c], face[a], face[c], face[d]});
        if (steps >= 5 && p.z > 5.f && p.z < 11.f)
          shoots(out, face[a], face[b], face[c],
                 outcrop_terrain::hash(seed + cell));
        ++cell;
      }
    }
  }
}
} // namespace creek_stone
