#pragma once

#include "creek_bed.hpp"
#include "creek_buttress.hpp"
#include "creek_stone.hpp"

namespace root_vault {
using outcrop_forest::Buffer;
using outcrop_forest::quad;
using outcrop_terrain::hash;
using outcrop_terrain::noise;
using outcrop_terrain::random01;
using outcrop_terrain::smooth;
constexpr float waterY = outcrop_terrain::seaLevel;
constexpr float tau = outcrop_forest::tau;

inline float upstreamTurn(float z) { return 8.1f * smooth((-z - 15.f) / 43.f); }

// The pool opens to the right downstream, leaving the rooted left bank fixed.
inline float poolWidening(float z) { return .74f * smooth((z - 2.f) / 8.f); }
inline float streamCenter(float z) {
  return 1.23f * std::sin(.092f * z + .8f) + 2.1f * std::sin(-.059f * z - .3f) +
         1.5f * smooth((-z - 25.f) / 32.f) + upstreamTurn(z) + poolWidening(z);
}
// Half-width, measured from the centerline to the water's edge.
inline float streamWidth(float z) {
  return 2.72f + .49f * std::sin(.125f * z + .49f) +
         .32f * std::sin(.32f * z - .8f) + .64f * smooth((z - 2.f) / 12.f) + poolWidening(z);
}

inline float height(float x, float z) {
  float width = streamWidth(z), side = x - streamCenter(z),
        edge = std::abs(side) - width;
  float coarse = noise(x * .17f + 3.f, z * .13f),
        fine = noise(x * .84f, z * .67f);
  float headwaterRise = 6.3f * smooth((-z - 37.f) / 30.f) + 6.7f * smooth((-z - 75.f) / 43.f);
  if (edge < 0) {
    float trough = smooth(-edge / (width * .73f));
    // A gravel bar rises from the inside bend; its submerged toe supports
    // exposed cobbles and shelves into the deeper reflecting pool.
    float along = (z - 7.5f) / 4.3f;
    float across = (side + width * .62f) / (width * .49f);
    float bar = std::exp(-along * along - across * across);
    return waterY + headwaterRise -
           trough * (.69f + 1.28f * coarse + .17f * fine) * (1.f - .94f * bar);
  }
  float shelf = (.40f + .47f * coarse) * std::min(edge, 2.8f);
  float bank = smooth(edge / 5.8f) * (1.35f + 1.55f * coarse + .32f * fine);
  float upland = smooth((edge - 4.4f) / 12.f) *
                 (2.6f + 2.6f * noise(x * .062f, z * .073f));
  return waterY + headwaterRise + shelf + bank + upland;
}

inline void ground(Buffer &out) {
  // Keep a row on the waterline and resolve the shelf where grass takes root.
  // Beyond six metres inland, grow the intervals toward the valley walls.
  constexpr int channel = 12, shelf = 30, upland = 18;
  constexpr int half = channel + shelf + upland;
  std::array<Vertex, 2 * half + 1> previous{}, row{};
  constexpr float startZ = 24.f, endZ = -121.6f;
  for (float z = startZ;;) {
    float axis = streamCenter(z), width = streamWidth(z);
    for (int i = -half; i <= half; ++i) {
      int k = std::abs(i);
      float inland = .20f * std::min(k - channel, shelf);
      float outer = std::max(k - channel - shelf, 0) / float(upland);
      float dx = k <= channel ? width * k / channel
                              : width + inland + outer * (3.60f + 59.65f * outer);
      float x = axis + std::copysign(dx, float(i)), y = height(x, z);
      V3 n = unit({height(x - .08f, z) - height(x + .08f, z), .16f,
                   height(x, z - .08f) - height(x, z + .08f)});
      row[i + half] = {{x, y, z}, n, x, z, 3.f};
    }
    if (z < startZ)
      for (int i = 0; i < half * 2; ++i) {
        auto a = previous[i], b = previous[i + 1], c = row[i + 1], d = row[i];
        if (i < half - channel || i >= half + channel) {
          for (auto p : {&a, &b, &c, &d}) {
            p->kind = 14.f;
            p->u = 1.f;
            p->v = .65f;
          }
        }
        quad(out, a, b, c, d);
      }
    if (z <= endZ)
      break;
    previous = row;
    float spacing = .24f + .60f * smooth((-z - 28.f) / 25.f);
    z = std::max(endZ, z - spacing);
  }
  // The simulated mesh samples the texture at cell centres, with half cells
  // closing its open ends. Extend each row into the bank for wetting/drying.
  using Grid = creek_bed::Bed;
  auto water = [](float x, float z) {
    return Vertex{{x, waterY, z}, {0, 1, 0}, 0, 0, 9};
  };
  auto bank = [](float z, float side) {
    return streamCenter(z) + side * (streamWidth(z) + 1.75f);
  };
  auto fineWater = [&](float nearZ, float farZ) {
    float left = std::min(bank(nearZ, -1), bank(farZ, -1));
    float right = std::max(bank(nearZ, 1), bank(farZ, 1));
    int lo = std::clamp(int(std::floor((left - Grid::x(0)) / Grid::dx)), 0, Grid::nx - 1);
    int hi = std::clamp(int(std::ceil((right - Grid::x(0)) / Grid::dx)), 0, Grid::nx - 1);
    for (int i = lo; i < hi; ++i) {
      float x = Grid::x(i), next = Grid::x(i + 1);
      quad(out, water(x, nearZ), water(next, nearZ),
                water(next, farZ), water(x, farZ));
    }
  };
  for (int j = Grid::nz - 1; j >= -1; --j) {
    float nearZ = j == Grid::nz - 1 ? Grid::maxZ : Grid::z(j + 1);
    float farZ = j == -1 ? Grid::minZ : Grid::z(j);
    fineWater(nearZ, farZ);
  }
  // One matching row joins the displacing mesh to the distant level surface.
  fineWater(Grid::minZ, Grid::minZ - 1.f);
  for (float z = Grid::minZ - 1.f; z > -121.f; z -= 1.f) {
    float farZ = std::max(-121.f, z - 1.f);
    quad(out, water(bank(z, -1), z), water(bank(z, 1), z),
              water(bank(farZ, 1), farZ), water(bank(farZ, -1), farZ));
  }
}

inline outcrop_forest::Tree hero() {
  return {
      -8.6f, 2.15f, height(-8.6f, 2.15f) - .2f, 2.62f, 41.f, .72f, -1.4f, -2.5f,
      8651, false, -10.4f};
}

// The creek bank falls away sharply under the old trunks. Seat every basal
// fold into its own contact point rather than ending on a horizontal ring.
inline void bankTrunk(Buffer &out, const outcrop_forest::Tree &tree,
                      bool near) {
  size_t first = out.size();
  outcrop_forest::trunk(out, tree, near);
  for (size_t i = first; i < out.size(); ++i) {
    auto &v = out[i];
    float reach = 3.2f * tree.radius;
    float t = std::clamp((v.pos.y - tree.base) / reach, 0.f, 1.f);
    if (t >= 1.f)
      continue;
    float x = v.pos.x, z = v.pos.z;
    float soilDelta = height(x, z) - .19f - tree.base;
    if (soilDelta >= 0)
      continue;
    // Transform the growth normal by the same sloping deformation as the wood.
    float weight = 1.f - smooth(t);
    float ny = v.normal.y / (1.f - 6.f * soilDelta * t * (1.f - t) / reach);
    float dx = (height(x + .08f, z) - height(x - .08f, z)) / .16f;
    float dz = (height(x, z + .08f) - height(x, z - .08f)) / .16f;
    v.normal = unit(
        {v.normal.x - ny * weight * dx, ny, v.normal.z - ny * weight * dz});
    v.pos.y += soilDelta * weight;
  }
}

inline V3 rootSurface(const outcrop_forest::Tree &tree, int root, float t,
                      float a) {
  float heading = .51f + tau * root / 9.f;
  float turn = .43f * (random01(tree.seed + 311u * root) - .5f);
  float drift = .074f * std::sin(4.3f * t + root) * std::sin(3.14159f * t);
  float ang = heading + turn * t + drift;
  float R = tree.radius;
  float r = R * (.81f + t * (1.92f + .73f * random01(tree.seed + 7u * root)));
  float crest = R * (.034f + 1.88f * std::pow(1 - t, 2.18f));
  float width = R * (.023f + .54f * std::pow(1 - t, 1.19f));
  float side = width * std::cos(a) * (1.f + .083f * std::sin(9 * t + root));
  float x = tree.x + r * std::cos(ang) - side * std::sin(ang),
        z = tree.z + r * std::sin(ang) + side * std::cos(ang);
  float rise = std::sin(a);
  float y = height(x, z) +
            crest * (rise > 0 ? std::pow(rise, 1.16f) : .16f * rise) - .055f;
  return {x, y, z};
}

inline const Buffer &heroTrunk() {
  static const Buffer host = [] {
    Buffer trunk;
    bankTrunk(trunk, hero(), true);
    return trunk;
  }();
  return host;
}
inline creek_buttress::Patch creekPatch() {
  return {heroTrunk(), hero().center(0), height};
}
inline V3 heroRootTop(int root, float t) {
  V3 old = rootSurface(hero(), root, std::clamp(t, 0.f, 1.f), tau * .25f);
  if (root != 0)
    return old;
  // Keep each colony at its authored height, with its stalk seated on the
  // new downhill ridge instead of hanging at the old tapered root position.
  auto patch = creekPatch();
  float low = 0, high = 4.99f;
  for (int i = 0; i < 14; ++i) {
    float y = (low + high) * .5f;
    if (patch.position(5.65f, y).y < old.y)
      low = y;
    else
      high = y;
  }
  auto p = patch.position(5.65f, (low + high) * .5f);
  p.y -= .035f;
  return p;
}

inline void roots(Buffer &out, const outcrop_forest::Tree &tree,
                  bool mainTree) {
  const int roots = mainTree ? 9 : 6, segments = mainTree ? 20 : 11,
            sides = mainTree ? 14 : 10;
  std::vector<Vertex> prev(sides + 1), ring(sides + 1);
  for (int root = 0; root < roots; ++root) {
    if (mainTree && root == 0)
      continue; // The sculpted creek buttress supplies this foot.
    int direction = mainTree ? root : (root * 9 / roots);
    for (int j = 0; j <= segments; ++j) {
      float t = float(j) / segments;
      for (int k = 0; k <= sides; ++k) {
        float a = tau * k / sides;
        V3 p = rootSurface(tree, direction, t, a);
        V3 dt = rootSurface(tree, direction, std::min(1.f, t + .002f), a) -
                rootSurface(tree, direction, std::max(0.f, t - .002f), a);
        V3 da = rootSurface(tree, direction, t, a + .012f) -
                rootSurface(tree, direction, t, a - .012f);
        ring[k] = {p, unit(cross(dt, da)), a * tree.radius * .24f,
                   t * tree.radius * 1.63f, 6};
      }
      if (j)
        for (int k = 0; k < sides; ++k)
          quad(out, prev[k], ring[k], ring[k + 1], prev[k + 1]);
      prev.swap(ring);
    }
  }
}

// A single old trunk has fallen across the cut. Both ends rest well into
// the banks while the curved middle leaves a clear arch above the current.
inline V3 bridgeCenter(float t) {
  return {-8.5f + 16.1f * t,
          1.66f - 2.21f * t + .23f * std::sin(tau * .64f * t),
          -8.9f + 2.3f * t + .46f * std::sin(tau * .72f * t)};
}
inline V3 bridgeSurface(float t, float a) {
  float radius = 1.08f - .29f * t + .055f * std::sin(6.f * t);
  radius *= 1 + .086f * std::sin(7 * a + 1.7f * t) +
            .063f * std::sin(3 * a - .9f * t);
  V3 center = bridgeCenter(t);
  center.x += (.28f * std::sin(9 * a + .7f) + .11f * std::cos(5 * a)) *
              std::pow(std::abs(2 * t - 1), 8.f);
  return center + V3{-.21f * radius * std::sin(a), radius * std::cos(a),
                     radius * std::sin(a)};
}
inline V3 bridgeTop(float t) {
  return bridgeSurface(std::clamp(t, 0.f, 1.f), 0);
}

inline void bridge(Buffer &out) {
  constexpr int ends = 34, around = 26;
  std::array<Vertex, around + 1> prev{}, ring{};
  for (int j = 0; j <= ends; ++j) {
    float t = float(j) / ends;
    for (int k = 0; k <= around; ++k) {
      float a = tau * k / around;
      V3 dt = bridgeSurface(std::min(1.f, t + .004f), a) -
              bridgeSurface(std::max(0.f, t - .004f), a);
      V3 da = bridgeSurface(t, a + .01f) - bridgeSurface(t, a - .01f);
      ring[k] = {bridgeSurface(t, a), unit(cross(da, dt)), a * .43f, t * 6.2f,
                 6};
    }
    if (j)
      for (int k = 0; k < around; ++k)
        quad(out, prev[k], prev[k + 1], ring[k + 1], ring[k]);
    if (j == 0 || j == ends)
      for (int k = 0; k < around; ++k) {
        auto a = ring[k], b = ring[k + 1];
        V3 axis = unit(V3{j ? 1.f : -1.f, 0, j ? .21f : -.21f});
        Vertex c{bridgeCenter(t) - axis * .14f, axis, 0, 0, 7};
        if (!j)
          std::swap(a, b);
        a.kind = b.kind = 7;
        a.normal = b.normal = axis;
        out.insert(out.end(), {a, b, c});
      }
    prev = ring;
  }
  // Separate, ragged moss strips keep broken wet bark visible between colonies.
  for (int j = 0; j < 34; ++j) {
    uint32_t k = hash(j + 86);
    float t0 = .03f + .88f * random01(k),
          length = .035f + .11f * random01(k + 1);
    float angle = (random01(k + 2) - .5f) * 1.90f;
    Vertex left{}, right{};
    for (int i = 0; i <= 7; ++i) {
      float q = i / 7.f, t = std::min(.992f, t0 + q * length);
      float w = (.028f + .58f * std::sin(3.14159f * q)) *
                (.6f + .5f * random01(k + i + 4));
      auto point = [&](float a) {
        V3 p = bridgeSurface(t, a);
        p.y += .025f;
        return Vertex{p, unit({-.09f, std::cos(a), std::sin(a)}), t, .7f, 19};
      };
      Vertex l = point(angle - w), r = point(angle + w);
      if (i)
        quad(out, left, right, r, l);
      left = l;
      right = r;
    }
  }
  for (float t : {.075f, .28f, .44f, .69f, .79f}) {
    float a = .65f + 2.f * std::sin(t * 24.f);
    V3 foot = bridgeSurface(t, a);
    V3 d{.58f + .43f * t, .24f + .74f * std::cos(a), .95f * std::sin(a)};
    outcrop_forest::limb(out,
                         std::array<V3, 4>{foot, foot + d * .5f,
                                           foot + d * .78f + V3{0, .12f, 0},
                                           foot + d + V3{.18f, .2f, 0}},
                         std::array<float, 4>{.16f, .12f, .069f, .026f}, t, 8);
  }
  // Rootlets trail from moss mats on the downstream face. Their grouped
  // silhouettes break the lower edge of the span and catch stray daylight.
  for (int mat = 0; mat < 16; ++mat) {
    uint32_t seed = hash(7245u + 139u * mat);
    float center = .17f + .72f * random01(seed);
    for (int j = 0; j < 9; ++j) {
      uint32_t k = hash(seed + j * 183u);
      float t = center + .031f * (random01(k) - .5f);
      float a = 1.50f + .55f * random01(k + 1);
      V3 p = bridgeSurface(t, a);
      float drop = .24f + 1.24f * std::pow(random01(k + 2), 1.4f);
      float drift = .22f * (random01(k + 3) - .5f);
      float r = .012f + .023f * random01(k + 4);
      std::array<V3, 5> path = {p, p + V3{drift, -.13f, .04f},
          p + V3{drift * .5f, -.37f * drop, .09f},
          p + V3{drift * 1.5f, -.69f * drop, .07f},
          p + V3{drift * 1.9f, -drop, .11f}};
      outcrop_forest::limb(out, path, std::array<float, 5>{r * 1.7f,
                           r * 1.28f, r, r * .65f, r * .15f}, t, 5);
    }
  }
}

inline float barEdge(float z) { return streamCenter(z) - streamWidth(z); }

inline void gravel(Buffer &out, uint32_t seed = 0) {
  // Immobile stones bind the upstream lip of the bar. Mobile gravel collects
  // in the shallow lee. The central pool remains open to the crossing.
  const std::array<V3, 3> anchors{{{.71f, .68f, 8.88f}, {1.0f, .41f, 7.32f},
                                   {.30f, .49f, 10.23f}}};
  for (unsigned i = 0; i < anchors.size(); ++i) {
    auto a = anchors[i];
    float x = barEdge(a.z) + a.x;
    float r = a.y;
    creek_stone::append(out, {x, height(x, a.z) + .15f*r, a.z},
                        {r, r*.67f, r*.89f}, .7f+i, (21847u + i*61u) ^ seed);
  }
  for (unsigned i = 0; i < 260; ++i) {
    uint32_t k = hash(8421u + 37u*i);
    float z = 7.4f + 3.9f*random01(k);
    float x = barEdge(z) + .42f*(random01(k+1)-.48f) +
              .12f*std::sin(4.f*z);
    float r = .007f + .029f*std::pow(random01(k+2), 1.7f);
    creek_stone::append(out, {x, height(x,z)+r*.20f, z}, {r*1.2f,r*.57f,r*.83f},
                        .9f+1.4f*random01(k+3), k^seed);
  }
  // Broad shoulders break the surface along the shoal. Smaller stones fill
  // the lee of each cluster; the open run remains on the opposite bank.
  for (int i = 0; i < 125; ++i) {
    uint32_t k = hash(391u + i * 67u);
    float z = 4.4f + 6.5f * random01(k);
    float w = streamWidth(z);
    float offset = -.63f + .54f * (random01(k + 1) - .5f) +
                   .12f * std::sin(1.8f * z);
    float x = streamCenter(z) + offset * w;
    float r = .08f + .64f * std::pow(random01(k + 2), 3.f);
    bool overAnchor = std::any_of(anchors.begin(), anchors.end(), [&](V3 a) {
      float dx = x - barEdge(a.z) - a.x, dz = z - a.z;
      return dx*dx + dz*dz < (a.y + r) * (a.y + r);
    });
    if (overAnchor) continue;
    creek_stone::append(out, {x, height(x, z) - .08f * r, z},
          {1.32f * r, .53f * r, .78f * r}, .78f * random01(k + 3), k ^ seed);
  }
  for (int i = 0; i < 470; ++i) {
    uint32_t k = hash(713u + i * 911u);
    float z = 15.f - 91.f * random01(k);
    float bank =
        (i % 2 ? 1 : -1) * (streamWidth(z) - .53f + 2.1f * random01(k + 1));
    float x = streamCenter(z) + bank;
    float r = .044f + .49f * std::pow(random01(k + 2), 2.6f);
    if (z > -3.f && bank < 0)
      r *= .53f; // foreground is composed by the botany pass
    V3 size{r * (.71f + .44f * random01(k + 3)),
            r * (.29f + .41f * random01(k + 4)),
            r * (.66f + .50f * random01(k + 5))};
    creek_stone::append(out, {x, height(x, z) + size.y * .31f, z}, size,
          random01(k + 6) * tau, k ^ seed);
  }
  // Erosion sorts the larger stones at the toe of each river terrace.
  for (float centerZ : {1.7f, -5.1f, -11.9f, -17.6f, -26.4f, -34.3f}) {
    uint32_t terrace = hash(uint32_t((48.f + centerZ) * 47));
    for (int i = 0; i < 17; ++i) {
      uint32_t k = hash(terrace + i * 13);
      float z = centerZ + .68f * (random01(k + 1) - .5f);
      float side = (random01(k) * 2 - 1) * streamWidth(z),
            x = streamCenter(z) + side;
      if (std::abs(side) < .96f && z > -.5f)
        continue;
      float r = .19f + .66f * std::pow(random01(k + 2), 1.4f);
      creek_stone::append(out, {x, waterY - r * (.35f + .66f * random01(k + 3)), z},
            {r * (.84f + .22f * random01(k + 4)), r * .68f, r * .75f},
            random01(k + 5) * tau, k ^ seed);
    }
  }
}

inline void riffle(Buffer &out, float z, float left, float right, float rise,
                   uint32_t seed) {
  int slices = std::max(12, int(12 * (right - left)));
  constexpr std::array<float, 6> dz = {-.78f, -.25f, -.08f, .055f, .23f, .81f};
  constexpr std::array<float, 6> drop = {0.f, -.25f, 0.f, -.035f, -.24f, 0.f};
  std::array<Vertex, dz.size()> old{}, row{};
  for (int i = 0; i <= slices; ++i) {
    float t = float(i) / slices,
          x = streamCenter(z) + left + t * (right - left);
    float line = z + .25f * std::sin(4.4f * t + float(seed % 5)) +
                 .08f * std::sin(17 * t);
    float crest = waterY - .30f + .08f * std::sin(8.f * t + seed);
    for (size_t k = 0; k < row.size(); ++k) {
      float atZ = line + dz[k];
      // The buried toes join the exact rendered crest to the sediment.
      float y = k == 0 || k + 1 == row.size() ? height(x, atZ) - .12f : crest + drop[k];
      row[k] = {{x, y, atZ}, {}, x, atZ, 3};
    }
    for (size_t k=0; k<row.size(); ++k) {
      V3 along = row[std::min(k+1,row.size()-1)].pos - row[k ? k-1 : 0].pos;
      row[k].normal = unit({0,along.z,-along.y});
    }
    if(i) for(size_t k=0; k+1<row.size(); ++k)
      quad(out, old[k], old[k+1], row[k+1], row[k]);
    old = row;
  }
  // A gravel sill supports an interlocking row of worn blocks. Their crowns
  // and the gaps between them divert water through separate narrow chutes.
  float offset = left;
  for (uint32_t j = 0; offset < right; ++j) {
    uint32_t k = seed + j * 47;
    float length = std::min(right - offset, .42f + .67f * random01(k));
    float t = (offset + .5f * length - left) / (right - left);
    float x = streamCenter(z) + offset + .5f * length;
    float line = z + .25f * std::sin(4.4f * t + float(seed % 5)) +
                 .08f * std::sin(17.f * t);
    float top = waterY + rise * (.20f + .80f * random01(k + 8));
    float height = .30f + .15f * random01(k + 7);
    creek_stone::append(out, {x, top - height, line},
                        {std::max(.12f, .55f * length), height, .28f + .20f * random01(k + 9)},
                        .58f * (random01(k + 10) - .5f), k);
    offset += length + .035f + .12f * random01(k + 3);
  }
}

inline float cliffFace(float z) {
  return 10.2f + .36f * upstreamTurn(z) + 1.1f * std::sin(z * .104f) +
         .70f * std::sin(z * .38f);
}

inline void column(Buffer &out, float x, float z, float radius, float h,
                   uint32_t seed) {
  float foot = height(x, z) - .74f, phase = random01(seed) * .64f;
  float vein = std::clamp(2.65f + .039f * z + .33f * std::sin(z * .38f) +
                              .16f * std::cos(x * .6f) +
                              .21f * (random01(seed + 19) - .5f),
                          foot + .48f, foot + h - .85f);
  float ds = .075f + .045f * random01(seed + 51), top = foot + h;
  std::array<float, 12> y = {
      foot,         foot + .19f * (vein - foot),
      vein - .28f,  vein - .28f + ds * .60f,
      vein - .090f, vein - .090f + ds * .50f,
      vein + .06f,  vein + .06f + ds,
      vein + .31f,  vein + .4f + .46f * (top - vein - .4f),
      top - .34f,   top};
  std::array<V3, 6> points;
  for (int k = 0; k < 6; ++k) {
    float a = tau * k / 6 + phase,
          r = radius * (.83f + .26f * random01(seed + k * 51 + 33));
    points[k] = {r * std::cos(a), 0, r * std::sin(a)};
  }
  std::array<V3, 12> polygon;
  for (int k = 0; k < 6; ++k) {
    V3 a = points[k], b = points[(k + 1) % 6];
    polygon[k * 2] = a * .92f + b * .08f;
    polygon[k * 2 + 1] = a * .08f + b * .92f;
  }
  std::array<V3, 12> prev{}, rim{};
  float tiltX = .075f * (random01(seed + 22) - .5f),
        tiltZ = .062f * (random01(seed + 24) - .5f);
  for (int j = 0; j < int(y.size()); ++j) {
    for (int k = 0; k < 12; ++k) {
      float dy = y[j] - foot, taper = 1 - .08f * dy / h;
      float depression = (j == 2 || j == 5 || j == 7) ? .031f : .0f;
      taper -= depression;
      if (j == 11)
        taper -= .12f + .09f * random01(seed + k);
      V3 d = polygon[k] * taper;
      float uneven = j == 11
                         ? .33f * radius * (random01(seed + k / 2 + 33) - .46f)
                         : .04f * std::sin(z + polygon[k].z);
      rim[k] = {x + d.x + tiltX * dy, y[j] + uneven, z + d.z + tiltZ * dy};
    }
    if (j)
      for (int k = 0; k < 12; ++k) {
        int n = (k + 1) % 12;
        V3 norm = unit(cross(rim[k] - prev[k], prev[n] - prev[k]));
        float kind = ((j == 3 || j == 5 || j == 7) &&
                      noise((x + polygon[k].x) * .8f, z * .63f) > .15f)
                         ? 17.f
                         : 11.f;
        auto v = [&](V3 p) {
          return Vertex{p, norm, p.z * .42f + p.x * .15f, p.y * .38f, kind};
        };
        quad(out, v(prev[k]), v(rim[k]), v(rim[n]), v(prev[n]));
      }
    prev = rim;
  }
  V3 c{x + tiltX * h, top + .055f, z + tiltZ * h};
  for (int k = 0; k < 12; ++k) {
    V3 a = rim[k], b = rim[(k + 1) % 12], n = unit(cross(c - a, b - a));
    float kind = random01(seed + 51) < .34f ? 19.f : 11.f;
    out.insert(out.end(), {{a, n, a.x, .65f, kind},
                           {c, n, c.x, .7f, kind},
                           {b, n, b.x, .71f, kind}});
  }
}

inline void basalt(Buffer &out) {
  for (int tier = 0; tier < 3; ++tier) {
    float z = 3.8f - tier * .57f;
    for (int i = 0; z > -44.f; ++i) {
      uint32_t k = hash(497u + i * 619u + uint32_t(tier) * 46703u);
      float r = .64f + .59f * random01(k),
            x = cliffFace(z) + tier * 1.64f + .32f * (random01(k + 1) - .5f);
      // The broken rim climbs toward the near bank; forest is visible above it.
      float stair = std::floor(5.f * smooth((z + 30.f) / 33.f)) * .70f;
      float rim = 1.62f + stair + tier * .82f +
                  1.45f * noise(z * .23f, tier * .65f) + .65f * random01(k + 2);
      float h = std::max(1.5f, rim - height(x, z) + .74f);
      column(out, x, z, r, h, k);
      z -= r * (1.20f + .33f * random01(k + 3));
    }
  }
}

// Attached compound sprays form the woodland roof. Their scale decreases
// through the crown; the visible perimeter is composed of individual leaves.
inline void canopySpray(Buffer &out, V3 origin, V3 direction, float span,
                        uint32_t seed, bool near) {
  V3 f = unit(direction), side = unit(cross({0, 1, 0}, f));
  int pairs = near ? 6 : 4;
  const int segments = near ? 3 : 2;
  auto axisPoint = [&](float t) {
    return origin + f * (span * t) + V3{0, span * .10f * std::sin(t * 3.1f), 0};
  };
  // Both leaflets attach to the same physical segment of the rachis. A few
  // segments resolve its slight curvature even when the leaf fills the view.
  auto socketPoint = [&](float t) {
    int i = std::min(segments - 1, int(t * segments));
    V3 p = axisPoint(float(i) / segments);
    return p + (axisPoint(float(i + 1) / segments) - p) * (t * segments - i);
  };
  Vertex previousL{}, previousR{};
  for (int i = 0; i <= segments; ++i) {
    float t = float(i) / segments;
    V3 p = axisPoint(t), half = side * (span * (.009f - .008f * t));
    Vertex l{p - half, {0,1,0}, 0, t, 60.f + .25f * t},
           r{p + half, {0,1,0}, 1, t, 60.f + .25f * t};
    if (i) quad(out, previousL, l, r, previousR);
    previousL = l;
    previousR = r;
  }
  bool detailed = near && span > 2.2f;
  for (int i = 0; i < pairs; ++i) {
    for (int hand : {-1, 1}) {
      uint32_t k = hash(seed + i * 17u + uint32_t(hand + 1) * 55u);
      if (random01(k) < .06f)
        continue;
      float socket = (i + .36f + .14f * hand) / pairs;
      V3 base = socketPoint(socket);
      float len = span * (.20f + .17f * random01(k + 1)) *
                  (.68f + .32f * std::sin(3.14f * socket));
      V3 axis = unit(f * (.20f + .48f * random01(k + 2)) + side * float(hand) +
                     V3{0, .06f + .45f * (random01(k + 3) - .5f), 0});
      V3 width = unit(cross({0, 1, 0}, axis)) *
                 (len * (.16f + .12f * random01(k + 4)));
      V3 tip = base + axis * len + V3{0, -.12f * len, 0};
      outcrop_forest::leaflet(out, base, tip, width, len * .075f,
                              random01(k + 5) * 5.f, socket, outcrop_forest::Spray::Canopy, detailed);
    }
  }
  V3 tipBase = axisPoint(1.f);
  V3 tip = tipBase + f * (span * .22f) - V3{0, span * .055f, 0};
  outcrop_forest::leaflet(out, tipBase, tip, side * (.047f * span), .014f * span,
                          random01(seed) * tau, 1.f, outcrop_forest::Spray::Canopy, detailed);
}

inline void crown(Buffer &out, const outcrop_forest::Tree &tree, bool near) {
  int boughs = near ? 17 : 10;
  for (int i = 0; i < boughs; ++i) {
    uint32_t k = hash(tree.seed + i * 719u);
    float t = .40f + .55f * (i + random01(k)) / boughs;
    float a = tree.phase + i * 2.399963f + .92f * (random01(k + 1) - .5f);
    V3 f{std::cos(a), 0, std::sin(a)}, side{-f.z, 0, f.x};
    V3 base = tree.center(t) + f * tree.width(a, t) * .76f;
    float len = tree.h * (.11f + .15f * random01(k + 2)) *
                (1.f - .75f * smooth((t - .72f) / .27f));
    V3 sweep = side * (len * (random01(k + 3) - .5f) * .67f);
    std::array<V3, 5> branch = {
        base, base + f * len * .19f + V3{0, len * .17f, 0},
        base + f * len * .43f + sweep * .12f + V3{0, .27f * len, 0},
        base + f * len * .72f + sweep * .51f + V3{0, .25f * len, 0},
        base + f * len + sweep + V3{0, .39f * len, 0}};
    outcrop_forest::limb(out, branch,
                         std::array<float, 5>{len * .066f, len * .047f,
                                              len * .032f, len * .017f,
                                              len * .007f},
                         a, near ? 7 : 5);
    if (i == 0 && random01(k + 7) < .65f)
      continue;
    int arms = near ? 6 : 4;
    for (int j = 0; j < arms; ++j) {
      float p = (j + .8f) / (arms + .5f) * 3.99f;
      int m = int(p);
      V3 joint = branch[m] + (branch[m + 1] - branch[m]) * (p - m);
      float hand = j % 2 ? 1.f : -1.f;
      V3 d =
          unit(f * .56f + side * (hand * (.66f + .37f * random01(k + j + 12))) +
               V3{0, .16f, 0});
      float reach = len * (.56f - .20f * j / arms);
      std::array<V3, 3> twig = {
          joint, joint + d * (reach * .49f) + V3{0, .10f * reach, 0},
          joint + d * reach};
      outcrop_forest::limb(
          out, twig,
          std::array<float, 3>{.039f * reach, .022f * reach, .007f * reach}, a,
          4);
      for (int b = 0; b < (near ? 5 : 3); ++b) {
        float q = (b + .4f) / (near ? 5.f : 3.f);
        V3 launch = joint + d * (reach * q) +
                    V3{0, .09f * reach * std::sin(3.14f * q), 0};
        V3 lateral = unit(cross({0, 1, 0}, d));
        canopySpray(out, launch,
                    d * .70f + lateral * (b % 2 ? .64f : -.64f) +
                        V3{0, .22f * std::sin(6 * q), 0},
                    reach * (.95f + .3f * random01(k + b + 23)),
                    k + 131 * j + b, near);
      }
    }
  }
}

struct Landmark {
  float x, z, r, h;
  bool broken;
};
inline constexpr Landmark landmarks[] = {
      {-10, -9, 2.0f, 39, false},
      {-9.15f, -27.f, 2.55f, 43, false},
      {-1.58f, -26.f, 1.64f, 10.4f, true},
      {-12.2f, -43, 1.74f, 43, false},
      {2.4f, -48, 1.65f, 41, false},
      {15.1f, -31, 1.17f, 36, false},
      {12.2f, -14.4f, 1.56f, 33, false},
      {15.1f, 4.1f, 1.90f, 34, false},
      {-9.4f, 13, 2.27f, 40, false},
      {4.0f, -69, 1.07f, 37, false},
      {-17.8f, -8.1f, 2.10f, 36, false},
      // Across the headwater rise, trunks taper away along either side of
      // the morning light. The tallest far crowns span the skyline.
      {6.3f, -62.f, .72f, 28.f, false},
      {7.2f, -79.f, 1.03f, 35.f, false},
      {11.2f, -94.f, .56f, 27.f, false},
      {14.0f, -113.f, .81f, 31.f, false},
      {16.4f, -115.5f, .35f, 25.f, false},
      {19.55f, -117.2f, .52f, 32.f, false},
      {16.2f, -89.f, .83f, 33.f, false},
      {15.0f, -68.f, .91f, 36.f, false},
      {13.85f, -48.f, .90f, 32.f, false},
      {18.7f, -45.f, .88f, 31.f, false},
      {20.2f, -41.f, 1.25f, 36.f, false},
      {22.9f, -52.f, .78f, 30.f, false},
      {29.2f, -69.f, .68f, 31.f, false},
      {34.1f, -73.f, 1.11f, 36.f, false},
      {3.15f, -87.f, .60f, 32.f, false},
      {-6.3f, -101.f, .47f, 31.f, false}};

inline outcrop_forest::Tree landmarkTree(int index) {
  const auto &g = landmarks[index];
  uint32_t k = hash(59114u + index);
  float base = height(g.x, g.z) - .18f;
  return {g.x,
          g.z,
          base,
          g.r,
          g.h,
          random01(k) * tau,
          g.r * (random01(k + 1) - .5f) * 1.30f,
          g.r * (random01(k + 2) - .5f) * 1.65f,
          k,
          g.broken};
}

using Sectors = std::map<int, int>;

// Host -1 is the creek hero. Remaining IDs follow the fixed landmark list.
inline void forest(Buffer &out, const std::filesystem::path &assets,
                   const Sectors &sectors) {
  const auto main = hero();
  auto sector = sectors.find(-1);
  if (sector == sectors.end())
    creek_buttress::splice(
        out, heroTrunk(),
        creek_buttress::build(creekPatch(),
                              mesh_displacement::ScanPair(assets)));
  else
    creek_buttress::splice(out, heroTrunk(), {}, sector->second);
  roots(out, main, true);
  crown(out, main, true);
  for (int i = 0; i < int(std::size(landmarks)); ++i) {
    const auto &g = landmarks[i];
    auto tree = landmarkTree(i);
    uint32_t k = tree.seed;
    auto placed = sectors.find(i);
    if (placed != sectors.end() && placed->second == -1)
      continue; // A cooked whole tree occupies this landmark.
    size_t trunkStart = out.size();
    if (placed == sectors.end()) {
      bankTrunk(out, tree, g.z > -55.f);
    } else {
      Buffer host;
      bankTrunk(host, tree, true);
      creek_buttress::splice(out, host, {}, placed->second);
    }
    if (g.broken) {
      // A split running down one side leaves three standing blades of wood.
      // Carry each tear into the rim and cavity so the broken top reads in
      // silhouette.
      V3 top = tree.center(1.f);
      for (size_t index = trunkStart; index < out.size(); ++index) {
        auto &v = out[index];
        float t = (v.pos.y - tree.base) / tree.h;
        float a = std::atan2(v.pos.z - top.z, v.pos.x - top.x);
        float blade =
            .5f + .5f * std::cos(3.f * a + .53f * std::sin(2 * a + .62f));
        v.pos.y += smooth((t - .64f) / .32f) * tree.radius *
                   (1.30f * std::pow(blade, 2.7f) - .99f);
      }
    }
    if (g.z > -55.f)
      roots(out, tree, false);
    if (!g.broken)
      crown(out, tree, g.z > -35);
    else { // Splinters of a lightning-damaged leader outlast the heartwood.
      for (int j = 0; j < 5; ++j) {
        float a = tau * random01(k + j + 41), r = .69f * g.r;
        V3 base = tree.center(.95f) + V3{r * std::cos(a), 0, r * std::sin(a)};
        float len = .24f + 2.86f * std::pow(random01(k + j + 64), 1.8f);
        std::array<V3, 3> splinter = {
            base, base + V3{.10f, len * .59f, -.16f},
            base + V3{.23f * std::sin(a), len, .24f * std::cos(a)}};
        outcrop_forest::limb(out, splinter,
                             std::array<float, 3>{.31f, .18f, .008f}, a, 5);
      }
    }
  }
  // Younger timber colonizes the raised terraces in small clumps. Its lower
  // crowns break the far bank between the tall, open-grown old trees.
  const V3 coppices[] = {
      {5.3f, 0, -66.f},   {14.4f, 0, -74.f},  {6.6f, 0, -79.f},
      {11.f, 0, -90.f},   {17.f, 0, -96.f},   {8.2f, 0, -104.f},
      {13.1f, 0, -111.f}, {19.3f, 0, -115.f}, {22.6f, 0, -88.f}};
  uint32_t id = 59113u + std::size(landmarks);
  for (const V3 &site : coppices) {
    uint32_t stand = hash(++id);
    for (int j = 0; j < 7; ++j) {
      uint32_t k = hash(stand + j * 331u);
      float a = tau * random01(k), distance = 3.6f * std::sqrt(random01(k + 1));
      float x = site.x + distance * std::cos(a),
            z = site.z + distance * std::sin(a);
      float h = 2.1f + 5.7f * random01(k + 2),
            r = h * (.025f + .018f * random01(k + 3));
      outcrop_forest::Tree sapling{
          x, z,    height(x, z) - .05f,           r,
          h, a,    .44f * distance * std::cos(a), .44f * distance * std::sin(a),
          k, false};
      outcrop_forest::limb(
          out,
          std::array<V3, 4>{sapling.center(0), sapling.center(.36f),
                            sapling.center(.72f), sapling.center(1)},
          std::array<float, 4>{r, .77f * r, .43f * r, .027f * r}, a, 7);
      for (int limb = 0; limb < 7; ++limb) {
        float level = .23f + .71f * (limb + .4f) / 7.f;
        float bearing = a + limb * 2.399963f;
        V3 forward{std::cos(bearing), 0, std::sin(bearing)},
            across{-forward.z, 0, forward.x};
        float reach =
            h * (.24f + .13f * random01(k + limb + 9)) * (1.f - .56f * level);
        V3 foot = sapling.center(level),
           joint = foot + forward * (reach * .50f) + V3{0, reach * .24f, 0};
        V3 tip = foot + forward * reach + V3{0, reach * .51f, 0};
        outcrop_forest::limb(
            out, std::array<V3, 3>{foot, joint, tip},
            std::array<float, 3>{r * .28f, r * .14f, r * .027f}, bearing, 4);
        for (int hand : {-1, 1})
          canopySpray(out, joint,
                      forward * .52f + across * (hand * .72f) + V3{0, .40f, 0},
                      reach * .87f, k + limb * 5 + hand, false);
        canopySpray(out, tip, forward + V3{0, .32f, 0}, reach * .77f,
                    k + limb * 11, false);
      }
    }
  }
  for (int i = 0; i < 125; ++i) {
    uint32_t k = hash(49157u + 15247u * i);
    float z = 17.f - 137.f * random01(k), sign = i % 2 ? 1.f : -1.f;
    float nearBank =
        streamWidth(z) + 3.4f + 18.f * std::pow(random01(k + 1), .72f);
    float x = streamCenter(z) + nearBank * sign;
    // Keep an off-center opening at the back of the watercourse.
    float daylightAxis = 4.8f - .115f * z;
    if (z < -16.f && std::abs(x - daylightAxis) < 3.2f + .023f * (-z))
      continue;
    // The old snag stands in a small clearing that follows the outside of
    // the upstream bend. Young timber resumes on the far slope.
    float gladeCenter = -1.1f + .095f * (z + 26.f);
    if (z < -21.f && z > -84.f && std::abs(x - gladeCenter) < .13f * (17.f - z))
      continue;
    float r = .48f + 1.33f * std::pow(random01(k + 2), 1.3f);
    float h = (14.f + 12.f * random01(k + 3)) * (.63f + .49f * r);
    outcrop_forest::Tree tree{x,
                              z,
                              height(x, z) - .19f,
                              r,
                              h,
                              tau * random01(k + 4),
                              r * (random01(k + 5) - .5f) * 1.5f,
                              r * (random01(k + 6) - .5f) * 1.7f,
                              k,
                              false};
    bankTrunk(out, tree, false);
    if (z > -65 || i % 2 == 0)
      crown(out, tree, false);
  }
}

inline void generate(std::vector<Vertex> &out,
                     const std::filesystem::path &assets,
                     uint32_t stoneSeed = 0, const Sectors &sectors = {}) {
  ground(out);
  gravel(out, stoneSeed);
  basalt(out);
  forest(out, assets, sectors);
  bridge(out);
  riffle(out, .6f, -.3f, 2.45f, .25f, 817);
  riffle(out, -3.9f, -2.45f, -.15f, .14f, 712);
  riffle(out, -5.15f, -.97f, 2.4f, .17f, 893);
  riffle(out, -12.1f, -2.55f, 1.5f, .19f, 583);
  riffle(out, -15.8f, -1.6f, 2.3f, .24f, 539);
  riffle(out, -21.0f, -2.1f, 2.2f, .23f, 311);
}
} // namespace root_vault
