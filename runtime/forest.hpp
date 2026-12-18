#pragma once

#include "landscape.hpp"

// The lake-facing forest margin follows a bowed contour. All woody geometry
// lands on the same height function as the terrain mesh.
namespace outcrop_forest {
using outcrop_terrain::height;
using outcrop_terrain::random01;
constexpr float tau = 6.283185307f;
using Buffer = std::vector<Vertex>;

inline void quad(Buffer &out, const Vertex &a, const Vertex &b, const Vertex &c,
                 const Vertex &d) {
  out.insert(out.end(), {a, b, c, a, c, d});
}

inline V3 sideways(V3 direction) {
  return unit(cross(std::abs(direction.y) > .93f ? V3{1, 0, 0} : V3{0, 1, 0},
                    direction));
}

inline float forestEdge(float z) {
  return 8.7f + std::max(0.f, 10.f - z) * .14f + 2.4f * std::sin(z * .061f);
}

// The same cross-section is parallel transported along every segment. Bark
// stripes stay aligned around each bend, even on near-vertical branches.
template <size_t N>
inline void limb(Buffer &out, const std::array<V3, N> &spine,
                 const std::array<float, N> &radius, float uvStart, int sides) {
  std::vector<Vertex> last(sides + 1), ring(sides + 1);
  V3 axis = unit(spine[1] - spine[0]), u = sideways(axis);
  float length = 0;
  for (size_t i = 0; i < N; ++i) {
    if (i)
      length +=
          std::sqrt(dot(spine[i] - spine[i - 1], spine[i] - spine[i - 1]));
    axis = unit(spine[std::min(i + 1, N - 1)] - spine[i ? i - 1 : 0]);
    u = unit(u - axis * dot(u, axis));
    V3 v = cross(axis, u);
    for (int j = 0; j <= sides; ++j) {
      float t = float(j) / sides, a = t * tau;
      V3 normal = u * std::cos(a) + v * std::sin(a);
      ring[j] = {spine[i] + normal * radius[i], normal,
                 uvStart + t * radius[0] * tau * .64f, length * .48f, 6};
    }
    if (i)
      for (int j = 0; j < sides; ++j)
        quad(out, last[j], last[j + 1], ring[j + 1], ring[j]);
    last.swap(ring);
  }
}

enum class Spray { Canopy, GroundFern, TreeFern };

// U runs margin to margin and V follows the midrib. Flex follows the parent
// rachis at the insertion, then increases out to the leaflet's free tip.
inline void leaflet(Buffer &out, V3 base, V3 tip, V3 crossBlade, float cup,
                    float phase, float attachment, Spray form, bool detailed) {
  V3 length = tip - base, across = unit(crossBlade);
  V3 top = unit(cross(length, across));
  if (top.y < 0)
    top = top * -1.f;
  bool woody = form == Spray::Canopy;
  float kind = woody ? 8.f : 59.f;
  float twist = std::sin(phase * 3.71f);
  float terminal = attachment + (1.f - attachment) * .56f;
  auto rib = [&](float t) {
    return base + length * t + top * (cup * 4.f * t * (1.f - t)) +
           crossBlade * (.18f * twist * t * (1.f - t));
  };
  Vertex start{base, top, .5f, 0, kind + attachment * .25f};
  Vertex end{tip, top, .5f, 1, kind + terminal * .25f};
  const int rings = detailed ? 2 : 1;
  std::array<Vertex, 3> previous{};
  for (int i = 0; i < rings; ++i) {
    float t = rings == 1 ? .43f : (i ? .70f : .31f);
    float width = rings == 1 ? 1.f : (i ? .68f : .95f);
    // An unequal pair of shoulders and a drawn-out drip tip stay readable
    // when the finer serrations and veins fall below a pixel.
    float skew = (woody ? .049f : .085f) * (1.f + .40f * twist);
    float fold = (woody ? .23f : .35f) + .13f * twist;
    float leafKind = kind + .25f * (attachment + (terminal - attachment) * t);
    std::array<Vertex, 3> row{};
    for (int j = 0; j < 3; ++j) {
      float hand = float(j - 1);
      V3 pos = rib(t + skew * hand) + crossBlade * (hand * width * (1.f + .11f * hand * twist));
      pos = pos + top * (-cup * std::abs(hand) * (1.f + hand * twist * .72f));
      row[j] = {pos, unit(top + across * (fold * hand)), .5f + hand * .5f, t, leafKind};
    }
    if (i == 0)
      out.insert(out.end(), {start, row[0], row[1], start, row[1], row[2]});
    else
      for (int j = 0; j < 2; ++j)
        quad(out, previous[j], row[j], row[j + 1], previous[j + 1]);
    previous = row;
  }
  out.insert(out.end(), {previous[0], end, previous[1], previous[1], end, previous[2]});
}

// A pinnate frond has a curving central rib and independent, skewed leaflets.
// The basal pairs get shorter again so their pinnate silhouettes stay legible.
inline void frond(Buffer &out, V3 root, float direction, float reach,
                  float rise, float droop, int pairs, float leafWidth,
                  float phase, Spray form = Spray::GroundFern, bool detailed = false) {
  V3 rad{std::cos(direction), 0, std::sin(direction)}, side{-rad.z, 0, rad.x};
  auto center = [&](float t) {
    return root + rad * (reach * t) +
           side * (reach * .085f * t * t * std::sin(phase)) +
           V3{0, rise * std::sin(t * 1.65f) - droop * t * t, 0};
  };
  Vertex previousL{}, previousR{};
  for (int j = 0; j <= pairs; ++j) {
    float t = float(j) / pairs;
    V3 p = center(t), half = side * (reach * (.010f - .009f * t));
    Vertex l{p - half, {0, 1, 0}, 0, t, 60.f + .25f * t},
        r{p + half, {0, 1, 0}, 1, t, 60.f + .25f * t};
    if (j)
      quad(out, previousL, l, r, previousR);
    previousL = l;
    previousR = r;
    if (j == 0 || j == pairs)
      continue;
    float extent = reach * leafWidth *
                   std::pow(std::max(0.f, std::sin(3.14159f * t)), .64f);
    for (float sign : {-1.f, 1.f}) {
      const float s = t + sign * .017f,
                  wave = std::sin(phase + float(j) * 1.81f + sign);
      V3 foot = center(s);
      V3 end = foot + side * (sign * extent * (1 + .095f * wave)) +
               rad * (extent * (.55f + .57f * t));
      end.y += extent * (.15f + .20f * wave - .42f * t);
      V3 width = unit(rad * (sign * .77f) - side * .34f) *
                 (extent * .18f + .005f * reach);
      float specimen = phase + j * 1.41f + sign * .97f;
      if (form == Spray::TreeFern && detailed && j < pairs - 1) {
        // The tree fern is twice divided. Opposing pinnules overlap at their
        // bases and separate towards the tip of each arching pinna.
        V3 along = end - foot, crossAxis = unit(width);
        int teeth = 3 + int(2.f * std::sin(3.14159f * t));
        V3 thin = width * .12f;
        quad(out, {foot - thin, {0,1,0}, 0, 0, 60.f + .25f * s},
             {foot + thin, {0,1,0}, 1, 0, 60.f + .25f * s},
             {end + thin * .12f, {0,1,0}, 1, 1, 60.f + .25f * (s + (1.f - s) * .42f)},
             {end - thin * .12f, {0,1,0}, 0, 1, 60.f + .25f * (s + (1.f - s) * .42f)});
        for (int k = 0; k < teeth; ++k)
          for (int hand : {-1, 1}) {
            float q = (.20f + k + .16f * hand) / teeth;
            V3 socket = foot + along * q;
            V3 smallTip = socket + along * (.20f + .074f * q) +
                          width * (float(hand) * (1.45f - .86f * q));
            leaflet(out, socket, smallTip, crossAxis * (extent * .036f),
                    .011f * extent, specimen + k, s + (1.f - s) * q * .42f, form, false);
          }
      } else {
        leaflet(out, foot, end, width, extent * .061f, specimen, s, form, detailed);
      }
    }
  }
  if (form == Spray::Canopy) {
    V3 tipBase = center(1.f);
    V3 tip = tipBase + rad * (reach * .19f) - V3{0, reach * .05f, 0};
    leaflet(out, tipBase, tip, side * (.049f * reach), reach * .012f, phase,
            1.f, form, detailed);
  }
}

struct Tree {
  float x, z, base, radius, h, phase, bendX, bendZ;
  uint32_t seed;
  bool broken;
  float leanX = 0;
  V3 center(float t) const {
    float bow = std::sin(t * 2.5f);
    return {x + leanX * t + bendX * t * t + radius * .16f * bow, base + h * t,
            z + bendZ * t * t - radius * .11f * bow};
  }
  // Deep buttress folds taper gradually rather than ending in a foot ring.
  float width(float a, float t) const {
    float warped = a + .035f * std::sin(4 * a + phase) + .06f * t;
    float folds =
        .5f + .5f * std::cos(9 * warped + phase + .48f * std::sin(3 * a));
    float fine =
        .5f + .5f * std::cos(20 * a + phase + .9f * std::sin(5 * a + t * 2));
    float flare = std::exp(-std::max(0.f, t) * h / (radius * 1.45f));
    float taper = broken ? (1.f - .20f * t)
                         : (1.f - .965f * std::pow(std::max(t, 0.f), 1.16f));
    float uneven = .06f * std::sin(3 * a + phase) +
                   .039f * std::sin(7 * a + 1.1f * t + phase);
    return radius * (taper * (1.f + uneven + .091f * folds + .026f * fine) +
                     flare * (.29f + 1.15f * folds * folds));
  }
  V3 skin(float a, float t) const {
    V3 p = center(t);
    float r = width(a, t);
    p.x += r * std::cos(a);
    p.z += r * std::sin(a);
    if (broken) {
      float spikes = std::pow(
          std::max(0.f, std::sin(7 * a + phase + .52f * std::sin(13 * a))),
          5.f);
      float notch =
          .11f * std::sin(4 * a + phase) + .07f * std::sin(15 * a + .4f);
      p.y += radius * (.48f * spikes + notch) * std::pow(std::max(t, 0.f), 7.f);
    }
    return p;
  }
};

constexpr int nearTrunkSides = 65;

inline void trunk(Buffer &out, const Tree &tree, bool near) {
  int sides = near ? nearTrunkSides : 31;
  const std::array<float, 12> levels = {-.045f, .002f, .026f, .065f, .12f, .21f,
                                        .34f,   .50f,  .67f,  .82f,  .94f, 1.f};
  std::vector<Vertex> last(sides + 1), ring(sides + 1);
  for (size_t i = 0; i < levels.size(); ++i) {
    float t = levels[i];
    for (int j = 0; j <= sides; ++j) {
      float a = tau * float(j) / sides;
      V3 p = tree.skin(a, t);
      V3 n = unit(cross(tree.skin(a, t + .002f) - tree.skin(a, t - .002f),
                        tree.skin(a + .009f, t) - tree.skin(a - .009f, t)));
      ring[j] = {p, n, tree.phase + a * tree.radius * .70f, t * tree.h * .47f,
                 6};
    }
    if (i)
      for (int j = 0; j < sides; ++j)
        quad(out, last[j], ring[j], ring[j + 1], last[j + 1]);
    last.swap(ring);
  }
  if (!tree.broken)
    return;
  // Ring of exposed sapwood around a hollow with an irregular fractured lip.
  auto fracture = [&](int j, float inside, float depth) {
    float a = tau * float(j) / sides;
    V3 p = last[j].pos, c = tree.center(1);
    p = c + (p - c) * inside;
    p.y = last[j].pos.y - depth * (.77f + .21f * std::cos(3 * a + tree.phase));
    return Vertex{p, {0, 1, 0}, std::cos(a) * inside, std::sin(a) * inside, 7};
  };
  for (int j = 0; j < sides; ++j) {
    auto o1 = fracture(j, 1, 0), o2 = fracture(j + 1, 1, 0);
    auto i1 = fracture(j, .58f, .056f * tree.radius),
         i2 = fracture(j + 1, .58f, .056f * tree.radius);
    V3 topNormal = unit(cross(i1.pos - o1.pos, o2.pos - o1.pos));
    if (topNormal.y < 0)
      topNormal = topNormal * -1.f;
    o1.normal = o2.normal = i1.normal = i2.normal = topNormal;
    quad(out, o1, i1, i2, o2);
    auto w1 = fracture(j, .42f, tree.radius * 1.55f),
         w2 = fracture(j + 1, .42f, tree.radius * 1.55f);
    V3 normal = unit(cross(w1.pos - i1.pos, i2.pos - i1.pos));
    i1.normal = i2.normal = w1.normal = w2.normal = normal;
    i1.kind = i2.kind = w1.kind = w2.kind = 6;
    i1.u = w1.u = tree.phase + tau * j * tree.radius / sides;
    i2.u = w2.u = tree.phase + tau * (j + 1) * tree.radius / sides;
    w1.v = w2.v = 0;
    i1.v = i2.v = .71f * tree.radius;
    quad(out, i1, w1, w2, i2);
    Vertex center = fracture(j, 0, tree.radius * 1.65f);
    center.pos.y = tree.base + tree.h - tree.radius * 1.54f;
    out.insert(out.end(), {w1, center, w2});
  }
}

inline void groundRoots(Buffer &out, const Tree &tree) {
  // Sloping blade-like buttresses descend into exposed sinuous roots.
  for (int j = 0; j < 9; ++j) {
    float a = (tau * j - tree.phase) / 9.f;
    float turn = (random01(tree.seed + j * 31) - .5f) * .75f;
    float length = tree.radius * (2.5f + 1.6f * random01(tree.seed + j + 143));
    std::array<V3, 7> line;
    std::array<float, 7> radii;
    for (size_t k = 0; k < line.size(); ++k) {
      float t = float(k) / (line.size() - 1), ang = a + turn * t;
      float d = tree.radius * .75f + length * t;
      float x = tree.x + d * std::cos(ang), z = tree.z + d * std::sin(ang);
      float r = tree.radius * (.30f * std::pow(1 - t, 1.6f) + .011f);
      line[k] = {x,
                 height(x, z) + tree.radius * 1.7f * std::pow(1 - t, 4.f) +
                     r * .26f - .055f,
                 z};
      radii[k] = r;
    }
    limb(out, line, radii, tree.phase + float(j), 8);
  }
}

inline void branches(Buffer &out, const Tree &tree, bool near) {
  int branches = near ? 22 : 14;
  for (int i = 0; i < branches; ++i) {
    uint32_t k = tree.seed + i * 73u;
    // Old trees along the opening lost most low boughs to shade. Their
    // surviving branches are concentrated in uneven crowns above the gap.
    bool grove = tree.x < 25.f && tree.z > -24.f && tree.z < 12.f;
    if (grove && ((i < branches / 3 && random01(k + 99) < .82f) ||
                  random01(k + 101) < .22f))
      continue;
    float a = tree.phase + i * 2.39996f + (random01(k + 3) - .5f) * .45f;
    float t = .36f + .59f * (i + random01(k + 2)) / branches;
    if (grove) {
      t += .039f * (random01(k + 77) - .5f);
      a += .69f * (random01(k + 81) - .5f);
    }
    V3 rad{std::cos(a), 0, std::sin(a)}, side{-rad.z, 0, rad.x};
    V3 base = tree.center(t) + rad * tree.width(a, t) * .78f;
    float len = tree.h * (.13f + .13f * random01(k)) *
                (1 - .8f * std::max(0.f, (t - .73f) / .27f));
    V3 drift = side * ((random01(k + 1) - .5f) * len * .56f);
    std::array<V3, 4> twig = {
        base, base + rad * len * .28f + V3{0, len * .22f, 0},
        base + rad * len * .68f + drift * .25f + V3{0, len * .27f, 0},
        base + rad * len + drift + V3{0, len * .46f, 0}};
    limb(out, twig,
         std::array<float, 4>{.067f * len, .045f * len, .025f * len,
                              .009f * len},
         tree.phase, 6);
    if (i < 2 && near)
      continue; // lower limbs self-prune in the shade
    for (int spray = 0; spray < (near ? 9 : 5); ++spray) {
      float f = (spray + 1.f) / (near ? 10.f : 6.f);
      float idx = f * 2.98f;
      int n = int(idx);
      V3 p = twig[n] + (twig[n + 1] - twig[n]) * (idx - n);
      float sign = spray % 2 ? 1.f : -1.f;
      frond(out, p, a + sign * (.42f + .77f * f),
            len * (.58f + .29f * random01(k + spray)), len * .19f, len * .27f,
            near ? 8 : 5, .34f, tree.phase + spray * .17f, Spray::Canopy, near);
    }
  }
}

inline void makeTree(Buffer &out, float x, float z, float radius, float h,
                     bool broken, uint32_t seed, bool near) {
  if (height(x, z) < outcrop_terrain::seaLevel + .04f)
    return;
  Tree tree{x,
            z,
            height(x, z) - .10f,
            radius,
            h,
            random01(seed) * tau,
            (random01(seed + 1) - .5f) * radius * 1.4f,
            (random01(seed + 2) - .5f) * radius * 1.7f,
            seed,
            broken};
  trunk(out, tree, near);
  if (near)
    groundRoots(out, tree);
  if (!broken)
    branches(out, tree, near);
}

// Shade-tolerant fern trees occupy the light gap under the first giant limbs.
// Their broad sloping fans give the dark margin a separate, human-scale layer.
inline void treeFern(Buffer &out, float x, float z, float h, float span,
                     uint32_t k) {
  if (height(x, z) < outcrop_terrain::seaLevel + .04f)
    return;
  float phase = tau * random01(k + 32);
  float dx = .25f * std::cos(phase), dz = .25f * std::sin(phase);
  V3 base{x, height(x, z) - .05f, z};
  std::array<V3, 4> stem = {base, base + V3{dx * .15f, h * .28f, dz * .15f},
                            base + V3{dx * .8f, h * .67f, dz * .8f},
                            base + V3{dx, h, dz}};
  limb(out, stem,
       std::array<float, 4>{.081f * h, .058f * h, .050f * h, .037f * h}, phase,
       8);
  for (int j = 0; j < 13; ++j) {
    float upper = float(j) / 12.f;
    float reach = span * (.96f + .17f * random01(k + j) - .19f * upper);
    float a = phase + j * 2.39996f;
    V3 foot = stem.back() +
              V3{.07f * std::cos(a), .18f * span * upper, .07f * std::sin(a)};
    bool near = x < 23.f && z > -25.f;
    float droop = span * (.75f - .46f * upper);
    frond(out, foot, a, reach, span * (.25f + .69f * upper), droop,
          near ? 11 : 9, .225f, phase + j * .71f, Spray::TreeFern, near);
  }
}

// Rolled peristome, recurved hood and a thin ventral wing grow from one
// pitcher. Each plant progresses from a narrow green tube to a flared copper
// cup.
inline void windCup(Buffer &out, V3 foot, float size, float angle, float age,
                    uint32_t seed) {
  constexpr int maxSides = 44;
  int sides = size > .47f ? maxSides : 28;
  struct Section {
    float y, radius, warp, v;
  };
  constexpr Section sections[] = {
      {0, .071f, 0, 0},           {.27f, .104f, .015f, .22f},
      {.48f, .214f, .13f, .46f},  {.68f, .35f, .39f, .68f},
      {.84f, .411f, .72f, .84f},  {.92f, .425f, .95f, .91f},
      {.952f, .451f, 1.f, .965f}, {.980f, .449f, 1.f, 1.f},
      {.994f, .427f, 1.f, .986f}, {.966f, .396f, .98f, .955f},
      {.86f, .371f, .73f, .82f},  {.67f, .264f, .40f, .60f},
      {.47f, .092f, .08f, .30f}};
  V3 axis{std::cos(angle), 0, std::sin(angle)}, side{-axis.z, 0, axis.x};
  float phase = tau * random01(seed), lean = .19f + .15f * age;
  float material = 10.f + .24f * age;
  std::array<std::array<Vertex, maxSides + 1>, std::size(sections)> rings;
  for (size_t i = 0; i < rings.size(); ++i) {
    const auto &s = sections[i];
    for (int j = 0; j <= sides; ++j) {
      float u = float(j) / sides, a = tau * u + 3.14159265f;
      float along = std::cos(a), across = std::sin(a);
      float lobe =
          .16f * std::sin(3 * a + phase) + .063f * std::sin(7 * a - phase);
      float cleft = std::pow(std::max(0.f, std::cos(a - .18f)), 7.f);
      float bite = std::max(0.f, (std::cos(a - phase * 1.3f) - .974f) / .026f) *
                   std::max(0.f, (age - .62f) / .38f);
      float rimHeight = -.08f * along + .37f * lobe -
                        (.11f + .25f * age) * cleft - .067f * bite;
      float flute = .026f * std::cos(8 * a + .6f * s.v + phase) +
                    .048f * std::sin(3 * a - phase);
      float radius = s.radius * (1.f + flute) * (.45f + .67f * std::sqrt(age)) *
                     (1.f - .045f * bite * s.warp);
      float sweep = lean * s.y * s.y + .08f * s.warp * along;
      V3 p = foot + axis * (size * (sweep + radius * along)) +
             side * (size * (.73f + .22f * age) * radius * across) +
             V3{0, size * (s.y + s.warp * rimHeight), 0};
      rings[i][j] = {p, {}, u, s.v, material};
    }
  }
  for (size_t i = 0; i < rings.size(); ++i) {
    for (int j = 0; j <= sides; ++j) {
      V3 dv = rings[std::min(i + 1, rings.size() - 1)][j].pos -
              rings[i ? i - 1 : 0][j].pos;
      V3 du =
          rings[i][(j + 1) % sides].pos - rings[i][(j + sides - 1) % sides].pos;
      rings[i][j].normal = unit(cross(dv, du));
    }
    if (i) {
      for (int j = 0; j < sides; ++j) {
        auto corner = [&](size_t row, int col) {
          Vertex pt = rings[row][col];
          if (i >= 9)
            pt.u += 2.f; // interior chart begins across the rolled rim
          return pt;
        };
        quad(out, corner(i - 1, j), corner(i, j), corner(i, j + 1),
             corner(i - 1, j + 1));
      }
    }
  }
  Vertex throat{foot + axis * (size * .045f) + V3{0, size * .43f, 0},
                {0, 1, 0},
                2.5f,
                .23f,
                material};
  for (int j = 0; j < sides; ++j) {
    Vertex l = rings.back()[j], r = rings.back()[j + 1];
    l.u += 2.f;
    r.u += 2.f;
    out.insert(out.end(), {l, throat, r});
  }

  // Anchor the entire hood base to the back half of the mouth. The midrib
  // holds the hood upright; its two thin lobes turn down toward the lumen.
  constexpr int rows = 10, columns = 9;
  std::array<std::array<Vertex, columns>, rows> hood;
  for (int j = 0; j < columns; ++j) {
    int rib = j - columns / 2;
    V3 attachment = rings[7][(sides + rib) % sides].pos;
    float across = float(rib) / (columns / 2), margin = std::abs(across);
    for (int i = 0; i < rows; ++i) {
      float t = float(i) / (rows - 1), bell = std::sin(3.14159f * t);
      float wing = bell * (.13f + .18f * age) + .028f * t;
      float cleft = std::exp(-23.f * across * across) * t * t * t;
      V3 roundedEdge = (attachment - rings[7][0].pos) * (-.91f * t * t * t);
      float asymmetry = (phase - 3.14f) * .023f * t * t * across;
      V3 p = attachment + roundedEdge - side * (size * across * wing) +
             axis * (size * ((.38f + .09f * std::sin(phase)) * t * t -
                             .085f * bell - .065f * cleft + asymmetry)) +
             V3{0,
                size * (.24f * bell + .16f * t - .12f * margin * margin * bell -
                        .16f * t * t * t * margin + .015f * cleft),
                0};
      hood[i][j] = {p, {}, 4.5f + .5f * across, t, material};
    }
  }
  for (int i = 0; i < rows; ++i)
    for (int j = 0; j < columns; ++j) {
      V3 dv = hood[std::min(i + 1, rows - 1)][j].pos -
              hood[std::max(0, i - 1)][j].pos;
      V3 du = hood[i][std::min(j + 1, columns - 1)].pos -
              hood[i][std::max(0, j - 1)].pos;
      hood[i][j].normal = unit(cross(dv, du));
      if (i && j)
        quad(out, hood[i - 1][j - 1], hood[i][j - 1], hood[i][j],
             hood[i - 1][j]);
    }
  // Two folded planes make the wing legible edge-on. It follows the seam
  // from the basal sheath to the notch beneath the lip.
  std::array<Vertex, 3> previous{};
  for (int i = 0; i <= 5; ++i) {
    Vertex wall = rings[i][sides / 2];
    float t = sections[i].v,
          width = size * std::sin(3.14159f * t) * (.065f + .065f * age);
    Vertex l{wall.pos - side * (.08f * width), side * -1.f, 6.f, t, material};
    Vertex r{wall.pos + side * (.08f * width), side, 7.f, t, material};
    Vertex ridge{wall.pos + axis * width, axis, 6.5f, t, material};
    if (i == 1) {
      out.insert(out.end(), {previous[0], l, ridge, previous[2], ridge, r});
    } else if (i > 1) {
      quad(out, previous[0], l, ridge, previous[1]);
      quad(out, previous[1], ridge, r, previous[2]);
    }
    previous = {l, ridge, r};
  }
  // Flat phyllodia persist around maturing pitchers. Their folded bases
  // clasp the foot and open into narrow blades above the damp substrate.
  for (int j = 0; j < 3; ++j) {
    float a = angle + tau * j / 3.f + .94f * (random01(seed + 37 * j) - .5f);
    V3 d{std::cos(a), 0, std::sin(a)}, s{-d.z, 0, d.x};
    float growth = .7f + .55f * random01(seed + 19 * j + 7);
    std::array<Vertex, 3> last{};
    for (int row = 0; row <= 5; ++row) {
      float t = row / 5.f, bow = std::sin(3.14159f * t);
      V3 mid = foot + d * (size * (.07f + .34f * t * t) * growth) +
               V3{0, size * (.035f + .34f * bow + .21f * t) * growth, 0};
      float w = size * (.004f + .085f * std::pow(std::max(0.f, bow), .74f));
      V3 n = unit(d * (-.8f + t) + V3{0, .22f + t, 0});
      Vertex left{mid - s * w, unit(n - s * .27f), 8.f, t * .45f, material};
      Vertex keel{mid + n * (w * .27f), n, 8.5f, t * .45f, material};
      Vertex right{mid + s * w, unit(n + s * .27f), 9.f, t * .45f, material};
      if (row) {
        quad(out, last[0], left, keel, last[1]);
        quad(out, last[1], keel, right, last[2]);
      }
      last = {left, keel, right};
    }
  }
}

inline void nativeCupDrifts(Buffer &out) {
  struct Colony {
    float x, z, span, size;
    int members;
  };
  // Keep the runnel center and the meadow route open. These are colonies
  // along two damp banks; the broader growths occur where the forest catches
  // water.
  constexpr Colony drifts[] = {
      {-5.1f, 15.8f, 1.1f, .84f, 8},   {-8.8f, 11.f, .95f, .57f, 5},
      {-3.9f, 8.4f, 1.6f, .55f, 9},    {-9.1f, 5.1f, .72f, .48f, 4},
      {-5.2f, 1.5f, 1.1f, .66f, 8},    {-10.3f, -3.9f, 1.35f, .41f, 6},
      {-6.6f, -7.f, .85f, .58f, 5},    {-13.7f, -10.6f, 1.5f, .7f, 7},
      {-12.2f, -18.5f, 1.7f, .68f, 7}, {-19.0f, -24.5f, 1.1f, .59f, 4},
      {-16.4f, -32.f, 1.3f, .64f, 7},  {-19.2f, -40.f, 1.7f, .66f, 8},
      {5.8f, 9.9f, .95f, .98f, 6},     {7.8f, -4.1f, 1.2f, 1.03f, 7},
      {8.9f, -15.f, 1.2f, .84f, 6},    {10.4f, -28.5f, 1.5f, .73f, 6}};
  uint32_t key = 71898;
  for (const Colony &c : drifts) {
    struct Mouth {
      float x, z, radius;
    };
    std::vector<Mouth> mouths;
    auto place = [&](float x, float z, float size, float angle, float maturity,
                     uint32_t key) {
      float y = outcrop_terrain::meadowGround(x, z);
      if (y < outcrop_terrain::seaLevel + .15f)
        return false;
      float reach = size * (.19f + .15f * maturity);
      Mouth next{x + reach * std::cos(angle), z + reach * std::sin(angle),
                 size * (.23f + .16f * maturity)};
      for (const auto &other : mouths) {
        float dx = next.x - other.x, dz = next.z - other.z,
              gap = next.radius + other.radius;
        if (dx * dx + dz * dz < gap * gap)
          return false;
      }
      mouths.push_back(next);
      windCup(out, {x, y - .025f, z}, size, angle, maturity, key);
      if (maturity > .49f)
        outcrop_terrain::sedgeWrack(out, x, z, size, key + 71u);
      return true;
    };
    for (int i = 0; i < c.members; ++i) {
      uint32_t k = outcrop_terrain::hash(++key);
      float age = random01(k + 2), size = c.size * (.43f + .67f * age);
      float direction = .5f + 2.7f * (random01(k + 3) - .5f);
      for (int attempt = 0; attempt < 8; ++attempt) {
        uint32_t candidate = k + uint32_t(attempt) * 41u;
        float a = tau * random01(candidate),
              radius = c.span * std::sqrt(random01(candidate + 1));
        float x = c.x + radius * .81f * std::cos(a),
              z = c.z + radius * std::sin(a);
        if (!place(x, z, size, direction, age, k + 5))
          continue;
        if (age > .72f) {
          float ox = x + .50f * size * std::cos(a),
                oz = z + .50f * size * std::sin(a);
          place(ox, oz, size * .52f, a, age * .5f, k + 91);
        }
        break;
      }
    }
  }
}

// Sweep a living stipe along its centerline. Its flattened cross-section turns
// continuously with the plane of the coil. U=.5 follows the exposed rib.
template <size_t N>
inline void fernStipe(Buffer &out, const std::array<V3, N> &path,
                      const std::array<float, N> &width,
                      const std::array<float, N> &depth, V3 side, uint32_t seed,
                      bool oldStem = false, float lastV = 1.f) {
  constexpr int sides = 7;
  std::array<Vertex, sides + 1> previous{}, current{};
  float phase = .18f * random01(seed);
  for (size_t i = 0; i < N; ++i) {
    V3 tangent = unit(path[std::min(i + 1, N - 1)] - path[i ? i - 1 : 0]);
    V3 horizontal = unit(side - tangent * dot(side, tangent));
    V3 outer = unit(cross(horizontal, tangent));
    for (int j = 0; j <= sides; ++j) {
      float a = tau * float(j) / sides + phase, c = std::cos(a),
            s = std::sin(a);
      V3 p = path[i] + horizontal * (width[i] * c) + outer * (depth[i] * s);
      V3 normal = unit(horizontal * (depth[i] * c) + outer * (width[i] * s));
      float v = lastV * float(i) / (N - 1);
      // Match the square-law flex of the lamina at the attachment.
      float motion = v * (oldStem ? .381f : .823f);
      current[j] = {p, normal, float(j) / sides, v, (oldStem ? 62.f : 60.f) + .25f * motion};
    }
    if (i)
      for (int j = 0; j < sides; ++j)
        quad(out, previous[j], current[j], current[j + 1], previous[j + 1]);
    previous = current;
  }
  Vertex tip{path.back(), unit(path[N - 1] - path[N - 2]), .5f, lastV,
             (oldStem ? 62.f : 60.f) + .25f * lastV * (oldStem ? .381f : .823f)};
  for (int j = 0; j < sides; ++j)
    out.insert(out.end(), {previous[j + 1], previous[j], tip});
}

inline void fernBlade(Buffer &out, V3 foot, V3 heading, float span, float width,
                      float arch, float sag, float swing, float lobes,
                      uint32_t seed, bool dry, bool juvenile = false, float pinnaInsertion = -1.f) {
  constexpr int points = 5;
  constexpr float across[points] = {-1.f, -.57f, 0, .57f, 1.f};
  bool full = lobes > 3.f;
  bool divided = pinnaInsertion >= 0.f;
  int rows = full ? (span > 1.5f ? 48 : 32) : (divided ? 12 : 8);
  V3 f = unit({heading.x, 0, heading.z}), side{-f.z, 0, f.x};
  float phase = tau * random01(seed),
        curl = (random01(seed + 1) - .5f) * (dry ? 1.8f : 1.06f);
  // A small number of unrelated margin injuries leaves uninterrupted arcs of
  // lamina. Neither edge repeats the same spacing or mirrors its partner.
  struct Tear {
    float where, span, depth;
  };
  std::array<std::array<Tear, 3>, 2> tears;
  for (size_t hand = 0; hand < 2; ++hand)
    for (size_t i = 0; i < 3; ++i) {
      uint32_t k = outcrop_terrain::hash(seed + 137 * hand + 37 * i);
      tears[hand][i] = {.26f + .63f * random01(k + 1),
                        .022f + .059f * random01(k + 2),
                        (full ? .17f : .04f) * (dry ? 1.7f : 1.f) *
                            (.3f + 1.6f * random01(k + 3))};
    }
  auto midrib = [&](float q) {
    float shift =
        span * swing * q * q + span * .055f * std::sin(q * 3.8f + phase) * q;
    return foot + f * (span * (.71f * q + .29f * q * q)) + side * shift +
           V3{0, arch * std::sin(q * 2.02f) - sag * q * q, 0};
  };
  auto surface = [&](float q, float s) {
    float edge = std::abs(s), hand = s < 0 ? -1.f : 1.f;
    float bladeT = full ? std::clamp((q - .115f) / .885f, 0.f, 1.f) : q;
    float shape = std::pow(
        std::max(0.f, std::sin(3.14159f * std::pow(bladeT, .87f))), .79f);
    // A hart's-tongue blade opens in a broad shoulder above the petiole.
    // A hooked tip and rolling margins separate mature blades in silhouette.
    float shoulder = full ? .28f * std::exp(-std::pow((q - .23f) / .105f, 2.f)) : 0.f;
    shape += shoulder;
    // Sword fern pinnae carry an ear on the leading shoulder of the base.
    float ear = divided && s > 0.f ? .60f * std::exp(-std::pow((q - .18f) / .095f, 2.f)) : 0.f;
    shape += ear * edge;
    float pleat = std::sin((q * lobes - .4f * edge) * tau + phase + hand * .79f);
    float margin =
        1.f + (full ? .076f : .041f) * pleat + .065f * std::sin(q * (13.f + hand * 2.1f) + phase + hand * 1.7f) +
        .039f * std::sin(q * (6.4f + hand * .7f) - phase);
    for (const auto &tear : tears[s > 0]) {
      float d = (q - tear.where) / tear.span;
      margin -= tear.depth * std::exp(-d * d);
    }
    float w = width * (.035f + shape * .965f) * std::max(.36f, margin);
    float roll = curl * (q + .72f * q * q) + .33f * std::sin(q * 5.4f + phase);
    float offset = w * s,
          fold = w * (.27f * s * s - .14f * std::exp(-16.f * s * s) +
                      .13f * edge * edge * pleat);
    float ripple =
        .042f * w * edge * edge * std::sin(q * 18.f + phase + 3.f * s);
    return midrib(q) - f * (edge * (shoulder + .75f * ear) * width) +
           side * (offset * std::cos(roll) - fold * std::sin(roll)) +
           V3{0, offset * std::sin(roll) + fold * std::cos(roll) + ripple, 0};
  };
  std::array<Vertex, points> previous{}, current{};
  for (int i = 0; i <= rows; ++i) {
    float t = float(i) / rows;
    for (int j = 0; j < points; ++j) {
      float s = across[j];
      V3 dt = surface(std::min(t + .005f, 1.f), s) -
              surface(std::max(0.f, t - .005f), s);
      V3 ds = surface(t, s + .025f) - surface(t, s - .025f);
      float material = dry ? 13.f : juvenile ? 61.f : 12.f;
      float u = (s + 1.f) * .5f;
      if (divided) {
        // The pinna follows the rachis at its socket. Old pinnae keep their
        // ochre chart variant while still following the same parent motion.
        float motion = pinnaInsertion + (1.f - pinnaInsertion) * t * (dry ? .30f : .56f);
        material = 59.f + .25f * .823f * motion;
        if (dry) u += 2.f;
      }
      current[j] = {surface(t, s), unit(cross(unit(ds), unit(dt))), u, t, material};
    }
    if (i)
      for (int j = 0; j < points - 1; ++j)
        quad(out, previous[j], previous[j + 1], current[j + 1], current[j]);
    previous = current;
  }
  if (full) {
    std::array<V3, 7> stem;
    std::array<float, 7> w, d;
    for (size_t i = 0; i < stem.size(); ++i) {
      float t = float(i) / (stem.size() - 1);
      stem[i] = midrib(.33f * t) - V3{0, .007f * span * (1 - t), 0};
      w[i] = span * (.013f - .009f * t);
      d[i] = w[i] * .72f;
    }
    fernStipe(out, stem, w, d, side, seed, dry, .33f);
  }
}

// A crozier grows from a bent stipe into a diminishing spiral in one plane.
// The tangent at the end of the stipe matches the tangent of the outer turn.
// Older juvenile leaves open from their base while their tips remain rolled.
inline void crozier(Buffer &out, V3 foot, float direction, float scale,
                    float opening, uint32_t seed) {
  constexpr size_t stalk = 7, turns = 29, total = stalk + turns;
  std::array<V3, total> path;
  std::array<float, total> widths, depths;
  V3 f{std::cos(direction), 0, std::sin(direction)}, side{-f.z, 0, f.x},
      up{0, 1, 0};
  float tilt = .13f + 1.08f * opening;
  V3 sweep = f * std::cos(tilt) - up * std::sin(tilt);
  V3 crownUp = up * std::cos(tilt) + f * std::sin(tilt);
  float radius = scale * (.148f - .071f * opening);
  float angle = tau * (1.27f - .47f * opening), decay = .205f;
  V3 tangent = unit(crownUp + sweep * decay);
  V3 joint = foot + f * (scale * (.065f + .55f * opening)) +
             up * (scale * (.56f + .18f * opening)) +
             side * (scale * (random01(seed) - .5f) * .068f);
  V3 b = foot + up * (.33f * scale), c = joint - tangent * (.21f * scale);
  for (size_t i = 0; i < stalk; ++i) {
    float t = float(i) / stalk, s = 1.f - t;
    path[i] = foot * (s * s * s) + b * (3 * s * s * t) + c * (3 * s * t * t) +
              joint * (t * t * t);
    float w = scale * (.013f + .011f * t);
    widths[i] = w;
    depths[i] = w * .80f;
  }
  for (size_t i = 0; i < turns; ++i) {
    float t = float(i) / (turns - 1), a = t * angle;
    float r = radius * std::exp(-decay * a);
    size_t j = stalk + i;
    path[j] = joint + sweep * (radius - r * std::cos(a)) +
              crownUp * (r * std::sin(a));
    // The folds become smaller toward the center, leaving daylight between
    // turns.
    widths[j] = scale * (.007f + .034f * (1.f - t)) *
                std::max(.28f, 1.f - std::pow(t, 7.f));
    widths[j] = std::max(.00075f, widths[j]);
    depths[j] = std::min(widths[j] * .76f, r * .24f);
  }
  fernStipe(out, path, widths, depths, side, seed);
  // Cinnamon scales overlap the outer curve of the young crozier. Each is a
  // small folded blade whose base is inset slightly into the living stipe.
  for (size_t j = 2; j < stalk + 13; ++j) {
    V3 along = unit(path[j + 1] - path[j - 1]), outward = unit(cross(side, along));
    float a = tau * random01(seed + uint32_t(j) * 67);
    V3 radial = outward * std::cos(a) + side * std::sin(a);
    V3 flank = unit(cross(radial, along));
    V3 socket = path[j] + outward * (depths[j] * .82f * std::cos(a)) +
                side * (widths[j] * .82f * std::sin(a));
    float extent = scale * (.019f + .033f * random01(seed + uint32_t(j) * 13));
    V3 middle = socket + along * (.36f * extent) + radial * (.23f * extent);
    V3 spread = flank * (.19f * extent), tip = socket + (along + radial * .42f) * extent;
    float kind = 62.f + .25f * float(j) / (total - 1) * .823f;
    out.insert(out.end(), {{socket, radial, .5f, 0, kind},
                           {middle - spread, radial, 0, .35f, kind},
                           {tip, radial, .5f, 1, kind},
                           {tip, radial, .5f, 1, kind},
                           {middle + spread, radial, 1, .35f, kind},
                           {socket, radial, .5f, 0, kind}});
  }
  if (opening <= .09f)
    return;
  // The lamina unfolds on both sides of this same stipe. It flares at the
  // shoulder, contracts around the first turn, and disappears into the coil.
  constexpr size_t last = stalk + 6;
  std::array<Vertex, 5> previous{}, ring{};
  for (size_t j = 0; j <= last; ++j) {
    float t = float(j) / last,
          shell = std::pow(std::max(0.f, std::sin(3.14159f * t)), .85f);
    V3 along = unit(path[j + 1] - path[j ? j - 1 : 0]),
       face = unit(cross(side, along));
    float w = scale * (.003f + (.043f + .12f * opening) * shell) * opening;
    for (int i = 0; i < 5; ++i) {
      float s = (i - 2) * .5f;
      float fold = w * std::abs(s) * (.78f - .57f * opening);
      V3 p = path[j] + side * (s * w) + face * (depths[j] + fold);
      ring[i] = {p, unit(face - side * (s * .61f * (1.f - opening))),
                 .5f + .5f * s, float(j) / (total - 1), 61};
    }
    if (j)
      for (int i = 0; i < 4; ++i)
        quad(out, previous[i], previous[i + 1], ring[i + 1], ring[i]);
    previous = ring;
  }
}

inline void fernCrown(Buffer &out, V3 base, float span, float age,
                      uint32_t seed) {
  float phase = tau * random01(seed);
  if (age < .55f) {
    float opening = std::clamp((age - .18f) / .37f, 0.f, 1.f);
    int shoots = age < .20f ? 2 : 3;
    for (int i = 0; i < shoots; ++i) {
      uint32_t k = outcrop_terrain::hash(seed + 181 * i);
      float a = phase + i * 2.39996f + .37f * (random01(k) - .5f);
      crozier(out, base, a, span * (.64f + .33f * random01(k + 1)),
              std::clamp(opening + .21f * (random01(k + 2) - .5f), 0.f, 1.f),
              k);
    }
    if (age < .31f)
      return;
  }
  bool juvenile = age < .55f;
  int count = juvenile ? 1 + int(age > .42f) : 5 + int(4 * random01(seed + 51));
  float slope = (random01(seed + 2) - .5f) * .76f;
  for (int i = 0; i < count; ++i) {
    uint32_t k = outcrop_terrain::hash(seed + 43 * i + 7);
    float a = phase + i * 2.39996f + .89f * (random01(k) - .5f);
    float len =
        span * (.61f + .47f * random01(k + 1)) * (juvenile ? .64f : 1.f);
    float maturity = .22f + .76f * random01(k + 8);
    bool dry = age > .72f && (i + int(seed % 4)) % 6 == 0;
    float arch = len * (.48f + .61f * (1 - maturity) + .34f * (1 - age));
    float sag = len * (.27f + .43f * maturity + slope * .13f);
    if (dry) {
      arch *= .65f;
      sag *= 1.15f;
    }
    float ground =
        height(base.x + len * std::cos(a), base.z + len * std::sin(a));
    sag = std::min(sag, base.y + arch * .9008f - ground - .040f);
    fernBlade(out, base, {std::cos(a), 0, std::sin(a)}, len,
              len * (.095f + .071f * random01(k + 4)) * (juvenile ? .74f : 1.f),
              arch, sag, .43f * (random01(k + 5) - .5f),
              5.f + 5.f * random01(k + 6), k, dry, juvenile);
  }
  if (!juvenile && random01(seed + 131) < .45f)
    crozier(out, base, phase + .5f, span * (.35f + .16f * random01(seed + 142)),
            .38f, seed + 162);
}

// A compound fern has discrete paired pinnae. Missing and brown pinnae are
// biased towards the base, which persists longest on old fronds.
inline void dividedCrown(Buffer &out, V3 base, float span, uint32_t seed) {
  for (int j = 0; j < 6; ++j) {
    uint32_t k = outcrop_terrain::hash(seed + 57 * j);
    float a = random01(seed) * tau + j * 2.39996f + .55f * (random01(k) - .5f);
    V3 rad{std::cos(a), 0, std::sin(a)}, side{-rad.z, 0, rad.x};
    float len = span * (.66f + .47f * random01(k + 1)),
          bend = .24f * (random01(k + 2) - .5f);
    auto rib = [&](float t) {
      return base + rad * (len * t) + side * (len * bend * t * t) +
             V3{0, len * (.65f * std::sin(t * 2.06f) - .43f * t * t), 0};
    };
    std::array<V3, 5> axis = {rib(0.f), rib(.25f), rib(.50f), rib(.75f),
                              rib(1.f)};
    std::array<float, 5> r = {.017f * len, .014f * len, .011f * len,
                              .006f * len, .001f * len};
    fernStipe(out, axis, r, r, side, k);
    for (int i = 1; i < 12; ++i)
      for (int hand : {-1, 1}) {
        uint32_t q = outcrop_terrain::hash(k + 43 * i + 17 * (hand + 1));
        if (random01(q) < .09f)
          continue;
        float t = (i + .21f * hand) / 12.f;
        float w = len * (.25f + .087f * random01(q + 1)) *
                  std::pow(std::sin(3.14159f * t), .65f);
        V3 along = rad * (.42f + .33f * t) + side * float(hand);
        fernBlade(out, rib(t), along, w, w * (.16f + .065f * random01(q + 2)),
                  w * (.04f + .18f * random01(q + 3)), w * (.18f + .34f * t),
                  .30f * (random01(q + 4) - .5f), 1.6f, q,
                  random01(q + 5) < .17f * (1 - t), false, t);
      }
  }
}

// The duff feathers into the existing meadow by dipping the irregular rim
// beneath the heightfield. The interior follows the local slope.
inline void duff(Buffer &out, float x, float z, float rx, float rz,
                 uint32_t seed) {
  constexpr int n = 29;
  std::array<Vertex, n> previous{}, current{};
  V3 c{x, height(x, z) + .047f, z};
  Vertex center{c, {0, 1, 0}, 1, 0, 14};
  for (int ring = 1; ring <= 8; ++ring) {
    float r = ring / 8.f;
    for (int j = 0; j < n; ++j) {
      float a = tau * j / n;
      float wav = .87f + .10f * std::cos(3 * a + seed) +
                  .075f * std::sin(7 * a + seed * .043f) +
                  .05f * random01(seed + j);
      float px = x + rx * r * wav * std::cos(a),
            pz = z + rz * r * wav * std::sin(a);
      float y = height(px, pz) + .044f +
                .016f * outcrop_terrain::noise(px * 2, pz * 2) -
                .17f * std::pow(r, 9.f);
      V3 nrm = unit({height(px - .12f, pz) - height(px + .12f, pz), .24f,
                     height(px, pz - .12f) - height(px, pz + .12f)});
      // U carries the feathering mask. The litter texture is world-mapped
      // so its physical scale stays constant from patch to patch.
      float coverage = outcrop_terrain::smooth((1.f - r) / .45f);
      current[j] = {{px, y, pz}, nrm, coverage, 0, 14};
    }
    for (int j = 0; j < n; ++j) {
      int next = (j + 1) % n;
      if (ring == 1)
        out.insert(out.end(), {center, current[next], current[j]});
      else
        quad(out, previous[j], previous[next], current[next], current[j]);
    }
    previous = current;
  }
}

inline void nurseLog(Buffer &out) {
  constexpr int rings = 22, sides = 19;
  std::array<std::array<Vertex, sides + 1>, rings> bark;
  auto center = [](float t) {
    float x = 6.0f + 6.65f * t,
          z = 1.95f - .42f * t - 1.1f * std::sin(3.14159f * t);
    // Both ends bed into the ground. The crooked middle bridges the root
    // hollow.
    return V3{x, height(x, z) + .30f + .23f * std::sin(3.14159f * t), z};
  };
  auto surface = [&](float t, float ang) {
    float rad =
        (.31f + .25f * (1.f - t)) * (1 + .10f * std::sin(5 * ang + .67f * t) +
                                     .085f * std::cos(3 * ang + 2.5f * t));
    rad *= 1 - .32f * std::exp(-std::pow((t - .76f) / .091f, 2.f)) * .5f *
                   (1 + std::cos(ang - .55f));
    V3 p = center(t) + V3{0, rad * std::cos(ang), rad * std::sin(ang)};
    float torn = (t < .5f ? -.13f : .26f) * std::pow(std::abs(2 * t - 1), 10.f);
    p.x += torn * (.36f + .64f * std::sin(7.f * ang + 1.2f));
    return p;
  };
  for (int i = 0; i < rings; ++i)
    for (int j = 0; j <= sides; ++j) {
      float t = float(i) / (rings - 1), a = tau * j / sides;
      V3 dt = surface(std::min(t + .002f, 1.f), a) -
              surface(std::max(0.f, t - .002f), a);
      V3 da = surface(t, a + .01f) - surface(t, a - .01f);
      bark[i][j] = {surface(t, a), unit(cross(da, dt)), j * 2.2f / sides,
                    t * 3.30f, 6};
    }
  for (int i = 1; i < rings; ++i)
    for (int j = 0; j < sides; ++j)
      quad(out, bark[i - 1][j], bark[i - 1][j + 1], bark[i][j + 1], bark[i][j]);
  for (int i : {0, rings - 1}) {
    float t = float(i) / (rings - 1);
    V3 axis{(i == 0 ? -1.f : 1.f), 0, 0}, p = center(t) - axis * .13f;
    for (int j = 0; j < sides; ++j) {
      auto a = bark[i][j], b = bark[i][j + 1];
      a.normal = b.normal = axis;
      a.kind = b.kind = 7;
      a.u = a.pos.z - p.z;
      a.v = a.pos.y - p.y;
      b.u = b.pos.z - p.z;
      b.v = b.pos.y - p.y;
      // Center rot leaves an uneven hollow in the broken face. Farther inside,
      // the heartwood is still intact.
      auto lip = [&](Vertex v) {
        float q = .58f + .13f * std::sin(8.f * v.u + 7.f * v.v);
        v.pos = p + (v.pos - p) * q - axis * .04f;
        return v;
      };
      auto c = lip(a), d = lip(b);
      if (i == 0) {
        std::swap(a, b);
        std::swap(c, d);
      }
      quad(out, a, b, d, c);
      V3 middle = p - axis * .43f;
      Vertex deepA{middle + (c.pos - p) * .70f, unit(p - c.pos), c.u, c.v, 6};
      Vertex deepB{middle + (d.pos - p) * .70f, unit(p - d.pos), d.u, d.v, 6};
      c.normal = deepA.normal;
      d.normal = deepB.normal;
      c.kind = d.kind = 6;
      quad(out, c, d, deepB, deepA);
      Vertex mid{middle - axis * .03f, axis, 0, 0, 7};
      deepA.kind = deepB.kind = 7;
      out.insert(out.end(), {deepA, deepB, mid});
    }
  }
  for (float t : {.13f, .27f, .37f, .55f, .77f, .88f}) {
    V3 top = surface(t, .18f * std::sin(15.f * t));
    const uint32_t seed = 617u + uint32_t(1500 * t);
    const float age = .10f + .43f * random01(seed + 1);
    fernCrown(out, top, .56f + .53f * age, age, seed);
  }
  // A divided fern occupies the older, split section of the nurse log. The
  // youngest entire fronds still emerge from adjacent damp bark pockets.
  dividedCrown(out, surface(.44f, -.29f), 1.06f, 70373u);
  dividedCrown(out, surface(.69f, .42f), .51f, 4919u);
  // A broken side bough and several irregular splinters break its outline.
  auto p = surface(.31f, -.64f);
  limb(out,
       std::array<V3, 4>{p, p + V3{.13f, .19f, -.13f},
                         p + V3{.26f, .36f, -.29f}, p + V3{.37f, .42f, -.34f}},
       std::array<float, 4>{.15f, .13f, .077f, .034f}, .7f, 8);
}

inline bool patchInterior(float x, float z) {
  // The entrance below the old giant stays open at eye level.
  return x > 7.0f && x < 18.5f && z > -10.f && z < 5.2f;
}

inline void grovePatch(Buffer &out) {
  duff(out, 12.4f, -1.6f, 7.6f, 8.5f, 672);
  duff(out, 9.4f, 3.5f, 5.2f, 3.1f, 411);
  duff(out, 14.4f, -8.9f, 5.7f, 4.2f, 922);
  nurseLog(out);
  // Rhizomes spread out from sheltered crowns into the grass. A few older
  // plants survive at the ends of the runs; most new growth stays low.
  struct Rhizome {
    float x, z, reach, drift;
    int crowns;
  };
  constexpr Rhizome runners[] = {{7.1f, -4.8f, 4.1f, 1.3f, 6},
                                 {6.8f, -.7f, 4.6f, -1.2f, 7},
                                 {8.9f, 4.5f, 5.6f, 2.6f, 9},
                                 {9.8f, 5.3f, 4.2f, 3.1f, 7},
                                 {10.9f, 7.8f, 3.1f, -.9f, 5}};
  uint32_t rootSeed = 4187;
  for (const auto &run : runners) {
    rootSeed = outcrop_terrain::hash(rootSeed);
    for (int i = 0; i < run.crowns; ++i) {
      const uint32_t seed = outcrop_terrain::hash(rootSeed + i);
      float t = (i + random01(seed) * .65f) / run.crowns;
      float x = run.x - t * run.reach + .77f * (random01(seed + 1) - .5f);
      float z = run.z + t * run.drift + 1.72f * (random01(seed + 2) - .5f);
      float age = std::clamp(
          .79f - .59f * t + .65f * (random01(seed + 3) - .5f), .08f, .94f);
      float span = (.52f + 1.42f * age) * (.81f + .45f * random01(seed + 4));
      fernCrown(out, {x, height(x, z) - .025f, z}, span, age, seed);
    }
  }
  struct Stand {
    float x, z, h, span, age;
  };
  // Taller outer fronds overhang the downed timber. Ferns on either side
  // leave a slot from (11, 1) toward (14,-7) into the shadow of the buttress.
  const Stand stands[] = {
      {6.4f, -.55f, .33f, 2.52f, .79f},   {7.2f, -2.9f, .74f, 2.47f, .90f},
      {8.3f, -3.9f, .50f, 1.95f, .68f},   {8.65f, -1.65f, 1.48f, 2.70f, .81f},
      {9.1f, -.6f, .18f, 1.30f, .43f},    {10, -5.4f, .88f, 2.25f, .54f},
      {9.8f, -7.5f, .45f, 1.75f, .91f},   {12.7f, -8.4f, .41f, 1.63f, .48f},
      {14.1f, 2.0f, 1.38f, 2.75f, .87f},  {15.2f, 2.9f, .34f, 1.82f, .85f},
      {13.05f, .5f, .61f, 1.62f, .78f},   {16.7f, -3.3f, .98f, 2.57f, .73f},
      {16.0f, -5.8f, .48f, 1.88f, .45f},  {13.8f, 3.2f, .18f, .94f, .31f},
      {7.8f, 2.73f, .14f, .75f, .25f},    {11.45f, 2.52f, .19f, .63f, .28f},
      {8.15f, 4.25f, 1.43f, 2.15f, .83f}, {9.7f, 4.9f, 2.66f, 3.24f, .92f},
      {8.95f, 4.75f, .43f, 1.75f, .56f},  {8.6f, 3.9f, .68f, 1.73f, .66f}};
  uint32_t k = 87;
  for (auto f : stands) {
    k = outcrop_terrain::hash(k + 37);
    V3 foot{f.x, height(f.x, f.z) - .04f, f.z};
    V3 crown = f.h > .22f ? foot + V3{f.h * .23f, f.h, -f.h * .16f} : foot;
    if (f.h > .22f)
      limb(
          out,
          std::array<V3, 4>{foot, foot + V3{.02f, f.h * .47f, -.02f},
                            crown - V3{.06f, .19f, 0}, crown},
          std::array<float, 4>{.15f * f.h, .11f * f.h, .08f * f.h, .062f * f.h},
          random01(k) * 2, 9);
    if (f.h > 1.1f) {
      // Older fronds persist as a short hanging skirt below the crown.
      for (int j = 0; j < 5; ++j) {
        float a = tau * random01(k + 94) + j * 2.39f;
        float drop = f.h * (.32f + .40f * random01(k + j + 381));
        fernBlade(out, crown - V3{0, .12f, 0}, {std::cos(a), 0, std::sin(a)},
                  f.h * .24f, drop * .09f, drop * .10f, drop, .13f, 2.3f,
                  k + 71 * j, true);
      }
    }
    fernCrown(out, crown, f.span, f.age, k);
  }
  for (int j = 0; j < 12; ++j) {
    uint32_t q = outcrop_terrain::hash(21311 + j * 314);
    float x = 6.2f + 8.6f * random01(q), z = -6.5f + 9.6f * random01(q + 1);
    if (std::abs(x - (11.f - .42f * z)) < 1.2f)
      continue;
    dividedCrown(out, {x, height(x, z) + .06f, z},
                 .42f + 1.28f * random01(q + 2), q);
  }
  for (int j = 0; j < 160; ++j) {
    uint32_t q = outcrop_terrain::hash(81053 + j * 731);
    float x = 6.4f + 10.1f * random01(q), z = -8.4f + 12.8f * random01(q + 1);
    float a = tau * random01(q + 2), len = .08f + .28f * random01(q + 3);
    V3 dir{std::cos(a), 0, std::sin(a)};
    float dy = height(x + len * dir.x, z + len * dir.z) - height(x, z);
    fernBlade(out, {x, height(x, z) + .066f, z}, dir, len, len * .21f,
              len * .17f, len * .07f - dy, .26f * (random01(q + 6) - .5f), 1.4f,
              q, true);
  }
}

inline void generate(Buffer &out) {
  grovePatch(out);
  nativeCupDrifts(out);
  // Deliberately place the first giants to leave a walkable corridor from
  // the clearing all the way to the shore, with only roots reaching into it.
  struct Landmark {
    float x, z, r, h;
    bool broken;
  };
  const Landmark giants[] = {
      {14, -2, 2.05f, 36, false},   {13, -17, 2.7f, 43, false},
      {19, -31, 2.32f, 38, false},  {18.5f, -47, 2.80f, 42, false},
      {23, -67, 2.14f, 31, false},  {26, -84, 1.87f, 28, false},
      {11, -7, 1.0f, 2.65f, true},  {13.8f, -26, 1.44f, 4.75f, true},
      {21, -40, 1.77f, 5.7f, true}, {10, 12, 1.22f, 3.5f, true}};
  uint32_t id = 765;
  for (auto g : giants)
    makeTree(out, g.x, g.z, g.r, g.h, g.broken, id += 73, true);
  for (int i = 0; i < 83; ++i) {
    uint32_t k = outcrop_terrain::hash(522u + i * 471u);
    float z = 19.f - 140.f * random01(k), depth = 4.f + 34.f * random01(k + 1);
    float x = forestEdge(z) + depth;
    float r = .51f + 1.14f * random01(k + 2);
    bool broken = random01(k + 4) < .10f;
    makeTree(out, x, z, r,
             r * (broken ? 2.2f + 2.3f * random01(k + 6)
                         : 13.f + 6.f * random01(k + 3)),
             broken, k, false);
  }
  struct FernStand {
    float x, z, h, span;
  };
  const FernStand stands[] = {
      {12.1f, 8.2f, 1.8f, 1.7f},   {13.8f, 16.4f, 2.9f, 2.7f},
      {8.8f, -.6f, 2.3f, 2.1f},    {11.7f, 2.4f, 2.6f, 2.7f},
      {8.9f, -10.4f, 1.65f, 2.2f}, {13.6f, 9.9f, 3.4f, 3.8f},
      {14.5f, -18.7f, 3.3f, 3.5f}, {14, -23.5f, 1.7f, 3.0f},
      {16, -39.7f, 2.9f, 3.7f},    {18.7f, -46.4f, 2.3f, 2.4f},
      {23.6f, -6, 6.2f, 4.3f}};
  for (auto f : stands) {
    id += 57;
    if (!patchInterior(f.x, f.z))
      treeFern(out, f.x, f.z, f.h, f.span, id);
  }
  for (int i = 0; i < 24; ++i) {
    uint32_t k = outcrop_terrain::hash(i * 12329u + 312u);
    float z = 17.f - 80.f * random01(k),
          x = forestEdge(z) + 2.f + 9.f * random01(k + 1);
    if (patchInterior(x, z))
      continue;
    treeFern(out, x, z, 1.2f + 4.5f * random01(k + 2),
             1.4f + 2.6f * random01(k + 3), k);
  }
  // Layered talus creates ledges for the forest margin and fern clumps.
  for (int i = 0; i < 125; ++i) {
    uint32_t k = outcrop_terrain::hash(i * 69u + 101u);
    float z = 12.f - 88.f * random01(k);
    float x = forestEdge(z) - 1.4f + 7.5f * random01(k + 1);
    outcrop_terrain::addBoulder(
        out, x, z, .3f + 1.6f * std::pow(random01(k + 2), 1.4f), k);
  }
  for (int i = 0; i < 330; ++i) {
    uint32_t k = outcrop_terrain::hash(981u + i * 811u);
    float z = 16.f - 109.f * random01(k);
    float x = forestEdge(z) - 2.8f + 19.f * random01(k + 1);
    float scale = .35f + 1.8f * std::pow(random01(k + 2), 1.8f);
    if (patchInterior(x, z))
      continue;
    V3 crown{x, height(x, z) + .02f, z};
    int fans = 5 + int(random01(k + 3) * 3);
    for (int j = 0; j < fans; ++j) {
      float angle = 6.28318f * random01(k + 6) + j * 2.39996f;
      float len = scale * (.68f + .55f * random01(k + j + 11));
      frond(out, crown, angle, len, len * (.57f + .40f * random01(k + j + 21)),
            len * .48f, scale > 1.f ? 9 : 6, .19f, random01(k + j + 31) * 3);
    }
  }
}
} // namespace outcrop_forest
inline void appendForest(std::vector<Vertex> &mesh) {
  outcrop_forest::generate(mesh);
}
