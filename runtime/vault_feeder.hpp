#pragma once
#include "forest.hpp"

// A small canopy pollinator pauses at a pendant flower. Local +X points from
// the thorax toward the flower. Both pairs of wing fans hinge at the thorax.
namespace vault_feeder {
using outcrop_forest::Buffer;
using outcrop_forest::quad;
using outcrop_forest::tau;
inline V3 pivot(V3 lip) { return lip + V3{-.48f, -.22f, 0}; }

template <size_t N>
inline void tube(Buffer &out, V3 origin, const std::array<V3, N> &path,
                 const std::array<float, N> &radii, float flatten,
                 int material) {
  constexpr int sides = 12;
  std::array<Vertex, sides> last{}, row{};
  for (size_t i = 0; i < N; ++i) {
    V3 axis = unit(path[std::min(i + 1, N - 1)] - path[i ? i - 1 : 0]);
    V3 up = unit(cross({0, 0, 1}, axis)), side = unit(cross(axis, up));
    for (int j = 0; j < sides; ++j) {
      float a = tau * j / sides;
      V3 radial = up * std::cos(a) + side * (std::sin(a) * flatten);
      V3 n = unit(up * std::cos(a) + side * (std::sin(a) / flatten));
      row[j] = {origin + path[i] + radial * radii[i], n, float(j) / sides,
                float(i) / (N - 1), float(material)};
    }
    if (i)
      for (int j = 0; j < sides; ++j) {
        int k = (j + 1) % sides;
        quad(out, last[j], last[k], row[k], row[j]);
      }
    last = row;
  }
}

inline void wing(Buffer &out, V3 origin, float hand, bool hind) {
  // Each fan has a stiff leading spar and five tapering fingers. The
  // membrane sags between the spars and scallops along the trailing edge.
  constexpr int rows = 14, fingers = 5, columns = fingers * 4 + 1;
  std::array<Vertex, columns> previous{}, current{};
  auto surface = [&](float v, float u) {
    float rib = u * fingers;
    float scallop = std::pow(std::sin(rib * 3.14159265f), 2.f);
    float rounded =
        .42f + .58f * std::pow(std::max(0.f, std::sin(u * 3.14159265f)), .53f);
    float edge = rounded * (1.f - .14f * scallop * std::pow(v, 3.f));
    float span = (hind ? .72f : .96f) * v * edge;
    // The two fans open at different angles around the body. Their profile
    // stays distinct as the insect banks toward the bell.
    float sweep = hind ? .99f + .30f * u : .38f + .61f * u;
    float x = (hind ? -.10f : 0.f) - span * sweep + .065f * std::sin(v * 3.14f);
    float y = span * (hind ? .12f - .54f * u : 1.03f - .48f * u) +
              .08f * std::sin(v * 3.14f);
    float z = hand * (.042f + span * (hind ? .67f : .51f)) + .05f * u * v;
    y += span * hand * (hind ? .14f : .24f);
    return origin + V3{x, y, z};
  };
  for (int j = 0; j <= rows; ++j) {
    float v = .009f + .991f * j / rows;
    for (int i = 0; i < columns; ++i) {
      float u = float(i) / (columns - 1);
      V3 du = surface(v, u + .001f) - surface(v, u - .001f);
      V3 dv = surface(v + .001f, u) - surface(v - .001f, u);
      V3 n = unit(cross(du, dv)) * hand;
      current[i] = {surface(v, u), n, u, v, 26};
    }
    if (j)
      for (int i = 0; i + 1 < columns; ++i)
        quad(out, previous[i], previous[i + 1], current[i + 1], current[i]);
    previous = current;
  }
  for (int i = 0; i <= fingers; ++i) {
    std::array<V3, 9> spine;
    std::array<float, 9> width;
    for (int j = 0; j < 9; ++j) {
      float t = j / 8.f;
      spine[j] = surface(t, float(i) / fingers) - origin;
      width[j] = (i == 0 ? .010f : .0055f) * (1.f - .9f * t);
    }
    tube(out, origin, spine, width, .84f, 28);
  }
}

inline void append(Buffer &out, V3 lip) {
  V3 base = pivot(lip);
  tube(out, base,
       std::array<V3, 9>{{{-.29f, -.28f, 0},
                          {-.23f, -.21f, 0},
                          {-.17f, -.14f, 0},
                          {-.11f, -.08f, 0},
                          {-.04f, -.024f, 0},
                          {.04f, .026f, 0},
                          {.12f, .075f, 0},
                          {.19f, .10f, 0},
                          {.23f, .107f, 0}}},
       std::array<float, 9>{.019f, .042f, .061f, .084f, .092f, .082f, .067f,
                            .048f, .017f},
       .90f, 25);
  // The prehensile tail curls forward underneath the suspended abdomen.
  tube(out, base,
       std::array<V3, 9>{{{-.245f, -.23f, 0},
                          {-.30f, -.30f, .012f},
                          {-.29f, -.37f, .018f},
                          {-.24f, -.42f, .021f},
                          {-.17f, -.425f, .022f},
                          {-.115f, -.39f, .024f},
                          {-.096f, -.34f, .024f},
                          {-.11f, -.306f, .024f},
                          {-.14f, -.296f, .023f}}},
       std::array<float, 9>{.037f, .032f, .029f, .025f, .020f, .016f, .012f,
                            .008f, .002f},
       .86f, 25);
  tube(out, base,
       std::array<V3, 5>{{{.18f, .103f, 0},
                          {.257f, .122f, 0},
                          {.34f, .154f, 0},
                          {.422f, .198f, 0},
                          {.484f, .237f, 0}}},
       std::array<float, 5>{.022f, .014f, .009f, .006f, .002f}, .85f, 29);
  for (float hand : {-1.f, 1.f}) {
    wing(out, base, hand, false);
    wing(out, base, hand, true);
    V3 eye = {.137f, .091f, hand * .055f};
    tube(out, base + eye,
         std::array<V3, 3>{
             {{-.017f, 0, 0}, {0, 0, hand * .004f}, {.018f, 0, 0}}},
         std::array<float, 3>{.002f, .015f, .002f}, .62f, 27);
    tube(out, base,
         std::array<V3, 5>{{{.128f, .119f, hand * .031f},
                            {.166f, .168f, hand * .046f},
                            {.198f, .206f, hand * .059f},
                            {.244f, .223f, hand * .063f},
                            {.280f, .218f, hand * .065f}}},
         std::array<float, 5>{.007f, .005f, .004f, .003f, .001f}, 1.f, 29);
    for (int i = 0; i < 2; ++i) {
      float x = .06f - i * .09f;
      tube(out, base,
           std::array<V3, 4>{{{x, 0, hand * .05f},
                              {x + .05f, -.067f, hand * .085f},
                              {x + .018f, -.13f, hand * .09f},
                              {x + .052f, -.13f, hand * .087f}}},
           std::array<float, 4>{.009f, .006f, .0045f, .001f}, 1.f, 29);
    }
  }
}
} // namespace vault_feeder
