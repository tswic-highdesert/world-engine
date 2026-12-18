#pragma once
#include "planet_geography.hpp"

namespace planet {
// The monsoon cuts across an oblique sheet of resistant volcanic rock.
// Two water-cut windows leave a thick central pier. Store upper and lower
// contacts so the same bed can support landings and allow flight beneath it.
class TideGate {
  static constexpr int nx = 320, nz = 144;
  static constexpr float step = 12.f;
  const V3 radial = jungleRegion();
  const V3 east = unit(cross({0, 0, 1}, radial));
  const V3 north = cross(radial, east);
  std::vector<std::array<float, 2>> contacts;

public:
  const V3 along = east * .96f + north * .28f;
  const V3 across = north * .96f - east * .28f;
  const V3 origin = east * 2550.f + north * 5760.f;
  static constexpr float halfX = nx * step / 2, halfZ = nz * step / 2;
  static constexpr std::array<float, 6> fault{88.f, .0021f, .5f,
                                              45.f, .0047f, -.085f};
  static float faultLine(float x) {
    return fault[0] * std::sin(x * fault[1] + fault[2]) +
           fault[3] * std::sin(x * fault[4]) + fault[5] * x;
  }
  V3 direction(float x, float z) const {
    V3 planar = origin + along * x + across * z;
    return radial * std::sqrt(std::max(0.f, 1.f - dot(planar, planar) /
                                                      (radius * radius))) +
           planar * (1.f / radius);
  }
  TideGate(const geology::Noise &noise) : contacts((nx + 1) * (nz + 1), {1, 0}) {
    if (!world.heroCoast) return;
    for (int j = 0; j <= nz; ++j)
      for (int i = 0; i <= nx; ++i) {
        float x = i * step - halfX, z = j * step - halfZ;
        auto field = [&](float sx, float sz, float seed) {
          return noise.sample({x * sx + 12.3f, z * sz + 31.4f, seed}) - .5f;
        };
        float fault = faultLine(x);
        float fold = z - fault + 32 * field(.005f, .0025f, 5);
        float joint = field(.0085f, .0018f, 17),
              bedding = field(.021f, .009f, 31);
        // The exposed blocks break along two intersecting joint sets. Their
        // diagonals interrupt the crest and leave facets on the soffit.
        float split = field(.0041f, .0063f, 23);
        float fracture =
            std::abs(field(.011f, .0065f, 9) + .28f * field(.025f, .014f, 18));
        float shelf = geology::ease(-.18f, .02f, split) - .4f;
        float block = geology::ease(.07f, .26f, fracture) - .5f;
        fold += 46 * shelf + 18 * block;
        float foot = std::abs(fold) /
                     (360 + 95 * std::sin(x * .003f + .1f) + 95 * joint);
        float length = 1 - geology::ease(1220, 1860, std::abs(x + 35 * joint));
        // Successive dike intrusions make the crest lean and split into fins.
        float blade = std::exp(-std::pow(std::abs(fold - 40) / 141.f, 1.29f));
        float tall = 150 + 368 * std::exp(-std::pow((x - 525) / 278.f, 2.f)) +
                     117 * std::exp(-std::pow((x + 870) / 150.f, 2.f));
        float shoulder = 1 - geology::ease(.30f, .97f, foot + joint * .09f);
        float body = 1 - geology::ease(.37f, 1.66f, foot);
        float top =
            -164 +
            length * (body * (292 + 58 * joint) +
                      shoulder * (258 + 61 * joint + 30 * bedding) +
                      blade * (tall + 98 * joint + 47 * bedding + 105 * shelf) +
                      body * (39 * block + 16 * bedding));
        // The two sides of each opening retreated at different rates. Shear and
        // stepped fracture planes carry the erosion through the entire sheet.
        auto window = [&](float center, float width, float height, float tilt) {
          float t = (x - center + tilt * fold + 65 * joint + 31 * bedding +
                     58 * shelf) /
                    width;
          return height * std::pow(std::max(0.f, 1 - t * t), .61f);
        };
        float opening = std::max(window(-300, 786, 431, .34f),
                                 window(910, 316, 285, -.23f));
        float underside = -105 + opening + .070f * std::abs(fold) + 49 * joint +
                          24 * bedding + 57 * shelf + 58 * block;
        // Broad slump aprons at the exposed feet settle into the alluvium.
        float talus = std::max(0.f, 1 - std::abs(fold) / (780 + 130 * split)) *
                      length * (100 + 45 * split) *
                      (1 - geology::ease(35, 220, opening));
        top = std::max(top, -48 + talus);
        contacts[j * (nx + 1) + i] = {underside, top};
      }
  }
  std::array<float, 2> interval(float x, float z) const {
    float u = (x + halfX) / step, v = (z + halfZ) / step;
    if (u < 0 || u >= nx || v < 0 || v >= nz)
      return {1, 0};
    int i = int(u), j = int(v);
    const auto *a = contacts.data() + j * (nx + 1) + i;
    u -= i;
    v -= j;
    std::array<float, 2> value;
    for (int k = 0; k < 2; ++k)
      value[k] =
          u + v <= 1
              ? a[0][k] + u * (a[1][k] - a[0][k]) + v * (a[nx + 1][k] - a[0][k])
              : a[nx + 2][k] + (1 - u) * (a[nx + 1][k] - a[nx + 2][k]) +
                    (1 - v) * (a[1][k] - a[nx + 2][k]);
    return value;
  }
  std::array<float, 2> intervalAt(V3 d) const {
    if (dot(d, radial) < .9998f)
      return {1, 0};
    V3 p = d * radius - origin;
    return interval(dot(p, along), dot(p, across));
  }
  bool clear(V3 d, double h) const {
    auto bed = intervalAt(d);
    return bed[0] >= bed[1] || h < bed[0] - eyeClearance ||
           h >= bed[1] + eyeClearance - .01;
  }
  static constexpr int width() { return nx + 1; }
  static constexpr int height() { return nz + 1; }
  static constexpr float spacing() { return step; }
  const auto &grid() const { return contacts; }
};
} // namespace planet
