#pragma once
#include "planet_frame.hpp"
#include "outpost_changes.hpp"
#include "world_terrain.hpp"
#include <cstdint>
#include <future>
#include <string>

namespace planet {

// Project the faces of one cube onto the sphere. The same direction on a shared
// edge has the same sample, including the three-way junctions at the corners.
inline V3 cubeDirection(int face, float u, float v) {
  switch (face) {
  case 0:
    return unit({1, -v, -u});
  case 1:
    return unit({-1, -v, u});
  case 2:
    return unit({u, 1, v});
  case 3:
    return unit({u, -1, -v});
  case 4:
    return unit({u, -v, 1});
  default:
    return unit({-u, -v, -1});
  }
}
// Tile corners and centres are dyadic. Doubles carry them without rounding to
// the finest quadtree level, where a float direction is only good to 4 cm.
inline Axis cubeAxis(int face, double u, double v) {
  switch (face) {
  case 0:
    return normalized({1, -v, -u});
  case 1:
    return normalized({-1, -v, u});
  case 2:
    return normalized({u, 1, v});
  case 3:
    return normalized({u, -1, -v});
  case 4:
    return normalized({u, -v, 1});
  default:
    return normalized({-u, -v, -1});
  }
}
struct FacePoint {
  int face;
  float u, v;
};
inline FacePoint cubePoint(V3 d) {
  auto x = std::abs(d.x), y = std::abs(d.y), z = std::abs(d.z);
  if (x >= y && x >= z)
    return d.x > 0 ? FacePoint{0, -d.z / x, -d.y / x}
                   : FacePoint{1, d.z / x, -d.y / x};
  if (y >= z)
    return d.y > 0 ? FacePoint{2, d.x / y, d.z / y}
                   : FacePoint{3, d.x / y, -d.z / y};
  return d.z > 0 ? FacePoint{4, d.x / z, -d.y / z}
                 : FacePoint{5, -d.x / z, -d.y / z};
}
inline V3 jungleRegion() { return unit({.62f, .77f, -.12f}); }
// Surveyed low spot between the nurse log and the rosettes in the floor grove.
inline Axis junglePoolAxis() {
  Axis up = normalized(axis(jungleRegion()));
  Axis east = normalized(wedge({0, 0, 1}, up)), north = wedge(up, east);
  return normalized(up + (east * 268.4 + north * 4803.3) * (1. / radius));
}
inline V3 desertRegion() { return unit({-.70f, .56f, .43f}); }
inline V3 mountainRegion() { return unit({.18f, .70f, -.69f}); }

inline V3 windBearing(V3 c, float degrees) {
  V3 e = unit(cross({0, 0, 1}, c)), n = cross(c, e);
  float a = degrees * float(pi / 180);
  return n * std::cos(a) + e * std::sin(a);
}

namespace geology {
inline float ease(float lo, float hi, float value) {
  float x = std::clamp((value - lo) / (hi - lo), 0.f, 1.f);
  return x * x * (3 - 2 * x);
}
inline float mix(float a, float b, float t) { return a + (b - a) * t; }
inline uint32_t hash(uint32_t n) {
  n ^= n >> 16;
  n *= 0x7feb352du;
  n ^= n >> 15;
  n *= 0x846ca68bu;
  return n ^ (n >> 16);
}
// Tileable lattice noise lays out continents, climate belts and the Tide Gate.
// Every sample of it is taken tens of kilometres apart. Relief finer than the
// province atlas comes from the hashed simplex field further down.
struct Noise {
  static constexpr int side = 64;
  std::vector<unsigned char> texels;
  Noise() : texels(side * side * side) {
    for (unsigned i = 0; i < texels.size(); ++i)
      texels[i] = hash((i + 71927) ^ world.plateSeed) >> 24;
  }
  float sample(V3 p) const {
    int x = int(std::floor(p.x)), y = int(std::floor(p.y)),
        z = int(std::floor(p.z));
    V3 f = p - V3{float(x), float(y), float(z)};
    auto smooth = [](float t) { return t * t * (3 - 2 * t); };
    f = {smooth(f.x), smooth(f.y), smooth(f.z)};
    auto at = [&](int i, int j, int k) {
      return float(
          texels[(((z + k) & 63) * 64 + ((y + j) & 63)) * 64 + ((x + i) & 63)]);
    };
    return mix(mix(mix(at(0, 0, 0), at(1, 0, 0), f.x),
                   mix(at(0, 1, 0), at(1, 1, 0), f.x), f.y),
               mix(mix(at(0, 0, 1), at(1, 0, 1), f.x),
                   mix(at(0, 1, 1), at(1, 1, 1), f.x), f.y),
               f.z) /
           255.f;
  }
};
struct Plate {
  V3 center, across, along;
  float width, length;
  Plate(V3 axis, float w, float l, float tilt)
      : center(unit(axis)), width(w), length(l) {
    V3 e = unit(cross({0, 0, 1}, center)), n = cross(center, e);
    across = e * std::cos(tilt) + n * std::sin(tilt);
    along = cross(center, across);
  }
  float rim(V3 d) const {
    float u = dot(d, across) / width, v = dot(d, along) / length;
    float back = (1 - dot(d, center)) * 1.75f;
    return 1 - u * u - v * v - back * back;
  }
};
struct Sample {
  float h, wet, dry, belt;
};
inline Sample mix(Sample a, Sample b, float t) {
  return {mix(a.h, b.h, t), mix(a.wet, b.wet, t), mix(a.dry, b.dry, t),
          mix(a.belt, b.belt, t)};
}
inline const std::array<Plate, 8> &plates() {
  static const std::array<Plate, 8> p = {
      {{jungleRegion(), .63f, .87f, -.40f},
       {desertRegion(), .75f, .48f, .74f},
       {mountainRegion(), .43f, .69f, -.76f},
       {{-.12f, .96f, .20f}, .36f, .52f, .17f},
       {{-.85f, -.44f, -.31f}, .72f, .40f, -.50f},
       {{.40f, -.81f, .46f}, .66f, .83f, .68f},
       {{.26f, -.44f, -.85f}, .44f, .49f, -.51f},
       {{.92f, .11f, .42f}, .23f, .52f, .60f}}};
  if (!world.plateSeed) return p;
  static const auto generated = [&] {
    auto result = p;
    for (size_t i = 0; i < result.size(); ++i) {
      auto jitter = [&](unsigned channel) {
        return float(hash(world.plateSeed + uint32_t(i) * 7 + channel) >> 8) / 16777216.f - .5f;
      };
      const Plate &base = p[i];
      V3 c = unit(base.center + base.across * (.55f * jitter(0)) + base.along * (.55f * jitter(1)));
      result[i] = Plate(c, base.width * (1 + .7f * jitter(2)),
                        base.length * (1 + .7f * jitter(3)), 3.f * jitter(4));
    }
    return result;
  }();
  return generated;
}
// Continental layout at the resolution of the province atlas. Only fields
// that vary over tens of kilometres are stored: shelf position, undissected
// upland elevation and the three climate and tectonic weights. Coasts, fjord
// walls, ranges and every landform are resolved per sample in TerrainField.
struct Macro {
  std::array<float, 4> a; // land, upland metres, wet, dry
  std::array<float, 4> b; // belt, abyssal variation, coast, island arcs
};
inline Macro macro(V3 d, const Noise &noise) {
  auto n = [&](float f, V3 o) { return noise.sample(d * f + o); };
  float coast = (n(4.2f, {8, 2, 17}) - .5f) * .90f +
                (n(11, {34, 3, 2}) - .5f) * .43f +
                (n(28, {1, 22, 4}) - .5f) * .19f;
  float land = -1e3f;
  for (auto &p : plates())
    land = std::max(land, p.rim(d));
  land += coast;
  float wavy = n(7, {16, 4, 11});
  float humid = ease(.18f, .74f, 1 - std::abs(d.z) + .37f * (wavy - .5f));
  float wetPlate = std::max(plates()[0].rim(d), .88f * plates()[5].rim(d));
  float dryPlate = std::max(plates()[1].rim(d), plates()[4].rim(d));
  float wet = ease(-.13f, .60f, wetPlate + coast * .6f) * humid;
  float dry = ease(-.13f, .67f, dryPlate + coast * .6f) * (1 - .85f * wet);
  // Fold belts occupy narrow suture zones. Wet plains and dune provinces
  // suppress relief over much broader areas than mountain-building terrain.
  float belts = std::max(plates()[2].rim(d), plates()[6].rim(d) * .89f);
  float belt = ease(-.03f, .73f, belts + coast * .40f) * (1 - .91f * wet) *
               (1 - .86f * dry);
  if (d.y > .97f) {
    float x = radius * d.x / d.y, z = radius * d.z / d.y;
    float along = z + .33f * x,
          across = x + .31f * z + 13800.f + 4600.f * std::sin(z * .000090f);
    float backbone = (1 - ease(4800, 27000, std::abs(across))) *
                     (1 - ease(28500, 84000, std::abs(along)));
    belt = std::max(belt, backbone * .89f);
    wet *= 1 - .73f * backbone;
  }
  float moisture = world.seed.climateMoistureScale;
  if (moisture != 1.f) {
    wet = std::clamp(wet * moisture + (moisture - 1.f) * humid, 0.f, 1.f);
    dry = std::clamp(dry + (1.f - moisture) * (.72f + .25f * wavy), 0.f, 1.f);
  }
  // Break continental margins into volcanic arcs along a warped uplift belt.
  float arcs = world.seed.islandArcStrength;
  if (arcs > 0) {
    float chain = 1.f - ease(.05f, .46f, std::abs(land - .14f - coast));
    land += arcs * (-.40f + chain * (1.85f * n(20, {9, 5, 4}) - .5f));
    belt = std::max(belt, arcs * chain * ease(.36f, .68f, wavy));
  }
  float plateau = belt * 1850 * (.42f + .62f * n(15, {16, 3, 32}));
  // For the same crustal strength the limiting overburden height is
  // inversely proportional to gravity. Keep horizontal plate scales intact.
  plateau *= float(9.81 / world.seed.surfaceGravity);
  float plain = (175 + 770 * wavy * wavy) * (1 - .70f * wet - .20f * dry);
  return {
      {land, plain + plateau, wet, dry},
      {belt, n(12, {7, 19, 1}), coast, ease(.40f, .80f, n(12, {28, 2, 9}))}};
}
} // namespace geology

// GLSL-shaped value types. TerrainField is written once in the subset of
// GLSL 4.60 that is also C++, so the tile bake and the navigation query run
// the same statements in the same order.
namespace field {
using uint = std::uint32_t;
struct vec2 {
  float x = 0, y = 0;
  vec2() = default;
  explicit vec2(float s) : x(s), y(s) {}
  vec2(float a, float b) : x(a), y(b) {}
};
struct vec3 {
  float x = 0, y = 0, z = 0;
  vec3() = default;
  explicit vec3(float s) : x(s), y(s), z(s) {}
  vec3(float a, float b, float c) : x(a), y(b), z(c) {}
};
struct vec4 {
  float x = 0, y = 0, z = 0, w = 0;
  vec4() = default;
  explicit vec4(float s) : x(s), y(s), z(s), w(s) {}
  vec4(float a, float b, float c, float e) : x(a), y(b), z(c), w(e) {}
};
struct ivec2 {
  int x = 0, y = 0;
  ivec2() = default;
  ivec2(int a, int b) : x(a), y(b) {}
};
struct dvec3 {
  double x = 0, y = 0, z = 0;
  dvec3() = default;
  explicit dvec3(double s) : x(s), y(s), z(s) {}
  dvec3(double a, double b, double c) : x(a), y(b), z(c) {}
  explicit dvec3(vec3 v) : x(v.x), y(v.y), z(v.z) {}
};
inline vec2 operator+(vec2 a, vec2 b) { return {a.x + b.x, a.y + b.y}; }
inline vec2 operator-(vec2 a, vec2 b) { return {a.x - b.x, a.y - b.y}; }
inline vec2 operator*(vec2 a, float k) { return {a.x * k, a.y * k}; }
inline vec3 operator+(vec3 a, vec3 b) {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}
inline vec3 operator-(vec3 a, vec3 b) {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}
inline vec3 operator*(vec3 a, vec3 b) {
  return {a.x * b.x, a.y * b.y, a.z * b.z};
}
inline vec3 operator*(vec3 a, float k) { return {a.x * k, a.y * k, a.z * k}; }
inline vec4 operator+(vec4 a, vec4 b) {
  return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
}
inline vec4 operator*(vec4 a, float k) {
  return {a.x * k, a.y * k, a.z * k, a.w * k};
}
inline vec4 &operator+=(vec4 &a, vec4 b) { return a = a + b; }
inline dvec3 operator+(dvec3 a, dvec3 b) {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}
inline dvec3 operator*(dvec3 a, double k) {
  return {a.x * k, a.y * k, a.z * k};
}
inline float sin(float a) { return std::sin(a); }
inline float cos(float a) { return std::cos(a); }
inline float exp(float a) { return std::exp(a); }
inline float sqrt(float a) { return std::sqrt(a); }
inline float asin(float a) { return std::asin(a); }
inline float atan(float y, float x) { return std::atan2(y, x); }
inline float pow(float a, float b) { return std::pow(a, b); }
inline float floor(float a) { return std::floor(a); }
inline double floor(double a) { return std::floor(a); }
inline float abs(float a) { return std::fabs(a); }
inline double abs(double a) { return std::fabs(a); }
inline float min(float a, float b) { return a < b ? a : b; }
inline float max(float a, float b) { return a > b ? a : b; }
inline double min(double a, double b) { return a < b ? a : b; }
inline float clamp(float v, float lo, float hi) {
  return v < lo ? lo : v > hi ? hi : v;
}
inline double clamp(double v, double lo, double hi) {
  return v < lo ? lo : v > hi ? hi : v;
}
inline float mix(float a, float b, float t) { return a + (b - a) * t; }
inline vec4 mix(vec4 a, vec4 b, float t) { return a * (1 - t) + b * t; }
inline float dot(vec2 a, vec2 b) { return a.x * b.x + a.y * b.y; }
inline float dot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline double dot(dvec3 a, dvec3 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline float length(vec2 a) { return std::sqrt(dot(a, a)); }
inline vec3 cross(vec3 a, vec3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline vec3 normalize(vec3 a) { return a * (1.f / std::sqrt(dot(a, a))); }

// Samplers of the bake shader. The host is the only part with two versions:
// these methods here, and the uniforms of the same names in planet_tile_cache.
struct FieldHost {
  inline static const float &planetRadius = radius;
  inline static const float &worldSeaOffset = world.seed.seaLevelOffset;
  inline static const uint32_t &worldDetailSeed = world.detailSeed;
  inline static const float &worldMoisture = world.seed.climateMoistureScale;
  inline static const float &worldTempBias = world.seed.climateTempBiasC;
  inline static const float &worldReposeScale = world.reposeScale;
  inline static const float &worldErosionScale = world.erosionScale;
  inline static const float &worldTreeHeightScale = world.treeHeightScale;
  static constexpr int atlasIntervals = 384;
  // Catmull-Rom taps reach one sample past each face edge.
  static constexpr int atlasSide = atlasIntervals + 3;
  const std::array<float, 4> *macroA = nullptr, *macroB = nullptr, *macroC = nullptr;
  const watershed::Terrain *survey = nullptr;
  const std::array<float, 2> *corridors = nullptr;
  static constexpr int corridorSide = 513;
  vec3 jungleAxis, jungleEast, jungleNorth, desertAxis, desertEast, desertNorth,
      outbackAxis, mountainAxis, mountainEast, mountainNorth, windMain,
      windCross, windBack, windOutback;
  vec4 atlasTexel(int set, int face, ivec2 q) {
    const auto &t =
        (set == 0 ? macroA
                  : set == 1 ? macroB : macroC)[(face * atlasSide + q.y) * atlasSide + q.x];
    return {t[0], t[1], t[2], t[3]};
  }
  float surveyGround(vec2 p) { return survey->ground(p.x, p.y); }
  vec2 corridorAt(vec2 p) {
    float u = (p.x + watershed::extent) / 96.f,
          v = (p.y + watershed::extent) / 96.f;
    int i = std::clamp(int(u), 0, corridorSide - 2),
        j = std::clamp(int(v), 0, corridorSide - 2);
    auto a = corridors + j * corridorSide + i;
    auto channel = [&](int k) {
      return geology::mix(
          geology::mix(a[0][k], a[1][k], u - i),
          geology::mix(a[corridorSide][k], a[corridorSide + 1][k], u - i),
          v - j);
    };
    return {channel(0), channel(1)};
  }
};

// Emits one block of statements as members of a C++ struct and as GLSL text.
// The blocks are laid out by hand: a formatter reads them as one argument.
#define PLANET_FIELD(Type, Parent, Text, ...)                                  \
  struct Type : Parent {                                                       \
    __VA_ARGS__                                                                \
  };                                                                           \
  inline constexpr char Text[] = #__VA_ARGS__;
// clang-format off

// ---------------------------------------------------------------------------
// Hashed simplex noise with analytic gradient, band-limited fractals and a
// jittered hexagonal partition. Lattice coordinates are split from doubles, so
// a ripple a hand wide is as exact at the antipode as it is at the origin.
PLANET_FIELD(CanopyRange, FieldHost, canopyRangeGLSL,
float shellShare(float range) {
  float t=clamp((range-7000.f)/5000.f,0.f,1.f);
  return t*t*(3.f-2.f*t);
}
)
PLANET_FIELD(FieldNoise, CanopyRange, fieldNoiseGLSL,
float ease(float lo, float hi, float v) {
  float x = clamp((v - lo) / (hi - lo), 0.0f, 1.0f);
  return x * x * (3.0f - 2.0f * x);
}
// The wet province supports a continuous middle storey in the gaps between
// emergents. Collision queries use these same site and size decisions.
float monsoonStand(float alignment, float jungle) {
  return ease(.998f,.9997f,alignment)*ease(.50f,.85f,jungle);
}
float treeOccupancy(float density, float pockets, float grove, float monsoon, int ring) {
  return max(density, monsoon*(ring==1 ? .19f : .60f)*(.56f+.27f*pockets+.17f*grove));
}
float canopyScale(float age, float monsoon, bool sapling, int ring) {
  if (sapling) return ring==1 ? .24f+.90f*age*age : .66f+.62f*age;
  return .55f+1.30f*pow(age,2.35f)+monsoon*.16f*(1.f-age);
}

// Tree cohorts and the aggregate canopy share site suitability and crown size.
// The shell integrates occupancy over age instead of storing another nursery.
float forestJungle(float wet, float h, float overlay) {
  if (worldTempBias == 0.0f && worldMoisture == 1.0f)
    return ease(.30f,.55f,wet)*(1.f-ease(450.f,1150.f,h))*(1.f-overlay);
  float hEff = h - worldTempBias / 0.0065f;
  float lush = clamp(0.65f + 0.35f * worldMoisture, 0.30f, 1.35f);
  return clamp(ease(.30f,.55f,wet)*(1.f-ease(450.f,1150.f,hEff))*(1.f-overlay)*lush, 0.f, 1.f);
}
float forestTemperate(float dry,float belt,float latitude,float overlay) {
  return mix(.62f*(1.f-dry)*max(.22f,max(belt,abs(latitude)*.78f)),.89f,overlay);
}
float forestDensity(float temperate,float jungle,float grove,float h) {
  if (worldTempBias == 0.0f && worldMoisture == 1.0f)
    return mix(temperate,.96f,jungle)*(.014f+.986f*grove)*(1.f-ease(1150.f,1450.f,h));
  float hEff = h - worldTempBias / 0.0065f;
  float moistGain = clamp(0.45f + 0.55f * worldMoisture, 0.12f, 1.45f);
  return clamp(mix(temperate,.96f,jungle)*(.014f+.986f*grove)*(1.f-ease(1150.f,1450.f,hEff))*moistGain, 0.f, 1.f);
}
float cohortDensity(float density,float jungle,float pockets,int ring) {
  if(ring==1) density*=mix(.145f,.245f,jungle);
  return density*mix(.28f,1.f,ease(.28f,.66f,pockets));
}
bool highlandStand(float alignment,float belt,float elevation) {
  return elevation>0.0f && alignment>0.92f && belt>0.22f;
}
bool treeSite(float shore,float grade,float dry,bool survey) {
  float ceiling = worldTempBias != 0.0f ? 1449.875f + max(0.0f, worldTempBias / 0.0065f) : 1449.875f;
  return shore>=4.f && shore<=ceiling && grade<=.42f && (survey || dry<=.60f);
}
float forestTreeHeight(float jungle,float grove,float age,float monsoon,bool sapling,int ring) {
  float h = mix(12.5f,25.f,jungle)*canopyScale(age,monsoon,sapling,ring)*mix(.77f,1.12f,grove);
  return worldTreeHeightScale == 1.0f ? h : h * worldTreeHeightScale;
}

// Weight of a feature of this wavelength in a tile whose samples are `texel`
// metres apart. Navigation asks with texel 0 and receives every octave.
float keep(float wavelength, float texel) {
  return clamp((wavelength - 2.4f * texel) / (2.6f * texel + 0.000001f), 0.0f,
               1.0f);
}
float softAbs(float x, float e) { return sqrt(x * x + e * e) - e; }
float smin(float a, float b, float k) {
  float h = max(k - abs(a - b), 0.0f) / k;
  return min(a, b) - h * h * k * 0.25f;
}
float smax(float a, float b, float k) { return -smin(-a, -b, k); }
uint hashU(uint x) {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}
uint hashCell(int i, int j, int k, uint seed) {
  return hashU(uint(i) ^ hashU(uint(j) ^ hashU(uint(k) ^ ((seed ^ worldDetailSeed) * 0x9e3779b9u))));
}
float hash01(uint h) { return float(h >> 8u) * (1.0f / 16777216.0f); }
vec4 simplexCorner(vec3 x, uint h) {
  float t = 0.5f - dot(x, x);
  if (t <= 0.0f)
    return vec4(0.0f);
  vec3 g = vec3(float(h & 2047u), float((h >> 11u) & 2047u), float(h >> 22u)) *
               vec3(0.00097704934f, 0.00097704934f, 0.0019550342f) -
           vec3(1.0f);
  float t2 = t * t;
  float t4 = t2 * t2;
  float along = dot(g, x);
  vec3 slope = g * t4 - x * (8.0f * t2 * t * along);
  return vec4(slope.x, slope.y, slope.z, t4 * along);
}
// xyz holds the gradient per lattice unit, w the value. The value has unit
// range and a standard deviation near 0.3.
vec4 snoise(dvec3 p, uint seed) {
  double third = double(1.0f) / double(3.0f);
  double sixth = double(1.0f) / double(6.0f);
  double s = (p.x + p.y + p.z) * third;
  double fi = floor(p.x + s);
  double fj = floor(p.y + s);
  double fk = floor(p.z + s);
  double t = (fi + fj + fk) * sixth;
  vec3 x0 = vec3(float(p.x - fi + t), float(p.y - fj + t), float(p.z - fk + t));
  int i = int(fi);
  int j = int(fj);
  int k = int(fk);
  int i1 = 0;
  int j1 = 0;
  int k1 = 0;
  int i2 = 0;
  int j2 = 0;
  int k2 = 0;
  if (x0.x >= x0.y) {
    if (x0.y >= x0.z) {
      i1 = 1;
      i2 = 1;
      j2 = 1;
    } else if (x0.x >= x0.z) {
      i1 = 1;
      i2 = 1;
      k2 = 1;
    } else {
      k1 = 1;
      i2 = 1;
      k2 = 1;
    }
  } else {
    if (x0.y < x0.z) {
      k1 = 1;
      j2 = 1;
      k2 = 1;
    } else if (x0.x < x0.z) {
      j1 = 1;
      j2 = 1;
      k2 = 1;
    } else {
      j1 = 1;
      i2 = 1;
      j2 = 1;
    }
  }
  float g = 0.16666667f;
  vec3 x1 = x0 - vec3(float(i1), float(j1), float(k1)) + vec3(g);
  vec3 x2 = x0 - vec3(float(i2), float(j2), float(k2)) + vec3(2.0f * g);
  vec3 x3 = x0 - vec3(0.5f);
  vec4 n = simplexCorner(x0, hashCell(i, j, k, seed)) +
           simplexCorner(x1, hashCell(i + i1, j + j1, k + k1, seed)) +
           simplexCorner(x2, hashCell(i + i2, j + j2, k + k2, seed)) +
           simplexCorner(x3, hashCell(i + 1, j + 1, k + 1, seed));
  return n * 70.0f;
}
float snoise1(dvec3 p, float wavelength, uint seed) {
  return snoise(p * double(1.0f / wavelength), seed).w;
}
// One octave that fades to its mean as a tile stops resolving it. Every
// field that shapes relief or picks a surface goes through this, so a tile
// sampled kilometres apart holds the average of the ground, not a lottery.
float lnoise(dvec3 p, float wavelength, float texel, uint seed) {
  float w = keep(wavelength, texel);
  if (w <= 0.0f)
    return 0.0f;
  return w * snoise1(p, wavelength, seed);
}
// Lattice value in the unit range of the old noise volume.
float unit01(float n) { return clamp(0.5f + 0.75f * n, 0.0f, 1.0f); }
float fbm(dvec3 p, float wavelength, int octaves, float gain, float texel,
          uint seed) {
  float sum = 0.0f;
  float amp = 1.0f;
  float wl = wavelength;
  for (int o = 0; o < octaves; ++o) {
    float w = keep(wl, texel);
    if (w <= 0.0f)
      break;
    sum += amp * w * snoise1(p, wl, seed + uint(o) * 7919u);
    amp *= gain;
    wl *= 0.47f;
  }
  return sum;
}
// Ridged multifractal in [0,1]. Crest lines stay sharp while the octaves that
// a tile cannot resolve round off first, which keeps coarse levels from
// sampling a knife edge on alternate sides.
//
// Every octave of a ridged fractal adds as much grade as the one before it,
// and eight of them stacked stand most of a range on end. `damp` makes steep
// ground shed what the finer octaves would add: the flanks of a massif run
// smooth below crests and shoulders that keep all their detail. The grade is
// taken from the three broadest octaves alone, which every tile near enough
// to show relief resolves, so the damped surface is the same at every level.
float ridges(dvec3 p, float wavelength, int octaves, float texel, uint seed, float damp) {
  float sum = 0.0f;
  float norm = 0.0f;
  float amp = 1.0f;
  float weight = 1.0f;
  float wl = wavelength;
  vec3 lean = vec3(0.0f);
  for (int o = 0; o < octaves; ++o) {
    float w = keep(wl, texel);
    norm += amp;
    float hold = 1.0f / (1.0f + damp * dot(lean, lean));
    if (w > 0.0f) {
      vec4 n = snoise(p * double(1.0f / wl), seed + uint(o) * 131u);
      // Broad octaves cut knife edges; the finer ones only roughen them.
      float blunt = 0.05f + 0.10f * float(o) + 0.55f * (1.0f - w);
      float fold = n.w * 2.5f;
      float r = max(0.0f, 1.0f - softAbs(fold, blunt));
      if (o < 3) {
        float turn = -5.0f * r * w * fold / sqrt(fold * fold + blunt * blunt);
        lean = lean + vec3(n.x, n.y, n.z) * (turn * amp * weight * hold / wl);
      }
      // An unresolved octave still lifts the range by its average.
      r = mix(0.24f, r * r, w);
      sum += r * amp * weight * hold;
      weight = clamp(r * 1.75f, 0.0f, 1.0f);
    } else {
      sum += 0.24f * amp * weight * hold;
      weight = 0.42f;
    }
    amp *= 0.43f;
    wl *= 0.46f;
  }
  return sum / norm;
}
struct Cell {
  vec2 toCenter;
  float edge;
  uint id;
};
// Nearest seed of a jittered triangular lattice: columnar joints, mud cracks
// and salt polygons. `edge` is the distance to the nearest cell wall.
Cell hexCell(double u, double v, float size, float jitter, uint seed) {
  double inv = double(1.0f / size);
  double b = v * inv * double(1.1547005f);
  double a = u * inv - b * double(0.5f);
  double fa = floor(a + double(0.5f));
  double fb = floor(b + double(0.5f));
  vec2 local = vec2(float(a - fa), float(b - fb));
  int ia = int(fa);
  int ib = int(fb);
  float best = 1e9f;
  float second = 1e9f;
  vec2 bestOff = vec2(0.0f);
  vec2 secondOff = vec2(0.0f);
  uint bestId = 0u;
  for (int j = -1; j <= 1; ++j)
    for (int i = -1; i <= 1; ++i) {
      uint h = hashCell(ia + i, ib + j, 17, seed);
      vec2 jit = (vec2(hash01(h), hash01(hashU(h))) - vec2(0.5f)) *
                 (2.0f * jitter);
      float da = float(i) - local.x;
      float db = float(j) - local.y;
      vec2 off = vec2(da + 0.5f * db, 0.8660254f * db) + jit;
      float dist = dot(off, off);
      if (dist < best) {
        second = best;
        secondOff = bestOff;
        best = dist;
        bestOff = off;
        bestId = h;
      } else if (dist < second) {
        second = dist;
        secondOff = off;
      }
    }
  Cell c;
  c.toCenter = bestOff * size;
  c.id = bestId;
  c.edge = (second - best) * size /
           (2.0f * max(length(secondOff - bestOff), 0.0001f));
  return c;
}
)

// ---------------------------------------------------------------------------
// Shelf, coast and drowned valleys. The province atlas supplies smooth
// fields; everything with an edge is computed at the sample itself.
PLANET_FIELD(FieldShelf, FieldNoise, fieldShelfGLSL,
struct FaceCoord {
  int face;
  double u;
  double v;
};
FaceCoord cubeFace(dvec3 d) {
  double ax = abs(d.x);
  double ay = abs(d.y);
  double az = abs(d.z);
  FaceCoord q;
  if (ax >= ay && ax >= az) {
    q.face = d.x > 0.0 ? 0 : 1;
    q.u = d.x > 0.0 ? -d.z / ax : d.z / ax;
    q.v = -d.y / ax;
  } else if (ay >= az) {
    q.face = d.y > 0.0 ? 2 : 3;
    q.u = d.x / ay;
    q.v = d.y > 0.0 ? d.z / ay : -d.z / ay;
  } else {
    q.face = d.z > 0.0 ? 4 : 5;
    q.u = d.z > 0.0 ? d.x / az : -d.x / az;
    q.v = -d.y / az;
  }
  return q;
}
vec4 cubicWeights(float t) {
  float t2 = t * t;
  float t3 = t2 * t;
  return vec4(-0.5f * t3 + t2 - 0.5f * t, 1.5f * t3 - 2.5f * t2 + 1.0f,
              -1.5f * t3 + 2.0f * t2 + 0.5f * t, 0.5f * t3 - 0.5f * t2);
}
// Interpolating cubic: slopes are continuous inside a face and the value on a
// face edge depends on that edge's own samples alone.
vec4 atlasSmooth(int set, int face, ivec2 cell, vec2 f) {
  vec4 wx = cubicWeights(f.x);
  vec4 wy = cubicWeights(f.y);
  vec4 sum = vec4(0.0f);
  for (int j = 0; j < 4; ++j) {
    vec4 row = atlasTexel(set, face, ivec2(cell.x, cell.y + j)) * wx.x +
               atlasTexel(set, face, ivec2(cell.x + 1, cell.y + j)) * wx.y +
               atlasTexel(set, face, ivec2(cell.x + 2, cell.y + j)) * wx.z +
               atlasTexel(set, face, ivec2(cell.x + 3, cell.y + j)) * wx.w;
    sum += row * (j == 0 ? wy.x : j == 1 ? wy.y : j == 2 ? wy.z : wy.w);
  }
  return sum;
}
struct Provinces {
  vec4 a;
  vec4 b;
};
Provinces provinces(dvec3 dir) {
  FaceCoord q = cubeFace(dir);
  double n = double(float(atlasIntervals));
  double cu = clamp(q.u * 0.5 + 0.5, 0.0, 1.0) * n;
  double cv = clamp(q.v * 0.5 + 0.5, 0.0, 1.0) * n;
  double iu = min(floor(cu), n - 1.0);
  double iv = min(floor(cv), n - 1.0);
  ivec2 cell = ivec2(int(iu), int(iv));
  vec2 f = vec2(float(cu - iu), float(cv - iv));
  Provinces r;
  r.a = atlasSmooth(0, q.face, cell, f);
  r.b = atlasSmooth(1, q.face, cell, f);
  r.a.z = clamp(r.a.z, 0.0f, 1.0f);
  r.a.w = clamp(r.a.w, 0.0f, 1.0f);
  r.b.x = clamp(r.b.x, 0.0f, 1.0f);
  r.b.w = clamp(r.b.w, 0.0f, 1.0f);
  return r;
}
// Aeolian fill partly buries a 145-km impact basin in the desert province.
// The broken rim and low terraced floor also define where pale salts collect.
float basinRadius(vec3 d, float disrupt) {
  float u = (planetRadius * dot(d, desertEast) + 81000.0f) / 77500.0f;
  float v = (planetRadius * dot(d, desertNorth) - 111000.0f) / 66500.0f;
  return sqrt(u * u + v * v) *
         (1.0f + 0.035f * disrupt + 0.028f * sin(u * 7.0f + v * 2.0f));
}
struct Shelf {
  float h;
  float land;
  float basin;
};
Shelf shelfHeight(dvec3 p, vec3 d, vec4 a, vec4 b, float texel) {
  float land = a.x;
  float baseLand = land;
  // Headlands, coves and skerries continue the atlas coast down to the beach.
  float shore = ease(-0.80f, -0.58f, land) * (1.0f - ease(0.30f, 0.46f, land));
  if (shore > 0.0f) {
    land += shore * 0.088f * fbm(p, 7400.0f, 8, 0.43f, texel, 9001u);
    float arcs = b.w * ease(-0.8f, -0.24f, land) *
                 (1.0f - ease(-0.16f, 0.05f, land));
    if (arcs > 0.0f)
      land += arcs * (0.62f * unit01(snoise1(p, 15400.0f, 9101u)) +
                      0.34f * unit01(snoise1(p, 7600.0f, 9102u)));
  }
  // Continue the fjord into the northern ocean. The channel meanders and
  // opens into drowned coves as it cuts sideways through the polar shelf.
  float carvedDetail = 0.0f;
  if (d.y > 0.24f && d.z > 0.0f) {
    float x = planetRadius * asin(d.x);
    float z = planetRadius * atan(d.z, d.y);
    float j = ease(22000.0f, 126000.0f, z);
    float center = 2200.0f + 12500.0f * j * sin(z * 0.000033f) + 0.085f * z +
                   44000.0f * ease(138000.0f, 349000.0f, z) *
                       sin(z * 0.000013f);
    float width = 6500.0f + 23000.0f * j +
                  56000.0f * ease(95000.0f, 346000.0f, z);
    width *= 1.0f + 0.25f * b.z + 0.23f * j * sin(z * 0.000051f);
    // Coast-scale warp breaks up the analytic channel banks beyond the survey seam.
    float beyondSurvey = ease(24000.0f, 46000.0f, z);
    float bankWarp = beyondSurvey > 0.0f
                         ? (0.30f * fbm(p, 21000.0f, 5, 0.5f, texel, 9311u) +
                            0.12f * fbm(p, 5200.0f, 4, 0.5f, texel, 9312u)) *
                               beyondSurvey
                         : 0.0f;
    float gulf =
        (1.0f - ease(0.37f * width, 1.4f * width,
                     abs(x - center) + bankWarp * width)) *
        ease(10000.0f, 17700.0f, z);
    float target = -0.78f - 0.24f * j;
    land = mix(land, min(land, target), gulf);
    baseLand = mix(baseLand, min(baseLand, target), gulf);
    carvedDetail = max(carvedDetail, ease(0.0f, 0.25f, gulf) * beyondSurvey);
  }
  // A second tidal inlet grows into the monsoon trunk. Its downriver bend
  // crosses the entire western coastal plain and reaches deep water.
  float jv = planetRadius * dot(d, jungleNorth);
  if (dot(d, jungleAxis) > 0.30f && jv > 68000.0f) {
    float ju = planetRadius * dot(d, jungleEast);
    float offset = max(0.0f, jv - 62000.0f);
    float center = -offset * 0.61f + 3800.0f * sin(jv * 0.000058f) +
                   1700.0f * sin(jv * 0.000141f - 0.8f) +
                   480.0f * sin(jv * 0.00037f);
    float width = 4700.0f + 13000.0f * ease(80000.0f, 186000.0f, jv) +
                  57000.0f * ease(152000.0f, 401000.0f, jv);
    width *= 1.0f + 0.30f * b.z + 0.2f * sin(jv * 0.000055f);
    // Fade bay bank warp in north of the hero reef shelf and face seam.
    float beyondShelf = ease(155000.0f, 200000.0f, jv);
    float bayWarp = beyondShelf > 0.0f
                        ? (0.30f * fbm(p, 17000.0f, 5, 0.5f, texel, 9313u) +
                           0.12f * fbm(p, 4300.0f, 4, 0.5f, texel, 9314u)) *
                              beyondShelf
                        : 0.0f;
    float bay =
        (1.0f - ease(0.41f * width, 1.55f * width,
                     abs(ju - center) + bayWarp * width)) *
        ease(68000.0f, 91000.0f, jv);
    float target = -0.57f - 0.42f * ease(92000.0f, 325000.0f, jv);
    land = mix(land, min(land, target), bay);
    baseLand = mix(baseLand, min(baseLand, target), bay);
    carvedDetail = max(carvedDetail, ease(0.0f, 0.25f, bay) * beyondShelf);
  }
  // Where a gulf or bay carved a new shoreline beyond the survey/reef, replace
  // pre-carve shore detail with single-pass post-carve headlands and skerries.
  if (carvedDetail > 0.0f) {
    float postLand = baseLand;
    float cShore = ease(-0.80f, -0.58f, postLand) *
                   (1.0f - ease(0.30f, 0.46f, postLand));
    if (cShore > 0.0f) {
      postLand += cShore * 0.088f * fbm(p, 7400.0f, 8, 0.43f, texel, 9001u);
      float arcs = b.w * ease(-0.8f, -0.24f, postLand) *
                   (1.0f - ease(-0.16f, 0.05f, postLand));
      if (arcs > 0.0f)
        postLand += arcs * (0.62f * unit01(snoise1(p, 15400.0f, 9101u)) +
                            0.34f * unit01(snoise1(p, 7600.0f, 9102u)));
    }
    land = mix(land, postLand, carvedDetail);
  }
  float shelf = ease(-0.32f, 0.24f, land);
  float offshore =
      -145.0f - 2550.0f * ease(-0.08f, -1.2f, land) - 200.0f * b.y;
  Shelf s;
  s.land = land;
  s.h = mix(offshore, a.y, shelf);
  s.basin = 9.0f;
  if (a.w > 0.01f && dot(d, desertAxis) > 0.55f) {
    float r = basinRadius(d, 1.7f * snoise1(p, 5100.0f, 9201u));
    float rim = (r - 1.0f) / 0.087f;
    float inner = (r - 0.78f) / 0.073f;
    s.h += shelf * a.w *
           (560.0f * exp(-rim * rim) + 160.0f * exp(-inner * inner) -
            178.0f * (1.0f - ease(0.51f, 0.91f, r)));
    s.basin = r;
  }
  return s;
}
)

// ---------------------------------------------------------------------------
// Landforms. Each province builds its own geology on the shelf elevation and
// reports what lies at the surface, so the bake can dress the same shapes.
PLANET_FIELD(FieldSeabed, FieldShelf, fieldSeabedGLSL,
struct Ground {
  float h;       // metres above the sea
  float overlay; // weight of the surveyed Brackwater survey
  vec4 cover;    // dune sand, bare cliff, evaporite, alluvium
  vec4 trait;    // talus, bedding coordinate, moisture, drainage
  vec4 zone;     // wet, dry, belt, land
};
float noduleExposure(dvec3 p, float texel) {
  return ease(0.12f, 0.50f, lnoise(p, 1.8f, texel, 7128u));
}
// The continental datum is the inherited coastline. Work in metres below
// that datum; flooded inland basins and the surveyed fjord keep their beds.
Ground submarine(Ground g, dvec3 p, vec3 d, float texel, float influence) {
  FaceCoord q = cubeFace(p);
  double u = clamp(q.u * 0.5 + 0.5, 0.0, 1.0) * double(atlasIntervals);
  double v = clamp(q.v * 0.5 + 0.5, 0.0, 1.0) * double(atlasIntervals);
  ivec2 cell = ivec2(int(min(floor(u), double(atlasIntervals-1))), int(min(floor(v), double(atlasIntervals-1))));
  vec4 coast = atlasSmooth(2, q.face, cell, vec2(float(u-double(cell.x)), float(v-double(cell.y))));
  float depth = -g.h;
  float bank = ease(0.0f, 18.0f, depth);
  float shelf = 1.0f - ease(135.0f, 235.0f, depth);
  float valley = abs(lnoise(p, 9400.0f, texel, 7121u) +
                     0.22f * lnoise(p, 2200.0f, texel, 7122u));
  float canyon = (1.0f - ease(0.016f, 0.092f, valley)) * keep(1900.0f, texel);
  float bench = floor(depth / 24.0f);
  float tread = (bench + ease(0.53f, 0.81f, depth / 24.0f - bench)) * 24.0f;
  float hole = ease(0.47f, 0.62f, lnoise(p, 290.0f, texel, 7123u));
  float ridge = 1.0f - ease(0.01f, 0.25f, abs(lnoise(p, 77000.0f, texel, 7124u)));
  ridge = max(ridge, coast.w * coast.w);
  float cone = ease(0.18f, 0.75f, lnoise(p, 8800.0f, texel, 7125u));
  float vent = ridge * ease(0.20f, 0.53f, lnoise(p, 820.0f, texel, 7126u));
  float basin = 3610.0f + 360.0f * lnoise(p, 51000.0f, texel, 7127u)
                - ridge * (280.0f + 1040.0f * cone);
  // One finite subduction arc at the north geographic pole (+Z).
  float arc = d.y - 1.55f * d.x * d.x;
  float trench = (1.0f - ease(0.001f, 0.019f, abs(arc))) *
                 (1.0f - ease(0.06f, 0.22f, abs(d.x))) * ease(0.94f, 0.99f, d.z);
  basin = mix(basin, 6690.0f, trench);
  float outerShelf = ease(0.0f, coast.y, coast.x);
  float toe = ease(165.0f, 760.0f, depth + canyon * 135.0f + outerShelf * 42.0f);
  float sand = 1.0f - ease(35.0f, 170.0f, depth);
  float rock = max(canyon, max(ridge * toe, hole * shelf));
  float ripple = 0.0f;
  if (texel < 0.34f && sand > 0.0f) {
    float drift = 3.0f * lnoise(p, 19.0f, texel, 7131u) +
                  0.8f * lnoise(p, 3.8f, texel, 7132u);
    ripple = sin(float(p.x * 6.1 + p.y * 4.5 + p.z * 2.0) + drift) * keep(0.8f, texel);
  }
  float bed = mix(mix(depth, tread, 0.82f * bank) +
                  bank * (36.0f * hole + 86.0f * canyon), basin, toe);
  float noduleBed = (1.0f - coast.z) * (1.0f - ridge) * toe;
  float nodules = noduleBed * noduleExposure(p, texel);
  // Jointed outcrops weather in blocks at the edge of a canyon. A soft
  // sediment drape between outcrops carries wave ripples on the inner shelf.
  if (rock * shelf > 0.02f && texel < 13.0f) {
    float joint = lnoise(p, 25.0f, texel, 7133u) + 0.23f * lnoise(p, 4.8f, texel, 7134u);
    bed -= bank * shelf * rock * (3.7f * ease(-0.08f, 0.22f, joint) +
                                  0.7f * lnoise(p, 2.4f, texel, 7135u));
  }
  bed -= bank * (sand * (1.0f - 0.9f * rock) * 0.049f * ripple + vent * toe * 14.0f *
                 ease(0.14f, 0.71f, lnoise(p, 11.0f, texel, 7129u)) + 0.21f * nodules);
  // Surveyed twilight outcrops. Coordinates are metres along the local
  // strike/dip axes. The cap is part of the bed so holdfasts, collisions
  // and water use the same shoulder, including at coarser footprints.
  float outcropRise=0.f;
  if (dot(d,vec3(.66148509f,.74893549f,.03915493f)) > .999999f) {
    float x=float(dot(p,dvec3(-.3736028826,.3743491171,-.8486952484)));
    float z=float(dot(p,dvec3(-.6502756049,.5467708578,.5274308171)));
    if(abs(x)<25.f && abs(z)<28.f) {
      float joint=lnoise(p,3.3f,texel,7023u);
      float left=sqrt(((x+7.4f)/4.8f)*((x+7.4f)/4.8f)+((z-5.8f)/6.7f)*((z-5.8f)/6.7f));
      float right=sqrt(((x-8.5f)/5.4f)*((x-8.5f)/5.4f)+((z-8.2f)/8.1f)*((z-8.2f)/8.1f));
      float shoulder=1.f-ease(.52f,1.17f,min(left,right)+.10f*joint);
      outcropRise=keep(12.f,texel)*shoulder*(14.8f+1.1f*joint);
      float channel=1.f-ease(3.2f,6.2f,sqrt(x*x+.7f*z*z));
      rock=max(rock*(1.f-channel),shoulder);
      sand=max(sand,channel);
    }
  }
  if (dot(d,vec3(.084104404f,.204855037f,-.975172222f)) > .999999f) {
    float x=float(dot(p,dvec3(.9837630623,-.1727808363,.0485491489)));
    float z=float(dot(p,dvec3(-.1585455344,-.9634216088,-.2160604478)));
    if(abs(x)<20.f && abs(z-15.f)<18.f) {
      float grain=lnoise(p,2.8f,texel,7024u);
      float joint=lnoise(p,1.7f,texel,7025u);
      float face=max(abs((z-15.f)/7.7f),abs((x-1.4f)/6.8f))+.22f*grain+.09f*joint;
      float cap=(1.f-ease(.75f,1.08f,face))*keep(17.f,texel);
      bed=mix(bed,min(bed,12.3f-.19f*x+1.15f*grain),cap);
      rock=max(rock,cap);
    }
  }
  g.h = mix(g.h, -max(0.001f * depth, bed), influence);
  if (outcropRise>0.f) g.h=min(-.1f,g.h+outcropRise);
  g.cover = vec4(sand * (1.0f - 0.78f * rock), rock, vent * toe, nodules);
  // Retain the deep deposit envelope so the nursery can resolve individual
  // nodules even when its terrain footprint filters out their relief.
  g.trait = vec4(hole * shelf, vent * toe, g.h < -2500.0f ? noduleBed : nodules, toe);
  return g;
}
)
PLANET_FIELD(FieldRelief, FieldSeabed, fieldReliefGLSL,
// One uplifted bench of a flood-basalt pile, in units of its own thickness:
// a gently graded tread, the scree apron below the next flow, its colonnade
// in two bands parted by a rubble ledge, and the weathered cap.
//
// `steepen` is the most the staircase may multiply the grade of the slope it
// is cut into. The risers take that much and no more, so a heightfield wall
// stays at the angle jointed rock holds: on a gentle flank the benches are
// broad with narrow scarps, on a steep one the scarps widen into the treads.
// Columns that stand plumb above such a scarp are geometry of their own.
struct Bench {
  float rise;  // height within the bench, 0 to 1
  float cliff; // weight of the two bare colonnade bands
  float apron; // weight of the scree below them
  float pave;  // weight of the level ground beside a scarp
};
Bench trapBench(float f, float steepen) {
  float inv = 1.0f / steepen;
  float tread = 1.0f - 1.246f * inv;
  float apron = tread + 0.30f * inv;
  float lower = apron + 0.34f * inv;
  float ledge = lower + 0.056f * inv;
  float upper = ledge + 0.40f * inv;
  float soft = 0.03f * inv;
  Bench b;
  b.rise = 0.088f * clamp(f / tread, 0.0f, 1.0f) +
           0.12f * clamp((f - tread) / (apron - tread), 0.0f, 1.0f) +
           0.34f * clamp((f - apron) / (lower - apron), 0.0f, 1.0f) +
           0.012f * clamp((f - lower) / (ledge - lower), 0.0f, 1.0f) +
           0.40f * clamp((f - ledge) / (upper - ledge), 0.0f, 1.0f) +
           0.04f * clamp((f - upper) / (1.0f - upper), 0.0f, 1.0f);
  b.cliff = ease(apron - soft, apron + soft, f) * (1.0f - ease(lower - soft, lower + soft, f)) +
            ease(ledge - soft, ledge + soft, f) * (1.0f - ease(upper - soft, upper + soft, f));
  b.apron = ease(tread - soft, tread + soft, f) * (1.0f - ease(apron - soft, apron + soft, f));
  b.pave = max(ease(upper - soft, upper + soft, f), 1.0f - ease(0.08f * tread, 0.30f * tread, f));
  return b;
}
// `stairs` fades the benches into the slope they are cut from.
float trapRise(float x, float steepen, float stairs) {
  float base = floor(x);
  float f = x - base;
  return base + mix(f, trapBench(f, steepen).rise, stairs);
}
// The staircase averaged over `blur` of a bench either side. A tile whose
// samples straddle a riser gets the slope it can hold instead of teeth.
float trapLevel(float x, float blur, float steepen, float stairs) {
  if (blur < 0.004f)
    return trapRise(x, steepen, stairs);
  return 0.25f * (trapRise(x - blur, steepen, stairs) + trapRise(x - blur * 0.3333f, steepen, stairs) +
                  trapRise(x + blur * 0.3333f, steepen, stairs) + trapRise(x + blur, steepen, stairs));
}
// Undissected surface of a fold belt above its foreland, in metres: warped
// arêtes on kilometre-thick massifs. Where the graben of the Rift crosses the
// sample, `rift` is its weight and `bed` the elevation of its floor.
struct Highland {
  float h;
  float rift;
  float bed;
};
Highland highland(dvec3 p, float texel) {
  // The warp bends the ridge lines without pinching them. Any stronger and
  // it folds whole flanks into walls steeper than a heightfield can carry.
  vec4 w = snoise(p * double(1.0f / 13000.0f), 311u);
  float bend = 2100.0f * keep(13000.0f, texel);
  dvec3 q = p + dvec3(double(w.x), double(w.y), double(w.z)) * double(bend);
  float massif =
      clamp(0.62f + 1.15f * lnoise(p, 47000.0f, texel, 733u), 0.22f, 1.0f);
  // Metres of height per unit of the fractal, over the grade at which a
  // flank begins to shed its finer relief.
  float shed = 2600.0f * massif / 0.7f;
  float crest = ridges(q, 15000.0f, 8, texel, 401u, shed * shed);
  Highland r;
  r.h = 3900.0f * pow(crest, 1.25f) * massif;
  r.rift = 0.0f;
  r.bed = 0.0f;
  if (dot(p, dvec3(mountainAxis)) > double(0.86f * planetRadius)) {
    float east = float(dot(p, dvec3(mountainEast)));
    float north = float(dot(p, dvec3(mountainNorth)));
    float along = 0.909f * east + 0.418f * north;
    float across = -0.418f * east + 0.909f * north;
    float axis = -5300.0f + 2500.0f * sin((along - 17800.0f) / 8600.0f) +
                 900.0f * sin(along / 2900.0f + 1.3f) +
                 1300.0f * lnoise(p, 6100.0f, texel, 741u);
    float halfWidth = 1750.0f + 520.0f * sin(along / 5200.0f) +
                      420.0f * lnoise(p, 3700.0f, texel, 742u);
    float off = abs(across - axis);
    float trough = 1.0f - ease(halfWidth, halfWidth + 2900.0f, off);
    float reach = 1.0f - ease(52000.0f, 96000.0f, abs(along - 9000.0f));
    // The floor sags into a chain of basins that hold mineral lakes.
    float sag = lnoise(p, 7400.0f, texel, 744u) + 0.45f * lnoise(p, 2900.0f, texel, 745u);
    float lake = (along - 22600.0f) / 2700.0f;
    float sink = max(ease(-0.06f, 0.24f, -sag), 1.05f * exp(-lake * lake));
    r.bed = 74.0f + 0.022f * off + 40.0f * lnoise(p, 2100.0f, texel, 743u) -
            200.0f * sink * (1.0f - ease(0.35f * halfWidth, 0.95f * halfWidth, off));
    // Rift shoulders stand above the surrounding massifs.
    r.h += reach * 1500.0f * ease(halfWidth + 900.0f, halfWidth + 4200.0f, off) *
           (1.0f - ease(halfWidth + 5200.0f, halfWidth + 15000.0f, off));
    r.rift = trough * reach;
  }
  return r;
}
// A fold belt blended into its foreland, then let down into the Rift. The
// graben floor lies near sea level whatever the plateau around it stands at,
// so its walls are as tall as the range.
Highland foldSurface(dvec3 p, float foreland, float shelf, float uplift,
                     float belt, float texel) {
  Highland r = highland(p, texel);
  r.h = mix(foreland, 0.26f * shelf + r.h, uplift);
  r.rift *= ease(0.10f, 0.45f, belt);
  r.h = mix(r.h, min(r.h, r.bed), r.rift);
  return r;
}
// Smooth profile of one transverse dune across its wavelength. The windward
// back is convex, the slip face lies at the angle of repose and the brink
// rounds off over `rounding` of the crest height.
float duneProfile(float f, float asym, float rounding) {
  float stoss = pow(sin(1.5707963f * min(f / asym, 1.0f)), 1.30f);
  float lee = pow(clamp((1.0f - f) / (1.0f - asym), 0.0f, 1.0f), 1.42f);
  return smin(stoss, lee, rounding);
}
float dunePhase(dvec3 p, vec3 wind, float wavelength, float bend) {
  double phase = dot(p, dvec3(wind)) * double(1.0f / wavelength) + double(bend);
  return float(phase - floor(phase));
}
// A train of dunes as a tile sees it: the profile where it is resolved, the
// mean height of the train where it is not.
float duneTrain(dvec3 p, vec3 wind, float wavelength, float bend, float asym,
                float rounding, float texel) {
  float seen = keep(wavelength * 0.26f, texel);
  if (seen <= 0.0f)
    return 0.45f;
  return mix(0.45f,
             duneProfile(dunePhase(p, wind, wavelength, bend), asym,
                         rounding + 0.5f * (1.0f - seen)),
             seen);
}
float channelDistance(float u, float v) {
  float bend = 3800.0f * sin(v * 0.000058f) +
               1700.0f * sin(v * 0.000141f - 0.8f) +
               480.0f * sin(v * 0.00037f);
  bend -= 0.61f * max(0.0f, v - 62000.0f);
  float branch = v + u * 0.43f + 3000.0f * sin(u * 0.000062f) +
                 1100.0f * sin(u * 0.00020f + 0.5f);
  float second = v - 22800.0f - u * 0.62f + 4200.0f * sin(u * 0.000076f);
  return min(abs(u - bend),
             min(abs(branch) * 1.8f + ease(0.0f, 25000.0f, -u) * 6600.0f,
                 abs(second) * 2.3f + ease(0.0f, 18000.0f, u) * 4500.0f));
}
float basaltBluffs(dvec3 p, float u, float v, float broad, float cuts,
                   float texel) {
  float bend = 3800.0f * sin(v * 0.000058f) +
               1700.0f * sin(v * 0.000141f - 0.8f) +
               480.0f * sin(v * 0.00037f);
  float bank = u - bend;
  float deflect = 1380.0f * sin(v * 0.00023f + 0.54f) + 570.0f * (cuts - 0.45f);
  float across = abs(bank - 3400.0f - deflect) / (1350.0f + 520.0f * broad);
  float spine = 1.0f - ease(0.36f, 1.25f, across);
  float joints = unit01(lnoise(p, 1700.0f, texel, 6107u));
  float crown = ease(0.32f, 0.60f, joints + 0.15f * cuts);
  float lower = ease(0.05f, 0.78f, spine) * 205.0f;
  return (lower + spine * crown * (300.0f + 490.0f * broad) +
          spine * 125.0f * cuts) *
         (1.0f - ease(19000.0f, 35500.0f, abs(v)));
}
Ground relief(dvec3 p, vec3 d, Provinces f, Shelf s, float texel, Ground g) {
  float wet = f.a.z;
  float dry = f.a.w;
  float belt = f.b.x;
  float land = g.zone.w;
  // Rolling ground everywhere: swells a few kilometres across down to
  // hummocks the width of a stride, quieter on flood plains and sand.
  float calm = 1.0f - 0.66f * wet - 0.30f * dry;
  float h = s.h + land * calm * 190.0f * fbm(p, 5200.0f, 10, 0.46f, texel, 101u);
  float broad = unit01(lnoise(p, 2130.0f, texel, 201u));
  float cuts = unit01(lnoise(p, 476.0f, texel, 202u));
  // Dendritic wadis and coulees drain the open plains.
  float open = land * (1.0f - wet) * (1.0f - dry) * (1.0f - belt);
  if (open > 0.01f && texel < 2600.0f) {
    vec4 w = snoise(p * double(1.0f / 5200.0f), 211u);
    dvec3 q = p + dvec3(double(w.x), double(w.y), double(w.z)) *
                      double(900.0f * keep(5200.0f, texel));
    float trunk = softAbs(lnoise(q, 7100.0f, texel, 212u) +
                              0.42f * lnoise(q, 2600.0f, texel, 213u),
                          0.02f);
    float coulee = softAbs(lnoise(q, 1500.0f, texel, 214u), 0.03f);
    float valley = (1.0f - ease(0.0f, 0.10f, trunk)) * keep(1900.0f, texel);
    float gully = (1.0f - ease(0.0f, 0.07f, coulee)) * keep(420.0f, texel) *
                  (1.0f - ease(0.10f, 0.34f, trunk));
    float cut = 34.0f * valley + 9.0f * gully;
    if (worldErosionScale != 1.0f)
      cut *= worldErosionScale;
    h -= open * cut;
    g.trait.w = open * max(valley, 0.6f * gully);
    g.trait.z = open * (0.55f * valley + 0.3f * gully);
  }

  // --- Fold belts: stacked basalt flows uplifted and broken into scarps ----
  float uplift = belt * land;
  if (uplift > 0.004f) {
    float foreland = h;
    Highland range = foldSurface(p, foreland, s.h, uplift, belt, texel);
    float smoothH = range.h;
    float tilt = 70.0f * lnoise(p, 9000.0f, texel, 501u) +
                 0.011f * float(dot(p, dvec3(mountainEast)));
    float thick = 400.0f;
    float x = (smoothH + tilt) / thick;
    float tread = x - floor(x);
    float traps = uplift * clamp(0.50f + 1.5f * lnoise(p, 31000.0f, texel, 502u) +
                                     0.5f * ease(0.2f, 0.7f, belt),
                                 0.0f, 1.0f);
    // Grade of the surface the flows are cut into, from two more samples a
    // few strides away. Where the mountain is steep the cliff bands widen
    // and the treads narrow; on a face steeper still the staircase fades
    // out and the whole of it is bare rock.
    float steepen = 8.0f;
    float stairs = 1.0f;
    float grade = 0.0f;
    if (traps > 0.01f) {
      vec3 axisA = abs(d.y) < 0.9f ? vec3(0.0f, 1.0f, 0.0f) : vec3(1.0f, 0.0f, 0.0f);
      vec3 t1 = normalize(cross(d, axisA));
      vec3 t2 = cross(d, t1);
      float reach = max(24.0f, 2.0f * texel);
      float gx = (foldSurface(p + dvec3(t1) * double(reach), foreland, s.h, uplift, belt, texel).h - smoothH) / reach +
                 0.011f * dot(t1, mountainEast);
      float gy = (foldSurface(p + dvec3(t2) * double(reach), foreland, s.h, uplift, belt, texel).h - smoothH) / reach +
                 0.011f * dot(t2, mountainEast);
      grade = sqrt(gx * gx + gy * gy);
      // A riser of jointed basalt stands at 62 degrees on canonical gravity,
      // relaxing on high-gravity worlds and steepening on low-gravity moons.
      float repose = worldReposeScale == 1.0f ? 1.88f : 1.88f * worldReposeScale;
      float room = repose / max(grade, 0.05f);
      steepen = clamp(room, 1.81f, 8.0f);
      stairs = clamp((room - 1.0f) / (steepen - 1.0f), 0.0f, 1.0f);
    }
    // A sample spans this share of a bench on a typical flank.
    float blur = min(texel * 0.0032f, 0.5f);
    h = mix(smoothH, thick * trapLevel(x, blur, steepen, stairs) - tilt, traps);
    float sharp = 1.0f - ease(0.10f, 0.40f, blur);
    Bench flow = trapBench(tread, steepen);
    float crag = ease(1.15f, 1.75f, grade);
    g.cover.y = traps * mix(0.21f, max(flow.cliff * stairs, crag), sharp);
    g.trait.x = traps * mix(0.26f, flow.apron * stairs * (1.0f - crag), sharp);
    g.trait.y = x;
    // Cooling joints divide each flow into columns. The ground carries them
    // as a pavement of low polygonal stubs on the level beside each scarp and
    // as shallow blocks on its face. Each stub stands or sinks within its own
    // outline and meets its neighbours at the joint between them, so no step
    // between two of them is a wall.
    float jointed = traps * stairs *
                    ease(0.82f, 0.90f, float(dot(p, dvec3(mountainAxis))) / planetRadius);
    float pave = jointed * flow.pave * keep(40.0f, texel);
    float face = jointed * flow.cliff * keep(9.0f, texel);
    if (pave > 0.002f || face > 0.002f) {
      double cu = dot(p, dvec3(mountainEast));
      double cv = dot(p, dvec3(mountainNorth));
      Cell column = hexCell(cu, cv, 52.0f, 0.24f, 601u);
      Cell prism = hexCell(cu, cv, 13.0f, 0.22f, 602u);
      float slab = (hash01(column.id) - 0.5f) * ease(0.0f, 9.0f, column.edge);
      float block = (hash01(prism.id) - 0.5f) * ease(0.0f, 2.2f, prism.edge) * keep(12.0f, texel);
      float joint = (1.0f - ease(0.0f, 2.6f, column.edge)) * keep(9.0f, texel);
      float seam = (1.0f - ease(0.0f, 0.55f, prism.edge)) * keep(2.0f, texel);
      h += pave * (9.0f * slab + 2.6f * block - 1.7f * joint - 0.35f * seam) +
           face * (1.2f * block - 0.6f * joint - 0.2f * seam);
      g.cover.y = max(g.cover.y, pave);
      g.trait.x *= 1.0f - pave;
      g.trait.w = max(g.trait.w, max(pave, face) * max(joint, 0.5f * seam));
    }
    // Gullies fan through the scree and notch the bench rims.
    float notch = keep(240.0f, texel);
    if (notch > 0.0f) {
      float rill = softAbs(lnoise(p, 260.0f, texel, 511u) +
                               0.5f * lnoise(p, 96.0f, texel, 512u),
                           0.04f);
      notch *= 1.0f - ease(0.0f, 0.22f, rill);
      float gullyCut = 3.0f + 11.0f * g.trait.x;
      if (worldErosionScale != 1.0f)
        gullyCut *= worldErosionScale;
      h -= uplift * notch * gullyCut * (1.0f - range.rift);
      g.trait.w = max(g.trait.w, uplift * notch * 0.8f);
    }
    // Brine in the rift basins leaves pale mineral benches at each old
    // shoreline and keeps the ground beside it wet.
    if (range.rift > 0.01f) {
      float shore = range.rift * uplift * (1.0f - ease(1.0f, 46.0f, h));
      float rings = 0.5f + 0.5f * cos(h * 0.9f + 3.0f * lnoise(p, 800.0f, texel, 513u));
      g.cover.z = max(g.cover.z, shore * (0.55f + 0.45f * rings));
      g.trait.z = max(g.trait.z, range.rift * (1.0f - ease(0.0f, 14.0f, h)));
      g.cover.y *= 1.0f - range.rift * (1.0f - ease(40.0f, 160.0f, h));
      g.trait.x *= 1.0f - range.rift * (1.0f - ease(40.0f, 160.0f, h));
    }
  }

  // --- Dry provinces: ergs, star dunes and terraced evaporite mesas -------
  float arid = dry * land;
  if (arid > 0.004f) {
    bool outback = dot(d, outbackAxis) > dot(d, desertAxis);
    vec3 wind = outback ? windOutback : windMain;
    vec4 w = snoise(p * double(1.0f / 6400.0f), 301u);
    dvec3 q = p + dvec3(double(w.x), double(w.y), double(w.z)) *
                      double(1500.0f * keep(6400.0f, texel));
    float mesaField = lnoise(q, 3600.0f, texel, 302u) + 0.34f * lnoise(q, 1250.0f, texel, 303u);
    if (worldDetailSeed != 0u) {
      // Seeded arid worlds resolve continental plateau structure across orbital LODs
      // so broad terraced mesas never pop across a single quadtree tile edge.
      mesaField = 0.52f * lnoise(q, 26000.0f, texel, 311u) +
                  0.30f * lnoise(q, 9800.0f, texel, 312u) +
                  0.35f * mesaField;
    }
    float canyon = softAbs(lnoise(q, 1900.0f, texel, 304u) + 0.45f * lnoise(q, 640.0f, texel, 305u),
                           0.03f);
    float table = ease(0.10f, 0.62f, mesaField) *
                  mix(1.0f, ease(0.0f, 0.085f, canyon), keep(1500.0f, texel));
    float bench = 46.0f;
    float mx = 310.0f * table / bench;
    float blur = min(texel * 0.0075f, 0.5f);
    // Evaporite beds are thin and stand as walls: the benches keep a fixed,
    // sharp profile with no more than a bevel on each riser.
    float mesa = bench * trapLevel(mx, blur, 4.6f, 1.0f);
    float mtread = mx - floor(mx);
    float scarp = mix(0.2f, trapBench(mtread, 4.6f).cliff, 1.0f - ease(0.10f, 0.40f, blur)) *
                  ease(0.02f, 0.12f, table);
    float gap = lnoise(p, 41000.0f, texel, 306u);
    if (worldDetailSeed != 0u) {
      // In very dry seeded worlds only the deepest troughs of one octave
      // open, which reads from orbit as round pans on a single lattice.
      // Stretch the sand sea along the wind, warp it and add two octaves
      // so pans open as irregular, elongated interdune flats.
      dvec3 along = dvec3(wind) * (-0.6 * dot(p, dvec3(wind)));
      vec4 drift = snoise(p * double(1.0f / 52000.0f), 309u);
      dvec3 sweep = p + along + dvec3(double(drift.x), double(drift.y), double(drift.z)) *
                                    double(14000.0f * keep(52000.0f, texel));
      gap = 0.68f * lnoise(sweep, 41000.0f, texel, 306u) +
            0.42f * lnoise(sweep, 16500.0f, texel, 307u) +
            0.22f * lnoise(sweep, 6300.0f, texel, 308u);
    }
    float sand = (1.0f - ease(0.02f, 0.16f, mesaField)) *
                 ease(-0.55f, 0.10f, gap + 0.8f * dry - 0.3f);
    // Draa a kilometre and a half apart carry trains of barchanoid dunes.
    // Thin sand runs ahead of the main body, which bends each crest into
    // horns. Where three wind regimes meet the ridges rise into star dunes.
    float bendA = 1.25f * lnoise(p, 5600.0f, texel, 321u) + 0.45f * lnoise(p, 2100.0f, texel, 322u);
    float supply = unit01(lnoise(p, 2900.0f, texel, 323u) + 0.5f * lnoise(p, 990.0f, texel, 324u));
    float draa = duneTrain(p, wind, 2300.0f, bendA + 0.35f * (1.0f - supply), 0.68f, 0.032f, texel);
    float bendB = 1.9f * lnoise(p, 1350.0f, texel, 325u) + 0.7f * lnoise(p, 430.0f, texel, 326u);
    float cover = ease(0.18f, 0.62f, supply + 0.45f * draa);
    float dune = duneTrain(p, wind, 610.0f, bendB + 0.42f * (1.0f - cover) + 0.3f * draa,
                           0.73f, 0.022f, texel);
    float star = ease(0.10f, 0.42f, lnoise(p, 19000.0f, texel, 331u));
    float ergH = 165.0f * draa + (22.0f + 34.0f * cuts) * cover * dune;
    if (star > 0.0f) {
      float starK = mix(0.18f, 0.25f, ease(220.0f, 520.0f, texel));
      float armA = duneTrain(p, windMain, 1700.0f, 0.8f * bendA, 0.58f, 0.07f, texel);
      float armB = duneTrain(p, windCross, 1700.0f, 0.6f * bendA + 0.3f, 0.58f, 0.07f, texel);
      float armC = duneTrain(p, windBack, 1700.0f, 0.7f * bendA + 0.6f, 0.58f, 0.07f, texel);
      float peak = smax(armA, smax(armB, armC, starK), starK) *
                   (0.35f + 0.65f * armA * armB + 0.65f * armB * armC * (1.0f - armA));
      ergH = mix(ergH, 270.0f * peak + 20.0f * cover * dune, star);
    }
    // Secondary scalloped crescent barchan and oblique cross-spur ridges carve
    // sharp, aperiodic sinuous crests and concave leeward slip faces at sand's
    // natural ~32-degree angle of repose across elevated dunes, leaving pan floors flat.
    float duneBody = ease(3.5f, 20.0f, ergH);
    if (duneBody > 0.002f && texel < 85.0f) {
      vec3 crossWind = outback ? windBack : windCross;
      float bendC = 2.15f * lnoise(p, 520.0f, texel, 335u) +
                    0.80f * lnoise(p, 210.0f, texel, 336u) + 0.45f * dune;
      float bendD = 1.95f * lnoise(p, 680.0f, texel, 338u) +
                    0.75f * lnoise(p, 250.0f, texel, 339u) + 0.35f * draa;
      float crescentA = duneTrain(p, wind, 218.0f, bendC, 0.74f, 0.036f, texel);
      float crescentB = duneTrain(p, crossWind, 305.0f, bendD, 0.71f, 0.044f, texel);
      float scallop = smax(crescentA, 0.74f * crescentB, 0.24f);
      float scPatch = 0.38f + 0.62f * unit01(lnoise(p, 560.0f, texel, 337u));
      ergH += duneBody * cover * scPatch * (11.0f + 10.5f * cuts) * scallop;
      // Tighter aperiodic wind-scooped foreground crescent dune tiers & hollows
      // (~96 m / 142 m wavelengths, smoothly faded via keep(42, texel)) so
      // haboob canyon floors and erg-mesa foregrounds show flowing overlapping
      // crescent tiers and concave bowls without sharp creases, rock poke-through,
      // pan burial, or coarse atlasHash drift.
      float tierSeen = keep(42.0f, texel);
      if (tierSeen > 0.0f) {
        float bendE = 2.25f * lnoise(p, 290.0f, texel, 345u) +
                      0.90f * lnoise(p, 115.0f, texel, 346u) + 0.50f * crescentA;
        float bendF = 2.05f * lnoise(p, 370.0f, texel, 348u) +
                      0.82f * lnoise(p, 145.0f, texel, 349u) + 0.40f * crescentB;
        float tierA = duneTrain(p, wind, 96.0f, bendE, 0.74f, 0.058f, texel);
        float tierB = duneTrain(p, crossWind, 142.0f, bendF, 0.71f, 0.068f, texel);
        float tierScallop = smax(tierA, 0.70f * tierB, 0.34f);
        float tierPatch = 0.38f + 0.62f * unit01(lnoise(p, 320.0f, texel, 347u));
        float deepSand = ease(16.0f, 40.0f, ergH);
        float tierAmp = (4.2f + 3.4f * cuts) * ease(7.0f, 26.0f, ergH);
        float bowlOffset = 0.28f * deepSand;
        ergH += tierSeen * duneBody * cover * tierPatch * tierAmp * (tierScallop - bowlOffset);
      }
    }
    // Megaripples a dozen metres apart curve organically across windward backs.
    float ripple = keep(15.0f, texel);
    if (ripple > 0.0f) {
      float rf = dunePhase(p, wind, 16.5f,
                           1.85f * snoise1(p, 130.0f, 341u) +
                           0.75f * snoise1(p, 48.0f, 342u) + 0.55f * dune);
      float rPatch = ease(0.25f, 0.75f, unit01(snoise1(p, 95.0f, 343u)));
      ergH += ripple * 0.34f * rPatch * duneProfile(rf, 0.64f, 0.18f) * cover *
              ease(0.08f, 0.32f, dune) * (1.0f - ease(0.84f, 0.96f, dune));
    }
    h += arid * (mesa + sand * ergH);
    // Where the sand thins to nothing between dunes the wind sweeps the floor
    // down to a hard pan. Brine wicks up through it and dries to polygons.
    // The floor opens only in scattered flats, never as one ribbon along a
    // whole trough, and sand tongues fray each flat's margin.
    float flats = ease(-0.10f, 0.40f, lnoise(p, 520.0f, texel, 361u) + 0.45f * lnoise(p, 170.0f, texel, 362u));
    float fray = 0.9f * lnoise(p, 44.0f, texel, 363u) + 0.5f * lnoise(p, 13.0f, texel, 364u);
    float bare = sand * (1.0f - ease(0.35f, 2.4f, ergH + 1.8f * fray)) * flats;
    float corridor = bare * (1.0f - ease(0.30f, 0.56f, supply));
    // Brine only floods the level floor. Once blown sand stands a couple of
    // metres above it the ground is dune, so the crust ends at a clean
    // shoreline instead of smearing up the flanks.
    float rise = ease(0.5f, 2.0f, sand * ergH);
    float pan = arid * (1.0f - rise) *
                max(1.0f - ease(0.50f, 0.86f, s.basin),
                    max(corridor, (1.0f - sand) * (1.0f - ease(0.72f, 0.95f, mx))));
    g.cover.x = arid * max(sand * (1.0f - bare), rise);
    g.cover.y = max(g.cover.y, arid * scarp);
    g.cover.z = max(g.cover.z, arid * (1.0f - sand) * ease(0.15f, 0.5f, table) * (1.0f - scarp));
    g.trait.y = mix(g.trait.y, mx, arid * (1.0f - sand));
    g.trait.w = max(g.trait.w, arid * (1.0f - ease(0.0f, 0.11f, canyon)) *
                                   ease(0.05f, 0.3f, mesaField) * keep(1500.0f, texel));
    if (pan > 0.01f) {
      float curb = keep(7.0f, texel);
      if (curb > 0.0f) {
        Cell poly = hexCell(dot(p, dvec3(desertEast)), dot(p, dvec3(desertNorth)),
                            26.0f, 0.42f, 351u);
        curb *= 1.0f - ease(0.0f, 1.5f, poly.edge);
        h += pan * 0.42f * curb;
        g.trait.w = max(g.trait.w, pan * curb * 0.5f);
      }
      g.cover.z = max(g.cover.z, pan);
    }
  }

  // --- Monsoon lowlands: tidal trunk, braided creeks and basalt bluffs ----
  if (wet > 0.005f && dot(d, jungleAxis) > 0.91f) {
    double du = dot(p, dvec3(jungleEast));
    double dv = dot(p, dvec3(jungleNorth));
    float u = float(du);
    float v = float(dv);
    float dist = channelDistance(u, v);
    float margin = 1.0f - ease(92000.0f, 190000.0f, max(abs(u), abs(v)));
    float islands = ease(0.61f, 0.73f, broad + 0.18f * cuts) *
                    ease(1550.0f, 6100.0f, dist);
    float downstream = ease(44000.0f, 83000.0f, v);
    dist /= (1.0f + 9.0f * downstream) * (0.69f + 0.59f * broad + 0.24f * cuts);
    float bar = ease(180.0f, 600.0f, dist) * (1.0f - ease(790.0f, 1480.0f, dist)) *
                ease(0.34f, 0.68f, broad + 0.20f * cuts);
    float banks = ease(260.0f, 11500.0f, dist);
    // Tidal flats a metre or two above the brine reach a kilometre back from
    // every channel, then step up through a flood terrace to the valley floor.
    float terrace = 8.0f + 36.0f * banks + 5.0f * ease(1600.0f, 2300.0f, dist) +
                    30.0f * ease(3300.0f, 6600.0f, dist) + 14.0f * cuts;
    float bed = -11.0f - 14.0f * cuts + terrace * ease(390.0f, 1450.0f, dist) +
                bar * (18.0f + 19.0f * broad);
    float flood = mix(wet, 1.0f, downstream) * margin *
                  (1.0f - ease(7500.0f, 21500.0f, dist));
    h = mix(h, min(h, bed), flood);
    float mudflat = flood * (1.0f - ease(3.0f, 15.0f, h)) *
                    ease(1250.0f, 1900.0f, dist);
    if (mudflat > 0.01f && texel < 700.0f) {
      // Zero lines of a warped field braid and rejoin like distributaries.
      vec4 w = snoise(p * double(1.0f / 2400.0f), 611u);
      dvec3 q = p + dvec3(double(w.x), double(w.y), double(w.z)) *
                        double(520.0f * keep(2400.0f, texel));
      float creek = softAbs(lnoise(q, 1500.0f, texel, 612u) + 0.35f * lnoise(q, 520.0f, texel, 613u),
                            0.015f);
      float rivulet = softAbs(lnoise(q, 390.0f, texel, 614u), 0.02f);
      float trunkCut = (1.0f - ease(0.012f, 0.075f, creek)) * keep(260.0f, texel);
      float minor = (1.0f - ease(0.01f, 0.085f, rivulet)) * keep(70.0f, texel) *
                    ease(0.06f, 0.2f, creek);
      float levee = ease(0.06f, 0.11f, creek) * (1.0f - ease(0.11f, 0.26f, creek)) *
                    keep(260.0f, texel);
      h += mudflat * (0.9f * levee * ease(0.0f, 1.0f, h) -
                      trunkCut * max(h + 4.2f, 0.0f) -
                      minor * clamp(h + 0.9f, 0.0f, 2.2f));
      float dryness = ease(0.5f, 2.2f, h) * (1.0f - trunkCut) * (1.0f - minor);
      float crack = keep(1.4f, texel);
      if (crack > 0.0f) {
        // Drying mud breaks into plates the size of a room.
        Cell plate = hexCell(du, dv, 4.6f, 0.44f, 621u);
        crack *= 1.0f - ease(0.0f, 0.28f, plate.edge);
        h += mudflat * dryness * (0.05f * (hash01(plate.id) - 0.5f) - 0.16f * crack);
      }
      g.trait.w = max(g.trait.w,
                      mudflat * max(max(trunkCut, 0.7f * minor), 0.8f * crack * dryness));
      g.trait.z = max(g.trait.z, mudflat * (1.0f - 0.80f * dryness));
    }
    g.cover.w = max(flood * (1.0f - ease(18.0f, 70.0f, h)), 0.0f);
    float bluff = basaltBluffs(p, u, v, broad, cuts, texel);
    float knoll = islands * (65.0f + 390.0f * broad);
    h += margin * wet * (knoll + bluff);
    float crag = margin * wet * ease(40.0f, 190.0f, bluff + knoll);
    g.cover.y = max(g.cover.y, crag * 0.8f);
    g.cover.w *= 1.0f - crag;
  }
  // A drowned coast shelves gently: tidal flats and beaches instead of a
  // hard waterline. The sign of the elevation never changes.
  float strand = (1.0f - 0.85f * belt) * (1.0f - g.cover.y);
  h *= mix(1.0f, 0.34f + 0.66f * ease(0.0f, 11.0f, abs(h)), strand);
  g.trait.z = max(g.trait.z, (1.0f - ease(0.2f, 5.0f, h)) * strand);
  g.h = h;
  return g;
}
// Elevation and surface character along one unit direction.
Ground ground(dvec3 dir, float texel) {
  dvec3 p = dir * double(planetRadius);
  vec3 d = vec3(float(dir.x), float(dir.y), float(dir.z));
  float overlay = 0.0f;
  float local = 0.0f;
  if (d.y > 0.99f) {
    vec2 at = vec2(float(double(planetRadius) * dir.x / dir.y),
                   float(double(planetRadius) * dir.z / dir.y));
    float edge = max(abs(at.x), abs(at.y));
    if (edge < 24000.0f) {
      vec2 ab = corridorAt(at);
      overlay = max(1.0f - ease(16000.0f, 24000.0f, edge), ab.x);
      local = surveyGround(at) + ab.y;
    }
  }
  if (overlay >= 1.0f) {
    Ground g;
    g.h = local; // Survey rivers and caves have their own authored datum.
    g.overlay = 1.0f;
    g.cover = vec4(0.0f);
    g.trait = vec4(0.0f);
    g.zone = vec4(0.0f, 0.0f, 0.0f, 1.0f);
    return g;
  }
  Provinces f = provinces(dir);
  Shelf s = shelfHeight(p, d, f.a, f.b, texel);
  Ground g;
  g.h = s.h;
  g.cover = vec4(0.0f);
  g.trait = vec4(0.0f);
  g.overlay = overlay;
  g.zone = vec4(f.a.z, f.a.w, f.b.x, ease(-60.0f, 140.0f, s.h));
  if (g.zone.w > 0.0f)
    g = relief(p, d, f, s, texel, g);
  g.h = mix(g.h, local, overlay);
  g.overlay = overlay;
  if (g.h < 0.0f && s.land < 0.12f && overlay == 0.0f) {
    float weight = 1.0f - ease(-0.08f, 0.12f, s.land);
    if (d.y > 0.99f)
      weight *= ease(24000.0f, 26500.0f, planetRadius * max(abs(d.x), abs(d.z)) / d.y);
    g = submarine(g, p, d, texel, weight);
  }
  g.h -= (1.0f - overlay) * worldSeaOffset;
  return g;
}
)
// clang-format on
#undef PLANET_FIELD
using TerrainField = FieldRelief;
inline std::string terrainFieldGLSL() {
  return std::string(fieldNoiseGLSL) + fieldShelfGLSL + fieldSeabedGLSL + fieldReliefGLSL;
}
} // namespace field

struct Geography {
private:
  uint64_t seedId;
  std::optional<outpost::PreparedOverlay> outposts;
  outpost::Changes changes;

public:
  bool hasOutposts() const { return outposts.has_value(); }
  const outpost::PreparedOverlay *outpostOverlay() const {
    return outposts ? &*outposts : nullptr;
  }
  const outpost::Changes &outpostChanges() const { return changes; }
  bool setOutposts(const outpost::Manifest &manifest, std::string &error,
                   const std::function<bool(const outpost::PreparedOverlay &)> &beforeCommit = {}) {
    if (manifest.seed != seedId || (manifest.version == 2 && !outpost::matchesWorld(manifest, world.seed))) {
      error = "Outpost manifest seed does not match this planet";
      return false;
    }
    outpost::PreparedOverlay next;
    if (!outpost::prepare(manifest, [this](Axis d) {
          return terrain.ground({d.x, d.y, d.z}, 0).h;
        }, next, error))
      return false;
    const outpost::PreparedOverlay empty;
    auto delta = changes.difference(outposts ? *outposts : empty, next);
    if (delta.empty()) return true;
    changes.history.reserve(changes.history.size() + delta.size());
    if (beforeCommit && !beforeCommit(next))
      return false;
    changes.history.insert(changes.history.end(), delta.begin(), delta.end());
    ++changes.revision;
    if (next.footprints.empty())
      outposts.reset();
    else
      outposts = std::move(next);
    return true;
  }
  bool outpostNearby(Axis d, double radiusM) const {
    if (outposts)
      for (const auto &p : outposts->footprints)
        if (outpost::capOverlap(p.frame.up, d, p.outerRadius + radiusM))
          return true;
    return false;
  }
  bool outpostClearance(Axis d, double radiusM) const {
    if (outposts)
      for (const auto &p : outposts->footprints)
        if (outpost::intersectsFoundation(p, d, radiusM))
          return true;
    return false;
  }
  outpost::Ecology outpostEcology(Axis d) const {
    if (!outposts)
      return {};
    auto e = outposts->evaluate(d, 0.);
    return {e.cleared, e.drainageDelta, e.soilDepthDelta, e.screeDelta};
  }
  // Texel centers include the face edges rather than cell midpoints.
  // Coordinates on adjoining faces interpolate the same border samples, even at
  // a cube corner.
  static constexpr int intervals = 384, side = intervals + 1;
  static constexpr int macroSide = field::FieldHost::atlasSide;
  geology::Noise noise;
  std::vector<geology::Sample> atlas;
  // 0 dry, 1 enclosed water, 2 connected to the deepest ocean basin.
  std::vector<unsigned char> waterBodies;
  static int waterCell(int face, int x, int y) {
    if (x < 0 || y < 0 || x >= intervals || y >= intervals) {
      auto point =
          cubePoint(cubeDirection(face, (2.f * x + 1) / intervals - 1.f,
                                  (2.f * y + 1) / intervals - 1.f));
      face = point.face;
      x = std::clamp(int((point.u + 1.f) * .5f * intervals), 0, intervals - 1);
      y = std::clamp(int((point.v + 1.f) * .5f * intervals), 0, intervals - 1);
    }
    return (face * intervals + y) * intervals + x;
  }
  void bakeWaterBodies() {
    waterBodies.assign(6 * intervals * intervals, 0);
    int seed = -1;
    float deepest = 0;
    for (int face = 0; face < 6; ++face)
      for (int y = 0; y < intervals; ++y)
        for (int x = 0; x < intervals; ++x) {
          int i = (face * side + y) * side + x, cell = waterCell(face, x, y);
          float h = .25f * (atlas[i].h + atlas[i + 1].h + atlas[i + side].h +
                            atlas[i + side + 1].h);
          if (h < 0.f)
            waterBodies[cell] = 1;
          if (h < deepest) {
            deepest = h;
            seed = cell;
          }
        }
    if (seed < 0)
      return;
    std::vector<int> frontier{seed};
    waterBodies[seed] = 2;
    for (size_t i = 0; i < frontier.size(); ++i) {
      int cell = frontier[i], x = cell % intervals,
          y = (cell / intervals) % intervals;
      int f = cell / (intervals * intervals);
      for (int n : {waterCell(f, x - 1, y), waterCell(f, x + 1, y),
                    waterCell(f, x, y - 1), waterCell(f, x, y + 1)}) {
        if (waterBodies[n] != 1)
          continue;
        waterBodies[n] = 2;
        frontier.push_back(n);
      }
    }
  }
  bool connectedCoast(V3 direction) const {
    auto p = cubePoint(direction);
    int x = std::clamp(int((p.u + 1.f) * .5f * intervals), 0, intervals - 1);
    int y = std::clamp(int((p.v + 1.f) * .5f * intervals), 0, intervals - 1);
    auto body = waterBodies[waterCell(p.face, x, y)];
    if (body)
      return body == 2;
    // A beach may sit on the dry half of a coarse texel. Local bed and
    // wet/dry flux still decide which fine cells actually carry water.
    for (int dy = -1; dy <= 1; ++dy)
      for (int dx = -1; dx <= 1; ++dx)
        if (waterBodies[waterCell(p.face, x + dx, y + dy)] == 2)
          return true;
    return false;
  }
  std::vector<std::array<float, 4>> macroA, macroB, macroC;
  static constexpr int corridorSide = 513;
  std::vector<std::array<float, 2>> corridors;
  const watershed::Terrain &watershed;
  mutable field::TerrainField terrain;
  // Jump flood on the six faces. Candidates carry their spherical position
  // across face edges, so distances never depend on a cube face's scale.
  void bakeCoast() {
    const int n = macroSide;
    std::vector<V3> directions(macroC.size());
    std::vector<int> nearest(macroC.size(), -1), next(nearest.size());
    auto faces = [](auto job) {
      std::array<std::future<void>, 6> tasks;
      for (int f = 0; f < 6; ++f)
        tasks[f] = std::async(std::launch::async, job, f);
      for (auto &task : tasks)
        task.get();
    };
    auto index = [n](int f, int x, int y) { return (f * n + y) * n + x; };
    auto direction = [](int f, int x, int y) {
      return cubeDirection(f, 2.f * (x - 1) / intervals - 1.f,
                           2.f * (y - 1) / intervals - 1.f);
    };
    auto neighbor = [&](int f, int x, int y) {
      if (x >= 0 && x < n && y >= 0 && y < n)
        return index(f, x, y);
      auto q = cubePoint(direction(f, x, y));
      return index(q.face, 1 + int(std::lround((q.u + 1.f) * .5f * intervals)),
                   1 + int(std::lround((q.v + 1.f) * .5f * intervals)));
    };
    faces([&](int f) {
      for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
          int i = index(f, x, y);
          directions[i] = direction(f, x, y);
          bool land = macroA[i][0] >= 0;
          for (auto offset : {std::pair{-1, 0}, {1, 0}, {0, -1}, {0, 1}})
            if ((macroA[neighbor(f, x + offset.first, y + offset.second)][0] >=
                 0) != land)
              nearest[i] = i;
        }
    });
    for (int step = 256; step; step /= 2) {
      faces([&](int f) {
        for (int y = 0; y < n; ++y)
          for (int x = 0; x < n; ++x) {
            int i = index(f, x, y), best = nearest[i];
            float distance = best < 0 ? 5.f
                                      : dot(directions[i] - directions[best],
                                            directions[i] - directions[best]);
            for (int dy : {-step, 0, step})
              for (int dx : {-step, 0, step}) {
                int j = nearest[neighbor(f, x + dx, y + dy)];
                if (j < 0)
                  continue;
                V3 delta = directions[i] - directions[j];
                float ds = dot(delta, delta);
                if (ds < distance) {
                  distance = ds;
                  best = j;
                }
              }
            next[i] = best;
          }
      });
      nearest.swap(next);
    }
    faces([&](int f) {
      for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
          int i = index(f, x, y);
          V3 delta = directions[i] - directions[nearest[i]];
          float km =
              (2.f * radius / 1000.f) *
              std::asin(std::min(1.f, std::sqrt(dot(delta, delta)) * .5f));
          float first = -2.f, second = -2.f;
          for (const auto &plate : geology::plates()) {
            float alignment = dot(plate.center, directions[i]);
            if (alignment > first) {
              second = first;
              first = alignment;
            } else
              second = std::max(second, alignment);
          }
          float boundary = 1.f - geology::ease(.002f, .035f, first - second);
          float width = geology::mix(66.f + 40.f * macroA[i][2], 12.f,
                                     std::max(boundary, macroB[i][3]));
          float sediment = (.24f + .65f * macroA[i][2]) * std::exp(-km / 120.f);
          macroC[i] = {macroA[i][0] >= 0 ? -km : km, width, sediment, boundary};
        }
    });
  }
  Geography(const Geography &) = delete;
  explicit Geography(const watershed::Terrain &t, uint64_t seed = 0)
      : seedId(seed), atlas(6 * side * side), macroA(6 * macroSide * macroSide),
        macroB(macroA.size()), macroC(macroA.size()),
        corridors(corridorSide * corridorSide), watershed(t) {
    for (int j = 0; j < corridorSide; ++j)
      for (int i = 0; i < corridorSide; ++i) {
        float x = float(i * 96 - watershed::extent),
              z = float(j * 96 - watershed::extent);
        corridors[j * corridorSide + i] = {
            watershed::planetCorridorWeight(x, z),
            watershed::planetSpringRise(x, z)};
      }
    auto v = [](V3 a) { return field::vec3{a.x, a.y, a.z}; };
    auto frame = [&](V3 c, field::vec3 &axis, field::vec3 &east,
                     field::vec3 &north) {
      V3 e = unit(cross({0, 0, 1}, c));
      axis = v(c);
      east = v(e);
      north = v(cross(c, e));
    };
    terrain.macroA = macroA.data();
    terrain.macroB = macroB.data();
    terrain.macroC = macroC.data();
    terrain.survey = &watershed;
    terrain.corridors = corridors.data();
    frame(jungleRegion(), terrain.jungleAxis, terrain.jungleEast,
          terrain.jungleNorth);
    frame(desertRegion(), terrain.desertAxis, terrain.desertEast,
          terrain.desertNorth);
    frame(mountainRegion(), terrain.mountainAxis, terrain.mountainEast,
          terrain.mountainNorth);
    // Sand travels east-north-east across the Glass Dune Sea. Two further
    // regimes 60 degrees either side build star dunes where they meet it.
    V3 outback = geology::plates()[4].center;
    terrain.outbackAxis = v(outback);
    terrain.windMain = v(windBearing(desertRegion(), 72));
    terrain.windCross = v(windBearing(desertRegion(), 132));
    terrain.windBack = v(windBearing(desertRegion(), 12));
    terrain.windOutback = v(windBearing(outback, 105));
    std::array<std::future<void>, 6> jobs;
    for (int f = 0; f < 6; ++f)
      jobs[f] = std::async(std::launch::async, [&, f] {
        for (int j = 0; j < macroSide; ++j)
          for (int i = 0; i < macroSide; ++i) {
            auto m =
                geology::macro(cubeDirection(f, 2.f * (i - 1) / intervals - 1,
                                             2.f * (j - 1) / intervals - 1),
                               noise);
            macroA[(f * macroSide + j) * macroSide + i] = m.a;
            macroB[(f * macroSide + j) * macroSide + i] = m.b;
          }
      });
    for (auto &job : jobs)
      job.get();
    bakeCoast();
    // The coarse atlas steers weather, level of detail and place names. It
    // holds the same ground as a tile whose samples are 2.5 km apart.
    for (int f = 0; f < 6; ++f)
      jobs[f] = std::async(std::launch::async, [&, f] {
        field::TerrainField local = terrain;
        for (int j = 0; j < side; ++j)
          for (int i = 0; i < side; ++i) {
            Axis d =
                cubeAxis(f, 2. * i / intervals - 1, 2. * j / intervals - 1);
            auto g = local.ground({d.x, d.y, d.z}, 1250.f);
            atlas[(f * side + j) * side + i] = {g.h, g.zone.x, g.zone.y,
                                                g.zone.z};
          }
      });
    for (auto &job : jobs)
      job.get();
    bakeWaterBodies();
  }
  geology::Sample sample(V3 d) const {
    auto q = cubePoint(d);
    float u = std::clamp((q.u + 1) * .5f * intervals, 0.f, float(intervals)),
          v = std::clamp((q.v + 1) * .5f * intervals, 0.f, float(intervals));
    int i = std::min(int(u), intervals - 1),
        j = std::min(int(v), intervals - 1);
    auto *row = atlas.data() + (q.face * side + j) * side + i;
    return geology::mix(geology::mix(row[0], row[1], u - i),
                        geology::mix(row[side], row[side + 1], u - i), v - j);
  }
  // Ground a tile would hold if its samples lay `texel` metres apart. The
  // double direction resolves millimetres; a float one steps every 4 cm.
  field::TerrainField::Ground groundSample(Axis d, float texel = 0) const {
    return terrain.ground({d.x, d.y, d.z}, texel);
  }
  double surfaceHeight(Axis d, float texel = 0) const {
    float h = terrain.ground({d.x, d.y, d.z}, texel).h;
    return outposts ? outposts->evaluate(normalized(d), h).height : h;
  }
  float elevation(Axis d, float texel = 0) const {
    return float(surfaceHeight(d, texel));
  }
  float ground(V3 d) const { return elevation(axis(d)); }
};
} // namespace planet
