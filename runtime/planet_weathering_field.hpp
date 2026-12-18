#pragma once
#include "planet_geography.hpp"

namespace planet {
struct WeatherChart {
  Axis n{}, u{}, v{};
  int face = 0;
  explicit WeatherChart(Axis d) {
    face = cubePoint(d.render()).face;
    n = cubeAxis(face, 0, 0);
    auto direction = [&](double x, double y) {
      Axis a = cubeAxis(face, x, y);
      return a * (1. / inner(a, n)) - n;
    };
    u = direction(1, 0);
    v = direction(0, 1);
  }
  // True while d still projects within a hair of this face. Walking along a
  // cube edge must not flip the chart every frame and reseed the field.
  bool holds(Axis d, double slack = 1.01) const {
    double depth = inner(d, n);
    return depth > 0 && std::abs(inner(d, u)) <= slack * depth &&
           std::abs(inner(d, v)) <= slack * depth;
  }
  std::array<double, 2> metres(Axis p) const {
    double scale = radius / inner(p, n);
    return {inner(p, u) * scale, inner(p, v) * scale};
  }
};
} // namespace planet

namespace planet::weathering {
constexpr int side = 256, levels = 3, stripRows = 32;
constexpr std::array<float, levels> cellSize{.5f, 4.f, 32.f};
struct ObstacleWindow {
  int x = 0, y = 0, face = -1;
  static ObstacleWindow at(int face, const std::array<double, 2> &m, int level) {
    double step = 16. * cellSize[level];
    return {int(std::floor(m[0] / step)) * 16,
            int(std::floor(m[1] / step)) * 16, face};
  }
  bool needsRaster(ObstacleWindow next, bool geometryChanged) const {
    return geometryChanged || face != next.face || x != next.x || y != next.y;
  }
};
constexpr int torus(int cell) {
  return static_cast<unsigned>(cell) & (side - 1);
}

// Keep the expressions, including the small-decay expansion, identical in both
// languages.
#define PLANET_WEATHER_FIELD(F, Q)                                             \
  F(                                                                           \
      Q float segmentStep(float x, float a, float b, float dt) {               \
        float z = b * dt;                                                      \
        float integral = z < .001f ? dt * (1.f - z * (.5f - z / 6.f))          \
                                   : (1.f - exp(-z)) / b;                      \
        return x * exp(-z) + a * integral;                                     \
      } Q float weatherEase(float lo, float hi, float x) {                     \
        float t = clamp((x - lo) / (hi - lo), 0.f, 1.f);                       \
        return t * t * (3.f - 2.f * t);                                        \
      } Q vec3 windAt(vec3 up, vec3 mainWind, vec3 crossWind, float dry) {     \
        vec3 zonal = cross(vec3(0.f, 0.f, 1.f), up);                           \
        if (dot(zonal, zonal) < .000001f)                                      \
          zonal = vec3(1.f, 0.f, 0.f);                                         \
        vec3 mainT = mainWind - up * dot(mainWind, up),                        \
             crossT = crossWind - up * dot(crossWind, up);                     \
        vec3 desert =                                                          \
            mainT * (.82f / max(.0001f, sqrt(dot(mainT, mainT)))) +            \
            crossT * (.18f / max(.0001f, sqrt(dot(crossT, crossT))));          \
        desert = desert * (1.f / max(.0001f, sqrt(dot(desert, desert))));      \
        return normalize(normalize(zonal) * (1.f - dry) + desert * dry +       \
                         zonal * .00001f);                                     \
      } Q vec3 faceDownhill(vec3 up, vec3 n) {                                 \
        vec3 tangent = n * dot(up, n) - up;                                    \
        return tangent * (1.f / max(.000001f, sqrt(dot(tangent, tangent))));   \
      } Q float mossHistoryScale(float recentDamp) {                           \
        return .9f + .2f * clamp(recentDamp, 0.f, 1.f);                        \
      } Q float pairSun(float h, float az, float s) {                          \
        float m = h * sqrt(max(0.f, 1.f - s * s)), c = s * az;                 \
        if (c >= m)                                                            \
          return .5f * c;                                                      \
        return (sqrt(max(0.f, m * m - c * c)) +                                \
                c * asin(clamp(c / max(1e-6f, m), -1.f, 1.f))) /               \
               3.14159265f;                                                    \
      } Q float meanSun(vec3 n) {                                              \
        float h = sqrt(n.x * n.x + n.y * n.y), az = abs(n.z);                  \
        return .25f * (pairSun(h, az, .077789f) + pairSun(h, az, .221495f) +   \
                       pairSun(h, az, .331521f) + pairSun(h, az, .391068f));   \
      } Q float dryingTime(float humidity, float sky, float corner, float sun, \
                           float speed) {                                      \
        return 1800.f *                                                        \
               (.6f + 2.5f * humidity + 2.f * (1.f - sky) + 1.5f * corner) /   \
               (.3f + 1.6f * sun * (.25f + .75f * sky) + .04f * speed);        \
      } Q float bankHeight(float sand, float windward, float enclosure) {      \
        return min(1.5f, .010f * sand * (.18f + .82f * windward) *             \
                             (1.f + .9f * weatherEase(.5f, .8f, enclosure)));  \
      } Q float bankCover(float h, float above, float noise) {                 \
        if (h <= .00001f)                                                      \
          return 0.f;                                                          \
        return 1.f - weatherEase(.55f * h, h, above + .08f * h * noise);       \
      } Q float sandFront(float h, float above, float lift, float grain,       \
                          float soft) {                                        \
        if (h <= .00001f)                                                      \
          return 0.f;                                                          \
        float ramp = clamp((h * (.80f + lift) - above) / (.16f * h + .02f) +   \
                               .5f,                                            \
                           0.f, 1.f);                                          \
        float t = .12f + .76f * clamp(grain, 0.f, 1.f),                        \
              aa = min(.12f, .05f + soft);                                     \
        return weatherEase(t - aa, t + aa, ramp);                              \
      } Q float wetRoughness(float rough, float wet, float channel) {          \
        float film = wet * (.55f + .45f * channel);                            \
        float target = .18f + .34f * rough +                                   \
                       (.09f + .08f * rough - .18f - .34f * rough) * channel;  \
        return rough + (target - rough) * weatherEase(0.f, .75f, film);        \
      } struct WeatherRates {                                                  \
        vec3 gain;                                                             \
        vec3 loss;                                                             \
      };                                                                       \
      Q WeatherRates weatherRates(float fp, float rain, float humidity,        \
                                  float sun, float speed, float shelter,       \
                                  float enclosure, float sky, float toward) {  \
        float corner = weatherEase(.5f, .8f, enclosure),                       \
              excess = max(0.f, speed - 7.5f);                                 \
        float exposed = 1.f - shelter, wet = .012f * rain * sky;               \
        WeatherRates r;                                                        \
        r.gain =                                                               \
            vec3(.004f * fp * excess *                                         \
                     (.35f + .65f * shelter + .9f * corner) * toward,          \
                 .0004f * fp * (.6f + .4f * shelter + .5f * corner), wet);     \
        r.loss =                                                               \
            vec3(.002f * excess * exposed * (1.f - .99f * corner) *            \
                         (1.f - .97f * weatherEase(.03f, .30f, toward)) +      \
                     .0004f * rain,                                            \
                 .00006f * excess * exposed + .0009f * rain * sky,             \
                 wet + 1.f / dryingTime(humidity, sky, corner, sun, speed));   \
        return r;                                                              \
      } Q vec3 weatherAdvance(vec3 x, WeatherRates r, float dt) {              \
        return vec3(                                                           \
            clamp(segmentStep(x.x, r.gain.x, r.loss.x, dt), 0.f, 400.f),       \
            clamp(segmentStep(x.y, r.gain.y, r.loss.y, dt), 0.f, 1.f),         \
            clamp(segmentStep(x.z, r.gain.z, r.loss.z, dt), 0.f, 1.f));        \
      } Q vec3 expectation(WeatherRates r) {                                   \
        return vec3(min(400.f, r.gain.x / max(.00000001f, r.loss.x)),          \
                    min(1.f, r.gain.y / max(.00000001f, r.loss.y)),            \
                    min(1.f, r.gain.z / max(.00000001f, r.loss.z)));           \
      } Q vec3 slowWear(float sun, float humidity, float sky,                  \
                        float climateWet, float cavity, float incidence,       \
                        int kind) {                                            \
        float bleach = 1.f - exp(-sun * 2.2f * (1.f - humidity));              \
        float damp = humidity * (1.f - sun) * (.6f + .4f * (1.f - sky)) +      \
                     .5f * climateWet;                                         \
        float moss = weatherEase(.42f, .78f, damp + .15f * cavity) *           \
                     (kind == 0   ? 0.f                                        \
                      : kind == 2 ? .8f                                        \
                      : kind == 4 ? .7f                                        \
                                  : 1.f) *                                     \
                     (incidence > -.2f ? 1.f : .3f);                           \
        float lichen = weatherEase(.25f, .60f, damp) * (1.f - moss) *          \
                       (.5f + .5f * bleach) *                                  \
                       (kind == 0   ? 0.f                                      \
                        : kind == 2 ? .6f                                      \
                        : kind == 3 ? .9f                                      \
                                    : 1.f);                                    \
        return vec3(bleach, moss, lichen);                                     \
      } Q float weatherFootprint(vec3 up, vec3 centre, vec3 wind,              \
                                 float strength) {                             \
        if (strength <= 0.f || dot(up, centre) < .98f)                         \
          return 0.f;                                                          \
        vec3 delta = up - centre;                                              \
        float across = dot(delta, cross(centre, wind)) * weatherRadiusKm;                \
        float along = dot(delta, wind) * weatherRadiusKm;                                \
        return strength * exp(-across * across / 2400.f - abs(along) / 15.f);  \
      })

using namespace field;
using std::acos;
#define WEATHER_CPP(...) __VA_ARGS__
#define WEATHER_GLSL(...) #__VA_ARGS__
namespace math {
inline const float &weatherRadiusKm = world.radiusKm;
PLANET_WEATHER_FIELD(WEATHER_CPP, inline)
}
inline constexpr char weatherMathGLSL[] = "#define weatherRadiusKm WORLD_RADIUS_KM\n" PLANET_WEATHER_FIELD(WEATHER_GLSL, );
#undef WEATHER_CPP
#undef WEATHER_GLSL
#undef PLANET_WEATHER_FIELD
} // namespace planet::weathering
