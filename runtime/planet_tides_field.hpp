#pragma once
#include "planet_geography.hpp"

namespace planet::tides {
using field::vec3;
using field::vec4;
namespace shared {
using std::asin;
using std::clamp;
using std::sqrt;
inline double tideDot(Axis a, Axis b) { return inner(a, b); }
inline float tideDot(vec3 a, vec3 b) { return field::dot(a, b); }
inline const float &tideRadius = radius;
struct Double4 {
  double x, y, z, w;
};
// One body is compiled in float and double and emitted verbatim for GLSL.
// Distance by chord is well conditioned down to the metre at the gate.
#define TIDE_FIELD(Name, Args, ...)                                            \
  template <class Real, class Vec, class Four> inline Real Name Args {         \
    __VA_ARGS__                                                                \
  }                                                                            \
  inline const std::string Name##GLSL =                                        \
      "float " #Name #Args "{" #__VA_ARGS__ "}\n";
TIDE_FIELD(tensorLevel, (Vec n, Four q, Real yz),
           return n.x * (q.x * n.x + q.y * n.y + q.z * n.z) +
                  n.y * (q.y * n.x + q.w * n.y + yz * n.z) +
                  n.z * (q.z * n.x + yz * n.y - (q.x + q.w) * n.z);)
TIDE_FIELD(floodAsymmetry, (Real level, Real rate, Real omega, Real beta),
           Real v = rate / omega;
           Real a2 = level * level + v * v;
           return a2 > Real(1e-16) ? Real(2) * beta * level * v / sqrt(a2)
                                   : Real(0);)
TIDE_FIELD(
    siteWeight, (Vec n, Four site), Vec d = n - Vec(site.x, site.y, site.z);
    Real arc = (Real(2) * Real(tideRadius)) *
               asin(clamp(sqrt(tideDot(d, d)) * Real(.5), Real(0), Real(1)));
    Real f = clamp((arc / site.w - Real(.6)) / Real(.4), Real(0), Real(1));
    return Real(1) - f * f * (Real(3) - Real(2) * f);)
TIDE_FIELD(surveyWeight, (Vec n, Real outerM),
           if (n.y <= Real(0)) return Real(0);
           Real x = n.x < Real(0) ? -n.x : n.x, z = n.z < Real(0) ? -n.z : n.z;
           Real metres = Real(tideRadius) * (x > z ? x : z) / n.y;
           Real f = clamp((metres - Real(15384)) / (outerM - Real(15384)),
                          Real(0), Real(1));
           return Real(1) - f * f * (Real(3) - Real(2) * f);)
#undef TIDE_FIELD
// Axis is an aggregate in C++17; this shim also supports GLSL's constructor.
struct Direction : Axis {
  Direction(double a, double b, double c) : Axis{a, b, c} {}
  Direction(Axis n) : Axis(n) {}
};
inline const std::string glsl =
    "#define tideRadius WORLD_RADIUS_M\n"
    "#define Real float\n#define Vec vec3\n#define Four vec4\n#define tideDot "
    "dot\n" +
    tensorLevelGLSL + floodAsymmetryGLSL + siteWeightGLSL + surveyWeightGLSL +
    "#undef Real\n#undef Vec\n#undef Four\n#undef tideDot\n#undef tideRadius\n";
} // namespace shared
inline float tensorLevel(vec3 n, vec4 q, float yz) {
  return shared::tensorLevel(n, q, yz);
}
inline double tensorLevelD(Axis n, shared::Double4 q, double yz) {
  return shared::tensorLevel(n, q, yz);
}
inline float floodAsymmetry(float level, float rate, float omega, float beta) {
  return shared::floodAsymmetry<float, vec3, vec4>(level, rate, omega, beta);
}
inline float siteWeight(vec3 n, vec4 site) {
  return shared::siteWeight<float, vec3, vec4>(n, site);
}
} // namespace planet::tides
