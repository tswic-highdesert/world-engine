#pragma once
#include "outpost_stamps.hpp"
#include "planet_geography.hpp"
#include <GL/glew.h>

namespace planet::outpost {

// std430 dvec4 members occupy 32 bytes apiece. Records retain the evaluator's
// sorted order so overlapping grades and cuts compose in exactly that order.
struct GPUFootprint {
  using Row = std::array<double, 4>;
  Row upChord2, forwardLength, rightWidth, shoulderAnchorGradeCut, kind;
  explicit GPUFootprint(const PreparedFootprint &p)
      : upChord2{p.frame.up.x, p.frame.up.y, p.frame.up.z, p.outerChord2},
        forwardLength{p.frame.forward.x, p.frame.forward.y, p.frame.forward.z,
                      p.halfLength},
        rightWidth{p.frame.right.x, p.frame.right.y, p.frame.right.z,
                   p.halfWidth},
        shoulderAnchorGradeCut{p.shoulder, p.anchorHeight, p.grade, p.cutDepth},
        kind{p.kind ? double(*p.kind) : -1.} {}
};
static_assert(sizeof(GPUFootprint) == 160);
static_assert(int(StampKind::FlattenPad) == 0 &&
              int(StampKind::GradeRamp) == 1 &&
              int(StampKind::CarveTrench) == 2);
inline constexpr GLuint footprintBinding = 19;

// Standalone evaluator for renderers with their own native height, including
// the Brackwater survey. No field samplers or sampler units are required.
inline constexpr char effectGLSL[] = R"GLSL(
struct OutpostFootprint {
  dvec4 upChord2, forwardLength, rightWidth, shoulderAnchorGradeCut, kind;
};
layout(std430, binding=19) readonly buffer OutpostFootprints {
  OutpostFootprint outpostFootprints[];
};

// One Newton-Raphson refinement guarantees full 53-bit IEEE precision for
// double division and square root on Mesa/AMD drivers whose default GLSL
// lowering uses 24-29 bit reciprocal/rsqrt approximations.
double outpostDiv(double a, double b) {
  precise double q = a / b;
  precise double rem = fma(-q, b, a);
  return q + rem / b;
}
double outpostSqrt(double x) {
  if (x <= 0.lf) return 0.lf;
  precise double s = sqrt(x);
  return 0.5lf * (s + outpostDiv(x, s));
}

// GLSL has no double-precision atan. The cap is smaller than a hemisphere.
// Use the small-angle asin series locally, and the atan series
// at tan(theta/8) for larger footprints.
double outpostArcScale(double sine, double cosine) {
  if (sine < .01lf) {
    double s = sine*sine;
    return WORLD_RADIUS_D * (1.lf + s*(1.lf/6.lf + s*(3.lf/40.lf + s*5.lf/112.lf)));
  }
  double t = outpostDiv(sine, 1.lf + cosine);
  for (int i=0; i<2; ++i) t = outpostDiv(t, 1.lf + outpostSqrt(1.lf + t*t));
  double term=t, sum=t;
  for (int i=3; i<=23; i+=2) {
    term *= -t*t;
    sum += outpostDiv(term, double(i));
  }
  return outpostDiv((WORLD_RADIUS_D * 8.lf) * sum, sine);
}

dvec4 outpostEvaluate(dvec3 dir, inout double height) {
  dvec4 ecology=dvec4(0);
  for (int i=0; i<outpostFootprints.length(); ++i) {
    OutpostFootprint p=outpostFootprints[i];
    dvec3 delta=dir-p.upChord2.xyz;
    if (dot(delta,delta)>p.upChord2.w) continue;
    dvec2 xy=dvec2(dot(delta,p.forwardLength.xyz), dot(delta,p.rightWidth.xyz));
    xy *= outpostArcScale(outpostSqrt(dot(xy, xy)), dot(dir,p.upChord2.xyz));
    dvec2 q = dvec2(outpostDiv(xy.x, p.forwardLength.w), outpostDiv(xy.y, p.rightWidth.w));
    double r = outpostSqrt(dot(q, q));
    double shoulder=p.shoulderAnchorGradeCut.x;
    if (r>=1.lf+shoulder) continue;
    bool core=r<=1.lf;
    double t=core ? 1.lf : outpostDiv(1.lf+shoulder-r, shoulder);
    double w=t*t*t*(t*(6.lf*t-15.lf)+10.lf), rim=4.lf*w*(1.lf-w);
    if (core) ecology.x=1.lf;
    ecology.z += -.32lf*w + .12lf*rim;
    ecology.w += .55lf*rim;
    double drainage=-.18lf;
    if (p.kind.x==2.lf) {
      height -= p.shoulderAnchorGradeCut.w*w;
      drainage=.35lf;
    } else if (p.kind.x>=0.lf) {
      double target=p.shoulderAnchorGradeCut.y + p.shoulderAnchorGradeCut.z*xy.x;
      height=core ? target : height+(target-height)*w;
      if (p.kind.x==1.lf) drainage=-.10lf;
    }
    ecology.y += drainage*w + .20lf*rim;
  }
  return ecology;
}
double outpostHeight(dvec3 dir, double nativeHeight) {
  outpostEvaluate(dir, nativeHeight);
  return nativeHeight;
}
vec4 outpostEcology(dvec3 dir) {
  double h=0.lf;
  return vec4(outpostEvaluate(dir,h));
}
)GLSL";

inline std::string terrainGLSL(bool bakeTraits = false) {
  return "\n#define ground outpostNativeGround\n" + field::terrainFieldGLSL() +
         "\n#undef ground\n" + effectGLSL + R"GLSL(
Ground ground(dvec3 dir, float texel) {
  Ground g=outpostNativeGround(dir, texel);
  double h=double(g.h);
  dvec4 edit=outpostEvaluate(dir,h);
  g.h=float(h);
)GLSL" +
         (bakeTraits ? R"GLSL(
  // Terrestrial tile materials already read talus and drainage from trait.
  // Below sea level these channels describe bedrock vents and nodules.
  if (h >= 0.lf) {
    if (edit.w != 0.lf) g.trait.x=clamp(g.trait.x+float(edit.w),0.,1.);
    if (edit.y != 0.lf) g.trait.w=clamp(g.trait.w+float(edit.y),0.,1.);
  }
)GLSL"
                     : "") +
         R"GLSL(
  return g;
}
)GLSL";
}

} // namespace planet::outpost
