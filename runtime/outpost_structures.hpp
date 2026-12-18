#pragma once
#include "outpost_editor.hpp"
#include "planet_cliffs.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

namespace planet::outpost {

// Procedural architectural renderer for placed Manifest::structures.
// Renders into shadow maps, weathering obstacle raster (stencil 3 masonry),
// reversed-Z depth prepass, and the opaque PBR/G-buffer pass with full
// Environmental Weathering inheritance (desert windward sand banking, humid
// jungle/valley lower-masonry moss, and vertical rain runoff streaks).
class StructureRenderer {
public:
  enum class Archetype { Hab, Tower, Wall, Pad };

  struct PlacedInstance {
    std::string id;
    Archetype archetype = Archetype::Hab;
    Axis origin{};
    Axis radialUp{0., 1., 0.};
    Axis axisX{1., 0., 0.};
    Axis axisY{0., 1., 0.};
    Axis axisZ{0., 0., 1.};
    double scale = 1.;
    double altitude = 0.;
    V3 halfExtents{5.f, 4.f, 4.f};
    StructureWeathering weather{};
  };

private:
  struct Vertex {
    V3 pos, normal, data; // data = (aboveM, kind, dropBelowEaveM)
    float cavity;
  };
  struct MeshRange {
    GLint first = 0;
    GLsizei count = 0;
    V3 halfExtents{5.f, 4.f, 4.f};
  };

  GLuint vao = 0, vbo = 0;
  std::array<MeshRange, 4> ranges{};
  std::vector<PlacedInstance> placed;
  bool initialized = false;

  static inline const std::string vertexSrc = R"GLSL(#version 460 core
layout(location=0) in vec3 p;
layout(location=1) in vec3 n;
layout(location=2) in vec3 data;
layout(location=3) in float occluded;
invariant gl_Position;
uniform mat4 vp;
uniform vec3 anchor, axisX, axisY, axisZ;
uniform float scale;
out vec3 rel, normalW, localPos;
out float above, dropDist, cavity;
flat out int kind;
void main() {
  mat3 basis = mat3(axisX, axisY, axisZ);
  vec3 sp = p * scale;
  rel = anchor + basis * sp;
  localPos = sp;
  normalW = normalize(basis * n);
  above = max(.001, data.x * scale);
  kind = int(data.y + .5);
  dropDist = data.z >= 0. ? data.z * scale : -1.;
  cavity = occluded;
  gl_Position = vp * vec4(rel, 1.);
}
)GLSL";

  static inline const std::string solidVertSrc = R"GLSL(#version 460 core
layout(location=0) in vec3 p;
invariant gl_Position;
uniform mat4 vp;
uniform vec3 anchor, axisX, axisY, axisZ;
uniform float scale;
void main() {
  mat3 basis = mat3(axisX, axisY, axisZ);
  gl_Position = vp * vec4(anchor + basis * (p * scale), 1.);
}
)GLSL";

  static inline const std::string solidFragSrc = R"GLSL(#version 460 core
void main() {}
)GLSL";

  static inline const std::string fragmentSrc =
      std::string(R"GLSL(#version 460 core
layout(early_fragment_tests) in;
in vec3 rel, normalW, localPos;
in float above, dropDist, cavity;
flat in int kind;
layout(location=0) out vec4 color;
uniform vec3 gateAlong, gateAcross, materialOrigin, eyeInMaterial;
uniform vec3 windDir;
uniform vec4 weatherParams; // x=sandDepthM, y=dustFactor, z=mossFactor, w=runoffFactor
uniform float instanceAltitude, selectedHighlight;
uniform sampler2D outcropStone;
)GLSL") +
      gbuffer::outputs + pbrGLSL + skyProbeGLSL + shadowGLSL + farShadowGLSL +
      terrainLightGLSL + material_texture::stochasticGLSL + gateMaterialGLSL +
      weatheringGLSL + R"GLSL(
float outpostHash12(vec2 p) {
  vec3 p3 = fract(vec3(p.xyx) * .1031);
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.x + p3.y) * p3.z);
}
float outpostNoise2(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  vec2 u = f * f * (3. - 2. * f);
  return mix(mix(outpostHash12(i), outpostHash12(i + vec2(1., 0.)), u.x),
             mix(outpostHash12(i + vec2(0., 1.)), outpostHash12(i + vec2(1., 1.)), u.x), u.y);
}
float outpostFbm(vec2 p) {
  float v = 0., a = .5;
  mat2 rot = mat2(.8, .6, -.6, .8);
  for (int i = 0; i < 4; ++i) {
    v += a * outpostNoise2(p);
    p = rot * p * 2.07 + vec2(13.1, 7.7);
    a *= .5;
  }
  return v;
}
void main() {
  vec3 n = normalize(normalW);
  vec3 up = normalize(gateRadial);
  vec3 footRel = rel - up * above;
  float footprint = max(length(dFdx(rel)), length(dFdy(rel)));
  WeatherSample w = weatheringAt(
      SurfaceQuery(rel, n, up, above, footRel, kind, cavity, footprint), dropDist);

  // Non-tiling world-space triplanar coordinates for architectural materials
  // and biome weathering modulation.
  vec3 wp = eyeInMaterial + rel;
  vec3 aw = abs(n);
  aw = aw / max(1e-5, aw.x + aw.y + aw.z);
  float macroN = aw.x * outpostFbm(wp.zy * .42) +
                 aw.y * outpostFbm(wp.xz * .42) +
                 aw.z * outpostFbm(wp.xy * .42);
  float fineN = aw.x * outpostFbm(wp.zy * 2.35 + vec2(5.2, 1.9)) +
                aw.y * outpostFbm(wp.xz * 2.35 + vec2(5.2, 1.9)) +
                aw.z * outpostFbm(wp.xy * 2.35 + vec2(5.2, 1.9));

  // Base architectural PBR material (zero repeating grid patterns).
  vec3 albedo = vec3(.22);
  float rough = .78;
  float f0 = 1.0;
  if (kind == 3) {
    // Architectural precast basalt-concrete masonry with subtle stone grain
    // and horizontal board-formed / coursing variation.
    vec3 rockAlb = vec3(.20);
    float rockRough = .84;
    dikeSurface(localPos + vec3(19., 240., 31.), n, rockAlb, rockRough);
    vec3 concrete = mix(vec3(.24, .235, .225), vec3(.34, .325, .305), .45 * macroN + .55 * fineN);
    float course = smoothstep(.91, .98, abs(sin(localPos.y * 5.236)));
    albedo = mix(concrete, rockAlb * 1.15, .36) * (1. - .18 * course) * (1. - .24 * cavity);
    rough = clamp(mix(.76, rockRough, .45) + .08 * cavity, .52, .96);
  } else if (kind == 4) {
    // Weathered utilitarian composite / coated steel habitat cladding & roof.
    vec3 panelTint = mix(vec3(.31, .33, .34), vec3(.41, .40, .37), macroN);
    float panelJoint = smoothstep(.93, .99, abs(sin(localPos.x * 2.6))) +
                       smoothstep(.93, .99, abs(sin(localPos.z * 2.6)));
    albedo = panelTint * (1. - .14 * clamp(panelJoint, 0., 1.)) * (1. - .16 * cavity);
    // Painted terracotta/ochre expedition trim band near upper fascia
    float trim = smoothstep(3.45, 3.55, localPos.y) * (1. - smoothstep(3.85, 3.95, localPos.y));
    albedo = mix(albedo, vec3(.46, .20, .10) * (.85 + .30 * fineN), .78 * trim * (1. - step(.6, abs(dot(n, up)))));
    rough = clamp(.44 + .22 * fineN + .12 * cavity, .30, .82);
    f0 = 1.35;
  } else {
    // Dark tempered viewport glazing / photovoltaic array.
    albedo = vec3(.028, .042, .056);
    rough = .12;
    f0 = 1.85;
  }

  // Biome Environmental Weathering Inheritance (coupled with live WeatheringField):
  // 1) Desert windward sand & dust banking along lower masonry and base fillets.
  float cosUp = dot(n, up);
  vec3 nh = n - up * cosUp;
  float nhLen = length(nh);
  vec3 nhUnit = nhLen > 1e-4 ? nh / nhLen : vec3(0.);
  float plumb = 1. - smoothstep(.55, .90, abs(cosUp));
  float windward = nhLen > 1e-4 ? max(0., -dot(nhUnit, windDir)) : 0.;
  float sandDepth = weatherParams.x;
  if (sandDepth > .005 && kind != 0) {
    float bankH = sandDepth * 1.35 * (.24 + .76 * windward) * (1. + .38 * cavity) * (.82 + .36 * macroN);
    float edgeNoise = (fineN - .5) * .32 * bankH + (macroN - .5) * .20 * bankH;
    float biomeSand = (1. - smoothstep(.28 * bankH, bankH, above + edgeNoise)) *
                      smoothstep(.02, .14, bankH);
    // Ledges & flat aprons catch windblown sand grains too.
    float ledgeSand = smoothstep(.45, .90, cosUp) * (1. - smoothstep(.2, 1.8, above)) *
                      smoothstep(.30, .72, macroN) * min(1., sandDepth * .95);
    float totalBiomeSand = clamp(max(biomeSand, ledgeSand), 0., 1.);
    if (totalBiomeSand > w.sand) {
      w.sand = totalBiomeSand;
      w.grain = mix(w.grain, fineN, .65);
      w.fillet = max(w.fillet, (1. - smoothstep(0., .28 * bankH + .10, above)) * totalBiomeSand);
      w.bankNormal = normalize(.83867 * up + .54464 * (nhLen > 1e-4 ? nhUnit : -windDir));
    }
    float biomeDust = weatherParams.y * (.24 + .76 * max(0., cosUp) + .35 * windward) *
                      (.65 + .70 * fineN) * (1. + .40 * cavity);
    w.dust = max(w.dust, clamp(biomeDust, 0., .88));
  }

  // 2) Humid jungle/valley shaded moss along lower masonry, plinth joints & crevices.
  float mossStrength = weatherParams.z;
  if (mossStrength > .01 && kind != 0) {
    float shadeBias = 1. - .36 * meanSun(n);
    float baseBand = 1. - smoothstep(.22, 2.85, above + (macroN - .5) * .95);
    float jointMoss = smoothstep(.14, .46, cavity) * (1. - smoothstep(1.4, 4.4, above));
    float ledgeMoss = smoothstep(.38, .85, cosUp) * (1. - smoothstep(.5, 4.8, above)) * .68;
    float clumpMask = smoothstep(.20, .64, .55 * macroN + .45 * fineN + .24 * cavity);
    float kindWeight = kind == 3 ? 1.0 : .55;
    float biomeMoss = clamp(mossStrength * kindWeight * shadeBias *
                            max(max(baseBand * 1.0, jointMoss * .88), ledgeMoss) *
                            clumpMask * 1.35, 0., .94);
    w.moss = max(w.moss, biomeMoss);
    w.lichen = max(w.lichen, clamp(mossStrength * .45 * (1. - w.moss) *
                                   smoothstep(.45, .82, fineN) * (1. - smoothstep(.8, 4.6, above)), 0., .55));
  }

  // 3) Vertical rain runoff streaks descending from sloped roofs and overhanging eaves.
  float runoffStrength = weatherParams.w;
  if (runoffStrength > .02 && kind != 0) {
    vec3 down = faceDownhill(up, n);
    vec3 across = normalize(cross(n, down));
    float uRun = dot(wp, across);
    float vRun = dot(wp, down);
    float colA = outpostNoise2(vec2(uRun * 4.8, floor(uRun * 1.1) * .37));
    float colB = outpostNoise2(vec2(uRun * 11.5 + 3.1, vRun * .22));
    float streakCols = smoothstep(.46, .80, .62 * colA + .38 * colB);
    float eaveMask = 0.;
    if (dropDist >= 0. && plumb > .12) {
      eaveMask = plumb * exp(-dropDist * .38) * smoothstep(.0, .08, dropDist + .02);
    } else if (cosUp > .20 && cosUp < .95) {
      // Sloped roof panels carry delicate down-slope rain tracks.
      eaveMask = .60 * (1. - cosUp) * smoothstep(.20, .55, cosUp);
    }
    float biomeStreak = runoffStrength * eaveMask * streakCols;
    w.streakDarkening = max(w.streakDarkening, clamp(.52 * biomeStreak, 0., .56));
    w.wet = max(w.wet, clamp(.40 * biomeStreak * mossStrength, 0., .50));
    w.channel = max(w.channel, biomeStreak);
  }

  applyWeathering(albedo, rough, n, f0, w, kind);

  // Subtle architectural rim tint when selected in the Outpost Editor.
  vec3 view = normalize(-rel), h = normalize(view + sun);
  float nl = max(0., dot(n, sun)), nv = max(.001, dot(n, view)), a = max(.004, rough * rough);
  vec3 f0Col = vec3(.04 * f0);
  vec3 fresnel = fresnelSchlick(f0Col, max(0., dot(h, view)));
  vec3 direct = (albedo * (1. - fresnel) +
                 fresnel * PI * distributionGGX(max(dot(n, h), 0.), a) *
                     visibilityGGX(nv, nl, a)) * nl;
  vec3 lightCol = sunColorAt(up, instanceAltitude);
  vec3 radiance = direct * lightCol * terrainShadow(rel, n, up, instanceAltitude) +
                  surfaceAmbient(albedo, f0Col, rough, n, view, up, max(.42, 1. - .45 * cavity));
  if (w.humidity > .65 || weatherParams.z > .35) {
    float opening = canopyOpening(rel, up, sun);
    float groundView = .5 * (1. - dot(n, up));
    float hum = max(smoothstep(.65, .92, w.humidity), weatherParams.z * .85);
    radiance += albedo * vec3(.20, .28, .12) * groundView * hum *
                (skyIrradiance(up, up, sun) + lightCol * max(0., dot(up, sun)) * opening);
  }
  if (selectedHighlight > .01) {
    float rim = pow(1. - nv, 4.0);
    radiance += vec3(.12, .42, .58) * rim * selectedHighlight * .24;
  }
  storeMaterial(albedo, n, rough);
  color = vec4(radiance, 1.);
}
)GLSL";

  std::unique_ptr<Program> solid;
  std::unique_ptr<Program> shade;

  static Archetype classifyAsset(const std::string &asset) {
    auto has = [&](const char *sub) {
      return asset.find(sub) != std::string::npos;
    };
    if (has("tower") || has("relay") || has("beacon"))
      return Archetype::Tower;
    if (has("wall") || has("bastion") || has("retaining"))
      return Archetype::Wall;
    if (has("pad") || has("landing") || has("apron"))
      return Archetype::Pad;
    return Archetype::Hab;
  }

  static void appendBox(std::vector<Vertex> &out, V3 lo, V3 hi, float kind,
                        float cavity, float eaveHeight = -1.f) {
    for (int axis = 0; axis < 3; ++axis) {
      for (int side = 0; side < 2; ++side) {
        V3 n{};
        float sign = side ? 1.f : -1.f;
        if (axis == 0)
          n.x = sign;
        else if (axis == 1)
          n.y = sign;
        else
          n.z = sign;
        // Winding so outward normal matches cross(v1-v0, v2-v0).
        const std::array<int, 6> order =
            side ? std::array<int, 6>{0, 1, 3, 0, 3, 2}
                 : std::array<int, 6>{0, 3, 1, 0, 2, 3};
        for (int k : order) {
          std::array<int, 3> c{};
          c[axis] = side;
          c[(axis + 1) % 3] = k & 1;
          c[(axis + 2) % 3] = k >> 1;
          V3 p{c[0] ? hi.x : lo.x, c[1] ? hi.y : lo.y, c[2] ? hi.z : lo.z};
          float above = std::max(0.001f, p.y);
          float drop = (axis != 1 && eaveHeight > 0.f && p.y <= eaveHeight)
                           ? std::max(0.f, eaveHeight - p.y)
                           : -1.f;
          // Increase cavity slightly near base plinth seam for organic dirt/moss/sand
          float vCav = cavity + (axis != 1 && p.y < 0.85f ? .14f : 0.f);
          out.push_back({p, n, {above, kind, drop}, std::min(.85f, vCav)});
        }
      }
    }
  }

  static void appendQuad(std::vector<Vertex> &out, V3 a, V3 b, V3 c, V3 d,
                         float kind, float cavity, float eaveHeight = -1.f) {
    V3 n = unit(cross(b - a, c - a));
    auto push = [&](V3 p) {
      float above = std::max(0.001f, p.y);
      float drop = (std::abs(n.y) < .7f && eaveHeight > 0.f && p.y <= eaveHeight)
                       ? std::max(0.f, eaveHeight - p.y)
                       : -1.f;
      out.push_back({p, n, {above, kind, drop}, cavity});
    };
    push(a);
    push(b);
    push(c);
    push(a);
    push(c);
    push(d);
  }

  static void appendPitchedRoof(std::vector<Vertex> &out, float hx, float hz,
                                float yBase, float yRidge, float kind,
                                float cavity) {
    // Ridge runs along Z; left and right roof planes slope downward along +/-X.
    // Right slope (+X)
    appendQuad(out, {0.f, yRidge, -hz}, {0.f, yRidge, hz}, {hx, yBase, hz},
               {hx, yBase, -hz}, kind, cavity);
    // Left slope (-X)
    appendQuad(out, {-hx, yBase, -hz}, {-hx, yBase, hz}, {0.f, yRidge, hz},
               {0.f, yRidge, -hz}, kind, cavity);
    // Soffit underside
    appendQuad(out, {-hx, yBase, -hz}, {hx, yBase, -hz}, {hx, yBase, hz},
               {-hx, yBase, hz}, kind, std::min(.85f, cavity + .25f));
    // Front & back gable triangles
    auto pushTri = [&](V3 a, V3 b, V3 c) {
      V3 n = unit(cross(b - a, c - a));
      for (V3 p : {a, b, c})
        out.push_back({p, n, {std::max(.001f, p.y), kind, -1.f}, cavity});
    };
    pushTri({-hx, yBase, hz}, {hx, yBase, hz}, {0.f, yRidge, hz});
    pushTri({hx, yBase, -hz}, {-hx, yBase, -hz}, {0.f, yRidge, -hz});
  }

  static void appendCylinder(std::vector<Vertex> &out, V3 base, float rBot,
                             float rTop, float height, int segs, float kind,
                             float cavity) {
    for (int i = 0; i < segs; ++i) {
      float a0 = float(2. * pi * i / segs);
      float a1 = float(2. * pi * (i + 1) / segs);
      V3 p00{base.x + rBot * std::cos(a0), base.y, base.z + rBot * std::sin(a0)};
      V3 p10{base.x + rBot * std::cos(a1), base.y, base.z + rBot * std::sin(a1)};
      V3 p11{base.x + rTop * std::cos(a1), base.y + height,
             base.z + rTop * std::sin(a1)};
      V3 p01{base.x + rTop * std::cos(a0), base.y + height,
             base.z + rTop * std::sin(a0)};
      appendQuad(out, p00, p01, p11, p10, kind, cavity);
    }
  }

  void buildMeshes() {
    std::vector<Vertex> verts;
    auto record = [&](Archetype a, V3 halfExtents, auto fn) {
      GLint first = GLint(verts.size());
      fn(verts);
      ranges[size_t(a)] = {first, GLsizei(verts.size() - first), halfExtents};
    };

    // 1. Frontier Research Habitat ("outpost/hab")
    record(Archetype::Hab, {5.0f, 4.3f, 4.0f}, [](std::vector<Vertex> &v) {
      // Deep concrete/basalt foundation plinth & retaining skirt (grounds cleanly on slopes)
      appendBox(v, {-4.8f, -2.2f, -3.5f}, {4.8f, 0.80f, 3.5f}, 3.f, .24f, 4.25f);
      // Plinth bevel step & horizontal mortar band
      appendBox(v, {-4.45f, 0.80f, -3.15f}, {4.45f, 1.15f, 3.15f}, 3.f, .30f, 4.25f);
      // Main masonry/composite habitat body with overhanging roof drop height = 4.25 m
      appendBox(v, {-4.1f, 1.15f, -2.85f}, {4.1f, 3.20f, 2.85f}, 3.f, .16f, 4.25f);
      appendBox(v, {-4.05f, 3.20f, -2.80f}, {4.05f, 4.25f, 2.80f}, 4.f, .12f, 4.25f);
      // Six reinforced masonry corner & mid-span buttress piers (catch sand & moss)
      for (float bx : {-4.15f, 0.f, 4.15f}) {
        for (float bz : {-2.85f, 2.85f}) {
          appendBox(v, {bx - .48f, -2.0f, bz - .42f},
                    {bx + .48f, 3.95f, bz + .42f}, 3.f, .34f, 4.25f);
        }
      }
      // Front airlock vestibule & concrete entry steps
      appendBox(v, {-1.35f, -2.0f, 2.85f}, {1.35f, 3.25f, 4.15f}, 3.f, .28f, 3.35f);
      appendBox(v, {-1.55f, 3.25f, 2.85f}, {1.55f, 3.45f, 4.45f}, 4.f, .20f);
      appendBox(v, {-0.80f, 0.90f, 4.14f}, {0.80f, 2.75f, 4.22f}, 0.f, .35f);
      appendBox(v, {-1.25f, -1.2f, 4.15f}, {1.25f, 0.55f, 4.75f}, 3.f, .32f);
      appendBox(v, {-1.25f, -1.2f, 4.75f}, {1.25f, 0.28f, 5.25f}, 3.f, .32f);
      // Recessed side panoramic viewports with cantilevered rain-drip brow hoods
      for (float sx : {-4.12f, 4.12f}) {
        float x0 = sx < 0 ? sx - .06f : sx;
        float x1 = sx < 0 ? sx : sx + .06f;
        appendBox(v, {x0, 2.10f, -1.75f}, {x1, 3.05f, 1.75f}, 0.f, .42f);
        float hx0 = sx < 0 ? sx - .38f : sx - .04f;
        float hx1 = sx < 0 ? sx + .04f : sx + .38f;
        appendBox(v, {hx0, 3.05f, -1.95f}, {hx1, 3.20f, 1.95f}, 4.f, .18f);
      }
      // Back wall armored window & utility equipment module
      appendBox(v, {-2.2f, 2.15f, -2.91f}, {2.2f, 3.00f, -2.85f}, 0.f, .42f);
      appendBox(v, {-2.4f, 3.00f, -3.22f}, {2.4f, 3.16f, -2.84f}, 4.f, .18f);
      appendBox(v, {1.8f, -1.6f, -3.55f}, {3.6f, 2.15f, -2.85f}, 4.f, .36f, 4.25f);
      // Cantilevered sloped gabled roof (overhangs walls by 0.65 m)
      appendBox(v, {-4.85f, 4.18f, -3.55f}, {4.85f, 4.40f, 3.55f}, 4.f, .14f);
      appendPitchedRoof(v, 4.85f, 3.55f, 4.40f, 5.65f, 4.f, .10f);
      // Twin roof photovoltaic / radiator louver panels on sloped roof
      appendBox(v, {0.55f, 4.88f, -2.1f}, {3.35f, 5.02f, 2.1f}, 0.f, .18f);
      appendBox(v, {-3.35f, 4.88f, -2.1f}, {-0.55f, 5.02f, 2.1f}, 0.f, .18f);
      // Roof-mounted braced comms mast & telemetry dish
      appendBox(v, {-0.55f, 5.20f, -2.35f}, {0.55f, 5.85f, -1.25f}, 4.f, .22f);
      appendCylinder(v, {0.f, 5.85f, -1.80f}, 0.14f, 0.08f, 2.85f, 10, 4.f, .15f);
      appendCylinder(v, {0.f, 7.65f, -1.55f}, 0.62f, 0.18f, 0.42f, 12, 4.f, .12f);
    });

    // 2. Survey Relay Tower ("outpost/tower" / "outpost/relay")
    record(Archetype::Tower, {3.0f, 6.8f, 3.0f}, [](std::vector<Vertex> &v) {
      appendBox(v, {-2.9f, -2.2f, -2.9f}, {2.9f, 1.50f, 2.9f}, 3.f, .26f, 9.2f);
      appendBox(v, {-2.0f, 1.50f, -2.0f}, {2.0f, 6.90f, 2.0f}, 3.f, .20f, 9.2f);
      for (float sx : {-2.05f, 2.05f})
        for (float sz : {-2.05f, 2.05f})
          appendBox(v, {sx - .35f, -2.0f, sz - .35f},
                    {sx + .35f, 6.90f, sz + .35f}, 3.f, .34f, 9.2f);
      appendBox(v, {-2.6f, 6.90f, -2.6f}, {2.6f, 9.20f, 2.6f}, 4.f, .15f, 9.2f);
      appendBox(v, {-2.66f, 7.55f, -2.2f}, {2.66f, 8.65f, 2.2f}, 0.f, .35f);
      appendBox(v, {-2.2f, 7.55f, -2.66f}, {2.2f, 8.65f, 2.66f}, 0.f, .35f);
      appendPitchedRoof(v, 3.15f, 3.15f, 9.20f, 10.35f, 4.f, .12f);
      appendCylinder(v, {0.f, 10.30f, 0.f}, 0.16f, 0.06f, 3.4f, 10, 4.f, .15f);
    });

    // 3. Retaining Bastion / Perimeter Wall ("outpost/wall")
    record(Archetype::Wall, {1.4f, 2.0f, 6.2f}, [](std::vector<Vertex> &v) {
      appendBox(v, {-1.15f, -2.2f, -6.0f}, {1.15f, 0.75f, 6.0f}, 3.f, .26f, 3.15f);
      appendBox(v, {-0.88f, 0.75f, -5.9f}, {0.88f, 3.05f, 5.9f}, 3.f, .20f, 3.15f);
      for (float pz : {-5.5f, 0.f, 5.5f})
        appendBox(v, {-1.25f, -2.0f, pz - .55f}, {1.25f, 3.30f, pz + .55f}, 3.f,
                  .34f, 3.30f);
      appendPitchedRoof(v, 1.12f, 6.15f, 3.05f, 3.45f, 3.f, .16f);
    });

    // 4. Reinforced Landing Pad ("outpost/pad")
    record(Archetype::Pad, {6.5f, 1.0f, 6.5f}, [](std::vector<Vertex> &v) {
      appendBox(v, {-6.4f, -2.2f, -6.4f}, {6.4f, 0.42f, 6.4f}, 3.f, .22f);
      appendBox(v, {-5.8f, 0.42f, -5.8f}, {5.8f, 0.54f, 5.8f}, 4.f, .18f);
      for (float sx : {-5.9f, 5.9f})
        for (float sz : {-5.9f, 5.9f})
          appendBox(v, {sx - .45f, 0.42f, sz - .45f},
                    {sx + .45f, 1.35f, sz + .45f}, 4.f, .24f);
    });

    glCreateVertexArrays(1, &vao);
    glCreateBuffers(1, &vbo);
    glNamedBufferStorage(vbo, GLsizeiptr(verts.size() * sizeof(Vertex)),
                         verts.data(), 0);
    glVertexArrayVertexBuffer(vao, 0, vbo, 0, sizeof(Vertex));
    for (int i = 0; i < 3; ++i) {
      glEnableVertexArrayAttrib(vao, i);
      glVertexArrayAttribBinding(vao, i, 0);
      glVertexArrayAttribFormat(vao, i, 3, GL_FLOAT, GL_FALSE, i * sizeof(V3));
    }
    glEnableVertexArrayAttrib(vao, 3);
    glVertexArrayAttribBinding(vao, 3, 0);
    glVertexArrayAttribFormat(vao, 3, 1, GL_FLOAT, GL_FALSE, 3 * sizeof(V3));

    solid = buildProgram("outpost-structure-solid", solidVertSrc, solidFragSrc);
    shade = buildProgram("outpost-structure-shade", vertexSrc, fragmentSrc);
    initialized = true;
  }

  static Matrix viewProjection(const RenderFrame &f) {
    auto r = f.right, u = f.up, v = f.forward;
    Matrix view{
        {r.x, u.x, -v.x, 0, r.y, u.y, -v.y, 0, r.z, u.z, -v.z, 0, 0, 0, 0, 1}};
    return sceneProjection(f) * view;
  }

  void drawSolid(const RenderFrame &f, const Matrix &vp) {
    if (placed.empty())
      return;
    if (!initialized)
      buildMeshes();
    solid->use();
    solid->set("vp", vp);
    glBindVertexArray(vao);
    glDisable(GL_CULL_FACE);
    for (const auto &inst : placed) {
      solid->set("anchor", (inst.origin - f.eyeD).render());
      solid->set("axisX", inst.axisX.render());
      solid->set("axisY", inst.axisY.render());
      solid->set("axisZ", inst.axisZ.render());
      solid->set("scale", float(inst.scale));
      const auto &r = ranges[size_t(inst.archetype)];
      glDrawArrays(GL_TRIANGLES, r.first, r.count);
    }
    glBindVertexArray(0);
  }

public:
  StructureRenderer() = default;
  ~StructureRenderer() {
    if (vao)
      glDeleteVertexArrays(1, &vao);
    if (vbo)
      glDeleteBuffers(1, &vbo);
  }
  StructureRenderer(const StructureRenderer &) = delete;
  StructureRenderer &operator=(const StructureRenderer &) = delete;

  bool empty() const { return placed.empty(); }
  const std::vector<PlacedInstance> &instances() const { return placed; }

  void sync(const Manifest &manifest, const Geography &geo) {
    placed.clear();
    if (manifest.structures.empty())
      return;
    auto ground = [&](Axis d) { return geo.surfaceHeight(d); };
    placed.reserve(manifest.structures.size());
    for (const auto &s : manifest.structures) {
      SurfacePose sp = resolveStructurePose(s, ground);
      Axis radialUp = normalized(sp.position);
      double alt = std::sqrt(inner(sp.position, sp.position)) - double(radius);
      auto prov = geo.sample(radialUp.render());
      Archetype arch = classifyAsset(s.asset);
      PlacedInstance inst;
      inst.id = s.id;
      inst.archetype = arch;
      inst.origin = sp.position;
      inst.radialUp = radialUp;
      // Right-handed proper rotation basis: det(right, normal, -forward) = +1.
      // (resolveStructurePose computes right = forward x normal, so -forward
      // completes a right-handed basis where cross(axisX, axisY) = +axisZ.)
      inst.axisX = sp.right;
      inst.axisY = sp.normal;
      inst.axisZ = sp.forward * -1.;
      inst.scale = sp.scale;
      inst.altitude = alt;
      inst.halfExtents =
          arch == Archetype::Tower ? V3{3.0f, 6.8f, 3.0f}
          : arch == Archetype::Wall ? V3{1.4f, 2.0f, 6.2f}
          : arch == Archetype::Pad  ? V3{6.5f, 1.0f, 6.5f}
                                    : V3{5.0f, 4.3f, 4.0f};
      const auto &wm = geo.terrain.windMain;
      const auto &wc = geo.terrain.windCross;
      inst.weather = computeStructureWeathering(
          radialUp, prov.wet, prov.dry, V3{wm.x, wm.y, wm.z},
          V3{wc.x, wc.y, wc.z});
      placed.push_back(std::move(inst));
    }
  }

  // Ray-OBB selection test against placed structures in double precision.
  std::optional<std::string> pickStructure(Axis rayOrigin, Axis rayDir,
                                           double &outDist) const {
    Axis r = normalized(rayDir);
    std::optional<std::string> hitId;
    double best = 1e30;
    for (const auto &inst : placed) {
      Axis rel = rayOrigin - inst.origin;
      // Transform ray into instance local space
      double ox = inner(rel, inst.axisX);
      double oy = inner(rel, inst.axisY);
      double oz = inner(rel, inst.axisZ);
      double dx = inner(r, inst.axisX);
      double dy = inner(r, inst.axisY);
      double dz = inner(r, inst.axisZ);
      double hx = inst.halfExtents.x * inst.scale;
      double hy = inst.halfExtents.y * inst.scale;
      double hz = inst.halfExtents.z * inst.scale;
      double tmin = 0., tmax = best;
      auto slab = [&](double o, double d, double lo, double hi) {
        if (std::abs(d) < 1e-12)
          return o >= lo && o <= hi;
        double t0 = (lo - o) / d, t1 = (hi - o) / d;
        if (t0 > t1)
          std::swap(t0, t1);
        tmin = std::max(tmin, t0);
        tmax = std::min(tmax, t1);
        return tmin <= tmax;
      };
      if (slab(ox, dx, -hx, hx) && slab(oy, dy, -1.5 * inst.scale, 2.0 * hy) &&
          slab(oz, dz, -hz, hz) && tmin < best) {
        best = tmin;
        hitId = inst.id;
      }
    }
    if (hitId)
      outDist = best;
    return hitId;
  }

  void drawCasters(const RenderFrame &f, const Matrix &vp) {
    drawSolid(f, vp);
  }

  void drawDepth(const RenderFrame &f) {
    if (placed.empty())
      return;
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    drawSolid(f, viewProjection(f));
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
  }

  void draw(const RenderFrame &f, const SurfaceLighting &light, GLuint stone,
            GLuint relief, const std::string &selectedId = {}) {
    if (placed.empty())
      return;
    if (!initialized)
      buildMeshes();
    shade->use();
    light.apply(*shade, 9);
    shade->set("vp", viewProjection(f));
    shade->set("outcropStone", 5);
    shade->set("gateRelief", 8);
    glBindTextureUnit(5, stone);
    glBindTextureUnit(8, relief);
    glDepthFunc(GL_EQUAL);
    glDepthMask(GL_FALSE);
    glDisable(GL_CULL_FACE);
    glBindVertexArray(vao);
    for (const auto &inst : placed) {
      shade->set("anchor", (inst.origin - f.eyeD).render());
      shade->set("axisX", inst.axisX.render());
      shade->set("axisY", inst.axisY.render());
      shade->set("axisZ", inst.axisZ.render());
      shade->set("scale", float(inst.scale));
      shade->set("gateAlong", inst.axisX.render());
      shade->set("gateAcross", inst.axisZ.render());
      shade->set("gateRadial", inst.radialUp.render());
      shade->set("windDir", inst.weather.windDir.render());
      shade->set("weatherParams", inst.weather.sandDepthM,
                 inst.weather.dustFactor, inst.weather.mossFactor,
                 inst.weather.runoffFactor);
      shade->set("instanceAltitude", float(inst.altitude));
      shade->set("selectedHighlight", inst.id == selectedId ? 1.f : 0.f);
      const auto &r = ranges[size_t(inst.archetype)];
      glDrawArrays(GL_TRIANGLES, r.first, r.count);
    }
    glBindVertexArray(0);
    glDepthMask(GL_TRUE);
    glDepthFunc(sceneDepthFunc(f));
  }
};

} // namespace planet::outpost
