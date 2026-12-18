#pragma once
#include "mining_operations.hpp"
#include "planet_surface_shaders.hpp"
#include "planet_voxel_mesh.hpp"
#include "scout_hud.hpp"
#include "tailings_water_solver.hpp"
#include <GL/glew.h>
#include <array>
#include <cmath>
#include <vector>

namespace planet::strip_mining {

inline constexpr char machineVertexGLSL[] = R"(#version 460 core
layout(location=0) in vec3 p;
layout(location=1) in vec3 norm;
layout(location=2) in vec4 matData; // rgb = albedo/emissive, a = roughness (<0 means emissive)
uniform mat4 vp;
uniform vec3 origin, rightVec, upVec, fwdVec;
out vec3 rel, worldN;
out vec4 matOut;
void main() {
  mat3 basis = mat3(rightVec, upVec, fwdVec);
  worldN = normalize(basis * norm);
  rel = origin + basis * p;
  matOut = matData;
  gl_Position = vp * vec4(rel, 1.);
}
)";

inline const std::string machineFragmentGLSL =
    std::string("#version 460 core\n") + pbrGLSL + skyProbeGLSL + shadowGLSL +
    farShadowGLSL + terrainLightGLSL + R"(
in vec3 rel, worldN;
in vec4 matOut;
uniform vec3 radial;
uniform float altitude;
layout(location=0) out vec4 color;
layout(location=2) out vec4 materialAlbedo;
void main() {
  materialAlbedo = vec4(0.);
  vec3 n = normalize(worldN);
  if (!gl_FrontFacing) n = -n;
  vec3 v = normalize(-rel);
  if (matOut.a < 0.) {
    color = vec4(matOut.rgb, 1.);
    return;
  }
  vec3 albedo = matOut.rgb;
  float rough = clamp(matOut.a, .12, .96);
  float metallic = smoothstep(.18, .35, .55 - rough) * .45;
  vec3 f0 = mix(vec3(.04), albedo, metallic);
  vec3 diffAlb = albedo * (1. - metallic);
  vec3 h = normalize(v + sun);
  float a = rough * rough;
  float nl = max(0., dot(n, sun));
  float nv = max(.001, dot(n, v));
  vec3 F = fresnelSchlick(f0, max(0., dot(v, h)));
  vec3 direct = (diffAlb * (1. - F) + F * PI * distributionGGX(max(dot(n, h), 0.), a) * visibilityGGX(nv, nl, a)) * nl;
  float shad = terrainShadow(rel, n, radial, altitude);
  vec3 lit = direct * sunColorAt(radial, altitude) * shad;
  vec3 amb = surfaceAmbient(diffAlb, f0, rough, n, v, radial, .82);
  color = vec4(lit + amb, 1.);
}
)";

inline constexpr char machineShadowVertexGLSL[] = R"(#version 460 core
layout(location=0) in vec3 p;
uniform mat4 vp;
uniform vec3 origin, rightVec, upVec, fwdVec;
void main() {
  mat3 basis = mat3(rightVec, upVec, fwdVec);
  gl_Position = vp * vec4(origin + basis * p, 1.);
}
)";

inline constexpr char machineShadowFragmentGLSL[] = R"(#version 460 core
void main() {}
)";

inline constexpr char quarryWaterVertexGLSL[] = R"(#version 460 core
layout(location=0) in vec2 localXZ;
uniform mat4 vp;
uniform vec3 origin, eastVec, northVec, radial;
uniform vec2 radii;
out vec3 rel;
out vec2 worldXZ;
void main() {
  vec2 m = localXZ * radii;
  worldXZ = m;
  // Account for planetary sphere curvature across the pit diameter.
  float drop = dot(m, m) / (2. * WORLD_RADIUS_M);
  rel = origin + eastVec * m.x + northVec * m.y - radial * drop;
  gl_Position = vp * vec4(rel, 1.);
}
)";

inline const std::string quarryWaterFragmentGLSL =
    std::string("#version 460 core\n") + pbrGLSL + skyProbeGLSL + shadowGLSL +
    farShadowGLSL + terrainLightGLSL + R"(
in vec3 rel;
in vec2 worldXZ;
uniform vec3 radial, eastVec, northVec, forwardDir;
uniform float waterAlt, nearZ, simTime;
layout(binding=22) uniform sampler2D opaqueDepth;
layout(binding=23) uniform sampler2D opaqueColor;
layout(location=0) out vec4 color;

float hash21(vec2 p) {
  p = fract(p * vec2(.1031, .1030));
  p += dot(p, p.yx + 33.33);
  return fract((p.x + p.y) * p.y);
}
float vnoise(vec2 p) {
  vec2 i = floor(p), f = p - i;
  f = f * f * (3. - 2. * f);
  return mix(mix(hash21(i), hash21(i + vec2(1., 0.)), f.x),
             mix(hash21(i + vec2(0., 1.)), hash21(i + vec2(1., 1.)), f.x), f.y);
}
float waveHeight(vec2 p, float t) {
  mat2 r1 = mat2(.82, -.57, .57, .82);
  mat2 r2 = mat2(.48, .88, -.88, .48);
  vec2 p1 = r1 * p * .21 + vec2(t * .18, -t * .11);
  vec2 p2 = r2 * p * .53 + vec2(-t * .26, t * .19);
  vec2 p3 = p * 1.18 + vec2(t * .34, t * .28);
  return .52 * vnoise(p1) + .31 * vnoise(p2) + .17 * vnoise(p3);
}

void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  float rawDepth = texelFetch(opaqueDepth, px, 0).r;
  float surfaceFwd = dot(rel, forwardDir);
  if (surfaceFwd <= nearZ) discard;
  float bedFwd = rawDepth > 0. ? nearZ / rawDepth : 1.e6;
  if (bedFwd <= surfaceFwd + .01) discard;
  vec3 viewDir = normalize(-rel);
  float rayScale = max(.12, dot(-viewDir, forwardDir));
  float rayDist = (bedFwd - surfaceFwd) / rayScale;
  float colDepth = rayDist * max(.14, abs(dot(viewDir, radial)));
  if (colDepth <= .015) discard;

  // Multi-scale non-tiling capillary ripples on sheltered quarry lake.
  float eps = .14;
  float h0 = waveHeight(worldXZ, simTime);
  float hx = waveHeight(worldXZ + vec2(eps, 0.), simTime) - h0;
  float hz = waveHeight(worldXZ + vec2(0., eps), simTime) - h0;
  float calmAtten = smoothstep(.04, 1.4, colDepth);
  float rippleAmp = .042 * calmAtten;
  vec3 n = normalize(radial - eastVec * (hx / eps * rippleAmp) - northVec * (hz / eps * rippleAmp));

  float nv = clamp(dot(n, viewDir), .001, 1.);
  float fresnel = .02 + .98 * pow(1. - nv, 5.);
  vec3 sunCol = sunColorAt(radial, waterAlt);
  float shad = terrainShadow(rel, n, radial, waterAlt);
  vec3 skyCol = skyIrradiance(radial, radial, sun);

  // Subtle screen-space refraction of submerged rock benches.
  ivec2 texSz = textureSize(opaqueColor, 0);
  ivec2 refractPx = clamp(px + ivec2(vec2(hx, hz) * 14. * calmAtten), ivec2(0), texSz - ivec2(1));
  float refDepth = texelFetch(opaqueDepth, refractPx, 0).r;
  vec3 bedCol = (refDepth > 0. && nearZ / refDepth > surfaceFwd + .02)
                    ? texelFetch(opaqueColor, refractPx, 0).rgb
                    : texelFetch(opaqueColor, px, 0).rgb;

  // Mineral-rich turquoise quarry water optical absorption & volume scatter.
  vec3 sigma = vec3(.44, .165, .135);
  vec3 transmit = exp(-sigma * colDepth);
  vec3 deepTint = vec3(.018, .125, .145) * (skyCol * 1.15 + sunCol * (.28 + .42 * shad) * max(0., dot(radial, sun)));
  vec3 body = bedCol * transmit + deepTint * (1. - transmit);

  vec3 reflDir = reflect(-viewDir, n);
  float reflUp = max(.04, dot(reflDir, radial));
  vec3 reflSky = mix(skyIrradiance(reflDir, radial, sun) * 1.15,
                     skyIrradiance(radial, radial, sun) * .65, smoothstep(.05, .55, reflUp));
  vec3 halfway = normalize(viewDir + sun);
  float rough = .085;
  float a = rough * rough;
  float nl = max(0., dot(n, sun));
  float spec = distributionGGX(max(0., dot(n, halfway)), a) * visibilityGGX(nv, nl, a) * nl;
  vec3 glint = sunCol * shad * spec * .35;

  // Subtle mineral shoreline contact line along submerged bench edges.
  float shore = (1. - smoothstep(.02, .32, colDepth)) * (.45 + .55 * vnoise(worldXZ * 2.1));
  vec3 foamCol = vec3(.72, .77, .74) * (skyCol * .9 + sunCol * (.35 + .65 * shad) * max(0., dot(radial, sun)));

  vec3 waterRgb = mix(body, reflSky, fresnel) + glint;
  waterRgb = mix(waterRgb, foamCol, shore * .42);
  float edgeAlpha = smoothstep(.015, .14, colDepth);
  color = vec4(mix(bedCol, waterRgb, edgeAlpha), 1.);
}
)";

// Screen-space wet silt & turbid runoff stain pass projected onto terrain and
// voxel slopes inundated by the real shallow-water Tailings Dam breach wave.
inline constexpr char siltStainVertexGLSL[] = R"(#version 460 core
void main() {
  vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2. - 1.;
  gl_Position = vec4(p, 0., 1.);
}
)";

inline constexpr char siltStainFragmentGLSL[] = R"(#version 460 core
uniform vec3 forwardDir, rightDir, upDir;
uniform float tanX, tanY, jitterX, jitterY, nearZ;
uniform vec3 gridOriginRel, gridEast, gridNorth;
uniform float cellSize, halfExtent, damCrestX;
layout(binding=22) uniform sampler2D opaqueDepth;
layout(binding=23) uniform sampler2D opaqueColor;
layout(binding=24) uniform sampler2D tailingsState;
layout(binding=25) uniform sampler2D tailingsAge;
layout(location=0) out vec4 color;

float hash21(vec2 p) {
  p = fract(p * vec2(.1031, .1030));
  p += dot(p, p.yx + 33.33);
  return fract((p.x + p.y) * p.y);
}
float vnoise(vec2 p) {
  vec2 i = floor(p), f = p - i;
  f = f * f * (3. - 2. * f);
  return mix(mix(hash21(i), hash21(i + vec2(1., 0.)), f.x),
             mix(hash21(i + vec2(0., 1.)), hash21(i + vec2(1., 1.)), f.x), f.y);
}

void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  float rawDepth = texelFetch(opaqueDepth, px, 0).r;
  if (rawDepth <= 1e-6) discard;
  ivec2 texSz = textureSize(opaqueDepth, 0);
  vec2 ndc = (gl_FragCoord.xy / vec2(texSz)) * 2. - 1. - vec2(jitterX, jitterY);
  vec3 ray = forwardDir + rightDir * (ndc.x * tanX) + upDir * (ndc.y * tanY);
  vec3 groundRel = ray * (nearZ / rawDepth);
  vec3 q = groundRel - gridOriginRel;
  vec2 m = vec2(dot(q, gridEast), dot(q, gridNorth));
  float edgeDist = max(abs(m.x), abs(m.y));
  if (edgeDist >= halfExtent - 6.) discard;

  vec2 uv = (m / cellSize) / 512.;
  float ageC = textureLod(tailingsAge, uv, 0.).r;
  float depthC = textureLod(tailingsState, uv, 0.).r;
  // Capillary fringe & splash zone around flooded channel and breach walls.
  float du = 3.2 / 512.;
  float ageMin = ageC;
  float depthMax = depthC;
  vec2 offs[4] = vec2[](vec2(du, 0.), vec2(-du, 0.), vec2(0., du), vec2(0., -du));
  for (int i = 0; i < 4; ++i) {
    ageMin = min(ageMin, textureLod(tailingsAge, uv + offs[i], 0.).r);
    depthMax = max(depthMax, textureLod(tailingsState, uv + offs[i], 0.).r);
  }
  float du2 = 7.0 / 512.;
  float ageWide = ageMin;
  for (int i = 0; i < 4; ++i)
    ageWide = min(ageWide, textureLod(tailingsAge, uv + offs[i] * (du2 / du), 0.).r);

  if (ageWide > 17500. && depthMax < .015) discard;

  float edgeFade = 1. - smoothstep(halfExtent - 28., halfExtent - 6., edgeDist);
  float wetCore = max(1. - smoothstep(0., 16000., ageC), smoothstep(.01, .08, depthC));
  float wetRim = (1. - smoothstep(0., 16000., ageMin)) * .82;
  float wetSplash = (1. - smoothstep(0., 16000., ageWide)) * .48;
  // Non-tiling downhill silt-runoff streaks elongated along valley discharge axis (+X).
  mat2 rot = mat2(.96, -.28, .28, .96);
  vec2 streakP = rot * vec2(m.x * .065, m.y * .42);
  float n1 = vnoise(streakP);
  float n2 = vnoise(vec2(m.x * .16, m.y * 1.15) + vec2(4.7, 1.9));
  float rill = smoothstep(.26, .82, .58 * n1 + .42 * n2);
  float downstream = smoothstep(damCrestX - 18., damCrestX + 6., m.x);

  float stain = clamp(max(wetCore, max(wetRim * (.55 + .45 * rill),
                                       wetSplash * rill * (.45 + .55 * downstream))),
                      0., 1.) * edgeFade;
  if (stain <= .005) discard;

  vec3 baseCol = texelFetch(opaqueColor, px, 0).rgb;
  // Dark wet mineral-silt saturation + warm ochre-clay sediment deposit fringe.
  vec3 wetDark = baseCol * mix(vec3(.44, .41, .34), vec3(.32, .29, .22), rill);
  float rimBand = clamp((wetRim + wetSplash) * (1. - wetCore * .85), 0., 1.);
  vec3 siltDeposit = mix(wetDark, baseCol * vec3(.62, .54, .38), .45 * rimBand * (.4 + .6 * n1));
  color = vec4(mix(baseCol, siltDeposit, stain * .90), 1.);
}
)";

// Displaced 3D turbid mineral tailings slurry & dam-breach valley flood wave.
inline constexpr char tailingsWaterVertexGLSL[] = R"(#version 460 core
uniform mat4 vp;
uniform vec3 gridOriginRel, gridEast, gridNorth, gridAnchor;
uniform float cellSize, planeAlt;
uniform int gridDivs;
layout(binding=24) uniform sampler2D tailingsState;
layout(binding=26) uniform sampler2D tailingsSurface;
layout(binding=27) uniform sampler2D tailingsShape;
out vec3 rel;
out vec2 gridM;
out vec2 gridUV;
void main() {
  const ivec2 corner[6] = ivec2[](ivec2(0,0), ivec2(1,0), ivec2(1,1),
                                  ivec2(0,0), ivec2(1,1), ivec2(0,1));
  int cellId = gl_VertexID / 6;
  int ix = cellId % gridDivs;
  int iz = cellId / gridDivs;
  vec2 pCell = (vec2(ivec2(ix, iz) + corner[gl_VertexID % 6]) / float(gridDivs) - .5) * 512.;
  gridM = pCell * cellSize;
  gridUV = pCell / 512.;
  float stage = textureLod(tailingsSurface, gridUV, 0.).r;
  // Extend wet-edge boundary vertices horizontally into sloping banks at the
  // neighbor's exact stage so hardware depth + opaqueDepth clip sub-pixel crisp!
  if (stage <= .01) {
    float du = 1. / 512.;
    float sMax = max(max(textureLod(tailingsSurface, gridUV + vec2(du, 0.), 0.).r,
                         textureLod(tailingsSurface, gridUV - vec2(du, 0.), 0.).r),
                     max(textureLod(tailingsSurface, gridUV + vec2(0., du), 0.).r,
                         textureLod(tailingsSurface, gridUV - vec2(0., du), 0.).r));
    if (sMax > .01)
      stage = sMax;
  }
  float drop = dot(gridM, gridM) / (2. * WORLD_RADIUS_M);
  float alt = planeAlt + stage;
  rel = gridOriginRel + gridEast * gridM.x + gridNorth * gridM.y + gridAnchor * (alt - drop);
  gl_Position = vp * vec4(rel, 1.);
}
)";

inline const std::string tailingsWaterFragmentGLSL =
    std::string("#version 460 core\n") + pbrGLSL + skyProbeGLSL + shadowGLSL +
    farShadowGLSL + terrainLightGLSL + R"(
in vec3 rel;
in vec2 gridM;
in vec2 gridUV;
uniform vec3 gridAnchor, gridEast, gridNorth, forwardDir;
uniform float planeAlt, nearZ, simTime, damCrestX;
layout(binding=22) uniform sampler2D opaqueDepth;
layout(binding=23) uniform sampler2D opaqueColor;
layout(binding=24) uniform sampler2D tailingsState;
layout(binding=26) uniform sampler2D tailingsSurface;
layout(binding=27) uniform sampler2D tailingsShape;
layout(location=0) out vec4 color;

float hash21(vec2 p) {
  p = fract(p * vec2(.1031, .1030));
  p += dot(p, p.yx + 33.33);
  return fract((p.x + p.y) * p.y);
}
float vnoise(vec2 p) {
  vec2 i = floor(p), f = p - i;
  f = f * f * (3. - 2. * f);
  return mix(mix(hash21(i), hash21(i + vec2(1., 0.)), f.x),
             mix(hash21(i + vec2(0., 1.)), hash21(i + vec2(1., 1.)), f.x), f.y);
}
float fbm2(vec2 p) {
  mat2 r = mat2(.8, -.6, .6, .8);
  float v = 0., a = .5;
  for (int i = 0; i < 3; ++i) {
    v += a * vnoise(p);
    p = r * p * 2.07 + vec2(7.3, 3.1);
    a *= .5;
  }
  return v;
}
// Dual-phase short-cycle flow-advected noise (zero marble shear stretching!).
float flowFbm(vec2 p, vec2 vel, float freq, float t) {
  const float cycle = 2.4;
  float ta = fract(t / cycle);
  float tb = fract(ta + .5);
  float blend = abs(2. * ta - 1.);
  vec2 d = vel * cycle;
  float a = fbm2((p - d * (ta - .5)) * freq);
  float b = fbm2((p - d * (tb - .5)) * freq + vec2(11.3, 5.7));
  return mix(a, b, blend);
}
float rippleH(vec2 p, vec2 vel, float t) {
  const float cycle = 2.2;
  float ta = fract(t / cycle);
  float tb = fract(ta + .5);
  float blend = abs(2. * ta - 1.);
  vec2 d = vel * cycle * .75;
  mat2 r1 = mat2(.84, -.54, .54, .84);
  mat2 r2 = mat2(.46, .89, -.89, .46);
  vec2 pa = p - d * (ta - .5);
  vec2 pb = p - d * (tb - .5) + vec2(6.1, -4.3);
  float ha = .50 * vnoise(r1 * pa * .32 + vec2(t * .30, -t * .18)) +
             .32 * vnoise(r2 * pa * .82 + vec2(-t * .42, t * .33)) +
             .18 * vnoise(pa * 1.95 + vec2(t * .55, t * .38));
  float hb = .50 * vnoise(r1 * pb * .32 + vec2(t * .30, -t * .18)) +
             .32 * vnoise(r2 * pb * .82 + vec2(-t * .42, t * .33)) +
             .18 * vnoise(pb * 1.95 + vec2(t * .55, t * .38));
  return mix(ha, hb, blend);
}

void main() {
  vec4 st = texture(tailingsState, gridUV);
  vec4 sf = texture(tailingsSurface, gridUV);
  vec4 sh = texture(tailingsShape, gridUV);
  float depth = st.r;
  if (depth < .022 || sh.a < .12) discard;

  ivec2 px = ivec2(gl_FragCoord.xy);
  float rawDepth = texelFetch(opaqueDepth, px, 0).r;
  float surfaceFwd = dot(rel, forwardDir);
  if (surfaceFwd <= nearZ) discard;
  float bedFwd = rawDepth > 0. ? nearZ / rawDepth : 1.e6;
  if (bedFwd <= surfaceFwd + .005) discard;

  vec3 viewDir = normalize(-rel);
  float rayScale = max(.12, dot(-viewDir, forwardDir));
  float rayDist = (bedFwd - surfaceFwd) / rayScale;
  float colDepth = max(depth, rayDist * max(.14, abs(dot(viewDir, gridAnchor))));

  vec2 vel = sf.gb;
  float speed = length(vel);
  float froude = speed / sqrt(WORLD_GRAVITY * max(.04, depth));

  // Solver wave slope + dual-phase flow-advected capillary/turbulent ripples.
  float eps = .16;
  float h0 = rippleH(gridM, vel, simTime);
  float hx = rippleH(gridM + vec2(eps, 0.), vel, simTime) - h0;
  float hz = rippleH(gridM + vec2(0., eps), vel, simTime) - h0;
  float chop = clamp(.052 + .062 * min(speed, 4.5), .04, .28);
  vec2 slope = sh.rg * 1.55 + vec2(hx, hz) / eps * chop;
  vec3 n = normalize(gridAnchor - gridEast * slope.x - gridNorth * slope.y);

  float nv = clamp(dot(n, viewDir), .001, 1.);
  float fresnel = .02 + .98 * pow(1. - nv, 5.);
  float waterAlt = planeAlt + sf.r;
  vec3 sunCol = sunColorAt(gridAnchor, waterAlt);
  float shad = terrainShadow(rel, n, gridAnchor, waterAlt);
  vec3 skyCol = skyIrradiance(gridAnchor, gridAnchor, sun);
  float nlUp = max(0., dot(gridAnchor, sun));
  vec3 lightSum = skyCol * 1.05 + sunCol * (.32 + .58 * shad) * nlUp;

  vec3 bedCol = texelFetch(opaqueColor, px, 0).rgb;

  // Physically grounded turbid mineral tailings optical response:
  // - Calm pond behind dam: murky mineral ochre-teal / slate-olive slurry.
  // - Flood surge through breach & valley: glossy dark silt-brown/ochre mudwater
  //   with aerated white-tan foam strictly at turbulent hydraulic jumps & crests.
  float plume = flowFbm(gridM, vel * .35, .055, simTime);
  float surgeMix = clamp(smoothstep(.65, 2.8, speed) * .75 +
                         .40 * smoothstep(damCrestX - 4., damCrestX + 22., gridM.x),
                         0., 1.);
  vec3 calmTailings = mix(vec3(.062, .148, .132), vec3(.195, .172, .086),
                          smoothstep(.28, .76, plume));
  vec3 surgeSlurry = mix(vec3(.135, .104, .064), vec3(.215, .158, .092),
                         smoothstep(.25, .78, plume));
  vec3 scatterAlb = mix(calmTailings, surgeSlurry, surgeMix);

  vec3 sigma = mix(vec3(1.65, 1.42, 2.02), vec3(3.10, 2.75, 3.45), surgeMix);
  vec3 transmit = exp(-sigma * colDepth);
  vec3 body = bedCol * transmit + (scatterAlb * lightSum) * (1. - transmit);

  vec3 reflDir = reflect(-viewDir, n);
  float reflUp = max(.04, dot(reflDir, gridAnchor));
  vec3 reflSky = mix(skyIrradiance(reflDir, gridAnchor, sun) * 1.08,
                     skyIrradiance(gridAnchor, gridAnchor, sun) * .62,
                     smoothstep(.05, .55, reflUp));
  vec3 halfway = normalize(viewDir + sun);
  float rough = mix(.095, .185, surgeMix);
  float a = rough * rough;
  float nl = max(0., dot(n, sun));
  float spec = distributionGGX(max(0., dot(n, halfway)), a) * visibilityGGX(nv, nl, a) * nl;
  vec3 glint = sunCol * shad * spec * mix(.38, .28, surgeMix);

  // Crisp lacy foam concentrated at the breach cascade, wave crests, & banks.
  float fineLace = flowFbm(gridM, vel * .65, .62, simTime);
  float streakLace = flowFbm(vec2(gridM.x * .22, gridM.y * .95), vel * .45, .55, simTime);
  float crestCurve = smoothstep(.18, .95, abs(sh.b));
  float breachZone = 1. - smoothstep(14., 46., abs(gridM.x - (damCrestX + 10.)));
  float energy = clamp(sf.a * .85 + smoothstep(.85, 1.85, froude) * .52 +
                       crestCurve * .55 + breachZone * smoothstep(.5, 2.2, speed) * .45,
                       0., 1.);
  float turbFoam = energy * smoothstep(.46, .78, .55 * fineLace + .45 * streakLace);
  float shoreScum = (1. - smoothstep(.022, .26, depth)) * smoothstep(.35, .76, fineLace) * .55;
  float totalFoam = clamp(max(turbFoam * .82, shoreScum), 0., .84);
  vec3 foamCol = mix(vec3(.76, .73, .64), vec3(.72, .65, .52), surgeMix) *
                 (skyCol * .95 + sunCol * (.35 + .65 * shad) * nlUp);

  vec3 waterRgb = mix(body, reflSky, fresnel * mix(.88, .72, surgeMix)) + glint;
  waterRgb = mix(waterRgb, foamCol, totalFoam);
  float edgeAlpha = smoothstep(.022, .12, depth);
  color = vec4(mix(bedCol, waterRgb, edgeAlpha), 1.);
}
)";

class StripMineRenderer {
  struct Vertex {
    V3 p, n;
    float r, g, b, rough;
  };
  struct MeshBuffer {
    GLuint vao = 0, vbo = 0;
    GLsizei count = 0;
    ~MeshBuffer() {
      if (vbo)
        glDeleteBuffers(1, &vbo);
      if (vao)
        glDeleteVertexArrays(1, &vao);
    }
    void upload(const std::vector<Vertex> &verts) {
      count = GLsizei(verts.size());
      if (!count)
        return;
      if (!vao) {
        glCreateVertexArrays(1, &vao);
        glCreateBuffers(1, &vbo);
        glVertexArrayVertexBuffer(vao, 0, vbo, 0, sizeof(Vertex));
        glEnableVertexArrayAttrib(vao, 0);
        glVertexArrayAttribFormat(vao, 0, 3, GL_FLOAT, GL_FALSE, offsetof(Vertex, p));
        glVertexArrayAttribBinding(vao, 0, 0);
        glEnableVertexArrayAttrib(vao, 1);
        glVertexArrayAttribFormat(vao, 1, 3, GL_FLOAT, GL_FALSE, offsetof(Vertex, n));
        glVertexArrayAttribBinding(vao, 1, 0);
        glEnableVertexArrayAttrib(vao, 2);
        glVertexArrayAttribFormat(vao, 2, 4, GL_FLOAT, GL_FALSE, offsetof(Vertex, r));
        glVertexArrayAttribBinding(vao, 2, 0);
      }
      glNamedBufferData(vbo, GLsizeiptr(verts.size() * sizeof(Vertex)),
                        verts.data(), GL_STATIC_DRAW);
    }
  };

  struct InstanceDraw {
    const MeshBuffer *mesh = nullptr;
    Axis pos{};
    Axis right{}, up{}, fwd{};
  };

  Program machineProg{machineVertexGLSL, machineFragmentGLSL.c_str()};
  Program shadowProg{machineShadowVertexGLSL, machineShadowFragmentGLSL};
  Program waterProg{quarryWaterVertexGLSL, quarryWaterFragmentGLSL.c_str()};
  Program siltStainProg{siltStainVertexGLSL, siltStainFragmentGLSL};
  Program tailingsWaterProg{tailingsWaterVertexGLSL,
                            tailingsWaterFragmentGLSL.c_str()};

  MeshBuffer excavatorBaseMesh, excavatorArmMesh;
  MeshBuffer truckLoadedMesh, truckEmptyMesh;
  MeshBuffer conveyorMesh, pumpOnMesh, pumpOffMesh;
  MeshBuffer damBeaconIntactMesh, damBeaconSeepMesh, damBeaconBreachMesh;
  MeshBuffer slurrySpigotMesh;
  GLuint waterVao = 0, waterVbo = 0, emptyVao = 0;
  GLsizei waterVerts = 0;
  orbital_scout::ScoutHudRenderer hudInk;

  static void pushQuad(std::vector<Vertex> &out, V3 a, V3 b, V3 c, V3 d,
                       V3 col, float rough) {
    V3 n = unit(cross(b - a, c - a));
    auto emit = [&](V3 p) { out.push_back({p, n, col.x, col.y, col.z, rough}); };
    emit(a);
    emit(b);
    emit(c);
    emit(a);
    emit(c);
    emit(d);
  }

  static void pushBox(std::vector<Vertex> &out, V3 center, V3 half, V3 col,
                      float rough) {
    V3 p[8];
    for (int i = 0; i < 8; ++i)
      p[i] = {center.x + (i & 1 ? half.x : -half.x),
              center.y + (i & 2 ? half.y : -half.y),
              center.z + (i & 4 ? half.z : -half.z)};
    // Outward CCW faces in right-handed (X=right, Y=up, Z=fwd) space.
    pushQuad(out, p[0], p[2], p[3], p[1], col, rough); // -Z
    pushQuad(out, p[4], p[5], p[7], p[6], col, rough); // +Z
    pushQuad(out, p[0], p[1], p[5], p[4], col, rough); // -Y
    pushQuad(out, p[2], p[6], p[7], p[3], col, rough); // +Y
    pushQuad(out, p[0], p[4], p[6], p[2], col, rough); // -X
    pushQuad(out, p[1], p[3], p[7], p[5], col, rough); // +X
  }

  static void pushStrut(std::vector<Vertex> &out, V3 a, V3 b, float halfW,
                        float halfH, V3 col, float rough) {
    V3 d = b - a;
    if (dot(d, d) < 1e-8f)
      return;
    V3 ax = unit(d);
    V3 ref = std::abs(ax.y) < .92f ? V3{0, 1, 0} : V3{1, 0, 0};
    V3 rt = unit(cross(ax, ref)) * halfW;
    V3 up = unit(cross(rt, ax)) * halfH;
    V3 p[8];
    for (int i = 0; i < 8; ++i)
      p[i] = (i & 4 ? b : a) + rt * (i & 1 ? 1.f : -1.f) +
             up * (i & 2 ? 1.f : -1.f);
    pushQuad(out, p[0], p[2], p[3], p[1], col, rough);
    pushQuad(out, p[4], p[5], p[7], p[6], col, rough);
    pushQuad(out, p[0], p[1], p[5], p[4], col, rough);
    pushQuad(out, p[2], p[6], p[7], p[3], col, rough);
    pushQuad(out, p[0], p[4], p[6], p[2], col, rough);
    pushQuad(out, p[1], p[3], p[7], p[5], col, rough);
  }

  // Octagonal wheel aligned along X axis (axle along X).
  static void pushWheel(std::vector<Vertex> &out, V3 center, float radiusW,
                        float halfWidth, V3 tireCol, V3 hubCol) {
    constexpr int segs = 12;
    for (int i = 0; i < segs; ++i) {
      float a0 = float(i * 2.0 * pi / segs);
      float a1 = float((i + 1) * 2.0 * pi / segs);
      float c0 = std::cos(a0), s0 = std::sin(a0);
      float c1 = std::cos(a1), s1 = std::sin(a1);
      V3 o0{center.x - halfWidth, center.y + radiusW * c0, center.z + radiusW * s0};
      V3 o1{center.x - halfWidth, center.y + radiusW * c1, center.z + radiusW * s1};
      V3 i0{center.x + halfWidth, center.y + radiusW * c0, center.z + radiusW * s0};
      V3 i1{center.x + halfWidth, center.y + radiusW * c1, center.z + radiusW * s1};
      pushQuad(out, o0, i0, i1, o1, tireCol, .88f);
      // Outer & inner hub caps
      V3 cL{center.x - halfWidth, center.y, center.z};
      V3 cR{center.x + halfWidth, center.y, center.z};
      V3 h0L{center.x - halfWidth - .04f, center.y + radiusW * .48f * c0, center.z + radiusW * .48f * s0};
      V3 h1L{center.x - halfWidth - .04f, center.y + radiusW * .48f * c1, center.z + radiusW * .48f * s1};
      V3 h0R{center.x + halfWidth + .04f, center.y + radiusW * .48f * c0, center.z + radiusW * .48f * s0};
      V3 h1R{center.x + halfWidth + .04f, center.y + radiusW * .48f * c1, center.z + radiusW * .48f * s1};
      pushQuad(out, o0, o1, cL, cL, tireCol, .86f);
      pushQuad(out, i1, i0, cR, cR, tireCol, .86f);
      pushQuad(out, h0L, h1L, cL + V3{-.04f, 0, 0}, cL + V3{-.04f, 0, 0}, hubCol, .42f);
      pushQuad(out, h1R, h0R, cR + V3{.04f, 0, 0}, cR + V3{.04f, 0, 0}, hubCol, .42f);
    }
  }

  void buildMeshes() {
    const V3 yellow{.58f, .34f, .04f};
    const V3 yellowBright{.74f, .46f, .06f};
    const V3 steel{.11f, .12f, .135f};
    const V3 darkSteel{.055f, .06f, .068f};
    const V3 chrome{.68f, .72f, .76f};
    const V3 glass{.06f, .12f, .16f};
    const V3 tire{.035f, .036f, .038f};
    const V3 oreRock{.14f, .105f, .082f};
    const V3 tealPump{.07f, .28f, .30f};
    const V3 pipeSteel{.26f, .28f, .30f};
    const V3 beaconAmber{2.4f, 1.35f, .18f};
    const V3 beaconGreen{.35f, 2.2f, .55f};

    // 1. Mining Excavator undercarriage (tracked crawler base).
    {
      std::vector<Vertex> v;
      pushBox(v, {-1.95f, .62f, 0.f}, {.55f, .60f, 3.1f}, darkSteel, .72f);
      pushBox(v, {1.95f, .62f, 0.f}, {.55f, .60f, 3.1f}, darkSteel, .72f);
      pushBox(v, {0.f, .78f, 0.f}, {1.65f, .38f, 1.85f}, steel, .58f);
      pushBox(v, {0.f, 1.32f, 0.f}, {1.25f, .24f, 1.25f}, darkSteel, .45f);
      excavatorBaseMesh.upload(v);
    }
    // 2. Excavator rotating upper house + cab + articulated boom/stick/bucket.
    {
      std::vector<Vertex> v;
      // Armored engine house & heavy rear counterweight
      pushBox(v, {0.f, 2.45f, -.65f}, {1.95f, .92f, 2.35f}, yellow, .46f);
      pushBox(v, {0.f, 2.42f, -2.95f}, {2.02f, .86f, .55f}, darkSteel, .60f);
      pushBox(v, {.85f, 3.55f, -1.65f}, {.42f, .30f, .85f}, steel, .55f); // louver deck
      pushStrut(v, {1.15f, 3.5f, -2.2f}, {1.15f, 4.7f, -2.35f}, .11f, .11f, darkSteel, .52f); // exhaust
      // Operator cab (left forward)
      pushBox(v, {-1.25f, 3.25f, 1.15f}, {.72f, 1.05f, 1.05f}, yellowBright, .42f);
      pushBox(v, {-1.25f, 3.45f, 1.42f}, {.62f, .62f, .82f}, glass, .15f);
      pushBox(v, {-1.25f, 4.42f, 1.15f}, {.18f, .14f, .18f}, beaconAmber, -1.f);
      // Heavy articulated boom & hydraulic cylinders
      pushStrut(v, {.35f, 2.65f, 1.1f}, {.35f, 6.45f, 5.15f}, .42f, .55f, yellow, .45f);
      pushStrut(v, {.35f, 6.45f, 5.15f}, {.35f, 5.20f, 8.85f}, .36f, .44f, yellow, .45f);
      // Twin chrome hydraulic lift rams
      pushStrut(v, {.02f, 2.15f, 1.85f}, {.02f, 4.95f, 3.95f}, .12f, .12f, chrome, .22f);
      pushStrut(v, {.68f, 2.15f, 1.85f}, {.68f, 4.95f, 3.95f}, .12f, .12f, chrome, .22f);
      // Dipper stick & toothed digging bucket
      pushStrut(v, {.35f, 5.35f, 8.75f}, {.35f, 1.25f, 10.15f}, .30f, .36f, yellowBright, .48f);
      pushStrut(v, {.35f, 6.55f, 6.15f}, {.35f, 5.65f, 9.25f}, .11f, .11f, chrome, .22f);
      pushBox(v, {.35f, .92f, 10.65f}, {.95f, .78f, .92f}, darkSteel, .64f);
      for (int t = -2; t <= 2; ++t)
        pushStrut(v, {.35f + t * .36f, .35f, 11.45f}, {.35f + t * .36f, .20f, 12.15f},
                  .07f, .09f, chrome, .38f);
      excavatorArmMesh.upload(v);
    }
    // 3. Heavy Off-Highway Mining Haul Truck (loaded & empty variants, ~9 m long).
    auto buildTruck = [&](bool loaded) {
      std::vector<Vertex> v;
      // 4 massive mining tires (radius 1.38 m)
      pushWheel(v, {-2.15f, 1.38f, 2.55f}, 1.38f, .52f, tire, yellowBright);
      pushWheel(v, {2.15f, 1.38f, 2.55f}, 1.38f, .52f, tire, yellowBright);
      pushWheel(v, {-2.18f, 1.38f, -2.35f}, 1.38f, .78f, tire, yellowBright);
      pushWheel(v, {2.18f, 1.38f, -2.35f}, 1.38f, .78f, tire, yellowBright);
      // Heavy steel chassis & radiator nose
      pushBox(v, {0.f, 1.65f, .35f}, {1.75f, .58f, 3.85f}, darkSteel, .62f);
      pushBox(v, {0.f, 2.55f, 3.65f}, {2.25f, .88f, 1.05f}, yellow, .44f);
      pushBox(v, {0.f, 2.52f, 4.72f}, {1.65f, .68f, .08f}, darkSteel, .72f); // radiator grille
      // Offset operator cab & safety handrails
      pushBox(v, {-1.15f, 3.85f, 3.25f}, {.95f, .75f, 1.05f}, yellowBright, .40f);
      pushBox(v, {-1.15f, 3.92f, 3.45f}, {.82f, .48f, .92f}, glass, .14f);
      pushBox(v, {-1.15f, 4.72f, 3.25f}, {.16f, .12f, .16f}, beaconAmber, -1.f);
      // Ribbed dump body + canopy visor over cab
      pushBox(v, {0.f, 2.55f, -1.05f}, {2.48f, .32f, 3.25f}, yellow, .48f); // floor
      pushBox(v, {-2.38f, 3.48f, -1.05f}, {.18f, .95f, 3.25f}, yellow, .48f); // left wall
      pushBox(v, {2.38f, 3.48f, -1.05f}, {.18f, .95f, 3.25f}, yellow, .48f);  // right wall
      pushBox(v, {0.f, 3.55f, 2.08f}, {2.48f, 1.02f, .18f}, yellow, .48f);    // headboard
      pushBox(v, {0.f, 4.55f, 3.15f}, {2.48f, .14f, 1.25f}, yellowBright, .46f); // cab visor
      for (int rib = -2; rib <= 2; ++rib) {
        pushBox(v, {-2.58f, 3.45f, -1.05f + rib * 1.25f}, {.09f, .88f, .12f}, steel, .55f);
        pushBox(v, {2.58f, 3.45f, -1.05f + rib * 1.25f}, {.09f, .88f, .12f}, steel, .55f);
      }
      if (loaded) {
        // Faceted crushed ore heap in dump bed
        pushBox(v, {0.f, 3.65f, -1.15f}, {2.05f, .78f, 2.65f}, oreRock, .92f);
        pushBox(v, {0.f, 4.35f, -1.25f}, {1.35f, .48f, 1.85f}, oreRock * 1.18f, .94f);
      }
      return v;
    };
    truckLoadedMesh.upload(buildTruck(true));
    truckEmptyMesh.upload(buildTruck(false));

    // 4. Primary Hopper & Inclined Conveyor Transfer Flight (~34 m long).
    {
      std::vector<Vertex> v;
      // Feed hopper at z = 0
      pushBox(v, {0.f, 2.6f, 0.f}, {2.8f, 1.6f, 2.8f}, steel, .58f);
      pushBox(v, {0.f, 4.3f, 0.f}, {3.1f, .25f, 3.1f}, yellow, .46f);
      for (float sx : {-2.4f, 2.4f})
        for (float sz : {-2.4f, 2.4f})
          pushStrut(v, {sx, -1.5f, sz}, {sx, 2.5f, sz}, .22f, .22f, darkSteel, .62f);
      // Conveyor truss gallery from z = 2 to z = 34 climbing from y = 2.8 to y = 7.2
      V3 start{0, 2.8f, 2.f}, end{0, 7.2f, 34.f};
      pushStrut(v, start + V3{-1.05f, 0, 0}, end + V3{-1.05f, 0, 0}, .14f, .38f, yellow, .48f);
      pushStrut(v, start + V3{1.05f, 0, 0}, end + V3{1.05f, 0, 0}, .14f, .38f, yellow, .48f);
      pushStrut(v, start + V3{0, .28f, 0}, end + V3{0, .28f, 0}, .86f, .09f, darkSteel, .82f); // belt
      for (int b = 1; b <= 3; ++b) {
        float t = float(b) / 3.5f;
        V3 p = start + (end - start) * t;
        pushStrut(v, {p.x - 1.2f, p.y, p.z}, {p.x - 1.9f, -3.5f, p.z}, .18f, .18f, steel, .60f);
        pushStrut(v, {p.x + 1.2f, p.y, p.z}, {p.x + 1.9f, -3.5f, p.z}, .18f, .18f, steel, .60f);
        pushStrut(v, {p.x - 1.6f, p.y * .4f, p.z}, {p.x + 1.6f, p.y * .4f, p.z}, .12f, .12f, steel, .60f);
      }
      conveyorMesh.upload(v);
    }

    // 5. Dewatering Sump Pump Skid + Vertical Discharge Pipe.
    auto buildPump = [&](bool active) {
      std::vector<Vertex> v;
      pushBox(v, {0.f, .35f, 0.f}, {2.4f, .32f, 1.75f}, darkSteel, .64f);
      pushBox(v, {-.65f, 1.35f, 0.f}, {1.15f, .78f, .95f}, tealPump, .44f);
      pushBox(v, {1.05f, 1.15f, 0.f}, {.72f, .62f, .78f}, yellow, .46f);
      // Intake strainer & riser discharge manifold climbing out of sump
      pushStrut(v, {-1.8f, .65f, 0.f}, {-3.2f, -.35f, 0.f}, .24f, .24f, pipeSteel, .45f);
      pushStrut(v, {-.6f, 1.95f, 0.f}, {-.6f, 2.85f, 0.f}, .22f, .22f, pipeSteel, .42f);
      pushStrut(v, {-.6f, 2.85f, 0.f}, {-.6f, 2.85f, -9.5f}, .20f, .20f, pipeSteel, .42f);
      pushStrut(v, {-.6f, 2.85f, -9.5f}, {-.6f, 9.8f, -13.5f}, .20f, .20f, pipeSteel, .42f);
      pushStrut(v, {-.6f, 9.8f, -13.5f}, {-.6f, 9.8f, -21.f}, .20f, .20f, pipeSteel, .42f);
      // Mast + pump active status beacon
      pushStrut(v, {1.4f, 1.7f, .5f}, {1.4f, 3.6f, .5f}, .07f, .07f, steel, .5f);
      pushBox(v, {1.4f, 3.72f, .5f}, {.22f, .18f, .22f},
              active ? beaconGreen : darkSteel, active ? -1.f : .7f);
      return v;
    };
    pumpOnMesh.upload(buildPump(true));
    pumpOffMesh.upload(buildPump(false));

    // 5b. Stage 2: Tailings Dam Piezometer / Warning Beacon + Slurry Spigot Trestle.
    const V3 beaconRed{2.9f, .24f, .16f};
    auto buildDamBeacon = [&](V3 lampCol) {
      std::vector<Vertex> v;
      pushBox(v, {0.f, .32f, 0.f}, {.85f, .32f, .85f}, darkSteel, .66f);
      pushBox(v, {0.f, 1.05f, 0.f}, {.52f, .45f, .45f}, yellow, .46f);
      pushStrut(v, {0.f, 1.45f, 0.f}, {0.f, 4.2f, 0.f}, .11f, .11f, steel, .50f);
      pushBox(v, {0.f, 4.38f, 0.f}, {.26f, .24f, .26f}, lampCol, -1.f);
      return v;
    };
    damBeaconIntactMesh.upload(buildDamBeacon(beaconGreen));
    damBeaconSeepMesh.upload(buildDamBeacon(beaconAmber));
    damBeaconBreachMesh.upload(buildDamBeacon(beaconRed));

    {
      std::vector<Vertex> v;
      // Elevated steel slurry discharge pipeline & manifold trestle extending over pond rim
      pushBox(v, {0.f, 1.1f, -3.5f}, {1.6f, 1.1f, 1.6f}, darkSteel, .64f);
      pushStrut(v, {0.f, 2.2f, -12.f}, {0.f, 2.0f, 14.f}, .34f, .34f, pipeSteel, .44f);
      pushStrut(v, {0.f, 2.0f, 14.f}, {0.f, -0.8f, 16.5f}, .28f, .28f, pipeSteel, .44f);
      for (float z : {-8.f, 0.f, 8.f}) {
        pushStrut(v, {-.9f, -2.5f, z}, {-.4f, 2.1f, z}, .14f, .14f, steel, .58f);
        pushStrut(v, {.9f, -2.5f, z}, {.4f, 2.1f, z}, .14f, .14f, steel, .58f);
      }
      pushBox(v, {0.f, 2.65f, -3.5f}, {.42f, .35f, .42f}, yellowBright, .45f);
      slurrySpigotMesh.upload(v);
    }

    glCreateVertexArrays(1, &emptyVao);

    // 6. High-resolution unit elliptical disc for the quarry lake free surface.
    {
      constexpr int rings = 24, sectors = 72;
      std::vector<std::array<float, 2>> pts;
      pts.reserve(rings * sectors * 6);
      auto pt = [](int r, int s) -> std::array<float, 2> {
        float rad = float(r) / float(rings);
        float a = float(s * 2.0 * pi / sectors);
        return {rad * std::cos(a), rad * std::sin(a)};
      };
      for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < sectors; ++s) {
          auto p00 = pt(r, s), p10 = pt(r + 1, s);
          auto p11 = pt(r + 1, s + 1), p01 = pt(r, s + 1);
          pts.push_back(p00);
          pts.push_back(p10);
          pts.push_back(p11);
          pts.push_back(p00);
          pts.push_back(p11);
          pts.push_back(p01);
        }
      }
      waterVerts = GLsizei(pts.size());
      glCreateVertexArrays(1, &waterVao);
      glCreateBuffers(1, &waterVbo);
      glNamedBufferData(waterVbo, GLsizeiptr(pts.size() * sizeof(pts[0])),
                        pts.data(), GL_STATIC_DRAW);
      glVertexArrayVertexBuffer(waterVao, 0, waterVbo, 0, sizeof(pts[0]));
      glEnableVertexArrayAttrib(waterVao, 0);
      glVertexArrayAttribFormat(waterVao, 0, 2, GL_FLOAT, GL_FALSE, 0);
      glVertexArrayAttribBinding(waterVao, 0, 0);
    }
  }

  std::vector<InstanceDraw> gatherInstances(const StripMineSite &site,
                                            const PlanetVoxels &voxels,
                                            double simTime) const {
    std::vector<InstanceDraw> draws;
    if (site.excavatedBenches <= 0)
      return draws;
    const auto frame = site.pitFrame();
    const double floorAlt = site.pitFloorAltitudeM();
    const double spoilBaseAlt = voxels.base(site.spoilCenterDir());
    auto botSpec = site.benchSpec(site.excavatedBenches - 1, site.benchProgress);

    auto groundAt = [&](double eM, double nM, double fallbackAlt) {
      Axis d = frame.direction(eM, nM);
      double ref = std::max(fallbackAlt + 6.0, site.surfaceAltitudeM + 6.0);
      double h = voxels.hasColumn(d) ? voxels.sampleColumn(d, ref).open : voxels.base(d);
      return d * (radius + h);
    };

    // 1. Tracked excavator working the active bottom bench face (evacuated to
    // upper rim apron when the pit is flooded).
    {
      double exE = -botSpec.bottomRadius * 0.42;
      double exN = -botSpec.bottomRadius * 0.34 * site.pitAspect;
      double targetAlt = floorAlt;
      if (site.isFlooded() && floorAlt < site.waterLevelAltitudeM - 0.5) {
        double exitRad = site.headingDeg * (pi / 180.0);
        exE = (site.pitRadiusM + 14.0) * std::cos(exitRad + 0.25);
        exN = (site.pitRadiusM + 14.0) * std::sin(exitRad + 0.25) * site.pitAspect;
        targetAlt = site.surfaceAltitudeM;
      }
      Axis pos = groundAt(exE, exN, targetAlt);
      Axis up = normalized(pos);
      double yawBase = 2.35;
      Axis fwd0 = normalized(frame.east * std::cos(yawBase) +
                             frame.north * std::sin(yawBase));
      fwd0 = normalized(fwd0 - up * inner(fwd0, up));
      Axis right0 = normalized(wedge(fwd0, up));
      draws.push_back({&excavatorBaseMesh, pos, right0, up, fwd0});

      double swing = site.isFlooded() ? yawBase
                                      : yawBase + 0.28 * std::sin(simTime * 0.55);
      Axis fwdA = normalized(frame.east * std::cos(swing) +
                             frame.north * std::sin(swing));
      fwdA = normalized(fwdA - up * inner(fwdA, up));
      Axis rightA = normalized(wedge(fwdA, up));
      draws.push_back({&excavatorArmMesh, pos, rightA, up, fwdA});
    }

    // 2. Three animated haul trucks moving along the spiral haul ramp loop.
    const double loopSpeed = 0.011; // full pit-to-spoil round trip ~90 s
    const double phases[3] = {0.14, 0.41, 0.74};
    for (double p0 : phases) {
      HaulPose hp = haulLoopPose(site, spoilBaseAlt, p0 + simTime * loopSpeed);
      // Sample exact road surface height beneath truck so wheels sit flush.
      Axis dir = normalized(hp.position);
      double refAlt = PlanetVoxels::altitude(hp.position);
      double roadH = voxels.hasColumn(dir)
                         ? voxels.sampleColumn(dir, refAlt + 4.5).open
                         : refAlt;
      if (std::abs(roadH - refAlt) < 3.5)
        hp.position = dir * (radius + roadH);
      // Don't draw submerged trucks driving underwater if pit is flooded.
      if (site.isFlooded() &&
          PlanetVoxels::altitude(hp.position) < site.waterLevelAltitudeM - 0.5)
        continue;
      draws.push_back({hp.loaded ? &truckLoadedMesh : &truckEmptyMesh,
                       hp.position, hp.right, hp.up, hp.forward});
    }

    // 3. Rim transfer hopper & conveyor pointing from pit exit toward spoil heap.
    {
      double exitRad = site.headingDeg * (pi / 180.0);
      double cE = (site.pitRadiusM + 10.0) * std::cos(exitRad - 0.22);
      double cN = (site.pitRadiusM + 10.0) * std::sin(exitRad - 0.22) * site.pitAspect;
      Axis pos = groundAt(cE, cN, site.surfaceAltitudeM);
      Axis up = normalized(pos);
      Axis spoilPos = site.spoilCenterDir() * (radius + spoilBaseAlt);
      Axis toSpoil = spoilPos - pos;
      Axis fwd = normalized(toSpoil - up * inner(toSpoil, up));
      Axis right = normalized(wedge(fwd, up));
      draws.push_back({&conveyorMesh, pos, right, up, fwd});
    }

    // 4. Dewatering sump pump station + riser pipeline on bottom bench.
    {
      double pE = botSpec.bottomRadius * 0.44;
      double pN = -botSpec.bottomRadius * 0.46 * site.pitAspect;
      Axis pos = groundAt(pE, pN, floorAlt);
      Axis up = normalized(pos);
      Axis toCenter = frame.worldPoint(0, 0, floorAlt) - pos;
      Axis fwd = normalized(toCenter - up * inner(toCenter, up));
      Axis right = normalized(wedge(fwd, up));
      draws.push_back({site.pumpEnabled ? &pumpOnMesh : &pumpOffMesh,
                       pos, right, up, fwd});
    }

    // 5. Stage 2: Tailings Dam warning beacons & slurry discharge spigot trestle.
    if (site.tailings.enabled) {
      const auto df = site.tailingsDamFrame();
      const double rDam = site.tailings.basinRadiusM + 0.45 * site.tailings.damCrestWidthM;
      const MeshBuffer *beaconMesh =
          site.tailings.breachState == DamBreachState::Breached
              ? &damBeaconBreachMesh
          : site.tailings.breachState == DamBreachState::Seeping
              ? &damBeaconSeepMesh
              : &damBeaconIntactMesh;
      // Place two piezometer/warning beacons on the intact left & right dam flanks.
      for (double deg : {-42.0, 42.0}) {
        double a = deg * (pi / 180.0);
        Axis d = df.direction(rDam * std::cos(a), rDam * std::sin(a));
        double h = voxels.hasColumn(d)
                       ? voxels.sampleColumn(d, site.tailings.damCrestAltM + 6.0).open
                       : site.tailings.damCrestAltM;
        Axis pos = d * (radius + h);
        Axis up = normalized(pos);
        Axis fwd = normalized(df.east - up * inner(df.east, up));
        Axis right = normalized(wedge(fwd, up));
        draws.push_back({beaconMesh, pos, right, up, fwd});
      }
      // Slurry discharge trestle on the uphill rim facing into the pond.
      Axis spDir = df.direction(-site.tailings.basinRadiusM * 1.04, 0.0);
      double spH = voxels.hasColumn(spDir)
                       ? voxels.sampleColumn(spDir, site.tailings.damCrestAltM + 12.0).open
                       : voxels.base(spDir);
      Axis spPos = spDir * (radius + spH);
      Axis spUp = normalized(spPos);
      Axis spFwd = normalized(df.east - spUp * inner(df.east, spUp));
      Axis spRight = normalized(wedge(spFwd, spUp));
      draws.push_back({&slurrySpigotMesh, spPos, spRight, spUp, spFwd});
    }

    return draws;
  }

public:
  StripMineRenderer() { buildMeshes(); }
  ~StripMineRenderer() {
    if (waterVbo)
      glDeleteBuffers(1, &waterVbo);
    if (waterVao)
      glDeleteVertexArrays(1, &waterVao);
    if (emptyVao)
      glDeleteVertexArrays(1, &emptyVao);
  }

  void drawShadowCasters(const Matrix &lightVP, const Axis &cascadeOrigin,
                         const StripMineSite &site, const PlanetVoxels &voxels,
                         double simTime) {
    auto draws = gatherInstances(site, voxels, simTime);
    if (draws.empty())
      return;
    shadowProg.use();
    shadowProg.set("vp", lightVP);
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
    glDisable(GL_CULL_FACE);
    for (const auto &d : draws) {
      shadowProg.set("origin", (d.pos - cascadeOrigin).render());
      shadowProg.set("rightVec", d.right.render());
      shadowProg.set("upVec", d.up.render());
      shadowProg.set("fwdVec", d.fwd.render());
      glBindVertexArray(d.mesh->vao);
      glDrawArrays(GL_TRIANGLES, 0, d.mesh->count);
    }
  }

  void drawOpaque(const RenderFrame &f, const SurfaceLighting &light,
                  const StripMineSite &site, const PlanetVoxels &voxels,
                  double simTime) {
    auto draws = gatherInstances(site, voxels, simTime);
    if (draws.empty())
      return;
    machineProg.use();
    light.apply(machineProg, 0);
    machineProg.set("vp", VoxelRenderer::view(f));
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(sceneDepthFunc(f));
    glDepthMask(GL_TRUE);
    glDisable(GL_CULL_FACE);
    for (const auto &d : draws) {
      machineProg.set("origin", (d.pos - f.eyeD).render());
      machineProg.set("rightVec", d.right.render());
      machineProg.set("upVec", d.up.render());
      machineProg.set("fwdVec", d.fwd.render());
      machineProg.set("radial", d.up.render());
      machineProg.set("altitude", float(PlanetVoxels::altitude(d.pos)));
      glBindVertexArray(d.mesh->vao);
      glDrawArrays(GL_TRIANGLES, 0, d.mesh->count);
    }
  }

  void drawWater(const RenderFrame &f, const SurfaceLighting &light,
                 GLuint opaqueDepth, GLuint opaqueColor,
                 const StripMineSite &site, double simTime,
                 const TailingsWaterSolver *tailingsSolver = nullptr) {
    // 1. Stage 2: Wet silt & runoff stains on flooded valley slopes + displaced
    // turbid mineral tailings pond & dam-breach flood wave from WaterGrid.
    if (tailingsSolver && tailingsSolver->active() && site.tailings.enabled) {
      const Axis anchorPos = tailingsSolver->gridAnchor() * double(radius);
      const V3 gridOriginRel = (anchorPos - f.eyeD).render();
      const float cell = tailingsSolver->cell();
      const float halfExt = 0.5f * float(WaterGrid::side) * cell;
      const float tanY = std::tan(0.5f * f.fov);
      const float tanX = tanY * f.aspect;

      // Pass 1a: Screen-space wet silt / mineral runoff stains on inundated rock & slopes.
      siltStainProg.use();
      siltStainProg.set("forwardDir", f.forward);
      siltStainProg.set("rightDir", f.right);
      siltStainProg.set("upDir", f.up);
      siltStainProg.set("tanX", tanX);
      siltStainProg.set("tanY", tanY);
      siltStainProg.set("jitterX", f.jitterX);
      siltStainProg.set("jitterY", f.jitterY);
      siltStainProg.set("nearZ", f.nearZ);
      siltStainProg.set("gridOriginRel", gridOriginRel);
      siltStainProg.set("gridEast", tailingsSolver->gridEast().render());
      siltStainProg.set("gridNorth", tailingsSolver->gridNorth().render());
      siltStainProg.set("cellSize", cell);
      siltStainProg.set("halfExtent", halfExt);
      siltStainProg.set("damCrestX", tailingsSolver->damX());
      glBindTextureUnit(22, opaqueDepth);
      glBindTextureUnit(23, opaqueColor);
      glBindTextureUnit(24, tailingsSolver->stateTexture());
      glBindTextureUnit(25, tailingsSolver->ageTexture());
      glDisable(GL_DEPTH_TEST);
      glDepthMask(GL_FALSE);
      glDisable(GL_CULL_FACE);
      glDisable(GL_BLEND);
      glBindVertexArray(emptyVao);
      glDrawArrays(GL_TRIANGLES, 0, 3);

      // Pass 1b: High-resolution displaced turbid tailings pond & valley flood wave.
      constexpr int kGridDivs = 512;
      tailingsWaterProg.use();
      light.apply(tailingsWaterProg, 0);
      tailingsWaterProg.set("vp", VoxelRenderer::view(f));
      tailingsWaterProg.set("gridOriginRel", gridOriginRel);
      tailingsWaterProg.set("gridEast", tailingsSolver->gridEast().render());
      tailingsWaterProg.set("gridNorth", tailingsSolver->gridNorth().render());
      tailingsWaterProg.set("gridAnchor", tailingsSolver->gridAnchor().render());
      tailingsWaterProg.set("cellSize", cell);
      tailingsWaterProg.set("planeAlt", tailingsSolver->planeAltitudeM());
      tailingsWaterProg.set("gridDivs", kGridDivs);
      tailingsWaterProg.set("forwardDir", f.forward);
      tailingsWaterProg.set("nearZ", f.nearZ);
      tailingsWaterProg.set("simTime", float(std::fmod(simTime, 3600.0)));
      tailingsWaterProg.set("damCrestX", tailingsSolver->damX());
      glBindTextureUnit(22, opaqueDepth);
      glBindTextureUnit(23, opaqueColor);
      glBindTextureUnit(24, tailingsSolver->stateTexture());
      glBindTextureUnit(26, tailingsSolver->surfaceTexture());
      glBindTextureUnit(27, tailingsSolver->shapeTexture());

      glEnable(GL_DEPTH_TEST);
      glDepthFunc(sceneDepthFunc(f));
      glDepthMask(GL_TRUE);
      glDisable(GL_CULL_FACE);
      glDisable(GL_BLEND);
      glBindVertexArray(emptyVao);
      glDrawArrays(GL_TRIANGLES, 0, kGridDivs * kGridDivs * 6);
    }

    // 2. Stage 1: Clean turquoise quarry groundwater lake inside mine pit.
    if (!site.isFlooded() || site.excavatedBenches <= 0)
      return;
    const auto frame = site.pitFrame();
    Axis waterCenter = site.centerDir * (radius + site.waterLevelAltitudeM);
    // Cover the pit cross-section generously; hardware depth & opaqueDepth
    // clip cleanly against every submerged rock bench wall & haul ramp.
    float rx = float(site.pitRadiusM * 1.02);
    float rz = float(site.pitRadiusM * site.pitAspect * 1.02);

    waterProg.use();
    light.apply(waterProg, 0);
    waterProg.set("vp", VoxelRenderer::view(f));
    waterProg.set("origin", (waterCenter - f.eyeD).render());
    waterProg.set("eastVec", frame.east.render());
    waterProg.set("northVec", frame.north.render());
    waterProg.set("radial", frame.up.render());
    waterProg.set("radii", rx, rz);
    waterProg.set("forwardDir", f.forward);
    waterProg.set("waterAlt", float(site.waterLevelAltitudeM));
    waterProg.set("nearZ", f.nearZ);
    waterProg.set("simTime", float(std::fmod(simTime, 3600.0)));
    glBindTextureUnit(22, opaqueDepth);
    glBindTextureUnit(23, opaqueColor);

    glEnable(GL_DEPTH_TEST);
    glDepthFunc(sceneDepthFunc(f));
    glDepthMask(GL_TRUE);
    glDisable(GL_CULL_FACE);
    glDisable(GL_BLEND);
    glBindVertexArray(waterVao);
    glDrawArrays(GL_TRIANGLES, 0, waterVerts);
  }

  void drawHud(int w, int h, const SurveyReadout &survey,
               const StripMineSite &site, double cameraAltitudeM) {
    auto lines = formatSurveyHudLines(survey, site, cameraAltitudeM);
    std::array<std::string, 5> rows{};
    for (size_t i = 0; i < 5 && i < lines.size(); ++i)
      rows[i] = lines[i];
    if (lines.size() > 5)
      rows[4] = lines[5];
    hudInk.telemetryPanel(w, h, 0.5f, 0.5f, rows);
  }
};

} // namespace planet::strip_mining
