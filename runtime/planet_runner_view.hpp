#pragma once
// Draws the Cliff Runner into a planet frame.
//
// The sculpt, its rig labels and poseRunner() are the ones the Brackwater
// flight uses. Each frame the pose runs once, through transform feedback, and
// leaves every vertex as an offset from the animal's own origin in planet
// axes. The scene pass, the shadow cascade and the temporal mark then read
// those offsets, and the origin reaches them already subtracted from the eye
// in double precision.
#include "asset_paths.hpp"
#include "flight_controls.hpp"
#include "flight_mesh.hpp"
#include "planet_runner.hpp"
#include "planet_sites.hpp"
#include "planet_surface_shaders.hpp"
#include "runner_night_vision.hpp"
#include <cstring>
#include <future>
#include <string_view>

namespace planet {

inline const std::string runnerPoseVertex = std::string(R"GLSL(#version 460 core
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec2 texcoord;
layout(location=3) in float material;
layout(location=4) in vec2 meshUV;
layout(location=5) in vec4 furGroom;
layout(location=6) in vec3 smoothNormal;
uniform float uTime;
)GLSL") + runnerPose + R"GLSL(
out vec3 posed, posedNormal, posedSmooth, posedGroom;
void main() {
  int kind = int(material + .5);
  vec3 p = position, n = normal, g = furGroom.yzw;
  poseRunner(p, n, g, kind, furGroom);
  posed = p;
  posedNormal = n;
  posedSmooth = n;
  posedGroom = vec3(0.);
  if (kind != 72) {
    // Fur stands along the smoothed normal, which turns with the same bones.
    vec3 q = position, s = smoothNormal, t = furGroom.yzw;
    poseRunner(q, s, t, kind, furGroom);
    posedSmooth = s;
    posedGroom = g;
  }
  gl_Position = vec4(0., 0., 0., 1.);
}
)GLSL";

inline constexpr char runnerPosedInputs[] = R"GLSL(#version 460 core
layout(location=0) in vec3 offset;     // posed vertex from the animal's origin, planet axes
layout(location=1) in vec3 normal;
layout(location=2) in vec3 rest;       // the same vertex in the sculpt
layout(location=3) in vec2 texcoord;
layout(location=4) in float material;
layout(location=5) in vec3 past;       // offset in the frame before
layout(location=6) in vec2 meshUV;     // PBR atlas UV (Tripo body / sculpted wing)
layout(location=7) in vec4 fur;        // x how much coat grows here, 0..1
layout(location=8) in vec3 furNormal;  // posed normal the coat stands along
layout(location=9) in vec3 groom;      // posed lie of the coat
layout(location=10) in vec3 restNormal;
layout(location=11) in vec3 sunLit;    // the star's light on this vertex, shadows taken
layout(location=12) in vec3 skyLit;    // and the sky's
uniform vec3 origin;                   // the animal's origin from the eye
)GLSL";

// Where a point of the sculpt falls on the sheet of strands: across the lie
// of the coat and along it. Hairs are drawn out along the lie, so the coat
// reads as combed the way the animal's is.
inline constexpr char runnerStrandGLSL[] = R"GLSL(
vec2 strandPlace(vec3 restPos, vec3 restN, vec3 restLie) {
  vec3 lie = normalize(restLie + vec3(1e-6, 0., 0.));
  vec3 across = normalize(cross(restN, lie) + vec3(0., 1e-6, 0.));
  return vec2(dot(restPos, across) * 17., dot(restPos, lie) * 4.2);
}
)GLSL";

inline const std::string runnerVertex = std::string(runnerPosedInputs) + R"GLSL(
uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir, drift, sun;
uniform float focal, rainWetness;
out vec3 relative, surfaceNormal, restPosition, groomDir;
out vec2 uv, mUV, strandAt;
out vec4 vPrtScatter;
out float slip, furMask;
flat out int kind;
)GLSL" + runnerStrandGLSL + fur_system::furPrtGLSL + R"GLSL(
void main() {
  relative = origin + offset;
  surfaceNormal = normal;
  restPosition = rest;
  strandAt = strandPlace(rest, restNormal, fur.yzw);
  groomDir = groom;
  uv = texcoord;
  mUV = meshUV;
  kind = int(material + .5);
  furMask = kind == 70 || kind == 74 ? fur.x : 0.;
  vec3 prtN = normalize(normal + vec3(1e-6, 0., 0.));
  vec3 prtV = normalize(-relative + vec3(1e-6, 0., 0.));
  vec3 prtT = normalize(groom + prtN * 1e-3 + vec3(1e-6, 0., 0.));
  vec3 prtL = dot(sun, sun) > 1e-4 ? normalize(sun) : vec3(0., 1., 0.);
  float coatRough = mix(.50, .24, clamp(rainWetness, 0., 1.));
  float coatLuma = mix(.42, .58, smoothstep(-.08, .14, rest.y));
  vPrtScatter = (kind == 70 || kind == 74 || kind == 72)
      ? evalFurNeuralPRT(
            vec4(dot(prtN, prtL), clamp(dot(prtN, prtV), 0., 1.), dot(prtL, prtV), dot(prtT, prtL)),
            vec4(dot(prtT, prtV), mix(.38, .72, clamp(furMask, 0., 1.)), coatRough, coatLuma))
      : vec4(0., 0., 0., .85);
  float depth = dot(relative, forwardDir);
  // Pixels by which a history that takes the scene for fixed would miss.
  slip = length(drift + offset - past) / max(depth, .05) * focal;
  gl_Position = projection * vec4(dot(relative, rightDir), dot(relative, upDir), -depth, 1.);
}
)GLSL";

inline const std::string runnerCasterVertex = std::string(runnerPosedInputs) + R"GLSL(
uniform mat4 lightVP;
uniform float umbra; // share of the silhouette that still blocks the whole star
void main() { gl_Position = lightVP * vec4(origin + offset * umbra, 1.); }
)GLSL";

// The star and the sky as they fall on the animal, gathered once a frame
// into a strip of eight texels so that no hair has to look them up: the
// star's colour where far ground does not shade it, then the sky's light
// from above, below, toward the star, away from it and from either side.
inline const std::string runnerLightFragment = std::string(R"GLSL(#version 460 core
out vec4 color;
uniform vec3 lightUp, lightAhead, lightSide;
uniform float altitude;
)GLSL") + pbrGLSL + skyProbeGLSL + shadowGLSL + farShadowGLSL +
                                            terrainLightGLSL + R"GLSL(
void main() {
  int i = int(gl_FragCoord.x);
  if (i == 0) {
    color = vec4(sunColorAt(lightUp, altitude) * farShadow(lightUp, altitude, sun, cascadeReach), 1.);
    return;
  }
  vec3 d = i < 3 ? lightUp : i < 5 ? lightAhead : lightSide;
  color = vec4(skyIrradiance((i & 1) == 0 ? -d : d, lightUp, sun), 1.);
}
)GLSL";
inline constexpr char runnerStripVertex[] = R"GLSL(#version 460 core
void main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4. - 1., 0., 1.); }
)GLSL";
inline constexpr char runnerLightGLSL[] = R"GLSL(
uniform sampler2D runnerLight;
uniform vec3 lightUp, lightAhead, lightSide;
vec3 runnerSun() { return texelFetch(runnerLight, ivec2(0, 0), 0).rgb; }
vec3 runnerSky(vec3 n) {
  vec3 a = vec3(dot(n, lightUp), dot(n, lightAhead), dot(n, lightSide)), w = a * a;
  return w.x * texelFetch(runnerLight, ivec2(a.x > 0. ? 1 : 2, 0), 0).rgb +
         w.y * texelFetch(runnerLight, ivec2(a.y > 0. ? 3 : 4, 0), 0).rgb +
         w.z * texelFetch(runnerLight, ivec2(a.z > 0. ? 5 : 6, 0), 0).rgb;
}
)GLSL";
// Four-tap PCF look at the nearest cascade with grazing-angle normal bias so
// sunlit dorsal fur shells and shoulder-mantle locks never self-shadow.
inline constexpr char runnerShadeGLSL[] = R"GLSL(
uniform sampler2DArrayShadow csmMap;
uniform mat4 csmMatrix[3];
uniform vec4 csmTexel;
uniform vec3 csmOffset[3];
float runnerShade(vec3 rel, vec3 n, vec3 sunDir) {
  if (csmTexel.w <= 0.) return 1.;
  float grazing = clamp(1. - dot(n, sunDir), 0., 1.);
  vec3 at = rel + csmOffset[0] + n * (csmTexel.x * (1.3 + 2.4 * grazing) + .006) +
            sunDir * (csmTexel.x * .9 + .004);
  vec3 clip = (csmMatrix[0] * vec4(at, 1.)).xyz;
  if (max(abs(clip.x), abs(clip.y)) > .97 || clip.z > 1.) return 1.;
  vec2 uv = clip.xy * .5 + .5;
  float r = 1.6 / float(textureSize(csmMap, 0).x);
  return .25 * (texture(csmMap, vec4(uv + vec2( r,  r), 0., clip.z)) +
                texture(csmMap, vec4(uv + vec2(-r,  r), 0., clip.z)) +
                texture(csmMap, vec4(uv + vec2( r, -r), 0., clip.z)) +
                texture(csmMap, vec4(uv + vec2(-r, -r), 0., clip.z)));
}
)GLSL";

// The light on every vertex of the coat, worked out once a frame after the
// shadow maps are drawn and kept for all the shells and locks to share.
inline const std::string runnerCoatLightVertex = std::string(runnerPosedInputs) + R"GLSL(
uniform vec3 sun;
uniform float groundOpen;
)GLSL" + runnerLightGLSL + runnerShadeGLSL + R"GLSL(
out vec3 litSun, litSky;
void main() {
  vec3 n = normalize(furNormal + vec3(1e-6, 0., 0.));
  float shade = runnerShade(origin + offset + n * .003, n, sun);
  // Outer fur tips around a backlit silhouette catch open sunlight even when
  // the solid body mesh beneath self-shadows (zero glow inside overhangs/caves).
  float tipOpen = runnerShade(origin + offset + n * .055 + sun * .045, n, sun);
  float overheadOpen = runnerShade(origin + lightUp * .26, lightUp, sun);
  float backlitTip = smoothstep(.35, -.45, dot(n, sun)) * max(tipOpen, overheadOpen * .85);
  litSun = runnerSun() * max(shade, backlitTip * .95);
  // Under the belly less of the sky reaches the coat.
  litSky = runnerSky(n) * mix(1., groundOpen, smoothstep(.2, -.6, dot(n, lightUp)));
  gl_Position = vec4(0., 0., 0., 1.);
}
)GLSL";

// Light off a coat of hair, shared by the skin under it, the shells of short
// fur that stand on the skin and the locks of long hair. A coat has no mirror
// highlight. It is matt, it passes light round the terminator, it is darker
// and richer toward the roots, and what sheen it has is a velvet one that
// rises toward grazing angles and flares on the rim against the light.
inline constexpr char runnerCoatGLSL[] = R"GLSL(
uniform sampler2D furStrands;
// Strands of the coat at a place on the sheet (strandPlace): r fine hair,
// g clumps, b a number for each hair, a guard hairs.
vec4 furField(vec2 place) { return texture(furStrands, place); }
// n is the skin normal, t the lie of the hair, h the height up the hair from
// root (0) to tip (1). sunLit is the star's light where it falls and sky the
// sky's.
vec3 coatLight(vec3 albedo, vec3 n, vec3 t, vec3 view, vec3 sunDir, vec3 sunLit, vec3 sky,
               float h, float wet, vec4 prtScatter) {
  vec3 tanDir = normalize(t + vec3(1e-5, 0., 0.));
  float NoL = dot(n, sunDir), NoV = clamp(dot(n, view), 0., 1.), lit = max(NoL, 0.);
  // Hair passes light round the terminator and scatters brightest across the strand.
  float wrap = max(0., (NoL + .36) / 1.36), TL = clamp(dot(tanDir, sunDir), -1., 1.);
  float sinTL = sqrt(max(0., 1. - TL * TL));
  float diffuse = mix(lit, wrap * wrap, .44) * mix(1., sinTL, .24);
  // Deep in the coat the colour is warmer and richer while pale-ash tips stay luminous.
  vec3 root = pow(max(albedo, vec3(.002)), vec3(1.20)) * vec3(1.06, .96, .86) * .84;
  vec3 colour = mix(root, albedo, pow(h, .52)) * mix(1., .68, wet);
  vec3 hv = normalize(view + sunDir);
  // Anisotropic Kajiya-Kay silky sheen along groom direction + grazing velvet nap.
  vec3 t1 = normalize(tanDir + n * .10);
  vec3 t2 = normalize(tanDir - n * .16);
  float sinTH1 = sqrt(max(0., 1. - pow(clamp(dot(t1, hv), -1., 1.), 2.)));
  float sinTH2 = sqrt(max(0., 1. - pow(clamp(dot(t2, hv), -1., 1.), 2.)));
  float anisoR = pow(sinTH1, 48.) * .13;
  float anisoTRT = pow(sinTH2, 16.) * .16;
  float NoH = clamp(dot(n, hv), 0., 1.), nap = .44;
  float D = (2. + 1. / nap) * pow(max(1. - NoH * NoH, 0.), .5 / nap) / 6.2831853;
  float V = 1. / (4. * (lit + NoV - lit * NoV) + 1e-3);
  vec3 tint = sqrt(max(albedo, vec3(.01))) * vec3(1.08, .96, .80);
  float tips = smoothstep(.18, .88, h) * (1. - .55 * wet);
  vec3 sheen = (tint * (3.14159265 * D * V * lit * .22 + anisoTRT * wrap) +
                vec3(1., .98, .94) * (anisoR * wrap)) * tips;
  // Decoupled Neural PRT multi-scatter transfer (evaluated per-vertex via 8->16->16->4
  // micro-MLP): replaces heuristic rim/halo with physically grounded warm multi-bounce
  // backlighting and rich multi-bounce sky softness in shaded fur folds.
  vec3 scatterAlbedo = mix(colour, pow(max(colour, vec3(.002)), vec3(.72)) * vec3(1.18, .96, .70), .52);
  vec3 multiScatter = scatterAlbedo * prtScatter.rgb * (1.28 * (1. - .35 * wet));
  float skyPrt = prtScatter.a;
  vec3 skyWarmth = mix(vec3(1.20, 1.00, .78), vec3(1.02, 1.00, .96), smoothstep(.38, .98, skyPrt));
  return (colour * diffuse + sheen + multiScatter) * sunLit + colour * skyWarmth * sky * skyPrt;
}
)GLSL";

inline const std::string runnerFragment = std::string(R"GLSL(#version 460 core
in vec3 relative, surfaceNormal, restPosition, groomDir;
in vec2 uv, mUV, strandAt;
in vec4 vPrtScatter;
in float furMask;
flat in int kind;
layout(location=0) out vec4 color;
uniform vec3 planetUp, groundGlow, groundAt, groundUp;
uniform float altitude, groundGap, groundNear, rainWetness;
)GLSL") + gbuffer::outputs + pbrGLSL + skyProbeGLSL + shadowGLSL + farShadowGLSL +
                                       terrainLightGLSL + runnerLightGLSL + runnerCoatGLSL + R"GLSL(
float duffGrain(vec2 p) {
  vec2 cell = floor(p), f = fract(p);
  f = f * f * (3. - 2. * f);
  float k = dot(cell, vec2(19., 149.));
  vec4 h = fract(sin(k + vec4(0., 19., 149., 168.)) * 27483.41);
  return mix(mix(h.x, h.y, f.x), mix(h.z, h.w, f.x), f.y);
}
vec3 registeredNormal(vec2 chart, vec3 n, vec3 sampleNormal) {
  vec3 ex = dFdx(relative), ey = dFdy(relative);
  vec2 stx = dFdx(chart), sty = dFdy(chart);
  float det = stx.x * sty.y - stx.y * sty.x;
  vec3 tangent = (ex * sty.y - ey * stx.y) * sign(det);
  tangent -= n * dot(tangent, n);
  float length2 = dot(tangent, tangent);
  if (length2 < 1e-18) return n;
  tangent *= inversesqrt(length2);
  vec3 bitangent = cross(n, tangent);
  vec3 chartB = (ey * stx.x - ex * sty.x) * sign(det);
  bitangent *= sign(dot(bitangent, chartB));
  return normalize(mat3(tangent, bitangent, n) * sampleNormal);
}
)GLSL" + runnerMaterial + R"GLSL(
void main() {
  vec3 n = normalize(surfaceNormal), view = normalize(-relative), up = planetUp;
  vec3 tex, transmitCol;
  float roughness, transmit;
  runnerSurface(kind, restPosition, uv, mUV, n, view, tex, roughness, transmit, transmitCol);
  vec3 albedo = pow(max(tex, vec3(.001)), vec3(2.2));
  bool membrane = kind == 72, coat = kind == 70 || kind == 74;

  vec3 sunLight = runnerSun();
  // Thin skin is lit through from whichever side the star is on, and does
  // not stand in its own light.
  bool thin = transmit > .001 || membrane;
  vec3 sunward = thin && dot(n, sun) < 0. ? -n : n;
  float covered;
  float lit = dot(sunLight, vec3(1.)) > 0.
                  ? csmShadow(relative + sun * (thin && !membrane ? .012 : 0.), sunward, sun, covered)
                  : 0.;

  // The belly sees the ground more than the sky, and little of either when
  // the animal stands. Whatever is within a paw's height of the ground it
  // stands on is shut in by it.
  float under = smoothstep(.2, -.6, dot(n, up));
  float open = mix(1., .55 * mix(.45, 1., smoothstep(0., .6, groundGap)), under);
  float lift = dot(relative - groundAt, groundUp);
  float shut = groundNear * exp(-max(lift, 0.) / .034);
  open *= 1. - .55 * shut;

  vec3 through = vec3(0);
  if (transmit > .001) {
    float back = max(0., dot(-n, sun)), glow = pow(max(0., dot(-sun, view)), 3.);
    vec3 tint = pow(max(transmitCol, vec3(.001)), vec3(2.2));
    // Light that enters the far side leaves this one the colour of the
    // blood in the skin, strongest looking toward the star.
    through = tint * transmit * (.06 + .74 * back + .62 * glow * smoothstep(0., .25, back));
  }
  vec3 radiance;
  if (coat) {
    // The coat as it lies on the skin: strand by strand lighter at the tips
    // and shadowed between, each hair its own shade.
    float grows = smoothstep(.02, .30, furMask);
    vec4 strands = furField(strandAt);
    float tip = max(strands.r * strands.g, strands.a * .92);
    albedo *= mix(1., mix(.90, 1.08, strands.b), grows);
    vec3 lie = normalize(groomDir + n * 1e-3);
    float tipCov;
    float tipSunOpen = dot(sunLight, vec3(1.)) > 0.
        ? csmShadow(relative + n * .05 + sun * .04, sun, sun, tipCov)
        : 0.;
    float coatSunLit = max(lit, smoothstep(.28, -.45, dot(n, sun)) * .88 * tipSunOpen * grows);
    radiance = coatLight(albedo, n, lie, view, sun, sunLight * coatSunLit * (1. - .35 * shut),
                         skyIrradiance(n, up, sun) * open, mix(1., .42 + .58 * tip, grows), rainWetness, vPrtScatter) +
               through * lit * sunLight;
  } else {
    // Skin and membrane, and the wet of an eye. Rain leaves a film on them.
    albedo *= mix(1., membrane ? .86 : .80, rainWetness);
    roughness = mix(roughness, min(roughness, .34), .8 * rainWetness);
    vec3 halfway = normalize(view + sun);
    float NoL = max(dot(n, sun), 0.), NoV = clamp(dot(n, view), 1e-4, 1.);
    float alpha = max(roughness * roughness, .003);
    // Living skin scatters most of what a film of lacquer would mirror.
    float gloss = kind == 73 ? 1. : mix(.50, .9, rainWetness);
    vec3 f0 = vec3(kind == 73 ? .05 : .028) * gloss, mirror = fresnelSchlick(f0, max(dot(view, halfway), 0.));
    vec3 direct = (albedo * (1. - mirror) * (1. - .22 * transmit) +
                   mirror * PI * distributionGGX(max(dot(n, halfway), 0.), alpha) * visibilityGGX(NoV, NoL, alpha)) * NoL;
    // The down on an ear or a wing shows against the light.
    if (kind != 73)
      direct += sqrt(albedo) * (.07 * pow(1. - NoV, 3.) * (.3 + .7 * NoL));
    radiance = (direct * lit * (1. - .35 * shut) + through * lit) * sunLight +
               surfaceAmbient(albedo, f0, roughness, n, view, up, open);
    // Blend velvet fur shading seamlessly across the furred shoulder root and
    // upper wing arm so the shoulder-wing-torso junction has zero hard seam.
    if (membrane) {
      float armFur = (1. - smoothstep(.04, .46 + .48 * uv.y, uv.x)) *
                     (.58 + .42 * smoothstep(0., .36, uv.y));
      float bodyFur = (1. - smoothstep(.05, 1.12, uv.x)) * smoothstep(.66, .95, uv.y);
      float wingFur = clamp(max(armFur, bodyFur), 0., 1.);
      if (wingFur > .01) {
        vec3 lie = normalize(up - n * dot(up, n) + vec3(1e-5, 0., 0.));
        vec3 furRad = coatLight(albedo, n, lie, view, sun, sunLight * lit * (1. - .35 * shut),
                                skyIrradiance(n, up, sun) * open, .74, rainWetness, vPrtScatter) +
                      through * lit * sunLight;
        radiance = mix(radiance, furRad, wingFur);
      }
    }
  }
  // Sunlit sand throws more light up at a belly than the grey ground the sky
  // probe assumes, and warmer.
  radiance += albedo * groundGlow * sunLight * (max(dot(up, sun), 0.) * .5 * (1. - dot(n, up)) * open);
  storeMaterial(albedo,n);
  color = vec4(radiance, 1.);
}
)GLSL";

// Short fur: shells of the body drawn one above another along the smoothed
// normal, each showing the strands that reach its height. All their light
// is worked out at the vertices.
inline const std::string runnerShellVertex = std::string(runnerPosedInputs) + R"GLSL(
uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir, lightUp, furWind, furSwing, uRunnerLife, sun;
uniform float shells, furLength, furFade, rainWetness, uTime;
)GLSL" + runnerStrandGLSL + fur_system::furPrtGLSL + R"GLSL(
out vec3 vNormal, vLie, vView, vSun, vSky;
out vec2 vUV, vStrand;
out vec4 vPrtScatter;
out float vHeight, vMask;
void main() {
  int kind = int(material + .5);
  float mask = kind == 70 || kind == 74 ? fur.x : 0.;
  // Nothing is drawn where no coat grows: face, ears, paws.
  gl_ClipDistance[0] = mask - .03;
  float h = pow((float(gl_InstanceID) + .5) / shells, 1.15);
  vec3 n = normalize(furNormal + vec3(1e-6, 0., 0.));
  float shakeAmt = clamp(uRunnerLife.x, 0., 1.);
  // The stalk of the tail carries a longer coat. Rain lays every coat flat;
  // coat-shaking puffs it out and smooth LOD fade settles it onto the skin.
  float reach = furLength * smoothstep(0., .85, mask) * (kind == 74 ? 2.6 : 1.) *
                (1. - .45 * rainWetness) * (1. + .35 * shakeAmt) * mix(.35, 1., furFade);
  // Wind, body inertia, and coat-shake twist comb the coat in passing waves.
  float speed = length(furWind);
  vec3 downwind = speed > 1e-4 ? furWind / speed : vec3(1., 0., 0.);
  float load = 1. - exp(-speed * .24);
  float wave = sin(dot(offset, downwind) * 16. - uTime * (5.2 + speed * .95) + dot(rest, vec3(11., 7., 13.)));
  float shakeWave = sin(uRunnerLife.y - 24. * rest.z + 9. * rest.y);
  vec3 shakeAxis = normalize(cross(n, abs(dot(n, lightUp)) < .9 ? lightUp : forwardDir) + vec3(1e-5));
  vec3 comb = groom * .85 - lightUp * .14 + downwind * (load * (.38 + .22 * wave)) +
              furSwing * .42 + shakeAxis * (shakeAmt * .75 * shakeWave);
  vec3 bend = comb - n * min(0., dot(comb, n));
  vec3 at = origin + offset + n * (reach * h * .94) + bend * (reach * h * h * .65);
  vNormal = n;
  vLie = normalize(mix(n, normalize(bend + downwind * (load * .30 * wave) + groom * .3 + vec3(1e-5)), .45 + .45 * h));
  vView = -at;
  vUV = meshUV;
  vStrand = strandPlace(rest, restNormal, fur.yzw);
  vMask = mask;
  vHeight = h;
  vSun = sunLit;
  vSky = skyLit;
  vec3 prtV = normalize(vView + vec3(1e-6, 0., 0.));
  vec3 prtL = normalize(sun + vec3(1e-6, 0., 0.));
  float coatRough = mix(.48, .24, clamp(rainWetness, 0., 1.));
  float coatLuma = mix(.42, .58, smoothstep(-.08, .14, rest.y));
  vPrtScatter = evalFurNeuralPRT(
      vec4(dot(n, prtL), clamp(dot(n, prtV), 0., 1.), dot(prtL, prtV), dot(vLie, prtL)),
      vec4(dot(vLie, prtV), h, coatRough, coatLuma));
  float depth = dot(at, forwardDir);
  gl_Position = projection * vec4(dot(at, rightDir), dot(at, upDir), -depth, 1.);
}
)GLSL";
inline const std::string runnerShellFragment = std::string(R"GLSL(#version 460 core
in vec3 vNormal, vLie, vView, vSun, vSky;
in vec2 vUV, vStrand;
in vec4 vPrtScatter;
in float vHeight, vMask;
out vec4 color;
uniform vec3 sun;
uniform float rainWetness, thicken, furFade;
uniform sampler2DArray runnerPack;
)GLSL") + runnerCoatGLSL + R"GLSL(
void main() {
  vec4 strands = furField(vStrand);
  float tip = max(strands.r * strands.g, strands.a * .92);
  vec3 n = normalize(vNormal), view = normalize(vView);
  // Seen square on the coat lets the painted skin show through. Toward the
  // silhouette the same hairs overlap into a soft edge.
  float grazing = pow(1. - clamp(dot(n, view), 0., 1.), 1.45);
  float feather = mix(.20, .34, vHeight) + max(fwidth(tip), .05);
  float cover = smoothstep(vHeight - feather, vHeight + feather * .45, tip + grazing * .18);
  float alpha = cover * (1. - smoothstep(.72, 1., vHeight)) * mix(.30, .86, grazing) * smoothstep(.03, .25, vMask);
  alpha = (1. - pow(1. - min(alpha, .98), thicken)) * furFade;
  if (alpha < .015) discard;
  vec4 paint = texture(runnerPack, vec3(vUV, 0.));
  vec3 albedo = pow(max(paint.rgb * mix(.88, 1., paint.a), vec3(.001)), vec3(2.2)) * mix(.92, 1.07, strands.b);
  color = vec4(coatLight(albedo, n, normalize(vLie), view, sun, vSun, vSky, vHeight, rainWetness, vPrtScatter), alpha);
}
)GLSL";

// Long hair: each lock a ribbon of eleven stations grown from one posed
// vertex of the body, groomed along the coat, hung by its own weight and
// blown by the wind.
inline const std::string runnerLockVertex = std::string(R"GLSL(#version 460 core
layout(location=0) in vec2 card;   // x across the ribbon -1..1, y root to tip 0..1
layout(location=1) in vec4 lock;   // body vertex, length, half width, zone + seed
layout(location=2) in vec2 rootUV; // where on the body's atlas the lock is rooted
uniform samplerBuffer roots;       // the posed body: offset, normal, coat normal, lie of the coat
uniform samplerBuffer rootLight;   // and the light on it: the star's, the sky's
uniform mat4 projection;
uniform vec3 origin, forwardDir, rightDir, upDir, lightUp, lightAhead, furWind, furSwing, uRunnerLife, sun;
uniform float rainWetness, furFade, uTime;
)GLSL") + fur_system::furPrtGLSL + R"GLSL(
out vec3 vNormal, vLie, vView, vSun, vSky;
out vec2 vCard, vUV;
out vec4 vPrtScatter;
out float vSeed;
void main() {
  int vertex = int(lock.x + .5), at = vertex * 4;
  vec3 rootP = texelFetch(roots, at).rgb;
  vec3 rootN = normalize(texelFetch(roots, at + 2).rgb + vec3(1e-6, 0., 0.));
  vec3 groom = texelFetch(roots, at + 3).rgb;
  float zone = floor(lock.w + 1e-4), seed = fract(lock.w), v = card.y;
  float shakeAmt = clamp(uRunnerLife.x, 0., 1.);
  float reach = lock.y * (1. - .30 * rainWetness) * furFade;
  float halfWidth = lock.z * (1. - .62 * v * v) * mix(.45, 1., furFade);
  float speed = length(furWind);
  vec3 downwind = speed > 1e-4 ? furWind / speed : vec3(1., 0., 0.);
  float load = 1. - exp(-speed * .20);
  vec3 crosswind = normalize(cross(downwind, abs(dot(downwind, lightUp)) < .9 ? lightUp : lightAhead));
  float along = dot(rootP, downwind), turn = seed * 6.283185;
  float gust = .65 + .35 * sin(uTime * 1.5 - along * 2. + turn * .4);
  float swell = sin(along * 8. + v * 4.2 - uTime * (4.4 + speed * .68) + turn);
  float flutter = sin(along * 18. + v * 9. - uTime * (10.5 + speed * 1.35) + turn * 2.1);
  float longLock = smoothstep(.018, .048, reach);
  vec3 blown = downwind * (load * (1.5 + .5 * gust + .3 * swell)) +
               crosswind * (load * (.30 * swell + .18 * flutter * v)) + lightUp * (load * .20 * swell * v);
  // A lock starts along the lie of the coat, then its weight and the wind
  // take it, and it trails what the body under it has just done.
  vec3 weight = -lightUp * mix(.22, .58, longLock) * (1. + .8 * rainWetness);
  // How far each kind of lock stands off the body: the tail's plume most,
  // the fringe under the belly least, and all of them less when wet.
  float stand = (zone < .5 ? .26 : zone < 1.5 ? .24 : zone < 2.5 ? .34 : zone < 3.5 ? .16 : zone < 4.5 ? .20 : .06) *
                (1. - .6 * rainWetness) + .26 * shakeAmt;
  vec3 shakeAxis = normalize(cross(rootN, abs(dot(rootN, lightAhead)) < .9 ? lightAhead : lightUp) + vec3(1e-5));
  vec3 shakeKick = shakeAxis * (shakeAmt * 1.25 * sin(uRunnerLife.y - 5.5 * v + turn * .5));
  vec3 lie = normalize(groom + rootN * (.12 + stand));
  vec3 tipRaw = groom * .72 + rootN * (1.3 * stand) + weight + blown * mix(.50, 1.5, longLock) + furSwing * .55 + shakeKick;
  vec3 tipDir = normalize(tipRaw - rootN * min(0., dot(tipRaw, rootN) * (1. - .75 * v)) + vec3(1e-5));
  float bent = pow(v, 1.25);
  vec3 spine = rootP + normalize(mix(lie, tipDir, bent * .70)) * (reach * v) +
               rootN * (reach * mix(.025, .06, longLock) * sin(3.14159265 * v));
  vec3 strand = normalize(mix(lie, tipDir, bent));
  // The ribbon turns part of the way to face the eye and no further, so it
  // never thins to a line and never stands off the coat like a scale.
  vec3 eyeward = normalize(-(origin + spine));
  vec3 flat_ = cross(strand, rootN), facing = cross(strand, eyeward);
  if (dot(flat_, facing) < 0.) facing = -facing;
  vec3 side = normalize(mix(dot(flat_, flat_) > 1e-8 ? normalize(flat_) : vec3(1., 0., 0.),
                            dot(facing, facing) > 1e-8 ? normalize(facing) : vec3(1., 0., 0.), .55));
  vec3 face = normalize(cross(side, strand) + vec3(1e-5));
  if (dot(face, rootN) < 0.) face = -face;
  vec3 p = origin + spine + side * (card.x * halfWidth) - face * (.14 * halfWidth * card.x * card.x);
  vNormal = normalize(mix(rootN, face, .35));
  vLie = strand;
  vView = -p;
  vCard = vec2(card.x * .5 + .5, v);
  vUV = rootUV;
  vSeed = seed;
  // The whole lock takes the light and shade of its root.
  vSun = texelFetch(rootLight, vertex * 2).rgb;
  vSky = texelFetch(rootLight, vertex * 2 + 1).rgb;
  vec3 prtN = vNormal;
  vec3 prtV = normalize(vView + vec3(1e-6, 0., 0.));
  if (dot(prtN, prtV) < 0.) prtN = -prtN;
  vec3 prtL = normalize(sun + vec3(1e-6, 0., 0.));
  float coatRough = mix(.34, .20, clamp(rainWetness, 0., 1.));
  float coatLuma = mix(.50, .62, step(.5, zone));
  vPrtScatter = evalFurNeuralPRT(
      vec4(dot(prtN, prtL), clamp(dot(prtN, prtV), 0., 1.), dot(prtL, prtV), dot(strand, prtL)),
      vec4(dot(strand, prtV), clamp(.22 + .78 * v, 0., 1.), coatRough, coatLuma));
  float depth = dot(p, forwardDir);
  gl_Position = projection * vec4(dot(p, rightDir), dot(p, upDir), -depth, 1.);
}
)GLSL";
inline const std::string runnerLockFragment = std::string(R"GLSL(#version 460 core
in vec3 vNormal, vLie, vView, vSun, vSky;
in vec2 vCard, vUV;
in vec4 vPrtScatter;
in float vSeed;
layout(location=0) out vec4 color;
uniform vec3 sun;
uniform float rainWetness, furFade;
uniform sampler2DArray runnerPack;
uniform sampler2D hairStrands; // r how much of a strand covers the texel, g its shade, b a number for each strand
)GLSL") + runnerCoatGLSL + R"GLSL(
void main() {
  vec4 strand = texture(hairStrands, vCard);
  // Pure soft alpha-blended gossamer locks (zero depth-buffer stipple spikes,
  // zero GTAO black halo, zero contact-shadow ghost streaks).
  float rootIn = smoothstep(0., .16, vCard.y);
  float tipOut = 1. - smoothstep(.78, 1., vCard.y);
  float alpha = clamp(strand.r * 1.12, 0., 1.) * rootIn * tipOut * furFade * .88;
  if (alpha < .018) discard;
  vec3 n = normalize(vNormal), view = normalize(vView);
  if (dot(n, view) < 0.) n = -n;
  vec4 paint = texture(runnerPack, vec3(vUV, 0.));
  vec3 albedo = pow(max(paint.rgb * mix(.86, 1.03, strand.g), vec3(.001)), vec3(2.2)) *
                mix(.94, 1.06, fract(strand.b + vSeed * .73));
  color = vec4(coatLight(albedo, n, normalize(vLie), view, sun, vSun, vSky, .22 + .78 * vCard.y, rainWetness, vPrtScatter), alpha);
}
)GLSL";

// TAA disocclusion mask for hair locks so moving fur silhouettes never smear
// or fizz against the background.
inline const std::string runnerLockMarkVertex = R"GLSL(#version 460 core
layout(location=0) in vec2 card;
layout(location=1) in vec4 lock;
uniform samplerBuffer roots;
uniform samplerBuffer pastRoots;
uniform mat4 projection;
uniform vec3 origin, forwardDir, rightDir, upDir, lightUp, lightAhead, furWind, furSwing, uRunnerLife, drift;
uniform float rainWetness, furFade, uTime, focal;
out float slip;
out vec2 vCard;
void main() {
  int vertex = int(lock.x + .5), at = vertex * 4;
  vec3 rootP = texelFetch(roots, at).rgb;
  vec3 pastRootP = texelFetch(pastRoots, at).rgb;
  vec3 rootN = normalize(texelFetch(roots, at + 2).rgb + vec3(1e-6, 0., 0.));
  vec3 groom = texelFetch(roots, at + 3).rgb;
  float zone = floor(lock.w + 1e-4), seed = fract(lock.w), v = card.y;
  float shakeAmt = clamp(uRunnerLife.x, 0., 1.);
  float reach = lock.y * (1. - .30 * rainWetness) * furFade;
  float halfWidth = lock.z * (1. - .62 * v * v) * mix(.45, 1., furFade);
  float speed = length(furWind);
  vec3 downwind = speed > 1e-4 ? furWind / speed : vec3(1., 0., 0.);
  float load = 1. - exp(-speed * .20);
  vec3 crosswind = normalize(cross(downwind, abs(dot(downwind, lightUp)) < .9 ? lightUp : lightAhead));
  float along = dot(rootP, downwind), turn = seed * 6.283185;
  float gust = .65 + .35 * sin(uTime * 1.5 - along * 2. + turn * .4);
  float swell = sin(along * 8. + v * 4.2 - uTime * (4.4 + speed * .68) + turn);
  float flutter = sin(along * 18. + v * 9. - uTime * (10.5 + speed * 1.35) + turn * 2.1);
  float longLock = smoothstep(.018, .048, reach);
  vec3 blown = downwind * (load * (1.5 + .5 * gust + .3 * swell)) +
               crosswind * (load * (.30 * swell + .18 * flutter * v)) + lightUp * (load * .20 * swell * v);
  vec3 weight = -lightUp * mix(.22, .58, longLock) * (1. + .8 * rainWetness);
  float stand = (zone < .5 ? .26 : zone < 1.5 ? .24 : zone < 2.5 ? .34 : zone < 3.5 ? .16 : zone < 4.5 ? .20 : .06) *
                (1. - .6 * rainWetness) + .26 * shakeAmt;
  vec3 shakeAxis = normalize(cross(rootN, abs(dot(rootN, lightAhead)) < .9 ? lightAhead : lightUp) + vec3(1e-5));
  vec3 shakeKick = shakeAxis * (shakeAmt * 1.25 * sin(uRunnerLife.y - 5.5 * v + turn * .5));
  vec3 lie = normalize(groom + rootN * (.12 + stand));
  vec3 tipRaw = groom * .72 + rootN * (1.3 * stand) + weight + blown * mix(.50, 1.5, longLock) + furSwing * .55 + shakeKick;
  vec3 tipDir = normalize(tipRaw - rootN * min(0., dot(tipRaw, rootN) * (1. - .75 * v)) + vec3(1e-5));
  float bent = pow(v, 1.25);
  vec3 spine = rootP + normalize(mix(lie, tipDir, bent * .70)) * (reach * v) +
               rootN * (reach * mix(.025, .06, longLock) * sin(3.14159265 * v));
  vec3 strand = normalize(mix(lie, tipDir, bent));
  vec3 eyeward = normalize(-(origin + spine));
  vec3 flat_ = cross(strand, rootN), facing = cross(strand, eyeward);
  if (dot(flat_, facing) < 0.) facing = -facing;
  vec3 side = normalize(mix(dot(flat_, flat_) > 1e-8 ? normalize(flat_) : vec3(1., 0., 0.),
                            dot(facing, facing) > 1e-8 ? normalize(facing) : vec3(1., 0., 0.), .55));
  vec3 face = normalize(cross(side, strand) + vec3(1e-5));
  if (dot(face, rootN) < 0.) face = -face;
  vec3 p = origin + spine + side * (card.x * halfWidth) - face * (.14 * halfWidth * card.x * card.x);
  float depth = dot(p, forwardDir);
  float whipMotion = (length(furSwing) * .018 + shakeAmt * .045) * v;
  slip = (length(drift + rootP - pastRootP) + whipMotion) / max(depth, .05) * focal;
  vCard = vec2(card.x * .5 + .5, v);
  gl_Position = projection * vec4(dot(p, rightDir), dot(p, upDir), -depth, 1.);
}
)GLSL";
inline constexpr char runnerLockMarkFragment[] = R"GLSL(#version 460 core
layout(binding=0) uniform sampler2D sceneDepth;
uniform sampler2D hairStrands;
uniform int reversedZ;
in float slip;
in vec2 vCard;
out vec4 color;
void main() {
  if (texture(hairStrands, vCard).r < .14) discard;
  float stored = texelFetch(sceneDepth, ivec2(gl_FragCoord.xy), 0).r;
  if (reversedZ != 0 ? stored > gl_FragCoord.z * 1.006 : stored < gl_FragCoord.z * .9994) discard;
  color = vec4(0., 0., 0., .10 * smoothstep(.25, 1.1, slip));
}
)GLSL";

// Where a paw stands and under the belly the ground is shut in from the sky.
// Drawn over the finished scene as a soft darkening, read off the depth
// buffer so it lies on whatever is there: sand, rock, a plant.
inline constexpr char runnerContactVertex[] = R"GLSL(#version 460 core
layout(location=0) in vec2 corner;
uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir, centre;
uniform float reach;
out vec3 relative;
void main() {
  relative = centre + (rightDir * corner.x + upDir * corner.y) * reach;
  gl_Position = projection * vec4(dot(relative, rightDir), dot(relative, upDir), -dot(relative, forwardDir), 1.);
}
)GLSL";
inline constexpr char runnerContactFragment[] = R"GLSL(#version 460 core
layout(binding=0) uniform sampler2D sceneDepth;
uniform vec3 forwardDir, centre, across, along, rise; // half-axes of the patch, and the ground's normal
uniform float nearZ, farZ, strength;
uniform int reversedZ;
in vec3 relative;
out vec4 color;
void main() {
  float stored = texelFetch(sceneDepth, ivec2(gl_FragCoord.xy), 0).r;
  if (reversedZ != 0 ? stored <= 0. : stored >= 1.) discard;
  float depth = reversedZ != 0 ? nearZ / stored : nearZ * farZ / ((1. - stored) * farZ + stored * nearZ);
  vec3 ray = normalize(relative);
  vec3 q = ray * (depth / max(dot(ray, forwardDir), 1e-4)) - centre;
  vec2 place = vec2(dot(q, across) / dot(across, across), dot(q, along) / dot(along, along));
  float lift = dot(q, rise);
  // Darkest on the ground itself, gone a finger's width up the paw.
  float shade = strength * exp(-2.4 * dot(place, place)) * (1. - smoothstep(.004, .030, lift)) *
                (1. - smoothstep(.03, .09, -lift));
  if (shade < .004) discard;
  color = vec4(0., 0., 0., shade);
}
)GLSL";

// Marks where the animal moved against the ground. The temporal resolve
// re-projects a pixel as if nothing in the scene moved; alpha below one in
// the HDR target tells it to show such a pixel as drawn (planet_post.hpp).
inline constexpr char runnerMarkFragment[] = R"GLSL(#version 460 core
layout(binding=0) uniform sampler2D sceneDepth;
uniform int reversedZ;
in float slip;
out vec4 color;
void main() {
  // Anything nearer than this fragment hides the animal.
  float stored = texelFetch(sceneDepth, ivec2(gl_FragCoord.xy), 0).r;
  if (reversedZ != 0 ? stored > gl_FragCoord.z * 1.004 : stored < gl_FragCoord.z * .9996) discard;
  color = vec4(0., 0., 0., .07 * smoothstep(.3, 1.2, slip));
}
)GLSL";

inline constexpr char runnerWakeVertex[] = R"GLSL(#version 460 core
layout(location=0) in vec3 relative; // from the eye
layout(location=1) in vec4 shape;    // xy across the sprite, z opacity, w 0 drop 1 dust 2 wing mist 3 spray mist 4 chip
layout(location=2) in vec3 tintIn;
uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir;
out vec4 form;
out vec3 relPos, vTint;
out float eyeDepth;
void main() {
  form = shape;
  relPos = relative;
  vTint = tintIn;
  eyeDepth = dot(relative, forwardDir);
  gl_Position = projection * vec4(dot(relative, rightDir), dot(relative, upDir), -eyeDepth, 1.);
}
)GLSL";

inline const std::string runnerWakeFragment = std::string(R"GLSL(#version 460 core
layout(binding=0) uniform sampler2D sceneDepth;
uniform vec3 planetUp;
uniform float altitude, nearZ, farZ;
uniform int reversedZ;
in vec4 form;
in vec3 relPos, vTint;
in float eyeDepth;
out vec4 color;
)GLSL") + pbrGLSL + skyProbeGLSL + shadowGLSL + farShadowGLSL +
                                           terrainLightGLSL + R"GLSL(
void main() {
  float stored = texelFetch(sceneDepth, ivec2(gl_FragCoord.xy), 0).r;
  float behind = reversedZ != 0 ? nearZ / max(stored, 1e-30) : nearZ * farZ / ((1. - stored) * farZ + stored * nearZ);
  float soft = clamp((behind - eyeDepth) / .08, 0., 1.);
  int kind = int(form.w + .5);
  // A ribbon is soft across its width, a drop is a short streak, a chip is an
  // angular rock/bark fragment, and dust and mist are round and soft.
  float chipR = max(abs(form.x) * .85 + abs(form.y) * .45, abs(form.y) * .85 + abs(form.x) * .35);
  float shapeAlpha = kind == 2   ? 1. - smoothstep(.1, 1., abs(form.x))
                     : kind == 0 ? (1. - smoothstep(.3, 1., abs(form.x))) * (1. - smoothstep(.6, 1., abs(form.y)))
                     : kind == 4 ? 1. - smoothstep(.55, .92, chipR)
                                 : max(0., exp(-3.5 * dot(form.xy, form.xy)) - .03);
  float alpha = form.z * shapeAlpha * soft;
  if (alpha < .004) discard;
  float cov;
  float lit = csmShadow(relPos, planetUp, sun, cov);
  vec3 light = sunColorAt(planetUp, altitude) * (.62 * lit) +
               skyIrradiance(planetUp, planetUp, sun) * mix(.62, 1.10, lit);
  color = vec4(vTint * light, alpha);
}
)GLSL";

class RunnerView {
  Program pose{runnerPoseVertex.c_str(), "#version 460 core\nvoid main(){}\n"},
      body{runnerVertex.c_str(), runnerFragment.c_str()},
      coatLit{runnerCoatLightVertex.c_str(), "#version 460 core\nvoid main(){}\n"},
      shell{runnerShellVertex.c_str(), runnerShellFragment.c_str()},
      locks{runnerLockVertex.c_str(), runnerLockFragment.c_str()},
      gather{runnerStripVertex, runnerLightFragment.c_str()},
      contact{runnerContactVertex, runnerContactFragment},
      caster{runnerCasterVertex.c_str(), casterFragment},
      mark{runnerVertex.c_str(), runnerMarkFragment},
      lockMark{runnerLockMarkVertex.c_str(), runnerLockMarkFragment},
      wake{runnerWakeVertex, runnerWakeFragment.c_str()};
  GLuint sculpt = 0, mesh = 0, wakeArray = 0, wakeBuffer = 0, indices = 0,
         restBuffer = 0, posed[2]{}, posedRoots[2]{}, lit = 0, litRoots = 0,
         runnerPack = 0,
         furStrands = 0, hairStrands = 0, lockArray = 0, lockCard = 0,
         lockBuffer = 0, lightStrip = 0, lightTarget = 0, patchArray = 0,
         patchBuffer = 0;
  GLsizei vertexCount = 0, indexCount = 0, coatIndexCount = 0, lockCount = 0,
          wakeCount = 0;
  int current = 0;
  bool remembered = false, hasWingTex = false;
  PlanetRunner::Pose here{};
  Axis pastOrigin{0, 0, 0};
  V3 origin{}, drift{}, swing{}, pastVelWorld{}, pastForwardWorld{};
  double pastTime = 0.;
  float umbra = 1;

  // A posed vertex: offset, normal, the normal the coat stands along and
  // the lie of the coat.
  static constexpr int posedFloats = 12;
  // Stations along a lock of hair.
  static constexpr int lockStations = 11;
  // Depth of the short coat in metres, and how many shells show it close to.
  static constexpr float coatDepth = .0030f;
  static constexpr int coatShells = 14;

  // GPU time of the animal's own passes, for OUTCROP_RUNNER_STATS.
  enum Stage { Posing, Shadow, Scene, Coat, Effects, Stages };
  const bool timed = std::getenv("OUTCROP_RUNNER_STATS") != nullptr;
  GLuint clocks[Stages]{};
  bool clocked[Stages]{};
  std::vector<std::array<double, Stages>> spent;
  void begin(Stage stage) {
    if (timed)
      glBeginQuery(GL_TIME_ELAPSED, clocks[stage]);
  }
  void end(Stage stage) {
    if (!timed)
      return;
    glEndQuery(GL_TIME_ELAPSED);
    clocked[stage] = true;
  }
  void collect() {
    if (!timed)
      return;
    std::array<double, Stages> frame{};
    bool any = false;
    for (int i = 0; i < Stages; ++i) {
      if (!clocked[i])
        continue;
      GLuint64 elapsed = 0;
      glGetQueryObjectui64v(clocks[i], GL_QUERY_RESULT, &elapsed);
      frame[i] = double(elapsed) * 1e-6;
      clocked[i] = false;
      any = true;
    }
    if (any)
      spent.push_back(frame);
  }

  void view(Program &shader, const RenderFrame &frame) {
    shader.set("projection", sceneProjection(frame));
    shader.set("forwardDir", frame.forward);
    shader.set("rightDir", frame.right);
    shader.set("upDir", frame.up);
    shader.set("origin", origin);
  }
  void drawMesh() const {
    glBindVertexArray(mesh);
    glDrawElements(GL_TRIANGLES, indexCount, GL_UNSIGNED_INT, nullptr);
  }

  // Axes the gathered light is laid out on: up, level toward the star, and
  // square to both.
  struct LightAxes {
    V3 up, ahead, side;
  };
  LightAxes lightAxes(const RenderFrame &frame) const {
    V3 up = here.up.render();
    V3 level = frame.sun - up * dot(frame.sun, up);
    V3 ahead = dot(level, level) > 1e-6f ? unit(level) : unit(cross(up, frame.right));
    return {up, ahead, cross(up, ahead)};
  }
  void lighting(Program &shader, const LightAxes &axes, int unit) {
    shader.set("lightUp", axes.up);
    shader.set("lightAhead", axes.ahead);
    shader.set("lightSide", axes.side);
    glBindTextureUnit(unit, lightStrip);
    shader.set("runnerLight", unit);
  }
  // How many shells of short fur are worth drawing: about three for every
  // two pixels the depth of the coat covers on screen, since shells closer
  // together than that cannot be told apart. `pixel` is the size of a pixel
  // at the animal, in metres. Over 8..13.5 m the coat fades smoothly into the
  // lit skin with no hard pop.
  static constexpr float coatFadeStart = 8.0f, coatReach = 13.5f;
  static float coatFadeAt(float distance) {
    return 1.f - cliff_flight::ease((distance - coatFadeStart) /
                                    (coatReach - coatFadeStart));
  }
  static int shellsAt(float distance, float pixel) {
    if (distance >= coatReach)
      return 0;
    return std::clamp(int(std::ceil(1.5f * coatDepth / std::max(pixel, 1e-5f))),
                      distance < 5.f ? 3 : 2, coatShells);
  }
  // Surface clearance measured along state.surfaceUp from planted paws so
  // climbing on boulders, cliffs, and trunks stays richly grounded.
  static float surfaceClearanceOf(const PlanetRunner &runner) {
    const auto &s = runner.state;
    float gripSum = 0.f, clearSum = 0.f;
    for (const auto &limb : s.limbs) {
      float g = std::clamp(limb.gripStrength, 0.f, 1.f);
      if (g > .05f) {
        float d = dot(s.pos - limb.worldGrip, s.surfaceUp);
        clearSum += std::max(0.f, d) * g;
        gripSum += g;
      }
    }
    return gripSum > .05f ? clearSum / gripSum : float(runner.around.clearance);
  }

public:
  // Metres around the animal that the first shadow cascade closes to.
  static constexpr float shadowReach = 8;

  RunnerView() {
    auto rmesh = cliff_flight::buildRunnerMesh(FLIGHT_BODY_PATH);
    vertexCount = GLsizei(rmesh.verts.size());
    indexCount = GLsizei(rmesh.indices.size());
    // The triangles that carry any coat, after the whole mesh in the same
    // index buffer: shells are drawn from these alone.
    for (size_t i = 0; i + 2 < rmesh.bodyIndexCount; i += 3) {
      bool furred = false;
      for (int k = 0; k < 3; ++k) {
        const auto &v = rmesh.verts[rmesh.indices[i + k]];
        furred |= (v.kind == 70.f || v.kind == 74.f) && v.furLen >= .03f;
      }
      if (furred)
        rmesh.indices.insert(rmesh.indices.end(),
                             {rmesh.indices[i], rmesh.indices[i + 1],
                              rmesh.indices[i + 2]});
    }
    coatIndexCount = GLsizei(rmesh.indices.size()) - indexCount;
    runnerPack = loadRunnerPack(fs::path(FLIGHT_BODY_PATH).parent_path(), &hasWingTex);
    furStrands = fur_system::createStrandTexture();
    hairStrands = fur_system::createHairCardTexture();

    using RV = cliff_flight::RunnerVertex;
    glCreateBuffers(1, &restBuffer);
    glNamedBufferStorage(restBuffer, rmesh.verts.size() * sizeof(RV),
                         rmesh.verts.data(), 0);
    glCreateBuffers(1, &indices);
    glNamedBufferStorage(indices, rmesh.indices.size() * sizeof(uint32_t),
                         rmesh.indices.data(), 0);
    glCreateBuffers(2, posed);
    glCreateTextures(GL_TEXTURE_BUFFER, 2, posedRoots);
    for (int i = 0; i < 2; ++i) {
      glNamedBufferStorage(posed[i],
                           rmesh.verts.size() * posedFloats * sizeof(float),
                           nullptr, GL_DYNAMIC_STORAGE_BIT);
      // The same buffer read three floats at a time, for the roots of hair.
      glTextureBuffer(posedRoots[i], GL_RGB32F, posed[i]);
    }
    auto attribute = [](GLuint array, GLuint slot, GLuint binding, int size,
                        GLuint offset) {
      glEnableVertexArrayAttrib(array, slot);
      glVertexArrayAttribFormat(array, slot, size, GL_FLOAT, GL_FALSE, offset);
      glVertexArrayAttribBinding(array, slot, binding);
    };
    // The sculpt, as poseRunner() reads it.
    glCreateVertexArrays(1, &sculpt);
    glVertexArrayVertexBuffer(sculpt, 0, restBuffer, 0, sizeof(RV));
    attribute(sculpt, 0, 0, 3, offsetof(RV, pos));
    attribute(sculpt, 1, 0, 3, offsetof(RV, normal));
    attribute(sculpt, 2, 0, 2, offsetof(RV, u));
    attribute(sculpt, 3, 0, 1, offsetof(RV, kind));
    attribute(sculpt, 4, 0, 2, offsetof(RV, texU));
    attribute(sculpt, 5, 0, 4, offsetof(RV, furLen));
    attribute(sculpt, 6, 0, 3, offsetof(RV, smoothNormal));
    // The posed mesh: bindings 1 and 2 take this frame's vertices and the
    // last one's.
    glCreateVertexArrays(1, &mesh);
    glVertexArrayVertexBuffer(mesh, 0, restBuffer, 0, sizeof(RV));
    glVertexArrayElementBuffer(mesh, indices);
    attribute(mesh, 0, 1, 3, 0);
    attribute(mesh, 1, 1, 3, 3 * sizeof(float));
    attribute(mesh, 2, 0, 3, offsetof(RV, pos));
    attribute(mesh, 3, 0, 2, offsetof(RV, u));
    attribute(mesh, 4, 0, 1, offsetof(RV, kind));
    attribute(mesh, 5, 2, 3, 0);
    attribute(mesh, 6, 0, 2, offsetof(RV, texU));
    attribute(mesh, 7, 0, 4, offsetof(RV, furLen));
    attribute(mesh, 8, 1, 3, 6 * sizeof(float));
    attribute(mesh, 9, 1, 3, 9 * sizeof(float));
    attribute(mesh, 10, 0, 3, offsetof(RV, smoothNormal));
    // The light on each vertex of the coat, six floats: the star's, the sky's.
    glCreateBuffers(1, &lit);
    glNamedBufferStorage(lit, rmesh.verts.size() * 6 * sizeof(float), nullptr,
                         GL_DYNAMIC_STORAGE_BIT);
    glCreateTextures(GL_TEXTURE_BUFFER, 1, &litRoots);
    glTextureBuffer(litRoots, GL_RGB32F, lit);
    glVertexArrayVertexBuffer(mesh, 3, lit, 0, 6 * sizeof(float));
    attribute(mesh, 11, 3, 3, 0);
    attribute(mesh, 12, 3, 3, 3 * sizeof(float));

    // The pose leaves through transform feedback, which is fixed at link.
    const char *captured[] = {"posed", "posedNormal", "posedSmooth",
                              "posedGroom"};
    glTransformFeedbackVaryings(pose.id, 4, captured, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(pose.id);
    GLint linked = 0;
    glGetProgramiv(pose.id, GL_LINK_STATUS, &linked);
    if (!linked)
      throw std::runtime_error("Cliff Runner pose program failed to link");
    const char *lights[] = {"litSun", "litSky"};
    glTransformFeedbackVaryings(coatLit.id, 2, lights, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(coatLit.id);
    glGetProgramiv(coatLit.id, GL_LINK_STATUS, &linked);
    if (!linked)
      throw std::runtime_error("Cliff Runner coat light program failed to link");

    // Locks of long hair: one ribbon, drawn once for each lock.
    std::vector<float> ribbon;
    for (int i = 0; i < lockStations; ++i)
      for (float across : {-1.f, 1.f})
        ribbon.insert(ribbon.end(), {across, i / float(lockStations - 1)});
    struct Lock {
      float vertex, length, halfWidth, seed, u, v;
    };
    std::vector<Lock> grown;
    for (const auto &lock : rmesh.hairLocks)
      grown.push_back({float(lock.vertex), lock.length, lock.halfWidth,
                       lock.seed, rmesh.verts[lock.vertex].texU,
                       rmesh.verts[lock.vertex].texV});
    lockCount = GLsizei(grown.size());
    glCreateBuffers(1, &lockCard);
    glNamedBufferStorage(lockCard, ribbon.size() * sizeof(float), ribbon.data(), 0);
    glCreateBuffers(1, &lockBuffer);
    glNamedBufferStorage(lockBuffer, std::max<size_t>(grown.size(), 1) * sizeof(Lock),
                         grown.data(), 0);
    glCreateVertexArrays(1, &lockArray);
    glVertexArrayVertexBuffer(lockArray, 0, lockCard, 0, 2 * sizeof(float));
    glVertexArrayVertexBuffer(lockArray, 1, lockBuffer, 0, sizeof(Lock));
    glVertexArrayBindingDivisor(lockArray, 1, 1);
    attribute(lockArray, 0, 0, 2, 0);
    attribute(lockArray, 1, 1, 4, 0);
    attribute(lockArray, 2, 1, 2, 4 * sizeof(float));

    // The strip the frame's light is gathered into.
    glCreateTextures(GL_TEXTURE_2D, 1, &lightStrip);
    glTextureStorage2D(lightStrip, 1, GL_RGBA16F, 8, 1);
    glTextureParameteri(lightStrip, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteri(lightStrip, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glCreateFramebuffers(1, &lightTarget);
    glNamedFramebufferTexture(lightTarget, GL_COLOR_ATTACHMENT0, lightStrip, 0);

    const float square[] = {-1, -1, 1, -1, -1, 1, 1, 1};
    glCreateBuffers(1, &patchBuffer);
    glNamedBufferStorage(patchBuffer, sizeof(square), square, 0);
    glCreateVertexArrays(1, &patchArray);
    glVertexArrayVertexBuffer(patchArray, 0, patchBuffer, 0, 2 * sizeof(float));
    attribute(patchArray, 0, 0, 2, 0);

    glCreateVertexArrays(1, &wakeArray);
    glCreateBuffers(1, &wakeBuffer);
    glNamedBufferData(wakeBuffer, wakeCapacity * 10 * sizeof(float), nullptr,
                      GL_STREAM_DRAW);
    glVertexArrayVertexBuffer(wakeArray, 0, wakeBuffer, 0, 10 * sizeof(float));
    attribute(wakeArray, 0, 0, 3, 0);
    attribute(wakeArray, 1, 0, 4, 3 * sizeof(float));
    attribute(wakeArray, 2, 0, 3, 7 * sizeof(float));
    if (timed)
      glGenQueries(Stages, clocks);
  }
  RunnerView(const RunnerView &) = delete;
  ~RunnerView() {
    report();
    if (timed)
      glDeleteQueries(Stages, clocks);
    const GLuint arrays[] = {sculpt, mesh, wakeArray, lockArray, patchArray};
    glDeleteVertexArrays(GLsizei(std::size(arrays)), arrays);
    const GLuint buffers[] = {restBuffer, indices,     wakeBuffer,
                              lockCard,   lockBuffer,  patchBuffer,
                              posed[0],   posed[1],    lit};
    glDeleteBuffers(GLsizei(std::size(buffers)), buffers);
    const GLuint textures[] = {runnerPack,    furStrands,    hairStrands,
                               posedRoots[0], posedRoots[1], lightStrip,
                               litRoots};
    glDeleteTextures(GLsizei(std::size(textures)), textures);
    glDeleteFramebuffers(1, &lightTarget);
  }

  // After the animal has been placed somewhere new there is no last frame.
  void forget() { remembered = false; }

  // Median GPU milliseconds per stage over the frames drawn so far.
  std::array<double, Stages + 1> timings() {
    std::array<double, Stages + 1> median{};
    if (spent.empty())
      return median;
    std::vector<double> column(spent.size());
    for (int i = 0; i <= Stages; ++i) {
      for (size_t k = 0; k < spent.size(); ++k) {
        column[k] = 0;
        for (int j = 0; j < Stages; ++j)
          if (i == Stages || i == j)
            column[k] += spent[k][j];
      }
      std::sort(column.begin(), column.end());
      median[i] = column[column.size() / 2];
    }
    return median;
  }
  void report() {
    collect();
    if (spent.empty())
      return;
    auto t = timings();
    std::cerr << std::fixed << std::setprecision(3) << "runner GPU ms, median of "
              << spent.size() << " frames: pose " << t[Posing] << " shadow "
              << t[Shadow] << " skin " << t[Scene] << " coat " << t[Coat]
              << " contact, mark and wake " << t[Effects] << " total "
              << t[Stages] << " | " << vertexCount << " vertices, "
              << indexCount / 3 << " triangles, " << lockCount << " locks\n";
  }

  // Pose the animal for this frame. Call once, before any of the draws.
  void prepare(const RenderFrame &frame, const PlanetRunner &runner) {
    collect();
    begin(Posing);
    const auto &s = runner.state;
    here = runner.pose();
    origin = (here.origin - frame.eyeD).render();
    drift = remembered ? (here.origin - pastOrigin).render() : V3{};
    pastOrigin = here.origin;
    umbra = runner.around.shade;

    // Dynamic fur inertia: linear acceleration drag, angular turn whip, and
    // coat-shake twist impulse.
    double nowSec = runner.seconds();
    float frameDt = remembered
                        ? std::clamp(float(nowSec - pastTime), 1.f / 240.f, .1f)
                        : (1.f / 60.f);
    V3 velWorld = here.turn(s.velocity);
    V3 fwdWorld = here.turn(s.frame.forward);
    V3 upWorld = here.turn(s.frame.up);
    V3 rightWorld = here.turn(s.frame.right);
    V3 accel =
        remembered ? (velWorld - pastVelWorld) * (1.f / frameDt) : V3{};
    float aLen = cliff_flight::length(accel);
    if (aLen > 28.f)
      accel = accel * (28.f / aLen);
    V3 angVel =
        remembered ? cross(pastForwardWorld, fwdWorld) * (1.f / frameDt) : V3{};
    V3 whip = cross(angVel, fwdWorld * -.18f);
    float shakeAmt = std::clamp(s.rig.life.x, 0.f, 1.f);
    V3 shakeWhip =
        rightWorld * (shakeAmt * 1.45f * std::cos(s.rig.life.y)) +
        upWorld * (shakeAmt * .45f * std::sin(2.f * s.rig.life.y));
    V3 push = velWorld * -.020f + accel * -.045f + whip * .35f + shakeWhip;
    float pLen = cliff_flight::length(push);
    if (pLen > 1.8f)
      push = push * (1.8f / pLen);
    float blend = 1.f - std::exp(-14.f * frameDt);
    swing = remembered ? swing + (push - swing) * blend : push;
    pastVelWorld = velWorld;
    pastForwardWorld = fwdWorld;
    pastTime = nowSec;

    auto u = cliff_flight::runnerUniforms(s);
    pose.use();
    pose.set("uTime", float(nowSec));
    pose.set("uRunnerPos", V3{});
    pose.set("uRunnerFrameR", rightWorld);
    pose.set("uRunnerFrameU", upWorld);
    pose.set("uRunnerFrameF", fwdWorld);
    pose.set("uRunnerWing", u.wing);
    pose.set("uRunnerMuscle", u.muscle);
    pose.set("uRunnerSpring", u.spring);
    pose.set("uRunnerSpine", u.spine);
    pose.set("uRunnerCurve", u.curve);
    pose.set("uRunnerHead", u.head);
    pose.set("uRunnerEars", u.ears);
    pose.set("uRunnerAero", u.aero);
    pose.set("uRunnerLife", u.life);
    pose.set("uRunnerTrim", u.trim);
    pose.set("uRunnerTail", u.tail);
    pose.set("uRunnerTailYaw", u.tailYaw[0], u.tailYaw[1], u.tailYaw[2],
             u.tailYaw[3]);
    pose.set("uRunnerTailPitch", u.tailPitch[0], u.tailPitch[1], u.tailPitch[2],
             u.tailPitch[3]);
    if (GLint loc = pose.loc("uRunnerTailRoll"); loc >= 0)
      glUniform2f(loc, u.tailRoll[0], u.tailRoll[1]);
    pose.set("uRunnerExpr", u.expr[0], u.expr[1], u.expr[2], u.expr[3]);
    pose.set("uRunnerClimbTail", u.climbTail[0], u.climbTail[1], u.climbTail[2],
             u.climbTail[3]);
    pose.set("uRunnerLoad", u.load[0], u.load[1], u.load[2], u.load[3]);
    pose.set("uLimbEnd[0]", u.limbEnd.data(), 4);
    pose.set("uLimbNorm[0]", u.limbNorm.data(), 4);
    if (GLint loc = pose.loc("uRunnerNight"); loc >= 0)
      glUniform2f(loc, s.nightAdapt, s.echoPing);

    current = 1 - current;
    glBindVertexArray(sculpt);
    glEnable(GL_RASTERIZER_DISCARD);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, posed[current]);
    glBeginTransformFeedback(GL_POINTS);
    glDrawArrays(GL_POINTS, 0, vertexCount);
    glEndTransformFeedback();
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, 0);
    glDisable(GL_RASTERIZER_DISCARD);
    const GLsizei stride = posedFloats * sizeof(float);
    glVertexArrayVertexBuffer(mesh, 1, posed[current], 0, stride);
    glVertexArrayVertexBuffer(mesh, 2, posed[remembered ? 1 - current : current],
                              0, stride);
    remembered = true;
    end(Posing);
  }

  // The animal relative to the eye, for Shadows::fit.
  V3 focus() const { return origin; }

  // Depth into the cascade that was closed around the animal. The wider
  // ones could not resolve it.
  void drawCasters(const RenderFrame &, int cascade, const Matrix &lightVP) {
    if (cascade != 0 || umbra < .02f)
      return;
    begin(Shadow);
    caster.use();
    caster.set("lightVP", lightVP);
    caster.set("origin", origin);
    caster.set("umbra", umbra);
    drawMesh();
    end(Shadow);
  }

  // The lit animal into the scene target: skin, then long hair, then the
  // short coat over both. Leaves alpha at one.
  void draw(const RenderFrame &frame, const SurfaceLighting &light,
            const PlanetRunner &runner) {
    begin(Scene);
    const auto &s = runner.state;
    const LightAxes axes = lightAxes(frame);
    const float altitude = float(runner.altitude());
    bool standing = s.contact != cliff_flight::Contact::Air &&
                    s.contact != cliff_flight::Contact::Water;
    const float surfClear = standing ? surfaceClearanceOf(runner)
                                     : float(runner.around.clearance);
    const float gap =
        std::max(0.f, surfClear - cliff_flight::RestRig::nominalHeight);
    const float wet = std::max(light.sky.wetness, s.wetLevel);

    // The frame's light on the animal, gathered once.
    GLint target = 0, port[4]{};
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &target);
    glGetIntegerv(GL_VIEWPORT, port);
    glBindFramebuffer(GL_FRAMEBUFFER, lightTarget);
    glViewport(0, 0, 8, 1);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    gather.use();
    light.apply(gather, 9);
    gather.set("lightUp", axes.up);
    gather.set("lightAhead", axes.ahead);
    gather.set("lightSide", axes.side);
    gather.set("altitude", altitude);
    glBindVertexArray(patchArray);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glBindFramebuffer(GL_FRAMEBUFFER, GLuint(target));
    glViewport(port[0], port[1], port[2], port[3]);

    glEnable(GL_DEPTH_TEST);
    glDepthFunc(sceneDepthFunc(frame));
    glDepthMask(GL_TRUE);
    body.use();
    view(body, frame);
    light.apply(body, 9);
    body.set("rainWetness", wet);
    lighting(body, axes, 2);
    body.set("planetUp", axes.up);
    body.set("altitude", altitude);
    body.set("groundGap", gap);
    // The surface the animal stands or climbs on, for paw and belly AO.
    V3 ground = here.turn(s.surfaceUp);
    float nearGround = standing ? 1 - cliff_flight::ease(gap / .12f) : 0.f;
    V3 surfDir = standing ? ground : axes.up;
    body.set("groundAt", origin - surfDir * surfClear);
    body.set("groundUp", surfDir);
    body.set("groundNear", nearGround);
    const auto &province = runner.around.province;
    body.set("groundGlow",
             V3{.46f, .26f, .08f} *
                 (runner.around.ground.wet()
                      ? 0.f
                      : std::clamp(province.dry - .5f * province.wet, 0.f, 1.f)));
    body.set("uRunnerWing", V3{s.phase, s.effort, s.spread});
    body.set("uRunnerExpr", s.rig.expression.x, s.rig.expression.y,
             s.rig.expression.z, s.rig.wallFoldBack);
    if (GLint loc = body.loc("uRunnerNight"); loc >= 0)
      glUniform2f(loc, s.nightAdapt, s.echoPing);
    if (runnerPack)
      glBindTextureUnit(0, runnerPack);
    glBindTextureUnit(1, furStrands);
    body.set("runnerPack", 0);
    body.set("furStrands", 1);
    body.set("uHasRunnerTex", runnerPack ? 1.f : 0.f);
    body.set("uHasWingTex", hasWingTex ? 1.f : 0.f);
    drawMesh();
    end(Scene);

    // Close to, the coat is drawn in depth. Over 8..13.5 m shells and locks
    // fade smoothly into the lit skin without popping.
    begin(Coat);
    const float distance = cliff_flight::length(origin);
    const float pixel = distance * 2 * std::tan(.5f * frame.fov) / float(std::max(port[3], 1));
    const float furFade = coatFadeAt(distance);
    const int layers =
        (runnerPack && furFade > .01f) ? shellsAt(distance, pixel) : 0;
    if (layers > 0) {
      // The air through the coat: the wind less the animal's own way.
      const V3 wind = here.turn(runner.around.wind - s.velocity);
      const float time = float(runner.seconds());
      // The light on the coat, once for every shell and lock.
      coatLit.use();
      coatLit.set("origin", origin);
      coatLit.set("sun", frame.sun);
      coatLit.set("groundOpen",
                  .62f * (.68f + .32f * cliff_flight::ease(gap / .6f)));
      light.apply(coatLit, 9);
      lighting(coatLit, axes, 2);
      glBindVertexArray(mesh);
      glEnable(GL_RASTERIZER_DISCARD);
      glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, lit);
      glBeginTransformFeedback(GL_POINTS);
      glDrawArrays(GL_POINTS, 0, vertexCount);
      glEndTransformFeedback();
      glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, 0);
      glDisable(GL_RASTERIZER_DISCARD);

      // Shells and groomed hair locks blend softly over the lit skin without
      // writing depth or G-buffer spikes, preventing GTAO speckling and
      // screen-space contact-shadow ghosting on fine fur silhouettes.
      glEnable(GL_BLEND);
      glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE);
      glDepthMask(GL_FALSE);
      gbuffer::drawTargets(false);
      glEnable(GL_CLIP_DISTANCE0);
      shell.use();
      view(shell, frame);
      shell.set("sun", frame.sun);
      shell.set("lightUp", axes.up);
      shell.set("shells", float(layers));
      // Fewer shells each stand for more of the coat.
      shell.set("thicken", float(coatShells) / float(layers));
      shell.set("furLength", coatDepth);
      shell.set("furFade", furFade);
      shell.set("furWind", wind);
      shell.set("furSwing", swing);
      shell.set("uRunnerLife", s.rig.life);
      shell.set("rainWetness", wet);
      shell.set("uTime", time);
      glBindTextureUnit(1, furStrands);
      shell.set("runnerPack", 0);
      shell.set("furStrands", 1);
      glBindVertexArray(mesh);
      glDrawElementsInstanced(
          GL_TRIANGLES, coatIndexCount, GL_UNSIGNED_INT,
          reinterpret_cast<const void *>(size_t(indexCount) * sizeof(uint32_t)),
          layers);
      glDisable(GL_CLIP_DISTANCE0);
      if (lockCount > 0 && furFade > .01f) {
        locks.use();
        view(locks, frame);
        locks.set("sun", frame.sun);
        locks.set("lightUp", axes.up);
        locks.set("lightAhead", axes.ahead);
        locks.set("furWind", wind);
        locks.set("furSwing", swing);
        locks.set("uRunnerLife", s.rig.life);
        locks.set("furFade", furFade);
        locks.set("rainWetness", wet);
        locks.set("uTime", time);
        glBindTextureUnit(1, hairStrands);
        glBindTextureUnit(3, posedRoots[current]);
        glBindTextureUnit(4, litRoots);
        locks.set("runnerPack", 0);
        locks.set("hairStrands", 1);
        locks.set("roots", 3);
        locks.set("rootLight", 4);
        glBindVertexArray(lockArray);
        glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 2 * lockStations, lockCount);
      }
      gbuffer::drawTargets(true);
      glDepthMask(GL_TRUE);
      glDisable(GL_BLEND);
    }
    end(Coat);
  }

  // Into the HDR target, after the atmosphere: the shade of paws and belly
  // on the ground, the mark that keeps a moving animal (and its hair locks)
  // out of the temporal history, then mist, spray, dust, and chips.
  void drawEffects(const RenderFrame &frame, const SurfaceLighting &light,
                   const PlanetRunner &runner, GLuint sceneDepth, int height) {
    begin(Effects);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    glEnable(GL_BLEND);
    glBindTextureUnit(0, sceneDepth);

    shade(frame, runner);

    const float focal = .5f * height / std::tan(.5f * frame.fov);
    glBlendFuncSeparate(GL_ZERO, GL_ONE, GL_ZERO, GL_ONE_MINUS_SRC_ALPHA);
    mark.use();
    view(mark, frame);
    mark.set("drift", drift);
    mark.set("focal", focal);
    mark.set("reversedZ", int(frame.reversedZ));
    drawMesh();

    // Include hair locks in the TAA disocclusion mask so fur silhouettes stay
    // crisp while running, leaping, or shaking.
    const float furFade = coatFadeAt(cliff_flight::length(origin));
    if (lockCount > 0 && runnerPack && furFade > .01f) {
      const auto &s = runner.state;
      const LightAxes axes = lightAxes(frame);
      const V3 wind = here.turn(runner.around.wind - s.velocity);
      const float wet = std::max(light.sky.wetness, s.wetLevel);
      lockMark.use();
      view(lockMark, frame);
      lockMark.set("lightUp", axes.up);
      lockMark.set("lightAhead", axes.ahead);
      lockMark.set("furWind", wind);
      lockMark.set("furSwing", swing);
      lockMark.set("uRunnerLife", s.rig.life);
      lockMark.set("drift", drift);
      lockMark.set("rainWetness", wet);
      lockMark.set("furFade", furFade);
      lockMark.set("uTime", float(runner.seconds()));
      lockMark.set("focal", focal);
      lockMark.set("reversedZ", int(frame.reversedZ));
      glBindTextureUnit(1, hairStrands);
      glBindTextureUnit(3, posedRoots[current]);
      glBindTextureUnit(4, posedRoots[remembered ? 1 - current : current]);
      lockMark.set("hairStrands", 1);
      lockMark.set("roots", 3);
      lockMark.set("pastRoots", 4);
      glBindVertexArray(lockArray);
      glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 2 * lockStations, lockCount);
    }

    fill(frame, runner);
    if (wakeCount) {
      glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO,
                          GL_ONE_MINUS_SRC_ALPHA);
      wake.use();
      view(wake, frame);
      light.apply(wake, 9);
      wake.set("planetUp", here.up.render());
      wake.set("altitude", float(runner.altitude()));
      wake.set("nearZ", frame.nearZ);
      wake.set("farZ", frame.farZ);
      wake.set("reversedZ", int(frame.reversedZ));
      glBindVertexArray(wakeArray);
      glDrawArrays(GL_TRIANGLES, 0, wakeCount);
    }
    glDisable(GL_BLEND);
    glActiveTexture(GL_TEXTURE0);
    end(Effects);
  }

private:
  // The surface under each planted paw (projected along its own gripNormal)
  // and under the belly (measured along state.surfaceUp), darkened where the
  // animal shuts it in. Expects the scene depth on unit 0.
  void shade(const RenderFrame &frame, const PlanetRunner &runner) {
    using namespace cliff_flight;
    const auto &s = runner.state;
    if (s.contact == Contact::Air || s.contact == Contact::Water ||
        length(origin) > 40.f)
      return;
    float surfClear = surfaceClearanceOf(runner);
    float gap = std::max(0.f, surfClear - RestRig::nominalHeight);
    float nearGround = 1.f - ease(gap / .14f);
    glBlendFuncSeparate(GL_ZERO, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE);
    contact.use();
    view(contact, frame);
    contact.set("nearZ", frame.nearZ);
    contact.set("farZ", frame.farZ);
    contact.set("reversedZ", int(frame.reversedZ));
    glBindVertexArray(patchArray);
    V3 bodyForward = here.turn(s.frame.forward);
    V3 bodyRight = here.turn(s.frame.right);
    auto patch = [&](V3 local, V3 localNormal, float wide, float deep,
                     float strength) {
      if (strength < .01f)
        return;
      V3 normal = here.turn(safeUnit(localNormal, s.surfaceUp));
      V3 ahead = safeUnit(bodyForward - normal * dot(bodyForward, normal),
                          bodyRight);
      V3 across = cross(ahead, normal);
      contact.set("centre", (here.point(local, s.pos) - frame.eyeD).render());
      contact.set("across", across * wide);
      contact.set("along", ahead * deep);
      contact.set("rise", normal);
      contact.set("reach", 1.9f * std::max(wide, deep));
      contact.set("strength", strength);
      glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    };
    for (const auto &limb : s.limbs) {
      float g = std::clamp(limb.gripStrength, 0.f, 1.f);
      patch(limb.worldGrip, limb.gripNormal, .046f, .058f, .52f * g);
    }
    if (nearGround < .01f)
      return;
    // The belly's shade lies under the trunk along surfaceUp and deepens in a
    // crouch or tight cliff cling.
    float crouch = ease((RestRig::nominalHeight - surfClear) / .06f);
    patch(s.pos - s.surfaceUp * surfClear + s.frame.forward * -.01f,
          s.surfaceUp, .115f, .27f, (.30f + .16f * crouch) * nearGround);
  }

  static constexpr int wakeCapacity =
      2 * (PlanetRunner::wisps - 1) * 6 +
      int(std::tuple_size_v<decltype(PlanetRunner::motes)>) * 6;
  struct Sprite {
    V3 relative;
    float x, y, opacity, kind;
    V3 tint;
  };
  // Ribbons and sprites turned to face the eye, relative to it.
  void fill(const RenderFrame &frame, const PlanetRunner &runner) {
    using cliff_flight::ease;
    std::vector<Sprite> out;
    out.reserve(wakeCapacity);
    auto place = [&](V3 local) {
      return (here.point(local, runner.state.pos) - frame.eyeD).render();
    };
    const V3 mistTint{.86f, .90f, .92f};
    for (const auto &ribbon : runner.ribbons) {
      std::array<V3, PlanetRunner::wisps> p;
      float strongest = 0;
      for (int i = 0; i < PlanetRunner::wisps; ++i) {
        p[i] = place(ribbon[i].position);
        strongest = std::max(strongest, ribbon[i].strength);
      }
      if (strongest < .02f)
        continue;
      std::array<V3, PlanetRunner::wisps> half;
      std::array<float, PlanetRunner::wisps> opacity;
      for (int i = 0; i < PlanetRunner::wisps; ++i) {
        V3 run = p[std::max(i - 1, 0)] -
                 p[std::min(i + 1, PlanetRunner::wisps - 1)];
        float along = i / float(PlanetRunner::wisps - 1);
        // The core starts a finger wide and spreads as it ages.
        float width = .012f + .05f * along;
        half[i] = cliff_flight::safeUnit(cross(run, p[i]), {}) * width;
        opacity[i] = .55f * ribbon[i].strength * ease(along / .08f) *
                     std::pow(1 - along, .8f) *
                     ease((std::sqrt(dot(p[i], p[i])) - .3f) / .7f);
      }
      for (int i = 0; i + 1 < PlanetRunner::wisps; ++i) {
        Sprite a{p[i] - half[i], -1, 0, opacity[i], 2, mistTint},
            b{p[i] + half[i], 1, 0, opacity[i], 2, mistTint},
            c{p[i + 1] - half[i + 1], -1, 0, opacity[i + 1], 2, mistTint},
            d{p[i + 1] + half[i + 1], 1, 0, opacity[i + 1], 2, mistTint};
        out.insert(out.end(), {a, b, d, a, d, c});
      }
    }
    for (const auto &m : runner.motes) {
      if (m.age >= m.life)
        continue;
      using Mote = PlanetRunner::Mote;
      V3 p = place(m.position), x, y;
      float opacity, kind;
      if (m.kind == Mote::Droplet) {
        // A drop is drawn along the way it moves past the animal, as long
        // as a short exposure makes it.
        V3 moving = here.turn(m.velocity - runner.state.velocity);
        float pace = std::sqrt(dot(moving, moving));
        y = pace > 1e-3f ? moving * (1 / pace) : frame.up;
        x = cliff_flight::safeUnit(cross(y, p), frame.right) * m.size;
        y = y * std::clamp(pace / 150, m.size, .03f);
        opacity = .6f * ease((m.life - m.age) / .12f) * ease(m.age / .02f);
        kind = 0;
      } else if (m.kind == Mote::Chip) {
        // Dark rock grit or bark splinter tumbling along its ballistic path.
        V3 moving = here.turn(m.velocity);
        float pace = std::sqrt(dot(moving, moving));
        V3 dir = pace > 1e-3f ? moving * (1 / pace) : frame.up;
        V3 side = cliff_flight::safeUnit(cross(dir, p), frame.right);
        float spin = m.age * 16.f + m.size * 700.f;
        float cs = std::cos(spin), sn = std::sin(spin);
        V3 rx = side * cs + dir * sn;
        V3 ry = dir * cs - side * sn;
        x = rx * m.size;
        y = ry * (m.size * 1.45f);
        opacity = .88f * ease((m.life - m.age) / .10f) * ease(m.age / .015f);
        kind = 4.f;
      } else {
        bool dust = m.kind == Mote::Dust;
        float size = m.size * (1 + (dust ? 2.2f : 1.6f) * m.age / m.life);
        x = frame.right * size;
        y = frame.up * size;
        opacity = (dust ? .32f : .16f) * ease((m.life - m.age) / .4f) *
                  ease(m.age / .05f);
        kind = dust ? 1.f : 3.f;
      }
      Sprite a{p - x - y, -1, -1, opacity, kind, m.tint},
          b{p + x - y, 1, -1, opacity, kind, m.tint},
          c{p - x + y, -1, 1, opacity, kind, m.tint},
          d{p + x + y, 1, 1, opacity, kind, m.tint};
      out.insert(out.end(), {a, b, d, a, d, c});
    }
    wakeCount = GLsizei(std::min<size_t>(out.size(), wakeCapacity));
    if (wakeCount)
      glNamedBufferSubData(wakeBuffer, 0, wakeCount * sizeof(Sprite),
                           out.data());
  }
};

// Creature mode for a planet scene: the animal, its chart of the ground, its
// renderer and its chase camera. The scene owns one and calls the draw hooks
// every frame; they do nothing until the animal has the view.
class RunnerSession {
  std::future<std::unique_ptr<RunnerGround>> charting;
  std::unique_ptr<RunnerGround> ground;
  std::unique_ptr<RunnerView> view;
  RunnerWorld world;
  AirSampler *air = nullptr;
  const RunnerSite *staged = nullptr;
  double stagedAt = 0, columnTime = 0;
  int64_t stagedTicks = 0, leadIn = 0;
  bool possessed = false;

  void acquireGround() {
    if(!ground) ground=charting.get();
  }
  void summon() {
    if (view)
      return;
    acquireGround();
    view = std::make_unique<RunnerView>();
    world.column = [this](Axis d, double reference) {
      return column(d, reference);
    };
    world.relief = [this](Axis d) { return ground->relief(d); };
    world.province = [this](Axis d) { return ground->province(d); };
    world.weather = [this](Axis d, double altitude, double clearance,
                           double seconds) {
      return air->at(d.render(), altitude, clearance, seconds);
    };
    world.wind = ground->prevailingWind();
    world.geography = &ground->worldGeography();
  }
  void enter() {
    possessed = true;
    view->forget();
  }
  void stepNightVision(double time) {
    bool fired = nightVision.step(
        cliff_flight::dt, solarElevation(time), inCave(),
        std::max(runner.state.speed, runner.state.groundSpeed),
        runner.state.contact == cliff_flight::Contact::Bark);
    if (fired) {
      lastPulsePos = runner.pose().point(
          runner.state.pos + runner.state.frame.up * .18f, runner.state.pos);
      nightVision.pulseOriginValid = true;
      runner.state.emitVocal(6);
    }
    runner.state.nightAdapt = nightVision.adaptation;
    runner.state.echoPing = nightVision.earPrick;
  }

public:
  PlanetRunner runner;
  BioNightVision nightVision;
  Axis lastPulsePos{0, 0, 0};
  std::function<double(Axis, double)> tideLevel;
  std::function<void(Axis, double, double, GroundColumn &)> editedColumn;
  const RunnerGround &contactGround() { acquireGround(); return *ground; }
  double contactFloor(Axis d,double reference) {
    acquireGround();
    return column(d, reference).solid;
  }
  GroundColumn column(Axis d, double ref) const {
    return columnAt(d, ref, columnTime);
  }
  GroundColumn columnAt(Axis d, double ref, double time) const {
    auto c = ground->column(d, ref, tideLevel ? tideLevel(d, time) : 0.);
    if (editedColumn)
      editedColumn(d, ref, time, c);
    return c;
  }
  float solarElevation(double time) const {
    return float(inner(axis(sunDirection(time)), runner.pose().up));
  }
  bool inCave() const {
    return std::isfinite(runner.around.ground.ceiling) &&
           runner.around.ground.ceiling < 1e8 && runner.around.open < .75f;
  }
  bool triggerEchoPulse() {
    if (nightVision.triggerPulse()) {
      lastPulsePos = runner.pose().point(
          runner.state.pos + runner.state.frame.up * .18f, runner.state.pos);
      nightVision.pulseOriginValid = true;
      runner.state.echoPing = 1.f;
      runner.state.emitVocal(6);
      return true;
    }
    return false;
  }
  NightVisionRender nightVisionRender(const RenderFrame &frame) const {
    NightVisionRender nv;
    nv.adaptation = nightVision.adaptation;
    nv.dazzle = nightVision.dazzle;
    nv.pulseRadius =
        nightVision.pulseOriginValid ? nightVision.pulseRadius : -1.f;
    nv.pulseStrength =
        nightVision.pulseOriginValid ? nightVision.pulseStrength : 0.f;
    nv.pulseOriginFromEye =
        nightVision.pulseOriginValid
            ? (lastPulsePos - frame.eyeD).render()
            : (runner.pose().origin - frame.eyeD).render();
    nv.planetUp = runner.pose().up.render();
    return nv;
  }

  // Begin charting the ground the animal will stand on. That takes a moment,
  // so it is done off this thread and the first summons does not wait.
  // `sampler` reports the weather; both arguments must outlive the session.
  void movingWater(decltype(RunnerWorld::movingWater) query) {
    world.movingWater = std::move(query);
  }
  void chart(const watershed::Terrain &land, AirSampler &sampler,
             decltype(RunnerWorld::snowpack) snowpack = {}, const Geography *edited = nullptr) {
    world.snowpack = std::move(snowpack);
    air = &sampler;
    charting = std::async(std::launch::async, [&land, edited] {
      if (edited) return std::make_unique<RunnerGround>(land, *edited);
      return std::make_unique<RunnerGround>(land);
    });
  }
  bool active() const { return possessed; }
  // Hand the view back. The animal stays where it is until the next summons.
  void release() {
    possessed = false;
    staged = nullptr;
  }

  // The animal appears where the free camera is: on the ground when the
  // camera is low, afloat on water, in flight otherwise, and from orbit in
  // air thick enough to fly in over the same ground.
  void possess(const FlightFrame &camera, double time) {
    summon();
    columnTime = time;
    FlightFrame start = camera;
    start.arc(1.6, 0);
    double surface = column(start.radial, start.altitude).surface();
    double altitude = start.altitude - .6;
    if (altitude - surface < 6)
      altitude = surface;
    runner.spawn(world, start.radial, start.heading,
                 std::min(altitude, surface + 1500.), 10.5f, time);
    staged = nullptr;
    nightVision.mode = BioNightVision::Mode::Auto;
    nightVision.prime(solarElevation(time), inCave(), false);
    lastPulsePos = runner.pose().origin;
    nightVision.pulseOriginValid = false;
    runner.state.nightAdapt = nightVision.adaptation;
    runner.state.echoPing = nightVision.earPrick;
    enter();
  }

  // Start a proof shot: the animal is placed, flown through its lead-in to
  // `time` and given the view.
  const char *stage(const RunnerSite &site, double time) {
    summon();
    columnTime = time - (site.glide + site.hold);
    Axis centre = normalized(axis(site.region == 0   ? jungleRegion()
                                  : site.region == 1 ? desertRegion()
                                                     : mountainRegion()));
    Axis east = normalized(wedge({0, 0, 1}, centre)),
         north = wedge(centre, east);
    Axis direction = normalized(centre + east * (site.east / radius) +
                                north * (site.north / radius));
    east = normalized(wedge({0, 0, 1}, direction));
    north = wedge(direction, east);
    Axis heading =
        north * std::cos(site.bearing) + east * std::sin(site.bearing);
    double surface = column(direction, 1e7).surface();
    runner.spawn(world, direction, heading,
                 site.level > 0 ? site.level : surface + site.height,
                 site.speed, columnTime);
    auto &s = runner.state;
    s.orbitYaw = site.orbitYaw;
    s.orbitPitch = site.orbitPitch;
    s.cameraZoom = site.zoom;
    s.orbiting = true;
    staged = &site;
    stagedAt = time;
    leadIn = std::llround((site.glide + site.hold) * 120.);
    stagedTicks = -leadIn;
    nightVision.mode = BioNightVision::Mode::Auto;
    nightVision.prime(solarElevation(time), inCave(), true);
    lastPulsePos = runner.pose().origin;
    nightVision.pulseOriginValid = false;
    advance(time);
    const std::string_view shotName(site.shot);
    const bool liveAdapt = shotName == "planet-runner-night-adapt";
    nightVision.mode = BioNightVision::Mode::Auto;
    nightVision.prime(solarElevation(time), inCave(), !liveAdapt);
    lastPulsePos = runner.pose().origin;
    nightVision.pulseOriginValid = false;
    if (shotName == "planet-runner-night-run" ||
        shotName == "planet-runner-night-rift")
      nightVision.pulseCooldown = .35f;
    runner.state.nightAdapt = nightVision.adaptation;
    runner.state.echoPing = nightVision.earPrick;
    enter();
    return site.name;
  }
  // Step the animal interactively: default ground movement is pure body-relative
  // forward + A/D steering so Left-Drag free-look never deflects running; only
  // active Right-Drag mouse-steering engages camera-relative heading and keeps
  // world look direction locked so orbitYaw centers toward 0 as the runner turns.
  void step(cliff_flight::Input in, double time, bool mouseSteer = false) {
    auto &s = runner.state;
    const bool onGround =
        s.contact == cliff_flight::Contact::Ground ||
        s.contact == cliff_flight::Contact::Shelf ||
        s.contact == cliff_flight::Contact::Water || s.hopping;
    const bool steer = !staged && mouseSteer && onGround && !in.beat;
    const float prevYaw = s.yaw;
    if (steer) {
      in.cameraYaw = std::remainder(s.yaw - s.orbitYaw, 2.f * cliff_flight::pi);
      in.cameraRelative = true;
    } else {
      in.cameraRelative = false;
    }
    columnTime = time;
    runner.step(in, time);
    if (steer && (s.contact == cliff_flight::Contact::Ground ||
                  s.contact == cliff_flight::Contact::Shelf ||
                  s.contact == cliff_flight::Contact::Water || s.hopping)) {
      float dYaw = std::remainder(s.yaw - prevYaw, 2.f * cliff_flight::pi);
      s.orbitYaw = std::remainder(s.orbitYaw + dYaw, 2.f * cliff_flight::pi);
    }
    stepNightVision(time);
  }
  // Fly a staged shot on to `time` under the controls it was given.
  void advance(double time) {
    if (!staged)
      return;
    int64_t due = std::llround((time - stagedAt) * 120.);
    for (; stagedTicks < due; ++stagedTicks) {
      cliff_flight::Input in;
      in.cameraRelative = false;
      if (stagedTicks + leadIn >= std::llround(staged->glide * 120.)) {
        in.bank = staged->bank;
        in.pitch = staged->pitch;
        in.beat = staged->beat;
        in.flare = staged->flare;
      }
      columnTime = stagedAt + stagedTicks / 120.;
      runner.step(in, columnTime);
      stepNightVision(columnTime);
    }
  }

  // The chase camera as a navigation frame and view offsets, in double
  // precision: a float direction would step the eye every four centimetres.
  void follow(FlightFrame &camera, ViewFeel &feel) const {
    auto pose = runner.pose();
    const auto &s = runner.state;
    Axis eye = pose.point(s.eye, s.pos);
    Axis aim = normalized(axis(pose.turn(s.look - s.eye)));
    double distance = std::sqrt(inner(eye, eye));
    camera.radial = eye * (1. / distance);
    camera.altitude = distance - radius;
    double rise = std::clamp(inner(aim, camera.radial), -.999, .999);
    camera.heading = normalized(aim - camera.radial * rise);
    // The boom looks at the animal. On the planet the view is lifted off it
    // a little, more in flight, so the country ahead fills the frame.
    camera.pitch = std::min(std::asin(rise) + .03 +
                                .05 * cliff_flight::ease(s.lensSpeed / 6.f),
                            pi * .49);
    feel = {-double(s.cameraRoll), double(runner.lens()) - 1., 0., 0.};
  }

  // How near the view may be clipped: short of the animal's tail and wings,
  // and of any ground within reach of the lens. A near plane as far out as
  // that allows lets the GPU reject hidden terrain much sooner: at height,
  // a fixed 10 cm costs half a millisecond over a wide view.
  float nearPlane() const {
    const auto &s = runner.state;
    float boom = cliff_flight::length(s.eye - s.pos);
    return std::clamp(std::min(.5f * runner.room(s.eye, 1.2f), boom - .95f),
                      .035f, 1.2f);
  }

  // Draw hooks, in frame order. prepare() returns the animal relative to the
  // eye, for Shadows::fit, and is called only while active.
  V3 prepare(const RenderFrame &frame) {
    view->prepare(frame, runner);
    return view->focus();
  }
  void drawCasters(const RenderFrame &frame, int cascade,
                   const Matrix &lightVP) {
    if (possessed)
      view->drawCasters(frame, cascade, lightVP);
  }
  void draw(const RenderFrame &frame, const SurfaceLighting &light) {
    if (possessed)
      view->draw(frame, light, runner);
  }
  void drawEffects(const RenderFrame &frame, const SurfaceLighting &light,
                   GLuint sceneDepth, int height) {
    if (possessed)
      view->drawEffects(frame, light, runner, sceneDepth, height);
  }

  // What the animal is doing, for a window title.
  std::string status() const {
    using cliff_flight::Contact;
    auto contact = runner.state.contact;
    std::ostringstream text;
    text << std::fixed << "Cliff Runner "
         << (contact == Contact::Air     ? "in flight"
             : contact == Contact::Water ? "afloat"
             : contact == Contact::Bark  ? "on rock"
                                         : "on the ground")
         << "  |  " << std::setprecision(0) << runner.altitude() << " m  "
         << runner.around.clearance << " m clear  |  " << std::setprecision(1)
         << (contact == Contact::Air ? runner.state.speed
                                     : runner.state.groundSpeed)
         << " m/s  lift " << std::showpos << runner.around.wind.y
         << std::noshowpos << " m/s  |  N night: " << nightVision.modeName()
         << " · V echo  |  WASD run/turn · E hop · Space wings/beat · Shift "
            "flare · Ctrl stalk · LMB look · RMB steer · Q side · Wheel "
            "zoom · C free cam · F1–F6 1–9 teleport";
    return text.str();
  }
};

// Keyboard, mouse and gamepad for creature mode in the interactive viewer.
class RunnerPilot {
  cliff_flight::Controls controls;
  ViewFeel handover;
  double clock = 0;
  int64_t tick = 0;
  bool pendingBeat = false, pendingHop = false;
  bool leftDrag = false, rightDrag = false;

public:
  enum Ask { Passed, Taken, Toggle, Arrive };
  void open() { controls.open(); }
  void reset() {
    pendingBeat = false;
    pendingHop = false;
    leftDrag = false;
    rightDrag = false;
    clock = 0;
    tick = 0;
  }
  // Remember the chase camera's lens and bank as the view is handed back.
  // settle() eases the free camera out of them.
  void leave(const ViewFeel &feel) { handover = feel; }
  void settle(ViewFeel &feel, bool riding, double dt) {
    if (riding)
      return;
    double fade = std::exp(-4. * dt);
    handover.roll *= fade;
    handover.widen *= fade;
    feel.roll += handover.roll;
    feel.widen += handover.widen;
  }

  // Takes the events that belong to creature mode and says what the viewer
  // should do: swap between animal and free camera, return to the last
  // landmark, nothing more, or handle the event itself.
  Ask handle(const SDL_Event &event, RunnerSession &rider) {
    if (event.type == SDL_EVENT_GAMEPAD_ADDED) {
      controls.open();
      return Taken;
    }
    if (event.type == SDL_EVENT_GAMEPAD_REMOVED) {
      controls.disconnected(event.gdevice.which);
      return Taken;
    }
    if (event.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN) {
      if (event.gbutton.button == SDL_GAMEPAD_BUTTON_NORTH)
        return Toggle;
      if (!rider.active())
        return Passed;
      if (event.gbutton.button == SDL_GAMEPAD_BUTTON_START)
        return Arrive;
      pendingBeat |= event.gbutton.button == SDL_GAMEPAD_BUTTON_SOUTH;
      pendingHop |= event.gbutton.button == SDL_GAMEPAD_BUTTON_EAST;
      return Taken;
    }
    if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat) {
      if (event.key.key == SDLK_C)
        return Toggle;
      if (event.key.key == SDLK_SPACE && rider.active()) {
        pendingBeat = true;
        return Taken;
      }
      if (event.key.key == SDLK_E && rider.active()) {
        pendingHop = true;
        return Taken;
      }
      if (event.key.key == SDLK_N && rider.active()) {
        rider.nightVision.cycleMode();
        return Taken;
      }
      if (event.key.key == SDLK_V && rider.active()) {
        rider.triggerEchoPulse();
        return Taken;
      }
      if (event.key.key == SDLK_Q && rider.active()) {
        auto &s = rider.runner.state;
        float curOrbit = std::remainder(s.orbitYaw, 2.f * cliff_flight::pi);
        if (std::abs(curOrbit) < .25f) {
          s.orbitYaw = 1.5708f;
          s.orbitPitch = -.06f;
          s.cameraZoom = 1.05f;
        } else {
          s.orbitYaw = 0.f;
          s.orbitPitch = 0.f;
          s.cameraZoom = 1.f;
        }
        return Taken;
      }
      return Passed;
    }
    if (!rider.active())
      return Passed;
    auto &s = rider.runner.state;
    if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN ||
        event.type == SDL_EVENT_MOUSE_BUTTON_UP) {
      bool down = event.type == SDL_EVENT_MOUSE_BUTTON_DOWN;
      if (event.button.button == SDL_BUTTON_LEFT) {
        leftDrag = down;
        return Taken;
      }
      if (event.button.button == SDL_BUTTON_RIGHT) {
        rightDrag = down;
        return Taken;
      }
    }
    if (event.type == SDL_EVENT_MOUSE_MOTION) {
      // Left-drag pure free-look; right-drag orbits and mouse-steers.
      leftDrag = (event.motion.state & SDL_BUTTON_LMASK) != 0;
      rightDrag = (event.motion.state & SDL_BUTTON_RMASK) != 0;
      if (leftDrag || rightDrag) {
        s.orbitYaw -= event.motion.xrel * .007f;
        s.orbitPitch = std::clamp(s.orbitPitch + event.motion.yrel * .005f,
                                  -.65f, .85f);
      }
      return Taken;
    }
    if (event.type == SDL_EVENT_MOUSE_WHEEL) {
      float delta = event.wheel.direction == SDL_MOUSEWHEEL_FLIPPED
                        ? -event.wheel.y
                        : event.wheel.y;
      s.cameraZoom =
          std::clamp(s.cameraZoom * std::exp(-delta * .10f), .65f, 2.6f);
      return Taken;
    }
    return Passed;
  }

  // One frame of flying: the animal runs at its own 120 Hz whatever the frame
  // rate or the rate of planetary time.
  void fly(RunnerSession &rider, double dt, double time) {
    auto command = controls.read();
    float lookYaw = 0, lookPitch = 0;
    controls.readLook(lookYaw, lookPitch);
    bool looking = std::abs(lookYaw) > .01f || std::abs(lookPitch) > .01f;
    auto &s = rider.runner.state;
    SDL_MouseButtonFlags buttons = SDL_GetMouseState(nullptr, nullptr);
    leftDrag = (buttons & SDL_BUTTON_LMASK) != 0;
    rightDrag = (buttons & SDL_BUTTON_RMASK) != 0;
    s.orbiting = looking || leftDrag || rightDrag;
    clock += dt;
    int64_t due = std::llround(clock * 120.);
    // A long frame is not made up for: the animal would outrun the eye.
    tick = std::max(tick, due - 24);
    // A tap shorter than a frame still gives one stroke or hop.
    bool heldBeat = command.beat, heldHop = command.hop;
    for (; tick < due; ++tick) {
      if (looking) {
        s.orbitYaw -= lookYaw * cliff_flight::dt;
        s.orbitPitch = std::clamp(s.orbitPitch + lookPitch * cliff_flight::dt,
                                  -.65f, .85f);
      }
      command.beat = heldBeat || pendingBeat;
      command.hop = heldHop || pendingHop;
      pendingBeat = false;
      pendingHop = false;
      rider.step(command, time, rightDrag);
    }
  }
};

} // namespace planet
