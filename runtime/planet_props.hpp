#pragma once
#include "asset_paths.hpp"
#include "material_texture.hpp"
#include "cluster_draw.hpp"
#include "cluster_pages.hpp"
#include "fur_prt_weights.hpp"
#include "pbr_asset.hpp"
#include "planet_frame.hpp"
#include "planet_marine_life_shaders.hpp"
#include "planet_surface_shaders.hpp"
#include "planet_visbuf.hpp"
#include <json-c/json.h>
#include <deque>
#include <map>
#include <memory>

namespace planet {

inline constexpr char propWindGLSL[] = R"GLSL(
uniform int faunaPose;
layout(std430,binding=14) readonly buffer SchoolTransforms { mat4 fishPose[]; };
uniform bool specimenBatch;
flat out vec2 lodCoverage;
mat4 schoolTransform() {
  lodCoverage = vec2(0.,1.);
  if (specimenBatch) {
    mat4 transform = fishPose[gl_InstanceID];
    // Draw complementary intervals of screen-door coverage. Apply the
    // individual's range fade to both endpoints, including in caster passes.
    float weight=transform[0].w;
    lodCoverage=(weight>=0. ? vec2(0.,weight) : vec2(-weight,1.))*transform[2].w;
    transform[0].w = 0.;
    transform[1].w = 0.;
    transform[2].w = 0.;
    return transform;
  }
  return faunaPose == 5 ? fishPose[gl_InstanceID] : mat4(1.);
}
uniform float windStrength;
uniform float windTime;
uniform float windPhase;
uniform int windMode;
uniform float propMinY;
uniform float propHeight;
uniform float propRadius;
uniform float propMinZ;
uniform float propMaxZ;
uniform float propScaleV;
uniform vec3 propUpV;
uniform vec3 propFootRelV;
uniform vec3 propHostRootRel;
uniform float propHostHeight;
uniform float propAttachHeight;
uniform vec4 propFrontWave;
uniform vec4 propCrossWave;
uniform vec4 propWindClock;
uniform int reactiveUnderstory;
uniform int hasPropWake;
uniform sampler2D propWakeMap;
uniform vec3 propWakeEast;
uniform vec3 propWakeNorth;
uniform vec2 propWakeEye;
uniform float propBrushPhase;
// Distance along a hanging blade from its holdfast, 0 to 1 (texture v).
float propHang = 0.;

float propPassingGust(vec3 p) {
  float along = dot(propFrontWave.xyz, p) + propFrontWave.w;
  float across = dot(propCrossWave.xyz, p) + propCrossWave.w;
  float band = 0.5 + 0.5 * cos(along + 0.86 * sin(across));
  return propWindClock.z * (0.075 + 1.70 * band * band * band) *
         (0.84 + 0.16 * cos(2.0 * along - across));
}

vec3 propCanopyFlow(vec3 up) {
  vec3 along = propFrontWave.xyz - up * dot(up, propFrontWave.xyz);
  return along / max(length(along), 0.02);
}

vec4 propChartWake(vec2 uv) {
  vec2 edge = abs(2.0 * uv - 1.0);
  float rim = max(edge.x, edge.y);
  if (rim >= 1.0) return vec4(0.0);
  vec4 w = textureLod(propWakeMap, uv, 0.0);
  w.xyz *= 1.0 - smoothstep(0.91, 0.995, rim);
  return w;
}

vec3 applyPropWind(vec3 pos) {
  if (faunaPose == 8) {
    // Convective hydrothermal sway on chimney-flange & vent-floor worm colonies:
    // keep the dark sulfide holdfast base rigidly locked to the flange while
    // upper chitin tubes and gill plumes sway organically in the rising plume.
    float h = clamp((pos.y - propMinY) / max(propHeight, .05), 0., 1.);
    float flex = smoothstep(.18, .92, h);
    flex *= flex;
    float individual = specimenBatch ? fishPose[gl_InstanceID][1].w : float(gl_InstanceID) * 2.39996;
    float t1 = windTime * 1.35 + windPhase + individual;
    float t2 = windTime * 2.75 - windPhase * .7 + individual * 1.7 + pos.x * 2.4 + pos.z * 2.1;
    float amp = propHeight * .036 * flex;
    pos.x += amp * (sin(t1 + pos.y * 1.6) + .35 * sin(t2));
    pos.z += amp * (.85 * cos(t1 * .83 + 1.1 + pos.y * 1.4) + .30 * cos(t2 * 1.15));
    pos.y += amp * .18 * sin(t1 * 1.6 + pos.x * 3.0);
    return pos;
  }
  if (faunaPose == 7) {
    // Soaring alpine raptor: spread the folded wings laterally into a wide
    // thermal-gliding span, pitch the body level into the airflow, and add
    // slow thermal wingtip flex.
    vec3 rest = pos;
    float midY = clamp((rest.y - propMinY) / max(propHeight, .01), 0., 1.);
    float wingMask = smoothstep(.24, .50, midY) * (1. - smoothstep(.84, .97, midY))
                   * smoothstep(.03, .085, abs(rest.x));
    float sweep = smoothstep(-.16, .22, rest.z);
    float glide = sin(windTime * 1.45 + windPhase);
    float span = wingMask * (.55 + 1.35 * sweep);
    pos.x += sign(rest.x) * span * (.88 + .14 * midY);
    pos.y += span * (.24 + .09 * glide) - (1. - midY) * .12;
    pos.z -= span * .28;
    // Pitch torso into horizontal flight.
    float pitch = -.92;
    float cp = cos(pitch), sp = sin(pitch);
    vec3 pivot = vec3(0., propMinY + propHeight * .52, 0.);
    vec3 q = pos - pivot;
    pos = pivot + vec3(q.x, q.y * cp - q.z * sp, q.y * sp + q.z * cp);
    return pos;
  }
  if (faunaPose == 6) {
    // Hanging kelp: the free end swings in the slow surge, the holdfast
    // stays pinned to the stone. Pose 6 also suppresses ground pinning.
    float h = pow(propHang, 1.6);
    float s = windTime * .62 + windPhase + pos.y * .55 + pos.x * .9;
    pos.x += .30 * h * sin(s);
    pos.z += .22 * h * sin(.71 * s + 1.9 + pos.x);
    return pos;
  }
  if (faunaPose >= 3) {
    // Ribbon fins, bladder lobes, and schooling tails undulate about the
    // longitudinal axis. The centred packages swim nose-first along -Z.
    float z = pos.z / max(.04,propRadius);
    float tail = smoothstep(-.50,.88,z);
    float individual = specimenBatch ? fishPose[gl_InstanceID][1].w : float(gl_InstanceID)*2.39996;
    float phase = windTime*(faunaPose==5?6.4:faunaPose==3?2.6:1.65) +
                  windPhase + individual - 3.8*z;
    pos.x += propRadius*.10*tail*tail*sin(phase);
    pos.y += abs(pos.x)*(.11*sin(phase+1.3)+.035*sin(2.*phase));
    return pos;
  }
  if (faunaPose != 0) {
    // Cooked fauna face -Z. Pin feet, expand the rib cage and turn the head
    // progressively in front of the shoulders, in both colour and caster passes.
    float pulse = sin(windTime * 2.2 + windPhase);
    float upper = smoothstep(.10, .65, pos.y / max(propHeight, .01));
    float neck = smoothstep(.08, .48, -pos.z / max(propRadius, .01)) * upper;
    float turn = .095 * sin(windTime * .74 + windPhase) * neck;
    pos.xz = mat2(cos(turn), sin(turn), -sin(turn), cos(turn)) * pos.xz;
    pos.y *= 1.0 + .014 * pulse * upper;
    pos.x *= 1.0 + .025 * pulse * upper;
    if (faunaPose == 2) {
      // Fold the legs aft and open each membrane about its shoulder. The
      // cooked wings run from z=-.21 at the shoulder to z=.14 at the tip.
      vec3 rest = pos;
      float legs = 1.0 - smoothstep(.13,.245,rest.y);
      pos.z += legs * .19;
      pos.y += legs * (.22 - .76 * rest.y);
      float shoulder = max(0., rest.z + .214);
      float wing = smoothstep(-.24,-.17,rest.z) * (1.-smoothstep(.134,.159,rest.z))
                 * smoothstep(.204 - .27*rest.z,.244 - .27*rest.z,rest.y)
                 * smoothstep(.007,.035,abs(rest.x));
      pos.x += sign(rest.x) * wing * (1.85 * shoulder + .16 * smoothstep(.0,.17,shoulder));
      pos.z -= wing * shoulder * .66;
      pos.y += wing * shoulder * (.32 + .06*pulse);
      // Stretch the neck forward and bring it into the slipstream.
      float head = (1.-smoothstep(-.31,-.18,rest.z))*smoothstep(.24,.35,rest.y);
      pos.y -= .10*head;
      pos.z -= .06*head;
    }
  }
  if (windStrength <= 0.0) return pos;
  float gustLoad = propWindClock.w > 0.5 ? propPassingGust(propFootRelV) : 0.75;
  float stormMul = clamp(0.45 + 0.95 * gustLoad, 0.35, 2.4);
  if (windMode == 1) {
    // Bark-seated shelf fungi & epiphyte bromeliads: rear +Z stays 100% locked
    // into host bark while projecting caps and outer fronds flex in storm gusts.
    float zSpan = max(propMaxZ - propMinZ, 0.12);
    float outFrac = clamp((propMaxZ - pos.z) / zSpan, 0.0, 1.0);
    float barkLever = smoothstep(0.14, 0.92, outFrac);
    float h = clamp((pos.y - propMinY) / max(propHeight, 0.25), 0.0, 1.0);
    float gust = 0.52 + 0.65 * sin(windTime * 1.38 + windPhase)
                      + 0.35 * sin(windTime * 2.71 + windPhase * 1.6);
    float flutter = sin(windTime * 5.2 + windPhase + pos.x * 4.2 + pos.y * 3.1);
    float amp = windStrength * stormMul * 0.022 * barkLever * (0.45 + 0.55 * h);
    pos.x += amp * (0.85 * gust + 0.35 * flutter);
    pos.y += amp * (0.38 * flutter - 0.16 * abs(gust));
    pos.z -= amp * 0.25 * gust * barkLever;
    return pos;
  }
  if (windMode == 2) {
    // Amber nectar bell pods: stalk base pinned while hanging bells sway in storm gusts.
    float h = clamp((pos.y - propMinY) / max(propHeight, 0.25), 0.0, 1.0);
    float lever = smoothstep(0.16, 0.94, h);
    float swing = sin(windTime * 2.15 + windPhase) + 0.42 * sin(windTime * 3.85 + windPhase * 1.7);
    float crossSwing = cos(windTime * 1.68 + windPhase * 1.3 + pos.x * 3.2);
    float amp = windStrength * stormMul * propHeight * 0.036 * lever;
    pos.x += amp * swing;
    pos.z += amp * 0.72 * crossSwing;
    pos.y -= amp * 0.14 * abs(swing);
    return pos;
  }
  if (windMode == 3) {
    // Strangler liana root cluster: rooted toes and inner trunk-clinging bole stay
    // locked while upper/outer free tendrils sway in storm gusts.
    float h = clamp((pos.y - propMinY) / max(propHeight, 0.5), 0.0, 1.0);
    float radial = clamp(length(pos.xz) / max(propRadius * 0.55, 0.35), 0.0, 1.2);
    float tendril = smoothstep(0.22, 0.88, h) * smoothstep(0.28, 0.85, radial);
    float gust = 0.5 + 0.7 * sin(windTime * 1.25 + windPhase + pos.y * 0.7);
    float flutter = sin(windTime * 3.9 + windPhase * 1.4 + pos.x * 2.1 - pos.z * 1.9);
    float amp = windStrength * stormMul * propHeight * 0.014 * tendril;
    pos.x += amp * (gust + 0.35 * flutter);
    pos.z += amp * (0.65 * gust - 0.35 * flutter);
    return pos;
  }
  float h = clamp((pos.y - propMinY) / max(propHeight, 0.5), 0.0, 1.0);
  // Keep roots and lower buttresses locked firmly to the terrain.
  float bend = pow(max(0.0, h - 0.08) / 0.92, 1.85);
  float radial = clamp(length(pos.xz) / max(propRadius * 0.65, 0.5), 0.0, 1.4);
  float gust = (0.55 + 0.75 * sin(windTime * 1.17 + windPhase)
                     + 0.37 * sin(windTime * 2.13 + windPhase * 1.7)) * stormMul;
  vec2 dir = vec2(0.84, 0.54);
  float swayAmt = windStrength * propHeight * 0.015 * bend;
  vec3 d = vec3(0.0);
  d.xz += dir * (swayAmt * gust);
  // Higher-frequency cross-breeze torsion and outer-canopy frond flutter.
  float canopy = smoothstep(0.32, 0.70, h) * smoothstep(0.15, 0.68, radial);
  float f1 = sin(windTime * 3.65 + windPhase + pos.x * 0.45 + pos.z * 0.35 + pos.y * 0.22);
  float f2 = cos(windTime * 6.80 + windPhase * 1.3 - pos.x * 0.72 + pos.z * 0.61);
  float flutter = windStrength * propHeight * 0.0055 * canopy * stormMul;
  d.xz += vec2(-dir.y, dir.x) * (flutter * f1);
  d.y += flutter * (0.45 * f2 - 0.18 * bend * abs(gust));
  return pos + d;
}

void applyWorldPropMotion(vec3 restPos, inout vec3 rel, inout vec3 worldN) {
  // 1. Trunk-matched storm-wind sway: identical formula to foliageVertex so bark-seated
  // shelf fungi, bromeliads, and lianas stay locked to swaying Vault trunks with zero float.
  if ((windMode == 1 || windMode == 3) && propHostHeight > 1.0 && propWindClock.w > 0.5) {
    float localY = max(0.0, (restPos.y - propMinY) * propScaleV);
    float hAt = clamp((propAttachHeight + localY) / propHostHeight, 0.0, 1.0);
    float trunkBend = smoothstep(0.10, 1.0, hAt) * hAt;
    float gust = propPassingGust(propHostRootRel);
    vec3 flow = propCanopyFlow(propUpV);
    rel += flow * (gust * propHostHeight * 0.014 * trunkBend);
  }
  // 2. Reactive understory displacement from player, Cliff Runner, Human, Survey Bike & fauna.
  if (reactiveUnderstory != 0 && hasPropWake != 0) {
    vec2 baseUV = (propWakeEye + vec2(dot(propFootRelV, propWakeEast), dot(propFootRelV, propWakeNorth))) / 64.0 + 0.5;
    vec4 w = propChartWake(baseUV);
    float span = clamp(propRadius * propScaleV * 0.55, 0.35, 1.8);
    const vec2 rim[4] = vec2[](vec2(1.0, 0.0), vec2(-1.0, 0.0), vec2(0.0, 1.0), vec2(0.0, -1.0));
    float weight = length(w.xy) * exp(-0.54 * w.w);
    vec4 sum = w * weight;
    for (int j = 0; j < 4; ++j) {
      vec4 outer = propChartWake(baseUV + rim[j] * (span / 64.0));
      outer.xyz *= 0.78;
      float hit = length(outer.xy) * exp(-0.54 * outer.w);
      sum += outer * hit;
      weight += hit;
    }
    if (weight > 1e-5) w = sum / weight;
    if (dot(w.xyz, w.xyz) > 1e-6) {
      float age = w.w;
      float spring = exp(-0.54 * age) * (0.29 + 0.71 * cos(4.8 * age));
      float rustle = w.z * exp(-2.7 * age);
      vec3 pushWorld = propWakeEast * w.x + propWakeNorth * w.y;
      vec3 sideWorld = cross(propUpV, pushWorld);
      float pushMag = length(w.xy);
      float hNorm = clamp((restPos.y - propMinY) / max(propHeight, 0.25), 0.0, 1.0);
      float lever = smoothstep(0.05, 0.65, hNorm);
      float whip = sin(propBrushPhase + windPhase + 22.0 * age + 5.5 * hNorm);
      float reachScale = clamp(propHeight * propScaleV, 0.45, 2.2);
      vec3 off = pushWorld * (0.64 * reachScale * lever * spring)
               + sideWorld * (0.14 * reachScale * lever * rustle * whip)
               - propUpV * (0.24 * reachScale * lever * pushMag * max(0.0, spring));
      rel += off;
      worldN = normalize(worldN + pushWorld * (0.35 * lever * spring));
    }
  }
}
)GLSL";

inline constexpr char propSkinGLSL[] = R"GLSL(
layout(location = 4) in uvec4 inJoints;
layout(location = 5) in vec4 inWeights;
layout(location = 6) in uint inBodyRegion;
uniform uint hideBodyRegionMask;
float regionClipDistance() {
  return (hideBodyRegionMask & (1u << inBodyRegion)) == 0u ? 1.0 : -1.0;
}
uniform int useSkinning;
uniform mat4 boneMatrices[96];
uniform int hideHeadMask;
uniform uint headBoneMaskLo, headBoneMaskHi, headBoneMaskHi2;

mat4 propSkinMatrix() {
  return inWeights.x * boneMatrices[inJoints.x] + inWeights.y * boneMatrices[inJoints.y]
       + inWeights.z * boneMatrices[inJoints.z] + inWeights.w * boneMatrices[inJoints.w];
}
float headInfluence(uint joint) {
  uint bits = joint < 32u ? headBoneMaskLo : (joint < 64u ? headBoneMaskHi : headBoneMaskHi2);
  return float((bits >> (joint & 31u)) & 1u);
}
)GLSL";

inline const std::string propVertexSource =
    std::string(R"GLSL(#version 460 core
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inTangent;
layout(location = 3) in vec2 inUV;

uniform mat4 projection;
uniform mat4 modelRel;
uniform mat3 normalMat;
uniform vec3 forwardDir, rightDir, upDir, sun;
uniform float propScale;
uniform int shadingModel, woodlandStyle;
uniform bool highlandsHabitat, highlandsFauna;
)GLSL") +
    propSkinGLSL + planet::marine_life::marineSkinVertexGLSL + propWindGLSL +
    fur_system::furPrtGLSL +
    R"GLSL(
flat out int clusterId;
out vec3 vRelative;
out vec3 vNormal;
out vec4 vTangent;
out vec2 vUV;
out vec3 vLocalPos;
out vec3 vLocalNormal;
out float vNormHeight;
out vec4 vFurPrt;

void main() {
  clusterId=gl_DrawID;
  vec3 pos = inPos, normal = inNormal, tangent = inTangent.xyz;
  gl_ClipDistance[0] = regionClipDistance();
  if (marineBoneStride > 0) {
    applyMarineSkeleton(pos, normal, tangent, inJoints, inWeights);
  } else if (useSkinning != 0) {
    mat4 skin = propSkinMatrix();
    pos = (skin * vec4(pos, 1.0)).xyz;
    mat3 m3 = mat3(skin);
    vec3 nDef = mat3(cross(m3[1], m3[2]), cross(m3[2], m3[0]), cross(m3[0], m3[1])) * normal;
    if (dot(nDef, nDef) > 1e-12) normal = normalize(nDef);
    vec3 tDef = m3 * tangent;
    tDef -= normal * dot(tDef, normal);
    if (dot(tDef, tDef) > 1e-12) tangent = normalize(tDef);
    if (hideHeadMask != 0) {
      vec4 head = vec4(headInfluence(inJoints.x), headInfluence(inJoints.y),
                       headInfluence(inJoints.z), headInfluence(inJoints.w));
      gl_ClipDistance[0] = min(gl_ClipDistance[0], 0.25 - dot(head, inWeights));
    }
  }
  propHang = inUV.y;
  vec3 animated = applyPropWind(pos);
  if (faunaPose >= 2) {
    // Recompute surface normal/tangent across the opened gliding wing membrane
    // so curved wings catch directional sky/sun shading cleanly instead of flat
    // rest-pose normals.
    float eps = 0.004;
    vec3 n0 = normalize(normal);
    vec3 t0 = normalize(tangent - n0 * dot(tangent, n0));
    vec3 b0 = cross(n0, t0);
    vec3 dT = applyPropWind(pos + t0 * eps) - animated;
    vec3 dB = applyPropWind(pos + b0 * eps) - animated;
    vec3 nDef = cross(dT, dB);
    if (dot(nDef, nDef) > 1e-12) {
      normal = normalize(nDef);
      tangent = normalize(dT - normal * dot(dT, normal));
    }
  }
  mat4 school = schoolTransform();
  vec3 rel = (school * modelRel * vec4(animated, 1.0)).xyz;
  vec3 worldN = normalize(mat3(school) * normalMat * normal);
  applyWorldPropMotion(pos, rel, worldN);
  vRelative = rel;
  vNormal = worldN;
  vTangent = vec4(normalize(mat3(school) * normalMat * tangent), inTangent.w);
  vUV = inUV;
  // Keep object-space detail coords locked to unswayed metres so triplanar grain never swims.
  vLocalPos = inPos * propScale;
  vLocalNormal = normalize(inNormal);
  vNormHeight = clamp((inPos.y - propMinY) / max(propHeight, 0.5), 0.0, 1.0);
  bool prtFurMesh = (shadingModel == 3 || woodlandStyle == 7 ||
                     (highlandsHabitat && highlandsFauna));
  if (prtFurMesh) {
    vec3 prtV = normalize(-rel + vec3(1e-6, 0.0, 0.0));
    vec3 prtL = dot(sun, sun) > 1e-4 ? normalize(sun) : vec3(0.0, 1.0, 0.0);
    vec3 prtT = normalize(vTangent.xyz - worldN * dot(vTangent.xyz, worldN) + vec3(1e-5, 0.0, 0.0));
    float furH = (shadingModel == 3) ? clamp(0.20 + 0.80 * inUV.y, 0.0, 1.0)
                                     : clamp(0.52 + 0.42 * vNormHeight, 0.0, 1.0);
    float furRough = (shadingModel == 3) ? 0.34 : (highlandsHabitat ? 0.66 : 0.56);
    float furLuma = (shadingModel == 3) ? 0.42 : (highlandsHabitat ? 0.64 : 0.44);
    vFurPrt = evalFurNeuralPRT(
        vec4(dot(worldN, prtL), clamp(dot(worldN, prtV), 0.0, 1.0), dot(prtL, prtV), dot(prtT, prtL)),
        vec4(dot(prtT, prtV), furH, furRough, furLuma));
  } else {
    vFurPrt = vec4(0.0, 0.0, 0.0, 1.0);
  }
  gl_Position = projection * vec4(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir), 1.0);
}
)GLSL";

inline const std::string propCasterVertexSource =
    std::string(R"GLSL(#version 460 core
layout(location = 0) in vec3 inPos;
layout(location = 3) in vec2 inUV;

uniform mat4 lightVP;
uniform mat4 modelRel;
)GLSL") +
    propSkinGLSL + planet::marine_life::marineSkinVertexGLSL + propWindGLSL +
    R"GLSL(
out vec2 vUV;

void main() {
  gl_ClipDistance[0] = regionClipDistance();
  vec3 pos = marineBoneStride > 0
                 ? applyMarineSkeletonPos(inPos, inJoints, inWeights)
                 : (useSkinning != 0 ? (propSkinMatrix() * vec4(inPos, 1.0)).xyz : inPos);
  propHang = inUV.y;
  vec3 animated = applyPropWind(pos);
  mat4 school = schoolTransform();
  vec3 rel = (school * modelRel * vec4(animated, 1.0)).xyz;
  vec3 dummyN = vec3(0.0, 1.0, 0.0);
  applyWorldPropMotion(pos, rel, dummyN);
  vUV = inUV;
  gl_Position = lightVP * vec4(rel, 1.0);
}
)GLSL";

inline constexpr char propCoverageGLSL[] = R"GLSL(
flat in vec2 lodCoverage;
void applyLodCoverage() {
  if (lodCoverage == vec2(0.,1.)) return;
  float noise = fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
  if (noise < lodCoverage.x || noise >= lodCoverage.y) discard;
}
uniform int shadingModel;
void applyPropCoverage(float alpha, int mode, float cutoff) {
  if (shadingModel == 3 && mode != 0) {
    if (alpha >= 1.0) return;
    float coverage = clamp(alpha + (mode == 1 ? 0.5 - cutoff : 0.0), 0.0, 1.0);
    // Independent primitive seeds let overlapping cards accumulate coverage.
    uvec2 pixel = uvec2(gl_FragCoord.xy);
    uint h = pixel.x * 0x1f1f1f1fu ^ pixel.y * 0x6c8e9cf5u ^ uint(gl_PrimitiveID) * 0x9e3779b9u;
    h = (h ^ (h >> 16)) * 0x7feb352du;
    h = (h ^ (h >> 15)) * 0x846ca68bu;
    float threshold = float(h ^ (h >> 16)) * (1.0 / 4294967296.0);
    if (alpha <= 0.0 || coverage <= threshold) discard;
  } else if (mode == 1 && alpha < cutoff) discard;
}
)GLSL";
inline const std::string propCasterFragmentSource = std::string(R"GLSL(#version 460 core
in vec2 vUV;
uniform sampler2D albedoMap;
uniform float baseAlpha;
uniform float alphaCutoff;
uniform int alphaMode;
)GLSL") + propCoverageGLSL + R"GLSL(
void main() {
  applyLodCoverage();
  if (alphaMode != 0) applyPropCoverage(texture(albedoMap, vUV).a * baseAlpha, alphaMode, alphaCutoff);
}
)GLSL";

// Tight close-range 2048^2 shadow sampler shared by props and their ground pad.
inline constexpr char heroShadowGLSL[] = R"GLSL(
uniform sampler2DShadow heroShadowMap;
uniform mat4 heroLightVP;
uniform float heroShadowTexel; // <= 0 when inactive
float sampleHeroShadow(vec3 rel, vec3 flatN, vec3 sunDir) {
  if (heroShadowTexel <= 0.0) return 1.0;
  float grazing = clamp(1.0 - max(dot(flatN, sunDir), 0.0), 0.0, 1.0);
  vec3 biased = rel + flatN * (heroShadowTexel * (1.2 + 2.4 * grazing))
                    + sunDir * (heroShadowTexel * 0.9);
  vec3 clip = (heroLightVP * vec4(biased, 1.0)).xyz;
  vec2 edge = abs(clip.xy);
  float inside = (1.0 - smoothstep(0.86, 0.98, max(edge.x, edge.y)))
               * step(0.0, clip.z) * step(clip.z, 1.0);
  if (inside <= 0.0) return 1.0;
  vec2 uv = clip.xy * 0.5 + 0.5;
  float turn = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  mat2 spin = mat2(cos(turn), sin(turn), -sin(turn), cos(turn));
  float spread = 1.65 / float(textureSize(heroShadowMap, 0).x);
  float sum = 0.0;
  for (int k = 0; k < 16; ++k)
    sum += texture(heroShadowMap, vec3(uv + spin * csmDisk[k] * spread, clip.z));
  return mix(1.0, sum / 16.0, inside);
}
)GLSL";

inline const std::string propFragmentSource =
    std::string(R"GLSL(#version 460 core
flat in int clusterId;
uniform bool debugCluster;
in vec3 vRelative;
in vec3 vNormal;
in vec4 vTangent;
in vec2 vUV;
in vec3 vLocalPos;
in vec3 vLocalNormal;
in float vNormHeight;
in vec4 vFurPrt;
layout(location=0) out vec4 color;
layout(location=1) out float foregroundDepth;

uniform sampler2D albedoMap;
uniform sampler2D normalMap;
uniform sampler2D ormMap;
uniform sampler2D emissiveMap;
uniform sampler2DArray willowPack;
uniform sampler2DArray woodPack;
uniform sampler2D mossAlbedo;
uniform sampler2D mossNormal;
uniform sampler2DArray leafPack;

uniform mat3 normalMat;
uniform vec4 baseColorFactor;
uniform vec3 emissiveFactor;
uniform float metallicFactor;
uniform float roughnessFactor;
uniform vec3 subsurfaceColor, specularTint;
uniform float normalScale;
uniform float occlusionStrength;
uniform float alphaCutoff;
uniform int alphaMode;
uniform int hasNormalMap;
uniform int organicDetail,weatherKind;
uniform bool specimenBatch;
uniform bool forestHabitat,reefHabitat,shoreHabitat,highlandsHabitat,desertHabitat,glacialIce,frostBasalt,alpineFlora,highlandsFauna,nectarBell,waxyLeaves,mossyProp,iridescentCarapace,desertSandBank,desertCrystal,desertStrata;
uniform int woodlandStyle;
uniform vec4 woodlandSeason; // (autumn, snow, frost, spring)
uniform float shoreWetLine,shoreDamp,shoreGrade;
uniform vec4 shoreTint;
uniform int biolumKind;
uniform float nightClock;
uniform float reefTissue,windTime;
uniform vec4 reefGlow,reefAura;
uniform vec4 specimenTint;
uniform float habitatFade;
uniform vec3 propFootRel,materialOrigin,eyeInMaterial;
uniform int hasOrganicPacks;
uniform int isDoubleSided;

uniform vec3 propUp;
uniform float propAltitude;
uniform float rainWetness;
uniform vec2 characterWeather; // (wetness, snowAccum) for live human wardrobe
)GLSL") +
    propCoverageGLSL + gbuffer::outputs + pbrGLSL + skyProbeGLSL + shadowGLSL + farShadowGLSL + terrainLightGLSL +
    material_texture::stochasticGLSL + weatheringGLSL + heroShadowGLSL + desertStrataGLSL +
    field::opticalShader + field::columnSampler + field::reefLensGLSL + marineLightGLSL + field::abyssMaterialGLSL +
    planet::marine_life::marineBiolumFragmentGLSL +
    R"GLSL(
// Sample a 3-layer BC3 KTX1 pack (layer 0 = sRGB albedo + linear rough in .a,
// layer 1 = DXT5nm normal in .ag) using world-metre triplanar projection.
void sampleTriplanarPack(sampler2DArray pack, vec3 p, vec3 ln, vec3 w, vec3 tileScale,
                         out float srgbLum, out float rough, out vec3 localDelta) {
  vec3 q = p * tileScale;
  vec2 uvX = vec2(q.z, q.y);
  vec2 uvY = vec2(q.x, q.z);
  vec2 uvZ = vec2(q.x, q.y);
  vec4 aX = texture(pack, vec3(uvX, 0.0));
  vec4 aY = texture(pack, vec3(uvY, 0.0));
  vec4 aZ = texture(pack, vec3(uvZ, 0.0));
  vec3 col = aX.rgb * w.x + aY.rgb * w.y + aZ.rgb * w.z;
  srgbLum = dot(col, vec3(0.299, 0.587, 0.114));
  rough = aX.a * w.x + aY.a * w.y + aZ.a * w.z;
  vec2 nX = texture(pack, vec3(uvX, 1.0)).ag * 2.0 - 1.0;
  vec2 nY = texture(pack, vec3(uvY, 1.0)).ag * 2.0 - 1.0;
  vec2 nZ = texture(pack, vec3(uvZ, 1.0)).ag * 2.0 - 1.0;
  vec3 dX = vec3(0.0, nX.y, nX.x * (ln.x >= 0.0 ? 1.0 : -1.0));
  vec3 dY = vec3(nY.x, 0.0, nY.y * (ln.y >= 0.0 ? 1.0 : -1.0));
  vec3 dZ = vec3(nZ.x * (ln.z >= 0.0 ? 1.0 : -1.0), nZ.y, 0.0);
  localDelta = dX * w.x + dY * w.y + dZ * w.z;
}

void sampleTriplanarMoss(vec3 p, vec3 ln, vec3 w, float tileScale,
                         out float srgbLum, out vec3 localDelta) {
  vec3 q = p * tileScale;
  vec2 uvX = vec2(q.z, q.y);
  vec2 uvY = vec2(q.x, q.z);
  vec2 uvZ = vec2(q.x, q.y);
  vec3 cX = texture(mossAlbedo, uvX).rgb;
  vec3 cY = texture(mossAlbedo, uvY).rgb;
  vec3 cZ = texture(mossAlbedo, uvZ).rgb;
  vec3 linCol = cX * w.x + cY * w.y + cZ * w.z;
  srgbLum = pow(max(dot(linCol, vec3(0.299, 0.587, 0.114)), 1e-4), 1.0 / 2.2);
  vec2 nX = texture(mossNormal, uvX).xy * 2.0 - 1.0;
  vec2 nY = texture(mossNormal, uvY).xy * 2.0 - 1.0;
  vec2 nZ = texture(mossNormal, uvZ).xy * 2.0 - 1.0;
  vec3 dX = vec3(0.0, nX.y, nX.x * (ln.x >= 0.0 ? 1.0 : -1.0));
  vec3 dY = vec3(nY.x, 0.0, nY.y * (ln.y >= 0.0 ? 1.0 : -1.0));
  vec3 dZ = vec3(nZ.x * (ln.z >= 0.0 ? 1.0 : -1.0), nZ.y, 0.0);
  localDelta = dX * w.x + dY * w.y + dZ * w.z;
}

void main() {
  vec2 uvDx=dFdx(vUV),uvDy=dFdy(vUV);
  float footprint=max(length(dFdx(vRelative)),length(dFdy(vRelative)));
  float localSpan=max(length(dFdx(vLocalPos)),length(dFdy(vLocalPos)));
  vec4 baseSample = textureGrad(albedoMap,vUV,uvDx,uvDy);
  vec3 albedo = baseSample.rgb * baseColorFactor.rgb;
  float alpha = baseSample.a * baseColorFactor.a;
  applyLodCoverage();
  applyPropCoverage(alpha, alphaMode, alphaCutoff);

  vec4 ormSample = textureGrad(ormMap,vUV,uvDx,uvDy);
  vec3 orm = ormSample.rgb;
  float ormExtra = ormSample.a;
  float ao = mix(1.0, orm.r, occlusionStrength);
  float roughness = clamp(orm.g * roughnessFactor, 0.04, 1.0);
  float metallic = clamp(orm.b * metallicFactor, 0.0, 1.0);

  vec3 flatN = normalize(vNormal);
  if (!gl_FrontFacing) flatN = -flatN;
  vec3 n = flatN;
  if (hasNormalMap != 0) {
    vec3 t = vTangent.xyz - flatN * dot(flatN, vTangent.xyz);
    float tLen = length(t);
    if (tLen > 1e-4) {
      t /= tLen;
      vec3 b = cross(flatN, t) * vTangent.w;
      vec3 tn = textureGrad(normalMap,vUV,uvDx,uvDy).xyz * 2.0 - 1.0;
      tn.xy *= normalScale;
      n = normalize(t * tn.x + b * tn.y + flatN * max(tn.z, 0.001));
    }
  }

  // World/asset-space triplanar scanned micro-detail + foliage subsurface translucency.
  float transmission = 0.0;
  if (habitatFade < .999 && fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715)))) >= habitatFade)
    discard;
  if (reefHabitat) {
    vec3 up=normalize(propUp), V=normalize(-vRelative), L=-refract(-sun,up,1./1.333);
    float depth=max(0.,-propAltitude-dot(vRelative-propFootRel,up));
    float focus=reefLens(materialOrigin,eyeInMaterial+vRelative,up,L,depth,windTime,footprint);
    float visibility=terrainShadow(vRelative,flatN,up,0.);
    vec3 incident=sunColorAt(up,0.)*bandRGB(reefThrough(depth/max(.28,dot(up,L)),depth,columnAt(up)));
    vec3 h=normalize(V+L);
    float nl=dot(n,L),nv=max(.012,dot(n,V)),nh=max(0.,dot(n,h)),vh=max(0.,dot(V,h));
    float a=max(.024,roughness*roughness);
    vec3 fresnel=fresnelSchlick(mix(vec3(.026),albedo,metallic),vh);
    vec3 spec=fresnel*PI*distributionGGX(nh,a)*visibilityGGX(nv,max(.002,nl),a);
    // Tissue that glows from within is stained by its own pigment.
    albedo*=mix(vec3(1.),vec3(1.,.56,.20),.70*step(.001,reefAura.w));
    // Glowing tissue shows its own light rather than a pale lit surface.
    vec3 glow=textureGrad(emissiveMap,vUV,uvDx,uvDy).rgb*emissiveFactor*reefGlow.rgb;
    glow=marineBiolumModulate(vLocalPos,glow,windTime);
    float glowing=reefGlow.w*smoothstep(.015,.22,max(glow.r,max(glow.g,glow.b)));
    vec3 diffuse=albedo*(1.-metallic)*(1.-fresnel)*(1.-glowing);
    vec3 radiance=(diffuse+spec)*max(0.,nl)*incident*focus*visibility;
    radiance+=reefTissue*sqrt(albedo)*vec3(.82,.49,.25)*max(0.,-nl)*incident*visibility*.46;
    float hemisphere=.36+.64*clamp(.5+.5*dot(n,up),0.,1.);
    float foot=mix(.56,1.,smoothstep(0.,.20,vNormHeight));
    // Crisp underwater sky/caustic bounce on shallow reef arches and coral heads
    // so fluted basalt columns and pale chalk strata read cleanly against the bright portal.
    float shallowLift=(1.-smoothstep(14.,24.,depth))*(1.-canyonShelf(up));
    vec3 bounceCol=mix(vec3(.24,.34,.38),vec3(.44,.48,.44),shallowLift);
    radiance+=albedo*(1.-glowing)*ao*foot*(hemisphere*(bounceCol+incident*mix(.56,.96,shallowLift))+vec3(1.16,.98,.72)*1.08/(1.+.035*dot(vRelative,vRelative)));
    // Sunlit shallow reef fish and corals catch warm chromatic-adapted surface
    // bounce so amber fish schools and ochre/pearl/crimson corals pop vividly.
    if (shallowLift > .01 && !specimenBatch && reefTissue > .05 && reefTissue < .95) {
      radiance *= mix(vec3(1.), vec3(1.56, 1.24, .94), shallowLift * smoothstep(.1, .6, reefTissue));
      if (reefTissue > .44 && reefTissue < .58) {
        // Warm sunlit golden-silver dorsal glint on schooling reef fish & swimmers.
        float fishGlint = pow(max(0., dot(n, up)), 1.6) * (.45 + .55 * pow(max(0., 1. - nv), 2.));
        radiance += vec3(.58, .38, .12) * incident * fishGlint * shallowLift * 1.45;
      }
    }
    // Kelp blades are thin: the bright water above and behind them shines
    // through as warm amber gold, most where a sun shaft focuses on them.
    float blade=smoothstep(.9,1.,reefTissue);
    if(blade>0.) {
      // Shift arch kelp curtains from lime-green into rich translucent golden-amber.
      radiance *= vec3(1.18, .72, .26);
      vec3 through=pow(max(albedo,vec3(0)),vec3(.50))*vec3(3.65,1.24,.06);
      float forward=pow(max(0.,dot(-V,L)),2.4), back=abs(nl);
      radiance+=blade*through*incident*visibility*(.34+.58*back+1.85*forward)*mix(1.,focus,.7);
    }
    if (specimenBatch) {
      // The ocean composite integrates the view path. Attenuate the
      // downwelling hemisphere here and add close-range diver fill, ROV and throat lights.
      vec3 columnLight=bandRGB(reefThrough(depth,depth,columnAt(up)));
      vec3 matte=diffuse*specimenTint.rgb;
      float range2=dot(vRelative,vRelative);
      float twilightLift=(1.-smoothstep(45.,85.,depth));
      float diverFill=(1.-smoothstep(80.,135.,depth))*smoothstep(.3,2.,depth+dot(vRelative,up))/(1.+.016*range2);
      float shelfLip=canyonShelf(up);
      float archFocus=focus;
      if (shelfLip>.01 && depth<26.) {
        // Project crisp aperiodic caustics across sunlit canyon basalt arches,
        // overhangs, and shelf sponges to match the dancing seabed web.
        float crisp=reefLens(materialOrigin,eyeInMaterial+vRelative,up,L,min(depth,13.),windTime,min(footprint,.05));
        float sunFace=smoothstep(-.05,.55,nl)*smoothstep(-.10,.65,dot(n,up));
        archFocus=mix(focus,mix(.42,pow(max(crisp,0.),1.45)*1.12,.78),shelfLip*sunFace*.82);
      }
      radiance=(matte+spec)*max(0.,nl)*incident*archFocus*visibility
              +matte*ao*foot*hemisphere*(columnLight*.56+vec3(.07,.10,.10)*twilightLift)
              +matte*ao*foot*diverFill*mix(.82,1.22,twilightLift)*vec3(1.16,1.00,.82)*(.38+.62*nv);
      if (abyssLamp>0.) {
        vec3 specAlb=albedo*(1.-metallic)*specimenTint.rgb;
        if (marineGlowKind==5) {
          float penLum=dot(albedo,vec3(.45,.45,.10));
          specAlb=vec3(.04,.38,.54)*penLum;
        }
        vec3 specF0=mix(vec3(.032),albedo,metallic);
        float specRough=roughness;
        vec3 pyriteGlow=vec3(0);
        if (specimenTint.w<0.) {
          vec3 mp=(eyeInMaterial+vRelative)*vec3(1.35,.95,1.35);
          float warp=mineralNoise(mp*.7);
          float ledge=smoothstep(-.18,.68,dot(n,up));
          float coarse=mineralNoise(mp*4.8+warp*1.4);
          if (specimenTint.w<-.60) {
            // Hydrothermal sulfide chimney & mound: deep wet obsidian-charcoal rock
            // encrusted with crisp glittering metallic gold pyrite crystal clusters
            // on terraced ledges, plus sharp incandescent molten fissure veins.
            specAlb*=vec3(.28,.30,.33);
            specRough=clamp(specRough*.54,.14,.38);
            specF0=max(specF0,vec3(.052));
            float glint=mineralNoise(mp*24.+2.8*coarse);
            float spark=mineralNoise(mp*64.+4.2*glint);
            float pyrite=smoothstep(.58,.80,.42*coarse+.58*glint)*
                         smoothstep(.48,.82,spark+.24*ledge)*(.22+.78*ledge)*min(1.,-specimenTint.w);
            vec3 brass=mix(vec3(.96,.70,.14),vec3(1.26,1.02,.32),spark);
            specAlb=mix(specAlb,brass*.52,pyrite);
            specF0=mix(specF0,vec3(1.0,.80,.26),pyrite);
            specRough=mix(specRough,.08,pyrite);
            float facet=pow(max(0.,dot(reflect(-V,n),normalize(up+vec3(.25,.35,-.15)))),6.);
            pyriteGlow=brass*pyrite*(.20+1.35*facet)*smoothstep(.42,.88,spark);
            if (orificeCount>0) {
              vec3 toward; float od=orificeDistance(vRelative,toward);
              float crackLine=1.-smoothstep(.015,.095,abs(mineralNoise(mp*4.4+2.2*warp)-.5));
              float crackBranch=1.-smoothstep(.014,.08,abs(mineralNoise(mp*9.2-1.8*warp)-.5));
              float crack=max(crackLine,crackBranch*.78)*smoothstep(.28,.72,mineralNoise(mp*8.5+1.4*coarse));
              float throatRim=exp(-od*od/.36)*(.42+2.6*crack);
              float fissureTail=exp(-od*od/4.6)*crack*(.38+.62*(1.-smoothstep(.20,.76,ao)))*3.2;
              pyriteGlow+=vec3(13.5,3.5,.20)*(throatRim+fissureTail)*smoothstep(.60,1.,-specimenTint.w);
            }
          } else if (specimenTint.w<-.25) {
            // Wet obsidian pillow-lava basalt with glossy specular relief and
            // delicate wispy filamentous Beggiatoa bacterial threads on upper slopes.
            specAlb*=vec3(.32,.35,.39);
            specRough=clamp(specRough*.48,.12,.34);
            specF0=vec3(.062,.066,.074);
            float fibre=mineralNoise(mp*vec3(36.,9.,32.)+vec3(3.2*coarse,0.,3.6*warp));
            float patchMask=smoothstep(.44,.78,.52*warp+.48*coarse)*smoothstep(.20,.76,dot(n,up));
            float mat=patchMask*smoothstep(.52,.80,fibre)*.46;
            vec3 matCol=mix(vec3(.52,.44,.16),vec3(.82,.82,.76),smoothstep(.54,.84,fibre));
            specAlb=mix(specAlb,matCol,mat);
            specRough=mix(specRough,.78,mat);
            specF0=mix(specF0,vec3(.025),mat);
          } else {
            // Glossy wet obsidian ferromanganese nodules: crisp specular glints.
            specRough=clamp(specRough*.40,.13,.26);
            specF0=vec3(.086,.094,.108);
          }
        }
        radiance+=spotSurface(vRelative,n,specAlb,specRough,specF0)+pyriteGlow;
        if (specimenTint.w>2.0) {
          // Ethereal translucent golden-amber dumbo octopod: luminous backlit rim
          // & trailing mantle filaments under ROV floodlight beams.
          float edge=pow(1.-nv,2.15);
          float beamSum=0.;
          for (int i=0;i<2;++i) {
            vec3 L;
            float E=spotBeam(i,vRelative+n*.022,L);
            beamSum+=E;
            radiance+=specimenTint.w*E*edge*(.42+.58*max(0.,-dot(n,L)))*
                      sqrt(max(albedo,vec3(0)))*vec3(1.25,.78,.24)*ao;
          }
          radiance+=vec3(1.15,.68,.16)*(.08+.58*edge)*(.35+.65*min(1.,beamSum*.38))*min(1.,specimenTint.w*.34)*ao;
        } else if (specimenTint.w>0.0) {
          // Gossamer translucent silica glass sponges (Euplectella / Chalice) &
          // smoky translucent abyssal anglerfish: sharp delicate luminous rim sheen.
          float edge=pow(1.-nv,2.55);
          float beamSum=0.;
          for (int i=0;i<2;++i) {
            vec3 L;
            float E=spotBeam(i,vRelative+n*.022,L);
            beamSum+=E;
            radiance+=specimenTint.w*E*edge*(.40+.60*max(0.,-dot(n,L)))*
                      vec3(.78,.90,.98)*ao*.58;
          }
          radiance+=vec3(.48,.64,.74)*(.03+.28*edge)*(.30+.70*min(1.,beamSum*.45))*specimenTint.w*ao;
        }
      }
      if (orificeCount>0) {
        vec3 toward;
        float d=orificeDistance(vRelative,toward);
        radiance+=matte*orificeIrradiance(d,dot(n,toward));
      }
    }
    radiance+=glow*mix(2.2,3.4,reefGlow.w)+albedo*workLight(vRelative);
    // Gas-filled chambers under a thin skin: a warm glow strongest at
    // grazing angles and on the sunlit dorsal side.
    radiance+=reefAura.rgb*reefAura.w*(.35+.65*pow(1.-nv,2.))*(.45+.55*clamp(dot(n,up),0.,1.));
    storeMaterial(albedo*(1.-metallic)*(1.-glowing)*specimenTint.rgb,n,roughness);
    color=vec4(radiance,1.);
    foregroundDepth=gl_FragCoord.z;
    return;
  }
  if (organicDetail != 0 && isDoubleSided != 0) {
    // Double-sided photographed foliage blade (e.g. hybrid Tripo trunk + rosette canopy):
    // keep its dedicated 4K photographed leaf veins & normals, add crimson-rust underside + strong backlit SSS.
    if (!gl_FrontFacing) {
      float lum = clamp(dot(albedo, vec3(0.299, 0.587, 0.114)), 0.02, 1.0);
      vec3 lowerEpidermis = mix(vec3(0.022, 0.006, 0.005), vec3(0.165, 0.048, 0.034), smoothstep(0.02, 0.26, lum));
      albedo = mix(albedo * vec3(1.10, 0.35, 0.25), lowerEpidermis, 0.72);
      roughness = clamp(roughness + 0.12, 0.04, 1.0);
    }
    transmission = 0.58;
  } else if (organicDetail != 0 && hasOrganicPacks != 0) {
    float dist = length(vRelative);
    float detailFade = 1.0 - smoothstep(85.0, 145.0, dist);
    float h = vNormHeight;

    // Region masks derived cleanly from Tripo's linear macro albedo + height.
    float upperZone = smoothstep(0.36, 0.54, h);
    float greenScore = smoothstep(0.005, 0.028, albedo.g - max(albedo.r * 1.04, albedo.b * 1.18));
    float crimsonScore = smoothstep(0.008, 0.032, albedo.r - albedo.g * 1.38)
                       * smoothstep(0.002, 0.020, albedo.r - albedo.b * 1.05) * upperZone;
    float petalScore = smoothstep(0.14, 0.28, albedo.r) * smoothstep(0.08, 0.20, albedo.g)
                     * smoothstep(0.04, 0.14, albedo.r - albedo.b) * upperZone;
    float leafMask = clamp(max(greenScore * upperZone, max(crimsonScore, petalScore)), 0.0, 1.0);
    float mossMask = clamp(greenScore * (1.0 - leafMask), 0.0, 1.0);
    float heartwoodMask = clamp(smoothstep(0.045, 0.14, albedo.r - albedo.b)
                              * smoothstep(0.012, 0.055, albedo.r - albedo.g * 1.08)
                              * (1.0 - leafMask) * (1.0 - mossMask), 0.0, 1.0);
    float barkMask = clamp(1.0 - max(leafMask, max(mossMask, heartwoodMask)), 0.0, 1.0);

    // Foliage & blossoms receive backlit subsurface transmission even beyond micro-detail distance.
    transmission = leafMask * mix(0.42, 0.56, petalScore);

    if (detailFade > 0.001) {
      vec3 ln = normalize(vLocalNormal);
      vec3 w = pow(abs(ln), vec3(4.0));
      w /= max(w.x + w.y + w.z, 1e-4);

      // Bark: dual-octave willow fissures (2.2 m macro + 0.65 m fine grain).
      float bLumA, bRghA, bLumB, bRghB;
      vec3 bNormA, bNormB;
      sampleTriplanarPack(willowPack, vLocalPos, ln, w, vec3(0.46, 0.34, 0.46), bLumA, bRghA, bNormA);
      sampleTriplanarPack(willowPack, vLocalPos + vec3(3.1, 1.7, 2.3), ln, w, vec3(1.55, 1.15, 1.55), bLumB, bRghB, bNormB);
      float barkContrast = clamp((bLumA * 0.65 + bLumB * 0.35) / 0.39, 0.38, 1.85);
      vec3 barkNorm = bNormA * 1.15 + bNormB * 0.58;
      float barkRough = mix(bRghA, bRghB, 0.35);

      // Exposed heartwood: vertical split wood grain.
      float wLum, wRgh;
      vec3 wNorm;
      sampleTriplanarPack(woodPack, vLocalPos, ln, w, vec3(0.70, 0.46, 0.70), wLum, wRgh, wNorm);
      float woodContrast = clamp(wLum / 0.46, 0.45, 1.72);
      vec3 woodNorm = wNorm * 1.05;

      // Moss: isotropic fine moss velvet grain.
      float mLum;
      vec3 mNorm;
      sampleTriplanarMoss(vLocalPos, ln, w, 1.10, mLum, mNorm);
      float mossContrast = clamp(mLum / 0.38, 0.52, 1.62);

      // Canopy leaves: fine botanical vein micro-relief & waxy cuticle roughness.
      float lLum, lRgh;
      vec3 lNorm;
      sampleTriplanarPack(leafPack, vLocalPos, ln, w, vec3(0.95, 0.95, 0.95), lLum, lRgh, lNorm);
      float leafContrast = clamp(lLum / 0.36, 0.72, 1.34);

      float totalContrast = barkMask * barkContrast
                          + heartwoodMask * woodContrast
                          + mossMask * mossContrast
                          + leafMask * leafContrast;
      vec3 totalNorm = barkMask * barkNorm
                     + heartwoodMask * woodNorm
                     + mossMask * (mNorm * 0.95)
                     + leafMask * (lNorm * 0.62);
      float targetRough = barkMask * clamp(barkRough, 0.58, 0.96)
                        + heartwoodMask * clamp(wRgh, 0.52, 0.90)
                        + mossMask * 0.90
                        + leafMask * clamp(mix(0.42, lRgh, 0.55), 0.28, 0.68);

      // Saturation-preserving luminance modulation keeps Tripo's rich moss/amber/crimson hues intact.
      float albStrength = mix(0.72, 0.42, leafMask) * detailFade;
      albedo *= mix(1.0, totalContrast, albStrength);
      roughness = mix(roughness, targetRough, 0.72 * detailFade);

      vec3 detWorld = normalMat * totalNorm;
      detWorld -= n * dot(detWorld, n);
      n = normalize(n + detWorld * (0.98 * detailFade));
    }
  }

  vec3 up=normalize(propUp);
  float above=max(.001,dot(vRelative-propFootRel,up)),weatherF0=1.;
  WeatherSample weather=weatheringAt(SurfaceQuery(vRelative,n,up,above,
      vRelative-up*above,weatherKind,1.-ao,footprint));
  float charSnowAmt = 0.0;
  float charWetAmt = 0.0;
  if(weatherKind>=0) applyWeathering(albedo,roughness,n,weatherF0,weather,weatherKind);
  else {
    charWetAmt = clamp(max(weather.wet, max(rainWetness * 0.85, characterWeather.x)), 0.0, 1.0);
    if (shadingModel == 1) {
      // Damp skin catches crisp rain/water sheen without turning grey or muddy.
      albedo *= 1.0 - 0.10 * charWetAmt;
      roughness = mix(roughness, min(roughness, 0.22), 0.65 * charWetAmt);
      weatherF0 = mix(weatherF0, 1.28, charWetAmt);
    } else if (shadingModel != 2) {
      albedo *= 1.0 - 0.30 * charWetAmt * (1.0 - metallic);
      roughness = mix(roughness, min(roughness, 0.22), 0.75 * charWetAmt);
      weatherF0 = mix(weatherF0, 1.32, charWetAmt * (1.0 - metallic));
    }
    if (characterWeather.y > 0.001 && (shadingModel == 0 || shadingModel == 3)) {
      float upFace = smoothstep(shadingModel == 3 ? 0.52 : 0.30, shadingModel == 3 ? 0.90 : 0.82, dot(n, up));
      vec3 sp = vLocalPos * 24.0;
      float s1 = fract(sin(dot(floor(sp), vec3(12.9898, 78.233, 37.719))) * 43758.5453);
      float s2 = 0.5 + 0.5 * sin(vLocalPos.x * 38.0 + sin(vLocalPos.z * 29.0) * 1.6 + vLocalPos.y * 22.0);
      float snowNoise = mix(s2, s1, 0.32);
      float maxCover = shadingModel == 3 ? 0.42 : 0.76;
      charSnowAmt = clamp(characterWeather.y * upFace * (0.48 + 0.72 * snowNoise), 0.0, maxCover);
      albedo = mix(albedo, vec3(0.86, 0.90, 0.95), charSnowAmt);
      roughness = mix(roughness, 0.60, charSnowAmt);
      metallic *= 1.0 - charSnowAmt;
    }
  }
  float honey=0.;
  float wlRim=0.;
  vec3 wlRimTint=vec3(0.95, 0.88, 0.78);
  if(woodlandStyle>0) {
    float aut=woodlandSeason.x, snw=woodlandSeason.y, frst=woodlandSeason.z;
    float upFace=dot(n,up);
    float green=smoothstep(.006,.040,albedo.g-max(albedo.r*.92,albedo.b*1.04));
    if(woodlandStyle==1) {
      // Woody & stone (nurse log, stump, mossy erratic boulder): soft bright velvety
      // sunlit olive-green moss cap + pale silver-grey birch bark + rich splintered
      // amber-brown hollow heartwood + matte-weathered dark granite!
      float coolRock=smoothstep(.002,.028,albedo.b-albedo.r*.92)*(1.-green);
      float warmWood=smoothstep(.020,.085,albedo.r-albedo.b*1.25)*(1.-green);
      float paleBark=smoothstep(.16,.46,dot(albedo,vec3(.30,.55,.15)))*(1.-green)*(1.-warmWood);
      vec3 velvetOlive=mix(vec3(.075,.145,.020), vec3(.285,.415,.064), clamp(albedo.g*4.5,0.,1.));
      albedo=mix(albedo, mix(albedo*vec3(.92,1.14,.46), velvetOlive, .58), green*.88);
      albedo=mix(albedo, albedo*vec3(1.24,1.02,.76), warmWood*.78);
      albedo=mix(albedo, albedo*vec3(1.16,1.16,1.14), paleBark*.48);
      albedo=mix(albedo, albedo*vec3(.72,.74,.76), coolRock*.62);
      roughness=mix(roughness, max(roughness,.97), green);
      roughness=mix(roughness, max(roughness,.80), coolRock*.65);
      wlRim=max(wlRim, green*.58);
      wlRimTint=mix(wlRimTint, vec3(.86,1.06,.34), green);
    } else if(woodlandStyle==2) {
      // Speckled puffball colony: natural warm creamy-ochre with delicate organic brown speckles.
      float lum=dot(albedo, vec3(.299,.587,.114));
      vec3 warmCream=mix(vec3(.095,.068,.036), vec3(.64,.53,.34), smoothstep(.04,.55,lum));
      albedo=mix(albedo, warmCream, (1.-green)*.42);
      roughness=mix(roughness, .86, 1.-green);
      transmission=(1.-green)*.22;
    } else if(woodlandStyle==3) {
      // Amber-bell chanterelle cluster: warm sunlit golden-apricot translucent funnel caps & fluted gills
      // (matte-satin organic tissue, ZERO plastic specular glare!).
      float lum=dot(albedo, vec3(.299,.587,.114));
      vec3 apricotChan=mix(vec3(.24,.12,.018), vec3(.78,.52,.105), smoothstep(.03,.54,lum));
      albedo=mix(albedo, apricotChan, (1.-green)*.58);
      roughness=mix(roughness, .56, 1.-green);
      transmission=(1.-green)*.62;
    } else if(woodlandStyle==4) {
      // Tiered shelf polypore brackets: rich cinnamon-russet / mahogany with warm pale pore rim.
      albedo*=vec3(.88,.76,.62);
      roughness=max(roughness, .74);
    } else if(woodlandStyle==5) {
      // Boreal sword fern & blackberry bramble: luminous fresh emerald fronds + glossy dark-purple/burgundy berries.
      float berry=smoothstep(.008,.045,albedo.r+albedo.b-albedo.g*1.85)*(1.-green);
      albedo=mix(albedo, albedo*vec3(.86,1.18,.58), green*.72);
      albedo=mix(albedo, albedo*vec3(.78,.42,.68), berry*.55);
      roughness=mix(roughness, .44, green);
      roughness=mix(roughness, .18, berry);
      transmission=.50*(.35+.65*green);
    } else if(woodlandStyle==6) {
      // Autumn pleated rosette clump: rich antique bronze-ochre (desaturated cleanly from clay orange).
      albedo*=mix(vec3(.68,.92,.62), vec3(.82,.72,.44), aut);
      roughness=clamp(roughness, .48, .78);
      transmission=.48;
    } else if(woodlandStyle==7 || woodlandStyle==8) {
      if (desertHabitat) {
        // Desert fauna borrow the fur and feather styles. They keep the shading
        // their own views were approved with.
        roughness=max(roughness, woodlandStyle==7 ? .82 : .72);
        wlRim=woodlandStyle==7 ? .42 : .34;
      } else {
        // Woodland fauna fur (browser, climber) & feathers (crested forager bird): crisp key & sunlit rim readability!
        if (woodlandStyle == 8) albedo *= vec3(1.16, 1.14, 1.12);
        roughness=max(roughness, woodlandStyle==7 ? .82 : .68);
        wlRim=woodlandStyle==7 ? .52 : .54;
        wlRimTint=woodlandStyle==8 ? vec3(1.06, .96, .80) : vec3(1.00, .94, .82);
      }
    } else if(woodlandStyle==9) {
      // Woodland spore beetle: natural satin-gloss dark chitin.
      roughness=clamp(roughness, .22, .44);
    }
    // Winter frost & snow caps on upward-facing logs, boulders, stumps, and shrubs.
    if(snw>.02 && woodlandStyle<=6) {
      float cap=snw*smoothstep(.28,.72,upFace);
      albedo=mix(albedo, vec3(.84,.89,.94), cap);
      roughness=mix(roughness, .64, cap);
      transmission*=1.-cap;
    } else if(frst>.02 && woodlandStyle<=6) {
      float rimF=frst*smoothstep(.45,.88,upFace)*.45;
      albedo=mix(albedo, vec3(.78,.84,.88), rimF);
    }
  } else if(forestHabitat) {
    float green=smoothstep(.002,.030,albedo.g-max(albedo.r*.92,albedo.b))*
                smoothstep(-.05,.52,dot(n,up));
    float crimson=smoothstep(.010,.055,albedo.r-max(albedo.g,albedo.b));
    if(waxyLeaves) {
      albedo*=mix(vec3(1),vec3(1.12,1.32,.96),green);
      albedo*=mix(vec3(1),vec3(1.32,.86,.88),crimson*.82);
      roughness=mix(roughness,min(roughness,.10+.12*orm.g),green);
    } else if(mossyProp) {
      // Rich velvet emerald moss cushions across nurse logs, boulders, and outcrops,
      // plus subtle lift on weathered wood/shelf-fungi so foreground hero logs never crush black.
      vec3 velvetMoss = mix(vec3(.048,.138,.020), vec3(.145,.285,.038), clamp(albedo.g * 8.0, 0., 1.));
      albedo *= mix(vec3(1.28,1.20,1.10), vec3(1.12,1.62,.82), green);
      albedo = mix(albedo, velvetMoss, green * .55);
      roughness=mix(roughness,max(roughness,.78-.10*weather.wet),green);
    }
    if(nectarBell) {
      honey=smoothstep(.015,.095,albedo.r-albedo.b)*smoothstep(.08,.34,vNormHeight);
      albedo=mix(albedo,albedo*vec3(1.52,1.26,.56),honey);
      roughness=mix(roughness,.22,honey);
    }
  }
  float iceScatter = 0.;
  float frostMask = charSnowAmt * 0.52;
  float highlandsFurMask = 0.;
  if(highlandsHabitat) {
    float upFace = clamp(dot(n, up), 0., 1.);
    if(glacialIce) {
      // Sculpted photoreal arctic glacier ice & calved brash-ice floes: crisp
      // luminous snow-white upper ridges & frosted ice edges transitioning into
      // bright translucent glacier-cyan/sapphire facets (zero dark grey blocks!).
      iceScatter = clamp(mix(0.55, 0.96, ormExtra), 0., 1.);
      float snowCap = smoothstep(0.28, 0.68, upFace) * (1. - 0.18 * iceScatter);
      float lum = smoothstep(0.04, 0.52, dot(albedo, vec3(0.3, 0.5, 0.2)));
      vec3 glacialCore = mix(vec3(0.24, 0.60, 0.78), vec3(0.84, 0.94, 0.99), lum);
      albedo = mix(albedo * vec3(1.02, 1.08, 1.12), glacialCore, 0.68 * iceScatter);
      albedo = mix(albedo, vec3(0.97, 0.99, 1.00), clamp(snowCap * 0.94 + 0.24 * lum, 0., 1.));
      roughness = mix(clamp(roughness, 0.12, 0.42), 0.16, 0.52 * iceScatter * (1. - snowCap));
      roughness = mix(roughness, 0.58, snowCap);
      alpha = 1.0;
    } else if(frostBasalt) {
      // Deep dark volcanic charcoal-black frost-shattered basalt & talus with
      // subtle muted alpine crustose lichen (zero neon-lime stickers) and crisp
      // snow-dusted crevices.
      frostMask = clamp(ormExtra, 0., 1.);
      float frostCap = clamp(frostMask * 0.68 + smoothstep(0.82, 0.97, upFace) * 0.16 * smoothstep(0.46, 0.80, frostMask + 0.26), 0., 1.);
      float isNeon = smoothstep(0.04, 0.18, max(albedo.r, albedo.g) - albedo.b);
      float lumB = dot(albedo, vec3(0.3, 0.5, 0.2));
      albedo = mix(albedo, mix(vec3(lumB * 0.72), vec3(0.18, 0.19, 0.08), 0.45), isNeon * 0.72);
      float darkRock = 1. - smoothstep(0.24, 0.58, dot(albedo, vec3(0.3, 0.5, 0.2)));
      albedo *= mix(0.66, 0.46, darkRock * (1. - frostCap));
      albedo = mix(albedo, vec3(0.93, 0.96, 0.99), frostCap * 0.58);
      roughness = mix(roughness, 0.52, frostCap * 0.52);
    } else if(alpineFlora) {
      // Rich high-altitude flora: convert cool blue-slate krummholz pine needles
      // into authentic deep dark alpine olive-pine green, boost ruby-crimson
      // cushion shrubs and warm sunlit golden-ochre sedge tussocks!
      transmission = max(transmission, 0.28);
      float lumF = dot(albedo, vec3(0.30, 0.55, 0.15));
      float isCrimson = smoothstep(0.025, 0.14, albedo.r - max(albedo.g, albedo.b));
      float isOchre = smoothstep(0.018, 0.12, min(albedo.r, albedo.g * 1.18) - albedo.b) * (1. - isCrimson);
      // Krummholz pine needles are blue-teal/slate in cooked albedo (b >= r).
      float isBluePine = smoothstep(-0.015, 0.045, albedo.b - albedo.r) * (1. - isCrimson) * (1. - isOchre) *
                         (1. - smoothstep(0.28, 0.55, lumF));
      float isGreen = smoothstep(0.004, 0.045, albedo.g - albedo.b) * (1. - isCrimson) * (1. - isOchre);
      vec3 alpinePine = mix(vec3(0.022, 0.044, 0.012), vec3(0.095, 0.145, 0.036), smoothstep(0.02, 0.24, lumF));
      albedo = mix(albedo, alpinePine, clamp(isBluePine * 0.92 + isGreen * 0.55, 0., 0.94));
      albedo = mix(albedo, albedo * vec3(1.62, 0.44, 0.42), isCrimson * 0.76);
      albedo = mix(albedo, albedo * vec3(1.78, 1.42, 0.30), isOchre * 0.78);
    } else {
      // Alpine wildlife (Crag-Horn Grazers, Marmots, Scavengers, Soarers):
      // lift silver-grey woolly coats cleanly into bright sunlit alpine mountain-goat
      // cream-white while keeping dark horns and hooves sharp charcoal.
      float lumW = dot(albedo, vec3(0.30, 0.55, 0.15));
      float satW = max(albedo.r, max(albedo.g, albedo.b)) - min(albedo.r, min(albedo.g, albedo.b));
      float wool = smoothstep(0.055, 0.19, lumW) * (1. - smoothstep(0.09, 0.24, satW));
      vec3 creamCoat = vec3(0.84, 0.82, 0.78) * clamp(0.68 + 1.35 * lumW, 0.65, 1.18);
      albedo = mix(albedo, creamCoat, wool * 0.82);
      // Flag furry wool/pelt zones (keeping dark horns & hooves sharp charcoal) for Neural PRT multi-scatter.
      // Deadwood snags and mineral outcrops share this branch; only fauna carry fur.
      highlandsFurMask = highlandsFauna ? clamp(max(wool * 0.95, smoothstep(0.06, 0.24, lumW) * 0.72), 0., 1.) : 0.;
      roughness = mix(roughness, max(roughness, 0.80), highlandsFurMask);
    }
  }
  if(desertHabitat) {
    if(desertSandBank) {
      if(desertStrata) {
        // Mesa outcrops, arches and hoodoos carry the erg's own bedding:
        // terracotta, ochre, cream and rust beds under a dark caprock.
        float bedAlt = propAltitude + dot(vRelative - propFootRel, up);
        albedo = ergStrata(albedo, bedAlt, vLocalPos, vNormHeight, localSpan);
      } else {
        // Thorn trees, caudex trunks and ventifacts keep a weathered buff.
        float lumR = dot(albedo, vec3(.28, .54, .18));
        vec3 buffRock = mix(vec3(.30, .23, .16), vec3(.78, .69, .54), smoothstep(.06, .74, lumR));
        albedo = mix(albedo, buffRock, .74);
      }
      float baseBank = smoothstep(.28, .0, vNormHeight) * smoothstep(-.15, .65, dot(n, up));
      float ledgeDust = smoothstep(.54, .94, dot(n, up)) * smoothstep(.05, .38, vNormHeight) * .40;
      float bank = clamp(baseBank * .76 + ledgeDust, 0., .80);
      vec3 sandTint = vec3(.64, .38, .15);
      albedo = mix(albedo, sandTint, bank);
      roughness = mix(roughness, .78, bank);
    }
    if(desertCrystal) {
      // Halite crystal faces and fused golden fulgurite glass catch crisp desert sunlight.
      roughness = mix(roughness, min(roughness, .20 + .12 * orm.g), .78);
    }
  }
  if(shoreHabitat) {
    if(shoreTint.a > 0.0) {
      float lumT = dot(albedo, vec3(.2126, .7152, .0722));
      albedo = mix(albedo, vec3(clamp(lumT * 1.95 + 0.14, 0.18, 0.72)) * shoreTint.rgb, shoreTint.a);
    }
    float wander=.10*sin(dot(vLocalPos,vec3(3.1,0.,2.3)))+.06*sin(dot(vLocalPos,vec3(-7.3,0.,9.1)));
    float wet=1.-smoothstep(shoreWetLine-.05,shoreWetLine+.32,above+wander);
    float film=max(wet,shoreDamp);
    float porous=1.-metallic;
    float bio=0.;
    if(shoreGrade>0.) {
      float luma=dot(albedo,vec3(.2126,.7152,.0722));
      float pink=smoothstep(.02,.12,min(albedo.r,albedo.b)-albedo.g)*smoothstep(.10,.30,albedo.r);
      float red=smoothstep(.10,.35,albedo.r-max(albedo.g,albedo.b));
      float shell=smoothstep(.02,.10,albedo.b-max(albedo.r,albedo.g));
      float cream=smoothstep(.24,.55,luma)*(1.-smoothstep(.05,.18,abs(albedo.r-albedo.b)));
      float kelp=smoothstep(.02,.10,albedo.g-albedo.b)*smoothstep(.02,.12,albedo.r-albedo.b)*(1.-cream);
      bio=clamp(red+pink+shell+cream+kelp,0.,1.);
      albedo=mix(albedo,vec3(luma)*vec3(.96,.80,.86),pink*.84*shoreGrade);
      albedo=mix(albedo,vec3(max(albedo.r*1.45,.28),albedo.g*.52,albedo.b*.58),red*(1.-pink*.65)*shoreGrade);
      albedo=mix(albedo,vec3(luma)*vec3(.52,.64,.90)*.88,shell*.78*shoreGrade);
      albedo=mix(albedo,vec3(luma)*vec3(1.18,1.14,1.02),cream*.70*shoreGrade);
      albedo=mix(albedo,albedo*vec3(.96,1.12,.64),kelp*.72*shoreGrade);
      roughness=mix(roughness,mix(.22,.34,orm.g),(red+kelp)*shoreGrade);
      roughness=mix(roughness,.64,cream*shoreGrade);
      float rock=(1.-bio)*shoreGrade;
      float tone=dot(albedo,vec3(.2126,.7152,.0722));
      vec3 slateBasalt=vec3(clamp(tone*1.45+.042,.068,.21))*vec3(.78,.88,.98);
      albedo=mix(albedo,slateBasalt,.92*rock);
    }
    float wetDark=mix(.62,.92,bio);
    albedo*=mix(1.,wetDark,wet*porous)*mix(1.,mix(.84,.96,bio),shoreDamp*(1.-wet)*porous);
    roughness=mix(roughness,min(roughness,.13+.12*orm.g),wet);
    roughness=mix(roughness,roughness*.66,shoreDamp*(1.-wet));
    weatherF0=mix(weatherF0,1.35,film);
  }
  vec3 view = normalize(-vRelative);
  if (shadingModel == 1) {
    // Dual-octave submillimetre skin pore + fine dermis micro-grain in bind space, filtered below pixel size.
    vec3 p = vLocalPos * 1700.0;
    float fade = 1.0 - smoothstep(0.25, 1.4, 1700.*localSpan);
    vec3 cell = floor(p);
    vec3 jitter = fract(sin(vec3(dot(cell, vec3(12.99, 78.23, 45.11)),
                                 dot(cell, vec3(39.35, 11.14, 83.27)),
                                 dot(cell, vec3(73.83, 52.51, 19.19)))) * 43758.54);
    vec3 d = fract(p) - (0.25 + 0.5 * jitter);
    vec3 pore = d * exp(-dot(d,d) * 24.0);
    vec3 p2 = vLocalPos * 620.0;
    float fade2 = 1.0 - smoothstep(0.35, 1.8, 620.*localSpan);
    vec3 c2 = floor(p2);
    vec3 j2 = fract(sin(vec3(dot(c2, vec3(41.17, 29.71, 63.13)),
                             dot(c2, vec3(17.43, 89.23, 31.07)),
                             dot(c2, vec3(67.91, 13.37, 53.89)))) * 28461.37);
    vec3 d2 = fract(p2) - (0.25 + 0.5 * j2);
    vec3 grain = d2 * exp(-dot(d2, d2) * 18.0);
    vec3 t = normalize(vTangent.xyz - n * dot(vTangent.xyz, n));
    vec3 b = cross(n, t);
    n = normalize(n + (fade * 0.28 * (pore.x * t + pore.y * b))
                    + (fade2 * 0.11 * (grain.x * t + grain.y * b)));
    roughness = clamp(roughness, mix(0.34, 0.18, charWetAmt), 0.65);
  } else if (shadingModel == 2) {
    // Eye materials use an iris-centred UV disk. Darken limbus, grazing iris depth, and upper-lid shadow.
    float radius = length(vUV - vec2(0.5));
    float limbus = 1.0 - smoothstep(0.012, 0.048, abs(radius - 0.24));
    float iris = 1.0 - smoothstep(0.20, 0.25, radius);
    float upperLidAO = smoothstep(0.62, 0.92, vUV.y) * 0.28;
    albedo *= 1.0 - 0.28 * limbus - 0.14 * iris * (1.0 - abs(dot(n, view))) - upperLidAO;
  }
  vec3 halfway = normalize(view + sun);
  float NoL = max(dot(n, sun), 0.0);
  float NoV = clamp(dot(n, view), 1e-4, 1.0);
  float NoH = max(dot(n, halfway), 0.0);
  float VoH = max(dot(view, halfway), 0.0);
  float a = max(roughness * roughness, 0.0025);

  vec3 f0 = mix(vec3(0.04*weatherF0), albedo, metallic);
  if (forestHabitat && iridescentCarapace) {
    // Thin-film structural iridescence on chitinous beetle elytra & pronotum:
    // shifts smoothly across emerald, teal-cyan, and warm bronze-gold by NoV.
    float shellMask = smoothstep(0.28, 0.48, vNormHeight);
    float film = clamp(1.0 - NoV, 0.0, 1.0);
    vec3 irid = mix(vec3(0.18, 0.78, 0.44),
                    mix(vec3(0.86, 0.64, 0.16), vec3(0.10, 0.56, 0.72),
                        smoothstep(0.45, 0.92, film)),
                    smoothstep(0.10, 0.68, film));
    roughness = mix(roughness, min(roughness, 0.22), 0.78 * shellMask);
    a = max(roughness * roughness, 0.0025);
    metallic = mix(metallic, max(metallic, 0.55), 0.72 * shellMask);
    albedo = mix(albedo, albedo * mix(vec3(1.0), irid * 1.45, 0.42), shellMask);
    f0 = mix(f0, irid * 0.75, 0.65 * shellMask);
  }
  vec3 diffuseColor = albedo * (1.0 - metallic);
  vec2 dfg = textureLod(iblBRDF, vec2(NoV, roughness), 0.0).rg;
  // Multi-scattering energy compensation keeps rough metals and enamel vibrant.
  vec3 energyComp = 1.0 + f0 * (1.0 / max(dfg.x + dfg.y, 0.14) - 1.0);

  vec3 F = fresnelSchlick(f0, VoH);
  vec3 specDirect = F * PI * distributionGGX(NoH, a) * visibilityGGX(NoV, NoL, a) * energyComp;
  vec3 direct = (diffuseColor * (1.0 - F) + specDirect) * NoL;

  float signedNoL = dot(n, sun);
  if (shadingModel == 1) {
    // Pre-integrated wrap SSS with warm hemoglobin terminator band and backlit ear/nose scatter.
    float wrapped = max((signedNoL + 0.48) / 1.48, 0.0);
    float terminator = smoothstep(-0.36, 0.28, signedNoL) * (1.0 - smoothstep(0.08, 0.72, signedNoL));
    float oilyAlpha = pow(roughness * 0.42, 2.0);
    vec3 oily = F * PI * distributionGGX(NoH, oilyAlpha) * visibilityGGX(NoV, NoL, oilyAlpha);
    float backlit = pow(max(dot(-sun, view), 0.0), 3.0) * max(-signedNoL, 0.0) * (1.0 - NoV);
    vec3 sssDirect = subsurfaceColor * ((wrapped - NoL) + 0.14 * terminator + 0.20 * backlit);
    direct = diffuseColor * ((1.0 - F) * NoL + sssDirect)
           + specularTint * mix(specDirect, oily, mix(0.22, 0.42, charWetAmt)) * NoL;
  } else if (shadingModel == 2) {
    // Crisp wet cornea clearcoat specular + pinpoint sun catchlight off the smooth corneal dome.
    float cNoL = max(dot(flatN, sun), 0.0);
    float cNoV = clamp(dot(flatN, view), 1e-4, 1.0);
    float cNoH = max(dot(flatN, halfway), 0.0);
    float coat = 0.028 * 0.028;
    direct += specularTint * cNoL * fresnelSchlick(vec3(0.032), VoH) * PI *
              distributionGGX(cNoH, coat) * visibilityGGX(cNoV, cNoL, coat);
  } else if (shadingModel == 3) {
    // Strand V follows card length. Break up both Kajiya-Kay lobes with per-strand tangent shift.
    vec3 strand = normalize(cross(flatN, vTangent.xyz)) * vTangent.w;
    float strandShift = (sin(vUV.x * 160.0 + vLocalPos.x * 240.0) * 0.6 +
                         sin(vUV.x * 340.0 - vLocalPos.z * 190.0) * 0.4) * 0.065;
    float h1 = dot(normalize(strand + (0.09 + strandShift) * n), halfway);
    float h2 = dot(normalize(strand + (-0.22 + strandShift * 1.4) * n), halfway);
    float gloss = pow(max(0.0, 1.0 - h1*h1), mix(64.0, 18.0, roughness));
    float scatter = pow(max(0.0, 1.0 - h2*h2), 10.0);
    direct = diffuseColor * max((signedNoL + 0.30) / 1.30, 0.0) +
             specularTint * NoL * (0.24 * gloss + 0.28 * albedo * vec3(1.0, 0.68, 0.46) * scatter);
  }

  float csmLit = terrainShadow(vRelative, flatN, up, propAltitude);
  float heroLit = sampleHeroShadow(vRelative, flatN, sun);
  float lit = min(csmLit, heroLit);

  vec3 sunCol = sunColorAt(up, propAltitude);
  float sunUp = smoothstep(-0.05, 0.28, dot(up, sun));

  // Sky probe IBL with full AO (no double-hemisphere darkening).
  vec3 mirror = f0 * dfg.x + dfg.y;
  float specOcc = clamp(pow(NoV + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
  vec3 skyDiff = skyIrradiance(n, up, sun);
  vec3 skySpec = nightMirror(skyReflection(reflect(-view, n), up, sun, roughness), up);
  // Subtle sky-dome lift + warm sunlit terrain bounce onto side & underside faces
  // so shadowed vertical enamel, rubber treads, bark hollows, and fur keep clear form.
  float sideAndDown = clamp(0.62 - 0.52 * dot(n, up), 0.0, 1.0);
  vec3 terrainBounce = sunCol * vec3(0.28, 0.21, 0.15) * (0.55 * sideAndDown * sunUp);
  vec3 fillSky = skyIrradiance(up, up, sun) * (0.28 * sideAndDown);
  float contactAO = 1.0;
  float specBoost = 1.15;
  if (woodlandStyle > 0 && desertHabitat) {
    // Desert fauna that borrow a woodland style keep their approved contrast.
    skyDiff *= mix(.52, .86, ao);
    terrainBounce *= 0.24;
    fillSky *= 0.28;
    contactAO = mix(.18, 1., smoothstep(0., .28, vNormHeight)) * (.72 + .28 * ao);
    specOcc *= mix(.48, 1., contactAO);
    specBoost = 1.12;
  } else if (woodlandStyle > 0) {
    // Rich cinema woodland contrast: grounded dark contact AO at base,
    // crisp cool mossy shadow fill, and clean golden-hour direct sunlight!
    // Give the perched songbird & warm hollow log natural sunlit wrap readability.
    float birdLift = woodlandStyle == 8 ? 1.32 : (woodlandStyle == 1 ? 1.12 : 1.0);
    skyDiff *= mix(.56, .92, ao) * birdLift;
    terrainBounce *= woodlandStyle == 8 ? 0.42 : 0.28;
    fillSky *= woodlandStyle == 8 ? 0.46 : 0.32;
    contactAO = mix(woodlandStyle == 8 ? .42 : .22, 1., smoothstep(0., .24, vNormHeight)) * (.74 + .26 * ao);
    specOcc *= mix(.48, 1., contactAO);
    specBoost = woodlandStyle == 3 ? 0.72 : 1.05;
  } else if (forestHabitat) {
    // Under a monsoon canopy, preserve rich dark ground-contact crevices while
    // keeping foreground nurse logs, shelf fungi, rosettes, and basalt outcrops
    // legible with dappled skylight and crisp wet-cuticle sky-IBL sheen.
    skyDiff *= mix(.76,1.12,ao);
    terrainBounce *= 0.56;
    fillSky *= 0.68;
    contactAO = mix(.48,1.,smoothstep(0.,.18,vNormHeight))*(.82+.18*ao);
    specOcc *= mix(.64,1.,contactAO);
    specBoost = waxyLeaves ? 1.78 : 1.50;
  } else if (highlandsHabitat) {
    // Crisp high-altitude lighting: cool alpine sky fill, grounded contact AO
    // where boulders/roots/hooves meet scree or snow, and sharp specular rims.
    contactAO = mix(glacialIce ? .72 : .42, 1., smoothstep(0., .20, vNormHeight)) * (.82 + .18 * ao);
    terrainBounce *= glacialIce ? 0.35 : 0.48;
    fillSky *= glacialIce ? 0.85 : 0.55;
    specBoost = glacialIce ? 1.55 : 1.25;
  } else if (desertHabitat) {
    // Warm sunlit sand bounce onto shaded flanks + grounded contact AO at the
    // sand/salt collar so every arch, hoodoo, boulder and rosette seats flush.
    terrainBounce *= vec3(1.85, 1.48, .98);
    fillSky *= 0.72;
    contactAO = mix(.34, 1., smoothstep(0., .24, vNormHeight)) * (.76 + .24 * ao);
    specOcc *= mix(.60, 1., contactAO);
    specBoost = desertCrystal ? 1.80 : 1.05;
  }
  if (shoreHabitat) {
    float basaltCoast = smoothstep(.9990, .9998, dot(up, vec3(.661295438, .749249692, .036238696)));
    if (basaltCoast > 0.01) {
      // Match cool overcast storm daylight across ALL rocky-coast props (crab, driftwood,
      // waders, basalt ledges) so driftwood reads cool salt-bleached silver and crabs read dark basalt!
      float sLum = dot(sunCol, vec3(0.28, 0.54, 0.18));
      sunCol = mix(sunCol, vec3(sLum) * vec3(0.84, 0.94, 1.04), 0.84 * basaltCoast);
      terrainBounce = mix(terrainBounce, terrainBounce * vec3(0.42, 0.68, 0.88), basaltCoast);
      skyDiff *= mix(1.0, 1.38, basaltCoast);
      fillSky += skyIrradiance(up, up, sun) * vec3(.78, .92, 1.05) * (0.36 * basaltCoast);
      specBoost = max(specBoost, mix(1.15, 1.46, basaltCoast));
    }
    if (shoreGrade > 0.0) {
      skyDiff *= 1.12;
      fillSky += skyIrradiance(up, up, sun) * vec3(.78, .92, 1.05) * 0.22;
      specBoost = max(specBoost, 1.45);
    }
    if (waxyLeaves) {
      // Luminous waxy jade-mint cup-lotus upper leaves catching overcast sky light
      // while preserving deep velvety crimson-burgundy undersides!
      float greenMask = smoothstep(0.012, 0.085, diffuseColor.g - diffuseColor.r);
      diffuseColor *= mix(vec3(1.0), vec3(1.18, 1.36, 1.18), greenMask);
      skyDiff *= mix(1.0, 1.32, greenMask);
    }
    if (mossyProp) {
      // Brighter bleached silver-grey driftwood tips & vibrant wet emerald moss spine!
      float mossMask = smoothstep(0.015, 0.08, diffuseColor.g - diffuseColor.b);
      float paleWood = smoothstep(0.14, 0.42, dot(diffuseColor, vec3(0.3, 0.5, 0.2))) * (1.0 - mossMask);
      diffuseColor *= mix(vec3(1.0), vec3(1.22, 1.34, 1.12), mossMask * 0.7);
      diffuseColor = mix(diffuseColor, diffuseColor * vec3(1.32, 1.34, 1.30), paleWood * 0.55);
      skyDiff *= 1.24;
    }
  }
  vec3 ambient = diffuseColor * (1.0 - mirror) * (skyDiff + terrainBounce + fillSky) * ao * contactAO
               + mirror * energyComp * skySpec * specOcc * specBoost;
  if (forestHabitat && mossyProp) {
    // Dappled humid skylight wrap over mossy nurse logs, boulders, and outcrops so
    // shadowed bark ridges, shelf fungi, and emerald moss pillows read with rich form.
    float upWrap = smoothstep(-0.20, 0.72, dot(n, up));
    ambient += max(diffuseColor, vec3(0.020, 0.026, 0.015)) *
               skyIrradiance(up, up, sun) * (0.20 + 0.42 * upWrap) * (0.45 + 0.55 * ao);
  }

  if (shadingModel == 1) {
    // Subtle warm dermis bounce in shadowed creases keeps skin alive under cool sky light.
    ambient += diffuseColor * subsurfaceColor * skyDiff * (0.14 * ao * (1.0 - 0.5 * NoL));
  } else if (shadingModel == 2) {
    vec3 reflected = skyReflection(reflect(-view, flatN), up, sun, 0.025);
    float cNoV = clamp(dot(flatN, view), 1e-4, 1.0);
    ambient += specularTint * fresnelSchlick(vec3(0.028), cNoV) * nightMirror(reflected, up) * (0.34 * ao);
  }
  // Backlit foliage subsurface transmission matching planet_biosphere_shaders.hpp.
  // Sunlight striking the upper canopy transmits through onto the shaded underside,
  // so do not extinguish transmission with underside self-shadowing (heroLit).
  vec3 sss = vec3(0.0);
  if (transmission > 0.001) {
    float wrapBack = max(dot(-n, sun), 0.0) * 0.75 + 0.25 * max(dot(up, sun), 0.0);
    float forwardScatter = 0.42 + 0.58 * pow(max(dot(-sun, view), 0.0), 2.0);
    float back = transmission * wrapBack * forwardScatter;
    float canopySun = mix(0.45, 1.0, csmLit) * sunUp;
    // Slightly warm-crimson lifted transmittance so deep burgundy undersides read vividly against bright sky.
    vec3 sssTint = mix(vec3(1.22, 1.06, 0.68), vec3(1.85, 0.78, 0.62), smoothstep(0.01, 0.05, albedo.r - albedo.g));
    sss += (albedo + vec3(0.035, 0.018, 0.012)) * sssTint * sunCol * canopySun * back * (0.60 + 0.40 * ao);
    sss += skyIrradiance(up, up, sun) * (albedo + vec3(0.02, 0.014, 0.01)) * (0.55 + 0.45 * ao)
         * (1.45 * transmission) * vec3(1.12, 1.16, 0.92);
  }

  vec3 emissive = textureGrad(emissiveMap,vUV,uvDx,uvDy).rgb * emissiveFactor;
  if (shadingModel == 3) {
    ambient *= mix(1.0, vFurPrt.a, 0.62);
    sss += diffuseColor * vFurPrt.rgb * sunCol * mix(0.28, 1.0, lit) * 0.85;
  } else if (highlandsFurMask > 0.02) {
    // Decoupled Neural PRT multi-scatter wool/fur softness on Highlands grazers & marmots:
    // warm multi-bounce backlit/terminator sheen + rich velvety shaded fur crevices.
    float skyPrt = mix(1.0, vFurPrt.a, 0.78 * highlandsFurMask);
    vec3 foldWarmth = mix(vec3(1.16, 1.00, 0.80), vec3(1.02, 1.00, 0.96), smoothstep(0.45, 0.98, vFurPrt.a));
    ambient *= foldWarmth * skyPrt;
    vec3 woolScatter = mix(diffuseColor, pow(max(diffuseColor, vec3(0.002)), vec3(0.74)) * vec3(1.14, 0.98, 0.78), 0.48);
    sss += woolScatter * vFurPrt.rgb * sunCol * mix(0.32, 1.0, lit) * (highlandsFurMask * 1.15);
  }
  vec3 radiance = direct * sunCol * lit + ambient + sss + emissive +
                  headlampSurface(vRelative, n, view, diffuseColor, roughness, f0);
  if (nightWeight > 0. && biolumKind > 0) {
    // Organic nocturnal bioluminescence on humid jungle fungi & nectar pods,
    // modulated by gill underside orientation, cap veins, Fresnel rim & slow pulse.
    float rim = pow(1.0 - NoV, 1.85);
    float underside = smoothstep(0.32, -0.55, dot(n, up));
    float capTop = smoothstep(0.18, 0.78, vNormHeight);
    float vein = 0.5 + 0.5 * sin(vLocalPos.x * 29.0 + sin(vLocalPos.z * 23.0 + vLocalPos.y * 17.0));
    float pulse = 0.78 + 0.22 * sin(nightClock * 1.15 + vLocalPos.x * 3.1 + vLocalPos.y * 4.0);
    if (biolumKind == 1) {
      // Spore-lantern mushroom cluster: luminous aquamarine-emerald gills & translucent rims.
      float gillMask = capTop * (0.28 + 0.72 * max(underside, rim * 0.85)) * (0.65 + 0.35 * vein);
      vec3 bioCol = mix(vec3(0.06, 0.84, 0.64), vec3(0.24, 1.00, 0.86), underside * 0.7 + rim * 0.3);
      radiance += bioCol * (nightWeight * gillMask * pulse * 0.62);
    } else if (biolumKind == 2) {
      // Amber shelf fungi: soft warm amber-emerald bioluminescent pore rim.
      float edgeMask = (0.25 + 0.75 * max(underside * 0.85, rim)) * (0.60 + 0.40 * vein);
      vec3 bioCol = mix(vec3(0.86, 0.54, 0.14), vec3(0.16, 0.82, 0.58), rim * 0.65);
      radiance += bioCol * (nightWeight * edgeMask * pulse * 0.34);
    } else if (biolumKind == 3) {
      // Amber nectar bell pod: subtle inner warm lantern translucency at night.
      float podMask = smoothstep(0.10, 0.65, vNormHeight) * (0.30 + 0.70 * rim);
      radiance += vec3(0.95, 0.56, 0.14) * (nightWeight * podMask * pulse * 0.32);
    }
  }
  if(honey>0.) {
    float rim=pow(1.-NoV,1.85);
    float forwardBell=pow(max(dot(view,-sun),0.),2.6);
    radiance+=vec3(1.28,.58,.065)*honey*(.38+1.15*rim+.75*forwardBell)*
              (skyIrradiance(up,up,sun)*1.25+sunCol*lit*(.45+max(-signedNoL,0.)));
    radiance+=vec3(.42,.18,.018)*honey*(.55+.45*rim);
  }
  if (iceScatter > 0.001) {
    // Realistic luminous glacier-cyan & frosty white optical thickness scatter.
    float wrapIce = max(0., (signedNoL + 0.56) / 1.56) - NoL;
    float backIce = pow(max(dot(view, -sun), 0.), 3.2) * (1.0 - NoL);
    float fresnelRim = pow(1.0 - NoV, 2.5);
    vec3 iceGlow = vec3(0.18, 0.46, 0.64) * (wrapIce * 0.52 + backIce * 0.78 + fresnelRim * 0.24);
    radiance += iceScatter * iceGlow * (sunCol * (0.35 + 0.65 * lit) + skyIrradiance(up, up, sun) * 0.88) * ao;
    // Luminous cool-cyan skylight bounce through overcast calved ice floes.
    radiance += iceScatter * vec3(0.16, 0.34, 0.46) * skyIrradiance(up, up, sun) * (0.65 + 0.35 * ao);
  }
  if (frostMask > 0.05 && localSpan < 0.08) {
    // Subtle crystalline frost micro-glints on snow-dusted basalt ledges.
    vec3 cell = floor(vLocalPos * 28.0);
    vec3 h3 = fract(sin(vec3(dot(cell, vec3(12.9898, 78.233, 37.719)),
                             dot(cell, vec3(39.346, 11.135, 83.155)),
                             dot(cell, vec3(73.156, 52.235, 9.151)))) * 43758.5453);
    vec3 crystalN = normalize(n + (h3 - 0.5) * 0.9);
    float glint = pow(max(dot(crystalN, halfway), 0.0), 420.0) * (1.0 - smoothstep(0.015, 0.08, localSpan));
    radiance += vec3(3.2, 3.6, 4.1) * frostMask * glint * NoL * lit * sunCol;
  }
  if (wlRim > 0.) {
    if (woodlandStyle == 7) {
      radiance += albedo * vFurPrt.rgb * sunCol * mix(0.25, 1.0, lit) * (0.85 * ao);
    } else {
      float rim = pow(1. - NoV, 2.6);
      radiance += albedo * wlRimTint * wlRim * rim * (skyIrradiance(up, up, sun) * .6 + sunCol * lit * .85) * ao;
    }
  }
  if (woodlandStyle > 0) {
    // Subtle cool silver-blue mist ONLY past 48m in open woodland (ZERO foreground wash!).
    float dWl = length(vRelative);
    float wlHaze = smoothstep(48., 280., dWl) * .36 * (1. - .6 * woodlandSeason.y);
    radiance = mix(radiance, skyIrradiance(up, up, sun) * vec3(.72, .88, 1.10), wlHaze);
  } else if (forestHabitat) {
    // Let physical canopyMist() drive monsoon volumetric depth without washing
    // midground outcrops and flora into flat milky green.
    vec3 dome = skyIrradiance(up,up,sun);
    float haze=(1.-exp(-length(vRelative)*.00034))*(.16+.16*rainWetness);
    radiance=mix(radiance,dome*vec3(.65,.78,.76),haze);
  } else if (highlandsHabitat) {
    // weatherResolve already applies physical 3D aerial perspective to every
    // Highlands prop; avoid double-haze washout so krummholz pines, crimson
    // cushion flora, dark basalt talus, and grazers stay razor-sharp.
    float distM = length(vRelative);
    float haze = (1. - exp(-distM * .00004)) * smoothstep(1100., 2800., distM);
    vec3 alpineAirCol = skyIrradiance(up, up, sun) * vec3(.78, .86, .96);
    radiance = mix(radiance, alpineAirCol, haze * 0.14);
  } else if (desertHabitat) {
    if (desertCrystal) {
      float rim = pow(1. - NoV, 2.6);
      vec3 glintCol = mix(vec3(.75, .95, .92), vec3(1.15, .74, .24), smoothstep(.02, .12, albedo.r - albedo.b));
      radiance += glintCol * rim * (.28 * sunUp * (.35 + .65 * lit));
    }
    vec3 dome = skyIrradiance(up, up, sun);
    float haze = (1. - exp(-length(vRelative) * .00024)) * .48 * sunUp;
    radiance = mix(radiance, mix(dome, vec3(.84, .69, .48), .58), haze);
  }
  storeMaterial(diffuseColor,n,roughness);
  if(debugCluster) radiance=.15+.8*fract(vec3(.618,.373,.787)*float(clusterId+1));
  color = vec4(radiance, (alphaMode == 2 && shadingModel != 3 && !glacialIce) ? alpha : 1.0);
  foregroundDepth = (alphaMode == 2 && !glacialIce && alpha < .01) ? 0. : gl_FragCoord.z;
}
)GLSL";

// Terrain-conforming ground detail + 3.5 mm sun shadow + contact AO pad.
inline constexpr char groundPadVertexSource[] = R"GLSL(#version 460 core
layout(location = 0) in vec3 inRel;     // position relative to anchor
layout(location = 1) in vec3 inNormal;  // world surface normal
layout(location = 2) in vec2 inLocalXZ; // metres in prop XZ tangent plane

uniform mat4 projection;
uniform vec3 anchorRel;
uniform vec3 forwardDir, rightDir, upDir;

out vec3 vRelative;
out vec3 vNormal;
out vec2 vLocalXZ;

void main() {
  vec3 rel = anchorRel + inRel;
  vRelative = rel;
  vNormal = normalize(inNormal);
  vLocalXZ = inLocalXZ;
  vec4 clip = projection * vec4(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir), 1.0);
  // Subtle reversed-Z depth bias clears coarse terrain triangles without lifting the pad off the soil.
  clip.z += 0.0025;
  gl_Position = clip;
}
)GLSL";

inline const std::string groundPadFragmentSource =
    std::string(R"GLSL(#version 460 core
in vec3 vRelative;
in vec3 vNormal;
in vec2 vLocalXZ;
out vec4 color;

uniform sampler2D rockAlbedo;
uniform sampler2D rockNormal;
uniform sampler2D rockRough;
uniform sampler2D litterAlbedo;
uniform sampler2D contactDepthMap;

uniform vec3 propUp;
uniform float propAltitude;
uniform float rainWetness;
uniform float padRadius;
uniform vec4 contactBoundsXZ; // (minX, minZ, invSizeX, invSizeZ)
uniform float contactHeightSpan;
uniform vec3 padBasisX, padBasisZ;
)GLSL") +
    pbrGLSL + skyProbeGLSL + shadowGLSL + farShadowGLSL + terrainLightGLSL +
    heroShadowGLSL +
    R"GLSL(
float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}
float vnoise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash21(i), hash21(i + vec2(1, 0)), f.x),
             mix(hash21(i + vec2(0, 1)), hash21(i + vec2(1, 1)), f.x), f.y);
}

float contactOcclusion(vec2 xz) {
  vec2 uv = (xz - contactBoundsXZ.xy) * contactBoundsXZ.zw;
  if (uv.x < -0.18 || uv.x > 1.18 || uv.y < -0.18 || uv.y > 1.18)
    return 1.0;
  // Two-ring kernel: tight core for tire/paw contact patches, wider ring for chassis belly AO.
  const vec2 ring[8] = vec2[](
    vec2( 1.0,  0.0), vec2(-1.0,  0.0), vec2( 0.0,  1.0), vec2( 0.0, -1.0),
    vec2( 0.7,  0.7), vec2(-0.7,  0.7), vec2( 0.7, -0.7), vec2(-0.7, -0.7));
  float tightOcc = 0.0, broadOcc = 0.0;
  float d0 = texture(contactDepthMap, uv).r;
  float h0 = d0 * contactHeightSpan;
  if (d0 < 0.995) {
    tightOcc += 1.0 - smoothstep(0.0, 0.14, h0);
    broadOcc += 1.0 - smoothstep(0.05, 0.85, h0);
  }
  vec2 tightStep = contactBoundsXZ.zw * 0.055;
  vec2 broadStep = contactBoundsXZ.zw * 0.24;
  for (int i = 0; i < 8; ++i) {
    float dt = texture(contactDepthMap, uv + ring[i] * tightStep).r;
    if (dt < 0.995)
      tightOcc += 1.0 - smoothstep(0.0, 0.16, dt * contactHeightSpan);
    float db = texture(contactDepthMap, uv + ring[i] * broadStep).r;
    if (db < 0.995)
      broadOcc += 1.0 - smoothstep(0.04, 0.95, db * contactHeightSpan);
  }
  tightOcc /= 9.0;
  broadOcc /= 9.0;
  float occ = 1.0 - clamp(tightOcc * 0.48 + broadOcc * 0.22, 0.0, 0.56);
  return occ;
}

void main() {
  float dist = length(vLocalXZ);
  float nMacro = vnoise(vLocalXZ * 0.45) * 0.6 + vnoise(vLocalXZ * 1.15) * 0.4;
  float radial = 1.0 - smoothstep(padRadius * 0.38, padRadius * 0.94, dist + (nMacro - 0.5) * padRadius * 0.24);
  if (radial <= 0.002) discard;

  // Dual-scale scanned rock/gravel + litter ground detail blended into warm Brackwater silt.
  vec2 uvFine = vLocalXZ * 0.62;
  vec2 uvCoarse = vLocalXZ * 0.19 + vec2(0.37, 0.71);
  vec3 rAlbA = texture(rockAlbedo, uvFine).rgb;
  vec3 rAlbB = texture(rockAlbedo, uvCoarse).rgb;
  vec3 lAlb = texture(litterAlbedo, uvFine * 0.75).rgb;
  float gritMask = smoothstep(0.28, 0.72, nMacro);
  // Warm highland ochre-silt base matched to Brackwater floodplain tone, enriched with real stone grit.
  vec3 baseSilt = vec3(0.165, 0.095, 0.058);
  vec3 stoneTone = mix(rAlbA, rAlbB, 0.45) * vec3(1.15, 0.92, 0.76);
  vec3 litterTone = lAlb * vec3(0.95, 0.82, 0.68);
  vec3 albedo = mix(baseSilt * (0.78 + 0.55 * dot(stoneTone, vec3(0.33))),
                    mix(stoneTone, litterTone, 0.35), 0.52 * gritMask);

  float rough = clamp(mix(0.86, texture(rockRough, uvFine).r, 0.65), 0.48, 0.96);
  vec3 tnA = texture(rockNormal, uvFine).xyz * 2.0 - 1.0;
  vec3 tnB = texture(rockNormal, uvCoarse).xyz * 2.0 - 1.0;
  vec3 tn = normalize(vec3((tnA.xy * 0.75 + tnB.xy * 0.45) * (0.55 + 0.45 * gritMask), 1.0));

  vec3 flatN = normalize(vNormal);
  vec3 t = normalize(padBasisX - flatN * dot(flatN, padBasisX));
  vec3 b = normalize(cross(flatN, t));
  vec3 n = normalize(t * tn.x + b * tn.y + flatN * tn.z);

  albedo *= mix(1.0, 0.68, rainWetness);
  rough = mix(rough, min(rough, 0.30), 0.75 * rainWetness);

  vec3 up = normalize(propUp);
  vec3 view = normalize(-vRelative);
  vec3 halfway = normalize(view + sun);
  float NoL = max(dot(n, sun), 0.0);
  float NoV = clamp(dot(n, view), 1e-4, 1.0);
  float NoH = max(dot(n, halfway), 0.0);
  float VoH = max(dot(view, halfway), 0.0);
  float a = max(rough * rough, 0.01);

  vec3 f0 = vec3(0.04);
  vec3 F = fresnelSchlick(f0, VoH);
  vec3 direct = (albedo * (1.0 - F) + F * PI * distributionGGX(NoH, a) * visibilityGGX(NoV, NoL, a)) * NoL;

  float csmLit = terrainShadow(vRelative, flatN, up, propAltitude);
  float heroLit = mix(0.16, 1.0, sampleHeroShadow(vRelative, flatN, sun));
  float contactAO = contactOcclusion(vLocalXZ);
  // Keep cast sun shadow matched to terrain sky-lit shadow tone; tighten AO at contact seam.
  float lit = min(csmLit, heroLit) * mix(0.62, 1.0, contactAO);

  vec3 sunCol = sunColorAt(up, propAltitude);
  vec3 ambient = surfaceAmbient(albedo, f0, rough, n, view, up, mix(0.60, 1.0, contactAO));
  ambient += albedo * skyIrradiance(up, up, sun) * (0.32 * contactAO);
  vec3 radiance = direct * sunCol * lit + ambient +
                  headlampSurface(vRelative, n, view, albedo, rough, f0);
  color = vec4(radiance, radial);
}
)GLSL";

struct PropEnvironment {
  std::array<float, 4> frontWave{0.f, 0.f, 0.f, 0.f};
  std::array<float, 4> crossWave{0.f, 0.f, 0.f, 0.f};
  std::array<float, 4> windClock{0.f, 0.f, 0.f, 0.f}; // w > 0.5 when CanopyWind active
  GLuint wakeTex = 0;
  V3 wakeEast{1, 0, 0}, wakeNorth{0, 0, 1};
  std::array<float, 2> wakeEye{0.f, 0.f};
  float brushPhase = 0.f;
  bool hasWake = false;
};

struct PropInstance {
  std::shared_ptr<pbr_asset::GpuAsset> asset;
  V3 dir{0, 1, 0};        // Unit radial direction on the 600 km sphere
  double altitude = 0.0;  // Metres above sea radius
  V3 surfaceUp{0, 1, 0};  // Local up (planet radial or terrain slope normal)
  float yaw = 0.f;        // Radians around surfaceUp
  float scale = 1.f;
  int faunaPose = 0;
  float reefTissue = 0.f;
  bool nectarBell = false;
  int biolumKind = 0;      // 1=spore-lantern fungi, 2=shelf fungi, 3=nectar bell pod
  bool waxyLeaves = false; // Cuticle gloss on green blades
  bool mossyProp = false;  // Damp matte moss on wood and stone
  bool iridescentCarapace = false; // Structural thin-film sheen on jungle beetle chitin
  bool glacialIce = false; // Sapphire-cyan glacial serac ice with clear-ice SSS
  bool frostBasalt = false; // Dark volcanic basalt with cooked frost mask
  bool alpineFlora = false; // High-altitude cushion shrubs, krummholz, sedge, moss
  bool highlandsFauna = false; // Woolly alpine wildlife that receives Neural PRT fur scatter
  float maxDrawDistance = 0.f; // Optional override for long-sightline alpine landmarks
  bool desertSandBank = false; // Windward golden sand banking on desert rock/roots
  bool desertCrystal = false;  // Crystalline salt/fulgurite glint in desert sunlight
  bool desertStrata = false;   // Erg bedding and caprock on desert rock forms
  float wetLine = -1e9f, dampness = 0.f;
  float grade = 0.f;
  std::array<float, 4> shoreTint{1.f, 1.f, 1.f, 0.f};
  // Emission tint (rgb) and how far the glow hides the lit albedo (w).
  std::array<float, 4> reefGlow{1.f, 1.f, 1.f, 0.f};
  // Soft subsurface glow through thin tissue: colour and strength.
  std::array<float, 4> reefAura{0.f, 0.f, 0.f, 0.f};
  // Cooked marine specimens: diffuse absorption matched to the host rock (rgb)
  // and floodlight scattering through thin swimming tissue (w).
  std::array<float, 4> specimenTint{1.f, 1.f, 1.f, 0.f};
  GLuint schoolBuffer = 0;
  GLsizei schoolCount = 0;
  GLuint marineSkinBuffer = 0;
  int marineBoneStride = 0;
  int marineGlowKind = 0;
  int specimenLod = -1; // Marine batches already partitioned by per-individual distance.
  uint32_t meshLod(float distance, bool forceFirst) const {
    if (specimenLod >= 0) return uint32_t(specimenLod);
    return forceFirst ? 0 : asset->chooseLod(distance, scale);
  }
  float schoolRadius = 0.f;
  void drawSubmesh(const pbr_asset::Submesh &mesh) const {
    auto offset = reinterpret_cast<const void *>(size_t(mesh.firstIndex) * sizeof(uint32_t));
    if (marineSkinBuffer && marineBoneStride > 0)
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 15, marineSkinBuffer);
    if (schoolBuffer) {
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 14, schoolBuffer);
      glDrawElementsInstanced(GL_TRIANGLES, GLsizei(mesh.indexCount), GL_UNSIGNED_INT, offset, schoolCount);
    } else {
      glDrawElements(GL_TRIANGLES, GLsizei(mesh.indexCount), GL_UNSIGNED_INT, offset);
    }
  }
  bool dressGround = false;   // Build scanned gravel/shadow pad + scattered 3D rocks
  bool masonry = false;
  bool organicDetail = false; // World-space triplanar bark/wood/moss/leaf detail + translucency
  bool windSway = false;      // Live planetary wind sway + canopy flutter
  float windPhase = 0.f;      // Deterministic per-instance gust phase offset
  int windMode = 0;           // 0=grounded foliage, 1=bark attachment, 2=hanging bell, 3=liana
  float windFlex = 1.f;       // Per-species stiffness multiplier
  bool reactiveUnderstory = false; // Coupled to live BrushWake (player/runner/bike/fauna)
  Axis hostRoot{};            // Host trunk root for bark-matched storm-wind sway
  float hostHeight = 0.f;     // Host trunk height in metres (0 = unattached)
  float attachHeight = 0.f;   // Attachment height above host root in metres
  int woodlandStyle = 0;
  float woodlandReach = 0.f;
  std::array<float, 4> woodlandSeason{};
  int weatherKind = -1;
  std::vector<Matrix> partOverrides;
  std::vector<Matrix> boneMatrices;
  std::shared_ptr<const std::vector<Matrix>> sharedBoneMatrices;
  const std::vector<Matrix> &palette() const { return sharedBoneMatrices ? *sharedBoneMatrices : boneMatrices; }
  uint32_t hideBodyRegionMask = 0;
  bool hideHeadInMainPass = false, hideInMainPass = false;
  float charWetness = 0.f, charSnow = 0.f;
  bool castsShadow = true; // Translucent kelp curtains leave the bed lit.
  bool excavated = false;
  bool hasGroundAnchor = false;
  bool settleOnEdit = false;
  bool alignSlope = true;
  double baseGroundAltitude = 0.0;
  double groundOffset = 0.0;
  V3 baseSurfaceUp{0, 1, 0};
  bool useCustomTransform = false, parkedVehicle = false;
  bool dynamicForeground() const { return !palette().empty() || (useCustomTransform && !parkedVehicle); }
  Axis customAnchorD{};
  V3 customRight{1, 0, 0}, customUp{0, 1, 0}, customForward{0, 0, 1};

  Axis anchorD() const {
    if (useCustomTransform)
      return customAnchorD;
    return axis(dir) * (double(radius) + altitude);
  }

  void basis(V3 &bx, V3 &by, V3 &bz) const {
    if (useCustomTransform) {
      bx = customRight;
      by = customUp;
      bz = customForward;
      return;
    }
    by = unit(surfaceUp);
    V3 ref = std::abs(by.z) < 0.99f ? V3{0, 0, 1} : V3{1, 0, 0};
    V3 east = unit(cross(ref, by));
    V3 north = cross(by, east);
    float c = std::cos(yaw), s = std::sin(yaw);
    bx = east * c + north * s;
    bz = cross(bx, by);
  }

  V3 boundsCenterRel(V3 anchorRel) const {
    V3 c = asset->pkg.center;
    if (useCustomTransform)
      return anchorRel + (customRight * c.x + customUp * c.y + customForward * c.z) * scale;
    return anchorRel + surfaceUp * (c.y * scale);
  }

  Matrix instanceRelMatrix(const RenderFrame &frame, V3 &outAnchorRel) const {
    outAnchorRel = (anchorD() - frame.eyeD).render();
    V3 bx, by, bz;
    basis(bx, by, bz);
    return {{{bx.x * scale, bx.y * scale, bx.z * scale, 0,
              by.x * scale, by.y * scale, by.z * scale, 0,
              bz.x * scale, bz.y * scale, bz.z * scale, 0,
              outAnchorRel.x, outAnchorRel.y, outAnchorRel.z, 1}}};
  }
};

class PropRenderer {
  static void setSkinning(Program &shader, const PropInstance &inst, bool mainPass) {
    const auto &pkg = inst.asset->pkg;
    uint32_t regions = inst.hideBodyRegionMask;
    if (mainPass && inst.hideHeadInMainPass)
      regions |= pbr_asset::RegionHead | pbr_asset::RegionNeck;
    glUniform1ui(shader.loc("hideBodyRegionMask"), pkg.bodyRegions.empty() ? 0 : regions);
    bool marineSkinned = inst.marineSkinBuffer != 0 && inst.marineBoneStride > 0 && pkg.hasSkinning();
    shader.set("marineBoneStride", marineSkinned ? inst.marineBoneStride : 0);
    if (mainPass)
      shader.set("marineGlowKind", inst.marineGlowKind);
    const auto &palette = inst.palette();
    bool active = !marineSkinned && pkg.hasSkinning() && palette.size() == pkg.bones.size();
    shader.set("useSkinning", int(active));
    if (!active) return;
    glUniformMatrix4fv(shader.loc("boneMatrices[0]"), GLsizei(palette.size()),
                       GL_FALSE, palette.front().e.data());
    if (mainPass) {
      shader.set("hideHeadMask", int(inst.hideHeadInMainPass));
      if (inst.hideHeadInMainPass) {
        std::array<uint32_t, 3> mask{};
        for (size_t i = 0; i < pkg.bones.size(); ++i)
          if (pkg.bones[i].flags & pbr_asset::kBoneFlagHeadMask)
            mask[i / 32] |= 1u << (i % 32);
        glUniform1ui(shader.loc("headBoneMaskLo"), mask[0]);
        glUniform1ui(shader.loc("headBoneMaskHi"), mask[1]);
        glUniform1ui(shader.loc("headBoneMaskHi2"), mask[2]);
      }
    }
  }

  struct ContactMap {
    GLuint depthTex = 0;
    float minX = -1, minZ = -1, invSizeX = 0.5f, invSizeZ = 0.5f, heightSpan = 1.f;
  };

  struct PadVertex {
    V3 rel;
    V3 normal;
    float lx, lz;
  };

  struct GroundPad {
    GLuint vao = 0, vbo = 0, ebo = 0;
    GLsizei indexCount = 0;
    float padRadius = 11.f;
    V3 bx{1, 0, 0}, bz{0, 0, 1};
    // Scattered angular 3D pebbles/cobbles around the pad.
    GLuint rockVao = 0, rockVbo = 0, rockEbo = 0;
    GLsizei rockIndexCount = 0;
  };

  static constexpr int kHeroShadowSize = 2048;
  static constexpr int kContactSize = 256;

  std::unique_ptr<Program> program;
  std::unique_ptr<Program> caster;
  std::unique_ptr<Program> groundProg;
  GLuint whiteTex = 0, flatNormalTex = 0, blackTex = 0;
  GLuint groundRockAlbedo = 0, groundRockNormal = 0, groundRockRough = 0, groundLitterAlbedo = 0;
  GLuint willowPack = 0, woodPack = 0, leafPack = 0;
  GLuint mossAlbedoTex = 0, mossNormalTex = 0;
  bool hasOrganicPacks = false;
  GLuint heroShadowTex = 0, heroShadowFbo = 0;
  GLuint contactFbo = 0;

  Matrix heroLightVP{};
  float heroShadowTexel = 0.f;

  std::map<std::string, std::shared_ptr<pbr_asset::GpuAsset>> cache;
  const bool clustered = hiz::flag("OUTCROP_CLUSTER_DAG");
  const bool clusterReference = hiz::flag("OUTCROP_CLUSTER_REFERENCE");
  const bool clusterDebug = hiz::flag("OUTCROP_C6_DEBUG");
  bool visbufEnabled = hiz::flag("OUTCROP_VISBUF");
  std::unique_ptr<visbuf::Renderer> visbuf;
  std::unique_ptr<Program> selectClusters;
  using ClusterParts = std::map<uint32_t, std::unique_ptr<cluster::GpuDag>>;
  std::map<std::weak_ptr<pbr_asset::GpuAsset>, ClusterParts,
           std::owner_less<std::weak_ptr<pbr_asset::GpuAsset>>>
      clusterMeshes;

  cluster::GpuDag &clusterMesh(const PropInstance &inst, uint32_t submesh) {
    auto &stored = clusterMeshes[inst.asset][submesh];
    if (!stored) {
      const auto &pkg = inst.asset->pkg;
      const auto &sm = pkg.submeshes[submesh];
      std::vector<V3> positions;
      positions.reserve(pkg.vertices.size());
      for (const auto &v : pkg.vertices)
        positions.push_back(v.pos);
      const auto *indices = pkg.indices.data() + sm.firstIndex;
      cluster::Dag dag;
#ifdef CROWN_BRICK_DIR
      auto key = cluster::signature(positions, indices, sm.indexCount);
      dag = cluster::readDag(
          cluster::pagePath(
              fs::path(CROWN_BRICK_DIR).parent_path() / "cluster-pages", key),
          key, positions.size());
#endif
      if (dag.nodes.empty())
        dag = cluster::cook(positions, indices, sm.indexCount);
      if (std::getenv("OUTCROP_BIOSPHERE_PROFILE")) {
        size_t bytes = dag.groups.size() * sizeof(cluster::Group) +
                       dag.nodes.size() * (sizeof(cluster::Node) + 20) +
                       dag.indices.size() * 4;
        std::fprintf(stderr,
                     "cluster DAG material %u, %zu nodes, %zu GPU bytes\n",
                     submesh, dag.nodes.size(), bytes);
      }
      stored = std::make_unique<cluster::GpuDag>(dag);
    }
    return *stored;
  }
  std::map<const pbr_asset::GpuAsset *, ContactMap> contactMaps;
  std::deque<PropInstance> reef, specimens;
  std::deque<PropInstance> habitat; // Streamed ecology, independent of persistent controller handles.
  std::deque<PropInstance> highlands; // Cooked alpine basalt, glacier seracs, flora & fauna.
  std::deque<PropInstance> desert;  // Streamed desert erg/evaporite/canyon specimens.
  std::deque<PropInstance> shore;   // Streamed estuary and intertidal specimens.
  std::deque<PropInstance> wildlife; // Stage 3 live biome-native wildlife instances.
  std::deque<PropInstance> instances; // Live vehicle controllers hold references across equipment changes.
  std::vector<std::unique_ptr<GroundPad>> pads;

  static GLuint make1x1(uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    GLuint id = 0;
    glGenTextures(1, &id);
    glBindTexture(GL_TEXTURE_2D, id);
    uint8_t px[4] = {r, g, b, a};
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, px);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    return id;
  }

  static GLuint loadFileTexture(const std::filesystem::path &path, bool srgb, GLuint fallback) {
    if (!std::filesystem::exists(path))
      return fallback;
    png_image img{};
    img.version = PNG_IMAGE_VERSION;
    if (!png_image_begin_read_from_file(&img, path.string().c_str()))
      return fallback;
    img.format = PNG_FORMAT_RGBA;
    std::vector<uint8_t> pixels(PNG_IMAGE_SIZE(img));
    if (!png_image_finish_read(&img, nullptr, pixels.data(), 0, nullptr)) {
      png_image_free(&img);
      return fallback;
    }
    GLuint id = 0;
    glGenTextures(1, &id);
    glBindTexture(GL_TEXTURE_2D, id);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, srgb ? GL_SRGB8_ALPHA8 : GL_RGBA8,
                 GLsizei(img.width), GLsizei(img.height), 0, GL_RGBA, GL_UNSIGNED_BYTE,
                 pixels.data());
    png_image_free(&img);
    glGenerateMipmap(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    if (GLEW_EXT_texture_filter_anisotropic) {
      float maxAniso = 1.f;
      glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT, &maxAniso);
      glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY_EXT, std::min(8.f, maxAniso));
    }
    return id;
  }

  void ensureShaders() {
    if (program)
      return;
    program = std::make_unique<Program>(propVertexSource.c_str(), propFragmentSource.c_str());
    caster = std::make_unique<Program>(propCasterVertexSource.c_str(), propCasterFragmentSource.c_str());
    groundProg = std::make_unique<Program>(groundPadVertexSource, groundPadFragmentSource.c_str());

    whiteTex = make1x1(255, 255, 255, 255);
    flatNormalTex = make1x1(128, 128, 255, 255);
    blackTex = make1x1(0, 0, 0, 255);

    std::filesystem::path dataDir(WORLD_DATA_DIR);
    groundRockAlbedo = loadFileTexture(dataDir / "rock_face_03/albedo.png", true, whiteTex);
    groundRockNormal = loadFileTexture(dataDir / "rock_face_03/normal.png", false, flatNormalTex);
    groundRockRough = loadFileTexture(dataDir / "rock_face_03/roughness.png", false, whiteTex);
    groundLitterAlbedo = loadFileTexture(dataDir / "forest_litter/albedo.png", true, whiteTex);
    willowPack = material_texture::pack(dataDir / "buttress/willow.ktx");
    woodPack = material_texture::pack(dataDir / "buttress/wood.ktx");
    leafPack = material_texture::pack(dataDir / "rosette_leaves/rosette.ktx");
    mossAlbedoTex = loadFileTexture(dataDir / "root_vault_bank/moss.png", true, whiteTex);
    mossNormalTex = loadFileTexture(dataDir / "root_vault_bank/moss_normal.png", false, flatNormalTex);
    hasOrganicPacks = (willowPack != 0 && woodPack != 0 && leafPack != 0);

    // Tight 2048^2 hero shadow map.
    glGenTextures(1, &heroShadowTex);
    glBindTexture(GL_TEXTURE_2D, heroShadowTex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT32F, kHeroShadowSize, kHeroShadowSize);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);

    GLint prevFbo = 0;
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prevFbo);
    glGenFramebuffers(1, &heroShadowFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, heroShadowFbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, heroShadowTex, 0);
    glDrawBuffer(GL_NONE);
    glReadBuffer(GL_NONE);
    glGenFramebuffers(1, &contactFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, GLuint(prevFbo));

    program->use();
    glUniform1i(program->loc("albedoMap"), 0);
    glUniform1i(program->loc("normalMap"), 1);
    glUniform1i(program->loc("ormMap"), 2);
    glUniform1i(program->loc("emissiveMap"), 3);
    glUniform1i(program->loc("heroShadowMap"), 9);
    glUniform1i(program->loc("propWakeMap"), 10);
    glUniform1i(program->loc("willowPack"), 11);
    glUniform1i(program->loc("woodPack"), 12);
    glUniform1i(program->loc("mossAlbedo"), 13);
    glUniform1i(program->loc("mossNormal"), 14);
    glUniform1i(program->loc("leafPack"), 15);

    caster->use();
    glUniform1i(caster->loc("albedoMap"), 0);
    glUniform1i(caster->loc("propWakeMap"), 10);

    groundProg->use();
    glUniform1i(groundProg->loc("rockAlbedo"), 0);
    glUniform1i(groundProg->loc("rockNormal"), 1);
    glUniform1i(groundProg->loc("rockRough"), 2);
    glUniform1i(groundProg->loc("litterAlbedo"), 3);
    glUniform1i(groundProg->loc("heroShadowMap"), 9);
    glUniform1i(groundProg->loc("contactDepthMap"), 10);
  }

  void bindPropEnvironment(Program &shader, const PropEnvironment *env) const {
    if (env) {
      glUniform4fv(shader.loc("propFrontWave"), 1, env->frontWave.data());
      glUniform4fv(shader.loc("propCrossWave"), 1, env->crossWave.data());
      glUniform4fv(shader.loc("propWindClock"), 1, env->windClock.data());
      shader.set("hasPropWake", int(env->hasWake && env->wakeTex != 0));
      shader.set("propWakeEast", env->wakeEast);
      shader.set("propWakeNorth", env->wakeNorth);
      shader.set("propWakeEye", env->wakeEye[0], env->wakeEye[1]);
      shader.set("propBrushPhase", env->brushPhase);
      glActiveTexture(GL_TEXTURE10);
      glBindTexture(GL_TEXTURE_2D, env->hasWake && env->wakeTex ? env->wakeTex : blackTex);
    } else {
      constexpr float zero[4]{0.f, 0.f, 0.f, 0.f};
      glUniform4fv(shader.loc("propFrontWave"), 1, zero);
      glUniform4fv(shader.loc("propCrossWave"), 1, zero);
      glUniform4fv(shader.loc("propWindClock"), 1, zero);
      shader.set("hasPropWake", 0);
      shader.set("propWakeEast", V3{1, 0, 0});
      shader.set("propWakeNorth", V3{0, 0, 1});
      shader.set("propWakeEye", 0.f, 0.f);
      shader.set("propBrushPhase", 0.f);
      glActiveTexture(GL_TEXTURE10);
      glBindTexture(GL_TEXTURE_2D, blackTex);
    }
  }

  static void bindPropMotion(Program &shader, const PropInstance &inst,
                             const RenderFrame &frame, float wind,
                             V3 anchorRel) {
    const auto &pkg = inst.asset->pkg;
    shader.set("windStrength", inst.windSway ? wind * inst.windFlex : 0.f);
    shader.set("windPhase", inst.windPhase);
    shader.set("windMode", inst.windMode);
    shader.set("propMinY", pkg.boundsLow.y);
    shader.set("propHeight", inst.faunaPose
                                 ? pkg.boundsHigh.y - pkg.boundsLow.y
                                 : std::max(0.5f, pkg.boundsHigh.y - pkg.boundsLow.y));
    shader.set("propRadius", std::max(0.5f, pkg.radius));
    shader.set("propMinZ", pkg.boundsLow.z);
    shader.set("propMaxZ", pkg.boundsHigh.z);
    shader.set("propScaleV", inst.scale);
    shader.set("propUpV", inst.dir);
    shader.set("propFootRelV", anchorRel);
    shader.set("propHostRootRel",
               inst.hostHeight > 0.f ? (inst.hostRoot - frame.eyeD).render() : anchorRel);
    shader.set("propHostHeight", inst.hostHeight);
    shader.set("propAttachHeight", inst.attachHeight);
    shader.set("reactiveUnderstory", int(inst.reactiveUnderstory));
  }

  // Bake an underside height map once per asset for exact tire/paw contact AO.
  const ContactMap &ensureContactMap(const pbr_asset::GpuAsset *asset) {
    auto it = contactMaps.find(asset);
    if (it != contactMaps.end())
      return it->second;

    ContactMap cm;
    const auto &pkg = asset->pkg;
    float padX = std::max(0.15f, (pkg.boundsHigh.x - pkg.boundsLow.x) * 0.12f);
    float padZ = std::max(0.15f, (pkg.boundsHigh.z - pkg.boundsLow.z) * 0.12f);
    cm.minX = pkg.boundsLow.x - padX;
    cm.minZ = pkg.boundsLow.z - padZ;
    float sizeX = std::max(0.2f, (pkg.boundsHigh.x - pkg.boundsLow.x) + 2.f * padX);
    float sizeZ = std::max(0.2f, (pkg.boundsHigh.z - pkg.boundsLow.z) + 2.f * padZ);
    cm.invSizeX = 1.f / sizeX;
    cm.invSizeZ = 1.f / sizeZ;
    cm.heightSpan = std::max(0.5f, pkg.boundsHigh.y - pkg.boundsLow.y + 0.25f);

    glGenTextures(1, &cm.depthTex);
    glBindTexture(GL_TEXTURE_2D, cm.depthTex);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT32F, kContactSize, kContactSize);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    float border[4] = {1.f, 1.f, 1.f, 1.f};
    glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, border);

    GLint prevFbo = 0, vp[4]{}, depthFunc = GL_LESS, origin = GL_LOWER_LEFT, depthMode = GL_ZERO_TO_ONE;
    GLdouble clearD = 1.0;
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prevFbo);
    glGetIntegerv(GL_VIEWPORT, vp);
    glGetIntegerv(GL_DEPTH_FUNC, &depthFunc);
    glGetIntegerv(GL_CLIP_ORIGIN, &origin);
    glGetIntegerv(GL_CLIP_DEPTH_MODE, &depthMode);
    glGetDoublev(GL_DEPTH_CLEAR_VALUE, &clearD);

    glBindFramebuffer(GL_FRAMEBUFFER, contactFbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, cm.depthTex, 0);
    glDrawBuffer(GL_NONE);
    glReadBuffer(GL_NONE);
    glViewport(0, 0, kContactSize, kContactSize);
    glClipControl(GL_LOWER_LEFT, GL_ZERO_TO_ONE);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);
    glDisable(GL_CULL_FACE);
    glDisable(GL_BLEND);
    glClearDepth(1.0);
    glClear(GL_DEPTH_BUFFER_BIT);

    // Ortho projection mapping x in [minX, minX+sizeX] -> [-1,1],
    // z in [minZ, minZ+sizeZ] -> [-1,1], y in [boundsLow.y, boundsLow.y+span] -> [0,1].
    float sx = 2.f / sizeX, sz = 2.f / sizeZ, sy = 1.f / cm.heightSpan;
    float tx = -1.f - cm.minX * sx;
    float tz = -1.f - cm.minZ * sz;
    float ty = -pkg.boundsLow.y * sy;
    Matrix ortho{{{sx, 0, 0, 0,
                   0, 0, sy, 0,
                   0, sz, 0, 0,
                   tx, tz, ty, 1}}};

    caster->use();
    bindPropEnvironment(*caster, nullptr);
    caster->set("specimenBatch",0);
    glUniform1ui(caster->loc("hideBodyRegionMask"), 0);
    caster->set("useSkinning", 0); // Contact map captures the bind pose.
    caster->set("marineBoneStride", 0);
    caster->set("lightVP", ortho);
    caster->set("faunaPose", 0);
    caster->set("windStrength", 0.f);
    caster->set("windTime", 0.f);
    caster->set("windPhase", 0.f);
    caster->set("windMode", 0);
    caster->set("propMinY", pkg.boundsLow.y);
    caster->set("propHeight", std::max(0.5f, pkg.boundsHigh.y - pkg.boundsLow.y));
    caster->set("propRadius", std::max(0.5f, pkg.radius));
    caster->set("propMinZ", pkg.boundsLow.z);
    caster->set("propMaxZ", pkg.boundsHigh.z);
    caster->set("propScaleV", 1.f);
    caster->set("propUpV", V3{0, 1, 0});
    caster->set("propFootRelV", V3{0, 0, 0});
    caster->set("propHostRootRel", V3{0, 0, 0});
    caster->set("propHostHeight", 0.f);
    caster->set("propAttachHeight", 0.f);
    caster->set("reactiveUnderstory", 0);
    auto partMats = pkg.evaluateParts();
    glBindVertexArray(asset->vaoId());
    if (!pkg.lods.empty()) {
      const auto &lr = pkg.lods[0];
      for (uint32_t s = 0; s < lr.submeshCount; ++s) {
        const auto &sm = pkg.submeshes[lr.firstSubmesh + s];
        const auto &mat = pkg.materials[sm.materialIndex];
        if (mat.alphaMode == pbr_asset::AlphaMode::Blend && mat.shadingModel != pbr_asset::ShadingModel::Hair)
          continue;
        caster->set("modelRel", partMats[sm.partIndex]);
        caster->set("shadingModel", int(mat.shadingModel));
        caster->set("alphaMode", int(mat.alphaMode));
        caster->set("baseAlpha", mat.baseColor[3]);
        caster->set("alphaCutoff", mat.alphaCutoff);
        if (mat.alphaMode != pbr_asset::AlphaMode::Opaque) {
          glActiveTexture(GL_TEXTURE0);
          glBindTexture(GL_TEXTURE_2D, asset->textureId(mat.albedoTex, whiteTex));
        }
        glDrawElements(GL_TRIANGLES, GLsizei(sm.indexCount), GL_UNSIGNED_INT,
                       reinterpret_cast<void *>(size_t(sm.firstIndex) * sizeof(uint32_t)));
      }
    }
    glBindVertexArray(0);

    glBindFramebuffer(GL_FRAMEBUFFER, GLuint(prevFbo));
    glViewport(vp[0], vp[1], vp[2], vp[3]);
    glClipControl(GLenum(origin), GLenum(depthMode));
    glDepthFunc(GLenum(depthFunc));
    glClearDepth(clearD);

    auto [ins, _] = contactMaps.emplace(asset, cm);
    return ins->second;
  }

  // Build terrain-conforming ground gravel/shadow pad + scattered 3D cobbles around a prop.
  template <class FloorFn>
  std::unique_ptr<GroundPad> buildGroundPad(const PropInstance &inst, FloorFn &&floorAt) {
    auto pad = std::make_unique<GroundPad>();
    V3 bx, by, bz;
    inst.basis(bx, by, bz);
    pad->bx = bx;
    pad->bz = bz;
    V3 up = unit(inst.dir);
    // Tangent vectors strictly orthogonal to planet radial `up` for terrain sampling.
    V3 tx = unit(bx - up * dot(bx, up));
    V3 tz = unit(cross(tx, up));
    pad->padRadius = std::clamp(inst.asset->pkg.radius * inst.scale * 1.85f, 10.5f, 22.0f);

    const int N = 48;
    Axis anchor = inst.anchorD();
    std::vector<PadVertex> verts;
    verts.reserve((N + 1) * (N + 1));

    auto samplePoint = [&](float lx, float lz) -> V3 {
      Axis d = normalized(axis(up) + axis(tx) * (double(lx) / double(radius)) +
                          axis(tz) * (double(lz) / double(radius)));
      double h = double(floorAt(d.render())) + 0.003;
      Axis p = d * (double(radius) + h);
      return (p - anchor).render();
    };

    float step = (2.f * pad->padRadius) / float(N);
    for (int j = 0; j <= N; ++j) {
      float lz = -pad->padRadius + j * step;
      for (int i = 0; i <= N; ++i) {
        float lx = -pad->padRadius + i * step;
        V3 p = samplePoint(lx, lz);
        V3 px0 = samplePoint(lx - 0.35f, lz);
        V3 px1 = samplePoint(lx + 0.35f, lz);
        V3 pz0 = samplePoint(lx, lz - 0.35f);
        V3 pz1 = samplePoint(lx, lz + 0.35f);
        V3 n = unit(cross(pz1 - pz0, px1 - px0));
        if (dot(n, up) < 0.f) n = n * -1.f;
        verts.push_back({p, n, lx, lz});
      }
    }
    std::vector<uint32_t> inds;
    inds.reserve(N * N * 6);
    for (int j = 0; j < N; ++j) {
      for (int i = 0; i < N; ++i) {
        uint32_t a = uint32_t(j * (N + 1) + i);
        uint32_t b = a + 1;
        uint32_t c = a + uint32_t(N + 1);
        uint32_t d = c + 1;
        inds.insert(inds.end(), {a, c, b, b, c, d});
      }
    }
    pad->indexCount = GLsizei(inds.size());

    glGenVertexArrays(1, &pad->vao);
    glBindVertexArray(pad->vao);
    glGenBuffers(1, &pad->vbo);
    glBindBuffer(GL_ARRAY_BUFFER, pad->vbo);
    glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(verts.size() * sizeof(PadVertex)),
                 verts.data(), GL_STATIC_DRAW);
    glGenBuffers(1, &pad->ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, pad->ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, GLsizeiptr(inds.size() * sizeof(uint32_t)),
                 inds.data(), GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(PadVertex),
                          reinterpret_cast<void *>(offsetof(PadVertex, rel)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(PadVertex),
                          reinterpret_cast<void *>(offsetof(PadVertex, normal)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, sizeof(PadVertex),
                          reinterpret_cast<void *>(offsetof(PadVertex, lx)));
    glBindVertexArray(0);

    // Scatter 30 natural angular rocks & pebbles around the inspection pad.
    if (inst.dressGround) {
      std::vector<pbr_asset::PbrVertex> rVerts;
      std::vector<uint32_t> rInds;
      uint32_t seed = 0x51a7c3u ^ planet::world.detailSeed;
      if (!seed) seed = 1;
      auto nextF = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return float(seed & 0xFFFFFFu) / float(0x1000000u);
      };
      float innerClear = std::min(pad->padRadius * 0.45f,
                                  std::max(1.65f, inst.asset->pkg.radius * inst.scale * 0.55f));
      int rockCount = 30;
      for (int rk = 0; rk < rockCount; ++rk) {
        float t = float(rk) / float(rockCount);
        float angle = t * 2.f * pi + (nextF() - 0.5f) * 0.25f;
        float dist = innerClear + std::pow(nextF(), 0.72f) * (pad->padRadius * 0.78f - innerClear);
        float lx = std::cos(angle) * dist;
        float lz = std::sin(angle) * dist;
        V3 groundP = samplePoint(lx, lz);
        // Smaller pebbles closer in, larger cobbles/stones further out.
        float sizeBias = std::clamp((dist - innerClear) / 5.5f, 0.f, 1.f);
        float rx = (0.07f + nextF() * (0.14f + 0.28f * sizeBias));
        float ry = rx * (0.42f + 0.38f * nextF());
        float rz = rx * (0.68f + 0.55f * nextF());
        float rot = nextF() * 2.f * pi;
        float cr = std::cos(rot), sr = std::sin(rot);
        // Embed 28% into soil so every stone sits solidly grounded.
        V3 center = groundP + up * (ry * 0.42f);
        float p1 = nextF() * 6.28f, p2 = nextF() * 6.28f, p3 = nextF() * 6.28f;

        const int segU = 12, segV = 8;
        uint32_t baseV = uint32_t(rVerts.size());
        std::vector<V3> pts((segU + 1) * (segV + 1));
        for (int j = 0; j <= segV; ++j) {
          float phi = float(j) / float(segV) * pi;
          float sp = std::sin(phi), cp = std::cos(phi);
          for (int i = 0; i <= segU; ++i) {
            float th = float(i) / float(segU) * 2.f * pi;
            float ct = std::cos(th), st = std::sin(th);
            V3 d{sp * ct, cp, sp * st};
            // Angular fractured rock displacement.
            float f = 1.f
                + 0.20f * std::sin(d.x * 3.1f + p1) * std::cos(d.z * 2.7f + p2)
                + 0.13f * std::cos(d.y * 4.3f - d.x * 3.5f + p3)
                - 0.10f * std::abs(std::sin(d.x * 5.2f + d.z * 4.8f + p1));
            // Slightly flatten bottom & top strata facets.
            float ly = d.y * ry * f;
            if (d.y < -0.35f) ly *= 0.72f;
            float lx0 = d.x * rx * f, lz0 = d.z * rz * f;
            float rlx = lx0 * cr - lz0 * sr;
            float rlz = lx0 * sr + lz0 * cr;
            pts[size_t(j * (segU + 1) + i)] = center + tx * rlx + up * ly + tz * rlz;
          }
        }
        std::vector<V3> norms(pts.size(), {0, 0, 0});
        std::vector<uint32_t> localInds;
        for (int j = 0; j < segV; ++j) {
          for (int i = 0; i < segU; ++i) {
            uint32_t a = uint32_t(j * (segU + 1) + i);
            uint32_t b = a + 1;
            uint32_t c = a + uint32_t(segU + 1);
            uint32_t d = c + 1;
            auto addTri = [&](uint32_t i0, uint32_t i1, uint32_t i2) {
              V3 fn = cross(pts[i1] - pts[i0], pts[i2] - pts[i0]);
              norms[i0] = norms[i0] + fn;
              norms[i1] = norms[i1] + fn;
              norms[i2] = norms[i2] + fn;
              localInds.insert(localInds.end(), {baseV + i0, baseV + i1, baseV + i2});
            };
            if (j > 0) addTri(a, b, c);
            if (j < segV - 1) addTri(b, d, c);
          }
        }
        for (int j = 0; j <= segV; ++j) {
          for (int i = 0; i <= segU; ++i) {
            size_t idx = size_t(j * (segU + 1) + i);
            V3 n = unit(norms[idx]);
            V3 tRef = std::abs(n.y) < 0.9f ? V3{0, 1, 0} : V3{1, 0, 0};
            V3 tan = unit(cross(tRef, n));
            float u = float(i) / float(segU) * 1.5f;
            float v = float(j) / float(segV) * 1.5f;
            rVerts.push_back({pts[idx], n, tan.x, tan.y, tan.z, 1.f, u, v});
          }
        }
        rInds.insert(rInds.end(), localInds.begin(), localInds.end());
      }
      pad->rockIndexCount = GLsizei(rInds.size());
      glGenVertexArrays(1, &pad->rockVao);
      glBindVertexArray(pad->rockVao);
      glGenBuffers(1, &pad->rockVbo);
      glBindBuffer(GL_ARRAY_BUFFER, pad->rockVbo);
      glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(rVerts.size() * sizeof(pbr_asset::PbrVertex)),
                   rVerts.data(), GL_STATIC_DRAW);
      glGenBuffers(1, &pad->rockEbo);
      glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, pad->rockEbo);
      glBufferData(GL_ELEMENT_ARRAY_BUFFER, GLsizeiptr(rInds.size() * sizeof(uint32_t)),
                   rInds.data(), GL_STATIC_DRAW);
      glEnableVertexAttribArray(0);
      glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(pbr_asset::PbrVertex),
                            reinterpret_cast<void *>(offsetof(pbr_asset::PbrVertex, pos)));
      glEnableVertexAttribArray(1);
      glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(pbr_asset::PbrVertex),
                            reinterpret_cast<void *>(offsetof(pbr_asset::PbrVertex, normal)));
      glEnableVertexAttribArray(2);
      glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, sizeof(pbr_asset::PbrVertex),
                            reinterpret_cast<void *>(offsetof(pbr_asset::PbrVertex, tx)));
      glEnableVertexAttribArray(3);
      glVertexAttribPointer(3, 2, GL_FLOAT, GL_FALSE, sizeof(pbr_asset::PbrVertex),
                            reinterpret_cast<void *>(offsetof(pbr_asset::PbrVertex, u)));
      glBindVertexArray(0);
    }

    return pad;
  }

  static std::array<float, 9> extractNormalMat(const Matrix &m) {
    float a00 = m.e[0], a10 = m.e[1], a20 = m.e[2];
    float a01 = m.e[4], a11 = m.e[5], a21 = m.e[6];
    float a02 = m.e[8], a12 = m.e[9], a22 = m.e[10];
    float c00 = a11 * a22 - a12 * a21;
    float c01 = -(a10 * a22 - a12 * a20);
    float c02 = a10 * a21 - a11 * a20;
    float c10 = -(a01 * a22 - a02 * a21);
    float c11 = a00 * a22 - a02 * a20;
    float c12 = -(a00 * a21 - a01 * a20);
    float c20 = a01 * a12 - a02 * a11;
    float c21 = -(a00 * a12 - a02 * a10);
    float c22 = a00 * a11 - a01 * a10;
    float det = a00 * c00 + a01 * c01 + a02 * c02;
    float inv = std::abs(det) > 1e-12f ? 1.f / det : 1.f;
    return {c00 * inv, c10 * inv, c20 * inv,
            c01 * inv, c11 * inv, c21 * inv,
            c02 * inv, c12 * inv, c22 * inv};
  }

  template <class FloorFn>
  static V3 estimateSlopeNormal(V3 dir, float spanM, FloorFn &&floorAt) {
    V3 up = unit(dir);
    V3 ref = std::abs(up.z) < 0.99f ? V3{0, 0, 1} : V3{1, 0, 0};
    V3 east = unit(cross(ref, up));
    V3 north = cross(up, east);
    float d = spanM / radius;
    float hx0 = floorAt(unit(up - east * d));
    float hx1 = floorAt(unit(up + east * d));
    float hz0 = floorAt(unit(up - north * d));
    float hz1 = floorAt(unit(up + north * d));
    float gx = std::clamp((hx1 - hx0) / (2.f * spanM), -0.7f, 0.7f);
    float gz = std::clamp((hz1 - hz0) / (2.f * spanM), -0.7f, 0.7f);
    return unit(up - east * gx - north * gz);
  }

  void renderHeroShadowMap(const RenderFrame &frame, float wind,
                           const PropEnvironment *env = nullptr) {
    heroShadowTexel = 0.f;
    if (instances.empty())
      return;
    // Find nearest prop within 95 m of the eye.
    int best = -1;
    float bestDist = 95.f;
    V3 bestCenter{};
    for (size_t i = 0; i < instances.size(); ++i) {
      const auto &inst = instances[i];
      if (!inst.asset || inst.excavated)
        continue;
      V3 c = inst.boundsCenterRel((inst.anchorD() - frame.eyeD).render());
      float d = std::sqrt(dot(c, c));
      if (d < bestDist) {
        bestDist = d;
        best = int(i);
        bestCenter = c;
      }
    }
    if (best < 0)
      return;
    const auto &hero = instances[size_t(best)];
    if (dot(frame.sun, hero.dir) <= 0.015f)
      return;

    float r = std::clamp(hero.asset->pkg.radius * hero.scale * 2.5f, 3.6f, 44.0f);
    heroShadowTexel = (2.f * r) / float(kHeroShadowSize);
    V3 lz = unit(frame.sun);
    V3 lx = unit(cross(std::abs(lz.z) < 0.98f ? V3{0, 0, 1} : V3{1, 0, 0}, lz));
    V3 ly = cross(lz, lx);
    float ox = dot(bestCenter, lx), oy = dot(bestCenter, ly), oz = dot(bestCenter, lz);
    float top = oz + 3.0f * r, depth = 6.0f * r;
    heroLightVP = {{{lx.x / r, ly.x / r, -lz.x / depth, 0,
                     lx.y / r, ly.y / r, -lz.y / depth, 0,
                     lx.z / r, ly.z / r, -lz.z / depth, 0,
                     -ox / r, -oy / r, top / depth, 1}}};

    GLint prevFbo = 0, vp[4]{}, depthFunc = GL_LESS, origin = GL_LOWER_LEFT, depthMode = GL_ZERO_TO_ONE;
    GLdouble clearD = 1.0;
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &prevFbo);
    glGetIntegerv(GL_VIEWPORT, vp);
    glGetIntegerv(GL_DEPTH_FUNC, &depthFunc);
    glGetIntegerv(GL_CLIP_ORIGIN, &origin);
    glGetIntegerv(GL_CLIP_DEPTH_MODE, &depthMode);
    glGetDoublev(GL_DEPTH_CLEAR_VALUE, &clearD);

    glBindFramebuffer(GL_FRAMEBUFFER, heroShadowFbo);
    glViewport(0, 0, kHeroShadowSize, kHeroShadowSize);
    glClipControl(GL_LOWER_LEFT, GL_ZERO_TO_ONE);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);
    glClearDepth(1.0);
    glEnable(GL_DEPTH_CLAMP);
    glEnable(GL_POLYGON_OFFSET_FILL);
    glPolygonOffset(1.1f, 2.2f);
    glDisable(GL_CULL_FACE);
    glDisable(GL_BLEND);
    glClear(GL_DEPTH_BUFFER_BIT);

    caster->use();
    bindPropEnvironment(*caster, env);
    const GLboolean clipEnabled = glIsEnabled(GL_CLIP_DISTANCE0);
    glEnable(GL_CLIP_DISTANCE0);
    caster->set("lightVP", heroLightVP);
    caster->set("windTime", float(frame.time));

    for (size_t i = 0; i < instances.size(); ++i) {
      const auto &inst = instances[i];
      if (!inst.asset || inst.excavated)
        continue;
      V3 anchorRel;
      Matrix instMat = inst.instanceRelMatrix(frame, anchorRel);
      V3 diff = anchorRel - bestCenter;
      if (dot(diff, diff) > (r * 2.5f) * (r * 2.5f))
        continue;
      const auto &pkg = inst.asset->pkg;
      setSkinning(*caster, inst, false);
      caster->set("specimenBatch", int(inst.specimenLod >= 0));
      caster->set("faunaPose", inst.faunaPose);
      bindPropMotion(*caster, inst, frame, wind, anchorRel);
      auto partMats = pkg.evaluateParts(
          inst.partOverrides.empty() ? nullptr : &inst.partOverrides);
      glBindVertexArray(inst.asset->vaoId());
      if (!pkg.lods.empty()) {
        const auto &lr = pkg.lods[0];
        for (uint32_t s = 0; s < lr.submeshCount; ++s) {
          const auto &sm = pkg.submeshes[lr.firstSubmesh + s];
          const auto &mat = pkg.materials[sm.materialIndex];
          if (mat.alphaMode == pbr_asset::AlphaMode::Blend && mat.shadingModel != pbr_asset::ShadingModel::Hair)
            continue;
          caster->set("modelRel", instMat * partMats[sm.partIndex]);
          caster->set("shadingModel", int(mat.shadingModel));
          caster->set("alphaMode", int(mat.alphaMode));
          caster->set("baseAlpha", mat.baseColor[3]);
          caster->set("alphaCutoff", mat.alphaCutoff);
          if (mat.alphaMode != pbr_asset::AlphaMode::Opaque) {
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, inst.asset->textureId(mat.albedoTex, whiteTex));
          }
          glDrawElements(GL_TRIANGLES, GLsizei(sm.indexCount), GL_UNSIGNED_INT,
                         reinterpret_cast<void *>(size_t(sm.firstIndex) * sizeof(uint32_t)));
        }
      }
      // Also cast shadows from the scattered 3D rocks around this prop.
      if (i < pads.size() && pads[i] && pads[i]->rockIndexCount > 0) {
        glUniform1ui(caster->loc("hideBodyRegionMask"), 0);
        caster->set("faunaPose", 0);
        caster->set("windStrength", 0.f);
        caster->set("useSkinning", 0);
        caster->set("marineBoneStride", 0);
        caster->set("modelRel", pbr_asset::translationMatrix(anchorRel));
        glUniform1i(caster->loc("alphaMode"), 0);
        glBindVertexArray(pads[i]->rockVao);
        glDrawElements(GL_TRIANGLES, pads[i]->rockIndexCount, GL_UNSIGNED_INT, nullptr);
      }
    }
    glBindVertexArray(0);

    if (!clipEnabled) glDisable(GL_CLIP_DISTANCE0);
    glDisable(GL_POLYGON_OFFSET_FILL);
    glDisable(GL_DEPTH_CLAMP);
    glBindFramebuffer(GL_FRAMEBUFFER, GLuint(prevFbo));
    glViewport(vp[0], vp[1], vp[2], vp[3]);
    glClipControl(GLenum(origin), GLenum(depthMode));
    glDepthFunc(GLenum(depthFunc));
    glClearDepth(clearD);
  }

public:
  void updateGround(const PlanetVoxels &v) {
    for (size_t i = 0; i < instances.size(); ++i) {
      auto &inst = instances[i];
      // Player, wardrobe and vehicle transforms follow their controllers.
      if (!inst.asset || inst.useCustomTransform)
        continue;
      Axis d = normalized(inst.anchorD());
      if (inst.hasGroundAnchor && inst.settleOnEdit) {
        if (!v.hasColumn(d)) {
          inst.altitude = inst.baseGroundAltitude + inst.groundOffset;
          inst.surfaceUp = inst.baseSurfaceUp;
          inst.excavated = false;
          continue;
        }
        auto col = v.sampleColumn(d, inst.altitude + .5);
        if (!col.edited) {
          inst.altitude = inst.baseGroundAltitude + inst.groundOffset;
          inst.surfaceUp = inst.baseSurfaceUp;
          inst.excavated = false;
          continue;
        }
        // Settle onto carved trench floor, tunnel floor, or added overhang/shelf.
        // Cull only if crushed under an added block or stranded on a sheer cliff.
        inst.altitude = col.floor + inst.groundOffset;
        V3 up = inst.dir;
        if (inst.alignSlope) {
          Axis p = PlanetVoxels::point(d, col.floor);
          constexpr double eps = .25;
          float gx = v.sample(p + Axis{eps, 0, 0}).sdf - v.sample(p - Axis{eps, 0, 0}).sdf;
          float gy = v.sample(p + Axis{0, eps, 0}).sdf - v.sample(p - Axis{0, eps, 0}).sdf;
          float gz = v.sample(p + Axis{0, 0, eps}).sdf - v.sample(p - Axis{0, 0, eps}).sdf;
          V3 grad{gx, gy, gz};
          if (dot(grad, grad) > 1e-8f)
            up = unit(grad);
        }
        inst.surfaceUp = up;
        const bool tightCeiling = std::isfinite(col.ceiling) && (col.ceiling - col.floor) < .25;
        const bool sheerWall = dot(up, inst.dir) < .45f;
        inst.excavated = tightCeiling || sheerWall;
        if (i < pads.size() && pads[i] &&
            std::abs(col.floor - inst.baseGroundAltitude) > .15)
          pads[i]->indexCount = 0; // Hide stale skirt pad after prop re-grounds.
      } else {
        inst.excavated = v.disturbedSurface(d);
      }
    }
  }
  PropRenderer() = default;
  PropRenderer(const PropRenderer &) = delete;
  ~PropRenderer() {
    for (auto &p : pads) {
      if (!p) continue;
      if (p->ebo) glDeleteBuffers(1, &p->ebo);
      if (p->vbo) glDeleteBuffers(1, &p->vbo);
      if (p->vao) glDeleteVertexArrays(1, &p->vao);
      if (p->rockEbo) glDeleteBuffers(1, &p->rockEbo);
      if (p->rockVbo) glDeleteBuffers(1, &p->rockVbo);
      if (p->rockVao) glDeleteVertexArrays(1, &p->rockVao);
    }
    for (auto &[_, cm] : contactMaps)
      if (cm.depthTex) glDeleteTextures(1, &cm.depthTex);
    if (heroShadowFbo) glDeleteFramebuffers(1, &heroShadowFbo);
    if (contactFbo) glDeleteFramebuffers(1, &contactFbo);
    if (heroShadowTex) glDeleteTextures(1, &heroShadowTex);
    auto delTex = [&](GLuint t) {
      if (t && t != whiteTex && t != flatNormalTex && t != blackTex)
        glDeleteTextures(1, &t);
    };
    delTex(groundRockAlbedo);
    delTex(groundRockNormal);
    delTex(groundRockRough);
    delTex(groundLitterAlbedo);
    delTex(mossAlbedoTex);
    delTex(mossNormalTex);
    if (willowPack) glDeleteTextures(1, &willowPack);
    if (woodPack) glDeleteTextures(1, &woodPack);
    if (leafPack) glDeleteTextures(1, &leafPack);
    if (whiteTex) glDeleteTextures(1, &whiteTex);
    if (flatNormalTex) glDeleteTextures(1, &flatNormalTex);
    if (blackTex) glDeleteTextures(1, &blackTex);
  }

  std::shared_ptr<pbr_asset::GpuAsset> loadWardrobeAsset(const std::filesystem::path &path) {
    ensureShaders();
    return std::make_shared<pbr_asset::GpuAsset>(path);
  }

  // Recycle empty entries without shifting other scene handles.
  size_t acquireWardrobeInstance() {
    for (size_t i = 0; i < instances.size(); ++i)
      if (!instances[i].asset) return i;
    pads.emplace_back();
    instances.emplace_back();
    return instances.size() - 1;
  }

  std::deque<PropInstance> &marineSpecimens() { return specimens; }
  std::deque<PropInstance> &reefInstances() { return reef; }
  std::deque<PropInstance> &shoreInstances() { return shore; }
  std::deque<PropInstance> &habitatInstances() { return habitat; }
  std::deque<PropInstance> &highlandsInstances() { return highlands; }
  std::deque<PropInstance> &desertInstances() { return desert; }
  std::deque<PropInstance> &wildlifeInstances() { return wildlife; }

  bool empty() const {
    return std::none_of(instances.begin(), instances.end(), [](const auto &inst) { return bool(inst.asset); });
  }
  PropInstance &at(size_t index) { return instances.at(index); }
  const std::deque<PropInstance> &all() const { return instances; }

  std::shared_ptr<pbr_asset::GpuAsset> loadAsset(const std::filesystem::path &path) {
    ensureShaders();
    std::string key = std::filesystem::weakly_canonical(path).string();
    auto it = cache.find(key);
    if (it != cache.end())
      return it->second;
    auto asset = std::make_shared<pbr_asset::GpuAsset>(path);
    cache[key] = asset;
    return asset;
  }

  template <class FloorFn>
  PropInstance &place(const std::filesystem::path &assetPath, V3 dir,
                      FloorFn &&floorAt, float yawDeg = 0.f, float scale = 1.f,
                      float yOffset = 0.f, bool alignSlope = true,
                      bool dressGround = true) {
    auto asset = loadAsset(assetPath);
    PropInstance inst;
    inst.asset = asset;
    inst.boneMatrices.assign(asset->pkg.bones.size(), pbr_asset::identityMatrix());
    inst.dir = unit(dir);
    const double groundH = double(floorAt(inst.dir));
    inst.baseGroundAltitude = groundH;
    inst.groundOffset = double(yOffset);
    inst.altitude = groundH + inst.groundOffset;
    float span = std::clamp(asset->pkg.radius * scale * 0.5f, 0.4f, 4.0f);
    inst.surfaceUp = alignSlope ? estimateSlopeNormal(inst.dir, span, floorAt) : inst.dir;
    inst.baseSurfaceUp = inst.surfaceUp;
    inst.alignSlope = alignSlope;
    inst.hasGroundAnchor = true;
    inst.settleOnEdit = true;
    inst.yaw = yawDeg * (pi / 180.f);
    inst.scale = scale;
    inst.dressGround = dressGround;
    inst.organicDetail = (asset->pkg.flags & pbr_asset::kFlagOrganicDetail) != 0;
    inst.windSway = (asset->pkg.flags & pbr_asset::kFlagWindSway) != 0;
    inst.windPhase = (inst.dir.x * 13.7f + inst.dir.y * 7.3f + inst.dir.z * 19.1f) * 6.2831853f;
    instances.push_back(std::move(inst));
    pads.push_back(dressGround ? buildGroundPad(instances.back(), floorAt) : nullptr);
    return instances.back();
  }

  template <class FloorFn>
  void loadManifest(const std::filesystem::path &manifestPath, FloorFn &&floorAt) {
    if (!std::filesystem::exists(manifestPath))
      return;
    std::unique_ptr<json_object, decltype(&json_object_put)> doc(
        json_object_from_file(manifestPath.string().c_str()), json_object_put);
    if (!doc)
      throw std::runtime_error("Cannot parse props manifest: " + manifestPath.string());
    json_object *arr = nullptr;
    if (!json_object_object_get_ex(doc.get(), "props", &arr) ||
        !json_object_is_type(arr, json_type_array))
      return;
    auto baseDir = manifestPath.parent_path();
    size_t n = json_object_array_length(arr);
    for (size_t i = 0; i < n; ++i) {
      json_object *item = json_object_array_get_idx(arr, i);
      json_object *assetObj = nullptr;
      if (!json_object_object_get_ex(item, "asset", &assetObj))
        continue;
      std::filesystem::path assetPath = json_object_get_string(assetObj);
      if (assetPath.is_relative() && !std::filesystem::exists(assetPath))
        assetPath = baseDir / assetPath;

      V3 dir{0, 1, 0};
      json_object *xzObj = nullptr, *dirObj = nullptr;
      if (json_object_object_get_ex(item, "brackwater_xz", &xzObj) &&
          json_object_array_length(xzObj) >= 2) {
        float x = float(json_object_get_double(json_object_array_get_idx(xzObj, 0)));
        float z = float(json_object_get_double(json_object_array_get_idx(xzObj, 1)));
        dir = patchDirection(x, z);
      } else if (json_object_object_get_ex(item, "direction", &dirObj) &&
                 json_object_array_length(dirObj) >= 3) {
        dir = unit(V3{
            float(json_object_get_double(json_object_array_get_idx(dirObj, 0))),
            float(json_object_get_double(json_object_array_get_idx(dirObj, 1))),
            float(json_object_get_double(json_object_array_get_idx(dirObj, 2)))});
      }
      auto optFloat = [&](const char *k, float def) {
        json_object *v = nullptr;
        return json_object_object_get_ex(item, k, &v) ? float(json_object_get_double(v)) : def;
      };
      auto optBool = [&](const char *k, bool def) {
        json_object *v = nullptr;
        return json_object_object_get_ex(item, k, &v) ? bool(json_object_get_boolean(v)) : def;
      };
      auto &placed = place(assetPath, dir, floorAt, optFloat("yaw_deg", 0.f),
            optFloat("scale", 1.f), optFloat("y_offset", 0.f),
            optBool("align_slope", true), optBool("dress_ground", true));
      json_object *ov = nullptr;
      if (json_object_object_get_ex(item, "weathering", &ov) &&
          json_object_is_type(ov, json_type_string))
        placed.masonry = std::string(json_object_get_string(ov)) == "masonry";
      if (json_object_object_get_ex(item, "organic_detail", &ov))
        placed.organicDetail = bool(json_object_get_boolean(ov));
      if (json_object_object_get_ex(item, "wind_sway", &ov))
        placed.windSway = bool(json_object_get_boolean(ov));
    }
  }

  void drawCasters(const RenderFrame &frame, const Shadows &shadows,
                   int cascade, const Matrix &lightVP, float wind = 0.36f,
                   bool overhead = false, const PropEnvironment *env = nullptr) {
    if (!instances.empty()) drawCasterGroup(instances, frame, shadows, cascade, lightVP, wind, overhead, env);
    if (!specimens.empty()) drawCasterGroup(specimens, frame, shadows, cascade, lightVP, wind, overhead, env);
    if (!reef.empty()) drawCasterGroup(reef, frame, shadows, cascade, lightVP, wind, overhead, env);
    if (!habitat.empty() && (overhead || cascade < 2))
      drawCasterGroup(habitat, frame, shadows, cascade, lightVP, wind, overhead, env);
    if (!highlands.empty() && (overhead || cascade < 3))
      drawCasterGroup(highlands, frame, shadows, cascade, lightVP, wind, overhead, env);
    if (!desert.empty())
      drawCasterGroup(desert, frame, shadows, cascade, lightVP, wind, overhead, env);
    if (!shore.empty())
      drawCasterGroup(shore, frame, shadows, cascade, lightVP, wind, overhead, env);
    if (!wildlife.empty() && (overhead || cascade < 2))
      drawCasterGroup(wildlife, frame, shadows, cascade, lightVP, wind, overhead, env);
  }

private:
  void drawCasterGroup(const std::deque<PropInstance> &group, const RenderFrame &frame,
                       const Shadows &shadows, int cascade, const Matrix &lightVP,
                       float wind, bool overhead, const PropEnvironment *env) {
    ensureShaders();
    const GLboolean clipEnabled = glIsEnabled(GL_CLIP_DISTANCE0);
    bool bound = false;
    for (const auto &inst : group) {
      if (!inst.asset || inst.excavated || !inst.castsShadow)
        continue;
      if (!overhead && cascade == 2 &&
          (inst.windSway || inst.faunaPose || inst.reefTissue > 0.f ||
           inst.asset->pkg.radius * inst.scale < 4.f))
        continue;
      V3 anchorRel;
      Matrix instMat = inst.instanceRelMatrix(frame, anchorRel);
      float boundR = inst.schoolRadius + inst.asset->pkg.radius * inst.scale * (inst.faunaPose == 2 ? 2.f : 1.25f);
      V3 centerRel = inst.boundsCenterRel(anchorRel);
      V3 pad{boundR, boundR, boundR};
      if (overhead ? !visibleBox(lightVP, centerRel - pad, centerRel + pad)
                   : !shadows.collects(cascade, centerRel, boundR))
        continue;
      float dist = std::sqrt(dot(centerRel, centerRel));
      uint32_t lod = inst.meshLod(dist, inst.useCustomTransform && dist < 2.f);
      if (lod >= inst.asset->pkg.lods.size())
        continue;
      if (!bound) {
        glEnable(GL_CLIP_DISTANCE0);
        caster->use();
        bindPropEnvironment(*caster, env);
        caster->set("lightVP", lightVP);
        caster->set("windTime", float(frame.time));
        bound = true;
      }
      const auto &pkg = inst.asset->pkg;
      setSkinning(*caster, inst, false);
      caster->set("specimenBatch", int(inst.specimenLod >= 0));
      caster->set("faunaPose", inst.faunaPose);
      bindPropMotion(*caster, inst, frame, wind, anchorRel);
      auto partMats = pkg.evaluateParts(
          inst.partOverrides.empty() ? nullptr : &inst.partOverrides);
      glBindVertexArray(inst.asset->vaoId());
      const auto &lr = pkg.lods[lod];
      for (uint32_t s = 0; s < lr.submeshCount; ++s) {
        const auto &sm = pkg.submeshes[lr.firstSubmesh + s];
        const auto &mat = pkg.materials[sm.materialIndex];
        if (mat.alphaMode == pbr_asset::AlphaMode::Blend && mat.shadingModel != pbr_asset::ShadingModel::Hair && !inst.glacialIce)
          continue;
        Matrix modelRel = inst.schoolBuffer ? partMats[sm.partIndex] : instMat * partMats[sm.partIndex];
        caster->set("modelRel", modelRel);
        caster->set("shadingModel", int(mat.shadingModel));
        caster->set("alphaMode", int(mat.alphaMode));
        caster->set("baseAlpha", mat.baseColor[3]);
        caster->set("alphaCutoff", mat.alphaCutoff);
        if (mat.alphaMode != pbr_asset::AlphaMode::Opaque) {
          glActiveTexture(GL_TEXTURE0);
          glBindTexture(GL_TEXTURE_2D, inst.asset->textureId(mat.albedoTex, whiteTex));
        }
        inst.drawSubmesh(sm);
      }
    }
    if (bound) {
      if (!clipEnabled) glDisable(GL_CLIP_DISTANCE0);
      glBindVertexArray(0);
    }
  }

public:
  bool hasDynamicForeground() const {
    auto moving = [](const PropInstance &inst) {
      return inst.asset && !inst.excavated && !inst.hideInMainPass && inst.dynamicForeground();
    };
    return std::any_of(instances.begin(), instances.end(), moving) ||
           std::any_of(specimens.begin(), specimens.end(), moving) ||
           std::any_of(reef.begin(), reef.end(), moving) ||
           std::any_of(highlands.begin(), highlands.end(), moving) ||
           std::any_of(desert.begin(), desert.end(), moving) ||
           std::any_of(wildlife.begin(), wildlife.end(), moving);
  }

  enum class DrawPhase { All, OpaqueOnly, OverlayOnly };

  bool visbufActive() const { return visbufEnabled; }
  void setVisbufEnabled(bool on) { visbufEnabled = on; }
  visbuf::Renderer &ensureVisbufRenderer() {
    if (!visbuf)
      visbuf = std::make_unique<visbuf::Renderer>();
    return *visbuf;
  }
  const char *visbufBackendName() {
    if (!visbufEnabled)
      return "Off";
    return ensureVisbufRenderer().activeBackendName();
  }
  const char *visbufBackendApi() {
    if (!visbufEnabled)
      return "None";
    return ensureVisbufRenderer().activeBackendApi();
  }

  void draw(const RenderFrame &frame, const SurfaceLighting &light,
            float wind = 0.36f, bool markForeground = false,
            bool sceneMaterials = false, GLuint sceneDepth = 0,
            const hiz::Pyramid *history = nullptr,
            DrawPhase phase = DrawPhase::All,
            const visbuf::Targets *visTargets = nullptr,
            gpu_prof::GpuProfiler *prof = nullptr,
            const PropEnvironment *env = nullptr) {
    if (instances.empty() && habitat.empty() && reef.empty() &&
        specimens.empty() && highlands.empty() && desert.empty() &&
        shore.empty() && wildlife.empty())
      return;
    ensureShaders();
    const bool runOpaque = phase != DrawPhase::OverlayOnly;
    const bool runOverlay = phase != DrawPhase::OpaqueOnly;
    const bool useVisbuf =
        runOpaque && visbufEnabled && sceneMaterials && visTargets &&
        visTargets->sceneDepth && visTargets->sceneColor &&
        visTargets->sceneAlbedo && visTargets->sceneNormal &&
        visTargets->width > 0 && visTargets->height > 0;
    // Bake underside contact maps lazily & render tight close-range hero shadow map.
    if (runOpaque) {
      gpu_prof::GpuProfiler::Scope s(useVisbuf ? prof : nullptr,
                                     "pbrbin_specimens");
      for (size_t i = 0; i < pads.size(); ++i)
        if (pads[i]) (void)ensureContactMap(instances[i].asset.get());
      renderHeroShadowMap(frame, wind, env);
    }

    Matrix proj = sceneProjection(frame);
    Matrix frustum = perspective(frame.fov, frame.aspect, frame.nearZ, frame.farZ) *
                     Matrix{{{frame.right.x, frame.up.x, -frame.forward.x, 0,
                              frame.right.y, frame.up.y, -frame.forward.y, 0,
                              frame.right.z, frame.up.z, -frame.forward.z, 0,
                              0, 0, 0, 1}}};

    // Standalone prop previews also draw to a window's default framebuffer.
    auto targets = [&](bool material, bool foreground = false) {
      if (sceneMaterials) gbuffer::drawTargets(material, foreground);
      else if (markForeground) {
        constexpr GLenum buffers[]{GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
        glDrawBuffers(foreground ? 2 : 1, buffers);
      }
    };
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(sceneDepthFunc(frame));

    // Pass 0: terrain-conforming ground gravel/shadow/contact-AO pads under near props.
    if (runOverlay) {
      bool anyPadNear = false;
      for (size_t i = 0; i < instances.size() && i < pads.size(); ++i) {
        const auto &inst = instances[i];
        if (!inst.asset || inst.excavated || !pads[i] || pads[i]->indexCount == 0)
          continue;
        V3 anchorRel = (inst.anchorD() - frame.eyeD).render();
        if (dot(anchorRel, anchorRel) <= 95.f * 95.f) {
          anyPadNear = true;
          break;
        }
      }
      if (anyPadNear) {
        targets(false);
        glDepthMask(GL_FALSE);
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glDisable(GL_CULL_FACE);

        groundProg->use();
        groundProg->set("projection", proj);
        groundProg->set("forwardDir", frame.forward);
        groundProg->set("rightDir", frame.right);
        groundProg->set("upDir", frame.up);
        light.apply(*groundProg, 4);
        groundProg->set("heroLightVP", heroLightVP);
        groundProg->set("heroShadowTexel", heroShadowTexel);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, groundRockAlbedo);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, groundRockNormal);
        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_2D, groundRockRough);
        glActiveTexture(GL_TEXTURE3);
        glBindTexture(GL_TEXTURE_2D, groundLitterAlbedo);
        glActiveTexture(GL_TEXTURE9);
        glBindTexture(GL_TEXTURE_2D, heroShadowTex);

        for (size_t i = 0; i < instances.size() && i < pads.size(); ++i) {
          const auto &inst = instances[i];
          if (!inst.asset || inst.excavated)
            continue;
          const auto &pad = pads[i];
          if (!pad || pad->indexCount == 0)
            continue;
          V3 anchorRel = (inst.anchorD() - frame.eyeD).render();
          float dist = std::sqrt(dot(anchorRel, anchorRel));
          if (dist > 95.f)
            continue;
          const auto &cm = ensureContactMap(inst.asset.get());
          groundProg->set("anchorRel", anchorRel);
          groundProg->set("propUp", inst.dir);
          groundProg->set("propAltitude", float(inst.altitude));
          groundProg->set("padRadius", pad->padRadius);
          groundProg->set("padBasisX", pad->bx);
          groundProg->set("padBasisZ", pad->bz);
          float invS = 1.f / std::max(0.01f, inst.scale);
          glUniform4f(groundProg->loc("contactBoundsXZ"),
                      cm.minX * inst.scale, cm.minZ * inst.scale,
                      cm.invSizeX * invS, cm.invSizeZ * invS);
          groundProg->set("contactHeightSpan", cm.heightSpan * inst.scale);
          glActiveTexture(GL_TEXTURE10);
          glBindTexture(GL_TEXTURE_2D, cm.depthTex);
          glBindVertexArray(pad->vao);
          glDrawElements(GL_TRIANGLES, pad->indexCount, GL_UNSIGNED_INT, nullptr);
        }
      }
    }

    auto groupHasBlend = [](const std::deque<PropInstance> &group) {
      for (const auto &inst : group) {
        if (!inst.asset || inst.excavated || inst.hideInMainPass)
          continue;
        for (const auto &mat : inst.asset->pkg.materials)
          if (mat.alphaMode == pbr_asset::AlphaMode::Blend &&
              mat.shadingModel != pbr_asset::ShadingModel::Hair &&
              !inst.glacialIce)
            return true;
      }
      return false;
    };
    const bool anyBlend =
        runOverlay && (groupHasBlend(instances) || groupHasBlend(habitat) ||
                       groupHasBlend(highlands) || groupHasBlend(desert) ||
                       groupHasBlend(wildlife) || groupHasBlend(reef) ||
                       groupHasBlend(specimens));
    if (!runOpaque && !anyBlend) {
      targets(true);
      glDepthMask(GL_TRUE);
      glDisable(GL_BLEND);
      glDisable(GL_CULL_FACE);
      glBindVertexArray(0);
      return;
    }

    float clusterFocal = 0.f;
    if (clustered) {
      if (!selectClusters)
        selectClusters = buildProgram("cluster-cut.comp", cluster::selector);
      for (auto it = clusterMeshes.begin(); it != clusterMeshes.end();) {
        if (it->first.expired())
          it = clusterMeshes.erase(it);
        else
          ++it;
      }
      GLint viewport[4];
      glGetIntegerv(GL_VIEWPORT, viewport);
      clusterFocal = .5f * viewport[3] / std::tan(.5f * frame.fov);
    }

    // Virtual Mesh Pipeline Stage 3: Hardware R32UI Visibility Buffer + 8x8
    // Compute Tile Material Resolve for rigid opaque cluster meshes.
    // Skinned, alpha-tested, wind-swaying, fauna, school, foreground, and
    // blended props stay in their dedicated forward/overlay passes.
    std::map<std::tuple<const std::deque<PropInstance> *, size_t, uint32_t>,
             bool>
        visbufHandled;
    if (useVisbuf) {
      if (!visbuf)
        visbuf = std::make_unique<visbuf::Renderer>();
      visbuf->beginFrame();
      auto enqueueGroup = [&](const std::deque<PropInstance> &group) {
        if (group.empty())
          return;
        const bool isForest = (&group == &habitat);
        const bool isDesert = (&group == &desert);
        const bool isHighlands = (&group == &highlands);
        const bool isReef = (&group == &reef || &group == &specimens);
        for (size_t idx = 0; idx < group.size(); ++idx) {
          const auto &inst = group[idx];
          if (!inst.asset || inst.excavated || inst.hideInMainPass)
            continue;
          if (inst.windSway || inst.reactiveUnderstory || inst.windMode != 0 ||
              inst.schoolBuffer || inst.faunaPose ||
              inst.dynamicForeground() || inst.organicDetail ||
              inst.biolumKind > 0 || inst.marineBoneStride > 0 ||
              inst.marineGlowKind > 0 || inst.iridescentCarapace ||
              !inst.boneMatrices.empty() ||
              !inst.asset->pkg.skinVertices.empty() ||
              !inst.asset->pkg.morphTargets.empty())
            continue;
          V3 anchorRel;
          Matrix instMat = inst.instanceRelMatrix(frame, anchorRel);
          float boundR =
              inst.schoolRadius + inst.asset->pkg.radius * inst.scale * 1.25f;
          V3 centerRel = inst.boundsCenterRel(anchorRel);
          float dist = std::sqrt(dot(centerRel, centerRel));
          bool nearCustom = inst.useCustomTransform && dist < 2.f;
          float habitatCutoff =
              inst.maxDrawDistance > 0.f
                  ? inst.maxDrawDistance
                  : ((&group == &desert)
                         ? std::clamp(230.f * boundR, 140.f, 3000.f)
                         : std::clamp(115.f * boundR, 38.f, 180.f));
          float hFade = 1.f;
          if (&group != &instances && inst.specimenLod < 0) {
            if (dist > habitatCutoff)
              continue;
            float fadeStart = habitatCutoff * 0.82f;
            if (dist > fadeStart)
              hFade = std::clamp(
                  1.f - (dist - fadeStart) /
                            std::max(1.f, habitatCutoff - fadeStart),
                  0.f, 1.f);
          }
          if (dist > boundR * 450.f + 4000.f)
            continue;
          V3 pad{boundR, boundR, boundR};
          if (!nearCustom && !visibleBox(frustum, centerRel - pad, centerRel + pad))
            continue;

          const auto &pkg = inst.asset->pkg;
          bool allOpaque = std::all_of(
              pkg.materials.begin(), pkg.materials.end(), [](const auto &m) {
                return m.alphaMode == pbr_asset::AlphaMode::Opaque;
              });
          bool eligibleC6 = (clustered || clusterReference) && allOpaque;
          bool useDag = eligibleC6 && clustered;
          uint32_t lod = inst.meshLod(dist, nearCustom || eligibleC6);
          if (lod >= pkg.lods.size())
            continue;
          const auto &lr = pkg.lods[lod];
          auto partMats = pkg.evaluateParts(
              inst.partOverrides.empty() ? nullptr : &inst.partOverrides);
          V3 footRel = (inst.anchorD() - frame.eyeD).render();
          float propH = std::max(0.5f, pkg.boundsHigh.y - pkg.boundsLow.y);
          int weatherKind = inst.masonry ? 3 : -1;

          for (uint32_t s = 0; s < lr.submeshCount; ++s) {
            const uint32_t submeshIdx = lr.firstSubmesh + s;
            const auto &sm = pkg.submeshes[submeshIdx];
            if (sm.indexCount == 0)
              continue;
            const auto &mat = pkg.materials[sm.materialIndex];
            if (mat.alphaMode != pbr_asset::AlphaMode::Opaque ||
                mat.shadingModel != pbr_asset::ShadingModel::Standard)
              continue;

            Matrix modelRel = instMat * partMats[sm.partIndex];
            auto nmat = extractNormalMat(modelRel);
            uint32_t flags = 0u;
            if (mat.normalTex >= 0) flags |= visbuf::kFlagNormalMap;
            if (mat.doubleSided) flags |= visbuf::kFlagDoubleSided;
            if (isForest) flags |= visbuf::kFlagForestHabitat;
            if (isHighlands) flags |= visbuf::kFlagHighlandsHabitat;
            if (isDesert) flags |= visbuf::kFlagDesertHabitat;
            if (isReef) flags |= visbuf::kFlagReefHabitat;
            if (inst.glacialIce) flags |= visbuf::kFlagGlacialIce;
            if (inst.frostBasalt) flags |= visbuf::kFlagFrostBasalt;
            if (inst.alpineFlora) flags |= visbuf::kFlagAlpineFlora;
            if (inst.nectarBell) flags |= visbuf::kFlagNectarBell;
            if (inst.waxyLeaves) flags |= visbuf::kFlagWaxyLeaves;
            if (inst.mossyProp) flags |= visbuf::kFlagMossyProp;
            if (inst.desertSandBank) flags |= visbuf::kFlagDesertSandBank;
            if (inst.desertCrystal) flags |= visbuf::kFlagDesertCrystal;
            if (inst.desertStrata) flags |= visbuf::kFlagDesertStrata;
            float flagsAsFloat = 0.f;
            std::memcpy(&flagsAsFloat, &flags, sizeof(flags));

            visbuf::DrawRecord rec{};
            rec.modelRel = modelRel.e;
            rec.normalCol0 = {nmat[0], nmat[1], nmat[2], float(inst.altitude)};
            rec.normalCol1 = {nmat[3], nmat[4], nmat[5], inst.scale};
            rec.normalCol2 = {nmat[6], nmat[7], nmat[8], pkg.boundsLow.y};
            rec.baseColorFactor = mat.baseColor;
            rec.emissiveHeight = {mat.emissive[0], mat.emissive[1],
                                  mat.emissive[2], propH};
            rec.pbrParams = {mat.metallic, mat.roughness, mat.normalScale,
                             mat.occlusionStrength};
            rec.propUpWeather = {inst.dir.x, inst.dir.y, inst.dir.z,
                                 float(weatherKind)};
            rec.propFootFlags = {footRel.x, footRel.y, footRel.z, flagsAsFloat};
            rec.reefGlow = inst.reefGlow;
            rec.reefAura = inst.reefAura;
            rec.specimenTint = inst.specimenTint;
            rec.extra = {inst.reefTissue, hFade, std::max(0.5f, pkg.radius),
                         0.f};

            const cluster::GpuDag *dag =
                useDag ? &clusterMesh(inst, submeshIdx) : nullptr;
            if (visbuf->enqueueDraw(
                    inst.asset, submeshIdx, rec, modelRel, hFade,
                    mat.doubleSided,
                    inst.asset->textureId(mat.albedoTex, whiteTex),
                    inst.asset->textureId(mat.normalTex, flatNormalTex),
                    inst.asset->textureId(mat.ormTex, whiteTex),
                    inst.asset->textureId(mat.emissiveTex, whiteTex), dag)) {
              visbufHandled[{&group, idx, s}] = true;
            }
          }
        }
      };
      enqueueGroup(instances);
      enqueueGroup(habitat);
      enqueueGroup(highlands);
      enqueueGroup(desert);
      enqueueGroup(reef);
      enqueueGroup(specimens);
      if (!visbuf->empty()) {
        visbuf->execute(*visTargets, frame, proj, light, heroShadowTex,
                        heroLightVP, heroShadowTexel,
                        clustered ? selectClusters.get() : nullptr,
                        clusterFocal, history, prof);
      } else if (prof) {
        prof->setVmpBackend(visbuf->activeBackendName(),
                            visbuf->activeBackendApi());
      }
    }

    gpu_prof::GpuProfiler::Scope remScope(useVisbuf ? prof : nullptr,
                                          "pbrbin_specimens");
    // Main PBR prop shader (props + scattered 3D cobbles).
    program->use();
    bindPropEnvironment(*program, env);
    program->set("projection", proj);
    program->set("forwardDir", frame.forward);
    program->set("rightDir", frame.right);
    program->set("upDir", frame.up);
    light.apply(*program, 4);
    program->set("heroLightVP", heroLightVP);
    program->set("heroShadowTexel", heroShadowTexel);
    program->set("windTime", float(frame.time));
    glUniform1i(program->loc("hasOrganicPacks"), hasOrganicPacks ? 1 : 0);
    glActiveTexture(GL_TEXTURE9);
    glBindTexture(GL_TEXTURE_2D, heroShadowTex);
    if (hasOrganicPacks) {
      glActiveTexture(GL_TEXTURE11);
      glBindTexture(GL_TEXTURE_2D_ARRAY, willowPack);
      glActiveTexture(GL_TEXTURE12);
      glBindTexture(GL_TEXTURE_2D_ARRAY, woodPack);
      glActiveTexture(GL_TEXTURE13);
      glBindTexture(GL_TEXTURE_2D, mossAlbedoTex);
      glActiveTexture(GL_TEXTURE14);
      glBindTexture(GL_TEXTURE_2D, mossNormalTex);
      glActiveTexture(GL_TEXTURE15);
      glBindTexture(GL_TEXTURE_2D_ARRAY, leafPack);
    }

    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);

    program->set("useSkinning", 0);
    program->set("marineBoneStride", 0);
    program->set("marineGlowKind", 0);
    program->set("shadingModel", 0);
    glUniform1ui(program->loc("hideBodyRegionMask"), 0);
    // Draw scattered 3D ground stones/pebbles around near pads.
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);
    program->set("faunaPose", 0);
    program->set("windStrength", 0.f);
    program->set("windMode", 0);
    program->set("reactiveUnderstory", 0);
    program->set("propHostHeight", 0.f);
    program->set("propAttachHeight", 0.f);
    program->set("propHostRootRel", V3{});
    program->set("propUpV", V3{0.f, 1.f, 0.f});
    program->set("propFootRelV", V3{});
    program->set("propScaleV", 1.f);
    program->set("propMinZ", -0.5f);
    program->set("propMaxZ", 0.5f);
    targets(true);
    program->set("nectarBell", 0);
    program->set("waxyLeaves", 0);
    program->set("mossyProp", 0);
    program->set("iridescentCarapace", 0);
    program->set("forestHabitat", 0);
    program->set("desertHabitat", 0);
    program->set("desertSandBank", 0);
    program->set("desertCrystal", 0);
    program->set("desertStrata", 0);
    program->set("woodlandStyle", 0);
    glUniform4f(program->loc("woodlandSeason"), 0.f, 0.f, 0.f, 0.f);
    program->set("specimenBatch", 0);
    program->set("reefHabitat", 0);
    program->set("shoreHabitat", 0);
    program->set("highlandsHabitat", 0);
    program->set("glacialIce", 0);
    program->set("frostBasalt", 0);
    program->set("alpineFlora", 0);
    program->set("highlandsFauna", 0);
    program->set("biolumKind", 0);
    program->set("nightClock", float(std::fmod(frame.time, 16384.)));
    program->set("habitatFade", 1.f);
    program->set("windPhase", 0.f);
    program->set("propScale", 1.f);
    program->set("propMinY", 0.f);
    program->set("propHeight", 1.f);
    program->set("propRadius", 1.f);
    glUniform1i(program->loc("organicDetail"), 0);
    glUniform1i(program->loc("isDoubleSided"), 0);
    if (runOpaque)
    for (size_t i = 0; i < instances.size() && i < pads.size(); ++i) {
      const auto &inst = instances[i];
      if (!inst.asset || inst.excavated)
        continue;
      const auto &pad = pads[i];
      if (!pad || pad->rockIndexCount == 0)
        continue;
      V3 anchorRel = (inst.anchorD() - frame.eyeD).render();
      if (dot(anchorRel, anchorRel) > 95.f * 95.f)
        continue;
      Matrix rockMat = pbr_asset::translationMatrix(anchorRel);
      auto nmat = extractNormalMat(rockMat);
      program->set("propUp", inst.dir);
      program->set("propAltitude", float(inst.altitude));
      program->set("propFootRel", (inst.anchorD() - frame.eyeD).render());
      program->set("weatherKind", 1);
      program->set("modelRel", rockMat);
      glUniformMatrix3fv(program->loc("normalMat"), 1, GL_FALSE, nmat.data());
      glUniform4f(program->loc("baseColorFactor"), 0.88f, 0.76f, 0.65f, 1.f);
      glUniform3f(program->loc("emissiveFactor"), 0.f, 0.f, 0.f);
      program->set("metallicFactor", 0.0f);
      program->set("roughnessFactor", 0.88f);
      program->set("normalScale", 1.15f);
      program->set("occlusionStrength", 1.0f);
      program->set("alphaCutoff", 0.5f);
      glUniform1i(program->loc("alphaMode"), 0);
      glUniform1i(program->loc("hasNormalMap"), 1);
      glActiveTexture(GL_TEXTURE0);
      glBindTexture(GL_TEXTURE_2D, groundRockAlbedo);
      glActiveTexture(GL_TEXTURE1);
      glBindTexture(GL_TEXTURE_2D, groundRockNormal);
      glActiveTexture(GL_TEXTURE2);
      glBindTexture(GL_TEXTURE_2D, whiteTex);
      glActiveTexture(GL_TEXTURE3);
      glBindTexture(GL_TEXTURE_2D, whiteTex);
      glBindVertexArray(pad->rockVao);
      glDrawElements(GL_TRIANGLES, pad->rockIndexCount, GL_UNSIGNED_INT, nullptr);
    }

    // Dynamic silhouettes use pixel-centred coverage. The temporal resolve
    // applies a fixed spatial filter where rigid-world reprojection is invalid.
    RenderFrame stableFrame = frame;
    stableFrame.jitterX = stableFrame.jitterY = 0.f;
    const Matrix stableProjection = sceneProjection(stableFrame);
    bool writingForeground = false;
    auto renderPass = [&](const std::deque<PropInstance> &group, bool blendPass) {
      if (group.empty()) return;
      program->set("forestHabitat", int(&group == &habitat));
      program->set("desertHabitat", int(&group == &desert));
      program->set("specimenBatch", int(&group == &specimens));
      program->set("reefHabitat", int(&group == &reef || &group == &specimens));
      program->set("shoreHabitat", int(&group == &shore));
      program->set("highlandsHabitat", int(&group == &highlands));
      targets(!blendPass, writingForeground);
      if (blendPass) {
        glEnable(GL_BLEND);
        // Keep the nearest visible layer when several transparent materials overlap.
        glBlendEquationi(1, GL_MAX);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glDepthMask(GL_FALSE);
      } else {
        glDisable(GL_BLEND);
        glDepthMask(GL_TRUE);
      }
      for (size_t instIdx = 0; instIdx < group.size(); ++instIdx) {
        const auto &inst = group[instIdx];
        if (!inst.asset || inst.excavated || inst.hideInMainPass)
          continue;
        V3 anchorRel;
        Matrix instMat = inst.instanceRelMatrix(frame, anchorRel);
        float boundR = inst.schoolRadius + inst.asset->pkg.radius * inst.scale * ((inst.faunaPose == 2 || inst.faunaPose == 7) ? 2.f : 1.25f);
        V3 centerRel = inst.boundsCenterRel(anchorRel);
        float dist = std::sqrt(dot(centerRel, centerRel));
        bool nearCustom = inst.useCustomTransform && dist < 2.f;
        float habitatCutoff = inst.woodlandReach > 0.f
                                  ? inst.woodlandReach
                                  : (inst.maxDrawDistance > 0.f
                                         ? inst.maxDrawDistance
                                         : ((&group == &desert)
                                                ? std::clamp(230.f * boundR, 140.f, 3000.f)
                                                : std::clamp(115.f * boundR, 38.f, 180.f)));
        float hFade = 1.f;
        if (&group != &instances && inst.specimenLod < 0) {
          if (dist > habitatCutoff) continue;
          float fadeStart = habitatCutoff * 0.82f;
          if (dist > fadeStart)
            hFade = std::clamp(1.f - (dist - fadeStart) / std::max(1.f, habitatCutoff - fadeStart), 0.f, 1.f);
        }
        if (dist > boundR * 450.f + 4000.f)
          continue;
        V3 pad{boundR, boundR, boundR};
        if (!nearCustom && !visibleBox(frustum, centerRel - pad, centerRel + pad))
          continue;

        bool eligible =
            (clustered || clusterReference) && !inst.windSway &&
            !inst.reactiveUnderstory && inst.windMode == 0 &&
            !inst.schoolBuffer && !inst.faunaPose &&
            !inst.dynamicForeground() && inst.asset->pkg.skinVertices.empty() &&
            inst.asset->pkg.morphTargets.empty() &&
            std::all_of(inst.asset->pkg.materials.begin(),
                        inst.asset->pkg.materials.end(), [](const auto &m) {
                          return m.alphaMode == pbr_asset::AlphaMode::Opaque;
                        });
        bool rigid = eligible && clustered;
        uint32_t lod = inst.meshLod(dist, nearCustom || eligible);
        if (lod >= inst.asset->pkg.lods.size())
          continue;
        const auto &lr = inst.asset->pkg.lods[lod];
        bool hasMatchingSubmesh = false;
        for (uint32_t s = 0; s < lr.submeshCount; ++s) {
          if (!blendPass && !visbufHandled.empty() &&
              visbufHandled.count({&group, instIdx, s}))
            continue;
          const auto &sm = inst.asset->pkg.submeshes[lr.firstSubmesh + s];
          const auto &mat = inst.asset->pkg.materials[sm.materialIndex];
          bool isBlend = mat.alphaMode == pbr_asset::AlphaMode::Blend &&
                         mat.shadingModel != pbr_asset::ShadingModel::Hair &&
                         !inst.glacialIce;
          if (isBlend == blendPass) {
            hasMatchingSubmesh = true;
            break;
          }
        }
        if (!hasMatchingSubmesh)
          continue;
        auto partMats = inst.asset->pkg.evaluateParts(
            inst.partOverrides.empty() ? nullptr : &inst.partOverrides);

        bool foreground = markForeground && inst.dynamicForeground();
        if (foreground != writingForeground) {
          writingForeground = foreground;
          program->set("projection", foreground ? stableProjection : proj);
          targets(!blendPass, foreground);
        }
        if (clusterDebug)
          program->set("debugCluster", int(rigid));
        setSkinning(*program, inst, true);
        program->set("habitatFade", hFade);
        program->set("woodlandStyle", inst.woodlandStyle);
        glUniform4fv(program->loc("woodlandSeason"), 1, inst.woodlandSeason.data());
        program->set("reefTissue", inst.reefTissue);
        program->set("nectarBell", int(inst.nectarBell));
        program->set("biolumKind", inst.biolumKind);
        program->set("waxyLeaves", int(inst.waxyLeaves));
        program->set("mossyProp", int(inst.mossyProp));
        program->set("iridescentCarapace", int(inst.iridescentCarapace));
        program->set("glacialIce", int(inst.glacialIce));
        program->set("frostBasalt", int(inst.frostBasalt));
        program->set("alpineFlora", int(inst.alpineFlora));
        program->set("highlandsFauna", int(inst.highlandsFauna));
        program->set("desertSandBank", int(inst.desertSandBank));
        program->set("desertCrystal", int(inst.desertCrystal));
        program->set("desertStrata", int(inst.desertStrata));
        program->set("shoreWetLine", inst.wetLine);
        program->set("shoreDamp", inst.dampness);
        program->set("shoreGrade", inst.grade);
        glUniform4fv(program->loc("shoreTint"), 1, inst.shoreTint.data());
        glUniform4fv(program->loc("reefGlow"), 1, inst.reefGlow.data());
        glUniform4fv(program->loc("reefAura"), 1, inst.reefAura.data());
        glUniform4fv(program->loc("specimenTint"), 1, inst.specimenTint.data());
        program->set("propUp", inst.dir);
        program->set("propAltitude", float(inst.altitude));
        program->set("propFootRel", (inst.anchorD() - frame.eyeD).render());
        program->set("weatherKind", inst.woodlandStyle > 0 ? inst.weatherKind
                                    : inst.masonry         ? 3
                                    : inst.organicDetail   ? 2
                                                           : -1);
        glUniform2f(program->loc("characterWeather"), inst.charWetness, inst.charSnow);
        program->set("propScale", inst.scale);
        program->set("faunaPose", inst.faunaPose);
        bindPropMotion(*program, inst, frame, wind, anchorRel);
        glUniform1i(program->loc("organicDetail"), inst.organicDetail ? 1 : 0);
        glBindVertexArray(inst.asset->vaoId());

        for (uint32_t s = 0; s < lr.submeshCount; ++s) {
          if (!blendPass && !visbufHandled.empty() &&
              visbufHandled.count({&group, instIdx, s}))
            continue;
          const auto &sm = inst.asset->pkg.submeshes[lr.firstSubmesh + s];
          const auto &mat = inst.asset->pkg.materials[sm.materialIndex];
          bool isBlend = mat.alphaMode == pbr_asset::AlphaMode::Blend && mat.shadingModel != pbr_asset::ShadingModel::Hair && !inst.glacialIce;
          if (isBlend != blendPass)
            continue;

          if (mat.doubleSided)
            glDisable(GL_CULL_FACE);
          else {
            glEnable(GL_CULL_FACE);
            glCullFace(GL_BACK);
          }

          Matrix modelRel = inst.schoolBuffer ? partMats[sm.partIndex] : instMat * partMats[sm.partIndex];
          auto nmat = extractNormalMat(modelRel);
          program->set("modelRel", modelRel);
          glUniformMatrix3fv(program->loc("normalMat"), 1, GL_FALSE, nmat.data());

          glUniform4fv(program->loc("baseColorFactor"), 1, mat.baseColor.data());
          glUniform3fv(program->loc("emissiveFactor"), 1, mat.emissive.data());
          program->set("shadingModel", int(mat.shadingModel));
          if (mat.shadingModel != pbr_asset::ShadingModel::Standard) {
            program->set("subsurfaceColor", mat.subsurfaceColor);
            program->set("specularTint", mat.specularTint);
          }
          program->set("metallicFactor", mat.metallic);
          program->set("roughnessFactor", mat.roughness);
          program->set("normalScale", mat.normalScale);
          program->set("occlusionStrength", mat.occlusionStrength);
          program->set("alphaCutoff", mat.alphaCutoff);
          glUniform1i(program->loc("alphaMode"), int(mat.alphaMode));
          glUniform1i(program->loc("hasNormalMap"), mat.normalTex >= 0 ? 1 : 0);
          glUniform1i(program->loc("isDoubleSided"), mat.doubleSided ? 1 : 0);

          glActiveTexture(GL_TEXTURE0);
          glBindTexture(GL_TEXTURE_2D, inst.asset->textureId(mat.albedoTex, whiteTex));
          glActiveTexture(GL_TEXTURE1);
          glBindTexture(GL_TEXTURE_2D, inst.asset->textureId(mat.normalTex, flatNormalTex));
          glActiveTexture(GL_TEXTURE2);
          glBindTexture(GL_TEXTURE_2D, inst.asset->textureId(mat.ormTex, whiteTex));
          glActiveTexture(GL_TEXTURE3);
          glBindTexture(GL_TEXTURE_2D, inst.asset->textureId(mat.emissiveTex, whiteTex));

          if (rigid && sm.indexCount > 0) {
            clusterMesh(inst, lr.firstSubmesh + s)
                .draw(*selectClusters, *program, frame, modelRel,
                      inst.asset->vaoId(), inst.asset->elementsId(), sceneDepth,
                      clusterFocal, !mat.doubleSided, 1.f, history);
          } else
            inst.drawSubmesh(sm);
        }
      }
    };

    glEnable(GL_CLIP_DISTANCE0);
    if (runOpaque) {
      renderPass(instances, false);
      renderPass(habitat, false);
      renderPass(highlands, false);
      renderPass(desert, false);
      renderPass(wildlife, false);
      renderPass(reef, false);
      renderPass(specimens, false);
      renderPass(shore, false);
    }
    if (anyBlend) {
      renderPass(instances, true);
      renderPass(habitat, true);
      renderPass(highlands, true);
      renderPass(desert, true);
      renderPass(wildlife, true);
      renderPass(reef, true);
      renderPass(specimens, true);
      renderPass(shore, true);
    }
    targets(true);
    glBlendEquationi(1, GL_FUNC_ADD);
    glDisable(GL_CLIP_DISTANCE0);

    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glBindVertexArray(0);
  }
};

} // namespace planet
