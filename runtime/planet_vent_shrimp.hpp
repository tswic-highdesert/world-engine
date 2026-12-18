#pragma once
#include "planet_marine_light.hpp"
#include "planet_ocean_optics.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace planet::ocean {

struct WarmRimAnchor {
  Axis center{}; // planet-centred world position (metres)
  Axis up{};     // unit chimney/fissure up axis
  float radius = 1.f;
  float heat = 1.f;
};

struct VentShrimpSample {
  V3 offset{};  // offset from rim center (metres)
  V3 forward{}; // unit swimming heading
  float dart = 0.f;
  float scale = 1.f;
  float glow = 0.f;
};

namespace shrimp_detail {

inline uint32_t shrimpHash(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  return x ^ (x >> 16);
}

inline float shrimpRand(uint32_t x) {
  return float(shrimpHash(x) >> 8) * (1.f / 16777216.f);
}

inline float shrimpSmooth(float e0, float e1, float x) {
  float t = std::clamp((x - e0) / std::max(1e-6f, e1 - e0), 0.f, 1.f);
  return t * t * (3.f - 2.f * t);
}

inline V3 rimBasisEast(V3 up) {
  V3 ref = std::abs(up.z) < .9f ? V3{0, 0, 1} : V3{0, 1, 0};
  return unit(cross(ref, up));
}

inline V3 shrimpOffsetAt(uint32_t rimIdx, uint32_t shrimpIdx, float t,
                         V3 rimUp, float rimRadius, float rimHeat,
                         float &outDart, float &outScale, float &outGlow) {
  uint32_t key = shrimpHash(shrimpIdx * 2654435761u ^ rimIdx * 9397u ^ 0x51a7c31du);
  float r0 = shrimpRand(key + 1u);
  float r1 = shrimpRand(key + 2u);
  float r2 = shrimpRand(key + 3u);
  float r3 = shrimpRand(key + 4u);
  float r4 = shrimpRand(key + 5u);
  float r5 = shrimpRand(key + 6u);

  V3 up = unit(rimUp);
  V3 east = rimBasisEast(up);
  V3 north = cross(up, east);

  float spinSign = (r0 < .5f) ? 1.f : -1.f;
  float omega = (.42f + .68f * r1) * spinSign * (.82f + .36f * rimHeat);
  float rollFreq = .55f + .65f * r2;
  float baseAngle = 6.2831853f * r0;
  float rollPhase = 6.2831853f * r3 + t * rollFreq;

  // Intermittent tail-flick darting bursts every 3.4..6.2 s.
  float period = 3.4f + 2.8f * r4;
  float burstCycle = std::fmod(t / period + r5, 1.f);
  if (burstCycle < 0.f)
    burstCycle += 1.f;
  float dartEnv = shrimpSmooth(0.f, .07f, burstCycle) *
                  (1.f - shrimpSmooth(.10f, .34f, burstCycle));
  float dartKick = dartEnv * (.34f + .38f * r2);

  // Convective toroidal vortex wrapping directly around the warm flange lip:
  // shrimp ride the warm inner updraft, flare out, then swoop back in to graze.
  float theta = baseAngle + omega * t + spinSign * .42f * dartKick +
                .18f * std::sin(rollPhase * .7f + r4 * 6.2831853f);
  float torus = std::cos(rollPhase);
  float lift = std::sin(rollPhase);
  float rMin = std::max(.32f, rimRadius * (.86f + .26f * r3));
  float radial = rMin + (.18f + .34f * r1) * (.5f + .5f * torus) +
                 .26f * dartKick + .07f * std::sin(t * 2.4f + r5 * 19.f);
  float vertical = (.08f + .32f * r2) + (.26f + .44f * rimHeat) * lift +
                   .22f * dartKick * (.35f + .65f * r0);

  outDart = dartEnv;
  outScale = .72f + .56f * r4;
  outGlow = (.42f + .58f * r5) * (.65f + .35f * rimHeat);
  return east * (radial * std::cos(theta)) +
         north * (radial * std::sin(theta)) + up * vertical;
}

} // namespace shrimp_detail

inline constexpr int kMaxVentShrimpRims = 16;
inline constexpr int kShrimpPerRim = 144;

inline VentShrimpSample evaluateVentShrimp(uint32_t rimIdx, uint32_t shrimpIdx,
                                           float time, V3 rimUp,
                                           float rimRadius, float rimHeat) {
  VentShrimpSample s{};
  s.offset = shrimp_detail::shrimpOffsetAt(rimIdx, shrimpIdx, time, rimUp,
                                           rimRadius, rimHeat, s.dart, s.scale,
                                           s.glow);
  float d2 = 0.f, sc2 = 1.f, g2 = 0.f;
  V3 next = shrimp_detail::shrimpOffsetAt(rimIdx, shrimpIdx, time + .04f, rimUp,
                                          rimRadius, rimHeat, d2, sc2, g2);
  V3 vel = next - s.offset;
  float len2 = dot(vel, vel);
  s.forward = len2 > 1e-10f ? vel * (1.f / std::sqrt(len2)) : V3{0, 0, -1};
  return s;
}

inline const std::string ventShrimpVertex =
    std::string("#version 460 core\n") + R"GLSL(
layout(location=0) in vec3 inPos;
layout(location=1) in vec3 inNormal;
layout(location=2) in vec2 inMeta; // x: nose(0)->tail(1), y: dorsal biolum organ mask

uniform mat4 projection;
uniform vec3 rightDir, upDir, forwardDir;
uniform float clockTime;
uniform int rimCount;
uniform vec4 rimCenterRad[16]; // eye-relative xyz, rim radius (m)
uniform vec4 rimUpHeat[16];    // unit up xyz, thermal intensity

out vec3 vRel;
out vec3 vNormal;
out vec2 vMeta;
out float vDart, vGlow, vHeat, vEyeDepth;

uint shrimpHash(uint x) {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  return x ^ (x >> 16u);
}
float shrimpRand(uint x) { return float(shrimpHash(x) >> 8u) * (1.0 / 16777216.0); }

vec3 shrimpOffsetAt(uint rimIdx, uint shrimpIdx, float t, vec3 rimUp,
                    float rimRadius, float rimHeat,
                    out float outDart, out float outScale, out float outGlow) {
  uint key = shrimpHash(shrimpIdx * 2654435761u ^ rimIdx * 9397u ^ 0x51a7c31du);
  float r0 = shrimpRand(key + 1u);
  float r1 = shrimpRand(key + 2u);
  float r2 = shrimpRand(key + 3u);
  float r3 = shrimpRand(key + 4u);
  float r4 = shrimpRand(key + 5u);
  float r5 = shrimpRand(key + 6u);

  vec3 up = normalize(rimUp);
  vec3 ref = abs(up.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(0.0, 1.0, 0.0);
  vec3 east = normalize(cross(ref, up));
  vec3 north = cross(up, east);

  float spinSign = r0 < 0.5 ? 1.0 : -1.0;
  float omega = (0.42 + 0.68 * r1) * spinSign * (0.82 + 0.36 * rimHeat);
  float rollFreq = 0.55 + 0.65 * r2;
  float baseAngle = 6.2831853 * r0;
  float rollPhase = 6.2831853 * r3 + t * rollFreq;

  float period = 3.4 + 2.8 * r4;
  float burstCycle = fract(t / period + r5);
  float dartEnv = smoothstep(0.0, 0.07, burstCycle) *
                  (1.0 - smoothstep(0.10, 0.34, burstCycle));
  float dartKick = dartEnv * (0.34 + 0.38 * r2);

  float theta = baseAngle + omega * t + spinSign * 0.42 * dartKick +
                0.18 * sin(rollPhase * 0.7 + r4 * 6.2831853);
  float torus = cos(rollPhase);
  float lift = sin(rollPhase);
  float rMin = max(0.32, rimRadius * (0.86 + 0.26 * r3));
  float radial = rMin + (0.18 + 0.34 * r1) * (0.5 + 0.5 * torus) +
                 0.26 * dartKick + 0.07 * sin(t * 2.4 + r5 * 19.0);
  float vertical = (0.08 + 0.32 * r2) + (0.26 + 0.44 * rimHeat) * lift +
                   0.22 * dartKick * (0.35 + 0.65 * r0);

  outDart = dartEnv;
  outScale = 0.72 + 0.56 * r4;
  outGlow = (0.42 + 0.58 * r5) * (0.65 + 0.35 * rimHeat);
  return east * (radial * cos(theta)) + north * (radial * sin(theta)) + up * vertical;
}

void main() {
  uint rimIdx = uint(gl_InstanceID) / 144u;
  uint shrimpIdx = uint(gl_InstanceID) % 144u;
  if (int(rimIdx) >= rimCount) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vEyeDepth = -1.0;
    return;
  }
  vec4 cr = rimCenterRad[rimIdx];
  vec4 uh = rimUpHeat[rimIdx];
  float dart, sc, glow;
  vec3 off0 = shrimpOffsetAt(rimIdx, shrimpIdx, clockTime, uh.xyz, cr.w, uh.w, dart, sc, glow);
  float d2, s2, g2;
  vec3 off1 = shrimpOffsetAt(rimIdx, shrimpIdx, clockTime + 0.04, uh.xyz, cr.w, uh.w, d2, s2, g2);
  vec3 fwd = off1 - off0;
  float flen = length(fwd);
  fwd = flen > 1e-5 ? fwd / flen : vec3(0.0, 0.0, -1.0);
  vec3 upAxis = normalize(uh.xyz);
  vec3 rightAxis = cross(fwd, upAxis);
  if (dot(rightAxis, rightAxis) < 1e-5) rightAxis = cross(fwd, vec3(1.0, 0.0, 0.0));
  rightAxis = normalize(rightAxis);
  vec3 localUp = normalize(cross(rightAxis, fwd));

  // Rapid abdominal swimming undulation + crisp tail-flick curl during darts.
  float flickFreq = mix(11.0, 26.0, dart);
  float bodyT = inMeta.x;
  float phase = clockTime * flickFreq + float(shrimpIdx) * 1.917;
  vec3 lp = inPos;
  vec3 ln = inNormal;
  float tailMask = smoothstep(0.30, 1.0, bodyT);
  float curl = (0.011 + 0.024 * dart) * tailMask * tailMask;
  lp.y -= curl * (0.5 + 0.5 * sin(phase - bodyT * 5.2));
  lp.x += (0.006 + 0.012 * dart) * tailMask * cos(phase * 0.85 - bodyT * 4.5);

  // Keep physical 6-9 cm shrimp proportions cleanly scaled without inflating
  // distant swarms into noisy speckles around far smoker silhouettes.
  vec3 centerRel = cr.xyz + off0;
  float dist = length(centerRel);
  float sizeScale = sc * mix(0.84, 1.05, smoothstep(5.0, 15.0, dist));

  vec3 worldOff = rightAxis * (lp.x * sizeScale) +
                  localUp * (lp.y * sizeScale) +
                  fwd * (-lp.z * sizeScale);
  vec3 rel = centerRel + worldOff;
  vRel = rel;
  vNormal = normalize(rightAxis * ln.x + localUp * ln.y - fwd * ln.z);
  vMeta = inMeta;
  vDart = dart;
  vGlow = glow;
  vHeat = uh.w;
  vEyeDepth = dot(rel, forwardDir);
  gl_Position = projection * vec4(dot(rel, rightDir), dot(rel, upDir), -vEyeDepth, 1.0);
}
)GLSL";

// Zero new fragment samplers: shares only sceneDepth (0), mediumMask (20),
// waterFog (21), and spotDepth (36 from marineLightGLSL) — 4 samplers total.
inline const std::string ventShrimpFragment =
    std::string("#version 460 core\n") + marineLightGLSL + R"GLSL(
layout(binding=0) uniform sampler2D sceneDepth;
layout(binding=20) uniform sampler2D mediumMask;
layout(binding=21) uniform sampler3D waterFog;

uniform int hasMedium;
uniform float nearZ, lensDepth, clockTime;

in vec3 vRel;
in vec3 vNormal;
in vec2 vMeta;
in float vDart, vGlow, vHeat, vEyeDepth;

out vec4 color;

void main() {
  if (vEyeDepth <= 0.15) discard;
  ivec2 px = ivec2(gl_FragCoord.xy);
  float wet = hasMedium != 0 ? texelFetch(mediumMask, px, 0).r : 0.0;
  if (wet <= 0.01) discard;
  float deep = smoothstep(120.0, 200.0, lensDepth);
  if (deep <= 0.001) discard;
  float z = nearZ / max(1.0e-9, texelFetch(sceneDepth, px, 0).r);
  if (vEyeDepth > z + 0.02) discard;

  float dist = length(vRel);
  float distFade = (1.0 - smoothstep(10.0, 16.5, dist)) * smoothstep(0.25, 0.85, dist);
  if (distFade <= 0.001) discard;

  vec3 N = normalize(vNormal);
  if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(-vRel);
  float nv = clamp(dot(N, V), 0.0, 1.0);
  float rim = pow(1.0 - nv, 2.1);

  // Pale translucent Rimicaris exoculata chitin: pearlescent ivory carapace
  // with faint warm-rose translucent cephalothorax and pale dorsal organ.
  vec3 chitin = mix(vec3(0.76, 0.72, 0.68), vec3(0.88, 0.86, 0.82), vMeta.x);
  chitin = mix(chitin, vec3(0.84, 0.66, 0.54), (1.0 - vMeta.x) * 0.35);

  vec3 lit = vec3(0.0);
  if (abyssLamp > 0.0) {
    for (int i = 0; i < 2; ++i) {
      vec3 L;
      float E = spotBeam(i, vRel, L);
      float wrap = max(0.0, (dot(N, L) + 0.45) / 1.45);
      float backScatter = pow(max(0.0, dot(-V, L)), 2.0) * 0.35 + rim * 0.65;
      lit += E * chitin * vec3(1.0, 0.97, 0.94) * (0.34 * wrap + 0.48 * backScatter);
    }
    // Restrained ambient bounce from nearby floodlit chimney rock.
    float bounce = abyssLamp * 0.055 / (1.0 + 0.045 * dist * dist);
    lit += chitin * vec3(0.72, 0.84, 0.94) * bounce * (0.30 + 0.70 * rim);
  }

  // Restrained warm 2200 K incandescent under-glow from nearby smoker throats.
  if (orificeCount > 0) {
    vec3 toward;
    float od = orificeDistance(vRel, toward);
    vec3 throat = orificeIrradiance(od, dot(N, toward));
    lit += chitin * throat * (0.28 + 0.24 * rim);
  }

  // Subtle pale bioluminescent dorsal-organ shimmer (never noisy fireflies).
  float shimmer = 0.65 + 0.35 * sin(clockTime * 3.8 + vGlow * 27.0 + vMeta.x * 5.0);
  vec3 bioTint = mix(vec3(0.58, 0.86, 0.96), vec3(0.92, 0.68, 0.36), 0.36 * vHeat);
  vec3 biolum = bioTint * (vMeta.y * (0.35 + 0.65 * vDart) + 0.08 * rim) *
                vGlow * shimmer * (0.14 + 0.20 * vHeat);

  vec3 atten = exp(-dist * vec3(0.068, 0.046, 0.038));
  vec3 outCol = (lit + biolum) * atten;

  // Translucent chitin: gossamer silhouette around warm lower flanges.
  float alpha = wet * deep * distFade * clamp(0.28 + 0.30 * rim + 0.14 * vMeta.y, 0.0, 0.66);
  float edgeDepth = smoothstep(0.0, 0.08, z - vEyeDepth);
  alpha *= edgeDepth;
  color = vec4(outCol * alpha, alpha);
}
)GLSL";

class VentShrimpSwarm {
  struct Vertex {
    float x, y, z;
    float nx, ny, nz;
    float bodyT, dorsalOrg;
  };
  Program prog{ventShrimpVertex.c_str(), ventShrimpFragment.c_str()};
  GLuint vao = 0, vbo = 0, ibo = 0;
  GLsizei indexCount = 0;

  void buildMesh() {
    std::vector<Vertex> verts;
    std::vector<uint16_t> idx;
    auto pushV = [&](V3 p, V3 n, float bodyT, float dorsalOrg) {
      V3 nu = unit(n);
      verts.push_back({p.x, p.y, p.z, nu.x, nu.y, nu.z, bodyT, dorsalOrg});
    };
    // 6-ring streamlined arched shrimp body (~8.8 cm long along +Z from nose=-0.044 to tail=+0.044).
    struct Ring {
      float z, yCenter, rx, ry, bodyT, dorsal;
    };
    constexpr std::array<Ring, 6> rings{{
        {-0.044f, 0.002f, 0.0025f, 0.0025f, 0.00f, 0.25f}, // rostrum tip
        {-0.026f, 0.006f, 0.0115f, 0.0095f, 0.20f, 0.95f}, // cephalothorax / dorsal organ
        {-0.005f, 0.007f, 0.0108f, 0.0092f, 0.44f, 0.85f}, // mid carapace arch
        {0.016f, 0.003f, 0.0080f, 0.0070f, 0.68f, 0.35f},  // abdomen segment 1
        {0.032f, -0.003f, 0.0052f, 0.0046f, 0.86f, 0.15f}, // abdomen segment 2
        {0.045f, -0.007f, 0.0025f, 0.0022f, 1.00f, 0.08f}, // telson base
    }};
    constexpr int segs = 4; // diamond cross-section (top, right, bottom, left)
    constexpr std::array<V3, segs> dirs{{{0, 1, 0}, {1, 0, 0}, {0, -1, 0}, {-1, 0, 0}}};
    for (const auto &r : rings) {
      for (int s = 0; s < segs; ++s) {
        V3 p{dirs[s].x * r.rx, r.yCenter + dirs[s].y * r.ry, r.z};
        float dors = (s == 0) ? r.dorsal : (s == 2 ? r.dorsal * .25f : r.dorsal * .55f);
        pushV(p, dirs[s], r.bodyT, dors);
      }
    }
    for (int r = 0; r + 1 < int(rings.size()); ++r) {
      uint16_t a = uint16_t(r * segs), b = uint16_t((r + 1) * segs);
      for (int s = 0; s < segs; ++s) {
        uint16_t s1 = uint16_t((s + 1) % segs);
        idx.insert(idx.end(), {uint16_t(a + s), uint16_t(b + s), uint16_t(b + s1),
                               uint16_t(a + s), uint16_t(b + s1), uint16_t(a + s1)});
      }
    }
    // Flared translucent tail fan (two triangles).
    uint16_t fanBase = uint16_t(verts.size());
    pushV({0.f, -0.007f, 0.044f}, {0, 1, 0}, 0.96f, 0.20f);
    pushV({-0.013f, -0.009f, 0.058f}, {0, 1, 0}, 1.00f, 0.32f);
    pushV({0.013f, -0.009f, 0.058f}, {0, 1, 0}, 1.00f, 0.32f);
    idx.insert(idx.end(), {fanBase, uint16_t(fanBase + 1), uint16_t(fanBase + 2)});

    // Delicate forward-swept twin antennae filaments.
    for (float side : {-1.f, 1.f}) {
      uint16_t ab = uint16_t(verts.size());
      pushV({side * 0.004f, 0.003f, -0.040f}, {side, 0.6f, -0.3f}, 0.02f, 0.35f);
      pushV({side * 0.007f, 0.004f, -0.042f}, {side, 0.6f, -0.3f}, 0.02f, 0.35f);
      pushV({side * 0.022f, 0.012f, -0.088f}, {side, 0.7f, -0.2f}, 0.00f, 0.45f);
      idx.insert(idx.end(), {ab, uint16_t(ab + 1), uint16_t(ab + 2)});
    }

    indexCount = GLsizei(idx.size());
    glCreateVertexArrays(1, &vao);
    glCreateBuffers(1, &vbo);
    glCreateBuffers(1, &ibo);
    glNamedBufferStorage(vbo, GLsizeiptr(verts.size() * sizeof(Vertex)), verts.data(), 0);
    glNamedBufferStorage(ibo, GLsizeiptr(idx.size() * sizeof(uint16_t)), idx.data(), 0);
    glVertexArrayVertexBuffer(vao, 0, vbo, 0, sizeof(Vertex));
    glVertexArrayElementBuffer(vao, ibo);
    glEnableVertexArrayAttrib(vao, 0);
    glVertexArrayAttribFormat(vao, 0, 3, GL_FLOAT, GL_FALSE, 0);
    glVertexArrayAttribBinding(vao, 0, 0);
    glEnableVertexArrayAttrib(vao, 1);
    glVertexArrayAttribFormat(vao, 1, 3, GL_FLOAT, GL_FALSE, 12);
    glVertexArrayAttribBinding(vao, 1, 0);
    glEnableVertexArrayAttrib(vao, 2);
    glVertexArrayAttribFormat(vao, 2, 2, GL_FLOAT, GL_FALSE, 24);
    glVertexArrayAttribBinding(vao, 2, 0);
  }

public:
  VentShrimpSwarm() { buildMesh(); }
  VentShrimpSwarm(const VentShrimpSwarm &) = delete;
  ~VentShrimpSwarm() {
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &ibo);
  }
  GLuint programId() const { return prog.id; }

  void draw(const RenderFrame &f, const MarineLight &marine, GLuint sceneDepth,
            GLuint waterMask, GLuint waterFog, float lensDepth, bool hasMedium,
            const std::vector<WarmRimAnchor> &rims) {
    if (rims.empty() || !hasMedium || lensDepth <= 120.f)
      return;
    std::array<std::array<float, 4>, kMaxVentShrimpRims> centerRad{};
    std::array<std::array<float, 4>, kMaxVentShrimpRims> upHeat{};
    int count = int(std::min<size_t>(rims.size(), kMaxVentShrimpRims));
    for (int i = 0; i < count; ++i) {
      V3 rel = (rims[size_t(i)].center - f.eyeD).render();
      V3 u = normalized(rims[size_t(i)].up).render();
      centerRad[size_t(i)] = {rel.x, rel.y, rel.z, rims[size_t(i)].radius};
      upHeat[size_t(i)] = {u.x, u.y, u.z, rims[size_t(i)].heat};
    }
    prog.use();
    prog.set("projection", sceneProjection(f));
    prog.set("rightDir", f.right);
    prog.set("upDir", f.up);
    prog.set("forwardDir", f.forward);
    prog.set("clockTime", float(f.time));
    prog.set("rimCount", count);
    glUniform4fv(prog.loc("rimCenterRad[0]"), count, centerRad[0].data());
    glUniform4fv(prog.loc("rimUpHeat[0]"), count, upHeat[0].data());
    prog.set("nearZ", f.nearZ);
    prog.set("lensDepth", lensDepth);
    prog.set("hasMedium", int(hasMedium));
    marine.bind(prog);
    glBindTextureUnit(0, sceneDepth);
    glBindTextureUnit(20, waterMask);
    glBindTextureUnit(21, waterFog);
    glBindVertexArray(vao);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    glEnable(GL_BLEND);
    glBlendFuncSeparate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO,
                        GL_ONE_MINUS_SRC_ALPHA);
    glDrawElementsInstanced(GL_TRIANGLES, indexCount, GL_UNSIGNED_SHORT, nullptr,
                            GLsizei(count * kShrimpPerRim));
    glDisable(GL_BLEND);
  }
};

} // namespace planet::ocean
