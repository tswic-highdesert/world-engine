#pragma once
#include "orbital_mining_ops.hpp"
#include "planet_voxel_mesh.hpp"
#include <GL/glew.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <vector>

namespace planet::orbital_ops {

inline constexpr char opsMeshVertex[] = R"GLSL(#version 460 core
layout(location=0) in vec3 inPos;
layout(location=1) in vec3 inNorm;
layout(location=2) in vec3 inAlbedo;
layout(location=3) in vec3 inPbr; // x=roughness, y=metallic, z=emissive

uniform mat4 vp;
uniform vec3 origin, basisX, basisY, basisZ;

out vec3 vEye;
out vec3 vNorm;
out vec3 vLocal;
out vec3 vAlbedo;
out vec3 vPbr;

void main() {
  mat3 basis = mat3(basisX, basisY, basisZ);
  vec3 worldRel = origin + basis * inPos;
  vEye = worldRel;
  vNorm = normalize(basis * inNorm);
  vLocal = inPos;
  vAlbedo = inAlbedo;
  vPbr = inPbr;
  gl_Position = vp * vec4(worldRel, 1.0);
}
)GLSL";

inline constexpr char opsMeshFragment[] = R"GLSL(#version 460 core
in vec3 vEye;
in vec3 vNorm;
in vec3 vLocal;
in vec3 vAlbedo;
in vec3 vPbr;

uniform vec3 sun;
uniform vec3 planetUp;
uniform vec3 sunColor;
uniform vec3 ambientSky;
uniform vec3 ambientGround;
uniform float cloudShadowWeight;
uniform float detailScale;

layout(location=0) out vec4 color;
layout(location=2) out vec4 materialAlbedo;

float hash31(vec3 p) {
  p = fract(p * vec3(0.1031, 0.11369, 0.13787));
  p += dot(p, p.yzx + 19.19);
  return fract((p.x + p.y) * p.z);
}

float vnoise(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  vec2 e = vec2(0.0, 1.0);
  return mix(
    mix(mix(hash31(i + e.xxx), hash31(i + e.yxx), f.x),
        mix(hash31(i + e.xyx), hash31(i + e.yyx), f.x), f.y),
    mix(mix(hash31(i + e.xxy), hash31(i + e.yxy), f.x),
        mix(hash31(i + e.xyy), hash31(i + e.yyy), f.x), f.y), f.z);
}

float fbm3(vec3 p) {
  float s = 0.0, a = 0.55;
  for (int i = 0; i < 3; ++i) {
    s += a * vnoise(p);
    p = p * 2.13 + vec3(7.3, -4.1, 3.7);
    a *= 0.48;
  }
  return s;
}

void main() {
  materialAlbedo = vec4(0.0);
  vec3 N = normalize(vNorm);
  vec3 V = normalize(-vEye);
  if (dot(N, V) < 0.0) N = -N;

  // Procedural micro-detail breaks up flat polygons without repeating tiles.
  vec3 q = vLocal * detailScale;
  float n0 = fbm3(q);
  float n1 = vnoise(q * 3.7 + vec3(4.2, -1.9, 6.1));
  vec3 grad = vec3(
    vnoise(q * 2.4 + vec3(0.15, 0.0, 0.0)) - vnoise(q * 2.4 - vec3(0.15, 0.0, 0.0)),
    vnoise(q * 2.4 + vec3(0.0, 0.15, 0.0)) - vnoise(q * 2.4 - vec3(0.0, 0.15, 0.0)),
    vnoise(q * 2.4 + vec3(0.0, 0.0, 0.15)) - vnoise(q * 2.4 - vec3(0.0, 0.0, 0.15)));
  float bumpAmp = mix(0.28, 0.08, vPbr.y);
  N = normalize(N - (grad - N * dot(grad, N)) * bumpAmp);

  vec3 albedo = vAlbedo * (0.82 + 0.34 * n0 + 0.08 * (n1 - 0.5));
  float rough = clamp(vPbr.x + (n0 - 0.5) * 0.18, 0.08, 0.96);
  float metal = clamp(vPbr.y, 0.0, 1.0);
  float emissive = max(0.0, vPbr.z);

  vec3 L = normalize(sun);
  vec3 H = normalize(L + V);
  float NdotL = max(dot(N, L), 0.0);
  float NdotV = max(dot(N, V), 0.001);
  float NdotH = max(dot(N, H), 0.0);
  float HdotV = max(dot(H, V), 0.0);

  // Cook-Torrance GGX specular
  float a = rough * rough;
  float a2 = a * a;
  float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
  float D = a2 / max(3.14159265 * denom * denom, 1e-5);
  float k = (rough + 1.0) * (rough + 1.0) * 0.125;
  float G = (NdotL / (NdotL * (1.0 - k) + k)) * (NdotV / (NdotV * (1.0 - k) + k));
  vec3 F0 = mix(vec3(0.04), albedo, metal);
  vec3 F = F0 + (1.0 - F0) * pow(1.0 - HdotV, 5.0);
  vec3 spec = (D * G * F) / max(4.0 * NdotL * NdotV, 0.001);
  vec3 kD = (1.0 - F) * (1.0 - metal);

  vec3 direct = (kD * albedo / 3.14159265 + spec) * sunColor * NdotL;

  // Hemispheric ambient: sky above, planet bounce below.
  float hemi = dot(N, normalize(planetUp)) * 0.5 + 0.5;
  vec3 envDiffuse = mix(ambientGround, ambientSky, hemi);
  vec3 R = reflect(-V, N);
  float reflHemi = dot(R, normalize(planetUp)) * 0.5 + 0.5;
  vec3 envSpec = mix(ambientGround * 1.4, ambientSky * 1.8, reflHemi) *
                 mix(vec3(0.04), albedo, metal) * (1.0 - rough * 0.72);
  vec3 ambient = kD * albedo * envDiffuse + envSpec * (0.45 + 0.55 * pow(1.0 - NdotV, 3.0));

  vec3 lit = direct + ambient + vAlbedo * emissive;
  color = vec4(lit, cloudShadowWeight);
}
)GLSL";

inline constexpr char opsFxVertex[] = R"GLSL(#version 460 core
struct FxSprite {
  vec4 posSize;   // xyz = eye-relative pos, w = radius/width
  vec4 dirParam;  // xyz = axis/stretch vector (world metres), w = seed/param
  vec4 colAlpha;  // rgb = HDR color, a = alpha/intensity
  vec4 meta;      // x = kind (0=glow, 1=capsule ribbon, 2=dust puff, 3=flare cross), y=softDepth, z=age01, w=extra
};
layout(std430, binding=11) readonly buffer OpsFxSprites { FxSprite sprites[]; };

uniform mat4 vp;
uniform vec3 right, up, forward;
uniform int offset;

out vec2 vUv;
out vec2 vRibbon;
out float vViewZ;
flat out vec4 vCol;
flat out vec4 vMeta;
flat out float vSpan;
flat out float vSeed;

void main() {
  vec2 corners[4] = vec2[](vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0), vec2(1.0, 1.0));
  FxSprite s = sprites[gl_InstanceID + offset];
  vUv = corners[gl_VertexID];
  vCol = s.colAlpha;
  vMeta = s.meta;
  vSeed = s.dirParam.w;
  vec3 p = s.posSize.xyz;
  float r = max(s.posSize.w, 0.001);
  vec3 longAxis = up;
  vec3 shortAxis = right;
  float stretch = 1.0;
  vSpan = 0.0;
  if (s.meta.x > 0.5 && s.meta.x < 1.5) {
    // Camera-facing capsule segment along dirParam.xyz
    vec3 seg = s.dirParam.xyz;
    vec3 proj = seg - forward * dot(forward, seg);
    float projLen = length(proj);
    if (projLen > 0.001) {
      longAxis = proj / projLen;
      shortAxis = normalize(cross(longAxis, forward));
    }
    vSpan = projLen * 0.5 / r;
    stretch = vSpan + 1.0;
  }
  vRibbon = vec2(vUv.x, vUv.y * stretch);
  p += r * (shortAxis * vUv.x + longAxis * vUv.y * stretch);
  vViewZ = dot(p, forward);
  gl_Position = vp * vec4(p, 1.0);
}
)GLSL";

inline constexpr char opsFxFragment[] = R"GLSL(#version 460 core
in vec2 vUv;
in vec2 vRibbon;
in float vViewZ;
flat in vec4 vCol;
flat in vec4 vMeta;
flat in float vSpan;
flat in float vSeed;

uniform float nearZ;
uniform vec3 sunInView;
layout(binding=0) uniform sampler2D depthMap;

out vec4 color;

float hash3(vec3 p) {
  p = fract(p * vec3(0.1031, 0.11369, 0.13787));
  p += dot(p, p.yxz + 19.19);
  return fract((p.x + p.y) * p.z);
}

float n3(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  vec2 o = vec2(0.0, 1.0);
  return mix(
    mix(mix(hash3(i), hash3(i + o.yxx), f.x), mix(hash3(i + o.xyx), hash3(i + o.yyx), f.x), f.y),
    mix(mix(hash3(i + o.xxy), hash3(i + o.yxy), f.x), mix(hash3(i + o.xyy), hash3(i + o.yyy), f.x), f.y), f.z);
}

void main() {
  float rawDepth = texelFetch(depthMap, ivec2(gl_FragCoord.xy), 0).r;
  float sceneZ = rawDepth > 0.0 ? (nearZ / max(rawDepth, 1e-9)) : 1e12;
  float delta = sceneZ - vViewZ;
  if (delta <= 0.0) discard;
  float soft = vMeta.y > 0.001 ? smoothstep(0.0, vMeta.y, delta) : 1.0;

  int kind = int(vMeta.x + 0.5);
  if (kind == 0) {
    // Radial HDR glow / spark / thruster core
    float d = length(vUv);
    if (d > 1.0) discard;
    float core = exp(-d * d * 5.2);
    float halo = exp(-d * 3.1) * (1.0 - smoothstep(0.55, 1.0, d));
    color = vec4(vCol.rgb * (core * 1.4 + halo * 0.45) * soft, vCol.a * halo * soft);
  } else if (kind == 1) {
    // Capsule plasma ribbon / laser beam / contrail segment
    float d = length(vec2(vRibbon.x, max(abs(vRibbon.y) - vSpan, 0.0)));
    if (d > 1.0) discard;
    float edge = 1.0 - smoothstep(0.35, 1.0, d);
    float core = exp(-d * d * mix(5.5, 11.0, vMeta.w));
    float sheath = exp(-d * d * 2.2) * edge;
    float turb = 0.84 + 0.32 * n3(vec3(vRibbon.x * 2.5, vRibbon.y * 0.65, vSeed));
    vec3 col = vCol.rgb * (core * 1.65 + sheath * 0.65) * turb;
    color = vec4(col * vCol.a * soft, vCol.a * sheath * soft);
  } else if (kind == 2) {
    // Volumetric dust / steam puff (alpha-blended)
    float r2 = dot(vUv, vUv);
    if (r2 > 1.0) discard;
    float sphere = 1.0 - r2;
    vec3 q = vec3(vUv * 2.4, vSeed);
    float b = 0.55 * n3(q) + 0.30 * n3(q * 2.2 + 3.1) + 0.15 * n3(q * 4.5 - 1.7);
    float dens = smoothstep(0.12, 0.72, sphere + 0.95 * (b - 0.52));
    float shade = clamp(0.52 + 0.45 * dot(vec3(vUv, sqrt(sphere)), sunInView) + 0.35 * (b - 0.5), 0.15, 1.25);
    float alpha = dens * smoothstep(0.0, 0.25, sphere) * vCol.a * soft;
    color = vec4(vCol.rgb * shade, alpha);
  } else {
    // Crisp 4-point optical beacon diffraction flare
    float d = length(vUv);
    if (d > 1.0) discard;
    float core = exp(-d * d * 28.0);
    float halo = exp(-d * 4.5) * 0.45;
    float spikeX = exp(-abs(vUv.y) * 26.0) * exp(-abs(vUv.x) * 3.0);
    float spikeY = exp(-abs(vUv.x) * 26.0) * exp(-abs(vUv.y) * 3.0);
    float flare = (core * 2.8 + halo + 0.9 * (spikeX + spikeY)) * (1.0 - smoothstep(0.7, 1.0, d));
    color = vec4(vCol.rgb * flare * vCol.a * soft, flare * soft);
  }
}
)GLSL";

struct MeshVertex {
  V3 pos;
  V3 norm;
  V3 albedo;
  V3 pbr; // rough, metal, emissive
};

struct GpuMesh {
  GLuint vao = 0, vbo = 0;
  GLsizei count = 0;

  void upload(const std::vector<MeshVertex> &verts) {
    clear();
    count = GLsizei(verts.size());
    if (count == 0)
      return;
    glCreateVertexArrays(1, &vao);
    glCreateBuffers(1, &vbo);
    glNamedBufferData(vbo, GLsizeiptr(verts.size() * sizeof(MeshVertex)),
                      verts.data(), GL_STATIC_DRAW);
    glVertexArrayVertexBuffer(vao, 0, vbo, 0, sizeof(MeshVertex));
    for (int i = 0; i < 4; ++i) {
      glEnableVertexArrayAttrib(vao, i);
      glVertexArrayAttribFormat(vao, i, 3, GL_FLOAT, GL_FALSE,
                                GLuint(i * sizeof(V3)));
      glVertexArrayAttribBinding(vao, i, 0);
    }
  }

  void clear() {
    if (vao) {
      glDeleteVertexArrays(1, &vao);
      vao = 0;
    }
    if (vbo) {
      glDeleteBuffers(1, &vbo);
      vbo = 0;
    }
    count = 0;
  }

  ~GpuMesh() { clear(); }
  GpuMesh() = default;
  GpuMesh(const GpuMesh &) = delete;
  GpuMesh &operator=(const GpuMesh &) = delete;
};

class OrbitalOpsRenderer {
  struct FxSprite {
    float px, py, pz, size;
    float dx, dy, dz, seed;
    float r, g, b, a;
    float kind, softDepth, age01, extra;
  };
  static_assert(sizeof(FxSprite) == 64);

  Program meshShader{opsMeshVertex, opsMeshFragment};
  Program fxShader{opsFxVertex, opsFxFragment};
  GpuMesh asteroidMesh;
  GpuMesh stationMesh;
  GpuMesh landingSiteMesh;
  GpuMesh podLandedMesh;
  GpuMesh podFlightMesh;
  GLuint fxVao = 0, fxSsbo = 0;
  std::vector<FxSprite> alphaBatch;
  std::vector<FxSprite> addBatch;

  static float hashF(float x, float y, float z) {
    double v = std::sin(double(x) * 12.9898 + double(y) * 78.233 +
                        double(z) * 37.719) *
               43758.5453;
    return float(v - std::floor(v));
  }

  static float smoothNoise3(V3 p) {
    V3 i{std::floor(p.x), std::floor(p.y), std::floor(p.z)};
    V3 f{p.x - i.x, p.y - i.y, p.z - i.z};
    f = {f.x * f.x * (3.f - 2.f * f.x), f.y * f.y * (3.f - 2.f * f.y),
         f.z * f.z * (3.f - 2.f * f.z)};
    auto h = [&](float dx, float dy, float dz) {
      return hashF(i.x + dx, i.y + dy, i.z + dz);
    };
    float c00 = h(0, 0, 0) * (1 - f.x) + h(1, 0, 0) * f.x;
    float c10 = h(0, 1, 0) * (1 - f.x) + h(1, 1, 0) * f.x;
    float c01 = h(0, 0, 1) * (1 - f.x) + h(1, 0, 1) * f.x;
    float c11 = h(0, 1, 1) * (1 - f.x) + h(1, 1, 1) * f.x;
    float c0 = c00 * (1 - f.y) + c10 * f.y;
    float c1 = c01 * (1 - f.y) + c11 * f.y;
    return c0 * (1 - f.z) + c1 * f.z;
  }

  static void pushQuad(std::vector<MeshVertex> &out, V3 a, V3 b, V3 c, V3 d,
                       V3 albedo, V3 pbr) {
    V3 n = unit(cross(b - a, c - a));
    out.push_back({a, n, albedo, pbr});
    out.push_back({b, n, albedo, pbr});
    out.push_back({c, n, albedo, pbr});
    out.push_back({a, n, albedo, pbr});
    out.push_back({c, n, albedo, pbr});
    out.push_back({d, n, albedo, pbr});
  }

  static void pushBox(std::vector<MeshVertex> &out, V3 centre, V3 half,
                      V3 albedo, V3 pbr) {
    V3 pts[8];
    for (int i = 0; i < 8; ++i)
      pts[i] = centre + V3{half.x * (i & 1 ? 1.f : -1.f),
                           half.y * (i & 2 ? 1.f : -1.f),
                           half.z * (i & 4 ? 1.f : -1.f)};
    const int f[6][4] = {{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4},
                         {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}};
    for (auto &q : f)
      pushQuad(out, pts[q[0]], pts[q[1]], pts[q[2]], pts[q[3]], albedo, pbr);
  }

  static void pushBeam(std::vector<MeshVertex> &out, V3 a, V3 b, float wx,
                       float wy, V3 albedo, V3 pbr) {
    V3 d = b - a;
    if (dot(d, d) < 1e-8f)
      return;
    V3 dir = unit(d);
    V3 ref = std::abs(dir.y) < 0.9f ? V3{0, 1, 0} : V3{1, 0, 0};
    V3 rx = unit(cross(dir, ref)) * wx;
    V3 ry = unit(cross(dir, rx)) * wy;
    V3 pts[8];
    for (int i = 0; i < 8; ++i)
      pts[i] = (i & 4 ? b : a) + rx * (i & 1 ? 1.f : -1.f) +
               ry * (i & 2 ? 1.f : -1.f);
    const int f[6][4] = {{0, 2, 3, 1}, {4, 5, 7, 6}, {0, 1, 5, 4},
                         {2, 6, 7, 3}, {0, 4, 6, 2}, {1, 3, 7, 5}};
    for (auto &q : f)
      pushQuad(out, pts[q[0]], pts[q[1]], pts[q[2]], pts[q[3]], albedo, pbr);
  }

  // Oriented frustum/cylinder along local +Y (or arbitrary axis if rotated).
  static void pushFrustumY(std::vector<MeshVertex> &out, V3 baseCenter,
                           float rBottom, float rTop, float height, int sides,
                           V3 albedo, V3 pbr, bool capBottom = true,
                           bool capTop = true) {
    for (int i = 0; i < sides; ++i) {
      float a0 = float(2.0 * pi * i / sides);
      float a1 = float(2.0 * pi * (i + 1) / sides);
      V3 b0 = baseCenter + V3{rBottom * std::cos(a0), 0.f, rBottom * std::sin(a0)};
      V3 b1 = baseCenter + V3{rBottom * std::cos(a1), 0.f, rBottom * std::sin(a1)};
      V3 t0 = baseCenter + V3{rTop * std::cos(a0), height, rTop * std::sin(a0)};
      V3 t1 = baseCenter + V3{rTop * std::cos(a1), height, rTop * std::sin(a1)};
      pushQuad(out, b0, b1, t1, t0, albedo, pbr);
      if (capTop && rTop > 1e-4f) {
        V3 cTop = baseCenter + V3{0.f, height, 0.f};
        V3 n{0.f, 1.f, 0.f};
        out.push_back({cTop, n, albedo, pbr});
        out.push_back({t0, n, albedo, pbr});
        out.push_back({t1, n, albedo, pbr});
      }
      if (capBottom && rBottom > 1e-4f) {
        V3 cBot = baseCenter;
        V3 n{0.f, -1.f, 0.f};
        out.push_back({cBot, n, albedo, pbr});
        out.push_back({b1, n, albedo, pbr});
        out.push_back({b0, n, albedo, pbr});
      }
    }
  }

  void buildAsteroidMesh(const AsteroidMiningOp &op) {
    // Subdivide icosahedron 5 times -> 20,480 crisp triangles.
    const float g = 1.61803399f;
    std::vector<V3> verts = {
        unit({-1, g, 0}),  unit({1, g, 0}),  unit({-1, -g, 0}), unit({1, -g, 0}),
        unit({0, -1, g}),  unit({0, 1, g}),  unit({0, -1, -g}), unit({0, 1, -g}),
        unit({g, 0, -1}),  unit({g, 0, 1}),  unit({-g, 0, -1}), unit({-g, 0, 1})};
    std::vector<std::array<uint32_t, 3>> tris = {
        {0, 11, 5}, {0, 5, 1},  {0, 1, 7},  {0, 7, 10}, {0, 10, 11},
        {1, 5, 9},  {5, 11, 4}, {11, 10, 2},{10, 7, 6}, {7, 1, 8},
        {3, 9, 4},  {3, 4, 2},  {3, 2, 6},  {3, 6, 8},  {3, 8, 9},
        {4, 9, 5},  {2, 4, 11}, {6, 2, 10}, {8, 6, 7},  {9, 8, 1}};
    for (int iter = 0; iter < 5; ++iter) {
      std::map<uint64_t, uint32_t> midCache;
      auto midpoint = [&](uint32_t a, uint32_t b) {
        uint64_t key = (uint64_t(std::min(a, b)) << 32) | std::max(a, b);
        auto it = midCache.find(key);
        if (it != midCache.end())
          return it->second;
        uint32_t idx = uint32_t(verts.size());
        verts.push_back(unit(verts[a] + verts[b]));
        midCache[key] = idx;
        return idx;
      };
      std::vector<std::array<uint32_t, 3>> next;
      next.reserve(tris.size() * 4);
      for (auto &t : tris) {
        uint32_t ab = midpoint(t[0], t[1]);
        uint32_t bc = midpoint(t[1], t[2]);
        uint32_t ca = midpoint(t[2], t[0]);
        next.push_back({t[0], ab, ca});
        next.push_back({t[1], bc, ab});
        next.push_back({t[2], ca, bc});
        next.push_back({ab, bc, ca});
      }
      tris.swap(next);
    }

    // Displace each vertex with irregular metallic asteroid relief + terraced mining pits.
    std::vector<V3> displaced(verts.size());
    std::vector<V3> albedos(verts.size());
    std::vector<V3> pbrs(verts.size());
    for (size_t i = 0; i < verts.size(); ++i) {
      V3 n = verts[i];
      // Elongated triaxial M-type metallic asteroid body.
      V3 ell{n.x * 1.16f, n.y * 0.90f, n.z * 0.84f};
      float n1 = smoothNoise3(n * 2.4f + V3{3.1f, -1.7f, 2.3f}) - 0.5f;
      float n2 = smoothNoise3(n * 5.6f + V3{-4.2f, 6.1f, -2.8f}) - 0.5f;
      float n3 = smoothNoise3(n * 13.0f + V3{8.4f, 1.2f, -5.5f}) - 0.5f;
      float ridge = 1.f - std::abs(2.f * smoothNoise3(n * 3.8f + V3{1.4f, 4.7f, -3.2f}) - 1.f);
      float baseR = float(op.radiusM) * (1.0f + 0.16f * n1 + 0.065f * n2 + 0.025f * n3 + 0.055f * ridge * ridge);

      // Natural minor impact dimples away from excavation pits.
      float crater = 0.f;
      const V3 impactDirs[3] = {unit({-0.72f, 0.52f, -0.45f}),
                                unit({-0.25f, -0.82f, 0.51f}),
                                unit({0.18f, -0.55f, -0.81f})};
      for (int c = 0; c < 3; ++c) {
        float ang = std::acos(std::clamp(dot(n, impactDirs[c]), -1.f, 1.f));
        float u = ang / (0.28f + 0.06f * c);
        if (u < 1.2f) {
          float bowl = u < 1.f ? (1.f - u * u) : 0.f;
          float rim = std::exp(-std::pow((u - 1.0f) / 0.14f, 2.f));
          crater += float(op.radiusM) * (-0.07f * bowl + 0.018f * rim);
        }
      }

      // Terraced industrial mining excavation pits from AsteroidMiningOp::scars.
      Axis localDir = normalized(Axis{n.x, n.y, n.z});
      double pitDepth = 0.0, pitRim = 0.0, pitMask = 0.0, benchEdge = 0.0;
      for (const auto &s : op.scars) {
        auto eval = evaluateTerracedPit(localDir, s);
        pitDepth += eval.depthM;
        pitRim += eval.rimLiftM;
        pitMask = std::max(pitMask, eval.floorMask);
        benchEdge = std::max(benchEdge, eval.benchEdge);
      }

      float rFinal = std::max(float(op.radiusM) * 0.25f,
                              baseR + crater + float(pitRim - pitDepth));
      displaced[i] = ell * rFinal;

      // Material: dark weathered iron-chondrite regolith outside; freshly cut gleaming
      // nickel-iron strata + warm pyrite mineral bands + incandescent laser cut seams inside!
      float vein = smoothNoise3(n * 9.5f + V3{2.1f, -3.4f, 5.2f});
      V3 outerRock = V3{0.15f, 0.142f, 0.138f} * (0.78f + 0.45f * (n2 + 0.5f));
      V3 rawNickel = V3{0.44f, 0.46f, 0.50f} * (0.76f + 0.48f * vein) +
                     V3{0.14f, 0.09f, 0.03f} * std::max(0.f, vein - 0.55f);
      float m = float(pitMask);
      float e = float(benchEdge);
      V3 col = outerRock * (1.f - m) + rawNickel * m;
      col = col + V3{0.08f, 0.08f, 0.09f} * (e * m);
      float rough = 0.85f * (1.f - m) + (0.28f + 0.18f * (1.f - vein)) * m;
      float metal = 0.22f * (1.f - m) + (0.86f - 0.12f * e) * m;
      float glow = 0.f;
      // Glowing molten thermal cut seam near the active bottom bench of the primary pit.
      if (!op.scars.empty()) {
        double cosP = std::clamp(inner(localDir, normalized(op.scars.front().localDir)), -1.0, 1.0);
        double angP = std::acos(cosP) / std::max(0.01, op.scars.front().angularRadiusRad);
        if (angP < 0.28) {
          float seam = std::exp(-std::pow(float(angP - 0.16) / 0.045f, 2.f)) *
                       (0.45f + 0.55f * smoothNoise3(n * 22.f));
          if (seam > 0.25f) {
            col = col * (1.f - seam) + V3{1.0f, 0.36f, 0.07f} * seam;
            glow = seam * 5.2f;
          }
        }
      }
      albedos[i] = col;
      pbrs[i] = {rough, metal, glow};
    }

    // Compute smooth-blended vertex normals (crisp on terraced walls).
    std::vector<V3> normals(verts.size(), V3{0, 0, 0});
    for (auto &t : tris) {
      V3 p0 = displaced[t[0]], p1 = displaced[t[1]], p2 = displaced[t[2]];
      V3 fn = cross(p1 - p0, p2 - p0);
      normals[t[0]] = normals[t[0]] + fn;
      normals[t[1]] = normals[t[1]] + fn;
      normals[t[2]] = normals[t[2]] + fn;
    }
    for (auto &n : normals)
      n = unit(n);

    std::vector<MeshVertex> out;
    out.reserve(tris.size() * 3);
    for (auto &t : tris) {
      for (int k = 0; k < 3; ++k) {
        uint32_t idx = t[k];
        out.push_back({displaced[idx], normals[idx], albedos[idx], pbrs[idx]});
      }
    }
    asteroidMesh.upload(out);
  }

  void buildStationMesh(const AsteroidMiningOp &op) {
    // Built in asteroid-local frame: station hovers right outside the primary pit normal (+X-biased),
    // connected by 4 heavy anchor tethers straight into the asteroid rock!
    std::vector<MeshVertex> m;
    V3 hullDark{0.18f, 0.20f, 0.22f}, hullLight{0.58f, 0.60f, 0.63f};
    V3 foilGold{0.78f, 0.56f, 0.14f}, solarBlue{0.05f, 0.11f, 0.24f};
    V3 hazardOrange{0.82f, 0.32f, 0.05f}, cyanEmit{0.20f, 0.82f, 1.0f};
    V3 amberEmit{1.0f, 0.52f, 0.12f};
    V3 pbrHull{0.34f, 0.82f, 0.f}, pbrCeramic{0.48f, 0.12f, 0.f};
    V3 pbrGold{0.24f, 0.92f, 0.f}, pbrSolar{0.18f, 0.65f, 0.f};
    V3 pbrCyan{0.2f, 0.1f, 4.8f}, pbrAmber{0.2f, 0.1f, 4.2f};

    Axis pitAxis = op.scars.empty() ? Axis{0.84, 0.36, 0.41}
                                    : normalized(op.scars.front().localDir);
    V3 up = pitAxis.render();
    V3 east = unit(cross(up, std::abs(up.z) < 0.85f ? V3{0, 0, 1} : V3{1, 0, 0}));
    V3 north = cross(up, east);
    auto toAst = [&](float x, float y, float z) {
      // y = distance along pitAxis from asteroid centre; x = east; z = north.
      return up * y + east * x + north * z;
    };

    float stDist = float(op.radiusM) + 112.f; // hovering 112 m above rim

    // 1) Central octagonal industrial refinery & centrifuge counterweight ring.
    const int segs = 24;
    for (int i = 0; i < segs; ++i) {
      float a0 = float(2.0 * pi * i / segs);
      float a1 = float(2.0 * pi * (i + 1) / segs);
      float rRing = 48.f;
      V3 p0 = toAst(rRing * std::cos(a0), stDist, rRing * std::sin(a0));
      V3 p1 = toAst(rRing * std::cos(a1), stDist, rRing * std::sin(a1));
      pushBeam(m, p0, p1, 3.6f, 2.8f, i % 3 == 0 ? hullLight : hullDark, pbrHull);
      V3 q0 = toAst((rRing - 5.5f) * std::cos(a0), stDist - 3.f, (rRing - 5.5f) * std::sin(a0));
      V3 q1 = toAst((rRing - 5.5f) * std::cos(a1), stDist - 3.f, (rRing - 5.5f) * std::sin(a1));
      pushBeam(m, q0, q1, 1.4f, 1.4f, i % 4 == 0 ? foilGold : hullDark,
               i % 4 == 0 ? pbrGold : pbrHull);
      if (i % 4 == 0) {
        // Radial spoke truss from hub to outer counterweight ring.
        V3 hub = toAst(11.f * std::cos(a0), stDist, 11.f * std::sin(a0));
        pushBeam(m, hub, p0, 1.9f, 2.1f, hullLight, pbrHull);
        pushBeam(m, toAst(11.f * std::cos(a0), stDist + 10.f, 11.f * std::sin(a0)),
                 p0, 1.1f, 1.1f, hullDark, pbrHull);
        // Illuminated ring navigation light pod.
        pushBeam(m, toAst((rRing + 4.f) * std::cos(a0), stDist, (rRing + 4.f) * std::sin(a0)),
                 toAst((rRing + 6.5f) * std::cos(a0), stDist, (rRing + 6.5f) * std::sin(a0)),
                 1.4f, 1.4f, i % 8 == 0 ? cyanEmit : amberEmit,
                 i % 8 == 0 ? pbrCyan : pbrAmber);
      }
    }

    // 2) Core refinery drum, ore silos, and gold foil reactor core.
    pushBeam(m, toAst(0, stDist - 24.f, 0), toAst(0, stDist + 34.f, 0), 11.f, 11.f,
             hullDark, pbrHull);
    pushBeam(m, toAst(0, stDist - 6.f, 0), toAst(0, stDist + 14.f, 0), 13.5f, 13.5f,
             foilGold, pbrGold);
    pushBeam(m, toAst(0, stDist - 28.f, 0), toAst(0, stDist - 22.f, 0), 7.5f, 7.5f,
             hazardOrange, pbrCeramic);
    // 4 cylindrical ore-silo drums clustered around the spine.
    for (int k = 0; k < 4; ++k) {
      float ang = float(k * pi * 0.5 + pi * 0.25);
      float sx = 17.5f * std::cos(ang), sz = 17.5f * std::sin(ang);
      pushBeam(m, toAst(sx, stDist - 14.f, sz), toAst(sx, stDist + 18.f, sz),
               5.2f, 5.2f, k % 2 == 0 ? hullLight : hullDark, pbrHull);
      pushBeam(m, toAst(sx, stDist + 16.f, sz), toAst(sx, stDist + 19.f, sz),
               5.5f, 5.5f, hazardOrange, pbrCeramic);
    }

    // 3) Twin massive solar & thermal radiator wings spanning +/- 125 m along east.
    for (float side : {-1.f, 1.f}) {
      V3 root = toAst(side * 46.f, stDist + 12.f, 0.f);
      V3 tip = toAst(side * 136.f, stDist + 18.f, 0.f);
      pushBeam(m, root, tip, 1.8f, 1.8f, hullLight, pbrHull);
      for (int p = 0; p < 6; ++p) {
        float t0 = 0.08f + p * 0.15f;
        float xMid = side * (46.f + (136.f - 46.f) * (t0 + 0.06f));
        float yMid = stDist + 12.f + 6.f * (t0 + 0.06f);
        pushBeam(m, toAst(xMid, yMid, -22.f), toAst(xMid, yMid, -2.5f),
                 5.2f, 0.55f, solarBlue, pbrSolar);
        pushBeam(m, toAst(xMid, yMid, 2.5f), toAst(xMid, yMid, 22.f),
                 5.2f, 0.55f, solarBlue, pbrSolar);
      }
    }

    // 4) Electromagnetic Mass-Driver Ore Dispatch Rail extending +north (128 m long).
    V3 railBase = toAst(0.f, stDist + 24.f, 14.f);
    V3 railTip = toAst(0.f, stDist + 26.f, 138.f);
    pushBeam(m, railBase + east * 4.f, railTip + east * 3.f, 1.4f, 1.8f, hullLight, pbrHull);
    pushBeam(m, railBase - east * 4.f, railTip - east * 3.f, 1.4f, 1.8f, hullLight, pbrHull);
    for (int r = 0; r < 11; ++r) {
      float f = float(r) / 10.f;
      V3 c = railBase * (1.f - f) + railTip * f;
      pushBeam(m, c - east * 5.2f, c + east * 5.2f, 1.2f, 2.2f,
               r % 2 == 0 ? cyanEmit : hullDark, r % 2 == 0 ? pbrCyan : pbrHull);
    }

    // 5) Forward laser-cutter emitter pylon aimed directly into the asteroid pit.
    pushBeam(m, toAst(0.f, stDist - 26.f, 0.f), toAst(0.f, stDist - 46.f, 0.f),
             3.2f, 3.2f, hullDark, pbrHull);
    pushBeam(m, toAst(0.f, stDist - 46.f, 0.f), toAst(0.f, stDist - 52.f, 0.f),
             4.0f, 4.0f, cyanEmit, pbrCyan);

    // 6) Four heavy tensioned orbital anchor tethers anchored straight into the asteroid pit rim!
    for (int k = 0; k < 4; ++k) {
      float ang = float(k * pi * 0.5 + 0.35);
      V3 stAnchor = toAst(44.f * std::cos(ang), stDist - 3.f, 44.f * std::sin(ang));
      // Rim anchor planted slightly inside the rock crust around pit perimeter.
      Axis rimDir = normalized(pitAxis * std::cos(0.62) +
                               (Axis{east.x, east.y, east.z} * std::cos(ang) +
                                Axis{north.x, north.y, north.z} * std::sin(ang)) *
                                   std::sin(0.62));
      V3 n = rimDir.render();
      V3 rockAnchor = V3{n.x * 1.16f, n.y * 0.90f, n.z * 0.84f} * (float(op.radiusM) * 0.94f);
      // Heavy multi-strand cable
      pushBeam(m, stAnchor, rockAnchor, 0.65f, 0.65f, hullLight, pbrHull);
      // Anchor clamp pylon bolted to the rock
      V3 pylonTop = rockAnchor + unit(stAnchor - rockAnchor) * 11.f;
      pushBeam(m, rockAnchor - unit(stAnchor - rockAnchor) * 6.f, pylonTop,
               3.4f, 3.4f, hazardOrange, pbrCeramic);
      pushBeam(m, pylonTop, pylonTop + unit(stAnchor - rockAnchor) * 2.5f,
               2.2f, 2.2f, amberEmit, pbrAmber);
    }

    // 7) Orbital Ore Hauler tug manoeuvring beside the silo dock.
    V3 hOrigin = toAst(-34.f, stDist - 34.f, 38.f);
    pushBeam(m, hOrigin - north * 14.f, hOrigin + north * 14.f, 4.8f, 4.2f, hullLight, pbrHull);
    pushBeam(m, hOrigin - east * 7.5f - north * 6.f, hOrigin - east * 7.5f + north * 8.f,
             3.1f, 3.1f, hazardOrange, pbrCeramic);
    pushBeam(m, hOrigin + east * 7.5f - north * 6.f, hOrigin + east * 7.5f + north * 8.f,
             3.1f, 3.1f, foilGold, pbrGold);
    pushBeam(m, hOrigin - north * 14.f, hOrigin - north * 17.f, 3.2f, 3.2f, cyanEmit, pbrCyan);

    stationMesh.upload(m);
  }

  void buildPodMeshes() {
    auto buildPod = [&](bool deployedLegs) {
      std::vector<MeshVertex> m;
      V3 heatshield{0.075f, 0.072f, 0.070f};
      V3 scorchedRim{0.14f, 0.11f, 0.085f};
      V3 titanium{0.50f, 0.52f, 0.55f};
      V3 darkFrame{0.16f, 0.18f, 0.20f};
      V3 hazardBand{0.86f, 0.34f, 0.05f};
      V3 cyanStripe{0.18f, 0.85f, 1.0f};
      V3 pbrChar{0.86f, 0.14f, 0.f};
      V3 pbrTi{0.32f, 0.86f, 0.f};
      V3 pbrPaint{0.44f, 0.15f, 0.f};
      V3 pbrGlow{0.2f, 0.1f, 4.5f};

      float baseY = deployedLegs ? 0.95f : 0.0f;
      // Blunt ablative carbon-phenolic heatshield cone at bottom
      pushFrustumY(m, {0, baseY - 0.15f, 0}, 1.35f, 1.78f, 0.65f, 16, heatshield, pbrChar);
      pushFrustumY(m, {0, baseY + 0.50f, 0}, 1.78f, 1.66f, 0.30f, 16, scorchedRim, pbrChar);
      // Brushed titanium cylindrical ore canister hull
      pushFrustumY(m, {0, baseY + 0.80f, 0}, 1.62f, 1.56f, 2.35f, 16, titanium, pbrTi);
      // Hazard thermal band + emissive telemetry status band
      pushFrustumY(m, {0, baseY + 1.45f, 0}, 1.64f, 1.63f, 0.42f, 16, hazardBand, pbrPaint, false, false);
      pushFrustumY(m, {0, baseY + 2.65f, 0}, 1.59f, 1.58f, 0.14f, 16, cyanStripe, pbrGlow, false, false);
      // Upper tapered aerodynamic shroud + grapple ring
      pushFrustumY(m, {0, baseY + 3.15f, 0}, 1.56f, 0.92f, 1.05f, 16, darkFrame, pbrTi);
      pushFrustumY(m, {0, baseY + 4.20f, 0}, 0.92f, 0.45f, 0.40f, 12, titanium, pbrTi);

      // 4 exterior structural ribs + retro-braking thruster pods + deployed landing legs
      for (int i = 0; i < 4; ++i) {
        float a = float(i * pi * 0.5 + pi * 0.25);
        float c = std::cos(a), s = std::sin(a);
        // External structural rib
        pushBeam(m, {1.58f * c, baseY + 0.80f, 1.58f * s},
                 {1.52f * c, baseY + 3.15f, 1.52f * s}, 0.14f, 0.14f, darkFrame, pbrTi);
        // Retro-rocket thruster nozzle housing near shoulder
        pushBeam(m, {1.45f * c, baseY + 3.45f, 1.45f * s},
                 {1.82f * c, baseY + 2.75f, 1.82f * s}, 0.24f, 0.24f, darkFrame, pbrTi);
        if (deployedLegs) {
          // Deployed hydraulic landing leg + footpad seated solidly at y = 0!
          V3 hip{1.55f * c, baseY + 0.95f, 1.55f * s};
          V3 upper{1.48f * c, baseY + 1.95f, 1.48f * s};
          V3 foot{2.65f * c, 0.08f, 2.65f * s};
          pushBeam(m, hip, foot, 0.14f, 0.14f, darkFrame, pbrTi);
          pushBeam(m, upper, foot + V3{-0.25f * c, 0.35f, -0.25f * s}, 0.09f, 0.09f, titanium, pbrTi);
          pushFrustumY(m, {foot.x, -0.20f, foot.z}, 0.48f, 0.40f, 0.30f, 8, darkFrame, pbrTi);
        }
      }
      return m;
    };
    podLandedMesh.upload(buildPod(true));
    podFlightMesh.upload(buildPod(false));
  }

  void buildLandingSiteMesh(const SurfaceDeliverySite &site) {
    // Built in landing-site local tangent frame: X = east, Y = up, Z = north.
    // Pad deck sits cleanly at y = +1.8 m with a solid battered concrete foundation skirt
    // down to y = -5.5 m so terrain undulations never poke through the deck!
    std::vector<MeshVertex> m;
    V3 concrete{0.27f, 0.265f, 0.255f}, concreteDark{0.14f, 0.142f, 0.148f};
    V3 steel{0.23f, 0.25f, 0.28f}, steelLight{0.48f, 0.50f, 0.53f};
    V3 hazardYellow{0.86f, 0.54f, 0.06f}, hazardOrange{0.80f, 0.27f, 0.05f};
    V3 oreDark{0.14f, 0.145f, 0.16f}, oreGlint{0.34f, 0.36f, 0.40f};
    V3 cyanLight{0.22f, 0.88f, 1.0f}, amberLight{1.0f, 0.58f, 0.10f};
    V3 pbrConc{0.88f, 0.05f, 0.f}, pbrSteel{0.34f, 0.84f, 0.f};
    V3 pbrPaint{0.62f, 0.08f, 0.f}, pbrOre{0.36f, 0.78f, 0.f};
    V3 pbrCyan{0.18f, 0.1f, 5.2f}, pbrAmber{0.18f, 0.1f, 4.6f};

    const float deckY = 2.25f;
    float padR = float(site.padRadiusM);
    // 1) Heavy reinforced octagonal blast-concrete landing pad + battered retaining foundation skirt.
    pushFrustumY(m, {0, -5.5f, 0}, padR + 7.0f, padR + 1.4f, 5.5f + deckY - 0.15f, 8, concreteDark, pbrConc);
    pushFrustumY(m, {0, deckY - 0.15f, 0}, padR + 0.6f, padR, 0.22f, 8, concrete, pbrConc);
    // Scorched central landing blast circle
    pushFrustumY(m, {0, deckY + 0.07f, 0}, padR * 0.62f, padR * 0.60f, 0.04f, 20, concreteDark, pbrConc);
    // Access ramp leading up onto the pad on the south-west edge
    pushBeam(m, {-4.f, -0.8f, -padR - 4.5f}, {-4.f, deckY - 0.05f, -padR + 1.5f}, 3.6f, 0.45f, concreteDark, pbrConc);
    // Painted amber crosshair & hazard perimeter segments
    for (int i = 0; i < 4; ++i) {
      float a = float(i * pi * 0.5);
      float c = std::cos(a), s = std::sin(a);
      pushBeam(m, {c * 3.5f, deckY + 0.11f, s * 3.5f},
               {c * (padR * 0.56f), deckY + 0.11f, s * (padR * 0.56f)},
               0.42f, 0.03f, hazardYellow, pbrPaint);
    }
    for (int i = 0; i < 8; ++i) {
      float a0 = float(2.0 * pi * i / 8.0 + pi / 8.0);
      float a1 = float(2.0 * pi * (i + 1) / 8.0 + pi / 8.0);
      float rEdge = padR * 0.87f;
      V3 e0{rEdge * std::cos(a0), deckY + 0.11f, rEdge * std::sin(a0)};
      V3 e1{rEdge * std::cos(a1), deckY + 0.11f, rEdge * std::sin(a1)};
      pushBeam(m, e0, e1, 0.48f, 0.04f, i % 2 == 0 ? hazardYellow : steel, pbrPaint);
      // Perimeter approach light bollard + glowing lamp head
      V3 bPos{(padR - 0.8f) * std::cos(a0), deckY + 0.06f, (padR - 0.8f) * std::sin(a0)};
      pushFrustumY(m, bPos, 0.42f, 0.32f, 1.30f, 6, steel, pbrSteel);
      pushFrustumY(m, bPos + V3{0, 1.30f, 0}, 0.28f, 0.28f, 0.36f, 6,
                   i % 2 == 0 ? amberLight : cyanLight,
                   i % 2 == 0 ? pbrAmber : pbrCyan);
    }

    // 2) Delivery Guidance & Telemetry Beacon Tower (at east=-15.5, north=10.5, full height visible in frame!).
    V3 tBase{-15.5f, deckY, 10.5f};
    pushBox(m, tBase + V3{0, -2.5f, 0}, {3.8f, 2.8f, 3.8f}, concreteDark, pbrConc);
    float towerH = 19.5f;
    V3 legs[4] = {{-2.2f, 0.f, -2.2f}, {2.2f, 0.f, -2.2f},
                  {2.2f, 0.f, 2.2f}, {-2.2f, 0.f, 2.2f}};
    for (int i = 0; i < 4; ++i) {
      V3 bot = tBase + legs[i] + V3{0, 0.1f, 0};
      V3 top = tBase + legs[i] * 0.40f + V3{0, towerH, 0};
      pushBeam(m, bot, top, 0.22f, 0.22f, steelLight, pbrSteel);
    }
    const int bays = 5;
    for (int b = 0; b < bays; ++b) {
      float f0 = float(b) / bays, f1 = float(b + 1) / bays;
      float s0 = 1.f - 0.60f * f0, s1 = 1.f - 0.60f * f1;
      float y0 = 0.1f + towerH * f0, y1 = 0.1f + towerH * f1;
      for (int i = 0; i < 4; ++i) {
        int j = (i + 1) % 4;
        V3 p00 = tBase + legs[i] * s0 + V3{0, y0, 0};
        V3 p10 = tBase + legs[j] * s0 + V3{0, y0, 0};
        V3 p01 = tBase + legs[i] * s1 + V3{0, y1, 0};
        V3 p11 = tBase + legs[j] * s1 + V3{0, y1, 0};
        pushBeam(m, p00, p10, 0.13f, 0.13f, b % 2 == 0 ? hazardOrange : steel, pbrSteel);
        pushBeam(m, p00, p11, 0.09f, 0.09f, steel, pbrSteel);
        pushBeam(m, p10, p01, 0.09f, 0.09f, steel, pbrSteel);
      }
    }
    // Beacon head platform, telemetry dish & glowing optical guidance beacon
    V3 head = tBase + V3{0, towerH, 0};
    pushBox(m, head + V3{0, 0.45f, 0}, {1.9f, 0.38f, 1.9f}, steel, pbrSteel);
    pushFrustumY(m, head + V3{0, 0.83f, 0}, 1.05f, 1.05f, 1.65f, 12, cyanLight, pbrCyan);
    pushFrustumY(m, head + V3{0, 2.48f, 0}, 1.15f, 0.30f, 0.95f, 12, steelLight, pbrSteel);
    // Telemetry dish aimed skyward toward orbital approach corridor
    pushBeam(m, head + V3{1.5f, -3.2f, 0.f}, head + V3{3.3f, -1.6f, 0.f}, 0.22f, 0.22f, steel, pbrSteel);
    pushFrustumY(m, head + V3{3.3f, -1.8f, 0.f}, 0.55f, 2.05f, 0.80f, 12, steelLight, pbrSteel);
    // Tower telemetry operations shelter at base with framed windows & roof vents
    pushBox(m, tBase + V3{4.8f, 1.65f, -1.2f}, {2.6f, 1.65f, 2.3f}, steelLight, pbrSteel);
    pushBox(m, tBase + V3{4.8f, 3.45f, -1.2f}, {2.75f, 0.18f, 2.45f}, steel, pbrSteel);
    pushBox(m, tBase + V3{4.8f, 2.05f, -3.55f}, {1.5f, 0.48f, 0.10f}, cyanLight, pbrCyan);

    // 3) Industrial Unloading Gantry Crane & Ore Conveyor Boom (east=+13.5, north=+7.5).
    V3 gBase{13.5f, deckY, 7.5f};
    pushBox(m, gBase + V3{0, -2.5f, 0}, {5.6f, 2.6f, 4.8f}, concreteDark, pbrConc);
    for (float side : {-4.4f, 4.4f}) {
      pushBeam(m, gBase + V3{side, 0.1f, -3.6f}, gBase + V3{side, 12.2f, 0.f}, 0.38f, 0.38f, hazardOrange, pbrSteel);
      pushBeam(m, gBase + V3{side, 0.1f, 3.6f}, gBase + V3{side, 12.2f, 0.f}, 0.38f, 0.38f, hazardOrange, pbrSteel);
      // Horizontal & diagonal A-frame bracing
      pushBeam(m, gBase + V3{side, 4.5f, -2.2f}, gBase + V3{side, 4.5f, 2.2f}, 0.20f, 0.20f, steel, pbrSteel);
      pushBeam(m, gBase + V3{side, 8.2f, -1.1f}, gBase + V3{side, 8.2f, 1.1f}, 0.18f, 0.18f, steel, pbrSteel);
      pushBeam(m, gBase + V3{side, 0.1f, -3.6f}, gBase + V3{side, 4.5f, 2.2f}, 0.14f, 0.14f, steelLight, pbrSteel);
    }
    // Overhead truss bridge girder + hoist trolley
    pushBeam(m, gBase + V3{-5.8f, 12.2f, 0.f}, gBase + V3{5.8f, 12.2f, 0.f}, 0.55f, 0.72f, hazardYellow, pbrPaint);
    pushBeam(m, gBase + V3{-5.4f, 13.1f, 0.f}, gBase + V3{5.4f, 13.1f, 0.f}, 0.25f, 0.22f, steel, pbrSteel);
    pushBox(m, gBase + V3{-1.2f, 11.4f, 0.f}, {1.1f, 0.55f, 0.85f}, steel, pbrSteel);
    pushBeam(m, gBase + V3{-1.2f, 11.0f, 0.f}, gBase + V3{-1.2f, 7.6f, 0.f}, 0.08f, 0.08f, steelLight, pbrSteel);
    // Ore intake hopper & angled steel conveyor boom dumping onto the metallic ore stockpile!
    pushFrustumY(m, gBase + V3{0.2f, 3.8f, -1.2f}, 1.35f, 3.1f, 2.8f, 8, steel, pbrSteel);
    V3 convStart = gBase + V3{0.2f, 4.0f, -2.0f};
    V3 convEnd{14.2f, deckY + 7.2f, -5.8f};
    pushBeam(m, convStart, convEnd, 0.85f, 0.42f, steel, pbrSteel);
    pushBeam(m, convStart + V3{0, 0.55f, 0}, convEnd + V3{0, 0.55f, 0}, 0.92f, 0.12f, hazardOrange, pbrSteel);
    pushBeam(m, {14.2f, -1.5f, -5.8f}, {14.2f, deckY + 7.0f, -5.8f}, 0.30f, 0.30f, steelLight, pbrSteel);
    pushBeam(m, {12.5f, -1.5f, -5.8f}, {14.2f, deckY + 6.8f, -5.8f}, 0.18f, 0.18f, steel, pbrSteel);

    // 4) Prominent Unobstructed Accumulated Metallic Ore Stockpile (scaled by deliveredTonnes!).
    float massScale = float(std::clamp(std::cbrt(std::max(100.0, site.deliveredTonnes) / 850.0), 0.72, 2.0));
    struct Mound { float ex, nz, r, h; };
    const Mound mounds[4] = {
        {14.2f, -6.2f, 7.2f * massScale, 5.1f * massScale},
        {20.0f, -2.0f, 5.6f * massScale, 3.8f * massScale},
        {10.8f, -11.4f, 4.9f * massScale, 3.2f * massScale},
        {18.8f, -10.8f, 4.8f * massScale, 3.1f * massScale},
    };
    for (int mi = 0; mi < 4; ++mi) {
      auto &md = mounds[mi];
      const int rings = 10, spokes = 24;
      std::vector<V3> ringPts((rings + 1) * spokes);
      for (int r = 0; r <= rings; ++r) {
        float f = float(r) / rings;
        for (int s = 0; s < spokes; ++s) {
          float ang = float(2.0 * pi * s / spokes);
          float jit = 0.86f + 0.28f * hashF(float(mi * 17 + r), float(s), 3.1f);
          float rad = md.r * (1.f - f) * (r == rings ? 0.f : jit);
          float h = (r == 0 ? -2.2f : deckY - 0.15f + md.h * std::pow(f, 0.82f) * (0.90f + 0.20f * hashF(float(s), float(mi), float(r))));
          ringPts[size_t(r * spokes + s)] = {md.ex + rad * std::cos(ang), h, md.nz + rad * std::sin(ang)};
        }
      }
      for (int r = 0; r < rings; ++r) {
        for (int s = 0; s < spokes; ++s) {
          int sn = (s + 1) % spokes;
          V3 a = ringPts[size_t(r * spokes + s)];
          V3 b = ringPts[size_t(r * spokes + sn)];
          V3 c = ringPts[size_t((r + 1) * spokes + sn)];
          V3 d = ringPts[size_t((r + 1) * spokes + s)];
          float glint = hashF(float(mi * 31 + s), float(r), 9.7f);
          float shade = 0.78f + 0.44f * glint;
          V3 col = (glint > 0.78f ? V3{0.28f, 0.30f, 0.34f}
                   : glint > 0.52f ? V3{0.21f, 0.19f, 0.18f}
                                   : V3{0.15f, 0.155f, 0.17f}) * shade;
          V3 pbr = glint > 0.78f ? V3{0.28f, 0.88f, 0.f}
                 : glint > 0.52f ? V3{0.38f, 0.74f, 0.f}
                                 : pbrOre;
          pushQuad(m, a, b, c, d, col, pbr);
        }
      }
      // Scatter faceted glinting iron-nickel ore chunks around the stockpile base
      for (int b = 0; b < 9; ++b) {
        float ang = float(b * 0.72 + mi * 1.4);
        float dist = md.r * (0.72f + 0.34f * hashF(float(b), float(mi), 1.3f));
        float sz = 0.45f + 0.52f * hashF(float(mi), float(b), 4.7f);
        V3 bp{md.ex + dist * std::cos(ang), deckY + sz * 0.25f, md.nz + dist * std::sin(ang)};
        pushBox(m, bp, {sz, sz * 0.65f, sz * 0.82f}, b % 3 == 0 ? oreGlint : oreDark,
                b % 3 == 0 ? V3{0.20f, 0.92f, 0.f} : pbrOre);
      }
    }

    // 5) Detailed aerospace ore-ingot shipping modules tucked neatly behind the gantry (east=+22..27, north=+4..12)
    // so they add industrial depth WITHOUT blocking the foreground ore stockpile!
    for (int c = 0; c < 3; ++c) {
      float cx = 23.0f + float(c % 2) * 3.8f;
      float cz = 5.5f + float(c / 2) * 5.6f;
      float cy = deckY + 1.30f;
      V3 bodyCol = c == 0 ? steelLight : c == 1 ? hazardOrange : steel;
      pushBox(m, {cx, cy, cz}, {1.40f, 1.25f, 2.45f}, bodyCol, pbrSteel);
      // Structural corner steel cage frame + corrugated ribs
      for (float rz : {-2.45f, -1.2f, 0.f, 1.2f, 2.45f}) {
        pushBox(m, {cx, cy, cz + rz}, {1.48f, 1.32f, 0.10f}, steel, pbrSteel);
      }
      pushBox(m, {cx, deckY + 2.60f, cz}, {1.46f, 0.08f, 2.50f}, hazardYellow, pbrPaint);
    }

    landingSiteMesh.upload(m);
  }

  void drawMesh(const RenderFrame &f, const GpuMesh &mesh, V3 originEyeRel,
                V3 basisX, V3 basisY, V3 basisZ, V3 planetUp, V3 sunCol,
                V3 ambSky, V3 ambGround, float cloudShadowWeight,
                float detailScale) {
    if (mesh.count == 0)
      return;
    meshShader.use();
    meshShader.set("vp", VoxelRenderer::view(f));
    meshShader.set("origin", originEyeRel);
    meshShader.set("basisX", basisX);
    meshShader.set("basisY", basisY);
    meshShader.set("basisZ", basisZ);
    meshShader.set("sun", f.sun);
    meshShader.set("planetUp", planetUp);
    meshShader.set("sunColor", sunCol);
    meshShader.set("ambientSky", ambSky);
    meshShader.set("ambientGround", ambGround);
    meshShader.set("cloudShadowWeight", cloudShadowWeight);
    meshShader.set("detailScale", detailScale);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(sceneDepthFunc(f));
    glDepthMask(GL_TRUE);
    glDisable(GL_CULL_FACE);
    glBindVertexArray(mesh.vao);
    glDrawArrays(GL_TRIANGLES, 0, mesh.count);
  }

  void pushSprite(std::vector<FxSprite> &dst, V3 pos, float size, V3 dir,
                  float seed, V3 col, float alpha, float kind, float softDepth,
                  float age01 = 0.f, float extra = 0.f) {
    dst.push_back({pos.x, pos.y, pos.z, size, dir.x, dir.y, dir.z, seed,
                   col.x, col.y, col.z, alpha, kind, softDepth, age01, extra});
  }

  void flushFx(const RenderFrame &f, GLuint depthTex) {
    if (alphaBatch.empty() && addBatch.empty())
      return;
    // Sort alpha-blended dust/steam back-to-front.
    std::sort(alphaBatch.begin(), alphaBatch.end(),
              [&](const FxSprite &a, const FxSprite &b) {
                return dot(V3{a.px, a.py, a.pz}, f.forward) >
                       dot(V3{b.px, b.py, b.pz}, f.forward);
              });
    int alphaCount = int(alphaBatch.size());
    std::vector<FxSprite> combined;
    combined.reserve(alphaBatch.size() + addBatch.size());
    combined.insert(combined.end(), alphaBatch.begin(), alphaBatch.end());
    combined.insert(combined.end(), addBatch.begin(), addBatch.end());

    glNamedBufferData(fxSsbo, GLsizeiptr(combined.size() * sizeof(FxSprite)),
                      combined.data(), GL_STREAM_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 11, fxSsbo);
    glBindTextureUnit(0, depthTex);
    glDisable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);
    glDisable(GL_CULL_FACE);
    glEnable(GL_BLEND);
    glBlendEquation(GL_FUNC_ADD);
    fxShader.use();
    fxShader.set("vp", VoxelRenderer::view(f));
    fxShader.set("right", f.right);
    fxShader.set("up", f.up);
    fxShader.set("forward", f.forward);
    fxShader.set("nearZ", f.nearZ);
    fxShader.set("sunInView",
                 V3{dot(f.sun, f.right), dot(f.sun, f.up), -dot(f.sun, f.forward)});
    glBindVertexArray(fxVao);

    if (alphaCount > 0) {
      fxShader.set("offset", 0);
      glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
      glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, alphaCount);
    }
    int addCount = int(addBatch.size());
    if (addCount > 0) {
      fxShader.set("offset", alphaCount);
      glBlendFunc(GL_ONE, GL_ONE);
      glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, addCount);
    }
    glDisable(GL_BLEND);
    glDepthMask(GL_TRUE);
    alphaBatch.clear();
    addBatch.clear();
  }

public:
  OrbitalOpsRenderer() {
    glCreateVertexArrays(1, &fxVao);
    glCreateBuffers(1, &fxSsbo);
    buildPodMeshes();
  }
  ~OrbitalOpsRenderer() {
    if (fxVao) glDeleteVertexArrays(1, &fxVao);
    if (fxSsbo) glDeleteBuffers(1, &fxSsbo);
  }
  OrbitalOpsRenderer(const OrbitalOpsRenderer &) = delete;
  OrbitalOpsRenderer &operator=(const OrbitalOpsRenderer &) = delete;

  void rebuildFromOps(const OrbitalMiningOps &ops) {
    buildAsteroidMesh(ops.asteroid);
    buildStationMesh(ops.asteroid);
    if (!ops.sites.empty())
      buildLandingSiteMesh(ops.sites.front());
  }

  // Opaque pass: asteroid + station (if near camera in orbit), landing site + landed pods, in-flight pods.
  void drawOpaque(const RenderFrame &f, const OrbitalMiningOps &ops,
                  Axis asteroidPosWorld, const SkyProbeBindings &sky) {
    // 1) Asteroid & orbital mining station (only when within 25 km of camera).
    Axis astDelta = asteroidPosWorld - f.eyeD;
    if (inner(astDelta, astDelta) < 25000.0 * 25000.0) {
      V3 pUp = normalized(asteroidPosWorld).render();
      // Subtle cool-blue planetshine from planet below + crisp solar key light.
      V3 sunCol{3.6f, 3.45f, 3.25f};
      V3 ambSpace{0.025f, 0.032f, 0.048f};
      V3 ambPlanet{0.11f, 0.21f, 0.36f};
      drawMesh(f, asteroidMesh, astDelta.render(), {1, 0, 0}, {0, 1, 0},
               {0, 0, 1}, pUp, sunCol, ambSpace, ambPlanet, 0.0f, 0.14f);
      drawMesh(f, stationMesh, astDelta.render(), {1, 0, 0}, {0, 1, 0},
               {0, 0, 1}, pUp, sunCol, ambSpace, ambPlanet, 0.0f, 0.25f);
    }

    // 2) Surface mass-driver landing site + physical landed ore pods.
    for (const auto &site : ops.sites) {
      Axis siteWorld = site.worldCentre();
      Axis siteDelta = siteWorld - f.eyeD;
      if (inner(siteDelta, siteDelta) > 85000.0 * 85000.0)
        continue;
      Axis upA = normalized(site.direction);
      Axis eastA = tangentEast(upA);
      Axis northA = wedge(upA, eastA);
      V3 east = eastA.render(), up = upA.render(), north = northA.render();

      float sunElev = std::max(0.0f, dot(up, f.sun));
      V3 sunCol = sky.sunTransmittance * (3.1f * (0.25f + 0.75f * std::min(1.f, sunElev * 4.f)));
      V3 ambSky = sky.zenithColor * 1.1f + sky.horizonColor * 0.55f + V3{0.05f, 0.07f, 0.09f};
      V3 ambGround = sky.groundBounce * 1.2f + V3{0.04f, 0.038f, 0.032f};

      drawMesh(f, landingSiteMesh, siteDelta.render(), east, up, north, up,
               sunCol, ambSky, ambGround, 1.0f, 0.55f);

      for (const auto &lp : site.landedPods) {
        Axis pWorld = site.worldPoint(lp.offsetEastM, lp.offsetNorthM, 2.32);
        float cy = float(std::cos(lp.yawRad)), sy = float(std::sin(lp.yawRad));
        V3 bx = east * cy + north * sy;
        V3 bz = north * cy - east * sy;
        drawMesh(f, podLandedMesh, (pWorld - f.eyeD).render(), bx, up, bz, up,
                 sunCol, ambSky, ambGround, 1.0f, 1.4f);
      }
    }

    // 3) Active in-flight drop pods (drawn as opaque hulls aligned to descent vector).
    for (const auto &pod : ops.pods) {
      if (pod.phase == OreDropPod::Phase::Landed)
        continue;
      Axis delta = pod.position - f.eyeD;
      if (inner(delta, delta) > 90000.0 * 90000.0)
        continue;
      Axis upA = normalized(pod.position);
      // During reentry/braking, heatshield (-Y of pod mesh) leads along velocity!
      Axis noseUp = (pod.speedMps > 2.0) ? normalized(pod.velocity * (-1.0)) : upA;
      Axis px = tangentEast(noseUp);
      Axis pz = wedge(noseUp, px);
      const GpuMesh &pm = (pod.phase == OreDropPod::Phase::BrakingBurn ||
                           pod.phase == OreDropPod::Phase::Touchdown)
                              ? podLandedMesh
                              : podFlightMesh;
      drawMesh(f, pm, delta.render(), px.render(), noseUp.render(), pz.render(),
               upA.render(), {3.2f, 3.0f, 2.7f}, {0.16f, 0.22f, 0.30f},
               {0.08f, 0.07f, 0.06f}, 0.0f, 1.2f);
    }
  }

  // HDR volumetric pass: orbital cutter beam + thrusters + beacons, reentry plasma streaks,
  // retro braking burn plumes, touchdown dust puffs, and landing-site guidance beacon!
  void drawHdr(const RenderFrame &f, GLuint depthTex,
               const OrbitalMiningOps &ops, Axis asteroidPosWorld) {
    alphaBatch.clear();
    addBatch.clear();
    float time = float(f.time);

    // 1) Orbital asteroid mining station HDR VFX (cutter beam, molten splash, ion thrusters, flares).
    Axis astDelta = asteroidPosWorld - f.eyeD;
    if (inner(astDelta, astDelta) < 25000.0 * 25000.0) {
      Axis pitAxis = ops.asteroid.scars.empty()
                         ? Axis{0.84, 0.36, 0.41}
                         : normalized(ops.asteroid.scars.front().localDir);
      V3 up = pitAxis.render();
      V3 east = unit(cross(up, std::abs(up.z) < 0.85f ? V3{0, 0, 1} : V3{1, 0, 0}));
      V3 north = cross(up, east);
      auto toEye = [&](float x, float y, float z) {
        return astDelta.render() + up * y + east * x + north * z;
      };
      float stDist = float(ops.asteroid.radiusM) + 112.f;
      V3 emitterPos = toEye(0.f, stDist - 51.f, 0.f);
      V3 pitFloorPos = toEye(0.f, float(ops.asteroid.radiusM) - 34.f, 0.f);
      V3 beamVec = pitFloorPos - emitterPos;
      V3 beamMid = (emitterPos + pitFloorPos) * 0.5f;

      // Active orbital cutter laser beam (outer cyan ionization sheath + white-hot core)
      pushSprite(addBatch, beamMid, 5.2f, beamVec, time, {0.22f, 0.85f, 1.6f}, 1.0f, 1.f, 2.f, 0.f, 0.2f);
      pushSprite(addBatch, beamMid, 1.65f, beamVec, time + 3.f, {2.8f, 4.2f, 5.5f}, 1.0f, 1.f, 2.f, 0.f, 0.9f);
      // Molten thermal splash & ablation glow inside the terraced pit floor
      pushSprite(addBatch, pitFloorPos + up * 2.5f, 24.f, {0, 1, 0}, time,
                 {2.6f, 0.95f, 0.18f}, 1.0f, 0.f, 4.f);
      pushSprite(addBatch, pitFloorPos + up * 1.5f, 10.f, {0, 1, 0}, time,
                 {5.5f, 3.2f, 1.1f}, 1.0f, 0.f, 4.f);
      // Rising glowing slag spark streaks ejecting radially from the laser cut
      for (int i = 0; i < 24; ++i) {
        float fi = float(i);
        float a = fi * 2.39996f + time * 0.4f;
        float rad = 5.f + 28.f * hashF(fi, 1.3f, 2.7f);
        float lift = 4.f + 44.f * std::fmod(hashF(fi, 5.1f, 0.9f) + time * 0.08f, 1.0f);
        V3 radial = east * std::cos(a) + north * std::sin(a);
        V3 sp = toEye(rad * std::cos(a), float(ops.asteroid.radiusM) - 31.f + lift, rad * std::sin(a));
        V3 streak = (radial * 0.55f + up * 0.85f) * (6.f + 7.f * hashF(fi, 2.2f, 8.1f));
        pushSprite(addBatch, sp, 0.85f + 0.65f * hashF(fi, 6.2f, 1.8f), streak, fi,
                   {4.2f, 1.55f, 0.35f}, 0.85f, 1.f, 1.f, 0.f, 0.8f);
      }
      // Subtle sunlit regolith dust wisps lifting out of the terraced pit
      for (int i = 0; i < 14; ++i) {
        float fi = float(i);
        float a = fi * 1.9f;
        float rad = 8.f + 22.f * hashF(fi, 7.1f, 3.2f);
        float lift = 8.f + 35.f * hashF(fi, 2.9f, 4.4f);
        V3 dp = toEye(rad * std::cos(a), float(ops.asteroid.radiusM) - 28.f + lift, rad * std::sin(a));
        pushSprite(alphaBatch, dp, 14.f + 10.f * hashF(fi, 4.1f, 6.2f), {0, 1, 0}, fi * 3.7f,
                   {0.58f, 0.52f, 0.46f}, 0.24f, 2.f, 8.f);
      }
      // Station beacons & mass-driver rail pulse + hauler ion plume
      for (int i = 0; i < 6; ++i) {
        float a = float(2.0 * pi * i / 6.0);
        V3 lp = toEye(53.f * std::cos(a), stDist, 53.f * std::sin(a));
        pushSprite(addBatch, lp, 9.5f, {0, 1, 0}, float(i),
                   i % 2 == 0 ? V3{0.45f, 1.9f, 3.2f} : V3{2.8f, 1.25f, 0.25f},
                   0.9f, 3.f, 1.f);
      }
      // Mass-driver launch rail tip charging flare
      pushSprite(addBatch, toEye(0.f, stDist + 26.f, 138.f), 16.f, {0, 1, 0}, time,
                 {0.4f, 2.2f, 4.0f}, 1.0f, 3.f, 1.f);
      // Hauler ion thruster plume
      V3 hThrust = toEye(-34.f, stDist - 34.f, 19.f);
      pushSprite(addBatch, hThrust, 6.5f, north * (-16.f), time,
                 {0.35f, 1.6f, 4.2f}, 0.95f, 1.f, 2.f, 0.f, 0.7f);
    }

    // 2) Active drop-pod atmospheric re-entry plasma streaks, braking burns & touchdown dust puffs!
    for (const auto &pod : ops.pods) {
      const SurfaceDeliverySite *site = ops.findSite(pod.targetSiteId);
      if (!site)
        continue;
      Axis delta = pod.position - f.eyeD;
      if (inner(delta, delta) > 120000.0 * 120000.0)
        continue;

      double uNow = pod.progress();
      double camDist = std::sqrt(inner(delta, delta));
      float distScale = float(std::clamp(camDist / 3200.0, 0.65, 2.8));
      // A) Luminous atmospheric re-entry plasma streak descending across the sky
      if (pod.heatFlux > 0.04f && pod.phase != OreDropPod::Phase::Landed) {
        float hf = pod.heatFlux;
        V3 headPos = delta.render();
        // Intense incandescent bow-shock head + diffraction flare
        pushSprite(addBatch, headPos, 32.f * distScale * (0.65f + 0.65f * hf), {0, 1, 0}, time,
                   {9.5f * hf, 6.2f * hf, 2.8f * hf}, 1.0f, 0.f, 2.f);
        pushSprite(addBatch, headPos, 85.f * distScale * (0.6f + 0.65f * hf), {0, 1, 0}, time,
                   {5.2f * hf, 2.4f * hf, 0.85f * hf}, 0.92f, 3.f, 2.f);

        // Smooth continuous overlapping plasma compression sheath + long ionized wake
        const int segs = 64;
        const double trailSpanU = 0.22;
        for (int s = 0; s < segs; ++s) {
          double t0 = double(s) / double(segs);
          double t1 = double(s + 1) / double(segs);
          double u0 = std::max(0.0, uNow - t0 * trailSpanU);
          double u1 = std::max(0.0, uNow - t1 * trailSpanU);
          if (u0 <= u1 + 1e-6)
            break;
          Axis p0 = pod.positionAt(*site, u0);
          Axis p1 = pod.positionAt(*site, u1);
          V3 mid = ((p0 + p1) * 0.5 - f.eyeD).render();
          // Overlap adjacent segments by 1.45x so streak is 100% seamless with zero dashes!
          V3 seg = (p1 - p0).render() * 1.45f;
          float fade = float(std::pow(1.0 - t0, 1.25));
          // Hot white-gold near bow shock -> fiery orange-amber -> glowing crimson-violet ionized wake
          V3 hotCol{8.5f, 5.8f, 2.4f};
          V3 midCol{6.2f, 1.75f, 0.28f};
          V3 tailCol{2.2f, 0.52f, 0.65f};
          float m1 = std::min(1.f, float(t0) * 3.0f);
          float m2 = std::clamp((float(t0) - 0.28f) / 0.72f, 0.f, 1.f);
          V3 col = (hotCol * (1.f - m1) + midCol * m1) * (1.f - m2) + tailCol * m2;
          float width = (18.f + 44.f * float(t0)) * distScale * (0.60f + 0.55f * hf);
          // Outer broad incandescent sheath
          pushSprite(addBatch, mid, width, seg, float(s) * 1.7f + time * 2.f,
                     col * (hf * fade * 0.85f), 0.95f, 1.f, 3.f, float(t0), 0.35f);
          // Inner blinding white-gold filament core near the head
          if (t0 < 0.55) {
            float coreFade = float(std::pow(1.0 - t0 / 0.55, 1.4));
            pushSprite(addBatch, mid, width * 0.32f, seg, float(s) * 2.3f,
                       V3{9.0f, 6.8f, 3.6f} * (hf * coreFade), 1.0f, 1.f, 2.f, float(t0), 0.92f);
          }
          // Luminous warm ablation contrail behind the plasma sheath
          if (s % 2 == 1 && t0 > 0.06) {
            pushSprite(alphaBatch, mid, width * 1.65f, {0, 1, 0}, float(s) * 4.3f,
                       {0.90f, 0.72f, 0.58f}, 0.22f * fade * hf, 2.f, 6.f);
          }
          // Shedding incandescent ablation sparks along the wake
          if (s < 34) {
            float sk = float(s);
            V3 jitter{hashF(sk, 1.1f, 3.3f) - 0.5f, hashF(sk, 2.7f, 5.1f) - 0.5f,
                      hashF(sk, 8.2f, 1.9f) - 0.5f};
            V3 sparkPos = mid + jitter * (width * 1.7f);
            pushSprite(addBatch, sparkPos, 4.5f * distScale * (1.f - 0.5f * float(t0)),
                       seg * 0.55f, sk * 2.1f, {6.5f * hf, 2.6f * hf, 0.50f * hf},
                       0.88f * fade, 1.f, 1.f, 0.f, 0.85f);
          }
        }
      }

      // B) Controlled retro-braking burn plume firing downward from pod nozzles
      if (pod.brakingThrottle > 0.04f && pod.phase != OreDropPod::Phase::Landed) {
        float bt = pod.brakingThrottle;
        Axis dirDown = (pod.speedMps > 2.0) ? normalized(pod.velocity) : (normalized(pod.position) * (-1.0));
        double plumeLen = 58.0 * double(bt) * double(std::max(1.0f, distScale));
        V3 exhaustVec = (dirDown * plumeLen).render();
        V3 flameCenter = (pod.position - f.eyeD + dirDown * (plumeLen * 0.5)).render();
        // Outer golden-cyan rocket plume + intense white-blue Mach diamond core + flare
        pushSprite(addBatch, (pod.position - f.eyeD).render(), 18.f * distScale * bt, {0, 1, 0}, time,
                   {4.5f * bt, 5.5f * bt, 7.5f * bt}, 0.95f, 3.f, 1.5f);
        pushSprite(addBatch, flameCenter, 10.f * distScale * bt, exhaustVec, time * 4.f,
                   {2.4f, 3.6f, 6.8f}, 0.95f * bt, 1.f, 1.5f, 0.f, 0.45f);
        pushSprite(addBatch, (pod.position - f.eyeD + dirDown * (plumeLen * 0.28)).render(),
                   4.5f * distScale * bt, exhaustVec * 0.55f, time * 7.f,
                   {9.0f, 7.6f, 5.2f}, 1.0f * bt, 1.f, 1.5f, 0.f, 0.9f);
      }

      // C) Touchdown expanding sunlit golden-ochre dust puff ring (subtle when close!)
      if (pod.dustPuffAgeS >= 0.0f && pod.dustPuffAgeS < 7.0f) {
        float age = pod.dustPuffAgeS;
        float fade = std::clamp(1.f - age / 7.0f, 0.f, 1.f);
        float closeAtten = float(std::clamp((camDist - 25.0) / 160.0, 0.28, 1.0));
        float ringR = 3.2f + age * 2.6f;
        Axis up = normalized(site->direction);
        Axis east = tangentEast(up);
        Axis north = wedge(up, east);
        Axis center = site->worldPoint(pod.berthEastM, pod.berthNorthM, 1.9 + age * 0.45);
        for (int k = 0; k < 10; ++k) {
          float a = float(2.0 * pi * k / 10.0);
          Axis dp = center + (east * std::cos(a) + north * std::sin(a)) * double(ringR);
          pushSprite(alphaBatch, (dp - f.eyeD).render(), (2.4f + age * 0.65f) * (0.75f + 0.5f * closeAtten),
                     {0, 1, 0}, float(k) * 3.1f + 1.4f, {0.74f, 0.56f, 0.38f},
                     0.26f * fade * closeAtten, 2.f, 2.5f);
        }
      }
    }

    // 3) Ground Mass-Driver Landing Site HDR Beacons & Thermal Venting!
    for (const auto &site : ops.sites) {
      Axis siteDelta = site.worldCentre() - f.eyeD;
      double distSq = inner(siteDelta, siteDelta);
      if (distSq > 95000.0 * 95000.0)
        continue;
      double dist = std::sqrt(distSq);
      Axis up = normalized(site.direction);
      Axis east = tangentEast(up);
      Axis north = wedge(up, east);

      // Delivery beacon tower optical flare + soft translucent vertical guidance beam!
      Axis beaconPos = site.worldPoint(-15.5, 10.5, 2.25 + 21.1);
      float pulse = 0.85f + 0.15f * std::sin(time * 3.4f);
      float flareScale = float(std::clamp(4.8 + dist * 0.018, 4.8, 52.0));
      pushSprite(addBatch, (beaconPos - f.eyeD).render(), flareScale, {0, 1, 0}, time,
                 {0.48f * pulse, 2.5f * pulse, 4.2f * pulse}, 1.0f, 3.f, 1.2f);
      // Soft segmented translucent guidance beam tapering gently into the sky
      const int beamSegs = 6;
      double totalBeam = dist > 400.0 ? 520.0 : 55.0;
      float baseBeamW = float(std::clamp(0.45 + dist * 0.0022, 0.45, 5.5));
      for (int bs = 0; bs < beamSegs; ++bs) {
        double f0 = double(bs) / beamSegs;
        double f1 = double(bs + 1) / beamSegs;
        double segLen = (f1 - f0) * totalBeam;
        float fade = float(std::pow(1.0 - f0, 1.6));
        Axis mid = beaconPos + up * ((f0 + f1) * 0.5 * totalBeam);
        pushSprite(addBatch, (mid - f.eyeD).render(), baseBeamW * (1.f + 0.9f * float(f0)),
                   (up * (segLen * 1.25)).render(), time + float(bs),
                   {0.10f * pulse * fade, 0.58f * pulse * fade, 1.05f * pulse * fade},
                   0.38f * fade, 1.f, 2.f, 0.f, 0.35f);
      }

      // Perimeter pad approach strobes
      float padR = float(site.padRadiusM);
      for (int i = 0; i < 8; ++i) {
        float a = float(2.0 * pi * i / 8.0 + pi / 8.0);
        Axis p = site.worldPoint((padR - 0.8) * std::cos(a), (padR - 0.8) * std::sin(a), 2.25 + 1.55);
        float pScale = float(std::clamp(1.6 + dist * 0.006, 1.6, 16.0));
        V3 c = (i % 2 == 0) ? V3{2.6f, 1.35f, 0.25f} : V3{0.35f, 1.85f, 2.8f};
        pushSprite(addBatch, (p - f.eyeD).render(), pScale, {0, 1, 0}, float(i), c, 0.85f, 3.f, 0.8f);
      }

      // Subtle thermal vent wisps rising from the most recently landed ore drop-pod
      if (dist < 250.0 && !site.landedPods.empty()) {
        const auto &newest = site.landedPods.back();
        Axis podTop = site.worldPoint(newest.offsetEastM, newest.offsetNorthM, 2.32 + 4.8);
        for (int s = 0; s < 5; ++s) {
          float fs = float(s);
          float rise = 0.6f + fs * 1.1f;
          Axis sp = podTop + up * double(rise) + east * (0.3 * std::sin(fs * 1.9 + time)) +
                    north * (0.25 * std::cos(fs * 1.4 + time));
          pushSprite(alphaBatch, (sp - f.eyeD).render(), 0.85f + fs * 0.42f, {0, 1, 0},
                     fs * 2.3f, {0.85f, 0.82f, 0.78f}, 0.14f * (1.f - fs / 5.5f), 2.f, 1.2f);
        }
      }
    }

    flushFx(f, depthTex);
  }
};

} // namespace planet::orbital_ops
