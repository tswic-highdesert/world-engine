#pragma once
#include "common.hpp"
#include "fur_prt_weights.hpp"
#include "material_texture.hpp"
#include <GL/glew.h>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

// Real-time GPU Hair & Fur System for Custom World Engine.
//
// Two-tier wildlife architecture designed to ENHANCE high-res PBR sculpts without
// washing out albedo or creating noisy stucco / paper-scale artifacts:
//   1. Micro-Velvet Short Fur Shells (`furProg`, indexed glDrawElementsInstanced):
//      - 14 ultra-fine anisotropic shells strictly capped to 2.6 mm along
//        Laplacian-smoothed normals with edge-relaxed furMask (0 on face/ears/paws).
//      - Exposure-matched to sceneFrag + grazing-weighted softness so Tripo's crisp
//        2K painted coat & muscle shading stay 100% sharp while contours & sunlit
//        rims gain real tactile velvety fur softness.
//   2. Silky Multi-Segment Groomed Hair Ribbons (`hairProg`, pure soft alpha blend):
//      - 10-segment narrow curved wisps rooted strictly on anatomical hair zones
//        (dorsal golden mane, chest ruff, cheek-jaw fringe, tail-base plume).
//      - 512x512 razor-fine multi-strand gossamer alpha texture (ZERO hard cutout
//        pass -> ZERO paper fish scales!).
namespace fur_system {

enum class Style : int {
  ShortFur = 0,     // Sleek wildlife coat (2.6 mm micro-velvet + subtle chest ruff wisps)
  LongFlowing = 1,  // Silky wind-swept golden dorsal mane, lush chest ruff & tail plume
  Hybrid = 2,       // Sleek wildlife coat + medium chest ruff & dorsal crest
};

struct Config {
  int shellCount = 14;
  float shortLength = 0.0026f; // 2.6 mm micro-velvet coat
  float longLength = 0.0030f;
  Style style = Style::ShortFur;
};

struct HairCardVertex {
  V3 rootPos{};       // loc 0: rest-pose root position on body mesh
  V3 rootNormal{};    // loc 1: smooth rest-pose outward normal at root
  float rigU = 0;     // loc 2.x: RunnerVertex::u rig weight
  float rigV = 0;     // loc 2.y: RunnerVertex::v rig weight
  float kind = 70.f;  // loc 3: body (70) or tail (74)
  float bodyU = 0;    // loc 4.x: Tripo PBR albedo UV.x at root
  float bodyV = 0;    // loc 4.y: Tripo PBR albedo UV.y at root
  float cardU = 0;    // loc 5.x: -1..+1 across ribbon width
  float cardV = 0;    // loc 5.y: 0..1 root to tip along ribbon
  float baseLen = 0;  // loc 5.z: baseline lock length (metres)
  float cardW = 0;    // loc 5.w: lock half-width (metres)
  V3 groom{0, 0, 1};  // loc 6.xyz: body-local groom tangent
  float seed = 0;     // loc 6.w: packed [tier (0 or 1) + fract(randomSeed)]
};

// Generates a seamlessly tileable 256x256 RGBA8 micro-fine anisotropic fur map:
// Fine elongated micro-hairs (NOT large round stucco blobs!) so shells read as soft velvet.
inline GLuint createStrandTexture() {
  constexpr int N = 256;
  std::vector<float> fine(size_t(N) * N, 0.f);
  std::vector<float> clump(size_t(N) * N, 0.f);
  std::vector<float> id(size_t(N) * N, 0.5f);
  std::vector<float> guard(size_t(N) * N, 0.f);

  uint32_t rng = 0xC11FF00Du;
  auto nextF = [&]() {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return float(rng & 0x00FFFFFFu) / float(0x01000000u);
  };

  auto stampHair = [&](std::vector<float> &buf, std::vector<float> *idBuf,
                       int count, float rxMin, float rxMax, float ryMin, float ryMax,
                       float hMin, float hMax, float power) {
    for (int s = 0; s < count; ++s) {
      float cx = nextF() * N;
      float cy = nextF() * N;
      float rx = rxMin + (rxMax - rxMin) * nextF();
      float ry = ryMin + (ryMax - ryMin) * nextF();
      float peak = hMin + (hMax - hMin) * nextF();
      float sid = nextF();
      int irx = int(std::ceil(rx));
      int iry = int(std::ceil(ry));
      int ix0 = int(std::floor(cx));
      int iy0 = int(std::floor(cy));
      for (int dy = -iry; dy <= iry; ++dy) {
        int y = ((iy0 + dy) % N + N) % N;
        float fy = ((float(iy0 + dy) + 0.5f) - cy) / ry;
        for (int dx = -irx; dx <= irx; ++dx) {
          float fx = ((float(ix0 + dx) + 0.5f) - cx) / rx;
          float d2 = fx * fx + fy * fy;
          if (d2 >= 1.f) continue;
          float val = peak * std::pow(1.f - d2, power);
          int x = ((ix0 + dx) % N + N) % N;
          size_t idx = size_t(y) * N + size_t(x);
          if (val > buf[idx]) {
            buf[idx] = val;
            if (idBuf) (*idBuf)[idx] = sid;
          }
        }
      }
    }
  };

  // Broad subtle undercoat softness + 9000 micro-fine combed hairs + sparse silky guard tips
  stampHair(clump, nullptr, 260, 10.f, 16.f, 16.f, 24.f, 0.72f, 1.00f, 1.1f);
  stampHair(fine, &id, 9000, 1.1f, 1.7f, 2.2f, 3.8f, 0.52f, 1.00f, 1.35f);
  stampHair(guard, nullptr, 900, 1.0f, 1.5f, 2.0f, 3.2f, 0.78f, 1.00f, 1.50f);

  std::vector<uint8_t> rgba(size_t(N) * N * 4);
  for (size_t i = 0; i < size_t(N) * N; ++i) {
    auto u8 = [](float x) {
      return uint8_t(std::round(std::clamp(x, 0.f, 1.f) * 255.f));
    };
    rgba[i * 4 + 0] = u8(fine[i]);
    rgba[i * 4 + 1] = u8(0.62f + 0.38f * clump[i]);
    rgba[i * 4 + 2] = u8(id[i]);
    rgba[i * 4 + 3] = u8(guard[i]);
  }

  GLuint tex = 0;
  glGenTextures(1, &tex);
  glBindTexture(GL_TEXTURE_2D, tex);
  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, N, N, 0, GL_RGBA, GL_UNSIGNED_BYTE,
               rgba.data());
  glGenerateMipmap(GL_TEXTURE_2D);
  material_texture::filter(GL_TEXTURE_2D);
  return tex;
}

// Generates a 512x512 razor-fine multi-strand gossamer hair-card texture:
// 90 ultra-slender individual hair wisps tapering invisibly from root (v=0) to needle tips (v=1).
inline GLuint createHairCardTexture() {
  constexpr int N = 512;
  std::vector<float> alpha(size_t(N) * N, 0.f);
  std::vector<float> shade(size_t(N) * N, 0.5f);
  std::vector<float> sid(size_t(N) * N, 0.5f);

  uint32_t rng = 0x51A4D77u;
  auto nextF = [&]() {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return float(rng & 0x00FFFFFFu) / float(0x01000000u);
  };

  struct Strand {
    float u0, uTip, waveAmp, waveFreq, wavePhase;
    float tipV, width, peakAlpha, id, lum;
  };
  std::vector<Strand> strands;
  // 90 ultra-fine silky strands forming a gossamer tapering hair lock
  for (int i = 0; i < 90; ++i) {
    float frac = (float(i) + 0.5f) / 90.f;
    float spread = (frac - 0.5f) * 2.f; // -1..+1
    float cw = std::max(0.f, 1.f - spread * spread);
    float wisp = std::cos(spread * 3.14159f * 3.0f) * 0.5f + 0.5f;
    Strand s;
    s.u0 = 0.5f + spread * 0.34f + (nextF() - 0.5f) * 0.02f;
    s.uTip = 0.5f + spread * (0.10f + 0.14f * nextF()) + (nextF() - 0.5f) * 0.04f;
    s.waveAmp = 0.006f + 0.012f * nextF();
    s.waveFreq = 3.5f + 4.5f * nextF();
    s.wavePhase = nextF() * 6.283185f;
    s.tipV = 0.25f + 0.73f * std::pow(cw, 0.72f) * (0.62f + 0.38f * wisp) * (0.72f + 0.28f * nextF());
    s.width = 0.0045f + 0.0055f * nextF();
    s.peakAlpha = 0.45f + 0.45f * cw;
    s.id = nextF();
    s.lum = 0.45f + 0.55f * nextF();
    strands.push_back(s);
  }

  for (int y = 0; y < N; ++y) {
    float v = (float(y) + 0.5f) / float(N);
    // Invisible feathered root blend (v = 0..0.18) so cards grow seamlessly out of the skin!
    float rootFade = std::min(1.f, v / 0.18f);
    rootFade = rootFade * rootFade * (3.f - 2.f * rootFade);
    for (int x = 0; x < N; ++x) {
      float u = (float(x) + 0.5f) / float(N);
      float bestA = 0.f, bestS = 0.5f, bestID = 0.5f;
      for (const auto &s : strands) {
        if (v > s.tipV) continue;
        float t = v / s.tipV;
        float centerU = s.u0 + (s.uTip - s.u0) * (t * t * 0.65f + t * 0.35f)
                      + s.waveAmp * std::sin(v * s.waveFreq + s.wavePhase) * t;
        float w = s.width * (1.0f - 0.78f * t);
        float d = std::fabs(u - centerU) / std::max(w, 0.0018f);
        if (d >= 1.f) continue;
        float profile = std::sqrt(std::max(0.f, 1.f - d * d));
        float tipTaper = 1.f - std::pow(t, 2.8f);
        float a = s.peakAlpha * profile * tipTaper * rootFade;
        if (a > bestA) {
          bestA = a;
          bestS = s.lum * (0.58f + 0.42f * profile);
          bestID = s.id;
        }
      }
      float edgePad = std::min(u, 1.f - u) / 0.05f;
      bestA *= std::clamp(edgePad, 0.f, 1.f);
      size_t idx = size_t(y) * N + size_t(x);
      alpha[idx] = bestA;
      shade[idx] = bestS;
      sid[idx] = bestID;
    }
  }

  std::vector<uint8_t> rgba(size_t(N) * N * 4);
  for (size_t i = 0; i < size_t(N) * N; ++i) {
    auto u8 = [](float x) {
      return uint8_t(std::round(std::clamp(x, 0.f, 1.f) * 255.f));
    };
    rgba[i * 4 + 0] = u8(alpha[i]);
    rgba[i * 4 + 1] = u8(shade[i]);
    rgba[i * 4 + 2] = u8(sid[i]);
    rgba[i * 4 + 3] = u8(alpha[i]);
  }

  GLuint tex = 0;
  glGenTextures(1, &tex);
  glBindTexture(GL_TEXTURE_2D, tex);
  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, N, N, 0, GL_RGBA, GL_UNSIGNED_BYTE,
               rgba.data());
  glGenerateMipmap(GL_TEXTURE_2D);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  return tex;
}

// Exposure-matched linear-RGB wildlife fur & hair BRDF (matches sceneFrag brightness so
// cream/ochre fur stays rich and natural, NEVER blinding chalky white!).
inline constexpr char sharedLightingGLSL[] = R"GLSL(
vec3 furTonemap(vec3 c) {
    return pow(clamp((c * (2.51 * c + 0.03)) / (c * (2.43 * c + 0.59) + 0.14), 0.0, 1.0), vec3(1.0 / 2.2));
}

vec3 shadeFurLinear(vec3 N, vec3 V, vec3 L, vec3 T, vec3 sunCol, vec3 skyLight, vec3 groundFill,
                    float skyAccess, float sh, vec3 baseAlbedo, float h, float strandID, float sheenBoost,
                    vec4 prtScatter) {
    T = normalize(T + vec3(1e-5, 0.0, 0.0));

    // Preserve true Tripo pigment saturation (warm multi-bounce root depth, NO chalky over-brightening!)
    vec3 deepRoot = pow(max(baseAlbedo, vec3(0.002)), vec3(1.24)) * vec3(1.07, 0.96, 0.85);
    vec3 furCol = mix(deepRoot * 0.80, baseAlbedo * 0.98, pow(h, 0.55));
    furCol *= mix(0.94, 1.05, strandID);

    // Match sceneFrag direct diffuse contrast + gentle soft wrap (preserves real 3D muscle modeling!)
    float ndl = max(dot(N, L), 0.0);
    float wrap = clamp((dot(N, L) + 0.36) / 1.36, 0.0, 1.0);
    float TdotL = clamp(dot(T, L), -1.0, 1.0);
    float sinTL = sqrt(max(0.0, 1.0 - TdotL * TdotL));
    float furDiff = mix(ndl, mix(wrap * wrap, sinTL * wrap, 0.35), 0.38);
    float furSh = mix(0.14 * h, 1.0, sh);

    // Decoupled Neural PRT multi-bounce sky transfer (replaces flat linear rootAO):
    // Deep crevices stay richly grounded and warm instead of washed-out grey.
    float skyPrt = prtScatter.a;
    vec3 skyBounceTint = mix(vec3(1.18, 0.99, 0.78), vec3(1.02, 1.00, 0.96), smoothstep(0.38, 0.98, skyPrt));
    vec3 ambient = furCol * skyBounceTint * (skyLight * skyAccess + groundFill * (1.0 - skyAccess)) * skyPrt;
    vec3 direct = furCol * sunCol * furDiff * furSh;

    // Decoupled Neural PRT multi-scatter direct & backlit golden transfer (evaluated per-vertex
    // via inline 8->16->16->4 micro-MLP, replacing heuristic per-fragment wrap/rim sss).
    // Outer fur silhouette tips transmit grazing sunlight even when skin beneath self-shadows.
    vec3 scatterAlbedo = mix(furCol, pow(max(furCol, vec3(0.002)), vec3(0.72)) * vec3(1.16, 0.96, 0.72), 0.52);
    float prtShadow = mix(0.36 + 0.52 * h, 1.0, sh);
    vec3 sss = scatterAlbedo * prtScatter.rgb * sunCol * prtShadow * mix(1.05, 1.32, clamp((sheenBoost - 0.85) * 3.0, 0.0, 1.0));

    // Refined Kajiya-Kay silky hair sheen
    vec3 H = normalize(L + V);
    float jitter = (strandID - 0.5) * 0.12;
    vec3 T1 = normalize(T + N * (0.10 + jitter));
    vec3 T2 = normalize(T - N * (0.18 - jitter));
    float sinTH1 = sqrt(max(0.0, 1.0 - pow(clamp(dot(T1, H), -1.0, 1.0), 2.0)));
    float sinTH2 = sqrt(max(0.0, 1.0 - pow(clamp(dot(T2, H), -1.0, 1.0), 2.0)));
    float specR = pow(sinTH1, 56.0) * 0.14 * sheenBoost;
    float specTRT = pow(sinTH2, 18.0) * 0.18 * sheenBoost;
    float specGate = smoothstep(0.20, 0.85, h) * wrap * mix(0.22, 1.0, sh);
    vec3 spec = sunCol * (specR * vec3(1.0, 0.98, 0.95) + specTRT * sqrt(max(furCol, vec3(0.02)))) * specGate;

    return ambient + direct + sss + spec;
}
)GLSL";

inline constexpr char vertexGLSL[] = R"GLSL(
out vec2 vMeshUV;
)GLSL";

inline constexpr char fragmentGLSL[] = R"GLSL(
in vec2 vMeshUV;
)GLSL";

// ---------------------------------------------------------------------------
// 1. Dedicated Micro-Velvet Short-Fur Shell Shader (`furProg`)
// ---------------------------------------------------------------------------
inline std::string dedicatedVert(const char *runnerPoseSrc) {
  return std::string("#version 330 core\n") + R"GLSL(
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec2 texcoord;
layout(location=3) in float material;
layout(location=4) in vec2 meshUV;
layout(location=5) in vec4 furData;      // x = edge-relaxed furMask, yzw = groom tangent
layout(location=6) in vec3 smoothNormal; // Laplacian-smoothed extrusion normal
uniform mat4 uVP, uLight;
uniform float uTime;
uniform float uFurLayers;
uniform float uFurShortLen;
uniform float uFurStyle;
uniform vec3 uEye, uSun;
uniform vec3 uFurWindWorld;
uniform vec3 uFurInertiaWorld;
out vec3 wPos, wNormal, vRestPos, vRestNormal, vFurTangent;
out vec2 vMeshUV;
out vec4 shadowCoord, vPrtScatter;
out float vFurHeight, vFurMask;
)GLSL" + runnerPoseSrc + furPrtGLSL + R"GLSL(
void main() {
    vec3 p = position;
    vec3 n = length(smoothNormal) > 0.1 ? normalize(smoothNormal) : normal;
    vec3 groom = furData.yzw;
    int k = int(material + 0.5);
    poseRunner(p, n, groom, k);

    float furMask = furData.x;
    vMeshUV = meshUV;
    vRestPos = position;
    vRestNormal = normalize((length(smoothNormal) > 0.1 ? smoothNormal : normal) + vec3(1e-6, 0.0, 0.0));
    vFurMask = furMask;

    float linH = (float(gl_InstanceID) + 0.5) / max(uFurLayers, 1.0);
    float h = pow(linH, 1.15);
    vFurHeight = furMask < 0.03 ? -1.0 : h;

    float shake = clamp(uRunnerLife.x, 0.0, 1.0);
    float strandLen = uFurShortLen * smoothstep(0.0, 0.85, furMask) * (1.0 + 0.24 * shake);

    vec3 frameR = uRunnerFrameR, frameU = uRunnerFrameU, frameF = uRunnerFrameF;
    if (dot(frameR, frameR) + dot(frameU, frameU) + dot(frameF, frameF) < 0.5) {
        frameR = vec3(1.0, 0.0, 0.0); frameU = vec3(0.0, 1.0, 0.0); frameF = vec3(0.0, 0.0, -1.0);
    }

    float windSpeed = length(uFurWindWorld);
    vec3 windDir = windSpeed > 1e-4 ? uFurWindWorld / windSpeed : vec3(1.0, 0.0, 0.0);
    float windLoad = 1.0 - exp(-windSpeed * 0.24);
    float along = dot(p, windDir);
    float wave = sin(along * 16.0 - uTime * (5.2 + windSpeed * 0.95) + dot(position, vec3(11.0, 7.0, 13.0)));

    // Coat-shake circumferential twist lag & high-frequency skin ripple along spine
    float sSpine = (position.z - rigShoulderZ) / (rigHipZ - rigShoulderZ);
    float shakePhase = uRunnerLife.y - 4.6 * clamp(sSpine, -0.8, 2.4);
    vec3 barrelRaw = cross(frameF, n);
    vec3 barrelTan = dot(barrelRaw, barrelRaw) > 1e-6 ? normalize(barrelRaw) : frameR;
    float shakeRipple = sin(2.0 * uRunnerLife.y - 34.0 * position.z + 18.0 * position.y);
    vec3 shakePush = barrelTan * (shake * (0.95 * cos(shakePhase) + 0.35 * shakeRipple))
                   + n * (shake * 0.28);

    // Crisp nonlinear acceleration swing & lateral turn sweep for leaps, landings & turns
    float inertiaMag = length(uFurInertiaWorld);
    vec3 inertiaDir = inertiaMag > 1e-4 ? uFurInertiaWorld / inertiaMag : vec3(0.0);
    float inertiaSwing = 1.0 - exp(-inertiaMag * 0.85);
    vec3 accelPush = inertiaDir * (inertiaSwing * 0.85) + uFurInertiaWorld * 0.12
                   - frameR * (clamp(uRunnerCurve.x, -1.5, 1.5) * 0.22);

    vec3 windPush = windDir * (windLoad * (0.38 + 0.22 * wave)) + accelPush + shakePush;

    vec3 comb = groom * 0.85 + vec3(0.0, -0.14, 0.0) + windPush;
    vec3 tangBend = comb - n * min(0.0, dot(comb, n));
    if (furMask >= 0.03) {
        p += n * (strandLen * h * 0.94) + tangBend * (strandLen * h * h * 0.65);
    }

    vec3 sheenWave = windDir * (windLoad * 0.30 * wave) + shakePush * 0.35 + accelPush * 0.25;
    vFurTangent = normalize(mix(n, normalize(tangBend + sheenWave + groom * 0.3 + vec3(1e-5)), 0.45 + 0.45 * h));
    vec3 prtV = normalize(uEye - p);
    vec3 prtL = normalize(uSun);
    float coatRough = mix(0.48, 0.34, clamp(uFurStyle * 0.5, 0.0, 1.0));
    float coatLuma = mix(0.42, 0.58, smoothstep(-0.08, 0.14, position.y));
    vPrtScatter = evalFurNeuralPRT(
        vec4(dot(n, prtL), clamp(dot(n, prtV), 0.0, 1.0), dot(prtL, prtV), dot(vFurTangent, prtL)),
        vec4(dot(vFurTangent, prtV), h, coatRough, coatLuma));
    wPos = p;
    wNormal = n;
    shadowCoord = uLight * vec4(p, 1.0);
    gl_Position = uVP * vec4(p, 1.0);
}
)GLSL";
}

inline std::string dedicatedFrag() {
  return std::string("#version 330 core\n") + R"GLSL(
in vec3 wPos, wNormal, vRestPos, vRestNormal, vFurTangent;
in vec2 vMeshUV;
in vec4 shadowCoord, vPrtScatter;
in float vFurHeight, vFurMask;
out vec4 outColor;
uniform vec3 uEye, uSun;
uniform sampler2D shadowMap;
uniform sampler2DArray runnerPack;
uniform sampler2D uFurMap;
uniform float uHasRunnerTex;
)GLSL" + sharedLightingGLSL + R"GLSL(
vec4 sampleFurField3D(vec3 restPos, vec3 restN, float scale) {
    vec3 w = pow(abs(restN), vec3(4.0));
    w /= max(w.x + w.y + w.z, 1e-4);
    vec3 p = restPos * scale;
    return texture(uFurMap, p.zy) * w.x
         + texture(uFurMap, p.xz + vec2(0.37, 0.71)) * w.y
         + texture(uFurMap, p.xy + vec2(0.73, 0.19)) * w.z;
}

void main() {
    if (vFurMask < 0.03 || vFurHeight < 0.0) discard;
    vec3 N = normalize(wNormal);
    vec3 V = normalize(uEye - wPos);

    // Micro-fine silky fur (32.0 scale -> sub-mm real wildlife fuzz, ZERO chalky stucco!)
    vec4 f = sampleFurField3D(vRestPos, vRestNormal, 32.0);
    float strandID = f.b;
    float strandH = max(f.r * f.g, f.a * 0.92);

    float ndv = clamp(dot(N, V), 0.0, 1.0);
    float fresnel = pow(1.0 - ndv, 1.45);
    float fw = max(fwidth(strandH), 0.05);
    float feather = mix(0.20, 0.34, vFurHeight) + fw;
    float coverage = smoothstep(vFurHeight - feather, vFurHeight + feather * 0.45, strandH + fresnel * 0.18);
    float tipFade = 1.0 - smoothstep(0.72, 1.0, vFurHeight);
    // Keep front-facing center delicate so Tripo's 2K painted coat stays crystal sharp,
    // blooming into soft tactile 3D velvet fuzz on contours and silhouettes!
    float alpha = clamp(coverage * tipFade * mix(0.22, 0.82, fresnel), 0.0, 1.0);
    alpha *= smoothstep(0.03, 0.25, vFurMask);
    if (alpha < 0.015) discard;

    vec4 albAO = uHasRunnerTex > 0.5 ? texture(runnerPack, vec3(vMeshUV, 0.0)) : vec4(0.70, 0.66, 0.60, 1.0);
    vec3 tex = albAO.rgb * mix(0.88, 1.0, albAO.a);
    vec3 albedo = pow(max(tex, vec3(0.001)), vec3(2.2));

    vec3 sp = shadowCoord.xyz / shadowCoord.w * 0.5 + 0.5;
    float sh = (any(lessThan(sp, vec3(0.0))) || any(greaterThan(sp, vec3(1.0))))
                   ? 1.0
                   : float(sp.z - 0.0015 <= texture(shadowMap, sp.xy).r);
    float skyAccess = clamp(0.05 + 0.90 * (0.5 + 0.5 * N.y), 0.15, 0.99);
    vec3 skyLight = vec3(0.33, 0.41, 0.48);
    vec3 groundFill = vec3(0.105, 0.089, 0.065);
    vec3 sunlight = vec3(1.58, 1.29, 0.98);
    vec3 lit = shadeFurLinear(N, V, uSun, vFurTangent, sunlight, skyLight, groundFill,
                              skyAccess, sh, albedo, vFurHeight, strandID, 0.85, vPrtScatter);
    outColor = vec4(furTonemap(lit), alpha);
}
)GLSL";
}

// ---------------------------------------------------------------------------
// 2. Dedicated Silky Multi-Segment Groomed Hair Ribbon Shader (`hairProg`)
// ---------------------------------------------------------------------------
inline std::string hairCardVert(const char *runnerPoseSrc) {
  return std::string("#version 330 core\n") + R"GLSL(
layout(location=0) in vec3 position;   // root rest position
layout(location=1) in vec3 normal;     // root rest smooth normal
layout(location=2) in vec2 texcoord;   // root rigUV
layout(location=3) in float material;  // root kind (70 or 74)
layout(location=4) in vec2 meshUV;     // root Tripo PBR albedo UV
layout(location=5) in vec4 cardData;   // x = cardU (-1..1), y = cardV (0..1), z = baseLen, w = halfW
layout(location=6) in vec4 groomPhase; // xyz = root groom tangent, w = tier (0=ruff,1=mane/plume) + seed
uniform mat4 uVP, uLight;
uniform float uTime;
uniform float uFurStyle;      // 0 = ShortFur, 1 = LongFlowing, 2 = Hybrid
uniform vec3 uEye, uSun;
uniform vec3 uFurWindWorld;
uniform vec3 uFurInertiaWorld;
out vec3 wPos, wNormal, vFurTangent;
out vec2 vCardUV, vBodyUV;
out vec4 shadowCoord, vPrtScatter;
out float vAlong, vCardActive, vLockSeed;
)GLSL" + runnerPoseSrc + furPrtGLSL + R"GLSL(
void main() {
    vec3 rootP = position;
    vec3 rootN = normalize(normal + vec3(1e-6, 0.0, 0.0));
    vec3 groom = groomPhase.xyz;
    int k = int(material + 0.5);
    poseRunner(rootP, rootN, groom, k);

    float tier = floor(groomPhase.w + 1e-4); // 0 = delicate chest/cheek ruff, 1 = golden mane & tail plume
    float seed = fract(groomPhase.w);
    vLockSeed = seed;

    float lenScale = 0.0;
    float widScale = 1.0;
    if (uFurStyle < 0.5) {
        // Short wildlife coat: ultra-subtle wispy chest ruff only (never chunky!)
        lenScale = (tier < 0.5) ? 0.55 : 0.0;
        widScale = 0.72;
    } else if (uFurStyle < 1.5) {
        // Long Flowing Hair: silky 50-85 mm wind-swept golden dorsal mane, plush chest ruff & tail plume!
        lenScale = (tier < 0.5) ? 3.10 : 4.20;
        widScale = 1.20;
    } else {
        // Hybrid: medium chest ruff & dorsal crest
        lenScale = (tier < 0.5) ? 1.75 : 2.25;
        widScale = 0.98;
    }

    if (lenScale <= 0.001) {
        vCardActive = 0.0;
        wPos = rootP; wNormal = rootN; vFurTangent = groom;
        vCardUV = vec2(0.0); vBodyUV = meshUV; vAlong = 0.0;
        shadowCoord = vec4(0.0);
        vPrtScatter = vec4(0.0, 0.0, 0.0, 0.85);
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }
    vCardActive = 1.0;

    float v = cardData.y;
    float lockLen = cardData.z * lenScale;
    float halfW = cardData.w * widScale * (1.0 - 0.62 * v * v);

    // Smooth travelling wind waves + flight slipstream + gravity
    float windSpeed = length(uFurWindWorld);
    vec3 windDir = windSpeed > 1e-4 ? uFurWindWorld / windSpeed : vec3(1.0, 0.0, 0.0);
    float windLoad = 1.0 - exp(-windSpeed * 0.20);
    vec3 windSide = normalize(cross(windDir, abs(windDir.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));

    float alongW = dot(rootP, windDir);
    float phase = seed * 6.283185;
    float gustEnv   = 0.65 + 0.35 * sin(uTime * 1.5 - alongW * 2.0 + phase * 0.4);
    float macroWave = sin(alongW * 8.0 + v * 4.2 - uTime * (4.4 + windSpeed * 0.68) + phase);
    float tipFlut   = sin(alongW * 18.0 + v * 9.0 - uTime * (10.5 + windSpeed * 1.35) + phase * 2.1);

    vec3 frameR = uRunnerFrameR, frameU = uRunnerFrameU, frameF = uRunnerFrameF;
    if (dot(frameR, frameR) + dot(frameU, frameU) + dot(frameF, frameF) < 0.5) {
        frameR = vec3(1.0, 0.0, 0.0); frameU = vec3(0.0, 1.0, 0.0); frameF = vec3(0.0, 0.0, -1.0);
    }

    float isLong = smoothstep(0.018, 0.048, lockLen);
    vec3 windForce = windDir * (windLoad * (2.30 + 0.70 * gustEnv + 0.40 * macroWave))
                   + windSide * (windLoad * (0.30 * macroWave + 0.18 * tipFlut * v))
                   + vec3(0.0, windLoad * 0.20 * macroWave * v, 0.0);

    // Coat-shake centrifugal fling & whip ripple down the spine into lock tips
    float shake = clamp(uRunnerLife.x, 0.0, 1.0);
    float sSpine = (position.z - rigShoulderZ) / (rigHipZ - rigShoulderZ);
    float shakePhase = uRunnerLife.y - 4.6 * clamp(sSpine, -0.8, 2.4) - 2.2 * v + phase * 0.35;
    vec3 barrelRaw = cross(frameF, rootN);
    vec3 barrelTan = dot(barrelRaw, barrelRaw) > 1e-6 ? normalize(barrelRaw) : frameR;
    vec3 shakeForce = barrelTan * (shake * mix(0.95, 1.95, isLong) * cos(shakePhase))
                    + rootN * (shake * mix(0.55, 1.15, isLong) * (0.45 + 0.55 * v))
                    + frameU * (shake * 0.38 * sin(2.0 * shakePhase + phase) * v);

    // Crisp acceleration swing & turn sweep during leaps, hard turns & landings
    float inertiaMag = length(uFurInertiaWorld);
    vec3 inertiaDir = inertiaMag > 1e-4 ? uFurInertiaWorld / inertiaMag : vec3(0.0);
    float inertiaLoad = 1.0 - exp(-inertiaMag * 0.90);
    vec3 inertiaSwing = inertiaDir * (inertiaLoad * mix(0.75, 1.85, isLong) * (0.35 + 0.65 * v))
                      + uFurInertiaWorld * mix(0.18, 0.35, isLong)
                      - frameR * (clamp(uRunnerCurve.x, -1.5, 1.5) * mix(0.16, 0.42, isLong) * v);

    vec3 gravity = vec3(0.0, -mix(0.22, 0.58, isLong), 0.0);
    // Start groomed flush along body flow (NOT sticking straight out perpendicular!)
    vec3 baseDir = normalize(groom + rootN * 0.12);
    vec3 tipDirRaw = groom * 0.72 + gravity + windForce * mix(0.50, 1.85, isLong)
                   + inertiaSwing + shakeForce;
    vec3 tipDir = normalize(tipDirRaw - rootN * min(0.0, dot(tipDirRaw, rootN) * (1.0 - 0.75 * v)) + vec3(1e-5));

    float bendT = pow(v, 1.25);
    vec3 dirMid = normalize(mix(baseDir, tipDir, bendT * 0.70));
    vec3 spineP = rootP + dirMid * (lockLen * v)
                + rootN * (lockLen * mix(0.025, 0.06, isLong) * sin(3.14159265 * v));
    vec3 strandT = normalize(mix(baseDir, tipDir, bendT));

    vec3 viewDir = normalize(uEye - spineP);
    vec3 sideSurf = cross(strandT, rootN);
    vec3 sideView = cross(strandT, viewDir);
    if (dot(sideSurf, sideView) < 0.0) sideView = -sideView;
    vec3 sideDir = normalize(mix(
        length(sideSurf) > 1e-4 ? normalize(sideSurf) : vec3(1.0, 0.0, 0.0),
        length(sideView) > 1e-4 ? normalize(sideView) : vec3(1.0, 0.0, 0.0),
        0.55
    ));

    vec3 cardN = normalize(cross(sideDir, strandT) + vec3(1e-5));
    if (dot(cardN, rootN) < 0.0) cardN = -cardN;
    vec3 p = spineP + sideDir * (cardData.x * halfW)
           - cardN * (0.14 * halfW * cardData.x * cardData.x);

    wPos = p;
    wNormal = normalize(mix(rootN, cardN, 0.35));
    vFurTangent = strandT;
    vCardUV = vec2(cardData.x * 0.5 + 0.5, v);
    vBodyUV = meshUV;
    vAlong = v;
    vec3 prtN = wNormal;
    vec3 prtV = normalize(uEye - p);
    if (dot(prtN, prtV) < 0.0) prtN = -prtN;
    vec3 prtL = normalize(uSun);
    float prtH = clamp(0.16 + 0.84 * v, 0.0, 1.0);
    float coatRough = mix(0.36, 0.28, tier);
    float coatLuma = mix(0.50, 0.62, tier);
    vPrtScatter = evalFurNeuralPRT(
        vec4(dot(prtN, prtL), clamp(dot(prtN, prtV), 0.0, 1.0), dot(prtL, prtV), dot(strandT, prtL)),
        vec4(dot(strandT, prtV), prtH, coatRough, coatLuma));
    shadowCoord = uLight * vec4(p, 1.0);
    gl_Position = uVP * vec4(p, 1.0);
}
)GLSL";
}

inline std::string hairCardFrag() {
  return std::string("#version 330 core\n") + R"GLSL(
in vec3 wPos, wNormal, vFurTangent;
in vec2 vCardUV, vBodyUV;
in vec4 shadowCoord, vPrtScatter;
in float vAlong, vCardActive, vLockSeed;
out vec4 outColor;
uniform vec3 uEye, uSun;
uniform sampler2D shadowMap;
uniform sampler2DArray runnerPack;
uniform sampler2D uHairCardTex;
uniform float uHasRunnerTex;
uniform float uHairPass;
)GLSL" + sharedLightingGLSL + R"GLSL(
void main() {
    if (vCardActive < 0.5) discard;
    vec4 card = texture(uHairCardTex, vCardUV);
    float opacity = card.r;
    if (opacity < 0.03) discard;

    float strandShade = card.g;
    float strandID = fract(card.b + vLockSeed * 0.73);
    vec3 N = normalize(wNormal);
    vec3 V = normalize(uEye - wPos);
    if (dot(N, V) < 0.0) N = -N;

    vec4 albAO = uHasRunnerTex > 0.5 ? texture(runnerPack, vec3(vBodyUV, 0.0)) : vec4(0.70, 0.66, 0.60, 1.0);
    vec3 tex = albAO.rgb * mix(0.84, 1.02, strandShade);
    vec3 albedo = pow(max(tex, vec3(0.001)), vec3(2.2));

    vec3 sp = shadowCoord.xyz / shadowCoord.w * 0.5 + 0.5;
    float sh = (any(lessThan(sp, vec3(0.0))) || any(greaterThan(sp, vec3(1.0))))
                   ? 1.0
                   : float(sp.z - 0.0016 <= texture(shadowMap, sp.xy).r);
    float skyAccess = clamp(0.08 + 0.88 * (0.5 + 0.5 * N.y), 0.15, 0.99);
    vec3 skyLight = vec3(0.33, 0.41, 0.48);
    vec3 groundFill = vec3(0.105, 0.089, 0.065);
    vec3 sunlight = vec3(1.58, 1.29, 0.98);

    vec3 lit = shadeFurLinear(N, V, uSun, vFurTangent, sunlight, skyLight, groundFill,
                              skyAccess, sh, albedo, clamp(0.16 + 0.84 * vAlong, 0.0, 1.0), strandID, 1.15, vPrtScatter);
    outColor = vec4(furTonemap(lit), clamp(opacity * 0.86, 0.0, 1.0));
}
)GLSL";
}

} // namespace fur_system
