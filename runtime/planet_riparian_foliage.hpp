#pragma once
#include "solid_props.hpp"
#include "planet_biosphere.hpp"
#include "planet_foliage_indirect.hpp"
#include "planet_foliage_tips.hpp"
#include "planet_shore_props.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

// Real-foliage Riparian & Rocky Intertidal Coast procedural geometry renderer:
//   - Brackwater Estuary: Real 3D branching stilt-root mangroves with airy
//     alpha-cutout emerald-olive mangrove leaf cards, arching wine-crimson
//     terminal shoots, hanging Spanish-moss curtains, fresh jade palmate
//     saplings, dense 3D marsh sedges/reeds, submerged angular river stones,
//     and dramatic steep terraced columnar basalt canyon cliff buttresses.
//   - Intertidal Coast: Sharp angular fractured flat-topped dark basalt shelf
//     ledges carved with recessed crystal-clear glassy tidepools, real 3D
//     radiating crimson & seafoam-teal anemones, glossy wet domes, draped wet
//     bull-kelp ribbons, chalky barnacle crusts, midnight-blue mussel beds,
//     and coarse coastal cliff tussocks.
// Zero Tripo tree .glb/.pbrbin blobs or rounded cobble-dome blobs are used.
namespace planet::riparian_foliage {

using Ground = shore::Ground;
using jungle::Chart;

inline uint32_t scramble(uint32_t x) { return runner_obstacles::bioScramble(x); }

inline float hash01(uint32_t s) {
  return float(scramble(s) >> 8) * (1.f / 16777216.f);
}

inline float ease(float lo, float hi, float v) {
  float t = std::clamp((v - lo) / (hi - lo), 0.f, 1.f);
  return t * t * (3.f - 2.f * t);
}

inline float hash2(int x, int y, uint32_t seed) {
  uint32_t h = scramble(uint32_t(x) * 374761393u ^ uint32_t(y) * 668265263u ^ seed);
  return float(h >> 8) * (1.f / 16777216.f);
}

inline float noise2(float x, float y, uint32_t seed) {
  int ix = int(std::floor(x)), iy = int(std::floor(y));
  float fx = x - float(ix), fy = y - float(iy);
  fx = fx * fx * (3.f - 2.f * fx);
  fy = fy * fy * (3.f - 2.f * fy);
  float a = hash2(ix, iy, seed), b = hash2(ix + 1, iy, seed);
  float c = hash2(ix, iy + 1, seed), d = hash2(ix + 1, iy + 1, seed);
  return (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy;
}

inline float fbm2(float x, float y, uint32_t seed) {
  float s = 0.55f * noise2(x, y, seed);
  s += 0.30f * noise2(x * 2.07f + 3.1f, y * 2.07f - 1.7f, seed + 19u);
  s += 0.15f * noise2(x * 4.19f - 2.3f, y * 4.19f + 4.9f, seed + 47u);
  return s;
}

// Shape of a Brackwater gorge wall, shared by its mesh and by whatever is
// planted on it. `u` runs 0..1 along the wall; lengths are unscaled metres
// above the wall's foot, which stands on still water.
constexpr uint32_t cliffSeeds[2]{9901u, 7723u};
constexpr float cliffSpan = 216.f, cliffBenchDepth = 23.f, cliffBenchRise = 11.f, cliffLean = .085f;
struct CliffRim {
  float lower, upper; // rim of the lower and upper column tiers
  float env;          // the wall sinks to nothing at either end
  float buttress;     // how far the face stands forward here
  float gully;        // 0..1 where runoff has cut a chute through both tiers
};
inline CliffRim cliffRim(uint32_t seed, float u) {
  float taper = std::pow(ease(0.f, .06f, u) * (1.f - ease(.94f, 1.f, u)), .7f);
  float env = .10f + .90f * taper;
  float gully = ease(.60f, .80f, fbm2(u * 9.f, 2.1f, seed + 21u));
  return {(28.f + 6.5f * (fbm2(u * 3.1f, .4f, seed + 3u) - .5f) - 6.f * gully) * env,
          (68.f + 19.f * (fbm2(u * 2.3f, 1.7f, seed + 5u) - .5f) - 13.f * gully) * env, env,
          12.f * (fbm2(u * 6.f, .3f, seed + 11u) - .5f) - 5.5f * gully, gully};
}
// A point on the mossy bench that slopes up between the tiers, `across` 0..1 from its lip.
inline V3 cliffBenchPoint(uint32_t seed, float u, float across) {
  CliffRim rim = cliffRim(seed, u);
  float foot = shore::gorgeApronHeight(0.f) * rim.env;
  return {(u - .5f) * cliffSpan, rim.lower + cliffBenchRise * across * rim.env,
          -cliffLean * (rim.lower - foot) + rim.buttress - cliffBenchDepth * across * rim.env};
}

enum MeshKind {
  MangroveHeroA = 0,
  MangroveHeroB,
  MangroveSmall,
  PalmateSapling,
  RiparianSedgeClump,
  RiparianReedClump,
  AngularRiverStone,
  MarshNodulePatch,
  CanyonBasaltCliff,
  RiverSandBank,
  SubmergedKelp,
  BasaltShelfSlabA,
  BasaltShelfSlabB,
  BasaltSteppedLedge,
  AnemoneCrimson,
  AnemoneTeal,
  GlossyPoolDome,
  DrapedKelpRibbon,
  BarnacleCrustPatch,
  MusselBedCluster,
  CoastalTussock,
  AngularCoastBoulder,
  CanyonBasaltCliffB,
  MeshKindCount
};

struct Vertex {
  V3 pos;
  V3 normal;
  V3 uvMat; // u, v, materialId
  V3 extra; // ao, bendFlex, tintSeed
};
static_assert(sizeof(Vertex) == 48);

struct GpuInstance {
  V3 rel;
  float scale;
  V3 right;
  float phase;
  V3 up;
  float wetLine; // local Y wet-line height above foot
  V3 back;
  float damp;
  float shadeBias;
  float coastFlag; // 0 = brackish estuary, 1 = stormy coastal basalt
  float pad0;
  float pad1;
};
static_assert(sizeof(GpuInstance) == 80);

struct CpuInstance {
  MeshKind kind;
  Axis foot;
  V3 right, up, back;
  float scale;
  float phase;
  float wetLine;
  float damp;
  float shadeBias;
  float coastFlag;
  float reach;
};

struct MeshSlice {
  uint32_t firstIndex = 0;
  uint32_t indexCount = 0;
};

struct PoolWaterVertex {
  V3 pos;    // metres relative to poolOriginD
  V3 normal; // world up
  V3 params; // (edgeFade 0..1, localX, localZ)
};
static_assert(sizeof(PoolWaterVertex) == 36);

// ---- Procedural High-Res Botanical & Geological Texture Bakers ----

struct RiparianTextures {
  GLuint leafColor = 0, leafNormal = 0;
  GLuint crimsonColor = 0;
  GLuint palmateColor = 0;
  GLuint mossCurtainColor = 0;
  GLuint barkColor = 0, barkNormal = 0;
  GLuint basaltColor = 0, basaltNormal = 0;

  static GLuint uploadRGBA(int w, int h, const std::vector<uint8_t> &px, bool srgb, bool clamp) {
    GLuint tex = 0;
    glCreateTextures(GL_TEXTURE_2D, 1, &tex);
    int levels = 1 + int(std::floor(std::log2(double(std::max(w, h)))));
    glTextureStorage2D(tex, levels, srgb ? GL_SRGB8_ALPHA8 : GL_RGBA8, w, h);
    glTextureSubImage2D(tex, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, px.data());
    glGenerateTextureMipmap(tex);
    glTextureParameteri(tex, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTextureParameteri(tex, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    GLint wrap = clamp ? GL_CLAMP_TO_EDGE : GL_REPEAT;
    glTextureParameteri(tex, GL_TEXTURE_WRAP_S, wrap);
    glTextureParameteri(tex, GL_TEXTURE_WRAP_T, wrap);
    glTextureParameterf(tex, GL_TEXTURE_MAX_ANISOTROPY, 8.f);
    return tex;
  }

  static uint8_t u8(float v) {
    return uint8_t(std::clamp(std::lround(v * 255.f), 0l, 255l));
  }

  // Compound tropical mangrove leaf spray (9 glossy pointed elliptical leaves
  // along a slender central twig, with midribs, veins, and crisp alpha cutout).
  static void bakeMangroveSpray(bool crimson, GLuint &outColor, GLuint *outNormal) {
    constexpr int S = 512;
    std::vector<uint8_t> col(size_t(S) * S * 4, 0);
    std::vector<uint8_t> nrm(size_t(S) * S * 4, 128);

    struct LeafSpec { float cx, cy, len, wid, ang, shade; };
    const LeafSpec leaves[] = {
        {0.50f, 0.84f, 0.25f, 0.088f,  0.00f, 1.08f}, // terminal leaf
        {0.34f, 0.72f, 0.24f, 0.085f, -0.58f, 0.98f},
        {0.66f, 0.70f, 0.24f, 0.085f,  0.56f, 1.02f},
        {0.27f, 0.54f, 0.26f, 0.092f, -0.92f, 0.92f},
        {0.73f, 0.52f, 0.26f, 0.092f,  0.90f, 0.96f},
        {0.29f, 0.35f, 0.23f, 0.084f, -1.08f, 0.88f},
        {0.71f, 0.33f, 0.23f, 0.084f,  1.06f, 0.90f},
        {0.39f, 0.20f, 0.19f, 0.072f, -0.78f, 0.82f},
        {0.61f, 0.19f, 0.19f, 0.072f,  0.76f, 0.84f},
    };

    for (int y = 0; y < S; ++y) {
      float v = (float(y) + 0.5f) / float(S);
      for (int x = 0; x < S; ++x) {
        float u = (float(x) + 0.5f) / float(S);
        size_t idx = (size_t(y) * S + size_t(x)) * 4;

        float bestA = 0.f;
        float r = 0.f, g = 0.f, b = 0.f;
        float nx = 0.f, ny = 0.f;

        // Central dark woody twig stem (y = 0.03 .. 0.75)
        float twigX = 0.50f + 0.015f * std::sin(v * 9.0f);
        float twigHalfW = 0.014f * (1.f - 0.55f * v);
        if (v > 0.02f && v < 0.78f) {
          float dTwig = std::abs(u - twigX);
          float ta = 1.f - ease(twigHalfW * 0.65f, twigHalfW * 1.25f, dTwig);
          if (ta > bestA) {
            bestA = ta;
            float cyl = std::clamp((u - twigX) / std::max(twigHalfW, 1e-4f), -1.f, 1.f);
            r = crimson ? 0.14f : 0.13f;
            g = crimson ? 0.07f : 0.11f;
            b = crimson ? 0.06f : 0.07f;
            nx = cyl * 0.55f;
            ny = 0.05f;
          }
        }

        for (int li = 0; li < 9; ++li) {
          const auto &L = leaves[li];
          float dx = u - L.cx, dy = v - L.cy;
          float ca = std::cos(L.ang), sa = std::sin(L.ang);
          float lx = dx * ca + dy * sa;  // across leaf
          float ly = -dx * sa + dy * ca; // along leaf (-len*0.5 .. +len*0.5)
          float t = ly / L.len + 0.5f;   // 0 at base, 1 at pointed tip
          if (t < -0.05f || t > 1.05f) continue;

          // Classic pointed elliptical mangrove leaf outline with subtle organic arch.
          float curve = 0.012f * std::sin(t * 3.14159f);
          float ax = lx - curve;
          float halfW = L.wid * std::sin(std::clamp(t, 0.f, 1.f) * 3.14159f) *
                        (0.86f + 0.28f * std::sin(std::clamp(t, 0.f, 1.f) * 2.2f));
          // Taper cleanly to a crisp drip-tip point.
          halfW *= std::pow(std::max(0.f, 1.f - std::max(0.f, t - 0.62f) / 0.38f), 0.35f);

          float dist = std::abs(ax) - halfW;
          float la = (1.f - ease(-0.005f, 0.006f, dist)) *
                     ease(0.0f, 0.05f, t) * (1.f - ease(0.95f, 1.01f, t));
          if (la > bestA) {
            bestA = la;
            float uNorm = ax / std::max(halfW, 1e-4f);
            float midrib = std::exp(-std::abs(uNorm) * 14.f);
            float veinCoord = t * 14.f - std::abs(uNorm) * 4.2f;
            float veins = std::pow(0.5f + 0.5f * std::sin(veinCoord * 6.28318f), 4.f) *
                          (1.f - midrib) * (1.f - uNorm * uNorm);
            float micro = fbm2(u * 26.f + float(li) * 3.1f, v * 26.f, 701u + uint32_t(li));
            float tipBlend = ease(0.45f, 0.96f, t);

            if (crimson) {
              // Rich dark wine-crimson / burgundy terminal leaves (Brackwater target!).
              float crR = (0.28f + 0.16f * tipBlend + 0.06f * micro) * L.shade;
              float crG = (0.045f + 0.045f * (1.f - tipBlend) + 0.025f * midrib) * L.shade;
              float crB = (0.055f + 0.030f * micro) * L.shade;
              r = crR + 0.04f * midrib;
              g = crG + 0.02f * midrib;
              b = crB;
            } else {
              // Glossy deep emerald-olive tropical mangrove foliage.
              float baseR = (0.055f + 0.055f * micro + 0.035f * midrib + 0.025f * tipBlend) * L.shade;
              float baseG = (0.145f + 0.095f * micro + 0.055f * midrib + 0.035f * tipBlend) * L.shade;
              float baseB = (0.048f + 0.028f * micro + 0.015f * veins) * L.shade;
              r = baseR + 0.015f * veins;
              g = baseG + 0.022f * veins;
              b = baseB;
            }
            // Cupped leaf blade normal + midrib groove.
            float localNx = uNorm * 0.34f + (uNorm > 0.f ? 0.18f : -0.18f) * midrib;
            float localNy = (t - 0.5f) * 0.22f + 0.12f * veins;
            nx = localNx * ca - localNy * sa;
            ny = localNx * sa + localNy * ca;
          }
        }

        // Premultiply-free clean edge dilation tint so mipmaps never bleed black!
        if (bestA < 0.01f) {
          r = crimson ? 0.22f : 0.06f;
          g = crimson ? 0.05f : 0.15f;
          b = crimson ? 0.05f : 0.05f;
        }
        col[idx + 0] = u8(std::pow(std::clamp(r, 0.f, 1.f), 1.f / 2.2f));
        col[idx + 1] = u8(std::pow(std::clamp(g, 0.f, 1.f), 1.f / 2.2f));
        col[idx + 2] = u8(std::pow(std::clamp(b, 0.f, 1.f), 1.f / 2.2f));
        col[idx + 3] = u8(bestA);

        if (outNormal) {
          float nz = std::sqrt(std::max(0.05f, 1.f - nx * nx - ny * ny));
          nrm[idx + 0] = u8(nx * 0.5f + 0.5f);
          nrm[idx + 1] = u8(ny * 0.5f + 0.5f);
          nrm[idx + 2] = u8(nz * 0.5f + 0.5f);
          nrm[idx + 3] = 255;
        }
      }
    }
    outColor = uploadRGBA(S, S, col, true, true);
    if (outNormal) *outNormal = uploadRGBA(S, S, nrm, false, true);
  }

  // Radiating 7-lobed bright fresh jade-green palmate umbrella sapling frond.
  static GLuint bakePalmateFrond() {
    constexpr int S = 512;
    std::vector<uint8_t> col(size_t(S) * S * 4, 0);
    for (int y = 0; y < S; ++y) {
      float v = (float(y) + 0.5f) / float(S) - 0.5f;
      for (int x = 0; x < S; ++x) {
        float u = (float(x) + 0.5f) / float(S) - 0.5f;
        size_t idx = (size_t(y) * S + size_t(x)) * 4;
        float rad = std::hypot(u, v);
        float ang = std::atan2(v, u);
        // 7 distinct broad pointed leaflets radiating from the central hub.
        float bestA = 0.f, rib = 0.f, tRad = 0.f;
        for (int k = 0; k < 7; ++k) {
          float targetA = -3.14159f + (float(k) + 0.5f) * (6.28318f / 7.f);
          float da = std::remainder(ang - targetA, 6.28318f);
          float len = 0.44f - 0.03f * float(k % 2);
          float t = rad / len;
          if (t < 0.f || t > 1.02f) continue;
          float maxDa = 0.36f * std::sin(std::clamp(t, 0.f, 1.f) * 3.14159f) + 0.04f * (1.f - t);
          float a = (1.f - ease(maxDa * 0.86f, maxDa * 1.06f, std::abs(da))) *
                    (1.f - ease(0.92f, 1.01f, t));
          if (a > bestA) {
            bestA = a;
            rib = std::exp(-std::abs(da) * 20.f);
            tRad = t;
          }
        }
        float hub = 1.f - ease(0.055f, 0.075f, rad);
        bestA = std::max(bestA, hub);
        float n = fbm2((u + 0.5f) * 18.f, (v + 0.5f) * 18.f, 919u);
        float r = 0.085f + 0.065f * tRad + 0.04f * rib + 0.03f * n;
        float g = 0.255f + 0.105f * tRad + 0.05f * rib + 0.05f * n;
        float b = 0.115f + 0.045f * (1.f - tRad) + 0.02f * n;
        col[idx + 0] = u8(std::pow(std::clamp(r, 0.f, 1.f), 1.f / 2.2f));
        col[idx + 1] = u8(std::pow(std::clamp(g, 0.f, 1.f), 1.f / 2.2f));
        col[idx + 2] = u8(std::pow(std::clamp(b, 0.f, 1.f), 1.f / 2.2f));
        col[idx + 3] = u8(bestA);
      }
    }
    return uploadRGBA(S, S, col, true, true);
  }

  // Hanging lacy vertical Spanish-moss / epiphyte curtains beneath mangrove boughs.
  static GLuint bakeHangingMoss() {
    constexpr int W = 256, H = 512;
    std::vector<uint8_t> col(size_t(W) * H * 4, 0);
    for (int y = 0; y < H; ++y) {
      float v = (float(y) + 0.5f) / float(H); // 1 at top attachment, 0 at dangling tips
      for (int x = 0; x < W; ++x) {
        float u = (float(x) + 0.5f) / float(W);
        size_t idx = (size_t(y) * W + size_t(x)) * 4;
        float sway = 0.045f * std::sin(v * 7.5f + u * 11.f);
        float strandA = noise2((u + sway) * 18.f, v * 3.2f, 409u);
        float strandB = noise2((u - sway * 0.7f) * 37.f, v * 6.5f, 821u);
        float fuzz = fbm2(u * 48.f, v * 28.f, 613u);
        float lenMask = 0.22f + 0.72f * noise2(u * 9.5f, 1.7f, 523u);
        float vertEnv = ease(1.f - lenMask, 1.f - lenMask + 0.25f, v) * (1.f - ease(0.95f, 1.0f, v));
        float edgeEnv = ease(0.02f, 0.14f, u) * (1.f - ease(0.86f, 0.98f, u));
        float density = (0.55f * strandA + 0.45f * strandB) * (0.65f + 0.55f * fuzz) * vertEnv * edgeEnv;
        float alpha = ease(0.28f, 0.54f, density);
        float r = 0.135f + 0.085f * fuzz;
        float g = 0.195f + 0.095f * fuzz;
        float b = 0.088f + 0.045f * fuzz;
        col[idx + 0] = u8(std::pow(std::clamp(r, 0.f, 1.f), 1.f / 2.2f));
        col[idx + 1] = u8(std::pow(std::clamp(g, 0.f, 1.f), 1.f / 2.2f));
        col[idx + 2] = u8(std::pow(std::clamp(b, 0.f, 1.f), 1.f / 2.2f));
        col[idx + 3] = u8(alpha);
      }
    }
    return uploadRGBA(W, H, col, true, true);
  }

  // Tileable furrowed mossy mangrove bark & sharp fractured volcanic basalt.
  static void bakeTileableSurface(bool basalt, GLuint &outColor, GLuint &outNormal) {
    constexpr int S = 512;
    std::vector<float> height(size_t(S) * S, 0.f);
    std::vector<uint8_t> col(size_t(S) * S * 4, 255);
    std::vector<uint8_t> nrm(size_t(S) * S * 4, 128);

    auto tileN = [](float u, float v, float freq, uint32_t seed) {
      float x = u * freq, y = v * freq;
      int per = int(freq);
      int ix = int(std::floor(x)), iy = int(std::floor(y));
      float fx = x - float(ix), fy = y - float(iy);
      fx = fx * fx * (3.f - 2.f * fx);
      fy = fy * fy * (3.f - 2.f * fy);
      auto h = [&](int a, int b) {
        int wa = ((a % per) + per) % per;
        int wb = ((b % per) + per) % per;
        return hash2(wa, wb, seed);
      };
      float a = h(ix, iy), b = h(ix + 1, iy), c = h(ix, iy + 1), d = h(ix + 1, iy + 1);
      return (a + (b - a) * fx) + ((c + (d - c) * fx) - (a + (b - a) * fx)) * fy;
    };

    for (int y = 0; y < S; ++y) {
      float v = float(y) / float(S);
      for (int x = 0; x < S; ++x) {
        float u = float(x) / float(S);
        size_t i = size_t(y) * S + size_t(x);
        if (basalt) {
          float macro = tileN(u, v, 6.f, 101u);
          float strata = tileN(u, v * 2.f, 12.f, 211u);
          float grainA = tileN(u, v, 24.f, 307u);
          float grainB = tileN(u, v, 64.f, 419u);
          // Crisp cleaved volcanic basalt facets & fine mineral micro-pitting (zero wormy ridges).
          float plane = 0.50f * macro + 0.25f * strata + 0.16f * grainA + 0.09f * grainB;
          float stepFrac = std::floor(plane * 5.f) / 5.f;
          float h = 0.55f * plane + 0.45f * stepFrac - 0.08f * (1.f - grainB);
          height[i] = h;
          float tone = 0.036f + 0.048f * plane + 0.018f * grainB;
          col[i * 4 + 0] = u8(std::pow(std::clamp(tone * 0.88f, 0.f, 1.f), 1.f / 2.2f));
          col[i * 4 + 1] = u8(std::pow(std::clamp(tone * 0.96f, 0.f, 1.f), 1.f / 2.2f));
          col[i * 4 + 2] = u8(std::pow(std::clamp(tone * 1.06f, 0.f, 1.f), 1.f / 2.2f));
          col[i * 4 + 3] = 255;
        } else {
          // Deeply furrowed pale-grey/brown mossy mangrove bark.
          float warp = tileN(u, v, 8.f, 503u) * 0.07f;
          float furrow = tileN(u + warp, v, 24.f, 607u) * 0.6f +
                         tileN(u + warp * 0.5f, v, 48.f, 709u) * 0.4f;
          float ridge = ease(0.24f, 0.78f, furrow);
          float moss = ease(0.50f, 0.78f, tileN(u, v, 12.f, 811u) + 0.22f * ridge);
          float grain = tileN(u, v, 64.f, 911u);
          height[i] = ridge * 0.8f + 0.2f * grain;
          float br = 0.065f + 0.085f * ridge + 0.02f * grain;
          float bg = 0.062f + 0.078f * ridge + 0.02f * grain;
          float bb = 0.052f + 0.060f * ridge + 0.015f * grain;
          // Blend plush dark olive-emerald moss into bark fissures/shoulders.
          float mr = 0.048f + 0.045f * grain;
          float mg = 0.115f + 0.075f * grain;
          float mb = 0.032f + 0.020f * grain;
          float r = br + (mr - br) * moss * 0.58f;
          float g = bg + (mg - bg) * moss * 0.58f;
          float b = bb + (mb - bb) * moss * 0.58f;
          col[i * 4 + 0] = u8(std::pow(std::clamp(r, 0.f, 1.f), 1.f / 2.2f));
          col[i * 4 + 1] = u8(std::pow(std::clamp(g, 0.f, 1.f), 1.f / 2.2f));
          col[i * 4 + 2] = u8(std::pow(std::clamp(b, 0.f, 1.f), 1.f / 2.2f));
          col[i * 4 + 3] = 255;
        }
      }
    }
    float strength = basalt ? 2.1f : 3.2f;
    for (int y = 0; y < S; ++y) {
      int ym = (y - 1 + S) % S, yp = (y + 1) % S;
      for (int x = 0; x < S; ++x) {
        int xm = (x - 1 + S) % S, xp = (x + 1) % S;
        float dx = (height[size_t(y) * S + size_t(xp)] - height[size_t(y) * S + size_t(xm)]) * strength;
        float dy = (height[size_t(yp) * S + size_t(x)] - height[size_t(ym) * S + size_t(x)]) * strength;
        V3 n = unit({-dx, -dy, 1.f});
        size_t i = (size_t(y) * S + size_t(x)) * 4;
        nrm[i + 0] = u8(n.x * 0.5f + 0.5f);
        nrm[i + 1] = u8(n.y * 0.5f + 0.5f);
        nrm[i + 2] = u8(n.z * 0.5f + 0.5f);
        nrm[i + 3] = 255;
      }
    }
    outColor = uploadRGBA(S, S, col, true, false);
    outNormal = uploadRGBA(S, S, nrm, false, false);
  }

  void init() {
    if (leafColor) return;
    bakeMangroveSpray(false, leafColor, &leafNormal);
    bakeMangroveSpray(true, crimsonColor, nullptr);
    palmateColor = bakePalmateFrond();
    mossCurtainColor = bakeHangingMoss();
    bakeTileableSurface(false, barkColor, barkNormal);
    bakeTileableSurface(true, basaltColor, basaltNormal);
  }

  void release() {
    GLuint ids[] = {leafColor, leafNormal, crimsonColor, palmateColor,
                    mossCurtainColor, barkColor, barkNormal, basaltColor, basaltNormal};
    for (GLuint &id : ids) {
      if (id) glDeleteTextures(1, &id);
    }
    leafColor = leafNormal = crimsonColor = palmateColor = mossCurtainColor = 0;
    barkColor = barkNormal = basaltColor = basaltNormal = 0;
  }
};

// ---- Procedural Real 3D Geometry Builders ----

struct MeshBuilder {
  std::vector<Vertex> verts;
  std::vector<uint32_t> inds;

  uint32_t addV(V3 p, V3 n, float u, float v, float mat, float ao, float flex, float tint) {
    uint32_t idx = uint32_t(verts.size());
    verts.push_back({p, unit(n), {u, v, mat}, {ao, flex, tint}});
    return idx;
  }

  void addTri(uint32_t a, uint32_t b, uint32_t c) {
    inds.push_back(a);
    inds.push_back(b);
    inds.push_back(c);
  }

  void addQuad(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    addTri(a, b, c);
    addTri(a, c, d);
  }

  // Swept curved cylindrical tube with organic radius taper, fluting, and UV mapping.
  void addTube(const std::vector<V3> &pts, const std::vector<float> &radii,
               int segs, float mat, float vScale, float fluteAmp, float fluteFreq,
               float aoBase, float aoTop, float flexMax, float tint, bool capEnd = false) {
    if (pts.size() < 2) return;
    uint32_t baseV = uint32_t(verts.size());
    V3 prevRef{1.f, 0.f, 0.f};
    float distAcc = 0.f;
    for (size_t i = 0; i < pts.size(); ++i) {
      if (i > 0) distAcc += std::sqrt(dot(pts[i] - pts[i - 1], pts[i] - pts[i - 1]));
      V3 tang = (i == 0) ? (pts[1] - pts[0])
              : (i + 1 == pts.size()) ? (pts[i] - pts[i - 1])
              : (pts[i + 1] - pts[i - 1]);
      float tLen = std::sqrt(dot(tang, tang));
      tang = tLen > 1e-5f ? tang * (1.f / tLen) : V3{0.f, 1.f, 0.f};
      if (std::abs(dot(tang, prevRef)) > 0.92f)
        prevRef = std::abs(tang.y) < 0.9f ? V3{0.f, 1.f, 0.f} : V3{0.f, 0.f, 1.f};
      V3 right = unit(cross(tang, prevRef));
      V3 fwd = unit(cross(right, tang));
      prevRef = right;

      float t = float(i) / float(pts.size() - 1);
      float ao = aoBase + (aoTop - aoBase) * t;
      float flex = flexMax * t * t;
      for (int s = 0; s <= segs; ++s) {
        float u = float(s) / float(segs);
        float a = u * 6.2831853f;
        float ca = std::cos(a), sa = std::sin(a);
        float flute = 1.f + fluteAmp * std::sin(a * fluteFreq + distAcc * 1.4f);
        float rad = radii[i] * flute;
        V3 dir = unit(right * ca + fwd * sa);
        V3 pos = pts[i] + dir * rad;
        addV(pos, dir, u * 1.5f, distAcc * vScale, mat, ao, flex, tint);
      }
    }
    uint32_t stride = uint32_t(segs + 1);
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
      for (int s = 0; s < segs; ++s) {
        uint32_t a = baseV + uint32_t(i) * stride + uint32_t(s);
        uint32_t b = a + 1;
        uint32_t c = a + stride + 1;
        uint32_t d = a + stride;
        addQuad(a, b, c, d);
      }
    }
    if (capEnd && !pts.empty()) {
      V3 tip = pts.back();
      V3 tDir = unit(pts.back() - pts[pts.size() - 2]);
      uint32_t center = addV(tip + tDir * (radii.back() * 0.5f), tDir, 0.5f, 1.f,
                             mat, aoTop, flexMax, tint);
      uint32_t lastRow = baseV + uint32_t(pts.size() - 1) * stride;
      for (int s = 0; s < segs; ++s)
        addTri(lastRow + uint32_t(s), lastRow + uint32_t(s) + 1, center);
    }
  }

  // Gently arched 3D botanical leaf/shoot card (2x2 subdivided curved quad so it
  // catches grazing sunlight naturally and never looks like a flat billboard!).
  void addBotanicalCard(V3 origin, V3 forward, V3 upHint, float width, float length,
                        float droop, float cup, float mat, float ao, float flex, float tint) {
    V3 fwd = unit(forward);
    V3 side = cross(fwd, upHint);
    if (dot(side, side) < 1e-5f) side = cross(fwd, {0.f, 0.f, 1.f});
    side = unit(side);
    V3 up = unit(cross(side, fwd));

    uint32_t base = uint32_t(verts.size());
    for (int iv = 0; iv <= 2; ++iv) {
      float v = float(iv) * 0.5f;
      for (int iu = 0; iu <= 2; ++iu) {
        float u = float(iu) * 0.5f;
        float sx = (u - 0.5f) * width;
        float sy = v * length;
        float arch = -droop * v * v + cup * (1.f - 4.f * (u - 0.5f) * (u - 0.5f)) * std::sin(v * 3.14159f);
        V3 p = origin + side * sx + fwd * sy + up * arch;
        V3 n = unit(up + side * ((u - 0.5f) * 0.45f) + fwd * (0.25f * v));
        addV(p, n, u, v, mat, ao * (0.76f + 0.24f * v), flex * (0.35f + 0.65f * v), tint);
      }
    }
    for (int iv = 0; iv < 2; ++iv) {
      for (int iu = 0; iu < 2; ++iu) {
        uint32_t a = base + uint32_t(iv * 3 + iu);
        addQuad(a, a + 1, a + 4, a + 3);
      }
    }
  }

  // Sharp angular fractured polygonal basalt column / stepped flat-topped slab.
  void addFracturedPrism(V3 center, float rx, float rz, float hBot, float hTop,
                         int sides, float yaw, float bevelFrac, float roughSide,
                         uint32_t seed, float mat, float tint) {
    if (sides < 5) sides = 6;
    std::vector<float> angs(size_t(sides), 0.f), rads(size_t(sides), 0.f);
    for (int i = 0; i < sides; ++i) {
      float jitterA = (hash01(seed + uint32_t(i) * 17u) - 0.5f) * (2.4f / float(sides));
      angs[size_t(i)] = yaw + (float(i) / float(sides)) * 6.2831853f + jitterA;
      rads[size_t(i)] = 0.78f + 0.42f * hash01(seed + uint32_t(i) * 31u + 5u);
    }
    float hMid = hTop - std::max(0.03f, (hTop - hBot) * bevelFrac);
    float tiltX = (hash01(seed + 91u) - 0.5f) * 0.06f;
    float tiltZ = (hash01(seed + 97u) - 0.5f) * 0.06f;

    auto ringPt = [&](int i, float radScale, float yBase) -> V3 {
      float a = angs[size_t(i % sides)];
      float r = rads[size_t(i % sides)] * radScale;
      float px = std::cos(a) * rx * r;
      float pz = std::sin(a) * rz * r;
      float py = yBase + px * tiltX + pz * tiltZ;
      return {center.x + px, center.y + py, center.z + pz};
    };

    // Flat-topped beveled top face (with crisp flat upward normal for wet sky specular!)
    V3 topN = unit({-tiltX, 1.f, -tiltZ});
    V3 topC{center.x, center.y + hTop, center.z};
    uint32_t cIdx = addV(topC, topN, center.x * 0.5f, center.z * 0.5f, mat, 1.0f, 0.f, tint);
    std::vector<uint32_t> topRing;
    topRing.reserve(size_t(sides));
    for (int i = 0; i < sides; ++i) {
      V3 p = ringPt(i, 0.88f, hTop);
      topRing.push_back(addV(p, topN, p.x * 0.5f, p.z * 0.5f, mat, 0.96f, 0.f, tint));
    }
    for (int i = 0; i < sides; ++i)
      addTri(cIdx, topRing[size_t(i)], topRing[size_t((i + 1) % sides)]);

    // Sharp beveled cleavage rim + cleaved vertical fracture faces (hard per-face normals!)
    for (int i = 0; i < sides; ++i) {
      int j = (i + 1) % sides;
      V3 t0 = ringPt(i, 0.88f, hTop), t1 = ringPt(j, 0.88f, hTop);
      float s0 = 1.0f + (hash01(seed + 200u + uint32_t(i) * 7u) - 0.5f) * roughSide;
      float s1 = 1.0f + (hash01(seed + 200u + uint32_t(j) * 7u) - 0.5f) * roughSide;
      V3 m0 = ringPt(i, s0, hMid), m1 = ringPt(j, s1, hMid);
      V3 b0 = ringPt(i, s0 * 1.07f, hBot), b1 = ringPt(j, s1 * 1.07f, hBot);

      // Bevel face
      V3 bn = unit(cross(m1 - t0, t1 - t0));
      if (dot(bn, m0 - center) < 0.f) bn = bn * -1.f;
      uint32_t bv0 = addV(t0, bn, t0.x * 0.6f, t0.y * 0.6f, mat, 0.92f, 0.f, tint);
      uint32_t bv1 = addV(t1, bn, t1.x * 0.6f, t1.y * 0.6f, mat, 0.92f, 0.f, tint);
      uint32_t bv2 = addV(m1, bn, m1.x * 0.6f, m1.y * 0.6f, mat, 0.82f, 0.f, tint);
      uint32_t bv3 = addV(m0, bn, m0.x * 0.6f, m0.y * 0.6f, mat, 0.82f, 0.f, tint);
      addQuad(bv0, bv1, bv2, bv3);

      // Vertical fractured basalt wall face
      V3 wn = unit(cross(b1 - m0, m1 - m0));
      if (dot(wn, m0 - center) < 0.f) wn = wn * -1.f;
      float u0 = float(i) * 0.45f, u1 = float(i + 1) * 0.45f;
      uint32_t wv0 = addV(m0, wn, u0, hMid * 0.55f, mat, 0.78f, 0.f, tint);
      uint32_t wv1 = addV(m1, wn, u1, hMid * 0.55f, mat, 0.78f, 0.f, tint);
      uint32_t wv2 = addV(b1, wn, u1, hBot * 0.55f, mat, 0.42f, 0.f, tint);
      uint32_t wv3 = addV(b0, wn, u0, hBot * 0.55f, mat, 0.42f, 0.f, tint);
      addQuad(wv0, wv1, wv2, wv3);
    }
  }

  // Real 3D branching stilt-root mangrove tree (ZERO clay blobs!).
  void buildMangrove(uint32_t seed, bool hero, bool small) {
    float H = small ? 3.2f : (hero ? 7.10f : 5.6f);
    float rootRise = small ? 1.15f : (hero ? 1.98f : 1.85f);
    int numStilts = small ? 7 : (hero ? 9 : 9);

    // 1. Sculptural gnarled wading stilt/buttress roots flaring out from a stocky fluted
    //    trunk base and arching steeply into shallow water with bright open arches underneath!
    for (int i = 0; i < numStilts; ++i) {
      float a = (float(i) / float(numStilts)) * 6.2831853f +
                (hash01(seed + uint32_t(i) * 19u) - 0.5f) * (hero ? 0.30f : 0.42f);
      float ca = std::cos(a), sa = std::sin(a);
      float attachY = rootRise * (hero ? (0.76f + 0.28f * hash01(seed + 40u + uint32_t(i) * 7u))
                                       : (0.76f + 0.32f * hash01(seed + 40u + uint32_t(i) * 7u)));
      float reachR = (small ? 1.15f : (hero ? 1.96f : 2.15f)) * (0.78f + 0.36f * hash01(seed + 80u + uint32_t(i) * 11u));
      float rBase = (small ? 0.15f : (hero ? 0.27f : 0.27f)) * (0.86f + 0.28f * hash01(seed + 120u + uint32_t(i) * 5u));
      std::vector<V3> pts;
      std::vector<float> rads;
      for (int k = 0; k <= 10; ++k) {
        float t = float(k) / 10.f;
        // Broad gnarled buttress flare curving steeply down into the glassy water!
        float outR = hero ? (reachR * (0.16f + 0.84f * std::pow(t, 0.58f)))
                          : (reachR * std::pow(t, 0.58f));
        float y = hero ? (attachY * (1.f - std::pow(t, 1.72f)) + 0.18f * std::sin(t * 3.14159f) - 0.95f * std::pow(t, 2.6f))
                       : (attachY * (1.f - std::pow(t, 1.50f)) - 1.05f * std::pow(t, 2.2f));
        float gnarl = (hero ? 0.15f : 0.14f) * std::sin(t * 6.8f + float(i) * 1.9f);
        pts.push_back({ca * outR - sa * gnarl, y, sa * outR + ca * gnarl});
        rads.push_back(rBase * (1.f - 0.44f * t));
      }
      addTube(pts, rads, 7, 0.f, 0.55f, 0.18f, 3.f, 0.82f, 0.58f, 0.01f, hash01(seed + uint32_t(i)));

      if (!small && (hero ? (i % 3 == 0) : (i % 2 == 0))) {
        V3 midPt = pts[5];
        float fa = a + (i % 2 == 0 ? 0.34f : -0.34f);
        float fReach = reachR * 1.20f;
        std::vector<V3> fpts;
        std::vector<float> frads;
        for (int k = 0; k <= 6; ++k) {
          float t = float(k) / 6.f;
          V3 target{std::cos(fa) * fReach, -0.95f, std::sin(fa) * fReach};
          V3 p = midPt * (1.f - t) + target * t;
          p.y += std::sin(t * 3.14159f) * 0.24f;
          fpts.push_back(p);
          frads.push_back(rads[5] * 0.72f * (1.f - 0.42f * t));
        }
        addTube(fpts, frads, 5, 0.f, 0.55f, 0.12f, 2.f, 0.76f, 0.54f, 0.01f, hash01(seed + 300u + uint32_t(i)));
      }
    }

    // 2. Thick gnarled leaning fluted mossy trunk rising cleanly ABOVE the open stilt-root arches.
    float leanX = small ? 0.22f : (hero ? -0.30f : 0.38f);
    float leanZ = small ? 0.10f : -0.14f;
    std::vector<V3> trunkPts;
    std::vector<float> trunkRads;
    float trunkBaseY = hero ? (rootRise * 0.58f) : (rootRise * 0.52f);
    float trunkTopY = H * 0.74f;
    for (int k = 0; k <= 10; ++k) {
      float t = float(k) / 10.f;
      float y = trunkBaseY + (trunkTopY - trunkBaseY) * t;
      float twist = std::sin(t * 4.2f + float(seed % 7)) * (small ? 0.12f : 0.24f);
      trunkPts.push_back({leanX * t * t + twist, y, leanZ * t + twist * 0.45f});
      float r = (small ? 0.28f : (hero ? 0.56f : 0.48f)) *
                (1.16f * std::exp(-t * 1.65f) + 0.54f * (1.f - 0.40f * t));
      trunkRads.push_back(r);
    }
    addTube(trunkPts, trunkRads, 10, 0.f, 0.48f, 0.22f, 5.f, 0.80f, 0.96f, 0.04f, 0.5f, true);

    // 3. Sweeping horizontal & gently ascending gnarled boughs + secondary limbs
    //    + lush hanging Spanish-moss curtains + fuller airy alpha-cutout leaf cards!
    int numBoughs = small ? 5 : (hero ? 9 : 6);
    for (int b = 0; b < numBoughs; ++b) {
      float frac = (hero ? 0.58f : 0.42f) + (hero ? 0.40f : 0.56f) * (float(b) / float(std::max(1, numBoughs - 1)));
      size_t idx = std::min(trunkPts.size() - 1, size_t(std::round(frac * float(trunkPts.size() - 1))));
      V3 start = trunkPts[idx];
      float ba = (float(b) / float(numBoughs)) * 6.2831853f +
                 (hash01(seed + 400u + uint32_t(b) * 17u) - 0.5f) * 0.46f;
      if (hero && b == 0) ba = 3.06f; // Sweeping left over water
      if (hero && b == 1) ba = 0.06f; // Dramatic long horizontal right bough
      if (hero && b == 2) ba = 2.62f;
      if (hero && b == 3) ba = 0.32f;
      if (hero && b == 4) ba = 2.18f;

      float bLen = (small ? 1.90f : (hero ? (b == 1 ? 5.15f : 4.10f) : 3.35f)) *
                   (0.78f + 0.34f * hash01(seed + 450u + uint32_t(b) * 13u));
      float bRise = (b >= numBoughs - 2) ? (small ? 0.90f : 1.65f)
                                         : (small ? 0.32f : 0.24f + 0.36f * hash01(seed + 480u + uint32_t(b)));
      float ca = std::cos(ba), sa = std::sin(ba);
      V3 dirH{ca, 0.f, sa};
      V3 perpH{-sa, 0.f, ca};

      std::vector<V3> bpts;
      std::vector<float> brads;
      float r0 = trunkRads[idx] * (0.50f + 0.14f * (1.f - frac));
      for (int k = 0; k <= 8; ++k) {
        float t = float(k) / 8.f;
        float sway = std::sin(t * 5.2f + float(b) * 1.3f) * 0.18f * bLen * 0.24f;
        float arch = std::sin(t * 3.14159f) * 0.24f;
        V3 p = start + dirH * (bLen * t) + perpH * sway + V3{0.f, bRise * std::pow(t, 0.85f) + arch, 0.f};
        bpts.push_back(p);
        brads.push_back(std::max(0.030f, r0 * (1.f - 0.78f * t)));
      }
      addTube(bpts, brads, 6, 0.f, 0.52f, 0.12f, 3.f, 0.82f, 0.96f, 0.14f, hash01(seed + 500u + uint32_t(b)), true);

      // Draped lacy hanging Spanish-moss curtains hanging cleanly under outer horizontal boughs
      // (starting at m=3 on hero so the central trunk & stilt-root silhouette stay crisp!).
      if (!small && b < 7) {
        int mStart = hero ? 3 : 2;
        for (int m = mStart; m <= 7; ++m) {
          if (m % 2 == 1 && !hero) continue;
          V3 mp = bpts[size_t(m)] - V3{0.f, brads[size_t(m)] * 0.45f, 0.f};
          float mLen = (hero ? 1.35f : 1.15f) * (0.72f + 0.48f * hash01(seed + 600u + uint32_t(b * 9 + m)));
          float mWid = 0.72f + 0.34f * hash01(seed + 620u + uint32_t(b * 9 + m));
          for (int c = 0; c < 2; ++c) {
            float ca2 = ba + float(c) * 1.52f;
            V3 side{std::cos(ca2), 0.f, std::sin(ca2)};
            uint32_t base = uint32_t(verts.size());
            V3 nrm = unit(cross(side, {0.f, -1.f, 0.f}));
            addV(mp - side * (mWid * 0.5f), nrm, 0.f, 1.f, 4.f, 0.88f, 0.14f, hash01(seed + uint32_t(b * 13 + m)));
            addV(mp + side * (mWid * 0.5f), nrm, 1.f, 1.f, 4.f, 0.88f, 0.14f, hash01(seed + uint32_t(b * 13 + m)));
            addV(mp + side * (mWid * 0.5f) - V3{0.f, mLen, 0.f}, nrm, 1.f, 0.f, 4.f, 0.80f, 0.48f, hash01(seed + uint32_t(b * 13 + m)));
            addV(mp - side * (mWid * 0.5f) - V3{0.f, mLen, 0.f}, nrm, 0.f, 0.f, 4.f, 0.80f, 0.48f, hash01(seed + uint32_t(b * 13 + m)));
            addQuad(base, base + 1, base + 2, base + 3);
          }
        }
      }

      // Secondary sub-branches + lush cohesive emerald-olive alpha-cutout mangrove leaf clusters!
      int numTwigs = small ? 4 : (hero ? 7 : 5);
      for (int tw = 0; tw < numTwigs; ++tw) {
        size_t ti = 1 + size_t(tw) * (bpts.size() - 2) / size_t(std::max(1, numTwigs - 1));
        ti = std::min(ti, bpts.size() - 1);
        V3 tStart = bpts[ti];
        float sideSign = (tw % 2 == 0) ? 1.f : -1.f;
        float ta = ba + sideSign * (0.38f + 0.50f * hash01(seed + 700u + uint32_t(b * 11 + tw)));
        float tLen = (small ? 0.78f : 1.32f) * (0.75f + 0.42f * hash01(seed + 740u + uint32_t(b * 11 + tw)));
        V3 tDir = unit({std::cos(ta), 0.18f + 0.30f * hash01(seed + 780u + uint32_t(b * 11 + tw)), std::sin(ta)});
        V3 tMid = tStart + tDir * (tLen * 0.52f);
        V3 tEnd = tStart + tDir * tLen + V3{0.f, 0.12f, 0.f};
        addTube({tStart, tMid, tEnd}, {brads[ti] * 0.74f, brads[ti] * 0.44f, 0.016f},
                4, 0.f, 0.6f, 0.05f, 2.f, 0.82f, 0.96f, 0.22f, 0.5f, true);

        int sprays = small ? 5 : (hero ? 8 : 6);
        for (int sp = 0; sp < sprays; ++sp) {
          uint32_t ss = seed + 900u + uint32_t(b * 47 + tw * 11 + sp);
          float sa2 = ta + (hash01(ss) - 0.5f) * 2.6f;
          float pitch = -0.14f + 0.46f * hash01(ss + 1u);
          V3 cardFwd = unit({std::cos(sa2) * std::cos(pitch), std::sin(pitch), std::sin(sa2) * std::cos(pitch)});
          V3 cardOrig = (sp < 3 ? tStart : (sp < 6 ? tMid : tEnd)) +
                        V3{(hash01(ss + 2u) - 0.5f) * 0.44f,
                           (hash01(ss + 3u) - 0.42f) * 0.30f,
                           (hash01(ss + 4u) - 0.5f) * 0.44f};
          float cw = (small ? 0.82f : 1.24f) * (0.82f + 0.38f * hash01(ss + 5u));
          float cl = cw * (1.12f + 0.24f * hash01(ss + 6u));
          addBotanicalCard(cardOrig, cardFwd, {0.f, 1.f, 0.f}, cw, cl, 0.26f * cl, 0.12f * cw,
                           1.f, 0.76f + 0.24f * frac, 0.42f + 0.22f * frac, hash01(ss + 7u));
        }
      }

      // Iconic arching wine-crimson terminal mangrove leaf shoots curving off
      // the outer horizontal & upper crown bough tips (matches Brackwater target!).
      if (!small && (b >= numBoughs - 3 || (hero && (b == 0 || b == 1 || b == 3)))) {
        V3 tip = bpts.back();
        int cShoots = hero ? 3 : 2;
        for (int cs = 0; cs < cShoots; ++cs) {
          uint32_t ss = seed + 1400u + uint32_t(b * 19 + cs * 7);
          float ca3 = ba + (float(cs) - 0.5f * float(cShoots - 1)) * 0.52f;
          float elev = 0.22f + 0.34f * hash01(ss + 1u);
          V3 sFwd = unit({std::cos(ca3) * std::cos(elev), std::sin(elev), std::sin(ca3) * std::cos(elev)});
          float sw = (hero ? 1.18f : 0.92f) * (0.85f + 0.28f * hash01(ss + 2u));
          float sl = sw * 1.48f;
          addBotanicalCard(tip - sFwd * 0.20f, sFwd, {0.f, 1.f, 0.f}, sw, sl, 0.48f * sl, 0.12f * sw,
                           2.f, 0.92f, 0.62f, hash01(ss + 3u));
        }
      }
    }
  }

  // Fresh jade-green palmate umbrella sapling tucked beside the hero mangrove trunk.
  void buildPalmateSapling(uint32_t seed) {
    int stems = 5;
    for (int i = 0; i < stems; ++i) {
      float a = (float(i) / float(stems)) * 6.2831853f + hash01(seed + uint32_t(i) * 11u) * 0.6f;
      float h = 1.65f + 1.05f * hash01(seed + 40u + uint32_t(i) * 7u);
      float out = 0.42f + 0.48f * hash01(seed + 80u + uint32_t(i) * 13u);
      V3 p0{std::cos(a) * 0.14f, -0.25f, std::sin(a) * 0.14f};
      V3 p1{std::cos(a) * out * 0.45f, h * 0.55f, std::sin(a) * out * 0.45f};
      V3 p2{std::cos(a) * out, h, std::sin(a) * out};
      addTube({p0, p1, p2}, {0.045f, 0.032f, 0.022f}, 5, 0.f, 0.8f, 0.04f, 2.f, 0.65f, 0.92f, 0.18f, 0.4f, true);

      // Broad radiating palmate umbrella frond card tilted gracefully outward!
      V3 tiltDir = unit({std::cos(a) * 0.65f, 0.76f, std::sin(a) * 0.65f});
      V3 fwd = unit(cross(tiltDir, {-std::sin(a), 0.f, std::cos(a)}));
      float sz = 1.05f + 0.42f * hash01(seed + 120u + uint32_t(i));
      // Build radial umbrella disc (3x3 grid drooped around center p2)
      V3 s1 = unit(cross(tiltDir, fwd));
      V3 s2 = unit(cross(s1, tiltDir));
      uint32_t base = uint32_t(verts.size());
      for (int iv = 0; iv <= 2; ++iv) {
        float v = float(iv) * 0.5f;
        for (int iu = 0; iu <= 2; ++iu) {
          float u = float(iu) * 0.5f;
          float dx = (u - 0.5f) * sz, dz = (v - 0.5f) * sz;
          float r2 = dx * dx + dz * dz;
          V3 pos = p2 + s1 * dx + s2 * dz - tiltDir * (r2 * 0.34f);
          V3 nrm = unit(tiltDir + (s1 * dx + s2 * dz) * 0.42f);
          addV(pos, nrm, u, v, 3.f, 0.88f, 0.38f, hash01(seed + 160u + uint32_t(i)));
        }
      }
      for (int iv = 0; iv < 2; ++iv)
        for (int iu = 0; iu < 2; ++iu) {
          uint32_t q = base + uint32_t(iv * 3 + iu);
          addQuad(q, q + 1, q + 4, q + 3);
        }
    }
  }

  // Dense 3D olive-emerald marsh sedge / river reed blade clump (mat 5 or 17).
  void buildSedgeClump(uint32_t seed, int blades, float minH, float maxH,
                       float spread, float bladeW, float mat) {
    for (int i = 0; i < blades; ++i) {
      uint32_t s = seed + uint32_t(i) * 29u;
      float r = spread * std::sqrt(hash01(s));
      float pa = hash01(s + 1u) * 6.2831853f;
      float bx = std::cos(pa) * r, bz = std::sin(pa) * r;
      float yaw = pa + (hash01(s + 2u) - 0.5f) * 1.4f;
      float h = minH + (maxH - minH) * hash01(s + 3u);
      float arch = (0.18f + 0.42f * hash01(s + 4u)) * h;
      V3 out{std::cos(yaw), 0.f, std::sin(yaw)};
      V3 side{-out.z, 0.f, out.x};
      float tint = hash01(s + 5u);

      uint32_t base = uint32_t(verts.size());
      constexpr int segs = 4;
      for (int k = 0; k <= segs; ++k) {
        float t = float(k) / float(segs);
        float w = bladeW * (1.f - 0.92f * t * t);
        V3 center = {bx + out.x * (arch * t * t), h * t - 0.14f * arch * t * t * t, bz + out.z * (arch * t * t)};
        V3 n = unit(V3{out.x * 0.4f, 0.85f, out.z * 0.4f});
        float ao = 0.48f + 0.52f * t;
        addV(center - side * w, n, 0.f, t, mat, ao, t * t, tint);
        addV(center + side * w, n, 1.f, t, mat, ao, t * t, tint);
      }
      for (int k = 0; k < segs; ++k) {
        uint32_t a = base + uint32_t(k * 2);
        addQuad(a, a + 1, a + 3, a + 2);
      }
    }
  }

  // Water-worn rounded mossy river cobble/boulder (mat==6) or sharp angular coastal basalt boulder (mat==10).
  void buildAngularStone(uint32_t seed, float rx, float ry, float rz, float mat) {
    if (mat < 8.f) {
      // Organic water-worn rounded mossy river cobble/boulder (ZERO flat hexagonal coasters!).
      constexpr int rings = 9, segs = 16;
      uint32_t base = uint32_t(verts.size());
      float tint = hash01(seed + 3u);
      for (int r = 0; r <= rings; ++r) {
        float v = float(r) / float(rings);
        float phi = -0.35f + v * (1.570796f + 0.35f);
        float cp = std::cos(phi), sp = std::sin(phi);
        for (int s = 0; s <= segs; ++s) {
          float u = float(s) / float(segs);
          float th = u * 6.2831853f;
          float ct = std::cos(th), st = std::sin(th);
          float n1 = fbm2(ct * 1.8f + 3.1f, st * 1.8f + sp * 2.2f, seed + 17u);
          float n2 = fbm2(ct * 3.9f - 1.7f, st * 3.9f + sp * 4.1f, seed + 53u);
          float radMod = 0.84f + 0.28f * n1 + 0.08f * (n2 - 0.5f);
          float px = ct * cp * rx * radMod;
          float pz = st * cp * rz * radMod;
          float py = (sp * 0.62f + 0.04f) * ry * (0.86f + 0.24f * n1);
          V3 nrm = unit({ct * cp / std::max(0.1f, rx), (sp + 0.25f) / std::max(0.1f, ry), st * cp / std::max(0.1f, rz)});
          addV({px, py, pz}, nrm, u * 2.0f, v * 1.4f, mat, 0.62f + 0.38f * std::max(0.f, sp), 0.f, tint);
        }
      }
      uint32_t stride = uint32_t(segs + 1);
      for (int r = 0; r < rings; ++r)
        for (int s = 0; s < segs; ++s) {
          uint32_t a = base + uint32_t(r) * stride + uint32_t(s);
          addQuad(a, a + 1, a + stride + 1, a + stride);
        }
      return;
    }
    // Rugged craggy angular volcanic basalt boulder (multi-faceted fractured rock — ZERO smooth concrete boxes!).
    constexpr int rings = 14, segs = 22;
    const size_t totalV = size_t((rings + 1) * (segs + 1));
    std::vector<V3> grid(totalV);
    std::vector<float> aoGrid(totalV, 0.8f);
    float tint = hash01(seed + 3u);
    for (int r = 0; r <= rings; ++r) {
      float v = float(r) / float(rings);
      float phi = -0.35f + v * (1.570796f + 0.35f);
      float cp = std::cos(phi), sp = std::sin(phi);
      for (int s = 0; s <= segs; ++s) {
        float u = float(s) / float(segs);
        float th = u * 6.2831853f;
        float ct = std::cos(th), st = std::sin(th);
        float n1 = fbm2(ct * 2.1f + 1.9f, st * 2.1f + sp * 2.6f, seed + 17u);
        float ridge = 1.f - std::abs(fbm2(ct * 3.8f - 2.3f, st * 3.8f + sp * 3.1f, seed + 53u) * 2.f - 1.f);
        float strata = std::sin(sp * 9.5f + n1 * 2.4f) * 0.055f;
        float radMod = 0.72f + 0.34f * n1 + 0.14f * ridge + strata;
        float px = ct * cp * rx * radMod;
        float pz = st * cp * rz * radMod;
        float py = (sp * 0.64f + 0.02f) * ry * (0.80f + 0.30f * ridge + 0.10f * n1);
        size_t idx = size_t(r * (segs + 1) + s);
        grid[idx] = {px, py, pz};
        aoGrid[idx] = std::clamp(0.48f + 0.46f * std::max(0.f, sp) + 0.12f * ridge, 0.28f, 1.02f);
      }
    }
    uint32_t base = uint32_t(verts.size());
    uint32_t stride = uint32_t(segs + 1);
    auto atB = [&](int r, int s) -> V3 {
      int rr = std::clamp(r, 0, rings);
      int ss = (s % segs + segs) % segs;
      return grid[size_t(rr * (segs + 1) + ss)];
    };
    for (int r = 0; r <= rings; ++r) {
      float v = float(r) / float(rings);
      for (int s = 0; s <= segs; ++s) {
        float u = float(s) / float(segs);
        V3 p = grid[size_t(r * (segs + 1) + s)];
        V3 n = unit(cross(atB(r, s + 1) - atB(r, s - 1), atB(r + 1, s) - atB(r - 1, s)));
        if (dot(n, p) < 0.f) n = n * -1.f;
        if (r == rings) n = {0.f, 1.f, 0.f};
        addV(p, n, u * 2.4f, v * 1.8f, mat, aoGrid[size_t(r * (segs + 1) + s)], 0.f, tint);
      }
    }
    for (int r = 0; r < rings; ++r)
      for (int s = 0; s < segs; ++s) {
        uint32_t a = base + uint32_t(r) * stride + uint32_t(s);
        addQuad(a, a + 1, a + stride + 1, a + stride);
      }
  }

  // Delicate organic cluster of tiny smooth rounded pale turquoise-chalk marsh pebbles/buds.
  void buildMarshNodules(uint32_t seed) {
    for (int i = 0; i < 64; ++i) {
      uint32_t s = seed + uint32_t(i) * 19u;
      float r = 0.68f * std::sqrt(hash01(s));
      float a = hash01(s + 1u) * 6.2831853f;
      float rad = 0.011f + 0.016f * hash01(s + 2u);
      V3 c{std::cos(a) * r * 1.15f, -0.004f, std::sin(a) * r * 0.85f};
      float tint = hash01(s + 4u);
      // Smooth tiny organic rounded dome pebble (ZERO chunky hexagonal blocks!)
      constexpr int rings = 3, segs = 7;
      uint32_t base = uint32_t(verts.size());
      for (int ri = 0; ri <= rings; ++ri) {
        float phi = (float(ri) / float(rings)) * 1.570796f;
        float cp = std::cos(phi), sp = std::sin(phi);
        for (int si = 0; si <= segs; ++si) {
          float th = (float(si) / float(segs)) * 6.2831853f;
          V3 nrm = unit({std::cos(th) * cp, sp + 0.15f, std::sin(th) * cp});
          V3 pos{c.x + std::cos(th) * cp * rad, c.y + sp * rad * 0.78f, c.z + std::sin(th) * cp * rad * 0.92f};
          addV(pos, nrm, 0.5f, float(ri) / float(rings), 7.f, 0.62f + 0.38f * sp, 0.f, tint);
        }
      }
      uint32_t stride = uint32_t(segs + 1);
      for (int ri = 0; ri < rings; ++ri)
        for (int si = 0; si < segs; ++si) {
          uint32_t q = base + uint32_t(ri) * stride + uint32_t(si);
          addQuad(q, q + 1, q + stride + 1, q + stride);
        }
    }
  }

  // Terraced columnar basalt escarpment for the Brackwater gorge: a bank apron
  // at the waterline, two near-vertical tiers of jointed columns, a mossy
  // bench between them and a plateau on top. Each column owns six grid
  // vertices so its joints stay crisp, and each ends at its own height so the
  // rims break like organ pipes. uvMat = (column coordinate, local height in
  // metres, material 8).
  void buildCanyonBasaltCliff(uint32_t seed) {
    constexpr int perCol = 6, cols = 96, nx = perCol * cols;
    constexpr int rowsWall = 16, rowsBench = 6, rowsTop = 5;
    constexpr float apronOut[]{30.f, 25.f, 23.f, 21.5f, 20.f, 16.f, 11.f, 6.f, 3.f, 0.f};
    constexpr int rowsApron = int(std::size(apronOut));
    constexpr int rows = rowsApron + rowsWall + rowsBench + rowsWall + rowsTop;
    constexpr float profile[perCol]{0.f, .42f, .90f, 1.f, .90f, .42f};
    const float foot = shore::gorgeApronHeight(0.f);

    // Columns differ in width, in how far they stand out of the face, and in
    // where they have broken off.
    struct Column { float u0, front1, front2, top1, top2, block, shift, tint; };
    std::vector<Column> column(size_t(cols) + 1);
    float total = 0.f;
    for (int c = 0; c < cols; ++c) {
      column[size_t(c)].u0 = total;
      total += .62f + .76f * hash01(seed + 100u + uint32_t(c));
    }
    column[size_t(cols)].u0 = total;
    for (auto &col : column) col.u0 /= total;
    for (int c = 0; c < cols; ++c) {
      Column &col = column[size_t(c)];
      uint32_t h = seed + 400u + uint32_t(c) * 13u;
      col.front1 = 1.15f * hash01(h);
      col.front2 = 1.30f * hash01(h + 1u);
      col.top1 = (hash01(h + 2u) - .5f) * 2.2f - (hash01(h + 3u) < .10f ? 2.f + 3.5f * hash01(h + 4u) : 0.f);
      col.top2 = (hash01(h + 5u) - .5f) * 3.0f - (hash01(h + 6u) < .12f ? 3.f + 5.f * hash01(h + 7u) : 0.f);
      col.block = 2.6f + 3.2f * hash01(h + 8u);
      col.shift = 9.f * hash01(h + 9u);
      col.tint = hash01(h + 10u);
    }
    column[size_t(cols)] = column[size_t(cols) - 1];
    column[size_t(cols)].u0 = 1.f;

    const int stride = nx + 1;
    std::vector<V3> grid(size_t(stride * rows));
    std::vector<V3> shade(size_t(stride * rows)); // ao, column coordinate, tint
    for (int ix = 0; ix <= nx; ++ix) {
      int c = std::min(ix / perCol, cols - 1), k = ix - c * perCol;
      bool joint = k == 0 || k == perCol;
      const Column &col = column[size_t(c)];
      // A joint belongs to both neighbours and takes the lower, deeper one.
      const Column &other = column[size_t(k == 0 ? std::max(c - 1, 0) : c)];
      float f = float(k) / float(perCol);
      float u = col.u0 + (column[size_t(c) + 1].u0 - col.u0) * f;
      float x = (u - .5f) * cliffSpan;
      CliffRim rim = cliffRim(seed, u);
      float stand = joint ? -.95f : (profile[k] - 1.f) * .95f;
      float front1 = (joint ? std::min(col.front1, other.front1) : col.front1) + stand;
      float front2 = (joint ? std::min(col.front2, other.front2) : col.front2) + stand;
      float top1 = rim.lower + (joint ? std::min(col.top1, other.top1) : col.top1) * rim.env;
      float top2 = rim.upper + (joint ? std::min(col.top2, other.top2) : col.top2) * rim.env;
      float wallBase = foot * rim.env;
      float benchTop = rim.lower + cliffBenchRise * rim.env;
      float edgeAo = joint ? .36f : (k == 1 || k == perCol - 1) ? .80f : 1.f;
      float tint = joint ? .5f * (col.tint + other.tint) : col.tint;
      auto face = [&](float y, float front) {
        // Weathering eats ledges and hollows across many columns at once; each
        // column also breaks along its own cooling joints.
        // Columns stand plumb, so the face only moves in steps: storeys a
        // few columns wide have fallen away to leave ledges.
        int storey = int(std::floor(y / 9.f + 2.4f * fbm2(u * 5.f, .9f, seed + 59u)));
        float crag = (hash2(storey, int(u * 17.f + .6f * float(storey)), seed + 53u) - .5f) * 3.0f;
        float block = joint ? 0.f
            : (hash01(seed + uint32_t(c) * 131u + uint32_t(int((y + col.shift) / col.block)) * 17u) - .5f) * .85f;
        return (front + crag + block) * rim.env + rim.buttress;
      };
      int row = 0;
      auto put = [&](V3 p, float ao) {
        grid[size_t(row * stride + ix)] = p;
        shade[size_t(row * stride + ix)] = {ao, float(c) + f, tint};
        ++row;
      };
      // Bank apron, from under the river up to the talus at the wall's foot.
      for (int i = 0; i < rowsApron; ++i) {
        float out = apronOut[i];
        float lump = (fbm2(x * .11f, out * .21f, seed + 61u) - .5f) * (out < 22.f ? .34f : .9f);
        float talus = 1.f - ease(0.f, 7.f, out);
        float y = shore::gorgeApronHeight(out) * (out < 21.f ? rim.env : 1.f) + lump +
                  talus * .6f * (hash01(seed + uint32_t(ix) * 7u + uint32_t(i)) - .5f);
        // The last row is the foot of the columns themselves.
        float z = i == rowsApron - 1 ? face(wallBase, front1) : out + rim.buttress * talus;
        put({x, y, z}, .72f + .28f * ease(0.f, 9.f, out));
      }
      // Lower tier.
      float lowerZ = 0.f;
      for (int i = 1; i <= rowsWall; ++i) {
        float t = float(i) / float(rowsWall), y = wallBase + (top1 - wallBase) * t;
        lowerZ = -cliffLean * (y - wallBase) + face(y, front1);
        put({x, y, lowerZ}, edgeAo * (.66f + .34f * t));
      }
      // Bench: the column heads keep their outline for a pace, then moss takes over.
      float benchZ = -cliffLean * (rim.lower - wallBase) + rim.buttress;
      for (int i = 1; i <= rowsBench; ++i) {
        float t = float(i) / float(rowsBench), settle = ease(0.f, .45f, t);
        float y = top1 + (rim.lower + (benchTop - rim.lower) * t - top1) * settle +
                  (fbm2(x * .13f, t * 3.f, seed + 71u) - .5f) * 1.6f * settle * (1.f - ease(.8f, 1.f, t)) * rim.env;
        // The back of the bench runs into the feet of the upper columns.
        float meet = ease(.7f, 1.f, t) * (face(benchTop, front2) - rim.buttress);
        put({x, y, lowerZ + (benchZ - lowerZ) * settle - cliffBenchDepth * t * rim.env + meet},
            .82f + .18f * settle);
      }
      // Upper tier.
      float upperBase = benchTop, upperFoot = benchZ - cliffBenchDepth * rim.env, upperZ = 0.f;
      for (int i = 1; i <= rowsWall; ++i) {
        float t = float(i) / float(rowsWall), y = upperBase + (top2 - upperBase) * t;
        upperZ = upperFoot - cliffLean * (y - upperBase) + face(y, front2) - rim.buttress;
        put({x, y, upperZ}, edgeAo * (.66f + .34f * t));
      }
      // Plateau, closed by a skirt down the back.
      float plateauZ = upperFoot - cliffLean * (rim.upper - upperBase);
      for (int i = 1; i <= rowsTop; ++i) {
        float t = float(i) / float(rowsTop - 1), settle = ease(0.f, .45f, t);
        if (i == rowsTop) {
          put({x, -6.f, plateauZ - 38.f * rim.env - 6.f}, 1.f);
          break;
        }
        // A mossy shoulder climbs back from the rim before the plateau levels out.
        float y = top2 + (rim.upper + 9.f * ease(0.f, .55f, t) * rim.env - top2) * settle +
                  (fbm2(x * .09f, t * 2.f, seed + 83u) - .5f) * 2.2f * settle * rim.env;
        put({x, y, upperZ + (plateauZ - upperZ) * settle - 30.f * t * rim.env}, 1.f);
      }
    }

    uint32_t base = uint32_t(verts.size());
    auto at = [&](int a, int b) -> V3 {
      return grid[size_t(std::clamp(b, 0, rows - 1) * stride + std::clamp(a, 0, nx))];
    };
    for (int iy = 0; iy < rows; ++iy) {
      for (int ix = 0; ix <= nx; ++ix) {
        V3 n = unit(cross(at(ix + 1, iy) - at(ix - 1, iy), at(ix, iy + 1) - at(ix, iy - 1)));
        V3 p = at(ix, iy), sh = shade[size_t(iy * stride + ix)];
        addV(p, n, sh.y, p.y, 8.f, sh.x, 0.f, sh.z);
      }
    }
    for (int iy = 0; iy + 1 < rows; ++iy) {
      for (int ix = 0; ix < nx; ++ix) {
        uint32_t a = base + uint32_t(iy * stride + ix);
        addQuad(a, a + 1, a + uint32_t(stride) + 1, a + uint32_t(stride));
      }
    }
  }

  // Smooth organic curving warm wet river-silt sandbank spit on the RIGHT bank!
  // Higher vertex density & organic undulating waterline with zero straight mesh edge.
  void buildRiverSandBank(uint32_t seed) {
    constexpr int nx = 32, nz = 40;
    uint32_t base = uint32_t(verts.size());
    std::vector<V3> grid(size_t((nx + 1) * (nz + 1)));
    for (int iz = 0; iz <= nz; ++iz) {
      float tz = float(iz) / float(nz); // 0 (near z=4.3m) .. 1 (far z=25m)
      float z = tz * 20.5f;
      // Natural S-curving estuarine waterline sweeping from bottom-center up to the hero mangrove!
      float edgeRight = 0.10f + 5.75f * std::pow(tz, 1.15f) + 0.55f * std::sin(tz * 6.2f + 0.4f) +
                        0.28f * std::cos(tz * 11.4f);
      for (int ix = 0; ix <= nx; ++ix) {
        float tx = float(ix) / float(nx); // 0 (submerged shoal) .. 1 (high right bank)
        float worldRight = edgeRight + (tx - 0.22f) * 12.2f;
        float x = -worldRight; // local +X is left, so negate to place on right bank!
        float micro = (fbm2(worldRight * 1.45f, z * 1.45f, seed) - 0.5f) * 0.085f;
        float rill = std::sin(worldRight * 3.8f + fbm2(worldRight * 0.9f, z * 0.9f, seed + 17u) * 3.2f) * 0.018f;
        float subDrop = (1.f - ease(0.0f, 0.22f, tx)) * 0.42f;
        float y = -0.34f - subDrop + 0.56f * ease(0.06f, 0.58f, tx) + (micro + rill) * ease(0.10f, 0.34f, tx);
        y -= 0.48f * ease(0.84f, 1.0f, tz);
        grid[size_t(iz * (nx + 1) + ix)] = {x, y, z};
      }
    }
    for (int iz = 0; iz <= nz; ++iz) {
      for (int ix = 0; ix <= nx; ++ix) {
        auto at = [&](int a, int b) -> V3 {
          return grid[size_t(std::clamp(b, 0, nz) * (nx + 1) + std::clamp(a, 0, nx))];
        };
        V3 p = at(ix, iz);
        V3 dx = at(ix + 1, iz) - at(ix - 1, iz);
        V3 dz = at(ix, iz + 1) - at(ix, iz - 1);
        V3 n = unit(cross(dz, dx));
        if (n.y < 0.f) n = n * -1.f;
        float tx = float(ix) / float(nx);
        addV(p, n, -p.x * 0.52f, p.z * 0.52f, 19.f, 0.78f + 0.22f * tx, 0.f,
             fbm2(-p.x * 2.4f, p.z * 2.4f, seed + 29u));
      }
    }
    uint32_t stride = uint32_t(nx + 1);
    for (int iz = 0; iz < nz; ++iz)
      for (int ix = 0; ix < nx; ++ix) {
        uint32_t a = base + uint32_t(iz) * stride + uint32_t(ix);
        addQuad(a, a + stride, a + stride + 1, a + 1);
      }
  }

  // Rugged High-Resolution Voronoi-Cleaved Volcanic Basalt Tidepool Bedrock Terrace!
  // Combines irregular natural angular Voronoi rock fracture blocks, sharp recessed
  // cleavage cracks, stepped flat-topped volcanic strata ledges, and craggy coastal
  // rim relief (ZERO soft rubbery domes, ZERO geometric paving hexagons!).
  void buildBasaltShelfSlab(uint32_t seed, bool wide) {
    // Evaluate irregular warped 2D Voronoi fracture field: returns {blockIdHash, edgeDist, tiltVal}.
    auto voronoiBlock = [&](float x, float z, float freq, uint32_t s) -> V3 {
      float wx = x * freq + (fbm2(x * freq * 0.85f, z * freq * 0.85f, s + 13u) - 0.5f) * 0.52f;
      float wz = z * freq + (fbm2(x * freq * 0.85f + 7.1f, z * freq * 0.85f + 3.9f, s + 29u) - 0.5f) * 0.52f;
      int ix = int(std::floor(wx)), iz = int(std::floor(wz));
      float d1 = 1e9f, d2 = 1e9f, idH = 0.5f, tiltV = 0.f;
      for (int dz = -1; dz <= 1; ++dz) {
        for (int dx = -1; dx <= 1; ++dx) {
          int cx = ix + dx, cz = iz + dz;
          float jx = 0.12f + 0.76f * hash2(cx, cz, s + 5u);
          float jz = 0.12f + 0.76f * hash2(cx, cz, s + 17u);
          float vx = float(cx) + jx - wx;
          float vz = float(cz) + jz - wz;
          float d = std::sqrt(vx * vx + vz * vz);
          if (d < d1) {
            d2 = d1;
            d1 = d;
            idH = hash2(cx, cz, s + 41u);
            float tx = (hash2(cx, cz, s + 67u) - 0.5f) * 0.10f;
            float tz = (hash2(cx, cz, s + 83u) - 0.5f) * 0.10f;
            tiltV = vx * tx + vz * tz;
          } else if (d < d2) {
            d2 = d;
          }
        }
      }
      return {idH, d2 - d1, tiltV};
    };

    if (wide) {
      constexpr int nx = 168, nz = 144;
      constexpr float minX = -4.35f, maxX = 3.55f;
      constexpr float minZ = -2.95f, maxZ = 3.35f;
      const size_t totalV = size_t((nx + 1) * (nz + 1));
      std::vector<V3> grid(totalV);
      std::vector<float> aoGrid(totalV, 1.f);
      std::vector<float> tintGrid(totalV, 0.5f);

      for (int iz = 0; iz <= nz; ++iz) {
        float z = minZ + (maxZ - minZ) * (float(iz) / float(nz));
        for (int ix = 0; ix <= nx; ++ix) {
          float x = minX + (maxX - minX) * (float(ix) / float(nx));

          // Jagged angular fractured tidepool basin boundary (follows real fracture lines!).
          V3 vBig = voronoiBlock(x, z, 0.92f, seed + 101u);
          V3 vSub = voronoiBlock(x, z, 2.15f, seed + 307u);
          float wx = x + (fbm2(x * 1.45f, z * 1.45f, seed + 17u) - 0.5f) * 0.62f + (vBig.x - 0.5f) * 0.24f;
          float wz = z + (fbm2(x * 1.45f + 9.3f, z * 1.45f + 4.7f, seed + 23u) - 0.5f) * 0.54f + (vSub.x - 0.5f) * 0.14f;
          float ang = std::atan2(wz, wx);
          float boxPool = std::max(std::abs(wx) / 2.12f + std::abs(wz) / 4.9f,
                                   std::abs(wz) / 1.62f + std::abs(wx) / 5.4f);
          float ellPool = std::hypot(wx / 2.08f, wz / 1.58f);
          float rPool = (0.66f * boxPool + 0.34f * ellPool) /
                        (1.f + 0.13f * std::sin(ang * 3.f + 0.6f) + 0.08f * std::cos(ang * 5.f - 1.1f));

          // Local -X points landward/RIGHT, +X points seaward/LEFT, +Z points forward.
          float rightW = ease(-1.1f, 3.2f, -x);
          float macro  = fbm2(x * 0.85f, z * 0.85f, seed + 53u);
          float crag   = fbm2(x * 3.4f, z * 3.4f, seed + 97u);

          // Each irregular Voronoi volcanic block snaps to a sharp cleaved basalt stratum!
          // A low, broad wave-cut ledge: fractured terraces a hand's height
          // above the pool, never a curb wall.
          float rawH = 0.015f + 0.04f * rightW + 0.035f * vBig.x + 0.02f * vSub.x + 0.015f * macro;
          constexpr float stepH = 0.040f;
          float sVal = rawH / stepH;
          float sFloor = std::floor(sVal);
          float sFrac = sVal - sFloor;
          // Razor-crisp flat volcanic basalt cleavage steps (steep 0.90..0.98 riser transitions!).
          float shelfH = (sFloor + ease(0.90f, 0.97f, sFrac)) * stepH + vBig.z * 0.22f + (crag - 0.5f) * 0.014f;

          // Deep sharp angular fracture crevices between cleaved volcanic basalt blocks!
          float crackBig = 1.f - ease(0.015f, 0.085f, vBig.y);
          float crackSub = 1.f - ease(0.010f, 0.065f, vSub.y);
          float crack = std::min(1.f, crackBig * 0.95f + crackSub * 0.42f);
          shelfH -= crack * 0.082f;

          // Fractured basalt rim shelving down into the tidepool in two short
          // drowned terraces rather than one sheer wall; floor deep enough to
          // cleanly submerge anemones beneath the glassy water film.
          float rimMask = ease(0.93f, 1.015f, rPool);
          float benchMask = ease(0.74f, 0.80f, rPool + (vSub.x - 0.5f) * 0.05f);
          float floorH = -0.27f + (vSub.x - 0.5f) * 0.032f + (crag - 0.5f) * 0.018f;
          float benchH = -0.115f + (vBig.x - 0.5f) * 0.03f + (crag - 0.5f) * 0.012f;
          float y = floorH + (benchH - floorH) * benchMask;
          y += (shelfH - y) * rimMask;

          // Jagged stepped outer shoreline shelves dropping organically into the surf (+X)
          // and blending broadly into the right basalt beach (-X) — zero tall smooth wall!
          float ox = x + (fbm2(x * 1.35f + 3.1f, z * 1.35f + 7.2f, seed + 131u) - 0.5f) * 0.85f + (vBig.x - 0.5f) * 0.35f;
          float oz = z + (fbm2(x * 1.35f + 8.4f, z * 1.35f + 2.9f, seed + 149u) - 0.5f) * 0.72f;
          float rX = (ox < 0.f) ? (-ox / 4.15f) : (ox / 3.15f);
          float rZ = std::abs(oz) / 2.88f;
          float rBoxOuter = std::max(rX + rZ * 0.24f, rZ + rX * 0.22f);
          float seaBias = ease(1.05f, 2.95f, ox) * 0.26f;
          float outerRaw = rBoxOuter + seaBias;
          float dropStep1 = ease(0.66f, 0.72f, outerRaw);
          float dropStep2 = ease(0.77f, 0.83f, outerRaw);
          float dropStep3 = ease(0.85f, 0.91f, outerRaw);
          float dropCliff = ease(0.91f, 0.98f, outerRaw);
          y -= dropStep1 * 0.07f + dropStep2 * 0.09f + dropStep3 * 0.12f;
          y = y * (1.f - dropCliff) + (-1.55f) * dropCliff;
          if (ix == 0 || ix == nx || iz == 0 || iz == nz) y = std::min(y, -1.55f);

          size_t idx = size_t(iz * (nx + 1) + ix);
          grid[idx] = {x, y, z};
          float rimSharp = (1.f - ease(0.02f, 0.10f, std::abs(rPool - 1.01f))) * 0.12f;
          aoGrid[idx] = std::clamp(0.46f + 0.54f * rimMask - 0.44f * crack + rimSharp, 0.20f, 1.08f);
          tintGrid[idx] = std::clamp(0.20f + 0.48f * vBig.x + 0.22f * vSub.x + 0.16f * crag, 0.f, 1.f);
        }
      }

      uint32_t base = uint32_t(verts.size());
      for (int iz = 0; iz <= nz; ++iz) {
        for (int ix = 0; ix <= nx; ++ix) {
          auto at = [&](int a, int b) -> V3 {
            return grid[size_t(std::clamp(b, 0, nz) * (nx + 1) + std::clamp(a, 0, nx))];
          };
          V3 p = at(ix, iz);
          // Blend a near and a wider stencil: the cleavage risers keep their
          // shape but shade as softly bevelled edges, not faceted triangles.
          V3 nNear = unit(cross(at(ix, iz + 1) - at(ix, iz - 1), at(ix + 1, iz) - at(ix - 1, iz)));
          V3 nWide = unit(cross(at(ix, iz + 2) - at(ix, iz - 2), at(ix + 2, iz) - at(ix - 2, iz)));
          if (nNear.y < 0.f) nNear = nNear * -1.f;
          if (nWide.y < 0.f) nWide = nWide * -1.f;
          V3 n = unit(nNear * 0.45f + nWide * 0.55f);
          size_t idx = size_t(iz * (nx + 1) + ix);
          addV(p, n, p.x * 0.48f, p.z * 0.48f, 10.f, aoGrid[idx], 0.f, tintGrid[idx]);
        }
      }
      uint32_t stride = uint32_t(nx + 1);
      for (int iz = 0; iz < nz; ++iz)
        for (int ix = 0; ix < nx; ++ix) {
          uint32_t a = base + uint32_t(iz) * stride + uint32_t(ix);
          addQuad(a, a + stride, a + stride + 1, a + 1);
        }
      return;
    }

    // Compact Voronoi-cleaved angular coastal volcanic basalt outcrop slab (ZERO hexagons!).
    constexpr int nx = 64, nz = 52;
    constexpr float spanX = 1.65f, spanZ = 1.35f;
    const size_t totalV = size_t((nx + 1) * (nz + 1));
    std::vector<V3> grid(totalV);
    std::vector<float> aoGrid(totalV, 0.85f);
    for (int iz = 0; iz <= nz; ++iz) {
      float z = (float(iz) / float(nz) - 0.5f) * 2.f * spanZ;
      for (int ix = 0; ix <= nx; ++ix) {
        float x = (float(ix) / float(nx) - 0.5f) * 2.f * spanX;
        V3 vb = voronoiBlock(x, z, 1.35f, seed + 41u);
        float ang = std::atan2(z, x);
        float r = std::hypot(x / spanX, z / spanZ) / (1.f + 0.18f * std::sin(ang * 3.f + float(seed % 11u)) + 0.12f * (vb.x - 0.5f));
        float raw = 0.18f + 0.18f * vb.x + 0.08f * fbm2(x * 1.8f, z * 1.8f, seed + 19u);
        float sVal = raw / 0.075f;
        float y = (std::floor(sVal) + ease(0.84f, 0.96f, sVal - std::floor(sVal))) * 0.075f;
        float crack = 1.f - ease(0.015f, 0.085f, vb.y);
        y -= crack * 0.065f;
        float drop = ease(0.66f, 0.96f, r);
        y = y * (1.f - drop) + (-0.95f) * drop;
        if (ix == 0 || ix == nx || iz == 0 || iz == nz) y = -0.95f;
        size_t idx = size_t(iz * (nx + 1) + ix);
        grid[idx] = {x, y, z};
        aoGrid[idx] = std::clamp(0.76f + 0.24f * std::max(0.f, y + 0.3f) - 0.38f * crack, 0.25f, 1.f);
      }
    }
    uint32_t base = uint32_t(verts.size());
    for (int iz = 0; iz <= nz; ++iz) {
      for (int ix = 0; ix <= nx; ++ix) {
        auto at = [&](int a, int b) -> V3 {
          return grid[size_t(std::clamp(b, 0, nz) * (nx + 1) + std::clamp(a, 0, nx))];
        };
        V3 p = at(ix, iz);
        V3 nNear = unit(cross(at(ix, iz + 1) - at(ix, iz - 1), at(ix + 1, iz) - at(ix - 1, iz)));
        V3 nWide = unit(cross(at(ix, iz + 2) - at(ix, iz - 2), at(ix + 2, iz) - at(ix - 2, iz)));
        if (nNear.y < 0.f) nNear = nNear * -1.f;
        if (nWide.y < 0.f) nWide = nWide * -1.f;
        V3 n = unit(nNear * 0.45f + nWide * 0.55f);
        size_t idx = size_t(iz * (nx + 1) + ix);
        addV(p, n, p.x * 0.5f, p.z * 0.5f, 10.f, aoGrid[idx], 0.f, fbm2(p.x * 2.f, p.z * 2.f, seed + 41u));
      }
    }
    uint32_t stride = uint32_t(nx + 1);
    for (int iz = 0; iz < nz; ++iz)
      for (int ix = 0; ix < nx; ++ix) {
        uint32_t a = base + uint32_t(iz) * stride + uint32_t(ix);
        addQuad(a, a + stride, a + stride + 1, a + 1);
      }
  }

  // Stepped wave-cut angular basalt tidepool rim ledge (sculpted flat strata — ZERO hexagons).
  void buildBasaltSteppedLedge(uint32_t seed) {
    buildBasaltShelfSlab(seed + 77u, false);
  }

  // Real sculpted 3D radiating coastal sea anemone (82 lush tapered curved
  // tentacles across 4 concentric tiers with low submerged profile so it sits
  // 100% UNDER the glassy tidepool water surface!).
  void buildAnemone(uint32_t seed, float mat) {
    addTube({{0.f, -0.02f, 0.f}, {0.f, 0.015f, 0.f}, {0.f, 0.036f, 0.f}},
            {0.15f, 0.165f, 0.125f}, 14, mat, 1.f, 0.04f, 6.f, 0.35f, 0.65f, 0.02f, 0.15f, true);
    struct Ring { int count; float r0, len, tilt, rBase; };
    const Ring rings[] = {
        {14, 0.045f, 0.110f, 1.02f, 0.016f},
        {18, 0.075f, 0.150f, 1.24f, 0.016f},
        {24, 0.105f, 0.180f, 1.38f, 0.015f},
        {26, 0.130f, 0.200f, 1.48f, 0.013f},
    };
    for (int ri = 0; ri < 4; ++ri) {
      const auto &R = rings[ri];
      for (int i = 0; i < R.count; ++i) {
        uint32_t s = seed + uint32_t(ri * 100 + i * 13);
        float a = (float(i) / float(R.count)) * 6.2831853f + float(ri) * 0.22f +
                  (hash01(s) - 0.5f) * 0.12f;
        float ca = std::cos(a), sa = std::sin(a);
        float len = R.len * 0.80f * (0.86f + 0.28f * hash01(s + 1u));
        float tilt = R.tilt + (hash01(s + 2u) - 0.5f) * 0.12f;
        V3 p0{ca * R.r0, 0.034f - float(ri) * 0.004f, sa * R.r0};
        V3 dir{ca * std::sin(tilt), std::cos(tilt), sa * std::sin(tilt)};
        V3 p1 = p0 + dir * (len * 0.52f) + V3{0.f, 0.008f, 0.f};
        V3 p2 = p0 + dir * len - V3{0.f, 0.006f * float(ri), 0.f};
        // Plump, blunt tentacles: short and thick so the disc reads as a soft
        // anemone crown rather than a spiny urchin.
        addTube({p0, p1, p2}, {R.rBase * 1.55f, R.rBase * 1.15f, 0.0065f}, 5, mat, 1.f, 0.f, 1.f,
                0.55f, 1.0f, 0.22f, 0.55f + 0.45f * hash01(s + 3u), true);
      }
    }
  }

  // Hyper-glossy smooth wet dark-bronze/amber closed anemone dome / wet tidepool pebble.
  void buildGlossyPoolDome(uint32_t seed) {
    constexpr int rings = 6, segs = 12;
    float rx = 0.14f, rz = 0.13f, ry = 0.075f;
    uint32_t base = uint32_t(verts.size());
    float tint = hash01(seed + 7u);
    for (int r = 0; r <= rings; ++r) {
      float phi = (float(r) / float(rings)) * 1.570796f; // 0 (base) to pi/2 (apex)
      float cp = std::cos(phi), sp = std::sin(phi);
      for (int s = 0; s <= segs; ++s) {
        float th = (float(s) / float(segs)) * 6.2831853f;
        float ct = std::cos(th), st = std::sin(th);
        V3 pos{ct * cp * rx, sp * ry - 0.015f, st * cp * rz};
        V3 nrm = unit({ct * cp / rx, sp / ry, st * cp / rz});
        addV(pos, nrm, float(s) / float(segs), float(r) / float(rings), 13.f,
             0.62f + 0.38f * sp, 0.f, tint);
      }
    }
    uint32_t stride = uint32_t(segs + 1);
    for (int r = 0; r < rings; ++r)
      for (int s = 0; s < segs; ++s) {
        uint32_t a = base + uint32_t(r) * stride + uint32_t(s);
        addQuad(a, a + 1, a + stride + 1, a + stride);
      }
  }

  // Draped glossy olive-amber wet bull-kelp ribbons lying slick over angular basalt rims!
  void buildDrapedKelp(uint32_t seed) {
    int ribbons = 10;
    for (int i = 0; i < ribbons; ++i) {
      uint32_t s = seed + uint32_t(i) * 41u;
      float a = -0.95f + 1.90f * hash01(s);
      float len = 0.56f + 0.54f * hash01(s + 1u);
      float wid = 0.048f + 0.042f * hash01(s + 2u);
      float drop = 0.22f + 0.28f * hash01(s + 3u);
      V3 dir{std::cos(a), 0.f, std::sin(a)};
      V3 side{-dir.z, 0.f, dir.x};
      float ox = (hash01(s + 4u) - 0.5f) * 0.34f;
      float oz = (hash01(s + 5u) - 0.5f) * 0.34f;
      float tint = hash01(s + 6u);

      uint32_t base = uint32_t(verts.size());
      constexpr int segs = 11;
      for (int k = 0; k <= segs; ++k) {
        float t = float(k) / float(segs);
        float w = wid * std::sin(std::clamp(t * 0.90f + 0.08f, 0.f, 1.f) * 3.14159f) *
                  (0.85f + 0.28f * std::sin(t * 15.f + float(i) * 2.3f));
        float wave = std::sin(t * 9.5f + float(i) * 1.7f) * 0.075f * t;
        float ruffle = std::sin(t * 20.f + float(i) * 2.7f) * 0.022f;
        float y = 0.045f * std::sin(t * 3.14159f) - drop * std::pow(t, 1.75f);
        V3 c = {ox + dir.x * (len * t) + side.x * wave, y, oz + dir.z * (len * t) + side.z * wave};
        V3 nCenter = unit({dir.x * (0.65f * t), 1.f - 0.35f * t, dir.z * (0.65f * t)});
        addV(c - side * w + V3{0.f, ruffle, 0.f}, unit(nCenter - side * 0.38f), 0.f, t, 14.f, 0.72f + 0.28f * (1.f - t), 0.12f * t, tint);
        addV(c + V3{0.f, 0.014f, 0.f}, nCenter, 0.5f, t, 14.f, 0.90f, 0.12f * t, tint);
        addV(c + side * w - V3{0.f, ruffle, 0.f}, unit(nCenter + side * 0.38f), 1.f, t, 14.f, 0.72f + 0.28f * (1.f - t), 0.12f * t, tint);
      }
      for (int k = 0; k < segs; ++k) {
        uint32_t q = base + uint32_t(k * 3);
        addQuad(q, q + 1, q + 4, q + 3);
        addQuad(q + 1, q + 2, q + 5, q + 4);
      }
    }
  }

  // Dense micro-detailed encrustation carpet of 280 tightly packed chalky volcano barnacles
  // seated flush along the crisp cleaved basalt rim shelves (ZERO floating pawns!).
  void buildBarnacleCrust(uint32_t seed) {
    // Chunky, organic warm-cream calcareous barnacle colonies tightly seated along
    // the basalt rim crest: 12 distinct clustered colonies with dark glossy basalt
    // rock gaps between clumps, deep dark apertures, and a dark rock skirt reaching
    // down into uneven stone (zero floating stalks, zero flat rectangular carpets!).
    constexpr int colonies = 12;
    for (int i = 0; i < 1080; ++i) {
      uint32_t s = seed + uint32_t(i) * 23u;
      int cl = i % colonies;
      float clX = (float(cl) + 0.15f + 0.70f * hash01(seed + uint32_t(cl) * 71u)) / float(colonies) * 1.24f - 0.62f;
      float clZ = (hash01(seed + uint32_t(cl) * 89u) - 0.5f) * 0.13f;
      float clR = 0.042f + 0.115f * std::pow(hash01(seed + uint32_t(cl) * 97u), 1.45f);
      float px, pz, core;
      if (hash01(s + 9u) < 0.05f) {
        px = (hash01(s + 10u) - 0.5f) * 1.22f;
        pz = (hash01(s + 11u) - 0.5f) * 0.16f;
        core = 0.12f;
      } else {
        float radSpread = clR * std::pow(hash01(s), 0.56f);
        float angSpread = hash01(s + 1u) * 6.2831853f;
        px = clX + std::cos(angSpread) * radSpread * 1.12f;
        pz = clZ + std::sin(angSpread) * radSpread * 0.68f;
        core = 1.f - radSpread / clR;
      }
      float r = 0.009f + 0.024f * core * (0.60f + 0.40f * hash01(s + 2u)) + 0.003f * hash01(s + 6u);
      // Bold squat volcano cones with crisp flared apertures seated flush on stone.
      float h = r * (0.68f + 0.38f * hash01(s + 3u));
      float tint = 0.24f + 0.76f * hash01(s + 4u);
      // Six wall plates, each a little proud of its neighbours, around a
      // deep dark aperture.
      constexpr int segs = 6;
      float twist = hash01(s + 5u) * 1.0f;
      uint32_t bBase = uint32_t(verts.size());
      for (int k = 0; k < segs; ++k) {
        float a = float(k) * (6.2831853f / float(segs)) + twist;
        float plate = 0.84f + 0.30f * hash01(s + 7u + uint32_t(k));
        V3 dir{std::cos(a), 0.f, std::sin(a)};
        // A rock-coloured skirt reaches down so shells on uneven rim stone
        // grow out of it instead of standing on pale stalks.
        addV({px + dir.x * r * 1.34f * plate, -0.075f, pz + dir.z * r * 1.34f * plate}, unit(dir + V3{0.f, 0.20f, 0.f}), 0.f, 0.f, 15.f, 0.28f, 0.f, 0.f);
        addV({px + dir.x * r * 1.10f * plate, -0.016f, pz + dir.z * r * 1.10f * plate}, unit(dir + V3{0.f, 0.25f, 0.f}), 0.f, 0.f, 15.f, 0.40f, 0.f, 0.f);
        addV({px + dir.x * r * plate, -0.005f, pz + dir.z * r * plate}, unit(dir + V3{0.f, 0.32f, 0.f}), 0.f, 0.f, 15.f, 0.54f, 0.f, tint);
        addV({px + dir.x * (r * 0.62f * plate), h * 0.62f, pz + dir.z * (r * 0.62f * plate)}, unit(dir + V3{0.f, 0.72f, 0.f}), 0.5f, 0.5f, 15.f, 0.90f, 0.f, tint);
        addV({px + dir.x * (r * 0.34f), h, pz + dir.z * (r * 0.34f)}, unit(dir + V3{0.f, 1.40f, 0.f}), 1.f, 1.f, 15.f, 1.04f, 0.f, tint);
      }
      uint32_t pit = addV({px, h * 0.42f, pz}, {0.f, 1.f, 0.f}, 0.5f, 0.5f, 15.f, 0.03f, 0.f, 0.0f);
      for (int k = 0; k < segs; ++k) {
        uint32_t kk = bBase + uint32_t(k * 5), jj = bBase + uint32_t(((k + 1) % segs) * 5);
        for (uint32_t ring = 0; ring < 4; ++ring)
          addQuad(kk + ring, jj + ring, jj + ring + 1, kk + ring + 1);
        addTri(kk + 4, jj + 4, pit);
      }
    }
  }

  // Dense shingled carpet of 260 tightly packed glossy midnight-blue-black intertidal mussel
  // shells carpeting the lower-right wet cleaved basalt shelf beside the crab!
  void buildMusselBed(uint32_t seed) {
    for (int i = 0; i < 260; ++i) {
      uint32_t s = seed + uint32_t(i) * 31u;
      float r = 0.44f * std::sqrt(hash01(s));
      float a = hash01(s + 1u) * 6.2831853f;
      float px = std::cos(a) * r * 1.15f, pz = std::sin(a) * r * 0.82f;
      float yaw = 0.8f + (hash01(s + 2u) - 0.5f) * 2.2f;
      float pitch = 0.24f + 0.52f * hash01(s + 3u);
      float len = 0.056f + 0.032f * hash01(s + 4u);
      float wid = len * 0.46f;
      V3 dir = unit({std::cos(yaw) * std::cos(pitch), std::sin(pitch), std::sin(yaw) * std::cos(pitch)});
      V3 side = unit(cross(dir, {0.f, 1.f, 0.f}));
      if (dot(side, side) < 1e-4f) side = {1.f, 0.f, 0.f};
      V3 up = unit(cross(side, dir));
      V3 p0{px, -0.022f, pz};
      V3 pMid = p0 + dir * (len * 0.56f);
      V3 pTip = p0 + dir * len;
      float tint = hash01(s + 5u);
      uint32_t v0 = addV(p0, unit(dir * -1.f), 0.f, 0.f, 16.f, 0.36f, 0.f, tint);
      uint32_t vL = addV(pMid - side * wid, unit(side * -0.78f + up * 0.56f), 0.f, 0.5f, 16.f, 0.72f, 0.f, tint);
      uint32_t vR = addV(pMid + side * wid, unit(side * 0.78f + up * 0.56f), 1.f, 0.5f, 16.f, 0.72f, 0.f, tint);
      uint32_t vU = addV(pMid + up * (wid * 0.78f), up, 0.5f, 0.5f, 16.f, 0.98f, 0.f, tint);
      uint32_t vT = addV(pTip, unit(dir + up * 0.35f), 0.5f, 1.f, 16.f, 0.88f, 0.f, tint);
      addTri(v0, vL, vU);
      addTri(v0, vU, vR);
      addTri(vU, vL, vT);
      addTri(vU, vT, vR);
    }
  }
};

// ---- GLSL Shaders for Real-Foliage & Sharp Basalt Renderer ----

inline const std::string vertexSource = std::string("#version 460 core\n") +
                                       foliage_indirect::visibleGLSL + R"GLSL(
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec3 inUvMat;
layout(location = 3) in vec3 inExtra;

struct GpuInst {
  vec4 relScale;
  vec4 rightPhase;
  vec4 upWet;
  vec4 backDamp;
  vec4 meta; // x=shadeBias, y=coastFlag
};

layout(std430, binding = 0) readonly buffer Instances {
  GpuInst insts[];
};

uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir;
uniform float windTime, windStrength;

out vec3 vRel;
out vec3 vNormal;
out vec3 vLocalPos;
out vec2 vUv;
flat out int vMat;
out float vAo;
out float vTint;
out float vWetLine;
out float vDamp;
out float vShadeBias;
out float vCoastFlag;
out vec3 vInstUp;

void main() {
  GpuInst inst = insts[foliageInstance()];
  float sc = inst.relScale.w;
  vec3 r = inst.rightPhase.xyz;
  vec3 u = inst.upWet.xyz;
  vec3 b = inst.backDamp.xyz;
  float phase = inst.rightPhase.w;

  vec3 lp = inPos * sc;
  float flex = inExtra.y;
  if (flex > 0.001) {
    float gust = sin(windTime * 1.75 + phase * 6.283 + lp.x * 0.65 + lp.z * 0.55);
    float flutter = sin(windTime * 4.3 + phase * 13.7 + lp.y * 2.1);
    float amp = (0.045 + 0.095 * windStrength) * flex * min(sc, 2.2);
    lp.x += (gust * 0.72 + flutter * 0.28) * amp;
    lp.z += (gust * 0.45 - flutter * 0.22) * amp;
  }

  vec3 worldOffset = r * lp.x + u * lp.y + b * lp.z;
  vec3 rel = cellOriginRel + inst.relScale.xyz + worldOffset;
  vec3 worldN = normalize(r * inNormal.x + u * inNormal.y + b * inNormal.z);

  vRel = rel;
  vNormal = worldN;
  vLocalPos = lp;
  vUv = inUvMat.xy;
  vMat = int(inUvMat.z + 0.5);
  vAo = inExtra.x;
  vTint = inExtra.z;
  vWetLine = inst.upWet.w;
  vDamp = inst.backDamp.w;
  vShadeBias = inst.meta.x;
  vCoastFlag = inst.meta.y;
  vInstUp = normalize(u);

  gl_Position = projection * vec4(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir), 1.0);
}
)GLSL";

inline const std::string casterVertexSource = std::string("#version 460 core\n") +
                                             foliage_indirect::visibleGLSL + R"GLSL(
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec3 inUvMat;
layout(location = 3) in vec3 inExtra;

struct GpuInst {
  vec4 relScale;
  vec4 rightPhase;
  vec4 upWet;
  vec4 backDamp;
  vec4 meta;
};

layout(std430, binding = 0) readonly buffer Instances {
  GpuInst insts[];
};

uniform mat4 lightVP;
uniform float windTime, windStrength;

out vec2 vUv;
flat out int vMat;

void main() {
  GpuInst inst = insts[foliageInstance()];
  float sc = inst.relScale.w;
  vec3 lp = inPos * sc;
  float flex = inExtra.y;
  if (flex > 0.001) {
    float gust = sin(windTime * 1.75 + inst.rightPhase.w * 6.283 + lp.x * 0.65 + lp.z * 0.55);
    float amp = (0.045 + 0.095 * windStrength) * flex * min(sc, 2.2);
    lp.x += gust * 0.72 * amp;
    lp.z += gust * 0.45 * amp;
  }
  vec3 rel = cellOriginRel + inst.relScale.xyz + inst.rightPhase.xyz * lp.x + inst.upWet.xyz * lp.y + inst.backDamp.xyz * lp.z;
  vUv = inUvMat.xy;
  vMat = int(inUvMat.z + 0.5);
  gl_Position = lightVP * vec4(rel, 1.0);
}
)GLSL";

inline const std::string casterFragmentSource = R"GLSL(#version 460 core
layout(binding = 0) uniform sampler2D leafColorTex;
layout(binding = 2) uniform sampler2D crimsonColorTex;
layout(binding = 3) uniform sampler2D palmateColorTex;
layout(binding = 4) uniform sampler2D mossCurtainTex;

in vec2 vUv;
flat in int vMat;

void main() {
  if (vMat == 1) {
    if (texture(leafColorTex, vUv).a < 0.36) discard;
  } else if (vMat == 2) {
    if (texture(crimsonColorTex, vUv).a < 0.36) discard;
  } else if (vMat == 3) {
    if (texture(palmateColorTex, vUv).a < 0.36) discard;
  } else if (vMat == 4) {
    if (texture(mossCurtainTex, vUv).a < 0.42) discard;
  }
}
)GLSL";

inline const std::string fragmentSource =
    std::string("#version 460 core\n") + gbuffer::outputs + pbrGLSL + skyProbeGLSL +
    shadowGLSL + farShadowGLSL + terrainLightGLSL + foliage_indirect::turfGLSL + R"GLSL(
layout(binding = 0) uniform sampler2D leafColorTex;
layout(binding = 1) uniform sampler2D leafNormalTex;
layout(binding = 2) uniform sampler2D crimsonColorTex;
layout(binding = 3) uniform sampler2D palmateColorTex;
layout(binding = 4) uniform sampler2D mossCurtainTex;
layout(binding = 5) uniform sampler2D barkColorTex;
layout(binding = 6) uniform sampler2D barkNormalTex;
layout(binding = 7) uniform sampler2D basaltColorTex;
layout(binding = 8) uniform sampler2D basaltNormalTex;

uniform float rainWetness;

in vec3 vRel;
in vec3 vNormal;
in vec3 vLocalPos;
in vec2 vUv;
flat in int vMat;
in float vAo;
in float vTint;
in float vWetLine;
in float vDamp;
in float vShadeBias;
in float vCoastFlag;
in vec3 vInstUp;

layout(location = 0) out vec4 color;

float rHash(vec2 p) {
  p = fract(p * vec2(127.1, 311.7));
  p += dot(p, p + 34.5);
  return fract(p.x * p.y);
}
float rNoise(vec2 p) {
  vec2 i = floor(p), f = p - i;
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(rHash(i), rHash(i + vec2(1, 0)), f.x),
             mix(rHash(i + vec2(0, 1)), rHash(i + vec2(1, 1)), f.x), f.y);
}

void main() {
  vec3 up = normalize(vInstUp);
  vec3 view = normalize(-vRel);
  vec3 n = normalize(vNormal);
  bool doubleSided = (vMat == 1 || vMat == 2 || vMat == 3 || vMat == 4 || vMat == 5 || vMat == 14 || vMat == 17 || vMat == 18);
  if (doubleSided && !gl_FrontFacing) n = -n;

  vec3 albedo = vec3(0.08);
  float rough = 0.65;
  float f0Scalar = 0.04;
  float sssWeight = 0.0;
  vec3 sssTint = vec3(0.25, 0.55, 0.14);

  // Tangent frame for procedural normal maps.
  vec3 dp1 = dFdx(vRel), dp2 = dFdy(vRel);
  vec2 duv1 = dFdx(vUv), duv2 = dFdy(vUv);
  float det = duv1.x * duv2.y - duv1.y * duv2.x;
  vec3 T = abs(det) > 1e-7 ? normalize((dp1 * duv2.y - dp2 * duv1.y) * sign(det)) : normalize(cross(up, n + vec3(0.001, 0.0, 0.0)));
  vec3 B = normalize(cross(n, T));

  if (vMat == 0) {
    // Furrowed mossy olive-emerald mangrove bark & stilt roots (rich sunlit moss
    // catches upward mirror-water sky bounce above a razor-dark wet meniscus!).
    vec3 bCol = texture(barkColorTex, vUv).rgb * 1.95;
    vec3 bn = texture(barkNormalTex, vUv).xyz * 2.0 - 1.0;
    n = normalize(n + (T * bn.x + B * bn.y) * 0.68);
    float upMoss = smoothstep(0.05, 0.72, dot(n, up)) * smoothstep(0.16, 1.35, vLocalPos.y);
    float sideMoss = smoothstep(0.22, 0.82, rNoise(vLocalPos.xz * 2.6 + vLocalPos.y * 1.4)) * smoothstep(0.20, 1.6, vLocalPos.y);
    // Stilt roots and buttress fins keep their furrowed grey-brown bark; moss
    // rides their upper edges and thickens up the trunk.
    float mossW = clamp(upMoss * 0.74 + sideMoss * 0.40 * smoothstep(0.9, 2.8, vLocalPos.y), 0.0, 0.88);
    vec3 mossCol = vec3(0.142, 0.245, 0.048) * (0.84 + 0.40 * vTint);
    float furrow = smoothstep(0.30, 0.70, dot(bCol, vec3(0.333)) * 2.2);
    vec3 barkCol = bCol * vec3(1.30, 1.10, 0.90) * (0.72 + 0.62 * furrow) * (0.86 + 0.40 * vTint);
    albedo = mix(barkCol, mossCol, mossW);
    rough = mix(0.76, 0.88, mossW);
  } else if (vMat == 1) {
    // Crisp alpha-cutout emerald-olive tropical mangrove leaf spray!
    vec4 s = texture(leafColorTex, vUv);
    if (s.a < 0.36) discard;
    vec3 ln = texture(leafNormalTex, vUv).xyz * 2.0 - 1.0;
    n = normalize(n + (T * ln.x + B * ln.y) * 0.45);
    vec3 tone = mix(vec3(0.72, 0.90, 0.68), vec3(1.10, 1.06, 0.78), vTint);
    albedo = s.rgb * tone;
    rough = gl_FrontFacing ? 0.24 : 0.62;
    f0Scalar = 0.048;
    sssWeight = 0.54;
    sssTint = vec3(0.18, 0.48, 0.10);
  } else if (vMat == 2) {
    // Iconic arching wine-crimson terminal mangrove shoots!
    vec4 s = texture(crimsonColorTex, vUv);
    if (s.a < 0.36) discard;
    albedo = s.rgb * mix(vec3(0.84, 0.76, 0.78), vec3(1.25, 0.90, 0.92), vTint);
    rough = 0.28;
    f0Scalar = 0.048;
    sssWeight = 0.58;
    sssTint = vec3(0.58, 0.06, 0.10);
  } else if (vMat == 3) {
    // Bright fresh jade-green palmate sapling umbrella fronds!
    vec4 s = texture(palmateColorTex, vUv);
    if (s.a < 0.36) discard;
    albedo = s.rgb * mix(vec3(0.95, 1.15, 0.98), vec3(1.18, 1.28, 1.06), vTint);
    rough = 0.24;
    f0Scalar = 0.050;
    sssWeight = 0.68;
    sssTint = vec3(0.24, 0.62, 0.24);
  } else if (vMat == 4) {
    // Hanging wispy Spanish-moss / epiphyte curtains!
    vec4 s = texture(mossCurtainTex, vUv);
    if (s.a < 0.38) discard;
    albedo = s.rgb * mix(vec3(0.84, 0.92, 0.72), vec3(1.14, 1.18, 0.92), vTint);
    rough = 0.88;
    sssWeight = 0.45;
    sssTint = vec3(0.26, 0.38, 0.14);
  } else if (vMat == 5) {
    // Lush spiky riparian olive-emerald marsh sedge & river reeds!
    float tip = vUv.y;
    vec3 baseCol = mix(vec3(0.048, 0.080, 0.024), vec3(0.072, 0.105, 0.032), vTint);
    vec3 tipCol  = mix(vec3(0.185, 0.235, 0.068), vec3(0.295, 0.265, 0.095), vTint);
    albedo = mix(baseCol, tipCol, smoothstep(0.12, 0.90, tip));
    rough = mix(0.40, 0.54, tip);
    sssWeight = 0.48 * tip;
    sssTint = vec3(0.32, 0.48, 0.10);
  } else if (vMat == 6) {
    // Water-worn dark wet mossy river cobbles & foreground crab boulder!
    vec3 rCol = texture(basaltColorTex, vUv * 1.4).rgb;
    vec3 rn = texture(basaltNormalTex, vUv * 1.4).xyz * 2.0 - 1.0;
    n = normalize(n + (T * rn.x + B * rn.y) * 0.62);
    float upMoss = smoothstep(0.48, 0.88, dot(n, up)) * smoothstep(0.04, 0.28, vLocalPos.y);
    float mPatch = smoothstep(0.28, 0.78, rNoise(vLocalPos.xz * 4.5 + vTint * 7.0));
    albedo = mix(rCol * mix(0.76, 1.24, vTint), vec3(0.068, 0.132, 0.038), upMoss * (0.35 + 0.45 * mPatch));
    rough = mix(0.22, 0.74, upMoss * mPatch);
  } else if (vMat == 7) {
    // Delicate pale seafoam-turquoise mineral marsh pebbles beside foreground crab rock!
    // Glossy cerulean spore beads.
    albedo = mix(vec3(0.085, 0.36, 0.62), vec3(0.30, 0.66, 0.86), vTint);
    rough = 0.16;
    f0Scalar = 0.056;
    sssWeight = 0.30;
    sssTint = vec3(0.10, 0.42, 0.70);
  } else if (vMat == 8) {
    // Brackwater gorge wall. vUv = (column coordinate, height in metres above the
    // wall's foot on still water); the same surface carries the bank apron, both
    // column tiers, the bench between them and the plateau.
    float colId = floor(vUv.x), colF = vUv.x - colId, hY = vUv.y;
    float colSeed = rHash(vec2(colId, 17.0));
    float upFace = dot(vNormal, up);
    float flatTop = smoothstep(0.52, 0.84, upFace);
    float wall = 1.0 - smoothstep(0.40, 0.72, upFace);
    // Each column samples the rock from its own offset: no tile lines up with
    // its neighbour, and the seam falls inside the joint.
    vec2 rockUv = vec2(vLocalPos.x, vLocalPos.y) * 0.105 + vec2(7.3, 3.1) * colSeed;
    vec2 groundUv = vLocalPos.xz * 0.21;
    vec3 rCol = mix(texture(basaltColorTex, rockUv).rgb, texture(basaltColorTex, groundUv).rgb, flatTop);
    vec3 rn = mix(texture(basaltNormalTex, rockUv).xyz, texture(basaltNormalTex, groundUv).xyz, flatTop) * 2.0 - 1.0;
    // Joints narrower than a pixel fold into the average tone instead of shimmering.
    float span = fwidth(vUv.x);
    float seen = 1.0 - smoothstep(0.30, 1.10, span);
    float jointGap = 1.0 - smoothstep(0.0, 0.085 + span, min(colF, 1.0 - colF));
    float blockH = mix(2.6, 5.8, rHash(vec2(colId, 41.0)));
    float blockF = fract(hY / blockH + 5.0 * colSeed);
    float crossJoint = (1.0 - smoothstep(0.0, 0.030 + fwidth(hY / blockH), min(blockF, 1.0 - blockF))) *
                  (1.0 - smoothstep(0.02, 0.20, fwidth(hY / blockH)));
    n = normalize(n + (T * (rn.x + (colF - 0.5) * 1.15 * seen) + B * rn.y) * 0.74 * wall +
                  (T * rn.x + B * rn.y) * 0.5 * (1.0 - wall));
    float streak = rNoise(vec2(vUv.x * 2.3, hY * 0.07));
    float macro = rNoise(vec2(vUv.x * 0.19, hY * 0.043));
    float tone = mix(0.68, 1.34, 0.55 * colSeed + 0.45 * macro) * mix(0.76, 1.14, streak);
    // Warm weathered grey-brown / taupe-umber gorge basalt (matching the luminous
    // grey-brown terraced cliff walls in the Brackwater target, never black charcoal!).
    vec3 hue = mix(vec3(0.96, 0.91, 0.84), vec3(1.20, 1.04, 0.86), smoothstep(0.25, 0.78, rNoise(vec2(vUv.x * 0.37, hY * 0.021) + 6.3)));
    // Three scales of grain keep the faces from reading as smooth extrusions.
    float grainy = 0.5 * rNoise(vec2(vLocalPos.x * 0.9, hY * 0.55) + 11.0 * colSeed) +
                   0.3 * rNoise(vec2(vLocalPos.x * 2.7, hY * 1.9)) + 0.2 * rNoise(vec2(vLocalPos.x * 7.1, hY * 5.3));
    vec3 rock = rCol * hue * tone * 4.10 * mix(0.72, 1.32, grainy);
    rock *= 1.0 - wall * (mix(0.24, 0.66, seen) * jointGap + 0.38 * crossJoint);
    // Rain washes warm ochre-brown mineral oxidation down the faces below each rim.
    float wash = smoothstep(0.46, 0.84, rNoise(vec2(vUv.x * 1.1, hY * 0.035) + 3.7));
    rock = mix(rock, rock * vec3(1.36, 1.12, 0.86), 0.40 * wash * wall);
    // Pale cream-chalk tuff beds cross the columns level, one under each rim and a thin
    // parting between (calibrated to the 28 m lower & 68 m upper terraced rims).
    float slip = 1.1 * (rNoise(vec2(vLocalPos.x * 0.019, 3.7)) - 0.5) + 0.30 * (colSeed - 0.5);
    float bedY = hY + slip, bedSpan = fwidth(bedY);
    float pinch = smoothstep(0.20, 0.46, rNoise(vec2(vLocalPos.x * 0.031, 1.9)));
    float d1 = abs(bedY - 22.0), d2 = abs(bedY - 51.5);
    float thin = clamp(0.75 / (0.75 + bedSpan), 0.0, 1.0);
    float seamA = max((1.0 - smoothstep(0.28 + bedSpan, 0.58 + bedSpan, abs(d1 - 0.62))) * thin, 0.82 * (1.0 - smoothstep(0.65, 1.50, d1)));
    float seamB = max((1.0 - smoothstep(0.28 + bedSpan, 0.60 + bedSpan, abs(d2 - 0.82))) * thin, 0.82 * (1.0 - smoothstep(0.75, 1.65, d2)));
    float seamC = (1.0 - smoothstep(0.22 + bedSpan, 0.46 + bedSpan, abs(bedY - 38.5))) * pinch * thin;
    float beds = max(seamA, max(seamB, seamC)) * wall * (0.80 + 0.20 * streak);
    albedo = mix(rock, vec3(0.82, 0.80, 0.74) * (0.86 + 0.24 * rCol.g / max(0.04, dot(rCol, vec3(0.333)))), beds * 0.95);
    // Sunlit olive-moss holds every ledge the rain reaches, and creeps down the damp joints.
    float tuft = 0.5 * rNoise(vLocalPos.xz * 0.42) + 0.3 * rNoise(vLocalPos.xz * 1.7) + 0.2 * rNoise(vLocalPos.xz * 5.3);
    vec3 moss = mix(vec3(0.068, 0.135, 0.032), vec3(0.240, 0.345, 0.082), smoothstep(0.24, 0.76, tuft + 0.2 * (vTint - 0.5)));
    float creep = wall * smoothstep(0.58, 0.86, rNoise(vec2(vUv.x * 1.3, hY * 0.10) + 9.2)) * (0.35 + 0.65 * jointGap * seen);
    albedo = mix(albedo, moss * 0.72, 0.62 * creep * (1.0 - beds));
    albedo = mix(albedo, moss, flatTop * (0.86 + 0.14 * tuft));
    // The bank: sedge sward on the level, silt and shingle where the river reaches.
    float bank = flatTop * (1.0 - smoothstep(4.5, 8.0, hY));
    float silt = bank * (1.0 - smoothstep(0.35, 1.10, hY + 0.45 * (tuft - 0.5)));
    float shingle = smoothstep(0.60, 0.84, rNoise(vLocalPos.xz * 2.6 + 4.1));
    vec3 sward = mix(vec3(0.060, 0.086, 0.030), vec3(0.185, 0.205, 0.075), smoothstep(0.22, 0.80, tuft));
    albedo = mix(albedo, sward, bank);
    albedo = mix(albedo, mix(vec3(0.150, 0.112, 0.074), vec3(0.20, 0.20, 0.185), shingle) * (0.70 + 0.50 * rCol.g), silt);
    float soaked = 1.0 - smoothstep(-0.05, 0.42, hY);
    albedo *= mix(1.0, 0.50, soaked);
    rough = mix(mix(0.82, 0.93, flatTop), 0.16, soaked * 0.85);
    f0Scalar = mix(0.04, 0.06, soaked);
  } else if (vMat == 9) {
    // Lush mossy dark green canyon cliff terrace shrub sward!
    float gr = rNoise(vLocalPos.xz * 0.8);
    albedo = mix(vec3(0.036, 0.082, 0.026), vec3(0.115, 0.165, 0.046), 0.5 * vTint + 0.5 * gr);
    rough = 0.88;
  } else if (vMat == 10) {
    // SHARP ANGULAR FRACTURED VOLCANIC BASALT COASTAL SHELF LEDGES & BOULDERS!
    // Crisp wet obsidian-charcoal splash contrast vs dry grey-slate basalt with pale coastal lichen!
    // A light touch of the true facet keeps cleaved edges crisp; more than
    // that shades every triangle flat and the shelf reads as low-poly.
    vec3 facet = normalize(cross(dFdx(vRel), dFdy(vRel)));
    if (dot(facet, view) < 0.0) facet = -facet;
    n = normalize(mix(n, facet, 0.12));
    float topFace = smoothstep(0.52, 0.84, dot(n, up));
    // Risers take their rock from a vertical chart so nothing streaks down them.
    vec2 flatUv = vUv * 2.8 + vec2(rNoise(vLocalPos.xz * 0.7) * 0.25);
    vec2 riserUv = vec2(vLocalPos.x + vLocalPos.z, vLocalPos.y * 1.6) * 1.45;
    vec3 rCol = mix(texture(basaltColorTex, riserUv).rgb, texture(basaltColorTex, flatUv).rgb, topFace);
    vec3 rn = mix(texture(basaltNormalTex, riserUv).xyz, texture(basaltNormalTex, flatUv).xyz, topFace) * 2.0 - 1.0;
    n = normalize(n + (T * rn.x + B * rn.y) * mix(0.88, 0.62, topFace));
    float grain = rNoise(vLocalPos.xz * 6.5 + vLocalPos.y * 4.5) * 0.65 +
                  rNoise(vLocalPos.xz * 19.0 - vLocalPos.y * 11.0) * 0.35;
    // Cool wet volcanic obsidian-charcoal slate: aperiodic fracture bedding on risers
    // (ZERO periodic stripes!) and glossy dark wet cleaved tops catching crisp sky Fresnel!
    float tone = clamp(dot(rCol, vec3(0.299, 0.587, 0.114)) * 1.95 + 0.022, 0.024, 0.195);
    float aperiodicBed = rNoise(vec2(vLocalPos.y * 11.0 + rNoise(vLocalPos.xz * 1.8) * 1.6, vLocalPos.x * 1.4 - vLocalPos.z * 1.2));
    float rimCatch = smoothstep(0.98, 1.08, vAo);
    vec3 slate = vec3(tone) * vec3(0.84, 0.93, 1.04) * mix(0.40 + 0.44 * aperiodicBed, 1.18, topFace) * mix(0.76, 1.22, vTint);
    slate *= 1.0 + 0.22 * rimCatch;
    albedo = slate * (0.64 + 0.56 * grain);
    // Subtle pale grey-green coastal crustose lichen strictly on higher dry ledges/boulders!
    float dryZone = smoothstep(vWetLine + 0.24, vWetLine + 0.62, vLocalPos.y);
    float lichenNoise = rNoise(vLocalPos.xz * 3.4 + vTint * 11.0) * 0.6 + rNoise(vLocalPos.xz * 11.5) * 0.4;
    float lichen = dryZone * topFace * smoothstep(0.56, 0.78, lichenNoise);
    albedo = mix(albedo, vec3(0.24, 0.27, 0.23) * (0.85 + 0.30 * grain), lichen * 0.38);
    // A glassy water film glazes the flat wet cleaved tops; risers stay satin-wet.
    rough = mix(0.30, 0.036, topFace);
    rough = mix(rough, 0.74, dryZone * 0.68);
    f0Scalar = mix(0.062, 0.132, topFace * (1.0 - dryZone * 0.55));
  } else if (vMat == 11) {
    // Naturally muted dark wet submerged burgundy-wine intertidal sea anemone
    // (reads clearly underwater beneath the crystal-clear reflective tidepool film).
    float tip = vAo;
    albedo = mix(vec3(0.038, 0.009, 0.014), vec3(0.185, 0.038, 0.052), tip) * (0.86 + 0.28 * vTint);
    rough = 0.14;
    f0Scalar = 0.062;
    sssWeight = 0.18;
    sssTint = vec3(0.22, 0.042, 0.056);
  } else if (vMat == 12) {
    // Naturally muted wet submerged dusty seafoam-sage intertidal sea anemone.
    float tip = vAo;
    albedo = mix(vec3(0.026, 0.062, 0.056), vec3(0.118, 0.215, 0.188), tip) * (0.86 + 0.28 * vTint);
    rough = 0.14;
    f0Scalar = 0.062;
    sssWeight = 0.18;
    sssTint = vec3(0.090, 0.195, 0.165);
  } else if (vMat == 13) {
    // Hyper-glossy wet dark-bronze closed anemone dome catching razor-sharp bright sky specular ovals!
    albedo = mix(vec3(0.024, 0.026, 0.018), vec3(0.088, 0.074, 0.046), vTint);
    rough = 0.010;
    f0Scalar = 0.20;
  } else if (vMat == 14) {
    // Draped slick glossy golden-amber/bronze wet bull-kelp ribbons!
    float mid = 1.0 - abs(vUv.x - 0.5) * 2.0;
    albedo = mix(vec3(0.115, 0.082, 0.018), vec3(0.36, 0.24, 0.048), 0.45 * vTint + 0.55 * mid);
    rough = 0.052;
    f0Scalar = 0.082;
    sssWeight = 0.44;
    sssTint = vec3(0.42, 0.26, 0.04);
  } else if (vMat == 15) {
    // Thick warm-cream / sandy-ivory calcareous intertidal barnacle volcano crust!
    // Dark rock-matched base skirt (vTint == 0) blends seamlessly into basalt with zero stalks.
    float gr = rNoise(vLocalPos.xz * 28.0);
    vec3 shell = mix(vec3(0.56, 0.50, 0.40), vec3(0.95, 0.89, 0.76), 0.55 * vTint + 0.45 * gr);
    albedo = mix(vec3(0.042, 0.044, 0.048), shell, smoothstep(0.06, 0.20, vTint));
    rough = 0.62;
  } else if (vMat == 16) {
    // Glossy midnight-indigo/slate-black intertidal mussel bed shells!
    albedo = mix(vec3(0.020, 0.030, 0.062), vec3(0.070, 0.105, 0.200), vTint * vTint);
    rough = 0.080;
    f0Scalar = 0.095;
  } else if (vMat == 17) {
    // Sunlit warm olive-gold coastal cliff tussock grass!
    float tip = vUv.y;
    albedo = mix(vec3(0.082, 0.076, 0.024), vec3(0.55, 0.45, 0.14), smoothstep(0.08, 0.80, tip) * (0.84 + 0.32 * vTint));
    rough = 0.50;
    sssWeight = 0.56 * tip;
    sssTint = vec3(0.52, 0.44, 0.14);
  } else if (vMat == 18) {
    // Dark deep-emerald underwater eelgrass/kelp waving beneath foreground ocean water!
    float tip = vUv.y;
    albedo = mix(vec3(0.016, 0.050, 0.030), vec3(0.085, 0.165, 0.075), tip * (0.75 + 0.45 * vTint));
    rough = 0.38;
  } else if (vMat == 19) {
    // Richly textured warm sunlit alluvial ochre-umber river-silt sandbank spit with pebble grit,
    // glistening wet shoreline meniscus, and seamless submerged riverbed transition!
    vec2 sUv = vLocalPos.xz;
    float macro = rNoise(sUv * 1.45) * 0.55 + rNoise(sUv * 3.8 + 4.1) * 0.45;
    float fineGrit = rNoise(sUv * 14.5) * 0.55 + rNoise(sUv * 38.0 - 2.3) * 0.45;
    float pebble = smoothstep(0.64, 0.85, rNoise(sUv * 24.0 + macro * 2.5));
    float wetEdge = 1.0 - smoothstep(-0.02, 0.24, vLocalPos.y + (macro - 0.5) * 0.06);
    float subBed = 1.0 - smoothstep(-0.18, 0.02, vLocalPos.y);
    float dampBank = 1.0 - smoothstep(0.18, 0.48, vLocalPos.y);
    float nX = rNoise(sUv * 18.0 + vec2(0.08, 0.0)) - rNoise(sUv * 18.0 - vec2(0.08, 0.0));
    float nZ = rNoise(sUv * 18.0 + vec2(0.0, 0.08)) - rNoise(sUv * 18.0 - vec2(0.0, 0.08));
    n = normalize(n + (T * nX + B * nZ) * mix(0.32, 0.08, wetEdge));
    // Wet alluvial mud: umber silt with ripple-sorted grit, scattered grey and
    // rust river pebbles, and a dark glossy margin where the river laps it.
    vec3 drySilt = mix(vec3(0.150, 0.104, 0.074), vec3(0.262, 0.190, 0.136), 0.45 * macro + 0.35 * fineGrit + 0.20 * vTint);
    float ripple = rNoise(vec2(sUv.x * 1.1 + 2.0 * macro, sUv.y * 7.5));
    drySilt *= 0.86 + 0.26 * smoothstep(0.35, 0.70, ripple);
    vec2 stoneCell = sUv * 6.5 + 1.7 * vec2(rNoise(sUv * 1.9), rNoise(sUv * 1.9 + 7.7));
    vec2 stoneId = floor(stoneCell), stoneAt = fract(stoneCell) - 0.5;
    float stoneKeep = step(0.66, rHash(stoneId + 3.1));
    vec2 stoneSeat = (vec2(rHash(stoneId), rHash(stoneId + 9.4)) - 0.5) * 0.5;
    float stoneR = mix(0.10, 0.26, rHash(stoneId + 5.2));
    float stone = stoneKeep * (1.0 - smoothstep(stoneR * 0.72, stoneR, length((stoneAt - stoneSeat) * vec2(1.0, 1.0 + 0.5 * rHash(stoneId + 1.3)))));
    vec3 stoneCol = mix(vec3(0.115, 0.118, 0.112), vec3(0.30, 0.285, 0.25), rHash(stoneId + 6.6));
    stoneCol = mix(stoneCol, vec3(0.22, 0.13, 0.085), step(0.78, rHash(stoneId + 2.9)));
    drySilt = mix(drySilt, vec3(0.105, 0.098, 0.088), pebble * 0.42);
    drySilt = mix(drySilt, stoneCol * (0.8 + 0.4 * fineGrit), stone);
    albedo = mix(drySilt, drySilt * 0.50, clamp(wetEdge * 0.90 + dampBank * 0.30, 0.0, 0.92));
    albedo = mix(albedo, vec3(0.048, 0.062, 0.056) * (0.7 + 0.6 * fineGrit), subBed * 0.88);
    // Rooted trunks and standing birds shade the mud at their feet.
    float seat = max(exp(-dot(sUv - vec2(-7.8, 13.85), sUv - vec2(-7.8, 13.85)) / 3.6),
                     0.8 * exp(-dot(sUv - vec2(-8.6, 10.65), sUv - vec2(-8.6, 10.65)) / 0.5));
    albedo *= 1.0 - 0.30 * seat;
    rough = mix(mix(0.70, 0.46, stone), 0.075, clamp(wetEdge * 0.96 + dampBank * 0.30, 0.0, 0.98));
    f0Scalar = mix(0.040, 0.068, wetEdge);
  }

  // Wet-line capillary darkening & glossy meniscus water sheen on bark, stilt roots, rock, and intertidal surfaces!
  if (vMat == 0 || vMat == 6 || vMat == 10 || vMat == 15 || vMat == 16) {
    float wander = 0.06 * sin(vLocalPos.x * 3.1 + vLocalPos.z * 2.7) + 0.03 * rNoise(vLocalPos.xz * 4.5);
    float wet = 1.0 - smoothstep(vWetLine - 0.04, vWetLine + 0.26, vLocalPos.y + wander);
    // Crisp dark capillary meniscus contact line right at the waterline on mangrove roots & basalt!
    float meniscus = exp(-pow((vLocalPos.y - vWetLine) / 0.11, 2.0));
    float darkFactor = (vMat == 15) ? 0.88 : (vMat == 0 ? 0.48 : 0.44);
    albedo *= mix(1.0, darkFactor, wet) * mix(1.0, 0.74, meniscus * 0.60) * mix(1.0, 0.90, vDamp * (1.0 - wet));
    rough = mix(rough, min(rough, 0.070), clamp(wet * 0.92 + meniscus * 0.48, 0.0, 1.0));
    rough = mix(rough, rough * 0.78, vDamp * (1.0 - wet));
    f0Scalar = mix(f0Scalar, 0.070, clamp(max(wet, meniscus * 0.8), 0.0, 1.0));
  }

  // Full physically based lighting: CSM shadows + Sky IBL + Fresnel specular + Backlit foliage SSS.
  float lit = terrainShadow(vRel, n, up, 0.0);
  vec3 sunCol = sunColorAt(up, 0.0);
  if (vCoastFlag > 0.5) {
    float sLum = dot(sunCol, vec3(0.28, 0.54, 0.18));
    sunCol = mix(sunCol, vec3(sLum) * vec3(0.84, 0.94, 1.04), 0.78);
  }

  vec3 H = normalize(sun + view);
  float NoL = max(dot(n, sun), 0.0);
  float NoV = clamp(dot(n, view), 0.02, 1.0);
  float NoH = max(dot(n, H), 0.0);
  float VoH = max(dot(view, H), 0.0);
  float alpha = max(rough * rough, 0.002);
  vec3 f0 = vec3(f0Scalar);
  vec3 F = fresnelSchlick(f0, VoH);
  vec3 spec = distributionGGX(NoH, alpha) * visibilityGGX(NoV, NoL, alpha) * F * PI;

  vec3 skyDiff = skyIrradiance(n, up, sun);
  vec3 mirrorRay = reflect(-view, n);
  vec3 skySpec = nightMirror(skyReflection(mirrorRay, up, sun, rough), up);
  // A wet riser mirrors the shelf below it, not the probe's ground colour.
  if (vMat == 10 || vMat == 15 || vMat == 16) skySpec *= smoothstep(-0.30, 0.12, dot(mirrorRay, up));
  vec2 dfg = textureLod(iblBRDF, vec2(NoV, rough), 0.0).rg;
  vec3 mirror = f0 * dfg.x + dfg.y;
  float ao = clamp(vAo * vShadeBias, 0.15, 1.25);

  if (vCoastFlag > 0.5) {
    // Open stormy intertidal shelf receives cool bright overcast sky bounce and crisp wet specular;
    // coastal grass tussocks keep warm sunlit olive-gold bounce so they never wash to cool blue-grey!
    skyDiff *= (vMat == 10) ? vec3(1.15) : (vMat == 17 ? vec3(1.62, 1.54, 1.12) : vec3(1.42));
    skySpec *= (vMat == 10 || vMat == 13) ? 2.15 : 1.58;
  } else if (vMat == 0) {
    // Mirror-calm brackish water beneath wading mangrove stilt roots bounces bright
    // overcast sky light UP onto the mossy buttress arches (above the wet meniscus)!
    float waterBounce = smoothstep(3.8, 0.15, vLocalPos.y) * smoothstep(vWetLine - 0.02, vWetLine + 0.35, vLocalPos.y);
    skyDiff += skyIrradiance(up, up, sun) * (0.62 + 0.86 * waterBounce) * vec3(0.92, 1.06, 0.88);
  }

  // Beer-Lambert self-shadowing through low sedge, tussock and marsh turf.
  float turfKappa = (vMat == 5 || vMat == 17) ? 1.3 : vMat == 7 ? 1.1 : 0.0;
  vec2 turf = turfLight(vRel, sun, turfKappa);
  ao *= turf.y;
  vec3 ambient = albedo * (1.0 - mirror) * skyDiff * ao + mirror * skySpec * (0.55 + 0.45 * ao);
  vec3 direct = sunCol * lit * turf.x;
  vec3 sss = vec3(0.0);
  if (sssWeight > 0.001) {
    float backL = max(dot(-n, sun), 0.0) * 0.65 + 0.35 * pow(max(dot(view, -sun), 0.0), 3.0);
    sss = sssTint * sssWeight * (direct * backL * 1.15 + skyDiff * 0.24) * ao;
  }

  vec3 radiance = ambient + direct * (NoL * (albedo * (1.0 - F) + spec)) + sss;
  if (vMat == 13) {
    // Crisp bright overcast sky-dome oval specular catch on the wet convex dome apex.
    float domeSky = pow(clamp(dot(mirrorRay, up), 0.0, 1.0), 18.0);
    radiance += skyIrradiance(up, up, sun) * vec3(1.15, 1.22, 1.28) * domeSky * 2.8;
  }

  // Subtle cool valley aerial perspective strictly on distant canyon walls/trees (ZERO foreground wash!).
  float dist = length(vRel);
  if (vMat == 8 || vMat == 9) {
    // The froxel mist already veils the far gorge; keep only a thin cool aerial tint here.
    float cliffHaze = smoothstep(260.0, 1200.0, dist) * 0.22;
    radiance = mix(radiance, skyIrradiance(up, up, sun) * vec3(0.70, 0.82, 0.92), cliffHaze);
  } else if (vMat != 17) {
    float farHaze = smoothstep(75.0, 380.0, dist) * 0.22;
    radiance = mix(radiance, skyIrradiance(up, up, sun) * vec3(0.76, 0.88, 0.94), farHaze);
  }

  storeMaterial(albedo, n, rough);
  color = vec4(radiance, 1.0);
}
)GLSL";

// ---- Glassy Crystal-Clear Intertidal Tidepool Water Shaders ----

inline const std::string poolWaterVertexSource = R"GLSL(#version 460 core
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec3 inParams;

uniform mat4 projection;
uniform vec3 originRel;
uniform vec3 forwardDir, rightDir, upDir;

out vec3 vRel;
out vec3 vNormal;
out vec3 vParams;

void main() {
  vec3 rel = originRel + inPos;
  vRel = rel;
  vNormal = normalize(inNormal);
  vParams = inParams;
  gl_Position = projection * vec4(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir), 1.0);
}
)GLSL";

inline const std::string poolWaterFragmentSource =
    std::string("#version 460 core\n") + pbrGLSL + skyProbeGLSL +
    shadowGLSL + farShadowGLSL + terrainLightGLSL + R"GLSL(
uniform float waterTime;
uniform vec3 poolUp;
uniform vec3 poolEast;
uniform vec3 poolNorth;

in vec3 vRel;
in vec3 vNormal;
in vec3 vParams; // x=edgeFade (0..1), y=localX, z=localZ

layout(location = 0) out vec4 color;

float pHash(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}
float pNoise(vec2 p) {
  vec2 i = floor(p), f = p - i;
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(pHash(i), pHash(i + vec2(1, 0)), f.x),
             mix(pHash(i + vec2(0, 1)), pHash(i + vec2(1, 1)), f.x), f.y);
}

void main() {
  vec3 up = normalize(poolUp);
  vec3 view = normalize(-vRel);

  // Ultra-subtle calm tidepool surface micro-ripples so sky reflections stay glassy & crisp!
  vec2 p = vParams.yz * 3.8;
  vec2 drift = vec2(waterTime * 0.22, -waterTime * 0.16);
  float r0 = pNoise(p + drift) * 0.65 + pNoise(p * 2.3 - drift * 1.4 + 4.1) * 0.35;
  float rX = pNoise(p + vec2(0.08, 0.0) + drift) * 0.65 + pNoise((p + vec2(0.08, 0.0)) * 2.3 - drift * 1.4 + 4.1) * 0.35;
  float rZ = pNoise(p + vec2(0.0, 0.08) + drift) * 0.65 + pNoise((p + vec2(0.0, 0.08)) * 2.3 - drift * 1.4 + 4.1) * 0.35;
  vec3 n = normalize(vNormal + poolEast * ((r0 - rX) * 0.22) + poolNorth * ((r0 - rZ) * 0.22));

  float NoV = clamp(dot(n, view), 0.02, 1.0);
  // Crystal-clear liquid-glass tidepool Fresnel: ultra-clear transparent dark water
  // right over the foreground submerged anemones (ZERO milky haze!), sweeping smoothly
  // into crisp luminous overcast sky-cloud reflections across the grazing water & rim!
  float fresnel = mix(0.055, 0.94, pow(1.0 - NoV, 2.55));
  float rearMirror = smoothstep(-0.32, 1.05, vParams.z) * 0.28;
  float rimMeniscus = smoothstep(0.28, 0.05, vParams.x) * smoothstep(0.0, 0.07, vParams.x) * 0.26;
  float reflW = clamp(fresnel + rearMirror * (1.0 - fresnel) + rimMeniscus * 0.50, 0.0, 0.95);

  vec3 reflDir = reflect(-view, n);
  vec3 zenithRefl = normalize(mix(reflDir, up, 0.14));
  vec3 skyRefl = nightMirror(skyReflection(zenithRefl, up, sun, 0.004), up);
  // Broad, smooth reflected overcast sky-cloud contrast (glassy mirror patches,
  // zero small zebra squiggles!) so the tidepool reflects the brooding storm sky cleanly.
  vec2 cloudUV = vec2(dot(reflDir, poolEast), dot(reflDir, poolNorth)) / max(dot(reflDir, up), 0.22);
  float cA = pNoise(cloudUV * 0.36 + vec2(1.7, 3.2));
  float cB = pNoise(cloudUV * 0.88 + vec2(cA * 1.1, -2.4));
  float skyBreak = smoothstep(0.26, 0.82, 0.68 * cA + 0.32 * cB);
  float sLum = max(0.58, dot(skyRefl, vec3(0.28, 0.54, 0.18)));
  vec3 darkCloudRefl = vec3(sLum) * vec3(0.38, 0.48, 0.56);
  vec3 brightCloudRefl = vec3(sLum) * vec3(1.85, 1.92, 1.98);
  vec3 crispSky = mix(darkCloudRefl, brightCloudRefl, skyBreak);
  skyRefl = min(mix(skyRefl, crispSky, 0.68), vec3(2.45));

  // Delicate surface ripple sky-glint catch along gentle micro-ripples
  float rippleGlint = smoothstep(0.024, 0.072, abs(r0 - rX) + abs(r0 - rZ)) * 0.12;
  vec3 tintCol = vec3(0.005, 0.020, 0.026) * skyIrradiance(up, up, sun);
  float edge = smoothstep(0.0, 0.10, vParams.x);
  // Crystal-clear center (~0.045 alpha) ramping smoothly where bright sky breaks reflect!
  float alpha = clamp((0.045 + (0.48 + 0.22 * skyBreak) * reflW + rippleGlint * 0.20) * edge, 0.0, 0.70);
  vec3 outCol = mix(tintCol, skyRefl, clamp(reflW * 1.15 + rippleGlint + rimMeniscus * 0.35, 0.0, 1.0));
  color = vec4(outCol, alpha);
}
)GLSL";

// ---- Main Riparian & Coast Real-Foliage Renderer ----

class FoliageRenderer {
  RiparianTextures textures;
  std::unique_ptr<Program> sceneProg, casterProg, poolProg;
  GLuint vao = 0, vbo = 0, ebo = 0;
  GLuint poolVao = 0, poolVbo = 0, poolEbo = 0;
  uint32_t poolIndexCount = 0;
  Axis poolOriginD{};
  V3 poolEast{}, poolNorth{};

  std::array<MeshSlice, MeshKindCount> slices{};
  std::array<std::vector<CpuInstance>, MeshKindCount> byKind{};
  // Static cell-local instances, GPU frustum/LOD culled and drawn indirectly.
  foliage_indirect::IndirectSet indirect;
  foliage_indirect::TurfCanopy turf;
  std::array<foliage_indirect::Sphere, MeshKindCount> bounds{};
  std::array<std::vector<V3>, MeshKindCount> turfPoints{};
  float maxReach = 0.f;

  bool initialized = false;
  int activeStand = -1; // 0 = Brackwater Estuary, 1 = Intertidal Coast
  bool hasGlobal = false;
  int cachedFace = -1;
  int64_t cachedCellX = 0, cachedCellZ = 0;
  uint64_t revision = 0, populations = 0;
  // The 48 m streaming key, held with hysteresis, and the habitat test for it.
  int keyFace = -1;
  // Centre of the held 48 m streaming key cell. Global scatter is gathered
  // around it rather than the eye, so a cell's contents never depend on where
  // in it the observer stood.
  Axis keyCentre() const {
    return cubeAxis(keyFace, (double(keyX) + .5) * 48. / double(radius),
                    (double(keyZ) + .5) * 48. / double(radius));
  }
  int64_t keyX = 0, keyZ = 0;
  bool keyHabitat = false;
  std::array<std::shared_ptr<const solid_props::Shape>, MeshKindCount> solidShapes{};

  static bool isWood(int k) {
    return k == MangroveHeroA || k == MangroveHeroB || k == MangroveSmall;
  }
  static bool isRock(int k) {
    return k == CanyonBasaltCliff || k == CanyonBasaltCliffB || k == BasaltShelfSlabA ||
           k == BasaltShelfSlabB || k == BasaltSteppedLedge ||
           k == AngularCoastBoulder || k == AngularRiverStone;
  }

  // Collision shapes from the CPU meshes: traced bark trunks for mangroves
  // (stilt roots, bole and lean), the full rock mesh for stones, slabs, ledges
  // and canyon cliffs.
  void buildSolidShapes(const MeshBuilder &mb) {
    for (int k = 0; k < MeshKindCount; ++k) {
      const auto &slice = slices[k];
      if (isRock(k)) {
        auto shape = std::make_shared<solid_props::Shape>();
        for (uint32_t i = slice.firstIndex; i + 2 < slice.firstIndex + slice.indexCount; i += 3)
          shape->add(mb.verts[mb.inds[i]].pos, mb.verts[mb.inds[i + 1]].pos,
                     mb.verts[mb.inds[i + 2]].pos);
        solidShapes[k] = shape;
      } else if (isWood(k)) {
        std::vector<V3> bark;
        std::vector<bool> seen(mb.verts.size(), false);
        for (uint32_t i = slice.firstIndex; i < slice.firstIndex + slice.indexCount; ++i) {
          uint32_t v = mb.inds[i];
          if (seen[v]) continue;
          seen[v] = true;
          if (int(mb.verts[v].uvMat.z + 0.5f) == 0)
            bark.push_back(mb.verts[v].pos);
        }
        solidShapes[k] = solid_props::traceTrunk(bark, 3.0f);
      }
    }
  }

  void publishSolids() const {
    std::vector<solid_props::Solid> solids;
    for (int k = 0; k < MeshKindCount; ++k) {
      if (!solidShapes[k] || solidShapes[k]->tris.empty())
        continue;
      const auto surface = isWood(k) ? solid_props::Surface::Bark : solid_props::Surface::Rock;
      for (const auto &ci : byKind[k])
        solids.push_back(solid_props::make(ci.foot, ci.right, ci.up, ci.back, ci.scale,
                                           surface, uint16_t(k), solidShapes[k]));
    }
    solid_props::registry().publish(solid_props::Source::Riparian, std::move(solids));
  }

  void buildAllMeshes() {
    MeshBuilder mb;
    auto record = [&](MeshKind k, auto fn) {
      uint32_t start = uint32_t(mb.inds.size());
      fn();
      slices[k] = {start, uint32_t(mb.inds.size()) - start};
    };

    record(MangroveHeroA, [&] { mb.buildMangrove(1101u, true, false); });
    record(MangroveHeroB, [&] { mb.buildMangrove(2207u, false, false); });
    record(MangroveSmall, [&] { mb.buildMangrove(3313u, false, true); });
    record(PalmateSapling, [&] { mb.buildPalmateSapling(4409u); });
    record(RiparianSedgeClump, [&] { mb.buildSedgeClump(5501u, 68, 0.42f, 0.98f, 0.50f, 0.024f, 5.f); });
    record(RiparianReedClump, [&] { mb.buildSedgeClump(6607u, 52, 0.78f, 1.55f, 0.44f, 0.022f, 5.f); });
    record(AngularRiverStone, [&] { mb.buildAngularStone(7703u, 0.56f, 0.48f, 0.46f, 6.f); });
    record(MarshNodulePatch, [&] { mb.buildMarshNodules(8807u); });
    record(CanyonBasaltCliff, [&] { mb.buildCanyonBasaltCliff(cliffSeeds[0]); });
    record(RiverSandBank, [&] { mb.buildRiverSandBank(9973u); });
    record(SubmergedKelp, [&] { mb.buildSedgeClump(10037u, 34, 0.55f, 1.35f, 0.65f, 0.036f, 18.f); });
    record(BasaltShelfSlabA, [&] { mb.buildBasaltShelfSlab(10103u, true); });
    record(BasaltShelfSlabB, [&] { mb.buildBasaltShelfSlab(10211u, false); });
    record(BasaltSteppedLedge, [&] { mb.buildBasaltSteppedLedge(10301u); });
    record(AnemoneCrimson, [&] { mb.buildAnemone(10427u, 11.f); });
    record(AnemoneTeal, [&] { mb.buildAnemone(10513u, 12.f); });
    record(GlossyPoolDome, [&] { mb.buildGlossyPoolDome(10607u); });
    record(DrapedKelpRibbon, [&] { mb.buildDrapedKelp(10711u); });
    record(BarnacleCrustPatch, [&] { mb.buildBarnacleCrust(10831u); });
    record(MusselBedCluster, [&] { mb.buildMusselBed(10903u); });
    record(CoastalTussock, [&] { mb.buildSedgeClump(11003u, 48, 0.55f, 1.15f, 0.48f, 0.026f, 17.f); });
    record(AngularCoastBoulder, [&] { mb.buildAngularStone(11113u, 1.15f, 0.95f, 0.98f, 10.f); });
    record(CanyonBasaltCliffB, [&] { mb.buildCanyonBasaltCliff(cliffSeeds[1]); });
    buildSolidShapes(mb);
    initIndirect(mb);
    // Free blade and leaf ends of the bank plants, for the dew.
    for (MeshKind k : {PalmateSapling, RiparianSedgeClump, RiparianReedClump, CoastalTussock}) {
      dewTips[k] = foliage_tips::extract(
          mb.verts, mb.inds, slices[k].firstIndex, slices[k].indexCount,
          [](const Vertex &v) { return foliage_tips::P3{v.pos.x, v.pos.y, v.pos.z}; },
          [](const Vertex &v) { return v.extra.y; }, [](const Vertex &) { return true; });
    }

    glCreateVertexArrays(1, &vao);
    glCreateBuffers(1, &vbo);
    glCreateBuffers(1, &ebo);

    glNamedBufferData(vbo, GLsizeiptr(mb.verts.size() * sizeof(Vertex)), mb.verts.data(), GL_STATIC_DRAW);
    glNamedBufferData(ebo, GLsizeiptr(mb.inds.size() * sizeof(uint32_t)), mb.inds.data(), GL_STATIC_DRAW);

    glVertexArrayVertexBuffer(vao, 0, vbo, 0, sizeof(Vertex));
    glVertexArrayElementBuffer(vao, ebo);
    for (GLuint a = 0; a < 4; ++a) {
      glEnableVertexArrayAttrib(vao, a);
      glVertexArrayAttribFormat(vao, a, 3, GL_FLOAT, GL_FALSE, a * 12u);
      glVertexArrayAttribBinding(vao, a, 0);
    }

    glCreateVertexArrays(1, &poolVao);
    glCreateBuffers(1, &poolVbo);
    glCreateBuffers(1, &poolEbo);
    glVertexArrayVertexBuffer(poolVao, 0, poolVbo, 0, sizeof(PoolWaterVertex));
    glVertexArrayElementBuffer(poolVao, poolEbo);
    for (GLuint a = 0; a < 3; ++a) {
      glEnableVertexArrayAttrib(poolVao, a);
      glVertexArrayAttribFormat(poolVao, a, 3, GL_FLOAT, GL_FALSE, a * 12u);
      glVertexArrayAttribBinding(poolVao, a, 0);
    }
  }

  // LOD bands (metres at instance scale 1) for the dense shore groundcover.
  static foliage_indirect::KindLod lodFor(MeshKind k) {
    switch (k) {
    case RiparianSedgeClump: return {10.f, 24.f};
    case RiparianReedClump: return {14.f, 32.f};
    case SubmergedKelp: return {10.f, 24.f};
    // The headland tussocks stand alone on dark basalt at scale 2 to 9, where
    // the thinned clumps read as a few loose blades. A tussock keeps every
    // blade until it is about 25 pixels tall at 1080p; a clump is 384 triangles.
    case CoastalTussock: return {48.f, 110.f};
    case MarshNodulePatch: return {8.f, 18.f};
    case BarnacleCrustPatch: return {6.f, 14.f};
    case MusselBedCluster: return {6.f, 14.f};
    default: return {};
    }
  }
  static bool isTurf(MeshKind k) {
    return k == RiparianSedgeClump || k == RiparianReedClump || k == CoastalTussock ||
           k == MarshNodulePatch;
  }

  void initIndirect(MeshBuilder &mb) {
    std::vector<std::vector<foliage_indirect::IndirectSet::Prototype>> protos(MeshKindCount);
    std::vector<foliage_indirect::KindLod> lods(MeshKindCount);
    auto clump = [&](MeshKind k, auto &&build) {
      // Fewer, broader blades from the same seed keep the clump's coverage.
      for (int l = 1; l < 3; ++l) {
        uint32_t start = uint32_t(mb.inds.size());
        build(l == 1 ? 2 : 4, l == 1 ? 1.45f : 2.0f);
        protos[k].push_back({start, uint32_t(mb.inds.size()) - start});
      }
    };
    for (int k = 0; k < MeshKindCount; ++k) {
      lods[k] = lodFor(MeshKind(k));
      protos[k].push_back({slices[k].firstIndex, slices[k].indexCount});
    }
    clump(RiparianSedgeClump, [&](int d, float w) { mb.buildSedgeClump(5501u, 68 / d, 0.42f, 0.98f, 0.50f, 0.024f * w, 5.f); });
    clump(RiparianReedClump, [&](int d, float w) { mb.buildSedgeClump(6607u, 52 / d, 0.78f, 1.55f, 0.44f, 0.022f * w, 5.f); });
    clump(SubmergedKelp, [&](int d, float w) { mb.buildSedgeClump(10037u, 34 / d, 0.55f, 1.35f, 0.65f, 0.036f * w, 18.f); });
    clump(CoastalTussock, [&](int d, float w) { mb.buildSedgeClump(11003u, 48 / d, 0.55f, 1.15f, 0.48f, 0.026f * w, 17.f); });
    for (MeshKind k : {MarshNodulePatch, BarnacleCrustPatch, MusselBedCluster})
      for (int l = 1; l < 3; ++l) {
        auto [first, count] = foliage_indirect::decimateComponents(
            mb.verts, mb.inds, slices[k].firstIndex, slices[k].indexCount,
            l == 1 ? 0.5f : 0.25f, l == 1 ? 1.35f : 1.75f, 71u + uint32_t(k * 7 + l));
        protos[k].push_back({first, count});
      }
    for (int k = 0; k < MeshKindCount; ++k) {
      std::vector<std::pair<uint32_t, uint32_t>> ranges;
      for (const auto &p : protos[k]) ranges.push_back({p.firstIndex, p.indexCount});
      bounds[k] = foliage_indirect::boundsOf(mb.verts, mb.inds, ranges);
      if (isTurf(MeshKind(k)))
        turfPoints[k] = foliage_indirect::turfSamples(mb.verts, mb.inds, slices[k].firstIndex,
                                                      slices[k].indexCount);
    }
    indirect.init("riparian-foliage-cull.glsl", protos, lods);
    if (std::getenv("OUTCROP_FOLIAGE_INDIRECT_STATS"))
      for (int k = 0; k < MeshKindCount; ++k)
        std::fprintf(stderr, "riparian kind %d lods %zu tris lod0 %u last %u\n", k, protos[k].size(),
                     protos[k][0].indexCount / 3, protos[k].back().indexCount / 3);
  }

  void uploadInstances() {
    size_t n = 0;
    Axis origin{0, 0, 0};
    for (const auto &v : byKind)
      for (const auto &ci : v) {
        origin = origin + ci.foot;
        ++n;
      }
    if (n) origin = origin * (1. / double(n));
    std::vector<GpuInstance> gpu;
    std::vector<foliage_indirect::CullRecord> records;
    std::vector<foliage_indirect::TurfCanopy::Splat> splats;
    gpu.reserve(n);
    records.reserve(n);
    maxReach = 0.f;
    for (int k = 0; k < MeshKindCount; ++k)
      for (const auto &ci : byKind[k]) {
        V3 local = (ci.foot - origin).render();
        gpu.push_back({local, ci.scale, ci.right, ci.phase, ci.up, ci.wetLine, ci.back, ci.damp,
                       ci.shadeBias, ci.coastFlag, 0.f, 0.f});
        records.push_back(foliage_indirect::makeRecord(local, ci.right, ci.up, ci.back, ci.scale,
                                                       ci.reach, uint32_t(k), bounds[k]));
        maxReach = std::max(maxReach, ci.reach + bounds[k].r * ci.scale);
        if (!turfPoints[k].empty())
          splats.push_back({ci.foot, ci.right, ci.up, ci.back, ci.scale, &turfPoints[k]});
      }
    indirect.upload(origin, gpu.data(), sizeof(GpuInstance), records);
    turf.bake(splats);
    if (std::getenv("OUTCROP_FOLIAGE_INDIRECT_STATS"))
      for (int k = 0; k < MeshKindCount; ++k)
        std::fprintf(stderr, "riparian kind %d resident %zu\n", k, byKind[k].size());
  }

  // Canyon cliffs never cast; far cascades keep only trees and big rock.
  static uint32_t casterMask(int cascade, bool overhead) {
    uint32_t mask = 0;
    for (int k = 0; k < MeshKindCount; ++k) {
      if (k == CanyonBasaltCliff || k == CanyonBasaltCliffB) continue;
      if (!overhead) {
        if (cascade >= 1 &&
            !(k <= PalmateSapling || k == BasaltShelfSlabA || k == BasaltShelfSlabB ||
              k == BasaltSteppedLedge || k == AngularCoastBoulder))
          continue;
        if (cascade == 0 && (k == MarshNodulePatch || k == RiverSandBank || k == SubmergedKelp ||
                             k == BarnacleCrustPatch || k == MusselBedCluster))
          continue;
      }
      mask |= 1u << k;
    }
    return mask;
  }

  void ensureInit() {
    if (initialized) return;
    initialized = true;
    textures.init();
    sceneProg = buildProgram("riparian-foliage.glsl", vertexSource, fragmentSource);
    casterProg = buildProgram("riparian-caster.glsl", casterVertexSource, casterFragmentSource);
    poolProg = buildProgram("riparian-poolwater.glsl", poolWaterVertexSource, poolWaterFragmentSource);
    buildAllMeshes();
  }

  static double metresTo(Axis eye, Axis root) {
    Axis d = normalized(eye) - root;
    return std::sqrt(inner(d, d)) * radius;
  }

  static double findWaterline(const Chart &c, const Ground &ground, const Ground &water,
                              double z, double from, double to, double fallback, float rise) {
    for (double x = from; x <= to; x += 0.25) {
      Axis d = c.at(x, z);
      if (ground(d) - water(d) >= rise) return x;
    }
    return fallback;
  }

  void addAtGround(const Chart &c, const Ground &ground, const Ground &water,
                   MeshKind kind, double x, double z, float scale, float yaw,
                   float follow, float bury, float damp, float coastFlag,
                   float reach, uint32_t seed, float shadeBias = 1.f) {
    Axis d = c.at(x, z);
    float h0 = ground(d);
    float w0 = water(d);
    Axis ex = normalized(c.right - d * inner(c.right, d));
    Axis ez = wedge(d, ex);
    float span = 0.6f;
    float hx = (ground(normalized(d + ex * (span / radius))) -
                ground(normalized(d - ex * (span / radius)))) / (2.f * span);
    float hz = (ground(normalized(d + ez * (span / radius))) -
                ground(normalized(d - ez * (span / radius)))) / (2.f * span);
    V3 rad = d.render();
    V3 nrm = unit(rad - ex.render() * hx - ez.render() * hz);
    V3 up = unit(rad * (1.f - follow) + nrm * follow);
    V3 fwd = ex.render() * std::sin(yaw) + ez.render() * std::cos(yaw);
    V3 back = unit(fwd - up * dot(up, fwd));
    V3 right = unit(cross(up, back));
    double alt = double(h0) - double(bury);
    Axis foot = d * (radius + alt);
    float wetLine = w0 - float(alt) + (coastFlag > 0.5f ? 0.55f : 0.18f);
    byKind[kind].push_back({kind, foot, right, up, back, scale, hash01(seed),
                            wetLine, damp, shadeBias, coastFlag, reach});
  }

  void addAtSurface(const Chart &c, const Ground &ground, const Ground &water,
                    MeshKind kind, double x, double z, double surfOffset,
                    float scale, float yaw, float damp, float coastFlag,
                    float reach, uint32_t seed, float shadeBias = 1.f) {
    Axis d = c.at(x, z);
    float h0 = ground(d), w0 = water(d);
    double alt = double(std::max(h0, w0)) + surfOffset;
    V3 up = d.render();
    V3 fwd = c.right.render() * std::sin(yaw) + c.ahead.render() * std::cos(yaw);
    V3 back = unit(fwd - up * dot(up, fwd));
    V3 right = unit(cross(up, back));
    Axis foot = d * (radius + alt);
    float wetLine = w0 - float(alt) + (coastFlag > 0.5f ? 0.65f : 0.25f);
    byKind[kind].push_back({kind, foot, right, up, back, scale, hash01(seed),
                            wetLine, damp, shadeBias, coastFlag, reach});
  }

  void populateEstuary(const Chart &c, const Ground &ground, const Ground &water) {
    poolIndexCount = 0;

    // 0. WARM WET CURVING ALLUVIAL RIVERBANK SPIT strictly on the RIGHT bank
    //    sweeping from bottom-center up to the hero mangrove's stilt roots!
    addAtSurface(c, ground, water, RiverSandBank, 0.0, 4.35, -0.02, 1.0f, 0.0f, 0.48f, 0.f, 160.f, 99u, 0.96f);

    // 1. HERO REAL-FOLIAGE STILT-ROOT MANGROVES (Right Bank — ZERO clay blobs!)
    //    Centerpiece mangrove with unmistakably exposed arching wading stilt roots & clear snow-peak visibility!
    addAtSurface(c, ground, water, MangroveHeroA, 7.2, 17.6, 0.08, 1.06f, 0.14f, 0.30f, 0.f, 420.f, 101u, 1.32f);
    //    Fresh jade palmate umbrella sapling tucked cleanly to the RIGHT of the hero wading roots!
    addAtSurface(c, ground, water, PalmateSapling, 9.6, 15.8, 0.10, 1.38f, 0.42f, 0.20f, 0.f, 220.f, 102u, 1.38f);
    //    Secondary shoreline real-foliage mangroves receding along the right bank!
    addAtSurface(c, ground, water, MangroveSmall, 16.0, 23.2, 0.08, 1.02f, 2.25f, 0.28f, 0.f, 420.f, 103u, 1.06f);
    addAtSurface(c, ground, water, MangroveHeroB, 25.5, 38.0, 0.05, 1.06f, 1.45f, 0.28f, 0.f, 450.f, 104u, 0.98f);
    addAtSurface(c, ground, water, MangroveHeroB, 38.0, 68.0, 0.05, 1.16f, 3.10f, 0.25f, 0.f, 520.f, 105u, 0.95f);
    addAtSurface(c, ground, water, MangroveSmall, 54.0, 112.0, 0.08, 1.24f, 0.80f, 0.25f, 0.f, 580.f, 106u, 0.95f);

    struct TreeSpot { double x, z; float sc, yaw; };
    // 2. DENSE 3D MARSH SEDGES & RIVER REEDS (framing the warm wet sandy bank strip!)
    constexpr TreeSpot foreSedges[] = {
        {-1.85,  4.9, 0.92f, 2.1f}, {-1.15,  4.7, 1.02f, 0.4f}, {-0.35,  4.6, 1.06f, 1.8f},
        { 0.35,  4.8, 0.96f, 3.2f}, { 1.05,  5.0, 0.86f, 4.4f}, { 3.15,  6.0, 0.98f, 0.9f},
        { 4.15,  7.4, 1.06f, 4.1f}, { 5.20,  9.4, 1.12f, 1.4f}, { 6.60, 11.0, 1.14f, 5.2f},
        { 8.20, 12.8, 1.12f, 2.7f}, {10.00, 14.4, 1.18f, 0.6f}, {11.80, 15.8, 1.20f, 3.5f},
        {13.40, 18.0, 1.26f, 1.9f}, {15.20, 20.2, 1.28f, 4.7f}, {13.20, 13.4, 1.22f, 2.2f},
        {11.20, 10.4, 1.14f, 5.6f}, { 8.60,  5.8, 1.02f, 1.1f}, {10.40,  7.0, 1.08f, 3.9f},
        { 7.20,  8.6, 1.06f, 2.3f}, { 9.50, 11.5, 1.12f, 0.8f},
        // Tufts crowding the wet margin in front of the lens and along the bank lip.
        {-2.60,  6.3, 1.10f, 4.9f}, {-0.80,  5.7, 1.18f, 2.6f}, { 0.10,  6.4, 1.04f, 0.3f},
        { 0.75,  7.6, 1.12f, 3.7f}, { 2.60,  7.0, 1.16f, 1.3f},
    };
    int si = 0;
    for (const auto &fs : foreSedges) {
      addAtGround(c, ground, water, (si % 3 == 0) ? RiparianReedClump : RiparianSedgeClump,
                  fs.x, fs.z, fs.sc, fs.yaw, 0.35f, 0.06f, 0.25f, 0.f, 180.f, 300u + uint32_t(si), 1.08f);
      ++si;
    }

    // 3. FOREGROUND WATER-WORN MOSSY BASALT CRAB BOULDER + DELICATE TURQUOISE PEBBLES + SUBMERGED COBBLES!
    addAtSurface(c, ground, water, AngularRiverStone, 1.45, 5.85, 0.14, 1.02f, 0.62f, 0.52f, 0.f, 120.f, 601u, 1.05f);
    addAtSurface(c, ground, water, MarshNodulePatch,  2.12, 5.25, 0.32, 1.22f, 0.8f, 0.26f, 0.f, 90.f, 602u, 1.38f);
    addAtSurface(c, ground, water, MarshNodulePatch,  2.65, 5.55, 0.34, 1.15f, 2.4f, 0.26f, 0.f, 90.f, 603u, 1.36f);

    // Cobbles and a scatter of smaller pebbles on the bed of the clear shallow margin.
    for (int i = 0; i < 150; ++i) {
      uint32_t s = 650u + uint32_t(i) * 17u;
      bool cobble = i < 32;
      double sx = -5.8 + hash01(s) * (cobble ? 9.8 : 11.5);
      double sz = 5.0 + hash01(s + 1u) * (cobble ? 16.5 : 13.0);
      Axis d = c.at(sx, sz);
      float depth = water(d) - ground(d);
      if (depth > 0.08f && depth < (cobble ? 1.35f : 1.0f)) {
        float size = cobble ? 0.34f + 0.42f * hash01(s + 2u) : 0.11f + 0.17f * hash01(s + 2u);
        addAtGround(c, ground, water, AngularRiverStone, sx, sz, size, hash01(s + 3u) * 6.28f,
                    0.65f, cobble ? 0.16f : 0.05f, 0.80f, 0.f, 120.f, s + 4u, cobble ? 0.96f : 1.30f);
      }
    }

    // 4. The gorge walls, with what grows on their banks and benches.
    for (size_t wi = 0; wi < shore::gorgeWalls().size(); ++wi) {
      const shore::GorgeWall &w = shore::gorgeWalls()[wi];
      uint32_t seed = 800u + uint32_t(wi) * 97u, meshSeed = cliffSeeds[w.variant];
      Axis d = c.at(w.x, w.z);
      double stage = double(water(d));
      V3 up = d.render();
      V3 fwd = c.right.render() * std::sin(w.yaw) + c.ahead.render() * std::cos(w.yaw);
      V3 back = unit(fwd - up * dot(up, fwd));
      byKind[w.variant ? CanyonBasaltCliffB : CanyonBasaltCliff].push_back(
          {CanyonBasaltCliff, d * (radius + stage), unit(cross(up, back)), up, back, w.scale,
           hash01(seed), 0.f, .25f, .96f, 0.f, 2400.f});
      // Plant a mesh at an unscaled position on this wall.
      auto plant = [&](MeshKind kind, V3 local, float scale, float yaw, float reach,
                       uint32_t s, float shadeBias) {
        auto [px, pz] = w.chartAt(local.x, local.z);
        Axis pd = c.at(px, pz);
        V3 pu = pd.render();
        V3 pf = c.right.render() * std::sin(yaw) + c.ahead.render() * std::cos(yaw);
        V3 pb = unit(pf - pu * dot(pu, pf));
        double alt = stage + double(local.y) * double(w.scale);
        byKind[kind].push_back({kind, pd * (radius + alt), unit(cross(pu, pb)), pu, pb, scale,
                                hash01(s), float(stage - alt) + .18f, .25f, shadeBias, 0.f, reach});
      };
      if (w.z > 1100.) continue; // the far backdrop walls stand bare in the mist
      bool nearWall = w.z < 420.;
      // Gnarled bank trees and a sedge fringe where the apron meets the river.
      int trees = nearWall ? 9 : 5;
      for (int i = 0; i < trees; ++i) {
        uint32_t s = seed + 10u + uint32_t(i) * 7u;
        float along = (hash01(s) - .5f) * cliffSpan * .80f, out = 7.f + 11.f * hash01(s + 1u);
        float u = along / cliffSpan + .5f;
        float h = shore::gorgeApronHeight(out) * cliffRim(meshSeed, u).env;
        plant(hash01(s + 2u) < .3f ? MangroveHeroB : MangroveSmall, {along, h - .12f, out},
              .78f + .50f * hash01(s + 3u), 6.28f * hash01(s + 4u), 900.f, s + 5u, .95f);
      }
      int fringe = nearWall ? 46 : 20;
      for (int i = 0; i < fringe; ++i) {
        uint32_t s = seed + 200u + uint32_t(i) * 5u;
        float along = (float(i) + hash01(s)) / float(fringe) * cliffSpan * .88f - cliffSpan * .44f;
        float out = 16.5f + 4.6f * hash01(s + 1u);
        float h = shore::gorgeApronHeight(out) * cliffRim(meshSeed, along / cliffSpan + .5f).env;
        plant(i % 3 ? RiparianReedClump : RiparianSedgeClump, {along, std::max(h, -.25f) - .05f, out},
              1.5f + .9f * hash01(s + 2u), 6.28f * hash01(s + 3u), nearWall ? 520.f : 380.f, s + 4u, 1.f);
      }
      // Wind-bent shrubs along the mossy bench and its lip.
      int shrubs = nearWall ? 12 : 6;
      for (int i = 0; i < shrubs; ++i) {
        uint32_t s = seed + 500u + uint32_t(i) * 11u;
        float u = .10f + .80f * (float(i) + hash01(s)) / float(shrubs);
        V3 seat = cliffBenchPoint(meshSeed, u, .15f + .65f * hash01(s + 1u));
        plant(i % 4 == 0 ? PalmateSapling : MangroveSmall, {seat.x, seat.y - .25f, seat.z},
              i % 4 == 0 ? 1.9f + .8f * hash01(s + 2u) : .62f + .42f * hash01(s + 2u),
              6.28f * hash01(s + 3u), 1100.f, s + 4u, 1.f);
      }
    }
  }

  struct PoolMeshSpec {
    Axis centerDir{};
    Axis rightAxis{};
    Axis backAxis{};
    double alt = 0.;
    double rx = 1.92;
    double rz = 1.50;
  };
  std::vector<PoolMeshSpec> pendingPools;

  // The last planting of a surveyed stand. A stand's chart is fixed and it
  // reads only the ground and the water stage, so planting it again gives the
  // same instances until one of those changes. Planting the strand takes about
  // 70 ms; each 48 m streaming step would otherwise repeat it.
  struct Planting {
    int stand = -1;
    uint64_t groundRevision = 0;
    float stage = 0.f;
    std::array<std::vector<CpuInstance>, MeshKindCount> byKind{};
    std::vector<PoolMeshSpec> pools;
    bool holds(int want, uint64_t revision, float level) const {
      return stand == want && groundRevision == revision &&
             std::abs(stage - level) <= stageTolerance;
    }
  };
  // The tide may move the waterline this far before a stand is planted again.
  static constexpr float stageTolerance = .02f;
  Planting planted;
  uint64_t plantings = 0;

  void uploadTidepoolWaterMeshes() {
    if (pendingPools.empty()) {
      poolIndexCount = 0;
      return;
    }
    const auto &first = pendingPools.front();
    poolOriginD = first.centerDir * (double(radius) + first.alt);
    poolEast = first.rightAxis.render();
    poolNorth = first.backAxis.render();

    std::vector<PoolWaterVertex> verts;
    std::vector<uint32_t> inds;
    verts.reserve(pendingPools.size() * 220);
    inds.reserve(pendingPools.size() * 1200);

    for (const auto &pool : pendingPools) {
      constexpr int rings = 6, segs = 36;
      uint32_t base = uint32_t(verts.size());
      Axis dc = pool.centerDir;
      V3 cPos = (dc * (double(radius) + pool.alt) - poolOriginD).render();
      verts.push_back({cPos, dc.render(), {1.0f, 0.f, 0.f}});
      for (int r = 1; r <= rings; ++r) {
        float rf = float(r) / float(rings);
        for (int s = 0; s < segs; ++s) {
          float ang = (float(s) / float(segs)) * 6.2831853f;
          // Match exact organic angular basin contour of buildBasaltShelfSlab!
          float localAng = std::atan2(std::sin(ang), -std::cos(ang));
          float wobble = 1.f + 0.14f * std::sin(localAng * 3.f + 0.6f) +
                         0.09f * std::cos(localAng * 5.f - 1.1f);
          double lx = std::cos(ang) * pool.rx * double(rf * wobble);
          double lz = std::sin(ang) * pool.rz * double(rf * wobble);
          Axis dp = normalized(dc + (pool.rightAxis * lx + pool.backAxis * lz) *
                                        (1. / double(radius)));
          V3 pos = (dp * (double(radius) + pool.alt) - poolOriginD).render();
          float edgeFade = 1.f - ease(0.76f, 1.0f, rf);
          verts.push_back({pos, dp.render(), {edgeFade, float(lx), float(lz)}});
        }
      }
      for (int s = 0; s < segs; ++s) {
        uint32_t sNext = uint32_t((s + 1) % segs);
        inds.insert(inds.end(), {base, base + 1u + uint32_t(s), base + 1u + sNext});
      }
      for (int r = 1; r < rings; ++r) {
        uint32_t row0 = base + 1u + uint32_t((r - 1) * segs);
        uint32_t row1 = base + 1u + uint32_t(r * segs);
        for (int s = 0; s < segs; ++s) {
          uint32_t sn = uint32_t((s + 1) % segs);
          inds.insert(inds.end(), {row0 + uint32_t(s), row1 + uint32_t(s), row1 + sn,
                                   row0 + uint32_t(s), row1 + sn, row0 + sn});
        }
      }
    }

    poolIndexCount = uint32_t(inds.size());
    glNamedBufferData(poolVbo, GLsizeiptr(verts.size() * sizeof(PoolWaterVertex)), verts.data(), GL_STATIC_DRAW);
    glNamedBufferData(poolEbo, GLsizeiptr(inds.size() * sizeof(uint32_t)), inds.data(), GL_STATIC_DRAW);
  }

  void buildTidepoolWaterMesh(const Chart &c, const Ground &ground, const Ground &water,
                              double p1x, double p1z, double p1Rx, double p1Rz, double p1Alt,
                              double p2x, double p2z, double p2Rx, double p2Rz, double p2Alt) {
    (void)ground;
    (void)water;
    auto pushHero = [&](double cx, double cz, double rx, double rz, double alt) {
      Axis dc = c.at(cx, cz);
      Axis rightA = normalized(c.right - dc * inner(c.right, dc));
      Axis backA = wedge(dc, rightA);
      pendingPools.push_back({dc, rightA, backA, alt, rx, rz});
    };
    pushHero(p1x, p1z, p1Rx, p1Rz, p1Alt);
    pushHero(p2x, p2z, p2Rx, p2Rz, p2Alt);
  }

  void populateStrand(const Chart &c, const Ground &ground, const Ground &water) {
    constexpr float swash = 0.24f;
    auto wl = [&](double z) { return findWaterline(c, ground, water, z, -10.0, 22.0, 4.0, swash); };

    // Anchor coordinates for the PRIMARY FOREGROUND GLASSY TIDEPOOL (broad low-profile
    // stratified charcoal-basalt shoreline bedrock platform — ZERO floating brown tubs!)
    double wl1 = wl(5.8);
    double p1x = wl1 - 1.65, p1z = 5.80;
    Axis d1 = c.at(p1x, p1z);
    double p1Surf = double(std::max(water(d1) + swash, ground(d1)));
    double p1WaterAlt = p1Surf + 0.34;
    double p1FloorAlt = p1WaterAlt - 0.25;

    double wl2 = wl(10.8);
    double p2x = wl2 - 0.25, p2z = 10.80;
    Axis d2 = c.at(p2x, p2z);
    double p2Surf = double(std::max(water(d2) + swash, ground(d2)));
    double p2WaterAlt = p2Surf + 0.38;
    double p2FloorAlt = p2WaterAlt - 0.23;

    // Water surfaces match the EXACT open interior cavities of our unified BasaltShelfSlabA basins!
    buildTidepoolWaterMesh(c, ground, water, p1x, p1z, 2.08, 1.62, p1WaterAlt,
                           p2x, p2z, 1.88, 1.48, p2WaterAlt);

    auto putAtAlt = [&](MeshKind kind, double x, double z, double alt,
                        float sc, float yaw, float damp, uint32_t seed, float sb = 1.f) {
      Axis d = c.at(x, z);
      V3 up = d.render();
      V3 fwd = c.right.render() * std::sin(yaw) + c.ahead.render() * std::cos(yaw);
      V3 back = unit(fwd - up * dot(up, fwd));
      V3 right = unit(cross(up, back));
      float wetLine = float(p1WaterAlt - alt) + 0.32f;
      byKind[kind].push_back({kind, d * (radius + alt), right, up, back,
                              sc, hash01(seed), wetLine, damp, sb, 1.f, 180.f});
    };

    // 1. CONTINUOUS SHARP ANGULAR FRACTURED DARK-SLATE BASALT TIDEPOOL TERRACE!
    putAtAlt(BasaltShelfSlabA, p1x, p1z, p1WaterAlt, 1.04f, 0.02f, 0.85f, 2001u, 1.02f);
    putAtAlt(BasaltShelfSlabA, p2x, p2z, p2WaterAlt, 0.94f, 0.14f, 0.82f, 2002u, 1.02f);

    // Broad flat stepped dark-basalt shoulder slabs seamlessly bridging the terrace onto the right shore!
    putAtAlt(BasaltSteppedLedge, p1x + 2.85, p1z + 1.15, p1WaterAlt + 0.06, 1.25f, 0.35f, 0.52f, 2020u, 1.04f);
    putAtAlt(BasaltShelfSlabB,   p1x + 3.25, p1z - 1.10, p1WaterAlt + 0.02, 1.20f, 1.85f, 0.58f, 2021u, 1.02f);
    putAtAlt(BasaltSteppedLedge, wl(14.8) - 0.35, 14.8, p2WaterAlt - 0.22, 1.35f, 1.10f, 0.62f, 2023u, 0.98f);
    putAtAlt(BasaltShelfSlabB,   wl(16.0) + 1.85, 16.0, p2WaterAlt - 0.14, 1.40f, 3.60f, 0.50f, 2024u, 1.00f);

    // Close-up foreground angular basalt rock & tidepool life right in front of coast-swash-close (z = 2.0..3.1 m)!
    double wlC = wl(2.4);
    double cSurf = double(std::max(water(c.at(wlC, 2.4)) + swash, ground(c.at(wlC, 2.4))));
    putAtAlt(BasaltShelfSlabB,   wlC + 0.45, 2.55, cSurf - 0.04, 0.88f, 0.72f, 0.82f, 2030u, 0.96f);
    putAtAlt(AnemoneCrimson,     wlC + 0.15, 2.25, cSurf + 0.12, 1.25f, 0.4f,  0.95f, 2031u, 1.18f);
    putAtAlt(AnemoneTeal,        wlC + 0.65, 2.35, cSurf + 0.14, 1.30f, 2.1f,  0.95f, 2032u, 1.18f);
    putAtAlt(BarnacleCrustPatch, wlC + 0.55, 2.75, cSurf + 0.20, 0.95f, 0.4f,  0.40f, 2033u, 1.12f);

    // 2. SUBMERGED 3D RADIATING BURGUNDY & SEAFOAM-SAGE ANEMONES + HYPER-GLOSSY WET DOMES!
    //    Anemones sit cleanly 5-10 cm UNDER p1WaterAlt so the reflective water film glides
    //    over them; glossy closed domes kiss the meniscus to catch bright sky specular ovals!
    struct PoolItem { MeshKind kind; double dx, dz; float sc, yaw, lift; };
    constexpr PoolItem poolLife[] = {
        {AnemoneCrimson, -0.58, -0.55, 1.85f, 0.4f, 0.00f},
        {AnemoneCrimson, -0.34,  0.26, 1.72f, 2.1f, 0.00f},
        {AnemoneTeal,     0.38, -0.46, 1.92f, 1.2f, 0.00f},
        {AnemoneTeal,     0.44,  0.46, 1.68f, 3.8f, 0.00f},
        {AnemoneTeal,     0.96,  0.08, 1.48f, 5.1f, 0.01f},
        {AnemoneCrimson,  0.86, -0.28, 1.42f, 2.8f, 0.01f},
        // Hyper-glossy wet olive-bronze closed anemone domes seated cleanly in the pool
        // catching crisp bright sky specular ovals (no grey cutout halo!).
        {GlossyPoolDome, -0.82, -0.04, 2.05f, 0.5f, 0.105f},
        {GlossyPoolDome,  0.08,  0.00, 2.15f, 1.9f, 0.105f},
        {GlossyPoolDome,  0.26,  0.76, 1.85f, 3.4f, 0.112f},
        {GlossyPoolDome,  0.92,  0.54, 1.75f, 4.7f, 0.112f},
        {GlossyPoolDome, -0.40,  0.66, 1.68f, 2.2f, 0.105f},
        // Smooth water-worn dark basalt pebbles paving the pool floor between anemones
        {AngularRiverStone, -0.10, -0.32, 0.36f, 0.9f, -0.03f},
        {AngularRiverStone, -0.24,  0.60, 0.34f, 2.4f, -0.03f},
        {AngularRiverStone,  0.56,  0.22, 0.32f, 4.1f, -0.03f},
        {AngularRiverStone, -0.56,  0.48, 0.30f, 1.6f, -0.03f},
    };
    int pi = 0;
    for (const auto &it : poolLife)
      putAtAlt(it.kind, p1x + it.dx, p1z + it.dz, p1FloorAlt + double(it.lift),
               it.sc, it.yaw, 0.95f, 2200u + uint32_t(pi++), 1.18f);

    // Secondary tidepool anemones (submerged cleanly under p2WaterAlt)
    putAtAlt(AnemoneCrimson, p2x - 0.30, p2z - 0.12, p2FloorAlt + 0.00, 1.68f, 0.8f, 0.92f, 2301u, 1.12f);
    putAtAlt(AnemoneTeal,    p2x + 0.40, p2z + 0.18, p2FloorAlt + 0.00, 1.75f, 2.7f, 0.92f, 2302u, 1.12f);

    // 3. DRAPED GLOSSY GOLDEN-AMBER WET BULL-KELP RIBBONS OVER THE SHARP BASALT RIMS!
    //    Positioned cleanly on the left & upper-right rims so the glowing anemones stay 100% visible!
    putAtAlt(DrapedKelpRibbon, p1x - 1.95, p1z - 0.55, p1WaterAlt + 0.03, 1.75f, 2.95f, 0.88f, 2401u, 1.18f);
    putAtAlt(DrapedKelpRibbon, p1x - 2.05, p1z + 0.30, p1WaterAlt + 0.03, 1.65f, 3.35f, 0.88f, 2402u, 1.14f);
    putAtAlt(DrapedKelpRibbon, p1x + 1.55, p1z + 1.38, p1WaterAlt + 0.05, 1.65f, 1.95f, 0.84f, 2403u, 1.18f);
    putAtAlt(DrapedKelpRibbon, p1x + 2.25, p1z + 1.42, p1WaterAlt + 0.07, 1.72f, 1.40f, 0.80f, 2404u, 1.16f);
    // Ribbons hanging off the seaward lip of the ledge into the surf.
    putAtAlt(DrapedKelpRibbon, p1x - 2.70, p1z - 1.25, p1WaterAlt - 0.02, 1.95f, 3.30f, 0.90f, 2405u, 1.16f);
    putAtAlt(DrapedKelpRibbon, p1x - 2.80, p1z + 0.95, p1WaterAlt - 0.03, 1.85f, 2.70f, 0.90f, 2406u, 1.16f);
    putAtAlt(DrapedKelpRibbon, p2x - 1.55, p2z - 0.40, p2WaterAlt - 0.04, 1.80f, 3.05f, 0.90f, 2407u, 1.14f);

    // 4. CLUSTERED WARM-CREAM BARNACLE COLONIES SEATED TIGHTLY ON THE BASALT RIM CRESTS
    //    (tucked cleanly back from the vertical pool drop so dark glossy basalt shows around them).
    putAtAlt(BarnacleCrustPatch, p1x - 0.62, p1z + 2.00, p1WaterAlt + 0.04, 1.94f, 0.16f, 0.24f, 2501u, 1.34f);
    putAtAlt(BarnacleCrustPatch, p1x + 0.68, p1z + 2.04, p1WaterAlt + 0.05, 1.92f, 0.34f, 0.24f, 2502u, 1.34f);
    putAtAlt(BarnacleCrustPatch, p1x + 1.65, p1z + 1.82, p1WaterAlt + 0.06, 1.60f, 0.58f, 0.24f, 2511u, 1.28f);
    putAtAlt(BarnacleCrustPatch, p2x + 1.05, p2z + 1.54, p2WaterAlt + 0.10, 1.52f, 0.15f, 0.26f, 2503u, 1.26f);
    putAtAlt(BarnacleCrustPatch, p1x + 2.30, p1z - 0.52, p1WaterAlt + 0.11, 1.50f, 1.25f, 0.26f, 2504u, 1.26f);
    putAtAlt(BarnacleCrustPatch, p1x + 2.75, p1z + 0.65, p1WaterAlt + 0.12, 1.56f, 0.85f, 0.26f, 2505u, 1.26f);
    putAtAlt(BarnacleCrustPatch, p1x + 3.05, p1z + 1.52, p1WaterAlt + 0.12, 1.50f, 0.42f, 0.26f, 2512u, 1.26f);
    // Clustered cream colonies along the seaward rim and the back rim of the second pool.
    putAtAlt(BarnacleCrustPatch, p1x - 1.92, p1z + 1.05, p1WaterAlt + 0.04, 1.44f, 1.52f, 0.26f, 2506u, 1.24f);
    putAtAlt(BarnacleCrustPatch, p2x - 0.22, p2z + 1.48, p2WaterAlt + 0.09, 1.56f, 0.05f, 0.26f, 2508u, 1.26f);
    putAtAlt(BarnacleCrustPatch, p2x - 1.52, p2z + 0.35, p2WaterAlt + 0.04, 1.40f, 1.45f, 0.26f, 2509u, 1.24f);

    // 5. DENSE TIGHTLY PACKED GLOSSY MIDNIGHT-BLUE-BLACK MUSSEL BEDS ON LOWER-RIGHT BASALT!
    putAtAlt(MusselBedCluster, p1x + 1.62, p1z - 1.50, p1WaterAlt + 0.09, 1.78f, 0.40f, 0.72f, 2601u, 1.40f);
    putAtAlt(MusselBedCluster, p1x + 2.25, p1z - 1.15, p1WaterAlt + 0.11, 1.84f, 1.85f, 0.68f, 2602u, 1.40f);
    putAtAlt(MusselBedCluster, p1x + 2.40, p1z - 0.38, p1WaterAlt + 0.12, 1.68f, 3.10f, 0.65f, 2603u, 1.36f);
    putAtAlt(MusselBedCluster, p1x + 1.95, p1z - 0.82, p1WaterAlt + 0.10, 1.68f, 2.45f, 0.70f, 2604u, 1.40f);
    // Mussels crowd the wet seaward foot of the ledge below the barnacle band.
    putAtAlt(MusselBedCluster, p1x - 2.05, p1z + 1.30, p1WaterAlt + 0.02, 1.55f, 1.20f, 0.75f, 2605u, 1.40f);
    putAtAlt(MusselBedCluster, p2x - 1.10, p2z + 0.95, p2WaterAlt + 0.02, 1.60f, 0.70f, 0.75f, 2606u, 1.38f);

    // 6. SUBMERGED DARK EMERALD SEAGRASS/KELP strictly BELOW the water surface (>1.45m deep)!
    //    Tall beds stand in the trough off the shelf so their fronds reach toward the surface.
    for (int i = 0; i < 150; ++i) {
      uint32_t s = 2650u + uint32_t(i) * 19u;
      double kz = 3.4 + hash01(s) * 15.5;
      double kx = wl(kz) - 2.6 - hash01(s + 1u) * 11.5;
      Axis dk = c.at(kx, kz);
      float depth = water(dk) - ground(dk);
      // Tips stay well under the troughs of the swell.
      if (depth > 1.2f) {
        float reach = std::clamp(depth * 0.44f, 0.50f, 1.9f);
        addAtGround(c, ground, water, SubmergedKelp, kx, kz,
                    reach * (0.80f + 0.34f * hash01(s + 2u)), hash01(s + 3u) * 6.28f,
                    0.25f, 0.20f, 0.95f, 1.f, 90.f, s + 4u, 1.15f);
      }
    }

    // 7. CRAGGY ANGULAR DARK BASALT BOULDERS AT THE ROCKY BEACH TOE & SUNLIT OLIVE-GOLD
    //    COASTAL TUSSOCK GRASS STEPPING UP THE LOWER-TO-MID RIGHT-HAND HEADLAND!
    //    (Keep 3D boulders strictly on the lower beach toe hAbove < 14 m so no floating
    //    blue-grey rock blobs ever stick onto the distant upper cliff face!)
    for (int i = 0; i < 72; ++i) {
      uint32_t s = 2700u + uint32_t(i) * 29u;
      double tz = 18.0 + hash01(s + 9u) * 92.0;
      double u = hash01(s);
      double tx = wl(tz) + 2.2 + (0.35 * u + 0.65 * u * u) * 32.0;
      Axis dt = c.at(tx, tz);
      float hAbove = ground(dt) - water(dt);
      if (hAbove > 0.35f && hAbove < 14.0f) {
        float sc = 0.72f + 1.05f * hash01(s + 1u);
        addAtGround(c, ground, water, AngularCoastBoulder, tx, tz,
                    sc, hash01(s + 2u) * 6.28f,
                    0.45f, 0.32f, 0.55f, 1.f, 340.f, s + 3u, 0.85f);
      }
    }
    // Dense near-right rocky cliff tussocks rising clearly across the lower & mid right headland!
    for (int i = 0; i < 230; ++i) {
      uint32_t s = 2820u + uint32_t(i) * 31u;
      double tz = 14.0 + hash01(s + 7u) * 82.0;
      double u = hash01(s);
      double tx = wl(tz) + 4.0 + (0.20 * u + 0.80 * u * u) * 62.0;
      Axis dt = c.at(tx, tz);
      float hAbove = ground(dt) - water(dt);
      if (hAbove > 1.20f && hAbove < 64.0f) {
        float distSc = 2.45f + 0.042f * float(tz);
        addAtGround(c, ground, water, CoastalTussock, tx, tz,
                    distSc * (0.75f + 0.55f * hash01(s + 1u)), hash01(s + 2u) * 6.28f,
                    0.45f, 0.16f, 0.12f, 1.f, 480.f, s + 3u, 1.56f);
      }
    }
    // Mid-right steep headland sunlit olive-gold grass tussocks perched in clustered
    // natural pockets across the lower-to-mid slope (hAbove < 82 m), interleaved with
    // dark stratified volcanic basalt cliff rock!
    for (int i = 0; i < 320; ++i) {
      uint32_t s = 2900u + uint32_t(i) * 23u;
      // Group into organic shelf clusters so dark basalt ledges stay visible between grass pockets.
      int cl = i % 18;
      double clTz = 46.0 + hash01(3400u + uint32_t(cl) * 53u) * 235.0;
      double clU  = hash01(3400u + uint32_t(cl) * 79u);
      double tz = clTz + (hash01(s + 7u) - 0.5) * 34.0;
      double u  = std::clamp(clU + (hash01(s) - 0.5) * 0.22, 0.0, 1.0);
      double tx = 18.0 + tz * (0.28 + 0.58 * u);
      Axis dt = c.at(tx, tz);
      float hAbove = ground(dt) - water(dt);
      if (hAbove > 2.0f && hAbove < 82.0f) {
        float distSc = 2.15f + 0.023f * float(tz);
        addAtGround(c, ground, water, CoastalTussock, tx, tz,
                    distSc * (0.72f + 0.54f * hash01(s + 1u)), hash01(s + 2u) * 6.28f,
                    0.45f, 0.22f, 0.10f, 1.f, 560.f, s + 3u, 1.62f);
      }
    }
  }

  void populateGlobal(const Geography &land, Axis eye, const Ground &ground,
                      const Ground &water, const Ground &meanWater) {
    auto region = riparian_scatter::collectRegion(land, eye, ground, meanWater);
    for (const auto &p : region.placements) {
      if (riparian_scatter::isShorePropKind(p.kind))
        continue;
      MeshKind mk = RiparianSedgeClump;
      switch (p.kind) {
      case riparian_scatter::PlacementKind::MangroveHeroA: mk = MangroveHeroA; break;
      case riparian_scatter::PlacementKind::MangroveHeroB: mk = MangroveHeroB; break;
      case riparian_scatter::PlacementKind::MangroveSmall: mk = MangroveSmall; break;
      case riparian_scatter::PlacementKind::PalmateSapling: mk = PalmateSapling; break;
      case riparian_scatter::PlacementKind::RiparianSedgeClump: mk = RiparianSedgeClump; break;
      case riparian_scatter::PlacementKind::RiparianReedClump: mk = RiparianReedClump; break;
      case riparian_scatter::PlacementKind::AngularRiverStone: mk = AngularRiverStone; break;
      case riparian_scatter::PlacementKind::MarshNodulePatch: mk = MarshNodulePatch; break;
      case riparian_scatter::PlacementKind::BasaltShelfSlabA: mk = BasaltShelfSlabA; break;
      case riparian_scatter::PlacementKind::BasaltShelfSlabB: mk = BasaltShelfSlabB; break;
      case riparian_scatter::PlacementKind::BasaltSteppedLedge: mk = BasaltSteppedLedge; break;
      case riparian_scatter::PlacementKind::AnemoneCrimson: mk = AnemoneCrimson; break;
      case riparian_scatter::PlacementKind::AnemoneTeal: mk = AnemoneTeal; break;
      case riparian_scatter::PlacementKind::GlossyPoolDome: mk = GlossyPoolDome; break;
      case riparian_scatter::PlacementKind::DrapedKelpRibbon: mk = DrapedKelpRibbon; break;
      case riparian_scatter::PlacementKind::BarnacleCrustPatch: mk = BarnacleCrustPatch; break;
      case riparian_scatter::PlacementKind::MusselBedCluster: mk = MusselBedCluster; break;
      case riparian_scatter::PlacementKind::CoastalTussock: mk = CoastalTussock; break;
      case riparian_scatter::PlacementKind::AngularCoastBoulder: mk = AngularCoastBoulder; break;
      case riparian_scatter::PlacementKind::SubmergedKelp: mk = SubmergedKelp; break;
      default: continue;
      }
      Axis d = p.dir;
      Axis ref = std::abs(d.y) < 0.9 ? Axis{0, 1, 0} : Axis{1, 0, 0};
      Axis east = normalized(wedge(d, ref));
      Axis north = wedge(d, east);
      V3 rad = d.render();
      V3 up = rad;
      if (p.follow > 0.01f) {
        float span = 0.6f;
        float hx = (ground(normalized(d + east * (double(span) / radius))) -
                    ground(normalized(d - east * (double(span) / radius)))) / (2.f * span);
        float hz = (ground(normalized(d + north * (double(span) / radius))) -
                    ground(normalized(d - north * (double(span) / radius)))) / (2.f * span);
        V3 nrm = unit(rad - east.render() * hx - north.render() * hz);
        up = unit(rad * (1.f - p.follow) + nrm * p.follow);
      }
      V3 fwd = east.render() * std::sin(p.yaw) + north.render() * std::cos(p.yaw);
      V3 back = unit(fwd - up * dot(up, fwd));
      V3 right = unit(cross(up, back));
      Axis foot = d * (double(radius) + p.footAlt);
      float liveWetLine = p.wetLine + (water(d) - p.waterH);
      byKind[mk].push_back({mk, foot, right, up, back, p.scale, hash01(p.seed),
                            liveWetLine, p.damp, p.shadeBias, p.coastFlag, p.reach});
    }
    for (const auto &pool : region.pools) {
      Axis dc = pool.centerDir;
      Axis ref = std::abs(dc.y) < 0.9 ? Axis{0, 1, 0} : Axis{1, 0, 0};
      Axis east = normalized(wedge(dc, ref));
      Axis north = wedge(dc, east);
      // Match BasaltShelfSlabA local orientation: back = east*sin(yaw) + north*cos(yaw),
      // and rightAxis points opposite local +X (= -cross(up, back)).
      Axis backA = normalized(east * std::sin(double(pool.yaw)) +
                              north * std::cos(double(pool.yaw)));
      Axis rightA = normalized(wedge(backA, dc));
      pendingPools.push_back({dc, rightA, backA, pool.waterAlt,
                              double(pool.rx), double(pool.rz)});
    }
  }

  void bindTextures() const {
    glBindTextureUnit(0, textures.leafColor);
    glBindTextureUnit(1, textures.leafNormal);
    glBindTextureUnit(2, textures.crimsonColor);
    glBindTextureUnit(3, textures.palmateColor);
    glBindTextureUnit(4, textures.mossCurtainColor);
    glBindTextureUnit(5, textures.barkColor);
    glBindTextureUnit(6, textures.barkNormal);
    glBindTextureUnit(7, textures.basaltColor);
    glBindTextureUnit(8, textures.basaltNormal);
  }

public:
  ~FoliageRenderer() {
    textures.release();
    if (vao) glDeleteVertexArrays(1, &vao);
    if (vbo) glDeleteBuffers(1, &vbo);
    if (ebo) glDeleteBuffers(1, &ebo);
    if (poolVao) glDeleteVertexArrays(1, &poolVao);
    if (poolVbo) glDeleteBuffers(1, &poolVbo);
    if (poolEbo) glDeleteBuffers(1, &poolEbo);
    if (populations)
      solid_props::registry().clear(solid_props::Source::Riparian);
  }

  uint64_t obstacleRevision() const { return revision; }
  uint64_t populateCount() const { return populations; }
  // Times a surveyed stand was planted rather than reused.
  uint64_t standPlantCount() const { return plantings; }
  // f(meshKind, foot) for every placed instance.
  template <class F> void forEachInstance(F &&f) const {
    for (int k = 0; k < MeshKindCount; ++k)
      for (const auto &ci : byKind[k])
        f(k, ci.foot);
  }
  size_t activeInstanceCount() const { return indirect.instanceCount(); }
  // Every drawn bank plant that has free blade ends, with those ends in mesh
  // space: f(kind, foot, right, up, back, scale, phase, reach, tips).
  template <class F> void forEachDewAnchor(F &&f) const {
    for (int k = 0; k < MeshKindCount; ++k) {
      if (dewTips[k].empty())
        continue;
      for (const auto &ci : byKind[k])
        f(k, ci.foot, ci.right, ci.up, ci.back, ci.scale, ci.phase, ci.reach, dewTips[k]);
    }
  }
  std::array<std::vector<foliage_tips::Tip>, MeshKindCount> dewTips{};
  uint32_t activePoolIndexCount() const { return poolIndexCount; }

  void setQuality(int q) noexcept {
    q = std::clamp(q, 0, 2);
    indirect.setQuality(q == 0 ? 0.55f : (q == 1 ? 0.78f : 1.0f),
                        q == 0 ? 0.45f : (q == 1 ? 0.75f : 1.0f));
    turf.enabled = (q > 0);
  }

  // groundRevision changes whenever an edit can have moved the ground.
  void prepare(const RenderFrame &frame, double agl, const Geography &land,
               const Ground &ground, const Ground &water,
               uint64_t groundRevision = 0) {
    Axis eye = normalized(frame.eyeD);
    std::array<shore::Stand, 2> stands{shore::Stand::estuary(), shore::Stand::strand()};
    int want = -1;
    if (world.heroCoast) {
      for (int i = 0; i < 2; ++i) {
        if (agl < 900. && metresTo(eye, stands[i].chart.up) < shore::Layer::reach * (activeStand == i ? 1.15 : 1.0))
          want = i;
      }
    }
    Ground meanWater = [](Axis d) {
      if (auto st = shore::surveyStage(d))
        return *st;
      return 0.f;
    };
    // Streaming key on a 48 m cube-face grid. Keep the current cell until the
    // observer is 6 m into a neighbour so edge positions never thrash, and only
    // re-run the habitat survey when the key changes.
    auto fp = cubePoint(eye.render());
    const double fu = double(fp.u) * double(radius) / 48.0;
    const double fv = double(fp.v) * double(radius) / 48.0;
    int64_t qx = int64_t(std::floor(fu));
    int64_t qz = int64_t(std::floor(fv));
    if (fp.face == keyFace && fu > double(keyX) - .125 && fu < double(keyX) + 1.125 &&
        fv > double(keyZ) - .125 && fv < double(keyZ) + 1.125) {
      qx = keyX;
      qz = keyZ;
    }
    if (fp.face != keyFace || qx != keyX || qz != keyZ) {
      keyFace = fp.face;
      keyX = qx;
      keyZ = qz;
      keyHabitat = riparian_scatter::regionHasHabitat(land, eye, ground, meanWater);
    }
    const bool nearGlobal = agl < 1350. && keyHabitat;
    if (want < 0 && !nearGlobal) {
      if (activeStand >= 0 || hasGlobal) {
        activeStand = -1;
        hasGlobal = false;
        cachedFace = -1;
        for (auto &v : byKind) v.clear();
        indirect.upload(Axis{0, 0, 0}, nullptr, sizeof(GpuInstance), {});
        turf.clear();
        pendingPools.clear();
        poolIndexCount = 0;
        ++revision;
        solid_props::registry().clear(solid_props::Source::Riparian);
      }
      return;
    }

    ensureInit();
    if (want != activeStand || hasGlobal != nearGlobal ||
        (nearGlobal && (fp.face != cachedFace || qx != cachedCellX || qz != cachedCellZ))) {
      activeStand = want;
      hasGlobal = nearGlobal;
      cachedFace = fp.face;
      cachedCellX = qx;
      cachedCellZ = qz;
      for (auto &v : byKind) v.clear();
      pendingPools.clear();
      if (want >= 0) {
        float stage = water(stands[want].chart.up);
        if (planted.holds(want, groundRevision, stage)) {
          byKind = planted.byKind;
          pendingPools = planted.pools;
        } else {
          if (want == 0)
            populateEstuary(stands[0].chart, ground, water);
          else
            populateStrand(stands[1].chart, ground, water);
          planted = {want, groundRevision, stage, byKind, pendingPools};
          ++plantings;
        }
      }
      if (nearGlobal)
        populateGlobal(land, keyCentre(), ground, water, meanWater);
      uploadTidepoolWaterMeshes();
      ++revision;
      ++populations;
      publishSolids();
      uploadInstances();
    }
    // Per frame only the double-precision cell origin is rebased.
    indirect.beginFrame(frame);
  }

  void drawCasters(const RenderFrame &frame, const Matrix &lightVP,
                   float windStrength, int cascade = 0,
                   bool overhead = false) const {
    if (indirect.instanceCount() == 0) return;
    if (!overhead && cascade >= 2) return;
    int slot = indirect.cull(foliage_indirect::casterFrustum(lightVP), casterMask(cascade, overhead));
    if (slot < 0) return;
    casterProg->use();
    casterProg->set("lightVP", lightVP);
    casterProg->set("windTime", float(frame.time));
    casterProg->set("windStrength", windStrength);
    indirect.bindForDraw(*casterProg);
    glBindTextureUnit(0, textures.leafColor);
    glBindTextureUnit(2, textures.crimsonColor);
    glBindTextureUnit(3, textures.palmateColor);
    glBindTextureUnit(4, textures.mossCurtainColor);
    glBindVertexArray(vao);
    glDisable(GL_CULL_FACE);
    indirect.draw(slot);
    glBindVertexArray(0);
  }

  void drawOpaque(const RenderFrame &frame, const SurfaceLighting &light, float windStrength) const {
    if (indirect.instanceCount() == 0) return;
    int slot = indirect.cull(foliage_indirect::frameFrustum(frame, maxReach), ~0u);
    if (slot < 0) return;
    Matrix proj = sceneProjection(frame);
    gbuffer::drawTargets(true);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(sceneDepthFunc(frame));
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);

    sceneProg->use();
    light.apply(*sceneProg, 9);
    sceneProg->set("projection", proj);
    sceneProg->set("forwardDir", frame.forward);
    sceneProg->set("rightDir", frame.right);
    sceneProg->set("upDir", frame.up);
    sceneProg->set("windTime", float(frame.time));
    sceneProg->set("windStrength", windStrength);
    sceneProg->set("rainWetness", light.sky.wetness);
    bindTextures();
    turf.bind(*sceneProg, frame);
    indirect.bindForDraw(*sceneProg);
    glBindVertexArray(vao);
    indirect.draw(slot);
    glBindVertexArray(0);
    gbuffer::drawTargets(false);
  }

  // Alpha-blended glassy crystal-clear tidepool water surfaces (drawn AFTER opaque geometry!).
  void drawTransparent(const RenderFrame &frame, const SurfaceLighting &light) const {
    if (poolIndexCount == 0) return;
    V3 originRel = (poolOriginD - frame.eyeD).render();
    if (dot(originRel, originRel) > 480.f * 480.f) return;

    Matrix proj = sceneProjection(frame);
    gbuffer::drawTargets(false);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(sceneDepthFunc(frame));
    glDepthMask(GL_FALSE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glDisable(GL_CULL_FACE);

    poolProg->use();
    light.apply(*poolProg, 9);
    poolProg->set("projection", proj);
    poolProg->set("originRel", originRel);
    poolProg->set("forwardDir", frame.forward);
    poolProg->set("rightDir", frame.right);
    poolProg->set("upDir", frame.up);
    poolProg->set("waterTime", float(std::fmod(frame.time, 1000.)));
    poolProg->set("poolUp", normalized(poolOriginD).render());
    poolProg->set("poolEast", poolEast);
    poolProg->set("poolNorth", poolNorth);
    glBindVertexArray(poolVao);
    glDrawElements(GL_TRIANGLES, GLsizei(poolIndexCount), GL_UNSIGNED_INT, nullptr);
    glBindVertexArray(0);

    glDisable(GL_BLEND);
    glDepthMask(GL_TRUE);
  }
};

} // namespace planet::riparian_foliage
