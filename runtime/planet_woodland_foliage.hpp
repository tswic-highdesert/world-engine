#pragma once
#include "asset_paths.hpp"
#include "planet_biosphere.hpp"
#include "planet_foliage_indirect.hpp"
#include "planet_foliage_tips.hpp"
#include "planet_jungle_props.hpp"
#include "planet_seasons.hpp"
#include "solid_props.hpp"
#include "world_grid.hpp"
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <vector>

// Real 3D branching Northern Woodland trees, alpha-cutout leaf/needle cards,
// dense 3D instanced forest-floor micro-clutter (curled autumn leaves, pine
// needles, snapped twigs, tufted velvet moss cushions, pleated golden blades,
// ferns, clover, mossy river cobbles), and a sculpted terrain-conforming rocky
// creek surface. Zero Tripo tree .glb/.pbrbin blobs are ever used.
namespace planet::woodland_foliage {

using Ground = std::function<float(Axis)>;
using jungle::Chart;

inline float ease(float lo, float hi, float v) {
  float t = std::clamp((v - lo) / (hi - lo), 0.f, 1.f);
  return t * t * (3.f - 2.f * t);
}

inline uint32_t scramble(uint32_t x) { return runner_obstacles::bioScramble(x); }

inline float hash01(uint32_t s) {
  return float(scramble(s) >> 8) * (1.f / 16777216.f);
}

inline float lattice(int64_t x, int64_t y, int64_t z, uint32_t seed) {
  uint32_t h = scramble(uint32_t(x) * 0x9e3779b9u ^
                        scramble(uint32_t(y) * 0x85ebca6bu ^
                                 scramble(uint32_t(z) * 0xc2b2ae35u ^ seed)));
  return float(h >> 8) * (1.f / 16777216.f);
}

inline float noise3(Axis p, double scale, uint32_t seed) {
  double x = p.x / scale, y = p.y / scale, z = p.z / scale;
  double fx = std::floor(x), fy = std::floor(y), fz = std::floor(z);
  auto s = [](double t) { return float(t * t * (3. - 2. * t)); };
  float u = s(x - fx), v = s(y - fy), w = s(z - fz);
  int64_t ix = int64_t(fx), iy = int64_t(fy), iz = int64_t(fz);
  auto c = [&](int a, int b, int d) { return lattice(ix + a, iy + b, iz + d, seed); };
  auto lerp = [](float a, float b, float t) { return a + (b - a) * t; };
  return lerp(lerp(lerp(c(0, 0, 0), c(1, 0, 0), u), lerp(c(0, 1, 0), c(1, 1, 0), u), v),
              lerp(lerp(c(0, 0, 1), c(1, 0, 1), u), lerp(c(0, 1, 1), c(1, 1, 1), u), v), w);
}

inline float fractal3(Axis p, double scale, uint32_t seed) {
  return .55f * noise3(p, scale, seed) + .30f * noise3(p, scale * .47, seed + 7) +
         .15f * noise3(p, scale * .21, seed + 13);
}

// Northern woodland suitability weight (mirrors CPU/GPU climate law).
inline float woodlandWeight(const Geography &g, Axis d, float h) {
  V3 v = d.render();
  auto s = g.sample(v);
  float north = ease(.42f, .55f, std::abs(v.z));
  float montane = std::max(ease(760.f, 960.f, h) * ease(.42f, .62f, s.wet),
                           ease(900.f, 1040.f, h) * (1.f - ease(.15f, .40f, s.dry)));
  float band = std::max(north, montane);
  float alpine = ease(.88f, .95f, dot(v, mountainRegion())) * ease(.10f, .24f, s.belt);
  float tropical = ease(.92f, .97f, dot(v, jungleRegion()));
  return band * (1.f - alpine) * (1.f - tropical) *
         (1.f - ease(.46f, .62f, s.dry)) *
         ease(6.f, 22.f, h) * (1.f - ease(1220.f, 1460.f, h));
}

// Review site chart matching planet-season-woodland and planet-season-floor.
inline Chart reviewChart() {
  Axis up = normalized(Axis{-.1968445, .6864782, .7000000});
  Axis east = normalized(wedge({0, 0, 1}, up)), north = wedge(up, east);
  Axis ahead = normalized(north * std::cos(.78) + east * std::sin(.78));
  return {up, normalized(wedge(ahead, up)), ahead};
}

// Deterministic winding woodland creek in the review glade (metres in reviewChart).
inline double creekCenterX(double z) {
  double t = std::clamp((z - 14.) / 138., 0., 1.);
  double base = 15.6 - 15.4 * std::pow(t, 0.68);
  return base + 3.1 * std::sin(z * 0.098 + 0.55) + 1.35 * std::cos(z * 0.21 - 0.45);
}
inline double creekHalfWidth(double z) {
  double t = std::clamp((z - 14.) / 138., 0., 1.);
  // Naturally proportioned rocky woodland brook (~4.45m half-width foreground, tapering into misty valley).
  return 4.45 * std::pow(1.0 - 0.64 * t, 1.12) + 0.55 * std::sin(z * 0.16 + 0.9);
}

enum MeshKind {
  FlutedAshA = 0,
  FlutedAshB,
  FlutedAshSapling,
  SpruceA,
  SpruceB,
  BirchTree,
  FallenLeafPatch,
  HeroPleatedLeaf,
  NeedleTwigPatch,
  VelvetMossCushion,
  AutumnFernTuft,
  HeroAmberBlades,
  FineGrassTuft,
  CloverPatch,
  MossyRiverCobble,
  AlpinePeak,
  BlackberrySprig,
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
  float snow;
  V3 back;
  float autumn;
  float leafRetain;
  float shadeBias;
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
  float snow;
  float autumn;
  float leafRetain;
  float shadeBias;
  float reach;
};

struct MeshSlice {
  uint32_t firstIndex = 0;
  uint32_t indexCount = 0;
};

struct CreekVertex {
  V3 pos;    // relative to glade origin in metres (added to gladeOriginD - eyeD)
  V3 normal;
  V3 flow;   // flow tangent direction
  V3 params; // (across -1..1, alongM, rockFoam 0..1)
};
static_assert(sizeof(CreekVertex) == 48);

// ---- Procedural High-Resolution Botanical Alpha-Cutout Texture Bakers ----

struct BotanicalTextures {
  GLuint leafColor = 0, leafNormal = 0;
  GLuint needleColor = 0, needleNormal = 0;
  GLuint fernColor = 0;
  GLuint birchColor = 0;
  GLuint barkColor = 0, barkNormal = 0;
  GLuint mossColor = 0, mossNormal = 0;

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
    return tex;
  }

  static float valNoise2(float x, float y, uint32_t seed) {
    int ix = int(std::floor(x)), iy = int(std::floor(y));
    float fx = x - ix, fy = y - iy;
    fx = fx * fx * (3.f - 2.f * fx);
    fy = fy * fy * (3.f - 2.f * fy);
    auto h = [&](int a, int b) {
      return hash01(uint32_t(a) * 374761393u ^ uint32_t(b) * 668265263u ^ seed);
    };
    float a = h(ix, iy) + (h(ix + 1, iy) - h(ix, iy)) * fx;
    float b = h(ix, iy + 1) + (h(ix + 1, iy + 1) - h(ix, iy + 1)) * fx;
    return a + (b - a) * fy;
  }

  void init() {
    bakePleatedLeaf();
    bakeSpruceNeedle();
    bakeFernFrond();
    bakeBirchBark();
    auto data = fs::path(WORLD_DATA_DIR);
    auto loadOpt = [&](const char *rel) -> GLuint {
      return fs::exists(data / rel) ? ::texture(data / rel) : 0;
    };
    barkColor = loadOpt("forest_bark/albedo.png");
    barkNormal = loadOpt("forest_bark/normal.png");
    mossColor = loadOpt("root_vault_bank/moss.png");
    mossNormal = loadOpt("root_vault_bank/moss_normal.png");
  }

  ~BotanicalTextures() {
    GLuint all[]{leafColor, leafNormal, needleColor, needleNormal,
                 fernColor, birchColor, barkColor,   barkNormal,
                 mossColor, mossNormal};
    glDeleteTextures(10, all);
  }

  // Deeply pleated fan-shaped autumn broadleaf with scalloped edge, radiating
  // ribs, micro-veins, and crisp alpha cutout.
  void bakePleatedLeaf() {
    constexpr int S = 512;
    std::vector<uint8_t> col(S * S * 4, 0), nrm(S * S * 4, 128);
    std::vector<float> height(S * S, 0.f);
    for (int y = 0; y < S; ++y) {
      for (int x = 0; x < S; ++x) {
        float u = (x + .5f) / S;
        float v = (y + .5f) / S;
        float dx = u - .5f;
        float dy = v - .08f;
        float r = std::hypot(dx, dy);
        float theta = std::atan2(dx, std::max(1e-4f, dy)); // 0 along +v
        float absT = std::abs(theta);
        float maxAngle = 1.18f;
        float normT = absT / maxAngle;
        // Scalloped fan-leaf silhouette matching northern woodland pleated leaves.
        float outerR = 0.87f * std::pow(std::max(0.f, std::cos(normT * 1.18f)), 0.42f) *
                       (0.95f + 0.055f * std::cos(theta * 15.f));
        float petiole = (v > 0.01f && v < 0.14f && std::abs(dx) < 0.018f * (1.f - v * 3.f)) ? 1.f : 0.f;
        float insideAngle = 1.f - ease(maxAngle * 0.92f, maxAngle * 1.02f, absT);
        float insideR = (1.f - ease(outerR - 0.016f, outerR + 0.008f, r)) *
                        ease(0.03f, 0.09f, r);
        float alpha = std::max(petiole, insideAngle * insideR * (dy > -0.02f ? 1.f : 0.f));

        // 15 clean radiating accordion pleats (zero cross-grid waffle artifacts!).
        float pleatFreq = 15.f;
        float pleatWave = std::cos(theta * pleatFreq * float(pi) / maxAngle);
        float ridge = std::pow(0.5f + 0.5f * pleatWave, 1.25f);
        float veinLine = std::exp(-std::pow((1.f - std::abs(pleatWave)) * 10.f, 2.f));
        float mottle = valNoise2(u * 12.f, v * 12.f, 41u) * 0.65f +
                       valNoise2(u * 32.f, v * 32.f, 99u) * 0.35f;
        float spot = ease(0.79f, 0.91f, valNoise2(u * 24.f + 5.f, v * 24.f + 2.f, 313u));

        // Base color: luminous pale parchment-ivory / neutral warm cream so linear shader palette
        // produces true honey-gold / ochre-parchment WITHOUT double-squaring into burnt orange!
        float baseR = 0.96f * (0.80f + 0.20f * ridge) * (0.88f + 0.16f * mottle);
        float baseG = 0.91f * (0.78f + 0.22f * ridge) * (0.87f + 0.17f * mottle);
        float baseB = 0.76f * (0.74f + 0.26f * ridge) * (0.86f + 0.18f * mottle);
        // Crisp delicate radiating accordion-pleat trough veins & organic leaf speckles (NO harsh zebra stripes!).
        float darkVein = veinLine * 0.16f + (1.f - ease(0.01f, 0.06f, r)) * 0.14f;
        baseR *= (1.f - darkVein * 0.22f) * (1.f - 0.24f * spot);
        baseG *= (1.f - darkVein * 0.26f) * (1.f - 0.32f * spot);
        baseB *= (1.f - darkVein * 0.32f) * (1.f - 0.36f * spot);
        // Subtle toasted parchment edge rim.
        float rim = ease(outerR * 0.80f, outerR, r);
        baseR = baseR * (1.f - 0.10f * rim) + 0.72f * 0.10f * rim;
        baseG *= (1.f - 0.12f * rim);
        baseB *= (1.f - 0.18f * rim);

        height[y * S + x] = (ridge * 0.56f - veinLine * 0.10f) * alpha;
        size_t idx = size_t(y * S + x) * 4;
        col[idx + 0] = uint8_t(std::clamp(baseR, 0.f, 1.f) * 255.f);
        col[idx + 1] = uint8_t(std::clamp(baseG, 0.f, 1.f) * 255.f);
        col[idx + 2] = uint8_t(std::clamp(baseB, 0.f, 1.f) * 255.f);
        col[idx + 3] = uint8_t(std::clamp(alpha, 0.f, 1.f) * 255.f);
      }
    }
    for (int y = 0; y < S; ++y) {
      for (int x = 0; x < S; ++x) {
        int xm = std::max(0, x - 1), xp = std::min(S - 1, x + 1);
        int ym = std::max(0, y - 1), yp = std::min(S - 1, y + 1);
        float gx = (height[y * S + xp] - height[y * S + xm]) * 5.2f;
        float gy = (height[yp * S + x] - height[ym * S + x]) * 5.2f;
        V3 n = unit({-gx, -gy, 1.f});
        size_t idx = size_t(y * S + x) * 4;
        nrm[idx + 0] = uint8_t(std::clamp(n.x * .5f + .5f, 0.f, 1.f) * 255.f);
        nrm[idx + 1] = uint8_t(std::clamp(n.y * .5f + .5f, 0.f, 1.f) * 255.f);
        nrm[idx + 2] = uint8_t(std::clamp(n.z * .5f + .5f, 0.f, 1.f) * 255.f);
        nrm[idx + 3] = 255;
      }
    }
    leafColor = uploadRGBA(S, S, col, true, true);
    leafNormal = uploadRGBA(S, S, nrm, false, true);
  }

  // Feathery northern spruce pine-needle bough spray: branching woody shoots
  // bristling with hundreds of crisp individual radiating pine needles!
  void bakeSpruceNeedle() {
    constexpr int S = 512;
    std::vector<float> rBuf(S * S, 0.04f), gBuf(S * S, 0.12f), bBuf(S * S, 0.09f), aBuf(S * S, 0.f);
    std::vector<float> hBuf(S * S, 0.f);

    auto drawSeg = [&](float x0, float y0, float x1, float y1, float w0, float w1,
                       float cr, float cg, float cb, float hVal) {
      float minX = std::min(x0, x1) - std::max(w0, w1) - 0.005f;
      float maxX = std::max(x0, x1) + std::max(w0, w1) + 0.005f;
      float minY = std::min(y0, y1) - std::max(w0, w1) - 0.005f;
      float maxY = std::max(y0, y1) + std::max(w0, w1) + 0.005f;
      int ix0 = std::max(0, int(std::floor(minX * S)));
      int ix1 = std::min(S - 1, int(std::ceil(maxX * S)));
      int iy0 = std::max(0, int(std::floor(minY * S)));
      int iy1 = std::min(S - 1, int(std::ceil(maxY * S)));
      float dx = x1 - x0, dy = y1 - y0;
      float len2 = std::max(1e-7f, dx * dx + dy * dy);
      for (int y = iy0; y <= iy1; ++y) {
        float py = (y + .5f) / S;
        for (int x = ix0; x <= ix1; ++x) {
          float px = (x + .5f) / S;
          float t = std::clamp(((px - x0) * dx + (py - y0) * dy) / len2, 0.f, 1.f);
          float qx = x0 + dx * t, qy = y0 + dy * t;
          float d = std::hypot(px - qx, py - qy);
          float w = w0 + (w1 - w0) * t;
          float cov = 1.f - ease(w * 0.55f, w * 1.15f, d);
          if (cov <= 0.01f) continue;
          size_t k = size_t(y * S + x);
          if (cov >= aBuf[k] * 0.85f) {
            float tipLift = 0.78f + 0.38f * t;
            rBuf[k] = cr * tipLift;
            gBuf[k] = cg * tipLift;
            bBuf[k] = cb * tipLift;
            hBuf[k] = std::max(hBuf[k], hVal * (1.f - d / std::max(1e-4f, w)) * cov);
          }
          aBuf[k] = std::max(aBuf[k], cov);
        }
      }
    };

    auto needleShoot = [&](float sx0, float sy0, float sx1, float sy1, int count,
                           float needleLen, uint32_t seed) {
      // Woody central twig
      drawSeg(sx0, sy0, sx1, sy1, 0.0085f, 0.0032f, 0.22f, 0.14f, 0.09f, 0.45f);
      float dirX = sx1 - sx0, dirY = sy1 - sy0;
      float sLen = std::max(1e-4f, std::hypot(dirX, dirY));
      float tx = dirX / sLen, ty = dirY / sLen;
      float nx = -ty, ny = tx;
      for (int i = 0; i < count; ++i) {
        float t = (i + 0.35f + 0.35f * hash01(seed + i * 7u)) / float(count);
        float bx = sx0 + dirX * t, by = sy0 + dirY * t;
        float taper = 0.52f + 0.58f * std::sin(std::clamp(t, 0.f, 1.f) * float(pi) * 0.88f + 0.18f);
        for (int side : {-1, 1}) {
          float ang = 0.52f + 0.48f * hash01(seed + i * 19u + (side > 0 ? 3u : 11u));
          float len = needleLen * taper * (0.76f + 0.42f * hash01(seed + i * 29u + (side > 0 ? 5u : 13u)));
          float dx = (tx * std::cos(ang) + side * nx * std::sin(ang)) * len;
          float dy = (ty * std::cos(ang) + side * ny * std::sin(ang)) * len;
          float shade = 0.72f + 0.52f * hash01(seed + i * 41u + (side > 0 ? 1u : 2u));
          // Rich dark blue-emerald / slate-teal spruce needles matching woodland-canopy target.
          drawSeg(bx, by, bx + dx, by + dy, 0.0062f, 0.0022f,
                  0.055f * shade, 0.185f * shade, 0.185f * shade, 0.70f + 0.30f * shade);
        }
      }
    };

    // Main central shoot + 5 pairs of feathered lateral sub-shoots.
    needleShoot(0.50f, 0.04f, 0.50f, 0.94f, 52, 0.095f, 101u);
    struct Branch { float y0, dx, dy, nlen; int cnt; };
    constexpr Branch subs[] = {
        {0.14f, 0.34f, 0.25f, 0.088f, 30},
        {0.27f, 0.37f, 0.27f, 0.086f, 32},
        {0.42f, 0.32f, 0.25f, 0.082f, 28},
        {0.58f, 0.25f, 0.22f, 0.075f, 22},
        {0.73f, 0.16f, 0.16f, 0.064f, 15},
    };
    uint32_t sd = 500u;
    for (const auto &b : subs) {
      for (int side : {-1, 1}) {
        float jitterY = (side > 0 ? 0.025f : -0.015f);
        needleShoot(0.50f, b.y0 + jitterY,
                    0.50f + side * b.dx, b.y0 + jitterY + b.dy,
                    b.cnt, b.nlen, sd += 97u);
      }
    }

    std::vector<uint8_t> col(S * S * 4), nrm(S * S * 4);
    for (int y = 0; y < S; ++y) {
      for (int x = 0; x < S; ++x) {
        size_t k = size_t(y * S + x);
        // Convert linear color approximation to sRGB for SRGB8_ALPHA8 upload.
        auto toSRGB = [](float c) {
          return uint8_t(std::clamp(std::pow(std::max(0.f, c), 1.f / 2.2f), 0.f, 1.f) * 255.f);
        };
        col[k * 4 + 0] = toSRGB(rBuf[k]);
        col[k * 4 + 1] = toSRGB(gBuf[k]);
        col[k * 4 + 2] = toSRGB(bBuf[k]);
        col[k * 4 + 3] = uint8_t(std::clamp(aBuf[k], 0.f, 1.f) * 255.f);
        int xm = std::max(0, x - 1), xp = std::min(S - 1, x + 1);
        int ym = std::max(0, y - 1), yp = std::min(S - 1, y + 1);
        float gx = (hBuf[y * S + xp] - hBuf[y * S + xm]) * 8.f;
        float gy = (hBuf[yp * S + x] - hBuf[ym * S + x]) * 8.f;
        V3 n = unit({-gx, -gy, 1.f});
        nrm[k * 4 + 0] = uint8_t(std::clamp(n.x * .5f + .5f, 0.f, 1.f) * 255.f);
        nrm[k * 4 + 1] = uint8_t(std::clamp(n.y * .5f + .5f, 0.f, 1.f) * 255.f);
        nrm[k * 4 + 2] = uint8_t(std::clamp(n.z * .5f + .5f, 0.f, 1.f) * 255.f);
        nrm[k * 4 + 3] = 255;
      }
    }
    needleColor = uploadRGBA(S, S, col, true, true);
    needleNormal = uploadRGBA(S, S, nrm, false, true);
  }

  // Crisp pinnate boreal fern frond with 24 pairs of slender leaflets.
  void bakeFernFrond() {
    constexpr int S = 512;
    std::vector<uint8_t> col(S * S * 4, 0);
    std::vector<float> aBuf(S * S, 0.f), vBuf(S * S, 0.5f);
    auto stamp = [&](float x0, float y0, float x1, float y1, float w0, float w1, float shade) {
      int ix0 = std::max(0, int(std::floor((std::min(x0, x1) - std::max(w0, w1) - 0.01f) * S)));
      int ix1 = std::min(S - 1, int(std::ceil((std::max(x0, x1) + std::max(w0, w1) + 0.01f) * S)));
      int iy0 = std::max(0, int(std::floor((std::min(y0, y1) - std::max(w0, w1) - 0.01f) * S)));
      int iy1 = std::min(S - 1, int(std::ceil((std::max(y0, y1) + std::max(w0, w1) + 0.01f) * S)));
      float dx = x1 - x0, dy = y1 - y0, len2 = std::max(1e-7f, dx * dx + dy * dy);
      for (int y = iy0; y <= iy1; ++y) {
        float py = (y + .5f) / S;
        for (int x = ix0; x <= ix1; ++x) {
          float px = (x + .5f) / S;
          float t = std::clamp(((px - x0) * dx + (py - y0) * dy) / len2, 0.f, 1.f);
          float d = std::hypot(px - (x0 + dx * t), py - (y0 + dy * t));
          float w = (w0 + (w1 - w0) * t) * (0.75f + 0.35f * std::sin(t * float(pi)));
          float cov = 1.f - ease(w * 0.65f, w * 1.15f, d);
          if (cov > 0.01f) {
            size_t k = size_t(y * S + x);
            if (cov > aBuf[k]) vBuf[k] = shade * (0.80f + 0.25f * t);
            aBuf[k] = std::max(aBuf[k], cov);
          }
        }
      }
    };
    stamp(0.50f, 0.02f, 0.50f, 0.96f, 0.012f, 0.003f, 0.48f);
    constexpr int pairs = 24;
    for (int i = 0; i < pairs; ++i) {
      float t = 0.07f + 0.86f * (float(i) / (pairs - 1));
      float span = 0.36f * std::pow(std::sin(t * float(pi)), 0.72f) * (1.05f - 0.45f * t);
      float sweep = 0.045f + 0.055f * t;
      for (int side : {-1, 1}) {
        float yOff = side > 0 ? 0.008f : 0.f;
        stamp(0.50f, t + yOff, 0.50f + side * span, t + yOff + sweep,
              0.016f * (1.f - 0.35f * t), 0.004f, 0.78f + 0.22f * hash01(i * 13u + (side > 0 ? 1u : 2u)));
      }
    }
    for (int i = 0; i < S * S; ++i) {
      float s = vBuf[i];
      col[i * 4 + 0] = uint8_t(std::clamp(s * 0.72f, 0.f, 1.f) * 255.f);
      col[i * 4 + 1] = uint8_t(std::clamp(s * 0.92f, 0.f, 1.f) * 255.f);
      col[i * 4 + 2] = uint8_t(std::clamp(s * 0.46f, 0.f, 1.f) * 255.f);
      col[i * 4 + 3] = uint8_t(std::clamp(aBuf[i], 0.f, 1.f) * 255.f);
    }
    fernColor = uploadRGBA(S, S, col, true, true);
  }

  // Silvery-white papery birch / pale ash bark with dark horizontal lenticels.
  void bakeBirchBark() {
    constexpr int S = 512;
    std::vector<uint8_t> col(S * S * 4, 255);
    for (int y = 0; y < S; ++y) {
      for (int x = 0; x < S; ++x) {
        float u = float(x) / S, v = float(y) / S;
        // Seamless tileable approximations via sin/cos harmonics + hashed bands.
        float broad = valNoise2(std::fmod(u * 8.f, 8.f), std::fmod(v * 6.f, 6.f), 17u);
        float peel = valNoise2(u * 6.f, v * 28.f, 43u);
        float lenticelRaw = valNoise2(u * 14.f, v * 110.f, 91u);
        float lenticel = ease(0.73f, 0.87f, lenticelRaw) * ease(0.35f, 0.65f, valNoise2(u * 5.f, v * 18.f, 123u));
        float darkBand = ease(0.78f, 0.92f, valNoise2(u * 4.f, v * 22.f, 211u));
        float lum = (0.72f + 0.16f * broad + 0.08f * peel) * (1.f - 0.68f * lenticel) * (1.f - 0.42f * darkBand);
        size_t k = size_t(y * S + x) * 4;
        col[k + 0] = uint8_t(std::clamp(lum * 0.96f, 0.f, 1.f) * 255.f);
        col[k + 1] = uint8_t(std::clamp(lum * 0.95f, 0.f, 1.f) * 255.f);
        col[k + 2] = uint8_t(std::clamp(lum * 0.91f, 0.f, 1.f) * 255.f);
        col[k + 3] = 255;
      }
    }
    birchColor = uploadRGBA(S, S, col, true, false);
  }
};

// ---- Procedural 3D Mesh Builder (Trees, Leaf/Needle Cards, Floor Clutter) ----

struct MeshBuilder {
  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
  std::array<MeshSlice, MeshKindCount> slices{};

  void quad(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    indices.insert(indices.end(), {a, b, c, a, c, d});
  }

  static V3 radial(float a) { return {std::cos(a), 0.f, std::sin(a)}; }

  // Swept organic tube with optional spiral fluting and optional vertical heartwood scar.
  void tube(const std::vector<V3> &path, const std::vector<float> &radii,
            int sides, float matId, float fluteAmp = 0.f, int fluteCount = 8,
            float aoBase = 0.55f, float tintSeed = 0.5f, bool heartwoodScar = false) {
    uint32_t base = uint32_t(vertices.size());
    float distAlong = 0.f;
    for (size_t j = 0; j < path.size(); ++j) {
      if (j > 0) {
        V3 step = path[j] - path[j - 1];
        distAlong += std::sqrt(dot(step, step));
      }
      float t = float(j) / float(std::max<size_t>(1, path.size() - 1));
      V3 tang = unit(path[std::min(j + 1, path.size() - 1)] - path[j > 0 ? j - 1 : 0]);
      V3 ref = std::abs(tang.z) < 0.85f ? V3{0, 0, 1} : V3{1, 0, 0};
      V3 right = unit(cross(tang, ref));
      V3 over = cross(tang, right);
      for (int k = 0; k <= sides; ++k) {
        float u = float(k) / sides;
        float a = 2.f * float(pi) * u;
        float flute = fluteAmp > 0.f
                          ? std::cos(a * float(fluteCount) + 1.35f * t) *
                                (0.28f + 0.72f * std::pow(1.f - t, 2.4f))
                          : 0.f;
        float r = radii[j] * (1.f + fluteAmp * flute);
        float mat = matId;
        float ao = aoBase + (0.96f - aoBase) * t;
        float scarMark = 0.f;
        // Vertical recessed almond heartwood fissure on mid-lower front flank (sleek tapered almond points!).
        if (heartwoodScar && t > 0.18f && t < 0.54f) {
          float vt = (t - 0.18f) / 0.36f;
          float arch = std::pow(std::sin(vt * float(pi)), 1.08f);
          float dAng = std::remainder(a - 0.0f, 2.f * float(pi));
          float halfW = 0.30f * arch;
          if (std::abs(dAng) < halfW) {
            float depth = std::cos((dAng / std::max(0.01f, halfW)) * float(pi) * 0.5f);
            r *= (1.f - 0.44f * depth * arch);
            scarMark = std::clamp(depth * arch * 1.60f, 0.f, 1.f);
            ao = 0.52f + 0.42f * (1.f - depth * 0.40f);
          } else if (std::abs(dAng) < halfW + 0.17f) {
            // Curled outer pale silvery bark lip framing the almond hollow.
            float lipT = 1.f - (std::abs(dAng) - halfW) / 0.17f;
            r *= 1.f + 0.12f * lipT * arch;
          }
        }
        V3 dir = right * std::cos(a) + over * std::sin(a);
        V3 p = path[j] + dir * r;
        V3 n = dir;
        if (fluteAmp > 0.f) {
          V3 around = over * std::cos(a) - right * std::sin(a);
          float df = -fluteAmp * float(fluteCount) *
                     (0.28f + 0.72f * std::pow(1.f - t, 2.4f)) *
                     std::sin(a * float(fluteCount) + 1.35f * t);
          n = unit(n - around * df);
        }
        // For trunks (mat 0), inExtra.y encodes smooth heartwood scar mask (flex is 0 on trunks!).
        vertices.push_back({p, n, {u * std::max(1.f, 2.f * float(pi) * radii.front()), distAlong, mat},
                            {ao, mat == 0.f ? scarMark : 0.f, tintSeed}});
        if (j > 0 && k > 0) {
          uint32_t q = base + uint32_t(j) * (sides + 1) + uint32_t(k);
          quad(q - sides - 2, q - sides - 1, q, q - 1);
        }
      }
    }
  }

  // Sculpted 3D curved pleated autumn fan-leaf card (3x4 grid with arched midrib & V-fold).
  void pleatedLeafCard(V3 stem, V3 dir, V3 upHint, float length, float width,
                       float droop, float matId, float ao, float flex, float tintSeed) {
    V3 fwd = unit(dir);
    V3 side = cross(upHint, fwd);
    if (dot(side, side) < 1e-5f) side = cross({1, 0, 0}, fwd);
    side = unit(side);
    V3 up = unit(cross(fwd, side));

    uint32_t base = uint32_t(vertices.size());
    constexpr int rows = 4, cols = 3;
    for (int j = 0; j <= rows; ++j) {
      float v = float(j) / rows;
      float arch = std::sin(v * float(pi) * 0.82f) * length * 0.16f - droop * v * v * length;
      float w = width * (0.22f + 0.78f * std::sin(std::pow(v, 0.65f) * float(pi) * 0.85f));
      for (int k = 0; k < cols; ++k) {
        float s = float(k) - 1.f; // -1, 0, +1
        float u = float(k) / float(cols - 1);
        float vFold = -std::abs(s) * width * 0.14f * (0.4f + 0.6f * v);
        V3 p = stem + fwd * (v * length) + side * (s * w * 0.5f) + up * (arch + vFold);
        V3 n = unit(up + side * (s * 0.28f) + fwd * (0.12f - 0.35f * v));
        vertices.push_back({p, n, {u, v, matId},
                            {std::clamp(ao * (0.72f + 0.32f * v), 0.25f, 1.f), flex * v * v, tintSeed}});
        if (j > 0 && k > 0) {
          uint32_t q = base + uint32_t(j * cols + k);
          quad(q - cols - 1, q - cols, q, q - 1);
        }
      }
    }
  }

  // Curved alpha-cutout spruce needle bough spray card (2x3 arched spray).
  void needleSprayCard(V3 stem, V3 dir, V3 upHint, float length, float width,
                       float droop, float rollAng, float ao, float tintSeed) {
    V3 fwd = unit(dir);
    V3 side = cross(upHint, fwd);
    if (dot(side, side) < 1e-5f) side = cross({1, 0, 0}, fwd);
    side = unit(side);
    V3 up = unit(cross(fwd, side));
    // Roll spray slightly around its stem axis for lush 3D volume from all angles.
    V3 rSide = side * std::cos(rollAng) + up * std::sin(rollAng);
    V3 rUp = up * std::cos(rollAng) - side * std::sin(rollAng);

    uint32_t base = uint32_t(vertices.size());
    constexpr int rows = 3, cols = 3;
    for (int j = 0; j <= rows; ++j) {
      float v = float(j) / rows;
      float bend = -droop * v * v * length;
      for (int k = 0; k < cols; ++k) {
        float s = float(k) - 1.f;
        float u = float(k) / float(cols - 1);
        float cup = std::abs(s) * width * 0.08f;
        V3 p = stem + fwd * (v * length) + rSide * (s * width * 0.5f) + rUp * (bend + cup);
        V3 n = unit(rUp * 0.85f + rSide * (s * 0.30f) + fwd * 0.15f);
        vertices.push_back({p, n, {u, v, 4.f},
                            {std::clamp(ao * (0.68f + 0.36f * v), 0.22f, 1.f), 0.35f * v * v, tintSeed}});
        if (j > 0 && k > 0) {
          uint32_t q = base + uint32_t(j * cols + k);
          quad(q - cols - 1, q - cols, q, q - 1);
        }
      }
    }
  }

  // Build Hero or Secondary Fluted Northern Ash / Timber Tree (~17.5m canonical).
  // Features pale weathered fluted ash trunk, recessed golden heartwood split,
  // low sinuous ground-hugging root flares, lush green crotch ferns, sculpted
  // honey-gold umbrella crown, and finely tapered 3rd/4th-order bare winter twigs!
  void buildFlutedAsh(uint32_t seed, bool leaning, bool withScar) {
    float leanX = leaning ? 2.45f : 0.28f;
    float leanZ = leaning ? -0.65f : 0.20f;
    float trunkH = leaning ? 10.6f : 9.2f;
    float baseR = leaning ? 0.66f : 0.96f;

    // 1. Deeply fluted trunk with flared root collar tapering smoothly into the upper leader
    //    (ZERO abrupt flat-cut cylinder top in bare winter mode!).
    std::vector<V3> trunkPath;
    std::vector<float> trunkRad;
    constexpr int rings = 20;
    for (int i = 0; i <= rings; ++i) {
      float t = float(i) / rings;
      float y = -0.85f + t * (trunkH + 0.85f);
      float sway = std::sin(t * 2.9f + float(seed)) * 0.20f * t;
      trunkPath.push_back({leanX * t * t + sway, y, leanZ * t * t - sway * 0.5f});
      float flare = 1.f + 0.62f * std::pow(1.f - t, 4.4f);
      // Smoothly neck down above the main crotch (t > 0.78) so the trunk merges organically into boughs!
      float crownNeck = 1.f - 0.68f * ease(0.76f, 1.0f, t);
      trunkRad.push_back(std::max(0.08f, baseR * (0.50f + 0.50f * (1.f - t)) * flare * crownNeck));
    }
    tube(trunkPath, trunkRad, 22, 0.f, 0.30f, 9, 0.62f, hash01(seed + 1u), withScar);

    // 2. Sinuous, low-hugging flared surface roots wrapping smoothly into mossy soil/snow
    //    (low organic arch instead of steep spiky wedges!).
    int rootCount = leaning ? 6 : 8;
    for (int i = 0; i < rootCount; ++i) {
      float a = (float(i) + 0.30f * (hash01(seed + i * 17u) - 0.5f)) * 2.f * float(pi) / rootCount;
      V3 dir = radial(a), perp = radial(a + float(pi) * 0.5f);
      float reach = (2.1f + 1.35f * hash01(seed + i * 29u)) * (baseR / 0.92f);
      float bend = (hash01(seed + i * 43u) - 0.5f) * 0.95f;
      std::vector<V3> rp;
      std::vector<float> rr;
      for (int k = 0; k <= 8; ++k) {
        float t = float(k) / 8.f;
        // Hug the ground smoothly from a gentle root shoulder (0.95m) down below soil (-0.38m).
        float y = 0.95f * std::pow(1.f - t, 2.9f) + 0.12f * std::sin(t * float(pi)) * (1.f - t) - 0.38f * std::pow(t, 1.4f);
        V3 pt = dir * (baseR * 0.42f + reach * t) + perp * (bend * std::sin(t * float(pi) * 1.15f) * reach * 0.36f);
        pt.y = y;
        rp.push_back(pt);
        rr.push_back(baseR * (0.30f * std::pow(1.f - t, 1.45f) + 0.032f));
      }
      tube(rp, rr, 8, 0.f, 0.08f, 5, 0.54f, hash01(seed + i * 51u));
    }

    // 3. Lush bright-emerald epiphytic fern rosettes bursting visibly out of the main trunk forks!
    auto addCrotchFern = [&](V3 anchor, float scaleF, uint32_t fSeed, int fronds) {
      for (int f = 0; f < fronds; ++f) {
        float fa = float(f) * 2.39996f + hash01(fSeed + f * 7u);
        float elev = 0.28f + 0.62f * hash01(fSeed + f * 11u);
        V3 fDir = unit(radial(fa) * 0.92f + V3{0.f, elev, 0.f});
        pleatedLeafCard(anchor + radial(fa) * (baseR * 0.48f), fDir, {0, 1, 0},
                        (1.85f + 0.95f * hash01(fSeed + f * 13u)) * scaleF,
                        0.62f * scaleF, 0.36f, 7.f,
                        0.88f, 0.45f, hash01(fSeed + f * 19u));
      }
    };
    addCrotchFern(trunkPath[rings - 6], 1.24f, seed + 700u, 18);
    addCrotchFern(trunkPath[rings - 4], 1.08f, seed + 800u, 14);

    // Helper: finely tapered 3rd-order + 4th-order hardwood winter twig forks (closed 0.004m tips!).
    auto addTwigFork = [&](V3 origin, V3 baseDir, float len, float r0, uint32_t tSeed, int depth) {
      V3 d = unit(baseDir);
      V3 side = cross({0, 1, 0}, d);
      if (dot(side, side) < 1e-4f) side = {1, 0, 0};
      side = unit(side);
      V3 upL = unit(cross(d, side));
      V3 p1 = origin + d * (len * 0.48f) + side * ((hash01(tSeed + 1u) - 0.5f) * len * 0.24f) +
              upL * (len * (0.08f + 0.16f * hash01(tSeed + 2u)));
      V3 p2 = origin + d * len + side * ((hash01(tSeed + 3u) - 0.5f) * len * 0.36f) +
              upL * (len * (0.14f + 0.24f * hash01(tSeed + 4u)));
      tube({origin, p1, p2}, {r0, r0 * 0.52f, 0.0045f}, 4, 0.f, 0.f, 4, 0.76f, hash01(tSeed + 5u));
      if (depth > 0) {
        for (int tw = 0; tw < 3; ++tw) {
          float sgn = tw == 0 ? -1.f : (tw == 1 ? 1.f : (hash01(tSeed + 41u) > 0.5f ? 0.65f : -0.65f));
          V3 startPt = tw == 0 ? p1 : (tw == 1 ? (p1 * 0.45f + p2 * 0.55f) : (p1 * 0.20f + p2 * 0.80f));
          V3 tDir = unit(d * 0.72f + side * (sgn * (0.42f + 0.32f * hash01(tSeed + 11u + tw * 7u))) +
                         V3{0.f, 0.26f + 0.28f * hash01(tSeed + 19u + tw * 7u), 0.f});
          float subLen = len * (0.48f + 0.26f * hash01(tSeed + 23u + tw * 7u));
          V3 subMid = startPt + tDir * (subLen * 0.52f) + V3{0.f, subLen * 0.12f, 0.f};
          V3 subTip = startPt + tDir * subLen + V3{0.f, subLen * 0.20f, 0.f};
          tube({startPt, subMid, subTip}, {r0 * 0.44f, r0 * 0.20f, 0.0032f}, 3, 0.f, 0.f, 3,
               0.82f, hash01(tSeed + 31u + tw));
        }
      }
    };

    // 4. Primary gnarled ascending boughs -> tapered secondary limbs -> fine 3rd/4th-order twigs
    //    -> sculptural tiered honey-gold pleated umbrella fan-leaf crowns!
    int boughCount = leaning ? 5 : 6;
    for (int b = 0; b < boughCount; ++b) {
      bool isLeader = (b == boughCount - 1);
      float a = float(b) * (2.f * float(pi) / std::max(1, boughCount - 1)) + 0.32f * hash01(seed + b * 31u);
      float attachT = isLeader ? 0.96f : (0.68f + 0.24f * (float(b) / std::max(1, boughCount - 1)));
      int idx = std::clamp(int(attachT * rings), 12, rings);
      V3 start = trunkPath[idx];
      V3 out = radial(a);
      V3 perp = radial(a + float(pi) * 0.5f);
      // Compact architectural umbrella spread (lets hero trees breathe cleanly against blue sky!).
      float spread = (leaning ? 2.8f : 3.5f) + 1.35f * hash01(seed + b * 37u);
      float lift = (leaning ? 3.5f : 3.9f) + 1.85f * hash01(seed + b * 41u);
      if (isLeader) {
        spread = 0.55f;
        lift = leaning ? 5.2f : 6.0f;
      }
      float bend = (hash01(seed + b * 53u) - 0.5f) * 0.75f;
      V3 p1 = start + out * (spread * 0.28f) + perp * (bend * 0.35f) + V3{0.f, lift * 0.34f, 0.f};
      V3 p2 = start + out * (spread * 0.62f) + perp * (bend * 0.60f) + V3{0.f, lift * 0.68f, 0.f};
      V3 p3 = start + out * (spread * 0.88f) + perp * (bend * 0.45f) + V3{0.f, lift * 0.90f, 0.f};
      V3 tip = start + out * spread + perp * (bend * 0.25f) + V3{0.f, lift, 0.f};
      float bRad = isLeader ? baseR * 0.34f : baseR * (0.31f - 0.018f * b);
      tube({start, p1, p2, p3, tip},
           {bRad, bRad * 0.70f, bRad * 0.42f, bRad * 0.20f, 0.024f},
           7, 0.f, 0.06f, 5, 0.68f, hash01(seed + b * 47u));

      // Fine terminal leader twig fork right at the primary bough tip!
      addTwigFork(tip, unit(tip - p3 + V3{0, 0.35f, 0}), 1.25f + 0.60f * hash01(seed + b * 61u),
                  0.024f, seed + b * 401u, 1);

      // Secondary sub-branches + 3rd/4th-order twigs + tiered pleated umbrella fan leaves!
      int subCount = isLeader ? 6 : 4;
      for (int s = 0; s < subCount; ++s) {
        float st = 0.34f + 0.62f * (float(s) / std::max(1, subCount - 1));
        V3 sRoot = st < 0.5f ? (start * (1.f - 2.f * st) + p2 * (2.f * st))
                             : (p2 * (2.f - 2.f * st) + tip * (2.f * st - 1.f));
        float sa = isLeader ? (float(s) * 2.f * float(pi) / subCount + 0.4f)
                            : (a + (s - 1.5f) * 0.72f + 0.24f * (hash01(seed + b * 83u + s * 19u) - 0.5f));
        float sLen = (isLeader ? 2.45f : 1.50f) + 0.95f * hash01(seed + b * 97u + s * 23u);
        float sLift = (isLeader ? 1.25f : 1.05f) + 1.05f * hash01(seed + b * 101u + s * 29u);
        V3 sDir = radial(sa);
        V3 sMid = sRoot + sDir * (sLen * 0.54f) + V3{0.f, sLift * 0.62f, 0.f};
        V3 sTip = sRoot + sDir * sLen + V3{0.f, sLift, 0.f};
        float sR0 = bRad * (0.34f - 0.035f * s);
        tube({sRoot, sMid, sTip}, {sR0, sR0 * 0.48f, 0.015f},
             5, 0.f, 0.f, 4, 0.74f, hash01(seed + s * 13u));

        // 3rd- and 4th-order finely tapered twigs sprouting along and at the tip of every sub-branch!
        for (int tw = 0; tw < 2; ++tw) {
          float tAng = sa + (tw == 0 ? -0.58f : 0.58f) + 0.25f * (hash01(seed + b * 131u + s * 37u + tw) - 0.5f);
          V3 twBase = tw == 0 ? sMid : sTip;
          V3 twDir = unit(radial(tAng) * 0.85f + V3{0.f, 0.42f + 0.25f * hash01(seed + b * 149u + s * 41u + tw), 0.f});
          addTwigFork(twBase, twDir, 0.95f + 0.60f * hash01(seed + b * 163u + s * 43u + tw),
                      tw == 0 ? sR0 * 0.42f : 0.016f, seed + b * 509u + s * 67u + tw * 19u, 1);
        }

        // Bold, dramatic tiered pleated honey-gold umbrella fan-leaf dome!
        int leafCount = isLeader ? 20 : 12;
        for (int lf = 0; lf < leafCount; ++lf) {
          float la = float(lf) * 2.39996f + hash01(seed + b * 211u + s * 37u + lf * 7u);
          float tier = float(lf) / float(leafCount); // 0 = outer lower skirt, 1 = sunlit upper dome cap
          float pitch = -0.26f + 0.48f * tier;
          V3 lDir = unit(radial(la) * std::cos(pitch) + V3{0.f, std::sin(pitch), 0.f});
          V3 lPos = sTip + radial(la) * (0.16f + 0.72f * (1.f - tier)) +
                    V3{0.f, -0.24f + 1.24f * tier, 0.f};
          float lLen = (isLeader ? 2.05f : 1.52f) * (0.76f + 0.44f * (1.f - tier)) *
                       (0.88f + 0.24f * hash01(seed + lf * 43u + s * 11u));
          float lWid = lLen * 0.95f;
          float droop = 0.30f + 0.24f * (1.f - tier);
          float tint = hash01(seed + b * 317u + s * 59u + lf * 17u);
          pleatedLeafCard(lPos, lDir, {0, 1, 0}, lLen, lWid, droop, 2.f,
                          0.52f + 0.46f * tier, 0.55f, tint);
        }
      }
      // Crown dome apex umbrella rosette on the central leader matching the target's iconic layered top!
      if (isLeader) {
        for (int lf = 0; lf < 26; ++lf) {
          float la = float(lf) * 2.39996f + hash01(seed + lf * 13u);
          float tier = float(lf) / 26.f;
          float pitch = -0.22f + 0.34f * tier;
          V3 lDir = unit(radial(la) * std::cos(pitch) + V3{0.f, std::sin(pitch), 0.f});
          V3 lPos = tip + radial(la) * (0.04f + 1.25f * (1.f - tier)) +
                    V3{0.f, 0.15f + 1.85f * tier, 0.f};
          float lLen = (2.55f - 0.72f * tier) * (0.90f + 0.20f * hash01(seed + lf * 29u));
          pleatedLeafCard(lPos, lDir, {0, 1, 0}, lLen, lLen * 0.96f, 0.34f - 0.10f * tier, 2.f,
                          0.62f + 0.38f * tier, 0.50f, hash01(seed + lf * 53u));
        }
      }
    }
  }

  // Young 4.5 m autumn woodland sapling with slender finely tapered twigs & crisp leaf cards.
  void buildSapling(uint32_t seed) {
    tube({{0, -0.25f, 0}, {0.06f, 1.4f, -0.04f}, {-0.05f, 3.0f, 0.06f}, {0.04f, 4.45f, 0.0f}},
         {0.15f, 0.088f, 0.044f, 0.005f}, 8, 0.f, 0.16f, 6, 0.58f, hash01(seed));
    for (int i = 0; i < 12; ++i) {
      float t = 0.34f + 0.62f * (float(i) / 11.f);
      float a = float(i) * 2.39996f + hash01(seed + i * 13u);
      V3 root{0.f, t * 4.2f, 0.f};
      float len = (1.30f - 0.68f * t) * (0.8f + 0.4f * hash01(seed + i * 29u));
      V3 mid = root + radial(a) * (len * 0.52f) + V3{0.f, 0.22f * len, 0.f};
      V3 tip = root + radial(a) * len + V3{0.f, 0.42f * len, 0.f};
      tube({root, mid, tip}, {0.028f, 0.014f, 0.004f}, 4, 0.f, 0.f, 4, 0.72f, hash01(seed + i));
      // Fine lateral twig fork on each sapling branch for realistic bare winter silhouette!
      V3 twigTip = mid + radial(a + (i % 2 ? 0.62f : -0.62f)) * (len * 0.48f) + V3{0.f, 0.24f * len, 0.f};
      tube({mid, twigTip}, {0.012f, 0.003f}, 3, 0.f, 0.f, 3, 0.78f, hash01(seed + i * 31u));
      for (int k = 0; k < 5; ++k) {
        float u = 0.42f + 0.58f * (float(k) / 4.f);
        float la = a + (k % 2 ? 0.65f : -0.65f);
        V3 p = root * (1.f - u) + tip * u;
        pleatedLeafCard(p, unit(radial(la) + V3{0.f, 0.25f, 0.f}), {0, 1, 0},
                        0.46f + 0.22f * hash01(seed + i * 71u + k * 7u), 0.36f, 0.28f,
                        2.f, 0.65f + 0.30f * t, 0.6f, hash01(seed + i * 97u + k * 11u));
      }
    }
  }

  // Real 3D Northern Highland Spruce / Conifer (~20 m canonical) with 17 whorls
  // of drooping branches, ~400 crisp alpha-cutout pine-needle spray cards, and cones!
  void buildSpruce(uint32_t seed) {
    float H = 20.0f;
    // Straight rough dark-bark tapering trunk.
    std::vector<V3> spine;
    std::vector<float> rad;
    for (int i = 0; i <= 14; ++i) {
      float t = float(i) / 14.f;
      spine.push_back({0.18f * std::sin(t * 2.4f + float(seed)), -0.7f + t * (H + 0.7f),
                       0.14f * std::cos(t * 2.1f + float(seed))});
      float flare = 1.f + 0.55f * std::pow(1.f - t, 5.f);
      rad.push_back(0.54f * std::pow(1.f - 0.92f * t, 0.85f) * flare);
    }
    tube(spine, rad, 12, 3.f, 0.14f, 6, 0.40f, hash01(seed + 3u));

    // Lower deadwood stubs for crisp spruce authenticity.
    for (int d = 0; d < 6; ++d) {
      float t = 0.08f + 0.08f * (float(d) / 5.f);
      float a = float(d) * 2.39996f + hash01(seed + d * 19u);
      V3 root{0, t * H, 0};
      V3 tip = root + radial(a) * (0.9f + 0.6f * hash01(seed + d * 23u)) + V3{0, -0.25f, 0};
      tube({root, tip}, {0.065f, 0.015f}, 4, 3.f, 0.f, 4, 0.45f, 0.3f);
    }

    // 26 sweeping tiered whorls with lush full boreal conifer silhouettes (zero comb/ladder gaps at distance!).
    constexpr int whorls = 26;
    for (int w = 0; w < whorls; ++w) {
      float wt = float(w) / float(whorls - 1); // 0 = lowest bough (~3.2m), 1 = spire top (~19.8m)
      float y = 3.2f + wt * (H - 3.4f);
      // Crisp conical pointed boreal conifer silhouette with organic tier-to-tier arm protrusion!
      float tierRhythm = (w % 2 == 0) ? 1.04f : 0.91f;
      float boughR = 4.65f * std::pow(1.f - 0.89f * wt, 1.04f) * tierRhythm;
      int branches = w < 14 ? 7 : 6;
      float phase = float(w) * 1.13f + hash01(seed + w * 29u) * 2.f;

      for (int b = 0; b < branches; ++b) {
        float a = phase + float(b) * (2.f * float(pi) / branches) + 0.24f * (hash01(seed + w * 71u + b * 17u) - 0.5f);
        float len = boughR * (0.80f + 0.36f * hash01(seed + w * 83u + b * 19u));
        V3 out = radial(a);
        float droop = (0.48f - 0.26f * wt) * len;
        V3 root{0.f, y, 0.f};
        V3 mid = root + out * (len * 0.56f) + V3{0.f, -droop * 0.68f, 0.f};
        V3 tip = root + out * len + V3{0.f, -droop + 0.14f * len * (0.25f + wt), 0.f};
        tube({root, mid, tip}, {0.095f * (1.f - 0.65f * wt), 0.048f * (1.f - 0.65f * wt), 0.015f},
             4, 3.f, 0.f, 4, 0.42f + 0.38f * wt, 0.5f);

        // Fan crisp feathered pine-needle bough sprays along the drooping branch!
        int sprays = 4;
        for (int s = 0; s < sprays; ++s) {
          float u = 0.16f + 0.84f * (float(s) / float(std::max(1, sprays - 1)));
          V3 pt = root * ((1.f - u) * (1.f - u)) + mid * (2.f * (1.f - u) * u) + tip * (u * u);
          float sprayLen = (1.68f + 1.12f * (1.f - wt)) * (0.78f + 0.32f * u);
          float sprayWid = sprayLen * 0.78f;
          float tint = hash01(seed + w * 311u + b * 43u + s * 13u);
          V3 bDir = unit(out * 0.88f + V3{0.f, -0.40f * (1.f - wt) + 0.14f * u, 0.f});
          needleSprayCard(pt, bDir, {0, 1, 0}, sprayLen, sprayWid, 0.32f, 0.f,
                          0.38f + 0.58f * wt * (0.45f + 0.55f * u), tint);
          if (s > 0) {
            for (float side : {-1.f, 1.f}) {
              V3 wDir = unit(radial(a + side * 0.50f) * 0.86f + V3{0.f, -0.32f * (1.f - wt), 0.f});
              needleSprayCard(pt, wDir, {0, 1, 0}, sprayLen * 0.84f, sprayWid * 0.76f,
                              0.28f, side * 0.40f, 0.36f + 0.56f * wt, tint);
            }
          }
        }
        // Dark russet-crimson hanging cones clustered near the upper spruce trunk.
        if (w >= 13 && w <= 20 && (b % 2 == 0)) {
          V3 cTop = root + out * (len * 0.32f) + V3{0, -0.12f, 0};
          tube({cTop, cTop + V3{0, -0.26f, 0}, cTop + V3{0, -0.54f, 0}, cTop + V3{0, -0.70f, 0}},
               {0.030f, 0.115f, 0.095f, 0.018f}, 5, 5.f, 0.f, 4, 0.56f, hash01(seed + w * 19u + b));
        }
      }
    }
    // Pointed feathery spire crown tip.
    for (int k = 0; k < 4; ++k) {
      float a = float(k) * float(pi) * 0.5f;
      needleSprayCard({0, H - 1.2f, 0}, unit(radial(a) * 0.22f + V3{0, 1, 0}), radial(a + 1.57f),
                      1.75f, 0.92f, 0.06f, 0.f, 0.92f, hash01(seed + k * 7u));
    }
  }

  // Tall straight silvery birch / pale ash trunk with high golden-amber autumn crown
  // and finely tapered 3rd-order winter twigs (iconic backdrop behind hollow nurse log!).
  void buildBirchTree(uint32_t seed) {
    float H = 18.0f;
    float baseR = 0.28f + 0.08f * hash01(seed + 1u);
    std::vector<V3> spine;
    std::vector<float> rad;
    for (int i = 0; i <= 14; ++i) {
      float t = float(i) / 14.f;
      spine.push_back({0.25f * std::sin(t * 2.8f + float(seed)), -0.5f + t * (H + 0.5f),
                       0.22f * std::cos(t * 2.3f + float(seed))});
      rad.push_back(std::max(0.008f, baseR * std::pow(1.f - 0.96f * t, 0.85f) *
                                         (1.f + 0.35f * std::pow(1.f - t, 4.f))));
    }
    tube(spine, rad, 12, 6.f, 0.04f, 4, 0.60f, hash01(seed + 5u));

    // Slender ascending branches + finely tapered secondary twigs + dappled golden autumn foliage
    // starting low enough (t = 0.22) to frame dappled golden canopies behind the woodland-floor birch trunks!
    for (int b = 0; b < 16; ++b) {
      float t = 0.22f + 0.74f * (float(b) / 15.f);
      float a = float(b) * 2.39996f + hash01(seed + b * 23u);
      V3 root = spine[std::clamp(int(t * 14), 3, 14)];
      float len = (3.3f - 1.55f * t) * (0.75f + 0.45f * hash01(seed + b * 31u));
      V3 mid = root + radial(a) * (len * 0.52f) + V3{0, len * 0.38f, 0};
      V3 tip = root + radial(a) * len + V3{0, len * 0.58f, 0};
      tube({root, mid, tip}, {baseR * 0.24f, baseR * 0.11f, 0.006f}, 5, 6.f, 0.f, 4, 0.74f, 0.5f);
      // 2 finely tapered lateral twigs per birch limb for realistic winter silhouette!
      for (int tw = 0; tw < 2; ++tw) {
        V3 tStart = tw == 0 ? mid : (mid * 0.4f + tip * 0.6f);
        float ta = a + (tw == 0 ? -0.55f : 0.55f);
        float tLen = len * (0.45f + 0.20f * hash01(seed + b * 61u + tw));
        V3 tEnd = tStart + radial(ta) * tLen + V3{0, tLen * 0.42f, 0};
        tube({tStart, (tStart + tEnd) * 0.5f + V3{0, 0.14f, 0}, tEnd},
             {baseR * 0.09f, baseR * 0.045f, 0.004f}, 3, 6.f, 0.f, 3, 0.78f, 0.5f);
      }
      for (int lf = 0; lf < 7; ++lf) {
        float u = 0.35f + 0.65f * (float(lf) / 6.f);
        V3 p = root * ((1.f - u) * (1.f - u)) + mid * (2.f * (1.f - u) * u) + tip * (u * u);
        float la = a + (lf - 3.f) * 0.58f;
        pleatedLeafCard(p, unit(radial(la) * 0.85f + V3{0, 0.32f, 0}), {0, 1, 0},
                        1.05f + 0.45f * hash01(seed + b * 73u + lf * 11u), 0.76f, 0.35f,
                        2.f, 0.62f + 0.35f * t, 0.65f, hash01(seed + b * 97u + lf * 17u));
      }
    }
  }

  // Dense 3D pile of 108 individually curled/angled fallen autumn leaves!
  void buildFallenLeafPatch(uint32_t seed) {
    constexpr int count = 108;
    for (int i = 0; i < count; ++i) {
      float a = float(i) * 2.39996f + 0.45f * hash01(seed + i * 11u);
      float dist = 1.65f * std::sqrt(hash01(seed + i * 17u));
      V3 foot{std::cos(a) * dist, 0.008f + 0.056f * hash01(seed + i * 23u), std::sin(a) * dist};
      float yaw = hash01(seed + i * 29u) * 2.f * float(pi);
      float pitch = (hash01(seed + i * 31u) - 0.35f) * 0.62f;
      float roll = (hash01(seed + i * 37u) - 0.5f) * 0.75f;
      float len = 0.12f + 0.17f * hash01(seed + i * 41u);
      float wid = len * (0.72f + 0.40f * hash01(seed + i * 43u));
      float curl = 0.18f + 0.36f * hash01(seed + i * 47u);

      V3 fwd{std::cos(yaw) * std::cos(pitch), std::sin(pitch), std::sin(yaw) * std::cos(pitch)};
      V3 side0{-std::sin(yaw), 0.f, std::cos(yaw)};
      V3 up0 = cross(fwd, side0);
      V3 side = unit(side0 * std::cos(roll) + up0 * std::sin(roll));
      V3 up = unit(cross(side, fwd));

      uint32_t base = uint32_t(vertices.size());
      float tint = hash01(seed + i * 53u);
      float ao = 0.34f + 0.58f * std::clamp(foot.y / 0.058f, 0.f, 1.f);
      // 3x3 curved leaf mesh (8 tris) for genuine 3D curl & sunlit specular edge glints.
      for (int r = 0; r <= 2; ++r) {
        float v = float(r) * 0.5f;
        float arch = std::sin(v * float(pi)) * len * curl;
        for (int c = 0; c <= 2; ++c) {
          float s = float(c) - 1.f;
          float u = float(c) * 0.5f;
          float cup = std::abs(s) * wid * (0.14f + 0.20f * curl);
          V3 p = foot + fwd * ((v - 0.5f) * len) + side * (s * wid * 0.5f) + up * (arch + cup);
          V3 n = unit(up - side * (s * 0.45f) - fwd * ((v - 0.5f) * curl * 2.2f));
          vertices.push_back({p, n, {u, v, 9.f}, {ao * (0.72f + 0.28f * v), 0.05f, tint}});
          if (r > 0 && c > 0) {
            uint32_t q = base + uint32_t(r * 3 + c);
            quad(q - 4, q - 3, q, q - 1);
          }
        }
      }
    }
  }

  // Single high-detail macro delicate papery fallen autumn fan leaf for woodland-floor foreground.
  void buildHeroPleatedLeaf() {
    uint32_t base = uint32_t(vertices.size());
    constexpr int rows = 6, cols = 9;
    float len = 0.25f, wid = 0.28f;
    for (int j = 0; j <= rows; ++j) {
      float v = float(j) / rows;
      float arch = 0.022f * std::sin(v * float(pi)) - 0.012f * v * v;
      float w = wid * (0.14f + 0.86f * std::sin(std::pow(v, 0.58f) * float(pi) * 0.88f));
      for (int k = 0; k < cols; ++k) {
        float s = 2.f * float(k) / (cols - 1) - 1.f;
        float u = float(k) / (cols - 1);
        // Subtle natural papery undulations (ZERO heavy corrugated clam-shell zig-zags!).
        float pleat = 0.0042f * std::cos(s * float(pi) * 3.5f) * std::sin(v * float(pi) * 0.90f);
        float cup = 0.020f * s * s * v;
        V3 p{s * w * 0.5f, 0.012f + arch + cup + pleat, (v - 0.3f) * len};
        V3 n = unit({-s * 0.26f + 0.09f * std::sin(s * float(pi) * 3.5f), 1.f, -0.18f * (v - 0.5f)});
        vertices.push_back({p, n, {u, v, 9.f}, {0.64f + 0.34f * v, 0.f, 0.45f}});
        if (j > 0 && k > 0) {
          uint32_t q = base + uint32_t(j * cols + k);
          quad(q - cols - 1, q - cols, q, q - 1);
        }
      }
    }
  }

  // Macro 3D damp pine-needle & sparse organic weathered twig mat (~1.15 m diameter) for woodland-floor!
  void buildNeedleTwigPatch(uint32_t seed) {
    // 460 delicate fine criss-crossing 3D damp conifer needles resting low on dark humus!
    for (int i = 0; i < 460; ++i) {
      float a = float(i) * 2.39996f + 0.5f * hash01(seed + i * 7u);
      float rad = 0.64f * std::sqrt(hash01(seed + i * 11u));
      V3 foot{std::cos(a) * rad, 0.002f + 0.015f * hash01(seed + i * 13u), std::sin(a) * rad};
      float yaw = hash01(seed + i * 17u) * 2.f * float(pi);
      float tilt = (hash01(seed + i * 19u) - 0.46f) * 0.16f;
      float len = 0.044f + 0.056f * hash01(seed + i * 23u);
      float hw = 0.00105f + 0.00065f * hash01(seed + i * 29u);
      V3 fwd{std::cos(yaw) * std::cos(tilt), std::sin(tilt), std::sin(yaw) * std::cos(tilt)};
      V3 side{-std::sin(yaw), 0.f, std::cos(yaw)};
      V3 up = unit(cross(side, fwd));
      uint32_t base = uint32_t(vertices.size());
      float tint = hash01(seed + i * 37u);
      float ao = 0.28f + 0.68f * std::clamp(foot.y / 0.016f, 0.f, 1.f);
      V3 p0 = foot - fwd * (len * 0.5f);
      V3 p1 = foot + up * (len * 0.06f);
      V3 p2 = foot + fwd * (len * 0.5f);
      vertices.push_back({p0 - side * hw, up, {0, 0, 10.f}, {ao * 0.78f, 0.f, tint}});
      vertices.push_back({p0 + side * hw, up, {1, 0, 10.f}, {ao * 0.78f, 0.f, tint}});
      vertices.push_back({p1 - side * hw, up, {0, 0.5f, 10.f}, {ao, 0.f, tint}});
      vertices.push_back({p1 + side * hw, up, {1, 0.5f, 10.f}, {ao, 0.f, tint}});
      vertices.push_back({p2 - side * (hw * 0.28f), up, {0, 1, 10.f}, {ao * 0.88f, 0.f, tint}});
      vertices.push_back({p2 + side * (hw * 0.28f), up, {1, 1, 10.f}, {ao * 0.88f, 0.f, tint}});
      quad(base + 0, base + 1, base + 3, base + 2);
      quad(base + 2, base + 3, base + 5, base + 4);
    }
    // Only 2 slender organic weathered bark twigs per patch (eliminates Lincoln-log clutter!).
    for (int k = 0; k < 2; ++k) {
      float a = float(k) * 2.39996f + hash01(seed + k * 41u);
      float dist = 0.42f * std::sqrt(hash01(seed + k * 43u));
      V3 p0{std::cos(a) * dist, 0.005f + 0.010f * hash01(seed + k * 47u), std::sin(a) * dist};
      float yaw = hash01(seed + k * 53u) * 2.f * float(pi);
      float len = 0.14f + 0.22f * hash01(seed + k * 59u);
      V3 d = radial(yaw), s = radial(yaw + float(pi) * 0.5f);
      float bend1 = (hash01(seed + k * 61u) - 0.5f) * 0.08f;
      float bend2 = (hash01(seed + k * 67u) - 0.5f) * 0.11f;
      V3 p1 = p0 + d * (len * 0.32f) + s * bend1 + V3{0, 0.010f, 0};
      V3 p2 = p0 + d * (len * 0.68f) + s * (bend1 * 0.4f + bend2) + V3{0, 0.014f, 0};
      V3 p3 = p0 + d * len + s * (bend2 * 1.2f) + V3{0, 0.004f, 0};
      float r0 = (k == 0 ? 0.0052f : 0.0032f) + 0.0048f * hash01(seed + k * 71u);
      tube({p0, p1, p2, p3}, {r0, r0 * 0.86f, r0 * 0.54f, r0 * 0.20f}, 6, 11.f, 0.26f, 5, 0.42f, hash01(seed + k * 79u));
      if (k == 0) {
        V3 fork = p2 + d * (len * 0.24f) + s * 0.085f + V3{0, 0.020f, 0};
        tube({p2, (p2 + fork) * 0.5f + V3{0, 0.006f, 0}, fork}, {r0 * 0.46f, r0 * 0.28f, r0 * 0.12f},
             4, 11.f, 0.18f, 4, 0.48f, hash01(seed + k * 83u));
      }
    }
    // 6 naturally scattered curled autumn leaves nestled among the dense pine needles!
    for (int i = 0; i < 6; ++i) {
      float a = float(i) * 2.39996f + hash01(seed + i * 97u);
      float rad = 0.58f * std::sqrt(hash01(seed + i * 101u));
      V3 foot{std::cos(a) * rad, 0.009f + 0.015f * hash01(seed + i * 103u), std::sin(a) * rad};
      float yaw = hash01(seed + i * 107u) * 2.f * float(pi);
      float len = 0.065f + 0.056f * hash01(seed + i * 109u);
      pleatedLeafCard(foot, unit(radial(yaw) + V3{0, 0.14f, 0}), {0, 1, 0},
                      len, len * 0.86f, 0.24f, 9.f, 0.54f + 0.38f * hash01(seed + i * 113u),
                      0.f, hash01(seed + i * 127u));
    }
  }

  // Soft, plush velvety 3D moss cushions (smooth organic rounded pillow lobes
  // without harsh rocky lumps — matching target's soft sunlit olive moss pillows!).
  // rows/secs drop for the LOD prototypes; the sculpted surface is identical.
  void buildVelvetMossCushion(uint32_t seed, int rows = 18, int secs = 36) {
    auto addLobe = [&](V3 ctr, float rx, float rz, float h, float ph) {
      uint32_t base = uint32_t(vertices.size());
      auto surfY = [&](float x, float z) {
        float r = std::hypot(x, z), a = std::atan2(z, x);
        float edge = 1.f + 0.15f * std::sin(3.f * a + ph) + 0.09f * std::cos(5.f * a - ph);
        float dome = std::max(0.f, 1.f - (r * r) / (edge * edge));
        // Soft pillowy botanical cushion undulations (zero crunchy rock ripples!).
        float billows = 0.88f + 0.12f * std::sin(3.4f * x + ph) * std::cos(3.4f * z) +
                        0.055f * std::sin(6.5f * z - 5.2f * x);
        return h * (std::pow(dome, 0.56f) * billows - 0.08f);
      };
      for (int j = 0; j <= rows; ++j) {
        for (int k = 0; k <= secs; ++k) {
          float a = 2.f * float(pi) * float(k % secs) / secs;
          float rr = float(j) / rows;
          rr *= 1.f + 0.15f * std::sin(3.f * a + ph) + 0.09f * std::cos(5.f * a - ph);
          float x = rr * std::cos(a), z = rr * std::sin(a);
          float y = surfY(x, z);
          V3 p = ctr + V3{x * rx, y, z * rz};
          V3 n = unit({(surfY(x - 0.02f, z) - surfY(x + 0.02f, z)) / (rx * 0.04f), 1.f,
                       (surfY(x, z - 0.02f) - surfY(x, z + 0.02f)) / (rz * 0.04f)});
          float crease = std::clamp(0.48f + 0.52f * (y / std::max(0.05f, h)), 0.34f, 1.f);
          float ao = (0.44f + 0.56f * (1.f - float(j) / rows)) * crease;
          vertices.push_back({p, n, {p.x * 2.2f, p.z * 2.2f, 12.f}, {ao, 0.f, hash01(seed)}});
          if (j > 0 && k > 0) {
            uint32_t q = base + uint32_t(j * (secs + 1) + k);
            quad(q - secs - 2, q - secs - 1, q, q - 1);
          }
        }
      }
    };
    addLobe({0, 0, 0}, 0.62f, 0.46f, 0.28f, 1.3f);
    addLobe({0.38f, -0.01f, 0.20f}, 0.44f, 0.36f, 0.23f, 3.7f);
    addLobe({-0.38f, -0.01f, -0.14f}, 0.42f, 0.34f, 0.22f, 0.4f);
    addLobe({0.12f, -0.012f, -0.26f}, 0.36f, 0.30f, 0.19f, 5.1f);
  }

  // Autumn copper-bronze fern tuft (9 arching crisp pinnate fronds).
  void buildAutumnFernTuft(uint32_t seed) {
    for (int i = 0; i < 9; ++i) {
      float a = float(i) * 2.39996f + 0.35f * hash01(seed + i * 13u);
      float len = 0.55f + 0.48f * hash01(seed + i * 19u);
      float lift = 0.48f + 0.34f * hash01(seed + i * 23u);
      V3 dir = unit(radial(a) + V3{0.f, lift, 0.f});
      pleatedLeafCard({0, -0.02f, 0}, dir, {0, 1, 0}, len, len * 0.44f, 0.46f,
                      8.f, 0.52f + 0.42f * hash01(seed + i * 29u), 0.55f, hash01(seed + i * 31u));
    }
  }

  // Tall dramatic framing cluster of smooth, gracefully arching papery golden-amber
  // lily/sedge blades with delicate longitudinal curvature & maroon lower petioles
  // (ZERO chunky corrugated-plastic zig-zag teeth — exact match to woodland-floor target!).
  void buildHeroAmberBlades(uint32_t seed) {
    struct BladeSpec { float yaw, reach, rise, drop, width; };
    constexpr BladeSpec specs[] = {
        {0.00f, 0.78f, 1.56f, 0.42f, 0.27f},
        {0.58f, 1.06f, 1.52f, 0.56f, 0.25f},
        {-0.56f, 0.92f, 1.60f, 0.48f, 0.26f},
        {1.32f, 0.88f, 1.32f, 0.52f, 0.22f},
        {-1.24f, 0.96f, 1.38f, 0.54f, 0.23f},
        {2.22f, 0.76f, 1.24f, 0.44f, 0.21f},
        {-2.26f, 0.72f, 1.18f, 0.42f, 0.20f},
        {0.22f, 0.48f, 1.06f, 0.16f, 0.23f},
    };
    int idxSpec = 0;
    for (const auto &bs : specs) {
      float a = bs.yaw + 0.10f * (hash01(seed + idxSpec * 17u) - 0.5f);
      V3 out = radial(a), across = radial(a + float(pi) * 0.5f);
      uint32_t base = uint32_t(vertices.size());
      constexpr int rows = 24, cols = 15;
      float tint = hash01(seed + idxSpec * 29u);
      for (int j = 0; j <= rows; ++j) {
        float t = float(j) / rows;
        float arch = std::sin(t * float(pi));
        // Tapered papery petiole widening smoothly into a graceful sword/lily blade tapering to a fine tip.
        float w = bs.width * (0.11f + 0.89f * std::pow(std::max(0.f, std::sin(std::pow(t, 0.74f) * float(pi))), 0.62f));
        V3 mid = out * (bs.reach * t) +
                 V3{0.f, -0.05f + bs.rise * (1.36f * t - 0.36f * t * t) - bs.drop * t * t * t, 0.f};
        V3 fwd = unit(out * bs.reach + V3{0.f, bs.rise * (1.36f - 0.72f * t) - 3.f * bs.drop * t * t, 0.f});
        V3 up = unit(cross(across, fwd));
        for (int k = 0; k < cols; ++k) {
          float s = 2.f * float(k) / (cols - 1) - 1.f;
          float u = float(k) / (cols - 1);
          // Smooth natural papery leaf cross-section: gentle V-keel midrib + soft edge curl (NO harsh accordion teeth!).
          float keel = (0.16f * s * s - 0.06f * std::exp(-s * s * 10.f)) * w;
          float edgeWave = 0.0035f * std::sin(t * 9.5f + float(idxSpec) * 1.7f) * s * s * arch;
          V3 p = mid + across * (s * w * 0.5f) + up * (keel + edgeWave);
          V3 n = unit(up - across * (s * 0.32f));
          vertices.push_back({p, n, {u, t, 13.f}, {0.34f + 0.66f * t, 0.45f * t * t, tint}});
          if (j > 0 && k > 0) {
            uint32_t q = base + uint32_t(j * cols + k);
            quad(q - cols - 1, q - cols, q, q - 1);
          }
        }
      }
      ++idxSpec;
    }
  }

  // Fine upright golden grass / sedge sprouts (center foreground of woodland-floor).
  void buildFineGrassTuft(uint32_t seed) {
    for (int i = 0; i < 30; ++i) {
      float a = float(i) * 2.39996f + hash01(seed + i * 7u);
      float rad = 0.13f * std::sqrt(hash01(seed + i * 11u));
      V3 foot{std::cos(a) * rad, -0.015f, std::sin(a) * rad};
      float h = 0.13f + 0.18f * hash01(seed + i * 13u);
      float reach = 0.08f + 0.16f * hash01(seed + i * 17u);
      float w0 = 0.011f + 0.008f * hash01(seed + i * 19u);
      V3 out = radial(a), side = radial(a + float(pi) * 0.5f);
      uint32_t base = uint32_t(vertices.size());
      float tint = hash01(seed + i * 23u);
      for (int j = 0; j <= 4; ++j) {
        float t = float(j) / 4.f;
        V3 p = foot + out * (reach * t * t) + V3{0.f, h * t - 0.045f * t * t * t, 0.f};
        float hw = w0 * (1.f - 0.88f * t);
        V3 n = unit(V3{0, 0.5f, 0} - out * 0.6f);
        vertices.push_back({p - side * hw, n, {0, t, 14.f}, {0.30f + 0.68f * t, 0.5f * t * t, tint}});
        vertices.push_back({p + side * hw, n, {1, t, 14.f}, {0.30f + 0.68f * t, 0.5f * t * t, tint}});
        if (j > 0) {
          uint32_t q = base + uint32_t(j * 2);
          quad(q - 2, q - 1, q + 1, q);
        }
      }
    }
  }

  // Delicate smooth curved 3-lobed woodland wood-sorrel / clover sprigs rising gracefully above the needles!
  void buildCloverPatch(uint32_t seed) {
    for (int i = 0; i < 6; ++i) {
      float a = float(i) * 2.39996f + hash01(seed + i * 13u);
      float r = 0.20f * std::sqrt(hash01(seed + i * 19u));
      float h = 0.022f + 0.024f * hash01(seed + i * 23u);
      V3 node{std::cos(a) * r, h, std::sin(a) * r};
      // Slender arching petiole stem rising organically from the humus
      tube({{node.x * 0.85f, -0.01f, node.z * 0.85f}, {node.x * 0.94f, h * 0.58f, node.z * 0.94f}, node},
           {0.0020f, 0.0015f, 0.0012f}, 4, 11.f, 0.f, 4, 0.42f, 0.2f);
      // 3 smooth, delicate cupped heart-shaped veined leaflets per stem
      for (int lf = 0; lf < 3; ++lf) {
        float la = a + float(lf) * 2.094f + 0.22f * (hash01(seed + i * 31u + lf) - 0.5f);
        V3 out = radial(la), side = radial(la + float(pi) * 0.5f);
        float len = 0.048f + 0.024f * hash01(seed + i * 37u + lf);
        float tiltY = 0.08f + 0.16f * hash01(seed + i * 47u + lf);
        uint32_t base = uint32_t(vertices.size());
        float tint = hash01(seed + i * 41u + lf);
        for (int j = 0; j <= 5; ++j) {
          float t = float(j) / 5.f;
          float wid = len * (0.12f + 0.96f * std::sin(std::pow(t, 0.72f) * float(pi) * 0.86f));
          for (int k = 0; k < 7; ++k) {
            float s = 2.f * float(k) / 6.f - 1.f;
            float notch = -0.18f * len * std::pow(t, 3.0f) * std::exp(-s * s * 6.0f);
            float midrib = -0.05f * len * (1.f - s * s) * std::sin(t * float(pi));
            float droop = 0.14f * std::sin(t * float(pi)) - 0.16f * t * t;
            V3 p = node + out * (len * t + notch) + side * (s * wid * 0.54f) +
                   V3{0.f, len * (tiltY * t + droop + 0.12f * s * s * t) + midrib, 0.f};
            V3 n = unit(V3{0, 1, 0} - side * (s * 0.30f) + out * (0.20f * t - 0.08f));
            vertices.push_back({p, n, {(s + 1.f) * 0.5f, t, 15.f}, {0.58f + 0.42f * t, 0.2f * t, tint}});
            if (j > 0 && k > 0) {
              uint32_t q = base + uint32_t(j * 7 + k);
              quad(q - 8, q - 7, q, q - 1);
            }
          }
        }
      }
    }
  }

  // Substantial sculpted angular granite stream boulders with lush moss crowns!
  void buildMossyRiverCobble(uint32_t seed, int rings = 10, int secs = 18) {
    auto addStone = [&](V3 ctr, V3 rad, float ph) {
      uint32_t base = uint32_t(vertices.size());
      auto surfPt = [&](float polar, float a) {
        float sp = std::sin(polar), cp = std::cos(polar);
        V3 d{std::cos(a) * sp, -cp, std::sin(a) * sp};
        // Craggy granite planar facets + weathered flat moss-holding top shoulder!
        float facet1 = 0.14f * std::abs(std::sin(2.5f * a + ph)) * sp;
        float facet2 = 0.10f * std::cos(4.f * a - 2.f * polar + ph) * sp;
        float ledge = 0.06f * std::sin(6.f * polar + 3.f * a - ph);
        float fac = 0.90f + facet1 + facet2 + ledge;
        V3 p = ctr + V3{d.x * rad.x * fac, d.y * rad.y * fac, d.z * rad.z * fac};
        // Flatten underside slightly to seat firmly into creek bed, flatten crown slightly for moss cap.
        if (p.y < -rad.y * 0.40f) p.y = -rad.y * 0.40f;
        return p;
      };
      for (int j = 0; j <= rings; ++j) {
        float polar = float(pi) * float(j) / rings;
        for (int k = 0; k <= secs; ++k) {
          float a = 2.f * float(pi) * float(k % secs) / secs;
          V3 p = surfPt(polar, a);
          V3 pa = surfPt(polar, a + 0.04f) - surfPt(polar, a - 0.04f);
          V3 pb = surfPt(std::min(float(pi) - 0.01f, polar + 0.04f), a) -
                  surfPt(std::max(0.01f, polar - 0.04f), a);
          V3 n = cross(pb, pa);
          if (dot(n, n) < 1e-6f) n = {0, polar < float(pi) * 0.5f ? -1.f : 1.f, 0};
          else n = unit(n);
          // Ensure outward orientation matching sphere normal
          if (dot(n, p - ctr) < 0.f) n = n * -1.f;
          float ao = std::clamp(0.46f + 0.54f * (0.5f + 0.5f * n.y), 0.30f, 1.f);
          vertices.push_back({p, n, {p.x * 1.3f, p.z * 1.3f, 16.f}, {ao, 0.f, hash01(seed + uint32_t(ph * 17.f))}});
          if (j > 0 && k > 0) {
            uint32_t q = base + uint32_t(j * (secs + 1) + k);
            // Outward CCW winding so gl_FrontFacing == true and normals point OUTWARD & UPWARD!
            quad(q - secs - 2, q - 1, q, q - secs - 1);
          }
        }
      }
    };
    addStone({0, 0.28f, 0}, {0.82f, 0.56f, 0.68f}, 1.2f);
    addStone({0.64f, 0.16f, 0.34f}, {0.48f, 0.36f, 0.42f}, 3.1f);
    addStone({-0.58f, 0.18f, -0.26f}, {0.52f, 0.38f, 0.40f}, 5.4f);
    addStone({-0.16f, 0.12f, 0.52f}, {0.38f, 0.26f, 0.34f}, 2.7f);
  }

  // Crisp, sharp, faceted snow-ridged alpine massif for far-right woodland-canopy horizon!
  // Uses sharp pyramidal arêtes + glacial couloirs + faceted ridge spurs (NEVER smooth cones!).
  void buildAlpinePeak(uint32_t seed) {
    uint32_t base = uint32_t(vertices.size());
    constexpr int nx = 96, nz = 48;
    auto ridged = [](float x, float z) {
      float s = 0.f, amp = 0.55f, freq = 1.f;
      for (int o = 0; o < 4; ++o) {
        float rx = x * freq, rz = z * freq;
        float w = 1.f - std::abs(std::sin(rx * 3.1f + rz * 1.9f) * std::cos(rx * 1.7f - rz * 2.8f));
        s += amp * w * w;
        float nx2 = rx * 0.78f - rz * 0.62f;
        float nz2 = rx * 0.62f + rz * 0.78f;
        x = nx2;
        z = nz2;
        freq *= 2.08f;
        amp *= 0.48f;
      }
      return s;
    };
    auto hAt = [&](float u, float v) {
      // u in [-1, 1] along horizon (left-to-right), v in [-1, 1] front-to-back.
      float envV = std::max(0.f, 1.f - v * v);
      // Left-center sweeping faceted snow-ridged shoulder (matching target horizon left of horn!).
      float d1x = std::abs(u + 0.30f) * 1.35f;
      float d1z = std::abs(v + 0.08f) * 1.45f;
      float p1 = 0.62f * std::pow(std::max(0.f, 1.f - std::max(d1x, d1z * 0.72f + d1x * 0.42f)), 1.35f);
      // Right iconic sharp faceted pyramidal alpine horn peak with razor-sharp radiating arêtes!
      float xu = (u - 0.44f) * 1.95f;
      float zv = (v - 0.04f) * 1.65f;
      float rad = std::hypot(xu, zv);
      float ang = std::atan2(zv, xu);
      // 4 crisp radiating alpine arête spurs giving concave triangular pyramid faces!
      float arete = 0.18f * std::pow(0.5f + 0.5f * std::cos(ang * 4.f + 0.65f), 2.2f);
      float p2 = 1.00f * std::pow(std::max(0.f, 1.f - rad * (1.f - arete)), 1.42f);
      // Sharp serrated ridgeline saddle connecting shoulder to horn peak!
      float ridgeLine = 0.38f * std::max(0.f, 1.f - std::abs(v - 0.14f * std::sin(u * 4.5f)) * 1.65f) *
                        std::max(0.f, 1.f - u * u * 0.92f);
      float baseH = std::max({p1, p2, ridgeLine}) * std::pow(envV, 0.55f);
      // Crisp glacial couloirs & sharp rocky facets carved along slopes!
      float rNoise = ridged(u * 3.4f + float(seed) * 0.01f, v * 3.4f);
      float couloir = std::abs(std::sin(u * 26.f + v * 11.f + rNoise * 2.4f));
      float h = baseH * (0.76f + 0.30f * rNoise + 0.08f * couloir) - 0.03f;
      return std::max(-0.06f, h);
    };
    for (int j = 0; j <= nz; ++j) {
      float v = 2.f * float(j) / nz - 1.f;
      for (int i = 0; i <= nx; ++i) {
        float u = 2.f * float(i) / nx - 1.f;
        float h = hAt(u, v);
        float du = 0.008f, dv = 0.012f;
        float hx = (hAt(u + du, v) - hAt(u - du, v)) / (2.f * du);
        float hz = (hAt(u, v + dv) - hAt(u, v - dv)) / (2.f * dv);
        V3 p{u * 1.15f, h * 0.38f, v * 0.52f};
        V3 n = unit({-hx * (0.38f / 1.15f), 1.f, -hz * (0.38f / 0.52f)});
        // Store elevation h in vUV.y, horizontal ridge coord in vUV.x, and ridge curvature hint in ao!
        float lap = h - 0.25f * (hAt(u + du * 2.f, v) + hAt(u - du * 2.f, v) +
                                 hAt(u, v + dv * 2.f) + hAt(u, v - dv * 2.f));
        float ridgeCrest = std::clamp(0.5f + lap * 28.f, 0.f, 1.f);
        vertices.push_back({p, n, {u, h, 17.f}, {ridgeCrest, 0.f, 0.5f}});
        if (j > 0 && i > 0) {
          uint32_t q = base + uint32_t(j * (nx + 1) + i);
          quad(q - nx - 2, q - nx - 1, q, q - 1);
        }
      }
    }
  }

  // Crisp glossy dark-purple/burgundy woodland blackberry bramble sprig with
  // slender thorny canes, clustered 3D drupelet berries, and fresh dark-green leaves!
  void buildBlackberrySprig(uint32_t seed) {
    auto addDrupelet = [&](V3 ctr, float rad, float tint) {
      uint32_t base = uint32_t(vertices.size());
      constexpr int rings = 4, secs = 6;
      for (int j = 0; j <= rings; ++j) {
        float th = float(pi) * float(j) / rings;
        float st = std::sin(th), ct = -std::cos(th);
        for (int k = 0; k <= secs; ++k) {
          float ph = 2.f * float(pi) * float(k % secs) / secs;
          V3 n{std::cos(ph) * st, ct, std::sin(ph) * st};
          V3 p = ctr + n * rad;
          vertices.push_back({p, n, {float(k) / secs, float(j) / rings, 18.f},
                              {0.68f + 0.32f * (0.5f + 0.5f * ct), 0.15f, tint}});
          if (j > 0 && k > 0) {
            uint32_t q = base + uint32_t(j * (secs + 1) + k);
            quad(q - secs - 2, q - 1, q, q - secs - 1);
          }
        }
      }
    };
    auto addBlackberry = [&](V3 pos, float scale, uint32_t bSeed) {
      // Compound aggregate berry: 14 glossy dark-purple/burgundy drupelets in an ovoid cluster!
      float tint = hash01(bSeed);
      for (int i = 0; i < 14; ++i) {
        float y = -0.85f + 1.70f * (float(i) / 13.f);
        float rRing = std::sqrt(std::max(0.04f, 1.f - y * y * 0.78f));
        float a = float(i) * 2.39996f + hash01(bSeed + i * 7u);
        V3 off{std::cos(a) * rRing * 0.015f * scale, y * 0.020f * scale, std::sin(a) * rRing * 0.015f * scale};
        addDrupelet(pos + off, (0.0072f + 0.0022f * hash01(bSeed + i * 13u)) * scale,
                    std::clamp(tint + 0.18f * (hash01(bSeed + i * 19u) - 0.5f), 0.f, 1.f));
      }
    };
    // 3 gracefully arching slender woody bramble canes bearing hanging blackberry clusters!
    for (int c = 0; c < 3; ++c) {
      float ca = float(c - 1) * 0.52f + 0.16f * (hash01(seed + c * 29u) - 0.5f);
      V3 out = radial(ca), side = radial(ca + float(pi) * 0.5f);
      float h = 0.46f + 0.18f * hash01(seed + c * 37u);
      float reach = 0.52f + 0.22f * hash01(seed + c * 41u);
      V3 p0{0, -0.02f, 0};
      V3 p1 = out * (reach * 0.28f) + V3{0, h * 0.54f, 0} + side * ((c - 1) * 0.08f);
      V3 p2 = out * (reach * 0.68f) + V3{0, h * 0.94f, 0} + side * ((c - 1) * 0.12f);
      V3 p3 = out * reach + V3{0, h * 0.62f, 0} + side * ((c - 1) * 0.16f);
      tube({p0, p1, p2, p3}, {0.0046f, 0.0036f, 0.0026f, 0.0015f}, 5, 11.f, 0.f, 4, 0.52f, hash01(seed + c * 47u));
      // 4 lateral berry-bearing pedicels along the upper arching cane!
      for (int k = 0; k < 4; ++k) {
        float u = 0.42f + 0.54f * (float(k) / 3.f);
        V3 anchor = u < 0.5f ? (p1 * (2.f - 2.f * u) + p2 * (2.f * u - 1.f))
                             : (p2 * (2.f - 2.f * u) + p3 * (2.f * u - 1.f));
        float sa = ca + (k % 2 ? 0.85f : -0.85f) + 0.25f * (hash01(seed + c * 61u + k) - 0.5f);
        V3 twigTip = anchor + radial(sa) * (0.09f + 0.06f * hash01(seed + c * 67u + k)) +
                     V3{0, 0.01f - 0.05f * hash01(seed + c * 71u + k), 0};
        tube({anchor, twigTip}, {0.0019f, 0.0012f}, 4, 11.f, 0.f, 3, 0.62f, 0.3f);
        addBlackberry(twigTip + V3{0, -0.018f, 0}, 1.00f + 0.32f * hash01(seed + c * 83u + k),
                      seed + c * 211u + k * 31u);
        if (k % 2 == 0) {
          addBlackberry(twigTip + radial(sa + 0.6f) * 0.042f + V3{0, -0.032f, 0},
                        0.82f + 0.26f * hash01(seed + c * 89u + k), seed + c * 307u + k * 43u);
        }
      }
    }
  }

  void buildAll() {
    auto add = [&](MeshKind k, auto fn) {
      uint32_t first = uint32_t(indices.size());
      fn();
      slices[k] = {first, uint32_t(indices.size()) - first};
    };
    add(FlutedAshA, [&] { buildFlutedAsh(107u, false, true); });
    add(FlutedAshB, [&] { buildFlutedAsh(283u, true, false); });
    add(FlutedAshSapling, [&] { buildSapling(419u); });
    add(SpruceA, [&] { buildSpruce(613u); });
    add(SpruceB, [&] { buildSpruce(857u); });
    add(BirchTree, [&] { buildBirchTree(991u); });
    add(FallenLeafPatch, [&] { buildFallenLeafPatch(1201u); });
    add(HeroPleatedLeaf, [&] { buildHeroPleatedLeaf(); });
    add(NeedleTwigPatch, [&] { buildNeedleTwigPatch(1453u); });
    add(VelvetMossCushion, [&] { buildVelvetMossCushion(1709u); });
    add(AutumnFernTuft, [&] { buildAutumnFernTuft(1933u); });
    add(HeroAmberBlades, [&] { buildHeroAmberBlades(2207u); });
    add(FineGrassTuft, [&] { buildFineGrassTuft(2503u); });
    add(CloverPatch, [&] { buildCloverPatch(2801u); });
    add(MossyRiverCobble, [&] { buildMossyRiverCobble(3109u); });
    add(AlpinePeak, [&] { buildAlpinePeak(3511u); });
    add(BlackberrySprig, [&] { buildBlackberrySprig(3881u); });
    buildLods();
  }

  // LOD prototypes for the dense undergrowth (LOD0 is the slice above).
  // Sculpted surfaces drop grid resolution; card clusters keep a coverage-
  // preserving subset of enlarged cards.
  std::array<std::array<MeshSlice, 3>, MeshKindCount> lods{};
  void buildLods() {
    for (int k = 0; k < MeshKindCount; ++k) lods[k][0] = slices[k];
    auto grid = [&](MeshKind k, int lod, auto fn) {
      uint32_t first = uint32_t(indices.size());
      fn();
      lods[k][lod] = {first, uint32_t(indices.size()) - first};
    };
    grid(VelvetMossCushion, 1, [&] { buildVelvetMossCushion(1709u, 11, 22); });
    grid(VelvetMossCushion, 2, [&] { buildVelvetMossCushion(1709u, 8, 16); });
    grid(MossyRiverCobble, 1, [&] { buildMossyRiverCobble(3109u, 7, 13); });
    grid(MossyRiverCobble, 2, [&] { buildMossyRiverCobble(3109u, 5, 9); });
    auto cards = [&](MeshKind k, uint32_t seed) {
      for (int lod = 1; lod <= 2; ++lod) {
        auto [first, count] = foliage_indirect::decimateComponents(
            vertices, indices, slices[k].firstIndex, slices[k].indexCount,
            lod == 1 ? 0.5f : 0.25f, lod == 1 ? 1.35f : 1.75f, seed + uint32_t(lod));
        lods[k][lod] = {first, count};
      }
    };
    cards(FallenLeafPatch, 41u);
    cards(NeedleTwigPatch, 43u);
    cards(FineGrassTuft, 47u);
  }
};

// ---- GLSL 460 Shaders (Scene, CSM Caster, and 3D Rocky Creek Water) ----

inline const std::string foliageVertexSource =
    std::string("#version 460 core\n") + foliage_indirect::visibleGLSL + R"GLSL(
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec3 inUVMat;
layout(location = 3) in vec3 inExtra;

struct Inst {
  vec4 relScale;
  vec4 rightPhase;
  vec4 upSnow;
  vec4 backAutumn;
  vec4 retainBiasPad;
};
layout(std430, binding = 0) readonly buffer Instances { Inst insts[]; };

uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir;
uniform float windTime, windStrength;

out vec3 vRel;
out vec3 vNormal;
out vec3 vLocalPos;
out vec3 vUp;
out vec2 vUV;
out float vAO;
out float vSnow;
out float vAutumn;
out float vRetain;
out float vTint;
out float vPhase;
out float vShadeBias;
out float vScar;
flat out int vMat;

void main() {
  Inst ins = insts[foliageInstance()];
  vec3 p = inPos * ins.relScale.w;
  int mat = int(inUVMat.z + 0.5);
  // Subtle organic wind sway on canopy leaves, needles, ferns, and tall blades.
  // For trunks (mat == 0), inExtra.y carries the smooth heartwood scar mask instead of flex!
  float flex = (mat == 0) ? 0.0 : inExtra.y;
  if (flex > 0.001 && windStrength > 0.001) {
    float ph = windTime * 1.8 + ins.rightPhase.w * 6.28318 + dot(inPos, vec3(0.7, 0.4, 0.6));
    float sway = windStrength * flex * (0.045 + 0.025 * sin(ph * 1.9));
    p.x += sin(ph) * sway;
    p.z += cos(ph * 0.83) * sway * 0.7;
  }
  mat3 basis = mat3(ins.rightPhase.xyz, ins.upSnow.xyz, ins.backAutumn.xyz);
  vec3 rel = cellOriginRel + ins.relScale.xyz + basis * p;
  vRel = rel;
  vNormal = normalize(basis * inNormal);
  vLocalPos = p;
  vUp = ins.upSnow.xyz;
  vUV = inUVMat.xy;
  vAO = inExtra.x;
  vSnow = ins.upSnow.w;
  vAutumn = ins.backAutumn.w;
  vRetain = ins.retainBiasPad.x;
  vShadeBias = ins.retainBiasPad.y;
  vTint = inExtra.z;
  vPhase = ins.rightPhase.w;
  vScar = (mat == 0) ? inExtra.y : 0.0;
  vMat = mat;
  gl_Position = projection * vec4(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir), 1.0);
}
)GLSL";

inline const std::string foliageCasterVertexSource =
    std::string("#version 460 core\n") + foliage_indirect::visibleGLSL + R"GLSL(
layout(location = 0) in vec3 inPos;
layout(location = 2) in vec3 inUVMat;
layout(location = 3) in vec3 inExtra;

struct Inst {
  vec4 relScale;
  vec4 rightPhase;
  vec4 upSnow;
  vec4 backAutumn;
  vec4 retainBiasPad;
};
layout(std430, binding = 0) readonly buffer Instances { Inst insts[]; };

uniform mat4 lightVP;
uniform float windTime, windStrength;

out vec2 vUV;
out float vRetain;
out float vTint;
out float vPhase;
out float vSnow;
flat out int vMat;

void main() {
  Inst ins = insts[foliageInstance()];
  vec3 p = inPos * ins.relScale.w;
  int mat = int(inUVMat.z + 0.5);
  float flex = (mat == 0) ? 0.0 : inExtra.y;
  if (flex > 0.001 && windStrength > 0.001) {
    float ph = windTime * 1.8 + ins.rightPhase.w * 6.28318 + dot(inPos, vec3(0.7, 0.4, 0.6));
    float sway = windStrength * flex * (0.045 + 0.025 * sin(ph * 1.9));
    p.x += sin(ph) * sway;
    p.z += cos(ph * 0.83) * sway * 0.7;
  }
  mat3 basis = mat3(ins.rightPhase.xyz, ins.upSnow.xyz, ins.backAutumn.xyz);
  vec3 rel = cellOriginRel + ins.relScale.xyz + basis * p;
  vUV = inUVMat.xy;
  vRetain = ins.retainBiasPad.x;
  vTint = inExtra.z;
  vPhase = ins.rightPhase.w;
  vSnow = ins.upSnow.w;
  vMat = mat;
  gl_Position = lightVP * vec4(rel, 1.0);
}
)GLSL";

inline const std::string foliageCasterFragmentSource = R"GLSL(#version 460 core
layout(binding = 0) uniform sampler2D leafColor;
layout(binding = 2) uniform sampler2D needleColor;
layout(binding = 4) uniform sampler2D fernColor;

in vec2 vUV;
in float vRetain;
in float vTint;
in float vPhase;
in float vSnow;
flat in int vMat;

void main() {
  if (vMat == 17) discard; // Distant alpine peaks never cast near shadows.
  if (vMat == 2) {
    if (vRetain <= 0.001 || fract(vTint * 13.71 + vPhase * 7.13) > vRetain) discard;
    if (texture(leafColor, vUV).a < 0.36) discard;
  } else if (vMat == 4) {
    if (texture(needleColor, vUV).a < 0.34) discard;
  } else if (vMat == 7 || vMat == 8) {
    if (vSnow > 0.42) discard;
    if (texture(fernColor, vUV).a < 0.34) discard;
  } else if (vMat == 9) {
    if (texture(leafColor, vUV).a < 0.36) discard;
  }
}
)GLSL";

inline const std::string foliageFragmentSource =
    std::string("#version 460 core\n") + gbuffer::outputs + pbrGLSL + skyProbeGLSL +
    shadowGLSL + farShadowGLSL + terrainLightGLSL + canopy::backlitGLSL +
    foliage_indirect::turfGLSL + R"GLSL(
layout(binding = 0) uniform sampler2D leafColor;
layout(binding = 1) uniform sampler2D leafNormal;
layout(binding = 2) uniform sampler2D needleColor;
layout(binding = 3) uniform sampler2D needleNormal;
layout(binding = 4) uniform sampler2D fernColor;
layout(binding = 5) uniform sampler2D birchColor;
layout(binding = 6) uniform sampler2D barkColor;
layout(binding = 7) uniform sampler2D barkNormal;
layout(binding = 8) uniform sampler2D mossColor;
layout(binding = 14) uniform sampler2D mossNormal;

uniform int hasBark, hasMoss;
uniform float rainWetness;

in vec3 vRel;
in vec3 vNormal;
in vec3 vLocalPos;
in vec3 vUp;
in vec2 vUV;
in float vAO;
in float vSnow;
in float vAutumn;
in float vRetain;
in float vTint;
in float vPhase;
in float vShadeBias;
in float vScar;
flat in int vMat;

layout(location = 0) out vec4 color;

float wlHash(vec3 p) {
  p = fract(p * vec3(0.1031, 0.1030, 0.0973));
  p += dot(p, p.yxz + 33.33);
  return fract((p.x + p.y) * p.z);
}
float wlNoise(vec3 p) {
  vec3 i = floor(p), f = p - i;
  f = f * f * (3.0 - 2.0 * f);
  const vec2 k = vec2(0.0, 1.0);
  float a = mix(mix(wlHash(i), wlHash(i + k.yxx), f.x),
                mix(wlHash(i + k.xyx), wlHash(i + k.yyx), f.x), f.y);
  float b = mix(mix(wlHash(i + k.xxy), wlHash(i + k.yxy), f.x),
                mix(wlHash(i + k.xyy), wlHash(i + k.yyy), f.x), f.y);
  return mix(a, b, f.z);
}

vec3 perturbFromMap(vec3 n, vec2 slope, vec2 uvDx, vec2 uvDy, vec3 dx, vec3 dy) {
  vec3 t = cross(dy, n) * uvDx.x + cross(n, dx) * uvDy.x;
  vec3 b = cross(dy, n) * uvDx.y + cross(n, dx) * uvDy.y;
  float inv = inversesqrt(max(max(dot(t, t), dot(b, b)), 1e-18));
  return normalize(n + (t * slope.x + b * slope.y) * inv);
}

void main() {
  vec2 uvDx = dFdx(vUV), uvDy = dFdy(vUV);
  vec3 dx = dFdx(vRel), dy = dFdy(vRel);

  // Alpha-cutout foliage & winter broadleaf/fern shedding.
  if (vMat == 2) {
    if (vRetain <= 0.001 || fract(vTint * 13.71 + vPhase * 7.13) > vRetain) discard;
    if (textureGrad(leafColor, vUV, uvDx, uvDy).a < 0.36) discard;
  } else if (vMat == 4) {
    if (textureGrad(needleColor, vUV, uvDx, uvDy).a < 0.34) discard;
  } else if (vMat == 7 || vMat == 8) {
    if (vSnow > 0.42) discard;
    if (textureGrad(fernColor, vUV, uvDx, uvDy).a < 0.34) discard;
  } else if (vMat == 9) {
    if (textureGrad(leafColor, vUV, uvDx, uvDy).a < 0.36) discard;
  }

  vec3 up = normalize(vUp);
  vec3 view = normalize(-vRel);
  vec3 flatN = normalize(vNormal);
  bool front = gl_FrontFacing;
  bool thinCard = (vMat == 2 || vMat == 4 || vMat == 7 || vMat == 8 ||
                   vMat == 9 || vMat == 13 || vMat == 14 || vMat == 15);
  if (!front && thinCard) flatN = -flatN;
  vec3 n = flatN;

  vec3 albedo = vec3(0.2);
  float rough = 0.86;
  float transmission = 0.0;
  vec3 sssTint = vec3(1.2, 0.9, 0.4);
  float ao = clamp(vAO, 0.24, 1.0);
  float sheen = 0.0;
  vec3 sheenColor = vec3(0.18, 0.24, 0.09);
  float barkRim = 0.0;
  float heartGlow = 0.0;

  if (vMat == 0) {
    // Pale weathered silvery-ash fluted bark + deep dark vertical fissures + mossy root flares!
    vec2 buv = vUV * vec2(0.55, 0.38);
    vec3 bRaw = hasBark != 0 ? textureGrad(barkColor, buv, uvDx * 0.55, uvDy * 0.38).rgb
                             : vec3(0.45, 0.44, 0.41);
    if (hasBark != 0) {
      vec2 rn = textureGrad(barkNormal, buv, uvDx * 0.55, uvDy * 0.38).rg * 2.0 - 1.0;
      n = perturbFromMap(n, rn * 1.38, uvDx * 0.55, uvDy * 0.38, dx, dy);
    }
    float lum = dot(bRaw, vec3(0.28, 0.58, 0.14));
    float barkRidge = smoothstep(0.12, 0.48, lum);
    float vertGrain = wlNoise(vec3(vUV.x * 16.0, vUV.y * 2.0, vPhase * 7.0));
    float paleMix = clamp(barkRidge * 0.72 + vertGrain * 0.36, 0.0, 1.0);
    // High-contrast weathered driftwood silvery-ash ridges contrasted with deep dark vertical fissures!
    vec3 deepFissure = vec3(0.052, 0.056, 0.060);
    vec3 paleSilverAsh = vec3(0.50, 0.49, 0.455);
    albedo = mix(deepFissure, paleSilverAsh, paleMix) * (0.88 + 0.22 * vTint);
    // Velvety dark olive-emerald moss gripping root flares and upward-facing bark shoulders.
    float lowFoot = 1.0 - smoothstep(0.25, 3.4, vLocalPos.y);
    float mNoise = wlNoise(vLocalPos * 0.95 + vPhase * 13.0);
    float mossMask = clamp((lowFoot * 0.88 + smoothstep(0.35, 0.82, dot(n, up)) * 0.48) *
                           smoothstep(0.28, 0.66, mNoise), 0.0, 1.0) * (1.0 - 0.85 * vSnow);
    vec3 mCol = hasMoss != 0 ? pow(texture(mossColor, vUV * 0.55).rgb, vec3(1.85)) * vec3(0.56, 0.76, 0.36)
                             : vec3(0.052, 0.115, 0.020);
    albedo = mix(albedo, mCol, mossMask * 0.88);
    rough = mix(0.84, 0.97, mossMask);
    barkRim = (1.0 - mossMask * 0.75) * 0.64;
    // Smooth organic vertical almond heartwood split (deep rich glowing burnt-amber interior!).
    if (vScar > 0.01) {
      float edgeWobble = 0.06 * (wlNoise(vLocalPos * 4.5) - 0.5);
      float scarMask = smoothstep(0.22, 0.50, vScar + edgeWobble);
      float darkLip = smoothstep(0.06, 0.28, vScar + edgeWobble) * (1.0 - scarMask);
      float grain = 0.55 + 0.45 * sin(vUV.x * 58.0 + 3.2 * wlNoise(vLocalPos * 3.8));
      vec3 amberWood = mix(vec3(0.26, 0.095, 0.016), vec3(0.74, 0.37, 0.062), grain);
      albedo *= (1.0 - 0.74 * darkLip);
      albedo = mix(albedo, amberWood, scarMask);
      rough = mix(rough, 0.58, scarMask);
      heartGlow = scarMask * 0.72;
      barkRim *= (1.0 - scarMask);
    }
    ao *= 0.68 + 0.32 * paleMix;
  } else if (vMat == 1) {
    // Exposed warm burnt-amber split heartwood inside fluted trunk scar.
    float grain = 0.60 + 0.40 * sin(vUV.x * 48.0 + 4.0 * wlNoise(vLocalPos * 3.5));
    albedo = mix(vec3(0.24, 0.088, 0.015), vec3(0.72, 0.35, 0.058), grain);
    rough = 0.60;
    heartGlow = 0.72;
  } else if (vMat == 2) {
    // Burnished golden-ochre / toasted honey-gold pleated broadleaf canopy card
    // (luminous sunlit ochre-gold tops + deep dark burgundy-mahogany undersides — ZERO burnt clay!).
    vec3 tex = textureGrad(leafColor, vUV, uvDx, uvDy).rgb;
    vec2 rn = textureGrad(leafNormal, vUV, uvDx, uvDy).rg * 2.0 - 1.0;
    n = perturbFromMap(n, rn * 0.48, uvDx, uvDy, dx, dy);
    vec3 summerGreen = vec3(0.065, 0.175, 0.040) * (0.55 + 0.65 * tex.g);
    vec3 winterDry = vec3(0.22, 0.145, 0.072) * (0.55 + 0.65 * tex.r);
    float tierLift = clamp(vAO * 0.62 + vTint * 0.38, 0.0, 1.0);
    vec3 warmOchre = mix(vec3(0.44, 0.355, 0.115), vec3(0.72, 0.595, 0.210), vTint);
    vec3 honeyParch = mix(vec3(0.76, 0.645, 0.245), vec3(0.94, 0.815, 0.355), tierLift);
    vec3 autCol = mix(warmOchre, honeyParch, smoothstep(0.14, 0.84, tierLift)) * (0.52 + 0.78 * tex);
    albedo = mix(mix(summerGreen, winterDry, smoothstep(0.05, 0.32, vSnow)), autCol, vAutumn);
    if (!front) {
      // Rich dark burgundy-mahogany shadowed undersides matching target umbrella domes!
      albedo = mix(albedo * vec3(0.40, 0.23, 0.16), vec3(0.078, 0.026, 0.020), 0.56 * vAutumn);
      rough = 0.74;
    } else {
      rough = 0.44;
    }
    transmission = 0.76;
    sssTint = mix(vec3(0.75, 1.15, 0.32), vec3(1.72, 1.32, 0.48), vAutumn);
  } else if (vMat == 3) {
    // Rough dark charcoal-umber resinous spruce bark.
    vec2 buv = vUV * vec2(0.75, 0.48);
    vec3 bTex = hasBark != 0 ? pow(textureGrad(barkColor, buv, uvDx * 0.75, uvDy * 0.48).rgb, vec3(1.9))
                             : vec3(0.065, 0.048, 0.036);
    if (hasBark != 0) {
      vec2 rn = textureGrad(barkNormal, buv, uvDx * 0.75, uvDy * 0.48).rg * 2.0 - 1.0;
      n = perturbFromMap(n, rn * 1.25, uvDx * 0.75, uvDy * 0.48, dx, dy);
    }
    albedo = bTex * vec3(0.36, 0.28, 0.23) * (0.82 + 0.32 * vTint);
    rough = 0.92;
  } else if (vMat == 4) {
    // Deep rich boreal blue-spruce / dark slate-pine feathery needle bough spray!
    vec3 tex = textureGrad(needleColor, vUV, uvDx, uvDy).rgb;
    vec2 rn = textureGrad(needleNormal, vUV, uvDx, uvDy).rg * 2.0 - 1.0;
    n = perturbFromMap(n, rn * 0.85, uvDx, uvDy, dx, dy);
    vec3 deepTeal = vec3(0.020, 0.068, 0.072);
    vec3 pineTeal = vec3(0.056, 0.145, 0.138);
    albedo = mix(deepTeal, pineTeal, clamp(vTint * 0.65 + tex.g * 1.35, 0.0, 1.0)) * (0.72 + 1.35 * tex);
    rough = 0.56;
    transmission = 0.42;
    sssTint = vec3(0.30, 0.92, 0.82);
  } else if (vMat == 5) {
    // Hanging spruce cones (deep russet-crimson scales).
    float scalePat = 0.72 + 0.36 * sin(vUV.y * 42.0) * cos(vUV.x * 24.0);
    albedo = vec3(0.16, 0.042, 0.030) * scalePat;
    rough = 0.80;
  } else if (vMat == 6) {
    // Luminous pale silvery-white birch trunks with crisp dark horizontal lenticels (woodland-floor backdrop!).
    vec2 buv = vUV * vec2(0.70, 0.34);
    vec3 bTex = textureGrad(birchColor, buv, uvDx * 0.70, uvDy * 0.34).rgb;
    float baseDark = 1.0 - smoothstep(0.0, 1.8, vLocalPos.y);
    albedo = bTex * mix(vec3(0.84, 0.86, 0.85), vec3(0.24, 0.25, 0.22), baseDark * 0.55) *
             (0.88 + 0.24 * vTint);
    rough = 0.82;
    barkRim = 0.52;
  } else if (vMat == 7 || vMat == 8) {
    // Pinnate fern fronds: mat 7 = vibrant sunlit emerald crotch fern, mat 8 = rich autumn bronze floor fern.
    vec3 tex = textureGrad(fernColor, vUV, uvDx, uvDy).rgb;
    if (vMat == 7) {
      albedo = mix(vec3(0.065, 0.220, 0.028), vec3(0.20, 0.42, 0.052), vTint) * (0.68 + 0.78 * tex);
      sssTint = vec3(0.75, 1.48, 0.26);
    } else {
      vec3 autFern = mix(vec3(0.18, 0.088, 0.020), vec3(0.42, 0.23, 0.050), vTint);
      vec3 sumFern = vec3(0.055, 0.15, 0.028);
      albedo = mix(sumFern, autFern, vAutumn) * (0.56 + 0.88 * tex);
      sssTint = vec3(1.42, 0.88, 0.24);
    }
    rough = 0.48;
    transmission = 0.66;
  } else if (vMat == 9) {
    // 3D curled fallen autumn leaves: rich golden-ochre, warm burnt-sienna, damp umber,
    // and weathered burgundy-plum with delicate pleated relief & waxy cuticle specular glints!
    vec3 tex = textureGrad(leafColor, vUV, uvDx, uvDy).rgb;
    vec2 rn = textureGrad(leafNormal, vUV, uvDx, uvDy).rg * 2.0 - 1.0;
    n = perturbFromMap(n, rn * 0.55, uvDx, uvDy, dx, dy);
    vec3 c0 = vec3(0.085, 0.042, 0.018); // deep damp umber shadow leaf
    vec3 c1 = vec3(0.300, 0.165, 0.044); // rich warm chestnut-ochre
    vec3 c2 = vec3(0.680, 0.460, 0.125); // luminous sunlit golden-ochre fan leaf
    vec3 c3 = vec3(0.185, 0.042, 0.032); // deep weathered burgundy-plum accent
    float sel = fract(vTint * 3.71 + vPhase * 1.93);
    vec3 baseCol = sel < 0.25 ? mix(c0, c1, sel / 0.25)
                 : sel < 0.72 ? mix(c1, c2, (sel - 0.25) / 0.47)
                              : mix(c2, c3, (sel - 0.72) / 0.28);
    albedo = baseCol * (0.48 + 0.84 * tex);
    // Crisp damp waxy cuticle specular glints along curled pleated ridges!
    rough = mix(0.20, 0.46, fract(vTint * 7.3));
    transmission = 0.38;
    sssTint = vec3(1.62, 1.18, 0.38);
  } else if (vMat == 10) {
    // 3D fine damp conifer needles: rich warm chestnut, dark russet & muted amber (ZERO pale cream straw!).
    albedo = mix(vec3(0.085, 0.042, 0.015), vec3(0.310, 0.168, 0.045), vTint);
    rough = 0.44;
  } else if (vMat == 11) {
    // 3D weathered gnarled silvery-brown mossy twigs with crisp bark texture relief!
    vec2 tuv = vUV * vec2(1.4, 2.2);
    vec3 bTex = hasBark != 0 ? pow(textureGrad(barkColor, tuv, uvDx * 1.4, uvDy * 2.2).rgb, vec3(1.8))
                             : vec3(0.14, 0.12, 0.095);
    if (hasBark != 0) {
      vec2 rn = textureGrad(barkNormal, tuv, uvDx * 1.4, uvDy * 2.2).rg * 2.0 - 1.0;
      n = perturbFromMap(n, rn * 1.25, uvDx * 1.4, uvDy * 2.2, dx, dy);
    }
    albedo = bTex * mix(vec3(0.28, 0.25, 0.21), vec3(0.62, 0.58, 0.50), vTint);
    rough = 0.88;
  } else if (vMat == 12) {
    // Rich velvety olive-green 3D moss cushions with delicate micro-gametophyte nap & fuzz rim light
    // (tactile velvety olive pillows in close-up, deep forest-moss pockets at canopy distance — ZERO foam or lime blobs!).
    vec2 muv = vUV * 3.2;
    vec3 mTex = hasMoss != 0 ? pow(textureGrad(mossColor, muv, uvDx * 3.2, uvDy * 3.2).rgb, vec3(1.42))
                             : vec3(0.11, 0.20, 0.03);
    if (hasMoss != 0) {
      vec2 rn = textureGrad(mossNormal, muv, uvDx * 3.2, uvDy * 3.2).rg * 2.0 - 1.0;
      n = perturbFromMap(n, rn * 0.96, uvDx * 3.2, uvDy * 3.2, dx, dy);
    }
    // Fine high-frequency micro-velvet gametophyte nap breakup so pillows read like real mossy fur!
    vec3 mp = vLocalPos * 125.0 + vPhase * 17.0;
    float f0m = wlNoise(mp) * 0.58 + wlNoise(mp * 2.40 + 11.3) * 0.42;
    float fxm = wlNoise(mp + vec3(0.25, 0.0, 0.0)) * 0.58 + wlNoise((mp + vec3(0.25, 0.0, 0.0)) * 2.40 + 11.3) * 0.42;
    float fym = wlNoise(mp + vec3(0.0, 0.25, 0.0)) * 0.58 + wlNoise((mp + vec3(0.0, 0.25, 0.0)) * 2.40 + 11.3) * 0.42;
    float fzm = wlNoise(mp + vec3(0.0, 0.0, 0.25)) * 0.58 + wlNoise((mp + vec3(0.0, 0.0, 0.25)) * 2.40 + 11.3) * 0.42;
    vec3 microGrad = vec3(fxm - f0m, fym - f0m, fzm - f0m);
    vec3 tangGrad = microGrad - n * dot(microGrad, n);
    n = normalize(n - tangGrad * 0.88);

    float tuftMid = wlNoise(vLocalPos * 18.0 - vPhase * 9.0);
    float tuftTip = smoothstep(0.22, 0.78, f0m);
    float farMoss = smoothstep(3.8, 12.0, length(vRel));
    float upCap = smoothstep(0.12, 0.84, dot(flatN, up));
    vec3 deepOlive = mix(vec3(0.032, 0.068, 0.010), vec3(0.010, 0.028, 0.004), farMoss);
    vec3 tipMoss = mix(vec3(0.215, 0.330, 0.044), vec3(0.056, 0.118, 0.014), farMoss);
    float velLift = clamp(vAO * 0.50 + upCap * 0.24 + tuftMid * 0.16 + tuftTip * 0.30, 0.0, 1.0);
    albedo = mix(deepOlive, tipMoss, velLift) * (0.64 + 0.96 * mTex) * (0.78 + 0.36 * tuftTip);
    ao *= 0.78 + 0.28 * tuftTip;
    rough = 0.98;
    sheen = mix(0.86, 0.22, farMoss);
    sheenColor = mix(vec3(0.36, 0.48, 0.082), vec3(0.12, 0.20, 0.028), farMoss);
  } else if (vMat == 13) {
    // Hero framing golden-amber curving sedge/lily blades: delicate papery parallel longitudinal
    // venation, backlit golden translucency, maroon lower petiole, and natural brown-speckled weathered edges!
    float fineFibers = 0.5 + 0.5 * sin(vUV.x * 165.0 + 1.8 * wlNoise(vec3(vUV * vec2(12.0, 6.0), vPhase)));
    float midVeins = 0.5 + 0.5 * cos(vUV.x * 56.55);
    float veinSlope = -sin(vUV.x * 56.55) * 0.16 - cos(vUV.x * 165.0) * 0.08;
    n = perturbFromMap(n, vec2(veinSlope, 0.0), uvDx, uvDy, dx, dy);
    // Natural brown-speckled weathered spots & dry brown edge margins along outer blade!
    float edgeDist = abs(vUV.x * 2.0 - 1.0);
    float spotBroad = smoothstep(0.68, 0.86, wlNoise(vec3(vUV * vec2(14.0, 20.0), vPhase * 5.0)));
    float fleck = smoothstep(0.76, 0.90, wlNoise(vec3(vUV * vec2(42.0, 58.0), vPhase * 9.0)));
    float edgeWear = smoothstep(0.78, 0.98, edgeDist) * (0.45 + 0.55 * wlNoise(vec3(vUV * vec2(10.0, 32.0), vPhase)));
    float spots = clamp((spotBroad * 0.52 + fleck * 0.68) * smoothstep(0.14, 0.52, vUV.y) + edgeWear * 0.48, 0.0, 1.0);
    // Rich reddish-maroon base petiole rising organically up the outer margins.
    float stemMask = 1.0 - smoothstep(0.05, 0.36, vUV.y - 0.14 * edgeDist);
    float edgeBlush = pow(edgeDist, 2.6) * 0.38;
    vec3 maroonBase = vec3(0.175, 0.026, 0.022);
    vec3 warmGold = mix(vec3(0.44, 0.245, 0.036), vec3(0.72, 0.485, 0.095), smoothstep(0.08, 0.85, vUV.y));
    vec3 paperyVein = warmGold * (0.82 + 0.16 * midVeins + 0.12 * fineFibers);
    albedo = mix(paperyVein, maroonBase, clamp(stemMask + edgeBlush * 0.36, 0.0, 1.0));
    albedo = mix(albedo, vec3(0.075, 0.032, 0.014), spots * 0.72);
    rough = 0.64; // Matte papery organic tissue (ZERO glossy plastic glare!).
    transmission = 0.92 * (1.0 - 0.58 * stemMask);
    sssTint = vec3(1.92, 1.32, 0.32);
  } else if (vMat == 14) {
    // Compact golden-amber upright foreground sedge sprouts.
    albedo = mix(vec3(0.11, 0.052, 0.012), vec3(0.44, 0.25, 0.044), vUV.y * 0.75 + 0.25 * vTint);
    rough = 0.54;
    transmission = 0.56;
    sssTint = vec3(1.62, 1.08, 0.26);
  } else if (vMat == 15) {
    // Fresh bright-green veined clover / wood-sorrel leaves with crisp midrib & subtle micro-dew highlights!
    float midDist = abs(vUV.x - 0.5);
    float midrib = exp(-midDist * 26.0) * (1.0 - 0.5 * vUV.y);
    float latVein = pow(0.5 + 0.5 * sin((vUV.y * 22.0 - midDist * 18.0) * 1.4), 6.0) * 0.24;
    n = perturbFromMap(n, vec2((vUV.x - 0.5) * 0.18, latVein * 0.22), uvDx, uvDy, dx, dy);
    vec3 leafGreen = mix(vec3(0.088, 0.295, 0.024), vec3(0.245, 0.495, 0.048), vTint * 0.65 + 0.35 * vUV.y);
    albedo = mix(leafGreen, vec3(0.32, 0.56, 0.085), clamp(midrib * 0.45 + latVein, 0.0, 0.65));
    float dew = smoothstep(0.86, 0.95, wlNoise(vec3(vUV * 26.0, vPhase * 11.0)));
    rough = mix(0.34, 0.08, dew);
    transmission = 0.80;
    sssTint = vec3(0.68, 1.56, 0.22);
  } else if (vMat == 16) {
    // Crisp dark wet faceted charcoal-basalt stream boulders with pale mineral veins & bright velvety olive-green moss caps!
    float gN = wlNoise(vLocalPos * 4.2 + vPhase * 11.0);
    float fineN = wlNoise(vLocalPos * 18.0 + vPhase * 3.0);
    float grainN = wlNoise(vLocalPos * 44.0 - vPhase * 7.0);
    float veinBand = smoothstep(0.86, 0.96, 1.0 - abs(sin(vLocalPos.y * 11.0 + gN * 3.2)));
    float wetBand = 1.0 - smoothstep(0.08, 0.54, vLocalPos.y);
    vec3 granite = mix(vec3(0.024, 0.029, 0.035), vec3(0.115, 0.122, 0.130), gN * 0.56 + fineN * 0.28 + grainN * 0.16);
    granite = mix(granite, vec3(0.26, 0.28, 0.29), veinBand * 0.46);
    granite *= mix(1.0, 0.44, wetBand * (1.0 - vSnow));
    // Crisp top-only moss crown so dark wet granite flanks stay sharply visible at the waterline!
    float topMask = smoothstep(0.56, 0.85, dot(n, up) + 0.16 * (gN - 0.50)) * (1.0 - 0.90 * vSnow);
    vec3 mTex = hasMoss != 0 ? pow(texture(mossColor, vUV * 0.95).rgb, vec3(1.35))
                             : vec3(0.11, 0.20, 0.03);
    vec3 mCol = mix(vec3(0.036, 0.088, 0.012), vec3(0.215, 0.345, 0.048), fineN * 0.60 + grainN * 0.40) *
                (0.70 + 0.78 * mTex);
    albedo = mix(granite, mCol, topMask * 0.95);
    rough = mix(mix(0.56, 0.12, wetBand), 0.97, topMask);
    sheen = topMask * 0.62;
    sheenColor = vec3(0.28, 0.42, 0.064);
  } else if (vMat == 17) {
    // Crisp dark-rock / bright-snow distant alpine peaks on far-right horizon!
    vec3 sp = vLocalPos * 0.018;
    float r0 = wlNoise(sp) * 0.55 + wlNoise(sp * 2.8 + 5.1) * 0.30 + wlNoise(sp * 7.4 - 2.3) * 0.15;
    float rx = wlNoise(sp + vec3(0.08, 0.0, 0.0)) * 0.55 + wlNoise((sp + vec3(0.08, 0.0, 0.0)) * 2.8 + 5.1) * 0.30;
    float rz = wlNoise(sp + vec3(0.0, 0.0, 0.08)) * 0.55 + wlNoise((sp + vec3(0.0, 0.0, 0.08)) * 2.8 + 5.1) * 0.30;
    float strata = sin(vLocalPos.y * 0.14 + r0 * 4.5);
    vec3 cragPert = vec3((rx - r0) * 3.8, strata * 0.16, (rz - r0) * 3.8);
    n = normalize(n + cragPert - n * dot(cragPert, n));

    vec3 darkSlate = vec3(0.005, 0.008, 0.015);
    vec3 paleGranite = vec3(0.020, 0.027, 0.038);
    vec3 rockCol = mix(darkSlate, paleGranite, smoothstep(0.34, 0.84, r0 + 0.16 * strata));
    float slopeUp = dot(n, up);
    float ridgeHint = vAO;
    float gully = 1.0 - abs(sin(vUV.x * 28.0 + vLocalPos.y * 0.058 + r0 * 3.8));
    // Keep steep pyramidal faces crisp dark rock, concentrating bright white snow tightly on arêtes & couloirs!
    float notCliff = smoothstep(0.66, 0.88, slopeUp + 0.08 * gully);
    float snowScore = vUV.y * 0.64 + slopeUp * 0.38 + ridgeHint * 0.50 + gully * 0.28 + (r0 - 0.5) * 0.22;
    float snowMask = smoothstep(0.95, 1.07, snowScore) * smoothstep(0.32, 0.56, vUV.y) * notCliff;
    float crestSnow = smoothstep(0.80, 0.90, ridgeHint + vUV.y * 0.32 + (r0 - 0.5) * 0.14) *
                      smoothstep(0.48, 0.70, vUV.y) * smoothstep(0.50, 0.76, slopeUp);
    snowMask = clamp(max(snowMask, crestSnow), 0.0, 1.0);
    albedo = mix(rockCol, vec3(0.95, 0.98, 1.00), snowMask);
    rough = mix(0.90, 0.46, snowMask);
    ao = mix(0.48, 1.0, snowMask);
  } else if (vMat == 18) {
    // Glossy dark-purple / deep burgundy woodland blackberry drupelet clusters!
    vec3 deepPlum = vec3(0.022, 0.008, 0.026);
    vec3 ripeBurgundy = vec3(0.115, 0.014, 0.034);
    albedo = mix(deepPlum, ripeBurgundy, smoothstep(0.25, 0.88, vTint));
    rough = 0.13;
    sheen = 0.24;
    sheenColor = vec3(0.28, 0.08, 0.18);
  }

  // Winter snow accumulation: smooth drifted snow aprons at root bases + generous snow caps on boulders & boughs!
  if (vSnow > 0.02 && vMat != 17) {
    float upFace = dot(n, up);
    float sNoise = wlNoise(vLocalPos * 2.2 + vPhase * 19.0);
    float snowMask = 0.0;
    if (vMat == 0 || vMat == 6) {
      // Smooth drifted winter snow apron hugging lower root collar (ZERO sharp white spike wedges!)
      // plus gentle snow resting only on near-horizontal upper branch shelves.
      float rootApron = (1.0 - smoothstep(0.12, 0.92 + 0.32 * sNoise, vLocalPos.y)) *
                        smoothstep(-0.05, 0.42, upFace + 0.22 * sNoise);
      float highBranch = smoothstep(2.2, 4.5, vLocalPos.y) *
                         smoothstep(0.48, 0.82, upFace + 0.24 * (sNoise - 0.45));
      snowMask = vSnow * clamp(max(rootApron * 0.92, highBranch * 0.82), 0.0, 1.0);
    } else {
      float capThresh = (vMat == 4) ? 0.04 : (vMat == 16) ? 0.14 : (vMat == 12) ? 0.22 : 0.38;
      snowMask = vSnow * smoothstep(capThresh, capThresh + 0.32, upFace + 0.30 * (sNoise - 0.42));
      if (vMat == 9 || vMat == 10 || vMat == 11) snowMask = vSnow * 0.92;
    }
    albedo = mix(albedo, vec3(0.88, 0.93, 0.98), snowMask);
    rough = mix(rough, 0.56, snowMask);
    transmission *= (1.0 - snowMask);
    barkRim *= (1.0 - snowMask);
  }

  // PBR Lighting: CSM shadows + Sky Probe IBL + backlit leaf SSS + velvet moss wrap/sheen + silver bark rim!
  vec3 sunCol = sunColorAt(up, 120.0);
  float signedNoL = dot(n, sun);
  float NoL = max(signedNoL, 0.0);
  if (vMat == 12) {
    // Soft botanical micro-velvet wrap lighting so moss pillows never crush into rocky terminator blacks!
    NoL = clamp((signedNoL + 0.36) / 1.36, 0.0, 1.0);
  } else if (vMat == 17) {
    // Preserve crisp directional sunlit/shadowed facet contrast on alpine peaks!
    NoL = max(NoL, 0.10 * smoothstep(0.45, 0.90, albedo.r));
  }
  float NoV = clamp(dot(n, view), 0.012, 1.0);
  vec3 H = normalize(sun + view);
  float NoH = max(dot(n, H), 0.0);
  float VoH = max(dot(view, H), 0.0);
  float alpha = max(rough * rough, 0.015);

  vec3 f0 = vec3(vMat == 12 ? 0.012 : (vMat == 9 || vMat == 18 ? 0.048 : (vMat == 15 || vMat == 16 ? 0.044 : 0.032)));
  vec3 F = fresnelSchlick(f0, VoH);
  vec3 spec = F * PI * distributionGGX(NoH, alpha) * visibilityGGX(NoV, NoL, alpha);
  if (vMat == 12) spec *= 0.08; // Ultra-matte velvet moss pillows (ZERO plastic specular highlights!).

  float coverage = 0.0, volumeShare = 0.0;
  vec3 shadowN = (transmission > 0.05 && signedNoL < 0.0) ? -flatN : flatN;
  float lit = (vMat == 17) ? 1.0 : csmShadow(vRel, shadowN, sun, coverage, volumeShare);
  ForestLight stand = forestSample(vRel, n);
  // Beer-Lambert light through the surrounding turf: velvet moss is densest,
  // leaf litter, needles, ferns, grass and clover are looser.
  float turfKappa = vMat == 12 ? 2.8 : (vMat == 9 || vMat == 10 || vMat == 11 || vMat == 15) ? 1.6
                  : (vMat == 8 || vMat == 14) ? 1.4 : 0.0;
  vec2 turf = turfLight(vRel, sun, turfKappa * (1.0 - 0.8 * vSnow));
  vec3 direct = sunCol * lit * turf.x * mix(1.0, stand.sunT, volumeShare * 0.45);

  // Crisp shadow contrast: deep rich shadowed crevices while keeping pale ash bark luminous!
  float occ = pow(ao, 1.18) * clamp(vShadeBias, 0.35, 1.15) * turf.y;
  vec3 skyDiff = skyIrradiance(n, up, sun) * occ * mix(0.74, 0.96, stand.skyT);
  vec3 skySpec = skyReflection(reflect(-view, n), up, sun, rough);
  vec2 dfg = textureLod(iblBRDF, vec2(NoV, rough), 0.0).rg;
  vec3 mirror = f0 * dfg.x + dfg.y;
  vec3 ambient = albedo * (1.0 - mirror) * (skyDiff + stand.bounce * 0.45 * occ) +
                 mirror * skySpec * occ * (1.0 - rough * 0.60);

  // Strong sunlit warm-silver directional rim lighting along pale fluted ash bark ridges!
  if (barkRim > 0.01) {
    float rimFres = pow(1.0 - NoV, 2.35);
    float sunSide = smoothstep(-0.35, 0.65, dot(n, sun) * 0.65 + dot(view, -sun) * 0.35);
    vec3 rimLight = sunCol * (0.48 + 0.52 * lit) * sunSide + skyIrradiance(up, up, sun) * 0.32;
    ambient += albedo * vec3(1.08, 1.05, 0.98) * barkRim * rimFres * rimLight * 0.72 * occ;
  }
  // Subtle warm interior wood bounce inside recessed golden-amber heartwood split!
  if (heartGlow > 0.01) {
    ambient += albedo * heartGlow * (skyIrradiance(up, up, sun) * 0.42 + sunCol * 0.16);
  }

  // Velvet micro-fibre sheen + soft overhead sky-dome velvety scatter on close-up moss pillows!
  if (sheen > 0.01) {
    float rim = pow(1.0 - NoV, 2.0);
    float topVelvet = smoothstep(0.12, 0.82, dot(n, up));
    ambient += sheenColor * sheen * (rim * (skyIrradiance(up, up, sun) * 1.05 + direct * 0.52) +
               topVelvet * skyIrradiance(up, up, sun) * 0.68) * occ;
  }

  // Backlit subsurface leaf & needle translucency!
  vec3 sss = vec3(0.0);
  if (transmission > 0.01) {
    float back = pow(max(-signedNoL, 0.0), 0.85);
    float fwdScatter = pow(max(dot(view, -sun), 0.0), 3.0);
    vec3 through = pow(max(albedo, vec3(0.005)), vec3(0.65)) * sssTint;
    sss = through * transmission * (direct * (back * (0.95 + 1.85 * fwdScatter) + 0.16 * fwdScatter +
                                              backlitRimTint * backlitRim(view, n, sun)) +
          skyIrradiance(up, up, sun) * 0.24 * occ);
  }

  vec3 radiance = ambient + direct * (NoL * (albedo * (1.0 - F) + spec)) + sss;

  // Cool distant alpine aerial perspective ONLY at far valley distances (NEVER foreground!).
  float dist = length(vRel);
  if (vMat == 17) {
    float farFade = clamp(1.0 - exp(-dist * 0.00009), 0.0, 0.11);
    vec3 alpineAir = skyIrradiance(up, up, sun) * vec3(0.68, 0.86, 1.16);
    radiance = mix(radiance, alpineAir, farFade);
  } else {
    // Very subtle far-tree aerial perspective past 70m (cool silver-blue, zero foreground wash).
    float farHaze = smoothstep(60.0, 340.0, dist) * 0.32 * (1.0 - 0.55 * vSnow);
    vec3 coolMist = skyIrradiance(up, up, sun) * vec3(0.70, 0.88, 1.14);
    radiance = mix(radiance, coolMist, farHaze);
  }

  storeMaterial(albedo, n, rough);
  color = vec4(radiance, 1.0);
}
)GLSL";

// ---- Real 3D Rocky Creek Water Shaders ----

inline const std::string creekVertexSource = R"GLSL(#version 460 core
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec3 inFlow;
layout(location = 3) in vec3 inParams;

uniform mat4 projection;
uniform vec3 originRel;
uniform vec3 forwardDir, rightDir, upDir;

out vec3 vRel;
out vec3 vNormal;
out vec3 vFlow;
out vec3 vParams;

void main() {
  vec3 rel = originRel + inPos;
  vRel = rel;
  vNormal = normalize(inNormal);
  vFlow = normalize(inFlow);
  vParams = inParams;
  gl_Position = projection * vec4(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir), 1.0);
}
)GLSL";

inline const std::string creekFragmentSource =
    std::string("#version 460 core\n") + gbuffer::outputs + pbrGLSL + skyProbeGLSL +
    shadowGLSL + farShadowGLSL + terrainLightGLSL + R"GLSL(
uniform float waterTime;
uniform float snowCover;
uniform vec3 creekUp;

in vec3 vRel;
in vec3 vNormal;
in vec3 vFlow;
in vec3 vParams; // across (-1..1), alongM, rockFoam (0..1)

layout(location = 0) out vec4 color;

float cHash(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}
float cNoise(vec2 p) {
  vec2 i = floor(p), f = p - i;
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(cHash(i), cHash(i + vec2(1, 0)), f.x),
             mix(cHash(i + vec2(0, 1)), cHash(i + vec2(1, 1)), f.x), f.y);
}
float cFbm(vec2 p) {
  float s = 0.55 * cNoise(p);
  p = mat2(0.8, -0.6, 0.6, 0.8) * p * 2.13;
  s += 0.30 * cNoise(p);
  p = mat2(0.8, -0.6, 0.6, 0.8) * p * 2.07;
  s += 0.15 * cNoise(p);
  return s;
}

void main() {
  vec3 up = normalize(creekUp);
  vec3 view = normalize(-vRel);
  vec3 flow = normalize(vFlow);
  vec3 across = normalize(cross(up, flow));

  float edge = abs(vParams.x);
  // Softly blend water edge right into rocky bank cobbles.
  if (edge > 0.99) discard;

  vec2 uv = vec2(vParams.x * 3.6, vParams.y * 0.65);
  vec2 uv1 = uv * vec2(1.4, 1.05) + vec2(0.0, waterTime * 1.15);
  vec2 uv2 = uv * vec2(2.8, 2.2) + vec2(0.37, waterTime * 1.85);
  float r1 = cFbm(uv1);
  float r2 = cFbm(uv2);
  float hL = cFbm(uv1 + vec2(0.06, 0.0)) + 0.5 * cFbm(uv2 + vec2(0.06, 0.0));
  float hF = cFbm(uv1 + vec2(0.0, 0.06)) + 0.5 * cFbm(uv2 + vec2(0.0, 0.06));
  float h0 = r1 + 0.5 * r2;

  float rippleStrength = mix(0.42, 0.16, snowCover);
  vec3 n = normalize(vNormal + across * ((h0 - hL) * 5.2 * rippleStrength)
                             + flow * ((h0 - hF) * 5.2 * rippleStrength));

  // Crisp lacy whitewater riffle collars wrapping emergent mossy basalt boulders (ZERO milky paint!).
  float bankRiffle = smoothstep(0.82, 0.97, edge) * smoothstep(0.58, 0.84, r2);
  float midRiffle = smoothstep(0.72, 0.90, r1 * 0.55 + r2 * 0.55) * (0.14 + 0.48 * vParams.z);
  float rockWake = smoothstep(0.44, 0.82, vParams.z) * smoothstep(0.42, 0.74, r2 + 0.14);
  float foam = clamp(max(max(bankRiffle * 0.42, midRiffle * 0.48), rockWake * 0.86), 0.0, 1.0) *
               (1.0 - 0.52 * snowCover);

  // Deep clear dark slate mountain stream bed visible through clear sky-silver reflective water!
  float cobble = cFbm(uv * vec2(3.8, 4.2));
  vec3 bedCol = mix(vec3(0.010, 0.022, 0.034), vec3(0.034, 0.056, 0.072), cobble);
  vec3 waterTint = vec3(0.024, 0.068, 0.105);
  float NoV = clamp(dot(n, view), 0.02, 1.0);
  // Clear reflective cool sky-silver / pale cerulean mountain stream Fresnel!
  float fresnel = mix(0.26, 0.90, pow(1.0 - NoV, 2.5));
  float bankShade = 1.0 - 0.24 * smoothstep(0.64, 0.98, edge);

  vec3 reflDir = reflect(-view, n);
  reflDir = normalize(mix(reflDir, up, 0.28));
  vec3 skyDiff = skyIrradiance(up, up, sun);
  vec3 skyRefl = skyReflection(reflDir, up, sun, mix(0.020, 0.16, foam));
  // Crisp luminous cool sky-silver / pale-cerulean water reflection (never dark muddy grey!).
  vec3 crispSky = max(skyRefl * 1.18, skyDiff * vec3(0.42, 0.58, 0.78)) * vec3(0.84, 0.96, 1.14);
  float facet = 0.74 + 0.52 * smoothstep(0.24, 0.76, r1 * 0.55 + r2 * 0.45);

  vec3 sunCol = sunColorAt(up, 120.0);
  float coverage = 0.0, volShare = 0.0;
  float lit = csmShadow(vRel, vNormal, sun, coverage, volShare);
  vec3 H = normalize(sun + view);
  float NoL = max(dot(n, sun), 0.0);
  float NoH = max(dot(n, H), 0.0);
  float rough = mix(0.022, 0.42, max(foam, snowCover * 0.55));
  float a = max(rough * rough, 0.0014);
  vec3 spec = fresnelSchlick(vec3(0.04), max(dot(view, H), 0.0)) * PI *
              distributionGGX(NoH, a) * visibilityGGX(NoV, NoL, a);

  vec3 refracted = mix(bedCol, waterTint, 0.48) * (skyDiff * 0.72 + sunCol * lit * NoL * 0.42);
  vec3 waterCol = mix(refracted, crispSky * facet * mix(0.76, 1.12, lit), fresnel) * bankShade +
                  sunCol * lit * spec * NoL * 1.95;

  // Delicate crisp lacy whitewater riffle foam around emergent dark wet cobbles!
  vec3 foamCol = vec3(0.90, 0.95, 1.00) * (skyDiff * 0.94 + sunCol * lit * (0.48 + 0.54 * NoL));
  vec3 radiance = mix(waterCol, foamCol, foam * 0.84);

  // Winter icy cold silver-blue reflective creek with frosted snow-ice shelves along banks!
  if (snowCover > 0.05) {
    float icePat = cFbm(uv * 2.1);
    float edgeIce = smoothstep(0.56, 0.90, edge + 0.28 * (icePat - 0.5));
    vec3 coldRefract = vec3(0.055, 0.130, 0.200) * skyDiff;
    vec3 coldSky = max(skyRefl * 0.86, skyDiff * vec3(0.42, 0.64, 0.88)) * vec3(0.84, 0.98, 1.18) * facet;
    vec3 coldWater = mix(coldRefract, coldSky, clamp(fresnel * 1.12, 0.48, 0.92)) +
                     sunCol * lit * spec * NoL * 1.30;
    vec3 snowIce = vec3(0.88, 0.93, 0.98) * (skyDiff * 0.84 + sunCol * lit * NoL * 0.68);
    vec3 winterCreek = mix(coldWater, foamCol, foam * 0.72);
    radiance = mix(radiance, mix(winterCreek, snowIce, edgeIce), snowCover);
  }

  // Subtle far valley mist past 50m (zero foreground wash).
  float dist = length(vRel);
  float farHaze = smoothstep(45.0, 260.0, dist) * 0.34 * (1.0 - 0.55 * snowCover);
  radiance = mix(radiance, skyDiff * vec3(0.74, 0.90, 1.12), farHaze);

  storeMaterial(mix(waterTint, vec3(0.82, 0.89, 0.95), max(foam, snowCover * 0.4)), n, rough);
  color = vec4(radiance, 1.0);
}
)GLSL";

// ---- Woodland Real Foliage & Rocky Creek Renderer ----

class FoliageRenderer {
  BotanicalTextures textures;
  std::unique_ptr<Program> sceneProg, casterProg, creekProg;
  GLuint vao = 0, vbo = 0, ebo = 0;
  GLuint creekVao = 0, creekVbo = 0, creekEbo = 0;
  uint32_t creekIndexCount = 0;
  Axis creekOriginD{};
  float creekSnow = 0.f;
  std::array<MeshSlice, MeshKindCount> slices{};

  // Streamed instance cache grouped by MeshKind.
  std::array<std::vector<CpuInstance>, MeshKindCount> byKind;
  // Static cell-local instances, GPU frustum/LOD culled and drawn indirectly.
  foliage_indirect::IndirectSet indirect;
  foliage_indirect::TurfCanopy turf;
  std::array<foliage_indirect::Sphere, MeshKindCount> bounds{};
  std::array<std::vector<V3>, MeshKindCount> turfPoints{};
  float maxReach = 0.f;

  bool initialized = false;
  bool active = false;
  world_grid::Cell cachedCell{};
  float cachedSnow = -1.f, cachedAutumn = -1.f;
  uint64_t revision = 0, populations = 0;
  // The ground under a spot never changes, so a placement is worked out once.
  // The glade's instances and its creek mesh depend only on whether snow lies
  // (-1 nothing kept, 0 clear ground, 1 snow). A streamed cell keeps its trees
  // while it stays in reach. Each populate stamps the season on what it reuses.
  std::array<std::vector<CpuInstance>, MeshKindCount> gladeKept;
  int gladeKeptFor = -1;
  std::map<world_grid::Cell, std::vector<CpuInstance>> cellKept;
  uint64_t cellsBuilt = 0, gladesBuilt = 0;
  // Collision trunks (bark rings) and rock hulls per mesh kind, in model space.
  std::array<std::shared_ptr<const solid_props::Shape>, MeshKindCount> solidShapes{};

  void ensureInit() {
    if (initialized) return;
    initialized = true;
    textures.init();
    MeshBuilder mb;
    mb.buildAll();
    slices = mb.slices;
    buildSolidShapes(mb);
    initIndirect(mb);
    buildDewTips(mb);

    glCreateVertexArrays(1, &vao);
    glCreateBuffers(1, &vbo);
    glCreateBuffers(1, &ebo);
    glNamedBufferData(vbo, GLsizeiptr(mb.vertices.size() * sizeof(Vertex)), mb.vertices.data(), GL_STATIC_DRAW);
    glNamedBufferData(ebo, GLsizeiptr(mb.indices.size() * sizeof(uint32_t)), mb.indices.data(), GL_STATIC_DRAW);
    glVertexArrayElementBuffer(vao, ebo);
    glVertexArrayVertexBuffer(vao, 0, vbo, 0, sizeof(Vertex));
    for (GLuint a = 0; a < 4; ++a) {
      glEnableVertexArrayAttrib(vao, a);
      glVertexArrayAttribFormat(vao, a, 3, GL_FLOAT, GL_FALSE, a * 12);
      glVertexArrayAttribBinding(vao, a, 0);
    }

    glCreateVertexArrays(1, &creekVao);
    glCreateBuffers(1, &creekVbo);
    glCreateBuffers(1, &creekEbo);
    glVertexArrayElementBuffer(creekVao, creekEbo);
    glVertexArrayVertexBuffer(creekVao, 0, creekVbo, 0, sizeof(CreekVertex));
    for (GLuint a = 0; a < 4; ++a) {
      glEnableVertexArrayAttrib(creekVao, a);
      glVertexArrayAttribFormat(creekVao, a, 3, GL_FLOAT, GL_FALSE, a * 12);
      glVertexArrayAttribBinding(creekVao, a, 0);
    }

    sceneProg = buildProgram("woodland-foliage.glsl", foliageVertexSource, foliageFragmentSource);
    casterProg = buildProgram("woodland-foliage-caster.glsl", foliageCasterVertexSource, foliageCasterFragmentSource);
    creekProg = buildProgram("woodland-creek.glsl", creekVertexSource, creekFragmentSource);
  }

  // LOD bands (metres at instance scale 1) for the dense undergrowth.
  static foliage_indirect::KindLod lodFor(MeshKind k) {
    switch (k) {
    case VelvetMossCushion: return {12.f, 26.f};
    case FallenLeafPatch: return {13.f, 28.f};
    case NeedleTwigPatch: return {9.f, 20.f};
    case FineGrassTuft: return {8.f, 18.f};
    case MossyRiverCobble: return {16.f, 36.f};
    default: return {};
    }
  }
  static bool isTurf(MeshKind k) {
    return k == VelvetMossCushion || k == FallenLeafPatch || k == NeedleTwigPatch ||
           k == AutumnFernTuft || k == FineGrassTuft || k == CloverPatch || k == HeroPleatedLeaf;
  }

  void initIndirect(const MeshBuilder &mb) {
    std::vector<std::vector<foliage_indirect::IndirectSet::Prototype>> protos(MeshKindCount);
    std::vector<foliage_indirect::KindLod> lods(MeshKindCount);
    for (int k = 0; k < MeshKindCount; ++k) {
      lods[k] = lodFor(MeshKind(k));
      std::vector<std::pair<uint32_t, uint32_t>> ranges;
      for (int l = 0; l < lods[k].count(); ++l) {
        protos[k].push_back({mb.lods[k][l].firstIndex, mb.lods[k][l].indexCount});
        ranges.push_back({mb.lods[k][l].firstIndex, mb.lods[k][l].indexCount});
      }
      bounds[k] = foliage_indirect::boundsOf(mb.vertices, mb.indices, ranges);
      if (isTurf(MeshKind(k)))
        turfPoints[k] = foliage_indirect::turfSamples(mb.vertices, mb.indices, slices[k].firstIndex,
                                                      slices[k].indexCount);
    }
    indirect.init("woodland-foliage-cull.glsl", protos, lods);
    if (std::getenv("OUTCROP_FOLIAGE_INDIRECT_STATS"))
      for (int k = 0; k < MeshKindCount; ++k)
        std::fprintf(stderr, "woodland kind %d tris lod0 %u lod1 %u lod2 %u\n", k,
                     mb.lods[k][0].indexCount / 3, mb.lods[k][1].indexCount / 3,
                     mb.lods[k][2].indexCount / 3);
  }

  // Upload the population once: cell-local instances, cull records and the
  // turf canopy bake. Nothing per instance is touched again until the next
  // population.
  void uploadInstances() {
    const auto started = std::chrono::steady_clock::now();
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
        gpu.push_back({local, ci.scale, ci.right, ci.phase, ci.up, ci.snow,
                       ci.back, ci.autumn, ci.leafRetain, ci.shadeBias, 0.f, 0.f});
        records.push_back(foliage_indirect::makeRecord(local, ci.right, ci.up, ci.back, ci.scale,
                                                       ci.reach, uint32_t(k), bounds[k]));
        maxReach = std::max(maxReach, ci.reach + bounds[k].r * ci.scale);
        if (!turfPoints[k].empty())
          splats.push_back({ci.foot, ci.right, ci.up, ci.back, ci.scale, &turfPoints[k]});
      }
    indirect.upload(origin, gpu.data(), sizeof(GpuInstance), records);
    const auto uploaded = std::chrono::steady_clock::now();
    turf.bake(splats);
    if (std::getenv("OUTCROP_FOLIAGE_INDIRECT_STATS")) {
      const auto baked = std::chrono::steady_clock::now();
      std::fprintf(stderr, "woodland upload %.2f ms turf bake %.2f ms (%zu splats)\n",
                   std::chrono::duration<double, std::milli>(uploaded - started).count(),
                   std::chrono::duration<double, std::milli>(baked - uploaded).count(), splats.size());
    }
  }

  // Shadow cascades skip ground litter, and far cascades keep only trees.
  static uint32_t casterMask(int cascade, bool overhead) {
    uint32_t mask = 0;
    for (int k = 0; k < MeshKindCount; ++k) {
      if (k == AlpinePeak) continue;
      if (!overhead) {
        if (cascade >= 1 && k > BirchTree) continue;
        if (cascade == 0 && (k == FallenLeafPatch || k == NeedleTwigPatch || k == CloverPatch))
          continue;
      }
      mask |= 1u << k;
    }
    return mask;
  }

  void bindTextures() const {
    glBindTextureUnit(0, textures.leafColor);
    glBindTextureUnit(1, textures.leafNormal);
    glBindTextureUnit(2, textures.needleColor);
    glBindTextureUnit(3, textures.needleNormal);
    glBindTextureUnit(4, textures.fernColor);
    glBindTextureUnit(5, textures.birchColor);
    glBindTextureUnit(6, textures.barkColor);
    glBindTextureUnit(7, textures.barkNormal);
    glBindTextureUnit(8, textures.mossColor);
    glBindTextureUnit(14, textures.mossNormal);
  }

  // Seat an instance on the terrain in a local tangent chart.
  static bool makeBasis(const Chart &c, const Ground &ground, double x, double z,
                        float yaw, float follow, float bury,
                        Axis &outFoot, V3 &outRight, V3 &outUp, V3 &outBack) {
    Axis d = c.at(x, z);
    float h0 = ground(d);
    Axis ex = normalized(c.right - d * inner(c.right, d));
    Axis ez = wedge(d, ex);
    constexpr float span = 0.65f;
    float hx = (ground(normalized(d + ex * (span / radius))) -
                ground(normalized(d - ex * (span / radius)))) / (2.f * span);
    float hz = (ground(normalized(d + ez * (span / radius))) -
                ground(normalized(d - ez * (span / radius)))) / (2.f * span);
    V3 rad = d.render();
    V3 nrm = unit(rad - ex.render() * hx - ez.render() * hz);
    outUp = unit(rad * (1.f - follow) + nrm * follow);
    V3 fwd = ex.render() * std::sin(yaw) + ez.render() * std::cos(yaw);
    outBack = unit(fwd - outUp * dot(outUp, fwd));
    outRight = unit(cross(outUp, outBack));
    outFoot = d * (radius + double(h0) - double(bury));
    return true;
  }

  // Build the real 3D terrain-conforming sculpted rocky creek surface mesh!
  void buildCreekMesh(const Chart &glade, const Ground &ground,
                      const std::vector<std::array<double, 3>> &emergentRocks) {
    creekOriginD = glade.up * (radius + double(ground(glade.up)));
    std::vector<CreekVertex> verts;
    std::vector<uint32_t> inds;
    constexpr int stations = 130, cols = 20;
    constexpr double zStart = 12.0, zEnd = 152.0;

    for (int i = 0; i <= stations; ++i) {
      double t = double(i) / stations;
      double z = zStart + (zEnd - zStart) * t;
      double cx = creekCenterX(z);
      double cxNext = creekCenterX(z + 0.5);
      double hw = creekHalfWidth(z);
      Axis dCenter = glade.at(cx, z);
      Axis dNext = glade.at(cxNext, z + 0.5);
      V3 flowDir = unit((dNext * (radius + double(ground(dNext))) -
                         dCenter * (radius + double(ground(dCenter)))).render());
      V3 up = dCenter.render();
      // Keep water surface cleanly above terrain across the wider channel cross-section
      // while feathering edges seamlessly into the mossy granite bank boulders!
      float hLeft = ground(glade.at(cx - hw * 0.85, z));
      float hMid = ground(dCenter);
      float hRight = ground(glade.at(cx + hw * 0.85, z));
      float waterH = std::max(hMid, std::min(hLeft, hRight) + 0.10f) + 0.12f;

      for (int c = 0; c <= cols; ++c) {
        float u = 2.f * float(c) / cols - 1.f; // -1..+1 across creek
        double px = cx + double(u) * hw;
        Axis dp = glade.at(px, z);
        float gH = ground(dp);
        // Taper edges softly into bank cobbles, keep inner 88% continuously wet above ground!
        float edgeDrop = 0.14f * std::pow(std::abs(u), 3.2f);
        float hSurf = std::max(waterH - edgeDrop, gH - 0.03f);
        if (std::abs(u) < 0.88f) hSurf = std::max(hSurf, gH + 0.10f);
        Axis worldPt = dp * (radius + double(hSurf));
        V3 localPos = (worldPt - creekOriginD).render();

        // Compute localized foam wake tight around emergent stream boulders!
        float foam = 0.f;
        for (const auto &rk : emergentRocks) {
          double dx = px - rk[0], dz = z - rk[1];
          double dist = std::hypot(dx, dz);
          double r = rk[2];
          if (dist < r * 1.85) {
            float wake = float(1.0 - std::clamp((dist - r * 0.55) / (r * 1.30), 0.0, 1.0));
            foam = std::max(foam, wake);
          }
        }
        verts.push_back({localPos, up, flowDir, {u, float(z), foam}});
        if (i > 0 && c > 0) {
          uint32_t q = uint32_t(i * (cols + 1) + c);
          uint32_t stride = uint32_t(cols + 1);
          inds.insert(inds.end(), {q - stride - 1, q - stride, q, q - stride - 1, q, q - 1});
        }
      }
    }
    creekIndexCount = uint32_t(inds.size());
    glNamedBufferData(creekVbo, GLsizeiptr(verts.size() * sizeof(CreekVertex)), verts.data(), GL_STATIC_DRAW);
    glNamedBufferData(creekEbo, GLsizeiptr(inds.size() * sizeof(uint32_t)), inds.data(), GL_STATIC_DRAW);
  }

  void populate(const Geography &land, const Ground &ground, Axis eyeDir,
                float snow, float autumn, float retain) {
    for (auto &v : byKind) v.clear();

    auto addInst = [&](const Chart &c, MeshKind kind, double x, double z,
                       float scale, float yaw, float follow, float bury,
                       float reach, uint32_t seed, float shadeBias = 1.f) {
      Axis foot;
      V3 r, u, b;
      makeBasis(c, ground, x, z, yaw, follow, bury, foot, r, u, b);
      byKind[kind].push_back({kind, foot, r, u, b, scale, hash01(seed),
                              snow, autumn, retain, shadeBias, reach});
    };

    const Chart glade = reviewChart();
    const bool snowy = snow > 0.30f;
    auto inCreek = [&](double x, double z, double pad) {
      if (z < 13. || z > 154.) return false;
      return std::abs(x - creekCenterX(z)) < creekHalfWidth(z) + pad;
    };

    // Distance to review glade centre.
    double gladeDist = std::sqrt(std::max(0., 2. - 2. * inner(eyeDir, glade.up))) * radius;
    auto stamped = [&](CpuInstance ci) {
      ci.snow = snow;
      ci.autumn = autumn;
      ci.leafRetain = retain;
      return ci;
    };
    const bool gladeNear = gladeDist < 420.;
    const bool gladeReused = gladeNear && gladeKeptFor == int(snowy);
    if (gladeReused)
      for (int k = 0; k < MeshKindCount; ++k)
        for (const CpuInstance &ci : gladeKept[k])
          byKind[k].push_back(stamped(ci));
    if (gladeNear && !gladeReused) {
      ++gladesBuilt;
      // =====================================================================
      // 1. WOODLAND-FLOOR MACRO FOREGROUND (z = 0.4 .. 6.5 m)
      //    Razor-sharp 3D fallen pleated leaves, pine needles, twigs, velvety
      //    tufted moss mats, giant framing golden-amber pleated broad blades,
      //    wet clover, fine grass — ZERO blurry ground or Play-Doh blobs!
      // =====================================================================
      if (!snowy) {
        // Giant sweeping papery golden-amber sedge/lily blades framing left & right-center
        // (left blade arches gracefully across top-left while keeping the hollow log & perched songbird 100% open!).
        addInst(glade, HeroAmberBlades, -0.88, 0.62, 1.14f, 0.74f, 0.35f, 0.06f, 45.f, 1001u, 1.08f);
        addInst(glade, HeroAmberBlades, 0.68, 2.08, 0.98f, 2.62f, 0.38f, 0.06f, 45.f, 1002u, 1.08f);

        // Crisp glossy dark-purple/burgundy woodland blackberry sprigs framing far-left & far-right!
        addInst(glade, BlackberrySprig, -1.10, 1.72, 1.00f, 1.15f, 0.25f, 0.02f, 42.f, 1005u, 1.05f);
        addInst(glade, BlackberrySprig, -1.32, 2.30, 1.08f, 0.72f, 0.25f, 0.02f, 42.f, 1006u, 1.05f);
        addInst(glade, BlackberrySprig, 1.28, 1.66, 1.04f, -1.32f, 0.25f, 0.02f, 42.f, 1007u, 1.05f);
        addInst(glade, BlackberrySprig, 1.46, 2.16, 1.12f, -0.88f, 0.25f, 0.02f, 42.f, 1008u, 1.05f);

        // Soft, plush velvety olive-green 3D moss cushions across midground right in front of the hollow log
        // + lower-right moss pillows framing the sunlit golden chanterelles!
        addInst(glade, VelvetMossCushion, -0.06, 2.22, 0.72f, 0.25f, 0.85f, 0.04f, 48.f, 1010u, 1.04f);
        addInst(glade, VelvetMossCushion, 0.44, 2.44, 0.66f, 1.85f, 0.85f, 0.04f, 48.f, 1011u, 1.04f);
        addInst(glade, VelvetMossCushion, -0.60, 2.28, 0.62f, 4.10f, 0.85f, 0.04f, 48.f, 1012u, 1.02f);
        addInst(glade, VelvetMossCushion, 0.98, 2.40, 0.72f, 2.75f, 0.85f, 0.04f, 48.f, 1013u, 1.02f);
        addInst(glade, VelvetMossCushion, 0.78, 1.18, 0.62f, 0.80f, 0.85f, 0.04f, 48.f, 1014u, 1.00f);
        addInst(glade, VelvetMossCushion, 0.96, 0.82, 0.60f, 2.10f, 0.85f, 0.04f, 48.f, 1017u, 1.00f);
        addInst(glade, VelvetMossCushion, 1.26, 1.32, 0.70f, 4.60f, 0.85f, 0.04f, 48.f, 1018u, 0.98f);
        addInst(glade, VelvetMossCushion, 1.38, 1.88, 0.82f, 3.40f, 0.82f, 0.04f, 48.f, 1015u, 0.96f);
        addInst(glade, VelvetMossCushion, 1.72, 2.55, 0.90f, 1.10f, 0.78f, 0.04f, 48.f, 1016u, 0.94f);

        // ULTRA-DENSE macro 3D criss-crossing damp pine needles & fallen leaves (ZERO bare soil anywhere!).
        for (int i = 0; i < 124; ++i) {
          float u = hash01(2000u + i * 13u);
          bool nearFill = (i >= 88);
          float rx = nearFill
                         ? (-1.20f + 2.95f * hash01(2000u + i * 7u))
                         : (hash01(2000u + i * 7u) * 2.f - 1.f) * (1.45f + 1.35f * u);
          float rz = nearFill ? (0.30f + u * 1.55f) : (0.32f + u * u * 3.35f);
          addInst(glade, NeedleTwigPatch, rx, rz, 0.78f + 0.34f * hash01(2000u + i * 19u),
                  hash01(2000u + i * 23u) * 6.28f, 0.92f, 0.002f, 38.f, 2100u + i);
        }
        // Explicit dense foreground-right needle & leaf blankets closing the bottom-right corner completely!
        constexpr std::array<std::pair<double, double>, 8> rightCornerFill{{
            {0.32, 0.56}, {0.58, 0.50}, {0.82, 0.58}, {0.42, 0.88},
            {0.68, 0.84}, {0.96, 0.96}, {0.52, 1.18}, {0.20, 0.72}}};
        for (size_t i = 0; i < rightCornerFill.size(); ++i) {
          addInst(glade, NeedleTwigPatch, rightCornerFill[i].first, rightCornerFill[i].second,
                  0.92f, float(i) * 1.35f, 0.92f, 0.002f, 38.f, 2190u + uint32_t(i));
        }

        // Macro hero delicate papery golden & muted burgundy fallen autumn fan leaves scattered over the needles!
        for (int i = 0; i < 20; ++i) {
          double lx = (hash01(2200u + i * 7u) * 2.0 - 1.0) * 1.48;
          double lz = 0.52 + hash01(2200u + i * 11u) * 2.25;
          float sc = 0.62f + 0.38f * hash01(2200u + i * 13u);
          addInst(glade, HeroPleatedLeaf, lx, lz, sc, hash01(2200u + i * 17u) * 6.28f,
                  0.90f, 0.002f, 32.f, 2250u + i);
        }

        // Compact golden sedge tuft right in the center foreground (woodland-floor target!).
        addInst(glade, FineGrassTuft, -0.04, 1.18, 0.88f, 0.6f, 0.78f, 0.01f, 35.f, 2301u);
        addInst(glade, FineGrassTuft, 0.14, 1.28, 0.76f, 2.4f, 0.78f, 0.01f, 35.f, 2302u);

        // Fresh bright-green veined clover / wood-sorrel sprigs prominent on bottom-left foreground!
        addInst(glade, CloverPatch, -0.52, 0.86, 0.92f, 0.9f, 0.85f, 0.004f, 35.f, 2310u, 1.06f);
        addInst(glade, CloverPatch, -0.26, 0.98, 0.84f, 3.1f, 0.85f, 0.004f, 35.f, 2311u, 1.06f);
        addInst(glade, CloverPatch, -0.76, 1.04, 0.82f, 2.2f, 0.85f, 0.004f, 35.f, 2313u, 1.06f);
        addInst(glade, CloverPatch, 0.44, 1.94, 0.78f, 1.5f, 0.85f, 0.004f, 35.f, 2312u, 1.04f);
      }

      // =====================================================================
      // 2. RECEDING LUMINOUS SILVERY BIRCH BACKDROP BEHIND HOLLOW NURSE LOG
      //    Placed at z = 5.4..15.5m with lush receding birch trunks & dappled
      //    golden autumn canopies catching diagonal sunbeams behind the bird
      //    (ZERO blank white sky holes, and keeps micro-woodland at (1.4, 10.5) clear!).
      // =====================================================================
      struct BirchSpec { MeshKind kind; double x, z; float sc, yaw; };
      constexpr BirchSpec floorBackdrop[] = {
          {BirchTree, -4.4,  5.8, 0.39f, 0.6f}, {BirchTree, -2.4,  6.2, 0.42f, 1.9f},
          {BirchTree, -1.2,  6.6, 0.41f, 0.4f}, {BirchTree, -0.4,  7.4, 0.43f, 1.8f},
          {BirchTree,  1.1,  7.6, 0.41f, 3.1f}, {BirchTree,  2.5,  6.8, 0.42f, 4.7f},
          {BirchTree,  4.4,  6.2, 0.41f, 5.1f}, {SpruceB,    6.2,  6.8, 0.40f, 1.5f},
          {BirchTree,  3.5,  5.3, 0.42f, 2.3f}, {SpruceA,    4.9,  5.5, 0.40f, 0.9f},
          {SpruceA,   -4.0,  8.8, 0.37f, 1.1f}, {BirchTree, -2.0,  9.2, 0.44f, 2.7f},
          {BirchTree, -0.7,  9.8, 0.44f, 0.9f}, {BirchTree,  2.8,  8.6, 0.43f, 4.2f},
          {BirchTree,  4.6,  8.4, 0.42f, 1.4f}, {SpruceA,    6.4,  9.0, 0.40f, 2.9f},
          {BirchTree, -5.2,  8.2, 0.40f, 3.8f}, {BirchTree,  0.3, 11.4, 0.44f, 5.3f},
          {BirchTree, -2.8, 11.2, 0.43f, 1.2f}, {BirchTree,  5.2, 10.8, 0.42f, 0.7f},
          {BirchTree,  3.8, 12.2, 0.42f, 4.0f}, {BirchTree, -1.5, 12.4, 0.45f, 2.4f},
          {BirchTree,  1.8, 13.6, 0.46f, 1.1f}, {BirchTree,  0.6, 14.4, 0.48f, 3.7f},
          {SpruceA,   -0.4, 15.2, 0.44f, 0.8f}, {SpruceB,    3.2, 15.0, 0.45f, 2.6f},
      };
      int bi = 0;
      for (const auto &b : floorBackdrop)
        addInst(glade, b.kind, b.x, b.z, b.sc, b.yaw, 0.04f, 0.12f, 20.f, 3000u + bi++);

      // =====================================================================
      // 3. WOODLAND-CANOPY OPEN VALLEY COMPOSITION (HERO REAL BRANCHING TREES!)
      //    Open breathing spacing on the left so individual pale fluted ash +
      //    blue-green spruce silhouettes breathe against blue sky & sunbeams!
      //    Heartwood splits aimed squarely toward camera via exact yaw algebra!
      // =====================================================================
      // Far-left foreground massive pale fluted ash trunk framing left margin (crown rises cleanly ABOVE top-left!)
      // + slender leaning twin angling gracefully behind it with lush green crotch ferns!
      addInst(glade, FlutedAshA, -19.8, 19.2, 1.88f, -2.28f, 0.04f, 0.25f, 420.f, 4001u);
      addInst(glade, FlutedAshB, -21.5, 26.2, 0.86f, -1.68f, 0.05f, 0.22f, 420.f, 4002u);

      // Left-midground iconic breathing pair:
      // 1) Unobstructed tall tiered blue-emerald Highland Spruce silhouetted cleanly against blue sky!
      // 2) Hero pale silvery-ash fluted umbrella tree with glowing golden heartwood split facing camera!
      addInst(glade, SpruceA, -14.2, 41.2, 1.26f, 0.72f, 0.04f, 0.22f, 480.f, 4003u);
      addInst(glade, FlutedAshA, -4.2, 34.5, 1.14f, -1.70f, 0.04f, 0.22f, 480.f, 4004u);
      // Delicate young autumn sapling standing in front-left of the hero fluted timber tree!
      addInst(glade, FlutedAshSapling, -8.6, 28.8, 0.90f, 1.25f, 0.06f, 0.08f, 260.f, 4005u);
      // Misty sunlit background golden umbrella tree recessed behind left spruce in the diagonal sunbeams!
      addInst(glade, FlutedAshA, -27.5, 56.0, 1.16f, -1.95f, 0.04f, 0.22f, 480.f, 4006u);
      addInst(glade, BirchTree, -19.5, 62.0, 1.06f, 0.90f, 0.04f, 0.20f, 480.f, 4007u);

      // Right-ridge framing clusters (beyond the wide sky-reflecting rocky creek — matching target!).
      addInst(glade, FlutedAshA, 25.5, 62.0, 1.04f, -1.25f, 0.04f, 0.22f, 520.f, 4010u);
      addInst(glade, FlutedAshB, 33.5, 68.0, 1.06f, -1.15f, 0.04f, 0.22f, 520.f, 4011u);
      addInst(glade, SpruceA, 42.5, 64.0, 1.18f, 2.20f, 0.04f, 0.22f, 520.f, 4012u);
      addInst(glade, SpruceB, 52.0, 74.0, 1.12f, 0.55f, 0.04f, 0.22f, 520.f, 4013u);
      addInst(glade, FlutedAshA, 19.0, 78.0, 0.96f, -1.35f, 0.04f, 0.22f, 520.f, 4014u);

      // Distant misty forested ridges framing the OPEN valley corridor (z = 85 .. 220 m)!
      struct RidgeTree { MeshKind kind; double x, z; float sc; };
      constexpr RidgeTree distantRidges[] = {
          {SpruceB, -34., 66., 1.18f}, {FlutedAshA, -26., 78., 1.10f},
          {SpruceA, -16., 84., 1.15f}, {SpruceB, -9., 92., 1.08f},
          {BirchTree, -22., 96., 1.12f}, {SpruceA, -36., 94., 1.24f},
          {FlutedAshB, -45., 82., 1.18f}, {SpruceB, -18., 114., 1.22f},
          {FlutedAshA, -29., 122., 1.20f}, {SpruceA, -8., 128., 1.16f},
          {SpruceB, -42., 135., 1.28f}, {FlutedAshA, -20., 148., 1.24f},
          {SpruceA, -32., 165., 1.32f}, {SpruceB, -12., 172., 1.26f},
          {FlutedAshA, 22., 88., 1.04f}, {SpruceA, 32., 90., 1.14f},
          {FlutedAshB, 42., 86., 1.12f}, {SpruceB, 56., 94., 1.22f},
          {FlutedAshA, 26., 110., 1.16f}, {SpruceA, 38., 114., 1.22f},
          {BirchTree, 18., 120., 1.08f}, {SpruceB, 50., 122., 1.26f},
          {FlutedAshB, 30., 138., 1.20f}, {SpruceA, 44., 144., 1.28f},
          {SpruceB, 20., 156., 1.22f}, {FlutedAshA, 36., 170., 1.26f},
          {SpruceA, 58., 164., 1.32f},
          {SpruceA, -52., 195., 1.40f}, {FlutedAshA, -38., 205., 1.32f},
          {SpruceB, -24., 212., 1.38f}, {SpruceA, -10., 218., 1.34f},
          {FlutedAshB, 4., 224., 1.28f}, {SpruceB, 18., 218., 1.36f},
          {SpruceA, 34., 212., 1.40f}, {FlutedAshA, 48., 204., 1.34f},
          {SpruceB, 64., 198., 1.42f},
      };
      int ri = 0;
      for (const auto &rt : distantRidges) {
        addInst(glade, rt.kind, rt.x, rt.z, rt.sc, float(rt.x * 0.71 + rt.z * 0.29),
                0.04f, 0.25f, 520.f, 4500u + ri++);
      }

      // Far-right crisp faceted snow-ridged alpine massif peeking cleanly along the far-right horizon!
      addInst(glade, AlpinePeak, 840.0, 1140.0, 335.0f, 0.08f, 0.0f, -22.0f, 2600.f, 4900u);

      // =====================================================================
      // 4. REAL 3D ROCKY CREEK: LARGE MOSSY GRANITE BOULDERS & WIDE WATER MESH
      // =====================================================================
      std::vector<std::array<double, 3>> emergentRocks;
      for (int i = 0; i < 66; ++i) {
        double z = 14.0 + i * 2.08 + (hash01(5000u + i * 7u) - 0.5) * 0.90;
        double cx = creekCenterX(z), hw = creekHalfWidth(z);
        double fgBoost = 1.0 + 0.42 * std::max(0.0, 1.0 - (z - 14.0) / 38.0);
        for (int side : {-1, 1}) {
          double bx = cx + side * (hw * (0.76 + 0.28 * hash01(5100u + i * 11u + (side > 0 ? 1u : 2u))));
          float sc = float((0.92 + 0.95 * hash01(5200u + i * 13u + (side > 0 ? 3u : 5u))) * fgBoost);
          addInst(glade, MossyRiverCobble, bx, z, sc, hash01(5300u + i * 17u) * 6.28f,
                  0.80f, 0.10f * sc, 240.f, 5400u + i * 2 + (side > 0 ? 1 : 0));
          emergentRocks.push_back({bx, z, 0.92 * sc});
        }
        // Emergent mossy emerald-capped granite boulders stepping across the wider stream & creating white riffles!
        if (i % 2 == 0 || z < 46.0) {
          double rx = cx + (hash01(5500u + i * 19u) * 2.0 - 1.0) * (hw * 0.58);
          float rsc = float((0.66 + 0.72 * hash01(5600u + i * 23u)) * (0.85 + 0.30 * (fgBoost - 1.0)));
          addInst(glade, MossyRiverCobble, rx, z + 0.45, rsc, hash01(5700u + i * 29u) * 6.28f,
                  0.82f, 0.14f * rsc, 230.f, 5800u + i);
          emergentRocks.push_back({rx, z + 0.45, 0.98 * rsc});
        }
      }
      buildCreekMesh(glade, ground, emergentRocks);

      // =====================================================================
      // 5. DENSE 3D INSTANCED FOREST-FLOOR LEAF CARPET, MOSS MATS & FERNS!
      //    ~780 FallenLeafPatch + 280 lush moss cushions + 320 autumn ferns
      //    carpeting BOTH valley banks cleanly (ZERO bare dirt hillside on right!).
      // =====================================================================
      if (!snowy) {
        for (int i = 0; i < 780; ++i) {
          double u = hash01(6000u + i * 7u);
          double z = 16.0 + u * u * 86.0;
          double xSpan = std::min(56.0, 1.18 * z + 8.0);
          double x = (hash01(6000u + i * 11u) * 2.0 - 1.0) * xSpan;
          if (inCreek(x, z, 0.35)) continue;
          float sc = 1.22f + 0.80f * hash01(6000u + i * 13u);
          addInst(glade, FallenLeafPatch, x, z, sc, hash01(6000u + i * 17u) * 6.28f,
                  0.92f, 0.01f, 165.f, 6100u + i);
        }
        for (int i = 0; i < 280; ++i) {
          double u = hash01(6500u + i * 7u);
          double z = 16.0 + u * u * 74.0;
          double xSpan = std::min(48.0, 1.08 * z + 7.0);
          double x = (hash01(6500u + i * 11u) * 2.0 - 1.0) * xSpan;
          if (inCreek(x, z, 0.35)) continue;
          float sc = 1.25f + 1.35f * hash01(6500u + i * 13u);
          addInst(glade, VelvetMossCushion, x, z, sc, hash01(6500u + i * 17u) * 6.28f,
                  0.88f, 0.04f, 145.f, 6600u + i);
        }
        for (int i = 0; i < 320; ++i) {
          double u = hash01(7000u + i * 7u);
          double z = 16.5 + u * u * 80.0;
          double xSpan = std::min(52.0, 1.12 * z + 7.0);
          double x = (hash01(7000u + i * 11u) * 2.0 - 1.0) * xSpan;
          if (inCreek(x, z, 0.45)) continue;
          float sc = 0.88f + 0.86f * hash01(7000u + i * 13u);
          addInst(glade, AutumnFernTuft, x, z, sc, hash01(7000u + i * 17u) * 6.28f,
                  0.75f, 0.02f, 150.f, 7100u + i);
        }
      }
      gladeKept = byKind;
      gladeKeptFor = int(snowy);
    }

    // =======================================================================
    // 6. PROCEDURAL STREAMING NORTHERN WOODLAND STAND OUTSIDE THE HERO GLADE
    //    Populates real branching fluted ash, spruce, birch & 3D leaf carpets
    //    across the surrounding northern woodland terrain!
    // =======================================================================
    // Trees come from a fixed cube-sphere grid: cell ids, seeds and tree feet
    // depend only on world position, never on the observer.
    // The stand is gathered around the held cell's centre, so a cell's
    // contents never depend on where in it the observer stood.
    const int cells = world_grid::cellsPerFace(streamSpacing);
    std::map<world_grid::Cell, std::vector<CpuInstance>> cellsNow;
    world_grid::forEachCellNear(world_grid::centreOf(cachedCell, cells), cells,
                                streamReach + .5 * streamSpacing, [&](const world_grid::Cell &cell, Axis cellDir) {
      if (auto kept = cellKept.find(cell); kept != cellKept.end()) {
        for (const CpuInstance &ci : kept->second)
          byKind[ci.kind].push_back(stamped(ci));
        cellsNow.emplace(cell, std::move(kept->second));
        return;
      }
      ++cellsBuilt;
      // An empty cell is kept as well, so it is not surveyed again.
      auto &fresh = cellsNow[cell];
      double dGlade = std::sqrt(std::max(0., 2. - 2. * inner(cellDir, glade.up))) * radius;
      if (dGlade < 155.) return; // Leave composed hero valley & glade clean!
      float h = ground(cellDir);
      float w = woodlandWeight(land, cellDir, h);
      if (w < 0.12f) return;
      uint32_t cSeed = world_grid::seedOf(cell, 7717u);
      int treesInCell = 2 + int(w * 3.f);
      for (int t = 0; t < treesInCell; ++t) {
        uint32_t s = scramble(cSeed + uint32_t(t) * 97u);
        Axis td = world_grid::pointIn(cell, cells, 0.04 + 0.92 * hash01(s + 1u),
                                      0.04 + 0.92 * hash01(s + 2u));
        float th = ground(td);
        if (woodlandWeight(land, td, th) < 0.10f) continue;
        float pick = hash01(s + 3u);
        MeshKind mk = pick < 0.34f ? FlutedAshA
                    : pick < 0.56f ? FlutedAshB
                    : pick < 0.78f ? SpruceA
                    : pick < 0.92f ? SpruceB
                                   : BirchTree;
        float sc = 0.85f + 0.42f * hash01(s + 4u);
        Axis east, north;
        world_grid::tangentFrame(td, east, north);
        addInst(Chart{td, east, north}, mk, 0., 0., sc, hash01(s + 5u) * 6.28f,
                0.04f, 0.24f, 440.f, s);
        fresh.push_back(byKind[mk].back());
      }
    });
    cellKept = std::move(cellsNow);
    publishSolids();
    ++populations;
    ++revision;
  }

  static bool isTree(MeshKind k) {
    return k == FlutedAshA || k == FlutedAshB || k == FlutedAshSapling ||
           k == SpruceA || k == SpruceB || k == BirchTree;
  }

  // Trunk rings traced from each tree's bark vertices, and the full hull of
  // solid rock kinds, so collision follows the drawn mesh.
  // Free leaf, blade, frond and twig ends of the undergrowth, for the dew.
  std::array<std::vector<foliage_tips::Tip>, MeshKindCount> dewTips{};
  void buildDewTips(const MeshBuilder &mb) {
    for (MeshKind k : {HeroPleatedLeaf, AutumnFernTuft, HeroAmberBlades, FineGrassTuft,
                       CloverPatch, BlackberrySprig}) {
      // Bark (0) carries its scar mask in the flex slot; berries (18) are no leaf.
      dewTips[k] = foliage_tips::extract(
          mb.vertices, mb.indices, slices[k].firstIndex, slices[k].indexCount,
          [](const Vertex &v) { return foliage_tips::P3{v.pos.x, v.pos.y, v.pos.z}; },
          [](const Vertex &v) { return v.extra.y; },
          [](const Vertex &v) {
            const int mat = int(v.uvMat.z + 0.5f);
            return mat != 0 && mat != 18;
          });
    }
  }

  void buildSolidShapes(const MeshBuilder &mb) {
    for (int k = 0; k < MeshKindCount; ++k) {
      const MeshKind kind = MeshKind(k);
      const auto &slice = slices[k];
      if (kind == MossyRiverCobble) {
        auto shape = std::make_shared<solid_props::Shape>();
        for (uint32_t i = slice.firstIndex; i + 2 < slice.firstIndex + slice.indexCount; i += 3)
          shape->add(mb.vertices[mb.indices[i]].pos, mb.vertices[mb.indices[i + 1]].pos,
                     mb.vertices[mb.indices[i + 2]].pos);
        solidShapes[k] = shape;
        continue;
      }
      if (!isTree(kind))
        continue;
      std::vector<V3> bark;
      std::vector<bool> seen(mb.vertices.size(), false);
      for (uint32_t i = slice.firstIndex; i < slice.firstIndex + slice.indexCount; ++i) {
        uint32_t v = mb.indices[i];
        if (seen[v]) continue;
        seen[v] = true;
        int mat = int(mb.vertices[v].uvMat.z + 0.5f);
        if (mat == 0 || mat == 3 || mat == 6) bark.push_back(mb.vertices[v].pos);
      }
      solidShapes[k] = solid_props::traceTrunk(bark);
    }
  }

  void publishSolids() const {
    std::vector<solid_props::Solid> solids;
    for (int k = 0; k < MeshKindCount; ++k) {
      if (!solidShapes[k] || solidShapes[k]->tris.empty()) continue;
      const auto surface = isTree(MeshKind(k)) ? solid_props::Surface::Bark
                                               : solid_props::Surface::Rock;
      for (const auto &ci : byKind[k])
        solids.push_back(solid_props::make(ci.foot, ci.right, ci.up, ci.back, ci.scale,
                                           surface, uint16_t(k), solidShapes[k]));
    }
    solid_props::registry().publish(solid_props::Source::WoodlandTrees, std::move(solids));
  }

public:
  static constexpr double streamSpacing = 42.0, streamReach = 250.0;
  FoliageRenderer() = default;
  FoliageRenderer(const FoliageRenderer &) = delete;
  ~FoliageRenderer() {
    if (initialized)
      solid_props::registry().clear(solid_props::Source::WoodlandTrees);
    GLuint bufs[]{vbo, ebo, creekVbo, creekEbo};
    glDeleteBuffers(4, bufs);
    GLuint vaos[]{vao, creekVao};
    glDeleteVertexArrays(2, vaos);
  }
  uint64_t obstacleRevision() const { return revision; }
  uint64_t populateCount() const { return populations; }
  // Streamed cells and glades placed from the ground rather than reused.
  uint64_t cellBuildCount() const { return cellsBuilt; }
  uint64_t gladeBuildCount() const { return gladesBuilt; }
  bool drawing() const { return active; }
  // Every streamed instance with its world foot (tests and tools).
  template <class F> void forEachInstance(F &&f) const {
    for (int k = 0; k < MeshKindCount; ++k)
      for (const auto &ci : byKind[k])
        f(MeshKind(k), ci.foot);
  }
  // Every drawn undergrowth instance that has free leaf ends, with those ends
  // in mesh space: f(kind, foot, right, up, back, scale, phase, reach, tips).
  template <class F> void forEachDewAnchor(F &&f) const {
    if (!active)
      return;
    for (int k = 0; k < MeshKindCount; ++k) {
      if (dewTips[k].empty())
        continue;
      for (const auto &ci : byKind[k])
        f(k, ci.foot, ci.right, ci.up, ci.back, ci.scale, ci.phase, ci.reach, dewTips[k]);
    }
  }

  void setQuality(int q) noexcept {
    q = std::clamp(q, 0, 2);
    indirect.setQuality(q == 0 ? 0.55f : (q == 1 ? 0.78f : 1.0f),
                        q == 0 ? 0.45f : (q == 1 ? 0.75f : 1.0f));
    turf.enabled = (q > 0);
  }

  void prepare(const RenderFrame &frame, const Geography &land, const Ground &ground,
               const SeasonState &season) {
    Axis eyeDir = normalized(frame.eyeD);
    float eyeH = ground(eyeDir);
    float w = woodlandWeight(land, eyeDir, eyeH);
    const Chart glade = reviewChart();
    double gladeDist = std::sqrt(std::max(0., 2. - 2. * inner(eyeDir, glade.up))) * radius;
    // Hysteresis keeps a woodland edge from switching the layer on and off.
    const bool was = active;
    active = (w > (was ? 0.035f : 0.05f) || gladeDist < (was ? 400. : 380.)) &&
             (std::sqrt(inner(frame.eyeD, frame.eyeD)) - radius < (was ? 2500. : 2400.));
    if (!active) {
      if (was) {
        cachedCell = {};
        solid_props::registry().clear(solid_props::Source::WoodlandTrees);
      }
      return;
    }

    ensureInit();
    // Strong winter detection from both snowpack depth and freezing temperature so
    // woodland-winter sheds 98.5% of deciduous leaves (ZERO green winter leaves!).
    float snow = std::max(ease(0.004f, 0.030f, season.climate.snowpackM),
                          ease(1.5f, -2.5f, season.climate.tempC));
    float phase = season.flora.phenology;
    float autumn = ease(0.66f, 0.80f, phase) * (1.f - ease(0.94f, 1.f, phase)) * (1.f - snow);
    // Shed 100% of broadleaf leaves in deep winter snow (zero stray floating leaves on bare winter twigs!).
    float retain = snow > 0.45f ? 0.0f
                                : std::clamp((0.02f + 0.98f * season.flora.canopyVitality) * (1.f - 0.985f * snow), 0.0f, 1.f);
    creekSnow = snow;

    const world_grid::Cell cell =
        world_grid::track(cachedCell, eyeDir, world_grid::cellsPerFace(streamSpacing));
    if (cell != cachedCell ||
        std::abs(snow - cachedSnow) > 0.04f || std::abs(autumn - cachedAutumn) > 0.04f) {
      cachedCell = cell;
      cachedSnow = snow;
      cachedAutumn = autumn;
      populate(land, ground, eyeDir, snow, autumn, retain);
      uploadInstances();
    }
    // Per frame only the double-precision cell origin is rebased.
    indirect.beginFrame(frame);
  }

  void drawCasters(const RenderFrame &frame, const Matrix &lightVP,
                   float windStrength, int cascade = 0,
                   bool overhead = false) const {
    if (!active || indirect.instanceCount() == 0) return;
    if (!overhead && cascade >= 2) return;
    int slot = indirect.cull(foliage_indirect::casterFrustum(lightVP), casterMask(cascade, overhead));
    if (slot < 0) return;
    casterProg->use();
    casterProg->set("lightVP", lightVP);
    casterProg->set("windTime", float(frame.time));
    casterProg->set("windStrength", windStrength);
    indirect.bindForDraw(*casterProg);
    glBindTextureUnit(0, textures.leafColor);
    glBindTextureUnit(2, textures.needleColor);
    glBindTextureUnit(4, textures.fernColor);
    glBindVertexArray(vao);
    glDisable(GL_CULL_FACE);
    indirect.draw(slot);
    glBindVertexArray(0);
  }

  void drawOpaque(const RenderFrame &frame, const SurfaceLighting &light, float windStrength) const {
    if (!active) return;
    Matrix proj = sceneProjection(frame);
    gbuffer::drawTargets(true);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(sceneDepthFunc(frame));
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);

    // 1. Real 3D rocky creek water surface (if in review glade).
    if (creekIndexCount > 0) {
      V3 originRel = (creekOriginD - frame.eyeD).render();
      if (dot(originRel, originRel) < 420.f * 420.f) {
        creekProg->use();
        light.apply(*creekProg, 9);
        creekProg->set("projection", proj);
        creekProg->set("originRel", originRel);
        creekProg->set("forwardDir", frame.forward);
        creekProg->set("rightDir", frame.right);
        creekProg->set("upDir", frame.up);
        creekProg->set("waterTime", float(std::fmod(frame.time, 1000.)));
        creekProg->set("snowCover", creekSnow);
        creekProg->set("creekUp", normalized(creekOriginD).render());
        glBindVertexArray(creekVao);
        glDrawElements(GL_TRIANGLES, GLsizei(creekIndexCount), GL_UNSIGNED_INT, nullptr);
      }
    }

    // 2. Real 3D branching trees, alpha-cutout leaf/needle cards & dense 3D floor clutter!
    int slot = indirect.instanceCount()
                   ? indirect.cull(foliage_indirect::frameFrustum(frame, maxReach), ~0u)
                   : -1;
    if (slot >= 0) {
      sceneProg->use();
      light.apply(*sceneProg, 9);
      sceneProg->set("projection", proj);
      sceneProg->set("forwardDir", frame.forward);
      sceneProg->set("rightDir", frame.right);
      sceneProg->set("upDir", frame.up);
      sceneProg->set("windTime", float(frame.time));
      sceneProg->set("windStrength", windStrength);
      sceneProg->set("rainWetness", light.sky.wetness);
      sceneProg->set("hasBark", int(textures.barkColor && textures.barkNormal));
      sceneProg->set("hasMoss", int(textures.mossColor && textures.mossNormal));
      bindTextures();
      turf.bind(*sceneProg, frame);
      indirect.bindForDraw(*sceneProg);
      glBindVertexArray(vao);
      indirect.draw(slot);
      glBindVertexArray(0);
    }
    gbuffer::drawTargets(false);
  }
};

} // namespace planet::woodland_foliage
