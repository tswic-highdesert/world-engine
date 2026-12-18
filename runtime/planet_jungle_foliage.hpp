#pragma once
#include "asset_paths.hpp"
#include "planet_biosphere.hpp"
#include "planet_foliage_indirect.hpp"
#include "planet_foliage_tips.hpp"
#include "planet_jungle_props.hpp"
#include "planet_tide_gate.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

// Real 3D branching Monsoon Jungle canopy trees, mid-story tree ferns, glossy
// deeply-ribbed emerald/crimson hero rosettes with glowing hanging amber nectar
// bells, dense 3D jungle-floor micro-clutter (braided mossy roots, curled
// copper fallen leaves, arching ferns & fiddleheads), and translucent cascading
// white waterfalls + plunge spray & stratified hillside mist ribbons.
// Zero Tripo tree .glb/.pbrbin blobs are ever used.
namespace planet::jungle_foliage {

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

enum MeshKind {
  VaultCanopyTreeA = 0,
  VaultCanopyTreeB,
  JungleTreeFern,
  HeroCanopyRosette,
  CanopyForegroundSpray,
  FloorFernTuft,
  BraidedMossyRoots,
  CopperLeafDrift,
  FloorRosetteHero,
  HangingNectarCluster,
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
  float shadeBias;
  V3 back;
  float crimsonMix;
};
static_assert(sizeof(GpuInstance) == 64);

struct CpuInstance {
  MeshKind kind;
  Axis foot;
  V3 right, up, back;
  float scale;
  float phase;
  float shadeBias;
  float crimsonMix;
  float reach;
};

struct MeshSlice {
  uint32_t firstIndex = 0;
  uint32_t indexCount = 0;
};

// Translucent waterfall ribbons, plunge spray clouds, and diagonal hillside mist bands.
struct EffectVertex {
  V3 pos;    // offset from anchorD in metres
  V3 normal; // facing normal
  V3 uvKind; // u (0..1), v (0..1 top->bottom), kind (0=waterfall, 1=plungeMist, 2=hillMist)
  float seed;
};
static_assert(sizeof(EffectVertex) == 40);

// ---- Procedural High-Resolution Tropical Botanical Alpha-Cutout Textures ----

struct BotanicalTextures {
  GLuint frondColor = 0, frondNormal = 0;
  GLuint clusterColor = 0, clusterNormal = 0;
  GLuint fernColor = 0;
  GLuint litterColor = 0;
  GLuint barkColor = 0, barkNormal = 0;
  GLuint mossColor = 0;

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
    float fx = x - float(ix), fy = y - float(iy);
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
    bakeRibbedFrond();
    bakeTropicalCluster();
    bakeTreeFernFrond();
    bakeFallenLeaves();
    auto data = fs::path(WORLD_DATA_DIR);
    auto loadOpt = [&](const char *rel) -> GLuint {
      return fs::exists(data / rel) ? ::texture(data / rel) : 0;
    };
    barkColor = loadOpt("forest_bark/albedo.png");
    barkNormal = loadOpt("forest_bark/normal.png");
    mossColor = loadOpt("root_vault_bank/moss.png");
  }

  ~BotanicalTextures() {
    GLuint all[]{frondColor, frondNormal, clusterColor, clusterNormal,
                 fernColor,  litterColor, barkColor,    barkNormal,
                 mossColor};
    glDeleteTextures(9, all);
  }

  static void encodeNormals(int S, const std::vector<float> &height, float scale,
                            std::vector<uint8_t> &nrm) {
    for (int y = 0; y < S; ++y) {
      for (int x = 0; x < S; ++x) {
        int xm = std::max(0, x - 1), xp = std::min(S - 1, x + 1);
        int ym = std::max(0, y - 1), yp = std::min(S - 1, y + 1);
        float dx = (height[y * S + xp] - height[y * S + xm]) * scale;
        float dy = (height[yp * S + x] - height[ym * S + x]) * scale;
        V3 n = unit({-dx, -dy, 1.f});
        size_t idx = size_t(y * S + x) * 4;
        nrm[idx + 0] = uint8_t(std::clamp(int((n.x * .5f + .5f) * 255.f), 0, 255));
        nrm[idx + 1] = uint8_t(std::clamp(int((n.y * .5f + .5f) * 255.f), 0, 255));
        nrm[idx + 2] = uint8_t(std::clamp(int((n.z * .5f + .5f) * 255.f), 0, 255));
        nrm[idx + 3] = 255;
      }
    }
  }

  // Deeply parallel-ribbed glossy tropical Vault / elephant-ear leaf blade with
  // sweeping arched lateral veins, pointed drip-tip, and crisp alpha cutout.
  void bakeRibbedFrond() {
    constexpr int S = 512;
    std::vector<uint8_t> col(S * S * 4, 0), nrm(S * S * 4, 128);
    std::vector<float> height(S * S, 0.f);
    for (int y = 0; y < S; ++y) {
      for (int x = 0; x < S; ++x) {
        float u = (x + .5f) / S;
        float v = (y + .5f) / S;
        float dx = (u - .5f) * 2.f; // -1..1
        float absX = std::abs(dx);
        // Broad cordate-ovate tropical blade tapering to an elegant drip-tip.
        float env = std::sin(std::clamp((v - 0.04f) / 0.94f, 0.f, 1.f) * float(pi));
        float halfW = 0.88f * std::pow(std::max(0.f, env), 0.52f) *
                      (1.f - 0.24f * ease(0.55f, 0.96f, v)) *
                      (0.96f + 0.04f * std::sin(v * 34.f));
        float petiole = (v > 0.01f && v < 0.14f && absX < 0.055f * (1.f - v * 2.5f)) ? 1.f : 0.f;
        float inside = (1.f - ease(halfW - 0.03f, halfW + 0.012f, absX)) *
                       ease(0.035f, 0.085f, v) * (1.f - ease(0.965f, 0.992f, v));
        float alpha = std::max(petiole, inside);

        // Sweeping parallel lateral ribs radiating cleanly from the central midrib.
        float ribCoord = (v * 11.5f - std::pow(absX, 0.88f) * 2.9f) * float(pi);
        float ribWave = std::cos(ribCoord);
        float ribRidge = std::pow(0.5f + 0.5f * ribWave, 1.45f);
        float midrib = std::exp(-absX * absX * 420.f) * (1.f - ease(0.84f, 0.98f, v));
        float fineVein = 0.5f + 0.5f * std::cos((v * 42.f + absX * 14.f) * float(pi));
        float micro = valNoise2(u * 24.f, v * 24.f, 411u);
        height[y * S + x] = (0.48f * ribRidge + 0.42f * midrib + 0.05f * fineVein + 0.05f * micro) * alpha;

        // Lush waxy deep rainforest emerald-jade with slightly brighter olive ribs.
        float tipLight = ease(0.45f, 0.95f, v);
        float r = 0.09f + 0.09f * ribRidge + 0.06f * midrib + 0.04f * tipLight + 0.03f * micro;
        float g = 0.24f + 0.17f * ribRidge + 0.11f * midrib + 0.08f * tipLight + 0.04f * micro;
        float b = 0.06f + 0.04f * ribRidge + 0.02f * midrib + 0.02f * micro;
        size_t idx = size_t(y * S + x) * 4;
        col[idx + 0] = uint8_t(std::clamp(int(r * 255.f), 0, 255));
        col[idx + 1] = uint8_t(std::clamp(int(g * 255.f), 0, 255));
        col[idx + 2] = uint8_t(std::clamp(int(b * 255.f), 0, 255));
        col[idx + 3] = uint8_t(std::clamp(int(alpha * 255.f), 0, 255));
      }
    }
    encodeNormals(S, height, 6.5f, nrm);
    frondColor = uploadRGBA(S, S, col, true, true);
    frondNormal = uploadRGBA(S, S, nrm, false, true);
  }

  // Multi-leaflet tropical broadleaf canopy spray (21 fine delicate glossy
  // pointed rainforest leaflets radiating from forked woody twigs — lacy,
  // crisp silhouettes at both close-up and aerial canopy distances!).
  void bakeTropicalCluster() {
    constexpr int S = 512;
    std::vector<uint8_t> col(S * S * 4, 0), nrm(S * S * 4, 128);
    std::vector<float> height(S * S, 0.f);
    struct Leaflet {
      float cx, cy, angle, len, wid, tone;
    };
    constexpr Leaflet leaves[] = {
        // Upper crown tips
        {0.50f, 0.74f,  0.00f, 0.21f, 0.068f, 1.12f},
        {0.44f, 0.68f, -0.42f, 0.20f, 0.064f, 1.06f},
        {0.56f, 0.68f,  0.42f, 0.20f, 0.064f, 1.08f},
        {0.34f, 0.64f, -0.78f, 0.21f, 0.066f, 1.04f},
        {0.66f, 0.64f,  0.78f, 0.21f, 0.066f, 1.00f},
        // Left lateral branchlet
        {0.28f, 0.54f, -1.18f, 0.22f, 0.068f, 0.96f},
        {0.24f, 0.44f, -1.54f, 0.20f, 0.064f, 0.88f},
        {0.36f, 0.50f, -0.68f, 0.19f, 0.062f, 0.98f},
        {0.34f, 0.38f, -1.12f, 0.20f, 0.062f, 0.86f},
        {0.28f, 0.30f, -1.68f, 0.18f, 0.058f, 0.80f},
        // Right lateral branchlet
        {0.72f, 0.54f,  1.18f, 0.22f, 0.068f, 0.98f},
        {0.76f, 0.44f,  1.54f, 0.20f, 0.064f, 0.90f},
        {0.64f, 0.50f,  0.68f, 0.19f, 0.062f, 1.02f},
        {0.66f, 0.38f,  1.12f, 0.20f, 0.062f, 0.88f},
        {0.72f, 0.30f,  1.68f, 0.18f, 0.058f, 0.82f},
        // Central & lower shoots with airy gaps between sprigs
        {0.50f, 0.54f,  0.14f, 0.20f, 0.065f, 1.05f},
        {0.46f, 0.42f, -0.34f, 0.19f, 0.062f, 0.92f},
        {0.54f, 0.42f,  0.34f, 0.19f, 0.062f, 0.95f},
        {0.44f, 0.28f, -0.88f, 0.18f, 0.058f, 0.84f},
        {0.56f, 0.28f,  0.88f, 0.18f, 0.058f, 0.86f},
        {0.50f, 0.22f, -0.06f, 0.17f, 0.056f, 0.82f},
    };
    for (int y = 0; y < S; ++y) {
      for (int x = 0; x < S; ++x) {
        float u = (x + .5f) / S;
        float v = (y + .5f) / S;
        float bestA = 0.f, bestH = 0.f;
        float outR = 0.07f, outG = 0.18f, outB = 0.04f;
        // Slender central & forked woody twigs
        float twig = (v > 0.04f && v < 0.72f && std::abs(u - 0.5f) < 0.010f * (1.f - v * 0.6f)) ? 1.f : 0.f;
        float forkL = (v > 0.28f && v < 0.58f && std::abs((u - 0.5f) + (v - 0.28f) * 0.82f) < 0.008f) ? 1.f : 0.f;
        float forkR = (v > 0.28f && v < 0.58f && std::abs((u - 0.5f) - (v - 0.28f) * 0.82f) < 0.008f) ? 1.f : 0.f;
        if (std::max(twig, std::max(forkL, forkR)) > 0.5f) {
          bestA = 1.f;
          bestH = 0.30f;
          outR = 0.11f;
          outG = 0.09f;
          outB = 0.045f;
        }
        for (const auto &lf : leaves) {
          float dx = u - lf.cx, dy = v - lf.cy;
          float ca = std::cos(lf.angle), sa = std::sin(lf.angle);
          float lx = dx * ca + dy * sa;
          float ly = -dx * sa + dy * ca;
          float t = ly / lf.len;
          if (t < -0.04f || t > 1.04f) continue;
          float w = lf.wid * std::sin(std::clamp(t, 0.f, 1.f) * float(pi)) *
                    (1.f - 0.26f * ease(0.55f, 1.f, t));
          float a = (1.f - ease(w - 0.010f, w + 0.006f, std::abs(lx))) *
                    ease(-0.02f, 0.05f, t) * (1.f - ease(0.94f, 1.01f, t));
          if (a > bestA) {
            bestA = a;
            float normX = std::abs(lx) / std::max(0.008f, w);
            float midrib = std::exp(-normX * normX * 28.f);
            float vein = 0.5f + 0.5f * std::cos((t * 12.f - normX * 3.2f) * float(pi));
            float mottle = valNoise2(u * 32.f, v * 32.f, 709u);
            bestH = 0.30f + 0.36f * midrib + 0.22f * vein * (1.f - normX) + 0.08f * mottle;
            float tip = ease(0.30f, 0.96f, t);
            outR = (0.09f + 0.11f * tip + 0.05f * midrib + 0.03f * mottle) * lf.tone;
            outG = (0.22f + 0.20f * tip + 0.10f * midrib + 0.05f * vein + 0.04f * mottle) * lf.tone;
            outB = (0.045f + 0.03f * tip + 0.02f * mottle) * lf.tone;
          }
        }
        height[y * S + x] = bestH * bestA;
        size_t idx = size_t(y * S + x) * 4;
        col[idx + 0] = uint8_t(std::clamp(int(outR * 255.f), 0, 255));
        col[idx + 1] = uint8_t(std::clamp(int(outG * 255.f), 0, 255));
        col[idx + 2] = uint8_t(std::clamp(int(outB * 255.f), 0, 255));
        col[idx + 3] = uint8_t(std::clamp(int(bestA * 255.f), 0, 255));
      }
    }
    encodeNormals(S, height, 5.4f, nrm);
    clusterColor = uploadRGBA(S, S, col, true, true);
    clusterNormal = uploadRGBA(S, S, nrm, false, true);
  }

  // Crisp doubly-pinnate tropical tree-fern / understory fern frond.
  void bakeTreeFernFrond() {
    constexpr int S = 512;
    std::vector<uint8_t> col(S * S * 4, 0);
    for (int y = 0; y < S; ++y) {
      for (int x = 0; x < S; ++x) {
        float u = (x + .5f) / S;
        float v = (y + .5f) / S;
        float dx = u - 0.5f;
        float absX = std::abs(dx);
        float rachis = (v > 0.02f && v < 0.96f && absX < 0.015f * (1.f - 0.72f * v)) ? 1.f : 0.f;
        float frondEnv = std::pow(std::sin(std::clamp((v - 0.05f) / 0.91f, 0.f, 1.f) * float(pi)), 0.78f);
        float maxPinnaLen = 0.45f * frondEnv;
        // 22 sweeping opposite pairs of serrated pinnae along the rachis.
        float pCoord = v * 22.f - absX * 4.2f;
        float pFrac = pCoord - std::floor(pCoord) - 0.5f;
        float segT = absX / std::max(0.01f, maxPinnaLen);
        float lobe = 0.85f + 0.15f * std::cos(segT * 18.f * float(pi));
        float pinnaHalfH = 0.34f * (1.f - 0.55f * segT) * lobe;
        float pinna = (1.f - ease(pinnaHalfH - 0.06f, pinnaHalfH + 0.05f, std::abs(pFrac))) *
                      (1.f - ease(maxPinnaLen - 0.022f, maxPinnaLen + 0.012f, absX)) *
                      ease(0.05f, 0.10f, v) * (1.f - ease(0.95f, 0.985f, v));
        float alpha = std::max(rachis, pinna);
        float n = valNoise2(u * 26.f, v * 26.f, 823u);
        float tip = ease(0.25f, 0.95f, segT) * 0.5f + ease(0.35f, 0.95f, v) * 0.5f;
        float r = rachis > 0.5f ? 0.10f : (0.09f + 0.12f * tip + 0.03f * n);
        float g = rachis > 0.5f ? 0.18f : (0.25f + 0.22f * tip + 0.05f * n);
        float b = rachis > 0.5f ? 0.04f : (0.05f + 0.04f * tip + 0.02f * n);
        size_t idx = size_t(y * S + x) * 4;
        col[idx + 0] = uint8_t(std::clamp(int(r * 255.f), 0, 255));
        col[idx + 1] = uint8_t(std::clamp(int(g * 255.f), 0, 255));
        col[idx + 2] = uint8_t(std::clamp(int(b * 255.f), 0, 255));
        col[idx + 3] = uint8_t(std::clamp(int(alpha * 255.f), 0, 255));
      }
    }
    fernColor = uploadRGBA(S, S, col, true, true);
  }

  // Curled copper-amber & burnt-sienna fallen tropical leaf blade for forest floor litter.
  void bakeFallenLeaves() {
    constexpr int S = 256;
    std::vector<uint8_t> col(S * S * 4, 0);
    for (int y = 0; y < S; ++y) {
      for (int x = 0; x < S; ++x) {
        float u = (x + .5f) / S;
        float v = (y + .5f) / S;
        float dx = (u - .5f) * 2.f;
        float env = std::sin(std::clamp((v - 0.06f) / 0.88f, 0.f, 1.f) * float(pi));
        float hw = 0.72f * std::pow(std::max(0.f, env), 0.65f);
        float alpha = (1.f - ease(hw - 0.06f, hw + 0.02f, std::abs(dx))) *
                      ease(0.05f, 0.12f, v) * (1.f - ease(0.92f, 0.98f, v));
        float vein = 0.5f + 0.5f * std::cos((v * 10.f - std::abs(dx) * 3.f) * float(pi));
        float n = valNoise2(u * 14.f, v * 14.f, 991u);
        float r = 0.44f + 0.24f * n + 0.08f * vein;
        float g = 0.17f + 0.13f * n + 0.04f * vein;
        float b = 0.035f + 0.03f * n;
        size_t idx = size_t(y * S + x) * 4;
        col[idx + 0] = uint8_t(std::clamp(int(r * 255.f), 0, 255));
        col[idx + 1] = uint8_t(std::clamp(int(g * 255.f), 0, 255));
        col[idx + 2] = uint8_t(std::clamp(int(b * 255.f), 0, 255));
        col[idx + 3] = uint8_t(std::clamp(int(alpha * 255.f), 0, 255));
      }
    }
    litterColor = uploadRGBA(S, S, col, true, true);
  }
};

// ---- Real 3D Procedural Geometry Builders ----
// Material IDs:
//   0 = Mossy furrowed rainforest bark (trunks, branches, braided roots)
//   1 = Glossy ribbed emerald-top / crimson-underside tropical frond (frondColor/Normal)
//   2 = Multi-leaflet tropical broadleaf canopy cluster (clusterColor/Normal)
//   3 = Doubly-pinnate tropical fern / tree-fern frond (fernColor)
//   4 = Translucent glowing honey-amber nectar bell pod (sculpted 3D bell!)
//   5 = Curled copper-amber fallen tropical leaf litter (litterColor)
//   6 = Plush emerald fiddlehead crozier / mossy stem accent

struct MeshBuilder {
  std::vector<Vertex> verts;
  std::vector<uint32_t> indices;

  uint32_t addVert(V3 p, V3 n, float u, float v, float mat, float ao, float flex, float seed) {
    uint32_t id = uint32_t(verts.size());
    verts.push_back({p, unit(n), {u, v, mat}, {ao, flex, seed}});
    return id;
  }

  void addTri(uint32_t a, uint32_t b, uint32_t c) {
    indices.push_back(a);
    indices.push_back(b);
    indices.push_back(c);
  }

  static void makeBasis(V3 dir, V3 &u, V3 &v) {
    V3 d = unit(dir);
    V3 ref = std::abs(d.y) < 0.92f ? V3{0.f, 1.f, 0.f} : V3{1.f, 0.f, 0.f};
    u = unit(cross(ref, d));
    v = cross(d, u);
  }

  // Tapered organic branch or fluted buttressed trunk tube along control points.
  void addTube(const std::vector<V3> &pts, const std::vector<float> &radii, int sides,
               float mat, float buttressFlutes, float aoBase, float flexBase, float flexTop,
               float seed) {
    if (pts.size() < 2) return;
    int rings = int(pts.size());
    uint32_t start = uint32_t(verts.size());
    float accLen = 0.f;
    V3 prevU{1, 0, 0}, prevV{0, 0, 1};
    for (int i = 0; i < rings; ++i) {
      float t = float(i) / float(rings - 1);
      V3 tangent = i == 0 ? (pts[1] - pts[0])
                 : i == rings - 1 ? (pts[i] - pts[i - 1])
                                  : (pts[i + 1] - pts[i - 1]);
      tangent = unit(tangent);
      if (i > 0) accLen += std::sqrt(dot(pts[i] - pts[i - 1], pts[i] - pts[i - 1]));
      V3 u, v;
      if (i == 0) {
        makeBasis(tangent, u, v);
      } else {
        u = prevU - tangent * dot(prevU, tangent);
        float l = std::sqrt(dot(u, u));
        if (l < 1e-4f) makeBasis(tangent, u, v);
        else { u = u * (1.f / l); v = cross(tangent, u); }
      }
      prevU = u;
      prevV = v;
      float rBase = radii[i];
      float ao = aoBase + (1.f - aoBase) * std::pow(t, 0.65f);
      float flex = flexBase + (flexTop - flexBase) * t;
      for (int s = 0; s <= sides; ++s) {
        float ang = float(s) / float(sides) * 2.f * float(pi);
        float flute = 1.f;
        if (buttressFlutes > 0.f) {
          float flare = std::pow(1.f - t, 2.8f);
          flute += buttressFlutes * flare * (0.45f + 0.55f * std::cos(ang * 5.f + seed * 6.28f));
        }
        float r = rBase * flute;
        V3 dir = u * std::cos(ang) + v * std::sin(ang);
        addVert(pts[i] + dir * r, dir, float(s) / float(sides) * 2.f, accLen * 0.42f,
                mat, ao, flex, seed);
      }
    }
    int stride = sides + 1;
    for (int i = 0; i < rings - 1; ++i) {
      for (int s = 0; s < sides; ++s) {
        uint32_t a = start + uint32_t(i * stride + s);
        uint32_t b = a + 1;
        uint32_t c = a + uint32_t(stride);
        uint32_t d = c + 1;
        addTri(a, c, b);
        addTri(b, c, d);
      }
    }
  }

  // Curved arched 3D botanical card (4x2 subdivided with camber & droop — zero flat billboards!).
  void addArchedCard(V3 base, V3 fwd, V3 side, V3 up, float length, float width,
                     float archRise, float tipDroop, float cup, float mat,
                     float aoBase, float flex, float seed) {
    constexpr int segL = 4;
    constexpr int segW = 2;
    uint32_t start = uint32_t(verts.size());
    for (int i = 0; i <= segL; ++i) {
      float v = float(i) / float(segL);
      float yOff = archRise * std::sin(v * float(pi)) - tipDroop * v * v;
      float dy = archRise * float(pi) * std::cos(v * float(pi)) - 2.f * tipDroop * v;
      V3 tangL = unit(fwd * length + up * dy);
      V3 nMid = unit(cross(side, tangL));
      if (dot(nMid, up) < 0.f) nMid = nMid * -1.f;
      for (int j = 0; j <= segW; ++j) {
        float u = float(j) / float(segW);
        float sx = (u - 0.5f) * 2.f; // -1..1
        float cupY = cup * (1.f - sx * sx) * std::sin(v * float(pi));
        V3 pos = base + fwd * (v * length) + side * (sx * width * 0.5f) + up * (yOff + cupY);
        V3 n = unit(nMid + side * (sx * cup * 1.4f));
        float ao = aoBase + (1.f - aoBase) * (0.35f + 0.65f * v);
        addVert(pos, n, u, v, mat, ao, flex * (0.25f + 0.75f * v), seed);
      }
    }
    int stride = segW + 1;
    for (int i = 0; i < segL; ++i) {
      for (int j = 0; j < segW; ++j) {
        uint32_t a = start + uint32_t(i * stride + j);
        uint32_t b = a + 1;
        uint32_t c = a + uint32_t(stride);
        uint32_t d = c + 1;
        addTri(a, b, c);
        addTri(b, d, c);
      }
    }
  }

  // Sculpted delicate 3D translucent honey-amber tulip nectar bell pod hanging from a fine tendril.
  void addHangingNectarBell(V3 attach, float stemLen, float bellScale, float seed) {
    V3 tip = attach + V3{0.f, -stemLen, 0.f};
    addTube({attach, attach + V3{0.f, -stemLen * 0.5f, 0.f}, tip},
            {0.005f * bellScale, 0.004f * bellScale, 0.003f * bellScale},
            4, 0.f, 0.f, 0.75f, 0.15f, 0.55f, seed);
    // Graceful slender tulip/lantern bell profile (6 rings x 8 radial segments).
    constexpr int rings = 6, segs = 8;
    constexpr float profY[rings] = {0.00f, -0.05f, -0.14f, -0.23f, -0.30f, -0.35f};
    constexpr float profR[rings] = {0.012f, 0.052f, 0.088f, 0.084f, 0.072f, 0.098f};
    uint32_t start = uint32_t(verts.size());
    for (int i = 0; i < rings; ++i) {
      float v = float(i) / float(rings - 1);
      for (int s = 0; s <= segs; ++s) {
        float ang = float(s) / float(segs) * 2.f * float(pi);
        float petal = 1.f + 0.18f * v * v * std::cos(ang * 5.f);
        float r = profR[i] * bellScale * petal;
        V3 dir{std::cos(ang), 0.f, std::sin(ang)};
        V3 p = tip + dir * r + V3{0.f, profY[i] * bellScale, 0.f};
        V3 n = unit(dir + V3{0.f, 0.40f - 0.65f * v, 0.f});
        addVert(p, n, float(s) / float(segs), v, 4.f, 0.85f + 0.15f * v, 0.65f, seed);
      }
    }
    int stride = segs + 1;
    for (int i = 0; i < rings - 1; ++i) {
      for (int s = 0; s < segs; ++s) {
        uint32_t a = start + uint32_t(i * stride + s);
        uint32_t b = a + 1;
        uint32_t c = a + uint32_t(stride);
        uint32_t d = c + 1;
        addTri(a, c, b);
        addTri(b, c, d);
      }
    }
  }

  // Dense finely-detailed multi-angled foliage spray at a branch tip (4 crossed arched leaf clusters!).
  void addLeafSpray(V3 tip, float radius, float seed, bool withCrimsonFronds) {
    for (int k = 0; k < 4; ++k) {
      float a = seed * 6.283f + float(k) * 1.5708f + (hash01(uint32_t(k * 73) + uint32_t(seed * 997.f)) - 0.5f) * 0.45f;
      float tilt = 0.18f + 0.28f * hash01(uint32_t(k * 131) + uint32_t(seed * 419.f));
      V3 fwd = unit({std::cos(a), tilt, std::sin(a)});
      V3 side = unit({-std::sin(a), 0.f, std::cos(a)});
      V3 up = unit(cross(side, fwd));
      float mat = (withCrimsonFronds && k == 3 && hash01(uint32_t(seed * 811.f)) < 0.35f) ? 1.f : 2.f;
      float len = radius * (0.95f + 0.30f * hash01(uint32_t(k * 211) + uint32_t(seed * 613.f)));
      float wid = len * (mat == 1.f ? 0.58f : 0.96f);
      addArchedCard(tip - fwd * (len * 0.14f), fwd, side, up, len, wid,
                    len * 0.18f, len * 0.24f, len * 0.06f, mat, 0.52f, 0.65f,
                    std::fmod(seed + 0.23f * k, 1.f));
    }
  }

  // 1) VaultCanopyTreeA / B: Real 3D branching multi-tiered tropical rainforest tree
  //    proportioned cleanly below the elevated canopy camera for airy undulating crowns!
  void buildVaultCanopyTree(uint32_t seed, bool tallEmergent) {
    float H = tallEmergent ? 19.5f : 13.5f;
    float baseR = tallEmergent ? 0.85f : 0.58f;
    float leanX = (hash01(seed + 1u) - 0.5f) * 1.3f;
    float leanZ = (hash01(seed + 2u) - 0.5f) * 1.3f;

    std::vector<V3> trunkPts;
    std::vector<float> trunkR;
    for (int i = 0; i <= 6; ++i) {
      float t = float(i) / 6.f;
      float sway = std::sin(t * float(pi)) * 0.42f;
      trunkPts.push_back({leanX * t + sway * (hash01(seed + 3u) - 0.5f),
                          -1.2f + (H + 1.2f) * t,
                          leanZ * t + sway * (hash01(seed + 4u) - 0.5f)});
      trunkR.push_back(baseR * std::pow(1.f - 0.78f * t, 0.85f));
    }
    addTube(trunkPts, trunkR, 6, 0.f, 0.80f, 0.34f, 0.0f, 0.22f, hash01(seed + 5u));

    // 3 overlapping tiers of spreading forked branches carrying lacy alpha-cutout broadleaf sprays.
    int tiers = tallEmergent ? 3 : 2;
    for (int tier = 0; tier < tiers; ++tier) {
      float tTier = tallEmergent ? (0.52f + 0.22f * tier) : (0.56f + 0.34f * tier);
      int branches = (tier == tiers - 1) ? 7 : 6;
      float spread = (tallEmergent ? 8.2f : 6.4f) * (1.10f - 0.14f * tier);
      V3 origin{leanX * tTier, H * tTier, leanZ * tTier};
      for (int b = 0; b < branches; ++b) {
        uint32_t bs = seed + uint32_t(tier * 97 + b * 29);
        float ang = float(b) / float(branches) * 2.f * float(pi) + tier * 0.55f +
                    (hash01(bs + 1u) - 0.5f) * 0.38f;
        float bLen = spread * (0.76f + 0.44f * hash01(bs + 2u));
        float rise = bLen * (0.20f + 0.22f * hash01(bs + 3u));
        V3 dir{std::cos(ang), 0.f, std::sin(ang)};
        V3 p0 = origin;
        V3 p1 = origin + dir * (bLen * 0.48f) + V3{0.f, rise * 0.62f, 0.f};
        V3 p2 = origin + dir * bLen + V3{0.f, rise, 0.f};
        float r0 = baseR * (0.26f - 0.04f * tier);
        addTube({p0, p1, p2}, {r0, r0 * 0.58f, r0 * 0.24f}, 5, 0.f, 0.f,
                0.46f, 0.18f, 0.45f, hash01(bs + 4u));
        for (int f = -1; f <= 1; f += 2) {
          float fang = ang + f * (0.52f + 0.22f * hash01(bs + uint32_t(f + 7)));
          V3 fdir{std::cos(fang), 0.f, std::sin(fang)};
          V3 fp = p1 + fdir * (bLen * 0.54f) + V3{0.f, rise * 0.40f, 0.f};
          addTube({p1, fp}, {r0 * 0.48f, r0 * 0.18f}, 4, 0.f, 0.f,
                  0.56f, 0.30f, 0.55f, hash01(bs + uint32_t(f + 13)));
          addLeafSpray(fp, tallEmergent ? 2.15f : 1.85f, hash01(bs + uint32_t(f + 19)), false);
        }
        addLeafSpray(p2, tallEmergent ? 2.35f : 2.00f, hash01(bs + 23u), tier == tiers - 1);
        addLeafSpray(p1 + V3{0.f, 0.5f, 0.f}, tallEmergent ? 1.95f : 1.68f, hash01(bs + 29u), false);
      }
    }
    // Airy irregular dome sprays at crown apex.
    V3 apex{leanX, H, leanZ};
    for (int c = 0; c < 5; ++c) {
      float a = float(c) * 1.2566f + hash01(seed + 80u);
      V3 cp = apex + V3{std::cos(a) * 1.8f, 0.6f + 0.5f * (c % 2), std::sin(a) * 1.8f};
      addLeafSpray(cp, tallEmergent ? 2.25f : 1.90f, hash01(seed + 85u + c), false);
    }
    addLeafSpray(apex + V3{0.f, 1.2f, 0.f}, tallEmergent ? 2.35f : 2.00f, hash01(seed + 95u), false);
  }

  // 2) JungleTreeFern: Fibrous dark scaly trunk + 14 sweeping doubly-pinnate fronds!
  void buildJungleTreeFern(uint32_t seed) {
    float H = 6.8f;
    std::vector<V3> pts;
    std::vector<float> rad;
    for (int i = 0; i <= 5; ++i) {
      float t = float(i) / 5.f;
      pts.push_back({std::sin(t * 2.2f) * 0.32f, -0.6f + (H + 0.6f) * t, std::cos(t * 1.8f) * 0.18f - 0.18f});
      rad.push_back(0.32f * (1.f - 0.36f * t));
    }
    addTube(pts, rad, 6, 0.f, 0.35f, 0.35f, 0.0f, 0.25f, hash01(seed + 1u));
    V3 crown = pts.back();
    for (int f = 0; f < 14; ++f) {
      float ring = f < 8 ? 0.f : 1.f;
      float ang = float(f) * 2.39996f + hash01(seed + 3u) * 6.28f;
      V3 fwd = unit({std::cos(ang), ring > 0.5f ? 0.44f : 0.18f, std::sin(ang)});
      V3 side = unit({-std::sin(ang), 0.f, std::cos(ang)});
      V3 up = unit(cross(side, fwd));
      float len = (ring > 0.5f ? 3.4f : 4.4f) * (0.88f + 0.24f * hash01(seed + 20u + f));
      float wid = len * 0.42f;
      addArchedCard(crown + V3{0.f, -0.15f + 0.25f * ring, 0.f}, fwd, side, up,
                    len, wid, len * 0.32f, len * 0.48f, len * 0.06f, 3.f,
                    0.45f, 0.72f, hash01(seed + 40u + f));
    }
  }

  // 3) HeroCanopyRosette: Glossy wet deeply-ribbed emerald-top / velvety crimson-underside
  //    rosette crown with delicate hanging glowing amber bell clusters (canopy mode) OR
  //    upward-cupping open crimson-heart rosette chalice (floor mode)!
  void buildHeroCanopyRosette(uint32_t seed, bool canopyCrown) {
    V3 center{0.f, canopyCrown ? 0.f : 0.12f, 0.f};
    if (canopyCrown) {
      // Base collar of lush broadleaf sprays so the rosette sits seamlessly inside
      // the foreground canopy with ZERO exposed bare vertical trunk/pole!
      for (int c = 0; c < 4; ++c) {
        float ca = float(c) * 1.5708f + 0.4f;
        addLeafSpray({std::cos(ca) * 0.9f, -0.75f, std::sin(ca) * 0.9f}, 1.45f,
                     hash01(seed + 150u + c), false);
      }
      for (int tier = 0; tier < 2; ++tier) {
        int n = tier == 0 ? 9 : 7;
        for (int i = 0; i < n; ++i) {
          float ang = float(i) / float(n) * 2.f * float(pi) + tier * 0.44f + hash01(seed + 5u) * 0.5f;
          float pitch = tier == 0 ? 0.24f : 0.56f;
          V3 fwd = unit({std::cos(ang), pitch, std::sin(ang)});
          V3 side = unit({-std::sin(ang), 0.f, std::cos(ang)});
          V3 up = unit(cross(side, fwd));
          float len = (tier == 0 ? 2.45f : 1.72f) * (0.90f + 0.18f * hash01(seed + 20u + tier * 16 + i));
          float wid = len * 0.58f;
          addArchedCard(center + V3{0.f, tier * 0.30f, 0.f}, fwd, side, up,
                        len, wid, len * 0.28f, len * 0.40f, len * 0.10f, 1.f,
                        0.52f + 0.20f * tier, 0.46f, hash01(seed + 60u + tier * 16 + i));
          // Delicate clusters of small glowing amber tulip bells dangling under outer fronds!
          if (tier == 0 && (i % 3 == 0)) {
            V3 bellRoot = center + V3{std::cos(ang) * 1.18f, -0.04f, std::sin(ang) * 1.18f};
            for (int k = 0; k < 4; ++k) {
              float ka = ang + (k - 1.5f) * 0.26f;
              V3 off{std::cos(ka) * 0.20f, 0.f, std::sin(ka) * 0.20f};
              addHangingNectarBell(bellRoot + off, 0.24f + 0.16f * (k % 3), 0.54f + 0.14f * (k % 2),
                                   hash01(seed + 100u + i * 7 + k));
            }
          }
        }
      }
    } else {
      // Open upward-cupping chalice rosette for jungle-floor: outer waxy ribbed emerald fronds
      // flaring out, inner upright blades exposing a rich velvety crimson-burgundy heart!
      for (int tier = 0; tier < 2; ++tier) {
        int n = tier == 0 ? 9 : 7;
        for (int i = 0; i < n; ++i) {
          float ang = float(i) / float(n) * 2.f * float(pi) + tier * 0.42f + hash01(seed + 5u) * 0.6f;
          float pitch = tier == 0 ? 0.52f : 1.05f;
          V3 fwd = unit({std::cos(ang), pitch, std::sin(ang)});
          V3 side = unit({-std::sin(ang), 0.f, std::cos(ang)});
          V3 up = unit(cross(side, fwd));
          float len = (tier == 0 ? 1.85f : 1.25f) * (0.88f + 0.22f * hash01(seed + 20u + tier * 16 + i));
          float wid = len * 0.54f;
          addArchedCard(center + V3{0.f, tier * 0.12f, 0.f}, fwd, side, up,
                        len, wid, len * 0.14f, len * 0.24f, len * 0.09f, 1.f,
                        0.46f + 0.22f * tier, 0.42f, hash01(seed + 60u + tier * 16 + i));
        }
      }
    }
  }

  // 4) CanopyForegroundSpray: Low dense glossy tropical broadleaf crown framing bottom-center
  //    of jungle-canopy (no exposed vertical poles!).
  void buildCanopyForegroundSpray(uint32_t seed) {
    V3 top{0.f, 0.f, 0.f};
    for (int b = 0; b < 9; ++b) {
      float ang = float(b) * 0.698f + hash01(seed + 11u + b) * 0.35f;
      V3 dir{std::cos(ang), 0.f, std::sin(ang)};
      V3 tip = top + dir * (1.8f + 1.1f * hash01(seed + 31u + b)) +
               V3{0.f, 0.35f + 0.65f * hash01(seed + 41u + b), 0.f};
      addTube({top + V3{0.f, -0.5f, 0.f}, tip}, {0.09f, 0.035f}, 4, 0.f, 0.f,
              0.50f, 0.20f, 0.45f, hash01(seed + 51u + b));
      addLeafSpray(tip, 1.85f, hash01(seed + 61u + b), false);
    }
    addLeafSpray(top + V3{0.f, 0.85f, 0.f}, 2.05f, hash01(seed + 79u), false);
  }

  // 5) FloorFernTuft: Crisp 3D forest-floor fern rosette + spiraling emerald fiddleheads!
  void buildFloorFernTuft(uint32_t seed) {
    for (int f = 0; f < 10; ++f) {
      float ang = float(f) * 2.39996f + hash01(seed + 3u) * 6.28f;
      float elev = f < 5 ? 0.24f : 0.54f;
      V3 fwd = unit({std::cos(ang), elev, std::sin(ang)});
      V3 side = unit({-std::sin(ang), 0.f, std::cos(ang)});
      V3 up = unit(cross(side, fwd));
      float len = (f < 5 ? 1.45f : 1.05f) * (0.85f + 0.30f * hash01(seed + 10u + f));
      addArchedCard({0.f, 0.04f, 0.f}, fwd, side, up, len, len * 0.40f,
                    len * 0.26f, len * 0.38f, len * 0.05f, 3.f, 0.38f, 0.62f,
                    hash01(seed + 30u + f));
    }
    // 2 iconic spiraling emerald fiddlehead croziers rising from the fern crown!
    for (int c = 0; c < 2; ++c) {
      float a = hash01(seed + 55u + c) * 6.28f;
      V3 dir{std::cos(a), 0.f, std::sin(a)};
      std::vector<V3> pts;
      std::vector<float> rad;
      for (int k = 0; k <= 10; ++k) {
        float t = float(k) / 10.f;
        if (t < 0.48f) {
          float s = t / 0.48f;
          pts.push_back(dir * (0.06f + 0.16f * s) + V3{0.f, 0.02f + 0.68f * s, 0.f});
          rad.push_back(0.044f * (1.f - 0.30f * s));
        } else {
          float s = (t - 0.48f) / 0.52f;
          float phi = s * 4.6f;
          float cr = 0.18f * (1.f - 0.68f * s);
          pts.push_back(dir * (0.22f + 0.18f - cr * std::cos(phi)) +
                        V3{0.f, 0.70f + cr * std::sin(phi), 0.f});
          rad.push_back(0.028f * (1.f - 0.52f * s));
        }
      }
      addTube(pts, rad, 5, 6.f, 0.f, 0.52f, 0.12f, 0.55f, hash01(seed + 70u + c));
    }
  }

  // 6) BraidedMossyRoots: Tangled 3D mossy surface roots snaking across wet jungle humus.
  void buildBraidedMossyRoots(uint32_t seed) {
    for (int r = 0; r < 5; ++r) {
      uint32_t rs = seed + uint32_t(r * 37);
      float ang = (hash01(rs + 1u) - 0.5f) * 1.4f + float(r - 2) * 0.32f;
      float len = 2.4f + 1.4f * hash01(rs + 2u);
      V3 dir{std::cos(ang), 0.f, std::sin(ang)};
      V3 lat{-dir.z, 0.f, dir.x};
      std::vector<V3> pts;
      std::vector<float> rad;
      for (int i = 0; i <= 8; ++i) {
        float t = float(i) / 8.f;
        float wiggle = std::sin(t * 7.5f + hash01(rs + 3u) * 6.28f) * 0.24f;
        float arch = 0.08f + 0.11f * std::sin(t * float(pi)) +
                     0.04f * std::sin(t * 9.f + r * 1.3f);
        pts.push_back(dir * ((t - 0.5f) * len) + lat * (wiggle + (r - 2) * 0.18f) +
                      V3{0.f, arch - 0.06f * std::pow(2.f * t - 1.f, 2.f), 0.f});
        rad.push_back((0.085f + 0.045f * hash01(rs + 4u)) * (1.f - 0.58f * t));
      }
      addTube(pts, rad, 6, 0.f, 0.f, 0.44f, 0.f, 0.f, hash01(rs + 5u));
    }
  }

  // 7) CopperLeafDrift: Cluster of 14 curled 3D fallen copper-amber & sienna leaves!
  void buildCopperLeafDrift(uint32_t seed) {
    for (int i = 0; i < 14; ++i) {
      uint32_t ls = seed + uint32_t(i * 19);
      float a = hash01(ls + 1u) * 6.283f;
      float dist = std::sqrt(hash01(ls + 2u)) * 1.05f;
      float yaw = hash01(ls + 3u) * 6.283f;
      V3 pos{std::cos(a) * dist, 0.015f + 0.025f * hash01(ls + 4u), std::sin(a) * dist};
      V3 fwd{std::cos(yaw), 0.06f * (hash01(ls + 5u) - 0.5f), std::sin(yaw)};
      V3 side{-std::sin(yaw), 0.05f * (hash01(ls + 6u) - 0.5f), std::cos(yaw)};
      V3 up = unit(cross(side, fwd));
      float len = 0.24f + 0.16f * hash01(ls + 7u);
      addArchedCard(pos, unit(fwd), unit(side), up, len, len * 0.58f,
                    0.028f, -0.022f, 0.025f, 5.f, 0.65f, 0.04f, hash01(ls + 8u));
    }
  }

  // 8) HangingNectarCluster: 5 delicate glowing honey-amber tulip bells dangling on fine tendrils.
  void buildHangingNectarCluster(uint32_t seed) {
    for (int i = 0; i < 5; ++i) {
      float a = float(i) * 1.2566f + hash01(seed + 1u) * 3.14f;
      float r = 0.12f + 0.38f * hash01(seed + 10u + i);
      float stem = 0.32f + 0.68f * hash01(seed + 20u + i);
      float sc = 0.66f + 0.32f * hash01(seed + 30u + i);
      addHangingNectarBell({std::cos(a) * r, 0.f, std::sin(a) * r}, stem, sc,
                           hash01(seed + 40u + i));
    }
  }
};

// ---- GLSL Shaders for Jungle Real Foliage ----

inline const std::string foliageVertexSource = std::string("#version 460 core\n") +
                                              foliage_indirect::visibleGLSL + R"GLSL(
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec3 inUvMat;
layout(location = 3) in vec3 inExtra;

struct GpuInst {
  vec4 relScale;   // xyz = rel, w = scale
  vec4 rightPhase; // xyz = right, w = phase
  vec4 upShade;    // xyz = up, w = shadeBias
  vec4 backCrim;   // xyz = back, w = crimsonMix
};
layout(std430, binding = 0) readonly buffer Instances { GpuInst inst[]; };

uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir;
uniform float windTime, windStrength;

out vec3 vRel;
out vec3 vNormal;
out vec3 vUp;
out vec3 vLocalPos;
out vec2 vUV;
out float vAO;
out float vTint;
flat out int vMat;
flat out float vShade;
flat out float vCrimson;

void main() {
  GpuInst ins = inst[foliageInstance()];
  vec3 pos = inPos * ins.relScale.w;
  float flex = inExtra.y;
  if (flex > 0.001 && windStrength > 0.001) {
    float ph = windTime * 1.65 + ins.rightPhase.w + pos.y * 0.22 + pos.x * 0.31;
    float sway = sin(ph) * 0.65 + sin(ph * 2.13 + 1.1) * 0.35;
    float amp = windStrength * flex * 0.14 * min(ins.relScale.w, 2.2);
    pos.x += sway * amp;
    pos.z += cos(ph * 0.87 + 0.6) * amp * 0.72;
  }
  vec3 right = ins.rightPhase.xyz;
  vec3 up = ins.upShade.xyz;
  vec3 back = ins.backCrim.xyz;
  vec3 worldOff = right * pos.x + up * pos.y + back * pos.z;
  vec3 rel = cellOriginRel + ins.relScale.xyz + worldOff;

  vRel = rel;
  vNormal = normalize(right * inNormal.x + up * inNormal.y + back * inNormal.z);
  vUp = normalize(up);
  vLocalPos = pos;
  vUV = inUvMat.xy;
  vMat = int(inUvMat.z + 0.5);
  vAO = inExtra.x;
  vTint = inExtra.z;
  vShade = ins.upShade.w;
  vCrimson = ins.backCrim.w;

  gl_Position = projection * vec4(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir), 1.0);
}
)GLSL";

inline const std::string foliageCasterVertexSource = std::string("#version 460 core\n") +
                                                    foliage_indirect::visibleGLSL + R"GLSL(
layout(location = 0) in vec3 inPos;
layout(location = 2) in vec3 inUvMat;
layout(location = 3) in vec3 inExtra;

struct GpuInst {
  vec4 relScale;
  vec4 rightPhase;
  vec4 upShade;
  vec4 backCrim;
};
layout(std430, binding = 0) readonly buffer Instances { GpuInst inst[]; };

uniform mat4 lightVP;
uniform float windTime, windStrength;

out vec2 vUV;
flat out int vMat;

void main() {
  GpuInst ins = inst[foliageInstance()];
  vec3 pos = inPos * ins.relScale.w;
  float flex = inExtra.y;
  if (flex > 0.001 && windStrength > 0.001) {
    float ph = windTime * 1.65 + ins.rightPhase.w + pos.y * 0.22 + pos.x * 0.31;
    float amp = windStrength * flex * 0.14 * min(ins.relScale.w, 2.2);
    pos.x += (sin(ph) * 0.65 + sin(ph * 2.13 + 1.1) * 0.35) * amp;
    pos.z += cos(ph * 0.87 + 0.6) * amp * 0.72;
  }
  vec3 rel = cellOriginRel + ins.relScale.xyz + ins.rightPhase.xyz * pos.x +
             ins.upShade.xyz * pos.y + ins.backCrim.xyz * pos.z;
  vUV = inUvMat.xy;
  vMat = int(inUvMat.z + 0.5);
  gl_Position = lightVP * vec4(rel, 1.0);
}
)GLSL";

inline const std::string foliageCasterFragmentSource = R"GLSL(#version 460 core
layout(binding = 0) uniform sampler2D frondColor;
layout(binding = 2) uniform sampler2D clusterColor;
layout(binding = 4) uniform sampler2D fernColor;
layout(binding = 5) uniform sampler2D litterColor;

in vec2 vUV;
flat in int vMat;

void main() {
  if (vMat == 1) {
    if (texture(frondColor, vUV).a < 0.38) discard;
  } else if (vMat == 2) {
    if (texture(clusterColor, vUV).a < 0.36) discard;
  } else if (vMat == 3) {
    if (texture(fernColor, vUV).a < 0.36) discard;
  } else if (vMat == 5) {
    if (texture(litterColor, vUV).a < 0.38) discard;
  }
}
)GLSL";

inline const std::string foliageFragmentSource =
    std::string("#version 460 core\n") + gbuffer::outputs + pbrGLSL + skyProbeGLSL +
    shadowGLSL + farShadowGLSL + terrainLightGLSL + foliage_indirect::turfGLSL + R"GLSL(
layout(binding = 0) uniform sampler2D frondColor;
layout(binding = 1) uniform sampler2D frondNormal;
layout(binding = 2) uniform sampler2D clusterColor;
layout(binding = 3) uniform sampler2D clusterNormal;
layout(binding = 4) uniform sampler2D fernColor;
layout(binding = 5) uniform sampler2D litterColor;
layout(binding = 6) uniform sampler2D barkColor;
layout(binding = 7) uniform sampler2D barkNormal;
layout(binding = 8) uniform sampler2D mossColor;

uniform int hasBark, hasMoss;
uniform float rainWetness;

in vec3 vRel;
in vec3 vNormal;
in vec3 vUp;
in vec3 vLocalPos;
in vec2 vUV;
in float vAO;
in float vTint;
flat in int vMat;
flat in float vShade;
flat in float vCrimson;

layout(location = 0) out vec4 color;

vec3 perturbFromUV(vec3 n, vec3 pos, vec2 uv, vec3 mapN, float strength) {
  vec3 dp1 = dFdx(pos), dp2 = dFdy(pos);
  vec2 duv1 = dFdx(uv), duv2 = dFdy(uv);
  vec3 dp2perp = cross(dp2, n);
  vec3 dp1perp = cross(n, dp1);
  vec3 T = dp2perp * duv1.x + dp1perp * duv2.x;
  vec3 B = dp2perp * duv1.y + dp1perp * duv2.y;
  float invMax = inversesqrt(max(dot(T, T), dot(B, B)) + 1e-12);
  vec3 m = mapN * 2.0 - 1.0;
  return normalize(n + strength * (T * m.x + B * m.y) * invMax);
}

void main() {
  vec3 up = normalize(vUp);
  vec3 view = normalize(-vRel);
  vec3 n = normalize(vNormal);
  bool backFace = dot(n, view) < 0.0;
  vec3 litN = backFace ? -n : n;

  vec3 albedo = vec3(0.08, 0.18, 0.05);
  vec3 sssTint = vec3(0.65, 1.25, 0.32);
  float rough = 0.55;
  float transmission = 0.0;
  float f0Scalar = 0.036;
  float nectarGlow = 0.0;
  float mossMask = 0.0;

  if (vMat == 0) {
    // Deeply furrowed mossy rainforest bark & braided roots.
    vec2 buv = vUV * vec2(1.4, 1.15);
    vec3 barkTex = hasBark != 0 ? pow(texture(barkColor, buv).rgb, vec3(2.0))
                                : vec3(0.08, 0.068, 0.055);
    if (hasBark != 0)
      litN = perturbFromUV(litN, vRel, buv, texture(barkNormal, buv).rgb, 0.85);
    vec3 mossTex = hasMoss != 0 ? pow(texture(mossColor, buv * 0.85).rgb, vec3(1.85))
                                : vec3(0.08, 0.18, 0.03);
    float upMask = smoothstep(0.10, 0.72, dot(litN, up) + 0.35 * (vTint - 0.4));
    float lowFoot = 1.0 - smoothstep(1.0, 9.5, max(0.0, vLocalPos.y));
    mossMask = clamp(upMask * (0.48 + 0.52 * lowFoot), 0.0, 0.92);
    vec3 velvetMoss = mix(vec3(0.048, 0.135, 0.018), vec3(0.19, 0.30, 0.038),
                          clamp(dot(mossTex, vec3(0.3, 0.6, 0.1)) * 2.2, 0.0, 1.0));
    albedo = mix(barkTex * vec3(0.62, 0.56, 0.48), velvetMoss, mossMask);
    rough = mix(0.76, 0.88, mossMask);
  } else if (vMat == 1) {
    // Oversized glossy deeply-ribbed emerald-top / velvety crimson-underside frond!
    vec4 tex = texture(frondColor, vUV);
    if (tex.a < 0.38) discard;
    vec3 mn = texture(frondNormal, vUV).rgb;
    litN = perturbFromUV(litN, vRel, vUV, mn, 1.15);
    vec3 jade = tex.rgb * mix(vec3(0.82, 1.06, 0.56), vec3(1.16, 1.14, 0.52), vTint);
    float lum = dot(jade, vec3(0.26, 0.62, 0.12));
    vec3 crimson = lum * mix(vec3(1.75, 0.10, 0.16), vec3(2.35, 0.15, 0.22), vTint);
    // Underside is velvety oxblood-crimson; inner chalice heart glows rich burgundy!
    float innerHeart = (1.0 - smoothstep(0.06, 0.46, vUV.y)) * vCrimson * 0.75;
    float redWeight = backFace ? vCrimson : innerHeart;
    albedo = mix(jade, crimson, redWeight);
    rough = backFace ? 0.68 : mix(0.14, 0.24, vTint);
    f0Scalar = backFace ? 0.032 : 0.052;
    transmission = 0.62;
    sssTint = backFace ? vec3(1.15, 0.08, 0.16) : vec3(0.62, 1.28, 0.34);
  } else if (vMat == 2) {
    // Crisp multi-leaflet tropical broadleaf canopy cluster.
    vec4 tex = texture(clusterColor, vUV);
    if (tex.a < 0.36) discard;
    vec3 mn = texture(clusterNormal, vUV).rgb;
    litN = perturbFromUV(litN, vRel, vUV, mn, 0.72);
    vec3 tone = mix(vec3(0.76, 1.06, 0.66), vec3(1.28, 1.26, 0.58), vTint);
    vec3 jade = tex.rgb * tone;
    float lum = dot(jade, vec3(0.26, 0.62, 0.12));
    vec3 crimson = lum * vec3(1.75, 0.14, 0.20);
    albedo = backFace ? mix(jade, crimson, vCrimson * 0.65) : jade;
    rough = backFace ? 0.66 : mix(0.11, 0.22, vTint);
    f0Scalar = backFace ? 0.032 : 0.058;
    transmission = 0.58;
    sssTint = backFace ? mix(vec3(0.65, 1.22, 0.34), vec3(1.08, 0.10, 0.16), vCrimson * 0.65)
                       : vec3(0.68, 1.28, 0.34);
  } else if (vMat == 3) {
    // Crisp doubly-pinnate tropical tree-fern / understory fern frond.
    vec4 tex = texture(fernColor, vUV);
    if (tex.a < 0.36) discard;
    albedo = tex.rgb * mix(vec3(0.72, 1.02, 0.64), vec3(1.14, 1.18, 0.66), vTint);
    rough = 0.34;
    f0Scalar = 0.044;
    transmission = 0.70;
    sssTint = vec3(0.78, 1.38, 0.36);
  } else if (vMat == 4) {
    // Luminous translucent honey-amber nectar bell pod!
    float skirt = smoothstep(0.15, 0.95, vUV.y);
    albedo = mix(vec3(0.32, 0.11, 0.015), vec3(0.95, 0.52, 0.06), skirt);
    rough = 0.22;
    f0Scalar = 0.052;
    transmission = 0.85;
    sssTint = vec3(1.55, 0.78, 0.10);
    nectarGlow = 0.35 + 0.65 * skirt;
  } else if (vMat == 5) {
    // Curled copper-amber & burnt-sienna fallen tropical floor leaves.
    vec4 tex = texture(litterColor, vUV);
    if (tex.a < 0.38) discard;
    albedo = tex.rgb * mix(vec3(0.74, 0.54, 0.36), vec3(1.22, 0.88, 0.46), vTint);
    rough = 0.26 + 0.20 * vTint; // Damp wet fallen leaves catch subtle sky sheen
    f0Scalar = 0.046;
    transmission = 0.20;
    sssTint = vec3(1.15, 0.58, 0.16);
  } else {
    // Spiraling emerald fiddlehead crozier.
    albedo = mix(vec3(0.08, 0.24, 0.04), vec3(0.22, 0.44, 0.08), vTint);
    rough = 0.36;
    transmission = 0.35;
    sssTint = vec3(0.76, 1.35, 0.32);
  }

  float signedNoL = dot(litN, sun);
  float NoL = max(signedNoL, 0.0);
  float NoV = clamp(dot(litN, view), 0.02, 1.0);
  vec3 H = normalize(sun + view);
  float NoH = max(dot(litN, H), 0.0);
  float VoH = max(dot(view, H), 0.0);

  vec3 sunCol = sunColorAt(up, 12.0);
  float coverage = 1.0;
  float lit = csmShadow(vRel, (transmission > 0.01 && signedNoL < 0.0) ? -litN : litN, sun, coverage);
  ForestLight stand = forestSample(vRel, litN);
  // Beer-Lambert self-shadowing through the low floor turf (litter, ferns, roots).
  float turfKappa = vMat == 5 ? 1.4 : vMat == 3 ? 1.5 : vMat == 0 ? 1.1 : vMat == 6 ? 1.5 : 0.0;
  vec2 turf = turfLight(vRel, sun, turfKappa);
  vec3 direct = sunCol * lit * turf.x;

  float a = max(rough * rough, 0.008);
  vec3 f0 = vec3(f0Scalar);
  vec3 F = fresnelSchlick(f0, VoH);
  vec3 spec = (NoL > 0.0 && lit > 0.0001)
                  ? (F * PI * distributionGGX(NoH, a) * visibilityGGX(NoV, NoL, a))
                  : vec3(0.0);

  float occ = clamp(vAO * vShade, 0.18, 1.0) * turf.y;
  vec3 skyDiff = skyIrradiance(litN, up, sun) * occ * mix(0.55, 1.0, stand.skyT);
  vec3 skySpec = nightMirror(skyReflection(reflect(-view, litN), up, sun, rough), up);
  vec2 dfg = textureLod(iblBRDF, vec2(NoV, rough), 0.0).rg;
  vec3 mirror = f0 * dfg.x + dfg.y;
  float specOcc = clamp(pow(NoV + occ, exp2(-16.0 * rough - 1.0)) - 1.0 + occ, 0.0, 1.0);
  vec3 ambient = albedo * (1.0 - mirror) * (skyDiff + stand.bounce * 0.58 * occ) +
                 mirror * skySpec * specOcc * (vMat == 1 || vMat == 2 ? 1.85 : 1.25);

  // Velvet emerald moss & damp bark skylight wrap.
  if (mossMask > 0.05) {
    float wrap = 0.42 + 0.58 * max(dot(litN, up), 0.0);
    ambient += albedo * skyIrradiance(up, up, sun) * mossMask * wrap * 0.62 * occ;
  }

  // Translucent botanical SSS for sunlit/backlit fronds, ferns, and nectar bells.
  vec3 sss = vec3(0.0);
  if (transmission > 0.01) {
    float back = pow(max(-signedNoL, 0.0), 0.82);
    float fwd = pow(max(dot(view, -sun), 0.0), 3.0);
    vec3 through = pow(max(albedo, vec3(0.004)), vec3(0.62)) * sssTint;
    sss = through * transmission * (direct * (back * (1.05 + 2.15 * fwd) + 0.22 * fwd) +
          skyIrradiance(up, up, sun) * 0.26 * occ);
  }

  vec3 radiance = ambient + direct * (NoL * (albedo * (1.0 - F) + spec)) + sss;

  // Translucent honey-amber lantern core & rim glow on hanging nectar bell pods!
  if (nectarGlow > 0.01) {
    float rim = pow(1.0 - NoV, 1.8);
    float fwd = pow(max(dot(view, -sun), 0.0), 2.4);
    vec3 bellLight = skyIrradiance(up, up, sun) * 1.15 + sunCol * (0.45 + 0.55 * lit) * (0.45 + 0.85 * fwd);
    radiance += vec3(1.18, 0.52, 0.055) * nectarGlow * (0.45 + 1.05 * rim) * bellLight;
    radiance += vec3(0.46, 0.20, 0.022) * nectarGlow * (0.65 + 0.35 * rim);
  }

  storeMaterial(albedo, litN, rough);
  color = vec4(radiance, 1.0);
}
)GLSL";

// ---- Translucent Waterfalls, Plunge Spray & Stratified Hillside Mist Shaders ----

inline const std::string effectVertexSource = R"GLSL(#version 460 core
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec3 inUvKind;
layout(location = 3) in float inSeed;

uniform mat4 projection;
uniform vec3 originRel;
uniform vec3 forwardDir, rightDir, upDir;

out vec3 vRel;
out vec3 vNormal;
out vec2 vUV;
flat out int vKind;
flat out float vSeed;

void main() {
  vec3 rel = originRel + inPos;
  vRel = rel;
  vNormal = normalize(inNormal);
  vUV = inUvKind.xy;
  vKind = int(inUvKind.z + 0.5);
  vSeed = inSeed;
  gl_Position = projection * vec4(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir), 1.0);
}
)GLSL";

inline const std::string effectFragmentSource =
    std::string("#version 460 core\n") + pbrGLSL + skyProbeGLSL + shadowGLSL +
    farShadowGLSL + terrainLightGLSL + R"GLSL(
uniform float effectTime;
uniform vec3 regionUp;

in vec3 vRel;
in vec3 vNormal;
in vec2 vUV;
flat in int vKind;
flat in float vSeed;

layout(location = 0) out vec4 color;

float eHash(vec2 p) {
  p = fract(p * vec2(127.1, 311.7));
  p += dot(p, p + 34.5);
  return fract(p.x * p.y);
}
float eNoise(vec2 p) {
  vec2 i = floor(p), f = p - i;
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(eHash(i), eHash(i + vec2(1, 0)), f.x),
             mix(eHash(i + vec2(0, 1)), eHash(i + vec2(1, 1)), f.x), f.y);
}
float eFbm(vec2 p) {
  float s = 0.55 * eNoise(p);
  p = mat2(0.8, -0.6, 0.6, 0.8) * p * 2.07;
  s += 0.30 * eNoise(p);
  p = mat2(0.8, -0.6, 0.6, 0.8) * p * 2.11;
  s += 0.15 * eNoise(p);
  return s;
}

void main() {
  vec3 up = normalize(regionUp);
  vec3 sunCol = sunColorAt(up, 60.0);
  vec3 skyCol = skyIrradiance(up, up, sun);
  float dist = length(vRel);

  if (vKind == 0) {
    // Silky, slender cascading white waterfall ribbons with aerated falling filaments!
    float across = abs(vUV.x - 0.5) * 2.0; // 0 center, 1 edge
    float fallV = vUV.y;                   // 0 top lip -> 1 plunge base
    float t = effectTime * 0.95 + vSeed * 19.0;
    float s1 = eFbm(vec2(vUV.x * 9.0 + vSeed * 5.0, fallV * 3.2 - t));
    float s2 = eFbm(vec2(vUV.x * 18.0 - vSeed * 3.0, fallV * 6.4 - t * 1.45));
    float threads = smoothstep(0.20, 0.78, 0.58 * s1 + 0.42 * s2);
    // Slender upper ribbon fanning gracefully into wispy spray toward the plunge pool.
    float taperW = mix(0.28, 0.82, pow(fallV, 0.75));
    float widthMask = 1.0 - smoothstep(taperW * 0.35, taperW, across + 0.16 * (s1 - 0.5));
    float topSoft = smoothstep(0.0, 0.16, fallV);
    float botSoft = 1.0 - smoothstep(0.84, 1.0, fallV);
    float core = exp(-across * across * mix(12.0, 3.6, fallV));
    float alpha = clamp((0.38 * core + 0.62 * threads) * widthMask * topSoft * botSoft, 0.0, 0.78);
    if (alpha < 0.012) discard;
    vec3 waterWhite = mix(skyCol * vec3(0.95, 1.06, 1.12),
                          sunCol * vec3(0.98, 1.00, 0.98) + skyCol * 0.55,
                          0.52 + 0.48 * threads);
    float haze = clamp(1.0 - exp(-dist * 0.00010), 0.0, 0.34);
    vec3 col = mix(waterWhite * 0.86, skyCol * vec3(0.82, 0.92, 0.94), haze);
    color = vec4(col, alpha);
  } else if (vKind == 1) {
    // Soft luminous waterfall plunge spray mist cloud!
    vec2 q = vUV * 2.0 - 1.0;
    float r2 = dot(q, q);
    if (r2 > 1.0) discard;
    float wisp = eFbm(vUV * 3.4 + vec2(vSeed * 7.3, -effectTime * 0.08));
    float alpha = (1.0 - smoothstep(0.18, 1.0, r2)) * smoothstep(0.24, 0.78, wisp) * 0.54;
    if (alpha < 0.008) discard;
    vec3 mistCol = skyCol * vec3(0.94, 1.02, 1.04) + sunCol * vec3(0.16, 0.18, 0.17);
    color = vec4(mistCol, alpha);
  } else {
    // Delicate stratified humid hillside mist ribbon drifting diagonally across terraced cliffs!
    vec2 q = vUV * 2.0 - 1.0;
    float envX = 1.0 - smoothstep(0.18, 1.0, abs(q.x));
    float envY = 1.0 - smoothstep(0.12, 1.0, abs(q.y));
    float wisp = eFbm(vec2(vUV.x * 3.2 + vSeed * 9.1 - effectTime * 0.015, vUV.y * 2.4 + vSeed * 4.3));
    float alpha = envX * envY * pow(smoothstep(0.32, 0.82, wisp), 1.35) * 0.42;
    if (alpha < 0.008) discard;
    vec3 mistCol = skyCol * vec3(0.96, 1.00, 0.98) + sunCol * vec3(0.22, 0.21, 0.17);
    color = vec4(mistCol, alpha);
  }
}
)GLSL";

// ---- Renderer Class ----

class FoliageRenderer {
  BotanicalTextures textures;
  std::unique_ptr<Program> sceneProg, casterProg, effectProg;
  GLuint vao = 0, vbo = 0, ebo = 0;
  GLuint effectVao = 0, effectVbo = 0, effectEbo = 0;
  uint32_t effectIndexCount = 0;
  Axis effectOriginD{};
  std::array<MeshSlice, MeshKindCount> slices{};
  std::array<std::vector<CpuInstance>, MeshKindCount> byKind;
  // Static cell-local instances, GPU frustum/LOD culled and drawn indirectly.
  foliage_indirect::IndirectSet indirect;
  foliage_indirect::TurfCanopy turf;
  std::array<foliage_indirect::Sphere, MeshKindCount> bounds{};
  std::array<std::vector<V3>, MeshKindCount> turfPoints{};
  float maxReach = 0.f;
  bool initialized = false;
  bool populated = false;
  bool active = false;

public:
  // Every drawn instance that has free frond ends, with those ends in mesh
  // space: f(kind, foot, right, up, back, scale, phase, reach, tips).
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

private:

  // Free frond and leaf ends of the floor plants and low fronds, for the dew.
  std::array<std::vector<foliage_tips::Tip>, MeshKindCount> dewTips{};
  void buildDewTips(const MeshBuilder &mb) {
    for (MeshKind k : {JungleTreeFern, HeroCanopyRosette, CanopyForegroundSpray, FloorFernTuft,
                       FloorRosetteHero}) {
      // Trunks (0) bend as a whole and have no free end.
      dewTips[k] = foliage_tips::extract(
          mb.verts, mb.indices, slices[k].firstIndex, slices[k].indexCount,
          [](const Vertex &v) { return foliage_tips::P3{v.pos.x, v.pos.y, v.pos.z}; },
          [](const Vertex &v) { return v.extra.y; },
          [](const Vertex &v) { return int(v.uvMat.z + 0.5f) != 0; });
    }
  }

  void buildAllMeshes() {
    MeshBuilder mb;
    auto record = [&](MeshKind kind, auto &&fn) {
      uint32_t start = uint32_t(mb.indices.size());
      fn();
      slices[kind] = {start, uint32_t(mb.indices.size()) - start};
    };
    record(VaultCanopyTreeA, [&] { mb.buildVaultCanopyTree(1101u, true); });
    record(VaultCanopyTreeB, [&] { mb.buildVaultCanopyTree(2203u, false); });
    record(JungleTreeFern, [&] { mb.buildJungleTreeFern(3307u); });
    record(HeroCanopyRosette, [&] { mb.buildHeroCanopyRosette(4409u, true); });
    record(CanopyForegroundSpray, [&] { mb.buildCanopyForegroundSpray(5501u); });
    record(FloorFernTuft, [&] { mb.buildFloorFernTuft(6607u); });
    record(BraidedMossyRoots, [&] { mb.buildBraidedMossyRoots(7703u); });
    record(CopperLeafDrift, [&] { mb.buildCopperLeafDrift(8807u); });
    record(FloorRosetteHero, [&] { mb.buildHeroCanopyRosette(9901u, false); });
    record(HangingNectarCluster, [&] { mb.buildHangingNectarCluster(10111u); });
    initIndirect(mb);
    buildDewTips(mb);

    glCreateVertexArrays(1, &vao);
    glCreateBuffers(1, &vbo);
    glCreateBuffers(1, &ebo);
    glNamedBufferData(vbo, GLsizeiptr(mb.verts.size() * sizeof(Vertex)), mb.verts.data(), GL_STATIC_DRAW);
    glNamedBufferData(ebo, GLsizeiptr(mb.indices.size() * sizeof(uint32_t)), mb.indices.data(), GL_STATIC_DRAW);
    glVertexArrayVertexBuffer(vao, 0, vbo, 0, sizeof(Vertex));
    glVertexArrayElementBuffer(vao, ebo);
    for (int a = 0; a < 4; ++a) {
      glEnableVertexArrayAttrib(vao, a);
      glVertexArrayAttribFormat(vao, a, 3, GL_FLOAT, GL_FALSE, a * 12);
      glVertexArrayAttribBinding(vao, a, 0);
    }
  }

  // Floor litter keeps its silhouette with fewer, wider leaves at distance.
  static foliage_indirect::KindLod lodFor(MeshKind k) {
    return k == CopperLeafDrift ? foliage_indirect::KindLod{9.f, 20.f} : foliage_indirect::KindLod{};
  }
  static bool isTurf(MeshKind k) {
    return k == FloorFernTuft || k == CopperLeafDrift || k == BraidedMossyRoots;
  }

  void initIndirect(MeshBuilder &mb) {
    std::vector<std::vector<foliage_indirect::IndirectSet::Prototype>> protos(MeshKindCount);
    std::vector<foliage_indirect::KindLod> lods(MeshKindCount);
    for (int k = 0; k < MeshKindCount; ++k) {
      lods[k] = lodFor(MeshKind(k));
      protos[k].push_back({slices[k].firstIndex, slices[k].indexCount});
      for (int l = 1; l < lods[k].count(); ++l) {
        auto [first, count] = foliage_indirect::decimateComponents(
            mb.verts, mb.indices, slices[k].firstIndex, slices[k].indexCount,
            l == 1 ? 0.5f : 0.25f, l == 1 ? 1.35f : 1.75f, 61u + uint32_t(k * 7 + l));
        protos[k].push_back({first, count});
      }
      std::vector<std::pair<uint32_t, uint32_t>> ranges;
      for (const auto &p : protos[k]) ranges.push_back({p.firstIndex, p.indexCount});
      bounds[k] = foliage_indirect::boundsOf(mb.verts, mb.indices, ranges);
      if (isTurf(MeshKind(k)))
        turfPoints[k] = foliage_indirect::turfSamples(mb.verts, mb.indices, slices[k].firstIndex,
                                                      slices[k].indexCount);
    }
    indirect.init("jungle-foliage-cull.glsl", protos, lods);
    if (std::getenv("OUTCROP_FOLIAGE_INDIRECT_STATS"))
      for (int k = 0; k < MeshKindCount; ++k)
        std::fprintf(stderr, "jungle kind %d lods %zu tris lod0 %u last %u\n", k, protos[k].size(),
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
        gpu.push_back({local, ci.scale, ci.right, ci.phase, ci.up, ci.shadeBias, ci.back,
                       ci.crimsonMix});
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
        std::fprintf(stderr, "jungle kind %d resident %zu\n", k, byKind[k].size());
  }

  static uint32_t casterMask(int cascade, bool overhead) {
    uint32_t mask = 0;
    for (int k = 0; k < MeshKindCount; ++k) {
      if (!overhead && cascade == 1 && k >= FloorFernTuft) continue;
      if (!overhead && cascade == 0 && k == CopperLeafDrift) continue;
      mask |= 1u << k;
    }
    return mask;
  }

  void ensureInit() {
    if (initialized) return;
    initialized = true;
    textures.init();
    buildAllMeshes();
    sceneProg = std::make_unique<Program>(foliageVertexSource.c_str(), foliageFragmentSource.c_str());
    casterProg = std::make_unique<Program>(foliageCasterVertexSource.c_str(), foliageCasterFragmentSource.c_str());
    effectProg = std::make_unique<Program>(effectVertexSource.c_str(), effectFragmentSource.c_str());
  }

  void addInst(const Chart &chart, const Ground &ground, MeshKind kind, double x, double z,
               float scale, float yaw, float yOffset, float shadeBias, float crimsonMix,
               float reach, uint32_t seed, bool absoluteY = false) {
    Axis d = chart.at(x, z);
    float h = absoluteY ? yOffset : (ground(d) + yOffset);
    V3 up = d.render();
    V3 r0 = chart.right.render() - up * dot(chart.right.render(), up);
    r0 = unit(r0);
    V3 a0 = unit(cross(up, r0));
    float c = std::cos(yaw), s = std::sin(yaw);
    V3 right = unit(r0 * c + a0 * s);
    V3 back = unit(cross(right, up));
    CpuInstance ci;
    ci.kind = kind;
    ci.foot = d * (double(radius) + double(h));
    ci.right = right;
    ci.up = up;
    ci.back = back;
    ci.scale = scale;
    ci.phase = hash01(seed) * 6.28318f;
    ci.shadeBias = shadeBias;
    ci.crimsonMix = crimsonMix;
    ci.reach = reach;
    byKind[kind].push_back(ci);
  }

  void buildEffects(const Geography &g, const Ground &ground, const TideGate &gate) {
    const Chart region = Chart::regional();
    const Chart canopy = Chart::patch(region.at(1300., 2400.), 0.356);
    effectOriginD = canopy.up * double(radius);

    std::vector<EffectVertex> verts;
    std::vector<uint32_t> indices;

    auto addQuad = [&](Axis worldCenter, V3 rightAxis, V3 upAxis, float halfW, float halfH,
                       float kind, float seed) {
      V3 c = (worldCenter - effectOriginD).render();
      V3 n = unit(cross(rightAxis, upAxis));
      uint32_t base = uint32_t(verts.size());
      verts.push_back({c - rightAxis * halfW + upAxis * halfH, n, {0.f, 0.f, kind}, seed});
      verts.push_back({c + rightAxis * halfW + upAxis * halfH, n, {1.f, 0.f, kind}, seed});
      verts.push_back({c - rightAxis * halfW - upAxis * halfH, n, {0.f, 1.f, kind}, seed});
      verts.push_back({c + rightAxis * halfW - upAxis * halfH, n, {1.f, 1.f, kind}, seed});
      indices.insert(indices.end(), {base, base + 2, base + 1, base + 1, base + 2, base + 3});
    };

    auto addWaterfall = [&](Axis topDir, float topH, float botH, float halfW, V3 faceRight, float seed) {
      float span = topH - botH;
      if (span < 22.f) return;
      V3 up = topDir.render();
      Axis midPt = topDir * (double(radius) + double(botH + span * 0.5f));
      // Slight gentle curve forward toward camera at top lip + two overlapping sheets for volume.
      addQuad(midPt, faceRight, up, halfW, span * 0.5f, 0.f, seed);
      // Soft glowing white plunge spray cloud right at the lagoon waterline!
      Axis basePt = topDir * (double(radius) + double(botH + halfW * 1.15f));
      addQuad(basePt, faceRight, up, halfW * 2.8f, halfW * 2.0f, 1.f, seed + 0.37f);
    };

    // 1. Silky cascading white waterfalls on the monumental TideGate basalt arch right flank!
    constexpr std::array<float, 4> archFallsX{555.f, 625.f, 940.f, 1185.f};
    constexpr std::array<float, 4> archFallsW{18.f, 13.f, 16.f, 13.f};
    V3 archRight = unit(gate.along);
    for (size_t i = 0; i < archFallsX.size(); ++i) {
      float gx = archFallsX[i];
      float bestGz = -1e6f, bestTop = 0.f;
      for (float gz = -TideGate::halfZ + 30.f; gz <= 260.f; gz += 18.f) {
        auto iv = gate.interval(gx, gz);
        if (iv[1] > 72.f && iv[1] > iv[0] + 15.f) {
          bestGz = gz - 14.f;
          bestTop = std::min(iv[1] - 10.f, 225.f);
          break;
        }
      }
      if (bestTop > 60.f) {
        Axis d = normalized(axis(gate.direction(gx, bestGz)));
        addWaterfall(d, bestTop, 1.5f, archFallsW[i], archRight, 0.13f + 0.21f * float(i));
      }
    }

    // 2. Silky cascading white waterfalls & stratified diagonal hillside mist ribbons
    //    along the dramatic right-hand terraced basalt lagoon cliffs!
    constexpr std::array<double, 7> cliffFallZ{1450., 1820., 2180., 2560., 2960., 3380., 3820.};
    V3 camRight = canopy.right.render();
    for (size_t i = 0; i < cliffFallZ.size(); ++i) {
      double z = cliffFallZ[i];
      // March rightward from lagoon water (x = 240) to find the steep terraced cliff shore.
      double cliffX = -1.0;
      float cliffH = 0.f;
      for (double x = 240.; x <= 3200.; x += 28.) {
        Axis d = canopy.at(x, z);
        float h = ground(d);
        if (h > 48.f) {
          cliffX = x - 16.;
          cliffH = std::max(145.f, std::min(h + 45.f, 225.f + 45.f * hash01(900u + uint32_t(i))));
          break;
        }
      }
      if (cliffX > 0.0) {
        Axis d = canopy.at(cliffX, z);
        V3 faceR = unit(camRight * 0.72f - canopy.ahead.render() * 0.69f);
        float hw = 16.f + 7.f * hash01(940u + uint32_t(i));
        addWaterfall(d, cliffH, 1.0f, hw, faceR, 0.41f + 0.17f * float(i));

        // Stratified diagonal humid mist ribbon clinging gracefully across the cliff terraces!
        Axis mistDir = canopy.at(cliffX + 160.0, z + 40.0);
        float mistGround = ground(mistDir);
        Axis mistPt = mistDir * (double(radius) + double(std::max(mistGround + 24.f, cliffH + 45.f)));
        V3 mistUp = mistDir.render();
        V3 tiltRight = unit(faceR * 0.92f + mistUp * 0.39f);
        V3 tiltUp = unit(cross(tiltRight, unit(cross(mistUp, tiltRight))));
        addQuad(mistPt, tiltRight, tiltUp, 290.f + 110.f * hash01(970u + uint32_t(i)),
                46.f + 18.f * hash01(980u + uint32_t(i)), 2.f, 0.25f + 0.19f * float(i));
      }
    }
    // Warm sunlit mist veil breaking across the distant green ridge saddle right of the arch.
    {
      Axis saddleD = canopy.at(1250., 4450.);
      float sh = std::max(ground(saddleD), 140.f) + 95.f;
      addQuad(saddleD * (double(radius) + double(sh)), camRight, saddleD.render(),
              460.f, 130.f, 2.f, 0.77f);
    }

    // 3. Soft valley mist ribbons floating delicately above the distant canopy edge before the arch.
    for (int i = 0; i < 4; ++i) {
      double mx = -620. + i * 420.;
      double mz = 1550. + (i % 2) * 380.;
      Axis d = canopy.at(mx, mz);
      float mh = std::max(ground(d), 2.f) + 34.f + 12.f * (i % 2);
      addQuad(d * (double(radius) + double(mh)), camRight, d.render(),
              320.f, 36.f, 2.f, 0.61f + 0.13f * float(i));
    }

    if (!effectVao) {
      glCreateVertexArrays(1, &effectVao);
      glCreateBuffers(1, &effectVbo);
      glCreateBuffers(1, &effectEbo);
    }
    effectIndexCount = uint32_t(indices.size());
    if (!verts.empty()) {
      glNamedBufferData(effectVbo, GLsizeiptr(verts.size() * sizeof(EffectVertex)), verts.data(), GL_STATIC_DRAW);
      glNamedBufferData(effectEbo, GLsizeiptr(indices.size() * sizeof(uint32_t)), indices.data(), GL_STATIC_DRAW);
      glVertexArrayVertexBuffer(effectVao, 0, effectVbo, 0, sizeof(EffectVertex));
      glVertexArrayElementBuffer(effectVao, effectEbo);
      glEnableVertexArrayAttrib(effectVao, 0);
      glVertexArrayAttribFormat(effectVao, 0, 3, GL_FLOAT, GL_FALSE, 0);
      glVertexArrayAttribBinding(effectVao, 0, 0);
      glEnableVertexArrayAttrib(effectVao, 1);
      glVertexArrayAttribFormat(effectVao, 1, 3, GL_FLOAT, GL_FALSE, 12);
      glVertexArrayAttribBinding(effectVao, 1, 0);
      glEnableVertexArrayAttrib(effectVao, 2);
      glVertexArrayAttribFormat(effectVao, 2, 3, GL_FLOAT, GL_FALSE, 24);
      glVertexArrayAttribBinding(effectVao, 2, 0);
      glEnableVertexArrayAttrib(effectVao, 3);
      glVertexArrayAttribFormat(effectVao, 3, 1, GL_FLOAT, GL_FALSE, 36);
      glVertexArrayAttribBinding(effectVao, 3, 0);
    }
    (void)g;
  }

  void populate(const Geography &g, const Ground &ground, const TideGate &gate) {
    for (auto &v : byKind) v.clear();
    const Chart region = Chart::regional();

    // =========================================================================
    // A. JUNGLE-CANOPY VISTA (1300, 2400, yaw 0.356, eye = ground + 53 m)
    //    1) Iconic foreground framing: glossy deeply-ribbed emerald/crimson
    //       rosette + glowing amber nectar bells (bottom-right & bottom-left),
    //       lush glossy broadleaf sprays (bottom-center), and mid-left tree ferns!
    //    2) Dense, closed, overlapping multi-tiered Vault rainforest canopy
    //       closing the bare gaps across the valley floor (z = 22..290 m)!
    // =========================================================================
    const Chart canopy = Chart::patch(region.at(1300., 2400.), 0.356);
    const float canopyGround0 = ground(canopy.up);
    const float canopyEyeY = canopyGround0 + 53.0f;

    // Bottom-right hero ribbed emerald/crimson rosette with delicate glowing hanging amber bells!
    addInst(canopy, ground, HeroCanopyRosette, 6.2, 9.4, 1.24f, -0.55f,
            canopyEyeY - 4.75f, 1.06f, 0.94f, 260.f, 1001u, true);
    // Bottom-left lush ribbed emerald/crimson rosette tucked cleanly into lower-left corner!
    addInst(canopy, ground, HeroCanopyRosette, -7.5, 10.6, 0.88f, 0.85f,
            canopyEyeY - 6.25f, 0.98f, 0.80f, 260.f, 1002u, true);
    // Bottom-center low overlapping glossy small-leaf tropical sprays catching sky specular!
    addInst(canopy, ground, CanopyForegroundSpray, 0.4, 8.8, 0.86f, 0.35f,
            canopyEyeY - 6.15f, 1.06f, 0.20f, 260.f, 1003u, true);
    addInst(canopy, ground, CanopyForegroundSpray, -2.4, 10.6, 0.90f, 1.85f,
            canopyEyeY - 6.85f, 1.02f, 0.22f, 260.f, 1004u, true);
    addInst(canopy, ground, CanopyForegroundSpray, 3.0, 10.6, 0.88f, 3.65f,
            canopyEyeY - 6.45f, 1.04f, 0.25f, 260.f, 1005u, true);

    // Mid-left iconic spreading pinnate tree-ferns peeking cleanly on the left!
    struct FernSpot { double x, z; float sc, yaw, yBoost; };
    constexpr FernSpot canopyFerns[] = {
        {-15.2, 23.5, 2.05f, 0.4f, 17.5f},
        {-22.0, 33.0, 2.20f, 2.1f, 16.5f},
        {-28.5, 45.0, 2.35f, 1.2f, 16.0f},
        {-12.0, 42.0, 1.95f, 4.2f, 14.5f},
    };
    for (size_t i = 0; i < std::size(canopyFerns); ++i) {
      const auto &f = canopyFerns[i];
      Axis d = canopy.at(f.x, f.z);
      if (ground(d) < 1.5f) continue;
      addInst(canopy, ground, JungleTreeFern, f.x, f.z, f.sc, f.yaw, f.yBoost,
              0.96f, 0.2f, 360.f, 1100u + uint32_t(i));
    }

    // Closed multi-tiered rainforest canopy ocean filling bare ground gaps across
    // the midground valley (z = 24 .. 255 m) cleanly BELOW camera height while
    // keeping the right-hand turquoise lagoon, basalt arch & waterfalls 100% open!
    for (int i = 0; i < 165; ++i) {
      uint32_t s = 2000u + uint32_t(i * 31);
      double u = hash01(s + 1u);
      double z = 24.0 + std::pow(u, 1.28) * 235.0;
      double xMin = -std::min(190.0, 0.86 * z + 18.0);
      double xMax = std::min(92.0, 0.26 * z + 26.0);
      double x = xMin + hash01(s + 2u) * (xMax - xMin);
      Axis d = canopy.at(x, z);
      float h = ground(d);
      if (h < 2.8f) continue; // Keep right-hand turquoise lagoon 100% open!
      bool emergent = hash01(s + 3u) < 0.46f;
      float sc = (emergent ? 0.94f : 0.88f) + 0.34f * hash01(s + 4u);
      // Taper slightly in near foreground so we gaze OVER an undulating multi-tiered rainforest!
      if (z < 46.0) sc *= 0.82f;
      float yaw = hash01(s + 5u) * 6.28318f;
      float shade = 0.82f + 0.22f * hash01(s + 6u);
      float crim = 0.30f + 0.48f * hash01(s + 7u);
      addInst(canopy, ground, emergent ? VaultCanopyTreeA : VaultCanopyTreeB,
              x, z, sc, yaw, -0.5f, shade, crim, 460.f, s + 8u);
    }

    // =========================================================================
    // B. JUNGLE-FLOOR GROVE (260, 4800, yaw 1.174, eye = ground + 2.7 m)
    //    Dense 3D instanced forest-floor clutter: braided mossy roots flanking
    //    the reflective creek mirror, curled copper fallen leaves, arching
    //    ferns & fiddleheads, layered glossy emerald/crimson hero rosettes,
    //    and translucent glowing honey-amber hanging nectar bell clusters!
    // =========================================================================
    const Chart floor = Chart::patch(region.at(260., 4800.), 1.174);

    // Keep the central reflective creek mirror (x in [-0.55, +0.95], z in [6.4, 10.6]) clean
    // while braiding mossy roots and fallen copper leaves tightly around both creek banks!
    struct RootSpot { double x, z; float sc, yaw; };
    constexpr RootSpot floorRoots[] = {
        {-1.35, 6.2, 0.95f,  0.42f},
        { 1.48, 6.5, 1.02f, -0.65f},
        {-1.15, 8.4, 0.92f,  0.88f},
        { 1.75, 8.8, 1.05f, -0.35f},
        { 0.35, 11.4, 1.10f, 1.45f},
        { 2.85, 6.0, 1.08f, -0.95f},
        {-2.60, 5.2, 0.88f,  0.25f},
    };
    for (size_t i = 0; i < std::size(floorRoots); ++i) {
      const auto &r = floorRoots[i];
      addInst(floor, ground, BraidedMossyRoots, r.x, r.z, r.sc, r.yaw, -0.02f,
              0.92f, 0.f, 75.f, 3000u + uint32_t(i));
    }

    // Dense 3D curled copper-amber & sienna fallen leaves framing the wet humus & creek edges!
    for (int i = 0; i < 48; ++i) {
      uint32_t s = 3200u + uint32_t(i * 17);
      double u = hash01(s + 1u);
      double z = 4.2 + u * 12.5;
      double x = (hash01(s + 2u) * 2.0 - 1.0) * (1.2 + 0.55 * z);
      // Leave the very center of the puddle mirror clear so sky reflection sparkles!
      if (std::abs(x - 0.20) < 0.62 && z > 6.6 && z < 10.2) continue;
      float sc = 0.82f + 0.58f * hash01(s + 3u);
      addInst(floor, ground, CopperLeafDrift, x, z, sc, hash01(s + 4u) * 6.283f, 0.0f,
              0.96f, 0.f, 65.f, s + 5u);
    }

    // Crisp 3D forest-floor emerald ferns & spiraling fiddlehead croziers!
    struct FloorFern { double x, z; float sc, yaw; };
    constexpr FloorFern floorFerns[] = {
        {-2.15, 4.35, 0.86f, 0.35f},
        {-2.55, 5.05, 0.94f, 0.85f},
        {-4.25, 5.8, 1.05f, 1.80f},
        {-5.40, 8.2, 1.18f, 2.90f},
        {-1.80, 12.2, 1.15f, 0.95f},
        {-4.60, 14.5, 1.28f, 4.10f},
        { 1.45, 12.8, 1.12f, 3.25f},
        { 4.65, 13.6, 1.22f, 5.15f},
        {-6.20, 13.4, 1.30f, 1.35f},
        { 3.85, 5.4,  0.88f, 2.40f},
        { 6.80, 11.2, 1.25f, 0.65f},
        {-0.40, 15.8, 1.20f, 3.80f},
        { 2.95, 17.5, 1.35f, 1.15f},
    };
    for (size_t i = 0; i < std::size(floorFerns); ++i) {
      const auto &f = floorFerns[i];
      addInst(floor, ground, FloorFernTuft, f.x, f.z, f.sc, f.yaw, -0.02f,
              0.98f, 0.f, 85.f, 3600u + uint32_t(i));
    }

    // Foreground & midground open-cup glossy emerald-top / crimson-heart hero rosettes!
    addInst(floor, ground, FloorRosetteHero, 4.65, 5.55, 0.74f, -0.65f, -0.04f,
            1.04f, 0.96f, 85.f, 3801u);
    addInst(floor, ground, FloorRosetteHero, -5.35, 11.6, 0.68f, 1.15f, -0.04f,
            0.98f, 0.92f, 85.f, 3802u);

    // Delicate small translucent glowing honey-amber hanging nectar bell clusters
    // tucked high right beneath the upper-right and upper-left cathedral branches!
    addInst(floor, ground, HangingNectarCluster, 6.4, 8.4, 0.88f, 0.4f, 7.6f,
            1.06f, 0.f, 90.f, 3901u);
    addInst(floor, ground, HangingNectarCluster, 8.2, 11.4, 0.92f, 1.9f, 8.4f,
            1.06f, 0.f, 90.f, 3902u);
    addInst(floor, ground, HangingNectarCluster, -5.8, 6.6, 0.82f, 3.1f, 6.9f,
            1.04f, 0.f, 90.f, 3903u);

    buildEffects(g, ground, gate);
  }

  void bindTextures() const {
    glBindTextureUnit(0, textures.frondColor);
    glBindTextureUnit(1, textures.frondNormal);
    glBindTextureUnit(2, textures.clusterColor);
    glBindTextureUnit(3, textures.clusterNormal);
    glBindTextureUnit(4, textures.fernColor);
    glBindTextureUnit(5, textures.litterColor);
    glBindTextureUnit(6, textures.barkColor);
    glBindTextureUnit(7, textures.barkNormal);
    glBindTextureUnit(8, textures.mossColor);
  }

public:
  ~FoliageRenderer() {
    if (vao) glDeleteVertexArrays(1, &vao);
    if (vbo) glDeleteBuffers(1, &vbo);
    if (ebo) glDeleteBuffers(1, &ebo);
    if (effectVao) glDeleteVertexArrays(1, &effectVao);
    if (effectVbo) glDeleteBuffers(1, &effectVbo);
    if (effectEbo) glDeleteBuffers(1, &effectEbo);
  }

  void setQuality(int q) noexcept {
    q = std::clamp(q, 0, 2);
    indirect.setQuality(q == 0 ? 0.55f : (q == 1 ? 0.78f : 1.0f),
                        q == 0 ? 0.45f : (q == 1 ? 0.75f : 1.0f));
    turf.enabled = (q > 0);
  }

  void prepare(const RenderFrame &frame, double agl, const Geography &land,
               const Ground &ground, const TideGate &gate) {
    Axis eyeDir = normalized(frame.eyeD);
    active = agl >= -5. && agl < 420. && dot(eyeDir.render(), jungleRegion()) > .9968f;
    if (!active) return;
    ensureInit();
    if (!populated) {
      populate(land, ground, gate);
      populated = true;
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
    glBindTextureUnit(0, textures.frondColor);
    glBindTextureUnit(2, textures.clusterColor);
    glBindTextureUnit(4, textures.fernColor);
    glBindTextureUnit(5, textures.litterColor);
    glBindVertexArray(vao);
    glDisable(GL_CULL_FACE);
    indirect.draw(slot);
    glBindVertexArray(0);
  }

  void drawOpaque(const RenderFrame &frame, const SurfaceLighting &light, float windStrength) const {
    if (!active || indirect.instanceCount() == 0) return;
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
    sceneProg->set("hasBark", int(textures.barkColor && textures.barkNormal));
    sceneProg->set("hasMoss", int(textures.mossColor != 0));
    bindTextures();
    turf.bind(*sceneProg, frame);
    indirect.bindForDraw(*sceneProg);
    glBindVertexArray(vao);
    indirect.draw(slot);
    glBindVertexArray(0);
    gbuffer::drawTargets(false);
  }

  void drawTransparent(const RenderFrame &frame, const SurfaceLighting &light) const {
    if (!active || effectIndexCount == 0) return;
    V3 originRel = (effectOriginD - frame.eyeD).render();
    // Draw waterfalls & hillside mist ribbons across the monsoon bay (within 8 km).
    if (dot(originRel, originRel) > 8000.f * 8000.f) return;

    Matrix proj = sceneProjection(frame);
    gbuffer::drawTargets(false);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(sceneDepthFunc(frame));
    glDepthMask(GL_FALSE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glDisable(GL_CULL_FACE);

    effectProg->use();
    light.apply(*effectProg, 9);
    effectProg->set("projection", proj);
    effectProg->set("originRel", originRel);
    effectProg->set("forwardDir", frame.forward);
    effectProg->set("rightDir", frame.right);
    effectProg->set("upDir", frame.up);
    effectProg->set("effectTime", float(std::fmod(frame.time, 1000.)));
    effectProg->set("regionUp", jungleRegion());

    glBindVertexArray(effectVao);
    glDrawElements(GL_TRIANGLES, GLsizei(effectIndexCount), GL_UNSIGNED_INT, nullptr);
    glBindVertexArray(0);

    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
  }
};

} // namespace planet::jungle_foliage
