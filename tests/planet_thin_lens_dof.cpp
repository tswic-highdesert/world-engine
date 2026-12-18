// GPU verification for Pick #3: Half-Res 3-Layer Thin-Lens Depth of Field
// With 8x8 Tile Foreground Reach.
#define main outcrop_main
#include "main.cpp"
#undef main

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using namespace planet;

void require(bool ok, const std::string &why) {
  if (!ok)
    throw std::runtime_error("planet_thin_lens_dof failed: " + why);
}

struct Tex2D {
  GLuint id = 0;
  int w = 0, h = 0;
  Tex2D(GLenum fmt, int width, int height, GLint filter) : w(width), h(height) {
    glCreateTextures(GL_TEXTURE_2D, 1, &id);
    glTextureStorage2D(id, 1, fmt, w, h);
    glTextureParameteri(id, GL_TEXTURE_MIN_FILTER, filter);
    glTextureParameteri(id, GL_TEXTURE_MAG_FILTER, filter);
    glTextureParameteri(id, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(id, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  }
  ~Tex2D() { glDeleteTextures(1, &id); }
  Tex2D(const Tex2D &) = delete;
  Tex2D &operator=(const Tex2D &) = delete;

  void uploadRGBA(const std::vector<float> &rgba) {
    glTextureSubImage2D(id, 0, 0, 0, w, h, GL_RGBA, GL_FLOAT, rgba.data());
  }
  void uploadDepth(const std::vector<float> &d) {
    glTextureSubImage2D(id, 0, 0, 0, w, h, GL_DEPTH_COMPONENT, GL_FLOAT, d.data());
  }
  std::vector<float> readRGBA() const {
    std::vector<float> out(size_t(w) * size_t(h) * 4u, 0.f);
    glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
    glGetTextureImage(id, 0, GL_RGBA, GL_FLOAT, GLsizei(out.size() * sizeof(float)),
                      out.data());
    return out;
  }
  std::vector<float> readR() const {
    std::vector<float> out(size_t(w) * size_t(h), 0.f);
    glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
    glGetTextureImage(id, 0, GL_RED, GL_FLOAT, GLsizei(out.size() * sizeof(float)),
                      out.data());
    return out;
  }
};

struct MacroBuf {
  uint32_t dispatchFull[4]{};
  float state[4]{};
  uint32_t dispatchHalf[4]{};
  uint32_t dispatchReach[4]{};
  uint32_t dispatchSpread[4]{};
};

static std::array<float, 3> squashRGB(float r, float g, float b) {
  float m = std::max(r, std::max(g, b));
  float inv = 1.f / (1.f + m);
  return {r * inv, g * inv, b * inv};
}

static std::array<float, 3> expandRGB(float r, float g, float b) {
  float m = std::max(r, std::max(g, b));
  float inv = 1.f / std::max(1.f - m, 1e-4f);
  return {r * inv, g * inv, b * inv};
}

static int countActiveSamplers(GLuint progId) {
  GLint count = 0;
  glGetProgramiv(progId, GL_ACTIVE_UNIFORMS, &count);
  int samplers = 0;
  for (GLint i = 0; i < count; ++i) {
    GLint size = 0;
    GLenum type = 0;
    char name[128]{};
    glGetActiveUniform(progId, GLuint(i), sizeof(name), nullptr, &size, &type, name);
    if (type == GL_SAMPLER_2D || type == GL_SAMPLER_3D ||
        type == GL_SAMPLER_2D_ARRAY || type == GL_SAMPLER_CUBE)
      samplers += size;
  }
  return samplers;
}

struct ThinLensHarness {
  int w = 256, h = 128;
  int hw = 128, hh = 64;
  int tw = 16, th = 8;
  Program macroFocus{macroFocusCompute},
      prepare{dofPrepareCompute.c_str()},
      reach{dofReachCompute},
      spread{dofSpreadCompute},
      gather{dofGatherCompute},
      smooth{dofSmoothCompute},
      compose{dofComposeCompute.c_str()};
  Tex2D resolved{GL_RGBA16F, w, h, GL_LINEAR};
  Tex2D depth{GL_DEPTH_COMPONENT32F, w, h, GL_NEAREST};
  Tex2D prepared{GL_RGBA16F, hw, hh, GL_LINEAR};
  Tex2D tileReach{GL_R16F, tw, th, GL_NEAREST};
  Tex2D tileSpread{GL_R16F, tw, th, GL_NEAREST};
  Tex2D back0{GL_RGBA16F, hw, hh, GL_LINEAR};
  Tex2D front0{GL_RGBA16F, hw, hh, GL_LINEAR};
  Tex2D back1{GL_RGBA16F, hw, hh, GL_LINEAR};
  Tex2D front1{GL_RGBA16F, hw, hh, GL_LINEAR};
  Tex2D outTex{GL_RGBA16F, w, h, GL_LINEAR};
  GLuint noiseTex = 0;
  GLuint macroBuf = 0;

  ThinLensHarness() {
    auto noise = blueNoiseTile(64);
    glCreateTextures(GL_TEXTURE_2D, 1, &noiseTex);
    glTextureStorage2D(noiseTex, 1, GL_R16, 64, 64);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTextureSubImage2D(noiseTex, 0, 0, 0, 64, 64, GL_RED, GL_UNSIGNED_SHORT,
                        noise.data());
    glTextureParameteri(noiseTex, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteri(noiseTex, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

    glCreateBuffers(1, &macroBuf);
    MacroBuf init{};
    glNamedBufferData(macroBuf, sizeof(MacroBuf), &init, GL_DYNAMIC_COPY);
  }
  ~ThinLensHarness() {
    glDeleteTextures(1, &noiseTex);
    glDeleteBuffers(1, &macroBuf);
  }

  void verifySamplerBudget() {
    const std::array<std::pair<const char *, GLuint>, 7> progs{{
        {"macroFocus", macroFocus.id},
        {"dofPrepare", prepare.id},
        {"dofReach", reach.id},
        {"dofSpread", spread.id},
        {"dofGather", gather.id},
        {"dofSmooth", smooth.id},
        {"dofCompose", compose.id},
    }};
    for (const auto &[name, id] : progs) {
      int s = countActiveSamplers(id);
      require(s <= 4, std::string(name) + " exceeds 4-sampler budget: " + std::to_string(s));
    }
  }

  MacroBuf runMacroFocus(float nearZ) {
    macroFocus.use();
    glBindTextureUnit(0, depth.id);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, macroBuf);
    macroFocus.set("nearZ", nearZ);
    glUniform2i(macroFocus.loc("targetSize"), w, h);
    macroFocus.set("paceReset", 0.016f, 1.f);
    macroFocus.set("enabled", 1);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_COMMAND_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT |
                    GL_BUFFER_UPDATE_BARRIER_BIT);
    MacroBuf out{};
    glGetNamedBufferSubData(macroBuf, 0, sizeof(MacroBuf), &out);
    return out;
  }

  void runPipeline(float nearZ, bool indirectMacro,
                   const std::array<float, 4> &photoDof) {
    const int mode = indirectMacro ? 1 : 0;
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, macroBuf);
    if (indirectMacro)
      glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, macroBuf);

    auto dispatch = [&](GLintptr offset, GLuint gx, GLuint gy) {
      if (indirectMacro)
        glDispatchComputeIndirect(offset);
      else
        glDispatchCompute(gx, gy, 1u);
    };

    prepare.use();
    glBindTextureUnit(0, resolved.id);
    glBindTextureUnit(1, depth.id);
    glBindImageTexture(0, prepared.id, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    prepare.set("nearZ", nearZ);
    glUniform2i(prepare.loc("fullSize"), w, h);
    glUniform2i(prepare.loc("halfSize"), hw, hh);
    prepare.set("uDofMode", mode);
    prepare.set("uPhotoDof", photoDof[0], photoDof[1], photoDof[2], photoDof[3]);
    dispatch(GLintptr(32), GLuint((hw + 7) / 8), GLuint((hh + 7) / 8));
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);

    reach.use();
    glBindTextureUnit(0, prepared.id);
    glBindImageTexture(0, tileReach.id, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R16F);
    glUniform2i(reach.loc("halfSize"), hw, hh);
    dispatch(GLintptr(48), GLuint(tw), GLuint(th));
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);

    spread.use();
    glBindTextureUnit(0, tileReach.id);
    glBindImageTexture(0, tileSpread.id, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R16F);
    glUniform2i(spread.loc("tileSize"), tw, th);
    spread.set("uDofMode", mode);
    spread.set("uPhotoDof", photoDof[0], photoDof[1], photoDof[2], photoDof[3]);
    dispatch(GLintptr(64), GLuint((tw + 7) / 8), GLuint((th + 7) / 8));
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);

    gather.use();
    glBindTextureUnit(0, prepared.id);
    glBindTextureUnit(1, tileSpread.id);
    glBindTextureUnit(2, noiseTex);
    glBindImageTexture(0, back0.id, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    glBindImageTexture(1, front0.id, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    glUniform2i(gather.loc("halfSize"), hw, hh);
    glUniform2i(gather.loc("tileSize"), tw, th);
    gather.set("uDofMode", mode);
    gather.set("uPhotoDof", photoDof[0], photoDof[1], photoDof[2], photoDof[3]);
    dispatch(GLintptr(32), GLuint((hw + 7) / 8), GLuint((hh + 7) / 8));
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);

    smooth.use();
    glBindTextureUnit(0, back0.id);
    glBindTextureUnit(1, front0.id);
    glBindImageTexture(0, back1.id, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    glBindImageTexture(1, front1.id, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    glUniform2i(smooth.loc("halfSize"), hw, hh);
    dispatch(GLintptr(32), GLuint((hw + 7) / 8), GLuint((hh + 7) / 8));
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);

    compose.use();
    glBindTextureUnit(0, resolved.id);
    glBindTextureUnit(1, depth.id);
    glBindTextureUnit(2, back1.id);
    glBindTextureUnit(3, front1.id);
    glBindImageTexture(0, outTex.id, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    compose.set("nearZ", nearZ);
    glUniform2i(compose.loc("fullSize"), w, h);
    glUniform2i(compose.loc("halfSize"), hw, hh);
    compose.set("uDofMode", mode);
    compose.set("uPhotoDof", photoDof[0], photoDof[1], photoDof[2], photoDof[3]);
    dispatch(GLintptr(0), GLuint((w + 7) / 8), GLuint((h + 7) / 8));

    if (indirectMacro)
      glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, 0);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                    GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                    GL_SHADER_STORAGE_BARRIER_BIT);
  }
};

void testEnergyConservation(ThinLensHarness &h) {
  const float nearZ = 0.05f;
  const std::array<float, 4> photoDof{2.0f, 85.f, 1.8f, 10.f};
  const std::array<float, 3> lin{1.4f, 0.7f, 0.35f};
  const auto sq = squashRGB(lin[0], lin[1], lin[2]);
  std::vector<float> rgba(size_t(h.w) * size_t(h.h) * 4u);
  for (size_t i = 0; i < size_t(h.w) * size_t(h.h); ++i) {
    rgba[4 * i + 0] = sq[0];
    rgba[4 * i + 1] = sq[1];
    rgba[4 * i + 2] = sq[2];
    rgba[4 * i + 3] = 1.f;
  }
  h.resolved.uploadRGBA(rgba);

  for (float distM : {0.55f, 2.0f, 40.0f}) {
    std::vector<float> d(size_t(h.w) * size_t(h.h), nearZ / distM);
    h.depth.uploadDepth(d);
    h.runPipeline(nearZ, false, photoDof);
    auto out = h.outTex.readRGBA();
    const size_t mid = (size_t(h.h / 2) * size_t(h.w) + size_t(h.w / 2)) * 4u;
    auto outLin = expandRGB(out[mid], out[mid + 1], out[mid + 2]);
    for (int c = 0; c < 3; ++c) {
      float err = std::abs(outLin[c] - lin[c]);
      // The field crosses three RGBA16F targets in squashed form. Linear 1.4
      // squashes to 0.583, where one half-float step is 2^-11 and expandRGB
      // magnifies it by 1/(1-0.583)^2 = 5.76, so each stored pass can move the
      // expanded value by up to 0.0028. NVIDIA rounds to nearest and lands
      // under 2e-3; AMD radeonsi rounds differently and measures 0.0047
      // (0.33%). 6e-3 covers three passes of rounding on both drivers and is
      // still far below a real energy fault: one lost or doubled tap of the
      // 48-tap gather moves linear 1.4 by 0.029.
      require(err < 6e-3f,
              "uniform-field energy conservation drift at dist=" +
                  std::to_string(distM) + " ch=" + std::to_string(c) +
                  " err=" + std::to_string(err));
    }
  }
}

void testSharpForegroundEdgeHaloBounds(ThinLensHarness &h) {
  // Left half: sharp in-focus bright green (dist == focus = 2.0 m).
  // Right half: far blurred dark blue background (dist = 60.0 m).
  const float nearZ = 0.05f;
  const std::array<float, 4> photoDof{2.0f, 85.f, 1.8f, 10.f};
  const auto fgSq = squashRGB(0.05f, 2.4f, 0.05f);
  const auto bgSq = squashRGB(0.05f, 0.08f, 0.8f);
  std::vector<float> rgba(size_t(h.w) * size_t(h.h) * 4u);
  std::vector<float> d(size_t(h.w) * size_t(h.h));
  const int splitX = h.w / 2;
  for (int y = 0; y < h.h; ++y) {
    for (int x = 0; x < h.w; ++x) {
      size_t idx = size_t(y) * size_t(h.w) + size_t(x);
      bool fg = x < splitX;
      auto sq = fg ? fgSq : bgSq;
      rgba[4 * idx + 0] = sq[0];
      rgba[4 * idx + 1] = sq[1];
      rgba[4 * idx + 2] = sq[2];
      rgba[4 * idx + 3] = 1.f;
      d[idx] = nearZ / (fg ? 2.0f : 60.0f);
    }
  }
  h.resolved.uploadRGBA(rgba);
  h.depth.uploadDepth(d);
  h.runPipeline(nearZ, false, photoDof);
  auto out = h.outTex.readRGBA();

  const int row = h.h / 2;
  // 1. Sharp foreground side (even 1 px from edge) must have ZERO background bleed.
  for (int dx = 1; dx <= 6; ++dx) {
    size_t idx = (size_t(row) * size_t(h.w) + size_t(splitX - dx)) * 4u;
    auto c = expandRGB(out[idx], out[idx + 1], out[idx + 2]);
    require(std::abs(c[1] - 2.4f) < 0.02f && c[2] < 0.08f && out[idx + 3] < 0.02f,
            "background bled onto sharp foreground at dx=-" + std::to_string(dx));
  }
  // 2. Blurred background side must have ZERO bright green rim halo from sharp foreground.
  for (int dx = 1; dx <= 8; ++dx) {
    size_t idx = (size_t(row) * size_t(h.w) + size_t(splitX + dx)) * 4u;
    auto c = expandRGB(out[idx], out[idx + 1], out[idx + 2]);
    require(c[1] < 0.14f,
            "sharp foreground leaked green halo into blurred background at dx=+" +
                std::to_string(dx) + " g=" + std::to_string(c[1]));
  }
}

void testThinForegroundTileReach(ThinLensHarness &h) {
  // 2-full-px (1-half-px) thin blurry foreground grass blade (dist = 0.45 m)
  // centered on a sharp in-focus dark background (dist = focus = 2.0 m).
  const float nearZ = 0.05f;
  const std::array<float, 4> photoDof{2.0f, 85.f, 1.8f, 10.f};
  const auto bladeSq = squashRGB(2.5f, 1.8f, 0.1f);
  const auto bgSq = squashRGB(0.05f, 0.12f, 0.2f);
  std::vector<float> rgba(size_t(h.w) * size_t(h.h) * 4u);
  std::vector<float> d(size_t(h.w) * size_t(h.h));
  const int bladeX = h.w / 2; // spans bladeX and bladeX+1 (exactly 1 half-res column)
  for (int y = 0; y < h.h; ++y) {
    for (int x = 0; x < h.w; ++x) {
      size_t idx = size_t(y) * size_t(h.w) + size_t(x);
      bool blade = (x == bladeX || x == bladeX + 1);
      auto sq = blade ? bladeSq : bgSq;
      rgba[4 * idx + 0] = sq[0];
      rgba[4 * idx + 1] = sq[1];
      rgba[4 * idx + 2] = sq[2];
      rgba[4 * idx + 3] = 1.f;
      d[idx] = nearZ / (blade ? 0.45f : 2.0f);
    }
  }
  h.resolved.uploadRGBA(rgba);
  h.depth.uploadDepth(d);
  h.runPipeline(nearZ, false, photoDof);

  // Verify 8x8 tile reach detected the 1-half-px blade and spread dilated to neighbor tile.
  auto reachData = h.tileReach.readR();
  auto spreadData = h.tileSpread.readR();
  const int bladeTileX = (bladeX / 2) / 8;
  const int midTileY = h.th / 2;
  const float rCenter = reachData[size_t(midTileY) * size_t(h.tw) + size_t(bladeTileX)];
  const float sAdj = spreadData[size_t(midTileY) * size_t(h.tw) + size_t(bladeTileX - 1)];
  require(rCenter > 3.5f, "8x8 tile reach missed 1-half-px thin foreground blade: r=" +
                              std::to_string(rCenter));
  require(sAdj > 3.5f, "tile spread failed to dilate foreground reach to neighbor tile: s=" +
                           std::to_string(sAdj));

  // Verify smooth symmetric translucent foreground bokeh on both sides of the thin blade.
  auto out = h.outTex.readRGBA();
  const int row = h.h / 2;
  auto redAt = [&](int x) {
    size_t idx = (size_t(row) * size_t(h.w) + size_t(x)) * 4u;
    return expandRGB(out[idx], out[idx + 1], out[idx + 2])[0];
  };
  const float r0 = redAt(bladeX);
  const float rLeft = redAt(bladeX - 4);
  const float rRight = redAt(bladeX + 5);
  const float rFar = redAt(bladeX - 30);
  require(rLeft > 0.12f && rRight > 0.12f,
          "thin foreground blade bokeh failed to spread symmetrically: L=" +
              std::to_string(rLeft) + " R=" + std::to_string(rRight));
  require(std::abs(rLeft - rRight) < 0.10f,
          "thin foreground blade bokeh asymmetric: L=" + std::to_string(rLeft) +
              " R=" + std::to_string(rRight));
  // Ensure the thin blurred blade is translucent (no 100% opaque hard core at center).
  require(r0 < 1.6f && r0 > rLeft * 0.85f,
          "thin foreground blade core not smoothly translucent: r0=" +
              std::to_string(r0) + " rLeft=" + std::to_string(rLeft));
  require(std::abs(rFar - 0.05f) < 0.01f,
          "far background outside foreground bokeh reach was disturbed: rFar=" +
              std::to_string(rFar));
}

void testMacroFocusIndirectSkip(ThinLensHarness &h) {
  const float nearZ = 0.04f;
  // 1. Focus >= 0.85 m (and open sky rawDepth = 0.0) MUST emit (0, 0, 0, 0) indirect dispatches!
  for (float rawDepth : {nearZ / 0.86f, nearZ / 1.50f, nearZ / 50.0f, 0.0f}) {
    std::vector<float> d(size_t(h.w) * size_t(h.h), rawDepth);
    h.depth.uploadDepth(d);
    MacroBuf mb = h.runMacroFocus(nearZ);
    require(mb.state[1] == 0.0f, "macro weight must be 0.0 for focus >= 0.85 m");
    for (int i = 0; i < 4; ++i) {
      require(mb.dispatchFull[i] == 0u && mb.dispatchHalf[i] == 0u &&
                  mb.dispatchReach[i] == 0u && mb.dispatchSpread[i] == 0u,
              "indirect dispatch must be strictly (0,0,0,0) when focus >= 0.85 m");
    }
  }

  // 2. Close-focus subject (0.35 m) in center ROI + far background (5.0 m) on right.
  const auto fgSq = squashRGB(0.9f, 0.8f, 0.2f);
  const auto bgSq = squashRGB(0.1f, 0.25f, 0.9f);
  std::vector<float> rgba(size_t(h.w) * size_t(h.h) * 4u);
  std::vector<float> d(size_t(h.w) * size_t(h.h));
  for (int y = 0; y < h.h; ++y) {
    for (int x = 0; x < h.w; ++x) {
      size_t idx = size_t(y) * size_t(h.w) + size_t(x);
      bool closeSubj = (x < (h.w * 3) / 4);
      auto sq = closeSubj ? fgSq : bgSq;
      rgba[4 * idx + 0] = sq[0];
      rgba[4 * idx + 1] = sq[1];
      rgba[4 * idx + 2] = sq[2];
      rgba[4 * idx + 3] = 1.f;
      d[idx] = nearZ / (closeSubj ? 0.35f : 5.0f);
    }
  }
  h.resolved.uploadRGBA(rgba);
  h.depth.uploadDepth(d);
  MacroBuf mb = h.runMacroFocus(nearZ);
  require(mb.state[1] > 0.6f, "macro weight must activate strongly at 0.35 m");
  require(mb.dispatchFull[0] == uint32_t((h.w + 7) / 8) &&
              mb.dispatchFull[1] == uint32_t((h.h + 7) / 8) &&
              mb.dispatchFull[2] == 1u,
          "dispatchFull dimensions mismatch");
  require(mb.dispatchHalf[0] == uint32_t((h.hw + 7) / 8) &&
              mb.dispatchHalf[1] == uint32_t((h.hh + 7) / 8) &&
              mb.dispatchHalf[2] == 1u,
          "dispatchHalf dimensions mismatch");
  require(mb.dispatchReach[0] == uint32_t(h.tw) &&
              mb.dispatchReach[1] == uint32_t(h.th) &&
              mb.dispatchReach[2] == 1u,
          "dispatchReach dimensions mismatch");
  require(mb.dispatchSpread[0] == uint32_t((h.tw + 7) / 8) &&
              mb.dispatchSpread[1] == uint32_t((h.th + 7) / 8) &&
              mb.dispatchSpread[2] == 1u,
          "dispatchSpread dimensions mismatch");

  // Run the full indirect 5-stage pipeline!
  h.runPipeline(nearZ, true, std::array<float, 4>{});
  auto out = h.outTex.readRGBA();
  const size_t subjIdx = (size_t(h.h / 2) * size_t(h.w) + size_t(h.w / 4)) * 4u;
  const size_t bgIdx = (size_t(h.h / 2) * size_t(h.w) + size_t((h.w * 7) / 8)) * 4u;
  require(out[subjIdx + 3] < 0.01f, "in-focus macro subject must stay sharp (normCoc == 0)");
  require(out[bgIdx + 3] > 0.25f, "far background in macro shot must report nonzero blur CoC");
}

} // namespace

int main() {
  try {
    setenv("OUTCROP_STRICT_SHADER_LOG", "1", 1);
    Display display;
    Options options;
    options.width = options.height = 64;
    options.capture = "hidden";
    display.open(options);

    ThinLensHarness harness;
    harness.verifySamplerBudget();
    testEnergyConservation(harness);
    testSharpForegroundEdgeHaloBounds(harness);
    testThinForegroundTileReach(harness);
    testMacroFocusIndirectSkip(harness);

    GLenum err = glGetError();
    require(err == GL_NO_ERROR, "GL error " + std::to_string(err));
    std::printf("planet_thin_lens_dof: ALL PASS (7 shaders, <=4 samplers, energy, halo, tile reach, >=0.85m skip)\n");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
