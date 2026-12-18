#include "planet_extreme_weather.hpp"
#include "wind_audio.hpp"
#include <GL/glew.h>
#include <SDL3/SDL.h>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
  if (!cond)
    throw std::runtime_error(msg);
}

bool approxEq(double a, double b, double eps = 1e-6) {
  return std::abs(a - b) <= eps;
}

float rmsStereo(const std::vector<float> &samples) {
  double sum = 0.0;
  for (float s : samples) {
    require(std::isfinite(s), "Non-finite audio sample");
    require(s >= -1.f && s <= 1.f, "Audio sample clipped outside [-1, 1]");
    sum += double(s) * double(s);
  }
  return samples.empty() ? 0.f : float(std::sqrt(sum / double(samples.size())));
}

struct GlContext {
  SDL_Window *win = nullptr;
  SDL_GLContext ctx = nullptr;

  bool open(int w, int h) {
    if (!SDL_Init(SDL_INIT_VIDEO))
      return false;
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK,
                        SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS,
                        SDL_GL_CONTEXT_FORWARD_COMPATIBLE_FLAG);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 6);
    win = SDL_CreateWindow("extreme_weather_test", w, h,
                           SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
    if (!win) {
      SDL_Quit();
      return false;
    }
    ctx = SDL_GL_CreateContext(win);
    if (!ctx) {
      SDL_DestroyWindow(win);
      win = nullptr;
      SDL_Quit();
      return false;
    }
    glewExperimental = GL_TRUE;
    GLenum err = glewInit();
    if (err != GLEW_OK && !glCreateBuffers) {
      SDL_GL_DestroyContext(ctx);
      SDL_DestroyWindow(win);
      ctx = nullptr;
      win = nullptr;
      SDL_Quit();
      return false;
    }
    while (glGetError() != GL_NO_ERROR) {
    }
    return true;
  }

  ~GlContext() {
    if (ctx)
      SDL_GL_DestroyContext(ctx);
    if (win)
      SDL_DestroyWindow(win);
    if (ctx || win)
      SDL_Quit();
  }
};

GLuint compileStrict(GLenum type, const char *src, const char *label) {
  GLuint s = glCreateShader(type);
  glShaderSource(s, 1, &src, nullptr);
  glCompileShader(s);
  GLint ok = 0, logLen = 0;
  glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
  glGetShaderiv(s, GL_INFO_LOG_LENGTH, &logLen);
  std::string log;
  if (logLen > 1) {
    log.resize(size_t(logLen));
    glGetShaderInfoLog(s, logLen, nullptr, log.data());
  }
  require(ok == GL_TRUE, std::string(label) + " compile failed: " + log);
  require(logLen <= 1, std::string(label) + " non-empty compile log: " + log);
  return s;
}

GLuint linkStrict(const char *vsSrc, const char *fsSrc, const char *label) {
  GLuint vs = compileStrict(GL_VERTEX_SHADER, vsSrc, label);
  GLuint fs = compileStrict(GL_FRAGMENT_SHADER, fsSrc, label);
  GLuint prog = glCreateProgram();
  glAttachShader(prog, vs);
  glAttachShader(prog, fs);
  glLinkProgram(prog);
  glDeleteShader(vs);
  glDeleteShader(fs);
  GLint ok = 0, logLen = 0;
  glGetProgramiv(prog, GL_LINK_STATUS, &ok);
  glGetProgramiv(prog, GL_INFO_LOG_LENGTH, &logLen);
  std::string log;
  if (logLen > 1) {
    log.resize(size_t(logLen));
    glGetProgramInfoLog(prog, logLen, nullptr, log.data());
  }
  require(ok == GL_TRUE, std::string(label) + " link failed: " + log);
  require(logLen <= 1, std::string(label) + " non-empty link log: " + log);
  return prog;
}

} // namespace

int main(int argc, char **argv) {
  using namespace planet;
  using namespace planet::extreme_weather;
  try {
    const std::filesystem::path bankDir =
        argc > 1 ? std::filesystem::path(argv[1])
                 : std::filesystem::path("assets/audio/bank");

    // 1. CLI parsing & zero-intensity canonical invariance.
    require(parseKind("none") == Kind::None, "parseKind(none)");
    require(parseKind("lightning") == Kind::Lightning, "parseKind(lightning)");
    require(parseKind("blizzard") == Kind::Blizzard, "parseKind(blizzard)");
    require(parseKind("sandstorm") == Kind::Sandstorm, "parseKind(sandstorm)");

    for (Kind k : {Kind::None, Kind::Lightning, Kind::Blizzard, Kind::Sandstorm}) {
      Config zeroCfg{k, 0.f, 0x5702a1u};
      require(!zeroCfg.active(), "Zero intensity must be inactive");
      require(zeroCfg.clampedIntensity() == 0.f, "Zero clampedIntensity");
      require(windMultiplier(zeroCfg) == 1.f, "Zero intensity alters wind");
      require(rainBoost(zeroCfg) == 0.f, "Zero intensity alters rain");
      require(blizzardExtinctionPerKm(zeroCfg) == 0.f, "Zero blizzard ext");
      require(sandstormExtinctionPerKm(zeroCfg) == 0.f, "Zero sandstorm ext");
      require(visibilityRangeM(zeroCfg) == 1.e6f, "Zero intensity alters vis");
      require(approxEq(desertWildlifeShelterDrive(zeroCfg, 0.12f), 0.12f),
              "Zero intensity alters wildlife shelter drive");

      Controller ctrl;
      ctrl.configure(zeroCfg);
      const Axis eye{0.0, double(radius) + 20.0, 0.0};
      const auto &st = ctrl.update(10.0, eye, {0.f, 0.f, 1.f}, {1.f, 0.f, 0.f});
      require(!st.hasBolt && st.eyeRelSegments.empty() && !st.hasLocalHaboob &&
                  st.flashStrength == 0.f && st.audio.intensity == 0.f &&
                  st.audio.thunderSeq == 0,
              "Zero intensity controller emitted non-empty state");
    }

    // Bit-identical audio invariance at zero extreme weather intensity.
    {
      WindAudio baseAudio(bankDir), zeroAudio(bankDir);
      FaunaAudioCue cueA{}, cueB{};
      cueA.beds.rain = 0.25f;
      cueB.beds.rain = 0.25f;
      cueB.extreme = {}; // intensity == 0
      std::vector<float> bufA(4800 * 2, 0.f), bufB(4800 * 2, 0.f);
      baseAudio.render(bufA.data(), 4800, 0.f, 0.8f, nullptr, nullptr, &cueA);
      zeroAudio.render(bufB.data(), 4800, 0.f, 0.8f, nullptr, nullptr, &cueB);
      require(bufA == bufB,
              "Zero-intensity extreme weather altered baseline audio samples");
    }

    // 2. Branching lightning bolt determinism, 2-3 branch orders, tapering.
    {
      const Axis up{0.0, 1.0, 0.0};
      const Axis start{0.0, double(radius) + 1250.0, 1100.0};
      const Axis end{45.0, double(radius) + 10.0, 1100.0};
      auto b1 = buildLightningBolt(start, end, up, 0x1337beefu, 3, false);
      auto b2 = buildLightningBolt(start, end, up, 0x1337beefu, 3, false);
      auto b3 = buildLightningBolt(start, end, up, 0x98765432u, 3, false);
      auto ic = buildLightningBolt(start, start + Axis{600.0, -140.0, 40.0}, up,
                                   0x1337beefu, 2, true);
      require(b1.segments.size() == b2.segments.size() && !b1.segments.empty(),
              "Lightning bolt generation not deterministic in size");
      require(b1.maxOrder == 3, "CG bolt missing 3rd branch order");
      require(ic.maxOrder == 2, "IC bolt missing 2nd branch order");
      std::array<int, 4> orderCounts{};
      float trunkRadiusSum = 0.f, tipRadiusSum = 0.f;
      int trunkCount = 0, tipCount = 0;
      for (size_t i = 0; i < b1.segments.size(); ++i) {
        const auto &s1 = b1.segments[i];
        const auto &s2 = b2.segments[i];
        require(s1.ax == s2.ax && s1.ay == s2.ay && s1.az == s2.az &&
                    s1.bx == s2.bx && s1.by == s2.by && s1.bz == s2.bz &&
                    s1.radiusA == s2.radiusA && s1.brightness == s2.brightness,
                "Lightning bolt generation not bit-deterministic");
        int ord = std::clamp(int(std::lround(s1.orderNorm * 3.f)), 0, 3);
        ++orderCounts[ord];
        if (ord == 0) {
          trunkRadiusSum += s1.radiusA;
          ++trunkCount;
        } else if (ord >= 2) {
          tipRadiusSum += s1.radiusB;
          ++tipCount;
        }
      }
      require(orderCounts[0] >= 64 && orderCounts[1] >= 16 &&
                  orderCounts[2] >= 16 && orderCounts[3] >= 8,
              "Insufficient segments across lightning branch orders 0..3");
      require((trunkRadiusSum / float(trunkCount)) >
                  2.5f * (tipRadiusSum / float(tipCount)),
              "Lightning trunk did not taper cleanly to fine branch tips");
      require((trunkRadiusSum / float(trunkCount)) < 0.65f,
              "Primary lightning channel radius too thick/blobby");
      bool differs = b1.segments.size() != b3.segments.size();
      if (!differs) {
        for (size_t i = 0; i < b1.segments.size(); ++i)
          if (b1.segments[i].ax != b3.segments[i].ax)
            differs = true;
      }
      require(differs, "Distinct lightning seeds produced identical bolts");
    }

    // 3. Flash decay (~0.18 s) and physical speed-of-sound thunder delay (d / 343.0 s).
    {
      require(approxEq(thunderDelaySeconds(343.0), 1.0, 1e-9), "343m delay");
      require(approxEq(thunderDelaySeconds(1029.0), 3.0, 1e-9), "1029m delay");
      require(approxEq(thunderDelaySeconds(1715.0), 5.0, 1e-9), "1715m delay");

      const float peak = flashEnvelope(0.022);
      const float decayTau = flashEnvelope(0.18);
      const float late = flashEnvelope(0.65);
      require(peak > 0.78f && decayTau > 0.25f && decayTau < 0.55f &&
                  late < 0.05f && flashEnvelope(1.4) == 0.f,
              "Lightning flash decay envelope out of spec");

      Controller ctrl;
      ctrl.configure(Config{Kind::Lightning, 0.9f, 0x5702a1u});
      const Axis eye{0.0, double(radius) + 30.0, 0.0};
      const V3 fwd{0.f, 0.f, 1.f}, right{1.f, 0.f, 0.f};
      auto floorZero = [](V3) { return 0.0; };

      const auto st0 = ctrl.update(100.0, eye, fwd, right, floorZero);
      require(st0.hasBolt && !st0.eyeRelSegments.empty(),
              "Initial supercell frame missing active lightning bolt");
      require(st0.flashStrength > 0.65f, "Initial flash not near peak");
      require(st0.audio.thunderSeq == 0, "Thunder fired prematurely at t=0");
      require(!ctrl.pendingThunder().empty(), "No pending thunder scheduled");

      const auto pt = ctrl.pendingThunder().front();
      const double expectedDelay = pt.distanceM / 343.0;
      require(approxEq(pt.arrivalTime - pt.strikeTime, expectedDelay, 1e-6),
              "Scheduled thunder delay != distanceM / 343.0");

      // Just before arrival: thunder must still be silent.
      const double arriveWorldTime = 100.0 + pt.arrivalTime;
      const auto stBefore =
          ctrl.update(arriveWorldTime - 0.05, eye, fwd, right, floorZero);
      require(stBefore.audio.thunderSeq == 0,
              "Thunder fired before speed-of-sound arrival time");

      // Right after arrival: thunder must trigger and drive Living World Audio S2!
      const auto stAfter =
          ctrl.update(arriveWorldTime + 0.02, eye, fwd, right, floorZero);
      require(stAfter.audio.thunderSeq == 1 && stAfter.audio.thunderGain > 0.f,
              "Thunder failed to trigger at distanceM / 343.0 arrival");
      require(approxEq(double(stAfter.audio.thunderDistanceM), pt.distanceM, 1e-2),
              "Triggered thunder distance mismatch");

      WindAudio thunderAudio(bankDir);
      FaunaAudioCue cue{};
      cue.extreme.kind = stAfter.audio.kind;
      cue.extreme.intensity = stAfter.audio.intensity;
      cue.extreme.thunderSeq = stAfter.audio.thunderSeq;
      cue.extreme.thunderDistanceM = stAfter.audio.thunderDistanceM;
      cue.extreme.thunderPan = stAfter.audio.thunderPan;
      cue.extreme.thunderGain = stAfter.audio.thunderGain;
      std::vector<float> buf(9600 * 2, 0.f);
      thunderAudio.render(buf.data(), 9600, 0.f, 0.f, nullptr, nullptr, &cue);
      require(thunderAudio.mixer().activeVoiceCount() > 0,
              "Living World Audio S2 did not activate thunder voice");
      const float thunderRms = rmsStereo(buf);
      require(thunderRms > 0.02f, "Rolling thunder audio RMS too low");
    }

    // 4. Blizzard & Sandstorm visibility, wind scaling, haboob motion, and wildlife shelter.
    {
      for (Kind k : {Kind::Blizzard, Kind::Sandstorm}) {
        const Config c0{k, 0.0f}, c1{k, 0.3f}, c2{k, 0.65f}, c3{k, 1.0f};
        require(windMultiplier(c0) < windMultiplier(c1) &&
                    windMultiplier(c1) < windMultiplier(c2) &&
                    windMultiplier(c2) < windMultiplier(c3),
                "Wind scaling not strictly monotonic with intensity");
        require(visibilityRangeM(c0) > visibilityRangeM(c1) &&
                    visibilityRangeM(c1) > visibilityRangeM(c2) &&
                    visibilityRangeM(c2) > visibilityRangeM(c3),
                "Visibility range not strictly decreasing with intensity");
      }

      // Sandstorm approaching haboob front + desert wildlife shelter trigger.
      Controller sandCtrl;
      sandCtrl.configure(Config{Kind::Sandstorm, 0.85f, 0x5702a1u});
      const Axis eye{0.0, double(radius) + 15.0, 0.0};
      const V3 fwd{0.f, 0.f, 1.f}, right{1.f, 0.f, 0.f};
      const auto s0 = sandCtrl.update(0.0, eye, fwd, right);
      const auto s1 = sandCtrl.update(30.0, eye, fwd, right);
      require(s0.hasLocalHaboob && s1.hasLocalHaboob,
              "Sandstorm missing approaching local haboob front");
      require(std::abs(dot(s0.localHaboob.center, s0.localHaboob.wind)) < 1e-4f,
              "Haboob wind not tangent to planetary sphere");
      const float d0 = dot(unit(eye.render()), s0.localHaboob.center);
      const float d1 = dot(unit(eye.render()), s1.localHaboob.center);
      const double standoff0M = std::acos(std::clamp(double(d0), -1.0, 1.0)) * double(radius);
      require(standoff0M >= 6000.0 && standoff0M <= 12000.0,
              "Initial haboob dust front standoff out of clear-foreground framing range");
      require(d1 > d0, "Approaching haboob dust wall failed to advance toward eye");
      require(!shouldDesertWildlifeShelter(Config{Kind::Sandstorm, 0.0f}, 0.0f),
              "Desert wildlife sheltered at zero intensity");
      require(shouldDesertWildlifeShelter(Config{Kind::Sandstorm, 0.85f}, 0.0f),
              "Desert wildlife failed to shelter during active haboob");

      // Audio cues for blizzard roaring alpine wind and sandstorm gritty scour.
      WindAudio blizAudio(bankDir), sandAudio(bankDir);
      FaunaAudioCue bcue{}, scue{};
      bcue.extreme.kind = int(Kind::Blizzard);
      bcue.extreme.intensity = 0.9f;
      bcue.extreme.alpineWindMod = 0.9f;
      scue.extreme.kind = int(Kind::Sandstorm);
      scue.extreme.intensity = 0.9f;
      scue.extreme.sandScourMod = 0.9f;
      std::vector<float> bbuf(4800 * 2, 0.f), sbuf(4800 * 2, 0.f);
      blizAudio.render(bbuf.data(), 4800, 0.f, 0.f, nullptr, nullptr, &bcue);
      sandAudio.render(sbuf.data(), 4800, 0.f, 0.f, nullptr, nullptr, &scue);
      require(rmsStereo(bbuf) > 0.01f, "Blizzard alpine wind audio silent");
      require(rmsStereo(sbuf) > 0.01f, "Sandstorm scouring wind audio silent");
    }

    // 5. OpenGL 4.6 shader compilation (empty logs) + draw pass (GL 0x0).
    GlContext gl;
    if (gl.open(128, 128)) {
      GLuint boltProg =
          linkStrict(lightningBoltVertex, lightningBoltFragment, "lightningBolt");
      GLuint partProg = linkStrict(extremeParticlesVertex,
                                   extremeParticlesFragment, "extremeParticles");
      auto countSamplers = [](GLuint prog) {
        GLint n = 0;
        glGetProgramiv(prog, GL_ACTIVE_UNIFORMS, &n);
        int samplers = 0;
        for (GLint i = 0; i < n; ++i) {
          GLint size = 0;
          GLenum type = 0;
          glGetActiveUniform(prog, GLuint(i), 0, nullptr, &size, &type, nullptr);
          if (type == GL_SAMPLER_2D || type == GL_SAMPLER_3D ||
              type == GL_SAMPLER_2D_ARRAY || type == GL_SAMPLER_2D_ARRAY_SHADOW)
            samplers += size;
        }
        return samplers;
      };
      require(countSamplers(boltProg) <= 32 && countSamplers(partProg) <= 32,
              "Extreme weather shader exceeded 32 active samplers");

      GLuint fbo = 0, colTex = 0, depthTex = 0, vao = 0, ssbo = 0;
      glCreateFramebuffers(1, &fbo);
      glCreateTextures(GL_TEXTURE_2D, 1, &colTex);
      glTextureStorage2D(colTex, 1, GL_RGBA16F, 128, 128);
      glNamedFramebufferTexture(fbo, GL_COLOR_ATTACHMENT0, colTex, 0);
      glCreateTextures(GL_TEXTURE_2D, 1, &depthTex);
      glTextureStorage2D(depthTex, 1, GL_R32F, 128, 128);
      std::vector<float> clearDepth(128 * 128, 0.f); // reversed-Z sky = 0
      glTextureSubImage2D(depthTex, 0, 0, 0, 128, 128, GL_RED, GL_FLOAT,
                          clearDepth.data());
      require(glCheckNamedFramebufferStatus(fbo, GL_DRAW_FRAMEBUFFER) ==
                  GL_FRAMEBUFFER_COMPLETE,
              "Test FBO incomplete");

      glGenVertexArrays(1, &vao);
      glBindVertexArray(vao);
      glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo);
      glViewport(0, 0, 128, 128);
      const float zeros[4] = {0.f, 0.f, 0.f, 1.f};
      glClearBufferfv(GL_COLOR, 0, zeros);

      Controller ctrl;
      ctrl.configure(Config{Kind::Lightning, 0.95f, 0x5702a1u});
      const Axis eye{0.0, double(radius) + 20.0, 0.0};
      const auto &st = ctrl.update(0.0, eye, {0.f, 0.f, 1.f}, {1.f, 0.f, 0.f},
                                   [](V3) { return 0.0; });
      glCreateBuffers(1, &ssbo);
      glNamedBufferData(
          ssbo, GLsizeiptr(st.eyeRelSegments.size() * sizeof(BoltSegment)),
          st.eyeRelSegments.data(), GL_STATIC_DRAW);

      glUseProgram(boltProg);
      glBindTextureUnit(0, depthTex);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo);
      glUniform3f(glGetUniformLocation(boltProg, "forwardDir"), 0.f, 0.f, 1.f);
      glUniform3f(glGetUniformLocation(boltProg, "rightVec"), 1.f, 0.f, 0.f);
      glUniform3f(glGetUniformLocation(boltProg, "upVec"), 0.f, 1.f, 0.f);
      glUniform2f(glGetUniformLocation(boltProg, "cameraJitter"), 0.f, 0.f);
      glUniform2f(glGetUniformLocation(boltProg, "viewport"), 128.f, 128.f);
      glUniform1f(glGetUniformLocation(boltProg, "invX"), 1.5f);
      glUniform1f(glGetUniformLocation(boltProg, "invY"), 1.5f);
      glUniform1f(glGetUniformLocation(boltProg, "nearM"), 0.2f);
      glUniform1f(glGetUniformLocation(boltProg, "farM"), 100000.f);
      glUniform1i(glGetUniformLocation(boltProg, "reversedZ"), 1);
      glUniform1i(glGetUniformLocation(boltProg, "hasMedium"), 0);
      glUniform1f(glGetUniformLocation(boltProg, "boltClock"), 0.5f);
      glEnable(GL_BLEND);
      glBlendFuncSeparate(GL_ONE, GL_ONE, GL_ZERO, GL_ONE_MINUS_SRC_ALPHA);
      glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4,
                            GLsizei(st.eyeRelSegments.size()));

      std::vector<float> pixels(128 * 128 * 4, 0.f);
      glGetTextureImage(colTex, 0, GL_RGBA, GL_FLOAT,
                        GLsizei(pixels.size() * sizeof(float)), pixels.data());
      float maxHdr = 0.f;
      for (size_t i = 0; i < pixels.size(); i += 4)
        maxHdr = std::max(maxHdr, std::max({pixels[i], pixels[i + 1], pixels[i + 2]}));
      require(maxHdr > 1.5f, "Rendered lightning bolt produced no HDR plasma output");

      // Also exercise extremeParticles shader for Blizzard & Sandstorm.
      glUseProgram(partProg);
      glUniform3f(glGetUniformLocation(partProg, "forwardDir"), 0.f, 0.f, 1.f);
      glUniform3f(glGetUniformLocation(partProg, "rightVec"), 1.f, 0.f, 0.f);
      glUniform3f(glGetUniformLocation(partProg, "upVec"), 0.f, 1.f, 0.f);
      glUniform3f(glGetUniformLocation(partProg, "eyeUp"), 0.f, 1.f, 0.f);
      glUniform3f(glGetUniformLocation(partProg, "latticeEast"), 1.f, 0.f, 0.f);
      glUniform3f(glGetUniformLocation(partProg, "latticeNorth"), 0.f, 0.f, 1.f);
      glUniform3f(glGetUniformLocation(partProg, "latticeFall"), 0.f, -1.f, 0.f);
      glUniform3f(glGetUniformLocation(partProg, "eyeInLattice"), 0.f, 0.f, 0.f);
      glUniform1f(glGetUniformLocation(partProg, "invX"), 1.5f);
      glUniform1f(glGetUniformLocation(partProg, "invY"), 1.5f);
      glUniform1f(glGetUniformLocation(partProg, "strength"), 0.9f);
      glUniform1f(glGetUniformLocation(partProg, "clockSec"), 1.2f);
      glUniform1i(glGetUniformLocation(partProg, "mode"), 2);
      const float sp[4] = {1.35f, 3.1f, 6.8f, 14.5f};
      const float ph[4] = {0.2f, 0.4f, 0.6f, 0.8f};
      const int cl[4] = {1, 2, 3, 4};
      glUniform4fv(glGetUniformLocation(partProg, "spacingZ"), 1, sp);
      glUniform4fv(glGetUniformLocation(partProg, "fallPhase"), 1, ph);
      glUniform4iv(glGetUniformLocation(partProg, "fallCells"), 1, cl);
      glUniform2f(glGetUniformLocation(partProg, "cameraJitter"), 0.f, 0.f);
      glUniform2f(glGetUniformLocation(partProg, "viewport"), 128.f, 128.f);
      glUniform1f(glGetUniformLocation(partProg, "nearM"), 0.2f);
      glUniform1f(glGetUniformLocation(partProg, "farM"), 100000.f);
      glUniform1i(glGetUniformLocation(partProg, "reversedZ"), 1);
      glUniform1i(glGetUniformLocation(partProg, "hasMedium"), 0);
      glUniform3f(glGetUniformLocation(partProg, "tintPrimary"), 0.8f, 0.9f, 1.f);
      glUniform3f(glGetUniformLocation(partProg, "tintSecondary"), 0.7f, 0.8f, 0.9f);
      glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO,
                          GL_ONE_MINUS_SRC_ALPHA);
      glDrawArrays(GL_TRIANGLES, 0, 4 * 16 * 16 * 12 * 6);
      glUniform1i(glGetUniformLocation(partProg, "mode"), 3);
      glDrawArrays(GL_TRIANGLES, 0, 4 * 16 * 16 * 12 * 6);
      glDisable(GL_BLEND);

      GLenum glErr = glGetError();
      require(glErr == GL_NO_ERROR,
              "OpenGL error during extreme weather shader pass: " +
                  std::to_string(glErr));

      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);
      glDeleteBuffers(1, &ssbo);
      glDeleteVertexArrays(1, &vao);
      glDeleteTextures(1, &colTex);
      glDeleteTextures(1, &depthTex);
      glDeleteFramebuffers(1, &fbo);
      glDeleteProgram(boltProg);
      glDeleteProgram(partProg);
      std::cout << "Extreme weather CPU + Audio S2 + OpenGL 4.6 (GL 0x0, maxHDR="
                << maxHdr << ") passed\n";
    } else {
      std::cout << "Extreme weather CPU + Audio S2 passed (no GL context)\n";
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "extreme_weather_test failed: " << e.what() << '\n';
    return 1;
  }
}
