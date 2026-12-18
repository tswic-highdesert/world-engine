#include "fur_prt_weights.hpp"
#include "fur_system.hpp"
#include "shaders.hpp"
#include <GL/glew.h>
#include <SDL3/SDL.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(bool ok, const std::string &msg) {
  if (!ok)
    throw std::runtime_error("fur_neural_prt_test: " + msg);
}

bool finiteResult(const fur_system::FurPrtResult &r) {
  return std::isfinite(r.r) && std::isfinite(r.g) && std::isfinite(r.b) &&
         std::isfinite(r.sky);
}

void verifyWeightsAndBoundsCPU() {
  static_assert(fur_system::kFurPrtW1.size() + fur_system::kFurPrtB1.size() +
                    fur_system::kFurPrtW2.size() + fur_system::kFurPrtB2.size() +
                    fur_system::kFurPrtW3.size() + fur_system::kFurPrtB3.size() ==
                484,
                "Micro-MLP must have exact 8->16->16->4 = 484 float parameters");
  check(fur_system::kFurPrtFloatCount == 484, "kFurPrtFloatCount must equal 484");
  check(fur_system::kFurPrtValidationRMSE > 0.f &&
            fur_system::kFurPrtValidationRMSE < 0.025f,
        "Validation RMSE out of expected tight fit range: " +
            std::to_string(fur_system::kFurPrtValidationRMSE));

  uint32_t rng = 0x20261207u;
  auto nextF = [&]() {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return float(rng & 0x00FFFFFFu) / float(0x01000000u);
  };

  // Dense 20,000-point random + out-of-range stress sweep for non-negativity,
  // finiteness, and strict energy bounds.
  float maxRGB = 0.f, minRGB = 1e9f, maxSky = 0.f, minSky = 1e9f;
  for (int i = 0; i < 20000; ++i) {
    float scale = (i < 1000) ? 1.5f : 1.0f; // first 1000 test clamping on extreme inputs
    float NoL = (nextF() * 2.f - 1.f) * scale;
    float NoV = nextF() * scale;
    float LoV = (nextF() * 2.f - 1.f) * scale;
    float ToL = (nextF() * 2.f - 1.f) * scale;
    float ToV = (nextF() * 2.f - 1.f) * scale;
    float h = nextF() * scale;
    float rough = 0.15f + 0.75f * nextF();
    float luma = 0.04f + 0.91f * nextF();
    auto res = fur_system::evalFurNeuralPRT_CPU(NoL, NoV, LoV, ToL, ToV, h, rough, luma);
    check(finiteResult(res), "Non-finite output at sample " + std::to_string(i));
    check(res.r >= 0.f && res.g >= 0.f && res.b >= 0.f,
          "Negative direct multi-scatter at sample " + std::to_string(i));
    check(res.r <= 1.85f && res.g <= 1.85f && res.b <= 1.85f,
          "Direct multi-scatter exceeded energy bound at sample " + std::to_string(i));
    check(res.sky >= 0.30f && res.sky <= 1.35f,
          "Sky multi-scatter factor out of [0.30, 1.35] at sample " + std::to_string(i));
    maxRGB = std::max({maxRGB, res.r, res.g, res.b});
    minRGB = std::min({minRGB, res.r, res.g, res.b});
    maxSky = std::max(maxSky, res.sky);
    minSky = std::min(minSky, res.sky);
  }
  check(maxRGB > 0.45f, "Expected strong backlit multi-scatter peak (>0.45), got " +
                            std::to_string(maxRGB));

  // Physical lighting invariants:
  // 1. Backlit grazing outer tips must glow warmer and stronger than front-lit center.
  auto backlitTip = fur_system::evalFurNeuralPRT_CPU(0.05f, 0.12f, -0.94f, 0.10f, -0.10f, 0.92f, 0.40f, 0.55f);
  auto frontCenter = fur_system::evalFurNeuralPRT_CPU(0.95f, 0.96f, 0.92f, 0.10f, 0.10f, 0.50f, 0.40f, 0.55f);
  auto deepShadowRoot = fur_system::evalFurNeuralPRT_CPU(-0.92f, 0.92f, -0.85f, 0.05f, -0.05f, 0.04f, 0.48f, 0.50f);

  check(backlitTip.r > frontCenter.r * 2.0f,
        "Backlit outer fur tip must exceed front-lit center scatter (backlitR=" +
            std::to_string(backlitTip.r) + ", frontR=" + std::to_string(frontCenter.r) + ")");
  check(backlitTip.r > backlitTip.g && backlitTip.g > backlitTip.b,
        "Backlit multi-scatter must show warm melanin shift R > G > B (" +
            std::to_string(backlitTip.r) + "," + std::to_string(backlitTip.g) + "," +
            std::to_string(backlitTip.b) + ")");
  check(frontCenter.r < 0.35f && frontCenter.g < 0.35f,
        "Front-lit center must remain subtle so 2K coat texture never washes out");
  check(deepShadowRoot.r < 0.10f && deepShadowRoot.sky < 0.70f,
        "Deep shaded root must stay dark/grounded without washed-out grey shadow");

  // 2. Root-to-tip sky multi-scatter monotonicity across angles.
  for (float NoV : {0.15f, 0.55f, 0.95f}) {
    auto root = fur_system::evalFurNeuralPRT_CPU(-0.3f, NoV, 0.1f, 0.2f, -0.2f, 0.05f, 0.48f, 0.50f);
    auto tip = fur_system::evalFurNeuralPRT_CPU(-0.3f, NoV, 0.1f, 0.2f, -0.2f, 0.95f, 0.48f, 0.50f);
    check(tip.sky > root.sky + 0.20f,
          "Outer tip sky multi-scatter must clearly exceed deep root AO");
  }

  // 3. Higher coat albedo luminance scatters more multi-bounce energy than dark coat.
  auto darkCoat = fur_system::evalFurNeuralPRT_CPU(0.10f, 0.18f, -0.85f, 0.1f, -0.1f, 0.85f, 0.45f, 0.08f);
  auto creamCoat = fur_system::evalFurNeuralPRT_CPU(0.10f, 0.18f, -0.85f, 0.1f, -0.1f, 0.85f, 0.45f, 0.88f);
  check(creamCoat.r > darkCoat.r * 1.20f && creamCoat.sky > darkCoat.sky,
        "Bright cream coat must carry more multi-bounce energy than dark coat");

  // 4. Smoothness across continuous angular sweeps (backlit -> terminator -> front-lit).
  float maxStepDelta = 0.f;
  fur_system::FurPrtResult prev{};
  for (int k = 0; k <= 100; ++k) {
    float angle = float(k) / 100.f * 3.14159265f; // 0 = front-lit, pi = backlit
    float NoL = std::cos(angle);
    float NoV = 0.25f;
    float LoV = std::cos(angle * 0.95f);
    auto cur = fur_system::evalFurNeuralPRT_CPU(NoL, NoV, LoV, 0.15f, -0.10f, 0.80f, 0.44f, 0.55f);
    if (k > 0) {
      float d = std::max({std::fabs(cur.r - prev.r), std::fabs(cur.g - prev.g),
                          std::fabs(cur.b - prev.b), std::fabs(cur.sky - prev.sky)});
      maxStepDelta = std::max(maxStepDelta, d);
    }
    prev = cur;
  }
  check(maxStepDelta < 0.09f,
        "Angular sweep showed discontinuity (maxStepDelta=" + std::to_string(maxStepDelta) + ")");

  std::cout << "  [1/2] CPU Neural PRT bounds & physics OK: floats=" << fur_system::kFurPrtFloatCount
            << ", valRMSE=" << fur_system::kFurPrtValidationRMSE
            << ", rgbRange=[" << minRGB << ", " << maxRGB << "]"
            << ", skyRange=[" << minSky << ", " << maxSky << "]"
            << ", maxSweepDelta=" << maxStepDelta << "\n";
}

int compileStrictProgram(const char *label, const char *vsSrc, const char *fsSrc,
                         const std::vector<const char *> &tfVaryings = {}) {
  auto compile = [&](GLenum stage, const char *src, const char *stageName) {
    GLuint s = glCreateShader(stage);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0, logLen = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    glGetShaderiv(s, GL_INFO_LOG_LENGTH, &logLen);
    std::string log;
    if (logLen > 1) {
      log.resize(size_t(logLen));
      glGetShaderInfoLog(s, logLen, nullptr, log.data());
      while (!log.empty() && (log.back() == '\0' || log.back() == '\n' ||
                              log.back() == '\r' || log.back() == ' '))
        log.pop_back();
    }
    check(ok == GL_TRUE, std::string(label) + " " + stageName + " compile failed: " + log);
    check(log.empty(), std::string(label) + " " + stageName + " non-empty strict log: " + log);
    return s;
  };
  GLuint vs = compile(GL_VERTEX_SHADER, vsSrc, "VS");
  GLuint fs = compile(GL_FRAGMENT_SHADER, fsSrc, "FS");
  GLuint prog = glCreateProgram();
  glAttachShader(prog, vs);
  glAttachShader(prog, fs);
  if (!tfVaryings.empty())
    glTransformFeedbackVaryings(prog, GLsizei(tfVaryings.size()), tfVaryings.data(),
                                GL_INTERLEAVED_ATTRIBS);
  glLinkProgram(prog);
  GLint ok = 0, logLen = 0;
  glGetProgramiv(prog, GL_LINK_STATUS, &ok);
  glGetProgramiv(prog, GL_INFO_LOG_LENGTH, &logLen);
  std::string log;
  if (logLen > 1) {
    log.resize(size_t(logLen));
    glGetProgramInfoLog(prog, logLen, nullptr, log.data());
    while (!log.empty() && (log.back() == '\0' || log.back() == '\n' ||
                            log.back() == '\r' || log.back() == ' '))
      log.pop_back();
  }
  check(ok == GL_TRUE, std::string(label) + " link failed: " + log);
  check(log.empty(), std::string(label) + " non-empty strict link log: " + log);

  GLint activeUniforms = 0;
  glGetProgramiv(prog, GL_ACTIVE_UNIFORMS, &activeUniforms);
  int samplers = 0;
  for (GLint i = 0; i < activeUniforms; ++i) {
    GLsizei len = 0;
    GLint size = 0;
    GLenum type = 0;
    char name[128]{};
    glGetActiveUniform(prog, GLuint(i), sizeof(name), &len, &size, &type, name);
    if (type == GL_SAMPLER_2D || type == GL_SAMPLER_2D_ARRAY ||
        type == GL_SAMPLER_2D_SHADOW || type == GL_SAMPLER_2D_ARRAY_SHADOW ||
        type == GL_SAMPLER_3D || type == GL_SAMPLER_CUBE ||
        type == GL_SAMPLER_BUFFER)
      samplers += size;
  }
  glDeleteProgram(prog);
  glDeleteShader(vs);
  glDeleteShader(fs);
  return samplers;
}

void verifyGpuShaderParityAndSamplers() {
  if (!SDL_Init(SDL_INIT_VIDEO)) {
    std::cout << "  [2/2] GPU parity check skipped (no SDL video context)\n";
    return;
  }
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 6);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
  SDL_Window *win = SDL_CreateWindow("fur_neural_prt_test", 64, 64,
                                     SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
  if (!win) {
    SDL_Quit();
    std::cout << "  [2/2] GPU parity check skipped (headless window unavailable)\n";
    return;
  }
  SDL_GLContext ctx = SDL_GL_CreateContext(win);
  if (!ctx) {
    SDL_DestroyWindow(win);
    SDL_Quit();
    std::cout << "  [2/2] GPU parity check skipped (GL 4.6 context unavailable)\n";
    return;
  }
  glewExperimental = GL_TRUE;
  auto glewErr = glewInit();
  if (glewErr != GLEW_OK && !glCreateShader) {
    SDL_GL_DestroyContext(ctx);
    SDL_DestroyWindow(win);
    SDL_Quit();
    throw std::runtime_error("glewInit failed");
  }
  while (glGetError() != GL_NO_ERROR) {}

  try {
    // 1. Verify strict empty shader logs & exact +0 sampler budget on all fur shaders.
    auto furVs = fur_system::dedicatedVert(runnerPose);
    auto furFs = fur_system::dedicatedFrag();
    int furSamplers = compileStrictProgram("fur_system::dedicated", furVs.c_str(), furFs.c_str());
    check(furSamplers == 3,
          "fur_system::dedicated sampler budget changed (expected 3, got " +
              std::to_string(furSamplers) + ")");

    auto hairVs = fur_system::hairCardVert(runnerPose);
    auto hairFs = fur_system::hairCardFrag();
    int hairSamplers = compileStrictProgram("fur_system::hairCard", hairVs.c_str(), hairFs.c_str());
    check(hairSamplers == 3,
          "fur_system::hairCard sampler budget changed (expected 3, got " +
              std::to_string(hairSamplers) + ")");

    // 2. Transform-feedback GPU vs CPU exact parity check over 256 diverse inputs.
    std::string parityVs = std::string("#version 330 core\n") + R"GLSL(
layout(location=0) in vec4 aIn0;
layout(location=1) in vec4 aIn1;
out vec4 prtOut;
)GLSL" + fur_system::furPrtGLSL + R"GLSL(
void main() {
  prtOut = evalFurNeuralPRT(aIn0, aIn1);
  gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
}
)GLSL";
    const char *emptyFs = "#version 330 core\nvoid main() {}\n";

    GLuint vs = glCreateShader(GL_VERTEX_SHADER);
    const char *vsPtr = parityVs.c_str();
    glShaderSource(vs, 1, &vsPtr, nullptr);
    glCompileShader(vs);
    GLuint fs = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(fs, 1, &emptyFs, nullptr);
    glCompileShader(fs);
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    const char *varying = "prtOut";
    glTransformFeedbackVaryings(prog, 1, &varying, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(prog);
    GLint linked = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &linked);
    check(linked == GL_TRUE, "Parity TF program failed to link");

    constexpr int N = 256;
    std::vector<float> inputs(size_t(N) * 8);
    uint32_t rng = 0x51A7F00Du;
    auto nextF = [&]() {
      rng ^= rng << 13;
      rng ^= rng >> 17;
      rng ^= rng << 5;
      return float(rng & 0x00FFFFFFu) / float(0x01000000u);
    };
    for (int i = 0; i < N; ++i) {
      inputs[size_t(i) * 8 + 0] = nextF() * 2.f - 1.f;
      inputs[size_t(i) * 8 + 1] = nextF();
      inputs[size_t(i) * 8 + 2] = nextF() * 2.f - 1.f;
      inputs[size_t(i) * 8 + 3] = nextF() * 2.f - 1.f;
      inputs[size_t(i) * 8 + 4] = nextF() * 2.f - 1.f;
      inputs[size_t(i) * 8 + 5] = nextF();
      inputs[size_t(i) * 8 + 6] = 0.15f + 0.75f * nextF();
      inputs[size_t(i) * 8 + 7] = 0.04f + 0.91f * nextF();
    }

    GLuint vao = 0, vbo = 0, tfBuf = 0;
    glCreateVertexArrays(1, &vao);
    glCreateBuffers(1, &vbo);
    glNamedBufferStorage(vbo, GLsizeiptr(inputs.size() * sizeof(float)), inputs.data(), 0);
    glVertexArrayVertexBuffer(vao, 0, vbo, 0, 8 * sizeof(float));
    glEnableVertexArrayAttrib(vao, 0);
    glVertexArrayAttribFormat(vao, 0, 4, GL_FLOAT, GL_FALSE, 0);
    glVertexArrayAttribBinding(vao, 0, 0);
    glEnableVertexArrayAttrib(vao, 1);
    glVertexArrayAttribFormat(vao, 1, 4, GL_FLOAT, GL_FALSE, 4 * sizeof(float));
    glVertexArrayAttribBinding(vao, 1, 0);

    glCreateBuffers(1, &tfBuf);
    glNamedBufferStorage(tfBuf, GLsizeiptr(size_t(N) * 4 * sizeof(float)), nullptr,
                         GL_DYNAMIC_STORAGE_BIT);

    glUseProgram(prog);
    glBindVertexArray(vao);
    glEnable(GL_RASTERIZER_DISCARD);
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, tfBuf);
    glBeginTransformFeedback(GL_POINTS);
    glDrawArrays(GL_POINTS, 0, N);
    glEndTransformFeedback();
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, 0);
    glDisable(GL_RASTERIZER_DISCARD);
    glFinish();

    std::vector<float> gpuOut(size_t(N) * 4);
    glGetNamedBufferSubData(tfBuf, 0, GLsizeiptr(gpuOut.size() * sizeof(float)), gpuOut.data());

    float maxDiff = 0.f;
    for (int i = 0; i < N; ++i) {
      auto cpu = fur_system::evalFurNeuralPRT_CPU(
          inputs[size_t(i) * 8 + 0], inputs[size_t(i) * 8 + 1], inputs[size_t(i) * 8 + 2],
          inputs[size_t(i) * 8 + 3], inputs[size_t(i) * 8 + 4], inputs[size_t(i) * 8 + 5],
          inputs[size_t(i) * 8 + 6], inputs[size_t(i) * 8 + 7]);
      float gr = gpuOut[size_t(i) * 4 + 0];
      float gg = gpuOut[size_t(i) * 4 + 1];
      float gb = gpuOut[size_t(i) * 4 + 2];
      float gs = gpuOut[size_t(i) * 4 + 3];
      check(std::isfinite(gr + gg + gb + gs), "Non-finite GPU PRT output");
      maxDiff = std::max({maxDiff, std::fabs(gr - cpu.r), std::fabs(gg - cpu.g),
                          std::fabs(gb - cpu.b), std::fabs(gs - cpu.sky)});
    }
    check(maxDiff < 2e-4f, "GPU GLSL vs CPU mismatch (maxDiff=" + std::to_string(maxDiff) + ")");

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &tfBuf);
    glDeleteProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    check(glGetError() == GL_NO_ERROR, "OpenGL error during fur_neural_prt_test");

    std::cout << "  [2/2] GPU GLSL strict logs, +0 samplers (fur=" << furSamplers
              << ", hair=" << hairSamplers << ") & GPU/CPU parity OK (maxDiff="
              << maxDiff << ", GL 0x0)\n";
  } catch (...) {
    SDL_GL_DestroyContext(ctx);
    SDL_DestroyWindow(win);
    SDL_Quit();
    throw;
  }
  SDL_GL_DestroyContext(ctx);
  SDL_DestroyWindow(win);
  SDL_Quit();
}

} // namespace

int main() {
  try {
    verifyWeightsAndBoundsCPU();
    verifyGpuShaderParityAndSamplers();
    std::cout << "PASS: fur_neural_prt_test\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}
