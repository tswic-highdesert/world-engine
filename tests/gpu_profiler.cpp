#include "gpu_profiler.hpp"
#include "test_temp.hpp"
#include <GL/glew.h>
#include <algorithm>
#include <SDL3/SDL.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <json-c/json.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool cond, const std::string &msg) {
  if (!cond)
    throw std::runtime_error(msg);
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
    for (auto [maj, min] : std::array<std::pair<int, int>, 2>{{{4, 6}, {3, 3}}}) {
      SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, maj);
      SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, min);
      win = SDL_CreateWindow("gpu_profiler_test", w, h,
                             SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
      if (win) {
        ctx = SDL_GL_CreateContext(win);
        if (ctx)
          break;
        SDL_DestroyWindow(win);
        win = nullptr;
      }
    }
    if (!ctx) {
      SDL_Quit();
      return false;
    }
    glewExperimental = GL_TRUE;
    auto err = glewInit();
    if (err != GLEW_OK && !glQueryCounter) {
      SDL_GL_DestroyContext(ctx);
      SDL_DestroyWindow(win);
      SDL_Quit();
      ctx = nullptr;
      win = nullptr;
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

GLuint compileShader(GLenum type, const char *src) {
  GLuint s = glCreateShader(type);
  glShaderSource(s, 1, &src, nullptr);
  glCompileShader(s);
  GLint ok = 0;
  glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
  if (!ok) {
    GLint len = 0;
    glGetShaderiv(s, GL_INFO_LOG_LENGTH, &len);
    std::string log(size_t(std::max(len, 1)), '\0');
    glGetShaderInfoLog(s, len, nullptr, log.data());
    glDeleteShader(s);
    throw std::runtime_error("Shader compile failed: " + log);
  }
  return s;
}

GLuint buildWorkloadProgram() {
  const char *vs = R"(#version 330 core
const vec2 p[3] = vec2[](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
void main() { gl_Position = vec4(p[gl_VertexID], 0.0, 1.0); }
)";
  const char *fs = R"(#version 330 core
uniform int uIters;
out vec4 fragColor;
void main() {
  vec2 v = gl_FragCoord.xy * 0.01;
  float acc = 0.0;
  for (int i = 0; i < uIters; ++i) {
    acc += sin(v.x + float(i) * 0.13) * cos(v.y - float(i) * 0.07);
  }
  fragColor = vec4(fract(acc), 0.25, 0.5, 1.0);
}
)";
  GLuint v = compileShader(GL_VERTEX_SHADER, vs);
  GLuint f = compileShader(GL_FRAGMENT_SHADER, fs);
  GLuint p = glCreateProgram();
  glAttachShader(p, v);
  glAttachShader(p, f);
  glLinkProgram(p);
  glDeleteShader(v);
  glDeleteShader(f);
  GLint ok = 0;
  glGetProgramiv(p, GL_LINK_STATUS, &ok);
  require(ok == GL_TRUE, "Workload program link failed");
  return p;
}

void testDisabledZeroOverhead() {
  gpu_prof::GpuProfiler prof;
  require(!prof.enabled(), "Profiler must default to disabled");
  require(!prof.active(), "Disabled profiler must not be active");

  auto t0 = std::chrono::steady_clock::now();
  constexpr int kIters = 10000;
  for (int i = 0; i < kIters; ++i) {
    prof.beginFrame();
    {
      gpu_prof::GpuProfiler::Scope s1(&prof, "shadow_maps");
      gpu_prof::GpuProfiler::Scope s2(&prof, "terrain_heightfield");
      gpu_prof::GpuProfiler::Scope s3(&prof, "foliage_ground_cover");
      gpu_prof::GpuProfiler::Scope s4(&prof, "post_bloom_tonemap");
    }
    prof.endFrame();
  }
  prof.pollCompleted();
  prof.finish();
  auto t1 = std::chrono::steady_clock::now();
  double elapsedMs =
      std::chrono::duration<double, std::milli>(t1 - t0).count();

  require(prof.queriesAllocated() == 0,
          "Disabled profiler must allocate zero GL queries");
  require(prof.inFlightCount() == 0,
          "Disabled profiler must have zero in-flight slots");
  require(prof.sampleCount() == 0,
          "Disabled profiler must collect zero samples");
  require(elapsedMs < 25.0,
          "Disabled profiler overhead exceeded 25ms for 10k frames: " +
              std::to_string(elapsedMs));
  require(glGetError() == GL_NO_ERROR,
          "GL error after disabled profiler test");
}

void testRingNonStallingAndInvariants() {
  constexpr int kW = 256, kH = 256;
  GLuint fbo = 0, tex = 0, vao = 0;
  glGenFramebuffers(1, &fbo);
  glGenTextures(1, &tex);
  glBindTexture(GL_TEXTURE_2D, tex);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, kW, kH, 0, GL_RGBA,
               GL_UNSIGNED_BYTE, nullptr);
  glBindFramebuffer(GL_FRAMEBUFFER, fbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                         tex, 0);
  require(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE,
          "Test FBO incomplete");
  glGenVertexArrays(1, &vao);
  GLuint prog = buildWorkloadProgram();
  GLint locIters = glGetUniformLocation(prog, "uIters");

  auto runPass = [&](int iters) {
    glUseProgram(prog);
    glUniform1i(locIters, iters);
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
  };

  glViewport(0, 0, kW, kH);

  // 1) Verify ring buffer never stalls inside endFrame() and supports strict
  // non-blocking mode with zero ring stalls.
  {
    gpu_prof::GpuProfiler nb(4);
    nb.setEnabled(true);
    nb.setNonBlocking(true);
    nb.beginFrame();
    {
      gpu_prof::GpuProfiler::Scope s(&nb, "shadow_maps");
      runPass(64);
    }
    nb.endFrame();
    require(nb.inFlightCount() == 1,
            "endFrame() must not synchronously drain the submitted slot");
    require(nb.invariants().ringStalls == 0,
            "Ring buffer must incur zero stalls on first submission");

    for (int f = 0; f < 10; ++f) {
      nb.beginFrame();
      {
        gpu_prof::GpuProfiler::Scope s(&nb, "shadow_maps");
        runPass(32);
      }
      nb.endFrame();
      glFlush();
    }
    require(nb.invariants().ringStalls == 0,
            "Strict non-blocking ring mode must have zero ring stalls");
    nb.finish();
    require(nb.inFlightCount() == 0, "finish() must drain all in-flight slots");
    require(nb.sampleCount() >= 1,
            "Non-blocking profiler must collect completed samples");
    require(nb.invariants().monotonicViolations == 0,
            "Non-blocking profiler reported monotonic violation");
    require(nb.invariants().passSumExceedsFrame == 0,
            "Non-blocking profiler pass sum exceeded frame total");
  }

  // 2) Verify full multi-pass capture, monotonic pass-sum invariants, and JSON
  // schema round-trip.
  {
    constexpr int kFrames = 24;
    gpu_prof::GpuProfiler prof(4);
    prof.setEnabled(true);

    for (int f = 0; f < kFrames; ++f) {
      prof.beginFrame();
      {
        gpu_prof::GpuProfiler::Scope s(&prof, "shadow_maps");
        glClearColor(0.1f, 0.2f, 0.3f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);
        runPass(32);
      }
      {
        gpu_prof::GpuProfiler::Scope s(&prof, "terrain_heightfield");
        runPass(64);
      }
      {
        gpu_prof::GpuProfiler::Scope s(&prof, "foliage_ground_cover");
        runPass(96);
      }
      {
        gpu_prof::GpuProfiler::Scope s(&prof, "post_bloom_tonemap");
        runPass(48);
      }
      prof.endFrame();
      glFlush();
    }
    prof.finish();

    require(prof.sampleCount() == size_t(kFrames),
            "Expected all 24 frames collected");
    require(prof.invariants().monotonicViolations == 0,
            "Expected zero monotonic timestamp violations");
    require(prof.invariants().passSumExceedsFrame == 0,
            "Expected pass sum <= frame total on every frame");

    for (const auto &s : prof.samples()) {
      require(s.frameMs >= 0.0, "Negative frame GPU time");
      require(s.passSumNs <= s.frameNs,
              "Per-frame pass sum exceeded frame total in nanoseconds");
      require(s.passSumMs <= s.frameMs + 1e-6,
              "Per-frame pass sum exceeded frame total in ms");
      require(s.passes.size() == 4, "Expected 4 passes per frame");
      for (const auto &p : s.passes)
        require(p.second >= 0.0, "Negative pass duration: " + p.first);
      // CPU clocks: one sample per pass, and the pass scopes nest inside the
      // frame, so their sum cannot exceed the frame's CPU time.
      require(s.passCpuMs.size() == s.passes.size(),
              "CPU pass samples must parallel GPU pass samples");
      double cpuSum = 0.0;
      for (double c : s.passCpuMs) {
        require(c >= 0.0, "Negative CPU pass duration");
        cpuSum += c;
      }
      require(cpuSum <= s.cpuFrameMs + 1e-6,
              "CPU pass sum exceeded CPU frame time");
      // Only the first frame has no predecessor to measure the interval from.
      require((s.wallMs < 0.0) == (s.frameIndex == 0),
              "Wall interval must be missing on the first frame only");
    }

    auto report = prof.buildReport("gpu-profiler-unit", kW, kH, kFrames);
    require(report.schemaVersion == 1, "Unexpected schema version");
    require(!report.renderer.empty(), "Missing GPU renderer metadata");
    require(report.frameMs.samples == kFrames, "Unexpected frame sample count");
    require(report.frameMs.minMs <= report.frameMs.p50Ms &&
                report.frameMs.p50Ms <= report.frameMs.p95Ms &&
                report.frameMs.p95Ms <= report.frameMs.p99Ms &&
                report.frameMs.p99Ms <= report.frameMs.maxMs,
            "Frame percentile ordering invariant violated");
    require(report.passSumMeanMs <= report.frameMs.meanMs + 1e-6,
            "Mean pass sum exceeds mean frame time");
    require(report.passes.size() == 4, "Expected 4 pass reports");
    require(report.cpuFrameMs.samples == kFrames,
            "Unexpected CPU frame sample count");
    require(report.wallFrameMs.samples == kFrames - 1,
            "Wall interval must skip the first frame");
    require(report.cpuFrameMs.minMs > 0.0, "CPU frame time must be positive");
    double shareSum = 0.0;
    for (const auto &p : report.passes) {
      require(p.dist.samples == kFrames, "Pass sample count mismatch");
      require(p.cpu.samples == kFrames, "CPU pass sample count mismatch");
      require(p.cpu.minMs <= p.cpu.p50Ms && p.cpu.p50Ms <= p.cpu.maxMs,
              "CPU pass percentile ordering violated for " + p.name);
      require(p.dist.minMs <= p.dist.p50Ms && p.dist.p50Ms <= p.dist.p95Ms &&
                  p.dist.p95Ms <= p.dist.p99Ms && p.dist.p99Ms <= p.dist.maxMs,
              "Pass percentile ordering invariant violated for " + p.name);
      shareSum += p.sharePct;
    }
    require(shareSum <= 100.05,
            "Sum of pass share_pct exceeded 100%: " + std::to_string(shareSum));

    test_temp::ScopedDir scratch("outcrop-gpu-profiler-test");
    auto jsonPath = scratch / "profile.json";
    std::string err;
    require(gpu_prof::GpuProfiler::writeJson(jsonPath, report, &err),
            "writeJson failed: " + err);

    // The per-frame trace has one row per frame and a GPU and a CPU column
    // for each of the four passes.
    auto tracePath = scratch / "trace.csv";
    require(gpu_prof::GpuProfiler::writeTrace(tracePath, prof.samples(), &err),
            "writeTrace failed: " + err);
    {
      std::ifstream trace(tracePath);
      std::string line;
      int rows = -1;
      size_t columns = 0;
      while (std::getline(trace, line)) {
        size_t commas = size_t(std::count(line.begin(), line.end(), ','));
        if (rows < 0) {
          require(line.rfind("frame,gpu_ms,cpu_ms,wall_ms,", 0) == 0,
                  "Trace header is missing the frame columns");
          columns = commas;
        }
        require(commas == columns, "Trace row width differs from its header");
        ++rows;
      }
      require(columns == 3 + 2 * report.passes.size(),
              "Trace must hold a GPU and a CPU column per pass");
      require(rows == kFrames, "Trace must hold one row per frame");
    }

    std::unique_ptr<json_object, decltype(&json_object_put)> parsed(
        json_object_from_file(jsonPath.string().c_str()), json_object_put);
    require(parsed != nullptr, "Failed to parse written GPU profile JSON");

    auto getObj = [](json_object *parent, const char *key,
                     json_type expected) -> json_object * {
      json_object *val = nullptr;
      require(json_object_object_get_ex(parent, key, &val) && val != nullptr,
              std::string("Missing JSON key: ") + key);
      require(json_object_is_type(val, expected),
              std::string("Wrong JSON type for key: ") + key);
      return val;
    };

    require(json_object_get_int(
                getObj(parsed.get(), "schema_version", json_type_int)) == 1,
            "JSON schema_version != 1");
    auto *hw = getObj(parsed.get(), "hardware", json_type_object);
    require(std::string(json_object_get_string(
                            getObj(hw, "renderer", json_type_string)))
                .size() > 0,
            "JSON hardware.renderer empty");
    auto *settings = getObj(parsed.get(), "settings", json_type_object);
    require(std::string(json_object_get_string(
                getObj(settings, "preset", json_type_string))) ==
                "gpu-profiler-unit",
            "JSON settings.preset mismatch");
    require(json_object_get_int(getObj(settings, "width", json_type_int)) == kW,
            "JSON settings.width mismatch");
    require(json_object_get_int(getObj(settings, "height", json_type_int)) == kH,
            "JSON settings.height mismatch");
    require(json_object_get_int(getObj(settings, "frames", json_type_int)) ==
                kFrames,
            "JSON settings.frames mismatch");

    auto *frameMs = getObj(parsed.get(), "frame_ms", json_type_object);
    double jP50 = json_object_get_double(
        getObj(frameMs, "p50", json_type_double));
    double jP95 = json_object_get_double(
        getObj(frameMs, "p95", json_type_double));
    double jP99 = json_object_get_double(
        getObj(frameMs, "p99", json_type_double));
    double jMax = json_object_get_double(
        getObj(frameMs, "max", json_type_double));
    double jMean = json_object_get_double(
        getObj(frameMs, "mean", json_type_double));
    require(jP50 <= jP95 && jP95 <= jP99 && jP99 <= jMax,
            "JSON frame_ms percentiles not monotonic");

    auto *cpuFrame = getObj(parsed.get(), "cpu_frame_ms", json_type_object);
    require(json_object_get_int(getObj(cpuFrame, "samples", json_type_int)) ==
                kFrames,
            "JSON cpu_frame_ms sample count mismatch");
    auto *wallFrame = getObj(parsed.get(), "wall_frame_ms", json_type_object);
    require(json_object_get_int(getObj(wallFrame, "samples", json_type_int)) ==
                kFrames - 1,
            "JSON wall_frame_ms sample count mismatch");

    auto *passSum = getObj(parsed.get(), "pass_sum_ms", json_type_object);
    double jSumMean =
        json_object_get_double(getObj(passSum, "mean", json_type_double));
    require(jSumMean <= jMean + 1e-6,
            "JSON pass_sum_ms.mean exceeded frame_ms.mean");

    auto *inv = getObj(parsed.get(), "invariants", json_type_object);
    require(json_object_get_int64(getObj(inv, "monotonic_violations",
                                         json_type_int)) == 0,
            "JSON monotonic_violations != 0");
    require(json_object_get_int64(getObj(inv, "pass_sum_exceeds_frame",
                                         json_type_int)) == 0,
            "JSON pass_sum_exceeds_frame != 0");

    auto *passes = getObj(parsed.get(), "passes", json_type_array);
    require(json_object_array_length(passes) == 4,
            "JSON passes array length != 4");
    const std::array<const char *, 4> expectedNames{
        "shadow_maps", "terrain_heightfield", "foliage_ground_cover",
        "post_bloom_tonemap"};
    for (size_t i = 0; i < 4; ++i) {
      json_object *po = json_object_array_get_idx(passes, i);
      require(po != nullptr && json_object_is_type(po, json_type_object),
              "JSON pass entry is not object");
      std::string name =
          json_object_get_string(getObj(po, "name", json_type_string));
      require(name == expectedNames[i], "JSON pass name mismatch: " + name);
      require(json_object_get_int(getObj(po, "samples", json_type_int)) ==
                  kFrames,
              "JSON pass sample count mismatch");
      require(json_object_get_double(
                  getObj(po, "cpu_p50_ms", json_type_double)) >= 0.0,
              "JSON pass cpu_p50_ms negative");
    }
  }

  glDeleteProgram(prog);
  glDeleteVertexArrays(1, &vao);
  glDeleteTextures(1, &tex);
  glDeleteFramebuffers(1, &fbo);
  require(glGetError() == GL_NO_ERROR,
          "GL error after ring profiler invariant test");
}

} // namespace

int main() {
  try {
    GlContext gl;
    if (!gl.open(256, 256)) {
      std::cout << "gpu_profiler_test: OpenGL context unavailable, skipping\n";
      return 77;
    }
    testDisabledZeroOverhead();
    testRingNonStallingAndInvariants();
    std::cout << "gpu_profiler_test: PASS (zero-overhead disabled, non-stalling "
                 "ring, monotonic pass-sum, JSON schema)\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "gpu_profiler_test FAIL: " << e.what() << "\n";
    return 1;
  }
}
