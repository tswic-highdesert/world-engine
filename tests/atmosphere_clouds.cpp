// Verify aperiodic multi-layer cloud density variance (zero periodic grid
// autocorrelation spikes), golden-hour / dusk multi-scattering sky luminance &
// chroma smoothness, WorldSeed atmosphere responsiveness, strict shader logs,
// and GL 0x0 using the production atmosphere and weather shaders.
#define main outcrop_main
#include "main.cpp"
#undef main

#include <array>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace planet;

void require(bool cond, const std::string &msg) {
  if (!cond)
    throw std::runtime_error(msg);
}

void checkGl(const char *where) {
  GLenum err = glGetError();
  require(err == GL_NO_ERROR,
          std::string("GL error at ") + where + ": " + std::to_string(err));
}

struct GlContext {
  SDL_Window *win = nullptr;
  SDL_GLContext ctx = nullptr;

  bool open() {
    if (!SDL_Init(SDL_INIT_VIDEO))
      return false;
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK,
                        SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS,
                        SDL_GL_CONTEXT_FORWARD_COMPATIBLE_FLAG);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 6);
    win = SDL_CreateWindow("atmosphere_clouds_test", 128, 128,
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
    auto err = glewInit();
    if (err != GLEW_OK && !glDispatchCompute) {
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

GLuint makeRepeatingNoise3D(GLenum format, int size, int levels) {
  GLuint tex =
      Atmosphere::texture(GL_TEXTURE_3D, format, size, size, size, levels);
  for (auto axis : {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_TEXTURE_WRAP_R})
    glTextureParameteri(tex, axis, GL_REPEAT);
  return tex;
}

struct FieldStats {
  double mean = 0;
  double stddev = 0;
  double maxFarAutocorr = 0;
  int peakDx = 0, peakDy = 0;
};

FieldStats analyzeAperiodicity(const std::vector<float> &field, int N,
                               int minLagCells) {
  double sum = 0.0;
  for (float v : field) {
    require(std::isfinite(v), "Non-finite cloud density sample");
    sum += v;
  }
  double mean = sum / double(field.size());
  double var = 0.0;
  std::vector<double> centered(field.size());
  for (size_t i = 0; i < field.size(); ++i) {
    double d = double(field[i]) - mean;
    centered[i] = d;
    var += d * d;
  }
  double stddev = std::sqrt(var / double(field.size()));
  require(stddev > 1e-4, "Degenerate zero-variance cloud field");

  double maxCorr = 0.0;
  int bestDx = 0, bestDy = 0;
  const int maxLag = N / 2;
  const int step = 2;
  for (int dy = -maxLag; dy <= maxLag; dy += step) {
    for (int dx = 0; dx <= maxLag; dx += step) {
      if (dx == 0 && dy < 0)
        continue;
      if (dx * dx + dy * dy < minLagCells * minLagCells)
        continue;
      int x0 = std::max(0, -dx), x1 = std::min(N, N - dx);
      int y0 = std::max(0, -dy), y1 = std::min(N, N - dy);
      double acc = 0.0, eA = 0.0, eB = 0.0;
      for (int y = y0; y < y1; y += 2) {
        const int rowA = y * N;
        const int rowB = (y + dy) * N;
        for (int x = x0; x < x1; x += 2) {
          double a = centered[size_t(rowA + x)];
          double b = centered[size_t(rowB + x + dx)];
          acc += a * b;
          eA += a * a;
          eB += b * b;
        }
      }
      double denom = std::sqrt(eA * eB);
      double corr = denom > 1e-12 ? std::abs(acc / denom) : 0.0;
      if (corr > maxCorr) {
        maxCorr = corr;
        bestDx = dx;
        bestDy = dy;
      }
    }
  }
  return {mean, stddev, maxCorr, bestDx, bestDy};
}

void verifyAperiodicCloudField() {
  Program basisShader(noiseBasisCompute);
  Program shapeShader(noiseShapeCompute);
  GLuint basis = makeRepeatingNoise3D(GL_RGBA8, 128, 1);
  GLuint shape = makeRepeatingNoise3D(GL_RGBA8, 128, 8);

  basisShader.use();
  glBindImageTexture(0, basis, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA8);
  Atmosphere::dispatch(32, 32, 32);

  shapeShader.use();
  glBindTextureUnit(4, basis);
  glBindImageTexture(0, shape, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA8);
  Atmosphere::dispatch(32, 32, 32);
  glGenerateTextureMipmap(shape);
  checkGl("cloud noise bake");

  const std::string probeSrc =
      std::string("#version 460 core\n") + airCommon + cloudSpace + R"GLSL(
layout(local_size_x = 8, local_size_y = 8) in;
layout(r32f, binding = 0) writeonly uniform image2D dst;
uniform float spanKm;
uniform float altKm;
uniform int mode;
void main() {
  ivec2 id = ivec2(gl_GlobalInvocationID.xy);
  ivec2 dim = imageSize(dst);
  vec2 uv = (vec2(id) + .5) / vec2(dim) - .5;
  vec3 p = vec3(uv.x * spanKm, uv.y * spanKm, R + altKm);
  vec3 q = coordinates(p, altKm);
  vec4 broad, bulk;
  cloudShape(q, 0., broad, bulk);
  float val = mode == 0
      ? (.45 * broad.r + .36 * bulk.r + .19 * bulk.g)
      : (.55 * bulk.r + .25 * bulk.g +
         .20 * textureLod(shapeNoise, transpose(parcelTurn) * q * .09371 +
                          .22 * (bulk.gba - .48) + .08 * (broad.gba - .48), .35).g);
  imageStore(dst, id, vec4(val, 0., 0., 1.));
}
)GLSL";
  Program probe(probeSrc.c_str());

  constexpr int N = 256;
  GLuint slice = Atmosphere::texture(GL_TEXTURE_2D, GL_R32F, N, N);
  glBindTextureUnit(4, shape);
  glBindImageTexture(0, slice, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
  probe.use();
  probe.set("flow", 1.f, 0.f);
  const GLfloat zeroStorms[16]{};
  glUniform4fv(probe.loc("storms[0]"), 4, zeroStorms);

  // 1) Planetary / flight scale: 512 km x 512 km (2 km/cell), spanning >4.5x
  // the broad base period (112 km) and >15x the bulk base period (33.7 km).
  probe.set("mode", 0);
  probe.set("spanKm", 512.f);
  probe.set("altKm", 2.8f);
  Atmosphere::dispatch(N / 8, N / 8);
  glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
  std::vector<float> macroField(N * N);
  glGetTextureImage(slice, 0, GL_RED, GL_FLOAT,
                    GLsizei(macroField.size() * sizeof(float)),
                    macroField.data());
  checkGl("macro cloud probe");

  FieldStats macro = analyzeAperiodicity(macroField, N, 22);
  std::cout << "Cloud macro (512km): mean=" << macro.mean
            << " stddev=" << macro.stddev
            << " maxFarAutocorr=" << macro.maxFarAutocorr << " at lag=("
            << macro.peakDx * 2 << "km," << macro.peakDy * 2 << "km)\n";
  require(macro.stddev > 0.045,
          "Cloud density variance too low at planetary scale");
  require(macro.maxFarAutocorr < 0.25,
          "Detected periodic cloud autocorrelation spike at planetary scale");

  // 2) Mesoscale puff & fragment detail: 128 km x 128 km (0.5 km/cell),
  // spanning 3.8x the bulk period (33.7 km) and 12x the fragment period (10.7 km).
  probe.set("mode", 1);
  probe.set("spanKm", 128.f);
  probe.set("altKm", 2.4f);
  Atmosphere::dispatch(N / 8, N / 8);
  glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
  std::vector<float> localField(N * N);
  glGetTextureImage(slice, 0, GL_RED, GL_FLOAT,
                    GLsizei(localField.size() * sizeof(float)),
                    localField.data());
  checkGl("local cloud probe");

  // Minimum lag 18 cells = 9 km (past single cumulus puff width, covering
  // 10.7 km, 21.4 km, 33.7 km, 42.8 km, 64 km potential lattice periods).
  FieldStats local = analyzeAperiodicity(localField, N, 18);
  std::cout << "Cloud mesoscale (128km): mean=" << local.mean
            << " stddev=" << local.stddev
            << " maxFarAutocorr=" << local.maxFarAutocorr << " at lag=("
            << local.peakDx * 0.5 << "km," << local.peakDy * 0.5 << "km)\n";
  require(local.stddev > 0.04,
          "Cloud density variance too low at mesoscale");
  require(local.maxFarAutocorr < 0.25,
          "Detected periodic cloud autocorrelation spike at mesoscale");

  // 3) Compile all production weather/cloud/resolve shaders under strict logs.
  {
    Program volDry(weatherQuad, weatherVolumeSource(false).c_str());
    Program volHumid(weatherQuad, weatherVolumeSource(true).c_str());
    Program hist(weatherQuad, weatherHistory.c_str());
    Program res(weatherQuad, weatherResolve.c_str());
    Program map(weatherMapCompute.c_str());
    checkGl("production weather shaders compile");
  }

  glDeleteTextures(1, &slice);
  glDeleteTextures(1, &shape);
  glDeleteTextures(1, &basis);
  checkGl("cloud probe cleanup");
}

struct SkyMetrics {
  V3 horizonSun{};
  V3 zenith{};
  float maxLogLumJump = 0.f;
  float maxChromaJump = 0.f;
};

SkyMetrics measureSky(Atmosphere &atm, float mu) {
  const float r = world.radiusKm + 0.2f;
  const V3 eye{0.f, 0.f, r * 1000.f};
  const float sinTheta = std::sqrt(std::max(0.f, 1.f - mu * mu));
  const V3 sun{sinTheta, 0.f, mu};
  atm.updateSky(eye, sun, 0.f, false);
  glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
  checkGl("updateSky");

  constexpr int W = 256, H = 128;
  std::vector<float> pixels(W * H * 4);
  glGetTextureImage(atm.skyView(), 0, GL_RGBA, GL_FLOAT,
                    GLsizei(pixels.size() * sizeof(float)), pixels.data());
  checkGl("read skyView");

  auto tap = [&](int x, int y) -> V3 {
    const size_t idx = size_t((y * W + x) * 4);
    V3 c{pixels[idx], pixels[idx + 1], pixels[idx + 2]};
    require(std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z),
            "Non-finite sky radiance");
    require(c.x >= 0.f && c.y >= 0.f && c.z >= 0.f, "Negative sky radiance");
    return c;
  };
  auto lum = [](V3 c) { return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z; };
  auto warmBias = [](V3 c) {
    return (c.x - c.z) / std::max(c.x + c.y + c.z, 1e-4f);
  };

  V3 horiz{};
  for (int y = 66; y <= 72; ++y)
    for (int x = 0; x <= 8; ++x)
      horiz = horiz + tap(x, y);
  horiz = horiz * (1.f / 63.f);

  V3 zen{};
  for (int y = 120; y <= 126; ++y)
    for (int x = 0; x < W; x += 8)
      zen = zen + tap(x, y);
  zen = zen * (1.f / (7.f * 32.f));

  float maxLogJump = 0.f, maxChromaJump = 0.f;
  for (int x : {0, 32, 96, 160, 224}) {
    for (int y = 66; y < 126; ++y) {
      V3 a = tap(x, y), b = tap(x, y + 1);
      float dl = std::abs(std::log(lum(b) + 1e-3f) - std::log(lum(a) + 1e-3f));
      float dc = std::abs(warmBias(b) - warmBias(a));
      maxLogJump = std::max(maxLogJump, dl);
      maxChromaJump = std::max(maxChromaJump, dc);
    }
  }
  return {horiz, zen, maxLogJump, maxChromaJump};
}

void verifyGoldenHourAndDusk(Atmosphere &atm) {
  auto gh = measureSky(atm, 0.08f);
  std::cout << "Golden-hour (mu=0.08): horizon=(" << gh.horizonSun.x << ","
            << gh.horizonSun.y << "," << gh.horizonSun.z << ") zenith=("
            << gh.zenith.x << "," << gh.zenith.y << "," << gh.zenith.z
            << ") maxLogJump=" << gh.maxLogLumJump
            << " maxChromaJump=" << gh.maxChromaJump << "\n";
  require(gh.horizonSun.x > gh.horizonSun.z * 1.25f,
          "Golden-hour horizon lacks warm amber-peach warmth (R <= 1.25*B)");
  require(gh.zenith.z > gh.zenith.x * 1.45f,
          "Golden-hour zenith lacks deep cobalt blue (B <= 1.45*R)");
  require(gh.maxLogLumJump < 0.35f,
          "Golden-hour luminance transition has harsh banding/discontinuity");
  require(gh.maxChromaJump < 0.14f,
          "Golden-hour chroma transition has harsh banding/discontinuity");

  auto dusk = measureSky(atm, 0.015f);
  std::cout << "Dusk (mu=0.015): horizon=(" << dusk.horizonSun.x << ","
            << dusk.horizonSun.y << "," << dusk.horizonSun.z << ") zenith=("
            << dusk.zenith.x << "," << dusk.zenith.y << "," << dusk.zenith.z
            << ") maxLogJump=" << dusk.maxLogLumJump
            << " maxChromaJump=" << dusk.maxChromaJump << "\n";
  require(dusk.horizonSun.x > dusk.horizonSun.z * 1.45f,
          "Dusk horizon lacks warm amber-peach band");
  require(dusk.zenith.z > dusk.zenith.x * 1.70f,
          "Dusk zenith lacks deep cobalt blue");
  require(dusk.maxLogLumJump < 0.45f && dusk.maxChromaJump < 0.16f,
          "Dusk sky gradient not smooth");
}
} // namespace

int main(int argc, char **argv) {
  try {
    setenv("OUTCROP_STRICT_SHADER_LOG", "1", 1);
    std::string preset;
    bool probeOnly = false;
    for (int i = 1; i < argc; ++i) {
      if (std::string(argv[i]) == "--preset" && i + 1 < argc) {
        preset = argv[++i];
        probeOnly = true;
      }
    }
    if (!preset.empty())
      SelectedWorld::lock(presetWorld(preset));

    GlContext gl;
    if (!gl.open()) {
      std::cout << "Skipping atmosphere_clouds_test (no OpenGL 4.6 context)\n";
      return 77;
    }

    Atmosphere atm;
    checkGl("Atmosphere init");

    if (probeOnly) {
      auto midday = measureSky(atm, 0.65f);
      auto tau = AirColumn::sunlightDepth(0.2f, 0.25f);
      std::cout << midday.zenith.x << ' ' << midday.zenith.y << ' '
                << midday.zenith.z << ' ' << midday.horizonSun.x << ' '
                << midday.horizonSun.y << ' ' << midday.horizonSun.z << ' '
                << tau.x << ' ' << tau.y << ' ' << tau.z << '\n';
      checkGl("probeOnly");
      return 0;
    }

    verifyAperiodicCloudField();
    verifyGoldenHourAndDusk(atm);

    auto queryPreset = [&](const std::string &name) {
      std::string cmd = std::string("\"") + argv[0] + "\" --preset " + name;
      FILE *pipe = popen(cmd.c_str(), "r");
      require(pipe != nullptr, "Failed to spawn preset probe");
      char buf[512]{};
      std::string out;
      while (fgets(buf, sizeof(buf), pipe))
        out += buf;
      int rc = pclose(pipe);
      require(rc == 0, "Preset probe failed for " + name);
      std::istringstream iss(out);
      std::array<float, 9> vals{};
      for (float &v : vals)
        require(bool(iss >> v), "Malformed preset probe output: " + out);
      return vals;
    };

    auto canonical = queryPreset("canonical");
    auto arid = queryPreset("arid-super-earth");
    auto moon = queryPreset("misty-jungle-moon");

    float canRB = canonical[0] / std::max(canonical[2], 1e-5f);
    float aridRB = arid[0] / std::max(arid[2], 1e-5f);
    float moonGR = moon[1] / std::max(moon[0], 1e-5f);
    float canGR = canonical[1] / std::max(canonical[0], 1e-5f);
    std::cout << "WorldSeed sky response: canonical R/B=" << canRB
              << " arid R/B=" << aridRB << " canonical G/R=" << canGR
              << " moon G/R=" << moonGR << "\n";
    require(aridRB > canRB * 2.5f,
            "arid-super-earth WorldSeed rayleighTint did not redden sky");
    require(arid[6] > canonical[6] * 1.8f,
            "arid-super-earth WorldSeed atmosphereDensity did not increase tau");
    require(moonGR > canGR * 1.5f,
            "misty-jungle-moon WorldSeed rayleighTint did not shift sky green/cyan");
    require(moon[7] > canonical[7] * 1.4f,
            "misty-jungle-moon WorldSeed scaleHeight/density did not scale tau");

    checkGl("final");
    std::cout << "atmosphere_clouds_test PASSED (GL 0x0)\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "atmosphere_clouds_test FAILED: " << e.what() << "\n";
    return 1;
  }
}
