// Screen-space reflections through the production screen-lighting chain:
// a glossy floor in front of a bright rough wall, traced, blurred and
// composited by the same Lighting object the planet viewer uses.
#define main outcrop_main
#include "main.cpp"
#undef main

#include <cmath>
#include <vector>

namespace {
using namespace planet;

void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}

void formulaChecks() {
  using namespace screen_light;
  require(ssrLod(0.f) == 0.f, "Mirror roughness must sample mip 0");
  require(std::abs(ssrLod(ssrMaxRoughness()) - ssrTopLevel()) < 1e-6f,
          "Roughness cutoff must reach the top blur mip");
  require(ssrTopLevel() == float(ssrRadianceLevels - 1),
          "Blur mip count disagrees with the roughness mapping");
  float lod = -1.f, fade = 2.f;
  for (int i = 0; i <= 256; ++i) {
    float r = float(i) / 256.f;
    float l = ssrLod(r), f = ssrRoughnessFade(r);
    require(l >= lod, "Roughness-to-mip mapping is not monotonic");
    require(f <= fade, "Roughness fade is not monotonic");
    require(l >= 0.f && l <= ssrTopLevel(), "Roughness mip out of range");
    require(f >= 0.f && f <= 1.f, "Roughness fade out of range");
    lod = l;
    fade = f;
  }
  require(ssrRoughnessFade(ssrMaxRoughness()) == 0.f,
          "Coverage must vanish at the roughness cutoff");
  require(ssrRoughnessFade(.3f) == 1.f, "Glossy surfaces lose coverage");
  std::cout << "SSR mips: roughness .1 -> " << ssrLod(.1f) << ", .3 -> "
            << ssrLod(.3f) << ", .5 -> " << ssrLod(.5f) << '\n';
}

int activeSamplers(GLuint program) {
  GLint uniforms = 0;
  glGetProgramiv(program, GL_ACTIVE_UNIFORMS, &uniforms);
  int samplers = 0;
  for (GLint i = 0; i < uniforms; ++i) {
    char name[256];
    GLint size = 0;
    GLenum type = 0;
    glGetActiveUniform(program, GLuint(i), sizeof(name), nullptr, &size, &type,
                       name);
    switch (type) {
    case GL_SAMPLER_2D:
    case GL_SAMPLER_3D:
    case GL_SAMPLER_CUBE:
    case GL_SAMPLER_2D_ARRAY:
    case GL_SAMPLER_2D_SHADOW:
    case GL_SAMPLER_2D_ARRAY_SHADOW:
    case GL_INT_SAMPLER_2D:
    case GL_UNSIGNED_INT_SAMPLER_2D:
      samplers += size;
      break;
    default:
      break;
    }
  }
  return samplers;
}

void samplerBudget() {
  using namespace screen_light;
  auto build = [](const char *name, const std::string &body) {
    return buildProgram(name, std::string(common) + gbuffer::octGLSL + body);
  };
  GLint limit = 0;
  glGetIntegerv(GL_MAX_COMPUTE_TEXTURE_IMAGE_UNITS, &limit);
  struct Stage {
    const char *name;
    std::string body;
  } stages[]{{"ssr-depth.comp", ssrDepthPass},
             {"ssr-trace.comp", ssrFormulas + ssrTracePass},
             {"ssr-blur.comp", ssrBlurPass},
             {"ssr-composite.comp", compositePass}};
  for (auto &stage : stages) {
    auto program = build(stage.name, stage.body);
    int count = activeSamplers(program->id);
    std::cout << stage.name << " active samplers " << count << '\n';
    require(count <= 32 && count <= limit,
            "SSR stage exceeds the 32-sampler budget");
  }
}

std::array<float, 2> octahedral(V3 n) {
  float s = std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
  float x = n.x / s, y = n.y / s;
  if (n.z < 0) {
    float fx = (1 - std::abs(y)) * (x >= 0 ? 1.f : -1.f);
    float fy = (1 - std::abs(x)) * (y >= 0 ? 1.f : -1.f);
    return {fx, fy};
  }
  return {x, y};
}

void floorReflectsWall() {
  constexpr int w = 128, h = 72;
  RenderFrame frame;
  frame.aspect = float(w) / float(h);
  frame.sun = unit(V3{.3f, .8f, -.5f});
  const float tanY = std::tan(frame.fov * .5f), tanX = tanY * frame.aspect;
  const float floorY = -1.f, wallZ = 8.f;
  const V3 wallLight{2.f, .2f, .2f}, floorLight{.1f, .1f, .1f};
  std::vector<float> depth(w * h), color(4 * w * h), normal(2 * w * h);
  std::vector<unsigned char> albedo(4 * w * h);
  std::vector<bool> floorPixel(w * h);
  auto floorNormal = octahedral({0, 1, 0}), wallNormal = octahedral({0, 0, -1});
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      int i = y * w + x;
      float dy = (2.f * (y + .5f) / h - 1.f) * tanY;
      float z = dy < 0 ? std::min(wallZ, floorY / dy) : wallZ;
      bool onFloor = z < wallZ;
      floorPixel[i] = onFloor;
      depth[i] = frame.nearZ / z;
      V3 light = onFloor ? floorLight : wallLight;
      color[4 * i + 0] = light.x;
      color[4 * i + 1] = light.y;
      color[4 * i + 2] = light.z;
      color[4 * i + 3] = 1.f;
      albedo[4 * i + 0] = albedo[4 * i + 1] = albedo[4 * i + 2] = 90;
      // Glossy wet floor, matte wall.
      albedo[4 * i + 3] = onFloor ? 13 : 255;
      auto n = onFloor ? floorNormal : wallNormal;
      normal[2 * i + 0] = n[0];
      normal[2 * i + 1] = n[1];
    }
  (void)tanX;
  GLuint maps[5];
  glCreateTextures(GL_TEXTURE_2D, 5, maps);
  GLuint depthMap = maps[0], colorMap = maps[1], albedoMap = maps[2],
         normalMap = maps[3], noise = maps[4];
  glTextureStorage2D(depthMap, 1, GL_DEPTH_COMPONENT32F, w, h);
  glTextureSubImage2D(depthMap, 0, 0, 0, w, h, GL_DEPTH_COMPONENT, GL_FLOAT,
                      depth.data());
  glTextureStorage2D(colorMap, 1, GL_RGBA16F, w, h);
  glTextureSubImage2D(colorMap, 0, 0, 0, w, h, GL_RGBA, GL_FLOAT,
                      color.data());
  glTextureStorage2D(albedoMap, 1, gbuffer::albedoFormat, w, h);
  glTextureSubImage2D(albedoMap, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE,
                      albedo.data());
  glTextureStorage2D(normalMap, 1, gbuffer::normalFormat, w, h);
  glTextureSubImage2D(normalMap, 0, 0, 0, w, h, GL_RG, GL_FLOAT,
                      normal.data());
  std::vector<float> noiseTile(64 * 64, .5f);
  glTextureStorage2D(noise, 1, GL_R16F, 64, 64);
  glTextureSubImage2D(noise, 0, 0, 0, 64, 64, GL_RED, GL_FLOAT,
                      noiseTile.data());
  for (GLuint map : maps) {
    glTextureParameteri(map, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteri(map, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  }

  SkyIBL ibl;
  SkyProbeBindings sky;
  ibl.update(sky);
  screen_light::SpecularProbe probe{ibl.brdfTexture(), ibl.probeTexture()};
  screen_light::Lighting<Program> lighting;
  lighting.apply(w, h, depthMap, colorMap, albedoMap, normalMap, noise, frame,
                 2.f, 2.f, sky, frame.right, frame.up, frame.forward,
                 frame.eyeD, frame.fov, frame.aspect, false, false, false,
                 false, 0, {}, true, probe);
  glFinish();
  require(glGetError() == GL_NO_ERROR, "SSR chain raised a GL error");

  // Every mip: finite, non-negative, coverage in [0, 1] and premultiplied.
  int halfW = (w + 1) / 2, halfH = (h + 1) / 2;
  std::vector<float> mip0;
  for (int level = 0; level < screen_light::ssrRadianceLevels; ++level) {
    int mw = std::max(1, halfW >> level), mh = std::max(1, halfH >> level);
    std::vector<float> texels(4 * mw * mh);
    glGetTextureImage(lighting.reflections(), level, GL_RGBA, GL_FLOAT,
                      GLsizei(texels.size() * sizeof(float)), texels.data());
    for (int i = 0; i < mw * mh; ++i) {
      const float *t = &texels[4 * i];
      for (int c = 0; c < 4; ++c)
        require(std::isfinite(t[c]), "SSR radiance holds NaN or Inf");
      require(t[3] >= 0.f && t[3] <= 1.f, "SSR coverage outside [0, 1]");
      for (int c = 0; c < 3; ++c)
        require(t[c] >= 0.f && t[c] <= 12.f * t[3] + 1e-3f,
                "SSR radiance is not premultiplied by coverage");
    }
    if (level == 0)
      mip0 = texels;
  }
  // The floor mirrors the red wall; the matte wall traces nothing.
  int floorSites = 0, covered = 0;
  float red = 0, green = 0, coverage = 0;
  for (int y = 0; y < halfH; ++y)
    for (int x = 0; x < halfW; ++x) {
      int sx = std::min(2 * x + 1, w - 1), sy = std::min(2 * y + 1, h - 1);
      const float *t = &mip0[4 * (y * halfW + x)];
      if (!floorPixel[sy * w + sx]) {
        require(t[3] == 0.f, "Rough wall received a reflection");
        continue;
      }
      ++floorSites;
      if (t[3] > .5f) {
        ++covered;
        red += t[0] / t[3];
        green += t[1] / t[3];
        coverage += t[3];
      }
    }
  require(floorSites > 0 && covered > floorSites / 3,
          "Too few floor sites found the wall");
  red /= float(covered);
  green /= float(covered);
  std::cout << "SSR floor sites " << floorSites << ", covered " << covered
            << ", mean coverage " << coverage / float(covered)
            << ", reflected rgb/a " << red << ' ' << green << '\n';
  require(std::abs(red - wallLight.x) < .25f &&
              std::abs(green - wallLight.y) < .1f,
          "Reflected radiance does not match the wall");

  // The composite adds the wall's light to the floor and leaves the wall.
  std::vector<float> lit(4 * w * h);
  glGetTextureImage(colorMap, 0, GL_RGBA, GL_FLOAT,
                    GLsizei(lit.size() * sizeof(float)), lit.data());
  int brighter = 0;
  for (int i = 0; i < w * h; ++i) {
    for (int c = 0; c < 4; ++c)
      require(std::isfinite(lit[4 * i + c]) && lit[4 * i + c] >= 0.f,
              "Composite produced NaN, Inf or negative radiance");
    if (!floorPixel[i]) {
      for (int c = 0; c < 3; ++c)
        require(std::abs(lit[4 * i + c] - color[4 * i + c]) < 1e-3f,
                "Composite changed a matte pixel");
      continue;
    }
    // A dielectric mirror term never exceeds the full reflected radiance.
    require(lit[4 * i] <= floorLight.x + wallLight.x + 1e-3f,
            "Composite gained energy");
    if (lit[4 * i] > color[4 * i] + 1e-3f)
      ++brighter;
  }
  require(brighter > floorSites / 2, "Composite did not reflect the wall");
  std::cout << "SSR composite brightened " << brighter << " floor pixels\n";
  glDeleteTextures(5, maps);
  require(glGetError() == GL_NO_ERROR, "SSR test GL error");
}
} // namespace

int main() {
  try {
    formulaChecks();
    Display display;
    Options options;
    options.width = options.height = 64;
    options.capture = "hidden";
    display.open(options);
    samplerBudget();
    floorReflectsWall();
    require(glGetError() == GL_NO_ERROR, "SSR test GL error");
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
