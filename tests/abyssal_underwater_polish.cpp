#define main outcrop_main
#include "main.cpp"
#undef main
#include <cmath>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace planet;

namespace {

void require(bool ok, const std::string &msg) {
  if (!ok)
    throw std::runtime_error("abyssal_underwater_polish: " + msg);
}

bool isSamplerType(GLenum t) {
  switch (t) {
  case GL_SAMPLER_1D:
  case GL_SAMPLER_2D:
  case GL_SAMPLER_3D:
  case GL_SAMPLER_CUBE:
  case GL_SAMPLER_1D_SHADOW:
  case GL_SAMPLER_2D_SHADOW:
  case GL_SAMPLER_1D_ARRAY:
  case GL_SAMPLER_2D_ARRAY:
  case GL_SAMPLER_1D_ARRAY_SHADOW:
  case GL_SAMPLER_2D_ARRAY_SHADOW:
  case GL_SAMPLER_2D_MULTISAMPLE:
  case GL_SAMPLER_2D_MULTISAMPLE_ARRAY:
  case GL_SAMPLER_CUBE_SHADOW:
  case GL_SAMPLER_BUFFER:
  case GL_SAMPLER_2D_RECT:
  case GL_SAMPLER_2D_RECT_SHADOW:
  case GL_INT_SAMPLER_1D:
  case GL_INT_SAMPLER_2D:
  case GL_INT_SAMPLER_3D:
  case GL_INT_SAMPLER_CUBE:
  case GL_INT_SAMPLER_1D_ARRAY:
  case GL_INT_SAMPLER_2D_ARRAY:
  case GL_UNSIGNED_INT_SAMPLER_1D:
  case GL_UNSIGNED_INT_SAMPLER_2D:
  case GL_UNSIGNED_INT_SAMPLER_3D:
  case GL_UNSIGNED_INT_SAMPLER_CUBE:
  case GL_UNSIGNED_INT_SAMPLER_1D_ARRAY:
  case GL_UNSIGNED_INT_SAMPLER_2D_ARRAY:
    return true;
  default:
    return false;
  }
}

void checkEmptyLog(const std::string &log, const std::string &label) {
  if (log.find_first_not_of(" \t\r\n\0") != std::string::npos)
    throw std::runtime_error("Non-empty shader log for " + label + ": " + log);
}

GLuint compileStrict(GLenum stage, const std::string &src,
                     const std::string &label) {
  std::string expanded = planet::worldShaderSource(src);
  GLuint s = glCreateShader(stage);
  const char *p = expanded.c_str();
  glShaderSource(s, 1, &p, nullptr);
  glCompileShader(s);
  GLint ok = 0, len = 0;
  glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
  glGetShaderiv(s, GL_INFO_LOG_LENGTH, &len);
  std::string log;
  if (len > 1) {
    log.resize(size_t(len));
    glGetShaderInfoLog(s, len, nullptr, log.data());
  }
  if (!ok) {
    glDeleteShader(s);
    throw std::runtime_error(label + " compile failed: " + log);
  }
  checkEmptyLog(log, label);
  return s;
}

int countActiveSamplers(GLuint prog) {
  GLint active = 0;
  glGetProgramiv(prog, GL_ACTIVE_UNIFORMS, &active);
  int samplers = 0;
  for (GLint i = 0; i < active; ++i) {
    GLint size = 0;
    GLenum type = 0;
    GLchar name[256]{};
    GLsizei nameLen = 0;
    glGetActiveUniform(prog, GLuint(i), sizeof(name), &nameLen, &size, &type,
                       name);
    if (isSamplerType(type))
      samplers += std::max(1, int(size));
  }
  return samplers;
}

int linkStrictProgram(const std::string &vsSrc, const std::string &fsSrc,
                      const std::string &label, int maxSamplers = 32) {
  GLuint vs = compileStrict(GL_VERTEX_SHADER, vsSrc, label + ".vert");
  GLuint fs = compileStrict(GL_FRAGMENT_SHADER, fsSrc, label + ".frag");
  GLuint p = glCreateProgram();
  glAttachShader(p, vs);
  glAttachShader(p, fs);
  glLinkProgram(p);
  glDeleteShader(vs);
  glDeleteShader(fs);
  GLint ok = 0, len = 0;
  glGetProgramiv(p, GL_LINK_STATUS, &ok);
  glGetProgramiv(p, GL_INFO_LOG_LENGTH, &len);
  std::string log;
  if (len > 1) {
    log.resize(size_t(len));
    glGetProgramInfoLog(p, len, nullptr, log.data());
  }
  if (!ok) {
    glDeleteProgram(p);
    throw std::runtime_error(label + " link failed: " + log);
  }
  checkEmptyLog(log, label + ".link");
  int samplers = countActiveSamplers(p);
  glDeleteProgram(p);
  require(samplers <= maxSamplers, label + " exceeded active sampler limit (" +
                                       std::to_string(samplers) + " > " +
                                       std::to_string(maxSamplers) + ")");
  return samplers;
}

int linkStrictCompute(const std::string &csSrc, const std::string &label,
                      int maxSamplers = 32) {
  GLuint cs = compileStrict(GL_COMPUTE_SHADER, csSrc, label + ".comp");
  GLuint p = glCreateProgram();
  glAttachShader(p, cs);
  glLinkProgram(p);
  glDeleteShader(cs);
  GLint ok = 0, len = 0;
  glGetProgramiv(p, GL_LINK_STATUS, &ok);
  glGetProgramiv(p, GL_INFO_LOG_LENGTH, &len);
  std::string log;
  if (len > 1) {
    log.resize(size_t(len));
    glGetProgramInfoLog(p, len, nullptr, log.data());
  }
  if (!ok) {
    glDeleteProgram(p);
    throw std::runtime_error(label + " link failed: " + log);
  }
  checkEmptyLog(log, label + ".link");
  int samplers = countActiveSamplers(p);
  glDeleteProgram(p);
  require(samplers <= maxSamplers, label + " exceeded active sampler limit (" +
                                       std::to_string(samplers) + " > " +
                                       std::to_string(maxSamplers) + ")");
  return samplers;
}

void testFlangePlacement(const fs::path &root) {
  using namespace planet::specimens;
  auto dir = root / "assets/abyssal-vents/cooked";
  auto chimney = pbr_asset::Package::load(dir / "black-smoker-chimney.pbrbin");
  auto pompeii = pbr_asset::Package::load(dir / "pompeii-sulfide-worm-colony.pbrbin");
  auto riftia = pbr_asset::Package::load(dir / "riftia-tube-worm-cluster.pbrbin");

  auto mounts = measureSmokerFlanges(chimney);
  require(mounts.size() >= 12, "expected >= 12 flange worm mounts on chimney");
  int pompeiiCount = 0, riftiaCount = 0;
  std::set<int> tiers;
  for (const auto &m : mounts) {
    tiers.insert(m.tier);
    if (m.species == Pompeii)
      ++pompeiiCount;
    else if (m.species == Riftia)
      ++riftiaCount;
    else
      require(false, "unexpected flange species");
    require(m.position.y >= 0.80 && m.position.y <= 7.0,
            "flange mount outside stepped chimney elevation range");
    require(std::abs(marine::magnitude(m.normal) - 1.0) < 1e-4 &&
                m.normal.y > 0.45,
            "flange mount normal not unit upward-facing");
    double nearest = 1e6;
    for (const auto &v : chimney.vertices)
      nearest = std::min(nearest, marine::magnitude(axis(v.pos) - m.position));
    require(nearest < 0.14,
            "flange mount detached from chimney LOD0 mesh (" +
                std::to_string(nearest) + " m)");
  }
  require(pompeiiCount >= 8 && riftiaCount >= 3,
          "expected both Pompeii and Riftia colonies on chimney flanges");
  require(tiers.size() >= 4, "expected colonies across >= 4 stepped chimney tiers");

  // Seat chimney on surveyed abyssal vent seabed and validate world flange poses.
  auto chart = survey(Vents);
  auto flatDeepBed = [](Axis) { return -260.0; };
  auto chimneyPose = pose(chart, {Smoker, 0.0, 10.0, 1.25, 0.35},
                          chimney.boundsLow, chimney.boundsHigh, 0.0,
                          flatDeepBed);
  double baseAlt = marine::magnitude(chimneyPose.foot) - radius;
  for (const auto &m : mounts) {
    const auto &pkg = m.species == Pompeii ? pompeii : riftia;
    auto fp = mountFlange(chimneyPose, m, pkg.boundsLow);
    require(std::abs(inner(wedge(fp.axes.x, fp.axes.y), fp.axes.z) - 1.0) < 1e-5,
            "flange mount basis not right-handed orthonormal");
    require(submerged(fp, pkg.boundsLow, pkg.boundsHigh),
            "flange mount not submerged");
    double mountAlt = marine::magnitude(fp.foot) - radius;
    require(mountAlt > baseAlt + 0.75,
            "flange mount seated on flat floor instead of stepped chimney flange");
    Axis worldFlangeNorm = normalized(chimneyPose.axes.apply(m.normal));
    require(inner(fp.axes.y, worldFlangeNorm) > 0.72,
            "flange mount ignores smoothed flange normal");
  }

  auto warmRims = measureSmokerWarmRims(chimneyPose);
  double prevAlt = baseAlt;
  for (const auto &rim : warmRims) {
    double rimAlt = marine::magnitude(rim.center) - radius;
    require(rimAlt > prevAlt && rimAlt < -120.0,
            "warm rim ring not rising cleanly up submerged chimney");
    require(rim.radius > 0.5f && rim.heat > 0.f && rim.heat <= 1.01f,
            "invalid warm rim parameters");
    prevAlt = rimAlt;
  }
}

void testVentShrimpSwarmKinematics() {
  using namespace planet::ocean;
  V3 rimUp{0.f, 1.f, 0.f};
  float rimRad = 1.35f;
  float rimHeat = 0.85f;
  for (uint32_t rim = 0; rim < 4; ++rim) {
    for (uint32_t idx = 0; idx < uint32_t(kShrimpPerRim); idx += 7) {
      auto a = evaluateVentShrimp(rim, idx, 12.34f, rimUp, rimRad, rimHeat);
      auto b = evaluateVentShrimp(rim, idx, 12.34f, rimUp, rimRad, rimHeat);
      require(a.offset.x == b.offset.x && a.offset.y == b.offset.y &&
                  a.offset.z == b.offset.z && a.dart == b.dart &&
                  a.forward.x == b.forward.x,
              "shrimp swarm evaluation not bit-deterministic");
      require(std::isfinite(dot(a.offset, a.offset)) &&
                  std::isfinite(dot(a.forward, a.forward)),
              "non-finite shrimp kinematics");
      float fwdLen = std::sqrt(dot(a.forward, a.forward));
      require(std::abs(fwdLen - 1.f) < 1e-3f, "non-unit shrimp heading");
      float r = std::hypot(a.offset.x, a.offset.z);
      require(r >= 0.25f && r <= rimRad * 1.95f + 1.2f,
              "shrimp drifted outside convective vortex envelope");
      require(std::abs(a.offset.y) < 1.65f,
              "shrimp drifted outside vertical thermal envelope");

      // Check convective motion & intermittent darting over time.
      auto c = evaluateVentShrimp(rim, idx, 13.84f, rimUp, rimRad, rimHeat);
      V3 delta = c.offset - a.offset;
      require(std::sqrt(dot(delta, delta)) > 0.08f,
              "shrimp stationary over 1.5 s window");
    }
  }
  // Confirm dart bursts actually trigger and settle over one burst cycle.
  float maxDart = 0.f, minDart = 1.f;
  for (int step = 0; step < 140; ++step) {
    auto s = evaluateVentShrimp(0, 17, float(step) * 0.05f, rimUp, rimRad, rimHeat);
    maxDart = std::max(maxDart, s.dart);
    minDart = std::min(minDart, s.dart);
  }
  require(maxDart > 0.65f && minDart < 0.02f,
          "shrimp darting envelope did not cycle cleanly");
}

void testStrictGLShadersAndSamplers() {
  if (!SDL_Init(SDL_INIT_VIDEO)) {
    std::cout << "Skipping GL verification (no video device): "
              << SDL_GetError() << "\n";
    return;
  }
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 6);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
  SDL_Window *win = SDL_CreateWindow("abyssal_underwater_polish_test", 64, 64,
                                     SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
  if (!win) {
    SDL_Quit();
    std::cout << "Skipping GL verification (window failed)\n";
    return;
  }
  SDL_GLContext ctx = SDL_GL_CreateContext(win);
  if (!ctx) {
    SDL_DestroyWindow(win);
    SDL_Quit();
    std::cout << "Skipping GL verification (context failed)\n";
    return;
  }
  glewExperimental = GL_TRUE;
  auto glewErr = glewInit();
  if (glewErr != GLEW_OK && !glCreateShader) {
    SDL_GL_DestroyContext(ctx);
    SDL_DestroyWindow(win);
    SDL_Quit();
    throw std::runtime_error("GLEW init failed");
  }
  while (glGetError() != GL_NO_ERROR) {}

  int shrimpSamplers = linkStrictProgram(
      planet::ocean::ventShrimpVertex, planet::ocean::ventShrimpFragment,
      "ventShrimp", 8);
  int particleSamplers = linkStrictProgram(
      planet::ocean::particlesVertex, planet::ocean::particlesFragment,
      "oceanParticles", 16);
  int volumeSamplers =
      linkStrictCompute(planet::ocean::volumeCompute, "oceanVolume", 32);
  auto injectDefines = [](const std::string &src, const std::string &defs) {
    size_t nl = src.find('\n');
    return nl == std::string::npos ? defs + src
                                   : src.substr(0, nl + 1) + defs + src.substr(nl + 1);
  };
  std::string rockDefs =
      "#define FORMS " + std::to_string(int(field::obstacleForms)) + "\n";
  int cliffSamplers = linkStrictProgram(
      injectDefines(planet::rockVertex, rockDefs),
      injectDefines(planet::rockFragment, rockDefs),
      "rockUnderwaterCaustics", 32);
  int propSamplers = linkStrictProgram(
      planet::propVertexSource, planet::propFragmentSource, "propUnderwater", 32);
  int seabedSamplers = linkStrictProgram(
      planet::globeVertex, planet::globeFragmentSource("#define GLOBE_SEABED_PASS\n"),
      "globeSeabed", 32);
  int resolveSamplers = linkStrictProgram(
      planet::weatherQuad, planet::weatherResolve, "weatherResolveUnderwater", 32);
  int foliageSamplers = linkStrictProgram(
      planet::flora::foliageVertex(false, false),
      planet::flora::foliageFragment(false, false),
      "foliageUnderwater", 32);
  GLuint depthVs = compileStrict(GL_VERTEX_SHADER, planet::globeDepthVertex,
                                 "globeDepth.vert");
  glDeleteShader(depthVs);

  // Instantiate live VentShrimpSwarm GPU mesh & program cleanly.
  {
    planet::ocean::VentShrimpSwarm swarm;
    require(swarm.programId() != 0, "VentShrimpSwarm program missing");
    int liveSamplers = countActiveSamplers(swarm.programId());
    require(liveSamplers <= 8 && liveSamplers <= 32,
            "VentShrimpSwarm active sampler count exceeded limit");
  }

  GLenum err = glGetError();
  SDL_GL_DestroyContext(ctx);
  SDL_DestroyWindow(win);
  SDL_Quit();
  require(err == GL_NO_ERROR,
          "OpenGL error during underwater polish shader verification: " +
              std::to_string(err));
  std::cout << "strict-GL verified (samplers: shrimp=" << shrimpSamplers
            << ", particles=" << particleSamplers
            << ", volume=" << volumeSamplers << ", cliffs=" << cliffSamplers
            << ", props=" << propSamplers << ", seabed=" << seabedSamplers
            << ", resolve=" << resolveSamplers << ", foliage=" << foliageSamplers
            << ", all <= 32, empty logs, GL 0x0)\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "missing source root argument");
    fs::path root = argv[1];
    testFlangePlacement(root);
    testVentShrimpSwarmKinematics();
    testStrictGLShadersAndSamplers();
    std::cout << "abyssal_underwater_polish_test PASSED\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
