#include "planet_geography.hpp"
#include "planet_lunar_lighting.hpp"
#include "planet_night_sky.hpp"
#include "planet_tide_view.hpp"
#include "world_seed_shader.hpp"
#include <GL/glew.h>
#include <SDL3/SDL.h>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void require(bool cond, const char *msg) {
  if (!cond)
    throw std::runtime_error(msg);
}

bool nearZero(V3 v, float eps = 1e-12f) {
  return std::abs(v.x) <= eps && std::abs(v.y) <= eps && std::abs(v.z) <= eps;
}

void testDaytimeZeroImpact() {
  using namespace planet;
  for (float sunElev : {0.06f, 0.08f, 0.15f, 0.35f, 0.72f, 1.0f}) {
    require(nightWeightFromSunElev(sunElev) == 0.f,
            "Daytime sunElevation >= 0.06 must yield exact nightWeight == 0");
    require(auroraWeight(sunElev, 1.0f) == 0.f,
            "Polar aurora must be strictly zero when sunlit");
    require(auroraWeight(sunElev, 0.70f) == 0.f,
            "High-latitude aurora must be strictly zero when sunlit");
  }
  require(nightWeightFromSunElev(-0.10f) == 1.f,
          "Astronomical night sunElevation <= -0.10 must yield nightWeight == 1");
  require(nightWeightFromSunElev(-0.45f) == 1.f,
          "Deep midnight must yield nightWeight == 1");
  float dusk = nightWeightFromSunElev(-0.02f);
  require(dusk > 0.25f && dusk < 0.75f,
          "Civil/nautical dusk transition must be smooth");

  // Full moon overhead during daytime must still produce zero scotopic boost & bounce.
  RenderFrame dayFrame;
  dayFrame.eye = {0, radius + 100.f, 0};
  dayFrame.eyeD = axis(dayFrame.eye);
  dayFrame.sun = unit({0.4f, 0.9f, 0.f});
  dayFrame.moonDirection = {0, 1, 0};
  dayFrame.moonIrradiance = 8e-6f;
  dayFrame.moon2Direction = unit({0.3f, 0.95f, 0.f});
  dayFrame.moon2Irradiance = 4e-6f;
  require(nearZero(scotopicMoonLight(dayFrame, dayFrame.moonDirection, dayFrame.moonIrradiance)),
          "Daytime scotopic moonlight must be zero");
  require(nearZero(nocturnalSkyBounce(dayFrame)),
          "Daytime nocturnal sky bounce must be zero");
}

void testAuroraLatitudeGating() {
  using namespace planet;
  constexpr float kDeg = float(pi / 180.0);
  // Equatorial & mid-latitude regions (<= 42 deg) must have zero aurora even at midnight.
  for (float deg : {0.f, 2.1f, 6.9f, 25.5f, 38.f, 41.9f, 42.0f}) {
    float s = std::sin(deg * kDeg);
    require(auroraLatitudeGate(s) == 0.f,
            "Aurora latitude gate must be 0 at or below 42 deg");
    require(auroraWeight(-0.35f, s) == 0.f,
            "Equatorial / mid-latitude auroraWeight must be 0 at midnight");
  }
  // Specific authored equatorial/low-lat regions must have zero aurora.
  require(auroraWeight(-0.35f, std::abs(jungleRegion().z)) == 0.f,
          "Jungle floor must have zero polar aurora");
  require(auroraWeight(-0.35f, std::abs(desertRegion().z)) == 0.f,
          "Desert must have zero polar aurora");

  // High-latitude regions (> 42 deg): Highlands, Northern Woodland, and poles.
  float highlandsLat = std::abs(mountainRegion().z); // ~43.67 deg
  float woodlandLat = 0.700f;                        // ~44.43 deg
  require(auroraWeight(-0.35f, highlandsLat) > 0.90f,
          "Highlands (43.7 deg) must have strong midnight aurora");
  require(auroraWeight(-0.35f, woodlandLat) >= 0.999f,
          "Northern Woodland (44.4 deg) must have full midnight aurora");
  require(auroraWeight(-0.35f, std::sin(65.f * kDeg)) == 1.f,
          "Sub-arctic 65 deg must have full midnight aurora");
  require(auroraWeight(-0.35f, -std::sin(72.f * kDeg)) == 1.f,
          "Southern polar hemisphere must also gate symmetrically");

  // High-latitude night bounce should carry an emerald aurora tint over equatorial bounce.
  RenderFrame eqFrame, hiFrame;
  eqFrame.eye = jungleRegion() * (radius + 50.f);
  eqFrame.sun = jungleRegion() * -1.f;
  hiFrame.eye = mountainRegion() * (radius + 1200.f);
  hiFrame.sun = mountainRegion() * -1.f;
  V3 eqBounce = nocturnalSkyBounce(eqFrame);
  V3 hiBounce = nocturnalSkyBounce(hiFrame);
  require(hiBounce.y > eqBounce.y + 0.015f,
          "High-latitude nocturnal sky bounce must include polar aurora emerald component");
}

void testLunarPhaseMoonlightScaling() {
  using namespace planet;
  RenderFrame nightFrame;
  nightFrame.eye = {0, radius + 20.f, 0};
  nightFrame.eyeD = axis(nightFrame.eye);
  nightFrame.sun = {0, -1, 0}; // Midnight
  nightFrame.moonDirection = {0, 1, 0};

  // Absent / new moon -> zero directional moonlight.
  require(nearZero(scotopicMoonLight(nightFrame, nightFrame.moonDirection, 0.f)),
          "New/absent moon must emit zero directional moonlight");

  // Monotonic scaling across thin crescent -> quarter -> gibbous -> full moon.
  V3 crescent = scotopicMoonLight(nightFrame, nightFrame.moonDirection, 4e-7f);
  V3 quarter  = scotopicMoonLight(nightFrame, nightFrame.moonDirection, 1.5e-6f);
  V3 gibbous  = scotopicMoonLight(nightFrame, nightFrame.moonDirection, 3.5e-6f);
  V3 full     = scotopicMoonLight(nightFrame, nightFrame.moonDirection, 6.0e-6f);
  require(crescent.z > 0.01f && crescent.z < quarter.z &&
              quarter.z < gibbous.z && gibbous.z < full.z,
          "Scotopic moonlight must scale strictly monotonically with lunar phase irradiance");
  require(full.z > full.x && full.y > full.x,
          "High-elevation moonlight must carry cool silver-blue Purkinje balance");

  // Rising moon near horizon must dim and shift warmer relative to overhead moon.
  V3 lowDir = unit({1.f, 0.035f, 0.f});
  V3 lowMoon = scotopicMoonLight(nightFrame, lowDir, 6.0e-6f);
  require(lowMoon.z > 0.f && lowMoon.z < full.z &&
              (lowMoon.x / lowMoon.z) > (full.x / full.z),
          "Low-elevation moon must dim and redden through atmospheric extinction");

  // Moon below horizon must be occluded by the planet.
  require(nearZero(scotopicMoonLight(nightFrame, {0, -1, 0}, 6.0e-6f)),
          "Moon below horizon must produce zero surface moonlight");

  // Live ephemeris dual-moon skyLighting integration across a full solar day.
  auto sys = tides::heroMoons();
  sys.basins.clear();
  tides::TideField field(sys);
  bool sawDayZero = false, sawNightMoon = false;
  for (int i = 0; i < 48; ++i) {
    RenderFrame f;
    f.eyeD = axis(mountainRegion()) * (double(radius) + 1200.);
    f.eye = f.eyeD.render();
    f.time = double(i) * (dayLength / 48.0);
    f.sun = sunDirection(f.time);
    tides::skyLighting(f, field);
    float sunElev = dot(unit(f.eye), f.sun);
    if (sunElev >= 0.15f) {
      require(f.nightWeight == 0.f && f.moonIrradiance == 0.f && f.moon2Irradiance == 0.f,
              "Daytime ephemeris skyLighting must keep nightWeight and moonIrradiance at 0");
      sawDayZero = true;
    }
    if (sunElev <= -0.15f && f.moonIrradiance > 0.f) {
      require(f.nightWeight == 1.f && f.moonPhase >= 0.f && f.moonPhase <= 1.f,
              "Nocturnal ephemeris skyLighting must set nightWeight == 1 and valid phase");
      sawNightMoon = true;
    }
  }
  require(sawDayZero && sawNightMoon,
          "24h ephemeris sweep must observe both sunlit daytime and moonlit night");
}

void compileCheck(GLenum stage, const std::string &src, const char *label) {
  GLuint s = glCreateShader(stage);
  const char *p = src.c_str();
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
  glDeleteShader(s);
  if (!ok)
    throw std::runtime_error(std::string(label) + " compile failed: " + log);
  if (len > 1 && log.find_first_not_of(" \t\r\n\0") != std::string::npos)
    throw std::runtime_error(std::string(label) + " emitted shader log: " + log);
}

void testGLShaders() {
  if (!SDL_Init(SDL_INIT_VIDEO)) {
    std::cout << "Skipping GL shader check (no video device): " << SDL_GetError() << "\n";
    return;
  }
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 6);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
  SDL_Window *win = SDL_CreateWindow("night_sky_biolum_test", 64, 64,
                                     SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
  if (!win) {
    SDL_Quit();
    std::cout << "Skipping GL shader check (window failed)\n";
    return;
  }
  SDL_GLContext ctx = SDL_GL_CreateContext(win);
  if (!ctx) {
    SDL_DestroyWindow(win);
    SDL_Quit();
    std::cout << "Skipping GL shader check (context failed)\n";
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

  std::string skyFrag = planet::worldShaderSource(
      std::string("#version 460 core\n") + R"GLSL(
const float R = WORLD_RADIUS_KM, top = 42. * WORLD_HEIGHT_RATIO, Rt = R + top, pi = 3.14159265;
uniform vec3 eyeKm, sun, forwardDir, rightVec, upVec;
uniform vec2 cameraJitter;
vec3 cameraRay(vec2 uv) {
  vec2 ndc = 2. * uv - 1. - cameraJitter;
  return normalize(forwardDir + rightVec * ndc.x + upVec * ndc.y);
}
vec2 sphere(vec3 p, vec3 d, float r) {
  float b = dot(p, d);
  vec3 perp = p - b * d;
  float k = r * r - dot(perp, perp);
  if (k < 0.) return vec2(1e8, -1e8);
  float s = sqrt(k);
  return vec2(-b - s, -b + s);
}
)GLSL" +
      planet::nightSkyDomeGLSL + planet::headlampVolumeGLSL + R"GLSL(
in vec2 uv;
out vec4 outColor;
void main() {
  vec3 ray = cameraRay(uv);
  vec3 up = normalize(eyeKm);
  vec3 sky = physicalNightSky(ray, up, 0.001, 12.0, 1.0);
  vec3 aur = polarAuroraRadiance(eyeKm, ray, up, 12.0, 1.0, 0.5);
  vec3 hl = headlampAirCone(ray, 50.0, 0.5);
  outColor = vec4(sky + aur + hl, 1.0);
}
)GLSL");
  compileCheck(GL_FRAGMENT_SHADER, skyFrag, "nightSkyDome+headlampVolume");

  std::string hlFrag =
      std::string("#version 460 core\n") + planet::headlampGLSL + R"GLSL(
out vec4 outColor;
void main() {
  vec3 lit = headlampSurface(vec3(0., 0., -8.), vec3(0., 1., 0.),
                             vec3(0., 0., 1.), vec3(0.25), 0.5, vec3(0.04));
  outColor = vec4(lit, 1.0);
}
)GLSL";
  compileCheck(GL_FRAGMENT_SHADER, hlFrag, "headlampSurface");

  GLenum err = glGetError();
  SDL_GL_DestroyContext(ctx);
  SDL_DestroyWindow(win);
  SDL_Quit();
  require(err == GL_NO_ERROR, "OpenGL error detected during night sky shader verification");
}

} // namespace

int main() {
  testDaytimeZeroImpact();
  testAuroraLatitudeGating();
  testLunarPhaseMoonlightScaling();
  testGLShaders();
  std::cout << "night_sky_biolum_test: daytime zero-impact, polar aurora gating, lunar phase scaling, and GL 0x0 PASS\n";
  return 0;
}
