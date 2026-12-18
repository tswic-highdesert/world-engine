// Multi-bounce screen-space GI and ambient-only occlusion through the
// production screen-lighting chain. A lit corner with a floating panel is
// rendered on the CPU, so each test knows which surface every pixel shows.
#define main outcrop_main
#include "main.cpp"
#undef main

#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {
using namespace planet;

void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}

constexpr int w = 256, h = 144;
constexpr int halfW = (w + 1) / 2, halfH = (h + 1) / 2;
constexpr float floorY = -1.f, wallZ = 8.f, panelZ = 3.f;
float panelBottom = -.55f; // Lowered to shade the floor from the sun.
enum Surface { Floor, Wall, Panel };

struct Camera {
  V3 eye{}; // Metres from the frame's home position.
  V3 right{1, 0, 0}, up{0, 1, 0}, forward{0, 0, 1};
  float jitterX = 0, jitterY = 0;
};

struct Hit {
  float z = 0; // Linear view depth.
  Surface surface = Floor;
  V3 world{};
};

// Yaw about the world's up axis, pitch down, then roll about the view axis.
Camera moved(V3 eye, float yaw, float roll, float pitch = 0) {
  Camera c;
  c.eye = eye;
  float cp = std::cos(pitch), sp = std::sin(pitch);
  c.forward = {std::sin(yaw) * cp, -sp, std::cos(yaw) * cp};
  V3 side{std::cos(yaw), 0, -std::sin(yaw)};
  V3 top{std::sin(yaw) * sp, cp, std::cos(yaw) * sp};
  c.right = side * std::cos(roll) + top * std::sin(roll);
  c.up = top * std::cos(roll) - side * std::sin(roll);
  return c;
}

struct Lens {
  float tanX, tanY;
};
Lens lens(const RenderFrame &frame) {
  float tanY = std::tan(frame.fov * .5f);
  return {tanY * frame.aspect, tanY};
}

// The nearest surface along the ray through a continuous pixel position.
Hit trace(const Camera &c, Lens l, float px, float py) {
  float dx = (2.f * px / w - 1.f - c.jitterX) * l.tanX;
  float dy = (2.f * py / h - 1.f - c.jitterY) * l.tanY;
  V3 d = c.right * dx + c.up * dy + c.forward;
  Hit hit;
  hit.z = std::numeric_limits<float>::max();
  auto offer = [&](float t, Surface s) {
    if (t > 0 && t < hit.z) {
      hit.z = t;
      hit.surface = s;
    }
  };
  if (d.y < 0)
    offer((floorY - c.eye.y) / d.y, Floor);
  if (d.z > 0) {
    offer((wallZ - c.eye.z) / d.z, Wall);
    float t = (panelZ - c.eye.z) / d.z;
    V3 at = c.eye + d * t;
    if (at.x > -.7f && at.x < .1f && at.y > panelBottom && at.y < .6f)
      offer(t, Panel);
  }
  hit.world = c.eye + d * hit.z;
  return hit;
}

std::array<float, 2> octahedral(V3 n) {
  float s = std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
  float x = n.x / s, y = n.y / s;
  if (n.z < 0)
    return {(1 - std::abs(y)) * (x >= 0 ? 1.f : -1.f),
            (1 - std::abs(x)) * (y >= 0 ? 1.f : -1.f)};
  return {x, y};
}

struct Look {
  V3 floor{.05f, .05f, .05f}, wall{.3f, .3f, .3f}, panel{8, 8, 8};
  // Smooth world-anchored variation on the floor exposes a wrong lookup.
  float floorWave = 0;
  unsigned char albedo = 0;
  V3 radiance(const Hit &hit) const {
    if (hit.surface == Wall)
      return wall;
    if (hit.surface == Panel)
      return panel;
    float wave = floorWave * (std::sin(1.3f * hit.world.x) +
                              std::cos(.7f * hit.world.z));
    return floor + V3{wave, wave, wave};
  }
};

struct Targets {
  GLuint depth = 0, color = 0, albedo = 0, normal = 0, noise = 0;
  std::vector<Hit> hits;
  std::vector<float> scene;
  Targets() {
    GLuint maps[5];
    glCreateTextures(GL_TEXTURE_2D, 5, maps);
    depth = maps[0], color = maps[1], albedo = maps[2], normal = maps[3],
    noise = maps[4];
    glTextureStorage2D(depth, 1, GL_DEPTH_COMPONENT32F, w, h);
    glTextureStorage2D(color, 1, GL_RGBA16F, w, h);
    glTextureStorage2D(albedo, 1, gbuffer::albedoFormat, w, h);
    glTextureStorage2D(normal, 1, gbuffer::normalFormat, w, h);
    glTextureStorage2D(noise, 1, GL_R16F, 64, 64);
    std::vector<float> tile(64 * 64);
    uint32_t state = 0x9e3779b9u;
    for (float &v : tile) {
      state = state * 1664525u + 1013904223u;
      v = float(state >> 8) / 16777216.f;
    }
    glTextureSubImage2D(noise, 0, 0, 0, 64, 64, GL_RED, GL_FLOAT, tile.data());
    for (GLuint map : maps) {
      glTextureParameteri(map, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
      glTextureParameteri(map, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    }
  }
  ~Targets() {
    GLuint maps[5]{depth, color, albedo, normal, noise};
    glDeleteTextures(5, maps);
  }
  Targets(const Targets &) = delete;
  void draw(const Camera &c, const RenderFrame &frame, const Look &look) {
    Lens l = lens(frame);
    hits.resize(w * h);
    scene.resize(4 * w * h);
    std::vector<float> z(w * h), n(2 * w * h);
    std::vector<unsigned char> material(4 * w * h);
    auto upward = octahedral({0, 1, 0}), facing = octahedral({0, 0, -1});
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        int i = y * w + x;
        Hit hit = trace(c, l, x + .5f, y + .5f);
        hits[i] = hit;
        z[i] = frame.nearZ / hit.z;
        V3 light = look.radiance(hit);
        scene[4 * i + 0] = light.x;
        scene[4 * i + 1] = light.y;
        scene[4 * i + 2] = light.z;
        scene[4 * i + 3] = 1;
        material[4 * i + 0] = material[4 * i + 1] = material[4 * i + 2] =
            look.albedo;
        material[4 * i + 3] = 255; // Matte.
        auto oct = hit.surface == Floor ? upward : facing;
        n[2 * i + 0] = oct[0];
        n[2 * i + 1] = oct[1];
      }
    glTextureSubImage2D(depth, 0, 0, 0, w, h, GL_DEPTH_COMPONENT, GL_FLOAT,
                        z.data());
    glTextureSubImage2D(albedo, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE,
                        material.data());
    glTextureSubImage2D(normal, 0, 0, 0, w, h, GL_RG, GL_FLOAT, n.data());
    upload();
  }
  // The composite writes in place, so each frame starts from the scene again.
  void upload() {
    glTextureSubImage2D(color, 0, 0, 0, w, h, GL_RGBA, GL_FLOAT, scene.data());
  }
  std::vector<float> lit() const {
    std::vector<float> texels(4 * w * h);
    glGetTextureImage(color, 0, GL_RGBA, GL_FLOAT,
                      GLsizei(texels.size() * sizeof(float)), texels.data());
    return texels;
  }
};

struct Passes {
  bool ao = false, contact = false, bounce = true;
};

struct Rig {
  SkyIBL ibl;
  SkyProbeBindings sky;
  screen_light::Lighting<Program> lighting;
  RenderFrame home;
  Camera past;
  uint64_t index = 0;
  Rig() {
    ibl.update(sky);
    home.aspect = float(w) / float(h);
    home.sun = unit(V3{.3f, .8f, -.5f});
  }
  RenderFrame frame(const Camera &c) const {
    RenderFrame f = home;
    f.eyeD = home.eyeD + axis(c.eye);
    f.right = c.right;
    f.up = c.up;
    f.forward = c.forward;
    f.jitterX = c.jitterX;
    f.jitterY = c.jitterY;
    f.frameIndex = index;
    f.historyReset = index == 0;
    return f;
  }
  void apply(Targets &t, const Camera &c, Passes on = {}) {
    RenderFrame f = frame(c);
    if (index == 0)
      past = c;
    screen_light::SpecularProbe probe{ibl.brdfTexture(), ibl.probeTexture()};
    lighting.apply(w, h, t.depth, t.color, t.albedo, t.normal, t.noise, f, 2.f,
                   2.f, sky, past.right, past.up, past.forward,
                   home.eyeD + axis(past.eye), f.fov, f.aspect, true, on.ao,
                   on.contact, on.bounce, 0, {}, false, probe);
    glFinish();
    require(glGetError() == GL_NO_ERROR, "Screen lighting raised a GL error");
    past = c;
    ++index;
  }
  std::vector<float> feedback() const {
    std::vector<float> texels(4 * halfW * halfH);
    glGetTextureImage(lighting.bounceFeedback(), 0, GL_RGBA, GL_FLOAT,
                      GLsizei(texels.size() * sizeof(float)), texels.data());
    return texels;
  }
};

void requireFinite(const std::vector<float> &texels, const char *message) {
  for (float v : texels)
    require(std::isfinite(v), message);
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
    if (type == GL_SAMPLER_2D || type == GL_SAMPLER_3D)
      samplers += size;
  }
  return samplers;
}

// Every stage compiles with an empty log, and the gather pays one sampler.
void shadersAndSamplers() {
  using namespace screen_light;
  auto count = [](const char *name, const std::string &body) {
    auto program =
        buildProgram(name, std::string(common) + gbuffer::octGLSL + body);
    return activeSamplers(program->id);
  };
  GLint limit = 0;
  glGetIntegerv(GL_MAX_COMPUTE_TEXTURE_IMAGE_UNITS, &limit);
  std::string single = bouncePass;
  const std::string fetch = "texelFetch(bounceFeedback,cell,0).rgb";
  auto at = single.find(fetch);
  require(at != std::string::npos, "Gather feedback fetch moved");
  single.replace(at, fetch.size(), "vec3(0)");
  int before = count("ssgi-single.comp", single);
  struct Stage {
    const char *name;
    std::string body;
  } stages[]{{"ssgi-reproject.comp", reprojectBeautyPass},
             {"ssgi-gather.comp", bouncePass},
             {"ssgi-denoise.comp", denoisePass},
             {"screen-composite.comp", compositePass}};
  for (auto &stage : stages) {
    int samplers = count(stage.name, stage.body);
    std::cout << stage.name << " active samplers " << samplers << '\n';
    require(samplers <= 32 && samplers <= limit,
            "Screen-lighting stage exceeds the 32-sampler budget");
    if (stage.body == bouncePass)
      require(samplers == before + 1,
              "Multi-bounce must cost the gather exactly one sampler");
  }
}

// The camera slides, turns and rolls past a bright floating panel. Black
// albedo makes the composite an identity, so the history is the first scene
// and a correct lookup leaves no residual anywhere.
void reprojectionGatesHistory() {
  Rig rig;
  Targets targets;
  Look look;
  look.floorWave = .02f;
  Camera first = moved({0, 0, 0}, 0, 0);
  first.jitterX = .3f / w;
  first.jitterY = -.2f / h;
  Camera second = moved({.12f, .03f, .05f}, .026f, .035f);
  second.jitterX = -.25f / w;
  second.jitterY = .35f / h;

  targets.draw(first, rig.home, look);
  rig.apply(targets, first);
  require(!rig.lighting.bounceFeedbackLive(),
          "A history reset must gather a single bounce");
  auto firstHits = targets.hits;
  targets.draw(second, rig.home, look);
  rig.apply(targets, second);
  require(rig.lighting.bounceFeedbackLive(), "Multi-bounce feedback is off");
  auto feedback = rig.feedback();
  requireFinite(feedback, "Reprojected feedback holds NaN or Inf");

  Lens l = lens(rig.home);
  int steady = 0, steadyKept = 0, grazing = 0, grazingKept = 0, hidden = 0,
      silhouette = 0;
  float worst = 0;
  for (int y = 0; y < halfH; ++y)
    for (int x = 0; x < halfW; ++x) {
      int sx = std::min(2 * x + 1, w - 1), sy = std::min(2 * y + 1, h - 1);
      const Hit &hit = targets.hits[sy * w + sx];
      const float *t = &feedback[4 * (y * halfW + x)];
      float support = t[3];
      require(support >= 0 && support <= 1, "History support outside [0, 1]");
      // Where the same world point fell in the first frame.
      V3 rel = hit.world - first.eye;
      float pz = dot(rel, first.forward);
      float px = (dot(rel, first.right) / pz / l.tanX + 1 + first.jitterX) *
                 .5f * w;
      float py = (dot(rel, first.up) / pz / l.tanY + 1 + first.jitterY) * .5f *
                 h;
      int bx = int(std::floor(px - .5f)), by = int(std::floor(py - .5f));
      if (bx < 0 || by < 0 || bx + 1 >= w || by + 1 >= h)
        continue;
      int same = 0, seam = 0;
      for (int j = 0; j <= 1; ++j)
        for (int i = 0; i <= 1; ++i) {
          const Hit &tap = firstHits[(by + j) * w + bx + i];
          same += tap.surface == hit.surface;
          // The floor meets the wall in a crease, not a silhouette.
          seam += tap.surface != Panel && hit.surface != Panel &&
                  tap.surface != hit.surface;
        }
      if (seam)
        continue;
      float residual = std::max({std::abs(t[0]), std::abs(t[1]),
                                 std::abs(t[2])});
      // No bright panel light on the surfaces behind it, and none of
      // their darkness on the panel.
      worst = std::max(worst, residual);
      require(residual < .012f, "History bled across a silhouette");
      if (same == 0) {
        ++hidden;
        require(support == 0, "Disoccluded surface kept its history");
      } else if (same == 4) {
        ++steady;
        steadyKept += support > .99f;
        if (hit.surface == Floor && hit.z > 5) {
          ++grazing;
          grazingKept += support > .99f;
        }
      } else {
        ++silhouette;
      }
    }
  std::cout << "Reprojection: steady " << steadyKept << '/' << steady
            << ", grazing floor " << grazingKept << '/' << grazing
            << ", disoccluded " << hidden << ", silhouette " << silhouette
            << ", worst residual " << worst << '\n';
  require(steady > halfW * halfH / 2 && hidden > 20 && silhouette > 20,
          "Reprojection test lost its coverage");
  require(steadyKept >= steady * 99 / 100,
          "Steady surfaces lost their history");
  require(grazing > 200 && grazingKept >= grazing * 99 / 100,
          "Slope-aware gate rejected a grazing floor");
}

struct Trace {
  std::vector<double> wallGain; // Mean bounce on the wall's lower band.
  std::vector<float> last;
};

// A still view gathered frame after frame. The camera looks down at the
// foot of the wall from behind the panel's plane, so the floor and the wall
// both face it well enough for rays to land on them.
Trace gatherStill(Rig &rig, Targets &targets, int frames, int poisonFrame) {
  Camera camera = moved({0, 1.5f, 3.2f}, 0, 0, .7f);
  Look look;
  look.floor = {.02f, .02f, .02f};
  look.wall = {1, 1, 1};
  look.panel = {1, 1, 1};
  look.albedo = 230;
  targets.draw(camera, rig.home, look);
  const float rho = float(look.albedo) / 255.f;
  // The gather compresses a donor to 1.5 at most, and the composite
  // scales the mean by .52 albedo. The temporal clamp may overshoot the
  // local range by a quarter.
  const float bound = .52f * rho * 1.5f * 1.25f + .01f;
  Trace trace;
  for (int frame = 0; frame < frames; ++frame) {
    bool poison = frame == poisonFrame;
    auto clean = targets.scene;
    std::vector<bool> spoiled(w * h, false);
    if (poison) {
      // A firefly on the floor, and a NaN beside the wall's base.
      const float inf = std::numeric_limits<float>::infinity();
      const float nan = std::numeric_limits<float>::quiet_NaN();
      for (int i = 0; i < w * h; ++i) {
        const Hit &hit = targets.hits[i];
        bool spark = hit.surface == Floor && std::abs(hit.world.x - .8f) < .05f &&
                     std::abs(hit.world.z - 6.5f) < .1f;
        bool hole = hit.surface == Wall && std::abs(hit.world.x + 1.2f) < .05f &&
                    std::abs(hit.world.y + .6f) < .05f;
        if (!spark && !hole)
          continue;
        spoiled[i] = true;
        for (int c = 0; c < 3; ++c)
          targets.scene[4 * i + c] = spark ? inf : nan;
      }
    }
    targets.upload();
    targets.scene = clean;
    rig.apply(targets, camera);
    auto lit = targets.lit();
    if (rig.lighting.bounceFeedbackLive())
      requireFinite(rig.feedback(), "Feedback holds NaN or Inf");
    double gain = 0;
    int band = 0;
    for (int i = 0; i < w * h; ++i) {
      if (spoiled[i])
        continue;
      const Hit &hit = targets.hits[i];
      for (int c = 0; c < 3; ++c) {
        float v = lit[4 * i + c], base = clean[4 * i + c];
        require(std::isfinite(v) && v >= 0,
                "Composite produced NaN, Inf or negative radiance");
        require(v <= base + bound, "Bounce exceeds its energy bound");
      }
      if (hit.surface == Wall && hit.world.y < -.4f &&
          std::abs(hit.world.x) < 4.f) {
        gain += lit[4 * i + 1] - clean[4 * i + 1];
        ++band;
      }
    }
    require(band > 500, "Stability test lost its wall band");
    trace.wallGain.push_back(gain / band);
    trace.last = std::move(lit);
  }
  return trace;
}

// The dark floor is lit by the wall, then lights the wall's base in turn.
// That second bounce must appear, settle and stay bounded.
void feedbackConvergesAndConserves() {
  constexpr int frames = 48, poisonFrame = 30;
  Trace multi, single;
  {
    Rig rig;
    Targets targets;
    multi = gatherStill(rig, targets, frames, poisonFrame);
    require(rig.lighting.bounceFeedbackLive(), "Multi-bounce feedback is off");
  }
  {
    setenv("OUTCROP_NO_MULTIBOUNCE_SSGI", "1", 1);
    Rig rig;
    unsetenv("OUTCROP_NO_MULTIBOUNCE_SSGI");
    Targets targets;
    single = gatherStill(rig, targets, frames, -1);
    require(!rig.lighting.bounceFeedbackLive(),
            "Kill switch left multi-bounce feedback on");
  }
  auto mean = [](const std::vector<double> &v, int from, int to) {
    double sum = 0;
    for (int i = from; i < to; ++i)
      sum += v[i];
    return sum / (to - from);
  };
  double one = mean(single.wallGain, 20, 28), many = mean(multi.wallGain, 20, 28);
  double early = mean(multi.wallGain, 12, 20);
  double after = mean(multi.wallGain, 40, 48);
  std::cout << "Wall base bounce: single " << one << ", multi " << many
            << " (frames 12-19 " << early << ", after firefly " << after
            << ")\n";
  require(many > one + .01 && many > 1.5 * one,
          "Second bounce did not reach the wall");
  // A floor returns at most one albedo per bounce and the feedback keeps
  // nine tenths of it, so the settled bounce cannot exceed that geometric
  // series of the first bounce it received.
  const double k = 230. / 255.;
  require(many < k * 1.5 / (1. - .9 * k), "Feedback gained energy");
  require(std::abs(many - early) < .04 * many,
          "Multi-bounce feedback did not settle");
  for (int i = 20; i < frames; ++i)
    require(multi.wallGain[i] < 1.08 * many + 1e-3,
            "Multi-bounce feedback keeps growing");
  // The firefly and the NaN leave nothing behind.
  require(std::abs(after - many) < .05 * many,
          "A firefly changed the settled bounce");
  requireFinite(multi.last, "Composite holds NaN or Inf after a firefly");
}

// Occlusion hides sky. Its loss follows the surface's sky light and
// stops growing once the surface is brighter than the sky can make it,
// except in a pocket tighter than its surroundings, which also hides sun.
void occlusionSparesDirectLight() {
  Camera camera = moved({0, 0, 0}, 0, 0);
  auto run = [&](float level, bool legacy, Passes on) {
    if (legacy)
      setenv("OUTCROP_NO_AMBIENT_ONLY_AO", "1", 1);
    Rig rig;
    unsetenv("OUTCROP_NO_AMBIENT_ONLY_AO");
    Targets targets;
    Look look;
    look.floor = look.wall = look.panel = {level, level, level};
    look.albedo = 40; // Dark bark.
    targets.draw(camera, rig.home, look);
    rig.apply(targets, camera, on);
    auto lit = targets.lit();
    requireFinite(lit, "Composite holds NaN or Inf");
    std::vector<float> loss(w * h);
    for (int i = 0; i < w * h; ++i) {
      require(lit[4 * i + 1] <= level * 1.0005f + 1e-6f,
              "Occlusion brightened a surface");
      loss[i] = level - lit[4 * i + 1];
    }
    return loss;
  };
  Passes occlusion{true, false, false};
  auto shade = run(.002f, false, occlusion);
  auto sunlit = run(.3f, false, occlusion), brighter = run(.6f, false, occlusion);
  auto legacy = run(.3f, true, occlusion);
  int creased = 0, spared = 0, steady = 0;
  double kept = 0, lost = 0, legacyLost = 0;
  for (int i = 0; i < w * h; ++i) {
    if (shade[i] < .1f * .002f)
      continue;
    ++creased;
    // In shade the whole pixel is sky light. In sun the loss is the sky's
    // share, the same whatever the sun adds on top. Only a tight pocket
    // takes sunlight too, and never more than 45% of it.
    float growth = brighter[i] - sunlit[i];
    require(growth > -.002f && growth < .45f * .3f + .002f,
            "A pocket took more than its share of sunlight");
    steady += growth < .002f;
    kept += sunlit[i];
    lost += brighter[i];
    legacyLost += legacy[i];
    spared += sunlit[i] < legacy[i];
  }
  std::cout << "Occluded pixels " << creased << ", free of pocket shade "
            << steady << ", mean loss at radiance .3 "
            << kept / std::max(creased, 1) << ", at .6 "
            << lost / std::max(creased, 1) << ", older composite at .3 "
            << legacyLost / std::max(creased, 1) << '\n';
  require(creased > 300, "Occlusion test found no crease");
  require(kept > 0, "Occlusion no longer dims sky light");
  require(steady > creased * 9 / 10,
          "Broad occlusion scaled with direct light");
  require(steady < creased, "No pocket shaded the sun");
  require(kept < .6 * legacyLost && spared > creased * 9 / 10,
          "Occlusion still dims direct light");

  // Lowered to just above the floor, the panel shades the strip behind it
  // from the sun. The contact shadow takes sunlight there and nowhere else,
  // and never more than 85% of it.
  panelBottom = -.9f;
  Passes contact{false, true, false};
  auto shadow = run(.3f, false, contact);
  panelBottom = -.55f;
  Lens l = lens(RenderFrame{});
  int shadowed = 0;
  for (int i = 0; i < w * h; ++i) {
    require(shadow[i] <= .85f * .3f + 1e-3f, "Contact shadow took sky light");
    if (shadow[i] < .02f)
      continue;
    ++shadowed;
    Hit hit = trace(camera, l, float(i % w) + .5f, float(i / w) + .5f);
    require(hit.surface == Floor && hit.world.z > 2.9f && hit.world.z < 3.6f &&
                hit.world.x > -1.1f && hit.world.x < .3f,
            "Contact shadow fell outside the panel's shade");
  }
  std::cout << "Contact-shadowed pixels " << shadowed << '\n';
  require(shadowed > 20, "Contact shadow missed the panel's shade");
}
} // namespace

int main() {
  try {
    // Any compiler or linker remark fails the stage that raised it.
    setenv("OUTCROP_STRICT_SHADER_LOG", "1", 1);
    Display display;
    Options options;
    options.width = options.height = 64;
    options.capture = "hidden";
    display.open(options);
    shadersAndSamplers();
    reprojectionGatesHistory();
    feedbackConvergesAndConserves();
    occlusionSparesDirectLight();
    require(glGetError() == GL_NO_ERROR, "Multi-bounce test GL error");
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
