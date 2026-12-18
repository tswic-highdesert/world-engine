// GPU-culled indirect foliage and the Beer-Lambert turf canopy: cull math,
// LOD bands, compaction against a CPU reference, transmittance bounds and a
// strict-GL compile of every program that uses them.
#define main outcrop_main
#include "main.cpp"
#undef main
#include <cstdlib>
#include <map>
#include <random>
#include <set>

using namespace planet;
namespace fi = planet::foliage_indirect;
namespace {
void require(bool yes, const char *what) {
  if (!yes)
    throw std::runtime_error(what);
}

// Clip-space test of an eye-relative point, using the foliage view basis.
bool insideClip(const Matrix &proj, V3 right, V3 up, V3 forward, V3 p, float farDist) {
  V3 v{dot(p, right), dot(p, up), -dot(p, forward)};
  float c[4];
  for (int i = 0; i < 4; ++i)
    c[i] = proj.e[0 * 4 + i] * v.x + proj.e[1 * 4 + i] * v.y + proj.e[2 * 4 + i] * v.z +
           proj.e[3 * 4 + i];
  float depth = dot(p, forward);
  return depth > 0.f && depth < farDist && std::abs(c[0]) <= c[3] && std::abs(c[1]) <= c[3];
}

void frustumMath() {
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  V3 forward = unit({.3f, -.2f, -1.f});
  V3 right = unit(cross(forward, {0.f, 1.f, 0.f}));
  V3 up = cross(right, forward);
  const float farDist = 180.f;
  for (const Matrix &proj : {perspectiveReversedZ(1.0f, 16.f / 9.f), perspective(.8f, 1.5f, .1f, 5000.f)}) {
    fi::Frustum f = fi::viewFrustum(proj, right, up, forward, farDist);
    int in = 0, out = 0;
    for (int i = 0; i < 40000; ++i) {
      V3 p{u(rng) * 220.f, u(rng) * 220.f, u(rng) * 220.f};
      bool clip = insideClip(proj, right, up, forward, p, farDist);
      bool vis = fi::sphereVisible(f, p, 0.f);
      // Points strictly inside clip are never culled; points clearly
      // outside (a margin from every plane) always are.
      if (clip) {
        require(vis, "Point inside the view frustum was culled");
        ++in;
      }
      if (!vis) {
        require(!clip, "Culled point was inside clip space");
        ++out;
      }
      // A sphere that reaches a visible point must stay visible.
      if (clip)
        require(fi::sphereVisible(f, p + V3{u(rng), u(rng), u(rng)} * 2.f, 3.5f),
                "Sphere touching the frustum was culled");
    }
    require(in > 500 && out > 500, "Frustum sample set degenerate");
    require(!fi::sphereVisible(f, forward * -5.f, 1.f), "Sphere behind the eye was kept");
    require(!fi::sphereVisible(f, forward * (farDist + 10.f), 2.f), "Sphere past reach was kept");
  }
  // Caster frustum: ortho light, depth planes open.
  Matrix light = lightProjection(40.f, 300.f) * basis({0.f, 0.f, 0.f}, unit({.4f, -1.f, .2f}));
  fi::Frustum cf = fi::casterFrustum(light);
  for (int i = 0; i < 20000; ++i) {
    V3 p{u(rng) * 80.f, u(rng) * 400.f, u(rng) * 80.f};
    float c[4];
    for (int r = 0; r < 4; ++r)
      c[r] = light.e[0 * 4 + r] * p.x + light.e[1 * 4 + r] * p.y + light.e[2 * 4 + r] * p.z +
             light.e[3 * 4 + r];
    bool inside = std::abs(c[0]) <= c[3] && std::abs(c[1]) <= c[3];
    bool vis = fi::sphereVisible(cf, p, 0.f);
    require(inside == vis || std::abs(std::abs(c[0]) - c[3]) < 1e-3f ||
                std::abs(std::abs(c[1]) - c[3]) < 1e-3f,
            "Caster frustum disagrees with the light clip box");
  }
}

void lodBands() {
  const fi::KindLod kinds[] = {{}, {12.f, 0.f}, {12.f, 26.f}, {8.f, 18.f}};
  for (const auto &k : kinds)
    for (float scale : {.4f, 1.f, 2.6f})
      for (float lens : {1.f, 2.5f}) {
        const float reach = 145.f;
        int last = 0;
        for (float d = 0.f; d < 200.f; d += .01f) {
          int lod = fi::selectLod(d, reach, scale, lens, k);
          if (d > reach) {
            require(lod == -1, "Instance past its reach was drawn");
            continue;
          }
          require(lod >= 0 && lod < k.count(), "Distance inside reach mapped to no LOD");
          require(lod >= last && lod <= last + 1, "LOD bands skipped or went backwards");
          last = lod;
        }
        float s = std::max(scale, .05f) * lens;
        int expectLast = (k.count() > 1 && k.lod1 * s <= reach ? 1 : 0) +
                         (k.count() > 2 && k.lod2 * s <= reach ? 1 : 0);
        require(last == expectLast, "LOD band inside reach never reached");
      }
  require(fi::lodDistanceScale(1.0471976f) > .99f && fi::lodDistanceScale(1.0471976f) < 1.01f,
          "60 degree lens is the LOD reference");
  require(fi::lodDistanceScale(.25f) > 3.f, "Telephoto lens keeps detail further out");
}

void compaction() {
  // Three kinds: one with 3 LODs, one single, one masked out.
  fi::IndirectSet set;
  std::vector<std::vector<fi::IndirectSet::Prototype>> protos{
      {{0, 300}, {300, 150}, {450, 75}}, {{525, 60}}, {{585, 30}}};
  std::vector<fi::KindLod> lods{{10.f, 22.f}, {}, {}};
  set.init("foliage-indirect-test-cull.glsl", protos, lods);
  require(set.prototypeCount() == 5, "Prototype list size");

  std::mt19937 rng(99);
  std::uniform_real_distribution<float> u(-1.f, 1.f);
  std::vector<fi::CullRecord> recs;
  fi::Sphere b{{0.f, .3f, 0.f}, .6f};
  for (int i = 0; i < 3000; ++i) {
    V3 foot{u(rng) * 90.f, u(rng) * 4.f, u(rng) * 90.f};
    float scale = .6f + .9f * (u(rng) * .5f + .5f);
    recs.push_back(fi::makeRecord(foot, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, scale,
                                  40.f + 30.f * (u(rng) * .5f + .5f), uint32_t(i % 3), b));
  }
  std::vector<float> dummy(recs.size() * 16, 0.f);
  Axis origin{1000.25, 6.4e6, -250.5};
  set.upload(origin, dummy.data(), 64, recs);
  require(set.instanceCount() == recs.size(), "Resident count");

  RenderFrame frame{};
  frame.eyeD = origin + Axis{3.0, 1.5, -2.0};
  frame.fov = 1.0471976f;
  set.beginFrame(frame);
  V3 eyeRel = set.cellOriginRel();
  V3 forward = unit({0.f, -.1f, -1.f});
  V3 right = unit(cross(forward, {0.f, 1.f, 0.f}));
  V3 up = cross(right, forward);
  Matrix proj = perspectiveReversedZ(1.0471976f, 16.f / 9.f);
  fi::Frustum f = fi::viewFrustum(proj, right, up, forward, 200.f);
  const uint32_t mask = 0b011;

  // Two slots back to back must not disturb each other.
  int s0 = set.cull(f, mask);
  int s1 = set.cull(fi::casterFrustum(Matrix{{{.02f, 0, 0, 0, 0, .02f, 0, 0, 0, 0, .01f, 0, 0, 0, 0, 1}}}),
                    0b111);
  require(s0 >= 0 && s1 >= 0 && s0 != s1, "Slot ring");
  glFinish();

  std::map<int, std::set<uint32_t>> expect; // prototype -> ids
  const uint32_t first[3] = {0, 3, 4};
  for (uint32_t i = 0; i < recs.size(); ++i) {
    const auto &r = recs[i];
    uint32_t k = r.meta[0];
    if (!(mask >> k & 1u)) continue;
    V3 c = eyeRel + V3{r.sphere[0], r.sphere[1], r.sphere[2]};
    V3 foot = eyeRel + V3{r.footReach[0], r.footReach[1], r.footReach[2]};
    float d = std::sqrt(dot(foot, foot));
    float scale;
    std::memcpy(&scale, &r.meta[1], 4);
    if (d > r.footReach[3] || !fi::sphereVisible(f, c, r.sphere[3])) continue;
    int lod = fi::selectLod(d, r.footReach[3], scale, set.lodDistScale(), lods[k]);
    expect[int(first[k]) + lod].insert(i);
  }
  auto cmds = set.readCommands(s0);
  auto vis = set.readVisible();
  require(cmds.size() == 5, "Command count");
  std::vector<std::pair<uint32_t, uint32_t>> runs;
  size_t total = 0;
  for (int p = 0; p < 5; ++p) {
    const auto &c = cmds[size_t(p)];
    require(c.count == protos[p < 3 ? 0 : p - 2][p < 3 ? size_t(p) : 0].indexCount,
            "Command index count");
    std::set<uint32_t> got;
    for (uint32_t j = 0; j < c.instanceCount; ++j) got.insert(vis[c.baseInstance + j]);
    require(got.size() == c.instanceCount, "Duplicate instance in a visible run");
    require(got == expect[p], "GPU compaction disagrees with the CPU reference");
    runs.push_back({c.baseInstance, c.baseInstance + c.instanceCount});
    total += c.instanceCount;
  }
  std::sort(runs.begin(), runs.end());
  for (size_t i = 1; i < runs.size(); ++i)
    require(runs[i].first >= runs[i - 1].second, "Visible runs overlap");
  require(total > 50 && total < recs.size(), "Cull kept everything or nothing");
  require(expect[1].size() + expect[2].size() > 0, "LOD1/LOD2 never selected");
  auto cmds1 = set.readCommands(s1);
  size_t total1 = 0;
  for (const auto &c : cmds1) total1 += c.instanceCount;
  require(total1 > 0 && cmds1[4].instanceCount > 0, "Second slot lost its masked kind");
}

void beerLambert() {
  V3 sun = unit({.3f, .8f, .2f});
  auto flat = [](float, float) { return -1.0e4f; };
  require(fi::throughTurfCpu({0, 0, 0}, sun, 2.8f, flat) == 1.f, "No canopy must transmit fully");
  require(fi::turfAmbientCpu(-1.f, 0.f, 2.8f) == 1.f, "Ambient above the canopy is unattenuated");
  float prev = 1.f;
  for (float depth = 0.f; depth <= 0.6f; depth += .05f) {
    auto slab = [depth](float, float) { return depth; };
    float t = fi::throughTurfCpu({0, 0, 0}, sun, 2.8f, slab);
    require(t > 0.f && t <= 1.f, "Transmittance out of (0, 1]");
    require(t <= prev + 1e-6f, "Transmittance rose with canopy depth");
    prev = t;
    float lastK = 1.f;
    for (float k = 0.f; k <= 4.f; k += .5f) {
      float tk = fi::throughTurfCpu({0, 0, 0}, sun, k, slab);
      require(tk <= lastK + 1e-6f, "Transmittance rose with kappa");
      lastK = tk;
    }
    float a = fi::turfAmbientCpu(depth, 0.f, 2.8f);
    require(a > 0.f && a <= 1.f, "Ambient transmittance out of (0, 1]");
  }
  // A uniform slab of height h: optical depth is the integral of (h - y) over
  // the march, which the quadratic steps approximate to within a few percent.
  const float h = .4f, len = fi::turfMarchDistance;
  auto slab = [h](float, float) { return h; };
  float exact = 0.f;
  for (int i = 0; i < 20000; ++i) {
    float t = (float(i) + .5f) / 20000.f * len;
    exact += std::max(h - sun.y * t, 0.f) * len / 20000.f;
  }
  float t = fi::throughTurfCpu({0, 0, 0}, sun, 1.f, slab);
  require(std::abs(-std::log(t) - exact) < .08f * exact, "Quadratic march misses the slab integral");
}

void turfBake() {
  fi::TurfCanopy turf;
  std::vector<V3> pts;
  for (int i = 0; i < 64; ++i)
    pts.push_back({std::cos(i * .4f) * .3f, .25f + .1f * std::sin(i * 1.3f), std::sin(i * .4f) * .3f});
  std::vector<fi::TurfCanopy::Splat> splats;
  Axis up = normalized(Axis{.2, 1., .1});
  Axis e = normalized(wedge(Axis{0, 1, 0}, up));
  Axis n = wedge(up, e);
  for (int i = 0; i < 40; ++i) {
    Axis foot = up * double(radius) + e * double((i % 8) * 2.5) + n * double((i / 8) * 2.5);
    splats.push_back({foot, e.render(), up.render(), n.render(), 1.f, &pts});
  }
  turf.bake(splats);
  require(turf.ready() && turf.texture(), "Turf bake produced no map");
  std::vector<uint16_t> half(size_t(fi::TurfCanopy::size) * fi::TurfCanopy::size);
  glGetTextureImage(turf.texture(), 0, GL_RED, GL_HALF_FLOAT, GLsizei(half.size() * 2), half.data());
  float lo = 1e9f, hi = -1e9f;
  auto toFloat = [](uint16_t h) {
    uint32_t s = (h >> 15) & 1u, ex = (h >> 10) & 31u, m = h & 1023u;
    float v = ex == 0 ? std::ldexp(float(m), -24) : std::ldexp(float(m | 1024u), int(ex) - 25);
    return s ? -v : v;
  };
  for (uint16_t h : half) {
    float v = toFloat(h);
    require(std::isfinite(v), "Turf map has a non-finite texel");
    lo = std::min(lo, v);
    hi = std::max(hi, v);
  }
  require(hi > .3f && hi < .4f, "Turf map peak does not match the splatted tops");
  require(lo > -60.f, "Chamfer fill left an empty texel");
}

int activeSamplers(GLuint prog, std::set<int> &units, int &canopyUnit) {
  GLint count = 0;
  glGetProgramiv(prog, GL_ACTIVE_UNIFORMS, &count);
  int samplers = 0;
  for (GLint i = 0; i < count; ++i) {
    char name[256];
    GLint size = 0;
    GLenum type = 0;
    glGetActiveUniform(prog, GLuint(i), sizeof(name), nullptr, &size, &type, name);
    bool sampler = type == GL_SAMPLER_2D || type == GL_SAMPLER_2D_SHADOW || type == GL_SAMPLER_3D ||
                   type == GL_SAMPLER_2D_ARRAY || type == GL_SAMPLER_2D_ARRAY_SHADOW ||
                   type == GL_SAMPLER_CUBE;
    if (!sampler) continue;
    GLint unit = -1;
    glGetUniformiv(prog, glGetUniformLocation(prog, name), &unit);
    samplers += size;
    if (std::string(name) == "canopyHeightTex") canopyUnit = unit;
    // Samplers set at draw time (light.apply) link at unit 0; only fixed
    // bindings are meaningful here, and nothing else may claim unit 15.
    if (unit == 15)
      require(units.insert(unit).second, "Two samplers bound to unit 15");
  }
  return samplers;
}

void strictCompile() {
  setenv("OUTCROP_STRICT_SHADER_LOG", "1", 1);
  struct Pair {
    const char *name;
    const std::string &vs, &fs;
    bool scene;
  };
  const Pair programs[] = {
      {"woodland-foliage", woodland_foliage::foliageVertexSource, woodland_foliage::foliageFragmentSource, true},
      {"woodland-caster", woodland_foliage::foliageCasterVertexSource, woodland_foliage::foliageCasterFragmentSource, false},
      {"jungle-foliage", jungle_foliage::foliageVertexSource, jungle_foliage::foliageFragmentSource, true},
      {"jungle-caster", jungle_foliage::foliageCasterVertexSource, jungle_foliage::foliageCasterFragmentSource, false},
      {"riparian-foliage", riparian_foliage::vertexSource, riparian_foliage::fragmentSource, true},
      {"riparian-caster", riparian_foliage::casterVertexSource, riparian_foliage::casterFragmentSource, false},
  };
  for (const auto &p : programs) {
    auto prog = buildProgram(p.name, p.vs, p.fs);
    std::set<int> units;
    int canopyUnit = -1;
    int n = activeSamplers(prog->id, units, canopyUnit);
    require(n <= 32, "Foliage program exceeds 32 samplers");
    if (p.scene)
      require(canopyUnit == 15, "canopyHeightTex is not on unit 15");
  }
  auto cull = buildProgram("foliage-indirect-cull", fi::cullComputeSource);
  require(cull && cull->id, "Cull compute program");
  require(glGetError() == GL_NO_ERROR, "GL error after strict compile");
}
} // namespace

int main() {
  try {
    frustumMath();
    lodBands();
    beerLambert();
    Display display;
    Options o;
    o.width = o.height = 64;
    o.capture = "hidden";
    display.open(o);
    strictCompile();
    compaction();
    turfBake();
    require(glGetError() == GL_NO_ERROR, "GL error");
    std::cout << "planet foliage indirect ok\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
