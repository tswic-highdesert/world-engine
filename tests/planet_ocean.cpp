// Use the viewer's real compute programs and context, as the shallow-water test
// does.
#define main outcrop_main
#include "main.cpp"
#undef main
#include <cstring>

using namespace planet;
namespace {
void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
uint64_t landDigest(const Geography &g, V3 center, unsigned &count) {
  Axis c = normalized(axis(center));
  Axis e = normalized(wedge(c, {0, 0, 1})), n = wedge(c, e);
  uint64_t hash = 14695981039346656037ull;
  for (int j = -20; j <= 20; ++j)
    for (int i = -20; i <= 20; ++i) {
      auto d = normalized(c + e * (i * .0014) + n * (j * .0014));
      float h = g.elevation(d);
      if (h < 0)
        continue;
      uint32_t bits;
      std::memcpy(&bits, &h, 4);
      hash = (hash ^ unsigned((j + 20) * 41 + i + 20)) * 1099511628211ull;
      hash = (hash ^ bits) * 1099511628211ull;
      ++count;
    }
  return hash;
}
void coastalLaws() {
  constexpr float offshoreK = 6.2831853f / 204.f;
  float k = field::shelfK(offshoreK, 3.f);
  require(k > offshoreK && std::abs(k * std::tanh(3.f * k) - offshoreK) < 1e-6f,
          "Fixed-frequency coastal dispersion");
  require(field::shelfPhaseShift(k, 25.f, .1f) == 0.f &&
              field::shelfPhaseShift(k, 18.f, .1f) > 0.f,
          "Offshore phase continuity");
  for (float c : {-.95f, -.4f, .21f, .86f, 1.f}) {
    float normalK = c + field::coastalRayPhase(c, 2.f, 1.f);
    require(std::abs(normalK*normalK + (1.f-c*c) - 4.f) < 1.e-5f,
            "Oblique shelf wave changed tangential wavenumber");
  }
  for (float depth : {.1f, .5f, 2.f, 6.f})
    require(std::abs(field::breakerElevation(30.f, depth) -
                     field::breakerElevation(-30.f, depth) - .78f * depth) <
                1e-5f,
            "Breaker wave height");
  for (float d : {.12f, 1.f, 8.f})
    require(std::abs(field::transportDepth(k, d) - std::tanh(k * d) / k) <
                .0001f,
            "Integrated orbital transport on the shelf");
  require(field::transportDepth(k, 1000.f) <= 9.f,
          "Offshore transport exceeds the virtual column");
  for (float w : {0.f, .2f, .7f, 1.f})
    require(std::abs(field::composeStage(.68f, .57f, .57f, w) - .68f) < 1e-6f,
            "Flat-bottom incident wave doubled in overlap");
  require(field::gridAdmission(k, 3.f, .7f) > .99f &&
              field::gridAdmission(2.f, 3.f, .7f) == 0.f,
          "Resolved-band shallow grid forcing");
  require(field::canopyTop(80.f, 45.f, -1.f) < 44.f &&
              field::canopyTop(80.f, 45.f, 1.f) > 45.f,
          "Surface-following kelp");
  float shallowSway = field::orbitalAtBed(offshoreK, 25.f);
  float deepSway = field::orbitalAtBed(offshoreK, 120.f);
  require(deepSway > 0.f && deepSway < shallowSway && shallowSway < 1.f &&
              field::orbitalAtBed(2.f * offshoreK, 25.f) < shallowSway,
          "Kelp orbital depth profile");
  auto dir = [&](double x, double z) {
    return normalized(Axis{x / double(radius), 1, z / double(radius)});
  };
  PlanetVoxels vox([](Axis d) { return d.x < 0. ? -4. : 7.; },
                   [](Axis) { return PlanetVoxels::Basalt; });
  vox.carveCapsule(dir(-5, 0), 0, dir(12, 0), 0, 2);
  vox.carveSphere(dir(15, 10), -.6, 1.7);
  auto caves = vox.coastalCavities();
  require(caves.size() == 2, "Side entrance and separate roofed cavity");
  double external = 3. * 160., initial = external;
  for (int tick = 0; tick < 600; ++tick)
    for (auto &c : caves) {
      double stage = external / 160. - 2.;
      double dv = c.exchange(stage, external, 160., 1. / 60.);
      c.volume += dv;
      external -= dv;
    }
  double total = external, wet = 0;
  int sealed = 0;
  for (auto &c : caves) {
    total += c.volume;
    if (c.vented)
      wet += c.volume;
    else {
      ++sealed;
      require(c.volume == 0., "Sealed neighbor leaked");
    }
  }
  require(sealed == 1 && wet > 1. &&
              std::abs(total - initial) < initial * .00001,
          "Portal flux and cavity storage disagree");
  for (auto &c : caves)
    if (c.vented)
      require(c.exchange(-2., 0., 160., 1. / 60.) < 0.,
              "Falling sea drains cave");
}
// A static admitted stage on a flat shelf is an exact solution. Carving a
// channel through its shoreline then exercises the same bed refresh, flux
// and publication path as interactive sculpting.
void coastalReceiver() {
  WaterGrid grid(R"GLSL(
    uniform int carved;
    vec4 waterBed(vec2 m) {
      bool cut=carved!=0 && m.x>=0. && m.x<10. && abs(m.y)<3.;
      return vec4(m.x<0. || cut?-2.:1.,0.,0.,cut?11.:1.);
    }
  )GLSL");
  GLuint maps[2];
  glCreateTextures(GL_TEXTURE_2D, 2, maps);
  for (auto tex : maps)
    glTextureStorage2D(tex, 1, GL_RGBA32F, 1, 1);
  float level[]{.38f, .31f, 0.f, 0.f}, motion[]{0.f, 0.f, 0.f, 2.f};
  glClearTexImage(maps[0], 0, GL_RGBA, GL_FLOAT, level);
  glClearTexImage(maps[1], 0, GL_RGBA, GL_FLOAT, motion);
  WaterGrid::Force forcing;
  forcing.incidentStage = maps[0];
  forcing.incidentMotion = maps[1];
  forcing.swell = 0.f;
  grid.seed(-256, -256, 0, 0, .7f, nullptr, forcing,
            [](Program &p) { p.set("carved", 0); });
  grid.initializeIncident(maps[0]);
  auto depth = [&](int x, int y) {
    std::vector<WaterGrid::Pixel> data;
    grid.patch(grid.stateTexture(), {x, y, 1, 1}, data);
    return data.front()[0];
  };
  grid.advance(90, forcing);
  float gridStage = depth(-255, 0) - 2.f;
  require(
      std::abs(gridStage - level[1]) < .0001f &&
          std::abs(field::composeStage(level[0], level[1], gridStage, .65f) -
                   level[0]) < .0001f,
      "Admitted boundary stage drifted on a flat shelf");
  grid.refreshBed(253, 246, 21, 20, [](Program &p) {
    p.set("carved", 1);
    p.set("changedSegment", 0.f, 0.f, 10.f, 0.f);
    p.set("changedRadius", 4.f);
  });
  require(depth(4, 0) == 0.f, "Coastal cut filled before hydraulic flux");
  grid.advance(150, forcing);
  require(depth(4, 0) > .12f && depth(4, 7) == 0.f,
          "Coastal trench or dry bank flux");
  PlanetVoxels::Cavity chamber;
  chamber.columns.push_back({{0, 1, 0}, -3., 2.});
  chamber.sill = -2.;
  chamber.crown = 1.;
  chamber.width = 1.;
  chamber.vented = true;
  auto sealed = chamber;
  sealed.vented = false;
  double area = double(grid.cell()) * grid.cell();
  double initial = depth(-255, 0) * area;
  for (int i = 0; i < 20; ++i) {
    grid.exchangePortal(chamber, -255, 0, 0);
    grid.exchangePortal(sealed, -255, 0, 0);
  }
  require(chamber.volume > .01 && sealed.volume == 0. &&
              std::abs(depth(-255, 0) * area + chamber.volume - initial) <
                  initial * 1.e-6,
          "GPU portal debit and chamber credit disagree");
  glDeleteTextures(2, maps);
}
void swimmerSkin() {
  std::string src =
      std::string("#version 460 core\n") + marine::swimSkinGLSL + R"GLSL(
    layout(local_size_x=32) in;
    layout(std430,binding=0) writeonly buffer Poses { vec4 points[]; };
    void main(){
      int i=int(gl_GlobalInvocationID.x);
      vec3 n=vec3(0,1,0),tail=vec3(0,0,.54),wing=vec3(2.2,0,.38);
      swimSkin(tail,n,2,float(i)*.10,.4,1.);
      swimSkin(wing,n,3,float(i)*.10,.4,1.);
      points[i]=vec4(tail.x,wing.y,wing.x,length(n));
    }
  )GLSL";
  Program p(src.c_str());
  GLuint buffer;
  glCreateBuffers(1, &buffer);
  std::array<std::array<float, 4>, 32> poses;
  glNamedBufferStorage(buffer, sizeof(poses), nullptr, GL_CLIENT_STORAGE_BIT);
  p.use();
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buffer);
  glDispatchCompute(1, 1, 1);
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
  glGetNamedBufferSubData(buffer, 0, sizeof(poses), poses.data());
  glDeleteBuffers(1, &buffer);
  float lo = 1.f, hi = -1.f;
  for (auto &v : poses) {
    require(std::abs(v[0]) <= .131 && std::abs(v[1]) < .62 && v[2] > 2.1 &&
                v[2] < 2.3 && std::isfinite(v[3]),
            "GPU spine or fin escaped its skin bounds");
    lo = std::min(lo, v[1]);
    hi = std::max(hi, v[1]);
  }
  require(lo < -.4 && hi > .4, "GPU ray fin did not complete a stroke");
}
void asyncCoast() {
  CoastalProbes cache;
  std::array<GLuint, 4> tex{};
  glCreateTextures(GL_TEXTURE_2D, 4, tex.data());
  const float values[][4] = {
      {.42f, .22f, 0, 0}, {0, 0, 0, 2}, {.6f, 1.5f, -.8f, 0}, {0, 0, 0, 1}};
  for (int i = 0; i < 4; ++i) {
    int side = i < 2 ? 128 : 512;
    glTextureStorage2D(tex[i], 1, GL_RGBA32F, side, side);
    glClearTexImage(tex[i], 0, GL_RGBA, GL_FLOAT, values[i]);
    glTextureParameteri(tex[i], GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  }
  auto queue = [&](double t) { cache.update(256, 256, 0, 0, 0, t, tex); };
  double h = 0;
  Axis up{0, 1, 0}, n = up, v{};
  auto sample = [&](double x, double t) {
    return cache.sample(x, 255.6, t, 1., up, {1, 0, 0}, {0, 0, 1}, h, n, v);
  };
  queue(8.);
  require(!sample(256., 8.), "Pending GPU slot published prematurely");
  // Only the offline oracle waits. The frame loop polls completed slots.
  glFinish();
  queue(8. + 1. / 60);
  require(sample(256.1, 8.02) && std::abs(h - .80) < 1.e-6 &&
              std::abs(v.x - 1.5) < 1.e-6 && std::abs(v.z + .8) < 1.e-6 &&
              inner(n, up) > .9999,
          "Async coastal stage, normal and orbital velocity");
  require(!sample(384., 8.02) && !sample(256., 8.2),
          "Out-of-patch or expired coastal probe");
  cache.invalidate();
  glFinish();
  queue(9.);
  require(!sample(256., 9.), "Old anchor published after invalidation");
  glDeleteTextures(4, tex.data());
}
void geologyChecks(const Geography &g) {
  // Regional goldens include the eastern marsh bench and desert salt-pan curbs.
  // The origin, jungle, mountain, and global coarse atlas digests stay bit-exact.
  // The desert digest updated in Pass 8 for wind-scooped crescent dune tiers.
  constexpr uint64_t reference[]{
      17307917832129615814ull, 10055419393755585967ull, 16794588103493774058ull,
      10364733154031095527ull};
  unsigned count = 0, region = 0;
  for (V3 c : {V3{0, 1, 0}, jungleRegion(), desertRegion(), mountainRegion()})
    require(landDigest(g, c, count) == reference[region++],
            "Regional land heights changed");
  require(count == 6342, "Baseline land sample count");
  uint64_t atlasHash = 14695981039346656037ull;
  unsigned atlasLand = 0;
  for (size_t i = 0; i < g.atlas.size(); ++i) {
    float h = g.atlas[i].h;
    if (h < 0)
      continue;
    atlasHash = (atlasHash ^ i) * 1099511628211ull;
    uint32_t bits;
    std::memcpy(&bits, &h, sizeof(bits));
    atlasHash = (atlasHash ^ bits) * 1099511628211ull;
    ++atlasLand;
  }
  // Global coarse atlas golden includes coast-scale fjord gulf and jungle bay
  // shoreline detailing (all four regional digests above stay bit-identical).
  require(atlasLand == 571250 && atlasHash == 13263134637475972757ull,
          "Coarse atlas land heights changed");
  Axis shore = normalized({.660545475, .749923779, .035972222});
  Axis bearing = normalized({-.75040945, .66097326, 0});
  float last = g.elevation(shore), maxGrade = 0.;
  require(last < 0 && last > -25, "Sunlit shelf");
  for (int m = 1; m <= 1400; ++m) {
    float h = g.elevation(normalized(shore + bearing * (m / double(radius))));
    float step = std::abs(h - last);
    require(std::isfinite(h) && step < 75, "Shelf profile discontinuity");
    maxGrade = std::max(maxGrade, step);
    last = h;
  }
  require(last < -3000 && last > -4000 && maxGrade > 1.,
          "Continental slope and basin");
  float trench = g.elevation({0, 0, 1});
  require(trench < -6000 && trench > -7000, "Hero trench");
  auto m = field::Ecology{};
  auto guild = [&](float depth, float grade) {
    auto habitat = m.evaluateMarine({0, 1, 0}, {0, 1, 0}, depth, grade, .3, .4,
                                    .6, .4, .2);
    return m.evaluateReef(habitat, depth, grade, .5, .4);
  };
  auto reef = guild(25, .12), kelp = guild(25.01, .12);
  auto canyon = guild(120, .91), deep = guild(120.01, .12);
  require(reef.reef > 0 && reef.seagrass > 0 && !reef.kelp && kelp.kelp > 0 &&
              !kelp.reef && canyon.sponge > 0 && !canyon.vent &&
              deep.vent > 0 && deep.nodule == 0 &&
              guild(2501, .12).nodule > 0 && !deep.kelp,
          "Photic boundaries");
  for (float depth : {5.f, 8.f, 15.f, 30.f, 80.f, 200.f}) {
    auto t = field::transmission(depth, 0, 0);
    std::array<float, 4> bands{t.x, t.y, t.z, t.w};
    constexpr double clear[]{.42, .20, .075, .032};
    for (int i = 0; i < 4; ++i)
      require(std::abs(bands[i] / std::exp(-depth * clear[i]) - 1.) < .10,
              "Four-band extinction");
  }
}
void seabedParity(const Surface &surface) {
  auto src = std::string("#version 460 core\n") + fieldHostGLSL +
             unfoldGLSL(field::terrainFieldGLSL()) + field::ecologyGLSL +
             R"GLSL(
    layout(local_size_x=32) in;
    layout(std430,binding=0) readonly buffer Coordinates { dvec4 positions[]; };
    layout(std430,binding=1) writeonly buffer Probes { vec4 samples[]; };
    void main() {
      uint i=gl_GlobalInvocationID.x;
      dvec3 p=positions[i].xyz;
      Ground g=ground(p,1.);
      vec3 up=vec3(p);
      EcoMarine m=evaluateMarine(up,up,float(positions[i].w),.35,.2,g.cover.y,g.trait.y,g.trait.w,.05);
      EcoReef r=evaluateReef(m,float(positions[i].w),.35,.6,g.cover.w);
      samples[3*i]=vec4(g.h,r.reef,r.kelp,r.vent);
      samples[3*i+1]=vec4(r.seagrass,r.sponge,r.ooze,r.nodule);
      samples[3*i+2]=vec4(r.cover,r.canopyHeight,m.light,m.energy);
    }
  )GLSL";
  Program probe(src.c_str());
  std::array<std::array<double, 4>, 128> points;
  for (size_t i = 0; i < points.size(); ++i) {
    double u = i % 2 ? 1. + 1.e-8 : 1. - 1.e-8;
    double v = double((i / 2) % 16) / 8. - .94;
    Axis n = cubeAxis(int((i / 32 + 1) % 6), u, v);
    points[i] = {n.x, n.y, n.z, i % 3 == 0 ? 12. : i % 3 == 1 ? 70. : 3100.};
  }
  std::array<std::array<float, 12>, 128> values;
  GLuint io[2];
  glCreateBuffers(2, io);
  glNamedBufferData(io[0], sizeof(points), points.data(), GL_STATIC_DRAW);
  glNamedBufferData(io[1], sizeof(values), nullptr, GL_STREAM_READ);
  surface.bindTerrainField(probe);
  for (int i = 0; i < 2; ++i)
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, i, io[i]);
  glDispatchCompute(4, 1, 1);
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
  glGetNamedBufferSubData(io[1], 0, sizeof(values), values.data());
  glDeleteBuffers(2, io);
  field::Ecology model;
  for (size_t i = 0; i < points.size(); ++i) {
    auto p = points[i];
    auto g = surface.field().terrain.ground({p[0], p[1], p[2]}, 1.);
    field::vec3 up{float(p[0]), float(p[1]), float(p[2])};
    auto m = model.evaluateMarine(up, up, float(p[3]), .35f, .2f, g.cover.y,
                                  g.trait.y, g.trait.w, .05f);
    auto r = model.evaluateReef(m, float(p[3]), .35f, .6f, g.cover.w);
    require(std::abs(values[i][0] - g.h) < .15f,
            "GPU terrain mismatch at face seam");
    float expected[] = {r.reef,         r.kelp,  r.vent,   r.seagrass,
                        r.sponge,       r.ooze,  r.nodule, r.cover,
                        r.canopyHeight, m.light, m.energy};
    for (int channel = 0; channel < 11; ++channel)
      require(std::abs(values[i][channel + 1] - expected[channel]) < .002f,
              "GPU marine guild mismatch");
  }
}
void fftOracle(const std::vector<ocean::Mode> &modes) {
  PlanetOcean gpu(&modes);
  constexpr double time = 7.341;
  gpu.evolve(time);
  std::vector<float> raw(256 * 256 * 4), motion(raw.size()), shape(raw.size());
  auto read = [&](GLuint tex, std::vector<float> &out) {
    glGetTextureSubImage(tex, 0, 0, 0, 0, 256, 256, 1, GL_RGBA, GL_FLOAT,
                         GLsizei(out.size() * sizeof(float)), out.data());
  };
  read(gpu.transformed(), raw);
  read(gpu.motion(), motion);
  read(gpu.shape(), shape);
  double sum = 0., error = 0., energy = 0.;
  for (size_t i = 0; i < modes.size(); ++i) {
    const auto &m = modes[i];
    energy += m.amplitude * m.amplitude * .5;
    for (size_t j = 0; j < i; ++j) {
      const auto &other = modes[j];
      if (m.ix == -other.ix && m.iy == -other.iy)
        energy +=
            m.amplitude * other.amplitude *
            std::cos(m.phase + other.phase - time * (m.omega + other.omega));
    }
  }
  for (int y = 0; y < 256; ++y)
    for (int x = 0; x < 256; ++x) {
      std::array<double, 6> ref{};
      for (auto &m : modes) {
        double phase =
            2 * pi * (m.ix * x + m.iy * y) / 256. + m.phase - m.omega * time;
        double c = m.amplitude * std::cos(phase),
               s = m.amplitude * std::sin(phase);
        double k = std::hypot(m.kx, m.ky), dx = m.kx / k, dy = m.ky / k;
        ref[0] += c;
        ref[1] -= ocean::chop * dx * s;
        ref[2] -= ocean::chop * dy * s;
        ref[3] += dx * c * m.omega;
        ref[4] += dy * c * m.omega;
        ref[5] += s * m.omega;
      }
      int i = 4 * (256 * y + x);
      for (int f = 0; f < 4; ++f)
        error += std::pow(raw[i + f] - ref[f], 2);
      sum += raw[i] * raw[i];
      require(std::abs(raw[i] - ref[0]) < .0001,
              "FP32 signed FFT frequency bin");
      require(std::abs(shape[i + 1] - ref[0]) < .003 &&
                  std::abs(motion[i + 2] - ref[4]) < .003 &&
                  std::abs(motion[i + 1] - ref[5]) < .003,
              "Packed shape and orbital velocity");
    }
  require(std::sqrt(error / sum) < 1.e-4,
          "Stockham vs direct DFT relative RMS");
  require(std::abs(sum / (256 * 256) - energy) < 1.e-5, "Parseval energy");
}
void projectedParity(const Geography *world = nullptr) {
  std::unique_ptr<ocean::SeaState> state;
  if (world)
    state = std::make_unique<ocean::SeaState>(*world);
  PlanetOcean oceanGPU;
  const double time = world ? ocean::Packet::proofTime : 17.287;
  ocean::Packet group(time);
  oceanGPU.evolve(time, state.get());
  // At the storm focus compare the complete projected GPU sea surface,
  // including the two moons, against the public inverse physics probe.
  auto system = world ? tides::heroMoons() : tides::noMoons();
  system.basins.clear(); // Offshore chart, no inlet boundary.
  tides::TideField tideField(system);
  tideField.advance(time);
  tides::TideGpu tideGpu;
  tideGpu.update(tideField, time);
  std::string source =
      std::string("#version 460 core\n") + ocean::chartSampling + tides::tideBlockGLSL + R"GLSL(
    layout(local_size_x=32) in;
    layout(std430,binding=6) readonly buffer Locations { dvec4 coords[]; };
    layout(std430,binding=7) writeonly buffer Results { vec4 results[]; };
    void main() {
      int i=int(gl_GlobalInvocationID.x);
      vec3 offset,lean,velocity;
      float height,compression;
      oceanField(coords[i].xyz,.5,offset,lean,height,compression,velocity);
      results[3*i]=vec4(offset,height+tideLevel(vec3(coords[i].xyz)));
      vec3 up=vec3(coords[i].xyz);
      velocity+=tideCurrent(up)+up*tideRate(up);
      results[3*i+1]=vec4(velocity,compression);
      results[3*i+2]=vec4(normalize(vec3(coords[i].xyz)-lean),1.);
    }
  )GLSL";
  Program probe(source.c_str());
  std::vector<std::array<double, 4>> locations;
  // Include survey/cube edges, polar chart transitions and ordinary ocean.
  for (int i = 0; i < 512; ++i) {
    Axis d;
    if (world)
      d = normalized(group.origin +
                     (group.along * ((ocean::random01(i) - .5) * 520.) +
                      group.across * ((ocean::random01(i + 37) - .5) * 380.)) *
                         (1. / radius));
    else if (i < 128)
      d = normalized({1, 1. + ((i % 2) - .5) * 1.e-8, (i / 2 - 32) / 32.});
    else {
      double z = 1. - 2. * (i - 128 + .5) / 384., r = std::sqrt(1 - z * z);
      d = {r * std::cos(i * 2.39996323), r * std::sin(i * 2.39996323), z};
    }
    locations.push_back({d.x, d.y, d.z, 0.});
  }
  std::vector<std::array<float, 4>> results(3 * locations.size());
  GLuint io[2];
  glCreateBuffers(2, io);
  glNamedBufferData(io[0], GLsizeiptr(locations.size() * sizeof(locations[0])),
                    locations.data(), GL_STATIC_DRAW);
  glNamedBufferData(io[1], GLsizeiptr(results.size() * sizeof(results[0])),
                    nullptr, GL_STREAM_READ);
  probe.use();
  probe.set("resolveWaves", 1.f);
  oceanGPU.bindField();
  oceanGPU.forcing(probe);
  for (int i = 0; i < 2; ++i)
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6 + i, io[i]);
  glDispatchCompute(GLuint(locations.size() / 32), 1, 1);
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
  glGetNamedBufferSubData(io[1], 0,
                          GLsizeiptr(results.size() * sizeof(results[0])),
                          results.data());
  glDeleteBuffers(2, io);
  double sum = 0., maximum = 0., velocityError = 0., normalError = 0.;
  for (size_t i = 0; i < locations.size(); ++i) {
    const auto &p = locations[i];
    Axis n{p[0], p[1], p[2]};
    const auto &r = results[3 * i];
    Axis surfacePosition = n * (radius + r[3]) + Axis{r[0], r[1], r[2]};
    auto physics = world ? sampleOcean(surfacePosition, time, *world, tideField, state.get())
                         : invertOcean(surfacePosition, time, 1.);
    double error = std::abs(physics.height - r[3]);
    const auto &v = results[3 * i + 1], &normal = results[3 * i + 2];
    Axis delta = physics.velocity - Axis{v[0], v[1], v[2]};
    velocityError += inner(delta, delta);
    normalError += std::pow(
        std::acos(std::clamp(
            inner(physics.normal, Axis{normal[0], normal[1], normal[2]}), -1.,
            1.)),
        2);
    sum += error * error;
    maximum = std::max(maximum, error);
    if (!world && i < 128 && (i & 1))
      require(std::abs(r[3] - results[3 * (i - 1)][3]) < .012, "GPU cube seam");
  }
  std::printf("GPU mesh vs inverse CPU probe RMS %.5f m, max %.5f m\n",
              std::sqrt(sum / locations.size()), maximum);
  std::printf("Orbital velocity RMS %.5f m/s, normal RMS %.3f degrees\n",
              std::sqrt(velocityError / locations.size()),
              180. / pi * std::sqrt(normalError / locations.size()));
  require(std::sqrt(velocityError / locations.size()) < .015 &&
              std::sqrt(normalError / locations.size()) < .09,
          "Spherical orbital velocity or surface normal disagrees");
  require(maximum < .001,
          "Spherical CPU/GPU wave disagreement");
}
// Exercise the fallback where a near-plane cut leaves no surface fragment.
// The full-size mask is compared against independent inverse CPU probes.
void crossingChecks(const Surface &globe) {
  const Geography &world = globe.field();
  tides::TideField tide(tides::singleMoon(), world, globe.tideGate());
  tides::TideGpu tideBuffer;
  PlanetWater water;
  PlanetOcean gpu;
  ocean::OceanEffects boundary;
  ocean::SeaState state(world);
  GLuint fbo;
  glCreateFramebuffers(1, &fbo);
  constexpr int width = 1920, height = 1080;
  int verified = 0, wrong = 0;
  double worst = 0.;
  for (int pose = 0; pose < 12; ++pose) {
    double time = ocean::Packet::proofTime + (pose / 4 - 1) * .75;
    ocean::Packet group(time);
    Axis pos = normalized(group.origin + (group.along * (-166. + pose * 16) +
                                          group.across * (130. - pose * 12)) *
                                             (1. / radius));
    tide.advance(time);
    tideBuffer.update(tide, time);
    // Install the same coastline atlas used by the production lens shader.
    RenderFrame distant;
    distant.eyeD = pos * (radius + 2000.);
    distant.time = time;
    water.step(distant, globe, 0.f, true, &tide);
    auto surface = sampleOcean(pos * radius, time, world, tide, &state);
    float clearance =
        std::array<float, 4>{-.24f, -.008f, .008f, .24f}[pose % 4];
    RenderFrame f;
    Axis bearing = normalized(group.along + group.across * (.18 * (pose - 5)));
    f.eyeD = pos * (radius + surface.height + clearance);
    f.forward = bearing.render();
    f.right = normalized(wedge(bearing, pos)).render();
    f.up = cross(f.right, f.forward);
    f.aspect = float(width) / height;
    f.nearZ = .06f;
    f.time = time;
    gpu.evolve(time, &state);
    boundary.prepare(
        f, width, height, clearance, float(surface.exposure), surface.material,
        true,
        [&](Program &p) {
          gpu.bindField();
          gpu.forcing(p);
        },
        &state, false, surface.tideOffset);
    boundary.finishMask(fbo, clearance, f, ShadowBindings{});
    std::vector<float> mask(width * height * 2);
    glGetTextureImage(boundary.waterMask(), 0, GL_RG, GL_FLOAT,
                      GLsizei(mask.size() * 4), mask.data());
    float tanY = std::tan(.5f * f.fov);
    for (int x = 55; x < width; x += 151) {
      // Locate the theoretical interface in this column, then test both
      // sides close enough to catch a second line or an inverted face rule.
      auto gap = [&](double y) {
        Axis ray =
            axis(f.forward) +
            axis(f.right) * ((2. * (x + .5) / width - 1.) * tanY * f.aspect) +
            axis(f.up) * ((2. * (y + .5) / height - 1.) * tanY);
        Axis near = f.eyeD + ray * f.nearZ;
        return std::sqrt(inner(near, near)) - radius -
               sampleOcean(near, time, world, tide, &state).height;
      };
      double low = 0., high = height - 1.;
      for (int k = 0; k < 12; ++k) {
        double mid = .5 * (low + high);
        if (gap(mid) > 0)
          high = mid;
        else
          low = mid;
      }
      for (int off : {-20, -5, -3, 3, 5, 20}) {
        int y = std::clamp(int(high) + off, 0, height - 1);
        double d = gap(y), px = std::abs(d) / (2. * f.nearZ * tanY / height);
        if (px <= 2.)
          continue;
        ++verified;
        if ((mask[(y * width + x) * 2] > .5) != (d < 0.)) {
          ++wrong;
          worst = std::max(worst, px);
          std::printf("pose %d x %d y %d cpu %.1f mask %.1f\n", pose, x, y, px,
                      mask[(y * width + x) * 2 + 1]);
        }
      }
    }
  }
  glDeleteFramebuffers(1, &fbo);
  std::printf("Waterline 12 poses: %d classifications, %d mismatches outside 2 "
              "px, worst %.1f px\n",
              verified, wrong, worst);
  require(verified > 600 && wrong == 0, "Lens patch vs CPU crossing");
}
void stormChecks(const Geography &world) {
  const double focus = ocean::Packet::proofTime;
  ocean::Packet group(focus);
  ocean::SeaState state(world);
  V3 wind = surfaceWind(group.origin.render(), focus);
  float speed = std::sqrt(dot(wind, wind));
  require(speed >= 25 && speed <= 38, "Eyewall U10 outside storm range");
  double mean = 0., square = 0.;
  for (int i = 0; i < 1200; ++i) {
    Axis p =
        normalized(group.origin +
                   (group.along * ((ocean::random01(i + 60) - .5) * 7000.) +
                    group.across * ((ocean::random01(i + 87) - .5) * 7000.)) *
                       (1. / radius));
    double h = ocean::field(p, focus, {}, {}, -1, &state).height;
    mean += h;
    square += h * h;
  }
  double hs = 4. * std::sqrt(square / 1200. - std::pow(mean / 1200., 2));
  double trough = 100., crest = -100., rise = 0.;
  for (int i = -32; i <= 12; ++i) {
    double h =
        sampleOcean(group.origin * radius, focus + i * .25, world, &state)
            .height;
    if (i <= -12)
      trough = std::min(trough, h);
    else
      crest = std::max(crest, h);
  }
  rise = crest - trough;
  std::printf("Storm U10 %.2f m/s, background Hs %.2f m; moored trough %.2f m, "
              "following crest %.2f m, wave %.2f m\n",
              speed, hs, trough, crest, rise);
  require(hs >= 8 && hs <= 12 && rise >= 18 && rise <= 30,
          "Storm energy or focused height");
  double low = 0, high = pi * .5;
  for (int i = 0; i < 24; ++i) {
    double angle = .5 * (low + high);
    if (field::waterFresnel(float(std::cos(angle)), 1.333f) == 1.f)
      high = angle;
    else
      low = angle;
  }
  std::printf("Critical angle %.3f degrees, window radius/depth %.4f\n",
              high * 180. / pi, std::tan(high));
  require(std::abs(high * 180. / pi - 48.6) < .1 &&
              std::abs(std::tan(high) - 1.134) < .005,
          "Snell window geometry");
}
void probes() {
  for (const auto &spectrum : ocean::modes()) {
    double sum = 0., square = 0.;
    for (int i = 0; i < 8192; ++i) {
      double x = ocean::random01(i) * 2048.,
             y = ocean::random01(i + 17011) * 2048.;
      double h = 0.;
      for (const auto &m : spectrum)
        h += m.amplitude *
             std::cos(m.kx * x + m.ky * y + m.phase - m.omega * i * .53);
      sum += h;
      square += h * h;
    }
    double hs = 4. * std::sqrt(square / 8192. - std::pow(sum / 8192., 2));
    double target = std::sqrt(7.2 * 7.2 + 2.9 * 2.9 + .70 * .70 + .085 * .085);
    require(std::abs(hs / target - 1.) < .05,
            "Realized significant wave height");
  }
  // Cross cube boundaries, an icosahedral vertex and poles with a 2 mm step.
  for (Axis q :
       {Axis{1, 1, 1}, Axis{1, 1, 0}, Axis{0, 0, 1}, Axis{-1, 1.61803399, 0}}) {
    q = normalized(q);
    Axis e = normalized(wedge(q, {.32, .1, .5}));
    auto a = sampleOcean((q - e * (.001 / radius)) * radius, 31);
    auto b = sampleOcean((q + e * (.001 / radius)) * radius, 31);
    require(std::abs(a.height - b.height) < .02 &&
                inner(a.normal, b.normal) > .97,
            "Chart seam in physics");
  }
  // Cross the compact support edge of a continuing icosahedral chart.
  const auto &chart = ocean::atlas().charts.at(137);
  Axis c = normalized({chart.center[0], chart.center[1], chart.center[2]});
  Axis tangent = normalized({chart.east[0], chart.east[1], chart.east[2]});
  double edge = 2. * std::asin(chart.center[3] / (2. * radius));
  auto surfaceAt = [&](double metres) {
    double angle = edge + metres / radius;
    return sampleOcean(
        (c * std::cos(angle) + tangent * std::sin(angle)) * radius, 39.);
  };
  auto left = surfaceAt(-.005), right = surfaceAt(.005);
  require(std::abs(left.height - right.height) < .015 &&
              inner(left.normal, right.normal) > .99,
          "Icosahedral chart support seam");
  Axis q = normalized({-.206043982, .497593412, .842583333}),
       e = normalized(wedge(q, {0, 0, 1}));
  auto f = ocean::field(q, 33);
  auto displaced = sampleOcean(q * radius + f.offset, 33);
  require(std::abs(displaced.height - f.height) < .015 &&
              inner(q, displaced.normal) > .5 &&
              inner(displaced.velocity - f.velocity,
                    displaced.velocity - f.velocity) < .02,
          "Inverse horizontal map");
  double aa = 0, bb = 0, ab = 0;
  for (int i = 0; i < 512; ++i) {
    Axis a = normalized(q + e * ((i * 19.7) / radius)),
         b = normalized(q + e * ((i * 19.7 + 131.) / radius));
    double x = ocean::field(a, 17, {}, {}, 2).height,
           y = ocean::field(b, 17, {}, {}, 2).height;
    aa += x * x;
    bb += y * y;
    ab += x * y;
  }
  std::printf("10 km chop transect, domain-shift correlation %.4f\n",
              ab / std::sqrt(aa * bb));
  require(std::abs(ab / std::sqrt(aa * bb)) < .15, "Repeating chop over 10 km");
  // A repeated FFT patch would be identical after a full domain translation.
  for (double shift : ocean::domains) {
    double diff = 0;
    for (int i = 0; i < 128; ++i) {
      Axis a = normalized(q + e * ((i * 73.) / radius)),
           b = normalized(q + e * ((i * 73. + shift) / radius));
      diff += std::abs(ocean::field(a, 17).height - ocean::field(b, 17).height);
    }
    require(diff / 128. > .12, "Periodic spherical composite");
  }
}
void filteredAntiTilingGuard() {
  PlanetOcean oceanGPU;
  oceanGPU.evolve(17.287);
  std::string oceanSrc = std::string("#version 460 core\n") +
                         ocean::chartSampling + R"GLSL(
    layout(local_size_x=32) in;
    layout(std430,binding=6) readonly buffer Locations { dvec4 coords[]; };
    layout(std430,binding=7) writeonly buffer Results { vec4 results[]; };
    uniform float testSpacing, testAcross;
    void main() {
      int i=int(gl_GlobalInvocationID.x);
      vec3 offset,lean,velocity;
      float crest,compression,lost;
      oceanSurface(coords[i].xyz,testSpacing,testAcross,vec4(1),true,
                   offset,lean,crest,compression,velocity,lost);
      results[i]=vec4(lean,lost);
    }
  )GLSL";
  Program probe(oceanSrc.c_str());
  const Axis origin = normalized({.62, .51, .59});
  const Axis east = normalized(wedge({0., 0., 1.}, origin));
  const Axis north = wedge(origin, east);
  constexpr double lags[3] = {26.4, 131.0, 630.0};
  constexpr int N = 64;
  std::vector<std::array<double, 4>> coords;
  coords.reserve(N * 4);
  for (int i = 0; i < N; ++i) {
    double u = (i * 47.3 - 1500.) / radius;
    double v = ((i % 13) * 89.7 - 540.) / radius;
    Axis base = normalized(origin + east * u + north * v);
    coords.push_back({base.x, base.y, base.z, 0.});
    for (double lag : lags) {
      Axis shifted = normalized(base + east * (lag / radius));
      coords.push_back({shifted.x, shifted.y, shifted.z, 0.});
    }
  }
  std::vector<std::array<float, 4>> midRes(coords.size()), highRes(coords.size());
  GLuint io[2];
  glCreateBuffers(2, io);
  glNamedBufferData(io[0], GLsizeiptr(coords.size() * sizeof(coords[0])),
                    coords.data(), GL_STATIC_DRAW);
  glNamedBufferData(io[1], GLsizeiptr(midRes.size() * sizeof(midRes[0])),
                    nullptr, GL_STREAM_READ);
  auto eval = [&](float spacing, float across,
                  std::vector<std::array<float, 4>> &out) {
    probe.use();
    probe.set("resolveWaves", 1.f);
    probe.set("bandSlope", .008f, .016f, .024f, .018f);
    probe.set("testSpacing", spacing);
    probe.set("testAcross", across);
    oceanGPU.bindField();
    oceanGPU.forcing(probe);
    for (int i = 0; i < 2; ++i)
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6 + i, io[i]);
    glDispatchCompute(GLuint(coords.size() / 32), 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetNamedBufferSubData(io[1], 0, GLsizeiptr(out.size() * sizeof(out[0])),
                            out.data());
  };
  eval(1.6f, .6f, midRes);
  eval(18.0f, 6.0f, highRes);
  glDeleteBuffers(2, io);
  double meanMidLost = 0., meanHighLost = 0.;
  for (size_t i = 0; i < coords.size(); ++i) {
    for (int c = 0; c < 4; ++c) {
      require(std::isfinite(midRes[i][c]) && std::isfinite(highRes[i][c]),
              "Filtered ocean anti-tiling produced non-finite value");
    }
    meanMidLost += midRes[i][3];
    meanHighLost += highRes[i][3];
  }
  meanMidLost /= double(coords.size());
  meanHighLost /= double(coords.size());
  require(meanMidLost > .0005 && meanHighLost > .008 &&
              meanHighLost > meanMidLost,
          "Filtered ocean roughness transfer across altitude failed");
  for (int l = 0; l < 3; ++l) {
    double dotAB = 0., normA = 0., normB = 0.;
    for (int i = 0; i < N; ++i) {
      const auto &a = highRes[i * 4];
      const auto &b = highRes[i * 4 + 1 + l];
      double ax = a[0] * east.x + a[1] * east.y + a[2] * east.z;
      double ay = a[0] * north.x + a[1] * north.y + a[2] * north.z;
      double bx = b[0] * east.x + b[1] * east.y + b[2] * east.z;
      double by = b[0] * north.x + b[1] * north.y + b[2] * north.z;
      dotAB += ax * bx + ay * by;
      normA += ax * ax + ay * ay;
      normB += bx * bx + by * by;
    }
    double corr = (normA > 1e-12 && normB > 1e-12)
                      ? dotAB / std::sqrt(normA * normB)
                      : 0.;
    require(std::abs(corr) < .38,
            "High-altitude filtered ocean still shows FFT tile-period correlation");
  }

  // Bilateral cloud-depth guard: keep foreground & orbital-limb rejection crisp
  // while tapering non-orbital planetary horizon depth steps cleanly to zero.
  std::string cloudSrc = std::string("#version 460 core\n") + airCommon +
                         weatherDepth + R"GLSL(
    layout(local_size_x=1) in;
    layout(std430,binding=7) writeonly buffer Out { vec4 outVal; };
    void main() {
      float mSky = depthMark(1e7);
      outVal = vec4(
        cloudDepthError(depthMark(3.0), mSky, log2(1.0 + 8.0)),
        cloudDepthError(depthMark(54.8), mSky, log2(1.0 + 48.0)),
        cloudDepthError(depthMark(35.0), mSky, log2(1.0 + 10.0)),
        cloudDepthError(depthMark(2200.0), mSky, log2(1.0 + 2150.0)));
    }
  )GLSL";
  Program cloudProbe(cloudSrc.c_str());
  GLuint outBuf = 0;
  glCreateBuffers(1, &outBuf);
  glNamedBufferData(outBuf, sizeof(float) * 4, nullptr, GL_STREAM_READ);
  float airOut[4]{}, orbOut[4]{};
  auto runCloud = [&](float eyeZKm, float dst[4]) {
    cloudProbe.use();
    cloudProbe.set("eyeKm", V3{0.f, 0.f, eyeZKm});
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, outBuf);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetNamedBufferSubData(outBuf, 0, sizeof(float) * 4, dst);
  };
  runCloud(602.5f, airOut);
  runCloud(1435.0f, orbOut);
  glDeleteBuffers(1, &outBuf);
  require(airOut[0] > 10.f, "Cloud bilateral depth lost foreground ridge rejection");
  require(airOut[1] < .01f, "Cloud bilateral depth must taper at non-orbital horizon");
  require(airOut[2] < .01f, "Cloud bilateral depth must taper behind foreground cloud");
  require(orbOut[3] > 10.f, "Cloud bilateral depth lost orbital planet limb rejection");
}
void oceanGatingChecks(Surface &surface, const tides::TideField &lunar) {
  auto makeFrame = [](const FlightFrame &cam, double time) {
    RenderFrame f{};
    f.eyeD = cam.radial * (radius + cam.altitude);
    f.eye = f.eyeD.render();
    f.forward = cam.forward();
    f.right = cam.right();
    f.up = cam.up();
    f.sun = sunDirection(time);
    f.fov = 1.f;
    f.aspect = 16.f / 9.f;
    f.nearZ = .1f;
    f.farZ = 1e6f;
    f.time = time;
    f.historyReset = true;
    return f;
  };
  // Orbit and low/underwater altitudes must always keep the planetary ocean eligible.
  RenderFrame dummyFrame{};
  require(surface.hasCoastVisible(dummyFrame, 60000.f, 35.f),
          "Orbit altitude must keep ocean visible");
  require(surface.hasCoastVisible(dummyFrame, 20.f, 35.f) &&
              surface.hasCoastVisible(dummyFrame, -5.f, 35.f),
          "Low/underwater altitude must keep ocean visible");

  // Coastal surf view must keep ocean visible and activate shallow-water simulation.
  FlightFrame coastCam;
  V3 coastDir = unit(V3{.661295438f, .749249692f, .036238696f});
  coastCam.place(coastDir, std::max(0., double(surface.ground(coastDir))) + 4.3,
                 {.713907594f, -.613910182f, -.336823747f}, -.26);
  RenderFrame coastFrame = makeFrame(coastCam, 1200.);
  surface.prepare(coastFrame, nullptr);
  require(surface.hasCoastVisible(coastFrame, float(coastCam.altitude), 35.f),
          "Coastal surf view must report coast visible");

  PlanetWater water;
  water.step(coastFrame, surface, 0.f, true, &lunar);
  require(water.active(),
          "Shallow-water solver must activate on coastal surf view");

  // Tide Gate view must keep ocean visible and activate shallow-water simulation.
  FlightFrame gateCam;
  V3 gateDir = unit(jungleRegion() + surface.tideGate().origin * (1.f / radius));
  gateCam.place(gateDir, std::max(0., double(surface.ground(gateDir))) + 18.,
                surface.tideGate().along, -.35);
  RenderFrame gateFrame = makeFrame(gateCam, 1200.);
  surface.prepare(gateFrame, nullptr);
  require(surface.hasCoastVisible(gateFrame, float(gateCam.altitude), 35.f),
          "Tide Gate view must report coast visible");
  water.step(gateFrame, surface, 0.f, true, &lunar);
  require(water.active(), "Shallow-water solver must activate at Tide Gate");

  // Dry inland jungle-floor view must keep the shallow-water solver asleep.
  FlightFrame jungleCam;
  flora::placeProof(jungleCam, surface, "jungle-floor");
  RenderFrame jungleFrame = makeFrame(jungleCam, 0.);
  water.step(jungleFrame, surface, 0.f, true, &lunar);
  require(!water.active(),
          "Shallow-water solver must stay asleep on dry inland jungle-floor");

  // High dry inland desert nadir view must cull planetary ocean and keep water asleep.
  FlightFrame desertCam;
  V3 dBase = desertRegion(), dEast = unit(cross({0, 0, 1}, dBase)),
     dNorth = cross(dBase, dEast);
  V3 dDir = unit(dBase + dEast * (-300.f / radius) + dNorth * (-2400.f / radius));
  double dGround = surface.ground(dDir);
  desertCam.place(dDir, dGround + 60., {0, 0, 1}, -1.55);
  RenderFrame desertFrame = makeFrame(desertCam, 0.);
  surface.prepare(desertFrame, nullptr);
  require(!surface.hasCoastVisible(desertFrame, float(desertCam.altitude), 35.f),
          "High dry inland desert nadir view should cull planetary ocean");
  water.step(desertFrame, surface, 0.f, true, &lunar);
  require(!water.active(),
          "Shallow-water solver must stay asleep in inland desert");
}
} // namespace
int main(int argc, char **argv) {
  try {
    require(argc == 2, "Missing surveyed relief");
    massif::load(argv[1]);
    watershed::Terrain survey;
    survey.bake();
    probes();
    coastalLaws();
    Display display;
    Options o;
    o.width = o.height = 64;
    o.capture = "hidden";
    display.open(o);
    Surface surface(survey);
    tides::TideField none(tides::noMoons());
    tides::TideGpu tideBuffer;
    none.advance(0.);
    tideBuffer.update(none, 0.);
    auto lunarSystem = tides::singleMoon();
    lunarSystem.basins.clear();
    tides::TideField lunar(lunarSystem, surface.field(), surface.tideGate());
    Axis oceanSite = ocean::Packet(ocean::Packet::proofTime).origin;
    double t = 1245.;
    auto tide = lunar.tide(oceanSite, t);
    auto incident = sampleOcean(oceanSite * radius, t, surface.field());
    auto moved = sampleOcean(oceanSite * radius, t, surface.field(), lunar);
    Axis error = moved.velocity - incident.velocity - tide.offshoreCurrent -
                 oceanSite * tide.rateMps;
    require(std::abs(moved.height - incident.height - tide.offsetM) < 1e-6 &&
                inner(error, error) < 1e-10 && std::abs(tide.offsetM) > .01,
            "CPU ocean probe follows lunar stage and current");
    geologyChecks(surface.field());
    seabedParity(surface);
    coastalReceiver();
    asyncCoast();
    swimmerSkin();
    double k = 2 * pi / 2048.;
    ocean::Mode wave{0, 5, -3, 5 * k, -3 * k, .9, 1.6, .21};
    fftOracle({wave});
    fftOracle({wave,
               {0, -5, 3, -5 * k, 3 * k, .9, .38, .14},
               {0, -2, -6, -2 * k, -6 * k, 1.3, .71, -.38}});
    projectedParity();
    stormChecks(surface.field());
    projectedParity(&surface.field());
    crossingChecks(surface);
    filteredAntiTilingGuard();
    oceanGatingChecks(surface, lunar);
    require(glGetError() == GL_NO_ERROR, "OpenGL error");
    std::puts("6,342 land probes, shelf profile, trench, optical bands, "
              "guilds, chart seams, inverse probes and GPU DFT passed");
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
