#pragma once
#include "planet_render_state.hpp"
#include "planet_weather_ledger.hpp"
#include "planet_weathering_archive.hpp"
#include "planet_weathering_shaders.hpp"
#include <deque>
#include <iostream>

namespace planet {
struct WeatheringBindings {
  GLuint state = 0, drift = 0, geom = 0, reach = 0, expect = 0, ledgerUBO = 0;
  GLuint columns = 0, drainage = 0;
  float cell[3][4]{}, bounds[3][4]{}, depth = 0;
  float recentDamp = 0, rainSinceDry = 0, dryingStreak = 0;
  int origin[3][2]{};
  V3 u{}, v{}, n{}, up{}, oldU{}, oldV{}, oldN{};
  GLuint seam = 0;
  float oldCell[3][4]{}, oldBounds[3][4]{}, oldDepth = 0, seamFade = 0;
  bool live = false;
  void bind(Program &p, GLuint grain) const {
    if (p.loc("weatherCell") < 0)
      return;
    p.set("weatherLive", live ? 1.f : 0.f);
    if (!live)
      return;
    glUniform4fv(p.loc("weatherCell"), 3, &cell[0][0]);
    glUniform4fv(p.loc("weatherBounds"), 3, &bounds[0][0]);
    glUniform2iv(p.loc("weatherOrigin"), 3, &origin[0][0]);
    p.set("weatherRecentDamp", recentDamp);
    p.set("weatherRainSinceDry", rainSinceDry);
    p.set("weatherDryingStreak", dryingStreak);
    p.set("seamFade", seamFade);
    if (seamFade > 0) {
      glUniform4fv(p.loc("oldCell"), 3, &oldCell[0][0]);
      glUniform4fv(p.loc("oldBounds"), 3, &oldBounds[0][0]);
      p.set("oldU", oldU);
      p.set("oldV", oldV);
      p.set("oldN", oldN);
      p.set("oldDepth", oldDepth);
      glBindTextureUnit(26, seam);
    }
    p.set("weatherU", u);
    p.set("weatherV", v);
    p.set("weatherN", n);
    p.set("weatherEyeUp", up);
    const float cos2 = std::max(.001f, 1.f - up.z * up.z);
    p.set("weatherClimateCentre", float(std::atan2(up.y, up.x) / (2 * pi) + .5),
          float(std::asin(std::clamp(up.z, -1.f, 1.f)) / pi + .5));
    p.set("weatherClimateJac",
          V3{float(-up.y / (2 * pi * cos2)), float(up.x / (2 * pi * cos2)),
             float(1. / (pi * std::sqrt(cos2)))});
    p.set("weatherDepth", depth);
    GLuint textures[]{state, drift, geom, reach, expect, grain};
    glBindTextures(20, 6, textures);
    glBindTextureUnit(32, columns);
    glBindTextureUnit(33, drainage);
    glBindBufferBase(GL_UNIFORM_BUFFER, 7, ledgerUBO);
  }
};
inline GLuint weatherTexture(GLenum target, GLenum format, int layers = 1,
                             int size = 256, int height = 0) {
  GLuint id = 0;
  glCreateTextures(target, 1, &id);
  if (target == GL_TEXTURE_2D_ARRAY)
    glTextureStorage3D(id, 1, format, size, size, layers);
  else
    glTextureStorage2D(id, 1, format, size, height ? height : size);
  GLint filter = format == GL_R16UI || format == GL_R32UI ||
                         format == GL_DEPTH_COMPONENT32F ||
                         format == GL_DEPTH24_STENCIL8
                     ? GL_NEAREST
                     : GL_LINEAR;
  glTextureParameteri(id, GL_TEXTURE_MIN_FILTER, filter);
  glTextureParameteri(id, GL_TEXTURE_MAG_FILTER, filter);
  glTextureParameteri(id, GL_TEXTURE_WRAP_S, GL_REPEAT);
  glTextureParameteri(id, GL_TEXTURE_WRAP_T, GL_REPEAT);
  return id;
}

class ObstacleRaster {
  GLuint fbo = 0;

public:
  GLuint top = 0, kind = 0;
  ObstacleRaster() {
    glCreateFramebuffers(1, &fbo);
    glNamedFramebufferDrawBuffer(fbo, GL_NONE);
    glNamedFramebufferReadBuffer(fbo, GL_NONE);
    top = weatherTexture(GL_TEXTURE_2D, GL_DEPTH24_STENCIL8);
    glGenTextures(1, &kind);
    glTextureView(kind, GL_TEXTURE_2D, top, GL_DEPTH24_STENCIL8, 0, 1, 0, 1);
    glTextureParameteri(kind, GL_DEPTH_STENCIL_TEXTURE_MODE, GL_STENCIL_INDEX);
    glTextureParameteri(kind, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteri(kind, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  }
  ~ObstacleRaster() {
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &top);
    glDeleteTextures(1, &kind);
  }
  template <class Draw, class Store>
  void capture(const Matrix &vp, int level, Draw &draw,
               const std::vector<std::array<int, 4>> &strips, Store store) {
    GLint previous, view[4], func, clip, origin;
    GLboolean mask;
    bool depth = glIsEnabled(GL_DEPTH_TEST), cull = glIsEnabled(GL_CULL_FACE);
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &previous);
    glGetIntegerv(GL_VIEWPORT, view);
    glGetIntegerv(GL_DEPTH_FUNC, &func);
    glGetBooleanv(GL_DEPTH_WRITEMASK, &mask);
    glGetIntegerv(GL_CLIP_DEPTH_MODE, &clip);
    glGetIntegerv(GL_CLIP_ORIGIN, &origin);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo);
    glViewport(0, 0, 256, 256);
    glClipControl(GL_LOWER_LEFT, GL_ZERO_TO_ONE);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);
    glDisable(GL_CULL_FACE);
    glStencilMask(255);
    glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
    glNamedFramebufferTexture(fbo, GL_DEPTH_STENCIL_ATTACHMENT, top, 0);
    glEnable(GL_SCISSOR_TEST);
    for (const auto &r : strips) {
      glScissor(r[0], r[1], r[2], r[3]);
      for (bool terrain : {true, false}) {
        if (terrain)
          glDisable(GL_STENCIL_TEST);
        else
          glEnable(GL_STENCIL_TEST);
        glClearBufferfi(GL_DEPTH_STENCIL, 0, 1.f, 0);
        draw(vp, level, terrain);
        store(r, terrain);
      }
    }
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_STENCIL_TEST);
    glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
    glStencilFunc(GL_ALWAYS, 0, 255);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, previous);
    glViewport(view[0], view[1], view[2], view[3]);
    glClipControl(origin, clip);
    glDepthFunc(func);
    glDepthMask(mask);
    if (!depth)
      glDisable(GL_DEPTH_TEST);
    if (cull)
      glEnable(GL_CULL_FACE);
    else
      glDisable(GL_CULL_FACE);
  }
};

class WeatheringField {
  using Rect = weathering::Rect;
  weathering::WeatherArchive archive;
  uint64_t voxelRevision = 0;
  using Patch = weathering::SavedWeather::Patch;
  // One sheet holds every rectangle captured from a level in one frame, a
  // texel per cell. The patches made from it share it through
  // WeatherPixels::device. Layer 0 of `state` is the weather state and layer 1
  // its checkpoint. Level 2 has no runoff.
  struct DeviceSheet {
    GLuint state = 0, drift = 0, runoff = 0;
    ~DeviceSheet() {
      GLuint ids[]{state, drift, runoff};
      glDeleteTextures(3, ids);
    }
  };
  struct Restored {
    uint64_t stamp;
    Patch patch;
    double checkpointFrom = std::numeric_limits<double>::infinity();
  };
  struct Level : weathering::ObstacleWindow {
    Rect valid{}, visible{};
    std::deque<Rect> pending;
    bool hadRunoff = false;
    std::vector<Restored> restored;
  };
  Level levels[3];
  WeatheringBindings b;
  ObstacleRaster raster;
  Program integrate{weatherIntegrateSource.c_str()},
      runoff{weatherRunoffSource.c_str()},
      geometry{weatherGeometrySource.c_str()},
      flood{weatherJumpFloodSource.c_str()};
  GLuint base = 0, seeds[2]{}, heights = 0, closedGrime = 0;
  GLuint runoffSource = 0;
  Program storeHeight{weatherHeightSource.c_str()},
      resolveReach{weatherReachSource.c_str()};
  WeatherChart chart{{0, 1, 0}};
  WeatherChart oldChart{{0, 1, 0}};
  int oldOrigin[3][2]{}, seamFrames = 0;
  Program snapshot{weatherSeamSource.c_str()};
  uint64_t revision = ~uint64_t(0);
  double previousTime = -1e30, previousEpoch = -1e30;
  uint64_t uploadedGeneration = 0;
  GLint maxSheetSide = 0;
  WeatherLedgerBlock uploaded{};
  bool initialized = false;
  double lastProfileTime = -1e30;
  enum class Transfer { capture, restore, replay, replayAfterRain };
  // Copies one rectangle between the weather textures and a sheet whose
  // corner for `storage` is (sheetX, sheetY). Both directions are copies from
  // texture to texture, which run on the GPU in command order: neither waits
  // for the frames queued before it. A pixel buffer does not give that on
  // every driver. On Mesa the first copy of each batch, into the buffer or
  // out of it, waited until the GPU had caught up: 50 to 65 ms for a capture
  // and 20 ms for each replay frame on a moving coast.
  void transferWeather(int level, Rect cells, Rect storage,
                       const DeviceSheet &sheet, int sheetX, int sheetY,
                       Transfer mode) {
    bool upload = mode != Transfer::capture;
    bool dated = mode == Transfer::replay || mode == Transfer::replayAfterRain;
    // The copies must see what the dispatches before them stored.
    glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT |
                    GL_FRAMEBUFFER_BARRIER_BIT);
    auto transfer = [&](GLuint field, GLuint saved, int layer) {
      weathering::torusPieces(cells, [&](int x, int y, int tx, int ty, int w, int h) {
        int sx = sheetX + x - storage.x, sy = sheetY + y - storage.y;
        if (upload)
          glCopyImageSubData(saved, GL_TEXTURE_2D_ARRAY, 0, sx, sy, layer, field,
                             GL_TEXTURE_2D_ARRAY, 0, tx, ty, level, w, h, 1);
        else
          glCopyImageSubData(field, GL_TEXTURE_2D_ARRAY, 0, tx, ty, level, saved,
                             GL_TEXTURE_2D_ARRAY, 0, sx, sy, layer, w, h, 1);
      });
    };
    transfer(dated ? base : b.state, sheet.state, 0);
    if (!dated)
      transfer(base, sheet.state, 1);
    transfer(b.drift, sheet.drift, 0);
    if (mode != Transfer::replayAfterRain && sheet.runoff)
      transfer(closedGrime, sheet.runoff, 0);
  }
  static GLuint sheetTexture(GLenum format, std::array<int, 2> size, int layers) {
    GLuint id = 0;
    glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &id);
    glTextureStorage3D(id, 1, format, size[0], size[1], layers);
    glTextureParameteri(id, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteri(id, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    return id;
  }
  // Captures every queued rectangle onto new sheets. The texels stay on the
  // GPU until a replay copies them back, so a capture never waits for the
  // frames the GPU still has queued, however many edit footprints leave.
  struct Capture {
    Rect cells;
    weathering::WeatherPixels *pixels;
  };
  void capture(int level, const std::vector<Capture> &queue) {
    if (queue.empty())
      return;
    if (!maxSheetSide)
      glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maxSheetSide);
    std::vector<Rect> rects;
    for (const auto &q : queue)
      rects.push_back(q.cells);
    auto packing = weathering::packSheets(rects, maxSheetSide);
    std::vector<std::shared_ptr<DeviceSheet>> sheets;
    for (auto size : packing.sizes) {
      auto &sheet = sheets.emplace_back(std::make_shared<DeviceSheet>());
      sheet->state = sheetTexture(GL_RGBA16F, size, 2);
      sheet->drift = sheetTexture(GL_RG8_SNORM, size, 1);
      if (level < 2)
        sheet->runoff = sheetTexture(GL_RG8, size, 1);
    }
    for (size_t i = 0; i < queue.size(); ++i) {
      const auto &q = queue[i];
      const auto &at = packing.places[i];
      transferWeather(level, q.cells, q.cells, *sheets[size_t(at.sheet)], at.x, at.y,
                      Transfer::capture);
      q.pixels->device = sheets[size_t(at.sheet)];
      q.pixels->deviceX = at.x;
      q.pixels->deviceY = at.y;
    }
  }
  // Copies a patch's saved texels back over `cells`.
  void replayWeather(int level, Rect cells, const Patch &patch, Transfer mode) {
    const auto &sheet = *std::static_pointer_cast<DeviceSheet>(patch.pixels->device);
    transferWeather(level, cells, patch.storage, sheet, patch.pixels->deviceX,
                    patch.pixels->deviceY, mode);
  }
  static void schedule(Level &l, Rect old) {
    Rect target{l.x - 128, l.y - 128, 256, 256}, v = overlap(old, target);
    l.pending.clear();
    l.valid = v;
    auto add = [&](Rect r) {
      if (r.w && r.h)
        l.pending.push_back(r);
    };
    if (!v.w || !v.h) {
      l.valid = {target.x, target.y, 256, 0};
      add(target);
      return;
    }
    add({target.x, v.y, v.x - target.x, v.h});
    add({v.x + v.w, v.y, target.x + 256 - v.x - v.w, v.h});
    add({target.x, target.y, 256, v.y - target.y});
    add({target.x, v.y + v.h, 256, target.y + 256 - v.y - v.h});
  }
  template <class Surface>
  void init(const Surface &surface, const MoistureSource &source) {
    auto array = [](GLenum fmt) {
      return weatherTexture(GL_TEXTURE_2D_ARRAY, fmt, 3);
    };
    b.state = array(GL_RGBA16F);
    base = array(GL_RGBA16F);
    b.drift = array(GL_RG8_SNORM);
    heights = array(GL_R32UI);
    b.columns = heights;
    closedGrime = weatherTexture(GL_TEXTURE_2D_ARRAY, GL_RG8, 2);
    b.drainage = closedGrime;
    runoffSource = weatherTexture(GL_TEXTURE_2D, GL_RG8);
    glClearTexImage(b.state, 0, GL_RGBA, GL_FLOAT, nullptr);
    glClearTexImage(closedGrime, 0, GL_RG, GL_UNSIGNED_BYTE, nullptr);
    b.geom = array(GL_RGBA8);
    b.reach = weatherTexture(GL_TEXTURE_2D, GL_RG16F);
    for (auto &s : seeds)
      s = weatherTexture(GL_TEXTURE_2D, GL_R16UI);
    constexpr int nx = 96, ny = 48;
    b.expect = weatherTexture(GL_TEXTURE_2D, GL_RGBA16F, 1, nx, ny);
    glTextureParameteri(b.expect, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    // Hardware bilinear filtering interpolates the original climate samples.
    WeatherClimate climate(source);
    std::array<std::future<std::vector<std::array<float, 4>>>, 8> jobs;
    for (int k = 0; k < 8; k++)
      jobs[k] = std::async(std::launch::async, [&, k] {
        std::vector<std::array<float, 4>> rows;
        for (int y = k * ny / 8; y < (k + 1) * ny / 8; y++)
          for (int x = 0; x < nx; x++) {
            double lat = ((y + .5) / ny - .5) * pi,
                   lon = ((x + .5) / nx - .5) * 2 * pi;
            V3 up{float(cos(lat) * cos(lon)), float(cos(lat) * sin(lon)),
                  float(sin(lat))};
            auto province = surface.province(up);
            rows.push_back(climate.at(up, province.wet, province.dry));
          }
        return rows;
      });
    std::vector<std::array<float, 4>> grid;
    for (auto &job : jobs) {
      auto rows = job.get();
      grid.insert(grid.end(), rows.begin(), rows.end());
    }
    glTextureSubImage2D(b.expect, 0, 0, 0, nx, ny, GL_RGBA, GL_FLOAT,
                        grid.data());
    glCreateBuffers(1, &b.ledgerUBO);
    glNamedBufferStorage(b.ledgerUBO, sizeof(WeatherLedgerBlock), nullptr,
                         GL_DYNAMIC_STORAGE_BIT);
    initialized = true;
  }

  void routeRain(int l, int firstX, int firstY, V3 metric,
                 const WeatherLedger &ledger, int event, double sampleTime,
                 bool firstEvent) {
    // Replay the source on the complete, unwrapped catchment. A donor up to
    // 24 cells away can lie outside the strip that just became visible.
    integrate.use();
    integrate.set("rainEvent", event);
    integrate.set("now", float(sampleTime - ledger.epoch));
    glUniform2i(integrate.loc("firstCell"), firstX, firstY);
    glUniform2i(integrate.loc("extent"), 256, 256);
    GLuint sources[]{b.geom, b.reach, b.expect, heights};
    glBindTextures(0, 4, sources);
    glBindImageTexture(3, runoffSource, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RG8);
    glDispatchCompute(32, 32, 1);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                    GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

    runoff.use();
    runoff.set("level", l);
    runoff.set("metric", metric);
    runoff.set("firstEvent", int(firstEvent));
    runoff.set("closedEvent", int(event < ledger.open));
    glUniform2i(runoff.loc("firstCell"), firstX, firstY);
    GLuint inputs[]{heights, b.geom, runoffSource};
    glBindTextures(0, 3, inputs);
    for (int i = 0; i < 2; ++i)
      glBindImageTexture(i, seeds[i], 0, GL_FALSE, 0, GL_READ_WRITE, GL_R16UI);
    glBindImageTexture(3, b.state, 0, GL_TRUE, 0, GL_READ_WRITE, GL_RGBA16F);
    glBindImageTexture(4, closedGrime, 0, GL_TRUE, 0, GL_READ_WRITE, GL_RG8);
    for (int phase = 0; phase < 3; ++phase) {
      runoff.set("phase", phase);
      glDispatchCompute(16, 16, 1);
      glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                      GL_TEXTURE_FETCH_BARRIER_BIT);
    }
  }

public:
  MoistureSource moisture;
  bool profile = false;
  ~WeatheringField() {
    GLuint ids[]{b.state, base,        b.drift,     b.geom,
                 b.reach, b.expect,    seeds[0],    seeds[1],
                 heights, closedGrime, runoffSource};
    glDeleteTextures(GLsizei(std::size(ids)), ids);
    glDeleteTextures(1, &b.seam);
    glDeleteBuffers(1, &b.ledgerUBO);
  }
  const WeatheringBindings &bindings() const { return b; }
  size_t storageBytes() const {
    size_t bytes = 0;
    for (GLuint id :
         {b.state, base, b.drift, heights, b.geom, b.reach, seeds[0], seeds[1],
          raster.top, b.expect, b.seam, closedGrime, runoffSource}) {
      if (!id)
        continue;
      auto get = [id](GLenum name) {
        GLint value = 0;
        glGetTextureLevelParameteriv(id, 0, name, &value);
        return size_t(value);
      };
      size_t bits = 0;
      for (auto name : {GL_TEXTURE_RED_SIZE, GL_TEXTURE_GREEN_SIZE,
                        GL_TEXTURE_BLUE_SIZE, GL_TEXTURE_ALPHA_SIZE,
                        GL_TEXTURE_DEPTH_SIZE, GL_TEXTURE_STENCIL_SIZE})
        bits += get(name);
      bytes += get(GL_TEXTURE_WIDTH) * get(GL_TEXTURE_HEIGHT) *
               get(GL_TEXTURE_DEPTH) * bits / 8;
    }
    GLint64 ledgerBytes = 0;
    glGetNamedBufferParameteri64v(b.ledgerUBO, GL_BUFFER_SIZE, &ledgerBytes);
    return bytes + size_t(ledgerBytes);
  }
  // The persistent height layers need foliage only on a changed chart,
  // entering strip or changed geometry. Predict the very same raster work
  // before filling the shared foliage indirect bins.
  unsigned obstacleLayers(Axis eye, uint64_t geometryRevision) const {
    if (!b.live || geometryRevision != revision) return 7u;
    WeatherChart next = chart.holds(eye) ? chart : WeatherChart(eye);
    auto m = next.metres(eye);
    unsigned mask = 0;
    for (int l = 0; l < 3; ++l) {
      if (levels[l].needsRaster(weathering::ObstacleWindow::at(next.face, m, l), false))
        mask |= 1u << l;
    }
    return mask;
  }
  void rasterObstacles(
      const std::function<void(const Matrix &, int, bool)> &casters) {
    drawCasters = casters;
  }
  template <class Surface>
  void follow(const RenderFrame &f, const Surface &surface,
              const WeatherLedger &ledger, uint64_t geometryRevision,
              double now, const PlanetVoxels &voxels,
              const WeatherScript *script = nullptr) {
    if (!initialized)
      init(surface, moisture);
    GLuint timers[2]{};
    bool cold = !b.live;
    if (profile) {
      glGenQueries(2, timers);
      glQueryCounter(timers[0], GL_TIMESTAMP);
    }
    WeatherChart next = b.live && chart.holds(f.eyeD) ? chart : WeatherChart(f.eyeD);
    if (b.live && chart.face != next.face &&
        dot(b.up, normalized(f.eyeD).render()) > .98f) {
      if (!b.seam)
        b.seam = weatherTexture(GL_TEXTURE_2D_ARRAY, GL_RGBA16F, 9, 64);
      oldChart = chart;
      std::memcpy(oldOrigin, b.origin, sizeof(oldOrigin));
      std::memcpy(b.oldBounds, b.bounds, sizeof(b.bounds));
      std::memcpy(b.oldCell, b.cell, sizeof(b.cell));
      snapshot.use();
      GLuint sources[]{b.state, b.geom, b.drift, b.reach, closedGrime};
      glBindTextures(0, 5, sources);
      glBindImageTexture(0, b.seam, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA16F);
      glDispatchCompute(8, 8, 3);
      glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
      seamFrames = 8;
    }
    b.seamFade = float(seamFrames) / 8;
    if (seamFrames) {
      auto m = oldChart.metres(f.eyeD);
      b.oldU = (oldChart.u - oldChart.n * (m[0] / radius)).render();
      b.oldV = (oldChart.v - oldChart.n * (m[1] / radius)).render();
      b.oldN = oldChart.n.render();
      b.oldDepth = float(inner(f.eyeD, oldChart.n));
      for (int i = 0; i < 3; i++)
        for (int k = 0; k < 2; k++)
          b.oldCell[i][k] =
              float(m[k] / weathering::cellSize[i] - oldOrigin[i][k]);
      --seamFrames;
    } else if (b.seam) {
      glDeleteTextures(1, &b.seam);
      b.seam = 0;
    }
    WeatherChart departing = chart;
    if (voxelRevision != voxels.revision())
      archive.forgetRemoved(voxels.edits());
    chart = next;
    auto m = chart.metres(f.eyeD);
    Axis up = normalized(f.eyeD);
    Axis u = chart.u - chart.n * (m[0] / radius),
         v = chart.v - chart.n * (m[1] / radius);
    b.depth = float(inner(f.eyeD, chart.n));
    b.u = u.render();
    b.v = v.render();
    b.n = chart.n.render();
    b.up = up.render();
    b.live = true;
    const auto &terrain = surface.field().terrain;
    auto climate = surface.province(b.up);
    field::vec3 w =
        weathering::math::windAt({b.up.x, b.up.y, b.up.z}, terrain.windMain,
                                 terrain.windCross, climate.dry);
    V3 wind{w.x, w.y, w.z};
    bool openWeatherChanged = false, rainRemoved = false;
    bool rewound = now < previousTime;
    if (rewound)
      archive.rewind(now);
    bool changed = rewound;
    if (ledger.generation != uploadedGeneration) {
      b.recentDamp = ledger.recentDamp;
      b.rainSinceDry = ledger.rainSinceDry;
      b.dryingStreak = ledger.dryingStreak;
      changed |= previousEpoch != ledger.epoch ||
                 ledger.open != uploaded.meta[1] ||
                 std::memcmp(uploaded.seg.data(), ledger.block.seg.data(),
                             ledger.open * sizeof(WeatherSegment)) != 0;
      if (ledger.open >= 0) {
        const auto &current = ledger.segments()[ledger.open];
        const auto &prior = uploaded.seg[ledger.open];
        rainRemoved = prior.span[2] > 0 && current.span[2] <= 0;
        openWeatherChanged = current.span[2] != prior.span[2] ||
                             current.span[3] != prior.span[3] ||
                             current.front != prior.front ||
                             current.wind != prior.wind;
      }
      glNamedBufferSubData(b.ledgerUBO, 0, sizeof(ledger.block), &ledger.block);
      uploaded = ledger.block;
      uploadedGeneration = ledger.generation;
      previousEpoch = ledger.epoch;
    }
    // Runoff shares the ledger's two-second sampling cadence. Anchoring to
    // absolute time makes a seek and a continuous visit select the same dose.
    double runoffTime = std::floor(now / 2.) * 2.;
    bool runoffTick = runoffTime != std::floor(previousTime / 2.) * 2.;
    std::array<int, 6> rainHistory{};
    int historyCount = 0;
    for (int i = ledger.open - 1; i >= 0 && historyCount < 6; --i)
      if (ledger.segments()[i].span[2] > 0)
        rainHistory[historyCount++] = i;
    bool raining =
        ledger.open >= 0 && ledger.segments()[ledger.open].span[2] > 0;
    struct ReplayWindow {
      WeatherLedgerBlock block;
      double epoch;
    };
    std::map<double, ReplayWindow> missingHistory;
    double ledgerBegin = ledger.epoch + ledger.segments()[0].span[0];
    double openBegin = ledger.epoch + ledger.segments()[ledger.open].span[0];
    bool rolled = false;
    int resets = 0, replays = 0;
    for (int l = 0; l < 3; l++) {
      float cell = weathering::cellSize[l];
      Level &level = levels[l];
      auto window = weathering::ObstacleWindow::at(chart.face, m, l);
      int cx = window.x, cy = window.y;
      bool levelsFaceChanged = level.face != chart.face;
      bool reset = levelsFaceChanged || geometryRevision != revision;
      bool roll = level.needsRaster(window, geometryRevision != revision);
      rolled |= roll;
      resets += reset;
      int dx = cx - level.x, dy = cy - level.y;
      if (roll && !rewound && !voxels.edits().empty() && level.face >= 0) {
        Rect retained =
            reset ? Rect{} : Rect{cx - 128, cy - 128, 256, 256};
        std::vector<Capture> leaving;
        auto remember = [&](Rect old) {
          archive.remember(voxels.edits(), voxelRevision, departing, l, old,
                           retained, previousTime,
                           [&](Rect r, weathering::WeatherPixels &pixels) {
                             leaving.push_back({r, &pixels});
                           });
        };
        remember(level.valid);
        weathering::outside(level.visible, level.valid, remember);
        capture(l, leaving);
      }
      if (!level.restored.empty() &&
          (roll || rewound || voxelRevision != voxels.revision())) {
        auto &active = level.restored;
        active.erase(
            std::remove_if(
                active.begin(), active.end(),
                [&](Restored &entry) {
                  auto &p = entry.patch;
                  p.cells = overlap(p.cells, {cx - 128, cy - 128, 256, 256});
                  if (reset || p.time > now || p.cells.empty())
                    return true;
                  if (voxelRevision == voxels.revision())
                    return false;
                  const auto &edits = voxels.edits();
                  auto found =
                      std::lower_bound(edits.begin(), edits.end(), entry.stamp,
                                       [](const auto &e, uint64_t stamp) {
                                         return e.stamp < stamp;
                                       });
                  return found == edits.end() || found->stamp != entry.stamp;
                }),
            active.end());
      }
      level.x = cx;
      level.y = cy;
      level.face = chart.face;
      if (roll || changed) {
        level.visible = overlap(level.visible, {cx - 128, cy - 128, 256, 256});
        if (reset && (levelsFaceChanged || !level.visible.w))
          level.visible = {};
        schedule(level, (reset || changed) ? Rect{} : level.valid);
      }
      int firstX = cx - 128, firstY = cy - 128;
      b.origin[l][0] = cx;
      b.origin[l][1] = cy;
      b.cell[l][0] = float(m[0] / cell - cx);
      b.cell[l][1] = float(m[1] / cell - cy);
      b.cell[l][2] = float(weathering::torus(cx));
      b.cell[l][3] = float(weathering::torus(cy));
      if (roll) {
        Axis dir = cubeAxis(chart.face, cx * double(cell) / radius,
                            cy * double(cell) / radius);
        Axis ground = dir * (radius + surface.province(dir.render()).h);
        // Orthographic depth is local plumb height. XY are the two cube-chart
        // derivatives, so the caster and receiver share their lattice.
        double jac = radius / inner(ground, chart.n);
        Axis ex = (chart.u - chart.n * (cx * double(cell) / radius)) *
                  (jac / (128 * cell));
        Axis ey = (chart.v - chart.n * (cy * double(cell) / radius)) *
                  (jac / (128 * cell));
        Axis ez = dir * (-1. / 8192.), shift = f.eyeD - ground;
        Matrix vp{{float(ex.x), float(ey.x), float(ez.x), 0, float(ex.y),
                   float(ey.y), float(ez.y), 0, float(ex.z), float(ey.z),
                   float(ez.z), 0, float(inner(ex, shift)),
                   float(inner(ey, shift)), float(.5 + inner(ez, shift)), 1}};
        std::vector<std::array<int, 4>> strips;
        if (reset || std::abs(dx) >= 256 || std::abs(dy) >= 256)
          strips.push_back({0, 0, 256, 256});
        else {
          if (dx)
            strips.push_back({dx > 0 ? 256 - dx : 0, 0, std::abs(dx), 256});
          if (dy)
            strips.push_back({std::max(-dx, 0), dy > 0 ? 256 - dy : 0,
                              256 - std::abs(dx), std::abs(dy)});
        }
        auto store = [&](const std::array<int, 4> &r, bool terrain) {
          storeHeight.use();
          storeHeight.set("datum", surface.province(dir.render()).h);
          storeHeight.set("level", l);
          storeHeight.set("terrain", int(terrain));
          glUniform2i(storeHeight.loc("offset"), r[0], r[1]);
          glUniform2i(storeHeight.loc("extent"), r[2], r[3]);
          glUniform2i(storeHeight.loc("firstCell"), firstX, firstY);
          glBindImageTexture(0, heights, 0, GL_TRUE, 0, GL_READ_WRITE,
                             GL_R32UI);
          glBindTextureUnit(0, raster.top);
          glBindTextureUnit(1, raster.kind);
          glDispatchCompute((r[2] + 7) / 8, (r[3] + 7) / 8, 1);
          glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                          GL_TEXTURE_FETCH_BARRIER_BIT);
        };
        if (drawCasters)
          raster.capture(vp, l, drawCasters, strips, store);
        glBindTextureUnit(0, heights);
        geometry.use();
        geometry.set("level", l);
        glBindTextureUnit(2, surface.tiles().farHeight());
        geometry.set("farHeight", 2);
        geometry.set("cell", cell);
        geometry.set("datum", surface.province(dir.render()).h);
        geometry.set("faceN", b.n);
        geometry.set("faceU", chart.u.render());
        geometry.set("faceV", chart.v.render());
        glUniform2i(geometry.loc("firstCell"), firstX, firstY);
        float mx = float(cell / (jac * std::sqrt(inner(u, u)))),
              my = float(cell / (jac * std::sqrt(inner(v, v))));
        geometry.set("metres", mx, my);
        geometry.set("wind", dot(wind, unit(b.u)), dot(wind, unit(b.v)));
        glBindImageTexture(0, b.geom, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA8);
        glBindImageTexture(1, seeds[0], 0, GL_FALSE, 0, GL_WRITE_ONLY,
                           GL_R16UI);
        glDispatchCompute(32, 32, 1);
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                        GL_TEXTURE_FETCH_BARRIER_BIT);
        if (l == 0) {
          flood.use();
          flood.set("metres", mx, my);

          int src = 0;
          for (int stride = 128; stride; stride /= 2) {
            flood.set("stride", stride);
            glBindImageTexture(0, seeds[src], 0, GL_FALSE, 0, GL_READ_ONLY,
                               GL_R16UI);
            glBindImageTexture(1, seeds[1 - src], 0, GL_FALSE, 0, GL_WRITE_ONLY,
                               GL_R16UI);
            glDispatchCompute(32, 32, 1);
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                            GL_TEXTURE_FETCH_BARRIER_BIT);
            src = 1 - src;
          }
          resolveReach.use();
          glUniform2i(resolveReach.loc("firstCell"), firstX, firstY);
          resolveReach.set("metres", mx, my);
          glBindImageTexture(0, seeds[src], 0, GL_FALSE, 0, GL_READ_ONLY,
                             GL_R16UI);
          glBindImageTexture(1, b.reach, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                             GL_RG16F);
          glDispatchCompute(32, 32, 1);
          glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                          GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        }
      }
      Axis centre = cubeAxis(chart.face, cx * double(cell) / radius,
                             cy * double(cell) / radius);
      Axis du = chart.u - centre * inner(chart.u, centre);
      Axis dv = chart.v - centre * inner(chart.v, centre);
      double spacing = cell * inner(centre, chart.n);
      V3 metric{float(inner(du, du) * spacing * spacing),
                float(inner(dv, dv) * spacing * spacing),
                float(inner(du, dv) * spacing * spacing)};
      bool hasRunoff = l < 2 && (historyCount || raining);
      integrate.use();
      integrate.set("rainEvent", -1);
      integrate.set("keepGrime", int(hasRunoff));
      integrate.set("metric", metric);
      glUniform2i(integrate.loc("windowMin"), firstX, firstY);
      integrate.set("cell", cell);
      integrate.set("level", l);
      integrate.set("faceN", b.n);
      integrate.set("faceU", chart.u.render());
      integrate.set("faceV", chart.v.render());
      integrate.set("dry", climate.dry);
      integrate.set("prevailing", wind);
      integrate.set("now", float(now - ledger.epoch));
      glBindTextureUnit(0, b.geom);
      glBindTextureUnit(1, b.reach);
      glBindTextureUnit(2, b.expect);
      glBindTextureUnit(3, heights);
      glBindBufferBase(GL_UNIFORM_BUFFER, 7, b.ledgerUBO);
      glBindImageTexture(0, b.state, 0, GL_TRUE, 0, GL_READ_WRITE, GL_RGBA16F);
      glBindImageTexture(1, b.drift, 0, GL_TRUE, 0, GL_WRITE_ONLY,
                         GL_RG8_SNORM);
      glBindImageTexture(2, base, 0, GL_TRUE, 0, GL_READ_WRITE, GL_RGBA16F);
      glBindImageTexture(4, closedGrime, 0, GL_TRUE, 0, GL_READ_WRITE, GL_RG8);

      auto dispatch = [&](Rect r, int seed) {
        if (r.w <= 0 || r.h <= 0)
          return;
        integrate.set("reseed", seed);
        glUniform2i(integrate.loc("firstCell"), r.x, r.y);
        glUniform2i(integrate.loc("extent"), r.w, r.h);
        glDispatchCompute((r.w + 7) / 8, (r.h + 7) / 8, 1);
      };
      if (now != previousTime || openWeatherChanged)
        dispatch(level.valid, 0);
      bool seeded = !level.pending.empty();
      int budget = 256 * weathering::stripRows;
      while (!level.pending.empty()) {
        Rect &r = level.pending.front();
        Rect strip = r, &a = level.valid;
        // Grow a rectangle by complete columns on its sides, complete rows
        // at its ends. Its bounding box therefore contains only seeded cells.
        bool column = r.y == a.y && r.h == a.h && a.h > 0 &&
                      (r.x + r.w == a.x || a.x + a.w == r.x);
        if (column) {
          strip.w = std::min(r.w, budget / r.h);
          if (!strip.w)
            break;
          if (r.x + r.w == a.x)
            strip.x = r.x + r.w - strip.w;
          else
            r.x += strip.w;
          r.w -= strip.w;
        } else {
          strip.h = std::min(r.h, budget / r.w);
          if (!strip.h)
            break;
          if (r.y + r.h == a.y)
            strip.y = r.y + r.h - strip.h;
          else
            r.y += strip.h;
          r.h -= strip.h;
        }
        dispatch(strip, 1);
        budget -= strip.w * strip.h;
        int x = std::min(a.x, strip.x), y = std::min(a.y, strip.y);
        a = {x, y, std::max(a.x + a.w, strip.x + strip.w) - x,
             std::max(a.y + a.h, strip.y + strip.h) - y};
        if (!r.w || !r.h)
          level.pending.pop_front();
      }
      bool replay = roll || changed || rainRemoved || !level.hadRunoff;
      if (hasRunoff &&
          (replay || (raining && (runoffTick || openWeatherChanged)))) {
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        if (replay) {
          for (int i = historyCount - 1; i >= 0; --i)
            routeRain(l, firstX, firstY, metric, ledger, rainHistory[i],
                      runoffTime, i == historyCount - 1);
        }
        if (raining)
          routeRain(l, firstX, firstY, metric, ledger, ledger.open, runoffTime,
                    replay && historyCount == 0);
      } else if (!hasRunoff && level.hadRunoff) {
        glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
        glClearTexSubImage(closedGrime, 0, 0, 0, l, 256, 256, 1, GL_RG,
                           GL_UNSIGNED_BYTE, nullptr);
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        dispatch({firstX, firstY, 256, 256}, -1);
      }
      if (seeded && !archive.empty())
        archive.restore(chart.face, l, level.valid,
                        [&](uint64_t stamp, Patch p) {
                          level.restored.push_back({stamp, std::move(p)});
                        });
      if (!level.restored.empty() &&
          (seeded || roll || changed || now != previousTime ||
           openWeatherChanged)) {
        // Runoff temporarily uses these same texture and image units. The
        // sparse replay uses the same rates, heights and geometry as the main
        // field.
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                        GL_TEXTURE_FETCH_BARRIER_BIT);
        integrate.use();
        integrate.set("rainEvent", -1);
        integrate.set("now", float(now - ledger.epoch));
        GLuint sources[]{b.geom, b.reach, b.expect, heights};
        glBindTextures(0, 4, sources);
        glBindImageTexture(0, b.state, 0, GL_TRUE, 0, GL_READ_WRITE,
                           GL_RGBA16F);
        glBindImageTexture(1, b.drift, 0, GL_TRUE, 0, GL_READ_WRITE,
                           GL_RG8_SNORM);
        glBindImageTexture(2, base, 0, GL_TRUE, 0, GL_READ_WRITE, GL_RGBA16F);
        for (auto &entry : level.restored) {
          auto &p = entry.patch;
          Rect r = overlap(p.cells, level.valid);
          if (r.empty())
            continue;
          if (now == p.time) {
            replayWeather(l, r, p, Transfer::restore);
            entry.checkpointFrom = std::numeric_limits<double>::infinity();
            continue;
          }
          double checkpointFrom = std::max(p.time, openBegin);
          if (entry.checkpointFrom == checkpointFrom && !seeded && !roll &&
              !changed && !openWeatherChanged && !(hasRunoff && runoffTick)) {
            // The main integration already used our checkpoint. A sample
            // taken inside the current open segment has a later start time.
            if (p.time > openBegin) {
              integrate.set("resumeFrom", float(p.time - ledger.epoch));
              dispatch(r, 3);
            }
            continue;
          }
          bool newerRain = false;
          for (int i = 0; i < ledger.count; ++i) {
            const auto &s = ledger.segments()[i].span;
            newerRain |=
                s[2] > 0 &&
                (i == ledger.open ? now : ledger.epoch + s[1]) > p.time;
          }
          ++replays;
          replayWeather(l, r, p, newerRain ? Transfer::replayAfterRain : Transfer::replay);
          double from = p.time;
          int mode = 2;
          // For gaps longer than the resident 36 h, reconstruct the missing
          // forecast windows before replaying the currently bound ledger.
          while (from < ledgerBegin) {
            double end = std::min(from + WeatherLedger::history, ledgerBegin);
            auto [it, fresh] = missingHistory.try_emplace(end);
            auto &past = it->second;
            if (fresh) {
              WeatherLedger historical;
              historical.build(end, up, moisture, script, climate.wet,
                               climate.dry);
              past = {historical.block, historical.epoch};
            }
            glNamedBufferSubData(b.ledgerUBO, 0, sizeof(past.block),
                                 &past.block);
            integrate.set("resumeFrom", float(from - past.epoch));
            integrate.set("now", float(end - past.epoch));
            dispatch(r, mode);
            glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
            from = end;
            mode = 4;
          }
          if (mode == 4) {
            glNamedBufferSubData(b.ledgerUBO, 0, sizeof(ledger.block),
                                 &ledger.block);
            integrate.set("now", float(now - ledger.epoch));
          }
          integrate.set("resumeFrom", float(from - ledger.epoch));
          dispatch(r, mode);
          glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
          entry.checkpointFrom = checkpointFrom;
          if (mode == 4 && r.w == p.cells.w && r.h == p.cells.h) {
            // Collapse a completed multi-window catch-up. Subsequent ledger
            // revisions can start here instead of replaying the whole absence.
            p.pixels = std::make_shared<weathering::WeatherPixels>();
            capture(l, {{r, p.pixels.get()}});
            p.storage = r;
            p.time = now;
            entry.checkpointFrom = std::numeric_limits<double>::infinity();
          }
        }
      }
      level.hadRunoff = hasRunoff;
      if (level.pending.empty() ||
          level.visible.w * level.visible.h < level.valid.w * level.valid.h)
        level.visible = level.valid;
      const Rect &a = level.visible;
      b.bounds[l][0] = float(a.x - cx);
      b.bounds[l][1] = float(a.y - cy);
      b.bounds[l][2] = float(a.x + a.w - cx);
      b.bounds[l][3] = float(a.y + a.h - cy);
    }
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                    GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                    GL_TEXTURE_UPDATE_BARRIER_BIT);
    voxelRevision = voxels.revision();
    revision = geometryRevision;
    previousTime = now;
    if (profile) {
      glQueryCounter(timers[1], GL_TIMESTAMP);
      GLuint64 a, btime;
      glGetQueryObjectui64v(timers[0], GL_QUERY_RESULT, &a);
      glGetQueryObjectui64v(timers[1], GL_QUERY_RESULT, &btime);
      std::cerr << "weather GPU "
                << (cold                     ? "cold"
                    : rolled                 ? "roll"
                    : now != lastProfileTime ? "advance"
                                             : "steady")
                << " " << (btime - a) * 1e-6 << " ms, " << storageBytes()
                << " bytes, " << resets << " levels reset, " << replays
                << " patches replayed\n";
      lastProfileTime = now;
      glDeleteQueries(2, timers);
    }
  }
private:
  template <size_t N>
  std::array<float, N> sampleTexel(GLuint texture, GLenum format, Axis d,
                                   int level) const {
    std::array<float, N> out{};
    if (level < 0 || level >= weathering::levels ||
        !chart.holds(d))
      return out;
    auto m = chart.metres(d);
    int x = int(std::floor(m[0] / weathering::cellSize[level]));
    int y = int(std::floor(m[1] / weathering::cellSize[level]));
    if (!overlap(levels[level].valid, {x, y, 1, 1}).empty())
      glGetTextureSubImage(texture, 0, weathering::torus(x), weathering::torus(y),
                           level, 1, 1, 1, format, GL_FLOAT, sizeof(out), out.data());
    return out;
  }

public:
  std::array<float, 4> geometryProbe(Axis d) const {
    return sampleTexel<4>(b.geom, GL_RGBA, d, 0);
  }
  float channelProbe(Axis d) const {
    return sampleTexel<2>(closedGrime, GL_RG, d, 0)[1];
  }
  std::array<float, 4> probe(Axis d, int level) const {
    return sampleTexel<4>(b.state, GL_RGBA, d, level);
  }

private:
  std::function<void(const Matrix &, int, bool)> drawCasters;
};
} // namespace planet
