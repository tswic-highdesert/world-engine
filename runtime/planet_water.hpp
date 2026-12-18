#pragma once
#include "creek_surface.hpp"
#include "planet_surface.hpp"
#include "planet_water_shaders.hpp"
#include "planet_coastal_probes.hpp"
#include "planet_ocean.hpp"
#include <cassert>
#include <optional>
#include <random>

namespace planet {
// The shallow-water grid itself: a window of side x side cells that rolls
// over a fixed lattice. Textures are addressed modulo the side, so a move
// rewrites only the strips that came into the window. The owner supplies the
// bed through `waterBed` in the seed shader.
class WaterGrid {
public:
  static constexpr int side = 512, mask = side - 1;
  static constexpr float tick = 1.f / 60, deepest = 9.f, manning = .030f;
  struct Force {
    float currentX = 0, currentZ = 0; // grade that drives the reach
    float windX = 0, windZ = 0;       // surface stress over density, m2/s2
    float tideStage = 0, tideSlopeX = 0, tideSlopeZ = 0;
    std::array<float, 2> basinStage{}, offshoreVelocity{};
    std::array<float, 4> inletVelocity{}; // both basin currents, in grid axes
    float maxTide = 0, inletFraction = 0;
    float swell = 1;                  // 0 calm, 1 open water
    GLuint incidentStage = 0, incidentMotion = 0;
    float seconds = 0;                // drives the pockets of entrained air
  };

private:
  Program admit{admitSource.c_str()};
  std::vector<std::array<int, 4>> newStrips;
  Program stepper, publisher{waterPublishSource.c_str()},
      striker{waterImpulseSource.c_str()}, listener{waterListenSource.c_str()};
  std::unique_ptr<Program> seeder;
  GLuint state[2]{}, bed[2]{}, shown[2]{}, wetAge[2]{};
  GLuint inletBed = 0, budget = 0, heard = 0;
  int current = 0, bedNow = 0;
  int originX = 0, originZ = 0, anchorX = 0, anchorZ = 0;
  float cellSize = .7f;
  double clock = 0, publishedAt = 0;
  std::vector<std::array<float, 4>> strikes;
  std::vector<std::array<float, 2>> impulses;

  static void sampling(GLuint id, GLint filter) {
    glTextureParameteri(id, GL_TEXTURE_MIN_FILTER, filter);
    glTextureParameteri(id, GL_TEXTURE_MAG_FILTER, filter);
    glTextureParameteri(id, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTextureParameteri(id, GL_TEXTURE_WRAP_T, GL_REPEAT);
  }
  void lattice(Program &p) {
    p.use();
    glUniform2i(p.loc("gridOrigin"), originX, originZ);
    p.set("cell", cellSize);
    p.set("deepest", deepest);
  }
  void bindTide(Program &p, const Force &force) const {
    glUniform2i(p.loc("anchor"), anchorX, anchorZ);
    p.set("tideTarget",
          V3{force.tideStage, force.tideSlopeX, force.tideSlopeZ});
    p.set("basinTarget", force.basinStage[0], force.basinStage[1]);
    p.set("offshoreVelocity", force.offshoreVelocity[0],
          force.offshoreVelocity[1]);
    glUniform4fv(p.loc("inletVelocity"), 1, force.inletVelocity.data());
    p.set("inletFraction", force.inletFraction);
    p.set("tidalBoundary", int(force.maxTide > 0));
  }
  static void settle() {
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                    GL_TEXTURE_FETCH_BARRIER_BIT);
  }
  template <class Bind>
  void fill(int x, int z, int w, int h, int stateTo, int bedTo, bool carry,
            int oldOriginX, int oldOriginZ, int oldAnchorX, int oldAnchorZ,
            float oldCell, const Force &force, Bind &&bind) {
    if (w <= 0 || h <= 0)
      return;
    lattice(*seeder);
    bind(*seeder);
    glUniform2i(seeder->loc("rectOrigin"), x, z);
    glUniform2i(seeder->loc("rectSize"), w, h);
    bindTide(*seeder, force);
    glUniform2i(seeder->loc("oldOrigin"), oldOriginX, oldOriginZ);
    glUniform2i(seeder->loc("oldAnchor"), oldAnchorX, oldAnchorZ);
    seeder->set("oldCell", oldCell);
    seeder->set("manning", manning);
    seeder->set("current", force.currentX, force.currentZ);
    seeder->set("carry", int(carry));
    seeder->set("bedOnly", 0);
    glBindTextureUnit(6, state[current]);
    glBindTextureUnit(7, bed[bedNow]);
    glBindTextureUnit(8, wetAge[bedNow]);
    glBindImageTexture(3, inletBed, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RG16F);
    glBindImageTexture(2, wetAge[bedTo], 0, GL_FALSE, 0, GL_WRITE_ONLY,
                       GL_R16F);
    glBindImageTexture(0, bed[bedTo], 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
    glBindImageTexture(1, state[stateTo], 0, GL_FALSE, 0, GL_WRITE_ONLY,
                       GL_RGBA32F);
    glDispatchCompute((w + 7) / 8, (h + 7) / 8, 1);
    settle();
  }
  void strike() {
    if (strikes.empty())
      return;
    lattice(striker);
    glBindImageTexture(0, state[current], 0, GL_FALSE, 0, GL_READ_WRITE,
                       GL_RGBA32F);
    for (size_t first = 0; first < strikes.size(); first += 16) {
      int count = int(std::min<size_t>(16, strikes.size() - first));
      glUniform4fv(striker.loc("impulses[0]"), count, strikes[first].data());
      glUniform2fv(striker.loc("discharge[0]"), count, impulses[first].data());
      striker.set("strikeCount", count);
      int x = side, z = side, right = 0, top = 0;
      for (int j = 0; j < count; ++j) {
        const auto &h = strikes[first + j];
        x = std::min(x, int(std::floor(h[0] - h[2])));
        z = std::min(z, int(std::floor(h[1] - h[2])));
        right = std::max(right, int(std::ceil(h[0] + h[2])));
        top = std::max(top, int(std::ceil(h[1] + h[2])));
      }
      glUniform2i(striker.loc("strikeOrigin"), x, z);
      glDispatchCompute((right - x + 15) / 16, (top - z + 15) / 16, 1);
      settle();
    }
    strikes.clear();
    impulses.clear();
  }

public:
  explicit WaterGrid(const std::string &provider, bool auditFlux = false)
      : stepper((auditFlux ? std::string(waterStepSource)
                                 .insert(waterStepSource.find('\n') + 1,
                                         "#define WATER_FLUX_AUDIT 1\n")
                           : waterStepSource)
                    .c_str()),
        seeder(buildProgram("water-seed.comp", waterSeedSource(provider))) {
    glCreateTextures(GL_TEXTURE_2D, 2, state);
    glCreateTextures(GL_TEXTURE_2D, 2, bed);
    glCreateTextures(GL_TEXTURE_2D, 2, shown);
    glCreateTextures(GL_TEXTURE_2D, 2, wetAge);
    glCreateTextures(GL_TEXTURE_2D, 1, &heard);
    const float dry[4]{1, 0, 0, 0}, none[4]{};
    for (int i = 0; i < 2; ++i) {
      glTextureStorage2D(state[i], 1, GL_RGBA32F, side, side);
      glTextureStorage2D(bed[i], 1, GL_RGBA32F, side, side);
      glTextureStorage2D(shown[i], 1, GL_RGBA16F, side, side);
      glClearTexImage(state[i], 0, GL_RGBA, GL_FLOAT, none);
      glClearTexImage(bed[i], 0, GL_RGBA, GL_FLOAT, dry);
      glClearTexImage(shown[i], 0, GL_RGBA, GL_FLOAT, none);
      sampling(state[i], GL_LINEAR);
      sampling(bed[i], GL_NEAREST);
      sampling(shown[i], GL_LINEAR);
      glTextureStorage2D(wetAge[i], 1, GL_R16F, side, side);
      sampling(wetAge[i], GL_LINEAR);
    }
    glCreateTextures(GL_TEXTURE_2D, 1, &inletBed);
    glTextureStorage2D(inletBed, 1, GL_RG16F, side, side);
    sampling(inletBed, GL_NEAREST);
    if (auditFlux) {
      glCreateTextures(GL_TEXTURE_2D, 1, &budget);
      glTextureStorage2D(budget, 1, GL_RGBA32F, side, side);
      glClearTexImage(budget, 0, GL_RGBA, GL_FLOAT, none);
    }
    glTextureStorage2D(heard, 1, GL_RGBA32F, 8, 8);
    sampling(heard, GL_NEAREST);
  }
  WaterGrid(const WaterGrid &) = delete;
  ~WaterGrid() {
    glDeleteTextures(2, state);
    glDeleteTextures(2, bed);
    glDeleteTextures(2, shown);
    glDeleteTextures(2, wetAge);
    glDeleteTextures(1, &inletBed);
    glDeleteTextures(1, &budget);
    glDeleteTextures(1, &heard);
  }
  float cell() const { return cellSize; }
  int cornerX() const { return originX; }
  int cornerZ() const { return originZ; }
  int anchorCellX() const { return anchorX; }
  int anchorCellZ() const { return anchorZ; }
  double seconds() const { return clock; }
  GLuint surfaceTexture() const { return shown[0]; }
  GLuint bedTexture() const { return bed[bedNow]; }
  GLuint stateTexture() const { return state[current]; }
  GLuint shapeTexture() const { return shown[1]; }
  GLuint budgetTexture() const { return budget; }
  GLuint ageTexture() const { return wetAge[bedNow]; }
  GLuint heardTexture() const { return heard; }

  // Lay the whole window afresh with its corner and anchor on these lattice
  // cells. Given `carried`, the new anchor in the cells of the grid being
  // replaced, that grid's water is resampled into the new one wherever the
  // two overlap.
  template <class Bind>
  void seed(int cornerX, int cornerZ, int anchorCellX, int anchorCellZ,
            float metres, const std::array<int, 2> *carried, const Force &force,
            Bind &&bind) {
    bool carry = carried != nullptr;
    int oldX = originX, oldZ = originZ, oldAX = carry ? (*carried)[0] : 0,
        oldAZ = carry ? (*carried)[1] : 0;
    float oldCell = cellSize;
    originX = cornerX;
    originZ = cornerZ;
    anchorX = anchorCellX;
    anchorZ = anchorCellZ;
    cellSize = metres;
    strikes.clear();
    impulses.clear();
    newStrips.clear();
    if (!carry)
      newStrips.push_back({0, 0, side, side});
    fill(0, 0, side, side, 1 - current, 1 - bedNow, carry, oldX, oldZ, oldAX,
         oldAZ, oldCell, force, bind);
    current ^= 1;
    bedNow ^= 1;
    if (!carry)
      clock = publishedAt = 0;
  }
  // Move the window. Cells that stay keep their water; the strips that come
  // in are laid from the bed. The anchor is the owner's to move with it.
  template <class Bind>
  void roll(int cornerX, int cornerZ, int anchorCellX, int anchorCellZ,
            const Force &force, Bind &&bind) {
    int dx = cornerX - originX, dz = cornerZ - originZ;
    originX = cornerX;
    originZ = cornerZ;
    anchorX = anchorCellX;
    anchorZ = anchorCellZ;
    newStrips.clear();
    auto lay = [&](int x, int z, int w, int h) {
      newStrips.push_back({x, z, w, h});
      fill(x, z, w, h, current, bedNow, false, 0, 0, 0, 0, cellSize, force,
           bind);
    };
    if (std::abs(dx) >= side || std::abs(dz) >= side) {
      lay(0, 0, side, side);
      return;
    }
    if (dx > 0)
      lay(side - dx, 0, dx, side);
    else if (dx < 0)
      lay(0, 0, -dx, side);
    if (dz > 0)
      lay(0, side - dz, side, dz);
    else if (dz < 0)
      lay(0, 0, side, -dz);
  }
  template <class Bind>
  void refreshBed(int x, int z, int w, int h, Bind &&bind) {
    if (w <= 0 || h <= 0)
      return;
    lattice(*seeder);
    bind(*seeder);
    glUniform2i(seeder->loc("rectOrigin"), x, z);
    glUniform2i(seeder->loc("rectSize"), w, h);
    glUniform2i(seeder->loc("anchor"), anchorX, anchorZ);
    seeder->set("bedOnly", 1);
    glBindImageTexture(3, inletBed, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RG16F);
    glBindImageTexture(0, bed[bedNow], 0, GL_FALSE, 0, GL_READ_WRITE,
                       GL_RGBA32F);
    glBindImageTexture(1, state[current], 0, GL_FALSE, 0, GL_READ_WRITE,
                       GL_RGBA32F);
    glDispatchCompute((w + 7) / 8, (h + 7) / 8, 1);
    settle();
  }
  // Transfer only the rectangle covering an edited site. The live lattice
  // wraps, whereas archived rows are contiguous and independent of the GPU.
  using Pixel = std::array<float, 4>;
  struct Rect {
    int x = 0, z = 0, w = 0, h = 0;
    bool contains(int i, int j) const {
      return i >= x && j >= z && i < x + w && j < z + h;
    }
    bool contains(Rect r) const {
      return contains(r.x, r.z) && contains(r.x + r.w - 1, r.z + r.h - 1);
    }
  };
  void patch(GLuint tex, Rect r, std::vector<Pixel> &pixels,
             bool write = false) const {
    glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
    pixels.resize(size_t(r.w) * r.h);
    GLenum row = write ? GL_UNPACK_ROW_LENGTH : GL_PACK_ROW_LENGTH;
    GLint old;
    glGetIntegerv(row, &old);
    glPixelStorei(row, r.w);
    for (int j = 0; j < r.h;) {
      int tz = (r.z + j) & mask, h = std::min(r.h - j, side - tz);
      for (int i = 0; i < r.w;) {
        int tx = (r.x + i) & mask, w = std::min(r.w - i, side - tx);
        size_t offset = size_t(j) * r.w + i;
        if (write)
          glTextureSubImage2D(tex, 0, tx, tz, w, h, GL_RGBA, GL_FLOAT,
                              pixels.data() + offset);
        else
          glGetTextureSubImage(
              tex, 0, tx, tz, 0, w, h, 1, GL_RGBA, GL_FLOAT,
              GLsizei((pixels.size() - offset) * sizeof(Pixel)),
              pixels.data() + offset);
        i += w;
      }
      j += h;
    }
    glPixelStorei(row, old);
  }
  // A contact at this window cell: an expanding ring and a patch of foam.
  void impulse(float cellX, float cellZ, float radiusCells, float speed,
               std::array<float, 2> momentum = {}) {
    if (strikes.size() < 256) {
      impulses.push_back(momentum);
      strikes.push_back(
          {cellX, cellZ, std::clamp(radiusCells, 1.5f, 16.f), speed});
    }
  }
  void exchangePortal(PlanetVoxels::Cavity &c, int x, int z, float plane) {
    if (!c.vented && !(c.hasPortal && c.submerged))
      return;
    Rect rect{x, z, 1, 1};
    std::vector<Pixel> fluid, ground;
    patch(stateTexture(), rect, fluid);
    patch(bedTexture(), rect, ground);
    float depth = fluid[0][0];
    double area = double(cellSize) * cellSize;
    double stage = std::max(-deepest, ground[0][0]) + double(depth) + plane;
    double dv = c.exchange(stage, depth * area, area, tick);
    if (dv == 0.)
      return;
    float next = std::max(0.f, float(depth - dv / area));
    // Retain velocity on withdrawal. Account for the depth actually
    // representable in the GPU cell on both sides of the portal.
    if (next < depth && depth > 1e-6f) {
      fluid[0][1] *= next / depth;
      fluid[0][2] *= next / depth;
    }
    fluid[0][0] = next;
    patch(stateTexture(), rect, fluid, true);
    c.volume += double(depth - next) * area;
  }
  void initializeIncident(GLuint stage) {
    if (stage && !newStrips.empty()) {
      lattice(admit);
      glBindTextureUnit(27, stage);
      glBindTextureUnit(1, bed[bedNow]);
      glBindImageTexture(0, state[current], 0, GL_FALSE, 0, GL_WRITE_ONLY,
                         GL_RGBA32F);
      for (auto r : newStrips) {
        glUniform4iv(admit.loc("rect"), 1, r.data());
        glDispatchCompute((r[2] + 7) / 8, (r[3] + 7) / 8, 1);
        settle();
      }
    }
    newStrips.clear();
  }
  void advance(int ticks, const Force &force) {
    if (ticks <= 0)
      return;
    // The wave speed over the deepest water the solver admits, plus the
    // fastest current, crosses under half a cell in one of these steps.
    int substeps = cellSize < 1.3f ? 2 : 1;
    float dt = tick / substeps;
    assert(dt <= .45f * cellSize /
                     (6.f + std::sqrt(world.gravity * (deepest + force.maxTide))));
    lattice(stepper);
    bindTide(stepper, force);
    glBindTextureUnit(9, inletBed);
    if (budget)
      glBindImageTexture(3, budget, 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA32F);
    stepper.set("hasIncident", int(force.incidentStage != 0));
    glBindTextureUnit(27, force.incidentStage);
    glBindTextureUnit(28, force.incidentMotion);
    stepper.set("dt", dt);
    stepper.set("manning", manning);
    stepper.set("speedLimit", 6.f);
    stepper.set("current", force.currentX, force.currentZ);
    stepper.set("windDrag", force.windX, force.windZ);
    glBindTextureUnit(1, bed[bedNow]);
    constexpr float turns[2][2] = {{15, 7}, {9, -13}};
    for (int i = 0; i < ticks; ++i) {
      strike();
      stepper.use();
      for (int s = 0; s < substeps; ++s) {
        float waves[8];
        for (int k = 0; k < 2; ++k) {
          double wavenumber =
              2 * pi * std::hypot(turns[k][0], turns[k][1]) / (side * cellSize);
          waves[k * 4] = turns[k][0];
          waves[k * 4 + 1] = turns[k][1];
          waves[k * 4 + 2] = float(std::fmod(
              wavenumber * std::sqrt(world.seed.surfaceGravity * deepest) * clock, 2 * pi));
          waves[k * 4 + 3] = (force.incidentStage ? 0.f : force.swell) *
                             (k ? .0030f : .0042f) * float(wavenumber);
        }
        glUniform4fv(stepper.loc("swell[0]"), 2, waves);
        stepper.set("seconds", force.seconds + float(clock));
        glBindTextureUnit(0, state[current]);
        glBindImageTexture(0, state[1 - current], 0, GL_FALSE, 0, GL_WRITE_ONLY,
                           GL_RGBA32F);
        glDispatchCompute(side / 8, side / 8, 1);
        settle();
        current ^= 1;
        clock += dt;
      }
    }
  }
  // Refresh the textures the surface shaders read.
  void publish() {
    strike();
    lattice(publisher);
    publisher.set("ageClock", float(std::fmod(clock, 32768.)));
    publisher.set("ageStep", float(clock - publishedAt));
    publishedAt = clock;
    glBindImageTexture(2, wetAge[bedNow], 0, GL_FALSE, 0, GL_READ_WRITE,
                       GL_R16F);
    glBindTextureUnit(0, state[current]);
    glBindTextureUnit(1, bed[bedNow]);
    for (int i = 0; i < 2; ++i)
      glBindImageTexture(i, shown[i], 0, GL_FALSE, 0, GL_WRITE_ONLY,
                         GL_RGBA16F);
    glDispatchCompute(side / 8, side / 8, 1);
    settle();
  }
  // Sum what an ear at this window cell hears into the 8 x 8 texture.
  void listen(float cellX, float cellZ, float above, float rightX,
              float rightZ, float reach) {
    lattice(listener);
    listener.set("ear", V3{cellX, cellZ, above});
    listener.set("rightAxis", rightX, rightZ);
    listener.set("spacing", 2 * reach / 64 / cellSize);
    listener.set("reach", reach);
    glBindTextureUnit(0, state[current]);
    glBindTextureUnit(2, shown[0]);
    glBindTextureUnit(3, shown[1]);
    glBindImageTexture(0, heard, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
    glDispatchCompute(1, 1, 1);
    settle();
  }
  // Depth, discharge east and north, and foam of every cell, row by row of
  // the texture. Waits for the GPU: for tests and studies only.
  std::vector<float> readState() const {
    std::vector<float> cells(size_t(side) * side * 4);
    glGetTextureImage(state[current], 0, GL_RGBA, GL_FLOAT,
                      GLsizei(cells.size() * sizeof(float)), cells.data());
    return cells;
  }
  std::vector<float> readBed() const {
    std::vector<float> cells(size_t(side) * side * 4);
    glGetTextureImage(bed[bedNow], 0, GL_RGBA, GL_FLOAT,
                      GLsizei(cells.size() * sizeof(float)), cells.data());
    return cells;
  }
  // Index of a window cell in those arrays.
  size_t texel(int windowX, int windowZ) const {
    return (size_t((originZ + windowZ) & mask) * side +
            size_t((originX + windowX) & mask)) *
           4;
  }
};

// The planet's water as a physical fluid around the viewer. A window of
// shallow-water cells follows the camera over the sea, the estuary, the rift
// lakes and the Brackwater; the surface shaders blend it into the far sea
// across its rim. Away from water, or above 600 m, it does nothing at all.
class PlanetWater {
  static constexpr float baseCell = .7f, ceiling = 600.f;
  static constexpr int levels = 3, snap = 8;
  WaterGrid grid;
  TideGate gate{geology::Noise()};
  GLuint connections = 0, gateBed = 0, clocks[2]{}, pack = 0;
  GLsync fence = nullptr;
  CoastalProbes coastalProbes;
  mutable std::map<std::array<int, 2>, float> contactDepths;
  WaterBindings shared;
  WaterGrid::Force force;
  root_vault::CreekSound heard;
  // The tangent frame at the anchor, and the anchor on the finest lattice.
  Axis anchor{0, 1, 0}, east{1, 0, 0}, north{0, 0, 1};
  int anchorX = 0, anchorZ = 0, level = 0;
  bool sharedTide = false;
  bool awake = false, wanted = false, timed = false;
  double sceneTime = 0, pending = 0, probedAbove = -1;
  Axis probed{0, 0, 0}, steered{0, 0, 0};
  float targetX = 0, targetZ = 0, plane = 0;
  std::minstd_rand random{90217};
  struct Contact {
    V3 dir;
    float radius, strength;
    Axis momentum{};
  };
  std::vector<Contact> contacts;
  const PlanetVoxels *sculpt = nullptr;
  VoxelVolumes bedVolumes;
  std::vector<PlanetVoxels::Edit> previousEdits;
  uint64_t bedRevision = 0, caveRevision = 0;
  std::vector<PlanetVoxels::Cavity> cavities;
  void updateCavities() {
    if (!sculpt || caveRevision == sculpt->revision())
      return;
    auto next = sculpt->waterCavities([this](Axis d) -> double {
      double lvl = PlanetWater::referenceLevel(d.render());
      if (lvl == 0. && tideField && tideField->system().gain != 0.)
        lvl = tideField->seaLevel(d, sceneTime);
      return lvl;
    });
    // Match wet intervals in world space. A new solid partition can split
    // a chamber into two records with the same founding edit stamp.
    for (const auto &old : cavities) {
      if (old.volume <= 0.)
        continue;
      double level = old.stage();
      Axis origin = old.columns.front().dir;
      auto key = [&](Axis dir) {
        Axis delta = (dir - origin) * (double(radius) / old.cell);
        return std::pair{std::lround(inner(delta, old.east)),
                         std::lround(inner(delta, old.north))};
      };
      std::map<std::pair<long, long>, const PlanetVoxels::CavityColumn *> wet;
      for (const auto &col : old.columns)
        if (col.floor < level)
          wet.emplace(key(col.dir), &col);
      std::vector<double> shares(next.size());
      double sum = 0.;
      for (size_t i = 0; i < next.size(); ++i) {
        const auto &c = next[i];
        if (inner(c.columns.front().dir, origin) < .99999)
          continue;
        for (const auto &col : c.columns) {
          auto it = wet.find(key(col.dir));
          if (it == wet.end())
            continue;
          auto &prior = *it->second;
          double depth = std::min({level, col.roof, prior.roof}) -
                         std::max(col.floor, prior.floor);
          shares[i] += std::max(0., depth) * c.cell * c.cell;
        }
        sum += shares[i];
      }
      if (sum > 0.)
        for (size_t i = 0; i < next.size(); ++i)
          next[i].volume += old.volume * (shares[i] / sum);
    }
    for (auto &c : next)
      c.volume = std::min(c.volume,
                          c.volumeAt(std::numeric_limits<double>::infinity()));
    cavities = std::move(next);
    caveRevision = sculpt->revision();
  }
  void advanceFluid(int ticks) {
    auto needsCoupling = [&](const PlanetVoxels::Cavity &c) {
      if (!c.vented && !(c.hasPortal && c.submerged))
        return false;
      return c.volume > 0. || c.submerged ||
             c.sill < c.waterTable + double(force.maxTide) + 1.5;
    };
    bool activeCavities =
        std::any_of(cavities.begin(), cavities.end(), needsCoupling);
    if (!activeCavities) {
      grid.advance(ticks, force);
      return;
    }
    const Rect win = window();
    for (int i = 0; i < ticks; ++i) {
      grid.advance(1, force);
      for (auto &c : cavities) {
        if (!needsCoupling(c))
          continue;
        bool exchanged = false;
        if (c.width > 0. && inner(c.portal, anchor) >= .99) {
          auto pos = metresOf(c.portal);
          double cell = grid.cell();
          int x = grid.anchorCellX() + int(std::floor(pos[0] / cell));
          int z = grid.anchorCellZ() + int(std::floor(pos[1] / cell));
          if (win.contains(x, z)) {
            int bestX = x, bestZ = z;
            float bestDepth = readCell({x, z}, false)[0];
            if (bestDepth <= .005f && win.contains({x - 1, z - 1, 3, 3})) {
              std::vector<WaterGrid::Pixel> ring;
              grid.patch(grid.stateTexture(), {x - 1, z - 1, 3, 3}, ring);
              for (int dz = -1; dz <= 1; ++dz)
                for (int dx = -1; dx <= 1; ++dx) {
                  float d = ring[size_t((dz + 1) * 3 + (dx + 1))][0];
                  if (d > bestDepth) {
                    bestDepth = d;
                    bestX = x + dx;
                    bestZ = z + dz;
                  }
                }
            }
            if (bestDepth > .005f || c.volume > 0.) {
              grid.exchangePortal(c, bestX, bestZ, plane);
              exchanged = bestDepth > .005f;
            }
          }
        }
        // Hydrostatic groundwater infiltration for below-waterline open-portal
        // tunnels whose entrance sits on a dry bank/hillside above the waterline.
        if (!exchanged && c.hasPortal && c.submerged) {
          double target = c.waterTable;
          if (target == 0. && tideField && tideField->system().gain != 0.)
            target = tideField->seaLevel(c.portal, sceneTime);
          c.infiltrate(target, WaterGrid::tick);
        }
      }
    }
  }

  using Rect = WaterGrid::Rect;
  struct SavedPatch {
    Axis east, north;
    int anchorX, anchorZ;
    double cell;
    uint64_t revision;
    Rect rect;
    std::vector<WaterGrid::Pixel> state, bed;
  };
  std::map<uint64_t, SavedPatch> saved;
  Rect window() const {
    return {grid.cornerX(), grid.cornerZ(), WaterGrid::side, WaterGrid::side};
  }
  Rect footprint(const PlanetVoxels::Edit &e) const {
    auto a = metresOf(normalized(e.a)), b = metresOf(normalized(e.b));
    double cell = grid.cell(), r = e.reach() + 2 * cell;
    int ax = anchorX >> level, az = anchorZ >> level;
    int x = ax + int(std::floor((std::min(a[0], b[0]) - r) / cell)),
        z = az + int(std::floor((std::min(a[1], b[1]) - r) / cell));
    return {x, z, ax + int(std::ceil((std::max(a[0], b[0]) + r) / cell)) - x,
            az + int(std::ceil((std::max(a[1], b[1]) + r) / cell)) - z};
  }
  bool nearEdit(Axis d, double reach) const {
    if (sculpt)
      for (auto &e : sculpt->edits()) {
        Axis a = normalized(e.a) * radius, b = normalized(e.b) * radius;
        if (PlanetVoxels::distanceToSegment(d * radius, a, b) <
            reach + e.reach())
          return true;
      }
    return false;
  }
  void rememberWindow(Rect retained = {}) {
    if (!awake || !sculpt)
      return;
    const uint64_t rev = sculpt->revision();
    for (auto &e : sculpt->edits()) {
      if (inner(e.up(), anchor) < .99)
        continue;
      Rect r = footprint(e);
      if (!window().contains(r) || retained.contains(r))
        continue;
      auto it = saved.find(e.stamp);
      // Never overwrite a finer-resolution snapshot with a coarser LOD cell
      // unless the underlying voxel edits themselves changed.
      if (it != saved.end() && it->second.revision == rev &&
          it->second.cell < grid.cell() - 1e-4)
        continue;
      auto &p = saved[e.stamp];
      p = {east, north, anchorX >> level, anchorZ >> level, grid.cell(), rev, r,
           {},   {}};
      grid.patch(grid.stateTexture(), r, p.state);
      grid.patch(grid.bedTexture(), r, p.bed);
    }
  }
  bool restoreWindow(Rect retained = {}) {
    if (saved.empty() || !sculpt)
      return false;
    bool restored = false;
    for (auto &e : sculpt->edits()) {
      auto it = saved.find(e.stamp);
      if (it == saved.end() || inner(e.up(), anchor) < .99)
        continue;
      Rect r = footprint(e), win = window();
      if (retained.contains(r))
        continue;
      int x = std::max(r.x, win.x), z = std::max(r.z, win.z);
      Rect part{x, z, std::min(r.x + r.w, win.x + win.w) - x,
                std::min(r.z + r.h, win.z + win.h) - z};
      if (part.w <= 0 || part.h <= 0)
        continue;
      std::vector<WaterGrid::Pixel> state, bed;
      grid.patch(grid.stateTexture(), part, state);
      grid.patch(grid.bedTexture(), part, bed);
      const auto &p = it->second;
      for (int j = z; j < z + part.h; ++j)
        for (int i = x; i < x + part.w; ++i) {
          if (retained.contains(i, j))
            continue;
          Axis d = directionOf((i + .5 - (anchorX >> level)) * grid.cell(),
                               (j + .5 - (anchorZ >> level)) * grid.cell());
          int u =
              p.anchorX + int(std::floor(radius * inner(d, p.east) / p.cell));
          int v =
              p.anchorZ + int(std::floor(radius * inner(d, p.north) / p.cell));
          if (!p.rect.contains(u, v))
            continue;
          size_t from = (v - p.rect.z) * p.rect.w + u - p.rect.x,
                 to = (j - z) * part.w + i - x;
          auto s = p.state[from];
          if (s[0] > 0 && p.bed[from][0] != bed[to][0]) {
            float h = std::max(
                0.f, s[0] + std::max(-WaterGrid::deepest, p.bed[from][0]) -
                         std::max(-WaterGrid::deepest, bed[to][0]));
            float ratio = h / s[0];
            s[1] *= ratio;
            s[2] *= ratio;
            s[0] = h;
          }
          state[to] = s;
        }
      grid.patch(grid.stateTexture(), part, state, true);
      restored = true;
      // Retain finer-LOD snapshots until the camera descends back to that LOD.
      if (win.contains(r) && grid.cell() <= p.cell + 1e-4)
        saved.erase(it);
    }
    return restored;
  }
  void updateBed(const Surface &surface, bool seeded) {
    if (!sculpt || bedRevision == sculpt->revision())
      return;
    const auto &now = sculpt->edits();
    size_t common = 0;
    while (common < now.size() && common < previousEdits.size() &&
           now[common].stamp == previousEdits[common].stamp)
      ++common;
    auto refresh = [&](const PlanetVoxels::Edit &e) {
      if (inner(e.up(), anchor) < .99)
        return;
      auto a = metresOf(normalized(e.a)), b = metresOf(normalized(e.b));
      int corner[2]{grid.cornerX(), grid.cornerZ()},
          ac[2]{anchorX >> level, anchorZ >> level};
      int low[2], hi[2];
      for (int k = 0; k < 2; ++k) {
        double reach = e.reach() + 2 * grid.cell();
        low[k] = std::clamp(
            int(std::floor((std::min(a[k], b[k]) - reach) / grid.cell())) +
                ac[k] - corner[k],
            0, WaterGrid::side);
        hi[k] = std::clamp(
            int(std::ceil((std::max(a[k], b[k]) + reach) / grid.cell())) +
                ac[k] - corner[k],
            0, WaterGrid::side);
      }
      grid.refreshBed(low[0], low[1], hi[0] - low[0], hi[1] - low[1],
                      [&](Program &p) {
                        bind(p, surface);
                        p.set("changedSegment", float(a[0]), float(a[1]),
                              float(b[0]), float(b[1]));
                        p.set("changedRadius", float(e.reach() + grid.cell()));
                      });
    };
    if (!seeded) {
      for (size_t i = common; i < previousEdits.size(); ++i)
        refresh(previousEdits[i]);
      for (size_t i = common; i < now.size(); ++i)
        refresh(now[i]);
    }
    for (size_t i = common; i < previousEdits.size(); ++i)
      saved.erase(previousEdits[i].stamp);
    previousEdits = now;
    bedRevision = sculpt->revision();
  }

  float cellOf(int l) const { return baseCell * float(1 << l); }
  // East along the parallel, or any tangent at the poles of that chart.
  static Axis tangent(Axis c) {
    Axis e = wedge({0, 0, 1}, c);
    if (inner(e, e) < 1e-6)
      e = wedge({0, 1, 0}, c);
    return normalized(e);
  }
  // Position of a direction on the finest lattice, measured from the anchor.
  std::array<double, 2> metresOf(Axis d) const {
    return {radius * inner(d, east), radius * inner(d, north)};
  }
  std::optional<std::array<int, 2>> probeCell(Axis dir) const {
    if (!awake || inner(dir, anchor) < .99) return {};
    auto m = metresOf(dir);
    int x = int(std::floor(m[0] / grid.cell())) + (anchorX >> level);
    int z = int(std::floor(m[1] / grid.cell())) + (anchorZ >> level);
    if (x < grid.cornerX() || z < grid.cornerZ() ||
        x >= grid.cornerX() + WaterGrid::side || z >= grid.cornerZ() + WaterGrid::side)
      return {};
    return std::array<int, 2>{x, z};
  }
  std::array<float, 4> readCell(std::array<int, 2> cell, bool bed) const {
    std::array<float, 4> result{};
    glGetTextureSubImage(bed ? grid.bedTexture() : grid.stateTexture(), 0,
                         cell[0] & WaterGrid::mask, cell[1] & WaterGrid::mask, 0,
                         1, 1, 1, GL_RGBA, GL_FLOAT, sizeof(result), result.data());
    return result;
  }
  Axis directionOf(double x, double z) const {
    Axis planar = (east * x + north * z) * (1. / radius);
    return anchor * std::sqrt(std::max(0., 1. - inner(planar, planar))) + planar;
  }
  // Carry the frame to another lattice cell without turning it.
  void reanchor(int x, int z) {
    coastalProbes.invalidate();
    Axis next = normalized(
        directionOf((x - anchorX) * double(baseCell), (z - anchorZ) * double(baseCell)));
    east = normalized(east - next * inner(east, next));
    north = wedge(next, east);
    anchor = next;
    anchorX = x;
    anchorZ = z;
  }
  void bind(Program &p, const Surface &surface) {
    if (sculpt && (!sculpt->edits().empty() || !previousEdits.empty()))
      voxelCount(p, bedVolumes.bind(*sculpt, anchor * double(radius), 2000.));
    surface.bindTerrainField(p);
    glUniform3d(p.loc("frameAnchor"), anchor.x, anchor.y, anchor.z);
    glUniform3d(p.loc("frameEast"), east.x, east.y, east.z);
    glUniform3d(p.loc("frameNorth"), north.x, north.y, north.z);
    p.set("gateOrigin", gate.origin);
    p.set("gateAlong", gate.along);
    p.set("gateAcross", gate.across);
    p.set("gateRadial", jungleRegion());
    p.set("gateSpacing", gate.spacing());
    p.set("tideRange", force.maxTide);
    std::array<float, 2> loss{};
    if (tideField)
      for (size_t i = 0; i < tideField->system().basins.size(); ++i)
        loss[i] = float(tideField->system().basins[i].entryExitLoss);
    p.set("inletLoss", loss[0], loss[1]);
    glBindTextureUnit(5, gateBed);
  }
  // Which way the water runs here. Rivers and estuaries drain toward the
  // wider, deeper water; the open sea only drifts.
  void steer(const Surface &surface, bool atOnce, double dt) {
    Axis moved = anchor - steered;
    if (atOnce || inner(moved, moved) * radius * radius > 220. * 220.) {
      steered = anchor;
      // The channel lies along the long axis of the water round about. A
      // river drains north along it.
      double xx = 0, xz = 0, zz = 0, total = 0;
      for (double reach : {700., 1600., 3200.})
        for (int i = 0; i < 12; ++i) {
          double a = i * pi / 6, c = std::cos(a), s = std::sin(a);
          V3 dir = normalized(directionOf(c * reach, s * reach)).render();
          double deep = std::clamp(-double(surface.ground(dir)), 0., 20.) / 20.;
          xx += c * c * deep;
          xz += c * s * deep;
          zz += s * s * deep;
          total += deep;
        }
      double turn = .5 * std::atan2(2 * xz, xx - zz), sx = std::cos(turn),
             sz = std::sin(turn);
      double pull = std::hypot(xx - zz, 2 * xz),
             sure = total > 0 ? pull / total : 0;
      V3 here = anchor.render();
      V3 pole = unit(cross(here, unit(cross({0, 0, 1}, here))));
      if (sx * dot(pole, east.render()) + sz * dot(pole, north.render()) < 0) {
        sx = -sx;
        sz = -sz;
      }
      float wet = surface.province(here).wet;
      // A confined reach of the monsoon lowlands runs like a river in spate.
      double grade = 1.5e-6 + 1.1e-4 * std::clamp(double(wet), 0., 1.) *
                                std::clamp(sure * 2.2, 0., 1.);
      // Inside the Brackwater strip each reach brings its own grade.
      if (referenceLevel(here) > 0 || plane > 0)
        grade = 0;
      targetX = float(grade * sx);
      targetZ = float(grade * sz);
      // Swell needs fetch: the estuary and the lakes lie nearly calm.
      targetSwell = float(std::clamp(1.25 - 1.6 * sure, .2, 1.)) *
                    (plane > 0 ? .35f : 1.f);
    }
    float blend = atOnce ? 1.f : float(1. - std::exp(-dt / 3.));
    force.currentX += (targetX - force.currentX) * blend;
    force.currentZ += (targetZ - force.currentZ) * blend;
    force.swell += (targetSwell - force.swell) * blend;
    // The trade wind blows along the parallels.
    V3 zonal = unit(cross({0, 0, 1}, anchor.render()));
    float stress = 5.5e-5f;
    force.windX = stress * dot(zonal, east.render());
    force.windZ = stress * dot(zonal, north.render());
  }
  float targetSwell = 1;
  const tides::TideField *tideField = nullptr;
  void bindConnections(const Geography &geo, const tides::TideField *field) {
    if (!field || field->system().moons.empty() || field->system().gain == 0)
      return;
    if (!connections) {
      glCreateBuffers(1, &connections);
      constexpr int n = Geography::intervals;
      static_assert(n == 384);
      std::vector<uint32_t> bits(6 * n * n / 32);
      for (int f = 0; f < 6; ++f)
        for (int z = 0; z < n; ++z)
          for (int x = 0; x < n; ++x) {
            Axis up = cubeAxis(f, (2. * x + 1) / n - 1, (2. * z + 1) / n - 1);
            if (geo.connectedCoast(up.render())) {
              int i = (f * n + z) * n + x;
              bits[i >> 5] |= 1u << (i & 31);
            }
          }
      glNamedBufferData(connections, GLsizeiptr(bits.size() * sizeof(bits[0])),
                        bits.data(), GL_STATIC_DRAW);
    }
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 13, connections);
  }
  void tidalForce() {
    force.tideStage = force.tideSlopeX = force.tideSlopeZ = 0;
    force.basinStage = force.offshoreVelocity = {};
    force.maxTide = 0;
    force.inletVelocity = {};
    force.inletFraction = 0;
    if (!tideField || tideField->system().moons.empty() || tideField->system().gain == 0)
      return;
    force.maxTide = float(tideField->system().maxAbsLevelM);
    force.tideStage = float(tideField->seaLevel(anchor, sceneTime));
    // Only the astronomical/shelf potential is a body force. Its gradient
    // excludes the basin's hydraulic head, which must accelerate the flow.
    auto slope = [&](Axis tangent) {
      constexpr double dx = 16.;
      Axis shift = tangent * (dx / radius);
      return float(
          (tideField->seaLevel(normalized(anchor + shift), sceneTime) -
           tideField->seaLevel(normalized(anchor - shift), sceneTime)) /
          (2 * dx));
    };
    force.tideSlopeX = slope(east);
    force.tideSlopeZ = slope(north);
    Axis drift = tideField->tide(anchor, sceneTime).offshoreCurrent;
    const auto &basins = tideField->system().basins;
    for (size_t i = 0; i < basins.size(); ++i) {
      const auto &b = basins[i];
      Axis delta = (anchor - b.frameOrigin) * double(radius);
      double distance = std::sqrt(inner(delta, delta));
      force.basinStage[i] = float(tideField->basinLevel(int(i), sceneTime));
      if (distance >= b.regionRadiusM)
        continue;
      drift = drift * geology::ease(float(b.regionRadiusM - 1000.),
                                    float(b.regionRadiusM), float(distance));
      // Across the gate the external reservoir supplies the ODE's section-
      // averaged discharge. The grid resolves its redistribution round piers.
      double x = inner(delta, b.along),
             z = inner(delta, b.across) - tides::basinFault(b, x);
      double mouth =
          (1. - geology::ease(TideGate::halfX, 2 * TideGate::halfX,
                              float(std::abs(x)))) *
          (1. - geology::ease(float(b.inletLength), float(3 * b.inletLength),
                              float(std::abs(z))));
      double stage = force.basinStage[i],
             section = tides::tableAt(b.section, stage);
      if (mouth <= 0 || section <= 0)
        continue;
      force.inletFraction = std::max(force.inletFraction, float(mouth));
      double flux = tides::inletFlux(
          b, tideField->seaLevel(b.frameOrigin, sceneTime), stage);
      Axis velocity = b.across * (-b.seawardSign * mouth * flux / section);
      force.inletVelocity[2 * i] = float(inner(velocity, east));
      force.inletVelocity[2 * i + 1] = float(inner(velocity, north));
      drift = drift + velocity;
    }
    force.offshoreVelocity = {float(inner(drift, east)),
                              float(inner(drift, north))};
  }
  // Is there water within reach of a window centred here?
  bool waterNear(const Surface &surface, Axis centre, float half) const {
    Axis e = tangent(centre), n = wedge(centre, e);
    auto wetAt = [&](double x, double z) {
      V3 dir = normalized(centre + (e * x + n * z) * (1. / radius)).render();
      float plane = referenceLevel(dir), bed = surface.ground(dir);
      Axis up = axis(dir);
      if (tideField && bed < tideField->system().maxAbsLevelM &&
          oceanTidalColumn(up, surface.field(), *tideField))
        return bed < plane + std::max(tideField->level(up, sceneTime),
                                      tideField->highMark(up, sceneTime));
      return bed < plane;
    };
    if (wetAt(0, 0))
      return true;
    // Probe only inside the actual simulation window footprint (corner reach is
    // sqrt(2) * half), avoiding waking the 512x512 solver for water 600 m away
    // outside a level-0 window.
    const double cornerReach = std::min(double(ceiling), 1.42 * double(half));
    for (double reach : {.35 * double(half), .75 * double(half),
                         1.10 * double(half), cornerReach})
      for (int i = 0; i < 8; ++i) {
        double a = (i + .5 * (reach > half)) * pi / 4;
        if (wetAt(reach * std::cos(a), reach * std::sin(a)))
          return true;
      }
    return false;
  }
  void applyContacts() {
    float cell = grid.cell();
    for (const auto &c : contacts) {
      auto m = metresOf(normalized(axis(c.dir)));
      float x = float(m[0] / cell) + float((anchorX >> level) - grid.cornerX()),
            z = float(m[1] / cell) + float((anchorZ >> level) - grid.cornerZ());
      if (x > 2 && z > 2 && x < WaterGrid::side - 2 && z < WaterGrid::side - 2)
        grid.impulse(x, z, c.radius / cell, c.strength,
                     {float(inner(c.momentum, east) / (1025. * cell * cell)),
                      float(inner(c.momentum, north) / (1025. * cell * cell))});
    }
    contacts.clear();
  }
  // Rain pocks the water round the viewer; each drop is a small contact.
  void rainfall(float rain, float eyeX, float eyeZ) {
    if (rain <= .02f)
      return;
    std::uniform_real_distribution<float> u(0, 1);
    int drops = int(rain * 5 + u(random));
    float cell = grid.cell(), spread = std::min(60.f, .5f * WaterGrid::side * cell * .7f);
    for (int i = 0; i < drops; ++i) {
      float a = 6.2831853f * u(random), r = spread * std::sqrt(u(random));
      grid.impulse(eyeX + r * std::cos(a) / cell, eyeZ + r * std::sin(a) / cell,
                   (1.1f + 1.3f * u(random)) / cell, .30f + .40f * u(random));
    }
  }
  void collect() {
    if (!fence)
      return;
    GLenum state = glClientWaitSync(fence, 0, 0);
    if (state != GL_ALREADY_SIGNALED && state != GL_CONDITION_SATISFIED)
      return;
    glDeleteSync(fence);
    fence = nullptr;
    float sums[8 * 8 * 4];
    glGetNamedBufferSubData(pack, 0, sizeof(sums), sums);
    float total[4]{};
    for (int i = 0; i < 64; ++i)
      for (int c = 0; c < 4; ++c)
        total[c] += sums[i * 4 + c];
    for (int ear = 0; ear < 2; ++ear) {
      heard.rush[ear] = std::tanh(.65f * std::sqrt(std::max(0.f, total[ear])));
      heard.riffles[ear] =
          std::tanh(.96f * std::sqrt(std::max(0.f, total[2 + ear])));
    }
  }

public:
  using IncidentProvider = std::function<std::array<GLuint, 2>(
      GLuint, Axis, Axis, Axis, int, int, float)>;
  IncidentProvider incidentProvider;
  // Record how long the solver takes on the GPU. See stepMs().
  bool profile = false;
  // Off, the planet keeps its drawn sea everywhere and nothing is computed.
  bool enabled = true;
  explicit PlanetWater(bool auditFlux = false)
      : grid(fieldHostGLSL + unfoldGLSL(field::terrainFieldGLSL()) +
                 waterPlanetBedGLSL,
             auditFlux) {
    glCreateTextures(GL_TEXTURE_2D, 1, &gateBed);
    glTextureStorage2D(gateBed, 1, GL_RG32F, gate.width(), gate.height());
    glTextureSubImage2D(gateBed, 0, 0, 0, gate.width(), gate.height(), GL_RG,
                        GL_FLOAT, gate.grid().data());
    for (auto key : {GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER})
      glTextureParameteri(gateBed, key, GL_LINEAR);
    for (auto key : {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T})
      glTextureParameteri(gateBed, key, GL_CLAMP_TO_EDGE);
    glGenQueries(2, clocks);
    glCreateBuffers(1, &pack);
    glNamedBufferStorage(pack, 8 * 8 * 4 * sizeof(float), nullptr,
                         GL_CLIENT_STORAGE_BIT);
  }
  PlanetWater(const PlanetWater &) = delete;
  ~PlanetWater() {
    if (fence)
      glDeleteSync(fence);
    glDeleteTextures(1, &gateBed);
    glDeleteBuffers(1, &connections);
    glDeleteQueries(2, clocks);
    glDeleteBuffers(1, &pack);
  }
  // Altitude of still water over this place: the sea, or the Brackwater reach
  // that passes under it.
  static float referenceLevel(V3 dir) {
    if (dir.y <= .99f)
      return 0;
    float x = radius * dir.x / dir.y, z = radius * dir.z / dir.y;
    if (std::max(std::abs(x), std::abs(z)) >= 15384 || z <= -23200 ||
        std::abs(x - watershed::riverX(z)) >= 1.6f * watershed::width(z) + 83)
      return 0;
    return watershed::level(z);
  }
  void resetWindow() {
    awake = false;
    contacts.clear();
    saved.clear();
  }
  void setTerrain(const PlanetVoxels &v) { sculpt = &v; }
  // Deterministic studies advance the same fixed-step solver as a live frame.
  void advanceStudy(int ticks) {
    if (awake) {
      contactDepths.clear();
      advanceFluid(ticks);
      grid.publish();
    }
  }
  std::array<float, 4> probe(Axis d, bool bed = false) const {
    auto cell = probeCell(normalized(d));
    return cell ? readCell(*cell, bed) : std::array<float, 4>{};
  }
  // Locomotion on an open cut needs the water that has reached this cell.
  // Multiple wheel, foot and camera queries can share a read per fluid frame.
  std::optional<float> excavatedDepth(Axis dir) const {
    if (!sculpt || !sculpt->hasColumn(dir)) return {};
    auto cell = probeCell(normalized(dir));
    if (!cell) return {};
    auto [it, fresh] = contactDepths.try_emplace(*cell);
    if (fresh) it->second = readCell(*cell, false)[0];
    return it->second;
  }
  // Read the published coastal receiver only for requests inside its current
  // footprint. Stage is interpolated exactly as on the carrier.
  bool coastalSample(Axis dir, double time, double &height, Axis &normal,
                     Axis &velocity) const {
    if (!awake || (!shared.coastalStage && !sharedTide) ||
        inner(dir, anchor) < .99)
      return false;
    auto m = metresOf(dir);
    return coastalProbes.sample(m[0] / grid.cell() + 256.,
                                m[1] / grid.cell() + 256., time, grid.cell(),
                                dir, east, north, height, normal, velocity);
  }
  // A roof separates a cave from the exterior water at the same direction.
  // A dry pocket reports its floor as the limiting water level; a flooded
  // below-waterline tunnel reports its true hydrostatic stage (even above a
  // submerged soffit) so depth/submersion pressure stays physically exact.
  std::optional<double> chamberStage(Axis dir, double altitude) const {
    if (!sculpt || !sculpt->hasColumn(dir))
      return {};
    const auto interval = sculpt->sampleColumn(dir, altitude);
    if (!std::isfinite(interval.ceiling) || altitude < interval.floor ||
        altitude >= interval.ceiling)
      return {};
    for (const auto &c : cavities) {
      if (c.volume <= 0. || inner(c.columns.front().dir, dir) < .99999)
        continue;
      for (const auto &col : c.columns) {
        Axis offset = (dir - col.dir) * double(radius);
        if (std::abs(inner(offset, c.east)) <= c.cell * .5 &&
            std::abs(inner(offset, c.north)) <= c.cell * .5 &&
            std::min(interval.ceiling, col.roof) >
                std::max(interval.floor, col.floor))
          return std::max(c.stage(), interval.floor);
      }
    }
    return interval.floor;
  }
  const auto &seaCaves() const { return cavities; }
  float referencePlane() const { return plane; }
  bool active() const { return awake; }
  const WaterGrid &cells() const { return grid; }
  const WaterBindings &bindings() const { return shared; }
  // Ask for the stereo signal; it costs one small dispatch a frame.
  void listen(bool on) { wanted = on; }
  root_vault::CreekSound sound() const { return heard; }
  // A splash, a skimming wing or a gust at the place under `worldDir`: an
  // expanding ring of `strength` metres per second over `radiusM`, and foam.
  void addImpulse(V3 worldDir, float radiusM, float strength,
                  Axis momentum = {}) {
    if (awake && contacts.size() < 64)
      contacts.push_back({worldDir, radiusM, strength, momentum});
  }
  // Milliseconds of GPU time the last profiled step took. Waits for the GPU.
  double stepMs() {
    if (!timed)
      return 0;
    GLuint64 a = 0, b = 0;
    glGetQueryObjectui64v(clocks[0], GL_QUERY_RESULT, &a);
    glGetQueryObjectui64v(clocks[1], GL_QUERY_RESULT, &b);
    return double(b - a) * 1e-6;
  }

  // Follow the viewer and advance the fluid to the frame's time. `cut` marks
  // a camera cut: the flow is then run in before the frame is drawn, so a
  // still shows established wakes. `rain` is the local rainfall, 0 to 1.
  void step(const RenderFrame &frame, const Surface &surface, float rain,
            bool cut, const tides::TideField *field = nullptr) {
    contactDepths.clear();
    bindConnections(surface.field(), field);
    tideField = field;
    timed = false;
    double elapsed = frame.time - sceneTime;
    sceneTime = frame.time;
    Axis up = normalized(frame.eyeD);
    V3 upF = up.render();
    double altitude = std::sqrt(inner(frame.eyeD, frame.eyeD)) - radius;
    float still = referenceLevel(upF);
    double levelHere =
        tideField && oceanTidalColumn(up, surface.field(), *tideField)
            ? tideField->level(up, frame.time)
            : 0.;
    double above = altitude - (still + levelHere);
    shared.live = false;
    shared.depth = 0;
    heard.submerged = 0;
    static const bool off = std::getenv("OUTCROP_WATER_SIM") &&
                            std::string(std::getenv("OUTCROP_WATER_SIM")) == "0";
    if (off || !enabled || above > ceiling * (awake ? 1.1 : 1.)) {
      rememberWindow();
      awake = false;
      heard = {};
      return;
    }
    // Finer cells near the water, a wider window from higher up.
    constexpr double tops[levels] = {45, 150, 1e9};
    int want = level;
    if (!awake || cut)
      want = above < tops[0] ? 0 : above < tops[1] ? 1 : 2;
    else {
      while (want < levels - 1 && above > tops[want] * 1.12)
        ++want;
      while (want > 0 && above < tops[want - 1] * .88)
        --want;
    }
    float cell = cellOf(want), half = .5f * WaterGrid::side * cell;
    // The window leads the view a little, as far as the look is level.
    V3 ahead = frame.forward - upF * dot(frame.forward, upF);
    Axis focus = normalized(up + axis(ahead) * double(.2f * half / radius));

    Axis moved = up - probed;
    if (!awake || cut || want != level ||
        inner(moved, moved) * radius * radius > 40. * 40. ||
        std::abs(above - probedAbove) > 30.) {
      probed = up;
      probedAbove = above;
      if (!waterNear(surface, focus, half) &&
          !(nearEdit(focus, half) && above < 60.)) {
        rememberWindow();
        awake = false;
        heard = {};
        return;
      }
    }
    if (profile) {
      glQueryCounter(clocks[0], GL_TIMESTAMP);
      timed = true;
    }
    auto binder = [&](Program &p) { bind(p, surface); };
    // Where the focus falls on the finest lattice.
    auto place = [&] {
      auto m = metresOf(focus);
      int unit = snap << (levels - 1);
      return std::array<int, 2>{
          anchorX + int(std::lround(m[0] / baseCell / unit)) * unit,
          anchorZ + int(std::lround(m[1] / baseCell / unit)) * unit};
    };
    bool fresh = false, restored = false;
    Axis apart = focus - anchor;
    if (!awake || cut || inner(apart, apart) * radius * radius >
                      double(half + .5f * WaterGrid::side * grid.cell()) *
                          (half + .5f * WaterGrid::side * grid.cell())) {
      // Nothing of the old window is in reach: start a lattice here.
      rememberWindow();
      anchor = focus;
      east = tangent(anchor);
      north = wedge(anchor, east);
      anchorX = anchorZ = 0;
      level = want;
      plane = still;
      steer(surface, true, 0);
      tidalForce();
      grid.seed((anchorX >> level) - WaterGrid::side / 2,
                (anchorZ >> level) - WaterGrid::side / 2, anchorX >> level,
                anchorZ >> level, cell, nullptr, force, binder);
      restored = restoreWindow();
      fresh = true;
      pending = 0;
    } else if (want != level) {
      rememberWindow();
      auto at = place();
      reanchor(at[0], at[1]);
      std::array<int, 2> before{anchorX >> level, anchorZ >> level};
      const int prevLevel = level;
      level = want;
      plane = still;
      steer(surface, false, std::max(0., elapsed));
      tidalForce();
      grid.seed((anchorX >> level) - WaterGrid::side / 2,
                (anchorZ >> level) - WaterGrid::side / 2, anchorX >> level,
                anchorZ >> level, cell, &before, force, binder);
      if (want < prevLevel)
        restored = restoreWindow();
    } else {
      auto at = place();
      int dx = (at[0] - anchorX) >> level, dz = (at[1] - anchorZ) >> level;
      if (std::max(std::abs(dx), std::abs(dz)) * cell > 25.f) {
        Rect old = window();
        rememberWindow({old.x + dx, old.z + dz, old.w, old.h});
        reanchor(at[0], at[1]);
        plane = still;
        tidalForce();
        grid.roll((anchorX >> level) - WaterGrid::side / 2,
                  (anchorZ >> level) - WaterGrid::side / 2, anchorX >> level,
                  anchorZ >> level, force, binder);
        restoreWindow(old);
      } else {
        tidalForce();
      }
      steer(surface, false, std::max(0., elapsed));
    }
    if (fresh || cut || elapsed < 0 || elapsed > .1 ||
        (sculpt && bedRevision != sculpt->revision()))
      coastalProbes.invalidate();
    updateBed(surface, fresh);
    updateCavities();
    shared.coastalStage = shared.coastalMotion = force.incidentStage =
        force.incidentMotion = 0;
    const auto province = surface.province(upF);
    const bool sheltered =
        still != 0 ||
        (upF.y > .99f &&
         std::max(std::abs(upF.x), std::abs(upF.z)) * radius < 24600.f) ||
        (province.belt > .12f && dot(upF, mountainRegion()) > .99f) ||
        (province.wet > .25f && dot(upF, jungleRegion()) > .998f);
    float bedHeight = surface.seabedAt(upF);
    if (incidentProvider && !sheltered && surface.field().connectedCoast(upF) &&
        ((bedHeight < 30.f && bedHeight > -180.f) || nearEdit(focus, half))) {
      auto maps = incidentProvider(grid.bedTexture(), anchor, east, north,
                                   grid.cornerX(), grid.cornerZ(), cell);
      shared.coastalStage = force.incidentStage = maps[0];
      shared.coastalMotion = force.incidentMotion = maps[1];
    }
    grid.initializeIncident(restored ? 0 : force.incidentStage);
    awake = true;
    force.seconds = float(std::fmod(frame.time, 3600.));

    auto eyeAt = metresOf(up);
    float eyeX = float(eyeAt[0] / cell) + WaterGrid::side / 2,
          eyeZ = float(eyeAt[1] / cell) + WaterGrid::side / 2;
    int ticks = 0;
    if (fresh && cut && !restored) {
      // Run the current in round the rocks, as the creek does before a shot.
      // A wake needs longer to trail off the wider the window is.
      constexpr double runIn[levels] = {20, 40, 60};
      ticks = force.incidentStage
                  ? 0
                  : int(std::lround(runIn[level] / WaterGrid::tick));
    } else if (!fresh) {
      if (elapsed > 0)
        pending = std::min(pending + elapsed, 4.5 * WaterGrid::tick);
      ticks = int(pending / WaterGrid::tick);
      pending -= ticks * WaterGrid::tick;
    }
    if (ticks > 0 && ticks < 8) {
      applyContacts();
      rainfall(rain * float(ticks), eyeX, eyeZ);
    }
    if (fresh || cut)
      contacts.clear();
    advanceFluid(ticks);
    grid.publish();

    float scale = radius / (radius + plane);
    if (sculpt && !sculpt->edits().empty())
      glBindTextureUnit(18, grid.bedTexture());
    shared.live = true;
    shared.surface = grid.surfaceTexture();
    shared.shape = grid.shapeTexture();
    shared.wetAge = grid.ageTexture();
    shared.bed = grid.bedTexture();
    shared.east = east.render() * scale;
    shared.north = north.render() * scale;
    shared.eye = (frame.eyeD - anchor * double(radius)).render();
    shared.anchorX = float((anchorX >> level) & WaterGrid::mask);
    shared.anchorZ = float((anchorZ >> level) & WaterGrid::mask);
    shared.cell = cell;
    shared.side = WaterGrid::side;
    shared.centreX = shared.centreZ = 0;
    shared.halfExtent = half;
    shared.plane = plane;
    sharedTide = force.maxTide > 0 && plane == 0 &&
                 oceanTidalColumn(up, surface.field(), *tideField);
    if (!shared.coastalStage && sharedTide)
      coastalProbes.update(int(eyeX), int(eyeZ), grid.cornerX(), grid.cornerZ(),
                           float(levelHere), frame.time,
                           {shared.bed, 0, shared.surface, shared.shape}, true);
    else if (shared.coastalStage)
      coastalProbes.update(int(eyeX), int(eyeZ), grid.cornerX(), grid.cornerZ(),
                           plane, frame.time,
                           {shared.coastalStage, shared.coastalMotion,
                            shared.surface, shared.shape});
    shared.time = float(std::fmod(frame.time, 3600.));
    auto chamber = chamberStage(up, altitude);
    double clearance = above;
    if (chamber) {
      clearance = altitude - *chamber;
    } else if (sculpt && sculpt->hasColumn(up)) {
      if (auto cutDepth = excavatedDepth(up)) {
        if (*cutDepth > .018f) {
          double cutStage = sculpt->sampleColumn(up, altitude).open + double(*cutDepth);
          clearance = altitude - cutStage;
        } else {
          clearance = std::max(.5, above);
        }
      }
    }
    shared.depth = float(std::max(0., -clearance));
    heard.submerged = outcrop_terrain::smooth(float(.035 - clearance) / .15f);

    collect();
    if (wanted && !fence) {
      V3 right = frame.right;
      grid.listen(eyeX, eyeZ, float(std::max(0., above)),
                  dot(right, east.render()), dot(right, north.render()), 60.f);
      glBindBuffer(GL_PIXEL_PACK_BUFFER, pack);
      glGetTextureImage(grid.heardTexture(), 0, GL_RGBA, GL_FLOAT,
                        8 * 8 * 4 * sizeof(float), nullptr);
      glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
      fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    }
    if (!wanted)
      heard.rush[0] = heard.rush[1] = heard.riffles[0] = heard.riffles[1] = 0;
    if (profile)
      glQueryCounter(clocks[1], GL_TIMESTAMP);
    glActiveTexture(GL_TEXTURE0);
  }
};
} // namespace planet
