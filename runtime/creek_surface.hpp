#pragma once
#include "root_vault.hpp"
#include "creek_bed.hpp"
#include "creek_flow.hpp"

namespace root_vault {

// A repeatable contact for the locked creek study, in the pool beside the sill.
inline constexpr V3 creekContact{-.45f, waterY, 1.15f};

// The texture is shared by displacement, water shading and the two water
// camera passes. A negative foam value marks dry ground for the renderer.
struct SurfaceCell {
  float elevation, vx, vz, foam;
};

struct CreekSound {
  float rush[2]{}, riffles[2]{}, submerged = 0.f;
  float seaDepth = 0, marineCurrent = 0, hullStress = 0, vent = 0;
};

class CreekSurface {
  using Bed = creek_bed::Bed;
  static constexpr int ticksPerSecond = 30;
  static constexpr float dt = 1.f / ticksPerSecond;
  static constexpr float wetFilm = .009f;

  static creek_flow::Config makeConfig() {
    creek_flow::Config config;
    config.nx = Bed::nx;
    config.nz = Bed::nz;
    config.dx = config.dz = Bed::dx;
    config.tickSeconds = dt;
    config.upstreamStage = waterY + .32f;
    config.initialDownstreamStage = waterY - .06f;
    config.downstreamStage = config.initialDownstreamStage;
    config.inflowPerWidth = .92f;
    config.manning = .04f;
    config.warmStart = true;
    return config;
  }

  const creek_flow::Config config = makeConfig();
  creek_flow::Solver solver;
  std::vector<SurfaceCell> field;
  std::vector<float> foam, nextFoam;
  float highestStage = waterY;
  double tick = 0;
  bool replayContact = false;

  void sampleFlow() {
    highestStage = waterY;
    const auto &fluid = solver.cells();
    const auto &bed = solver.bed();
    for (size_t i = 0; i < field.size(); ++i) {
      const auto &c = fluid[i];
      if (c.depth > wetFilm) {
        field[i] = {bed[i] + c.depth, c.qx / c.depth, c.qz / c.depth, foam[i]};
        highestStage = std::max(highestStage, field[i].elevation);
      } else {
        // Extrapolate the wet surface across the wet/dry seam. Sampling
        // the top of a dry rock here would pull water up the exposed face.
        float eta = 0.f;
        int count = 0;
        auto add = [&](size_t j) {
          if (fluid[j].depth > wetFilm) {
            eta += bed[j] + fluid[j].depth;
            ++count;
          }
        };
        if (i % Bed::nx) add(i - 1);
        if ((i + 1) % Bed::nx) add(i + 1);
        if (i >= Bed::nx) add(i - Bed::nx);
        if (i + Bed::nx < field.size()) add(i + Bed::nx);
        field[i] = {count ? eta / count : waterY, 0, 0, -1};
      }
    }
  }

  float transportedFoam(float x, float z) const {
    x = std::clamp(x, 0.f, float(Bed::nx - 1));
    z = std::clamp(z, 0.f, float(Bed::nz - 1));
    int ix = int(x), iz = int(z), jx = std::min(ix + 1, Bed::nx - 1);
    auto row = [&](int rowZ) {
      auto i = rowZ * Bed::nx;
      return foam[i + ix] + (x - ix) * (foam[i + jx] - foam[i + ix]);
    };
    float a = row(iz);
    return a + (z - iz) * (row(std::min(iz + 1, Bed::nz - 1)) - a);
  }

  void advance() {
    solver.advanceTicks();
    sampleFlow();
    const auto &fluid = solver.cells();
    for (int z = 0; z < Bed::nz; ++z) {
      for (int x = 0; x < Bed::nx; ++x) {
        int i = z * Bed::nx + x;
        auto &p = field[i];
        if (p.foam < 0) {
          nextFoam[i] = 0;
          continue;
        }
        float speed2 = p.vx * p.vx + p.vz * p.vz;
        float froude2 = speed2 / (config.gravity * fluid[i].depth);
        const auto &west = field[x == 0 ? i : i - 1];
        const auto &east = field[x + 1 == Bed::nx ? i : i + 1];
        const auto &north = field[z == 0 ? i : i - Bed::nx];
        const auto &south = field[z + 1 == Bed::nz ? i : i + Bed::nx];
        float convergence = (west.vx - east.vx + north.vz - south.vz) / (2.f * Bed::dx);
        // Entrained air originates at accelerating shallows and compressive
        // jumps. A passive tracer carries that air into the slower pool.
        float entrainment = std::clamp((froude2 - .45f) * .95f +
            std::max(0.f, convergence - .35f) * .58f, 0.f, 3.f);
        if (entrainment > 0) {
          float seconds = float(tick * dt);
          float pockets = noise(.53f * x + .65f * seconds, .49f * z - .88f * seconds);
          entrainment *= smooth((pockets - .30f) / .49f);
        }
        float carried = transportedFoam(x - p.vx * dt / Bed::dx,
                                        z - p.vz * dt / Bed::dx);
        nextFoam[i] = std::clamp(carried * (1.f - dt * .36f) +
                                 dt * entrainment * (1.f - carried), 0.f, 1.f);
        p.foam = nextFoam[i];
      }
    }
    foam.swap(nextFoam);
    ++tick;
  }

  void establishFlow() {
    std::fill(foam.begin(), foam.end(), 0.f);
    // Start captures with the current established around the scanned stones.
    tick = -3 * ticksPerSecond;
    while (tick < 0) advance();
  }

public:
  explicit CreekSurface(const std::vector<Vertex> &mesh)
      : solver(config, creek_bed::bake(mesh).height, config.upstreamStage),
        field(solver.cells().size()), foam(field.size()), nextFoam(field.size()) {
    establishFlow();
  }

  const auto &pixels() const { return field; }
  float highestSurface() const { return highestStage; }

  void disturb(float worldX, float worldZ) {
    solver.addRadialImpulse(worldX - Bed::minX, worldZ - Bed::minZ, .80f, 1.05f);
  }

  bool seek(double seconds, bool contactStudy = false) {
    double target = std::floor(seconds * ticksPerSecond + .0001);
    bool reset = target < tick || (contactStudy != replayContact && tick > 0);
    replayContact = contactStudy;
    if (reset) {
      solver = creek_flow::Solver(config, solver.bed(), config.upstreamStage);
      establishFlow();
    }
    if (target == tick) return reset;
    while (tick < target) {
      if (contactStudy && tick == 1.5 * ticksPerSecond)
        disturb(creekContact.x, creekContact.z);
      advance();
    }
    return true;
  }

  CreekSound listen(V3 ear, V3 right) const {
    CreekSound signal;
    signal.submerged = smooth((stage(ear.x, ear.z) - ear.y + .035f) / .15f);
    // Each site represents a square metre of running water. Weight its acoustic
    // power by distance, local speed and entrained air, then sum in stereo.
    constexpr int stride = std::max(1, int(1.f / Bed::dx + .5f));
    constexpr float reach = 12.f, spacing = stride * Bed::dx;
    auto first = [](float coordinate, int count) {
      int cell = int(std::clamp(coordinate, 0.f, float(count - 1)));
      return cell - cell % stride;
    };
    int x0 = first((ear.x - reach - Bed::minX) / Bed::dx, Bed::nx);
    int z0 = first((ear.z - reach - Bed::minZ) / Bed::dx, Bed::nz);
    for (int z = z0; z < Bed::nz && Bed::z(z) < ear.z + reach; z += stride)
      for (int x = x0; x < Bed::nx && Bed::x(x) < ear.x + reach; x += stride) {
        int i = z * Bed::nx + x;
        const auto &p = field[i];
        if (p.foam < 0.f)
          continue;
        V3 offset = {Bed::x(x) - ear.x, p.elevation - ear.y, Bed::z(z) - ear.z};
        float d2 = dot(offset, offset);
        if (d2 >= reach * reach)
          continue;
        float area =
            spacing * spacing * (1.f - d2 / (reach * reach)) / (2.25f + d2);
        float speed2 = p.vx * p.vx + p.vz * p.vz;
        float breaking = std::clamp(
            speed2 / (config.gravity * solver.cells()[i].depth) - .27f, 0.f,
            2.f);
        float pan = .79f * dot(offset, right) / std::sqrt(d2 + .25f);
        for (int side = 0; side < 2; ++side) {
          float power = area * (1.f + (side ? pan : -pan));
          signal.rush[side] += power * std::min(speed2, 5.f);
          signal.riffles[side] += power * (.85f * breaking + 1.9f * p.foam);
        }
      }
    for (int side = 0; side < 2; ++side) {
      signal.rush[side] = std::tanh(.65f * std::sqrt(signal.rush[side]));
      signal.riffles[side] = std::tanh(.96f * std::sqrt(signal.riffles[side]));
    }
    return signal;
  }

  float stage(float x, float z) const {
    const float dry = -std::numeric_limits<float>::infinity();
    if (x < Bed::minX || x > Bed::maxX || z < Bed::minZ || z > Bed::maxZ)
      return z < Bed::minZ && z >= -121.f && std::abs(x - streamCenter(z)) < streamWidth(z)
                 ? waterY : dry;
    // Match the GPU's linearly filtered texel-centre samples at the interface.
    float col = std::clamp((x - Bed::x(0)) / Bed::dx, 0.f, float(Bed::nx - 1));
    float row = std::clamp((z - Bed::z(0)) / Bed::dx, 0.f, float(Bed::nz - 1));
    int ix = int(col), iz = int(row);
    auto sample = [&](float SurfaceCell::*member) {
      auto alongRow = [&](int j) {
        int i = j * Bed::nx;
        float a = field[i + ix].*member;
        float b = field[i + std::min(ix + 1, Bed::nx - 1)].*member;
        return a + (col - ix) * (b - a);
      };
      float a = alongRow(iz);
      return a + (row - iz) * (alongRow(std::min(iz + 1, Bed::nz - 1)) - a);
    };
    return sample(&SurfaceCell::foam) < -.5f ? dry : sample(&SurfaceCell::elevation);
  }
};
} // namespace root_vault
