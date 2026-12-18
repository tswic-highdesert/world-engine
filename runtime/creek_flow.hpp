#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace creek_flow {

// X crosses the creek, Z increases downstream. Bed and stage share a vertical
// datum in metres. Cells are stored at z * nx + x. A tick is simulated time.
struct Config {
  int nx = 0, nz = 0;
  float dx = 1.f, dz = 1.f, tickSeconds = 1.f / 60.f;
  float gravity = 9.81f, manning = .033f;          // m/s², s/m^(1/3)
  float upstreamStage = 0.f, inflowPerWidth = 0.f; // m, m²/s
  bool warmStart = false;
  // Initial stage at the last row and optional sustained tailwater stage (m).
  float initialDownstreamStage = std::numeric_limits<float>::quiet_NaN();
  float downstreamStage = std::numeric_limits<float>::quiet_NaN();
};

struct Cell {
  float depth = 0.f;
  float qx = 0.f, qz = 0.f; // depth-integrated discharge (m²/s)
};

class Solver {
public:
  Solver(Config config, std::vector<float> bedMeters,
         float initialSurfaceMeters)
      : config_(config), bed_(std::move(bedMeters)) {
    auto positive = [](float x) { return std::isfinite(x) && x > 0.f; };
    if (config.nx < 1 || config.nz < 1 ||
        config.nx > std::numeric_limits<int>::max() / config.nz ||
        bed_.size() != std::size_t(config.nx) * std::size_t(config.nz) ||
        !positive(config.dx) || !positive(config.dz) ||
        !positive(config.tickSeconds) || !positive(config.gravity) ||
        !std::isfinite(config.manning) || config.manning < 0 ||
        !std::isfinite(config.upstreamStage) ||
        !std::isfinite(config.inflowPerWidth) || config.inflowPerWidth < 0 ||
        std::isinf(config.initialDownstreamStage) ||
        std::isinf(config.downstreamStage) ||
        !std::isfinite(initialSurfaceMeters))
      throw std::invalid_argument(
          "Invalid creek grid, boundary or fluid parameters");
    state_.reserve(bed_.size());
    float endStage = std::isfinite(config.initialDownstreamStage)
                         ? config.initialDownstreamStage
                         : initialSurfaceMeters;
    for (int z = 0; z < config.nz; ++z) {
      float t = float(z) / std::max(1, config.nz - 1);
      float stage =
          initialSurfaceMeters + (endStage - initialSurfaceMeters) * t;
      for (int x = 0; x < config.nx; ++x) {
        float b = bed_[z * config.nx + x];
        if (!std::isfinite(b))
          throw std::invalid_argument("Invalid creek bed elevation");
        float h = std::max(0.f, stage - b);
        state_.push_back({h, 0.f, config.warmStart ? inflow(h) : 0.f});
      }
    }
    changes_.resize(state_.size());
    fluid_.resize(state_.size());
    wetFirst_.resize(config.nz, config.nx);
    wetLast_.resize(config.nz, -1);
    inlet_.reserve(config.nx);
    for (int x = 0; x < config.nx; ++x) {
      float h = std::max(0.f, config.upstreamStage - bed_[x]);
      // A subcritical headwater reservoir supplies the requested discharge.
      // At its shallow margins the critical-flow limit tends smoothly to zero.
      inlet_.push_back(primitive({h, 0.f, inflow(h)}, bed_[x]));
      inletWaveX_ = std::max(inletWaveX_, inlet_.back().speedX);
      inletWaveZ_ = std::max(inletWaveZ_, inlet_.back().speedZ);
    }
    waveX_ = inletWaveX_;
    waveZ_ = inletWaveZ_;
    for (int z = 0; z < config.nz; ++z)
      for (int x = 0; x < config.nx; ++x)
        updateFluid(x, z);
    if (std::isfinite(config.downstreamStage)) {
      for (int x = 0; x < config.nx; ++x) {
        int i = (config.nz - 1) * config.nx + x;
        float depth = std::max(0.f, config.downstreamStage - bed_[i]);
        tail_.push_back(
            {depth, std::sqrt(config.gravity * depth), fluid_[i].v, {}});
      }
      refreshTail(0.f);
    }
  }

  const std::vector<Cell> &cells() const { return state_; }
  const std::vector<float> &bed() const { return bed_; }
  const Cell &at(int x, int z) const {
    if (x < 0 || x >= config_.nx || z < 0 || z >= config_.nz)
      throw std::out_of_range("Creek cell outside grid");
    return state_[std::size_t(z) * config_.nx + x];
  }
  double volume() const {
    double h = 0;
    for (const Cell &cell : state_)
      h += cell.depth;
    return h * config_.dx * config_.dz;
  }
  // Signed m³ entering upstream and leaving downstream since initialization.
  double inletVolume() const { return inletVolume_; }
  double outletVolume() const { return outletVolume_; }

  // Ring of outward velocity for an object contact. Coordinates in metres are
  // relative to the lower grid edges. The impulse vanishes at the rim and
  // preserves the water volume.
  void addRadialImpulse(float xMeters, float zMeters, float radiusMeters,
                        float speedMetersPerSecond) {
    if (!std::isfinite(xMeters) || !std::isfinite(zMeters) ||
        !std::isfinite(radiusMeters) || radiusMeters <= 0.f ||
        !std::isfinite(speedMetersPerSecond))
      throw std::invalid_argument("Invalid radial creek impulse");
    auto extent = [](float edge, float spacing, int count) {
      return int(std::clamp(edge / spacing, 0.f, float(count - 1)));
    };
    int x0 = extent(xMeters - radiusMeters, config_.dx, config_.nx);
    int x1 = extent(xMeters + radiusMeters, config_.dx, config_.nx);
    int z0 = extent(zMeters - radiusMeters, config_.dz, config_.nz);
    int z1 = extent(zMeters + radiusMeters, config_.dz, config_.nz);
    for (int z = z0; z <= z1; ++z)
      for (int x = x0; x <= x1; ++x) {
        Cell &cell = state_[z * config_.nx + x];
        if (cell.depth <= dryDepth)
          continue;
        float sx = ((x + .5f) * config_.dx - xMeters) / radiusMeters;
        float sz = ((z + .5f) * config_.dz - zMeters) / radiusMeters;
        float t = std::hypot(sx, sz);
        if (t >= 1.f)
          continue;
        // The radial speed 6.75 t (1-t)^2 peaks at t=1/3. It has no singularity
        // at the contact point and a flat slope where it meets undisturbed
        // water.
        float q =
            cell.depth * speedMetersPerSecond * 6.75f * (1.f - t) * (1.f - t);
        cell.qx += q * sx;
        cell.qz += q * sz;
        updateFluid(x, z);
      }
    refreshTail(0.f);
  }

  void advanceTicks(unsigned count = 1) {
    for (unsigned i = 0; i < count; ++i) {
      double remaining = config_.tickSeconds;
      while (remaining > 0.) {
        double rate = double(waveX_) / config_.dx + double(waveZ_) / config_.dz;
        double dt = rate > 0. ? std::min(remaining, .44 / rate) : remaining;
        step(float(dt));
        remaining -= dt;
      }
    }
  }

private:
  static constexpr float dryDepth =
      .00001f; // retain film volume, damp its momentum
  struct Fluid {
    float surface, bed, u, v, speedX, speedZ;
  };
  struct Tailwater {
    float depth, celerity, reservoirVelocity;
    Fluid exterior;
  };
  std::vector<Tailwater> tail_;
  Config config_;
  std::vector<float> bed_;
  std::vector<Cell> state_, changes_;
  std::vector<Fluid> fluid_, inlet_;
  std::vector<int> wetFirst_, wetLast_;
  float waveX_ = 0, waveZ_ = 0, inletWaveX_ = 0, inletWaveZ_ = 0;
  double inletVolume_ = 0., outletVolume_ = 0.;

  float inflow(float h) const {
    return std::min(config_.inflowPerWidth, h * std::sqrt(config_.gravity * h));
  }
  Fluid primitive(Cell cell, float bed) const {
    float inv = cell.depth > dryDepth ? 1.f / cell.depth : 0.f;
    float u = cell.qx * inv, v = cell.qz * inv,
          c = std::sqrt(config_.gravity * cell.depth);
    return {bed + cell.depth, bed, u, v, std::abs(u) + c, std::abs(v) + c};
  }

  void updateFluid(int x, int z) {
    int i = z * config_.nx + x;
    Fluid &p = fluid_[i];
    p = primitive(state_[i], bed_[i]);
    if (state_[i].depth > 0.f) {
      wetFirst_[z] = std::min(wetFirst_[z], x);
      wetLast_[z] = std::max(wetLast_[z], x);
      waveX_ = std::max(waveX_, p.speedX);
      waveZ_ = std::max(waveZ_, p.speedZ);
    }
  }

  // Retain the outgoing shallow-water characteristic v+2c from the reach.
  // The reservoir supplies the incoming one, v_reservoir-2c_tail. Its mean
  // velocity adjusts over two seconds: short waves can radiate out, while
  // steady subcritical flow converges to the prescribed receiving-water stage.
  void refreshTail(float dt) {
    float blend = dt / (2.f + dt);
    for (int x = 0; x < int(tail_.size()); ++x) {
      int i = (config_.nz - 1) * config_.nx + x;
      auto &t = tail_[x];
      const Fluid &p = fluid_[i];
      float h = state_[i].depth, c = std::sqrt(config_.gravity * h);
      if (h > dryDepth && (p.v >= c || t.depth <= dryDepth)) {
        // No downstream characteristic enters a supercritical outfall.
        t.exterior = p;
        if (t.depth <= dryDepth)
          t.exterior.v = std::abs(p.v);
        t.reservoirVelocity = p.v;
      } else if (h <= dryDepth || p.v <= -c) {
        // At a dry front or full inflow the still receiving pool supplies both
        // characteristics.
        t.exterior = primitive({t.depth, 0.f, 0.f}, p.bed);
        t.reservoirVelocity = 0.f;
      } else {
        t.reservoirVelocity +=
            blend * (p.v + 2.f * (c - t.celerity) - t.reservoirVelocity);
        float dv = .5f * (t.reservoirVelocity - p.v) + (c - t.celerity);
        // If tailwater is below critical depth, the outlet chokes at v=c.
        dv = std::min(dv, (c - p.v) * (2.f / 3.f));
        float v = p.v + dv, cb = c - .5f * dv;
        float hb = std::max(0.f, h - .5f * dv * (c + cb) / config_.gravity);
        t.exterior = primitive({hb, v < 0.f ? 0.f : hb * p.u, hb * v}, p.bed);
      }
      waveX_ = std::max(waveX_, t.exterior.speedX);
      waveZ_ = std::max(waveZ_, t.exterior.speedZ);
    }
  }

  // Hydrostatic reconstruction against the higher bed at each shared face.
  // One Rusanov mass flux and one tangential flux serve both neighbours.
  // Subtracting each reconstructed pressure accounts for the bed force. The
  // omitted cell-centred pressure cancels between opposite faces, exactly.
  template <bool across>
  float face(const Fluid &a, const Fluid &b, int before, int after,
             float dtOverLength) {
    float crest = std::max(a.bed, b.bed);
    float hL = std::max(0.f, a.surface - crest),
          hR = std::max(0.f, b.surface - crest);
    if (hL == 0.f && hR == 0.f)
      return 0.f;
    float uL = across ? a.u : a.v, uR = across ? b.u : b.v;
    float vL = across ? a.v : a.u, vR = across ? b.v : b.u;
    // Cell wave speeds already bound the shallower reconstructed states.
    float speed =
        across ? std::max(a.speedX, b.speedX) : std::max(a.speedZ, b.speedZ);
    float qL = hL * uL, qR = hR * uR;
    float mass = .5f * (qL + qR - speed * (hR - hL));
    float advective = .5f * (qL * uL + qR * uR - speed * (qR - qL));
    float tangent = .5f * (qL * vL + qR * vR - speed * (hR * vR - hL * vL));
    float pressureJump = .25f * config_.gravity * (hR - hL) * (hR + hL);
    auto apply = [&](int index, float scale, float normal) {
      Cell &d = changes_[index];
      d.depth += scale * mass;
      d.qx += scale * (across ? normal : tangent);
      d.qz += scale * (across ? tangent : normal);
    };
    if (before >= 0)
      apply(before, -dtOverLength, advective + pressureJump);
    if (after >= 0)
      apply(after, dtOverLength, advective - pressureJump);
    return mass;
  }

  void step(float dt) {
    int nx = config_.nx, nz = config_.nz;
    float tx = dt / config_.dx, tz = dt / config_.dz;
    for (int z = 0; z < nz; ++z) {
      int first = z * nx, last = first + nx - 1;
      Fluid wall = fluid_[first];
      wall.u = -wall.u;
      face<true>(wall, fluid_[first], -1, first, tx);
      // A wet front can move through either face. Keep one dry neighbour on
      // each side of the occupied interval while skipping distant dry banks.
      int low = first + std::max(0, wetFirst_[z] - 1);
      int high = first + std::min(nx - 2, wetLast_[z]);
      for (int i = low; i <= high; ++i)
        face<true>(fluid_[i], fluid_[i + 1], i, i + 1, tx);
      wall = fluid_[last];
      wall.u = -wall.u;
      face<true>(fluid_[last], wall, last, -1, tx);
    }
    for (int x = 0; x < nx; ++x) {
      inletVolume_ += double(dt) * config_.dx *
                      face<false>(inlet_[x], fluid_[x], -1, x, tz);
      int last = (nz - 1) * nx + x;
      // With no receiving pool, pass outflow and reflect reversed flow.
      Fluid drain = fluid_[last];
      if (tail_.empty())
        drain.v = std::abs(drain.v);
      else
        drain = tail_[x].exterior;
      outletVolume_ += double(dt) * config_.dx *
                       face<false>(fluid_[last], drain, last, -1, tz);
    }
    for (int z = 0; z < nz - 1; ++z) {
      int low = z * nx + std::min(wetFirst_[z], wetFirst_[z + 1]);
      int high = z * nx + std::max(wetLast_[z], wetLast_[z + 1]);
      for (int i = low; i <= high; ++i)
        face<false>(fluid_[i], fluid_[i + nx], i, i + nx, tz);
    }
    waveX_ = inletWaveX_;
    waveZ_ = inletWaveZ_;
    for (int z = 0; z < nz; ++z) {
      wetFirst_[z] = nx;
      wetLast_[z] = -1;
      for (int x = 0; x < nx; ++x) {
        int i = z * nx + x;
        Cell &s = state_[i];
        Cell d = changes_[i];
        if (s.depth == 0.f && d.depth == 0.f)
          continue;
        changes_[i] = {};
        s.depth = std::max(0.f, s.depth + d.depth);
        if (s.depth <= dryDepth) {
          s.qx = s.qz = 0.f;
          updateFluid(x, z);
          continue;
        }
        s.qx += d.qx;
        s.qz += d.qz;
        // Semi-implicit Manning drag keeps the update dissipative near dry
        // banks.
        if (config_.manning > 0.f && (s.qx != 0.f || s.qz != 0.f)) {
          float speed = std::sqrt(s.qx * s.qx + s.qz * s.qz) / s.depth;
          float drag = dt * config_.gravity * config_.manning *
                       config_.manning * speed / (s.depth * std::cbrt(s.depth));
          s.qx /= 1.f + drag;
          s.qz /= 1.f + drag;
        }
        updateFluid(x, z);
      }
    }
    refreshTail(dt);
  }
};
} // namespace creek_flow
