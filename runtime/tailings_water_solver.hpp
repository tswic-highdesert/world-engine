#pragma once
#include "mining_operations.hpp"
#include "planet_water.hpp"
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace planet::strip_mining {

// GPU-resident shallow-water solver for the Strip Mining Stage 2 Tailings Pond
// and Dam-Breach Valley Flood. Wraps the engine's existing 512x512 Saint-Venant
// `planet::WaterGrid` compute solver directly over the real planetary terrain +
// `PlanetVoxels` SDF (including the compacted earthen dam & carved V-notch).
class TailingsWaterSolver {
public:
  struct FloodMetrics {
    double pondVolumeM3 = 0.0;
    double downstreamVolumeM3 = 0.0;
    double totalVolumeM3 = 0.0;
    double downstreamPeakDepthM = 0.0;
    double downstreamMeanDepthM = 0.0;
    double downstreamMaxSpeedMps = 0.0;
    double inundatedAreaM2 = 0.0;
    double maxReachDownstreamM = 0.0;
    bool allFinite = true;
  };

private:
  static std::string buildProviderGLSL(const std::string &heightFnGLSL) {
    return heightFnGLSL + voxelVolumesGLSL + R"GLSL(
#define PLANET_TIDAL_BED 1
uniform dvec3 frameAnchor, frameEast, frameNorth;
uniform float tailingsPlane;
uniform vec2 pondCenterM;
uniform float pondFillRadiusM;
uniform float pondWaterStage;
uniform float pondMaxFillX;

float sculptField(vec3 p, float base) {
  for (int i = 0; i < voxelCount; ++i) {
    Sculpt s = brushLog[i];
    vec3 q = p - s.a.xyz;
    int kind = int(s.up.w);
    float d = brushDistance(p, s) - s.a.w;
    if (kind == 3) {
      float y = dot(q, s.up.xyz), r = length(q - s.up.xyz * y);
      float w = clamp((s.a.w - r) / max(.001, s.east.w), 0., 1.);
      if (abs(y) <= s.halfSize.y)
        base = mix(base, y, w * w * (3. - 2. * w));
    } else {
      if (kind == 2) {
        vec3 b = abs(vec3(dot(q, s.east.xyz), dot(q, s.up.xyz),
                          dot(q, cross(s.up.xyz, s.east.xyz)))) - s.halfSize.xyz;
        d = length(max(b, vec3(0))) + min(0., max(b.x, max(b.y, b.z)));
      } else if (kind == 4 || kind == 5) {
        d = benchDistance(q, s);
      } else if (kind == 6) {
        d = rampDistance(p, s);
      } else if (s.east.w > 0. && abs(d) < s.east.w + 2.) {
        d += s.east.w * (.55 * sin(.89 * q.x + .52 * q.y) * sin(.68 * q.z - .33 * q.y) +
                         .3 * cos(1.36 * q.y + .47 * q.z) +
                         .15 * sin(2.6 * q.x - .92 * q.z));
      }
      if (kind == 0 || kind == 4) {
        float blend = kind == 4 ? .28 : .65;
        float overlap = max(0., blend - abs(base + d));
        base = max(base, -d) + overlap * overlap / (4. * blend);
      } else {
        base = min(base, d);
      }
    }
  }
  return base;
}

float skyBed(vec3 datum, vec3 up, float h) {
  float hi = h + .625, lo = h - .625;
  for (int i = 0; i < voxelCount; ++i) {
    Sculpt s = brushLog[i];
    float a = dot(s.a.xyz - datum, up), b = dot(s.b.xyz - datum, up);
    hi = max(hi, max(a, b) + s.b.w + .625);
    lo = min(lo, min(a, b) - s.b.w - .625);
  }
  float previous = hi;
  for (float y = hi; y >= lo - .5;) {
    float v = sculptField(datum + y * up, y - h);
    if (v <= 0.) {
      float a = y, b = previous;
      for (int k = 0; k < 14; ++k) {
        float m = .5 * (a + b);
        if (sculptField(datum + m * up, m - h) <= 0.)
          a = m;
        else
          b = m;
      }
      return .5 * (a + b);
    }
    previous = y;
    y -= clamp(.7 * v, .15, 4.);
  }
  return h;
}

dvec3 waterDirection(vec2 metres) {
  dvec3 planar = (frameEast * double(metres.x) + frameNorth * double(metres.y)) / double(WORLD_RADIUS_M);
  return frameAnchor * sqrt(max(0.lf, 1.lf - dot(planar, planar))) + planar;
}

vec2 seedInlet(vec2 metres, int owner) { return vec2(0); }
float seedDryAge(vec2 metres, float bed) { return 19200.; }

float seedStage(vec2 metres, vec4 bed) {
  vec2 rel = metres - pondCenterM;
  if (length(rel) <= pondFillRadiusM && metres.x <= pondMaxFillX &&
      bed.r < pondWaterStage) {
    return pondWaterStage;
  }
  return 0.;
}

vec4 waterBed(vec2 metres) {
  dvec3 dir = waterDirection(metres);
  float h = tailingsTerrainHeight(dir, metres);
  if (voxelCount > 0) {
    vec3 d = vec3(dir);
    vec3 datum = vec3((dir - frameAnchor) * double(WORLD_RADIUS_M));
    if (voxelWaterColumn(datum, d)) {
      h = skyBed(datum, d, h);
    }
  }
  return vec4(h - tailingsPlane, 0., 0., 1.);
}
)GLSL";
  }

  static std::string planetTerrainProvider() {
    return fieldHostGLSL + unfoldGLSL(field::terrainFieldGLSL()) + R"GLSL(
float tailingsTerrainHeight(dvec3 dir, vec2 metres) {
  return ground(dir, cell).h;
}
)GLSL";
  }

  WaterGrid grid;
  VoxelVolumes bedVolumes;
  WaterGrid::Force force{};
  Axis anchor{0, 1, 0};
  Axis east{1, 0, 0};  // points straight down the valley (+X in grid)
  Axis north{0, 0, 1}; // points across the dam crest (+Z in grid)
  float cellSize = 1.25f;
  float planeAltM = 0.0f;
  float pondCenterX = -130.0f;
  float pondCenterZ = 0.0f;
  float pondFillRadiusM = 46.0f;
  float pondWaterStage = 20.0f;
  float damCrestX = -84.0f;
  bool seeded_ = false;
  bool synthetic_ = false;

  void bindCommon(Program &p, const PlanetVoxels &voxels,
                  const Surface *surface) {
    if (surface)
      surface->bindTerrainField(p);
    voxelCount(p, bedVolumes.bind(voxels, anchor * double(radius), 1200.0));
    glUniform3d(p.loc("frameAnchor"), anchor.x, anchor.y, anchor.z);
    glUniform3d(p.loc("frameEast"), east.x, east.y, east.z);
    glUniform3d(p.loc("frameNorth"), north.x, north.y, north.z);
    p.set("tailingsPlane", planeAltM);
    p.set("pondCenterM", pondCenterX, pondCenterZ);
    p.set("pondFillRadiusM", pondFillRadiusM);
    p.set("pondWaterStage", pondWaterStage);
    p.set("pondMaxFillX", damCrestX - 3.0f);
  }

  void configureFrame(const StripMineSite &site,
                      const std::function<double(Axis)> &baseHeight) {
    const auto df = site.tailingsDamFrame();
    const double shiftDownstream = 130.0;
    anchor = df.direction(shiftDownstream, 0.0);
    // Project valleyDown (df.east) orthogonal to anchor for tangent X axis.
    east = normalized(df.east - anchor * inner(df.east, anchor));
    north = normalized(wedge(anchor, east));

    pondCenterX = float(-shiftDownstream);
    pondCenterZ = 0.0f;
    pondFillRadiusM = float(site.tailings.basinRadiusM * 0.94);
    damCrestX = float(-shiftDownstream + site.tailings.basinRadiusM +
                      0.45 * site.tailings.damCrestWidthM);

    // Find safe reference plane below the lowest bed anywhere in the 640 m grid
    // so bed.r >= 4.0 everywhere (never clipped by -deepest, clean outflow rim).
    double minAlt = std::min(site.tailings.basinFloorAltM,
                             site.tailings.downstreamToeAltM);
    const double halfSpan = 0.5 * double(WaterGrid::side) * double(cellSize);
    for (int j = -8; j <= 8; ++j) {
      for (int i = -8; i <= 8; ++i) {
        double mx = (double(i) / 8.0) * halfSpan;
        double mz = (double(j) / 8.0) * halfSpan;
        Axis planar = (east * mx + north * mz) * (1.0 / radius);
        Axis d = normalized(anchor * std::sqrt(std::max(0.0, 1.0 - inner(planar, planar))) +
                            planar);
        minAlt = std::min(minAlt, baseHeight(d));
      }
    }
    planeAltM = float(minAlt - 6.0);
    pondWaterStage = float(site.tailings.waterLevelAltM - double(planeAltM));
    force = WaterGrid::Force{};
    force.swell = 0.0f;
  }

public:
  // Production planetary constructor (samples real Geography + PlanetVoxels).
  TailingsWaterSolver()
      : grid(buildProviderGLSL(planetTerrainProvider())), synthetic_(false) {}

  // Synthetic terrain constructor for deterministic unit tests (supply GLSL
  // function `float tailingsTerrainHeight(dvec3 dir, vec2 metres)`).
  explicit TailingsWaterSolver(const std::string &customHeightGLSL)
      : grid(buildProviderGLSL(customHeightGLSL)), synthetic_(true) {}

  bool active() const { return seeded_; }
  float cell() const { return cellSize; }
  float planeAltitudeM() const { return planeAltM; }
  Axis gridAnchor() const { return anchor; }
  Axis gridEast() const { return east; }
  Axis gridNorth() const { return north; }
  float damX() const { return damCrestX; }
  float pondX() const { return pondCenterX; }
  const WaterGrid &waterGrid() const { return grid; }

  GLuint surfaceTexture() const { return grid.surfaceTexture(); }
  GLuint shapeTexture() const { return grid.shapeTexture(); }
  GLuint stateTexture() const { return grid.stateTexture(); }
  GLuint bedTexture() const { return grid.bedTexture(); }
  GLuint ageTexture() const { return grid.ageTexture(); }

  void seed(const StripMineSite &site, const PlanetVoxels &voxels,
            const Surface *surface = nullptr,
            const std::function<double(Axis)> &syntheticHeight = {}) {
    if (!site.tailings.enabled) {
      seeded_ = false;
      return;
    }
    auto hFn = [&](Axis d) {
      if (syntheticHeight)
        return syntheticHeight(d);
      if (surface)
        return double(surface->ground(d.render()));
      return voxels.base(d);
    };
    configureFrame(site, hFn);
    constexpr int half = WaterGrid::side / 2;
    grid.seed(-half, -half, 0, 0, cellSize, nullptr, force,
              [&](Program &p) { bindCommon(p, voxels, surface); });
    // Let initial impounded tailings water settle quietly behind intact dam.
    grid.advance(16, force);
    grid.publish();
    seeded_ = true;
  }

  // Called immediately after carving the jagged V-notch breach in PlanetVoxels.
  // Refreshes the GPU shallow-water bed texture in-place over the breach zone
  // while preserving the impounded tailings volume behind the dam!
  void refreshDamBreachBed(const StripMineSite &site, const PlanetVoxels &voxels,
                           const Surface *surface = nullptr) {
    if (!seeded_ || !site.tailings.enabled)
      return;
    constexpr int half = WaterGrid::side / 2;
    const float segStartX = damCrestX - 24.0f;
    const float segEndX = damCrestX + float(site.tailings.damHeightM * 1.6 + 68.0);
    const float reach = 42.0f;

    int x0 = std::clamp(int(std::floor((segStartX - reach) / cellSize)) + half,
                        0, WaterGrid::side - 1);
    int x1 = std::clamp(int(std::ceil((segEndX + reach) / cellSize)) + half,
                        0, WaterGrid::side);
    int z0 = std::clamp(int(std::floor((-reach) / cellSize)) + half,
                        0, WaterGrid::side - 1);
    int z1 = std::clamp(int(std::ceil((reach) / cellSize)) + half,
                        0, WaterGrid::side);

    grid.refreshBed(x0, z0, x1 - x0, z1 - z0, [&](Program &p) {
      bindCommon(p, voxels, surface);
      p.set("changedSegment", segStartX, 0.0f, segEndX, 0.0f);
      p.set("changedRadius", reach);
    });
    grid.publish();
  }

  // Advance shallow-water fluid physics in small batches, publishing wetAge
  // continuously so the complete flood inundation swath leaves wet silt stains.
  void advance(int ticks, int publishInterval = 12) {
    if (!seeded_ || ticks <= 0)
      return;
    int rem = ticks;
    int stepBatch = std::max(1, publishInterval);
    while (rem > 0) {
      int n = std::min(rem, stepBatch);
      grid.advance(n, force);
      grid.publish();
      rem -= n;
    }
  }

  // Read back GPU shallow-water state and wetAge for quantitative verification.
  FloodMetrics measureFloodMetrics(const StripMineSite &site) const {
    FloodMetrics m;
    if (!seeded_)
      return m;
    auto state = grid.readState();
    std::vector<float> ages(size_t(WaterGrid::side) * WaterGrid::side);
    glGetTextureImage(grid.ageTexture(), 0, GL_RED, GL_FLOAT,
                      GLsizei(ages.size() * sizeof(float)), ages.data());

    constexpr int side = WaterGrid::side;
    constexpr int half = side / 2;
    const double cellArea = double(cellSize) * double(cellSize);
    const double downstreamCutoffX = double(damCrestX) + 6.0;
    double downstreamWetSum = 0.0;
    size_t downstreamWetCells = 0;

    for (int z = 0; z < side; ++z) {
      for (int x = 0; x < side; ++x) {
        size_t idx4 = grid.texel(x, z);
        size_t idx1 = idx4 / 4;
        float h = state[idx4];
        float qx = state[idx4 + 1];
        float qz = state[idx4 + 2];
        float foam = state[idx4 + 3];
        if (!std::isfinite(h) || !std::isfinite(qx) || !std::isfinite(qz) ||
            !std::isfinite(foam)) {
          m.allFinite = false;
          continue;
        }
        double mx = (double(x - half) + 0.5) * double(cellSize);
        double mz = (double(z - half) + 0.5) * double(cellSize);
        double vol = double(h) * cellArea;
        m.totalVolumeM3 += vol;

        double distPond = std::hypot(mx - double(pondCenterX), mz - double(pondCenterZ));
        if (mx < downstreamCutoffX && distPond <= site.tailings.basinRadiusM * 1.12) {
          m.pondVolumeM3 += vol;
        } else if (mx >= downstreamCutoffX) {
          m.downstreamVolumeM3 += vol;
          if (h > 0.02f) {
            m.downstreamPeakDepthM = std::max(m.downstreamPeakDepthM, double(h));
            downstreamWetSum += double(h);
            ++downstreamWetCells;
            double spd = std::hypot(double(qx), double(qz)) / std::max(1e-4, double(h));
            m.downstreamMaxSpeedMps = std::max(m.downstreamMaxSpeedMps, spd);
            m.maxReachDownstreamM =
                std::max(m.maxReachDownstreamM, mx - downstreamCutoffX);
          }
          if (h > 0.02f || ages[idx1] < 18000.0f) {
            m.inundatedAreaM2 += cellArea;
          }
        }
      }
    }
    if (downstreamWetCells > 0)
      m.downstreamMeanDepthM = downstreamWetSum / double(downstreamWetCells);
    return m;
  }
};

} // namespace planet::strip_mining
