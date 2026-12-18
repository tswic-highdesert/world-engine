#pragma once
#include "planet_geography.hpp"
#include "planet_surface_shaders.hpp"
#include "planet_voxels.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace planet::caves {

enum class CaveKind : uint8_t {
  None = 0,
  LimestoneGrotto = 1,
  BasaltLavaTube = 2,
  CoastalSeaCave = 3,
};

struct SplineNode {
  double x = 0., alt = 0., z = 0.; // Local metres: east, altitude (datum), north
  double width = 5.0;              // Full width in metres
  double height = 5.5;             // Full floor-to-crown height in metres
  double shelfWidth = 0.0;         // Side shelf/bench ledge width
};

struct Skylight {
  Axis bottom{}; // World-space floor point directly below shaft
  Axis top{};    // World-space surface breach point
  double radius = 3.2;
  double length = 12.0;
};

struct CrystalCluster {
  Axis position{};
  V3 normal{0, 1, 0};
  float scale = 1.f;
  float hueMix = 0.f; // 0 = warm geothermal amber-gold, 1 = mineral cyan-teal
  uint32_t seed = 0;
};

struct Speleothem {
  Axis base{};
  Axis axisDir{0, -1, 0};
  float length = 2.0f;
  float baseRadius = 0.25f;
  float tipRadius = 0.025f;
  bool hanging = true; // true = stalactite, false = stalagmite
  uint32_t seed = 0;
};

struct HangingFoliage {
  Axis top{};
  V3 outward{0, 0, 1};
  float length = 2.2f;
  float scale = 1.f;
  bool isFern = false; // false = hanging root/liana strand, true = arch fern tuft
  uint32_t seed = 0;
};

struct CavePool {
  Axis center{};
  Axis east{}, north{}, up{};
  double radiusX = 6.0;
  double radiusZ = 6.0;
  double waterLevel = 0.0;
  double bedDepth = 1.4;
  bool isSeaCave = false;
};

struct CaveSample {
  float enclosure = 0.f;      // 0 outside -> ~1 deep inside
  float skyVisibility = 1.f;  // 1 outside -> ~0 deep inside
  float dripIntensity = 0.f;  // 0..1 water-drip acoustic & wet sheen factor
  float reverbDecay = 0.f;    // 0..1 cavern acoustic reverb factor
  int caveIndex = -1;
  CaveKind kind = CaveKind::None;
};

struct CaveGpuUniforms {
  int kind = 0;
  V3 portalRel{};
  V3 portalDir{0, 0, 1};
  V3 skylightRel{};
  V3 skylightDir{0, 1, 0};
  float skylightRadius = 0.f;
  V3 poolRel{};
  float poolLevel = 0.f;
  float poolRadius = 0.f;
  float enclosure = 0.f;
  float time = 0.f;
  int crystalCount = 0;
  std::array<V3, 8> crystalPos{};
  std::array<V3, 8> crystalCol{};
};

struct CaveSystem {
  CaveKind kind = CaveKind::None;
  std::string name;
  uint64_t seed = 0;
  Axis originDir{0, 1, 0};
  Axis east{1, 0, 0};
  Axis north{0, 0, 1};
  double baseElevation = 0.;

  std::vector<SplineNode> nodes;
  std::vector<Axis> centerline;      // World-space centerline (floor + 1.8m)
  std::vector<double> floorAlts;     // Target walkable floor altitude along centerline
  std::vector<double> ceilingAlts;   // Target vault crown altitude along centerline
  std::vector<double> widths;        // Width along centerline

  Axis portalCenter{};
  Axis portalInward{};
  double portalWidth = 9.0;
  double portalHeight = 7.5;
  double boundingRadius = 110.0;
  double idealTime = 0.0;

  std::vector<Skylight> skylights;
  std::vector<CrystalCluster> crystals;
  std::vector<Speleothem> speleothems;
  std::vector<HangingFoliage> hanging;
  std::optional<CavePool> pool;
  std::vector<PlanetVoxels::Edit> edits;

  Axis dirAt(double x, double z) const {
    return normalized(originDir + (east * x + north * z) * (1.0 / double(radius)));
  }

  Axis toWorld(double x, double alt, double z) const {
    return dirAt(x, z) * (double(radius) + alt);
  }

  V3 toLocal(Axis worldPos) const {
    double alt = PlanetVoxels::altitude(worldPos);
    Axis d = normalized(worldPos) - originDir;
    double x = inner(d, east) * double(radius);
    double z = inner(d, north) * double(radius);
    return {float(x), float(alt), float(z)};
  }

  static SplineNode catmullRom(const SplineNode &p0, const SplineNode &p1,
                               const SplineNode &p2, const SplineNode &p3,
                               double t) {
    double t2 = t * t, t3 = t2 * t;
    auto interp = [&](double a, double b, double c, double d) {
      return 0.5 * ((2.0 * b) + (-a + c) * t +
                    (2.0 * a - 5.0 * b + 4.0 * c - d) * t2 +
                    (-a + 3.0 * b - 3.0 * c + d) * t3);
    };
    return {interp(p0.x, p1.x, p2.x, p3.x),
            interp(p0.alt, p1.alt, p2.alt, p3.alt),
            interp(p0.z, p1.z, p2.z, p3.z),
            std::max(3.4, interp(p0.width, p1.width, p2.width, p3.width)),
            std::max(3.6, interp(p0.height, p1.height, p2.height, p3.height)),
            std::max(0.0, interp(p0.shelfWidth, p1.shelfWidth, p2.shelfWidth,
                                 p3.shelfWidth))};
  }

  SplineNode evalSpline(double u) const {
    if (nodes.empty())
      return {};
    if (nodes.size() == 1)
      return nodes.front();
    double s = std::clamp(u, 0.0, 1.0) * double(nodes.size() - 1);
    size_t i1 = std::min(size_t(std::floor(s)), nodes.size() - 2);
    double t = s - double(i1);
    size_t i0 = i1 > 0 ? i1 - 1 : 0;
    size_t i2 = i1 + 1;
    size_t i3 = std::min(i1 + 2, nodes.size() - 1);
    return catmullRom(nodes[i0], nodes[i1], nodes[i2], nodes[i3], t);
  }

  // Minimum vertical headroom (ceiling - floor) along the navigable interior spine.
  double minWalkableHeadroom(const PlanetVoxels &voxels) const {
    double minGap = std::numeric_limits<double>::infinity();
    for (size_t i = 2; i + 2 < centerline.size(); ++i) {
      Axis d = normalized(centerline[i]);
      double refAlt = 0.5 * (floorAlts[i] + ceilingAlts[i]);
      auto col = voxels.sampleColumn(d, refAlt);
      if (col.edited && std::isfinite(col.ceiling)) {
        double gap = col.ceiling - col.floor;
        if (gap < minGap)
          minGap = gap;
      }
    }
    return minGap;
  }
};

class CaveNetwork {
  static uint64_t splitmix(uint64_t &state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  static double rand01(uint64_t &state) {
    return double(splitmix(state) >> 11) * (1.0 / 9007199254740992.0);
  }
  static double randRange(uint64_t &state, double lo, double hi) {
    return lo + (hi - lo) * rand01(state);
  }

  static void makeFrame(Axis up, Axis forwardHint, Axis &east, Axis &north) {
    up = normalized(up);
    Axis t = forwardHint - up * inner(forwardHint, up);
    if (inner(t, t) < 1e-8) {
      Axis ref = std::abs(up.z) < 0.85 ? Axis{0, 0, 1} : Axis{0, 1, 0};
      t = ref - up * inner(ref, up);
    }
    north = normalized(t);
    east = normalized(wedge(north, up));
  }

  // Find a planetary daylight timestamp where the sun sits near `targetSinElev`
  // and optionally favors shining from `preferFrom` horizontally.
  static double findDaylightTime(Axis siteUp, Axis preferFrom,
                                 double targetSinElev, double horizWeight) {
    double bestT = 0.0;
    double bestScore = -1e18;
    const int steps = 180;
    for (int i = 0; i < steps; ++i) {
      double t = (double(i) / double(steps)) * double(dayLength);
      Axis s = axis(sunDirection(t));
      double elev = inner(s, siteUp);
      if (elev < 0.25)
        continue;
      Axis horiz = s - siteUp * elev;
      double hLen = std::sqrt(std::max(1e-12, inner(horiz, horiz)));
      double align = inner(horiz * (1.0 / hLen), preferFrom);
      double score = -std::abs(elev - targetSinElev) * 4.0 + horizWeight * align;
      if (score > bestScore) {
        bestScore = score;
        bestT = t;
      }
    }
    return bestT;
  }

  // Search for a steep, sunlit slope near a regional anchor.
  template <class HeightFn>
  static void surveyHillside(const HeightFn &heightAt, Axis regionCenter,
                             double offEastM, double offNorthM, double searchM,
                             double minElev, double maxElev,
                             Axis &outOrigin, Axis &outInward,
                             double &outElev) {
    Axis ref = std::abs(regionCenter.z) < 0.85 ? Axis{0, 0, 1} : Axis{0, 1, 0};
    Axis rEast = normalized(wedge(ref, regionCenter));
    Axis rNorth = wedge(regionCenter, rEast);
    Axis base = normalized(regionCenter +
                           (rEast * offEastM + rNorth * offNorthM) *
                               (1.0 / double(radius)));
    Axis bEast = normalized(wedge(ref, base));
    Axis bNorth = wedge(base, bEast);

    double bestScore = -1e18;
    outOrigin = base;
    outInward = bNorth;
    outElev = heightAt(base);

    const int grid = 7;
    for (int j = -grid; j <= grid; ++j) {
      for (int i = -grid; i <= grid; ++i) {
        double dx = (double(i) / grid) * searchM;
        double dz = (double(j) / grid) * searchM;
        Axis d = normalized(base + (bEast * dx + bNorth * dz) * (1.0 / double(radius)));
        double h0 = heightAt(d);
        if (h0 < minElev || h0 > maxElev)
          continue;

        Axis dE = normalized(wedge(ref, d));
        Axis dN = wedge(d, dE);
        double hE = heightAt(normalized(d + dE * (18.0 / double(radius))));
        double hW = heightAt(normalized(d - dE * (18.0 / double(radius))));
        double hN = heightAt(normalized(d + dN * (18.0 / double(radius))));
        double hS = heightAt(normalized(d - dN * (18.0 / double(radius))));
        double gx = (hE - hW) / 36.0;
        double gz = (hN - hS) / 36.0;
        double slope = std::hypot(gx, gz);
        if (slope < 0.14)
          continue;
        Axis uphill = normalized(dE * gx + dN * gz);
        double hIn25 = heightAt(normalized(d + uphill * (25.0 / double(radius))));
        double hIn55 = heightAt(normalized(d + uphill * (55.0 / double(radius))));
        double hOut18 = heightAt(normalized(d - uphill * (18.0 / double(radius))));
        double rise25 = hIn25 - h0;
        double rise55 = hIn55 - h0;
        double dropOut = h0 - hOut18;
        if (rise25 < 5.0 || rise55 < 10.0 || dropOut < 1.2)
          continue;

        double slopeScore = 1.0 - std::abs(slope - 0.45) * 1.5;
        double score = slopeScore * 20.0 + std::min(rise55, 32.0) * 1.4 +
                       std::min(rise25, 18.0) * 1.2 + std::min(dropOut, 9.0) * 0.9;
        if (score > bestScore) {
          bestScore = score;
          outOrigin = d;
          outInward = uphill;
          outElev = h0;
        }
      }
    }
  }

  // Search for a steep coastal headland directly overlooking deep open surging ocean
  // (clear of any distant bay landmass so the arch frames pure surging ocean & horizon).
  template <class HeightFn>
  static void surveyCoastHeadland(const HeightFn &heightAt, Axis coastAnchor,
                                  Axis &outOrigin, Axis &outInward,
                                  double &outElev) {
    Axis ref = std::abs(coastAnchor.z) < 0.85 ? Axis{0, 0, 1} : Axis{0, 1, 0};
    Axis rEast = normalized(wedge(ref, coastAnchor));
    Axis rNorth = wedge(coastAnchor, rEast);

    double bestScore = -1e18;
    double fallbackScore = -1e18;
    Axis fallbackOrigin = normalized(coastAnchor + rEast * (640.0 / double(radius)));
    Axis fallbackInward = rNorth;
    double fallbackElev = heightAt(fallbackOrigin);
    outOrigin = fallbackOrigin;
    outInward = fallbackInward;
    outElev = fallbackElev;

    for (int j = -36; j <= 36; ++j) {
      for (int i = -36; i <= 36; ++i) {
        double dx = i * 90.0;
        double dz = j * 90.0;
        double distFromAnchor = std::hypot(dx, dz);
        if (distFromAnchor < 480.0 || distFromAnchor > 3400.0)
          continue;
        Axis d = normalized(coastAnchor +
                            (rEast * dx + rNorth * dz) * (1.0 / double(radius)));
        double h0 = heightAt(d);
        if (h0 < -2.4 || h0 > 4.5)
          continue;

        Axis dE = normalized(wedge(ref, d));
        Axis dN = wedge(d, dE);
        double hE = heightAt(normalized(d + dE * (16.0 / double(radius))));
        double hW = heightAt(normalized(d - dE * (16.0 / double(radius))));
        double hN = heightAt(normalized(d + dN * (16.0 / double(radius))));
        double hS = heightAt(normalized(d - dN * (16.0 / double(radius))));
        double gx = (hE - hW) / 32.0;
        double gz = (hN - hS) / 32.0;
        double slope = std::hypot(gx, gz);
        if (slope < 0.06)
          continue;
        Axis landward = normalized(dE * gx + dN * gz);
        // Require genuinely open deep ocean all the way to the horizon (35 km clear!).
        double hSea24 = heightAt(normalized(d - landward * (24.0 / double(radius))));
        double hSea80 = heightAt(normalized(d - landward * (80.0 / double(radius))));
        double hSea350 = heightAt(normalized(d - landward * (350.0 / double(radius))));
        double hSea2500 = heightAt(normalized(d - landward * (2500.0 / double(radius))));
        double hSea14000 = heightAt(normalized(d - landward * (14000.0 / double(radius))));
        double hSea32000 = heightAt(normalized(d - landward * (32000.0 / double(radius))));
        double hLand20 = heightAt(normalized(d + landward * (20.0 / double(radius))));
        double hLand40 = heightAt(normalized(d + landward * (40.0 / double(radius))));

        double score = std::min(hLand40, 26.0) * 1.4 + std::min(hLand20, 16.0) * 1.6 +
                       std::min(-hSea24, 6.0) * 2.8 + std::min(-hSea350, 20.0) * 0.5 +
                       std::min(-hSea32000, 60.0) * 0.4 + slope * 15.0 -
                       std::abs(h0 - 0.1) * 1.6;
        if (hSea24 < -0.5 && hSea80 < -1.5 && hSea350 < -3.0 && hLand40 > 3.5 &&
            score > fallbackScore) {
          fallbackScore = score;
          fallbackOrigin = d;
          fallbackInward = landward;
          fallbackElev = h0;
        }
        if (slope < 0.10)
          continue;
        if (hSea24 > -1.4 || hSea80 > -3.5 || hSea350 > -8.0 ||
            hSea2500 > -14.0 || hSea14000 > -20.0 || hSea32000 > -25.0)
          continue;
        if (hLand20 < 4.0 || hLand40 < 8.0)
          continue;

        if (score > bestScore) {
          bestScore = score;
          outOrigin = d;
          outInward = landward;
          outElev = h0;
        }
      }
    }
    if (bestScore <= -1e17 && fallbackScore > -1e17) {
      outOrigin = fallbackOrigin;
      outInward = fallbackInward;
      outElev = fallbackElev;
    }
  }

  // Sculpt the 3D spline into rugged, organic, non-cylindrical PlanetVoxels::Edit stamps.
  template <class HeightFn>
  static void carveCaveSystem(CaveSystem &cave, const HeightFn &heightAt,
                              uint64_t &rng) {
    using V = PlanetVoxels;
    cave.edits.clear();
    cave.centerline.clear();
    cave.floorAlts.clear();
    cave.ceilingAlts.clear();
    cave.widths.clear();

    const bool isGrotto = cave.kind == CaveKind::LimestoneGrotto;
    const bool isLava = cave.kind == CaveKind::BasaltLavaTube;
    const bool isSea = cave.kind == CaveKind::CoastalSeaCave;

    const V::Material rockMat = isGrotto ? V::Sandstone : V::Basalt;

    const int samples = isLava ? 20 : 16;
    std::vector<SplineNode> pts;
    pts.reserve(size_t(samples) + 1);
    for (int i = 0; i <= samples; ++i)
      pts.push_back(cave.evalSpline(double(i) / double(samples)));

    // 1. Solid rock massif envelope & rugged flanking portal cliff buttresses
    //    (placed BEFORE carve edits so Surface Nets meshes one seamless watertight rock
    //    arch and thick light-tight roof & side walls regardless of local ridge profile).
    const double minCover = isSea ? 6.2 : 5.8;
    const int coverStart = isSea ? 4 : 2;
    for (int i = coverStart; i <= samples; ++i) {
      const auto &s = pts[size_t(i)];
      double crown = s.alt + s.height;
      double terr = heightAt(cave.dirAt(s.x, s.z));
      double terrL = heightAt(cave.dirAt(s.x - s.width * 0.75, s.z));
      double terrR = heightAt(cave.dirAt(s.x + s.width * 0.75, s.z));
      double minTerr = std::min({terr, terrL, terrR});
      if (minTerr < crown + minCover) {
        // Full enclosing massif rock capsule covering floor, both walls, and thick roof!
        double wallR = s.width * 0.72 + 4.2;
        cave.edits.push_back(
            {V::Add, rockMat,
             cave.toWorld(s.x, s.alt - 4.5, s.z),
             cave.toWorld(s.x, crown + minCover * 0.65, s.z),
             wallR, isSea ? 1.15 : 1.30, {}});
        if (i >= coverStart && i <= coverStart + 3) {
          for (double side : {-1.0, 1.0}) {
            double bx = s.x + side * (s.width * 0.78 + randRange(rng, -0.3, 0.5));
            cave.edits.push_back(
                {V::Add, rockMat,
                 cave.toWorld(bx, s.alt - 5.0, s.z),
                 cave.toWorld(bx, crown + minCover * 0.48, s.z),
                 s.width * 0.50, isSea ? 1.05 : 1.35, {}});
          }
        }
      }
    }
    // Seal the far back wall of blind caves with a massive solid rock massif plug
    // so the back end never breaches the far side of a mountain or coastal ridge.
    {
      const auto &endN = pts.back();
      const auto &prevN = pts[pts.size() - 2];
      double dx = endN.x - prevN.x, dz = endN.z - prevN.z;
      double dLen = std::max(0.1, std::hypot(dx, dz));
      double px = endN.x + (dx / dLen) * 4.5;
      double pz = endN.z + (dz / dLen) * 4.5;
      cave.edits.push_back(
          {V::Add, rockMat,
           cave.toWorld(px, endN.alt - 6.0, pz),
           cave.toWorld(px, endN.alt + endN.height + 9.0, pz),
           endN.width * 1.45 + 4.0, 1.4, {}});
    }
    // For the Jungle Limestone Grotto, carve an open-sky sunlit approach clearing
    // just downhill of the entrance arch so the mossy arch and hanging ferns/roots
    // are framed cleanly in daylight without any foreground hillside hump blocking view.
    if (isGrotto) {
      const auto &p0 = pts[0];
      const auto &p1 = pts[1];
      cave.edits.push_back(
          {V::Carve, rockMat,
           cave.toWorld(p0.x, p0.alt + 5.8, p0.z - 12.0),
           cave.toWorld(p1.x, p1.alt + 5.2, p1.z - 5.5),
           p0.width * 0.78, 0.95, {}});
      cave.edits.push_back(
          {V::Carve, rockMat,
           cave.toWorld(p0.x, p0.alt + 12.5, p0.z - 14.0),
           cave.toWorld(p0.x, p0.alt + 11.5, p0.z - 4.5),
           p0.width * 0.88, 1.05, {}});
    }

    // 2. Carve the main 3D spline cavern with rugged, asymmetric natural arched walls
    //    and broad walkable floor!
    for (int i = 0; i < samples; ++i) {
      const auto &a = pts[size_t(i)];
      const auto &b = pts[size_t(i + 1)];
      double roughWall = isLava ? 1.12
                       : isGrotto ? 1.24
                       : (i <= 5 ? 0.48 : 0.98);

      double rLowA = std::max(2.3, a.width * 0.43);
      double rLowB = std::max(2.3, b.width * 0.43);
      double rLow = 0.5 * (rLowA + rLowB);
      double yLowA = a.alt + rLow * 0.80;
      double yLowB = b.alt + rLow * 0.80;

      // Twin asymmetric shoulder carves broaden the floor and break cylindrical uniformity.
      double spreadA = std::max(0.25, 0.48 * a.width - rLow * 0.78);
      double spreadB = std::max(0.25, 0.48 * b.width - rLow * 0.78);
      for (double side : {-1.0, 1.0}) {
        double asym = randRange(rng, 0.82, 1.18);
        cave.edits.push_back(
            {V::Carve, rockMat,
             cave.toWorld(a.x + side * spreadA * asym, yLowA + randRange(rng, -0.2, 0.45), a.z),
             cave.toWorld(b.x + side * spreadB * asym, yLowB + randRange(rng, -0.2, 0.45), b.z),
             rLow * randRange(rng, 0.92, 1.08), roughWall, {}});
      }
      // Clean walkable central floor corridor (moderate roughness so footing stays walkable).
      cave.edits.push_back(
          {V::Carve, rockMat,
           cave.toWorld(a.x, a.alt + rLow * 0.86, a.z),
           cave.toWorld(b.x, b.alt + rLow * 0.86, b.z),
           rLow * 0.96, 0.55, {}});

      // Irregular arched upper rock vault (taller & craggy -> dramatic natural stone arch).
      double rTop = std::max(1.9, 0.34 * 0.5 * (a.width + b.width));
      double archJitter = randRange(rng, -0.45, 0.75);
      double yTopA = a.alt + std::max(a.height - rTop * 0.88 + archJitter, rLow * 1.15);
      double yTopB = b.alt + std::max(b.height - rTop * 0.88 + archJitter, rLow * 1.15);
      cave.edits.push_back(
          {V::Carve, rockMat,
           cave.toWorld(a.x + randRange(rng, -0.6, 0.6), yTopA, a.z),
           cave.toWorld(b.x + randRange(rng, -0.6, 0.6), yTopB, b.z),
           rTop, roughWall * 1.12, {}});
    }

    // 3. Recessed subterranean emerald pool basin (Limestone Grotto).
    if (cave.pool && !cave.pool->isSeaCave) {
      const auto &pl = *cave.pool;
      double rimR = std::max(pl.radiusX, pl.radiusZ) * 0.74;
      cave.edits.push_back(
          {V::Carve, V::Sandstone,
           pl.center + pl.up * (-pl.bedDepth + 0.55),
           pl.center + pl.up * 1.4,
           rimR, 0.48, {}});
    }

    // 4. Sculpt rugged basalt side benches / fractured floor ledges in the Lava Tube
    //    and natural rimstone shelves / craggy arch ribs (clear of >= 2.5m walkable path).
    if (isLava) {
      for (int i = 3; i < samples - 2; i += 2) {
        const auto &s = pts[size_t(i)];
        const auto &n = pts[size_t(i + 1)];
        double side = (i % 4 == 1) ? 1.0 : -1.0;
        double lx0 = s.x + side * (s.width * 0.46);
        double lx1 = n.x + side * (n.width * 0.46);
        cave.edits.push_back(
            {V::Add, V::Basalt,
             cave.toWorld(lx0, s.alt - 0.15, s.z),
             cave.toWorld(lx1, n.alt - 0.15, n.z),
             1.25, 0.42, {}});
      }
    }

    // 5. Carve sun-aligned skylight shafts cleanly through the roof to open daylight!
    for (const auto &sk : cave.skylights) {
      Axis dir = normalized(sk.top - sk.bottom);
      Axis mid = sk.bottom + dir * (sk.length * 0.52);
      cave.edits.push_back(
          {V::Carve, rockMat, sk.bottom + dir * 2.2, mid, sk.radius * 0.94, 0.95, {}});
      cave.edits.push_back(
          {V::Carve, rockMat, mid, sk.top + dir * 6.0, sk.radius * 1.24, 1.15, {}});
    }

    // 6. Store dense centerline metadata for enclosure queries, cameras, and headroom tests.
    for (int i = 0; i <= samples; ++i) {
      const auto &s = pts[size_t(i)];
      cave.centerline.push_back(cave.toWorld(s.x, s.alt + 1.8, s.z));
      cave.floorAlts.push_back(s.alt);
      cave.ceilingAlts.push_back(s.alt + s.height);
      cave.widths.push_back(s.width);
    }

    const auto &pStart = pts[2];
    const auto &pNext = pts[4];
    cave.portalCenter = cave.toWorld(pStart.x, pStart.alt + pStart.height * 0.44, pStart.z);
    cave.portalInward = normalized(
        cave.toWorld(pNext.x, pNext.alt + pNext.height * 0.44, pNext.z) - cave.portalCenter);
    cave.portalWidth = pStart.width;
    cave.portalHeight = pStart.height;
  }

  template <class HeightFn>
  void buildJungleGrotto(const HeightFn &heightAt, Axis origin, Axis inward,
                         double baseElev, uint64_t seed) {
    uint64_t rng = seed ^ 0x4A554E474C454752ULL;
    CaveSystem cave;
    cave.kind = CaveKind::LimestoneGrotto;
    cave.name = "Jungle Limestone Grotto";
    cave.seed = seed;
    cave.originDir = normalized(origin);
    cave.baseElevation = baseElev;
    makeFrame(cave.originDir, inward, cave.east, cave.north);

    // Pick high tropical daylight shining onto the mossy entrance arch AND straight
    // down the skylight chimney onto the emerald subterranean pool!
    cave.idealTime = findDaylightTime(cave.originDir, cave.north * -1.0, 0.84, 0.75);
    Axis sunDir = axis(sunDirection(cave.idealTime));

    const double jitterA = randRange(rng, -1.2, 1.2);
    const double jitterB = randRange(rng, -1.5, 1.5);
    const double floorBase = baseElev - 0.3;
    cave.nodes = {
        {0.0, floorBase - 0.9, -12.0, 13.0, 9.6, 0.0},
        {0.3 + 0.25 * jitterA, floorBase - 0.2, 1.0, 11.4, 8.8, 0.0},
        {1.8 + jitterA, floorBase + 0.0, 14.0, 9.8, 7.8, 0.6},
        {2.6 + jitterB, floorBase - 0.2, 28.0, 16.0, 12.8, 1.2}, // Grand skylight cathedral
        {0.5 + jitterB, floorBase + 0.2, 42.0, 12.6, 10.0, 0.8},
        {-2.0 + jitterA, floorBase + 0.6, 54.0, 8.6, 7.0, 0.5},
    };

    // Sun-aligned skylight shaft: direct CSM sunlight blasts straight through the
    // karst ceiling right onto the shallow emerald subterranean pool!
    const auto &chamber = cave.nodes[3];
    double surfAbove = std::max(heightAt(cave.dirAt(chamber.x, chamber.z)),
                                chamber.alt + chamber.height + 6.5);
    Axis skBot = cave.toWorld(chamber.x, chamber.alt + 0.1, chamber.z);
    double rise = std::max(14.0, (surfAbove + 2.0) - (chamber.alt + 0.1));
    double sunUp = std::max(0.45, inner(sunDir, cave.originDir));
    Axis skTop = skBot + sunDir * (rise / sunUp);
    Axis skDiff = skTop - skBot;
    cave.skylights.push_back(
        {skBot, skTop, 3.8, std::sqrt(inner(skDiff, skDiff))});

    // Shallow emerald subterranean pool directly beneath the sunlit skylight!
    CavePool pool;
    pool.waterLevel = chamber.alt - 0.15;
    pool.center = cave.toWorld(chamber.x, pool.waterLevel, chamber.z);
    pool.up = normalized(pool.center);
    pool.east = cave.east;
    pool.north = cave.north;
    pool.radiusX = 6.2;
    pool.radiusZ = 7.0;
    pool.bedDepth = 1.55;
    pool.isSeaCave = false;
    cave.pool = pool;

    carveCaveSystem(cave, heightAt, rng);
    caves_.push_back(std::move(cave));
  }

  template <class HeightFn>
  void buildBasaltLavaTube(const HeightFn &heightAt, Axis origin, Axis inward,
                           double baseElev, uint64_t seed) {
    uint64_t rng = seed ^ 0x4C41564154554245ULL;
    CaveSystem cave;
    cave.kind = CaveKind::BasaltLavaTube;
    cave.name = "Highland Basalt Lava Tube";
    cave.seed = seed;
    cave.originDir = normalized(origin);
    cave.baseElevation = baseElev;
    makeFrame(cave.originDir, inward, cave.east, cave.north);

    // Bright highland afternoon daylight (never midnight stars!).
    cave.idealTime = findDaylightTime(cave.originDir, cave.east, 0.65, 0.35);

    const double bend = randRange(rng, -1.4, 1.4);
    const double floorBase = baseElev - 0.5;
    cave.nodes = {
        {0.0, floorBase - 0.6, -10.0, 10.2, 7.8, 0.0},
        {0.4, floorBase + 0.0, 2.0, 9.4, 7.6, 0.8},
        {-2.0 + bend, floorBase + 0.4, 16.0, 9.0, 7.5, 1.0},
        {-4.2 + bend, floorBase + 0.8, 31.0, 12.2, 9.6, 1.2}, // Grand crystal vault
        {-1.6 + bend, floorBase + 1.2, 46.0, 9.8, 8.0, 1.0},
        {1.8 + bend, floorBase + 1.6, 60.0, 8.2, 6.8, 0.8},
        {2.8 + bend, floorBase + 1.9, 70.0, 7.0, 5.8, 0.6},
    };

    // Narrow volcanic roof collapse skylight fissure in the far vault.
    const auto &vault = cave.nodes[4];
    double surfAbove = std::max(heightAt(cave.dirAt(vault.x, vault.z)),
                                vault.alt + vault.height + 6.5);
    Axis skBot = cave.toWorld(vault.x, vault.alt + 0.5, vault.z);
    Axis skTop = cave.toWorld(vault.x + 1.2, surfAbove + 2.0, vault.z - 1.5);
    Axis skDiff = skTop - skBot;
    cave.skylights.push_back(
        {skBot, skTop, 1.55, std::sqrt(inner(skDiff, skDiff))});

    carveCaveSystem(cave, heightAt, rng);
    caves_.push_back(std::move(cave));
  }

  template <class HeightFn>
  void buildCoastalSeaCave(const HeightFn &heightAt, Axis origin, Axis landward,
                           double baseElev, uint64_t seed) {
    uint64_t rng = seed ^ 0x5345414341564521ULL;
    CaveSystem cave;
    cave.kind = CaveKind::CoastalSeaCave;
    cave.name = "Coastal Sea Cave";
    cave.seed = seed;
    cave.originDir = normalized(origin);
    cave.baseElevation = baseElev;
    makeFrame(cave.originDir, landward, cave.east, cave.north);

    // Sunlit afternoon high over the seaward ocean so the surf blazes bright turquoise
    // against the shadowed wet rock arch!
    cave.idealTime = findDaylightTime(cave.originDir, cave.north * -1.0, 0.68, 0.65);

    const double curve = randRange(rng, -0.9, 0.9);
    // Project the seaward rock arch out over real -2.5..-4 m coastal surf water so
    // PlanetOcean renders deep surging turquoise swells straight through the arch mouth,
    // rising gently onto a damp dark basalt viewing shelf inside!
    cave.nodes = {
        {0.0, -3.6, -24.0, 17.0, 12.6, 0.0},
        {0.0, -3.0, -10.0, 15.2, 11.4, 0.0}, // Grand open seaward coastal rock arch
        {0.8 + curve, -2.2, 2.0, 13.4, 10.0, 0.5},
        {1.8 + curve, -1.0, 13.0, 11.6, 8.6, 0.8},
        {1.5 + curve, 0.85, 24.0, 10.2, 7.2, 0.9}, // Inner damp rocky viewing shelf
        {0.6 + curve, 1.45, 34.0, 8.2, 5.8, 0.6},
    };

    // Metadata for turquoise ceiling caustic bounce (water itself is rendered seamlessly
    // by PlanetOcean surging straight through the flooded rock arch!).
    CavePool seaRef;
    seaRef.waterLevel = 0.0;
    seaRef.center = cave.toWorld(0.4 + 0.3 * curve, 0.0, 6.0);
    seaRef.up = normalized(seaRef.center);
    seaRef.east = cave.east;
    seaRef.north = cave.north;
    seaRef.radiusX = 7.5;
    seaRef.radiusZ = 16.0;
    seaRef.bedDepth = 2.6;
    seaRef.isSeaCave = true;
    cave.pool = seaRef;

    carveCaveSystem(cave, heightAt, rng);
    caves_.push_back(std::move(cave));
  }

  std::vector<CaveSystem> caves_;

public:
  const std::vector<CaveSystem> &all() const { return caves_; }
  bool empty() const { return caves_.empty(); }

  const CaveSystem *find(CaveKind kind) const {
    for (const auto &c : caves_)
      if (c.kind == kind)
        return &c;
    return nullptr;
  }

  void clear() { caves_.clear(); }

  void build(const Geography &geo, uint64_t worldSeed) {
    caves_.clear();
    auto heightAt = [&](Axis d) { return double(geo.elevation(d)); };

    // 1. Jungle Limestone Grotto
    Axis jOrigin{}, jInward{};
    double jElev = 0.;
    surveyHillside(heightAt, normalized(axis(jungleRegion())), -4200.0, -2600.0,
                   1200.0, 42.0, 210.0, jOrigin, jInward, jElev);
    buildJungleGrotto(heightAt, jOrigin, jInward, jElev, worldSeed ^ 0x101ULL);

    // 2. Highland Basalt Lava Tube (placed high and dry on the Rift highland rim
    //    well clear of the central submerged Rift caldera lake and canonical shots!)
    Axis hOrigin{}, hInward{};
    double hElev = 0.;
    surveyHillside(heightAt, normalized(axis(mountainRegion())), 15500.0, -9500.0,
                   4800.0, 320.0, 1650.0, hOrigin, hInward, hElev);
    if (hElev < 260.0)
      surveyHillside(heightAt, normalized(axis(mountainRegion())), -14500.0, 8500.0,
                     5500.0, 320.0, 1650.0, hOrigin, hInward, hElev);
    buildBasaltLavaTube(heightAt, hOrigin, hInward, hElev, worldSeed ^ 0x202ULL);

    // 3. Coastal Sea Cave (overlooking open deep ocean surf)
    const Axis coastAnchor = normalized({0.661295438, 0.749249692, 0.036238696});
    Axis cOrigin{}, cLandward{};
    double cElev = 0.;
    surveyCoastHeadland(heightAt, coastAnchor, cOrigin, cLandward, cElev);
    buildCoastalSeaCave(heightAt, cOrigin, cLandward, cElev, worldSeed ^ 0x303ULL);
  }

  template <class HeightFn>
  void buildSynthetic(const HeightFn &heightAt, Axis origin, Axis inward,
                      CaveKind kind, uint64_t seed) {
    double h = heightAt(normalized(origin));
    if (kind == CaveKind::LimestoneGrotto)
      buildJungleGrotto(heightAt, origin, inward, h, seed);
    else if (kind == CaveKind::BasaltLavaTube)
      buildBasaltLavaTube(heightAt, origin, inward, h, seed);
    else if (kind == CaveKind::CoastalSeaCave)
      buildCoastalSeaCave(heightAt, origin, inward, h, seed);
  }

  std::vector<PlanetVoxels::Edit> collectEdits() const {
    std::vector<PlanetVoxels::Edit> out;
    for (const auto &c : caves_)
      out.insert(out.end(), c.edits.begin(), c.edits.end());
    return out;
  }

  // Root every stalactite, stalagmite, hanging root/fern, and glowing basalt crystal
  // cluster directly into the ACTUAL carved PlanetVoxels Surface Nets rock via raycasts
  // so zero formations ever float in mid-air!
  void populateFormations(const PlanetVoxels &voxels) {
    for (auto &cave : caves_) {
      uint64_t rng = cave.seed ^ 0xF02AA107ULL;
      cave.speleothems.clear();
      cave.crystals.clear();
      cave.hanging.clear();

      if (cave.kind == CaveKind::LimestoneGrotto) {
        // 1. Gnarled calcite stalactites rooted deeply into the real rock ceiling,
        //    and travertine stalagmites rooted deeply into the real rimstone floor!
        for (int i = 0; i < 42; ++i) {
          double u = randRange(rng, 0.20, 0.88);
          auto s = cave.evalSpline(u);
          double latFrac = (i % 2 == 0 ? 1.0 : -1.0) * randRange(rng, 0.14, 0.42);
          double px = s.x + latFrac * s.width;
          double pz = s.z + randRange(rng, -1.8, 1.8);
          Axis start = cave.toWorld(px, s.alt + s.height * 0.48, pz);
          Axis up = normalized(start);
          Axis hit{};
          if (voxels.raycast(start, up.render(), s.height * 0.85, hit)) {
            double ceilAlt = PlanetVoxels::altitude(hit);
            // Skip inside open skylight throat.
            bool inSkylight = false;
            for (const auto &sk : cave.skylights) {
              Axis d = hit - sk.bottom;
              Axis hz = d - up * inner(d, up);
              if (std::sqrt(inner(hz, hz)) < sk.radius * 1.10)
                inSkylight = true;
            }
            if (!inSkylight && ceilAlt > s.alt + 3.4) {
              double maxLen = std::min(3.3, ceilAlt - (s.alt + 2.9));
              if (maxLen > 0.75) {
                float len = float(randRange(rng, 0.75, maxLen));
                float rBase = float(randRange(rng, 0.16, 0.36));
                // Embed 0.65 m UP inside solid rock so root collar is 100% fused!
                Axis root = hit + up * 0.65;
                cave.speleothems.push_back(
                    {root, up * -1.0, len + 0.65f, rBase, rBase * 0.12f, true,
                     uint32_t(splitmix(rng))});
              }
            }
          }
        }
        // Stalagmites rooted firmly onto the real rimstone shelves flanking the gallery & pool.
        for (int i = 0; i < 24; ++i) {
          double u = randRange(rng, 0.28, 0.82);
          auto s = cave.evalSpline(u);
          double latFrac = (i % 2 == 0 ? 1.0 : -1.0) * randRange(rng, 0.30, 0.46);
          double px = s.x + latFrac * s.width;
          double pz = s.z + randRange(rng, -1.5, 1.5);
          Axis start = cave.toWorld(px, s.alt + s.height * 0.45, pz);
          Axis up = normalized(start);
          Axis hit{};
          if (voxels.raycast(start, (up * -1.0).render(), s.height * 0.80, hit)) {
            double flAlt = PlanetVoxels::altitude(hit);
            // Keep stalagmites out of deep pool center, rooting them on rimstone ledges.
            if (cave.pool && flAlt < cave.pool->waterLevel - 0.15)
              continue;
            float len = float(randRange(rng, 0.85, 2.55));
            float rBase = float(randRange(rng, 0.24, 0.48));
            Axis root = hit - up * 0.55;
            cave.speleothems.push_back(
                {root, up, len + 0.55f, rBase, rBase * 0.18f, false,
                 uint32_t(splitmix(rng))});
          }
        }
        // Hanging roots, woody lianas, and lush backlit entrance-arch ferns rooted into the
        // real mossy portal arch brow!
        for (int k = 0; k < 28; ++k) {
          double frac = -0.45 + 0.90 * (double(k) / 27.0);
          double u = randRange(rng, 0.11, 0.21);
          auto s = cave.evalSpline(u);
          double ox = s.x + frac * s.width;
          double oz = s.z + randRange(rng, -1.0, 1.5);
          Axis start = cave.toWorld(ox, s.alt + s.height * 0.35, oz);
          Axis up = normalized(start);
          Axis hit{};
          if (voxels.raycast(start, up.render(), s.height * 0.95, hit)) {
            bool fern = (k % 3 == 0);
            float len = float(randRange(rng, 1.6, 4.2) * (1.0 - 0.35 * std::abs(frac)));
            V3 outDir = unit((cave.portalInward * -1.0 + cave.east * (frac * 0.4)).render());
            cave.hanging.push_back(
                {hit + up * (fern ? -0.05 : 0.45), outDir, len,
                 float(randRange(rng, 0.95, 1.65)), fern,
                 uint32_t(splitmix(rng))});
          }
        }
        // Skylight rim hanging vines & ferns silhouetted in the sunbeam.
        if (!cave.skylights.empty()) {
          const auto &sk = cave.skylights.front();
          Axis skUp = normalized(sk.top);
          Axis skE{}, skN{};
          makeFrame(skUp, cave.north, skE, skN);
          for (int k = 0; k < 14; ++k) {
            double ang = (double(k) / 14.0) * 2.0 * pi + randRange(rng, -0.1, 0.1);
            Axis rimDir = skE * std::cos(ang) + skN * std::sin(ang);
            Axis probe = sk.bottom + skUp * (sk.length * 0.56);
            Axis hit{};
            if (voxels.raycast(probe, rimDir.render(), sk.radius * 2.4, hit)) {
              cave.hanging.push_back(
                  {hit + rimDir * 0.25, (rimDir * -1.0).render(),
                   float(randRange(rng, 1.8, 4.5)),
                   float(randRange(rng, 0.95, 1.45)), (k % 3 == 0),
                   uint32_t(splitmix(rng))});
            }
          }
        }
      } else if (cave.kind == CaveKind::BasaltLavaTube) {
        // 8 rich geothermal/mineral crystal clusters raycast-fused directly into the
        // ACTUAL dark fluted basalt walls and floor slab ledges!
        const std::array<double, 8> stations{0.28, 0.35, 0.42, 0.49, 0.56, 0.63, 0.71, 0.79};
        for (size_t idx = 0; idx < stations.size(); ++idx) {
          auto s = cave.evalSpline(stations[idx]);
          auto sNext = cave.evalSpline(std::min(1.0, stations[idx] + 0.04));
          Axis p0 = cave.toWorld(s.x, s.alt + 1.8, s.z);
          Axis p1 = cave.toWorld(sNext.x, sNext.alt + 1.8, sNext.z);
          Axis up = normalized(p0);
          Axis tang = normalized((p1 - p0) - up * inner(p1 - p0, up));
          Axis sideAxis = normalized(wedge(up, tang));
          double sideSign = (idx % 2 == 0) ? 1.0 : -1.0;
          // Cast ray laterally + slightly downward/upward from centerline to hit real basalt rock.
          double vertTilt = (idx % 3 == 0) ? -0.22 : (idx % 3 == 1 ? 0.08 : 0.26);
          Axis rayDir = normalized(sideAxis * sideSign + up * vertTilt);
          Axis hit{};
          Axis pos = p0 + sideAxis * (sideSign * s.width * 0.44);
          V3 normal = unit((sideAxis * (-sideSign) + up * 0.35).render());
          if (voxels.raycast(p0, rayDir.render(), s.width * 1.15, hit)) {
            // Embed base 0.28 m INTO the solid basalt wall so every crystal spire emerges
            // cleanly out of the rock fracture!
            pos = hit + rayDir * 0.22;
            // Compute local rock surface normal via central SDF differences.
            constexpr double eps = 0.25;
            V3 g{voxels.sample(hit + Axis{eps, 0, 0}).sdf -
                     voxels.sample(hit - Axis{eps, 0, 0}).sdf,
                 voxels.sample(hit + Axis{0, eps, 0}).sdf -
                     voxels.sample(hit - Axis{0, eps, 0}).sdf,
                 voxels.sample(hit + Axis{0, 0, eps}).sdf -
                     voxels.sample(hit - Axis{0, 0, eps}).sdf};
            if (dot(g, g) > 1e-6f)
              normal = unit(g);
          }
          // Warm geothermal amber-gold & glowing copper-orange dominant, with 2 cool
          // hydrothermal cyan-teal accents for rich mineral color contrast.
          float hueMix = (idx == 2 || idx == 5) ? 0.90f : float(randRange(rng, 0.0, 0.14));
          float scale = float(randRange(rng, 0.95, 1.48));
          cave.crystals.push_back(
              {pos, normal, scale, hueMix, uint32_t(splitmix(rng))});
        }
      }
    }
  }

  // Smooth subterranean enclosure & sky-occlusion factor at any 3D planet point.
  CaveSample sample(const PlanetVoxels &voxels, Axis worldPos) const {
    CaveSample result{};
    const Axis up = normalized(worldPos);
    const double alt = PlanetVoxels::altitude(worldPos);

    int nearestIdx = -1;
    double nearestSplineDist = 1e18;
    double alongDepth = 0.0;
    double nearestWidth = 8.0;
    double skylightFactor = 0.0;

    for (size_t ci = 0; ci < caves_.size(); ++ci) {
      const auto &c = caves_[ci];
      Axis toOrigin = worldPos - c.portalCenter;
      if (inner(toOrigin, toOrigin) > (c.boundingRadius + 30.0) * (c.boundingRadius + 30.0))
        continue;
      for (size_t i = 0; i + 1 < c.centerline.size(); ++i) {
        double d = PlanetVoxels::distanceToSegment(worldPos, c.centerline[i],
                                                   c.centerline[i + 1]);
        if (d < nearestSplineDist) {
          nearestSplineDist = d;
          nearestIdx = int(ci);
          nearestWidth = 0.5 * (c.widths[i] + c.widths[i + 1]);
          alongDepth = double(i) / double(std::max<size_t>(1, c.centerline.size() - 1));
        }
      }
    }

    bool hasVoxelRoof = false;
    double roofThickness = 0.0;
    if (voxels.hasColumn(up)) {
      auto col = voxels.sampleColumn(up, alt);
      if (col.edited && std::isfinite(col.ceiling) && alt < col.ceiling + 0.5 &&
          alt >= col.floor - 1.5) {
        hasVoxelRoof = true;
        roofThickness = std::max(0.0, col.open - col.ceiling);
      }
    }

    if (nearestIdx < 0 && !hasVoxelRoof)
      return result;

    float enclosure = 0.f;
    if (nearestIdx >= 0) {
      const auto &c = caves_[size_t(nearestIdx)];
      if (hasVoxelRoof || nearestSplineDist < nearestWidth * 0.72) {
        double portalDist = std::sqrt(
            std::max(0.0, inner(worldPos - c.portalCenter, worldPos - c.portalCenter)));
        double insideSigned = inner(worldPos - c.portalCenter, c.portalInward);
        auto smooth01 = [](double edge0, double edge1, double x) {
          double t = std::clamp((x - edge0) / std::max(1e-6, edge1 - edge0), 0.0, 1.0);
          return t * t * (3.0 - 2.0 * t);
        };
        double portalEnc = smooth01(-2.5, std::max(11.0, c.portalWidth * 1.35), insideSigned);
        if (!hasVoxelRoof) {
          double radialMask = 1.0 - smooth01(nearestWidth * 0.52, nearestWidth * 0.80,
                                             nearestSplineDist);
          double depthMask = smooth01(0.08, 0.22, alongDepth);
          portalEnc *= radialMask * depthMask * 0.55;
        } else {
          double roofMask = smooth01(0.25, 2.2, roofThickness);
          double distMask = smooth01(1.0, std::max(10.0, c.portalWidth * 1.15), portalDist);
          portalEnc = std::max(portalEnc, 0.42 + 0.58 * roofMask * distMask);
        }

        for (const auto &sk : c.skylights) {
          Axis d = worldPos - sk.bottom;
          Axis horiz = d - up * inner(d, up);
          double r = std::sqrt(inner(horiz, horiz));
          double skyOpen = 1.0 - smooth01(sk.radius * 0.65, sk.radius * 2.6, r);
          skylightFactor = std::max(skylightFactor, skyOpen);
        }

        enclosure = float(std::clamp(portalEnc * (1.0 - 0.42 * skylightFactor), 0.0, 1.0));
        result.caveIndex = nearestIdx;
        result.kind = c.kind;
        result.enclosure = enclosure;
        result.skyVisibility = std::clamp(1.f - enclosure, 0.f, 1.f);
        result.dripIntensity = c.kind == CaveKind::LimestoneGrotto ? 0.92f
                             : c.kind == CaveKind::CoastalSeaCave  ? 0.55f
                                                                   : 0.24f;
        result.reverbDecay = c.kind == CaveKind::LimestoneGrotto ? 0.90f
                           : c.kind == CaveKind::BasaltLavaTube  ? 0.84f
                                                                 : 0.78f;
        return result;
      }
    }

    if (hasVoxelRoof) {
      double roofMask = std::clamp((roofThickness - 0.2) / 2.2, 0.0, 1.0);
      result.enclosure = float(0.55 + 0.40 * roofMask);
      result.skyVisibility = 1.f - result.enclosure;
      result.dripIntensity = 0.35f;
      result.reverbDecay = 0.72f;
    }
    return result;
  }

  CaveGpuUniforms gpuUniforms(const PlanetVoxels &voxels, Axis eyeD,
                              double time, double tideOffsetM = 0.0) const {
    CaveGpuUniforms u{};
    u.time = float(std::fmod(time, 1000.0));
    int bestIdx = -1;
    double bestDist2 = 280.0 * 280.0;
    for (size_t i = 0; i < caves_.size(); ++i) {
      Axis d = caves_[i].portalCenter - eyeD;
      double d2 = inner(d, d);
      if (d2 < bestDist2) {
        bestDist2 = d2;
        bestIdx = int(i);
      }
    }
    if (bestIdx < 0)
      return u;

    const auto &c = caves_[size_t(bestIdx)];
    u.kind = int(c.kind);
    u.portalRel = (c.portalCenter - eyeD).render();
    u.portalDir = c.portalInward.render();
    u.enclosure = sample(voxels, eyeD).enclosure;

    if (!c.skylights.empty()) {
      const auto &sk = c.skylights.front();
      u.skylightRel = (sk.bottom - eyeD).render();
      u.skylightDir = normalized(sk.top - sk.bottom).render();
      u.skylightRadius = float(sk.radius);
    }
    if (c.pool) {
      const auto &pl = *c.pool;
      double lvl = pl.isSeaCave ? tideOffsetM : pl.waterLevel;
      Axis pCenter = normalized(pl.center) * (double(radius) + lvl);
      u.poolRel = (pCenter - eyeD).render();
      u.poolLevel = float(lvl);
      u.poolRadius = float(std::max(pl.radiusX, pl.radiusZ));
    }
    u.crystalCount = int(std::min<size_t>(c.crystals.size(), 8));
    for (int i = 0; i < u.crystalCount; ++i) {
      const auto &cr = c.crystals[size_t(i)];
      u.crystalPos[size_t(i)] = (cr.position - eyeD).render();
      V3 amber{1.65f, 0.64f, 0.14f};
      V3 teal{0.16f, 1.18f, 1.38f};
      u.crystalCol[size_t(i)] =
          amber * (1.f - cr.hueMix) + teal * cr.hueMix;
    }
    return u;
  }

  static bool isCaveShot(const std::string &shot) {
    return shot == "cave-jungle-arch" || shot == "cave-jungle-interior" ||
           shot == "cave-lava-tube" || shot == "cave-sea-arch";
  }

  double shotTimeOffset(const std::string &shot) const {
    if (shot == "cave-jungle-arch" || shot == "cave-jungle-interior")
      if (const auto *c = find(CaveKind::LimestoneGrotto))
        return c->idealTime;
    if (shot == "cave-lava-tube")
      if (const auto *c = find(CaveKind::BasaltLavaTube))
        return c->idealTime;
    if (shot == "cave-sea-arch")
      if (const auto *c = find(CaveKind::CoastalSeaCave))
        return c->idealTime;
    return 0.0;
  }

  const char *placeShotCamera(const std::string &shot, const PlanetVoxels &voxels,
                              FlightFrame &camera, float &cameraFov) const {
    auto placeAt = [&](Axis eye, Axis target, float fov) {
      Axis up = normalized(eye);
      double alt = PlanetVoxels::altitude(eye);
      Axis aim = normalized(target - eye);
      cameraFov = fov;
      camera.place(up.render(), alt, aim.render(),
                   std::asin(std::clamp(inner(aim, up), -1.0, 1.0)));
    };

    if (shot == "cave-jungle-arch") {
      const auto *c = find(CaveKind::LimestoneGrotto);
      if (!c)
        return "Jungle Limestone Grotto";
      // Stand close outside the mossy sunlit limestone entrance arch, framing the
      // fern-and-root-draped arch brow monumentally around the shadowy stalactite
      // cavern and glowing emerald skylight pool deep inside!
      auto sPortal = c->evalSpline(0.12);
      auto sChamber = c->evalSpline(0.56);
      Axis target = c->toWorld(sChamber.x, sChamber.alt + 2.8, sChamber.z);
      Axis bestEye = c->toWorld(sPortal.x - 0.8, sPortal.alt + 2.8, sPortal.z - 7.5);
      for (double distOut : {7.5, 6.2, 5.0, 9.5}) {
        double ex = sPortal.x - 0.8;
        double ez = sPortal.z - distOut;
        Axis dEye = c->dirAt(ex, ez);
        auto col = voxels.sampleColumn(dEye, sPortal.alt + 4.0);
        double floorH = col.edited ? col.floor : sPortal.alt;
        double eyeAlt = std::max(floorH + 2.3, sPortal.alt + 2.6);
        Axis cand = c->toWorld(ex, eyeAlt, ez);
        Axis aim = normalized(target - cand);
        Axis hit{};
        if (!voxels.raycast(cand, aim.render(), distOut + 14.0, hit)) {
          bestEye = cand;
          break;
        }
      }
      placeAt(bestEye, target, 1.15f);
      return "Jungle Limestone Grotto Arch";
    }
    if (shot == "cave-jungle-interior") {
      const auto *c = find(CaveKind::LimestoneGrotto);
      if (!c)
        return "Jungle Limestone Grotto Interior";
      // Inside the Limestone Grotto gallery looking into the grand vaulted cathedral chamber
      // with stalactites, stalagmites, glowing emerald pool, and dramatic sunbeam skylight shaft!
      auto sEye = c->evalSpline(0.30);
      auto sLook = c->evalSpline(0.58);
      Axis dEye = c->dirAt(sEye.x - 1.2, sEye.z);
      double floorH = voxels.sampleColumn(dEye, sEye.alt + 2.8).floor;
      Axis eye = c->toWorld(sEye.x - 1.2, std::max(floorH, sEye.alt) + 2.3, sEye.z);
      Axis target = c->toWorld(sLook.x + 0.4, sLook.alt + 4.0, sLook.z);
      placeAt(eye, target, 1.16f);
      return "Jungle Limestone Grotto Interior";
    }
    if (shot == "cave-lava-tube") {
      const auto *c = find(CaveKind::BasaltLavaTube);
      if (!c)
        return "Highland Basalt Lava Tube";
      // Deep inside the dark Highland Basalt Lava Tube looking down the curving fluted
      // volcanic vault lined with glowing amber/teal crystal clusters & fractured floor slabs.
      auto sEye = c->evalSpline(0.26);
      auto sLook = c->evalSpline(0.60);
      Axis dEye = c->dirAt(sEye.x + 0.5, sEye.z);
      double floorH = voxels.sampleColumn(dEye, sEye.alt + 2.5).floor;
      Axis eye = c->toWorld(sEye.x + 0.5, std::max(floorH, sEye.alt) + 2.2, sEye.z);
      Axis target = c->toWorld(sLook.x - 0.4, sLook.alt + 2.4, sLook.z);
      placeAt(eye, target, 1.10f);
      return "Highland Basalt Lava Tube";
    }
    if (shot == "cave-sea-arch") {
      const auto *c = find(CaveKind::CoastalSeaCave);
      if (!c)
        return "Coastal Sea Cave";
      // Stand inside the dark wet Coastal Sea Cave looking out through the towering
      // natural rock arch onto blazing sunlit surging turquoise ocean surf & sky!
      auto sEye = c->evalSpline(0.56);
      auto sMouth = c->evalSpline(0.06);
      Axis dEye = c->dirAt(sEye.x + 1.0, sEye.z);
      double floorH = voxels.sampleColumn(dEye, sEye.alt + 2.4).floor;
      Axis eye = c->toWorld(sEye.x + 1.0, std::max(floorH + 1.9, 2.15), sEye.z);
      Axis target = c->toWorld(sMouth.x - 0.3, 1.8, sMouth.z - 40.0);
      placeAt(eye, target, 1.15f);
      return "Coastal Sea Cave";
    }
    return nullptr;
  }
};

// ============================================================================
// Procedural Subterranean Formations, Emerald Pool & Volumetric Sunbeam Renderer
// ============================================================================
class CaveRenderer {
  struct MeshVertex {
    V3 pos;
    V3 normal;
    V3 attr; // x = kind (0=limestone, 1=crystal, 2=root, 3=fern), y = hue/tint, z = ao/glow
  };

  struct PoolVertex {
    V3 pos;
    V3 normal;
    V3 uvKind; // xy = normalized [-1,1] organic coords, z = 0 (grotto pool)
  };

  struct BeamVertex {
    V3 pos;
    V3 normal;
    V3 uvCol; // x = along [0=top, 1=bottom], y = layer weight, z = warm/cool tint
  };

  struct CaveGpuMesh {
    Axis origin{};
    GLuint opaqueVao = 0, opaqueVbo = 0, opaqueIbo = 0;
    GLsizei opaqueCount = 0;
    GLuint poolVao = 0, poolVbo = 0, poolIbo = 0;
    GLsizei poolCount = 0;
    GLuint beamVao = 0, beamVbo = 0, beamIbo = 0;
    GLsizei beamCount = 0;

    CaveGpuMesh() = default;
    CaveGpuMesh(CaveGpuMesh &&o) noexcept
        : origin(o.origin),
          opaqueVao(o.opaqueVao), opaqueVbo(o.opaqueVbo), opaqueIbo(o.opaqueIbo),
          opaqueCount(o.opaqueCount),
          poolVao(o.poolVao), poolVbo(o.poolVbo), poolIbo(o.poolIbo),
          poolCount(o.poolCount),
          beamVao(o.beamVao), beamVbo(o.beamVbo), beamIbo(o.beamIbo),
          beamCount(o.beamCount) {
      o.opaqueVao = o.opaqueVbo = o.opaqueIbo = 0;
      o.poolVao = o.poolVbo = o.poolIbo = 0;
      o.beamVao = o.beamVbo = o.beamIbo = 0;
      o.opaqueCount = o.poolCount = o.beamCount = 0;
    }
    CaveGpuMesh &operator=(CaveGpuMesh &&o) noexcept {
      if (this != &o) {
        destroy();
        origin = o.origin;
        opaqueVao = o.opaqueVao; opaqueVbo = o.opaqueVbo; opaqueIbo = o.opaqueIbo;
        opaqueCount = o.opaqueCount;
        poolVao = o.poolVao; poolVbo = o.poolVbo; poolIbo = o.poolIbo;
        poolCount = o.poolCount;
        beamVao = o.beamVao; beamVbo = o.beamVbo; beamIbo = o.beamIbo;
        beamCount = o.beamCount;
        o.opaqueVao = o.opaqueVbo = o.opaqueIbo = 0;
        o.poolVao = o.poolVbo = o.poolIbo = 0;
        o.beamVao = o.beamVbo = o.beamIbo = 0;
        o.opaqueCount = o.poolCount = o.beamCount = 0;
      }
      return *this;
    }
    CaveGpuMesh(const CaveGpuMesh &) = delete;
    CaveGpuMesh &operator=(const CaveGpuMesh &) = delete;
    void destroy() {
      glDeleteBuffers(1, &opaqueIbo);
      glDeleteBuffers(1, &opaqueVbo);
      glDeleteVertexArrays(1, &opaqueVao);
      glDeleteBuffers(1, &poolIbo);
      glDeleteBuffers(1, &poolVbo);
      glDeleteVertexArrays(1, &poolVao);
      glDeleteBuffers(1, &beamIbo);
      glDeleteBuffers(1, &beamVbo);
      glDeleteVertexArrays(1, &beamVao);
      opaqueVao = opaqueVbo = opaqueIbo = 0;
      poolVao = poolVbo = poolIbo = 0;
      beamVao = beamVbo = beamIbo = 0;
    }
    ~CaveGpuMesh() { destroy(); }
  };

  static const std::string &opaqueVertSource() {
    static const std::string src = R"GLSL(#version 460 core
layout(location=0) in vec3 p;
layout(location=1) in vec3 n;
layout(location=2) in vec3 attr;
uniform mat4 vp;
uniform vec3 originRel;
out vec3 rel, normal, vAttr, localPos;
void main() {
  rel = originRel + p;
  normal = n;
  vAttr = attr;
  localPos = p;
  gl_Position = vp * vec4(rel, 1.0);
}
)GLSL";
    return src;
  }

  static const std::string &opaqueFragSource() {
    static const std::string src =
        std::string("#version 460 core\n") + gbuffer::outputs + pbrGLSL +
        skyProbeGLSL + shadowGLSL + farShadowGLSL + terrainLightGLSL + R"GLSL(
in vec3 rel, normal, vAttr, localPos;
uniform vec3 radial, skylightRel, poolRel;
uniform float altitude, caveTime, skylightRadius, poolRadius;
uniform sampler2D grain;
layout(location=0) out vec4 color;

float causticPattern(vec2 p, float t) {
  mat2 r1 = mat2(0.80, -0.60, 0.60, 0.80);
  vec2 q = r1 * p;
  float a = sin(p.x * 2.1 + t * 1.4 + sin(p.y * 1.7 - t * 1.1));
  float b = sin(q.x * 2.7 - t * 1.2 + cos(q.y * 2.3 + t * 0.9));
  return pow(clamp(0.5 + 0.25 * (a + b), 0.0, 1.0), 3.4);
}

void main() {
  vec3 n = normalize(normal);
  if (!gl_FrontFacing) n = -n;
  vec3 view = normalize(-rel);
  vec3 halfway = normalize(view + sun);
  float kind = vAttr.x;
  float param = vAttr.y;
  float skyOpen = clamp(vAttr.z, 0.025, 1.0);

  vec3 gA = texture(grain, localPos.xz * 0.24 + localPos.y * 0.11).rgb;
  vec3 gB = texture(grain, localPos.xy * 0.53 - localPos.z * 0.19).rgb;
  vec3 grit = mix(gA, gB, 0.45);
  vec3 albedo = vec3(0.18, 0.165, 0.14);
  float rough = 0.55;
  vec3 f0 = vec3(0.032);
  vec3 emission = vec3(0.0);

  if (kind < 0.5) {
    // Organic wet travertine/calcite stalactites & stalagmites (warm buff-ochre stone).
    float mineral = smoothstep(0.15, 0.85, 0.55 * grit.r + 0.45 * grit.g);
    albedo = mix(vec3(0.095, 0.088, 0.076), vec3(0.245, 0.215, 0.172), mineral);
    albedo *= 0.72 + 0.52 * grit.b;
    // Warm sunlit moss only on upward-facing sky-lit stalagmite/arch collars.
    float moss = smoothstep(0.38, 0.82, dot(n, radial)) * smoothstep(0.24, 0.62, skyOpen);
    albedo = mix(albedo, vec3(0.048, 0.125, 0.034) * (0.7 + 0.6 * grit.r), moss * 0.75);
    rough = mix(0.26, 0.56, grit.b);
    // Subtle warm skylight scatter + delicate emerald pool bounce ONLY close to the pool.
    if (skylightRadius > 0.5) {
      vec3 toSky = skylightRel - rel;
      float sd = length(toSky);
      vec3 sDir = toSky / max(0.1, sd);
      float bounce = max(0.08, dot(n, sDir)) * exp(-sd / (skylightRadius * 3.8));
      emission += albedo * vec3(0.68, 0.64, 0.48) * bounce * 0.80;
    }
    if (poolRadius > 0.5) {
      vec3 toPool = poolRel - rel;
      float pd = length(toPool);
      float caust = causticPattern(localPos.xz * 0.65 + localPos.y * 0.18, caveTime);
      float upFace = clamp(0.25 - 0.75 * dot(n, radial), 0.0, 1.0);
      float atten = exp(-pd / (poolRadius * 1.45));
      emission += albedo * vec3(0.08, 0.48, 0.36) * (0.25 + 1.10 * caust) * upFace * atten * 0.65;
    }
  } else if (kind < 1.5) {
    // Faceted volcanic geothermal/mineral crystal cluster: glossy translucent prism
    // with luminous internal core glow & dark crystalline depth on outer facets.
    vec3 amber = vec3(1.85, 0.68, 0.12);
    vec3 teal  = vec3(0.14, 1.32, 1.52);
    vec3 crystalCol = mix(amber, teal, clamp(param, 0.0, 1.0));
    albedo = crystalCol * 0.16;
    rough = 0.08;
    f0 = vec3(0.085);
    float core = clamp(vAttr.z, 0.0, 1.0);
    float rim = pow(1.0 - max(0.0, dot(n, view)), 2.2);
    float facetSparkle = pow(max(0.0, dot(n, normalize(view + vec3(0.2, 0.6, 0.3)))), 18.0);
    float pulse = 0.92 + 0.08 * sin(caveTime * 1.3 + localPos.x * 0.7 + localPos.z * 0.5);
    emission = crystalCol * (0.22 + 1.45 * pow(core, 1.35) + 0.65 * rim + 0.35 * facetSparkle) * pulse;
    skyOpen = 0.03;
  } else if (kind < 2.5) {
    // Draped woody hanging roots / liana tendrils.
    albedo = mix(vec3(0.062, 0.044, 0.028), vec3(0.132, 0.098, 0.058), grit.r);
    albedo = mix(albedo, vec3(0.048, 0.105, 0.036), 0.36 * grit.g);
    rough = 0.85;
  } else {
    // Crisp backlit entrance arch fern fronds.
    albedo = mix(vec3(0.038, 0.135, 0.028), vec3(0.128, 0.245, 0.048), clamp(param, 0.0, 1.0) * 0.65 + 0.35 * grit.r);
    rough = 0.48;
    float backlit = pow(clamp(dot(-view, sun), 0.0, 1.0), 2.2) * skyOpen;
    emission += vec3(0.18, 0.36, 0.05) * backlit * 0.65;
  }

  float a = rough * rough;
  float nl = max(0.0, dot(n, sun));
  float nv = max(0.001, dot(n, view));
  vec3 F = fresnelSchlick(f0, max(0.0, dot(view, halfway)));
  vec3 direct = (albedo * (1.0 - F) + F * PI * distributionGGX(max(dot(n, halfway), 0.0), a) * visibilityGGX(nv, nl, a)) * nl;
  float shadow = terrainShadow(rel, n, radial, altitude);
  vec3 lit = emission + direct * sunColorAt(radial, altitude) * shadow +
             surfaceAmbient(albedo, f0, rough, n, view, radial, skyOpen);
  storeMaterial(albedo, n);
  color = vec4(lit, 1.0);
}
)GLSL";
    return src;
  }

  static const std::string &casterFragSource() {
    static const std::string src = R"GLSL(#version 460 core
void main() {}
)GLSL";
    return src;
  }

  static const std::string &poolVertSource() {
    static const std::string src = R"GLSL(#version 460 core
layout(location=0) in vec3 p;
layout(location=1) in vec3 n;
layout(location=2) in vec3 uvKind;
uniform mat4 vp;
uniform vec3 originRel;
out vec3 rel, wNorm, vUvKind, localPos;
void main() {
  rel = originRel + p;
  wNorm = n;
  vUvKind = uvKind;
  localPos = p;
  gl_Position = vp * vec4(rel, 1.0);
}
)GLSL";
    return src;
  }

  static const std::string &poolFragSource() {
    static const std::string src =
        std::string("#version 460 core\n") + pbrGLSL + skyProbeGLSL +
        shadowGLSL + farShadowGLSL + terrainLightGLSL + R"GLSL(
in vec3 rel, wNorm, vUvKind, localPos;
uniform vec3 radial, skylightRel;
uniform float caveTime, skylightRadius;
uniform sampler2D grain, opaqueDepth, opaqueColor;
uniform float nearZ;
layout(location=0) out vec4 color;

float dripRipples(vec2 p, float t) {
  float r = 0.0;
  for (int i = 0; i < 4; ++i) {
    float fi = float(i);
    vec2 ctr = vec2(sin(fi * 2.31 + 0.7) * 2.4, cos(fi * 1.93 + 1.4) * 2.6);
    float phase = fract(t * (0.28 + 0.07 * fi) + fi * 0.27);
    float dist = length(p - ctr);
    float ring = dist - phase * 4.2;
    r += cos(ring * 14.0) * exp(-ring * ring * 6.5) * (1.0 - phase) * 0.048;
  }
  return r;
}

void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  float bgZ = texelFetch(opaqueDepth, px, 0).r;
  if (gl_FragCoord.z <= bgZ) discard;

  float ang = atan(vUvKind.y, vUvKind.x);
  float organicEdge = 1.0 + 0.12 * sin(ang * 3.0 + 0.4) + 0.07 * cos(ang * 5.0 - 0.9);
  float r2 = dot(vUvKind.xy, vUvKind.xy) / (organicEdge * organicEdge);
  if (r2 > 1.0) discard;

  vec3 view = normalize(-rel);
  float myDist = nearZ / max(gl_FragCoord.z, 1e-30);
  float bedDist = bgZ > 0.0 ? nearZ / max(bgZ, 1e-30) : myDist + 2.5;
  float depth = max(0.02, (bedDist - myDist) * max(0.28, abs(dot(view, radial))));

  vec3 up = normalize(wNorm);
  vec3 east = normalize(cross(abs(up.z) < 0.9 ? vec3(0,0,1) : vec3(0,1,0), up));
  vec3 north = cross(up, east);
  vec2 uv = vec2(dot(localPos, east), dot(localPos, north));
  float t = caveTime;
  float g1 = texture(grain, uv * 0.18 + vec2(t * 0.03, -t * 0.02)).r - 0.5;
  float g2 = texture(grain, uv * 0.41 - vec2(t * 0.04, t * 0.03)).g - 0.5;
  float rip = dripRipples(uv, t) + 0.028 * g1 + 0.020 * g2;
  float rip2 = dripRipples(uv + vec2(0.14, -0.11), t) + 0.024 * g2;
  vec3 n = normalize(up + east * rip + north * rip2);

  float nv = clamp(dot(n, view), 0.01, 1.0);
  float fres = 0.028 + 0.972 * pow(1.0 - nv, 4.2);

  vec3 bg = texelFetch(opaqueColor, px, 0).rgb;
  vec3 reflDir = reflect(-view, n);

  // Luminous emerald-jade subterranean grotto pool illuminated by the skylight sunbeam!
  vec3 toSk = rel - skylightRel;
  vec3 skPerp = toSk - radial * dot(toSk, radial);
  float skySpot = exp(-dot(skPerp, skPerp) / max(4.5, skylightRadius * skylightRadius * 1.75));
  float caust = pow(clamp(0.5 + 0.5 * sin(uv.x * 2.9 + t * 1.5 + sin(uv.y * 2.6 - t * 1.1)) *
                                       cos(uv.y * 3.1 - t * 1.2), 0.0, 1.0), 2.2);
  vec3 absorb = exp(-depth * vec3(0.65, 0.12, 0.19));
  vec3 waterGlow = vec3(0.032, 0.36, 0.27) * (0.28 + 1.85 * skySpot) * (1.0 - absorb.r);
  vec3 causticLight = vec3(0.14, 0.58, 0.42) * caust * (0.25 + 1.35 * skySpot) * exp(-depth * 0.38);
  vec3 refracted = bg * absorb + waterGlow + causticLight;
  vec3 skyMirror = skyReflection(reflDir, radial, sun, 0.05) * (0.22 + 1.10 * skySpot);
  vec3 lit = mix(refracted, skyMirror, clamp(fres * 0.82, 0.04, 0.86));
  float alpha = smoothstep(0.0, 0.12, depth) * (1.0 - smoothstep(0.74, 1.0, r2));
  color = vec4(lit, alpha);
}
)GLSL";
    return src;
  }

  static const std::string &beamVertSource() {
    static const std::string src = R"GLSL(#version 460 core
layout(location=0) in vec3 p;
layout(location=1) in vec3 n;
layout(location=2) in vec3 uvCol;
uniform mat4 vp;
uniform vec3 originRel;
out vec3 rel, wNorm, vUvCol, localPos;
void main() {
  rel = originRel + p;
  wNorm = n;
  vUvCol = uvCol;
  localPos = p;
  gl_Position = vp * vec4(rel, 1.0);
}
)GLSL";
    return src;
  }

  static const std::string &beamFragSource() {
    static const std::string src = R"GLSL(#version 460 core
in vec3 rel, wNorm, vUvCol, localPos;
uniform sampler2D sceneDepth, grain;
uniform float nearZ, caveTime, sunElevation;
layout(location=0) out vec4 color;
void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  float bgZ = texelFetch(sceneDepth, px, 0).r;
  float fragZ = gl_FragCoord.z;
  if (fragZ <= bgZ) discard;

  float myDist = nearZ / max(fragZ, 1e-30);
  float sceneDist = bgZ > 0.0 ? nearZ / max(bgZ, 1e-30) : myDist + 24.0;
  float softDepth = smoothstep(0.0, 2.8, sceneDist - myDist);

  vec3 view = normalize(-rel);
  vec3 n = normalize(wNorm);
  float edge = pow(abs(dot(n, view)), 2.35);
  float along = vUvCol.x; // 0 = top skylight lip, 1 = bottom pool/floor
  float fadeEnds = smoothstep(0.0, 0.16, along) * (1.0 - smoothstep(0.78, 1.0, along));

  // Crepuscular shaft striations + drifting sunlit mist motes inside the grotto!
  float ang = atan(n.z, n.x);
  float rays = 0.62 + 0.38 * sin(ang * 5.0 + 0.8) * cos(ang * 3.0 - 0.5);
  float wispA = texture(grain, vec2(localPos.x * 0.08 + caveTime * 0.014, localPos.y * 0.05 - caveTime * 0.018)).r;
  float wispB = texture(grain, vec2(localPos.z * 0.13 - caveTime * 0.011, localPos.y * 0.09 + caveTime * 0.012)).g;
  float mist = 0.52 + 0.76 * wispA * wispB;

  float day = smoothstep(0.05, 0.35, sunElevation);
  vec3 beamCol = mix(vec3(1.02, 0.92, 0.64), vec3(0.45, 0.72, 0.95), vUvCol.z);
  float strength = edge * fadeEnds * softDepth * rays * mist * day * vUvCol.y * 0.28;
  color = vec4(beamCol * strength, 0.0);
}
)GLSL";
    return src;
  }

  Program opaqueProg{opaqueVertSource().c_str(), opaqueFragSource().c_str()};
  Program casterProg{opaqueVertSource().c_str(), casterFragSource().c_str()};
  Program poolProg{poolVertSource().c_str(), poolFragSource().c_str()};
  Program beamProg{beamVertSource().c_str(), beamFragSource().c_str()};
  std::vector<CaveGpuMesh> meshes_;
  size_t builtCount_ = 0;
  size_t builtFormationHash_ = 0;

  static uint32_t hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
  }
  static float randF(uint32_t &s) {
    s = hash32(s + 0x9e3779b9u);
    return float(s & 0xffffu) / 65535.f;
  }

  static void orthoBasis(V3 n, V3 &t, V3 &b) {
    n = unit(n);
    V3 ref = std::abs(n.z) < 0.88f ? V3{0, 0, 1} : V3{0, 1, 0};
    t = unit(cross(ref, n));
    b = cross(n, t);
  }

  // High-detail organic gnarled dripstone tube (wide flared root collar, calcitic
  // drip beads, rounded natural tip — never a sharp low-poly pyramid!).
  static void appendTube(std::vector<MeshVertex> &verts,
                         std::vector<uint32_t> &inds, V3 base, V3 axisDir,
                         float length, float r0, float r1, int rings,
                         int segs, float kind, float param, float aoLo,
                         float aoHi, uint32_t seed, float fluteAmp = 0.16f,
                         bool flaredRoot = true) {
    V3 ax = unit(axisDir), t{}, b{};
    orthoBasis(ax, t, b);
    uint32_t v0 = uint32_t(verts.size());
    float phase = float(seed & 1023u) * 0.01f;
    for (int r = 0; r <= rings; ++r) {
      float u = float(r) / float(rings);
      float flare = flaredRoot ? (1.f + 0.85f * std::exp(-u * 6.5f)) : 1.f;
      float dripBead = flaredRoot ? (1.f + 0.14f * std::sin(u * 14.0f + phase) * (1.f - 0.5f * u)) : 1.f;
      float rad = (r0 + (r1 - r0) * std::pow(u, 0.78f)) * flare * dripBead;
      float bendX = std::sin(u * 2.4f + phase) * 0.045f * length * u;
      float bendZ = std::cos(u * 1.9f + phase * 1.3f) * 0.040f * length * u;
      V3 ctr = base + ax * (u * length) + t * bendX + b * bendZ;
      for (int s = 0; s <= segs; ++s) {
        float ang = (float(s) / float(segs)) * 6.2831853f;
        float flute = 1.f + fluteAmp * std::sin(ang * 5.f + phase + u * 3.0f) +
                      0.55f * fluteAmp * std::cos(ang * 3.f - u * 4.5f);
        V3 dir = t * std::cos(ang) + b * std::sin(ang);
        V3 pos = ctr + dir * (rad * flute);
        V3 nrm = unit(dir + ax * ((r0 - r1) / std::max(0.15f, length)));
        float ao = aoLo + (aoHi - aoLo) * u;
        verts.push_back({pos, nrm, {kind, param, ao}});
      }
    }
    int stride = segs + 1;
    for (int r = 0; r < rings; ++r) {
      for (int s = 0; s < segs; ++s) {
        uint32_t a = v0 + uint32_t(r * stride + s);
        uint32_t c = a + uint32_t(stride);
        inds.insert(inds.end(), {a, a + 1, c, a + 1, c + 1, c});
      }
    }
    uint32_t tipIdx = uint32_t(verts.size());
    verts.push_back({base + ax * (length + r1 * 0.8f), ax, {kind, param, aoHi}});
    uint32_t lastRing = v0 + uint32_t(rings * stride);
    for (int s = 0; s < segs; ++s)
      inds.insert(inds.end(), {lastRing + uint32_t(s), lastRing + uint32_t(s + 1), tipIdx});
  }

  static void appendCrystalSpire(std::vector<MeshVertex> &verts,
                                 std::vector<uint32_t> &inds, V3 base,
                                 V3 dir, float length, float radius,
                                 float hueMix) {
    V3 ax = unit(dir), t{}, b{};
    orthoBasis(ax, t, b);
    constexpr int sides = 6;
    float shaftLen = length * 0.74f;
    V3 tip = base + ax * length;

    for (int s = 0; s < sides; ++s) {
      float a0 = float(s) * (6.2831853f / sides);
      float a1 = float(s + 1) * (6.2831853f / sides);
      V3 d0 = t * std::cos(a0) + b * std::sin(a0);
      V3 d1 = t * std::cos(a1) + b * std::sin(a1);
      V3 p0 = base + d0 * radius;
      V3 p1 = base + d1 * radius;
      V3 p2 = base + ax * shaftLen + d1 * (radius * 0.84f);
      V3 p3 = base + ax * shaftLen + d0 * (radius * 0.84f);
      V3 faceN = unit(cross(p1 - p0, p3 - p0));
      uint32_t v = uint32_t(verts.size());
      verts.push_back({p0, faceN, {1.f, hueMix, 0.24f}});
      verts.push_back({p1, faceN, {1.f, hueMix, 0.24f}});
      verts.push_back({p2, faceN, {1.f, hueMix, 0.84f}});
      verts.push_back({p3, faceN, {1.f, hueMix, 0.84f}});
      inds.insert(inds.end(), {v, v + 1, v + 2, v, v + 2, v + 3});

      V3 tipN = unit(cross(p2 - p3, tip - p3));
      uint32_t vt = uint32_t(verts.size());
      verts.push_back({p3, tipN, {1.f, hueMix, 0.86f}});
      verts.push_back({p2, tipN, {1.f, hueMix, 0.86f}});
      verts.push_back({tip, tipN, {1.f, hueMix, 1.0f}});
      inds.insert(inds.end(), {vt, vt + 1, vt + 2});
    }
  }

  static void appendFernCluster(std::vector<MeshVertex> &verts,
                                std::vector<uint32_t> &inds, V3 anchor,
                                V3 outward, V3 up, float scale, uint32_t seed) {
    uint32_t s = seed;
    V3 side = unit(cross(up, outward));
    int fronds = 9;
    for (int f = 0; f < fronds; ++f) {
      float yaw = (-1.15f + 2.30f * (float(f) / float(fronds - 1))) + (randF(s) - 0.5f) * 0.25f;
      float droop = 0.20f + 0.65f * randF(s);
      V3 dir = unit(outward * std::cos(yaw) + side * std::sin(yaw) + up * (0.42f - droop));
      V3 fSide = unit(cross(up, dir));
      V3 fUp = unit(cross(dir, fSide));
      float len = (0.95f + 0.85f * randF(s)) * scale;
      float maxW = (0.18f + 0.09f * randF(s)) * scale;
      float tint = randF(s);
      constexpr int segs = 7;
      uint32_t v0 = uint32_t(verts.size());
      for (int i = 0; i <= segs; ++i) {
        float u = float(i) / float(segs);
        float w = maxW * std::sin(u * 3.1415926f) * (1.f - 0.22f * u);
        float arch = -0.38f * len * u * u;
        V3 spine = anchor + dir * (u * len) + up * arch;
        V3 nrm = unit(fUp + up * 0.35f);
        verts.push_back({spine - fSide * w, nrm, {3.f, tint, 0.68f + 0.28f * u}});
        verts.push_back({spine + fSide * w, nrm, {3.f, tint, 0.68f + 0.28f * u}});
      }
      for (int i = 0; i < segs; ++i) {
        uint32_t a = v0 + uint32_t(i * 2);
        inds.insert(inds.end(), {a, a + 1, a + 2, a + 1, a + 3, a + 2});
      }
    }
  }

  template <class V>
  static void uploadIndexed(GLuint &vao, GLuint &vbo, GLuint &ibo,
                            GLsizei &count, const std::vector<V> &verts,
                            const std::vector<uint32_t> &inds) {
    count = GLsizei(inds.size());
    if (!count)
      return;
    glCreateVertexArrays(1, &vao);
    glCreateBuffers(1, &vbo);
    glCreateBuffers(1, &ibo);
    glVertexArrayVertexBuffer(vao, 0, vbo, 0, sizeof(V));
    glVertexArrayElementBuffer(vao, ibo);
    for (int i = 0; i < 3; ++i) {
      glEnableVertexArrayAttrib(vao, i);
      glVertexArrayAttribFormat(vao, i, 3, GL_FLOAT, GL_FALSE, i * 12);
      glVertexArrayAttribBinding(vao, i, 0);
    }
    glNamedBufferData(vbo, GLsizeiptr(verts.size() * sizeof(V)), verts.data(),
                      GL_STATIC_DRAW);
    glNamedBufferData(ibo, GLsizeiptr(inds.size() * sizeof(uint32_t)),
                      inds.data(), GL_STATIC_DRAW);
  }

  static size_t formationHash(const CaveNetwork &net) {
    size_t h = net.all().size();
    for (const auto &c : net.all())
      h = h * 131 + c.speleothems.size() * 17 + c.crystals.size() * 31 + c.hanging.size();
    return h;
  }

  void buildAll(const CaveNetwork &net) {
    meshes_.clear();
    builtCount_ = net.all().size();
    builtFormationHash_ = formationHash(net);
    for (const auto &c : net.all()) {
      CaveGpuMesh gpu;
      gpu.origin = c.portalCenter;
      std::vector<MeshVertex> verts;
      std::vector<uint32_t> inds;

      // 1. Gnarled wet calcite stalactites & stalagmites (14 rings x 12 segs).
      for (const auto &sp : c.speleothems) {
        V3 base = (sp.base - gpu.origin).render();
        float aoLo = sp.hanging ? 0.06f : 0.10f;
        float aoHi = sp.hanging ? 0.16f : 0.24f;
        appendTube(verts, inds, base, sp.axisDir.render(), sp.length,
                   sp.baseRadius, sp.tipRadius, 12, 12, 0.f,
                   sp.hanging ? 0.75f : 0.45f, aoLo, aoHi, sp.seed, 0.17f, true);
      }

      // 2. Dense faceted geothermal/mineral crystal clusters (16 spires per cluster).
      for (const auto &cr : c.crystals) {
        V3 base = (cr.position - gpu.origin).render();
        V3 t{}, b{};
        orthoBasis(cr.normal, t, b);
        uint32_t s = cr.seed;
        int spires = 16;
        for (int k = 0; k < spires; ++k) {
          float ang = (float(k) / float(spires)) * 6.2831853f + randF(s) * 0.45f;
          bool hero = (k < 3);
          float tilt = k == 0 ? 0.06f : (hero ? 0.18f + 0.25f * randF(s) : 0.35f + 0.58f * randF(s));
          V3 dir = unit(cr.normal * std::cos(tilt) +
                        (t * std::cos(ang) + b * std::sin(ang)) * std::sin(tilt));
          V3 off = (t * std::cos(ang) + b * std::sin(ang)) * ((hero ? 0.18f : 0.48f) * cr.scale * randF(s));
          float len = (k == 0 ? 1.45f : hero ? 0.85f + 0.55f * randF(s) : 0.32f + 0.55f * randF(s)) * cr.scale;
          float rad = (k == 0 ? 0.14f : hero ? 0.08f + 0.06f * randF(s) : 0.04f + 0.05f * randF(s)) * cr.scale;
          appendCrystalSpire(verts, inds, base + off, dir, len, rad, cr.hueMix);
        }
      }

      // 3. Hanging woody roots, liana curtains, and entrance arch fern clusters.
      for (const auto &hf : c.hanging) {
        V3 top = (hf.top - gpu.origin).render();
        V3 up = normalized(hf.top).render();
        if (hf.isFern) {
          appendFernCluster(verts, inds, top, hf.outward, up, hf.scale, hf.seed);
        } else {
          appendTube(verts, inds, top, up * -1.f, hf.length,
                     0.052f * hf.scale, 0.010f * hf.scale, 8, 6, 2.f, 0.5f,
                     0.52f, 0.30f, hf.seed, 0.12f, false);
        }
      }

      uploadIndexed(gpu.opaqueVao, gpu.opaqueVbo, gpu.opaqueIbo, gpu.opaqueCount,
                    verts, inds);

      // 4. Subterranean emerald pool disc mesh ONLY for elevated freshwater grotto pools.
      //    (Coastal Sea Cave water is rendered seamlessly by the real PlanetOcean FFT!)
      if (c.pool && !c.pool->isSeaCave) {
        const auto &pl = *c.pool;
        std::vector<PoolVertex> pVerts;
        std::vector<uint32_t> pInds;
        const int gx = 28, gz = 28;
        V3 pCtr = (pl.center - gpu.origin).render();
        V3 pUp = pl.up.render(), pE = pl.east.render(), pN = pl.north.render();
        for (int j = 0; j <= gz; ++j) {
          float v = -1.f + 2.f * float(j) / float(gz);
          for (int i = 0; i <= gx; ++i) {
            float u = -1.f + 2.f * float(i) / float(gx);
            V3 pos = pCtr + pE * (u * float(pl.radiusX)) + pN * (v * float(pl.radiusZ));
            pVerts.push_back({pos, pUp, {u, v, 0.f}});
          }
        }
        int stride = gx + 1;
        for (int j = 0; j < gz; ++j) {
          for (int i = 0; i < gx; ++i) {
            uint32_t a = uint32_t(j * stride + i);
            uint32_t b = a + uint32_t(stride);
            pInds.insert(pInds.end(), {a, a + 1, b, a + 1, b + 1, b});
          }
        }
        uploadIndexed(gpu.poolVao, gpu.poolVbo, gpu.poolIbo, gpu.poolCount,
                      pVerts, pInds);
      }

      // 5. Multi-shell volumetric skylight sunbeam shaft (inner bright core + outer halo).
      if (!c.skylights.empty()) {
        std::vector<BeamVertex> bVerts;
        std::vector<uint32_t> bInds;
        const auto &sk = c.skylights.front();
        V3 topP = (sk.top - gpu.origin).render();
        V3 botP = (sk.bottom - gpu.origin).render();
        V3 axisD = unit(botP - topP);
        V3 t{}, b{};
        orthoBasis(axisD, t, b);
        float len = std::sqrt(dot(botP - topP, botP - topP));
        float coolTint = c.kind == CaveKind::BasaltLavaTube ? 0.78f : 0.05f;
        const std::array<std::array<float, 3>, 2> shells{{
            {0.56f, 1.05f, 1.0f}, // Bright golden inner sunbeam core
            {0.88f, 1.65f, 0.55f} // Soft wide atmospheric mist halo
        }};
        constexpr int rings = 10, segs = 28;
        for (const auto &sh : shells) {
          uint32_t baseV = uint32_t(bVerts.size());
          float rTop = float(sk.radius) * sh[0];
          float rBot = float(sk.radius) * sh[1];
          float layerWt = sh[2];
          for (int r = 0; r <= rings; ++r) {
            float u = float(r) / float(rings);
            float rad = rTop + (rBot - rTop) * u;
            V3 ctr = topP + axisD * (u * len);
            for (int s = 0; s <= segs; ++s) {
              float ang = (float(s) / float(segs)) * 6.2831853f;
              V3 dir = t * std::cos(ang) + b * std::sin(ang);
              bVerts.push_back({ctr + dir * rad, dir, {u, layerWt, coolTint}});
            }
          }
          int stride = segs + 1;
          for (int r = 0; r < rings; ++r) {
            for (int s = 0; s < segs; ++s) {
              uint32_t a = baseV + uint32_t(r * stride + s);
              uint32_t d = a + uint32_t(stride);
              bInds.insert(bInds.end(), {a, a + 1, d, a + 1, d + 1, d});
            }
          }
        }
        uploadIndexed(gpu.beamVao, gpu.beamVbo, gpu.beamIbo, gpu.beamCount,
                      bVerts, bInds);
      }

      meshes_.push_back(std::move(gpu));
    }
  }

  static Matrix viewProj(const RenderFrame &f) {
    return sceneProjection(f) *
           Matrix{{f.right.x, f.up.x, -f.forward.x, 0, f.right.y, f.up.y,
                   -f.forward.y, 0, f.right.z, f.up.z, -f.forward.z, 0, 0, 0, 0,
                   1}};
  }

public:
  void ensureBuilt(const CaveNetwork &net) {
    if (builtCount_ != net.all().size() || meshes_.size() != net.all().size() ||
        builtFormationHash_ != formationHash(net))
      buildAll(net);
  }

  void drawCasters(const RenderFrame &f, const Matrix &lightVP,
                   const CaveNetwork &net) {
    ensureBuilt(net);
    casterProg.use();
    casterProg.set("vp", lightVP);
    for (size_t i = 0; i < meshes_.size(); ++i) {
      const auto &m = meshes_[i];
      if (!m.opaqueCount)
        continue;
      Axis delta = m.origin - f.eyeD;
      if (inner(delta, delta) > 320.0 * 320.0)
        continue;
      casterProg.set("originRel", delta.render());
      glBindVertexArray(m.opaqueVao);
      glDrawElements(GL_TRIANGLES, m.opaqueCount, GL_UNSIGNED_INT, nullptr);
    }
  }

  void drawOpaque(const RenderFrame &f, const SurfaceLighting &light,
                  const CaveNetwork &net, const CaveGpuUniforms &u) {
    ensureBuilt(net);
    bool anyNear = false;
    for (const auto &m : meshes_) {
      Axis delta = m.origin - f.eyeD;
      if (m.opaqueCount && inner(delta, delta) <= 320.0 * 320.0) {
        anyNear = true;
        break;
      }
    }
    if (!anyNear)
      return;
    opaqueProg.use();
    light.apply(opaqueProg, 0);
    opaqueProg.set("vp", viewProj(f));
    opaqueProg.set("skylightRel", u.skylightRel);
    opaqueProg.set("poolRel", u.poolRel);
    opaqueProg.set("caveTime", u.time);
    opaqueProg.set("skylightRadius", u.skylightRadius);
    opaqueProg.set("poolRadius", u.poolRadius);
    glDisable(GL_CULL_FACE);
    for (const auto &m : meshes_) {
      if (!m.opaqueCount)
        continue;
      Axis delta = m.origin - f.eyeD;
      if (inner(delta, delta) > 320.0 * 320.0)
        continue;
      opaqueProg.set("originRel", delta.render());
      opaqueProg.set("radial", normalized(m.origin).render());
      opaqueProg.set("altitude", float(PlanetVoxels::altitude(m.origin)));
      glBindVertexArray(m.opaqueVao);
      glDrawElements(GL_TRIANGLES, m.opaqueCount, GL_UNSIGNED_INT, nullptr);
    }
  }

  void drawWater(const RenderFrame &f, const SurfaceLighting &light,
                 const CaveNetwork &net, const CaveGpuUniforms &u,
                 GLuint opaqueDepth, GLuint opaqueColor) {
    ensureBuilt(net);
    bool anyNear = false;
    for (const auto &m : meshes_) {
      Axis delta = m.origin - f.eyeD;
      if (m.poolCount && inner(delta, delta) <= 280.0 * 280.0) {
        anyNear = true;
        break;
      }
    }
    if (!anyNear)
      return;
    poolProg.use();
    light.apply(poolProg, 0);
    poolProg.set("vp", viewProj(f));
    poolProg.set("skylightRel", u.skylightRel);
    poolProg.set("caveTime", u.time);
    poolProg.set("skylightRadius", u.skylightRadius);
    poolProg.set("nearZ", f.nearZ);
    poolProg.set("opaqueDepth", 6);
    poolProg.set("opaqueColor", 7);
    glBindTextureUnit(6, opaqueDepth);
    glBindTextureUnit(7, opaqueColor);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glDepthMask(GL_FALSE);
    glDisable(GL_CULL_FACE);
    for (const auto &m : meshes_) {
      if (!m.poolCount)
        continue;
      Axis delta = m.origin - f.eyeD;
      if (inner(delta, delta) > 280.0 * 280.0)
        continue;
      poolProg.set("originRel", delta.render());
      poolProg.set("radial", normalized(m.origin).render());
      glBindVertexArray(m.poolVao);
      glDrawElements(GL_TRIANGLES, m.poolCount, GL_UNSIGNED_INT, nullptr);
    }
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
  }

  void drawHdr(const RenderFrame &f, GLuint sceneDepth, GLuint grainTex,
               const CaveNetwork &net, const CaveGpuUniforms &u) {
    ensureBuilt(net);
    bool anyNear = false;
    for (const auto &m : meshes_) {
      Axis delta = m.origin - f.eyeD;
      if (m.beamCount && inner(delta, delta) <= 280.0 * 280.0) {
        anyNear = true;
        break;
      }
    }
    if (!anyNear)
      return;
    beamProg.use();
    beamProg.set("vp", viewProj(f));
    beamProg.set("nearZ", f.nearZ);
    beamProg.set("caveTime", u.time);
    beamProg.set("sunElevation", dot(f.sun, normalized(f.eyeD).render()));
    beamProg.set("sceneDepth", 6);
    beamProg.set("grain", 7);
    glBindTextureUnit(6, sceneDepth);
    glBindTextureUnit(7, grainTex);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    glDisable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);
    glDisable(GL_CULL_FACE);
    for (const auto &m : meshes_) {
      if (!m.beamCount)
        continue;
      Axis delta = m.origin - f.eyeD;
      if (inner(delta, delta) > 280.0 * 280.0)
        continue;
      beamProg.set("originRel", delta.render());
      glBindVertexArray(m.beamVao);
      glDrawElements(GL_TRIANGLES, m.beamCount, GL_UNSIGNED_INT, nullptr);
    }
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
  }
};

} // namespace planet::caves
