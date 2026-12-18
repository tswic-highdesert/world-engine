#pragma once
#include "outpost_stamps.hpp"
#include "planet_geography.hpp"
#include "planet_voxels.hpp"
#include "world_seed_json.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <json-c/json.h>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace planet::strip_mining {

enum class OreType : uint8_t {
  Overburden = 0,
  IronOxide = 1,
  CopperPorphyry = 2,
  TitaniumIlmenite = 3,
  RareEarthPegmatite = 4
};

inline const char *oreTypeName(OreType t) {
  switch (t) {
  case OreType::Overburden:
    return "Overburden";
  case OreType::IronOxide:
    return "Iron Oxide";
  case OreType::CopperPorphyry:
    return "Copper Porphyry";
  case OreType::TitaniumIlmenite:
    return "Titanium Ilmenite";
  case OreType::RareEarthPegmatite:
    return "Rare-Earth Pegmatite";
  }
  return "Overburden";
}

inline const char *oreTypeCode(OreType t) {
  switch (t) {
  case OreType::Overburden:
    return "overburden";
  case OreType::IronOxide:
    return "iron_oxide";
  case OreType::CopperPorphyry:
    return "copper_porphyry";
  case OreType::TitaniumIlmenite:
    return "titanium_ilmenite";
  case OreType::RareEarthPegmatite:
    return "rare_earth_pegmatite";
  }
  return "overburden";
}

inline bool parseOreTypeCode(const std::string &code, OreType &out) {
  if (code == "overburden") {
    out = OreType::Overburden;
    return true;
  }
  if (code == "iron_oxide") {
    out = OreType::IronOxide;
    return true;
  }
  if (code == "copper_porphyry") {
    out = OreType::CopperPorphyry;
    return true;
  }
  if (code == "titanium_ilmenite") {
    out = OreType::TitaniumIlmenite;
    return true;
  }
  if (code == "rare_earth_pegmatite") {
    out = OreType::RareEarthPegmatite;
    return true;
  }
  return false;
}

enum class DamBreachState : uint8_t {
  Intact = 0,
  Seeping = 1,
  Breached = 2
};

inline const char *damBreachStateName(DamBreachState s) {
  switch (s) {
  case DamBreachState::Intact:
    return "Intact";
  case DamBreachState::Seeping:
    return "Seeping";
  case DamBreachState::Breached:
    return "Breached";
  }
  return "Intact";
}

inline const char *damBreachStateCode(DamBreachState s) {
  switch (s) {
  case DamBreachState::Intact:
    return "intact";
  case DamBreachState::Seeping:
    return "seeping";
  case DamBreachState::Breached:
    return "breached";
  }
  return "intact";
}

inline bool parseDamBreachStateCode(const std::string &code,
                                    DamBreachState &out) {
  if (code == "intact") {
    out = DamBreachState::Intact;
    return true;
  }
  if (code == "seeping") {
    out = DamBreachState::Seeping;
    return true;
  }
  if (code == "breached") {
    out = DamBreachState::Breached;
    return true;
  }
  return false;
}

struct OreSample {
  double grade = 0.0; // [0..1]
  OreType type = OreType::Overburden;
  double overburdenDepthM = 6.0;
  double depthBelowSurfaceM = 0.0;
  PlanetVoxels::Material hostRock = PlanetVoxels::Highland;
  bool economic = false;
};

// Local tangent basis on the spherical datum at any unit direction.
struct SiteFrame {
  Axis up{0, 1, 0};
  Axis east{1, 0, 0};
  Axis north{0, 0, 1};

  static SiteFrame at(Axis unitDir, double headingDeg = 0.0) {
    Axis u = normalized(unitDir);
    Axis ref = std::abs(u.z) < .9 ? Axis{0, 0, 1} : Axis{0, 1, 0};
    Axis e0 = normalized(wedge(ref, u));
    Axis n0 = wedge(u, e0);
    double rad = headingDeg * (pi / 180.0);
    double c = std::cos(rad), s = std::sin(rad);
    return {u, normalized(e0 * c + n0 * s), normalized(n0 * c - e0 * s)};
  }

  Axis direction(double eastM, double northM) const {
    double dist = std::hypot(eastM, northM);
    if (dist <= 1e-12)
      return up;
    double angle = dist / radius;
    Axis tang = east * eastM + north * northM;
    return normalized(up * std::cos(angle) + tang * (std::sin(angle) / dist));
  }

  Axis worldPoint(double eastM, double northM, double altitudeM) const {
    return direction(eastM, northM) * (radius + altitudeM);
  }
};

// Seed-driven deterministic subsurface ore field tied to planet geology.
class OreField {
  uint64_t seed_;

  static uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }

  double hash3(int64_t ix, int64_t iy, int64_t iz, uint64_t salt) const {
    uint64_t h = seed_ ^ salt;
    h = splitmix64(h ^ uint64_t(ix) * 0x9e3779b185ebca87ULL);
    h = splitmix64(h ^ uint64_t(iy) * 0xc2b2ae3d27d4eb4fULL);
    h = splitmix64(h ^ uint64_t(iz) * 0x165667b19e3779f9ULL);
    return double(h >> 11) * (1.0 / 9007199254740992.0); // [0, 1)
  }

  double valueNoise3(Axis p, double cellSize, uint64_t salt) const {
    double sx = p.x / cellSize, sy = p.y / cellSize, sz = p.z / cellSize;
    int64_t ix = int64_t(std::floor(sx));
    int64_t iy = int64_t(std::floor(sy));
    int64_t iz = int64_t(std::floor(sz));
    double fx = sx - double(ix), fy = sy - double(iy), fz = sz - double(iz);
    auto smooth = [](double t) { return t * t * (3.0 - 2.0 * t); };
    fx = smooth(fx);
    fy = smooth(fy);
    fz = smooth(fz);
    auto mix = [](double a, double b, double t) { return a + (b - a) * t; };
    double c000 = hash3(ix, iy, iz, salt);
    double c100 = hash3(ix + 1, iy, iz, salt);
    double c010 = hash3(ix, iy + 1, iz, salt);
    double c110 = hash3(ix + 1, iy + 1, iz, salt);
    double c001 = hash3(ix, iy, iz + 1, salt);
    double c101 = hash3(ix + 1, iy, iz + 1, salt);
    double c011 = hash3(ix, iy + 1, iz + 1, salt);
    double c111 = hash3(ix + 1, iy + 1, iz + 1, salt);
    double x00 = mix(c000, c100, fx), x10 = mix(c010, c110, fx);
    double x01 = mix(c001, c101, fx), x11 = mix(c011, c111, fx);
    return mix(mix(x00, x10, fy), mix(x01, x11, fy), fz);
  }

  double fbm3(Axis p, double baseCell, uint64_t salt) const {
    double sum = 0.0, amp = 0.55, norm = 0.0, cell = baseCell;
    for (int oct = 0; oct < 3; ++oct) {
      sum += amp * valueNoise3(p, cell, salt + uint64_t(oct) * 1013ULL);
      norm += amp;
      amp *= 0.5;
      cell *= 0.48;
    }
    return sum / norm;
  }

public:
  explicit OreField(uint64_t worldSeed = 0) : seed_(worldSeed) {}
  uint64_t seed() const { return seed_; }

  static PlanetVoxels::Material strataMaterial(double depthBelowSurfaceM,
                                               const geology::Sample &prov) {
    if (depthBelowSurfaceM < 0.55)
      return PlanetVoxels::Humus;
    if (depthBelowSurfaceM < 2.3)
      return PlanetVoxels::Clay;
    if (depthBelowSurfaceM < 5.5)
      return PlanetVoxels::Sandstone;
    if (prov.belt > 0.4f)
      return PlanetVoxels::Basalt;
    if (prov.dry > 0.5f)
      return PlanetVoxels::Gravel;
    if (prov.wet > 0.55f)
      return PlanetVoxels::Sandstone;
    return PlanetVoxels::Highland;
  }

  // Deterministic ore evaluation from explicit surface/province inputs.
  OreSample oreGrade(Axis unitDir, double surfaceAltM, double sampleAltM,
                     const geology::Sample &prov) const {
    Axis dir = normalized(unitDir);
    double depth = std::max(0.0, surfaceAltM - sampleAltM);
    Axis surfacePos = dir * (radius + surfaceAltM);
    Axis samplePos = dir * (radius + sampleAltM);

    // Regional metallogenic province (km scale) + local ore shoot (180 m) +
    // fine veinlets (24 m).
    double provinceRichness = fbm3(surfacePos, 3200.0, 0x10a1ULL);
    double depositLobe = fbm3(surfacePos, 240.0, 0x20b2ULL);
    double veinDetail = fbm3(samplePos, 28.0, 0x30c3ULL);

    // Crustal/geological bias: basaltic rift belts enrich iron/titanium,
    // arid highlands enrich copper porphyry & pegmatites, wet basins carry
    // deeper sedimentary overburden.
    double geologyBoost = 0.22 * std::clamp(double(prov.belt), 0.0, 1.0) +
                          0.16 * std::clamp(double(prov.dry), 0.0, 1.0) +
                          0.12 * std::clamp(surfaceAltM / 450.0, 0.0, 1.0);

    // Overburden thickness varies 3.5..11.5 m: thicker in wet alluvial basins,
    // shallower on rocky arid ridges.
    double overburdenNoise = valueNoise3(surfacePos, 180.0, 0x40d4ULL);
    double overburdenDepth =
        std::clamp(4.0 + 3.2 * double(prov.wet) - 1.4 * double(prov.belt) +
                       3.8 * overburdenNoise,
                   3.2, 11.5);

    // Depth enrichment curve: shallow weathered cap is lean; primary ore
    // horizon peaks 8..34 m below surface, tapering gently deeper.
    double belowCap = depth - overburdenDepth;
    double depthFactor = 0.0;
    if (belowCap <= 0.0) {
      depthFactor = 0.14 * std::clamp(depth / std::max(1.0, overburdenDepth), 0.0, 1.0);
    } else {
      double rampIn = std::clamp(belowCap / 6.5, 0.0, 1.0);
      rampIn = rampIn * rampIn * (3.0 - 2.0 * rampIn);
      double deepHorizon = std::exp(-std::pow((belowCap - 16.0) / 28.0, 2.0));
      depthFactor = 0.20 + 0.80 * rampIn * (0.55 + 0.45 * deepHorizon);
    }

    double baseRichness = std::clamp(
        0.38 * provinceRichness + 0.42 * depositLobe + 0.20 * veinDetail +
            geologyBoost - 0.14,
        0.0, 1.0);
    // Sharpen deposit contrast so ore bodies have clear high-grade cores.
    double sharpened = std::pow(baseRichness, 0.82);
    double grade = std::clamp(sharpened * depthFactor, 0.0, 1.0);

    // Select ore type from dominant geology and secondary seed variation.
    double mineralRoll = valueNoise3(surfacePos, 950.0, 0x50e5ULL);
    OreType primaryType = OreType::IronOxide;
    if (prov.belt > 0.35f) {
      primaryType = mineralRoll > 0.56 ? OreType::TitaniumIlmenite
                                       : OreType::IronOxide;
    } else if (prov.dry > 0.38f) {
      primaryType = mineralRoll > 0.68 ? OreType::RareEarthPegmatite
                                       : OreType::CopperPorphyry;
    } else if (surfaceAltM > 140.0) {
      primaryType = mineralRoll > 0.52 ? OreType::CopperPorphyry
                                       : OreType::RareEarthPegmatite;
    } else {
      primaryType = mineralRoll > 0.48 ? OreType::CopperPorphyry
                                       : OreType::IronOxide;
    }

    bool economic = (depth >= overburdenDepth * 0.85) && (grade >= 0.30);
    OreType reportedType = economic ? primaryType : OreType::Overburden;
    return {grade,
            reportedType,
            overburdenDepth,
            depth,
            strataMaterial(depth, prov),
            economic};
  }

  // Primary world-position query against planetary Geography.
  OreSample oreGrade(Axis worldPos, const Geography &geo) const {
    Axis dir = normalized(worldPos);
    double surfaceAlt = geo.elevation(dir);
    double sampleAlt = PlanetVoxels::altitude(worldPos);
    geology::Sample prov = geo.sample(dir.render());
    return oreGrade(dir, surfaceAlt, sampleAlt, prov);
  }
};

struct SpoilLift {
  double baseAltitudeM = 0.0;
  double bottomRadiusM = 0.0;
  double topRadiusM = 0.0;
  double heightM = 0.0;
  double volumeM3 = 0.0;
  PlanetVoxels::Material material = PlanetVoxels::Gravel;
};

struct StripMineSite {
  std::string id = "strip-mine-01";
  uint64_t worldSeed = 0;

  // Spherical center (unit vector) & local orientation.
  Axis centerDir{0, 1, 0};
  double headingDeg = 0.0;
  double surfaceAltitudeM = 20.0;

  // Planned terraced pit geometry.
  double pitRadiusM = 74.0;
  double pitAspect = 1.18; // North/East ellipse aspect ratio
  double benchHeightM = 6.5;
  double benchBermWidthM = 9.5;
  double batterAngleDeg = 68.0;
  double rampSlopeDeg = 6.5;
  double rampWidthM = 10.5;
  int plannedBenches = 4;
  int excavatedBenches = 4;
  double benchProgress = 1.0; // [0..1] on deepest active bench

  // Displaced terraced spoil heap footprint (tangent offset from centerDir).
  double spoilOffsetEastM = 168.0;
  double spoilOffsetNorthM = 24.0;
  double spoilBaseRadiusM = 72.0;
  double spoilLiftHeightM = 6.0;
  double spoilSlopeDeg = 35.0;
  double swellFactor = 1.0;

  // Conserved volume ledger (cubic metres).
  double excavatedVolumeM3 = 0.0;
  double oreExtractedM3 = 0.0;
  double overburdenRemovedM3 = 0.0;
  double spoilDepositedM3 = 0.0;

  // Geology & ore summary at site.
  OreType dominantOre = OreType::CopperPorphyry;
  double peakOreGrade = 0.0;
  double meanOreGrade = 0.0;
  double meanOverburdenDepthM = 5.5;

  // Mine groundwater seepage & dewatering pump state.
  double waterTableAltitudeM = 6.0;
  bool pumpEnabled = true;
  double pumpCapacityM3PerSec = 95.0;
  double seepageConductivity = 3.2;
  double waterVolumeM3 = 0.0;
  double waterLevelAltitudeM = -6.0;

  // Stage 2: Adjacent downhill Tailings Pond & compacted Embankment Dam.
  struct TailingsPond {
    bool enabled = false;
    double offsetEastM = -126.0;      // offset in mineFrame() (headingDeg)
    double offsetNorthM = -30.0;
    double dischargeAzimuthDeg = 180.0; // direction in mineFrame() toward valley
    double basinRadiusM = 46.0;
    double basinAspect = 1.10;
    double basinFloorAltM = 14.0;
    double damCrestAltM = 25.0;
    double damCrestWidthM = 9.6;
    double damLengthM = 94.0;
    double damHeightM = 12.0;
    double downstreamToeAltM = 13.0;
    double valleySlope = 0.14;
    double waterLevelAltM = 23.4;
    double volumeM3 = 0.0;
    double initialVolumeM3 = 0.0;
    double releasedVolumeM3 = 0.0;
    double damIntegrity = 1.0; // [0..1]
    double hydraulicHeadM = 10.4;
    DamBreachState breachState = DamBreachState::Intact;
    double breachWidthM = 18.0;
    double breachDepthM = 10.2;
    double breachProgress = 0.0; // [0..1]
    double floodElapsedSec = 0.0;
  } tailings;

  // Stage 2: Hosted Outpost link (processing pad + connector haul road).
  struct OutpostHostLink {
    bool hosted = false;
    std::string outpostId = "outpost-mining-ops";
    std::string outpostManifestRef;
    double offsetEastM = 14.0; // offset in mineFrame() (headingDeg)
    double offsetNorthM = 124.0;
    double padHalfLengthM = 28.0;
    double padHalfWidthM = 22.0;
  } outpost;

  // Stage 2: Environmental weathering progression on benches & spoil heap.
  double weatheringAge = 0.0;         // [0..1] 0=fresh raw cut, 1=fully weathered
  double weatheringElapsedDays = 0.0; // simulated exposure duration (planet days)
  double benchDustAccum = 0.0;        // [0..1] windblown dust on berms/terraces
  double runoffStreakIntensity = 0.0; // [0..1] vertical rainwash streaks on walls
  double perimeterRegrowth = 0.0;     // [0..1] rim/toe pioneer moss & lichen

  double batterRunM() const {
    double rad = std::clamp(batterAngleDeg, 25.0, 86.0) * (pi / 180.0);
    return benchHeightM / std::tan(rad);
  }

  double radialStepPerBenchM() const {
    return benchBermWidthM + batterRunM();
  }

  double excavatedDepthM() const {
    if (excavatedBenches <= 0)
      return 0.0;
    double full = double(excavatedBenches - 1) * benchHeightM;
    return full + std::clamp(benchProgress, 0.0, 1.0) * benchHeightM;
  }

  double plannedDepthM() const {
    return double(std::max(1, plannedBenches)) * benchHeightM;
  }

  double pitFloorAltitudeM() const {
    return surfaceAltitudeM - excavatedDepthM();
  }

  double waterDepthM() const {
    return std::max(0.0, waterLevelAltitudeM - pitFloorAltitudeM());
  }

  bool isFlooded() const {
    return waterDepthM() > 0.15;
  }

  // Radii (bottom, top) and floor altitude of bench index k (0 = topmost).
  struct BenchSpec {
    double floorAlt = 0.0;
    double topAlt = 0.0;
    double bottomRadius = 0.0;
    double topRadius = 0.0;
    double height = 0.0;
  };

  BenchSpec benchSpec(int k, double fraction = 1.0) const {
    double f = std::clamp(fraction, 0.0, 1.0);
    double h = benchHeightM * f;
    double topAlt = surfaceAltitudeM - double(k) * benchHeightM;
    double floorAlt = topAlt - h;
    double step = radialStepPerBenchM();
    double topR = std::max(10.0, pitRadiusM - double(k) * step);
    double run = batterRunM() * f;
    double botR = std::max(8.0, topR - run);
    return {floorAlt, topAlt, botR, topR, h};
  }

  // Exact elliptical frustum volume of excavated pit space below `levelAlt`.
  double pitVolumeBelow(double levelAlt) const {
    if (excavatedBenches <= 0)
      return 0.0;
    double total = 0.0;
    for (int k = 0; k < excavatedBenches; ++k) {
      double f = (k == excavatedBenches - 1) ? std::clamp(benchProgress, 0.0, 1.0) : 1.0;
      if (f <= 1e-6)
        continue;
      auto b = benchSpec(k, f);
      if (levelAlt <= b.floorAlt)
        continue;
      double hSub = std::min(b.height, levelAlt - b.floorAlt);
      double t = hSub / std::max(1e-6, b.height);
      double rTop = b.bottomRadius + (b.topRadius - b.bottomRadius) * t;
      double r0 = b.bottomRadius;
      total += (pi * pitAspect * hSub / 3.0) * (r0 * r0 + r0 * rTop + rTop * rTop);
    }
    return total;
  }

  double analyticPitVolumeM3() const {
    return pitVolumeBelow(surfaceAltitudeM + 1.0);
  }

  double waterLevelForVolume(double volumeM3) const {
    double floorAlt = pitFloorAltitudeM();
    if (volumeM3 <= 1e-6 || excavatedBenches <= 0)
      return floorAlt;
    double maxVol = pitVolumeBelow(surfaceAltitudeM);
    if (volumeM3 >= maxVol)
      return surfaceAltitudeM;
    double lo = floorAlt, hi = surfaceAltitudeM;
    for (int i = 0; i < 36; ++i) {
      double mid = 0.5 * (lo + hi);
      if (pitVolumeBelow(mid) < volumeM3)
        lo = mid;
      else
        hi = mid;
    }
    return 0.5 * (lo + hi);
  }

  SiteFrame pitFrame() const { return SiteFrame::at(centerDir, 0.0); }
  SiteFrame mineFrame() const { return SiteFrame::at(centerDir, headingDeg); }

  Axis spoilCenterDir() const {
    auto f = mineFrame();
    return f.direction(spoilOffsetEastM, spoilOffsetNorthM);
  }

  Axis tailingsCenterDir() const {
    auto f = mineFrame();
    return f.direction(tailings.offsetEastM, tailings.offsetNorthM);
  }

  Axis outpostCenterDir() const {
    auto f = mineFrame();
    return f.direction(outpost.offsetEastM, outpost.offsetNorthM);
  }

  // Unit tangent vectors at tailingsCenterDir(): up, valleyDown (through dam
  // into valley), and damAcross (along embankment dam crest).
  SiteFrame tailingsDamFrame() const {
    auto mf = mineFrame();
    double az = tailings.dischargeAzimuthDeg * (pi / 180.0);
    Axis downHint = mf.east * std::cos(az) + mf.north * std::sin(az);
    Axis u = normalized(tailingsCenterDir());
    Axis down = normalized(downHint - u * inner(downHint, u));
    Axis across = normalized(wedge(u, down));
    return {u, down, across};
  }

  Axis damCenterDir() const {
    auto df = tailingsDamFrame();
    return df.direction(tailings.basinRadiusM * 0.96, 0.0);
  }

  double tailingsDepthM() const {
    if (!tailings.enabled)
      return 0.0;
    return std::max(0.0, tailings.waterLevelAltM - tailings.basinFloorAltM);
  }

  double tailingsHydraulicHeadM() const {
    if (!tailings.enabled)
      return 0.0;
    return std::max(0.0, tailings.waterLevelAltM - tailings.downstreamToeAltM);
  }

  bool isDamBreached() const {
    return tailings.enabled && tailings.breachState == DamBreachState::Breached;
  }

  // Elliptical frustum volume of the carved tailings pond below `levelAlt`.
  double tailingsVolumeBelow(double levelAlt) const {
    if (!tailings.enabled || levelAlt <= tailings.basinFloorAltM)
      return 0.0;
    double hMax = std::max(1.0, tailings.damCrestAltM - tailings.basinFloorAltM);
    double hSub = std::min(hMax, levelAlt - tailings.basinFloorAltM);
    double rBot = tailings.basinRadiusM * 0.78;
    double rTopFull = tailings.basinRadiusM * 0.98;
    double t = hSub / hMax;
    double rTop = rBot + (rTopFull - rBot) * t;
    return (pi * tailings.basinAspect * hSub / 3.0) *
           (rBot * rBot + rBot * rTop + rTop * rTop);
  }

  double tailingsLevelForVolume(double volM3) const {
    if (!tailings.enabled || volM3 <= 1e-6)
      return tailings.basinFloorAltM;
    double maxVol = tailingsVolumeBelow(tailings.damCrestAltM);
    if (volM3 >= maxVol)
      return tailings.damCrestAltM;
    double lo = tailings.basinFloorAltM, hi = tailings.damCrestAltM;
    for (int i = 0; i < 36; ++i) {
      double mid = 0.5 * (lo + hi);
      if (tailingsVolumeBelow(mid) < volM3)
        lo = mid;
      else
        hi = mid;
    }
    return 0.5 * (lo + hi);
  }
};

struct SurveyReadout {
  Axis targetDir{0, 1, 0};
  double scanRadiusM = 80.0;
  double targetDepthM = 26.0;
  double surfaceAltitudeM = 0.0;
  double waterTableAltitudeM = 0.0;
  bool belowWaterTable = false;
  OreType dominantOre = OreType::Overburden;
  double peakGrade = 0.0;
  double meanOreGrade = 0.0;
  double meanOverburdenDepthM = 0.0;
  double totalRockVolumeM3 = 0.0;
  double oreVolumeM3 = 0.0;
  double overburdenVolumeM3 = 0.0;
  double remainingOreVolumeM3 = 0.0;
  double remainingOverburdenVolumeM3 = 0.0;
  double stripRatio = 0.0;
};

struct HaulPose {
  Axis position{};
  Axis forward{};
  Axis up{};
  Axis right{};
  bool loaded = true;
  double grade = 0.0; // slope sin(pitch)
};

// Compute terraced spoil lifts whose combined analytic volume equals
// `targetVolumeM3` to high precision (<0.01%).
inline constexpr double kSpoilHeapAspect = 1.32;

inline std::vector<SpoilLift>
computeSpoilLifts(const StripMineSite &site, double spoilBaseAltM,
                  double targetVolumeM3) {
  std::vector<SpoilLift> lifts;
  if (targetVolumeM3 <= 1.0)
    return lifts;
  const double slopeRad = std::clamp(site.spoilSlopeDeg, 20.0, 50.0) * (pi / 180.0);
  const double tanSlope = std::tan(slopeRad);
  const double liftH = std::max(3.0, site.spoilLiftHeightM);
  const double berm = 3.2;

  auto buildForConfig = [&](double baseR, double totalH,
                            std::vector<SpoilLift> &out) {
    out.clear();
    double rem = totalH;
    double curAlt = spoilBaseAltM;
    double curR = baseR;
    double vol = 0.0;
    const PlanetVoxels::Material mats[4] = {
        PlanetVoxels::Clay, PlanetVoxels::Sandstone, PlanetVoxels::Gravel,
        PlanetVoxels::Basalt};
    int idx = 0;
    while (rem > 0.05 && curR > 8.0 && idx < 6) {
      double h = std::min(liftH, rem);
      double run = h / tanSlope;
      double topR = std::max(5.0, curR - run);
      if (topR >= curR - 0.1)
        break;
      double v = (pi * kSpoilHeapAspect * h / 3.0) *
                 (curR * curR + curR * topR + topR * topR);
      out.push_back({curAlt, curR, topR, h, v, mats[idx % 4]});
      vol += v;
      curAlt += h;
      curR = std::max(0.0, topR - berm);
      rem -= h;
      ++idx;
    }
    return vol;
  };

  // Expand base footprint if the excavated volume exceeds the nominal cone
  // capacity so physical mass/volume conservation always holds.
  double baseR = std::max(16.0, site.spoilBaseRadiusM);
  std::vector<SpoilLift> tmp;
  while (buildForConfig(baseR, baseR * tanSlope * 0.9, tmp) < targetVolumeM3 &&
         baseR < 140.0) {
    baseR *= 1.12;
  }

  double maxPossibleH = baseR * tanSlope * 0.9;
  double lo = 0.2, hi = std::max(4.0, maxPossibleH);
  for (int it = 0; it < 40; ++it) {
    double mid = 0.5 * (lo + hi);
    if (buildForConfig(baseR, mid, tmp) < targetVolumeM3)
      lo = mid;
    else
      hi = mid;
  }
  buildForConfig(baseR, 0.5 * (lo + hi), lifts);
  return lifts;
}

// Compute the continuous spiral haul-road polyline from bottom active bench
// up around the pit benches to the rim exit and over to the spoil heap toe.
struct HaulNode {
  double eastM = 0.0;
  double northM = 0.0;
  double altM = 0.0;
  bool onPitRamp = true;
};

inline std::vector<HaulNode> buildHaulRoadPolyline(const StripMineSite &site,
                                                   double spoilBaseAltM) {
  std::vector<HaulNode> nodes;
  const int benches = std::max(1, site.excavatedBenches);
  const double floorAlt = site.pitFloorAltitudeM();
  const double rimAlt = site.surfaceAltitudeM;
  const double totalDrop = std::max(1.0, rimAlt - floorAlt);

  // Spiral angle: wind ~285 degrees from rim exit down to bottom bench so the
  // haul road hugs the stepped rock wall at a realistic ~7 deg grade.
  const double exitAngle = site.headingDeg * (pi / 180.0);
  const double spiralSpan = 1.55 * pi;
  const int rampSamples = std::max(14, benches * 4);

  auto pitSpecBot = site.benchSpec(benches - 1, site.benchProgress);
  const double rBot = std::max(12.0, pitSpecBot.bottomRadius - 2.0);
  const double rRim = site.pitRadiusM - 1.5;

  // Start at active dig face on bottom bench floor (level approach to ramp toe).
  double startAngle = exitAngle - spiralSpan;
  nodes.push_back({rBot * 0.62 * std::cos(startAngle - 0.30),
                   rBot * 0.62 * std::sin(startAngle - 0.30) * site.pitAspect,
                   floorAlt + 0.10, true});

  for (int i = 0; i <= rampSamples; ++i) {
    double t = double(i) / double(rampSamples); // 0 = bottom bench, 1 = rim
    double angle = startAngle + spiralSpan * t;
    // Hug the bench wall profile so the ramp embankment seats firmly on benches.
    double r = rBot + (rRim - rBot) * t + 1.5;
    double alt = floorAlt + totalDrop * t + 0.08;
    nodes.push_back({r * std::cos(angle),
                     r * std::sin(angle) * site.pitAspect,
                     alt, true});
  }

  // Rim haul causeway out to the spoil heap unloading terrace.
  // Match SiteFrame::at(centerDir, headingDeg) local east/north basis:
  double spoilE = site.spoilOffsetEastM * std::cos(exitAngle) -
                  site.spoilOffsetNorthM * std::sin(exitAngle);
  double spoilN = site.spoilOffsetEastM * std::sin(exitAngle) +
                  site.spoilOffsetNorthM * std::cos(exitAngle);

  double dirE = spoilE - nodes.back().eastM;
  double dirN = spoilN - nodes.back().northM;
  double distToSpoil = std::max(1.0, std::hypot(dirE, dirN));
  double stopDist = std::max(8.0, distToSpoil - site.spoilBaseRadiusM * 0.72);
  double uE = dirE / distToSpoil, uN = dirN / distToSpoil;
  double endE = nodes.back().eastM + uE * stopDist;
  double endN = nodes.back().northM + uN * stopDist;
  double midE = 0.5 * (nodes.back().eastM + endE);
  double midN = 0.5 * (nodes.back().northM + endN);
  double dumpAlt = spoilBaseAltM + std::min(5.5, site.spoilLiftHeightM * 0.85);
  nodes.push_back({midE, midN, 0.5 * (rimAlt + dumpAlt), false});
  nodes.push_back({endE, endN, dumpAlt, false});
  return nodes;
}

// Sample an animated haul truck pose along the closed outbound+return loop
// (u in [0, 1): [0..0.5) climbs loaded from pit floor to spoil heap,
// [0.5..1.0) returns empty down the spiral ramp with lane offset).
inline HaulPose haulLoopPose(const StripMineSite &site, double spoilBaseAltM,
                             double u) {
  auto poly = buildHaulRoadPolyline(site, spoilBaseAltM);
  auto frame = site.pitFrame();
  if (poly.size() < 2) {
    Axis p = frame.worldPoint(0, 0, site.pitFloorAltitudeM());
    return {p, frame.east, frame.up, frame.north, true, 0.0};
  }
  double frac = u - std::floor(u);
  bool outbound = frac < 0.5;
  double pathT = outbound ? (frac * 2.0) : (2.0 - frac * 2.0);
  pathT = std::clamp(pathT, 0.0, 1.0);

  std::vector<double> cum(poly.size(), 0.0);
  for (size_t i = 1; i < poly.size(); ++i) {
    double de = poly[i].eastM - poly[i - 1].eastM;
    double dn = poly[i].northM - poly[i - 1].northM;
    double dh = poly[i].altM - poly[i - 1].altM;
    cum[i] = cum[i - 1] + std::sqrt(de * de + dn * dn + dh * dh);
  }
  double totalLen = std::max(1e-3, cum.back());
  double s = pathT * totalLen;
  size_t seg = 0;
  while (seg + 1 < poly.size() && cum[seg + 1] < s)
    ++seg;
  if (seg + 1 >= poly.size())
    seg = poly.size() - 2;
  double segLen = std::max(1e-4, cum[seg + 1] - cum[seg]);
  double a = std::clamp((s - cum[seg]) / segLen, 0.0, 1.0);

  double e = poly[seg].eastM + (poly[seg + 1].eastM - poly[seg].eastM) * a;
  double n = poly[seg].northM + (poly[seg + 1].northM - poly[seg].northM) * a;
  double h = poly[seg].altM + (poly[seg + 1].altM - poly[seg].altM) * a;

  double de = poly[seg + 1].eastM - poly[seg].eastM;
  double dn = poly[seg + 1].northM - poly[seg].northM;
  double dh = poly[seg + 1].altM - poly[seg].altM;
  if (!outbound) {
    de = -de;
    dn = -dn;
    dh = -dh;
  }
  double horiz = std::max(1e-4, std::hypot(de, dn));
  double te = de / horiz, tn = dn / horiz;
  // Keep outbound and inbound lanes separated by 2.2 m on the 10.5 m road.
  double laneShift = 2.1;
  double rightE = tn, rightN = -te;
  e += rightE * laneShift;
  n += rightN * laneShift;

  Axis dir = frame.direction(e, n);
  Axis pos = dir * (radius + h);
  Axis up = normalized(pos);
  Axis fwdH = normalized(frame.east * te + frame.north * tn -
                         up * inner(frame.east * te + frame.north * tn, up));
  double len3 = std::sqrt(de * de + dn * dn + dh * dh);
  double pitchSin = std::clamp(dh / std::max(1e-4, len3), -0.35, 0.35);
  Axis fwd = normalized(fwdH * std::sqrt(std::max(0.0, 1.0 - pitchSin * pitchSin)) +
                        up * pitchSin);
  Axis right = normalized(wedge(fwd, up));
  return {pos, fwd, up, right, outbound, pitchSin};
}

// Survey a deposit footprint (works from ground or orbit).
inline SurveyReadout surveyDeposit(const OreField &ore, Axis targetDir,
                                   double scanRadiusM, double targetDepthM,
                                   const std::function<double(Axis)> &baseHeight,
                                   const std::function<geology::Sample(Axis)> &provinceFn,
                                   double waterTableAltitudeM,
                                   const StripMineSite *activeSite = nullptr) {
  SurveyReadout r;
  r.targetDir = normalized(targetDir);
  r.scanRadiusM = std::max(10.0, scanRadiusM);
  r.targetDepthM = std::max(4.0, targetDepthM);
  r.surfaceAltitudeM = baseHeight(r.targetDir);
  r.waterTableAltitudeM = waterTableAltitudeM;
  r.belowWaterTable = (r.surfaceAltitudeM - r.targetDepthM) < waterTableAltitudeM;

  auto frame = SiteFrame::at(r.targetDir, 0.0);
  const int radialSteps = 6;
  const int depthSteps = 8;
  const double dz = r.targetDepthM / double(depthSteps);
  std::array<double, 5> oreVolByType{};
  double gradeWeightedVol = 0.0;
  double overburdenDepthSum = 0.0;
  int columnCount = 0;

  // Concentric terraced cone approximation matching open-pit wall batter.
  for (int iz = 0; iz < depthSteps; ++iz) {
    double depth = (double(iz) + 0.5) * dz;
    double depthFrac = depth / r.targetDepthM;
    double radiusAtDepth = r.scanRadiusM * (1.0 - 0.55 * depthFrac);
    double dr = radiusAtDepth / double(radialSteps);
    for (int ir = 0; ir < radialSteps; ++ir) {
      double r0 = double(ir) * dr, r1 = double(ir + 1) * dr;
      double rMid = 0.5 * (r0 + r1);
      int azSteps = ir == 0 ? 1 : 8;
      double cellArea = pi * (r1 * r1 - r0 * r0) / double(azSteps);
      double cellVol = cellArea * dz;
      for (int ia = 0; ia < azSteps; ++ia) {
        double a = (2.0 * pi * double(ia)) / double(azSteps);
        Axis dir = frame.direction(rMid * std::cos(a), rMid * std::sin(a));
        double surf = baseHeight(dir);
        auto prov = provinceFn(dir);
        OreSample s = ore.oreGrade(dir, surf, surf - depth, prov);
        if (iz == 0) {
          overburdenDepthSum += s.overburdenDepthM;
          ++columnCount;
        }
        r.totalRockVolumeM3 += cellVol;
        if (s.grade > r.peakGrade)
          r.peakGrade = s.grade;
        if (s.economic) {
          r.oreVolumeM3 += cellVol;
          gradeWeightedVol += s.grade * cellVol;
          oreVolByType[size_t(s.type)] += cellVol;
        } else {
          r.overburdenVolumeM3 += cellVol;
        }
      }
    }
  }

  r.meanOverburdenDepthM = columnCount > 0 ? overburdenDepthSum / double(columnCount) : 5.5;
  r.meanOreGrade = r.oreVolumeM3 > 1e-3 ? gradeWeightedVol / r.oreVolumeM3 : 0.0;
  size_t bestType = 0;
  double bestVol = 0.0;
  for (size_t i = 1; i < oreVolByType.size(); ++i) {
    if (oreVolByType[i] > bestVol) {
      bestVol = oreVolByType[i];
      bestType = i;
    }
  }
  r.dominantOre = bestVol > 0.0 ? OreType(bestType) : OreType::Overburden;
  r.stripRatio = r.overburdenVolumeM3 / std::max(1.0, r.oreVolumeM3);
  if (activeSite) {
    r.remainingOreVolumeM3 = std::max(0.0, r.oreVolumeM3 - activeSite->oreExtractedM3);
    r.remainingOverburdenVolumeM3 =
        std::max(0.0, r.overburdenVolumeM3 - activeSite->overburdenRemovedM3);
  } else {
    r.remainingOreVolumeM3 = r.oreVolumeM3;
    r.remainingOverburdenVolumeM3 = r.overburdenVolumeM3;
  }
  return r;
}

inline std::vector<std::string>
formatSurveyHudLines(const SurveyReadout &survey, const StripMineSite &site,
                     double cameraAltitudeM) {
  auto fmt1 = [](double v) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(1) << v;
    return os.str();
  };
  auto fmtK = [](double v) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(1) << (v / 1000.0) << "K M3";
    return os.str();
  };
  bool orbital = cameraAltitudeM > 650.0;
  std::vector<std::string> lines;
  lines.push_back(std::string(orbital ? "ORBITAL SURVEY  " : "GROUND SURVEY   ") +
                  oreTypeName(survey.dominantOre));
  lines.push_back("GRADE  PEAK " + fmt1(survey.peakGrade * 100.0) + "%  MEAN " +
                  fmt1(survey.meanOreGrade * 100.0) + "%  OVB " +
                  fmt1(survey.meanOverburdenDepthM) + " M");
  lines.push_back("BENCH  " + std::to_string(site.excavatedBenches) + "/" +
                  std::to_string(site.plannedBenches) + "  DEPTH " +
                  fmt1(site.excavatedDepthM()) + " M  STRIP " +
                  fmt1(survey.stripRatio) + ":1");
  lines.push_back("LEDGER EXCAV " + fmtK(site.excavatedVolumeM3) + "  SPOIL " +
                  fmtK(site.spoilDepositedM3));
  lines.push_back("REMAIN ORE " + fmtK(survey.remainingOreVolumeM3) + "  OVB " +
                  fmtK(survey.remainingOverburdenVolumeM3));
  if (site.pumpEnabled) {
    lines.push_back("PUMP   ACTIVE (DRY)  TABLE " + fmt1(site.waterTableAltitudeM) +
                    " M");
  } else {
    lines.push_back("PUMP   OFF (FLOODING)  LAKE " + fmt1(site.waterDepthM()) +
                    " M  VOL " + fmtK(site.waterVolumeM3));
  }
  if (site.tailings.enabled) {
    lines.push_back(std::string("TAILINGS DAM ") +
                    damBreachStateName(site.tailings.breachState) + "  INT " +
                    fmt1(site.tailings.damIntegrity * 100.0) + "%  HEAD " +
                    fmt1(site.tailingsHydraulicHeadM()) + " M");
  }
  if (site.weatheringAge > 0.001) {
    lines.push_back("WEATHER AGE " + fmt1(site.weatheringAge * 100.0) +
                    "%  DUST " + fmt1(site.benchDustAccum * 100.0) +
                    "%  MOSS " + fmt1(site.perimeterRegrowth * 100.0) + "%");
  }
  return lines;
}

class StripMinePlanner {
public:
  // Advance mine groundwater seepage & dewatering pump physics by dt seconds.
  static void stepWater(StripMineSite &site, double dt) {
    if (dt <= 0.0 || site.excavatedBenches <= 0) {
      site.waterLevelAltitudeM = site.pitFloorAltitudeM();
      return;
    }
    const double floorAlt = site.pitFloorAltitudeM();
    site.waterLevelAltitudeM = site.waterLevelForVolume(site.waterVolumeM3);
    double inflow = 0.0;
    if (floorAlt < site.waterTableAltitudeM &&
        site.waterLevelAltitudeM < site.waterTableAltitudeM) {
      double head = site.waterTableAltitudeM - site.waterLevelAltitudeM;
      double wetR = site.benchSpec(site.excavatedBenches - 1, site.benchProgress).bottomRadius;
      double perimeter = 2.0 * pi * wetR * std::sqrt(0.5 * (1.0 + site.pitAspect * site.pitAspect));
      // Darcy/Dupuit radial groundwater seepage into open pit walls & floor.
      inflow = site.seepageConductivity * std::sqrt(std::max(0.0, head)) *
               (perimeter * 0.012);
      double maxSeepVol = site.pitVolumeBelow(site.waterTableAltitudeM);
      double room = std::max(0.0, maxSeepVol - site.waterVolumeM3);
      inflow = std::min(inflow, room / dt);
    }
    double outflow = 0.0;
    if (site.pumpEnabled) {
      outflow = std::min(site.pumpCapacityM3PerSec,
                         (site.waterVolumeM3 + inflow * dt) / dt);
    }
    site.waterVolumeM3 = std::max(0.0, site.waterVolumeM3 + (inflow - outflow) * dt);
    double maxVol = site.pitVolumeBelow(site.waterTableAltitudeM);
    if (!site.pumpEnabled && site.waterVolumeM3 > maxVol)
      site.waterVolumeM3 = maxVol;
    site.waterLevelAltitudeM = site.waterLevelForVolume(site.waterVolumeM3);
  }

  static void floodToEquilibrium(StripMineSite &site) {
    site.pumpEnabled = false;
    if (site.pitFloorAltitudeM() < site.waterTableAltitudeM) {
      site.waterVolumeM3 = site.pitVolumeBelow(site.waterTableAltitudeM);
      site.waterLevelAltitudeM = site.waterTableAltitudeM;
    } else {
      site.waterVolumeM3 = 0.0;
      site.waterLevelAltitudeM = site.pitFloorAltitudeM();
    }
  }

  static void drainDry(StripMineSite &site) {
    site.pumpEnabled = true;
    site.waterVolumeM3 = 0.0;
    site.waterLevelAltitudeM = site.pitFloorAltitudeM();
  }

  // Apply planned terraced pit, spiral haul ramp, and volume-conserved spoil
  // heap to `PlanetVoxels`, updating the site's volume ledger & ore tally.
  static void applyToVoxels(PlanetVoxels &voxels, StripMineSite &site,
                            const OreField &ore,
                            const std::function<geology::Sample(Axis)> &provinceFn) {
    const double prevSurface = site.surfaceAltitudeM;
    const double waterTableOffsetFromRim = prevSurface - site.waterTableAltitudeM;
    site.surfaceAltitudeM = voxels.base(site.centerDir);
    if (std::abs(site.surfaceAltitudeM - prevSurface) > 1.0 &&
        waterTableOffsetFromRim > 1.0 && waterTableOffsetFromRim < 80.0) {
      site.waterTableAltitudeM = site.surfaceAltitudeM - waterTableOffsetFromRim;
    }
    const auto frame = site.pitFrame();
    const Axis spoilDir = site.spoilCenterDir();
    const double spoilBaseAlt = voxels.base(spoilDir);

    // Measure actual max terrain height across the pit footprint so Bench 0
    // always clears every local bump/dune cleanly with zero roof bridges.
    double maxPitTerrainH = site.surfaceAltitudeM;
    for (int j = -3; j <= 3; ++j) {
      for (int i = -3; i <= 3; ++i) {
        double eM = double(i) * (site.pitRadiusM * 0.36);
        double nM = double(j) * (site.pitRadiusM * site.pitAspect * 0.36);
        maxPitTerrainH = std::max(maxPitTerrainH,
                                  voxels.base(frame.direction(eM, nM)));
      }
    }

    // 1. Carve terraced benches progressively from rim down to active floor.
    const int benches = std::clamp(site.excavatedBenches, 0, site.plannedBenches);
    site.excavatedBenches = benches;
    for (int k = 0; k < benches; ++k) {
      double f = (k == benches - 1) ? std::clamp(site.benchProgress, 0.0, 1.0) : 1.0;
      if (f <= 1e-4)
        continue;
      auto b = site.benchSpec(k, f);
      double cutHeight = (k == 0)
                             ? std::max(b.height + 18.0,
                                        (maxPitTerrainH - b.floorAlt) + 22.0)
                             : (b.height + 1.4);
      double topR = b.bottomRadius +
                    (b.topRadius - b.bottomRadius) *
                        (cutHeight / std::max(.01, b.height));
      voxels.carveBench(site.centerDir, b.floorAlt, b.bottomRadius, topR,
                        cutHeight, site.pitAspect, 0.14, PlanetVoxels::Basalt);
    }

    // 2. Build continuous spiraling haul ramp inside the pit and causeway out
    // toward the spoil heap, grounded solidly all the way to the pit floor.
    if (benches > 0) {
      auto poly = buildHaulRoadPolyline(site, spoilBaseAlt);
      double halfW = 0.5 * site.rampWidthM;
      double floorAlt = site.pitFloorAltitudeM();
      for (size_t i = 0; i + 1 < poly.size(); ++i) {
        Axis aDir = frame.direction(poly[i].eastM, poly[i].northM);
        Axis bDir = frame.direction(poly[i + 1].eastM, poly[i + 1].northM);
        double segTop = std::max(poly[i].altM, poly[i + 1].altM);
        double fillDepth = poly[i].onPitRamp
                               ? std::max(site.benchHeightM + 4.0,
                                          (segTop - floorAlt) + 3.5)
                               : 7.5;
        voxels.addRamp(aDir, poly[i].altM, bDir, poly[i + 1].altM, halfW,
                       fillDepth, 0.52, PlanetVoxels::Gravel, 0.04);
      }
    }

    // 3. Compute exact excavated volume & ore/overburden split across the pit.
    double excavatedVol = 0.0;
    double oreVol = 0.0;
    double overburdenVol = 0.0;
    double peakGrade = 0.0;
    double gradeSum = 0.0;
    std::array<double, 5> oreByType{};

    const int nGrid = 22;
    const double spanE = site.pitRadiusM * 1.15;
    const double spanN = site.pitRadiusM * site.pitAspect * 1.15;
    const double stepE = (2.0 * spanE) / double(nGrid);
    const double stepN = (2.0 * spanN) / double(nGrid);
    const double cellArea = stepE * stepN;
    for (int j = 0; j < nGrid; ++j) {
      double nM = -spanN + (double(j) + 0.5) * stepN;
      for (int i = 0; i < nGrid; ++i) {
        double eM = -spanE + (double(i) + 0.5) * stepE;
        Axis dir = frame.direction(eM, nM);
        double nativeH = voxels.base(dir);
        auto col = voxels.sampleColumn(dir, nativeH + 10.0);
        double cutDepth = nativeH - col.open;
        if (cutDepth <= 0.05)
          continue;
        double colVol = cutDepth * cellArea;
        excavatedVol += colVol;
        auto prov = provinceFn(dir);
        // Integrate ore vs overburden vertically down the cut column.
        constexpr int vSlices = 4;
        double dz = cutDepth / double(vSlices);
        for (int s = 0; s < vSlices; ++s) {
          double d = (double(s) + 0.5) * dz;
          auto sample = ore.oreGrade(dir, nativeH, nativeH - d, prov);
          peakGrade = std::max(peakGrade, sample.grade);
          if (sample.economic) {
            oreVol += cellArea * dz;
            gradeSum += sample.grade * cellArea * dz;
            oreByType[size_t(sample.type)] += cellArea * dz;
          } else {
            overburdenVol += cellArea * dz;
          }
        }
      }
    }

    site.excavatedVolumeM3 = excavatedVol;
    site.oreExtractedM3 = oreVol;
    site.overburdenRemovedM3 = overburdenVol;
    site.peakOreGrade = peakGrade;
    site.meanOreGrade = oreVol > 1.0 ? gradeSum / oreVol : 0.0;
    size_t dom = 0;
    double domV = 0.0;
    for (size_t i = 1; i < oreByType.size(); ++i) {
      if (oreByType[i] > domV) {
        domV = oreByType[i];
        dom = i;
      }
    }
    if (domV > 0.0)
      site.dominantOre = OreType(dom);

    // 4. Deposit conserved displaced volume onto the neighboring terraced spoil
    // heap, anchoring the base lift 2.5 m into terrain so there are zero edge
    // gaps on sloping ground while matching the above-ground volume ledger.
    double targetSpoilVol = excavatedVol * std::max(0.5, site.swellFactor);
    auto lifts = computeSpoilLifts(site, spoilBaseAlt, targetSpoilVol);
    double spoilDeposited = 0.0;
    for (size_t idx = 0; idx < lifts.size(); ++idx) {
      const auto &l = lifts[idx];
      double anchorSink = (idx == 0) ? 2.5 : 0.4;
      double slopeRad = std::clamp(site.spoilSlopeDeg, 20.0, 50.0) * (pi / 180.0);
      double extraBottomR = anchorSink / std::tan(slopeRad);
      voxels.addBench(spoilDir, l.baseAltitudeM - anchorSink,
                      l.bottomRadiusM + extraBottomR, l.topRadiusM,
                      l.heightM + anchorSink, l.material, kSpoilHeapAspect, 0.16);
      spoilDeposited += l.volumeM3;
    }
    site.spoilDepositedM3 = spoilDeposited;

    // Recompute water level consistent with the current excavation stage.
    if (site.pumpEnabled) {
      drainDry(site);
    } else {
      site.waterVolumeM3 =
          std::min(site.waterVolumeM3, site.pitVolumeBelow(site.waterTableAltitudeM));
      site.waterLevelAltitudeM = site.waterLevelForVolume(site.waterVolumeM3);
    }

    // 5. Stage 2: Build adjacent Tailings Pond, compacted embankment dam, and
    // (if breached) jagged V-shaped breach canyon in PlanetVoxels.
    if (site.tailings.enabled)
      applyTailingsToVoxels(voxels, site);

    // 6. Stage 2: Grade connector haul road from hosted Outpost pad to pit rim.
    if (site.outpost.hosted)
      applyOutpostLinkToVoxels(voxels, site);
  }

  // Configure tailings basin floor, compacted dam crest, hydrostatic head, and
  // initial slurry volume from the terrain height function.
  static void configureTailingsPond(StripMineSite &site,
                                    const std::function<double(Axis)> &baseHeight) {
    site.tailings.enabled = true;
    site.tailings.basinAspect = 1.0; // Circular basin matches curved dam wall at any azimuth
    const Axis pondDir = site.tailingsCenterDir();
    const auto df = site.tailingsDamFrame();
    const double hPond = baseHeight(pondDir);
    const double toeDist = site.tailings.basinRadiusM + 26.0;
    const double hToe = baseHeight(df.direction(toeDist, 0.0));
    const double hFar = baseHeight(df.direction(toeDist + 160.0, 0.0));

    site.tailings.downstreamToeAltM = hToe;
    site.tailings.valleySlope = std::max(0.02, (hToe - hFar) / 160.0);
    site.tailings.basinFloorAltM = hPond - 6.0;
    site.tailings.damCrestAltM = hPond + 5.0;
    site.tailings.damHeightM =
        std::clamp(site.tailings.damCrestAltM - hToe, 8.5, 24.0);
    site.tailings.breachDepthM =
        std::clamp(site.tailings.damCrestAltM - (site.tailings.basinFloorAltM + 0.8),
                   7.5, 11.5);
    const double fullWaterAlt = site.tailings.damCrestAltM - 1.5;
    site.tailings.initialVolumeM3 = site.tailingsVolumeBelow(fullWaterAlt);
    if (site.tailings.breachState == DamBreachState::Intact) {
      site.tailings.waterLevelAltM = fullWaterAlt;
      site.tailings.volumeM3 = site.tailings.initialVolumeM3;
      site.tailings.releasedVolumeM3 = 0.0;
      site.tailings.damIntegrity = 1.0;
      site.tailings.breachProgress = 0.0;
      site.tailings.floodElapsedSec = 0.0;
    } else if (site.tailings.waterLevelAltM <= site.tailings.basinFloorAltM + 0.1) {
      site.tailings.waterLevelAltM = fullWaterAlt;
      site.tailings.volumeM3 = site.tailings.initialVolumeM3;
    }
    site.tailings.hydraulicHeadM = site.tailingsHydraulicHeadM();
  }

  // Carve tailings basin, build compacted arched earthen/rockfill embankment
  // dam, and carve jagged V-shaped breach notch when breached.
  static void applyTailingsToVoxels(PlanetVoxels &voxels, StripMineSite &site) {
    if (!site.tailings.enabled)
      return;
    const Axis pondDir = site.tailingsCenterDir();
    const auto df = site.tailingsDamFrame();
    const double rBasin = site.tailings.basinRadiusM;
    const double floorAlt = site.tailings.basinFloorAltM;
    const double crestAlt = site.tailings.damCrestAltM;
    const double damH = std::max(8.5, site.tailings.damHeightM);

    // Measure max local terrain over basin so carve clears every hillock cleanly.
    double maxBasinTerrain = crestAlt;
    for (int j = -2; j <= 2; ++j)
      for (int i = -2; i <= 2; ++i)
        maxBasinTerrain = std::max(
            maxBasinTerrain,
            voxels.base(df.direction(double(i) * rBasin * 0.42,
                                     double(j) * rBasin * 0.42)));

    // 1. Build ONE seamless monolithic compacted earthen/rockfill embankment
    // dam (zero polygonal chord seams!) anchored deeply below downstream toe,
    // plus a stepped lower rockfill riprap toe buttress bench.
    const double anchorBaseAlt = std::min(site.tailings.downstreamToeAltM, floorAlt) - 10.0;
    const double totalEmbankH = (crestAlt - anchorBaseAlt);
    const double crestOuterR = rBasin + site.tailings.damCrestWidthM;
    const double outerSlopeBatter = 1.38; // realistic 1.4:1 compacted rockfill embankment slope
    const double outerBaseR = crestOuterR + totalEmbankH * outerSlopeBatter;
    voxels.addBench(pondDir, anchorBaseAlt, outerBaseR, crestOuterR,
                    totalEmbankH, PlanetVoxels::Sandstone, 1.0, 0.18);

    // Lower rockfill toe riprap buttress bench wrapping around the embankment base.
    const double toeBermTopAlt = site.tailings.downstreamToeAltM + damH * 0.34;
    if (toeBermTopAlt > anchorBaseAlt + 2.5) {
      const double toeH = toeBermTopAlt - anchorBaseAlt;
      const double toeTopR = crestOuterR + (crestAlt - toeBermTopAlt) * outerSlopeBatter + 4.5;
      const double toeBotR = toeTopR + toeH * 1.48;
      voxels.addBench(pondDir, anchorBaseAlt, toeBotR, toeTopR, toeH,
                      PlanetVoxels::Gravel, 1.0, 0.22);
    }

    // 2. Carve the recessed impounded tailings basin cleanly inside the
    // monolithic embankment, leaving a uniform flat dam crest around the rim.
    const double cutH = (maxBasinTerrain - floorAlt) + 18.0;
    voxels.carveBench(pondDir, floorAlt, rBasin * 0.76, rBasin * 0.98, cutH,
                      1.0, 0.15, PlanetVoxels::Clay);

    // 3. When breached, carve jagged V-shaped breach canyon straight through
    // the compacted embankment wall + scoured plunge gully below the toe.
    if (site.tailings.breachState == DamBreachState::Breached ||
        site.tailings.breachProgress > 0.05) {
      carveDamBreachNotch(voxels, site);
    }
  }

  // Carve only the jagged V-shaped breach notch directly into PlanetVoxels
  // (can be called live on an already-built intact dam without rebuilding!).
  static void carveDamBreachNotch(PlanetVoxels &voxels,
                                  const StripMineSite &site) {
    if (!site.tailings.enabled)
      return;
    const auto df = site.tailingsDamFrame();
    const double rBasin = site.tailings.basinRadiusM;
    const double crestAlt = site.tailings.damCrestAltM;
    const double damH = std::max(8.5, site.tailings.damHeightM);
    const double p = std::clamp(site.tailings.breachProgress, 0.15, 1.0);
    const double notchDepth = site.tailings.breachDepthM * p;
    const double notchFloor = crestAlt - notchDepth;
    const double toeAlt = site.tailings.downstreamToeAltM;

    const double innerR = rBasin * 0.54;
    const double outerR = rBasin + site.tailings.damCrestWidthM + damH * 1.55 + 22.0;
    const double scourEndR = outerR + 42.0;
    const double outFloor = std::min(notchFloor - 0.4, toeAlt + 0.4);
    const double halfW = 0.5 * site.tailings.breachWidthM * p;

    // Stacked open-sky V-shaped breach cuts from floor all the way past crestAlt
    // (including y=0 at every level so zero roof bridge ever remains).
    auto cutSpan = [&](double yOff, double zIn, double zOut, double rad,
                       double rough) {
      voxels.carveCapsule(df.direction(innerR, yOff * 0.85), zIn,
                          df.direction(outerR, yOff * 1.15), zOut, rad, rough);
    };

    // Tier 0: Deep narrow V-throat core.
    cutSpan(0.0, notchFloor + 2.4, outFloor + 2.2, 2.9, 0.42);

    // Tier 1: Lower-mid V-section (center + flanks).
    double z1In = notchFloor + 0.34 * notchDepth + 2.2;
    double z1Out = outFloor + 0.34 * notchDepth + 2.0;
    cutSpan(0.0, z1In, z1Out, 3.4, 0.46);
    cutSpan(-halfW * 0.34, z1In, z1Out, 3.2, 0.52);
    cutSpan(+halfW * 0.34, z1In, z1Out, 3.2, 0.52);

    // Tier 2: Upper-mid V-section (center + wider flanks).
    double z2In = notchFloor + 0.68 * notchDepth + 2.2;
    double z2Out = outFloor + 0.68 * notchDepth + 2.0;
    cutSpan(0.0, z2In, z2Out, 3.9, 0.50);
    cutSpan(-halfW * 0.64, z2In, z2Out, 3.7, 0.58);
    cutSpan(+halfW * 0.64, z2In, z2Out, 3.7, 0.58);

    // Tier 3: Wide open-sky crest breach mouth clearing cleanly above damCrestAltM.
    double z3In = crestAlt + 1.4;
    double z3Out = crestAlt - 0.6;
    cutSpan(0.0, z3In, z3Out, 4.5, 0.52);
    cutSpan(-halfW * 0.48, z3In, z3Out, 4.3, 0.56);
    cutSpan(+halfW * 0.48, z3In, z3Out, 4.3, 0.56);
    cutSpan(-halfW * 0.94, z3In + 0.4, z3Out + 0.2, 4.1, 0.62);
    cutSpan(+halfW * 0.94, z3In + 0.4, z3Out + 0.2, 4.1, 0.62);

    // Eroded downstream plunge gully cutting into the upper valley slope.
    Axis out0 = df.direction(outerR, 0.0);
    Axis scourEnd = df.direction(scourEndR, 0.0);
    double scourEndAlt = voxels.base(scourEnd);
    voxels.carveCapsule(out0, toeAlt + 1.8, scourEnd, scourEndAlt + 0.6, 3.8, 0.45);
  }

  // Grade a clean gravel haul road connecting the hosted Outpost processing pad
  // right into the mine pit rim exit (staying cleanly outside the pit lip).
  static void applyOutpostLinkToVoxels(PlanetVoxels &voxels,
                                       const StripMineSite &site) {
    if (!site.outpost.hosted)
      return;
    const auto mf = site.mineFrame();
    const double rimE = 18.0;
    const double rimN = site.pitRadiusM * site.pitAspect + 10.0;
    const double padEdgeE = site.outpost.offsetEastM;
    const double padEdgeN =
        site.outpost.offsetNorthM - site.outpost.padHalfWidthM * 0.90;

    constexpr int segs = 4;
    Axis prevDir = mf.direction(rimE, rimN);
    double prevAlt = voxels.base(prevDir) + 0.18;
    for (int i = 1; i <= segs; ++i) {
      double t = double(i) / double(segs);
      double curE = rimE + (padEdgeE - rimE) * t;
      double curN = rimN + (padEdgeN - rimN) * t;
      Axis curDir = mf.direction(curE, curN);
      double curAlt = voxels.base(curDir) + 0.18;
      voxels.addRamp(prevDir, prevAlt, curDir, curAlt, 4.2, 3.2, 0.78,
                     PlanetVoxels::Gravel, 0.03);
      prevDir = curDir;
      prevAlt = curAlt;
    }
  }

  // Advance tailings dam structural integrity, seepage, and breach weir outflow.
  static void stepTailingsDam(StripMineSite &site, double dt) {
    if (!site.tailings.enabled || dt <= 0.0)
      return;
    auto &tp = site.tailings;
    tp.hydraulicHeadM = site.tailingsHydraulicHeadM();
    if (tp.breachState == DamBreachState::Intact) {
      // Intact dam retains full impoundment with steady integrity.
      return;
    }
    if (tp.breachState == DamBreachState::Seeping) {
      // Progressive piping erosion under hydraulic head lowers integrity.
      double erodeRate = 0.012 * std::sqrt(std::max(0.0, tp.hydraulicHeadM) / 10.0);
      tp.damIntegrity = std::max(0.0, tp.damIntegrity - erodeRate * dt);
      double seepQ = 4.5 * (1.0 - tp.damIntegrity) * std::sqrt(std::max(0.0, tp.hydraulicHeadM));
      double dVol = std::min(tp.volumeM3, seepQ * dt);
      tp.volumeM3 = std::max(0.0, tp.volumeM3 - dVol);
      tp.releasedVolumeM3 += dVol;
      tp.waterLevelAltM = site.tailingsLevelForVolume(tp.volumeM3);
      tp.hydraulicHeadM = site.tailingsHydraulicHeadM();
      if (tp.damIntegrity <= 0.25) {
        tp.breachState = DamBreachState::Breached;
        tp.breachProgress = 1.0;
      }
      return;
    }
    // Breached state: broad-crested V-notch weir discharge Q = C_d * b * H^(3/2).
    tp.floodElapsedSec += dt;
    tp.breachProgress = std::min(1.0, std::max(tp.breachProgress, 1.0));
    double notchFloor = tp.damCrestAltM - tp.breachDepthM * tp.breachProgress;
    double weirHead = std::max(0.0, tp.waterLevelAltM - notchFloor);
    if (weirHead > 0.02 && tp.volumeM3 > 1.0) {
      double effWidth = 0.55 * tp.breachWidthM * tp.breachProgress;
      double qOut = 1.68 * effWidth * weirHead * std::sqrt(weirHead);
      double dVol = std::min(tp.volumeM3, qOut * dt);
      tp.volumeM3 = std::max(0.0, tp.volumeM3 - dVol);
      tp.releasedVolumeM3 += dVol;
      tp.waterLevelAltM = site.tailingsLevelForVolume(tp.volumeM3);
    }
    tp.hydraulicHeadM = site.tailingsHydraulicHeadM();
  }

  static void triggerDamSeepage(StripMineSite &site) {
    if (!site.tailings.enabled)
      return;
    site.tailings.breachState = DamBreachState::Seeping;
    site.tailings.damIntegrity = std::min(site.tailings.damIntegrity, 0.52);
    site.tailings.breachProgress = 0.0;
  }

  static void triggerDamBreach(StripMineSite &site,
                               PlanetVoxels *voxels = nullptr) {
    if (!site.tailings.enabled)
      return;
    bool newlyBreached = site.tailings.breachState != DamBreachState::Breached;
    site.tailings.breachState = DamBreachState::Breached;
    site.tailings.damIntegrity = 0.08;
    site.tailings.breachProgress = 1.0;
    if (voxels && newlyBreached)
      carveDamBreachNotch(*voxels, site);
  }

  // Feed fresh excavated benches & spoil heaps into environmental weathering
  // age (0=fresh raw cut -> 1=dust-veiled, rain-streaked, moss-colonized).
  static void setWeatheringAge(StripMineSite &site, double age,
                               double moisture = 0.58, double aridity = 0.48) {
    double a = std::clamp(age, 0.0, 1.0);
    auto smooth = [](double e0, double e1, double x) {
      double t = std::clamp((x - e0) / std::max(1e-6, e1 - e0), 0.0, 1.0);
      return t * t * (3.0 - 2.0 * t);
    };
    site.weatheringAge = a;
    if (a <= 1e-6) {
      site.weatheringElapsedDays = 0.0;
      site.benchDustAccum = 0.0;
      site.runoffStreakIntensity = 0.0;
      site.perimeterRegrowth = 0.0;
      return;
    }
    site.weatheringElapsedDays =
        (a >= 0.999) ? 800.0 : -120.0 * std::log(std::max(1e-4, 1.0 - a));
    // Dust settles first on flat berms & spoil terraces.
    site.benchDustAccum = std::clamp(
        (1.0 - std::exp(-a * 2.9)) * (0.72 + 0.45 * aridity), 0.0, 1.0);
    // Vertical rainwash runoff streaks etch bench walls & spoil flanks next.
    site.runoffStreakIntensity = std::clamp(
        smooth(0.05, 0.78, a) * (0.68 + 0.52 * moisture), 0.0, 1.0);
    // Pioneer moss/lichen/scrub slowly colonizes rims, crevices, and spoil toe.
    site.perimeterRegrowth = std::clamp(
        smooth(0.18, 0.96, a) * (0.62 + 0.58 * moisture), 0.0, 1.0);
  }

  static void stepWeathering(StripMineSite &site, double dtDays,
                             double moisture = 0.58, double aridity = 0.48) {
    if (dtDays <= 0.0)
      return;
    site.weatheringElapsedDays += dtDays;
    double age = std::clamp(1.0 - std::exp(-site.weatheringElapsedDays / 120.0),
                            0.0, 1.0);
    double savedDays = site.weatheringElapsedDays;
    setWeatheringAge(site, age, moisture, aridity);
    site.weatheringElapsedDays = savedDays;
  }

  // Build an Outpost v2 Manifest hosting the given StripMineSite (flattened
  // processing pad + graded connector ramp + industrial outpost structures).
  static outpost::Manifest
  buildHostedOutpostManifest(const StripMineSite &site,
                             const WorldSeed &worldSeed,
                             const std::string &mineManifestRef = {}) {
    outpost::Manifest m;
    m.version = 2;
    m.seed = worldSeed.masterSeed;
    m.worldLock = seed_io::encode(worldSeed);
    m.stripMineManifest = mineManifestRef.empty()
                              ? (site.outpost.outpostManifestRef.empty()
                                     ? (site.id + ".json")
                                     : site.outpost.outpostManifestRef)
                              : mineManifestRef;

    const auto mf = site.mineFrame();
    const Axis padDir = site.outpostCenterDir();
    auto poseAt = [&](double localE, double localN, double hdgOffset = 0.0,
                      double scale = 1.0) {
      Axis d = mf.direction(localE, localN);
      outpost::Pose p = outpost::location(d);
      p.headingDeg = std::remainder(site.headingDeg + hdgOffset, 360.0);
      p.scale = scale;
      return p;
    };

    const double pe = site.outpost.offsetEastM;
    const double pn = site.outpost.offsetNorthM;

    // 1. Flattened processing & dispatch outpost pad.
    outpost::Stamp pad;
    pad.id = site.outpost.outpostId + "-pad";
    pad.kind = outpost::StampKind::FlattenPad;
    pad.pose = outpost::location(padDir);
    pad.pose.headingDeg = std::remainder(site.headingDeg, 360.0);
    pad.pose.scale = 1.0;
    pad.footprint = {site.outpost.padHalfLengthM, site.outpost.padHalfWidthM,
                     0.38};
    m.stamps.push_back(pad);

    // 2. Graded haul-road connector ramp linking pad toward pit rim.
    outpost::Stamp road;
    road.id = site.outpost.outpostId + "-haul-link";
    road.kind = outpost::StampKind::GradeRamp;
    road.pose = poseAt(pe + 16.0, pn - site.outpost.padHalfWidthM - 10.0, 15.0);
    road.footprint = {18.0, 7.0, 0.35};
    road.grade = -0.025;
    m.stamps.push_back(road);

    // 3. Industrial Outpost Structures (rendered by outpost::StructureRenderer).
    m.structures.push_back(
        {site.outpost.outpostId + "-ops-hab",
         "outpost/hab",
         poseAt(pe - 9.0, pn + 5.0, 90.0, 1.35),
         {7.2, 5.8, 0.30},
         false});
    m.structures.push_back(
        {site.outpost.outpostId + "-assay-hab",
         "outpost/hab",
         poseAt(pe + 11.0, pn + 6.0, 0.0, 1.15),
         {6.2, 5.0, 0.30},
         false});
    m.structures.push_back(
        {site.outpost.outpostId + "-dispatch-tower",
         "outpost/tower",
         poseAt(pe + 14.0, pn - 7.0, 45.0, 1.25),
         {4.2, 4.2, 0.30},
         false});
    m.structures.push_back(
        {site.outpost.outpostId + "-ore-apron",
         "outpost/pad",
         poseAt(pe - 6.0, pn - 9.0, 0.0, 1.20),
         {8.2, 8.2, 0.30},
         false});
    m.structures.push_back(
        {site.outpost.outpostId + "-retaining-wall",
         "outpost/wall",
         poseAt(pe - 20.0, pn - 2.0, 0.0, 1.25),
         {3.2, 8.5, 0.30},
         false});
    return m;
  }

  // Pick a dramatic Stage 2 site perched on an open upland bench overlooking a
  // real descending valley so the Tailings Dam impounds high hydraulic head
  // directly above a sweeping valley flood corridor.
  static StripMineSite chooseStage2DemoSite(const Geography &geo,
                                            uint64_t worldSeed,
                                            bool flooded = false) {
    OreField ore(worldSeed);
    const std::array<Axis, 3> seeds{
        normalized(axis(mountainRegion())),
        normalized(axis(desertRegion())),
        normalized({-0.58, 0.66, 0.48})};

    Axis bestDir = seeds[0];
    double bestHeading = 0.0;
    double bestScore = -1e18;

    for (Axis seedRegion : seeds) {
      auto regionFrame = SiteFrame::at(seedRegion, 0.0);
      for (int j = -10; j <= 10; ++j) {
        for (int i = -10; i <= 10; ++i) {
          Axis d = regionFrame.direction(double(i) * 2000.0, double(j) * 2000.0);
          double h = geo.elevation(d);
          if (h < 50.0 || h > 900.0)
            continue;
          auto prov = geo.sample(d.render());
          if (prov.wet > 0.38f)
            continue; // keep open rocky/arid visibility (no dense canopy cover)

          for (int azIdx = 0; azIdx < 8; ++azIdx) {
            double hdg = double(azIdx) * 45.0;
            auto mf = SiteFrame::at(d, hdg);
            // Check upland plateau flatness for Pit + Spoil + Outpost.
            double minPlat = h, maxPlat = h;
            bool bad = false;
            const std::array<std::array<double, 2>, 7> platPts{{
                {0.0, 0.0},
                {70.0, 0.0},
                {168.0, 24.0},
                {14.0, 124.0},
                {-45.0, 65.0},
                {60.0, -55.0},
                {-65.0, -15.0}}};
            for (auto pt : platPts) {
              double hp = geo.elevation(mf.direction(pt[0], pt[1]));
              if (hp < 30.0) {
                bad = true;
                break;
              }
              minPlat = std::min(minPlat, hp);
              maxPlat = std::max(maxPlat, hp);
            }
            if (bad)
              continue;
            double platRelief = maxPlat - minPlat;
            if (platRelief > 18.0)
              continue;

            // Check Tailings Pond lip (-126, -30) and descending valley along -east!
            double hPond = geo.elevation(mf.direction(-126.0, -30.0));
            if (hPond < h - 10.0 || hPond > h + 6.0)
              continue;
            double hToe = geo.elevation(mf.direction(-198.0, -30.0));
            double hMid = geo.elevation(mf.direction(-285.0, -30.0));
            double hFar = geo.elevation(mf.direction(-385.0, -30.0));
            double dropToe = hPond - hToe;
            double dropMid = hPond - hMid;
            double dropFar = hPond - hFar;
            if (dropToe < 4.5 || dropMid < 14.0 || dropFar < 22.0 ||
                hMid >= hToe - 2.0 || hFar >= hMid - 2.0 || hFar < 6.0)
              continue;
            if (dropFar > 95.0)
              continue;

            // Prefer natural valley banks flanking the downstream channel.
            double hLeftBank = geo.elevation(mf.direction(-285.0, -110.0));
            double hRightBank = geo.elevation(mf.direction(-285.0, 50.0));
            double channelDepth =
                std::max(0.0, 0.5 * (hLeftBank + hRightBank) - hMid);

            auto sample = ore.oreGrade(d, h, h - 18.0, prov);
            double idealDropScore =
                45.0 - std::abs(dropFar - 42.0) * 0.9 - std::abs(dropToe - 10.0) * 1.4;
            double score = idealDropScore - platRelief * 4.5 +
                           std::min(channelDepth, 22.0) * 2.2 +
                           sample.grade * 40.0 + double(prov.dry) * 18.0 +
                           double(prov.belt) * 16.0 - double(prov.wet) * 40.0;
            if (score > bestScore) {
              bestScore = score;
              bestDir = d;
              bestHeading = hdg;
            }
          }
        }
      }
    }

    // Fallback to chooseDemoSite if no valley rim met strict thresholds.
    StripMineSite site = (bestScore > -1e17)
                             ? StripMineSite{}
                             : chooseDemoSite(geo, worldSeed, flooded);
    if (bestScore > -1e17) {
      double bestElev = geo.elevation(bestDir);
      site.id = "strip-mine-alpha";
      site.worldSeed = worldSeed;
      site.centerDir = bestDir;
      site.headingDeg = bestHeading;
      site.surfaceAltitudeM = bestElev;
      site.pitRadiusM = 74.0;
      site.pitAspect = 1.16;
      site.benchHeightM = 6.5;
      site.benchBermWidthM = 9.5;
      site.batterAngleDeg = 68.0;
      site.rampSlopeDeg = 6.5;
      site.rampWidthM = 10.5;
      site.plannedBenches = 4;
      site.excavatedBenches = 4;
      site.benchProgress = 1.0;
      site.spoilOffsetEastM = 168.0;
      site.spoilOffsetNorthM = 24.0;
      site.spoilBaseRadiusM = 72.0;
      site.spoilLiftHeightM = 6.0;
      site.spoilSlopeDeg = 35.0;
      site.swellFactor = 1.0;
      site.waterTableAltitudeM = bestElev - 13.5;
      site.pumpEnabled = !flooded;
      site.pumpCapacityM3PerSec = 95.0;
      site.seepageConductivity = 3.2;
      if (flooded)
        floodToEquilibrium(site);
      else
        drainDry(site);
    }

    site.tailings.enabled = true;
    site.tailings.offsetEastM = -126.0;
    site.tailings.offsetNorthM = -30.0;
    site.tailings.dischargeAzimuthDeg = 180.0;
    site.tailings.basinRadiusM = 46.0;
    site.tailings.basinAspect = 1.0;
    site.tailings.damCrestWidthM = 9.6;
    site.tailings.damLengthM = 94.0;
    site.tailings.breachWidthM = 18.0;
    configureTailingsPond(site, [&](Axis d) { return geo.elevation(d); });

    site.outpost.hosted = true;
    site.outpost.outpostId = "outpost-mining-ops";
    site.outpost.offsetEastM = 14.0;
    site.outpost.offsetNorthM = 124.0;
    site.outpost.padHalfLengthM = 28.0;
    site.outpost.padHalfWidthM = 22.0;
    return site;
  }

  // Pick a scenic, open, genuinely flat upland ore deposit suitable for Stage 1
  // demonstration and verification across orbital, rim, bench, and flooded views.
  static StripMineSite chooseDemoSite(const Geography &geo, uint64_t worldSeed,
                                      bool flooded = false) {
    OreField ore(worldSeed);
    // Search wide candidate grids around open arid/highland terraces so we land
    // on a genuinely flat plateau (< 5 m relief across the full 320 m pit+spoil
    // footprint), avoiding dunes and canyon walls.
    const std::array<Axis, 3> seeds{
        normalized(axis(desertRegion())),
        normalized(axis(mountainRegion())),
        normalized({-0.58, 0.66, 0.48})};

    Axis bestDir = seeds[0];
    double bestScore = -1e18;
    double bestElev = geo.elevation(bestDir);

    for (Axis seedRegion : seeds) {
      auto regionFrame = SiteFrame::at(seedRegion, 0.0);
      for (int j = -10; j <= 10; ++j) {
        for (int i = -10; i <= 10; ++i) {
          Axis d = regionFrame.direction(double(i) * 2200.0, double(j) * 2200.0);
          double h = geo.elevation(d);
          if (h < 22.0 || h > 1400.0)
            continue;
          // Dense 5x5 footprint flatness check covering both pit and spoil heap.
          auto local = SiteFrame::at(d, 0.0);
          double minH = h, maxH = h;
          bool dropOff = false;
          for (int gy = -2; gy <= 2 && !dropOff; ++gy) {
            for (int gx = -2; gx <= 2; ++gx) {
              double eM = double(gx) * 65.0 + 55.0; // bias toward spoil side
              double nM = double(gy) * 60.0;
              double hs = geo.elevation(local.direction(eM, nM));
              if (hs < 12.0) {
                dropOff = true;
                break;
              }
              minH = std::min(minH, hs);
              maxH = std::max(maxH, hs);
            }
          }
          if (dropOff)
            continue;
          double relief = maxH - minH;
          if (relief > 12.0)
            continue;
          auto prov = geo.sample(d.render());
          auto sample = ore.oreGrade(d, h, h - 18.0, prov);
          // Strongly prioritize ultra-flat open arid/rocky plateaus with rich ore.
          double score = -relief * 14.0 + sample.grade * 70.0 +
                         double(prov.dry) * 25.0 + double(prov.belt) * 14.0 -
                         double(prov.wet) * 22.0;
          if (score > bestScore) {
            bestScore = score;
            bestDir = d;
            bestElev = h;
          }
        }
      }
    }
    bestElev = geo.elevation(bestDir);

    StripMineSite site;
    site.id = "strip-mine-alpha";
    site.worldSeed = worldSeed;
    site.centerDir = bestDir;
    site.headingDeg = 18.0;
    site.surfaceAltitudeM = bestElev;
    site.pitRadiusM = 74.0;
    site.pitAspect = 1.16;
    site.benchHeightM = 6.5;
    site.benchBermWidthM = 9.5;
    site.batterAngleDeg = 68.0;
    site.rampSlopeDeg = 6.5;
    site.rampWidthM = 10.5;
    site.plannedBenches = 4;
    site.excavatedBenches = 4;
    site.benchProgress = 1.0;
    site.spoilOffsetEastM = 168.0;
    site.spoilOffsetNorthM = 24.0;
    site.spoilBaseRadiusM = 72.0;
    site.spoilLiftHeightM = 6.0;
    site.spoilSlopeDeg = 35.0;
    site.swellFactor = 1.0;
    // Place local perched groundwater table 13.5 m below rim so the bottom 2
    // benches (12.5 m deep below water table) flood into a deep quarry lake.
    site.waterTableAltitudeM = bestElev - 13.5;
    site.pumpEnabled = !flooded;
    site.pumpCapacityM3PerSec = 95.0;
    site.seepageConductivity = 3.2;
    if (flooded)
      floodToEquilibrium(site);
    else
      drainDry(site);
    return site;
  }
};

struct StripMineManifest {
  uint32_t schemaVersion = 1;
  uint64_t worldSeed = 0;
  std::vector<StripMineSite> sites;
};

// JSON serialization matching world_seed_json.hpp / outpost_stamps style.
inline std::string encodeManifestJson(const StripMineManifest &manifest) {
  using Json = std::unique_ptr<json_object, decltype(&json_object_put)>;
  Json root(json_object_new_object(), json_object_put);
  auto decimal = [](double value) {
    char buf[64];
    auto end = std::to_chars(buf, buf + sizeof(buf) - 1, value).ptr;
    *end = 0;
    return json_object_new_double_s(value, buf);
  };
  auto add = [](json_object *obj, const char *key, json_object *val) {
    json_object_object_add(obj, key, val);
  };

  add(root.get(), "schemaVersion", json_object_new_int(int(manifest.schemaVersion)));
  add(root.get(), "worldSeed",
      json_object_new_string(std::to_string(manifest.worldSeed).c_str()));

  json_object *arr = json_object_new_array();
  for (const auto &s : manifest.sites) {
    json_object *o = json_object_new_object();
    add(o, "id", json_object_new_string(s.id.c_str()));
    add(o, "worldSeed", json_object_new_string(std::to_string(s.worldSeed).c_str()));
    json_object *dir = json_object_new_array();
    json_object_array_add(dir, decimal(s.centerDir.x));
    json_object_array_add(dir, decimal(s.centerDir.y));
    json_object_array_add(dir, decimal(s.centerDir.z));
    add(o, "centerDir", dir);
    add(o, "headingDeg", decimal(s.headingDeg));
    add(o, "surfaceAltitudeM", decimal(s.surfaceAltitudeM));
    add(o, "pitRadiusM", decimal(s.pitRadiusM));
    add(o, "pitAspect", decimal(s.pitAspect));
    add(o, "benchHeightM", decimal(s.benchHeightM));
    add(o, "benchBermWidthM", decimal(s.benchBermWidthM));
    add(o, "batterAngleDeg", decimal(s.batterAngleDeg));
    add(o, "rampSlopeDeg", decimal(s.rampSlopeDeg));
    add(o, "rampWidthM", decimal(s.rampWidthM));
    add(o, "plannedBenches", json_object_new_int(s.plannedBenches));
    add(o, "excavatedBenches", json_object_new_int(s.excavatedBenches));
    add(o, "benchProgress", decimal(s.benchProgress));
    add(o, "spoilOffsetEastM", decimal(s.spoilOffsetEastM));
    add(o, "spoilOffsetNorthM", decimal(s.spoilOffsetNorthM));
    add(o, "spoilBaseRadiusM", decimal(s.spoilBaseRadiusM));
    add(o, "spoilLiftHeightM", decimal(s.spoilLiftHeightM));
    add(o, "spoilSlopeDeg", decimal(s.spoilSlopeDeg));
    add(o, "swellFactor", decimal(s.swellFactor));
    add(o, "excavatedVolumeM3", decimal(s.excavatedVolumeM3));
    add(o, "oreExtractedM3", decimal(s.oreExtractedM3));
    add(o, "overburdenRemovedM3", decimal(s.overburdenRemovedM3));
    add(o, "spoilDepositedM3", decimal(s.spoilDepositedM3));
    add(o, "dominantOre", json_object_new_string(oreTypeCode(s.dominantOre)));
    add(o, "peakOreGrade", decimal(s.peakOreGrade));
    add(o, "meanOreGrade", decimal(s.meanOreGrade));
    add(o, "meanOverburdenDepthM", decimal(s.meanOverburdenDepthM));
    add(o, "waterTableAltitudeM", decimal(s.waterTableAltitudeM));
    add(o, "pumpEnabled", json_object_new_boolean(s.pumpEnabled ? 1 : 0));
    add(o, "pumpCapacityM3PerSec", decimal(s.pumpCapacityM3PerSec));
    add(o, "seepageConductivity", decimal(s.seepageConductivity));
    add(o, "waterVolumeM3", decimal(s.waterVolumeM3));
    add(o, "waterLevelAltitudeM", decimal(s.waterLevelAltitudeM));

    // Stage 2 fields (always serialized for schemaVersion >= 2 or when active).
    if (manifest.schemaVersion >= 2 || s.tailings.enabled) {
      json_object *tp = json_object_new_object();
      add(tp, "enabled", json_object_new_boolean(s.tailings.enabled ? 1 : 0));
      add(tp, "offsetEastM", decimal(s.tailings.offsetEastM));
      add(tp, "offsetNorthM", decimal(s.tailings.offsetNorthM));
      add(tp, "dischargeAzimuthDeg", decimal(s.tailings.dischargeAzimuthDeg));
      add(tp, "basinRadiusM", decimal(s.tailings.basinRadiusM));
      add(tp, "basinAspect", decimal(s.tailings.basinAspect));
      add(tp, "basinFloorAltM", decimal(s.tailings.basinFloorAltM));
      add(tp, "damCrestAltM", decimal(s.tailings.damCrestAltM));
      add(tp, "damCrestWidthM", decimal(s.tailings.damCrestWidthM));
      add(tp, "damLengthM", decimal(s.tailings.damLengthM));
      add(tp, "damHeightM", decimal(s.tailings.damHeightM));
      add(tp, "downstreamToeAltM", decimal(s.tailings.downstreamToeAltM));
      add(tp, "valleySlope", decimal(s.tailings.valleySlope));
      add(tp, "waterLevelAltM", decimal(s.tailings.waterLevelAltM));
      add(tp, "volumeM3", decimal(s.tailings.volumeM3));
      add(tp, "initialVolumeM3", decimal(s.tailings.initialVolumeM3));
      add(tp, "releasedVolumeM3", decimal(s.tailings.releasedVolumeM3));
      add(tp, "damIntegrity", decimal(s.tailings.damIntegrity));
      add(tp, "hydraulicHeadM", decimal(s.tailings.hydraulicHeadM));
      add(tp, "breachState",
          json_object_new_string(damBreachStateCode(s.tailings.breachState)));
      add(tp, "breachWidthM", decimal(s.tailings.breachWidthM));
      add(tp, "breachDepthM", decimal(s.tailings.breachDepthM));
      add(tp, "breachProgress", decimal(s.tailings.breachProgress));
      add(tp, "floodElapsedSec", decimal(s.tailings.floodElapsedSec));
      add(o, "tailings", tp);
    }
    if (manifest.schemaVersion >= 2 || s.outpost.hosted) {
      json_object *op = json_object_new_object();
      add(op, "hosted", json_object_new_boolean(s.outpost.hosted ? 1 : 0));
      add(op, "outpostId", json_object_new_string(s.outpost.outpostId.c_str()));
      add(op, "outpostManifestRef",
          json_object_new_string(s.outpost.outpostManifestRef.c_str()));
      add(op, "offsetEastM", decimal(s.outpost.offsetEastM));
      add(op, "offsetNorthM", decimal(s.outpost.offsetNorthM));
      add(op, "padHalfLengthM", decimal(s.outpost.padHalfLengthM));
      add(op, "padHalfWidthM", decimal(s.outpost.padHalfWidthM));
      add(o, "outpost", op);
    }
    if (manifest.schemaVersion >= 2 || s.weatheringAge > 0.0) {
      json_object *wx = json_object_new_object();
      add(wx, "weatheringAge", decimal(s.weatheringAge));
      add(wx, "weatheringElapsedDays", decimal(s.weatheringElapsedDays));
      add(wx, "benchDustAccum", decimal(s.benchDustAccum));
      add(wx, "runoffStreakIntensity", decimal(s.runoffStreakIntensity));
      add(wx, "perimeterRegrowth", decimal(s.perimeterRegrowth));
      add(o, "weathering", wx);
    }
    json_object_array_add(arr, o);
  }
  add(root.get(), "sites", arr);
  return std::string(
             json_object_to_json_string_ext(root.get(), JSON_C_TO_STRING_PRETTY)) +
         "\n";
}

inline StripMineManifest decodeManifestJson(const std::string &text) {
  if (text.size() > 1024 * 1024 || text.find('\0') != std::string::npos)
    throw std::invalid_argument("Invalid strip mine manifest size");
  using Json = std::unique_ptr<json_object, decltype(&json_object_put)>;
  std::unique_ptr<json_tokener, decltype(&json_tokener_free)> tok(
      json_tokener_new(), json_tokener_free);
  json_tokener_set_flags(tok.get(),
                         JSON_TOKENER_STRICT | JSON_TOKENER_VALIDATE_UTF8);
  Json root(
      json_tokener_parse_ex(tok.get(), text.c_str(), int(text.size() + 1)),
      json_object_put);
  if (!root || json_tokener_get_error(tok.get()) != json_tokener_success ||
      !json_object_is_type(root.get(), json_type_object))
    throw std::invalid_argument("Malformed strip mine JSON");

  auto get = [](json_object *obj, const char *key) {
    json_object *v = nullptr;
    if (!json_object_object_get_ex(obj, key, &v) || !v)
      throw std::invalid_argument(std::string("Missing field: ") + key);
    return v;
  };
  auto getNum = [&](json_object *obj, const char *key) {
    json_object *v = get(obj, key);
    if (!json_object_is_type(v, json_type_double) &&
        !json_object_is_type(v, json_type_int))
      throw std::invalid_argument(std::string("Non-numeric field: ") + key);
    double d = json_object_get_double(v);
    if (!std::isfinite(d))
      throw std::invalid_argument(std::string("Non-finite field: ") + key);
    return d;
  };
  auto getInt = [&](json_object *obj, const char *key) {
    json_object *v = get(obj, key);
    if (!json_object_is_type(v, json_type_int))
      throw std::invalid_argument(std::string("Non-integer field: ") + key);
    return json_object_get_int(v);
  };
  auto getBool = [&](json_object *obj, const char *key) {
    json_object *v = get(obj, key);
    if (!json_object_is_type(v, json_type_boolean))
      throw std::invalid_argument(std::string("Non-boolean field: ") + key);
    return json_object_get_boolean(v) != 0;
  };
  auto getStr = [&](json_object *obj, const char *key) -> std::string {
    json_object *v = get(obj, key);
    if (!json_object_is_type(v, json_type_string))
      throw std::invalid_argument(std::string("Non-string field: ") + key);
    return json_object_get_string(v);
  };
  auto parseU64 = [](const std::string &s, const char *name) {
    uint64_t out = 0;
    auto res = std::from_chars(s.data(), s.data() + s.size(), out);
    if (res.ec != std::errc{} || res.ptr != s.data() + s.size())
      throw std::invalid_argument(std::string("Invalid uint64: ") + name);
    return out;
  };

  StripMineManifest m;
  int ver = getInt(root.get(), "schemaVersion");
  if (ver != 1 && ver != 2)
    throw std::invalid_argument("Unsupported strip mine schemaVersion");
  m.schemaVersion = uint32_t(ver);
  m.worldSeed = parseU64(getStr(root.get(), "worldSeed"), "worldSeed");

  json_object *sitesArr = get(root.get(), "sites");
  if (!json_object_is_type(sitesArr, json_type_array))
    throw std::invalid_argument("sites must be an array");
  size_t count = json_object_array_length(sitesArr);
  m.sites.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    json_object *o = json_object_array_get_idx(sitesArr, i);
    if (!o || !json_object_is_type(o, json_type_object))
      throw std::invalid_argument("site entry must be an object");
    StripMineSite s;
    s.id = getStr(o, "id");
    if (s.id.empty())
      throw std::invalid_argument("site id cannot be empty");
    s.worldSeed = parseU64(getStr(o, "worldSeed"), "site.worldSeed");
    json_object *dir = get(o, "centerDir");
    if (!json_object_is_type(dir, json_type_array) ||
        json_object_array_length(dir) != 3)
      throw std::invalid_argument("centerDir must have 3 elements");
    auto dirComp = [&](size_t idx) {
      json_object *c = json_object_array_get_idx(dir, idx);
      if (!c || (!json_object_is_type(c, json_type_double) &&
                 !json_object_is_type(c, json_type_int)))
        throw std::invalid_argument("Invalid centerDir element");
      double d = json_object_get_double(c);
      if (!std::isfinite(d))
        throw std::invalid_argument("Non-finite centerDir element");
      return d;
    };
    s.centerDir = normalized({dirComp(0), dirComp(1), dirComp(2)});
    s.headingDeg = getNum(o, "headingDeg");
    s.surfaceAltitudeM = getNum(o, "surfaceAltitudeM");
    s.pitRadiusM = getNum(o, "pitRadiusM");
    s.pitAspect = getNum(o, "pitAspect");
    s.benchHeightM = getNum(o, "benchHeightM");
    s.benchBermWidthM = getNum(o, "benchBermWidthM");
    s.batterAngleDeg = getNum(o, "batterAngleDeg");
    s.rampSlopeDeg = getNum(o, "rampSlopeDeg");
    s.rampWidthM = getNum(o, "rampWidthM");
    s.plannedBenches = getInt(o, "plannedBenches");
    s.excavatedBenches = getInt(o, "excavatedBenches");
    s.benchProgress = getNum(o, "benchProgress");
    s.spoilOffsetEastM = getNum(o, "spoilOffsetEastM");
    s.spoilOffsetNorthM = getNum(o, "spoilOffsetNorthM");
    s.spoilBaseRadiusM = getNum(o, "spoilBaseRadiusM");
    s.spoilLiftHeightM = getNum(o, "spoilLiftHeightM");
    s.spoilSlopeDeg = getNum(o, "spoilSlopeDeg");
    s.swellFactor = getNum(o, "swellFactor");
    s.excavatedVolumeM3 = getNum(o, "excavatedVolumeM3");
    s.oreExtractedM3 = getNum(o, "oreExtractedM3");
    s.overburdenRemovedM3 = getNum(o, "overburdenRemovedM3");
    s.spoilDepositedM3 = getNum(o, "spoilDepositedM3");
    if (!parseOreTypeCode(getStr(o, "dominantOre"), s.dominantOre))
      throw std::invalid_argument("Unknown dominantOre code");
    s.peakOreGrade = getNum(o, "peakOreGrade");
    s.meanOreGrade = getNum(o, "meanOreGrade");
    s.meanOverburdenDepthM = getNum(o, "meanOverburdenDepthM");
    s.waterTableAltitudeM = getNum(o, "waterTableAltitudeM");
    s.pumpEnabled = getBool(o, "pumpEnabled");
    s.pumpCapacityM3PerSec = getNum(o, "pumpCapacityM3PerSec");
    s.seepageConductivity = getNum(o, "seepageConductivity");
    s.waterVolumeM3 = getNum(o, "waterVolumeM3");
    s.waterLevelAltitudeM = getNum(o, "waterLevelAltitudeM");

    if (json_object *tp = nullptr;
        json_object_object_get_ex(o, "tailings", &tp) && tp) {
      if (!json_object_is_type(tp, json_type_object))
        throw std::invalid_argument("tailings must be an object");
      s.tailings.enabled = getBool(tp, "enabled");
      s.tailings.offsetEastM = getNum(tp, "offsetEastM");
      s.tailings.offsetNorthM = getNum(tp, "offsetNorthM");
      s.tailings.dischargeAzimuthDeg = getNum(tp, "dischargeAzimuthDeg");
      s.tailings.basinRadiusM = getNum(tp, "basinRadiusM");
      s.tailings.basinAspect = getNum(tp, "basinAspect");
      s.tailings.basinFloorAltM = getNum(tp, "basinFloorAltM");
      s.tailings.damCrestAltM = getNum(tp, "damCrestAltM");
      s.tailings.damCrestWidthM = getNum(tp, "damCrestWidthM");
      s.tailings.damLengthM = getNum(tp, "damLengthM");
      s.tailings.damHeightM = getNum(tp, "damHeightM");
      s.tailings.downstreamToeAltM = getNum(tp, "downstreamToeAltM");
      s.tailings.valleySlope = getNum(tp, "valleySlope");
      s.tailings.waterLevelAltM = getNum(tp, "waterLevelAltM");
      s.tailings.volumeM3 = getNum(tp, "volumeM3");
      s.tailings.initialVolumeM3 = getNum(tp, "initialVolumeM3");
      s.tailings.releasedVolumeM3 = getNum(tp, "releasedVolumeM3");
      s.tailings.damIntegrity = getNum(tp, "damIntegrity");
      s.tailings.hydraulicHeadM = getNum(tp, "hydraulicHeadM");
      if (!parseDamBreachStateCode(getStr(tp, "breachState"),
                                   s.tailings.breachState))
        throw std::invalid_argument("Unknown tailings breachState");
      s.tailings.breachWidthM = getNum(tp, "breachWidthM");
      s.tailings.breachDepthM = getNum(tp, "breachDepthM");
      s.tailings.breachProgress = getNum(tp, "breachProgress");
      s.tailings.floodElapsedSec = getNum(tp, "floodElapsedSec");
      if (s.tailings.damIntegrity < 0.0 || s.tailings.damIntegrity > 1.0 ||
          s.tailings.breachProgress < 0.0 || s.tailings.breachProgress > 1.0)
        throw std::invalid_argument("Out-of-range tailings parameters");
    }
    if (json_object *op = nullptr;
        json_object_object_get_ex(o, "outpost", &op) && op) {
      if (!json_object_is_type(op, json_type_object))
        throw std::invalid_argument("outpost must be an object");
      s.outpost.hosted = getBool(op, "hosted");
      s.outpost.outpostId = getStr(op, "outpostId");
      s.outpost.outpostManifestRef = getStr(op, "outpostManifestRef");
      s.outpost.offsetEastM = getNum(op, "offsetEastM");
      s.outpost.offsetNorthM = getNum(op, "offsetNorthM");
      s.outpost.padHalfLengthM = getNum(op, "padHalfLengthM");
      s.outpost.padHalfWidthM = getNum(op, "padHalfWidthM");
    }
    if (json_object *wx = nullptr;
        json_object_object_get_ex(o, "weathering", &wx) && wx) {
      if (!json_object_is_type(wx, json_type_object))
        throw std::invalid_argument("weathering must be an object");
      s.weatheringAge = getNum(wx, "weatheringAge");
      s.weatheringElapsedDays = getNum(wx, "weatheringElapsedDays");
      s.benchDustAccum = getNum(wx, "benchDustAccum");
      s.runoffStreakIntensity = getNum(wx, "runoffStreakIntensity");
      s.perimeterRegrowth = getNum(wx, "perimeterRegrowth");
      if (s.weatheringAge < 0.0 || s.weatheringAge > 1.0)
        throw std::invalid_argument("Out-of-range weatheringAge");
    }

    if (s.pitRadiusM <= 5.0 || s.benchHeightM <= 0.5 || s.plannedBenches < 1 ||
        s.excavatedBenches < 0 || s.excavatedBenches > s.plannedBenches ||
        s.benchProgress < 0.0 || s.benchProgress > 1.0)
      throw std::invalid_argument("Out-of-range strip mine parameters");
    m.sites.push_back(std::move(s));
  }
  return m;
}

inline void saveManifest(const std::filesystem::path &path,
                         const StripMineManifest &manifest) {
  std::string data = encodeManifestJson(manifest);
  auto tick = std::chrono::steady_clock::now().time_since_epoch().count();
  std::filesystem::path tmp = path;
  tmp += ".tmp." + std::to_string(tick);
  std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
  if (!out)
    throw std::runtime_error("Cannot open strip mine manifest for writing: " +
                             path.string());
  out << data;
  out.close();
  if (!out) {
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    throw std::runtime_error("Failed writing strip mine manifest: " + path.string());
  }
  std::filesystem::rename(tmp, path);
}

inline StripMineManifest loadManifest(const std::filesystem::path &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("Cannot open strip mine manifest: " + path.string());
  std::string text((std::istreambuf_iterator<char>(in)), {});
  return decodeManifestJson(text);
}

} // namespace planet::strip_mining
