#pragma once
#include "planet_tides.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <json-c/json.h>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace planet::orbital_ops {

inline constexpr double kNewtonG = 6.67430e-11;
inline constexpr int kManifestSchemaVersion = 1;

inline double vecLen(Axis a) { return std::sqrt(inner(a, a)); }

inline Axis tangentEast(Axis up) {
  Axis ref = std::abs(up.z) < 0.9 ? Axis{0., 0., 1.} : Axis{1., 0., 0.};
  return normalized(wedge(ref, up));
}

// Compute planet mass in metric tonnes consistent with planet_tides_orbit.hpp
// (where surfaceGravity = G * M_planet / R^2).
inline double planetMassTonnes() {
  double massKg = world.seed.surfaceGravity * double(radius) * double(radius) / kNewtonG;
  return massKg * 1e-3;
}

inline double moonMassTonnes(const tides::MoonSpec &spec) {
  return planetMassTonnes() * spec.massRatio;
}

// Terraced excavation pit/basin scar on an airless/waterless orbital body
// (metallic asteroid or tidal moon).
struct ExcavationScar {
  std::string scarId;
  // Unit direction on the body sphere in body-local (face, east, north) frame.
  // For moons, +x ("face") points directly toward the planet.
  Axis localDir{1., 0., 0.};
  double angularRadiusRad = 0.0;
  double metricRadiusM = 0.0;
  double depthM = 0.0;
  int benches = 5;
  double volumeM3 = 0.0;
  double tonnesMined = 0.0;
  double albedoDrop = 0.45;      // 0..1 darkening of exposed ore floor
  double beaconIntensity = 0.85; // 0..1 orbital rig/transponder glint
};

// Low-resolution terraced-bench voxel/crater excavation evaluation for
// airless orbital bodies (no water solver).
struct TerracedPitEval {
  double depthM = 0.0;     // downward depression in metres (>= 0)
  double rimLiftM = 0.0;   // subtle spoil/ejecta lip outside pit rim (>= 0)
  double floorMask = 0.0;  // 0 outside, 1 inside excavated pit floor/walls
  double benchEdge = 0.0;  // 0..1 highlight near stepped bench risers
};

inline TerracedPitEval evaluateTerracedPit(Axis sampleLocalDir,
                                           const ExcavationScar &scar) {
  TerracedPitEval out{};
  if (scar.angularRadiusRad <= 1e-9 || scar.depthM <= 0.0)
    return out;
  Axis centre = normalized(scar.localDir);
  double cosA = std::clamp(inner(normalized(sampleLocalDir), centre), -1.0, 1.0);
  double arc = std::acos(cosA);
  double u = arc / scar.angularRadiusRad;
  if (u > 1.55)
    return out;
  if (u <= 1.0) {
    // Stepped concentric industrial mining benches from rim (u=1) to floor (u=0).
    int nBenches = std::max(2, scar.benches);
    double floorRadius = 0.24;
    double stepProfile = 0.0;
    if (u <= floorRadius) {
      stepProfile = 1.0;
    } else {
      double wallT = (1.0 - u) / (1.0 - floorRadius); // 0 at rim, 1 at floor edge
      double scaled = wallT * double(nBenches);
      double idx = std::floor(scaled);
      double frac = scaled - idx;
      // Crisp bench riser with flat haul terrace.
      double smoothStep = std::clamp(frac * 3.8, 0.0, 1.0);
      smoothStep = smoothStep * smoothStep * (3.0 - 2.0 * smoothStep);
      stepProfile = std::clamp((idx + smoothStep) / double(nBenches), 0.0, 1.0);
      double riserBand = 1.0 - std::min(1.0, std::abs(frac - 0.14) / 0.14);
      out.benchEdge = riserBand * riserBand;
    }
    out.depthM = scar.depthM * stepProfile;
    out.floorMask = std::clamp(1.0 - std::max(0.0, (u - 0.92) / 0.08), 0.0, 1.0);
  } else {
    // Subtle raised spoil/regolith apron around the outer rim (u in [1.0, 1.55]).
    double t = (u - 1.0) / 0.55;
    double bell = std::sin(pi * std::clamp(1.0 - t, 0.0, 1.0));
    out.rimLiftM = scar.depthM * 0.08 * bell * bell;
  }
  return out;
}

// Stratified low-resolution voxel lattice integrator for an airless body pit.
// Computes real removed rock volume from the terraced pit SDF without any water solver.
inline double integrateTerracedPitVolumeM3(double bodyRadiusM,
                                           const ExcavationScar &scar,
                                           int radialSamples = 24,
                                           int depthSamples = 16) {
  if (bodyRadiusM <= 0.0 || scar.angularRadiusRad <= 0.0 || scar.depthM <= 0.0)
    return 0.0;
  // Integrate axisymmetric terraced pit volume over spherical cap cells:
  // dV = 2 * pi * r^2 * sin(theta) * dtheta * dr.
  // Evaluated via discrete voxel rings & vertical layers.
  double maxTheta = std::min(pi * 0.48, scar.angularRadiusRad);
  double dTheta = maxTheta / double(radialSamples);
  double maxDepth = std::min(scar.depthM, bodyRadiusM * 0.85);
  double dDepth = maxDepth / double(depthSamples);
  Axis centre = normalized(scar.localDir);
  Axis east = tangentEast(centre);
  double volume = 0.0;
  for (int i = 0; i < radialSamples; ++i) {
    double theta = (double(i) + 0.5) * dTheta;
    Axis dir = normalized(centre * std::cos(theta) + east * std::sin(theta));
    TerracedPitEval pit = evaluateTerracedPit(dir, scar);
    double ringAreaUnit = 2.0 * pi * std::sin(theta) * dTheta;
    for (int k = 0; k < depthSamples; ++k) {
      double z = (double(k) + 0.5) * dDepth;
      if (z <= pit.depthM) {
        double r = std::max(0.0, bodyRadiusM - z);
        volume += ringAreaUnit * r * r * dDepth;
      }
    }
  }
  return volume;
}

struct AsteroidMiningOp {
  std::string name = "Ferro-9";
  double radiusM = 115.0;
  double orbitAltitudeM = 220000.0; // 220 km low-medium orbit above planet limb
  double inclinationRad = 0.28;
  double ascendingNodeRad = 0.65;
  double orbitalPhaseRad = 0.42;
  double orbitalRateRadS = 0.00055;
  double bulkDensityTPerM3 = 5.4; // M-type iron-nickel asteroid
  double oreGrade = 0.68;
  double initialMassTonnes = 0.0;
  double volumeM3 = 0.0;
  double tonnesMined = 0.0;
  double metallicOreTonnes = 0.0;
  double tetherLengthM = 185.0;
  double stationPowerMW = 42.0;
  std::vector<ExcavationScar> scars;

  AsteroidMiningOp() {
    initialMassTonnes =
        (4.0 / 3.0) * pi * radiusM * radiusM * radiusM * bulkDensityTPerM3;
  }

  ExcavationScar &excavateTerracedPit(const std::string &scarId, Axis localDir,
                                      double angularRadiusRad, double depthM,
                                      int benches = 5, double albedoDrop = 0.42,
                                      double beaconIntensity = 0.9) {
    ExcavationScar scar;
    scar.scarId = scarId;
    scar.localDir = normalized(localDir);
    scar.angularRadiusRad = std::clamp(angularRadiusRad, 0.01, 1.15);
    scar.metricRadiusM = radiusM * scar.angularRadiusRad;
    scar.depthM = std::clamp(depthM, 0.5, radiusM * 0.72);
    scar.benches = std::max(2, benches);
    scar.albedoDrop = std::clamp(albedoDrop, 0.0, 0.95);
    scar.beaconIntensity = std::clamp(beaconIntensity, 0.0, 1.0);
    scar.volumeM3 = integrateTerracedPitVolumeM3(radiusM, scar);
    scar.tonnesMined = scar.volumeM3 * bulkDensityTPerM3;
    scars.push_back(scar);
    recomputeTotals();
    return scars.back();
  }

  void recomputeTotals() {
    volumeM3 = 0.0;
    tonnesMined = 0.0;
    for (const auto &s : scars) {
      volumeM3 += s.volumeM3;
      tonnesMined += s.tonnesMined;
    }
    metallicOreTonnes = tonnesMined * oreGrade;
  }

  double massFractionRemoved() const {
    return std::clamp(tonnesMined / std::max(1.0, initialMassTonnes), 0.0, 0.99);
  }

  // World-space position in planet-centred metres.
  Axis worldPosition(double timeS) const {
    double r = double(radius) + orbitAltitudeM;
    double a = orbitalPhaseRad + orbitalRateRadS * timeS;
    double x0 = r * std::cos(a);
    double y0 = r * std::sin(a) * std::cos(inclinationRad);
    double z0 = r * std::sin(a) * std::sin(inclinationRad);
    double cO = std::cos(ascendingNodeRad), sO = std::sin(ascendingNodeRad);
    return {cO * x0 - sO * y0, sO * x0 + cO * y0, z0};
  }

  double sampleSurfaceOffsetM(Axis localDir) const {
    double offset = 0.0;
    for (const auto &s : scars) {
      auto eval = evaluateTerracedPit(localDir, s);
      offset += eval.rimLiftM - eval.depthM;
    }
    return offset;
  }
};

struct SkyScarProjection {
  int moonIndex = -1;
  bool visibleFromPlanet = false;
  std::array<float, 4> scarDirRadius{0, 0, 0, 0}; // xyz = moon-local (face, east, north), w = angular radius rad
  std::array<float, 4> scarMeta{0, 0, 0, 0};      // x = depthRatio, y = albedoDarken, z = beaconIntensity, w = benches
};

struct MoonMiningOp {
  int moonIndex = 0;
  std::string moonName = "Wane";
  double moonRadiusM = 110000.0;
  double bulkDensityTPerM3 = 3.34;
  double oreGrade = 0.42;
  double initialMassTonnes = 0.0;
  double volumeM3 = 0.0;
  double tonnesMined = 0.0;
  double metallicOreTonnes = 0.0;
  std::vector<ExcavationScar> scars;

  void bindToMoon(const tides::MoonSystem &system, int index) {
    if (index < 0 || size_t(index) >= system.moons.size())
      throw std::out_of_range("MoonMiningOp: invalid moon index");
    moonIndex = index;
    const auto &m = system.moons[size_t(index)];
    moonName = m.name;
    moonRadiusM = m.radiusM;
    initialMassTonnes = moonMassTonnes(m);
    double moonVolM3 = (4.0 / 3.0) * pi * moonRadiusM * moonRadiusM * moonRadiusM;
    bulkDensityTPerM3 = initialMassTonnes / std::max(1.0, moonVolM3);
  }

  ExcavationScar &excavateTerracedPit(const std::string &scarId, Axis localDir,
                                      double angularRadiusRad, double depthM,
                                      int benches = 6, double albedoDrop = 0.56,
                                      double beaconIntensity = 0.95) {
    ExcavationScar scar;
    scar.scarId = scarId;
    scar.localDir = normalized(localDir);
    scar.angularRadiusRad = std::clamp(angularRadiusRad, 0.005, 0.65);
    scar.metricRadiusM = moonRadiusM * scar.angularRadiusRad;
    scar.depthM = std::clamp(depthM, 10.0, moonRadiusM * 0.45);
    scar.benches = std::max(2, benches);
    scar.albedoDrop = std::clamp(albedoDrop, 0.0, 0.95);
    scar.beaconIntensity = std::clamp(beaconIntensity, 0.0, 1.0);
    scar.volumeM3 = integrateTerracedPitVolumeM3(moonRadiusM, scar);
    scar.tonnesMined = scar.volumeM3 * bulkDensityTPerM3;
    scars.push_back(scar);
    recomputeTotals();
    return scars.back();
  }

  // Record additional deep bulk lunar crust/mantle extraction (for testing or
  // multi-decade macro-scale tidal mass impact scenarios).
  void recordBulkExtractionTonnes(double extraTonnes) {
    if (extraTonnes <= 0.0)
      return;
    double extraVol = extraTonnes / std::max(1e-6, bulkDensityTPerM3);
    if (!scars.empty()) {
      scars.front().tonnesMined += extraTonnes;
      scars.front().volumeM3 += extraVol;
    } else {
      ExcavationScar s;
      s.scarId = "lunar-bulk-basin";
      s.localDir = normalized({0.88, 0.34, 0.32});
      s.angularRadiusRad = 0.22;
      s.metricRadiusM = moonRadiusM * s.angularRadiusRad;
      s.depthM = 4200.0;
      s.benches = 6;
      s.volumeM3 = extraVol;
      s.tonnesMined = extraTonnes;
      scars.push_back(s);
    }
    recomputeTotals();
  }

  void recomputeTotals() {
    volumeM3 = 0.0;
    tonnesMined = 0.0;
    for (const auto &s : scars) {
      volumeM3 += s.volumeM3;
      tonnesMined += s.tonnesMined;
    }
    metallicOreTonnes = tonnesMined * oreGrade;
  }

  double massFractionRemoved() const {
    return std::clamp(tonnesMined / std::max(1.0, initialMassTonnes), 0.0, 0.99);
  }

  // Compute GPU sky-shader projection parameters for the primary mined lunar basin.
  SkyScarProjection skyScarProjection() const {
    SkyScarProjection proj;
    proj.moonIndex = moonIndex;
    if (scars.empty() || moonRadiusM <= 0.0)
      return proj;
    // Pick the largest planet-facing scar (or largest scar overall).
    const ExcavationScar *best = &scars.front();
    double bestScore = -1.0;
    for (const auto &s : scars) {
      double facing = std::max(0.0, s.localDir.x);
      double score = s.angularRadiusRad * (0.25 + facing);
      if (score > bestScore) {
        bestScore = score;
        best = &s;
      }
    }
    Axis dir = normalized(best->localDir);
    proj.visibleFromPlanet = dir.x > 0.12 && best->angularRadiusRad > 0.005;
    double depthRatio = std::clamp(best->depthM / moonRadiusM, 0.002, 0.35);
    proj.scarDirRadius = {float(dir.x), float(dir.y), float(dir.z),
                          float(best->angularRadiusRad)};
    proj.scarMeta = {float(depthRatio), float(best->albedoDrop),
                     float(best->beaconIntensity), float(best->benches)};
    return proj;
  }
};

// Deliberate lunar-mass tidal impact ledger.
// Canonical tides remain completely unchanged unless optInTidalCoupling is
// explicitly enabled AND extracted lunar mass crosses significantMassThreshold.
struct TidalDecisionRecord {
  double timeS = 0.0;
  std::string moonName;
  double massFractionRemoved = 0.0;
  double rawTidalAmplitudeScale = 1.0;
  double appliedTidalAmplitudeScale = 1.0;
  bool optIn = false;
  bool applied = false;
  std::string thresholdTier;
  std::string reason;
};

struct TidalImpactLedger {
  bool optInTidalCoupling = false;
  // Clear physical mass-removal thresholds:
  // < 0.01%: negligible; >= 0.01%: significant; >= 0.1%: noticeable; >= 1%: major.
  double significantMassThreshold = 1e-4;
  double noticeableMassThreshold = 1e-3;
  double majorMassThreshold = 1e-2;
  std::vector<TidalDecisionRecord> decisions;

  static double rawTidalAmplitudeScale(double massFractionRemoved) {
    return 1.0 - std::clamp(massFractionRemoved, 0.0, 0.99);
  }

  std::string classifyThreshold(double massFractionRemoved) const {
    if (massFractionRemoved >= majorMassThreshold)
      return "major";
    if (massFractionRemoved >= noticeableMassThreshold)
      return "noticeable";
    if (massFractionRemoved >= significantMassThreshold)
      return "significant";
    return "sub-threshold";
  }

  double appliedTidalAmplitudeScale(double massFractionRemoved) const {
    if (!optInTidalCoupling || massFractionRemoved < significantMassThreshold)
      return 1.0;
    return rawTidalAmplitudeScale(massFractionRemoved);
  }

  TidalDecisionRecord evaluateAndLog(double timeS, const MoonMiningOp &op) {
    double frac = op.massFractionRemoved();
    double rawScale = rawTidalAmplitudeScale(frac);
    double appliedScale = appliedTidalAmplitudeScale(frac);
    std::string tier = classifyThreshold(frac);
    bool willApply = optInTidalCoupling && frac >= significantMassThreshold;
    std::string reason;
    if (!optInTidalCoupling) {
      reason = "Canonical tides preserved: deliberate tidal coupling opt-in is disabled";
    } else if (frac < significantMassThreshold) {
      reason = "Canonical tides preserved: lunar mass extraction below significant threshold";
    } else {
      reason = "Deliberate tidal coupling applied (" + tier + " lunar mass extraction)";
    }
    TidalDecisionRecord rec{timeS,   op.moonName, frac, rawScale, appliedScale,
                            optInTidalCoupling,   willApply, tier, reason};
    decisions.push_back(rec);
    return rec;
  }

  // Apply the logged tidal decision to a MoonSystem copy.
  // Leaves MoonSystem untouched unless opt-in and threshold both pass.
  TidalDecisionRecord applyToMoonSystem(tides::MoonSystem &system,
                                        const MoonMiningOp &op, double timeS) {
    TidalDecisionRecord rec = evaluateAndLog(timeS, op);
    if (rec.applied && op.moonIndex >= 0 &&
        size_t(op.moonIndex) < system.moons.size()) {
      system.moons[size_t(op.moonIndex)].massRatio *= rec.appliedTidalAmplitudeScale;
    }
    return rec;
  }
};

struct LandedOrePod {
  std::string podId;
  std::string sourceBody;
  double oreTonnes = 0.0;
  double oreGrade = 0.5;
  double offsetEastM = 0.0;
  double offsetNorthM = 0.0;
  double yawRad = 0.0;
  double landedTimeS = 0.0;
};

struct SurfaceDeliverySite {
  std::string siteId = "mass-driver-pad-01";
  Axis direction{0., 1., 0.}; // unit spherical coordinate on planet
  double elevationM = 0.0;
  double padRadiusM = 24.0;
  double deliveredTonnes = 0.0;
  double metallicOreTonnes = 0.0;
  double slagTonnes = 0.0;
  int landedPodCount = 0;
  std::vector<LandedOrePod> landedPods;

  Axis worldCentre() const {
    return normalized(direction) * (double(radius) + elevationM);
  }

  Axis worldPoint(double eastM, double northM, double upM = 0.0) const {
    Axis up = normalized(direction);
    Axis east = tangentEast(up);
    Axis north = wedge(up, east);
    return up * (double(radius) + elevationM + upM) + east * eastM + north * northM;
  }

  // Assign deterministic non-overlapping berth coordinates on/around the landing pad.
  std::pair<double, double> nextBerthOffset(int index) const {
    static constexpr std::array<std::pair<double, double>, 8> kBerths = {{
        {-5.8, -3.4},
        {4.6, -5.2},
        {-2.2, 6.4},
        {8.4, 2.8},
        {-9.6, 3.6},
        {0.5, -1.8},
        {6.2, 8.2},
        {-8.0, -8.5},
    }};
    int slot = index % int(kBerths.size());
    int ring = index / int(kBerths.size());
    double scale = 1.0 + 0.35 * double(ring);
    return {kBerths[size_t(slot)].first * scale,
            kBerths[size_t(slot)].second * scale};
  }

  void receivePod(const std::string &podId, const std::string &sourceBody,
                  double oreTonnes, double oreGrade, double timeS) {
    double clampedTonnes = std::max(0.0, oreTonnes);
    double clampedGrade = std::clamp(oreGrade, 0.0, 1.0);
    deliveredTonnes += clampedTonnes;
    metallicOreTonnes += clampedTonnes * clampedGrade;
    slagTonnes += clampedTonnes * (1.0 - clampedGrade);
    auto [e, n] = nextBerthOffset(landedPodCount);
    double yaw = std::fmod(double(landedPodCount) * 1.17 + 0.35, 2.0 * pi);
    landedPods.push_back(
        {podId, sourceBody, clampedTonnes, clampedGrade, e, n, yaw, timeS});
    ++landedPodCount;
  }
};

struct OrbitalHauler {
  enum class State { Loading, TransitToStation, Unloading, Returning };
  std::string haulerId;
  std::string sourceBody;
  State state = State::Loading;
  double capacityTonnes = 420.0;
  double cargoTonnes = 0.0;
  double progress = 0.0; // 0..1 within current leg
  double legDurationS = 18.0;
  double totalHauledTonnes = 0.0;

  static const char *stateName(State s) {
    switch (s) {
    case State::Loading: return "loading";
    case State::TransitToStation: return "transit_to_station";
    case State::Unloading: return "unloading";
    case State::Returning: return "returning";
    }
    return "loading";
  }

  static State parseState(const std::string &name) {
    if (name == "transit_to_station") return State::TransitToStation;
    if (name == "unloading") return State::Unloading;
    if (name == "returning") return State::Returning;
    return State::Loading;
  }
};

struct OreDropPod {
  enum class Phase {
    OrbitalRelease,
    ReentryPlasma,
    BrakingBurn,
    Touchdown,
    Landed
  };
  std::string podId;
  std::string sourceBody;
  std::string targetSiteId;
  Phase phase = Phase::OrbitalRelease;
  double oreTonnes = 180.0;
  double oreGrade = 0.65;
  double ageS = 0.0;
  double flightDurationS = 44.0;
  double entryAltitudeM = 40000.0;
  double downrangeSpanM = 34000.0;
  double approachAzimuthRad = 0.52; // direction from which pod descends
  double berthEastM = 0.0;
  double berthNorthM = 0.0;
  Axis position{};
  Axis velocity{};
  double altitudeM = 40000.0;
  double speedMps = 0.0;
  double machNumber = 0.0;
  float heatFlux = 0.0f;        // 0..1 luminous plasma streak intensity
  float brakingThrottle = 0.0f; // 0..1 retro-braking burn plume
  float dustPuffAgeS = -1.0f;   // >= 0 once touchdown dust puff begins
  bool delivered = false;

  static const char *phaseName(Phase p) {
    switch (p) {
    case Phase::OrbitalRelease: return "orbital_release";
    case Phase::ReentryPlasma: return "reentry_plasma";
    case Phase::BrakingBurn: return "braking_burn";
    case Phase::Touchdown: return "touchdown";
    case Phase::Landed: return "landed";
    }
    return "orbital_release";
  }

  static Phase parsePhase(const std::string &name) {
    if (name == "reentry_plasma") return Phase::ReentryPlasma;
    if (name == "braking_burn") return Phase::BrakingBurn;
    if (name == "touchdown") return Phase::Touchdown;
    if (name == "landed") return Phase::Landed;
    return Phase::OrbitalRelease;
  }

  double progress() const {
    return std::clamp(ageS / std::max(1e-6, flightDurationS), 0.0, 1.0);
  }

  // Evaluate smooth curved atmospheric descent position at normalized progress u in [0, 1].
  Axis positionAt(const SurfaceDeliverySite &site, double u) const {
    u = std::clamp(u, 0.0, 1.0);
    Axis up = normalized(site.direction);
    Axis east = tangentEast(up);
    Axis north = wedge(up, east);
    Axis approachDir =
        east * std::cos(approachAzimuthRad) + north * std::sin(approachAzimuthRad);
    // Curved ballistic arc: steepens gracefully into vertical terminal braking.
    double rem = 1.0 - u;
    double altFrac = std::pow(rem, 1.72);
    double horizFrac = std::pow(rem, 1.28);
    double h = site.elevationM + entryAltitudeM * altFrac;
    double downrange = downrangeSpanM * horizFrac;
    Axis lateral = approachDir * downrange +
                   (east * berthEastM + north * berthNorthM) * (1.0 - horizFrac);
    // Project onto planet sphere curvature so high-altitude points sit cleanly above horizon.
    double arcAngle = vecLen(lateral) / double(radius);
    Axis lateralDir = arcAngle > 1e-9 ? normalized(lateral) : approachDir;
    Axis radial = normalized(up * std::cos(arcAngle) + lateralDir * std::sin(arcAngle));
    return radial * (double(radius) + h);
  }

  void evaluateKinematics(const SurfaceDeliverySite &site) {
    double u = progress();
    double du = 0.002;
    Axis p0 = positionAt(site, std::max(0.0, u - du));
    Axis p1 = positionAt(site, std::min(1.0, u + du));
    double dtSpan = (std::min(1.0, u + du) - std::max(0.0, u - du)) * flightDurationS;
    position = positionAt(site, u);
    velocity = dtSpan > 1e-6 ? (p1 - p0) * (1.0 / dtSpan) : Axis{0., 0., 0.};
    speedMps = vecLen(velocity);
    altitudeM = std::max(0.0, vecLen(position) - double(radius) - site.elevationM);
    machNumber = speedMps / 320.0;

    if (u < 0.12) {
      phase = Phase::OrbitalRelease;
      heatFlux = float(std::clamp((u - 0.06) / 0.06, 0.0, 0.15));
      brakingThrottle = 0.0f;
      dustPuffAgeS = -1.0f;
    } else if (u < 0.78) {
      phase = Phase::ReentryPlasma;
      double t = (u - 0.12) / (0.78 - 0.12);
      // Bell-shaped stagnation heating peaking in mid-reentry.
      double bell = std::sin(pi * std::clamp(t, 0.0, 1.0));
      heatFlux = float(std::clamp(0.22 + 0.78 * std::pow(bell, 0.75), 0.0, 1.0));
      brakingThrottle = 0.0f;
      dustPuffAgeS = -1.0f;
    } else if (u < 0.96) {
      phase = Phase::BrakingBurn;
      double t = (u - 0.78) / (0.96 - 0.78);
      heatFlux = float(std::max(0.0, 0.25 * (1.0 - t)));
      brakingThrottle = float(0.45 + 0.55 * std::sin(pi * std::clamp(t, 0.0, 1.0)));
      dustPuffAgeS = -1.0f;
    } else if (u < 1.0) {
      phase = Phase::Touchdown;
      double t = (u - 0.96) / 0.04;
      heatFlux = 0.0f;
      brakingThrottle = float(std::max(0.0, 0.4 * (1.0 - t)));
      dustPuffAgeS = float(t * 2.5);
    } else {
      phase = Phase::Landed;
      heatFlux = 0.0f;
      brakingThrottle = 0.0f;
      if (dustPuffAgeS < 0.0f)
        dustPuffAgeS = 0.0f;
    }
  }
};

struct OrbitalMiningOps {
  AsteroidMiningOp asteroid;
  MoonMiningOp moon;
  TidalImpactLedger tidalLedger;
  std::vector<OrbitalHauler> haulers;
  std::vector<OreDropPod> pods;
  std::vector<SurfaceDeliverySite> sites;
  double simTimeS = 0.0;
  uint32_t nextPodSeq = 1;

  SurfaceDeliverySite *findSite(const std::string &siteId) {
    for (auto &s : sites)
      if (s.siteId == siteId)
        return &s;
    return sites.empty() ? nullptr : &sites.front();
  }

  const SurfaceDeliverySite *findSite(const std::string &siteId) const {
    for (const auto &s : sites)
      if (s.siteId == siteId)
        return &s;
    return sites.empty() ? nullptr : &sites.front();
  }

  OreDropPod &dispatchDropPod(const std::string &sourceBody,
                              const std::string &targetSiteId,
                              double oreTonnes, double oreGrade,
                              double initialAgeS = 0.0,
                              double approachAzimuthRad = 0.52) {
    SurfaceDeliverySite *site = findSite(targetSiteId);
    if (!site)
      throw std::logic_error("No SurfaceDeliverySite configured");
    OreDropPod pod;
    pod.podId = "POD-" + std::to_string(nextPodSeq++);
    pod.sourceBody = sourceBody;
    pod.targetSiteId = site->siteId;
    pod.oreTonnes = oreTonnes;
    pod.oreGrade = oreGrade;
    pod.ageS = initialAgeS;
    pod.approachAzimuthRad = approachAzimuthRad;
    auto [e, n] = site->nextBerthOffset(site->landedPodCount + int(pods.size()));
    pod.berthEastM = e;
    pod.berthNorthM = n;
    pod.evaluateKinematics(*site);
    pods.push_back(pod);
    return pods.back();
  }

  void advance(double dt) {
    if (dt <= 0.0)
      return;
    simTimeS += dt;
    // Advance orbital haulers shuttling ore from asteroid/moon to mass-driver station.
    for (auto &h : haulers) {
      h.progress += dt / std::max(1.0, h.legDurationS);
      while (h.progress >= 1.0) {
        h.progress -= 1.0;
        switch (h.state) {
        case OrbitalHauler::State::Loading:
          h.cargoTonnes = h.capacityTonnes;
          h.state = OrbitalHauler::State::TransitToStation;
          break;
        case OrbitalHauler::State::TransitToStation:
          h.state = OrbitalHauler::State::Unloading;
          break;
        case OrbitalHauler::State::Unloading:
          h.totalHauledTonnes += h.cargoTonnes;
          if (!sites.empty()) {
            double grade = (h.sourceBody == moon.moonName) ? moon.oreGrade
                                                           : asteroid.oreGrade;
            dispatchDropPod(h.sourceBody, sites.front().siteId, h.cargoTonnes,
                            grade, 0.0, 0.45 + 0.15 * double(nextPodSeq % 3));
          }
          h.cargoTonnes = 0.0;
          h.state = OrbitalHauler::State::Returning;
          break;
        case OrbitalHauler::State::Returning:
          h.state = OrbitalHauler::State::Loading;
          break;
        }
      }
    }
    // Advance drop pods along atmospheric re-entry, braking burn, touchdown & delivery.
    for (auto &pod : pods) {
      SurfaceDeliverySite *site = findSite(pod.targetSiteId);
      if (!site)
        continue;
      if (pod.phase == OreDropPod::Phase::Landed) {
        if (pod.dustPuffAgeS >= 0.0f && pod.dustPuffAgeS < 8.0f)
          pod.dustPuffAgeS += float(dt);
        continue;
      }
      pod.ageS += dt;
      pod.evaluateKinematics(*site);
      if (pod.phase == OreDropPod::Phase::Landed && !pod.delivered) {
        pod.delivered = true;
        pod.dustPuffAgeS = 0.0f;
        site->receivePod(pod.podId, pod.sourceBody, pod.oreTonnes, pod.oreGrade,
                         simTimeS);
      }
    }
  }

  // Pack GPU sky uniforms for moon mining scars (4 moon slots matching TideBlock).
  void packMoonSkyUniforms(std::array<std::array<float, 4>, 4> &scarOut,
                           std::array<std::array<float, 4>, 4> &metaOut) const {
    scarOut = {};
    metaOut = {};
    SkyScarProjection proj = moon.skyScarProjection();
    if (proj.moonIndex >= 0 && proj.moonIndex < 4 && proj.visibleFromPlanet) {
      scarOut[size_t(proj.moonIndex)] = proj.scarDirRadius;
      metaOut[size_t(proj.moonIndex)] = proj.scarMeta;
    }
  }

  // Standard Stage 2 scenario with active asteroid & lunar mining + drop-pod delivery.
  static OrbitalMiningOps makeStandardDemo(const tides::MoonSystem &moons,
                                           Axis landingDir,
                                           double landingElevM) {
    OrbitalMiningOps ops;
    ops.simTimeS = 3600.0;

    // 1) Near-orbit metallic asteroid "Ferro-9" with stepped terraced excavation basin.
    ops.asteroid = AsteroidMiningOp{};
    ops.asteroid.name = "Ferro-9";
    ops.asteroid.radiusM = 118.0;
    ops.asteroid.orbitAltitudeM = 215000.0;
    ops.asteroid.bulkDensityTPerM3 = 5.45;
    ops.asteroid.oreGrade = 0.72;
    ops.asteroid.initialMassTonnes =
        (4.0 / 3.0) * pi * std::pow(ops.asteroid.radiusM, 3) *
        ops.asteroid.bulkDensityTPerM3;
    ops.asteroid.excavateTerracedPit("ferro9-primary-pit",
                                     normalized({0.84, 0.36, 0.41}), 0.56, 36.0,
                                     6, 0.46, 0.92);
    ops.asteroid.excavateTerracedPit("ferro9-bench-cut",
                                     normalized({0.42, 0.82, -0.39}), 0.32, 18.0,
                                     4, 0.38, 0.75);

    // 2) Major tidal moon ("Wane", index 0) with visible sky excavation basin + beacon.
    if (!moons.moons.empty()) {
      ops.moon.bindToMoon(moons, 0);
      ops.moon.oreGrade = 0.44;
      // Place terraced excavation basin cleanly on the planet-facing sunlit hemisphere.
      ops.moon.excavateTerracedPit("wane-mare-basin-01",
                                   normalized({0.91, 0.27, 0.31}), 0.24, 6200.0,
                                   6, 0.62, 0.96);
    }

    // 3) Deliberate tidal impact ledger (opt-in OFF by default to keep canonical tides).
    ops.tidalLedger.optInTidalCoupling = false;
    ops.tidalLedger.evaluateAndLog(ops.simTimeS, ops.moon);

    // 4) Surface mass-driver landing site with landed ore pods & accumulated stockpile.
    SurfaceDeliverySite pad;
    pad.siteId = "brackwater-mass-driver-01";
    pad.direction = normalized(landingDir);
    pad.elevationM = landingElevM;
    pad.padRadiusM = 24.0;
    pad.receivePod("POD-101", "Ferro-9", 210.0, 0.72, 3120.0);
    pad.receivePod("POD-102", "Wane", 265.0, 0.44, 3290.0);
    pad.receivePod("POD-103", "Ferro-9", 195.0, 0.71, 3440.0);
    pad.receivePod("POD-104", "Ferro-9", 225.0, 0.74, 3560.0);
    ops.sites.push_back(pad);
    ops.nextPodSeq = 105;

    // 5) Orbital haulers shuttling ore from asteroid & moon to dispatch station.
    ops.haulers.push_back({"HAULER-F9-A", "Ferro-9",
                           OrbitalHauler::State::TransitToStation, 420.0, 420.0,
                           0.62, 22.0, 3840.0});
    ops.haulers.push_back({"HAULER-WANE-B", "Wane",
                           OrbitalHauler::State::Loading, 560.0, 290.0, 0.48,
                           34.0, 6120.0});

    // 6) Active descending ore drop pods (mid-reentry plasma + braking burn + fresh touchdown).
    auto &reentryPod =
        ops.dispatchDropPod("Ferro-9", pad.siteId, 215.0, 0.72, 21.5, 0.56);
    reentryPod.flightDurationS = 44.0;
    reentryPod.evaluateKinematics(ops.sites.front());

    auto &brakingPod =
        ops.dispatchDropPod("Wane", pad.siteId, 240.0, 0.46, 38.2, 0.42);
    brakingPod.flightDurationS = 44.0;
    brakingPod.evaluateKinematics(ops.sites.front());

    return ops;
  }
};

// --- JSON manifest serialization (`orbital_mining_manifest`) ---
namespace manifest_io {
using JsonPtr = std::unique_ptr<json_object, decltype(&json_object_put)>;

inline json_object *decimal(double value) {
  char buf[64];
  auto res = std::to_chars(buf, buf + sizeof(buf) - 1, value);
  *res.ptr = '\0';
  return json_object_new_double_s(value, buf);
}

inline void addObj(json_object *parent, const char *key, json_object *val) {
  json_object_object_add(parent, key, val);
}
inline void addNum(json_object *parent, const char *key, double val) {
  addObj(parent, key, decimal(val));
}
inline void addInt(json_object *parent, const char *key, int64_t val) {
  addObj(parent, key, json_object_new_int64(val));
}
inline void addBool(json_object *parent, const char *key, bool val) {
  addObj(parent, key, json_object_new_boolean(val ? 1 : 0));
}
inline void addStr(json_object *parent, const char *key, const std::string &val) {
  addObj(parent, key, json_object_new_string(val.c_str()));
}
inline json_object *encodeAxis(Axis a) {
  auto arr = json_object_new_array();
  json_object_array_add(arr, decimal(a.x));
  json_object_array_add(arr, decimal(a.y));
  json_object_array_add(arr, decimal(a.z));
  return arr;
}

inline json_object *encodeScar(const ExcavationScar &s) {
  auto o = json_object_new_object();
  addStr(o, "scarId", s.scarId);
  addObj(o, "localDir", encodeAxis(s.localDir));
  addNum(o, "angularRadiusRad", s.angularRadiusRad);
  addNum(o, "metricRadiusM", s.metricRadiusM);
  addNum(o, "depthM", s.depthM);
  addInt(o, "benches", s.benches);
  addNum(o, "volumeM3", s.volumeM3);
  addNum(o, "tonnesMined", s.tonnesMined);
  addNum(o, "albedoDrop", s.albedoDrop);
  addNum(o, "beaconIntensity", s.beaconIntensity);
  return o;
}

inline json_object *getReq(json_object *obj, const char *key) {
  json_object *val = nullptr;
  if (!json_object_object_get_ex(obj, key, &val) || !val)
    throw std::invalid_argument(std::string("orbital_mining_manifest: missing ") + key);
  return val;
}
inline double getNum(json_object *obj, const char *key) {
  auto *v = getReq(obj, key);
  if (!json_object_is_type(v, json_type_double) &&
      !json_object_is_type(v, json_type_int))
    throw std::invalid_argument(std::string("orbital_mining_manifest: expected number ") + key);
  double n = json_object_get_double(v);
  if (!std::isfinite(n))
    throw std::invalid_argument(std::string("orbital_mining_manifest: non-finite ") + key);
  return n;
}
inline int64_t getInt(json_object *obj, const char *key) {
  auto *v = getReq(obj, key);
  if (!json_object_is_type(v, json_type_int))
    throw std::invalid_argument(std::string("orbital_mining_manifest: expected int ") + key);
  return json_object_get_int64(v);
}
inline bool getBool(json_object *obj, const char *key) {
  auto *v = getReq(obj, key);
  if (!json_object_is_type(v, json_type_boolean))
    throw std::invalid_argument(std::string("orbital_mining_manifest: expected bool ") + key);
  return json_object_get_boolean(v) != 0;
}
inline std::string getStr(json_object *obj, const char *key) {
  auto *v = getReq(obj, key);
  if (!json_object_is_type(v, json_type_string))
    throw std::invalid_argument(std::string("orbital_mining_manifest: expected string ") + key);
  return json_object_get_string(v);
}
inline Axis getAxis(json_object *obj, const char *key) {
  auto *arr = getReq(obj, key);
  if (!json_object_is_type(arr, json_type_array) ||
      json_object_array_length(arr) != 3)
    throw std::invalid_argument(std::string("orbital_mining_manifest: expected vec3 ") + key);
  Axis out{};
  for (size_t i = 0; i < 3; ++i) {
    auto *e = json_object_array_get_idx(arr, i);
    if (!json_object_is_type(e, json_type_double) &&
        !json_object_is_type(e, json_type_int))
      throw std::invalid_argument("orbital_mining_manifest: non-numeric vec3 element");
    double v = json_object_get_double(e);
    if (i == 0) out.x = v;
    else if (i == 1) out.y = v;
    else out.z = v;
  }
  return out;
}

inline ExcavationScar decodeScar(json_object *o) {
  ExcavationScar s;
  s.scarId = getStr(o, "scarId");
  s.localDir = getAxis(o, "localDir");
  s.angularRadiusRad = getNum(o, "angularRadiusRad");
  s.metricRadiusM = getNum(o, "metricRadiusM");
  s.depthM = getNum(o, "depthM");
  s.benches = int(getInt(o, "benches"));
  s.volumeM3 = getNum(o, "volumeM3");
  s.tonnesMined = getNum(o, "tonnesMined");
  s.albedoDrop = getNum(o, "albedoDrop");
  s.beaconIntensity = getNum(o, "beaconIntensity");
  return s;
}

inline std::string toJsonString(const OrbitalMiningOps &ops) {
  JsonPtr root(json_object_new_object(), json_object_put);
  auto m = json_object_new_object();
  addObj(root.get(), "orbital_mining_manifest", m);
  addInt(m, "schemaVersion", kManifestSchemaVersion);
  addNum(m, "simTimeS", ops.simTimeS);
  addInt(m, "nextPodSeq", ops.nextPodSeq);

  // Asteroid op
  auto ast = json_object_new_object();
  addObj(m, "asteroidOp", ast);
  addStr(ast, "name", ops.asteroid.name);
  addNum(ast, "radiusM", ops.asteroid.radiusM);
  addNum(ast, "orbitAltitudeM", ops.asteroid.orbitAltitudeM);
  addNum(ast, "inclinationRad", ops.asteroid.inclinationRad);
  addNum(ast, "ascendingNodeRad", ops.asteroid.ascendingNodeRad);
  addNum(ast, "orbitalPhaseRad", ops.asteroid.orbitalPhaseRad);
  addNum(ast, "orbitalRateRadS", ops.asteroid.orbitalRateRadS);
  addNum(ast, "bulkDensityTPerM3", ops.asteroid.bulkDensityTPerM3);
  addNum(ast, "oreGrade", ops.asteroid.oreGrade);
  addNum(ast, "initialMassTonnes", ops.asteroid.initialMassTonnes);
  addNum(ast, "volumeM3", ops.asteroid.volumeM3);
  addNum(ast, "tonnesMined", ops.asteroid.tonnesMined);
  addNum(ast, "metallicOreTonnes", ops.asteroid.metallicOreTonnes);
  addNum(ast, "tetherLengthM", ops.asteroid.tetherLengthM);
  addNum(ast, "stationPowerMW", ops.asteroid.stationPowerMW);
  auto astScars = json_object_new_array();
  for (const auto &s : ops.asteroid.scars)
    json_object_array_add(astScars, encodeScar(s));
  addObj(ast, "scars", astScars);

  // Moon op
  auto moon = json_object_new_object();
  addObj(m, "moonOp", moon);
  addInt(moon, "moonIndex", ops.moon.moonIndex);
  addStr(moon, "moonName", ops.moon.moonName);
  addNum(moon, "moonRadiusM", ops.moon.moonRadiusM);
  addNum(moon, "bulkDensityTPerM3", ops.moon.bulkDensityTPerM3);
  addNum(moon, "oreGrade", ops.moon.oreGrade);
  addNum(moon, "initialMassTonnes", ops.moon.initialMassTonnes);
  addNum(moon, "volumeM3", ops.moon.volumeM3);
  addNum(moon, "tonnesMined", ops.moon.tonnesMined);
  addNum(moon, "metallicOreTonnes", ops.moon.metallicOreTonnes);
  addNum(moon, "massFractionRemoved", ops.moon.massFractionRemoved());
  auto moonScars = json_object_new_array();
  for (const auto &s : ops.moon.scars)
    json_object_array_add(moonScars, encodeScar(s));
  addObj(moon, "scars", moonScars);

  // Tidal impact ledger
  auto tidal = json_object_new_object();
  addObj(m, "tidalImpactLedger", tidal);
  addBool(tidal, "optInTidalCoupling", ops.tidalLedger.optInTidalCoupling);
  addNum(tidal, "significantMassThreshold", ops.tidalLedger.significantMassThreshold);
  addNum(tidal, "noticeableMassThreshold", ops.tidalLedger.noticeableMassThreshold);
  addNum(tidal, "majorMassThreshold", ops.tidalLedger.majorMassThreshold);
  addNum(tidal, "rawTidalAmplitudeScale",
         TidalImpactLedger::rawTidalAmplitudeScale(ops.moon.massFractionRemoved()));
  addNum(tidal, "appliedTidalAmplitudeScale",
         ops.tidalLedger.appliedTidalAmplitudeScale(ops.moon.massFractionRemoved()));
  auto decs = json_object_new_array();
  for (const auto &d : ops.tidalLedger.decisions) {
    auto o = json_object_new_object();
    addNum(o, "timeS", d.timeS);
    addStr(o, "moonName", d.moonName);
    addNum(o, "massFractionRemoved", d.massFractionRemoved);
    addNum(o, "rawTidalAmplitudeScale", d.rawTidalAmplitudeScale);
    addNum(o, "appliedTidalAmplitudeScale", d.appliedTidalAmplitudeScale);
    addBool(o, "optIn", d.optIn);
    addBool(o, "applied", d.applied);
    addStr(o, "thresholdTier", d.thresholdTier);
    addStr(o, "reason", d.reason);
    json_object_array_add(decs, o);
  }
  addObj(tidal, "decisions", decs);

  // Haulers
  auto haulers = json_object_new_array();
  for (const auto &h : ops.haulers) {
    auto o = json_object_new_object();
    addStr(o, "haulerId", h.haulerId);
    addStr(o, "sourceBody", h.sourceBody);
    addStr(o, "state", OrbitalHauler::stateName(h.state));
    addNum(o, "capacityTonnes", h.capacityTonnes);
    addNum(o, "cargoTonnes", h.cargoTonnes);
    addNum(o, "progress", h.progress);
    addNum(o, "legDurationS", h.legDurationS);
    addNum(o, "totalHauledTonnes", h.totalHauledTonnes);
    json_object_array_add(haulers, o);
  }
  addObj(m, "haulers", haulers);

  // Active drop pods
  auto pods = json_object_new_array();
  for (const auto &p : ops.pods) {
    auto o = json_object_new_object();
    addStr(o, "podId", p.podId);
    addStr(o, "sourceBody", p.sourceBody);
    addStr(o, "targetSiteId", p.targetSiteId);
    addStr(o, "phase", OreDropPod::phaseName(p.phase));
    addNum(o, "oreTonnes", p.oreTonnes);
    addNum(o, "oreGrade", p.oreGrade);
    addNum(o, "ageS", p.ageS);
    addNum(o, "flightDurationS", p.flightDurationS);
    addNum(o, "entryAltitudeM", p.entryAltitudeM);
    addNum(o, "downrangeSpanM", p.downrangeSpanM);
    addNum(o, "approachAzimuthRad", p.approachAzimuthRad);
    addNum(o, "berthEastM", p.berthEastM);
    addNum(o, "berthNorthM", p.berthNorthM);
    addBool(o, "delivered", p.delivered);
    json_object_array_add(pods, o);
  }
  addObj(m, "activeDropPods", pods);

  // Surface delivery sites
  auto sites = json_object_new_array();
  for (const auto &s : ops.sites) {
    auto o = json_object_new_object();
    addStr(o, "siteId", s.siteId);
    addObj(o, "direction", encodeAxis(s.direction));
    addNum(o, "elevationM", s.elevationM);
    addNum(o, "padRadiusM", s.padRadiusM);
    addNum(o, "deliveredTonnes", s.deliveredTonnes);
    addNum(o, "metallicOreTonnes", s.metallicOreTonnes);
    addNum(o, "slagTonnes", s.slagTonnes);
    addInt(o, "landedPodCount", s.landedPodCount);
    auto landed = json_object_new_array();
    for (const auto &lp : s.landedPods) {
      auto lo = json_object_new_object();
      addStr(lo, "podId", lp.podId);
      addStr(lo, "sourceBody", lp.sourceBody);
      addNum(lo, "oreTonnes", lp.oreTonnes);
      addNum(lo, "oreGrade", lp.oreGrade);
      addNum(lo, "offsetEastM", lp.offsetEastM);
      addNum(lo, "offsetNorthM", lp.offsetNorthM);
      addNum(lo, "yawRad", lp.yawRad);
      addNum(lo, "landedTimeS", lp.landedTimeS);
      json_object_array_add(landed, lo);
    }
    addObj(o, "landedPods", landed);
    json_object_array_add(sites, o);
  }
  addObj(m, "surfaceDeliverySites", sites);

  return std::string(
             json_object_to_json_string_ext(root.get(), JSON_C_TO_STRING_PRETTY)) +
         "\n";
}

inline OrbitalMiningOps fromJsonString(const std::string &text) {
  std::unique_ptr<json_tokener, decltype(&json_tokener_free)> tok(
      json_tokener_new(), json_tokener_free);
  json_tokener_set_flags(tok.get(),
                         JSON_TOKENER_STRICT | JSON_TOKENER_VALIDATE_UTF8);
  JsonPtr root(
      json_tokener_parse_ex(tok.get(), text.c_str(), int(text.size() + 1)),
      json_object_put);
  if (!root || json_tokener_get_error(tok.get()) != json_tokener_success ||
      !json_object_is_type(root.get(), json_type_object))
    throw std::invalid_argument("orbital_mining_manifest: invalid JSON");

  auto *m = getReq(root.get(), "orbital_mining_manifest");
  if (!json_object_is_type(m, json_type_object))
    throw std::invalid_argument("orbital_mining_manifest: root must be object");
  if (getInt(m, "schemaVersion") != kManifestSchemaVersion)
    throw std::invalid_argument("orbital_mining_manifest: unsupported schemaVersion");

  OrbitalMiningOps ops;
  ops.simTimeS = getNum(m, "simTimeS");
  ops.nextPodSeq = uint32_t(getInt(m, "nextPodSeq"));

  // Asteroid op
  auto *ast = getReq(m, "asteroidOp");
  ops.asteroid.name = getStr(ast, "name");
  ops.asteroid.radiusM = getNum(ast, "radiusM");
  ops.asteroid.orbitAltitudeM = getNum(ast, "orbitAltitudeM");
  ops.asteroid.inclinationRad = getNum(ast, "inclinationRad");
  ops.asteroid.ascendingNodeRad = getNum(ast, "ascendingNodeRad");
  ops.asteroid.orbitalPhaseRad = getNum(ast, "orbitalPhaseRad");
  ops.asteroid.orbitalRateRadS = getNum(ast, "orbitalRateRadS");
  ops.asteroid.bulkDensityTPerM3 = getNum(ast, "bulkDensityTPerM3");
  ops.asteroid.oreGrade = getNum(ast, "oreGrade");
  ops.asteroid.initialMassTonnes = getNum(ast, "initialMassTonnes");
  ops.asteroid.volumeM3 = getNum(ast, "volumeM3");
  ops.asteroid.tonnesMined = getNum(ast, "tonnesMined");
  ops.asteroid.metallicOreTonnes = getNum(ast, "metallicOreTonnes");
  ops.asteroid.tetherLengthM = getNum(ast, "tetherLengthM");
  ops.asteroid.stationPowerMW = getNum(ast, "stationPowerMW");
  auto *astScars = getReq(ast, "scars");
  for (size_t i = 0; i < json_object_array_length(astScars); ++i)
    ops.asteroid.scars.push_back(decodeScar(json_object_array_get_idx(astScars, i)));

  // Moon op
  auto *moon = getReq(m, "moonOp");
  ops.moon.moonIndex = int(getInt(moon, "moonIndex"));
  ops.moon.moonName = getStr(moon, "moonName");
  ops.moon.moonRadiusM = getNum(moon, "moonRadiusM");
  ops.moon.bulkDensityTPerM3 = getNum(moon, "bulkDensityTPerM3");
  ops.moon.oreGrade = getNum(moon, "oreGrade");
  ops.moon.initialMassTonnes = getNum(moon, "initialMassTonnes");
  ops.moon.volumeM3 = getNum(moon, "volumeM3");
  ops.moon.tonnesMined = getNum(moon, "tonnesMined");
  ops.moon.metallicOreTonnes = getNum(moon, "metallicOreTonnes");
  auto *moonScars = getReq(moon, "scars");
  for (size_t i = 0; i < json_object_array_length(moonScars); ++i)
    ops.moon.scars.push_back(decodeScar(json_object_array_get_idx(moonScars, i)));

  // Tidal impact ledger
  auto *tidal = getReq(m, "tidalImpactLedger");
  ops.tidalLedger.optInTidalCoupling = getBool(tidal, "optInTidalCoupling");
  ops.tidalLedger.significantMassThreshold = getNum(tidal, "significantMassThreshold");
  ops.tidalLedger.noticeableMassThreshold = getNum(tidal, "noticeableMassThreshold");
  ops.tidalLedger.majorMassThreshold = getNum(tidal, "majorMassThreshold");
  auto *decs = getReq(tidal, "decisions");
  for (size_t i = 0; i < json_object_array_length(decs); ++i) {
    auto *d = json_object_array_get_idx(decs, i);
    ops.tidalLedger.decisions.push_back(
        {getNum(d, "timeS"), getStr(d, "moonName"),
         getNum(d, "massFractionRemoved"), getNum(d, "rawTidalAmplitudeScale"),
         getNum(d, "appliedTidalAmplitudeScale"), getBool(d, "optIn"),
         getBool(d, "applied"), getStr(d, "thresholdTier"), getStr(d, "reason")});
  }

  // Haulers
  auto *haulers = getReq(m, "haulers");
  for (size_t i = 0; i < json_object_array_length(haulers); ++i) {
    auto *h = json_object_array_get_idx(haulers, i);
    ops.haulers.push_back(
        {getStr(h, "haulerId"), getStr(h, "sourceBody"),
         OrbitalHauler::parseState(getStr(h, "state")),
         getNum(h, "capacityTonnes"), getNum(h, "cargoTonnes"),
         getNum(h, "progress"), getNum(h, "legDurationS"),
         getNum(h, "totalHauledTonnes")});
  }

  // Surface delivery sites (decode before pods so pod kinematics can evaluate)
  auto *sites = getReq(m, "surfaceDeliverySites");
  for (size_t i = 0; i < json_object_array_length(sites); ++i) {
    auto *s = json_object_array_get_idx(sites, i);
    SurfaceDeliverySite site;
    site.siteId = getStr(s, "siteId");
    site.direction = normalized(getAxis(s, "direction"));
    site.elevationM = getNum(s, "elevationM");
    site.padRadiusM = getNum(s, "padRadiusM");
    site.deliveredTonnes = getNum(s, "deliveredTonnes");
    site.metallicOreTonnes = getNum(s, "metallicOreTonnes");
    site.slagTonnes = getNum(s, "slagTonnes");
    site.landedPodCount = int(getInt(s, "landedPodCount"));
    auto *landed = getReq(s, "landedPods");
    for (size_t j = 0; j < json_object_array_length(landed); ++j) {
      auto *lp = json_object_array_get_idx(landed, j);
      site.landedPods.push_back(
          {getStr(lp, "podId"), getStr(lp, "sourceBody"),
           getNum(lp, "oreTonnes"), getNum(lp, "oreGrade"),
           getNum(lp, "offsetEastM"), getNum(lp, "offsetNorthM"),
           getNum(lp, "yawRad"), getNum(lp, "landedTimeS")});
    }
    ops.sites.push_back(site);
  }

  // Active drop pods
  auto *pods = getReq(m, "activeDropPods");
  for (size_t i = 0; i < json_object_array_length(pods); ++i) {
    auto *p = json_object_array_get_idx(pods, i);
    OreDropPod pod;
    pod.podId = getStr(p, "podId");
    pod.sourceBody = getStr(p, "sourceBody");
    pod.targetSiteId = getStr(p, "targetSiteId");
    pod.phase = OreDropPod::parsePhase(getStr(p, "phase"));
    pod.oreTonnes = getNum(p, "oreTonnes");
    pod.oreGrade = getNum(p, "oreGrade");
    pod.ageS = getNum(p, "ageS");
    pod.flightDurationS = getNum(p, "flightDurationS");
    pod.entryAltitudeM = getNum(p, "entryAltitudeM");
    pod.downrangeSpanM = getNum(p, "downrangeSpanM");
    pod.approachAzimuthRad = getNum(p, "approachAzimuthRad");
    pod.berthEastM = getNum(p, "berthEastM");
    pod.berthNorthM = getNum(p, "berthNorthM");
    pod.delivered = getBool(p, "delivered");
    if (const auto *site = ops.findSite(pod.targetSiteId))
      pod.evaluateKinematics(*site);
    ops.pods.push_back(pod);
  }
  return ops;
}

inline void saveManifest(const std::filesystem::path &path,
                         const OrbitalMiningOps &ops) {
  std::ofstream out(path, std::ios::binary);
  if (!out)
    throw std::runtime_error("Could not write orbital mining manifest: " +
                             path.string());
  out << toJsonString(ops);
}

inline OrbitalMiningOps loadManifest(const std::filesystem::path &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    throw std::runtime_error("Could not read orbital mining manifest: " +
                             path.string());
  std::ostringstream ss;
  ss << in.rdbuf();
  return fromJsonString(ss.str());
}
} // namespace manifest_io

} // namespace planet::orbital_ops
