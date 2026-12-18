#pragma once
#include "asset_paths.hpp"
#include "fauna_audio_cue.hpp"
#include "planet_desert_fauna.hpp"
#include "planet_dust.hpp"
#include "planet_geography.hpp"
#include "planet_props.hpp"
#include "planet_shore_tracks.hpp"
#include "planet_voxels.hpp"
#include "solid_props.hpp"
#include "worker_pool.hpp"
#include "world_grid.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

namespace planet::desert {

enum Species {
  YardangArch,
  HoodooSpire,
  MesaOutcrop,
  Ventifact,
  SaltCrystal,
  Fulgurite,
  ThornTree,
  Caudex,
  Columnar,
  Rosette,
  BarrelSucculent,
  Saltbush,
  Soarer,
  Oryx,
  Lizard,
  Raptor,
  Fox,
  DuneBurrower,
  SandBeetle,
  DuneSkimmer,
  SunCrestedReptile,
  Count
};

inline constexpr size_t kStaticPropCount = 13;

constexpr std::array<const char *, Count> names{
    "desert-yardang-arch",
    "wind-carved-hoodoo-spire",
    "evaporite-basalt-mesa-outcrop",
    "desert-ventifact-boulder-cluster",
    "salt-crust-crystal-cluster",
    "glass-fulgurite-cluster",
    "gnarled-dryland-thorn-tree",
    "desert-bottle-trunk-caudex",
    "ribbed-columnar-xerophyte",
    "crimson-edge-desert-rosette",
    "amber-resin-barrel-succulent",
    "desiccated-saltbush-scrub",
    "thermal-ridge-soarer",
    "desert-oryx",
    "canyon-lizard",
    "desert-raptor",
    "dune-fox",
    "armored-dune-burrower",
    "carapace-sand-beetle",
    "dune-strider-skimmer",
    "sun-crested-desert-reptile"};

inline std::optional<creature::DesertRigKind> rigKindFor(Species s) {
  switch (s) {
  case Oryx:
    return creature::DesertRigKind::DesertOryx;
  case Lizard:
    return creature::DesertRigKind::CanyonLizard;
  case Raptor:
    return creature::DesertRigKind::DesertRaptor;
  case Fox:
    return creature::DesertRigKind::DuneFox;
  case DuneBurrower:
    return creature::DesertRigKind::ArmoredDuneBurrower;
  case SandBeetle:
    return creature::DesertRigKind::CarapaceSandBeetle;
  case DuneSkimmer:
    return creature::DesertRigKind::DuneStriderSkimmer;
  case SunCrestedReptile:
    return creature::DesertRigKind::SunCrestedDesertReptile;
  default:
    return std::nullopt;
  }
}

inline bool isFauna(Species s) { return rigKindFor(s).has_value(); }

inline int faunaMaterialStyle(Species s) {
  switch (s) {
  case Oryx:
  case Fox:
  case DuneSkimmer:
    return 7; // Soft backlit desert-sun fur rim scatter (zero extra samplers)
  case Raptor:
    return 8; // Backlit plumage rim scatter
  default:
    return 0; // Reptile/burrower/beetle use their own matte scutes/scales/carapace ORM
  }
}

struct Chart {
  Axis up, right, ahead;
  Axis at(double x, double z) const {
    return normalized(up + (right * x + ahead * z) * (1. / radius));
  }
  static Chart regional() {
    Axis d = normalized(axis(desertRegion()));
    Axis e = normalized(wedge({0, 0, 1}, d));
    return {d, e, wedge(d, e)};
  }
  static Chart localAt(Axis origin) {
    Axis ref = std::abs(origin.z) < .92 ? Axis{0, 0, 1} : Axis{1, 0, 0};
    Axis e = normalized(wedge(ref, origin));
    return {origin, e, wedge(origin, e)};
  }
  static Chart fromFrame(Axis origin, Axis forward) {
    Axis f = normalized(forward - origin * inner(forward, origin));
    Axis r = normalized(wedge(f, origin));
    return {origin, r, f};
  }
};

struct Pose {
  Axis foot{};
  V3 up{}, back{};
  float scale = 1.f;
  V3 axisScale{1.f, 1.f, 1.f};
  V3 right() const { return unit(cross(up, back)); }
};

struct Site {
  Species species;
  Pose pose;
  float phase = 0.f;
  bool airborne = false;
  float maxDistance = 0.f;
  desert_fauna::FaunaController::Mode faunaMode =
      desert_fauna::FaunaController::Mode::Ground;
  float patrolRadius = 0.f;
  float soarRadiusX = 9.5f;
  float soarRadiusZ = 11.5f;
  float soarHeight = 6.2f;
  float soarSpeed = 0.36f;
  bool strataOverride = false;
};

using Packages = std::array<std::shared_ptr<pbr_asset::GpuAsset>, Count>;

inline float extraSink(Species kind) {
  switch (kind) {
  case YardangArch:
    return .42f;
  case HoodooSpire:
    return .38f;
  case MesaOutcrop:
    return .45f;
  case Ventifact:
    return .15f; // Sinks sand-skirt disc seamlessly into dune sand
  case SaltCrystal:
    return .075f; // Sinks sandy base so halite facets rise from crust
  case Fulgurite:
    return .09f;
  case ThornTree:
    return .18f; // Sinks root mound so gnarled roots grip sand directly
  case Caudex:
    return .08f;
  case Columnar:
    return .08f;
  case Rosette:
    return .055f;
  case BarrelSucculent:
    return .07f; // Buries the gravel skirt so ribbed stems rise from the bank
  case Saltbush:
    return .09f; // Sinks the root mound so pale stems fork out of the sand
  case Soarer:
  case Oryx:
  case Lizard:
  case Raptor:
  case Fox:
  case DuneBurrower:
  case SandBeetle:
  case DuneSkimmer:
  case SunCrestedReptile:
    return 0.f;
  case Count:
    break;
  }
  return .08f;
}

inline float uprightBlend(Species kind) {
  switch (kind) {
  case YardangArch:
  case HoodooSpire:
  case MesaOutcrop:
  case Columnar:
  case Caudex:
  case Soarer:
    return .88f; // Vertical formations & columnar cacti stay plumb
  case BarrelSucculent:
    return .80f;
  case Saltbush:
    return .50f;
  case ThornTree:
    return .78f;
  case Ventifact:
  case SaltCrystal:
  case Fulgurite:
  case Rosette:
    return .38f; // Low clusters & rosettes hug dune and pan slopes
  case Oryx:
  case Raptor:
  case DuneSkimmer:
    return 1.f;
  case Fox:
  case DuneBurrower:
    return .65f;
  case Lizard:
  case SandBeetle:
  case SunCrestedReptile:
    return .25f;
  case Count:
    break;
  }
  return .5f;
}

inline bool isSandBanked(Species kind) {
  return kind == YardangArch || kind == HoodooSpire || kind == MesaOutcrop ||
         kind == Ventifact || kind == ThornTree || kind == Caudex;
}

// Every plant in the catalogue. None of them may root in evaporite crust.
inline bool isFlora(Species kind) {
  return kind == ThornTree || kind == Caudex || kind == Columnar ||
         kind == Rosette || kind == BarrelSucculent || kind == Saltbush;
}

inline bool isCrystal(Species kind) {
  return kind == SaltCrystal || kind == Fulgurite;
}

inline bool swaysInWind(Species kind) {
  return kind == Rosette || kind == ThornTree || kind == Saltbush;
}

// Batch B dryland flora (barrel succulent, saltbush) grows on golden sand banks,
// canyon benches and rocky slopes only. Evaporite cover above the Pass 4
// sand-bank limit (0.22) rejects the site, so chalk-white salt crust and
// brine pans stay bare.
inline bool drylandFloraGround(float sand, float cliff, float salt) {
  return salt <= .22f && (sand >= .45f || cliff >= .22f);
}

// Strict dryland ground gate for desert ground fauna: dry golden sand banks,
// rocky canyon benches, and interdune swales above sea/brine level only.
// Rejects evaporite brine lagoons, bare salt crust, and underwater terrain.
inline bool drylandFaunaGround(float sand, float cliff, float salt, float height) {
  return height > 6.f && drylandFloraGround(sand, cliff, salt);
}

class Scatter {
  const Geography &land;
  const Packages &assets;
  Chart chart;
  uint32_t seed;
  struct Footprint {
    Axis foot;
    float radius;
  };
  std::vector<Footprint> occupied;

  float roll(unsigned stream) const {
    return float(geology::hash(seed ^ (stream * 0x9e3779b9u)) >> 8) *
           (1.f / 16777216.f);
  }

  float clearance(Axis d, float r) const {
    if (land.hasOutposts() && land.outpostClearance(d, r))
      return -1.f;
    float gap = 1e5f;
    for (const auto &o : occupied) {
      Axis q = o.foot - d * inner(d, o.foot);
      gap = std::min(gap, float(std::sqrt(inner(q, q))) - o.radius - r);
    }
    return gap;
  }

  Pose seatPose(Axis d, Species kind, float yaw, float scale, float span) const {
    Axis x = normalized(chart.right - d * inner(chart.right, d));
    Axis z = wedge(d, x);
    auto rise = [&](Axis tangent) {
      return (land.elevation(normalized(d + tangent * (span / radius))) -
              land.elevation(normalized(d - tangent * (span / radius)))) /
             (2.f * span);
    };
    V3 slopeN = unit(d.render() - x.render() * rise(x) - z.render() * rise(z));
    float upMix = uprightBlend(kind);
    V3 up = unit(d.render() * upMix + slopeN * (1.f - upMix));
    V3 back = chart.right.render() * std::sin(yaw) +
              chart.ahead.render() * std::cos(yaw);
    return {d * (radius + double(land.elevation(d))), up,
            unit(back - up * dot(up, back)), scale};
  }

  // Seats a specimen flush on the terrain at (x, z) in chart metres, sinking
  // across all four footprint corners so no base ever hovers on a dune flank.
  bool placeExact(Species kind, double x, double z, float scale, float yaw,
                  float maxSlopeCos = .78f, bool ignoreOverlap = false,
                  bool monument = false) {
    if (!assets[kind])
      return false;
    const auto &pkg = assets[kind]->pkg;
    float halfX = (pkg.boundsHigh.x - pkg.boundsLow.x) * .5f * scale;
    float halfZ = (pkg.boundsHigh.z - pkg.boundsLow.z) * .5f * scale;
    float footprint = std::max(halfX, halfZ);
    Axis d = chart.at(x, z);
    if (!ignoreOverlap && clearance(d, footprint * .62f) < 0.f)
      return false;
    // Salt pans and brine pools stay bare mineral crust.
    if (isFlora(kind) && land.terrain.ground({d.x, d.y, d.z}, 1.f).cover.z > .22f)
      return false;
    float span = std::clamp(footprint, .4f, 6.f);
    Pose p = seatPose(d, kind, yaw, scale, span);
    if (!monument && dot(p.up, d.render()) < maxSlopeCos)
      return false;
    double sink = 0.;
    for (V3 edge : {p.right() * halfX, p.right() * -halfX, p.back * halfZ,
                    p.back * -halfZ}) {
      Axis tip = p.foot + axis(edge), axisTip = normalized(tip);
      sink = std::max(sink, inner(tip, axisTip) - radius -
                                double(land.elevation(axisTip)));
    }
    double maxAllowedSink = monument ? double(footprint) * 2.5
                                     : std::max(.32, double(footprint) * .62);
    if (sink > maxAllowedSink)
      return false;
    p.foot = p.foot - d * (sink + double(extraSink(kind) * scale));
    float maxDist = monument ? 2400.f : 0.f;
    sites.push_back({kind, p, roll(unsigned(sites.size()) + 41u) * 6.283185f,
                     false, maxDist});
    occupied.push_back({p.foot, footprint * .68f});
    return true;
  }

  // Places a sculpted geological block (broad flat-topped sandstone mesa wall,
  // overhanging basalt caprock ledge, or tilted cliff-foot talus slab) with
  // independent horizontal/vertical proportions and optional elevation lock.
  bool placeMonument(Species kind, double x, double z, float scale,
                     V3 axisScale, float yaw, float targetTopOrLiftM = 0.f,
                     bool lockAbsoluteAlt = false, float tiltPitch = 0.f,
                     float tiltRoll = 0.f, bool forceStrata = false) {
    if (!assets[kind])
      return false;
    const auto &pkg = assets[kind]->pkg;
    float halfX = (pkg.boundsHigh.x - pkg.boundsLow.x) * .5f * scale * axisScale.x;
    float halfZ = (pkg.boundsHigh.z - pkg.boundsLow.z) * .5f * scale * axisScale.z;
    Axis d = chart.at(x, z);
    V3 up = d.render();
    V3 back = chart.right.render() * std::sin(yaw) +
              chart.ahead.render() * std::cos(yaw);
    back = unit(back - up * dot(up, back));
    V3 right = unit(cross(up, back));
    if (std::abs(tiltPitch) > 1e-4f) {
      float cp = std::cos(tiltPitch), sp = std::sin(tiltPitch);
      V3 newUp = unit(up * cp + back * sp);
      back = unit(back * cp - up * sp);
      up = newUp;
    }
    if (std::abs(tiltRoll) > 1e-4f) {
      float cr = std::cos(tiltRoll), sr = std::sin(tiltRoll);
      V3 newUp = unit(up * cr + right * sr);
      up = newUp;
      back = unit(back - up * dot(up, back));
    }
    double baseAlt = double(land.elevation(d));
    if (lockAbsoluteAlt) {
      baseAlt = double(targetTopOrLiftM);
    } else {
      double sink = 0.;
      for (V3 edge : {right * halfX, right * -halfX, back * halfZ, back * -halfZ}) {
        Axis tip = d * (radius + baseAlt) + axis(edge), axisTip = normalized(tip);
        sink = std::max(sink, inner(tip, axisTip) - radius -
                                  double(land.elevation(axisTip)));
      }
      baseAlt -= sink + double(extraSink(kind) * scale * axisScale.y);
      baseAlt += double(targetTopOrLiftM);
    }
    Pose p{d * (radius + baseAlt), up, back, scale, axisScale};
    Site s{};
    s.species = kind;
    s.pose = p;
    s.phase = roll(unsigned(sites.size()) + 41u) * 6.283185f;
    s.maxDistance = 2400.f;
    s.strataOverride = forceStrata;
    sites.push_back(s);
    return true;
  }

  void addSoarer(double x, double z, double altM, float scale, float yaw,
                 float bankRad, float phase, float maxDist = 2400.f) {
    if (!assets[Soarer])
      return;
    Axis d = chart.at(x, z);
    V3 radial = d.render();
    V3 back = chart.right.render() * std::sin(yaw) +
              chart.ahead.render() * std::cos(yaw);
    back = unit(back - radial * dot(radial, back));
    V3 right = unit(cross(radial, back));
    V3 up = unit(radial * std::cos(bankRad) + right * std::sin(bankRad));
    Pose p{d * (radius + altM), up, unit(back - up * dot(up, back)), scale};
    sites.push_back({Soarer, p, phase, true, maxDist});
  }

  // Place a Point-Skeleton Stage 2 desert ground fauna specimen seated exactly
  // on terrain height (with zero static sinking — FABRIK IK locks hooves/paws!).
  bool placeFauna(Species kind, double x, double z, float scale, float yaw,
                  desert_fauna::FaunaController::Mode mode =
                      desert_fauna::FaunaController::Mode::Ground,
                  float patrolRadius = 0.f, float phaseOverride = -1.f) {
    if (!assets[kind])
      return false;
    Axis d = chart.at(x, z);
    Pose p = seatPose(d, kind, yaw, scale, 0.55f);
    Site s{};
    s.species = kind;
    s.pose = p;
    s.phase = phaseOverride >= 0.f
                  ? phaseOverride
                  : roll(unsigned(sites.size()) + 73u) * 6.283185f;
    s.faunaMode = mode;
    s.patrolRadius = patrolRadius;
    sites.push_back(s);
    return true;
  }

  // Place a Thermal Desert Raptor circling & banking in an erg thermal column.
  bool placeSoaringRaptor(double x, double z, float scale, float heightM,
                          float radiusX, float radiusZ, float speed,
                          float phaseOverride = -1.f) {
    if (!assets[Raptor])
      return false;
    Axis d = chart.at(x, z);
    Pose p = seatPose(d, Raptor, 0.f, scale, 1.f);
    Site s{};
    s.species = Raptor;
    s.pose = p;
    s.phase = phaseOverride >= 0.f
                  ? phaseOverride
                  : roll(unsigned(sites.size()) + 97u) * 6.283185f;
    s.faunaMode = desert_fauna::FaunaController::Mode::ThermalCircle;
    s.soarRadiusX = radiusX;
    s.soarRadiusZ = radiusZ;
    s.soarHeight = heightM;
    s.soarSpeed = speed;
    sites.push_back(s);
    return true;
  }

  // Samples the centre and a ring just past the specimen footprint so no part
  // of a dryland plant overhangs evaporite crust or a brine pan margin.
  bool drylandSite(double x, double z, float reach) const {
    for (int i = 0; i <= 8; ++i) {
      double a = double(i) * (6.283185 / 8.), r = i == 0 ? 0. : double(reach);
      Axis d = chart.at(x + std::cos(a) * r, z + std::sin(a) * r);
      auto g = land.terrain.ground({d.x, d.y, d.z}, 1.f);
      if (!drylandFloraGround(g.cover.x, g.cover.y, g.cover.z))
        return false;
    }
    return true;
  }

  // Samples centre + 8-point ring for dryland ground fauna so no creature
  // spawns floating over brine lagoons, underwater, or encroaching salt crust.
  bool drylandFaunaSite(double x, double z, float reach) const {
    for (int i = 0; i <= 8; ++i) {
      double a = double(i) * (6.283185 / 8.), r = i == 0 ? 0. : double(reach);
      Axis d = chart.at(x + std::cos(a) * r, z + std::sin(a) * r);
      auto g = land.terrain.ground({d.x, d.y, d.z}, 1.f);
      if (!drylandFaunaGround(g.cover.x, g.cover.y, g.cover.z, g.h))
        return false;
    }
    return true;
  }

  // Seats a ground fauna specimen strictly on walkable dryland sand banks or
  // rocky canyon benches, checking obstacle/boulder clearance and dry-crust rules.
  bool placeDrylandFauna(Species kind, double x, double z, float scale, float yaw,
                         float maxSlopeCos = .80f,
                         desert_fauna::FaunaController::Mode mode =
                             desert_fauna::FaunaController::Mode::Ground,
                         float patrolRadius = 0.f, float phaseOverride = -1.f,
                         bool nudge = false) {
    if (!assets[kind])
      return false;
    const auto &pkg = assets[kind]->pkg;
    float footprint =
        std::max(pkg.boundsHigh.x - pkg.boundsLow.x,
                 pkg.boundsHigh.z - pkg.boundsLow.z) * .5f * scale;
    float reach = std::max(0.8f, footprint + std::min(patrolRadius * 0.5f, 1.5f));
    float clearR = std::max(0.45f, footprint + 0.35f);
    for (int ring = 0; ring <= (nudge ? 6 : 0); ++ring) {
      int steps = ring == 0 ? 1 : 12;
      for (int i = 0; i < steps; ++i) {
        double a = double(i) * (6.283185 / steps), r = ring * 2.5;
        double px = x + std::cos(a) * r, pz = z + std::sin(a) * r;
        if (!drylandFaunaSite(px, pz, reach))
          continue;
        Axis d = chart.at(px, pz);
        if (clearance(d, clearR) < 0.f)
          continue;
        Pose p = seatPose(d, kind, yaw, scale, 0.55f);
        if (dot(p.up, d.render()) < maxSlopeCos)
          continue;
        Site s{};
        s.species = kind;
        s.pose = p;
        s.phase = phaseOverride >= 0.f
                      ? phaseOverride
                      : roll(unsigned(sites.size()) + 73u) * 6.283185f;
        s.faunaMode = mode;
        s.patrolRadius = patrolRadius;
        sites.push_back(s);
        occupied.push_back({p.foot, clearR});
        return true;
      }
    }
    return false;
  }

  // Seats a barrel succulent or saltbush only where drylandSite() allows it.
  // With `nudge`, hero layouts search rings up to 24 m out for the nearest
  // clean bank instead of dropping the specimen.
  bool placeDryland(Species kind, double x, double z, float scale, float yaw,
                    float maxSlopeCos, bool ignoreOverlap = false,
                    bool nudge = false) {
    if (!assets[kind])
      return false;
    const auto &pkg = assets[kind]->pkg;
    float reach = std::max(pkg.boundsHigh.x - pkg.boundsLow.x,
                           pkg.boundsHigh.z - pkg.boundsLow.z) * .5f * scale + 1.f;
    for (int ring = 0; ring <= (nudge ? 8 : 0); ++ring) {
      int steps = ring == 0 ? 1 : 12;
      for (int i = 0; i < steps; ++i) {
        double a = double(i) * (6.283185 / steps), r = ring * 3.;
        double px = x + std::cos(a) * r, pz = z + std::sin(a) * r;
        if (drylandSite(px, pz, reach))
          return placeExact(kind, px, pz, scale, yaw, maxSlopeCos, ignoreOverlap);
      }
    }
    return false;
  }

  // Plants a tight organic clump of rosettes, fulgurites, or salt crystals around (x, z).
  void rosetteCluster(double x, double z, int count, float spread,
                      float baseScale, unsigned saltStream) {
    for (int i = 0; i < count; ++i) {
      float a = 2.39996f * float(i) + roll(saltStream + unsigned(i) * 3u) * 6.28f;
      float r = spread * std::sqrt((float(i) + .22f) / float(count));
      float s = baseScale * (.72f + .62f * roll(saltStream + unsigned(i) * 5u + 1u));
      float yaw = roll(saltStream + unsigned(i) * 7u + 2u) * 6.283185f;
      placeExact(Rosette, x + std::cos(a) * r, z + std::sin(a) * r, s, yaw, .68f,
                 true);
    }
  }

  void fulguriteGroup(double x, double z, int count, float spread,
                      float baseScale, unsigned saltStream) {
    for (int i = 0; i < count; ++i) {
      float a = 2.39996f * float(i) + roll(saltStream + unsigned(i) * 4u) * 6.28f;
      float r = spread * float(i) / float(std::max(1, count));
      float s = baseScale * (.82f + .55f * roll(saltStream + unsigned(i) * 6u + 1u));
      placeExact(Fulgurite, x + std::cos(a) * r, z + std::sin(a) * r, s,
                 roll(saltStream + unsigned(i) * 9u) * 6.283185f, .68f, true);
    }
  }

  void saltCrystalGroup(double x, double z, int count, float spread,
                        float baseScale, unsigned saltStream) {
    for (int i = 0; i < count; ++i) {
      float a = 2.39996f * float(i) + roll(saltStream + unsigned(i) * 5u) * 6.28f;
      float r = spread * std::sqrt((float(i) + .2f) / float(count));
      float s = baseScale * (.78f + .52f * roll(saltStream + unsigned(i) * 8u + 1u));
      placeExact(SaltCrystal, x + std::cos(a) * r, z + std::sin(a) * r, s,
                 roll(saltStream + unsigned(i) * 11u) * 6.283185f, .74f, true);
    }
  }

public:
  std::vector<Site> sites;

  Scatter(const Geography &g, const Packages &a, Chart c, uint32_t s)
      : land(g), assets(a), chart(c), seed(s) {}

  // Hero Erg-Mesa & Salt-Pan amphitheater for `desert-erg-mesa`:
  // the camera at EN=(-4915, -20), yaw=-0.12, stands 50 m over a dune crest
  // and looks NNW. The stepped mesa massif fills the left half, sweeping
  // wind-rippled dunes the right, and a chalk-white brine pool winds through
  // the lower left. Flora roots only on the golden sand banks beside the pool
  // (placeExact() rejects any plant on crust), and raptors soar upper right.
  void ergMesaHero() {
    constexpr double ce = -4915., cn = -20., yaw0 = -.12;
    const double fx = std::sin(yaw0), fz = std::cos(yaw0);
    const double rx = fz, rz = -fx;
    auto en = [&](double lx, double lz) {
      return std::pair<double, double>{ce + fx * lz + rx * lx,
                                       cn + fz * lz + rz * lx};
    };
    // The mesa-foot talus and the yardang arch keep their surveyed seats.
    auto placeAbs = [&](Species kind, double e, double n, float scale, float yaw,
                        float maxSlope) {
      return placeExact(kind, e, n, scale, yaw, maxSlope, true, true);
    };
    // Strictly anchor desert flora & bank boulders on sandy shoreline banks
    // (cover.z <= 0.22 && cover.x >= 0.45), nudging radially off white salt if needed.
    auto findSandBank = [&](double lx, double lz, double &oe, double &on) {
      auto [e0, n0] = en(lx, lz);
      for (int ring = 0; ring <= 8; ++ring) {
        double r = ring * 3.0;
        int steps = ring == 0 ? 1 : 12;
        for (int s = 0; s < steps; ++s) {
          double a = s * (6.283185 / steps);
          double e = e0 + std::cos(a) * r, n = n0 + std::sin(a) * r;
          Axis d = chart.at(e, n);
          auto g = land.terrain.ground({d.x, d.y, d.z}, 1.f);
          if (g.cover.z <= .12f && g.cover.x >= .45f && g.cover.y < .15f) {
            oe = e; on = n;
            return true;
          }
        }
      }
      return false;
    };
    auto placeBank = [&](Species kind, double lx, double lz, float scale,
                         float yaw, float maxSlope = .68f) {
      double e = 0., n = 0.;
      if (!findSandBank(lx, lz, e, n)) return false;
      return placeExact(kind, e, n, scale, yaw, maxSlope, true);
    };
    auto rosBank = [&](double lx, double lz, int count, float sp, float sc, unsigned s) {
      double e = 0., n = 0.;
      if (!findSandBank(lx, lz, e, n)) return;
      for (int i = 0; i < count; ++i) {
        float a = 2.39996f * float(i) + roll(s + unsigned(i) * 5u) * 6.28f;
        float r = sp * std::sqrt((float(i) + .25f) / float(count));
        double pe = e + std::cos(a) * r, pn = n + std::sin(a) * r;
        Axis d = chart.at(pe, pn);
        auto g = land.terrain.ground({d.x, d.y, d.z}, 1.f);
        if (g.cover.z > .12f || g.cover.x < .45f) continue;
        float sz = sc * (.72f + .56f * roll(s + unsigned(i) * 7u + 1u));
        placeExact(Rosette, pe, pn, sz, roll(s + unsigned(i) * 11u) * 6.283185f, .66f, true);
      }
    };
    auto dryBank = [&](Species kind, double lx, double lz, float scale, float yaw) {
      double e = 0., n = 0.;
      if (findSandBank(lx, lz, e, n))
        placeDryland(kind, e, n, scale, yaw, .66f, true, true);
    };

    // --- 1. Rich cliff-foot talus rubble aprons, weathered stratified boulders & yardang arch ---
    // Dramatic tumbled talus cones & weathered stratified sandstone boulders cascading
    // down the visible left cliff wall and flanking the yardang arch while keeping
    // the white evaporite salt pan floor clean and bare.
    placeAbs(YardangArch, -5074.5, 307.8, 6.2f, 1.60f, .58f);

    // Massive stepped cliff-foot boulder talus cone beside & behind the yardang arch
    // (every block sunk solidly into rising cliff-toe terrain — zero floating skirts!).
    placeMonument(Ventifact, -5112., 282., 9.8f,  {1.32f, .88f, 1.22f}, .75f,  -1.0f, false, .22f, -.14f);
    placeMonument(Ventifact, -5100., 296., 8.6f,  {1.35f, .82f, 1.20f}, 2.10f, -0.9f, false, -.16f, .24f);
    placeMonument(Ventifact, -5090., 324., 7.8f,  {1.25f, .84f, 1.15f}, 3.65f, -0.8f, false, .18f, .16f);
    placeMonument(Ventifact, -5064., 326., 6.4f,  {1.30f, .78f, 1.18f}, 1.25f, -0.7f, false, -.14f, -.20f);
    placeMonument(Ventifact, -5054., 312., 5.0f,  {1.25f, .74f, 1.12f}, 4.40f, -0.6f, false, .12f, .18f);
    placeMonument(Ventifact, -5120., 308., 11.2f, {1.38f, .92f, 1.28f}, 5.10f, -1.1f, false, .24f, -.18f);
    placeMonument(Ventifact, -5104., 342., 8.8f,  {1.32f, .84f, 1.18f}, 2.85f, -0.9f, false, -.20f, .14f);
    placeMonument(Ventifact, -5084., 288., 6.2f,  {1.28f, .76f, 1.16f}, 1.85f, -0.8f, false, .14f, -.12f);
    // Fallen weathered stratified sandstone cliff-fall slabs beside the arch & cliff base.
    placeMonument(MesaOutcrop, -5112., 294., 4.6f, {1.48f, .44f, 1.28f}, 1.15f, -1.2f, false, .32f, -.24f, true);
    placeMonument(MesaOutcrop, -5096., 320., 4.0f, {1.40f, .42f, 1.22f}, 3.40f, -1.0f, false, -.26f, .32f, true);
    placeMonument(MesaOutcrop, -5122., 266., 5.2f, {1.52f, .46f, 1.32f}, 4.85f, -1.2f, false, .34f, .20f, true);
    placeMonument(MesaOutcrop, -5076., 336., 3.6f, {1.38f, .40f, 1.18f}, 2.25f, -0.9f, false, .28f, -.22f, true);

    // Dynamic cascading cliff-foot talus rubble aprons hugging the visible left
    // mesa wall (N = 148..296): scans east-to-west from the pan edge up onto the
    // rock scarp toe to seat multi-tiered rubble cones solidly into the cliff base
    // while strictly staying off the open white evaporite salt crust.
    const double talusNs[]{152., 172., 192., 212., 232., 252., 272., 292.};
    for (int ti = 0; ti < 8; ++ti) {
      double tn = talusNs[ti];
      double refH = double(land.elevation(chart.at(-5075., tn)));
      double footE = -5130.;
      bool foundFoot = false;
      for (double te = -5090.; te >= -5240.; te -= 4.0) {
        Axis td = chart.at(te, tn);
        auto tg = land.terrain.ground({td.x, td.y, td.z}, 1.f);
        double th = double(land.elevation(td));
        if ((th > refH + 4.5 && tg.cover.z < .16f) || tg.cover.y > .18f) {
          footE = te;
          foundFoot = true;
          break;
        }
      }
      if (!foundFoot)
        continue;
      unsigned ts = 4100u + unsigned(ti) * 19u;
      // High cliff-foot talus cone seated deep into the rising sandstone cliff slope.
      float scHigh = 10.2f + 3.4f * roll(ts + 1u);
      placeMonument(Ventifact, footE - 12.0, tn + (roll(ts + 2u) - .5) * 7., scHigh,
                    {1.36f, .88f + .16f * roll(ts + 3u), 1.24f},
                    roll(ts + 4u) * 6.283185f, -1.2f, false,
                    (roll(ts + 5u) - .5f) * .36f, (roll(ts + 6u) - .5f) * .36f);
      // Mid-apron tumbled weathered stratified sandstone block from the cliff above.
      float scSlab = 3.8f + 1.8f * roll(ts + 7u);
      placeMonument(MesaOutcrop, footE - 6.0, tn + (roll(ts + 8u) - .5) * 9., scSlab,
                    {1.48f, .42f + .08f * roll(ts + 9u), 1.28f},
                    roll(ts + 10u) * 6.283185f, -1.1f, false,
                    (roll(ts + 11u) - .5f) * .52f, (roll(ts + 12u) - .5f) * .48f, true);
      // Mid-lower stepped talus rubble apron right at the rock toe (strictly off salt crust).
      for (int k = 0; k < 2; ++k) {
        double be = footE - 2.0 + 4.0 * double(k) + (roll(ts + 13u + unsigned(k) * 3u) - .5) * 3.5;
        double bn = tn + (roll(ts + 14u + unsigned(k) * 3u) - .5) * 11.0;
        Axis bd = chart.at(be, bn);
        auto bg = land.terrain.ground({bd.x, bd.y, bd.z}, 1.f);
        if (bg.cover.z <= .12f && (double(land.elevation(bd)) > refH + 1.2 || bg.cover.y >= .16f)) {
          float scB = 5.6f + 3.0f * roll(ts + 15u + unsigned(k) * 3u);
          placeMonument(Ventifact, be, bn, scB, {1.28f, .76f, 1.18f},
                        roll(ts + 16u + unsigned(k) * 3u) * 6.283185f, -1.0f, false,
                        (roll(ts + 17u) - .5f) * .32f, (roll(ts + 18u) - .5f) * .32f);
        }
      }
    }

    // --- 2. Two raptors riding the thermal high over the dunes, upper right ---
    {
      auto [e1, n1] = en(70., 300.);
      addSoarer(e1, n1, 430., 3.4f, float(yaw0 + 1.15), -.24f, .55f);
      auto [e2, n2] = en(150., 380.);
      addSoarer(e2, n2, 445., 2.8f, float(yaw0 + .82), .18f, 2.30f);
    }

    // --- 3. Sand-bank flora framing the brine pool in the lower left ---
    // The pool runs along X<=-70 from Z=58 to Z=150, and the frame's lower
    // edge meets the ground near Z=80. The golden bank right of the pool
    // (X=-66..-34, Z=80..160) carries the plants; nothing is placed in crust.
    placeBank(Ventifact, -46., 80., 1.9f, .45f, .66f);
    placeBank(Ventifact, -60., 124., 2.1f, 1.82f, .64f);
    placeBank(Ventifact, -56., 156., 2.0f, .95f, .66f);

    rosBank(-48., 96., 7, 4.6f, 3.4f, 301u);
    rosBank(-56., 118., 6, 4.2f, 3.2f, 323u);
    rosBank(-40., 84., 6, 4.4f, 3.3f, 345u);
    rosBank(-58., 140., 6, 4.4f, 3.2f, 389u);

    placeBank(Columnar, -44., 104., 3.10f, .70f, .66f);
    placeBank(Columnar, -60., 132., 3.20f, 3.80f, .66f);
    placeBank(Columnar, -52., 150., 2.80f, 2.15f, .64f);

    placeBank(ThornTree, -64., 90., 2.70f, .42f, .66f);
    placeBank(ThornTree, -62., 160., 2.80f, 2.30f, .66f);
    placeBank(Caudex, -36., 122., 2.50f, 1.10f, .66f);

    dryBank(BarrelSucculent, -42., 88., 2.90f, .35f);
    dryBank(BarrelSucculent, -54., 110., 3.00f, 2.40f);
    dryBank(BarrelSucculent, -58., 146., 2.90f, 4.10f);
    dryBank(Saltbush, -62., 104., 2.60f, 1.20f);
    dryBank(Saltbush, -34., 96., 2.70f, 3.05f);
    dryBank(Saltbush, -50., 136., 2.60f, .60f);

    // Tasteful natural-scale Batch B desert fauna accents on the golden sand bank
    // (strictly gated off evaporite crust & brine pool via placeDrylandFauna).
    {
      double fe = 0., fn = 0.;
      if (findSandBank(-38., 108., fe, fn))
        placeDrylandFauna(DuneSkimmer, fe, fn, 1.05f, float(yaw0 + 1.25), .76f,
                          desert_fauna::FaunaController::Mode::Ground, 2.4f, 0.65f, true);
      if (findSandBank(-46., 128., fe, fn))
        placeDrylandFauna(DuneBurrower, fe, fn, 1.05f, float(yaw0 + 2.15), .76f,
                          desert_fauna::FaunaController::Mode::Ground, 1.8f, 1.40f, true);
    }
  }

  // Curated Desert Fauna Stage 2 Hero Showcase (`desert-fauna-hero` & `desert-sand-tracks`):
  // Clean sunlit sandy erg trough & salt-pan rim at EN ≈ (-838, -2148) with
  // sweeping golden wind-rippled dunes right behind and the stratified mesa
  // arch in the distance! Showcases ALL 4 rigged Point-Skeleton S2 species:
  //   * Pair of Erg Sand-Striders (DesertOryx) striding/alert along the trough
  //   * Canyon Frilled Monitor (CanyonLizard) scrambling & throat-bobbing on
  //     warm sand beside a foreground sandstone ventifact boulder
  //   * Nimble Dune Kit-Fox (DuneFox) trotting alertly on the leeward dune
  //   * Thermal Desert Raptor (DesertRaptor) banking overhead on wide wings
  //     + a second raptor circling high above the midground yardang arch!
  void desertFaunaHero() {
    placeExact(YardangArch, -982., -2135., 2.35f, -.88f, .55f, true, true);
    placeExact(MesaOutcrop, -1018., -2172., 2.55f, .95f, .45f, true, true);
    placeExact(HoodooSpire, -974., -2186., 1.85f, 1.40f, .50f, true, true);
    placeExact(Ventifact, -844.2, -2146.5, 0.72f, 1.15f, .72f, true);
    placeFauna(Oryx, -840.2, -2145.6, 1.08f, -0.78f,
               desert_fauna::FaunaController::Mode::Ground, 2.2f, 0.45f);
    placeFauna(Oryx, -842.8, -2143.4, 0.98f, -1.12f,
               desert_fauna::FaunaController::Mode::Ground, 2.0f, 2.15f);
    placeFauna(Lizard, -841.4, -2149.2, 1.18f, -0.95f,
               desert_fauna::FaunaController::Mode::Ground, 1.4f, 0.30f);
    placeFauna(Fox, -836.6, -2147.8, 1.15f, -2.05f,
               desert_fauna::FaunaController::Mode::Ground, 2.0f, 0.85f);
    // Low sunlit hero raptor soaring gracefully right across the desert-fauna-hero sky!
    placeSoaringRaptor(-844.0, -2139.0, 1.22f, 4.4f, 4.6f, 5.2f, 0.42f, 0.95f);
    // High mesa thermal raptor circling above the broadside yardang arch
    placeSoaringRaptor(-965.0, -2130.0, 1.35f, 22.0f, 18.0f, 22.0f, 0.24f, 2.30f);
    // Additional Oryx pair grazing along the nearby salt-pan margin
    placeFauna(Oryx, -878.0, -2156.0, 1.05f, 0.85f,
               desert_fauna::FaunaController::Mode::Ground, 3.0f, 1.40f);
    placeFauna(Oryx, -882.5, -2152.5, 0.96f, 1.15f,
               desert_fauna::FaunaController::Mode::Ground, 3.0f, 3.20f);
  }

  // Curated Batch B Desert Fauna Showcase (`desert-batchb-fauna-hero` &
  // 4-species close-up inspection views) on a sunlit flat sandy erg bench
  // around EN = (-780, -2148), clear of `desert-fauna-hero`:
  //   * Armored Dune Burrower (quadruped stride/forage)
  //   * Carapace Sand Beetle (6-leg alternating tripod skitter)
  //   * Dune Strider Skimmer (agile loping stride & tail counterbalance)
  //   * Sun-Crested Desert Reptile (warm-bench bask & splayed-leg dart)
  void desertBatchBFaunaHero() {
    // Low sandstone accent boulders behind the bench (well clear of fauna feet)
    placeExact(Ventifact, -786.5, -2142.0, 0.95f, 0.85f, .72f, true);
    placeExact(BarrelSucculent, -784.2, -2141.5, 0.95f, 1.60f, .70f, true);
    placeExact(Saltbush, -774.0, -2142.5, 1.05f, 2.35f, .70f, true);

    // 1. Armored Dune Burrower — 3/4 side profile in active grounded stride
    placeFauna(DuneBurrower, -782.4, -2147.8, 1.00f, -0.82f,
               desert_fauna::FaunaController::Mode::Ground, 0.0f, 0.45f);
    // 2. Dune Strider Skimmer — sunlit 3/4 profile loping along the dune shoulder
    placeFauna(DuneSkimmer, -778.0, -2146.2, 1.00f, -1.05f,
               desert_fauna::FaunaController::Mode::Ground, 0.0f, 0.35f);
    // 3. Sun-Crested Desert Reptile — basking & darting on warm bench sand
    placeFauna(SunCrestedReptile, -780.6, -2149.4, 1.00f, -0.92f,
               desert_fauna::FaunaController::Mode::Ground, 0.0f, 0.55f);
    // 4. Carapace Sand Beetle — crisp tripod skitter on sunlit sand apron
    placeFauna(SandBeetle, -777.2, -2149.6, 1.00f, -0.85f,
               desert_fauna::FaunaController::Mode::Ground, 0.0f, 0.25f);
    // Second beetle companion nearby
    placeFauna(SandBeetle, -776.92, -2149.32, 1.05f, -1.35f,
               desert_fauna::FaunaController::Mode::Ground, 0.0f, 2.10f);
  }

  // Hero Evaporite Salt-Pan habitat for `desert-evaporite` / `desert-evaporite-pan`
  // & `planet-desert` (EN=(-4042, -2034), yaw=-2.06). Elevated aerial vantage across
  // layered sinuous golden-amber barchan dunes, broad sunlit white shattered
  // evaporite pan with luminous turquoise brine pools in lower-right foreground,
  // and distant flat-topped pale stratified mesas spanning the upper ~20% horizon.
  void evaporitePanHero() {
    constexpr double ce = -4042., cn = -2034., yaw0 = -2.06;
    const double fx = std::sin(yaw0), fz = std::cos(yaw0);
    const double rx = fz, rz = -fx;
    auto en = [&](double lx, double lz) {
      return std::pair<double, double>{ce + fx * lz + rx * lx,
                                       cn + fz * lz + rz * lx};
    };
    auto findShore = [&](double lx, double lz, double &oe, double &on) {
      auto [e0, n0] = en(lx, lz);
      for (int ring = 0; ring <= 8; ++ring) {
        double r = ring * 4.0;
        int steps = ring == 0 ? 1 : 12;
        for (int s = 0; s < steps; ++s) {
          double a = s * (6.283185 / steps);
          double e = e0 + std::cos(a) * r, n = n0 + std::sin(a) * r;
          Axis d = chart.at(e, n);
          auto g = land.terrain.ground({d.x, d.y, d.z}, 1.f);
          if (g.cover.z <= .12f && g.cover.x >= .45f && g.cover.y < .14f) {
            oe = e; on = n;
            return true;
          }
        }
      }
      return false;
    };
    auto placeShore = [&](Species kind, double lx, double lz, float scale,
                          float yaw, float maxSlope = .64f) {
      double e = 0., n = 0.;
      if (!findShore(lx, lz, e, n)) return false;
      return placeExact(kind, e, n, scale, yaw, maxSlope, true);
    };
    auto rosShore = [&](double lx, double lz, int count, float sp, float sc, unsigned s) {
      double e = 0., n = 0.;
      if (!findShore(lx, lz, e, n)) return;
      rosetteCluster(e, n, count, sp, sc, s);
    };
    auto fulgShore = [&](double lx, double lz, int count, float sp, float sc, unsigned s) {
      double e = 0., n = 0.;
      if (!findShore(lx, lz, e, n)) return;
      fulguriteGroup(e, n, count, sp, sc, s);
    };

    // Sparse dryland flora, weathered boulders & golden fulgurite accents on
    // the golden sand margins around the crust (which spans X=+5..+170,
    // Z=120..320): the sunlit right bank (X=+174..+200), the far bank beyond
    // Z=340 and the shaded left shore under the dune (X<=0). None on crust.
    fulgShore(-4., 150., 3, 2.4f, 2.6f, 1101u);
    fulgShore(184., 170., 3, 2.4f, 2.6f, 1117u);
    fulgShore(70., 345., 2, 2.0f, 2.4f, 1131u);

    placeShore(Ventifact, 182., 132., 2.6f, .45f, .62f);
    placeShore(Ventifact, 186., 222., 2.8f, 1.82f, .62f);
    placeShore(Ventifact, 120., 342., 2.7f, 2.65f, .62f);
    placeShore(Ventifact, -6., 196., 2.5f, .95f, .62f);

    rosShore(180., 150., 6, 4.2f, 4.42f, 1301u);
    rosShore(184., 204., 6, 4.4f, 4.29f, 1323u);
    rosShore(150., 338., 7, 4.6f, 4.16f, 1345u);
    rosShore(40., 348., 6, 4.4f, 4.03f, 1367u);
    rosShore(-2., 170., 5, 4.0f, 3.90f, 1389u);

    // Saltbush scrub & barrel succulents on the golden dune fringe only; the
    // stricter drylandSite() gate keeps them off the white crust entirely.
    auto dryShore = [&](Species kind, double lx, double lz, float scale, float yaw) {
      double e = 0., n = 0.;
      if (findShore(lx, lz, e, n))
        placeDryland(kind, e, n, scale, yaw, .62f, true, true);
    };
    dryShore(Saltbush, 186., 164., 3.77f, .85f);
    dryShore(Saltbush, 180., 246., 3.90f, 2.70f);
    dryShore(Saltbush, 96., 344., 3.77f, 4.40f);
    dryShore(Saltbush, -4., 230., 3.38f, 1.10f);
    dryShore(BarrelSucculent, 178., 182., 3.64f, 1.55f);
    dryShore(BarrelSucculent, 132., 350., 3.64f, 3.35f);
    dryShore(BarrelSucculent, 60., 340., 3.38f, .40f);
    placeShore(ThornTree, 190., 196., 3.12f, 2.10f, .62f);
    placeShore(Columnar, 176., 236., 3.12f, .90f, .62f);
    placeShore(ThornTree, 110., 352., 2.99f, .30f, .62f);

    // Subtle natural-scale Dune Strider Skimmer on the distant golden right sand
    // fringe (strictly off the bare white salt pan & turquoise brine pools).
    {
      double fe = 0., fn = 0.;
      if (findShore(182., 212., fe, fn))
        placeDrylandFauna(DuneSkimmer, fe, fn, 1.05f, float(yaw0 + 1.45), .76f,
                          desert_fauna::FaunaController::Mode::Ground, 2.6f, 1.25f, true);
    }
  }

  // Hero Haboob Canyon habitat covering BOTH `planet-dust` and `desert-haboob-canyon`!
  // The camera at c.at(-82, 422) looks straight down +Z across wind-rippled
  // dunes at the haboob wall. Stratified sandstone cliffs frame the corridor on
  // both sides: a towering massif 270-330 m out at bearings -40..-20 degrees
  // and a lower buttress line with twin hoodoo spires 300-420 m out at
  // +18..+40 degrees. A sheltered rocky bench 80-125 m out at +22..+38
  // degrees holds the dryland flora pocket in clear view.
  void haboobCanyonHero() {
    // --- 1. Left canyon mesa: broad, flat-topped overhanging sandstone caprock
    // massif with vertical fracture joints, layered ledges, and a massive dark
    // tumbled talus boulder ramp cascading onto the canyon floor. ---
    const float leftBaseH = land.elevation(chart.at(-252., 690.));
    const float leftWallTop = leftBaseH + 62.f;
    // Broad, tightly-interlocked vertical-fractured sandstone cliff pillars
    // spanning the entire massif width at cohesive wall height so every upper
    // caprock block rests solidly on sandstone rock (zero floating disc edges!).
    placeMonument(MesaOutcrop, -318., 700., 10.2f, {1.56f, .76f, 1.42f}, 2.05f, leftBaseH - 6.f, true, 0.f, 0.f, true);
    placeMonument(MesaOutcrop, -284., 686., 10.4f, {1.54f, .75f, 1.40f}, .52f,  leftBaseH - 5.f, true, 0.f, 0.f, true);
    placeMonument(MesaOutcrop, -250., 678., 10.2f, {1.50f, .74f, 1.38f}, 1.48f, leftBaseH - 5.f, true, 0.f, 0.f, true);
    placeMonument(MesaOutcrop, -220., 686., 10.0f, {1.48f, .72f, 1.36f}, 2.35f, leftBaseH - 5.f, true, 0.f, 0.f, true);
    placeMonument(MesaOutcrop, -198., 698., 9.4f,  {1.38f, .68f, 1.30f}, .92f,  leftBaseH - 6.f, true, 0.f, 0.f, true);
    placeMonument(MesaOutcrop, -236., 716., 9.8f,  {1.48f, .72f, 1.36f}, 3.15f, leftBaseH - 6.f, true, 0.f, 0.f, true);
    // Grounded, deeply-embedded dark basalt caprock blocks crowning the flat
    // tabletop rim: sunk well into the sandstone cliff tops so their base skirt
    // stays 100% hidden inside solid rock (zero saucer overhangs or sky gaps!).
    placeMonument(Ventifact, -316., 696., 17.5f, {1.42f, .64f, 1.36f}, .45f,  leftWallTop - 14.f, true, .02f, -.03f, false);
    placeMonument(Ventifact, -282., 686., 17.2f, {1.40f, .62f, 1.34f}, 1.95f, leftWallTop - 15.f, true, -.02f, .02f, false);
    placeMonument(Ventifact, -250., 680., 16.8f, {1.38f, .60f, 1.32f}, 3.35f, leftWallTop - 16.f, true, .02f, -.02f, false);
    placeMonument(Ventifact, -222., 688., 15.2f, {1.32f, .58f, 1.28f}, 4.85f, leftWallTop - 18.f, true, -.02f, .03f, false);
    placeMonument(Ventifact, -204., 698., 12.6f, {1.22f, .54f, 1.22f}, 1.20f, leftWallTop - 22.f, true, .03f, -.03f, false);
    // Dramatic grounded cascading talus rubble cone climbing the visible lower
    // right flank of the left mesa and spilling cleanly onto the canyon dunes.
    placeMonument(Ventifact, -198., 690., 12.6f, {1.36f, .86f, 1.26f}, 1.45f, leftBaseH + 8.f, true, .24f, -.18f);
    placeMonument(Ventifact, -184., 680., 11.0f, {1.34f, .82f, 1.24f}, 2.85f, -1.0f, false, -.18f, .24f);
    placeMonument(Ventifact, -170., 688., 9.6f,  {1.32f, .78f, 1.20f}, 4.10f, -1.0f, false, .16f, .18f);
    placeMonument(Ventifact, -158., 694., 8.0f,  {1.28f, .74f, 1.18f}, .35f,  -1.0f, false, -.15f, -.20f);
    placeMonument(Ventifact, -174., 656., 8.2f,  {1.32f, .74f, 1.20f}, 2.10f, -0.8f, false, .14f, .16f);
    placeMonument(Ventifact, -156., 652., 6.8f,  {1.28f, .70f, 1.16f}, 5.20f, -0.8f, false, -.12f, .14f);
    placeMonument(Ventifact, -140., 670., 6.0f,  {1.25f, .68f, 1.15f}, 3.45f, -0.7f, false, .10f, -.16f);
    placeMonument(MesaOutcrop, -186., 684., 4.6f, {1.45f, .44f, 1.26f}, 1.75f, -1.2f, false, .32f, -.26f, true);
    placeMonument(MesaOutcrop, -166., 692., 4.0f, {1.40f, .42f, 1.22f}, 4.10f, -1.1f, false, -.28f, .30f, true);

    // --- 2. Right canyon wall: broad, flat-topped vertical-fractured sandstone
    // massif with layered caprock ledges + twin eroded stratified pinnacles. ---
    const float rightBaseH = land.elevation(chart.at(162., 735.));
    const float rightWallTop = rightBaseH + 64.f;
    placeMonument(MesaOutcrop, 118., 742., 10.4f, {1.50f, .74f, 1.38f}, 1.35f, rightBaseH - 6.f, true, 0.f, 0.f, true);
    placeMonument(MesaOutcrop, 146., 728., 10.8f, {1.54f, .75f, 1.40f}, 2.55f, rightBaseH - 5.f, true, 0.f, 0.f, true);
    placeMonument(MesaOutcrop, 178., 724., 11.4f, {1.56f, .76f, 1.42f}, .55f,  rightBaseH - 4.f, true, 0.f, 0.f, true);
    placeMonument(MesaOutcrop, 212., 744., 11.8f, {1.58f, .78f, 1.45f}, 3.10f, rightBaseH - 4.f, true, 0.f, 0.f, true);
    placeMonument(MesaOutcrop, 106., 738., 8.8f,  {1.34f, .68f, 1.26f}, .80f,  rightBaseH - 7.f, true, 0.f, 0.f, true);
    // Grounded dark weathered basalt caprock shelves deeply embedded into the
    // right sandstone cliff tops (zero floating saucer overhang on the left corner!).
    placeMonument(Ventifact, 126., 738., 15.6f, {1.34f, .58f, 1.28f}, 2.40f, rightWallTop - 18.f, true, -.02f, .02f, false);
    placeMonument(Ventifact, 154., 726., 17.2f, {1.40f, .60f, 1.34f}, .85f,  rightWallTop - 15.f, true, .02f, -.02f, false);
    placeMonument(Ventifact, 184., 722., 18.0f, {1.42f, .62f, 1.36f}, 4.15f, rightWallTop - 14.f, true, -.02f, .02f, false);
    placeMonument(Ventifact, 216., 738., 18.4f, {1.44f, .62f, 1.38f}, 1.65f, rightWallTop - 13.f, true, .02f, -.02f, false);
    // Twin eroded stratified sandstone pinnacles stepping down cleanly in front
    // of the right massif with weathered talus boulders at their foot.
    placeMonument(MesaOutcrop, 62., 692., 5.6f, {0.98f, .86f, 0.96f}, .40f, -0.5f, false, 0.f, 0.f, true);
    placeMonument(MesaOutcrop, 84., 686., 4.9f, {0.94f, .80f, 0.92f}, 2.15f, -0.5f, false, 0.f, 0.f, true);
    placeMonument(Ventifact, 102., 684., 6.6f, {1.32f, .76f, 1.22f}, .90f, -0.4f, false, .15f, -.12f);
    placeMonument(Ventifact, 126., 692., 7.2f, {1.36f, .78f, 1.24f}, 2.40f, -0.4f, false, -.14f, .18f);
    placeMonument(Ventifact, 78., 676., 4.6f,  {1.25f, .70f, 1.15f}, 4.50f, -0.3f, false, .12f, .14f);

    // --- 3. Sheltered rocky right bench with the dryland flora pocket ---
    placeExact(Ventifact, -10., 545., 2.2f, 1.90f, .55f, true);
    placeExact(Ventifact, -24., 538., 1.8f, .90f, .60f, true);
    placeExact(Ventifact, 8., 526., 1.7f, 3.40f, .60f, true);
    placeExact(Ventifact, -48., 512., 1.4f, 5.00f, .60f, true);
    placeExact(ThornTree, -30., 530., 2.65f, .75f, .62f, true);
    placeExact(ThornTree, -6., 536., 2.35f, 2.65f, .62f, true);
    placeExact(Columnar, -40., 507., 2.40f, 1.35f, .68f, true);
    placeExact(Columnar, -14., 522., 2.25f, 3.90f, .68f, true);
    placeExact(Caudex, -24., 514., 2.10f, 2.15f, .68f, true);
    rosetteCluster(-34., 498., 7, 3.4f, 2.50f, 2001u);
    rosetteCluster(-18., 508., 6, 3.4f, 2.35f, 2029u);
    rosetteCluster(-2., 520., 6, 3.8f, 2.28f, 2057u);
    fulguriteGroup(-44., 520., 3, 1.8f, 1.55f, 2101u);
    placeDryland(BarrelSucculent, -27., 493., 2.20f, 2.60f, .68f, true, true);
    placeDryland(BarrelSucculent, -8., 512., 2.05f, .95f, .68f, true, true);
    placeDryland(Saltbush, -42., 491., 2.15f, 1.75f, .62f, true, true);
    placeDryland(Saltbush, 4., 530., 2.00f, 4.25f, .62f, true, true);

    // Haboob canyon fauna: Dune Kit-Fox hunkered in the boulder lee during the storm,
    // Erg Sand-Strider bracing at the bench margin, plus Batch B Armored Dune Burrower
    // & Sun-Crested Desert Reptile on the sheltered dryland rocky bench.
    placeFauna(Fox, -20., 500., 1.12f, 2.2f,
               desert_fauna::FaunaController::Mode::Ground, 1.5f, 0.5f);
    placeFauna(Oryx, -2., 506., 1.04f, 1.8f,
               desert_fauna::FaunaController::Mode::Ground, 2.5f, 1.9f);
    placeDrylandFauna(DuneBurrower, -14., 498., 1.02f, 2.5f, .72f,
                      desert_fauna::FaunaController::Mode::Ground, 1.6f, 0.85f, true);
    placeDrylandFauna(SunCrestedReptile, -31., 504., 1.05f, 1.4f, .68f,
                      desert_fauna::FaunaController::Mode::Ground, 1.2f, 1.70f, true);
    placeSoaringRaptor(-40., 620., 1.30f, 46.f, 20.f, 24.f, 0.28f, 1.1f);
  }

  // Ecological wild procedural cell scatter across the entire Glass Dune Sea & Outback.
  // Evaluates terrain cover (sand / cliff / salt) and slope to spawn authentic
  // multi-species colonies everywhere the player flies, walks, or rides!
  void wildCell(double halfSpan) {
    // Pick 4 ecological anchor colonies inside this cell.
    for (int k = 0; k < 4; ++k) {
      unsigned base = unsigned(k) * 37u + 10u;
      double cx = (roll(base + 1u) * 2. - 1.) * halfSpan * .82;
      double cz = (roll(base + 2u) * 2. - 1.) * halfSpan * .82;
      Axis d = chart.at(cx, cz);
      auto g = land.terrain.ground({d.x, d.y, d.z}, 1.f);
      if (g.h < 6.f)
        continue;
      float yaw = roll(base + 3u) * 6.283185f;
      float sand = g.cover.x, cliff = g.cover.y, salt = g.cover.z;

      if (salt > .38f && cliff < .25f) {
        // Evaporite salt pan & shoreline guild: salt crystals, fulgurites,
        // ventifacts, and perimeter crimson-edge rosettes.
        saltCrystalGroup(cx, cz, 3, 4.5f, .95f + .55f * roll(base + 4u), base + 100u);
        if (roll(base + 5u) < .65f)
          fulguriteGroup(cx + 4.5, cz - 3.5, 2, 2.8f, 1.15f + .50f * roll(base + 6u), base + 120u);
        if (roll(base + 7u) < .55f)
          placeExact(Ventifact, cx - 5., cz + 4., .95f + .60f * roll(base + 8u), yaw, .68f);
        if (roll(base + 9u) < .60f)
          rosetteCluster(cx + 6., cz + 5., 4, 4.2f, 1.05f + .35f * roll(base + 10u), base + 140u);
      } else if (cliff > .22f || (sand < .45f && salt < .35f)) {
        // Mesa toe / rocky canyon / talus guild: basalt outcrops, hoodoo spires,
        // rare yardang arches, ventifact boulders, thorn trees & bottle-trunk caudexes.
        float r = roll(base + 11u);
        if (r < .16f)
          placeExact(YardangArch, cx, cz, 1.35f + 1.25f * roll(base + 12u), yaw, .52f);
        else if (r < .48f)
          placeExact(HoodooSpire, cx, cz, 1.25f + 1.35f * roll(base + 12u), yaw, .52f);
        else
          placeExact(MesaOutcrop, cx, cz, 1.35f + 1.55f * roll(base + 12u), yaw, .50f);
        placeExact(Ventifact, cx + 6.5, cz - 5.0, 1.10f + .65f * roll(base + 13u), yaw + 1.4f, .60f);
        if (roll(base + 14u) < .72f)
          placeExact(ThornTree, cx - 7.0, cz + 4.5, .95f + .45f * roll(base + 15u), yaw + 2.3f, .65f);
        if (roll(base + 16u) < .65f)
          placeExact(Caudex, cx + 4.0, cz + 6.5, .95f + .40f * roll(base + 17u), yaw + .7f, .68f);
        rosetteCluster(cx - 4.5, cz - 5.5, 4, 4.5f, 1.05f, base + 160u);
        // Canyon benches & rocky slopes: barrel succulents in the lee of the
        // outcrop, saltbush where the talus meets sand.
        if (roll(base + 23u) < .60f)
          placeDryland(BarrelSucculent, cx - 6.0, cz - 1.5,
                       .90f + .40f * roll(base + 24u), yaw + 3.1f, .70f);
        if (roll(base + 25u) < .45f)
          placeDryland(Saltbush, cx + 7.5, cz + 2.5,
                       .85f + .40f * roll(base + 26u), yaw + 4.4f, .74f);
      } else {
        // Interdune swales & sheltered erg margins: only populate gentle flats
        // (maxSlopeCos >= .88) so open sweeping dune flanks stay clean and natural!
        float r = roll(base + 18u);
        if (r < .35f) {
          placeExact(Columnar, cx, cz, .95f + .45f * roll(base + 19u), yaw, .88f);
          rosetteCluster(cx + 3.2, cz - 2.4, 4, 3.8f, 1.05f + .35f * roll(base + 20u), base + 180u);
          if (roll(base + 21u) < .55f)
            placeExact(Caudex, cx - 4.2, cz + 2.8, .92f + .35f * roll(base + 22u), yaw + 1.9f, .88f);
          if (roll(base + 27u) < .50f)
            placeDryland(BarrelSucculent, cx + 5.0, cz + 3.5,
                         .85f + .35f * roll(base + 28u), yaw + 2.6f, .88f);
        } else if (r < .68f) {
          placeExact(ThornTree, cx, cz, .92f + .42f * roll(base + 19u), yaw, .88f);
          placeExact(Ventifact, cx + 4.5, cz + 2.5, .90f + .45f * roll(base + 20u), yaw + 1.1f, .86f);
          rosetteCluster(cx - 3.5, cz - 3.0, 3, 3.6f, 1.0f, base + 200u);
          // Saltbush fringes the sheltered swale behind the thorn tree.
          placeDryland(Saltbush, cx - 5.5, cz + 4.0, .90f + .40f * roll(base + 29u),
                       yaw + 3.7f, .88f);
          if (roll(base + 30u) < .45f)
            placeDryland(Saltbush, cx + 6.0, cz - 4.5, .80f + .35f * roll(base + 31u),
                         yaw + 5.1f, .88f);
        } else {
          placeExact(Ventifact, cx, cz, 1.00f + .55f * roll(base + 19u), yaw, .88f);
          if (roll(base + 21u) < .65f)
            fulguriteGroup(cx + 3.0, cz - 2.0, 2, 2.4f, 1.15f + .45f * roll(base + 22u), base + 220u);
          rosetteCluster(cx - 2.8, cz + 3.2, 4, 4.0f, 1.05f, base + 240u);
        }
      }
    }

    // Procedural wild Desert Point-Skeleton S2 fauna across the Glass Dune Sea!
    // Strictly gated by drylandFaunaGround() so zero ground fauna ever spawn on
    // evaporite salt crust, brine lagoons, underwater, or inside boulders.
    float fRoll = roll(701u);
    double fx = (roll(702u) * 2. - 1.) * halfSpan * 0.65;
    double fz = (roll(703u) * 2. - 1.) * halfSpan * 0.65;
    Axis fd = chart.at(fx, fz);
    auto fg = land.terrain.ground({fd.x, fd.y, fd.z}, 1.f);
    if (fg.h > 8.f) {
      float fyaw = roll(704u) * 6.283185f;
      if (fRoll >= 0.84f) {
        placeSoaringRaptor(fx, fz, 1.18f + 0.22f * roll(705u),
                           14.f + 16.f * roll(706u), 14.f, 18.f, 0.28f);
      } else if (drylandFaunaGround(fg.cover.x, fg.cover.y, fg.cover.z, fg.h)) {
        if (fRoll < 0.28f) {
          placeDrylandFauna(Oryx, fx, fz, 0.96f + 0.16f * roll(705u), fyaw, .80f,
                            desert_fauna::FaunaController::Mode::Ground, 3.5f);
          if (roll(706u) < 0.60f)
            placeDrylandFauna(Oryx, fx + 3.4, fz - 2.2, 0.92f + 0.14f * roll(707u),
                              fyaw + 0.25f, .80f,
                              desert_fauna::FaunaController::Mode::Ground, 3.5f);
        } else if (fRoll < 0.54f) {
          placeDrylandFauna(Fox, fx, fz, 1.02f + 0.14f * roll(705u), fyaw, .78f,
                            desert_fauna::FaunaController::Mode::Ground, 2.8f);
        } else {
          placeDrylandFauna(Lizard, fx, fz, 1.00f + 0.20f * roll(705u), fyaw, .72f,
                            desert_fauna::FaunaController::Mode::Ground, 1.8f);
        }
      }
    }

    // Organic deterministic wild Batch B cooked-mesh desert fauna across erg
    // sand banks, rocky canyon benches, and interdune swales (strictly dryland).
    for (int slot = 0; slot < 2; ++slot) {
      unsigned bBase = 740u + unsigned(slot) * 29u;
      double bx = (roll(bBase + 1u) * 2. - 1.) * halfSpan * 0.72;
      double bz = (roll(bBase + 2u) * 2. - 1.) * halfSpan * 0.72;
      Axis bd = chart.at(bx, bz);
      auto bg = land.terrain.ground({bd.x, bd.y, bd.z}, 1.f);
      if (!drylandFaunaGround(bg.cover.x, bg.cover.y, bg.cover.z, bg.h))
        continue;
      float byaw = roll(bBase + 3u) * 6.283185f;
      float br = roll(bBase + 4u);
      bool rockyBench = bg.cover.y >= 0.22f;
      if (rockyBench) {
        if (br < 0.58f) {
          placeDrylandFauna(SunCrestedReptile, bx, bz, 0.92f + 0.22f * roll(bBase + 5u),
                            byaw, .72f, desert_fauna::FaunaController::Mode::Ground, 1.6f);
        } else {
          placeDrylandFauna(DuneBurrower, bx, bz, 0.94f + 0.18f * roll(bBase + 5u),
                            byaw, .78f, desert_fauna::FaunaController::Mode::Ground, 2.2f);
        }
      } else {
        // Golden erg sand banks & interdune swales
        if (br < 0.34f) {
          placeDrylandFauna(DuneSkimmer, bx, bz, 0.95f + 0.16f * roll(bBase + 5u),
                            byaw, .82f, desert_fauna::FaunaController::Mode::Ground, 3.4f);
          if (roll(bBase + 6u) < 0.45f)
            placeDrylandFauna(DuneSkimmer, bx + 2.8, bz - 2.1,
                              0.90f + 0.14f * roll(bBase + 7u), byaw + 0.3f, .82f,
                              desert_fauna::FaunaController::Mode::Ground, 3.4f);
        } else if (br < 0.64f) {
          placeDrylandFauna(DuneBurrower, bx, bz, 0.94f + 0.18f * roll(bBase + 5u),
                            byaw, .80f, desert_fauna::FaunaController::Mode::Ground, 2.4f);
        } else if (br < 0.86f) {
          // Small skittering desert scarab/sand-beetle accents on dune flanks
          int nBeetles = 1 + (roll(bBase + 6u) < 0.55f ? 1 : 0);
          for (int bi = 0; bi < nBeetles; ++bi) {
            double ox = bx + double(bi) * 0.48 * std::cos(byaw + 1.1f);
            double oz = bz + double(bi) * 0.48 * std::sin(byaw + 1.1f);
            placeDrylandFauna(SandBeetle, ox, oz,
                              1.15f + 0.35f * roll(bBase + 8u + unsigned(bi)),
                              byaw + float(bi) * 0.6f, .76f,
                              desert_fauna::FaunaController::Mode::Ground, 0.9f);
          }
        } else {
          placeDrylandFauna(SunCrestedReptile, bx, bz, 0.95f + 0.18f * roll(bBase + 5u),
                            byaw, .76f, desert_fauna::FaunaController::Mode::Ground, 1.8f);
        }
      }
    }
  }
};

// Shared anchor for the `planet-dust` & `desert-haboob-canyon` hero site.
inline Chart haboobCanyonChart() {
  auto front = dustFront(0.0);
  V3 camDir = unit(front.center + front.wind * .011f);
  V3 camLook = unit(front.wind * -1.f + cross(front.center, front.wind) * .36f);
  V3 lookFlat = unit(camLook - camDir * dot(camLook, camDir));
  // Anchor 620 m ahead of the `planet-dust` camera along the canyon floor.
  Axis anchor = normalized(axis(camDir) + axis(lookFlat) * (620. / radius));
  return Chart::fromFrame(anchor, axis(lookFlat));
}

class Layer {
public:
  // Streaming cell size (regional chart or cube-sphere grid), metres.
  static constexpr double cellSpacing = 128.;

private:
  using Cell = std::pair<int, int>;
  Packages assets{};
  std::future<pbr_asset::PreparedUpload> pending;
  size_t loaded = 0;
  bool loadFailed = false, assetsResident = false, habitatActive = false;

  bool load(bool settle) {
    if (loadFailed)
      return false;
    auto assetsRoot = std::filesystem::path(WORLD_DATA_DIR).parent_path() / "assets";
    while (loaded < Count) {
      auto rk = rigKindFor(Species(loaded));
      if (rk && !creature::isCookedBatchBFauna(*rk)) {
        try {
          auto upload = desert_fauna::buildDesertFaunaUpload(*rk);
          assets[loaded] = std::make_shared<pbr_asset::GpuAsset>(std::move(upload));
        } catch (const std::exception &e) {
          std::fprintf(stderr, "desert fauna disabled: %s\n", e.what());
          loadFailed = true;
          return false;
        }
        ++loaded;
        if (!settle)
          break;
        continue;
      }
      if (!pending.valid()) {
        auto dir = assetsRoot / (loaded == Soarer ? "highlands/cooked" : "desert/cooked");
        auto path = dir / (std::string(names[loaded]) + ".pbrbin");
        pending = std::async(std::launch::async,
                             pbr_asset::PreparedUpload::read, path);
      }
      if (!settle && pending.wait_for(std::chrono::seconds(0)) !=
                         std::future_status::ready)
        return false;
      try {
        auto upload = pending.get();
        if (rk && creature::isCookedBatchBFauna(*rk))
          desert_fauna::bindBatchBPackageSkin(upload.package, *rk);
        assets[loaded] = std::make_shared<pbr_asset::GpuAsset>(std::move(upload));
      } catch (const std::exception &e) {
        std::fprintf(stderr, "desert props disabled: %s\n", e.what());
        loadFailed = true;
        return false;
      }
      ++loaded;
      if (!settle)
        break;
    }
    return loaded == Count;
  }

  std::map<Cell, std::vector<Site>> cells;
  Cell previous{INT_MIN, INT_MIN};
  bool usingRegional = false;
  uint64_t casterRevision = 0, populations = 0;
  uint64_t terrainRevision = 0, outpostRevision = 0;
  struct FaunaSlot {
    size_t instanceIndex = 0;
    Site site{};
    desert_fauna::FaunaController controller;
    // The animal's cell and its place among the cell's sites.
    Cell cell{};
    size_t siteIndex = 0;
    // What this frame's update left for the layer to collect.
    bool awake = false;
    std::vector<desert_fauna::DesertTrackEvent> tracks;
    desert_fauna::DesertAudioSnapshot audio{};
  };
  std::vector<FaunaSlot> faunaSlots;
  std::vector<size_t> updatedFauna;
  size_t awakeCount = 0;
  std::unique_ptr<WorkerPool> faunaPool;
  uint64_t faunaKept = 0, faunaUpdates = 0;
  double lastFaunaTime = -1.e9;
  bool fullWarmUp = true;
  std::vector<desert_fauna::DesertTrackEvent> trackEvents;
  std::vector<desert_fauna::DesertAudioSnapshot> audioSnapshots;

  // True when two populates placed the same animal: every site comes from
  // fixed seeds, so the same animal lands on exactly the same numbers.
  static bool sameAnimal(const Site &a, const Site &b) {
    auto same = [](Axis p, Axis q) { return p.x == q.x && p.y == q.y && p.z == q.z; };
    auto sameV = [](V3 p, V3 q) { return p.x == q.x && p.y == q.y && p.z == q.z; };
    return a.species == b.species && a.faunaMode == b.faunaMode && a.phase == b.phase &&
           a.airborne == b.airborne && a.patrolRadius == b.patrolRadius &&
           a.pose.scale == b.pose.scale && same(a.pose.foot, b.pose.foot) &&
           sameV(a.pose.up, b.pose.up) && sameV(a.pose.back, b.pose.back) &&
           a.soarRadiusX == b.soarRadiusX && a.soarRadiusZ == b.soarRadiusZ &&
           a.soarHeight == b.soarHeight && a.soarSpeed == b.soarSpeed;
  }

  static void assign(PropInstance &inst, const Site &s) {
    float maxAxis = std::max(
        {s.pose.axisScale.x, s.pose.axisScale.y, s.pose.axisScale.z, 1e-4f});
    inst.scale = s.pose.scale * maxAxis;
    inst.customAnchorD = s.pose.foot;
    inst.customUp = s.pose.up * (s.pose.axisScale.y / maxAxis);
    inst.customRight = s.pose.right() * (s.pose.axisScale.x / maxAxis);
    inst.customForward = s.pose.back * (s.pose.axisScale.z / maxAxis);
    inst.dir = normalized(s.pose.foot).render();
    inst.altitude = std::sqrt(inner(s.pose.foot, s.pose.foot)) - radius;
  }

  static bool isSolid(Species s) {
    switch (s) {
    case YardangArch: case HoodooSpire: case MesaOutcrop: case Ventifact:
    case SaltCrystal: case Fulgurite: case ThornTree: case Caudex:
    case Columnar: case BarrelSucculent:
      return true;
    default:
      return false;
    }
  }

  void publishSolids(const Geography &g) const {
    std::vector<solid_props::Solid> solids;
    for (const auto &entry : cells)
      for (const Site &s : entry.second) {
        if (s.airborne || !isSolid(s.species) || !assets[s.species])
          continue;
        if (g.hasOutposts() && g.outpostEcology(normalized(s.pose.foot)).cleared)
          continue;
        const bool wood = s.species == ThornTree || s.species == Caudex;
        solids.push_back(solid_props::make(
            s.pose.foot, s.pose.right(), s.pose.up, s.pose.back, s.pose.scale,
            wood ? solid_props::Surface::Bark : solid_props::Surface::Rock,
            uint16_t(s.species), solid_props::shapeFor(assets[s.species])));
      }
    solid_props::registry().publish(solid_props::Source::Desert, std::move(solids));
  }

public:
  ~Layer() {
    if (loaded)
      solid_props::registry().clear(solid_props::Source::Desert);
  }
  uint64_t obstacleRevision() const { return casterRevision; }
  uint64_t populateCount() const { return populations; }
  size_t activeFaunaCount() const { return faunaSlots.size(); }
  // Animals stepped in the last prepare, animals stepped so far, and animals
  // that kept their rig over a populate (tests and profiling).
  size_t awakeFaunaCount() const { return awakeCount; }
  uint64_t faunaUpdateCount() const { return faunaUpdates; }
  uint64_t faunaKeptCount() const { return faunaKept; }

  // Warm-up ticks a frame for an animal that comes into reach while the
  // observer travels.
  static constexpr int streamedWarmTicks = 6;
  // Ground the observer may cover while such an animal warms up.
  static constexpr float faunaReachMarginM = 12.f;
  // How near the observer an animal must be to change anything in the frame.
  // PropRenderer draws a desert instance out to `drawDistanceM` from the
  // centre of its bounds (230 bound radii, at least 140 m, when it is 0).
  // Its tracks upload within 160 m of the eye and it is heard within 165 m.
  // Past all of those, plus its own size and the margin, it can rest.
  static float faunaReachM(float boundRadiusM, float drawDistanceM = 0.f) {
    float drawn = drawDistanceM > 0.f ? drawDistanceM
                                      : std::clamp(230.f * boundRadiusM, 140.f, 3000.f);
    return std::max(drawn, 165.f) + boundRadiusM + faunaReachMarginM;
  }
  // Every placed site in the active cells (tests and tools).
  template <class F> void forEachSite(F &&f) const {
    for (const auto &entry : cells)
      for (const Site &s : entry.second)
        f(s);
  }

  void contributeAudio(const Axis &eyeD, const Axis &rightDir, double /*time*/,
                       bool submerged, FaunaAudioCue &cue) const {
    if (submerged || !habitatActive || audioSnapshots.empty())
      return;
    for (const auto &sn : audioSnapshots) {
      Axis delta = sn.worldPos - eyeD;
      double dist2 = inner(delta, delta);
      if (dist2 > 165.0 * 165.0)
        continue;
      float dist = float(std::sqrt(dist2));
      float pan = float(inner(delta, rightDir) / std::max(0.1, double(dist)));
      cue.addDesertSpecies(int(sn.kind), sn.level, std::clamp(pan, -1.f, 1.f),
                           dist, sn.gaitRate, sn.haboobHunker);
    }
  }

  static bool inAridProvince(Axis d, const Geography &g, bool active = false) {
    return g.sample(d.render()).dry > (active ? .44f : .52f);
  }

  static bool inRange(Axis d, double agl, const Geography &g,
                      bool active = false) {
    if (!inAridProvince(d, g, active))
      return false;
    float elev = g.elevation(d);
    if (active)
      return agl >= -5. && agl < 1150. && elev > 2.f;
    return agl >= -1. && agl < 980. && elev > 4.f;
  }

  void prepare(const RenderFrame &frame, double agl, const Geography &g,
               const PlanetVoxels &voxels, PropRenderer &renderer,
               bool settle, const Axis *observerD = nullptr,
               const V3 *observerVel = nullptr, float haboobIntensity = 0.f,
               shore_tracks::TrackSystem *tracks = nullptr) {
    Axis d = normalized(frame.eyeD);
    auto &instances = renderer.desertInstances();
    assetsResident = inAridProvince(d, g, assetsResident) && agl < 4500.;
    habitatActive = !loadFailed && assetsResident &&
                    inRange(d, agl, g, habitatActive);
    if (!habitatActive) {
      if (!instances.empty() || !cells.empty()) {
        ++casterRevision;
        instances.clear();
        cells.clear();
        faunaSlots.clear();
        audioSnapshots.clear();
        previous = {INT_MIN, INT_MIN};
        solid_props::registry().clear(solid_props::Source::Desert);
      }
      if (!assetsResident && (loaded || pending.valid())) {
        if (pending.valid()) {
          if (pending.wait_for(std::chrono::seconds(0)) !=
              std::future_status::ready)
            return;
          try {
            (void)pending.get();
          } catch (...) {
          }
          pending = {};
        }
        loaded = 0;
        assets = {};
      }
      return;
    }

    if (loaded < Count && !load(settle))
      return;

    // Near desertRegion() the wild cells sit on the fixed regional chart. Away
    // from it (the eastern haboob canyon and every other arid province) they
    // sit on the fixed cube-sphere grid, so the layout never depends on where
    // the observer entered the desert.
    Chart region = Chart::regional();
    double distToRegional = std::sqrt(inner(d - region.up, d - region.up)) * radius;
    bool useRegional = distToRegional < (usingRegional ? 25500. : 25000.);
    if (useRegional != usingRegional) {
      usingRegional = useRegional;
      cells.clear();
      previous = {INT_MIN, INT_MIN};
    }
    const int faceCells = world_grid::cellsPerFace(cellSpacing);
    double x = 0., z = 0.;
    Cell cell{};
    if (useRegional) {
      double k = radius / std::max(.1, inner(d, region.up));
      x = k * inner(d, region.right);
      z = k * inner(d, region.ahead);
      cell = {int(std::floor(x / cellSpacing)), int(std::floor(z / cellSpacing))};
      if (previous.first != INT_MIN &&
          world_grid::holdsSquare(previous.first, previous.second, x, z, cellSpacing, 16.))
        cell = previous;
    } else {
      world_grid::Cell held{};
      if (previous.first != INT_MIN)
        held = {previous.first >> 20, previous.first & 0xfffff, previous.second};
      world_grid::Cell c = world_grid::track(held, d, faceCells, .125);
      cell = {(c.face << 20) | c.x, c.y};
    }

    const auto &edits = g.outpostChanges();
    size_t firstChange = edits.history.size();
    if (outpostRevision != edits.revision) {
      while (firstChange && edits.history[firstChange - 1].revision > outpostRevision)
        --firstChange;
      outpostRevision = edits.revision;
    }
    bool nearbyEdit = std::any_of(edits.history.begin() + firstChange, edits.history.end(),
                                  [&](const auto &c) { return c.intersects(d, 4. * cellSpacing); });

    if (cells.empty() || cell != previous || nearbyEdit) {
      ++casterRevision;
      // The observer walked into the next cell: the animals that come into
      // reach are far off and spread their warm-up over a few frames. Any
      // other populate shows its animals fully warmed up at once.
      const bool streamed =
          !cells.empty() && previous.first != INT_MIN &&
          (useRegional ? std::max(std::abs(cell.first - previous.first),
                                  std::abs(cell.second - previous.second)) <= 1
                       : (cell.first >> 20) == (previous.first >> 20) &&
                             std::max(std::abs((cell.first & 0xfffff) -
                                               (previous.first & 0xfffff)),
                                      std::abs(cell.second - previous.second)) <= 1);
      fullWarmUp = !streamed;
      previous = cell;
      std::vector<Cell> wanted;
      auto include = [&](Cell id, Chart c, uint32_t seed,
                         auto &&populate) {
        wanted.push_back(id);
        if (auto found = cells.find(id); found != cells.end()) {
          bool changed = std::any_of(edits.history.begin() + firstChange, edits.history.end(),
                                     [&](const auto &ch) { return ch.intersects(c.up, 220.); });
          if (!changed)
            return;
          cells.erase(found);
        }
        Scatter scatter(g, assets, c, seed);
        populate(scatter);
        cells.emplace(id, std::move(scatter.sites));
      };

      // Wild procedural cells in a 5x5 neighbourhood (~320 m radius around observer).
      if (useRegional) {
        for (int i = cell.first - 2; i <= cell.first + 2; ++i)
          for (int j = cell.second - 2; j <= cell.second + 2; ++j) {
            uint32_t seed = geology::hash(uint32_t(i) * 73856093u ^
                                          uint32_t(j) * 19349663u ^ 0x51a7f3u);
            double cx = (i + .5) * cellSpacing;
            double cz = (j + .5) * cellSpacing;
            // Leave room for the curated showcase habitats and keep open dunes clean.
            if (std::hypot(cx - (-5000.), cz - 260.) < 760. ||
                std::hypot(cx - (-4220.), cz - (-2140.)) < 820. ||
                std::hypot(cx - (-810.), cz - (-2148.)) < 260.)
              continue;
            Chart patch = Chart::localAt(region.at(cx, cz));
            include({i, j}, patch, seed,
                    [](Scatter &s) { s.wildCell(cellSpacing * .5); });
          }
      } else {
        const Axis haboobRoot = haboobCanyonChart().at(0., 520.);
        world_grid::forEachCellNear(d, faceCells, 2.5 * cellSpacing,
                                    [&](const world_grid::Cell &c, Axis centre) {
          if (std::sqrt(inner(centre - haboobRoot, centre - haboobRoot)) * radius < 520.)
            return;
          uint32_t seed = world_grid::seedOf(c, 0x51a7f3u);
          include({(c.face << 20) | c.x, c.y}, Chart::localAt(centre), seed,
                  [](Scatter &s) { s.wildCell(cellSpacing * .5); });
        });
      }

      // Curated showcase habitats activated seamlessly whenever observer is within range!
      if (useRegional) {
        if (std::hypot(x - (-5000.), z - 200.) < 1100.)
          include({INT_MAX, 0}, region, 9103u,
                  [](Scatter &s) { s.ergMesaHero(); });
        if (std::hypot(x - (-4160.), z - (-2100.)) < 1100.)
          include({INT_MAX, 1}, region, 9209u,
                  [](Scatter &s) { s.evaporitePanHero(); });
        if (std::hypot(x - (-840.), z - (-2148.)) < 1100.)
          include({INT_MAX, 3}, region, 9417u,
                  [](Scatter &s) { s.desertFaunaHero(); });
        if (std::hypot(x - (-780.), z - (-2148.)) < 1100.)
          include({INT_MAX, 4}, region, 9521u,
                  [](Scatter &s) { s.desertBatchBFaunaHero(); });
      }
      Chart haboob = haboobCanyonChart();
      if (std::sqrt(inner(d - haboob.up, d - haboob.up)) * radius < 1600.)
        include({INT_MAX, 2}, haboob, 9311u,
                [](Scatter &s) { s.haboobCanyonHero(); });

      for (auto it = cells.begin(); it != cells.end();) {
        if (std::find(wanted.begin(), wanted.end(), it->first) == wanted.end())
          it = cells.erase(it);
        else
          ++it;
      }

      // An animal that is still there keeps its rig and the pose it stands
      // in, so a cell crossing neither restarts its gait nor pays for its
      // warm-up again.
      std::vector<FaunaSlot> oldSlots = std::move(faunaSlots);
      std::vector<PropInstance> oldPoses(oldSlots.size());
      for (size_t i = 0; i < oldSlots.size(); ++i)
        if (oldSlots[i].instanceIndex < instances.size())
          oldPoses[i] = std::move(instances[oldSlots[i].instanceIndex]);
      instances.clear();
      faunaSlots.clear();
      for (const auto &entry : cells)
        for (size_t siteIndex = 0; siteIndex < entry.second.size(); ++siteIndex) {
          const Site &s = entry.second[siteIndex];
          if (!s.airborne && g.hasOutposts() &&
              g.outpostEcology(normalized(s.pose.foot)).cleared)
            continue;
          size_t idx = instances.size();
          auto &inst = instances.emplace_back();
          inst.asset = assets[s.species];
          inst.scale = s.pose.scale;
          inst.useCustomTransform = true;
          inst.parkedVehicle = !s.airborne && !isFauna(s.species);
          inst.windSway = swaysInWind(s.species);
          // A soaring raptor hundreds of metres up casts no crisp shadow; at
          // the far cascade it smeared into a dark streak across the dunes.
          inst.castsShadow = !s.airborne;
          inst.windPhase = s.phase;
          inst.desertSandBank = isSandBanked(s.species);
          inst.desertStrata = s.strataOverride || s.species == YardangArch ||
                              s.species == HoodooSpire || s.species == MesaOutcrop;
          inst.desertCrystal = isCrystal(s.species);
          inst.maxDrawDistance = s.maxDistance;
          inst.woodlandStyle = faunaMaterialStyle(s.species);
          inst.faunaPose = s.airborne ? 7 : 0;
          assign(inst, s);
          if (auto rk = rigKindFor(s.species)) {
            auto kept = std::find_if(oldSlots.begin(), oldSlots.end(), [&](const FaunaSlot &o) {
              return o.cell == entry.first && o.siteIndex == siteIndex &&
                     o.controller.initialized && sameAnimal(o.site, s);
            });
            if (kept != oldSlots.end()) {
              // Its last pose stands until its next update.
              auto &pose = oldPoses[size_t(kept - oldSlots.begin())];
              inst.boneMatrices = std::move(pose.boneMatrices);
              inst.customAnchorD = pose.customAnchorD;
              inst.customUp = pose.customUp;
              inst.customForward = pose.customForward;
              inst.customRight = pose.customRight;
              inst.dir = pose.dir;
              inst.surfaceUp = pose.surfaceUp;
              inst.altitude = pose.altitude;
              kept->instanceIndex = idx;
              kept->site = s;
              faunaSlots.push_back(std::move(*kept));
              kept->controller.initialized = false; // taken
              ++faunaKept;
              continue;
            }
            FaunaSlot slot;
            slot.instanceIndex = idx;
            slot.site = s;
            slot.controller = desert_fauna::FaunaController(*rk, s.faunaMode, s.phase,
                                                            s.patrolRadius);
            slot.cell = entry.first;
            slot.siteIndex = siteIndex;
            slot.controller.soarRadiusX = s.soarRadiusX;
            slot.controller.soarRadiusZ = s.soarRadiusZ;
            slot.controller.soarHeight = s.soarHeight;
            slot.controller.soarSpeed = s.soarSpeed;
            faunaSlots.push_back(std::move(slot));
          }
        }
      terrainRevision = ~voxels.revision();
      publishSolids(g);
      ++populations;
    }

    // Seed deterministic desert sand tracks around the hero erg trough when nearby
    if (tracks && useRegional && std::hypot(x - (-840.), z - (-2148.)) < 260.) {
      uint32_t wSeed = uint32_t(SelectedWorld::get().seed.masterSeed & 0xFFFFFFFFull);
      tracks->ensureDesertTracksSeeded(
          wSeed, region.up, region.right, region.ahead, -840.0, -2148.0,
          [&](Axis dir) -> float { return g.elevation(dir); });
    }

    // Update live Point-Skeleton Stage 2 desert fauna GPU bone palettes,
    // persistent sand dune tracks, and audio snapshots!
    trackEvents.clear();
    audioSnapshots.clear();
    auto groundFn = [&](Axis dir) -> float { return g.elevation(dir); };
    auto sandMaskFn = [&](Axis dir) -> float {
      auto gr = g.terrain.ground({dir.x, dir.y, dir.z}, 1.f);
      float sm = gr.cover.x * (1.f - 0.65f * gr.cover.z);
      return std::clamp(std::max(sm, 0.72f * (1.f - gr.cover.y)), 0.f, 1.f);
    };
    // A scene time that jumps restarts every rig, and that frame shows them
    // warmed up, as a cut does.
    const double faunaDelta = frame.time - lastFaunaTime;
    if (faunaDelta < -0.001 || faunaDelta > 1.5)
      fullWarmUp = true;
    lastFaunaTime = frame.time;
    // From then on only an animal near enough to be drawn, heard or to leave
    // a track the frame can show steps its rig. The rest hold their pose:
    // stepping the whole 5x5 neighbourhood asks the terrain for its height
    // some 14,000 times a frame.
    updatedFauna.clear();
    awakeCount = 0;
    for (size_t k = 0; k < faunaSlots.size(); ++k) {
      auto &slot = faunaSlots[k];
      slot.awake = false;
      slot.tracks.clear();
      if (slot.instanceIndex >= instances.size())
        continue;
      const auto &inst = instances[slot.instanceIndex];
      auto &ctrl = slot.controller;
      const Axis away = inst.customAnchorD - frame.eyeD;
      const float bound = inst.asset ? inst.asset->pkg.radius * inst.scale * 1.25f : 0.f;
      const double reach = double(faunaReachM(bound, inst.maxDrawDistance));
      const bool inReach = slot.site.airborne || inner(away, away) < reach * reach;
      if (!inReach && !fullWarmUp && ctrl.initialized) {
        ctrl.rest(frame.time);
        continue;
      }
      // After a cut every animal is updated and stands warmed up, far ones
      // too: they still cast shadows and leave tracks the observer may walk
      // up to. One that streams in out of reach takes its starting pose and
      // keeps its warm-up for when it comes into reach.
      ctrl.warmBudget = fullWarmUp ? std::numeric_limits<int>::max()
                        : inReach  ? streamedWarmTicks
                                   : 0;
      slot.awake = inReach || fullWarmUp;
      awakeCount += slot.awake;
      updatedFauna.push_back(k);
    }
    fullWarmUp = false;
    faunaUpdates += updatedFauna.size();
    // The animals share nothing they write, so they step side by side.
    if (!faunaPool)
      faunaPool = std::make_unique<WorkerPool>(
          std::min(3u, std::max(1u, std::thread::hardware_concurrency()) - 1u));
    faunaPool->run(updatedFauna.size(), [&](size_t job) {
      auto &slot = faunaSlots[updatedFauna[job]];
      auto &inst = instances[slot.instanceIndex];
      Axis worldFoot = slot.site.pose.foot;
      V3 up = slot.site.pose.up;
      V3 back = slot.site.pose.back;
      slot.audio = {};
      slot.controller.update(frame.time, slot.site.pose.foot, slot.site.pose.up,
                             slot.site.pose.back, slot.site.pose.scale,
                             haboobIntensity, groundFn, sandMaskFn, observerD,
                             observerVel, inst.boneMatrices, worldFoot, up, back,
                             tracks ? &slot.tracks : nullptr, &slot.audio);
      inst.customAnchorD = worldFoot;
      inst.customUp = up;
      inst.customForward = back;
      inst.customRight = unit(cross(up, back));
      inst.dir = normalized(worldFoot).render();
      inst.surfaceUp = up;
      inst.altitude = std::sqrt(inner(worldFoot, worldFoot)) - radius;
    });
    for (size_t k : updatedFauna) {
      const auto &slot = faunaSlots[k];
      if (!slot.awake)
        continue;
      trackEvents.insert(trackEvents.end(), slot.tracks.begin(), slot.tracks.end());
      audioSnapshots.push_back(slot.audio);
    }

    if (tracks && !trackEvents.empty()) {
      for (const auto &ev : trackEvents) {
        Axis n = normalized(ev.worldPos);
        float gH = g.elevation(n);
        switch (ev.kind) {
        case creature::DesertRigKind::DesertOryx:
          tracks->stampDesertSand(ev.worldPos, ev.forward,
                                  shore_tracks::TrackKind::DesertOryxHoof,
                                  0.145f * ev.scale, 0.112f * ev.scale, 1.45f,
                                  gH, ev.sandMask, 0.98f);
          break;
        case creature::DesertRigKind::DuneFox:
          tracks->stampDesertSand(ev.worldPos, ev.forward,
                                  shore_tracks::TrackKind::DuneFoxPaw,
                                  0.100f * ev.scale, 0.080f * ev.scale, 1.38f,
                                  gH, ev.sandMask, 0.96f);
          break;
        case creature::DesertRigKind::CanyonLizard:
          tracks->stampDesertSand(ev.worldPos, ev.forward,
                                  shore_tracks::TrackKind::CanyonLizardTailDrag,
                                  0.21f * ev.scale, 0.14f * ev.scale, 1.32f,
                                  gH, ev.sandMask, 0.94f);
          break;
        case creature::DesertRigKind::ArmoredDuneBurrower:
          tracks->stampDesertSand(ev.worldPos, ev.forward,
                                  shore_tracks::TrackKind::DuneFoxPaw,
                                  0.115f * ev.scale, 0.092f * ev.scale, 1.40f,
                                  gH, ev.sandMask, 0.95f);
          break;
        case creature::DesertRigKind::DuneStriderSkimmer:
          tracks->stampDesertSand(ev.worldPos, ev.forward,
                                  shore_tracks::TrackKind::DesertOryxHoof,
                                  0.105f * ev.scale, 0.082f * ev.scale, 1.40f,
                                  gH, ev.sandMask, 0.96f);
          break;
        case creature::DesertRigKind::SunCrestedDesertReptile:
          tracks->stampDesertSand(ev.worldPos, ev.forward,
                                  shore_tracks::TrackKind::CanyonLizardTailDrag,
                                  0.13f * ev.scale, 0.085f * ev.scale, 1.25f,
                                  gH, ev.sandMask, 0.92f);
          break;
        default:
          break;
        }
      }
    }

    if (terrainRevision != voxels.revision()) {
      terrainRevision = voxels.revision();
      for (auto &inst : instances) {
        Axis site = normalized(inst.anchorD());
        inst.excavated = voxels.disturbedSurface(site);
      }
    }
  }
};

} // namespace planet::desert
