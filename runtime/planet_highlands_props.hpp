#pragma once
#include "asset_paths.hpp"
#include "planet_biosphere.hpp"
#include "planet_highlands_fauna.hpp"
#include "planet_props.hpp"
#include "planet_runner.hpp"
#include "solid_props.hpp"
#include "world_grid.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <vector>

namespace planet::highlands {

enum Species {
  MossHummock,
  BasaltSpire,
  BrineOutcrop,
  CragGrazer,
  CrimsonShrub,
  DeadwoodSnag,
  BasaltButtress,
  FrostRosette,
  TalusCluster,
  SeracArch,
  FrostMarmot,
  KrummholzPine,
  LichenBoulder,
  OchreSedge,
  BasaltLedge,
  ScreeScavenger,
  RidgeSoarer,
  Count
};

constexpr std::array<const char *, Count> names{
    "alpine-thermal-moss-hummock", "basalt-column-spire",
    "brine-bench-mineral-outcrop", "crag-horn-grazer",
    "crimson-alpine-cushion-shrub", "deadwood-krummholz-snag",
    "frost-cleaved-basalt-buttress", "frost-cup-succulent-rosette",
    "frost-shattered-talus-cluster", "glacial-serac-ice-arch",
    "glacier-frost-marmot", "krummholz-alpine-pine",
    "lichen-scree-boulder", "ochre-tussock-sedge-clump",
    "overhanging-basalt-ledge", "scree-burrow-scavenger",
    "thermal-ridge-soarer"};

inline bool isIce(Species s) { return s == SeracArch; }
inline bool isFrostBasalt(Species s) {
  return s == BasaltSpire || s == BasaltButtress || s == TalusCluster ||
         s == BasaltLedge || s == LichenBoulder;
}
inline bool isAlpineFlora(Species s) {
  return s == MossHummock || s == CrimsonShrub || s == FrostRosette ||
         s == KrummholzPine || s == OchreSedge;
}
inline bool isFauna(Species s) {
  return s == CragGrazer || s == FrostMarmot || s == ScreeScavenger ||
         s == RidgeSoarer;
}
inline std::optional<creature::HighlandsRigKind> rigKindFor(Species s) {
  switch (s) {
  case CragGrazer:
    return creature::HighlandsRigKind::CragHornGrazer;
  case RidgeSoarer:
    return creature::HighlandsRigKind::ThermalRidgeSoarer;
  case ScreeScavenger:
    return creature::HighlandsRigKind::ScreeBurrowScavenger;
  case FrostMarmot:
    return creature::HighlandsRigKind::GlacierFrostMarmot;
  default:
    return std::nullopt;
  }
}
inline bool isMonument(Species s) {
  return s == BasaltSpire || s == BasaltButtress || s == BasaltLedge ||
         s == SeracArch || s == BrineOutcrop;
}

struct Chart {
  Axis up, right, ahead;
  Axis at(double x, double z) const {
    return normalized(up + (right * x + ahead * z) * (1. / radius));
  }
  static Chart regional() {
    Axis d = normalized(axis(mountainRegion()));
    Axis e = normalized(wedge({0, 0, 1}, d));
    return {d, e, wedge(d, e)};
  }
  static Chart patch(Axis root, double bearing) {
    FlightFrame frame;
    frame.place(root.render(), 0, {0, 0, 1}, 0);
    frame.look(bearing, 0);
    return {root, frame.starboard(), frame.heading};
  }
};

struct Pose {
  Axis foot{};
  V3 up{}, back{};
  float scale = 1.f;
  V3 right() const { return unit(cross(up, back)); }
};

enum class Support { Ground, Air };

struct Site {
  Species species;
  Pose pose;
  float phase = 0.f;
  Support support = Support::Ground;
  float maxDistance = 0.f;
  float orbitRadius = 35.f;
  float orbitSpeed = 0.11f;
  bool sentinel = false;

  Pose at(double clock) const {
    Pose p = pose;
    if (support == Support::Air) {
      double a = std::remainder(orbitSpeed * clock + phase, 2. * pi);
      V3 x = pose.right(), z = pose.back;
      float rx = orbitRadius, rz = orbitRadius * 1.45f;
      p.foot = pose.foot +
               axis(x * (rx * float(std::sin(a))) +
                    z * (rz * float(std::cos(a))) +
                    pose.up * float(2.8 * std::sin(a * 2.)));
      V3 vel = x * float(rx * std::cos(a)) - z * float(rz * std::sin(a)) +
               pose.up * float(5.6 * std::cos(a * 2.));
      p.back = unit(vel) * -1.f;
      V3 side = unit(cross(pose.up, p.back));
      p.up = unit(cross(p.back, side) +
                  side * float(.22 + .14 * std::cos(2. * a)));
    }
    return p;
  }
};

using Packages = std::array<std::shared_ptr<pbr_asset::GpuAsset>, Count>;

class Grove {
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
    return runner_obstacles::bioPick(seed, stream);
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
  static Axis patchAxis(double x, double z) {
    return normalized(axis(patchDirection(x, z)));
  }
  Pose rooted(Axis d, float yaw, float size, float span,
              float slopeAlign) const {
    Axis x = normalized(chart.right - d * inner(chart.right, d));
    Axis z = wedge(d, x);
    auto rise = [&](Axis tangent) {
      return (land.elevation(normalized(d + tangent * (span / radius))) -
              land.elevation(normalized(d - tangent * (span / radius)))) /
             (2.f * span);
    };
    V3 radial = d.render();
    V3 slopeN = unit(radial - x.render() * rise(x) - z.render() * rise(z));
    V3 up = unit(radial * (1.f - slopeAlign) + slopeN * slopeAlign);
    V3 back = chart.right.render() * std::sin(yaw) +
              chart.ahead.render() * std::cos(yaw);
    back = unit(back - up * dot(up, back));
    return {d * (radius + double(land.elevation(d))), up, back, size};
  }

  // Place a specimen grounded on terrain with configurable slope limits,
  // vertical embedding, and draw distance. Terrestrial fauna enforce strict
  // glacier-ice exclusion and zero vertical sinking because Stage 2 FABRIK
  // grounds each hoof/paw individually to exact terrain height.
  std::optional<Pose> plantDir(Species kind, Axis d, float scale, float yaw,
                               float minUpDot, float slopeAlign,
                               float sinkFactor, float minAlt, float maxAlt,
                               float maxDist, bool checkOverlap = true,
                               bool sentinel = false, bool steepScree = false) {
    if (isFauna(kind) && highlands_fauna::isGlacierIce(d))
      return std::nullopt;
    const auto &pkg = assets[kind]->pkg;
    float halfX = (pkg.boundsHigh.x - pkg.boundsLow.x) * .5f * scale;
    float halfZ = (pkg.boundsHigh.z - pkg.boundsLow.z) * .5f * scale;
    float footprint = std::max(halfX, halfZ);
    if (checkOverlap && clearance(d, footprint * .62f) < 0.f)
      return std::nullopt;
    float alt = land.elevation(d);
    if (alt < minAlt || alt > maxAlt)
      return std::nullopt;
    Pose p = rooted(d, yaw, scale, std::clamp(footprint, .4f, 4.5f), slopeAlign);
    float upDot = dot(p.up, d.render());
    if (upDot < minUpDot)
      return std::nullopt;
    double edgeSink = 0.;
    for (V3 edge : {p.right() * halfX, p.right() * -halfX, p.back * halfZ,
                    p.back * -halfZ}) {
      Axis tip = p.foot + axis(edge), axisTip = normalized(tip);
      edgeSink = std::max(edgeSink,
                          inner(tip, axisTip) - radius - land.elevation(axisTip));
    }
    double maxAllowedSink =
        steepScree ? std::max(24.0, double(footprint) * 4.50)
        : isMonument(kind) ? std::max(3.5, double(footprint) * 1.15)
                           : std::max(1.2, double(footprint) * 1.10);
    if (edgeSink > maxAllowedSink)
      return std::nullopt;
    if (!isFauna(kind)) {
      float heightM = (pkg.boundsHigh.y - pkg.boundsLow.y) * scale;
      double embed = edgeSink * (steepScree ? .84 : .65) +
                     double(heightM) * sinkFactor + .03;
      p.foot = p.foot - d * embed;
    }
    float phase = roll(unsigned(sites.size()) + 131u) * 6.283185f;
    sites.push_back({kind, p, phase, Support::Ground, maxDist, 35.f, 0.11f, sentinel});
    if (checkOverlap)
      occupied.push_back({p.foot, footprint * .68f});
    return p;
  }

  std::optional<Pose> plant(Species kind, double x, double z, float scale,
                            float yaw, float search = 5.f,
                            float minUpDot = .62f, float slopeAlign = .65f,
                            float sinkFactor = .04f, float minAlt = 1.f,
                            float maxAlt = 4500.f, float maxDist = 420.f,
                            bool checkOverlap = true, bool sentinel = false,
                            bool steepScree = false) {
    int tries = search > .1f ? 14 : 1;
    for (int i = 0; i < tries; ++i) {
      float angle = 2.39996f * i + roll(kind + 7u + unsigned(i)) * 6.283185f;
      float offset =
          tries > 1 ? search * std::sqrt(float(i) / float(tries - 1)) : 0.f;
      Axis d =
          chart.at(x + std::cos(angle) * offset, z + std::sin(angle) * offset);
      if (auto placed = plantDir(kind, d, scale, yaw, minUpDot, slopeAlign,
                                 sinkFactor, minAlt, maxAlt, maxDist,
                                 checkOverlap, sentinel, steepScree))
        return placed;
    }
    return std::nullopt;
  }

  void addSoarer(Axis d, double altM, float scale, float yaw, float phase,
                 float orbitR, float maxDist) {
    V3 radial = d.render();
    V3 back = chart.right.render() * std::sin(yaw) +
              chart.ahead.render() * std::cos(yaw);
    back = unit(back - radial * dot(radial, back));
    Pose p{d * (radius + altM), radial, back, scale};
    sites.push_back(
        {RidgeSoarer, p, phase, Support::Air, maxDist, orbitR, 0.085f});
  }

public:
  std::vector<Site> sites;
  Grove(const Geography &g, const Packages &a, Chart c, uint32_t key)
      : land(g), assets(a), chart(c), seed(key) {}

  // -------------------------------------------------------------------------
  // Hero 1: world-ice (Blue Ice Gate glacier terminus & left moraine ridge)
  // Matches highlands-glacier-scree-target-photoreal.png
  // -------------------------------------------------------------------------
  void worldIce() {
    const float waterY = watershed::level(-10950.f);
    // 1. Sculpted glacial serac buttresses embedded organically along the
    //    calving glacier snout, plus a dense snow-white/cyan brash-ice floe
    //    apron hugging the dark emerald tarn waterline (matching target).
    for (int k = 0; k < 28; ++k) {
      float t = float(k) / 27.f;
      double z = -12380. + double(t) * 1560.;
      double hitX = -2950.;
      bool found = false;
      for (double x = -2250.; x >= -3950.; x -= 16.) {
        float h = land.elevation(patchAxis(x, z));
        if (h > waterY + 4.f) {
          hitX = x;
          found = true;
          break;
        }
      }
      if (!found)
        continue;
      float r1 = roll(10u + unsigned(k) * 5u);

      // Broad low sideways-tilted snow-white/cyan calved brash-ice floes &
      // serrated icebergs hugging tightly across the entire glacier calving
      // waterline (tilted ~80° sideways so fractured ice ledges float cleanly
      // at water level with ZERO vertical tombstone pillars!).
      for (int f = 0; f < 5; ++f) {
        float rf = roll(90u + unsigned(k) * 13u + unsigned(f) * 3u);
        float rf2 = roll(91u + unsigned(k) * 13u + unsigned(f) * 3u);
        double bx = hitX + 4. + (f < 2 ? 24. : (f < 4 ? 50. : 82.)) * rf;
        double bz = z + (rf2 - .5) * 44.;
        Axis berg = patchAxis(bx, bz);
        if (land.elevation(berg) < waterY + 4.5f) {
          float bScale = (f < 2 ? 3.2f : 2.1f) + 2.8f * r1 * (f == 0 ? 1.22f : .76f);
          float bYaw = rf2 * 6.283f;
          V3 br = berg.render();
          V3 be = unit(cross({0, 0, 1}, br));
          V3 bn = cross(br, be);
          V3 tiltDir = unit(be * std::cos(bYaw) + bn * std::sin(bYaw));
          V3 bUp = unit(br * .18f + tiltDir * .98f);
          V3 bBack = unit(cross(bUp, br));
          // Seat sideways-tilted floe cleanly at the waterline so crisp white-cyan
          // jagged ice ridges float ~1.5-4 m above the dark emerald tarn!
          Pose bergPose{berg * (radius + double(waterY) - 1.35 * bScale), bUp,
                        bBack, bScale};
          sites.push_back(
              {SeracArch, bergPose, rf * 6.28f, Support::Ground, 2600.f});
        }
      }
    }

    // 2. Left moraine ridge (z in [-10520, -10120], strictly ice-free): dark
    //    frost-shattered moraine talus, ONE cohesive vivid crimson+ochre
    //    cushion patch on the camera-facing lake slope, two articulated
    //    crag-horn grazers silhouetted on the visible crest, and a sentinel
    //    frost marmot perched on the scree flank below!
    double crestX = -2580., crestZ = -10430.;
    float bestCrestH = -1e6f;
    for (double z = -10500.; z <= -10280.; z += 24.) {
      for (double x = -2700.; x <= -2400.; x += 24.) {
        Axis d = patchAxis(x, z);
        if (highlands_fauna::isGlacierIce(d))
          continue;
        float h = land.elevation(d);
        if (h > waterY + 60.f && h < waterY + 150.f && h > bestCrestH) {
          bestCrestH = h;
          crestX = x;
          crestZ = z;
        }
      }
    }
    // Two highland crag-horn grazers silhouetted side-by-side on the open
    // ice-free moraine ridge crest (clean side-profile facing toward the glacier).
    for (int g = 0; g < 2; ++g) {
      double gx = crestX + (g == 0 ? 4. : 10.);
      double gz = crestZ + (g == 0 ? 12. : -24.);
      Axis gd = patchAxis(gx, gz);
      float gh = land.elevation(gd);
      if (gh > waterY + 25.f && !highlands_fauna::isGlacierIce(gd)) {
        V3 r = gd.render();
        V3 e = unit(cross({0, 0, 1}, r)), n = cross(r, e);
        V3 back = unit(n * (g == 0 ? .98f : .94f) + e * (g == 0 ? .18f : -.34f));
        Pose gp{gd * (radius + double(gh)), r, back, 13.5f};
        sites.push_back(
            {CragGrazer, gp, float(g) * 2.4f, Support::Ground, 2600.f});
      }
    }
    // Sentinel frost marmot perched upright on the moraine scree flank (off ice).
    {
      Axis md = patchAxis(crestX + 68., crestZ + 112.);
      if (!highlands_fauna::isGlacierIce(md))
        plantDir(FrostMarmot, md, 6.8f, 1.35f, .40f, .50f, 0.f, waterY + 14.f,
                 waterY + 180.f, 2600.f, false, true);
    }
    // High alpine thermal-ridge soarer circling the glacier basin peaks.
    {
      Axis sd = patchAxis(-2850., -11350.);
      addSoarer(sd, double(waterY) + 275., 6.2f, .65f, 1.15f, 92.f, 2800.f);
    }
    // Signature tight overlapping ruby-crimson & bright golden-ochre alpine
    // cushion tapestry hugging the dark camera-facing moraine rock slope right
    // beneath the two bright white grazers (cohesive carpet, zero scattered dots!).
    const double patchX = crestX + 175., patchZ = crestZ - 42.;
    for (int c = 0; c < 92; ++c) {
      float u = roll(210u + unsigned(c) * 3u);
      float v = roll(211u + unsigned(c) * 3u);
      float w = roll(212u + unsigned(c) * 3u);
      bool mainCluster = (c < 72);
      double fx = mainCluster ? (patchX + (u - .5) * 58.)
                              : (crestX + 18. + (u - .4) * 90.);
      double fz = mainCluster ? (patchZ + (v - .5) * 86.)
                              : (crestZ + 75. + (v - .3) * 160.);
      if (fz < -10660.)
        continue;
      Axis fd = patchAxis(fx, fz);
      float fh = land.elevation(fd);
      if (fh < waterY + 8.f || fh > waterY + 135.f)
        continue;
      // Tight overlapping ruby-crimson upper core & golden-yellow ochre skirt!
      Species kind = mainCluster
                         ? ((u < .40f) ? CrimsonShrub : OchreSedge)
                         : ((c % 3 == 0) ? MossHummock : OchreSedge);
      float sc = mainCluster ? (24.f + 14.f * w) : (13.f + 8.f * w);
      plantDir(kind, fd, sc, w * 6.283f, .18f, .88f, .24f, waterY + 6.f,
               waterY + 180.f, 2600.f, false, false, true);
    }
    // Angular dark frost-shattered moraine boulders deeply seated into the
    // camera-facing moraine slope (strictly off glacier ice, z > -10640!).
    for (int b = 0; b < 46; ++b) {
      float u = roll(350u + unsigned(b) * 3u);
      float v = roll(351u + unsigned(b) * 3u);
      float w = roll(352u + unsigned(b) * 3u);
      double bx = crestX - 50. + u * 380.;
      double bz = crestZ - 210. + v * 600.;
      if (bz < -10640.)
        continue;
      Axis bd = patchAxis(bx, bz);
      float bh = land.elevation(bd);
      if (bh < waterY + 6.f)
        continue;
      Species kind = (b % 3 != 0) ? TalusCluster : LichenBoulder;
      float sc = 6.2f + 5.8f * w;
      plantDir(kind, bd, sc, w * 6.283f, .20f, .72f, .30f, waterY + 5.f,
               2500.f, 2600.f, false, false, true);
    }
  }

  // -------------------------------------------------------------------------
  // Hero 2: planet-runner-rift (Basalt Colonnade Wall & Valley Bench)
  // Matches highlands-basalt-cliff-target-photoreal.png
  // -------------------------------------------------------------------------
  void runnerRift() {
    // Patch origin is at (21735, 2744) facing bearing 0.89 rad (ENE).
    // +X = right cliff flank (SE), -X = left valley bench (NW), +Z = ahead (ENE).
    // 1. Continuous dense right-flank angular frost-shattered dark basalt talus
    //    blanket covering BOTH lower and upper right cliff slope + tucked deep
    //    crimson & golden-ochre alpine cushion shrubs (ZERO neon-lime stickers!).
    for (int i = 0; i < 620; ++i) {
      float u = roll(10u + unsigned(i) * 4u);
      float v = roll(11u + unsigned(i) * 4u);
      float w = roll(12u + unsigned(i) * 4u);
      float s = roll(13u + unsigned(i) * 4u);
      bool closeFlank = (i < 340);
      double x = closeFlank ? (4.5 + u * 64.) : (10. + u * 110.);
      double z = closeFlank ? (-32. + v * 118.) : (-38. + v * 185.);
      if (std::hypot(x, z) < 11.8)
        continue;
      Species kind;
      float sc;
      if (i < 485) {
        kind = TalusCluster;
        sc = closeFlank ? (3.0f + 4.2f * s) : (3.8f + 4.8f * s);
      } else if (i < 540) {
        kind = CrimsonShrub;
        sc = 2.6f + 3.2f * s;
      } else if (i < 588) {
        kind = OchreSedge;
        sc = 2.8f + 3.0f * s;
      } else {
        kind = (i % 3 == 0) ? BasaltLedge
               : (i % 3 == 1) ? BasaltButtress
                              : BasaltSpire;
        sc = 1.55f + 1.25f * s;
      }
      bool isShrub = (kind == CrimsonShrub || kind == OchreSedge);
      plant(kind, x, z, sc, w * 6.283f, 2.8f, .005f,
            isMonument(kind) ? .10f : .82f,
            isShrub ? .12f : (isMonument(kind) ? .30f : .34f),
            240.f, 1800.f, 950.f, false, false, true);
    }
    // Dedicated hero deep-crimson & golden-ochre alpine cushion clusters seated
    // visibly atop the lower-right & mid-right dark basalt talus (matching target!).
    struct RightFlora { Species kind; double x, z; float sc, yaw; };
    constexpr RightFlora rightHeroFlora[]{
        {CrimsonShrub, 11.5, 4.5, 3.8f, .6f},
        {CrimsonShrub, 13.2, 7.2, 3.4f, 1.9f},
        {OchreSedge,   9.8, -5.2, 4.1f, .9f},
        {OchreSedge,  12.4, -7.8, 3.6f, 2.4f},
        {CrimsonShrub, 18.5, 22.0, 4.2f, 1.2f},
        {OchreSedge,  21.0, 26.5, 3.8f, .3f},
        {CrimsonShrub, 15.2, -11.5, 3.6f, 2.8f},
        {OchreSedge,  16.8, 12.5, 3.5f, 1.5f},
    };
    for (const auto &rf : rightHeroFlora)
      plant(rf.kind, rf.x, rf.z, rf.sc, rf.yaw, 2.2f, .005f, .78f, .10f,
            240.f, 1800.f, 950.f, false, false, true);

    // 2. Left valley bench below (x in [-42, -680], z in [-220, +1060]):
    //    580 crisp dark-olive-green wind-sculpted krummholz alpine pines, snags
    //    & dark scree boulders dotted organically all the way to the lake!
    for (int i = 0; i < 580; ++i) {
      float u = roll(400u + unsigned(i) * 4u);
      float v = roll(401u + unsigned(i) * 4u);
      float w = roll(402u + unsigned(i) * 4u);
      float s = roll(403u + unsigned(i) * 4u);
      bool nearBench = (i < 220);
      double x = nearBench ? (-40. - u * 340.) : (-50. - u * 630.);
      double z = nearBench ? (-220. + v * 580.) : (-180. + v * 1240.);
      Species kind = (i < 475)  ? KrummholzPine
                     : (i < 512) ? DeadwoodSnag
                     : (i < 560) ? TalusCluster
                                 : BrineOutcrop;
      float sc = kind == KrummholzPine ? (3.6f + 3.6f * s)
                 : kind == DeadwoodSnag ? (2.4f + 2.0f * s)
                 : kind == BrineOutcrop ? (2.0f + 1.6f * s)
                                        : (2.8f + 3.0f * s);
      float maxA = kind == BrineOutcrop ? 24.f : 440.f;
      plant(kind, x, z, sc, w * 6.283f, 9.f, .58f, .22f, .10f, 1.f, maxA,
            1800.f, false);
    }

    // 3. Agile scree scavenger & sentinel frost marmot among right-flank basalt
    //    talus boulders & crimson alpine cushion shrubs (strictly clear of Runner).
    plant(ScreeScavenger, 22.0, 22.0, 1.85f, -1.25f, 4.f, .10f, .55f, 0.f,
          240.f, 1800.f, 950.f, false);
    plant(FrostMarmot, 16.5, 16.0, 1.95f, -1.65f, 4.f, .10f, .45f, 0.f,
          240.f, 1800.f, 950.f, false, true);

    // 4. Thermal-ridge soarers gliding along the rift colonnade.
    addSoarer(chart.at(-115., 250.), 560., 2.8f, .4f, .6f, 48.f, 1400.f);
    addSoarer(chart.at(-185., 390.), 585., 3.0f, 1.9f, 2.5f, 55.f, 1400.f);
  }

  // -------------------------------------------------------------------------
  // Hero 3: planet-mountains (Rift Highlands Vista)
  // Matches highlands-rift-vista-target-photoreal.png
  // -------------------------------------------------------------------------
  void riftVista() {
    // Patch origin is at (18620, 2220) facing yaw 1.14 rad (ENE down the lake).
    // +Z = straight down the lake gap, +X = right shoreline & stepped cliffs.
    // 1. Two thermal-ridge soarers gliding cleanly in the misty central gap!
    addSoarer(chart.at(-42., 480.), 885., 5.2f, .85f, .45f, 32.f, 1800.f);
    addSoarer(chart.at(38., 640.), 845., 5.6f, -.45f, 2.8f, 38.f, 1800.f);

    // 2. Monumental basalt spires, buttresses & overhanging ledges punctuating
    //    the steep stepped right rift scarps (strictly on cliffs, alt > 180 m).
    for (int i = 0; i < 46; ++i) {
      float u = roll(10u + unsigned(i) * 4u);
      float v = roll(11u + unsigned(i) * 4u);
      float w = roll(12u + unsigned(i) * 4u);
      float s = roll(13u + unsigned(i) * 4u);
      double x = 560. + u * 1650.;
      double z = 580. + v * 2800.;
      Species kind = (i % 3 == 0) ? BasaltSpire
                     : (i % 3 == 1) ? BasaltButtress
                                    : BasaltLedge;
      float sc = 5.2f + 5.6f * s;
      plant(kind, x, z, sc, w * 6.283f, 24.f, .15f, .08f, .28f, 180.f, 1800.f,
            3800.f, false, false, true);
    }

    // 3. Lower-right alpine bench & shoreline: rich dense deep-olive-green
    //    krummholz pine groves, angular dark frost-shattered basalt talus aprons,
    //    vivid crimson/ochre alpine flora sweeps, and pale mineral brine outcrops!
    for (int i = 0; i < 680; ++i) {
      float u = roll(200u + unsigned(i) * 4u);
      float v = roll(201u + unsigned(i) * 4u);
      float w = roll(202u + unsigned(i) * 4u);
      float s = roll(203u + unsigned(i) * 4u);
      bool closeFg = (i < 180);
      bool lowerRight = (i >= 180 && i < 400);
      double x = closeFg ? (55. + u * 520.)
                 : lowerRight ? (80. + u * 760.)
                              : (120. + u * 1240.);
      double z = closeFg ? (80. + v * 560.)
                 : lowerRight ? (120. + v * 1100.)
                              : (220. + v * 2650.);
      if (i < 28) {
        plant(BrineOutcrop, x, z, 3.8f + 3.4f * s, w * 6.283f, 20.f, .55f, .20f,
              .12f, .5f, 24.f, 3400.f, false);
      } else if (i < 400) {
        Species kind = (i % 9 == 0) ? DeadwoodSnag : KrummholzPine;
        float sc = (closeFg ? 11.5f : lowerRight ? 9.5f : 7.4f) + 8.0f * s;
        plant(kind, x, z, sc, w * 6.283f, 18.f, .54f, .20f, .12f, 8.f, 420.f,
              3600.f, false);
      } else {
        Species kind = (i % 4 == 0) ? CrimsonShrub
                       : (i % 4 == 1) ? OchreSedge
                                      : TalusCluster;
        float sc = (kind == CrimsonShrub || kind == OchreSedge)
                       ? (20.0f + 16.0f * s)
                       : (14.5f + 12.5f * s);
        plant(kind, x, z, sc, w * 6.283f, 16.f, .42f, .58f, .14f, 6.f, 440.f,
              3400.f, false, false, true);
      }
    }
  }

  // -------------------------------------------------------------------------
  // Hero 4: snow-30cm (Alpine Snowfield & Glacial Outcrop — kills flat grey slab)
  // -------------------------------------------------------------------------
  void snowfield() {
    // Patch origin at (-14700, -1400), +Z = east (camera look direction),
    // +X = south (camera right). Eye is 0.30 m above snow looking down -0.29 rad!
    // 1. Immediate foreground snow-drifted dark slate boulders & frosted tufts
    //    breaking up the close snowfield (z = 1.7..12 m) + marmot!
    plant(LichenBoulder, -1.25, 2.05, .42f, 1.8f, .3f, .60f, .75f, .36f, 400.f,
          4500.f, 650.f);
    plant(TalusCluster, 1.35, 2.30, .36f, .5f, .3f, .60f, .75f, .38f, 400.f,
          4500.f, 650.f);
    plant(FrostRosette, -.72, 2.65, .92f, 1.4f, .35f, .60f, .75f, .14f, 400.f,
          4500.f, 450.f);
    plant(LichenBoulder, -1.65, 3.4, .78f, .7f, .5f, .60f, .75f, .26f, 400.f,
          4500.f, 650.f);
    plant(TalusCluster, 1.95, 4.1, .68f, 2.3f, .6f, .60f, .75f, .28f, 400.f,
          4500.f, 650.f);
    plant(OchreSedge, 1.15, 3.4, .88f, 2.7f, .5f, .60f, .75f, .16f, 400.f,
          4500.f, 450.f);
    plant(CrimsonShrub, -1.25, 4.4, .92f, .4f, .6f, .60f, .75f, .16f, 400.f,
          4500.f, 450.f);
    plant(MossHummock, 1.60, 5.2, 1.05f, 1.9f, .6f, .60f, .75f, .16f, 400.f,
          4500.f, 450.f);
    plant(FrostMarmot, .72, 4.7, 1.15f, -1.15f, .6f, .65f, .50f, .06f, 400.f,
          4500.f, 450.f);
    plant(LichenBoulder, -3.2, 8.6, 1.25f, 1.1f, 1.2f, .58f, .72f, .22f, 400.f,
          4500.f, 650.f);
    plant(TalusCluster, 3.8, 9.8, 1.20f, 2.0f, 1.4f, .58f, .72f, .22f, 400.f,
          4500.f, 650.f);
    plant(CrimsonShrub, 2.9, 8.4, 1.08f, 1.3f, 1.0f, .58f, .72f, .16f, 400.f,
          4500.f, 450.f);
    plant(ScreeScavenger, -2.5, 11.2, 1.10f, 1.2f, 1.4f, .65f, .50f, .06f,
          400.f, 4500.f, 450.f);

    // 2. ONE iconic midground sculpted arctic glacier serac arch framed
    //    cleanly under the skyline (zero duplicated arches!), flanked by
    //    jagged dark basalt buttresses, deadwood snags, krummholz & grazers!
    plant(SeracArch, 5.5, 49.0, 1.42f, -.38f, 3.5f, .55f, .22f, .16f, 400.f,
          4500.f, 1600.f);
    plant(BasaltSpire, -16.5, 44.0, 1.10f, .62f, 4.0f, .50f, .16f, .18f, 400.f,
          4500.f, 1400.f);
    plant(BasaltButtress, 19.0, 38.0, 1.25f, 2.1f, 4.0f, .50f, .18f, .18f,
          400.f, 4500.f, 1400.f);
    plant(BasaltLedge, -12.5, 62.0, 1.55f, -.8f, 4.5f, .50f, .18f, .18f, 400.f,
          4500.f, 1400.f);
    plant(DeadwoodSnag, 7.2, 18.5, 1.12f, 1.1f, 2.5f, .62f, .32f, .12f, 400.f,
          4500.f, 800.f);
    plant(KrummholzPine, -8.8, 22.0, 1.05f, 2.4f, 2.5f, .62f, .32f, .12f, 400.f,
          4500.f, 900.f);
    plant(CragGrazer, -4.6, 21.5, 1.18f, 1.35f, 2.5f, .68f, .45f, .05f, 400.f,
          4500.f, 900.f);
    plant(CragGrazer, -2.2, 23.8, 1.10f, 1.05f, 2.5f, .68f, .45f, .05f, 400.f,
          4500.f, 900.f);

    // 3. Natural snowfield boulder & scree scatter across the middle distance.
    for (int i = 0; i < 38; ++i) {
      float u = roll(600u + unsigned(i) * 4u);
      float v = roll(601u + unsigned(i) * 4u);
      float w = roll(602u + unsigned(i) * 4u);
      float s = roll(603u + unsigned(i) * 4u);
      double x = (u - .5) * 76.;
      double z = 6.5 + v * 88.;
      Species kind = (i % 5 == 0) ? TalusCluster
                     : (i % 5 == 1) ? LichenBoulder
                     : (i % 5 == 2) ? CrimsonShrub
                     : (i % 5 == 3) ? OchreSedge
                                    : DeadwoodSnag;
      float sc = (kind == TalusCluster || kind == LichenBoulder)
                     ? (.82f + 1.25f * s)
                     : (.80f + .80f * s);
      plant(kind, x, z, sc, w * 6.283f, 3.2f, .55f, .62f, .20f, 400.f, 4500.f,
            900.f);
    }
    Axis d0 = chart.at(-14., 85.);
    addSoarer(d0, double(land.elevation(d0)) + 44., 1.85f, .7f, .9f, 28.f,
              1400.f);
  }

  // -------------------------------------------------------------------------
  // Hero 5: summit-1203m (Highland Summit Basalt Spires & Mist Ravine)
  // -------------------------------------------------------------------------
  void summit() {
    // Patch origin at ridge (-18200, -700), camera sits 780 m north looking south.
    for (int i = 0; i < 38; ++i) {
      float u = roll(700u + unsigned(i) * 4u);
      float v = roll(701u + unsigned(i) * 4u);
      float w = roll(702u + unsigned(i) * 4u);
      float s = roll(703u + unsigned(i) * 4u);
      double x = (u - .5) * 920.;
      double z = (v - .42) * 860.;
      Species kind = (i < 12)   ? BasaltSpire
                     : (i < 22) ? BasaltButtress
                     : (i < 28) ? BasaltLedge
                     : (i < 34) ? SeracArch
                                : TalusCluster;
      float sc = kind == SeracArch ? (3.2f + 2.8f * s)
                 : isMonument(kind) ? (3.0f + 3.2f * s)
                                    : (3.4f + 2.6f * s);
      plant(kind, x, z, sc, w * 6.283f, 22.f, .25f, .15f, .20f, 600.f, 4500.f,
            2400.f, false);
    }
    // Alpine soarers gliding through the mist ribbons between the spires.
    Axis r0 = chart.at(-80., 180.), r1 = chart.at(115., 260.);
    Axis r2 = chart.at(-35., -410.), r3 = chart.at(68., -340.);
    addSoarer(r0, double(land.elevation(r0)) + 165., 3.2f, 1.2f, .5f, 46.f,
              1800.f);
    addSoarer(r1, double(land.elevation(r1)) + 190., 3.5f, -.6f, 2.3f, 52.f,
              1800.f);
    addSoarer(r2, double(land.elevation(r2)) + 145., 3.4f, .8f, 1.2f, 34.f,
              1800.f);
    addSoarer(r3, double(land.elevation(r3)) + 170., 3.8f, -.9f, 3.6f, 40.f,
              1800.f);
  }

  // -------------------------------------------------------------------------
  // Hero 6: planet-runner-ground (Rift Overlook Bench at 20400, 2400)
  // Keep a clean 4.8 m radius + gallop corridor around the Cliff Runner!
  // -------------------------------------------------------------------------
  void runnerOverlook() {
    auto safeFromRunner = [](double x, double z) {
      if (std::hypot(x, z) < 5.2)
        return false;
      // Keep the straight gallop lane (+Z ahead of runner) unobstructed.
      if (z > -2. && z < 34. && std::abs(x) < 3.6)
        return false;
      return true;
    };
    struct Placed {
      Species kind;
      double x, z;
      float scale, yaw;
    };
    constexpr Placed heroes[]{
        {TalusCluster, -6.4, 4.2, 1.15f, .7f},
        {LichenBoulder, 6.2, 5.8, 1.25f, 2.1f},
        {CrimsonShrub, -4.8, 2.9, 1.10f, .5f},
        {CrimsonShrub, 5.1, 3.6, 1.05f, 1.8f},
        {OchreSedge, -5.6, 6.4, 1.12f, 2.6f},
        {OchreSedge, 4.8, 7.2, 1.08f, .9f},
        {MossHummock, -3.9, 5.2, 1.05f, 1.4f},
        {FrostRosette, 4.5, 4.6, 1.20f, .2f},
        {KrummholzPine, -11.5, 13.5, 1.22f, 1.3f},
        {DeadwoodSnag, 10.8, 15.2, 1.18f, -.7f},
        {KrummholzPine, 16.5, 22.0, 1.35f, 2.4f},
        {BasaltButtress, -19.5, 28.0, 1.30f, .6f},
        {BasaltLedge, 22.0, 32.0, 1.25f, -1.2f},
        {BrineOutcrop, -26.0, 18.5, 1.15f, 1.9f},
        {FrostMarmot, -7.2, 8.2, 1.15f, 1.1f},
        {ScreeScavenger, 8.4, 9.6, 1.08f, -1.6f},
        {CragGrazer, -14.2, 24.5, 1.08f, .8f},
    };
    for (const auto &h : heroes) {
      if (!safeFromRunner(h.x, h.z))
        continue;
      plant(h.kind, h.x, h.z, h.scale, h.yaw, 2.2f, .62f,
            isMonument(h.kind) ? .15f : .55f, .10f, 10.f, 3200.f, 950.f, true,
            h.kind == FrostMarmot);
    }
    // Sunlit moraine-scree alpine fauna hero showcase (at x in [-32,-16], z in [-18,-6],
    // completely clear of the Cliff Runner gallop corridor at +Z): all 4 rigged
    // Point-Skeleton Stage 2 species posed naturally on lichen scree & cushion flora.
    plant(LichenBoulder, -22.0, -12.3, 1.25f, .4f, .2f, .55f, .65f, .16f, 10.f,
          3200.f, 950.f, false);
    plant(TalusCluster, -29.8, -14.8, 1.35f, 1.7f, .2f, .55f, .65f, .18f, 10.f,
          3200.f, 950.f, false);
    plant(CrimsonShrub, -23.4, -8.8, 1.15f, .8f, .2f, .55f, .65f, .12f, 10.f,
          3200.f, 950.f, false);
    plant(OchreSedge, -25.8, -9.6, 1.05f, 2.1f, .2f, .55f, .65f, .12f, 10.f,
          3200.f, 950.f, false);
    plant(MossHummock, -21.2, -9.2, 1.05f, 1.3f, .2f, .55f, .65f, .12f, 10.f,
          3200.f, 950.f, false);
    // Two Crag-Horn Grazers in 3/4 sunlit profiles (one grazing, one alert on slope).
    plant(CragGrazer, -25.6, -12.4, 1.18f, -1.05f, .2f, .55f, .55f, 0.f, 10.f,
          3200.f, 950.f, false);
    plant(CragGrazer, -27.4, -10.4, 1.12f, -1.75f, .2f, .55f, .55f, 0.f, 10.f,
          3200.f, 950.f, false);
    // Agile Scree-Burrow Scavenger skittering across open sunlit scree.
    plant(ScreeScavenger, -23.7, -10.3, 1.22f, -0.55f, .2f, .55f, .60f, 0.f, 10.f,
          3200.f, 950.f, false);
    // Sentinel Glacier-Frost Marmot perched upright in full sun by lichen boulder.
    plant(FrostMarmot, -22.0, -10.2, 1.38f, -0.35f, .2f, .55f, .50f, 0.f, 10.f,
          3200.f, 950.f, false, true);
    // Thermal-Ridge Soarer banking cleanly across the cliff skyline overhead!
    {
      Axis heroSky = chart.at(-33.5, -18.8);
      addSoarer(heroSky, double(land.elevation(heroSky)) + 4.9, 1.65f, 1.15f,
                0.35f, 2.2f, 950.f);
    }
    for (int i = 0; i < 36; ++i) {
      float a = roll(800u + unsigned(i) * 4u) * 6.283185f;
      float r = 7.5f + 54.f * roll(801u + unsigned(i) * 4u);
      float w = roll(802u + unsigned(i) * 4u);
      float s = roll(803u + unsigned(i) * 4u);
      double x = std::sin(a) * r, z = std::cos(a) * r;
      if (!safeFromRunner(x, z) || std::hypot(x - (-24.8), z - (-11.2)) < 7.5)
        continue;
      Species kind = std::array<Species, 8>{
          TalusCluster, LichenBoulder, CrimsonShrub, OchreSedge,
          MossHummock,  FrostRosette,  KrummholzPine, DeadwoodSnag}[i % 8];
      float sc = .85f + .75f * s;
      plant(kind, x, z, sc, w * 6.283f, 3.f, .60f, .50f, .10f, 8.f, 3200.f,
            950.f);
    }
    Axis sky = chart.at(-18., 38.);
    addSoarer(sky, double(land.elevation(sky)) + 26., 1.35f, .6f, 1.4f, 32.f,
              950.f);
  }

  // -------------------------------------------------------------------------
  // Procedural wild highlands patch: covers the whole mountainRegion()
  // -------------------------------------------------------------------------
  void wild() {
    float alt = land.elevation(chart.up);
    if (alt < 1.f)
      return;
    float yaw = roll(1) * 6.283185f;
    // Landmarks stratified by elevation & slope.
    if (alt < 42.f) {
      plant(BrineOutcrop, 0., 0., .95f + .85f * roll(4), yaw, 10.f, .55f, .25f,
            .10f, 1.f, 45.f, 1200.f);
    } else if (alt > 1150.f && roll(2) < .30f) {
      plant(SeracArch, 0., 0., 1.15f + 1.25f * roll(4), yaw, 12.f, .55f, .20f,
            .12f, 1100.f, 4500.f, 1600.f);
    } else if (roll(2) < .38f) {
      Species cliffKind = roll(3) < .35f   ? BasaltSpire
                          : roll(3) < .70f ? BasaltButtress
                                           : BasaltLedge;
      plant(cliffKind, 0., 0., 1.10f + 1.35f * roll(4), yaw, 12.f, .25f, .12f,
            .20f, 40.f, 4200.f, 1800.f);
    } else if (alt < 650.f) {
      plant(roll(3) < .78f ? KrummholzPine : DeadwoodSnag, 0., 0.,
            1.05f + .95f * roll(4), yaw, 9.f, .68f, .28f, .08f, 10.f, 700.f,
            1100.f);
    } else {
      plant(TalusCluster, 0., 0., 1.10f + 1.15f * roll(4), yaw, 9.f, .55f, .55f,
            .14f, 10.f, 4200.f, 1000.f);
    }

    // Companion scree, boulders & alpine cushion flora around each patch.
    unsigned count = 5u + unsigned(roll(5) * 6.f);
    for (unsigned i = 0; i < count; ++i) {
      float a = roll(16u + i) * 6.283185f;
      float r = 4.f + 26.f * roll(36u + i);
      float sc = .85f + .90f * roll(91u + i);
      Species kind;
      if (alt < 680.f && roll(61u + i) < .28f) {
        kind = roll(75u + i) < .82f ? KrummholzPine : DeadwoodSnag;
      } else {
        constexpr std::array<Species, 6> alpineGround{
            TalusCluster, LichenBoulder, CrimsonShrub,
            OchreSedge,   MossHummock,   FrostRosette};
        kind = alpineGround[unsigned(roll(61u + i) * 6.f) % 6u];
      }
      plant(kind, std::sin(a) * r, std::cos(a) * r, sc, a, 6.f, .52f, .55f,
            .12f, 2.f, 4200.f, 950.f);
    }

    // Alpine wildlife: wired into EcoBiome::montane + EcoBiome::talus with
    // strict glacier-ice exclusion (zero terrestrial fauna on ice faces).
    auto hab = highlands_fauna::evaluateHabitat(land, chart.up);
    if (hab.suitableTerrestrial && alt > 45.f && roll(10) < .28f) {
      Species fauna = (alt > 950.f || hab.talus > .32f) ? FrostMarmot
                      : roll(11) < .52f                 ? CragGrazer
                                                        : ScreeScavenger;
      bool sentinel = (fauna == FrostMarmot && roll(18) < .65f);
      plant(fauna, 7., -5., .95f + .25f * roll(12), yaw, 8.f, .68f, .48f, 0.f,
            30.f, 3800.f, 800.f, true, sentinel);
    }
    if (hab.suitableSoarer && alt > 220.f && roll(13) < .18f)
      addSoarer(chart.up, double(alt) + 45. + 60. * roll(14),
                1.4f + .8f * roll(15), yaw, roll(16) * 6.283f,
                32.f + 25.f * roll(17), 1400.f);
  }
};

class Layer {
public:
  // Streaming cell size on the regional chart, metres.
  static constexpr int spacing = 140;

private:
  using Cell = std::pair<int, int>;
  Packages assets{};
  std::future<pbr_asset::PreparedUpload> pending;
  int loaded = 0;
  bool assetsResident = false, habitatActive = false, loadFailed = false;
  bool wasIceRegion = false;

  bool load(bool settle) {
    if (loadFailed)
      return false;
    auto dir =
        fs::path(WORLD_DATA_DIR).parent_path() / "assets/highlands/cooked";
    while (loaded < Count) {
      if (!pending.valid()) {
        auto path = dir / (std::string(names[loaded]) + ".pbrbin");
        pending = std::async(std::launch::async,
                             pbr_asset::PreparedUpload::read, path);
      }
      if (!settle && pending.wait_for(std::chrono::seconds(0)) !=
                         std::future_status::ready)
        return false;
      try {
        auto upload = pending.get();
        if (auto rk = rigKindFor(Species(loaded)))
          highlands_fauna::bindPackageSkin(upload.package, *rk);
        assets[loaded] = std::make_shared<pbr_asset::GpuAsset>(std::move(upload));
      } catch (const std::exception &e) {
        std::fprintf(stderr, "highlands props disabled: %s\n", e.what());
        loadFailed = true;
        return false;
      }
      ++loaded;
      if (!settle)
        break;
    }
    return loaded == Count;
  }

  std::map<Cell, std::vector<Site>> groves;
  std::vector<Site> active;
  std::vector<std::optional<highlands_fauna::FaunaController>> controllers;
  std::vector<size_t> animatedFauna;
  Cell previous{INT_MIN, INT_MIN};
  uint64_t casterRevision = 0, populations = 0;
  uint64_t terrainRevision = 0, outpostRevision = 0;

  static bool isSolid(Species s) {
    switch (s) {
    case BasaltSpire: case BrineOutcrop: case DeadwoodSnag: case BasaltButtress:
    case TalusCluster: case SeracArch: case KrummholzPine: case LichenBoulder:
    case BasaltLedge:
      return true;
    default:
      return false;
    }
  }

  void publishSolids() const {
    std::vector<solid_props::Solid> solids;
    for (const Site &s : active) {
      if (s.support == Support::Air || !isSolid(s.species) || !assets[s.species])
        continue;
      const auto surface = isIce(s.species) ? solid_props::Surface::Ice
                           : (s.species == DeadwoodSnag || s.species == KrummholzPine)
                               ? solid_props::Surface::Bark
                               : solid_props::Surface::Rock;
      solids.push_back(solid_props::make(s.pose.foot, s.pose.right(), s.pose.up,
                                         s.pose.back, s.pose.scale, surface,
                                         uint16_t(s.species),
                                         solid_props::shapeFor(assets[s.species])));
    }
    solid_props::registry().publish(solid_props::Source::Highlands, std::move(solids));
  }

  static void assignStatic(PropInstance &inst, const Site &s) {
    Pose p = s.pose;
    inst.customAnchorD = p.foot;
    inst.customUp = p.up;
    inst.customRight = p.right();
    inst.customForward = p.back;
    inst.dir = normalized(p.foot).render();
    inst.altitude = std::sqrt(inner(p.foot, p.foot)) - radius;
  }

  static void updateFaunaInstance(PropInstance &inst, const Site &s,
                                  highlands_fauna::FaunaController &ctrl,
                                  const Geography &g, double time,
                                  const Axis *observerD,
                                  const V3 *observerVel) {
    Axis worldFoot{};
    V3 up{}, back{};
    if (s.support == Support::Air) {
      ctrl.updateSoarer(time, s.pose.foot, s.pose.up, s.pose.back,
                        s.orbitRadius, s.orbitSpeed, inst.boneMatrices,
                        worldFoot, up, back);
    } else {
      ctrl.updateTerrestrial(
          time, s.pose.foot, s.pose.up, s.pose.back, s.pose.scale,
          [&g](Axis n) { return double(g.elevation(n)); },
          [](Axis n) { return highlands_fauna::isGlacierIce(n); }, observerD,
          observerVel, inst.boneMatrices, worldFoot, up, back);
    }
    inst.customAnchorD = worldFoot;
    inst.customUp = up;
    inst.customForward = back;
    inst.customRight = unit(cross(up, back));
    inst.dir = normalized(worldFoot).render();
    inst.altitude = std::sqrt(inner(worldFoot, worldFoot)) - radius;
  }

public:
  static bool inMountainRegion(Axis d, bool currentlyIn = false) {
    return dot(d.render(), mountainRegion()) >
           (currentlyIn ? .986f : .989f);
  }
  static bool inWorldIceRegion(Axis d, bool currentlyIn = false) {
    if (d.y < .97f)
      return false;
    double px = radius * d.x / d.y;
    double pz = radius * d.z / d.y;
    double margin = currentlyIn ? 2600. : 2000.;
    return std::hypot(px - (-2450.), pz - (-11100.)) < margin;
  }
  static bool inRegion(Axis d, bool currentlyIn = false) {
    return inMountainRegion(d, currentlyIn) || inWorldIceRegion(d, currentlyIn);
  }
  static bool inRange(Axis d, double agl, bool currentlyActive = false) {
    double maxAgl = currentlyActive ? 2800. : 2400.;
    return agl >= -20. && agl < maxAgl && inRegion(d, currentlyActive);
  }

  ~Layer() {
    if (loaded)
      solid_props::registry().clear(solid_props::Source::Highlands);
  }
  uint64_t obstacleRevision() const { return casterRevision; }
  uint64_t populateCount() const { return populations; }
  const std::vector<Site> &placements() const { return active; }

  void prepare(const RenderFrame &frame, double agl, const Geography &g,
               const PlanetVoxels &voxels, PropRenderer &renderer,
               bool settle, const Axis *observerD = nullptr,
               const V3 *observerVel = nullptr) {
    Axis d = normalized(frame.eyeD);
    auto &instances = renderer.highlandsInstances();
    assetsResident = inRegion(d, assetsResident);
    habitatActive =
        !loadFailed && assetsResident && inRange(d, agl, habitatActive);
    if (!habitatActive) {
      if (!instances.empty() || !groves.empty()) {
        ++casterRevision;
        instances.clear();
        active.clear();
        controllers.clear();
        animatedFauna.clear();
        groves.clear();
        previous = {INT_MIN, INT_MIN};
        solid_props::registry().clear(solid_props::Source::Highlands);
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

    bool iceMode = inWorldIceRegion(d, wasIceRegion);
    Cell cell{};
    Chart region = Chart::regional();
    double cx = 0., cz = 0.;
    if (iceMode) {
      cell = {INT_MAX - 1, 0};
    } else {
      double k = radius / inner(d, region.up);
      double x = k * inner(d, region.right), z = k * inner(d, region.ahead);
      cell = {int(std::floor(x / spacing)), int(std::floor(z / spacing))};
      // Hold the populated cell until the observer is clearly in a neighbour.
      if (previous.first != INT_MIN && previous.first < INT_MAX - 1 &&
          world_grid::holdsSquare(previous.first, previous.second, x, z, spacing, 16.))
        cell = previous;
      cx = (cell.first + .5) * spacing;
      cz = (cell.second + .5) * spacing;
    }

    const auto &edits = g.outpostChanges();
    size_t firstChange = edits.history.size();
    if (outpostRevision != edits.revision) {
      while (firstChange &&
             edits.history[firstChange - 1].revision > outpostRevision)
        --firstChange;
      outpostRevision = edits.revision;
    }
    bool nearbyEdit = std::any_of(
        edits.history.begin() + firstChange, edits.history.end(),
        [&](const auto &c) { return c.intersects(d, 4. * spacing); });

    if (groves.empty() || cell != previous || iceMode != wasIceRegion ||
        nearbyEdit) {
      ++casterRevision;
      previous = cell;
      wasIceRegion = iceMode;
      std::vector<Cell> wanted;
      auto include = [&](Cell id, Chart chart, uint32_t seed,
                         void (Grove::*populate)()) {
        wanted.push_back(id);
        if (auto found = groves.find(id); found != groves.end()) {
          bool changed = std::any_of(
              edits.history.begin() + firstChange, edits.history.end(),
              [&](const auto &c) { return c.intersects(chart.up, 180.); });
          if (!changed)
            return;
          groves.erase(found);
        }
        Grove grove(g, assets, chart, seed);
        (grove.*populate)();
        groves.emplace(id, std::move(grove.sites));
      };

      if (iceMode) {
        Axis iceRoot = normalized(axis(patchDirection(-2450., -11100.)));
        include({INT_MAX, 10}, Chart::patch(iceRoot, 0.), 9101,
                &Grove::worldIce);
      } else {
        for (int i = cell.first - 2; i <= cell.first + 2; ++i)
          for (int j = cell.second - 2; j <= cell.second + 2; ++j) {
            uint32_t seed = runner_obstacles::bioSeedAt(i, j, 2, 11);
            double px =
                (i + .2 + .6 * runner_obstacles::bioPick(seed, 1)) * spacing;
            double pz =
                (j + .2 + .6 * runner_obstacles::bioPick(seed, 2)) * spacing;
            // Avoid clashing with tightly authored hero close-up zones.
            if (std::hypot(px - 20400., pz - 2400.) < 72. ||
                std::hypot(px - (-14700.), pz - (-1400.)) < 95.)
              continue;
            include({i, j},
                    Chart::patch(region.at(px, pz),
                                 runner_obstacles::bioPick(seed, 3) * 2. * pi),
                    seed, &Grove::wild);
          }

        // Hero 2: planet-runner-rift (21735, 2744, bearing 0.89)
        if (std::hypot(cx - 21735., cz - 2744.) < 1100.)
          include({INT_MAX, 1}, Chart::patch(region.at(21735., 2744.), .89),
                  5102, &Grove::runnerRift);
        // Hero 3: planet-mountains (18620, 2220, yaw 1.14)
        if (std::hypot(cx - 18620., cz - 2220.) < 2200.)
          include({INT_MAX, 2}, Chart::patch(region.at(18620., 2220.), 1.14),
                  5203, &Grove::riftVista);
        // Hero 4: snow-30cm (-14700, -1400, east = pi/2)
        if (std::hypot(cx - (-14700.), cz - (-1400.)) < 550.)
          include({INT_MAX, 3},
                  Chart::patch(region.at(-14700., -1400.), pi * .5), 5304,
                  &Grove::snowfield);
        // Hero 5: summit-1203m (-18200, -700, south = pi)
        if (std::hypot(cx - (-18200.), cz - (-700.)) < 1400.)
          include({INT_MAX, 4}, Chart::patch(region.at(-18200., -700.), pi),
                  5405, &Grove::summit);
        // Hero 6: planet-runner-ground (20400, 2400, bearing -0.6)
        if (std::hypot(cx - 20400., cz - 2400.) < 450.)
          include({INT_MAX, 5}, Chart::patch(region.at(20400., 2400.), -.6),
                  5506, &Grove::runnerOverlook);
      }

      for (auto it = groves.begin(); it != groves.end();) {
        if (std::find(wanted.begin(), wanted.end(), it->first) == wanted.end())
          it = groves.erase(it);
        else
          ++it;
      }

      active.clear();
      controllers.clear();
      animatedFauna.clear();
      instances.clear();
      for (const auto &entry : groves)
        for (const Site &s : entry.second) {
          if (g.hasOutposts() && s.support != Support::Air &&
              g.outpostEcology(normalized(s.pose.foot)).cleared)
            continue;
          active.push_back(s);
          auto &inst = instances.emplace_back();
          inst.asset = assets[s.species];
          inst.scale = s.pose.scale;
          inst.useCustomTransform = true;
          inst.parkedVehicle =
              (s.support != Support::Air && !isFauna(s.species));
          inst.glacialIce = isIce(s.species);
          inst.frostBasalt = isFrostBasalt(s.species);
          inst.alpineFlora = isAlpineFlora(s.species);
          inst.highlandsFauna = isFauna(s.species);
          inst.windSway = s.species == KrummholzPine ||
                          s.species == OchreSedge || s.species == CrimsonShrub;
          inst.windPhase = s.phase;
          inst.maxDrawDistance = s.maxDistance;
          inst.faunaPose = 0; // Pure Stage 2 GPU Point-Skeleton skinning for fauna!
          if (auto rk = rigKindFor(s.species)) {
            controllers.emplace_back(std::in_place, *rk, s.phase, s.sentinel);
            animatedFauna.push_back(instances.size() - 1);
            updateFaunaInstance(inst, s, *controllers.back(), g, frame.time,
                                observerD, observerVel);
          } else {
            controllers.emplace_back(std::nullopt);
            assignStatic(inst, s);
          }
        }
      terrainRevision = ~voxels.revision();
      publishSolids();
      ++populations;
    }

    for (size_t i : animatedFauna)
      updateFaunaInstance(instances[i], active[i], *controllers[i], g,
                          frame.time, observerD, observerVel);
    if (terrainRevision != voxels.revision()) {
      terrainRevision = voxels.revision();
      for (auto &inst : instances) {
        Axis site = normalized(inst.anchorD());
        inst.excavated = voxels.disturbedSurface(site);
      }
    }
  }
};

} // namespace planet::highlands
