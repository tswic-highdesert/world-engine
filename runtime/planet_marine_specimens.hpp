#pragma once
#include "pbr_asset.hpp"
#include "planet_reef.hpp"
#include "planet_sites.hpp"

namespace planet::specimens {
enum Species {
  Smoker,
  Fissure,
  Pillow,
  Arch,
  Nodules,
  Clams,
  Riftia,
  Pompeii,
  Basket,
  Chalice,
  Pen,
  Crinoid,
  Angler,
  VentCrab,
  Leviathan,
  Octopod,
  Ledge,
  Cave,
  Rubble,
  Holdfast,
  Pods,
  Barrel,
  Tubes,
  Barnacles,
  Fan,
  Vases,
  Polyps,
  WormShelf,
  AmbushFish,
  Prowler,
  SpiderCrab,
  Ray,
  Count
};
constexpr std::array<const char *, Count> names{
    {"black-smoker-chimney",
     "fissure-sulfide-mound",
     "pillow-lava-basalt",
     "sulfur-fissure-arch",
     "manganese-nodule-cluster",
     "vent-clam-bed-outcrop",
     "riftia-tube-worm-cluster",
     "pompeii-sulfide-worm-colony",
     "euplectella-glass-sponge",
     "stalked-chalice-glass-sponge",
     "bioluminescent-sea-pen",
     "abyssal-stalked-crinoid",
     "abyssal-angler-predator",
     "blind-vent-crab",
     "abyssal-leviathan-eel",
     "abyssal-dumbo-octopod",
     "canyon-basalt-overhang-ledge",
     "sea-cave-basalt-arch",
     "urchin-shell-rubble-mound",
     "giant-kelp-holdfast-anchor",
     "kelp-pneumatocyst-pod-cluster",
     "giant-chimney-barrel-sponge",
     "wall-tube-sponge-colony",
     "cliff-barnacle-bivalve-cluster",
     "twilight-gorgonian-coral-fan",
     "deep-vase-sponge-cluster",
     "biolum-crevice-polyp-crust",
     "calcified-tubeworm-rock-shelf",
     "kelp-leaf-ambush-predator",
     "canyon-eel-prowler",
     "benthic-spider-crab",
     "twilight-kelp-ray"}};
inline const char *directory(Species s) {
  return s < Ledge ? "abyssal-vents" : "kelp-canyon";
}
inline bool animal(Species s) {
  return (s >= Angler && s <= Octopod) || s >= AmbushFish;
}
inline bool crab(Species s) { return s == SpiderCrab || s == VentCrab; }
inline bool wall(Species s) {
  return s == Ledge || s == Tubes || s == Barnacles || s == Polyps ||
         s == WormShelf;
}
// The species stream in two packs of sixteen: the abyssal vents from Smoker
// and the kelp canyon from Ledge.
constexpr int packSize = 16;
// The pack an eye `height` metres above sea level streams over a sea bed at
// `bed` metres: Smoker in the deep, Ledge on the shelf, -1 for neither.
// shelf() says whether a canyon shelf lies there and is asked only where it
// decides. A Smoker pack that is already held stays across a few metres of its
// boundary, so an eye hovering there does not swap packs.
template <class Shelf>
inline int packAt(double height, double bed, bool holdsSmoker, Shelf &&shelf) {
  if (height >= -.4)
    return -1;
  double hold = holdsSmoker ? 12. : 0.;
  if (bed < -120. + hold && height < -60. + hold && height - bed < 140. + hold)
    return Smoker;
  if (bed >= -120. && (bed < -25. || (bed < -5. && shelf())))
    return Ledge;
  return -1;
}
// The first other pack the eye reaches within `horizons` seconds on a straight
// course, or -1. packOf(position) is the pack an eye at that position streams.
template <class PackOf>
inline int packAhead(Axis eye, Axis velocity, int held, PackOf &&packOf,
                     std::initializer_list<double> horizons = {1.5, 3., 4.5, 6., 8.}) {
  // A drifting eye is going nowhere soon enough to fetch for.
  if (inner(velocity, velocity) < .25)
    return -1;
  for (double seconds : horizons) {
    int pack = packOf(eye + velocity * seconds);
    if (pack >= 0 && pack != held)
      return pack;
  }
  return -1;
}
// Shipping LOD0 rim centres in cooked metres (+Y up, -Z forward).
constexpr std::array<Axis, 2> throats{{{.49, 7.87, -.075}, {-.43, 7.53, .035}}};
struct Site {
  Axis up, side, ahead;
  Axis radial(double x, double z) const {
    return normalized(up + (side * x + ahead * z) * (1. / radius));
  }
};
inline Site site(Axis n, Axis bearing) {
  Axis up = normalized(n), side = normalized(wedge(bearing, up));
  return {up, side, wedge(up, side)};
}
enum Habitat { Vents, Trench, Kelp, Canyon };
inline Site survey(Habitat habitat) {
  if (habitat == Canyon)
    return site({.084104404, .204855037, -.975172222}, {-.16, -.97, -.21});
  const auto &s = marineSites[habitat == Kelp ? 1 : habitat == Vents ? 2 : 3];
  return site(axis(s.radial), axis(s.bearing));
}
struct Colony {
  Species species;
  double x, z, scale = 1., yaw = 0., clearance = 0.;
};
// Metres from the surveyed transects. Large vent structures are supplied by
// the live ecosystem scatter, which also locates their procedural fallbacks.
inline constexpr Colony vents[]{
    {Pillow, -3.65, 5.55, 1.66, .55},  {Pillow, -4.55, 6.95, 1.44, 1.4},
    {Fissure, 2.8, 9.8, .92, -.4},     {Fissure, -3.1, 10.6, .88, .9},
    {Clams, 3.05, 3.60, 1.14, -.55},   {Clams, 3.60, 4.45, 1.02, .35},
    {Riftia, 2.55, 4.15, 1.48, -.25},  {Riftia, 3.25, 4.95, 1.42, .65},
    {Riftia, 2.35, 5.75, 1.16, 1.15},  {Riftia, -2.72, 3.72, 1.38, 2.15},
    {Riftia, -3.45, 5.05, 1.24, 1.65}, {Riftia, -3.80, 6.65, 1.06, 1.8},
    {Pompeii, -1.9, 4.1, 1.22},        {Pompeii, 1.4, 4.4, 1.15, 1.3},
    {VentCrab, -1.15, 6.20, 1.22, .65},
    {VentCrab, -2.25, 6.85, 1.18, 1.15},
    {VentCrab, -1.55, 6.65, 1.12, .25},
    {Angler, -3.05, 6.50, 1.92, .40, 5.85},
    {Leviathan, 7.6, 22.5, .92, 1.45, 5.8}};
inline constexpr Colony trench[]{
    // Dense glossy obsidian manganese nodule carpet flanking the central dark ooze trail.
    {Nodules, -1.6, 3.6, 1.45},        {Nodules, .95, 4.45, 1.32, 1.9},
    {Nodules, -.55, 2.4, 1.38, .8},    {Nodules, .38, 3.05, 1.40, 2.6},
    {Nodules, -1.1, 4.7, 1.60, 1.2},   {Nodules, 1.65, 5.20, 1.48, .4},
    {Nodules, -2.5, 5.4, 1.52, 2.2},   {Nodules, 2.3, 5.9, 1.55, 1.4},
    {Nodules, -1.3, 6.5, 1.65, 3.1},   {Nodules, -.95, 2.0, 1.30, 1.7},
    {Nodules, -2.2, 4.3, 1.48, .5},    {Nodules, -1.8, 2.9, 1.35, 2.9},
    {Nodules, 2.05, 2.85, 1.32, 1.1},  {Nodules, 1.95, 4.65, 1.42, 2.4},
    {Nodules, -2.9, 6.6, 1.62, .9},    {Nodules, 1.8, 6.9, 1.60, 2.0},
    {Nodules, -.7, 5.8, 1.45, 1.5},    {Nodules, .85, 6.0, 1.40, .3},
    {Nodules, -2.6, 3.4, 1.35, 2.1},   {Nodules, 2.9, 6.8, 1.55, 1.6},
    {Nodules, -1.35, 3.15, 1.30, .7},  {Nodules, 1.55, 3.85, 1.28, 2.2},
    {Pillow, 5.4, 8.8, .92, 1.8},      {Riftia, 3.35, 6.65, 1.08, .2},
    {Riftia, -3.55, 7.95, 1.04, 2.5},  {Clams, 2.55, 3.60, .98, 1.65},
    {Clams, 3.15, 4.55, .90, 1.95},    {Basket, -2.52, 3.45, 3.45, .45},
    {Chalice, -1.36, 3.85, 1.14, .25}, {Pen, -2.28, 2.98, 1.24, 2.6},
    {Pen, -1.56, 2.88, 1.02, 4.2},     {Crinoid, -2.85, 4.35, 1.52, 1.2},
    {Crinoid, -2.42, 4.85, 1.38, 2.4},
    {Angler, -3.55, 6.45, 1.72, .28, 3.55},
    {VentCrab, 1.04, 3.55, 1.36, .22},
    {Octopod, -1.28, 4.55, 2.15, -.42, 2.25},
    {Leviathan, -5.25, 18.8, 1.12, 2.75, 8.15}};
inline constexpr Colony kelp[]{{Holdfast, -4.2, 5.8, 1.56, .8},
                               {Holdfast, 3.6, 4.3, 1.72, 2.1},
                               {Holdfast, -2.0, 4.9, 1.38, 1.4},
                               {Tubes, -4.3, 5.1, 1.38, .4},
                               {Barrel, -5.2, 5.8, .90, .5},
                               {Tubes, 3.3, 3.9, 1.52, 2.3},
                               {Barrel, 4.1, 4.2, 1.06, 2.1},
                               {Barnacles, -4.0, 5.8, 1.38},
                               {Barnacles, -4.7, 4.8, 1.42, .2},
                               {Barnacles, 3.6, 4.2, 1.52, 1.9},
                               {Polyps, -4.3, 5.7, .72, .6},
                               {Polyps, -5.4, 5.1, .75, .9},
                               {Polyps, 3.4, 4.0, 1.05, 2.5},
                               {Fan, 4.6, 6.8, 1.02, .6},
                               {Cave, 11.8, 17., .69, -.42},
                               {Vases, -5.6, 7.6, 1.12},
                               {AmbushFish, -2.6, 7.0, 1.15, 2.7, 14.4},
                               {Ray, 8.2, 13.8, 1.62, .95, 25.5},
                               {SpiderCrab, -2.2, 4.2, .85},
                               {Prowler, -6., 19., 1., .5, 10.}};
inline constexpr Colony canyon[]{{Cave, -1.92, 7.72, .43, -.26},
                                 {Ledge, -2.24, 8.20, .44},
                                 {Rubble, -1.52, 6.15, 1.24, .55},
                                 {Holdfast, .65, 9.6, .92, .3},
                                 {Holdfast, 1.65, 10.6, .88, 1.4},
                                 {Barrel, 2.32, -.98, .44, .45},
                                 {Tubes, -.18, 7.45, 1.36},
                                 {Barnacles, .24, 7.82, 1.38},
                                 {Barnacles, 2.68, -1.05, .66, .4},
                                 {WormShelf, -3.1, 8.6, 1.14},
                                 {Polyps, -1.50, 6.85, 1.15},
                                 {Vases, -2.12, 5.65, 1.24, .4},
                                 {Fan, 1.72, -.72, .82, .7},
                                 {Prowler, -3.9, 7.7, 1.14, 2.9, 7.1},
                                 {Ray, -7.8, 9.2, 1.26, .9, 7.2},
                                 {SpiderCrab, -1.02, 5.78, 1.20, 1.65},
                                 {AmbushFish, 4.8, 22., .95, .7, 4.}};
template <class Emit> void colonies(Habitat h, Emit emit) {
  auto group = [&](const auto &g) {
    for (const auto &c : g)
      emit(c);
  };
  switch (h) {
  case Vents:
    group(vents);
    break;
  case Trench:
    group(trench);
    break;
  case Kelp:
    group(kelp);
    break;
  case Canyon:
    group(canyon);
    break;
  }
}
struct Pose {
  Axis foot;
  marine::Basis axes;
  double scale;
  Axis point(Axis p) const { return foot + axes.apply(p) * scale; }
};
inline Axis stipeSocket(const pbr_asset::Package &holdfast) {
  const auto &vertices = holdfast.vertices;
  auto tip = std::max_element(
      vertices.begin(), vertices.end(),
      [](const auto &a, const auto &b) { return a.pos.y < b.pos.y; });
  return axis(tip->pos);
}
inline Pose mountPods(Pose base, Axis socket) {
  base.foot = base.point(socket - Axis{0, .07, 0});
  return base;
}

struct FlangeMount {
  Species species = Pompeii;
  Axis position{}; // chimney-local metres (+Y up, -Z forward)
  Axis normal{};   // smoothed local outward/upward flange surface normal
  double scale = 1.;
  float phase = 0.f;
  int tier = 0; // 0=base shoulder, 1..3=overhanging sulfide flanges, 4=thermal rim
};

// Extract deterministic colony attachment points directly from the shipping
// LOD0 stepped sulfide flanges and thermal rims of black-smoker-chimney.
inline std::vector<FlangeMount>
measureSmokerFlanges(const pbr_asset::Package &chimney) {
  std::vector<FlangeMount> mounts;
  if (chimney.vertices.empty())
    return mounts;
  std::vector<uint32_t> lodVerts;
  if (!chimney.lods.empty() && !chimney.submeshes.empty() &&
      !chimney.indices.empty()) {
    std::vector<uint8_t> seen(chimney.vertices.size(), 0);
    const auto &l0 = chimney.lods[0];
    for (uint32_t s = 0; s < l0.submeshCount; ++s) {
      const auto &sm = chimney.submeshes.at(l0.firstSubmesh + s);
      for (uint32_t k = 0; k < sm.indexCount; ++k) {
        uint32_t idx = chimney.indices[sm.firstIndex + k];
        if (idx < seen.size() && !seen[idx]) {
          seen[idx] = 1;
          lodVerts.push_back(idx);
        }
      }
    }
  }
  if (lodVerts.empty()) {
    lodVerts.resize(chimney.vertices.size());
    for (size_t i = 0; i < lodVerts.size(); ++i)
      lodVerts[i] = uint32_t(i);
  }
  struct SlotSpec {
    float yMin, yMax, targetAngle;
    Species species;
    double scale;
    float phase;
    int tier;
  };
  constexpr std::array<SlotSpec, 16> slots{{
      // Tier 0: lower sulfide shoulder ledges (lush crimson Riftia + Pompeii crusts)
      {0.85f, 1.45f, -2.25f, Riftia, 0.56, 0.41f, 0},
      {0.85f, 1.45f, -0.75f, Pompeii, 1.38, 1.13f, 0},
      {0.85f, 1.45f, 0.85f, Riftia, 0.52, 2.07f, 0},
      {0.85f, 1.45f, 2.35f, Pompeii, 1.32, 3.19f, 0},
      // Tier 1: lower overhanging sulfide flange (broadest stepped shelf)
      {2.95f, 3.45f, -2.05f, Pompeii, 1.32, 0.88f, 1},
      {2.95f, 3.45f, -0.45f, Riftia, 0.46, 1.74f, 1},
      {2.95f, 3.45f, 1.05f, Pompeii, 1.28, 2.61f, 1},
      {2.95f, 3.45f, 2.55f, Riftia, 0.42, 3.92f, 1},
      // Tier 2: middle overhanging sulfide flange
      {4.15f, 4.70f, -2.55f, Pompeii, 1.24, 0.53f, 2},
      {4.15f, 4.70f, -1.05f, Pompeii, 1.18, 1.49f, 2},
      {4.15f, 4.70f, 0.40f, Riftia, 0.36, 2.84f, 2},
      {4.15f, 4.70f, 1.85f, Pompeii, 1.16, 4.15f, 2},
      // Tier 3: upper thermal sulfide flange right below the glowing throats
      {5.35f, 6.05f, -1.85f, Pompeii, 1.12, 0.96f, 3},
      {5.35f, 6.05f, -0.25f, Pompeii, 1.08, 2.28f, 3},
      {5.35f, 6.05f, 1.50f, Pompeii, 1.04, 3.67f, 3},
      // Tier 4: hot summit rim shoulder flanking the twin vent mouths
      {6.05f, 6.78f, -0.85f, Pompeii, 0.94, 4.82f, 4},
  }};
  auto angleDiff = [](float a, float b) {
    float d = std::remainder(a - b, 6.2831853f);
    return std::abs(d);
  };
  for (const auto &slot : slots) {
    float maxR = 0.f;
    for (uint32_t idx : lodVerts) {
      const auto &v = chimney.vertices[idx];
      if (v.pos.y < slot.yMin || v.pos.y > slot.yMax || v.normal.y < 0.42f)
        continue;
      float ang = std::atan2(v.pos.z, v.pos.x);
      if (angleDiff(ang, slot.targetAngle) > 0.68f)
        continue;
      maxR = std::max(maxR, std::hypot(v.pos.x, v.pos.z));
    }
    if (maxR < 0.25f)
      continue;
    int bestIdx = -1;
    float bestScore = -1e9f;
    for (uint32_t idx : lodVerts) {
      const auto &v = chimney.vertices[idx];
      if (v.pos.y < slot.yMin || v.pos.y > slot.yMax || v.normal.y < 0.45f)
        continue;
      float ang = std::atan2(v.pos.z, v.pos.x);
      float ad = angleDiff(ang, slot.targetAngle);
      if (ad > 0.62f)
        continue;
      float r = std::hypot(v.pos.x, v.pos.z);
      float rf = r / maxR;
      if (rf < 0.56f || rf > 0.96f)
        continue;
      float radialOut = (r > 1e-4f)
                            ? (v.pos.x * v.normal.x + v.pos.z * v.normal.z) / r
                            : 0.f;
      // Favor outer-lip horizontal/gently outward-tilted flange shelves.
      float shelfScore = 1.6f * (1.f - std::abs(rf - 0.80f)) +
                         1.1f * std::min(1.f, v.normal.y) +
                         0.45f * std::max(-0.15f, radialOut) - 0.85f * ad;
      if (shelfScore > bestScore) {
        bestScore = shelfScore;
        bestIdx = int(idx);
      }
    }
    if (bestIdx < 0)
      continue;
    const V3 seedPos = chimney.vertices[size_t(bestIdx)].pos;
    Axis sumPos{}, sumNorm{};
    double count = 0.;
    for (uint32_t idx : lodVerts) {
      const auto &v = chimney.vertices[idx];
      if (v.normal.y < 0.35f)
        continue;
      V3 d = v.pos - seedPos;
      float d2 = dot(d, d);
      if (d2 > 0.16f * 0.16f)
        continue;
      double w = 1. - std::sqrt(double(d2)) / 0.18;
      sumPos = sumPos + axis(v.pos) * w;
      sumNorm = sumNorm + axis(v.normal) * w;
      count += w;
    }
    Axis pos = count > 0. ? sumPos * (1. / count) : axis(seedPos);
    Axis nrm = count > 0. && marine::magnitude(sumNorm) > 1e-4
                   ? normalized(sumNorm)
                   : normalized(axis(chimney.vertices[size_t(bestIdx)].normal));
    mounts.push_back({slot.species, pos, nrm, slot.scale, slot.phase, slot.tier});
  }
  return mounts;
}

// Seat a worm colony directly onto a chimney flange anchor, respecting its
// smoothed flange normal and embedding its dark mineral holdfast seamlessly.
inline Pose mountFlange(const Pose &chimney, const FlangeMount &m,
                        V3 specimenLow) {
  double worldScale = m.scale * chimney.scale;
  Axis flangeNorm = normalized(chimney.axes.apply(m.normal));
  Axis chimneyUp = normalized(chimney.axes.y);
  // Encrusting Pompeii colonies hug the flange plane tightly; taller Riftia
  // tubes lean outward off the ledge while growing buoyantly upward.
  double normBlend = m.species == Pompeii ? 0.74 : 0.44;
  Axis up = normalized(flangeNorm * normBlend + chimneyUp * (1. - normBlend));
  Axis localRadial{m.position.x, 0., m.position.z};
  Axis outward = marine::magnitude(localRadial) > 1e-4
                     ? normalized(chimney.axes.apply(localRadial))
                     : chimney.axes.z * -1.;
  Axis proj = outward - up * inner(outward, up);
  if (marine::magnitude(proj) < 0.05)
    proj = chimney.axes.x - up * inner(chimney.axes.x, up);
  // Cooked assets face -Z, so local +Z points inward toward the chimney axis.
  Axis back = normalized(proj) * -1.;
  Axis right = normalized(wedge(up, back));
  back = wedge(right, up);
  double recess = (m.species == Pompeii ? 0.045 : 0.068) * worldScale;
  Axis foot = chimney.point(m.position) -
              flangeNorm * (recess + double(specimenLow.y) * worldScale);
  return {foot, {right, up, back}, worldScale};
}

// Warm hydrothermal flange & summit rim rings around a placed chimney for
// Rimicaris vent shrimp vortex swarms.
struct WarmRimSpec {
  Axis center{};
  Axis up{};
  float radius = 1.f;
  float heat = 1.f;
};

inline std::array<WarmRimSpec, 4> measureSmokerWarmRims(const Pose &chimney) {
  Axis up = normalized(chimney.axes.y);
  float s = float(chimney.scale);
  return {{{chimney.point({0., 3.22, 0.}), up, 1.55f * s, 0.65f},
           {chimney.point({0., 4.45, 0.}), up, 1.32f * s, 0.78f},
           {chimney.point({0., 5.68, 0.}), up, 1.15f * s, 0.90f},
           {chimney.point({0.04, 7.42, -0.02}), up, 0.88f * s, 1.00f}}};
}
inline bool submerged(const Pose &p, V3 low, V3 high) {
  // Project the oriented bounds onto the radial at the foot, including the
  // overhanging lip of a rear-mounted shelf.
  Axis radial = normalized(p.foot), half = axis(high - low) * .5;
  double top = inner(p.point(axis((high + low) * .5f)), radial) +
               p.scale * (std::abs(inner(radial, p.axes.x)) * half.x +
                          std::abs(inner(radial, p.axes.y)) * half.y +
                          std::abs(inner(radial, p.axes.z)) * half.z);
  return top < radius - .15;
}
template <class Ground>
Pose pose(const Site &chart, Colony c, V3 low, V3 high, double time,
          Ground ground) {
  double x = c.x, z = c.z;
  Axis right = chart.side * std::cos(c.yaw) + chart.ahead * std::sin(c.yaw);
  if (animal(c.species)) {
    double speed = crab(c.species) ? .19 : c.species == Leviathan ? .095 : .24;
    double phase = c.yaw + time * speed;
    double reach = crab(c.species) ? .44 : c.species == Leviathan ? 4.6 : 1.65;
    x += reach * std::sin(phase);
    z += .56 * reach * std::cos(phase);
    Axis heading =
        chart.side * std::cos(phase) - chart.ahead * (.56 * std::sin(phase));
    right = normalized(wedge(heading, chart.up));
    if (!crab(c.species)) {
      Axis n = chart.radial(x, z), back = normalized(wedge(right, n));
      double bed = ground(n);
      double altitude =
          std::max(bed - low.y * c.scale + .08,
                   std::min(-.45 - high.y * c.scale,
                            bed + c.clearance + .21 * std::sin(phase * 2.)));
      return {n * (radius + altitude), {wedge(n, back), n, back}, c.scale};
    }
  }
  Axis n = chart.radial(x, z);
  double span = std::max(.12, .32 * double(high.x - low.x) * c.scale);
  if (c.species == Cave || c.species == Arch) {
    // Keep the passage upright. Both piers meet rock, even when the upper
    // pier is partly buried in the bank.
    Axis back = normalized(wedge(right, n));
    right = wedge(n, back);
    Axis pier = right * (.34 * (high.x - low.x) * c.scale / radius);
    double floor = std::min({ground(n), ground(normalized(n + pier)),
                             ground(normalized(n - pier))});
    // A sea cave is cut into its bank, so its sill sits below the lowest
    // pier contact.
    double sill = c.species == Cave ? .05 * double(high.y - low.y) : .04;
    return {n * (radius + floor - (low.y + sill) * c.scale),
            {right, n, back},
            c.scale};
  }
  auto seat = reef::seat(n, right, span, .025 * c.scale, ground);
  marine::Basis axes{seat.right, seat.up, seat.back};
  if (wall(c.species)) {
    // Rear mounting plane is local Z=0. Local -Z follows the face normal.
    // A wall socket contacts the face at its centre. The lowest support
    // across a floor footprint can lie several metres down a shelf break.
    // Overhangs sink two fifths of their depth into the face so the shelf
    // reads as part of the wall rather than a block bolted onto it.
    double recess = c.species == Ledge ? -.4 * double(low.z) : 0.;
    seat.foot = n * (radius + ground(n)) - seat.up * ((.04 + recess) * c.scale);
    Axis up = n - seat.up * inner(n, seat.up);
    if (marine::magnitude(up) < .05)
      up = seat.back;
    axes.z = seat.up * -1.;
    axes.x = normalized(wedge(up, axes.z));
    axes.y = wedge(axes.z, axes.x);
  } else
    seat.foot = seat.foot - seat.up * (low.y * c.scale);
  return {seat.foot, axes, c.scale};
}
// Complementary screen-door coverage either side of the PBR renderer's
// radius-normalized 22 and 85 metre LOD thresholds.
template <class Emit> void lods(float d, Emit emit) {
  for (int i = 0; i < 2; ++i) {
    float threshold = i == 0 ? 22.f : 85.f, width = threshold * .12f;
    float t = (d - threshold + width) / (2.f * width);
    if (t <= 0.f) {
      emit(i, 1.f);
      return;
    }
    if (t < 1.f) {
      emit(i, 1.f - t);
      emit(i + 1, -(1.f - t));
      return;
    }
  }
  emit(2, 1.f);
}
} // namespace planet::specimens
