#pragma once
#include "common.hpp"
#include <array>
#include <string>

namespace planet {
inline bool voxelShot(const std::string &shot) {
  if (shot == "planet-voxel-tunnel")
    return true;
  for (auto name : {"planet-voxel-breach", "planet-voxel-dam", "planet-voxel-pit"})
    for (auto stage : {"", "-before", "-during", "-after"})
      if (shot == std::string(name) + stage)
        return true;
  return false;
}
struct Destination {
  const char *shot, *name;
};
constexpr std::array<Destination, 42> destinations{
    {{"planet", "Orbit"},
     {"planet-jungle", "Monsoon lowlands"},
     {"planet-desert", "Glass Dune Sea"},
     {"desert-erg-mesa", "Erg dunes and mesa arch"},
     {"desert-evaporite", "Evaporite salt pan"},
     {"desert-haboob-canyon", "Haboob canyon storm"},
     {"desert-sand-close", "Glass sand at 0.3 m"},
     {"desert-salt-close", "Halite crust at 0.3 m"},
     {"desert-flight", "Glass Dune Sea at 3 km"},
     {"planet-mountains", "Rift highlands"},
     {"planet-storm", "Storm front"},
     {"planet-dust", "Dust front"},
     {"ocean-storm-deck", "Storm deck"},
     {"ocean-waterline", "Storm waterline"},
     {"ocean-snell", "Snell's window"},
     {"ocean-deck", "Offshore swell"},
     {"ocean-500m", "Offshore 500 m"},
     {"ocean-3km", "Offshore 3 km"},
     {"ocean-boat-storm", "Storm survey vessel"},
     {"ocean-sub-dive", "Shelf submersible"},
     {"ocean-wildlife", "Reef school"},
     {"ocean-dredge-plume", "Nodule dredge"},
     {"ocean-shelf", "Continental shelf"},
     {"ocean-reef", "Sunlit reef"},
     {"ocean-kelp", "Giant kelp forest"},
     {"ocean-vents", "Hydrothermal vent field"},
     {"ocean-trench", "Abyssal ooze terrace"},
     {"ocean-coast-surf", "Coastal breakers"},
     {"ocean-canyon", "Submerged shelf wall"},
     {"planet-season-woodland", "Northern woodland"},
     {"planet-season-floor", "Northern woodland floor"},
     {"planet-migration", "Continental migration"},
     {"planet-season-far", "High orbit"},
     {"tide-gate", "Tide Gate"},
     {"tide-flats", "Monsoon mudflats"},
     {"tide-surge-super", "Landward flats"},
     {"tide-seam", "Tide Gate descent"},
     {"moon-phases", "Lunar terminator"},
     {"moon-rise", "Moonrise"},
     {"moon-eclipse", "Lunar eclipse photograph"},
     {"moon-orbit", "Lunar orbit"},
     {"desert-arch-shaft", "Low sun through the mesa arch"}}};

// Undersea quick jumps, in F12 cycle order; Shift+F1..F6 pick one directly.
constexpr std::array<Destination, 6> underseaJumps{
    {{"ocean-reef", "Sunlit Coral Reef"},
     {"ocean-kelp", "Twilight Kelp Canyon"},
     {"ocean-vents", "Abyssal Hydrothermal Vents"},
     {"ocean-trench", "Deep Abyssal Trench"},
     {"ocean-sub-dive", "Submarine Dive"},
     {"ocean-coast-surf", "Coastal Surf & Tidepools"}}};
// Surveyed habitat cameras. Height is measured from the local seabed or
// beach, so each location uses the same terrain that roots its specimens.
struct MarineSite {
  Destination destination;
  V3 radial, bearing;
  float eyeHeight, pitch, fov;
};
constexpr std::array<MarineSite, 5> marineSites{
    {{{"ocean-reef", "Sunlit reef"},
      {.65955498f, .75093999f, .03280851f},
      {.66f, -.58f, .47f},
      1.65f,
      .085f,
      1.32f},
     {{"ocean-kelp", "Giant kelp forest"},
      {.66148509f, .74893549f, .03915493f},
      {-.55f, .63f, .52f},
      11.4f,
      .65f,
      1.22f},
     {{"ocean-vents", "Hydrothermal vent field"},
      {.888814714f, -.347521923f, -.298725490f},
      {-.364179161f, -.931328910f, 0},
      2.8f,
      .164f,
      1.12f},
     {{"ocean-trench", "Abyssal ooze terrace"},
      {-.610207893f, .374789065f, -.697982438f},
      {.608177637f, .786211489f, -.109505505f},
      1.45f,
      .14f,
      1.08f},
     {{"ocean-coast-surf", "Coastal breakers"},
      {.661295438f, .749249692f, .036238696f},
      {.713907594f, -.613910182f, -.336823747f},
      4.3f,
      -.26f,
      1.12f}}};
// Across the reef channel the shelf drops far enough to keep a full-grown
// basalt arch submerged. The wildlife survey retains its original transect.
constexpr MarineSite reefChannel{{"ocean-reef", "Sunlit reef"},
    {.6597417908f, .7508544809f, .0309567110f},
    {-.7431654830f, .6580251435f, -.1212764423f}, 2.6f, .085f, 1.30f};
// Proof shots of the Cliff Runner. Each starts the animal at an offset in
// metres on the tangent plane of a region and flies or stands it through a
// short lead-in, so the frame catches it in the middle of something.
struct RunnerSite {
  const char *shot, *name;
  int region;          // 0 monsoon lowlands, 1 Glass Dune Sea, 2 Rift highlands
  float east, north;   // from the region's centre
  float bearing;       // heading, radians from north toward east
  float height;        // above the surface; 0 stands the animal on it
  float speed;         // airspeed at the start
  float glide;         // seconds flown hands-off
  float hold;          // then seconds with the controls below held
  float bank, pitch;   // those controls, -1..1
  bool beat, flare;
  float orbitYaw, orbitPitch, zoom; // where the chase camera sits
  double hour;         // planetary seconds added to --time: the site's best light
  float level = 0;     // if positive, start at this altitude instead of `height`
};
// A low banking pass over the tidal shallows toward the great window of the
// Tide Gate, the afternoon sun behind and the animal's shadow on the water.
constexpr RunnerSite tideGateRun{"planet-runner", "Tide Gate", 0, 3150, 5090,
                                 -1.047f, 3.5f, 13, 1, .7f, .4f, .05f, false,
                                 false, -.35f, -.12f, 1.3f, 0};
// The crossing threads an existing rosette, grass, sorrel and fern colony.
constexpr RunnerSite brushRun{"planet-brush-run", "Monsoon understory crossing",
                              0, 260, 4804.15f, 1.985f, 0, 0, 0, .40f, 0, 1.f,
                              false, false, 0, 0, 1.f, 0};
// Mid-collision & reactive understory action proof in the jungle-floor grove:
// sprints from beside the foreground crimson rosette onto the hollow nurse log.
constexpr RunnerSite jungleActionRun{"jungle-collision-sway", "Monsoon obstacle vault & sway",
                                     0, 267.03f, 4799.26f, -.296f, 0, 0, 0, .55f, 0, 1.f,
                                     false, false, 0, 0, 1.f, 0};
constexpr std::array<RunnerSite, 14> runnerSites{
    {tideGateRun,
     {"planet-runner-monsoon", tideGateRun.name, 0, tideGateRun.east,
      tideGateRun.north, tideGateRun.bearing, tideGateRun.height,
      tideGateRun.speed, tideGateRun.glide, tideGateRun.hold, tideGateRun.bank,
      tideGateRun.pitch, false, false, tideGateRun.orbitYaw,
      tideGateRun.orbitPitch, tideGateRun.zoom, 0},
     // Morning on the Rift's south-east wall: along a basalt riser with the
     // lake 500 m below, close enough for the wall to take the shadow.
     {"planet-runner-rift", "Rift highlands", 2, 21713, 2726, .89f, 0, 13, 1.4f,
      .8f, -.2f, .05f, false, false, -.6f, .15f, 1.4f, 15000, 526},
     // A wing's width above a dune of the Glass Dune Sea.
     {"planet-runner-dunes", "Glass Dune Sea", 1, -300, -2400, -1.05f, 3, 13,
      1.2f, .5f, .12f, 0, false, false, -.55f, -.26f, 1.1f, 0},
     // Standing on a basalt overlook bench above the same lake.
     {"planet-runner-ground", "Rift overlook", 2, 20400, 2400, -.6f, 0, 0, 1.5f,
      0, 0, 0, false, false, .9f, -.42f, .9f, 15000},
     // Bounding gallop along the basalt overlook bench above the Rift lake.
     {"planet-runner-run", "Rift gallop", 2, 20400, 2400, -.6f, 0, 0, .4f, 2.8f,
      .15f, 1.f, false, false, .78f, -.16f, 1.05f, 15000},
     // Exact 90-degree side profile during a full straight-line gallop on the Rift overlook.
     {"planet-runner-side", "Rift side gallop", 2, 20400, 2400, -.6f, 0, 0, .2f,
      2.6f, 0.f, 1.f, false, false, 1.5708f, -.06f, .95f, 15000},
     // Climbing a sheer basalt wall on the Rift's south-east riser.
     {"planet-runner-climb", "Rift basalt climb", 2, 21713, 2726, 2.35f, 0, 0,
      .2f, 7.6f, 0, 1.f, false, false, -.85f, -.08f, 1.05f, 15000},
     // Midnight Rift overlook: live dark adaptation, tapetum lucidum eyeshine,
     // and first automatic Pinna-Pulse acoustic contour wave.
     {"planet-runner-night-adapt", "Midnight Rift overlook", 2, 20400, 2400,
      -.6f, 0, 0, .6f, 0.f, 0.f, 0.f, false, false, .9f, -.35f, .92f, 24900},
     // Midnight Rift gallop across the basalt bench with sweeping echolocation.
     {"planet-runner-night-run", "Midnight Rift gallop", 2, 20400, 2400, -.6f,
      0, 0, .2f, 2.6f, .08f, 1.f, false, false, .72f, -.14f, 1.05f, 24900},
     // Midnight Rift wall flight along hexagonal basalt columns with periodic
     // acoustic cliff-edge pulses.
     {"planet-runner-night-rift", "Midnight Rift wall", 2, 21713, 2726, .89f, 0,
      13, 1.4f, .8f, -.2f, .05f, false, false, -.58f, .14f, 1.38f, 24900,
      526},
     // Sunlit close-up planted side silhouette & folded-wing profile evaluation.
     {"planet-runner-hero-side", "Rift overlook hero side", 2, 20400, 2400, -.6f,
      0, 0, 1.5f, 0, 0, 0, false, false, -1.52f, -.10f, .64f, 15000},
     // Full-body climbing grip evaluation from the open-air side of the Rift wall.
     {"planet-runner-climb-grip", "Rift basalt grip", 2, 21713, 2726, 2.35f, 0,
      0, .2f, 7.4f, 0, 1.f, false, false, .78f, -.18f, 1.18f, 15000},
     // Sunlit close-up soaring shoulder-wing-torso fur junction & spread wing.
     {"planet-runner-wing-close", "Rift wing junction close-up", 2, 21713, 2726,
      .89f, 0, 13, 1.4f, .8f, -.2f, .05f, false, false, -.55f, .18f, .78f,
      15000, 526}}};
inline const RunnerSite *runnerSite(const std::string &shot) {
  for (auto &site : runnerSites)
    if (shot == site.shot)
      return &site;
  return nullptr;
}
enum class PrototypeKind { Spider, Runner, RunnerReplay };
struct CreatureSite {
  const char *shot, *name;
  PrototypeKind kind;
  double east, north, bearing;
  uint32_t seed;
  double hour;
  float orbitYaw, orbitPitch, zoom;
  std::array<V3, 10> course; // Chart-space surface points, in metres.
  size_t count;
};
// Survey seed 2107. find_spider_course reproduces the boulder, rock face
// and emergent trunk landmarks. Waypoints follow their exposed contact faces.
constexpr std::array<CreatureSite, 3> creatureSites{{
  {"creature-spider-climb", "Monsoon bluff climb", PrototypeKind::Spider,
   -12361.309852, 5482.605926, 0.f, 2107, 848000., .9f, .42f, 1.7f,
   {{{-2.8f,0,0},{-.31f,1.72f,-.3f},{1.65f,0,-.8f},{0,-.05f,-1.95f},
     {3.7f,-.22f,.1f},{3.604f,1.177f,1.32f},{3.f,4.48f,3.5f},{1.5f,.633f,6.5f},
     {.56f,2,7.615f},{.56f,4,7.65f}}}, 10},
  {"creature-runner-overlay", "Rift gallop skeleton", PrototypeKind::Runner,
   20400, 2400, -.6f, 2107, 15000., .78f, -.16f, 1.05f, {}, 0},
  {"creature-runner-replay", "Rift gallop skin-bound replay",
   PrototypeKind::RunnerReplay,
   20400, 2400, -.6f, 2107, 15000., 1.18f, -.08f, .92f, {}, 0}
}};
inline const CreatureSite *creatureSite(const std::string &shot) {
  for (const auto &site : creatureSites) if (shot == site.shot) return &site;
  return nullptr;
}
inline bool faunaShot(const std::string &shot) {
  for(auto name : {"fauna-fire","fauna-reef","fauna-herd","fauna-spider",
                   "fauna-spider-ground-cliff","fauna-spider-cliff-wall",
                   "fauna-spider-wall-bark","fauna-herd-steer",
                   "fauna-predator-ambush","fauna-predator-pursuit",
                   "fauna-ocean","fauna-hunt","fauna-flyers","fauna-brush"})
    if(shot==name) return true;
  return false;
}
inline bool wildlifeS3Shot(const std::string &shot) {
  for (auto name : {"wildlife-s3-highlands", "wildlife-s3-desert",
                    "wildlife-s3-jungle", "wildlife-s3-kelp"})
    if (shot == name)
      return true;
  return false;
}
inline bool weatherShot(const std::string &shot) {
  for (auto s : {"weather-corner", "weather-corner-close",
                 "weather-corner-60m", "weather-corner-800m", "weather-corner-3km", "weather-rain",
                 "weather-dry-0", "weather-dry-30", "weather-dry-120",
                 "weather-seq-0", "weather-seq-1", "weather-seq-2", "weather-seq-3",
                 "weather-valley-sun", "weather-valley-shade", "weather-lod"})
    if (shot == s)
      return true;
  return false;
}
inline bool outpostEditorShot(const std::string &shot) {
  for (auto s : {"outpost-editor-overview", "outpost-editor-gizmo",
                 "outpost-editor-move-before", "outpost-editor-move-after",
                 "outpost-editor-jungle", "outpost-editor-desert"})
    if (shot == s)
      return true;
  return false;
}
inline bool caveShot(const std::string &shot) {
  return shot == "cave-jungle-arch" || shot == "cave-jungle-interior" ||
         shot == "cave-lava-tube" || shot == "cave-sea-arch";
}
inline bool planetShot(const std::string &shot) {
  if (faunaShot(shot) || wildlifeS3Shot(shot) || weatherShot(shot) ||
      outpostEditorShot(shot) || caveShot(shot))
    return true;
  if (shot == "planet-brush-run" || shot == "planet-brush-control" ||
      shot == "unified-modes-showcase" || shot == "jungle-collision-sway")
    return true;
  if (shot == "humid-slope-1000m" || shot == "snow-30cm" || shot == "summit-1203m" ||
      shot == "highlands-fauna-hero")
    return true;
  if (shot == "prop-inspect" || shot == "prop-closeup" || shot == "prop-canopy")
    return true;
  if (shot == "jungle-floor" || shot == "jungle-canopy" ||
      shot == "jungle-backlit" || shot == "jungle-fauna-hero" ||
      shot == "brackwater-forest" || shot == "riparian-estuary" ||
      shot == "rocky-coast" || shot == "riparian-delta-wild" ||
      shot == "coast-wild-strand" || shot == "riparian-fauna-hero" ||
      shot == "riparian-mud-tracks" || shot == "summit-1203m" ||
      shot == "snow-30cm")
    return true;
  if (shot == "woodland-floor" || shot == "woodland-canopy" ||
      shot == "woodland-winter" || shot == "woodland-fauna-hero" ||
      shot == "micro-woodland" || shot == "micro-jungle" ||
      shot == "micro-riparian" || shot == "micro-gossamer")
    return true;
  if (shot == "desert-evaporite-pan" || shot == "desert-fauna-hero" ||
      shot == "desert-sand-tracks" || shot == "desert-oryx-close" ||
      shot == "desert-lizard-close" || shot == "desert-raptor-close" ||
      shot == "desert-fox-close" || shot == "desert-batchb-fauna-hero" ||
      shot == "desert-burrower-close" || shot == "desert-beetle-close" ||
      shot == "desert-skimmer-close" || shot == "desert-reptile-close")
    return true;
  if (shot == "coast-swash-close" || shot == "coast-swash-flight" ||
      shot == "audit-ocean-25m" || shot == "audit-coast-300m" ||
      shot == "audit-cloud-lookup" || shot == "audit-cloud-2500m" ||
      shot == "audit-highlands-2500m" || shot == "audit-monsoon-2200m")
    return true;
  for (auto &place : destinations)
    if (shot == place.shot)
      return true;
  return runnerSite(shot) || creatureSite(shot);
}
} // namespace planet
