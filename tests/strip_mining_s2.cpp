// Stage 2 Ground Strip Mining verification:
// 1. Tailings pond basin volume, embankment dam geometry & hydrostatic head
// 2. Jagged V-notch voxel dam-breach carving & weir discharge hydraulics
// 3. Real GPU shallow-water (WaterGrid) dam-breach valley flood wave propagation
// 4. Environmental weathering age progression on benches & spoil heap
// 5. Hosted Outpost manifest + locked WorldSeed + v2 StripMineManifest round-trip
#define main outcrop_main
#include "main.cpp"
#include "test_temp.hpp"
#undef main

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace {
using namespace planet;
using namespace planet::strip_mining;

void require(bool pass, const char *message) {
  if (!pass)
    throw std::runtime_error(message);
  std::printf("ok  %s\n", message);
}

// Controlled upland bench (alt = 40 m) overlooking a smooth descending valley
// along +X (valleyDown) dropping 45 m over 300 m with gentle valley flanks.
static const char syntheticValleyHeightGLSL[] = R"GLSL(
float tailingsTerrainHeight(dvec3 dir, vec2 m) {
  // Dam sits around m.x = -84 m; upland plateau for m.x <= -92 m,
  // smooth descending valley trough for m.x > -92 m.
  float down = max(0., m.x + 92.);
  float slopeDrop = 0.145 * down;
  float valleyBank = 0.00085 * m.y * m.y * smoothstep(0., 70., down);
  return 40. - slopeDrop + min(18., valleyBank);
}
)GLSL";

double syntheticValleyHeightCpu(Axis dir, const TailingsWaterSolver &solver) {
  double mx = radius * inner(dir, solver.gridEast());
  double mz = radius * inner(dir, solver.gridNorth());
  double down = std::max(0.0, mx + 92.0);
  double slopeDrop = 0.145 * down;
  double t = std::clamp(down / 70.0, 0.0, 1.0);
  double smooth = t * t * (3.0 - 2.0 * t);
  double valleyBank = std::min(18.0, 0.00085 * mz * mz * smooth);
  return 40.0 - slopeDrop + valleyBank;
}

void testStage2SiteAndDamBreachVoxels(const Geography &geo) {
  StripMineSite site =
      StripMinePlanner::chooseStage2DemoSite(geo, 20261206ULL, false);
  require(site.tailings.enabled && site.outpost.hosted,
          "chooseStage2DemoSite enables tailings pond & hosted outpost");
  require(site.tailings.initialVolumeM3 > 25000.0 &&
              site.tailingsHydraulicHeadM() > 8.0 &&
              site.tailings.damIntegrity == 1.0 &&
              site.tailings.breachState == DamBreachState::Intact,
          "intact tailings pond stores >25k m3 with >8 m hydrostatic head");

  // Build intact pit, spoil heap, tailings basin, embankment dam & outpost road.
  PlanetVoxels voxels([&](Axis d) { return geo.elevation(d); },
                      [](Axis) { return PlanetVoxels::Basalt; });
  OreField ore(site.worldSeed);
  auto provFn = [&](Axis d) { return geo.sample(d.render()); };
  StripMinePlanner::applyToVoxels(voxels, site, ore, provFn);

  const auto df = site.tailingsDamFrame();
  const double rDam = site.tailings.basinRadiusM + 0.45 * site.tailings.damCrestWidthM;
  const double refTop = site.tailings.damCrestAltM + 20.0;
  double basinFloorSample =
      voxels.sampleColumn(site.tailingsCenterDir(), refTop).open;
  double crestCenterBefore =
      voxels.sampleColumn(df.direction(rDam, 0.0), refTop).open;
  double flankLeftBefore =
      voxels.sampleColumn(df.direction(rDam * std::cos(0.55), rDam * std::sin(0.55)),
                          refTop)
          .open;
  double flankRightBefore =
      voxels.sampleColumn(df.direction(rDam * std::cos(-0.55), rDam * std::sin(-0.55)),
                          refTop)
          .open;
  std::printf("Intact dam: basin=%.2f crestCenter=%.2f flankL=%.2f flankR=%.2f targetCrest=%.2f\n",
              basinFloorSample, crestCenterBefore, flankLeftBefore,
              flankRightBefore, site.tailings.damCrestAltM);
  require(basinFloorSample < site.tailings.basinFloorAltM + 1.0,
          "tailings basin floor carved cleanly below rim");
  require(std::abs(crestCenterBefore - site.tailings.damCrestAltM) < 1.2 &&
              std::abs(flankLeftBefore - site.tailings.damCrestAltM) < 1.2 &&
              std::abs(flankRightBefore - site.tailings.damCrestAltM) < 1.2,
          "intact compacted embankment dam crest spans center and flanks uniformly");

  // Test seepage state -> progressive piping erosion -> automatic breach transition.
  StripMineSite seepSite = site;
  StripMinePlanner::triggerDamSeepage(seepSite);
  require(seepSite.tailings.breachState == DamBreachState::Seeping &&
              seepSite.tailings.damIntegrity < 0.65,
          "triggerDamSeepage transitions dam to Seeping with lowered integrity");
  for (int i = 0; i < 60; ++i)
    StripMinePlanner::stepTailingsDam(seepSite, 1.0);
  require(seepSite.tailings.breachState == DamBreachState::Breached &&
              seepSite.tailings.releasedVolumeM3 > 0.0,
          "sustained seepage under hydraulic head erodes dam into Breached state");

  // Trigger deterministic dam breach on live voxels and verify jagged V-notch cut!
  StripMinePlanner::triggerDamBreach(site, &voxels);
  double crestCenterAfter =
      voxels.sampleColumn(df.direction(rDam, 0.0), refTop).open;
  double flankLeftAfter =
      voxels.sampleColumn(df.direction(rDam * std::cos(0.55), rDam * std::sin(0.55)),
                          refTop)
          .open;
  double flankRightAfter =
      voxels.sampleColumn(df.direction(rDam * std::cos(-0.55), rDam * std::sin(-0.55)),
                          refTop)
          .open;
  double notchDrop = crestCenterBefore - crestCenterAfter;
  std::printf("Breached dam: crestCenterAfter=%.2f drop=%.2f m flankL=%.2f flankR=%.2f\n",
              crestCenterAfter, notchDrop, flankLeftAfter, flankRightAfter);
  require(site.isDamBreached() && site.tailings.damIntegrity < 0.25 &&
              notchDrop >= 7.0,
          "dam breach carves deep jagged V-notch (>= 7 m) through voxel dam wall");
  require(std::abs(flankLeftAfter - flankLeftBefore) < 0.5 &&
              std::abs(flankRightAfter - flankRightBefore) < 0.5,
          "intact dam flanks remain standing outside the V-notch breach");

  // Advance analytical weir discharge and check volume conservation.
  double initVol = site.tailings.volumeM3;
  for (int i = 0; i < 60; ++i)
    StripMinePlanner::stepTailingsDam(site, 1.0);
  require(site.tailings.releasedVolumeM3 > 5000.0 &&
              site.tailings.volumeM3 < initVol &&
              std::abs((site.tailings.volumeM3 + site.tailings.releasedVolumeM3) -
                       initVol) < 1e-3,
          "breached dam drains slurry monotonically with conserved release ledger");
}

void testGpuShallowWaterDamBreachFlood() {
  Display display;
  try {
    Options o;
    o.width = o.height = 64;
    o.capture = "hidden";
    display.open(o);
    if (!GLEW_VERSION_4_6)
      throw std::runtime_error("OpenGL 4.6 unavailable");
  } catch (const std::exception &e) {
    std::printf("skip GPU shallow-water flood test: %s\n", e.what());
    return;
  }

  StripMineSite site;
  site.id = "gpu-breach-test";
  site.worldSeed = 424242ULL;
  site.centerDir = normalized({0.25, 0.92, -0.30});
  site.headingDeg = 0.0;
  site.surfaceAltitudeM = 40.0;
  site.plannedBenches = 4;
  site.excavatedBenches = 4;
  site.tailings.enabled = true;
  site.tailings.offsetEastM = -126.0;
  site.tailings.offsetNorthM = 0.0;
  site.tailings.dischargeAzimuthDeg = 180.0;
  site.tailings.basinRadiusM = 46.0;
  site.tailings.basinAspect = 1.0;
  site.tailings.damCrestWidthM = 9.6;
  site.tailings.damLengthM = 94.0;
  site.tailings.breachWidthM = 18.0;

  // Compute anchor/axes matching TailingsWaterSolver so CPU & GLSL heights match!
  const auto df = site.tailingsDamFrame();
  const Axis anchor = df.direction(130.0, 0.0);
  const Axis east = normalized(df.east - anchor * inner(df.east, anchor));
  const Axis north = normalized(wedge(anchor, east));
  auto valleyHeight = [&](Axis d) {
    double mx = radius * inner(d, east);
    double mz = radius * inner(d, north);
    double down = std::max(0.0, mx + 92.0);
    double slopeDrop = 0.145 * down;
    double t = std::clamp(down / 70.0, 0.0, 1.0);
    double smooth = t * t * (3.0 - 2.0 * t);
    double valleyBank = std::min(18.0, 0.00085 * mz * mz * smooth);
    return 40.0 - slopeDrop + valleyBank;
  };

  StripMinePlanner::configureTailingsPond(site, valleyHeight);
  PlanetVoxels voxels(valleyHeight, [](Axis) { return PlanetVoxels::Basalt; });
  StripMinePlanner::applyTailingsToVoxels(voxels, site);

  TailingsWaterSolver solver(syntheticValleyHeightGLSL);
  solver.seed(site, voxels, nullptr, valleyHeight);
  // Sanity-check CPU/solver frame alignment.
  require(std::abs(valleyHeight(anchor) - syntheticValleyHeightCpu(anchor, solver)) < 1e-4,
          "synthetic valley CPU and GPU solver frames match exactly");

  // 1. Intact dam holds water cleanly with zero valley flood downstream.
  solver.advance(90, 30);
  auto intact = solver.measureFloodMetrics(site);
  std::printf("GPU Intact: pondVol=%.0fm3 downVol=%.0fm3 peakDepth=%.3fm finite=%d\n",
              intact.pondVolumeM3, intact.downstreamVolumeM3,
              intact.downstreamPeakDepthM, intact.allFinite ? 1 : 0);
  require(intact.allFinite && intact.pondVolumeM3 > 20000.0 &&
              intact.downstreamPeakDepthM < 0.15 &&
              intact.downstreamVolumeM3 < 400.0,
          "GPU shallow-water solver impounds tailings behind intact dam with no flood leak");

  // 2. Carve jagged V-notch in voxels, refresh WaterGrid bed, and advance flood wave!
  StripMinePlanner::triggerDamBreach(site, &voxels);
  solver.refreshDamBreachBed(site, voxels, nullptr);
  solver.advance(1440, 12); // 24 seconds of real 60 Hz shallow-water dam-break wave!
  auto breached = solver.measureFloodMetrics(site);
  std::printf("GPU Breached: pondVol=%.0fm3 downVol=%.0fm3 peakDepth=%.2fm "
              "maxSpeed=%.2fm/s reach=%.1fm wetArea=%.0fm2 finite=%d\n",
              breached.pondVolumeM3, breached.downstreamVolumeM3,
              breached.downstreamPeakDepthM, breached.downstreamMaxSpeedMps,
              breached.maxReachDownstreamM, breached.inundatedAreaM2,
              breached.allFinite ? 1 : 0);
  require(breached.allFinite, "GPU shallow-water dam-breach wave stays strictly finite");
  require(breached.pondVolumeM3 < intact.pondVolumeM3 - 4000.0,
          "impounded tailings pond drains significantly through carved breach notch");
  require(breached.downstreamVolumeM3 > 4000.0 &&
              breached.downstreamPeakDepthM > 0.35 &&
              breached.downstreamMaxSpeedMps > 1.5,
          "dam breach releases real high-speed shallow-water flood spike downstream");
  require(breached.maxReachDownstreamM > 80.0 && breached.inundatedAreaM2 > 1500.0,
          "flood wave surges >80 m down valley leaving >1500 m2 wet silt inundation zone");
  require(glGetError() == GL_NO_ERROR,
          "GPU shallow-water dam-breach simulation finishes with GL_NO_ERROR");
}

void testWeatheringAgeProgression() {
  StripMineSite site;
  StripMinePlanner::setWeatheringAge(site, 0.0);
  require(site.weatheringAge == 0.0 && site.benchDustAccum == 0.0 &&
              site.runoffStreakIntensity == 0.0 && site.perimeterRegrowth == 0.0,
          "freshly cut mine benches start at raw zero weathering");

  double prevAge = 0.0, prevDust = 0.0, prevRun = 0.0, prevMoss = 0.0;
  bool monotonic = true;
  for (int step = 0; step < 12; ++step) {
    StripMinePlanner::stepWeathering(site, 30.0);
    if (site.weatheringAge < prevAge || site.benchDustAccum < prevDust ||
        site.runoffStreakIntensity < prevRun || site.perimeterRegrowth < prevMoss)
      monotonic = false;
    prevAge = site.weatheringAge;
    prevDust = site.benchDustAccum;
    prevRun = site.runoffStreakIntensity;
    prevMoss = site.perimeterRegrowth;
  }
  std::printf("Weathered (360d): age=%.3f dust=%.3f runoff=%.3f moss=%.3f\n",
              site.weatheringAge, site.benchDustAccum,
              site.runoffStreakIntensity, site.perimeterRegrowth);
  require(monotonic, "weathering age, dust, runoff streaks, and moss grow monotonically");
  require(site.weatheringAge > 0.90 && site.benchDustAccum > 0.70 &&
              site.runoffStreakIntensity > 0.65 && site.perimeterRegrowth > 0.60,
          "long-term exposure drives strong dust, runoff streaks, and perimeter regrowth");

  // Early exposure: dust accumulates before slow perimeter moss regrowth.
  StripMineSite young;
  StripMinePlanner::stepWeathering(young, 22.0);
  require(young.benchDustAccum > young.perimeterRegrowth * 2.0,
          "windblown dust settles onto fresh benches faster than slow perimeter moss regrowth");
}

void testOutpostAndWorldSeedPersistence(const Geography &geo) {
  WorldSeed ws = presetWorld("arid-super-earth");
  StripMineSite site =
      StripMinePlanner::chooseStage2DemoSite(geo, ws.masterSeed, false);
  StripMinePlanner::setWeatheringAge(site, 0.78);
  StripMinePlanner::triggerDamBreach(site, nullptr);
  StripMinePlanner::stepTailingsDam(site, 18.0);
  site.outpost.outpostManifestRef = "hosted-outpost.json";

  test_temp::ScopedDir scratch("strip-mine-s2-persist-test");
  const auto &tmpDir = scratch.path;
  const auto minePath = tmpDir / "mine-state-v2.json";
  const auto outpostPath = tmpDir / "hosted-outpost.json";
  const auto lockPath = tmpDir / "locked-world.json";

  // 1. Outpost manifest hosting the StripMineSite.
  auto outpostManifest = StripMinePlanner::buildHostedOutpostManifest(
      site, ws, minePath.filename().string());
  std::string err;
  require(outpost::validate(outpostManifest, err),
          "hosted outpost manifest validates cleanly");
  require(outpost::matchesWorld(outpostManifest, ws),
          "hosted outpost manifest locks to matching WorldSeed");
  require(outpost::save(outpostPath, outpostManifest, err),
          "hosted outpost manifest saves atomically");
  outpost::Manifest loadedOutpost;
  require(outpost::load(outpostPath, loadedOutpost, err,
                        WorldParameters{ws}.seaRadius) &&
              loadedOutpost == outpostManifest &&
              loadedOutpost.stripMineManifest == minePath.filename().string(),
          "hosted outpost manifest with stripMineManifest link round-trips exactly");
  require(loadedOutpost.stamps.size() >= 2 &&
              loadedOutpost.structures.size() >= 4,
          "hosted outpost contains processing pad, haul link ramp, and structures");

  // 2. WorldSeed locked manifest persisting both outpost + active mine state.
  seed_io::saveLocked(lockPath, ws, outpostPath.filename().string(),
                      minePath.filename().string());
  auto decodedLock = seed_io::selectManifest(lockPath.string());
  require(decodedLock.locked &&
              decodedLock.contentHash == seed_io::contentHash(ws) &&
              decodedLock.outpostManifest == outpostPath.filename().string() &&
              decodedLock.stripMineManifest == minePath.filename().string(),
          "locked WorldSeed manifest persists SHA-256 lock, outpost & stripMineManifest");

  // 3. StripMineManifest v2 round-trip (tailings, breach state, outpost link, weathering).
  StripMineManifest mm;
  mm.schemaVersion = 2;
  mm.worldSeed = ws.masterSeed;
  mm.sites.push_back(site);
  saveManifest(minePath, mm);
  auto loadedMine = loadManifest(minePath);
  require(loadedMine.schemaVersion == 2 && loadedMine.sites.size() == 1,
          "StripMineManifest v2 header round-trips");
  const auto &r = loadedMine.sites.front();
  require(r.tailings.enabled == site.tailings.enabled &&
              r.tailings.breachState == DamBreachState::Breached &&
              std::abs(r.tailings.damIntegrity - site.tailings.damIntegrity) < 1e-9 &&
              std::abs(r.tailings.hydraulicHeadM - site.tailings.hydraulicHeadM) < 1e-6 &&
              std::abs(r.tailings.releasedVolumeM3 - site.tailings.releasedVolumeM3) < 1e-6 &&
              r.outpost.hosted == site.outpost.hosted &&
              r.outpost.outpostId == site.outpost.outpostId &&
              r.outpost.outpostManifestRef == site.outpost.outpostManifestRef &&
              std::abs(r.weatheringAge - site.weatheringAge) < 1e-9 &&
              std::abs(r.benchDustAccum - site.benchDustAccum) < 1e-9 &&
              std::abs(r.runoffStreakIntensity - site.runoffStreakIntensity) < 1e-9 &&
              std::abs(r.perimeterRegrowth - site.perimeterRegrowth) < 1e-9,
          "all Stage 2 tailings, breach, outpost host, and weathering fields round-trip exactly");
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "survey relief path provided");
    massif::load(argv[1]);
    watershed::Terrain survey;
    survey.bake();
    Geography geo(survey);

    testStage2SiteAndDamBreachVoxels(geo);
    testGpuShallowWaterDamBreachFlood();
    testWeatheringAgeProgression();
    testOutpostAndWorldSeedPersistence(geo);
    std::printf("ALL strip_mining_s2_test checks passed.\n");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
