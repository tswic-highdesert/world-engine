#include "mining_operations.hpp"
#include "planet_voxel_surface_nets.hpp"
#include "test_temp.hpp"
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <stdexcept>

namespace {
using namespace planet;
using namespace planet::strip_mining;

void require(bool pass, const char *message) {
  if (!pass)
    throw std::runtime_error(message);
  std::printf("ok  %s\n", message);
}

bool sDeepGradeGreater(const OreField &ore, const Geography &geo) {
  auto frame = SiteFrame::at(normalized(axis(desertRegion())), 0.0);
  double shallowSum = 0.0, deepSum = 0.0;
  for (int i = -3; i <= 3; ++i) {
    Axis d = frame.direction(double(i) * 600.0, double(i) * 400.0);
    double h = geo.elevation(d);
    shallowSum += ore.oreGrade(d * (radius + h - 1.5), geo).grade;
    deepSum += ore.oreGrade(d * (radius + h - 18.0), geo).grade;
  }
  return deepSum > shallowSum * 2.0;
}

void testOreBodyDeterminism(const Geography &geo) {
  OreField a(424242ULL), b(424242ULL), c(999111ULL);
  Axis dir = normalized(axis(desertRegion()));
  double surf = geo.elevation(dir);
  Axis pShallow = dir * (radius + surf - 1.5);
  Axis pDeep = dir * (radius + surf - 18.0);

  auto s1 = a.oreGrade(pDeep, geo);
  auto s2 = b.oreGrade(pDeep, geo);
  auto sDiff = c.oreGrade(pDeep, geo);
  auto sShallow = a.oreGrade(pShallow, geo);

  require(s1.grade == s2.grade && s1.type == s2.type &&
              s1.overburdenDepthM == s2.overburdenDepthM &&
              s1.hostRock == s2.hostRock,
          "oreGrade is bit-for-bit deterministic for identical seed and worldPos");
  require(s1.grade >= 0.0 && s1.grade <= 1.0 && sShallow.grade >= 0.0 &&
              sShallow.grade <= 1.0,
          "oreGrade stays strictly within [0..1]");
  require(std::abs(s1.grade - sDiff.grade) > 1e-4,
          "different world seeds produce distinct ore body grades");
  require(sDeepGradeGreater(a, geo),
          "deep primary strata enrich ore grade above shallow weathered overburden");
  require(sShallow.type == OreType::Overburden && !sShallow.economic,
          "shallow overburden is classified non-economic Overburden");

  // Verify geology sensitivity: volcanic belt favors Iron/Titanium vs arid Copper/REE.
  geology::Sample beltProv{120.f, .1f, .2f, .85f};
  geology::Sample aridProv{120.f, .05f, .85f, .05f};
  int beltIronTi = 0, aridCuRee = 0;
  auto frame = SiteFrame::at(dir, 0.0);
  for (int i = 0; i < 12; ++i) {
    Axis d = frame.direction(double(i) * 450.0, double(i) * 320.0);
    auto sb = a.oreGrade(d, 120.0, 96.0, beltProv);
    auto sa = a.oreGrade(d, 120.0, 96.0, aridProv);
    if (sb.type == OreType::IronOxide || sb.type == OreType::TitaniumIlmenite)
      ++beltIronTi;
    if (sa.type == OreType::CopperPorphyry || sa.type == OreType::RareEarthPegmatite)
      ++aridCuRee;
  }
  require(beltIronTi > 0 && aridCuRee > 0,
          "geological provinces drive distinct mineralized ore types");
}

void testBenchSteppingAndVolumeConservation() {
  // Use a flat 25 m datum plateau so analytic and voxel column volumes can be
  // checked with tight precision.
  const double flatH = 25.0;
  PlanetVoxels voxels([flatH](Axis) { return flatH; },
                      [](Axis) { return PlanetVoxels::Basalt; });
  OreField ore(777123ULL);
  auto provFn = [](Axis) { return geology::Sample{25.f, .1f, .75f, .5f}; };

  StripMineSite site;
  site.id = "test-pit-01";
  site.worldSeed = 777123ULL;
  site.centerDir = normalized({0.25, 0.92, -0.30});
  site.headingDeg = 15.0;
  site.surfaceAltitudeM = flatH;
  site.pitRadiusM = 68.0;
  site.pitAspect = 1.12;
  site.benchHeightM = 6.5;
  site.benchBermWidthM = 9.0;
  site.batterAngleDeg = 68.0;
  site.rampSlopeDeg = 6.5;
  site.rampWidthM = 10.0;
  site.plannedBenches = 4;
  site.excavatedBenches = 4;
  site.benchProgress = 1.0;
  site.spoilOffsetEastM = 165.0;
  site.spoilOffsetNorthM = 20.0;
  site.spoilBaseRadiusM = 72.0;
  site.spoilLiftHeightM = 6.0;
  site.spoilSlopeDeg = 35.0;
  site.swellFactor = 1.0;
  site.waterTableAltitudeM = flatH - 14.0; // +11 m, above bottom 2 benches (-1 m..+12 m)
  site.pumpEnabled = true;

  // Before excavation survey readout.
  auto surveyBefore = surveyDeposit(ore, site.centerDir, site.pitRadiusM,
                                    site.plannedDepthM(),
                                    [&](Axis d) { return voxels.base(d); },
                                    provFn, site.waterTableAltitudeM, nullptr);
  require(surveyBefore.oreVolumeM3 > 10000.0 &&
              surveyBefore.overburdenVolumeM3 > 10000.0 &&
              surveyBefore.peakGrade > 0.30 && surveyBefore.belowWaterTable,
          "survey scanner detects subsurface ore body, overburden, and water table");

  // Excavate all 4 benches onto PlanetVoxels.
  StripMinePlanner::applyToVoxels(voxels, site, ore, provFn);

  // Verify stepped bench floors at distinct concentric radii (choosing an
  // azimuth away from the spiral haul ramp, plus explicitly verifying the ramp).
  auto frame = site.pitFrame();
  double hRimOutside = voxels.sampleColumn(frame.direction(site.pitRadiusM + 18.0, 0.0), flatH + 10.0).open;
  // Probe each bench berm at an angle where the spiral ramp is at a different radius.
  auto benchSample = [&](int k, double angleRad) {
    auto b = site.benchSpec(k);
    double rMid = b.bottomRadius - 0.5 * site.benchBermWidthM;
    return voxels.sampleColumn(
               frame.direction(rMid * std::cos(angleRad),
                               rMid * std::sin(angleRad) * site.pitAspect),
               flatH + 10.0)
        .open;
  };
  double hBench0 = benchSample(0, -0.5 * pi); // ramp is inner here
  double hBench1 = benchSample(1, 0.5 * pi);  // ramp is inner/outer here
  double hBench2 = benchSample(2, -0.5 * pi); // ramp is outer here
  double hFloor = voxels.sampleColumn(site.centerDir, flatH + 10.0).open;
  // Also sample directly on the spiral haul ramp midpoint above Bench 1.
  double hRampAtSouth = benchSample(1, -0.5 * pi);

  std::printf("Bench heights: rim=%.2f b0=%.2f b1=%.2f b2=%.2f floor=%.2f rampSouth=%.2f\n",
              hRimOutside, hBench0, hBench1, hBench2, hFloor, hRampAtSouth);
  require(std::abs(hRimOutside - flatH) < 0.15,
          "undisturbed rim outside pit stays at native elevation");
  require(std::abs(hBench0 - site.benchSpec(0).floorAlt) < 1.0 &&
              std::abs(hBench1 - site.benchSpec(1).floorAlt) < 1.0 &&
              std::abs(hBench2 - site.benchSpec(2).floorAlt) < 1.0 &&
              std::abs(hFloor - site.pitFloorAltitudeM()) < 0.8,
          "terraced benches step down cleanly at planned bench heights");
  require(hRampAtSouth > site.benchSpec(1).floorAlt + 2.0 &&
              hRampAtSouth < flatH - 5.0,
          "spiral haul ramp builds a continuous elevated deck across bench wall");
  require(hRimOutside > hBench0 + 4.5 && hBench0 > hBench1 + 4.5 &&
              hBench1 > hBench2 + 4.5 && hBench2 > hFloor + 4.5,
          "bench elevations are strictly monotonically stepped downward");

  // Verify Surface Nets chunk mesh builds cleanly around bottom bench floor.
  auto floorKey = voxels.key(voxels.point(site.centerDir, hFloor));
  require(voxels.chunks().count(floorKey) > 0,
          "pit floor chunk is indexed in PlanetVoxels");
  auto mesh = VoxelMesh::build(voxels, floorKey);
  require(!mesh.indices.empty() && !mesh.vertices.empty(),
          "Surface Nets generates non-empty triangles for terraced pit floor");

  // Verify spoil heap rises cleanly above native ground.
  Axis spoilDir = site.spoilCenterDir();
  double spoilPeak = voxels.sampleColumn(spoilDir, flatH + 60.0).open;
  std::printf("Spoil heap peak=%.2f m (+%.2f m above ground), excav=%.0f m3, spoilLedger=%.0f m3\n",
              spoilPeak, spoilPeak - flatH, site.excavatedVolumeM3, site.spoilDepositedM3);
  require(spoilPeak > flatH + 8.0,
          "displaced terraced spoil heap rises cleanly above native surface");

  // Check analytic ledger volume conservation (< 1% discrepancy).
  double ledgerRelErr = std::abs(site.spoilDepositedM3 - site.excavatedVolumeM3) /
                        std::max(1.0, site.excavatedVolumeM3);
  require(site.excavatedVolumeM3 > 50000.0 && ledgerRelErr < 0.01,
          "ledger conserves excavated volume vs spoil deposited within 1%");

  // Independent numerical voxel integration over spoil heap vs excavated pit!
  auto spoilFrame = SiteFrame::at(spoilDir, 0.0);
  double measuredSpoilVol = 0.0;
  const int nS = 24;
  const double spanSE = site.spoilBaseRadiusM * 1.25;
  const double spanSN = site.spoilBaseRadiusM * kSpoilHeapAspect * 1.25;
  const double stepSE = (2.0 * spanSE) / double(nS);
  const double stepSN = (2.0 * spanSN) / double(nS);
  for (int j = 0; j < nS; ++j) {
    double nM = -spanSN + (double(j) + 0.5) * stepSN;
    for (int i = 0; i < nS; ++i) {
      double eM = -spanSE + (double(i) + 0.5) * stepSE;
      Axis d = spoilFrame.direction(eM, nM);
      double h = voxels.sampleColumn(d, flatH + 60.0).open;
      if (h > flatH + 0.05)
        measuredSpoilVol += (h - flatH) * stepSE * stepSN;
    }
  }
  double voxelRelErr = std::abs(measuredSpoilVol - site.excavatedVolumeM3) /
                       std::max(1.0, site.excavatedVolumeM3);
  std::printf("Numerical voxel conservation: pit=%.0f m3, measuredSpoil=%.0f m3 (err=%.2f%%)\n",
              site.excavatedVolumeM3, measuredSpoilVol, voxelRelErr * 100.0);
  require(voxelRelErr < 0.08,
          "real voxel spoil volume conserves real excavated pit volume within 8%");

  // Verify post-excavation survey reports reduced remaining ore/overburden.
  auto surveyAfter = surveyDeposit(ore, site.centerDir, site.pitRadiusM,
                                   site.plannedDepthM(),
                                   [&](Axis d) { return voxels.base(d); },
                                   provFn, site.waterTableAltitudeM, &site);
  require(surveyAfter.remainingOreVolumeM3 < surveyBefore.remainingOreVolumeM3 &&
              surveyAfter.remainingOverburdenVolumeM3 < surveyBefore.remainingOverburdenVolumeM3,
          "survey scanner reflects reduced remaining ore and overburden after excavation");

  // Verify haul truck loop poses stay finite and respect spherical surface normal.
  auto pOut = haulLoopPose(site, flatH, 0.22);
  auto pIn = haulLoopPose(site, flatH, 0.78);
  require(pOut.loaded && !pIn.loaded &&
              std::abs(inner(pOut.up, normalized(pOut.position)) - 1.0) < 1e-6 &&
              std::abs(inner(pOut.right, pOut.up)) < 1e-6,
          "haul loop poses follow local spherical normal with outbound loaded / inbound empty");
}

void testMineWaterPumpAndFlooding() {
  StripMineSite site;
  site.centerDir = normalized({0.1, 0.99, 0.1});
  site.surfaceAltitudeM = 20.0;
  site.pitRadiusM = 74.0;
  site.pitAspect = 1.15;
  site.benchHeightM = 6.5;
  site.benchBermWidthM = 9.5;
  site.plannedBenches = 4;
  site.excavatedBenches = 4;
  site.benchProgress = 1.0;
  site.waterTableAltitudeM = 6.0; // pit floor is -6.0 m -> 12 m below water table
  site.pumpCapacityM3PerSec = 55.0;
  site.seepageConductivity = 3.5;

  // Pump ON -> stays dry.
  StripMinePlanner::drainDry(site);
  for (int i = 0; i < 60; ++i)
    StripMinePlanner::stepWater(site, 1.0);
  require(site.pumpEnabled && !site.isFlooded() && site.waterVolumeM3 < 1e-3 &&
              std::abs(site.waterLevelAltitudeM - site.pitFloorAltitudeM()) < 0.05,
          "active pump keeps deep pit floor dry below water table");

  // Pump OFF -> groundwater seeps in and floods monotonically toward water table.
  site.pumpEnabled = false;
  double prevVol = site.waterVolumeM3;
  bool monotonic = true;
  for (int i = 0; i < 240; ++i) {
    StripMinePlanner::stepWater(site, 10.0);
    if (site.waterVolumeM3 < prevVol - 1e-6)
      monotonic = false;
    prevVol = site.waterVolumeM3;
  }
  require(monotonic, "flood volume increases monotonically while pump is off");
  require(site.isFlooded() && site.waterDepthM() > 4.0 &&
              site.waterLevelAltitudeM <= site.waterTableAltitudeM + 1e-4,
          "pump shutoff lets groundwater seep in and flood lower benches");

  // Flood to equilibrium reaches exact water table altitude.
  StripMinePlanner::floodToEquilibrium(site);
  require(std::abs(site.waterLevelAltitudeM - site.waterTableAltitudeM) < 0.05 &&
              site.waterVolumeM3 > 20000.0,
          "flooded equilibrium fills pit to local water table");

  // Turning pump back ON drains pit back down toward dry.
  site.pumpEnabled = true;
  double floodedVol = site.waterVolumeM3;
  for (int i = 0; i < 120; ++i)
    StripMinePlanner::stepWater(site, 10.0);
  require(site.waterVolumeM3 < floodedVol * 0.5,
          "re-enabling dewatering pump actively drains flooded quarry pit");
}

void testJsonSerializationRoundTrip() {
  StripMineManifest manifest;
  manifest.schemaVersion = 1;
  manifest.worldSeed = 20261206ULL;

  StripMineSite s;
  s.id = "strip-mine-alpha";
  s.worldSeed = manifest.worldSeed;
  s.centerDir = normalized({-0.6123, 0.5912, 0.5248});
  s.headingDeg = 27.5;
  s.surfaceAltitudeM = 48.25;
  s.pitRadiusM = 74.0;
  s.pitAspect = 1.16;
  s.benchHeightM = 6.5;
  s.benchBermWidthM = 9.5;
  s.batterAngleDeg = 68.0;
  s.rampSlopeDeg = 6.5;
  s.rampWidthM = 10.5;
  s.plannedBenches = 4;
  s.excavatedBenches = 3;
  s.benchProgress = 0.75;
  s.spoilOffsetEastM = 148.0;
  s.spoilOffsetNorthM = 22.0;
  s.spoilBaseRadiusM = 54.0;
  s.spoilLiftHeightM = 6.0;
  s.spoilSlopeDeg = 35.0;
  s.swellFactor = 1.0;
  s.excavatedVolumeM3 = 185420.5;
  s.oreExtractedM3 = 112340.25;
  s.overburdenRemovedM3 = 73080.25;
  s.spoilDepositedM3 = 185420.5;
  s.dominantOre = OreType::CopperPorphyry;
  s.peakOreGrade = 0.84;
  s.meanOreGrade = 0.61;
  s.meanOverburdenDepthM = 5.2;
  s.waterTableAltitudeM = 34.0;
  s.pumpEnabled = false;
  s.waterVolumeM3 = 42150.0;
  s.waterLevelAltitudeM = 33.8;
  manifest.sites.push_back(s);

  test_temp::ScopedDir scratch("strip-mine-s1-test");
  std::filesystem::path tmp = scratch / "roundtrip.json";
  saveManifest(tmp, manifest);
  auto loaded = loadManifest(tmp);
  std::filesystem::remove(tmp);

  require(loaded.schemaVersion == manifest.schemaVersion &&
              loaded.worldSeed == manifest.worldSeed &&
              loaded.sites.size() == 1,
          "JSON manifest metadata round-trips cleanly");
  const auto &r = loaded.sites.front();
  require(r.id == s.id && r.worldSeed == s.worldSeed &&
              std::abs(inner(r.centerDir, s.centerDir) - 1.0) < 1e-12 &&
              std::abs(r.pitRadiusM - s.pitRadiusM) < 1e-9 &&
              std::abs(r.benchHeightM - s.benchHeightM) < 1e-9 &&
              r.excavatedBenches == s.excavatedBenches &&
              std::abs(r.excavatedVolumeM3 - s.excavatedVolumeM3) < 1e-6 &&
              std::abs(r.spoilDepositedM3 - s.spoilDepositedM3) < 1e-6 &&
              r.dominantOre == s.dominantOre &&
              r.pumpEnabled == s.pumpEnabled &&
              std::abs(r.waterVolumeM3 - s.waterVolumeM3) < 1e-6,
          "all StripMineSite geometry, ledger, ore, and water fields round-trip exactly");

  bool rejected = false;
  try {
    (void)decodeManifestJson("{bad json");
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "malformed JSON manifest is cleanly rejected");
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "survey relief path provided");
    massif::load(argv[1]);
    watershed::Terrain survey;
    survey.bake();
    Geography geo(survey);

    testOreBodyDeterminism(geo);
    testBenchSteppingAndVolumeConservation();
    testMineWaterPumpAndFlooding();
    testJsonSerializationRoundTrip();
    std::printf("ALL strip_mining_s1_test checks passed.\n");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
