#include "orbital_mining_ops.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
void require(bool ok, const char *msg) {
  if (!ok)
    throw std::runtime_error(msg);
}

void near(double a, double b, double tol, const char *msg) {
  if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) > tol) {
    throw std::runtime_error(std::string(msg) + " (got " + std::to_string(a) +
                             ", expected " + std::to_string(b) + ")");
  }
}

void testExcavationAndSkyScars() {
  using namespace planet;
  using namespace planet::orbital_ops;

  auto moons = tides::heroMoons();
  AsteroidMiningOp ast;
  require(ast.initialMassTonnes > 1e6, "asteroid initial mass positive");
  auto &s1 = ast.excavateTerracedPit("ast-pit-1", normalized({0.84, 0.36, 0.41}),
                                     0.52, 34.0, 6, 0.45, 0.9);
  require(s1.volumeM3 > 1e4 && s1.tonnesMined > 5e4,
          "asteroid terraced pit volume/mass missing");
  near(s1.tonnesMined, s1.volumeM3 * ast.bulkDensityTPerM3, 1e-3,
       "asteroid tonnes == volume * density");
  near(ast.metallicOreTonnes, ast.tonnesMined * ast.oreGrade, 1e-3,
       "asteroid metallic ore accounting");

  // Verify terraced pit profile: deepest at center, raised spoil apron outside rim, zero far away.
  auto centerEval = evaluateTerracedPit(s1.localDir, s1);
  Axis perp = tangentEast(s1.localDir);
  auto midEval = evaluateTerracedPit(
      normalized(s1.localDir * std::cos(0.28) + perp * std::sin(0.28)), s1);
  auto rimEval = evaluateTerracedPit(
      normalized(s1.localDir * std::cos(0.62) + perp * std::sin(0.62)), s1);
  auto farEval = evaluateTerracedPit(s1.localDir * (-1.0), s1);
  near(centerEval.depthM, s1.depthM, 1e-6, "pit center reaches full depth");
  require(midEval.depthM > 0.0 && midEval.depthM < centerEval.depthM,
          "mid-wall shallower than center floor");
  require(rimEval.rimLiftM > 0.0 && rimEval.depthM == 0.0,
          "spoil apron rim lift outside pit");
  require(farEval.depthM == 0.0 && farEval.rimLiftM == 0.0,
          "antipode untouched by scar");

  // Moon excavation & visible sky scar projection.
  MoonMiningOp moonOp;
  moonOp.bindToMoon(moons, 0);
  require(moonOp.moonName == "Wane", "bound to hero moon Wane");
  require(moonOp.initialMassTonnes > 1e15, "lunar initial mass physical");
  auto &ms = moonOp.excavateTerracedPit("wane-basin-1",
                                        normalized({0.91, 0.27, 0.31}), 0.24,
                                        6200.0, 6, 0.62, 0.95);
  require(ms.volumeM3 > 1e11 && moonOp.tonnesMined > 1e11,
          "moon excavation volume/mass positive");
  near(moonOp.metallicOreTonnes, moonOp.tonnesMined * moonOp.oreGrade, 1.0,
       "moon metallic ore accounting");

  SkyScarProjection proj = moonOp.skyScarProjection();
  require(proj.moonIndex == 0 && proj.visibleFromPlanet,
          "mined moon scar visible from planet");
  near(proj.scarDirRadius[3], 0.24, 1e-6, "sky scar angular radius");
  near(proj.scarMeta[0], 6200.0 / moonOp.moonRadiusM, 1e-6,
       "sky scar depth ratio");
  near(proj.scarMeta[1], 0.62, 1e-6, "sky scar albedo darkening");
  near(proj.scarMeta[2], 0.95, 1e-6, "sky scar beacon glint");
  near(proj.scarMeta[3], 6.0, 1e-6, "sky scar terrace bench count");

  OrbitalMiningOps ops;
  ops.asteroid = ast;
  ops.moon = moonOp;
  std::array<std::array<float, 4>, 4> gpuScars{}, gpuMeta{};
  ops.packMoonSkyUniforms(gpuScars, gpuMeta);
  require(gpuScars[0][3] > 0.2f && gpuMeta[0][2] > 0.9f,
          "slot 0 moon scar packed");
  for (int i = 1; i < 4; ++i) {
    require(gpuScars[size_t(i)][3] == 0.f && gpuMeta[size_t(i)][2] == 0.f,
            "unmined moon slots stay zero");
  }
}

void testDeliberateTidalImpact() {
  using namespace planet;
  using namespace planet::orbital_ops;

  // Use singleMoon (Wane only) so tidal equilibrium amplitude scales linearly with Wane's mass.
  auto canonicalMoons = tides::singleMoon();
  canonicalMoons.sites.clear();
  canonicalMoons.basins.clear();
  MoonMiningOp moonOp;
  moonOp.bindToMoon(canonicalMoons, 0);
  TidalImpactLedger ledger;

  // Case 1: Opt-in OFF even under heavy 12% mass extraction -> canonical tides untouched!
  moonOp.recordBulkExtractionTonnes(moonOp.initialMassTonnes * 0.12);
  near(moonOp.massFractionRemoved(), 0.12, 1e-9, "12% mass fraction removed");
  near(TidalImpactLedger::rawTidalAmplitudeScale(moonOp.massFractionRemoved()),
       0.88, 1e-9, "exact raw tidal amplitude scale = 1 - massFractionRemoved");

  auto noOptInMoons = canonicalMoons;
  auto recNoOpt = ledger.applyToMoonSystem(noOptInMoons, moonOp, 1000.0);
  require(!recNoOpt.applied && !recNoOpt.optIn, "opt-in off does not apply");
  near(recNoOpt.appliedTidalAmplitudeScale, 1.0, 1e-12,
       "applied scale stays 1.0 when opt-in disabled");
  near(noOptInMoons.moons[0].massRatio, canonicalMoons.moons[0].massRatio, 1e-12,
       "canonical moon massRatio preserved when opt-in disabled");

  // Case 2: Opt-in ON but extraction below significantMassThreshold -> still preserved!
  MoonMiningOp smallOp;
  smallOp.bindToMoon(canonicalMoons, 0);
  smallOp.recordBulkExtractionTonnes(smallOp.initialMassTonnes * 1e-6);
  ledger.optInTidalCoupling = true;
  auto subThreshMoons = canonicalMoons;
  auto recSub = ledger.applyToMoonSystem(subThreshMoons, smallOp, 2000.0);
  require(!recSub.applied && recSub.thresholdTier == "sub-threshold",
          "sub-threshold logged and not applied");
  near(subThreshMoons.moons[0].massRatio, canonicalMoons.moons[0].massRatio,
       1e-12, "sub-threshold preserves canonical tides");

  // Case 3: Opt-in ON + heavy 15% extraction -> exact 0.85 tidal amplitude scaling in TideField!
  MoonMiningOp heavyOp;
  heavyOp.bindToMoon(canonicalMoons, 0);
  heavyOp.recordBulkExtractionTonnes(heavyOp.initialMassTonnes * 0.15);
  auto scaledMoons = canonicalMoons;
  auto recHeavy = ledger.applyToMoonSystem(scaledMoons, heavyOp, 3000.0);
  require(recHeavy.applied && recHeavy.thresholdTier == "major",
          "heavy opt-in extraction applied and logged as major");
  near(recHeavy.rawTidalAmplitudeScale, 0.85, 1e-9, "heavy raw scale 0.85");
  near(recHeavy.appliedTidalAmplitudeScale, 0.85, 1e-9,
       "heavy applied scale 0.85");

  tides::TideField canonicalField(canonicalMoons);
  tides::TideField scaledField(scaledMoons);
  // Compare equilibrium sea levels directly at the sub-lunar zenith point (t=0,
  // where meanAnomaly0 is exact and tidal bulge peaks).
  Axis probe = canonicalField.moon(0, 0.0).direction;
  double hCanon = canonicalField.seaLevel(probe, 0.0);
  double hScaled = scaledField.seaLevel(probe, 0.0);
  require(std::abs(hCanon) > 0.1, "non-zero canonical tide at probe");
  near(hScaled / hCanon, 0.85, 1e-9,
       "TideField amplitude scales exactly by (1 - massFractionRemoved)");
  require(ledger.decisions.size() == 3, "all three tidal decisions logged");
}

void testDropPodDeliveryAndHaulers() {
  using namespace planet;
  using namespace planet::orbital_ops;

  auto moons = tides::heroMoons();
  Axis landingDir = normalized({0.25, 0.92, -0.30});
  auto ops = OrbitalMiningOps::makeStandardDemo(moons, landingDir, 120.0);
  ops.pods.clear();

  const double startTonnes = ops.sites.front().deliveredTonnes;
  const double startMetallic = ops.sites.front().metallicOreTonnes;
  const int startPods = ops.sites.front().landedPodCount;

  ops.dispatchDropPod("Ferro-9", ops.sites.front().siteId, 250.0, 0.72, 0.0,
                      0.55);
  bool sawRelease = false, sawReentry = false, sawBraking = false,
       sawTouchdown = false, sawLanded = false;
  float peakHeat = 0.0f, peakBrake = 0.0f;
  double prevAlt = 1e9;

  for (int step = 0; step < 520; ++step) {
    ops.advance(0.1);
    const auto &pod = ops.pods.front();
    require(pod.altitudeM <= prevAlt + 1e-3,
            "drop-pod altitude must decrease monotonically during descent");
    prevAlt = pod.altitudeM;
    peakHeat = std::max(peakHeat, pod.heatFlux);
    peakBrake = std::max(peakBrake, pod.brakingThrottle);
    switch (pod.phase) {
    case OreDropPod::Phase::OrbitalRelease: sawRelease = true; break;
    case OreDropPod::Phase::ReentryPlasma: sawReentry = true; break;
    case OreDropPod::Phase::BrakingBurn: sawBraking = true; break;
    case OreDropPod::Phase::Touchdown: sawTouchdown = true; break;
    case OreDropPod::Phase::Landed: sawLanded = true; break;
    }
    if (sawLanded && pod.dustPuffAgeS > 0.5f)
      break;
  }

  require(sawRelease && sawReentry && sawBraking && sawTouchdown && sawLanded,
          "drop pod must traverse all five re-entry and landing phases");
  require(peakHeat > 0.85f, "re-entry plasma heatFlux must peak above 0.85");
  require(peakBrake > 0.85f, "braking burn throttle must peak above 0.85");
  require(ops.pods.front().dustPuffAgeS > 0.0f,
          "touchdown must trigger dust puff");

  const auto &site = ops.sites.front();
  require(site.landedPodCount >= startPods + 1,
          "landed pod count incremented");
  require(site.deliveredTonnes >= startTonnes + 250.0 - 1e-6,
          "delivered ore stockpile incremented by pod payload");
  require(site.metallicOreTonnes >= startMetallic + 250.0 * 0.72 - 1e-6,
          "metallic ore stockpile incremented by payload * grade");
  require(int(site.landedPods.size()) == site.landedPodCount,
          "physical landed pod manifest matches count");

  // Also verify orbital hauler cycle dispatches an additional drop pod.
  size_t podsBefore = ops.pods.size();
  for (int i = 0; i < 600; ++i)
    ops.advance(0.1);
  require(ops.pods.size() > podsBefore,
          "orbital hauler cycle must dispatch fresh ore drop pods");
}

void testManifestJsonRoundTrip() {
  using namespace planet;
  using namespace planet::orbital_ops;

  auto moons = tides::heroMoons();
  auto ops = OrbitalMiningOps::makeStandardDemo(moons, normalized({0.1, 0.95, 0.3}),
                                                85.0);
  ops.tidalLedger.optInTidalCoupling = true;
  ops.tidalLedger.evaluateAndLog(ops.simTimeS + 5.0, ops.moon);

  std::string json = manifest_io::toJsonString(ops);
  require(json.find("\"orbital_mining_manifest\"") != std::string::npos,
          "manifest JSON root key present");

  OrbitalMiningOps restored = manifest_io::fromJsonString(json);
  near(restored.simTimeS, ops.simTimeS, 1e-9, "simTimeS round-trip");
  require(restored.nextPodSeq == ops.nextPodSeq, "nextPodSeq round-trip");
  require(restored.asteroid.name == ops.asteroid.name, "asteroid name round-trip");
  near(restored.asteroid.tonnesMined, ops.asteroid.tonnesMined, 1e-4,
       "asteroid tonnesMined round-trip");
  require(restored.asteroid.scars.size() == ops.asteroid.scars.size(),
          "asteroid scars count round-trip");
  require(restored.moon.moonName == ops.moon.moonName, "moon name round-trip");
  near(restored.moon.tonnesMined, ops.moon.tonnesMined, 1.0,
       "moon tonnesMined round-trip");
  near(restored.moon.massFractionRemoved(), ops.moon.massFractionRemoved(),
       1e-12, "moon massFractionRemoved round-trip");
  require(restored.tidalLedger.optInTidalCoupling ==
              ops.tidalLedger.optInTidalCoupling,
          "tidal opt-in round-trip");
  require(restored.tidalLedger.decisions.size() ==
              ops.tidalLedger.decisions.size(),
          "tidal decision log round-trip");
  require(restored.haulers.size() == ops.haulers.size(), "haulers round-trip");
  require(restored.pods.size() == ops.pods.size(), "active pods round-trip");
  require(restored.sites.size() == ops.sites.size(), "delivery sites round-trip");
  near(restored.sites.front().deliveredTonnes,
       ops.sites.front().deliveredTonnes, 1e-6,
       "site deliveredTonnes round-trip");
  require(restored.sites.front().landedPods.size() ==
              ops.sites.front().landedPods.size(),
          "landed pods list round-trip");

  // Re-encode and ensure deterministic JSON output.
  std::string json2 = manifest_io::toJsonString(restored);
  require(json == json2, "manifest JSON round-trip must be canonical/idempotent");

  // Negative check: malformed JSON rejected.
  bool threw = false;
  try {
    (void)manifest_io::fromJsonString("{\"wrong_root\":{}}");
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  require(threw, "missing orbital_mining_manifest root must throw");
}
} // namespace

int main() {
  try {
    testExcavationAndSkyScars();
    testDeliberateTidalImpact();
    testDropPodDeliveryAndHaulers();
    testManifestJsonRoundTrip();
    std::cout << "orbital_mining_s2_test: all assertions passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "orbital_mining_s2_test FAILED: " << e.what() << '\n';
    return 1;
  }
}
