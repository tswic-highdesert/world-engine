#include "planet_wildlife_ecosystem.hpp"
#include <cmath>
#include <filesystem>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace planet;
using namespace planet::wildlife_s3;

void check(bool cond, const std::string &msg) {
  if (!cond)
    throw std::runtime_error("wildlife_ecosystem_s3_test: " + msg);
}

// 1. Deterministic biome classification & strict biome-native species filtering.
void testDeterministicBiomeSelection() {
  BiomeSample highlands{820.0, 0.0, 0.30f, 0.15f, 0.08f, 6.0f, 0.0f, 0.25f,
                        {0, 0, 1}};
  BiomeSample desert{180.0, 0.0, 0.05f, 0.88f, 0.02f, 8.0f, 0.10f, 0.40f,
                     {1, 0, 0}};
  BiomeSample jungle{45.0, 0.0, 0.85f, 0.06f, 0.86f, 3.0f, 0.0f, 0.60f,
                     {0, 0, 1}};
  BiomeSample ocean{-18.0, 0.0, 1.0f, 0.0f, 0.0f, 5.0f, 0.0f, 0.10f, {1, 0, 0}};

  check(classifyBiome(highlands) == BiomeKind::Highlands,
        "Highlands biome misclassified");
  check(classifyBiome(desert) == BiomeKind::Desert,
        "Desert biome misclassified");
  check(classifyBiome(jungle) == BiomeKind::Jungle,
        "Jungle biome misclassified");
  check(classifyBiome(ocean) == BiomeKind::OceanKelp,
        "OceanKelp biome misclassified");

  Axis center = normalized({0.3, 0.85, 0.43});
  Axis fwd = skeleton::tangent({0, 0, 1}, center);

  auto verifyBiome = [&](const BiomeSample &s, BiomeKind expected) {
    FaunaSurfaces surf{[alt = s.elevationM](Axis) { return alt; },
                       [w = s.waterLevelM](Axis) { return w; },
                       {},
                       {}};
    WildlifeEcosystem a, b;
    check(a.autoPopulate(center, fwd, surf, s, 424242u) == expected,
          "autoPopulate returned wrong biome");
    check(b.autoPopulate(center, fwd, surf, s, 424242u) == expected,
          "second autoPopulate returned wrong biome");
    check(!a.actors().empty(), "empty biome population");
    check(a.actors().size() == b.actors().size(),
          "non-deterministic actor count");

    std::set<ArchetypeId> seen;
    for (size_t i = 0; i < a.actors().size(); ++i) {
      const auto &x = a.actors()[i];
      const auto &y = b.actors()[i];
      check(x.archetype == y.archetype && x.id == y.id && x.scale == y.scale,
            "non-deterministic actor identity");
      check(skeleton::magnitude(x.position - y.position) < 1e-9,
            "non-deterministic actor position");
      check(speciesAllowedInBiome(x.archetype, expected),
            "spawned foreign species in biome");
      check(x.poseValid, "actor missing Point-Skeleton S2 pose");
      seen.insert(x.archetype);
    }
    check(seen.size() >= 2, "expected multiple native archetypes per biome");
  };

  verifyBiome(highlands, BiomeKind::Highlands);
  verifyBiome(desert, BiomeKind::Desert);
  verifyBiome(jungle, BiomeKind::Jungle);
  verifyBiome(ocean, BiomeKind::OceanKelp);
  std::cout << "Deterministic biome species selection: PASS (4 biomes)\n";
}

// 2. Highlands 3-whisker slope-aware steering, seasonal drift, and predator
//    AmbushWait -> Stalking -> Chasing -> Scavenging/Recovering state loop.
void testHighlandsHerdAndPredator() {
  Axis up = normalized({0.22, 0.92, 0.32});
  Axis fwd = skeleton::tangent({0, 0, 1}, up);
  Axis right = normalized(wedge(fwd, up));
  Axis site = up * (radius + 600.0);

  // Meadow with a steep cliff ramp on +right (x > 8 m) and a solid 1.5 m boulder.
  constexpr double rockX = 0.0, rockZ = 6.5, rockR = 1.5;
  FaunaSurfaces surf{
      [&](Axis n) {
        double x = inner(n * radius - site, right);
        return 600.0 + (x > 8.0 ? (x - 8.0) * 0.92 : 0.0);
      },
      [](Axis) { return -100.0; },
      [&](Axis from, Axis dir, double reach) -> std::optional<skeleton::Hit> {
        Axis rel = from - site;
        double ox = inner(rel, right) - rockX;
        double oz = inner(rel, fwd) - rockZ;
        double dx = inner(dir, right);
        double dz = inner(dir, fwd);
        double a = dx * dx + dz * dz;
        if (a < 1e-12)
          return {};
        double b = 2.0 * (ox * dx + oz * dz);
        double c = ox * ox + oz * oz - rockR * rockR;
        double disc = b * b - 4.0 * a * c;
        if (disc < 0.0)
          return {};
        double t = (-b - std::sqrt(disc)) / (2.0 * a);
        if (t < 0.0 || t > reach)
          return {};
        Axis p = from + dir * t;
        double px = inner(p - site, right) - rockX;
        double pz = inner(p - site, fwd) - rockZ;
        return skeleton::Hit{p, normalized(right * px + fwd * pz), false};
      },
      {}};

  BiomeSample sample{600.0, -100.0, 0.35f, 0.12f, 0.05f, 5.5f, 0.0f, 0.2f,
                     fwd.render()};
  WildlifeEcosystem eco;
  eco.spawnBiomeZone(BiomeKind::Highlands, up, fwd, surf, sample, 777u);

  // Stage predator facing sideways 14 m from herd to test full state transitions.
  for (auto &a : eco.mutableActors()) {
    if (a.archetype == ArchetypeId::RidgePredator) {
      Axis pn = normalized(up + (right * -2.0 + fwd * -8.0) * (1.0 / radius));
      a.position = pn * (radius + surf.floor(pn));
      a.heading = right;
      a.state = CreatureState::AmbushWait;
      a.stateClock = 0.f;
    }
  }

  bool sawAmbush = false, sawStalk = false, sawChase = false;
  bool sawEndLoop = false, sawHerdAlertOrFlee = false, sawGrazeOrMigrate = false;
  Axis farObs = up * (radius + 680.0);

  for (int k = 0; k < 420; ++k) {
    eco.step(1.0 / 30.0, farObs, {}, surf, sample);
    for (const auto &a : eco.actors()) {
      check(a.poseValid, "Highlands actor lost valid Point-Skeleton S2 pose");
      if (a.archetype == ArchetypeId::RidgePredator) {
        if (a.state == CreatureState::AmbushWait)
          sawAmbush = true;
        if (a.state == CreatureState::Stalking)
          sawStalk = true;
        if (a.state == CreatureState::Chasing)
          sawChase = true;
        if (a.state == CreatureState::Scavenging ||
            a.state == CreatureState::Recovering)
          sawEndLoop = true;
      } else if (a.archetype == ArchetypeId::AntleredGrazer) {
        if (a.state == CreatureState::Grazing ||
            a.state == CreatureState::Migrating)
          sawGrazeOrMigrate = true;
        if (a.state == CreatureState::Alert ||
            a.state == CreatureState::Fleeing)
          sawHerdAlertOrFlee = true;
      }
    }
  }

  check(sawAmbush && sawStalk && sawChase && sawEndLoop,
        "RidgePredator failed full AmbushWait -> Stalking -> Chasing -> "
        "Scavenging/Recovering loop");
  check(sawGrazeOrMigrate && sawHerdAlertOrFlee,
        "AntleredGrazer herd failed graze/migrate & predator alert/flee transitions");
  std::cout << "Highlands herd & ridge predator loop: PASS\n";
}

// 3. Desert wind-shelter burrowing (haboob wind spikes + observer approach).
void testDesertWindShelterBurrowing() {
  Axis up = normalized({-0.45, 0.72, -0.52});
  Axis fwd = skeleton::tangent({0, 0, 1}, up);
  Axis right = normalized(wedge(fwd, up));

  FaunaSurfaces surf{[](Axis) { return 120.0; }, [](Axis) { return -100.0; },
                     {}, {}};
  std::vector<ShelterBoulder> boulders;
  for (int i = 0; i < 4; ++i) {
    double bx = (i % 2 == 0 ? -4.5 : 4.5);
    double bz = (i < 2 ? 3.5 : 10.5);
    Axis bn = normalized(up + (right * bx + fwd * bz) * (1.0 / radius));
    boulders.push_back({bn * (radius + 120.0), 1.6, right});
  }

  BiomeSample calm{120.0, -100.0, 0.04f, 0.92f, 0.0f, 6.0f, 0.05f, 0.5f,
                   fwd.render()};
  WildlifeEcosystem eco;
  eco.spawnBiomeZone(BiomeKind::Desert, up, fwd, surf, calm, 991u, boulders);
  Axis farObs = up * (radius + 220.0);

  // Calm phase: desert creatures actively skitter between shade boulders.
  int skitterMoving = 0;
  for (int k = 0; k < 60; ++k) {
    eco.step(1.0 / 30.0, farObs, {}, surf, calm);
    for (const auto &a : eco.actors())
      if (a.state == CreatureState::Skittering &&
          skeleton::magnitude(a.velocity) > 0.5)
        ++skitterMoving;
  }
  check(skitterMoving > 40,
        "Desert creatures failed to skitter between boulders in calm wind");

  // Haboob wind spike: windSpeedMps = 22 m/s, dustIntensity = 0.75 -> burrow!
  BiomeSample haboob = calm;
  haboob.windSpeedMps = 22.0f;
  haboob.dustIntensity = 0.75f;
  for (int k = 0; k < 90; ++k)
    eco.step(1.0 / 30.0, farObs, {}, surf, haboob);

  int burrowedCount = 0;
  for (const auto &a : eco.actors()) {
    if (a.state == CreatureState::Burrowed && a.burrowDepth >= 0.85f &&
        skeleton::magnitude(a.velocity) < 0.05)
      ++burrowedCount;
  }
  check(burrowedCount == int(eco.actors().size()),
        "Not all desert burrowers sheltered during haboob wind spike");

  // Wind subsides -> creatures emerge and resume skittering!
  for (int k = 0; k < 90; ++k)
    eco.step(1.0 / 30.0, farObs, {}, surf, calm);
  int emergedCount = 0;
  for (const auto &a : eco.actors())
    if (a.state == CreatureState::Skittering && a.burrowDepth < 0.1f)
      ++emergedCount;
  check(emergedCount == int(eco.actors().size()),
        "Desert creatures failed to emerge after haboob subsided");

  // Approach trigger in calm wind -> nearest creature ducks into boulder shade.
  Axis nearObs = boulders[0].position + up * 1.5;
  for (int k = 0; k < 75; ++k)
    eco.step(1.0 / 30.0, nearObs, {}, surf, calm);
  bool anyApproachBurrow = false;
  for (const auto &a : eco.actors())
    if (a.state == CreatureState::Burrowed && a.burrowDepth > 0.4f)
      anyApproachBurrow = true;
  check(anyApproachBurrow,
        "Desert creatures did not burrow when observer approached");

  std::cout << "Desert wind-shelter & approach burrowing: PASS\n";
}

// 4. Jungle startled perching flock burst takeoff + canopy gliders + floor fauna.
void testJungleStartledFlock() {
  Axis up = normalized({0.58, 0.54, 0.61});
  Axis fwd = skeleton::tangent({0, 0, 1}, up);
  FaunaSurfaces surf{[](Axis) { return 32.0; }, [](Axis) { return -10.0; },
                     {}, {}};
  BiomeSample jungle{32.0, -10.0, 0.86f, 0.05f, 0.90f, 3.0f, 0.0f, 0.3f,
                     fwd.render()};

  WildlifeEcosystem eco;
  eco.spawnBiomeZone(BiomeKind::Jungle, up, fwd, surf, jungle, 31415u);
  Axis farObs = up * (radius + 140.0);

  // Stay calm while observer is far.
  for (int k = 0; k < 30; ++k)
    eco.step(1.0 / 30.0, farObs, {}, surf, jungle);
  int perchedInitial = 0;
  for (const auto &a : eco.actors())
    if (a.archetype == ArchetypeId::PerchingForager &&
        a.state == CreatureState::Perched)
      ++perchedInitial;
  check(perchedInitial == 9, "Jungle forager flock did not stay perched calmly");

  // Survey bike / player rushes clearing -> startled takeoff burst!
  Axis bikePos = up * (radius + 33.5);
  Axis bikeVel = fwd * 9.0;
  bool sawTakeoffBurst = false;
  double maxBirdAltGain = 0.0;
  for (int k = 0; k < 75; ++k) {
    eco.step(1.0 / 30.0, bikePos, bikeVel, surf, jungle);
    for (const auto &a : eco.actors()) {
      if (a.archetype == ArchetypeId::PerchingForager) {
        if (a.state == CreatureState::TakeoffBurst)
          sawTakeoffBurst = true;
        double alt = skeleton::magnitude(a.position) - radius - 32.0;
        maxBirdAltGain = std::max(maxBirdAltGain, alt);
      }
    }
  }
  check(sawTakeoffBurst, "Perching flock failed to enter TakeoffBurst");
  check(maxBirdAltGain > 5.0,
        "Startled flock failed to climb during takeoff burst");
  std::cout << "Jungle startled flock burst (max climb " << maxBirdAltGain
            << " m): PASS\n";
}

// 5. Ocean Kelp 3D aquatic boid boundary clamping (never exiting water or
//    clipping seabed) & kelp stalk obstacle weaving.
void testOceanKelp3DBoids() {
  Axis up = normalized({0.66, 0.75, 0.039});
  Axis fwd = skeleton::tangent({-0.55, 0.63, 0.52}, up);
  Axis right = normalized(wedge(fwd, up));
  Axis site = up * radius;

  // Sloping canyon seabed (-14 m to -6 m) with surface at 0.0 m.
  FaunaSurfaces surf{
      [&](Axis n) {
        double x = inner(n * radius - site, right);
        return std::clamp(-11.0 + x * 0.25, -16.0, -5.0);
      },
      [](Axis) { return 0.0; },
      {},
      {}};

  std::vector<KelpObstacle> stalks;
  for (int i = 0; i < 4; ++i) {
    double kx = (i % 2 == 0 ? -3.0 : 3.0);
    double kz = (i < 2 ? 2.0 : 6.5);
    Axis kn = normalized(up + (right * kx + fwd * kz) * (1.0 / radius));
    double bed = surf.floor(kn);
    stalks.push_back({kn * (radius + bed), kn, 0.65, -bed * 0.9});
  }

  BiomeSample ocean{-11.0, 0.0, 1.0f, 0.0f, 0.0f, 4.0f, 0.0f, 0.1f,
                    fwd.render()};
  WildlifeEcosystem eco;
  eco.spawnBiomeZone(BiomeKind::OceanKelp, up, fwd, surf, ocean, 2026u, {},
                     stalks);

  // Inject deliberate aggressive upward & downward perturbations to stress test
  // the seabed & water-surface safety clamps!
  for (size_t i = 0; i < eco.mutableActors().size(); ++i) {
    auto &a = eco.mutableActors()[i];
    if (i % 3 == 0)
      a.velocity = a.velocity + up * 6.0;
    else if (i % 3 == 1)
      a.velocity = a.velocity - up * 6.0;
  }

  double minBottomClearance = 1e9;
  double minSurfaceClearance = 1e9;
  Axis diver = up * (radius - 6.0);
  for (int k = 0; k < 360; ++k) {
    eco.step(1.0 / 30.0, diver, {}, surf, ocean);
    for (const auto &a : eco.actors()) {
      Axis n = normalized(a.position);
      double alt = skeleton::magnitude(a.position) - radius;
      double bed = surf.floor(n);
      double sea = surf.water(n);
      double bottomClear = alt - bed;
      double surfaceClear = sea - alt;
      minBottomClearance = std::min(minBottomClearance, bottomClear);
      minSurfaceClearance = std::min(minSurfaceClearance, surfaceClear);
      check(std::isfinite(alt) && std::isfinite(a.velocity.x),
            "Non-finite aquatic boid state");
      check(bottomClear >= 0.47,
            "Aquatic boid clipped seabed clearance: " +
                std::to_string(bottomClear));
      check(surfaceClear >= 0.57,
            "Aquatic boid breached water surface clearance: " +
                std::to_string(surfaceClear));
    }
  }
  std::cout << "Ocean Kelp 3D boid clamping (min seabed clear "
            << minBottomClearance << " m, min surface clear "
            << minSurfaceClearance << " m): PASS\n";
}

// 6. Living World Audio S2 cooldown-gated wildlife call triggers, anti-spam,
//    and zero-clipping PCM verification.
void testAudioS2WildlifeTriggers(const std::filesystem::path &bankDir) {
  living_audio::Mixer mixer(bankDir);
  check(mixer.has(living_audio::Cue::Strider) &&
            mixer.has(living_audio::Cue::Hound) &&
            mixer.has(living_audio::Cue::Wingbeat) &&
            mixer.has(living_audio::Cue::Bubbles),
        "Living World Audio S2 bank missing expected wildlife cues");

  Axis up = normalized({0.3, 0.85, 0.43});
  Axis fwd = skeleton::tangent({0, 0, 1}, up);
  Axis right = normalized(wedge(fwd, up));

  // Verify cooldown gating under simultaneous flock burst (9 birds erupting at once).
  {
    FaunaSurfaces surf{[](Axis) { return 30.0; }, [](Axis) { return -10.0; },
                       {}, {}};
    BiomeSample jungle{30.0, -10.0, 0.85f, 0.05f, 0.88f, 3.0f, 0.0f, 0.2f,
                       fwd.render()};
    WildlifeEcosystem eco;
    eco.spawnBiomeZone(BiomeKind::Jungle, up, fwd, surf, jungle, 555u);
    Axis listener = up * (radius + 32.0);
    FaunaAudioCue cue{};

    constexpr int framesPerTick = living_audio::Mixer::sampleRate / 30;
    std::vector<float> pcm(size_t(framesPerTick) * 2u, 0.f);
    double peakAbs = 0.0;
    double energySum = 0.0;

    // Step 3 seconds (90 ticks) with startled flock bursting right beside listener.
    for (int k = 0; k < 90; ++k) {
      eco.step(1.0 / 30.0, listener, fwd * 9.0, surf, jungle);
      eco.updateAudio(1.0 / 30.0, listener, right, false, &mixer, &cue);
      std::fill(pcm.begin(), pcm.end(), 0.f);
      mixer.mix(pcm.data(), framesPerTick);
      for (float s : pcm) {
        check(std::isfinite(s), "Non-finite sample in wildlife audio mix");
        double a = std::abs(double(s));
        peakAbs = std::max(peakAbs, a);
        energySum += double(s) * double(s);
      }
    }

    check(peakAbs <= 0.99, "Audio clipping detected: peak=" + std::to_string(peakAbs));
    check(energySum > 0.01, "Wildlife audio mix was unexpectedly silent");
    check(eco.audioBridge().totalEmitted() >= 2,
          "Expected flock takeoff & call audio events");
    check(eco.audioBridge().totalSuppressed() > 20,
          "Cooldown gating failed to suppress audio spam");

    // Verify every pair of same-kind events obeys cooldown window.
    std::array<double, size_t(AudioTriggerKind::Count)> prevT;
    prevT.fill(-1000.0);
    bool sawTakeoff = false;
    for (const auto &ev : eco.audioBridge().events()) {
      check(ev.pan >= -1.f && ev.pan <= 1.f, "Out-of-range audio pan");
      check(ev.gain > 0.f && ev.gain <= 0.68f, "Out-of-range audio gain");
      double dt = ev.timestampSec - prevT[size_t(ev.kind)];
      check(dt + 1e-6 >= WildlifeAudioBridge::cooldownFor(ev.kind),
            "Audio cooldown violated for event kind");
      prevT[size_t(ev.kind)] = ev.timestampSec;
      if (ev.kind == AudioTriggerKind::FlockTakeoff)
        sawTakeoff = true;
    }
    check(sawTakeoff, "Missing FlockTakeoff Living World Audio trigger");
    std::cout << "Jungle audio triggers: emitted="
              << eco.audioBridge().totalEmitted()
              << ", suppressed=" << eco.audioBridge().totalSuppressed()
              << ", peak=" << peakAbs << "\n";
  }

  // Verify submerged underwater life triggers & zero clipping.
  {
    mixer.reset();
    FaunaSurfaces surf{[](Axis) { return -12.0; }, [](Axis) { return 0.0; },
                       {}, {}};
    BiomeSample ocean{-12.0, 0.0, 1.0f, 0.0f, 0.0f, 4.0f, 0.0f, 0.1f,
                      fwd.render()};
    WildlifeEcosystem eco;
    eco.spawnBiomeZone(BiomeKind::OceanKelp, up, fwd, surf, ocean, 888u);
    Axis listener = up * (radius - 6.0);
    FaunaAudioCue cue{};

    constexpr int framesPerTick = living_audio::Mixer::sampleRate / 30;
    std::vector<float> pcm(size_t(framesPerTick) * 2u, 0.f);
    double peakAbs = 0.0;
    double energySum = 0.0;
    for (int k = 0; k < 60; ++k) {
      eco.step(1.0 / 30.0, listener, {}, surf, ocean);
      eco.updateAudio(1.0 / 30.0, listener, right, true, &mixer, &cue);
      std::fill(pcm.begin(), pcm.end(), 0.f);
      mixer.mix(pcm.data(), framesPerTick);
      for (float s : pcm) {
        check(std::isfinite(s), "Non-finite underwater audio sample");
        peakAbs = std::max(peakAbs, std::abs(double(s)));
        energySum += double(s) * double(s);
      }
    }
    check(peakAbs <= 0.99, "Underwater audio clipped");
    check(energySum > 0.005, "Underwater wildlife ambient bed was silent");
    check(mixer.isBedActive(living_audio::Cue::Kelp),
          "Underwater Kelp ambient bed not active");
    bool sawUnderwater = false;
    for (const auto &ev : eco.audioBridge().events())
      if (ev.kind == AudioTriggerKind::UnderwaterLife)
        sawUnderwater = true;
    check(sawUnderwater, "Missing UnderwaterLife cooldown-gated event");
    std::cout << "Underwater audio triggers: peak=" << peakAbs << " PASS\n";
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc == 3 && std::string(argv[2]) == "--audio-only") {
      testAudioS2WildlifeTriggers(argv[1]);
      return 0;
    }
    if (argc > 2) {
      std::cerr << "usage: wildlife_ecosystem_s3_test <audio_bank_dir>\n";
      return 2;
    }
    testDeterministicBiomeSelection();
    testHighlandsHerdAndPredator();
    testDesertWindShelterBurrowing();
    testJungleStartledFlock();
    testOceanKelp3DBoids();
    if (argc == 2) testAudioS2WildlifeTriggers(argv[1]);
    std::cout << "wildlife_ecosystem_s3_test: ALL CHECKS PASSED\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
