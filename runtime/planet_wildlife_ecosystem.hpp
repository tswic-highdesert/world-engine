#pragma once
#include "living_world_audio.hpp"
#include "planet_fauna_micro.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace planet::wildlife_s3 {

// ---------------------------------------------------------------------------
// 1. Biome Classification & Deterministic Native Archetype Registry
// ---------------------------------------------------------------------------

enum class BiomeKind : uint8_t {
  Highlands = 0,
  Desert = 1,
  Jungle = 2,
  OceanKelp = 3,
  Count = 4
};

inline const char *biomeName(BiomeKind b) noexcept {
  switch (b) {
  case BiomeKind::Highlands:
    return "Highlands";
  case BiomeKind::Desert:
    return "Desert";
  case BiomeKind::Jungle:
    return "Jungle";
  case BiomeKind::OceanKelp:
    return "OceanKelp";
  case BiomeKind::Count:
    break;
  }
  return "Unknown";
}

struct BiomeSample {
  double elevationM = 0.0;
  double waterLevelM = 0.0;
  float wetness = 0.f;
  float aridity = 0.f;
  float canopyCover = 0.f;
  float windSpeedMps = 4.f;
  float dustIntensity = 0.f; // 0..1 haboob dust density
  float seasonPhase = 0.f;   // 0..1 seasonal orbit phase
  V3 seasonalMigrationDir{0.f, 0.f, 1.f};
};

// Pure deterministic biome selector shared by spatial spawning & unit tests.
inline BiomeKind classifyBiome(const BiomeSample &s) noexcept {
  if (s.waterLevelM - s.elevationM >= 1.5)
    return BiomeKind::OceanKelp;
  if (s.aridity >= 0.48f && s.wetness < 0.35f)
    return BiomeKind::Desert;
  if (s.elevationM >= 420.0 ||
      (s.elevationM >= 220.0 && s.canopyCover < 0.25f && s.aridity < 0.48f))
    return BiomeKind::Highlands;
  if (s.canopyCover >= 0.25f || s.wetness >= 0.38f)
    return BiomeKind::Jungle;
  if (s.aridity > s.wetness)
    return BiomeKind::Desert;
  if (s.elevationM > 180.0)
    return BiomeKind::Highlands;
  return BiomeKind::Jungle;
}

enum class ArchetypeId : uint8_t {
  AntleredGrazer = 0,      // Highlands: grazing antlered herd
  RidgePredator = 1,       // Highlands: stalking ridge predator
  SandSkimmer = 2,         // Desert: fast skittering sand-skimmer
  ArmoredBurrower = 3,     // Desert: armored boulder-shade burrower
  CanopyGlider = 4,        // Jungle: overhead gliding canopy flyer
  PerchingForager = 5,     // Jungle: perching flock w/ startled burst takeoff
  JungleFloorScavenger = 6,// Jungle: floor wildlife / scavenger
  KelpShoalFish = 7,       // OceanKelp: 3D boid schooling fish shoal
  CanyonReefSwimmer = 8,   // OceanKelp: kelp/canyon patrol swimmer
  Count = 9
};

struct ArchetypeSpec {
  ArchetypeId id;
  BiomeKind biome;
  SpeciesId skeletonSpecies;
  const char *name;
  const char *assetRelPath;
  float baseScale;
  float cruiseSpeed;
  float sprintSpeed;
  float bodyRadius;
  bool aquatic;
  bool aerial;
  bool predator;
  bool burrower;
};

inline constexpr std::array<ArchetypeSpec, size_t(ArchetypeId::Count)>
    kArchetypes{{
        {ArchetypeId::AntleredGrazer, BiomeKind::Highlands,
         SpeciesId::CragCapra, "Crag-Horn Antlered Grazer",
         "assets/highlands/cooked/crag-horn-grazer.pbrbin", 1.12f, 1.35f,
         5.4f, 0.72f, false, false, false, false},
        {ArchetypeId::RidgePredator, BiomeKind::Highlands,
         SpeciesId::ThornHound, "Rift Ridge Stalker",
         "assets/highlands/cooked/scree-burrow-scavenger.pbrbin", 1.48f, 1.55f,
         7.8f, 0.62f, false, false, true, false},
        {ArchetypeId::SandSkimmer, BiomeKind::Desert, SpeciesId::DuneShell,
         "Erg Sand-Skimmer",
         "assets/highlands/cooked/scree-burrow-scavenger.pbrbin", 1.05f, 4.6f,
         6.8f, 0.48f, false, false, false, true},
        {ArchetypeId::ArmoredBurrower, BiomeKind::Desert, SpeciesId::DuneShell,
         "Armored Salt-Pan Burrower",
         "assets/riparian-coast/cooked/armored-mud-skitterer-crab.pbrbin",
         1.22f, 2.8f, 5.2f, 0.52f, false, false, false, true},
        {ArchetypeId::CanopyGlider, BiomeKind::Jungle,
         SpeciesId::WildCliffRunner, "Canopy Wing-Glider",
         "assets/jungle/cooked/canopy-wing-glider.pbrbin", 1.55f, 6.2f, 9.5f,
         0.55f, false, true, false, false},
        {ArchetypeId::PerchingForager, BiomeKind::Jungle,
         SpeciesId::CarrionKite, "Crested Canopy Forager",
         "assets/woodland/cooked/crested-forager-bird.pbrbin", 1.35f, 5.4f,
         8.8f, 0.36f, false, true, false, false},
        {ArchetypeId::JungleFloorScavenger, BiomeKind::Jungle,
         SpeciesId::SporeCrawler, "Monsoon Floor Forager",
         "assets/jungle/cooked/dappled-forest-grazer.pbrbin", 0.96f, 1.15f,
         4.8f, 0.60f, false, false, false, false},
        {ArchetypeId::KelpShoalFish, BiomeKind::OceanKelp,
         SpeciesId::KelpSkimmer, "Amber Kelp-Shoal Fish",
         "assets/underwater/cooked/amber-reef-fish.pbrbin", 1.72f, 1.45f,
         3.1f, 0.24f, true, false, false, false},
        {ArchetypeId::CanyonReefSwimmer, BiomeKind::OceanKelp,
         SpeciesId::TideLancer, "Kelp Canyon Ribbon Swimmer",
         "assets/underwater/cooked/ribbon-fin-swimmer.pbrbin", 0.92f, 1.35f,
         2.8f, 0.85f, true, false, false, false},
    }};

inline const ArchetypeSpec &archetypeSpec(ArchetypeId id) noexcept {
  return kArchetypes[size_t(id)];
}

inline bool speciesAllowedInBiome(ArchetypeId id, BiomeKind biome) noexcept {
  return archetypeSpec(id).biome == biome;
}

inline std::vector<ArchetypeId> biomeSpecies(BiomeKind biome) {
  std::vector<ArchetypeId> out;
  for (const auto &spec : kArchetypes)
    if (spec.biome == biome)
      out.push_back(spec.id);
  return out;
}

// ---------------------------------------------------------------------------
// 2. Creature States, Environmental Anchors & Audio Trigger Events
// ---------------------------------------------------------------------------

enum class CreatureState : uint8_t {
  Grazing = 0,
  Migrating = 1,
  Alert = 2,
  Fleeing = 3,
  AmbushWait = 4,
  Stalking = 5,
  Chasing = 6,
  Scavenging = 7,
  Recovering = 8,
  Skittering = 9,
  Burrowed = 10,
  Perched = 11,
  TakeoffBurst = 12,
  Gliding = 13,
  Schooling = 14
};

struct ShelterBoulder {
  Axis position{}; // world point on planet sphere
  double radius = 1.6;
  Axis shadeDir{0, 0, 1}; // unit tangent lee/shade direction
};

struct KelpObstacle {
  Axis base{};   // seabed world point on planet sphere
  Axis up{0, 1, 0};
  double radius = 0.65;
  double height = 18.0;
};

struct PerchSpot {
  Axis position{};
  Axis up{0, 1, 0};
};

struct WildlifeActor {
  uint32_t id = 0;
  uint32_t groupId = 0;
  ArchetypeId archetype = ArchetypeId::AntleredGrazer;
  BiomeKind biome = BiomeKind::Highlands;
  CreatureState state = CreatureState::Grazing;
  Axis position{};
  Axis up{0, 1, 0};
  Axis heading{0, 0, 1};
  Axis velocity{};
  float scale = 1.f;
  float stamina = 1.f;
  float stateClock = 0.f;
  float phase = 0.f;
  float animTime = 0.f;
  float burrowDepth = 0.f; // 0 = exposed on sand, 1 = burrowed in shade lee
  float bank = 0.f;
  float pitch = 0.f;
  float lowerHead = 0.f;
  float takeoffDelay = 0.f;
  int targetAnchor = -1;
  uint32_t targetActorId = 0;
  bool juvenile = false;
  skeleton::Pose pose{};
  bool poseValid = false;
};

// Spatialized, cooldown-gated Living World Audio S2 wildlife trigger events.
enum class AudioTriggerKind : uint8_t {
  GrazingCalm = 0,
  PredatorAlert = 1,
  HerdRustle = 2,
  FlockTakeoff = 3,
  FlockCall = 4,
  DesertSkitter = 5,
  BurrowRustle = 6,
  UnderwaterLife = 7,
  Count = 8
};

struct WildlifeAudioEvent {
  AudioTriggerKind kind = AudioTriggerKind::GrazingCalm;
  living_audio::Cue cue = living_audio::Cue::Strider;
  uint32_t actorId = 0;
  float distanceMetres = 0.f;
  float pan = 0.f;
  float gain = 0.f;
  float pitchScale = 1.f;
  double timestampSec = 0.0;
  bool acceptedByMixer = false;
};

class WildlifeAudioBridge {
  static constexpr std::array<double, size_t(AudioTriggerKind::Count)>
      kCooldownSec{{
          4.5, // GrazingCalm
          3.2, // PredatorAlert
          1.6, // HerdRustle
          1.2, // FlockTakeoff
          3.5, // FlockCall
          2.4, // DesertSkitter
          2.2, // BurrowRustle
          2.8  // UnderwaterLife
      }};
  static constexpr double kGlobalMinGapSec = 0.22;

  double simTimeSec_ = 0.0;
  double lastGlobalSec_ = -100.0;
  std::array<double, size_t(AudioTriggerKind::Count)> lastKindSec_{};
  std::vector<WildlifeAudioEvent> emitted_;
  uint64_t totalEmitted_ = 0;
  uint64_t totalSuppressedByCooldown_ = 0;

  static living_audio::Cue cueFor(AudioTriggerKind kind) noexcept {
    switch (kind) {
    case AudioTriggerKind::GrazingCalm:
      return living_audio::Cue::Strider;
    case AudioTriggerKind::PredatorAlert:
      return living_audio::Cue::Hound;
    case AudioTriggerKind::HerdRustle:
      return living_audio::Cue::Bark;
    case AudioTriggerKind::FlockTakeoff:
      return living_audio::Cue::Wingbeat;
    case AudioTriggerKind::FlockCall:
      return living_audio::Cue::Raptor;
    case AudioTriggerKind::DesertSkitter:
      return living_audio::Cue::Chitin;
    case AudioTriggerKind::BurrowRustle:
      return living_audio::Cue::Scree;
    case AudioTriggerKind::UnderwaterLife:
      return living_audio::Cue::Bubbles;
    case AudioTriggerKind::Count:
      break;
    }
    return living_audio::Cue::Strider;
  }

public:
  WildlifeAudioBridge() { reset(); }

  void reset() {
    simTimeSec_ = 0.0;
    lastGlobalSec_ = -100.0;
    lastKindSec_.fill(-100.0);
    emitted_.clear();
    totalEmitted_ = 0;
    totalSuppressedByCooldown_ = 0;
  }

  void advanceClock(double dt) noexcept { simTimeSec_ += std::max(0.0, dt); }
  double clockSeconds() const noexcept { return simTimeSec_; }
  uint64_t totalEmitted() const noexcept { return totalEmitted_; }
  uint64_t totalSuppressed() const noexcept { return totalSuppressedByCooldown_; }
  const std::vector<WildlifeAudioEvent> &events() const noexcept {
    return emitted_;
  }
  void clearEvents() { emitted_.clear(); }

  static double cooldownFor(AudioTriggerKind kind) noexcept {
    return kCooldownSec[size_t(kind)];
  }

  bool tryEmit(AudioTriggerKind kind, uint32_t actorId, float distanceMetres,
               float pan, float gain, float pitchScale,
               living_audio::Mixer *mixer = nullptr,
               FaunaAudioCue *faunaCue = nullptr) {
    const size_t idx = size_t(kind);
    if (idx >= size_t(AudioTriggerKind::Count) || !std::isfinite(distanceMetres) ||
        !std::isfinite(pan) || !std::isfinite(gain) || gain <= 0.005f ||
        distanceMetres > 180.f)
      return false;
    if ((simTimeSec_ - lastKindSec_[idx]) < kCooldownSec[idx] ||
        (simTimeSec_ - lastGlobalSec_) < kGlobalMinGapSec) {
      ++totalSuppressedByCooldown_;
      return false;
    }

    const float clampedGain = std::clamp(gain, 0.f, 0.68f);
    const float clampedPan = std::clamp(pan, -1.f, 1.f);
    const float clampedPitch = std::clamp(pitchScale, 0.72f, 1.38f);
    const living_audio::Cue cue = cueFor(kind);

    bool played = false;
    if (mixer) {
      played = mixer->play(cue, std::max(0.5f, distanceMetres), clampedPan,
                           clampedGain, clampedPitch);
    }

    if (faunaCue) {
      switch (kind) {
      case AudioTriggerKind::GrazingCalm:
        faunaCue->add(FaunaAudioCue::Strider, clampedGain, clampedPan,
                      distanceMetres);
        break;
      case AudioTriggerKind::PredatorAlert:
        faunaCue->add(FaunaAudioCue::Hound, clampedGain, clampedPan,
                      distanceMetres);
        break;
      case AudioTriggerKind::HerdRustle:
        faunaCue->add(FaunaAudioCue::Steps, clampedGain, clampedPan,
                      distanceMetres);
        faunaCue->strideRate = std::max(faunaCue->strideRate, 0.72f);
        break;
      case AudioTriggerKind::FlockTakeoff:
      case AudioTriggerKind::FlockCall:
        faunaCue->add(FaunaAudioCue::Raptor, clampedGain, clampedPan,
                      distanceMetres);
        break;
      case AudioTriggerKind::DesertSkitter:
      case AudioTriggerKind::BurrowRustle:
        faunaCue->add(FaunaAudioCue::Chitin, clampedGain, clampedPan,
                      distanceMetres);
        break;
      case AudioTriggerKind::UnderwaterLife:
        faunaCue->beds.kelp = std::max(faunaCue->beds.kelp, clampedGain * 0.7f);
        faunaCue->beds.bubbles =
            std::max(faunaCue->beds.bubbles, clampedGain * 0.65f);
        faunaCue->beds.bubblesPan = clampedPan;
        faunaCue->beds.bubblesDistance = distanceMetres;
        break;
      case AudioTriggerKind::Count:
        break;
      }
    }

    lastKindSec_[idx] = simTimeSec_;
    lastGlobalSec_ = simTimeSec_;
    ++totalEmitted_;
    if (emitted_.size() >= 256)
      emitted_.erase(emitted_.begin());
    emitted_.push_back({kind, cue, actorId, distanceMetres, clampedPan,
                        clampedGain, clampedPitch, simTimeSec_, played});
    return true;
  }

  // Cooldown-gated audio dispatch for Desert Point-Skeleton Stage 2 species
  // (0=DesertOryx, 1=CanyonLizard, 2=DesertRaptor, 3=DuneFox).
  bool emitDesertFaunaCue(int desertSpeciesKind, uint32_t actorId,
                          float distanceMetres, float pan, float gain,
                          bool haboobHunker = false,
                          living_audio::Mixer *mixer = nullptr,
                          FaunaAudioCue *faunaCue = nullptr) {
    AudioTriggerKind kind = AudioTriggerKind::GrazingCalm;
    float pitch = 1.0f;
    switch (desertSpeciesKind) {
    case 0: // DesertOryx
      kind = haboobHunker ? AudioTriggerKind::HerdRustle
                          : AudioTriggerKind::GrazingCalm;
      pitch = 0.94f;
      break;
    case 1: // CanyonLizard
      kind = AudioTriggerKind::DesertSkitter;
      pitch = 1.16f;
      break;
    case 2: // DesertRaptor
      kind = AudioTriggerKind::FlockCall;
      pitch = 1.04f;
      break;
    case 3: // DuneFox
      kind = haboobHunker ? AudioTriggerKind::BurrowRustle
                          : AudioTriggerKind::PredatorAlert;
      pitch = haboobHunker ? 0.90f : 1.24f;
      break;
    default:
      return false;
    }
    return tryEmit(kind, actorId, distanceMetres, pan, gain, pitch, mixer,
                   faunaCue);
  }
};

// ---------------------------------------------------------------------------
// 3. Stage 3 Living World Wildlife Ecosystem Simulator
// ---------------------------------------------------------------------------

class WildlifeEcosystem {
  BiomeKind activeBiome_ = BiomeKind::Highlands;
  Axis zoneCenter_{0, 1, 0};
  Axis zoneForward_{0, 0, 1};
  Axis zoneRight_{1, 0, 0};
  uint32_t zoneSeed_ = 0;
  double simTime_ = 0.0;
  double carry_ = 0.0;
  uint32_t nextActorId_ = 1;
  bool populated_ = false;

  std::vector<WildlifeActor> actors_;
  std::vector<ShelterBoulder> boulders_;
  std::vector<KelpObstacle> kelp_;
  std::vector<PerchSpot> perches_;
  WildlifeAudioBridge audio_;

  static uint32_t hash32(uint32_t x) noexcept {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
  }
  static double roll01(uint32_t seed, uint32_t stream) noexcept {
    return double(hash32(seed + stream * 0x9e3779b9u) >> 8) * (1.0 / 16777216.0);
  }
  static Axis tangentDir(Axis v, Axis up) {
    return skeleton::tangent(v, up);
  }
  static void setState(WildlifeActor &a, CreatureState next) noexcept {
    if (a.state != next) {
      a.state = next;
      a.stateClock = 0.f;
    }
  }

  // 3-whisker slope-aware and obstacle-aware steering (Point-Skeleton S2 parity).
  static Axis threeWhiskerSteer(const WildlifeActor &a, Axis desiredDir,
                                double speed, const FaunaSurfaces &surfaces,
                                double maxClimbGrade = 0.42) {
    Axis radial = normalized(a.position);
    Axis baseDir = tangentDir(desiredDir, radial);
    Axis sideDir = normalized(wedge(radial, baseDir));
    Axis avoid{};
    const double lookahead = std::clamp(2.2 + speed * 0.45, 2.4, 4.8);
    const double hereFloor = surfaces.floor(radial);

    if (surfaces.obstacle) {
      constexpr std::array<double, 3> angles{{0.0, 0.56, -0.56}};
      for (double ang : angles) {
        Axis rayDir =
            normalized(baseDir * std::cos(ang) + sideDir * std::sin(ang));
        Axis origin = a.position + radial * 0.45;
        if (auto hit = surfaces.obstacle(origin, rayDir, lookahead)) {
          double dist = skeleton::magnitude(hit->point - origin);
          double weight = std::clamp((lookahead - dist) / lookahead, 0.0, 1.0);
          Axis push = tangentDir(hit->normal, radial);
          if (std::abs(ang) < 0.05) {
            bool leftHit = bool(surfaces.obstacle(
                origin, normalized(baseDir * 0.6 + sideDir * 0.8), lookahead));
            bool rightHit = bool(surfaces.obstacle(
                origin, normalized(baseDir * 0.6 - sideDir * 0.8), lookahead));
            double flank = (!leftHit || rightHit) ? 1.0 : -1.0;
            push = skeleton::direction(push + sideDir * (flank * 1.45),
                                       sideDir * flank);
          }
          avoid = avoid + push * (weight * (std::abs(ang) < 0.05 ? 2.4 : 1.35));
        }
      }
    }

    auto probeGrade = [&](Axis dir, double reachM) {
      Axis q = normalized(a.position + dir * reachM);
      double bed = surfaces.floor(q);
      double sea = surfaces.water(q);
      double grade = (bed - hereFloor) / reachM;
      bool wet = bed < sea - 0.10;
      return std::pair<double, bool>{grade, wet};
    };

    const double gradeReach = 2.6;
    auto [frontGrade, frontWet] = probeGrade(baseDir, gradeReach);
    if (frontWet || std::abs(frontGrade) > maxClimbGrade) {
      auto [leftGrade, leftWet] =
          probeGrade(normalized(baseDir * 0.78 + sideDir * 0.62), gradeReach);
      auto [rightGrade, rightWet] =
          probeGrade(normalized(baseDir * 0.78 - sideDir * 0.62), gradeReach);
      double leftCost = (leftWet ? 10.0 : 0.0) + std::abs(leftGrade);
      double rightCost = (rightWet ? 10.0 : 0.0) + std::abs(rightGrade);
      double flank = leftCost <= rightCost ? 1.0 : -1.0;
      double urge = frontWet
                        ? 2.8
                        : std::clamp((std::abs(frontGrade) - maxClimbGrade) *
                                         4.8,
                                     0.6, 2.6);
      avoid = avoid + sideDir * (flank * urge);
    }

    if (skeleton::magnitude(avoid) > 1e-6)
      return skeleton::direction(baseDir + avoid, baseDir);
    return baseDir;
  }

  static void articulateActor(WildlifeActor &a, const FaunaSurfaces &surfaces) {
    const auto &spec = archetypeSpec(a.archetype);
    float soar = (a.state == CreatureState::Gliding) ? 0.90f : 0.25f;
    skeleton::Motion motion{a.position, a.up,        a.heading, a.velocity,
                            a.phase,    a.animTime,  a.scale,   a.lowerHead,
                            a.bank,     soar};
    skeleton::articulate(a.pose, spec.skeletonSpecies, motion,
                         [&](Axis p, Axis /*up*/) -> skeleton::Hit {
                           Axis n = normalized(p);
                           return {n * (radius + surfaces.floor(n)), n, false};
                         });
    a.poseValid = true;
  }

  static Axis surfaceNormalAt(Axis pos, Axis heading,
                              const FaunaSurfaces &surfaces) {
    Axis radial = normalized(pos);
    Axis ahead = tangentDir(heading, radial);
    Axis side = normalized(wedge(radial, ahead));
    double rise = surfaces.floor(normalized(pos + ahead * 0.45)) -
                  surfaces.floor(normalized(pos - ahead * 0.45));
    double crossRise = surfaces.floor(normalized(pos + side * 0.45)) -
                       surfaces.floor(normalized(pos - side * 0.45));
    return normalized(radial - ahead * (rise / 0.9) - side * (crossRise / 0.9));
  }

  // -------------------------------------------------------------------------
  // Biome-Specific Tick Helpers
  // -------------------------------------------------------------------------

  void stepHighlands(double dt, Axis observerPos, Axis observerVel,
                     const FaunaSurfaces &surfaces,
                     const BiomeSample &sample) {
    // Seasonal migration drift projected cleanly onto local tangent plane.
    Axis rawMig = axis(sample.seasonalMigrationDir);
    if (skeleton::magnitude(rawMig) < 1e-4) {
      double ang = sample.seasonPhase * 2.0 * pi;
      rawMig = zoneForward_ * std::cos(ang) + zoneRight_ * std::sin(ang);
    }

    // Snapshot positions so all actors read consistent states this tick.
    const auto prev = actors_;

    for (size_t i = 0; i < actors_.size(); ++i) {
      auto &a = actors_[i];
      const auto &spec = archetypeSpec(a.archetype);
      a.stateClock += float(dt);
      a.animTime += float(dt);

      Axis radial = normalized(a.position);
      Axis steer = a.heading;
      double speed = spec.cruiseSpeed;

      if (a.archetype == ArchetypeId::AntleredGrazer) {
        Axis coh{}, ali{}, sep{};
        int herdN = 0;
        const WildlifeActor *danger = nullptr;
        double dangerDist = 30.0;
        for (const auto &b : prev) {
          if (b.id == a.id)
            continue;
          Axis delta = b.position - a.position;
          double d = skeleton::magnitude(delta);
          if (b.archetype == ArchetypeId::AntleredGrazer && d < 24.0) {
            coh = coh + delta;
            ali = ali + b.heading;
            ++herdN;
            if (d < 2.9)
              sep = sep - delta * (1.0 / std::max(0.12, d * d));
          } else if (b.archetype == ArchetypeId::RidgePredator &&
                     (b.state == CreatureState::Chasing ||
                      (b.state == CreatureState::Stalking && d < 14.0)) &&
                     d < dangerDist) {
            danger = &b;
            dangerDist = d;
          }
        }

        Axis toObs = observerPos - a.position;
        double obsDist = skeleton::magnitude(toObs);
        bool obsRush = obsDist < 15.0 &&
                       inner(observerVel, toObs) < -obsDist * 2.5;

        if (danger || obsRush ||
            ((a.state == CreatureState::Alert ||
              a.state == CreatureState::Fleeing) &&
             a.stateClock < 1.6f)) {
          if (a.state != CreatureState::Alert &&
              a.state != CreatureState::Fleeing)
            setState(a, CreatureState::Alert);
          if (a.state == CreatureState::Alert && a.stateClock > 0.30f)
            setState(a, CreatureState::Fleeing);
          Axis away = danger    ? (a.position - danger->position)
                      : obsRush ? (toObs * -1.0)
                                : a.heading;
          steer = tangentDir(away, radial) * 2.5 + sep * 0.65;
          speed = (a.state == CreatureState::Alert) ? 0.15 : spec.sprintSpeed;
        } else {
          // Alternate calm Grazing and seasonal Migration drift.
          double cycle = std::fmod(a.animTime + double(a.id) * 2.7, 16.0);
          if (cycle < 6.5) {
            setState(a, CreatureState::Grazing);
            speed = 0.0;
          } else {
            setState(a, CreatureState::Migrating);
            Axis mig = tangentDir(rawMig, radial);
            steer = mig * 1.15;
            if (herdN > 0)
              steer = steer + (coh * 0.08 + ali * 0.55) * (1.0 / herdN) +
                      sep * 1.35;
            speed = spec.cruiseSpeed;
          }
        }
      } else if (a.archetype == ArchetypeId::RidgePredator) {
        // Point-Skeleton S2 Ridge Predator loop:
        // AmbushWait -> Stalking -> Chasing -> Scavenging -> Recovering -> AmbushWait
        const WildlifeActor *prey = nullptr;
        double preyDist = 90.0;
        for (const auto &b : prev) {
          if (b.archetype != ArchetypeId::AntleredGrazer)
            continue;
          double d = skeleton::magnitude(b.position - a.position);
          if (d < preyDist) {
            preyDist = d;
            prey = &b;
          }
        }

        if (a.state == CreatureState::Scavenging) {
          speed = 0.0;
          if (a.stateClock >= 4.5f)
            setState(a, CreatureState::Recovering);
        } else if (a.state == CreatureState::Recovering) {
          speed = 0.70;
          steer = a.heading;
          if (a.stateClock >= 2.8f) {
            a.stamina = 1.f;
            setState(a, CreatureState::AmbushWait);
          }
        } else if (prey) {
          Axis toPrey = prey->position - a.position;
          Axis toPreyDir = tangentDir(toPrey, radial);
          a.targetActorId = prey->id;
          if (a.state != CreatureState::AmbushWait &&
              a.state != CreatureState::Stalking &&
              a.state != CreatureState::Chasing)
            setState(a, CreatureState::AmbushWait);

          if (a.state == CreatureState::AmbushWait) {
            speed = 0.0;
            steer = toPreyDir;
            if ((a.stateClock >= 0.45f && inner(a.heading, toPreyDir) > 0.88) ||
                a.stateClock >= 1.4f)
              setState(a, CreatureState::Stalking);
          } else if (a.state == CreatureState::Stalking) {
            speed = spec.cruiseSpeed;
            steer = toPreyDir;
            if ((a.stateClock >= 0.70f && preyDist < 22.0) ||
                (prey->state == CreatureState::Fleeing &&
                 a.stateClock >= 0.30f && preyDist < 34.0))
              setState(a, CreatureState::Chasing);
          } else if (a.state == CreatureState::Chasing) {
            double leadT = std::clamp(preyDist / 10.5, 0.0, 0.65);
            steer = tangentDir((prey->position + prey->velocity * leadT) -
                                   a.position,
                               radial);
            speed = spec.sprintSpeed;
            a.stamina = std::max(0.f, a.stamina - float(dt * 0.20));
            if (preyDist < 2.2) {
              setState(a, CreatureState::Scavenging);
              speed = 0.0;
            } else if (a.stateClock >= 5.0f || a.stamina <= 0.01f ||
                       preyDist > 54.0) {
              setState(a, CreatureState::Recovering);
              speed = 0.70;
            }
          }
        } else {
          setState(a, CreatureState::AmbushWait);
          speed = 0.0;
        }
      }

      if (speed > 0.05)
        steer = threeWhiskerSteer(a, steer, speed, surfaces, 0.44);

      const double turnRate =
          (a.state == CreatureState::Chasing || a.state == CreatureState::Fleeing)
              ? 8.5
              : (a.state == CreatureState::AmbushWait ? 6.0 : 5.2);
      Axis targetHeading = tangentDir(steer, radial);
      if (speed <= 0.01 && a.state != CreatureState::AmbushWait)
        targetHeading = a.heading;
      Axis nextHeading = tangentDir(
          a.heading * (1.0 - std::min(1.0, dt * turnRate)) +
              targetHeading * std::min(1.0, dt * turnRate),
          radial);

      Axis nextPos = a.position + nextHeading * (speed * dt);
      Axis n = normalized(nextPos);
      double bed = surfaces.floor(n);
      double sea = surfaces.water(n);
      if (bed < sea - 0.12) {
        nextPos = a.position;
        n = radial;
        bed = surfaces.floor(radial);
        nextHeading = tangentDir(nextHeading * -1.0, radial);
      }
      nextPos = n * (radius + bed);

      a.velocity = (nextPos - a.position) * (1.0 / dt);
      a.position = nextPos;
      a.up = surfaceNormalAt(a.position, nextHeading, surfaces);
      a.heading = tangentDir(nextHeading, a.up);
      a.phase += float(skeleton::magnitude(a.velocity) * dt /
                       std::max(0.35, double(spec.bodyRadius) * 1.4));

      float targetHead =
          (a.state == CreatureState::Grazing ||
           a.state == CreatureState::Scavenging)
              ? 1.0f
          : (a.state == CreatureState::AmbushWait) ? 0.72f
          : (a.state == CreatureState::Stalking)   ? 0.48f
          : (a.state == CreatureState::Recovering) ? 0.20f
                                                   : 0.0f;
      a.lowerHead += (targetHead - a.lowerHead) * float(std::min(1.0, dt * 4.5));
      articulateActor(a, surfaces);
    }
  }

  void stepDesert(double dt, Axis observerPos, Axis observerVel,
                  const FaunaSurfaces &surfaces, const BiomeSample &sample) {
    const bool haboob =
        sample.windSpeedMps >= 14.0f || sample.dustIntensity >= 0.35f;
    const bool extremeHaboob =
        sample.windSpeedMps >= 20.0f || sample.dustIntensity >= 0.65f;
    const auto prev = actors_;

    for (auto &a : actors_) {
      const auto &spec = archetypeSpec(a.archetype);
      a.stateClock += float(dt);
      a.animTime += float(dt);
      Axis radial = normalized(a.position);

      Axis toObs = observerPos - a.position;
      double obsDist = skeleton::magnitude(toObs);
      bool obsApproaching = obsDist < 24.0 &&
                            inner(observerVel, toObs) < -obsDist * 2.0;
      bool startled = obsDist < 14.0 || obsApproaching;

      // Pick nearest shelter boulder when seeking shade/burrow, or alternate
      // boulders when skittering across the erg.
      auto nearestBoulder = [&]() -> int {
        int best = -1;
        double bestD = 1e12;
        for (size_t bi = 0; bi < boulders_.size(); ++bi) {
          Axis shelterPt =
              boulders_[bi].position +
              boulders_[bi].shadeDir * (boulders_[bi].radius + 0.55);
          double d = skeleton::magnitude(shelterPt - a.position);
          if (d < bestD) {
            bestD = d;
            best = int(bi);
          }
        }
        return best;
      };

      if (boulders_.empty()) {
        // Fallback deterministic shelter anchor at zone center.
        Axis e = zoneRight_;
        boulders_.push_back(
            {zoneCenter_ * (radius + surfaces.floor(zoneCenter_)), 1.5, e});
      }

      if (haboob || startled) {
        int shelterIdx = nearestBoulder();
        a.targetAnchor = shelterIdx;
        const auto &b = boulders_[size_t(shelterIdx)];
        Axis shelterPt = b.position + b.shadeDir * (b.radius + 0.55);
        double distToShelter = skeleton::magnitude(shelterPt - a.position);

        if (distToShelter <= 2.3 || extremeHaboob) {
          setState(a, CreatureState::Burrowed);
          a.burrowDepth =
              std::min(1.0f, a.burrowDepth + float(dt * (extremeHaboob ? 3.2 : 2.2)));
          a.velocity = {};
          a.lowerHead = 0.85f;
        } else {
          setState(a, CreatureState::Skittering);
          a.burrowDepth = std::max(0.0f, a.burrowDepth - float(dt * 3.0));
          Axis dir = tangentDir(shelterPt - a.position, radial);
          dir = threeWhiskerSteer(a, dir, spec.sprintSpeed, surfaces, 0.52);
          Axis nextHeading =
              tangentDir(a.heading * (1.0 - std::min(1.0, dt * 10.0)) +
                             dir * std::min(1.0, dt * 10.0),
                         radial);
          Axis nextPos = a.position + nextHeading * (spec.sprintSpeed * dt);
          Axis n = normalized(nextPos);
          nextPos = n * (radius + surfaces.floor(n));
          a.velocity = (nextPos - a.position) * (1.0 / dt);
          a.position = nextPos;
          a.up = surfaceNormalAt(a.position, nextHeading, surfaces);
          a.heading = tangentDir(nextHeading, a.up);
        }
      } else {
        // Calm desert: emerge from burrow and dart between shade boulders!
        a.burrowDepth = std::max(0.0f, a.burrowDepth - float(dt * 1.8));
        if (a.burrowDepth > 0.20f) {
          setState(a, CreatureState::Burrowed);
          a.velocity = {};
        } else {
          if (a.targetAnchor < 0 || a.targetAnchor >= int(boulders_.size()))
            a.targetAnchor = int(a.id % boulders_.size());
          const auto &b = boulders_[size_t(a.targetAnchor)];
          Axis goal = b.position + b.shadeDir * (b.radius + 0.65);
          double dist = skeleton::magnitude(goal - a.position);
          if (dist < 1.8 && a.stateClock > 1.2f) {
            // Brief pause in boulder shade, then dart to a different boulder.
            if (boulders_.size() > 1) {
              uint32_t hop =
                  1u + (hash32(a.id * 37u + uint32_t(a.animTime * 2.f)) %
                        uint32_t(boulders_.size() - 1));
              a.targetAnchor = (a.targetAnchor + int(hop)) % int(boulders_.size());
            }
            a.stateClock = 0.f;
          }
          setState(a, CreatureState::Skittering);
          Axis toGoal = tangentDir(goal - a.position, radial);
          Axis side = normalized(wedge(radial, toGoal));
          double juke = 0.28 * std::sin(a.animTime * 4.2 + double(a.id));
          Axis desired = normalized(toGoal + side * juke);
          // Pack separation
          for (const auto &other : prev) {
            if (other.id == a.id)
              continue;
            Axis d = a.position - other.position;
            double m = skeleton::magnitude(d);
            if (m > 1e-4 && m < 1.8)
              desired = desired + tangentDir(d, radial) * ((1.8 - m) * 1.4);
          }
          desired = threeWhiskerSteer(a, desired, spec.cruiseSpeed, surfaces, 0.50);
          double speed = dist < 1.8 ? 0.25 : spec.cruiseSpeed;
          Axis nextHeading =
              tangentDir(a.heading * (1.0 - std::min(1.0, dt * 9.0)) +
                             desired * std::min(1.0, dt * 9.0),
                         radial);
          Axis nextPos = a.position + nextHeading * (speed * dt);
          Axis n = normalized(nextPos);
          nextPos = n * (radius + surfaces.floor(n));
          a.velocity = (nextPos - a.position) * (1.0 / dt);
          a.position = nextPos;
          a.up = surfaceNormalAt(a.position, nextHeading, surfaces);
          a.heading = tangentDir(nextHeading, a.up);
          a.lowerHead = 0.15f;
        }
      }

      a.phase += float(skeleton::magnitude(a.velocity) * dt /
                       std::max(0.25, double(spec.bodyRadius)));
      articulateActor(a, surfaces);
    }
  }

  void stepJungle(double dt, Axis observerPos, Axis observerVel,
                  const FaunaSurfaces &surfaces,
                  const BiomeSample & /*sample*/) {
    const auto prev = actors_;
    const double obsSpeed = skeleton::magnitude(observerVel);

    // Check if any flock bird already startled so neighbors cascade into takeoff.
    bool flockStartled = false;
    for (const auto &b : prev)
      if (b.archetype == ArchetypeId::PerchingForager &&
          b.state == CreatureState::TakeoffBurst) {
        flockStartled = true;
        break;
      }

    for (auto &a : actors_) {
      const auto &spec = archetypeSpec(a.archetype);
      a.stateClock += float(dt);
      a.animTime += float(dt);
      Axis radial = normalized(a.position);
      double floorAlt = surfaces.floor(radial);
      double curAlt = skeleton::magnitude(a.position) - radius;

      Axis toObs = observerPos - a.position;
      double obsDist = skeleton::magnitude(toObs);
      double startleRange = obsSpeed > 4.5 ? 34.0 : 24.0;

      if (a.archetype == ArchetypeId::PerchingForager) {
        if (a.state == CreatureState::Perched) {
          bool trigger = (obsDist < startleRange) ||
                         (flockStartled && obsDist < startleRange + 14.0);
          if (trigger) {
            if (a.takeoffDelay > 0.f) {
              a.takeoffDelay -= float(dt);
            } else {
              setState(a, CreatureState::TakeoffBurst);
              Axis away = tangentDir(a.position - observerPos, radial);
              Axis side = normalized(wedge(radial, away));
              double fan = (roll01(zoneSeed_, a.id * 17u) - 0.5) * 1.1;
              a.heading = normalized(away + side * fan + radial * 0.55);
            }
          }
          a.velocity = {};
          a.bank = 0.f;
          a.pitch = 0.f;
        } else if (a.state == CreatureState::TakeoffBurst) {
          // Explosive startled upward burst + radial scatter!
          Axis away = tangentDir(a.position - observerPos, radial);
          Axis side = normalized(wedge(radial, away));
          double swirl = ((a.id % 2 == 0) ? 1.0 : -1.0) *
                         (0.32 + 0.55 * roll01(zoneSeed_, a.id * 23u));
          Axis horiz = normalized(away * 0.72 + side * swirl);
          double climbBoost = 0.75 + 0.65 * roll01(zoneSeed_, a.id * 29u);
          double climb = std::clamp((4.6 - a.stateClock * 1.05) * climbBoost,
                                    1.2, 5.4);
          Axis desiredVel = horiz * spec.sprintSpeed + radial * climb;
          a.velocity = a.velocity * (1.0 - std::min(1.0, dt * 6.0)) +
                       desiredVel * std::min(1.0, dt * 6.0);
          Axis nextPos = a.position + a.velocity * dt;
          Axis n = normalized(nextPos);
          double alt =
              std::max(surfaces.floor(n) + 0.6, skeleton::magnitude(nextPos) - radius);
          a.position = n * (radius + alt);
          a.heading = skeleton::direction(a.velocity, a.heading);
          a.up = n;
          a.bank = float(swirl * 0.85);
          a.pitch = float(std::clamp(climb / spec.sprintSpeed, -0.5, 0.72));
          if (a.stateClock >= 2.2f || alt > floorAlt + 12.5)
            setState(a, CreatureState::Gliding);
        } else {
          // Wheeling overhead above the jungle canopy clearing.
          setState(a, CreatureState::Gliding);
          Axis centerPos =
              zoneCenter_ * (radius + surfaces.floor(zoneCenter_) + 11.5 +
                             double(a.id % 4) * 1.4);
          Axis toC = centerPos - a.position;
          Axis flat = toC - radial * inner(toC, radial);
          double d = skeleton::magnitude(flat);
          Axis inward = skeleton::direction(flat, a.heading);
          Axis orbit = normalized(wedge(radial, inward) +
                                  inward * std::clamp((d - 11.0) * 0.22, -1.2, 1.2));
          double targetAlt = floorAlt + 10.5 + double(a.id % 5) * 1.2;
          double vY = std::clamp((targetAlt - curAlt) * 1.2, -2.5, 2.5);
          Axis desiredVel = orbit * spec.cruiseSpeed + radial * vY;
          a.velocity = a.velocity * (1.0 - std::min(1.0, dt * 4.0)) +
                       desiredVel * std::min(1.0, dt * 4.0);
          Axis nextPos = a.position + a.velocity * dt;
          Axis n = normalized(nextPos);
          double alt = std::max(surfaces.floor(n) + 2.0,
                                skeleton::magnitude(nextPos) - radius);
          a.position = n * (radius + alt);
          a.heading = skeleton::direction(a.velocity, a.heading);
          a.up = n;
          a.bank = 0.36f;
          a.pitch = float(std::clamp(vY / spec.cruiseSpeed, -0.35, 0.35));

          if (obsDist > 42.0 && a.stateClock > 6.0f && a.targetAnchor >= 0 &&
              a.targetAnchor < int(perches_.size())) {
            a.position = perches_[size_t(a.targetAnchor)].position;
            a.up = perches_[size_t(a.targetAnchor)].up;
            a.velocity = {};
            setState(a, CreatureState::Perched);
          }
        }
      } else if (a.archetype == ArchetypeId::CanopyGlider) {
        setState(a, CreatureState::Gliding);
        double ang = a.animTime * 0.32 + double(a.id) * 2.1;
        double rx = 14.0 + double(a.id % 3) * 4.5;
        double rz = 18.0 + double(a.id % 2) * 5.0;
        Axis targetDir = normalized(
            zoneCenter_ + (zoneRight_ * (rx * std::sin(ang)) +
                           zoneForward_ * (rz * std::cos(ang))) *
                              (1.0 / radius));
        double targetAlt =
            surfaces.floor(targetDir) + 8.5 + double(a.id % 3) * 2.2 +
            1.4 * std::sin(ang * 2.0);
        Axis goal = targetDir * (radius + targetAlt);
        Axis desiredVel = skeleton::direction(goal - a.position, a.heading) *
                          spec.cruiseSpeed;
        a.velocity = a.velocity * (1.0 - std::min(1.0, dt * 3.5)) +
                     desiredVel * std::min(1.0, dt * 3.5);
        Axis nextPos = a.position + a.velocity * dt;
        Axis n = normalized(nextPos);
        double alt = std::max(surfaces.floor(n) + 5.0,
                              skeleton::magnitude(nextPos) - radius);
        a.position = n * (radius + alt);
        a.heading = skeleton::direction(a.velocity, a.heading);
        a.up = n;
        a.bank = float(0.28 * std::cos(ang));
        a.pitch = float(std::clamp(inner(a.velocity, n) / spec.cruiseSpeed,
                                   -0.4, 0.4));
      } else {
        // JungleFloorScavenger
        double speed = spec.cruiseSpeed;
        Axis steer = a.heading;
        if (obsDist < 13.0) {
          setState(a, CreatureState::Fleeing);
          steer = tangentDir(a.position - observerPos, radial);
          speed = spec.sprintSpeed;
        } else {
          double cyc = std::fmod(a.animTime + double(a.id) * 3.1, 12.0);
          if (cyc < 5.0) {
            setState(a, CreatureState::Scavenging);
            speed = 0.0;
            a.lowerHead = 0.85f;
          } else {
            setState(a, CreatureState::Grazing);
            double wander = std::sin(a.animTime * 0.55 + double(a.id) * 1.9);
            Axis side = normalized(wedge(radial, a.heading));
            steer = normalized(a.heading + side * (wander * 0.45));
            speed = spec.cruiseSpeed;
            a.lowerHead = 0.35f;
          }
        }
        if (speed > 0.05)
          steer = threeWhiskerSteer(a, steer, speed, surfaces, 0.48);
        Axis nextHeading = tangentDir(
            a.heading * (1.0 - std::min(1.0, dt * 6.0)) +
                steer * std::min(1.0, dt * 6.0),
            radial);
        Axis nextPos = a.position + nextHeading * (speed * dt);
        Axis n = normalized(nextPos);
        double bed = surfaces.floor(n);
        if (bed < surfaces.water(n) - 0.1) {
          nextPos = a.position;
          n = radial;
          bed = floorAlt;
          nextHeading = tangentDir(nextHeading * -1.0, radial);
        }
        nextPos = n * (radius + bed);
        a.velocity = (nextPos - a.position) * (1.0 / dt);
        a.position = nextPos;
        a.up = surfaceNormalAt(a.position, nextHeading, surfaces);
        a.heading = tangentDir(nextHeading, a.up);
      }

      a.phase += float(skeleton::magnitude(a.velocity) * dt /
                       std::max(0.3, double(spec.bodyRadius)));
      articulateActor(a, surfaces);
    }
  }

  void stepOceanKelp(double dt, Axis observerPos,
                     const FaunaSurfaces &surfaces,
                     const BiomeSample & /*sample*/) {
    static constexpr double kBottomMargin = 0.48;
    static constexpr double kSurfaceMargin = 0.58;
    const auto prev = actors_;

    // Gently orbiting school goal that weaves through the kelp corridor.
    const double t = simTime_;
    Axis goalDir = normalized(
        zoneCenter_ +
        (zoneRight_ * (3.6 * std::sin(0.24 * t)) +
         zoneForward_ * (4.2 * std::cos(0.19 * t))) *
            (1.0 / radius));
    double goalBed = surfaces.floor(goalDir);
    double goalSea = surfaces.water(goalDir);
    double goalSpan = std::max(0.5, (goalSea - kSurfaceMargin) -
                                        (goalBed + kBottomMargin));
    double goalAlt =
        std::clamp(goalBed + kBottomMargin + goalSpan * (0.46 + 0.16 * std::sin(0.37 * t)),
                   goalBed + kBottomMargin,
                   std::max(goalBed + kBottomMargin, goalSea - kSurfaceMargin));
    Axis schoolGoal = goalDir * (radius + goalAlt);

    for (auto &a : actors_) {
      const auto &spec = archetypeSpec(a.archetype);
      setState(a, CreatureState::Schooling);
      a.stateClock += float(dt);
      a.animTime += float(dt);

      Axis radial = normalized(a.position);
      double curBed = surfaces.floor(radial);
      double curSea = surfaces.water(radial);
      double curAlt = skeleton::magnitude(a.position) - radius;

      Axis acc{};
      if (a.archetype == ArchetypeId::KelpShoalFish) {
        Axis sep{}, ali{}, coh{};
        int neighbors = 0;
        for (const auto &b : prev) {
          if (b.id == a.id)
            continue;
          Axis d = b.position - a.position;
          double r2 = inner(d, d);
          if (b.archetype == ArchetypeId::KelpShoalFish) {
            if (r2 < 1e-8 || r2 > 20.25) // 4.5 m neighborhood
              continue;
            double dist = std::sqrt(r2);
            if (dist < 1.15)
              sep = sep - d * (0.85 / std::max(0.06, r2));
            ali = ali + b.velocity;
            coh = coh + d;
            ++neighbors;
          } else if (b.archetype == ArchetypeId::CanyonReefSwimmer && r2 < 12.25) {
            double dist = std::sqrt(std::max(1e-6, r2));
            acc = acc - d * (2.2 * (3.5 - dist) / dist);
          }
        }
        acc = acc + (schoolGoal - a.position) * 0.28 + sep;
        if (neighbors > 0) {
          acc = acc + coh * (0.32 / neighbors) +
                (ali * (1.0 / neighbors) - a.velocity) * 1.15;
        }
      } else {
        // CanyonReefSwimmer: graceful figure-8 patrol weaving through kelp.
        double ph = 0.22 * t + double(a.id) * 2.4;
        Axis pDir = normalized(
            zoneCenter_ + (zoneRight_ * (6.0 * std::sin(ph)) +
                           zoneForward_ * (5.2 * std::sin(2.0 * ph) * 0.6)) *
                              (1.0 / radius));
        double pBed = surfaces.floor(pDir);
        double pSea = surfaces.water(pDir);
        double pAlt = std::clamp(
            pBed + 2.4 + 0.8 * std::cos(ph * 1.3), pBed + kBottomMargin + 0.35,
            std::max(pBed + kBottomMargin + 0.35, pSea - kSurfaceMargin - 0.35));
        Axis pGoal = pDir * (radius + pAlt);
        acc = acc + (pGoal - a.position) * 0.45 - a.velocity * 0.25;
      }

      // Smoothly avoid kelp stalks (3D cylinders anchored to seabed).
      for (const auto &k : kelp_) {
        Axis rel = a.position - k.base;
        double h = inner(rel, k.up);
        if (h < -0.5 || h > k.height + 1.0)
          continue;
        Axis horiz = rel - k.up * h;
        double d = skeleton::magnitude(horiz);
        double clearR = k.radius + spec.bodyRadius + 1.45;
        if (d < clearR) {
          Axis out = d > 1e-4 ? horiz * (1.0 / d) : zoneRight_;
          Axis swirl = normalized(wedge(k.up, out));
          double sideSign = inner(a.velocity, swirl) >= 0.0 ? 1.0 : -1.0;
          double strength = (clearR - d) / clearR;
          acc = acc + (out * 3.8 + swirl * (sideSign * 2.4)) * strength;
        }
      }

      // Avoid canyon walls / basalt arches via 3D obstacle rays.
      if (surfaces.obstacle) {
        Axis fwd = skeleton::direction(a.velocity, a.heading);
        if (auto hit = surfaces.obstacle(a.position, fwd, 2.8)) {
          double d = skeleton::magnitude(hit->point - a.position);
          double w = std::clamp((2.8 - d) / 2.8, 0.0, 1.0);
          acc = acc + hit->normal * (5.5 * w);
        }
      }

      // Observer parting.
      Axis fromObs = a.position - observerPos;
      double obsD = skeleton::magnitude(fromObs);
      if (obsD > 1e-4 && obsD < 3.4)
        acc = acc + fromObs * (2.0 * (3.4 - obsD) / obsD);

      // Soft vertical boundary repulsion away from seabed & water surface.
      double minAlt = curBed + kBottomMargin;
      double maxAlt = curSea - kSurfaceMargin;
      if (minAlt > maxAlt) {
        double mid = 0.5 * (curBed + curSea);
        minAlt = maxAlt = mid;
      }
      if (curAlt < minAlt + 1.3)
        acc = acc + radial * (3.6 * (minAlt + 1.3 - curAlt));
      if (curAlt > maxAlt - 1.3)
        acc = acc - radial * (3.6 * (curAlt - (maxAlt - 1.3)));

      a.velocity = a.velocity + acc * dt;
      double spd = skeleton::magnitude(a.velocity);
      double minSpd = 0.65;
      double maxSpd = spec.sprintSpeed;
      if (spd < minSpd) {
        Axis fallback = skeleton::direction(a.velocity, a.heading);
        a.velocity = fallback * minSpd;
      } else if (spd > maxSpd) {
        a.velocity = a.velocity * (maxSpd / spd);
      }

      Axis nextPos = a.position + a.velocity * dt;
      Axis n = normalized(nextPos);
      double nBed = surfaces.floor(n);
      double nSea = surfaces.water(n);
      double nMin = nBed + kBottomMargin;
      double nMax = nSea - kSurfaceMargin;
      if (nMin > nMax) {
        double mid = 0.5 * (nBed + nSea);
        nMin = nMax = mid;
      }

      double nextAlt = skeleton::magnitude(nextPos) - radius;
      bool clampedLow = nextAlt < nMin;
      bool clampedHigh = nextAlt > nMax;
      nextAlt = std::clamp(nextAlt, nMin, nMax);
      if (clampedLow || clampedHigh) {
        double vRad = inner(a.velocity, n);
        if ((clampedLow && vRad < 0.0) || (clampedHigh && vRad > 0.0))
          a.velocity = a.velocity - n * vRad;
      }

      a.position = n * (radius + nextAlt);
      a.heading = skeleton::direction(a.velocity, a.heading);
      a.up = n;
      a.pitch = float(std::clamp(inner(a.heading, n), -0.42, 0.42));
      a.bank = 0.f;
      a.phase += float(skeleton::magnitude(a.velocity) * dt * 2.2);
      articulateActor(a, surfaces);
    }
  }

public:
  BiomeKind activeBiome() const noexcept { return activeBiome_; }
  uint32_t zoneSeed() const noexcept { return zoneSeed_; }
  double clockSeconds() const noexcept { return simTime_; }
  bool populated() const noexcept { return populated_; }
  const std::vector<WildlifeActor> &actors() const noexcept { return actors_; }
  std::vector<WildlifeActor> &mutableActors() noexcept { return actors_; }
  const std::vector<ShelterBoulder> &boulders() const noexcept {
    return boulders_;
  }
  const std::vector<KelpObstacle> &kelpObstacles() const noexcept {
    return kelp_;
  }
  const std::vector<PerchSpot> &perchSpots() const noexcept { return perches_; }
  const WildlifeAudioBridge &audioBridge() const noexcept { return audio_; }
  WildlifeAudioBridge &mutableAudioBridge() noexcept { return audio_; }

  void clear() {
    actors_.clear();
    boulders_.clear();
    kelp_.clear();
    perches_.clear();
    audio_.reset();
    populated_ = false;
    simTime_ = 0.0;
    carry_ = 0.0;
  }

  // Deterministically spawn a biome-native wildlife population at `centerDir`.
  void spawnBiomeZone(BiomeKind biome, Axis centerDir, Axis forwardDir,
                      const FaunaSurfaces &surfaces, const BiomeSample &sample,
                      uint32_t seed,
                      const std::vector<ShelterBoulder> &boulders = {},
                      const std::vector<KelpObstacle> &kelp = {},
                      const std::vector<PerchSpot> &perches = {}) {
    clear();
    activeBiome_ = biome;
    zoneCenter_ = normalized(centerDir);
    zoneForward_ = tangentDir(forwardDir, zoneCenter_);
    zoneRight_ = normalized(wedge(zoneForward_, zoneCenter_));
    zoneSeed_ = seed ^ (uint32_t(biome) * 0x517cc1b7u);
    nextActorId_ = 1;
    boulders_ = boulders;
    kelp_ = kelp;
    perches_ = perches;
    populated_ = true;

    auto atLocal = [&](double x, double z) -> Axis {
      return normalized(zoneCenter_ +
                        (zoneRight_ * x + zoneForward_ * z) * (1.0 / radius));
    };

    auto addActor = [&](ArchetypeId id, uint32_t groupId, Axis pos, Axis head,
                        CreatureState initState, float scaleMul, bool juvenile,
                        int anchorIdx = -1) {
      WildlifeActor a;
      a.id = nextActorId_++;
      a.groupId = groupId;
      a.archetype = id;
      a.biome = biome;
      a.state = initState;
      a.position = pos;
      a.up = normalized(pos);
      a.heading = skeleton::direction(head, zoneForward_);
      a.scale = archetypeSpec(id).baseScale * scaleMul;
      a.juvenile = juvenile;
      a.targetAnchor = anchorIdx;
      a.animTime = float(roll01(zoneSeed_, a.id * 11u) * 10.0);
      a.phase = float(roll01(zoneSeed_, a.id * 13u));
      a.takeoffDelay = float(roll01(zoneSeed_, a.id * 19u) * 0.55);
      if (initState == CreatureState::Grazing ||
          initState == CreatureState::Scavenging)
        a.lowerHead = 0.9f;
      else if (initState == CreatureState::AmbushWait)
        a.lowerHead = 0.72f;
      articulateActor(a, surfaces);
      actors_.push_back(a);
    };

    if (biome == BiomeKind::Highlands) {
      // 7 grazing antlered grazers in a cohesive alpine meadow herd.
      constexpr std::array<std::pair<double, double>, 7> herdOffsets{{
          {-2.4, 1.5}, {0.4, 2.8}, {3.2, 1.8}, {-4.2, 4.4},
          {-0.6, 5.6}, {2.8, 4.9}, {5.4, 3.6}
      }};
      for (size_t i = 0; i < herdOffsets.size(); ++i) {
        double jx = (roll01(zoneSeed_, uint32_t(10 + i * 3)) - 0.5) * 1.1;
        double jz = (roll01(zoneSeed_, uint32_t(11 + i * 3)) - 0.5) * 1.1;
        Axis n = atLocal(herdOffsets[i].first + jx, herdOffsets[i].second + jz);
        double bed = surfaces.floor(n);
        bool juv = (i == 1 || i == 5);
        float sc = juv ? 0.74f
                       : float(0.92 + 0.22 * roll01(zoneSeed_, uint32_t(12 + i * 3)));
        double yaw = (roll01(zoneSeed_, uint32_t(40 + i)) - 0.5) * 1.2;
        Axis head = normalized(zoneForward_ * std::cos(yaw) +
                               zoneRight_ * std::sin(yaw));
        CreatureState st = (i % 2 == 0) ? CreatureState::Grazing
                                        : CreatureState::Migrating;
        addActor(ArchetypeId::AntleredGrazer, 1, n * (radius + bed), head, st,
                 sc, juv);
      }
      // 1 stalking ridge predator positioned on the flank ridge overlooking herd.
      Axis predDir = atLocal(-10.5, 11.2);
      double predBed = surfaces.floor(predDir);
      Axis toHerd = tangentDir(zoneCenter_ - predDir, predDir);
      Axis predSide = normalized(wedge(predDir, toHerd));
      // Start angled slightly off-prey so AmbushWait pivots visibly toward herd.
      addActor(ArchetypeId::RidgePredator, 2, predDir * (radius + predBed),
               normalized(toHerd * 0.5 + predSide * 0.86),
               CreatureState::AmbushWait, 1.0f, false);
    } else if (biome == BiomeKind::Desert) {
      // Seed deterministic fallback shade boulders if caller supplied none.
      if (boulders_.empty()) {
        constexpr std::array<std::pair<double, double>, 5> fallbackBoulders{{
            {-5.5, 3.5}, {4.2, 4.8}, {-2.0, 9.2}, {6.8, 10.5}, {-8.0, 11.4}
        }};
        for (size_t i = 0; i < fallbackBoulders.size(); ++i) {
          Axis n = atLocal(fallbackBoulders[i].first, fallbackBoulders[i].second);
          boulders_.push_back(
              {n * (radius + surfaces.floor(n)), 1.7 + 0.3 * double(i % 3),
               zoneRight_});
        }
      }
      // 4 fast Sand-Skimmers + 5 Armored Burrowers darting between shade boulders.
      for (int i = 0; i < 9; ++i) {
        ArchetypeId id =
            (i < 4) ? ArchetypeId::SandSkimmer : ArchetypeId::ArmoredBurrower;
        int bIdx = i % int(boulders_.size());
        const auto &b = boulders_[size_t(bIdx)];
        double ang = roll01(zoneSeed_, uint32_t(100 + i * 2)) * 2.0 * pi;
        double rad = b.radius + 1.2 + roll01(zoneSeed_, uint32_t(101 + i * 2)) * 4.5;
        Axis pos = b.position +
                   (zoneRight_ * std::cos(ang) + zoneForward_ * std::sin(ang)) *
                       rad;
        Axis n = normalized(pos);
        pos = n * (radius + surfaces.floor(n));
        int nextB = (bIdx + 1) % int(boulders_.size());
        Axis head = tangentDir(boulders_[size_t(nextB)].position - pos, n);
        float sc = float(0.86 + 0.28 * roll01(zoneSeed_, uint32_t(140 + i)));
        addActor(id, i < 4 ? 1u : 2u, pos, head, CreatureState::Skittering, sc,
                 false, nextB);
      }
    } else if (biome == BiomeKind::Jungle) {
      // Seed perch spots in the clearing if caller supplied none.
      if (perches_.empty()) {
        for (int i = 0; i < 9; ++i) {
          double px = (roll01(zoneSeed_, uint32_t(200 + i * 2)) - 0.5) * 12.0;
          double pz = 2.0 + roll01(zoneSeed_, uint32_t(201 + i * 2)) * 11.0;
          Axis n = atLocal(px, pz);
          double alt = surfaces.floor(n) + 0.25 +
                       roll01(zoneSeed_, uint32_t(220 + i)) * 2.4;
          perches_.push_back({n * (radius + alt), n});
        }
      }
      // 9 Perching Forager flock birds.
      for (int i = 0; i < 9; ++i) {
        int pIdx = i % int(perches_.size());
        double yaw = roll01(zoneSeed_, uint32_t(240 + i)) * 2.0 * pi;
        Axis head = normalized(zoneForward_ * std::cos(yaw) +
                               zoneRight_ * std::sin(yaw));
        float sc = float(0.88 + 0.24 * roll01(zoneSeed_, uint32_t(260 + i)));
        addActor(ArchetypeId::PerchingForager, 1, perches_[size_t(pIdx)].position,
                 head, CreatureState::Perched, sc, false, pIdx);
      }
      // 3 Overhead Canopy Wing-Gliders.
      for (int i = 0; i < 3; ++i) {
        double ang = double(i) * 2.1;
        Axis n = atLocal(10.0 * std::sin(ang), 8.0 + 9.0 * std::cos(ang));
        double alt = surfaces.floor(n) + 8.5 + double(i) * 2.1;
        Axis head = normalized(zoneRight_ * std::cos(ang) -
                               zoneForward_ * std::sin(ang));
        addActor(ArchetypeId::CanopyGlider, 2, n * (radius + alt), head,
                 CreatureState::Gliding, 0.95f + 0.14f * float(i), false);
      }
      // 3 Floor wildlife / scavengers.
      constexpr std::array<std::pair<double, double>, 3> floorPos{{
          {-2.8, 6.2}, {2.4, 8.0}, {-0.6, 10.5}
      }};
      for (size_t i = 0; i < floorPos.size(); ++i) {
        Axis n = atLocal(floorPos[i].first, floorPos[i].second);
        double bed = surfaces.floor(n);
        Axis head = normalized(zoneForward_ * (i == 0 ? 0.5 : -0.4) +
                               zoneRight_ * (i == 1 ? -0.8 : 0.7));
        addActor(ArchetypeId::JungleFloorScavenger, 3, n * (radius + bed), head,
                 CreatureState::Grazing, 0.88f + 0.16f * float(i), i == 2);
      }
    } else if (biome == BiomeKind::OceanKelp) {
      // Seed deterministic kelp stalk obstacles if none supplied.
      if (kelp_.empty()) {
        constexpr std::array<std::pair<double, double>, 4> stalks{{
            {-3.4, 3.2}, {3.0, 2.8}, {-1.8, 6.8}, {2.6, 7.4}
        }};
        for (size_t i = 0; i < stalks.size(); ++i) {
          Axis n = atLocal(stalks[i].first, stalks[i].second);
          double bed = surfaces.floor(n);
          double sea = surfaces.water(n);
          kelp_.push_back({n * (radius + bed), n, 0.65,
                           std::max(4.0, (sea - bed) * 0.85)});
        }
      }
      // 56 3D boid schooling fish strictly inside water column margins.
      constexpr int kFishCount = 56;
      for (int i = 0; i < kFishCount; ++i) {
        double fx = (roll01(zoneSeed_, uint32_t(300 + i * 4)) - 0.5) * 9.5;
        double fz = (roll01(zoneSeed_, uint32_t(301 + i * 4)) - 0.5) * 9.5;
        double fyFrac = 0.25 + 0.50 * roll01(zoneSeed_, uint32_t(302 + i * 4));
        Axis n = atLocal(fx, fz);
        double bed = surfaces.floor(n);
        double sea = surfaces.water(n);
        double lo = bed + 0.55;
        double hi = std::max(lo, sea - 0.65);
        double alt = lo + (hi - lo) * fyFrac;
        float sc = float(0.75 + 0.50 * roll01(zoneSeed_, uint32_t(303 + i * 4)));
        addActor(ArchetypeId::KelpShoalFish, 1, n * (radius + alt),
                 normalized(zoneRight_ * 0.85 + zoneForward_ * 0.35),
                 CreatureState::Schooling, sc, false);
        actors_.back().velocity = actors_.back().heading * 1.4;
      }
      // 2 larger canyon/kelp patrol swimmers.
      for (int i = 0; i < 2; ++i) {
        Axis n = atLocal(i == 0 ? -4.2 : 4.5, i == 0 ? 5.2 : 8.4);
        double bed = surfaces.floor(n);
        double sea = surfaces.water(n);
        double lo = bed + 1.0;
        double hi = std::max(lo, sea - 1.0);
        double alt = lo + (hi - lo) * (i == 0 ? 0.52 : 0.68);
        addActor(ArchetypeId::CanyonReefSwimmer, 2, n * (radius + alt),
                 i == 0 ? zoneRight_ : zoneForward_, CreatureState::Schooling,
                 0.90f + 0.18f * float(i), false);
        actors_.back().velocity = actors_.back().heading * 1.3;
      }
    }

    (void)sample;
  }

  BiomeKind autoPopulate(Axis focusDir, Axis forwardDir,
                         const FaunaSurfaces &surfaces,
                         const BiomeSample &sample, uint32_t seed,
                         const std::vector<ShelterBoulder> &boulders = {},
                         const std::vector<KelpObstacle> &kelp = {},
                         const std::vector<PerchSpot> &perches = {}) {
    BiomeKind b = classifyBiome(sample);
    spawnBiomeZone(b, focusDir, forwardDir, surfaces, sample, seed, boulders,
                   kelp, perches);
    return b;
  }

  void step(double dt, Axis observerPos, Axis observerVel,
            const FaunaSurfaces &surfaces, const BiomeSample &sample) {
    if (!populated_ || actors_.empty())
      return;
    constexpr double kFixedStep = 1.0 / 30.0;
    carry_ += std::clamp(dt, 0.0, 0.25);
    while (carry_ + 1e-9 >= kFixedStep) {
      simTime_ += kFixedStep;
      switch (activeBiome_) {
      case BiomeKind::Highlands:
        stepHighlands(kFixedStep, observerPos, observerVel, surfaces, sample);
        break;
      case BiomeKind::Desert:
        stepDesert(kFixedStep, observerPos, observerVel, surfaces, sample);
        break;
      case BiomeKind::Jungle:
        stepJungle(kFixedStep, observerPos, observerVel, surfaces, sample);
        break;
      case BiomeKind::OceanKelp:
        stepOceanKelp(kFixedStep, observerPos, surfaces, sample);
        break;
      case BiomeKind::Count:
        break;
      }
      carry_ -= kFixedStep;
    }
  }

  // Evaluate spatialized, cooldown-gated Living World Audio S2 wildlife calls
  // from live creature states, routing into `mixer` and/or `faunaCue`.
  void updateAudio(double dt, Axis listenerEye, Axis listenerRight,
                   bool submerged, living_audio::Mixer *mixer = nullptr,
                   FaunaAudioCue *faunaCue = nullptr) {
    audio_.advanceClock(dt);
    if (!populated_ || actors_.empty())
      return;

    // Pick closest representative actor per audio category so a flock or herd
    // produces ONE spatialized call rather than spamming overlapping triggers.
    struct Candidate {
      bool valid = false;
      uint32_t actorId = 0;
      float dist = 1e9f;
      float pan = 0.f;
      float gain = 0.f;
      float pitch = 1.f;
    };
    std::array<Candidate, size_t(AudioTriggerKind::Count)> best{};

    auto consider = [&](AudioTriggerKind kind, const WildlifeActor &a,
                        float gain, float pitch = 1.f) {
      Axis delta = a.position - listenerEye;
      float dist = float(skeleton::magnitude(delta));
      if (dist > 150.f)
        return;
      float pan = float(inner(delta, listenerRight) / std::max(0.05, double(dist)));
      auto &slot = best[size_t(kind)];
      if (!slot.valid || dist < slot.dist)
        slot = {true, a.id, dist, pan, gain, pitch};
    };

    float underwaterPresence = 0.f;
    for (const auto &a : actors_) {
      const auto &spec = archetypeSpec(a.archetype);
      if (submerged) {
        if (spec.aquatic) {
          float dist = float(skeleton::magnitude(a.position - listenerEye));
          if (dist < 45.f) {
            underwaterPresence = std::max(
                underwaterPresence, std::clamp(1.f - dist / 45.f, 0.f, 1.f));
            consider(AudioTriggerKind::UnderwaterLife, a, 0.42f, 1.0f);
          }
        }
        continue;
      }
      if (spec.aquatic)
        continue;

      switch (a.state) {
      case CreatureState::Grazing:
      case CreatureState::Migrating:
        consider(AudioTriggerKind::GrazingCalm, a, 0.36f, 0.98f);
        break;
      case CreatureState::Alert:
      case CreatureState::Fleeing:
        consider(AudioTriggerKind::HerdRustle, a, 0.50f, 1.08f);
        break;
      case CreatureState::AmbushWait:
      case CreatureState::Stalking:
      case CreatureState::Chasing:
        consider(AudioTriggerKind::PredatorAlert, a,
                 a.state == CreatureState::Chasing ? 0.64f : 0.46f,
                 a.state == CreatureState::Chasing ? 1.12f : 0.94f);
        break;
      case CreatureState::TakeoffBurst:
        consider(AudioTriggerKind::FlockTakeoff, a, 0.60f, 1.05f);
        consider(AudioTriggerKind::FlockCall, a, 0.48f, 1.12f);
        break;
      case CreatureState::Gliding:
        consider(AudioTriggerKind::FlockCall, a, 0.34f, 0.96f);
        break;
      case CreatureState::Skittering:
        consider(AudioTriggerKind::DesertSkitter, a, 0.44f, 1.04f);
        break;
      case CreatureState::Burrowed:
        if (a.burrowDepth > 0.05f && a.burrowDepth < 0.95f)
          consider(AudioTriggerKind::BurrowRustle, a, 0.45f, 0.92f);
        break;
      default:
        break;
      }
    }

    if (mixer) {
      mixer->setSubmersion(submerged ? 1.f : 0.f, submerged ? 12.f : 0.f);
      if (submerged && underwaterPresence > 0.01f)
        mixer->bed(living_audio::Cue::Kelp, 0.28f * underwaterPresence, 0.f, 4.f);
      else
        mixer->bed(living_audio::Cue::Kelp, 0.f, 0.f, 0.f);
    }

    // Emit in priority order: urgent/startled cues first, ambient calm last.
    constexpr std::array<AudioTriggerKind, size_t(AudioTriggerKind::Count)>
        kPriority{{
            AudioTriggerKind::FlockTakeoff,
            AudioTriggerKind::PredatorAlert,
            AudioTriggerKind::HerdRustle,
            AudioTriggerKind::BurrowRustle,
            AudioTriggerKind::FlockCall,
            AudioTriggerKind::DesertSkitter,
            AudioTriggerKind::UnderwaterLife,
            AudioTriggerKind::GrazingCalm,
        }};
    for (AudioTriggerKind kind : kPriority) {
      const auto &c = best[size_t(kind)];
      if (c.valid)
        audio_.tryEmit(kind, c.actorId, c.dist, c.pan, c.gain, c.pitch, mixer,
                       faunaCue);
    }
  }
};

} // namespace planet::wildlife_s3
