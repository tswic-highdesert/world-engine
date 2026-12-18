#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace planet {
// A listener snapshot for a short render-ahead window. No actor or cohort
// references cross from the hydration bubble into the audio queue.
struct FaunaAudioCue {
  enum Voice {
    Steps,
    Strider,
    Hound,
    Chitin,
    Raptor,
    Leviathan,
    Chorus,
    Count
  };
  using Stereo = std::array<float, 2>;
  std::array<Stereo, Count> gains{};
  struct Source {
    float gain = 0, pan = 0, distanceMetres = 0, heardLevel = 0;
  };
  std::array<Source, Count> sources{};
  float strideRate = 0;

  // Habitat levels are measured at the listener. Localized beds use the
  // direction of the breaking water, gas seep or smoker mouth.
  struct HabitatBeds {
    float jungle = 0, rain = 0, surf = 0, kelp = 0, bubbles = 0, vent = 0, ridge = 0;
    float surfShare = 0, surfPan = 0, bubblesPan = 0, ventPan = 0, ridgePan = 0;
    float canopy = 0, altitudeMetres = 0;
    float surfDistance = 0, bubblesDistance = 0, ventDistance = 0, ridgeDistance = 0;
    float caveEnclosure = 0, caveDrip = 0, caveReverb = 0;
  } beds;

  // Dynamic extreme-weather audio triggers (all zero when inactive).
  struct ExtremeWeather {
    int kind = 0; // 0=none, 1=lightning, 2=blizzard, 3=sandstorm
    float intensity = 0.f;
    std::uint32_t thunderSeq = 0;
    float thunderDistanceM = 0.f;
    float thunderPan = 0.f;
    float thunderGain = 0.f;
    float alpineWindMod = 0.f;
    float sandScourMod = 0.f;
  } extreme;

  void add(Voice voice, float level, float pan, float distanceMetres = 0.f,
           float reach = 160.f) {
    if (distanceMetres >= reach || level <= 0.f)
      return;
    float heard = level * (1.f - distanceMetres / reach) / (1.f + distanceMetres * .06f);
    auto &source = sources[voice];
    if (heard > source.heardLevel)
      source = {level, pan, distanceMetres, heard};
    else if (voice != Steps)
      return;
    // Only herd footfalls are a crowd. Each call has a single origin.
    if (voice != Steps)
      gains[voice] = {};
    float right = std::clamp(.5f + .5f * pan, 0.f, 1.f);
    auto &gain = gains[voice];
    gain[0] = std::min(1.f, gain[0] + heard * std::sqrt(1.f - right));
    gain[1] = std::min(1.f, gain[1] + heard * std::sqrt(right));
  }

  // Route Point-Skeleton Stage 2 desert fauna species triggers cleanly into
  // the existing spatialized voice channels (0=DesertOryx, 1=CanyonLizard,
  // 2=DesertRaptor, 3=DuneFox).
  void addDesertSpecies(int speciesKind, float level, float pan,
                        float distanceMetres, float gaitRate = 0.f,
                        bool haboobHunker = false) {
    if (level <= 0.f || distanceMetres >= 165.f)
      return;
    switch (speciesKind) {
    case 0: // Erg Sand-Strider (DesertOryx): low herd vocalization + sand hoofsteps
      add(Strider, level * (haboobHunker ? 0.35f : 0.72f), pan, distanceMetres, 150.f);
      if (gaitRate > 0.15f) {
        add(Steps, level * std::min(1.f, gaitRate * 0.55f), pan, distanceMetres, 85.f);
        strideRate = std::max(strideRate, std::clamp(gaitRate, 0.f, 2.5f));
      }
      break;
    case 1: // Canyon Frilled Monitor (CanyonLizard): dry sandstone/sand skitter
      add(Chitin, level * (haboobHunker ? 0.25f : 0.65f), pan, distanceMetres, 65.f);
      break;
    case 2: // Thermal Desert Raptor (DesertRaptor): soaring mesa cry
      add(Raptor, level * 0.85f, pan, distanceMetres, 165.f);
      break;
    case 3: // Dune Kit-Fox (DuneFox): desert yip/bark (muted when hunkered in haboob)
      add(Hound, level * (haboobHunker ? 0.18f : 0.68f), pan, distanceMetres, 110.f);
      break;
    case 4: // Armored Dune Burrower: soft sand digging footsteps + scute rustle
      add(Chitin, level * (haboobHunker ? 0.20f : 0.48f), pan, distanceMetres, 70.f);
      if (gaitRate > 0.12f) {
        add(Steps, level * std::min(0.85f, gaitRate * 0.45f), pan, distanceMetres, 65.f);
        strideRate = std::max(strideRate, std::clamp(gaitRate, 0.f, 2.0f));
      }
      break;
    case 5: // Carapace Sand Beetle: crisp subtle dry-sand tripod skitter
      add(Chitin, level * (haboobHunker ? 0.12f : 0.36f), pan, distanceMetres, 28.f);
      break;
    case 6: // Dune Strider Skimmer: graceful light hoofsteps + soft desert call
      add(Strider, level * (haboobHunker ? 0.25f : 0.54f), pan, distanceMetres, 130.f);
      if (gaitRate > 0.15f) {
        add(Steps, level * std::min(0.9f, gaitRate * 0.42f), pan, distanceMetres, 80.f);
        strideRate = std::max(strideRate, std::clamp(gaitRate, 0.f, 2.6f));
      }
      break;
    case 7: // Sun-Crested Desert Reptile: dry bench rock/sand dart skitter
      add(Chitin, level * (haboobHunker ? 0.18f : 0.52f), pan, distanceMetres, 55.f);
      break;
    default:
      break;
    }
  }
};
} // namespace planet
