#pragma once
#include "common.hpp"
#include <cstdint>
#include <stdexcept>
#include <string>

namespace planet {
// Schema 1. Radius is the solid reference datum. Navigation and water measure
// altitude above mean sea level. Optical coefficients are relative to the hero.
struct WorldSeed {
  std::string seedId = "canonical";
  uint64_t masterSeed = 0;
  float planetRadius = 600000;
  double surfaceGravity = 9.81, rotationPeriodSec = 19800;
  float axialTiltDeg = 23.5f, atmosphereDensity = 1,
        atmosphereScaleHeight = 6800;
  V3 rayleighTint{1, 1, 1};
  float mieHaze = 1, seaLevelOffset = 0;
  uint64_t tectonicSeed = 0;
  float climateTempBiasC = 0, climateMoistureScale = 1, moonTideScale = 1;
  float windScale = 1, islandArcStrength = 0, stormIntensity = 1;
  std::string moonSystem = "twin";

  static WorldSeed canonical() { return {}; }
};

// SplitMix64 is specified entirely in unsigned integer arithmetic.
inline uint64_t mixWorldBits(uint64_t x) {
  x += UINT64_C(0x9e3779b97f4a7c15);
  x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
  x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
  return x ^ (x >> 31);
}
inline uint32_t seedStream(uint64_t key) {
  return key ? uint32_t(mixWorldBits(key)) : 0;
}
inline WorldSeed numericWorld(uint64_t key) {
  WorldSeed s;
  if (!key)
    return s;
  s.seedId = std::to_string(key);
  s.masterSeed = key;
  s.tectonicSeed = mixWorldBits(key);
  auto fraction = [&](unsigned channel) {
    return float(mixWorldBits(key + channel) >> 40) / 16777216.f;
  };
  s.planetRadius = 260000 + 620000 * fraction(1);
  s.surfaceGravity = 4. + 11. * fraction(2);
  s.atmosphereDensity = .65f + fraction(3);
  s.atmosphereScaleHeight = 6800 * float(9.81 / s.surfaceGravity);
  s.seaLevelOffset = -210 + 520 * fraction(4);
  s.climateTempBiasC = -6 + 16 * fraction(5);
  s.climateMoistureScale = .45f + 1.25f * fraction(6);
  s.islandArcStrength = fraction(7);
  return s;
}
inline WorldSeed presetWorld(const std::string &id) {
  WorldSeed s;
  s.seedId = id;
  if (id == "canonical" || id == "canonical-hero") {
    s.seedId = "canonical";
    return s;
  }
  if (id == "arid-super-earth") {
    s.masterSeed = 0xa21d;
    s.tectonicSeed = 1024;
    s.planetRadius = 800000;
    s.surfaceGravity = 14.5;
    s.atmosphereDensity = 1.55f;
    s.atmosphereScaleHeight = 5300;
    s.rayleighTint = {2.7f, 1.08f, .36f};
    s.mieHaze = 1.65f;
    s.seaLevelOffset = -290;
    s.climateTempBiasC = 12;
    s.climateMoistureScale = .23f;
  } else if (id == "mist-jungle-moon" || id == "misty-jungle-moon") {
    s.masterSeed = 0x7157;
    s.tectonicSeed = 9503;
    s.planetRadius = 240000;
    s.surfaceGravity = 4.2;
    s.atmosphereDensity = 1.35f;
    s.atmosphereScaleHeight = 10400;
    s.rayleighTint = {.51f, 1.55f, 1.16f};
    s.mieHaze = 1.7f;
    s.climateTempBiasC = 5;
    s.climateMoistureScale = 1.9f;
    s.rotationPeriodSec = 27500;
    s.axialTiltDeg = 12;
    s.moonTideScale = .6f;
  } else if (id == "storm-archipelago") {
    s.masterSeed = 0x5702;
    s.tectonicSeed = 17267;
    s.seaLevelOffset = 340;
    s.climateTempBiasC = 2;
    s.climateMoistureScale = 1.42f;
    s.atmosphereDensity = 1.18f;
    s.mieHaze = 1.28f;
    s.windScale = 2.2f;
    s.moonTideScale = 1.8f;
    s.islandArcStrength = 1;
  } else
    throw std::invalid_argument("Unknown world preset: " + id);
  return s;
}

// One world per process. Install once at startup before constructing any scene,
// shader, cache or worker. Derived quantities are shared by all chart systems.
struct WorldParameters {
  WorldSeed seed;
  float seaRadius = seed.planetRadius + seed.seaLevelOffset;
  float radiusKm = seaRadius * .001f;
  double ceiling = 3.4 * seaRadius;
  float gravity = float(seed.surfaceGravity);
  float heightRatio = seed.atmosphereScaleHeight / 6800.f;
  float airTopKm = 42 * heightRatio;
  float reposeScale =
      seed.surfaceGravity == 9.81
          ? 1.f
          : std::clamp(std::pow(float(9.81 / seed.surfaceGravity), .35f), .72f,
                       1.45f);
  float erosionScale =
      (seed.surfaceGravity == 9.81 && seed.climateMoistureScale == 1.f &&
       seed.stormIntensity == 1.f)
          ? 1.f
          : std::clamp(std::sqrt(std::max(.05f, seed.climateMoistureScale)) *
                           std::pow(float(seed.surfaceGravity / 9.81), .25f) *
                           std::pow(std::max(.1f, seed.stormIntensity), .2f),
                       .35f, 2.2f);
  float treeHeightScale =
      seed.surfaceGravity == 9.81
          ? 1.f
          : std::clamp(std::pow(float(9.81 / seed.surfaceGravity), .25f), .75f,
                       1.35f);
  float packetSpeed =
      seed.surfaceGravity == 9.81
          ? 7.6f
          : float(7.6 * std::sqrt(seed.surfaceGravity / 9.81));
  double year = 120 * seed.rotationPeriodSec,
         seasonStep = seed.rotationPeriodSec / 4;
  double spin = 6.283185307179586 / seed.rotationPeriodSec;
  // Preserve the authored radian value at the original tilt.
  float tilt = seed.axialTiltDeg == 23.5f
                   ? .410152f
                   : float(seed.axialTiltDeg * .017453292519943295);
  // The authored tidal inlet and its hydraulic survey describe this bed only.
  bool heroCoast = seed.masterSeed == 0 && seed.tectonicSeed == 0 &&
                   seed.planetRadius == 600000 && seed.seaLevelOffset == 0 &&
                   seed.climateMoistureScale == 1 &&
                   seed.islandArcStrength == 0 && seed.surfaceGravity == 9.81 &&
                   seed.stormIntensity == 1;
  uint32_t detailSeed = seedStream(seed.masterSeed),
           plateSeed = seedStream(seed.tectonicSeed);
  // Zero keeps the authored hero cloud field and storm tracks.
  uint32_t weatherSeed =
      (seed.masterSeed | seed.tectonicSeed)
          ? uint32_t(mixWorldBits(seed.masterSeed ^
                                  mixWorldBits(seed.tectonicSeed ^
                                               UINT64_C(0x57ea7e5)))) |
                1u
          : 0u;
  // Uniform [0, 1) channel of the weather stream.
  double weatherUnit(unsigned channel) const {
    return double(mixWorldBits((uint64_t(weatherSeed) << 8) | channel) >> 11) *
           0x1p-53;
  }
};
class SelectedWorld {
  inline static WorldParameters parameters_{WorldSeed::canonical()};
  inline static bool locked_ = false;

public:
  static const WorldParameters &get() { return parameters_; }
  static void lock(const WorldSeed &seed) {
    if (locked_)
      throw std::logic_error("World already locked");
    parameters_ = WorldParameters{seed};
    locked_ = true;
  }
};
inline const WorldParameters &world = SelectedWorld::get();
} // namespace planet
