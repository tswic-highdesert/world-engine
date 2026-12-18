#pragma once
#include "world_seed.hpp"
#include <iomanip>
#include <locale>
#include <sstream>

namespace planet {
// Specialize once per shader at compile time. All stages (including compute
// bakes and their CPU twins) see the locked world, without per-draw bindings.
inline std::string worldShaderSource(std::string source) {
  std::ostringstream constants;
  constants.imbue(std::locale::classic());
  constants << std::setprecision(17) << std::showpoint;
  const auto &s = world.seed;
  constants << "#define WORLD_RADIUS_M " << world.seaRadius
            << "\n#define WORLD_RADIUS_D " << world.seaRadius << "lf"
            << "\n#define WORLD_RADIUS_KM " << world.radiusKm
            << "\n#define WORLD_HEIGHT_RATIO " << world.heightRatio
            << "\n#define WORLD_DENSITY " << s.atmosphereDensity
            << "\n#define WORLD_RAYLEIGH vec3(" << s.rayleighTint.x << ","
            << s.rayleighTint.y << "," << s.rayleighTint.z << ")"
            << "\n#define WORLD_HAZE " << s.mieHaze
            << "\n#define WORLD_GRAVITY " << s.surfaceGravity
            << "\n#define WORLD_STORM_INTENSITY " << s.stormIntensity
            << "\n#define WORLD_WIND_SCALE " << s.windScale
            << "\n#define WORLD_PACKET_SPEED " << world.packetSpeed
            << "\n#define worldSeaOffset (" << s.seaLevelOffset << ")"
            << "\n#define worldDetailSeed " << world.detailSeed << "u"
            << "\n#define worldTempBias (" << s.climateTempBiasC << ")"
            << "\n#define worldMoisture " << s.climateMoistureScale
            << "\n#define worldReposeScale " << world.reposeScale
            << "\n#define worldErosionScale " << world.erosionScale
            << "\n#define worldTreeHeightScale " << world.treeHeightScale
            << "\n";
  // Seeded worlds sample their own region of the periodic cloud noise.
  if (world.weatherSeed)
    constants << "#define WORLD_CLOUD_OFFSET vec3(" << world.weatherUnit(40)
              << "," << world.weatherUnit(41) << "," << world.weatherUnit(42)
              << ")\n";
  auto version = source.find("#version");
  if (version == std::string::npos)
    throw std::invalid_argument("Shader has no version directive");
  source.insert(source.find('\n', version) + 1, constants.str());
  return source;
}
} // namespace planet
