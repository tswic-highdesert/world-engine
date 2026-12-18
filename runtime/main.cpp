#include "asset_paths.hpp"
#include "common.hpp"
#include "gpu_profiler.hpp"
#include "graphics_settings.hpp"
#include "world_seed_json.hpp"
#include "world_seed_shader.hpp"
#include "canopy_light.hpp"
#include "forest.hpp"
#include "flight_controls.hpp"
#include "flight_demo.hpp"
#include "flight_mesh.hpp"
#include "flight_seeds.hpp"
#include "landscape.hpp"
#include "lens.hpp"
#include "rock_study.hpp"
#include "material_texture.hpp"
#include "shaders.hpp"
#include "root_vault.hpp"
#include "vault_trees.hpp"
#include "creek_surface.hpp"
#include "vault_cutbank.hpp"
#include "vault_feeder.hpp"
#include "wind_audio.hpp"
#include "world_explorer.hpp"
#include "planet_sites.hpp"
#include "outpost_editor.hpp"
#include "planet_extreme_weather.hpp"
#include "planet_weather_model.hpp"
#include <GL/glew.h>
#include <SDL3/SDL.h>
#include "playtest_telemetry.hpp"
#include "playtest_voice.hpp"
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <json-c/json.h>
#include <map>
#include <optional>
#include <memory>
#include <png.h>
#include <sstream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
struct Options {
  fs::path scene = "build/assets/outcrop.obj", capture, prop, propsManifest,
           weatherScript, profileGpu;
  fs::path outpostPath;
  std::optional<planet::outpost::Manifest> outposts;
  bool outpostEditor = false;
  std::string shot = "vista", moons = "twin", tidePhase;
  std::string humanOutfit = "street", humanPreset = "explorer";
  double tideGain = 1.;
  int overlay = 0;
  bool skeletonDebug = false;
  std::string creatureKind, skeletonOverlay = "off";
  std::optional<uint32_t> creatureSeed;
  int width = 1280, height = 720, frames = 1, fps = 30;
  bool framesExplicit = false;
  float start = 0, wind = 1, flex = 1, roughness = 1, propYaw = 0, propScale = 1;
  int treeLod = -1, treeSeed = 2107, furShells = 14, furStyle = 0;
  uint32_t stoneSeed = 0;
  planet::WorldSeed manifest;
  fs::path exportWorldSeed, lockWorldSeed;
  std::string lockedOutpostRef, lockedStripMineRef;
  uint64_t terrainSaveKey = 0;
  bool exportOnly = false;
  bool sunbreak = false, bloom = true, grade = true;
  bool demoStripMine = false, stripMineFlooded = false, stripMineDamBreach = false;
  double stripMineWeathering = -1.0;
  bool visbuf = false;
  bool meshShader = false;
  bool noMeshShader = false;
  fs::path stripMineManifest;
  // Photo Mode, Cinematic Planet Tour & Live GPU Telemetry HUD options.
  bool photoMode = false;
  std::optional<float> photoFocalMm;
  std::optional<float> photoEvBias;
  std::optional<float> photoFStop;
  std::optional<float> photoFocusM;
  bool photoDof = false;
  bool photoGrid = false;
  bool photoHideHud = false;
  std::optional<float> photoSunElevDeg;
  std::optional<float> photoSunAzDeg;
  std::optional<float> photoClouds;
  std::optional<float> photoRollDeg;
  bool planetTour = false;
  std::optional<double> tourProgress;
  bool gpuHud = false;
  bool graphicsMenu = false;
  std::optional<planet::graphics::QualityPreset> qualityPreset;
  bool microDisturbanceDemo = false;
  fs::path playtestSession;
  std::string playtestTester;
  planet::extreme_weather::Config extremeWeather{};
  bool weatherIntensityExplicit = false;
};
bool isFlight(const std::string &shot) {
  return shot == "flight" || shot == "flight-demo" || shot == "flight-ground" ||
         shot == "flight-walk-demo" || shot == "runner-inspect" ||
         shot == "fur-showcase";
}
bool isBikeShot(const std::string &shot) {
  return shot == "bike" || shot == "bike-demo" || shot == "bike-chase-demo" ||
         shot == "bike-traverse-demo" || shot == "bike-jungle-collision";
}
bool isHumanGaitStudy(const std::string &shot) {
  return shot == "human-walk-cycle" || shot == "human-jog-cycle";
}
bool isHumanShot(const std::string &shot) {
  return shot == "human" || shot == "human-demo" || shot == "human-1pp-demo" ||
         shot == "human-orbital-strike" || shot == "human-gta-showcase" || shot == "human-portrait" ||
         shot == "human-highlands" || shot == "human-jungle" || isHumanGaitStudy(shot) ||
         shot == "human-slope-demo" || shot == "human-water-demo" || shot == "human-bike-demo";
}
bool isScoutShot(const std::string &shot) {
  return shot == "scout" || shot == "scout-orbit" || shot == "scout-reentry" ||
         shot == "scout-canyon" || shot == "scout-landed" || shot == "scout-cockpit" ||
         shot == "scout-monsoon" || shot == "scout-dunes";
}
bool isMiningShot(const std::string &shot) {
  return shot=="orbital-mining" || shot=="orbital-mining-orbit" ||
    shot=="orbital-mining-ignition" || shot=="orbital-mining-carve" ||
    shot=="orbital-mining-breach" || shot=="orbital-mining-aftermath" ||
    shot=="orbital-mining-sequence" ||
    shot=="orbital-mining-s2-asteroid" || shot=="orbital-mining-s2-moon" ||
    shot=="orbital-mining-s2-reentry" || shot=="orbital-mining-s2-landing";
}
bool isStripMiningShot(const std::string &shot) {
  return shot == "strip-mine" || shot == "strip-mine-orbit" ||
         shot == "strip-mine-rim" || shot == "strip-mine-bench" ||
         shot == "strip-mine-flooded" || shot == "strip-mine-tailings" ||
         shot == "strip-mine-breach" || shot == "strip-mine-flood" ||
         shot == "strip-mine-raw" || shot == "strip-mine-weathered";
}
bool isPlanetShot(const std::string &shot) {
  return planet::planetShot(shot) || planet::voxelShot(shot) ||
         watershed::shotName(shot) || isBikeShot(shot) || isScoutShot(shot) ||
         isHumanShot(shot) || isMiningShot(shot) || isStripMiningShot(shot);
}
enum class World { Coast, Vault, VaultClay, TreeStudy };
World worldFor(const std::string &shot) {
  if (shot == "tree-orbit" || shot == "tree-root" || shot == "tree-crown" || shot == "tree-flight")
    return World::TreeStudy;
  if (shot == "vault-clay")
    return World::VaultClay;
  if (shot == "vault-current" || shot == "vault" || shot == "vault-slide" || shot == "vault-skim" || shot == "vault-bank" || shot == "vault-stones" || shot == "vault-gravel" || shot == "vault-dive" || shot == "vault-crown")
    return World::Vault;
  return World::Coast;
}
void usage() {
  std::cout << "outcrop [--scene OBJ] [--shot "
               "planet-voxel-tunnel|planet-voxel-breach|planet-voxel-dam|planet-voxel-pit|"
               "cave-jungle-arch|cave-jungle-interior|cave-lava-tube|cave-sea-arch|"
               "creature-spider-climb|creature-runner-overlay|creature-runner-replay|"
               "fauna-fire|fauna-reef|fauna-herd|fauna-herd-steer|fauna-spider|"
               "fauna-spider-ground-cliff|fauna-spider-cliff-wall|fauna-spider-wall-bark|"
               "fauna-predator-ambush|fauna-predator-pursuit|"
               "fauna-ocean|fauna-hunt|fauna-flyers|fauna-brush|"
               "wildlife-s3-highlands|wildlife-s3-desert|wildlife-s3-jungle|wildlife-s3-kelp|"
               "moon-phases|moon-rise|moon-orbit|moon-eclipse|tide-gate|tide-flats|tide-surge-super|tide-seam|"
               "planet|planet-migration|planet-jungle|planet-desert|planet-mountains|planet-storm|planet-dust|prop-inspect|"
               "ocean-reef|ocean-kelp|ocean-vents|ocean-trench|ocean-boat-storm|ocean-sub-dive|ocean-wildlife|ocean-dredge-plume|ocean-coast-surf|"
               "planet-runner|planet-runner-monsoon|planet-runner-rift|planet-runner-dunes|planet-runner-ground|"
               "planet-runner-run|planet-runner-side|planet-runner-climb|"
               "planet-runner-night-adapt|planet-runner-night-run|planet-runner-night-rift|"
               "world|world-basin|world-falls|world-cave|world-plains|world-headwaters|world-lake|world-gate|world-ice|"
               "human|human-demo|human-orbital-strike|human-portrait|human-highlands|human-jungle|human-gta-showcase|human-1pp-demo|human-slope-demo|human-water-demo|human-bike-demo|human-walk-cycle|human-jog-cycle|"
               "bike|bike-demo|bike-chase-demo|bike-traverse-demo|scout|scout-orbit|scout-reentry|scout-canyon|scout-landed|scout-cockpit|"
               "strip-mine|strip-mine-orbit|strip-mine-rim|strip-mine-bench|strip-mine-flooded|strip-mine-tailings|strip-mine-breach|strip-mine-flood|strip-mine-raw|strip-mine-weathered|"
               "flight|flight-demo|vista|inlet|grove|understory|meadow|"
               "waterline|close|approach|rock-study|vault|vault-current|vault-"
               "dive|vault-clay|vault-slide|vault-skim|vault-bank|vault-stones|"
               "vault-gravel|vault-crown|tree-orbit|tree-root|tree-crown|tree-"
               "flight] [--prop FILE.pbrbin] [--props MANIFEST.json] [--human-outfit street|survey|alpine] [--human-preset explorer|heavy_miner|lean_scout] "
               "[--prop-yaw DEG] [--prop-scale S] [--world-seed PRESET|JSON|UINT64] [--export-world-seed PATH] [--lock-world-seed PATH] [--outpost-manifest FILE] [--outpost-editor] "
               "[--moons twin|single|tyrant|none] [--tide-gain X] [--tide-phase low|flood|high|ebb] "
               "[--tree-seed N] [--creek-seed N] "
               "[--tree-lod auto|close|flight|distant] [--light "
               "overcast|sunbreak] [--width W "
               "--height H] [--time SECONDS | --season spring|summer|autumn|winter] "
               "[--overlay none|temp|moisture|biomass|fauna|trophic] [--weather-script FILE] [--weather-event none|lightning|blizzard|sandstorm] [--weather-intensity X] [--wind X --flex X --roughness X] "
               "[--skeleton-debug] [--skeleton-overlay off|on|xray] [--creature spider|runner] [--creature-seed N] [--demo-strip-mine] [--strip-mine-flooded] [--strip-mine-dam-breach] [--strip-mine-weathering 0..1] [--strip-mine-manifest PATH] [--visbuf] [--mesh-shader] [--no-mesh-shader] [--bloom on|off] [--grade on|off] [--quality low|medium|high|ultra] [--graphics-menu] [--photo-mode] [--photo-focal MM] [--photo-ev EV] [--photo-dof] [--photo-fstop N] [--photo-focus M] [--photo-grid] [--photo-hide-hud] [--photo-sun-elev DEG] [--photo-sun-az DEG] [--photo-clouds X] [--photo-roll DEG] [--tour] [--tour-progress U] [--gpu-hud] [--micro-disturbance-demo] [--capture DIR --frames N "
               "--fps N] [--profile-gpu OUTPUT.json] [--playtest-session DIR] [--playtest-tester NAME]\nInteractive: 1 close, 2 "
               "approach, 3 forest edge, 4 inlet, 5 grove, 6 understory, 7 "
               "waterline, F flight, V flight demo, P meadow, 8 vault, 9 "
               "slide, 0 skim, J creek current, B bank, G stones/gravel, D "
               "creek dive, H creek bloom, K creek grade, C clay, M model "
               "room, L lighting, Space pause, R "
               "restart, arrows tune wind/flex, [ ] "
               "wax roughness, right-click creek to disturb water, drag orbit, "
               "wheel zoom, F8 planet tour, F9 photo mode, F10 GPU telemetry, Shift+F10 cycle prototype, F11 cycle skeleton overlay, Esc exit.\n";
}
void setEnvVar(const char *name, const char *value) {
#if defined(_WIN32)
  _putenv_s(name, value);
#else
  setenv(name, value, 1);
#endif
}
Options parse(int argc, char **argv) {
  Options o;
  bool seedSelected = false, shotSelected = false, moonsSelected = false, seasonSelected = false, timeSelected = false;
  std::string season;
  if (const char *path = std::getenv("OUTCROP_WEATHER_SCRIPT"))
    o.weatherScript = path;
  auto number = [](const std::string &s) {
    size_t n;
    float v = std::stof(s, &n);
    if (n != s.size() || !std::isfinite(v))
      throw std::runtime_error("Invalid number: " + s);
    return v;
  };
  auto integer = [](const std::string &s) {
    size_t n;
    int v = std::stoi(s, &n);
    if (n != s.size())
      throw std::runtime_error("Invalid integer: " + s);
    return v;
  };
  for (int i = 1; i < argc; i++) {
    std::string arg = argv[i];
    if (arg == "--help") {
      usage();
      std::exit(0);
    }
    if (arg == "--skeleton-debug") { o.skeletonDebug=true; continue; }
    if (arg == "--demo-strip-mine") { o.demoStripMine = true; continue; }
    if (arg == "--strip-mine-flooded") { o.demoStripMine = true; o.stripMineFlooded = true; continue; }
    if (arg == "--strip-mine-dam-breach") { o.demoStripMine = true; o.stripMineDamBreach = true; continue; }
    if (arg == "--outpost-editor") { o.outpostEditor=true; continue; }
    if (arg == "--photo-mode") { o.photoMode = true; continue; }
    if (arg == "--photo-dof") { o.photoMode = true; o.photoDof = true; continue; }
    if (arg == "--photo-grid") { o.photoMode = true; o.photoGrid = true; continue; }
    if (arg == "--photo-hide-hud") { o.photoMode = true; o.photoHideHud = true; continue; }
    if (arg == "--tour") { o.planetTour = true; continue; }
    if (arg == "--gpu-hud") { o.gpuHud = true; continue; }
    if (arg == "--graphics-menu") { o.graphicsMenu = true; continue; }
    if (arg == "--visbuf") {
      o.visbuf = true;
      setEnvVar("OUTCROP_VISBUF", "1");
      continue;
    }
    if (arg == "--mesh-shader") {
      o.visbuf = true;
      o.meshShader = true;
      o.noMeshShader = false;
      setEnvVar("OUTCROP_VISBUF", "1");
      setEnvVar("OUTCROP_MESH_SHADER", "1");
      continue;
    }
    if (arg == "--no-mesh-shader") {
      o.meshShader = false;
      o.noMeshShader = true;
      setEnvVar("OUTCROP_MESH_SHADER", "0");
      continue;
    }
    if (arg == "--micro-disturbance-demo") {
      o.microDisturbanceDemo = true;
      continue;
    }
    if (++i == argc)
      throw std::runtime_error("Missing value for " + arg);
    std::string val = argv[i];
    if (arg == "--scene")
      o.scene = val;
    else if (arg == "--capture")
      o.capture = val;
    else if (arg == "--profile-gpu") {
      if (val.empty())
        throw std::runtime_error("GPU profile output path is empty");
      o.profileGpu = val;
    } else if (arg == "--playtest-session") {
      if (val.empty())
        throw std::runtime_error("Playtest session directory is empty");
      o.playtestSession = val;
    } else if (arg == "--playtest-tester") {
      o.playtestTester = val;
    } else if (arg == "--shot") {
      shotSelected = true;
      o.shot = val;
    } else if (arg == "--creature") {
      if (val != "runner" && val != "spider")
        throw std::runtime_error("Unknown prototype creature: " + val);
      o.creatureKind = val;
    } else if (arg == "--skeleton-overlay") {
      if (val != "off" && val != "on" && val != "xray")
        throw std::runtime_error("Unknown skeleton overlay: " + val);
      o.skeletonOverlay = val;
    } else if (arg == "--creature-seed") {
      if (val.empty() || val.find_first_not_of("0123456789") != std::string::npos)
        throw std::runtime_error("Invalid creature seed: " + val);
      auto seed = std::stoull(val);
      if (seed > UINT32_MAX) throw std::runtime_error("Creature seed exceeds 32 bits");
      o.creatureSeed = uint32_t(seed);
    }
    else if (arg == "--tree-seed")
      o.treeSeed = integer(val);
    else if (arg == "--tree-lod") {
      const std::array<std::string, 4> levels{"auto", "close", "flight", "distant"};
      auto it = std::find(levels.begin(), levels.end(), val);
      if (it == levels.end())
        throw std::runtime_error("Unknown tree LOD: " + val);
      o.treeLod = int(it - levels.begin()) - 1;
    } else if (arg == "--world-seed") {
      auto decoded = planet::seed_io::selectManifest(val);
      o.manifest = decoded.seed;
      o.lockedOutpostRef = decoded.outpostManifest;
      o.lockedStripMineRef = decoded.stripMineManifest;
      seedSelected = true;
    } else if (arg == "--export-world-seed") {
      o.exportWorldSeed = val;
    } else if (arg == "--lock-world-seed") {
      if (val.empty())
        throw std::runtime_error("Lock world seed output path is empty");
      o.lockWorldSeed = val;
    } else if (arg == "--outpost-manifest") {
      if (val.empty()) throw std::runtime_error("Outpost manifest path is empty");
      o.outpostPath = val;
    } else if (arg == "--strip-mine-manifest") {
      if (val.empty()) throw std::runtime_error("Strip mine manifest path is empty");
      o.stripMineManifest = val;
      o.demoStripMine = true;
    } else if (arg == "--strip-mine-weathering") {
      double wx = number(val);
      if (wx < 0.0 || wx > 1.0)
        throw std::runtime_error("--strip-mine-weathering must be in [0..1]");
      o.stripMineWeathering = wx;
      o.demoStripMine = true;
    } else if (arg == "--creek-seed") {
      int seed = integer(val);
      if (seed < 0)
        throw std::runtime_error("Creek seed must be nonnegative");
      o.stoneSeed = uint32_t(seed);
    } else if (arg == "--light") {
      if (val != "sunbreak" && val != "overcast")
        throw std::runtime_error("Unknown lighting condition: " + val);
      o.sunbreak = val == "sunbreak";
    } else if (arg == "--bloom" || arg == "--grade") {
      if (val != "on" && val != "off")
        throw std::runtime_error("Expected on or off for " + arg);
      (arg == "--bloom" ? o.bloom : o.grade) = val == "on";
    } else if (arg == "--quality") {
      auto parsed = planet::graphics::parsePresetArg(val);
      if (!parsed)
        throw std::runtime_error("Unknown --quality preset (low|medium|high|ultra): " + val);
      o.qualityPreset = *parsed;
    } else if (arg == "--width")
      o.width = integer(val);
    else if (arg == "--height")
      o.height = integer(val);
    else if (arg == "--frames") {
      o.frames = integer(val);
      o.framesExplicit = true;
    } else if (arg == "--fps")
      o.fps = integer(val);
    else if (arg == "--moons") {
      if (val != "twin" && val != "single" && val != "tyrant" && val != "none")
        throw std::runtime_error("Unknown moon system: " + val);
      o.moons = val;
      moonsSelected = true;
    } else if (arg == "--tide-gain") {
      o.tideGain = number(val);
      if (o.tideGain < 0.)
        throw std::runtime_error("Tide gain must be nonnegative");
    } else if (arg == "--tide-phase") {
      if (val != "low" && val != "flood" && val != "high" && val != "ebb")
        throw std::runtime_error("Unknown tide phase: " + val);
      o.tidePhase = val;
    } else if (arg == "--season") {
      season = val;
      seasonSelected = true;
    }
    else if (arg == "--overlay") {
      constexpr std::array<std::string_view, 6> modes{
          "none", "temp", "moisture", "biomass", "fauna", "trophic"};
      auto mode = std::find(modes.begin(), modes.end(), val);
      if (mode == modes.end())
        throw std::runtime_error("Unknown biosphere overlay: " + val);
      o.overlay = int(mode - modes.begin());
    } else if (arg == "--weather-script")
      o.weatherScript = val;
    else if (arg == "--weather-event")
      o.extremeWeather.kind = planet::extreme_weather::parseKind(val);
    else if (arg == "--weather-intensity") {
      float v = number(val);
      if (v < 0.f || v > 1.f)
        throw std::runtime_error("Weather intensity must be in [0, 1]: " + val);
      o.extremeWeather.intensity = v;
      o.weatherIntensityExplicit = true;
    } else if (arg == "--time") {
      o.start = number(val);
      seasonSelected = false;
      timeSelected = true;
    }
    else if (arg == "--wind")
      o.wind = number(val);
    else if (arg == "--fur-shells")
      o.furShells = std::clamp(integer(val), 0, 48);
    else if (arg == "--fur-style") {
      if (val == "short") o.furStyle = 0;
      else if (val == "long") o.furStyle = 1;
      else if (val == "hybrid") o.furStyle = 2;
      else throw std::runtime_error("Unknown fur style (short|long|hybrid): " + val);
    }
    else if (arg == "--flex")
      o.flex = number(val);
    else if (arg == "--roughness")
      o.roughness = number(val);
    else if (arg == "--prop")
      o.prop = val;
    else if (arg == "--human-outfit") {
      if (val != "street" && val != "survey" && val != "alpine")
        throw std::runtime_error("Unknown --human-outfit (street|survey|alpine): " + val);
      o.humanOutfit = val;
    } else if (arg == "--human-preset") {
      if (val != "explorer" && val != "heavy_miner" && val != "lean_scout")
        throw std::runtime_error("Unknown --human-preset (explorer|heavy_miner|lean_scout): " + val);
      o.humanPreset = val;
    } else if (arg == "--props")
      o.propsManifest = val;
    else if (arg == "--prop-yaw")
      o.propYaw = number(val);
    else if (arg == "--prop-scale")
      o.propScale = number(val);
    else if (arg == "--photo-focal") {
      o.photoMode = true;
      o.photoFocalMm = number(val);
    } else if (arg == "--photo-ev") {
      o.photoMode = true;
      o.photoEvBias = number(val);
    } else if (arg == "--photo-fstop") {
      o.photoMode = true;
      o.photoDof = true;
      o.photoFStop = number(val);
    } else if (arg == "--photo-focus") {
      o.photoMode = true;
      o.photoDof = true;
      o.photoFocusM = number(val);
    } else if (arg == "--photo-sun-elev") {
      o.photoMode = true;
      o.photoSunElevDeg = number(val);
    } else if (arg == "--photo-sun-az") {
      o.photoMode = true;
      o.photoSunAzDeg = number(val);
    } else if (arg == "--photo-clouds") {
      o.photoMode = true;
      o.photoClouds = number(val);
    } else if (arg == "--photo-roll") {
      o.photoMode = true;
      o.photoRollDeg = number(val);
    } else if (arg == "--tour-progress") {
      o.planetTour = true;
      o.tourProgress = double(number(val));
    } else
      throw std::runtime_error("Unknown option: " + arg);
  }
  if ((o.photoMode || o.planetTour || o.gpuHud || o.graphicsMenu) && !shotSelected)
    o.shot = "planet";
  if (!o.creatureKind.empty() && !shotSelected)
    o.shot = o.creatureKind == "spider" ? "creature-spider-climb" : "creature-runner-overlay";
  if (o.demoStripMine && !shotSelected)
    o.shot = o.stripMineDamBreach
                 ? "strip-mine-breach"
                 : (o.stripMineFlooded ? "strip-mine-flooded" : "strip-mine-rim");
  if (!o.outpostPath.empty()) {
    if (!shotSelected && o.creatureKind.empty()) o.shot = "planet";
    if (!isPlanetShot(o.shot))
      throw std::runtime_error("Outpost manifests require a planetary shot");
    std::string error;
    std::optional<double> layoutRadius;
    if (seedSelected)
      layoutRadius = planet::WorldParameters{o.manifest}.seaRadius;
    if (!planet::outpost::load(o.outpostPath, o.outposts.emplace(), error, layoutRadius))
      throw std::runtime_error(o.outpostPath.string() + ": " + error);
    if (seedSelected && o.manifest.masterSeed != o.outposts->seed)
      throw std::runtime_error("Outpost manifest seed differs from --world-seed");
    if (!seedSelected)
      o.manifest = o.outposts->version == 1 ? planet::numericWorld(o.outposts->seed)
                                            : planet::seed_io::decode(o.outposts->worldLock);
    if (o.stripMineManifest.empty() && !o.outposts->stripMineManifest.empty()) {
      fs::path ref(o.outposts->stripMineManifest);
      o.stripMineManifest =
          ref.is_absolute() || fs::exists(ref) ? ref : (o.outpostPath.parent_path() / ref);
    }
  }
  if (o.stripMineManifest.empty() && !o.lockedStripMineRef.empty())
    o.stripMineManifest = o.lockedStripMineRef;
  if (o.outpostEditor) {
    if (!shotSelected && o.creatureKind.empty()) o.shot = "planet";
    if (!isPlanetShot(o.shot))
      throw std::runtime_error("--outpost-editor requires a planetary shot");
    if (o.outpostPath.empty())
      o.outpostPath = "outpost-layout.json";
  }
  if (!isPlanetShot(o.shot) && !isFlight(o.shot) &&
      o.shot != "close" && o.shot != "approach" &&
      o.shot != "vista" && o.shot != "meadow" && o.shot != "inlet" &&
      o.shot != "grove" && o.shot != "understory" && o.shot != "waterline" &&
      o.shot != "rock-study" && worldFor(o.shot) == World::Coast)
    throw std::runtime_error("Unknown camera shot: " + o.shot);
  if (o.width < 1 || o.height < 1 || o.width > 8192 || o.height > 8192 ||
      o.frames < 1 || o.fps < 1 || o.start < 0 || o.wind < 0 || o.flex < 0 ||
      o.roughness <= 0 || o.propScale <= 0)
    throw std::runtime_error(
        "Invalid dimensions, timing or material parameters");
  if (moonsSelected) o.manifest.moonSystem = o.moons;
  o.moons = o.manifest.moonSystem;
  o.manifest.moonTideScale *= float(o.tideGain);
  if (!(o.manifest.moonTideScale <= planet::seed_io::maxMoonTideScale))
    throw std::invalid_argument("Effective moon tide scale exceeds 100");
  o.tideGain = o.manifest.moonTideScale;
  if (o.outposts) {
    auto &layout = *o.outposts;
    if (!planet::outpost::matchesWorld(layout, o.manifest)) {
      // An empty legacy template can acquire a full world lock on its first save.
      if (layout.version != 1 || !layout.stamps.empty() || !layout.structures.empty())
        throw std::runtime_error("Outpost layout belongs to a different world");
      layout.version = 2;
      layout.worldLock = planet::seed_io::encode(o.manifest);
    }
  }
  if (o.outpostEditor && !o.outposts) {
    planet::outpost::Manifest empty;
    empty.version = 2;
    empty.seed = o.manifest.masterSeed;
    empty.worldLock = planet::seed_io::encode(o.manifest);
    o.outposts = std::move(empty);
  }
  if (!o.weatherIntensityExplicit &&
      o.extremeWeather.kind != planet::extreme_weather::Kind::None)
    o.extremeWeather.intensity = .85f;
  if (o.extremeWeather.kind == planet::extreme_weather::Kind::None)
    o.extremeWeather.intensity = 0.f;
  planet::SelectedWorld::lock(o.manifest);
  o.terrainSaveKey = planet::seed_io::terrainSaveKey(o.manifest);
  if (seasonSelected)
    o.start = float(planet::seasonTimestamp(season));
  else if (!timeSelected) {
    if (o.shot == "woodland-winter")
      o.start = float(planet::seasonTimestamp("winter"));
    else if (o.shot == "woodland-floor" || o.shot == "woodland-canopy" ||
             o.shot == "woodland-fauna-hero" || o.shot == "micro-woodland" ||
             o.shot == "micro-gossamer")
      o.start = float(planet::seasonTimestamp("autumn"));
  }
  if (!o.profileGpu.empty() && o.capture.empty() && !o.framesExplicit)
    o.frames = 60;
  o.exportOnly = (!o.exportWorldSeed.empty() || !o.lockWorldSeed.empty()) &&
                 o.capture.empty() && !shotSelected;
  if (!shotSelected && o.creatureKind.empty() &&
      ((seedSelected && o.terrainSaveKey != 0) || !o.playtestSession.empty()))
    o.shot = "planet";
  return o;
}
// Offline graphics proof can audit successful compiles and links too: drivers
// may put diagnostics in the info log even when a program is usable.
void auditShaderLog(GLuint object, bool program) {
  if (!std::getenv("OUTCROP_SHADER_LOGS"))
    return;
  GLint size = 0;
  if (program)
    glGetProgramiv(object, GL_INFO_LOG_LENGTH, &size);
  else
    glGetShaderiv(object, GL_INFO_LOG_LENGTH, &size);
  if (size <= 1)
    return;
  std::string log(size, '\0');
  if (program)
    glGetProgramInfoLog(object, size, nullptr, log.data());
  else
    glGetShaderInfoLog(object, size, nullptr, log.data());
  std::fprintf(stderr, "%s info log: %s\n", program ? "Program" : "Shader",
               log.c_str());
}
// Shader look-dev without a rebuild: OUTCROP_SHADER_DUMP_DIR writes every
// stage source as <hash>.glsl, and OUTCROP_SHADER_OVERRIDE_DIR replaces a stage
// with the file of the same name when one exists.
void shaderSourceHook(std::string &source) {
  const char *dump = std::getenv("OUTCROP_SHADER_DUMP_DIR");
  const char *over = std::getenv("OUTCROP_SHADER_OVERRIDE_DIR");
  if (!dump && !over)
    return;
  uint64_t hash = 1469598103934665603ull;
  for (unsigned char c : source)
    hash = (hash ^ c) * 1099511628211ull;
  char name[32];
  std::snprintf(name, sizeof(name), "/%016llx.glsl", static_cast<unsigned long long>(hash));
  if (dump)
    std::ofstream(std::string(dump) + name, std::ios::binary) << source;
  if (over) {
    std::ifstream in(std::string(over) + name, std::ios::binary);
    if (in)
      source.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
  }
}
GLuint compile(GLenum type, const char *source) {
  GLuint id = glCreateShader(type);
  auto specialized = planet::worldShaderSource(source);
  shaderSourceHook(specialized);
  source = specialized.c_str();
  glShaderSource(id, 1, &source, nullptr);
  glCompileShader(id);
  auditShaderLog(id, false);
  GLint ok;
  glGetShaderiv(id, GL_COMPILE_STATUS, &ok);
  GLint length = 0;
  glGetShaderiv(id, GL_INFO_LOG_LENGTH, &length);
  if (!ok || length > 1) {
    char log[4096];
    glGetShaderInfoLog(id, sizeof(log), nullptr, log);
    if (!ok || std::getenv("OUTCROP_STRICT_SHADER_LOG"))
      throw std::runtime_error(log);
    std::clog << "Shader compiler: " << log << '\n';
  }
  return id;
}
struct Program {
  GLuint id;
  std::map<std::string, GLint> uniforms;
  Program(const char *vs, const char *fs) {
    auto v = compile(GL_VERTEX_SHADER, vs), f = compile(GL_FRAGMENT_SHADER, fs);
    id = glCreateProgram();
    glAttachShader(id, v);
    glAttachShader(id, f);
    glLinkProgram(id);
    auditShaderLog(id, true);
    glDeleteShader(v);
    glDeleteShader(f);
    GLint ok;
    glGetProgramiv(id, GL_LINK_STATUS, &ok);
    if (ok && std::getenv("OUTCROP_WEATHER_STATS")) {
      GLint length = 0;
      glGetProgramiv(id, GL_INFO_LOG_LENGTH, &length);
      if (length > 1) {
        std::vector<char> log(length);
        glGetProgramInfoLog(id, length, nullptr, log.data());
        std::cerr << "shader link log " << log.data() << '\n';
      }
    }
    if (!ok) {
      char log[4096];
      glGetProgramInfoLog(id, sizeof(log), nullptr, log);
      throw std::runtime_error(log);
    }
  }
  explicit Program(const char *cs) {
    auto c = compile(GL_COMPUTE_SHADER, cs);
    id = glCreateProgram();
    glAttachShader(id, c);
    glLinkProgram(id);
    auditShaderLog(id, true);
    glDeleteShader(c);
    GLint ok;
    glGetProgramiv(id, GL_LINK_STATUS, &ok);
    if (ok && std::getenv("OUTCROP_WEATHER_STATS")) {
      GLint length = 0;
      glGetProgramiv(id, GL_INFO_LOG_LENGTH, &length);
      if (length > 1) {
        std::vector<char> log(length);
        glGetProgramInfoLog(id, length, nullptr, log.data());
        std::cerr << "shader link log " << log.data() << '\n';
      }
    }
    if (!ok) {
      char log[4096];
      glGetProgramInfoLog(id, sizeof(log), nullptr, log);
      throw std::runtime_error(log);
    }
  }
  struct MeshStages {
    GLenum taskType = 0;
    GLenum meshType = 0;
    const char *ts = nullptr;
    const char *ms = nullptr;
    const char *fs = nullptr;
  };
  explicit Program(const MeshStages &stages) {
    GLuint t = stages.ts ? compile(stages.taskType, stages.ts) : 0;
    GLuint m = compile(stages.meshType, stages.ms);
    GLuint f = compile(GL_FRAGMENT_SHADER, stages.fs);
    id = glCreateProgram();
    if (t)
      glAttachShader(id, t);
    glAttachShader(id, m);
    glAttachShader(id, f);
    glLinkProgram(id);
    auditShaderLog(id, true);
    if (t)
      glDeleteShader(t);
    glDeleteShader(m);
    glDeleteShader(f);
    GLint ok = 0;
    glGetProgramiv(id, GL_LINK_STATUS, &ok);
    GLint length = 0;
    glGetProgramiv(id, GL_INFO_LOG_LENGTH, &length);
    if (ok && std::getenv("OUTCROP_WEATHER_STATS") && length > 1) {
      std::vector<char> log(static_cast<size_t>(length));
      glGetProgramInfoLog(id, length, nullptr, log.data());
      std::cerr << "shader link log " << log.data() << '\n';
    }
    if (!ok || (length > 1 && std::getenv("OUTCROP_STRICT_SHADER_LOG"))) {
      char log[4096]{};
      glGetProgramInfoLog(id, sizeof(log), nullptr, log);
      glDeleteProgram(id);
      id = 0;
      throw std::runtime_error(log);
    }
  }
  struct TessStages {
    const char *vs = nullptr;
    const char *tcs = nullptr;
    const char *tes = nullptr;
    const char *fs = nullptr;
  };
  explicit Program(const TessStages &stages) {
    GLuint shaders[4] = {compile(GL_VERTEX_SHADER, stages.vs),
                         compile(GL_TESS_CONTROL_SHADER, stages.tcs),
                         compile(GL_TESS_EVALUATION_SHADER, stages.tes),
                         compile(GL_FRAGMENT_SHADER, stages.fs)};
    id = glCreateProgram();
    for (GLuint s : shaders)
      glAttachShader(id, s);
    glLinkProgram(id);
    auditShaderLog(id, true);
    for (GLuint s : shaders)
      glDeleteShader(s);
    GLint ok = 0, length = 0;
    glGetProgramiv(id, GL_LINK_STATUS, &ok);
    glGetProgramiv(id, GL_INFO_LOG_LENGTH, &length);
    if (!ok || (length > 1 && std::getenv("OUTCROP_STRICT_SHADER_LOG"))) {
      char log[4096]{};
      glGetProgramInfoLog(id, sizeof(log), nullptr, log);
      glDeleteProgram(id);
      id = 0;
      throw std::runtime_error(log);
    }
  }
  ~Program() { glDeleteProgram(id); }
  Program(const Program &) = delete;
  Program &operator=(const Program &) = delete;
  void use() { glUseProgram(id); }
  GLint loc(const char *key) {
    auto it = uniforms.find(key);
    if (it != uniforms.end())
      return it->second;
    return uniforms[key] = glGetUniformLocation(id, key);
  }
  void set(const char *k, int v) { glUniform1i(loc(k), v); }
  void set(const char *k, float v) { glUniform1f(loc(k), v); }
  void set(const char *k, float a, float b) { glUniform2f(loc(k), a, b); }
  void set(const char *k, float a, float b, float c, float d) {
    glUniform4f(loc(k), a, b, c, d);
  }
  void set(const char *k, V3 v) { glUniform3f(loc(k), v.x, v.y, v.z); }
  void set(const char *k, const V3 *v, int n) {
    glUniform3fv(loc(k), n, &v[0].x);
  }
  void set(const char *k, const Matrix &m) {
    glUniformMatrix4fv(loc(k), 1, GL_FALSE, m.e.data());
  }
};
struct Pixels {
  int width, height;
  std::vector<unsigned char> rgb;
};
Pixels readPixels(const fs::path &path, bool alpha = false) {
  png_image image{};
  image.version = PNG_IMAGE_VERSION;
  if (!png_image_begin_read_from_file(&image, path.string().c_str()))
    throw std::runtime_error("Cannot read " + path.string() + ": " +
                             image.message);
  image.format = alpha ? PNG_FORMAT_RGBA : PNG_FORMAT_RGB;
  std::vector<unsigned char> pixels(PNG_IMAGE_SIZE(image));
  if (!png_image_finish_read(&image, nullptr, pixels.data(), 0, nullptr))
    throw std::runtime_error("PNG decode failed: " + path.string());
  const size_t stride = PNG_IMAGE_ROW_STRIDE(image);
  for (size_t y = 0; y < image.height / 2; y++)
    std::swap_ranges(pixels.begin() + y * stride,
                     pixels.begin() + (y + 1) * stride,
                     pixels.begin() + (image.height - y - 1) * stride);
  int width = int(image.width), height = int(image.height);
  png_image_free(&image);
  return {width, height, std::move(pixels)};
}

GLuint texture(const fs::path &path, bool alpha = false) {
  auto base = readPixels(path, alpha);
  GLuint id;
  glGenTextures(1, &id);
  glBindTexture(GL_TEXTURE_2D, id);
  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  glTexImage2D(GL_TEXTURE_2D, 0, alpha ? GL_RGBA8 : GL_RGB8, base.width, base.height, 0,
               alpha ? GL_RGBA : GL_RGB,
               GL_UNSIGNED_BYTE, base.rgb.data());
  glGenerateMipmap(GL_TEXTURE_2D);
  material_texture::filter(GL_TEXTURE_2D);
  return id;
}

// Leaf tissue shares a unit with the forest litter so both habitats fit the
// OpenGL 3.3 sampler budget. Older scene directories can supply litter alone.
GLuint habitatTexture(const fs::path &dir, bool foliage) {
  const bool hasLitter = fs::exists(dir / "duff.png");
  std::vector<Pixels> layers;
  layers.push_back(hasLitter ? readPixels(dir / "duff.png", true)
                             : Pixels{1, 1, {100, 83, 65, 255}});
  if (foliage && fs::exists(dir / "leaf_pigment.png") && fs::exists(dir / "leaf_surface.png")) {
    layers.push_back(readPixels(dir / "leaf_pigment.png", true));
    layers.push_back(readPixels(dir / "leaf_surface.png", true));
  }
  int w = layers.front().width, h = layers.front().height;
  for (const auto &layer : layers) {
    w = std::max(w, layer.width);
    h = std::max(h, layer.height);
  }
  GLuint id;
  glGenTextures(1, &id);
  glBindTexture(GL_TEXTURE_2D_ARRAY, id);
  glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, w, h, GLsizei(layers.size()), 0,
               GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
  for (size_t i = 0; i < layers.size(); ++i) {
    const Pixels &src = layers[i];
    std::vector<uint8_t> scaled;
    if (src.width != w || src.height != h) {
      scaled.resize(size_t(w) * h * 4);
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
          auto at = (size_t(y) * src.height / h * src.width + size_t(x) * src.width / w) * 4;
          std::copy_n(src.rgb.data() + at, 4, scaled.data() + (size_t(y) * w + x) * 4);
        }
    }
    glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, GLint(i), w, h, 1, GL_RGBA,
                    GL_UNSIGNED_BYTE, scaled.empty() ? src.rgb.data() : scaled.data());
  }
  glGenerateMipmap(GL_TEXTURE_2D_ARRAY);
  material_texture::filter(GL_TEXTURE_2D_ARRAY);
  return id;
}

// Packs Cliff Runner PBR textures into a 2- or 4-layer RGBA8 texture array:
//   Layer 0: Body Albedo RGB + Body AO A
//   Layer 1: Body NormalGL RGB + Body Roughness A
//   Layer 2: Wing Albedo RGB + Wing AO A          (if wing-*.png present)
//   Layer 3: Wing NormalGL RGB + Wing Roughness A (if wing-*.png present)
GLuint loadRunnerPack(const fs::path &dir, bool *hasWingTex = nullptr) {
  auto albPath = dir / "runner-albedo.png";
  auto nrmPath = dir / "runner-normal.png";
  auto ormPath = dir / "runner-orm.png";
  if (!fs::exists(albPath) || !fs::exists(nrmPath) || !fs::exists(ormPath)) {
    if (hasWingTex) *hasWingTex = false;
    return 0;
  }
  auto alb = readPixels(albPath), nrm = readPixels(nrmPath), orm = readPixels(ormPath);
  const int w = alb.width, h = alb.height;

  auto wAlbPath = dir / "wing-albedo.png";
  auto wNrmPath = dir / "wing-normal.png";
  auto wOrmPath = dir / "wing-orm.png";
  const bool haveWings = fs::exists(wAlbPath) && fs::exists(wNrmPath) && fs::exists(wOrmPath);
  if (hasWingTex) *hasWingTex = haveWings;
  const int layers = haveWings ? 4 : 2;

  std::vector<uint8_t> data(size_t(w) * h * 4);
  GLuint id = 0;
  glGenTextures(1, &id);
  glBindTexture(GL_TEXTURE_2D_ARRAY, id);
  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, w, h, layers, 0, GL_RGBA,
               GL_UNSIGNED_BYTE, nullptr);
  // Each pair is colour then normal. The colour layer carries one channel of
  // the ORM map in alpha and the normal layer carries roughness.
  auto uploadPair = [&](int baseLayer, const Pixels &pAlb, const Pixels &pNrm, const Pixels &pOrm,
                        int colourAlpha) {
    auto sample = [&](const Pixels &p, int x, int y) {
      return 3 * (size_t(y) * p.height / h * p.width + size_t(x) * p.width / w);
    };
    for (int sub = 0; sub < 2; ++sub) {
      const auto &rgb = sub ? pNrm : pAlb;
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
          auto at = 4 * (size_t(y) * w + x);
          auto src = sample(rgb, x, y);
          auto osrc = sample(pOrm, x, y);
          data[at + 0] = rgb.rgb[src + 0];
          data[at + 1] = rgb.rgb[src + 1];
          data[at + 2] = rgb.rgb[src + 2];
          data[at + 3] = pOrm.rgb[osrc + (sub ? 1 : colourAlpha)];
        }
      glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, baseLayer + sub, w, h, 1, GL_RGBA,
                      GL_UNSIGNED_BYTE, data.data());
    }
  };
  // The body keeps ambient occlusion beside its colour. A wing is too thin to
  // occlude much: it keeps how much light the skin stops, for back-lighting.
  uploadPair(0, alb, nrm, orm, 0);
  if (haveWings) {
    auto wAlb = readPixels(wAlbPath), wNrm = readPixels(wNrmPath), wOrm = readPixels(wOrmPath);
    uploadPair(2, wAlb, wNrm, wOrm, 2);
  }
  glGenerateMipmap(GL_TEXTURE_2D_ARRAY);
  material_texture::filter(GL_TEXTURE_2D_ARRAY);
  return id;
}

// One array sampler for the original bark leaves two units for native PBR
// packs, even on the GL 3.3 minimum of 16 fragment texture units.
GLuint trunkPack(const fs::path &dir) {
  auto map = [&](const char *name, std::vector<uint8_t> fallback) {
    return fs::exists(dir / name) ? readPixels(dir / name)
                                  : Pixels{1, 1, std::move(fallback)};
  };
  auto color = map("bark.png", {128, 100, 79}),
       normal = map("bark_normal.png", {128, 128, 255}),
       rough = map("bark_roughness.png", {224, 224, 224});
  int w = std::max({color.width, normal.width, rough.width});
  int h = std::max({color.height, normal.height, rough.height});
  std::vector<uint8_t> data(size_t(w) * h * 4);
  GLuint id;
  glGenTextures(1, &id);
  glBindTexture(GL_TEXTURE_2D_ARRAY, id);
  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, w, h, 2, 0, GL_RGBA,
               GL_UNSIGNED_BYTE, nullptr);
  for (int layer = 0; layer < 2; ++layer) {
    const auto &rgb = layer ? normal : color;
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        auto source = [&](const Pixels &p) {
          return 3 *
                 (size_t(y) * p.height / h * p.width + size_t(x) * p.width / w);
        };
        auto at = 4 * (size_t(y) * w + x);
        std::copy_n(rgb.rgb.data() + source(rgb), 3, data.data() + at);
        data[at + 3] = layer ? 255 : rough.rgb[source(rough)];
      }
    glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, layer, w, h, 1, GL_RGBA,
                    GL_UNSIGNED_BYTE, data.data());
  }
  glGenerateMipmap(GL_TEXTURE_2D_ARRAY);
  material_texture::filter(GL_TEXTURE_2D_ARRAY);
  return id;
}
void capturePng(const fs::path &dir, int frame, int w, int h) {
  std::vector<uint8_t> pixels(size_t(w) * h * 3);
  glPixelStorei(GL_PACK_ALIGNMENT, 1);
  glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());
  if (std::getenv("OUTCROP_STRICT_SHADER_LOG")) {
    GLenum error = glGetError();
    if (error != GL_NO_ERROR)
      throw std::runtime_error("Capture OpenGL error " + std::to_string(error));
  }
  std::ostringstream name;
  name << "frame_" << std::setfill('0') << std::setw(5) << frame << ".png";
  auto path = dir / name.str();
  png_image image{};
  image.version = PNG_IMAGE_VERSION;
  image.width = w;
  image.height = h;
  image.flags = PNG_IMAGE_FLAG_FAST;
  image.format = PNG_FORMAT_RGB;
  if (!png_image_write_to_file(&image, path.string().c_str(), 0, pixels.data(),
                               -w * 3, nullptr))
    throw std::runtime_error("Cannot write " + path.string() + ": " +
                             image.message);
}
struct Camera {
  V3 eye, at;
  float fov, roll = 0.f;
};
Camera take(const Options &o, float t, float orbit, float zoom) {
  float p = std::fmod(t, 6.f) / 6.f;
  Camera c;
  if (worldFor(o.shot) != World::Coast) {
    const float move = outcrop_terrain::smooth(std::min(p * 6.f / 5.8f, 1.f));
    c.eye = {2.90f, .45f, 17.f};
    c.at = {-3.79f, -.03f, -12.24f};
    c.fov = .74f;
    if (o.shot == "vault-slide") {
      c.eye.x += 2.f * move;
      c.at.x += 2.f * move;
    } else if (o.shot == "vault-crown") {
      const auto &host = root_vault::landmarks[7];
      float base = root_vault::height(host.x,host.z);
      c.eye = {host.x+22.f-12.f*move,base+host.h*(1.22f-.46f*move),host.z+27.f-16.f*move};
      c.at = {host.x,base+host.h*(.79f-.13f*move),host.z};
      c.fov = .83f;
    } else if (o.shot == "vault-current") {
      c.at = root_vault::creekContact;
      c.eye = c.at + V3{1.58f, 1.72f, 3.20f};
      c.fov = .91f;
    } else if (o.shot == "vault-gravel") {
      float z = 9.26f, x = root_vault::barEdge(z) + .01f;
      c.at = {x, root_vault::height(x, z) + .025f, z};
      c.eye = c.at + V3{.38f + .025f * move, .49f, -.22f};
      c.fov = .61f;
    } else if (o.shot == "vault-stones") {
      float z = 7.4f, x = root_vault::barEdge(z) + .70f;
      c.at = {x, root_vault::waterY + .16f, z};
      c.eye = c.at + V3{1.85f - .14f * move, 1.35f, -1.90f - .14f * move};
      c.fov = .61f;
    } else if (o.shot == "vault-bank") {
      float z = 10.4f - 6.4f * move;
      float shore = root_vault::streamCenter(z) - root_vault::streamWidth(z);
      c.eye = {shore + 2.77f, root_vault::waterY + 1.46f, z};
      c.at = {shore - 1.65f, c.eye.y - .29f, z - 2.15f};
      c.fov = 1.04f;
    } else if (o.shot == "vault-dive") {
      // Enter the open pool beside the shoal, turn toward the canopy below
      // its surface, then emerge while the current passes the camera.
      float descend = outcrop_terrain::smooth((p-.08f)/.31f);
      float ascend = outcrop_terrain::smooth((p-.70f)/.27f);
      float lookUp = outcrop_terrain::smooth((p-.33f)/.24f)*(1.f-ascend);
      float z = 11.1f - 5.2f*move;
      float lookDown = outcrop_terrain::smooth((p-.19f)/.13f)*
                       (1.f-outcrop_terrain::smooth((p-.36f)/.17f));
      float pitch = -.09f - .58f*lookDown + 1.20f*lookUp + .16f*ascend;
      c.eye = {root_vault::streamCenter(z)+.64f,
               root_vault::waterY+1.02f-1.72f*descend+1.80f*ascend,z};
      c.at = c.eye + V3{-.25f-1.1f*lookDown, 4.f*std::sin(pitch), -4.f*std::cos(pitch)};
      c.fov = 1.13f;
    } else if (o.shot == "vault-skim") {
      float z = 12.f - 27.f * move;
      // Start in the open run beside the overhanging leaves, then follow
      // the center of the narrows beneath the crossing.
      float poolOffset = .72f * outcrop_terrain::smooth((z - 6.f) / 6.f);
      c.eye = {root_vault::streamCenter(z) + poolOffset, outcrop_terrain::seaLevel + .94f, z};
      c.at = {root_vault::streamCenter(z - 7.f), c.eye.y + .70f, z - 9.f};
      c.fov = 1.04f;
    }
  } else if (o.shot == "close") {
    float a = .25f + .45f * std::sin(p * 6.2831853f - .7f);
    c.at = {-.08f, 1.55f, 0};
    c.eye = {3.25f * std::sin(a), 1.51f + .10f * std::sin(6.2831853f * p),
             3.25f * std::cos(a)};
    c.fov = .63f;
  } else if (o.shot == "approach") {
    float remaining = 1.f - p;
    c.eye = {.80f + 7.5f * remaining, 1.64f + 4.4f * remaining,
             2.45f + 30.f * remaining};
    c.at = {-.20f, 1.38f + 1.00f * remaining, 0};
    c.fov = .79f;
  } else if (o.shot == "meadow") {
    float a = 2.50f + .30f * std::sin(6.2831853f * p);
    c.at = {-5.2f, outcrop_terrain::height(-5.2f, 1.5f) + .48f, 1.5f};
    c.eye = c.at + V3{2.6f * std::sin(a), .89f, 2.6f * std::cos(a)};
    c.fov = .73f;
  } else if (o.shot == "vista") {
    // Track along the boundary so the roots move against the distant skyline.
    c.eye = {4.f - 3.4f * p, 4.2f + .35f * p, 28.f - 11.f * p};
    c.at = {-7.f - 1.6f * p, 9.4f, -61.f};
    c.fov = .91f;
  } else if (o.shot == "grove") {
    c.eye = {.8f + 2.5f * p, 2.25f + .1f * p, 16.f - 5.f * p};
    c.at = {13.f, 4.7f, -8.f};
    c.fov = .96f;
  } else if (o.shot == "understory") {
    c.eye = {5.5f + .85f*p, 1.55f + outcrop_terrain::height(5.5f,3.f), 3.5f - .60f*p};
    c.at = {13.2f, 1.65f + outcrop_terrain::height(13.2f,-1.8f), -1.8f};
    c.fov = .68f;
  } else if (o.shot == "waterline") {
    float dive = outcrop_terrain::smooth((p - .10f) / .65f);
    float lift = outcrop_terrain::smooth((p - .62f) / .37f);
    float shore = outcrop_terrain::nearShore(-27.f);
    c.eye = {-22.5f - 1.8f * p,
             outcrop_terrain::seaLevel + 1.55f - 5.65f * dive,
             shore - 9.f - 17.f * p};
    c.at = c.eye + V3{-3.f, -.85f - 1.6f * dive + 12.8f * lift, -10.f};
    c.fov = 1.10f;
  } else {
    // Locked shore view makes the flow of low cloud across the peaks readable.
    c.eye = {-26.f, 1.35f, outcrop_terrain::nearShore(-26.f) + 4.5f};
    c.at = {-98.f, 45.f, -236.f};
    c.fov = .98f;
  }
  V3 arm = c.eye - c.at;
  float a = std::cos(orbit), b = std::sin(orbit);
  c.eye =
      c.at + V3{a * arm.x + b * arm.z, arm.y, -b * arm.x + a * arm.z} * zoom;
  return c;
}
struct Display {
  SDL_Window *win = nullptr;
  SDL_GLContext gl = nullptr;
  ~Display() {
    if (gl)
      SDL_GL_DestroyContext(gl);
    if (win)
      SDL_DestroyWindow(win);
    SDL_Quit();
  }
  void open(const Options &o) {
    if (!SDL_Init(SDL_INIT_VIDEO))
      throw std::runtime_error(SDL_GetError());
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK,
                        SDL_GL_CONTEXT_PROFILE_CORE);
    SDL_GL_SetAttribute(SDL_GL_DEPTH_SIZE, 24);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS,
                        SDL_GL_CONTEXT_FORWARD_COMPATIBLE_FLAG);
    const bool headless = !o.capture.empty() || !o.profileGpu.empty() ||
                          (!o.playtestSession.empty() && o.framesExplicit);
    const auto flags =
        SDL_WINDOW_OPENGL |
        (headless ? SDL_WINDOW_HIDDEN : SDL_WINDOW_RESIZABLE);
    const std::array<std::pair<int, int>, 3> versions{{{4, 6}, {4, 5}, {3, 3}}};
    for (auto [major, minor] : versions) {
      SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, major);
      SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, minor);
      for (int samples : {4, 0}) {
        SDL_GL_SetAttribute(SDL_GL_MULTISAMPLEBUFFERS, samples ? 1 : 0);
        SDL_GL_SetAttribute(SDL_GL_MULTISAMPLESAMPLES, samples);
        win = SDL_CreateWindow("Outcrop", o.width, o.height, flags);
        if (win) {
          gl = SDL_GL_CreateContext(win);
          if (gl)
            break;
          SDL_DestroyWindow(win);
          win = nullptr;
        }
      }
      if (gl)
        break;
    }
    if (!gl)
      throw std::runtime_error("Cannot create OpenGL 3.3 context: " +
                               std::string(SDL_GetError()));
    glewExperimental = GL_TRUE;
    auto e = glewInit();
    if (e != GLEW_OK && !glCreateShader)
      throw std::runtime_error(
          reinterpret_cast<const char *>(glewGetErrorString(e)));
    while (glGetError() != GL_NO_ERROR) {
    }
    // Interactive play uses adaptive sync where the driver offers it: a frame
    // that just misses the refresh tears once instead of halving to 30 FPS.
    // Drivers without late swap tearing reject -1, and strict sync applies.
    if (headless)
      SDL_GL_SetSwapInterval(0);
    else if (!SDL_GL_SetSwapInterval(-1))
      SDL_GL_SetSwapInterval(1);
    std::cout << "GPU: " << glGetString(GL_RENDERER) << " / "
              << glGetString(GL_VERSION) << "\n";
  }
};
#include "world_view.hpp"
#include "planet_view.hpp"

struct MaterialResponse {
  V3 flex{0, .09f, .82f}, roughness{.81f, .61f, .356f};
  std::filesystem::path normal, roughnessMap;
  explicit MaterialResponse(const fs::path &dir) {
    normal = dir / "rock_normal.png";
    roughnessMap = dir / "rock_roughness.png";
    auto file = dir / "materials.json";
    if (!fs::exists(file))
      return;
    std::unique_ptr<json_object, decltype(&json_object_put)> doc(
        json_object_from_file(file.string().c_str()), json_object_put);
    if (!doc)
      throw std::runtime_error("Invalid material JSON: " + file.string());
    auto read = [&](const char *name, float &flexValue, float &roughValue) {
      json_object *mat = nullptr;
      if (!json_object_object_get_ex(doc.get(), name, &mat))
        throw std::runtime_error(std::string("Missing material: ") + name);
      auto scalar = [&](const char *key) {
        json_object *v = nullptr;
        if (!json_object_object_get_ex(mat, key, &v) ||
            !(json_object_is_type(v, json_type_double) ||
              json_object_is_type(v, json_type_int)))
          throw std::runtime_error(std::string("Missing material number: ") +
                                   key);
        float value = float(json_object_get_double(v));
        if (!std::isfinite(value) || value < 0)
          throw std::runtime_error(std::string("Invalid material value: ") +
                                   key);
        return value;
      };
      flexValue = scalar("tip_flex");
      roughValue = scalar("roughness");
      return mat;
    };
    auto *rock = read("rock", flex.x, roughness.x);
    read("stem", flex.y, roughness.y);
    read("blade", flex.z, roughness.z);
    json_object *name = nullptr;
    if (json_object_object_get_ex(rock, "normal_map", &name))
      normal = dir / json_object_get_string(name);
    if (json_object_object_get_ex(rock, "roughness_map", &name))
      roughnessMap = dir / json_object_get_string(name);
  }
};
struct Renderer {
  Program shade{sceneVert, sceneFrag}, depth{sceneVert, shadowFrag},
      sky{skyVert, skyFrag}, lens{skyVert, lensFrag}, bloomFilter{skyVert, bloomFrag};
  BloomTarget bloom;
  LensTarget target;
  enum class WaterPass { Main, Reflection, Transmission };
  WaterTarget reflection, transmission;
  struct Ranges {
    std::vector<GLint> first;
    std::vector<GLsizei> length;
    void include(GLint i, GLsizei n = 3) {
      if (!first.empty() && first.back() + length.back() == i)
        length.back() += n;
      else {
        first.push_back(i);
        length.push_back(n);
      }
    }
    void draw() const {
      glMultiDrawArrays(GL_TRIANGLES, first.data(), length.data(),
                        GLsizei(first.size()));
    }
  };
  struct CoastPatch {
    GLint first;
    GLsizei length;
    V3 low, high;
    bool water;
  };
  std::vector<CoastPatch> flightPatches;
  Ranges visiblePatches;
  tree_bundle::Bundle trees;
  GLuint treeIndices = 0;
  Ranges airGeometry, wetGeometry, shadowGeometry;
  // Conservative upper bound for the prebuilt underwater draw list. A
  // larger disturbance automatically falls back to clipping all solid mesh.
  static constexpr float creekCullHeight = root_vault::waterY + 1.5f;
  std::vector<std::array<V3, 3>> waterTriangles;
  int shadowSize = 2048;
  GLuint vao = 0, buffer = 0, shadowTex = 0, shadowFbo = 0, skyTex = 0,
         barkTex = 0, buttressBark = 0, woodOrLeafPack = 0, canopySky = 0,
         runnerVao = 0, runnerVbo = 0, runnerEbo = 0, runnerPack = 0,
         furStrandTex = 0, hairVao = 0, hairVbo = 0, hairCardTex = 0;
  std::unique_ptr<Program> furProg, hairProg;
  bool hasWingTex = false, hasSculptedWings = false;
  std::array<GLuint, 5> maps{};
  GLuint meadowTex = 0, habitatTex = 0;
  GLsizei count = 0;
  bool hasNormal, hasRough;
  MaterialResponse material;
  V3 sun = unit({-.33f, .26f, -.91f});
  Matrix light;
  World world;
  bool rockStudy;
  bool flightScene;
  cliff_flight::Runner runner;
  cliff_flight::ContactMesh flightSolids;
  GLsizei runnerCount = 0, runnerBodyCount = 0, hairCardCount = 0, seedCount = 0;
  fur_system::Config furConfig{};
  V3 prevRunnerVel{}, furInertia{};
  float prevFurTime = -1.f;
  bool mainRenderPass = false;
  std::unique_ptr<cliff_flight::SeedDown> seedDown;
  RockStudy stage;
  std::unique_ptr<root_vault::CreekSurface> creek;
  GLuint creekTexture = 0;
  double creekEpoch = 0;
  Camera lastCamera{};

  explicit Renderer(const Options &options)
      : material(options.scene.parent_path()), world(worldFor(options.shot)),
        rockStudy(options.shot == "rock-study"),
        flightScene(isFlight(options.shot)) {
    const auto &source = options.scene;
    auto mesh = loadObj(source);
    const bool vault = world != World::Coast;
    const bool scannedPlant = !vault && !rockStudy &&
        std::any_of(mesh.vertices.begin(), mesh.vertices.end(), [](const Vertex &v) {
          return int(v.kind) == 52;
        });
    bool wholeTrees = false;
    if (world == World::TreeStudy) {
      mesh.vertices.clear();
      trees.load(vault_trees::file(source.parent_path(), options.treeSeed), 1, 0);
      if (trees.sites.size() != 1)
        throw std::runtime_error("Missing inspection tree for seed " + std::to_string(options.treeSeed));
      wholeTrees = true;
      trees.sites.front().wholeTree = true;
      for (auto p : std::array<V3,6>{{{-90,0,-90},{-90,0,90},{90,0,90},
                                      {-90,0,-90},{90,0,90},{90,0,-90}}})
        mesh.vertices.push_back({p,{0,1,0},p.x*.3f,p.z*.3f,57});
      sun = vault_light::sunDirection();
    } else if (rockStudy) {
      stage.stage(mesh.vertices);
      sun = unit({-.58f, .85f, .42f});
    } else if (vault) {
      mesh.vertices.clear();
      trees.load(source.parent_path() / "tree-bases.bin", int(std::size(root_vault::landmarks)),
                 outcrop_forest::nearTrunkSides - (creek_buttress::last - creek_buttress::first));
      auto baseCount = trees.sites.size();
      for (auto [host, seed] : {std::pair{7,2107}, std::pair{3,4519}, std::pair{5,8873}})
        vault_trees::plant(trees, vault_trees::file(source.parent_path(), seed), host);
      wholeTrees = trees.sites.size() != baseCount;
      root_vault::generate(mesh.vertices, source.parent_path(), options.stoneSeed, trees.sectors);
      vault_cutbank::append(mesh.vertices, world == World::Vault, options.stoneSeed);
      if (world == World::Vault) {
        root_vault_bank::append(mesh.vertices, options.stoneSeed);
        vault_feeder::append(mesh.vertices,root_vault_bank::nectarAnchor());
      }
      creek = std::make_unique<root_vault::CreekSurface>(mesh.vertices);
      sun = vault_light::sunDirection();
    } else {
      auto reliefPath = source.parent_path() / "relief.pgm";
      if (fs::exists(reliefPath))
        massif::load(reliefPath);
      auto land = makeLandscape();
      mesh.vertices.insert(mesh.vertices.end(), land.begin(), land.end());
      appendForest(mesh.vertices);
      if (flightScene) {
        cliff_flight::appendCrossing(mesh.vertices);
        flightSolids.build(mesh.vertices);
      }
    }
    {
      auto staticCount = mesh.vertices.size();
      trees.appendLightingMesh(mesh.vertices);
      auto volume = vault ? vault_light::bake(mesh.vertices) : canopy_light::bake(mesh.vertices);
      mesh.vertices.resize(staticCount);
      glGenTextures(1, &canopySky);
      glActiveTexture(GL_TEXTURE12);
      glBindTexture(GL_TEXTURE_3D, canopySky);
      const int tiles = vault ? 2 : 1;
      glTexImage3D(GL_TEXTURE_3D, 0, GL_RGBA8, tiles * canopy_light::nx,
                   tiles * canopy_light::ny, tiles * canopy_light::nz, 0, GL_RGBA,
                   GL_UNSIGNED_BYTE, volume.rgba.data());
      glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
      glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
      for (auto axis : {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_TEXTURE_WRAP_R})
        glTexParameteri(GL_TEXTURE_3D, axis, GL_CLAMP_TO_EDGE);
      glActiveTexture(GL_TEXTURE0);
    }
    count = static_cast<GLsizei>(mesh.vertices.size());
    for (GLint i = 0; i < count; i += 3) {
      V3 a = mesh.vertices[i].pos, b = mesh.vertices[i + 1].pos,
         c = mesh.vertices[i + 2].pos;
      if (flightScene) {
        bool water = mesh.vertices[i].kind == 9.f;
        if (flightPatches.empty() || flightPatches.back().length >= 768 ||
            flightPatches.back().water != water)
          flightPatches.push_back({i, 0, a, a, water});
        auto &patch = flightPatches.back();
        patch.length += 3;
        for (V3 v : {a, b, c}) {
          patch.low = {std::min(v.x, patch.low.x), std::min(v.y, patch.low.y),
                       std::min(v.z, patch.low.z)};
          patch.high = {std::max(v.x, patch.high.x),
                        std::max(v.y, patch.high.y),
                        std::max(v.z, patch.high.z)};
        }
      }
      if (mesh.vertices[i].kind == 9.f) {
        if (!vault) waterTriangles.push_back({a, b, c});
        continue;
      }
      shadowGeometry.include(i);
      if (vault || std::max({a.y, b.y, c.y}) >= outcrop_terrain::seaLevel)
        airGeometry.include(i);
      if (std::min({a.y, b.y, c.y}) <= (vault ? creekCullHeight : outcrop_terrain::seaLevel))
        wetGeometry.include(i);
    }
    auto mossPath = source.parent_path() / trees.materials[2];
    auto mossNormalPath = source.parent_path() / trees.materials[3];
    bool hasVaultMoss = vault && fs::exists(mossPath) && fs::exists(mossNormalPath);
    if (hasVaultMoss) {
      mesh.albedo[1] = mossPath;
      mesh.albedo[2] = mossNormalPath;
    }
    for (int i = 0; i < 3; i++)
      maps[i] = texture(mesh.albedo[i], i == 1 && scannedPlant);
    auto dir = source.parent_path();
    barkTex = trunkPack(dir);
    auto crownScan = dir / "rosette.ktx";
    bool crownMaterial = wholeTrees && fs::exists(crownScan);
    const auto groundScan = dir / "creek_litter.ktx";
    bool groundMaterial = world == World::Vault && fs::exists(groundScan);
    if (world == World::Vault || world == World::TreeStudy) {
      buttressBark = material_texture::pack(dir / trees.materials[0]);
      woodOrLeafPack = material_texture::pack(dir / trees.materials[1],
          crownMaterial ? crownScan : fs::path{}, groundMaterial ? groundScan : fs::path{});
    } else if (scannedPlant) {
      woodOrLeafPack = material_texture::pack(dir / "rosette.ktx");
    }
    auto duffPath = source.parent_path() / "duff.png";
    habitatTex = habitatTexture(dir, !rockStudy);
    auto meadowPath = source.parent_path() / (vault ? "creek_surfaces.png" : "meadow.png");
    if (fs::exists(meadowPath))
      meadowTex = texture(meadowPath, vault);
    auto skyPath = source.parent_path() / "sky.png";
    if (fs::exists(skyPath)) {
      skyTex = texture(skyPath);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }
    hasNormal = fs::exists(material.normal);
    hasRough = !vault && fs::exists(material.roughnessMap);
    maps[3] = hasNormal ? texture(material.normal) : maps[0];
    maps[4] = hasRough ? texture(material.roughnessMap) : maps[0];
    if (creek) {
      using Grid = creek_bed::Bed;
      glGenTextures(1, &creekTexture);
      glBindTexture(GL_TEXTURE_2D, creekTexture);
      glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, Grid::nx, Grid::nz, 0,
                   GL_RGBA, GL_FLOAT, creek->pixels().data());
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &buffer);
    glBindBuffer(GL_ARRAY_BUFFER, buffer);
    if (!trees.sites.empty()) {
      mesh.vertices.insert(mesh.vertices.end(), trees.vertices.begin(), trees.vertices.end());
      std::vector<Vertex>().swap(trees.vertices);
      glGenBuffers(1, &treeIndices);
      glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, treeIndices);
      glBufferData(GL_ELEMENT_ARRAY_BUFFER, trees.indices.size() * sizeof(uint16_t),
                   trees.indices.data(), GL_STATIC_DRAW);
      std::vector<uint16_t>().swap(trees.indices);
    }
    if (flightScene) {
      seedDown = std::make_unique<cliff_flight::SeedDown>();
      auto seeds = seedDown->vertices(0);
      seedCount = GLsizei(seeds.size());
      mesh.vertices.insert(mesh.vertices.end(), seeds.begin(), seeds.end());
    }
    glBufferData(GL_ARRAY_BUFFER, mesh.vertices.size() * sizeof(Vertex),
                 mesh.vertices.data(), GL_STATIC_DRAW);
    std::array<size_t, 4> offsets{offsetof(Vertex, pos),
                                  offsetof(Vertex, normal), offsetof(Vertex, u),
                                  offsetof(Vertex, kind)};
    std::array<int, 4> sizes{3, 3, 2, 1};
    for (int i = 0; i < 4; i++) {
      glEnableVertexAttribArray(i);
      glVertexAttribPointer(i, sizes[i], GL_FLOAT, GL_FALSE, sizeof(Vertex),
                            reinterpret_cast<void *>(offsets[i]));
    }
    if (flightScene) {
      auto rmesh = cliff_flight::buildRunnerMesh(FLIGHT_BODY_PATH);
      runnerCount = GLsizei(rmesh.indices.size());
      runnerBodyCount = GLsizei(rmesh.bodyIndexCount);
      hairCardCount = GLsizei(rmesh.hairCards.size());
      hasSculptedWings = rmesh.hasSculptedWings;

      glGenVertexArrays(1, &runnerVao);
      glBindVertexArray(runnerVao);
      glGenBuffers(1, &runnerVbo);
      glBindBuffer(GL_ARRAY_BUFFER, runnerVbo);
      glBufferData(GL_ARRAY_BUFFER,
                   rmesh.verts.size() * sizeof(cliff_flight::RunnerVertex),
                   rmesh.verts.data(), GL_STATIC_DRAW);
      glGenBuffers(1, &runnerEbo);
      glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, runnerEbo);
      glBufferData(GL_ELEMENT_ARRAY_BUFFER,
                   rmesh.indices.size() * sizeof(uint32_t),
                   rmesh.indices.data(), GL_STATIC_DRAW);
      using RV = cliff_flight::RunnerVertex;
      glEnableVertexAttribArray(0);
      glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(RV),
                            reinterpret_cast<void *>(offsetof(RV, pos)));
      glEnableVertexAttribArray(1);
      glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(RV),
                            reinterpret_cast<void *>(offsetof(RV, normal)));
      glEnableVertexAttribArray(2);
      glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, sizeof(RV),
                            reinterpret_cast<void *>(offsetof(RV, u)));
      glEnableVertexAttribArray(3);
      glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, sizeof(RV),
                            reinterpret_cast<void *>(offsetof(RV, kind)));
      glEnableVertexAttribArray(4);
      glVertexAttribPointer(4, 2, GL_FLOAT, GL_FALSE, sizeof(RV),
                            reinterpret_cast<void *>(offsetof(RV, texU)));
      glEnableVertexAttribArray(5);
      glVertexAttribPointer(5, 4, GL_FLOAT, GL_FALSE, sizeof(RV),
                            reinterpret_cast<void *>(offsetof(RV, furLen)));
      glEnableVertexAttribArray(6);
      glVertexAttribPointer(6, 3, GL_FLOAT, GL_FALSE, sizeof(RV),
                            reinterpret_cast<void *>(offsetof(RV, smoothNormal)));

      if (!rmesh.hairCards.empty()) {
        glGenVertexArrays(1, &hairVao);
        glBindVertexArray(hairVao);
        glGenBuffers(1, &hairVbo);
        glBindBuffer(GL_ARRAY_BUFFER, hairVbo);
        glBufferData(GL_ARRAY_BUFFER,
                     rmesh.hairCards.size() * sizeof(fur_system::HairCardVertex),
                     rmesh.hairCards.data(), GL_STATIC_DRAW);
        using HV = fur_system::HairCardVertex;
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(HV),
                              reinterpret_cast<void *>(offsetof(HV, rootPos)));
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(HV),
                              reinterpret_cast<void *>(offsetof(HV, rootNormal)));
        glEnableVertexAttribArray(2);
        glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, sizeof(HV),
                              reinterpret_cast<void *>(offsetof(HV, rigU)));
        glEnableVertexAttribArray(3);
        glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, sizeof(HV),
                              reinterpret_cast<void *>(offsetof(HV, kind)));
        glEnableVertexAttribArray(4);
        glVertexAttribPointer(4, 2, GL_FLOAT, GL_FALSE, sizeof(HV),
                              reinterpret_cast<void *>(offsetof(HV, bodyU)));
        glEnableVertexAttribArray(5);
        glVertexAttribPointer(5, 4, GL_FLOAT, GL_FALSE, sizeof(HV),
                              reinterpret_cast<void *>(offsetof(HV, cardU)));
        glEnableVertexAttribArray(6);
        glVertexAttribPointer(6, 4, GL_FLOAT, GL_FALSE, sizeof(HV),
                              reinterpret_cast<void *>(offsetof(HV, groom)));
      }
      glBindVertexArray(vao);

      runnerPack = loadRunnerPack(fs::path(FLIGHT_BODY_PATH).parent_path(), &hasWingTex);
      furStrandTex = fur_system::createStrandTexture();
      hairCardTex = fur_system::createHairCardTexture();
      furConfig.shellCount = options.furShells;
      furConfig.style = static_cast<fur_system::Style>(options.furStyle);

      auto furVs = fur_system::dedicatedVert(runnerPose);
      auto furFs = fur_system::dedicatedFrag();
      furProg = std::make_unique<Program>(furVs.c_str(), furFs.c_str());
      furProg->use();
      glUniform1i(furProg->loc("shadowMap"), 5);
      glUniform1i(furProg->loc("runnerPack"), 10);
      glUniform1i(furProg->loc("uFurMap"), 1);

      auto hairVs = fur_system::hairCardVert(runnerPose);
      auto hairFs = fur_system::hairCardFrag();
      hairProg = std::make_unique<Program>(hairVs.c_str(), hairFs.c_str());
      hairProg->use();
      glUniform1i(hairProg->loc("shadowMap"), 5);
      glUniform1i(hairProg->loc("runnerPack"), 10);
      glUniform1i(hairProg->loc("uHairCardTex"), 1);
    }
    glGenTextures(1, &shadowTex);
    glBindTexture(GL_TEXTURE_2D, shadowTex);
    if (vault) shadowSize = 3072;
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, shadowSize, shadowSize, 0,
                 GL_DEPTH_COMPONENT, GL_UNSIGNED_INT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glGenFramebuffers(1, &shadowFbo);
    glBindFramebuffer(GL_FRAMEBUFFER, shadowFbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                           shadowTex, 0);
    glDrawBuffer(GL_NONE);
    glReadBuffer(GL_NONE);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
      throw std::runtime_error("Shadow framebuffer incomplete");
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    for (auto *program : {&depth, &shade}) {
      program->use();
      if (creek)
        glUniform4f(program->loc("uCreekGrid"), creek_bed::Bed::minX, creek_bed::Bed::minZ,
                    1.f / creek_bed::Bed::width, 1.f / creek_bed::Bed::length);
      glUniform1i(program->loc("rockRough"), 4);
    }
    int binding = 0;
    for (const char *name :
         {"rock", "stem", "blade", "rockNormal", "rockRough", "shadowMap"})
      glUniform1i(shade.loc(name), binding++);
    glUniform1i(shade.loc("uCanopyLight"), 12);
    glUniform1i(shade.loc("buttressBark"), 10);
    glUniform1i(shade.loc("runnerPack"), 10);
    glUniform1i(shade.loc("woodOrLeafPack"), 11);
    glUniform1i(shade.loc("habitatMaps"), 13);
    shade.set("uHasRunnerTex", 0.f);
    shade.set("uHasWingTex", 0.f);
    shade.set("uHasVaultMoss", float(hasVaultMoss));
    shade.set("uLitterLayer", groundMaterial && woodOrLeafPack ? (crownMaterial ? 6.f : 3.f) : -1.f);
    shade.set("uHasCrownScan", float(crownMaterial && woodOrLeafPack != 0));
    shade.set("uHasLeafScan", float(!vault && woodOrLeafPack != 0));
    shade.set("uFissured", float(buttressBark != 0));
    shade.set("uHasWood", float(vault && woodOrLeafPack != 0));
    shade.set("uHasBark", float(fs::exists(dir / "bark.png")));
    shade.set("uHasDuff", float(fs::exists(duffPath)));
    shade.set("uHasBarkNormal", float(fs::exists(dir / "bark_normal.png")));
    shade.set("uHasBarkRoughness",
              float(fs::exists(dir / "bark_roughness.png")));
  }
  ~Renderer() {
    glDeleteBuffers(1, &treeIndices);
    glDeleteBuffers(1, &buffer);
    glDeleteVertexArrays(1, &vao);
    if (runnerEbo) glDeleteBuffers(1, &runnerEbo);
    if (runnerVbo) glDeleteBuffers(1, &runnerVbo);
    if (runnerVao) glDeleteVertexArrays(1, &runnerVao);
    if (hairVbo) glDeleteBuffers(1, &hairVbo);
    if (hairVao) glDeleteVertexArrays(1, &hairVao);
    if (runnerPack) glDeleteTextures(1, &runnerPack);
    if (furStrandTex) glDeleteTextures(1, &furStrandTex);
    if (hairCardTex) glDeleteTextures(1, &hairCardTex);
    glDeleteFramebuffers(1, &shadowFbo);
    glDeleteTextures(1, &shadowTex);
    glDeleteTextures(1, &skyTex);
    glDeleteTextures(1, &barkTex);
    glDeleteTextures(1, &meadowTex);
    glDeleteTextures(3, maps.data());
    if (hasNormal) glDeleteTextures(1, &maps[3]);
    if (hasRough) glDeleteTextures(1, &maps[4]);
    glDeleteTextures(1, &creekTexture);
    glDeleteTextures(1, &habitatTex);
    glDeleteTextures(1, &canopySky);
    glDeleteTextures(1, &buttressBark);
    glDeleteTextures(1, &woodOrLeafPack);
  }
  void geometry(Program &prog, const Options &o, float time, const Matrix &vp,
                const Ranges *ranges = nullptr) {
    prog.set("uVP", vp);
    prog.set("uFeederPivot", vault_feeder::pivot(root_vault_bank::nectarAnchor()));
    prog.set("uLight", light);
    prog.set("uTime", time);
    prog.set("uWind", o.wind);
    prog.set("uFlex", o.flex);
    prog.set("uMaterialFlex", material.flex);
    if (flightScene) {
      // A moving player can put the entire forest behind the camera. Keep
      // wind deformation inside the bounds used for each of the four passes.
      float margin = .35f + .22f * o.wind * o.flex;
      V3 pad{margin, margin, margin};
      visiblePatches.first.clear();
      visiblePatches.length.clear();
      for (const auto &patch : flightPatches) {
        if ((ranges && patch.water) ||
            (ranges == &wetGeometry && patch.low.y > cliff_flight::sea) ||
            (ranges == &airGeometry && patch.high.y < cliff_flight::sea) ||
            !visibleBox(vp, patch.low - pad, patch.high + pad))
          continue;
        visiblePatches.include(patch.first, patch.length);
      }
      visiblePatches.draw();
    } else if (ranges)
      ranges->draw();
    else
      glDrawArrays(GL_TRIANGLES, 0, count);
    if (flightScene && ranges != &wetGeometry) {
      V3 limbEnd[4], limbNorm[4];
      for (int i = 0; i < 4; ++i) {
        limbEnd[i] = runner.limbs[i].localEnd;
        limbNorm[i] = runner.limbs[i].localNormal;
      }
      auto bindRig = [&](Program &p) {
        p.set("uRunnerPos", runner.pos);
        p.set("uRunnerFrameR", runner.frame.right);
        p.set("uRunnerFrameU", runner.frame.up);
        p.set("uRunnerFrameF", runner.frame.forward);
        p.set("uRunnerWing", V3{runner.phase, runner.effort, runner.spread});
        p.set("uRunnerMuscle", V3{runner.braking, runner.load, runner.wingTrim});
        p.set("uRunnerSpring", V3{cliff_flight::ease(runner.coil / runner.coilTime),
                                  runner.releaseTime, runner.lastCatch});
        p.set("uRunnerSpine", V3{runner.tailTurn, runner.climbPhase, runner.climbing});
        p.set("uRunnerCurve", runner.rig.spine);
        p.set("uRunnerHead", runner.rig.head);
        p.set("uRunnerEars", runner.rig.ears);
        p.set("uRunnerAero", runner.rig.wingAero);
        p.set("uRunnerLife", runner.rig.life);
        p.set("uRunnerTrim", runner.rig.trim);
        p.set("uRunnerTail", runner.rig.tail);
        auto posed = cliff_flight::runnerUniforms(runner);
        p.set("uRunnerTailYaw", posed.tailYaw[0], posed.tailYaw[1],
              posed.tailYaw[2], posed.tailYaw[3]);
        p.set("uRunnerTailPitch", posed.tailPitch[0], posed.tailPitch[1],
              posed.tailPitch[2], posed.tailPitch[3]);
        if (GLint loc = glGetUniformLocation(p.id, "uRunnerTailRoll"); loc >= 0)
          glUniform2f(loc, posed.tailRoll[0], posed.tailRoll[1]);
        p.set("uRunnerExpr", posed.expr[0], posed.expr[1], posed.expr[2],
              posed.expr[3]);
        p.set("uRunnerClimbTail", posed.climbTail[0], posed.climbTail[1],
              posed.climbTail[2], posed.climbTail[3]);
        p.set("uRunnerLoad", posed.load[0], posed.load[1], posed.load[2],
              posed.load[3]);
        p.set("uLimbEnd", limbEnd, 4);
        p.set("uLimbNorm", limbNorm, 4);
      };
      bindRig(prog);

      const bool isShadePass = (&prog == &shade);
      if (isShadePass && runnerPack) {
        glActiveTexture(GL_TEXTURE10);
        glBindTexture(GL_TEXTURE_2D_ARRAY, runnerPack);
        prog.set("uHasRunnerTex", 1.f);
        prog.set("uHasWingTex", float(hasWingTex));
      }
      glBindVertexArray(runnerVao);
      // 1. Opaque base body + PBR + sculpted 3D wings (wings hidden only in fur-showcase close-ups)
      GLsizei baseDraw = (o.shot == "fur-showcase" && runnerBodyCount > 0)
                             ? runnerBodyCount
                             : runnerCount;
      glDrawElements(GL_TRIANGLES, baseDraw, GL_UNSIGNED_INT, nullptr);

      // 2. Fast dedicated Velvet Short-Fur Shells + Multi-Segment Groomed Hair Ribbons (main view only)
      int activeShells = o.furShells;
      int activeStyle = o.furStyle;
      V3 windFlow = cliff_flight::windAt(runner.pos, time, o.wind) - runner.velocity;
      if (o.shot == "fur-showcase") {
        int idx = int(std::floor(time + 1e-4f)) % 6;
        int shCount = o.furShells;
        if (idx <= 1) {
          activeStyle = 0; activeShells = shCount;
          windFlow = V3{2.5f, 0.f, 1.2f};
        } else if (idx == 2) {
          activeStyle = 1; activeShells = shCount;
          windFlow = V3{1.8f, 0.f, 1.0f};
        } else if (idx == 3) {
          activeStyle = 1; activeShells = shCount;
          windFlow = V3{-15.0f, 1.2f, 4.5f}; // strong crosswind gust sweeping hair ribbons!
        } else if (idx == 4) {
          activeStyle = 1; activeShells = shCount;
          windFlow = V3{13.0f, 0.8f, 6.0f};  // strong backlit gust on ruff/mane!
        } else {
          activeStyle = 2; activeShells = shCount;
          windFlow = V3{-5.5f, 0.3f, 3.0f};  // hybrid coat + plush ruff/mane/plume
        }
      }
      if (isShadePass && mainRenderPass && runnerBodyCount > 0 && (activeShells > 0 || hairCardCount > 0)) {
        float camDist = cliff_flight::length(runner.pos - lastCamera.eye);
        int shells = (o.shot == "fur-showcase" || camDist < 3.5f) ? activeShells
                   : camDist < 9.0f  ? std::max(10, activeShells * 2 / 3)
                   : camDist < 20.0f ? 6
                   : 0;
        // 2a. Dedicated lightweight Velvet Short-Fur Shell pass (indexed instanced!)
        if (shells > 0 && furProg && furStrandTex) {
          furProg->use();
          furProg->set("uVP", vp);
          furProg->set("uLight", light);
          furProg->set("uTime", time);
          furProg->set("uEye", lastCamera.eye);
          furProg->set("uSun", sun);
          furProg->set("uHasRunnerTex", float(runnerPack != 0));
          furProg->set("uFurLayers", float(shells));
          furProg->set("uFurShortLen", furConfig.shortLength);
          furProg->set("uFurStyle", float(activeStyle));
          furProg->set("uFurWindWorld", windFlow);
          furProg->set("uFurInertiaWorld", furInertia);
          bindRig(*furProg);

          glActiveTexture(GL_TEXTURE1);
          glBindTexture(GL_TEXTURE_2D, furStrandTex);
          glEnable(GL_BLEND);
          glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE);
          glDepthMask(GL_FALSE);
          glEnable(GL_CULL_FACE);
          glCullFace(GL_BACK);
          glDrawElementsInstanced(GL_TRIANGLES, runnerBodyCount, GL_UNSIGNED_INT, nullptr, shells);
          glDisable(GL_CULL_FACE);
          glDepthMask(GL_TRUE);
          glDisable(GL_BLEND);
        }
        // 2b. Dedicated Multi-Segment Groomed Hair Ribbons / Cards (2-pass core + soft tips!)
        if (activeShells > 0 && hairCardCount > 0 && hairProg && hairVao && hairCardTex && camDist < 22.0f) {
          hairProg->use();
          hairProg->set("uVP", vp);
          hairProg->set("uLight", light);
          hairProg->set("uTime", time);
          hairProg->set("uEye", lastCamera.eye);
          hairProg->set("uSun", sun);
          hairProg->set("uHasRunnerTex", float(runnerPack != 0));
          hairProg->set("uFurStyle", float(activeStyle));
          hairProg->set("uFurWindWorld", windFlow);
          hairProg->set("uFurInertiaWorld", furInertia);
          bindRig(*hairProg);

          glBindVertexArray(hairVao);
          glActiveTexture(GL_TEXTURE1);
          glBindTexture(GL_TEXTURE_2D, hairCardTex);

          // Pure soft feathered alpha-blended silky hair ribbons (ZERO hard cutout paper scales!)
          hairProg->set("uHairPass", 2.f);
          glEnable(GL_BLEND);
          glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE);
          glDepthMask(GL_FALSE);
          glDrawArrays(GL_TRIANGLES, 0, hairCardCount);
          glDepthMask(GL_TRUE);
          glDisable(GL_BLEND);
        }
        // Restore main scene shader and unit 1 binding
        prog.use();
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, maps[1]);
      }
      if (isShadePass && runnerPack) {
        prog.set("uHasRunnerTex", 0.f);
        prog.set("uHasWingTex", 0.f);
        glActiveTexture(GL_TEXTURE10);
        glBindTexture(GL_TEXTURE_2D_ARRAY, buttressBark);
      }
      glBindVertexArray(vao);
      // 3. Airborne seed-down particles (live in main scene VBO after terrain)
      if (seedCount > 0)
        glDrawArrays(GL_TRIANGLES, count, seedCount);
    }
    for (const auto &site : trees.sites) {
      if ((ranges == &wetGeometry && site.low.y > (creek ? creekCullHeight : outcrop_terrain::seaLevel)) ||
          (ranges == &airGeometry && site.high.y < outcrop_terrain::seaLevel) || !site.visible(vp))
        continue;
      auto drawLevel = [&](int level) {
        const auto &draw = site.levels[level];
        glDrawElementsBaseVertex(GL_TRIANGLES, draw.count, GL_UNSIGNED_SHORT,
                                 reinterpret_cast<const void *>(draw.firstIndex * sizeof(uint16_t)),
                                 count + draw.firstVertex);
      };
      if (site.blendFine < 0) {
        drawLevel(site.level);
      } else {
        prog.set("uTreeCut",site.fineCoverage);
        drawLevel(site.blendFine);
        prog.set("uTreeCut",-site.fineCoverage);
        drawLevel(site.blendFine+1);
        prog.set("uTreeCut",0.f);
      }
    }
  }
  bool seesWater(const Matrix &vp) const {
    for (const auto &triangle : waterTriangles) {
      unsigned outside = 63;
      for (V3 p : triangle) {
        auto row = [&](int i) {
          return vp.e[i] * p.x + vp.e[i + 4] * p.y + vp.e[i + 8] * p.z +
                 vp.e[i + 12];
        };
        float x = row(0), y = row(1), z = row(2), w = row(3);
        outside &= (x < -w) | ((x > w) << 1) | ((y < -w) << 2) |
                   ((y > w) << 3) | ((z < -w) << 4) | ((z > w) << 5);
      }
      if (!outside)
        return true;
    }
    return false;
  }
  // Use the resolved depth from the displayed frame so a rock or root in
  // front of the water blocks the click. Window coordinates are normalized.
  void disturbVisibleWater(float u, float v) {
    if (!creek || !target.readFbo) return;
    int x = std::clamp(int(u * target.width), 0, target.width - 1);
    int y = std::clamp(int((1.f - v) * target.height), 0, target.height - 1);
    float depthValue = 1.f;
    glBindFramebuffer(GL_READ_FRAMEBUFFER, target.readFbo);
    glReadPixels(x, y, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &depthValue);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    if (depthValue >= 1.f) return;
    float aspect = float(target.width) / target.height;
    Matrix projection = perspective(lastCamera.fov, aspect);
    float distance = projection.e[14] / (2.f * depthValue - 1.f + projection.e[10]);
    V3 forward = unit(lastCamera.at - lastCamera.eye), right = unit(cross(forward, {0, 1, 0}));
    float ndcX = 2.f * (x + .5f) / target.width - 1.f;
    float ndcY = 2.f * (y + .5f) / target.height - 1.f;
    V3 ray = forward + right * (ndcX / projection.e[0]) +
             cross(right, forward) * (ndcY / projection.e[5]);
    V3 hit = lastCamera.eye + ray * distance;
    if (std::abs(hit.y - creek->stage(hit.x, hit.z)) < .035f)
      creek->disturb(hit.x, hit.z);
  }

  void updateCreek(const Options &o, float time) {
    if (!creek) return;
    if (time < creekEpoch) creekEpoch = 0;
    if (!creek->seek(time - creekEpoch, o.shot == "vault-current")) return;
    glActiveTexture(GL_TEXTURE4);
    glBindTexture(GL_TEXTURE_2D, creekTexture);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, creek_bed::Bed::nx, creek_bed::Bed::nz,
                    GL_RGBA, GL_FLOAT, creek->pixels().data());
    glActiveTexture(GL_TEXTURE0);
  }

  void draw(const Options &o, float time, int w, int h, float orbit,
            float zoom, gpu_prof::GpuProfiler *gpuProf = nullptr) {
    const bool landscapeShot = !rockStudy && o.shot != "close" && o.shot != "approach";
    V3 center = landscapeShot ? V3{10.f, 7.f, -19.f} : V3{0, 0, 0};
    float extent = landscapeShot ? 71.f : 7.f;
    if (world != World::Coast) {
      center = {0.f, 8.f, -14.f};
      extent = 43.f;
      if (world == World::TreeStudy) {
        center = {0, trees.sites[0].high.y*.48f, 0};
        extent = trees.sites[0].high.y*.85f;
      }
    } else if (o.shot == "meadow") {
      center = {-5.2f, 0.f, 1.5f};
      extent = 7.f;
    } else if (o.shot == "understory") {
      center = {12.f, 4.f, -2.f};
      extent = 19.f;
    }
    if (flightScene) {
      // Smooth CPU acceleration inertia lag for reactive fur/hair sway
      float frameDt = (prevFurTime >= 0.f && time > prevFurTime)
                          ? std::min(time - prevFurTime, 0.1f)
                          : (1.f / 60.f);
      prevFurTime = time;
      V3 accel = (runner.velocity - prevRunnerVel) * (1.f / std::max(frameDt, 1e-3f));
      prevRunnerVel = runner.velocity;
      float decay = std::exp(-frameDt * 9.0f);
      furInertia = furInertia * decay + (accel * -0.16f) * (1.f - decay);
      float inLen = cliff_flight::length(furInertia);
      if (inLen > 2.5f) furInertia = furInertia * (2.5f / inLen);

      if (o.shot == "runner-inspect" || o.shot == "fur-showcase") {
        // Place Cliff Runner in clear, unbroken golden daylight on the sunlit perch center.
        sun = unit({0.36f, 0.76f, -0.54f});
        V3 perchTop = cliff_flight::perch(0).center +
                      V3{0.25f, cliff_flight::RestRig::nominalHeight, -0.60f};
        runner.pos = perchTop;
        runner.frame = cliff_flight::BodyFrame::fromYawPitchBank(0.f, 0.f, 0.f);
        runner.velocity = {};
        runner.effort = 0.f;
        runner.braking = 0.f;
        runner.load = 1.f;
        runner.coil = 0.f;
        runner.rig = {};
        for (int i = 0; i < 4; ++i) {
          runner.limbs[i].localRoot = cliff_flight::RestRig::root[i];
          runner.limbs[i].localMid = cliff_flight::RestRig::mid[i];
          runner.limbs[i].localEnd = cliff_flight::RestRig::end[i];
          runner.limbs[i].localNormal = {0.f, 1.f, 0.f};
        }
        int viewIdx = int(std::floor(time * 1.0f + 1e-4f)) % 6;
        runner.spread = (o.shot == "runner-inspect" && viewIdx == 5) ? 1.0f : 0.0f;
        runner.phase = 0.25f;
        V3 tgt = perchTop + V3{0.f, 0.06f, 0.02f};
        if (o.shot == "fur-showcase") {
          static const std::array<V3, 6> furCam{{
              { 0.46f, 0.17f, -0.50f}, // 0: Short Fur — Front 3/4 close-up
              { 0.72f, 0.12f,  0.04f}, // 1: Short Fur — Right Side profile
              { 0.46f, 0.17f, -0.50f}, // 2: Long Flowing Hair — Calm Front 3/4
              { 0.50f, 0.18f, -0.52f}, // 3: Long Flowing Hair — 15 m/s Crosswind Gust
              {-0.38f, 0.18f, -0.44f}, // 4: Long Flowing Hair — Backlit Ruff Close-Up + Gust
              { 0.46f, 0.17f, -0.50f}, // 5: Hybrid Wildlife Coat — Front 3/4
          }};
          runner.eye = tgt + furCam[viewIdx];
          runner.look = tgt + (viewIdx == 4 ? V3{0.f, 0.05f, -0.08f} : V3{0.f, 0.01f, -0.02f});
        } else {
          static const std::array<V3, 6> offsets{{
              { 0.56f,  0.22f, -0.62f}, // 0: Front 3/4 hero
              { 0.00f,  0.14f, -0.78f}, // 1: Straight Front face/ears
              {-0.82f,  0.12f,  0.04f}, // 2: Left Side profile
              { 0.82f,  0.12f,  0.04f}, // 3: Right Side profile
              { 0.52f,  0.24f,  0.68f}, // 4: Rear 3/4
              { 0.72f,  0.52f, -1.15f}, // 5: Open-wing flight pose (front 3/4)
          }};
          runner.eye = tgt + offsets[viewIdx];
          runner.look = tgt + (viewIdx == 1 ? V3{0.f, 0.04f, -0.10f} : V3{});
        }
        runner.cameraRoll = 0.f;
        runner.lensSpeed = 0.f;
      }
      center = runner.pos;
      extent = (o.shot == "runner-inspect" || o.shot == "fur-showcase") ? 2.8f : 17.f;
      auto seeds = seedDown->vertices(time);
      glBindBuffer(GL_ARRAY_BUFFER, buffer);
      glBufferSubData(GL_ARRAY_BUFFER, count * sizeof(Vertex),
                      sizeof(seeds), seeds.data());
    }
    light = lightProjection(extent, extent * 4.5f) *
            basis(center + sun * (extent * 2.2f), center);
    target.resize(w, h, world != World::Coast);
    glBindVertexArray(vao);
    glBindFramebuffer(GL_FRAMEBUFFER, shadowFbo);
    glViewport(0, 0, shadowSize, shadowSize);
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
    glClear(GL_DEPTH_BUFFER_BIT);
    Camera camera;
    if (flightScene) {
      camera = {runner.eye, runner.look,
                .72f + .30f * cliff_flight::ease(runner.lensSpeed / 22.f),
                runner.cameraRoll};
    } else if (rockStudy) {
      camera.at = stage.center();
      camera.fov = .62f;
      camera.eye = camera.at + stage.cameraArm(orbit, zoom, float(w) / h, camera.fov);
    } else if (world == World::TreeStudy) {
      const auto &tree = trees.sites.front();
      float height = tree.high.y, phase = time * root_vault::tau / 8.f + orbit;
      camera.at = (tree.high + tree.low) * .5f;
      float range = height * 1.75f, elevation = .35f + .33f * std::sin(phase);
      camera.fov = .73f;
      if (o.shot == "tree-root") {
        camera.at = {0,height*.13f,0};
        range = height*.31f;
        elevation = .14f;
      } else if (o.shot == "tree-crown") {
        camera.at.y = height*.75f;
        range = height*.71f;
        elevation = .38f + .94f * std::sin(phase);
      } else if (o.shot == "tree-flight") {
        float approach = .5f + .5f * std::cos(phase);
        range = height*(.32f+4.7f*approach);
        camera.at.y = height*(.14f+.36f*approach);
        elevation = .18f+.21f*approach;
      }
      V3 back{std::sin(phase)*std::cos(elevation),std::sin(elevation),
              std::cos(phase)*std::cos(elevation)};
      camera.eye = camera.at + (o.shot == "tree-orbit"
          ? RockStudy::fit((tree.high-tree.low)*.5f,back,zoom,float(w)/h,camera.fov)
          : back*(range*zoom));
    } else {
      camera = take(o, time, orbit, zoom);
    }
    for (auto &site : trees.sites)
      site.select(camera.eye, h / (2.f * std::tan(.5f * camera.fov)), o.treeLod);
    {
      gpu_prof::GpuProfiler::Scope s(gpuProf, "shadow_maps");
      depth.use();
      geometry(depth, o, time, light, &shadowGeometry);
    }
    lastCamera = camera;
    if (creek || seesWater(perspective(camera.fov, float(w) / h) *
                  basis(camera.eye, camera.at))) {
      gpu_prof::GpuProfiler::Scope s(gpuProf, "ocean_water");
      reflection.resize(w, h, world != World::Coast);
      transmission.resize(w, h, world != World::Coast);
      renderCoast(o, time, camera, w, h, WaterPass::Transmission);
      renderCoast(o, time, camera, w, h, WaterPass::Reflection);
    }
    {
      gpu_prof::GpuProfiler::Scope s(gpuProf, flightScene ? "creatures_fur" : "terrain_heightfield");
      renderCoast(o, time, camera, w, h, WaterPass::Main);
    }
    {
      gpu_prof::GpuProfiler::Scope s(gpuProf, "post_bloom_tonemap");
      target.resolve();
      glDisable(GL_DEPTH_TEST);
      bool bloomEnabled = world == World::Vault && o.bloom;
      if (bloomEnabled) renderBloom(w, h);
      lens.use();
      glActiveTexture(GL_TEXTURE2);
      glBindTexture(GL_TEXTURE_2D, bloomEnabled ? bloom.levels[0].color : 0);
      glUniform1i(lens.loc("bloomMap"), 2);
      lens.set("uBloom", float(bloomEnabled));
      lens.set("uCreekGrade", float(world == World::Vault && o.grade));
      glActiveTexture(GL_TEXTURE0);
      glBindTexture(GL_TEXTURE_2D, target.color);
      glUniform1i(lens.loc("sceneColor"), 0);
      glActiveTexture(GL_TEXTURE1);
      glBindTexture(GL_TEXTURE_2D, target.depth);
      glUniform1i(lens.loc("sceneDepth"), 1);
      V3 arm = camera.at - camera.eye;
      lens.set("uVault", float(world != World::Coast));
      lens.set("uExposureEV", 0.f);
      lens.set("uContactTan", (world == World::Vault || world == World::VaultClay)
                                   ? std::tan(.5f * camera.fov) : 0.f);
      lens.set("uFlightLens", float(flightScene));
      // Hold the pollinator and near bank in focus with the wide creek lens.
      // Keep the near fern colony in focus as the understory camera passes the log.
      if (flightScene)
        lens.set("focus", cliff_flight::length(runner.pos - camera.eye));
      else if (o.shot == "understory")
        lens.set("focus", 3.5f * zoom);
      else
        lens.set("focus", (world == World::Coast || world == World::TreeStudy || o.shot == "vault-stones" || o.shot == "vault-gravel" || o.shot == "vault-current") ? std::sqrt(dot(arm, arm)) : 8.5f);
      glDrawArrays(GL_TRIANGLES, 0, 3);
    }
  }
  void renderBloom(int w, int h) {
    glActiveTexture(GL_TEXTURE0);
    bloom.resize(w, h);
    bloomFilter.use();
    glUniform1i(bloomFilter.loc("sourceColor"), 0);
    GLuint source = target.color;
    auto drawLevel = [&](int i, int pass) {
      bloom.bind(i);
      glBindTexture(GL_TEXTURE_2D, source);
      glUniform1i(bloomFilter.loc("passKind"), pass);
      glDrawArrays(GL_TRIANGLES, 0, 3);
      source = bloom.levels[i].color;
    };
    for (int i = 0; i < bloom.count; ++i)
      drawLevel(i, i == 0 ? 0 : 1);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    for (int i = bloom.count - 2; i >= 0; --i)
      drawLevel(i, 2);
    glDisable(GL_BLEND);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0, 0, w, h);
  }
  void renderCoast(const Options &o, float time, const Camera &c, int w, int h,
                   WaterPass pass) {
    bool mainView = pass == WaterPass::Main;
    bool mirrored = pass == WaterPass::Reflection;
    const WaterTarget &waterView = mirrored ? reflection : transmission;
    glBindFramebuffer(GL_FRAMEBUFFER,
                      mainView ? target.drawFbo : waterView.framebuffer);
    glViewport(0, 0, mainView ? w : waterView.width,
               mainView ? h : waterView.height);
    glClear(GL_DEPTH_BUFFER_BIT);
    glDisable(GL_DEPTH_TEST);
    sky.use();
    auto f = unit(c.at - c.eye), r = unit(cross(f, {0, 1, 0}));
    V3 up = cross(r, f), eye = c.eye;
    if (std::abs(c.roll) > 1e-5f) {
      float cr = std::cos(c.roll), sr = std::sin(c.roll);
      V3 nr = r * cr + up * sr;
      V3 nu = up * cr - r * sr;
      r = nr;
      up = nu;
    }
    Matrix view = basis(c.eye, c.at, c.roll);
    bool overWater = world != World::Coast
        ? std::abs(c.eye.x - root_vault::streamCenter(c.eye.z)) < root_vault::streamWidth(c.eye.z)
        : c.eye.z < outcrop_terrain::nearShore(c.eye.x) + 9.f &&
          c.eye.z > outcrop_terrain::farShore(c.eye.x) - 18.f;
    float localStage = creek ? creek->stage(c.eye.x, c.eye.z) : outcrop_terrain::seaLevel;
    float waterSide = c.eye.y < localStage && (creek || overWater) ? -1.f : 1.f;
    float plane = std::isfinite(localStage) ? localStage : outcrop_terrain::seaLevel;
    float passFov = c.fov;
    // An immersed eye sees the entire sky hemisphere inside Snell's window.
    // Capture upward from the eye so a refracted ray may leave the main view.
    constexpr float escapeTan = 4.f;
    if (creek && waterSide < 0 && pass == WaterPass::Transmission) {
      f = {0, 1, 0};
      up = cross(r, f);
      view = {{{r.x, up.x, -f.x, 0, r.y, up.y, -f.y, 0, r.z, up.z, -f.z, 0,
                -dot(r, eye), -dot(up, eye), dot(f, eye), 1}}};
      passFov = 2.f * std::atan(escapeTan);
    }
    if (mirrored) {
      Matrix mirror{{1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 2 * plane, 0, 1}};
      view = view * mirror;
      eye.y = 2 * plane - eye.y;
      f.y = -f.y;
      r.y = -r.y;
      up.y = -up.y;
    }
    float aspect = float(w) / h;
    sky.set("uTreeStudy", float(world == World::TreeStudy));
    sky.set("uVault", float(world != World::Coast));
    sky.set("uVaultClay", float(world == World::VaultClay));
    sky.set("uLight", light);
    glActiveTexture(GL_TEXTURE5);
    glBindTexture(GL_TEXTURE_2D, shadowTex);
    glUniform1i(sky.loc("shadowMap"), 5);
    glUniform1i(sky.loc("uCanopyLight"), 12);
    sky.set("uForward", f);
    sky.set("uRight", r);
    sky.set("uUp", up);
    sky.set("uAspect", aspect);
    sky.set("uTan", std::tan(passFov * .5f));
    sky.set("uSun", sun);
    sky.set("uEye", eye);
    sky.set("uTime", time);
    sky.set("uWind", o.wind);
    sky.set("uSunbreak", float(o.sunbreak));
    sky.set("uWaterSide", waterSide);
    sky.set("uCreekCameraStage", plane);
    sky.set("uWaterPass", float(pass));
    constexpr float skyRotation = .55f;
    glActiveTexture(GL_TEXTURE6);
    glBindTexture(GL_TEXTURE_2D, skyTex);
    glUniform1i(sky.loc("skyTexture"), 6);
    sky.set("uHasSky", float(skyTex != 0));
    sky.set("uSkyRotation", skyRotation);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glEnable(GL_DEPTH_TEST);
    shade.use();
    shade.set("uTreeStudy", float(world == World::TreeStudy));
    shade.set("uVault", float(world != World::Coast));
    shade.set("uVaultClay", float(world == World::VaultClay));
    shade.set("uEye", eye);
    shade.set("uSunbreak", float(o.sunbreak));
    shade.set("uWaterSide", waterSide);
    shade.set("uCreekCameraStage", plane);
    shade.set("uCreekEscapeTan", escapeTan);
    shade.set("uWaterPass", float(pass));
    shade.set("uForward", f);
    shade.set("uRight", r);
    shade.set("uUp", up);
    shade.set("uTan", std::tan(passFov * .5f));
    shade.set("uAspect", aspect);
    shade.set("uSun", sun);
    glUniform1i(shade.loc("skyTexture"), 6);
    shade.set("uHasSky", float(skyTex != 0));
    shade.set("uSkyRotation", skyRotation);
    shade.set("uRoughness", o.roughness);
    shade.set("uMaterialRoughness", material.roughness);
    shade.set("uHasNormal", float(hasNormal));
    shade.set("uHasRough", float(hasRough));
    glActiveTexture(GL_TEXTURE7);
    glBindTexture(GL_TEXTURE_2D_ARRAY, barkTex);
    glUniform1i(shade.loc("bark"), 7);
    glActiveTexture(GL_TEXTURE13);
    glBindTexture(GL_TEXTURE_2D_ARRAY, habitatTex);
    glActiveTexture(GL_TEXTURE10);
    glBindTexture(GL_TEXTURE_2D_ARRAY, buttressBark);
    glActiveTexture(GL_TEXTURE11);
    glBindTexture(GL_TEXTURE_2D_ARRAY, woodOrLeafPack);
    glActiveTexture(GL_TEXTURE9);
    glBindTexture(GL_TEXTURE_2D, meadowTex);
    glUniform1i(shade.loc("meadow"), 9);
    shade.set("uHasMeadow", float(meadowTex != 0));
    for (int i = 0; i < 6; i++) {
      glActiveTexture(GL_TEXTURE0 + i);
      glBindTexture(GL_TEXTURE_2D, i == 5 ? shadowTex : maps[i]);
    }
    if (creek) {
      glActiveTexture(GL_TEXTURE4);
      glBindTexture(GL_TEXTURE_2D, creekTexture);
    }
    glActiveTexture(GL_TEXTURE8);
    glBindTexture(GL_TEXTURE_2D, mainView ? reflection.color : 0);
    glUniform1i(shade.loc("waterReflection"), 8);
    glActiveTexture(GL_TEXTURE14);
    glBindTexture(GL_TEXTURE_2D, mainView ? transmission.color : 0);
    glUniform1i(shade.loc("waterTransmission"), 14);
    glActiveTexture(GL_TEXTURE15);
    glBindTexture(GL_TEXTURE_2D, mainView ? transmission.depth : 0);
    glUniform1i(shade.loc("waterTransmissionDepth"), 15);
    glUniform2f(shade.loc("uViewport"), float(w), float(h));
    float clipSide = mirrored ? waterSide : -waterSide;
    shade.set("uClipWaterSide", clipSide);
    if (!mainView)
      glEnable(GL_CLIP_DISTANCE0);
    mainRenderPass = mainView;
    const Ranges &submerged = creek && creek->highestSurface() > creekCullHeight
                                  ? shadowGeometry : wetGeometry;
    geometry(shade, o, time, perspective(passFov, aspect) * view,
             mainView ? nullptr : (clipSide > 0 ? &airGeometry : &submerged));
    mainRenderPass = false;
    glDisable(GL_CLIP_DISTANCE0);
  }
};
void retitle(SDL_Window *win, const Options &o) {
  if (isFlight(o.shot)) {
    SDL_SetWindowTitle(
        win, (o.shot == "flight-demo" || o.shot == "flight-walk-demo")
                 ? "Brackwater Reach | Demo | WASD or Space to take control | R replay"
                 : "Brackwater Reach | WASD run/turn · E hop · Space wings/beat · Shift flare · Ctrl stalk · LMB look · RMB steer · Q side · T shore · V demo · R reset");
    return;
  }
  std::ostringstream label;
  label << std::fixed << std::setprecision(1) << "Outcrop | " << o.shot
        << " | wind " << o.wind << " | tip flex " << o.flex << " | roughness "
        << o.roughness << (worldFor(o.shot) != World::Coast ? " | canopy daylight"
                              : o.sunbreak ? " | sunbreak" : " | overcast");
  if (worldFor(o.shot) == World::Vault)
    label << " | H bloom " << (o.bloom ? "on" : "off")
          << " | K grade " << (o.grade ? "on" : "off");
  SDL_SetWindowTitle(win, label.str().c_str());
}
// Integration tests include this translation unit with main renamed. Avoid
// compiling the entire interactive loop into each independent test binary.
#ifndef main
int run(Options o) {
  if (!o.exportWorldSeed.empty()) planet::seed_io::save(o.exportWorldSeed, o.manifest);
  if (!o.lockWorldSeed.empty()) {
    const std::string outpostRef = !o.outpostPath.empty()
                                       ? o.outpostPath.string()
                                       : o.lockedOutpostRef;
    const std::string mineRef = !o.stripMineManifest.empty()
                                    ? o.stripMineManifest.string()
                                    : o.lockedStripMineRef;
    planet::seed_io::saveLocked(o.lockWorldSeed, o.manifest, outpostRef, mineRef);
  }
  if (o.exportOnly) return 0;
  Display display;
  display.open(o);
  if (isPlanetShot(o.shot))
    return planet::explorePlanet(o, display);
  auto renderer = std::make_unique<Renderer>(o);
  cliff_flight::Controls controls;
  cliff_flight::DemoPilot pilot;
  int64_t flightTick = 0;
  bool restartFlight = o.shot == "flight-ground" || o.shot == "flight-walk-demo",
       pendingBeat = false, pendingHop = false,
       groundStart = o.shot == "flight-ground" || o.shot == "flight-walk-demo";
  cliff_flight::Contact lastContact = cliff_flight::Contact::Shelf;
  const bool profiling = !o.profileGpu.empty();
  const bool capturing = !o.capture.empty();
  const bool playtestActive = !o.playtestSession.empty();
  const bool headless = capturing || profiling || (playtestActive && o.framesExplicit);
  if (isFlight(o.shot) && !headless)
    controls.open();
  WindAudio sound;
  if (!headless)
    sound.open();
  retitle(display.win, o);
  if (capturing)
    fs::create_directories(o.capture);
  std::ofstream captureAudio;
  if (capturing && (renderer->creek || renderer->flightScene)) {
    captureAudio.exceptions(std::ios::badbit | std::ios::failbit);
    captureAudio.open(o.capture / (renderer->flightScene ? "flight-stereo.f32"
                                                         : "creek-stereo.f32"),
                      std::ios::binary);
  }
  float time = o.start, orbit = 0, zoom = 1, rightDragTravel = 0.f;
  bool paused = false, leftDrag = false, rightDrag = false;
  Uint64 last = SDL_GetTicksNS();
  GLuint timer = 0;
  std::vector<double> gpuMs, creekUpdateMs;
  if (capturing)
    glGenQueries(1, &timer);
  gpu_prof::GpuProfiler gpuProfiler;
  if (profiling) {
    gpuProfiler.setEnabled(true);
  } else if (playtestActive) {
    gpuProfiler.setNonBlocking(true);
    gpuProfiler.setRollingCapacity(64);
    gpuProfiler.setEnabled(true);
  } else {
    gpuProfiler.setEnabled(false);
  }
  playtest::TelemetrySession playtestTelemetry;
  playtest::VoiceRecorder playtestVoice;
  planet::photo::Overlay2DRenderer playtestOverlay;
  playtest::FrameMetrics lastPlaytestMetrics{};
  playtest::GameStateSnapshot lastPlaytestState{};
  if (playtestActive) {
    auto specs = playtest::collectSystemSpecs(display.win, o.width, o.height,
                                              o.playtestTester);
    std::string ptErr;
    if (!playtestTelemetry.open(o.playtestSession, specs, &ptErr))
      throw std::runtime_error(ptErr);
    playtestVoice.init(o.playtestSession);
  }
  struct LocalPlaytestScope {
    playtest::TelemetrySession &telemetry;
    playtest::VoiceRecorder &voice;
    playtest::FrameMetrics &metrics;
    playtest::GameStateSnapshot &state;
    ~LocalPlaytestScope() {
      if (voice.isRecording())
        voice.stopRecording(telemetry.elapsedSec(), metrics, state, &telemetry);
      if (telemetry.active())
        telemetry.finalize();
    }
  } playtestScope{playtestTelemetry, playtestVoice, lastPlaytestMetrics,
                  lastPlaytestState};
  auto captureRunState = [&]() -> playtest::GameStateSnapshot {
    playtest::GameStateSnapshot st;
    st.shot = o.shot;
    st.place = o.shot;
    st.mode = isFlight(o.shot) ? "Cliff Runner" : "Scene Viewer";
    st.radial = {0.0, 1.0, 0.0};
    st.altitudeM = double(renderer->lastCamera.eye.y);
    st.yaw = double(orbit);
    st.pitch = 0.0;
    st.speedMps = renderer->flightScene ? double(renderer->runner.speed) : 0.0;
    st.season = "unknown";
    st.weather = o.sunbreak ? "sunbreak" : "overcast";
    return st;
  };
  int lastW = o.width, lastH = o.height;
  for (int frame = 0;; frame++) {
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      if (isFlight(o.shot) && event.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN &&
          event.gbutton.button == SDL_GAMEPAD_BUTTON_SOUTH)
        pendingBeat = true;
      if (isFlight(o.shot) && event.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN &&
          event.gbutton.button == SDL_GAMEPAD_BUTTON_EAST)
        pendingHop = true;
      if (isFlight(o.shot) && event.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN &&
          event.gbutton.button == SDL_GAMEPAD_BUTTON_START) {
        restartFlight = true;
        pendingBeat = false;
        pendingHop = false;
        time = 0;
        paused = false;
        sound.restart();
      }
      if (isFlight(o.shot) && event.type == SDL_EVENT_GAMEPAD_ADDED)
        controls.open();
      if (event.type == SDL_EVENT_GAMEPAD_REMOVED)
        controls.disconnected(event.gdevice.which);
      if (event.type == SDL_EVENT_QUIT)
        return 0;
      if (playtestActive && event.type == SDL_EVENT_KEY_DOWN &&
          !event.key.repeat && event.key.key == SDLK_GRAVE) {
        lastPlaytestState = captureRunState();
        playtestVoice.toggle(playtestTelemetry.elapsedSec(),
                             lastPlaytestMetrics, lastPlaytestState,
                             &playtestTelemetry);
        continue;
      }
      if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN) {
        if (event.button.button == SDL_BUTTON_LEFT)
          leftDrag = true;
        if (event.button.button == SDL_BUTTON_RIGHT) {
          rightDrag = true;
          rightDragTravel = 0.f;
        }
      }
      if (event.type == SDL_EVENT_MOUSE_BUTTON_UP) {
        if (event.button.button == SDL_BUTTON_LEFT)
          leftDrag = false;
        if (event.button.button == SDL_BUTTON_RIGHT) {
          rightDrag = false;
          if (rightDragTravel < 4.f) {
            int width, height;
            if (SDL_GetWindowSize(display.win, &width, &height) && width > 0 &&
                height > 0)
              renderer->disturbVisibleWater(event.button.x / width,
                                            event.button.y / height);
          }
        }
      }
      if (event.type == SDL_EVENT_MOUSE_MOTION) {
        leftDrag = (event.motion.state & SDL_BUTTON_LMASK) != 0;
        rightDrag = (event.motion.state & SDL_BUTTON_RMASK) != 0;
        if (rightDrag)
          rightDragTravel +=
              std::abs(event.motion.xrel) + std::abs(event.motion.yrel);
        if (leftDrag || rightDrag) {
          orbit += event.motion.xrel * .008f;
          if (renderer->flightScene) {
            renderer->runner.orbitYaw -= event.motion.xrel * .007f;
            renderer->runner.orbitPitch = std::clamp(
                renderer->runner.orbitPitch + event.motion.yrel * .005f, -.65f,
                .85f);
          }
        }
      }
      if (event.type == SDL_EVENT_MOUSE_WHEEL) {
        float wheelDelta = event.wheel.direction == SDL_MOUSEWHEEL_FLIPPED
                               ? -event.wheel.y
                               : event.wheel.y;
        zoom = std::clamp(zoom * std::exp(-wheelDelta * .12f), .4f, 5.f);
        if (renderer->flightScene)
          renderer->runner.cameraZoom = std::clamp(
              renderer->runner.cameraZoom * std::exp(-wheelDelta * .10f),
              .65f, 2.6f);
      }
      if (event.type != SDL_EVENT_KEY_DOWN)
        continue;
      if (isFlight(o.shot)) {
        auto key = event.key.key;
        if (key == SDLK_SPACE || key == SDLK_E || key == SDLK_W || key == SDLK_A ||
            key == SDLK_S || key == SDLK_D || key == SDLK_UP ||
            key == SDLK_DOWN || key == SDLK_LEFT || key == SDLK_RIGHT ||
            key == SDLK_LSHIFT || key == SDLK_RSHIFT) {
          if (key == SDLK_SPACE && !event.key.repeat)
            pendingBeat = true;
          if (key == SDLK_E && !event.key.repeat)
            pendingHop = true;
          if (o.shot != "flight") {
            o.shot = "flight";
            retitle(display.win, o);
          }
          continue;
        }
        if (key == SDLK_Q && !event.key.repeat) {
          auto &s = renderer->runner;
          float curOrbit = std::remainder(s.orbitYaw, 2.f * cliff_flight::pi);
          if (std::abs(curOrbit) < .25f) {
            s.orbitYaw = 1.5708f;
            s.orbitPitch = -.06f;
            s.cameraZoom = 1.05f;
          } else {
            s.orbitYaw = 0.f;
            s.orbitPitch = 0.f;
            s.cameraZoom = 1.f;
          }
          continue;
        }
        if (key == SDLK_T && !event.key.repeat) {
          o.shot = "flight";
          groundStart = true;
          restartFlight = true;
          pendingBeat = false;
          pendingHop = false;
          time = 0;
          paused = false;
          sound.restart();
          retitle(display.win, o);
          continue;
        }
        if (key == SDLK_TAB && !event.key.repeat)
          paused = !paused;
      }
      switch (event.key.key) {
      case SDLK_F:
      case SDLK_V:
        if (!event.key.repeat) {
          o.shot = event.key.key == SDLK_V ? "flight-demo" : "flight";
          time = orbit = 0;
          zoom = 1;
          paused = false;
          restartFlight = true;
          groundStart = false;
          pendingBeat = false;
          pendingHop = false;
          sound.restart();
          controls.open();
        }
        break;
      case SDLK_ESCAPE:
        return 0;
      case SDLK_1:
      case SDLK_2:
      case SDLK_3:
      case SDLK_4:
      case SDLK_5:
      case SDLK_6:
      case SDLK_7:
      case SDLK_8:
      case SDLK_9:
      case SDLK_P:
      case SDLK_B:
      case SDLK_J:
      case SDLK_G:
      case SDLK_D:
      case SDLK_0: {
        constexpr const char *shots[] = {"close",    "approach", "vista",
                                         "inlet",    "grove",    "understory",
                                         "waterline", "vault", "vault-slide", "vault-skim", "vault-bank"};
        if (event.key.key == SDLK_J)
          o.shot = "vault-current";
        else if (event.key.key == SDLK_D)
          o.shot = "vault-dive";
        else if (event.key.key == SDLK_G)
          o.shot = o.shot == "vault-stones" ? "vault-gravel" : "vault-stones";
        else if (event.key.key == SDLK_P)
          o.shot = "meadow";
        else
          o.shot = shots[event.key.key == SDLK_B ? 10 : event.key.key == SDLK_0 ? 9 : event.key.key - SDLK_1];
        time = 0;
        orbit = 0;
        zoom = 1;
        sound.restart();
        break;
      }
      case SDLK_M:
        if (!event.key.repeat) {
          std::string asset;
          if (renderer->rockStudy) {
            auto blend = o.scene;
            blend.replace_extension(".blend");
            asset = (fs::exists(blend) ? blend : o.scene).string();
          }
          const char *room[] = {MODEL_ROOM_LAUNCHER, asset.empty() ? nullptr : asset.c_str(), nullptr};
          if (auto *process = SDL_CreateProcess(room, false))
            SDL_DestroyProcess(process);
          else
            SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, "Model Room",
                                     SDL_GetError(), display.win);
        }
        break;
      case SDLK_C:
        if (!event.key.repeat && worldFor(o.shot) != World::Coast) {
          o.shot = o.shot == "vault-clay" ? "vault" : "vault-clay";
          orbit = 0;
          zoom = 1;
        }
        break;
      case SDLK_SPACE:
        if (!event.key.repeat)
          paused = !paused;
        break;
      case SDLK_R:
        restartFlight = isFlight(o.shot);
        pendingBeat = false;
        pendingHop = false;
        renderer->creekEpoch = 0;
        time = 0;
        sound.restart();
        orbit = 0;
        zoom = 1;
        break;
      case SDLK_UP:
        o.wind = std::min(4.f, o.wind + .1f);
        break;
      case SDLK_H:
        if (!event.key.repeat && worldFor(o.shot) == World::Vault) o.bloom = !o.bloom;
        break;
      case SDLK_K:
        if (!event.key.repeat && worldFor(o.shot) == World::Vault) o.grade = !o.grade;
        break;
      case SDLK_L:
        if (!event.key.repeat)
          o.sunbreak = !o.sunbreak;
        break;
      case SDLK_U:
        if (!event.key.repeat && isFlight(o.shot))
          o.furStyle = (o.furStyle + 1) % 3;
        break;
      case SDLK_DOWN:
        o.wind = std::max(0.f, o.wind - .1f);
        break;
      case SDLK_RIGHT:
        o.flex = std::min(4.f, o.flex + .1f);
        break;
      case SDLK_LEFT:
        o.flex = std::max(0.f, o.flex - .1f);
        break;
      case SDLK_LEFTBRACKET:
        o.roughness = std::max(.1f, o.roughness - .1f);
        break;
      case SDLK_RIGHTBRACKET:
        o.roughness = std::min(2.5f, o.roughness + .1f);
        break;
      default:
        break;
      }
      retitle(display.win, o);
    }
    int w, h;
    if (!SDL_GetWindowSizeInPixels(display.win, &w, &h))
      throw std::runtime_error(SDL_GetError());
    if (headless && (w != o.width || h != o.height))
      throw std::runtime_error("Capture drawable differs from requested size");
    if (w < 1 || h < 1) {
      SDL_Delay(20);
      continue;
    }
    lastW = w;
    lastH = h;
    auto now = SDL_GetTicksNS();
    const double wallDt = std::max(0.0, double(now - last) * 1e-9);
    if (headless)
      time = o.start + float(frame) / o.fps;
    else if (!paused)
      time += std::min(.1f, float(wallDt));
    last = now;
    if (renderer->world != worldFor(o.shot) ||
        renderer->rockStudy != (o.shot == "rock-study") ||
        renderer->flightScene != isFlight(o.shot)) {
      renderer = std::make_unique<Renderer>(o);
      renderer->creekEpoch = time;
    }
    if (renderer->flightScene) {
      if (restartFlight) {
        renderer->runner = {};
        if (groundStart)
          renderer->runner.startOnGround();
        sound.prime(renderer->runner);
        pilot = {};
        flightTick = 0;
        restartFlight = false;
        *renderer->seedDown = cliff_flight::SeedDown{};
        lastContact = renderer->runner.contact;
      }
      auto input = o.capture.empty() ? controls.read() : cliff_flight::Input{};
      float lookYaw = 0.f, lookPitch = 0.f;
      if (o.capture.empty())
        controls.readLook(lookYaw, lookPitch);
      SDL_MouseButtonFlags mouseButtons =
          o.capture.empty() ? SDL_GetMouseState(nullptr, nullptr) : 0;
      leftDrag = (mouseButtons & SDL_BUTTON_LMASK) != 0;
      rightDrag = (mouseButtons & SDL_BUTTON_RMASK) != 0;
      renderer->runner.orbiting = leftDrag || rightDrag ||
                                  std::abs(lookYaw) > .01f ||
                                  std::abs(lookPitch) > .01f;
      if ((o.shot == "flight-demo" || o.shot == "flight-walk-demo") &&
          (pendingBeat || pendingHop || input.bank || input.pitch ||
           input.beat || input.flare || input.hop)) {
        o.shot = "flight";
        retitle(display.win, o);
      }
      auto walkDemoInput = [&](float t) {
        cliff_flight::Input cmd;
        if (t < 1.8f) {
          cmd.pitch = .42f; // deliberate quadruped walk
          cmd.bank = .18f;
        } else if (t < 3.4f) {
          cmd.pitch = .75f; // brisk trot curving left toward shore trees
          cmd.bank = -.35f;
        } else if (t < 5.0f) {
          cmd.pitch = 1.f; // full bounding gallop along shore
          cmd.bank = -.12f;
        } else if (t < 6.4f) {
          cmd.pitch = .30f; // running takeoff & climb
          cmd.beat = true;
        } else if (t < 8.4f) {
          cmd.pitch = -.45f; // gentle bank & swoop
          cmd.bank = -.55f;
        } else {
          cmd.flare = true;
        }
        return cmd;
      };
      // Frame-rate-independent integration, also used to seek captured takes.
      auto endTick = static_cast<int64_t>(std::llround(double(time) * 120.));
      while (flightTick < endTick) {
        float t = float(flightTick++) / 120.f;
        if (std::abs(lookYaw) > .01f || std::abs(lookPitch) > .01f) {
          renderer->runner.orbitYaw -= lookYaw * cliff_flight::dt;
          renderer->runner.orbitPitch = std::clamp(
              renderer->runner.orbitPitch + lookPitch * cliff_flight::dt,
              -.65f, .85f);
        }
        const bool interactiveFlight =
            o.capture.empty() && o.shot != "flight-demo" &&
            o.shot != "flight-walk-demo";
        auto command = o.shot == "flight-demo"
                           ? pilot.controls(renderer->runner, t)
                           : o.shot == "flight-walk-demo"
                                 ? walkDemoInput(t)
                                 : input;
        command.beat |= pendingBeat;
        command.hop |= pendingHop;
        pendingBeat = false;
        pendingHop = false;
        auto &s = renderer->runner;
        const bool onGround =
            s.contact == cliff_flight::Contact::Ground ||
            s.contact == cliff_flight::Contact::Shelf ||
            s.contact == cliff_flight::Contact::Water || s.hopping;
        const bool mouseSteer =
            interactiveFlight && rightDrag && onGround && !command.beat;
        const float prevYaw = s.yaw;
        if (mouseSteer) {
          command.cameraYaw =
              std::remainder(s.yaw - s.orbitYaw, 2.f * cliff_flight::pi);
          command.cameraRelative = true;
        } else {
          command.cameraRelative = false;
        }
        s.step(command, t, o.wind, &renderer->flightSolids);
        if (mouseSteer &&
            (s.contact == cliff_flight::Contact::Ground ||
             s.contact == cliff_flight::Contact::Shelf ||
             s.contact == cliff_flight::Contact::Water || s.hopping)) {
          float dYaw = std::remainder(s.yaw - prevYaw, 2.f * cliff_flight::pi);
          s.orbitYaw = std::remainder(s.orbitYaw + dYaw, 2.f * cliff_flight::pi);
        }
        renderer->seedDown->step(t, o.wind, s);
      }
    }
    if (renderer->flightScene && o.shot == "flight" &&
        renderer->runner.contact != lastContact) {
      lastContact = renderer->runner.contact;
      using Contact = cliff_flight::Contact;
      if (lastContact == Contact::Water)
        SDL_SetWindowTitle(
            display.win,
            "Brackwater Reach | Water · Space wings/launch · LMB look · RMB steer · R reset");
      else if (lastContact == Contact::Boundary)
        SDL_SetWindowTitle(display.win, "Brackwater Reach | Boundary | R to retry");
      else if (lastContact == Contact::Bark)
        SDL_SetWindowTitle(
            display.win,
            "Brackwater Reach | Bark grip · W/S climb · A/D wrap · E wall-leap · Space wings · LMB look · Q side");
      else if (lastContact == Contact::Air)
        SDL_SetWindowTitle(display.win,
                           "Brackwater Reach | Airborne · A/D bank · W/S pitch "
                           "· Space beat · Shift flare · LMB look");
      else if (lastContact == Contact::Ground)
        SDL_SetWindowTitle(
            display.win,
            "Brackwater Reach | Shore · WASD run/turn · E hop · Space wings · Ctrl stalk · LMB look · RMB steer · Q side");
      else
        retitle(display.win, o);
    }
    if (renderer->creek) {
      auto start = timer ? SDL_GetTicksNS() : 0;
      renderer->updateCreek(o, time);
      if (timer) creekUpdateMs.push_back(double(SDL_GetTicksNS() - start) * 1e-6);
    }
    if (timer) glBeginQuery(GL_TIME_ELAPSED, timer);
    const auto cpuFrameStart = std::chrono::steady_clock::now();
    gpuProfiler.beginFrame();
    renderer->draw(o, time, w, h, orbit, zoom,
                   (profiling || playtestActive) ? &gpuProfiler : nullptr);
    gpuProfiler.endFrame();
    const double frameCpuMs = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - cpuFrameStart)
                                  .count();
    if (timer) {
      glEndQuery(GL_TIME_ELAPSED);
      GLuint64 ns = 0;
      glGetQueryObjectui64v(timer, GL_QUERY_RESULT, &ns);
      gpuMs.push_back(double(ns) * 1e-6);
    }
    if (playtestActive) {
      auto shotDst = playtestVoice.consumePendingScreenshot();
      if (!shotDst.empty()) {
        std::string ssErr;
        if (!planet::photo::writeFramebufferPng(shotDst, w, h, &ssErr))
          std::cerr << "Playtest screenshot error: " << ssErr << '\n';
      }
      playtestVoice.pump(wallDt);
      const auto &vh = playtestVoice.hudState();
      if (vh.visible()) {
        planet::photo::Overlay2DRenderer::VoiceOverlayState vov;
        vov.recording = vh.recording;
        vov.elapsedSec = vh.elapsedSec;
        vov.toastText = vh.toastText;
        vov.toastIsWarning = vh.toastIsWarning;
        vov.toastRemainingSec = vh.toastRemainingSec;
        playtestOverlay.draw(w, h, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0,
                             &vov);
      }
      gpuProfiler.pollCompleted();
      playtest::FrameMetrics fm;
      fm.frameCpuMs = frameCpuMs;
      if (const auto *s = gpuProfiler.latestSample()) {
        fm.frameGpuMs = s->frameMs;
        std::unordered_map<std::string, double> agg;
        for (const auto &kv : s->passes)
          agg[kv.first] += std::max(0.0, kv.second);
        for (const auto &kv : agg)
          fm.passes.push_back(kv);
      }
      const double effMs = std::max(fm.frameCpuMs, fm.frameGpuMs);
      fm.fps = wallDt > 1e-4 ? (1.0 / wallDt)
                             : (effMs > 1e-4 ? 1000.0 / effMs : 0.0);
      lastPlaytestMetrics = fm;
      lastPlaytestState = captureRunState();
      playtestTelemetry.recordFrame(playtestTelemetry.elapsedSec(), fm,
                                    lastPlaytestState);
    }
    root_vault::CreekSound listener;
    if (renderer->creek) {
      const auto &camera = renderer->lastCamera;
      V3 right = unit(cross(camera.at - camera.eye, {0, 1, 0}));
      listener = renderer->creek->listen(camera.eye, right);
    }
    if (!headless)
      sound.update(time, o.wind, paused, renderer->creek ? &listener : nullptr,
                   renderer->flightScene ? &renderer->runner : nullptr);
    else if (captureAudio.is_open())
      sound.writeFrame(captureAudio, frame, o.fps, time, o.wind,
                       renderer->creek ? &listener : nullptr,
                       renderer->flightScene ? &renderer->runner : nullptr);
    if (capturing)
      capturePng(o.capture, frame, w, h);
    SDL_GL_SwapWindow(display.win);
    if (headless && frame + 1 >= o.frames)
      break;
  }
  if (playtestActive) {
    if (playtestVoice.isRecording())
      playtestVoice.stopRecording(playtestTelemetry.elapsedSec(),
                                  lastPlaytestMetrics, lastPlaytestState,
                                  &playtestTelemetry);
    gpuProfiler.finish();
    playtestTelemetry.finalize();
    if (auto glErr = glGetError(); glErr != GL_NO_ERROR)
      throw std::runtime_error("Playtest OpenGL error " + std::to_string(glErr));
  }
  if (captureAudio.is_open())
    captureAudio.close();
  if (profiling) {
    gpuProfiler.finish();
    auto report = gpuProfiler.buildReport(o.shot, lastW, lastH, o.frames);
    std::string err;
    if (!gpu_prof::GpuProfiler::writeJson(o.profileGpu, report, &err))
      throw std::runtime_error(err);
    gpu_prof::GpuProfiler::printSummary(std::cout, report, o.profileGpu);
    if (auto glErr = glGetError(); glErr != GL_NO_ERROR)
      throw std::runtime_error("GPU profile OpenGL error " + std::to_string(glErr));
  }
  if (timer) {
    glDeleteQueries(1, &timer);
    std::sort(gpuMs.begin(), gpuMs.end());
    auto percentile = [&](double p) {
      return gpuMs[size_t(std::ceil(gpuMs.size() * p)) - 1];
    };
    std::unique_ptr<json_object, decltype(&json_object_put)> timings(
        json_object_new_object(), json_object_put);
    json_object_object_add(
        timings.get(), "renderer",
        json_object_new_string(
            reinterpret_cast<const char *>(glGetString(GL_RENDERER))));
    json_object_object_add(timings.get(), "sample_count",
                           json_object_new_int(int(gpuMs.size())));
    if (!creekUpdateMs.empty()) {
      std::sort(creekUpdateMs.begin(), creekUpdateMs.end());
      json_object_object_add(timings.get(), "creek_update_cpu_median_ms",
          json_object_new_double(creekUpdateMs[(creekUpdateMs.size() - 1) / 2]));
    }
    json_object_object_add(timings.get(), "gpu_median_ms",
                           json_object_new_double(percentile(.5)));
    json_object_object_add(timings.get(), "gpu_p95_ms",
                           json_object_new_double(percentile(.95)));
    if (!renderer->trees.sites.empty()) {
      auto *counts = json_object_new_object();
      auto *blends = json_object_new_object();
      for (const auto &site : renderer->trees.sites) {
        if (site.wholeTree)
          json_object_object_add(blends, std::to_string(site.host).c_str(), json_object_new_int(site.blendFrames));
        auto *frames = json_object_new_array();
        for (int n : site.frames)
          json_object_array_add(frames, json_object_new_int(n));
        json_object_object_add(counts, std::to_string(site.host).c_str(), frames);
      }
      json_object_object_add(timings.get(), "tree_frames_close_flight_distant", counts);
      json_object_object_add(timings.get(), "whole_tree_blend_frames", blends);
    }
    if (json_object_to_file_ext((o.capture / "timings.json").string().c_str(),
                                timings.get(), JSON_C_TO_STRING_PRETTY) != 0)
      throw std::runtime_error("Cannot write timings.json");
  }
  if (capturing)
    std::cout << "Captured " << o.frames << " frames in " << o.capture.string()
              << "\n";
  return 0;
}
int main(int argc, char **argv) {
  // Packaged builds load some data by relative path ("assets/..."), so run
  // from the bundle root no matter where the executable was launched from.
  if (const auto &root = asset_paths::packagedRoot(); !root.empty()) {
    std::error_code ec;
    std::filesystem::current_path(root, ec);
  }
  try {
    return run(parse(argc, argv));
  } catch (const std::exception &e) {
    std::cerr << "outcrop: " << e.what() << "\n";
    return 1;
  }
}
#endif
