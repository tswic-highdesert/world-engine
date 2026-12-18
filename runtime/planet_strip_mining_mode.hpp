#pragma once
#include "mining_operations.hpp"
#include "strip_mine_renderer.hpp"
#include "tailings_water_solver.hpp"
#include <cstdio>
#include <iostream>

namespace planet {

class PlanetStripMiningMode {
  PlanetScene &scene;
  WorldSeed worldSeed;
  strip_mining::OreField ore;
  strip_mining::StripMineSite site;
  strip_mining::SurveyReadout survey;
  strip_mining::StripMineRenderer renderer;
  strip_mining::TailingsWaterSolver tailingsWater;
  int camera = 1; // 0=orbit,1=rim,2=bench,3=flooded,4=tailings,5=breach,6=flood,7=weathering,8=free
  bool showHud = true;
  double epoch = 0.0;
  double simTime = 0.0;
  bool offlineMode = false;
  bool breachTriggered = false;

  static double chooseLitSolarTime(Axis centerDir, double baseTime) {
    // Pick a crisp raking afternoon sun (~42-46 deg above horizon) so light
    // reaches right down to the active bottom bench while every bench riser
    // and dam embankment casts sharp architectural shadows.
    V3 up = normalized(centerDir).render();
    double bestT = baseTime;
    double bestErr = 1e9;
    const double day = std::max(3600.0, double(world.seed.rotationPeriodSec));
    for (int i = 0; i < 180; ++i) {
      double t = baseTime + (double(i) / 180.0) * day;
      V3 s = sunDirection(t);
      double elev = double(dot(up, s));
      if (elev < 0.56 || elev > 0.78)
        continue;
      double err = std::abs(elev - 0.68);
      if (err < bestErr) {
        bestErr = err;
        bestT = t;
      }
    }
    return bestT;
  }

  void syncSceneWaterAndSurvey() {
    auto provFn = [this](Axis d) { return scene.globe.province(d.render()); };
    auto baseFn = [this](Axis d) { return scene.voxels.base(d); };
    survey = strip_mining::surveyDeposit(ore, site.centerDir, site.pitRadiusM,
                                         site.plannedDepthM(), baseFn, provFn,
                                         site.waterTableAltitudeM, &site);
    // Keep voxel shader damp waterline locked to the pit's actual water stage
    // (dry well below pit floor when pumping, exact lake surface when flooded).
    if (site.isFlooded()) {
      scene.voxelWaterTableOverride = float(site.waterLevelAltitudeM);
    } else {
      scene.voxelWaterTableOverride = float(site.pitFloorAltitudeM() - 12.0);
    }
    scene.voxelWeatheringOverride = std::array<float, 4>{
        float(site.weatheringAge), float(site.benchDustAccum),
        float(site.runoffStreakIntensity), float(site.perimeterRegrowth)};
  }

  void rebuildPitVoxels(bool reseedTailings = true) {
    // If the site is already breached when rebuilding, first build the intact
    // dam, seed the full tailings impoundment into WaterGrid, and then carve
    // the V-notch + refreshBed so the real dam-break physics runs cleanly.
    const bool wasBreached =
        site.tailings.enabled &&
        site.tailings.breachState == strip_mining::DamBreachState::Breached;
    auto savedState = site.tailings.breachState;
    double savedIntegrity = site.tailings.damIntegrity;
    double savedProgress = site.tailings.breachProgress;

    if (wasBreached && reseedTailings) {
      site.tailings.breachState = strip_mining::DamBreachState::Intact;
      site.tailings.damIntegrity = 1.0;
      site.tailings.breachProgress = 0.0;
    }

    scene.voxels.clear();
    auto provFn = [this](Axis d) { return scene.globe.province(d.render()); };
    strip_mining::StripMinePlanner::applyToVoxels(scene.voxels, site, ore, provFn);
    if (reseedTailings && site.tailings.enabled) {
      tailingsWater.seed(site, scene.voxels, &scene.globe);
    }

    if (wasBreached && reseedTailings) {
      site.tailings.breachState = savedState;
      site.tailings.damIntegrity = savedIntegrity;
      site.tailings.breachProgress = savedProgress;
      strip_mining::StripMinePlanner::carveDamBreachNotch(scene.voxels, site);
      tailingsWater.refreshDamBreachBed(site, scene.voxels, &scene.globe);
      breachTriggered = true;
    }

    syncSceneWaterAndSurvey();
    scene.resetTemporal();
  }

public:
  PlanetStripMiningMode(PlanetScene &worldScene, const WorldSeed &seed,
                        bool capture, bool startFlooded, bool startDamBreach,
                        double initialWeathering, bool hasExternalOutpost,
                        const std::filesystem::path &manifestPath,
                        double startOffset)
      : scene(worldScene), worldSeed(seed), ore(seed.masterSeed),
        showHud(!capture), offlineMode(capture) {
    if (!manifestPath.empty() && std::filesystem::exists(manifestPath)) {
      auto manifest = strip_mining::loadManifest(manifestPath);
      if (!manifest.sites.empty())
        site = manifest.sites.front();
      else
        site = strip_mining::StripMinePlanner::chooseStage2DemoSite(
            scene.globe.field(), seed.masterSeed, startFlooded);
    } else {
      site = strip_mining::StripMinePlanner::chooseStage2DemoSite(
          scene.globe.field(), seed.masterSeed, startFlooded);
    }
    if (startFlooded)
      strip_mining::StripMinePlanner::floodToEquilibrium(site);
    if (initialWeathering >= 0.0)
      strip_mining::StripMinePlanner::setWeatheringAge(site, initialWeathering);

    // Host linked Outpost processing pad & architectural structures unless an
    // external --outpost-manifest was already loaded into PlanetScene.
    if (site.outpost.hosted && !hasExternalOutpost) {
      auto hostedManifest =
          strip_mining::StripMinePlanner::buildHostedOutpostManifest(
              site, worldSeed,
              manifestPath.empty() ? "strip-mine-state.json"
                                   : manifestPath.filename().string());
      scene.initOutpostEditor(hostedManifest);
    }

    epoch = chooseLitSolarTime(site.centerDir, startOffset);

    // Ensure dam starts intact for clean WaterGrid seeding before any breach.
    const bool wantBreach =
        startDamBreach ||
        (site.tailings.enabled &&
         site.tailings.breachState == strip_mining::DamBreachState::Breached);
    if (wantBreach && site.tailings.enabled) {
      site.tailings.breachState = strip_mining::DamBreachState::Intact;
      site.tailings.damIntegrity = 1.0;
      site.tailings.breachProgress = 0.0;
    }

    rebuildPitVoxels(true);
    if (wantBreach && site.tailings.enabled)
      executeDamBreach(900); // 15 s real GPU shallow-water dam-break surge

    attachCallbacks();
  }

  ~PlanetStripMiningMode() {
    detachCallbacks();
  }

  void attachCallbacks() {
    scene.shadows.farHandoff(true);
    syncSceneWaterAndSurvey();
    scene.onDrawShadowCasters = [this](const Matrix &lightVP,
                                       const Axis &cascadeOrigin) {
      renderer.drawShadowCasters(lightVP, cascadeOrigin, site, scene.voxels,
                                 simTime);
    };
    scene.onDrawOpaqueLit = [this](const RenderFrame &f,
                                   const SurfaceLighting &light) {
      renderer.drawOpaque(f, light, site, scene.voxels, simTime);
    };
    scene.onDrawWater = [this](const RenderFrame &f,
                               const SurfaceLighting &light,
                               GLuint opaqueDepth, GLuint opaqueColor) {
      renderer.drawWater(f, light, opaqueDepth, opaqueColor, site, simTime,
                         site.tailings.enabled ? &tailingsWater : nullptr);
    };
    scene.onDrawHud = [this](int w, int h) {
      if (showHud) {
        double camAgl = std::max(
            0.0, scene.camera.altitude -
                     scene.voxels.base(scene.camera.radial));
        renderer.drawHud(w, h, survey, site, camAgl);
      }
    };
  }

  void detachCallbacks() {
    scene.onDrawShadowCasters = {};
    scene.onDrawOpaqueLit = {};
    scene.onDrawWater = {};
    scene.onDrawHud = {};
    scene.voxelWaterTableOverride.reset();
    scene.voxelWeatheringOverride.reset();
    scene.shadows.farHandoff(false);
  }

  void setHudVisible(bool visible) { showHud = visible; }
  bool hudVisible() const { return showHud; }

  modes::ModeHudInputs hudInputs() const {
    modes::ModeHudInputs hi;
    hi.mode = modes::GameplayMode::StripMineSurvey;
    hi.pumpOn = site.pumpEnabled;
    hi.benches = site.excavatedBenches;
    hi.plannedBenches = site.plannedBenches;
    hi.pitWaterDepthM = site.waterDepthM();
    return hi;
  }

  const strip_mining::StripMineSite &activeSite() const { return site; }
  const strip_mining::SurveyReadout &activeSurvey() const { return survey; }
  const strip_mining::TailingsWaterSolver &tailingsSolver() const {
    return tailingsWater;
  }
  double clock() const { return epoch + simTime; }

  void executeDamBreach(int initialSurgeTicks = 0) {
    if (!site.tailings.enabled)
      return;
    if (!breachTriggered) {
      strip_mining::StripMinePlanner::triggerDamBreach(site, &scene.voxels);
      tailingsWater.refreshDamBreachBed(site, scene.voxels, &scene.globe);
      breachTriggered = true;
    }
    if (initialSurgeTicks > 0) {
      tailingsWater.advance(initialSurgeTicks, 12);
      double dtSec = double(initialSurgeTicks) * double(WaterGrid::tick);
      strip_mining::StripMinePlanner::stepTailingsDam(site, dtSec);
      simTime += dtSec;
    }
    syncSceneWaterAndSurvey();
    scene.resetTemporal();
  }

  void cycleDamState() {
    if (!site.tailings.enabled)
      return;
    if (site.tailings.breachState == strip_mining::DamBreachState::Intact) {
      strip_mining::StripMinePlanner::triggerDamSeepage(site);
      syncSceneWaterAndSurvey();
    } else if (site.tailings.breachState ==
               strip_mining::DamBreachState::Seeping) {
      executeDamBreach(60);
    } else {
      // Reset back to intact dam for replayability.
      site.tailings.breachState = strip_mining::DamBreachState::Intact;
      site.tailings.damIntegrity = 1.0;
      site.tailings.breachProgress = 0.0;
      site.tailings.floodElapsedSec = 0.0;
      site.tailings.volumeM3 = site.tailings.initialVolumeM3;
      site.tailings.releasedVolumeM3 = 0.0;
      site.tailings.waterLevelAltM = site.tailings.damCrestAltM - 1.5;
      breachTriggered = false;
      rebuildPitVoxels(true);
    }
  }

  void cycleWeathering() {
    double next = site.weatheringAge < 0.25   ? 0.48
                  : site.weatheringAge < 0.75 ? 0.92
                                              : 0.0;
    strip_mining::StripMinePlanner::setWeatheringAge(site, next);
    syncSceneWaterAndSurvey();
    scene.resetTemporal();
  }

  void poseForShot(const std::string &shot) {
    if (shot == "strip-mine-orbit")
      camera = 0;
    else if (shot == "strip-mine-rim")
      camera = 1;
    else if (shot == "strip-mine-bench")
      camera = 2;
    else if (shot == "strip-mine-flooded") {
      camera = 3;
      strip_mining::StripMinePlanner::floodToEquilibrium(site);
      syncSceneWaterAndSurvey();
    } else if (shot == "strip-mine-tailings") {
      camera = 4;
    } else if (shot == "strip-mine-breach") {
      camera = 5;
      if (!breachTriggered)
        executeDamBreach(840); // 14 s: roaring surge right through V-notch!
    } else if (shot == "strip-mine-flood") {
      camera = 6;
      if (!breachTriggered)
        executeDamBreach(2160); // 36 s: deep valley inundation & wet silt swath!
      else if (site.tailings.floodElapsedSec < 30.0)
        executeDamBreach(1320);
    } else if (shot == "strip-mine-raw") {
      camera = 7;
      strip_mining::StripMinePlanner::setWeatheringAge(site, 0.0);
      syncSceneWaterAndSurvey();
    } else if (shot == "strip-mine-weathered") {
      camera = 7;
      if (site.weatheringAge < 0.5)
        strip_mining::StripMinePlanner::setWeatheringAge(site, 0.92);
      syncSceneWaterAndSurvey();
    } else {
      camera = 1;
    }
    pose();
    scene.resetTemporal();
  }

  void pose() {
    if (camera == 8)
      return;
    const auto frame = site.pitFrame();
    const auto mf = site.mineFrame();
    const auto df = site.tailingsDamFrame();
    const double rim = site.surfaceAltitudeM;
    const double floorAlt = site.pitFloorAltitudeM();
    Axis eyeDir, targetDir;
    double eyeAlt = rim + 40.0, lookAlt = floorAlt + 6.0;
    float fov = 0.96f;

    switch (camera) {
    case 0: // High-altitude / orbital-approach view: terraced pit + spoil + tailings + outpost
      eyeDir = mf.direction(-260.0, -420.0);
      eyeAlt = rim + 560.0;
      targetDir = mf.direction(15.0, 22.0);
      lookAlt = rim - 4.0;
      fov = 0.70f;
      break;
    case 1: // Pit rim wide view: stepped benches + spiral ramp + machines + spoil
      eyeDir = frame.direction(-105.0, -108.0);
      eyeAlt = rim + 54.0;
      targetDir = frame.direction(36.0, 14.0);
      lookAlt = floorAlt + 14.0;
      fov = 0.92f;
      break;
    case 2: { // Close-up bench floor view: dry fresh-cut rock strata + excavator + sump pump
      auto bot = site.benchSpec(std::max(0, site.excavatedBenches - 1),
                                site.benchProgress);
      eyeDir = frame.direction(bot.bottomRadius * 0.45,
                               bot.bottomRadius * 0.85 * site.pitAspect);
      eyeAlt = floorAlt + 12.5;
      targetDir = frame.direction(-bot.bottomRadius * 0.12,
                                  -bot.bottomRadius * 0.34 * site.pitAspect);
      lookAlt = floorAlt + 3.0;
      fov = 0.94f;
      break;
    }
    case 3: // Flooded quarry pit view: lower benches submerged into turquoise quarry lake
      eyeDir = frame.direction(-95.0, -102.0);
      eyeAlt = rim + 46.0;
      targetDir = frame.direction(14.0, 6.0);
      lookAlt = site.isFlooded() ? site.waterLevelAltitudeM - 1.5 : floorAlt + 8.0;
      fov = 0.90f;
      break;
    case 4: { // View 1 (S2): Intact Tailings Pond & Embankment Dam perched above valley beside pit + hosted outpost
      eyeDir = df.direction(118.0, -118.0);
      eyeAlt = site.tailings.damCrestAltM + 68.0;
      targetDir = mf.direction(-45.0, 18.0);
      lookAlt = site.tailings.waterLevelAltM - 3.0;
      fov = 0.86f;
      break;
    }
    case 5: { // View 2 (S2): Active Dam Breach — jagged voxel notch cut through dam with turbid flood surging down
      eyeDir = df.direction(126.0, -76.0);
      eyeAlt = site.tailings.damCrestAltM + 30.0;
      targetDir = df.direction(42.0, 0.0);
      lookAlt = site.tailings.damCrestAltM - 8.5;
      fov = 0.84f;
      break;
    }
    case 6: { // View 3 (S2): Downstream Valley Flood Inundation & wet silt runoff streaks
      eyeDir = df.direction(255.0, -135.0);
      eyeAlt = site.tailings.damCrestAltM + 68.0;
      targetDir = df.direction(108.0, 0.0);
      lookAlt = site.tailings.downstreamToeAltM - 12.0;
      fov = 0.84f;
      break;
    }
    case 7: { // View 4 (S2): Raw vs Weathered Mine Benches & Spoil Heap comparison
      eyeDir = mf.direction(48.0, -112.0);
      eyeAlt = rim + 42.0;
      targetDir = mf.direction(68.0, 16.0);
      lookAlt = rim - 6.0;
      fov = 0.88f;
      break;
    }
    default:
      return;
    }

    double groundAtEye = scene.voxels.hasColumn(eyeDir)
                             ? scene.voxels.sampleColumn(eyeDir, eyeAlt + 20.0).open
                             : scene.voxels.base(eyeDir);
    eyeAlt = std::max(eyeAlt, groundAtEye + 4.0);
    VoxelStudy::place(scene.camera, eyeDir, eyeAlt, targetDir, lookAlt);
    scene.cameraFov = fov;
  }

  void changeCamera() {
    camera = (camera + 1) % 9;
    pose();
    scene.resetTemporal();
  }

  void togglePump() {
    site.pumpEnabled = !site.pumpEnabled;
    strip_mining::StripMinePlanner::stepWater(site, 12.0);
    syncSceneWaterAndSurvey();
  }

  void cycleBenches() {
    int next = (site.excavatedBenches % site.plannedBenches) + 1;
    site.excavatedBenches = next;
    site.benchProgress = 1.0;
    // Fresh excavation exposes raw rock, resetting weathering slightly.
    strip_mining::StripMinePlanner::setWeatheringAge(site, 0.0);
    rebuildPitVoxels(true);
    if (camera == 2)
      pose();
  }

  void toggleHud() { showHud = !showHud; }

  void saveState(const std::filesystem::path &path) const {
    strip_mining::StripMineManifest m;
    m.schemaVersion = 2;
    m.worldSeed = ore.seed();
    m.sites.push_back(site);
    strip_mining::saveManifest(path, m);
    std::printf("Saved strip mine v2 manifest to %s\n", path.string().c_str());
  }

  void navigate(double dt, const bool *keys, float yaw, float pitch) {
    if (camera != 8)
      return;
    scene.camera.look(yaw * .003, -pitch * .003);
    FlightInput input{double(keys[SDL_SCANCODE_W] - keys[SDL_SCANCODE_S]),
                      double(keys[SDL_SCANCODE_D] - keys[SDL_SCANCODE_A]),
                      double(keys[SDL_SCANCODE_E] - keys[SDL_SCANCODE_Q]), .45};
    fly(
        scene.camera, input, dt, [this](V3 d) { return scene.floorAt(d); },
        [this](V3 d, double h) { return scene.canOccupy(d, h); });
  }

  void advance(double dt) {
    simTime += dt;
    double waterStepScale = offlineMode ? 1.0 : 12.0;
    strip_mining::StripMinePlanner::stepWater(site, dt * waterStepScale);
    if (site.tailings.enabled && tailingsWater.active()) {
      strip_mining::StripMinePlanner::stepTailingsDam(site, dt);
      if (!breachTriggered &&
          site.tailings.breachState == strip_mining::DamBreachState::Breached) {
        strip_mining::StripMinePlanner::carveDamBreachNotch(scene.voxels, site);
        tailingsWater.refreshDamBreachBed(site, scene.voxels, &scene.globe);
        breachTriggered = true;
      }
      int ticks = std::max(1, int(std::lround(dt / double(WaterGrid::tick))));
      tailingsWater.advance(ticks, ticks);
    }
    syncSceneWaterAndSurvey();
  }

  void printTelemetry() const {
    std::printf(
        "StripMine [%s]: ore=%s peak=%.1f%% mean=%.1f%% ovb=%.1fm benches=%d/%d "
        "depth=%.1fm excav=%.0fm3 spoil=%.0fm3 pump=%s waterDepth=%.2fm "
        "dam=%s(int=%.0f%%,head=%.1fm,vol=%.0fm3) wx=%.2f outpost=%s "
        "chunks=%zu edits=%zu\n",
        site.id.c_str(), strip_mining::oreTypeName(survey.dominantOre),
        survey.peakGrade * 100.0, survey.meanOreGrade * 100.0,
        survey.meanOverburdenDepthM, site.excavatedBenches, site.plannedBenches,
        site.excavatedDepthM(), site.excavatedVolumeM3, site.spoilDepositedM3,
        site.pumpEnabled ? "ON" : "OFF", site.waterDepthM(),
        strip_mining::damBreachStateName(site.tailings.breachState),
        site.tailings.damIntegrity * 100.0, site.tailingsHydraulicHeadM(),
        site.tailings.volumeM3, site.weatheringAge,
        site.outpost.hosted ? site.outpost.outpostId.c_str() : "none",
        scene.voxels.chunks().size(), scene.voxels.edits().size());
    if (site.tailings.enabled && tailingsWater.active()) {
      auto fm = tailingsWater.measureFloodMetrics(site);
      std::printf(
          "  TailingsFlood: pondVol=%.0fm3 downVol=%.0fm3 peakDepth=%.2fm "
          "maxSpeed=%.2fm/s reach=%.1fm wetArea=%.0fm2 finite=%d\n",
          fm.pondVolumeM3, fm.downstreamVolumeM3, fm.downstreamPeakDepthM,
          fm.downstreamMaxSpeedMps, fm.maxReachDownstreamM, fm.inundatedAreaM2,
          fm.allFinite ? 1 : 0);
    }
  }
};

inline int runPlanetStripMiningMode(const Options &o, Display &display) {
  const bool capture = !o.capture.empty();
  PlanetScene scene(o.overlay, o.manifest.masterSeed, configuredMoons(o),
                    o.outposts);
  scene.offline = capture;
  scene.post.bloomOn = o.bloom;
  if (!o.propsManifest.empty())
    scene.props.loadManifest(o.propsManifest,
                             [&](V3 d) { return scene.floorAt(d); });

  const bool flooded = o.stripMineFlooded || o.shot == "strip-mine-flooded";
  const bool damBreach = o.stripMineDamBreach ||
                         o.shot == "strip-mine-breach" ||
                         o.shot == "strip-mine-flood";
  PlanetStripMiningMode mode(scene, o.manifest, capture, flooded, damBreach,
                             o.stripMineWeathering, o.outposts.has_value(),
                             o.stripMineManifest, o.start);
  mode.poseForShot(o.shot);
  mode.printTelemetry();

  WindAudio habitat;
  bool muted = false;
  if (capture)
    fs::create_directories(o.capture);
  else
    habitat.open();

  Uint64 last = SDL_GetTicksNS();
  SDL_SetWindowTitle(
      display.win,
      "Outcrop | Strip Mining S2   C camera   K breach dam   T weathering   P pump   B benches   H HUD   M sound   U save JSON");

  for (int frame = 0;; ++frame) {
    Uint64 now = SDL_GetTicksNS();
    double dt =
        capture ? 1. / o.fps : std::clamp(double(now - last) * 1e-9, 0., .15);
    last = now;
    float dx = 0, dy = 0;
    SDL_Event e;
    while (SDL_PollEvent(&e)) {
      if (e.type == SDL_EVENT_QUIT ||
          (e.type == SDL_EVENT_KEY_DOWN && e.key.key == SDLK_ESCAPE))
        return 0;
      if (capture)
        continue;
      if (e.type == SDL_EVENT_MOUSE_MOTION &&
          (e.motion.state & SDL_BUTTON_RMASK)) {
        dx += e.motion.xrel;
        dy += e.motion.yrel;
      }
      if (e.type != SDL_EVENT_KEY_DOWN || e.key.repeat)
        continue;
      switch (e.key.key) {
      case SDLK_C:
        mode.changeCamera();
        break;
      case SDLK_K:
        mode.cycleDamState();
        break;
      case SDLK_T:
        mode.cycleWeathering();
        break;
      case SDLK_P:
        mode.togglePump();
        break;
      case SDLK_B:
        mode.cycleBenches();
        break;
      case SDLK_H:
        mode.toggleHud();
        break;
      case SDLK_M:
        muted = !muted;
        break;
      case SDLK_U:
        mode.saveState(o.stripMineManifest.empty()
                           ? fs::path("strip-mine-state.json")
                           : o.stripMineManifest);
        break;
      case SDLK_R:
        mode.poseForShot(o.shot);
        break;
      }
    }
    int w, h;
    SDL_GetWindowSizeInPixels(display.win, &w, &h);
    if (w < 1 || h < 1) {
      SDL_Delay(20);
      continue;
    }
    if (!capture) {
      mode.navigate(dt, SDL_GetKeyboardState(nullptr), dx, dy);
      mode.advance(dt);
    } else if (frame > 0) {
      mode.advance(dt);
    }
    if (capture && frame == 0)
      scene.warmup(w, h, mode.clock(), 6);
    scene.water.listen(!muted && !capture);
    scene.draw(w, h, mode.clock(), dt);
    if (!capture) {
      auto water = scene.listenerWater();
      const auto mix = FlightFeel{}.wind(scene.listenerAir(mode.clock()));
      habitat.update(float(mode.clock()), mix.ambient, muted, &water, nullptr,
                     &scene.faunaAudio);
    }
    if (capture) {
      if (w != o.width || h != o.height)
        throw std::runtime_error("Strip mining capture drawable size mismatch");
      capturePng(o.capture, frame, w, h);
      if (auto error = glGetError(); error != GL_NO_ERROR)
        throw std::runtime_error("Strip mining capture GL error " +
                                 std::to_string(error));
    }
    SDL_GL_SwapWindow(display.win);
    if (capture && frame + 1 >= o.frames)
      return 0;
  }
}

} // namespace planet
