#pragma once
#include "orbital_mining_audio.hpp"
#include "orbital_mining_hud.hpp"
#include "orbital_mining_ops_vfx.hpp"
#include "orbital_mining_vfx.hpp"

namespace planet {
class PlanetMiningMode {
  PlanetScene &scene;
  std::unique_ptr<mining::Simulation> sim;
  mining::Renderer renderer;
  mining::Hud hud;
  ThermalBuffer thermal;
  int camera = 1;
  double remainder = 0;
  bool showHud, follow = true;
  float aimX = .5f, aimY = .5f;
  double epoch;
  void waterStep() {
    RenderFrame f;
    f.eyeD = scene.camera.radial * (radius + scene.camera.altitude);
    f.forward = scene.camera.forward();
    f.time = clock();
    scene.tidalField.advance(f.time);
    scene.tidalGpu.update(scene.tidalField, f.time);
    scene.water.step(f, scene.globe, 0, false, &scene.tidalField);
    scene.placed = false;
    scene.drawnEye = f.eyeD;
  }

public:
  bool automatic = true;
  PlanetMiningMode(PlanetScene &world, bool capture, double start)
      : scene(world), showHud(!capture), epoch(start) {
    reset(true);
    scene.shadows.farHandoff(true);
    scene.onThermal = [this](const RenderFrame &f) {
      thermal.bind(sim->scars, f.eyeD);
      int n = int(sim->scars.size());
      scene.local.thermalScars(n);
      scene.globe.thermalScars(n);
      if (scene.earth)
        scene.earth->thermalScars(n);
    };
    scene.onDrawOpaque = [this](const RenderFrame &f,
                                const SkyProbeBindings &) {
      renderer.drawOpaque(f, *sim);
    };
    scene.onDrawHdr = [this](const RenderFrame &f, GLuint depth) {
      renderer.drawHdr(f, depth, *sim);
    };
    scene.onDrawHud = [this](int w, int h) {
      if (showHud)
        hud.draw(w, h, aimX, aimY, *sim);
    };
  }
  ~PlanetMiningMode() {
    scene.onDrawHud = {};
    scene.onDrawOpaque = {};
    scene.onDrawHdr = {};
    scene.onThermal = {};
    scene.shadows.farHandoff(false);
  }
  void reset(bool replay) {
    scene.voxels.clear();
    scene.water.resetWindow();
    sim = std::make_unique<mining::Simulation>(
        scene.voxels,
        [this](Axis d, float r, float power) {
          scene.water.addImpulse(d.render(), r, power);
        },
        [this](Axis d) { return scene.water.probe(d)[0] * 2.f; });
    automatic = replay;
    follow = replay;
    remainder = 0;
    scene.feel = {};
    camera = 1;
    pose();
    scene.resetTemporal();
    waterStep();
  }
  double clock() const { return epoch + sim->time; }
  const mining::Simulation &state() const { return *sim; }
  void pose(float orbit = 0) {
    Axis start = mining::Simulation::site(0);
    double top = scene.voxels.base(start), stage = VoxelStudy::stage();
    Axis eye, target;
    double height, look;
    switch (camera) {
    case 0:
      eye = VoxelStudy::shore(81, -14);
      height = top + 30;
      target = start;
      look = top - 6;
      break;
    case 1:
      eye = VoxelStudy::shore(60, -83);
      height = top + 45;
      target = VoxelStudy::shore(87, 20);
      look = top + 12;
      break;
    case 2:
      eye = VoxelStudy::shore(-6, -69);
      height = stage + 34;
      target = VoxelStudy::shore(20, 7);
      look = stage + 9;
      break;
    case 3:
      eye = VoxelStudy::shore(975, -1010);
      height = stage + 1580;
      target = VoxelStudy::shore(198, 45);
      look = stage + 660;
      break;
    case 4:
      return;
    default:
      eye = VoxelStudy::shore(94 + 10 * std::sin(orbit),
                              -54 + 10 * std::cos(orbit));
      height = stage + 85;
      target = VoxelStudy::shore(42, 10);
      look = stage + 1;
      break;
    }
    height = std::max(height, scene.voxels.base(eye) + 3);
    VoxelStudy::place(scene.camera, eye, height, target, look);
    scene.cameraFov = camera == 3 ? .91f : camera == 0 ? 1.05f : 1.f;
  }
  void changeCamera() {
    follow = false;
    camera = (camera + 1) % 5;
    pose();
    scene.resetTemporal();
  }
  void aim(float x, float y) {
    aimX = x;
    aimY = y;
  }
  void select(int mode) {
    automatic = false;
    sim->mode = mode;
  }
  void toggleHud() { showHud = !showHud; }
  void pulse() { sim->pulse(); }
  void navigate(double dt, const bool *keys, float yaw, float pitch) {
    if (camera != 4)
      return;
    scene.camera.look(yaw * .003, -pitch * .003);
    FlightInput input{double(keys[SDL_SCANCODE_W] - keys[SDL_SCANCODE_S]),
                      double(keys[SDL_SCANCODE_D] - keys[SDL_SCANCODE_A]),
                      double(keys[SDL_SCANCODE_E] - keys[SDL_SCANCODE_Q]), .4};
    fly(
        scene.camera, input, dt, [this](V3 d) { return scene.floorAt(d); },
        [this](V3 d, double h) { return scene.canOccupy(d, h); });
  }
  void advance(double dt, bool fire, float aspect) {
    if (fire)
      automatic = false;
    Axis aim = normalized(sim->contact);
    if (fire) {
      float tanF = std::tan(scene.cameraFov * .5f);
      V3 ray = unit(scene.camera.forward() +
                    scene.camera.right() * ((2 * aimX - 1) * aspect * tanF) +
                    scene.camera.up() * ((1 - 2 * aimY) * tanF));
      Axis hit, eye = scene.camera.radial * (radius + scene.camera.altitude);
      fire = scene.voxels.raycast(eye, ray, 8000, hit);
      if (fire)
        aim = normalized(hit);
    }
    remainder += dt;
    while (remainder + 1e-8 >= mining::tick) {
      if (automatic)
        sim->script();
      else
        sim->step(aim, fire);
      remainder -= mining::tick;
    }
    if (automatic && follow && !scene.offline)
      sequence();
    Axis delta =
        sim->contact - scene.camera.radial * (radius + scene.camera.altitude);
    double shake = .013 * sim->shock / (1. + inner(delta, delta) / 1000.);
    scene.feel.pitch = shake * std::sin(sim->time * 41);
    scene.feel.roll = shake * std::sin(sim->time * 37);
  }
  void proof(const std::string &shot) {
    int steps = 0;
    if (shot == "orbital-mining-orbit") {
      camera = 3;
      steps = 498;
    } else if (shot == "orbital-mining-ignition") {
      camera = 1;
      steps = 147;
    } else if (shot == "orbital-mining-carve") {
      camera = 0;
      steps = 195;
    } else if (shot == "orbital-mining-breach") {
      camera = 2;
      steps = 555;
    } else if (shot == "orbital-mining-aftermath") {
      camera = 5;
      steps = 850;
    } else
      return;
    pose();
    waterStep(); // Establish the undisturbed river before changing its bed.
    for (int i = 0; i < steps; ++i) {
      sim->script();
      if ((i + 1) % 6 == 0)
        waterStep();
    }
    waterStep();
    if (camera == 2 || camera == 5) {
      scene.water.advanceStudy(camera == 2 ? 260 : 2500);
      sim->simmer(camera == 2 ? 60 : 420);
    }
    if (camera == 2 || camera == 5)
      std::printf("River probe, inland at 4 m: depth %.3f m, excavated bed "
                  "%.3f m relative to stage\n",
                  scene.water.probe(VoxelStudy::shore(4))[0],
                  scene.water.probe(VoxelStudy::shore(4), true)[0]);
    std::printf("Strike %.2fs: %zu voxel edits, %.0f m3, base %.2f m, river "
                "stage %.2f m\n",
                sim->time, scene.voxels.edits().size(), sim->volume,
                scene.voxels.base(mining::Simulation::site(0)),
                VoxelStudy::stage());
  }
  void sequence() {
    int wanted = sim->time < 2.3f   ? 1
                 : sim->time < 5.f  ? 0
                 : sim->time < 9.8f ? 2
                                    : 5;
    if (camera != wanted) {
      camera = wanted;
      scene.resetTemporal();
    }
    pose(sim->time * .32f);
  }
  static bool isStage2Shot(const std::string &shot) {
    return shot == "orbital-mining-s2-asteroid" ||
           shot == "orbital-mining-s2-moon" ||
           shot == "orbital-mining-s2-reentry" ||
           shot == "orbital-mining-s2-landing";
  }
  static int runStage2(const Options &o, Display &display) {
  const bool capture = !o.capture.empty();
  PlanetScene scene(o.overlay, o.manifest.masterSeed, configuredMoons(o), o.outposts);
  scene.offline = capture;
  scene.post.bloomOn = o.bloom;
  scene.post.tuning.referenceEV = -.45f;
  scene.post.tuning.maxEV = .55f;
  scene.post.tuning.contrast = 1.32f;
  scene.post.tuning.vignette = .12f;

  // Choose an open, relatively flat highland/desert mesa landing site.
  Axis landingDir = normalized(axis(desertRegion()));
  // Refine slightly to pick a smooth sunlit basin spot near desertRegion().
  {
    Axis east = orbital_ops::tangentEast(landingDir);
    Axis north = wedge(landingDir, east);
    double bestSlope = 1e9;
    Axis bestDir = landingDir;
    for (int iy = -4; iy <= 4; ++iy) {
      for (int ix = -4; ix <= 4; ++ix) {
        Axis d = normalized(landingDir + (east * (ix * 260.0) + north * (iy * 260.0)) * (1.0 / double(radius)));
        double h0 = scene.floorAt(d.render());
        if (h0 < 40.0)
          continue;
        double hx = scene.floorAt(normalized(d + east * (35.0 / double(radius))).render());
        double hy = scene.floorAt(normalized(d + north * (35.0 / double(radius))).render());
        double slope = std::abs(hx - h0) + std::abs(hy - h0);
        if (slope < bestSlope) {
          bestSlope = slope;
          bestDir = d;
        }
      }
    }
    landingDir = bestDir;
  }
  double landingElevM = scene.floorAt(landingDir.render());

  auto ops = orbital_ops::OrbitalMiningOps::makeStandardDemo(
      scene.tidalField.system(), landingDir, landingElevM);

  // Pick optimal astronomical clock time (with clear dust-free sky) for each proof view.
  double shotTime = 3600.0 + o.start;
  auto findSunTime = [&](Axis siteUp, double targetMu, bool avoidDust = true) {
    double bestT = 3600.0, bestScore = 1e9;
    // Search across 5 planet days to guarantee both exact solar elevation AND clear dust-free air.
    for (int i = 0; i < 1200; ++i) {
      double t = double(i) * (dayLength * 5.0 / 1200.0);
      double mu = inner(siteUp, normalized(axis(sunDirection(t))));
      double err = std::abs(mu - targetMu) * 10.0;
      if (avoidDust) {
        auto dust = dustFront(t);
        float dAmt = localDustStrength(dust, siteUp.render(), 0.4f);
        err += double(dAmt) * 8.0;
      }
      if (err < bestScore) {
        bestScore = err;
        bestT = t;
      }
    }
    return bestT;
  };

  if (o.shot == "orbital-mining-s2-asteroid") {
    // Pick a time where sunlight hits the asteroid's terraced excavation basin at a dramatic raking angle!
    Axis pitDir = normalized(ops.asteroid.scars.front().localDir);
    shotTime = findSunTime(pitDir, 0.72, false) + o.start;
  } else if (o.shot == "orbital-mining-s2-moon") {
    // Search for a time when Wane (moon 0) is well-lit (gibbous ~0.78-0.88)
    // with oblique grazing sunlight across its terraced excavation basin!
    double bestScore = -1e9, bestT = 3600.0;
    Axis scarLocal = ops.moon.scars.empty() ? Axis{0.91, 0.27, 0.31}
                                            : normalized(ops.moon.scars.front().localDir);
    for (int i = 0; i < 720; ++i) {
      double t = double(i) * (dayLength * 2.0 / 720.0);
      auto m = scene.tidalField.moon(0, t);
      Axis sun = normalized(axis(sunDirection(t)));
      Axis face = m.direction * (-1.0);
      Axis sunLocal{inner(sun, face), inner(sun, m.east), inner(sun, m.north)};
      double scarMu = inner(scarLocal, sunLocal);
      double score = -std::abs(m.illuminated - 0.80) * 3.0 - std::abs(scarMu - 0.56) * 4.0;
      if (scarMu < 0.25) score -= 10.0;
      if (score > bestScore) {
        bestScore = score;
        bestT = t;
      }
    }
    shotTime = bestT + o.start;
  } else if (o.shot == "orbital-mining-s2-reentry") {
    // Crisp clear golden dusk twilight so the incandescent plasma streak blazes across deep blue-amber sky!
    shotTime = findSunTime(landingDir, 0.045, true) + o.start;
  } else if (o.shot == "orbital-mining-s2-landing") {
    // Clear golden-hour raking sunlight (~19 deg elevation) for rich specular glints on pods & ore stockpile!
    shotTime = findSunTime(landingDir, 0.32, true) + o.start;
  }

  // Sync sky scar uniforms on Weather so moon view renders the darkened terraced basin + beacon glint.
  std::array<std::array<float, 4>, 4> moonScars{}, moonMeta{};
  ops.packMoonSkyUniforms(moonScars, moonMeta);
  scene.setMoonMiningScars(moonScars, moonMeta);

  // Compute orbital asteroid world position above the sunlit planet limb.
  Axis sunAtShot = normalized(axis(sunDirection(shotTime)));
  Axis pitDirWorld = normalized(ops.asteroid.scars.front().localDir);
  // Place planet radial perpendicular-ish to pitDir so station sits over the glowing sunlit planet limb!
  Axis astRadial = normalized(sunAtShot * 0.54 + orbital_ops::tangentEast(sunAtShot) * 0.842);
  Axis asteroidWorldPos = astRadial * (double(radius) + ops.asteroid.orbitAltitudeM);

  // Align active drop-pod positions cleanly for the reentry & landing shots.
  if (o.shot == "orbital-mining-s2-reentry") {
    ops.pods.clear();
    // Primary drop pod mid-reentry slashing diagonally across the upper sky with blazing continuous plasma wake!
    auto &p1 = ops.dispatchDropPod("Ferro-9", ops.sites.front().siteId, 215.0, 0.72, 30.8, 0.62);
    p1.entryAltitudeM = 14500.0;
    p1.downrangeSpanM = 12500.0;
    p1.flightDurationS = 44.0;
    p1.evaluateKinematics(ops.sites.front());
    // Second pod lower in terminal retro-braking burn descending directly onto the illuminated landing pad!
    auto &p2 = ops.dispatchDropPod("Wane", ops.sites.front().siteId, 240.0, 0.44, 39.2, 0.48);
    p2.entryAltitudeM = 14500.0;
    p2.downrangeSpanM = 12500.0;
    p2.flightDurationS = 44.0;
    p2.evaluateKinematics(ops.sites.front());
    // Third pod freshly touched down kicking up a golden sunlit dust puff at the pad!
    auto &p3 = ops.dispatchDropPod("Ferro-9", ops.sites.front().siteId, 190.0, 0.70, 44.0, 0.30);
    p3.delivered = true;
    p3.phase = orbital_ops::OreDropPod::Phase::Landed;
    p3.dustPuffAgeS = 1.4f;
    p3.position = ops.sites.front().worldPoint(0.5, -1.8, 1.72);
  } else if (o.shot == "orbital-mining-s2-landing") {
    ops.pods.clear();
    // Keep one distant incoming plasma streak high in the sky above the landing pad for continuity!
    auto &pSky = ops.dispatchDropPod("Ferro-9", ops.sites.front().siteId, 210.0, 0.72, 24.0, 0.52);
    pSky.entryAltitudeM = 24000.0;
    pSky.downrangeSpanM = 19000.0;
    pSky.flightDurationS = 44.0;
    pSky.evaluateKinematics(ops.sites.front());
    // Subtle settling ochre dust around the newest landed pod on the pad!
    auto &pDust = ops.dispatchDropPod("Ferro-9", ops.sites.front().siteId, 225.0, 0.74, 44.0, 0.40);
    pDust.delivered = true;
    pDust.phase = orbital_ops::OreDropPod::Phase::Landed;
    pDust.berthEastM = ops.sites.front().landedPods.back().offsetEastM;
    pDust.berthNorthM = ops.sites.front().landedPods.back().offsetNorthM;
    pDust.dustPuffAgeS = 3.2f;
    pDust.position = ops.sites.front().worldPoint(pDust.berthEastM, pDust.berthNorthM, 1.72);
  }

  orbital_ops::OrbitalOpsRenderer opsRenderer;
  opsRenderer.rebuildFromOps(ops);

  scene.onDrawOpaque = [&](const RenderFrame &f, const SkyProbeBindings &sky) {
    opsRenderer.drawOpaque(f, ops, asteroidWorldPos, sky);
  };
  scene.onDrawHdr = [&](const RenderFrame &f, GLuint depth) {
    opsRenderer.drawHdr(f, depth, ops, asteroidWorldPos);
  };

  auto buildCamOverride = [&](Axis eyeD, Axis targetD, Axis upHint, float fov, float nearZ) {
    RenderFrame cam{};
    cam.eyeD = eyeD;
    cam.eye = eyeD.render();
    Axis fwd = normalized(targetD - eyeD);
    Axis right = normalized(wedge(fwd, upHint));
    Axis up = wedge(right, fwd);
    cam.forward = fwd.render();
    cam.right = right.render();
    cam.up = up.render();
    cam.fov = fov;
    cam.nearZ = nearZ;
    Axis rad = normalized(eyeD);
    double alt = std::sqrt(inner(eyeD, eyeD)) - double(radius);
    scene.cameraFov = fov;
    scene.camera.place(rad.render(), alt, fwd.render(),
                       std::asin(std::clamp(inner(fwd, rad), -1.0, 1.0)));
    return cam;
  };

  RenderFrame camOverride{};
  bool useOverride = false;

  if (o.shot == "orbital-mining-s2-asteroid") {
    // View 1: Sunlit 3/4 orbital view showing the asteroid's gleaming terraced excavation basin,
    // hovering orbital mining station, 4 anchor tethers & laser cutter above the glowing planet limb!
    // Put camera on the sunlit side looking obliquely past the station & terraced pit toward the planet limb!
    Axis sideHoriz = normalized(wedge(astRadial, sunAtShot));
    Axis camDir = normalized(sunAtShot * 0.62 + pitDirWorld * 0.56 + sideHoriz * 0.36 + astRadial * 0.42);
    Axis eyeD = asteroidWorldPos + camDir * 640.0;
    // Frame both the entire asteroid (upper/left) and station + tethers (lower/right) over the sunlit limb.
    Axis targetD = asteroidWorldPos + pitDirWorld * 72.0 - astRadial * 18.0;
    camOverride = buildCamOverride(eyeD, targetD, astRadial, 0.78f, 2.0f);
    useOverride = true;
    scene.post.tuning.referenceEV = -.30f;
    scene.post.tuning.maxEV = .85f;
  } else if (o.shot == "orbital-mining-s2-moon") {
    // View 2: Surface sky view looking up at the mined moon (Wane) with visible excavation scar + beacon glint!
    scene.tidalField.advance(shotTime);
    scene.tidalGpu.update(scene.tidalField, shotTime);
    scene.placeLunarCamera("moon-rise", shotTime);
    scene.cameraFov = 0.054f;
    scene.post.tuning.referenceEV = -.20f;
    scene.post.tuning.maxEV = 1.20f;
    useOverride = false;
  } else if (o.shot == "orbital-mining-s2-reentry") {
    // View 3: Clear dusk mid-reentry view showing blazing ore drop-pod plasma streak descending
    // diagonally across the sky toward the braking pod & illuminated ground mass-driver landing pad!
    const auto &site = ops.sites.front();
    Axis up = normalized(site.direction);
    Axis east = orbital_ops::tangentEast(up);
    Axis north = wedge(up, east);
    Axis approachDir = east * std::cos(0.62) + north * std::sin(0.62);
    Axis perpDir = wedge(up, approachDir);
    // Position ~2.2 km to the side & slightly back, ~340 m above pad elevation, looking across the valley!
    Axis camGround = normalized(site.direction + (perpDir * 2050.0 - approachDir * 820.0) * (1.0 / double(radius)));
    double camBaseElev = scene.floorAt(camGround.render());
    Axis eyeD = camGround * (double(radius) + std::max(camBaseElev + 85.0, landingElevM + 340.0));
    Axis pod1Pos = ops.pods.front().position;
    Axis padPos = site.worldCentre() + up * 120.0;
    // Frame landing zone + braking pod in lower-right and full plasma streak sweeping from upper-left!
    Axis targetD = padPos * 0.62 + pod1Pos * 0.38;
    camOverride = buildCamOverride(eyeD, targetD, up, 0.94f, 1.5f);
    useOverride = true;
    scene.post.tuning.referenceEV = -.50f;
    scene.post.tuning.maxEV = .70f;
  } else {
    // View 4: Ground mass-driver landing site showing full delivery beacon tower (left),
    // level concrete pad & 4 physical landed ore pods (center), gantry + metallic ore stockpile (right)!
    const auto &site = ops.sites.front();
    Axis up = normalized(site.direction);
    Axis eyeD = site.worldPoint(-3.5, -42.0, 9.8);
    Axis targetD = site.worldPoint(1.8, 3.5, 9.2);
    camOverride = buildCamOverride(eyeD, targetD, up, 0.94f, 0.25f);
    useOverride = true;
    scene.post.tuning.referenceEV = -.30f;
    scene.post.tuning.maxEV = .85f;
  }

  if (capture)
    fs::create_directories(o.capture);

  std::printf("Orbital Mining S2 [%s] t=%.1fs | asteroid=%s mined=%.0f t (%zu scars) | "
              "moon=%s mined=%.3e t (frac=%.3e, tideScale=%.6f optIn=%d) | "
              "pad=%s delivered=%.0f t (%d landed pods)\n",
              o.shot.c_str(), shotTime, ops.asteroid.name.c_str(),
              ops.asteroid.tonnesMined, ops.asteroid.scars.size(),
              ops.moon.moonName.c_str(), ops.moon.tonnesMined,
              ops.moon.massFractionRemoved(),
              ops.tidalLedger.appliedTidalAmplitudeScale(ops.moon.massFractionRemoved()),
              ops.tidalLedger.optInTidalCoupling ? 1 : 0,
              ops.sites.front().siteId.c_str(),
              ops.sites.front().deliveredTonnes,
              ops.sites.front().landedPodCount);

  SDL_SetWindowTitle(display.win, ("Outcrop | " + o.shot).c_str());
  for (int frame = 0;; ++frame) {
    SDL_Event e;
    while (SDL_PollEvent(&e)) {
      if (e.type == SDL_EVENT_QUIT ||
          (e.type == SDL_EVENT_KEY_DOWN && e.key.key == SDLK_ESCAPE))
        return 0;
    }
    int w, h;
    SDL_GetWindowSizeInPixels(display.win, &w, &h);
    if (w < 1 || h < 1) {
      SDL_Delay(20);
      continue;
    }
    double dt = capture ? (1.0 / o.fps) : (1.0 / 60.0);
    if (capture && frame == 0)
      scene.warmup(w, h, shotTime, 8, useOverride ? &camOverride : nullptr);
    scene.draw(w, h, shotTime + frame * dt, dt, useOverride ? &camOverride : nullptr);
    if (capture) {
      if (w != o.width || h != o.height)
        throw std::runtime_error("Orbital Mining S2 capture drawable size mismatch");
      capturePng(o.capture, frame, w, h);
      if (auto error = glGetError(); error != GL_NO_ERROR)
        throw std::runtime_error("Orbital Mining S2 capture GL error " +
                                 std::to_string(error));
    }
    SDL_GL_SwapWindow(display.win);
    if (capture && frame + 1 >= o.frames)
      return 0;
  }
  }
};

inline int runPlanetMiningMode(const Options &o, Display &display) {
  if (PlanetMiningMode::isStage2Shot(o.shot))
    return PlanetMiningMode::runStage2(o, display);
  const bool capture = !o.capture.empty(),
             sequence = o.shot == "orbital-mining-sequence";
  PlanetScene scene(o.overlay, o.manifest.masterSeed, configuredMoons(o), o.outposts);
  scene.offline = capture;
  scene.post.bloomOn = o.bloom;
  scene.post.tuning.referenceEV = -.65f;
  scene.post.tuning.maxEV = .35f;
  scene.post.tuning.contrast = 1.46f;
  scene.post.tuning.vignette = .14f;
  if (!o.propsManifest.empty())
    scene.props.loadManifest(o.propsManifest,
                             [&](V3 d) { return scene.floorAt(d); });
  PlanetMiningMode mode(scene, capture, scene.phaseTime(3020. + o.start, o.tidePhase));
  mining::Audio sound;
  std::ofstream audioCapture;
  if (capture) {
    fs::create_directories(o.capture);
    audioCapture.exceptions(std::ios::badbit | std::ios::failbit);
    audioCapture.open(o.capture / "mining-stereo.f32", std::ios::binary);
  } else
    sound.open();
  if (o.shot != "orbital-mining") {
    mode.proof(o.shot);
    sound.prime(mode.state());
  }
  bool mute = false;
  Uint64 last = SDL_GetTicksNS();
  SDL_SetWindowTitle(
      display.win,
      "Outcrop | Orbital Mining   LMB cut   1–3 power   C camera   F replay");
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
      case SDLK_1:
      case SDLK_2:
      case SDLK_3:
        mode.select(int(e.key.key - SDLK_1));
        break;
      case SDLK_F:
        mode.reset(true);
        sound.restart();
        break;
      case SDLK_R:
        mode.reset(false);
        sound.restart();
        break;
      case SDLK_C:
        mode.changeCamera();
        break;
      case SDLK_H:
        mode.toggleHud();
        break;
      case SDLK_SPACE:
        mode.pulse();
        break;
      case SDLK_M:
        mute = !mute;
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
      float x, y;
      auto buttons = SDL_GetMouseState(&x, &y);
      int ww, wh;
      SDL_GetWindowSize(display.win, &ww, &wh);
      mode.aim(x / std::max(1, ww), y / std::max(1, wh));
      mode.navigate(dt, SDL_GetKeyboardState(nullptr), dx, dy);
      mode.advance(dt, buttons & SDL_BUTTON_LMASK, float(w) / h);
    } else if (frame > 0)
      mode.advance(dt * (sequence ? 2.35 : 1.), false, float(w) / h);
    if (sequence)
      mode.sequence();
    const Axis listener = scene.camera.radial * (radius + scene.camera.altitude);
    if (capture)
      sound.writeFrame(audioCapture, frame, o.fps, mode.state(), listener, scene.camera.right());
    else
      sound.update(mode.state(), mute, listener, scene.camera.right());
    if (capture && frame == 0)
      scene.warmup(w, h, mode.clock(), 6);
    scene.draw(w, h, mode.clock(), dt);
    if (capture) {
      if (w != o.width || h != o.height)
        throw std::runtime_error("Mining capture drawable size mismatch");
      capturePng(o.capture, frame, w, h);
      if (auto error = glGetError(); error != GL_NO_ERROR)
        throw std::runtime_error("Mining capture GL error " +
                                 std::to_string(error));
    }
    SDL_GL_SwapWindow(display.win);
    if (capture && frame + 1 >= o.frames)
      return 0;
  }
}
} // namespace planet
