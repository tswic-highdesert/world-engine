#pragma once

#include "flight_controls.hpp"
#include "scout_audio.hpp"
#include "scout_blockout.hpp"
#include "scout_camera.hpp"
#include "scout_hud.hpp"
#include "scout_physics.hpp"
#include "scout_scanner.hpp"
#include "scout_vfx.hpp"

#include <SDL3/SDL.h>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>

namespace planet {

class PlanetScoutMode {
  PlanetScene &scene;
  orbital_scout::ScoutConfig config;
  orbital_scout::MothershipController carrierCtrl;
  orbital_scout::MothershipState carrier;
  orbital_scout::ScoutController craft;
  orbital_scout::ScoutCamera cam;
  orbital_scout::SurveyScanner scanner;
  orbital_scout::ScoutBlockoutRenderer blockout;
  orbital_scout::ScoutVfxRenderer vfx;
  orbital_scout::ScoutHudRenderer hud;

  float stickX = 0.f, stickY = 0.f;
  float speedLimiter = 0.65f;
  float lastWaterDepth = 0.f;
  float lastDt = 1.f / 60.f;
  double simTime = 0.0;
  bool autoLevelOn = false;
  bool hudVisible = true;
  bool cruiseThrottleOn = false;
  float cruiseThrottle = 0.f;

  static orbital_scout::ScoutConfig makeConfig() {
    orbital_scout::ScoutConfig c;
    // Match exact approved #3 Crusader Lifting-Body blockout landing geometry:
    // retracted belly clearance = 0.58 m, deployed wheel bottom = 2.05 m, stroke = 0.28 m.
    c.hullBottom = 0.58;
    c.gearLength = 1.47;
    c.strutTravel = 0.28;
    c.gearPoints = {{{0.0, 0.0, -4.55}, {-1.42, 0.0, 1.35}, {1.42, 0.0, 1.35}}};
    return c;
  }

  static orbital_scout::MothershipConfig makeCarrierConfig() {
    orbital_scout::MothershipConfig mc;
    // Anchor directly above Brackwater Reach at 95 km ASL so undocking looks straight down at the fjord.
    mc.anchorDirection = normalized(axis(patchDirection(2350.0, 9900.0)));
    mc.altitude = 95000.0;
    mc.orbiting = false;
    return mc;
  }

  static float watershedWaterDepth(V3 p) {
    const float bank = p.x - watershed::riverX(p.z);
    float depth = 0.f;
    if (std::abs(bank) < 1.12f * watershed::bankWidth(p.z, bank < 0 ? -1.f : 1.f) + 72.f)
      depth = watershed::sillHeight(p.x, p.z) - p.y;
    for (const auto &stream : watershed::streams) {
      const float d = (p.x - watershed::riverX(stream.join)) * stream.side;
      if (d < 0.f || d > stream.length + 480.f)
        continue;
      const float offset = p.z - watershed::creekZ(stream, d);
      const float width = watershed::creekWidth(stream, d);
      if (std::abs(offset) < 1.5f * width ||
          (stream.side > 0 && d >= 3192.f && d <= 10512.f &&
           std::abs(offset - watershed::braidOffset(d)) < 1.03f * width))
        depth = std::max(depth, watershed::creekLevel(stream, d) - p.y);
    }
    return std::max(0.f, depth);
  }

  std::string biomeFor(V3 dir, double altASL) const {
    if (altASL > planet::world.airTopKm * 1000.)
      return "High Orbit";
    if (altASL > 16000.0)
      return "Upper Atmosphere";
    V3 local{};
    const float h = scene.floorAt(dir);
    if (scene.localCoordinates(dir, h, local))
      return "Brackwater Watershed";
    const auto p = scene.globe.province(dir);
    if (h <= 0.f)
      return "Open Ocean";
    if (p.belt > 0.45f)
      return "Rift Highlands";
    if (p.dry > 0.45f)
      return "Glass Dune Sea";
    if (p.wet > 0.45f)
      return "Monsoon Lowlands";
    return "Temperate Uplands";
  }

  orbital_scout::PlanetEnvironmentSample sampleEnvironment(const Axis &pos, double time) {
    orbital_scout::PlanetEnvironmentSample env{};
    const Axis radial = normalized(pos);
    const V3 dir = radial.render();
    const float h = scene.floorAt(dir);
    env.terrainAltitude = h;

    // Local tangent basis for central-difference surface normal.
    const Axis ref = std::abs(radial.y) < 0.9 ? Axis{0, 1, 0} : Axis{1, 0, 0};
    const Axis east = normalized(wedge(ref, radial));
    const Axis north = normalized(wedge(radial, east));
    constexpr double stepM = 2.0;
    const double dAng = stepM / double(radius);
    const float hE = scene.floorAt(normalized(radial + east * dAng).render());
    const float hW = scene.floorAt(normalized(radial - east * dAng).render());
    const float hN = scene.floorAt(normalized(radial + north * dAng).render());
    const float hS = scene.floorAt(normalized(radial - north * dAng).render());
    const double dEdx = (hE - hW) / (2.0 * stepM);
    const double dNdz = (hN - hS) / (2.0 * stepM);
    env.terrainNormal = normalized(radial - east * dEdx - north * dNdz);

    const double altASL = std::sqrt(inner(pos, pos)) - double(radius);
    if (altASL < planet::world.airTopKm * 1000.) {
      const auto sky = scene.weather.currentSkyProbe(pos.render(), time);
      const float windSpeed = (4.5f + 16.f * sky.wetness + 12.f * sky.dustIntensity) * scene.windScale;
      env.windVelocity = (east * 0.78 + north * 0.62) * double(windSpeed);
      env.humidity = std::clamp(0.32f + 0.60f * sky.wetness, 0.f, 1.f);
      env.turbulence = std::clamp(0.10f + 0.55f * sky.wetness + 0.45f * sky.dustIntensity, 0.f, 1.f);
    }

    V3 local{};
    if (auto depth = scene.water.excavatedDepth(radial))
      env.waterDepth = *depth;
    else if (scene.localCoordinates(dir, h, local))
      env.waterDepth = watershedWaterDepth(local);
    else if (h <= 0.f)
      env.waterDepth = -h;
    lastWaterDepth = env.waterDepth;
    return env;
  }

  static orbital_scout::QuatD orientLevel(const Axis &radial, const Axis &forwardHint) {
    const Axis up = normalized(radial);
    Axis fwd = forwardHint - up * inner(forwardHint, up);
    if (inner(fwd, fwd) < 1e-10) {
      const Axis fallback = std::abs(up.z) < 0.85 ? Axis{0, 0, -1} : Axis{1, 0, 0};
      fwd = fallback - up * inner(fallback, up);
    }
    fwd = normalized(fwd);
    const Axis right = normalized(wedge(fwd, up));
    return orbital_scout::QuatD::fromBasis(right, up, fwd);
  }

  void bindSceneHooks() {
    scene.vehicleBrush = [this, touchdown = std::uint32_t{}]() mutable {
      const auto &t = craft.telemetry();
      float pulse = t.touchdownSeq != touchdown ? std::clamp(t.touchdownImpulse, 0.f, 1.f) : 0.f;
      touchdown = t.touchdownSeq;
      return flora::BrushBody{t.position,
                              t.velocity.render(),
                              t.altitudeAGL < 3.f ? 2.4f : 0.f,
                              2.1f,
                              pulse,
                              flora::BodyType::Scout};
    };
    scene.onDrawShadowCasters = [this](const Matrix &lightVP, const Axis &cascadeOrigin) {
      blockout.drawShadow(lightVP, cascadeOrigin, craft.telemetry());
    };
    scene.onDrawOpaque = [this](const RenderFrame &frame, const SkyProbeBindings &sky) {
      const auto &t = craft.telemetry();
      vfx.renderMothership(frame, carrier, 0);
      blockout.drawOpaque(frame, sky, t, cam.mode() == orbital_scout::CameraMode::Cockpit);
    };
    scene.onDrawHdr = [this](const RenderFrame &frame, GLuint sceneDepth) {
      vfx.renderAllEffects(frame, craft.telemetry(), scanner.state(), lastDt, sceneDepth);
    };
    scene.onDrawHud = [this](int w, int h) {
      if (!hudVisible)
        return;
      orbital_scout::ScoutHudInput hi{};
      hi.cameraMode = cam.mode();
      hi.stickX = stickX;
      hi.stickY = stickY;
      hi.speedLimiter = speedLimiter;
      hi.waterDepth = lastWaterDepth;
      hi.time = simTime;
      hud.draw(w, h, craft.telemetry(), cam.pose(), scanner.state(), hi);
    };
  }

  void clearVisualHistory() {
    vfx.clearTrails();
    scene.resetTemporal();
  }

public:
  const char *scenarioName = "Orbital Mothership Bay";

  PlanetScoutMode(PlanetScene &scene, const Options &o)
      : scene(scene),
        config(makeConfig()),
        carrierCtrl(makeCarrierConfig()),
        carrier(carrierCtrl.reset()),
        craft(config),
        scanner([&scene](V3 dir) -> double { return scene.floorAt(dir); }) {
    cam.cockpitEye = axis(orbital_scout::ScoutBlockoutRenderer::cockpitEyeLocal());
    hud.cockpitFrameOverlay(false); // Real 3D #3 canopy ribs replace 2D HUD struts.
    bindSceneHooks();
    enterScenario(o.shot.empty() ? "scout" : o.shot, o.start);
  }

  ~PlanetScoutMode() {
    scene.vehicleBrush = nullptr;
    scene.onDrawShadowCasters = nullptr;
    scene.onDrawOpaque = nullptr;
    scene.onDrawHdr = nullptr;
    scene.onDrawHud = nullptr;
  }

  const orbital_scout::ScoutTelemetry &telemetry() const { return craft.telemetry(); }
  const orbital_scout::SurveyScanState &scanState() const { return scanner.state(); }
  const orbital_scout::CameraPose &cameraPose() const { return cam.pose(); }
  orbital_scout::CameraMode cameraMode() const { return cam.mode(); }
  bool &hudEnabled() { return hudVisible; }
  float &limiter() { return speedLimiter; }
  bool &autoLevel() { return autoLevelOn; }
  float &throttleLever() { return cruiseThrottle; }
  bool &cruiseEnabled() { return cruiseThrottleOn; }

  void cycleCamera() {
    cam.cycleMode();
    scene.resetTemporal();
  }

  void triggerScan() { scanner.triggerPing(craft.telemetry()); }

  void enterScenario(const std::string &shot, double time) {
    simTime = time;
    stickX = stickY = 0.f;
    cruiseThrottle = 0.f;
    cruiseThrottleOn = false;
    carrier = carrierCtrl.reset();
    auto floorFn = [this](V3 d) -> double { return scene.floorAt(d); };

    if (shot == "scout-orbit") {
      scenarioName = "High Orbit — Mothership Departure";
      const Axis port = orbital_scout::dockingPortWorldPos(carrier);
      const Axis up = carrier.orientation.up();
      const Axis fwd = carrier.orientation.forward();
      const Axis right = carrier.orientation.right();
      // Frame both the 180 m Orbital Mothership ahead-above and the glowing planet limb below!
      const Axis startPos = port - up * 34.0 - fwd * 140.0 + right * 48.0;
      const Axis lookAhead = normalized(fwd * 0.94 - right * 0.22 - up * 0.14);
      const Axis rAxis = normalized(wedge(lookAhead, up));
      const Axis uAxis = normalized(wedge(rAxis, lookAhead));
      const orbital_scout::QuatD q =
          (orbital_scout::QuatD::fromBasis(rAxis, uAxis, lookAhead) *
           orbital_scout::QuatD::fromAxisAngle({0, 0, 1}, -0.22))
              .normalized();
      craft.resetInFlight(startPos, q, q.forward() * 95.0, true);
      speedLimiter = 0.78f;
      cam.setMode(orbital_scout::CameraMode::Chase);
      orbital_scout::ScoutInput kick{};
      kick.surge = 1.0f;
      kick.boost = true;
      kick.speedLimiter = speedLimiter;
      for (int i = 0; i < 8; ++i)
        step(1.0 / 60.0, kick, {});
    } else if (shot == "scout-reentry") {
      scenarioName = "Atmospheric Reentry — Closed Delta";
      const Axis dir = normalized(axis(patchDirection(-3400.0, 21000.0)));
      const Axis pos = dir * (double(radius) + 27500.0);
      const Axis targetDir = normalized(axis(patchDirection(1800.0, 5000.0)));
      const Axis tangentFwd = normalized(targetDir - dir * inner(targetDir, dir));
      const Axis diveDir = normalized(tangentFwd * 0.90 - dir * 0.436);
      const Axis right = normalized(wedge(diveDir, dir));
      const Axis up = normalized(wedge(right, diveDir));
      const orbital_scout::QuatD q = orbital_scout::QuatD::fromBasis(right, up, diveDir);
      craft.resetInFlight(pos, q, diveDir * 2350.0, false);
      speedLimiter = 0.90f;
      cam.setMode(orbital_scout::CameraMode::Chase);
      // Warm up plasma bow-shock & aerodynamic heating for 2.2 seconds of hypersonic plunge.
      orbital_scout::ScoutInput dive{};
      dive.surge = 0.5f;
      dive.boost = true;
      dive.speedLimiter = speedLimiter;
      for (int i = 0; i < 130; ++i)
        step(1.0 / 60.0, dive, {});
    } else if (shot == "scout-canyon" || shot == "scout-cockpit") {
      scenarioName = shot == "scout-cockpit" ? "Brackwater Fjord — Cockpit" : "Brackwater Fjord — X-Wing Scouting";
      const Axis dir = normalized(axis(patchDirection(200.0, 4200.0)));
      const float groundH = scene.floorAt(dir.render());
      const Axis pos = dir * (double(radius) + double(groundH) + 340.0);
      const Axis lookTarget = normalized(axis(patchDirection(1400.0, -2800.0)));
      const Axis fwd = normalized(lookTarget - dir * inner(lookTarget, dir));
      orbital_scout::QuatD q = orientLevel(dir, fwd);
      // Subtle dramatic banking carve over the fjord.
      q = (q * orbital_scout::QuatD::fromAxisAngle({0, 0, 1}, -0.34)).normalized();
      craft.resetInFlight(pos, q, fwd * 205.0, true);
      speedLimiter = 0.92f;
      cam.setMode(shot == "scout-cockpit" ? orbital_scout::CameraMode::Cockpit
                                          : orbital_scout::CameraMode::Chase);
      orbital_scout::ScoutInput fly{};
      fly.surge = 1.0f;
      fly.speedLimiter = speedLimiter;
      for (int i = 0; i < 30; ++i)
        step(1.0 / 60.0, fly, {});
      if (shot == "scout-cockpit")
        scanner.triggerPing(craft.telemetry());
      for (int i = 0; i < 20; ++i)
        step(1.0 / 60.0, fly, {});
    } else if (shot == "scout-landed") {
      scenarioName = "Brackwater Terrace — Landed";
      const Axis dir = normalized(axis(patchDirection(-1273.5, -3305.0)));
      const auto env = sampleEnvironment(dir * (double(radius) + 50.0), time);
      const Axis surfacePos = dir * (double(radius) + double(env.terrainAltitude));
      const Axis heading = normalized(axis(patchDirection(-1100.0, -2200.0)) - dir * inner(axis(patchDirection(-1100.0, -2200.0)), dir));
      craft.resetLanded(surfacePos, env.terrainNormal, heading);
      speedLimiter = 0.45f;
      cam.setMode(orbital_scout::CameraMode::OrbitInspect);
      orbital_scout::ScoutCameraInput inspect{};
      inspect.yawDelta = 0.35;
      inspect.pitchDelta = -0.08;
      inspect.zoomStops = -1.5;
      for (int i = 0; i < 12; ++i)
        step(1.0 / 60.0, {}, i == 0 ? inspect : orbital_scout::ScoutCameraInput{});
    } else if (shot == "scout-monsoon") {
      scenarioName = "Monsoon Lowlands — Tide Gate";
      const V3 centre = planet::jungleRegion();
      const V3 east = unit(cross({0, 0, 1}, centre));
      const V3 north = cross(centre, east);
      const V3 spot = unit(centre + east * (planet::tideGateRun.east / radius) +
                           north * (planet::tideGateRun.north / radius));
      const Axis dir = normalized(axis(spot));
      const float groundH = scene.floorAt(spot);
      const Axis pos = dir * (double(radius) + double(std::max(0.f, groundH)) + 280.0);
      const orbital_scout::QuatD q = orientLevel(dir, normalized(axis(north)));
      craft.resetInFlight(pos, q, q.forward() * 190.0, true);
      speedLimiter = 0.70f;
      cam.setMode(orbital_scout::CameraMode::Chase);
    } else if (shot == "scout-dunes") {
      scenarioName = "Glass Dune Sea — High-Speed Survey";
      const V3 centre = planet::desertRegion();
      const V3 east = unit(cross({0, 0, 1}, centre));
      const Axis dir = normalized(axis(centre));
      const float groundH = scene.floorAt(centre);
      const Axis pos = dir * (double(radius) + double(groundH) + 420.0);
      const orbital_scout::QuatD q = orientLevel(dir, normalized(axis(east)));
      craft.resetInFlight(pos, q, q.forward() * 260.0, false);
      speedLimiter = 0.80f;
      cam.setMode(orbital_scout::CameraMode::Chase);
    } else {
      // Default "scout": docked inside the Orbital Mothership 95 km above Brackwater Reach!
      scenarioName = "Orbital Mothership Bay — Press U to Undock";
      craft.resetDocked(carrier);
      speedLimiter = 0.65f;
      cam.setMode(orbital_scout::CameraMode::Chase);
      step(1.0 / 60.0, {}, {});
    }

    cam.update(0.0, craft.telemetry(), {}, floorFn);
    clearVisualHistory();
  }

  void step(double dt, orbital_scout::ScoutInput in,
            const orbital_scout::ScoutCameraInput &camIn) {
    lastDt = float(std::clamp(dt, 0.0, 0.1));
    simTime += dt;

    carrierCtrl.update(dt, carrier);
    const auto env = sampleEnvironment(craft.telemetry().position, simTime);
    if (in.triggerScan)
      scanner.triggerPing(craft.telemetry());
    in.autoLevel = in.autoLevel || autoLevelOn;
    if (cruiseThrottleOn && std::abs(in.surge) < 0.05f)
      in.throttle = cruiseThrottle;

    craft.step(dt, in, env, carrier);

    const auto &t = craft.telemetry();
    const V3 radialDir = normalized(t.position).render();
    scanner.update(dt, t, biomeFor(radialDir, double(t.altitudeASL)));

    // Low-altitude engine/VTOL downwash disturbs the real shallow-water fluid grid!
    if (env.waterDepth > 0.05f && t.altitudeAGL < 38.f) {
      const float proximity = 1.f - std::clamp(t.altitudeAGL / 38.f, 0.f, 1.f);
      const float thrust = std::max(t.vtolThrottle * t.vtolDeploy, 0.45f * t.mainThrottle);
      if (thrust * proximity > 0.06f) {
        scene.water.addImpulse(radialDir, 5.5f + 4.f * proximity,
                               std::clamp(3.2f * thrust * proximity, 0.3f, 2.8f));
      }
    }

    cam.update(dt, t, camIn, [this](V3 d) -> double { return scene.floorAt(d); });
    stickX = std::clamp(in.yaw, -1.f, 1.f);
    stickY = std::clamp(in.pitch, -1.f, 1.f);
  }

  RenderFrame renderCamera() const {
    const auto &p = cam.pose();
    RenderFrame ov{};
    ov.eyeD = p.eyeD;
    ov.eye = p.eyeD.render();
    ov.forward = p.forward;
    ov.right = p.right;
    ov.up = p.up;
    ov.fov = p.fovRad;
    ov.nearZ = cam.mode() == orbital_scout::CameraMode::Cockpit ? 0.18f : 0.30f;
    return ov;
  }
};

inline const char *regimeLabel(orbital_scout::FlightRegime r) {
  switch (r) {
  case orbital_scout::FlightRegime::Docked: return "DOCKED";
  case orbital_scout::FlightRegime::Orbital: return "ORBIT";
  case orbital_scout::FlightRegime::Reentry: return "REENTRY";
  case orbital_scout::FlightRegime::Atmospheric: return "ATMO";
  case orbital_scout::FlightRegime::HoverVTOL: return "VTOL";
  case orbital_scout::FlightRegime::Landed: return "LANDED";
  }
  return "FLIGHT";
}

inline int runPlanetScoutMode(Options o, Display &display) {
  PlanetScene scene(o.overlay, o.manifest.masterSeed, configuredMoons(o), o.outposts);
  o.start = float(scene.phaseTime(o.start, o.tidePhase));
  scene.skeletonDebug=o.skeletonDebug;
  const bool capture = !o.capture.empty();
  scene.offline = capture;
  if (!capture) scene.openTerrainSave(o.terrainSaveKey);
  scene.windScale = std::max(0.f, o.wind);
  scene.post.bloomOn = o.bloom;
  auto floorFn = [&](V3 dir) { return scene.floorAt(dir); };
  if (!o.propsManifest.empty())
    scene.props.loadManifest(o.propsManifest, floorFn);
  else if (fs::exists("assets/world-props.json"))
    scene.props.loadManifest("assets/world-props.json", floorFn);

  PlanetScoutMode mode(scene, o);
  orbital_scout::ScoutAudioDevice audio;
  cliff_flight::Controls gamepad;
  if (capture) {
    fs::create_directories(o.capture);
  } else {
    audio.open();
    gamepad.open();
  }

  const std::array<int, 4> rates{1, 30, 300, 0};
  int rate = 0, frame = 0;
  bool muted = false;
  bool mouseStickActive = false;
  float vstickX = 0.f, vstickY = 0.f;
  double time = o.start, nextTitle = 0.0;
  PlaytestRuntime playtest;
  playtest.open(o, display, scene);
  std::string currentScoutShot = o.shot;
  auto scoutPlaytestState = [&](const RenderFrame *cam = nullptr) {
    return scene.buildPlaytestState(
        currentScoutShot, currentScoutShot, "Scout", time,
        double(mode.telemetry().speed), cam);
  };
  Uint64 last = SDL_GetTicksNS();

  while (true) {
    orbital_scout::ScoutInput in{};
    orbital_scout::ScoutCameraInput camIn{};
    bool cycleCam = false;
    bool rmbHeld = (SDL_GetMouseState(nullptr, nullptr) & SDL_BUTTON_RMASK) != 0;

    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      if (event.type == SDL_EVENT_QUIT ||
          (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_ESCAPE))
        return 0;
      if (playtest.active() && event.type == SDL_EVENT_KEY_DOWN &&
          !event.key.repeat && event.key.key == SDLK_GRAVE) {
        const auto camNow = mode.renderCamera();
        playtest.toggleVoice(scene, scoutPlaytestState(&camNow));
        continue;
      }
      if (capture)
        continue;
      if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat) {
        const auto k = event.key.key;
        if (event.key.key == SDLK_F)
          scene.orbitalKey(event.key.mod & SDL_KMOD_SHIFT);
        auto jumpScout = [&](const char *s) {
          currentScoutShot = s;
          mode.enterScenario(s, time);
          if (playtest.active()) {
            const auto camNow = mode.renderCamera();
            playtest.recordEvent("teleport", scoutPlaytestState(&camNow), s);
          }
        };
        if (k == SDLK_F1 || k == SDLK_1)
          jumpScout(k == SDLK_1 ? "scout-orbit" : "scout");
        else if (k == SDLK_F2 || k == SDLK_2)
          jumpScout("scout-reentry");
        else if (k == SDLK_F3 || k == SDLK_3)
          jumpScout("scout-canyon");
        else if (k == SDLK_F4 || k == SDLK_4)
          jumpScout("scout-landed");
        else if (k == SDLK_F5 || k == SDLK_5)
          jumpScout("scout-monsoon");
        else if (k == SDLK_F6 || k == SDLK_6)
          jumpScout("scout-dunes");
        else if (k == SDLK_C)
          cycleCam = true;
        else if (k == SDLK_K) scene.skeletonDebug=!scene.skeletonDebug;
        else if (k == SDLK_V)
          in.toggleSFoils = true;
        else if (k == SDLK_J)
          in.toggleVtol = true;
        else if (k == SDLK_N)
          in.toggleGear = true;
        else if (k == SDLK_Z || k == SDLK_CAPSLOCK)
          in.toggleCoupled = true;
        else if (k == SDLK_U || k == SDLK_RETURN)
          in.toggleUndock = true;
        else if (k == SDLK_TAB)
          in.triggerScan = true;
        else if (k == SDLK_L)
          mode.autoLevel() = !mode.autoLevel();
        else if (k == SDLK_H)
          mode.hudEnabled() = !mode.hudEnabled();
        else if (k == SDLK_R) {
          mode.cruiseEnabled() = !mode.cruiseEnabled();
          mode.throttleLever() = mode.cruiseEnabled() ? 0.65f : 0.f;
        } else if (k == SDLK_M) {
          muted = !muted;
          audio.setMuted(muted);
        } else if (k == SDLK_T)
          rate = (rate + 1) % int(rates.size());
        else if (k == SDLK_G) {
          scene.post.temporalOn = !scene.post.temporalOn;
          scene.resetTemporal();
        } else if (k == SDLK_B)
          scene.post.bloomOn = !scene.post.bloomOn;
        else if (k == SDLK_BACKSPACE) {
          vstickX = vstickY = 0.f;
          mode.cruiseEnabled() = false;
          mode.throttleLever() = 0.f;
        }
        nextTitle = 0.0;
      } else if (event.type == SDL_EVENT_GAMEPAD_ADDED) {
        gamepad.open();
      } else if (event.type == SDL_EVENT_GAMEPAD_REMOVED) {
        gamepad.disconnected(event.gdevice.which);
      } else if (event.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN && gamepad.pad &&
                 event.gbutton.which == SDL_GetGamepadID(gamepad.pad)) {
        if (event.gbutton.button == SDL_GAMEPAD_BUTTON_NORTH)
          cycleCam = true;
        else if (event.gbutton.button == SDL_GAMEPAD_BUTTON_EAST)
          in.toggleSFoils = true;
        else if (event.gbutton.button == SDL_GAMEPAD_BUTTON_WEST)
          in.toggleGear = true;
        else if (event.gbutton.button == SDL_GAMEPAD_BUTTON_SOUTH)
          in.toggleUndock = true;
        else if (event.gbutton.button == SDL_GAMEPAD_BUTTON_DPAD_UP)
          in.triggerScan = true;
        else if (event.gbutton.button == SDL_GAMEPAD_BUTTON_DPAD_DOWN)
          in.toggleVtol = true;
        else if (event.gbutton.button == SDL_GAMEPAD_BUTTON_DPAD_LEFT)
          in.toggleCoupled = true;
      } else if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN &&
                 event.button.button == SDL_BUTTON_LEFT) {
        if (mode.cameraMode() != orbital_scout::CameraMode::OrbitInspect) {
          mouseStickActive = !mouseStickActive;
          SDL_SetWindowRelativeMouseMode(display.win, mouseStickActive);
          vstickX = vstickY = 0.f;
        }
      } else if (event.type == SDL_EVENT_MOUSE_MOTION) {
        const bool orbitMode = mode.cameraMode() == orbital_scout::CameraMode::OrbitInspect;
        const bool freeLook = rmbHeld || (SDL_GetModState() & SDL_KMOD_ALT) != 0;
        if (orbitMode) {
          if (event.motion.state & (SDL_BUTTON_LMASK | SDL_BUTTON_RMASK)) {
            camIn.yawDelta += event.motion.xrel * 0.0045;
            camIn.pitchDelta -= event.motion.yrel * 0.0045;
            camIn.freeLook = true;
          }
        } else if (freeLook) {
          camIn.yawDelta += event.motion.xrel * 0.0038;
          camIn.pitchDelta -= event.motion.yrel * 0.0038;
          camIn.freeLook = true;
        } else if (mouseStickActive || (event.motion.state & SDL_BUTTON_LMASK)) {
          // Virtual joystick steering (Star Citizen VJoy feel)
          vstickX = std::clamp(vstickX + event.motion.xrel * 0.0044f, -1.f, 1.f);
          vstickY = std::clamp(vstickY - event.motion.yrel * 0.0044f, -1.f, 1.f);
        }
      } else if (event.type == SDL_EVENT_MOUSE_WHEEL) {
        const float delta =
            float(event.wheel.direction == SDL_MOUSEWHEEL_FLIPPED ? -event.wheel.y : event.wheel.y);
        if (mode.cameraMode() == orbital_scout::CameraMode::OrbitInspect) {
          camIn.zoomStops -= delta;
        } else {
          mode.limiter() = std::clamp(mode.limiter() + delta * 0.05f, 0.05f, 1.f);
        }
      } else if (event.type == SDL_EVENT_WINDOW_FOCUS_LOST) {
        mouseStickActive = false;
        SDL_SetWindowRelativeMouseMode(display.win, false);
        vstickX = vstickY = 0.f;
      }
    }

    if (cycleCam) {
      mode.cycleCamera();
      if (mode.cameraMode() == orbital_scout::CameraMode::OrbitInspect && mouseStickActive) {
        mouseStickActive = false;
        SDL_SetWindowRelativeMouseMode(display.win, false);
      }
    }

    const Uint64 now = SDL_GetTicksNS();
    const double dt = capture ? (1.0 / std::max(1, o.fps))
                              : std::min(0.05, double(now - last) * 1e-9);
    last = now;

    if (!capture) {
      const bool *keys = SDL_GetKeyboardState(nullptr);
      camIn.freeLook = camIn.freeLook || rmbHeld || (keys[SDL_SCANCODE_LALT] || keys[SDL_SCANCODE_RALT]);

      in.surge = float(keys[SDL_SCANCODE_W]) - float(keys[SDL_SCANCODE_S]);
      in.strafe = float(keys[SDL_SCANCODE_D]) - float(keys[SDL_SCANCODE_A]);
      in.heave = float(keys[SDL_SCANCODE_SPACE]) - float(keys[SDL_SCANCODE_LCTRL] || keys[SDL_SCANCODE_RCTRL]);
      in.roll = float(keys[SDL_SCANCODE_E]) - float(keys[SDL_SCANCODE_Q]);
      in.pitch = float(keys[SDL_SCANCODE_DOWN]) - float(keys[SDL_SCANCODE_UP]);
      in.yaw = float(keys[SDL_SCANCODE_RIGHT]) - float(keys[SDL_SCANCODE_LEFT]);
      in.boost = keys[SDL_SCANCODE_LSHIFT] || keys[SDL_SCANCODE_RSHIFT];
      in.spacebrake = keys[SDL_SCANCODE_X];
      in.speedLimiter = mode.limiter();

      // Apply virtual stick with tiny center deadzone and gentle spring recenter when unlocked.
      auto deadzone = [](float v, float dz) {
        const float a = std::abs(v);
        return a <= dz ? 0.f : std::copysign((a - dz) / (1.f - dz), v);
      };
      const float sx = deadzone(vstickX, 0.025f);
      const float sy = deadzone(vstickY, 0.025f);
      const auto &curT = mode.telemetry();
      // In dense atmospheric forward flight (non-VTOL), mouse X drives coordinated
      // bank-to-turn (roll + light rudder) so the craft carves turns on its wings
      // instead of flat-skidding like a space turret. Q/E still gives direct roll.
      const float bankBlend =
          (curT.vtolDeploy < 0.25f && curT.regime != orbital_scout::FlightRegime::Landed &&
           curT.regime != orbital_scout::FlightRegime::Docked)
              ? std::clamp((curT.airDensity - 0.05f) / 0.20f, 0.f, 1.f) *
                    std::clamp((curT.speed - 45.f) / 55.f, 0.f, 1.f)
              : 0.f;
      in.yaw = std::clamp(in.yaw + sx * (1.f - 0.72f * bankBlend), -1.f, 1.f);
      in.roll = std::clamp(in.roll + sx * (0.85f * bankBlend), -1.f, 1.f);
      in.pitch = std::clamp(in.pitch + sy, -1.f, 1.f);
      if (!mouseStickActive) {
        const float decay = std::exp(-6.f * float(dt));
        vstickX *= decay;
        vstickY *= decay;
      }

      if (gamepad.pad) {
        auto gaxis = [&](SDL_GamepadAxis ax) {
          const float v = SDL_GetGamepadAxis(gamepad.pad, ax) / 32767.f;
          return std::copysign(std::clamp((std::abs(v) - 0.14f) / 0.86f, 0.f, 1.f), v);
        };
        in.yaw = std::clamp(in.yaw + gaxis(SDL_GAMEPAD_AXIS_RIGHTX), -1.f, 1.f);
        in.pitch = std::clamp(in.pitch - gaxis(SDL_GAMEPAD_AXIS_RIGHTY), -1.f, 1.f);
        in.strafe = std::clamp(in.strafe + gaxis(SDL_GAMEPAD_AXIS_LEFTX), -1.f, 1.f);
        in.surge = std::clamp(in.surge - gaxis(SDL_GAMEPAD_AXIS_LEFTY), -1.f, 1.f);
        in.heave = std::clamp(in.heave + gaxis(SDL_GAMEPAD_AXIS_RIGHT_TRIGGER) -
                                  gaxis(SDL_GAMEPAD_AXIS_LEFT_TRIGGER),
                              -1.f, 1.f);
        in.boost |= SDL_GetGamepadButton(gamepad.pad, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER);
        in.spacebrake |= SDL_GetGamepadButton(gamepad.pad, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER);
      }

      mode.step(dt, in, camIn);
      time += dt * rates[rate];
      audio.update(mode.telemetry(), mode.scanState());

      const double wall = double(now) * 1e-9;
      if (wall >= nextTitle) {
        const auto &t = mode.telemetry();
        std::ostringstream title;
        title << mode.scenarioName << " | " << regimeLabel(t.regime) << " | "
              << (t.coupled ? "CPL" : "DECPL") << " | "
              << (t.sFoilsTarget ? "X-FOILS" : "DELTA") << " | ";
        if (t.speed >= 1000.f)
          title << std::fixed << std::setprecision(2) << (t.speed / 1000.f) << " km/s";
        else
          title << std::lround(t.speed) << " m/s";
        title << " | ";
        if (t.altitudeASL >= 5000.f)
          title << std::fixed << std::setprecision(1) << (t.altitudeASL / 1000.f) << " km ASL";
        else
          title << std::lround(t.altitudeAGL) << " m AGL";
        title << " | U undock  K S-foils  J VTOL  N gear  Z coupled  Tab scan  C cam  LMB stick  F1-F6 scenes";
        title << "  |  F orbital strike   Shift+F " << mining::tools[scene.strikePower].name;
        SDL_SetWindowTitle(display.win, title.str().c_str());
        nextTitle = wall + 0.20;
      }
    } else {
      if (frame > 0) {
        orbital_scout::ScoutInput hold{};
        hold.speedLimiter = mode.limiter();
        if (o.shot == "scout-canyon" || o.shot == "scout-cockpit")
          hold.surge = 0.8f;
        else if (o.shot == "scout-reentry") {
          hold.surge = 0.5f;
          hold.boost = true;
        }
        mode.step(dt, hold, {});
        time += dt;
      }
    }

    int w = 0, h = 0;
    SDL_GetWindowSizeInPixels(display.win, &w, &h);
    if (w <= 0 || h <= 0) {
      SDL_Delay(20);
      continue;
    }

    const auto camOv = mode.renderCamera();
    if (!capture)
      scene.stepOrbitalStrike(dt, SDL_GetKeyboardState(nullptr)[SDL_SCANCODE_F], muted, true, &camOv);
    if (capture && frame == 0)
      scene.warmup(w, h, time, 10, &camOv);
    if (playtest.active())
      playtest.syncHud(scene, dt);
    const auto cpuDrawStart = std::chrono::steady_clock::now();
    scene.draw(w, h, time, dt, &camOv);
    const double drawCpuMs = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - cpuDrawStart)
                                 .count();
    if (playtest.active()) {
      playtest.recordFrame(scene.buildPlaytestFrameMetrics(drawCpuMs, dt),
                           scoutPlaytestState(&camOv));
    }

    if (capture)
      capturePng(o.capture, frame, w, h);
    SDL_GL_SwapWindow(display.win);
    if ((capture || (playtest.active() && o.framesExplicit)) &&
        ++frame >= o.frames) {
      playtest.finish(&scene);
      return 0;
    }
  }
}

} // namespace planet
