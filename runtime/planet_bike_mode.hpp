#pragma once

#include "bike_physics.hpp"
#include "flight_controls.hpp"

namespace planet {

class PlanetGroundMode {
protected:
  explicit PlanetGroundMode(PlanetScene &world) : scene(world) {}
  PlanetScene &scene;
  survey_bike::PlanetTangentFrame tangent;
  SolidObstacleField groundObstacles;
  V3 obstacleCenter{1e9f, 0.f, 1e9f};
  uint64_t obstacleTerrainRev = ~uint64_t(0), obstacleOutpostRev = ~uint64_t(0);

  void refreshObstacles(V3 localPos, bool force = false) {
    const uint64_t tRev = scene.voxels.revision();
    const uint64_t oRev = scene.globe.field().outpostChanges().revision;
    const float moved = std::hypot(localPos.x - obstacleCenter.x, localPos.z - obstacleCenter.z);
    if (!force && moved < 12.f && tRev == obstacleTerrainRev && oRev == obstacleOutpostRev)
      return;
    obstacleCenter = {localPos.x, 0.f, localPos.z};
    obstacleTerrainRev = tRev;
    obstacleOutpostRev = oRev;
    const Axis dir = tangent.toPlanet({localPos.x, 0.f, localPos.z}).dir;
    const auto originBasis = tangent.tangentBasis({});
    auto toLocalPt = [&](Axis planetPt) -> V3 {
      const double len = std::sqrt(inner(planetPt, planetPt));
      const Axis n = len > 1e-9 ? planetPt * (1. / len) : Axis{0, 1, 0};
      return tangent.toLocal({n, len - double(radius)});
    };
    auto toLocalVec = [&](V3 v) -> V3 { return originBasis.toLocal(axis(v)); };
    jungle::buildSolidObstacles(scene.globe.field(), scene.wildlifeSites, dir, 48.,
                                toLocalPt, toLocalVec, groundObstacles, &scene.voxels);
  }

  // A gently graded stretch of the Brackwater terrace upstream of the grove.
  static constexpr float shoreX = -1273.5f, shoreZ = -3305.f;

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

  survey_bike::TerrainSample sampleAt(float x, float z, double refAlt) const {
    auto dirAt = [&](float px, float pz) {
      return tangent.toPlanet({px, 0, pz}).dir;
    };
    constexpr float step = .50f;
    const Axis dir = dirAt(x, z);
    const auto col = scene.columnAt(dir, refAlt);
    const float h = float(col.floor);
    const float ceiling = std::isfinite(col.ceiling) ? float(col.ceiling) : 1e9f;
    const double neighborRef = col.edited && std::isfinite(col.ceiling)
                                   ? std::min(refAlt, col.ceiling - .15)
                                   : refAlt;
    const float l = scene.floorAt(dirAt(x - step, z), neighborRef);
    const float r = scene.floorAt(dirAt(x + step, z), neighborRef);
    const float b = scene.floorAt(dirAt(x, z - step), neighborRef);
    const float f = scene.floorAt(dirAt(x, z + step), neighborRef);
    const V3 normal = unit({l - r, 2.f * step, b - f});
    const auto province = scene.globe.province(dir.render());
    V3 local;
    const bool inWatershed = scene.localCoordinates(dir, h, local);
    float depth = 0.f;
    if (col.edited && std::isfinite(col.ceiling) && refAlt < col.ceiling) {
      depth = scene.waterDepthAt(dir, h, refAlt);
    } else if (auto exc = scene.water.excavatedDepth(dir)) {
      depth = *exc > .018f ? *exc : 0.f;
    } else {
      depth = inWatershed ? watershedWaterDepth(local)
                          : std::max(0.f, float(scene.tideOffset(dir, scene.drawnTime)) - h);
    }

    // Wet alluvium, loose sand and exposed rock each affect tyre load differently.
    const float slope = 1.f - normal.y;
    const float rock = std::clamp(.68f * province.belt + 4.f * slope, 0.f, 1.f);
    const float sand = province.dry * (1.f - rock);
    const float shoreMoisture = inWatershed
        ? .8f * (1.f - watershed::ramp(.10f, 2.6f, h - watershed::level(local.z))) : 0.f;
    const float mud = std::clamp(std::max(shoreMoisture, .64f * province.wet) *
                                 (1.f - rock), 0.f, 1.f);
    const float curvature = std::abs(l + r - 2.f * h) + std::abs(b + f - 2.f * h);
    const float grip = .96f + .13f * rock - .27f * sand - .35f * mud;
    const float drag = .03f + .16f * sand + .21f * mud + .05f * rock;
    const float roughness = std::clamp(.13f + .43f * rock + 1.3f * curvature - .08f * sand, 0.f, 1.f);
    return {h, normal, grip, drag, depth, roughness, ceiling};
  }

  survey_bike::TerrainSample sample(float x, float z) const {
    return sampleAt(x, z, scene.hasLastView ? scene.lastViewAltitude : scene.camera.altitude);
  }

  static float rebaseRadius() { return std::min(2000.f, .0035f * radius); }

  // Flight bookmarks may sit above open water or a cliff. Find a dry landing
  // nearby and keep the bookmark bearing when projecting it onto the ground.
  void placeChart(Axis direction, Axis bearing, bool findGround) {
    tangent.place(direction, bearing);
    if (findGround) {
      const auto start = sample(0, 0);
      auto cost = [](const survey_bike::TerrainSample &ground) {
        return 4.f * ground.waterDepth + 6.f * (1.f - ground.normal.y);
      };
      float bestCost = cost(start);
      V3 best{};
      for (float distance : {6.f, 24.f, 96.f, 384.f, 1536.f, 6144.f, 14000.f}) {
        if (bestCost < .12f)
          break;
        for (int i = 0; i < 12; ++i) {
          const float angle = i * float(pi / 6.);
          V3 p{distance * std::cos(angle), 0, distance * std::sin(angle)};
          const float score = cost(sample(p.x, p.z));
          if (score < bestCost) {
            best = p;
            bestCost = score;
          }
        }
      }
      auto basis = tangent.tangentBasis(best);
      tangent.place(basis.up, basis.forward);
    }
  }

  std::array<float, 3> wheelDisturbAccum_{};

  void emitBikeWheelDisturbance(const survey_bike::BikeState &b, float dt) {
    if (!scene.microDisturbance.enabled || dt <= 0.f)
      return;
    const float spd = std::abs(b.speed);
    const bool hardLand = b.lastImpactGs > 0.75f;
    for (size_t i = 0; i < b.wheels.size(); ++i) {
      const auto &w = b.wheels[i];
      if (!w.grounded) {
        wheelDisturbAccum_[i] = 0.f;
        continue;
      }
      const float slip = std::abs(w.slipRatio);
      const bool skidding = slip > 0.20f && spd > 1.2f;
      const float rateHz = skidding ? (14.f + 16.f * std::min(1.f, slip))
                         : hardLand ? 20.f
                         : spd > 1.4f ? std::clamp(spd * 1.4f, 2.f, 13.f)
                                      : 0.f;
      if (rateHz <= 0.f)
        continue;
      wheelDisturbAccum_[i] += dt * rateHz;
      if (wheelDisturbAccum_[i] >= 1.f) {
        wheelDisturbAccum_[i] = std::fmod(wheelDisturbAccum_[i], 1.f);
        const auto basis = tangent.tangentBasis(w.contactPoint);
        const Axis posD = basis.up * (double(radius) + double(w.contactPoint.y));
        const V3 velW = basis.toWorld(b.velocity).render();
        const auto kind = hardLand ? micro_disturbance::ContactKind::Landing
                        : skidding ? micro_disturbance::ContactKind::WheelSkid
                                   : micro_disturbance::ContactKind::WheelRoll;
        const float imp = std::clamp(
            0.42f + 0.06f * spd + (skidding ? 0.55f * slip : 0.f) +
                (hardLand ? 0.35f * std::min(2.f, b.lastImpactGs) : 0.f),
            0.35f, 1.75f);
        scene.emitMicroContact(posD, velW, kind, imp);
      }
    }
  }

  void setTransform(PropInstance &prop, V3 origin, const survey_bike::BikeBasis &body) const {
    const auto basis = tangent.tangentBasis(origin);
    prop.customAnchorD = basis.up * (double(radius) + origin.y);
    prop.customRight = basis.toWorld(body.left).render();
    prop.customUp = basis.toWorld(body.up).render();
    prop.customForward = basis.toWorld(body.forward).render();
    prop.dir = basis.up.render();
    prop.altitude = origin.y;
  }
};

class PlanetBikeMode : public PlanetGroundMode {
  PropInstance &prop;
  void place(Axis direction, Axis bearing, bool findGround, float yaw = 0.f) {
    placeChart(direction, bearing, findGround);
    bike.obstacles = &groundObstacles;
    refreshObstacles({0, 0, 0}, true);
    bike.park({0, sample(0, 0).height, 0}, yaw, terrain);
    scene.resetTemporal();
  }

public:
  survey_bike::BikeState bike;
  const survey_bike::TerrainQueryFn terrain = [this](float x, float z) {
    return sampleAt(x, z, double(bike.position.y) + .15);
  };
  const char *location = "Brackwater Reach";
  int originShifts = 0;
  bool headlampEnabled = true;

  PlanetBikeMode(PlanetScene &scene, const Options &o)
      : PlanetGroundMode(scene),
        prop(scene.props.place(o.prop.empty() ? fs::path("out/cooked/survey-bike-tilter-rigged.pbrbin") : o.prop,
                               patchDirection(shoreX, shoreZ),
                               [&scene](V3 dir) { return scene.floorAt(dir); },
                               0.f, 1.f, 0.f, false, false)) {
    if (!bike.configureRig(prop.asset->pkg))
      throw std::runtime_error("Bike asset requires a compatible survey bike rig");
    prop.useCustomTransform = true;
    prop.windSway = false;
    scene.vehicleBrush = [this] {
      auto basis = tangent.tangentBasis(bike.position);
      double agl = bike.position.y - this->scene.floorAt(basis.up);
      return flora::BrushBody{basis.up * (double(radius) + bike.position.y),
                              basis.toWorld(bike.velocity).render(),
                              agl < 3. ? .76f : 0.f,
                              1.4f,
                              std::clamp(bike.lastImpactGs * .18f, 0.f, 1.f),
                              flora::BodyType::Bike};
    };
    if (o.shot == "bike-traverse-demo") {
      // Stage on sloped terrain just before the level-1 u=0 tile seam and
      // 1982 m from the chart anchor so a single short ride crosses both a
      // terrain tile boundary and a floating-origin shift at speed.
      location = "Brackwater Ridge";
      const float seamZ = -2000.f;
      placeChart(normalized({-2002.f, radius, seamZ}), {1, 0, 0}, false);
      const V3 start{0.f, sample(0.f, 1982.f).height, 1982.f};
      bike.obstacles = &groundObstacles;
      refreshObstacles(start, true);
      bike.park(start, survey_bike::detail::degrees(o.propYaw), terrain);
      scene.resetTemporal();
    } else if (o.shot == "bike-jungle-collision") {
      location = "Monsoon Jungle Floor";
      const auto region = jungle::Chart::regional();
      const auto patch = jungle::Chart::patch(region.at(260., 4800.), 1.174);
      placeChart(patch.up, patch.ahead, false);
      const V3 start{-2.8f, sample(-2.8f, 2.2f).height, 2.2f};
      bike.obstacles = &groundObstacles;
      refreshObstacles(start, true);
      bike.park(start, -0.14f, terrain);
      scene.resetTemporal();
    } else {
      place(normalized({shoreX, radius, shoreZ}), {.134, 0, 1}, false,
            survey_bike::detail::degrees(o.propYaw));
    }
  }

  ~PlanetBikeMode() { scene.vehicleBrush = nullptr; }

  const survey_bike::PlanetTangentFrame &tangentFrame() const { return tangent; }

  void stepWake(Axis eyeD, double dt, bool cut) {
    if (!scene.vehicleBrush)
      return;
    flora::BrushBodies b{};
    b[8] = scene.vehicleBrush();
    scene.biosphere.stepFaunaWake(eyeD, dt, b, cut);
  }

  void visit(const char *shot, double time) {
    location = scene.visit(shot, time);
    place(scene.camera.radial, scene.camera.heading, true);
  }

  bool rebaseOrigin(float maxDistance = -1.f) {
    const float limit = maxDistance >= 0.f ? maxDistance : rebaseRadius();
    if (std::hypot(bike.position.x, bike.position.z) <= limit)
      return false;
    const auto basis = tangent.tangentBasis(bike.position);
    tangent.place(basis.up, basis.forward);
    bike.shiftOrigin(bike.position.x, bike.position.z);
    refreshObstacles(bike.position, true);
    ++originShifts;
    return true;
  }

  void step(float dt, const survey_bike::BikeInput &input) {
    const bool wasChase = bike.chaseCamera;
    refreshObstacles(bike.position);
    bike.step(dt, input, terrain);
    emitBikeWheelDisturbance(bike, dt);
    if (input.reset || wasChase != bike.chaseCamera)
      scene.resetTemporal();
    rebaseOrigin();
  }

  RenderFrame pose() {
    const V3 origin = bike.chassisOrigin();
    const auto body = bike.bodyBasis();
    setTransform(prop, origin, body);
    bike.computePartOverrides(prop.asset->pkg, prop.partOverrides);

    V3 eye, forward, up;
    float fov;
    bike.computeCamera(eye, forward, up, fov);
    if (bike.chaseCamera) {
      eye = eye + forward * .45f;
      eye.y = std::max(eye.y, sample(eye.x, eye.z).height + .10f);
      forward = unit(origin + V3{0, .78f, 0} + body.forward * .14f - eye);
      up = unit(V3{0, 1, 0} - forward * forward.y);
    } else {
      // Look past the bars from the rider's seat, leaving both front tyres in
      // the lower field of view. Keep free-look clear of the vertical pole.
      eye = eye + V3{0, .205f, 0} + body.forward * .125f;
      fov += 9.f;
      const float pitch = std::max(0.f, std::asin(std::clamp(forward.y, -1.f, 1.f)) + 1.38f);
      const float down = std::min(.55f, pitch);
      const V3 oldForward = forward;
      forward = oldForward * std::cos(down) - up * std::sin(down);
      up = up * std::cos(down) + oldForward * std::sin(down);
      eye.y = std::max(eye.y, sample(eye.x, eye.z).height + .10f);
    }
    const auto eyeBasis = tangent.tangentBasis(eye);
    RenderFrame frame;
    frame.eyeD = eyeBasis.up * (double(radius) + eye.y);
    frame.forward = unit(eyeBasis.toWorld(forward).render());
    frame.right = unit(cross(frame.forward, eyeBasis.toWorld(up).render()));
    frame.up = cross(frame.right, frame.forward);
    frame.fov = survey_bike::detail::degrees(fov);
    frame.nearZ = .04f;
    if (headlampEnabled) {
      const V3 lampLocal = origin + body.forward * .78f + body.up * .82f;
      const auto lampBasis = tangent.tangentBasis(lampLocal);
      const Axis lampPosD = lampBasis.up * (double(radius) + lampLocal.y);
      const V3 aimLocal = unit(body.forward - body.up * .12f);
      frame.headlamp.originRel = (lampPosD - frame.eyeD).render();
      frame.headlamp.direction = unit(lampBasis.toWorld(aimLocal).render());
      frame.headlamp.intensity = 1.35f;
      frame.headlamp.outerCos = .78f;
      frame.headlamp.range = 60.f;
      frame.headlamp.color = {1.0f, 0.96f, 0.86f};
    }
    return frame;
  }
};

template <class Audio, class Telemetry>
class PlanetModeSound {
  static constexpr int frameBytes = sizeof(float) * Audio::channels;
  Audio voice;
  Telemetry telemetry{};
  float gain = 0.f, targetGain = 0.f;
  SDL_AudioStream *stream = nullptr;
  bool initialized = false;

  static void SDLCALL fill(void *user, SDL_AudioStream *stream, int bytes, int) {
    auto &sound = *static_cast<PlanetModeSound *>(user);
    std::array<float, 512 * Audio::channels> samples;
    for (int remaining = (bytes + frameBytes - 1) / frameBytes; remaining > 0;) {
      const int frames = std::min(512, remaining);
      sound.voice.synthesize(samples.data(), frames, sound.telemetry);
      for (int i = 0; i < frames; ++i) {
        sound.gain += (sound.targetGain - sound.gain) * .0007f;
        for (int ch = 0; ch < Audio::channels; ++ch)
          samples[i * Audio::channels + ch] *= sound.gain;
      }
      if (!SDL_PutAudioStreamData(stream, samples.data(), frames * frameBytes))
        break;
      remaining -= frames;
    }
  }

public:
  PlanetModeSound() = default;
  PlanetModeSound(const PlanetModeSound &) = delete;
  PlanetModeSound &operator=(const PlanetModeSound &) = delete;

  ~PlanetModeSound() {
    if (stream)
      SDL_DestroyAudioStream(stream);
    if (initialized)
      SDL_QuitSubSystem(SDL_INIT_AUDIO);
  }

  void open() {
    initialized = SDL_InitSubSystem(SDL_INIT_AUDIO);
    if (initialized) {
      const SDL_AudioSpec spec{SDL_AUDIO_F32, Audio::channels, Audio::sampleRate};
      stream = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, fill, this);
    }
    if (stream)
      SDL_ResumeAudioStreamDevice(stream);
    else
      std::clog << "Audio unavailable: " << SDL_GetError() << '\n';
  }

  void update(const Telemetry &value, float volume = 1.f) {
    if (stream && SDL_LockAudioStream(stream)) {
      telemetry = value;
      targetGain = volume;
      SDL_UnlockAudioStream(stream);
    }
  }

  void mute(bool muted) {
    if (stream)
      SDL_SetAudioStreamGain(stream, muted ? 0.f : 1.f);
  }
};

using PlanetBikeSound = PlanetModeSound<survey_bike::BikeAudioState, survey_bike::BikeAudioTelemetry>;

inline survey_bike::BikeInput bikeDemoInput(int tick) {
  const float t = float(tick) / survey_bike::BikeState::simulationHz;
  survey_bike::BikeInput input;
  input.throttle = t < 2.55f ? .86f : .76f;
  input.boost = t < 1.05f;
  input.steer = .42f * std::sin(float(pi) * std::clamp((t - .85f) / 1.7f, 0.f, 1.f));
  input.leanBias = .5f * input.steer;
  input.hopWheelie = t >= 2.65f;
  return input;
}

inline survey_bike::BikeInput bikeTraverseInput(int tick) {
  const float t = float(tick) / survey_bike::BikeState::simulationHz;
  survey_bike::BikeInput input;
  input.throttle = .88f;
  input.boost = t < 1.35f;
  input.steer = .06f * std::sin(float(pi) * t * .55f);
  input.leanBias = .4f * input.steer;
  return input;
}

inline survey_bike::BikeInput readBikeControls(const cliff_flight::Controls &controls, float dt, float speed) {
  const bool *keys = SDL_GetKeyboardState(nullptr);
  survey_bike::BikeInput input;
  input.throttle = float(keys[SDL_SCANCODE_W]);
  input.brake = float(keys[SDL_SCANCODE_S]);
  input.steer = float(keys[SDL_SCANCODE_A]) - float(keys[SDL_SCANCODE_D]);
  input.leanBias = float(keys[SDL_SCANCODE_Q]) - float(keys[SDL_SCANCODE_E]);
  input.boost = keys[SDL_SCANCODE_LSHIFT] || keys[SDL_SCANCODE_RSHIFT];
  input.handbrake = keys[SDL_SCANCODE_LCTRL] || keys[SDL_SCANCODE_RCTRL];
  input.hopWheelie = keys[SDL_SCANCODE_SPACE];
  if (controls.pad) {
    auto axis = [&](SDL_GamepadAxis axis) {
      const float v = SDL_GetGamepadAxis(controls.pad, axis) / 32767.f;
      return std::copysign(std::clamp((std::abs(v) - .13f) / .87f, 0.f, 1.f), v);
    };
    input.throttle = std::max(input.throttle, axis(SDL_GAMEPAD_AXIS_RIGHT_TRIGGER));
    input.brake = std::max(input.brake, axis(SDL_GAMEPAD_AXIS_LEFT_TRIGGER));
    const float steer = axis(SDL_GAMEPAD_AXIS_LEFTX);
    input.steer = std::clamp(input.steer - steer, -1.f, 1.f);
    input.leanBias = std::clamp(input.leanBias - .6f * steer, -1.f, 1.f);
    input.hopWheelie |= SDL_GetGamepadButton(controls.pad, SDL_GAMEPAD_BUTTON_SOUTH);
    input.boost |= SDL_GetGamepadButton(controls.pad, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER) ||
                   SDL_GetGamepadButton(controls.pad, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER);
    controls.readLook(input.lookYawDelta, input.lookPitchDelta);
    input.lookYawDelta *= -dt;
    input.lookPitchDelta *= -dt;
  }
  if (input.handbrake && input.throttle > 0.f && std::abs(speed) < 2.6f) {
    input.handbrake = false;
    input.boost = false;
    input.throttle *= std::clamp((1.7f - speed) * .25f, 0.f, .35f);
  }
  return input;
}

inline int runPlanetBikeMode(Options o, Display &display) {
  PlanetScene scene(o.overlay, o.manifest.masterSeed, configuredMoons(o), o.outposts);
  o.start = float(scene.phaseTime(o.start, o.tidePhase));
  scene.skeletonDebug=o.skeletonDebug;
  const bool capture = !o.capture.empty();
  const bool demo = o.shot != "bike";
  scene.offline = capture;
  if (!capture) scene.openTerrainSave(o.terrainSaveKey);
  scene.windScale = o.wind;
  scene.post.bloomOn = o.bloom;
  auto floor = [&](V3 dir) { return scene.floorAt(dir); };
  if (!o.propsManifest.empty())
    scene.props.loadManifest(o.propsManifest, floor);
  else if (fs::exists("assets/world-props.json"))
    scene.props.loadManifest("assets/world-props.json", floor);
  PlanetBikeMode mode(scene, o);
  const bool traverseDemo = o.shot == "bike-traverse-demo";
  const bool jungleDemo = o.shot == "bike-jungle-collision";
  mode.bike.chaseCamera = o.shot == "bike-chase-demo" || traverseDemo || jungleDemo;

  constexpr int simulationHz = survey_bike::BikeState::simulationHz;
  constexpr float tickSeconds = 1.f / simulationHz;
  const int demoTicks = (traverseDemo ? 4 : jungleDemo ? 2 : 3) * simulationHz;
  int demoTick = 0;
  if (demo) {
    survey_bike::BikeInput look;
    look.lookYawDelta = traverseDemo ? .55f : jungleDemo ? .42f : mode.bike.chaseCamera ? 1.14f : 0.f;
    look.lookPitchDelta = jungleDemo ? .04f : mode.bike.chaseCamera ? .02f : 0.f;
    mode.step(0.f, look);
  }
  PlanetBikeSound sound;
  WindAudio habitat;
  cliff_flight::Controls controls;
  scene.showModeHud = !capture;
  if (capture)
    fs::create_directories(o.capture);
  else {
    sound.open();
    habitat.open();
    controls.open();
  }

  const std::array<int, 4> rates{1, 30, 300, 0};
  const std::array<const char *, 9> landmarks{
      "world", "world-basin", "world-falls", "world-cave", "world-plains",
      "world-headwaters", "world-lake", "world-gate", "world-ice"};
  int frame = 0, rate = 0;
  bool muted = false, mouseDown = false, playingDemo = demo && !capture;
  float mouseTravel = 0.f;
  double time = o.start, nextTitle = 0., demoElapsed = 0.;
  PlaytestRuntime playtest;
  playtest.open(o, display, scene);
  auto bikePlaytestState = [&](const RenderFrame *cam = nullptr) {
    const std::string placeLabel =
        (mode.location && mode.location[0]) ? std::string(mode.location) : o.shot;
    return scene.buildPlaytestState(
        o.shot, placeLabel, "Survey Bike",
        time, double(std::abs(mode.bike.speed)), cam);
  };
  Uint64 last = SDL_GetTicksNS();
  while (true) {
    bool toggle = false, reset = false, hopPressed = false;
    float lookYaw = 0.f, lookPitch = 0.f;
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      if (event.type == SDL_EVENT_QUIT ||
          (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_ESCAPE))
        return 0;
      if (playtest.active() && event.type == SDL_EVENT_KEY_DOWN &&
          !event.key.repeat && event.key.key == SDLK_GRAVE) {
        playtest.toggleVoice(scene, bikePlaytestState());
        continue;
      }
      if (capture)
        continue;
      if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat) {
        const auto key = event.key.key;
        if (event.key.key == SDLK_F)
          scene.orbitalKey(event.key.mod & SDL_KMOD_SHIFT);
        if (key >= SDLK_F2 && key <= SDLK_F6) {
          mode.visit(destinations[key - SDLK_F1].shot, time);
          playingDemo = false;
          if (playtest.active())
            playtest.recordEvent("teleport", bikePlaytestState(),
                                 destinations[key - SDLK_F1].shot);
        } else if (key >= SDLK_1 && key <= SDLK_9) {
          mode.visit(landmarks[key - SDLK_1], time);
          playingDemo = false;
          if (playtest.active())
            playtest.recordEvent("teleport", bikePlaytestState(),
                                 landmarks[key - SDLK_1]);
        } else if (key == SDLK_C)
          toggle = !toggle;
        else if (key == SDLK_R)
          reset = true;
        else if (key == SDLK_L)
          mode.headlampEnabled = !mode.headlampEnabled;
        else if (key == SDLK_SPACE)
          hopPressed = true;
        else if (key == SDLK_M) {
          muted = !muted;
          sound.mute(muted);
        } else if (key == SDLK_H)
          scene.showModeHud = !scene.showModeHud;
        else if (key == SDLK_K) scene.skeletonDebug=!scene.skeletonDebug;
        else if (key == SDLK_T)
          rate = (rate + 1) % rates.size();
        else if (key == SDLK_G) {
          scene.post.temporalOn = !scene.post.temporalOn;
          scene.resetTemporal();
        } else if (key == SDLK_B)
          scene.post.bloomOn = !scene.post.bloomOn;
        else if (key == SDLK_X)
          scene.post.autoExposureOn = !scene.post.autoExposureOn;
        nextTitle = 0.;
      } else if (event.type == SDL_EVENT_GAMEPAD_ADDED)
        controls.open();
      else if (event.type == SDL_EVENT_GAMEPAD_REMOVED)
        controls.disconnected(event.gdevice.which);
      else if (event.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN &&
               controls.pad && event.gbutton.which == SDL_GetGamepadID(controls.pad)) {
        if (event.gbutton.button == SDL_GAMEPAD_BUTTON_NORTH)
          toggle = !toggle;
        else if (event.gbutton.button == SDL_GAMEPAD_BUTTON_SOUTH)
          hopPressed = true;
      } else if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN &&
                 event.button.button == SDL_BUTTON_LEFT) {
        mouseDown = true;
        mouseTravel = 0.f;
      } else if (event.type == SDL_EVENT_MOUSE_BUTTON_UP &&
                 event.button.button == SDL_BUTTON_LEFT) {
        const bool locked = SDL_GetWindowRelativeMouseMode(display.win);
        if (mouseDown && (locked || mouseTravel < 4.f))
          SDL_SetWindowRelativeMouseMode(display.win, !locked);
        mouseDown = false;
      } else if (event.type == SDL_EVENT_MOUSE_MOTION) {
        if (mouseDown)
          mouseTravel += std::abs(event.motion.xrel) + std::abs(event.motion.yrel);
        if (SDL_GetWindowRelativeMouseMode(display.win) ||
            (event.motion.state & (SDL_BUTTON_LMASK | SDL_BUTTON_RMASK))) {
          lookYaw -= event.motion.xrel * .003f;
          lookPitch -= event.motion.yrel * .003f;
        }
      } else if (event.type == SDL_EVENT_WINDOW_FOCUS_LOST)
        mouseDown = false;
    }

    const Uint64 now = SDL_GetTicksNS();
    const float dt = std::min(.05f, float((now - last) * 1e-9));
    last = now;
    auto runDemoTo = [&](int target) {
      while (demoTick < target) {
        survey_bike::BikeInput in{};
        if (jungleDemo) {
          in.throttle = .78f;
          in.steer = .06f;
          in.leanBias = .08f;
        } else {
          in = traverseDemo ? bikeTraverseInput(demoTick) : bikeDemoInput(demoTick);
        }
        mode.step(tickSeconds, in);
        ++demoTick;
        if (jungleDemo && (demoTick % 4) == 0) {
          const auto cam = mode.pose();
          mode.stepWake(cam.eyeD, 4. * tickSeconds, demoTick == 4);
        }
      }
    };
    const double previousTime = time;
    if (capture) {
      if (demo) {
        // Spread even sparse captures across the ride and sample its end.
        const int firstTick = simulationHz * 2 / 3;
        const int target = o.frames == 1 ? simulationHz * 19 / 10
            : firstTick + int(int64_t(demoTicks - firstTick) * frame / (o.frames - 1));
        runDemoTo(target);
        time = o.start + double(target) / simulationHz;
      } else {
        if (frame > 0) {
          double remaining = 1. / o.fps;
          for (; remaining > .05; remaining -= .05)
            mode.step(.05f, {});
          mode.step(float(remaining), {});
        }
        time = o.start + double(frame) / o.fps;
      }
    } else {
      auto input = readBikeControls(controls, dt, mode.bike.speed);
      input.hopWheelie |= hopPressed;
      input.lookYawDelta += lookYaw;
      input.lookPitchDelta += lookPitch;
      input.toggleCamera = toggle;
      input.reset = reset;
      if (input.throttle || input.brake || input.steer || input.leanBias || input.hopWheelie ||
          input.handbrake || input.reset)
        playingDemo = false;
      if (playingDemo) {
        mode.step(0.f, input);
        demoElapsed += dt;
        runDemoTo(std::min(demoTicks, int(demoElapsed * simulationHz)));
        playingDemo = demoTick < demoTicks;
      } else {
        mode.step(dt, input);
      }
      time += dt * rates[rate];
      sound.update(mode.bike.audioTelemetry());
      const double wall = now * 1e-9;
      if (wall >= nextTitle || toggle) {
        const auto &bike = mode.bike;
        std::ostringstream title;
        title << mode.location << " | " << (bike.chaseCamera ? "Chase" : "First person")
              << " | " << std::lround(3.6f * std::abs(bike.speed)) << " km/h"
              << (bike.reversing ? " reverse" : "") << " | "
              << std::lround(bike.roll * 180.f / float(pi)) << "° lean | "
              << std::lround(100.f * bike.boostCharge) << "% boost"
              << (bike.tippedOver ? " | R recover" : "") << " | " << rates[rate] << "× time"
              << " | WASD ride   Space hop   Shift boost   Ctrl brake/crawl   Q/E lean   C camera   R reset"
              << "   M " << (muted ? "unmute" : "mute") << "   1–9 / F2–F6 teleport"
              << "   T time   G TAA   B bloom   X exposure";
        title << "  |  F orbital strike   Shift+F " << mining::tools[scene.strikePower].name;
        SDL_SetWindowTitle(display.win, title.str().c_str());
        nextTitle = wall + .25;
      }
    }

    int w, h;
    SDL_GetWindowSizeInPixels(display.win, &w, &h);
    if (w <= 0 || h <= 0) {
      SDL_Delay(20);
      continue;
    }
    const auto camera = mode.pose();
    if (!capture) {
      modes::ModeHudInputs hi;
      hi.mode = modes::GameplayMode::HumanOnBike;
      hi.speedKmh = std::abs(mode.bike.speed) * 3.6f;
      hi.canDismount = false;
      hi.bikeTipped = mode.bike.tippedOver;
      scene.modeHud = modes::buildModeHud(hi);
      scene.stepOrbitalStrike(dt, SDL_GetKeyboardState(nullptr)[SDL_SCANCODE_F], muted, true, &camera);
    }
    scene.water.listen(!muted && !capture);
    if (capture && frame == 0)
      scene.warmup(w, h, time, 10, &camera);
    else if (capture && demo && o.frames < 30)
      scene.resetTemporal();
    if (playtest.active())
      playtest.syncHud(scene, dt);
    const auto cpuDrawStart = std::chrono::steady_clock::now();
    scene.draw(w, h, time, capture ? time - previousTime : dt, &camera);
    const double drawCpuMs = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - cpuDrawStart)
                                 .count();
    if (playtest.active()) {
      playtest.recordFrame(scene.buildPlaytestFrameMetrics(drawCpuMs, dt),
                           bikePlaytestState(&camera));
    }
    if (!capture) {
      auto water = scene.listenerWater();
      const auto mix = FlightFeel{}.wind(scene.listenerAir(time));
      habitat.update(float(time), mix.ambient, muted, &water, nullptr, &scene.faunaAudio);
    }
    if (capture) {
      capturePng(o.capture, frame, w, h);
      if (auto err = glGetError(); err != GL_NO_ERROR)
        throw std::runtime_error("Bike capture OpenGL error " + std::to_string(err));
      if (traverseDemo) {
        const auto pos = mode.tangentFrame().toPlanet(mode.bike.chassisOrigin());
        std::clog << "bike-traverse frame=" << frame << " speed=" << mode.bike.speed
                  << " grounded=" << mode.bike.groundedWheels
                  << " shifts=" << mode.originShifts
                  << " u=" << (pos.dir.x / pos.dir.y)
                  << " tiltDeg=" << (mode.bike.parallelogramTiltRad * 180.f / float(pi)) << '\n';
      }
    }
    SDL_GL_SwapWindow(display.win);
    if ((capture || (playtest.active() && o.framesExplicit)) &&
        ++frame >= o.frames) {
      playtest.finish(&scene);
      return 0;
    }
  }
}
} // namespace planet
