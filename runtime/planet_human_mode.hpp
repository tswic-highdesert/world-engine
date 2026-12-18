#pragma once
#include "planet_bike_mode.hpp"
#include "human_audio.hpp"
#include "human_rig.hpp"
#include "human_wardrobe.hpp"

namespace planet {

class HumanFoley : public human_char::HumanAudioState {
  living_audio::Mixer samples;
public:
  void synthesize(float *out, int frames, const human_char::HumanAudioTelemetry &telemetry) {
    HumanAudioState::synthesize(out, frames, telemetry, &samples);
  }
};
using PlanetHumanSound = PlanetModeSound<HumanFoley, human_char::HumanAudioTelemetry>;

class PlanetHumanMode : public PlanetGroundMode {
  using Input = human_char::HumanInput;
  using Mode = human_char::LocomotionMode;
  using Perspective = human_char::Perspective;

  std::optional<human_char::HumanWardrobe> wardrobe;
  human_char::OutfitId currentOutfit = human_char::OutfitId::Street;
  human_char::PresetId currentPreset = human_char::PresetId::Explorer;
  float blinkTimer = 0.f;
  std::vector<Matrix> bonePalette;
  size_t playerIndex = SIZE_MAX, bikeIndex = 0;
  bool hasBike = false;
  double clock = 0.;
  std::uint32_t lastDisturbStepL = 0, lastDisturbStepR = 0, lastDisturbLand = 0;
  bool wasDisturbGrounded = true;
  float disturbFlushCooldown = 0.f;
  std::optional<V3> strikeMark;
  bool showcaseCamera = false, portraitCamera = false, heroFrameCamera = false;
public:
  bool headlampEnabled = true;
private:
  static fs::path playerAsset(const Options &o) {
    if (!o.prop.empty())
      return o.prop;
    const fs::path hero = "out/cooked/hero-street-male.pbrbin";
    return fs::exists(hero) ? hero : fs::path("out/cooked/human-mannequin.pbrbin");
  }
  const pbr_asset::Package &initPlayer(const Options &o) {
    if (auto outfit = human_char::parseOutfit(o.humanOutfit))
      currentOutfit = *outfit;
    if (auto preset = human_char::parsePreset(o.humanPreset))
      currentPreset = *preset;
    if (o.prop.empty() && human_char::hasModularWardrobeAssets()) {
      wardrobe.emplace(scene.props);
      wardrobe->applyRecipe(human_char::buildWardrobeRecipe(currentOutfit, currentPreset));
      return wardrobe->instance(human_char::WardrobeSlot::Body)->asset->pkg;
    }
    playerIndex = add(playerAsset(o));
    return scene.props.at(playerIndex).asset->pkg;
  }
  Axis currentPlayerAnchor() const {
    if (wardrobe) {
      if (const auto *b = wardrobe->instance(human_char::WardrobeSlot::Body))
        return b->anchorD();
    }
    return playerIndex != SIZE_MAX ? scene.props.at(playerIndex).anchorD() : Axis{0, radius, 0};
  }
  bool activeMode = true;
  void installVehicleBrush() {
    scene.vehicleBrush = [this] {
      const bool riding = mounted();
      const V3 p = riding ? bike.chassisOrigin() : human.position;
      const auto basis = tangent.tangentBasis(p);
      const float impact = riding ? std::clamp(bike.lastImpactGs * .18f, 0.f, 1.f)
                                  : std::max({human.audio.landImpact, .25f * human.audio.stepPulseL,
                                              .25f * human.audio.stepPulseR});
      const float width = p.y > scene.floorAt(basis.up) + 3.f ? 0.f : riding ? .76f : .45f;
      return flora::BrushBody{basis.up * (double(radius) + p.y),
                              basis.toWorld(riding ? bike.velocity : human.velocity).render(),
                              width,
                              riding ? 1.4f : 1.78f,
                              impact,
                              riding ? flora::BodyType::Bike : flora::BodyType::Player};
    };
  }
  // Physics moves to the saddle/dismount point immediately. Carry the last
  // rendered transform through that coordinate change for both rider and camera.
  struct MountBlend {
    bool initialized = false;
    float remaining = 0.f;
    V3 previousPosition{}, previousForward{}, previousUp{};
    V3 offset{}, velocity{}, rotation{}, angularRate{};

    void apply(bool change, float dt, V3 &position, V3 &forward, V3 &up) {
      using namespace motion_matching;
      if (change && initialized) {
        offset = previousPosition - position;
        Quat tilt = align(up, previousUp);
        rotation = logRotation(product(align(rotate(tilt, forward), previousForward), tilt));
        velocity = angularRate = {};
        remaining = 1.5f;
      } else if (remaining > 0.f) {
        decay(offset, velocity, dt, .10f);
        decay(rotation, angularRate, dt, .10f);
        remaining -= dt;
      }
      if (remaining > 0.f) {
        position = position + offset;
        Quat q = expRotation(rotation);
        forward = rotate(q, forward);
        up = rotate(q, up);
      }
      previousPosition = position;
      previousForward = forward;
      previousUp = up;
      initialized = true;
    }

    void shiftOrigin(float dx, float dz) {
      if (initialized)
        previousPosition = previousPosition - V3{dx, 0.f, dz};
    }
  };
  MountBlend riderMount, cameraMount;
  bool mountingChanged = false;
  double previousPoseTime = 0.;
  std::optional<motion_matching::Database> database;
  static std::optional<motion_matching::Database> loadMotion() {
    const fs::path path = "out/cooked/human-locomotion.mmdb";
    if (fs::exists(path))
      return motion_matching::Database::load(path);
    return {};
  }
  human_char::HumanRig rig;
  survey_bike::BikeState previousBike;
  const survey_bike::TerrainQueryFn bikeTerrain = [this](float x, float z) {
    return sampleAt(x, z, double(bike.position.y) + .15);
  };
  const human_char::TerrainQueryFn ground = [this](float x, float z) {
    using Surface = human_char::SurfaceKind;
    const auto t = sampleAt(x, z, double(human.position.y) + .65);
    const auto surface = t.waterDepth > 1.15f  ? Surface::DeepWater
                         : t.waterDepth > .10f ? Surface::ShallowWater
                         : t.normal.y < .91f   ? Surface::Rock
                         : t.grip < .76f       ? Surface::Mud
                         : t.drag > .16f       ? Surface::Sand
                                               : Surface::Grass;
    return human_char::TerrainSample{t.height, t.normal, t.grip, t.waterDepth, surface, t.ceiling};
  };

  // The arm sweep needs one elevation at each point. Tyre grip, water and
  // the five-point surface normal are only needed by locomotion.
  float cameraFloor(V3 p) const {
    return scene.floorAt(tangent.toPlanet({p.x, 0, p.z}).dir, double(human.position.y) + 1.2);
  }

  size_t add(const fs::path &asset) {
    auto &p = scene.props.place(
        asset, patchDirection(shoreX, shoreZ), [this](V3 d) { return scene.floorAt(d); }, 0, 1, 0, false,
        false);
    p.useCustomTransform = true;
    p.windSway = false;
    return scene.props.all().size() - 1;
  }

  V3 dismountSpot() const {
    const V3 origin = bike.chassisOrigin();
    const auto frame = bike.headingBasis();
    const std::array<V3, 4> candidates{
        origin + frame.left * 1.15f,
        origin - frame.left * 1.15f,
        origin - frame.forward * 1.45f,
        origin + frame.forward * 1.45f,
    };
    V3 best = candidates[0];
    float bestCost = 1e9f;
    for (size_t i = 0; i < candidates.size(); ++i) {
      const auto s = sample(candidates[i].x, candidates[i].z);
      const float cost = 4.f * s.waterDepth + 6.f * (1.f - s.normal.y) +
                         .35f * std::abs(s.height - origin.y) + (i == 0 ? 0.f : .05f);
      if (cost < bestCost) {
        bestCost = cost;
        best = {candidates[i].x, s.height, candidates[i].z};
      }
    }
    return best;
  }

  void spawn(float yaw, Perspective initial = Perspective::ThirdPersonNear) {
    human.obstacles = &groundObstacles;
    bike.obstacles = &groundObstacles;
    refreshObstacles({0, 0, 0}, true);
    human.reset({0, sample(0, 0).height, 0}, yaw, initial);
    rig.reset();
    riderMount = cameraMount = {};
    mountingChanged = false;
    previousPoseTime = clock;
    human.mocapSteps = rig.hasMotion();
    lastDisturbStepL = human.audio.stepSequenceL;
    lastDisturbStepR = human.audio.stepSequenceR;
    lastDisturbLand = human.audio.landSequence;
    wasDisturbGrounded = true;
    disturbFlushCooldown = 0.f;
    // Park landward of the shoreline and clear of the player's walking line.
    V3 park = human.position + V3{2.2f, 0, 6.5f};
    const auto initialGround = sample(park.x, park.z);
    if (initialGround.waterDepth > .20f || initialGround.normal.y < .80f) {
      float bestCost = 4.f * initialGround.waterDepth + 6.f * (1.f - initialGround.normal.y);
      for (int i = 0; i < 12; ++i) {
        const float angle = i * float(pi / 6.);
        const V3 candidate = human.position + V3{5.5f * std::cos(angle), 0, 5.5f * std::sin(angle)};
        const auto s = sample(candidate.x, candidate.z);
        const float cost = 4.f * s.waterDepth + 6.f * (1.f - s.normal.y);
        if (cost < bestCost) {
          bestCost = cost;
          park = candidate;
        }
      }
    }
    park.y = sample(park.x, park.z).height;
    bike.park(park, yaw, bikeTerrain);
    previousBike = bike;
    scene.resetTemporal();
  }

  // Saddle leather spans z -0.17 to -0.52 m on the cooked Tilter. Seat the hips mid-pad.
  V3 seat() const { return bike.chassisOrigin() + bike.bodyBasis().toWorld({0, 1.04f, -.35f}); }

public:
  human_char::HumanState human;
  survey_bike::BikeState bike;
  const char *location = "Brackwater Reach";
  int originShifts = 0;

  PlanetHumanMode(PlanetScene &world, const Options &o)
      : PlanetGroundMode(world),
        database(isHumanGaitStudy(o.shot) ? std::nullopt : loadMotion()),
        rig(initPlayer(o), database ? &*database : nullptr) {
    portraitCamera = o.shot == "human-portrait";
    showcaseCamera = o.shot == "human-gta-showcase";
    heroFrameCamera = o.shot == "human-highlands" || o.shot == "human-jungle";
    const fs::path bikePath = "out/cooked/survey-bike-tilter-rigged.pbrbin";
    const bool gaitStudy = isHumanGaitStudy(o.shot);
    if (!gaitStudy && fs::exists(bikePath)) {
      bikeIndex = add(bikePath);
      hasBike = bike.configureRig(scene.props.at(bikeIndex).asset->pkg);
      if (!hasBike)
        throw std::runtime_error("Survey Bike has incompatible axle pivots");
    }
    float x = shoreX, z = shoreZ, yaw = survey_bike::detail::degrees(o.propYaw);
    bool customPlaced = false;
    if (o.shot == "human-highlands") {
      // Sunlit snowy Rift Highlands bench with snowpack and alpine peaks behind.
      const V3 center = mountainRegion();
      const V3 east = unit(cross({0, 0, 1}, center));
      const V3 north = cross(center, east);
      const V3 ridge = unit(center + (east * -14700.f + north * -1400.f) * (1.f / radius));
      placeChart(axis(ridge), axis(east), true);
      location = "Rift Highlands";
      yaw = survey_bike::detail::degrees(o.propYaw) - 1.10f;
      customPlaced = true;
    } else if (o.shot == "human-jungle") {
      // Brackwater Reach lush forest clearing with hero Tripo trees & sunlit foliage.
      x = -1139.f;
      z = -2508.f;
      yaw = survey_bike::detail::degrees(o.propYaw) - 1.85f;
      location = "Brackwater Reach";
    } else if (o.shot == "human-orbital-strike") {
      x = VoxelStudy::shoreX + 100.f;
      z = VoxelStudy::shoreZ - 40.f;
      yaw = std::atan2(-25.f, 40.f);
    } else if (o.shot == "human-water-demo") {
      x = -1307.f;
      yaw = -1.57f;
    } else if (o.shot == "human-slope-demo") {
      x = -1276.f;
      z = -3000.f;
    } else if (o.shot == "human-demo" || o.shot == "human-gta-showcase" || portraitCamera || gaitStudy) {
      x = -1139.f;
      z = -2508.f;
      yaw = 0.f;
    }
    if (portraitCamera)
      yaw = survey_bike::detail::degrees(o.propYaw) - 1.95f;
    if (o.shot == "human-1pp-demo")
      yaw = 1.04f + survey_bike::detail::degrees(o.propYaw);
    if (!customPlaced)
      placeChart(normalized({x, radius, z}), {0, 0, 1}, false);
    spawn(yaw, o.shot == "human-1pp-demo"       ? Perspective::FirstPerson
               : o.shot == "human-gta-showcase" ? Perspective::ThirdPersonFar
                                                : Perspective::ThirdPersonNear);
    if (o.shot == "human-orbital-strike" && !o.capture.empty()) {
      V3 mark = human.position + human_char::detail::forward(yaw) * 16.5f;
      mark.y = sample(mark.x, mark.z).height;
      strikeMark = mark;
    }
    if (showcaseCamera)
      human.desiredYaw = human.yaw =
          -2.55f; // Start facing along the walk, with the camera looking across it.
    installVehicleBrush();
  }
  ~PlanetHumanMode() {
    scene.vehicleBrush = nullptr;
    scene.humanShadowFocus.reset();
  }

  static bool hasPlayerAsset(const Options &o) {
    return (o.prop.empty() && human_char::hasModularWardrobeAssets()) || fs::exists(playerAsset(o));
  }

  bool hasModularWardrobe() const { return wardrobe.has_value(); }
  human_char::OutfitId outfit() const { return currentOutfit; }
  human_char::PresetId preset() const { return currentPreset; }
  const human_char::HumanWardrobe *modularWardrobe() const { return wardrobe ? &*wardrobe : nullptr; }

  void setOutfit(human_char::OutfitId next) {
    if (!wardrobe || currentOutfit == next) return;
    currentOutfit = next;
    wardrobe->applyRecipe(human_char::buildWardrobeRecipe(currentOutfit, currentPreset));
    scene.resetTemporal();
  }

  void setPreset(human_char::PresetId next) {
    if (!wardrobe || currentPreset == next) return;
    currentPreset = next;
    wardrobe->applyRecipe(human_char::buildWardrobeRecipe(currentOutfit, currentPreset));
    scene.resetTemporal();
  }

  void cycleOutfit() {
    if (!wardrobe) return;
    const size_t next = (size_t(currentOutfit) + 1) % size_t(human_char::OutfitId::Count);
    setOutfit(human_char::OutfitId(next));
  }

  void cyclePreset() {
    if (!wardrobe) return;
    const size_t next = (size_t(currentPreset) + 1) % size_t(human_char::PresetId::Count);
    setPreset(human_char::PresetId(next));
  }

  void setActive(bool active) {
    activeMode = active;
    if (active) {
      installVehicleBrush();
      scene.humanShadowFocus = currentPlayerAnchor();
    } else {
      scene.vehicleBrush = nullptr;
      scene.humanShadowFocus.reset();
      if (wardrobe) {
        wardrobe->setFirstPersonHidden(false);
      } else if (playerIndex != SIZE_MAX) {
        auto &p = scene.props.at(playerIndex);
        if (p.hideHeadInMainPass)
          p.hideHeadInMainPass = false;
      }
    }
  }

  void spawnAt(Axis radial, Axis heading, float yaw = 0.f,
               Perspective initial = Perspective::ThirdPersonNear) {
    placeChart(radial, heading, true);
    spawn(yaw, initial);
  }

  bool hasSurveyBike() const { return hasBike; }

  bool mountBikeImmediate() {
    if (!hasBike)
      return false;
    if (!mounted()) {
      human.enterMountedBike(seat(), bike.yaw);
      rig.reset(true);
      mountingChanged = true;
    }
    return true;
  }

  void dismountBikeImmediate() {
    if (!mounted())
      return;
    const V3 p = dismountSpot();
    human.exitMountedBike(p, bike.yaw);
    bike.park(bike.chassisOrigin(), bike.yaw, bikeTerrain);
    previousBike = bike;
    rig.reset(true);
    mountingChanged = true;
  }

  void snapshotEntityState(modes::ParkedEntityState &out) const {
    const auto h = tangent.toPlanet(human.position);
    const auto b = hasBike ? tangent.toPlanet(bike.chassisOrigin()) : h;
    out.hasHuman = true;
    out.humanDir = h.dir;
    out.humanAlt = h.altitude;
    out.humanYaw = human.yaw;
    out.humanPerspective = int(human.perspective);
    out.wasMounted = mounted();
    out.hasBike = hasBike;
    out.bikeDir = b.dir;
    out.bikeAlt = b.altitude;
    out.bikeYaw = bike.yaw;
  }

  modes::ModeHudInputs hudInputs() const {
    modes::ModeHudInputs in;
    in.mode = mounted() ? modes::GameplayMode::HumanOnBike
                        : modes::GameplayMode::HumanOnFoot;
    in.humanPerspective = int(human.perspective);
    in.speedKmh = std::abs(mounted() ? bike.speed : human.speed) * 3.6f;
    in.nearBike = nearBike();
    in.canDismount = canDismount();
    in.bikeTipped = mounted() && bike.tippedOver;
    if (wardrobe) {
      in.outfitTag = human_char::outfitLabel(currentOutfit);
      in.presetTag = human_char::presetLabel(currentPreset);
    }
    return in;
  }

  void visit(const char *shot, double time) {
    location = scene.visit(shot, time);
    placeChart(scene.camera.radial, scene.camera.heading, true);
    spawn(0);
  }
  bool mounted() const { return human.mode == Mode::MountedBike; }
  // Parking settles the bike to rest, so a fast dismount would stop it dead.
  // Slow down first, or dismount immediately if tipped over.
  bool canDismount() const { return mounted() && (std::abs(bike.speed) < 4.5f || bike.tippedOver); }
  bool nearBike() const {
    const V3 delta = human.position - bike.chassisOrigin();
    return hasBike && dot(delta, delta) <= 2.8f * 2.8f;
  }

  const survey_bike::PlanetTangentFrame &tangentFrame() const { return tangent; }

  bool rebaseOrigin(float maxDistance = -1.f) {
    const float limit = maxDistance >= 0.f ? maxDistance : rebaseRadius();
    if (std::hypot(human.position.x, human.position.z) <= limit)
      return false;
    const V3 p = human.position;
    const auto body = tangent.tangentBasis(p);
    // Preserve the parked vehicle's exact spherical position across a rebase.
    const auto parked = tangent.toPlanet(bike.position);
    tangent.place(body.up, body.forward);
    human.shiftOrigin(p.x, p.z);
    rig.shift(p.x, p.z);
    riderMount.shiftOrigin(p.x, p.z);
    cameraMount.shiftOrigin(p.x, p.z);
    const V3 offset = bike.position - tangent.toLocal(parked);
    bike.shiftOrigin(offset.x, offset.z);
    previousBike.shiftOrigin(offset.x, offset.z);
    refreshObstacles(human.position, true);
    ++originShifts;
    return true;
  }

  void step(float dt, Input in, const survey_bike::BikeInput &drive = {}) {
    clock += dt;
    refreshObstacles(mounted() ? bike.position : human.position);

    bool recoverBike = false;
    if (in.reset) {
      if (mounted()) {
        recoverBike = true;
      } else {
        spawn(0);
      }
      in.reset = false;
    }
    const bool wasMounted = mounted();
    if (in.interactPressed && wasMounted && canDismount()) {
      const V3 p = dismountSpot();
      human.exitMountedBike(p, bike.yaw);
      bike.park(bike.chassisOrigin(), bike.yaw, bikeTerrain);
      previousBike = bike;
    } else if (in.interactPressed && !wasMounted && nearBike()) {
      human.enterMountedBike(seat(), bike.yaw);
    }
    const bool riding = mounted();
    auto tickDrive = drive;
    if (riding) {
      if (recoverBike)
        tickDrive.reset = true;
      if (!wasMounted)
        previousBike = bike;
      // Latch button edges even on a display frame shorter than one tick.
      bike.step(0.f, tickDrive, bikeTerrain);
      tickDrive.lookYawDelta = tickDrive.lookPitchDelta = 0.f;
    }
    human.step(dt, in, ground, [this](V3 p) { return cameraFloor(p); }, [&] {
      if (riding) {
        previousBike = bike;
        bike.step(1.f / human.simulationHz, tickDrive, bikeTerrain);
        human.enterMountedBike(seat(), bike.yaw);
        human.velocity = bike.velocity;
      }
    });
    if (mounted() != wasMounted) {
      rig.reset(true);
      mountingChanged = true;
    }
    if (in.togglePerspectivePressed || mounted() != wasMounted || recoverBike)
      scene.resetTemporal();
    disturbFlushCooldown = std::max(0.f, disturbFlushCooldown - dt);
    if (mounted()) {
      emitBikeWheelDisturbance(bike, dt);
    } else if (scene.microDisturbance.enabled) {
      const bool nowGrounded = human.mode != Mode::Airborne && human.mode != Mode::Swimming;
      const auto basis = tangent.tangentBasis(human.position);
      const Axis baseD = basis.up * (double(radius) + double(human.position.y));
      const V3 velW = basis.toWorld(human.velocity).render();
      if (wasDisturbGrounded && !nowGrounded && human.velocity.y > 1.0f) {
        scene.emitMicroContact(baseD, velW, micro_disturbance::ContactKind::Takeoff, 0.85f);
      }
      wasDisturbGrounded = nowGrounded;
      if (human.audio.landSequence != lastDisturbLand) {
        lastDisturbLand = human.audio.landSequence;
        const float imp = std::clamp(0.70f + 0.90f * human.audio.landImpact, 0.55f, 1.80f);
        scene.emitMicroContact(baseD, velW, micro_disturbance::ContactKind::Landing, imp);
      }
      auto emitFoot = [&](float sideSign, std::uint32_t seq) {
        const V3 fwd = human_char::detail::forward(human.yaw);
        const V3 left = cross({0, 1, 0}, fwd);
        const V3 fp = human.position + left * (sideSign * 0.13f) + fwd * 0.08f;
        const auto fb = tangent.tangentBasis(fp);
        const Axis footD = fb.up * (double(radius) + double(fp.y));
        const bool sprint = human.speed > 4.2f;
        const float imp = std::clamp(0.52f + 0.14f * human.speed, 0.45f, 1.35f);
        scene.emitMicroContact(footD, velW,
                               sprint ? micro_disturbance::ContactKind::SprintStep
                                      : micro_disturbance::ContactKind::Footstep,
                               imp, micro_disturbance::mixHash32(seq * 0x9e3779b9u));
        if (disturbFlushCooldown <= 0.f && human.speed > 0.75f) {
          disturbFlushCooldown = 0.90f;
          scene.emitMicroContact(footD, velW, micro_disturbance::ContactKind::BrushFlush,
                                 0.75f, micro_disturbance::mixHash32(seq * 0x85ebca6bu));
        }
      };
      if (human.audio.stepSequenceL != lastDisturbStepL) {
        lastDisturbStepL = human.audio.stepSequenceL;
        emitFoot(1.f, lastDisturbStepL);
      }
      if (human.audio.stepSequenceR != lastDisturbStepR) {
        lastDisturbStepR = human.audio.stepSequenceR;
        emitFoot(-1.f, lastDisturbStepR);
      }
    }
    rebaseOrigin();
  }

  survey_bike::BikeState renderBike() const {
    auto result = bike;
    if (!mounted())
      return result;
    const float t = human.interpolationAlpha();
    auto lerp = [t](float a, float b) { return a + (b - a) * t; };
    result.position = previousBike.position + (bike.position - previousBike.position) * t;
    result.yaw = human.renderYaw();
    result.pitch = human_char::detail::mixAngle(previousBike.pitch, bike.pitch, t);
    result.roll = human_char::detail::mixAngle(previousBike.roll, bike.roll, t);
    result.steerAngle = lerp(previousBike.steerAngle, bike.steerAngle);
    result.parallelogramTiltRad = lerp(previousBike.parallelogramTiltRad, bike.parallelogramTiltRad);
    result.rearSwingarmPitch = lerp(previousBike.rearSwingarmPitch, bike.rearSwingarmPitch);
    result.suspOffsetL = lerp(previousBike.suspOffsetL, bike.suspOffsetL);
    result.suspOffsetR = lerp(previousBike.suspOffsetR, bike.suspOffsetR);
    for (size_t i = 0; i < result.wheels.size(); ++i)
      result.wheels[i].wheelSpinRad =
          human_char::detail::mixAngle(previousBike.wheels[i].wheelSpinRad, bike.wheels[i].wheelSpinRad, t);
    return result;
  }

  RenderFrame pose(bool gaitStudy = false, float studyPhase = -1.f) {
    auto rendered = human;
    rendered.position = human.renderPosition();
    rendered.yaw = human.renderYaw();
    rendered.velocity = human.renderVelocity();
    rendered.anim.stridePhase = studyPhase >= 0.f ? studyPhase : human.renderStridePhase();
    const auto vehiclePose = renderBike();
    const V3 forward = human_char::detail::forward(rendered.yaw);
    const survey_bike::BikeBasis standing{cross({0, 1, 0}, forward), {0, 1, 0}, forward};
    auto body = mounted() ? vehiclePose.bodyBasis() : standing;
    // The mounted simulation anchor is the seat. The authored clip's seated
    // trousers are .61 m above its model origin.
    V3 origin = mounted() ? vehiclePose.chassisOrigin() + body.toWorld({0, 1.04f - .61f, -.35f})
                          : rendered.position;
    // The forward stroke rotates the trunk toward horizontal. Lift the
    // shoulders to the surface while keeping the kicking legs submerged.
    origin.y += .32f * human.anim.wSwimForward;
    const float poseDt = float(clock - previousPoseTime);
    previousPoseTime = clock;
    auto displayedBody = body;
    auto displayedOrigin = origin;
    riderMount.apply(mountingChanged, poseDt, displayedOrigin, displayedBody.forward, displayedBody.up);
    displayedBody.left = unit(cross(displayedBody.up, displayedBody.forward));
    human_char::RiderContacts contacts;
    if (mounted()) {
      // Grip and footpeg positions measured on the cooked 1.95 m Tilter.
      const V3 riderOrigin = body.toLocal(origin - vehiclePose.chassisOrigin());
      const V3 pivot{0, 1.0857f, .314f};
      auto wrist = [&](float side) {
        const V3 grip{side * .36f, 1.41f, .13f};
        return pivot +
               survey_bike::detail::rotate(grip - pivot, survey_bike::detail::steeringAxis, vehiclePose.steerAngle) +
               V3{0, .043f, -.046f} - riderOrigin;
      };
      contacts = {wrist(1), wrist(-1), V3{.25f, .40f, -.20f} - riderOrigin,
                  V3{-.25f, .40f, -.20f} - riderOrigin};
    }
    rig.evaluate(rendered, clock, bonePalette, mounted() ? &contacts : nullptr, ground);
    if (auto m = rig.motion()) {
      human.audio.stepPulseL = m->strikes[0] ? 1.f : 0.f;
      human.audio.stepPulseR = m->strikes[1] ? 1.f : 0.f;
      human.audio.stepSequenceL += m->strikes[0];
      human.audio.stepSequenceR += m->strikes[1];
    }
    if (hasBike) {
      auto &vehicle = scene.props.at(bikeIndex);
      vehicle.parkedVehicle = !mounted();
      setTransform(vehicle, vehiclePose.chassisOrigin(), vehiclePose.bodyBasis());
      vehiclePose.computePartOverrides(vehicle.asset->pkg, vehicle.partOverrides);
    }
    V3 eye, view, up;
    float fov;
    human.computeRenderCamera(eye, view, up, fov);
    const bool firstPerson = human.perspective == Perspective::FirstPerson;
    const V3 anchor = human.renderCameraAnchor();
    // The scripted perspective cut goes straight to the eyes. Interactive zoom
    // keeps the full head visible until the spring arm reaches the player.
    if (showcaseCamera && firstPerson)
      eye = anchor;
    const bool hideHead = activeMode && firstPerson && human_char::detail::length(eye - anchor) < .32f;
    const auto playerFrame = tangent.tangentBasis(displayedOrigin);
    const Axis playerAnchor = playerFrame.up * (double(radius) + displayedOrigin.y);
    scene.humanShadowFocus = playerAnchor;
    if (wardrobe) {
      if (hideHead != wardrobe->firstPersonHidden())
        scene.resetTemporal();
      const std::array<V3, 3> worldAxes{
          playerFrame.toWorld(displayedBody.left).render(),
          playerFrame.toWorld(displayedBody.up).render(),
          playerFrame.toWorld(displayedBody.forward).render(),
      };
      wardrobe->syncPose(playerAnchor, worldAxes, bonePalette, hideHead);
      wardrobe->updateMorphs(std::clamp(poseDt, 0.f, .1f), blinkTimer);
      const Axis charDir = tangent.toPlanet(displayedOrigin).dir;
      const float snowpack = scene.globe.seasonGrid().sample(charDir.render()).climate.snowpackM;
      const float snowAccum = std::clamp((snowpack - .004f) / .08f, 0.f, .80f);
      const float wadingWet = std::clamp(sample(displayedOrigin.x, displayedOrigin.z).waterDepth / .65f, 0.f, 1.f);
      wardrobe->setWeather(wadingWet, snowAccum);
    } else if (playerIndex != SIZE_MAX) {
      auto &p = scene.props.at(playerIndex);
      setTransform(p, displayedOrigin, displayedBody);
      p.boneMatrices = bonePalette;
      if (hideHead != p.hideHeadInMainPass)
        scene.resetTemporal();
      p.hideHeadInMainPass = hideHead;
    }
    if (firstPerson) {
      // Eyes move ahead of the collar as the neck flexes to inspect the body.
      float down = std::clamp(-human.lookPitch, 0.f, 1.f);
      const float lean = human_char::detail::smooth(std::clamp((-human.lookPitch - .9f) / .53f, 0.f, 1.f));
      eye = eye + forward * (.095f + .19f * down + .13f * lean);
      // Lean forward to see past the chest, following the waist as the gaze
      // reaches straight down. Keep the horizon and normal aiming unchanged.
      const V3 oldView = view;
      view = unit(view - up * (.13f * lean));
      up = unit(up + oldView * (.13f * lean));
      eye.y = std::max(eye.y, cameraFloor(eye) + .16f);
    }
    if (showcaseCamera && !firstPerson) {
      // Frame the full stride through the spring-follow camera. Ease back into
      // its normal lens before the first-person switch.
      const float weight = human_char::detail::smooth(std::clamp(float(8.75 - clock) / .65f, 0.f, 1.f));
      V3 focus = rendered.position + human_char::detail::up * .94f;
      view = unit(view + (unit(focus - eye) - view) * weight);
      up = human_char::detail::up;
      fov += (40.f - fov) * weight;
    }
    if (strikeMark) {
      eye = rendered.position - forward * 6.f - body.left * 2.7f + human_char::detail::up * 5.8f;
      view = unit(*strikeMark - eye);
      up = human_char::detail::up;
      fov = 62.f;
    }
    if (portraitCamera) {
      const V3 focus = rendered.position + human_char::detail::up * 1.56f;
      eye = focus + forward * .64f + body.left * .28f + human_char::detail::up * .03f;
      view = unit(focus - eye);
      up = human_char::detail::up;
      fov = 40.f;
    }
    if (heroFrameCamera) {
      const V3 focus = rendered.position + human_char::detail::up * 0.98f;
      eye = focus + forward * 2.15f + body.left * 0.92f + human_char::detail::up * .26f;
      eye.y = std::max(eye.y, cameraFloor(eye) + .35f);
      view = unit(focus - eye);
      up = human_char::detail::up;
      fov = 42.f;
    }
    if (gaitStudy) {
      const V3 focus = rendered.position + human_char::detail::up * .85f;
      eye = focus - body.left * 3.25f + forward * .85f + human_char::detail::up * .18f;
      view = unit(focus - eye);
      up = human_char::detail::up;
      fov = 37.f;
    }
    cameraMount.apply(mountingChanged, poseDt, eye, view, up);
    mountingChanged = false;
    const auto basis = tangent.tangentBasis(eye);
    RenderFrame frame;
    frame.eyeD = basis.up * (double(radius) + eye.y);
    frame.forward = unit(basis.toWorld(view).render());
    frame.right = unit(cross(frame.forward, basis.toWorld(up).render()));
    frame.up = cross(frame.right, frame.forward);
    frame.fov = survey_bike::detail::degrees(fov);
    frame.nearZ = .035f;
    if (headlampEnabled) {
      if (mounted()) {
        const V3 bikeOrigin = bike.chassisOrigin();
        const auto bikeBody = bike.bodyBasis();
        const V3 lampLocal = bikeOrigin + bikeBody.forward * .78f + bikeBody.up * .82f;
        const auto lampBasis = tangent.tangentBasis(lampLocal);
        const Axis lampPosD = lampBasis.up * (double(radius) + lampLocal.y);
        frame.headlamp.originRel = (lampPosD - frame.eyeD).render();
        frame.headlamp.direction = unit(lampBasis.toWorld(unit(bikeBody.forward - bikeBody.up * .12f)).render());
        frame.headlamp.intensity = 1.35f;
        frame.headlamp.outerCos = .78f;
        frame.headlamp.range = 60.f;
        frame.headlamp.color = {1.0f, 0.96f, 0.86f};
      } else {
        const V3 lampLocal = rendered.position + human_char::detail::up * 1.34f + forward * .28f - body.left * .18f;
        const auto lampBasis = tangent.tangentBasis(lampLocal);
        const Axis lampPosD = lampBasis.up * (double(radius) + lampLocal.y);
        const V3 aimLocal = unit(view - human_char::detail::up * .06f);
        frame.headlamp.originRel = (lampPosD - frame.eyeD).render();
        frame.headlamp.direction = unit(lampBasis.toWorld(aimLocal).render());
        frame.headlamp.intensity = 1.15f;
        frame.headlamp.outerCos = .80f;
        frame.headlamp.range = 45.f;
        frame.headlamp.color = {1.0f, 0.96f, 0.88f};
      }
    }
    for (int i = 0; i < 2; ++i) {
      V3 foot = i == 0 ? rendered.anim.leftFoot.targetPos : rendered.anim.rightFoot.targetPos;
      V3 offset = foot - eye;
      float distance = human_char::detail::length(offset);
      human.audio.footDistance[i] = distance;
      human.audio.footPan[i] = dot(basis.toWorld(offset).render(), frame.right) / std::max(.01f, distance);
    }
    using Surface = human_char::SurfaceKind;
    auto &surface = human.audio.surface;
    if (surface != Surface::ShallowWater && surface != Surface::DeepWater) {
      const Axis dir = tangent.toPlanet(rendered.position).dir;
      if (scene.globe.seasonGrid().sample(dir.render()).climate.snowpackM > .025f)
        surface = Surface::Snow;
      else if (scene.voxels.hasColumn(dir) &&
               scene.voxels.sample(scene.voxels.point(dir, rendered.position.y - .08)).material == PlanetVoxels::Basalt)
        surface = Surface::Basalt;
      else if (surface == Surface::Grass && scene.faunaAudio.beds.canopy > .30f)
        surface = Surface::LeafLitter;
    }
    return frame;
  }

  void demoStep(const std::string &shot, float t, float dt) {
    Input walk;
    survey_bike::BikeInput drive;
    if (shot == "human-portrait" || shot == "human-orbital-strike" ||
        shot == "human-highlands" || shot == "human-jungle") {
      step(dt, walk);
      return;
    }
    if (shot == "human-gta-showcase") {
      // Stage the path across the camera, then cut back towards the shore.
      const float curve = human_char::detail::smooth(std::clamp((t - 3.2f) / 1.15f, 0.f, 1.f));
      const float heading = -2.55f + curve * .55f + (t >= 4.35f ? float(pi) : 0.f);
      const float walkStart = human_char::detail::smooth((t - 1.2f) / .38f);
      const float stick = t >= 7.2f ? 0.f : t < 5.2f ? .41f * walkStart : 1.f;
      walk.moveForward = stick * std::cos(heading - human.lookYaw);
      walk.moveRight = -stick * std::sin(heading - human.lookYaw);
      walk.sprint = t >= 6.05f && t < 7.2f;
      walk.togglePerspectivePressed = t >= 8.8f && human.perspective == Perspective::ThirdPersonFar;
      walk.lookPitchDelta = t < .5f ? -.42f * dt : t >= 8.8f ? -1.5f * dt : 0.f;
      walk.lookYawDelta = t >= 7.5f && t < 8.75f ? .91f * dt : 0.f;
    } else if (shot == "human-bike-demo") {
      if (!mounted()) {
        const V3 delta = bike.chassisOrigin() - human.position;
        const float targetYaw = std::atan2(delta.x, delta.z);
        walk.lookYawDelta =
            std::clamp(std::remainder(targetYaw - human.lookYaw, 2.f * float(pi)), -2.f * dt, 2.f * dt);
        walk.moveForward = 1.f;
      }
      walk.interactPressed = !mounted() && nearBike();
      drive.throttle = .85f;
      if (mounted()) {
        walk.lookYawDelta = t < 3.25f ? .95f * dt : 0.f;
        walk.lookPitchDelta = t < 2.4f ? -.34f * dt : 0.f;
      }
    } else if (shot == "human-1pp-demo") {
      walk.lookPitchDelta = t >= .6f && t < 1.8f ? -1.2f * dt : 0.f;
    } else if (shot == "human-slope-demo") {
      walk.moveForward = t < .85f ? .5f : 0.f;
      walk.lookYawDelta = t > .9f && t < 2.f ? -1.32f * dt : 0.f;
      walk.lookPitchDelta = t < 1.f ? -.24f * dt : 0.f;
    } else {
      walk.moveForward = 1.f;
      walk.walkToggle = shot == "human-walk-cycle" && t == 0.f;
      walk.lookPitchDelta = t < .6f ? -.43f * dt : 0.f;
    }
    step(dt, walk, drive);
  }

  void writeMotionSample(std::ostream &out, int frame, const RenderFrame &camera) const {
    const auto *m = rig.motion();
    if (!m)
      return;
    out << frame << ' ' << clock << ' ' << m->range().name << ' ' << int(m->contacts) << ' ' << m->strikes[0]
        << ' ' << m->strikes[1] << ' ' << m->transitions << ' ' << m->position.x << ' ' << m->position.z
        << ' ' << m->yaw;
    for (bool right : {false, true}) {
      V3 p = m->position + motion_matching::turn(rig.ankle(right), m->yaw);
      out << ' ' << p.x << ' ' << p.z;
    }
    out << ' ' << camera.eyeD.x << ' ' << camera.eyeD.y << ' ' << camera.eyeD.z << '\n';
  }

  std::string status() const {
    const char *views[] = {"3PP-Near", "3PP-Far", "1PP"};
    const char *modes[] = {"On foot", "Crouch", "Air", "Vault", "Wade", "Swim", "Riding"};
    std::ostringstream out;
    out << location << " | " << views[int(human.perspective)] << " | " << modes[int(human.mode)] << " | "
        << std::lround(std::abs(mounted() ? bike.speed : human.speed) * 3.6f) << " km/h";
    if (wardrobe)
      out << " | " << human_char::outfitLabel(currentOutfit) << " / " << human_char::presetLabel(currentPreset);
    if (mounted() && bike.tippedOver)
      out << " | [R] Recover";
    if (canDismount())
      out << " | [E] Dismount";
    else if (!mounted() && nearBike())
      out << " | [E] Mount Bike";
    out << "  |  F orbital strike   Shift+F " << mining::tools[scene.strikePower].name;
    return out.str();
  }
};

inline int runPlanetHumanMode(Options o, Display &display) {
  PlanetScene scene(o.overlay, o.manifest.masterSeed, configuredMoons(o), o.outposts);
  if (o.shot == "human-orbital-strike") o.start += 3020.f;
  o.start = float(scene.phaseTime(o.start, o.tidePhase));
  const bool capture = !o.capture.empty();
  scene.offline = capture;
  if (!capture) scene.openTerrainSave(o.terrainSaveKey);
  scene.windScale = o.wind;
  scene.post.bloomOn = o.bloom;
  const fs::path manifest = o.propsManifest.empty() ? fs::path("assets/world-props.json") : o.propsManifest;
  if (fs::exists(manifest) || !o.propsManifest.empty())
    scene.props.loadManifest(manifest, [&](V3 d) { return scene.floorAt(d); });
  PlanetHumanMode mode(scene, o);
  PlanetHumanSound footsteps;
  PlanetBikeSound engine;
  WindAudio habitat;
  cliff_flight::Controls controls;
  if (capture)
    fs::create_directories(o.capture);
  else {
    footsteps.open();
    habitat.open();
    engine.open();
    controls.open();
  }
  const char *bookmarks[] = {"world",      "world-basin",  "world-falls",
                             "world-cave", "world-plains", "world-headwaters",
                             "world-lake", "world-gate",   "world-ice"};
  const bool gaitStudy = isHumanGaitStudy(o.shot);
  const bool showcase = o.shot == "human-gta-showcase";
  std::ofstream trace, audioCapture;
  std::optional<HumanFoley> captureVoice;
  std::vector<float> stereo, surroundings;
  if (capture && showcase) {
    captureVoice.emplace();
    trace.exceptions(std::ios::badbit | std::ios::failbit);
    trace.open(o.capture / "motion.txt");
    audioCapture.exceptions(std::ios::badbit | std::ios::failbit);
    audioCapture.open(o.capture / "human-stereo.f32", std::ios::binary);
    trace << "frame time range contacts strikeL strikeR transitions rootX rootZ yaw ankleLX ankleLZ ankleRX "
             "ankleRZ eyeX eyeY eyeZ\n";
    trace << std::setprecision(14);
  }
  bool scripted = o.shot != "human", muted = false, drag = false;
  float mouseTravel = 0.f;
  int frame = 0, tick = 0;
  double elapsed = 0., time = o.start, nextTitle = 0.;
  modes::ModeStateMachine modeMachine;
  modeMachine.setInitialMode(mode.mounted() ? modes::GameplayMode::HumanOnBike
                                            : modes::GameplayMode::HumanOnFoot);
  modes::ModeCameraBlender camBlender;
  modes::ModeAudioHandoff audioHandoff;
  scene.showModeHud = !capture;
  PlaytestRuntime playtest;
  playtest.open(o, display, scene);
  auto humanPlaytestState = [&](const RenderFrame *cam = nullptr) {
    const auto &hv = mode.human.velocity;
    const double spd = mode.mounted() ? double(std::abs(mode.bike.speed))
                                      : std::sqrt(double(dot(hv, hv)));
    const std::string placeLabel =
        (mode.location && mode.location[0]) ? std::string(mode.location) : o.shot;
    return scene.buildPlaytestState(
        o.shot, placeLabel,
        modes::modeName(modeMachine.current()), time, spd, cam);
  };
  Uint64 last = SDL_GetTicksNS();
  while (true) {
    human_char::HumanInput input;
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      if (event.type == SDL_EVENT_QUIT || (event.type == SDL_EVENT_KEY_DOWN && event.key.key == SDLK_ESCAPE))
        return 0;
      if (playtest.active() && event.type == SDL_EVENT_KEY_DOWN &&
          !event.key.repeat && event.key.key == SDLK_GRAVE) {
        playtest.toggleVoice(scene, humanPlaytestState());
        continue;
      }
      if (capture)
        continue;
      if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat && event.key.key == SDLK_F6) {
        auto tr = modeMachine.toggleOutpostEditor(true);
        if (tr.changed) {
          drag = false;
          SDL_SetWindowRelativeMouseMode(display.win, false);
          auto curPose = camBlender.initialized() ? camBlender.lastOutput()
                                                  : scene.currentCameraPose();
          camBlender.beginTransition(curPose, tr.blendDurationSec);
          audioHandoff.triggerModeSwitch();
          habitat.beginModeHandoff();
          if (tr.to == modes::GameplayMode::OutpostEditor) {
            mode.snapshotEntityState(modeMachine.parked());
            mode.setActive(false);
            scene.enterOutpostEditorFrom(o.manifest, curPose, 24.);
          } else {
            scene.exitOutpostEditor();
            mode.setActive(true);
          }
          nextTitle = 0.;
        }
        continue;
      }
      if (modeMachine.current() == modes::GameplayMode::OutpostEditor &&
          scene.outpostEditorActive && scene.outpostEditor) {
        auto &editor = *scene.outpostEditor;
        auto groundFn = [&](Axis d) { return double(scene.floorAt(d.render())); };
        if (event.type == SDL_EVENT_MOUSE_WHEEL) {
          double delta = event.wheel.direction == SDL_MOUSEWHEEL_FLIPPED ? -event.wheel.y : event.wheel.y;
          scene.outpostCamera.zoom(delta);
          continue;
        } else if (event.type == SDL_EVENT_MOUSE_MOTION) {
          if (event.motion.state & SDL_BUTTON_RMASK) {
            scene.outpostCamera.orbit(event.motion.xrel, event.motion.yrel);
            continue;
          } else if (event.motion.state & SDL_BUTTON_MMASK) {
            double panScale = scene.outpostCamera.distance * 0.0022;
            scene.outpostCamera.pan(event.motion.yrel * panScale, -event.motion.xrel * panScale, groundFn);
            continue;
          }
        } else if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat) {
          auto k = event.key.key;
          std::string error;
          if (k == SDLK_G) scene.outpostGizmoMode = outpost::GizmoMode::Translate;
          else if (k == SDLK_R) scene.outpostGizmoMode = outpost::GizmoMode::Rotate;
          else if (k == SDLK_H) scene.showModeHud = !scene.showModeHud;
          else if (k == SDLK_M) muted = !muted;
          else if (k == SDLK_S) {
            fs::path target = o.outpostPath.empty() ? fs::path("outpost-layout.json") : o.outpostPath;
            outpost::save(target, editor.manifest(), error);
          }
          continue;
        }
        continue;
      }
      if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat) {
        auto k = event.key.key;
        if (event.key.key == SDLK_F)
          scene.orbitalKey(event.key.mod & SDL_KMOD_SHIFT);
        if (k >= SDLK_1 && k <= SDLK_9) {
          mode.visit(bookmarks[k - SDLK_1], time);
          scripted = false;
          if (playtest.active())
            playtest.recordEvent("teleport", humanPlaytestState(),
                                 bookmarks[k - SDLK_1]);
        }
        input.jumpPressed |= k == SDLK_SPACE;
        input.interactPressed |= k == SDLK_E;
        input.togglePerspectivePressed |= k == SDLK_V;
        input.walkToggle |= k == SDLK_LALT;
        input.reset |= k == SDLK_R;
        if (k == SDLK_O) {
          mode.cycleOutfit();
          nextTitle = 0.;
        }
        if (k == SDLK_P) {
          mode.cyclePreset();
          nextTitle = 0.;
        }
        if (k == SDLK_H)
          scene.showModeHud = !scene.showModeHud;
        if (k == SDLK_M)
          muted = !muted;
        if (k == SDLK_L)
          mode.headlampEnabled = !mode.headlampEnabled;
      } else if (event.type == SDL_EVENT_GAMEPAD_ADDED)
        controls.open();
      else if (event.type == SDL_EVENT_GAMEPAD_REMOVED)
        controls.disconnected(event.gdevice.which);
      else if (event.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN && controls.pad &&
               event.gbutton.which == SDL_GetGamepadID(controls.pad)) {
        auto b = event.gbutton.button;
        input.togglePerspectivePressed |= b == SDL_GAMEPAD_BUTTON_NORTH;
        input.interactPressed |= b == SDL_GAMEPAD_BUTTON_WEST;
        input.jumpPressed |= b == SDL_GAMEPAD_BUTTON_SOUTH;
        input.walkToggle |= b == SDL_GAMEPAD_BUTTON_LEFT_STICK;
      } else if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN && event.button.button == SDL_BUTTON_LEFT) {
        drag = true;
        mouseTravel = 0.f;
      } else if (event.type == SDL_EVENT_MOUSE_BUTTON_UP && event.button.button == SDL_BUTTON_LEFT) {
        if (drag && mouseTravel < 4.f)
          SDL_SetWindowRelativeMouseMode(display.win, !SDL_GetWindowRelativeMouseMode(display.win));
        drag = false;
      } else if (event.type == SDL_EVENT_MOUSE_MOTION) {
        if (drag)
          mouseTravel += std::abs(event.motion.xrel) + std::abs(event.motion.yrel);
        if (drag || SDL_GetWindowRelativeMouseMode(display.win) || (event.motion.state & SDL_BUTTON_RMASK)) {
          input.lookYawDelta -= event.motion.xrel * .003f;
          input.lookPitchDelta -= event.motion.yrel * .003f;
        }
      } else if (event.type == SDL_EVENT_WINDOW_FOCUS_LOST)
        drag = false;
    }
    const Uint64 now = SDL_GetTicksNS();
    const float dt = capture ? 1.f / o.fps : std::min(.05f, float((now - last) * 1e-9));
    last = now;
    const double previous = time;
    const bool inEditor = modeMachine.current() == modes::GameplayMode::OutpostEditor;
    auto drive = inEditor ? survey_bike::BikeInput{} : readBikeControls(controls, dt, mode.bike.speed);
    drive.leanBias = 0.f; // E belongs to dismount in human mode.
    if (!capture && !inEditor) {
      const auto flags = controls.read();
      const bool *k = SDL_GetKeyboardState(nullptr);
      input.moveForward = flags.pitch;
      input.moveRight = flags.bank;
      input.sprint = k[SDL_SCANCODE_LSHIFT] ||
                     (controls.pad && SDL_GetGamepadButton(controls.pad, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER));
      input.crouch = k[SDL_SCANCODE_C] || k[SDL_SCANCODE_LCTRL] ||
                     (controls.pad && SDL_GetGamepadButton(controls.pad, SDL_GAMEPAD_BUTTON_EAST));
      input.aimHeld =
          (SDL_GetMouseState(nullptr, nullptr) & SDL_BUTTON_RMASK) ||
          (controls.pad && SDL_GetGamepadAxis(controls.pad, SDL_GAMEPAD_AXIS_LEFT_TRIGGER) > 5000);
      input.lookYawDelta += drive.lookYawDelta;
      input.lookPitchDelta += drive.lookPitchDelta;
      if (input.moveForward || input.moveRight || input.interactPressed || input.reset || input.jumpPressed ||
          input.togglePerspectivePressed || input.lookYawDelta || input.lookPitchDelta || input.crouch)
        scripted = false;
    }
    if (inEditor) {
      const bool *keys = SDL_GetKeyboardState(nullptr);
      double panSpeed = std::max(4., scene.outpostCamera.distance * 0.85) *
                        (keys[SDL_SCANCODE_LSHIFT] ? 2.5 : 1.0) * dt;
      double fwd = double(keys[SDL_SCANCODE_W] || keys[SDL_SCANCODE_UP]) -
                   double(keys[SDL_SCANCODE_S] || keys[SDL_SCANCODE_DOWN]);
      double side = double(keys[SDL_SCANCODE_D] || keys[SDL_SCANCODE_RIGHT]) -
                    double(keys[SDL_SCANCODE_A] || keys[SDL_SCANCODE_LEFT]);
      auto groundFn = [&](Axis d) { return double(scene.floorAt(d.render())); };
      if (fwd != 0. || side != 0.)
        scene.outpostCamera.pan(fwd * panSpeed, side * panSpeed, groundFn);
      scene.outpostCamera.step(dt, groundFn, scene.camera);
      time += dt;
    } else if (scripted && !capture) {
      mode.demoStep(o.shot, float(elapsed), dt);
      elapsed += dt;
      time += dt;
      scripted = elapsed < (showcase ? 10. : o.shot == "human-water-demo" ? 8. : 4.);
    } else if (capture && o.shot == "human-orbital-strike") {
      if (frame == 0) {
        mode.step(.05f, {});
        scene.triggerOrbitalStrike(mode.pose());
      }
      const double interval = frame == 0 ? 3.2 : 1. / o.fps;
      const auto view = mode.pose();
      scene.stepOrbitalStrike(interval, false, true, false, &view);
      mode.step(dt, {});
      time += interval;
    } else if (scripted && showcase) {
      elapsed = double(frame) / o.fps;
      mode.demoStep(o.shot, float(elapsed), dt);
      time = o.start + elapsed;
    } else if (scripted) {
      int duration = o.shot == "human-water-demo" ? 8 * 120 : 4 * 120;
      elapsed = o.frames == 1 ? (o.shot == "human-water-demo" ? 2.3 : 2.95)
                              : double(frame) * duration / ((o.frames - 1) * 120.);
      if (gaitStudy)
        elapsed = 1.5 + double(frame) / (o.frames * std::max(1.f, mode.human.anim.strideSpeed));
      const int target = std::min(duration, int(std::lround(elapsed * 120.)));
      while (tick < target) {
        mode.demoStep(o.shot, tick++ / 120.f, 1.f / 120.f);
        // A sparse still capture may skip several seconds between images.
        // Replay the animation as well as physics before sampling the final pose.
        if (!gaitStudy && tick < target && tick % 2 == 0)
          mode.pose();
      }
      time = o.start + tick / 120.;
    } else {
      mode.step(dt, input, drive);
      time += dt;
    }
    if (!inEditor) {
      auto mt = modeMachine.syncMountState(mode.mounted(), false);
      if (mt.changed) {
        audioHandoff.triggerModeSwitch();
        habitat.beginModeHandoff();
      }
    }
    int w, h;
    SDL_GetWindowSizeInPixels(display.win, &w, &h);
    if (w <= 0 || h <= 0) {
      SDL_Delay(20);
      continue;
    }
    RenderFrame camera =
        inEditor
            ? [&] {
                RenderFrame rf{};
                auto p = modes::poseFromFlightFrame(scene.camera, scene.fov(), 0.20f);
                modes::applyToRenderFrame(p, rf);
                return rf;
              }()
            : mode.pose(gaitStudy, capture && gaitStudy ? float(frame) / o.frames : -1.f);
    if (!capture) {
      auto targetPose = modes::fromRenderFrame(camera);
      auto blendedPose = camBlender.evaluate(
          targetPose, dt, [&](Axis dir) { return double(scene.floorAt(dir.render())); });
      modes::applyToRenderFrame(blendedPose, camera);
      auto hudIn = inEditor ? [&] {
        modes::ModeHudInputs hi;
        hi.mode = modes::GameplayMode::OutpostEditor;
        hi.gizmoRotate = scene.outpostGizmoMode == outpost::GizmoMode::Rotate;
        hi.orbitDistanceM = scene.outpostCamera.distance;
        return hi;
      }() : mode.hudInputs();
      scene.modeHud = modes::buildModeHud(hudIn);
      if (now * 1e-9 >= nextTitle) {
        SDL_SetWindowTitle(display.win,
                           inEditor
                               ? modes::formatUnifiedWindowTitle(scene.modeHud, mode.location).c_str()
                               : mode.status().c_str());
        nextTitle = now * 1e-9 + .2;
      }
    }
    if (!capture && !inEditor)
      scene.stepOrbitalStrike(dt, SDL_GetKeyboardState(nullptr)[SDL_SCANCODE_F], muted, true, &camera);
    scene.water.listen(!muted && (!capture || showcase));
    if (capture && frame == 0)
      scene.warmup(w, h, time, 10, &camera);
    else if (capture && scripted && o.frames < 30)
      scene.resetTemporal();
    if (playtest.active())
      playtest.syncHud(scene, dt);
    const auto cpuDrawStart = std::chrono::steady_clock::now();
    scene.draw(w, h, time, time - previous, &camera);
    const double drawCpuMs = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - cpuDrawStart)
                                 .count();
    if (playtest.active()) {
      playtest.recordFrame(scene.buildPlaytestFrameMetrics(drawCpuMs, dt),
                           humanPlaytestState(&camera));
    }
    if (!capture || showcase) {
      auto water = scene.listenerWater();
      const auto mix = FlightFeel{}.wind(scene.listenerAir(time));
      if (!capture) {
        auto eyePose = modes::fromRenderFrame(camera);
        audioHandoff.update(eyePose, modeMachine.current(),
                            double(scene.floorAt(normalized(camera.eyeD).render())),
                            water.seaDepth, dt, muted);
        engine.update(mode.bike.audioTelemetry(), audioHandoff.bikeEngineGain());
        footsteps.update(mode.human.audio, audioHandoff.humanFoleyGain());
        habitat.update(float(time), mix.ambient, muted, &water, nullptr, &scene.faunaAudio);
      } else {
        mode.writeMotionSample(trace, frame, camera);
        const int64_t hz = HumanFoley::sampleRate;
        const int count = int((frame + 1LL) * hz / o.fps - int64_t(frame) * hz / o.fps);
        stereo.resize(size_t(count) * HumanFoley::channels);
        surroundings.resize(stereo.size());
        captureVoice->synthesize(stereo.data(), count, mode.human.audio);
        habitat.render(surroundings.data(), count, float(time), mix.ambient, &water, nullptr, &scene.faunaAudio);
        for (size_t i = 0; i < stereo.size(); ++i)
          stereo[i] = living_audio::Mixer::softCeiling(
              surroundings[i] + (mode.mounted() ? 0.f : stereo[i]), .72f, .885f);
        audioCapture.write(reinterpret_cast<const char *>(stereo.data()), stereo.size() * sizeof(float));
      }
    }
    if (capture) {
      capturePng(o.capture, frame, w, h);
      if (auto err = glGetError(); err != GL_NO_ERROR)
        throw std::runtime_error("Human capture OpenGL error " + std::to_string(err));
      std::clog << mode.status() << '\n';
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
