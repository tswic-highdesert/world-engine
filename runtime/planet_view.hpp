#pragma once
#include "gpu_profiler.hpp"
#include "planet_biosphere.hpp"
#include "planet_cliffs.hpp"
#include "planet_skeleton_view.hpp"
#include "planet_dust.hpp"
#include "planet_flight_feel.hpp"
#include "planet_frame.hpp"
#include "planet_ocean_shaders.hpp"
#include "planet_post.hpp"
#include "planet_jungle_props.hpp"
#include "planet_jungle_foliage.hpp"
#include "planet_highlands_props.hpp"
#include "planet_desert_props.hpp"
#include "planet_woodland_foliage.hpp"
#include "planet_woodland_props.hpp"
#include "planet_runner_view.hpp"
#include "creature_session.hpp"
#include "planet_sites.hpp"
#include "planet_photo_mode.hpp"
#include "planet_surface.hpp"
#include "planet_voxel_mesh.hpp"
#include "planet_voxel_study.hpp"
#include "planet_water.hpp"
#include "planet_tide_view.hpp"
#include "planet_tides_shaders.hpp"
#include "planet_watershed.hpp"
#include "planet_weather.hpp"
#include "planet_weathering_fixture.hpp"
#include "wind_audio.hpp"
#include "planet_reef_props.hpp"
#include "planet_shore_props.hpp"
#include "planet_riparian_foliage.hpp"
#include "planet_micro_detail.hpp"
#include "planet_micro_critters.hpp"
#include "planet_micro_gossamer.hpp"
#include "planet_micro_water_fx.hpp"
#include "planet_micro_disturbance.hpp"
#include "planet_marine_specimen_layer.hpp"
#include "planet_wildlife_view.hpp"
#include "orbital_mining_callout.hpp"
#include "outpost_structures.hpp"
#include "outpost_gizmo.hpp"
#include "planet_mode_handoff.hpp"
#include "scout_hud.hpp"
#include <fstream>
#include <functional>
#include <optional>
#include <string_view>

namespace planet {
inline tides::MoonSystem configuredMoons(const Options &o) {
  auto system = o.moons == "none" ? tides::noMoons()
              : o.moons == "single" ? tides::singleMoon()
              : o.moons == "tyrant" ? tides::tyrantMoon()
                                    : tides::heroMoons();
  system.gain *= o.tideGain;
  return system;
}
// OUTCROP_PREPARE_PROFILE=<ms> prints every streaming stage of a frame that
// takes longer than that on the main thread.
struct CpuMarks {
  static double threshold() {
    static const double ms = [] {
      const char *v = std::getenv("OUTCROP_PREPARE_PROFILE");
      return v ? std::max(0., std::atof(v)) : -1.;
    }();
    return ms;
  }
  std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
  void mark(const char *stage) {
    if (threshold() < 0.)
      return;
    auto now = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(now - last).count();
    if (ms >= threshold())
      std::fprintf(stderr, "prepare %-18s %7.2f ms\n", stage, ms);
    last = now;
  }
};

class PlanetScene {
  friend class PlanetGroundMode;
  friend class PlanetHumanMode;
  friend class PlanetBikeMode;
  friend class PlanetScoutMode;
  friend class PlanetMiningMode;
  friend class PlanetStripMiningMode;
  std::function<void(const RenderFrame &)> onThermal;
  Watershed local;
  Surface globe;
  tides::TideField tidalField;
  tides::TideGpu tidalGpu;
  hiz::Pyramid hizPyramid;
  MicroHydrator wildlife{globe.faunaSim(), globe.seasonGrid()};
  SkeletonRenderer skeletons;
  EcosystemQuery wildlifeSites{globe.field()};
  struct ContactPatch {
    PlanetRunner::Pose frame;
    cliff_flight::ContactMesh mesh;
  };
  std::vector<ContactPatch> contactPatches;
  uint64_t contactSolidsRevision = 0;
  ContactPatch &contactsAt(Axis point) {
    // Streamed biome solids changed: patches built before may miss them.
    if(solid_props::registry().revision()!=contactSolidsRevision){
      contactPatches.clear();
      contactSolidsRevision=solid_props::registry().revision();
    }
    for(auto &p:contactPatches)
      if(skeleton::magnitude(point-p.frame.origin)<15.) return p;
    if(contactPatches.size()>=32) contactPatches.erase(contactPatches.begin());
    auto &patch=contactPatches.emplace_back();
    Axis up=normalized(point), east=skeleton::tangent({1,0,0},up);
    patch.frame={point,east,up,wedge(up,east)};
    PlanetRunner::buildContactMesh(patch.mesh,patch.frame,{},globe.field(),wildlifeSites,true,
                                  nullptr,nullptr,&voxels);
    return patch;
  }
  FaunaSurfaces faunaSurfaces(double time) {
    return {
      [this](Axis n){
        if(inner(n-camera.radial,n-camera.radial)*double(radius)*radius<55.*55.)
          return rider.contactFloor(n,camera.altitude);
        return double(floorAt(n.render()));
      },
      [this,time](Axis n){
        double reference = PlanetWater::referenceLevel(n.render());
        return floorAt(n.render()) < tideOffset(n, time) + 1.
                   ? reference + sampleOcean(n * radius, time).height : reference;
      },
      [this](Axis p,Axis dir,double reach)->std::optional<skeleton::Hit>{
        auto &patch=contactsAt(p);
        auto &f=patch.frame;
        auto h=PlanetRunner::raycastContactMesh(&patch.mesh,f.local(p-f.origin),f.local(dir),reach);
        if(h.found) return skeleton::Hit{f.point(h.point,{}),axis(f.turn(h.normal)),h.bark};
        return {};
      },
      [this,time](Axis p){
        Axis n=normalized(p), core{};
        float lift=convection(n*radius,n,time,core);
        auto air=sampler.at(n.render(),skeleton::magnitude(p)-radius,10,time);
        auto wind=globe.field().terrain.windMain;
        return skeleton::tangent(Axis{wind.x,wind.y,wind.z},n)*2.+
               n*(lift*(1-air.rain)*std::max(0.f,dot(n.render(),sunDirection(time))))+
               skeleton::direction(core,{})*lift;
      },
      [this,time](Axis p){
        if(!weather.extremeWeatherConfig().active())
          return 0.f;
        V3 dir=normalized(p).render();
        float natural=localDustStrength(dustFront(time),dir,0.f);
        return extreme_weather::desertWildlifeShelterDrive(
            weather.extremeWeatherConfig(),natural);
      }
    };
  }
  flora::Biosphere biosphere;
  Cliffs cliffs{globe};
  std::unique_ptr<VoxelRenderer> earth;
  int activeVolumes = 0, activeCameraVolumes = 0;
  std::array<float, 4> activeVolumeBounds{0.f, 0.f, 0.f, 0.f};
  std::array<float, 4> activeCameraVolumeBounds{0.f, 0.f, 0.f, 0.f};
  uint64_t propTerrainRevision = 0;
  Weather weather;
  WeatheringField weathering;
  ObstacleStamp editStamp, streamStamp, weatherStreamStamp;
  // The overhead weather raster uses rolling strips as deterministic foliage
  // nurseries scroll, resetting all three levels only on real edits or
  // streamed non-nursery geometry changes (cliffs, props, active transitions).
  uint64_t weatherObstacleGeneration() const {
    return editStamp.generation + weatherStreamStamp.generation;
  }
  WeatherLedger ledger;
  std::unique_ptr<WeatherScript> weatherScript;
  std::unique_ptr<WeatherFixture> fixture;
  double weatherOffset = 0, ledgerClock = -1e30;
  Axis ledgerCentre{};

  Shadows shadows;
  RovShadowMaps rovShadows;
  SkyIBL ibl;
  std::array<watershed::Site, 9> sites;
  AirSampler sampler;
  Axis drawnEye{0, radius, 0};
  double drawnTime = 0, drawnReach = 0;
  bool settling = false, placed = true;

  bool brushStudy = false;
  std::function<flora::BrushBody()> vehicleBrush;
  std::optional<Axis> humanShadowFocus;
  uint32_t lastBrushPaw = 0;

  flora::BrushBodies foliageBodies(const RenderFrame &f, double agl, bool cut) {
    flora::BrushBodies bodies{};
    if (vehicleBrush) {
      bodies[8] = vehicleBrush();
    } else if (rider.active()) {
      const auto &runner = rider.runner;
      const auto &s = runner.state;
      if (runner.around.clearance < 1.4 && runner.around.clearance > -1.) {
        auto pose = runner.pose();
        auto body = [&](int slot, V3 position, float radius, float height,
                        float pulse) {
          bodies[slot] = {pose.point(position, s.pos),
                          pose.turn(s.velocity),
                          radius,
                          height,
                          pulse,
                          flora::BodyType::Runner};
        };
        body(1, s.pos, .18f, .32f, s.impact);
        body(2,
             s.frame.toWorldPoint(s.pos, {.035f * s.rig.head.x, .06f, -.19f}),
             .12f, .22f, 0);
        body(3,
             s.frame.toWorldPoint(
                 s.pos, {.13f * s.rig.tail.x, .07f * s.rig.tail.y, .36f}),
             .09f, .15f, 0);
        std::array<float, 4> pulses{};
        for (const auto &e : s.pawEvents)
          if (!cut && e.seq > lastBrushPaw && e.seq <= s.pawEventCount)
            pulses[e.limb] = std::max(pulses[e.limb], e.impulse);
        for (int i = 0; i < 4; ++i)
          body(4 + i, s.limbs[i].worldGrip, .06f, .10f, pulses[i]);
      }
      lastBrushPaw = s.pawEventCount;
    } else if (!brushStudy && agl >= 0. && agl < 3.) {
      Axis feet = f.eyeD - normalized(f.eyeD) * agl;
      bodies[0] = {feet, {}, .32f, 1.75f, 0, flora::BodyType::Player};
    }
    for(auto &a:wildlife.active()) {
      auto habitat=traits(a.species).habitat;
      if((habitat!=Habitat::Land && habitat!=Habitat::Litter) ||
         skeleton::magnitude(a.base-f.eyeD)>95.) continue;
      const auto &rig=skeleton::rigFor(a.species);
      bodies[9+a.brushSlot]={a.base,a.velocity.render(),rig.width*a.scale*1.65f,
                      rig.bodyHeight*a.scale,0,flora::BodyType::Fauna,
                      (uint64_t(a.cohort)<<32)|a.index};
    }
    return bodies;
  }

  SkyProbeBindings buildSkyProbe(const RenderFrame &frame, double time, double clearance) {
    weather.rainExposure = clearance < -1. ? 0.f : 1.f;
    const V3 *sunOverride =
        (photoMode.active && photoMode.sunOverrideActive) ? &frame.sun : nullptr;
    auto sky =
        weather.currentSkyProbe(frame.eye, time, frame.sunOcclusion, sunOverride);
    // SkyIBL integrates across all solar elevations in one 3D table so orbital
    // views light noon and terminator simultaneously; supply daylight reference
    // basis colors while preserving live wetness, dust, lightning and sky LUT.
    sky.zenithColor = {.040f, .090f, .105f};
    sky.horizonColor = {.220f, .360f, .360f};
    sky.groundBounce = {.11f, .10f, .08f};
    sky.sunTransmittance = {1.f, 1.f, 1.f};
    return sky;
  }

  float cameraFov = 1.f;
  bool eclipsePhotography = false;
  bool canyonMapped = false;
  std::vector<PlanetVoxels::Edit> canyonEdits;
  void installGeologyEdits() {
    auto stamps = caves.collectEdits();
    stamps.insert(stamps.end(), canyonEdits.begin(), canyonEdits.end());
    if (!stamps.empty())
      voxels.installGeology(std::move(stamps));
  }
  void hydrateCanyon(Axis viewer) {
    const Axis site=normalized({.084104404,.204855037,-.975172222});
    if(canyonMapped || inner(site,viewer)<.9999995) return;
    Axis across=normalized(wedge({-.16,-.97,-.21},site)), strike=wedge(site,across);
    auto point=[&](double x,double z,double h) {
      return normalized(site+(across*x+strike*z)*(1./radius))*(radius+h);
    };
    // A gallery through the basalt nose and an intersecting downslope
    // opening. The roof and side piers belong to the native heightfield.
    using V=PlanetVoxels;
    canyonEdits = {
      {V::Carve,V::Basalt,point(-2.,6.,-17.),point(-2.4,22.,-18.4),2.1,.44,{}},
      {V::Carve,V::Basalt,point(-7.,13.,-17.2),point(.2,14.4,-17.6),2.0,.38,{}}};
    installGeologyEdits();
    canyonMapped=true;
  }

  void cameraBasis(RenderFrame &frame) const {
    frame.forward = camera.forward();
    frame.right = camera.right();
    frame.up = camera.up();
    if (feel.yaw != 0 || feel.pitch != 0 || feel.roll != 0) {
      frame.forward = unit(frame.forward + frame.right * float(feel.yaw) +
                           frame.up * float(feel.pitch));
      V3 level = unit(cross(frame.forward, frame.up)),
         over = cross(level, frame.forward);
      float c = float(std::cos(feel.roll)), s = float(std::sin(feel.roll));
      frame.right = level * c - over * s;
      frame.up = over * c + level * s;
    }
    frame.fov = cameraFov + float(feel.widen);
  }

  bool localCoordinates(Axis d, double height, V3 &p) const {
    if (d.y < .998)
      return false;
    p = {float(double(radius) * d.x / d.y), float(height), float(double(radius) * d.z / d.y)};
    return std::max(std::abs(p.x), std::abs(p.z)) < 16000.f;
  }
  bool localCoordinates(V3 d, double height, V3 &p) const {
    return localCoordinates(axis(d), height, p);
  }

public:
  // Read-only planet data for tools and tests.
  const Geography &land() const { return globe.field(); }
  auto seasonAt(V3 direction) { return globe.seasonGrid().sample(direction); }

  caves::CaveNetwork caves;
  std::unique_ptr<caves::CaveRenderer> caveRenderer;
  PlanetVoxels voxels{[this](Axis d) { return globe.field().elevation(d); },
                      [this](Axis d) {
                        auto p = globe.province(d.render());
                        return p.belt > .4f   ? PlanetVoxels::Basalt
                               : p.dry > .5f  ? PlanetVoxels::Gravel
                               : p.wet > .55f ? PlanetVoxels::Sandstone
                                              : PlanetVoxels::Highland;
                      }};
  fs::path terrainSave;
  uint64_t terrainSeed = 0;
  void openTerrainSave(uint64_t seed) {
    terrainSeed = seed;
    if (char *pref = SDL_GetPrefPath("Outcrop", "Worlds")) {
      terrainSave = fs::path(pref) / ("terrain-" + std::to_string(seed) + ".pvxl");
      SDL_free(pref);
      std::error_code ec;
      if (fs::exists(terrainSave, ec) && !voxels.load(terrainSave, seed)) {
        auto kept = terrainSave;
        kept += ".invalid";
        fs::rename(terrainSave, kept, ec);
        std::fprintf(stderr, "Ignoring invalid terrain edit file %s%s\n",
                     terrainSave.string().c_str(), ec ? "" : " (kept as .invalid)");
      }
    }
  }
  void saveTerrain() const {
    if (!terrainSave.empty() && !voxels.save(terrainSave, terrainSeed))
      std::fprintf(stderr, "Could not save terrain edits to %s\n", terrainSave.string().c_str());
  }
  std::unique_ptr<mining::OnDemandStrike> orbitalStrike;
  Axis lastViewEyeD{};
  V3 lastViewForward{}, lastViewRight{}, lastViewUp{};
  double lastViewAltitude = 0.;
  bool hasLastView = false;
  int strikePower = 2;
  bool strikeRequested = false;
  FlightFrame camera;
  PlanetPostPipeline post;
  std::unique_ptr<outpost::Editor> outpostEditor;
  outpost::StructureRenderer outpostStructures;
  outpost::GizmoRenderer outpostGizmo;
  outpost::OrbitCamera outpostCamera;
  outpost::GizmoMode outpostGizmoMode = outpost::GizmoMode::Translate;
  outpost::GizmoAxis outpostHoveredAxis = outpost::GizmoAxis::None;
  outpost::GizmoDragState outpostDrag;
  std::string selectedOutpost;
  bool outpostEditorActive = false;
  int outpostPlaceKind = 0; // 0=Hab+Pad, 1=Tower, 2=Wall, 3=FlattenPad, 4=GradeRamp, 5=CarveTrench
  std::function<void()> pendingOutpostAction;
  const outpost::PreparedOverlay *outpostOverlay() const { return globe.field().outpostOverlay(); }
  void syncOutpostStructures() {
    if (outpostEditor)
      outpostStructures.sync(outpostEditor->manifest(), globe.field());
  }
  void initOutpostEditor(const outpost::Manifest &initial) {
    outpostEditor = std::make_unique<outpost::Editor>(initial,
        [this](const outpost::Manifest &diff, std::string &error) {
          bool active = !diff.stamps.empty() || !diff.structures.empty();
          if (active) local.prepareOutpostPrograms();
          const auto &history = globe.field().outpostChanges().history;
          size_t first = history.size();
          if (!globe.setOutposts(diff, error)) return false;
          if (first < history.size()) {
            auto touched = [&](Axis d, double reach) {
              return std::any_of(history.begin()+first, history.end(), [&](const auto &c) {
                return c.intersects(d, reach);
              });
            };
            voxels.baseChanged(touched);
            contactPatches.erase(std::remove_if(contactPatches.begin(), contactPatches.end(),
              [&](const ContactPatch &p) { return touched(p.frame.up, 100.); }), contactPatches.end());
          }
          local.useOutposts(active);
          outpostStructures.sync(diff, globe.field());
          return true;
        });
    syncOutpostStructures();
  }
  void ensureOutpostEditor(const WorldSeed &seed) {
    if (outpostEditor)
      return;
    outpost::Manifest empty;
    empty.version = 2;
    empty.seed = seed.masterSeed;
    empty.worldLock = seed_io::encode(seed);
    initOutpostEditor(empty);
  }
  std::optional<outpost::GizmoFrame> currentGizmoFrame(Axis eyeD) const {
    if (!outpostEditorActive || !outpostEditor || selectedOutpost.empty())
      return std::nullopt;
    auto rec = outpostEditor->findRecord(selectedOutpost);
    if (!rec)
      return std::nullopt;
    auto ground = [this](Axis d) { return globe.field().surfaceHeight(d); };
    outpost::Pose pose{};
    bool snapN = false;
    double minScale = 1.6;
    std::visit(
        [&](const auto &item) {
          pose = item.pose;
          double r = std::max(item.footprint.halfLength, item.footprint.halfWidth) *
                     item.pose.scale;
          minScale = std::max(2.0, std::min(r * 1.18, 9.5));
          if constexpr (std::is_same_v<std::decay_t<decltype(item)>,
                                       outpost::Structure>) {
            snapN = item.snapNormal;
          }
        },
        *rec);
    return outpost::makeGizmoFrame(pose, snapN, ground, eyeD, minScale);
  }
  void toggleOutpostEditor(const WorldSeed &seed) {
    if (!outpostEditorActive) {
      ensureOutpostEditor(seed);
      auto ground = [this](Axis d) { return globe.field().surfaceHeight(d); };
      outpostCamera.enterFrom(camera, ground);
      outpostEditorActive = true;
      outpostDrag = {};
      outpostHoveredAxis = outpost::GizmoAxis::None;
      if (selectedOutpost.empty() && outpostEditor) {
        const auto &m = outpostEditor->manifest();
        if (!m.structures.empty())
          selectedOutpost = m.structures.front().id;
        else if (!m.stamps.empty())
          selectedOutpost = m.stamps.front().id;
      }
    } else {
      outpostEditorActive = false;
      outpostCamera.active = false;
      outpostDrag = {};
      outpostHoveredAxis = outpost::GizmoAxis::None;
    }
    resetTemporal();
  }
  void enterOutpostEditorFrom(const WorldSeed &seed,
                              const modes::ModeCameraPose &fromPose,
                              double minOrbitDist = 0.) {
    ensureOutpostEditor(seed);
    modes::flightFrameFromPose(fromPose, camera);
    auto ground = [this](Axis d) { return globe.field().surfaceHeight(d); };
    outpostCamera.enterFrom(camera, ground);
    if (minOrbitDist > 0.) {
      outpostCamera.distanceGoal = std::max(outpostCamera.distanceGoal, minOrbitDist);
      outpostCamera.distance = outpostCamera.distanceGoal;
      outpostCamera.pitchGoal = std::max(outpostCamera.pitchGoal, 0.44);
      outpostCamera.pitch = outpostCamera.pitchGoal;
      outpostCamera.step(0., ground, camera);
    }
    outpostEditorActive = true;
    outpostDrag = {};
    outpostHoveredAxis = outpost::GizmoAxis::None;
    if (selectedOutpost.empty() && outpostEditor) {
      const auto &m = outpostEditor->manifest();
      if (!m.structures.empty())
        selectedOutpost = m.structures.front().id;
      else if (!m.stamps.empty())
        selectedOutpost = m.stamps.front().id;
    }
  }
  void exitOutpostEditor() {
    outpostEditorActive = false;
    outpostCamera.active = false;
    outpostDrag = {};
    outpostHoveredAxis = outpost::GizmoAxis::None;
  }
  float fov() const noexcept { return cameraFov; }
  modes::ModeCameraPose currentCameraPose() const {
    if (hasLastView) {
      modes::ModeCameraPose p;
      p.eyeD = lastViewEyeD;
      p.forward = axis(lastViewForward);
      p.right = axis(lastViewRight);
      p.up = axis(lastViewUp);
      p.fov = cameraFov + float(feel.widen);
      p.nearZ = 0.20f;
      modes::orthonormalizePose(p);
      return p;
    }
    return modes::poseFromFlightFrame(camera, cameraFov + float(feel.widen),
                                      0.20f, feel.roll);
  }
  void focusSelectedOutpost(bool immediate = false) {
    if (!outpostEditor || selectedOutpost.empty())
      return;
    auto rec = outpostEditor->findRecord(selectedOutpost);
    if (!rec)
      return;
    auto ground = [this](Axis d) { return globe.field().surfaceHeight(d); };
    outpost::Pose pose{};
    double radiusM = 12.;
    std::visit(
        [&](const auto &item) {
          pose = item.pose;
          radiusM = std::max(item.footprint.halfLength, item.footprint.halfWidth) *
                    item.pose.scale;
        },
        *rec);
    Axis dir = outpost::frame(pose).up;
    double dist = std::clamp(radiusM * 2.8, 12., 400.);
    outpostCamera.focusOn(dir, ground(dir), dist, outpostCamera.yaw,
                          std::clamp(outpostCamera.pitch, 0.28, 0.95), immediate);
  }
  bool placePresetOutpost(const outpost::GroundHit &hit, std::string &error) {
    if (!outpostEditor)
      return false;
    auto pose = outpost::location(hit.direction);
    if (outpostPlaceKind == 0) {
      outpost::Stamp pad;
      pad.id = outpostEditor->uniqueId("pad");
      pad.kind = outpost::StampKind::FlattenPad;
      pad.pose = pose;
      pad.footprint = {12., 9., .45};
      if (!outpostEditor->place(pad, error))
        return false;
      outpost::Structure hab;
      hab.id = outpostEditor->uniqueId("hab");
      hab.asset = "outpost/hab";
      hab.pose = pose;
      hab.footprint = {5.5, 4.2, .35};
      if (!outpostEditor->place(hab, error))
        return false;
      selectedOutpost = hab.id;
      return true;
    }
    if (outpostPlaceKind == 1 || outpostPlaceKind == 2) {
      outpost::Structure st;
      st.id = outpostEditor->uniqueId(outpostPlaceKind == 1 ? "tower" : "wall");
      st.asset = outpostPlaceKind == 1 ? "outpost/tower" : "outpost/wall";
      st.pose = pose;
      st.footprint = outpostPlaceKind == 1 ? outpost::Ellipse{3.5, 3.5, .35}
                                           : outpost::Ellipse{6.5, 1.8, .35};
      if (!outpostEditor->place(st, error))
        return false;
      selectedOutpost = st.id;
      return true;
    }
    outpost::Stamp stamp;
    stamp.pose = pose;
    if (outpostPlaceKind == 3) {
      stamp.id = outpostEditor->uniqueId("pad");
      stamp.kind = outpost::StampKind::FlattenPad;
      stamp.footprint = {14., 10., .45};
    } else if (outpostPlaceKind == 4) {
      stamp.id = outpostEditor->uniqueId("ramp");
      stamp.kind = outpost::StampKind::GradeRamp;
      stamp.grade = 0.08;
      stamp.footprint = {18., 4., .5};
    } else {
      stamp.id = outpostEditor->uniqueId("trench");
      stamp.kind = outpost::StampKind::CarveTrench;
      stamp.depth = 3.5;
      stamp.footprint = {14., 3.5, .45};
    }
    if (!outpostEditor->place(stamp, error))
      return false;
    selectedOutpost = stamp.id;
    return true;
  }
  const char *visitOutpostEditorShot(const std::string &shot, double time) {
    (void)time;
    outpost::Manifest clean;
    clean.version = 2;
    clean.seed = world.seed.masterSeed;
    clean.worldLock = seed_io::encode(world.seed);
    initOutpostEditor(clean);
    pendingOutpostAction = {};
    outpostDrag = {};
    outpostHoveredAxis = outpost::GizmoAxis::None;
    outpostGizmoMode = outpost::GizmoMode::Translate;
    auto ground = [this](Axis d) { return globe.field().surfaceHeight(d); };
    std::string error;

    auto findSlopedSite = [&](Axis region, double eastM, double northM,
                              double targetSlope) {
      Axis east = normalized(wedge({0, 0, 1}, region));
      Axis north = wedge(region, east);
      Axis bestDir = normalized(region * radius + east * eastM + north * northM);
      double bestScore = 1e30;
      for (int i = -10; i <= 10; ++i) {
        for (int j = -10; j <= 10; ++j) {
          Axis d = normalized(region * radius + east * (eastM + i * 18.) +
                              north * (northM + j * 18.));
          double h = ground(d);
          if (h < 18. || h > 950.)
            continue;
          auto sp = outpost::snap(outpost::location(d), ground);
          double slope = std::sqrt(std::max(0., 1. - inner(sp.normal, d) * inner(sp.normal, d)));
          double score = std::abs(slope - targetSlope);
          if (score < bestScore) {
            bestScore = score;
            bestDir = d;
          }
        }
      }
      return bestDir;
    };

    if (shot == "outpost-editor-overview") {
      Axis site = jungle::Chart::regional().at(260, 4800);
      auto basePose = outpost::location(site);
      basePose.headingDeg = 28.;
      outpost::Frame pf = outpost::frame(basePose);
      outpost::Stamp pad{"main-pad", outpost::StampKind::FlattenPad, basePose,
                         {22., 16., .45}, 0., 0.};
      outpost::Pose rampPose = outpost::location(outpost::offset(pf, -28., 0.));
      rampPose.headingDeg = 28.;
      outpost::Stamp ramp{"access-ramp", outpost::StampKind::GradeRamp, rampPose,
                          {18., 4.5, .5}, 0.06, 0.};
      outpost::Structure hab{"hab-alpha", "outpost/hab", basePose, {5.5, 4.2, .35}, false};
      outpost::Pose towerPose = outpost::location(outpost::offset(pf, 10.5, 8.2));
      towerPose.headingDeg = 28.;
      outpost::Structure tower{"relay-north", "outpost/tower", towerPose, {3.6, 3.6, .35}, false};
      outpost::Pose wallPose = outpost::location(outpost::offset(pf, -2.0, -11.2));
      wallPose.headingDeg = 28.;
      outpost::Structure wall{"bastion-west", "outpost/wall", wallPose, {6.4, 1.8, .35}, false};
      if (!outpostEditor->place(pad, error) || !outpostEditor->place(ramp, error) ||
          !outpostEditor->place(hab, error) || !outpostEditor->place(tower, error) ||
          !outpostEditor->place(wall, error))
        throw std::runtime_error("outpost-editor-overview: " + error);
      selectedOutpost = "hab-alpha";
      outpostEditorActive = true;
      outpostCamera.focusOn(site, ground(site), 74., 0.78, 0.64, true);
      outpostCamera.step(0., ground, camera);
      return "Outpost Editor — Orbit-to-Ground Overview";
    }

    if (shot == "outpost-editor-gizmo") {
      Axis site = findSlopedSite(normalized(axis(mountainRegion())), 20400., 2400., 0.30);
      auto pose = outpost::location(site);
      pose.headingDeg = 35.;
      outpost::Structure hab{"slope-hab", "outpost/hab", pose, {5.5, 4.2, .35}, true};
      if (!outpostEditor->place(hab, error))
        throw std::runtime_error("outpost-editor-gizmo: " + error);
      selectedOutpost = "slope-hab";
      outpostEditorActive = true;
      outpostGizmoMode = outpost::GizmoMode::Translate;
      // Place camera slightly downhill looking across the sloped habitat so
      // both the terrain slope and normal-snapped gizmo axes read cleanly.
      outpostCamera.focusOn(site, ground(site) + 1.8, 17.5, 1.15, 0.30, true);
      outpostCamera.step(0., ground, camera);
      return "Outpost Editor — 3D Transform Gizmo & Surface Normal Snap";
    }

    if (shot == "outpost-editor-move-before" || shot == "outpost-editor-move-after") {
      Axis center = jungle::Chart::regional().at(260, 4800);
      auto cf = outpost::frame(outpost::location(center));
      Axis siteA = outpost::offset(cf, -6., -18.);
      Axis siteB = outpost::offset(cf, 12., 20.);
      auto poseA = outpost::location(siteA);
      poseA.headingDeg = 18.;
      auto poseB = outpost::location(siteB);
      poseB.headingDeg = 18.;
      outpost::Stamp pad{"mobile-pad", outpost::StampKind::FlattenPad, poseA,
                         {19.5, 16.5, .42}, 0., 0.};
      outpost::Structure hab{"mobile-hab", "outpost/hab", poseA, {5.5, 4.2, .35}, false};
      if (!outpostEditor->place(pad, error) || !outpostEditor->place(hab, error))
        throw std::runtime_error("outpost-editor-move: " + error);
      selectedOutpost = "mobile-hab";
      outpostEditorActive = true;
      // High unobstructed overhead angle looking down through the canopy
      // clearing so both Site A (left) and Site B (right) are cleanly visible
      // before and after the live move.
      outpostCamera.focusOn(center, ground(center), 92., -0.35, 1.08, true);
      outpostCamera.step(0., ground, camera);
      if (shot == "outpost-editor-move-after") {
        // Warm up resident Genesis nurseries with Site A cleared first, then
        // live-move the pad and structure to Site B so Site A regrows and
        // Site B clears cleanly in the exact live runtime path.
        pendingOutpostAction = [this, poseB]() {
          std::string err;
          if (!outpostEditor->move("mobile-pad", poseB.latitudeDeg,
                                   poseB.longitudeDeg, poseB.altitudeOffset, err) ||
              !outpostEditor->move("mobile-hab", poseB.latitudeDeg,
                                   poseB.longitudeDeg, poseB.altitudeOffset, err))
            throw std::runtime_error("outpost-editor-move-after: " + err);
        };
      }
      return shot == "outpost-editor-move-before"
                 ? "Outpost Editor — Before Move (Site A)"
                 : "Outpost Editor — After Live Move (Site B)";
    }

    if (shot == "outpost-editor-jungle") {
      Axis center = normalized(axis(jungleRegion()));
      Axis east = normalized(wedge({0, 0, 1}, center));
      Axis north = wedge(center, east);
      Axis site = normalized(center * radius + east * (-2720.) + north * (-1140.));
      auto pose = outpost::location(site);
      pose.headingDeg = 160.;
      auto pf = outpost::frame(pose);
      outpost::Stamp pad{"jungle-pad", outpost::StampKind::FlattenPad, pose,
                         {11., 9., .45}, 0., 0.};
      outpost::Structure hab{"jungle-hab", "outpost/hab", pose, {5.5, 4.2, .35}, false};
      outpost::Pose wallPose = outpost::location(outpost::offset(pf, -5.5, -5.8));
      wallPose.headingDeg = 70.;
      outpost::Structure wall{"jungle-wall", "outpost/wall", wallPose, {6.2, 1.6, .35}, false};
      if (!outpostEditor->place(pad, error) || !outpostEditor->place(hab, error) ||
          !outpostEditor->place(wall, error))
        throw std::runtime_error("outpost-editor-jungle: " + error);
      selectedOutpost.clear();
      outpostEditorActive = false;
      outpostCamera.focusOn(site, ground(site) + 1.8, 15.0, 0.72, 0.24, true);
      outpostCamera.step(0., ground, camera);
      return "Outpost Weathering — Humid Jungle (Moss & Runoff)";
    }

    // outpost-editor-desert
    Axis desert = normalized(axis(desertRegion()));
    Axis east = normalized(wedge({0, 0, 1}, desert));
    Axis north = wedge(desert, east);
    Axis site = normalized(desert * radius + east * (-300.) + north * (-2400.));
    double bestGrade = 1e30;
    for (int i = -4; i <= 4; ++i) {
      for (int j = -4; j <= 4; ++j) {
        Axis d = normalized(desert * radius + east * (-300. + i * 20.) +
                            north * (-2400. + j * 20.));
        double h = ground(d);
        auto sp = outpost::snap(outpost::location(d), ground);
        double slope = std::sqrt(std::max(0., 1. - inner(sp.normal, d) * inner(sp.normal, d)));
        if (h > 8. && slope < bestGrade) {
          bestGrade = slope;
          site = d;
        }
      }
    }
    const auto &dwm = globe.field().terrain.windMain;
    const auto &dwc = globe.field().terrain.windCross;
    auto sw = outpost::computeStructureWeathering(
        site, globe.province(site.render()).wet, globe.province(site.render()).dry,
        V3{dwm.x, dwm.y, dwm.z}, V3{dwc.x, dwc.y, dwc.z});
    // Align habitat so its main masonry facade + corner buttress directly face
    // into the prevailing desert wind, maximizing windward sand banking in view!
    Axis localEast = normalized(wedge({0, 0, 1}, site));
    Axis localNorth = wedge(site, localEast);
    Axis upwind = sw.windDir * -1.;
    double windAzDeg = std::atan2(inner(upwind, localEast),
                                  inner(upwind, localNorth)) * (180. / pi);
    auto pose = outpost::location(site);
    pose.headingDeg = windAzDeg - 25.;
    auto pf = outpost::frame(pose);
    outpost::Stamp pad{"desert-pad", outpost::StampKind::FlattenPad, pose,
                       {12., 10., .45}, 0., 0.};
    outpost::Structure hab{"desert-hab", "outpost/hab", pose, {5.5, 4.2, .35}, false};
    outpost::Pose wallPose = outpost::location(outpost::offset(pf, 4.2, -5.8));
    wallPose.headingDeg = windAzDeg + 65.;
    outpost::Structure wall{"desert-wall", "outpost/wall", wallPose, {6.2, 1.6, .35}, false};
    if (!outpostEditor->place(pad, error) || !outpostEditor->place(hab, error) ||
        !outpostEditor->place(wall, error))
      throw std::runtime_error("outpost-editor-desert: " + error);
    selectedOutpost.clear();
    outpostEditorActive = false;
    // Position camera upwind looking straight at the sunlit windward corner
    // where desert sand banks thickly against the masonry plinth and buttresses.
    Axis camDir = normalized(site + upwind * (13.8 / radius) +
                             normalized(wedge(site, upwind)) * (7.2 / radius));
    double eyeAlt = ground(camDir) + 7.2;
    Axis eyePos = camDir * (double(radius) + eyeAlt);
    Axis focusPos = site * (double(radius) + ground(site) + 1.2);
    Axis aim = normalized(focusPos - eyePos);
    camera.place(camDir.render(), eyeAlt, aim.render(),
                 std::asin(std::clamp(inner(aim, camDir), -1., 1.)));
    return "Outpost Weathering — Arid Desert (Windward Sand Banking)";
  }
  void setMoonMiningScars(const std::array<std::array<float, 4>, 4> &scars,
                          const std::array<std::array<float, 4>, 4> &meta) {
    weather.moonMineScar = scars;
    weather.moonMineMeta = meta;
  }
  PropRenderer props;
  jungle::Layer jungleProps;
  jungle_foliage::FoliageRenderer jungleFoliage;
  highlands::Layer highlandsProps;
  desert::Layer desertProps;
  woodland::Layer woodlandProps;
  woodland_foliage::FoliageRenderer woodlandFoliage;
  woodland::Ground woodlandGround = [this](Axis d) {
    V3 p;
    if (localCoordinates(d.render(), 0, p))
      return local.terrain().ground(p.x, p.z);
    return globe.field().elevation(d);
  };
  reef::Layer reefProps;
  shore::Layer shoreProps;
  shore_tracks::TrackSystem shoreTracks;
  riparian_foliage::FoliageRenderer riparianFoliage;
  micro_detail::MicroDetailRenderer microDetail;
  micro_critters::MicroCritterRenderer microCritters;
  micro_gossamer::MicroGossamerRenderer microGossamer;
  micro_water_fx::MicroWaterFxRenderer microWaterFx;
  micro_disturbance::MicroDisturbanceRenderer microDisturbance;
  bool microDisturbanceDemo = false;
  float lastMicroWetness = 0.f;
  void emitMicroContact(Axis worldPos, V3 velocity,
                        micro_disturbance::ContactKind kind, float impulse,
                        uint32_t seed = 0u) {
    if (!microDisturbance.enabled)
      return;
    const double t = drawnTime;
    auto gFn = [this](Axis d) { return floorAt(d.render()); };
    auto wFn = [this, t](Axis d) {
      if (auto stage = shore::surveyStage(d))
        return *stage;
      return float(PlanetWater::referenceLevel(d.render()) + tideOffset(d, t));
    };
    const float snowM = globe.seasonGrid().sample(normalized(worldPos).render()).climate.snowpackM;
    microDisturbance.emitContactAt(worldPos, velocity, kind, impulse,
                                   globe.field(), gFn, wFn, snowM,
                                   lastMicroWetness, sunDirection(t), seed);
  }
  specimens::Layer marineSpecimens;
  wildlife_s3::WildlifeEcosystem wildlifeS3;
  wildlife_s3::WildlifeLayer wildlifeS3Layer;
  bool wildlifeS3Staged = false;
  // The fluid grid that follows the camera over water. Anything that touches
  // the water, such as a splashdown or a skimming wing, calls
  // water.addImpulse(direction, radius in metres, metres per second).
  PlanetWater water;
  ocean::SeaState seaState{globe.field()};
  PlanetOcean ocean;
  marine::MarineScene marineLife;
  OceanProfile oceanProfile;
  gpu_prof::GpuProfiler gpuProfiler;
  photo::PhotoModeState photoMode;
  tour::PlanetTour planetTour;
  tour::TourSample lastTourSample{};
  bool gpuTelemetryHud = false;
  bool allowProfileWhileSettling = false;
  telemetry::TelemetrySampler telemetrySampler;
  photo::Overlay2DRenderer studioOverlay;
  graphics::GraphicsSettings graphicsSettings =
      graphics::GraphicsSettings::fromPreset(graphics::QualityPreset::Ultra);
  graphics::GraphicsMenuState graphicsMenu;
  bool envNoGtao = std::getenv("OUTCROP_NO_GTAO") != nullptr;
  bool envNoContactShadows = std::getenv("OUTCROP_NO_CONTACT_SHADOWS") != nullptr;
  bool envNoSsgi = std::getenv("OUTCROP_NO_SSGI") != nullptr;
  bool envNoSsr = std::getenv("OUTCROP_NO_SSR") != nullptr;
  bool envNoMicroDetail = std::getenv("OUTCROP_NO_MICRO_DETAIL") != nullptr;
  bool envNoMicroCritters = std::getenv("OUTCROP_NO_MICRO_CRITTERS") != nullptr;
  bool envNoMicroDisturbance = std::getenv("OUTCROP_NO_MICRO_DISTURBANCE") != nullptr;
  bool initialGossamerEnabled = true;
  bool initialWaterFxEnabled = true;
  float lastFrameNearZ = .24f;
  float acousticDepth = 0;

  void applyGraphicsSettings(const graphics::GraphicsSettings &next,
                             bool honorEnvDisables = false) {
    const bool scaleChanged =
        graphics::renderScaleIndex(graphicsSettings.renderScale) !=
        graphics::renderScaleIndex(next.renderScale);
    graphicsSettings = next;
    graphicsSettings.clampAndSyncPreset();

    shadows.setQuality(int(graphicsSettings.shadows));
    weather.setVolumetricQuality(int(graphicsSettings.volumetrics));

    post.ssrOn = (graphicsSettings.reflections == graphics::ReflectionsQuality::On) &&
                 !(honorEnvDisables && envNoSsr);

    switch (graphicsSettings.aoGi) {
    case graphics::AoGiQuality::Off:
      post.gtaoOn = false;
      post.contactShadowsOn = false;
      post.ssgiOn = false;
      break;
    case graphics::AoGiQuality::Low:
      post.gtaoOn = !(honorEnvDisables && envNoGtao);
      post.contactShadowsOn = false;
      post.ssgiOn = false;
      break;
    case graphics::AoGiQuality::High:
      post.gtaoOn = !(honorEnvDisables && envNoGtao);
      post.contactShadowsOn = !(honorEnvDisables && envNoContactShadows);
      post.ssgiOn = !(honorEnvDisables && envNoSsgi);
      break;
    }

    const int folQ = int(graphicsSettings.foliage);
    biosphere.setQuality(folQ);
    woodlandFoliage.setQuality(folQ);
    riparianFoliage.setQuality(folQ);
    jungleFoliage.setQuality(folQ);
    if (graphicsSettings.foliage == graphics::FoliageQuality::Low) {
      microDetail.enabled = false;
      microDetail.reachScale = 0.5f;
      microCritters.enabled = false;
      microGossamer.enabled = false;
      microWaterFx.enabled = false;
      microDisturbance.enabled = false;
    } else if (graphicsSettings.foliage == graphics::FoliageQuality::Medium) {
      microDetail.enabled = !(honorEnvDisables && envNoMicroDetail);
      microDetail.reachScale = 0.65f;
      microCritters.enabled = false;
      microGossamer.enabled = false;
      microWaterFx.enabled = false;
      microDisturbance.enabled = false;
    } else {
      microDetail.enabled = !(honorEnvDisables && envNoMicroDetail);
      microDetail.reachScale = 1.0f;
      microCritters.enabled = !(honorEnvDisables && envNoMicroCritters);
      microGossamer.enabled = !honorEnvDisables || initialGossamerEnabled;
      microWaterFx.enabled = !honorEnvDisables || initialWaterFxEnabled;
      microDisturbance.enabled = !(honorEnvDisables && envNoMicroDisturbance);
    }

    switch (graphicsSettings.postFx) {
    case graphics::PostFxQuality::Off:
      post.bloomOn = false;
      post.macroDofOn = false;
      break;
    case graphics::PostFxQuality::Bloom:
      post.bloomOn = true;
      post.macroDofOn = false;
      break;
    case graphics::PostFxQuality::Full:
      post.bloomOn = true;
      post.macroDofOn = !(honorEnvDisables && envNoMicroDetail);
      break;
    }

    if (scaleChanged)
      resetTemporal();
  }

  bool playtestActive = false;
  std::filesystem::path playtestPendingScreenshot;
  photo::Overlay2DRenderer::VoiceOverlayState playtestVoiceHud{};

  playtest::GameStateSnapshot
  buildPlaytestState(const std::string &shot, const std::string &placeLabel,
                     const std::string &modeLabel, double simTime,
                     double speedMps,
                     const RenderFrame *overrideCam = nullptr) const {
    playtest::GameStateSnapshot st;
    st.shot = shot;
    st.place = placeLabel;
    st.mode = modeLabel;
    Axis rad = camera.radial;
    double alt = camera.altitude;
    Axis fwd = axis(camera.forward());
    if (overrideCam) {
      const double rLen = std::sqrt(std::max(1e-12, inner(overrideCam->eyeD, overrideCam->eyeD)));
      rad = overrideCam->eyeD * (1.0 / rLen);
      alt = rLen - double(radius);
      fwd = axis(overrideCam->forward);
    }
    st.radial = {rad.x, rad.y, rad.z};
    st.altitudeM = alt;
    Axis east{}, north{};
    photo::localTangentBasis(rad, east, north);
    Axis horiz = fwd - rad * inner(fwd, rad);
    const double hLen = std::sqrt(std::max(0.0, inner(horiz, horiz)));
    if (hLen > 1e-6) {
      Axis hDir = horiz * (1.0 / hLen);
      st.yaw = std::atan2(inner(hDir, east), inner(hDir, north));
    } else {
      st.yaw = std::atan2(inner(camera.heading, east), inner(camera.heading, north));
    }
    st.pitch = std::asin(std::clamp(inner(fwd, rad), -1.0, 1.0));
    st.speedMps = std::max(0.0, speedMps);
    st.season = std::string(seasonName(simTime));
    const auto &ew = weather.extremeWeatherConfig();
    if (ew.active()) {
      st.weather = extreme_weather::kindName(ew.kind);
    } else {
      const float rain = localRain((rad * double(radius)).render(), forecastAt(simTime));
      st.weather = rain > 0.25f ? "rain" : (rain > 0.05f ? "drizzle" : "clear");
    }
    return st;
  }

  playtest::FrameMetrics buildPlaytestFrameMetrics(double frameCpuMs,
                                                   double wallDt) const {
    playtest::FrameMetrics fm;
    fm.frameCpuMs = std::max(0.0, frameCpuMs);
    const auto &snap = telemetrySampler.snapshot();
    if (const auto *sample = gpuProfiler.latestSample()) {
      fm.frameGpuMs = std::max(0.0, sample->frameMs);
      std::unordered_map<std::string, double> agg;
      agg.reserve(sample->passes.size());
      for (const auto &kv : sample->passes)
        agg[kv.first] += std::max(0.0, kv.second);
      fm.passes.reserve(agg.size());
      for (const auto &kv : agg)
        fm.passes.push_back(kv);
    } else if (snap.valid) {
      fm.frameGpuMs = std::max(0.0, snap.frameMs);
      for (int i = 0; i < snap.topPassCount; ++i)
        fm.passes.emplace_back(snap.topPasses[size_t(i)].name,
                               snap.topPasses[size_t(i)].ms);
    }
    const double effMs = std::max(fm.frameCpuMs, fm.frameGpuMs);
    const double frameBasisMs =
        effMs > 1e-4 ? effMs : (wallDt > 1e-4 ? wallDt * 1000.0 : 0.0);
    if (frameBasisMs > 1e-4)
      fm.fps = std::min(9999.9, 1000.0 / frameBasisMs);
    else if (snap.valid)
      fm.fps = snap.fps;
    return fm;
  }

  float currentFov() const { return cameraFov; }
  void setCameraFov(float f) { cameraFov = f; }
  // One-shot depth probe at screen center for Photo Mode [A] autofocus only.
  float probeCenterFocusDistanceM(int w, int h) const {
    const int rw = post.renderWidth() > 0 ? post.renderWidth() : w;
    const int rh = post.renderHeight() > 0 ? post.renderHeight() : h;
    if (!post.sceneDepth || rw <= 0 || rh <= 0)
      return photoMode.focusDistanceM;
    float d = 0.f;
    glGetTextureSubImage(post.sceneDepth, 0, rw / 2, rh / 2, 0, 1, 1, 1,
                         GL_DEPTH_COMPONENT, GL_FLOAT, sizeof(d), &d);
    if (d <= 1e-6f || !std::isfinite(d))
      return 120.f;
    return photo::clampFocusM(lastFrameNearZ / d);
  }
  root_vault::CreekSound listenerWater() const {
    auto mix = water.sound();
    mix.seaDepth = acousticDepth;
    mix.submerged =
        std::max(mix.submerged, std::clamp(acousticDepth * 4.f, 0.f, 1.f));
    V3 up = hasLastView ? normalized(lastViewEyeD).render() : camera.radial.render();
    V3 wind = surfaceWind(up, drawnTime);
    mix.marineCurrent = .02f * std::sqrt(dot(wind, wind)) * std::exp(-acousticDepth / 80.f);
    for (int ear = 0; ear < 2; ++ear) {
      mix.rush[ear] *= 1.f - faunaAudio.beds.surfShare;
      mix.riffles[ear] *= 1.f - faunaAudio.beds.surfShare;
    }
    mix.hullStress =
        marineLife.mode == marine::Activity::Sub
            ? float(std::clamp(
                  marineLife.hull.pressure / marineLife.hull.rating, 0., 1.5))
            : 0.f;
    mix.vent = faunaAudio.beds.vent;
    return mix;
  }
  void habitatSound(const RenderFrame &frame, double clearance, double seaClearance,
                    bool submerged, float rain, const std::vector<Axis> &smokers,
                    const std::vector<Axis> &seeps) {
    auto &b = faunaAudio.beds;
    if (clearance < -.3 || clearance > 480.)
      return;
    Axis up = normalized(frame.eyeD), right = axis(frame.right);
    const auto &geo = globe.field();
    auto land = geo.terrain.ground({up.x, up.y, up.z}, 1.f);
    float nearGround = float(std::exp(-std::max(0., clearance) / 52.));
    auto strongest = [&](const std::vector<Axis> &points, double range,
                         float &gain, float &pan, float &nearestDistance) {
      for (Axis point : points) {
        Axis offset = point - frame.eyeD;
        double distance = marine::magnitude(offset);
        if (distance > range * 5.)
          continue;
        float level = float(std::exp(-distance / range));
        if (level > gain) {
          gain = level;
          pan = float(std::clamp(inner(offset, right) / std::max(.01, distance), -1., 1.));
          nearestDistance = float(distance);
        }
      }
    };
    b.altitudeMetres = float(std::max(0., clearance));
    field::Ecology eco;
    if (submerged) {
      strongest(smokers, 8., b.vent, b.ventPan, b.ventDistance);
      strongest(seeps, 5., b.bubbles, b.bubblesPan, b.bubblesDistance);
      if (acousticDepth <= 0)
        return;
      if (land.h < 0 && -land.h <= 120.f) {
        field::vec3 d{float(up.x), float(up.y), float(up.z)};
        auto habitat = eco.evaluateMarine(d, d, -land.h, 0, 0, land.cover.y,
                                          land.trait.y, land.trait.w, land.zone.x);
        auto reef = eco.evaluateReef(habitat, -land.h, 0, .5f, land.cover.w);
        b.kelp = reef.kelp * float(std::exp(-std::max(0., clearance - reef.canopyHeight) / 12.));
      }
      return;
    }
    b.rain = std::min(1.f, rain * nearGround * world.seed.stormIntensity);
    strongest(smokers, 10., b.vent, b.ventPan, b.ventDistance);
    if (land.h > 0) {
      auto climate = globe.seasonGrid().sample(up.render());
      const float unscarred = 1.f - globe.seasonGrid().charScar(up.render());
      const float canopyCover = eco.forestJungle(land.zone.x, land.h, land.overlay);
      b.canopy = nearGround * canopyCover * unscarred;
      b.jungle = b.canopy * geology::ease(3.f, 19.f, climate.climate.tempC);
      V3 wind = surfaceWind(up.render(), frame.time);
      float speed = std::sqrt(dot(wind, wind));
      b.ridge = nearGround * geology::ease(680.f, 1600.f, land.h) *
                std::clamp(speed * windScale / 9.f, 0.f, 1.f);
      b.ridgePan = std::clamp(-dot(frame.right, wind) / std::max(.01f, speed), -1.f, 1.f);
      b.ridgeDistance = float(std::max(0., clearance));
    }
    if (std::abs(seaClearance) < 60. && geo.connectedCoast(up.render())) {
      auto flow = water.sound();
      auto breaking = [&](int ear) { return .3f * flow.rush[ear] + .7f * flow.riffles[ear]; };
      float l = breaking(0), r = breaking(1);
      b.surfShare = float(std::exp(-std::abs(seaClearance) / 18.));
      b.surf = std::max(l, r) * b.surfShare;
      b.surfPan = (r - l) / std::max(.001f, r + l);
      b.surfDistance = float(std::abs(seaClearance));
    }
    const auto cave = caves.sample(voxels, frame.eyeD);
    if (cave.enclosure > .001f) {
      b.caveEnclosure = cave.enclosure;
      b.caveDrip = cave.dripIntensity * cave.enclosure;
      b.caveReverb = cave.reverbDecay * cave.enclosure;
      b.rain *= 1.f - .88f * cave.enclosure;
      b.canopy *= 1.f - .82f * cave.enclosure;
      b.jungle *= 1.f - .72f * cave.enclosure;
      b.ridge *= 1.f - .90f * cave.enclosure;
    }
  }

  // View-only roll, lens and shake from interactive flight. It stays zero
  // unless the viewer sets it, so placed cameras render exactly.
  ViewFeel feel;
  FaunaAudioCue faunaAudio{};
  modes::AudioListenerState audioListener{};
  orbital_scout::ScoutHudRenderer modeHudInk;
  modes::ModeHudContext modeHud{};
  bool showModeHud = false;
  float windScale = 1.f;
  // Creature mode: the Cliff Runner, its renderer and its chase camera.
  RunnerSession rider;
  CreatureSession prototypes;
  // Optional vehicle/craft render hooks for Phase 1-4 integration.
  std::optional<float> voxelWaterTableOverride;
  std::optional<std::array<float, 4>> voxelWeatheringOverride;
  std::function<void(const Matrix &lightVP, const Axis &cascadeOrigin)> onDrawShadowCasters;
  std::function<void(const RenderFrame &frame, const SkyProbeBindings &sky)> onDrawOpaque;
  std::function<void(const RenderFrame &frame, const SurfaceLighting &light)> onDrawOpaqueLit;
  std::function<void(const RenderFrame &frame, const SurfaceLighting &light, GLuint opaqueDepth, GLuint opaqueColor)> onDrawWater;
  std::function<void(const RenderFrame &frame, GLuint sceneDepth)> onDrawHdr;
  std::function<void(int w, int h)> onDrawHud;
  void onDrawOverlay(const RenderFrame &frame, int width, int height) {
    prototypes.drawOverlay(frame, post.sceneDepth, width, height, rider);
    if (outpostEditorActive) {
      auto gizmo = currentGizmoFrame(frame.eyeD);
      auto ground = [this](Axis d) { return globe.field().surfaceHeight(d); };
      outpostGizmo.draw(
          frame, post.sceneDepth, width, height, outpostOverlay(),
          selectedOutpost, gizmo ? &*gizmo : nullptr, outpostGizmoMode,
          outpostHoveredAxis,
          outpostDrag.active ? outpostDrag.axis : outpost::GizmoAxis::None,
          ground);
    }
    if (onDrawHud)
      onDrawHud(width, height);
    if (showModeHud && modeHud.visible && !photoMode.active &&
        !planetTour.active && !graphicsMenu.open)
      modeHudInk.modeContextPill(width, height, modeHud.badge, modeHud.metrics,
                                 modeHud.hints, modeHud.accent);
  }
  void setOverlay(int mode) { weather.ecoOverlayMode = mode; }
  const FaunaStats &faunaStats() { return globe.faunaSim().stats(); }
  double tideOffset(Axis n, double time) const {
    return oceanTidalColumn(n, globe.field(), tidalField) ? tidalField.level(n, time) : 0.;
  }
  double phaseTime(double start, const std::string &phase, bool landward = false) const {
    auto &gate = globe.tideGate();
    Axis gauge = axis(landward ? gate.direction(345, -1488) : gate.direction(-300, 400));
    return tides::gatePhaseTime(tidalField, gauge, start, phase);
  }
  explicit PlanetScene(int overlay = 0, uint64_t worldSeed = 0,
                       tides::MoonSystem moons = tides::heroMoons(),
                       const std::optional<outpost::Manifest> &outposts = {})
      : globe(local.terrain(), worldSeed),
        tidalField(std::move(moons), globe.field(), globe.tideGate()),
        sites(watershed::viewpoints(local.terrain())),
        ocean(nullptr, !tidalField.system().moons.empty() && tidalField.system().gain != 0.) {
    if (outposts) {
      initOutpostEditor(*outposts);
    }
    setOverlay(overlay);
    MoistureSource evaporation = [this](V3 direction) {
      auto p = globe.province(direction);
      return surfaceMoisture(p.h, p.wet, p.dry);
    };
    weathering.moisture = evaporation;
    weathering.profile = std::getenv("OUTCROP_WEATHER_STATS") != nullptr;
    weather.setClimate(globe.provinceTexture(), evaporation);
    sampler = AirSampler(evaporation);
    post.skyShellKm = AirColumn::seaRadius + AirColumn::top;
    initialGossamerEnabled = microGossamer.enabled;
    initialWaterFxEnabled = microWaterFx.enabled;
    caves.build(globe.field(), worldSeed);
    installGeologyEdits();
    caves.populateFormations(voxels);
    water.setTerrain(voxels);
    rider.runner.voxelGround = &voxels;
    water.incidentProvider = [this](GLuint bed, Axis anchor, Axis east,
                                    Axis north, int x, int y, float cell) {
      return ocean.prepareShelf(bed, anchor, east, north, x, y, cell);
    };
    water.profile = std::getenv("OUTCROP_VOXEL_STATS") != nullptr;
    rider.tideLevel = [this](Axis d, double t) { return tideOffset(d, t); };
    rider.editedColumn = [this](Axis d, double ref, double t, GroundColumn &c) {
      if (!voxels.hasColumn(d))
        return;
      auto ground = voxels.sampleColumn(d, ref);
      if (ground.edited) {
        c.solid = ground.floor;
        c.ceiling = ground.ceiling;
        if (std::isfinite(c.ceiling)) {
          double stage = water.chamberStage(d, ref).value_or(c.solid);
          c.water = stage > c.solid + .001 ? stage : -1.e9;
        } else if (auto depth = water.excavatedDepth(d)) {
          c.water = *depth > .018f ? c.solid + *depth : -1.e9;
        } else {
          c.water = PlanetWater::referenceLevel(d.render()) + tideOffset(d, t);
        }
      }
    };
    rider.movingWater(
        [this](Axis d, double ref, double t, double &height, Axis &flow) {
          if (PlanetWater::referenceLevel(d.render()) != 0. ||
              !oceanTidalColumn(d, globe.field(), tidalField))
            return;
          auto waterColumn = sampleWaterAtDepth(d * (radius + ref), t);
          height = waterColumn.height;
          flow = waterColumn.velocity;
        });
    rider.chart(local.terrain(), sampler, [this](Axis at) {
      return globe.seasonGrid().sample(at.render()).climate.snowpackM;
    }, outposts ? &globe.field() : nullptr);
  }

  OceanSample sampleOcean(Axis posD, double time) const {
    return planet::sampleOcean(posD, time, globe.field(), tidalField, &seaState);
  }

  OceanSample sampleWater(Axis position, double time) const {
    Axis up = normalized(position);
    if (auto level = water.chamberStage(up, PlanetVoxels::altitude(position)))
      return {*level, up, {}, up, 0.f};
    auto result = sampleOcean(position, time);
    if (globe.seabedAt(up.render()) > -26. || voxels.hasColumn(up))
      water.coastalSample(up, time, result.height,
                          result.normal, result.velocity);
    return result;
  }

  OceanSample sampleWaterAtDepth(Axis position, double time) const {
    auto sample = sampleWater(position, time);
    double depth = sample.height - PlanetVoxels::altitude(position);
    if (depth <= 0. || sample.exposure <= 0.)
      return sample;
    double bedDepth = std::max(
        .01, sample.height - globe.field().elevation(normalized(position)));
    ocean::Packet packet(time);
    auto orbital = [&](double z) {
      return ocean::field(sample.material, time, {}, {}, -1, &seaState, &packet,
                          nullptr, {}, 0.f, 1.f, z, bedDepth)
                 .velocity *
             sample.exposure;
    };
    sample.velocity = orbital(depth) +
                      (sample.velocity - orbital(0.)) * std::exp(-depth / 5.);
    return sample;
  }

  const VoxelRenderer *voxelRenderer() const { return earth.get(); }
  void stepWater(const RenderFrame &f, bool cut = false, float rain = 0.f) {
    water.step(f, globe, rain, cut, &tidalField);
  }
  PlanetVoxels::Column columnAt(Axis dir, double refAltitude) const {
    if (voxels.hasColumn(dir)) {
      auto c = voxels.sampleColumn(dir, refAltitude);
      if (c.edited)
        return c;
    }
    double h = 0.;
    V3 p;
    if (localCoordinates(dir, 0, p)) {
      auto baseH = local.terrain().ground(p.x, p.z);
      auto edits = globe.field().outpostOverlay();
      h = edits ? edits->evaluate(normalized(dir), baseH).height : double(baseH);
    } else {
      h = double(globe.floorAt(dir));
    }
    return {h, h, std::numeric_limits<double>::infinity(), false};
  }
  float floorAt(Axis dir, double refAltitude) const {
    return float(columnAt(dir, refAltitude).floor);
  }
  float floorAt(Axis dir) const {
    return floorAt(dir, hasLastView ? lastViewAltitude : camera.altitude);
  }
  float floorAt(V3 dir) const { return floorAt(axis(dir)); }
  float waterDepthAt(Axis dir, double floorAlt, double refAlt) const {
    if (voxels.hasColumn(dir)) {
      auto col = voxels.sampleColumn(dir, refAlt);
      if (col.edited && std::isfinite(col.ceiling) && refAlt < col.ceiling) {
        double stage = water.chamberStage(dir, refAlt).value_or(col.floor);
        return stage > col.floor + .001 ? float(stage - col.floor) : 0.f;
      }
      if (auto depth = water.excavatedDepth(dir))
        return *depth > .018f ? *depth : 0.f;
    }
    double lvl = PlanetWater::referenceLevel(dir.render()) + tideOffset(dir, drawnTime);
    return float(std::max(0., lvl - floorAlt));
  }
  Axis raycastLookTarget(Axis eyeD, V3 forward, V3 right) const {
    return mining::lookTarget(voxels, eyeD, forward, right);
  }
  RenderFrame strikeView() const {
    RenderFrame f;
    if (hasLastView) {
      f.eyeD = lastViewEyeD;
      f.forward = lastViewForward;
      f.right = lastViewRight;
      f.up = lastViewUp;
    } else {
      f.eyeD = camera.radial * (radius + camera.altitude);
      cameraBasis(f);
    }
    return f;
  }
  void triggerOrbitalStrike(const RenderFrame &f) {
    if (!orbitalStrike) {
      orbitalStrike = std::make_unique<mining::OnDemandStrike>(
          voxels, [this](Axis d, float r, float force) { water.addImpulse(d.render(), r, force); },
          [this](Axis d) {
            const float level = PlanetWater::referenceLevel(d.render());
            return std::max(water.probe(d)[0], float(level - voxels.base(d))) * 2.f;
          });
      orbitalStrike->sim.waterLevel = [](Axis d) { return PlanetWater::referenceLevel(d.render()); };
    }
    Axis hit = raycastLookTarget(f.eyeD, f.forward, f.right);
    orbitalStrike->trigger(hit, axis(f.right), strikePower);
  }
  void orbitalKey(bool shift) {
    if (shift) {
      strikePower = mining::StrikeControl::nextMode(strikePower);
      if (orbitalStrike) orbitalStrike->sim.mode = strikePower;
    } else {
      strikeRequested = true;
    }
  }
  void stepOrbitalStrike(double dt, bool held, bool muted, bool interactive,
                         const RenderFrame *overrideView = nullptr) {
    if (!strikeRequested && (!orbitalStrike || !orbitalStrike->active())) return;
    const auto f = overrideView ? *overrideView : strikeView();
    if (strikeRequested) {
      triggerOrbitalStrike(f);
      strikeRequested = false;
    }
    Axis aim = orbitalStrike->target;
    if (orbitalStrike->needsAim(held))
      aim = raycastLookTarget(f.eyeD, f.forward, f.right);
    const auto revision = voxels.revision();
    orbitalStrike->advance(dt, held, aim);
    if (interactive && revision != voxels.revision()) saveTerrain();
    if (interactive) orbitalStrike->sound(muted, f.eyeD, f.right);
    if (!overrideView) {
      const auto &s = orbitalStrike->sim;
      Axis delta = s.contact - f.eyeD;
      double shake = .013 * s.shock / (1. + inner(delta, delta) / 1000.);
      feel.pitch += shake * std::sin(s.time * 41.);
      feel.roll += shake * std::sin(s.time * 37.);
    }
  }
  bool canOccupy(V3 dir, double h) const {
    if (voxels.hasColumn(axis(dir))) {
      auto c = voxels.sampleColumn(axis(dir), h);
      if (c.edited)
        return h >= c.floor + eyeClearance - .01 && h < c.ceiling - .15;
    }
    V3 p;
    if (localCoordinates(dir, h, p))
      return watershed::clear(local.terrain(), p);
    return globe.canOccupy(dir, h);
  }
  const char *location(const char *bookmark, Axis bookmarkDirection) const {
    auto d = camera.radial.render();
    if (camera.altitude > 95000.)
      return "Orbit";
    if (camera.altitude > world.airTopKm * 1000.)
      return "Suborbital flight";
    if (std::string_view(bookmark) != destinations[0].name &&
        inner(camera.radial, bookmarkDirection) > .999998)
      return bookmark;
    if (d.y > .9985f)
      return "Brackwater watershed";
    if (globe.ground(d) < 0.f)
      return "Ocean";
    auto province = globe.province(d);
    if (province.belt > .5f)
      return "Mountain belt";
    if (province.wet > .5f)
      return "Monsoon lowlands";
    if (province.dry > .5f)
      return "Arid plateau";
    return "Lowlands";
  }
  double clearance() const {
    return camera.altitude - floorAt(camera.radial.render());
  }
  // Disturb the water where a ray from the eye meets it. `across` and `up`
  // place the ray in the view, -1 to 1 from the centre. False over dry land.
  bool disturbWater(double across, double up, int w, int h, float radiusM = 1.8f,
                    float strength = 2.2f) {
    double tangent = std::tan(.5 * (1. + feel.widen));
    V3 ray = unit(camera.forward() + camera.right() * float(across * tangent * w / h) +
                  camera.up() * float(up * tangent));
    Axis eye = camera.radial * (radius + camera.altitude), r = axis(ray);
    // The still water is a sphere through the reach under the viewer.
    double level = PlanetWater::referenceLevel(camera.radial.render()) + tideOffset(camera.radial, drawnTime),
           b = inner(eye, r), c = inner(eye, eye) - (radius + level) * (radius + level),
           root = b * b - c;
    if (root < 0)
      return false;
    double t = -b - std::sqrt(root);
    if (t < 0)
      t = -b + std::sqrt(root);
    if (t < 0)
      return false;
    V3 dir = normalized(eye + r * t).render();
    if (floorAt(dir) > PlanetWater::referenceLevel(dir) + tideOffset(axis(dir), drawnTime))
      return false;
    water.addImpulse(dir, radiusM, strength);
    return true;
  }
  std::optional<outpost::GroundHit> pickOutpost(double x, double y, double aspect) const {
    Axis ray = outpost::cameraRay(camera, x, y, aspect, cameraFov + feel.widen,
                                 feel.yaw, feel.pitch, feel.roll);
    double low = -20000., high = 12000.;
    if (auto overlay = globe.field().outpostOverlay())
      for (const auto &p : overlay->footprints) {
        if (p.kind == outpost::StampKind::CarveTrench) low -= p.cutDepth;
        else if (p.kind) {
          double rise = std::abs(p.grade) * p.outerRadius;
          low = std::min(low, p.anchorHeight-rise);
          high = std::max(high, p.anchorHeight+rise);
        }
      }
    return outpost::pick(camera.radial * (radius + camera.altitude), ray,
        [this](Axis d) { return globe.field().surfaceHeight(d); },
        std::max(low, 1.-radius), high);
  }

  // Ctrl-click selects the uppermost edited core or places a default pad.
  // Moving preserves the selected record's heading, scale and altitude offset.
  bool clickOutpost(const outpost::GroundHit &hit, bool moving,
                    std::string &selection, std::string &error) {
    auto pose = outpost::location(hit.direction);
    auto overlay = globe.field().outpostOverlay();
    if (moving) {
      if (overlay)
        for (const auto &p : overlay->footprints)
          if (p.id == selection)
            return outpostEditor->move(p.id, pose.latitudeDeg, pose.longitudeDeg,
                                       p.pose.altitudeOffset, error);
      error = "Select a footprint with Ctrl-click first";
      return false;
    }
    if (overlay)
      for (auto it = overlay->footprints.rbegin(); it != overlay->footprints.rend(); ++it)
        if (outpost::intersectsFoundation(*it, hit.direction, 0.)) {
          selection = it->id;
          return true;
        }
    outpost::Stamp pad;
    pad.pose = pose;
    unsigned suffix = 0;
    do {
      pad.id = "pad-" + std::to_string(++suffix);
    } while (overlay && std::any_of(overlay->footprints.begin(), overlay->footprints.end(),
                                     [&](const auto &p) { return p.id == pad.id; }));
    if (!outpostEditor->place(pad, error)) return false;
    selection = pad.id;
    return true;
  }

  bool sculpt(int tool, double brush, double across, double up, double aspect) {
    RenderFrame frame;
    cameraBasis(frame);
    double tangent = std::tan(.5 * frame.fov);
    V3 ray = unit(frame.forward + frame.right * float(across * tangent * aspect) +
                  frame.up * float(up * tangent));
    Axis hit;
    if (!voxels.raycast(camera.radial * (radius + camera.altitude), ray, 250,
                        hit))
      return false;
    Axis dir = normalized(hit);
    double alt = PlanetVoxels::altitude(hit);
    if (tool == 0)
      voxels.carveSphere(dir, alt, brush, .09 * brush);
    else if (tool == 1) {
      Axis end = hit + axis(ray) * (2.8 * brush);
      voxels.carveCapsule(dir, alt, normalized(end),
                          PlanetVoxels::altitude(end), brush, .08 * brush);
    } else if (tool == 2)
      voxels.carveSphere(dir, alt - .28 * brush, brush, .17 * brush);
    else if (tool == 3)
      voxels.addSphere(dir, alt, brush, PlanetVoxels::Clay);
    else
      voxels.flattenDisc(dir, alt, brush, .28 * brush);
    resetTemporal();
    return true;
  }
  void move(FlightInput input, double dt, double scroll) {
    if (prototypes.active()) { prototypes.orbit(0, 0, scroll); return; }
    auto floor = [&](V3 dir) { return floorAt(dir); };
    auto clear = [&](V3 dir, double altitude) {
      return canOccupy(dir, altitude);
    };
    if (scroll != 0)
      dolly(camera, scroll, floor, clear);
    if (input.ahead || input.sideways || input.climb)
      fly(camera, input, dt, floor, clear);
  }
  // Returns the yaw applied to the view, which flight feel leans into.
  double drag(double x, double y, bool forceLook) {
    if (prototypes.active()) { prototypes.orbit(x, y, 0); return 0; }
    if (!forceLook && camera.altitude > 50000.) {
      double scale = std::min(2.0 * radius, camera.altitude) * .0015;
      camera.arc(y * scale, -x * scale);
      return 0;
    }
    camera.look(x * .003, -y * .003);
    return x * .003;
  }
  Air air(double time) {
    Air a = sampler.at(camera.radial.render(), camera.altitude, clearance(),
                       time);
    if (weather.extremeWeatherConfig().active()) {
      const auto &cfg = weather.extremeWeatherConfig();
      const float I = cfg.clampedIntensity();
      a.u10 = a.u10 * extreme_weather::windMultiplier(cfg);
      if (cfg.kind == extreme_weather::Kind::Lightning) {
        a.storm = std::max(a.storm, I);
        a.rain = std::clamp(std::max(a.rain, extreme_weather::rainBoost(cfg)), 0.f, 1.f);
      } else if (cfg.kind == extreme_weather::Kind::Blizzard) {
        a.storm = std::max(a.storm, .85f * I);
      } else if (cfg.kind == extreme_weather::Kind::Sandstorm) {
        a.dust = std::max(a.dust, I);
      }
    }
    return a;
  }
  void setExtremeWeather(const extreme_weather::Config &cfg) {
    weather.setExtremeWeather(cfg);
  }
  const extreme_weather::Config &extremeWeatherConfig() const noexcept {
    return weather.extremeWeatherConfig();
  }
  Air listenerAir(double time) {
    const V3 dir = normalized(lastViewEyeD).render();
    return sampler.at(dir, lastViewAltitude, lastViewAltitude - floorAt(dir), time);
  }
  // Creature mode: the Cliff Runner takes the view where the camera is.
  // rider.release() hands it back to the free camera, which carries on from
  // where the chase camera was.
  bool creature() const { return rider.active(); }
  void possess(double time) {
    prototypes.release();
    rider.possess(camera, time);
    rider.follow(camera, feel);
    resetTemporal();
  }

  // The rock that stands on the globe as geometry, for its switches and
  // timings.
  Cliffs &rock() { return cliffs; }

  // Bake every visible tile before the next frame instead of streaming them.
  const char *visitFauna(const std::string &shot,double time) {
    using S=SpeciesId;
    wildlife.flush();
    globe.updateSeasons(time);
    auto &macro=globe.faunaSim();
    auto surfaces=faunaSurfaces(time);
    bool fire=shot=="fauna-fire", reef=shot=="fauna-reef";
    bool oceanShot=reef || shot=="fauna-ocean";
    bool spiderGroundCliff=shot=="fauna-spider-ground-cliff";
    bool spiderCliffWall=shot=="fauna-spider-cliff-wall";
    bool spiderWallBark=shot=="fauna-spider-wall-bark";
    bool spiderStage=spiderGroundCliff || spiderCliffWall || spiderWallBark;
    bool spider=shot=="fauna-spider" || spiderStage;
    bool herdSteer=shot=="fauna-herd-steer";
    bool herdShot=shot=="fauna-herd" || herdSteer;
    bool predatorAmbush=shot=="fauna-predator-ambush";
    bool predatorPursuit=shot=="fauna-predator-pursuit";
    bool predatorStage=predatorAmbush || predatorPursuit;
    bool hunt=shot=="fauna-hunt", flyers=shot=="fauna-flyers", brush=shot=="fauna-brush";
    S primary=oceanShot?S::KelpSkimmer:spider?S::CragArachnid:S::SedgeStrider;

    // Deterministic Stage 2 paused spider multi-surface transition shots on the
    // surveyed sunlit Monsoon Bluff (ground -> basalt cliff -> vertical wall -> bark).
    if(spiderStage) {
      const auto &ms = creatureSites[0];
      Axis c = normalized(axis(jungleRegion())),
           ce = normalized(wedge({0, 0, 1}, c)), cn = wedge(c, ce);
      Axis bluffDir = normalized(c * radius + ce * ms.east + cn * ms.north);
      double bluffFloor = floorAt(bluffDir.render());
      Axis bluffOrigin = bluffDir * (radius + bluffFloor);
      auto &patch = contactsAt(bluffOrigin);
      Axis sunDir = axis(sunDirection(time));
      auto openRay = [&](Axis from, Axis dir, double reach) {
        auto r = PlanetRunner::raycastContactMesh(
            &patch.mesh, patch.frame.local(from - patch.frame.origin),
            patch.frame.local(dir), float(reach));
        return !r.found;
      };
      // Find the best sunlit target face matching the requested surface transition:
      // ground->cliff (sloped/low rock edge), cliff->wall (steep basalt wall), or wall->bark (tree trunk).
      bool foundFace = false;
      double bestScore = -1e9;
      Axis bestWorld{}, bestNormal{bluffDir};
      for(const auto &face : patch.mesh.faces) {
        if(spiderWallBark != face.bark) continue;
        V3 fc = (face.a + face.b + face.c) * (1.f / 3.f);
        if(dot(fc, fc) > 26.f * 26.f) continue;
        Axis wPos = patch.frame.point(fc, {}), wn = normalized(wPos);
        double height = skeleton::magnitude(wPos) - radius - floorAt(wn.render());
        Axis fNorm = normalized(axis(patch.frame.turn(face.normal)));
        double upDot = inner(fNorm, wn);
        if(spiderGroundCliff) {
          if(height < .35 || height > 1.15 || upDot < .05 || upDot > .62) continue;
        } else if(spiderCliffWall) {
          if(height < 1.10 || height > 2.6 || upDot < -.05 || upDot > .32) continue;
        } else {
          if(height < 1.10 || height > 2.8 || upDot < -.05 || upDot > .32) continue;
        }
        double sunLit = inner(fNorm, sunDir);
        if(sunLit < .18) continue;
        if(!openRay(wPos + fNorm * .12, fNorm, 7.5)) continue;
        if(!openRay(wPos + fNorm * .12, sunDir, 14.)) continue;
        Axis faceSide = normalized(wedge(wn, fNorm));
        if(!openRay(wPos + fNorm * 1.4 + faceSide * .9, fNorm, 5.5)) continue;
        if(!openRay(wPos + fNorm * 1.4 - faceSide * .9, fNorm, 5.5)) continue;
        double score = sunLit * 3.5 - .015 * std::sqrt(double(dot(fc, fc))) +
                       (spiderGroundCliff ? (1.2 - std::abs(height - .65))
                                          : (1.4 - std::abs(upDot - .05)));
        if(score > bestScore) {
          bestScore = score;
          bestWorld = wPos;
          bestNormal = fNorm;
          foundFace = true;
        }
      }
      if(!foundFace) throw std::runtime_error("No sunlit spider transition face found");
      // Pick a single CragArachnid cohort and stage it cleanly at the approach.
      const FaunaCohort *picked = nullptr;
      for(const auto &h : macro.cohorts())
        if(h.id && h.species == S::CragArachnid && !h.hydrated) { picked = &h; break; }
      if(!picked) throw std::runtime_error("Missing CragArachnid cohort");
      uint32_t cid = picked->id;
      Axis approachN = normalized(bestWorld + bestNormal * (spiderGroundCliff ? 1.55 : .85));
      Axis towardFace = skeleton::tangent(bestNormal * (-1), approachN);
      auto claim = macro.beginHydration(cid);
      claim->adults = 1;
      claim->juveniles = 0;
      claim->pos = approachN;
      claim->vel = towardFace.render();
      if(!macro.commitDehydration(*claim, 0))
        throw std::runtime_error("Invalid spider transition staging");
      Axis eyeRef = approachN * (radius + floorAt(approachN.render()) + 2.5);
      wildlife.update(eyeRef, towardFace, {}, 0, surfaces);
      // Force initial heading straight toward/up the target face and reset clock
      // so the spider walks smoothly instead of pausing in ambient Ambush.
      const Animal *subject = nullptr;
      for(int k = 0; k < 240; ++k) {
        wildlife.update(eyeRef, towardFace, {}, 1. / 30., surfaces);
        for(const auto &a : wildlife.active()) {
          if(a.cohort != cid) continue;
          Axis rad = normalized(a.base);
          double hgt = skeleton::magnitude(a.base) - radius - floorAt(rad.render());
          double uDot = inner(a.up, rad);
          int sup = a.pose.supportCount();
          bool hitStage = false;
          if(spiderGroundCliff) {
            bool hasSteep = false, hasGround = false;
            for(int l = 0; l < 8; ++l)
              if(a.pose.planted(l)) {
                double fd = inner(a.pose.feet[l].planted.normal, rad);
                hasSteep |= fd < .78;
                hasGround |= fd >= .78;
              }
            hitStage = k >= 10 && sup >= 4 && a.pose.maxPlantedError() < .02 &&
                       ((hasSteep && hasGround) || (uDot < .86 && uDot > .18 && hgt > .15));
          } else if(spiderCliffWall) {
            hitStage = k >= 12 && sup >= 4 && a.pose.maxPlantedError() < .02 &&
                       uDot > -.15 && uDot < .35 && hgt > .70;
          } else {
            hitStage = k >= 12 && sup >= 4 && a.pose.maxPlantedError() < .02 &&
                       a.pose.barkSupportCount() >= 4 &&
                       uDot > -.20 && uDot < .48 && hgt > .65;
          }
          if(hitStage) { subject = &a; break; }
        }
        if(subject) break;
      }
      if(!subject) {
        for(const auto &a : wildlife.active())
          if(a.cohort == cid) { subject = &a; break; }
      }
      if(!subject) throw std::runtime_error("Spider transition failed to hydrate");
      Axis up = normalized(subject->base);
      Axis target = subject->pose.joints[2].point;
      Axis surfOut = skeleton::direction(
          inner(subject->up, up) < .75 ? skeleton::tangent(subject->up, up) : bestNormal,
          bestNormal);
      Axis lit = skeleton::tangent(sunDir, up);
      Axis sideV = normalized(wedge(up, surfOut));
      Axis preferred = skeleton::direction(surfOut * .90 + sideV * .28 + lit * .22, surfOut);
      double distance = 2.75, lift = spiderGroundCliff ? .88 : .52;
      Axis bestArm = preferred;
      double bestCam = -1e12;
      for(int i = 0; i < 32; ++i) {
        double ang = (i - 16) * (pi / 32.);
        Axis arm = normalized(preferred * std::cos(ang) + sideV * std::sin(ang));
        Axis trial = target + arm * distance + up * lift;
        Axis tn = normalized(trial);
        if(surfaces.floor(tn) + .45 > skeleton::magnitude(trial) - radius) continue;
        Axis aim = normalized(target - trial);
        Axis camRight = normalized(wedge(aim, up));
        double aimDist = skeleton::magnitude(trial - target);
        double cScore = inner(arm, surfOut) * 7. + inner(arm, lit) * 2.5;
        if(surfaces.obstacle(trial, aim, aimDist - .25)) cScore -= 300.;
        // Check flanking rays so foreground trunks/boulders never clip frame edges.
        for(double off : {-.75, .75}) {
          Axis wingOrigin = trial + camRight * off;
          if(surfaces.obstacle(wingOrigin, aim, aimDist * .90)) cScore -= 90.;
        }
        if(surfaces.obstacle(trial - up * .35, aim, aimDist * .85)) cScore -= 80.;
        if(cScore > bestCam) { bestCam = cScore; bestArm = arm; }
      }
      Axis camEye = target + bestArm * distance + up * lift;
      Axis cn2 = normalized(camEye);
      double ch = std::max(skeleton::magnitude(camEye) - radius, surfaces.floor(cn2) + .35);
      Axis aim = normalized(target - cn2 * (radius + ch));
      camera.place(cn2.render(), ch, aim.render(), std::asin(std::clamp(inner(aim, cn2), -1., 1.)));
      if(offline) std::printf(
          "Fauna %s cohort %u, %zu actors, %zu carcasses, %d planted feet (%d bark), "
          "max contact err %.3f m, support normal dot radial %.3f, worst overlap %.3f m\n",
          shot.c_str(), subject->cohort, wildlife.active().size(), wildlife.carcasses().size(),
          subject->pose.supportCount(), subject->pose.barkSupportCount(),
          subject->pose.maxPlantedError(), inner(subject->up, up),
          wildlife.worstOverlap(surfaces));
      return traits(primary).name;
    }
    std::vector<std::pair<double,uint32_t>> candidates;
    for(auto &h:macro.cohorts()) {
      if(!h.id || h.species!=primary || h.hydrated) continue;
      float light=dot(h.pos.render(),sunDirection(time));
      double altitude=floorAt(h.pos.render());
      if(oceanShot ? altitude>-9. : altitude<2.) continue;
      auto province=globe.province(h.pos.render());
      double score=std::abs(light-.69)*4.;
      // Forested lowlands for the brush study. Seek an actual opening for
      // the herd/hunt and an exposed rock province for the cliff study.
      if(fire && (globe.seasonGrid().geographyCells()[macro.cellOf(h.pos)].landFraction<1 ||
                  globe.seasonGrid().geographyCells()[macro.cellOf(h.pos)].elevationM<=0)) continue;
      if(herdShot || fire || predatorStage) {
        // Open meadow on the temperate fringe; graze beside the understory.
        score+=4.*std::abs(province.wet-.29)+4.*std::abs(province.dry-.21);
        if(altitude>1150 || altitude<8.) score+=8.;
      } else if(!brush && !oceanShot && province.dry<.64 && altitude<1480) score+=9.;
      if(spider) {
        score-=.6*province.belt;
        score+=.14*h.size();
        for(auto other:macro.queryCohortsWithin(h.pos,90))
          if(other!=h.id) score+=4.;
      }
      score+=oceanShot?std::min(8.,std::abs(altitude+13.)*.008):
                brush?std::abs(globe.province(h.pos.render()).wet-.70):
                std::abs(altitude-320.)*.00035;
      candidates.emplace_back(score,h.id);
    }
    std::sort(candidates.begin(),candidates.end());
    if(candidates.empty()) throw std::runtime_error("No active fauna showcase cohort");
    uint32_t id=candidates.front().second;
    Axis site=macro.cohorts()[id%macro.capacity].pos;
    if(reef) site=normalized(axis(marineSites[0].radial));
    if(fire) {
      if(!globe.seasonGrid().showcaseIgnition(site.render(),true))
        throw std::runtime_error("Wildfire showcase requires dry land");
      if(weather.ecoOverlayMode==3 || weather.ecoOverlayMode==5) {
        camera.place(site.render(),92000.,{0,0,1},-1.54);
        return "Wildfire succession";
      }
    }
    if(reef && weather.ecoOverlayMode==4) {
      camera.place(site.render(),190000.,marineSites[0].bearing,-1.45);
      return "Coastal migrations";
    }
    Axis course=skeleton::tangent(axis(sunDirection(time)),site);
    if(spider) {
      // Find an exposed, illuminated contact face beside a real colony.
      bool found=false;
      double topScore=-1e9;
      unsigned inspected=0;
      for(auto candidate:candidates) {
        auto &h=macro.cohorts()[candidate.second%macro.capacity];
        if(dot(h.pos.render(),sunDirection(time))<.46f) continue;
        if(found && macro.queryCohortsWithin(h.pos,90).size()>1) continue;
        auto &patch=contactsAt(h.pos*(radius+floorAt(h.pos.render())));
        if(++inspected>56 && found) break;
        double best=topScore;
        for(auto &face:patch.mesh.faces) {
          V3 center=(face.a+face.b+face.c)*(1.f/3.f);
          if(face.bark || std::abs(face.normal.y)>.38f || dot(center,center)>27*27) continue;
          Axis world=patch.frame.point(center,{}), n=normalized(world);
          double height=skeleton::magnitude(world)-radius-floorAt(n.render());
          if(height<.45 || height>2.) continue;
          Axis normal=axis(patch.frame.turn(face.normal));
          double score=inner(normal,axis(sunDirection(time)))-.015*std::sqrt(dot(center,center));
          if(score<=best || inner(normal,axis(sunDirection(time)))<.16) continue;
          // Faces between basalt columns can be inside another piece. Check
          // both the daylight ray and the camera side before seating a colony.
          auto open=[&](Axis dir,double reach) {
            auto ray=PlanetRunner::raycastContactMesh(&patch.mesh,
                patch.frame.local(world+normal*.08-patch.frame.origin),
                patch.frame.local(dir),reach);
            return !ray.found;
          };
          if(!open(normal,8.) || !open(axis(sunDirection(time)),18.) ||
             !open(skeleton::direction(n+normal*.33,n),6.)) continue;
          best=topScore=score;found=true;id=h.id;
          site=normalized(world+normal*.80);
          course=skeleton::tangent(normal*(-1),site);
        }
        if(found && topScore>.65) break;
      }
    }
    // Only explicit showcase shots assemble a mixed encounter. Move existing
    // cohorts through the ownership contract, preserving every population.
    auto stage=[&](S s,Axis where,Axis heading,bool secondHerd=false) {
      const FaunaCohort *best=nullptr;
      double closest=1e12;
      for(auto &h:macro.cohorts()) {
        if(!h.id || h.species!=s || h.hydrated) continue;
        if(s==primary && (secondHerd ? h.id==id : h.id!=id)) continue;
        double d=skeleton::magnitude(h.pos-where);
        if(d<closest) {closest=d;best=&h;}
      }
      if(!best) return;
      auto claim=macro.beginHydration(best->id);
      claim->pos=where;claim->vel=heading.render();
      if(!macro.commitDehydration(*claim,0)) throw std::runtime_error("Invalid fauna showcase habitat");
    };
    Axis side=wedge(course,site);
    auto offset=[&](double along,double across){return normalized(site*radius+course*along+side*across);};
    stage(primary,site,course);
    if(oceanShot) {
      stage(S::TideLancer,offset(-12,5),course);
      if(!reef) stage(S::PelagicLeviathan,offset(13,-8),course);
    } else if(predatorStage) {
      stage(S::ThornHound,offset(-16,2),side);
    } else if(herdSteer) {
      // No predator interference: observe clean herd spacing and terrain steering.
    } else if(!spider && !fire) {
      double huntCenter=herdShot?58.:0.;
      if(herdShot) stage(primary,offset(huntCenter,0),course,true);
      stage(S::ThornHound,offset(huntCenter-15,1),course);
      stage(S::CarrionKite,offset(huntCenter-5,5),side);
      if(flyers) stage(S::WildCliffRunner,offset(0,-6),side);
    }
    camera.radial=site;
    camera.altitude=floorAt(site.render())+3.;
    Axis eye=site*(radius+habitatAltitudeForCamera(primary,site,surfaces));
    wildlife.update(eye,course,{},0,surfaces);
    int frames=fire?48:spider?450:predatorAmbush?12:predatorPursuit?160:herdSteer?150:(hunt || herdShot)?390:flyers?75:brush?90:oceanShot?45:10;
    for(int k=0;k<frames;++k) {
      wildlife.update(eye,course,{},1./30.,surfaces);
      if(brush) {
        RenderFrame f;
        f.eyeD=eye;
        biosphere.stepFaunaWake(eye,1./30.,foliageBodies(f,5.,k==0),k==0);
      }
      if(predatorAmbush && k>=8 &&
         std::any_of(wildlife.active().begin(),wildlife.active().end(),
                     [](const Animal &a){return a.species==S::ThornHound && a.action==AnimalAction::Ambush;})) break;
      if(predatorPursuit && k>=40 && wildlife.carcasses().empty() &&
         std::any_of(wildlife.active().begin(),wildlife.active().end(),
                     [](const Animal &a){return a.species==S::ThornHound && a.action==AnimalAction::Chase && skeleton::magnitude(a.velocity)>4.5;}) &&
         wildlife.worstOverlap(surfaces)<.05) break;
      // Hold the frame until a fresh kill's survivors have stepped clear of
      // the remains, so the still shows the spacing the herd keeps.
      if((hunt || (herdShot && !herdSteer)) && k>115 && !wildlife.carcasses().empty() &&
         std::any_of(wildlife.active().begin(),wildlife.active().end(),
                     [](const Animal &a){return a.action==AnimalAction::Circle;}) &&
         wildlife.worstOverlap(surfaces)<.05) break;
      if(spider && k>11 && std::any_of(wildlife.active().begin(),wildlife.active().end(),
            [&](auto &a){return a.cohort==id && a.pose.supportCount()>=4 && inner(a.up,site)<.60 &&
                          skeleton::magnitude(a.base)-radius-floorAt(normalized(a.base).render())>.65;})) break;
    }
    // A still taken on the tick of a kill or mid-strike catches bodies in
    // contact. Give the encounter a moment to step apart before framing.
    for(int k=0;k<60 && !spider && !predatorAmbush && wildlife.worstOverlap(surfaces)>=.05;++k) {
      wildlife.update(eye,course,{},1./30.,surfaces);
      if(brush) {
        RenderFrame f;
        f.eyeD=eye;
        biosphere.stepFaunaWake(eye,1./30.,foliageBodies(f,5.,false),false);
      }
    }
    const Animal *subject=nullptr;
    double best=-1e9;
    for(auto &a:wildlife.active()) {
      S focusSpecies = flyers ? S::CarrionKite : predatorStage ? S::ThornHound : primary;
      if(a.species!=focusSpecies || ((herdShot || spider) && !predatorStage && a.cohort!=id)) continue;
      double score= -skeleton::magnitude(a.base-eye)*.03;
      if(predatorAmbush && a.action==AnimalAction::Ambush) score+=25.;
      if(predatorPursuit && a.action==AnimalAction::Chase) score+=25.;
      if(herdSteer && a.action==AnimalAction::Roam && skeleton::magnitude(a.velocity)>.3) score+=8.;
      if(spider) {
        auto p=a.pose.joints[1].point;
        if(surfaces.obstacle(p,axis(sunDirection(time)),18.)) score-=70;
        if(surfaces.obstacle(p,a.up,6.)) score-=45;
        if(surfaces.obstacle(p,normalized(p),8.)) score-=35;
        score+=inner(a.up,axis(sunDirection(time)))*3.;
      }
      if(spider && a.pose.supportCount()<4) score-=160.;
      if(spider && a.index==0 && inner(a.up,site)<.6) score+=5.;
      if(spider) score+=100*std::clamp(1.-std::abs(inner(a.up,site)),0.,1.)+
                  std::clamp(skeleton::magnitude(a.base)-radius-floorAt(normalized(a.base).render()),0.,2.);
      if(brush && a.action==AnimalAction::Flee) score+=2;
      if(!a.juvenile) score+=.6;
      if(a.action==AnimalAction::Graze && !brush) score+=.8;
      if(score>best){best=score;subject=&a;}
    }
    if(!subject) throw std::runtime_error("Fauna showcase failed to hydrate");
    Axis up=normalized(subject->base), target=subject->pose.joints[2].point;
    Axis lit=skeleton::tangent(axis(sunDirection(time)),up);
    Axis from=skeleton::direction(lit*.62+wedge(up,subject->heading)*.78,lit);
    double distance=spider?3.6:predatorAmbush?9.5:predatorPursuit?13.:herdSteer?12.:reef?7.5:oceanShot?14.:hunt?17.:flyers?10.5:brush?7.0:10.;
    double lift=spider?.65:predatorStage?2.4:herdSteer?2.8:reef?1.8:oceanShot?2.8:hunt?1.8:flyers?-2.8:brush?1.5:2.1;
    if(predatorStage) {
      const Animal *nearestPrey=nullptr;
      double pd=1e9;
      for(const auto &a:wildlife.active())
        if(a.species==S::SedgeStrider) {
          double d=skeleton::magnitude(a.base-subject->base);
          if(d<pd){pd=d;nearestPrey=&a;}
        }
      if(nearestPrey) {
        Axis toP=skeleton::tangent(nearestPrey->base-subject->base,up);
        target=subject->pose.joints[2].point*.58+nearestPrey->pose.joints[2].point*.42;
        from=skeleton::direction(toP*(-.72)+wedge(up,toP)*.69,lit);
      }
    }
    if(spider && inner(subject->up,up)<.75)
      from=skeleton::direction(skeleton::tangent(subject->up,up)*.90+from*.32,from);
    if(oceanShot) {
      // Frame the shoal against its largest neighbor. Check both ends of
      // each long body when choosing the camera side below.
      const Animal *apex=nullptr;
      double closest=60.;
      for(const auto &a:wildlife.active()) if(a.species==(reef?S::TideLancer:S::PelagicLeviathan)) {
        double d=skeleton::magnitude(a.base-target);
        if(d<closest) {closest=d;apex=&a;}
      }
      if(apex) target=target*.68+apex->pose.joints[1].point*.32;
    }
    if(hunt && !wildlife.carcasses().empty()) {
      auto &r=wildlife.carcasses().front();
      target=r.pos*(radius+r.altitude+3.1);
    }
    Axis preferred=from;
    double bestView=-1e12;
    // Score actual lines of sight. A foreground grazer or a buttress a
    // metre from the lens can otherwise hide the entire encounter.
    for(int i=0;i<32;++i) {
      double angle=i*2*pi/32;
      Axis arm=preferred*std::cos(angle)+wedge(up,preferred)*std::sin(angle);
      Axis trial=target+arm*distance+up*lift;
      Axis n=normalized(trial);
      if(surfaces.floor(n)+.32>skeleton::magnitude(trial)-radius) continue;
      Axis aim=normalized(target-trial);
      double cost=inner(arm,lit)*2.+inner(arm,preferred);
      if(auto wall=surfaces.obstacle(trial,aim,skeleton::magnitude(trial-target)-.35)) cost-=200;
      for(auto &a:wildlife.active()) {
        Axis delta=a.pose.joints[2].point-trial;
        double z=inner(delta,aim);
        double lateral=skeleton::magnitude(delta-aim*z);
        if(oceanShot) {
          Axis across=skeleton::tangent(wedge(up,aim),up);
          for(int joint:{0,4,8}) {
            const auto &j=a.pose.joints[joint];
            Axis v=j.point-trial;
            double depth=inner(v,aim), width=std::abs(inner(v,across));
            if(skeleton::magnitude(v)<2.+j.radius) cost-=70.;
            if(a.species==(reef?S::TideLancer:S::PelagicLeviathan) && depth>3. && depth<48. &&
               width<depth*.72 && std::abs(inner(v,up)-inner(aim,up)*depth)<.4*depth)
              cost+=.85;
          }
        }
        if(&a==subject && !hunt) continue;
        if(z>0 && z<distance-.8) {
          double bound=std::max(.6,double(skeleton::rigFor(a.species).bodyLength)*.53);
          cost-=std::max(0.,bound+1.-lateral)*2.0;
          if(z<2 && lateral<2.) cost-=60;
        }
        if(z>distance*.70 && z<distance+12 && lateral<z*.7) cost+=.08;
      }
      if(spider) {
        cost+=inner(arm,subject->up)*6.;
        if(surfaces.obstacle(trial,up,8.)) cost-=70;
        if(surfaces.obstacle(trial,axis(sunDirection(time)),18.)) cost-=45;
      }
      if(oceanShot) cost+=std::abs(inner(arm,wedge(up,subject->heading)))*(reef?12.:3.);
      if(reef) {
        for (const auto &a:wildlife.active()) {
          Axis delta=a.base-trial;
          double z=inner(delta,aim);
          if(z>0 && z<3.5) cost-=12.;
        }
      }
      if(hunt) for(auto &a:wildlife.active()) if(a.species==S::CarrionKite) {
        Axis d=a.base-trial;
        double z=inner(d,aim);
        if(z>2 && std::abs(inner(d,up)-inner(aim,up)*z)<.43*z &&
                  std::abs(inner(d,skeleton::tangent(wedge(up,aim),up)))<.8*z) cost+=1.;
      }
      if(cost>bestView) {bestView=cost;from=arm;}
    }
    eye=target+from*distance+up*lift;
    Axis n=normalized(eye);
    double height=std::max(skeleton::magnitude(eye)-radius,surfaces.floor(n)+.35);
    if(oceanShot) height=std::min(height,surfaces.water(n)-.65);
    Axis aim=normalized(target-n*(radius+height));
    camera.place(n.render(),height,aim.render(),std::asin(std::clamp(inner(aim,n),-1.,1.)));
    if(offline) std::printf("Fauna %s cohort %u, %zu actors, %zu carcasses, %d planted feet, support normal dot radial %.3f, worst overlap %.3f m\n",
           shot.c_str(),subject->cohort,wildlife.active().size(),wildlife.carcasses().size(),subject->pose.supportCount(),inner(subject->up,up),
           wildlife.worstOverlap(surfaces));
    if(offline && (reef || fire)) {
      auto count=[&](SpeciesId s, bool fleeing=false) {
        return std::count_if(wildlife.active().begin(),wildlife.active().end(),[&](const Animal &a) {
          return a.count>0 && a.species==s && (!fleeing || a.action==AnimalAction::Flee);
        });
      };
      std::cout<<"Encounter: "<<count(S::SedgeStrider,true)<<" fleeing striders, "
               <<count(S::KelpSkimmer)<<" skimmers, "<<count(S::TideLancer)<<" lancers\n";
    }
    return traits(primary).name;
  }
  static double habitatAltitudeForCamera(SpeciesId species,Axis n,const FaunaSurfaces &surface) {
    return traits(species).habitat==Habitat::Marine?surface.water(n)-4.:surface.floor(n)+2.;
  }
  const char *visitWildlifeS3(const std::string &shot, double time) {
    using namespace wildlife_s3;
    wildlife.flush();
    globe.updateSeasons(time);
    auto surfaces = faunaSurfaces(time);
    wildlifeS3Staged = true;

    auto regionalAt = [&](V3 center, double eastM, double northM) -> Axis {
      Axis c = normalized(axis(center));
      Axis e = normalized(wedge({0, 0, 1}, c));
      Axis n = wedge(c, e);
      return normalized(c + (e * eastM + n * northM) * (1.0 / radius));
    };

    BiomeSample sample{};
    sample.seasonPhase = float(std::fmod(std::max(0.0, time) / yearSeconds, 1.0));
    const uint32_t seed = uint32_t(world.seed.masterSeed ^ 0x53a7f13du);

    if (shot == "wildlife-s3-highlands") {
      // Sunlit Rift highlands overlook bench with grazing antlered herd +
      // stalking ridge predator framed against the alpine peaks.
      Axis center = regionalAt(mountainRegion(), 20400.0, 2400.0);
      Axis east = normalized(wedge({0, 0, 1}, center));
      Axis north = wedge(center, east);
      Axis fwd = normalized(north * 0.82 - east * 0.57);
      Axis right = normalized(wedge(fwd, center));

      sample.elevationM = surfaces.floor(center);
      sample.waterLevelM = surfaces.water(center);
      sample.wetness = 0.34f;
      sample.aridity = 0.14f;
      sample.canopyCover = 0.08f;
      sample.windSpeedMps = 6.5f;
      sample.seasonalMigrationDir = normalized(fwd * 0.7 + right * 0.7).render();

      wildlifeS3.spawnBiomeZone(BiomeKind::Highlands, center, fwd, surfaces,
                                sample, seed);
      // Position the stalking ridge predator clearly on the sunlit left-foreground
      // flank overlooking the grazing antlered herd.
      for (auto &a : wildlifeS3.mutableActors()) {
        if (a.archetype == ArchetypeId::RidgePredator) {
          Axis pn = normalized(center + (right * -5.6 + fwd * 0.6) * (1.0 / radius));
          a.position = pn * (radius + surfaces.floor(pn));
          a.up = pn;
          a.heading = skeleton::tangent(right * 0.92 + fwd * 0.38, pn);
          a.state = CreatureState::AmbushWait;
          a.stateClock = 0.f;
          a.scale = archetypeSpec(ArchetypeId::RidgePredator).baseScale * 1.18f;
        }
      }
      // Step 1.7 s so the herd moves with 3-whisker slope avoidance and the
      // ridge predator pivots & creeps into active Stalking crouch.
      Axis farObs = center * (radius + surfaces.floor(center) + 80.0);
      for (int k = 0; k < 52; ++k)
        wildlifeS3.step(1.0 / 30.0, farObs, {}, surfaces, sample);

      // Compute herd centroid and frame from the sunlit side so both herd and
      // ridge predator sit crisp against the alpine peaks.
      Axis focus{};
      int count = 0;
      for (const auto &a : wildlifeS3.actors()) {
        focus = focus + a.position;
        ++count;
      }
      focus = focus * (1.0 / std::max(1, count));
      Axis focusN = normalized(focus);
      Axis camDir = normalized(focusN + (fwd * -11.5 + right * 5.2) * (1.0 / radius));
      double camAlt = surfaces.floor(camDir) + 2.65;
      Axis camPos = camDir * (radius + camAlt);
      Axis target = focus + focusN * 0.85;
      Axis aim = normalized(target - camPos);
      camera.place(camDir.render(), camAlt, aim.render(),
                   std::asin(std::clamp(inner(aim, camDir), -1.0, 1.0)));
      if (offline)
        std::printf("Wildlife S3 Highlands: %zu actors staged\n",
                    wildlifeS3.actors().size());
      return "Highlands grazing herd & ridge stalker";
    }

    if (shot == "wildlife-s3-desert") {
      // Surveyed desert-erg-mesa wash with real ventifact shade boulders,
      // golden wind-rippled erg sand, rosettes, and mesa backdrop.
      Axis center = regionalAt(desertRegion(), -895.0, -2166.0);
      Axis east = normalized(wedge({0, 0, 1}, center));
      Axis north = wedge(center, east);
      Axis fwd = normalized(north * std::cos(-1.00) + east * std::sin(-1.00));
      Axis sunD = axis(sunDirection(time));

      // Exact ventifact boulder sites from desert::Scatter::ergMesaHero().
      constexpr std::array<std::pair<double, double>, 6> realVentifacts{{
          {-856.0, -2154.0}, {-898.0, -2168.0}, {-924.0, -2184.0},
          {-875.0, -2188.0}, {-918.0, -2116.0}, {-948.0, -2154.0}
      }};
      std::vector<ShelterBoulder> boulders;
      for (const auto &[bx, bz] : realVentifacts) {
        Axis bn = regionalAt(desertRegion(), bx, bz);
        Axis shade = skeleton::tangent(sunD * -1.0, bn);
        boulders.push_back({bn * (radius + surfaces.floor(bn)), 1.65, shade});
      }

      sample.elevationM = surfaces.floor(center);
      sample.waterLevelM = surfaces.water(center);
      sample.wetness = 0.04f;
      sample.aridity = 0.92f;
      sample.canopyCover = 0.0f;
      sample.windSpeedMps = 7.5f;
      sample.dustIntensity = 0.08f;

      wildlifeS3.spawnBiomeZone(BiomeKind::Desert, center, fwd, surfaces,
                                sample, seed, boulders);
      // Place creatures right around the foreground ventifact boulders so they
      // dart cleanly across the sunlit erg sand and tuck into boulder shade.
      constexpr std::array<std::pair<double, double>, 9> sandSpots{{
          {-892.0, -2162.0}, {-886.0, -2170.0}, {-904.0, -2160.0},
          {-881.0, -2164.0}, {-896.5, -2167.0}, {-899.5, -2169.5},
          {-878.0, -2184.0}, {-910.0, -2172.0}, {-890.0, -2175.0}
      }};
      auto &actors = wildlifeS3.mutableActors();
      for (size_t i = 0; i < actors.size() && i < sandSpots.size(); ++i) {
        Axis an = regionalAt(desertRegion(), sandSpots[i].first, sandSpots[i].second);
        actors[i].position = an * (radius + surfaces.floor(an));
        actors[i].up = an;
        actors[i].targetAnchor = int((i + 1) % boulders.size());
      }
      // Step 1.5 s calm darting, then pulse a brief local approach near boulder #1
      // so 2-3 armored burrowers tuck partially into boulder shade while others dart.
      Axis farObs = center * (radius + surfaces.floor(center) + 80.0);
      for (int k = 0; k < 45; ++k)
        wildlifeS3.step(1.0 / 30.0, farObs, {}, surfaces, sample);
      Axis nearBoulder = boulders[1].position + normalized(boulders[1].position) * 1.5;
      for (int k = 0; k < 18; ++k)
        wildlifeS3.step(1.0 / 30.0, nearBoulder, {}, surfaces, sample);

      Axis camDir = regionalAt(desertRegion(), -887.5, -2172.0);
      double camAlt = surfaces.floor(camDir) + 1.65;
      Axis camPos = camDir * (radius + camAlt);
      Axis focusN = regionalAt(desertRegion(), -900.0, -2166.5);
      Axis target = focusN * (radius + surfaces.floor(focusN) + 0.55);
      Axis aim = normalized(target - camPos);
      camera.place(camDir.render(), camAlt, aim.render(),
                   std::asin(std::clamp(inner(aim, camDir), -1.0, 1.0)));
      if (offline)
        std::printf("Wildlife S3 Desert: %zu actors, %zu shade boulders\n",
                    wildlifeS3.actors().size(), boulders.size());
      return "Desert sand-skimmers & shade burrowers";
    }

    if (shot == "wildlife-s3-jungle") {
      // Surveyed sunlit Monsoon forest floor clearing (`jungle-floor` locale).
      Axis camDir = regionalAt(jungleRegion(), 260.0, 4800.0);
      Axis east = normalized(wedge({0, 0, 1}, camDir));
      Axis north = wedge(camDir, east);
      const double yaw = 1.174;
      Axis fwd = normalized(north * std::cos(yaw) + east * std::sin(yaw));
      Axis right = normalized(wedge(fwd, camDir));
      Axis center = normalized(camDir + fwd * (9.0 / radius));

      std::vector<PerchSpot> perches;
      constexpr std::array<std::pair<double, double>, 9> perchOffsets{{
          {-2.8, -1.8}, {-1.2, -0.5}, {0.8, -1.2}, {2.6, -0.6}, {-3.4, 1.4},
          {-0.6, 1.8},  {1.8, 1.2},   {3.5, 2.2},  {0.2, 3.0}
      }};
      for (size_t i = 0; i < perchOffsets.size(); ++i) {
        Axis pn = normalized(
            center + (right * perchOffsets[i].first + fwd * perchOffsets[i].second) *
                         (1.0 / radius));
        double alt = surfaces.floor(pn) + 0.35 + 0.45 * double(i % 3);
        perches.push_back({pn * (radius + alt), pn});
      }

      sample.elevationM = surfaces.floor(center);
      sample.waterLevelM = surfaces.water(center);
      sample.wetness = 0.85f;
      sample.aridity = 0.05f;
      sample.canopyCover = 0.88f;
      sample.windSpeedMps = 3.2f;

      wildlifeS3.spawnBiomeZone(BiomeKind::Jungle, center, fwd, surfaces,
                                sample, seed, {}, {}, perches);
      // Place canopy gliders directly over the sunlit clearing corridor and
      // floor wildlife in the foreground clearing.
      int gliderIdx = 0, floorIdx = 0;
      for (auto &a : wildlifeS3.mutableActors()) {
        if (a.archetype == ArchetypeId::CanopyGlider) {
          double gx = (gliderIdx == 0 ? -3.2 : gliderIdx == 1 ? 2.8 : 0.4);
          double gz = 4.0 + double(gliderIdx) * 3.8;
          Axis gn = normalized(center + (right * gx + fwd * gz) * (1.0 / radius));
          a.position = gn * (radius + surfaces.floor(gn) + 7.2 + double(gliderIdx) * 1.4);
          a.up = gn;
          a.heading = normalized(right * (gliderIdx == 1 ? -0.8 : 0.75) + fwd * 0.55);
          ++gliderIdx;
        } else if (a.archetype == ArchetypeId::JungleFloorScavenger) {
          double fx = (floorIdx == 0 ? -2.4 : floorIdx == 1 ? 2.2 : -0.4);
          double fz = (floorIdx == 0 ? -2.2 : floorIdx == 1 ? -0.8 : 1.6);
          Axis fn = normalized(center + (right * fx + fwd * fz) * (1.0 / radius));
          a.position = fn * (radius + surfaces.floor(fn));
          a.up = fn;
          a.heading = normalized(right * (floorIdx == 1 ? -0.85 : 0.72) + fwd * 0.4);
          ++floorIdx;
        }
      }
      // Trigger a startled flock takeoff burst via an approaching rider/observer
      // so part of the flock is bursting upward through sunlit shafts while
      // trailing birds are just launching from the clearing floor!
      Axis startlePos = camDir * (radius + surfaces.floor(camDir) + 1.6);
      Axis startleVel = fwd * 8.5;
      for (int k = 0; k < 22; ++k)
        wildlifeS3.step(1.0 / 30.0, startlePos, startleVel, surfaces, sample);

      double camAlt = surfaces.floor(camDir) + 2.35;
      camera.place(camDir.render(), camAlt, fwd.render(), 0.14);
      if (offline)
        std::printf("Wildlife S3 Jungle: %zu actors (startled flock burst)\n",
                    wildlifeS3.actors().size());
      return "Jungle startled flock & canopy gliders";
    }

    // Default / "wildlife-s3-kelp": Underwater Giant Kelp Forest & Canyon Reef
    // 3D boid schooling fish shoal weaving around real kelp stalks!
    const auto &ks = marineSites[1]; // ocean-kelp
    Axis camDir = normalized(axis(ks.radial));
    Axis side = normalized(wedge(axis(ks.bearing), camDir));
    Axis fwd = wedge(camDir, side);
    Axis center = normalized(camDir + fwd * (4.6 / radius));

    // Exact giant kelp holdfast/stalk sites from specimens::kelp[].
    constexpr std::array<std::pair<double, double>, 5> realKelp{{
        {-4.4, 6.4}, {3.6, 5.8}, {-2.4, 5.4}, {-4.8, 8.0}, {2.8, 4.9}
    }};
    std::vector<KelpObstacle> kelpObs;
    for (const auto &[kx, kz] : realKelp) {
      Axis kn = normalized(camDir + (side * kx + fwd * kz) * (1.0 / radius));
      double kBed = surfaces.floor(kn);
      double kSea = surfaces.water(kn);
      kelpObs.push_back({kn * (radius + kBed), kn, 0.72,
                         std::max(6.0, (kSea - kBed) * 0.90)});
    }

    sample.elevationM = surfaces.floor(center);
    sample.waterLevelM = surfaces.water(center);
    sample.wetness = 1.0f;
    sample.aridity = 0.0f;
    sample.canopyCover = 0.0f;

    wildlifeS3.spawnBiomeZone(BiomeKind::OceanKelp, center, fwd, surfaces,
                              sample, seed, {}, kelpObs);
    // Position the school right in the sunlit midground kelp corridor (4.5 m
    // ahead of camera) where the kelp fronds and light shafts cross.
    double camBed = globe.seabedAt(ks.radial);
    double camAlt = camBed + ks.eyeHeight;
    Axis camPos = camDir * (radius + camAlt);
    Axis lookDir = normalized(fwd * std::cos(double(ks.pitch)) +
                              camDir * std::sin(double(ks.pitch)));
    Axis schoolBandCenter = camPos + lookDir * 4.5;
    Axis schoolBandN = normalized(schoolBandCenter);
    double bandAlt = std::clamp(skeleton::magnitude(schoolBandCenter) - radius,
                                surfaces.floor(schoolBandN) + 1.2,
                                surfaces.water(schoolBandN) - 1.2);
    for (auto &a : wildlifeS3.mutableActors()) {
      Axis an = normalized(a.position);
      double aBed = surfaces.floor(an);
      double aSea = surfaces.water(an);
      double spreadY = (double(a.id % 9) - 4.0) * 0.34;
      double alt = std::clamp(bandAlt + spreadY, aBed + 0.65,
                              std::max(aBed + 0.65, aSea - 0.75));
      a.position = an * (radius + alt);
    }
    // Step 2.2 seconds so the 3D boid school weaves as a vibrant golden ribbon
    // right through the foreground/midground kelp stalks!
    for (int k = 0; k < 66; ++k)
      wildlifeS3.step(1.0 / 30.0, camPos, {}, surfaces, sample);

    cameraFov = ks.fov;
    camera.place(ks.radial, camAlt, ks.bearing, ks.pitch);
    if (offline)
      std::printf("Wildlife S3 Kelp: %zu aquatic boids, %zu kelp obstacles\n",
                  wildlifeS3.actors().size(), kelpObs.size());
    return "Underwater kelp forest 3D fish school";
  }
  bool skeletonDebug = false;
  bool offline = false;
  bool benchShading = false, weatherEnabled = true;
  void benchmarkWeather(int w, int h, double time) {
    // Keep the sun, geometry and camera fixed for paired opaque-pass timings.
    // The last two frames cross a real level-zero lattice boundary and return.
    for (int i = 1; i <= 16; i++)
      draw(w, h, time + i / 60., 1. / 60.);
    const double pinned = time + 16. / 60.;
    benchShading = true;
    for (int i = 0; i < 64; i++) {
      weatherEnabled = (i % 4 == 0 || i % 4 == 3);
      draw(w, h, pinned, 0.);
    }
    weatherEnabled = true;
    benchShading = false;
    auto saved = camera;
    camera.arc(15., 0.);
    draw(w, h, time + 1., 1. / 60.);
    camera = saved;
    draw(w, h, time + 1.02, 1. / 60.);
    if (ledger.segments()[ledger.open].span[2] > 0) {
      std::cerr << "weather bench runoff begin\n";
      for (int tick = 1; tick <= 12; ++tick)
        draw(w, h, time + 2. * tick, 1. / 60.);
      std::cerr << "weather bench runoff end\n";
    }
  }
  void loadWeatherScript(const fs::path &path) {
    weatherScript = std::make_unique<WeatherScript>(WeatherScript::load(path));
  }
  void weatherProof(int width, int height) const {
    if (!fixture)
      return;
    fixture->reportWear();
    auto pixel = [&](Axis world) {
      V3 rel = (world - camera.radial * (radius + camera.altitude)).render();
      float depth = dot(rel, camera.forward());
      float pixels =
          .5f * height / (std::max(.001f, depth) * std::tan(.5f * cameraFov));
      return std::array<float, 2>{
          width * .5f + pixels * dot(rel, camera.right()),
          height * .5f - pixels * dot(rel, camera.up())};
    };
    for (auto sample : {std::make_tuple("corner", .40f, .40f),
                        std::make_tuple("pocket", 3.40f, .40f),
                        std::make_tuple("lee", -.95f, 4.6f),
                        std::make_tuple("open", 8.f, 8.f),
                        std::make_tuple("slope", 4.4f, 3.9f),
                        std::make_tuple("lip-edge", 4.1f, .75f),
                        std::make_tuple("drip", 4.1f, 1.74f)}) {
      auto [label, u, v] = sample;
      Axis d = fixture->site(u, v);
      auto p = weathering.probe(d, 0);
      auto g = weathering.geometryProbe(d);
      auto xy = pixel(d * (radius + globe.field().elevation(d)));
      std::cerr << "weather probe " << label << " sand_mm=" << p[0]
                << " dust=" << p[1] << " wet=" << p[2] << " grime=" << p[3]
                << " channel=" << weathering.channelProbe(d)
                << " shelter=" << g[0] << " enclosure=" << g[1]
                << " sky=" << g[2] << " px=" << xy[0] << " py=" << xy[1]
                << '\n';
    }
    if (fixture->isValley())
      return;
    Axis lip = fixture->site(4.1f, 1.5f);
    Axis rim = lip * (radius + globe.field().elevation(lip));
    auto roof = pixel(rim + fixture->site(0, 0) * 2.70);
    auto foot = pixel(rim);
    std::cerr << "weather drip-line roofX=" << roof[0] << " roofY=" << roof[1]
              << " footX=" << foot[0] << " footY=" << foot[1] << '\n';
    for (auto [u, v] :
         {std::pair{0.f, 1.f}, {0.f, 4.3f}, {2.6f, 0.f}, {4.4f, 0.f}}) {
      Axis up = fixture->site(0, 0);
      Axis n = u == 0 ? fixture->normalAlongX() : fixture->normalAlongZ();
      Axis d = fixture->site(u, v);
      Axis point = d * (radius + globe.field().elevation(d)) + up * 2.7;
      Axis down = normalized(up * -1. + n * inner(up, n));
      auto start = pixel(point), end = pixel(point + down * .4);
      std::cerr << "weather gravity x=" << start[0] << " y=" << start[1]
                << " endX=" << end[0] << " endY=" << end[1] << '\n';
    }
  }
  // Keep one live clipmap for the three LOD captures. The Glass Dune Sea
  // corner is well inland on its cube face, so visit the closest seam
  // after the 9 km station and before returning to the same ground point.
  void weatherTravel(int stage, int w, int h, double time) {
    fixture->place(camera, "weather-lod");
    if (stage == 1) {
      camera.arc(9000., 0.);
      camera.altitude = floorAt(camera.radial.render()) + 1450.;
      camera.pitch = -.55;
    } else if (stage == 2) {
      auto saved = camera;
      WeatherChart chart(camera.radial);
      auto metres = chart.metres(camera.radial);
      double u = metres[0] / radius, v = metres[1] / radius;
      bool acrossU = std::abs(u) > std::abs(v);
      for (double edge : {.999, 1.001}) {
        Axis d = cubeAxis(chart.face, acrossU ? std::copysign(edge, u) : u,
                          acrossU ? v : std::copysign(edge, v));
        camera.place(d.render(), floorAt(d.render()) + 1000.,
                     saved.heading.render(), -.55);
        warmup(w, h, time, 8);
        std::cerr << "weather seam face=" << WeatherChart(d).face << '\n';
      }
      camera = saved;
    }
    resetTemporal();
    warmup(w, h, time, 32);
    std::cerr << "weather LOD stage=" << stage
              << " face=" << WeatherChart(camera.radial).face
              << " altitude=" << camera.altitude
              << " tileLevel=" << globe.finestVisibleLevel() << " time=" << time
              << '\n';
  }
  void placeLunarCamera(const std::string &shot, double time) {
    bool orbit = shot == "moon-orbit" || eclipsePhotography, rise = shot == "moon-rise";
    if (tidalField.system().moons.empty()) {
      camera.place({-.2f, .5f, .84f}, orbit ? 3000000. : 9000., sunDirection(time), .29);
      return;
    }
    int index = orbit && tidalField.system().moons.size() > 1 ? 1 : 0;
    auto moon = tidalField.moon(index, time);
    double altitude = orbit ? 3000000. : rise ? 35. : 9000.;
    double elevation = eclipsePhotography ? .35 : orbit ? -pi / 2. + std::asin(radius / (radius + altitude)) + .024
                             : rise ? .032 : .29;
    double zenith = pi / 2. - elevation;
    double separation = zenith - std::asin((radius + altitude) * std::sin(zenith) / moon.distanceM);
    Axis east = normalized(wedge({0, 0, 1}, moon.direction));
    Axis north = wedge(moon.direction, east), sun = axis(sunDirection(time));
    Axis up{};
    double best = -1.e6;
    // Choose a dusk meridian on the circle of observers at this elevation.
    // Moonrise needs an unobstructed stretch of ocean in front of the lens.
    for (int i = 0; i < 180; ++i) {
      double angle = i * (2. * pi / 180.);
      Axis across = east * std::cos(angle) + north * std::sin(angle);
      Axis n = moon.direction * std::cos(separation) + across * std::sin(separation);
      // Moonrise sits in nautical twilight (sun 8.6 degrees down), where the
      // reddened disc outshines the residual twilight glow.
      double score = -std::abs(inner(sun, n) - (rise ? -.15 : -.25));
      if (rise) {
        Axis ahead = normalized(moon.direction - n * inner(moon.direction, n));
        for (double reach : {0., 2500., 9000., 20000.})
          if (globe.field().elevation(normalized(n + ahead * (reach / radius))) > -20.)
            score -= 1.;
      }
      if (score > best) {
        best = score;
        up = n;
      }
    }
    Axis ray = normalized(moon.position - up * (radius + altitude));
    cameraFov = eclipsePhotography ? .050f : orbit ? .097f : rise ? .12f : .059f;
    camera.place(up.render(), altitude, ray.render(),
                 std::asin(std::clamp(inner(ray, up), -1., 1.)) - (rise ? .014 : 0.));
  }

  void placeGateCamera(const std::string &shot, double descent = 0.) {
    const TideGate &gate = globe.tideGate();
    bool flats = shot == "tide-flats", surge = shot == "tide-surge-super";
    // The wet throat crosses the west side of the broad opening. Keep
    // both its open boundaries inside the live solver window.
    V3 site = flats ? gate.direction(-125, -1405) : surge ? gate.direction(320, -1533)
                                                            : gate.direction(-872, 178);
    V3 target = flats ? gate.direction(-30, -1330) : surge ? gate.direction(345, -1488)
                                                              : gate.direction(-775, 10);
    double height = flats ? 24. : surge ? 7. : 42.;
    if (shot == "tide-seam") {
      // Descend over open water. The fixed gate camera sits under the arch,
      // so descending vertically there would pass through its roof.
      site = gate.direction(-775, 520);
      target = gate.direction(-775, 130);
      height = 30. + 2970. * (1. - std::clamp(descent, 0., 1.));
    }
    Axis up = normalized(axis(site));
    Axis eye = up * (radius + std::max(height, double(globe.field().elevation(up)) + 2.));
    Axis aim = normalized(normalized(axis(target)) * (radius + (flats || surge ? 0. : 9.)) - eye);
    cameraFov = flats ? .86f : 1.16f;
    camera.place(site, std::sqrt(inner(eye, eye)) - radius, aim.render(),
                 std::asin(std::clamp(inner(up, aim), -1., 1.)));
  }

  const char *visit(const std::string &shot, double time) {
    tidalField.advance(time);
    tidalGpu.update(tidalField, time);
    cameraFov = 1.f;
    eclipsePhotography = shot == "moon-eclipse";
    marineLife.reset();
    resetTemporal();
    placed = true;
    rider.release();
    prototypes.release();
    fixture.reset();
    weatherOffset = 0;
    ledgerClock = -1e30;
    if (shot == "moon-phases" || shot == "moon-rise" || shot == "moon-orbit" || eclipsePhotography) {
      placeLunarCamera(shot, time);
      if (offline) {
        std::printf("Lunar camera t=%.3f up=(%.8f,%.8f,%.8f) altitude=%.1f pitch=%.6f\n",
                    time, camera.radial.x, camera.radial.y, camera.radial.z,
                    camera.altitude, camera.pitch);
        for (size_t j = 0; j < tidalField.system().moons.size(); ++j) {
          auto moon = tidalField.moon(int(j), time);
          std::printf("%s distance=%.0f km illuminated=%.3f\n",
                      tidalField.system().moons[j].name.c_str(), moon.distanceM * .001, moon.illuminated);
        }
      }
      return eclipsePhotography ? "Lunar eclipse" : shot == "moon-rise" ? "Moonrise" : shot == "moon-orbit" ? "Lunar orbit" : "Lunar terminator";
    }
    if (shot == "tide-gate" || shot == "tide-flats" || shot == "tide-seam" || shot == "tide-surge-super") {
      placeGateCamera(shot);
      if (offline) {
        auto tide = tidalField.tide(camera.radial, time);
        double bed = globe.field().elevation(camera.radial);
        std::printf("Tide gauge t=%.3f level=%.4f m rate=%.6f m/s owner=%d bed=%.3f m "
                    "dryAge=%.0f s highMark=%.3f m up=(%.8f,%.8f,%.8f) altitude=%.1f m\n",
                    time, tide.offsetM, tide.rateMps, tide.owner, bed,
                    tidalField.dryAge(camera.radial, bed, time), tidalField.highMark(camera.radial, time),
                    camera.radial.x, camera.radial.y, camera.radial.z, camera.altitude);
      }
      return shot == "tide-flats" || shot == "tide-surge-super" ? "Monsoon mudflats" : "Tide Gate";
    }
    if (outpostEditorShot(shot))
      return visitOutpostEditorShot(shot, time);
    if (caves::CaveNetwork::isCaveShot(shot))
      return caves.placeShotCamera(shot, voxels, camera, cameraFov);
    if (weatherShot(shot)) {
      fixture = std::make_unique<WeatherFixture>(globe, shot);
      fixture->place(camera, shot);
      if (shot == "weather-rain")
        weatherOffset = 7799;
      if (shot == "weather-dry-0")
        weatherOffset = 7800;
      if (shot == "weather-dry-30")
        weatherOffset = 9600;
      if (shot == "weather-dry-120")
        weatherOffset = 15000;
      // Pin scene lighting independently of the four scripted weather epochs.
      if (shot == "weather-seq-0") weatherOffset = -6601 - time;
      if (shot == "weather-seq-1" || shot == "weather-lod") weatherOffset = -1200 - time;
      if (shot == "weather-seq-2") weatherOffset = 2700 - time;
      if (shot == "weather-seq-3") weatherOffset = 14400 - time;
      return fixture->isValley() ? "Monsoon valley weather study" : "Glass Dune Sea weather study";
    }
    brushStudy = shot == "planet-brush-run" || shot == "planet-brush-control" ||
                 shot == "jungle-collision-sway";
    feel = {};
    if (!wildlifeS3Shot(shot)) {
      wildlifeS3Staged = false;
      wildlifeS3.clear();
      wildlifeS3Layer.clear(props);
    }
    if (faunaShot(shot))
      return visitFauna(shot, time);
    if (wildlifeS3Shot(shot))
      return visitWildlifeS3(shot, time);
    if (brushStudy) {
      if (shot == "jungle-collision-sway") {
        // Stage Cliff Runner dashing past the foreground crimson rosette into
        // physical contact / vault onto the hollow nurse log, with live reactive
        // understory wake and storm-wind bark-attachment sway in view.
        rider.stage(jungleActionRun, time);
        const auto region = jungle::Chart::regional();
        const auto patch = jungle::Chart::patch(region.at(260., 4800.), 1.174);
        Axis camDir = patch.at(1.4, 2.2);
        double camH = floorAt(camDir.render()) + 1.85;
        Axis camEye = camDir * (radius + camH);
        const int steps = 70;
        for (int k = 0; k < steps; ++k) {
          cliff_flight::Input in{};
          in.pitch = 1.f;
          rider.runner.step(in, time + k * cliff_flight::dt);
          if ((k % 4) == 0) {
            RenderFrame f;
            f.eyeD = camEye;
            biosphere.stepFaunaWake(camEye, 4. * cliff_flight::dt,
                                    foliageBodies(f, 1.85, k == 0), k == 0);
          }
        }
        auto pose = rider.runner.pose();
        Axis runnerPos = pose.point(rider.runner.state.pos, rider.runner.state.pos);
        Axis logTarget = patch.at(-1.5, 7.6);
        Axis focus = runnerPos * .60 +
                     logTarget * ((radius + floorAt(logTarget.render()) + 1.1) * .40);
        Axis aim = normalized(focus - camEye);
        camera.place(camDir.render(), camH, aim.render(),
                     std::asin(std::clamp(inner(aim, camDir), -1., 1.)));
        return jungleActionRun.name;
      }
      rider.stage(brushRun, time);
      auto pose = rider.runner.pose();
      // Look across the trail from plant height, ahead of the initial body.
      Axis ahead = axis(pose.turn(rider.runner.state.frame.forward));
      Axis side = normalized(wedge(ahead, pose.up));
      Axis target = pose.origin + ahead * 3.15 + pose.up * .18;
      Axis eye = target + side * 2.6 + pose.up * 1.32;
      Axis dir = normalized(eye), aim = normalized(target - eye);
      camera.radial = dir;
      camera.altitude = std::sqrt(inner(eye, eye)) - radius;
      camera.heading = normalized(aim - dir * inner(aim, dir));
      camera.pitch = std::asin(inner(aim, dir));
      if (shot == "planet-brush-control")
        rider.release();
      return brushRun.name;
    }
    if (voxelShot(shot)) {
      if (shot == "planet-voxel-tunnel") {
        VoxelStudy::tunnel(voxels, camera);
        return "Brackwater gallery";
      }
      VoxelStudy::bankCamera(camera);
      auto update = [&] {
        RenderFrame f;
        f.eyeD = camera.radial * (radius + camera.altitude);
        f.forward = camera.forward();
        f.time = time;
        water.step(f, globe, 0, false, &tidalField);
      };
      update(); // Start with the original river and a dry bank.
      bool dam = shot.find("-dam") != std::string::npos;
      bool before = shot.find("-before") != std::string::npos;
      bool during = shot.find("-during") != std::string::npos;
      bool pit = shot.find("-pit") != std::string::npos;
      if (!pit || !before)
        VoxelStudy::basin(voxels);
      if (dam) {
        VoxelStudy::channel(voxels);
        VoxelStudy::dam(voxels);
      }
      update();
      water.advanceStudy(12);
      if (pit && !before)
        water.advanceStudy(during ? 650 : 9000);
      else if (!before) {
        if (dam)
          VoxelStudy::blast(voxels);
        else
          VoxelStudy::channel(voxels);
        update();
        water.advanceStudy(during ? 75 : 520);
      }
      placed = false;
      drawnEye = camera.radial * (radius + camera.altitude);
      return pit ? "Brackwater seep" : dam ? "Brackwater dam" : "Brackwater breach";
    }
    using marine::Activity;
    Activity activity = shot == "ocean-boat-storm"     ? Activity::Vessel
                        : shot == "ocean-sub-dive"     ? Activity::Sub
                        : shot == "ocean-wildlife"     ? Activity::Habitat
                        : shot == "ocean-dredge-plume" ? Activity::Mining
                                                       : Activity::Inactive;
    if (activity != Activity::Inactive) {
      auto &site = marineSites[activity == Activity::Sub ? 1 : 0];
      Axis up = normalized(axis(site.radial)), ahead = axis(site.bearing);
      if (activity == Activity::Vessel) {
        ocean::Packet packet(time);
        up = normalized(packet.origin +
                        (packet.along * -68. + packet.across * 28.) *
                            (1. / radius));
        ahead = normalized(packet.along + packet.across * .37);
      }
      marineLife.start(
          activity, up, ahead, time,
          [this](Axis p) { return globe.field().elevation(p); }, true);
      if (activity == Activity::Vessel)
        marineLife.hull.pos.y =
            sampleWater(up * radius, marineLife.clock()).height;
      cameraFov = activity == Activity::Vessel ? 1.02f : 1.16f;
      marineLife.installCamera(camera);
      return activity == Activity::Vessel   ? "Storm survey vessel"
             : activity == Activity::Sub    ? "Shelf submersible"
             : activity == Activity::Mining ? "Nodule dredge"
                                            : "Reef school";
    }
    if (shot == "ocean-storm-deck" || shot == "ocean-waterline" ||
        shot == "ocean-snell") {
      ocean::Packet group(time);
      bool deck = shot == "ocean-storm-deck", window = shot == "ocean-snell";
      Axis d = normalized(group.origin + (group.along * (deck ? -67. : -166.) +
                                          group.across * (deck ? 34. : 130.)) *
                                             (1. / radius));
      Axis bearing =
          normalized(group.along - group.across * (deck ? .58 : .22));
      cameraFov = window ? 1.98f : 1.08f;
      camera.place(d.render(), 0, bearing.render(),
                   window ? 1.53
                   : deck ? .19
                          : 0.);
      camera.altitude =
          sampleWater(camera.radial * radius, time).height + (deck     ? 3.2
                                                              : window ? -8.
                                                                       : 0.);
      return shot == "ocean-snell"       ? "Snell's window"
             : shot == "ocean-waterline" ? "Crossing a storm swell"
                                         : "Storm deck";
    }
    if (shot == "ocean-deck" || shot == "ocean-500m" || shot == "ocean-3km" ||
        shot == "audit-ocean-25m") {
      V3 site = unit({-.206043982f, .497593412f, .842583333f});
      double height = shot == "ocean-deck"      ? 3.
                      : shot == "audit-ocean-25m" ? 25.
                      : shot == "ocean-500m"    ? 500.
                                                : 3000.;
      if (height < 10.) {
        site = unit({.1980744251f, .7421399871f, .6403083333f});
        height = sampleOcean(axis(site) * radius, time).height + 3.;
        camera.place(site, height, {-.5411560f, .6274665f, -.5598535f}, -.015);
      } else {
        camera.place(site, height, sunDirection(time),
                     height < 100. ? -.22 : height < 1000. ? -.32 : -.57);
      }
      return "Offshore swell";
    }
    if (shot == "audit-coast-300m") {
      const auto &site = marineSites[4];
      V3 d = unit(site.radial);
      double surface = std::max(double(globe.seabedAt(d)), sampleWater(axis(d) * radius, time).height);
      cameraFov = 1.08f;
      camera.place(d, surface + 300., site.bearing, -.34);
      return "Coastal flight 300 m";
    }
    if (shot == "audit-cloud-lookup" || shot == "audit-cloud-2500m") {
      V3 site = stormDirection(time, 0);
      bool high = shot == "audit-cloud-2500m";
      double base = std::max(0., double(floorAt(site)));
      camera.place(site, base + (high ? 2500. : 3.), {-.6f, .75f, .38f},
                   high ? -.05 : .36);
      return high ? "Cloud deck 2.5 km" : "Cloud ground look-up";
    }
    for (auto site : marineSites) {
      bool coast = std::string_view(site.destination.shot) == "ocean-coast-surf";
      bool aliasCoast = coast && shot == "rocky-coast";
      bool close = coast && shot == "coast-swash-close";
      bool flight = coast && shot == "coast-swash-flight";
      if (shot != site.destination.shot && !aliasCoast && !close && !flight)
        continue;
      if (shot=="ocean-reef") site=reefChannel;
      V3 d = unit(site.radial);
      if (close || flight) {
        double surface = std::max(double(globe.seabedAt(d)), sampleWater(axis(d)*radius,time).height);
        camera.place(d, surface + (close ? .3 : 3000.), site.bearing, close ? -.55 : -1.15);
        return close ? "Swash detail" : "Intertidal coast from flight";
      }
      cameraFov = site.fov;
      camera.place(d, globe.seabedAt(d) + site.eyeHeight, site.bearing,
                   site.pitch);
      return site.destination.name;
    }
    if (shot == "ocean-shelf") {
      V3 coast = unit({.277965707f, .688243212f, .670116667f});
      camera.place(coast, 210., {.92723186f, -.37448776f, 0.f}, -.92);
      return "Continental shelf";
    }
    if (shot == "ocean-canyon") {
      V3 site = unit({.084104404f, .204855037f, -.975172222f});
      camera.place(site, -10., {-.16f, -.97f, -.21f}, -.38);
      camera.arc(-3., 0.);
      return "Submerged shelf wall";
    }
    if (shot == "riparian-estuary") {
      return flora::placeProof(camera, globe, "brackwater-forest");
    }
    if (shot == "riparian-fauna-hero") {
      // Sunlit Brackwater waterline & bare wet mud close-up showcasing all 3
      // Stage-2 Point-Skeleton rigged coastal species (scuttling crab with
      // threat-raised pincers, emerging creek otter, and wading/flapping wader bird).
      auto stand = shore::Stand::estuary();
      auto findWl = [&](double z) -> double {
        for (double x = -18.0; x <= 12.0; x += 0.25) {
          Axis d = stand.chart.at(x, z);
          float wH = shore::surveyStage(d).value_or(0.f);
          if (floorAt(d.render()) - wH >= 0.0f)
            return x;
        }
        return 0.0;
      };
      double wl = findWl(-13.4);
      Axis eyeDir = stand.chart.at(wl + 0.45, -8.7);
      Axis tgtDir = stand.chart.at(wl - 0.30, -13.4);
      float wStage = shore::surveyStage(tgtDir).value_or(0.f);
      double eyeAlt = std::max(double(floorAt(eyeDir.render())), double(wStage)) + 1.32;
      double tgtAlt = std::max(double(floorAt(tgtDir.render())), double(wStage)) + 0.36;
      Axis eyeD = eyeDir * (double(radius) + eyeAlt);
      Axis tgtD = tgtDir * (double(radius) + tgtAlt);
      V3 aim = unit((tgtD - eyeD).render());
      cameraFov = 0.94f;
      camera.place(eyeDir.render(), eyeAlt, aim,
                   std::asin(std::clamp(dot(aim, eyeDir.render()), -1.f, 1.f)));
      return "Riparian fauna hero";
    }
    if (shot == "riparian-mud-tracks") {
      // Low-angle raking-light proof shot along the bare glistening Brackwater
      // mudflat showcasing recessed, wet-darkened, water-glinting Human boot,
      // Survey Bike tire groove, Cliff Runner paw, Wader bird, Otter, and Crab tracks.
      auto stand = shore::Stand::estuary();
      auto findWl = [&](double z) -> double {
        for (double x = -18.0; x <= 12.0; x += 0.25) {
          Axis d = stand.chart.at(x, z);
          float wH = shore::surveyStage(d).value_or(0.f);
          if (floorAt(d.render()) - wH >= 0.0f)
            return x;
        }
        return 0.0;
      };
      double wl0 = findWl(-2.0);
      double wl1 = findWl(-6.2);
      Axis eyeDir = stand.chart.at(wl0 + 1.35, -1.25);
      Axis tgtDir = stand.chart.at(wl1 + 1.15, -5.65);
      double eyeAlt = double(floorAt(eyeDir.render())) + 1.55;
      double tgtAlt = double(floorAt(tgtDir.render())) - 0.20;
      Axis eyeD = eyeDir * (double(radius) + eyeAlt);
      Axis tgtD = tgtDir * (double(radius) + tgtAlt);
      V3 aim = unit((tgtD - eyeD).render());
      cameraFov = 0.94f;
      camera.place(eyeDir.render(), eyeAlt, aim,
                   std::asin(std::clamp(dot(aim, eyeDir.render()), -1.f, 1.f)));
      return "Riparian wet mud tracks";
    }
    if (shot == "micro-riparian") {
      // Crouched 0.28 m macro close-up along the wet Brackwater pebble & mud
      // shoreline showcasing 3D wet pebbles, shells, barnacles, wet sheen & macro bokeh.
      auto stand = shore::Stand::estuary();
      auto findWl = [&](double z) -> double {
        for (double x = -18.0; x <= 12.0; x += 0.25) {
          Axis d = stand.chart.at(x, z);
          float wH = shore::surveyStage(d).value_or(0.f);
          if (floorAt(d.render()) - wH >= 0.0f)
            return x;
        }
        return 0.0;
      };
      double wl0 = findWl(-2.2);
      double wl1 = findWl(-5.0);
      Axis eyeDir = stand.chart.at(wl0 + 0.55, -2.2);
      Axis tgtDir = stand.chart.at(wl1 + 0.40, -2.92);
      double eyeAlt = double(floorAt(eyeDir.render())) + 0.28;
      double tgtAlt = double(floorAt(tgtDir.render())) + 0.00;
      Axis eyeD = eyeDir * (double(radius) + eyeAlt);
      Axis tgtD = tgtDir * (double(radius) + tgtAlt);
      V3 aim = unit((tgtD - eyeD).render());
      camera.place(eyeDir.render(), eyeAlt, aim,
                   std::asin(std::clamp(dot(aim, eyeDir.render()), -1.f, 1.f)));
      return "Riparian pebble bank macro (0.28 m)";
    }
    if (shot == "micro-woodland") {
      // Crouched 0.30 m macro close-up on an unobstructed sunlit mossy woodland
      // floor patch facing the grand fluted ash & woodland forest (clear of both
      // floorBackdrop spruce boughs and vista FallenLeafPatch cards), with 0.76 m
      // close focus engaging dreamy shallow macro bokeh across the forest backdrop.
      auto glade = woodland_foliage::reviewChart();
      Axis eyeDir = glade.at(-11.4, 7.8);
      Axis tgtDir = glade.at(-11.95, 8.28);
      double eyeAlt = double(floorAt(eyeDir.render())) + 0.30;
      double tgtAlt = double(floorAt(tgtDir.render())) + 0.00;
      Axis eyeD = eyeDir * (double(radius) + eyeAlt);
      Axis tgtD = tgtDir * (double(radius) + tgtAlt);
      V3 aim = unit((tgtD - eyeD).render());
      camera.place(eyeDir.render(), eyeAlt, aim,
                   std::asin(std::clamp(dot(aim, eyeDir.render()), -1.f, 1.f)));
      return "Woodland floor macro (0.30 m)";
    }
    if (shot == "micro-jungle") {
      // Crouched 0.32 m macro close-up in the sun-dappled monsoon jungle floor
      // clearing (clear of braided roots and foreground moss mounds, 0.76 m close
      // focus for dreamy macro DoF bokeh across sunlit fungi, hollow log & deer).
      auto region = jungle::Chart::regional();
      auto patch = jungle::Chart::patch(region.at(480., 4640.), -1.55);
      Axis eyeDir = patch.at(-0.20, 2.35);
      Axis tgtDir = patch.at(-0.68, 2.95);
      double eyeAlt = double(floorAt(eyeDir.render())) + 0.32;
      double tgtAlt = double(floorAt(tgtDir.render())) + 0.00;
      Axis eyeD = eyeDir * (double(radius) + eyeAlt);
      Axis tgtD = tgtDir * (double(radius) + tgtAlt);
      V3 aim = unit((tgtD - eyeD).render());
      camera.place(eyeDir.render(), eyeAlt, aim,
                   std::asin(std::clamp(dot(aim, eyeDir.render()), -1.f, 1.f)));
      return "Jungle floor macro (0.32 m)";
    }
    if (auto name = flora::placeProof(camera, globe, shot))
      return name;
    if (auto *site = creatureSite(shot)) {
      prototypes.stage(*site, rider, time);
      if (rider.active()) rider.follow(camera, feel);
      else prototypes.follow(camera, feel);
      return site->name;
    }
    if (auto *site = runnerSite(shot)) {
      const char *name = rider.stage(*site, time);
      rider.follow(camera, feel);
      return name;
    }
    for (auto &site : sites) {
      if (shot != site.shot)
        continue;
      V3 d = patchDirection(site.eye.x, site.eye.z);
      auto aim = unit(projectedPoint(site.at) - projectedPoint(site.eye));
      double height = site.eye.y;
      if (std::max(std::abs(site.eye.x), std::abs(site.eye.z)) >= 16000.f)
        height +=
            globe.ground(d) - local.terrain().ground(site.eye.x, site.eye.z);
      camera.place(d, height, aim,
                   std::asin(std::clamp(dot(aim, d), -1.f, 1.f)));
      return site.name;
    }
    V3 dir, bearing;
    double above, pitch;
    // Offsets are measured on the regional tangent plane in metres.
    auto regionalView = [&](V3 center, float eastM, float northM, double yaw) {
      V3 east = unit(cross({0, 0, 1}, center)), north = cross(center, east);
      dir = unit(center + east * (eastM / radius) + north * (northM / radius));
      east = unit(cross({0, 0, 1}, dir));
      north = cross(dir, east);
      bearing = north * float(std::cos(yaw)) + east * float(std::sin(yaw));
    };
    if (shot == "planet-jungle" || shot == "audit-monsoon-2200m") {
      regionalView(jungleRegion(), 2350, 2020, -.15);
      above = shot == "audit-monsoon-2200m" ? 2200. : 260.;
      pitch = shot == "audit-monsoon-2200m" ? -.38 : -.085;
    } else if (shot == "jungle-fauna-hero") {
      // Sunlit mossy jungle clearing close-up showcasing all 4 rigged Jungle
      // fauna species (Dappled Forest Grazer, soaring & perched Canopy-Wing
      // Glider, Creek-Crest Amphibian, and tripod-crawling Iridescent Beetle).
      auto region = jungle::Chart::regional();
      auto patch = jungle::Chart::patch(region.at(480., 4640.), -1.55);
      Axis eyeDir = patch.at(0., 0.);
      Axis tgtDir = patch.at(0.0, 5.8);
      double eyeAlt = double(floorAt(eyeDir.render())) + 1.44;
      double tgtAlt = double(floorAt(tgtDir.render())) + 1.28;
      Axis eyeD = eyeDir * (double(radius) + eyeAlt);
      Axis tgtD = tgtDir * (double(radius) + tgtAlt);
      V3 aim = unit((tgtD - eyeD).render());
      camera.place(eyeDir.render(), eyeAlt, aim,
                   std::asin(std::clamp(dot(aim, eyeDir.render()), -1.f, 1.f)));
      return "Jungle fauna close-up hero";
    } else if (shot == "planet-migration") {
      camera.place(unit({.10f, .97f, .19f}), 185000., {0, 0, 1}, -1.36);
      return "Continental migration";
    } else if (shot == "planet-season-far") {
      camera.place(unit({.29f,.77f,.57f}),3000000.,{0,0,1},-pi/2);
      return "High orbit";
    } else if (shot == "micro-gossamer") {
      // Macro orb-weaver proof (~0.24 m) framing the sunlit woodland-floor hero
      // web with grazing cathedral backlight, optical dew beads & macro bokeh.
      regionalView({-.1968445f, .6864782f, .7000000f}, 0, 0, .78);
      const double refAlt = double(floorAt(dir)) + 0.30;
      const Axis refDir{dir.x, dir.y, dir.z};
      const Axis refEyeD = refDir * (double(radius) + refAlt);
      const V3 refFwd = unit(bearing * float(std::cos(-0.09)) +
                             dir * float(std::sin(-0.09)));

      auto groundFn = [this](Axis d) { return floorAt(d.render()); };
      const double tideClock = time;
      auto waterFn = [this, tideClock](Axis d) {
        if (auto stage = shore::surveyStage(d))
          return *stage;
        return float(PlanetWater::referenceLevel(d.render()) +
                     tideOffset(d, tideClock));
      };
      const auto mdSeason = globe.seasonGrid().sample(dir);
      const auto probe = micro_gossamer::MicroGossamerRenderer::makeEcologyProbe(
          globe.field(), groundFn, waterFn, mdSeason.climate.snowpackM,
          V3{0.f, 1.f, 0.f}, 0.40f, false);
      micro_gossamer::GossamerBubbleSim probeSim;
      probeSim.planetRadiusM = double(radius);
      const auto eyeCube = micro_detail::projectToCubeMetres(
          refDir.x, refDir.y, refDir.z, double(radius));
      probeSim.update(eyeCube, 0.30, 5.0, probe);

      micro_gossamer::OrbWebPlacement heroWeb{};
      if (micro_gossamer::selectHeroWebNear(
              probeSim.webs, {refEyeD.x, refEyeD.y, refEyeD.z},
              {refFwd.x, refFwd.y, refFwd.z}, heroWeb)) {
        // 85 mm-equivalent macro lens (~0.43 rad vertical FOV) at 0.205 m off the
        // hub, nearly face-on to the dorsal orb-weaver spider against deep emerald
        // moss, golden chanterelles & backlit ferns so < 0.85 m macro DoF locks
        // cleanly onto the spider & crystal optical dew beads!
        const auto framing = micro_gossamer::computeMacroWebFraming(
            heroWeb, {refEyeD.x, refEyeD.y, refEyeD.z}, 0.215f, 0.16f, 0.09f);
        Axis eyeD{framing.eyeWorldPos.x, framing.eyeWorldPos.y,
                  framing.eyeWorldPos.z};
        Axis tgtD{framing.targetWorldPos.x, framing.targetWorldPos.y,
                  framing.targetWorldPos.z};
        Axis eyeDir = normalized(eyeD);
        double eyeAlt = std::max(
            std::sqrt(inner(eyeD, eyeD)) - double(radius),
            double(floorAt(eyeDir.render())) + 0.08);
        eyeD = eyeDir * (double(radius) + eyeAlt);
        V3 aim = unit((tgtD - eyeD).render());
        camera.place(eyeDir.render(), eyeAlt, aim,
                     std::asin(std::clamp(dot(aim, eyeDir.render()), -1.f, 1.f)));
        cameraFov = 0.46f;
        return "Woodland orb-weaver macro (0.22 m)";
      }
      above = 0.30;
      pitch = -0.09;
    } else if (shot == "planet-season-woodland" ||
               shot == "planet-season-floor" ||
               shot == "woodland-canopy" ||
               shot == "woodland-floor" ||
               shot == "woodland-winter") {
      regionalView({-.1968445f, .6864782f, .7000000f}, 0, 0, .78);
      bool floor = (shot == "planet-season-floor" || shot == "woodland-floor");
      above = floor ? .30 : 21.;
      pitch = floor ? -.09 : -.17;
    } else if (shot == "woodland-fauna-hero") {
      // Sunlit Northern Woodland glade close-up showcasing all 4 Point-Skeleton
      // Stage 2 rigged fauna: Bark-Climber Omnivore ascending the hero fluted ash
      // trunk, pair of Crested Woodland Browsers striding/browsing in the glade,
      // Crested Forager Birds (hop/peck on mossy nurse log + unfolded-wing glide
      // through birch & pine shafts), and 6-leg tripod Woodland Spore Beetles.
      auto glade = woodland_foliage::reviewChart();
      Axis eyeDir = glade.at(1.05, 28.8);
      Axis tgtDir = glade.at(-1.60, 35.2);
      double eyeAlt = double(woodlandGround(eyeDir)) + 1.78;
      double tgtAlt = double(woodlandGround(tgtDir)) + 1.72;
      Axis eyeD = eyeDir * (double(radius) + eyeAlt);
      Axis tgtD = tgtDir * (double(radius) + tgtAlt);
      V3 aim = unit((tgtD - eyeD).render());
      camera.place(eyeDir.render(), eyeAlt, aim,
                   std::asin(std::clamp(dot(aim, eyeDir.render()), -1.f, 1.f)));
      return "Northern Woodland fauna hero";
    } else if (shot == "desert-sand-close" || shot == "desert-salt-close") {
      bool salt = shot == "desert-salt-close";
      // The halite camera stands 40 m out on the pan floor: Pass 5 ends the
      // crust where the dune toe rises, which is where it used to stand.
      regionalView(desertRegion(), salt ? 51.15f : -334.974f,
                   salt ? -1515.2f : -2269.90f, -1.05);
      Axis n = normalized(axis(dir));
      camera.place(dir, globe.field().elevation(n) + .30, bearing, -.46);
      return salt ? "Halite crust at 0.3 m" : "Glass sand at 0.3 m";
    } else if (shot == "desert-fauna-hero" || shot == "desert-sand-tracks" ||
               shot == "desert-oryx-close" || shot == "desert-lizard-close" ||
               shot == "desert-raptor-close" || shot == "desert-fox-close" ||
               shot == "desert-batchb-fauna-hero" || shot == "desert-burrower-close" ||
               shot == "desert-beetle-close" || shot == "desert-skimmer-close" ||
               shot == "desert-reptile-close") {
      // Sunlit desert erg-trough & mesa showcase for Point-Skeleton S2 desert
      // species (procedural + Batch B cooked Tripo rigs) and sand dune tracks.
      auto region = desert::Chart::regional();
      double ex = -834.8, ez = -2153.2, eH = 1.65;
      double tx = -841.0, tz = -2146.2, tH = 1.38;
      float fovRad = 0.86f;
      const char *label = "Desert fauna hero";
      if (shot == "desert-sand-tracks") {
        ex = -838.6; ez = -2151.6; eH = 1.25;
        tx = -839.2; tz = -2147.6; tH = -0.10;
        fovRad = 0.82f;
        label = "Desert sand dune tracks";
      } else if (shot == "desert-oryx-close") {
        // Dramatic sunlit 3/4 side profile showing swept ringed horns, bridle mask & leg stride
        ex = -836.2; ez = -2144.8; eH = 1.35;
        tx = -840.2; tz = -2145.6; tH = 1.25;
        fovRad = 0.66f;
        label = "Erg Sand-Strider (DesertOryx) close-up";
      } else if (shot == "desert-lizard-close") {
        ex = -840.2; ez = -2150.7; eH = 0.52;
        tx = -841.4; tz = -2149.2; tH = 0.16;
        fovRad = 0.62f;
        label = "Canyon Frilled Monitor (CanyonLizard) close-up";
      } else if (shot == "desert-raptor-close") {
        // Close dramatic 3/4 banking shot right beside the soaring red-tailed raptor!
        ex = -843.8; ez = -2137.4; eH = 4.55;
        tx = -846.7; tz = -2134.8; tH = 5.05;
        fovRad = 0.62f;
        label = "Thermal Desert Raptor (DesertRaptor) close-up";
      } else if (shot == "desert-fox-close") {
        // Sunlit 3/4 front-side close-up showing oversized cupped ears, bright eyes & black-tipped tail
        ex = -834.9; ez = -2149.1; eH = 0.58;
        tx = -836.6; tz = -2147.8; tH = 0.36;
        fovRad = 0.58f;
        label = "Dune Kit-Fox (DuneFox) close-up";
      } else if (shot == "desert-batchb-fauna-hero") {
        ex = -775.4; ez = -2153.2; eH = 1.35;
        tx = -780.4; tz = -2147.6; tH = 0.45;
        fovRad = 0.78f;
        label = "Desert Batch B fauna showcase";
      } else if (shot == "desert-burrower-close") {
        ex = -782.84; ez = -2149.37; eH = 0.44;
        tx = -782.40; tz = -2147.80; tH = 0.25;
        fovRad = 0.54f;
        label = "Armored Dune Burrower close-up";
      } else if (shot == "desert-beetle-close") {
        ex = -777.26; ez = -2149.87; eH = 0.095;
        tx = -777.20; tz = -2149.60; tH = 0.030;
        fovRad = 0.48f;
        label = "Carapace Sand Beetle close-up";
      } else if (shot == "desert-skimmer-close") {
        ex = -778.34; ez = -2148.50; eH = 0.72;
        tx = -778.00; tz = -2146.20; tH = 0.54;
        fovRad = 0.54f;
        label = "Dune Strider Skimmer close-up";
      } else if (shot == "desert-reptile-close") {
        ex = -780.80; ez = -2150.46; eH = 0.25;
        tx = -780.60; tz = -2149.40; tH = 0.10;
        fovRad = 0.50f;
        label = "Sun-Crested Desert Reptile close-up";
      }
      Axis eyeDir = region.at(ex, ez);
      Axis tgtDir = region.at(tx, tz);
      double eyeAlt = double(floorAt(eyeDir.render())) + eH;
      double tgtAlt = double(floorAt(tgtDir.render())) + tH;
      Axis eyeD = eyeDir * (double(radius) + eyeAlt);
      Axis tgtD = tgtDir * (double(radius) + tgtAlt);
      V3 aim = unit((tgtD - eyeD).render());
      cameraFov = fovRad;
      camera.place(eyeDir.render(), eyeAlt, aim,
                   std::asin(std::clamp(dot(aim, eyeDir.render()), -1.f, 1.f)));
      return label;
    } else if (shot == "desert-erg-mesa") {
      // Elevated dune-crest vantage: the stepped mesa massif fills the left
      // half, wind-rippled dunes sweep across the right, and a chalk-white
      // brine pool winds through the lower left between flora-dotted sand
      // banks. Raptors ride the thermal in the upper right.
      regionalView(desertRegion(), -4915.f, -20.f, -.12);
      above = 50.;
      pitch = -.14;
      cameraFov = .85f;
    } else if (shot == "desert-arch-shaft") {
      // On the playa floor of the cleft between the yardang arch and the mesa
      // wall, in the arch's shadow, looking east-south-east through the span
      // at a low sun. Surveyed from the erg-mesa camera along the ground, so
      // the eye stands on the open floor and clear of every rock top.
      regionalView(desertRegion(), -5018.f, 124.f, .07);
      camera.place(dir, double(floorAt(dir)) + 19.5, bearing, -.085);
      camera.arc(190., -86.);
      camera.look(1.72, 0.);
      camera.altitude = floorAt(camera.radial.render()) + 1.7;
      camera.pitch = .30;
      return destinations.back().name;
    } else if (shot == "desert-evaporite" || shot == "desert-evaporite-pan") {
      // Elevated erg-ridge vista looking obliquely down across layered sinuous
      // golden-amber barchan dunes with crisp side-lit dark-amber slip faces
      // and micro wind-ripples, a broad bright sunlit shattered white evaporite
      // pan with luminous turquoise brine pools in the lower-right foreground,
      // and distant flat-topped pale stratified sandstone mesas on the top ~20%.
      regionalView(desertRegion(), -4042.f, -2034.f, -2.06);
      above = 128.;
      pitch = -.38;
    } else if (shot == "desert-haboob-canyon") {
      // Elevated dune-ridge vantage down the haboob corridor: stepped blocky
      // sandstone mesa frames the left third under the boiling golden dust wall,
      // sweeping scalloped crescent dunes fill the center, craggy buttresses
      // and tucked spires anchor the right with the dryland flora bench below.
      auto c = desert::haboobCanyonChart();
      Axis cam = c.at(-82., 422.);
      dir = cam.render();
      bearing = c.ahead.render();
      above = 24.0;
      pitch = .028;
      cameraFov = .88f;
    } else if (shot == "planet-desert" || shot == "desert-flight") {
      regionalView(desertRegion(), -300, -2400, -1.05);
      above = shot == "desert-flight" ? 3000. : 220.;
      pitch = shot == "desert-flight" ? -.65 : -.06;
    } else if (shot == "humid-slope-1000m") {
      // This surveyed slope crosses 1000 m within one coarse humidity texel.
      V3 eye = patchDirection(-13184., -8944.);
      camera.place(eye, floorAt(eye) + 2., {1, 0, 0}, .07);
      return "Brackwater mist at the 1000 m contour";
    } else if (shot == "snow-30cm" || shot == "summit-1203m") {
      // Matched review cameras on the snowfield and across the summit ravine.
      V3 center = mountainRegion();
      V3 east = unit(cross({0, 0, 1}, center)), north = cross(center, east);
      bool snowfield = shot == "snow-30cm";
      V3 ridge = unit(center + (east * (snowfield ? -14700.f : -18200.f) +
                                north * (snowfield ? -1400.f : -700.f)) * (1.f / radius));
      if (snowfield) {
        camera.place(ridge, floorAt(ridge) + .30, east, -.29);
        return "Highland snowfield";
      }
      V3 eye = unit(ridge + north * (780.f / radius));
      camera.place(eye, std::max(floorAt(ridge) + 85.f, floorAt(eye) + 100.f), north * -1.f, -.09);
      return "Highland summit";
    } else if (shot == "highlands-fauna-hero") {
      // Sunlit moraine-scree hero close-up showcasing all 4 rigged Highlands
      // alpine fauna species (Crag-Horn Grazer, Scree-Burrow Scavenger,
      // sentinel Glacier-Frost Marmot, and banking Thermal-Ridge Soarer).
      auto region = highlands::Chart::regional();
      auto patch = highlands::Chart::patch(region.at(20400., 2400.), -.6);
      Axis eyeDir = patch.at(-18.5, -6.4);
      Axis tgtDir = patch.at(-25.4, -11.4);
      double eyeAlt = double(floorAt(eyeDir.render())) + 1.55;
      double tgtAlt = double(floorAt(tgtDir.render())) + 1.40;
      Axis eyeD = eyeDir * (double(radius) + eyeAlt);
      Axis tgtD = tgtDir * (double(radius) + tgtAlt);
      V3 aim = unit((tgtD - eyeD).render());
      camera.place(eyeDir.render(), eyeAlt, aim,
                   std::asin(std::clamp(dot(aim, eyeDir.render()), -1.f, 1.f)));
      return "Highlands alpine fauna hero";
    } else if (shot == "planet-mountains" || shot == "audit-highlands-2500m") {
      regionalView(mountainRegion(), 18620, 2220, 1.14);
      above = shot == "audit-highlands-2500m" ? 2500. : 1005.;
      pitch = shot == "audit-highlands-2500m" ? -.40 : -.04;
    } else if (shot == "planet-dust") {
      auto front = dustFront(time);
      dir = unit(front.center + front.wind * .011f);
      bearing = front.wind * -1.f + cross(front.center, front.wind) * .36f;
      above = 410.;
      pitch = -.09;
    } else if (shot == "prop-inspect" || shot == "prop-closeup" ||
               shot == "prop-canopy") {
      if (!props.empty()) {
        const auto &inst = props.all().back();
        V3 up = inst.dir;
        V3 sunD = sunDirection(time);
        V3 sunFlat = sunD - up * dot(sunD, up);
        V3 ref = std::abs(up.z) < 0.99f ? V3{0, 0, 1} : V3{1, 0, 0};
        V3 east = unit(cross(ref, up));
        V3 litDir = dot(sunFlat, sunFlat) > 1e-4f ? unit(sunFlat) : east;
        V3 side = cross(up, litDir);
        float r = std::max(0.5f, inst.asset->pkg.radius * inst.scale);
        float height = std::max(1.0f, (inst.asset->pkg.boundsHigh.y - inst.asset->pkg.boundsLow.y) * inst.scale);
        V3 fromProp;
        float dist, targetY, eyeY;
        const char *label = "Prop inspection";
        if (shot == "prop-closeup") {
          // Player-distance close-up at lower trunk / hollow / roots (~5 m away on sunlit front).
          V3 bx, by, bz;
          inst.basis(bx, by, bz);
          V3 frontDir = unit(bz - up * dot(bz, up));
          V3 frontSide = cross(up, frontDir);
          fromProp = unit(frontDir * 0.88f + frontSide * 0.38f);
          dist = std::clamp(height * 0.34f, 2.2f, 9.5f);
          targetY = std::clamp(height * 0.21f, 0.7f, 5.2f);
          eyeY = std::clamp(height * 0.16f, 1.3f, 3.6f);
          label = "Prop close-up";
        } else if (shot == "prop-canopy") {
          // Looking up beneath the upper canopy & backlit fronds from player height.
          fromProp = unit(litDir * -0.58f + side * 0.81f);
          dist = std::clamp(height * 0.62f, 3.5f, 16.5f);
          targetY = height * 0.68f;
          eyeY = std::clamp(height * 0.22f, 1.8f, 6.0f);
          label = "Prop canopy underside";
        } else {
          // 3/4 hero angle on the sunlit side of the prop.
          fromProp = unit(litDir * 0.78f + side * 0.62f);
          dist = std::max(2.25f * r, 1.9f);
          targetY = inst.asset->pkg.center.y * inst.scale;
          eyeY = targetY + 0.28f * r;
        }
        if (const char *distance = std::getenv("OUTCROP_CLUSTER_DISTANCE");
            offline && distance) {
          dist = r + std::max(.01f, std::stof(distance));
          targetY = inst.asset->pkg.center.y * inst.scale;
          eyeY = targetY + .12f * r;
        }
        dir = unit(up + fromProp * (dist / radius));
        double h = inst.altitude + double(eyeY);
        h = std::max(h, double(floorAt(dir)) + 0.35);
        Axis targetD = inst.anchorD() + axis(up) * double(targetY);
        Axis eyeD = axis(dir) * (double(radius) + h);
        V3 aim = unit((targetD - eyeD).render());
        camera.place(dir, h, aim, std::asin(std::clamp(dot(aim, dir), -1.f, 1.f)));
        return label;
      }
      regionalView(jungleRegion(), 2350, 2020, -.15);
      above = 260.;
      pitch = -.085;
    } else if (shot == "planet-storm") {
      // Seeded storms are scattered; visit the one under the highest sun.
      int storm = 0;
      if (world.weatherSeed)
        for (int i = 1; i < 4; ++i)
          if (dot(vortexCenter(i, time), sunDirection(time)) >
              dot(vortexCenter(storm, time), sunDirection(time)))
            storm = i;
      dir = stormDirection(time, storm);
      bearing = {-.6f, .75f, .38f};
      above = 400.;
      pitch = .09;
    } else {
      dir = unit(V3{.29f, .77f, .57f});
      camera.place(dir, 835000. * (radius / 600000.f), {0, 0, 1}, -pi / 2);
      return destinations.front().name;
    }
    const double baseFloor =
        (shot == "planet-storm" && world.weatherSeed)
            ? std::max(0., double(floorAt(dir)))
            : double(floorAt(dir));
    camera.place(dir, baseFloor + above, bearing, pitch);
    for (auto &site : destinations)
      if (shot == site.shot)
        return site.name;
    return destinations.front().name;
  }
  void reportSculptTime() {
    if (!water.profile)
      return;
    double ms[5]{};
    if (earth)
      for (int i = 0; i < 5; ++i)
        ms[i] = earth->milliseconds(i);
    std::printf("Voxel GPU ms: shadows %.4f, land %.4f, water surface %.4f; "
                "fluid step %.4f; %zu chunks\n",
                ms[0] + ms[1] + ms[2], ms[3], ms[4], water.stepMs(),
                voxels.chunks().size());
  }
  // A camera cut: the next frame starts a new history and meters its
  // exposure at once.
  void resetTemporal() { post.resetHistory(); }
  // Renders a still view until the temporal resolve and the exposure have
  // settled. Follow with draw() and read the frame.
  void warmup(int w, int h, double time, int frames = 10,
              const RenderFrame *cameraOverride = nullptr) {
    settling = true;
    for (int i = 0; i < frames; ++i) {
      draw(w, h, time, 60., cameraOverride);
      if (pendingOutpostAction && i == 2) {
        auto action = std::move(pendingOutpostAction);
        pendingOutpostAction = {};
        action();
        resetTemporal();
      }
    }
    settling = false;
  }
  // Scene time drives the exposure here, so a capture adapts the same way on
  // every run.
  void draw(int w, int h, double time) {
    draw(w, h, time, std::clamp(std::abs(time - drawnTime), 0., .25));
  }
  void draw(int w, int h, double time, double dt,
            const RenderFrame *cameraOverride = nullptr) {
    gpu_prof::GpuProfiler *prof =
        ((!settling || allowProfileWhileSettling) && gpuProfiler.enabled())
            ? &gpuProfiler
            : nullptr;
    if (photoMode.active && !cameraOverride)
      camera = photoMode.camera;
    weather.photoCloudBias = photoMode.cloudBias();
    struct FrameProfGuard {
      gpu_prof::GpuProfiler *p = nullptr;
      explicit FrameProfGuard(gpu_prof::GpuProfiler *profiler) noexcept
          : p(profiler) {
        if (p)
          p->beginFrame();
      }
      ~FrameProfGuard() noexcept {
        if (p)
          p->endFrame();
      }
      FrameProfGuard(const FrameProfGuard &) = delete;
      FrameProfGuard &operator=(const FrameProfGuard &) = delete;
    } gpuFrameGuard(prof);
    const bool canopyProfile = offline && std::getenv("OUTCROP_CANOPY_PROFILE");
    GLuint canopyTimers[8]{};
    if (canopyProfile) {
      glGenQueries(8, canopyTimers);
      glQueryCounter(canopyTimers[0], GL_TIMESTAMP);
    }
    if (offline && !settling && oceanProfile.frames)
      oceanProfile.begin();
    tidalField.advance(time);
    {
      gpu_prof::GpuProfiler::Scope s(prof, "terrain_prepare");
      tidalGpu.update(tidalField, time);
    }
    Axis observer = cameraOverride ? cameraOverride->eyeD
                                   : camera.radial * (radius + camera.altitude);
    Axis obsRadial = cameraOverride ? normalized(cameraOverride->eyeD) : camera.radial;
    double obsAlt = cameraOverride ? (std::sqrt(inner(cameraOverride->eyeD, cameraOverride->eyeD)) - radius)
                                   : camera.altitude;
    bool underwater = obsAlt < -.4 && obsAlt > -120.;
    if (underwater) hydrateCanyon(obsRadial);
    double localBed = underwater ? globe.field().elevation(obsRadial) : 0.;
    bool reefVisit = underwater && obsAlt > -26. && reef::resident(obsAlt, localBed, false);
    auto radial = obsRadial.render();
    float shelf = field::canyonShelf({radial.x, radial.y, radial.z});
    bool polarLip = underwater && shelf > .0f && localBed < -6.;
    bool twilightVisit = underwater && localBed >= -120. && (localBed < -25. || polarLip);
    if ((!offline || reefVisit || twilightVisit) && !marineLife.demonstrate) {
      if (marineLife.mode == marine::Activity::Habitat && marineLife.beyond(observer, 40.))
        marineLife.reset();
      if (marineLife.mode == marine::Activity::Inactive && camera.altitude < -.4) {
        if (localBed < 0. && localBed >= -120. && camera.altitude > localBed &&
            (twilightVisit || camera.altitude - localBed < 18.)) {
          // Shoals shelter among the stipes; off the shelf they cruise in
          // deeper open water, beyond the near overhang and its colonies.
          double schoolRange=polarLip?29.:twilightVisit?15.:reefVisit?9.5:8.;
          Axis centreOffset=camera.heading*schoolRange;
          if(polarLip) centreOffset=centreOffset-camera.starboard()*15.;
          else if(reefVisit && !twilightVisit) centreOffset=centreOffset-camera.starboard()*2.1;
          Axis center=normalized(camera.radial+centreOffset*(1./radius));
          double bed=globe.field().elevation(center);
          if(twilightVisit && bed<-1.6 && bed>=-120.) {
            double swim=std::clamp(camera.altitude+std::tan(camera.pitch)*(polarLip?schoolRange:12.),bed+1.,-.6);
            marineLife.start(marine::Activity::Habitat,center,camera.heading,time,
                [this](Axis p){return globe.field().elevation(p);},false,offline,swim);
            Axis raySite=normalized(center+(camera.heading*5.+camera.starboard()*(polarLip?-4.:6.))*(1./radius));
            double floor=globe.field().elevation(raySite);
            if(floor<-2.)
              marineLife.stage(raySite*(radius+std::clamp(swim+(polarLip?-2.:6.),floor+.8,-.7)));
          } else {
            marineLife.start(marine::Activity::Habitat,center,camera.heading,time,
                [this](Axis p){return globe.field().elevation(p);},false,offline);
          }
          // At the surveyed arch the ribbon swimmer glides in the bright
          // water a few metres in front of the opening.
          Axis up = normalized(axis(reefChannel.radial));
          if (reefVisit && !twilightVisit && marine::magnitude(camera.radial - up) * radius < 60.) {
            Axis side = normalized(wedge(axis(reefChannel.bearing), up)),
                 ahead = wedge(up, side);
            Axis n = normalized(up + (side * 1.9 + ahead * 12.8) * (1. / radius));
            double floor = globe.field().elevation(n);
            marineLife.stage(n * (radius + std::min(floor + 3.6, -1.6)));
          }
        }
      }
    }
    if (marineLife.mode != marine::Activity::Inactive) {
      marineLife.advance(
          time, camera.radial * (radius + camera.altitude),
          [&](Axis p, double t) { return sampleWaterAtDepth(p, t); },
          [&](Axis p, float size, float speed, Axis momentum) {
            water.addImpulse(normalized(p).render(), size, speed, momentum);
          });
      if (marineLife.vessel() && marineLife.demonstrate)
        marineLife.installCamera(camera);
    }
    prototypes.advance(time, voxels.revision(), offline ? std::nullopt : std::optional<double>(dt));
    if (!cameraOverride && prototypes.active()) prototypes.follow(camera, feel);
    if (!cameraOverride && rider.active() && !brushStudy)
      rider.follow(camera, feel);
    // Phase 1: describe the frame. eyeD carries the eye in double precision
    // for renderers and the temporal resolve; all positions are relative to
    // the eye from here on.
    RenderFrame frame;
    frame.eyeD = camera.radial * (radius + camera.altitude);
    frame.eye = frame.eyeD.render();
    if (photoMode.active)
      photoMode.applyToFrame(frame);
    else
      cameraBasis(frame);
    double altitude = camera.altitude;
    double eyeClearance = clearance();
    double reach = std::max(0., std::min(eyeClearance, std::abs(altitude)));
    frame.nearZ = std::clamp(float(reach * .002), reach < 15. ? .06f : .20f, 500.f);
    // The chase camera rides a metre or two from the animal at any height.
    if (rider.active() && !brushStudy)
      frame.nearZ = rider.nearPlane();
    // The projection has no far plane. This is the reach of the scene.
    if (cameraOverride) {
      frame.eyeD = cameraOverride->eyeD;
      frame.eye = frame.eyeD.render();
      frame.forward = cameraOverride->forward;
      frame.right = cameraOverride->right;
      frame.up = cameraOverride->up;
      frame.fov = cameraOverride->fov;
      frame.nearZ = cameraOverride->nearZ;
      frame.headlamp = cameraOverride->headlamp;
      altitude = std::sqrt(inner(frame.eyeD, frame.eyeD)) - radius;
      eyeClearance = altitude - floorAt(normalized(frame.eyeD).render());
      reach = std::max(0., std::min(eyeClearance, std::abs(altitude)));
    }
    lastFrameNearZ = frame.nearZ;
    lastViewEyeD = frame.eyeD;
    lastViewForward = frame.forward;
    lastViewRight = frame.right;
    lastViewUp = frame.up;
    lastViewAltitude = altitude;
    hasLastView = true;
    frame.aspect = float(w) / h;
    frame.farZ = float(altitude) + radius * 2.2f;
    frame.time = time;
    frame.sun = (photoMode.active && photoMode.sunOverrideActive)
                    ? photoMode.sunDirection()
                    : sunDirection(time);
    tides::skyLighting(frame, tidalField);
    if(!settling && !placed && time-drawnTime>4. &&
       std::floor(time/ClimateFloraGrid::stepSeconds)!=std::floor(drawnTime/ClimateFloraGrid::stepSeconds)) wildlife.flush();
    globe.updateSeasons(time);
    globe.bindSeasons();
    double elapsed = settling ? 0. : std::clamp(time-drawnTime,0.,std::min(.25,dt));
    Axis observerVel{};
    if(elapsed>.0001 && !placed && skeleton::magnitude(frame.eyeD-drawnEye)<100.)
      observerVel=(frame.eyeD-drawnEye)*(1./elapsed);
    wildlife.update(frame.eyeD,axis(frame.forward),observerVel,elapsed,faunaSurfaces(time));
    skeletons.prepare(wildlife,frame.eyeD,skeletonDebug);

    // No flight covers eight times its clearance in a frame; a camera placed
    // directly did.
    Axis moved = frame.eyeD - drawnEye;
    double limit = 8. * (std::min(reach, drawnReach) + 95.);
    if (inner(moved, moved) > limit * limit) {
      resetTemporal();
      placed = true;
    }
    const auto [rw, rh] = graphics::renderDimensions(w, h, graphicsSettings.renderScale);
    post.beginFrame(frame, rw, rh);

    // Shadows, sky light and terrain tiles for this frame. A capture or a
    // settling still bakes every visible tile at once instead of streaming.
    if (weather.extremeWeatherConfig().active()) {
      weather.advanceExtremeWeather(
          time, frame.eyeD, frame.forward, frame.right,
          [this](V3 dir) { return double(floorAt(dir)); });
    }
    auto sky = buildSkyProbe(frame, time, eyeClearance);
    RenderFrame baking = frame;
    baking.historyReset = frame.historyReset || offline || settling;
    {
      gpu_prof::GpuProfiler::Scope s(prof, "terrain_prepare");
      ibl.update(sky);
      shadows.underwaterSun(twilightVisit && altitude<-.4);
      float band=geology::ease(25.f,34.f,float(-localBed));
      float lip=shelf*geology::ease(6.f,10.f,float(-localBed));
      ocean.twilightWater(underwater?std::max(band,lip)*(1.f-geology::ease(110.f,120.f,float(-localBed))):0.f);
      if (humanShadowFocus) {
        V3 focus = (*humanShadowFocus - frame.eyeD).render();
        shadows.fit(frame, eyeClearance, &focus, 6.f);
      } else
        shadows.fit(frame, eyeClearance);
      if (rider.active()) {
        // The first cascade closes round the animal, for a shadow as sharp as
        // it is.
        V3 focus = rider.prepare(frame);
        if (!brushStudy)
          shadows.fit(frame, eyeClearance, &focus, RunnerView::shadowReach);
      }
      globe.prepare(baking, &shadows, true);
    }
    // A placed camera finds the current already run in round the rocks.
    if (rider.active()) {
      const auto &rs = rider.runner.state;
      if (rs.contact == cliff_flight::Contact::Water || rs.skimSpray > .08f) {
        V3 dir = rider.runner.anchor.direction(rs.pos.x, rs.pos.z).render();
        float push = rs.contact == cliff_flight::Contact::Water
                         ? std::clamp(.8f + .18f * rs.groundSpeed, .8f, 3.0f)
                         : std::clamp(rs.skimSpray * 1.6f, .35f, 2.0f);
        water.addImpulse(dir, rs.contact == cliff_flight::Contact::Water ? 1.5f : 1.1f, push);
      }
    }
    auto bodies = foliageBodies(frame, eyeClearance, placed);
    const bool cameraCut = placed;
    const float maxTideM = float(tidalField.system().maxAbsLevelM);
    const float seaCeilingM = std::max(30.f, maxTideM + 22.f);
    bool anyLowVoxelEdit = false;
    for (const auto &e : voxels.edits()) {
      double hA = std::sqrt(inner(e.a, e.a)) - radius;
      double hB = std::sqrt(inner(e.b, e.b)) - radius;
      if (std::min(hA, hB) - e.reach() < double(seaCeilingM)) {
        Axis mid = (e.a + e.b) * .5 - frame.eyeD;
        if (inner(mid, mid) < 35000. * 35000.) {
          anyLowVoxelEdit = true;
          break;
        }
      }
    }
    const bool oceanMayDraw =
        anyLowVoxelEdit ||
        globe.hasCoastVisible(frame, float(altitude), seaCeilingM);
    const V3 eyeUpDir = normalized(frame.eyeD).render();
    const bool nearCoastalShelf =
        water.enabled && altitude < 660. &&
        globe.field().connectedCoast(eyeUpDir) &&
        globe.seabedAt(eyeUpDir) < 35.f;
    bool oceanEvolved = false;
    oceanProfile.mark(1);
    {
      gpu_prof::GpuProfiler::Scope s(prof, "ocean_fft");
      if (std::abs(altitude) < 300000. && (oceanMayDraw || nearCoastalShelf)) {
        ocean.evolve(time, &seaState);
        oceanEvolved = true;
      }
    }
    oceanProfile.mark(2);
    {
      gpu_prof::GpuProfiler::Scope s(prof, "water_sim");
      water.step(frame, globe, sky.wetness, placed, &tidalField);
    }
    placed = false;
    if (propTerrainRevision != voxels.revision()) {
      contactPatches.clear();
      props.updateGround(voxels);
      propTerrainRevision = voxels.revision();
    }
    if (!voxels.edits().empty() && !earth)
      earth = std::make_unique<VoxelRenderer>();
    const auto caveSample = caves.sample(voxels, frame.eyeD);
    const auto caveGpu = caves.gpuUniforms(
        voxels, frame.eyeD, time, tideOffset(normalized(frame.eyeD), time));
    if (caveGpu.kind > 0 && !caveRenderer)
      caveRenderer = std::make_unique<caves::CaveRenderer>();
    int count = 0;
    flora::Biosphere::CasterPasses casterPasses{};
    bool planned = false;
    auto planCasters = [&] {
      planned = true;
      bool cut = cameraCut || frame.historyReset;
      CasterRevisions casters{
          editStamp.update({voxels.revision(), props.all().size(), uint64_t(bool(fixture)),
                            globe.field().outpostChanges().revision, biosphere.editRevision()}, cut),
          streamStamp.update({cliffs.obstacleRevision(), reefProps.obstacleRevision(),
                              biosphere.treeStreamRevision(), uint64_t(biosphere.drawing()),
                              jungleProps.obstacleRevision(), highlandsProps.obstacleRevision(),
                              desertProps.obstacleRevision(), woodlandProps.obstacleRevision(),
                              woodlandFoliage.obstacleRevision(), shoreProps.obstacleRevision(),
                              riparianFoliage.obstacleRevision(), marineSpecimens.obstacleRevision()}, cut)};
      weatherStreamStamp.update({reefProps.obstacleRevision(),
                                 biosphere.editRevision(), uint64_t(biosphere.drawing()),
                                 jungleProps.obstacleRevision(), highlandsProps.obstacleRevision(),
                                 desertProps.obstacleRevision(), woodlandProps.obstacleRevision(),
                                 woodlandFoliage.obstacleRevision(), shoreProps.obstacleRevision(),
                                 riparianFoliage.obstacleRevision(), marineSpecimens.obstacleRevision()}, cut);
      unsigned layers = shadows.schedule(frame, casters, cut);
      casterPasses = {CascadeCache::foliageLayers(layers),
                      weathering.obstacleLayers(frame.eyeD, weatherObstacleGeneration())};
      return casterPasses;
    };
    {
      gpu_prof::GpuProfiler::Scope s(prof, "cull_and_prepare");
      CpuMarks cpuMarks;
      count = earth ? earth->prepare(voxels, frame) : 0;
      globe.sculptFootprint(voxels);
      cpuMarks.mark("terrain_volumes");
      const int camVoxelCount = earth ? earth->cameraEditCount() : 0;
      const auto allBounds = earth ? earth->volumeBounds()
                                   : std::array<float, 4>{0.f, 0.f, 0.f, 0.f};
      const auto camBounds = earth ? earth->cameraVolumeBounds()
                                   : std::array<float, 4>{0.f, 0.f, 0.f, 0.f};
      if (onThermal) onThermal(frame);
      else if (orbitalStrike) {
        const bool active = orbitalStrike->active();
        const int n = active ? orbitalStrike->bindThermal(frame.eyeD) : 0;
        local.thermalScars(n);
        globe.thermalScars(n);
        if (earth) earth->thermalScars(n);
        shadows.farHandoff(active);
        if (!active) orbitalStrike.reset();
      }
      if (count != activeVolumes || camVoxelCount != activeCameraVolumes ||
          (count > 0 && allBounds != activeVolumeBounds) ||
          (camVoxelCount > 0 && camBounds != activeCameraVolumeBounds)) {
        globe.sculptVolumes(camVoxelCount, count, camBounds, allBounds);
        local.sculptVolumes(camVoxelCount, count, camBounds, allBounds);
        cliffs.sculptVolumes(count, allBounds);
        biosphere.sculptVolumes(count, camVoxelCount, allBounds, camBounds);
        activeVolumes = count;
        activeCameraVolumes = camVoxelCount;
        activeVolumeBounds = allBounds;
        activeCameraVolumeBounds = camBounds;
      }
      double brushDt = offline ? std::max(0., time - drawnTime) : dt;
      hizPyramid.begin(frame, rw, rh, cameraCut);
      Axis faunaObsD = frame.eyeD;
      V3 faunaObsVel = observerVel.render();
      if (creature()) {
        auto rPose = rider.runner.pose();
        faunaObsD = rPose.origin;
        faunaObsVel = rPose.turn(rider.runner.state.velocity);
      }
      jungleProps.prepare(frame, eyeClearance, globe.field(), voxels, props,
                          offline || settling, &faunaObsD, &faunaObsVel);
      cpuMarks.mark("jungle");
      jungleProps.brushFauna(bodies, frame.eyeD, time);
      highlandsProps.prepare(frame, eyeClearance, globe.field(), voxels, props,
                             offline || settling, &faunaObsD, &faunaObsVel);
      cpuMarks.mark("highlands");
      const float desertHaboob = std::clamp(
          std::max(localDustStrength(dustFront(time), normalized(frame.eyeD).render(), 0.f),
                   (weather.extremeWeatherConfig().active() &&
                    weather.extremeWeatherConfig().kind == extreme_weather::Kind::Sandstorm)
                       ? weather.extremeWeatherConfig().intensity
                       : 0.f),
          0.f, 1.f);
      desertProps.prepare(frame, eyeClearance, globe.field(), voxels, props,
                          offline || settling, &faunaObsD, &faunaObsVel,
                          desertHaboob, &shoreTracks);
      cpuMarks.mark("desert");
      {
        auto wlSeason = globe.seasonGrid().sample(unit(frame.eye));
        Axis faunaObsD = frame.eyeD;
        V3 faunaObsVel = observerVel.render();
        if (creature()) {
          auto rPose = rider.runner.pose();
          faunaObsD = rPose.origin;
          faunaObsVel = rPose.turn(rider.runner.state.velocity);
        }
        woodlandProps.prepare(frame, eyeClearance, globe.field(), woodlandGround,
                              wlSeason, voxels, props, jungleProps.clearings() != nullptr,
                              &faunaObsD, &faunaObsVel);
        cpuMarks.mark("woodland_props");
        woodlandFoliage.prepare(frame, globe.field(), woodlandGround, wlSeason);
        cpuMarks.mark("woodland_foliage");
        jungleFoliage.prepare(frame, eyeClearance, globe.field(), woodlandGround, globe.tideGate());
        cpuMarks.mark("jungle_foliage");
        auto cb = woodlandProps.clearBand();
        if (cb.radiusM > 0.f) {
          Axis cPos = cb.center * (double(radius) + double(woodlandGround(cb.center)));
          biosphere.woodlandClearCenter = (cPos - frame.eyeD).render();
          biosphere.woodlandClearRadius = cb.radiusM;
        } else {
          biosphere.woodlandClearCenter = {};
          biosphere.woodlandClearRadius = 0.f;
        }
      }
      if (wildlifeS3.populated()) {
        if (!settling && elapsed > 0.0001) {
          Axis eyeN = normalized(frame.eyeD);
          auto prov = globe.province(eyeN.render());
          wildlife_s3::BiomeSample bSample{};
          bSample.elevationM = floorAt(eyeN.render());
          bSample.waterLevelM = sampleWater(eyeN * radius, time).height;
          bSample.wetness = prov.wet;
          bSample.aridity = prov.dry;
          bSample.canopyCover = prov.wet * (1.f - prov.dry);
          V3 wv = surfaceWind(eyeN.render(), time);
          bSample.windSpeedMps = std::sqrt(dot(wv, wv));
          bSample.seasonPhase = float(std::fmod(std::max(0.0, time) / yearSeconds, 1.0));
          wildlifeS3.step(elapsed, frame.eyeD, observerVel, faunaSurfaces(time),
                          bSample);
        }
        wildlifeS3Layer.prepare(wildlifeS3, frame, props);
        cpuMarks.mark("wildlife");
      }
      reefProps.prepare(frame, globe.field(), voxels, props, marineLife, offline || settling);
      cpuMarks.mark("reef");
      {
        shore::Ground shoreGround = [this](Axis d) { return floorAt(d.render()); };
        const double tideClock = time;
        shore::Ground shoreWater = [this, tideClock](Axis d) {
          if (auto stage = shore::surveyStage(d))
            return *stage;
          return float(PlanetWater::referenceLevel(d.render()) + tideOffset(d, tideClock));
        };
        Axis shoreObsD = frame.eyeD;
        V3 shoreObsVel = observerVel.render();
        if (vehicleBrush) {
          auto vb = vehicleBrush();
          if (vb.radius > 0.f) {
            shoreObsD = vb.position;
            shoreObsVel = vb.velocity;
            Axis d = normalized(vb.position);
            float gH = shoreGround(d);
            float wH = shoreWater(d);
            if (vb.type == flora::BodyType::Bike)
              shoreTracks.recordBikeWheel(vb.position, vb.velocity, gH, wH);
            else
              shoreTracks.recordHumanStep(vb.position, vb.velocity, gH, wH);
          }
        } else if (rider.active()) {
          auto rPose = rider.runner.pose();
          const auto &rs = rider.runner.state;
          shoreObsD = rPose.origin;
          shoreObsVel = rPose.turn(rs.velocity);
          V3 fwdW = rPose.turn(rs.frame.forward);
          for (int li = 0; li < 4; ++li) {
            if (rs.limbs[li].planted) {
              Axis pawD = rPose.point(rs.limbs[li].worldGrip, rs.pos);
              Axis d = normalized(pawD);
              shoreTracks.recordRunnerPaw(li, pawD, fwdW, shoreGround(d),
                                          shoreWater(d));
            }
          }
        } else if (eyeClearance >= 0. && eyeClearance < 3.0) {
          Axis feetD = frame.eyeD - normalized(frame.eyeD) * eyeClearance;
          Axis d = normalized(feetD);
          shoreTracks.recordHumanStep(feetD, observerVel.render(),
                                      shoreGround(d), shoreWater(d));
        }
        shoreProps.prepare(frame, eyeClearance, globe.field(), props, shoreGround,
                           shoreWater, offline || settling, &shoreObsD,
                           &shoreObsVel, &shoreTracks);
        cpuMarks.mark("shore");
        if (!settling && elapsed > 0.0001) {
          shoreTracks.step(elapsed, time, [this](Axis d, double t) -> float {
            if (auto stage = shore::surveyStage(d))
              return *stage;
            return float(sampleWater(d * radius, t).height);
          }, desertHaboob);
        }
        int activeTracks = shoreTracks.uploadAndBind(frame.eyeD);
        local.shoreTracks(activeTracks);
        globe.shoreTracks(activeTracks);
        // Both counters only grow, so their sum changes with either.
        riparianFoliage.prepare(frame, eyeClearance, globe.field(), shoreGround,
                                shoreWater,
                                voxels.revision() +
                                    globe.field().outpostChanges().revision);
        cpuMarks.mark("riparian");
        {
          auto mdSeason = globe.seasonGrid().sample(unit(frame.eye));
          microDetail.setCrustChart({globe.ergDivide(),
                                     {globe.ergAlong(0), globe.ergAlong(1)},
                                     {globe.ergAcross(0), globe.ergAcross(1)}});
          // Millimetre things stand on the drawn triangle, not on the field.
          // The survey and dug ground are not the globe's mesh: there the
          // field is the drawn ground.
          micro_detail::DrawnGroundFn drawnGround = [this](Axis d, micro_detail::DrawnGround &g) {
            V3 p;
            if (localCoordinates(d, 0, p))
              return false;
            if (voxels.hasColumn(d) &&
                voxels.sampleColumn(d, hasLastView ? lastViewAltitude : camera.altitude).edited)
              return false;
            Surface::DrawnGround drawn;
            if (!globe.drawnGround(d, drawn))
              return false;
            g = {drawn.height, drawn.normal, drawn.mesh};
            return true;
          };
          // Both counters only grow, so their sum changes with either.
          microDetail.prepare(frame, eyeClearance, globe.field(), shoreGround, drawnGround,
                              shoreWater, mdSeason,
                              voxels.revision() +
                                  globe.field().outpostChanges().revision);
          const float mcDt = settling ? 0.f : float(std::clamp(elapsed, 0.0, 0.05));
          const float mcWind =
              (.36f + 2.3f * sky.wetness + 1.7f * sky.dustIntensity) * windScale *
              world.seed.windScale;
          // Ants and beetles are no taller than the gap either.
          shore::Ground drawnFloor = [&drawnGround, &shoreGround](Axis d) {
            micro_detail::DrawnGround g;
            return drawnGround(d, g) ? g.height : shoreGround(d);
          };
          microCritters.prepare(frame, eyeClearance, mcDt, globe.field(),
                                drawnFloor, shoreWater, mdSeason, sky.wetness,
                                mcWind, weather.extremeWeatherConfig().active());
          microGossamer.prepare(frame, eyeClearance, globe.field(),
                                shoreGround, shoreWater, mdSeason,
                                mcWind, weather.extremeWeatherConfig().active());
          const float mwfRain = std::clamp(
              std::max(sky.wetness,
                       extreme_weather::rainBoost(weather.extremeWeatherConfig())) *
                  (1.f - geology::ease(.15f, .75f, caveSample.enclosure)),
              0.f, 1.f);
          const auto mwfSound = water.sound();
          const float mwfSpray = std::clamp(
              0.5f * (mwfSound.rush[0] + mwfSound.rush[1] +
                      mwfSound.riffles[0] + mwfSound.riffles[1]),
              0.f, 1.f);
          // Dew hangs only from leaf ends that are drawn: the undergrowth
          // instances near the eye and the upright micro props.
          auto gatherDew = [&](std::vector<micro_water_fx::DewAnchorInstance> &out) {
            using foliage_tips::Sway;
            constexpr double kDewGatherM = micro_water_fx::kDewFadeEndM + 3.4;
            auto vec = [](V3 v) { return micro_water_fx::Vec3f{v.x, v.y, v.z}; };
            auto add = [&](Sway sway, uint32_t family, int kind, Axis foot, V3 r, V3 u, V3 b,
                           float scale, float phase, float reach,
                           const std::vector<foliage_tips::Tip> &tips) {
              const V3 rel = (foot - frame.eyeD).render();
              const float d2 = dot(rel, rel);
              if (d2 > float(kDewGatherM * kDewGatherM) || (reach > 0.f && d2 > reach * reach))
                return;
              micro_water_fx::DewAnchorInstance a{};
              a.foot = {foot.x, foot.y, foot.z};
              a.right = vec(r);
              a.up = vec(u);
              a.back = vec(b);
              a.scale = scale;
              a.phase = phase;
              a.sway = sway;
              a.kindTag = family * 64u + uint32_t(kind);
              a.tips = &tips;
              if (sway == Sway::MicroDetail) {
                a.beadScale = 0.62f;
                a.maxBeadsPerRow = 1;
              }
              out.push_back(a);
            };
            woodlandFoliage.forEachDewAnchor([&](int k, Axis foot, V3 r, V3 u, V3 b, float sc,
                                                 float ph, float reach, const auto &tips) {
              add(Sway::Woodland, 1u, k, foot, r, u, b, sc, ph, reach, tips);
            });
            jungleFoliage.forEachDewAnchor([&](int k, Axis foot, V3 r, V3 u, V3 b, float sc,
                                               float ph, float reach, const auto &tips) {
              add(Sway::Jungle, 2u, k, foot, r, u, b, sc, ph, reach, tips);
            });
            riparianFoliage.forEachDewAnchor([&](int k, Axis foot, V3 r, V3 u, V3 b, float sc,
                                                 float ph, float reach, const auto &tips) {
              add(Sway::Riparian, 3u, k, foot, r, u, b, sc, ph, reach, tips);
            });
            microDetail.forEachDewAnchor([&](int k, Axis foot, V3 r, V3 u, V3 f, float sc,
                                             float ph, const auto &tips) {
              add(Sway::MicroDetail, 4u, k, foot, r, u, f, sc, ph, 0.f, tips);
            });
          };
          microWaterFx.prepare(frame, eyeClearance, globe.field(), shoreGround,
                               shoreWater, mdSeason, mwfRain, mwfSpray, mcWind,
                               weather.extremeWeatherConfig().active(), gatherDew);
          lastMicroWetness = sky.wetness;
          if (cameraCut && !microDisturbanceDemo)
            microDisturbance.clear();
          if (!settling && !microDisturbanceDemo && microDisturbance.enabled &&
              eyeClearance <= micro_disturbance::kMaxEyeClearanceM) {
            if (rider.active()) {
              auto rPose = rider.runner.pose();
              microDisturbance.trackRunnerPaws(
                  rider.runner.state,
                  [&](V3 p) { return rPose.point(p, rider.runner.state.pos); },
                  [&](V3 v) { return rPose.turn(v); }, globe.field(),
                  shoreGround, shoreWater, mdSeason.climate.snowpackM,
                  sky.wetness, frame.sun);
            }
            for (const auto &a : wildlife.active()) {
              auto hab = traits(a.species).habitat;
              if (hab == Habitat::Land || hab == Habitat::Litter)
                microDisturbance.trackFaunaStep(
                    (uint64_t(a.cohort) << 32) | a.index, a.base,
                    a.velocity.render(), a.scale, frame.eyeD, mcDt,
                    globe.field(), shoreGround, shoreWater,
                    mdSeason.climate.snowpackM, sky.wetness, frame.sun);
            }
          }
          microDisturbance.prepare(frame, eyeClearance, mcDt, globe.field(),
                                   shoreGround, shoreWater, mdSeason,
                                   sky.wetness, surfaceWind(unit(frame.eye), time),
                                   microDisturbanceDemo);
        }
        cpuMarks.mark("micro_world");
        auto cb = shoreProps.clearBand();
        if (cb.radiusM > 0.f) {
          Axis cPos = cb.center * (double(radius) + double(shoreGround(cb.center)));
          biosphere.riparianClearCenter = (cPos - frame.eyeD).render();
          biosphere.riparianClearRadius = cb.radiusM;
        } else {
          biosphere.riparianClearCenter = {};
          biosphere.riparianClearRadius = 0.f;
        }
      }
      marineSpecimens.prepare(frame, globe.field(), voxels, props, cliffs, offline || settling);
      cpuMarks.mark("marine");
      V3 fixtureClearCenter{};
      float fixtureClearRadius = 0.f;
      if (fixture && fixture->isValley()) {
        Axis d = fixture->site(0.f, 2.5f);
        fixtureClearCenter =
            (d * (radius + globe.field().elevation(d)) - frame.eyeD).render();
        fixtureClearRadius = 32.f;
      }
      cliffs.prepare(baking, shadows.casterBindings(), true, &hizPyramid);
      cpuMarks.mark("cliffs");
      biosphere.prepare(frame, shadows.casterBindings(), sky, globe, bodies,
                        settling ? 0. : brushDt, cameraCut, &water.bindings(),
                        planCasters, shoreProps.clearings() ? shoreProps.clearings() : jungleProps.clearings(),
                        &hizPyramid, rh, fixtureClearCenter, fixtureClearRadius);
      cpuMarks.mark("biosphere");
      if (!planned) // Every frame must schedule the maps, even without foliage.
        planCasters();
    }
    PropEnvironment propEnv{};
    if (biosphere.drawing() || biosphere.wakeActive()) {
      const auto &w = biosphere.windUniforms();
      propEnv.frontWave = w[0];
      propEnv.crossWave = w[1];
      propEnv.windClock = w[2];
      propEnv.hasWake = biosphere.wakeActive();
      propEnv.wakeTex = biosphere.wakeTexture();
      propEnv.wakeEast = biosphere.wakeEast();
      propEnv.wakeNorth = biosphere.wakeNorth();
      propEnv.wakeEye = biosphere.wakeEye();
      propEnv.brushPhase = biosphere.brushPhase();
    }
    float propWind = (.36f + 2.3f * sky.wetness + 1.7f * sky.dustIntensity) * windScale * world.seed.windScale;
    // Optional paired timestamps isolate the CSM pass from the overhead
    // weather raster, which also submits foliage.
    static const bool profileShadows = std::getenv("OUTCROP_SHADOW_PROFILE") != nullptr;
    GLuint shadowTimes[8]{};
    unsigned shadowStamps = 0, shadowLayers = 0;
    auto shadowStamp = [&] {
      if (profileShadows)
        glQueryCounter(shadowTimes[shadowStamps++], GL_TIMESTAMP);
    };
    if (profileShadows)
      glGenQueries(8, shadowTimes);
    globe.bindSeasons(); // Sun and overhead foliage sample the season arrays after Hi-Z culling.
    shadowStamp();
    {
      gpu_prof::GpuProfiler::Scope s(prof, "shadow_maps");
      shadows.render([&](int cascade, const Matrix &lightVP) {
        ++shadowLayers;
        globe.drawCasters(frame, cascade, lightVP);
        if (globe.field().hasOutposts()) globe.bindOutposts();
        local.drawCasters(frame, shadows, cascade, lightVP);
        if (count)
          earth->drawCasters(frame, lightVP, cascade);
        if (caveGpu.kind > 0 && caveRenderer && cascade < 2)
          caveRenderer->drawCasters(frame, lightVP, caves);
        props.drawCasters(frame, shadows, cascade, lightVP, propWind, false, &propEnv);
        const bool drawFoliageCasters =
            graphicsSettings.shadows != graphics::ShadowQuality::Low || cascade == 0;
        if (drawFoliageCasters) {
          woodlandFoliage.drawCasters(frame, lightVP, propWind, cascade, false);
          jungleFoliage.drawCasters(frame, lightVP, propWind, cascade, false);
          riparianFoliage.drawCasters(frame, lightVP, propWind, cascade, false);
          if (casterPasses.sun & (1u << cascade)) {
            shadowStamp();
            biosphere.drawCasters(frame, cascade, lightVP);
            shadowStamp();
          }
        }
        cliffs.drawCasters(frame, cascade, lightVP); // cliffs: shadow casters
        if (cascade < 2) skeletons.drawCasters(lightVP);
        if (fixture)
          fixture->caster(frame, lightVP);
        outpostStructures.drawCasters(frame, lightVP);
        if (cascade < 2 && !std::getenv("OUTCROP_HIDE_RUNNER_SKIN"))
          rider.drawCasters(frame, cascade, lightVP);
        if (cascade < 2 && onDrawShadowCasters)
          onDrawShadowCasters(lightVP, frame.eyeD);
      });
    }
    shadowStamp();
    if (profileShadows) {
      GLuint64 ticks[8]{};
      for (unsigned i = 0; i < shadowStamps; ++i)
        glGetQueryObjectui64v(shadowTimes[i], GL_QUERY_RESULT, &ticks[i]);
      double foliageMs = 0.;
      for (unsigned i = 1; i + 1 < shadowStamps; i += 2)
        foliageMs += double(ticks[i + 1] - ticks[i]) * 1.e-6;
      // Reasons per layer: 1 cold, 2 cut, 4 caster edit, 8 streamed casters,
      // 16 cadence, 32 fit margin or sun motion.
      const auto &why = shadows.refreshReasons();
      std::fprintf(stderr, "CSM GPU total %.5f ms, foliage %.5f ms, layers %u, reasons %u %u %u\n",
                   double(ticks[shadowStamps - 1] - ticks[0]) * 1.e-6,
                   foliageMs, shadowLayers, why[0], why[1], why[2]);
      glDeleteQueries(8, shadowTimes);
    }
    double weatherTime = frame.time + weatherOffset;
    Axis up = normalized(frame.eyeD);
    if (std::abs(weatherTime - ledgerClock) >= 2. ||
        inner(up, ledgerCentre) < .999998) {
      auto province = globe.province(up.render());
      ledger.build(weatherTime, up, weathering.moisture, weatherScript.get(),
                   province.wet, province.dry);
      ledgerClock = weatherTime;
      ledgerCentre = up;
    }
    {
      gpu_prof::GpuProfiler::Scope s(prof, "weathering_sim");
      weathering.rasterObstacles([&](const Matrix &vp, int level, bool terrain) {
        if (terrain) {
          globe.drawCasters(frame, level, vp, false);
          if (globe.field().hasOutposts()) globe.bindOutposts();
          local.drawCasters(frame, shadows, level, vp, true);
        } else {
          glStencilFunc(GL_ALWAYS, 3, 255);
          globe.drawGateCaster(frame, vp);
          outpostStructures.drawCasters(frame, vp);
          props.drawCasters(frame, shadows, level, vp, propWind, true, &propEnv);
          woodlandFoliage.drawCasters(frame, vp, propWind, level, true);
          jungleFoliage.drawCasters(frame, vp, propWind, level, true);
          riparianFoliage.drawCasters(frame, vp, propWind, level, true);
          glStencilFunc(GL_ALWAYS, 2, 255);
          if (casterPasses.weather & (1u << level))
            biosphere.drawCasters(frame, level, vp, true);
          glStencilFunc(GL_ALWAYS, 1, 255);
          cliffs.drawCasters(frame, level, vp);
          if (count)
            earth->drawCasters(frame, vp, level);
          if (fixture)
            fixture->caster(frame, vp);
        }
      });
      weathering.follow(frame, globe, ledger, weatherObstacleGeneration(), weatherTime, voxels,
                        weatherScript.get());
    }
    auto light = globe.lighting(frame, shadows.bindings(), sky, ibl);
    light.microDetailScale =
        graphicsSettings.foliage == graphics::FoliageQuality::High
            ? 1.0f
            : (graphicsSettings.foliage == graphics::FoliageQuality::Medium
                   ? 0.5f
                   : 0.0f);
    light.weathering = weatherEnabled ? &weathering.bindings() : nullptr;
    light.water = &water.bindings();
    light.forest = biosphere.forestLight();
    // Shared by bank materials and the humidity floor bake.
    glBindTextureUnit(35, globe.tiles().forestWaterways());
    light.marine = marineLife.lighting(frame.eyeD);
    Axis oceanRadial = normalized(frame.eyeD);
    V3 oceanDir = oceanRadial.render();
    bool survey =
        oceanDir.y > .99f &&
        std::max(std::abs(oceanDir.x), std::abs(oceanDir.z)) * radius <
            15360. * oceanDir.y;
    double tidalElevation = tideOffset(oceanRadial, time);
    bool offshore = altitude < 480. && !survey && eyeClearance > -.3 &&
                    (globe.province(oceanDir).h < tidalElevation ||
                     (altitude < 40. && globe.seabedAt(oceanDir) < tidalElevation));
    OceanSample eyeWater{tidalElevation,
                         oceanRadial,
                         {},
                         oceanRadial,
                         offshore ? oceanExposure(oceanDir, globe.field())
                                  : 0.f};
    if (offshore && std::abs(altitude) < 40.)
      eyeWater = sampleWater(frame.eyeD, time);
    float seaClearance = float(altitude - eyeWater.height);
    auto smokers = offshore && altitude < -120. && eyeClearance < 55.
                       ? cliffs.smokerMouths(frame.eyeD,marineSpecimens.smokerMouths())
                       : std::vector<Axis>{};
    light.marine.orificeCount = int(std::min(smokers.size(), light.marine.orifices.size()));
    for (int i = 0; i < light.marine.orificeCount; ++i)
      light.marine.orifices[i] = (smokers[i] - frame.eyeD).render();
    light.marine.abyss = offshore ? geology::ease(120.f,200.f,-seaClearance) : 0.f;
    if (light.marine.abyss > 0.f) {
      gpu_prof::GpuProfiler::Scope s(prof, "shadow_maps");
      globe.bindSeasons();
      rovShadows.render(light.marine, frame, [&](const Matrix &vp) {
        globe.drawCasters(frame, 0, vp, false);
        cliffs.drawCasters(frame, 0, vp);
        props.drawCasters(frame, shadows, 0, vp, 0.f, true);
        biosphere.drawCasters(frame, 0, vp, true);
        if (count) earth->drawCasters(frame, vp, 0);
      });
    }
    light.columnMap = weather.waterColumnMap(frame.time);

    if (canopyProfile)
      glQueryCounter(canopyTimers[1], GL_TIMESTAMP);
    {
      gpu_prof::GpuProfiler::Scope s(prof, "canopy_prepare");
      globe.prepareCanopy(frame, light);
    }
    if (canopyProfile)
      glQueryCounter(canopyTimers[2], GL_TIMESTAMP);

    // Phase 2: surfaces into the reversed-Z scene target.
    bool surveyVisible = false;
    struct Conventional {
      ~Conventional() { PlanetPostPipeline::endScene(); }
    } restoreOnReturn;
    GLuint opaqueTimers[2]{};
    bool foreground = false;
    {
      gpu_prof::GpuProfiler::Scope s(prof, "terrain_depth_prepass");
      post.beginScene();
      if (benchShading) {
        glGenQueries(2, opaqueTimers);
        glQueryCounter(opaqueTimers[0], GL_TIMESTAMP);
      }
      cliffs.drawDepth(frame, light); // cliffs: depth ahead of the ground
      if (fixture)
        fixture->depth(frame);
      outpostStructures.drawDepth(frame);
      if (globe.field().hasOutposts()) globe.bindOutposts();
      surveyVisible = local.drawLand(frame, light);
      if (canopyProfile)
        glQueryCounter(canopyTimers[3], GL_TIMESTAMP);
      globe.drawDepth(frame);
    }
    if (props.visbufActive()) {
      if (prof)
        prof->setVmpBackend(props.visbufBackendName(), props.visbufBackendApi());
      foreground = post.prepareForeground(props.hasDynamicForeground(), humanShadowFocus.has_value());
      visbuf::Targets vt{post.sceneFbo, post.sceneDepth, post.sceneColor,
                         post.sceneAlbedo, post.sceneNormal, rw, rh};
      props.draw(frame, light, propWind, foreground, true,
                 hizPyramid.enabled ? post.sceneDepth : 0, &hizPyramid,
                 PropRenderer::DrawPhase::OpaqueOnly, &vt, prof, &propEnv);
      {
        gpu_prof::GpuProfiler::Scope s(prof, "pbrbin_specimens");
        woodlandFoliage.drawOpaque(frame, light, propWind);
      }
    } else {
      gpu_prof::GpuProfiler::Scope s(prof, "pbrbin_specimens");
      foreground = post.prepareForeground(props.hasDynamicForeground(), humanShadowFocus.has_value());
      props.draw(frame, light, propWind, foreground, true,
                 hizPyramid.enabled ? post.sceneDepth : 0, &hizPyramid,
                 PropRenderer::DrawPhase::OpaqueOnly, nullptr, nullptr, &propEnv);
      woodlandFoliage.drawOpaque(frame, light, propWind);
    }
    const bool earlyFoliageDepth =
        biosphere.usesPrepass() && biosphere.drawing() &&
        (activeCameraVolumes == 0 || (caveGpu.kind == 0 && !onDrawWater));
    if (earlyFoliageDepth) {
      {
        gpu_prof::GpuProfiler::Scope s(prof, "cliffs_rocks");
        cliffs.rescueDepth(frame, light, post.sceneDepth);
      }
      {
        gpu_prof::GpuProfiler::Scope s(prof, "foliage_ground_cover");
        biosphere.drawDepthPrepass(frame, globe);
        if (hizPyramid.enabled) {
          hizPyramid.build(frame, post.sceneDepth);
          biosphere.drawRescued(frame, hizPyramid, globe);
        }
        gbuffer::drawTargets(false);
      }
    }
    {
      gpu_prof::GpuProfiler::Scope s(prof, "terrain_heightfield");
      gbuffer::drawTargets(true);
      if (globe.field().hasOutposts()) globe.bindOutposts();
      {
        gpu_prof::GpuProfiler::Detail d("th.globe");
        globe.drawColor(frame, light);
      }
      if (canopyProfile)
        glQueryCounter(canopyTimers[4], GL_TIMESTAMP);
      if (activeCameraVolumes > 0) {
        gpu_prof::GpuProfiler::Detail d("th.voxel");
        float table = voxelWaterTableOverride
                          ? *voxelWaterTableOverride
                          : float(PlanetWater::referenceLevel(normalized(frame.eyeD).render()) +
                                  tideOffset(normalized(frame.eyeD), time));
        earth->setCaveLighting(caveGpu);
        earth->draw(frame, light, table, globe.stone(),
                    voxelWeatheringOverride.value_or(
                        std::array<float, 4>{0.f, 0.f, 0.f, 0.f}));
        // Settle the depth of the exposed ledges before drawing the moving
        // waterline. This makes grazing shoreline pixels repeatable in stills.
        if (offline && onThermal)
          glFinish();
        if (!onDrawWater && caveGpu.kind != int(caves::CaveKind::CoastalSeaCave))
          earth->drawWater(frame, light, voxels, water.referencePlane(),
                           water.cells().stateTexture(), water.seaCaves());
      }
      if (caveGpu.kind > 0 && caveRenderer)
        caveRenderer->drawOpaque(frame, light, caves, caveGpu);
    }
    {
      gpu_prof::GpuProfiler::Scope s(prof, "pbrbin_specimens");
      props.draw(frame, light, propWind, foreground, true,
                 hizPyramid.enabled ? post.sceneDepth : 0, &hizPyramid,
                 PropRenderer::DrawPhase::OverlayOnly, nullptr, nullptr, &propEnv);
      riparianFoliage.drawOpaque(frame, light, propWind);
      jungleFoliage.drawOpaque(frame, light, propWind);
      if (fixture)
        fixture->render(frame, light, globe.stone(), cliffs.stoneRelief());
      outpostStructures.draw(frame, light, globe.stone(), cliffs.stoneRelief(),
                             outpostEditorActive ? selectedOutpost : std::string{});
    }
    {
      gpu_prof::GpuProfiler::Scope s(prof, "cliffs_rocks");
      if (!earlyFoliageDepth)
        cliffs.rescueDepth(frame, light, post.sceneDepth);
      cliffs.draw(frame, light); // cliffs: colour
    }
    {
      gpu_prof::GpuProfiler::Scope s(prof, "foliage_ground_cover");
      if (earlyFoliageDepth) {
        biosphere.drawMacroAndShade(frame, light, post.sceneDepth, globe);
      } else {
        biosphere.drawOpaque(frame, light, post.sceneDepth, globe);
        // Above the foliage and cliff ranges nothing reads the pyramid.
        if (hizPyramid.enabled && (biosphere.drawing() || cliffs.drawing())) {
          hizPyramid.build(frame, post.sceneDepth);
          biosphere.drawRescued(frame, hizPyramid, globe);
        }
        biosphere.shadeOpaque(frame);
      }
      // The canopy shell blends over the ground behind it. Drawing it after all
      // opaque foliage (including Pass 0b shading) lets nearer trees reject its
      // hidden fragments early without clobbering foliage draw bindings or MRTs.
      if (canopyProfile)
        glQueryCounter(canopyTimers[5], GL_TIMESTAMP);
      globe.drawCanopy(frame, light);
      if (canopyProfile)
        glQueryCounter(canopyTimers[6], GL_TIMESTAMP);
      biosphere.finish(frame, light, post.sceneDepth, hizPyramid);
      cliffs.reportOcclusion(hizPyramid);
    }
    {
      gpu_prof::GpuProfiler::Scope s(prof, "creatures_fur");
      gbuffer::drawTargets(true);
      skeletons.draw(frame,light,rh);
      if (!std::getenv("OUTCROP_HIDE_RUNNER_SKIN"))
        rider.draw(frame, light);
      marineLife.draw(frame, light.marine, reefProps.ready(reef::Shoal), reefProps.ready(reef::Ribbon), marineSpecimens.hasRay());
      if (onDrawOpaque) {
        gbuffer::fallbackTargets();
        onDrawOpaque(frame, sky);
      }
      if (onDrawOpaqueLit) {
        gbuffer::fallbackTargets();
        onDrawOpaqueLit(frame, light);
      }
      if (orbitalStrike && orbitalStrike->active()) {
        gbuffer::fallbackTargets();
        orbitalStrike->drawOpaque(frame);
      }
      gbuffer::drawTargets(false);
    }
    {
      gpu_prof::GpuProfiler::Scope s(prof, "micro_detail");
      microDetail.drawOpaque(frame, light, propWind);
    }
    if (microCritters.drawingOpaque()) {
      gpu_prof::GpuProfiler::Scope s(prof, "micro_critters_opaque");
      microCritters.drawOpaque(frame, light);
    }
    if (microGossamer.drawingSpiders()) {
      gpu_prof::GpuProfiler::Scope s(prof, "micro_gossamer_spiders");
      microGossamer.drawSpiders(frame, light);
    }
    if (benchShading) {
      glQueryCounter(opaqueTimers[1], GL_TIMESTAMP);
      GLuint64 begin, end;
      glGetQueryObjectui64v(opaqueTimers[0], GL_QUERY_RESULT, &begin);
      glGetQueryObjectui64v(opaqueTimers[1], GL_QUERY_RESULT, &end);
      std::cerr << "weather opaque " << (weatherEnabled ? "on " : "off ")
                << (end - begin) * 1e-6 << " ms\n";
      glDeleteQueries(2, opaqueTimers);
    }
    {
      gpu_prof::GpuProfiler::Scope s(prof, "screen_lighting");
      screen_light::SpecularProbe probe{
          ibl.brdfTexture(),  ibl.probeTexture(),
          V3{.55f, .62f, .80f} * sky.lightningFlash,
          frame.moonDirection, light.moonLight,
          frame.moon2Direction, light.moon2Light,
          light.nightAmbient, frame.sunOcclusion,
          light.nightW};
      post.illuminateScene(frame, float(altitude), float(reach), sky, humanShadowFocus.has_value(), light.forest,
                           probe);
    }

    {
      gpu_prof::GpuProfiler::Scope s(prof, "ocean_water");
      if (surveyVisible)
        local.drawWater(frame, light, ocean.copyOpaque(post.sceneDepth, post.sceneColor, rw, rh));
      if (onDrawWater) {
        auto opaque = ocean.copyOpaque(post.sceneDepth, post.sceneColor, rw, rh);
        onDrawWater(frame, light, opaque[0], opaque[1]);
      }
      if (caveGpu.kind > 0 && caveRenderer) {
        auto opaque = ocean.copyOpaque(post.sceneDepth, post.sceneColor, rw, rh);
        caveRenderer->drawWater(frame, light, caves, caveGpu, opaque[0], opaque[1]);
      }

      oceanProfile.mark(5);
      acousticDepth = offshore ? std::max(0.f, -seaClearance) : 0.f;
      const bool seaCaveWater = caveGpu.kind == int(caves::CaveKind::CoastalSeaCave);
      const bool drawOcean =
          oceanMayDraw || offshore || activeCameraVolumes > 0 || seaCaveWater ||
          (water.active() && water.referencePlane() == 0.f) ||
          weather.ecoOverlayMode == 4;
      if (drawOcean) {
        if (!oceanEvolved && std::abs(altitude) < 300000.)
          ocean.evolve(time, &seaState);
        ocean.hullWake(marineLife.contacts(),
                       marineLife.mode == marine::Activity::Vessel
                           ? float(std::min(1., .24 * marineLife.hull.wake +
                                                    .11 * marine::magnitude(
                                                              marineLife.hull.vel)))
                           : 0.f);
        ocean.sculptVolumes(seaCaveWater ? 0 : activeCameraVolumes,
                            seaCaveWater ? 0 : (earth ? earth->brushBuffer() : 0),
                            activeCameraVolumeBounds);
        if (hizPyramid.enabled && !offshore && altitude < 20000.)
          hizPyramid.build(frame, post.sceneDepth);
        GLuint oceanHiZ =
            hizPyramid.builtThisFrame() ? hizPyramid.textureId() : 0;
        ocean.draw(frame, light, globe.provinceTexture(), post.sceneFbo,
                   post.sceneDepth, post.sceneColor, rw, rh, seaClearance, eyeWater,
                   offshore, weather.cloudShapeTexture(), weather.cloudMapTexture(),
                   smokers, weather.ecoOverlayMode==4, oceanHiZ, maxTideM);
      }
      riparianFoliage.drawTransparent(frame, light);
      jungleFoliage.drawTransparent(frame, light);
    }
    if (microCritters.drawingWaterOrAirFx()) {
      gpu_prof::GpuProfiler::Scope s(prof, "micro_critters_fx");
      microCritters.drawWaterAndAirFx(frame, light);
    }
    // Ground ripples and damp mist sit under the silk, so they blend first.
    if (microWaterFx.drawing()) {
      gpu_prof::GpuProfiler::Scope s(prof, "micro_water_fx");
      microWaterFx.draw(frame, light);
    }
    if (microGossamer.drawingWebs()) {
      gpu_prof::GpuProfiler::Scope s(prof, "micro_gossamer_webs");
      microGossamer.drawWebs(frame, light, rw, rh);
    }
    if (microDisturbance.drawing()) {
      gpu_prof::GpuProfiler::Scope s(prof, "micro_disturbance");
      microDisturbance.draw(frame, light);
    }

    oceanProfile.mark(3);

    // Phase 3: atmosphere and weather into the HDR target.
    weather.windScale = windScale * world.seed.windScale;
    weather.caveEnclosure = caveSample.enclosure;
    weather.caveAhead = 0.f;
    for (double aheadM : {5., 10., 16.})
      weather.caveAhead = std::max(
          weather.caveAhead,
          caves.sample(voxels, Axis{frame.eyeD.x + aheadM * frame.forward.x,
                                    frame.eyeD.y + aheadM * frame.forward.y,
                                    frame.eyeD.z + aheadM * frame.forward.z}).enclosure);
    weather.rainExposure =
        (eyeClearance < -1. ? 0.f : 1.f) *
        (1.f - geology::ease(.15f, .75f, caveSample.enclosure));
    float waterDepth=0;
    {
      Axis n = normalized(frame.eyeD);
      if(altitude<tidalElevation+4. && eyeClearance>=0.) {
        double level=PlanetWater::referenceLevel(n.render());
        if(altitude-eyeClearance<level+tidalElevation && !voxels.hasColumn(n))
          waterDepth=float(std::max(0.,level+sampleOcean(n*radius,time).height-altitude));
      }
      if (voxels.hasColumn(n)) {
        if (water.active() && water.bindings().depth > 0.f)
          waterDepth = std::max(waterDepth, water.bindings().depth);
        if (auto stage = water.chamberStage(n, altitude))
          if (*stage > altitude)
            waterDepth = std::max(waterDepth, float(*stage - altitude));
      }
    }
    float pitWaterDepth = 0.f;
    if (voxelWaterTableOverride && altitude < double(*voxelWaterTableOverride)) {
      Axis n = normalized(frame.eyeD);
      if (voxels.hasColumn(n))
        pitWaterDepth = float(*voxelWaterTableOverride - altitude);
    }
    waterDepth = std::max(waterDepth, pitWaterDepth);
    acousticDepth = std::max({acousticDepth, waterDepth, pitWaterDepth});
    const auto &seeps = biosphere.bubbleSources(frame.eyeD, globe.field());
    bool submerged = waterDepth > 0 || acousticDepth > 0 || water.sound().submerged > .5f;
    faunaAudio = wildlife.audioCue(frame.eyeD, axis(frame.right), time, submerged, eyeClearance);
    desertProps.contributeAudio(frame.eyeD, axis(frame.right), time, submerged, faunaAudio);
    if (wildlifeS3.populated())
      wildlifeS3.updateAudio(elapsed > 0.0 ? elapsed : (1.0 / 60.0), frame.eyeD,
                             axis(frame.right), submerged, nullptr, &faunaAudio);
    habitatSound(frame, eyeClearance, seaClearance, submerged, sky.wetness, smokers, seeps);
    if (weather.extremeWeatherConfig().active()) {
      const auto &exAudio = weather.extremeWeatherState().audio;
      faunaAudio.extreme.kind = exAudio.kind;
      faunaAudio.extreme.intensity = exAudio.intensity;
      faunaAudio.extreme.thunderSeq = exAudio.thunderSeq;
      faunaAudio.extreme.thunderDistanceM = exAudio.thunderDistanceM;
      faunaAudio.extreme.thunderPan = exAudio.thunderPan;
      faunaAudio.extreme.thunderGain = exAudio.thunderGain;
      faunaAudio.extreme.alpineWindMod = exAudio.alpineWindMod;
      faunaAudio.extreme.sandScourMod = exAudio.sandScourMod;
      if (!submerged &&
          weather.extremeWeatherConfig().kind == extreme_weather::Kind::Lightning)
        faunaAudio.beds.rain =
            std::clamp(std::max(faunaAudio.beds.rain,
                                extreme_weather::rainBoost(weather.extremeWeatherConfig())),
                       0.f, 1.f);
    }
    audioListener.positionD = frame.eyeD;
    audioListener.velocityD = observerVel;
    audioListener.forward = axis(frame.forward);
    audioListener.right = axis(frame.right);
    audioListener.up = axis(frame.up);
    audioListener.altitudeM = altitude;
    audioListener.clearanceM = eyeClearance;
    audioListener.submersionDepthM = acousticDepth;
    audioListener.submersionFactor =
        std::max(water.sound().submerged, std::clamp(acousticDepth * 4.f, 0.f, 1.f));
    audioListener.submerged = submerged;
    ocean::WakeSources disturbance(frame.eyeD);
    if (offshore && seaClearance < -120.f) {
      for (Axis mouth : smokers) {
        Axis rise = normalized(mouth);
        disturbance.add(mouth, mouth + rise * 12., .9f, 2.5f, .86f);
      }
      for (const auto &[pos, rad] : marineSpecimens.swimmerWakes()) {
        Axis side = normalized(wedge(normalized(pos), Axis{0, 1, 0}));
        disturbance.add(pos - side * (rad * .6), pos + side * (rad * .6),
                        rad, rad * 1.15f, .78f);
      }
      if (marineLife.vessel()) {
        auto tips = marineLife.contacts();
        float speed = float(marine::magnitude(marineLife.hull.vel));
        disturbance.add(tips[0], tips[1], 1.8f, 2.4f, speed * .55f);
      } else if (!cameraCut) {
        float speed = float(marine::magnitude(observerVel));
        // The free-swimming ROV displaces water only when it translates.
        disturbance.add(drawnEye, frame.eyeD, 1.7f, 2.0f, speed * .46f);
      }
      for (const auto &animal : wildlife.active()) {
        if (traits(animal.species).habitat != Habitat::Marine ||
            inner(animal.base - frame.eyeD, animal.base - frame.eyeD) >
                33. * 33.)
          continue;
        const auto &rig = skeleton::rigFor(animal.species);
        Axis halfBody = animal.heading * (.42 * rig.bodyLength * animal.scale);
        float width = .65f + rig.width * animal.scale;
        float speed = float(marine::magnitude(animal.velocity));
        disturbance.add(animal.base - halfBody - animal.velocity * .05,
                        animal.base + halfBody, width * 1.25f, width,
                        speed * .56f);
      }
    }
    {
      gpu_prof::GpuProfiler::Scope s(prof, "clouds_atmosphere");
      post.beginHdr();
      weather.compositeHDR(post.sceneColor, post.sceneDepth, post.hdrFbo, rw, rh,
                           frame, &globe, &shadows.bindings(), eyeClearance,
                           ocean.mask(), ocean.volume(), light.columnMap,
                           waterDepth, light.forest, smokers, &light.marine);
      ocean.drawParticles(frame, post.sceneDepth, smokers, seeps, disturbance,
                          marineSpecimens.warmRims());
      if (!std::getenv("OUTCROP_HIDE_RUNNER_SKIN"))
        rider.drawEffects(frame, light, post.sceneDepth, rh);
      if (onDrawHdr)
        onDrawHdr(frame, post.sceneDepth);
      if (caveGpu.kind > 0 && caveRenderer)
        caveRenderer->drawHdr(frame, post.sceneDepth, light.grain, caves, caveGpu);
      if (orbitalStrike && orbitalStrike->active())
        orbitalStrike->drawHdr(frame, post.sceneDepth);
    }
    {
      gpu_prof::GpuProfiler::Scope s(prof, "mundane_air");
      weather.drawMundaneAir(post.sceneDepth, post.hdrFbo, rw, rh, frame, &globe,
                             &shadows.bindings());
    }

    // The orbital eclipse photograph exposes four stops longer so the
    // refracted red light is visible. Subterranean caves gently adapt eye
    // exposure so dark rock vaults stay legible without clipping skylight arches.
    const PostTuning eyeMeter = post.tuning;
    if (eclipsePhotography) {
      post.tuning.minEV += 4.f;
      post.tuning.maxEV += 4.f;
      post.tuning.darkEV += 4.f;
      post.tuning.referenceEV += 4.f;
    } else if (caveSample.enclosure > .01f) {
      post.tuning.maxEV += 1.05f * caveSample.enclosure;
      post.tuning.darkEV += 0.65f * caveSample.enclosure;
      post.tuning.meterFrom -= 1.2f * caveSample.enclosure;
      post.tuning.meterTo -= 0.8f * caveSample.enclosure;
    }
    // Phase 4: temporal resolve, exposure, optional gated Photo DoF, bloom and display.
    {
      gpu_prof::GpuProfiler::Scope s(prof, "post_bloom_tonemap");
      const PhotoPostParams photoPost = photoMode.toPostParams();
      const PhotoPostParams *photoPtr = photoMode.active ? &photoPost : nullptr;
      if (creature()) {
        NightVisionRender nv = rider.nightVisionRender(frame);
        post.resolveToScreen(w, h, frame, dt, ocean.mask(), ocean.previousMask(),
                             &nv, photoPtr);
      } else {
        post.resolveToScreen(w, h, frame, dt, ocean.mask(), ocean.previousMask(),
                             nullptr, photoPtr);
      }
      if (eclipsePhotography || caveSample.enclosure > .01f)
        post.tuning = eyeMeter;
      // Display-space overlays sample the resolved frame's opaque depth. Keep
      // both hooks here so vehicle HUDs can compose over the skeleton.
      onDrawOverlay(frame, w, h);
    }
    // Instant lossless Photo Mode PNG capture BEFORE HUD/grid overlays are drawn.
    if (!settling && photoMode.active && photoMode.pendingCapture) {
      photoMode.pendingCapture = false;
      auto dst = photo::makeScreenshotPath("screenshots", photoMode.biomeSlug);
      std::string err;
      if (photo::writeFramebufferPng(dst, w, h, &err)) {
        photoMode.lastSavedName = dst.filename().string();
        photoMode.saveBannerRemainingSec = 2.5;
        std::cerr << "Photo saved: " << dst.string() << '\n';
      } else {
        std::cerr << "Photo capture error: " << err << '\n';
      }
    }
    // Instant lossless Playtest Voice Note PNG capture BEFORE HUD overlays.
    if (!settling && !playtestPendingScreenshot.empty()) {
      std::filesystem::path dst = std::move(playtestPendingScreenshot);
      playtestPendingScreenshot.clear();
      std::string err;
      if (!photo::writeFramebufferPng(dst, w, h, &err))
        std::cerr << "Playtest screenshot error: " << err << '\n';
    }
    if (!settling && (gpuTelemetryHud || graphicsMenu.open || playtestActive)) {
      telemetrySampler.syncFromProfiler(gpuProfiler, w, h);
      if (telemetrySampler.snapshot().valid && telemetrySampler.snapshot().frameMs > 0.0)
        graphicsMenu.updateFrameTiming(telemetrySampler.snapshot().frameMs);
    }
    if (!settling && (photoMode.active || planetTour.active || gpuTelemetryHud ||
                      graphicsMenu.open || playtestVoiceHud.visible())) {
      studioOverlay.draw(
          w, h, photoMode.active ? &photoMode : nullptr,
          planetTour.active ? &lastTourSample : nullptr,
          gpuTelemetryHud ? &telemetrySampler.snapshot() : nullptr,
          graphicsMenu.open ? &graphicsSettings : nullptr,
          graphicsMenu.open ? &graphicsMenu : nullptr, rw, rh,
          playtestVoiceHud.visible() ? &playtestVoiceHud : nullptr);
    }
    oceanProfile.mark(4);
    drawnEye = frame.eyeD;
    drawnTime = time;
    drawnReach = reach;
    if (canopyProfile) {
      glQueryCounter(canopyTimers[7], GL_TIMESTAMP);
      GLuint64 stamp[8];
      for (int i = 0; i < 8; ++i)
        glGetQueryObjectui64v(canopyTimers[i], GL_QUERY_RESULT, &stamp[i]);
      std::fprintf(stderr,
                   "canopy profile terrain %.4f skin %.4f frame %.4f ms "
                   "(light %.4f, draw %.4f, %zu tiles)\n",
                   (stamp[4] - stamp[3]) * 1e-6,
                   (stamp[2] - stamp[1] + stamp[6] - stamp[5]) * 1e-6,
                   (stamp[7] - stamp[0]) * 1e-6, (stamp[2] - stamp[1]) * 1e-6,
                   (stamp[6] - stamp[5]) * 1e-6, globe.canopyTileCount());
      glDeleteQueries(8, canopyTimers);
    }
  }
};

struct PlaytestRuntime {
  playtest::TelemetrySession telemetry;
  playtest::VoiceRecorder voice;
  playtest::FrameMetrics lastMetrics{};
  playtest::GameStateSnapshot lastState{};
  bool enabled = false;
  bool finished = false;
  bool hasPrevEye = false;
  Axis prevEye{0.0, 0.0, 0.0};
  // Active graphics settings, watched so every revision change (preset, render
  // scale, individual option) lands in telemetry.jsonl.
  const graphics::GraphicsSettings *watchedGraphics = nullptr;
  uint64_t loggedGraphicsRevision = 0;

  PlaytestRuntime() = default;
  PlaytestRuntime(const PlaytestRuntime &) = delete;
  PlaytestRuntime &operator=(const PlaytestRuntime &) = delete;
  ~PlaytestRuntime() { finish(); }

  void open(const Options &o, Display &display, PlanetScene &scene) {
    if (o.playtestSession.empty())
      return;
    enabled = true;
    finished = false;
    scene.playtestActive = true;
    if (!scene.gpuProfiler.enabled()) {
      scene.gpuProfiler.setNonBlocking(true);
      scene.gpuProfiler.setRollingCapacity(64);
      scene.gpuProfiler.setEnabled(true);
    }
    auto specs = playtest::collectSystemSpecs(display.win, o.width, o.height,
                                              o.playtestTester);
    std::string err;
    if (!telemetry.open(o.playtestSession, specs, &err))
      throw std::runtime_error(err);
    voice.init(o.playtestSession);
    watchedGraphics = &scene.graphicsSettings;
    loggedGraphicsRevision = 0;
    syncHud(scene, 0.0);
  }

  bool active() const noexcept { return enabled && !finished; }

  double estimateCameraSpeed(const PlanetScene &scene, double dt,
                             const RenderFrame *overrideCam = nullptr) {
    Axis eye = overrideCam ? overrideCam->eyeD
                           : scene.camera.radial * (double(radius) + scene.camera.altitude);
    double speed = 0.0;
    if (hasPrevEye && dt > 1e-4) {
      Axis diff = eye - prevEye;
      speed = std::sqrt(std::max(0.0, inner(diff, diff))) / dt;
    }
    prevEye = eye;
    hasPrevEye = true;
    return speed;
  }

  void syncHud(PlanetScene &scene, double dt) {
    if (!active())
      return;
    voice.pump(dt);
    auto shotPath = voice.consumePendingScreenshot();
    if (!shotPath.empty())
      scene.playtestPendingScreenshot = std::move(shotPath);
    const auto &vh = voice.hudState();
    scene.playtestVoiceHud.recording = vh.recording;
    scene.playtestVoiceHud.elapsedSec = vh.elapsedSec;
    scene.playtestVoiceHud.toastText = vh.toastText;
    scene.playtestVoiceHud.toastIsWarning = vh.toastIsWarning;
    scene.playtestVoiceHud.toastRemainingSec = vh.toastRemainingSec;
  }

  void toggleVoice(PlanetScene &scene, const playtest::GameStateSnapshot &st) {
    if (!active())
      return;
    lastState = st;
    voice.toggle(telemetry.elapsedSec(), lastMetrics, st, &telemetry);
    syncHud(scene, 0.0);
  }

  void recordEvent(const std::string &eventName,
                   const playtest::GameStateSnapshot &st,
                   const std::string &detail = {}) {
    if (!active())
      return;
    lastState = st;
    telemetry.recordEvent(eventName, telemetry.elapsedSec(), lastMetrics, st,
                          detail);
  }

  void recordFrame(const playtest::FrameMetrics &metrics,
                   const playtest::GameStateSnapshot &st) {
    if (!active())
      return;
    lastMetrics = metrics;
    lastState = st;
    telemetry.recordFrame(telemetry.elapsedSec(), metrics, st);
    if (watchedGraphics &&
        watchedGraphics->revision != loggedGraphicsRevision) {
      loggedGraphicsRevision = watchedGraphics->revision;
      telemetry.recordGraphicsSettings(telemetry.elapsedSec(), metrics, st,
                                       watchedGraphics->toJson());
    }
  }

  void finish(PlanetScene *scene = nullptr) {
    if (!enabled || finished)
      return;
    finished = true;
    if (voice.isRecording()) {
      voice.stopRecording(telemetry.elapsedSec(), lastMetrics, lastState,
                          &telemetry);
    }
    if (scene && scene->gpuProfiler.enabled()) {
      scene->gpuProfiler.pollCompleted();
    }
    telemetry.finalize();
  }
};
} // namespace planet

#include "planet_bike_mode.hpp"
#include "planet_human_mode.hpp"
#include "planet_scout_mode.hpp"
#include "planet_mining_mode.hpp"
#include "planet_strip_mining_mode.hpp"

namespace planet {

inline int runUnifiedModesShowcase(Options o, Display &display) {
  const bool capture = !o.capture.empty();
  PlanetScene scene(o.overlay, o.manifest.masterSeed, configuredMoons(o), o.outposts);
  scene.offline = capture;
  scene.windScale = std::max(0.f, o.wind);
  scene.microDisturbanceDemo = o.microDisturbanceDemo;
  scene.post.bloomOn = o.bloom;
  scene.showModeHud = true;

  auto floorFn = [&](V3 dir) { return scene.floorAt(dir); };
  const fs::path manifest =
      o.propsManifest.empty() ? fs::path("assets/world-props.json") : o.propsManifest;
  if (fs::exists(manifest) || !o.propsManifest.empty())
    scene.props.loadManifest(manifest, floorFn);

  const double epoch = scene.phaseTime(o.start, o.tidePhase);
  double time = epoch;
  if (capture)
    fs::create_directories(o.capture);

  int w = o.width, h = o.height;
  SDL_GetWindowSizeInPixels(display.win, &w, &h);
  if (capture && (w != o.width || h != o.height))
    throw std::runtime_error("Unified modes showcase drawable size mismatch");

  modes::ModeStateMachine modeMachine;
  modes::ModeCameraBlender camBlender;
  modes::ModeAudioHandoff audioHandoff;
  WindAudio audioVerify;
  auto groundFn = [&](Axis dir) { return double(scene.floorAt(dir.render())); };

  Options humanOpts = o;
  humanOpts.shot = "human-demo";
  humanOpts.capture.clear();
  PlanetHumanMode humanMode(scene, humanOpts);

  auto verifyAudioBlock = [&](const RenderFrame &rf, double dtStep) {
    auto water = scene.listenerWater();
    const auto mix = FlightFeel{}.wind(scene.listenerAir(time));
    audioHandoff.update(modes::fromRenderFrame(rf), modeMachine.current(),
                        double(scene.floorAt(normalized(rf.eyeD).render())),
                        water.seaDepth, dtStep, false);
    std::array<float, 1024> pcm{};
    const auto *runner =
        scene.creature() ? &scene.rider.runner.state : nullptr;
    audioVerify.render(pcm.data(), 512, float(time - epoch), mix.ambient,
                       &water, runner, &scene.faunaAudio);
    for (float s : pcm) {
      if (!std::isfinite(s))
        throw std::runtime_error("Unified modes showcase produced non-finite audio sample");
    }
  };

  auto captureFrame = [&](int idx, const RenderFrame *overrideCam, const char *label) {
    scene.warmup(w, h, time, 8, overrideCam);
    scene.draw(w, h, time, 1. / 60., overrideCam);
    RenderFrame activeRf = overrideCam ? *overrideCam : [&] {
      RenderFrame rf{};
      modes::applyToRenderFrame(scene.currentCameraPose(), rf);
      return rf;
    }();
    verifyAudioBlock(activeRf, 1. / 60.);
    if (capture) {
      capturePng(o.capture, idx, w, h);
      if (auto err = glGetError(); err != GL_NO_ERROR)
        throw std::runtime_error("Unified modes showcase OpenGL error " +
                                 std::to_string(err));
    }
    std::clog << "unified-modes frame " << idx << " [" << label << "] transitions="
              << modeMachine.transitionCount() << " GL=0x0\n";
    SDL_GL_SwapWindow(display.win);
  };

  // --- PANEL 0: Human 3PP near parked Survey Bike ---
  modeMachine.setInitialMode(modes::GameplayMode::HumanOnFoot);
  if (humanMode.hasSurveyBike()) {
    // Stage parked bike ~2.5 m ahead-right of the human so both read clearly
    // in the sunlit Brackwater terrace 3PP composition (and [E] MOUNT is live).
    V3 park = humanMode.human.position + V3{1.65f, 0.f, 1.95f};
    park.y = scene.floorAt(humanMode.tangentFrame().toPlanet({park.x, 0.f, park.z}).dir);
    humanMode.bike.park(park, -0.52f, [&](float x, float z) {
      const Axis dir = humanMode.tangentFrame().toPlanet({x, 0.f, z}).dir;
      return survey_bike::TerrainSample{scene.floorAt(dir), {0, 1, 0}, 0.95f, 0.04f, 0.f, 0.2f};
    });
  }
  humanMode.human.lookYaw = 0.28f;
  humanMode.human.lookPitch = -0.18f;
  for (int i = 0; i < 45; ++i) {
    human_char::HumanInput walk;
    walk.moveForward = i < 20 ? 0.35f : 0.f;
    humanMode.step(1.f / 60.f, walk);
    if (i % 2 == 0)
      humanMode.pose();
    time += 1. / 60.;
  }
  RenderFrame f0 = humanMode.pose();
  camBlender.snapTo(modes::fromRenderFrame(f0));
  scene.modeHud = modes::buildModeHud(humanMode.hudInputs());
  captureFrame(0, &f0, "HumanOnFoot");

  // --- PANEL 1: Mounted Survey Bike riding (smooth handoff from Human) ---
  {
    auto tr = modeMachine.transitionTo(modes::GameplayMode::HumanOnBike, true);
    if (!tr.changed || !modeMachine.isMutuallyExclusive())
      throw std::runtime_error("Invalid transition HumanOnFoot -> HumanOnBike");
    camBlender.beginTransition(modes::fromRenderFrame(f0), tr.blendDurationSec);
    audioHandoff.triggerModeSwitch();
    audioVerify.beginModeHandoff();
    humanMode.mountBikeImmediate();
    humanMode.human.perspective = human_char::Perspective::ThirdPersonFar;
    RenderFrame f1 = f0;
    for (int i = 0; i < 120; ++i) {
      survey_bike::BikeInput drive;
      drive.throttle = 0.90f;
      drive.boost = i < 55;
      drive.steer = 0.28f * std::sin(float(i) * 0.045f);
      drive.leanBias = 0.45f * drive.steer;
      human_char::HumanInput look;
      look.lookYawDelta = i < 45 ? 0.008f : 0.f;
      look.lookPitchDelta = i < 30 ? -0.004f : 0.f;
      humanMode.step(1.f / 60.f, look, drive);
      RenderFrame target = humanMode.pose();
      auto blended = camBlender.evaluate(modes::fromRenderFrame(target), 1. / 60., groundFn);
      modes::applyToRenderFrame(blended, f1);
      time += 1. / 60.;
    }
    scene.modeHud = modes::buildModeHud(humanMode.hudInputs());
    captureFrame(1, &f1, "HumanOnBike");

    // --- PANEL 2: Cliff Runner gliding overhead (same sunlit Brackwater world) ---
    auto tr2 = modeMachine.transitionTo(modes::GameplayMode::CliffRunner, true);
    if (!tr2.changed || !modeMachine.isMutuallyExclusive())
      throw std::runtime_error("Invalid transition HumanOnBike -> CliffRunner");
    humanMode.snapshotEntityState(modeMachine.parked());
    humanMode.setActive(false);
    auto bikeEyePose = modes::fromRenderFrame(f1);
    camBlender.beginTransition(bikeEyePose, tr2.blendDurationSec);
    audioHandoff.triggerModeSwitch();
    audioVerify.beginModeHandoff();

    // Launch the Cliff Runner ~28 m above the same Brackwater corridor, gliding sunlit.
    modes::flightFrameFromPose(bikeEyePose, scene.camera);
    scene.camera.altitude =
        double(scene.floorAt(scene.camera.radial.render())) + 28.0;
    scene.camera.pitch = -0.14;
    scene.possess(time);
    audioVerify.prime(scene.rider.runner.state);
    RenderFrame f2 = f1;
    for (int i = 0; i < 95; ++i) {
      cliff_flight::Input cmd;
      cmd.beat = (i == 6 || i == 34);
      cmd.bank = i > 45 ? -0.22f : 0.14f;
      cmd.pitch = -0.08f;
      scene.rider.step(cmd, time, false);
      scene.rider.follow(scene.camera, scene.feel);
      auto targetPose = modes::poseFromFlightFrame(
          scene.camera, scene.fov() + float(scene.feel.widen),
          scene.rider.nearPlane(), scene.feel.roll);
      auto blended = camBlender.evaluate(targetPose, 1. / 60., groundFn);
      modes::applyToRenderFrame(blended, f2);
      time += 1. / 60.;
    }
    modes::ModeHudInputs runnerHud;
    runnerHud.mode = modes::GameplayMode::CliffRunner;
    runnerHud.runnerState = "GLIDE";
    scene.modeHud = modes::buildModeHud(runnerHud);
    captureFrame(2, &f2, "CliffRunner");

    // --- PANEL 3: Outpost Editor tactical view cleanly transitioned from same world ---
    auto tr3 = modeMachine.transitionTo(modes::GameplayMode::OutpostEditor, true);
    if (!tr3.changed || !modeMachine.isMutuallyExclusive())
      throw std::runtime_error("Invalid transition CliffRunner -> OutpostEditor");
    scene.rider.release();
    audioVerify.disarmRunner();
    scene.feel = {};
    auto runnerEyePose = modes::fromRenderFrame(f2);
    camBlender.beginTransition(runnerEyePose, tr3.blendDurationSec);
    audioHandoff.triggerModeSwitch();
    audioVerify.beginModeHandoff();

    // Enter Outpost Editor overlooking the Brackwater terrace & place a clean survey outpost.
    scene.enterOutpostEditorFrom(o.manifest, runnerEyePose, 34.0);
    if (scene.outpostEditor) {
      std::string err;
      Axis siteDir = modeMachine.parked().humanDir;
      Axis tangentEast = normalized(wedge({0., 0., 1.}, siteDir));
      Axis tangentNorth = normalized(wedge(siteDir, tangentEast));
      Axis outpostDir = normalized(siteDir * double(radius) + tangentEast * 18.0 +
                                   tangentNorth * 22.0);
      outpost::GroundHit hit{
          30.0, outpostDir,
          outpostDir * (double(radius) + double(scene.floorAt(outpostDir.render())))};
      scene.outpostPlaceKind = 0; // Hab + FlattenPad
      scene.placePresetOutpost(hit, err);
      outpost::GroundHit towerHit{
          35.0,
          normalized(outpostDir * double(radius) + tangentEast * 11.5 - tangentNorth * 5.0),
          {}};
      scene.outpostPlaceKind = 1; // Comms Tower
      scene.placePresetOutpost(towerHit, err);
      if (!scene.outpostEditor->manifest().structures.empty())
        scene.selectedOutpost = scene.outpostEditor->manifest().structures.front().id;
      scene.focusSelectedOutpost(true);
      scene.outpostCamera.distance = scene.outpostCamera.distanceGoal = 32.0;
      scene.outpostCamera.pitch = scene.outpostCamera.pitchGoal = 0.50;
      scene.outpostCamera.yaw = scene.outpostCamera.yawGoal = 0.72;
      scene.outpostCamera.step(0., groundFn, scene.camera);
    }
    RenderFrame f3 = f2;
    for (int i = 0; i < 45; ++i) {
      scene.outpostCamera.step(1. / 60., groundFn, scene.camera);
      auto targetPose = modes::poseFromFlightFrame(scene.camera, scene.fov(), 0.20f);
      auto blended = camBlender.evaluate(targetPose, 1. / 60., groundFn);
      modes::applyToRenderFrame(blended, f3);
      time += 1. / 60.;
    }
    modes::ModeHudInputs edHud;
    edHud.mode = modes::GameplayMode::OutpostEditor;
    edHud.gizmoRotate = false;
    edHud.orbitDistanceM = scene.outpostCamera.distance;
    scene.modeHud = modes::buildModeHud(edHud);
    captureFrame(3, &f3, "OutpostEditor");
  }
  return 0;
}

inline int explorePlanet(const Options &o, Display &display) {
  if (o.shot == "unified-modes-showcase")
    return runUnifiedModesShowcase(o, display);
  if (isStripMiningShot(o.shot) || o.demoStripMine)
    return runPlanetStripMiningMode(o, display);
  if (isMiningShot(o.shot))
    return runPlanetMiningMode(o, display);
  if (isHumanShot(o.shot))
    return runPlanetHumanMode(o, display);
  if (isBikeShot(o.shot))
    return runPlanetBikeMode(o, display);
  if (isScoutShot(o.shot))
    return runPlanetScoutMode(o, display);
  int overlay = o.overlay;
  PlanetScene scene(overlay, o.manifest.masterSeed, configuredMoons(o), o.outposts);
  scene.skeletonDebug = o.skeletonDebug;
  scene.prototypes.configure(o);
  if (!o.weatherScript.empty())
    scene.loadWeatherScript(o.weatherScript);
  if (o.extremeWeather.active())
    scene.setExtremeWeather(o.extremeWeather);
  const bool capturing = !o.capture.empty();
  const bool profiling = !o.profileGpu.empty();
  const bool interactive = !capturing && !profiling;
  std::vector<double> cpuFrameMs;
  scene.offline = !interactive;
  scene.gpuTelemetryHud = o.gpuHud;
  scene.graphicsMenu.open = o.graphicsMenu;

  auto resolveGraphicsSettingsPath = []() -> fs::path {
    std::error_code ec;
    const fs::path cwdPath("graphics_settings.json");
    if (fs::exists(cwdPath, ec) && !ec)
      return cwdPath;
    if (const char *base = SDL_GetBasePath()) {
      fs::path baseDir(base);
      fs::path exePath = baseDir / "graphics_settings.json";
      if (fs::exists(exePath, ec) && !ec)
        return exePath;
      if (fs::exists(baseDir, ec) && !ec)
        return exePath;
    }
    return cwdPath;
  };
  const fs::path graphicsSettingsPath = resolveGraphicsSettingsPath();
  auto applyVSync = [&](graphics::VSyncMode mode) {
    if (!interactive)
      return;
    switch (mode) {
    case graphics::VSyncMode::Adaptive:
      if (!SDL_GL_SetSwapInterval(-1))
        SDL_GL_SetSwapInterval(1);
      break;
    case graphics::VSyncMode::On:
      SDL_GL_SetSwapInterval(1);
      break;
    case graphics::VSyncMode::Off:
      SDL_GL_SetSwapInterval(0);
      break;
    }
  };
  auto saveGraphicsSettings = [&] {
    if (!interactive)
      return;
    std::string err;
    if (!scene.graphicsSettings.saveToFile(graphicsSettingsPath, &err)) {
      // Fallback to CWD if exe directory is read-only.
      const fs::path fallback("graphics_settings.json");
      if (graphicsSettingsPath != fallback)
        scene.graphicsSettings.saveToFile(fallback, &err);
    }
  };

  if (interactive) {
    graphics::GraphicsSettings initSettings =
        graphics::GraphicsSettings::fromPreset(graphics::QualityPreset::High);
    std::string loadErr;
    graphics::GraphicsSettings::loadFromFile(graphicsSettingsPath, initSettings,
                                             &loadErr);
    if (o.qualityPreset.has_value())
      initSettings.applyPreset(*o.qualityPreset);
    scene.applyGraphicsSettings(initSettings, false);
    applyVSync(scene.graphicsSettings.vsync);
  } else {
    const graphics::QualityPreset headlessPreset =
        o.qualityPreset.value_or(graphics::QualityPreset::Ultra);
    scene.applyGraphicsSettings(
        graphics::GraphicsSettings::fromPreset(headlessPreset),
        !o.qualityPreset.has_value());
  }
  if (!o.bloom)
    scene.post.bloomOn = false;

  if (profiling) {
    scene.gpuProfiler.setEnabled(true);
  } else if (scene.gpuTelemetryHud || scene.graphicsMenu.open) {
    scene.gpuProfiler.setNonBlocking(true);
    scene.gpuProfiler.setRollingCapacity(64);
    scene.gpuProfiler.setEnabled(true);
  } else {
    scene.gpuProfiler.setEnabled(false);
  }
  PlaytestRuntime playtest;
  playtest.open(o, display, scene);
  scene.windScale = std::max(0.f, o.wind);
  scene.microDisturbanceDemo = o.microDisturbanceDemo;
  auto floorFn = [&](V3 dir) { return scene.floorAt(dir); };
  if (!o.propsManifest.empty())
    scene.props.loadManifest(o.propsManifest, floorFn);
  else if (fs::exists("assets/world-props.json"))
    scene.props.loadManifest("assets/world-props.json", floorFn);
  if (!o.prop.empty()) {
    // Place single inspection prop on the open sunlit gravel terrace beside
    // the Brackwater river (inside the biosphere's 82 m riverbank clearing so
    // alien forest frames the background in full direct sunlight).
    float z = -2400.f;
    float x = watershed::riverX(z) + watershed::bankWidth(z, 1) + 26.f;
    V3 spot = patchDirection(x, z);
    auto asset = scene.props.loadAsset(o.prop);
    bool isTree = (asset->pkg.flags & pbr_asset::kFlagWindSway) != 0;
    scene.props.place(o.prop, spot, floorFn, o.propYaw, o.propScale,
                      isTree ? -0.18f : 0.f, !isTree, !isTree);
  }
  // A Cliff Runner shot keeps its own hour of the day.
  const RunnerSite *runnerShot = runnerSite(o.shot);
  bool stormOcean = o.shot == "ocean-boat-storm" ||
                    o.shot == "ocean-storm-deck" ||
                    o.shot == "ocean-waterline" || o.shot == "ocean-snell";
  bool monsoonSpider = o.shot == "fauna-spider-ground-cliff" ||
                       o.shot == "fauna-spider-cliff-wall" ||
                       o.shot == "fauna-spider-wall-bark";
  auto daylightOffsetFor = [&](V3 radial, bool preferMidTide) -> double {
    double bestT = 0., bestScore = -1e9;
    V3 up = unit(radial);
    Axis upA = normalized(axis(up));
    V3 eyePos = up * radius;
    for (int i = 0; i < 360; ++i) {
      double t = double(i) * (3.0 * world.seed.rotationPeriodSec / 360.0);
      float elev = dot(up, sunDirection(t));
      if (elev < 0.25f)
        continue;
      float rain = localRain(eyePos, forecastAt(t));
      // Target crisp dry high-contrast daylight (~35 deg sun) + calm mid-tide for rocky surf.
      double score = -std::abs(double(elev) - 0.56) * 4.0 - double(rain) * 14.0;
      if (preferMidTide)
        score -= std::abs(scene.tideOffset(upA, t) + 0.05) * 3.0;
      if (score > bestScore) {
        bestScore = score;
        bestT = t;
      }
    }
    return bestT;
  };
  bool desertEvapSun = o.shot == "desert-evaporite" ||
                       o.shot == "desert-evaporite-pan" ||
                       o.shot == "desert-salt-close";
  double shotOffset = stormOcean ? ocean::Packet::proofTime + (o.shot == "ocean-snell" ? 3072. : 0.)
                    // The hero frame waits three seconds more so the breaker stands
                    // in the midground instead of filling the lens.
                    : o.shot == "ocean-coast-surf" ? 1203.
                    : (o.shot == "rocky-coast" ||
                       o.shot == "coast-swash-close" || o.shot == "coast-swash-flight" ||
                       o.shot == "audit-coast-300m") ? 1200.
                    : o.shot == "desert-erg-mesa" ? 4300.
                    : o.shot == "desert-arch-shaft" ? 5050.
                    : desertEvapSun ? 4250.
                    : o.shot == "woodland-canopy" ? 2250.
                    : o.shot == "woodland-floor" ? 2620.
                    : o.shot == "micro-gossamer" ? 2750.
                    : o.shot == "riparian-delta-wild" ? daylightOffsetFor(unit({0.701607f, 0.695508f, -0.154971f}), false)
                    : o.shot == "coast-wild-strand" ? daylightOffsetFor(unit({0.612145f, 0.552722f, 0.565488f}), true)
                    : monsoonSpider ? creatureSites[0].hour
                    : caves::CaveNetwork::isCaveShot(o.shot) ? scene.caves.shotTimeOffset(o.shot)
                    : runnerShot ? runnerShot->hour : creatureSite(o.shot) ? creatureSite(o.shot)->hour : 0.;
  const double epoch = caves::CaveNetwork::isCaveShot(o.shot)
                           ? (o.start + shotOffset)
                           : scene.phaseTime(o.start + shotOffset, o.tidePhase,
                                             o.shot == "tide-surge-super");
  double time = epoch;
  std::string currentShot = o.shot;
  if (scene.offline) {
    if (const char *proof = std::getenv("OUTCROP_BIOSPHERE_VIEW"))
      currentShot = proof;
  }
  const char *place = scene.visit(
      (currentShot == "jungle-pan-rescue" || currentShot == "jungle-climb") ? "jungle-floor" : currentShot, time);
  // Matched horizon captures share one bearing and site throughout the climb.
  const bool horizonClimb = currentShot == "horizon-climb";
  if (const char *height = std::getenv("OUTCROP_CANOPY_HEIGHT");
      scene.offline && (height || horizonClimb)) {
    scene.visit("jungle-canopy", time);
    scene.camera.altitude = scene.floorAt(scene.camera.radial.render()) +
                            (horizonClimb ? 500. : std::stod(height));
    scene.camera.pitch = -.43;
  }
  if (!creatureSite(currentShot) && !o.creatureKind.empty()) {
    if (o.creatureKind == "runner") scene.possess(time);
    else {
      scene.rider.release();
      scene.prototypes.spawnInFront(scene.rider, scene.camera, time);
      scene.prototypes.follow(scene.camera, scene.feel);
    }
  }
  if (o.outpostEditor && !outpostEditorShot(currentShot)) {
    scene.toggleOutpostEditor(o.manifest);
    if (!scene.selectedOutpost.empty()) {
      scene.focusSelectedOutpost(true);
      auto ground = [&](Axis d) { return scene.floorAt(d.render()); };
      scene.outpostCamera.step(0., ground, scene.camera);
    }
  }
  const FlightFrame climbStart = scene.camera;
  auto applyTourSample = [&](const tour::TourSample &s) {
    scene.lastTourSample = s;
    scene.camera = s.camera;
    scene.setCameraFov(float(s.fovRad));
  };
  if (o.planetTour) {
    scene.planetTour.start(o.tourProgress.value_or(0.0));
    applyTourSample(scene.planetTour.evaluate(scene.planetTour.progress(), floorFn));
    place = scene.lastTourSample.vistaName;
    scene.resetTemporal();
  }
  if (o.photoMode) {
    auto &pm = scene.photoMode;
    pm.focalLengthMm = photo::clampFocalMm(
        o.photoFocalMm.value_or(photo::verticalFovRadToFocalLength(scene.currentFov())));
    pm.exposureBiasEV = photo::clampEvBias(o.photoEvBias.value_or(0.f));
    pm.dofEnabled = o.photoDof || o.photoFStop.has_value() || o.photoFocusM.has_value();
    pm.fStop = photo::clampFStop(o.photoFStop.value_or(2.8f));
    pm.focusDistanceM = photo::clampFocusM(o.photoFocusM.value_or(18.f));
    pm.ruleOfThirds = o.photoGrid;
    pm.hudHidden = o.photoHideHud;
    if (o.photoSunElevDeg.has_value() || o.photoSunAzDeg.has_value()) {
      float defElev = 32.f, defAz = 135.f;
      photo::extractSunAnglesLocal(scene.camera.radial, sunDirection(time),
                                   defElev, defAz);
      pm.sunOverrideActive = true;
      pm.sunElevationDeg = std::clamp(o.photoSunElevDeg.value_or(defElev),
                                      photo::kMinSunElevDeg, photo::kMaxSunElevDeg);
      pm.sunAzimuthDeg = std::fmod(o.photoSunAzDeg.value_or(defAz) + 360.f, 360.f);
    }
    if (o.photoClouds.has_value()) {
      pm.cloudOverrideActive = true;
      pm.cloudiness = photo::clampCloudiness(*o.photoClouds);
    }
    pm.rollDeg = photo::clampRollDeg(o.photoRollDeg.value_or(0.f));
    pm.enter(scene.camera, scene.currentFov(), time, sunDirection(time),
             currentShot, place ? std::string(place) : currentShot,
             /*preservePresetOverrides=*/true);
    scene.resetTemporal();
  }
  Axis bookmark = scene.camera.radial;
  double queuedZoom = 0, lastTitle = -1, turned = 0, pressTravel = 0;
  int underseaCursor = -1;
  // A right click that does not drag, or the space bar, drops a stone in the
  // water under the pointer.
  auto splash = [&](float x, float y) {
    int w, h;
    SDL_GetWindowSizeInPixels(display.win, &w, &h);
    int lw, lh;
    SDL_GetWindowSize(display.win, &lw, &lh);
    if (w > 0 && h > 0 && lw > 0 && lh > 0)
      scene.disturbWater(2. * x / lw - 1., 1. - 2. * y / lh, w, h);
  };
  const std::array<int, 7> rates{1, 30, 300, 3600, int(dayLength), int(10 * dayLength), 0};
  int rate = 0, frame = 0;
  std::string &selectedOutpost = scene.selectedOutpost;
  bool sculpting = false;
  int tool = 0;
  double brush = 3.;
  const char *tools[]{"Carve", "Tunnel", "Blast", "Raise/Dam", "Flatten"};
  if (interactive) scene.openTerrainSave(o.terrainSaveKey);
  Uint64 lastStroke = 0;
  auto stroke = [&](float x, float y) {
    int w, h;
    SDL_GetWindowSize(display.win, &w, &h);
    if (w > 0 && h > 0 &&
        scene.sculpt(tool, brush, 2. * x / w - 1., 1. - 2. * y / h,
                     double(w) / h))
      scene.saveTerrain();
    lastStroke = SDL_GetTicks();
  };
  FlightFeel feel;
  WindAudio sound;
  PlanetHumanSound humanSound;
  PlanetBikeSound bikeSound;
  bool entityAudioOpened = false;
  cliff_flight::Runner airframe;
  bool audible =
      interactive && !(playtest.active() && o.framesExplicit) && sound.open(),
       muted = false;
  Uint64 last = SDL_GetTicksNS(), started = last;
  // Creature mode: C hands the view to the Cliff Runner and takes it back.
  RunnerPilot pilot;
  if (interactive)
    pilot.open();
  modes::ModeStateMachine modeMachine;
  modes::ModeCameraBlender camBlender;
  modes::ModeAudioHandoff audioHandoff;
  std::unique_ptr<PlanetHumanMode> humanMode;
  std::unique_ptr<PlanetStripMiningMode> stripMineMode;
  bool humanDrag = false;
  float humanMouseTravel = 0.f;
  float stripLookDx = 0.f, stripLookDy = 0.f;
  scene.showModeHud = interactive;
  if (scene.creature())
    modeMachine.setInitialMode(modes::GameplayMode::CliffRunner);
  else if (scene.outpostEditorActive)
    modeMachine.setInitialMode(modes::GameplayMode::OutpostEditor);
  else
    modeMachine.setInitialMode(modes::GameplayMode::FreeCamera);

  auto currentPlaytestState = [&](double speedMps,
                                  const RenderFrame *overrideCam = nullptr) {
    std::string modeLabel = modes::modeName(modeMachine.current());
    if (scene.photoMode.active)
      modeLabel = "Photo Mode";
    else if (scene.planetTour.active)
      modeLabel = "Planet Tour";
    std::string placeLabel = scene.location(place, bookmark);
    if (placeLabel.empty())
      placeLabel = place ? std::string(place) : currentShot;
    return scene.buildPlaytestState(currentShot, placeLabel, modeLabel, time,
                                    speedMps, overrideCam);
  };

  auto ensureEntityAudio = [&] {
    if (interactive && !entityAudioOpened) {
      humanSound.open();
      bikeSound.open();
      entityAudioOpened = true;
    }
  };
  auto currentActivePose = [&]() -> modes::ModeCameraPose {
    if (camBlender.initialized())
      return camBlender.lastOutput();
    return scene.currentCameraPose();
  };
  auto switchMode = [&](modes::GameplayMode next, bool allowBlend = true) {
    if ((next == modes::GameplayMode::HumanOnFoot ||
         next == modes::GameplayMode::HumanOnBike) &&
        !humanMode && !PlanetHumanMode::hasPlayerAsset(o)) {
      std::clog << "Unified mode: human asset not cooked; staying in "
                << modes::modeName(modeMachine.current()) << '\n';
      return;
    }
    auto tr = modeMachine.transitionTo(next, allowBlend);
    if (!tr.changed)
      return;
    const auto fromPose = currentActivePose();
    sculpting = false;
    humanDrag = false;
    queuedZoom = 0;
    stripLookDx = stripLookDy = 0.f;
    if (interactive && tr.releaseRelativeMouse)
      SDL_SetWindowRelativeMouseMode(display.win, false);
    feel.rest();
    pilot.reset();
    lastTitle = -1;

    // Cleanly disengage previous mode.
    if (tr.from == modes::GameplayMode::OutpostEditor)
      scene.exitOutpostEditor();
    if (tr.from == modes::GameplayMode::CliffRunner) {
      pilot.leave(scene.feel);
      scene.rider.release();
      sound.disarmRunner();
    }
    if (modes::isEntityMode(tr.from) && humanMode) {
      humanMode->snapshotEntityState(modeMachine.parked());
      humanMode->setActive(false);
    }
    if (tr.from == modes::GameplayMode::StripMineSurvey && stripMineMode)
      stripMineMode->detachCallbacks();

    // Smooth camera & Living World Audio handoff (no audio stream clear/pop!).
    if (tr.blendCamera && interactive)
      camBlender.beginTransition(fromPose, tr.blendDurationSec);
    audioHandoff.triggerModeSwitch();
    sound.beginModeHandoff();

    // Cleanly engage target mode.
    switch (tr.to) {
    case modes::GameplayMode::FreeCamera:
      modes::flightFrameFromPose(fromPose, scene.camera);
      break;
    case modes::GameplayMode::CliffRunner:
      modes::flightFrameFromPose(fromPose, scene.camera);
      scene.possess(time);
      sound.prime(scene.rider.runner.state);
      break;
    case modes::GameplayMode::HumanOnFoot:
    case modes::GameplayMode::HumanOnBike: {
      ensureEntityAudio();
      if (!humanMode) {
        Options ho = o;
        ho.shot = "human";
        ho.capture.clear();
        humanMode = std::make_unique<PlanetHumanMode>(scene, ho);
        FlightFrame spawnCam{};
        modes::flightFrameFromPose(fromPose, spawnCam);
        humanMode->spawnAt(spawnCam.radial, spawnCam.heading);
      } else {
        humanMode->setActive(true);
      }
      if (tr.to == modes::GameplayMode::HumanOnBike) {
        if (!humanMode->mountBikeImmediate())
          modeMachine.syncMountState(false, false);
      } else if (humanMode->mounted()) {
        humanMode->dismountBikeImmediate();
      }
      break;
    }
    case modes::GameplayMode::OutpostEditor:
      scene.enterOutpostEditorFrom(
          o.manifest, fromPose, modes::isEntityMode(tr.from) ? 24. : 0.);
      break;
    case modes::GameplayMode::StripMineSurvey:
      if (!stripMineMode) {
        stripMineMode = std::make_unique<PlanetStripMiningMode>(
            scene, o.manifest, false, o.stripMineFlooded, o.stripMineDamBreach,
            o.stripMineWeathering, o.outposts.has_value(), o.stripMineManifest,
            time);
      } else {
        stripMineMode->attachCallbacks();
      }
      stripMineMode->pose();
      break;
    case modes::GameplayMode::Count:
      break;
    }
    if (playtest.active()) {
      playtest.recordEvent("mode_change", currentPlaytestState(0.0),
                           modes::modeName(modeMachine.current()));
    }
  };
  auto arrive = [&] {
    // A landmark visited in creature mode takes the animal there.
    bool ride = scene.creature() && !runnerSite(currentShot) && !creatureSite(currentShot);
    if (modeMachine.current() == modes::GameplayMode::OutpostEditor)
      switchMode(modes::GameplayMode::FreeCamera, false);
    else if (modeMachine.current() == modes::GameplayMode::StripMineSurvey)
      switchMode(modes::GameplayMode::FreeCamera, false);
    else if (modes::isEntityMode(modeMachine.current()) && humanMode) {
      humanMode->visit(currentShot.c_str(), time);
      bookmark = scene.camera.radial;
      lastTitle = -1;
      sound.beginModeHandoff();
      if (playtest.active())
        playtest.recordEvent("teleport", currentPlaytestState(0.0), currentShot);
      return;
    }
    place = scene.visit(currentShot, time);
    if (ride)
      scene.possess(time);
    bookmark = scene.camera.radial;
    queuedZoom = 0;
    lastTitle = -1;
    feel.rest();
    pilot.reset();
    sound.beginModeHandoff();
    if (scene.creature())
      sound.prime(scene.rider.runner.state);
    camBlender.snapTo(scene.currentCameraPose());
    if (playtest.active())
      playtest.recordEvent("teleport", currentPlaytestState(0.0), currentShot);
  };
  auto toggleCreature = [&] {
    switchMode(scene.creature() ? modes::GameplayMode::FreeCamera
                                : modes::GameplayMode::CliffRunner,
               true);
  };
  auto visit = [&](const char *shot) {
    currentShot = shot;
    arrive();
  };
  if (scene.creature()) {
    sound.restart();
    sound.prime(scene.rider.runner.state);
  }
  std::ofstream captureAudio;
  if (capturing) {
    fs::create_directories(o.capture);
    const char *filename = "planet-stereo.f32";
    if (scene.creature())
      filename = "flight-stereo.f32";
    else if (scene.marineLife.mode != marine::Activity::Inactive)
      filename = "marine-stereo.f32";
    captureAudio.exceptions(std::ios::badbit | std::ios::failbit);
    captureAudio.open(o.capture / filename, std::ios::binary);
  }
  auto mixScene = [&](float elapsed) {
    WindMix mix = feel.wind(scene.hasLastView ? scene.listenerAir(time) : scene.air(time));
    auto waterAtEar = scene.listenerWater();
    airframe.speed = 14.f * mix.slipstream;
    airframe.load = .70f + mix.strain;
    airframe.bank = mix.lean;
    airframe.separation = mix.buffet;
    const auto *runner = scene.creature() ? &scene.rider.runner.state : &airframe;
    if (interactive) {
      sound.update(elapsed, mix.ambient, muted, &waterAtEar, runner, &scene.faunaAudio);
    } else if (scene.orbitalStrike && scene.orbitalStrike->active()) {
      auto boundary = [&](std::int64_t i) { return i * 48000 / o.fps; };
      const int count = int(boundary(std::int64_t(frame) + 1) - boundary(frame));
      std::vector<float> mixed(std::size_t(count) * 2);
      sound.render(mixed.data(), count, elapsed, mix.ambient, &waterAtEar,
                   runner, &scene.faunaAudio);
      const auto f = scene.strikeView();
      scene.orbitalStrike->mixOffline(mixed.data(), count, f.eyeD, f.right);
      captureAudio.write(reinterpret_cast<const char *>(mixed.data()),
                         std::streamsize(mixed.size() * sizeof(float)));
    } else {
      sound.writeFrame(captureAudio, frame, o.fps, elapsed, mix.ambient, &waterAtEar,
                       runner, &scene.faunaAudio);
    }
  };
  auto openGraphicsMenu = [&] {
    if (scene.graphicsMenu.open)
      return;
    scene.graphicsMenu.open = true;
    scene.graphicsMenu.hadRelativeMouse =
        interactive && SDL_GetWindowRelativeMouseMode(display.win);
    if (scene.graphicsMenu.hadRelativeMouse)
      SDL_SetWindowRelativeMouseMode(display.win, false);
    humanDrag = false;
    queuedZoom = 0;
    if (!profiling && !scene.gpuProfiler.enabled()) {
      scene.gpuProfiler.setNonBlocking(true);
      scene.gpuProfiler.setRollingCapacity(64);
      scene.gpuProfiler.setEnabled(true);
      scene.telemetrySampler.reset();
    }
  };
  auto closeGraphicsMenu = [&] {
    if (!scene.graphicsMenu.open)
      return;
    scene.graphicsMenu.open = false;
    saveGraphicsSettings();
    if (interactive && scene.graphicsMenu.hadRelativeMouse &&
        modes::isEntityMode(modeMachine.current()))
      SDL_SetWindowRelativeMouseMode(display.win, true);
    scene.graphicsMenu.hadRelativeMouse = false;
    if (!profiling && !scene.gpuTelemetryHud && !playtest.active())
      scene.gpuProfiler.setEnabled(false);
  };
  while (true) {
    human_char::HumanInput humanIn;
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
      if (event.type == SDL_EVENT_QUIT)
        return 0;
      if (playtest.active() && event.type == SDL_EVENT_KEY_DOWN &&
          !event.key.repeat && event.key.key == SDLK_GRAVE) {
        playtest.toggleVoice(scene, currentPlaytestState(0.0));
        continue;
      }
      if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat &&
          event.key.key == SDLK_F10 && !(event.key.mod & SDL_KMOD_SHIFT)) {
        scene.gpuTelemetryHud = !scene.gpuTelemetryHud;
        if (scene.gpuTelemetryHud) {
          if (!profiling && !playtest.active()) {
            scene.gpuProfiler.setNonBlocking(true);
            scene.gpuProfiler.setRollingCapacity(64);
            scene.gpuProfiler.setEnabled(true);
          }
          if (!playtest.active())
            scene.telemetrySampler.reset();
        } else if (!profiling && !scene.graphicsMenu.open && !playtest.active()) {
          scene.gpuProfiler.setEnabled(false);
        }
        lastTitle = -1;
        continue;
      }
      if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat &&
          event.key.key == SDLK_F9) {
        if (scene.graphicsMenu.open)
          closeGraphicsMenu();
        if (scene.photoMode.active) {
          scene.photoMode.exit();
          scene.resetTemporal();
        } else {
          scene.planetTour.stop();
          scene.photoMode.enter(
              scene.camera, scene.currentFov(), time, sunDirection(time),
              currentShot, place ? std::string(place) : currentShot, false);
          scene.resetTemporal();
        }
        if (playtest.active()) {
          playtest.recordEvent("mode_change", currentPlaytestState(0.0),
                               scene.photoMode.active ? "Photo Mode"
                                                      : modes::modeName(modeMachine.current()));
        }
        lastTitle = -1;
        continue;
      }
      if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat &&
          event.key.key == SDLK_F8) {
        if (scene.graphicsMenu.open)
          closeGraphicsMenu();
        if (scene.planetTour.active) {
          scene.planetTour.stop();
        } else {
          if (scene.photoMode.active)
            scene.photoMode.exit();
          scene.planetTour.start(0.0);
          applyTourSample(
              scene.planetTour.evaluate(scene.planetTour.progress(), floorFn));
          scene.resetTemporal();
        }
        if (playtest.active()) {
          playtest.recordEvent("mode_change", currentPlaytestState(0.0),
                               scene.planetTour.active ? "Planet Tour"
                                                       : modes::modeName(modeMachine.current()));
        }
        lastTitle = -1;
        continue;
      }
      // Undersea quick jumps: F12 cycles the six showcase dives and
      // Shift+F1..F6 jump straight to one. Any possessed runner or walker is
      // released first so the camera lands under water instead of snapping
      // back to the shore.
      if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat &&
          (event.key.key == SDLK_F12 ||
           ((event.key.mod & SDL_KMOD_SHIFT) && event.key.key >= SDLK_F1 &&
            event.key.key <= SDLK_F6))) {
        const int count = int(underseaJumps.size());
        underseaCursor = event.key.key == SDLK_F12
                             ? (underseaCursor + 1) % count
                             : int(event.key.key - SDLK_F1);
        if (scene.photoMode.active)
          scene.photoMode.exit();
        scene.planetTour.stop();
        if (modeMachine.current() != modes::GameplayMode::FreeCamera)
          switchMode(modes::GameplayMode::FreeCamera, false);
        if (scene.rider.active())
          scene.rider.release();
        visit(underseaJumps[size_t(underseaCursor)].shot);
        place = underseaJumps[size_t(underseaCursor)].name;
        scene.resetTemporal();
        lastTitle = -1;
        continue;
      }
      if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat &&
          event.key.key == SDLK_ESCAPE) {
        if (scene.photoMode.active) {
          scene.photoMode.exit();
          scene.resetTemporal();
          lastTitle = -1;
          continue;
        }
        if (scene.planetTour.abortOnUserInput()) {
          lastTitle = -1;
          continue;
        }
        if (scene.graphicsMenu.open)
          closeGraphicsMenu();
        else
          openGraphicsMenu();
        lastTitle = -1;
        continue;
      }
      // In-game Graphics Settings overlay handles navigation and live tuning.
      if (scene.graphicsMenu.open) {
        if (event.type == SDL_EVENT_KEY_DOWN) {
          auto k = event.key.key;
          if (k == SDLK_UP || k == SDLK_W) {
            scene.graphicsMenu.moveSelection(-1);
          } else if (k == SDLK_DOWN || k == SDLK_S) {
            scene.graphicsMenu.moveSelection(1);
          } else if (k == SDLK_LEFT || k == SDLK_A || k == SDLK_RIGHT ||
                     k == SDLK_D || k == SDLK_RETURN || k == SDLK_KP_ENTER ||
                     k == SDLK_SPACE) {
            int delta = (k == SDLK_LEFT || k == SDLK_A) ? -1 : 1;
            auto act = scene.graphicsMenu.adjustSelected(scene.graphicsSettings,
                                                         delta);
            if (act.closeRequested) {
              closeGraphicsMenu();
            } else if (act.changed) {
              scene.applyGraphicsSettings(scene.graphicsSettings, false);
              if (act.vsyncChanged)
                applyVSync(scene.graphicsSettings.vsync);
              saveGraphicsSettings();
            }
          }
          lastTitle = -1;
        }
        continue;
      }
      // Cleanly abort Cinematic Planet Tour on any user input (keys, clicks,
      // mouse wheel, or dragged motion).
      if (scene.planetTour.active) {
        bool userInput =
            (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat) ||
            event.type == SDL_EVENT_MOUSE_BUTTON_DOWN ||
            event.type == SDL_EVENT_MOUSE_WHEEL ||
            (event.type == SDL_EVENT_MOUSE_MOTION &&
             (event.motion.state & (SDL_BUTTON_LMASK | SDL_BUTTON_RMASK)));
        if (userInput) {
          scene.planetTour.abortOnUserInput();
          lastTitle = -1;
        }
      }
      // Interactive Photo Mode handles its own camera, optical and shutter inputs.
      if (scene.photoMode.active) {
        auto &pm = scene.photoMode;
        if (event.type == SDL_EVENT_KEY_DOWN) {
          auto k = event.key.key;
          bool fine = (event.key.mod & SDL_KMOD_SHIFT) != 0;
          if (!event.key.repeat && (k == SDLK_SPACE || k == SDLK_RETURN ||
                                    k == SDLK_KP_ENTER)) {
            pm.pendingCapture = true;
          } else if (!event.key.repeat && k == SDLK_G) {
            pm.ruleOfThirds = !pm.ruleOfThirds;
          } else if (!event.key.repeat && k == SDLK_H) {
            pm.hudHidden = !pm.hudHidden;
          } else if (!event.key.repeat && k == SDLK_D) {
            pm.dofEnabled = !pm.dofEnabled;
          } else if (!event.key.repeat && k == SDLK_F) {
            int cw = 0, ch = 0;
            SDL_GetWindowSizeInPixels(display.win, &cw, &ch);
            pm.focusDistanceM = scene.probeCenterFocusDistanceM(cw, ch);
            pm.dofEnabled = true;
          } else if (!event.key.repeat && k == SDLK_R) {
            pm.resetFraming();
            scene.resetTemporal();
          } else if (!event.key.repeat && k == SDLK_0) {
            pm.rollDeg = 0.f;
          } else if (k == SDLK_UP || (k == SDLK_TAB && fine)) {
            pm.selectNext(-1);
          } else if (k == SDLK_DOWN || k == SDLK_TAB) {
            pm.selectNext(1);
          } else if (k == SDLK_LEFT || k == SDLK_MINUS) {
            pm.adjustSelected(-1.f, fine);
          } else if (k == SDLK_RIGHT || k == SDLK_EQUALS) {
            pm.adjustSelected(1.f, fine);
          } else if (k == SDLK_LEFTBRACKET || k == SDLK_Z) {
            pm.rollDeg = photo::clampRollDeg(pm.rollDeg - (fine ? 0.5f : 2.f));
          } else if (k == SDLK_RIGHTBRACKET || k == SDLK_C) {
            pm.rollDeg = photo::clampRollDeg(pm.rollDeg + (fine ? 0.5f : 2.f));
          }
          lastTitle = -1;
          continue;
        }
        if (event.type == SDL_EVENT_MOUSE_MOTION &&
            (event.motion.state & (SDL_BUTTON_LMASK | SDL_BUTTON_RMASK))) {
          pm.drag(event.motion.xrel, event.motion.yrel,
                  (event.motion.state & SDL_BUTTON_RMASK) != 0, floorFn);
          continue;
        }
        if (event.type == SDL_EVENT_MOUSE_WHEEL) {
          double delta = event.wheel.direction == SDL_MOUSEWHEEL_FLIPPED
                             ? -event.wheel.y
                             : event.wheel.y;
          bool zoomFocal = (SDL_GetModState() & SDL_KMOD_SHIFT) != 0;
          pm.dolly(delta, zoomFocal, floorFn);
          continue;
        }
        continue;
      }
      if (interactive && event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat) {
        const auto k = event.key.key;
        const bool shift = (event.key.mod & SDL_KMOD_SHIFT) != 0;
        if (k == SDLK_F6) {
          switchMode(modeMachine.current() == modes::GameplayMode::OutpostEditor
                         ? modeMachine.returnMode()
                         : modes::GameplayMode::OutpostEditor,
                     true);
          continue;
        }
        if (k == SDLK_TAB && !sculpting) {
          auto next = modeMachine.current() == modes::GameplayMode::FreeCamera
                          ? modes::GameplayMode::HumanOnFoot
                      : modes::isEntityMode(modeMachine.current())
                          ? modes::GameplayMode::CliffRunner
                      : modeMachine.current() == modes::GameplayMode::CliffRunner
                          ? modes::GameplayMode::FreeCamera
                          : modeMachine.returnMode();
          if (next == modes::GameplayMode::HumanOnFoot && !humanMode &&
              !PlanetHumanMode::hasPlayerAsset(o))
            next = modes::GameplayMode::CliffRunner;
          switchMode(next, true);
          continue;
        }
        if (shift && k >= SDLK_1 && k <= SDLK_6) {
          constexpr std::array<modes::GameplayMode, 6> slots{
              modes::GameplayMode::FreeCamera,
              modes::GameplayMode::HumanOnFoot,
              modes::GameplayMode::HumanOnBike,
              modes::GameplayMode::CliffRunner,
              modes::GameplayMode::OutpostEditor,
              modes::GameplayMode::StripMineSurvey};
          switchMode(slots[size_t(k - SDLK_1)], true);
          continue;
        }
        if (k == SDLK_H) {
          scene.showModeHud = !scene.showModeHud;
          if (stripMineMode &&
              modeMachine.current() == modes::GameplayMode::StripMineSurvey)
            stripMineMode->setHudVisible(scene.showModeHud);
          continue;
        }
      }
      if (interactive && modes::isEntityMode(modeMachine.current()) && humanMode) {
        if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat) {
          auto k = event.key.key;
          if (k == SDLK_C) {
            toggleCreature();
            continue;
          }
          if (k == SDLK_F) {
            scene.orbitalKey(event.key.mod & SDL_KMOD_SHIFT);
            continue;
          }
          if (k == SDLK_M) {
            muted = !muted;
            lastTitle = -1;
            continue;
          }
          if (k == SDLK_O) {
            humanMode->cycleOutfit();
            lastTitle = -1;
            continue;
          }
          if (k == SDLK_P) {
            humanMode->cyclePreset();
            lastTitle = -1;
            continue;
          }
          humanIn.jumpPressed |= k == SDLK_SPACE;
          humanIn.interactPressed |= k == SDLK_E;
          humanIn.togglePerspectivePressed |= k == SDLK_V;
          humanIn.walkToggle |= k == SDLK_LALT;
          humanIn.reset |= k == SDLK_R;
        } else if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN &&
                   event.button.button == SDL_BUTTON_LEFT) {
          humanDrag = true;
          humanMouseTravel = 0.f;
        } else if (event.type == SDL_EVENT_MOUSE_BUTTON_UP &&
                   event.button.button == SDL_BUTTON_LEFT) {
          if (humanDrag && humanMouseTravel < 4.f)
            SDL_SetWindowRelativeMouseMode(
                display.win, !SDL_GetWindowRelativeMouseMode(display.win));
          humanDrag = false;
        } else if (event.type == SDL_EVENT_MOUSE_MOTION) {
          if (humanDrag)
            humanMouseTravel +=
                std::abs(event.motion.xrel) + std::abs(event.motion.yrel);
          if (humanDrag || SDL_GetWindowRelativeMouseMode(display.win) ||
              (event.motion.state & SDL_BUTTON_RMASK)) {
            humanIn.lookYawDelta -= event.motion.xrel * .003f;
            humanIn.lookPitchDelta -= event.motion.yrel * .003f;
          }
        } else if (event.type == SDL_EVENT_WINDOW_FOCUS_LOST) {
          humanDrag = false;
        }
        continue;
      }
      if (interactive &&
          modeMachine.current() == modes::GameplayMode::StripMineSurvey &&
          stripMineMode) {
        if (event.type == SDL_EVENT_MOUSE_MOTION &&
            (event.motion.state & SDL_BUTTON_RMASK)) {
          stripLookDx += event.motion.xrel;
          stripLookDy += event.motion.yrel;
          continue;
        }
        if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat) {
          switch (event.key.key) {
          case SDLK_C:
            stripMineMode->changeCamera();
            lastTitle = -1;
            continue;
          case SDLK_P:
            stripMineMode->togglePump();
            lastTitle = -1;
            continue;
          case SDLK_B:
            stripMineMode->cycleBenches();
            lastTitle = -1;
            continue;
          case SDLK_K:
            stripMineMode->cycleDamState();
            lastTitle = -1;
            continue;
          case SDLK_T:
            stripMineMode->cycleWeathering();
            lastTitle = -1;
            continue;
          case SDLK_M:
            muted = !muted;
            lastTitle = -1;
            continue;
          case SDLK_U:
            stripMineMode->saveState(o.stripMineManifest.empty()
                                         ? fs::path("strip-mine-state.json")
                                         : o.stripMineManifest);
            continue;
          case SDLK_R:
            stripMineMode->pose();
            continue;
          default:
            break;
          }
        }
        continue;
      }
      if (scene.outpostEditorActive && scene.outpostEditor && !scene.creature() &&
          !sculpting) {
        auto &editor = *scene.outpostEditor;
        auto groundFn = [&](Axis d) { return double(scene.floorAt(d.render())); };
        auto screenRay = [&](float mx, float my, Axis &outOrigin, Axis &outDir) -> bool {
          int w, h;
          SDL_GetWindowSize(display.win, &w, &h);
          if (w <= 0 || h <= 0)
            return false;
          outOrigin = scene.camera.radial * (radius + scene.camera.altitude);
          outDir = outpost::cameraRay(scene.camera, 2. * mx / w - 1.,
                                      1. - 2. * my / h, double(w) / h, 1.0);
          return true;
        };
        std::string error;
        bool handled = false;
        if (event.type == SDL_EVENT_MOUSE_WHEEL) {
          double delta = event.wheel.direction == SDL_MOUSEWHEEL_FLIPPED
                             ? -event.wheel.y
                             : event.wheel.y;
          scene.outpostCamera.zoom(delta);
          handled = true;
        } else if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN &&
                   event.button.button == SDL_BUTTON_LEFT) {
          Axis r0{}, rd{};
          if (screenRay(event.button.x, event.button.y, r0, rd)) {
            auto gizmo = scene.currentGizmoFrame(r0);
            auto hitAxis = gizmo ? outpost::hitTestGizmo(r0, rd, *gizmo,
                                                         scene.outpostGizmoMode)
                                 : outpost::GizmoAxis::None;
            if (hitAxis != outpost::GizmoAxis::None && gizmo) {
              if (auto rec = editor.findRecord(selectedOutpost)) {
                outpost::Pose startPose{};
                std::visit([&](const auto &item) { startPose = item.pose; }, *rec);
                scene.outpostDrag = outpost::beginGizmoDrag(
                    hitAxis, selectedOutpost, startPose, *gizmo, r0, rd);
              }
            } else if (SDL_GetModState() & SDL_KMOD_SHIFT) {
              int w, h;
              SDL_GetWindowSize(display.win, &w, &h);
              if (auto hit = scene.pickOutpost(2. * event.button.x / w - 1.,
                                               1. - 2. * event.button.y / h,
                                               double(w) / h)) {
                scene.placePresetOutpost(*hit, error);
              }
            } else {
              // Select placed 3D structure first, then fallback to ground footprint ellipse.
              double hitDist = 0.;
              if (auto sid = scene.outpostStructures.pickStructure(r0, rd, hitDist)) {
                selectedOutpost = *sid;
              } else {
                int w, h;
                SDL_GetWindowSize(display.win, &w, &h);
                if (auto hit = scene.pickOutpost(2. * event.button.x / w - 1.,
                                                 1. - 2. * event.button.y / h,
                                                 double(w) / h)) {
                  if (auto overlay = scene.outpostOverlay()) {
                    bool found = false;
                    for (auto it = overlay->footprints.rbegin();
                         it != overlay->footprints.rend(); ++it) {
                      if (outpost::intersectsFoundation(*it, hit->direction, 0.)) {
                        selectedOutpost = it->id;
                        found = true;
                        break;
                      }
                    }
                    if (!found)
                      selectedOutpost.clear();
                  }
                }
              }
            }
          }
          handled = true;
        } else if (event.type == SDL_EVENT_MOUSE_BUTTON_UP &&
                   event.button.button == SDL_BUTTON_LEFT) {
          if (scene.outpostDrag.active) {
            scene.outpostDrag = {};
            handled = true;
          }
        } else if (event.type == SDL_EVENT_MOUSE_MOTION) {
          if (scene.outpostDrag.active &&
              (event.motion.state & SDL_BUTTON_LMASK)) {
            Axis r0{}, rd{};
            if (screenRay(event.motion.x, event.motion.y, r0, rd)) {
              outpost::Pose nextPose =
                  outpost::evaluateGizmoDrag(scene.outpostDrag, r0, rd, groundFn);
              editor.setPose(scene.outpostDrag.targetId, nextPose, error, true);
            }
            handled = true;
          } else if (event.motion.state & SDL_BUTTON_RMASK) {
            scene.outpostCamera.orbit(event.motion.xrel, event.motion.yrel);
            handled = true;
          } else if (event.motion.state & SDL_BUTTON_MMASK) {
            double panScale = scene.outpostCamera.distance * 0.0022;
            scene.outpostCamera.pan(event.motion.yrel * panScale,
                                    -event.motion.xrel * panScale, groundFn);
            handled = true;
          } else if (!(event.motion.state & (SDL_BUTTON_LMASK | SDL_BUTTON_RMASK))) {
            Axis r0{}, rd{};
            if (screenRay(event.motion.x, event.motion.y, r0, rd)) {
              auto gizmo = scene.currentGizmoFrame(r0);
              scene.outpostHoveredAxis =
                  gizmo ? outpost::hitTestGizmo(r0, rd, *gizmo,
                                                scene.outpostGizmoMode)
                        : outpost::GizmoAxis::None;
            }
          }
        } else if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat) {
          auto k = event.key.key;
          bool ctrl = (event.key.mod & SDL_KMOD_CTRL) != 0;
          bool shift = (event.key.mod & SDL_KMOD_SHIFT) != 0;
          handled = true;
          if (ctrl && k == SDLK_Z) {
            if (shift) editor.redo(error);
            else editor.undo(error);
          } else if (k == SDLK_G) {
            scene.outpostGizmoMode = outpost::GizmoMode::Translate;
          } else if (k == SDLK_R) {
            if (shift && !selectedOutpost.empty()) {
              if (auto rec = editor.findRecord(selectedOutpost)) {
                double heading = 0.;
                std::visit([&](const auto &item) { heading = item.pose.headingDeg; }, *rec);
                editor.rotate(selectedOutpost, heading + 15., error);
              }
            } else {
              scene.outpostGizmoMode = outpost::GizmoMode::Rotate;
            }
          } else if (k == SDLK_N && !selectedOutpost.empty()) {
            if (auto rec = editor.findRecord(selectedOutpost)) {
              if (std::holds_alternative<outpost::Structure>(*rec)) {
                const auto &st = std::get<outpost::Structure>(*rec);
                editor.setSnapNormal(selectedOutpost, !st.snapNormal, error);
                editor.setAltitudeOffset(selectedOutpost, 0., error);
              } else {
                editor.setAltitudeOffset(selectedOutpost, 0., error);
              }
            }
          } else if (k == SDLK_D && !selectedOutpost.empty()) {
            std::string copyId = editor.uniqueId(selectedOutpost + "-copy");
            if (editor.duplicate(selectedOutpost, copyId, 12., error))
              selectedOutpost = copyId;
          } else if (k == SDLK_DELETE || k == SDLK_BACKSPACE) {
            if (!selectedOutpost.empty() && editor.remove(selectedOutpost, error))
              selectedOutpost.clear();
          } else if (k == SDLK_S) {
            fs::path target = o.outpostPath.empty() ? fs::path("outpost-layout.json")
                                                    : o.outpostPath;
            if (outpost::save(target, editor.manifest(), error))
              std::cerr << "Outpost manifest saved: " << target << '\n';
          } else if (k == SDLK_F && !selectedOutpost.empty()) {
            scene.focusSelectedOutpost(false);
          } else if (k >= SDLK_1 && k <= SDLK_6) {
            scene.outpostPlaceKind = int(k - SDLK_1);
          } else {
            handled = false;
          }
        }
        if (handled) {
          if (!error.empty())
            std::cerr << "Outpost editor: " << error << '\n';
          lastTitle = -1;
          continue;
        }
      }
      if (scene.outpostEditor && !scene.creature() && !sculpting &&
          (SDL_GetModState() & SDL_KMOD_CTRL)) {
        std::string error;
        bool handled = true;
        if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN && event.button.button == SDL_BUTTON_LEFT) {
          int w, h;
          SDL_GetWindowSize(display.win, &w, &h);
          if (w > 0 && h > 0) {
            auto hit = scene.pickOutpost(2.*event.button.x/w-1., 1.-2.*event.button.y/h, double(w)/h);
            if (hit) scene.clickOutpost(*hit, SDL_GetModState() & SDL_KMOD_SHIFT, selectedOutpost, error);
          }
        } else if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat) {
          auto &editor = *scene.outpostEditor;
          switch (event.key.key) {
          case SDLK_Z:
            if (event.key.mod & SDL_KMOD_SHIFT) editor.redo(error);
            else editor.undo(error);
            break;
          case SDLK_S: outpost::save(o.outpostPath, editor.manifest(), error); break;
          case SDLK_DELETE: editor.remove(selectedOutpost, error); break;
          case SDLK_R:
            if (auto overlay = scene.outpostOverlay())
              for (const auto &p : overlay->footprints)
                if (p.id == selectedOutpost) {
                  editor.rotate(selectedOutpost, p.pose.headingDeg + 15., error);
                  break;
                }
            break;
          default: handled = false;
          }
        } else handled = false;
        if (handled) {
          if (!error.empty()) std::cerr << "Outpost editor: " << error << '\n';
          lastTitle = -1;
          continue;
        }
      }
      if (!scene.creature() && event.type == SDL_EVENT_KEY_DOWN &&
          !event.key.repeat) {
        auto k = event.key.key;
        if (k == SDLK_V) {
          sculpting = !sculpting;
          lastTitle = -1;
          continue;
        }
        if (sculpting) {
          if (k == SDLK_TAB || k == SDLK_N)
            tool = (tool + 1) % 5;
          else if (k == SDLK_LEFTBRACKET || k == SDLK_RIGHTBRACKET)
            brush = std::clamp(brush + (k == SDLK_RIGHTBRACKET ? .5 : -.5), 1.5,
                               18.);
          else if (k == SDLK_Z) {
            if (event.key.mod & SDL_KMOD_SHIFT)
              scene.voxels.clearLocal(
                  scene.camera.radial * (radius + scene.camera.altitude), 250);
            else
              scene.voxels.undo();
            scene.saveTerrain();
            scene.resetTemporal();
          }
          lastTitle = -1;
        }
      }
      if (sculpting && !scene.creature()) {
        if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN &&
            event.button.button == SDL_BUTTON_LEFT) {
          stroke(event.button.x, event.button.y);
          continue;
        }
        if (event.type == SDL_EVENT_MOUSE_MOTION &&
            (event.motion.state & SDL_BUTTON_LMASK)) {
          if (SDL_GetTicks() - lastStroke >= 100)
            stroke(event.motion.x, event.motion.y);
          continue;
        }
      }
      if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat && event.key.key == SDLK_F11) {
        scene.prototypes.cycle();
        continue;
      }
      if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat &&
          event.key.key == SDLK_F10 && (event.key.mod & SDL_KMOD_SHIFT)) {
        using Mode = ::creature::OverlayMode;
        if (scene.prototypes.active()) scene.possess(time);
        else if (scene.rider.active()) scene.rider.release();
        else scene.prototypes.spawnInFront(scene.rider, scene.camera, time);
        if (scene.prototypes.overlay == Mode::Off) scene.prototypes.overlay = Mode::On;
        scene.resetTemporal();
        continue;
      }
      if(event.type==SDL_EVENT_KEY_DOWN && !event.key.repeat && event.key.key==SDLK_K) {
        scene.skeletonDebug=!scene.skeletonDebug;
        if (scene.rider.active())
          scene.prototypes.overlay = scene.skeletonDebug
                                         ? ::creature::OverlayMode::On
                                         : ::creature::OverlayMode::Off;
        scene.resetTemporal(); continue;
      }
      if (interactive && !sculpting && event.type == SDL_EVENT_KEY_DOWN &&
          !event.key.repeat && event.key.key == SDLK_F) {
        scene.orbitalKey(event.key.mod & SDL_KMOD_SHIFT);
        continue;
      }
      // Creature mode takes its own keys, mouse and gamepad first.
      switch (pilot.handle(event, scene.rider)) {
      case RunnerPilot::Toggle:
        toggleCreature();
        continue;
      case RunnerPilot::Arrive:
        arrive();
        continue;
      case RunnerPilot::Taken:
        if (event.type == SDL_EVENT_KEY_DOWN &&
            (event.key.key == SDLK_N || event.key.key == SDLK_V))
          lastTitle = -1;
        continue;
      case RunnerPilot::Passed:
        break;
      }
      if (event.type == SDL_EVENT_KEY_DOWN && !event.key.repeat) {
        auto k = event.key.key;
        if (k >= SDLK_F1 && k <= SDLK_F5)
          visit(destinations[k - SDLK_F1].shot);
        else if (k == SDLK_F7)
          visit(flora::proofViews[0].shot);
        else if (k >= SDLK_1 && k <= SDLK_9) {
          constexpr const char *shots[]{
              "world",      "world-basin",  "world-falls",
              "world-cave", "world-plains", "world-headwaters",
              "world-lake", "world-gate",   "world-ice"};
          visit(shots[k - SDLK_1]);
        } else if (k == SDLK_R) {
          arrive();
        } else if (k == SDLK_O && !scene.marineLife.vessel()) {
          overlay = (overlay + 1) % 6;
          scene.setOverlay(overlay);
          scene.resetTemporal();
          lastTitle = -1;
        } else if (k == SDLK_T) {
          rate = (rate + 1) % rates.size();
          lastTitle = -1;
        } else if (k == SDLK_H) {
          auto cfg = scene.extremeWeatherConfig();
          int next = (int(cfg.kind) + 1) % 4;
          cfg.kind = static_cast<extreme_weather::Kind>(next);
          cfg.intensity = next == 0 ? 0.f : .85f;
          scene.setExtremeWeather(cfg);
          scene.resetTemporal();
          lastTitle = -1;
        } else if (k == SDLK_G || k == SDLK_B || k == SDLK_X || k == SDLK_M) {
          // E and Q already climb and descend, so exposure takes X.
          if (k == SDLK_G) {
            scene.post.temporalOn ^= true;
            scene.resetTemporal();
          } else if (k == SDLK_B)
            scene.post.bloomOn ^= true;
          else if (k == SDLK_X)
            scene.post.autoExposureOn ^= true;
          else
            muted ^= true;
          lastTitle = -1;
        } else if (k == SDLK_SPACE) {
          float x, y;
          SDL_GetMouseState(&x, &y);
          splash(x, y);
        }
      }
      if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN &&
          event.button.button == SDL_BUTTON_RIGHT)
        pressTravel = 0;
      if (event.type == SDL_EVENT_MOUSE_BUTTON_UP &&
          event.button.button == SDL_BUTTON_RIGHT && pressTravel < 4)
        splash(event.button.x, event.button.y);
      if (event.type == SDL_EVENT_MOUSE_MOTION)
        pressTravel += std::abs(event.motion.xrel) + std::abs(event.motion.yrel);
      if (event.type == SDL_EVENT_MOUSE_MOTION &&
          (event.motion.state & (SDL_BUTTON_LMASK | SDL_BUTTON_RMASK)))
        turned += scene.drag(event.motion.xrel, event.motion.yrel,
                             event.motion.state & SDL_BUTTON_RMASK);
      if (event.type == SDL_EVENT_MOUSE_WHEEL) {
        double delta = event.wheel.direction == SDL_MOUSEWHEEL_FLIPPED
                           ? -event.wheel.y
                           : event.wheel.y;
        queuedZoom = std::clamp(queuedZoom - delta * .34, -15., 15.);
      }
    }
    Uint64 now = SDL_GetTicksNS();
    const double wallDt = std::max(0.0, (now - last) * 1e-9);
    double dt = std::min(.10, wallDt);
    last = now;
    if (playtest.active())
      playtest.syncHud(scene, wallDt);
    if (interactive) {
      if (dt > 1e-5)
        scene.graphicsMenu.updateFrameTiming(dt * 1000.0);
      auto keys = SDL_GetKeyboardState(nullptr);
      if (scene.graphicsMenu.open) {
        scene.feel = {};
        turned = 0;
        queuedZoom = 0;
        scene.water.listen(audible && !muted);
        time += dt * rates[rate];
      } else {
      if (scene.marineLife.vessel()) {
        auto &c = scene.marineLife.controls;
        c.rudder = double(keys[SDL_SCANCODE_L]) - keys[SDL_SCANCODE_J];
        c.planes = .55 * (double(keys[SDL_SCANCODE_I]) - keys[SDL_SCANCODE_K]);
        c.ballast = std::clamp(c.ballast + dt * (double(keys[SDL_SCANCODE_O]) -
                                                 keys[SDL_SCANCODE_U]),
                               -1., 1.);
        c.trim = .65 * c.planes;
      }
      if (keys[SDL_SCANCODE_P] && !scene.marineLife.vessel() &&
          scene.marineLife.mode != marine::Activity::Mining &&
          scene.camera.altitude < 0. && scene.clearance() < 4.) {
        scene.marineLife.start(
            marine::Activity::Mining, scene.camera.radial, scene.camera.heading,
            time,
            [&scene](Axis p) {
              return scene.voxels.sampleColumn(p, scene.camera.altitude).floor;
            },
            false);
      }
      scene.marineLife.pump = keys[SDL_SCANCODE_P];
      double scroll = queuedZoom * (1. - std::exp(-12. * dt));
      queuedZoom -= scroll;
      if (std::abs(queuedZoom) < .0001)
        queuedZoom = 0;
      double speed = keys[SDL_SCANCODE_LCTRL]    ? .12
                     : keys[SDL_SCANCODE_LSHIFT] ? 9.
                                                 : 1.;
      FlightInput stick{double(keys[SDL_SCANCODE_W]) - keys[SDL_SCANCODE_S],
                        double(keys[SDL_SCANCODE_D]) - keys[SDL_SCANCODE_A],
                        double(keys[SDL_SCANCODE_E]) - keys[SDL_SCANCODE_Q],
                        speed};
      if (scene.photoMode.active) {
        auto &pm = scene.photoMode;
        double fwd = double(keys[SDL_SCANCODE_W]) - keys[SDL_SCANCODE_S];
        double side = double(keys[SDL_SCANCODE_D]) - keys[SDL_SCANCODE_A];
        double climb = double(keys[SDL_SCANCODE_E]) - keys[SDL_SCANCODE_Q];
        pm.pan(fwd, side, climb, dt, keys[SDL_SCANCODE_LSHIFT] != 0, floorFn);
        if (pm.saveBannerRemainingSec > 0.0)
          pm.saveBannerRemainingSec = std::max(0.0, pm.saveBannerRemainingSec - dt);
        scene.camera = pm.camera;
        scene.feel = {};
        turned = 0;
        time = pm.frozenTime;
      } else if (scene.planetTour.active) {
        applyTourSample(scene.planetTour.step(dt, floorFn));
        place = scene.lastTourSample.vistaName;
        scene.feel = {};
        turned = 0;
        scene.water.listen(audible && !muted);
        time += dt * rates[rate];
      } else {
        if (modes::isEntityMode(modeMachine.current()) && humanMode) {
          const float hdt = float(std::min(0.05, dt));
          auto drive = readBikeControls(cliff_flight::Controls{}, hdt, humanMode->bike.speed);
          drive.leanBias = 0.f;
          humanIn.moveForward = float(keys[SDL_SCANCODE_W]) - float(keys[SDL_SCANCODE_S]);
          humanIn.moveRight = float(keys[SDL_SCANCODE_D]) - float(keys[SDL_SCANCODE_A]);
          humanIn.sprint = keys[SDL_SCANCODE_LSHIFT];
          humanIn.crouch = keys[SDL_SCANCODE_C] || keys[SDL_SCANCODE_LCTRL];
          humanIn.aimHeld = (SDL_GetMouseState(nullptr, nullptr) & SDL_BUTTON_RMASK) != 0;
          humanMode->step(hdt, humanIn, drive);
          auto mt = modeMachine.syncMountState(humanMode->mounted(), false);
          if (mt.changed) {
            audioHandoff.triggerModeSwitch();
            sound.beginModeHandoff();
            lastTitle = -1;
            if (playtest.active()) {
              playtest.recordEvent("mode_change", currentPlaytestState(0.0),
                                   modes::modeName(modeMachine.current()));
            }
          }
          scene.feel = {};
        } else if (modeMachine.current() == modes::GameplayMode::StripMineSurvey &&
                   stripMineMode) {
          stripMineMode->navigate(dt, keys, stripLookDx, stripLookDy);
          stripLookDx = stripLookDy = 0.f;
          stripMineMode->advance(dt);
          scene.feel = {};
        } else if (scene.outpostEditorActive && !scene.creature()) {
          double panSpeed = std::max(4., scene.outpostCamera.distance * 0.85) *
                            (keys[SDL_SCANCODE_LSHIFT] ? 2.5 : 1.0) * dt;
          double fwd = double(keys[SDL_SCANCODE_UP]) - keys[SDL_SCANCODE_DOWN];
          double side = double(keys[SDL_SCANCODE_RIGHT]) - keys[SDL_SCANCODE_LEFT];
          auto groundFn = [&](Axis d) { return double(scene.floorAt(d.render())); };
          if (fwd != 0. || side != 0.)
            scene.outpostCamera.pan(fwd * panSpeed, side * panSpeed, groundFn);
          if (keys[SDL_SCANCODE_E] || keys[SDL_SCANCODE_Q]) {
            double zDir = double(keys[SDL_SCANCODE_Q]) - keys[SDL_SCANCODE_E];
            scene.outpostCamera.zoom(zDir * 4.5 * dt);
          }
          scene.outpostCamera.step(dt, groundFn, scene.camera);
          scene.feel = {};
        } else {
          if (scene.creature()) {
            // The keys fly the animal and the free camera rests.
            pilot.fly(scene.rider, dt, time);
            stick = {};
            scroll = 0;
          }
          scene.move(feel.drive(stick, dt), dt, scroll);
          Air air = scene.air(time);
          scene.feel = feel.view(dt, dt > 1e-4 ? turned / dt : 0.,
                                 scene.camera.altitude, scene.clearance(), air);
          pilot.settle(scene.feel, scene.creature(), dt);
        }
        scene.stepOrbitalStrike(dt, keys[SDL_SCANCODE_F] && !sculpting && !scene.outpostEditorActive, muted, interactive);
        turned = 0;
        scene.water.listen(audible && !muted);
        time += dt * rates[rate];
      }
      }
      double wall = now * 1e-9;
      if (lastTitle < 0 || wall - lastTitle >= .5) {
        auto state = [](bool on) { return on ? "on" : "off"; };
        std::ostringstream title;
        title << scene.location(place, bookmark) << "  |  " << std::fixed
              << std::setprecision(1) << scene.camera.altitude / 1000.
              << " km  |  " << rates[rate] << "× time  |  G TAA "
              << state(scene.post.temporalOn) << "   B bloom "
              << state(scene.post.bloomOn) << "   X auto-exposure "
              << state(scene.post.autoExposureOn);
        if (audible)
          title << "   M sound " << state(!muted);
        title << "  |  Wheel zoom   WASD fly   C Cliff Runner   F1 orbit  "
                 " F2–F6 regions   F7 canopy   F8 tour   F9 photo   F10 GPU   1–9 Brackwater   T time  "
                 " Right-click / Space splash";
        if (scene.creature()) {
          title.str({});
          title << scene.location(place, bookmark) << "  |  "
                << scene.rider.status();
        }
        if (!scene.creature()) {
          if (sculpting)
            title << "  |  Voxel Sculpt  " << tools[tool] << "  " << brush
                  << " m";
          else
            title << "  |  V sculpt";
        }
        constexpr std::array<const char *, 6> labels{
            "Off",
            "Temperature (10 °C contours)",
            "Moisture / snowpack (m)",
            "Biomass / phenology",
            "Fauna / migration",
            "Trophic hotspots"};
        title << "  |  Day " << 1 + int(dayOfYear(time)) << " / 120  "
              << seasonName(time) << "  |  O " << labels[overlay];
        if (overlay >= 4) {
          auto &f = scene.faunaStats();
          title << "  |  " << f.liveCohorts << " cohorts  " << f.totalPrey
                << " grazers  " << f.predators << " predators  " << f.births
                << " births  " << f.predationKills << " kills";
        }
        if (scene.marineLife.vessel()) {
          auto &h = scene.marineLife.hull;
          title << "  |  " << h.pressure / 1.e6 << " MPa gauge / "
                << h.rating / 1.e6 << " MPa rating"
                << (h.overstressed() ? "  HULL OVERLOAD" : "")
                << "  J/L rudder  I/K planes  U/O ballast";
        }
        title << "  |  F orbital strike   Shift+F " << mining::tools[scene.strikePower].name;
        if (modes::isEntityMode(modeMachine.current()) && humanMode) {
          title.str({});
          title << humanMode->status() << "  |  F6 Outpost  Tab Cycle Modes";
        } else if (modeMachine.current() == modes::GameplayMode::StripMineSurvey) {
          title.str({});
          title << modes::formatUnifiedWindowTitle(scene.modeHud, scene.location(place, bookmark));
        } else if (scene.outpostEditorActive && scene.outpostEditor && !sculpting && !scene.creature()) {
          constexpr const char *presets[]{"Hab+Pad", "Tower", "Wall", "FlattenPad", "GradeRamp", "CarveTrench"};
          title.str({});
          title << "Outpost Editor ["
                << (scene.outpostGizmoMode == outpost::GizmoMode::Translate ? "Translate" : "Rotate")
                << "]  |  Dist ";
          if (scene.outpostCamera.distance >= 1000.)
            title << std::fixed << std::setprecision(1) << scene.outpostCamera.distance / 1000. << " km";
          else
            title << std::fixed << std::setprecision(1) << scene.outpostCamera.distance << " m";
          title << "  |  Sel: " << (selectedOutpost.empty() ? "none" : selectedOutpost)
                << "  |  Preset [" << (scene.outpostPlaceKind + 1) << "] " << presets[scene.outpostPlaceKind]
                << "  |  G Move  R Rotate  N SnapNormal  D Dup  Del Remove  S Save  Shift+Click Place  F6 Exit";
        } else if (scene.outpostEditor && !sculpting && !scene.creature()) {
          title << "  |  F6 Outpost Editor  (" << (selectedOutpost.empty() ? "ready" : selectedOutpost) << ")";
        }
        SDL_SetWindowTitle(display.win, title.str().c_str());
        lastTitle = wall;
      }
    } else {
      time = scene.photoMode.active
                 ? scene.photoMode.frozenTime
                 : (currentShot == "weather-lod" ? epoch : epoch + double(frame) / o.fps);
    }
    int w, h;
    SDL_GetWindowSizeInPixels(display.win, &w, &h);
    if (w <= 0 || h <= 0) {
      SDL_Delay(20);
      continue;
    }
    if (interactive) {
      auto groundFn = [&](Axis dir) { return double(scene.floorAt(dir.render())); };
      std::optional<RenderFrame> overrideCam;
      modes::ModeCameraPose targetPose;
      if (modes::isEntityMode(modeMachine.current()) && humanMode) {
        RenderFrame rf = humanMode->pose();
        targetPose = modes::fromRenderFrame(rf);
        auto blended = camBlender.evaluate(targetPose, dt, groundFn);
        modes::applyToRenderFrame(blended, rf);
        overrideCam = rf;
        scene.modeHud = modes::buildModeHud(humanMode->hudInputs());
      } else {
        if (scene.creature())
          scene.rider.follow(scene.camera, scene.feel);
        targetPose = modes::poseFromFlightFrame(
            scene.camera, scene.fov() + float(scene.feel.widen),
            scene.creature() ? scene.rider.nearPlane() : 0.20f, scene.feel.roll);
        auto blended = camBlender.evaluate(targetPose, dt, groundFn);
        if (camBlender.active()) {
          RenderFrame rf{};
          modes::applyToRenderFrame(blended, rf);
          overrideCam = rf;
        }
        modes::ModeHudInputs hi;
        hi.mode = modeMachine.current();
        if (hi.mode == modes::GameplayMode::CliffRunner) {
          using Contact = cliff_flight::Contact;
          const auto c = scene.rider.runner.state.contact;
          hi.runnerState = c == Contact::Air ? "GLIDE"
                         : c == Contact::Bark ? "CLIMB"
                         : c == Contact::Water ? "WATER"
                         : "GROUND";
        } else if (hi.mode == modes::GameplayMode::OutpostEditor) {
          hi.gizmoRotate = scene.outpostGizmoMode == outpost::GizmoMode::Rotate;
          hi.orbitDistanceM = scene.outpostCamera.distance;
        } else if (hi.mode == modes::GameplayMode::StripMineSurvey && stripMineMode) {
          hi = stripMineMode->hudInputs();
        }
        scene.modeHud = modes::buildModeHud(hi);
      }
      const auto cpuDrawStart = std::chrono::steady_clock::now();
      scene.draw(w, h, time, dt, overrideCam ? &*overrideCam : nullptr);
      const double drawCpuMs = std::chrono::duration<double, std::milli>(
                                   std::chrono::steady_clock::now() - cpuDrawStart)
                                   .count();
      if (playtest.active()) {
        double spd = playtest.estimateCameraSpeed(
            scene, wallDt, overrideCam ? &*overrideCam : nullptr);
        if (scene.creature())
          spd = double(scene.rider.runner.state.speed);
        else if (modes::isEntityMode(modeMachine.current()) && humanMode) {
          const auto &hv = humanMode->human.velocity;
          spd = humanMode->mounted()
                    ? double(std::abs(humanMode->bike.speed))
                    : std::sqrt(double(dot(hv, hv)));
        }
        auto fm = scene.buildPlaytestFrameMetrics(drawCpuMs, wallDt);
        auto st = currentPlaytestState(spd, overrideCam ? &*overrideCam : nullptr);
        playtest.recordFrame(fm, st);
      }
      auto activePose = overrideCam ? modes::fromRenderFrame(*overrideCam)
                                    : scene.currentCameraPose();
      auto waterNow = scene.listenerWater();
      audioHandoff.update(
          activePose, modeMachine.current(),
          double(scene.floorAt(normalized(activePose.eyeD).render())),
          waterNow.seaDepth, dt, muted);
      if (entityAudioOpened && humanMode) {
        humanSound.update(humanMode->human.audio, audioHandoff.humanFoleyGain());
        bikeSound.update(humanMode->bike.audioTelemetry(),
                         audioHandoff.bikeEngineGain());
      }
      if (audible)
        mixScene(float((now - started) * 1e-9));
    } else {
      if (scene.planetTour.active) {
        double u = o.tourProgress.has_value()
                       ? std::clamp(*o.tourProgress + double(frame) / (std::max(1, o.fps) * 120.0), 0.0, 1.0)
                       : (o.frames > 1 ? double(frame) / double(o.frames - 1) : 0.0);
        applyTourSample(scene.planetTour.evaluate(u, floorFn));
      }
      if (currentShot == "tide-seam")
        scene.placeGateCamera(currentShot, double(frame) / std::max(1, o.frames - 1));
      if (scene.prototypes.replayActive()) {
        scene.prototypes.applyReplay(scene.rider, time);
        scene.rider.follow(scene.camera, scene.feel);
      } else {
        scene.rider.advance(time);
      }
      if (captureAudio.is_open())
        scene.water.listen(true);
      // The first captured frame should already be a settled image.
      if (currentShot == "weather-lod")
        scene.weatherTravel(frame, w, h, time);
      else if (frame == 0) {
        if (scene.gpuTelemetryHud || scene.graphicsMenu.open) {
          // Settle cold terrain/shader/tile baking BEFORE profiling, then run
          // steady-state non-stalling GL_TIMESTAMP ring frames so the overlay
          // reflects real live per-pass GPU performance.
          scene.warmup(w, h, time, 10);
          glFinish();
          scene.gpuProfiler.resetSamples();
          scene.telemetrySampler.reset();
          for (int steady = 0; steady < 8; ++steady) {
            scene.draw(w, h, time + double(steady) / 60., 1. / 60.);
            glFlush();
            SDL_Delay(2);
          }
          for (int poll = 0; poll < 25 && !scene.telemetrySampler.snapshot().valid; ++poll) {
            scene.telemetrySampler.syncFromProfiler(scene.gpuProfiler, w, h);
            if (!scene.telemetrySampler.snapshot().valid)
              SDL_Delay(4);
          }
          if (scene.telemetrySampler.snapshot().valid)
            scene.graphicsMenu.updateFrameTiming(
                scene.telemetrySampler.snapshot().frameMs);
        } else {
          scene.warmup(w, h, time);
        }
        // Live profiling keeps the settled start but streams like interactive
        // play afterwards: tile bakes and layer refreshes stay on their frame
        // budgets instead of finishing synchronously inside one frame.
        if (profiling && std::getenv("OUTCROP_PROFILE_LIVE"))
          scene.offline = false;
        if (currentShot == "jungle-pan-rescue") {
          const double clearance = scene.clearance();
          scene.camera.arc(8., 32.);
          scene.camera.look(.38, -.22);
          scene.camera.altitude =
              scene.floorAt(scene.camera.radial.render()) + clearance + 48.;
        }
      }
      if (currentShot == "prop-closeup" && !scene.props.empty() &&
          hiz::flag("OUTCROP_CLUSTER_SWEEP")) {
        // Start half a metre outside the prop bound and fly back to 150 m
        // without resetting the temporal or occlusion histories.
        const double u = double(frame) / std::max(1, o.frames - 1);
        const double travel = .5 * (std::pow(300., u) - 1.);
        scene.camera = climbStart;
        scene.camera.arc(-.8 * travel, 0);
        scene.camera.altitude =
            std::max(climbStart.altitude + .6 * travel,
                     scene.floorAt(scene.camera.radial.render()) + .35);
        const auto &inst = scene.props.all().back();
        Axis target = inst.anchorD() +
                      axis(inst.dir) * (inst.asset->pkg.center.y * inst.scale);
        Axis eye = scene.camera.radial * (radius + scene.camera.altitude);
        Axis aim = normalized(target - eye);
        scene.camera.pitch =
            std::asin(std::clamp(inner(aim, scene.camera.radial), -1., 1.));
      }
      if (horizonClimb) {
        double progress = double(frame) / std::max(1, o.frames - 1);
        scene.camera.altitude = climbStart.altitude + 17500. * progress;
      }
      if (currentShot == "jungle-climb") {
        double u = double(frame) / std::max(1, o.frames - 1);
        scene.camera = climbStart;
        // Rise through the starting gap. Cross nursery strips only after
        // clearing the crowns, so this flight exercises retained maps too.
        double travel = std::max(0., (u - .42) / .58);
        scene.camera.arc(320. * travel * travel, 45. * travel * travel);
        scene.camera.altitude = scene.floorAt(scene.camera.radial.render()) +
                                2.7 + 3000. * std::pow(u, 2.8);
        scene.camera.pitch = .13 - .88 * u;
      }
      // Moving-camera profiling: glide forward at N m/s, holding the height
      // above ground, so streamed scatter and contact meshes see real travel.
      if (const char *move = std::getenv("OUTCROP_MOVE_CAMERA"); move && frame > 0) {
        const double speed = std::atof(move);
        const double above = scene.camera.altitude -
                             double(scene.floorAt(scene.camera.radial.render()));
        scene.camera.arc(speed / double(std::max(1, o.fps)), 0.);
        scene.camera.altitude =
            double(scene.floorAt(scene.camera.radial.render())) + above;
      }
      if (const char *auditSweep = std::getenv("OUTCROP_AUDIT_SWEEP")) {
        const std::string mode(auditSweep);
        const double u = double(frame) / std::max(1, o.frames - 1);
        scene.camera = climbStart;
        if (mode == "branch-pan") {
          scene.camera.arc(0., -1.2 + 2.4 * u);
          scene.camera.look(-0.22 + 0.48 * u, 0.04 * u);
          scene.camera.altitude =
              scene.floorAt(scene.camera.radial.render()) + 2.7;
        } else if (mode == "frontlit") {
          scene.camera.arc(9.0, 0.);
          scene.camera.look(pi, 0.);
          scene.camera.altitude =
              scene.floorAt(scene.camera.radial.render()) + 2.2;
          scene.camera.pitch = 0.14;
        } else if (mode == "walk-canopy") {
          scene.camera.arc(-6.0 + 14.0 * u, -1.5 + 3.0 * u);
          scene.camera.altitude =
              scene.floorAt(scene.camera.radial.render()) + 1.68;
          scene.camera.pitch = 0.04;
        } else if (mode == "shaft-shade") {
          scene.camera.arc(2.5, -2.5 + 5.5 * u);
          scene.camera.look(-0.08 + 0.22 * u, 0.02);
          scene.camera.altitude =
              scene.floorAt(scene.camera.radial.render()) + 2.4;
        }
      }
      if (const char *nudge = std::getenv("OUTCROP_VIEW_NUDGE")) {
        // Offline proof of unstaged places: "forwardM,rightM,eyeHeightM,yaw,pitch"
        // moves the shot's camera along the ground from its authored pose.
        double forwardM = 0, rightM = 0, eyeM = 1.7, yaw = 0, pitch = 0;
        if (std::sscanf(nudge, "%lf,%lf,%lf,%lf,%lf", &forwardM, &rightM, &eyeM,
                        &yaw, &pitch) >= 3) {
          scene.camera = climbStart;
          scene.camera.arc(forwardM, rightM);
          scene.camera.look(yaw, 0.);
          scene.camera.altitude =
              scene.floorAt(scene.camera.radial.render()) + eyeM;
          scene.camera.pitch = pitch;
        }
      }
      const auto cpuStart = std::chrono::steady_clock::now();
      scene.draw(w, h, time);
      if (playtest.active()) {
        // Scripted captures log too, so a headless --playtest-session smoke
        // run fills telemetry.jsonl and summary.txt like a real session.
        const double drawCpuMs = std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - cpuStart)
                                     .count();
        playtest.recordFrame(
            scene.buildPlaytestFrameMetrics(drawCpuMs, 1.0 / std::max(1, o.fps)),
            currentPlaytestState(0.0));
      }
      if (profiling) {
        cpuFrameMs.push_back(std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - cpuStart)
                                 .count());
        if (gpu_prof::GpuProfiler::cpuThreshold() >= 0.)
          std::fprintf(stderr, "frame %d cpu %.2f ms\n", frame, cpuFrameMs.back());
      }
      if (capturing)
        mixScene(float(time - epoch));
      if (scene.marineLife.vessel()) {
        auto &h = scene.marineLife.hull;
        std::printf("Hull t %.3f heave %.3f m pitch %.2f roll %.2f degrees, "
                    "pressure %.5f MPa, slams %u\n",
                    time, h.pos.y, std::asin(-h.axes.z.y) * 180 / pi,
                    std::asin(h.axes.x.y) * 180 / pi, h.pressure * 1.e-6,
                    h.slamEvents);
      }
      if (capturing) {
        scene.weatherProof(w, h);
        capturePng(o.capture, frame, w, h);
      }
      scene.prototypes.stats();
      if (std::getenv("OUTCROP_WEATHER_STATS") ||
          hiz::flag("OUTCROP_STRICT_SHADER_LOG") ||
          hiz::flag("OUTCROP_HIZ_STATS")) {
        const GLenum error = glGetError();
        std::cerr << "capture GL error 0x" << std::hex << error << std::dec
                  << '\n';
        if (error != GL_NO_ERROR)
          throw std::runtime_error("Planet capture OpenGL error " +
                                   std::to_string(error));
      }
      if (frame + 1 == o.frames && std::getenv("OUTCROP_WEATHER_BENCH"))
        scene.benchmarkWeather(w, h, time);
      if (frame + 1 == o.frames && scene.oceanProfile.frames) {
        for (int sample = o.frames; sample < scene.oceanProfile.frames;
             ++sample) {
          double clock = time + (sample - o.frames + 1) / 60.;
          if (o.shot == "ocean-deck")
            scene.camera.altitude =
                3. +
                scene.sampleOcean(scene.camera.radial * radius, clock).height;
          scene.draw(w, h, clock, 1. / 60.);
        }
        scene.oceanProfile.report(w, h);
      }
    }
    SDL_GL_SwapWindow(display.win);
    if (interactive && playtest.active() && o.framesExplicit &&
        ++frame >= o.frames) {
      playtest.finish(&scene);
      if (auto err = glGetError(); err != GL_NO_ERROR)
        throw std::runtime_error("Planet playtest OpenGL error " +
                                 std::to_string(err));
      return 0;
    }
    if (!interactive && ++frame >= o.frames) {
      if (playtest.active())
        playtest.finish(&scene);
      if (captureAudio.is_open())
        captureAudio.close();
      if (profiling) {
        scene.gpuProfiler.finish();
        auto report =
            scene.gpuProfiler.buildReport(currentShot, w, h, o.frames);
        std::string err;
        if (!gpu_prof::GpuProfiler::writeJson(o.profileGpu, report, &err))
          throw std::runtime_error(err);
        // OUTCROP_PROFILE_TRACE=<csv> also writes every frame's timings.
        if (const char *trace = std::getenv("OUTCROP_PROFILE_TRACE"))
          if (!gpu_prof::GpuProfiler::writeTrace(
                  trace, scene.gpuProfiler.samples(), &err))
            throw std::runtime_error(err);
        gpu_prof::GpuProfiler::printSummary(std::cout, report, o.profileGpu);
        if (!cpuFrameMs.empty()) {
          // Main-thread submit time per frame (update, streaming, culling and
          // GL command recording), skipping the first settling frame.
          std::vector<double> ms(cpuFrameMs.begin() + (cpuFrameMs.size() > 1),
                                 cpuFrameMs.end());
          std::sort(ms.begin(), ms.end());
          auto pct = [&](double p) {
            return ms[std::min(ms.size() - 1, size_t(p * double(ms.size() - 1) + .5))];
          };
          std::printf("  Frame CPU ms: p50=%.3f  p95=%.3f  p99=%.3f  max=%.3f  (%zu frames)\n",
                      pct(.5), pct(.95), pct(.99), ms.back(), ms.size());
        }
      }
      scene.reportSculptTime();
      if (auto err = glGetError(); err != GL_NO_ERROR)
        throw std::runtime_error("Planet capture OpenGL error " +
                                 std::to_string(err));
      return 0;
    }
  }
}
} // namespace planet
