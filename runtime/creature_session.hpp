#pragma once
#include "creature_spider.hpp"
#include "planet_runner_view.hpp"
#include "point_skeleton_bridge.hpp"
#include "skeleton_view.hpp"
#include <chrono>

namespace planet {
class CreatureSession {
  using Clock = std::chrono::steady_clock;
  std::unique_ptr<creature::CreatureWorld> world;
  std::unique_ptr<creature::SkeletonView> view;
  creature::LeggedDrive drive;
  creature::CreatureFrame frame{};
  creature::SkeletonDef def;
  creature::RunnerReplay replay;
  double replayStart = 0;
  size_t replayCursor = 0;
  bool replaying = false;
  std::vector<V3> course;
  size_t waypoint = 0;
  int64_t ticks = 0;
  uint64_t revision = 0;
  double start = 0, lastTime = 0, elapsed = 0, tickTotal = 0;
  float yaw = .9f, pitch = .42f, zoom = 1.7f;
  bool runnerHistory = false;
  bool profile = false;
  float pace = .4f;

  creature::SkeletonView &renderer() {
    if (!view) {
      view = std::make_unique<creature::SkeletonView>();
      view->setTiming(profile);
    }
    return *view;
  }
  void initialize(RunnerSession &rider, Axis dir, Axis heading, double time,
                  const CreatureSite &site, bool surveyed) {
    release();
    lastTime = start = time;
    const uint32_t seed = seedOverride.value_or(site.seed);
    pace = .4f + (creature::Rng{seed, 1, 0}.uniform(0) - .5f) * .025f;
    world = std::make_unique<creature::CreatureWorld>();
    world->geography = &rider.contactGround().worldGeography();
    world->ground = rider.runner.voxelGround;
    world->columnSource = [&rider](Axis d, double ref, double t) {
      return rider.columnAt(d, ref, t);
    };
    double floor = rider.columnAt(dir, 1e7, time).solid;
    world->anchor = RunnerAnchor::at(dir, heading, floor);
    world->seconds = time;
    course.assign(site.course.begin(), site.course.begin() + site.count);
    if (!surveyed)
      course = {{0, 0, 0}, {0, 0, -20}};
    world->refresh({});
    auto spawn = world->ray(course.front() + V3{0, 1, 0}, {0, -1, 0}, 3);
    V3 p = spawn.hit ? spawn.point : course.front(),
       n = spawn.hit ? spawn.normal : V3{0, 1, 0};
    def = creature::spiderDef();
    drive.initialize(def, frame, *world, p, n,
                     unit(course[1] - course.front()));
    waypoint = 1;
    yaw = site.orbitYaw;
    pitch = site.orbitPitch;
    zoom = site.zoom;
  }

public:
  creature::OverlayMode overlay = creature::OverlayMode::Off;
  std::optional<uint32_t> seedOverride;
  void configure(const Options &o) {
    seedOverride = o.creatureSeed;
    profile = std::getenv("OUTCROP_CREATURE_STATS") != nullptr;
    overlay = o.skeletonOverlay == "on"     ? creature::OverlayMode::On
              : o.skeletonOverlay == "xray" ? creature::OverlayMode::Xray
              : o.skeletonDebug             ? creature::OverlayMode::On
                                            : creature::OverlayMode::Off;
  }
  bool active() const { return bool(world); }
  bool replayActive() const { return replaying && !replay.empty(); }
  void release() {
    world.reset();
    course.clear();
    replay.clear();
    replaying = false;
    replayCursor = 0;
    ticks = 0;
    elapsed = 0;
    tickTotal = 0;
    runnerHistory = false;
    if (view)
      view->resetHistory();
  }
  void stage(const CreatureSite &site, RunnerSession &rider, double time) {
    if (site.kind == PrototypeKind::Runner ||
        site.kind == PrototypeKind::RunnerReplay) {
      release();
      rider.stage(*runnerSite("planet-runner-run"), time);
      if (site.kind == PrototypeKind::RunnerReplay) {
        // Record a deterministic 72-tick gallop/stride sequence (0.60 s) so
        // replay binds the approved skinned Cliff Runner mesh directly to the
        // accepted point-skeleton trajectory without physics drift.
        def = creature::runnerDef();
        replay.clear();
        replayStart = time;
        auto &s = rider.runner.state;
        s.orbitYaw = site.orbitYaw;
        s.orbitPitch = site.orbitPitch;
        s.cameraZoom = site.zoom;
        s.orbiting = true;
        for (int step = 0; step < 72; ++step) {
          rider.advance(time + double(step) / 120.);
          auto &rs = rider.runner.state;
          rs.orbitYaw = site.orbitYaw;
          rs.orbitPitch = site.orbitPitch;
          rs.cameraZoom = site.zoom;
          rs.orbiting = true;
          replay.record(rs, rider.runner.anchor, rider.runner.ticks(),
                        rider.runner.anchors());
        }
        replaying = true;
        replayCursor = 0;
        applyReplay(rider, time);
      }
      return;
    }
    Axis c = normalized(axis(jungleRegion())),
         e = normalized(wedge({0, 0, 1}, c)), n = wedge(c, e);
    Axis d = normalized(c * radius + e * site.east + n * site.north);
    e = normalized(wedge({0, 0, 1}, d));
    n = wedge(d, e);
    initialize(rider, d,
               n * std::cos(site.bearing) + e * std::sin(site.bearing), time,
               site, true);
  }
  void applyReplay(RunnerSession &rider, double time) {
    if (!replaying || replay.empty())
      return;
    int64_t idx = std::llround((time - replayStart) * 120.);
    if (idx < 0)
      idx = 0;
    replayCursor = size_t(idx) % replay.size();
    const auto &sample = replay.at(replayCursor);
    rider.runner.state = sample.state;
    rider.runner.anchor = sample.anchor;
    frame = sample.pose;
    runnerHistory = true;
  }
  void spawnInFront(RunnerSession &rider, FlightFrame camera, double time) {
    camera.arc(1.8, 0);
    initialize(rider, camera.radial, camera.heading, time, creatureSites[0],
               false);
  }
  void advance(double time, uint64_t editRevision,
               std::optional<double> realStep) {
    if (!world)
      return;
    if (revision != editRevision) {
      world->invalidate();
      revision = editRevision;
    }
    // Free flight can advance the sky by days per second. The legs use the
    // interactive frame clock; offline captures seek absolute simulation ticks.
    if (realStep) {
      // A loading hitch must not queue thousands of catch-up ticks.
      if (time != lastTime)
        elapsed += std::clamp(*realStep, 0., .25);
    } else {
      elapsed = time - start;
    }
    lastTime = time;
    const int64_t target = std::llround(elapsed * 120.);
    while (ticks < target) {
      auto before = profile ? Clock::now() : Clock::time_point{};
      world->seconds = realStep ? time : start + double(ticks + 1) / 120.;
      V3 p = frame.body.position;
      if (std::hypot(p.x, p.z) > PlanetRunner::range) {
        world->anchor.move(p.x, p.z, p.y);
        creature::shiftCreatureFrame(frame, p);
        for (auto &point : course)
          point = point - p;
        world->invalidate();
      }
      world->refresh(frame.body.position);
      drive.stepCourse(def, frame, *world, course, waypoint, pace);
      ++ticks;
      if (profile)
        tickTotal +=
            std::chrono::duration<double, std::milli>(Clock::now() - before)
                .count();
      if (overlay != creature::OverlayMode::Off)
        renderer().observe(frame, world->anchor);
    }
  }
  void orbit(double dx, double dy, double scroll) {
    yaw += float(dx) * .005f;
    pitch = std::clamp(pitch + float(dy) * .005f, -.2f, 1.4f);
    zoom = std::clamp(zoom * std::exp(float(scroll) * .4f), .75f, 5.f);
  }
  void follow(FlightFrame &camera, ViewFeel &feel) const {
    if (!world)
      return;
    auto p = frame.body.position;
    auto &basis = frame.body.frame;
    // Swing the camera around an obstruction before shortening the boom.
    // Preserve the requested orbit as soon as there is room for the whole rig.
    V3 arm{};
    float distance = 0;
    for (float turn : {0.f, .55f, -.55f, 1.1f, -1.1f, 2.2f, -2.2f, 3.14f}) {
      V3 back = basis.forward * (-std::cos(yaw + turn)) +
                basis.right * std::sin(yaw + turn);
      V3 direction = unit(back * std::cos(pitch) + basis.up * std::sin(pitch));
      auto hit = world->ray(p, direction, zoom + .12f);
      float reach =
          hit.hit ? std::clamp(hit.distance - .12f, .12f, zoom) : zoom;
      if (reach > distance) {
        distance = reach;
        arm = direction;
      }
      if (distance >= .85f * zoom)
        break;
    }
    auto pose = world->pose(p);
    Axis eye = pose.point(p + arm * distance, p);
    Axis aim = normalized(pose.origin - eye);
    const double r = std::sqrt(inner(eye, eye));
    camera.radial = eye * (1. / r);
    camera.altitude = r - radius;
    double rise = std::clamp(inner(aim, camera.radial), -.999999, .999999);
    camera.heading = normalized(aim - camera.radial * rise);
    camera.pitch = std::asin(rise);
    feel = {};
  }
  void drawOverlay(const RenderFrame &render, GLuint depth, int w, int h,
                   const RunnerSession &rider) {
    if (overlay == creature::OverlayMode::Off)
      return;
    if (world)
      renderer().draw(render, depth, w, h, overlay, def, frame, world->anchor,
                      [&](int i, float phase) {
                        return drive.swingPoint(frame.feet[i], i, phase);
                      });
    else if (rider.active()) {
      if (!runnerHistory) {
        def = creature::runnerDef();
        renderer().resetHistory();
      }
      if (!replaying) {
        frame = creature::fromRunner(rider.runner.state, rider.runner.anchor,
                                     runnerHistory ? &frame : nullptr);
        frame.tick = rider.runner.ticks();
        frame.chartEpoch = rider.runner.anchors();
      }
      runnerHistory = true;
      renderer().draw(render, depth, w, h, overlay, def, frame,
                      rider.runner.anchor);
    } else
      runnerHistory = false;
  }
  void stats() {
    if (replaying && !replay.empty()) {
      const auto &sample = replay.at(replayCursor);
      auto shared =
          creatureToSharedPose(def, sample.pose, creature::ChartKey(sample.anchor));
      bool parity = replay.verifyAt(replayCursor);
      std::printf("replay sample %zu/%zu tick %llu hash %016llx parity %d "
                  "planted %d maxErr %.3f mm\n",
                  replayCursor, replay.size(),
                  (unsigned long long)sample.tick,
                  (unsigned long long)sample.hash, int(parity),
                  shared.supportCount(), shared.maxPlantedError() * 1000.);
    }
    if (!profile || !view)
      return;
    unsigned rock = 0, bark = 0, planted = 0;
    for (unsigned i = 0; i < frame.footCount; ++i) {
      const auto &f = frame.feet[i];
      if (f.state != creature::FootPhase::Planted)
        continue;
      ++planted;
      rock += f.surface == cliff_flight::SurfaceKind::Rock;
      bark += f.surface == cliff_flight::SurfaceKind::Bark;
    }
    std::printf("prototype tick %lld waypoint %zu pos %.3f %.3f %.3f up %.2f "
                "%.2f %.2f CPU %.5f ms GPU %.5f ms instances %zu planted %u "
                "rock %u bark %u\n",
                (long long)frame.tick, waypoint, frame.body.position.x,
                frame.body.position.y, frame.body.position.z,
                frame.body.surfaceUp.x, frame.body.surfaceUp.y,
                frame.body.surfaceUp.z, ticks ? tickTotal / ticks : 0.,
                double(view->gpuMilliseconds(true)),
                size_t(view->instanceCount()), planted, rock, bark);
  }
  void cycle() {
    using Mode = creature::OverlayMode;
    overlay = overlay == Mode::Off  ? Mode::On
              : overlay == Mode::On ? Mode::Xray
                                    : Mode::Off;
    if (view)
      view->resetHistory();
  }
};
} // namespace planet
