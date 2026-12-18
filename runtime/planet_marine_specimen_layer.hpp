#pragma once
#include "asset_paths.hpp"
#include "planet_cliffs.hpp"
#include "planet_marine_life.hpp"
#include "planet_marine_specimens.hpp"
#include "planet_props.hpp"
#include "planet_vent_shrimp.hpp"
#include <algorithm>
#include <chrono>
#include <future>
#include <limits>
#include <stdexcept>

namespace planet::specimens {
class Layer {
  using Asset = std::shared_ptr<pbr_asset::GpuAsset>;
  struct Placement {
    Species species;
    Pose transform;
    float swayPhase = 0.f;
  };
  struct Patrol {
    Site site;
    Colony colony;
    marine_life::FaunaController controller;
  };
  // What a worker thread makes of one package before the render thread
  // uploads it.
  struct Decoded {
    pbr_asset::PreparedUpload upload;
    Axis podSocket{};
    std::vector<FlangeMount> flanges;
  };
  // One package on its way in: decoded on a worker, then uploaded in slices.
  struct Load {
    int id = -1;
    std::future<Decoded> decoding;
    Asset asset;
    Axis podSocket{};
    std::vector<FlangeMount> flanges;
  };
  static constexpr int decoders = 3;
  // Render-thread time a frame may spend uploading while the camera moves.
  static constexpr double uploadBudgetMs = 2.;
  // Frames a pack stays in memory after it was last wanted or seen ahead.
  static constexpr uint64_t keepTicks = 1800;
  // Warm-up ticks a frame for a crab that streams in while the camera moves.
  static constexpr int streamedWarmTicks = 4;
  std::array<Asset, Count> assets{};
  // Loaded or failed, so not asked for again while its pack is held.
  std::array<bool, Count> settled{};
  std::vector<Load> loads;
  // Decodes of a dropped pack, left to finish on their own.
  std::vector<std::future<Decoded>> dropped;
  std::array<uint64_t, Count / packSize> needed{};
  std::array<bool, Count / packSize> resident{};
  uint64_t tick = 0, packLoads = 0, patrolsKept = 0;
  std::array<std::array<GLuint, 3>, Count> buffers{};
  std::array<std::array<GLuint, 3>, Count> skinBuffers{};
  std::array<GLuint, 3> penCyanBuffers{};
  // The pack in use, and the one the eye is heading for (-1 for none).
  int pack = -1, ahead = -1;
  Axis seenEye{};
  double seenTime = -1.e9;
  std::array<int, 3> previous{{-1, 0, 0}};
  uint64_t editRevision = 0, revision = 0;
  std::vector<Placement> fixed;
  std::vector<Patrol> patrols;
  std::vector<Axis> replaced, mouths;
  std::vector<FlangeMount> smokerFlanges;
  std::vector<ocean::WarmRimAnchor> rims;
  std::vector<std::pair<Axis, float>> patrolWakes;
  Axis podSocket{};

  static Decoded decode(int id) {
    auto path = fs::path(WORLD_DATA_DIR).parent_path() / "assets" /
                directory(Species(id)) / "cooked" /
                (std::string(names[id]) + ".pbrbin");
    Decoded d{pbr_asset::PreparedUpload::read(path), {}, {}};
    auto &pkg = d.upload.package;
    if (pkg.vertices.empty() || pkg.lods.size() != 3)
      throw std::runtime_error("expected three mesh LODs");
    if (id == Holdfast)
      d.podSocket = stipeSocket(pkg);
    if (id == Smoker)
      d.flanges = measureSmokerFlanges(pkg);
    if (auto rig = marine_life::rigKindFor(Species(id)))
      marine_life::bindPackageSkin(pkg, *rig);
    return d;
  }
  // A species of the pack in use whose package has arrived.
  bool live(int s) const {
    return pack >= 0 && s >= pack && s < pack + packSize && assets[size_t(s)];
  }
  void drop(int base) {
    resident[size_t(base / packSize)] = false;
    for (int id = base; id < base + packSize; ++id) {
      assets[size_t(id)].reset();
      settled[size_t(id)] = false;
    }
    if (base == Smoker)
      smokerFlanges.clear();
    for (size_t i = 0; i < loads.size();) {
      if (loads[i].id < base || loads[i].id >= base + packSize) {
        ++i;
        continue;
      }
      // A future from std::async waits for its thread when it dies.
      if (loads[i].decoding.valid())
        dropped.push_back(std::move(loads[i].decoding));
      loads.erase(loads.begin() + std::ptrdiff_t(i));
    }
  }
  // Brings in the pack the eye wants and, behind it, the pack it is heading
  // for, so that crossing into a new pack finds it already loaded. A capture
  // (`settle`) shows the whole wanted pack at once and waits for it. Returns
  // true when what the pack in use can draw has changed.
  bool stream(int wanted, bool settle) {
    ++tick;
    bool changed = wanted != pack;
    pack = wanted;
    for (int p : {wanted, ahead})
      if (p >= 0)
        needed[size_t(p / packSize)] = tick;
    for (int base = 0; base < Count; base += packSize)
      if (base != pack && resident[size_t(base / packSize)] &&
          tick - needed[size_t(base / packSize)] > keepTicks)
        drop(base);
    dropped.erase(std::remove_if(dropped.begin(), dropped.end(),
                                 [](auto &f) {
                                   return f.wait_for(std::chrono::seconds(0)) ==
                                          std::future_status::ready;
                                 }),
                  dropped.end());

    auto start = [&](int base) {
      resident[size_t(base / packSize)] = true;
      for (int id = base; id < base + packSize && int(loads.size()) < decoders; ++id)
        if (!settled[size_t(id)] &&
            std::none_of(loads.begin(), loads.end(),
                         [&](const Load &l) { return l.id == id; }))
          loads.push_back(
              {id, std::async(std::launch::async, decode, id), {}, {}, {}});
    };
    // Moves one load on within `budgetMs`. True when it is over, either way.
    auto advance = [&](Load &load, double budgetMs, bool wait) {
      if (!load.asset) {
        if (!wait && load.decoding.wait_for(std::chrono::seconds(0)) !=
                         std::future_status::ready)
          return false;
        try {
          Decoded d = load.decoding.get();
          load.podSocket = d.podSocket;
          load.flanges = std::move(d.flanges);
          load.asset = std::make_shared<pbr_asset::GpuAsset>(
              std::move(d.upload), pbr_asset::GpuAsset::Staged{});
        } catch (const std::exception &e) {
          std::fprintf(stderr, "marine specimen %s unavailable: %s\n",
                       names[load.id], e.what());
          settled[size_t(load.id)] = true;
          changed = changed || (load.id >= pack && load.id < pack + packSize);
          return true;
        }
      }
      if (!load.asset->uploadStep(budgetMs))
        return false;
      if (load.id == Holdfast)
        podSocket = load.podSocket;
      if (load.id == Smoker)
        smokerFlanges = std::move(load.flanges);
      assets[size_t(load.id)] = std::move(load.asset);
      settled[size_t(load.id)] = true;
      ++packLoads;
      changed = changed || (load.id >= pack && load.id < pack + packSize);
      return true;
    };
    auto unsettled = [&](int base) {
      for (int id = base; id < base + packSize; ++id)
        if (!settled[size_t(id)])
          return true;
      return false;
    };
    const double whole = std::numeric_limits<double>::infinity();
    if (settle && pack >= 0)
      while (unsettled(pack)) {
        start(pack);
        // The lowest species of the wanted pack first; a load of the other
        // pack is finished only to free its decoder.
        auto next = loads.begin();
        for (auto l = loads.begin(); l != loads.end(); ++l)
          if (l->id >= pack && l->id < pack + packSize &&
              (next->id < pack || next->id >= pack + packSize || l->id < next->id))
            next = l;
        advance(*next, whole, true);
        loads.erase(next);
      }
    if (pack >= 0)
      start(pack);
    if (ahead >= 0)
      start(ahead);
    using Clock = std::chrono::steady_clock;
    const auto began = Clock::now();
    for (size_t i = 0; i < loads.size();) {
      double left = uploadBudgetMs -
                    std::chrono::duration<double, std::milli>(Clock::now() - began).count();
      if (left <= 0.)
        break;
      if (advance(loads[i], left, false))
        loads.erase(loads.begin() + std::ptrdiff_t(i));
      else if (loads[i].asset)
        break; // One upload at a time; the rest wait their turn.
      else
        ++i;
    }
    return changed;
  }
  static double floor(const Geography &geo, const PlanetVoxels &voxels,
                      Axis n) {
    double bed = geo.elevation(n);
    return voxels.hasColumn(n) ? voxels.sampleColumn(n, bed).open : bed;
  }
  // Two gathers placed the same animal: sites and colonies come from fixed
  // surveys and seeds, so the same animal lands on exactly the same numbers.
  static bool samePatrol(const Patrol &p, const Site &s, const Colony &c) {
    auto same = [](Axis a, Axis b) { return a.x == b.x && a.y == b.y && a.z == b.z; };
    return p.colony.species == c.species && p.colony.x == c.x && p.colony.z == c.z &&
           p.colony.scale == c.scale && p.colony.yaw == c.yaw &&
           p.colony.clearance == c.clearance && same(p.site.up, s.up) &&
           same(p.site.side, s.side) && same(p.site.ahead, s.ahead);
  }
  // `streamed` says the eye travelled here: a crab that comes into reach then
  // spreads its warm-up over a few frames. A gather after a cut shows every
  // animal fully warmed up at once.
  void gather(const RenderFrame &frame, const Geography &geo,
              const PlanetVoxels &voxels, Cliffs &cliffs,
              std::array<int, 3> cell, bool streamed) {
    auto ground = [&](Axis n) { return floor(geo, voxels, n); };
    std::vector<Patrol> before = std::move(patrols);
    auto place = [&](const Site &s, Colony c) {
      if (!live(c.species))
        return false;
      if (ground(s.radial(c.x, c.z)) >= -.5)
        return false;
      if (animal(c.species)) {
        // An animal that was already there keeps its rig, so a new cell
        // neither restarts its gait nor pays for its warm-up again.
        auto kept = std::find_if(before.begin(), before.end(), [&](const Patrol &p) {
          return samePatrol(p, s, c);
        });
        if (kept != before.end()) {
          patrols.push_back(std::move(*kept));
          before.erase(kept);
          ++patrolsKept;
          return true;
        }
        auto rig = marine_life::rigKindFor(c.species);
        patrols.push_back(
            {s, c,
             marine_life::FaunaController(
                 rig.value_or(creature::MarineRigKind::CanyonEelProwler),
                 float(c.yaw))});
        if (streamed)
          patrols.back().controller.warmBudget = streamedWarmTicks;
        return true;
      }
      const auto &pkg = assets[c.species]->pkg;
      auto transform = pose(s, c, pkg.boundsLow, pkg.boundsHigh, 0., ground);
      if (!submerged(transform, pkg.boundsLow, pkg.boundsHigh))
        return false;
      float colonyPhase =
          float(std::fmod(std::abs(c.x * 1.73 + c.z * 2.41 + c.yaw * 1.37), 6.2831853));
      fixed.push_back({c.species, transform, colonyPhase});
      if (c.species == Holdfast && live(Pods)) {
        auto pods = mountPods(transform, podSocket);
        const auto &pod = assets[Pods]->pkg;
        if (submerged(pods, pod.boundsLow, pod.boundsHigh))
          fixed.push_back({Pods, pods, 0.f});
      }
      if (c.species == Ledge) {
        // Crown the cantilevered basalt pinnacle rim & right shoulder directly
        // in Ledge-local coordinates with warm ochre sponges, tubes, and fans.
        auto crown = [&](Species sp, Axis localPos, Axis outNormal, double sc,
                         float ph) {
          if (!live(sp))
            return;
          const auto &spkg = assets[sp]->pkg;
          Axis upW = normalized(transform.axes.apply(outNormal));
          Axis ref = std::abs(inner(upW, transform.axes.x)) < .9
                         ? transform.axes.x
                         : transform.axes.y;
          Axis rx = normalized(wedge(ref, upW));
          Axis rz = wedge(upW, rx);
          marine::Basis b{rx, upW, rz};
          if (wall(sp)) {
            Axis upRef = normalized(transform.axes.y - upW * inner(transform.axes.y, upW));
            b.z = upW * -1.;
            b.x = normalized(wedge(upRef, b.z));
            b.y = wedge(b.z, b.x);
          }
          Pose p{transform.point(localPos) - upW * (wall(sp) ? .03 * sc : double(spkg.boundsLow.y) * sc),
                 b, sc};
          if (submerged(p, spkg.boundsLow, spkg.boundsHigh))
            fixed.push_back({sp, p, ph});
        };
        crown(Vases, {-2.6, 3.6, -5.8}, {-.18, 1., -.28}, 1.08, .4f);
        crown(Barrel, {-3.4, 3.3, -4.5}, {-.28, 1., -.18}, .86, 1.3f);
        crown(Tubes, {-4.0, .35, -1.7}, {-.84, .12, -.52}, 1.44, 2.1f);
        crown(Barnacles, {-3.8, 2.0, -1.4}, {-.84, .18, -.51}, 1.52, .8f);
        crown(Fan, {-3.6, -2.6, -2.0}, {-.80, .25, -.54}, 1.04, 1.7f);
      }
      if (c.species == Smoker) {
        for (Axis rim : throats)
          mouths.push_back(transform.point(rim));
        for (const auto &warm : measureSmokerWarmRims(transform))
          rims.push_back({warm.center, warm.up, warm.radius, warm.heat});
        for (const auto &mount : smokerFlanges) {
          if (!live(mount.species))
            continue;
          const auto &spkg = assets[mount.species]->pkg;
          auto flangePose = mountFlange(transform, mount, spkg.boundsLow);
          if (submerged(flangePose, spkg.boundsLow, spkg.boundsHigh))
            fixed.push_back({mount.species, flangePose, mount.phase + colonyPhase});
        }
      } else if (c.species == Fissure) {
        // Warm glowing mineral fissure mound rim attracts grazing vent shrimp.
        rims.push_back({transform.point({0., 1.15, 0.}),
                        normalized(transform.axes.y),
                        float(1.55 * transform.scale), 0.72f});
      }
      return true;
    };
    fixed.clear();
    patrols.clear();
    replaced.clear();
    mouths.clear();
    rims.clear();
    Axis here = normalized(frame.eyeD);
    if (pack == Smoker) {
      auto sites = cliffs.ventSites(frame.eyeD, 110.);
      std::sort(sites.begin(), sites.end(), [&](const auto &a, const auto &b) {
        return marine::magnitude(a.position - frame.eyeD) <
               marine::magnitude(b.position - frame.eyeD);
      });
      for (const auto &rock : sites) {
        bool arch = rock.species == rocks::FissureArch;
        if (replaced.size() == 16 ||
            (!arch && rock.species != rocks::SinterPipes &&
             rock.species != rocks::SinterCone) ||
            marine::magnitude(rock.position) - radius >= -120.)
          continue;
        Axis n = normalized(rock.position);
        auto s = site(n, std::abs(n.y) < .9 ? Axis{0, 1, 0} : Axis{1, 0, 0});
        auto kind = arch ? Arch : Smoker;
        // The collider includes the buried foundation. Scale against the
        // visible summit and keep the surveyed arch open along its transect.
        double summit = rock.scale * ecosystemRockShapes().peak[rock.species].y;
        // The cooked chimney is slenderer than the procedural sinter cone, so
        // it is scaled up to hold the same mass in the frame.
        double size = arch ? std::clamp(summit / 9., .52, 1.02)
                           : std::clamp(summit / 8. * 1.2, .52, 1.6);
        double yaw = rock.yaw;
        if (arch && marine::magnitude(n - survey(Trench).up) * radius < 60.) {
          s = site(n, survey(Trench).ahead);
          yaw = .12;
        }
        if (arch) {
          // Keep the wide monumental procedural FissureArch so the camera
          // looks through the open sulfur-crusted basalt vault onto the fiery
          // smoking chimneys behind it, and dress its piers & interior.
          if (marine::magnitude(n - survey(Trench).up) * radius < 60.)
            s = site(n, survey(Trench).ahead);
          place(s, {Fissure, -.6, 4.6, .66, yaw});
          place(s, {Fissure, 1.1, 5.2, .58, yaw + 1.1});
          place(s, {Smoker, -.55, 7.2, .56, yaw});
          place(s, {Smoker, 1.05, 8.0, .50, yaw + .9});
          place(s, {Smoker, .28, 9.6, .62, yaw + 1.8});
          place(s, {Riftia, -2.5, -.8, .95, yaw + 2.4});
          place(s, {Riftia, 2.7, -.7, 1.05, yaw - .5});
        } else if (place(s, {kind, 0, 0, size, yaw})) {
          replaced.push_back(rock.position);
          place(s, {Riftia, 2.7 * size, .8, .89, rock.yaw});
          // Collapsed sulfide talus shoulders the chimney base, as on a
          // mature mound.
          place(s, {Fissure, -1.6 * size, .7 * size, .56 * size, yaw + 2.3});
          place(s, {Fissure, 1.5 * size, -.5 * size, .48 * size, yaw - .9});
        }
      }
    }
    cliffs.replaceVents(replaced);
    for (Habitat h : {Vents, Trench, Kelp, Canyon}) {
      if ((h <= Trench) != (pack == Smoker))
        continue;
      auto s = survey(h);
      if (marine::magnitude(s.up - here) * radius < 205.)
        colonies(h, [&](Colony c) { place(s, c); });
    }
    // Stable cube-face cells extend the same benthic guilds beyond the four
    // transects.
    constexpr double spacing = 32.;
    field::Ecology ecology;
    for (int y = cell[2] - 2; y <= cell[2] + 2; ++y)
      for (int x = cell[1] - 2; x <= cell[1] + 2; ++x) {
        uint32_t seed =
            geology::hash(uint32_t(x) * 73856093u ^ uint32_t(y) * 19349663u ^
                          uint32_t(cell[0]));
        auto pick = [&] {
          seed = geology::hash(seed + 1);
          return double(seed) / 4294967296.;
        };
        double u = (x + pick()) * spacing / radius,
               v = (y + pick()) * spacing / radius;
        if (std::max(std::abs(u), std::abs(v)) >= 1.)
          continue;
        Axis n = cubeAxis(cell[0], u, v);
        bool surveyed = false;
        for (Habitat h : {Vents, Trench, Kelp, Canyon})
          surveyed |= marine::magnitude(n - survey(h).up) * radius < 36.;
        if (surveyed)
          continue;
        auto land = geo.terrain.ground({n.x, n.y, n.z}, 1.);
        double depth = -land.h;
        if (depth < 25. || ((depth > 120.) != (pack == Smoker)))
          continue;
        auto s = site(n, std::abs(n.y) < .9 ? Axis{0, 1, 0} : Axis{1, 0, 0});
        auto seat = reef::seat(n, s.side, 1., 0., ground);
        field::vec3 d{float(n.x), float(n.y), float(n.z)},
            normal{float(seat.up.x), float(seat.up.y), float(seat.up.z)};
        float grade = float(marine::magnitude(wedge(n, seat.up)) /
                            std::max(.01, inner(n, seat.up)));
        auto habitat = ecology.evaluateMarine(
            d, normal, depth, grade, 0, land.cover.y, land.trait.y,
            land.trait.w, geo.sample(n.render()).wet);
        auto guild =
            ecology.evaluateReef(habitat, depth, grade, .5, land.cover.w);
        // A colony mixes its substrate with the fauna it supports. Keep
        // broad arches and ledges sparse and use steep faces for rear mounts.
        double yaw = pick() * 2. * pi;
        auto member = [&](Species species, double offset, double scale) {
          place(s, {species, offset * std::cos(yaw), offset * std::sin(yaw),
                    scale, yaw});
        };
        if (pack == Smoker) {
          if (pick() > guild.vent + guild.ooze + guild.nodule)
            continue;
          if (pick() < guild.vent) {
            member(pick() < .5 ? Fissure : Pillow, 0., .75 + .35 * pick());
            member(Riftia, 2.4, .85);
            member(pick() < .5 ? Pompeii : Clams, 3.1, 1.);
          } else {
            member(pick() < guild.nodule ? Nodules : Pillow, 0.,
                   .7 + .5 * pick());
            constexpr Species grazers[]{Basket, Chalice, Pen, Crinoid};
            member(grazers[int(4 * pick())], 1.8, .85 + .3 * pick());
          }
        } else {
          if (pick() > guild.kelp + guild.sponge)
            continue;
          if (grade > .65) {
            constexpr Species crusts[]{Tubes, Barnacles, Polyps, WormShelf};
            member(crusts[int(4 * pick())], 0., .9 + .3 * pick());
            if (pick() < .09)
              member(Ledge, 5., .6);
          } else {
            double size = .8 + .3 * pick();
            member(Holdfast, 0., size);
            constexpr Species floorSpecies[]{Rubble, Barrel, Fan, Vases};
            member(floorSpecies[int(4 * pick())], 2.4, .8 + .4 * pick());
            if (pick() < .04)
              member(Cave, 8., .65);
          }
        }
        if (pick() < .27) {
          Species swimmer =
              Species((pack == Smoker ? int(Angler) : int(AmbushFish)) +
                      int(pick() * 4));
          place(s, {swimmer, 3., 4., .8 + .3 * pick(), yaw, 2. + 4. * pick()});
        }
      }
    std::sort(rims.begin(), rims.end(), [&](const auto &a, const auto &b) {
      return inner(a.center - frame.eyeD, a.center - frame.eyeD) <
             inner(b.center - frame.eyeD, b.center - frame.eyeD);
    });
    if (rims.size() > size_t(ocean::kMaxVentShrimpRims))
      rims.resize(size_t(ocean::kMaxVentShrimpRims));
  }

public:
  ~Layer() {
    for (auto &group : buffers)
      glDeleteBuffers(3, group.data());
    for (auto &group : skinBuffers)
      glDeleteBuffers(3, group.data());
    glDeleteBuffers(3, penCyanBuffers.data());
  }
  const auto &smokerMouths() const { return mouths; }
  const auto &warmRims() const { return rims; }
  const auto &swimmerWakes() const { return patrolWakes; }
  uint64_t obstacleRevision() const { return revision; }
  bool hasRay() const {
    return live(Ray) && !patrols.empty() &&
           std::any_of(patrols.begin(), patrols.end(),
                       [](const auto &p) { return p.colony.species == Ray; });
  }

  void prepare(const RenderFrame &f, const Geography &geo,
               const PlanetVoxels &voxels, PropRenderer &props, Cliffs &cliffs,
               bool settle) {
    auto &draws = props.marineSpecimens();
    draws.clear();
    Axis n = normalized(f.eyeD);
    auto packOf = [&](Axis eye) {
      double h = marine::magnitude(eye) - radius;
      if (h >= -.4)
        return -1;
      Axis dir = normalized(eye);
      return packAt(h, geo.elevation(dir), pack == Smoker, [&] {
        V3 d = dir.render();
        return field::canyonShelf({d.x, d.y, d.z}) > 0.;
      });
    };
    int wanted = packOf(f.eyeD);
    // The eye travelled here when the last frame saw it a short step away.
    double dt = f.time - seenTime;
    Axis step = f.eyeD - seenEye;
    bool travelling = dt > 1e-4 && dt < .25 && marine::magnitude(step) < 120. * dt;
    // Look ahead a few times a second; the pack seen ahead holds in between.
    if (tick % 4 == 0)
      ahead = travelling
                  ? packAhead(f.eyeD, step * (1. / dt), wanted, packOf)
                  : -1;
    seenEye = f.eyeD;
    seenTime = f.time;
    bool changed = stream(wanted, settle);
    if (wanted < 0) {
      if (changed) {
        fixed.clear();
        patrols.clear();
        replaced.clear();
        mouths.clear();
        rims.clear();
        cliffs.replaceVents(replaced);
        previous[0] = -1;
        ++revision;
      }
      return;
    }
    auto q = cubePoint(n.render());
    std::array<int, 3> cell{q.face, int(std::floor(q.u * radius / 32.)),
                            int(std::floor(q.v * radius / 32.))};
    if (changed || previous != cell || editRevision != voxels.revision()) {
      gather(f, geo, voxels, cliffs, cell, travelling);
      previous = cell;
      editRevision = voxels.revision();
      ++revision;
    }
    struct Batch {
      std::vector<Matrix> matrices;
      std::vector<Matrix> bones;
      Axis sum{};
      float reach = 0;
    };
    std::array<std::array<Batch, 3>, Count> batches;
    auto add = [&](Species species, const Pose &p, float phase,
                   const std::array<Matrix, creature::maxJoints> *palette) {
      const auto &pkg = assets[species]->pkg;
      Axis center = p.point(axis(pkg.center));
      float dist = float(marine::magnitude(center - f.eyeD));
      float r = float(pkg.radius * p.scale);
      float reach = std::clamp(115.f * r * 1.25f, 38.f, 180.f);
      if (dist >= reach)
        return;
      PropInstance instance;
      instance.useCustomTransform = true;
      instance.customAnchorD = p.foot;
      instance.scale = float(p.scale);
      instance.customRight = p.axes.x.render();
      instance.customUp = p.axes.y.render();
      instance.customForward = p.axes.z.render();
      V3 rel;
      auto matrix = instance.instanceRelMatrix(f, rel);
      matrix.e[7] = phase;
      matrix.e[11] = std::min(1.f, (reach - dist) / (.22f * reach));
      lods(dist / std::max(.25f, r), [&](int lod, float coverage) {
        auto &batch = batches[species][lod];
        matrix.e[3] = coverage;
        batch.matrices.push_back(matrix);
        if (palette)
          batch.bones.insert(batch.bones.end(), palette->begin(), palette->end());
        batch.sum = batch.sum + p.foot;
        batch.reach = std::max(
            batch.reach,
            float(marine::magnitude(axis(pkg.center))) * instance.scale + r);
      });
    };
    for (const auto &p : fixed)
      add(p.species, p.transform, p.swayPhase, nullptr);
    auto ground = [&](Axis dir) { return floor(geo, voxels, dir); };
    std::array<Matrix, creature::maxJoints> palette{};
    patrolWakes.clear();
    for (auto &p : patrols) {
      auto s = p.colony.species;
      const auto &pkg = assets[s]->pkg;
      auto transform =
          pose(p.site, p.colony, pkg.boundsLow, pkg.boundsHigh, f.time, ground);
      if (submerged(transform, pkg.boundsLow, pkg.boundsHigh)) {
        p.controller.update(f.time, float(p.colony.yaw), transform, ground,
                            palette);
        add(s, transform, float(p.colony.yaw), &palette);
        if (s == Angler || s == Octopod || s == Leviathan) {
          float wakeR = s == Leviathan ? 2.6f : 1.55f;
          patrolWakes.emplace_back(transform.point(axis(pkg.center)), wakeR);
        }
      }
    }
    for (int s = pack; s < pack + 16; ++s)
      for (int lod = 0; lod < 3; ++lod) {
        auto &b = batches[s][lod];
        if (b.matrices.empty())
          continue;
        auto &id = buffers[s][lod];
        if (!id)
          glCreateBuffers(1, &id);
        glNamedBufferData(id, GLsizeiptr(b.matrices.size() * sizeof(Matrix)),
                          b.matrices.data(), GL_STREAM_DRAW);
        auto &draw = draws.emplace_back();
        draw.asset = assets[s];
        draw.schoolBuffer = id;
        draw.schoolCount = GLsizei(b.matrices.size());
        draw.specimenLod = lod;
        draw.useCustomTransform = true;
        draw.parkedVehicle = !animal(Species(s));
        const bool skinnedFauna =
            !draw.parkedVehicle && !b.bones.empty() &&
            assets[s]->pkg.hasSkinning();
        if (skinnedFauna) {
          auto &skinId = skinBuffers[s][lod];
          if (!skinId)
            glCreateBuffers(1, &skinId);
          glNamedBufferData(skinId, GLsizeiptr(b.bones.size() * sizeof(Matrix)),
                            b.bones.data(), GL_STREAM_DRAW);
          draw.marineSkinBuffer = skinId;
          draw.marineBoneStride = creature::maxJoints;
          draw.marineGlowKind = marine_life::biolumGlowKind(Species(s));
          draw.faunaPose = 0;
        } else {
          draw.faunaPose = (s == Pompeii || s == Riftia) ? 8
                           : draw.parkedVehicle          ? 0
                           : crab(Species(s))            ? 1
                                                         : 3;
        }
        draw.customAnchorD = b.sum * (1. / b.matrices.size());
        draw.dir = normalized(draw.customAnchorD).render();
        draw.altitude = marine::magnitude(draw.customAnchorD) - radius;
        draw.reefGlow[3] = 1.f;
        if (s == Octopod) {
          // Translucent golden-amber mantle lifted from the abyss by
          // ROV floodlight backscatter and warm internal luminescence.
          draw.reefGlow = {1.35f, .76f, .18f, .24f};
          draw.specimenTint = {.20f, .12f, .06f, 3.8f};
        } else if (s == Smoker)
          // Deep wet obsidian sulfide with glittering metallic gold pyrite & molten throat.
          draw.specimenTint = {.95f, .92f, .88f, -1.0f};
        else if (s == Fissure)
          draw.specimenTint = {.86f, .82f, .78f, -.92f};
        else if (s == Pompeii)
          // Coiled calcified flange worms with warm rust-orange crowns.
          draw.specimenTint = {1.10f, 1.00f, .88f, 0.f};
        else if (s == Riftia)
          // Lush deep-crimson gill plumes and pale segmented chitin tubes.
          draw.specimenTint = {1.12f, .94f, .94f, 0.f};
        else if (s == Pillow)
          // Wet obsidian pillow-lava basalt with delicate Beggiatoa filaments.
          draw.specimenTint = {.72f, .76f, .82f, -.40f};
        else if (s == Leviathan) {
          // Eerie shadowy dark obsidian-indigo abyssal leviathan with subtle cool cyan flank glints.
          draw.specimenTint = {.24f, .30f, .40f, 0.f};
          draw.reefGlow = {.08f, .38f, .62f, 1.f};
        } else if (s == Angler) {
          // Ghostly moody smoky-slate anglerfish with piercing electric-cyan esca lure.
          draw.specimenTint = {.26f, .32f, .38f, .48f};
          draw.reefGlow = {.18f, 3.40f, 4.40f, 1.f};
        } else if (s == Basket) {
          // Gossamer translucent woven silica lace Euplectella glass sponge.
          draw.specimenTint = {.15f, .18f, .21f, .92f};
          draw.reefGlow = {.28f, .92f, 1.12f, .65f};
        } else if (s == Chalice) {
          // Delicate translucent fluted cream-silica chalice glass sponge.
          draw.specimenTint = {.10f, .12f, .14f, .76f};
          draw.reefGlow = {.22f, .52f, .64f, .35f};
        } else if (s == Pen) {
          // Split sea-pen colonies into warm glowing amber-orange and electric-cyan variants.
          std::vector<Matrix> amberMats, cyanMats;
          for (const auto &m : b.matrices) {
            if (m.e[7] >= 3.0f)
              cyanMats.push_back(m);
            else
              amberMats.push_back(m);
          }
          if (!amberMats.empty() && !cyanMats.empty()) {
            glNamedBufferData(id, GLsizeiptr(amberMats.size() * sizeof(Matrix)),
                              amberMats.data(), GL_STREAM_DRAW);
            draw.schoolCount = GLsizei(amberMats.size());
            draw.specimenTint = {.95f, .78f, .52f, 0.f};
            draw.reefGlow = {2.45f, 1.05f, .16f, 1.f};
            Axis rel = draw.customAnchorD - f.eyeD;
            for (const auto &m : amberMats) {
              Axis delta = Axis{m.e[12], m.e[13], m.e[14]} - rel;
              draw.schoolRadius = std::max(
                  draw.schoolRadius, float(marine::magnitude(delta)) + b.reach);
            }
            auto &cid = penCyanBuffers[lod];
            if (!cid)
              glCreateBuffers(1, &cid);
            glNamedBufferData(cid, GLsizeiptr(cyanMats.size() * sizeof(Matrix)),
                              cyanMats.data(), GL_STREAM_DRAW);
            auto cyanDraw = draw;
            cyanDraw.schoolBuffer = cid;
            cyanDraw.schoolCount = GLsizei(cyanMats.size());
            cyanDraw.marineGlowKind = 5;
            cyanDraw.specimenTint = {.18f, .92f, 1.25f, 0.f};
            cyanDraw.reefGlow = {1.45f, 1.45f, 1.45f, 1.f};
            cyanDraw.schoolRadius = 0.f;
            for (const auto &m : cyanMats) {
              Axis delta = Axis{m.e[12], m.e[13], m.e[14]} - rel;
              cyanDraw.schoolRadius = std::max(
                  cyanDraw.schoolRadius, float(marine::magnitude(delta)) + b.reach);
            }
            draws.push_back(std::move(cyanDraw));
            continue;
          }
          bool allCyan = amberMats.empty() && !cyanMats.empty();
          if (allCyan)
            draw.marineGlowKind = 5;
          draw.specimenTint = allCyan ? std::array<float, 4>{.18f, .92f, 1.25f, 0.f}
                                      : std::array<float, 4>{.95f, .78f, .52f, 0.f};
          draw.reefGlow = allCyan ? std::array<float, 4>{1.45f, 1.45f, 1.45f, 1.f}
                                  : std::array<float, 4>{2.45f, 1.05f, .16f, 1.f};
        } else if (s == Nodules)
          // Glossy wet obsidian-black ferromanganese polymetallic nodules.
          draw.specimenTint = {.16f, .19f, .24f, -.15f};
        else if (s == Clams)
          // Crisp chalky-white Calyptogena vent clams on dark wet basalt.
          draw.specimenTint = {1.06f, 1.06f, 1.02f, 0.f};
        else if (s == Barrel)
          // Rich warm ochre-orange chimney sponges grounded in twilight rock shadows.
          draw.specimenTint = {1.58f, 1.04f, .50f, 0.f};
        else if (s == Tubes)
          // Warm amber-ochre & dusty-lavender tube sponge clusters.
          draw.specimenTint = {1.48f, 1.02f, .64f, 0.f};
        else if (s == Vases)
          // Warm golden-ochre brain/vase sponge colonies on basalt ledges.
          draw.specimenTint = {1.42f, .96f, .58f, 0.f};
        else if (s == Ledge || s == Cave)
          // Neutral dark charcoal volcanic basalt compensating green-cyan water absorption.
          draw.specimenTint = {.70f, .50f, .42f, 0.f};
        else if (s == Polyps) {
          // Subtle photoreal cyan-teal twilight crevice polyp bioluminescence.
          draw.specimenTint = {.62f, .64f, .64f, 0.f};
          draw.reefGlow = {.04f, 1.05f, 1.30f, .96f};
        } else if (s == Prowler) {
          // Dark charcoal-indigo canyon eel with subtle luminous pale-teal pore spots.
          draw.specimenTint = {.26f, .30f, .42f, 0.f};
          draw.reefGlow = {.14f, 1.55f, 1.85f, .92f};
        } else if (s == Holdfast || s == Pods)
          draw.specimenTint = {1.06f, .90f, .56f, 0.f};
        Axis rel = draw.customAnchorD - f.eyeD;
        for (const auto &m : b.matrices) {
          Axis delta = Axis{m.e[12], m.e[13], m.e[14]} - rel;
          draw.schoolRadius = std::max(
              draw.schoolRadius, float(marine::magnitude(delta)) + b.reach);
        }
      }
  }
};
} // namespace planet::specimens
