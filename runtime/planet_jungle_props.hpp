#pragma once
#include "asset_paths.hpp"
#include "planet_biosphere.hpp"
#include "planet_jungle_fauna.hpp"
#include "planet_props.hpp"
#include "planet_runner.hpp"
#include <optional>

namespace planet::jungle {
using Packages = std::array<std::shared_ptr<pbr_asset::GpuAsset>, Count>;

inline std::optional<creature::JungleRigKind> rigKindFor(Species s) {
  switch (s) {
  case Grazer:
    return creature::JungleRigKind::DappledForestGrazer;
  case Glider:
    return creature::JungleRigKind::CanopyWingGlider;
  case Amphibian:
    return creature::JungleRigKind::CreekCrestAmphibian;
  case Beetle:
    return creature::JungleRigKind::IridescentJungleBeetle;
  default:
    return std::nullopt;
  }
}

class Layer {
  Packages assets{};
  std::future<pbr_asset::PreparedUpload> pending;
  int loaded = 0;
  bool assetsResident = false, habitatActive = false, loadFailed = false;
  bool load(bool settle) {
    if (loadFailed)
      return false;
    auto dir = fs::path(WORLD_DATA_DIR).parent_path() / "assets/jungle/cooked";
    while (loaded < Count) {
      if (!pending.valid()) {
        auto path = dir / (std::string(names[loaded]) + ".pbrbin");
        pending = std::async(std::launch::async,
                             pbr_asset::PreparedUpload::read, path);
      }
      if (!settle && pending.wait_for(std::chrono::seconds(0)) !=
                         std::future_status::ready)
        return false;
      try {
        auto upload = pending.get();
        if (auto rk = rigKindFor(Species(loaded)))
          jungle_fauna::bindPackageSkin(upload.package, *rk);
        assets[loaded] = std::make_shared<pbr_asset::GpuAsset>(std::move(upload));
      } catch (const std::exception &e) {
        std::fprintf(stderr, "jungle props disabled: %s\n", e.what());
        loadFailed = true;
        return false;
      }
      ++loaded;
      if (!settle)
        break;
    }
    return loaded == Count;
  }
  std::unique_ptr<EcosystemQuery> query;
  std::map<Cell, std::vector<Site>> groves;
  std::vector<Site> active;
  std::vector<std::optional<jungle_fauna::FaunaController>> controllers;
  std::vector<size_t> animatedFauna;
  Cell previous{};
  uint64_t casterRevision = 0;
  uint64_t terrainRevision = 0, outpostRevision = 0;
  static void assignStatic(PropInstance &inst, const Site &s) {
    const Pose &p = s.pose;
    inst.customAnchorD = p.foot;
    inst.customUp = p.up;
    inst.customRight = p.right();
    inst.customForward = p.back;
    inst.dir = normalized(p.foot).render();
    inst.altitude = std::sqrt(inner(p.foot, p.foot)) - radius;
  }
  static void updateFaunaInstance(PropInstance &inst, const Site &s,
                                  jungle_fauna::FaunaController &ctrl,
                                  const Geography &g, double time,
                                  const Axis *observerD,
                                  const V3 *observerVel) {
    Axis worldFoot{};
    V3 up{}, back{};
    auto groundAt = [&g](Axis n) { return double(g.elevation(n)); };
    switch (ctrl.kind) {
    case creature::JungleRigKind::DappledForestGrazer:
      ctrl.updateGrazer(time, s.pose.foot, s.pose.up, s.pose.back, s.pose.scale,
                        groundAt, observerD, observerVel, inst.boneMatrices,
                        worldFoot, up, back);
      break;
    case creature::JungleRigKind::CanopyWingGlider:
      if (s.support == Support::Air) {
        ctrl.updateGliderAir(time, s.pose.foot, s.pose.up, s.pose.back,
                             s.orbitRx, s.orbitRz, s.orbitSpeed,
                             inst.boneMatrices, worldFoot, up, back);
      } else {
        ctrl.updateGliderPerch(time, s.pose.foot, s.pose.up, s.pose.back,
                               observerD, observerVel, inst.boneMatrices,
                               worldFoot, up, back);
      }
      break;
    case creature::JungleRigKind::CreekCrestAmphibian:
      ctrl.updateAmphibian(time, s.pose.foot, s.pose.up, s.pose.back,
                           s.pose.scale, s.support == Support::Stone, groundAt,
                           observerD, observerVel, inst.boneMatrices, worldFoot,
                           up, back);
      break;
    case creature::JungleRigKind::IridescentJungleBeetle: {
      Pose p = s.at(time);
      ctrl.updateBeetle(time, p.foot, p.up, p.back, observerD, observerVel,
                        inst.boneMatrices, worldFoot, up, back);
      break;
    }
    default:
      assignStatic(inst, s);
      return;
    }
    inst.customAnchorD = worldFoot;
    inst.customUp = up;
    inst.customForward = back;
    inst.customRight = unit(cross(up, back));
    inst.dir = normalized(worldFoot).render();
    inst.altitude = std::sqrt(inner(worldFoot, worldFoot)) - radius;
  }
  flora::UnderstoryMask mask;
  void refreshMask(Chart region, Axis center) {
    constexpr int side = flora::UnderstoryMask::side;
    std::vector<unsigned char> coverage(side * side, 0);
    mask.center = center * radius;
    mask.east = region.right.render();
    mask.north = region.ahead.render();
    for (const Site &s : active) {
      if (s.support != Support::Ground)
        continue;
      Axis offset = s.pose.foot - mask.center;
      float cx = side * .5f + float(inner(offset, region.right)),
            cy = side * .5f + float(inner(offset, region.ahead));
      const auto &pkg = assets[s.species]->pkg;
      float extent = std::max(pkg.boundsHigh.x - pkg.boundsLow.x,
                              pkg.boundsHigh.z - pkg.boundsLow.z) *
                     .5f * s.pose.scale;
      // Fallen crowns, exposed rock, hero foliage and grazing lawns interrupt
      // the taller procedural understory so shadow casters stay crisp.
      float r = extent + (s.species == Grazer      ? 4.2f
                          : s.species == Log       ? 2.2f
                          : (s.species == ElephantEar || s.species == Rosette)
                              ? 2.15f
                              : 1.15f);
      for (int y = std::max(0, int(cy - r - 1));
           y < std::min(side, int(cy + r + 2)); ++y)
        for (int x = std::max(0, int(cx - r - 1));
             x < std::min(side, int(cx + r + 2)); ++x) {
          float edge = std::clamp(
              r + .6f - std::hypot(x + .5f - cx, y + .5f - cy), 0.f, 1.f);
          auto &v = coverage[y * side + x];
          v = std::max(v, static_cast<unsigned char>(255 * edge));
        }
    }
    if (!mask.texture) {
      glCreateTextures(GL_TEXTURE_2D, 1, &mask.texture);
      glTextureStorage2D(mask.texture, 1, GL_R8, side, side);
      glTextureParameteri(mask.texture, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
      glTextureParameteri(mask.texture, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
      glTextureParameteri(mask.texture, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
      glTextureParameteri(mask.texture, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    }
    glTextureSubImage2D(mask.texture, 0, 0, 0, side, side, GL_RED,
                        GL_UNSIGNED_BYTE, coverage.data());
  }

public:
  ~Layer() {
    if (mask.texture)
      glDeleteTextures(1, &mask.texture);
  }
  const flora::UnderstoryMask *clearings() const {
    return habitatActive && query ? &mask : nullptr;
  }
  static bool inRegion(Axis d, bool currentlyIn = false) {
    return jungle::inRegion(d, currentlyIn);
  }
  static bool inRange(Axis d, double agl, const Geography &g,
                      bool currentlyActive = false) {
    return jungle::inRange(d, agl, g, currentlyActive);
  }
  uint64_t obstacleRevision() const { return casterRevision; }
  void brushFauna(flora::BrushBodies &bodies, Axis eyeD, double time) const {
    if (!habitatActive || active.empty())
      return;
    int slot = int(bodies.size()) - 1;
    uint64_t seq = 0x4A4E474C00000000ull; // "JNGL"
    for (size_t i = 0; i < active.size() && slot >= 12; ++i) {
      const Site &s = active[i];
      if (s.species != Grazer && s.species != Amphibian)
        continue;
      if (s.support == Support::Stone)
        continue;
      Pose p = s.at(time);
      Axis diff = p.foot - eyeD;
      if (inner(diff, diff) > 88. * 88.)
        continue;
      while (slot >= 12 && bodies[slot].radius > 0.f)
        --slot;
      if (slot < 12)
        break;
      const bool grazer = s.species == Grazer;
      const float pulse = 0.25f + 0.25f * std::sin(float(time * 2.2) + s.phase);
      bodies[slot--] = {p.foot,
                        V3{},
                        (grazer ? 1.15f : 0.45f) * s.pose.scale,
                        (grazer ? 1.65f : 0.55f) * s.pose.scale,
                        grazer ? pulse : 0.15f * pulse,
                        flora::BodyType::Fauna,
                        seq | uint64_t(i + 1)};
    }
  }
  void prepare(const RenderFrame &frame, double agl, const Geography &g,
               const PlanetVoxels &voxels, PropRenderer &renderer,
               bool settle, const Axis *observerD = nullptr,
               const V3 *observerVel = nullptr) {
    Axis d = normalized(frame.eyeD);
    auto &instances = renderer.habitatInstances();
    assetsResident = inRegion(d, assetsResident);
    habitatActive =
        !loadFailed && assetsResident && inRange(d, agl, g, habitatActive);
    if (!habitatActive) {
      // The habitat instance list is shared with the woodland props, which
      // refill it every frame. Release it only while it holds jungle sites:
      // counting another habitat's instances as a jungle change bumped the
      // caster revision each frame, which re-rastered every weathering
      // obstacle layer and refilled the middle shadow cascade off-cadence.
      if (!active.empty() || !groves.empty()) {
        ++casterRevision;
        instances.clear();
        active.clear();
        controllers.clear();
        animatedFauna.clear();
        groves.clear();
      }
      // Keep the 16 cooked GPU assets resident across the broader jungle region
      // so stepping across a ridge or climbing past 325 m AGL never hitches.
      if (!assetsResident && (loaded || pending.valid())) {
        if (pending.valid()) {
          if (pending.wait_for(std::chrono::seconds(0)) !=
              std::future_status::ready)
            return;
          try {
            (void)pending.get();
          } catch (...) {
          }
          pending = {};
        }
        loaded = 0;
        assets = {};
        query.reset();
        if (mask.texture)
          glDeleteTextures(1, &mask.texture);
        mask = {};
      }
      return;
    }
    bool first = !query || groves.empty();
    if (!query) {
      if (!load(settle))
        return;
      query = std::make_unique<EcosystemQuery>(g);
    }
    Chart region = Chart::regional();
    double k = radius / inner(d, region.up);
    double x = k * inner(d, region.right), z = k * inner(d, region.ahead);
    Cell cell{int(std::floor(x / spacing)), int(std::floor(z / spacing))};
    const auto &edits = g.outpostChanges();
    size_t firstChange = edits.history.size();
    if (outpostRevision != edits.revision) {
      while (firstChange && edits.history[firstChange-1].revision > outpostRevision)
        --firstChange;
      outpostRevision = edits.revision;
    }
    bool nearbyEdit = std::any_of(edits.history.begin()+firstChange, edits.history.end(),
        [&](const auto &c) { return c.intersects(d, 4.*spacing); });
    if (first || cell != previous || nearbyEdit) {
      ++casterRevision;
      previous = cell;
      std::vector<Cell> wanted;
      auto include = [&](Cell id, Chart chart, uint32_t seed,
                         void (Grove::*populate)()) {
        wanted.push_back(id);
        if (auto found = groves.find(id); found != groves.end()) {
          bool changed = std::any_of(edits.history.begin()+firstChange, edits.history.end(),
              [&](const auto &c) { return c.intersects(chart.up, 110.); });
          if (!changed) return;
          groves.erase(found);
        }
        Grove grove(g, assets, *query, chart, seed,
                    populate == &Grove::canopy ? 105.f : 68.f);
        (grove.*populate)();
        groves.emplace(id, std::move(grove.sites));
      };
      for (int i = cell.first - 1; i <= cell.first + 1; ++i)
        for (int j = cell.second - 1; j <= cell.second + 1; ++j) {
          uint32_t seed = runner_obstacles::bioSeedAt(i, j, 0, 6);
          double cx =
              (i + .2 + .6 * runner_obstacles::bioPick(seed, 1)) * spacing;
          double cz =
              (j + .2 + .6 * runner_obstacles::bioPick(seed, 2)) * spacing;
          if (std::hypot(cx - 260, cz - 4800) < 44 ||
              std::hypot(cx - 1300, cz - 2400) < 45 ||
              std::hypot(cx - 480, cz - 4640) < 52)
            continue;
          include({i, j},
                  Chart::patch(region.at(cx, cz),
                               runner_obstacles::bioPick(seed, 3) * 2 * pi),
                  seed, &Grove::wild);
        }
      double cx = (cell.first + .5) * spacing,
             cz = (cell.second + .5) * spacing;
      if (std::hypot(cx - 260, cz - 4800) < 145)
        include({INT_MAX, 0}, Chart::patch(region.at(260, 4800), 1.174), 415,
                &Grove::floor);
      if (std::hypot(cx - 1300, cz - 2400) < 145)
        include({INT_MAX, 1}, Chart::patch(region.at(1300, 2400), .356), 722,
                &Grove::canopy);
      if (std::hypot(cx - 480, cz - 4640) < 145)
        include({INT_MAX, 2}, Chart::patch(region.at(480, 4640), -1.55), 881,
                &Grove::faunaHero);
      for (auto it = groves.begin(); it != groves.end();) {
        if (std::find(wanted.begin(), wanted.end(), it->first) == wanted.end())
          it = groves.erase(it);
        else
          ++it;
      }
      active.clear();
      controllers.clear();
      animatedFauna.clear();
      instances.clear();
      for (const auto &entry : groves)
        for (const Site &s : entry.second) {
          if (g.hasOutposts() && s.support != Support::Air &&
              g.outpostEcology(normalized(s.pose.foot)).cleared) continue;
          active.push_back(s);
          auto &inst = instances.emplace_back();
          inst.asset = assets[s.species];
          inst.scale = s.pose.scale;
          inst.useCustomTransform = true;
          inst.parkedVehicle = (s.support != Support::Air &&
                                s.support != Support::Patrol &&
                                s.species < Glider);
          inst.windSway = s.species == Rosette || s.species == ElephantEar ||
                          s.species == Fern || s.species == Bell ||
                          s.species == Shelf || s.species == Bromeliad ||
                          s.species == Liana;
          inst.windMode = (s.species == Shelf || s.species == Bromeliad) ? 1
                        : s.species == Bell                              ? 2
                        : s.species == Liana                             ? 3
                                                                         : 0;
          inst.windFlex = s.species == Shelf       ? 0.35f
                        : s.species == Bromeliad   ? 0.95f
                        : s.species == Liana       ? 0.70f
                                                   : 1.0f;
          inst.reactiveUnderstory = s.species == Rosette ||
                                    s.species == ElephantEar ||
                                    s.species == Fern;
          inst.hostRoot = s.hostRoot;
          inst.hostHeight = s.hostHeight;
          inst.attachHeight = s.attachHeight;
          inst.windPhase = s.phase;
          inst.nectarBell = s.species == Bell;
          inst.biolumKind = s.species == Lantern ? 1
                          : s.species == Shelf   ? 2
                          : s.species == Bell    ? 3
                                                 : 0;
          inst.waxyLeaves = s.species == Rosette || s.species == ElephantEar ||
                            s.species == Fern || s.species == Bell ||
                            s.species == Bromeliad;
          inst.mossyProp = s.species == Arch || s.species == Outcrop ||
                           s.species == Log || s.species == Boulder ||
                           s.species == Liana;
          inst.iridescentCarapace = s.species == Beetle;
          inst.faunaPose = 0; // Pure Stage 2 GPU Point-Skeleton skinning for fauna!
          if (auto rk = rigKindFor(s.species)) {
            controllers.emplace_back(std::in_place, *rk, s.phase,
                                     s.support == Support::Bark, s.heroShowcase);
            animatedFauna.push_back(instances.size() - 1);
            updateFaunaInstance(inst, s, *controllers.back(), g, frame.time,
                                observerD, observerVel);
          } else {
            controllers.emplace_back(std::nullopt);
            assignStatic(inst, s);
          }
        }
      refreshMask(region, region.at(cx, cz));
      terrainRevision = ~voxels.revision();
    }
    for (size_t i : animatedFauna)
      updateFaunaInstance(instances[i], active[i], *controllers[i], g,
                          frame.time, observerD, observerVel);
    if (terrainRevision != voxels.revision()) {
      terrainRevision = voxels.revision();
      for (auto &inst : instances) {
        Axis site = normalized(inst.anchorD());
        inst.excavated = voxels.disturbedSurface(site);
      }
    }
  }
};
} // namespace planet::jungle
