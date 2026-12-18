#pragma once
#include "asset_paths.hpp"
#include "ground_obstacles.hpp"
#include "pbr_asset.hpp"
#include "planet_ecosystem.hpp"
#include <array>
#include <climits>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <vector>

// Pure-CPU deterministic jungle grove placement and solid obstacle colliders.
// Included by runtime/planet_runner.hpp (after runner_obstacles helpers) and
// reused verbatim by runtime/planet_jungle_props.hpp so rendered transforms and
// physical colliders (Cliff Runner, Human, Survey Bike) share one source of truth.
namespace planet::jungle {

enum Species {
  Arch,
  Outcrop,
  Log,
  Boulder,
  Rosette,
  Fern,
  Shelf,
  Bell,
  Bromeliad,
  Liana,
  ElephantEar,
  Lantern,
  Glider,
  Beetle,
  Amphibian,
  Grazer,
  Count
};

constexpr std::array<const char *, Count> names{
    "jungle-basalt-arch",        "jungle-basalt-outcrop",
    "hollow-nurse-log",          "root-draped-creek-boulder",
    "crimson-rosette-cluster",   "alien-tree-fern-trunk",
    "amber-shelf-fungi-cluster", "amber-nectar-bell-pod",
    "trunk-epiphyte-bromeliad",  "strangler-liana-root-cluster",
    "jade-ribbed-elephant-ear",  "spore-lantern-mushroom-cluster",
    "canopy-wing-glider",        "iridescent-jungle-beetle",
    "creek-crest-amphibian",     "dappled-forest-grazer"};

constexpr int spacing = 84;
using Cell = std::pair<int, int>;
using PackagePtrs = std::array<const pbr_asset::Package *, Count>;

inline bool inRegion(Axis d, bool currentlyIn = false) {
  return dot(d.render(), jungleRegion()) > (currentlyIn ? .9968f : .9978f);
}

inline bool inRange(Axis d, double agl, const Geography &g,
                    bool currentlyActive = false) {
  if (currentlyActive) {
    return agl >= -5. && agl < 420. &&
           dot(d.render(), jungleRegion()) > .9972f &&
           g.sample(d.render()).wet > .28f && g.elevation(d) > -.5f;
  }
  return agl >= -1. && agl < 325. &&
         dot(d.render(), jungleRegion()) > .998f &&
         g.sample(d.render()).wet > .42f && g.elevation(d) > .45f;
}

inline const PackagePtrs &cpuPackages() {
  struct Store {
    std::array<std::optional<pbr_asset::Package>, Count> owned;
    PackagePtrs ptrs{};
    bool ok = false;
    Store() {
#ifdef WORLD_DATA_DIR
      auto dir = std::filesystem::path(WORLD_DATA_DIR).parent_path() / "assets/jungle/cooked";
#else
      auto dir = std::filesystem::path("assets/jungle/cooked");
#endif
      if (!std::filesystem::exists(dir))
        return;
      try {
        for (int i = 0; i < Count; ++i) {
          auto path = dir / (std::string(names[i]) + ".pbrbin");
          if (!std::filesystem::exists(path))
            return;
          owned[i] = pbr_asset::Package::load(path, false);
          ptrs[i] = &(*owned[i]);
        }
        ok = true;
      } catch (...) {
        ptrs.fill(nullptr);
      }
    }
  };
  static const Store store;
  return store.ptrs;
}

inline bool hasPackages(const PackagePtrs &p) {
  for (const auto *pkg : p)
    if (!pkg)
      return false;
  return true;
}

struct Chart {
  Axis up, right, ahead;
  Axis at(double x, double z) const {
    return normalized(up + (right * x + ahead * z) * (1. / radius));
  }
  static Chart regional() {
    Axis d = normalized(axis(jungleRegion()));
    Axis e = normalized(wedge({0, 0, 1}, d));
    return {d, e, wedge(d, e)};
  }
  static Chart patch(Axis root, double bearing) {
    FlightFrame frame;
    frame.place(root.render(), 0, {0, 0, 1}, 0);
    frame.look(bearing, 0);
    return {root, frame.starboard(), frame.heading};
  }
};

struct Pose {
  Axis foot{};
  V3 up{}, back{};
  float scale = 1;
  V3 right() const { return unit(cross(up, back)); }
  Axis point(V3 p) const {
    return foot + axis(right() * p.x + up * p.y + back * p.z) * scale;
  }
};

enum class Support { Ground, Bark, Stone, Patrol, Air };

struct Site {
  Species species;
  Pose pose;
  float phase;
  Support support = Support::Ground;
  std::array<V3, 17>
      trail{}; // Offsets from the supporting mesh pivot, in world metres.
  // Host trunk metadata for bark-seated attachments (Shelf, Bromeliad, Liana)
  // so storm-wind sway stays locked to the trunk with zero detachment.
  Axis hostRoot{};
  float hostHeight = 0.f;
  float attachHeight = 0.f;
  float orbitRx = 12.f, orbitRz = 20.f, orbitSpeed = 0.14f;
  bool heroShowcase = false;

  Pose at(double clock) const {
    Pose p = pose;
    if (support == Support::Air) {
      double a = std::remainder(double(orbitSpeed) * clock + phase, 2 * pi);
      V3 x = pose.right(), z = pose.back;
      p.foot = pose.foot + axis(x * (orbitRx * float(std::sin(a))) +
                                z * (orbitRz * float(std::cos(a))) +
                                pose.up * float(1.5 * std::sin(a * 2)));
      V3 velocity = x * float(orbitRx * std::cos(a)) -
                    z * float(orbitRz * std::sin(a)) +
                    pose.up * float(3 * std::cos(a * 2));
      p.back = unit(velocity) * -1.f;
      V3 side = unit(cross(pose.up, p.back));
      p.up =
          unit(cross(p.back, side) + side * float(.18 + .18 * std::cos(2 * a)));
    } else if (support == Support::Patrol) {
      // A small elliptical patrol has continuous speed and heading through the
      // loop seam.
      double u = std::fmod(clock * .09 + phase, 1.);
      if (u < 0)
        u += 1.;
      float t = float(u * 16.);
      int i = std::min(int(t), 15);
      float f = t - i;
      V3 d = trail[i + 1] - trail[i];
      p.foot = p.foot + axis(trail[i] + d * f);
      V3 tangent = (trail[(i + 1) % 16] - trail[(i + 15) % 16]) * (1.f - f) +
                   (trail[(i + 2) % 16] - trail[i]) * f;
      p.back = unit(tangent * -1.f);
      p.up = unit(cross(p.back, unit(cross(pose.up, p.back))));
    }
    return p;
  }
};

// Sample the outer LOD0 triangles. Moss, bark and braided roots have a
// different contact height at each footfall; their AABBs span empty space.
inline float contactExtent(const pbr_asset::Package &pkg, float x, float z,
                           bool alongX = false) {
  float top = -1e6f;
  auto parts = pkg.evaluateParts();
  const auto &lod = pkg.lods.front();
  for (unsigned s = 0; s < lod.submeshCount; ++s) {
    const auto &sub = pkg.submeshes[lod.firstSubmesh + s];
    const auto &m = parts[sub.partIndex].e;
    auto point = [&](unsigned i) {
      V3 v = pkg.vertices[pkg.indices[i]].pos;
      V3 p{m[0] * v.x + m[4] * v.y + m[8] * v.z + m[12],
           m[1] * v.x + m[5] * v.y + m[9] * v.z + m[13],
           m[2] * v.x + m[6] * v.y + m[10] * v.z + m[14]};
      return alongX ? V3{p.y, p.x, p.z} : p;
    };
    for (unsigned k = sub.firstIndex; k < sub.firstIndex + sub.indexCount;
         k += 3) {
      V3 a = point(k), b = point(k + 1) - a, c = point(k + 2) - a;
      float det = b.x * c.z - b.z * c.x;
      if (std::abs(det) < 1e-9f)
        continue;
      float u = ((x - a.x) * c.z - (z - a.z) * c.x) / det,
            v = (b.x * (z - a.z) - b.z * (x - a.x)) / det;
      if (u >= 0 && v >= 0 && u + v <= 1)
        top = std::max(top, a.y + u * b.y + v * c.y);
    }
  }
  return top;
}

class Grove {
  const Geography &land;
  PackagePtrs assets;
  Chart chart;
  uint32_t seed;
  std::vector<runner_obstacles::ForestTree> trees;
  std::vector<EcosystemQuery::Obstacle> obstacles;
  struct Footprint {
    Axis foot;
    float radius;
  };
  std::vector<Footprint> occupied;

  template <class AssetPtr>
  static PackagePtrs extractPackages(const std::array<AssetPtr, Count> &a) {
    PackagePtrs out{};
    for (int i = 0; i < Count; ++i)
      out[i] = a[i] ? &a[i]->pkg : nullptr;
    return out;
  }

  float roll(unsigned stream) const {
    return runner_obstacles::bioPick(seed, stream);
  }
  float clearance(Axis d, float r, const Footprint *host = nullptr) const {
    if (land.hasOutposts() && land.outpostClearance(d, r))
      return -1.f;
    float gap = 1e5f;
    auto check = [&](Axis p, float width) {
      Axis q = p - d * inner(d, p);
      gap = std::min(gap, float(std::sqrt(inner(q, q))) - width - r);
    };
    for (const auto &t : trees)
      check(t.root, t.height * t.width * .19f);
    for (const auto &o : obstacles)
      check(o.position, o.radiusM);
    for (const auto &o : occupied)
      if (&o != host)
        check(o.foot, o.radius);
    return gap;
  }
  Pose rooted(Axis d, float yaw, float size, float span) const {
    Axis x = normalized(chart.right - d * inner(chart.right, d)),
         z = wedge(d, x);
    auto rise = [&](Axis tangent) {
      return (land.elevation(normalized(d + tangent * (span / radius))) -
              land.elevation(normalized(d - tangent * (span / radius)))) /
             (2 * span);
    };
    V3 normal = unit(d.render() - x.render() * rise(x) - z.render() * rise(z));
    V3 back = chart.right.render() * std::sin(yaw) +
              chart.ahead.render() * std::cos(yaw);
    return {d * (radius + double(land.elevation(d))), normal,
            unit(back - normal * dot(normal, back)), size};
  }
  std::optional<Pose> plant(Species kind, double x, double z, float scale,
                            float yaw, float search = 5.f) {
    const auto &pkg = *assets[kind];
    float halfX = (pkg.boundsHigh.x - pkg.boundsLow.x) * .5f * scale;
    float halfZ = (pkg.boundsHigh.z - pkg.boundsLow.z) * .5f * scale;
    float footprint = std::max(halfX, halfZ);
    std::optional<Pose> best;
    float score = -1e6f;
    bool wetHollow = kind == Boulder || kind == Amphibian;
    for (int i = 0; i < 32; ++i) {
      float angle = 2.39996f * i + roll(kind + 3) * 6.28f;
      float offset = search * std::sqrt(float(i) / 31.f);
      Axis d =
          chart.at(x + std::cos(angle) * offset, z + std::sin(angle) * offset);
      if (clearance(d, footprint) < 0)
        continue;
      Pose p = rooted(d, yaw, scale, std::clamp(footprint, .4f, 4.f));
      float height = float(inner(p.foot, d) - radius);
      if (height < .6f || dot(p.up, d.render()) < .92f ||
          land.sample(d.render()).wet < .40f)
        continue;
      double sink = 0;
      for (V3 edge : {p.right() * halfX, p.right() * -halfX, p.back * halfZ,
                      p.back * -halfZ}) {
        Axis tip = p.foot + axis(edge), axisTip = normalized(tip);
        sink = std::max(sink,
                        inner(tip, axisTip) - radius - land.elevation(axisTip));
      }
      if (sink > std::max(.10f, footprint * .18f))
        continue;
      // Terrestrial fauna use Stage 2 FABRIK per-foot grounding, so avoid
      // vertically sinking them beneath the terrain surface.
      if (kind != Grazer && kind != Amphibian)
        p.foot = p.foot - d * (sink + .012 * std::min(footprint, 2.f));
      float rank = -offset - (wetHollow ? 4.f * height : 0.f);
      if (rank > score) {
        score = rank;
        best = p;
      }
      if (!wetHollow && best)
        break;
    }
    if (best) {
      sites.push_back(
          {kind, *best, roll(unsigned(sites.size()) + 115) * 6.28f});
      occupied.push_back({best->foot, footprint * .82f});
    }
    return best;
  }
  void outcropColony(double x, double z, float size, float yaw) {
    auto stone = plant(Outcrop, x, z, size, yaw, 6.f);
    if (!stone)
      return;
    static const float flank = contactExtent(*assets[Outcrop], .5f, 0, true);
    if (flank <= 0)
      return;
    Axis d = normalized(stone->point({flank + .18f, 0, 0}));
    Pose collar = rooted(d, yaw, .68f * size, .8f);
    if (clearance(d, collar.scale, &occupied.back()) >= 0) {
      Site liana{Liana, collar, roll(13)};
      liana.hostRoot = stone->foot;
      liana.hostHeight = 4.2f * size;
      liana.attachHeight = .6f;
      sites.push_back(liana);
      occupied.push_back({collar.foot, collar.scale});
    }
  }
  void logColony(double x, double z, float size, float yaw) {
    auto p = plant(Log, x, z, size, yaw, 3.5f);
    if (!p)
      return;
    p->foot = p->foot - normalized(p->foot) * (.16 * size);
    sites.back().pose = *p;
    Site beetle{Beetle, *p, roll(27), Support::Patrol};
    beetle.pose.scale = 1.14f;
    static const auto local = [&] {
      std::array<V3, 17> path{};
      for (int i = 0; i <= 16; ++i) {
        double a = (i % 16) * (2 * pi / 16);
        float u = float(.12 * std::sin(a)), v = float(.46 * std::cos(a) - .35);
        float y = contactExtent(*assets[Log], u, v);
        if (y < 0)
          throw std::runtime_error(
              "Nurse log no longer supports its beetle patrol");
        path[i] = {u, y - .003f, v};
      }
      return path;
    }();
    for (size_t i = 0; i < local.size(); ++i)
      beetle.trail[i] = (p->point(local[i]) - p->foot).render();
    sites.push_back(beetle);
    static const float bark = contactExtent(*assets[Log], .70f, .85f, true);
    if (bark > 0) {
      Pose shelf{p->point({bark, .70f, .85f}), p->up, p->right() * -1.f, .54f};
      shelf.foot = shelf.foot +
                   axis(p->right()) *
                       (assets[Shelf]->boundsHigh.z * shelf.scale * .88f);
      Site bracket{Shelf, shelf, roll(32), Support::Bark};
      bracket.hostRoot = p->foot;
      bracket.hostHeight = 1.83f * size;
      bracket.attachHeight = .70f * size;
      sites.push_back(bracket);
    }
  }
  void rootBeetle(const Pose &collar) {
    static const auto path = [&] {
      std::array<V3, 17> points{};
      for (int spoke = 0; spoke < 12; ++spoke) {
        float a = float(spoke * pi / 6);
        bool supported = true;
        for (size_t i = 0; i < points.size(); ++i) {
          double phase = (i % 16) * 2 * pi / 16;
          float r = .73f + .14f * std::cos(phase), w = .032f * std::sin(phase);
          float x = r * std::cos(a) - w * std::sin(a),
                z = r * std::sin(a) + w * std::cos(a);
          float y = contactExtent(*assets[Liana], x, z);
          if (y < 0 || y > .95f ||
              (i && std::abs(y - points[i - 1].y) > .12f)) {
            supported = false;
            break;
          }
          points[i] = {x, y - .002f, z};
        }
        if (supported)
          return std::optional{points};
      }
      return std::optional<decltype(points)>{};
    }();
    if (!path)
      return;
    Site beetle{Beetle, collar, roll(52), Support::Patrol};
    beetle.pose.scale = .84f;
    for (size_t i = 0; i < path->size(); ++i)
      beetle.trail[i] = (collar.point((*path)[i]) - collar.foot).render();
    sites.push_back(beetle);
  }
  void attach(const runner_obstacles::ForestTree &tree, Species kind,
              V3 outward, float height) {
    V3 side = unit({dot(outward, tree.x), 0, dot(outward, tree.z)});
    float r = tree.height * .32f;
    V3 origin = side * r + V3{0, height, 0};
    bool perch = kind == Glider;
    runner_obstacles::ObstacleRayHit hit;
    if (perch) {
      for (float crown : {.25f, .43f, .67f}) {
        for (float fraction : {.13f, .19f, .11f, .075f}) {
          origin =
              side * (tree.height * fraction) + V3{0, tree.height * crown, 0};
          hit = runner_obstacles::barkContact(tree, origin, {0, -1, 0},
                                              tree.height * (crown - .09f), true);
          if (hit.found && hit.normal.y > .42f)
            break;
          hit.found = false;
        }
        if (hit.found)
          break;
      }
    } else
      hit = runner_obstacles::barkContact(tree, origin, side * -1.f, 2 * r);
    if (!hit.found)
      return;
    auto world = [&](V3 q) {
      return tree.x * q.x + tree.up * q.y + tree.z * q.z;
    };
    V3 face = world(side), normal = world(hit.normal);
    Pose p{tree.root + axis(world(hit.point)), tree.up, face * -1.f, 1.f};
    if (perch) {
      p.up = normal;
      p.back = unit(p.back - normal * dot(p.back, normal));
      p.scale = 1.65f;
    } else {
      float rear = assets[kind]->boundsHigh.z;
      p.foot = p.foot + axis(face) * (rear * (kind == Shelf ? .78 : .42));
    }
    Site attached{kind, p, roll(kind + 19) * 6.28f, Support::Bark};
    attached.hostRoot = tree.root;
    attached.hostHeight = tree.height;
    attached.attachHeight = std::max(0.f, hit.point.y);
    sites.push_back(attached);
  }
  void trunkColony(double x, double z, bool upper = false) {
    Axis target = chart.at(x, z);
    const runner_obstacles::ForestTree *host = nullptr;
    double nearest = 25. * 25.;
    for (const auto &t : trees) {
      Axis diff = t.root - target * inner(t.root, target);
      double d = inner(diff, diff);
      if (t.height > 9 && d < nearest) {
        nearest = d;
        host = &t;
      }
    }
    if (!host)
      return;
    V3 facing =
        unit((chart.up * inner(host->root, chart.up) - host->root).render());
    facing = unit(facing - host->up * dot(facing, host->up));
    if (upper) {
      attach(*host, Shelf, facing, host->height * .26f);
      attach(*host, Bromeliad, unit(facing + cross(facing, host->up) * .55f),
             host->height * .32f);
      return;
    }
    attach(*host, Shelf, unit(facing - cross(facing, host->up) * .6f), 2.8f);
    attach(*host, Bromeliad, unit(facing + cross(facing, host->up) * .55f),
           3.55f);
    V3 shoulder = unit(chart.ahead.render() * .5f - chart.right.render() * .866f);
    attach(*host, Glider, shoulder, 0);
    facing = unit(facing - cross(facing, host->up) * .35f);
    auto hit = runner_obstacles::barkContact(
        *host,
        {dot(facing, host->x) * host->height * .3f, .9f,
         dot(facing, host->z) * host->height * .3f},
        {-dot(facing, host->x), 0, -dot(facing, host->z)}, host->height * .6f);
    if (hit.found) {
      Axis d =
          normalized(host->root + axis(host->x * hit.point.x +
                                       host->z * hit.point.z - facing * .08f));
      Pose collar = rooted(d, roll(9) * 6.28f, 1.12f, .8f);
      collar.foot = collar.foot - d * .26;
      Site liana{Liana, collar, roll(12)};
      liana.hostRoot = host->root;
      liana.hostHeight = host->height;
      liana.attachHeight = .9f;
      sites.push_back(liana);
      rootBeetle(collar);
    }
  }

public:
  std::vector<Site> sites;
  Grove(const Geography &g, const PackagePtrs &a, EcosystemQuery &query,
        Chart c, uint32_t key, float reach = 68.f)
      : land(g), assets(a), chart(c), seed(key) {
    runner_obstacles::gatherForestTrees(g, c.up, trees, 0, reach);
    obstacles = query.obstaclesNear(c.up, reach);
  }
  template <class AssetPtr>
  Grove(const Geography &g, const std::array<AssetPtr, Count> &a,
        EcosystemQuery &query, Chart c, uint32_t key, float reach = 68.f)
      : Grove(g, extractPackages(a), query, c, key, reach) {}

  void floor() {
    logColony(-3.5, 6.9, 1.05f, 1.1f);
    outcropColony(-7.7, 19, 1.30f, .4f);
    plant(Grazer, -5.2, 20.8, .96f, -1.15f, 5);
    if (auto stone = plant(Boulder, 4.2, 11, .86f, 2.3f)) {
      const auto &pkg = *assets[Boulder];
      float h = contactExtent(pkg, 0, 0);
      float dx =
          (contactExtent(pkg, .09f, 0) - contactExtent(pkg, -.09f, 0)) / .18f;
      float dz =
          (contactExtent(pkg, 0, .09f) - contactExtent(pkg, 0, -.09f)) / .18f;
      V3 up = unit(stone->up - stone->right() * dx - stone->back * dz);
      if (h > 0 && dot(up, stone->up) > .70f)
        sites.push_back({Amphibian,
                         {stone->point({0, h - .008f, 0}), up,
                          unit(stone->back - up * dot(up, stone->back)), .94f},
                         roll(51),
                         Support::Stone});
    }
    plant(Amphibian, .8, 8.8, 1.15f, 1.2f, 2);
    plant(Lantern, -1.4, 8.5, 1.08f, .6f, 2);
    plant(Bell, 1.7, 9.5, 1.17f, 2.1f, 2);
    plant(Rosette, -6.9, 10, 1.24f, .35f);
    plant(Rosette, 3.1, 7.6, 1.32f, 2.1f);
    plant(ElephantEar, 6.0, 7.4, 1.24f, -1.f);
    plant(Fern, -1.8, 19.8, 1.78f, 1.8f);
    plant(Fern, 7.6, 25.5, 2.02f, .4f, 8);
    trunkColony(4.8, 12.6);
    trunkColony(16.4, 17.3, true);
  }
  void canopy() {
    plant(Arch, -14, 38, 1.25f, .42f, 9);
    plant(Fern, 13, 64, 3.6f, 1.9f, 12);
    plant(Fern, -22, 78, 2.95f, .5f, 12);
    for (int i = 0; i < 3; ++i) {
      auto p = rooted(chart.at(-21. + i * 6.4, 34. + i * 9.5), 1.50f + i * .27f,
                      1.18f, .8f);
      p.foot = p.foot + axis(normalized(p.foot).render()) * (53. + i * 2.6);
      sites.push_back({Glider, p, .38f + i * .72f, Support::Air});
    }
  }
  void faunaHero() {
    // Front-3/4 sunlit mossy jungle clearing staging all 4 rigged Jungle fauna:
    // 1) Foreground-left hollow nurse log with crawling Iridescent Jungle Beetle.
    if (auto p = plant(Log, -1.75, 4.15, 0.82f, 0.62f, 2.0f)) {
      p->foot = p->foot - normalized(p->foot) * (.14 * 0.82);
      sites.back().pose = *p;
      Site beetle{Beetle, *p, 0.28f, Support::Patrol};
      beetle.pose.scale = 1.72f;
      beetle.heroShowcase = true;
      static const auto local = [&] {
        std::array<V3, 17> path{};
        for (int i = 0; i <= 16; ++i) {
          double a = (i % 16) * (2 * pi / 16);
          float u = float(.11 * std::sin(a)), v = float(.42 * std::cos(a) - .32);
          float y = contactExtent(*assets[Log], u, v);
          path[i] = {u, std::max(0.f, y) - .002f, v};
        }
        return path;
      }();
      for (size_t i = 0; i < local.size(); ++i)
        beetle.trail[i] = (p->point(local[i]) - p->foot).render();
      sites.push_back(beetle);
    }
    // 2) Foreground-right mossy creek boulder with Creek-Crest Amphibian on top,
    //    plus a second amphibian crouched in the damp sunlit creek-edge hollow.
    if (auto stone = plant(Boulder, 1.75, 4.35, 0.68f, 1.85f, 2.0f)) {
      const auto &pkg = *assets[Boulder];
      float h = contactExtent(pkg, 0, 0);
      float dx =
          (contactExtent(pkg, .09f, 0) - contactExtent(pkg, -.09f, 0)) / .18f;
      float dz =
          (contactExtent(pkg, 0, .09f) - contactExtent(pkg, 0, -.09f)) / .18f;
      V3 up = unit(stone->up - stone->right() * dx - stone->back * dz);
      if (h > 0 && dot(up, stone->up) > .65f) {
        Site amp{Amphibian,
                 {stone->point({0, h - .004f, 0}), up,
                  unit(stone->back - up * dot(up, stone->back)), 1.32f},
                 0.45f,
                 Support::Stone};
        amp.heroShowcase = true;
        sites.push_back(amp);
      }
    }
    if (plant(Amphibian, 0.72, 3.65, 1.24f, 0.72f, 1.8f))
      sites.back().heroShowcase = true;
    // 3) Center-midground Dappled Forest Grazer in open sunlit mossy clearing
    //    (3/4 side profile facing front-right with alert perked ears toward viewer).
    if (plant(Grazer, -0.05, 6.35, 1.05f, -2.25f, 2.2f))
      sites.back().heroShowcase = true;
    // 4) Canopy-Wing Glider banking in 3/4 flight through sunlit canopy shafts
    //    with unfolded cambered amber wings, aft-tucked legs, and leaf rudder.
    {
      auto p = rooted(chart.at(0.35, 6.8), 2.15f, 1.28f, 0.8f);
      p.foot = p.foot + axis(normalized(p.foot).render()) * 2.45;
      Site glider{Glider, p, 1.12f, Support::Air};
      glider.orbitRx = 1.9f;
      glider.orbitRz = 2.1f;
      glider.orbitSpeed = 0.22f;
      glider.heroShowcase = true;
      sites.push_back(glider);
    }
    // Framing jungle flora clear of the 4 hero creatures.
    plant(Lantern, -0.75, 4.35, 0.90f, 0.4f, 1.8f);
    plant(Bell, 3.15, 5.6, 1.05f, 1.8f, 2.f);
    plant(Rosette, -4.3, 6.8, 1.15f, 0.5f, 2.5f);
    plant(ElephantEar, 4.2, 7.2, 1.12f, -0.8f, 2.5f);
    trunkColony(5.8, 10.6);
  }
  void wild() {
    float yaw = roll(1) * 6.28f;
    if (roll(2) < .15f)
      plant(Arch, 0, 0, .77f + .45f * roll(4), yaw, 9);
    else if (roll(2) < .44f)
      outcropColony(0, 0, .64f + .75f * roll(4), yaw);
    else if (roll(2) < .72f)
      logColony(0, 0, .68f + .45f * roll(4), yaw);
    else
      plant(Boulder, 0, 0, .7f + roll(4) * .4f, yaw);
    for (unsigned i = 0; i < 4 + unsigned(roll(5) * 5); ++i) {
      float a = roll(16 + i) * 6.28f, r = 3 + 12 * roll(36 + i);
      Species kind =
          std::array<Species, 6>{Rosette, ElephantEar, Fern,
                                 Bell,    Lantern,     Amphibian}[unsigned(
              roll(61 + i) * 6)];
      plant(kind, std::sin(a) * r, std::cos(a) * r, .63f + .64f * roll(91 + i),
            a);
    }
    if (roll(9) < .36f)
      trunkColony(5, 8);
    if (roll(10) < .25f)
      plant(Grazer, 6, -4, .9f + .23f * roll(11), yaw);
  }
};

inline bool isObstacleSpecies(Species s) {
  return s == Arch || s == Outcrop || s == Log || s == Boulder || s == Fern;
}

// Deterministic jungle site gather matching planet::jungle::Layer::prepare
// cell-for-cell. Cached per (worldSeed, outpostRevision, cell) for fast queries.
inline void gatherSites(const Geography &g, EcosystemQuery &query,
                        Axis centerDir, double reachM, std::vector<Site> &out,
                        const PackagePtrs *overridePkgs = nullptr) {
  out.clear();
  if (!inRegion(centerDir, true))
    return;
  const PackagePtrs &pkgs = overridePkgs ? *overridePkgs : cpuPackages();
  if (!hasPackages(pkgs))
    return;

  Chart region = Chart::regional();
  double denom = inner(centerDir, region.up);
  if (denom < .99)
    return;
  double k = radius / denom;
  double x = k * inner(centerDir, region.right);
  double z = k * inner(centerDir, region.ahead);
  Cell cell{int(std::floor(x / spacing)), int(std::floor(z / spacing))};

  struct CellCache {
    const Geography *geo = nullptr;
    uint32_t detailSeed = 0;
    uint64_t outpostRev = 0;
    std::map<Cell, std::vector<Site>> groves;
  };
  static thread_local CellCache cache;
  const uint64_t rev = g.outpostChanges().revision;
  if (cache.geo != &g || cache.detailSeed != planet::world.detailSeed ||
      cache.outpostRev != rev) {
    cache.geo = &g;
    cache.detailSeed = planet::world.detailSeed;
    cache.outpostRev = rev;
    cache.groves.clear();
  }
  if (cache.groves.size() > 64)
    cache.groves.clear();

  auto collect = [&](Cell id, Chart c, uint32_t key, void (Grove::*pop)()) {
    auto it = cache.groves.find(id);
    if (it == cache.groves.end()) {
      Grove grove(g, pkgs, query, c, key, pop == &Grove::canopy ? 105.f : 68.f);
      (grove.*pop)();
      it = cache.groves.emplace(id, std::move(grove.sites)).first;
    }
    const double maxDist = reachM + 24.;
    for (const Site &s : it->second) {
      if (g.hasOutposts() && s.support != Support::Air &&
          g.outpostEcology(normalized(s.pose.foot)).cleared)
        continue;
      Axis siteDir = normalized(s.pose.foot);
      Axis diff = siteDir - centerDir;
      if (inner(diff, diff) * double(radius) * radius <= maxDist * maxDist)
        out.push_back(s);
    }
  };

  for (int i = cell.first - 1; i <= cell.first + 1; ++i)
    for (int j = cell.second - 1; j <= cell.second + 1; ++j) {
      uint32_t seed = runner_obstacles::bioSeedAt(i, j, 0, 6);
      double cx = (i + .2 + .6 * runner_obstacles::bioPick(seed, 1)) * spacing;
      double cz = (j + .2 + .6 * runner_obstacles::bioPick(seed, 2)) * spacing;
      if (std::hypot(cx - 260, cz - 4800) < 44 ||
          std::hypot(cx - 1300, cz - 2400) < 45 ||
          std::hypot(cx - 480, cz - 4640) < 52)
        continue;
      if (std::hypot(cx - x, cz - z) > reachM + 92.)
        continue;
      collect({i, j},
              Chart::patch(region.at(cx, cz),
                           runner_obstacles::bioPick(seed, 3) * 2 * pi),
              seed, &Grove::wild);
    }
  double cx = (cell.first + .5) * spacing, cz = (cell.second + .5) * spacing;
  if (std::hypot(cx - 260, cz - 4800) < 145)
    collect({INT_MAX, 0}, Chart::patch(region.at(260, 4800), 1.174), 415,
            &Grove::floor);
  if (std::hypot(cx - 1300, cz - 2400) < 145)
    collect({INT_MAX, 1}, Chart::patch(region.at(1300, 2400), .356), 722,
            &Grove::canopy);
  if (std::hypot(cx - 480, cz - 4640) < 145)
    collect({INT_MAX, 2}, Chart::patch(region.at(480, 4640), -1.55), 881,
            &Grove::faunaHero);
}

// Emit cooked LOD2 triangles for solid jungle landmarks (Arch, Outcrop, Log,
// Boulder, Fern) into Cliff Runner's exact ContactMesh.
inline bool appendContactMesh(cliff_flight::ContactMesh &localObstacles,
                              const runner_obstacles::Pose &here, V3 center,
                              const Geography &geo, EcosystemQuery &query,
                              float woodMargin, double radiusM = 34.,
                              const PlanetVoxels *ground = nullptr) {
  if (!inRegion(here.up, true))
    return false;
  const PackagePtrs &pkgs = cpuPackages();
  if (!hasPackages(pkgs))
    return false;

  std::vector<Site> sites;
  gatherSites(geo, query, here.up, std::max(radiusM, 42.), sites, &pkgs);
  if (sites.empty())
    return false;

  auto toLocal = [&](Axis planetPt) {
    Axis delta = planetPt - here.origin;
    return V3{center.x + float(inner(delta, here.east)),
              center.y + float(inner(delta, here.up)),
              center.z - float(inner(delta, here.north))};
  };

  bool hasBarkObstacle = false;
  for (const Site &s : sites) {
    if (!isObstacleSpecies(s.species))
      continue;
    if (ground && ground->disturbedSurface(normalized(s.pose.foot)))
      continue;
    const auto &pkg = *pkgs[s.species];
    if (pkg.lods.empty())
      continue;
    const bool bark = s.species == Log || s.species == Fern;
    const float boundR = pkg.radius * s.pose.scale;
    const V3 footLocal = toLocal(s.pose.foot);
    const float maxRange = boundR + (bark ? woodMargin + 6.f : 40.f);
    const V3 d = footLocal - center;
    if (d.x * d.x + d.z * d.z > maxRange * maxRange)
      continue;
    if (bark)
      hasBarkObstacle = true;

    const V3 rx = here.local(axis(s.pose.right())) * s.pose.scale;
    const V3 ry = here.local(axis(s.pose.up)) * s.pose.scale;
    const V3 rz = here.local(axis(s.pose.back)) * s.pose.scale;
    // Use coarsest cooked LOD (2200-3500 tris) for exact arch opening, log top,
    // and fluted basalt facets without bloating ContactMesh cell lists.
    const auto &lod = pkg.lods.back();
    const auto parts = pkg.evaluateParts();
    for (uint32_t sm = 0; sm < lod.submeshCount; ++sm) {
      const auto &sub = pkg.submeshes[lod.firstSubmesh + sm];
      const auto &m = parts[sub.partIndex].e;
      auto xform = [&](uint32_t idx) {
        const V3 v = pkg.vertices[pkg.indices[idx]].pos;
        const V3 p{m[0] * v.x + m[4] * v.y + m[8] * v.z + m[12],
                   m[1] * v.x + m[5] * v.y + m[9] * v.z + m[13],
                   m[2] * v.x + m[6] * v.y + m[10] * v.z + m[14]};
        return footLocal + rx * p.x + ry * p.y + rz * p.z;
      };
      // Use generous margin for nurse logs so runner always catches/stands cleanly.
      const float triMargin = s.species == Log ? std::max(woodMargin, 12.f) : woodMargin;
      for (uint32_t k = sub.firstIndex; k + 2 < sub.firstIndex + sub.indexCount;
           k += 3) {
        runner_obstacles::addObstacleTri(localObstacles, xform(k), xform(k + 1),
                                         xform(k + 2), bark, center, triMargin);
      }
    }
  }
  return hasBarkObstacle;
}

// Emit deterministic OBB/cylinder colliders matching exact rendered world poses
// for a single placed jungle Site into `out` (in the caller's tangent frame).
template <class ToLocalPt, class ToLocalVec>
inline void emitSiteObstacles(const Site &s, ToLocalPt &&toLocalPt,
                              ToLocalVec &&toLocalVec,
                              SolidObstacleField &out) {
  if (!isObstacleSpecies(s.species))
    return;
  const float sc = s.pose.scale;
  const V3 base = toLocalPt(s.pose.foot);
  V3 rx = toLocalVec(s.pose.right());
  V3 ry = toLocalVec(s.pose.up);
  V3 rz = toLocalVec(s.pose.back);
  // Orthonormalize in the tangent chart.
  const float ryLen = std::sqrt(dot(ry, ry));
  ry = ryLen > 1e-5f ? ry * (1.f / ryLen) : V3{0, 1, 0};
  rx = rx - ry * dot(rx, ry);
  const float rxLen = std::sqrt(dot(rx, rx));
  rx = rxLen > 1e-5f ? rx * (1.f / rxLen) : V3{1, 0, 0};
  rz = unit(cross(rx, ry));

  if (s.species == Arch) {
    // Two solid fluted basalt pillars + overhead arch bridge, leaving the center
    // span local X in [-1.85*s, +1.65*s], Y in [0, 6.20*s] 100% clear for passage!
    SolidObstacle leftPillar;
    leftPillar.shape = SolidObstacle::Shape::Box;
    leftPillar.center = base + rx * (-3.71f * sc);
    leftPillar.right = rx;
    leftPillar.up = ry;
    leftPillar.forward = rz;
    leftPillar.halfX = 1.79f * sc;
    leftPillar.halfZ = 1.50f * sc;
    leftPillar.minY = -.8f;
    leftPillar.maxY = 6.25f * sc;
    leftPillar.walkableTop = false;
    leftPillar.bark = false;
    out.items.push_back(leftPillar);

    SolidObstacle rightPillar = leftPillar;
    rightPillar.center = base + rx * (3.64f * sc);
    rightPillar.halfX = 1.86f * sc;
    out.items.push_back(rightPillar);

    SolidObstacle lintel = leftPillar;
    lintel.center = base;
    lintel.halfX = 4.55f * sc;
    lintel.halfZ = 1.45f * sc;
    lintel.minY = 6.20f * sc;
    lintel.maxY = 12.0f * sc;
    lintel.walkableTop = true;
    out.items.push_back(lintel);
  } else if (s.species == Log) {
    SolidObstacle logBox;
    logBox.shape = SolidObstacle::Shape::Box;
    logBox.center = base;
    logBox.right = rx;
    logBox.up = ry;
    logBox.forward = rz;
    logBox.halfX = .90f * sc;
    logBox.halfZ = 2.28f * sc;
    logBox.minY = -.35f;
    logBox.maxY = 1.32f * sc;
    logBox.walkableTop = true;
    logBox.bark = true;
    out.items.push_back(logBox);
  } else if (s.species == Outcrop) {
    SolidObstacle rockBox;
    rockBox.shape = SolidObstacle::Shape::Box;
    rockBox.center = base;
    rockBox.right = rx;
    rockBox.up = ry;
    rockBox.forward = rz;
    rockBox.halfX = 1.24f * sc;
    rockBox.halfZ = 1.18f * sc;
    rockBox.minY = -.50f;
    rockBox.maxY = 4.05f * sc;
    rockBox.walkableTop = false;
    rockBox.bark = false;
    out.items.push_back(rockBox);
  } else if (s.species == Boulder) {
    SolidObstacle bBox;
    bBox.shape = SolidObstacle::Shape::Box;
    bBox.center = base;
    bBox.right = rx;
    bBox.up = ry;
    bBox.forward = rz;
    bBox.halfX = 1.04f * sc;
    bBox.halfZ = .66f * sc;
    bBox.minY = -.40f;
    bBox.maxY = 1.62f * sc;
    bBox.walkableTop = true;
    bBox.bark = false;
    out.items.push_back(bBox);
  } else if (s.species == Fern) {
    SolidObstacle trunk;
    trunk.shape = SolidObstacle::Shape::Cylinder;
    trunk.center = base;
    trunk.halfX = .30f * sc;
    trunk.minY = -.30f;
    trunk.maxY = 3.20f * sc;
    trunk.walkableTop = false;
    trunk.bark = true;
    out.items.push_back(trunk);
  }
}

// Populate Human / Survey Bike solid obstacles around `centerDir`:
// Vault buttress trunks, ecosystem rocks/emergents, and placed jungle landmarks.
template <class ToLocalPt, class ToLocalVec>
inline void buildSolidObstacles(const Geography &geo, EcosystemQuery &query,
                                Axis centerDir, double reachM,
                                ToLocalPt &&toLocalPt, ToLocalVec &&toLocalVec,
                                SolidObstacleField &out,
                                const PlanetVoxels *ground = nullptr) {
  out.clear();
  // 1. Biosphere forest / Vault buttress trunks.
  std::vector<runner_obstacles::ForestTree> trees;
  runner_obstacles::gatherForestTrees(geo, centerDir, trees, 0.f, float(reachM));
  for (const auto &t : trees) {
    if (ground && ground->disturbedSurface(normalized(t.root)))
      continue;
    SolidObstacle trunk;
    trunk.shape = SolidObstacle::Shape::Cylinder;
    trunk.center = toLocalPt(t.root);
    // Match cooked Vault buttress bole radius at ground/chest height.
    trunk.halfX = std::max(.32f, t.height * t.width * .088f);
    trunk.minY = -.6f;
    trunk.maxY = std::max(2.5f, t.height * .55f);
    trunk.walkableTop = false;
    trunk.bark = true;
    out.items.push_back(trunk);
  }

  // 2. Ecosystem rocks, boulders, and emergent trees.
  const auto eco = query.obstaclesNear(centerDir, reachM);
  for (const auto &o : eco) {
    if (ground && ground->disturbedSurface(normalized(o.position)))
      continue;
    SolidObstacle obs;
    obs.shape = SolidObstacle::Shape::Cylinder;
    obs.center = toLocalPt(o.position);
    const bool isTree =
        o.kind == EcosystemQuery::Kind::Tree || o.species == field::emergentTree;
    obs.halfX = isTree ? std::max(.42f, o.scale * .14f) : std::max(.35f, o.radiusM * .78f);
    obs.minY = -.6f;
    obs.maxY = std::max(1.5f, o.heightM);
    obs.walkableTop = !isTree && o.heightM <= 1.6f;
    obs.bark = isTree;
    out.items.push_back(obs);
  }

  // 3. Placed jungle hero landmarks (Arch pillars + lintel, Nurse Logs, Outcrops, Boulders, Tree-Fern trunks).
  if (inRegion(centerDir, true)) {
    std::vector<Site> sites;
    gatherSites(geo, query, centerDir, reachM, sites);
    for (const Site &s : sites) {
      if (ground && ground->disturbedSurface(normalized(s.pose.foot)))
        continue;
      emitSiteObstacles(s, toLocalPt, toLocalVec, out);
    }
  }
}

} // namespace planet::jungle
