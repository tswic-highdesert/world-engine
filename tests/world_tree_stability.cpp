// Streamed trees and props must stay put while the observer moves.
//
// A 50-point path crosses scatter cell boundaries in woodland, riparian,
// desert and highland country, and over biosphere forest. Every tree and prop
// that is streamed at two consecutive points must sit at the same world
// position (to 1e-4 m), and a layer must not repopulate when the observer only
// shuffles across a cell edge.
#include "biome_walk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <unordered_map>

namespace {
using namespace planet;
using biome_walk::require;

struct Instance {
  int kind;
  Axis foot;
};

// One streamed layer as the test sees it.
struct Probe {
  std::string name;
  std::function<std::vector<Instance>()> instances;
  std::function<uint64_t()> populations;
  // The layer's streaming key at a direction, to find cell edges on the path.
  std::function<std::array<int64_t, 3>(Axis)> key;
  double margin; // Metres the layer holds a cell past its edge.
};

double metres(Axis a, Axis b) {
  Axis d = a - b;
  return std::sqrt(inner(d, d));
}

// The largest distance from an instance streamed at both points to its twin.
double maxDelta(const std::vector<Instance> &before, const std::vector<Instance> &after,
                Axis eyeBefore, Axis eyeAfter, double innerM, size_t &compared) {
  // Hash the earlier set on a 2 m world grid.
  std::unordered_map<int64_t, std::vector<const Instance *>> grid;
  auto cellOf = [](Axis p) {
    int64_t x = int64_t(std::floor(p.x / 2.)), y = int64_t(std::floor(p.y / 2.)),
            z = int64_t(std::floor(p.z / 2.));
    return std::array<int64_t, 3>{x, y, z};
  };
  auto hash = [](std::array<int64_t, 3> c) {
    return (c[0] * 73856093) ^ (c[1] * 19349663) ^ (c[2] * 83492791);
  };
  for (const auto &i : before)
    grid[hash(cellOf(i.foot))].push_back(&i);
  double worst = 0.;
  for (const auto &i : after) {
    if (metres(i.foot, eyeAfter) > innerM || metres(i.foot, eyeBefore) > innerM)
      continue;
    ++compared;
    double best = 1e9;
    auto c = cellOf(i.foot);
    for (int64_t dx = -1; dx <= 1; ++dx)
      for (int64_t dy = -1; dy <= 1; ++dy)
        for (int64_t dz = -1; dz <= 1; ++dz) {
          auto it = grid.find(hash({c[0] + dx, c[1] + dy, c[2] + dz}));
          if (it == grid.end())
            continue;
          for (const Instance *j : it->second)
            if (j->kind == i.kind)
              best = std::min(best, metres(i.foot, j->foot));
        }
    worst = std::max(worst, best);
  }
  return worst;
}

// Distances along the heading where the probe's cell key changes.
std::vector<double> edgesAlong(const biome_walk::Spot &spot, const Probe &probe,
                               double span, size_t want) {
  std::vector<double> edges;
  auto last = probe.key(spot.dir);
  for (double s = .25; s < span && edges.size() < want; s += .25) {
    auto now = probe.key(biome_walk::along(spot, s));
    if (now != last)
      edges.push_back(s - .125);
    last = now;
  }
  return edges;
}

// Fifty points: for each cell edge, shuffle across it four times (0.7 m
// moves), then stride into the next cell.
std::vector<double> pathAcross(const std::vector<double> &edges, double span) {
  std::vector<double> path;
  double prev = 0.;
  for (double e : edges) {
    for (double j : {-.35, .35, -.35, .35})
      path.push_back(e + j);
    prev = e;
    path.push_back(e + 3.);
    if (path.size() >= 50)
      break;
  }
  double s = path.empty() ? 0. : path.back();
  while (path.size() < 50)
    path.push_back(s += std::max(2., (span - prev) / 50.));
  path.resize(50);
  return path;
}

struct Result {
  double worst = 0.;
  size_t compared = 0, jitters = 0, jitterRepopulations = 0, repopulations = 0;
  size_t steps = 0;
};

Result walk(biome_walk::Layers &layers, const biome_walk::Spot &spot, const Probe &probe,
            double span, double innerM) {
  auto edges = edgesAlong(spot, probe, span, 10);
  auto path = pathAcross(edges, span);
  Result r;
  Axis eye = layers.eyeAt(biome_walk::along(spot, path[0]));
  layers.prepare(eye);
  // A second frame at the same spot must not repopulate either.
  uint64_t pop = probe.populations();
  layers.prepare(eye);
  require(probe.populations() == pop,
          probe.name + " repopulated without the observer moving");
  auto prevSet = probe.instances();
  require(!prevSet.empty(), probe.name + " streamed nothing at " + spot.name);
  if (std::getenv("TREE_STABILITY_DEBUG")) {
    double nearest = 1e18;
    for (const auto &i : prevSet)
      nearest = std::min(nearest, metres(i.foot, eye));
    std::printf("    %zu instances, nearest %.1f m\n", prevSet.size(), nearest);
  }
  for (size_t i = 1; i < path.size(); ++i) {
    Axis next = layers.eyeAt(biome_walk::along(spot, path[i]));
    const bool jitter = std::abs(path[i] - path[i - 1]) < 1.;
    pop = probe.populations();
    layers.prepare(next);
    const bool repopulated = probe.populations() != pop;
    r.repopulations += repopulated;
    if (jitter) {
      ++r.jitters;
      r.jitterRepopulations += repopulated;
    }
    auto set = probe.instances();
    r.worst = std::max(r.worst, maxDelta(prevSet, set, eye, next, innerM, r.compared));
    prevSet = std::move(set);
    eye = next;
    ++r.steps;
  }
  std::printf("  %-22s at %-22s edges=%zu steps=%zu compared=%zu maxDelta=%.3g m "
              "repopulations=%zu (on %zu sub-cell moves: %zu)\n",
              probe.name.c_str(), spot.name.c_str(), edges.size(), r.steps, r.compared,
              r.worst, r.repopulations, r.jitters, r.jitterRepopulations);
  require(r.compared > 0, probe.name + " compared no instances at " + spot.name);
  require(r.worst < 1e-4, probe.name + " moved a placed instance by " +
                              std::to_string(r.worst) + " m at " + spot.name);
  require(r.jitterRepopulations == 0,
          probe.name + " repopulated on a sub-cell move at " + spot.name);
  return r;
}

std::array<int64_t, 3> worldKey(Axis d, double spacing) {
  auto c = world_grid::cellOf(d, world_grid::cellsPerFace(spacing));
  return {c.face, c.x, c.y};
}
std::array<int64_t, 3> cubeKey(Axis d, double spacing) {
  auto fp = cubePoint(d.render());
  return {fp.face, int64_t(std::floor(double(fp.u) * double(radius) / spacing)),
          int64_t(std::floor(double(fp.v) * double(radius) / spacing))};
}
template <class ChartT>
std::array<int64_t, 3> chartKey(Axis d, const ChartT &region, double spacing) {
  double k = radius / inner(d, region.up);
  return {0, int64_t(std::floor(k * inner(d, region.right) / spacing)),
          int64_t(std::floor(k * inner(d, region.ahead) / spacing))};
}

} // namespace

int main() {
  try {
    Display display;
    biome_walk::openHiddenDisplay(display);
    PlanetScene scene;
    scene.offline = true;
    biome_walk::Layers layers{scene};

    Probe woodlandTrees{
        "woodland trees",
        [&] {
          std::vector<Instance> v;
          scene.woodlandFoliage.forEachInstance(
              [&](woodland_foliage::MeshKind k, Axis foot) { v.push_back({int(k), foot}); });
          return v;
        },
        [&] { return scene.woodlandFoliage.populateCount(); },
        [](Axis d) { return worldKey(d, woodland_foliage::FoliageRenderer::streamSpacing); },
        6.};
    Probe woodlandProps{
        "woodland props",
        [&] {
          std::vector<Instance> v;
          for (const auto &s : scene.woodlandProps.placements())
            v.push_back({int(s.species), s.pose.foot});
          return v;
        },
        [&] { return scene.woodlandProps.populateCount(); },
        [](Axis d) { return worldKey(d, woodland::Layer::faunaSpacing); },
        6.};
    Probe riparian{
        "riparian foliage",
        [&] {
          std::vector<Instance> v;
          scene.riparianFoliage.forEachInstance(
              [&](int k, Axis foot) { v.push_back({k, foot}); });
          return v;
        },
        [&] { return scene.riparianFoliage.populateCount(); },
        [](Axis d) { return cubeKey(d, 48.); },
        6.};
    Probe shoreProps{
        "shore props",
        [&] {
          std::vector<Instance> v;
          for (const auto &s : scene.shoreProps.placements())
            v.push_back({int(s.species), s.pose.foot});
          return v;
        },
        [&] { return scene.shoreProps.populateCount(); },
        [](Axis d) { return cubeKey(d, 48.); },
        6.};
    Probe desertProps{
        "desert props",
        [&] {
          std::vector<Instance> v;
          scene.desertProps.forEachSite([&](const desert::Site &s) {
            if (!s.airborne)
              v.push_back({int(s.species), s.pose.foot});
          });
          return v;
        },
        [&] { return scene.desertProps.populateCount(); },
        [](Axis d) {
          auto region = desert::Chart::regional();
          double far = std::sqrt(inner(d - region.up, d - region.up)) * radius;
          return far < 25000. ? chartKey(d, region, desert::Layer::cellSpacing)
                              : worldKey(d, desert::Layer::cellSpacing);
        },
        16.};
    Probe highlandProps{
        "highland props",
        [&] {
          std::vector<Instance> v;
          for (const auto &s : scene.highlandsProps.placements())
            if (s.support != highlands::Support::Air)
              v.push_back({int(s.species), s.pose.foot});
          return v;
        },
        [&] { return scene.highlandsProps.populateCount(); },
        [](Axis d) {
          return chartKey(d, highlands::Chart::regional(), highlands::Layer::spacing);
        },
        16.};

    std::printf("world_tree_stability_test\n");
    auto woodland = biome_walk::shotSpot(scene, "woodland-canopy");
    walk(layers, woodland, woodlandTrees, 420., 120.);
    walk(layers, woodland, woodlandProps, 420., 60.);

    auto estuary = biome_walk::riparianSite(scene.land(), true);
    require(estuary.has_value(), "no riparian estuary found");
    biome_walk::Spot estuarySpot{"riparian estuary", *estuary,
                                 normalized(wedge(*estuary, Axis{0, 1, 0}))};
    // Riparian detail tiers reach 115 m from the held 48 m key centre, which
    // sits up to ~42 m from the eye, so twins are compared within 70 m.
    walk(layers, estuarySpot, riparian, 480., 70.);
    walk(layers, estuarySpot, shoreProps, 480., 70.);

    auto desertSpot = biome_walk::shotSpot(scene, "planet-desert");
    walk(layers, desertSpot, desertProps, 1400., 160.);
    auto canyonSpot = biome_walk::shotSpot(scene, "desert-haboob-canyon");
    walk(layers, canyonSpot, desertProps, 1400., 160.);

    // The rift vista camera hangs over the valley; walk from the grounded
    // highland prop nearest to it instead.
    auto mountains = biome_walk::shotSpot(scene, "planet-mountains");
    {
      Axis eye = layers.eyeAt(mountains.dir);
      layers.prepare(eye);
      double nearest = 1e18;
      for (const auto &i : highlandProps.instances())
        if (double m = metres(i.foot, eye); m < nearest) {
          nearest = m;
          mountains.dir = normalized(i.foot);
        }
      Axis h = mountains.heading - mountains.dir * inner(mountains.heading, mountains.dir);
      mountains.heading = normalized(h);
    }
    walk(layers, mountains, highlandProps, 1500., 150.);

    // Biosphere forest trees come from the planet's tree field, the same
    // source the runner's contact mesh gathers from.
    {
      auto spot = woodland;
      std::vector<runner_obstacles::ForestTree> before, after;
      double worst = 0.;
      size_t compared = 0;
      Axis prev = biome_walk::along(spot, 0.);
      runner_obstacles::gatherForestTrees(scene.land(), prev, before, 28.f);
      for (int i = 1; i < 50; ++i) {
        Axis next = biome_walk::along(spot, i * 3.7 + (i % 2 ? .35 : -.35));
        after.clear();
        runner_obstacles::gatherForestTrees(scene.land(), next, after, 28.f);
        for (const auto &t : after) {
          Axis tr = normalized(t.root);
          if (metres(tr * double(radius), next * double(radius)) > 20. ||
              metres(tr * double(radius), prev * double(radius)) > 20.)
            continue;
          double best = 1e9;
          for (const auto &u : before)
            best = std::min(best, metres(t.root, u.root));
          worst = std::max(worst, best);
          ++compared;
        }
        before.swap(after);
        prev = next;
      }
      std::printf("  %-22s at %-22s compared=%zu maxDelta=%.3g m\n", "biosphere trees",
                  spot.name.c_str(), compared, worst);
      require(worst < 1e-4, "biosphere forest tree moved by " + std::to_string(worst) + " m");
    }

    GLenum err = glGetError();
    require(err == GL_NO_ERROR, "GL error " + std::to_string(err));
    std::printf("world_tree_stability_test PASSED (GL 0x0)\n");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "world_tree_stability_test FAILED: %s\n", e.what());
    return 1;
  }
}
