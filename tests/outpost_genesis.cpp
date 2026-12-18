// Exercise the same resident GPU nurseries, rock nodes and CPU collider cache
// used during a live frame. Keep the camera fixed through placement and undo.
#define main outcrop_main
#include "main.cpp"
#undef main

namespace planet::flora {
struct GenesisNurseryProbe {
  using Record = std::array<float, 12>;
  struct Plant {
    Axis root;
    GLuint nursery;
    int slot;
    Record original;
    Record read() const {
      Record value;
      glGetNamedBufferSubData(nursery, GLintptr(slot) * sizeof(value),
                              sizeof(value), value.data());
      return value;
    }
  };
  static std::vector<Plant> candidates(const Biosphere &b, int ring) {
    std::vector<Plant> result;
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    for (const auto &w : b.windows[ring]) {
      if (!w.rect.area())
        continue;
      std::vector<Record> data(w.side * w.side);
      glGetNamedBufferSubData(w.nursery, 0, data.size() * sizeof(Record),
                              data.data());
      for (int y = w.rect.y; y < w.rect.y + w.rect.h; ++y)
        for (int x = w.rect.x; x < w.rect.x + w.rect.w; ++x) {
          int slot = (x & (w.side - 1)) + w.side * (y & (w.side - 1));
          const auto &r = data[slot];
          if (r[3] <= 0)
            continue;
          if (ring == 0 && r[7] != 3 && r[7] != 7)
            continue; // rosette or pinnate fern
          Axis root{double(r[0]) + r[4], double(r[1]) + r[5],
                    double(r[2]) + r[6]};
          result.push_back({normalized(root), w.nursery, slot, r});
        }
    }
    return result;
  }
};
} // namespace planet::flora

namespace {
using namespace planet;
using Probe = flora::GenesisNurseryProbe;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

void seamAndPages() {
  Axis corner = normalized({1., 1., 1.});
  for (double reach : {5., .2 * radius}) {
    for (int face : {0, 2, 4})
      require(flora::editCap(corner, face, 83000, reach).w > 0 &&
                  flora::editCap(corner, face, 83000, reach).h > 0,
              "corner edit missed a nursery face");
    require(flora::editCap(corner, 1, 83000, reach).w == 0,
            "corner edit touched opposite face");
  }

  crown::PageCache cache(3);
  auto edited = cache.touch(8), neighbor = cache.touch(9);
  cache.invalidate([](uint64_t key) { return key == 8; });
  require(!cache.touch(9).fresh, "unchanged crown page dirtied");
  auto refreshed = cache.touch(8);
  require(refreshed.fresh && refreshed.slot == edited.slot &&
              !cache.touch(8).fresh && neighbor.slot != edited.slot,
          "edited crown page did not repack in place");
}

void liveGenesis(Surface &surface) {
  const auto &land = surface.field();
  Axis center = jungle::Chart::regional().at(260, 4800);
  RenderFrame frame;
  frame.eyeD = center * (double(radius) + land.elevation(center) + 5);
  frame.eye = frame.eyeD.render();
  EcosystemQuery physics(land);
  Cliffs cliffs(surface);
  flora::Biosphere flora;
  auto populate = [&] {
    cliffs.prepare(frame, {});
    flora.prepare(frame, {}, {}, surface);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    frame.historyReset = false;
  };
  populate();

  // Each endpoint contains an actual tree, fern, carpet plant and rock. Keep
  // all other targets outside their small foundations and slope stencils.
  std::array<outpost::Manifest, 2> layout;
  std::array<std::vector<Probe::Plant>, 2> plants;
  std::array<Axis, 2> rock{};
  std::vector<Axis> used;
  auto separated = [&](Axis p, double metres) {
    return std::none_of(used.begin(), used.end(), [&](Axis q) {
      return outpost::capOverlap(p, q, metres);
    });
  };
  auto add = [&](int end, Axis p, std::string id) {
    outpost::Stamp pad;
    pad.id = std::move(id);
    pad.pose = outpost::location(p);
    pad.footprint = {1.5, 1.5, .5};
    layout[end].stamps.push_back(pad);
    used.push_back(p);
  };
  for (int ring : {4, 0, 1}) {
    auto candidates = Probe::candidates(flora, ring);
    for (int end = 0; end < 2; ++end) {
      auto found =
          std::find_if(candidates.begin(), candidates.end(),
                       [&](const auto &p) { return separated(p.root, 24.); });
      require(found != candidates.end(),
              "missing resident tree, fern or carpet fixture");
      plants[end].push_back(*found);
      add(end, found->root, "plant-" + std::to_string(ring));
    }
  }
  // A deterministic full rebuild could reproduce the same healthy-looking
  // trees. Put a canary in an unaffected resident cell's cached gradient.
  auto trees = Probe::candidates(flora, 1);
  auto control = std::find_if(trees.begin(), trees.end(), [&](const auto &p) {
    return separated(p.root, 400.);
  });
  require(control != trees.end(), "missing unaffected resident control tree");
  used.push_back(control->root);
  control->original[11] += 1.f;
  glNamedBufferSubData(control->nursery,
                       GLintptr(control->slot) * sizeof(Probe::Record),
                       sizeof(Probe::Record), control->original.data());
  auto census = cliffs.census();
  for (int end = 0; end < 2; ++end) {
    auto found = std::find_if(census.begin(), census.end(), [&](const auto &r) {
      Axis p = normalized(r.position);
      return r.mesh >= rocks::BoulderA && r.mesh <= rocks::ScreeB &&
             r.radiusM > .25 && separated(p, r.radiusM + 30.);
    });
    require(found != census.end(), "missing resident boulder fixture");
    rock[end] = normalized(found->position);
    // The pivot stays outside the core. The collider intersects its edge.
    Axis edge = outpost::offset(outpost::frame(outpost::location(rock[end])),
                                1.5 + .5 * found->radiusM, 0.);
    add(end, edge, "boulder");
  }
  auto hasRock = [&](int end, const auto &obstacles) {
    return std::any_of(obstacles.begin(), obstacles.end(), [&](const auto &o) {
      return outpost::capOverlap(normalized(o.position), rock[end], .02);
    });
  };
  auto check = [&](int cleared) {
    require(control->read() == control->original,
            "unaffected resident tree was replanted");
    auto rendered = cliffs.census();
    for (int i = 0; i < 2; ++i) {
      bool live = i != cleared;
      for (const auto &p : plants[i]) {
        auto value = p.read();
        require(live ? value == p.original : value[3] == 0,
                "resident foliage clearance or deterministic regrowth failed");
      }
      require(hasRock(i, rendered) == live, "stale GPU rock");
      require(hasRock(i, physics.obstaclesNear(rock[i], .01)) == live,
              "stale CPU collider");
    }
  };
  auto set = [&](const outpost::Manifest &manifest) {
    std::string error;
    if (!surface.setOutposts(manifest, error))
      throw std::runtime_error(error);
  };
  check(-1); // warm both CPU cache entries
  set(layout[0]);
  populate();
  check(0);
  set(layout[1]);
  populate();
  check(1);
  set(layout[0]);
  populate();
  check(0); // undo move
  set({});
  populate();
  check(-1);
  set(layout[0]);
  set(layout[1]);
  set({});
  populate();
  check(-1); // skipped revisions

  // This tree lies inside a long road's bounding circle, beside its
  // shoulder. Its resident bytes must survive adding and removing the road.
  auto road = layout[0];
  road.stamps.resize(1);
  auto &strip = road.stamps.front();
  auto atTree = outpost::frame(outpost::location(control->root));
  strip.pose = outpost::location(outpost::offset(atTree, 0., 220.));
  strip.footprint = {500., 3., .2};
  set(road);
  populate();
  require(control->read() == control->original, "road replanted an off-axis resident tree");
  set({});
  populate();
  require(control->read() == control->original, "road removal replanted off-axis tree");

  auto floraRevision = flora.obstacleRevision(),
       cliffRevision = cliffs.obstacleRevision();
  auto remote = layout[0];
  for (auto &s : remote.stamps)
    s.pose = outpost::location(center * -1.);
  set(remote);
  populate();
  check(-1);
  require(floraRevision == flora.obstacleRevision() &&
              cliffRevision == cliffs.obstacleRevision(),
          "remote edit repopulated local casters");
  require(glGetError() == GL_NO_ERROR, "OpenGL error during Genesis edits");
}
} // namespace

int main() {
  try {
    seamAndPages();
    Display display;
    try {
      Options o;
      o.width = o.height = 64;
      o.capture = "hidden";
      display.open(o);
      if (!GLEW_VERSION_4_6)
        return 77;
    } catch (const std::exception &e) {
      std::cerr << e.what() << '\n';
      return 77;
    }
    massif::load(
        (fs::path(WORLD_DATA_DIR) / "teton_relief/relief.pgm").string());
    watershed::Terrain survey;
    survey.bake();
    Surface surface(survey);
    liveGenesis(surface);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
