// GPU check of the planet's shallow-water grid on a small synthetic basin:
// a lake that stays at rest, a splash that spreads and keeps its volume, a
// current that parts round a pier, and a window that rolls and changes cell
// size without disturbing the water it keeps. Skipped where no OpenGL 4.6
// context can be made.
#define main outcrop_main
#include "main.cpp"
#undef main

using planet::WaterGrid;

// Four metres of water, a beach rising to the west and a pier east of centre.
static const char basin[] = R"GLSL(
vec4 waterBed(vec2 m) {
  float bed = max(-4., -4. + .08 * (-m.x - 60.));
  if (length(m - vec2(30., 0.)) < 9.) bed = 3.;
  return vec4(bed, 0, 0, 1);
}
)GLSL";

static int failures = 0;
static void expect(bool ok, const char *what, double value) {
  std::printf("%s %s (%g)\n", ok ? "ok  " : "FAIL", what, value);
  failures += !ok;
}

static std::vector<WaterGrid::Pixel> readMap(GLuint map) {
  std::vector<WaterGrid::Pixel> pixels(size_t(WaterGrid::side) *
                                       WaterGrid::side);
  glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
  glGetTextureImage(map, 0, GL_RGBA, GL_FLOAT,
                    GLsizei(pixels.size() * sizeof(pixels[0])), pixels.data());
  return pixels;
}

// Run the production stepper at its 60 Hz clock. Reservoir forcing is held
// for short intervals of the astronomical clock; no hydraulic time scaling.
static void lunarGates() {
  using namespace planet;
  constexpr int side = WaterGrid::side, half = side / 2;
  constexpr float cell = 1.4f;
  auto bind = [](Program &) {};
  WaterGrid::Force force;
  force.swell = 0;
  force.maxTide = 12;
  auto isolated = tides::singleMoon();
  isolated.sites.clear();
  isolated.basins.clear();
  isolated.gain = 1e4;
  isolated.maxAbsLevelM = 1e5;
  tides::TideField synthetic(isolated);
  Axis site = normalized(Axis{.8, .3, -.2}),
       east = normalized(wedge({0, 0, 1}, site)), north = wedge(site, east);
  auto acceleration = synthetic.tide(site, 0.).tangentAcceleration;
  force.tideSlopeX = float(inner(acceleration, east) / 9.81);
  force.tideSlopeZ = float(inner(acceleration, north) / 9.81);
  WaterGrid flat("vec4 waterBed(vec2 m){return vec4(-8.,0,0,17);}");
  flat.seed(-half, -half, 0, 0, cell, nullptr, force, bind);
  flat.advance(120 * 60, force);
  auto state = flat.readState();
  double stageError = 0, speed2 = 0;
  for (int z = 0; z < side; ++z)
    for (int x = 0; x < side; ++x) {
      size_t j = flat.texel(x, z);
      double target = cell * ((x - half + .5) * force.tideSlopeX +
                              (z - half + .5) * force.tideSlopeZ);
      if (state[j] < .009f)
        continue;
      stageError = std::max(stageError, std::abs(state[j] - 8. - target));
      speed2 += (double(state[j + 1]) * state[j + 1] +
                 double(state[j + 2]) * state[j + 2]) /
                (state[j] * state[j]);
    }
  expect(stageError < .002,
         "G1 amplified tensor equilibrium, maximum stage error (m)",
         stageError);
  double rms = std::sqrt(speed2 / (side * side));
  expect(rms < .001, "G1 RMS current after 120 seconds (m/s)", rms);

  // A newly drained cell stays on the clock past the half-float spacing
  // limit, survives a window roll and is replaced on a fresh cut.
  WaterGrid mudflat("vec4 waterBed(vec2 m){return vec4(2.,0,0,17);}");
  WaterGrid::Force calm;
  calm.swell = 0;
  mudflat.seed(-half, -half, 0, 0, cell, nullptr, calm, bind);
  std::vector<WaterGrid::Pixel> puddle{{1.f, 0.f, 0.f, 0.f}};
  mudflat.patch(mudflat.stateTexture(), {0, 0, 1, 1}, puddle, true);
  mudflat.publish();
  auto age = [&] {
    std::vector<WaterGrid::Pixel> history;
    mudflat.patch(mudflat.ageTexture(), {0, 0, 1, 1}, history);
    return history[0][0];
  };
  expect(age() == 0.f, "Standing pool stays freshly wet", age());
  puddle[0][0] = 0;
  mudflat.patch(mudflat.stateTexture(), {0, 0, 1, 1}, puddle, true);
  mudflat.advance(65 * 60, calm);
  mudflat.publish();
  for (int i = 0; i < 120; ++i) {
    mudflat.advance(1, calm);
    mudflat.publish();
  }
  mudflat.roll(16 - half, -half, 16, 0, calm, bind);
  expect(std::abs(age() - 67.f) < .15f,
         "Dry age advances at frame rate and survives a roll", age());
  mudflat.seed(-half, -half, 0, 0, cell, nullptr, calm, bind);
  expect(age() == 19200.f, "A new dry strip starts at its analytic age", age());

  massif::load(std::string(WORLD_DATA_DIR) + "/teton_relief/relief.pgm");
  watershed::Terrain survey;
  survey.bake();
  Surface surface(survey);
  const TideGate &gate = surface.tideGate();
  tides::TideField field(tides::heroMoons(), surface.field(), gate);
  tides::TideGpu gpu;
  site = normalized(Axis{1., .12, .14});
  east = normalized(wedge({0, 0, 1}, site));
  north = wedge(site, east);
  auto offshore = [&](double t) {
    auto sample = field.tide(site, t);
    force.tideStage = float(field.seaLevel(site, t));
    force.tideSlopeX = float(inner(sample.tangentAcceleration, east) / 9.81);
    force.tideSlopeZ = float(inner(sample.tangentAcceleration, north) / 9.81);
  };
  WaterGrid shelf("vec4 waterBed(vec2 m){return vec4(-3.+m.x*.014,0,0,17);}",
                  true);
  offshore(0.);
  shelf.seed(-half, -half, 0, 0, cell, nullptr, force, bind);
  auto volume = [&] {
    auto state = shelf.readState();
    double sum = 0.;
    for (size_t i = 0; i < state.size(); i += 4)
      sum += state[i];
    return sum * cell * cell;
  };
  double start = volume();
  constexpr int interval = 5;
  for (int t = 0; t < 3 * 3600; t += interval) {
    offshore(t + .5 * interval);
    shelf.advance(interval * 60, force);
  }
  double storage = volume() - start, exchange = 0., absolute = 0.;
  for (auto v : readMap(shelf.budgetTexture())) {
    exchange += (double(v[0]) + v[1]) * cell * cell;
    absolute += v[2] * cell * cell;
  }
  double residual = std::abs(storage - exchange) / absolute;
  expect(absolute > 1000. && residual < .01,
         "G2 three-hour shelf water budget residual / exchange", residual);

  std::array<double, 3> phases{};
  double low = 1e20, high = -1e20, rise = -1e20;
  for (int t = 0; t <= 19000; t += 30) {
    auto sample = field.tide(site, t);
    if (sample.offsetM < low) {
      low = sample.offsetM;
      phases[0] = t;
    }
    if (sample.rateMps > rise) {
      rise = sample.rateMps;
      phases[1] = t;
    }
    if (sample.offsetM > high) {
      high = sample.offsetM;
      phases[2] = t;
    }
  }
  for (double t : phases) {
    offshore(t);
    shelf.seed(-half, -half, 0, 0, cell, nullptr, force, bind);
    shelf.advance(120, force);
    shelf.publish();
    auto stage = readMap(shelf.surfaceTexture()),
         shape = readMap(shelf.shapeTexture());
    double seam = 0;
    unsigned wet = 0;
    for (int j = 0; j < side; j += 4)
      for (auto p : std::array<std::array<int, 2>, 4>{
               {{0, j}, {side - 1, j}, {j, 0}, {j, side - 1}}}) {
        size_t k = shelf.texel(p[0], p[1]) / 4;
        if (shape[k][3] < .99f)
          continue;
        Axis d = normalized(
            site + (east * (p[0] - half + .5) + north * (p[1] - half + .5)) *
                       (cell / radius));
        seam = std::max(seam, std::abs(stage[k][0] - field.level(d, t)));
        ++wet;
      }
    expect(wet > 0 && seam < .005,
           "G4 published rim against spherical TideField (m)", seam);
  }

  PlanetWater water(true);
  RenderFrame frame;
  // The bed survey puts the deepest wet lane 475 m west of the arch center.
  float x = -775.f, z = TideGate::faultLine(x);
  Axis window = normalized(axis(gate.direction(x, z)));
  frame.eyeD = window * (radius + 70.);
  frame.eye = frame.eyeD.render();
  frame.forward = window.render() * -1.f;
  double flood = 0, ebb = 0;
  // A full Wane semidiurnal cycle. Sample the actual gate throat, including
  // its native terrain, overhang contacts, river grade and open boundaries.
  double period = 2 * pi / field.frequency();
  for (int t = 0; t <= period; ++t) {
    frame.time = t;
    field.advance(t);
    gpu.update(field, t);
    water.step(frame, surface, 0.f, t == 0, &field);
    water.advanceStudy(60 - (t == 0 ? 0 : 4));
    auto v = water.probe(window);
    if (v[0] > .05f) {
      const auto &w = water.bindings();
      double speed = dot(w.east * v[1] + w.north * v[2], gate.across) / v[0];
      flood = std::max(flood, -speed);
      ebb = std::max(ebb, speed);
    }
  }
  double clips = 0;
  for (auto cellBudget : readMap(water.cells().budgetTexture()))
    clips += cellBudget[3];
  expect(water.active() && water.cells().cell() == cell,
         "G3 level-1 live gate window", water.cells().cell());
  expect(flood > .4, "G3 peak landward current at main window (m/s)", flood);
  expect(ebb > 0, "G3 peak seaward current at main window (m/s)", ebb);
  expect(clips == 0, "G3 velocity-limit clips over the cycle", clips);
}

int main() {
  Display display;
  try {
    Options o;
    o.width = o.height = 64;
    o.capture = "hidden";
    display.open(o);
    if (!GLEW_VERSION_4_6)
      throw std::runtime_error("OpenGL 4.6 is not available");
  } catch (const std::exception &error) {
    std::printf("skipped: %s\n", error.what());
    return 77;
  }
  try {
    const int n = WaterGrid::side, half = n / 2;
    const float cell = .7f;
    auto none = [](Program &) {};
    auto cellAt = [&](float east, float north) {
      return std::array<int, 2>{int(std::floor(east / cell)) + half,
                                int(std::floor(north / cell)) + half};
    };
    struct Totals {
      double volume = 0, fastest = 0, foam = 0;
      bool finite = true;
    };
    auto measure = [&](const WaterGrid &grid) {
      auto cells = grid.readState();
      Totals t;
      for (size_t i = 0; i < cells.size(); i += 4) {
        float h = cells[i];
        for (int c = 0; c < 4; ++c)
          t.finite = t.finite && std::isfinite(cells[i + c]);
        t.volume += h;
        if (h > .009f)
          t.fastest = std::max<double>(
              t.fastest, std::hypot(cells[i + 1], cells[i + 2]) / h);
        t.foam = std::max<double>(t.foam, cells[i + 3]);
      }
      return t;
    };

    WaterGrid grid(basin);
    WaterGrid::Force still;
    still.swell = 0;
    grid.seed(-half, -half, 0, 0, cell, nullptr, still, none);
    Totals start = measure(grid);
    expect(start.volume > 1e5, "the basin is laid with water", start.volume);

    // A lake at rest stays at rest over the beach and round the pier.
    grid.advance(180, still);
    Totals rest = measure(grid);
    expect(rest.finite, "the resting lake holds finite values", 0);
    expect(rest.fastest < 1e-3, "a lake at rest does not move",
           rest.fastest);
    expect(std::abs(rest.volume - start.volume) < 1e-4 * start.volume,
           "a lake at rest keeps its volume", rest.volume - start.volume);
    auto pier = cellAt(30, 0);
    expect(grid.readState()[grid.texel(pier[0], pier[1])] == 0,
           "the pier stands dry", 0);

    // A splash spreads as a ring, leaves foam and moves no water in or out.
    auto hit = cellAt(-20, 50);
    grid.impulse(hit[0] + .5f, hit[1] + .5f, 1.8f / cell, 2.2f);
    grid.advance(45, still);
    Totals splash = measure(grid);
    auto cells = grid.readState();
    auto bed = grid.readBed();
    auto stage = [&](std::array<int, 2> c) {
      size_t i = grid.texel(c[0], c[1]);
      return double(bed[i]) + cells[i];
    };
    // Waves cross four metres of water at 6.3 m/s: 4.7 m in 0.75 s.
    double centre = stage(hit), ringEast = stage(cellAt(-20 + 4.5f, 50)),
           ringNorth = stage(cellAt(-20, 50 + 4.5f)),
           far = stage(cellAt(-20, 50 + 40));
    expect(splash.finite, "the splash holds finite values", 0);
    expect(splash.fastest > .05 && splash.fastest < 6.01,
           "the splash set the water moving", splash.fastest);
    expect(std::max(std::abs(ringEast), std::abs(ringNorth)) > .02,
           "a ring has travelled out from the splash", ringEast);
    expect(std::abs(ringEast - ringNorth) < .5 * std::max(std::abs(ringEast), .004),
           "the ring is round", ringEast - ringNorth);
    expect(std::abs(far) < 1e-4, "water beyond the ring is undisturbed", far);
    expect(splash.foam > .05, "the splash left foam", splash.foam);
    expect(std::abs(splash.volume - start.volume) < 2e-4 * start.volume,
           "the splash kept the volume", splash.volume - start.volume);
    (void)centre;

    // A reach on a grade runs east and parts round the pier.
    WaterGrid::Force river = still;
    river.currentX = 2.5e-4f;
    grid.seed(-half, -half, 0, 0, cell, nullptr, river, none);
    grid.advance(1500, river);
    cells = grid.readState();
    auto velocity = [&](std::array<int, 2> c) {
      size_t i = grid.texel(c[0], c[1]);
      float h = std::max(cells[i], 1e-4f);
      return std::array<double, 2>{cells[i + 1] / h, cells[i + 2] / h};
    };
    Totals flow = measure(grid);
    auto open = velocity(cellAt(30, 90)), lee = velocity(cellAt(30 + 11, 0)),
         port = velocity(cellAt(30 - 8, 9)), starboard = velocity(cellAt(30 - 8, -9));
    expect(flow.finite, "the river holds finite values", 0);
    expect(open[0] > .5 && open[0] < 3, "the open reach runs east",
           open[0]);
    expect(std::abs(lee[0]) < .6 * open[0], "the lee of the pier is slack",
           lee[0]);
    expect(port[1] > .03 && starboard[1] < -.03,
           "the current parts round the pier", port[1] - starboard[1]);
    expect(flow.foam > .02, "the pier sheds foam", flow.foam);
    size_t pierCell = grid.texel(pier[0], pier[1]);
    expect(cells[pierCell] == 0 && cells[pierCell + 1] == 0,
           "no water crosses the pier", cells[pierCell]);

    // Rolling the window keeps every cell that stays, bit for bit, and lays
    // still water where new ground comes in.
    auto kept = cellAt(40, 30);
    size_t before = grid.texel(kept[0], kept[1]);
    std::array<float, 4> was{cells[before], cells[before + 1],
                             cells[before + 2], cells[before + 3]};
    const int dx = 40, dz = -24;
    grid.roll(-half + dx, -half + dz, dx, dz, river, none);
    auto rolled = grid.readState();
    size_t after = grid.texel(kept[0] - dx, kept[1] - dz);
    expect(after == before, "a kept cell keeps its texel", double(after));
    bool same = true;
    for (int c = 0; c < 4; ++c)
      same = same && rolled[after + c] == was[c];
    expect(same, "a kept cell keeps its water", rolled[after]);
    // The east strip is new: four metres of water already under way.
    size_t fresh = grid.texel(n - 10, half);
    expect(std::abs(rolled[fresh] - 4.f) < 1e-4,
           "a new strip is laid at the still level", rolled[fresh]);
    expect(rolled[fresh + 1] > 0 && rolled[fresh + 3] == 0,
           "a new strip starts with the current and no foam",
           rolled[fresh + 1]);
    grid.advance(120, river);
    Totals onward = measure(grid);
    expect(onward.finite && onward.fastest < 6.01,
           "the rolled window runs on without a surge", onward.fastest);

    // Doubling the cell size carries the water over.
    cells = grid.readState();
    bed = grid.readBed();
    // The roll moved the anchor 40 cells east: 28 m east of the anchor now.
    auto probe = [&](float east, float north, float metres, int corner) {
      return std::array<int, 2>{int(std::floor(east / metres)) - corner,
                                int(std::floor(north / metres)) - corner};
    };
    auto fine = probe(60, 40, cell, -half);
    size_t f = grid.texel(fine[0], fine[1]);
    double fineStage = double(bed[f]) + cells[f], fineSpeed = cells[f + 1] / cells[f];
    std::array<int, 2> anchorWas{dx, dz};
    // The new anchor sits on the old one; in old cells that is (dx, dz).
    grid.seed(dx / 2 - half, dz / 2 - half, dx / 2, dz / 2, 2 * cell, &anchorWas,
              river, none);
    cells = grid.readState();
    bed = grid.readBed();
    auto coarse = probe(60, 40, 2 * cell, -half);
    size_t g = grid.texel(coarse[0], coarse[1]);
    double coarseStage = double(bed[g]) + cells[g], coarseSpeed = cells[g + 1] / cells[g];
    expect(std::abs(coarseStage - fineStage) < .01,
           "a change of cell size keeps the stage", coarseStage - fineStage);
    expect(std::abs(coarseSpeed - fineSpeed) < .15 * std::abs(fineSpeed) + .02,
           "a change of cell size keeps the current", coarseSpeed - fineSpeed);
    grid.advance(60, river);
    grid.publish();
    Totals wide = measure(grid);
    expect(wide.finite && wide.fastest < 6.01,
           "the wider grid runs on without a surge", wide.fastest);

    lunarGates();
    GLenum error = glGetError();
    expect(error == GL_NO_ERROR, "no OpenGL error", double(error));
  } catch (const std::exception &error) {
    std::printf("FAIL %s\n", error.what());
    return 1;
  }
  return failures ? 1 : 0;
}
