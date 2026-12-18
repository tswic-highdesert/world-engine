// Verify the CPU field and its mesher, then cut the same surveyed bank used
// by the capture cameras with the planet's production GPU bed provider.
#define main outcrop_main
#include "main.cpp"
#include "test_temp.hpp"
#undef main
#include <tuple>

namespace {
using namespace planet;
void require(bool ok, const char *check) {
  if (!ok)
    throw std::runtime_error(check);
  std::printf("ok  %s\n", check);
}
void terrain() {
  auto height = [](Axis) { return 20.; };
  PlanetVoxels v(height);
  Axis north{0, 1, 0};
  require(v.chunks().empty(), "untouched planet allocates zero chunks");
  Axis a = normalized({-8, radius, 0}), b = normalized({12, radius, 0});
  v.carveCapsule(a, 12, b, 12, 2.5, .12);
  auto cavity = v.sampleColumn(north, 12);
  require(cavity.edited && std::abs(cavity.open - 20) < .01 &&
              cavity.floor > 9 && cavity.floor < 10 && cavity.ceiling > 14 &&
              cavity.ceiling < 15,
          "gallery has floor and ceiling under intact roof");
  Axis hit;
  require(v.raycast(PlanetVoxels::point(north, 12), {0, 1, 0}, 20, hit) &&
              std::abs(PlanetVoxels::altitude(hit) - cavity.ceiling) < .01,
          "ray inside tunnel hits soffit");
  // Weld duplicate halo vertices by their absolute submillimetre position.
  // All edges of the subterranean (closed) component must have two faces,
  // including rings that cross world X=0, Z=0 and Y chunk boundaries.
  using Vertex = std::array<int64_t, 3>;
  std::map<std::pair<Vertex, Vertex>, int> edges;
  int triangles = 0, roofs = 0, floors = 0;
  bool normals = true;
  for (auto &[key, ids] : v.chunks()) {
    auto mesh = VoxelMesh::build(v, key);
    Axis origin = v.origin(key);
    for (size_t i = 0; i < mesh.indices.size(); i += 3) {
      std::array<Vertex, 3> xyz;
      bool inside = true;
      for (int k = 0; k < 3; ++k) {
        const auto &p = mesh.vertices.at(mesh.indices[i + k]);
        Axis world = origin + axis(p.p);
        normals &= std::abs(dot(p.normal, p.normal) - 1) < .001f;
        inside &= v.altitude(world) < 17;
        xyz[k] = {std::llround(world.x * 1e4), std::llround(world.y * 1e4),
                  std::llround(world.z * 1e4)};
        if (v.altitude(world) < 17) {
          roofs += p.normal.y < -.7f;
          floors += p.normal.y > .7f;
        }
      }
      if (!inside)
        continue;
      ++triangles;
      for (int k = 0; k < 3; ++k)
        ++edges[std::minmax(xyz[k], xyz[(k + 1) % 3])];
    }
  }
  require(normals && roofs > 20 && floors > 20,
          "Surface Nets give finite outward unit normals on roof and floor");
  require(
      triangles > 500 && std::all_of(edges.begin(), edges.end(),
                                     [](auto &e) { return e.second == 2; }),
      "every tunnel mesh edge has two incident faces across chunk boundaries");
  require(v.sample(v.point(north, 19.8)).material == PlanetVoxels::Humus &&
              v.sample(v.point(north, 18.5)).material == PlanetVoxels::Clay &&
              v.sample(v.point(north, 16)).material ==
                  PlanetVoxels::Sandstone &&
              v.sample(v.point(north, 8)).material == PlanetVoxels::Highland,
          "depth selects subsurface strata");
  Axis pole{0, 0, -1};
  v.addBox(pole, 25, {4, .8, 3}, PlanetVoxels::Basalt);
  auto ledge = v.sampleColumn(pole, 23.);
  require(std::abs(ledge.floor - 20) < .01 &&
              std::abs(ledge.ceiling - 24.2) < .01 &&
              std::abs(ledge.open - 25.8) < .01,
          "added ledge has air underneath at opposite pole");
  require(v.sample(v.point(pole, 25)).material == PlanetVoxels::Basalt,
          "placed material overrides geology");
  v.addSphere(pole, 28, 3, PlanetVoxels::Gravel);
  v.flattenDisc(pole, 26, 6, 2);
  require(std::abs(v.sampleColumn(pole, 50).open - 26) < .01,
          "flatten grades added material");
  test_temp::ScopedDir scratch("outcrop-voxel-test");
  fs::path path = scratch / "edits.pvxl";
  PlanetVoxels reload(height);
  require(
      v.save(path, 91) && !reload.load(path, 92) && reload.chunks().empty() &&
          reload.load(path, 91) && reload.chunks() == v.chunks() &&
          reload.sampleColumn(north, 12).floor == cavity.floor &&
          reload.sampleColumn(pole, 50).open == v.sampleColumn(pole, 50).open,
      "edit log round trips exactly and rejects wrong seed");
  {
    std::ofstream truncated(path, std::ios::binary | std::ios::trunc);
    truncated << "PVXL";
  }
  require(!reload.load(path, 91) && !reload.chunks().empty(),
          "truncated save leaves live world intact");
  // The procedural gallery also exists on a fresh planet, including when a
  // pre-gallery save is loaded. Only player operations belong in that save.
  auto gallery = v.edits().front();
  PlanetVoxels visited(height), fresh(height);
  visited.addBox(pole, 25, {4, .8, 3}, PlanetVoxels::Basalt);
  visited.installGeology({gallery});
  require(visited.save(path, 91) && fresh.load(path, 91) && fresh.edits().size() == 1,
          "generated galleries stay out of the player edit log");
  fresh.installGeology({gallery});
  require(fresh.load(path, 91) && fresh.edits().size() == 2 &&
              fresh.sampleColumn(north, 12).floor == cavity.floor,
          "loading a player save preserves the gallery floor");
  fresh.clearLocal(fresh.point(north, 12), 5);
  fresh.undo();
  fresh.clear();
  require(fresh.edits().size() == 1 && fresh.sampleColumn(north, 12).edited,
          "local clear, undo and clear leave generated geology intact");
  fs::remove(path);
  v.undo();
  v.clearLocal(v.point(pole, 24), 80);
  require(!v.sampleColumn(pole, 50).edited && v.sampleColumn(north, 12).edited,
          "undo and local clear preserve remote edits");
}
void renderedStrike() {
  PlanetScene scene;
  // Read scene depth through the full opaque pipeline. A correct CPU edit is
  // insufficient if another pass rebinds the brush SSBO before terrain draws.
  const Axis site = VoxelStudy::direction(-3200., -3154.8);
  double base = scene.voxels.base(site);
  RenderFrame view;
  view.eyeD = scene.voxels.point(site, base + 40.);
  view.forward = (site * -1.).render();
  view.right = mining::Simulation::tangentEast(site).render();
  view.up = cross(view.right, view.forward);
  view.fov = .3f;
  scene.offline = true;
  scene.camera.place(site.render(), base + 40., view.up, -1.5);
  auto depth = [&] {
    scene.draw(64, 64, 3020., .016, &view);
    float z;
    glGetTextureSubImage(scene.post.sceneDepth, 0, 32, 32, 0, 1, 1, 1,
                         GL_DEPTH_COMPONENT, GL_FLOAT, sizeof(z), &z);
    require(z > 0., "live crater pixel contains geometry");
    return view.nearZ / z;
  };
  double before = depth();
  scene.orbitalKey(false);
  scene.stepOrbitalStrike(3., false, true, false, &view);
  double after = depth(), cut = base - scene.floorAt(site.render());
  std::printf("Live depth %.2f -> %.2f m, collision cut %.2f m, site %.2f m\n",
              before, after, cut, base);
  require(after > before + 12. && std::abs(after - (40. + cut)) < 2.,
          "visible remeshed floor agrees with live collision after F");
  require(glGetError() == GL_NO_ERROR, "live strike renders without OpenGL errors");
}
void sceneContact() {
  PlanetScene scene;
  VoxelStudy::tunnel(scene.voxels, scene.camera);
  Axis start = PlanetVoxels::point(scene.camera.radial, scene.camera.altitude);
  Axis hit;
  require(!scene.voxels.raycast(start, scene.camera.forward(), 42., hit),
          "gallery sightline runs from one open hillside through the other");
  Axis ridge = VoxelStudy::direction(VoxelStudy::tunnelX, VoxelStudy::tunnelZ);
  double ref = scene.camera.altitude;
  scene.camera.radial = ridge;
  auto column = scene.voxels.sampleColumn(ridge, ref);
  require(std::isfinite(column.ceiling) &&
              scene.canOccupy(ridge.render(), ref) &&
              !scene.canOccupy(ridge.render(), column.ceiling + .4) &&
              std::abs(scene.floorAt(ridge.render()) - column.floor) < .02,
          "free camera can enter the gallery and collides with its roof");
  scene.rider.possess(scene.camera, 0.);
  auto runner = scene.rider.column(ridge, ref);
  require(runner.solid == column.floor && runner.ceiling == column.ceiling &&
              !runner.wet(),
          "possessed Cliff Runner samples the gallery floor and sealed roof");
  require(glGetError() == GL_NO_ERROR, "scene contact has zero OpenGL errors");
}
// Mark the simulation textures directly so deterministic climate replay
// cannot accidentally pass for a restore. The edit straddles both torus seams.
void weatherProof(Surface &surface) {
  using namespace weathering;
  Axis site{0, 1, 0};
  PlanetVoxels voxels([](Axis) { return 0.; });
  voxels.addSphere(site, 0, 2.);
  WeatheringField field;
  field.rasterObstacles([](const Matrix &, int, bool) {});
  WeatherLedger ledger;
  WeatherScript script{{{100, 700, .4f, 0, .72f}, {910, 1100, 1.f, 0, .8f}}};
  double now = 100;
  ledger.build(now, site, {}, &script);
  RenderFrame frame;
  uint64_t casterRevision = 0;
  auto follow = [&](Axis eye, int frames = side / stripRows) {
    frame.eyeD = normalized(eye) * (radius + 30.);
    for (int i = 0; i < frames; ++i)
      field.follow(frame, surface, ledger, voxels.revision() + casterRevision, now, voxels,
                   &script);
  };
  follow(site);
  const auto &textures = field.bindings();
  auto shape = [](GLuint tex, GLenum fmt, int layers) {
    GLint format, width, height, depth;
    glGetTextureLevelParameteriv(tex, 0, GL_TEXTURE_INTERNAL_FORMAT, &format);
    glGetTextureLevelParameteriv(tex, 0, GL_TEXTURE_WIDTH, &width);
    glGetTextureLevelParameteriv(tex, 0, GL_TEXTURE_HEIGHT, &height);
    glGetTextureLevelParameteriv(tex, 0, GL_TEXTURE_DEPTH, &depth);
    return format == GLint(fmt) && width == side && height == side &&
           depth == layers;
  };
  require(field.storageBytes() == weatherResidentBytes &&
              shape(textures.state, GL_RGBA16F, levels) &&
              shape(textures.geom, GL_RGBA8, levels) &&
              shape(textures.drift, GL_RG8_SNORM, levels) &&
              shape(textures.reach, GL_RG16F, 1),
          "weather texture allocations match BudgetConstants");
  auto marker = [](int l, int x, int y) {
    return std::array<float, 4>{30.f + l, float(x + 2) * .25f,
                                float(y + 2) * .125f, .875f};
  };
  const std::array<int8_t, 2> drift{-98, 67};
  std::array<float, 4> openLand{};
  glGetTextureSubImage(textures.state, 0, 10, 10, 0, 1, 1, 1, GL_RGBA, GL_FLOAT,
                       sizeof(openLand), openLand.data());
  auto stray = marker(0, 0, 0);
  glTextureSubImage3D(textures.state, 0, 10, 10, 0, 1, 1, 1, GL_RGBA, GL_FLOAT,
                      stray.data());
  for (int l = 0; l < levels; ++l)
    for (int y : {-1, 0})
      for (int x : {-1, 0}) {
        auto m = marker(l, x, y);
        glTextureSubImage3D(textures.state, 0, torus(x), torus(y), l, 1, 1, 1,
                            GL_RGBA, GL_FLOAT, m.data());
        glTextureSubImage3D(textures.drift, 0, torus(x), torus(y), l, 1, 1, 1,
                            GL_RG, GL_BYTE, drift.data());
      }
  ++casterRevision;
  follow(site);
  require(field.probe({.25, radius, .25}, 0) == marker(0, 0, 0),
          "resident voxel weather survives caster revision and strip reseeding");
  // Evict the negative half of the finest edit while the coarser levels
  // retain it. Then change face and return to the exact pinned camera.
  follow({64.1, radius, 0}, 1);
  follow({1, 0, 0});
  follow(site);
  bool exact = true;
  for (int l = 0; l < levels; ++l)
    for (int y : {-1, 0})
      for (int x : {-1, 0}) {
        std::array<int8_t, 4> wind{};
        glGetTextureSubImage(textures.drift, 0, torus(x), torus(y), l, 1, 1, 1,
                             GL_RGBA, GL_BYTE, sizeof(wind), wind.data());
        Axis point{(x + .5) * cellSize[l], radius, (y + .5) * cellSize[l]};
        exact &= field.probe(point, l) == marker(l, x, y) &&
                 wind[0] == drift[0] && wind[1] == drift[1];
      }
  require(field.probe({5.25, radius, 5.25}, 0) == openLand,
          "unedited land replays from climate");
  require(exact,
          "voxel weather survives partial roll, torus wrap and a cube-face "
          "round trip");
  // Compare a marked coarse texel against the closed-form solution, including
  // an absent rain event, its dry tail, and a live frame after restoration.
  auto climate = surface.province(site.render());
  std::array<float, 4> geometry{};
  glGetTextureSubImage(textures.geom, 0, 0, 0, 2, 1, 1, 1, GL_RGBA, GL_FLOAT,
                       sizeof(geometry), geometry.data());
  field::vec3 expected{32, .5f, .25f};
  auto advance = [&](float rain, float humidity, float dt) {
    auto rates = math::weatherRates(
        0, rain, humidity, math::meanSun({0, 1, 0}) * geometry[3],
        4.5f + 5.5f * climate.dry, geometry[0], geometry[1], geometry[2], 0);
    expected = math::weatherAdvance(expected, rates, dt);
  };
  auto matches = [&] {
    auto actual = field.probe({16, radius, 16}, 2);
    std::printf("voxel weather at %.0f s, sand %.4f mm, dust %.5f, wet %.5f\n",
                now, actual[0], actual[1], actual[2]);
    return std::abs(actual[0] - expected.x) < .08f &&
           std::abs(actual[1] - expected.y) < .003f &&
           std::abs(actual[2] - expected.z) < .003f;
  };
  follow({1, 0, 0});
  now = 850;
  ledger.build(now, site, {}, &script);
  follow(site);
  advance(.4f, .72f, 600);
  advance(0, .28f, 150);
  require(matches() && expected.x > 1 && expected.y < .49f,
          "later visit ages a marked edit through rain and dry across ledger "
          "epochs");
  now = 870;
  follow(site, 1);
  advance(0, .28f, 20);
  require(matches(), "open-segment update continues the restored deposit");
  follow({1, 0, 0});
  now = 900;
  ledger.build(now, site, {}, &script);
  follow(site);
  advance(0, .28f, 30);
  now = 905;
  follow(site, 1);
  advance(0, .28f, 5);
  require(matches(),
          "partial open segment advances only time since the saved sample");
  follow({1, 0, 0});
  now = WeatherLedger::history + 2000;
  ledger.build(now, site, {}, &script);
  follow(site);
  advance(0, .28f, 5);
  advance(1, .8f, 190);
  advance(0, .28f, float(now - 1100));
  require(matches(),
          "an edit also ages through rain older than the current ledger");
  // The outgoing strip can stay visible for seven frames during reseed.
  // Its ambient stain must expire together with the closed runoff cache.
  now = 1200;
  ledger.build(now, site, {}, &script);
  follow(site);
  glTextureSubImage3D(textures.state, 0, 20, 60, 0, 1, 1, 1, GL_RGBA,
                      GL_FLOAT, stray.data());
  now = WeatherLedger::history + 1200;
  ledger.build(now, site, {}, &script);
  follow(site, 1);
  std::array<float, 4> expired{};
  glGetTextureSubImage(textures.state, 0, 20, 60, 0, 1, 1, 1, GL_RGBA, GL_FLOAT,
                       sizeof(expired), expired.data());
  require(expired[3] == 0, "expired rain clears grime in unseeded strips");
  require(glGetError() == GL_NO_ERROR,
          "weather archive has zero OpenGL errors");
}
void waterProof() {
  massif::load(fs::path(WORLD_DATA_DIR) / "teton_relief/relief.pgm");
  watershed::Terrain survey;
  survey.bake();
  Surface globe(survey);
  weatherProof(globe);
  PlanetVoxels v([&](Axis d) { return globe.field().elevation(d); });
  PlanetWater water;
  water.setTerrain(v);
  water.profile = true;
  RenderFrame f;
  FlightFrame camera;
  VoxelStudy::bankCamera(camera);
  f.eyeD = camera.radial * (radius + camera.altitude);
  f.forward = camera.forward();
  auto frame = [&] { water.step(f, globe, 0, false); };
  frame();
  require(water.active(), "real river wakes the 512 by 512 solver");
  auto pit = VoxelStudy::shore(15.), middle = VoxelStudy::shore(4.);
  auto probe = [&](double x, bool bed = false) {
    return water.probe(VoxelStudy::shore(x), bed);
  };
  require(probe(15)[0] < .01, "inland bank is dry before digging");
  auto upstream = probe(-7.);
  VoxelStudy::basin(v);
  frame();
  require(probe(15, true)[0] < -4 && probe(15)[0] < .001 &&
              probe(-7.) == upstream,
          "same-frame bed changes preserve water state");
  water.advanceStudy(650);
  float seep = probe(15)[0];
  std::printf("Groundwater pit depth %.3f m\n", seep);
  require(seep > .3 && seep < -probe(15, true)[0] + .1,
          "isolated pit fills from the water table");
  double pre = probe(15)[0];
  VoxelStudy::channel(v);
  frame();
  water.advanceStudy(120);
  auto flow = probe(4);
  double velocity = std::hypot(flow[1], flow[2]) / std::max(.001f, flow[0]);
  water.advanceStudy(480);
  std::printf("Shore trench speed %.3f m/s, inland depth %.3f m\n", velocity,
              probe(15)[0]);
  require(velocity > .25 && probe(15)[0] > pre + .65,
          "river breach drives discharge into inland basin");
  auto stored = water.probe(pit);
  Axis original = f.eyeD;
  f.eyeD = PlanetVoxels::point({.35, .93, -.11}, 900.);
  frame();
  require(!water.active() && water.stepMs() == 0,
          "distant high camera submits no water work");
  f.eyeD = original;
  frame();
  require(water.probe(pit) == stored &&
              std::abs(water.probe(pit, true)[0] -
                       (v.sampleColumn(pit, 1e4).open -
                        PlanetWater::referenceLevel(pit.render()))) < .12,
          "return from over 50 km restores edited bed and exact fluid state");
  water.advanceStudy(1200);
  double stageBefore = water.probe(pit)[0] + water.probe(pit, true)[0];
  f.eyeD = camera.radial * (radius + VoxelStudy::stage() + 70.);
  frame();
  require(water.cells().cell() > 1.f, "camera crosses a water LOD boundary");
  f.eyeD = camera.radial * (radius + camera.altitude);
  frame();
  double stageAfter = water.probe(pit)[0] + water.probe(pit, true)[0];
  require(std::abs(stageAfter - stageBefore) < .18,
          "water LOD resamples the settled stage across the edit");
  // Strike a second bank along this reach using the live F controller.
  // Its opening straddles the wet shoreline and initially dry land.
  Axis shore{};
  for (int x = -45; x <= 45; ++x) {
    Axis dry = VoxelStudy::shore(x, 45.), wet = VoxelStudy::shore(x - 7, 45.);
    if (water.probe(dry, true)[0] > .20f && water.probe(wet)[0] > .20f) {
      shore = dry;
      break;
    }
  }
  require(inner(shore, shore) > .9 && water.probe(shore)[0] < .02,
          "orbital breach begins on dry bank next to flowing water");
  mining::StrikeControl strike(v);
  strike.trigger(v.point(shore, v.base(shore)), mining::Simulation::tangentEast(shore), 2);
  strike.advance(3., false, {});
  frame();
  require(water.probe(shore, true)[0] < -12.,
          "live strike republishes the excavated riverbed");
  water.advanceStudy(180);
  auto inflow = water.probe(shore);
  std::printf("Orbital breach depth %.2f m, flow %.2f m/s\n", inflow[0],
              std::hypot(inflow[1], inflow[2]) / std::max(.001f, inflow[0]));
  require(inflow[0] > .3f && std::hypot(inflow[1], inflow[2]) > .1f &&
              water.excavatedDepth(shore).value_or(-1.f) == inflow[0],
          "water flows into the live strike from the river");
  // Start an independent dry bank and construct the dam before opening its
  // reservoir.
  PlanetWater dam;
  PlanetVoxels earth([&](Axis d) { return globe.field().elevation(d); });
  dam.setTerrain(earth);
  dam.profile = true;
  dam.step(f, globe, 0, false);
  VoxelStudy::basin(earth);
  VoxelStudy::channel(earth);
  VoxelStudy::dam(earth);
  dam.step(f, globe, 0, false);
  dam.advanceStudy(90);
  float held = dam.probe(middle, true)[0], before = dam.probe(pit)[0];
  VoxelStudy::blast(earth);
  dam.step(f, globe, 0, false);
  double update = dam.stepMs();
  require(held > 2 && dam.probe(middle, true)[0] < -1.8,
          "blast opens submerged gap through constructed dam");
  dam.advanceStudy(115);
  auto rush = dam.probe(middle);
  double speed = std::hypot(rush[1], rush[2]) / std::max(.001f, rush[0]);
  dam.advanceStudy(270);
  auto downstream = dam.probe(pit);
  std::printf(
      "Dam peak sample %.3f m/s, downstream rise %.3f m, bed/publish %.3f ms\n",
      speed, downstream[0] - before, update);
  require(speed > .5 && downstream[0] - before > .65,
          "dam breach releases flood wave downstream");
  Axis tunnel = VoxelStudy::shore(35.);
  double base = earth.base(tunnel);
  earth.carveSphere(tunnel, base - 7., 2.5);
  dam.step(f, globe, 0, false);
  require(std::abs(dam.probe(tunnel, true)[0] +
                   PlanetWater::referenceLevel(tunnel.render()) - base) < .3 &&
              earth.sampleColumn(tunnel, base - 7.).ceiling < base - 3.,
          "sealed gallery keeps its roof as the GPU bed");
  f.time += .017;
  dam.step(f, globe, 0, false);
  std::printf("Edited water tick + publish %.3f ms\n", dam.stepMs());
  Axis isolated = VoxelStudy::shore(27., 8.);
  earth.carveCapsule(isolated, VoxelStudy::stage() - .4, isolated,
                     earth.base(isolated) + 1., 3., .10);
  dam.step(f, globe, 0, false);
  dam.advanceStudy(9000);
  double stage = dam.probe(isolated)[0] + dam.probe(isolated, true)[0];
  dam.advanceStudy(420);
  double later = dam.probe(isolated)[0] + dam.probe(isolated, true)[0];
  std::printf(
      "Seepage equilibrium %.3f m relative to table, subsequent drift %.3f m\n",
      stage, later - stage);
  require(std::abs(stage) < .12 && std::abs(later - stage) < .06,
          "isolated excavation settles at the local water table");
  require(glGetError() == GL_NO_ERROR, "zero OpenGL errors");
}
} // namespace
int main() {
  try {
    terrain();
    Display display;
    Options o;
    o.width = o.height = 64;
    o.capture = "hidden";
    try {
      display.open(o);
      if (!GLEW_VERSION_4_6)
        return 77;
    } catch (const std::exception &e) {
      std::cerr << e.what() << '\n';
      return 77;
    }
    waterProof();
    sceneContact();
    renderedStrike();
  } catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
  }
  return 0;
}
