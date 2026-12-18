// Stage 2 Voxel Terrain Destruction verification & 1080p proof capture:
//   1. Per-seed sparse voxel edit persistence (WorldSeed hash, PVXL v2 checksum,
//      chunk manifest verification, v1 backward compatibility, corruption resilience).
//   2. Smooth crack-free watertight stitching & universal collision tracking across
//      Cliff Runner, Playable Human, Survey Bike, and Grounded Props over trenches,
//      overhangs, and tunnels.
//   3. Responsive water coupling: lake-side pit groundwater fill, riverbank breach,
//      dam construction + blowout flood wave, and LOD-crossing retention.
//   4. Explicit hydrostatic below-waterline tunnel flooding (riverbank portal +
//      sloped groundwater adit), underwater meniscus rendering, swim transitions,
//      and submerged audio/visual activation.
//   5. Strict-GL validation: GL 0x0, empty shader logs, <= 32 active samplers.
#define main outcrop_main
#include "main.cpp"
#include "test_temp.hpp"
#undef main
#include <cstdlib>
#include <iomanip>
#include <sstream>

namespace {
using namespace planet;

void require(bool ok, const char *check) {
  if (!ok)
    throw std::runtime_error(check);
  std::printf("ok  %s\n", check);
}

bool isSamplerType(GLenum type) {
  switch (type) {
  case GL_SAMPLER_1D:
  case GL_SAMPLER_2D:
  case GL_SAMPLER_3D:
  case GL_SAMPLER_CUBE:
  case GL_SAMPLER_1D_SHADOW:
  case GL_SAMPLER_2D_SHADOW:
  case GL_SAMPLER_1D_ARRAY:
  case GL_SAMPLER_2D_ARRAY:
  case GL_SAMPLER_1D_ARRAY_SHADOW:
  case GL_SAMPLER_2D_ARRAY_SHADOW:
  case GL_SAMPLER_2D_MULTISAMPLE:
  case GL_SAMPLER_2D_MULTISAMPLE_ARRAY:
  case GL_SAMPLER_CUBE_SHADOW:
  case GL_SAMPLER_BUFFER:
  case GL_SAMPLER_2D_RECT:
  case GL_SAMPLER_2D_RECT_SHADOW:
  case GL_INT_SAMPLER_1D:
  case GL_INT_SAMPLER_2D:
  case GL_INT_SAMPLER_3D:
  case GL_INT_SAMPLER_CUBE:
  case GL_INT_SAMPLER_1D_ARRAY:
  case GL_INT_SAMPLER_2D_ARRAY:
  case GL_INT_SAMPLER_2D_MULTISAMPLE:
  case GL_INT_SAMPLER_2D_MULTISAMPLE_ARRAY:
  case GL_INT_SAMPLER_BUFFER:
  case GL_INT_SAMPLER_2D_RECT:
  case GL_UNSIGNED_INT_SAMPLER_1D:
  case GL_UNSIGNED_INT_SAMPLER_2D:
  case GL_UNSIGNED_INT_SAMPLER_3D:
  case GL_UNSIGNED_INT_SAMPLER_CUBE:
  case GL_UNSIGNED_INT_SAMPLER_1D_ARRAY:
  case GL_UNSIGNED_INT_SAMPLER_2D_ARRAY:
  case GL_UNSIGNED_INT_SAMPLER_2D_MULTISAMPLE:
  case GL_UNSIGNED_INT_SAMPLER_2D_MULTISAMPLE_ARRAY:
  case GL_UNSIGNED_INT_SAMPLER_BUFFER:
  case GL_UNSIGNED_INT_SAMPLER_2D_RECT:
    return true;
  default:
    return false;
  }
}

void auditProgramStrict(GLuint prog, const char *label) {
  require(prog != 0, label);
  GLint linkOk = 0, logLen = 0;
  glGetProgramiv(prog, GL_LINK_STATUS, &linkOk);
  glGetProgramiv(prog, GL_INFO_LOG_LENGTH, &logLen);
  if (!linkOk || logLen > 1) {
    std::string log(size_t(std::max(1, logLen)), '\0');
    glGetProgramInfoLog(prog, logLen, nullptr, log.data());
    throw std::runtime_error(std::string(label) + " program log not empty: " + log);
  }
  GLsizei shaderCount = 0;
  GLuint shaders[8]{};
  glGetAttachedShaders(prog, 8, &shaderCount, shaders);
  for (GLsizei i = 0; i < shaderCount; ++i) {
    GLint compileOk = 0, sLogLen = 0;
    glGetShaderiv(shaders[i], GL_COMPILE_STATUS, &compileOk);
    glGetShaderiv(shaders[i], GL_INFO_LOG_LENGTH, &sLogLen);
    if (!compileOk || sLogLen > 1) {
      std::string log(size_t(std::max(1, sLogLen)), '\0');
      glGetShaderInfoLog(shaders[i], sLogLen, nullptr, log.data());
      throw std::runtime_error(std::string(label) + " shader log not empty: " + log);
    }
  }
  GLint uniformCount = 0;
  glGetProgramiv(prog, GL_ACTIVE_UNIFORMS, &uniformCount);
  int samplers = 0;
  for (GLint i = 0; i < uniformCount; ++i) {
    GLsizei len = 0;
    GLint size = 0;
    GLenum type = 0;
    char name[128]{};
    glGetActiveUniform(prog, GLuint(i), sizeof(name), &len, &size, &type, name);
    if (isSamplerType(type))
      samplers += std::max(1, size);
  }
  std::printf("  [GL audit] %-18s samplers=%d (limit 32), shader/program logs empty\n",
              label, samplers);
  require(samplers <= 32, "active sampler count <= 32");
  require(glGetError() == GL_NO_ERROR, "GL_NO_ERROR after program audit");
}

void saveFramebufferPng(const fs::path &path, int w, int h) {
  std::vector<uint8_t> pixels(size_t(w) * h * 3);
  glPixelStorei(GL_PACK_ALIGNMENT, 1);
  glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());
  require(glGetError() == GL_NO_ERROR, "capture glReadPixels GL_NO_ERROR");
  png_image image{};
  image.version = PNG_IMAGE_VERSION;
  image.width = uint32_t(w);
  image.height = uint32_t(h);
  image.flags = PNG_IMAGE_FLAG_FAST;
  image.format = PNG_FORMAT_RGB;
  if (!png_image_write_to_file(&image, path.string().c_str(), 0, pixels.data(),
                               -w * 3, nullptr))
    throw std::runtime_error("Cannot write " + path.string() + ": " + image.message);
}

// 1. Per-Seed Sparse Voxel Edit Persistence (PVXL v2 + v1 compat + WorldSeed hash)
void perSeedPersistence() {
  const WorldSeed seedA = presetWorld("arid-super-earth");
  const WorldSeed seedB = presetWorld("mist-jungle-moon");
  const WorldSeed seedC = numericWorld(424242);
  const uint64_t keyA = seed_io::terrainSaveKey(seedA);
  const uint64_t keyB = seed_io::terrainSaveKey(seedB);
  const uint64_t keyC = seed_io::terrainSaveKey(seedC);
  require(keyA != 0 && keyB != 0 && keyC != 0 && keyA != keyB && keyA != keyC && keyB != keyC,
          "distinct WorldSeeds produce distinct non-zero terrainSaveKeys");

  auto height = [](Axis) { return 24.; };
  PlanetVoxels v(height, [](Axis) { return PlanetVoxels::Highland; });
  Axis site = normalized({14., radius, -9.});
  Axis tA = normalized({4., radius, -9.});
  Axis tB = normalized({24., radius, -9.});
  // Mix of add, remove, material, box overhang, trench, tunnel, flatten, ramp.
  v.carveCapsule(tA, 16., tB, 16., 2.6, .18);
  v.addBox(site, 28., {4.2, .9, 3.6}, PlanetVoxels::Basalt);
  v.addSphere(normalized({-6., radius, 12.}), 25.5, 3.0, PlanetVoxels::Sandstone);
  v.flattenDisc(normalized({-6., radius, 12.}), 25.0, 5.0, 1.5);
  v.addRamp(normalized({14., radius, 4.}), 24.0, normalized({14., radius, 18.}), 28.0,
            2.2, 4.0, .65, PlanetVoxels::Gravel, .04);
  v.carveBench(normalized({-20., radius, -15.}), 18.0, 4.0, 6.0, 7.0, 1.1, .12,
               PlanetVoxels::Clay);

  test_temp::ScopedDir scratch("voxel-s2-test");
  const fs::path &tmpDir = scratch.path;
  fs::path fileA = PlanetVoxels::seedSavePath(tmpDir, keyA);
  require(v.save(fileA, keyA), "PVXL v2 save succeeds for WorldSeed A");

  // Verify v2 header fields directly.
  {
    std::ifstream in(fileA, std::ios::binary);
    char magic[4]{};
    in.read(magic, 4);
    uint32_t ver = 0;
    in.read(reinterpret_cast<char *>(&ver), 4);
    require(std::memcmp(magic, "PVXL", 4) == 0 && ver == 2,
            "PVXL save writes version 2 deterministic binary header");
  }

  PlanetVoxels reloaded(height, [](Axis) { return PlanetVoxels::Highland; });
  require(!reloaded.load(fileA, keyB) && reloaded.chunks().empty(),
          "load rejects mismatched WorldSeed key without allocating chunks");
  require(reloaded.load(fileA, keyA), "load succeeds for matching WorldSeed key");
  require(reloaded.chunks() == v.chunks() &&
              reloaded.playerChunkManifest() == v.playerChunkManifest() &&
              reloaded.playerEditCount() == v.playerEditCount(),
          "per-seed reload restores identical sparse chunk keys and edit count");
  auto colOrig = v.sampleColumn(site, 16.);
  auto colLoad = reloaded.sampleColumn(site, 16.);
  auto matOrig = v.sample(PlanetVoxels::point(site, 28.)).material;
  auto matLoad = reloaded.sample(PlanetVoxels::point(site, 28.)).material;
  require(colOrig.floor == colLoad.floor && colOrig.ceiling == colLoad.ceiling &&
              colOrig.open == colLoad.open && matOrig == matLoad &&
              matLoad == PlanetVoxels::Basalt,
          "reloaded geometry, tunnel soffit, overhang open height and materials are bit-exact");

  // Single-bit payload corruption must be caught by FNV-1a checksum without touching live edits.
  {
    std::vector<uint8_t> bytes;
    {
      std::ifstream in(fileA, std::ios::binary);
      bytes.assign(std::istreambuf_iterator<char>(in), {});
    }
    require(bytes.size() > 48, "PVXL v2 payload non-empty");
    bytes[40] ^= 0x04u;
    fs::path corrupt = tmpDir / "corrupt.pvxl";
    {
      std::ofstream out(corrupt, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char *>(bytes.data()), std::streamsize(bytes.size()));
    }
    size_t chunksBefore = reloaded.chunks().size();
    require(!reloaded.load(corrupt, keyA) && reloaded.chunks().size() == chunksBefore,
            "single-bit payload corruption rejected by FNV-1a checksum with live world intact");
  }

  // Backward compatibility: synthesize a valid PVXL v1 file and verify load().
  {
    fs::path legacy = tmpDir / "legacy-v1.pvxl";
    std::ofstream out(legacy, std::ios::binary | std::ios::trunc);
    auto putInt = [&](uint64_t val, int n) {
      for (int i = 0; i < n; ++i)
        out.put(char((val >> (8 * i)) & 0xffu));
    };
    auto putD = [&](double d) {
      uint64_t u = 0;
      std::memcpy(&u, &d, 8);
      putInt(u, 8);
    };
    const auto &e = v.edits().front();
    out.write("PVXL", 4);
    putInt(1, 4);
    putInt(keyC, 8);
    putInt(1, 4);
    putInt(e.kind, 1);
    putInt(e.material, 1);
    for (auto a : {e.a, e.b, e.half})
      for (double d : {a.x, a.y, a.z})
        putD(d);
    putD(e.brush);
    putD(e.rough);
    out.close();
    PlanetVoxels legacyLoad(height);
    require(legacyLoad.load(legacy, keyC) && legacyLoad.playerEditCount() == 1,
            "backward-compatible PVXL v1 reader loads legacy saves cleanly");
  }
}

// 2. Watertight Stitching & Universal Collision Tracking (Runner, Human, Bike, Grounded Props)
void stitchingAndCollision(PlanetScene &scene) {
  scene.voxels.clear();
  // A) Dig a through-tunnel in the Brackwater ridge, plus a trench and an overhang on flat ground.
  VoxelStudy::tunnel(scene.voxels, scene.camera);
  Axis ridge = VoxelStudy::direction(VoxelStudy::tunnelX, VoxelStudy::tunnelZ);
  double tunnelRef = scene.camera.altitude;
  auto tunnelCol = scene.voxels.sampleColumn(ridge, tunnelRef);
  require(tunnelCol.edited && std::isfinite(tunnelCol.ceiling) &&
              tunnelCol.ceiling - tunnelCol.floor > 4.0,
          "ridge tunnel carved with clear floor and overhead soffit");

  // Verify watertight Surface Nets stitching across chunk boundaries on a closed subterranean bore.
  {
    PlanetVoxels meshCheck([](Axis) { return 30.; });
    Axis a = normalized({-10., radius, 0.}), b = normalized({14., radius, 0.});
    meshCheck.carveCapsule(a, 18., b, 18., 2.8, .15);
    using VKey = std::array<int64_t, 3>;
    std::map<std::pair<VKey, VKey>, int> edges;
    int tris = 0;
    bool finiteNormals = true;
    for (const auto &[k, _] : meshCheck.chunks()) {
      auto m = VoxelMesh::build(meshCheck, k);
      Axis orig = PlanetVoxels::origin(k);
      for (size_t i = 0; i < m.indices.size(); i += 3) {
        std::array<VKey, 3> tri;
        bool inside = true;
        for (int c = 0; c < 3; ++c) {
          const auto &vtx = m.vertices.at(m.indices[i + c]);
          Axis world = orig + axis(vtx.p);
          finiteNormals &= std::isfinite(vtx.normal.x) && std::isfinite(vtx.normal.y) &&
                           std::isfinite(vtx.normal.z) &&
                           std::abs(dot(vtx.normal, vtx.normal) - 1.f) < .002f;
          inside &= PlanetVoxels::altitude(world) < 25.;
          tri[c] = {std::llround(world.x * 1e4), std::llround(world.y * 1e4),
                    std::llround(world.z * 1e4)};
        }
        if (!inside)
          continue;
        ++tris;
        for (int c = 0; c < 3; ++c)
          ++edges[std::minmax(tri[c], tri[(c + 1) % 3])];
      }
    }
    require(finiteNormals && tris > 600 &&
                std::all_of(edges.begin(), edges.end(), [](const auto &kv) { return kv.second == 2; }),
            "Surface Nets tunnel mesh is watertight (2-manifold) across chunk boundaries");
  }

  // B) Carve a trench and build a walkable overhang near dry Brackwater ground.
  Axis trenchCenter = VoxelStudy::shore(40., -20.);
  Axis trenchStart = VoxelStudy::shore(30., -20.);
  Axis trenchEnd = VoxelStudy::shore(50., -20.);
  double baseGround = scene.voxels.base(trenchCenter);
  scene.voxels.carveCapsule(trenchStart, baseGround + .6, trenchEnd, baseGround + .6, 2.8, .08);

  Axis overhangSite = VoxelStudy::shore(40., -36.);
  double overhangBase = scene.voxels.base(overhangSite);
  scene.voxels.addBox(overhangSite, overhangBase + 3.4, {5.0, .65, 5.0}, PlanetVoxels::Basalt);

  auto trenchCol = scene.columnAt(trenchCenter, baseGround + 2.0);
  require(trenchCol.edited && trenchCol.floor < baseGround - 1.5,
          "dug trench lowers collision floor by > 1.5 m");

  auto underOverhang = scene.columnAt(overhangSite, overhangBase + 1.0);
  auto overOverhang = scene.columnAt(overhangSite, overhangBase + 6.0);
  require(underOverhang.edited && std::isfinite(underOverhang.ceiling) &&
              std::abs(underOverhang.floor - overhangBase) < .2 &&
              underOverhang.ceiling > overhangBase + 2.4 &&
              underOverhang.ceiling < overhangBase + 3.1,
          "under-overhang column tracks lower ground floor and finite overhang soffit");
  require(overOverhang.edited && !std::isfinite(overOverhang.ceiling) &&
              overOverhang.floor > overhangBase + 3.8,
          "over-overhang column tracks elevated walkable overhang roof");

  // C) Cliff Runner tracking: tunnel, overhang, and trench.
  scene.camera.radial = ridge;
  scene.camera.altitude = tunnelRef;
  scene.rider.possess(scene.camera, 0.);
  auto runnerTunnel = scene.rider.column(ridge, tunnelRef);
  auto runnerTrench = scene.rider.column(trenchCenter, baseGround + 2.0);
  auto runnerOverhang = scene.rider.column(overhangSite, overhangBase + 1.0);
  require(std::abs(runnerTunnel.solid - tunnelCol.floor) < .05 &&
              std::abs(runnerTunnel.ceiling - tunnelCol.ceiling) < .05 && !runnerTunnel.wet(),
          "Cliff Runner tracks dry ridge tunnel floor and roof");
  require(std::abs(runnerTrench.solid - trenchCol.floor) < .05 &&
              std::abs(runnerOverhang.solid - underOverhang.floor) < .05 &&
              std::abs(runnerOverhang.ceiling - underOverhang.ceiling) < .05,
          "Cliff Runner tracks carved trench and overhang floor/ceiling");

  // D) Playable Human tracking across trench, under overhang, and inside tunnel.
  {
    survey_bike::PlanetTangentFrame frame;
    Axis east = normalized(wedge(Axis{0, 0, 1}, trenchCenter));
    frame.place(trenchCenter, east);
    human_char::HumanState human;
    auto query = [&](float x, float z) -> human_char::TerrainSample {
      Axis d = frame.toPlanet({x, 0.f, z}).dir;
      double ref = double(human.position.y) + .65;
      auto col = scene.columnAt(d, ref);
      float h = float(col.floor);
      float ceil = std::isfinite(col.ceiling) ? float(col.ceiling) : 1e9f;
      float wDepth = scene.waterDepthAt(d, h, ref);
      auto surf = wDepth > 1.15f  ? human_char::SurfaceKind::DeepWater
                  : wDepth > .10f ? human_char::SurfaceKind::ShallowWater
                                  : human_char::SurfaceKind::Rock;
      return {h, {0, 1, 0}, 1.f, wDepth, surf, ceil};
    };
    human.reset({0.f, float(baseGround + 1.0), 0.f}, 0.f);
    // Step human inside the dug trench and verify foot elevation drops to trench floor.
    human_char::HumanInput idle{};
    for (int i = 0; i < 60; ++i)
      human.step(1.f / 60.f, idle, query);
    require(std::abs(human.position.y - float(trenchCol.floor)) < .15f,
            "Playable Human settles cleanly onto carved trench floor");

    // Place human under the overhang and verify jump is clamped cleanly by overhang soffit.
    frame.place(overhangSite, east);
    human.reset({0.f, float(overhangBase), 0.f}, 0.f);
    human_char::HumanInput jumpIn{};
    jumpIn.jumpPressed = true;
    float maxHeadY = human.position.y + 1.72f;
    for (int i = 0; i < 45; ++i) {
      human.step(1.f / 60.f, i == 0 ? jumpIn : idle, query);
      maxHeadY = std::max(maxHeadY, human.position.y + 1.72f);
    }
    require(maxHeadY <= float(underOverhang.ceiling) + .05f,
            "Playable Human jump under overhang respects overhead voxel ceiling");
  }

  // E) Survey Bike tracking across dug trench & under overhang.
  {
    survey_bike::PlanetTangentFrame frame;
    Axis east = normalized(wedge(Axis{0, 0, 1}, trenchCenter));
    frame.place(trenchCenter, east);
    survey_bike::BikeState bike;
    auto query = [&](float x, float z) -> survey_bike::TerrainSample {
      Axis d = frame.toPlanet({x, 0.f, z}).dir;
      double ref = double(bike.position.y) + .15;
      auto col = scene.columnAt(d, ref);
      float h = float(col.floor);
      float ceil = std::isfinite(col.ceiling) ? float(col.ceiling) : 1e9f;
      return {h, {0, 1, 0}, .96f, .04f, scene.waterDepthAt(d, h, ref), .2f, ceil};
    };
    bike.park({0.f, float(trenchCol.floor), 0.f}, 0.f, query);
    survey_bike::BikeInput throttle{};
    throttle.throttle = .45f;
    for (int i = 0; i < 60; ++i)
      bike.step(1.f / 60.f, throttle, query);
    Axis bikeDir = frame.toPlanet({bike.position.x, 0.f, bike.position.z}).dir;
    double localFloor = scene.floorAt(bikeDir, double(bike.position.y) + .85);
    require(bike.groundedWheels >= 2 &&
                std::abs(double(bike.chassisOrigin().y) - localFloor) < .65,
            "Survey Bike rides smoothly along carved trench floor");

    // Verify bike under overhang stays below overhang soffit.
    frame.place(overhangSite, east);
    bike.park({0.f, float(overhangBase), 0.f}, 0.f, query);
    bike.velocity.y = 4.0f;
    for (int i = 0; i < 20; ++i)
      bike.step(1.f / 60.f, survey_bike::BikeInput{}, query);
    require(bike.position.y + .95f <= float(underOverhang.ceiling) + .06f,
            "Survey Bike stays clamped cleanly under voxel overhang ceiling");
  }

  // F) Grounded Props tracking: settling prop follows carved trench floor, scatter prop culls.
  {
    const fs::path assetPath = fs::path(WORLD_DATA_DIR).parent_path() /
                               "assets/riparian-coast/cooked/barnacle-mussel-basalt-boulder.pbrbin";
    require(fs::exists(assetPath), "riparian boulder pbrbin fixture present");
    Axis propSite = VoxelStudy::shore(55., -20.);
    double beforePropH = scene.voxels.base(propSite);
    auto floorFn = [&](V3 d) { return scene.floorAt(axis(d), beforePropH + 2.0); };
    PropRenderer testProps;
    auto &settled = testProps.place(assetPath, propSite.render(), floorFn, 0.f, .6f, 0.f, true, false);
    auto &scatter = testProps.place(assetPath, propSite.render(), floorFn, 45.f, .6f, 0.f, true, false);
    scatter.settleOnEdit = false; // Simulate fixed biome scatter tree/rock
    require(std::abs(settled.altitude - beforePropH) < .05, "prop starts anchored on uncut base");

    // Dig a trench directly beneath both props.
    scene.voxels.carveCapsule(VoxelStudy::shore(50., -20.), beforePropH + .5,
                              VoxelStudy::shore(60., -20.), beforePropH + .5, 2.6, .06);
    testProps.updateGround(scene.voxels);
    double afterPropH = scene.voxels.sampleColumn(propSite, beforePropH + 2.0).floor;
    require(afterPropH < beforePropH - 1.5, "trench excavated under grounded prop");
    require(!settled.excavated && std::abs(settled.altitude - afterPropH) < .05,
            "grounded prop settles seamlessly onto newly carved trench floor");
    require(scatter.excavated,
            "fixed biome scatter prop culls cleanly instead of floating over removed ground");
  }
}

// 3. Responsive Water Coupling (Pit Fill, Riverbank Breach, Dam Blowout, LOD Return Invariance)
void responsiveWaterAndLod(PlanetScene &scene) {
  scene.voxels.clear();
  scene.water.resetWindow();
  RenderFrame f;
  VoxelStudy::bankCamera(scene.camera);
  f.eyeD = scene.camera.radial * (radius + scene.camera.altitude);
  f.forward = scene.camera.forward();
  f.right = scene.camera.right();
  f.up = scene.camera.up();
  f.time = 10.;
  auto stepWater = [&](bool cut = false) {
    f.time += .016;
    scene.stepWater(f, cut);
  };
  auto probe = [&](double x, bool bed = false) {
    return scene.water.probe(VoxelStudy::shore(x), bed);
  };

  stepWater(true);
  require(scene.water.active(), "shallow-water solver wakes on Brackwater shore");
  require(probe(15.)[0] < .01f, "inland bank starts dry");

  // Lake-side / bank-side isolated pit groundwater fill.
  VoxelStudy::basin(scene.voxels);
  stepWater(false);
  require(probe(15., true)[0] < -4.f && probe(15.)[0] < .01f,
          "same-frame bed refresh reflects carved pit without synthetic water spawn");
  scene.water.advanceStudy(650);
  float seepDepth = probe(15.)[0];
  std::printf("  Lake/bank-side pit groundwater depth = %.3f m\n", seepDepth);
  require(seepDepth > .35f, "isolated pit beside river/lake fills from local water table");

  // Riverbank breach inflow.
  VoxelStudy::channel(scene.voxels);
  stepWater(false);
  scene.water.advanceStudy(140);
  auto breachFlow = probe(4.);
  double breachSpeed = std::hypot(breachFlow[1], breachFlow[2]) / std::max(.001f, breachFlow[0]);
  scene.water.advanceStudy(460);
  float breachDepth = probe(15.)[0];
  std::printf("  Riverbank breach speed = %.3f m/s, flooded basin depth = %.3f m\n",
              breachSpeed, breachDepth);
  require(breachSpeed > .25 && breachDepth > seepDepth + .65f,
          "riverbank breach drives dynamic inflow into carved basin");

  // LOD-crossing retention: settle at LOD 0 -> climb LOD 1 -> LOD 2 -> >600 m -> 55 km -> return LOD 2 -> 1 -> 0.
  scene.water.advanceStudy(900);
  Axis pit = VoxelStudy::shore(15.);
  float depthBefore = scene.water.probe(pit)[0];
  float bedBefore = scene.water.probe(pit, true)[0];
  double stageBefore = double(depthBefore) + double(bedBefore);
  require(scene.water.cells().cell() < 1.f, "starts at finest water LOD 0 (0.7 m)");

  // Climb through LOD 1 (75 m above stage) -> LOD 2 (220 m above stage) -> deactivated (> 700 m) -> 55 km away.
  f.eyeD = scene.camera.radial * (radius + VoxelStudy::stage() + 75.);
  stepWater(false);
  require(scene.water.active() && scene.water.cells().cell() > 1.f && scene.water.cells().cell() < 2.f,
          "crosses into water LOD 1 (1.4 m)");
  f.eyeD = scene.camera.radial * (radius + VoxelStudy::stage() + 220.);
  stepWater(false);
  require(scene.water.active() && scene.water.cells().cell() > 2.f,
          "crosses into water LOD 2 (2.8 m)");
  f.eyeD = PlanetVoxels::point({.35, .93, -.11}, 900.);
  stepWater(false);
  require(!scene.water.active(), "distant camera deactivates solver cleanly");

  // Return through LOD 2 -> LOD 1 -> LOD 0 (exercises fine-patch retention across LOD cascade!).
  f.eyeD = scene.camera.radial * (radius + VoxelStudy::stage() + 220.);
  stepWater(false);
  f.eyeD = scene.camera.radial * (radius + VoxelStudy::stage() + 75.);
  stepWater(false);
  f.eyeD = scene.camera.radial * (radius + scene.camera.altitude);
  stepWater(false);
  require(scene.water.active() && scene.water.cells().cell() < 1.f,
          "descends back to finest water LOD 0");
  float depthAfter = scene.water.probe(pit)[0];
  float bedAfter = scene.water.probe(pit, true)[0];
  double stageAfter = double(depthAfter) + double(bedAfter);
  std::printf("  LOD return invariance: stage %.4f -> %.4f m (delta %.4f m), bed %.4f -> %.4f m\n",
              stageBefore, stageAfter, std::abs(stageAfter - stageBefore), bedBefore, bedAfter);
  require(std::abs(stageAfter - stageBefore) < .05 && std::abs(bedAfter - bedBefore) < .05f,
          "LOD-crossing departure and return restores exact edited bed and settled water level");

  // Dam construction & blowout flood wave on fresh bank state.
  scene.voxels.clear();
  scene.water.resetWindow();
  stepWater(true);
  VoxelStudy::basin(scene.voxels);
  VoxelStudy::channel(scene.voxels);
  VoxelStudy::dam(scene.voxels);
  stepWater(false);
  scene.water.advanceStudy(90);
  float damBedHeld = probe(4., true)[0];
  float downstreamBefore = probe(15.)[0];
  VoxelStudy::blast(scene.voxels);
  stepWater(false);
  float damBedBlown = probe(4., true)[0];
  scene.water.advanceStudy(115);
  auto rush = probe(4.);
  double rushSpeed = std::hypot(rush[1], rush[2]) / std::max(.001f, rush[0]);
  scene.water.advanceStudy(270);
  float downstreamAfter = probe(15.)[0];
  std::printf("  Dam blowout: crest %.2f -> %.2f m, wave %.3f m/s, basin rise +%.3f m\n",
              damBedHeld, damBedBlown, rushSpeed, downstreamAfter - downstreamBefore);
  require(damBedHeld > 2.f && damBedBlown < -1.8f && rushSpeed > .5 &&
              downstreamAfter - downstreamBefore > .65f,
          "dam blowout opens submerged breach and drives flood wave downstream");
}

// 4. Below-Waterline Tunnel Flooding (Portal Exchange + Groundwater Infiltration + Swim/Audio/Visuals)
void belowWaterlineTunnelFlooding(PlanetScene &scene) {
  scene.voxels.clear();
  scene.water.resetWindow();
  const double table = VoxelStudy::stage();
  // Find the exact riverbank-to-bluff transect at z = 0 m where the river bed
  // sits below the waterline and the inland bank rises high enough for a solid roof.
  double shoreOff = 0., midOff = 20.;
  bool foundBank = false;
  for (int x = -40; x <= 40; ++x) {
    if (scene.voxels.base(VoxelStudy::shore(x - 6., 0.)) < table - .5 &&
        scene.voxels.base(VoxelStudy::shore(x, 0.)) > table + .15) {
      for (int d = 10; d <= 40; ++d) {
        if (scene.voxels.base(VoxelStudy::shore(x + d, 0.)) > table + 3.2) {
          shoreOff = double(x);
          midOff = double(x + d + 4);
          foundBank = true;
          break;
        }
      }
      if (foundBank)
        break;
    }
  }
  require(foundBank, "located riverbank-to-bluff transect for below-waterline tunnel");

  // A) Carve a below-waterline tunnel directly into the Brackwater riverbank bluff:
  //    Portal opens into the river at shore(shoreOff - 6, 0), bores inland to
  //    shore(midOff + 10, 0) underneath the intact bluff roof!
  Axis tPortal = VoxelStudy::shore(shoreOff - 6., 0.);
  Axis tMid = VoxelStudy::shore(midOff, 0.);
  Axis tEnd = VoxelStudy::shore(midOff + 10., 0.);
  scene.voxels.carveCapsule(tPortal, table - .70, tEnd, table - 1.05, 2.05, .10);

  auto midCol = scene.voxels.sampleColumn(tMid, table - .9);
  std::printf("  Riverbank tunnel transect x=%.0f mid=%.0f: bluff=%.2f m, floor=%.2f m, roof=%.2f m, table=%.2f m\n",
              shoreOff, midOff, scene.voxels.base(tMid), midCol.floor, midCol.ceiling, table);
  require(midCol.edited && std::isfinite(midCol.ceiling) &&
              midCol.floor < table - 1.8 && midCol.ceiling > table + .3,
          "riverbank below-waterline tunnel has intact roof and floor > 1.8 m below waterline");

  // B) Carve an inland sloped hillside adit whose entrance is above water
  //    and slopes down below the water table under the bluff.
  Axis aditEntry = VoxelStudy::shore(midOff + 6., -26.);
  Axis aditDeep = VoxelStudy::shore(midOff + 24., -26.);
  double entryBase = scene.voxels.base(aditEntry);
  scene.voxels.carveCapsule(aditEntry, entryBase + .4, aditDeep, table - 1.4, 2.1, .10);

  // Wake solver and advance to flood both below-waterline tunnels hydrostatically.
  RenderFrame f;
  VoxelStudy::place(scene.camera, VoxelStudy::shore(shoreOff - 14., 0.), table + 8., tMid, table - .5);
  f.eyeD = scene.camera.radial * (radius + scene.camera.altitude);
  f.forward = scene.camera.forward();
  f.right = scene.camera.right();
  f.up = scene.camera.up();
  f.time = 20.;
  scene.stepWater(f, true);
  require(!scene.water.seaCaves().empty(), "below-waterline tunnels detected as hydraulic cavities");

  scene.water.advanceStudy(900);
  auto floodedStage = scene.water.chamberStage(tMid, midCol.floor + .8);
  require(floodedStage.has_value() && *floodedStage > table - .35 && *floodedStage < table + .35,
          "riverbank below-waterline tunnel floods hydrostatically to river waterline");
  std::printf("  Flooded riverbank tunnel: floor=%.2f m, roof=%.2f m, water stage=%.2f m (table=%.2f m)\n",
              midCol.floor, midCol.ceiling, *floodedStage, table);

  // Verify the sloped groundwater adit also flooded below the water table.
  auto aditCol = scene.voxels.sampleColumn(aditDeep, table - 1.4);
  if (aditCol.edited && std::isfinite(aditCol.ceiling) && aditCol.floor < table - .5) {
    auto aditStage = scene.water.chamberStage(aditDeep, aditCol.floor + .5);
    std::printf("  Sloped groundwater adit: floor=%.2f m, roof=%.2f m, water stage=%.2f m\n",
                aditCol.floor, aditCol.ceiling, aditStage.value_or(aditCol.floor));
    require(aditStage.has_value() && *aditStage > aditCol.floor + .8,
            "sloped below-waterline adit fills hydrostatically via groundwater infiltration");
  }

  // Verify Cliff Runner and Playable Human swim inside the flooded tunnel!
  auto runnerWet = scene.rider.column(tMid, midCol.floor + .8);
  require(runnerWet.wet() && runnerWet.water > midCol.floor + 1.5,
          "Cliff Runner detects deep flooded water inside below-waterline tunnel");
  {
    survey_bike::PlanetTangentFrame frame;
    Axis east = normalized(wedge(Axis{0, 0, 1}, tMid));
    frame.place(tMid, east);
    human_char::HumanState human;
    auto query = [&](float x, float z) -> human_char::TerrainSample {
      Axis d = frame.toPlanet({x, 0.f, z}).dir;
      double ref = double(human.position.y) + .65;
      auto col = scene.columnAt(d, ref);
      float h = float(col.floor);
      float ceil = std::isfinite(col.ceiling) ? float(col.ceiling) : 1e9f;
      float wDepth = scene.waterDepthAt(d, h, ref);
      auto surf = wDepth > 1.15f  ? human_char::SurfaceKind::DeepWater
                  : wDepth > .10f ? human_char::SurfaceKind::ShallowWater
                                  : human_char::SurfaceKind::Rock;
      return {h, {0, 1, 0}, 1.f, wDepth, surf, ceil};
    };
    human.reset({0.f, float(midCol.floor + .5), 0.f}, 0.f);
    human_char::HumanInput swimFwd{};
    swimFwd.moveForward = .6f;
    for (int i = 0; i < 60; ++i)
      human.step(1.f / 60.f, swimFwd, query);
    require(human.mode == human_char::LocomotionMode::Swimming &&
                human.audio.waterDepth > 1.5f &&
                human.position.y + 1.45f <= float(midCol.ceiling) + .06f,
            "Playable Human swims inside flooded below-waterline tunnel under its soffit");
  }

  // Render a frame with camera submerged inside the flooded tunnel & verify underwater audio + visuals.
  scene.offline = true;
  double eyeSubAlt = midCol.floor + .65;
  VoxelStudy::place(scene.camera, tMid, eyeSubAlt, tPortal, eyeSubAlt + .15);
  RenderFrame subView;
  subView.eyeD = scene.camera.radial * (radius + scene.camera.altitude);
  subView.forward = scene.camera.forward();
  subView.right = scene.camera.right();
  subView.up = scene.camera.up();
  subView.fov = 1.0f;
  subView.aspect = 1.f;
  scene.draw(64, 64, 3040., .016, &subView);
  require(scene.water.bindings().depth > .8f && scene.audioListener.submerged &&
              scene.audioListener.submersionDepthM > .8f &&
              scene.listenerWater().submerged > .8f,
          "submerged camera inside flooded tunnel activates underwater audio & visual depth");

  // Strict GL audit on all voxel & sculpt-water shader programs!
  const VoxelRenderer *vr = scene.voxelRenderer();
  require(vr != nullptr, "VoxelRenderer active after drawing voxel scene");
  auditProgramStrict(vr->landProgram(), "VoxelLand");
  auditProgramStrict(vr->casterProgram(), "VoxelCaster");
  auditProgramStrict(vr->waterProgram(), "VoxelSculptWater");
  require(glGetError() == GL_NO_ERROR, "zero OpenGL errors across below-waterline tunnel render");
}

// 1080p Proof Capture Mode (--capture-sheet <outDir>)
void captureProofShots(const fs::path &outDir) {
  fs::create_directories(outDir);
  constexpr int W = 1920, H = 1080;
  PlanetScene scene;
  scene.offline = true;

  auto renderPanel = [&](const char *filename, double t, int settleFrames = 10) {
    scene.resetTemporal();
    RenderFrame f;
    f.eyeD = scene.camera.radial * (radius + scene.camera.altitude);
    f.forward = scene.camera.forward();
    f.right = scene.camera.right();
    f.up = scene.camera.up();
    f.fov = 1.0f;
    f.aspect = float(W) / float(H);
    for (int i = 0; i < settleFrames; ++i)
      scene.draw(W, H, t + i * .016, .016, &f);
    fs::path p = outDir / filename;
    saveFramebufferPng(p, W, H);
    std::printf("captured %s (%dx%d)\n", p.string().c_str(), W, H);
  };

  auto syncWaterAtCamera = [&](double t, bool cut) {
    RenderFrame f;
    f.eyeD = scene.camera.radial * (radius + scene.camera.altitude);
    f.forward = scene.camera.forward();
    f.right = scene.camera.right();
    f.up = scene.camera.up();
    f.time = t;
    scene.stepWater(f, cut);
  };

  // --- Row 1: Riverbank Breach (Before | During | After) ---
  VoxelStudy::bankCamera(scene.camera);
  syncWaterAtCamera(3010., true);
  renderPanel("01_riverbank_before.png", 3010., 10);

  VoxelStudy::basin(scene.voxels);
  VoxelStudy::channel(scene.voxels);
  syncWaterAtCamera(3011., false);
  scene.water.advanceStudy(95);
  renderPanel("02_riverbank_breach_during.png", 3012., 10);

  scene.water.advanceStudy(720);
  renderPanel("03_riverbank_breach_after.png", 3024., 10);

  // --- Row 2: Lake-Side Pit Fill & Dam Blowout (Pit Fill | Dam Held | Dam Blowout Flood) ---
  scene.voxels.clear();
  scene.water.resetWindow();
  VoxelStudy::bankCamera(scene.camera);
  syncWaterAtCamera(3030., true);
  VoxelStudy::basin(scene.voxels);
  syncWaterAtCamera(3031., false);
  scene.water.advanceStudy(1100);
  renderPanel("04_lakeside_pit_filled.png", 3048., 10);

  // Build channel + clay dam holding water back, then blast dam!
  scene.voxels.clear();
  scene.water.resetWindow();
  VoxelStudy::bankCamera(scene.camera);
  syncWaterAtCamera(3050., true);
  VoxelStudy::basin(scene.voxels);
  VoxelStudy::channel(scene.voxels);
  VoxelStudy::dam(scene.voxels);
  syncWaterAtCamera(3051., false);
  scene.water.advanceStudy(120);
  renderPanel("05_dam_held_before_blast.png", 3054., 10);

  VoxelStudy::blast(scene.voxels);
  syncWaterAtCamera(3055., false);
  scene.water.advanceStudy(145);
  renderPanel("06_dam_blowout_flood.png", 3058., 10);

  // --- Row 3: Carved Dry Tunnel | Below-Waterline Flooded Tunnel Meniscus | Submerged Underwater Tunnel ---
  scene.voxels.clear();
  scene.water.resetWindow();
  VoxelStudy::tunnel(scene.voxels, scene.camera);
  renderPanel("07_dry_ridge_tunnel.png", 3070., 10);

  // Carve wide sunlit below-waterline tunnel into the Brackwater riverbank bluff so both the
  // stone arch, water meniscus, and submerged interior are clearly legible.
  scene.voxels.clear();
  scene.water.resetWindow();
  const double table = VoxelStudy::stage();
  double shoreOff = 0., midOff = 20.;
  for (int x = -40; x <= 40; ++x) {
    if (scene.voxels.base(VoxelStudy::shore(x - 6., 0.)) < table - .5 &&
        scene.voxels.base(VoxelStudy::shore(x, 0.)) > table + .15) {
      bool ok = false;
      for (int d = 10; d <= 40; ++d) {
        if (scene.voxels.base(VoxelStudy::shore(x + d, 0.)) > table + 3.2) {
          shoreOff = double(x);
          midOff = double(x + d + 4);
          ok = true;
          break;
        }
      }
      if (ok)
        break;
    }
  }
  Axis tPortal = VoxelStudy::shore(shoreOff - 6., 0.);
  Axis tEnd = VoxelStudy::shore(midOff + 10., 0.);
  scene.voxels.carveCapsule(tPortal, table - .55, tEnd, table - .95, 2.05, .12);
  // Look into the flooded riverbank tunnel from just above the meniscus near the portal arch.
  VoxelStudy::place(scene.camera, VoxelStudy::shore(midOff - 10., 0.), table + .85,
                    VoxelStudy::shore(midOff + 8., 0.), table - .15);
  syncWaterAtCamera(3080., true);
  scene.water.advanceStudy(950);
  renderPanel("08_flooded_tunnel_meniscus.png", 3095., 10);

  // Drop camera below the waterline inside the flooded tunnel looking back toward the sunlit portal!
  Axis tMid = VoxelStudy::shore(midOff, 0.);
  auto midCol = scene.voxels.sampleColumn(tMid, table - .8);
  VoxelStudy::place(scene.camera, tMid, midCol.floor + .70,
                    VoxelStudy::shore(shoreOff - 5., 0.), table + .35);
  renderPanel("09_flooded_tunnel_submerged.png", 3098., 10);

  const VoxelRenderer *vr = scene.voxelRenderer();
  require(vr != nullptr, "VoxelRenderer active during 1080p capture");
  auditProgramStrict(vr->landProgram(), "VoxelLand-1080p");
  auditProgramStrict(vr->casterProgram(), "VoxelCaster-1080p");
  auditProgramStrict(vr->waterProgram(), "VoxelSculptWater-1080p");
  require(glGetError() == GL_NO_ERROR, "1080p capture completed with GL 0x0");
}
} // namespace

int main(int argc, char **argv) {
  setenv("OUTCROP_STRICT_SHADER_LOG", "1", 1);
  try {
    fs::path captureDir;
    for (int i = 1; i < argc; ++i) {
      if (std::string(argv[i]) == "--capture-sheet" && i + 1 < argc)
        captureDir = argv[++i];
    }

    if (captureDir.empty())
      perSeedPersistence();

    Display display;
    Options o;
    o.width = captureDir.empty() ? 64 : 1920;
    o.height = captureDir.empty() ? 64 : 1080;
    o.capture = "hidden";
    try {
      display.open(o);
      if (!GLEW_VERSION_4_6)
        return 77;
    } catch (const std::exception &e) {
      std::cerr << e.what() << '\n';
      return 77;
    }

    if (!captureDir.empty()) {
      captureProofShots(captureDir);
      return 0;
    }

    PlanetScene scene;
    stitchingAndCollision(scene);
    responsiveWaterAndLod(scene);
    belowWaterlineTunnelFlooding(scene);
    require(glGetError() == GL_NO_ERROR, "voxel_destruction_s2_test final GL_NO_ERROR");
  } catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
  }
  return 0;
}
