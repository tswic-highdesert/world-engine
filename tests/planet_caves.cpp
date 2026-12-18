// Dedicated verification test for Procedural Subterranean Caves, Basalt Lava
// Tubes & Coastal Sea-Cave Overhangs on PlanetVoxels Surface Nets.
#define main outcrop_main
#include "main.cpp"
#undef main
#include <cmath>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace {
using namespace planet;

void require(bool ok, const char *check) {
  if (!ok)
    throw std::runtime_error(std::string("FAIL: ") + check);
  std::printf("ok  %s\n", check);
}

void testDeterministicCarvingAndWatertightMesh() {
  // Analytical sloped hillside rising smoothly along +Z (north) from 20 m to 75 m.
  const Axis origin{0.0, 1.0, 0.0};
  const Axis inward{0.0, 0.0, 1.0};
  auto slopeHeight = [&](Axis d) {
    double z = d.z * double(radius);
    return 24.0 + std::clamp((z + 10.0) * 0.55, -8.0, 48.0);
  };

  caves::CaveNetwork netA, netB, netDiff;
  netA.buildSynthetic(slopeHeight, origin, inward, caves::CaveKind::LimestoneGrotto, 424242ULL);
  netB.buildSynthetic(slopeHeight, origin, inward, caves::CaveKind::LimestoneGrotto, 424242ULL);
  netDiff.buildSynthetic(slopeHeight, origin, inward, caves::CaveKind::LimestoneGrotto, 999999ULL);

  require(netA.all().size() == 1 && netB.all().size() == 1,
          "synthetic grotto builds one complete cave system");
  const auto &cA = netA.all().front();
  const auto &cB = netB.all().front();
  const auto &cD = netDiff.all().front();

  require(cA.edits.size() == cB.edits.size() && !cA.edits.empty(),
          "deterministic cave edit count matches for identical seed");
  bool exactEdits = true;
  for (size_t i = 0; i < cA.edits.size(); ++i) {
    const auto &ea = cA.edits[i];
    const auto &eb = cB.edits[i];
    if (ea.kind != eb.kind || ea.material != eb.material ||
        ea.a.x != eb.a.x || ea.a.y != eb.a.y || ea.a.z != eb.a.z ||
        ea.b.x != eb.b.x || ea.b.y != eb.b.y || ea.b.z != eb.b.z ||
        ea.brush != eb.brush || ea.rough != eb.rough) {
      exactEdits = false;
      break;
    }
  }
  require(exactEdits, "3D cave spline carving is bit-identical for same seed");

  bool diffSpline = false;
  for (size_t i = 0; i < std::min(cA.nodes.size(), cD.nodes.size()); ++i) {
    if (std::abs(cA.nodes[i].x - cD.nodes[i].x) > 1e-4)
      diffSpline = true;
  }
  require(diffSpline, "different seed produces distinct 3D cave spline");

  // Install edits into PlanetVoxels and verify Surface Nets watertight meshing,
  // walkable headroom >= 2.5 m, and subterranean sky-occlusion AO.
  PlanetVoxels voxels(slopeHeight, [](Axis) { return PlanetVoxels::Sandstone; });
  voxels.installGeology(netA.collectEdits());
  require(!voxels.chunks().empty(), "cave edits populate PlanetVoxels chunks");

  double minHeadroom = cA.minWalkableHeadroom(voxels);
  std::printf("  Limestone Grotto synthetic min headroom: %.2f m\n", minHeadroom);
  require(std::isfinite(minHeadroom) && minHeadroom >= 2.5,
          "walkable floor clearance >= 2.5 m along grotto spline");

  // Verify watertight manifold interior chamber edges across chunk boundaries
  // and dark interior AO under solid rock roof. Count all Surface Nets triangles
  // first so edges near the portal/skylight threshold receive both incident faces,
  // then verify every subterranean interior edge has exactly 2 incident faces.
  using Vertex = std::array<int64_t, 3>;
  std::map<std::pair<Vertex, Vertex>, int> allEdges;
  std::map<Vertex, bool> isInterior;
  int interiorTris = 0, roofs = 0, floors = 0, darkInteriorVerts = 0;
  bool finiteUnitNormals = true;
  for (const auto &[key, chunk] : voxels.chunks()) {
    auto mesh = VoxelMesh::build(voxels, key);
    Axis chunkOrigin = voxels.origin(key);
    bool innerChunk = true;
    for (int dz = -1; dz <= 1 && innerChunk; ++dz)
      for (int dy = -1; dy <= 1 && innerChunk; ++dy)
        for (int dx = -1; dx <= 1 && innerChunk; ++dx) {
          if (!dx && !dy && !dz)
            continue;
          PlanetVoxels::Key nb{key[0] + dx, key[1] + dy, key[2] + dz};
          if (!voxels.chunks().count(nb))
            innerChunk = false;
        }
    for (size_t i = 0; i < mesh.indices.size(); i += 3) {
      std::array<Vertex, 3> xyz;
      bool deepInterior = innerChunk;
      for (int k = 0; k < 3; ++k) {
        const auto &v = mesh.vertices.at(mesh.indices[i + k]);
        Axis worldPos = chunkOrigin + axis(v.p);
        float n2 = dot(v.normal, v.normal);
        if (!std::isfinite(n2) || std::abs(n2 - 1.f) > 0.005f)
          finiteUnitNormals = false;
        Axis dir = normalized(worldPos);
        double surfaceAlt = slopeHeight(dir);
        double alt = PlanetVoxels::altitude(worldPos);
        bool deep = innerChunk && (surfaceAlt - alt > 4.0);
        deepInterior &= deep;
        xyz[k] = {std::llround(worldPos.x * 1e3),
                  std::llround(worldPos.y * 1e3),
                  std::llround(worldPos.z * 1e3)};
        if (deep)
          isInterior[xyz[k]] = true;
        if (surfaceAlt - alt > 4.0) {
          float upDot = dot(v.normal, dir.render());
          roofs += upDot < -0.55f;
          floors += upDot > 0.55f;
          darkInteriorVerts += v.ao < 0.25f;
        }
      }
      for (int k = 0; k < 3; ++k)
        ++allEdges[std::minmax(xyz[k], xyz[(k + 1) % 3])];
      if (deepInterior)
        ++interiorTris;
    }
  }
  int interiorEdgeCount = 0, openCracks = 0, saddlePinches = 0;
  for (const auto &[edge, count] : allEdges) {
    if (isInterior[edge.first] && isInterior[edge.second]) {
      ++interiorEdgeCount;
      if (count == 1) {
        ++openCracks;
        if (openCracks <= 4)
          std::printf("    crack edge (%.2f,%.2f,%.2f)-(%.2f,%.2f,%.2f)\n",
                      edge.first[0] * 1e-4, edge.first[1] * 1e-4, edge.first[2] * 1e-4,
                      edge.second[0] * 1e-4, edge.second[1] * 1e-4, edge.second[2] * 1e-4);
      } else if (count != 2) {
        ++saddlePinches;
      }
    }
  }
  std::printf("  Surface Nets interior tris=%d edges=%d roofs=%d floors=%d darkVerts=%d openCracks=%d saddlePinches=%d\n",
              interiorTris, interiorEdgeCount, roofs, floors, darkInteriorVerts, openCracks, saddlePinches);
  require(finiteUnitNormals && roofs > 40 && floors > 40,
          "Surface Nets produce finite unit normals on cave roofs and floors");
  require(interiorTris > 800 && interiorEdgeCount > 1000 && openCracks == 0,
          "every subterranean Surface Nets chamber edge is watertight (zero open cracks)");
  require(darkInteriorVerts > 50,
          "subterranean rock vertices compute true dark sky-occlusion AO (< 0.25)");

  // Verify enclosure factor: 0 outside -> smooth mid-range at portal -> ~1 deep inside.
  Axis outsidePt = cA.toWorld(0.0, slopeHeight(cA.dirAt(0.0, -24.0)) + 2.0, -24.0);
  Axis onRoofPt = cA.toWorld(0.0, slopeHeight(cA.dirAt(0.0, 28.0)) + 2.5, 28.0);
  auto deepNode = cA.evalSpline(0.86);
  Axis deepPt = cA.toWorld(deepNode.x, deepNode.alt + 2.0, deepNode.z);

  auto encOut = netA.sample(voxels, outsidePt);
  auto encRoof = netA.sample(voxels, onRoofPt);
  auto encPortal = netA.sample(voxels, cA.portalCenter);
  auto encDeep = netA.sample(voxels, deepPt);
  std::printf("  Enclosure outside=%.3f onRoof=%.3f portal=%.3f deep=%.3f\n",
              encOut.enclosure, encRoof.enclosure, encPortal.enclosure, encDeep.enclosure);
  require(encOut.enclosure < 0.01f && encRoof.enclosure < 0.01f,
          "enclosure factor is 0 outside portal and above solid cave roof");
  require(encPortal.enclosure > 0.05f && encPortal.enclosure < 0.85f,
          "enclosure factor transitions smoothly at entrance arch");
  require(encDeep.enclosure >= 0.85f && encDeep.skyVisibility <= 0.15f,
          "enclosure factor reaches ~1 deep inside cavern");
}

void testAudioReverbAndWindDamping() {
  WindAudio outsideAudio, caveAudio;
  constexpr int frames = 48000; // 1.0 s at 48 kHz
  std::vector<float> outBuf(size_t(frames) * 2, 0.f);
  std::vector<float> caveBuf(size_t(frames) * 2, 0.f);

  planet::FaunaAudioCue openCue{};
  openCue.beds.caveEnclosure = 0.f;
  openCue.beds.caveDrip = 0.f;
  openCue.beds.caveReverb = 0.f;

  planet::FaunaAudioCue caveCue{};
  caveCue.beds.caveEnclosure = 0.96f;
  caveCue.beds.caveDrip = 0.90f;
  caveCue.beds.caveReverb = 0.88f;

  outsideAudio.render(outBuf.data(), frames, 0.f, 1.8f, nullptr, nullptr, &openCue);
  caveAudio.render(caveBuf.data(), frames, 0.f, 1.8f, nullptr, nullptr, &caveCue);

  auto rms = [](const std::vector<float> &buf, size_t startFrame) {
    double sum = 0.0;
    size_t count = 0;
    for (size_t i = startFrame * 2; i < buf.size(); ++i) {
      if (!std::isfinite(buf[i]) || std::abs(buf[i]) > 1.001f)
        return -1.0;
      sum += double(buf[i]) * double(buf[i]);
      ++count;
    }
    return std::sqrt(sum / std::max<size_t>(1, count));
  };

  double openRms = rms(outBuf, 12000);
  double caveRms = rms(caveBuf, 12000);
  std::printf("  Audio RMS (1.8 wind): open=%.4f cave=%.4f\n", openRms, caveRms);
  require(openRms > 0.02 && caveRms > 0.001 && caveRms < openRms * 0.55,
          "cave enclosure damps exterior wind in Living World Audio S2");

  // Verify cave drip + echo reverb produces audible, bounded ambience even with zero wind.
  WindAudio quietCaveAudio;
  std::vector<float> quietBuf(size_t(frames) * 2, 0.f);
  quietCaveAudio.render(quietBuf.data(), frames, 0.f, 0.f, nullptr, nullptr, &caveCue);
  double dripRms = rms(quietBuf, 4000);
  std::printf("  Audio RMS (0 wind, cave drip+reverb): %.5f\n", dripRms);
  require(dripRms > 0.0005 && dripRms < 0.35,
          "cave ambience synthesizes finite subterranean drip and echo reverb");
}

void testAllThreeCavesAndGpuRender() {
  // Enable strict shader logs so any shader warning fails the test.
  setenv("OUTCROP_STRICT_SHADER_LOG", "1", 1);
  Display display;
  Options o;
  o.width = o.height = 128;
  o.capture = "hidden";
  try {
    display.open(o);
    if (!GLEW_VERSION_4_6)
      std::exit(77);
  } catch (const std::exception &e) {
    std::printf("skip GPU cave test: %s\n", e.what());
    std::exit(77);
  }
  while (glGetError() != GL_NO_ERROR) {}

  {
    PlanetScene scene;
    scene.offline = true;
    require(scene.caves.all().size() == 3,
            "PlanetScene initializes all 3 canonical cave systems");

    // Verify walkable headroom >= 2.5 m and enclosure transitions across all 3 planet caves.
    for (const auto &c : scene.caves.all()) {
      double headroom = c.minWalkableHeadroom(scene.voxels);
      auto deepNode = c.evalSpline(0.84);
      Axis deepPos = c.toWorld(deepNode.x, deepNode.alt + 2.0, deepNode.z);
      auto deepSample = scene.caves.sample(scene.voxels, deepPos);
      V3 sDir = sunDirection(c.idealTime);
      float sunSin = dot(c.originDir.render(), sDir);
      auto midCol = scene.voxels.sampleColumn(c.dirAt(c.evalSpline(0.55).x, c.evalSpline(0.55).z),
                                              c.evalSpline(0.55).alt + 2.0);
      std::printf("  Planet cave '%s': elev=%.1f m, idealTime=%.0f s (sunSin=%.2f), "
                  "minHeadroom=%.2f m, midFloor=%.1f midCeil=%.1f midOpen=%.1f, deepEnclosure=%.3f\n",
                  c.name.c_str(), c.baseElevation, c.idealTime, sunSin, headroom,
                  midCol.floor, midCol.ceiling, midCol.open, deepSample.enclosure);
      require(std::isfinite(headroom) && headroom >= 2.5,
              "planet cave maintains >= 2.5 m walkable headroom for Human/Bike");
      require(deepSample.enclosure >= 0.78f,
              "planet cave reaches high enclosure deep inside chamber");
      if (c.kind == caves::CaveKind::BasaltLavaTube)
        require(c.baseElevation > 250.0,
                "Highland Basalt Lava Tube sits high and dry on highland ridge");
    }

    // Render every cave proof shot and verify zero GL errors (0x0).
    for (const char *shot : {"cave-jungle-arch", "cave-jungle-interior",
                             "cave-lava-tube", "cave-sea-arch"}) {
      double t = scene.caves.shotTimeOffset(shot);
      scene.visit(shot, t);
      scene.draw(128, 128, t);
      float zCenter = 0.f;
      glGetTextureSubImage(scene.post.sceneDepth, 0, 64, 64, 0, 1, 1, 1,
                           GL_DEPTH_COMPONENT, GL_FLOAT, sizeof(zCenter), &zCenter);
      GLenum err = glGetError();
      std::printf("  Rendered %s (GL 0x%x, centerZ=%.6f, dist=%.1f m, chunks=%zu)\n",
                  shot, unsigned(err), zCenter, zCenter > 0.f ? 0.24f / zCenter : -1.f,
                  scene.voxels.chunks().size());
      require(err == GL_NO_ERROR, "cave shot renders with GL 0x0");
    }
  }
}

} // namespace

int main() {
  testDeterministicCarvingAndWatertightMesh();
  testAudioReverbAndWindDamping();
  testAllThreeCavesAndGpuRender();
  std::printf("ALL planet_caves_test CHECKS PASSED\n");
  return 0;
}
