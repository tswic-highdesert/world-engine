// Exercise live edits through the surface, the resident tile bake and the
// terrain-field binding used by the GPU foliage nursery.
#define main outcrop_main
#include "main.cpp"
#undef main

namespace {
using namespace planet;

void require(bool condition, const char *why) {
  if (!condition)
    throw std::runtime_error(why);
}
void apply(Surface &surface, const outpost::Manifest &manifest) {
  std::string error;
  if (!surface.setOutposts(manifest, error))
    throw std::runtime_error(error);
}

void compareEcology(Surface &surface, outpost::Manifest manifest) {
  auto ramp = manifest.stamps.front();
  auto pad = ramp, trench = ramp;
  pad.id = "00-pad";
  pad.kind = outpost::StampKind::FlattenPad;
  pad.grade = 0.;
  trench.id = "zz-trench";
  trench.kind = outpost::StampKind::CarveTrench;
  trench.grade = 0.;
  trench.pose.altitudeOffset = 0.;
  trench.depth = 15.;
  // A large footprint samples the nonlocal branch of the spherical log map.
  trench.footprint = {250000., 180000., .4};
  manifest.stamps = {trench, ramp, pad};
  apply(surface, manifest);
  auto probe = buildProgram("outpost-ecology-test",
                            "#version 460 core\n" + fieldHostGLSL +
                                unfoldGLSL(outpost::terrainGLSL()) + R"GLSL(
layout(local_size_x=1) in;
struct Sample { dvec4 dirHeight; dvec4 ecology; };
layout(std430,binding=0) buffer Results { Sample samples[]; };
void main() {
  uint i=gl_GlobalInvocationID.x;
  dvec3 dir=samples[i].dirHeight.xyz;
  samples[i].ecology=dvec4(outpostEcology(dir));
  samples[i].dirHeight.w=outpostHeight(dir,samples[i].dirHeight.w);
}
)GLSL");
  surface.bindTerrainField(*probe);
  struct Sample {
    std::array<double, 4> dirHeight, ecology;
  };
  static_assert(sizeof(Sample) == 64);
  auto frame = outpost::frame(ramp.pose);
  std::vector<Sample> samples;
  std::vector<outpost::Effect> expected;
  for (double x : {0., 60., 115., 145., 1000., 273000., 350001.}) {
    Axis dir = outpost::offset(frame, x, .12 * x);
    samples.push_back({{dir.x, dir.y, dir.z, 1234.}, {}});
    expected.push_back(surface.field().outpostOverlay()->evaluate(dir, 1234.));
  }
  GLuint output;
  glCreateBuffers(1, &output);
  GLsizeiptr bytes = GLsizeiptr(samples.size() * sizeof(Sample));
  glNamedBufferStorage(output, bytes, samples.data(), 0);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, output);
  glDispatchCompute(GLuint(samples.size()), 1, 1);
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
  glFinish();
  glGetNamedBufferSubData(output, 0, bytes, samples.data());
  for (size_t i = 0; i < samples.size(); ++i) {
    const auto &e = expected[i];
    const auto &got = samples[i];
    require(got.ecology[0] == double(e.cleared),
            "GPU foundation clearance differs");
    require(std::abs(got.ecology[1] - e.drainageDelta) < 1.e-6 &&
                std::abs(got.ecology[2] - e.soilDepthDelta) < 1.e-6 &&
                std::abs(got.ecology[3] - e.screeDelta) < 1.e-6,
            "GPU ecology differs");
    require(std::abs(got.dirHeight[3] - e.height) < 1.e-7,
            "GPU height composition differs");
  }
  glDeleteBuffers(1, &output);
}

void verifyTiles(Surface &surface) {
  constexpr int level = 12, count = 1 << level, half = count / 2;
  constexpr double span = 2. / count;
  constexpr int res = TileCache::resolution;
  // Drive the cache owned by this mutable surface directly so LOD selection
  // cannot evict our distant control tile or change the two seam samples.
  auto &cache = const_cast<TileCache &>(surface.tiles());
  auto tile = [&](int face, int x, int y) -> TileCache::Request {
    return {TileCache::key(face, level, x, y),
            x * span - 1.,
            y * span - 1.,
            span,
            face,
            level,
            1.f,
            0.f};
  };
  std::array<TileCache::Request, 4> tiles = {
      tile(0, count - 1, half), tile(5, 0, half), tile(2, 3696, 1751),
      tile(3, half, half)};
  uint64_t frame = 0;
  auto layer = [&](size_t i) { return cache.find(tiles[i].key, frame); };
  auto bake = [&](std::array<bool, 4> dirty) {
    ++frame;
    std::vector<TileCache::Request> missing;
    for (size_t i = 0; i < tiles.size(); ++i) {
      bool absent = layer(i) < 0;
      require(absent == dirty[i], "edit invalidated the wrong resident tiles");
      if (absent)
        missing.push_back(tiles[i]);
    }
    require(cache.bake(missing, frame, int(tiles.size())) == 0,
            "tiles failed to bake");
    glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
  };
  auto canopy = [&] {
    std::vector<std::array<uint8_t, 2>> pixels(res * res);
    glGetTextureSubImage(cache.canopyTexture(), 0, 0, 0, layer(2), res, res, 1,
                         GL_RG, GL_UNSIGNED_BYTE, GLsizei(pixels.size() * 2),
                         pixels.data());
    return pixels;
  };
  require(tileSynthSource().find("OutpostFootprints") == std::string::npos,
          "native synthesis shader contains the outpost SSBO");
  bake({true, true, true, true});
  auto leftBase = cache.readHeights(layer(0)),
       rightBase = cache.readHeights(layer(1));
  auto forestBase = canopy();
  auto crown = std::max_element(forestBase.begin(), forestBase.end(),
                                [](auto a, auto b) { return a[1] < b[1]; });
  require((*crown)[1] > 0, "jungle grove fixture has no canopy");
  size_t pixel = size_t(crown - forestBase.begin());

  outpost::Manifest manifest;
  manifest.seed = 111;
  auto pose = outpost::location(cubeAxis(0, 1., 0.));
  pose.altitudeOffset = 48.;
  pose.headingDeg = 32.;
  manifest.stamps = {
      {"ramp", outpost::StampKind::GradeRamp, pose, {100., 67., .6}, .09, 0.}};
  apply(surface, manifest);
  bake({true, true, false, false});
  auto left = cache.readHeights(layer(0)), right = cache.readHeights(layer(1));
  require(left[res - 1] != leftBase[res - 1], "ramp had no effect");
  for (int y = 0; y < res; ++y) {
    int i = y * res + res - 1;
    require(left[i] == right[y * res],
            "edited height differs across cube seam");
    Axis dir = cubeAxis(0, 1., span * y / (res - 1));
    auto e = surface.field().outpostOverlay()->evaluate(dir, leftBase[i]);
    require(std::abs(left[i] - e.height) < .002,
            "baked height differs from CPU evaluator");
  }
  apply(surface, manifest);
  bake({false, false, false, false});

  // Moving from the seam into the forest must restore the old native tiles.
  // A structure alone clears its foundation at the new location.
  auto structure = outpost::location(
      cubeAxis(2, tiles[2].u + span * (pixel % res) / (res - 1),
               tiles[2].v + span * (pixel / res) / (res - 1)));
  auto moved = manifest;
  moved.stamps.clear();
  moved.structures = {{"ramp", "test-hut", structure, {25., 20., .35}}};
  apply(surface, moved);
  bake({true, true, true, false});
  require(cache.readHeights(layer(0)) == leftBase &&
              cache.readHeights(layer(1)) == rightBase,
          "move left stale heights at the old footprint");
  require(canopy()[pixel] == std::array<uint8_t, 2>{0, 0},
          "structure left its canopy standing");
  moved.structures.clear();
  apply(surface, moved);
  bake({false, false, true, false});
  require(canopy() == forestBase,
          "removing the last footprint left stale canopy");
  apply(surface, moved);
  bake({false, false, false, false});
  compareEcology(surface, manifest);
}
} // namespace

int main() {
  Display display;
  try {
    Options options;
    options.capture = "hidden";
    options.width = options.height = 32;
    display.open(options);
    if (!GLEW_VERSION_4_6)
      throw std::runtime_error("OpenGL 4.6 is required");
  } catch (const std::exception &error) {
    std::cerr << "Skipping GPU tile test: " << error.what() << '\n';
    return 77;
  }
  try {
    massif::load(fs::path(WORLD_DATA_DIR) / "teton_relief/relief.pgm");
    watershed::Terrain survey;
    survey.bake();
    planet::Surface surface(survey, 111);
    verifyTiles(surface);
    require(glGetError() == GL_NO_ERROR,
            "outpost tile test produced a GL error");
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
