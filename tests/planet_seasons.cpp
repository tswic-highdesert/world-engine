// Exercise the real orbital clock, fixed-step solver, GPU upload and shader
// sampler.
#define main outcrop_main
#include "main.cpp"
#undef main

namespace {
using namespace planet;
void check(bool condition, const char *what) {
  if (!condition)
    throw std::runtime_error(what);
}
void calendar() {
  V3 sun = sunDirection(0),
     old = unit({float(std::cos(1.991)), float(std::sin(1.991)), -.225f});
  check(std::abs(sun.z + .225f) < 1e-6 && dot(sun, old) > .99997f,
        "solar epoch moved");
  check(yearSeconds == 2376000 && ClimateFloraGrid::stepSeconds == 4950,
        "calendar units");
  double equinox = -lambda0 / weatherTau * yearSeconds;
  double before = std::nextafter(equinox, 0.);
  check(seasonPhase(before) < 1. && dayOfYear(before) < 120., "equinox rounded outside calendar");
  for (auto name : seasons) {
    double t = seasonTimestamp(name);
    check(seasonName(t) == name && dayOfYear(t) >= 0 && dayOfYear(t) < 120,
          "season timestamp");
    check(dot(sunDirection(t), V3{0, 1, 0}) > .7, "capture in darkness");
    check(std::abs(seasonPhase(t) - seasonPhase(t - 11 * yearSeconds)) < 1e-12,
          "calendar wrap");
  }
}
void climateLaws() {
  using namespace seasons_model;
  ClimateCell plain{
      normalized({0, .7, .72}), 100, 1, 0, .05f, .7f, .05f, .1f, .7f, 0};
  auto south = plain, mountain = plain, coast = plain, ocean = plain;
  south.center.z *= -1;
  mountain.elevationM += 1500;
  coast.oceanProximity = 1;
  ocean.landFraction = 0;
  ocean.oceanProximity = 1;
  ocean.coastalScore = .9f;
  std::array<ClimateCell, 5> sites{plain, south, mountain, coast, ocean};
  std::array<SeasonState, 5> state, summer{}, winter{};
  for (unsigned i = 0; i < state.size(); ++i)
    state[i] = initial(sites[i]);
  std::array<float, 2> peaks{-100, -100};
  std::array<int, 2> peakDay{};
  double equinox = -lambda0 / weatherTau * yearSeconds;
  for (int step = -720; step <= 480; ++step) {
    Forcing w(equinox + step * ClimateFloraGrid::stepSeconds, {});
    for (unsigned i = 0; i < sites.size(); ++i)
      seasons_model::step(sites[i], w, state[i].climate, state[i].flora);
    if (step == 148)
      summer = state;
    if (step == 388)
      winter = state;
    if (step >= 64 && step <= 220 && step % 4 == 0)
      for (int i = 0; i < 2; ++i) {
        float temp = state[i == 0 ? 0 : 3].climate.tempC;
        if (temp > peaks[i]) {
          peaks[i] = temp;
          peakDay[i] = step / 4;
        }
      }
  }
  check(summer[0].climate.tempC > winter[0].climate.tempC + 16 &&
            winter[1].climate.tempC > summer[1].climate.tempC + 16,
        "hemispheric inversion");
  check(summer[0].climate.tempC - summer[2].climate.tempC > 8,
        "elevation lapse rate");
  check(peakDay[1] >= peakDay[0] + 4 && peaks[1] < peaks[0],
        "maritime thermal lag");
  check(winter[0].climate.snowpackM > .05f && summer[0].climate.snowpackM == 0,
        "snowpack cycle");
  check(summer[0].flora.forageBiomass > winter[0].flora.forageBiomass + .18f &&
            summer[0].flora.canopyVitality >
                winter[0].flora.canopyVitality + .2f,
        "land growing season");
  check(summer[4].flora.forageBiomass > winter[4].flora.forageBiomass + .23f,
        "marine bloom");
  float snow = 0, frozen = liquidWater(snow, -5, .03f, .15f);
  float thawed = liquidWater(snow, 14, .002f, .30f);
  check(frozen == 0 && thawed > .002f &&
            std::abs(thawed + snow - .032f) < 1.e-6f,
        "meltwater balance");
  auto dry = initial(plain), snowy = dry;
  dry.climate.tempC = snowy.climate.tempC = 12;
  snowy.climate.snowpackM = .04f;
  Forcing thaw(seasonTimestamp("spring"), {});
  seasons_model::step(plain, thaw, dry.climate, dry.flora);
  seasons_model::step(plain, thaw, snowy.climate, snowy.flora);
  check(snowy.climate.soilMoisture > dry.climate.soilMoisture + .02f,
        "meltwater did not enter soil");
}

void readback(Surface &surface) {
  // Include all three-way cube corners, face edges and ordinary interior
  // samples.
  std::vector<field::vec4> directions;
  auto append = [&](V3 d) { directions.emplace_back(d.x, d.y, d.z, 0); };
  append(jungleRegion()); // include the cell edited by the coupling hooks
  for (int f = 0; f < 6; ++f)
    for (float u : {-1.f, -.53f, .17f, 1.f})
      for (float v : {-1.f, -.70f, .32f, 1.f})
        append(cubeDirection(f, u, v));
  std::string source =
      std::string("#version 460 core\n") + seasonGridGLSL + R"GLSL(
    layout(local_size_x=1) in;
    layout(std430,binding=0) readonly buffer Positions { vec4 directions[]; };
    layout(std430,binding=1) writeonly buffer Samples { SeasonPair results[]; };
    void main() { uint i=gl_GlobalInvocationID.x; results[i]=sampleSeasonGrid(directions[i].xyz); }
  )GLSL";
  Program shader(source.c_str());
  GLuint buffers[2];
  glCreateBuffers(2, buffers);
  glNamedBufferData(buffers[0], directions.size() * sizeof(directions[0]),
                    directions.data(), GL_STATIC_DRAW);
  std::vector<SeasonState> gpu(directions.size());
  glNamedBufferData(buffers[1], gpu.size() * sizeof(gpu[0]), nullptr,
                    GL_STREAM_READ);
  shader.use();
  surface.bindSeasons();
  for (int i = 0; i < 2; ++i)
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, i, buffers[i]);
  glDispatchCompute(unsigned(gpu.size()), 1, 1);
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
  glGetNamedBufferSubData(buffers[1], 0, gpu.size() * sizeof(gpu[0]),
                          gpu.data());
  glDeleteBuffers(2, buffers);
  for (unsigned i = 0; i < gpu.size(); ++i) {
    auto d = directions[i];
    auto cpu = surface.seasonGrid().sample({d.x, d.y, d.z});
    std::array<float, 8> a, b;
    static_assert(sizeof(a) == sizeof(cpu));
    std::memcpy(a.data(), &cpu, sizeof(a));
    std::memcpy(b.data(), &gpu[i], sizeof(b));
    for (int k = 0; k < 8; ++k)
      check(std::abs(a[k] - b[k]) < (k == 0 ? .036f : .002f),
            "CPU/GPU bilinear sampling mismatch");
  }
}
void gridLaws(Surface &surface) {
  auto &grid = surface.seasonGrid();
  double t = 720 * ClimateFloraGrid::stepSeconds;
  // Cross a checkpoint in playback, then rebuild it from a distant year.
  grid.seek(t - 2 * ClimateFloraGrid::stepSeconds);
  grid.seek(t);
  grid.seek(t + ClimateFloraGrid::stepSeconds);
  auto climate = grid.climateData();
  auto flora = grid.floraData();
  grid.seek(-3 * yearSeconds);
  surface.updateSeasons(t + ClimateFloraGrid::stepSeconds);
  check(!std::memcmp(climate.data(), grid.climateData().data(),
                     climate.size() * sizeof(climate[0])) &&
            !std::memcmp(flora.data(), grid.floraData().data(),
                         flora.size() * sizeof(flora[0])),
        "seek and playback disagree");
  readback(surface);
  for (int f = 0; f < 6; ++f)
    for (float s : {-.997f, -.5f, 0.f, .51f, .997f})
      for (int axis = 0; axis < 2; ++axis)
        for (float sign : {-1.f, 1.f}) {
          auto at = [&](float edge) {
            return grid.sample(cubeDirection(f, axis ? s : sign * edge,
                                             axis ? sign * edge : s));
          };
          auto a = at(.99999f), b = at(1.00001f);
          check(std::abs(a.climate.tempC - b.climate.tempC) < .05f &&
                    std::abs(a.flora.forageBiomass - b.flora.forageBiomass) <
                        .002f,
                "cross-face discontinuity");
        }
  V3 d = jungleRegion();
  auto before = grid.sample(d);
  grid.applyGrazing(d, .12f);
  grid.addNutrientPulse(d, .20f);
  auto after = grid.sample(d);
  check(after.flora.forageBiomass < before.flora.forageBiomass &&
            after.flora.nutrientFlux > before.flora.nutrientFlux,
        "grazing or nutrient pulse lost");
  surface.updateSeasons(t + ClimateFloraGrid::stepSeconds);
  readback(surface);
}
} // namespace

int main() {
  try {
    calendar();
    climateLaws();
    Display display;
    Options o;
    o.width = o.height = 64;
    o.capture = "hidden";
    display.open(o);
    massif::load(
        (fs::path(WORLD_DATA_DIR) / "teton_relief/relief.pgm").string());
    watershed::Terrain survey;
    survey.bake();
    Surface surface(survey);
    gridLaws(surface);
    check(glGetError() == GL_NO_ERROR, "OpenGL error in seasons test");
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
