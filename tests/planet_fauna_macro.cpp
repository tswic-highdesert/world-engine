// Exercise the living world through the same clock and texture upload as
// flight.
#define main outcrop_main
#include "main.cpp"
#undef main

namespace {
using namespace planet;
using S = SpeciesId;
const double &dt = ClimateFloraGrid::stepSeconds;
void require(bool ok, const char *reason) {
  if (!ok)
    throw std::runtime_error(reason);
}
double distance(Axis a, Axis b) {
  return radius * std::acos(std::clamp(inner(a, b), -1., 1.));
}
bool same(Axis a, Axis b) { return a.x == b.x && a.y == b.y && a.z == b.z; }
void deterministic(const MacroFaunaSim &a, const MacroFaunaSim &b) {
  for (int i = 0; i < MacroFaunaSim::capacity; ++i) {
    const auto &x = a.cohorts()[i], &y = b.cohorts()[i];
    require(x.id == y.id && x.seed == y.seed && same(x.pos, y.pos) &&
                x.adults == y.adults && x.juveniles == y.juveniles &&
                x.energy == y.energy && x.targetCohortId == y.targetCohortId,
            "cohort replay diverged");
  }
  require(a.stats().decomposedKg == b.stats().decomposedKg &&
              a.stats().predationKills == b.stats().predationKills,
          "trophic replay diverged");
}
void gpu(Surface &surface) {
  surface.bindFaunaOverlay();
  std::vector<MacroFaunaSim::Texel> density, flow, scavenging;
  surface.faunaSim().textureData(density, flow, scavenging);
  for (int unit : {24, 25}) {
    GLint tex = 0, format = 0;
    glActiveTexture(GL_TEXTURE0 + unit);
    glGetIntegerv(GL_TEXTURE_BINDING_2D_ARRAY, &tex);
    require(tex != 0, "unbound fauna texture");
    glGetTextureLevelParameteriv(tex, 0, GL_TEXTURE_INTERNAL_FORMAT, &format);
    require(format == GL_RGBA16F, "fauna format");
    auto &source = unit == 24 ? density : flow;
    std::vector<MacroFaunaSim::Texel> pixels(source.size());
    glGetTextureImage(tex, 0, GL_RGBA, GL_FLOAT,
                      pixels.size() * sizeof(pixels[0]), pixels.data());
    for (size_t i = 0; i < pixels.size(); ++i)
      for (int k = 0; k < 4; ++k) {
        float actual = pixels[i][k], expected = source[i][k];
        require(std::abs(actual - expected) <=
                    .000001f + .001f * std::abs(expected),
                "fauna GPU parity");
      }
  }
  glActiveTexture(GL_TEXTURE0);
  require(glGetError() == GL_NO_ERROR, "fauna texture GL error");
}
void feedback(Surface &surface) {
  auto &grid = surface.seasonGrid();
  auto &sim = surface.faunaSim();
  ClimateFloraGrid controlGrid(surface.field());
  MacroFaunaSim control(controlGrid);
  // One seek and two smaller increments must consume the same forage, create
  // the same carcasses and leave every random stream at the same position.
  grid.seek(dt * 2);
  controlGrid.seek(0);
  controlGrid.seek(dt * 2);
  deterministic(sim, control);
  auto &cohorts = sim.cohorts();
  auto herd = std::find_if(cohorts.begin(), cohorts.end(), [&](auto &h) {
    return h.id && h.species == S::SedgeStrider && h.size() > 45 &&
           grid.floraData()[sim.cellOf(h.pos)].forageBiomass > .20f;
  });
  require(herd != cohorts.end(), "missing grazing herd");
  int pasture = sim.cellOf(herd->pos);
  require(bool(control.beginHydration(herd->id)), "control grazing lease");
  auto old = sim.cellSummaries();
  auto kills = sim.stats().predationKills;
  grid.seek(dt * 3);
  controlGrid.seek(dt * 3);
  require(controlGrid.floraData()[pasture].forageBiomass -
                  grid.floraData()[pasture].forageBiomass >
              .001f,
          "real herd failed to deplete pasture");
  int killSites = 0;
  for (int c = 0; c < ClimateFloraGrid::count; ++c)
    if (sim.cellSummaries()[c].killPulse > old[c].killPulse + .55f &&
        sim.cellSummaries()[c].carcassMass > 0)
      ++killSites;
  require(sim.stats().predationKills > kills && killSites,
          "hunts failed to deposit carcasses");

  // Use the hydration contract to stage a marine carcass and a kite 33 km
  // away. The matched control has the same positions and surviving counts.
  int site = -1;
  for (int c = 0; c < ClimateFloraGrid::count; ++c) {
    auto &g = grid.geographyCells()[c];
    if (g.landFraction == 0 && grid.floraData()[c].nutrientFlux < .65f &&
        sim.cellSummaries()[c].carcassMass < .01f) {
      site = c;
      break;
    }
  }
  require(site >= 0, "missing marine decomposition site");
  Axis target = grid.geographyCells()[site].center,
       tangent = normalized(wedge(target, {0, 0, 1}));
  Axis launch = normalized(target + tangent * .055);
  uint32_t kite = 0, leviathan = 0;
  for (auto &h : cohorts) {
    if (h.id && h.species == S::CarrionKite)
      kite = h.id;
    if (h.id && h.species == S::PelagicLeviathan && h.adults >= 2)
      leviathan = h.id;
  }
  int survivingAdults = 0, young = 0;
  FaunaCohort previousClaim;
  for (auto *world : {&sim, &control}) {
    auto bird = world->beginHydration(kite),
         whale = world->beginHydration(leviathan);
    require(bird && whale && !world->beginHydration(kite),
            "duplicate hydration ownership");
    bird->energy = .84f;
    bird->pos = launch;
    require(world->commitDehydration(*bird, 0), "return kite");
    survivingAdults = --whale->adults;
    young = whale->juveniles;
    whale->pos = target;
    whale->energy = .76f;
    whale->health = .82f;
    float before = world->cellSummaries()[site].carcassMass;
    float kg = world == &sim ? traits(S::PelagicLeviathan).bodyKg : 0;
    require(world->commitDehydration(*whale, kg), "return marine survivors");
    require(world->cellSummaries()[site].carcassMass == before + kg &&
                !world->commitDehydration(*whale, kg),
            "duplicate carcass deposit");
    if (world == &sim)
      previousClaim = *whale;
    auto found = world->queryCohortsWithin(target, 2);
    require(std::find(found.begin(), found.end(), leviathan) != found.end(),
            "hydration radius query");
  }
  // Keep the control whale leased for the same interval. An unrelated death
  // at this cell otherwise gives the control its own 2,400 kg nutrient pulse.
  auto controlLocked = control.beginHydration(leviathan);
  require(bool(controlLocked), "control marine lease");
  auto locked = sim.beginHydration(leviathan);
  require(locked && same(locked->pos, target) && locked->energy == .76f &&
              locked->adults == survivingAdults && locked->juveniles == young &&
              locked->health == .82f &&
              !sim.commitDehydration(previousClaim, 100),
          "micro state round trip");
  double digested = sim.stats().decomposedKg;
  grid.seek(dt * 6);
  controlGrid.seek(dt * 6);
  auto &whale = cohorts[leviathan % sim.capacity];
  require(whale.hydrated && same(whale.pos, target) && whale.energy == .76f &&
              whale.size() == survivingAdults + young,
          "macro changed leased cohort");
  require(distance(cohorts[kite % sim.capacity].pos, target) <
                  distance(launch, target) - 10000 &&
              distance(cohorts[kite % sim.capacity].pos, target) <
                  distance(control.cohorts()[kite % sim.capacity].pos, target),
          "kite did not converge on fresh carcass");
  require(sim.stats().decomposedKg > digested &&
              grid.floraData()[site].nutrientFlux >
                  controlGrid.floraData()[site].nutrientFlux + .015f,
          "carcass mineralization did not enrich water");
  controlLocked->adults = controlLocked->juveniles = 0;
  require(control.commitDehydration(*controlLocked, 0), "return control marine lease");
  locked->adults = locked->juveniles = 0;
  require(sim.commitDehydration(*locked, 0) && !sim.beginHydration(leviathan),
          "extinct slot still live");
  surface.updateSeasons(dt * 6);
  gpu(surface);
  grid.advanceTo(30 * daySeconds);
  controlGrid.advanceTo(30 * daySeconds);
  require(grid.floraData()[site].nutrientFlux >
              controlGrid.floraData()[site].nutrientFlux + .02f,
          "marine carcass fertilization did not persist into the next season");
}

struct MigrationSample {
  double latitude, elevation;
};
void stability(Surface &surface) {
  auto &grid = surface.seasonGrid();
  auto &sim = surface.faunaSim();
  // Reconstruct the world without the experimental carcass.
  grid.seek(0);
  auto initial = sim.stats();
  std::unordered_map<uint32_t, MigrationSample> summer;
  int summerDay = int(seasonTimestamp("summer") / daySeconds),
      winterDay = int(seasonTimestamp("winter") / daySeconds);
  double minCorrelation = 1;
  for (int day = 1; day <= 360; ++day) {
    grid.seek(day * daySeconds);
    auto &stats = sim.stats();
    require(stats.liveCohorts < sim.capacity && stats.activeCarcassMass > 0 &&
                std::isfinite(stats.activeCarcassMass),
            "pool exhausted or carcass mass invalid");
    for (int k = 0; k < 12; ++k)
      require(stats.speciesCounts[k] > initial.speciesCounts[k] / 8 &&
                  stats.speciesCounts[k] < initial.speciesCounts[k] * 4,
              "species outside coexistence bounds");
    std::array<double, 3> shifts{};
    std::array<int, 3> samples{};
    double correlated = 0, packs = 0;
    for (auto &h : sim.cohorts()) {
      if (!h.id)
        continue;
      require(std::abs(inner(h.pos, h.pos) - 1) < 1e-10 &&
                  std::isfinite(dot(h.vel, h.vel)) && h.energy >= 0 &&
                  h.energy <= 1 && h.hydration >= 0 && h.hydration <= 1 &&
                  h.health >= 0 && h.health <= 1 &&
                  std::isfinite(h.reproCharge),
              "invalid live cohort");
      auto &g = grid.geographyCells()[sim.cellOf(h.pos)];
      auto habitat = traits(h.species).habitat;
      if (habitat == Habitat::Marine)
        require(g.elevationM < 0 && g.landFraction < .5f,
                "marine cohort ashore");
      if (habitat == Habitat::Land || habitat == Habitat::Litter)
        require(g.elevationM >= 0 && g.landFraction >= .5f,
                "land cohort at sea");
      if (day % 30 == 0 && h.species == S::ThornHound) {
        auto local = sim.queryCohortsWithin(h.pos, 30000);
        ++packs;
        correlated += std::any_of(local.begin(), local.end(), [&](uint32_t id) {
          return sim.cohorts()[id % sim.capacity].species == S::SedgeStrider;
        });
      }
      // Paired summer/winter observations of the same northern home-range
      // cohorts exclude births, deaths and hemisphere selection as
      // explanations.
      if (h.natalSite.z < .25 || h.natalSite.z > .85)
        continue;
      int k = h.species == S::SedgeStrider       ? 0
              : h.species == S::CragCapra        ? 1
              : h.species == S::PelagicLeviathan ? 2
                                                 : -1;
      if (k < 0)
        continue;
      double lat = std::asin(h.pos.z) * 180 / pi;
      if (day % 120 == summerDay)
        summer[h.id] = {lat, g.elevationM};
      if (day % 120 == winterDay && summer.count(h.id)) {
        auto prev = summer.at(h.id);
        shifts[k] +=
            k == 1 ? prev.elevation - g.elevationM : prev.latitude - lat;
        ++samples[k];
      }
    }
    if (packs)
      minCorrelation = std::min(minCorrelation, correlated / packs);
    if (day % 120 == winterDay) {
      for (int k = 0; k < 3; ++k) {
        require(samples[k] >= 8, "insufficient paired migration sample");
        shifts[k] /= samples[k];
      }
      std::cout << "Year " << 1 + day / 120
                << " summer minus winter (strider degrees, capra m, leviathan "
                   "degrees) "
                << shifts[0] << " " << shifts[1] << " " << shifts[2] << '\n';
      require(shifts[0] > 1 && shifts[1] > 12 && shifts[2] > 1,
              "seasonal migration direction");
      summer.clear();
    }
  }
  auto &s = sim.stats();
  std::cout << "Day 360: " << s.liveCohorts << " cohorts; births "
            << s.births - initial.births << "; kills "
            << s.predationKills - initial.predationKills << "; starvation "
            << s.starvationDeaths - initial.starvationDeaths << "; fissions "
            << s.fissions - initial.fissions << "; active carcass kg "
            << s.activeCarcassMass
            << "; minimum pack fraction within 30 km of striders "
            << minCorrelation << '\n';
  for (int k = 0; k < 12; ++k)
    std::cout << faunaRoster[k].name << " " << s.speciesCounts[k] << "\n";
  require(minCorrelation > .65 && s.fissions > initial.fissions &&
              s.births > initial.births && s.scavengedKg > initial.scavengedKg,
          "pack association or recruitment failed");
}
// A live grazing or fertilization edit has to survive a climate checkpoint.
void checkpoint(ClimateFloraGrid &grid) {
  constexpr int boundary = 3 * 720;
  grid.advanceTo((boundary - 1) * dt);
  int site = -1;
  for (int i = 0; i < ClimateFloraGrid::count; ++i) {
    auto f = grid.floraData()[i];
    if (grid.geographyCells()[i].landFraction == 1 && f.forageBiomass > .32f &&
        f.nutrientFlux < .65f) {
      site = i;
      break;
    }
  }
  require(site >= 0, "missing checkpoint pasture");
  grid.applyGrazing(site, 1);
  grid.addNutrientPulse(site, .31f);
  float enriched = grid.floraData()[site].nutrientFlux;
  grid.advanceTo(boundary * dt);
  require(grid.floraData()[site].forageBiomass < .02f &&
              grid.floraData()[site].nutrientFlux >= enriched - .014f,
          "checkpoint discarded living forage or nutrient history");
}
// After playback carries the world across an epoch boundary, a direct seek
// must rebuild that epoch rather than continue the edited trajectory.
void epochSeek(Surface &surface) {
  auto &grid = surface.seasonGrid();
  const double target = (3 * 720 + 9) * dt;
  grid.seek(target);
  ClimateFloraGrid controlGrid(surface.field());
  MacroFaunaSim control(controlGrid);
  controlGrid.seek(target);
  deterministic(surface.faunaSim(), control);
  for (int i = 0; i < ClimateFloraGrid::count; ++i)
    require(grid.floraData()[i].forageBiomass ==
                    controlGrid.floraData()[i].forageBiomass &&
                grid.floraData()[i].nutrientFlux ==
                    controlGrid.floraData()[i].nutrientFlux,
            "direct seek kept a previous epoch's history");
}
} // namespace

int main() {
  try {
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
    feedback(surface);
    stability(surface);
    checkpoint(surface.seasonGrid());
    epochSeek(surface);
  } catch (const std::exception &err) {
    std::cerr << err.what() << '\n';
    return 1;
  }
}
