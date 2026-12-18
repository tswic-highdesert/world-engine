#include "planet_fauna_micro.hpp"
#include "wind_audio.hpp"
#include <cstring>
#include <iostream>
#include <sstream>

namespace {
using namespace planet;
void check(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

void burnBudget() {
  using namespace seasons_model;
  ClimateCell meadow{{0, 1, 0}, 100, 1, 0, .05f, .6f, .3f, .2f, .33f, 0};
  SeasonalClimate w{29, 0, .21f, .45f};
  SeasonalFlora v{.85f, .52f, .9f, .33f};
  Disturbance d{};
  check(!ignite(meadow, {29, 0, .21f, .08f}, v, d, 0), "low drought ignition");
  check(!ignite(meadow, {16, 0, .47f, .83f}, v, d, 0),
        "a cool scar was mistaken for drought stress");
  check(ignite(meadow, w, v, d, 0), "dry lightning did not ignite");
  burnStep(meadow, w, v, d, 0);
  check(v.forageBiomass < .75f && v.canopyVitality < .8f &&
            v.nutrientFlux > .45f && w.droughtFire > .7f && d.charScar > .2f &&
            d.burnIntensity > 0,
        "fuel or ash budget");
  for (int reason = 0; reason < 4; ++reason) {
    auto site = meadow;
    auto weather = w;
    auto foliage = v;
    auto fire = d;
    if (reason == 1)
      site.landFraction = 0;
    if (reason == 2)
      weather.snowpackM = .1f;
    if (reason == 3)
      foliage.forageBiomass = .01f;
    burnStep(site, weather, foliage, fire, reason == 0 ? .5f : 0.f);
    check(!fire.burnIntensity && fire.charScar > 0,
          "failed extinguishment or lost scar");
  }
  for (int i = 0; i < 12; ++i)
    burnStep(meadow, w, v, d, 0);
  auto control = v;
  control.nutrientFlux = meadow.baseNutrients;
  float charPeak = d.charScar, mature = v.canopyVitality,
        barren = v.forageBiomass;
  SeasonalClimate unburned = w;
  for (int i = 1; i <= 360; ++i) {
    Forcing sun(i * ClimateFloraGrid::stepSeconds, {});
    step(meadow, sun, w, v);
    burnStep(meadow, w, v, d, .25f);
    step(meadow, sun, unburned, control);
    if (i == 40)
      check(v.forageBiomass > control.forageBiomass && v.forageBiomass > barren,
            "pioneer grass failed on nutrient-enriched soil");
  }
  check(d.charScar < charPeak * .4f && d.successionAge >= 89 &&
            v.canopyVitality > mature + .25f,
        "multi-season canopy succession");
}

void marineBudget(const ClimateFloraGrid &grid) {
  ClimateCell open{{0, 1, 0}, -3000, 0, .1f, 0, .3f, 0, 0, .45f, 1};
  seasons_model::Forcing summer(seasonTimestamp("summer"), {});
  auto bloom = [&](ClimateCell cell) {
    auto state = seasons_model::initial(cell);
    for (int i = 0; i < 120; ++i)
      seasons_model::step(cell, summer, state.climate, state.flora);
    return state.flora.forageBiomass;
  };
  auto reef = open, shelf = open, vent = open;
  reef.nursery = .8f;
  shelf.upwelling = .8f;
  vent.vent = .8f;
  check(bloom(reef) > bloom(open) + .09f && bloom(shelf) > bloom(open) + .09f &&
            bloom(vent) > bloom(open) + .09f,
        "missing reef, shelf or vent productivity");
  int reefs = 0, breaks = 0, vents = 0;
  for (auto &cell : grid.geographyCells()) {
    reefs += cell.nursery > .1f;
    breaks += cell.upwelling > .1f;
    vents += cell.vent > .1f;
  }
  check(reefs > 10 && breaks > 10 && vents > 10,
        "marine habitat absent from planet");
}

std::array<double, 2> audioEnergy(const FaunaAudioCue &cue) {
  WindAudio audio;
  std::ostringstream pcm;
  audio.writeFrame(pcm, 0, 1, 0, 0, nullptr, nullptr, &cue);
  auto bytes = pcm.str();
  check(bytes.size() == 48000 * 2 * sizeof(float), "wildlife sample count");
  std::array<double, 2> power{};
  for (size_t i = 0; i < 96000; ++i) {
    float value;
    std::memcpy(&value, bytes.data() + i * sizeof(value), sizeof(value));
    check(std::isfinite(value) && std::abs(value) < 1.f,
          "wildlife audio exceeded headroom");
    power[i % 2] += double(value) * value;
  }
  return power;
}
void voices() {
  using Cue = FaunaAudioCue;
  std::array<double, Cue::Count> signatures{};
  Cue all;
  for (int i = 0; i < Cue::Count; ++i) {
    Cue one;
    one.add(Cue::Voice(i), 1.f, .8f);
    all.add(Cue::Voice(i), 1.f, .3f);
    auto energy = audioEnergy(one);
    check(energy[1] > .001 && energy[1] > 6 * energy[0],
          "inaudible or unpanned wildlife voice");
    for (int j = 0; j < i; ++j)
      check(std::abs(energy[1] - signatures[j]) > .001,
            "identical species voice response");
    signatures[i] = energy[1];
  }
  check(audioEnergy(all)[0] > .1, "silent full wildlife mix");
}

void habitatAudio() {
  using Cue = FaunaAudioCue;
  Cue pack;
  pack.add(Cue::Hound, .85f, -.8f, 3.f);
  pack.add(Cue::Hound, 1.f, .9f, 68.f);
  const auto &caller = pack.sources[Cue::Hound];
  check(caller.pan == -.8f && caller.distanceMetres == 3.f && caller.gain == .85f &&
            pack.gains[Cue::Hound][0] > 2.f * pack.gains[Cue::Hound][1],
        "distant pack member displaced or centered the nearby caller");
  Cue quiet;
  check(audioEnergy(quiet) == std::array<double, 2>{}, "empty habitat audible");
  using Beds = Cue::HabitatBeds;
  for (auto layer : {&Beds::jungle, &Beds::rain, &Beds::surf, &Beds::kelp,
                     &Beds::bubbles, &Beds::vent, &Beds::ridge}) {
    Cue solo;
    solo.beds.*layer = 1.f;
    auto heard = audioEnergy(solo);
    check(heard[0] > .001 && heard[1] > .001, "habitat bed fell silent");
  }
  pack.beds.vent = .8f;
  pack.beds.ventPan = .7f;
  WindAudio capture, listener;
  std::ostringstream output;
  constexpr int frames = 48000;
  std::vector<float> pcm(frames * 2);
  capture.writeFrame(output, 0, 1, 0.f, 0.f, nullptr, nullptr, &pack);
  listener.render(pcm.data(), frames, 0.f, 0.f, nullptr, nullptr, &pack);
  const auto bytes = output.str();
  check(bytes.size() == pcm.size() * sizeof(float) &&
            std::memcmp(pcm.data(), bytes.data(), bytes.size()) == 0,
        "capture and listener rendered different habitat audio");
}

void fireFront(ClimateFloraGrid &grid, MacroFaunaSim &macro) {
  const auto dt = ClimateFloraGrid::stepSeconds;
  grid.seek(0);
  seasons_model::Forcing weather(dt, {});
  int source = -1, target = -1;
  for (int i = 0; i < grid.count; ++i) {
    auto &g = grid.geographyCells()[i];
    if (g.landFraction < 1 || g.elevationM < 1)
      continue;
    V3 n = g.center.render();
    int j = grid.downwindCell(i, surfaceWind(n, dt));
    auto &neighbor = grid.geographyCells()[j];
    if (neighbor.landFraction < 1 || grid.climateData()[j].droughtFire < .18f ||
        grid.floraData()[j].forageBiomass < .055f ||
        grid.disturbanceData()[j].charScar > 0 ||
        localRain(n * radius, weather.storms) > .06 ||
        localRain(neighbor.center.render() * radius, weather.storms) > .06)
      continue;
    if (!grid.showcaseIgnition(n) ||
        grid.disturbanceData()[i].burnIntensity == 0)
      continue;
    source = i;
    target = j;
    break;
  }
  check(source >= 0, "missing downwind dry pasture");
  Axis center = grid.geographyCells()[source].center;
  auto findHerd =
      std::find_if(macro.cohorts().begin(), macro.cohorts().end(), [](auto &h) {
        return h.id && h.species == SpeciesId::SedgeStrider && h.size() > 4;
      });
  check(findHerd != macro.cohorts().end(), "missing test herd");
  auto herd = macro.beginHydration(findHerd->id);
  herd->pos = center;
  herd->vel = {};
  check(macro.commitDehydration(*herd, 0), "stage resident herd");
  {
    MicroHydrator micro(macro, grid);
    FaunaSurfaces surfaces{
        [](Axis) { return 100.; }, [](Axis) { return 0.; }, {}, {}};
    Axis eye = center * (radius + 102.);
    micro.update(eye, {0, 0, 1}, {}, 0, surfaces);
    for (int i = 0; i < 25; ++i)
      micro.update(eye, {0, 0, 1}, {}, 1. / 30., surfaces);
    auto fleeing = std::count_if(
        micro.active().begin(), micro.active().end(), [&](auto &a) {
          return a.cohort == herd->id && a.action == AnimalAction::Flee;
        });
    check(fleeing > 0 && grid.fireIntensity(center.render()) > .1f &&
              grid.charScar(center.render()) > .1f,
          "hydrated herd did not stampede");
    auto cue = micro.audioCue(eye, {1, 0, 0}, 0, false, 1.);
    check(cue.gains[FaunaAudioCue::Steps][0] +
                  cue.gains[FaunaAudioCue::Steps][1] >
              .01,
          "moving herd missing from listener snapshot");
    micro.flush();
  }
  grid.advanceTo(dt);
  check(grid.disturbanceData()[target].burnIntensity > 0,
        "downwind neighbor failed ignition");
  auto &moved = macro.cohorts()[herd->id % macro.capacity];
  check(moved.state == BehaviorState::Fleeing &&
            inner(moved.pos - center, moved.pos - center) > .00001,
        "macro herd did not evacuate");
  float wear = grid.disturbanceData()[source].grazingWear;
  grid.applyGrazing(source, .08f);
  check(grid.disturbanceData()[source].grazingWear > wear,
        "grazing left no soil wear");
}

void submergedSong(ClimateFloraGrid &grid, MacroFaunaSim &macro) {
  MicroHydrator micro(macro, grid);
  const auto &pods = macro.cohorts();
  auto pod = std::find_if(pods.begin(), pods.end(), [&](auto &h) {
    return h.id && h.species == SpeciesId::PelagicLeviathan &&
           grid.geographyCells()[macro.cellOf(h.pos)].landFraction == 0;
  });
  check(pod != pods.end(), "missing deep sea pod");
  FaunaSurfaces water{
      [](Axis) { return -600.; }, [](Axis) { return 0.; }, {}, {}};
  Axis eye = pod->pos * (radius - 7.);
  Axis right = skeleton::tangent({1, 0, 0}, pod->pos);
  micro.update(eye, wedge(pod->pos, right), {}, 0, water);
  auto wet = micro.audioCue(eye, right, 0, true, 593.);
  auto dry = micro.audioCue(eye, right, 0, false, 593.);
  check(wet.gains[FaunaAudioCue::Leviathan][0] +
                    wet.gains[FaunaAudioCue::Leviathan][1] >
                .01f &&
            dry.gains[FaunaAudioCue::Leviathan][0] == 0 &&
            dry.gains[FaunaAudioCue::Leviathan][1] == 0 &&
            audioEnergy(wet)[0] > .001,
        "submerged song did not follow hydrated pod");
}
void chorus(ClimateFloraGrid &grid, MacroFaunaSim &macro) {
  MicroHydrator micro(macro, grid);
  double summer = seasonTimestamp("summer"), winter = seasonTimestamp("winter");
  grid.seek(summer);
  Axis site{};
  float best = 0;
  for (auto &cell : grid.geographyCells()) {
    if (cell.center.z < .45 || cell.landFraction < 1)
      continue;
    float gain = micro
                     .audioCue(cell.center * (radius + cell.elevationM + 2),
                               {1, 0, 0}, summer, false, 2)
                     .gains[FaunaAudioCue::Chorus][0];
    if (gain > best) {
      best = gain;
      site = cell.center * (radius + cell.elevationM + 2);
    }
  }
  check(best > .04f, "missing warm biome chorus");
  auto warm = audioEnergy(micro.audioCue(site, {1, 0, 0}, summer, false, 2));
  grid.seek(winter);
  auto frozen = audioEnergy(micro.audioCue(site, {1, 0, 0}, winter, false, 2));
  check(frozen[0] < warm[0] * .6 && warm[0] > .001,
        "winter chorus failed to quiet");
}

void coexistence(ClimateFloraGrid &grid, MacroFaunaSim &macro) {
  grid.seek(0);
  const auto initial = macro.stats().speciesCounts;
  int peak = 0;
  bool lightningScars = false;
  std::cout << "Day zero";
  for (int n : initial)
    std::cout << ' ' << n;
  std::cout << std::endl;
  for (int year = 1; year <= 25; ++year) {
    for (int season = 1; season <= 4; ++season) {
      grid.advanceTo(((year - 1) * 120 + season * 30) * daySeconds);
      for (int c = 0; c < grid.count; ++c) {
        const auto &d = grid.disturbanceData()[c];
        const auto &f = grid.floraData()[c];
        const auto &w = grid.climateData()[c];
        check(d.burnIntensity >= 0 && d.burnIntensity <= 1 && d.charScar >= 0 &&
                  d.charScar <= 1 && d.grazingWear >= 0 && d.grazingWear <= 1 &&
                  std::isfinite(d.successionAge) && f.forageBiomass >= 0 &&
                  f.forageBiomass <= 1 && f.nutrientFlux >= 0 &&
                  f.nutrientFlux <= 1 && std::isfinite(w.tempC) &&
                  w.droughtFire >= 0 && w.droughtFire <= 1,
              "invalid climate, biomass or disturbance");
        lightningScars |= d.charScar > .05f;
      }
      for (auto &cell : macro.cellSummaries())
        check(cell.detritusKg >= 0 && cell.detritusKg <= 4 &&
                  std::isfinite(cell.carcassMass),
              "invalid detritus or carcass pool");
    }
    const auto &stats = macro.stats();
    std::cout << "Year " << year << ", cohorts " << stats.liveCohorts;
    for (int n : stats.speciesCounts)
      std::cout << ' ' << n;
    std::cout << std::endl;
    peak = std::max(peak, stats.liveCohorts);
    check(peak < 8192 && std::isfinite(stats.activeCarcassMass),
          "pool/mass bound");
    for (int k = 0; k < 12; ++k)
      check(stats.speciesCounts[k] > initial[k] / 8 &&
                stats.speciesCounts[k] < 3 * initial[k],
            "coexistence bound");
    for (auto &h : macro.cohorts())
      if (h.id)
        check(std::abs(inner(h.pos, h.pos) - 1.) < 1e-9 &&
                  std::isfinite(dot(h.vel, h.vel)) && h.energy >= 0 &&
                  h.energy <= 1 && h.hydration >= 0 && h.hydration <= 1 &&
                  h.health >= 0 && h.health <= 1 &&
                  std::isfinite(h.reproCharge),
              "nonfinite cohort");
  }
  check(lightningScars, "no natural dry lightning fires in 25 years");
  check(macro.stats().speciesCounts[int(SpeciesId::PelagicLeviathan)] >
            initial[int(SpeciesId::PelagicLeviathan)] / 2,
        "leviathan decline");
}
} // namespace
int main(int argc, char **argv) {
  try {
    if (argc != 2)
      return 2;
    massif::load(argv[1]);
    watershed::Terrain terrain;
    terrain.bake();
    Geography geography(terrain);
    ClimateFloraGrid grid(geography);
    MacroFaunaSim macro(grid);
    burnBudget();
    marineBudget(grid);
    voices();
    habitatAudio();
    fireFront(grid, macro);
    submergedSong(grid, macro);
    chorus(grid, macro);
    coexistence(grid, macro);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
