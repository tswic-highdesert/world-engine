#pragma once
#include "planet_seasons.hpp"
#include <optional>

namespace planet {
enum class SpeciesId {
  SedgeStrider,
  CragCapra,
  DuneShell,
  KelpSkimmer,
  CragArachnid,
  ThornHound,
  TideLancer,
  WildCliffRunner,
  StormRaptor,
  PelagicLeviathan,
  CarrionKite,
  SporeCrawler
};
enum class BehaviorState {
  Foraging,
  Drinking,
  Migrating,
  Stalking,
  Hunting,
  Fleeing,
  Resting,
  Breeding,
  Scavenging
};
enum class Habitat { Land, Marine, Air, Litter };
struct SpeciesTraits {
  const char *name;
  Habitat habitat;
  int colonies, minGroup, maxGroup;
  float tempMin, tempMax, metresPerTick, bodyKg;
};
inline constexpr std::array<SpeciesTraits, 12> faunaRoster{
    {{"Sedge-Strider", Habitat::Land, 540, 20, 120, 7, 26, 5300, 115},
     {"Crag-Capra", Habitat::Land, 240, 8, 42, -3, 18, 3800, 52},
     {"Dune-Shell", Habitat::Land, 180, 6, 32, 10, 39, 3100, 65},
     {"Kelp-Skimmer", Habitat::Marine, 610, 20, 500, 2, 24, 7300, 2.8f},
     {"Crag-Arachnid", Habitat::Land, 125, 2, 9, -3, 29, 1800, 11},
     {"Thorn-Hound", Habitat::Land, 145, 3, 12, 0, 29, 7100, 23},
     {"Tide-Lancer", Habitat::Marine, 150, 3, 16, 1, 28, 9700, 16},
     {"Wild Cliff-Runner", Habitat::Air, 100, 3, 16, -2, 30, 12500, 12},
     {"Storm-Raptor", Habitat::Air, 54, 2, 7, -12, 25, 19500, 28},
     {"Pelagic Leviathan", Habitat::Marine, 92, 2, 9, -1, 19, 12000, 2400},
     {"Carrion-Kite", Habitat::Air, 136, 3, 14, -8, 34, 15000, 4},
     {"Spore-Crawler", Habitat::Litter, 210, 12, 65, -6, 38, 900, 0.18f}}};
inline const SpeciesTraits &traits(SpeciesId s) { return faunaRoster[int(s)]; }
inline bool grazer(SpeciesId s) { return s <= SpeciesId::KelpSkimmer; }
inline bool predator(SpeciesId s) {
  return !grazer(s) && s <= SpeciesId::PelagicLeviathan;
}

struct FaunaCohort {
  uint32_t id = 0;
  SpeciesId species{};
  Axis pos{}, natalSite{};
  V3 vel{}; // tangent metres per second
  int adults = 0, juveniles = 0;
  float energy = .85f, hydration = .90f, health = 1, reproCharge = 0;
  BehaviorState state{};
  uint32_t targetCohortId = 0, seed = 0;
  bool hydrated = false;
  uint64_t hydrationToken = 0;
  int size() const { return adults + juveniles; }
};
struct TrophicCell {
  float herbivoreDensity = 0, predatorDensity = 0, marineDensity = 0,
        scavengerDensity = 0;
  // Population-weighted tangent velocities; divide by the contributing count
  // after smoothing, so one stray cannot reverse a migrating shoal's arrow.
  V3 migrationVec{}, marineFlux{}, kiteFlux{};
  float carcassMass = 0, killPulse = 0, flowWeight = 0;
  float striders = 0, browsers = 0, shoal = 0, hounds = 0, crawlers = 0;
  // Resident spores germinate in wet litter or benthic detritus, including
  // cells currently too sparse to support a mobile Spore-Crawler colony.
  float sporeActivity = .025f, detritusKg = 1.f;
};
struct FaunaStats {
  int liveCohorts = 0, totalPrey = 0, predators = 0, marine = 0, scavengers = 0;
  uint64_t births = 0, predationKills = 0, starvationDeaths = 0, fissions = 0;
  double activeCarcassMass = 0, decomposedKg = 0, scavengedKg = 0;
  std::array<int, 12> speciesCounts{};
};

struct KillSite {
  Axis pos{}; // unit direction, retained even when several kills share a cell
  float kg = 0, originalKg = 0;
  SpeciesId species{};
  double altitude = 0;
};

class MacroFaunaSim {
  using S = SpeciesId;
  static constexpr int cells = ClimateFloraGrid::count;

public:
  static constexpr int capacity = 8192;
  static int cellOf(Axis pos) {
    auto p = cubePoint(pos.render());
    return (p.face * 64 + std::clamp(int((p.v + 1) * 32), 0, 63)) * 64 +
           std::clamp(int((p.u + 1) * 32), 0, 63);
  }

private:
  ClimateFloraGrid &grid;
  const uint32_t worldSeed;
  std::vector<FaunaCohort> pool = std::vector<FaunaCohort>(capacity);
  // Low bits address the slot. Generation bits prevent stale hydration IDs
  // from ever naming a replacement animal after local extinction.
  std::vector<int> freeSlots, head = std::vector<int>(cells, -1),
                              next = std::vector<int>(capacity, -1);
  uint32_t generation = 0;
  uint64_t nextHydrationToken = 0;
  std::vector<TrophicCell> field = std::vector<TrophicCell>(cells);
  struct Neighborhood {
    std::array<int, 8> near, far;
  };
  std::vector<Neighborhood> neighbors = std::vector<Neighborhood>(cells);
  struct Probe {
    int cell;
    float weight;
  };
  std::vector<std::vector<Probe>> scent =
      std::vector<std::vector<Probe>>(cells);
  std::vector<int> destination = std::vector<int>(capacity);
  FaunaStats totals{};
  std::array<int, 12> founderCounts{};
  std::array<float, 12> recruitment{};
  uint64_t revision_ = 0, epoch_ = 0;
  std::vector<KillSite> remains;
  // Per-cell share of deposited remains left after the current macro tick.
  std::vector<float> retained = std::vector<float>(cells, 1.f);
  void consumeMass(int c, float kg) {
    auto &mass = field[c].carcassMass;
    if (!remains.empty() && mass > 0)
      retained[c] *= std::max(0.f, 1.f - kg / mass);
    mass -= kg;
  }
  std::array<float, 129> daylight{};
  static float sat(float n) { return std::clamp(n, 0.f, 1.f); }
  static float response(float b, float half) { return b / (half + b); }
  static float draw(uint32_t &seed) {
    seed = seed * 1664525u + 1013904223u;
    return float(seed >> 8) * (1.f / 16777216.f);
  }
  const ClimateCell &geo(int c) const { return grid.geographyCells()[c]; }
  static bool accepts(S s, const ClimateCell &g) {
    switch (traits(s).habitat) {
    case Habitat::Marine:
      return g.elevationM < 0 && g.landFraction < .5f;
    case Habitat::Land:
    case Habitat::Litter:
      return g.elevationM >= 0 && g.landFraction >= .5f;
    default:
      return true;
    }
  }
  // Precompute both geodesic horizons and the exact 60 km scent disk. The
  // breadth-first flood also crosses cube corners without latitude special
  // cases.
  void topology() {
    for (int c = 0; c < cells; ++c) {
      int f = c / 4096, x = c % 64, y = c / 64 % 64, k = 0;
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
          if (!dx && !dy)
            continue;
          auto probe = [&](int span) {
            return cellOf(cubeAxis(f, (x + .5 + span * dx) / 32 - 1,
                                   (y + .5 + span * dy) / 32 - 1));
          };
          neighbors[c].near[k] = probe(1);
          neighbors[c].far[k++] = probe(3);
        }
    }
    std::vector<int> visited(cells, -1);
    // Include the half-cell offset between a kite and its bucket center.
    double cutoff = std::cos(75000. / radius);
    for (int c = 0; c < cells; ++c) {
      auto &disk = scent[c];
      disk.push_back({c, 1});
      visited[c] = c;
      for (size_t i = 0; i < disk.size(); ++i)
        for (int n : neighbors[disk[i].cell].near) {
          if (visited[n] == c)
            continue;
          visited[n] = c;
          double cosine = inner(geo(c).center, geo(n).center);
          if (cosine >= cutoff) {
            const double kernel = radius / 16000.;
            disk.push_back(
                {n, float(std::exp((cosine - 1.) * kernel * kernel))});
          }
        }
    }
  }
  int allocate(FaunaCohort h) {
    if (freeSlots.empty())
      return -1;
    int i = freeSlots.back();
    freeSlots.pop_back();
    h.id = (++generation * capacity) | uint32_t(i);
    if (!h.id)
      h.id = (++generation * capacity);
    pool[i] = h;
    return i;
  }
  FaunaCohort *lookup(uint32_t id) {
    auto &h = pool[id % capacity];
    return id && h.id == id ? &h : nullptr;
  }
  float preyDensity(S s, int c) const {
    const auto &a = field[c];
    switch (s) {
    case S::ThornHound:
      return a.striders;
    case S::PelagicLeviathan:
    case S::TideLancer:
      return a.shoal;
    case S::StormRaptor:
      return a.striders + 2 * a.hounds + a.browsers;
    case S::WildCliffRunner:
      return a.browsers + a.shoal * .3f + a.striders * .3f;
    default:
      return a.browsers + a.striders * .4f;
    }
  }
  static bool edible(S hunter, S prey) {
    switch (hunter) {
    case S::ThornHound:
      return prey == S::SedgeStrider;
    case S::PelagicLeviathan:
    case S::TideLancer:
      return prey == S::KelpSkimmer;
    case S::StormRaptor:
      return prey == S::ThornHound || prey == S::SedgeStrider ||
             prey == S::CragCapra;
    case S::WildCliffRunner:
      return prey == S::KelpSkimmer || prey == S::CragCapra ||
             prey == S::SedgeStrider;
    default:
      return prey == S::CragCapra || prey == S::DuneShell ||
             prey == S::SedgeStrider;
    }
  }
  float terrainAffinity(S s, int c) const {
    const auto &g = geo(c);
    switch (s) {
    case S::CragCapra:
      return .40f * g.foldBelt + .50f * sat(g.elevationM / 2100);
    case S::DuneShell:
      return 1.6f * g.baseDry;
    case S::KelpSkimmer:
    case S::TideLancer:
      return .43f * g.coastalScore + .78f * g.nursery;
    case S::CragArachnid:
    case S::WildCliffRunner:
      return .48f * g.foldBelt + .22f * g.baseWet;
    case S::PelagicLeviathan:
      return .25f * sat(-g.elevationM / 800) + .42f * g.upwelling;
    case S::SedgeStrider:
      return .45f * g.baseWet - .38f * sat(g.elevationM / 1600);
    default:
      return 0;
    }
  }
  static float habitatTemperature(S s, float surfaceTemp) {
    return s == S::PelagicLeviathan ? 6.f + .42f * surfaceTemp : surfaceTemp;
  }
  static float comfort(S s, float temp) {
    auto &t = traits(s);
    return 1.f - std::abs(temp - .5f * (t.tempMin + t.tempMax)) /
                     (t.tempMax - t.tempMin);
  }
  void seedWorld() {
    ++epoch_;
    remains.clear();
    totals = {};
    generation = 0;
    freeSlots.clear();
    std::fill(pool.begin(), pool.end(), FaunaCohort{});
    std::fill(field.begin(), field.end(), TrophicCell{});
    for (int i = capacity - 1; i >= 0; --i)
      freeSlots.push_back(i);
    uint32_t rng = worldSeed ^ 0xb728415du;
    for (unsigned k = 0; k < faunaRoster.size(); ++k) {
      auto s = S(k);
      const auto &t = traits(s);
      for (int j = 0; j < t.colonies; ++j) {
        int best = -1;
        float bestScore = -1e9f;
        // A seeded water world or ice cap may hold no habitat for a species.
        for (int n = 0; n < 10 || (best < 0 && n < 65536); ++n) {
          int c = int(draw(rng) * cells);
          if (!accepts(s, geo(c)))
            continue;
          float score =
              terrainAffinity(s, c) + .55f * grid.floraData()[c].forageBiomass +
              .35f * comfort(s, grid.climateData()[c].tempC) + 1.4f * draw(rng);
          if (score > bestScore) {
            best = c;
            bestScore = score;
          }
        }
        if (best < 0)
          break;
        FaunaCohort h;
        h.species = s;
        h.natalSite = h.pos = geo(best).center;
        h.adults =
            t.minGroup + int(draw(rng) * (.78f * t.maxGroup - t.minGroup + 1));
        h.juveniles = int(h.adults * .14f);
        h.reproCharge = draw(rng);
        h.seed = rng;
        allocate(h);
      }
    }
    summarize();
    founderCounts = totals.speciesCounts;
  }
  void summarize() {
    std::fill(head.begin(), head.end(), -1);
    totals.liveCohorts = totals.totalPrey = totals.predators = totals.marine =
        totals.scavengers = 0;
    totals.speciesCounts = {};
    totals.activeCarcassMass = 0;
    for (auto &a : field) {
      totals.activeCarcassMass += a.carcassMass;
      float mass = a.carcassMass, pulse = a.killPulse, spores = a.sporeActivity;
      float litter = a.detritusKg;
      a = {};
      a.detritusKg = litter;
      a.carcassMass = mass;
      a.killPulse = pulse;
      a.sporeActivity = spores;
    }
    for (int i = 0; i < capacity; ++i) {
      const auto &h = pool[i];
      if (!h.id)
        continue;
      auto s = h.species;
      int n = h.size(), c = cellOf(h.pos);
      auto &a = field[c];
      next[i] = head[c];
      head[c] = i;
      ++totals.liveCohorts;
      totals.speciesCounts[int(s)] += n;
      if (grazer(s))
        totals.totalPrey += n;
      if (predator(s))
        totals.predators += n;
      if (traits(s).habitat == Habitat::Marine) {
        a.marineDensity += n;
        totals.marine += n;
      } else if (grazer(s))
        a.herbivoreDensity += n;
      else if (predator(s))
        a.predatorDensity += n;
      if (s == S::CarrionKite || s == S::SporeCrawler) {
        totals.scavengers += n;
        a.scavengerDensity += n;
      }
      if (s == S::SedgeStrider)
        a.striders += n;
      if (s == S::CragCapra || s == S::DuneShell)
        a.browsers += n;
      if (s == S::KelpSkimmer)
        a.shoal += n;
      if (s == S::ThornHound)
        a.hounds += n;
      if (s == S::SporeCrawler)
        a.crawlers += n;
      if (s == S::CarrionKite)
        a.kiteFlux = a.kiteFlux + h.vel * float(n);
      if (traits(s).habitat == Habitat::Marine)
        a.marineFlux = a.marineFlux + h.vel * float(n);
      else if (s != S::SporeCrawler) {
        a.migrationVec = a.migrationVec + h.vel * float(n);
        a.flowWeight += n;
      }
    }
    ++revision_;
  }
  float utility(const FaunaCohort &h, int c, float storm) const {
    auto s = h.species;
    const auto &a = field[c];
    auto w = grid.climateData()[c];
    const auto &g = geo(c);
    float food = grid.floraData()[c].forageBiomass;
    float thermal = comfort(s, habitatTemperature(s, w.tempC)), risk = 0, crowd = 0;
    float hunters = a.predatorDensity;
    if (traits(s).habitat == Habitat::Marine)
      hunters += a.marineDensity - a.shoal;
    if (grazer(s)) {
      risk = response(hunters, 18);
      crowd = response(s == S::KelpSkimmer ? a.shoal : a.herbivoreDensity, 140);
    } else if (predator(s)) {
      food = 1.5f * response(preyDensity(s, c), 35);
      crowd = response(hunters, 20);
      if (s == S::PelagicLeviathan)
        food = .55f * food + grid.floraData()[c].forageBiomass;
    } else
      food = response(a.carcassMass, 16);
    if (s == S::SporeCrawler)
      food += .7f * response(a.detritusKg, 1.5f);
    float score = 1.45f * food + 1.9f * thermal + terrainAffinity(s, c) +
                  (.28f + 1.4f * (1.f - h.hydration)) * w.soilMoisture -
                  .48f * w.snowpackM - .25f * risk - .38f * crowd;
    if (s == S::SedgeStrider) {
      // Longer daylight increases a grazing herd's feeding time. A herd
      // retains its home range as it works the moving green-up front.
      float band = float((g.center.z + 1) * 64);
      int j = std::min(127, int(band));
      float hours = geology::mix(daylight[j], daylight[j + 1], band - j);
      score += 11.f * hours + 4.5f * float(inner(g.center, h.natalSite));
      // Broad thermal tolerance on open pastures. Extra foraging time during
      // long days is valuable even when both meadows are comfortably warm.
      score -= 1.6f * std::min(thermal, 1.f);
    }
    if (s == S::PelagicLeviathan) {
      // Pods follow the seasonal plankton front along their home shelf.
      // A longer photoperiod is most valuable where food is already present.
      int band = std::clamp(int((g.center.z + 1) * 64), 0, 128);
      float bloom = grid.floraData()[c].forageBiomass + .45f * g.upwelling;
      score += 8.f * (daylight[band] - .5f) * (.55f + bloom) +
               2.f * float(inner(g.center, h.natalSite));
    }
    if (s == S::CragCapra) {
      float melt =
          geology::ease(-2.f, 11.f, w.tempC) * (1.f - sat(w.snowpackM * 3));
      int band = std::clamp(int((g.center.z + 1) * 64), 0, 128);
      float growingDay = daylight[band] - .5f;
      score +=
          (2.5f * melt - 1.2f + 8.f * growingDay) * sat(g.elevationM / 1500) +
          1.1f * float(inner(g.center, h.natalSite));
    }
    if (s == S::StormRaptor)
      score += .75f * storm * (1.f - storm) + .18f * g.foldBelt;
    if (s == S::WildCliffRunner)
      score += .28f * sat(w.tempC / 25) * g.foldBelt;
    return score - 24.f * grid.disturbanceData()[c].burnIntensity +
           (h.reproCharge > .8f ? .25f : .055f) *
               float(inner(g.center, h.natalSite));
  }
  // Choose a destination on the sphere. Long probes describe the horizon;
  // constrained walkers and swimmers advance through the first legal cell.
  Axis steer(FaunaCohort &h, int c,
             const seasons_model::Forcing &weather) const {
    auto s = h.species;
    auto storm = [&](int n) {
      if (s != S::StormRaptor)
        return 0.f;
      return localRain(geo(n).center.render() * radius, weather.storms);
    };
    int best = c;
    float high = accepts(s, geo(c)) ? utility(h, c, storm(c)) - .06f : -1.e9f;
    if (s == S::CarrionKite) {
      float strongest = .002f;
      for (auto probe : scent[c]) {
        int n = probe.cell;
        double dist2 = 2 * (1 - inner(geo(n).center, h.pos));
        if (dist2 > 2 * (1 - std::cos(60000. / radius)))
          continue;
        float strength =
            response(field[n].carcassMass, 45) / (1.f + float(dist2) * 400);
        if (strength > strongest) {
          strongest = strength;
          best = n;
        }
      }
      if (strongest > .002f)
        return geo(best).center;
    }
    for (int k = 0; k < 8; ++k) {
      int n = neighbors[c].near[k], far = neighbors[c].far[k];
      if (!accepts(s, geo(n)))
        continue;
      float score = utility(h, n, storm(n));
      if (accepts(s, geo(far)))
        score += .58f * (utility(h, far, storm(far)) - score);
      score += .12f * (draw(h.seed) - .5f);
      if (score > high) {
        high = score;
        best = n;
      }
    }
    return geo(best).center;
  }
  bool hunt(FaunaCohort &h, int c) {
    int prey = -1;
    float best = 0, available = 0;
    auto scan = [&](int n) {
      for (int j = head[n]; j != -1; j = next[j]) {
        const auto &p = pool[j];
        if (!p.id || p.hydrated || p.size() == 0 ||
            !edible(h.species, p.species))
          continue;
        float vulnerable = 1.f - p.energy + float(p.juveniles) / p.size();
        float weight = (.4f + vulnerable) * p.size() * (c == n ? 1.f : .6f);
        available += weight;
        if (weight > best) {
          prey = j;
          best = weight;
        }
      }
    };
    scan(c);
    for (int n : neighbors[c].near)
      scan(n);
    if (prey < 0)
      return false;
    auto &p = pool[prey];
    h.targetCohortId = p.id;
    h.state = BehaviorState::Stalking;
    float pack = response(h.adults, 3), hungry = 1.f - h.energy;
    float chance = (.055f + .5f * hungry) * response(available, 12) *
                   (.55f + pack) * (.65f + .35f * h.energy);
    if (p.species == S::KelpSkimmer) {
      float shelter = geo(cellOf(p.pos)).nursery;
      chance *= 1.f - .5f * shelter * float(p.juveniles) / p.size();
      if (h.species == S::TideLancer)
        chance *= 1.f + .35f * shelter;
    }
    if (h.species == S::CragArachnid)
      chance *= .8f + .2f * std::max(geo(c).foldBelt,
                                     grid.floraData()[c].canopyVitality);
    if (draw(h.seed) >= chance)
      return false;
    int caught = 1;
    if (h.species == S::PelagicLeviathan)
      caught = std::min(p.size(), 1 + int(3 * hungry * h.adults));
    int calves = std::min(caught, p.juveniles);
    p.juveniles -= calves;
    p.adults -= caught - calves;
    int site = cellOf(p.pos);
    float kg = traits(p.species).bodyKg * (caught - .55f * calves);
    float meal = std::min(.65f * kg, (1.f - h.energy) * h.size() * .8f *
                                         std::sqrt(traits(h.species).bodyKg));
    h.energy = sat(h.energy + meal / (h.size() * .8f *
                                      std::sqrt(traits(h.species).bodyKg)));
    field[site].carcassMass += kg - meal;
    field[site].killPulse += 1;
    totals.predationKills += caught;
    p.state = BehaviorState::Fleeing;
    h.state = BehaviorState::Hunting;
    return true;
  }
  void demographics(FaunaCohort &h, int c, float stress) {
    const auto &t = traits(h.species);
    h.health = sat(h.health + .006f - .001f * stress -
                   (h.energy < .05f ? .014f : 0.f));
    float senescence = h.species == S::PelagicLeviathan ? .00016f : .00038f;
    float mortality = senescence + (h.energy <= 0 ? .006f : 0.f) +
                      (h.hydration <= 0 ? .008f : 0.f) +
                      .005f * (1.f - h.health);
    auto events = [&](float expected) { return int(expected + draw(h.seed)); };
    int deadYoung =
        std::min(h.juveniles, events(h.juveniles * mortality * 1.3f));
    int deadAdults = std::min(h.adults, events(h.adults * mortality));
    field[c].carcassMass += (deadAdults + .45f * deadYoung) * t.bodyKg;
    if (h.energy <= 0)
      totals.starvationDeaths += deadAdults + deadYoung;
    h.adults -= deadAdults;
    h.juveniles -= deadYoung;
    int mature = std::min(h.juveniles, events(h.juveniles * .013f));
    h.adults += mature;
    h.juveniles -= mature;
    if (h.energy > .72f && h.hydration > .55f && stress == 0 && h.adults > 0) {
      float localSeason = grid.floraData()[c].phenology;
      float breeding = (localSeason > .23f && localSeason < .70f) ? 1.f : .15f;
      float room = sat(1.15f - float(h.size()) / t.maxGroup);
      float fecundity = h.species == S::CragCapra
                            ? .030f
                            : (grazer(h.species) ? .017f : .010f);
      if (h.species == S::PelagicLeviathan) {
        // Long-lived pods calve in productive water, including equatorial seas
        // where terrestrial phenology has no sharply defined breeding season.
        breeding =
            .35f + .65f * response(grid.floraData()[c].forageBiomass, .23f);
        fecundity = .018f;
      }
      h.reproCharge += recruitment[int(h.species)] * fecundity * breeding *
                       room * (h.species == S::DuneShell ? .65f : 1.f);
      if (h.reproCharge >= 1) {
        int litter = std::max(1, events(.22f * h.adults));
        h.juveniles += litter;
        totals.births += litter;
        h.reproCharge -= 1;
        h.state = BehaviorState::Breeding;
      }
    }
  }
  void advance(const seasons_model::Forcing &weather) {
    float decl =
        std::asin(std::sin(obliquity) * std::sin(weather.phase * weatherTau));
    for (int j = 0; j <= 128; ++j) {
      float z = j / 64.f - 1;
      daylight[j] = float(
          std::acos(std::clamp(-z * std::tan(decl) /
                                   std::sqrt(std::max(.000001f, 1 - z * z)),
                               -1.f, 1.f)) /
          pi);
    }
    for (size_t k = 0; k < recruitment.size(); ++k) {
      float density =
          float(totals.speciesCounts[k]) / std::max(1, founderCounts[k]);
      recruitment[k] = std::clamp(2.f - density, 0.f, 1.9f);
    }
    // Digestion and hunts use a stable occupancy snapshot. Commit all movement
    // afterwards, so a cohort cannot hunt twice by crossing a cell boundary.
    for (int i = 0; i < capacity; ++i) {
      auto &h = pool[i];
      if (!h.id || h.hydrated || !h.size())
        continue;
      int c = cellOf(h.pos);
      auto s = h.species;
      auto w = grid.climateData()[c];
      const auto &t = traits(s);
      auto &a = field[c];
      float bodyTemp = habitatTemperature(s, w.tempC);
      float stress =
          std::max({0.f, t.tempMin - bodyTemp, bodyTemp - t.tempMax});
      bool torpor = s == S::CragArachnid && w.tempC < 0;
      h.targetCohortId = 0;
      h.state = torpor ? BehaviorState::Resting : BehaviorState::Foraging;
      float storm = localRain(h.pos.render() * radius, weather.storms);
      float burn = .0012f + .00030f * std::sqrt(dot(h.vel, h.vel)) +
                   .00025f * stress + .0008f * (w.snowpackM + storm);
      h.energy = sat(h.energy - burn * (torpor ? .12f : 1.f));
      float water = w.soilMoisture + geo(c).coastalScore * .12f;
      h.hydration =
          sat(h.hydration +
              .045f * (sat(2.3f * water + (s == S::DuneShell ? .28f : .06f)) -
                       h.hydration) -
              .001f);
      if (s != S::DuneShell && traits(s).habitat != Habitat::Marine)
        h.hydration = sat(h.hydration - .018f * seasons_model::droughtStress(w));
      if (h.hydration < .3f && !torpor)
        h.state = BehaviorState::Drinking;
      if (grazer(s)) {
        float demand = h.size() * (s == S::KelpSkimmer ? .000065f : .00034f);
        float intake = grid.applyGrazing(
            c, demand * response(grid.floraData()[c].forageBiomass, .18f));
        h.energy = sat(h.energy + .007f * intake / demand);
      } else if (predator(s)) {
        if (s == S::PelagicLeviathan) {
          // Filter feeding supplements shoal hunts along seasonal bloom fronts.
          float demand = .00012f * h.size();
          float intake = grid.applyGrazing(
              c, demand * response(grid.floraData()[c].forageBiomass, .25f));
          h.energy = sat(h.energy + .0048f * intake / demand);
        }
        if (!torpor && h.energy < .97f)
          hunt(h, c);
      } else {
        float meal = std::min(
            a.carcassMass, h.size() * (s == S::SporeCrawler ? .002f : .035f));
        consumeMass(c, meal);
        if (s == S::SporeCrawler) {
          grid.addNutrientPulse(c, meal * .001f);
          totals.decomposedKg += meal;
          // The litter guild also feeds on dead plant material.
          float litter =
              std::min(a.detritusKg, h.size() * .011f * w.soilMoisture);
          a.detritusKg -= litter;
          h.energy = sat(h.energy + (.45f * litter + .2f * meal) / h.size());
          grid.addNutrientPulse(c, litter * .0008f);
        } else {
          totals.scavengedKg += meal;
          h.energy = sat(h.energy + meal / h.size());
        }
        if (meal > 0)
          h.state = BehaviorState::Scavenging;
      }
      demographics(h, c, stress);
      if (grid.disturbanceData()[c].burnIntensity > .1f)
        h.state = BehaviorState::Fleeing;
      destination[i] = torpor ? c : cellOf(steer(h, c, weather));
    }
    for (int i = 0; i < capacity; ++i) {
      auto &h = pool[i];
      if (!h.id || h.hydrated)
        continue;
      if (h.size() < 1) {
        h.id = 0;
        freeSlots.push_back(i);
        continue;
      }
      int c = cellOf(h.pos);
      auto &t = traits(h.species);
      Axis delta = geo(destination[i]).center - h.pos;
      double dist = std::sqrt(inner(delta, delta));
      double stride = t.metresPerTick / radius;
      if (h.state == BehaviorState::Fleeing)
        stride *= 1.8;
      if (h.species == S::CragArachnid && h.state == BehaviorState::Resting)
        stride = 0;
      Axis end = normalized(
          h.pos + delta * std::min(1., stride / std::max(1e-12, dist)));
      if (!accepts(h.species, geo(cellOf(end)))) {
        // A school released in a narrow reef may need several strides
        // through its wet pocket before reaching the neighboring ocean cell.
        if (accepts(h.species, geo(c)) || !habitatAt(h.species, end))
          end = h.pos;
      }
      Axis move = end - h.pos;
      h.vel = ((move - end * inner(move, end)) *
               (radius / ClimateFloraGrid::stepSeconds))
                  .render();
      h.pos = end;
      if (h.state == BehaviorState::Foraging && dot(h.vel, h.vel) > .05f)
        h.state = BehaviorState::Migrating;
      if (h.size() > t.maxGroup && !freeSlots.empty()) {
        FaunaCohort young = h;
        int site = neighbors[c].near[int(draw(h.seed) * 8)];
        if (!accepts(h.species, geo(site)))
          continue;
        young.adults = h.adults / 2;
        young.juveniles = h.juveniles / 2;
        h.adults -= young.adults;
        h.juveniles -= young.juveniles;
        young.pos = geo(site).center;
        young.natalSite = h.pos;
        young.seed = h.seed ^ 0xa54ff53au;
        int slot = allocate(young);
        destination[slot] = site;
        ++totals.fissions;
      }
    }
    for (int c = 0; c < cells; ++c) {
      auto &a = field[c];
      auto w = grid.climateData()[c];
      a.killPulse *= .94f;
      const auto &flora = grid.floraData()[c];
      a.detritusKg =
          std::min(4.f, .988f * a.detritusKg + .10f * flora.canopyVitality +
                            .14f * flora.forageBiomass);
      float activity = .025f +
                       .30f * response(a.carcassMass, 40) * w.soilMoisture +
                       .25f * response(a.crawlers, 20);
      a.sporeActivity += .06f * (activity - a.sporeActivity);
      if (a.carcassMass > 0) {
        // First-order mineralization, slowed by cold storage in snow or water.
        float rate = (.018f + .23f * a.sporeActivity) *
                     (.25f + .75f * sat((w.tempC + 6) / 25));
        float digested = a.carcassMass * (-std::expm1(-rate));
        consumeMass(c, digested);
        totals.decomposedKg += digested;
        grid.addNutrientPulse(c, digested * .001f);
      }
    }
    if (!remains.empty()) {
      for (auto &r : remains)
        r.kg *= retained[cellOf(r.pos)];
      remains.erase(std::remove_if(remains.begin(), remains.end(),
                                   [](const KillSite &r) { return r.kg < .001f; }),
                    remains.end());
      std::fill(retained.begin(), retained.end(), 1.f);
    }
    summarize();
  }

public:
  explicit MacroFaunaSim(ClimateFloraGrid &climate, uint32_t seed = 0)
      : grid(climate), worldSeed(seed) {
    topology();
    grid.coupleFauna([this] { seedWorld(); },
                     [this](const auto &weather) { advance(weather); });
  }
  MacroFaunaSim(const MacroFaunaSim &) = delete;
  ~MacroFaunaSim() { grid.coupleFauna({}, {}); }
  const auto &cohorts() const { return pool; }
  const auto &cellSummaries() const { return field; }
  const FaunaStats &stats() const { return totals; }
  uint64_t revision() const { return revision_; }
  uint64_t worldEpoch() const { return epoch_; }
  const auto &killSites() const { return remains; }
  bool habitatAt(S s, Axis n) const {
    const auto &g = geo(cellOf(n));
    // A local school can enter a reef in the submerged part of a mixed cell.
    if (traits(s).habitat == Habitat::Marine && !accepts(s, g) &&
        g.landFraction > 0 && g.landFraction < 1)
      return grid.bedAt(n) < 0;
    return accepts(s, g);
  }
  static bool canHunt(S hunter, S prey) { return edible(hunter, prey); }
  // Move ownership of existing remains into the local bubble.
  std::vector<KillSite> takeRemains(Axis eye, double reach) {
    std::vector<KillSite> taken;
    auto end = std::remove_if(remains.begin(), remains.end(), [&](const KillSite &site) {
      Axis delta = site.pos * (radius + site.altitude) - eye;
      if (inner(delta, delta) > reach * reach) return false;
      auto &mass = field[cellOf(site.pos)].carcassMass;
      mass = std::max(0.f, mass - site.kg);
      totals.activeCarcassMass -= site.kg;
      taken.push_back(site);
      return true;
    });
    remains.erase(end, remains.end());
    if (!taken.empty()) ++revision_;
    return taken;
  }
  void depositCarcassAt(const KillSite &site) {
    if (!(site.kg>0 && std::isfinite(site.kg) && std::isfinite(site.altitude) &&
          std::abs(inner(site.pos,site.pos)-1.)<1e-6)) return;
    remains.push_back(site);
    field[cellOf(site.pos)].carcassMass += site.kg;
    totals.activeCarcassMass += site.kg;
    ++revision_;
  }
  void depositCarcassAt(Axis pos,float kg) {
    depositCarcassAt({pos,kg,kg,SpeciesId::SedgeStrider,0.});
  }
  void localKill(Axis pos) {
    ++totals.predationKills;
    field[cellOf(pos)].killPulse += 1.f;
    ++revision_;
  }
  using Texel = std::array<float, 4>;
  // Reconstruct densities with a 16 km geodesic kernel. Accumulate velocity
  // in world space before changing basis at the receiving texel.
  void textureData(std::vector<Texel> &density, std::vector<Texel> &flow,
                   std::vector<Texel> &scavenging,
                   std::vector<Texel> *marine = nullptr) const {
    density.resize(cells);
    flow.resize(cells);
    scavenging.resize(cells);
    if (marine)
      marine->resize(cells);
    for (int c = 0; c < cells; ++c) {
      Axis n = geo(c).center;
      Texel d{};
      V3 motion{}, marineMotion{}, kiteFlux{};
      float enrichment = 0;
      float total = 0, weight = 0, kills = 0;
      for (auto probe : scent[c]) {
        auto &a = field[probe.cell];
        float k = probe.weight;
        total += k;
        d[0] += k * a.herbivoreDensity;
        d[1] += k * a.predatorDensity;
        d[2] += k * a.marineDensity;
        float kites = a.scavengerDensity - a.crawlers;
        d[3] += k * a.carcassMass * (1.f + response(kites, 8));
        marineMotion = marineMotion + a.marineFlux * k;
        motion = motion + a.migrationVec * k;
        kiteFlux = kiteFlux + a.kiteFlux * k;
        enrichment += k * (grid.floraData()[probe.cell].nutrientFlux -
                           geo(probe.cell).baseNutrients);
        weight += k * a.flowWeight;
        kills += k * a.killPulse;
      }
      marineMotion = marineMotion * (1.f / std::max(.001f, d[2]));
      if (marine)
        (*marine)[c] = {marineMotion.x, marineMotion.y, marineMotion.z, 0};
      for (auto &channel : d)
        channel /= total;
      motion = motion * (1.f / std::max(.001f, weight));
      int face = c / 4096;
      Axis u = face == 0   ? Axis{0, 0, -1}
               : face == 1 ? Axis{0, 0, 1}
               : face == 5 ? Axis{-1, 0, 0}
                           : Axis{1, 0, 0};
      Axis east = normalized(u - n * inner(u, n)), north = wedge(n, east);
      float e = dot(east.render(), motion), v = dot(north.render(), motion);
      float speed = std::hypot(e, v);
      kiteFlux = kiteFlux * (1.f / total);
      scavenging[c] = {enrichment / total, kiteFlux.x, kiteFlux.y, kiteFlux.z};
      density[c] = d;
      flow[c] = {e, v, speed, kills / total};
    }
  }
  std::vector<uint32_t> queryCohortsWithin(Axis center,
                                           double radiusMeters) const {
    std::vector<uint32_t> ids;
    double norm = inner(center, center);
    if (!std::isfinite(radiusMeters) || radiusMeters < 0 ||
        !(norm > 0 && std::isfinite(norm)))
      return ids;
    center = normalized(center);
    // Chord distance stays well conditioned for metre-scale hydration bubbles.
    double chord = 2 * std::sin(.5 * std::min(pi, radiusMeters / radius));
    auto scan = [&](int c) {
      for (int i = head[c]; i != -1; i = next[i]) {
        Axis d = pool[i].pos - center;
        if (inner(d, d) <= chord * chord + 1e-20)
          ids.push_back(pool[i].id);
      }
    };
    if (radiusMeters <= 30000) {
      for (auto probe : scent[cellOf(center)])
        scan(probe.cell);
    } else
      for (int c = 0; c < cells; ++c)
        scan(c);
    return ids;
  }
  std::optional<FaunaCohort> beginHydration(uint32_t id) {
    auto *h = lookup(id);
    if (!h || h->hydrated)
      return {};
    h->hydrated = true;
    h->hydrationToken = ++nextHydrationToken;
    return *h;
  }
  void updateHydratedPosition(const FaunaCohort &live) {
    auto *h=lookup(live.id);
    if (!h || !h->hydrated || h->hydrationToken!=live.hydrationToken) return;
    int cell=cellOf(h->pos);
    if(!habitatAt(h->species,live.pos)) return;
    h->pos=live.pos;
    h->vel=live.vel;
    if(cell!=cellOf(h->pos)) summarize();
  }
  // Return the claimed snapshot. A retried return cannot deposit a carcass
  // twice, even if the same herd has since entered another hydration bubble.
  bool commitDehydration(const FaunaCohort &survivors, float carcassKg) {
    auto *h = lookup(survivors.id);
    auto fraction = [](float x) { return x >= 0 && x <= 1; };
    if (!h || !h->hydrated || h->hydrationToken != survivors.hydrationToken ||
        survivors.adults < 0 || survivors.juveniles < 0 ||
        survivors.adults > INT32_MAX - survivors.juveniles ||
        !fraction(survivors.energy) || !fraction(survivors.health) ||
        !fraction(survivors.hydration) ||
        !std::isfinite(dot(survivors.vel, survivors.vel)) ||
        !(carcassKg >= 0 && std::isfinite(carcassKg)) ||
        !(std::abs(inner(survivors.pos, survivors.pos) - 1.) < 1e-6) ||
        !habitatAt(h->species, survivors.pos))
      return false;
    h->adults = survivors.adults;
    h->juveniles = survivors.juveniles;
    h->energy = survivors.energy;
    h->health = survivors.health;
    h->hydration = survivors.hydration;
    h->pos = survivors.pos;
    h->vel = survivors.vel;
    h->state = survivors.state;
    h->hydrated = false;
    h->hydrationToken = 0;
    field[cellOf(h->pos)].carcassMass += carcassKg;
    if (!h->size()) {
      freeSlots.push_back(int(h->id % capacity));
      h->id = 0;
    }
    summarize();
    return true;
  }
};
} // namespace planet
