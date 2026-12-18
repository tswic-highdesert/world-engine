#include "orbital_mining_sim.hpp"
#include "planet_geography.hpp"
#include "planet_voxel_surface_nets.hpp"
#include <iostream>
#include <stdexcept>

namespace {
void require(bool pass, const char *message) {
  if (!pass)
    throw std::runtime_error(message);
}

void liveExcavation(const planet::Geography &field) {
  using namespace planet;
  PlanetVoxels ground([&](Axis d) { return field.elevation(d); });
  const Axis site = VoxelStudy::direction(-1237.3, -3154.8);
  const double base = ground.base(site);
  const Axis at = ground.point(site, base), east = mining::Simulation::tangentEast(site);
  // Aim obliquely from the scout's orbital flight envelope. A fallback below
  // the observer is several kilometres away from the intended strike.
  Axis eye = at + site * 95000. + east * 17000.;
  Axis hit = mining::lookTarget(ground, eye, normalized(at - eye).render(), east.render());
  require(inner(hit - at, hit - at) < .02 && ground.chunks().empty(),
          "orbital sightline missed untouched live terrain");
  mining::StrikeControl strike(ground);
  strike.trigger(hit, east, 2);
  strike.advance(1.05, true, site);
  strike.advance(.05, false, {}); // release exactly as the lock completes
  auto floorHeight = [&] { return ground.sampleColumn(site, base + 2.).floor; };
  auto meshFloor = [&] {
    double h = floorHeight();
    auto key = ground.key(ground.point(site, h));
    auto mesh = VoxelMesh::build(ground, key);
    for (auto i : mesh.indices) {
      Axis p = ground.origin(key) + axis(mesh.vertices.at(i).p);
      if (inner(p - ground.point(site, h), p - ground.point(site, h)) < 2.)
        return true;
    }
    return false;
  };
  double first = floorHeight();
  require(first < base - 5. && meshFloor(), "first cut missing from collision or chunk mesh");
  auto key = ground.key(ground.point(site, first));
  auto revision = ground.revision(key);
  strike.advance(1.6, false, {});
  require(ground.revision(key) > revision && ground.chunks().at(key).nodes.empty(),
          "deeper bore reused the first cut's cached lattice");
  require(strike.sim.volume > 0. && floorHeight() < first - 8. && meshFloor(),
          "deeper bore missing from remeshed surface");
  require(ground.disturbedSurface(site) &&
              !ground.disturbedSurface(normalized(at + east * 80.)),
          "uprooting must stay inside the excavation");
  std::cout << "Live core bore removed " << strike.sim.volume << " m3, lowered floor by "
            << base - floorHeight() << " m, dirtied " << ground.chunks().size() << " chunks\n";
}

void onDemand(const planet::Geography &field) {
  using namespace planet;
  using Phase = mining::StrikeControl::Phase;
  PlanetVoxels ground([&](Axis d) { return field.elevation(d); });
  mining::StrikeControl strike(ground);
  for (Axis d : {normalized(axis(desertRegion())), Axis{0, 0, 1}, normalized({1e-7, 0., -1.})}) {
    Axis east = mining::Simulation::tangentEast(d), at = ground.point(d, ground.base(d));
    Axis eye = at + d * 8000., hit = mining::lookTarget(ground, eye, (d * -1.).render(), east.render());
    require(std::abs(ground.sample(hit).sdf) < .02f && inner(hit - at, hit - at) < .05,
            "long-range terrain aim missed");
    Axis sky = mining::lookTarget(ground, eye, d.render(), east.render());
    Axis ahead = wedge(d, east);
    require(std::abs(inner(normalized(sky) * radius, ahead) - 65.) < .02 &&
            std::abs(ground.sample(sky).sdf) < .02f, "vertical sky fallback misplaced");
    strike.trigger(hit, d, 2); // A radial lateral hint exercises the pole fallback.
    Axis arm = strike.sim.emitter - at;
    require(std::abs(inner(arm, d) - 1150.) < .01 && std::abs(inner(arm, east) - 360.) < .01,
            "emitter tangent frame degenerate");
    strike.advance(1., false, {});
    require(strike.phase == Phase::Locking && strike.sim.beam == 0 && strike.sim.lock > .8,
            "tap must charge before carving");
    strike.advance(.05 + 4.5, false, {});
    require(strike.phase == Phase::Boring && strike.sim.beam == 1, "tap ended early");
    require(ground.sample(at - d * 8.).sdf > 0, "core did not cut remote terrain");
    Axis floor = mining::lookTarget(ground, at + d * 100., (d * -1.).render(), east.render());
    require(ground.altitude(floor) < ground.base(d) - 12. && std::abs(ground.sample(floor).sdf) < .02,
            "ray missed carved floor");
    for (const auto *pool : {&strike.sim.plume, &strike.sim.ejecta, &strike.sim.sparks}) {
      require(!pool->empty(), "no strike particles");
      for (const auto &p : *pool)
        require(std::isfinite(inner(p.p, p.p) + inner(p.v, p.v)), "invalid remote particles");
    }
    strike.advance(1./60., false, {});
    require(strike.phase == Phase::Cooling && strike.sim.beam == 0, "tap failed to cool");
  }
  Axis d = normalized(axis(desertRegion())), east = mining::Simulation::tangentEast(d);
  Axis next = normalized(d * radius + east * 90.);
  strike.trigger(ground.point(d, ground.base(d)), east, 2);
  strike.advance(1.1, true, d);
  strike.advance(4.7, true, next);
  require(strike.phase == Phase::Boring && strike.sim.beam == 1 &&
          ground.sample(ground.point(next, ground.base(next) - 8.)).sdf > 0,
          "held beam did not follow view or timed out");
  strike.advance(.05, false, next);
  require(strike.phase == Phase::Cooling && strike.sim.beam == 0, "release failed to stop sweep");
  strike.trigger(next * radius, east, 2);
  strike.advance(1.2, false, {});
  require(strike.sim.beam == 1, "retrigger after cooling failed");
  strike.trigger(d * radius, east, 2);
  require(strike.sim.beam == 0 && strike.sim.lock > 0, "retarget must extinguish the old beam immediately");
  int mode = 2;
  for (int expected : {1, 0, 2}) {
    mode = strike.nextMode(mode);
    strike.trigger(d * radius, east, mode);
    require(strike.sim.mode == expected && strike.phase == Phase::Locking, "power cycle or retarget failed");
  }
  // Flood a remote cut at its local stage, well away from Brackwater.
  const double localLevel = ground.base(d) + 3.;
  strike.sim.waterContact = [](Axis) { return 1.f; };
  strike.sim.waterLevel = [localLevel](Axis) { return localLevel; };
  strike.advance(10., false, {});
  bool localSteam = false;
  for (const auto &p : strike.sim.plume)
    if (p.wet > 1.5f && std::abs(ground.altitude(p.p) - localLevel) < 8.)
      localSteam = true;
  require(localSteam, "remote flooded cut did not vent at its own stage");
  strike.advance(145., false, {});
  require(!strike.active() && strike.hasScars() && !ground.edits().empty(),
          "cooled strike must retire effects and preserve terrain");
}
} // namespace

int main(int argc, char **argv) {
  using namespace planet;
  try {
    require(argc == 2, "missing survey");
    massif::load(argv[1]);
    watershed::Terrain survey;
    survey.bake();
    Geography field(survey);
    onDemand(field);
    liveExcavation(field);
    PlanetVoxels v(
        [&](Axis d) {
          return survey.ground(float(radius * d.x / d.y),
                               float(radius * d.z / d.y));
        },
        [](Axis) { return PlanetVoxels::Basalt; });
    int impulses = 0;
    mining::Simulation sim(
        v,
        [&](Axis, float r, float strength) {
          require(r > 0 && strength > 0, "invalid water impulse");
          ++impulses;
        },
        [&](Axis d) { return v.base(d) < VoxelStudy::stage() ? 1.f : 0.f; });
    auto centre = sim.site(0);
    auto probe = v.point(centre, v.base(centre) - 8.);
    require(v.sample(probe).sdf < 0, "penetration sample must begin solid");
    double previous = 0;
    float lastHeat = 1;
    bool wet = false;
    for (int frame = 0; frame < 1020; ++frame) {
      sim.script();
      require(sim.volume >= previous, "excavated volume regressed");
      previous = sim.volume;
      if (!sim.scars.empty()) {
        float h = sim.scars.front().heat();
        require(std::isfinite(h) && h <= lastHeat && h >= 0,
                "invalid scar cooling");
        lastHeat = h;
      }
      wet |= sim.steam > .2f;
      require(sim.plume.size() <= 480 && sim.ejecta.size() <= 1200 &&
                  sim.sparks.size() <= 900 && sim.rings.size() <= 16 &&
                  sim.scars.size() <= 64,
              "pool bounds");
      for (const auto *pool : {&sim.plume, &sim.ejecta, &sim.sparks})
        for (auto &p : *pool) {
          require(std::isfinite(inner(p.p, p.p) + inner(p.v, p.v)) &&
                      p.age <= p.life,
                  "invalid particle state");
          require(std::abs(v.altitude(p.p) - VoxelStudy::stage()) < 600,
                  "particle escaped local simulation");
        }
    }
    // Flooded glass that is still hot keeps venting steam after the beam.
    require(sim.fractureSequence >= sim.scars.size() && !sim.scars.empty(),
            "missing fracture edges for excavated rock");
    require(sim.shockSequence == unsigned(impulses), "crater rumble lost a pressure pulse");
    const auto fractures = sim.fractureSequence, shocks = sim.shockSequence;
    float clock = sim.time;
    sim.simmer(240);
    require(sim.time == clock, "simmer advanced the strike");
    require(sim.fractureSequence == fractures && sim.shockSequence == shocks,
            "cooling crater emitted a fresh fracture or shock");
    bool vapour = false;
    for (auto &p : sim.plume) {
      vapour |= p.wet > 1.5f;
      require(p.wet <= 1.5f ||
                  std::abs(v.altitude(p.p) - VoxelStudy::stage()) < 60,
              "steam wisp left the flooded pit");
    }
    require(vapour && sim.plume.size() <= 480, "flooded glass must vent steam");
    require(v.sample(probe).sdf > 0 &&
                v.sampleColumn(centre, 100).open < v.base(centre) - 12,
            "core did not excavate");
    require(sim.volume > 0 && sim.strata[PlanetVoxels::Basalt] > 0,
            "no deep strata excavated");
    require(sim.strata.back() > 0, "no ore in the surveyed mineral lens");
    double volumeByStratum = 0;
    for (double material : sim.strata)
      volumeByStratum += material;
    require(std::abs(volumeByStratum - sim.volume) < 1e-6,
            "ore assay double counts host rock");
    require(wet && impulses > 0 && v.edits().size() <= 34,
            "breach contact or edit budget");
    for (int i = 0; i <= 90; ++i)
      require(v.sampleColumn(sim.site(i / 90.), 100).open <
                  VoxelStudy::stage() - .5,
              "unbroken flood path required");
    Axis bank = VoxelStudy::shore(4);
    require(v.base(bank) > VoxelStudy::stage() &&
                v.sampleColumn(bank, 100).open < VoxelStudy::stage() - .8,
            "bank still blocks flood");
    std::cout << v.edits().size() << " edits, " << sim.volume
              << " m3, surveyed pit elevation " << v.base(centre)
              << " m, bank floor " << v.sampleColumn(bank, 100).open
              << " m, stage " << VoxelStudy::stage() << " m\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
