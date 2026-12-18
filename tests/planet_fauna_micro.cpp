#include "planet_fauna_micro.hpp"
#include <iostream>
#include <set>

namespace {
using namespace planet;
using namespace skeleton;
using A = AnimalAction;
void check(bool pass, const char *message) {
  if (!pass)
    throw std::runtime_error(message);
}
void rigs() {
  Axis up = normalized({0, 1, -.24}), ahead = tangent({0, 0, 1}, up);
  SurfaceProbe slope = [&](Axis p, Axis) {
    return Hit{p - up * inner(p, up), up};
  };
  for (int species = 0; species < 12; ++species) {
    auto s = SpeciesId(species);
    Pose pose;
    Motion m{{}, up, ahead, ahead * .7, 0, 0, 1, 0, 0, 0};
    std::array<Axis, 8> pinned{};
    for (int frame = 0; frame < 180; ++frame) {
      auto prior = pose.feet;
      m.time = frame / 60.;
      m.phase = m.time * .91;
      m.base = ahead * (m.time * .7);
      articulate(pose, s, m, slope);
      for (int i = 0; i < slots; ++i)
        if (rigFor(s).parent[i] != -2) {
          auto &joint = pose.joints[i];
          check(std::isfinite(magnitude(joint.point)) && joint.radius > 0,
                "nonfinite or empty rig slot");
        }
      for (int i = 0; i < rigFor(s).legs; ++i) {
        auto &f = pose.feet[i];
        if (!f.initialized || !f.stance)
          continue;
        Axis foot = pose.joints[legSlot(i) + 2].point;
        if (s == S::SedgeStrider)
          check(magnitude(foot - f.planted.point) < .02 &&
                    std::abs(inner(foot, up)) < .02,
                "analytical foot missed slope");
        if (frame && prior[i].stance && s == S::SedgeStrider)
          check(magnitude(foot - pinned[i]) < 1e-7, "planted foot slid");
        pinned[i] = foot;
      }
    }
  }
}
// Degenerate frames: polar axes, a heading parallel to the support normal,
// a vertical wall and an overhang, with and without motion.
void degenerateFrames() {
  const Axis ups[] = {{0, 0, 1}, {0, 0, -1}, {1, 0, 0}, {0, -1, 0},
                      normalized({1, 1, 1})};
  const Axis headings[] = {{0, 0, 1}, {1, 0, 0}, {0, 1, 0}};
  for (int species = 0; species < 12; ++species)
    for (Axis up : ups)
      for (Axis heading : headings)
        for (double speed : {0., 1.3}) {
          auto s = SpeciesId(species);
          SurfaceProbe plane = [&](Axis p, Axis) {
            return Hit{p - up * inner(p, up), up};
          };
          Pose pose;
          Motion m{up * 400000., up, heading, heading * speed, .3, 1.7,
                   .63f, .5f, .4f, .2f};
          for (int frame = 0; frame < 24; ++frame) {
            m.phase += .05;
            m.time += 1. / 30;
            articulate(pose, s, m, plane);
          }
          for (int i = 0; i < slots; ++i)
            if (rigFor(s).parent[i] != -2)
              check(std::isfinite(magnitude(pose.joints[i].point)) &&
                        std::isfinite(pose.joints[i].radius) &&
                        pose.joints[i].radius > 0,
                    "nonfinite joint in a degenerate frame");
          check(std::isfinite(magnitude(pose.facing)) &&
                    std::abs(magnitude(pose.normal) - 1) < 1e-6,
                "degenerate frame lost its basis");
        }
}
void bubble(const char *relief) {
  massif::load(relief);
  watershed::Terrain terrain;
  terrain.bake();
  Geography geo(terrain);
  ClimateFloraGrid grid(geo);
  MacroFaunaSim macro(grid);
  grid.seek(0);
  MicroHydrator local(macro, grid);
  auto find = [&](S s) -> FaunaCohort {
    for (auto &h : macro.cohorts())
      if (h.id && h.species == s &&
          (s != S::SedgeStrider ||
           (h.size() > 35 && h.juveniles &&
            grid.floraData()[macro.cellOf(h.pos)].forageBiomass > .1)))
        return h;
    throw std::runtime_error("missing source cohort");
  };
  auto herd = find(S::SedgeStrider), pack = find(S::ThornHound),
       flock = find(S::CarrionKite);
  Axis up = herd.pos, forward = tangent({0, 0, 1}, up),
       site = up * (radius + 10.);
  auto stage = [&](FaunaCohort h, double offset, Axis heading) {
    auto c = macro.beginHydration(h.id);
    c->pos = normalized(site + forward * offset);
    c->vel = heading.render();
    check(macro.commitDehydration(*c, 0), "could not stage encounter");
  };
  stage(herd, 0, forward);
  stage(pack, -12, forward);
  stage(flock, 5, forward);
  FaunaSurfaces land{
      [](Axis) { return 10.; }, [](Axis) { return -100.; }, {}, {}};
  Axis eye = site + up * 3;
  auto before = grid.floraData()[macro.cellOf(up)].forageBiomass;
  std::set<A> hunting, scavenging;
  bool heardChase = false;
  local.update(eye, forward, {}, 0, land);
  int represented = 0;
  for (auto &a : local.active())
    if (a.cohort == herd.id)
      represented += a.count;
  check(represented == herd.size() &&
            int(local.active().size()) <= MicroHydrator::capacity,
        "representative hydration lost animals");
  auto kills = macro.stats().predationKills;
  for (int i = 0; i < 900; ++i) {
    local.update(eye, forward, {}, 1. / 30, land);
    for (auto &a : local.active()) {
      if (a.cohort == pack.id)
        hunting.insert(a.action);
      if (a.cohort == flock.id)
        scavenging.insert(a.action);
    }
    auto cue = local.audioCue(eye, wedge(forward, up), 0, false, 3.);
    const auto &yip = cue.gains[FaunaAudioCue::Hound];
    heardChase |= yip[0] + yip[1] > .01f;
    if (scavenging.count(A::Feed) && !local.carcasses().empty())
      break;
  }
  check(heardChase, "silent hydrated pack chase");
  check(hunting.count(A::Stalk) && hunting.count(A::Chase) &&
            hunting.count(A::Strike) && hunting.count(A::Feed),
        "incomplete local hunt");
  check(scavenging.count(A::Circle) && scavenging.count(A::Descend) &&
            scavenging.count(A::Feed),
        "kites failed to converge on kill");
  check(grid.floraData()[macro.cellOf(up)].forageBiomass < before,
        "no local grazing");
  // Grazers, the pack around its kill and landed kites keep their bodies
  // apart, from each other and from the bones they feed on.
  check(local.worstOverlap(land) < .05, "wildlife bodies interpenetrate");
  int adults = 0, young = 0;
  double energy = 0, water = 0;
  std::array<int, 9> states{};
  Axis centroid{}, vel{};
  for (auto &a : local.active())
    if (a.cohort == herd.id) {
      (a.juvenile ? young : adults) += a.count;
      BehaviorState state = BehaviorState::Foraging;
      if (a.action == A::Flee || a.action == A::Alert)
        state = BehaviorState::Fleeing;
      if (a.action == A::Drink)
        state = BehaviorState::Drinking;
      if (a.action == A::Roam)
        state = BehaviorState::Migrating;
      states[int(state)] += a.count;
      energy += double(a.energy) * a.count;
      water += double(a.hydration) * a.count;
      centroid = centroid + a.base * a.count;
      vel = vel + a.velocity * a.count;
    }
  check(adults + young ==
            herd.size() - int(macro.stats().predationKills - kills),
        "one kill did not remove exactly one prey");
  auto remains = local.carcasses();
  check(!remains.empty() && remains.front().kg < remains.front().originalKg,
        "carcass biomass did not decline");
  local.update(eye + up * 3000, forward, {}, 0, land);
  check(local.active().empty(), "orbital climb retained terrestrial animals");
  auto &returned = macro.cohorts()[herd.id % macro.capacity];
  check(
      !returned.hydrated && returned.adults == adults &&
          returned.juveniles == young &&
          int(returned.state) ==
              std::max_element(states.begin(), states.end()) - states.begin() &&
          std::abs(returned.energy - energy / (adults + young)) < 1e-6 &&
          std::abs(returned.hydration - water / (adults + young)) < 1e-6 &&
          magnitude(returned.pos - normalized(centroid)) < 1e-12 &&
          magnitude(axis(returned.vel) - vel * (1. / (adults + young))) < 1e-5,
      "incorrect dehydration summary");
  check(remains.size() == macro.killSites().size(),
        "kill-site count changed on return");
  for (size_t i = 0; i < remains.size(); ++i) {
    auto &r = macro.killSites()[i];
    check(magnitude(r.pos - remains[i].pos) < 1e-13 && r.kg == remains[i].kg &&
              r.altitude == remains[i].altitude,
          "carcass moved on return");
  }
  local.update(eye, forward, {}, 0, land);
  check(local.carcasses().size() == remains.size() && macro.killSites().empty(),
        "return visit lost carcasses");
  uint64_t epoch = macro.worldEpoch();
  grid.seek(-ClimateFloraGrid::stepSeconds);
  local.update(eye + up * 10000, forward, {}, 0, land);
  check(macro.worldEpoch() > epoch && local.active().empty() &&
            local.carcasses().empty(),
        "cold seek retained prior world");
  for (auto &h : macro.cohorts())
    check(!h.hydrated, "orphan macro claim");

  auto spider = find(S::CragArachnid);
  up = spider.pos;
  forward = tangent({1, 0, 0}, up);
  site = up * (radius + 10.);
  auto single = macro.beginHydration(spider.id);
  single->adults = 1;
  single->juveniles = 0;
  check(macro.commitDehydration(*single, 0), "could not seed single climber");
  stage(spider, 0, forward);
  // Ground meets a vertical face. The actual local locomotion controller
  // must reorient the body and keep the previous wave pinned at the corner.
  land.obstacle = [&](Axis from, Axis dir, double reach) -> std::optional<Hit> {
    constexpr double top = 2.4;
    double wallDir = inner(dir, forward), down = inner(dir, up);
    if (down < -1e-6) {
      double t = (top - inner(from - site, up)) / down;
      Axis p = from + dir * t;
      if (t >= 0 && t <= reach && inner(p - site, forward) >= 3.)
        return Hit{p, up};
    }
    if (wallDir <= 1e-6)
      return {};
    double t = (3. - inner(from - site, forward)) / wallDir;
    if (t < 0 || t > reach)
      return {};
    Axis p = from + dir * t;
    if (inner(p - site, up) < -.02 || inner(p - site, up) > top)
      return {};
    return Hit{p, forward * (-1)};
  };
  bool groundSeen = false, wallSeen = false, topSeen = false;
  for (int k = 0; k < 900 && !topSeen; ++k) {
    local.update(site + up * 4, forward, {}, 1. / 30, land);
    for (auto &a : local.active())
      if (a.cohort == spider.id) {
        int support = 0;
        for (int l = 0; l < 8; ++l)
          if (a.pose.feet[l].stance) {
            auto &f = a.pose.feet[l];
            if (magnitude(a.pose.joints[legSlot(l) + 2].point -
                          f.planted.point) < .02 &&
                (std::abs(magnitude(f.planted.point) - radius - 10) < .02 ||
                 std::abs(inner(f.planted.point - site, forward) - 3.) < .02 ||
                 std::abs(inner(f.planted.point - site, up) - 2.4) < .02))
              ++support;
          }
        if (support < 4) {
          std::cerr << "step " << k << " age " << a.clock << " wall "
                    << inner(a.base - site, forward) << " height "
                    << inner(a.base - site, up) << " tilt " << inner(a.up, up)
                    << " speed " << magnitude(a.velocity) << " supp " << support
                    << '\n';
          for (int l = 0; l < 8; ++l)
            if (a.pose.feet[l].stance) {
              auto p = a.pose.feet[l].planted.point;
              std::cerr << " planted " << inner(p - site, forward) << ','
                        << inner(p - site, up) << " error "
                        << magnitude(p - a.pose.joints[legSlot(l) + 2].point)
                        << '\n';
            }
          throw std::runtime_error("insufficient support during handoff");
        }
        if (inner(a.up, up) > .9 && inner(a.base - site, up) < .2)
          groundSeen = true;
        if (wallSeen && inner(a.up, up) > .9 &&
            inner(a.base - site, forward) > 3.3 &&
            inner(a.base - site, up) > 2.3)
          topSeen = true;
        if (inner(a.up, up) < .15 && inner(a.base - site, up) > 1.1 &&
            support >= 4)
          wallSeen = true;
      }
  }
  check(groundSeen && wallSeen && topSeen,
        "eight-leg climb failed to establish four wall supports");
}
} // namespace
int main(int argc, char **argv) {
  try {
    if (argc != 2)
      return 2;
    rigs();
    degenerateFrames();
    bubble(argv[1]);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
