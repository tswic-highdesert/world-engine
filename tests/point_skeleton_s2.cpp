#include "planet_fauna_micro.hpp"
#include "planet_runner.hpp"
#include "point_skeleton_bridge.hpp"
#include <cmath>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>

namespace {
using namespace planet;
using namespace skeleton;
using A = AnimalAction;

void check(bool pass, const std::string &message) {
  if (!pass)
    throw std::runtime_error("point_skeleton_s2: " + message);
}

double horizCrabDeg(Axis vel, Axis facing, Axis radial) {
  Axis vh = vel - radial * inner(vel, radial);
  Axis fh = facing - radial * inner(facing, radial);
  double vm = magnitude(vh), fm = magnitude(fh);
  if (vm < .15 || fm < 1e-6)
    return 0.;
  double cosA = std::clamp(inner(vh, fh) / (vm * fm), -1., 1.);
  return std::acos(cosA) * (180. / pi);
}

// 1. Spider multi-surface IK: ground -> 45-deg basalt cliff -> 90-deg vertical
// wall -> cap, and ground -> curved tree bark trunk. Every tick must keep >= 4
// supporting legs with <= 2 cm contact error and zero sliding while planted.
void spiderMultiSurface(MacroFaunaSim &macro, ClimateFloraGrid &grid) {
  auto findSpider = [&]() -> FaunaCohort {
    for (auto &h : macro.cohorts())
      if (h.id && h.species == S::CragArachnid && !h.hydrated)
        return h;
    throw std::runtime_error("missing CragArachnid cohort");
  };

  // Course A: ground (y=0) -> 45-deg cliff (x in [2.2, 3.8], y=x-2.2)
  //           -> vertical wall (x=3.8, y in [1.6, 3.6]) -> cap (x>=3.8, y=3.6).
  {
    MicroHydrator local(macro, grid);
    auto spider = findSpider();
    Axis up = spider.pos, forward = tangent({1, 0, 0}, up),
         site = up * (radius + 10.);
    auto claim = macro.beginHydration(spider.id);
    claim->adults = 1;
    claim->juveniles = 0;
    claim->pos = up;
    claim->vel = forward.render();
    check(macro.commitDehydration(*claim, 0), "stage cliff/wall spider");

    FaunaSurfaces land{
        [](Axis) { return 10.; }, [](Axis) { return -100.; }, {}, {}};
    Axis cliffN = normalized(up - forward);
    land.obstacle = [&](Axis from, Axis dir, double reach) -> std::optional<Hit> {
      std::optional<Hit> best;
      double bestT = reach + 1.;
      auto consider = [&](double t, Axis p, Axis n, bool bark) {
        if (t >= 0. && t <= reach && t < bestT) {
          bestT = t;
          best = Hit{p, n, bark};
        }
      };
      // 45-degree cliff face: (x - 2.2) - y = 0, x in [2.2, 3.8]
      {
        double fx = inner(from - site, forward), fy = inner(from - site, up);
        double dx = inner(dir, forward), dy = inner(dir, up);
        double denom = dx - dy;
        if (std::abs(denom) > 1e-6) {
          double t = (2.2 + fy - fx) / denom;
          double px = fx + dx * t, py = fy + dy * t;
          if (px >= 2.18 && px <= 3.82 && py >= -.02 && py <= 1.62)
            consider(t, from + dir * t, cliffN, false);
        }
      }
      // Vertical wall: x = 3.8, y in [1.58, 3.62]
      {
        double fx = inner(from - site, forward), dx = inner(dir, forward);
        if (dx > 1e-6) {
          double t = (3.8 - fx) / dx;
          Axis p = from + dir * t;
          double py = inner(p - site, up);
          if (py >= 1.58 && py <= 3.62)
            consider(t, p, forward * (-1), false);
        }
      }
      // Top cap: y = 3.6, x >= 3.78
      {
        double fy = inner(from - site, up), dy = inner(dir, up);
        if (dy < -1e-6) {
          double t = (3.6 - fy) / dy;
          Axis p = from + dir * t;
          if (inner(p - site, forward) >= 3.78)
            consider(t, p, up, false);
        }
      }
      return best;
    };

    bool groundSeen = false, cliffSeen = false, wallSeen = false, capSeen = false;
    std::array<Axis, 8> prevPlanted{};
    std::array<bool, 8> prevStance{};
    for (int k = 0; k < 1200 && !capSeen; ++k) {
      local.update(site + up * 4, forward, {}, 1. / 30., land);
      for (const auto &a : local.active()) {
        if (a.cohort != spider.id)
          continue;
        int support = a.pose.supportCount();
        double maxErr = a.pose.maxPlantedError();
        check(support >= 4, "spider dropped below 4 support legs on cliff/wall");
        check(maxErr < .02, "spider planted toe exceeded 2 cm contact error");
        for (int l = 0; l < 8; ++l) {
          const auto &f = a.pose.feet[l];
          Axis tip = a.pose.joints[legSlot(l) + 2].point;
          if (f.stance && prevStance[l] &&
              magnitude(f.planted.point - prevPlanted[l]) < 1e-6)
            check(magnitude(tip - prevPlanted[l]) < 1e-6,
                  "planted spider toe slid during stance");
          prevStance[l] = f.stance;
          prevPlanted[l] = f.planted.point;
        }
        double upDot = inner(a.up, up);
        double height = inner(a.base - site, up);
        if (upDot > .92 && height < .25)
          groundSeen = true;
        if (upDot > .55 && upDot < .85 && height > .35)
          cliffSeen = true;
        if (upDot < .25 && height > 1.8)
          wallSeen = true;
        if (wallSeen && upDot > .9 && height > 3.4)
          capSeen = true;
      }
    }
    check(groundSeen && cliffSeen && wallSeen && capSeen,
          "spider failed full ground -> cliff -> wall -> cap traversal");
    local.flush();
  }

  // Course B: ground -> curved cylindrical tree bark trunk (radius 0.72 m).
  {
    MicroHydrator local(macro, grid);
    auto spider = findSpider();
    Axis up = spider.pos, forward = tangent({0, 0, 1}, up),
         side = wedge(up, forward), site = up * (radius + 10.);
    auto claim = macro.beginHydration(spider.id);
    claim->adults = 1;
    claim->juveniles = 0;
    claim->pos = up;
    claim->vel = forward.render();
    check(macro.commitDehydration(*claim, 0), "stage bark spider");

    FaunaSurfaces land{
        [](Axis) { return 10.; }, [](Axis) { return -100.; }, {}, {}};
    // Place the 0.72 m curved bark trunk 2.8 m directly ahead of the spider's
    // hydrated ground course so cohort-seed heading jitter never sidesteps it.
    constexpr double trunkDist = 2.8, trunkR = .72, trunkTop = 6.5;
    bool trunkPlaced = false;
    double trunkCenterX = trunkDist, trunkCenterZ = 0.;
    land.obstacle = [&](Axis from, Axis dir, double reach) -> std::optional<Hit> {
      if (!trunkPlaced)
        return {};
      Axis rel = from - site;
      double ox = inner(rel, forward) - trunkCenterX;
      double oz = inner(rel, side) - trunkCenterZ;
      double dx = inner(dir, forward);
      double dz = inner(dir, side);
      double a = dx * dx + dz * dz;
      if (a < 1e-12)
        return {};
      double b = 2. * (ox * dx + oz * dz);
      double c = ox * ox + oz * oz - trunkR * trunkR;
      double disc = b * b - 4. * a * c;
      if (disc < 0.)
        return {};
      double root = std::sqrt(disc);
      for (double t : {(-b - root) / (2. * a), (-b + root) / (2. * a)}) {
        if (t < 0. || t > reach)
          continue;
        Axis p = from + dir * t;
        double py = inner(p - site, up);
        if (py < -.05 || py > trunkTop)
          continue;
        double px = inner(p - site, forward) - trunkCenterX;
        double pz = inner(p - site, side) - trunkCenterZ;
        Axis normal = normalized(forward * px + side * pz);
        if (inner(normal, dir) > 0.)
          normal = normal * (-1);
        return Hit{p, normal, true};
      }
      return {};
    };

    bool groundSeen = false, barkClimbed = false;
    int maxBarkPins = 0;
    for (int k = 0; k < 900 && !barkClimbed; ++k) {
      local.update(site + up * 4, forward, {}, 1. / 30., land);
      for (const auto &a : local.active()) {
        if (a.cohort != spider.id)
          continue;
        if (!trunkPlaced) {
          Axis rel = a.base - site;
          Axis dir = tangent(a.heading, up);
          trunkCenterX = inner(rel, forward) + inner(dir, forward) * trunkDist;
          trunkCenterZ = inner(rel, side) + inner(dir, side) * trunkDist;
          trunkPlaced = true;
        }
        int support = a.pose.supportCount();
        int barkPins = a.pose.barkSupportCount();
        maxBarkPins = std::max(maxBarkPins, barkPins);
        check(support >= 4, "spider dropped below 4 support legs on bark");
        check(a.pose.maxPlantedError() < .02,
              "spider bark planted toe exceeded 2 cm");
        double height = inner(a.base - site, up);
        if (inner(a.up, up) > .9 && height < .25)
          groundSeen = true;
        if (barkPins >= 4 && height > 2.0)
          barkClimbed = true;
      }
    }
    check(groundSeen && barkClimbed && maxBarkPins >= 4,
          "spider failed curved bark trunk climb with >= 4 bark supports");
    local.flush();
  }
}

// 2. Herd terrain-avoidance steering around a boulder/trunk obstacle and steep
// ridge slope, verifying overlap clearance and facing/velocity alignment.
void herdSteering(MacroFaunaSim &macro, ClimateFloraGrid &grid) {
  MicroHydrator local(macro, grid);
  FaunaCohort herd{};
  for (const auto &h : macro.cohorts())
    if (h.id && h.species == S::SedgeStrider && h.size() >= 12 && !h.hydrated) {
      herd = h;
      break;
    }
  check(herd.id != 0, "missing SedgeStrider cohort");
  Axis up = herd.pos, forward = tangent({0, 0, 1}, up),
       side = wedge(up, forward), site = up * (radius + 10.);
  auto claim = macro.beginHydration(herd.id);
  claim->pos = up;
  claim->vel = forward.render();
  check(macro.commitDehydration(*claim, 0), "stage steering herd");

  // Flat meadow with a steep ridge on +side (z > 6 m) and a solid 1.5 m boulder
  // directly ahead at forward = 5 m.
  constexpr double rockX = 5.0, rockR = 1.5;
  FaunaSurfaces land{
      [&](Axis n) {
        double z = inner(n * radius - site, side);
        return 10. + (z > 6. ? (z - 6.) * .85 : 0.);
      },
      [](Axis) { return -100.; },
      [&](Axis from, Axis dir, double reach) -> std::optional<Hit> {
        Axis rel = from - site;
        double ox = inner(rel, forward) - rockX;
        double oz = inner(rel, side);
        double dx = inner(dir, forward);
        double dz = inner(dir, side);
        double a = dx * dx + dz * dz;
        if (a < 1e-12)
          return {};
        double b = 2. * (ox * dx + oz * dz);
        double c = ox * ox + oz * oz - rockR * rockR;
        double disc = b * b - 4. * a * c;
        if (disc < 0.)
          return {};
        double t = (-b - std::sqrt(disc)) / (2. * a);
        if (t < 0. || t > reach)
          return {};
        Axis p = from + dir * t;
        double px = inner(p - site, forward) - rockX;
        double pz = inner(p - site, side);
        return Hit{p, normalized(forward * px + side * pz), false};
      },
      {}};

  Axis eye = site + up * 4;
  local.update(eye, forward, {}, 0, land);
  double crabSum = 0., crabMax = 0.;
  int crabSamples = 0;
  double maxOverlap = 0.;
  int worstTick = -1;
  int movedPastRock = 0;
  for (int k = 0; k < 240; ++k) {
    local.update(eye, forward, {}, 1. / 30., land);
    if (k >= 15) {
      double ov = local.worstOverlap(land);
      if (ov > maxOverlap) {
        maxOverlap = ov;
        worstTick = k;
      }
    }
    for (const auto &a : local.active()) {
      if (a.cohort != herd.id)
        continue;
      Axis rel = a.base - site;
      double rx = inner(rel, forward) - rockX;
      double rz = inner(rel, side);
      double distToRock = std::hypot(rx, rz);
      check(distToRock >= rockR - .08, "grazer penetrated boulder obstacle");
      if (inner(rel, forward) > rockX + 1.)
        ++movedPastRock;
      if (magnitude(a.velocity) > .25) {
        double deg = horizCrabDeg(a.velocity, a.pose.facing, normalized(a.base));
        crabSum += deg;
        crabMax = std::max(crabMax, deg);
        ++crabSamples;
      }
    }
  }
  check(maxOverlap < .05,
        "herd bodies interpenetrated while steering (max=" +
            std::to_string(maxOverlap) + " at tick " +
            std::to_string(worstTick) + ")");
  check(crabSamples > 30, "insufficient moving herd samples");
  double crabMean = crabSum / crabSamples;
  check(crabMean < 8. && crabMax < 22.,
        "herd crab angle too high (mean=" + std::to_string(crabMean) +
            " max=" + std::to_string(crabMax) + ")");
  std::cout << "Herd steering: overlap " << maxOverlap << " m, crab mean "
            << crabMean << " deg, max " << crabMax << " deg, past-rock hits "
            << movedPastRock << '\n';
  local.flush();
}

// 3. Ambush predator waiting -> turning in place toward moving prey ->
// break-cover pursuit -> recovery, with aligned velocity & facing.
void ambushPredator(MacroFaunaSim &macro, ClimateFloraGrid &grid) {
  FaunaCohort herd{}, pack{};
  for (const auto &h : macro.cohorts()) {
    if (!h.id || h.hydrated)
      continue;
    if (!herd.id && h.species == S::SedgeStrider && h.size() >= 10)
      herd = h;
    if (!pack.id && h.species == S::ThornHound)
      pack = h;
  }
  check(herd.id && pack.id, "missing ambush cohorts");

  Axis up = herd.pos, forward = tangent({0, 0, 1}, up),
       side = wedge(up, forward), site = up * (radius + 10.);
  FaunaSurfaces land{
      [](Axis) { return 10.; }, [](Axis) { return -100.; }, {}, {}};

  // Stage predator facing 90 deg sideways in Ambush 18 m from prey so it must
  // wait and pivot in place before stalking and breaking cover into Chase.
  {
    MicroHydrator local(macro, grid);
    auto stageCohort = [&](const FaunaCohort &h, double along, double across,
                           Axis heading, int adultsOverride = 0) {
      auto c = macro.beginHydration(h.id);
      if (adultsOverride > 0) {
        c->adults = adultsOverride;
        c->juveniles = 0;
      }
      c->pos = normalized(site + forward * along + side * across);
      c->vel = heading.render();
      check(macro.commitDehydration(*c, 0), "stage ambush encounter");
    };
    stageCohort(herd, 18., 0., side);
    stageCohort(pack, 0., 0., side, 1);

    Axis eye = site + up * 4;
    local.update(eye, forward, {}, 0, land);
    bool sawAmbushWait = false, sawTurnAlign = false, sawStalk = false,
         sawChase = false;
    double chaseCrabMax = 0.;
    for (int k = 0; k < 360; ++k) {
      local.update(eye, forward, {}, 1. / 30., land);
      const Animal *pred = nullptr, *prey = nullptr;
      double bestD = 1e9;
      for (const auto &a : local.active())
        if (a.cohort == pack.id)
          pred = &a;
      if (!pred)
        continue;
      for (const auto &a : local.active())
        if (a.cohort == herd.id) {
          double d = magnitude(a.base - pred->base);
          if (d < bestD) {
            bestD = d;
            prey = &a;
          }
        }
      if (pred->action == A::Ambush) {
        if (magnitude(pred->velocity) < .05)
          sawAmbushWait = true;
        if (prey) {
          Axis toPrey = tangent(prey->base - pred->base, normalized(pred->base));
          if (inner(pred->heading, toPrey) > .88)
            sawTurnAlign = true;
        }
      }
      if (pred->action == A::Stalk)
        sawStalk = true;
      if (pred->action == A::Chase) {
        sawChase = true;
        if (magnitude(pred->velocity) > 2.)
          chaseCrabMax = std::max(
              chaseCrabMax,
              horizCrabDeg(pred->velocity, pred->pose.facing, normalized(pred->base)));
      }
      if (sawAmbushWait && sawTurnAlign && sawStalk && sawChase && k > 90)
        break;
    }
    check(sawAmbushWait && sawTurnAlign && sawStalk && sawChase,
          "predator failed Ambush -> Turn -> Stalk -> Chase sequence");
    check(chaseCrabMax < 15.,
          "predator pursuit crab angle exceeded 15 deg: " +
              std::to_string(chaseCrabMax));

    // Now test burst exhaustion -> Recovery by staging predator 45 m behind
    // fleeing herd so the 5.5 s chase exhausts cleanly into Recover.
    local.flush();
    stageCohort(herd, 48., 0., forward);
    stageCohort(pack, 0., 0., forward, 1);
    local.update(eye, forward, {}, 0, land);
    bool sawRecover = false;
    for (int k = 0; k < 420 && !sawRecover; ++k) {
      local.update(eye, forward, {}, 1. / 30., land);
      for (const auto &a : local.active())
        if (a.cohort == pack.id && a.action == A::Recover) {
          check(magnitude(a.velocity) < 1.5, "recover speed too fast");
          sawRecover = true;
        }
    }
    check(sawRecover, "predator failed to enter Recover after sustained chase");
    std::cout << "Ambush predator: wait/turn/stalk/chase/recover verified, "
                 "chase max crab "
              << chaseCrabMax << " deg\n";
    local.flush();
  }
}

// 4. Deterministic Cliff Runner skin-bound replay & shared joint-slot parity.
void skinnedReplayParity() {
  RunnerWorld world;
  world.column = [](Axis, double) {
    GroundColumn c;
    c.solid = 120.;
    c.water = -1e9;
    return c;
  };
  world.breeze = 0;

  PlanetRunner runner;
  Axis start = normalized({.2, .95, .24});
  Axis heading = tangent({1, 0, 0}, start);
  runner.spawn(world, start, heading, 120., 6.5f, 0.);

  // Warm into steady gallop.
  for (int i = 0; i < 120; ++i) {
    cliff_flight::Input in{};
    in.pitch = .6f;
    runner.step(in, double(i) / 120.);
  }

  creature::RunnerReplay replay;
  replay.clear();
  for (int i = 0; i < 72; ++i) {
    cliff_flight::Input in{};
    in.pitch = .55f;
    in.bank = i > 30 ? .22f : 0.f;
    runner.step(in, 1. + double(i) / 120.);
    replay.record(runner.state, runner.anchor, runner.ticks(), runner.anchors());
  }

  auto def = creature::runnerDef();
  check(replay.skeletonHash == 0x6d21b5661ca66fb5ull,
        "Runner replay skeleton ABI hash mismatch");
  check(replay.size() == 72, "unexpected replay sample count");

  int plantedSamples = 0, swingSamples = 0;
  double maxJointDiff = 0., maxPlantedErr = 0.;
  for (size_t i = 0; i < replay.size(); ++i) {
    check(replay.verifyAt(i), "replay frameHash parity failed");
    const auto &sample = replay.at(i);
    creature::ChartKey chart(sample.anchor);
    auto shared = creatureToSharedPose(def, sample.pose, chart);

    using J = skeleton::JointId;
    const std::array<std::pair<int, int>, 6> spineMap{{
        {int(J::Pelvis), 1},
        {int(J::Spine), 2},
        {int(J::Chest), 3},
        {int(J::Neck), 4},
        {int(J::Head), 5},
        {int(J::TailTip), 6},
    }};
    for (auto [slot, src] : spineMap) {
      Axis expected = chart.point(sample.pose.joint[src]);
      double err = magnitude(shared.joints[slot].point - expected);
      maxJointDiff = std::max(maxJointDiff, err);
      check(err < 1e-4, "spine slot parity mismatch");
    }

    for (int l = 0; l < 4; ++l) {
      const auto &limb = sample.state.limbs[l];
      const int dst = legSlot(l);
      Axis skinHip = chart.point(
          sample.state.frame.toWorldPoint(sample.state.pos, limb.localRoot));
      Axis skinKnee = chart.point(
          sample.state.frame.toWorldPoint(sample.state.pos, limb.localMid));
      Axis skinPaw = chart.point(
          sample.state.frame.toWorldPoint(sample.state.pos, limb.localEnd));
      maxJointDiff = std::max({
          maxJointDiff,
          magnitude(shared.joints[dst + 0].point - skinHip),
          magnitude(shared.joints[dst + 1].point - skinKnee),
          magnitude(shared.joints[dst + 2].point - skinPaw),
      });
      check(maxJointDiff < 1e-4, "skinned limb joint parity mismatch");
      if (limb.planted) {
        ++plantedSamples;
        double contactErr =
            magnitude(shared.joints[dst + 2].point - shared.feet[l].planted.point);
        maxPlantedErr = std::max(maxPlantedErr, contactErr);
        check(shared.planted(l) && contactErr < .02,
              "skinned replay planted paw exceeded 2 cm contact tolerance");
      } else {
        ++swingSamples;
      }
    }
  }
  check(plantedSamples > 20 && swingSamples > 20,
        "replay sequence did not exercise both stance and swing gait phases");
  std::cout << "Skinned replay parity: " << replay.size()
            << " ticks, max joint diff " << maxJointDiff * 1000.
            << " mm, max planted err " << maxPlantedErr * 1000.
            << " mm (planted=" << plantedSamples << ", swing=" << swingSamples
            << ")\n";
}
} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2)
      return 2;
    massif::load(argv[1]);
    watershed::Terrain terrain;
    terrain.bake();
    Geography geo(terrain);
    ClimateFloraGrid grid(geo);
    MacroFaunaSim macro(grid);
    grid.seek(0);

    spiderMultiSurface(macro, grid);
    herdSteering(macro, grid);
    ambushPredator(macro, grid);
    skinnedReplayParity();
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
