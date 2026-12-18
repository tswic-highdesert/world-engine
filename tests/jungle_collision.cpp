#include "bike_physics.hpp"
#include "human_physics.hpp"
#include "planet_runner.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace planet;

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

V3 tangentLocal(const survey_bike::PlanetTangentFrame &tf, Axis planetPt) {
  const double len = std::sqrt(inner(planetPt, planetPt));
  const Axis n = len > 1e-9 ? planetPt * (1. / len) : Axis{0, 1, 0};
  return tf.toLocal({n, len - double(radius)});
}

survey_bike::TerrainSample sampleFlatOrGeo(const survey_bike::PlanetTangentFrame &tf,
                                           const Geography &geo, float x, float z) {
  const auto p = tf.toPlanet({x, 0.f, z});
  const float h = geo.elevation(p.dir);
  constexpr float step = .4f;
  const float hx = geo.elevation(tf.toPlanet({x + step, 0.f, z}).dir) -
                   geo.elevation(tf.toPlanet({x - step, 0.f, z}).dir);
  const float hz = geo.elevation(tf.toPlanet({x, 0.f, z + step}).dir) -
                   geo.elevation(tf.toPlanet({x, 0.f, z - step}).dir);
  survey_bike::TerrainSample s{};
  s.height = h;
  s.normal = unit(V3{-hx / (2.f * step), 1.f, -hz / (2.f * step)});
  s.grip = 0.85f;
  s.drag = 0.03f;
  return s;
}

void testJungleFloorObstacles(const Geography &geo, EcosystemQuery &query) {
  const auto region = jungle::Chart::regional();
  const auto patch = jungle::Chart::patch(region.at(260., 4800.), 1.174);

  std::vector<jungle::Site> sites;
  jungle::gatherSites(geo, query, patch.up, 48., sites);
  require(!sites.empty(), "Expected placed jungle-floor sites");

  const jungle::Site *logSite = nullptr;
  const jungle::Site *outcropSite = nullptr;
  int barkAttachedWithHost = 0;
  for (const auto &s : sites) {
    if (s.species == jungle::Log && !logSite)
      logSite = &s;
    if (s.species == jungle::Outcrop && !outcropSite)
      outcropSite = &s;
    if ((s.species == jungle::Shelf || s.species == jungle::Bromeliad ||
         s.species == jungle::Liana) &&
        s.hostHeight > 9.f && s.attachHeight > 0.f) {
      ++barkAttachedWithHost;
    }
  }
  require(logSite != nullptr, "Missing hollow nurse log in jungle-floor grove");
  require(outcropSite != nullptr, "Missing basalt outcrop in jungle-floor grove");
  require(barkAttachedWithHost >= 3,
          "Expected trunk-attached shelf/bromeliad/liana sites with host trunk metadata");

  // 1. Cliff Runner ContactMesh: exact hits on nurse log, basalt outcrop, and Vault trunk.
  std::vector<runner_obstacles::ForestTree> trees;
  runner_obstacles::gatherForestTrees(geo, patch.up, trees, 0.f, 40.f);
  const runner_obstacles::ForestTree *vaultTrunk = nullptr;
  double bestTrunkD2 = 1e18;
  for (const auto &t : trees) {
    if (t.height < 10.f)
      continue;
    Axis diff = t.root - patch.up * inner(t.root, patch.up);
    double d2 = inner(diff, diff);
    if (d2 < bestTrunkD2) {
      bestTrunkD2 = d2;
      vaultTrunk = &t;
    }
  }
  require(vaultTrunk != nullptr, "Missing Vault buttress trunk near jungle-floor grove");

  auto buildMeshAt = [&](Axis worldPt) {
    Axis n = normalized(worldPt);
    double h = std::sqrt(inner(worldPt, worldPt)) - double(radius);
    runner_obstacles::Pose here{};
    here.up = n;
    here.east = normalized(wedge({0, 0, 1}, n));
    here.north = wedge(n, here.east);
    here.origin = n * (double(radius) + h);
    cliff_flight::ContactMesh mesh;
    runner_obstacles::build(mesh, here, V3{0, 0, 0}, geo, query, 22.f);
    return std::pair{here, std::move(mesh)};
  };
  auto toMeshPt = [](const runner_obstacles::Pose &here, Axis planetPt) {
    Axis delta = planetPt - here.origin;
    return V3{float(inner(delta, here.east)), float(inner(delta, here.up)),
              -float(inner(delta, here.north))};
  };

  {
    auto [here, mesh] = buildMeshAt(logSite->pose.foot);
    V3 logCenter = toMeshPt(here, logSite->pose.point({0.f, 0.7f, 0.f}));
    V3 sideDir = unit(here.local(axis(logSite->pose.right())));
    auto sideHit = runner_obstacles::raycastContactMesh(&mesh, logCenter + sideDir * 3.5f,
                                                        sideDir * -1.f, 6.f);
    require(sideHit.found && sideHit.bark, "Cliff Runner ContactMesh missed hollow nurse log side");
    auto topHit = runner_obstacles::raycastContactMesh(&mesh, logCenter + V3{0.f, 3.5f, 0.f},
                                                       V3{0.f, -1.f, 0.f}, 5.f);
    require(topHit.found && topHit.normal.y > 0.35f,
            "Cliff Runner ContactMesh missed hollow nurse log top");
  }
  {
    auto [here, mesh] = buildMeshAt(outcropSite->pose.foot);
    V3 rockCenter = toMeshPt(here, outcropSite->pose.point({0.f, 1.5f, 0.f}));
    V3 sideDir = unit(here.local(axis(outcropSite->pose.right())));
    auto rockHit = runner_obstacles::raycastContactMesh(&mesh, rockCenter + sideDir * 4.5f,
                                                        sideDir * -1.f, 7.f);
    require(rockHit.found && !rockHit.bark, "Cliff Runner ContactMesh missed basalt outcrop");
  }
  {
    auto [here, mesh] = buildMeshAt(vaultTrunk->root);
    V3 trunkPt = toMeshPt(here, vaultTrunk->root + axis(vaultTrunk->up) * 2.2);
    V3 sideDir = unit(here.local(axis(vaultTrunk->x)));
    auto barkHit = runner_obstacles::raycastContactMesh(&mesh, trunkPt + sideDir * 5.0f,
                                                        sideDir * -1.f, 7.f);
    require(barkHit.found && barkHit.bark, "Cliff Runner ContactMesh missed Vault buttress trunk");
  }

  // 2. Build SolidObstacleField in tangent frame for Human & Survey Bike.
  survey_bike::PlanetTangentFrame tf;
  tf.place(patch.up, patch.ahead);
  const auto originBasis = tf.tangentBasis({});
  SolidObstacleField field;
  jungle::buildSolidObstacles(
      geo, query, patch.up, 48.,
      [&](Axis pt) { return tangentLocal(tf, pt); },
      [&](V3 v) { return originBasis.toLocal(axis(v)); }, field);
  require(!field.items.empty(), "Expected non-empty SolidObstacleField in jungle-floor grove");

  const survey_bike::TerrainQueryFn terrain = [&](float x, float z) {
    return sampleFlatOrGeo(tf, geo, x, z);
  };
  const human_char::TerrainQueryFn hTerrain = [&](float x, float z) {
    auto s = sampleFlatOrGeo(tf, geo, x, z);
    human_char::TerrainSample hs{};
    hs.height = s.height;
    hs.normal = s.normal;
    hs.grip = s.grip;
    hs.waterDepth = s.waterDepth;
    return hs;
  };

  // 2a. Human blocked by Vault trunk & basalt outcrop; collides with and can vault onto nurse log.
  const V3 trunkLocal = tangentLocal(tf, vaultTrunk->root);
  const float trunkR = std::max(.32f, vaultTrunk->height * vaultTrunk->width * .088f);
  {
    human_char::HumanState human;
    human.obstacles = &field;
    const V3 start{trunkLocal.x, terrain(trunkLocal.x, trunkLocal.z - trunkR - 2.2f).height,
                   trunkLocal.z - trunkR - 2.2f};
    human.reset(start, 0.f);
    human_char::HumanInput walk;
    walk.moveForward = 1.f;
    for (int i = 0; i < 240; ++i)
      human.step(1.f / human_char::HumanState::simulationHz, walk, hTerrain);
    const float distToTrunk = std::hypot(human.position.x - trunkLocal.x,
                                         human.position.z - trunkLocal.z);
    require(distToTrunk >= trunkR + 0.25f,
            "Human clipped inside Vault buttress trunk (dist=" + std::to_string(distToTrunk) +
                ", r=" + std::to_string(trunkR) + ")");
  }

  const V3 logLocal = tangentLocal(tf, logSite->pose.foot);
  const V3 logRight = unit(originBasis.toLocal(axis(logSite->pose.right())));
  const V3 logApproach = unit(V3{logRight.x, 0.f, logRight.z});
  {
    human_char::HumanState human;
    human.obstacles = &field;
    const V3 start{logLocal.x - logApproach.x * 2.6f,
                   terrain(logLocal.x - logApproach.x * 2.6f,
                           logLocal.z - logApproach.z * 2.6f)
                       .height,
                   logLocal.z - logApproach.z * 2.6f};
    const float yaw = std::atan2(logApproach.x, logApproach.z);
    human.reset(start, yaw);
    human_char::HumanInput walk;
    walk.moveForward = 1.f;
    for (int i = 0; i < 180; ++i)
      human.step(1.f / human_char::HumanState::simulationHz, walk, hTerrain);
    // Must not penetrate the log center while walking at ground height.
    const float along = (human.position.x - logLocal.x) * logApproach.x +
                        (human.position.z - logLocal.z) * logApproach.z;
    require(along < -0.55f * logSite->pose.scale,
            "Human walked straight through hollow nurse log (along=" + std::to_string(along) + ")");
    // Now vault onto the walkable log top!
    human_char::HumanInput vault = walk;
    vault.jumpPressed = true;
    bool climbed = false;
    for (int i = 0; i < 120; ++i) {
      human.step(1.f / human_char::HumanState::simulationHz, vault, hTerrain);
      vault.jumpPressed = false;
      if (human.position.y > terrain(human.position.x, human.position.z).height + 0.55f)
        climbed = true;
    }
    require(climbed, "Human failed to vault onto walkable hollow nurse log top");
  }

  // 2b. Survey Bike collides with Vault trunk and hollow nurse log without clipping.
  {
    survey_bike::BikeState bike;
    bike.obstacles = &field;
    const V3 start{trunkLocal.x, terrain(trunkLocal.x, trunkLocal.z - trunkR - 5.5f).height,
                   trunkLocal.z - trunkR - 5.5f};
    bike.park(start, 0.f, terrain);
    survey_bike::BikeInput drive;
    drive.throttle = 0.9f;
    float minDist = 1e9f;
    float peakImpact = 0.f;
    for (int i = 0; i < 240; ++i) {
      bike.step(1.f / survey_bike::BikeState::simulationHz, drive, terrain);
      minDist = std::min(minDist,
                         std::hypot(bike.position.x - trunkLocal.x, bike.position.z - trunkLocal.z));
      peakImpact = std::max(peakImpact, bike.lastImpactGs);
    }
    require(minDist >= trunkR + 0.35f && peakImpact > 0.1f,
            "Survey Bike failed to collide cleanly with Vault trunk (minDist=" +
                std::to_string(minDist) + ", peakImpact=" + std::to_string(peakImpact) + ")");
  }
  {
    survey_bike::BikeState bike;
    bike.obstacles = &field;
    const V3 start{logLocal.x - logApproach.x * 5.0f,
                   terrain(logLocal.x - logApproach.x * 5.0f,
                           logLocal.z - logApproach.z * 5.0f)
                       .height,
                   logLocal.z - logApproach.z * 5.0f};
    const float yaw = std::atan2(logApproach.x, logApproach.z);
    bike.park(start, yaw, terrain);
    survey_bike::BikeInput drive;
    drive.throttle = 0.85f;
    float peakImpact = 0.f;
    bool clippedCenter = false;
    for (int i = 0; i < 240; ++i) {
      bike.step(1.f / survey_bike::BikeState::simulationHz, drive, terrain);
      peakImpact = std::max(peakImpact, bike.lastImpactGs);
      if (std::hypot(bike.position.x - logLocal.x, bike.position.z - logLocal.z) < 0.55f)
        clippedCenter = true;
    }
    require(!clippedCenter && peakImpact > 0.1f,
            "Survey Bike clipped through hollow nurse log");
  }
}

void testBasaltArchPillarsAndSpanPassage(const Geography &geo, EcosystemQuery &query) {
  const auto region = jungle::Chart::regional();
  const auto patch = jungle::Chart::patch(region.at(1300., 2400.), .356);

  std::vector<jungle::Site> sites;
  jungle::gatherSites(geo, query, patch.up, 90., sites);
  const jungle::Site *archSite = nullptr;
  for (const auto &s : sites) {
    if (s.species == jungle::Arch) {
      archSite = &s;
      break;
    }
  }
  require(archSite != nullptr, "Missing basalt arch in jungle-canopy grove");

  const float sc = archSite->pose.scale;
  // 1. Cliff Runner ContactMesh: hits both left & right pillars, clean ray through span!
  {
    Axis n = normalized(archSite->pose.foot);
    double h = std::sqrt(inner(archSite->pose.foot, archSite->pose.foot)) - double(radius);
    runner_obstacles::Pose here{};
    here.up = n;
    here.east = normalized(wedge({0, 0, 1}, n));
    here.north = wedge(n, here.east);
    here.origin = n * (double(radius) + h);
    cliff_flight::ContactMesh mesh;
    runner_obstacles::build(mesh, here, V3{0, 0, 0}, geo, query, 28.f);

    auto toMeshPt = [&](Axis planetPt) {
      Axis delta = planetPt - here.origin;
      return V3{float(inner(delta, here.east)), float(inner(delta, here.up)),
                -float(inner(delta, here.north))};
    };
    const V3 backDir = unit(here.local(axis(archSite->pose.back)));

    // Left pillar hit
    V3 leftOrigin = toMeshPt(archSite->pose.point({-3.7f, 2.2f, -4.5f}));
    auto leftHit = runner_obstacles::raycastContactMesh(&mesh, leftOrigin, backDir, 9.f * sc);
    require(leftHit.found, "ContactMesh missed basalt arch LEFT pillar");

    // Right pillar hit
    V3 rightOrigin = toMeshPt(archSite->pose.point({3.6f, 2.2f, -4.5f}));
    auto rightHit = runner_obstacles::raycastContactMesh(&mesh, rightOrigin, backDir, 9.f * sc);
    require(rightHit.found, "ContactMesh missed basalt arch RIGHT pillar");

    // Center open span: MUST NOT HIT!
    V3 spanOrigin = toMeshPt(archSite->pose.point({0.f, 2.2f, -4.5f}));
    auto spanHit = runner_obstacles::raycastContactMesh(&mesh, spanOrigin, backDir, 9.f * sc);
    require(!spanHit.found, "ContactMesh falsely blocked clean passage under basalt arch span");
  }

  // 2. SolidObstacleField for Human & Survey Bike: pillars block, span allows clean passage!
  survey_bike::PlanetTangentFrame tf;
  tf.place(normalized(archSite->pose.foot), axis(archSite->pose.back));
  const auto originBasis = tf.tangentBasis({});
  SolidObstacleField field;
  // Emit the exact placed arch site (isolated from unrelated distant trunks along the span line).
  jungle::emitSiteObstacles(
      *archSite,
      [&](Axis pt) { return tangentLocal(tf, pt); },
      [&](V3 v) { return originBasis.toLocal(axis(v)); }, field);
  require(field.items.size() == 3, "Expected 2 arch pillars + 1 overhead lintel");

  const V3 base = tangentLocal(tf, archSite->pose.foot);
  const survey_bike::TerrainQueryFn flatTerrain = [&](float, float) {
    survey_bike::TerrainSample s{};
    s.height = base.y;
    s.normal = {0.f, 1.f, 0.f};
    s.grip = 0.9f;
    s.drag = 0.02f;
    return s;
  };
  const human_char::TerrainQueryFn flatHumanTerrain = [&](float, float) {
    human_char::TerrainSample s{};
    s.height = base.y;
    s.normal = {0.f, 1.f, 0.f};
    s.grip = 0.9f;
    return s;
  };

  // In tangent frame placed with forward = archSite->pose.back, left (+X) = -arch.right and +Z = +arch.back.
  const V3 archRight = unit(originBasis.toLocal(axis(archSite->pose.right())));
  const V3 archBack = unit(originBasis.toLocal(axis(archSite->pose.back)));
  const float passYaw = std::atan2(archBack.x, archBack.z);

  // 2a. Human walks cleanly through center span from -5m to +5m.
  {
    human_char::HumanState human;
    human.obstacles = &field;
    human.reset(base - archBack * 5.0f, passYaw);
    human_char::HumanInput walk;
    walk.moveForward = 1.f;
    for (int i = 0; i < 360; ++i)
      human.step(1.f / human_char::HumanState::simulationHz, walk, flatHumanTerrain);
    const float progress = dot(human.position - base, archBack);
    require(progress > 3.5f,
            "Human blocked under open basalt arch span (progress=" + std::to_string(progress) + ")");
  }

  // 2b. Human blocked by left and right pillars.
  for (float side : {-3.7f * sc, 3.6f * sc}) {
    human_char::HumanState human;
    human.obstacles = &field;
    V3 start = base + archRight * side - archBack * 4.5f;
    human.reset(start, passYaw);
    human_char::HumanInput walk;
    walk.moveForward = 1.f;
    for (int i = 0; i < 240; ++i)
      human.step(1.f / human_char::HumanState::simulationHz, walk, flatHumanTerrain);
    const float progress = dot(human.position - base, archBack);
    require(progress < -1.2f * sc,
            "Human walked through basalt arch pillar (side=" + std::to_string(side) +
                ", progress=" + std::to_string(progress) + ")");
  }

  // 2c. Survey Bike drives cleanly under arch span with zero impact.
  {
    survey_bike::BikeState bike;
    bike.obstacles = &field;
    bike.park(base - archBack * 7.5f, passYaw, flatTerrain);
    survey_bike::BikeInput drive;
    drive.throttle = 0.75f;
    float peakImpact = 0.f;
    for (int i = 0; i < 360; ++i) {
      bike.step(1.f / survey_bike::BikeState::simulationHz, drive, flatTerrain);
      peakImpact = std::max(peakImpact, bike.lastImpactGs);
    }
    const float progress = dot(bike.position - base, archBack);
    require(progress > 4.0f && peakImpact < 0.05f,
            "Survey Bike failed clean passage under basalt arch span (progress=" +
                std::to_string(progress) + ", impact=" + std::to_string(peakImpact) + ")");
  }

  // 2d. Survey Bike collides with left and right arch pillars.
  for (float side : {-3.7f * sc, 3.6f * sc}) {
    survey_bike::BikeState bike;
    bike.obstacles = &field;
    bike.park(base + archRight * side - archBack * 6.5f, passYaw, flatTerrain);
    survey_bike::BikeInput drive;
    drive.throttle = 0.85f;
    float peakImpact = 0.f;
    bool clippedPillar = false;
    for (int i = 0; i < 240; ++i) {
      bike.step(1.f / survey_bike::BikeState::simulationHz, drive, flatTerrain);
      peakImpact = std::max(peakImpact, bike.lastImpactGs);
      V3 rel = bike.position - (base + archRight * side);
      if (std::abs(dot(rel, archRight)) < 1.2f * sc && std::abs(dot(rel, archBack)) < 1.0f * sc)
        clippedPillar = true;
    }
    require(!clippedPillar && peakImpact > 0.1f,
            "Survey Bike failed to collide with basalt arch pillar (side=" +
                std::to_string(side) + ")");
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "Usage: jungle_collision_test <relief.pgm>");
    massif::load(argv[1]);
    watershed::Terrain land;
    land.bake();
    Geography geo(land);
    EcosystemQuery query(geo);

    testJungleFloorObstacles(geo, query);
    testBasaltArchPillarsAndSpanPassage(geo, query);
    std::cout << "Jungle collision test passed: Vault buttress trunks, hollow nurse logs, "
                 "basalt outcrops, basalt arch pillars + clean span passage verified for "
                 "Cliff Runner, Human, and Survey Bike\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "jungle_collision_test failed: " << e.what() << '\n';
    return 1;
  }
}
