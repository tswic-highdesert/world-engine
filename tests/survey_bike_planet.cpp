#include "bike_physics.hpp"
#include "human_physics.hpp"
#include "massif.hpp"
#include "planet_geography.hpp"
#include "world_seed_json.hpp"
#include "world_terrain.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace survey_bike;
constexpr float kTick = 1.f / BikeState::simulationHz;

#define CHECK(condition)                                                                          \
  do {                                                                                            \
    if (!(condition))                                                                             \
      throw std::runtime_error(std::string(#condition) + " at line " + std::to_string(__LINE__)); \
  } while (false)

float length3(V3 v) { return std::sqrt(dot(v, v)); }

double lengthD(planet::Axis a) { return std::sqrt(planet::inner(a, a)); }

bool finite3(V3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

void checkBikeFinite(const BikeState &bike) {
  CHECK(finite3(bike.position) && finite3(bike.velocity));
  CHECK(std::isfinite(bike.yaw) && std::isfinite(bike.pitch) && std::isfinite(bike.roll));
  CHECK(std::isfinite(bike.steerAngle) && std::isfinite(bike.parallelogramTiltRad) &&
        std::isfinite(bike.rearSwingarmPitch));
  for (const auto &w : bike.wheels) {
    CHECK(finite3(w.center) && finite3(w.contactPoint) && finite3(w.contactNormal));
    CHECK(std::isfinite(w.compression) && std::isfinite(w.compressionVel) && std::isfinite(w.groundLoadN));
    CHECK(w.compression >= 0.f && w.compression <= w.maxTravel + 1e-5f);
  }
}

struct PlanetCameraPose {
  planet::Axis eyeD{};
  V3 forward{};
  V3 up{};
  float fovDeg = 0.f;
};

PlanetCameraPose planetChasePose(const BikeState &bike, const PlanetTangentFrame &tangent,
                                 const TerrainQueryFn &terrain) {
  const V3 origin = bike.chassisOrigin();
  const auto body = bike.bodyBasis();
  V3 eye, forward, up;
  float fov = 0.f;
  bike.computeCamera(eye, forward, up, fov);
  if (bike.chaseCamera) {
    eye = eye + forward * .45f;
    eye.y = std::max(eye.y, detail::terrainAt(terrain, eye).height + .10f);
    forward = unit(origin + V3{0, .78f, 0} + body.forward * .14f - eye);
    up = unit(V3{0, 1, 0} - forward * forward.y);
  }
  const auto eyeBasis = tangent.tangentBasis(eye);
  PlanetCameraPose pose;
  pose.eyeD = eyeBasis.up * (double(planet::radius) + eye.y);
  pose.forward = unit(eyeBasis.toWorld(forward).render());
  const V3 right = unit(cross(pose.forward, eyeBasis.toWorld(up).render()));
  pose.up = unit(cross(right, pose.forward));
  pose.fovDeg = fov;
  return pose;
}

// Double-precision planetary terrain sampler matching PlanetGroundMode::sample.
TerrainSample samplePlanet(const planet::Geography &geo, const watershed::Terrain &localTerrain,
                           const PlanetTangentFrame &tangent, float x, float z) {
  auto floorAt = [&](planet::Axis dir) {
    if (dir.y >= .998) {
      const float lx = float(double(planet::radius) * dir.x / dir.y);
      const float lz = float(double(planet::radius) * dir.z / dir.y);
      if (std::max(std::abs(lx), std::abs(lz)) < 16000.f)
        return localTerrain.ground(lx, lz);
    }
    return geo.elevation(dir);
  };
  auto dirAt = [&](float px, float pz) { return tangent.toPlanet({px, 0, pz}).dir; };
  constexpr float step = .50f;
  const planet::Axis dir = dirAt(x, z);
  const float h = floorAt(dir);
  const float l = floorAt(dirAt(x - step, z)), r = floorAt(dirAt(x + step, z));
  const float b = floorAt(dirAt(x, z - step)), f = floorAt(dirAt(x, z + step));
  const V3 normal = unit({l - r, 2.f * step, b - f});
  const auto province = geo.sample(dir.render());
  const float slope = 1.f - normal.y;
  const float rock = std::clamp(.68f * province.belt + 4.f * slope, 0.f, 1.f);
  const float sand = province.dry * (1.f - rock);
  const float mud = std::clamp(.64f * province.wet * (1.f - rock), 0.f, 1.f);
  const float curvature = std::abs(l + r - 2.f * h) + std::abs(b + f - 2.f * h);
  const float grip = .96f + .13f * rock - .27f * sand - .35f * mud;
  const float drag = .03f + .16f * sand + .21f * mud + .05f * rock;
  const float roughness = std::clamp(.13f + .43f * rock + 1.3f * curvature - .08f * sand, 0.f, 1.f);
  const float depth = std::max(0.f, -h);
  return {h, normal, grip, drag, depth, roughness};
}

void rockStepsSandAndCrossSlopes() {
  // 1. Rock steps: uneven 8..15 cm ledges at riding speed.
  const TerrainQueryFn rockSteps = [](float x, float z) {
    float h = 0.f;
    if (z > 10.f)
      h += .08f;
    if (z > 18.f)
      h += .12f;
    if (z > 26.f)
      h += .14f;
    if (z > 34.f && z < 44.f && x > 0.f)
      h += .11f; // asymmetric rock slab under one front wheel, then flat recovery
    return TerrainSample{h, {0, 1, 0}, 1.05f, .04f, 0.f, .75f};
  };
  BikeState stepsBike;
  stepsBike.park({0, 0, 0}, 0.f, rockSteps);
  CHECK(stepsBike.groundedWheels == 3 && !stepsBike.tippedOver);
  BikeInput drive;
  drive.throttle = .85f;
  float peakTilt = 0.f;
  for (int i = 0; i < 600; ++i) {
    stepsBike.step(kTick, drive, rockSteps);
    checkBikeFinite(stepsBike);
    CHECK(!stepsBike.tippedOver);
    peakTilt = std::max(peakTilt, std::abs(stepsBike.parallelogramTiltRad));
  }
  CHECK(stepsBike.chassisOrigin().z > 36.f);
  CHECK(stepsBike.groundedWheels == 3 && peakTilt > .04f);

  // 2. Loose sand vs firm rock.
  const TerrainQueryFn looseSand = [](float, float) {
    return TerrainSample{0.f, {0, 1, 0}, .69f, .19f, 0.f, .15f};
  };
  const TerrainQueryFn firmRock = [](float, float) {
    return TerrainSample{0.f, {0, 1, 0}, 1.08f, .04f, 0.f, .45f};
  };
  BikeState sandBike, rockBike;
  sandBike.park({}, 0.f, looseSand);
  rockBike.park({}, 0.f, firmRock);
  BikeInput carve;
  carve.throttle = 1.f;
  carve.steer = .25f;
  for (int i = 0; i < 240; ++i) {
    sandBike.step(kTick, carve, looseSand);
    rockBike.step(kTick, carve, firmRock);
    checkBikeFinite(sandBike);
    CHECK(!sandBike.tippedOver && !rockBike.tippedOver);
  }
  CHECK(sandBike.groundedWheels == 3 && rockBike.groundedWheels == 3);
  CHECK(sandBike.speed > 7.f && sandBike.speed < rockBike.speed - .8f);

  // 3. Steep cross-slope (24 deg): park, ride, keep all 3 wheels planted!
  constexpr float crossGrade = .4452f; // tan(24 deg)
  const V3 crossNormal = unit({-crossGrade, 1.f, 0.f});
  const TerrainQueryFn crossSlope = [=](float x, float) {
    return TerrainSample{crossGrade * x, crossNormal, .98f, .05f, 0.f, .35f};
  };
  BikeState slopeBike;
  slopeBike.park({0, 0, 0}, 0.f, crossSlope);
  CHECK(slopeBike.groundedWheels == 3 && !slopeBike.tippedOver);
  CHECK(length3(slopeBike.velocity) < .01f);
  CHECK(slopeBike.parallelogramTiltRad > .25f);
  BikeInput traverse;
  traverse.throttle = .75f;
  int allThreeTicks = 0;
  for (int i = 0; i < 360; ++i) {
    traverse.steer = std::clamp(-slopeBike.yaw * 1.5f, -.45f, .45f);
    slopeBike.step(kTick, traverse, crossSlope);
    checkBikeFinite(slopeBike);
    CHECK(!slopeBike.tippedOver);
    if (slopeBike.groundedWheels == 3)
      ++allThreeTicks;
  }
  CHECK(allThreeTicks > 340);
  CHECK(slopeBike.speed > 7.f && std::abs(slopeBike.roll) < .32f);
  CHECK(slopeBike.parallelogramTiltRad > .10f);
  CHECK(std::abs(slopeBike.wheels[FrontLeft].compression - slopeBike.wheels[FrontRight].compression) < .03f);

  // 4. Steep uphill climb & downhill braking (22 deg grade).
  constexpr float hillGrade = .404f; // tan(22 deg)
  const TerrainQueryFn uphill = [=](float, float z) {
    return TerrainSample{hillGrade * z, unit({0, 1, -hillGrade}), 1.0f, .04f, 0.f, .30f};
  };
  BikeState climber;
  climber.park({0, 0, 0}, 0.f, uphill);
  CHECK(climber.groundedWheels == 3 && !climber.tippedOver);
  BikeInput climbIn;
  climbIn.throttle = 1.f;
  for (int i = 0; i < 360; ++i) {
    climber.step(kTick, climbIn, uphill);
    checkBikeFinite(climber);
    CHECK(!climber.tippedOver);
  }
  CHECK(climber.groundedWheels == 3 && climber.chassisOrigin().y > 4.5f && climber.speed > 7.f);

  const TerrainQueryFn downhill = [=](float, float z) {
    return TerrainSample{-hillGrade * z, unit({0, 1, hillGrade}), 1.0f, .04f, 0.f, .30f};
  };
  BikeState descender;
  descender.park({0, 0, 0}, 0.f, downhill);
  descender.velocity = {0, -12.f * std::sin(std::atan(hillGrade)), 12.f * std::cos(std::atan(hillGrade))};
  BikeInput brakeIn;
  brakeIn.brake = 1.f;
  for (int i = 0; i < 240; ++i) {
    descender.step(kTick, brakeIn, downhill);
    checkBikeFinite(descender);
    CHECK(!descender.tippedOver);
  }
  CHECK(descender.speed < 2.5f && descender.groundedWheels == 3);

  // 5. Tip-over and recovery on uneven rocky cross-slope.
  BikeState tipped = slopeBike;
  tipped.roll = 1.18f;
  for (int i = 0; i < 240; ++i) {
    tipped.step(kTick, {}, crossSlope);
    checkBikeFinite(tipped);
  }
  CHECK(tipped.tippedOver);
  BikeState resetRec = tipped;
  BikeInput resetIn;
  resetIn.reset = true;
  resetRec.step(kTick, resetIn, crossSlope);
  for (int i = 0; i < 90; ++i)
    resetRec.step(kTick, {}, crossSlope);
  CHECK(!resetRec.tippedOver && resetRec.groundedWheels == 3);
}

void mountRideDismountOnPlanet(const planet::Geography &geo, const watershed::Terrain &localTerrain) {
  // Spawn on sloped planetary foothills in the watershed.
  PlanetTangentFrame tangent;
  tangent.place(planet::normalized({-1276., double(planet::radius), -3000.}), {0, 0, 1});
  const TerrainQueryFn bikeTerrain = [&](float x, float z) {
    return samplePlanet(geo, localTerrain, tangent, x, z);
  };
  const human_char::TerrainQueryFn humanGround = [&](float x, float z) {
    const auto s = bikeTerrain(x, z);
    return human_char::TerrainSample{s.height, s.normal, s.grip, s.waterDepth,
                                     human_char::SurfaceKind::Grass};
  };

  human_char::HumanState human;
  BikeState bike;
  const V3 start{0, bikeTerrain(0, 0).height, 0};
  human.reset(start, 0.f);
  const V3 parkPos{1.6f, bikeTerrain(1.6f, 2.0f).height, 2.0f};
  bike.park(parkPos, 0.f, bikeTerrain);
  CHECK(bike.groundedWheels == 3 && !bike.tippedOver && length3(bike.velocity) < .01f);

  // Walk close to parked bike.
  for (int i = 0; i < 180; ++i) {
    const V3 delta = bike.chassisOrigin() - human.position;
    if (dot(delta, delta) <= 2.2f * 2.2f)
      break;
    human_char::HumanInput walk;
    const float targetYaw = std::atan2(delta.x, delta.z);
    walk.lookYawDelta = std::clamp(std::remainder(targetYaw - human.lookYaw, 2.f * pi), -2.f * kTick, 2.f * kTick);
    walk.moveForward = 1.f;
    human.step(kTick, walk, humanGround);
  }
  const V3 distBeforeMount = human.position - bike.chassisOrigin();
  CHECK(dot(distBeforeMount, distBeforeMount) <= 2.8f * 2.8f);

  auto seat = [&] { return bike.chassisOrigin() + bike.bodyBasis().toWorld({0, 1.04f, -.35f}); };
  // Mount bike.
  human.enterMountedBike(seat(), bike.yaw);
  CHECK(human.mode == human_char::LocomotionMode::MountedBike);

  // Ride across uneven planetary terrain for 3.5 seconds.
  BikeInput ride;
  ride.throttle = .88f;
  ride.steer = .14f;
  for (int i = 0; i < 420; ++i) {
    human.step(kTick, {}, humanGround, [&](V3 p) { return bikeTerrain(p.x, p.z).height; }, [&] {
      bike.step(kTick, ride, bikeTerrain);
      human.enterMountedBike(seat(), bike.yaw);
      human.velocity = bike.velocity;
    });
    checkBikeFinite(bike);
    CHECK(!bike.tippedOver);
  }
  CHECK(bike.speed > 7.f && bike.groundedWheels >= 2);
  // High-speed dismount guard must reject dismount while moving fast.
  auto canDismount = [&] {
    return human.mode == human_char::LocomotionMode::MountedBike &&
           (std::abs(bike.speed) < 4.5f || bike.tippedOver);
  };
  CHECK(!canDismount());

  // Brake to slow speed, then dismount & park on the sloped terrain.
  BikeInput slow;
  slow.brake = 1.f;
  slow.handbrake = true;
  for (int i = 0; i < 300 && !canDismount(); ++i) {
    human.step(kTick, {}, humanGround, [&](V3 p) { return bikeTerrain(p.x, p.z).height; }, [&] {
      bike.step(kTick, slow, bikeTerrain);
      human.enterMountedBike(seat(), bike.yaw);
      human.velocity = bike.velocity;
    });
  }
  CHECK(canDismount());
  const V3 dismount = bike.chassisOrigin() + bike.headingBasis().left * 1.15f;
  human.exitMountedBike({dismount.x, bikeTerrain(dismount.x, dismount.z).height, dismount.z}, bike.yaw);
  bike.park(bike.chassisOrigin(), bike.yaw, bikeTerrain);
  CHECK(human.mode == human_char::LocomotionMode::Grounded);
  CHECK(bike.groundedWheels == 3 && !bike.tippedOver && length3(bike.velocity) < .01f);
  CHECK(length3(human.position - bike.chassisOrigin()) > .95f);

  // Remount and confirm clean state transition back to riding.
  human.enterMountedBike(seat(), bike.yaw);
  CHECK(human.mode == human_char::LocomotionMode::MountedBike);
  for (int i = 0; i < 120; ++i) {
    human.step(kTick, {}, humanGround, [&](V3 p) { return bikeTerrain(p.x, p.z).height; }, [&] {
      bike.step(kTick, ride, bikeTerrain);
      human.enterMountedBike(seat(), bike.yaw);
      human.velocity = bike.velocity;
    });
  }
  CHECK(bike.speed > 3.f && !bike.tippedOver);
}

void sphericalFrameMultiKilometerTraverse() {
  PlanetTangentFrame tangent;
  tangent.place({0, 1, 0}, {0, 0, 1});
  constexpr float plateauHeight = 42.f;
  const TerrainQueryFn sphere = [&](float, float) {
    return TerrainSample{plateauHeight, {0, 1, 0}, 1.f, .02f, 0.f, .1f};
  };

  BikeState bike;
  bike.chaseCamera = true;
  bike.park({0, plateauHeight, 0}, 0.f, sphere);
  const planet::Axis startUp = tangent.toPlanet(bike.chassisOrigin()).dir;

  BikeInput cruise;
  cruise.throttle = 1.f;
  cruise.boost = true;
  int shifts = 0;
  double totalArc = 0.;
  planet::Axis prevDir = startUp;

  // Traverse > 6.5 km across the curved 600 km sphere (3+ origin shifts).
  for (int tick = 0; tick < 390 * BikeState::simulationHz; ++tick) {
    bike.step(kTick, cruise, sphere);
    if (std::hypot(bike.position.x, bike.position.z) > 2000.f) {
      const auto basis = tangent.tangentBasis(bike.position);
      tangent.place(basis.up, basis.forward);
      bike.shiftOrigin(bike.position.x, bike.position.z);
      ++shifts;
    }
    if (tick % 120 == 0) {
      checkBikeFinite(bike);
      CHECK(bike.groundedWheels == 3 && !bike.tippedOver);
      const V3 origin = bike.chassisOrigin();
      const auto basis = tangent.tangentBasis(origin);
      const planet::Axis worldPos = basis.up * (double(planet::radius) + origin.y);
      const planet::Axis worldUp = planet::normalized(worldPos);
      CHECK(lengthD(basis.up - worldUp) < 1e-12);
      const V3 chassisUpWorld = unit(basis.toWorld(bike.bodyBasis().up).render());
      CHECK(dot(chassisUpWorld, worldUp.render()) > .995f);

      const auto cam = planetChasePose(bike, tangent, sphere);
      const V3 camRadialUp = planet::normalized(cam.eyeD).render();
      const float expectedUpDot = std::sqrt(std::max(0.f, 1.f - std::pow(dot(cam.forward, camRadialUp), 2.f)));
      CHECK(std::abs(dot(cam.up, camRadialUp) - expectedUpDot) < 2e-4f);

      const double dAngle = std::acos(std::clamp(planet::inner(prevDir, basis.up), -1., 1.));
      totalArc += dAngle * double(planet::radius);
      prevDir = basis.up;
    }
  }
  const planet::Axis endUp = tangent.toPlanet(bike.chassisOrigin()).dir;
  const double totalCurvatureRad = std::acos(std::clamp(planet::inner(startUp, endUp), -1., 1.));
  CHECK(shifts >= 3);
  CHECK(totalArc > 6500.);
  CHECK(totalCurvatureRad > .010);
  CHECK(std::abs(bike.chassisOrigin().y - plateauHeight) < .05f);
}

void verifyTileCrossing(const char *label, const planet::Geography &geo,
                        const watershed::Terrain &localTerrain, planet::Axis startDir,
                        planet::Axis bearing, const std::function<bool(planet::Axis)> &crossedPred) {
  PlanetTangentFrame tangent;
  tangent.place(startDir, bearing);
  const TerrainQueryFn terrain = [&](float x, float z) {
    return samplePlanet(geo, localTerrain, tangent, x, z);
  };

  BikeState bike;
  bike.chaseCamera = true;
  bike.park({0, terrain(0, 0).height, 0}, 0.f, terrain);
  CHECK(bike.groundedWheels == 3 && !bike.tippedOver);

  BikeInput drive;
  drive.throttle = .95f;
  bool crossed = false;
  int crossingTick = -1, windowTicks = 0, groundedWindowTicks = 0;
  float maxSteerDelta = 0.f, maxCompDelta = 0.f;
  float maxCamFwdDelta = 0.f, maxCamUpDelta = 0.f, maxCamEyeStep = 0.f;

  float prevSteer = bike.steerAngle;
  std::array<float, 3> prevComp{bike.wheels[0].compression, bike.wheels[1].compression,
                                bike.wheels[2].compression};
  auto prevCam = planetChasePose(bike, tangent, terrain);

  for (int i = 0; i < 960; ++i) {
    bike.step(kTick, drive, terrain);
    checkBikeFinite(bike);
    CHECK(!bike.tippedOver);
    const auto cam = planetChasePose(bike, tangent, terrain);
    const auto dir = tangent.toPlanet(bike.chassisOrigin()).dir;
    const bool nowCrossed = crossedPred(dir);
    if (!crossed && nowCrossed) {
      crossed = true;
      crossingTick = i;
    }
    if (crossingTick >= 0 && std::abs(i - crossingTick) <= 10) {
      ++windowTicks;
      if (bike.groundedWheels >= 2)
        ++groundedWindowTicks;
      maxSteerDelta = std::max(maxSteerDelta, std::abs(bike.steerAngle - prevSteer));
      for (std::size_t w = 0; w < 3; ++w)
        maxCompDelta = std::max(maxCompDelta, std::abs(bike.wheels[w].compression - prevComp[w]));
      maxCamFwdDelta = std::max(maxCamFwdDelta, length3(cam.forward - prevCam.forward));
      maxCamUpDelta = std::max(maxCamUpDelta, length3(cam.up - prevCam.up));
      maxCamEyeStep = std::max(maxCamEyeStep, float(lengthD(cam.eyeD - prevCam.eyeD)));
    }
    prevSteer = bike.steerAngle;
    for (std::size_t w = 0; w < 3; ++w)
      prevComp[w] = bike.wheels[w].compression;
    prevCam = cam;
    if (crossingTick >= 0 && i > crossingTick + 30)
      break;
  }
  if (!crossed)
    throw std::runtime_error(std::string("Did not cross tile boundary: ") + label);
  CHECK(maxSteerDelta < .01f);
  CHECK(maxCompDelta < .03f);
  CHECK(maxCamFwdDelta < .02f);
  CHECK(maxCamUpDelta < .02f);
  CHECK(maxCamEyeStep < .35f);
  CHECK(windowTicks > 0 && groundedWindowTicks >= windowTicks - 2);
}

void terrainTileBoundaryContinuity(const planet::Geography &geo, const watershed::Terrain &localTerrain) {
  // A. Quadtree level-1 tile seam (u = 0 on face +Y) in Brackwater.
  verifyTileCrossing(
      "quadtree u=0 seam", geo, localTerrain,
      planet::normalized({-22., double(planet::radius), -2000.}), {1, 0, 0},
      [](planet::Axis d) { return d.x > 0.; });

  // B. 16 km watershed-to-globe transition (x = 16000 m on face +Y).
  verifyTileCrossing(
      "watershed 16 km seam", geo, localTerrain,
      planet::normalized({15978., double(planet::radius), -2000.}), {1, 0, 0},
      [](planet::Axis d) { return double(planet::radius) * d.x / d.y > 16000.; });

  // C. Cube-face boundary between face +Y (face 2) and face +Z (face 4) where d.y == d.z.
  // Scan along the 45-degree seam to pick a dry, rideable inland stretch.
  double bestU = 0.;
  bool foundDry = false;
  for (int i = -40; i <= 40; ++i) {
    const double u = i * .02;
    const planet::Axis seamDir = planet::normalized({u, 1., 1.});
    const float h = geo.elevation(seamDir);
    if (h > 30.f && h < 1200.f) {
      const planet::Axis ahead = planet::normalized({u, .9998, 1.0002});
      const planet::Axis behind = planet::normalized({u, 1.0002, .9998});
      const planet::Axis southCand = planet::normalized(
          planet::Axis{0., -1., 1.} - seamDir * planet::inner({0., -1., 1.}, seamDir));
      const double stepAng = 22. / double(planet::radius);
      const float hStart = geo.elevation(
          planet::normalized(seamDir * std::cos(stepAng) - southCand * std::sin(stepAng)));
      const float hEnd = geo.elevation(
          planet::normalized(seamDir * std::cos(stepAng) + southCand * std::sin(stepAng)));
      if (geo.elevation(ahead) > 25.f && geo.elevation(behind) > 25.f &&
          std::abs(geo.elevation(ahead) - geo.elevation(behind)) < 35.f &&
          std::abs(h - hStart) < 5.f && std::abs(hEnd - h) < 5.f) {
        bestU = u;
        foundDry = true;
        break;
      }
    }
  }
  CHECK(foundDry);
  const planet::Axis seamDir = planet::normalized({bestU, 1., 1.});
  const planet::Axis south = planet::normalized(planet::Axis{0., -1., 1.} -
                                                seamDir * planet::inner({0., -1., 1.}, seamDir));
  // Start 22 m north of the cube-face seam (still on face +Y: d.y > d.z).
  const double backAngle = 22. / double(planet::radius);
  const planet::Axis startDir = planet::normalized(seamDir * std::cos(backAngle) - south * std::sin(backAngle));
  CHECK(startDir.y > startDir.z);
  verifyTileCrossing(
      "cube-face +Y/+Z seam", geo, localTerrain, startDir, south,
      [](planet::Axis d) { return d.z > d.y; });
}

void floatingOriginShiftInvariance(const planet::Geography &geo, const watershed::Terrain &localTerrain) {
  // Twin-simulation exact invariance test: Bike A triggers a floating-origin
  // rebase at 2000 m while carving at speed on curved real planetary terrain;
  // Bike B stays on the unshifted chart. Compare in planet-centered 3D space.
  PlanetTangentFrame tangentA, tangentB;
  const planet::Axis originDir = planet::normalized({-1273.5, double(planet::radius), -5300.});
  tangentA.place(originDir, {0, 0, 1});
  tangentB.place(originDir, {0, 0, 1});

  const TerrainQueryFn terrainA = [&](float x, float z) {
    return samplePlanet(geo, localTerrain, tangentA, x, z);
  };
  const TerrainQueryFn terrainB = [&](float x, float z) {
    return samplePlanet(geo, localTerrain, tangentB, x, z);
  };

  BikeState bikeA, bikeB;
  bikeA.chaseCamera = true;
  bikeB.chaseCamera = true;
  const V3 start{0.f, terrainA(0.f, 1982.f).height, 1982.f};
  bikeA.park(start, 0.f, terrainA);
  bikeB.park(start, 0.f, terrainB);

  BikeInput carve;
  carve.throttle = .92f;
  carve.steer = .12f;

  bool shifted = false;
  int postShiftTicks = 0;
  float maxSteerDiff = 0.f, maxCompDiff = 0.f, maxLoadDiff = 0.f, maxTiltDiff = 0.f;
  double maxChassisPosDiff = 0., maxCamEyeDiff = 0.;
  float maxCamFwdDiff = 0.f, maxCamUpDiff = 0.f;

  for (int i = 0; i < 840 && postShiftTicks < 120; ++i) {
    bikeA.step(kTick, carve, terrainA);
    bikeB.step(kTick, carve, terrainB);
    if (!shifted && std::hypot(bikeA.position.x, bikeA.position.z) > 2000.f) {
      const auto basis = tangentA.tangentBasis(bikeA.position);
      tangentA.place(basis.up, basis.forward);
      bikeA.shiftOrigin(bikeA.position.x, bikeA.position.z);
      shifted = true;
    }
    if (shifted) {
      ++postShiftTicks;
      maxSteerDiff = std::max(maxSteerDiff, std::abs(bikeA.steerAngle - bikeB.steerAngle));
      maxTiltDiff = std::max(maxTiltDiff, std::abs(bikeA.parallelogramTiltRad - bikeB.parallelogramTiltRad));
      for (std::size_t w = 0; w < 3; ++w) {
        maxCompDiff = std::max(maxCompDiff, std::abs(bikeA.wheels[w].compression - bikeB.wheels[w].compression));
        maxLoadDiff = std::max(maxLoadDiff, std::abs(bikeA.wheels[w].groundLoadN - bikeB.wheels[w].groundLoadN));
      }
      const auto posA = tangentA.toPlanet(bikeA.chassisOrigin());
      const auto posB = tangentB.toPlanet(bikeB.chassisOrigin());
      const planet::Axis worldA = posA.dir * (double(planet::radius) + posA.altitude);
      const planet::Axis worldB = posB.dir * (double(planet::radius) + posB.altitude);
      maxChassisPosDiff = std::max(maxChassisPosDiff, lengthD(worldA - worldB));

      const auto camA = planetChasePose(bikeA, tangentA, terrainA);
      const auto camB = planetChasePose(bikeB, tangentB, terrainB);
      maxCamEyeDiff = std::max(maxCamEyeDiff, lengthD(camA.eyeD - camB.eyeD));
      maxCamFwdDiff = std::max(maxCamFwdDiff, length3(camA.forward - camB.forward));
      maxCamUpDiff = std::max(maxCamUpDiff, length3(camA.up - camB.up));
    }
  }
  CHECK(shifted && postShiftTicks == 120);
  CHECK(maxSteerDiff < 1e-4f);
  CHECK(maxCompDiff < 1e-3f);
  CHECK(maxLoadDiff < 5.f);
  CHECK(maxTiltDiff < 2e-4f);
  CHECK(maxChassisPosDiff < .005);
  CHECK(maxCamEyeDiff < .005);
  CHECK(maxCamFwdDiff < 5e-4f);
  CHECK(maxCamUpDiff < 5e-4f);

  // Also verify HumanState + BikeState mounted origin shift invariance.
  const human_char::TerrainQueryFn humanGroundA = [&](float x, float z) {
    const auto s = terrainA(x, z);
    return human_char::TerrainSample{s.height, s.normal, s.grip, s.waterDepth,
                                     human_char::SurfaceKind::Grass};
  };
  human_char::HumanState rider;
  const V3 seatPos = bikeA.chassisOrigin() + bikeA.bodyBasis().toWorld({0, 1.04f, -.35f});
  rider.reset(seatPos, bikeA.yaw);
  rider.enterMountedBike(seatPos, bikeA.yaw);
  for (int i = 0; i < 30; ++i) {
    rider.step(kTick, {}, humanGroundA, [&](V3 p) { return terrainA(p.x, p.z).height; }, [&] {
      bikeA.step(kTick, carve, terrainA);
      const V3 s = bikeA.chassisOrigin() + bikeA.bodyBasis().toWorld({0, 1.04f, -.35f});
      rider.enterMountedBike(s, bikeA.yaw);
      rider.velocity = bikeA.velocity;
    });
  }
  V3 eyeBefore, fwdBefore, upBefore;
  float fovBefore = 0.f;
  rider.computeRenderCamera(eyeBefore, fwdBefore, upBefore, fovBefore);
  const auto eyeWorldBefore = tangentA.toPlanet(eyeBefore);
  const planet::Axis eyeDBefore = eyeWorldBefore.dir * (double(planet::radius) + eyeWorldBefore.altitude);

  const V3 p = rider.position;
  const auto basisShift = tangentA.tangentBasis(p);
  const auto parkedBike = tangentA.toPlanet(bikeA.position);
  tangentA.place(basisShift.up, basisShift.forward);
  rider.shiftOrigin(p.x, p.z);
  const V3 bikeOffset = bikeA.position - tangentA.toLocal(parkedBike);
  bikeA.shiftOrigin(bikeOffset.x, bikeOffset.z);

  V3 eyeAfter, fwdAfter, upAfter;
  float fovAfter = 0.f;
  rider.computeRenderCamera(eyeAfter, fwdAfter, upAfter, fovAfter);
  const auto eyeWorldAfter = tangentA.toPlanet(eyeAfter);
  const planet::Axis eyeDAfter = eyeWorldAfter.dir * (double(planet::radius) + eyeWorldAfter.altitude);
  CHECK(lengthD(eyeDAfter - eyeDBefore) < .002);
  CHECK(std::abs(fovAfter - fovBefore) < 1e-5f);
}

void highGravitySuspensionScaling() {
  // Verify heavy-world gravity (36 m/s^2) prevents excessive bottom-out sag
  // while supporting exact world weight and absorbing bumps cleanly.
  BikeState bike;
  for (int i = 0; i < 600; ++i)
    bike.step(kTick, {});
  checkBikeFinite(bike);
  CHECK(bike.groundedWheels == 3 && !bike.tippedOver);
  float totalLoad = 0.f;
  for (const auto &w : bike.wheels)
    totalLoad += w.groundLoadN;
  CHECK(std::abs(totalLoad / planet::world.gravity - 244.f) < 1.f);
  CHECK(bike.wheels[FrontLeft].compression < .08f);
  CHECK(bike.wheels[FrontRight].compression < .08f);
  CHECK(bike.wheels[Rear].compression < .14f);

  // Ride over a 10 cm rock ledge under 36 m/s^2 gravity without tipping or bottom-out lockup.
  const TerrainQueryFn ledge = [](float, float z) {
    return TerrainSample{z > 6.f ? .10f : 0.f, {0, 1, 0}, 1.f, .04f, 0.f, .6f};
  };
  BikeInput drive;
  drive.throttle = .8f;
  for (int i = 0; i < 240; ++i) {
    bike.step(kTick, drive, ledge);
    checkBikeFinite(bike);
    CHECK(!bike.tippedOver);
  }
  CHECK(bike.chassisOrigin().z > 7.f && bike.groundedWheels == 3);
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc >= 2 && std::string(argv[1]) == "--high-gravity") {
      planet::WorldSeed heavy = planet::WorldSeed::canonical();
      heavy.surfaceGravity = 36.0;
      planet::SelectedWorld::lock(heavy);
      highGravitySuspensionScaling();
      std::cout << "PASS  high-gravity suspension sag scaling (36 m/s^2)\n";
      return EXIT_SUCCESS;
    }
    CHECK(argc >= 2);
    massif::load(argv[1]);
    watershed::Terrain localTerrain;
    localTerrain.bake();
    planet::Geography geo(localTerrain);

    struct Test {
      const char *name;
      std::function<void()> run;
    };
    const std::vector<Test> tests = {
        {"rock steps, loose sand, steep cross-slopes and recovery", rockStepsSandAndCrossSlopes},
        {"mount, ride, dismount and park on planetary terrain",
         [&] { mountRideDismountOnPlanet(geo, localTerrain); }},
        {"multi-kilometer spherical surface frame alignment", sphericalFrameMultiKilometerTraverse},
        {"terrain tile, watershed and cube-face seam continuity",
         [&] { terrainTileBoundaryContinuity(geo, localTerrain); }},
        {"floating-origin shift invariance (twin simulation + mounted)",
         [&] { floatingOriginShiftInvariance(geo, localTerrain); }},
    };

    int failed = 0;
    for (const auto &test : tests) {
      try {
        test.run();
        std::cout << "PASS  " << test.name << '\n';
      } catch (const std::exception &e) {
        ++failed;
        std::cerr << "FAIL  " << test.name << ": " << e.what() << '\n';
      }
    }
    std::cout << tests.size() - std::size_t(failed) << '/' << tests.size() << " tests passed\n";
    return failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
  } catch (const std::exception &e) {
    std::cerr << "FATAL " << e.what() << '\n';
    return EXIT_FAILURE;
  }
}
