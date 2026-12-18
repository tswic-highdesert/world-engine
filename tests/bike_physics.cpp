#include "bike_audio.hpp"
#include "bike_physics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace survey_bike;
constexpr float tick = 1.f / BikeState::simulationHz;

#define CHECK(condition)                                                                          \
  do {                                                                                            \
    if (!(condition))                                                                             \
      throw std::runtime_error(std::string(#condition) + " at line " + std::to_string(__LINE__));   \
  } while (false)

float magnitude(V3 v) {
  return std::sqrt(dot(v, v));
}

bool near(V3 a, V3 b, float tolerance = .0001f) {
  return magnitude(a - b) < tolerance;
}

bool finite(V3 v) {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

void advance(BikeState &bike, int ticks, const BikeInput &input = {}, const TerrainQueryFn &terrain = {}) {
  for (int i = 0; i < ticks; ++i)
    bike.step(tick, input, terrain);
}

void checkFinite(const BikeState &bike) {
  CHECK(finite(bike.position));
  CHECK(finite(bike.velocity));
  CHECK(std::isfinite(bike.roll) && std::isfinite(bike.pitch) && std::isfinite(bike.yaw));
  CHECK(std::isfinite(bike.lastImpactGs) && std::isfinite(bike.impactImpulse));
  for (const auto &wheel : bike.wheels) {
    CHECK(finite(wheel.center) && finite(wheel.contactPoint) && finite(wheel.contactNormal));
    CHECK(std::isfinite(wheel.compressionVel) && std::isfinite(wheel.wheelSpinRad));
    CHECK(std::isfinite(wheel.slipRatio) && std::isfinite(wheel.groundLoadN));
    CHECK(wheel.compression >= 0.f && wheel.compression <= wheel.maxTravel);
  }
}

void staticRest() {
  BikeState bike;
  bike.reset({0, .09f, 0});
  advance(bike, 600);
  const V3 settled = bike.chassisOrigin();
  const auto settledWheels = bike.wheels;
  advance(bike, 600);
  CHECK(bike.groundedWheels == 3);
  CHECK(near(settled, {}, .004f));
  CHECK(near(bike.chassisOrigin(), settled));
  CHECK(magnitude(bike.velocity) < .0001f);
  CHECK(std::abs(bike.roll) < .0001f && std::abs(bike.pitch) < .0001f);
  for (std::size_t i = 0; i < bike.wheels.size(); ++i) {
    const auto &wheel = bike.wheels[i];
    CHECK(wheel.grounded && wheel.groundLoadN > 100.f);
    CHECK(std::abs(wheel.compressionVel) < .0001f);
    CHECK(std::abs(wheel.wheelSpinRad - settledWheels[i].wheelSpinRad) < .001f);
    CHECK(std::abs(wheel.angularSpeed) < .0001f);
  }
  CHECK(bike.wheels[Rear].groundLoadN > bike.wheels[FrontLeft].groundLoadN);
  checkFinite(bike);
}

void unevenLedge() {
  BikeState bike;
  advance(bike, 120);
  const TerrainQueryFn ledge = [](float x, float z) {
    TerrainSample terrain;
    if (x > .11f && z > .25f) {
      terrain.height = .115f;
      terrain.roughness = .8f;
    }
    return terrain;
  };
  bike.step(tick, {}, ledge);
  CHECK(bike.wheels[FrontLeft].compression > bike.wheels[FrontRight].compression + .10f);
  CHECK(bike.wheels[FrontLeft].compressionVel > 5.f);
  CHECK(bike.wheels[FrontLeft].groundLoadN > bike.wheels[FrontRight].groundLoadN);
  CHECK(bike.parallelogramTiltRad > .10f);
  CHECK(bike.rollRate > 0.f);
  advance(bike, 35, {}, ledge);
  CHECK(bike.roll > .03f);
  CHECK(!bike.tippedOver);
  checkFinite(bike);
}

void propulsionAndBrakes() {
  BikeState normal, boosted;
  BikeInput throttle;
  throttle.throttle = 1.f;
  advance(normal, 30, throttle);
  CHECK(normal.speed > 1.3f);
  CHECK(normal.wheels[Rear].compression > .12f);
  CHECK(normal.wheels[FrontLeft].compression < .035f);
  advance(normal, 810, throttle);
  CHECK(normal.speed > 17.f && normal.speed < 18.3f);

  BikeInput boost = throttle;
  boost.boost = true;
  advance(boosted, 840, boost);
  CHECK(boosted.speed > 22.5f && boosted.speed < 24.5f);
  CHECK(boosted.speed > normal.speed + 5.f);
  CHECK(boosted.boostCharge < .60f && boosted.boostCharge > .35f);
  const float charge = boosted.boostCharge;
  const float speed = boosted.speed;
  advance(boosted, 120);
  CHECK(boosted.speed < speed - 1.8f);
  CHECK(boosted.boostCharge > charge);
  CHECK(boosted.pitch < 0.f);

  BikeInput brake;
  brake.brake = 1.f;
  advance(boosted, 8, brake);
  CHECK(boosted.wheels[FrontLeft].compression > .065f);
  CHECK(!boosted.reversing);
  advance(boosted, 600, brake);
  CHECK(boosted.reversing && boosted.speed < -4.4f && boosted.speed > -5.4f);
  CHECK(!boosted.tippedOver);
  advance(boosted, 15, throttle);
  CHECK(!boosted.reversing);
  checkFinite(boosted);

  BikeState grade, slippery;
  const auto slope = [](float grip) -> TerrainQueryFn {
    return [grip](float, float z) {
      return TerrainSample{.22f * z, unit({0, 1, -.22f}), grip, 0.f, 0.f, 0.f};
    };
  };
  advance(grade, 240, throttle, slope(1.f));
  advance(slippery, 240, throttle, slope(.50f));
  CHECK(grade.chassisOrigin().y > 1.4f);
  CHECK(grade.speed > 8.f && slippery.speed < grade.speed - 2.f);
  CHECK(slippery.wheels[Rear].slipRatio > .75f);
}

void wheelieAndHop() {
  BikeInput input;
  input.throttle = 1.f;
  input.hopWheelie = true;
  BikeState wheelie;
  bool frontOff = false;
  for (int i = 0; i < 60; ++i) {
    wheelie.step(tick, input);
    if (!wheelie.wheels[FrontLeft].grounded && !wheelie.wheels[FrontRight].grounded) {
      CHECK(wheelie.wheels[Rear].grounded && wheelie.pitch > .05f);
      frontOff = true;
    }
  }
  CHECK(frontOff);
  input.hopWheelie = false;
  advance(wheelie, 100, input);
  CHECK(wheelie.groundedWheels == 3);
  CHECK(!wheelie.tippedOver);

  BikeState hopping;
  advance(hopping, 240, input);
  const float rearSag = hopping.wheels[Rear].compression;
  input.hopWheelie = true;
  // A tap between two ticks must still queue a preload.
  hopping.step(tick * .25f, input);
  input.hopWheelie = false;
  hopping.step(tick * .75f, input);
  bool crouched = false;
  int airborne = 0;
  float peak = 0.f, peakImpulse = 0.f, peakGs = 0.f;
  std::array<float, 3> landingCompression{};
  for (int i = 0; i < 170; ++i) {
    hopping.step(tick, input);
    if (!airborne)
      crouched |= hopping.wheels[Rear].compression > rearSag + .015f;
    if (!hopping.groundedWheels)
      ++airborne;
    if (airborne && hopping.groundedWheels)
      for (std::size_t wheel = 0; wheel < hopping.wheels.size(); ++wheel)
        landingCompression[wheel] = std::max(landingCompression[wheel], hopping.wheels[wheel].compression);
    peak = std::max(peak, hopping.chassisOrigin().y);
    peakImpulse = std::max(peakImpulse, hopping.impactImpulse);
    peakGs = std::max(peakGs, hopping.lastImpactGs);
    checkFinite(hopping);
  }
  CHECK(crouched && airborne >= 5 && peak > .15f);
  CHECK(hopping.groundedWheels == 3 && !hopping.tippedOver);
  CHECK(hopping.impactSequence > 0 && peakImpulse > 100.f && peakGs > 1.15f);
  for (float compression : landingCompression)
    CHECK(compression > .045f);
}

void wading() {
  BikeInput throttle;
  throttle.throttle = 1.f;
  BikeState entry;
  advance(entry, 240, throttle);
  const auto wade = [&](float depth) {
    BikeState bike = entry;
    advance(bike, 300, throttle, [depth](float, float) {
      return TerrainSample{0.f, {0, 1, 0}, 1.f, 0.f, depth, .2f};
    });
    return bike;
  };

  const BikeState dry = wade(0.f), film = wade(.04f), shallow = wade(.24f), deep = wade(.65f);
  CHECK(std::abs(dry.speed - film.speed) < .001f && film.splashIntensity == 0.f);
  CHECK(shallow.speed < dry.speed - 3.f && deep.speed < shallow.speed - 4.f);
  CHECK(shallow.splashIntensity > .15f && deep.splashIntensity > shallow.splashIntensity);
  CHECK(std::abs(deep.waterDepth - .65f) < .01f);
  CHECK(deep.groundedWheels == 3);
  checkFinite(deep);
}

struct Camera {
  V3 eye, forward, up;
  float fov = 0.f;
};

Camera camera(const BikeState &bike) {
  Camera c;
  bike.computeCamera(c.eye, c.forward, c.up, c.fov);
  CHECK(finite(c.eye) && finite(c.forward) && finite(c.up));
  CHECK(std::abs(magnitude(c.forward) - 1.f) < .0001f);
  CHECK(std::abs(magnitude(c.up) - 1.f) < .0001f);
  CHECK(std::abs(dot(c.up, c.forward)) < .0001f);
  return c;
}

void riderCameras() {
  BikeState bike;
  const Camera seated = camera(bike);
  CHECK(!bike.chaseCamera && seated.eye.y > 1.35f && seated.eye.y < 1.41f);
  CHECK(seated.forward.z > .98f);
  BikeInput look;
  look.lookYawDelta = 1.f;
  look.lookPitchDelta = .35f;
  bike.step(tick * .25f, look);
  const Camera turned = camera(bike);
  CHECK(turned.forward.x > .75f && turned.forward.y > .18f);
  CHECK(near(turned.eye, seated.eye));
  look.lookYawDelta = 15.f;
  look.lookPitchDelta = -12.f;
  bike.step(0.f, look);
  const Camera clamped = camera(bike);
  CHECK(clamped.forward.z < -.18f && clamped.forward.y < -.64f);

  BikeInput toggle;
  toggle.toggleCamera = true;
  advance(bike, 1, toggle);
  CHECK(bike.chaseCamera);
  CHECK(magnitude(camera(bike).eye - seated.eye) > 2.5f);
  advance(bike, 90, toggle);
  CHECK(bike.chaseCamera);
  CHECK(magnitude(camera(bike).eye - seated.eye) > 2.5f);
  bike.step(tick, {});
  bike.step(tick, toggle);
  CHECK(!bike.chaseCamera);
  CHECK(near(camera(bike).eye, seated.eye));

  BikeState bump;
  bump.reset({0, .36f, 0});
  float motion = 0.f;
  for (int i = 0; i < 85; ++i) {
    bump.step(tick, {});
    const auto c = camera(bump);
    const V3 localEye = bump.bodyBasis().toLocal(c.eye - bump.chassisOrigin());
    motion = std::max(motion, std::abs(localEye.y - 1.38f));
  }
  CHECK(motion > .035f && bump.impactSequence > 0);

  BikeState accelerating;
  accelerating.step(0.f, look);
  BikeInput boost;
  boost.throttle = 1.f;
  boost.boost = true;
  advance(accelerating, 26, boost);
  const Camera pushing = camera(accelerating);
  const V3 helmet = accelerating.bodyBasis().toLocal(pushing.eye - accelerating.chassisOrigin());
  CHECK(helmet.z < -.21f && pushing.fov > seated.fov + 1.f);
  advance(accelerating, 600, boost);
  CHECK(dot(camera(accelerating).forward, accelerating.bodyBasis().forward) > .94f);

  accelerating.roll = .30f;
  const auto banked = camera(accelerating);
  CHECK(std::abs(banked.up.x) > .06f && std::abs(banked.up.x) < .19f);
}

V3 matrixOffset(const Matrix &m) {
  return {m.e[12], m.e[13], m.e[14]};
}

V3 matrixX(const Matrix &m) {
  return {m.e[0], m.e[1], m.e[2]};
}

V3 transformPoint(const Matrix &m, V3 p) {
  return {m.e[0] * p.x + m.e[4] * p.y + m.e[8] * p.z + m.e[12],
          m.e[1] * p.x + m.e[5] * p.y + m.e[9] * p.z + m.e[13],
          m.e[2] * p.x + m.e[6] * p.y + m.e[10] * p.z + m.e[14]};
}

void partArticulation() {
  pbr_asset::Package pkg;
  pkg.parts = {
      {"Chassis", -1, {}},
      {"Steering", 0, {0, .78f, .46f}},
      {"ParallelogramUpper", 1, {0, .54f, .66f}},
      {"ParallelogramLower", 1, {0, .43f, .66f}},
      {"FrontCarrierL", 2, {.40f, .40f, .65f}},
      {"FrontWheelL", 4, {.40f, .30f, .65f}},
      {"FrontCarrierR", 3, {-.40f, .40f, .65f}},
      {"FrontWheelR", 6, {-.40f, .30f, .65f}},
      {"RearSwingarm", 0, {.02f, .48f, -.14f}},
      {"RearWheel", 8, {0, .32f, -.68f}},
      {"SamplePack", 0, {0, .79f, -.58f}},
      {"SteeringTrim", 1, {0, .70f, .50f}},
  };
  pkg.parts[1].boundsHigh.y = .66f;
  BikeState bike;
  const pbr_asset::Package empty;
  CHECK(!bike.configureRig(empty));
  CHECK(bike.computePartOverrides(empty).empty());
  CHECK(bike.configureRig(pkg));
  bike.reset({3, .04f, -1.f}, .4f);
  CHECK(camera(bike).eye.y > 1.58f);

  BikeInput in;
  in.throttle = .38f;
  in.steer = .65f;
  const auto rough = [](float x, float) {
    return TerrainSample{x > 3.1f ? .075f : 0.f, {0, 1, 0}, 1.f, 0.f, 0.f, .6f};
  };
  advance(bike, 19, in, rough);
  const auto overrides = bike.computePartOverrides(pkg);
  const auto evaluated = pkg.evaluateParts(&overrides);
  CHECK(overrides.size() == pkg.parts.size());
  for (const Matrix &m : evaluated) {
    CHECK(std::all_of(m.e.begin(), m.e.end(), [](float v) { return std::isfinite(v); }));
    CHECK(std::abs(magnitude(matrixX(m)) - 1.f) < .0001f);
  }
  CHECK(overrides[0].e == pbr_asset::identityMatrix().e);
  CHECK(overrides[11].e == pbr_asset::identityMatrix().e);
  CHECK(std::abs(bike.parallelogramTiltRad) > .018f);
  CHECK(std::abs(overrides[2].e[1]) > .018f && overrides[2].e == overrides[3].e);
  CHECK(std::abs(overrides[8].e[6]) > .002f);
  CHECK(std::abs(overrides[10].e[1]) + std::abs(overrides[10].e[6]) > .001f);
  CHECK(std::abs(overrides[5].e[6]) > .015f && std::abs(overrides[7].e[6]) > .015f);
  CHECK(overrides[1].e[8] > 0.f && overrides[1].e[4] > 0.f);
  CHECK(near(matrixX(evaluated[5]), matrixX(evaluated[7])));
  CHECK(near(matrixX(evaluated[1]), matrixX(evaluated[5])));

  const Matrix chassis = bike.chassisMatrix();
  CHECK(near(transformPoint(chassis, matrixOffset(evaluated[5])), bike.wheels[FrontLeft].center));
  CHECK(near(transformPoint(chassis, matrixOffset(evaluated[7])), bike.wheels[FrontRight].center));
  CHECK(near(transformPoint(chassis, matrixOffset(evaluated[9])), bike.wheels[Rear].center));

  pbr_asset::Package compact;
  compact.parts = {pkg.parts[0], pkg.parts[1], pkg.parts[5]};
  compact.parts[2].parentIndex = 1;
  const auto compactOverrides = bike.computePartOverrides(compact);
  const auto compactPose = compact.evaluateParts(&compactOverrides);
  CHECK(near(matrixOffset(compactPose[2]), matrixOffset(evaluated[5])));
}

void fixedStepAndPlanet() {
  BikeState fast, wide, clamped;
  BikeInput in;
  in.throttle = .68f;
  in.steer = .22f;
  in.leanBias = .18f;
  advance(fast, 600, in);
  for (int i = 0; i < 150; ++i)
    wide.step(1.f / 30.f, in);
  for (int i = 0; i < 100; ++i)
    clamped.step(.39f, in);
  CHECK(near(fast.position, wide.position, .0001f));
  CHECK(near(fast.position, clamped.position, .0001f));
  CHECK(std::abs(fast.roll - wide.roll) < .00001f);
  CHECK(!fast.tippedOver && fast.roll < -.10f && fast.yaw > .30f);

  PlanetTangentFrame frame;
  frame.place({0, 1, 0}, {0, 1, 0});
  const V3 local{823.7f, 68.74f, -1147.3f};
  const PlanetPosition point = frame.toPlanet(local);
  const PlanetBasis basis = frame.tangentBasis(local);
  CHECK(near(local, frame.toLocal(point), .0002f));
  CHECK(std::abs(planet::inner(point.dir, point.dir) - 1.) < 1e-12);
  CHECK(std::abs(planet::inner(basis.forward, point.dir)) < 1e-12);
  CHECK(near(basis.toLocal(basis.toWorld(fast.bodyBasis().forward)), fast.bodyBasis().forward));
  CHECK(near(planet::wedge(basis.left, basis.up).render(), basis.forward.render()));

  BikeState spherical;
  spherical.reset(local);
  const float latitudeHeight = local.y;
  const auto terrain = [&](float x, float z) {
    const auto p = frame.toPlanet({x, 0, z});
    const auto tangent = frame.tangentBasis({x, 0, z});
    return TerrainSample{latitudeHeight, tangent.toLocal(p.dir), 1.f, 0.f, 0.f, 0.f};
  };
  advance(spherical, 60, {}, terrain);
  CHECK(spherical.groundedWheels == 3);
  CHECK(near(spherical.chassisOrigin(), local, .0002f));
}

void tipAndRecover() {
  BikeState bike;
  bike.roll = 1.15f;
  advance(bike, 360);
  CHECK(bike.tippedOver);
  CHECK(bike.position.y > .1f && bike.position.y < 1.1f);
  CHECK(magnitude(bike.velocity) < .6f);
  checkFinite(bike);
  BikeState nudged = bike;
  BikeInput nudge;
  nudge.steer = std::copysign(1.f, nudged.roll);
  for (int i = 0; i < 120 && nudged.tippedOver; ++i)
    nudged.step(tick, nudge);
  advance(nudged, 100);
  CHECK(!nudged.tippedOver && nudged.groundedWheels == 3);
  BikeInput reset;
  reset.reset = true;
  advance(bike, 160, reset);
  CHECK(!bike.tippedOver && bike.groundedWheels == 3);
  CHECK(std::abs(bike.roll) < .002f && std::abs(bike.pitch) < .002f);
  checkFinite(bike);
}

float rms(const std::vector<float> &samples) {
  double power = 0.;
  for (float sample : samples) {
    CHECK(std::isfinite(sample) && std::abs(sample) <= .95f);
    power += sample * sample;
  }
  return float(std::sqrt(power / double(samples.size())));
}

void audioSynthesis() {
  static_assert(BikeAudioState::sampleRate == 48000 && BikeAudioState::channels == 2);
  BikeState bike;
  BikeInput drive;
  drive.throttle = 1.f;
  drive.boost = true;
  advance(bike, 480, drive);
  const BikeAudioTelemetry boost = bike.audioTelemetry();
  CHECK(boost.wheelRpm[2] > 450.f && boost.speed > 22.f && boost.boost == 1.f);

  BikeAudioTelemetry wet = boost;
  wet.waterDepth = .62f;
  wet.roughness = .76f;
  wet.splashIntensity = .92f;
  wet.slipRatio = {.17f, .49f, .79f};
  BikeAudioTelemetry impact = wet;
  impact.compressionVel = {2.2f, 2.8f, 2.3f};
  impact.impactImpulse = 730.f;
  impact.impactSequence = 1;

  constexpr int frames = BikeAudioState::sampleRate;
  std::vector<float> buffer(2 * frames);
  BikeAudioState audio;
  audio.synthesize(buffer.data(), frames, {});
  const float idle = rms(buffer);
  audio.synthesize(buffer.data(), frames, boost);
  const float driving = rms(buffer);
  audio.synthesize(buffer.data(), frames, wet);
  const float wading = rms(buffer);
  CHECK(idle > .001f && driving > 6.f * idle && wading > 1.25f * driving);
  const float boundary = buffer[buffer.size() - 2];
  audio.synthesize(buffer.data(), frames, impact);
  CHECK(rms(buffer) > wading);
  CHECK(std::abs(buffer.front() - boundary) < .20f);
  std::size_t different = 0;
  for (std::size_t i = 0; i < buffer.size(); i += 2)
    different += buffer[i] != buffer[i + 1];
  CHECK(different > std::size_t(frames) * 9 / 10);

  BikeAudioState once, split;
  std::vector<float> byBlock(2 * frames), inChunks(2 * frames);
  once.synthesize(byBlock.data(), frames, impact);
  for (int done = 0; done < frames;) {
    const int count = std::min(193, frames - done);
    split.synthesize(inChunks.data() + 2 * done, count, impact);
    done += count;
  }
  CHECK(byBlock == inChunks);

  BikeAudioTelemetry bad = wet;
  bad.speed = std::numeric_limits<float>::infinity();
  bad.throttle = std::numeric_limits<float>::quiet_NaN();
  bad.wheelRpm[0] = bad.throttle;
  split.synthesize(inChunks.data(), frames, bad);
  CHECK(rms(inChunks) > .001f);
}

} // namespace

int main() {
  struct Test {
    const char *name;
    void (*run)();
  };
  const Test tests[] = {
      {"static rest equilibrium", staticRest},
      {"single-wheel rock ledge", unevenLedge},
      {"propulsion, braking and slope grip", propulsionAndBrakes},
      {"wheelie, preloaded hop and landing", wheelieAndHop},
      {"water wading", wading},
      {"first-person rider and chase cameras", riderCameras},
      {"eleven rig parts and pivot hierarchy", partArticulation},
      {"fixed timestep, carving and spherical terrain", fixedStepAndPlanet},
      {"soft tip-over and recovery", tipAndRecover},
      {"48 kHz procedural stereo audio", audioSynthesis},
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
  std::cout << std::size(tests) - std::size_t(failed) << '/' << std::size(tests) << " tests passed\n";
  return failed == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
