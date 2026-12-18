#pragma once
#include "world_seed.hpp"

#include "bike_audio.hpp"
#include "ground_obstacles.hpp"
#include "pbr_asset.hpp"
#include "planet_frame.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace survey_bike {

inline constexpr float pi = 3.14159265359f;
inline const float &gravity = planet::world.gravity;
inline constexpr int FrontLeft = 0, FrontRight = 1, Rear = 2;

struct TerrainSample {
  float height = 0.f;
  V3 normal{0, 1, 0};
  float grip = 1.f;
  float drag = 0.f;
  float waterDepth = 0.f;
  float roughness = 0.f;
  float ceiling = 1e9f; // finite overhead soffit altitude under tunnels/overhangs
};

// Sample the surface below (x, z) in metres. Height and normal use the
// simulation's Y-up frame. Drag is additional rolling resistance, from 0 to 1.
using TerrainQueryFn = std::function<TerrainSample(float x, float z)>;

struct BikeInput {
  float throttle = 0.f, brake = 0.f;
  float steer = 0.f, leanBias = 0.f; // -1 right, +1 left
  bool boost = false, hopWheelie = false, handbrake = false;
  float lookYawDelta = 0.f, lookPitchDelta = 0.f; // radians, positive left/up
  bool toggleCamera = false, reset = false;
};

struct WheelState {
  float restLength = .24f, maxTravel = .20f; // metres
  float compression = 0.f, compressionVel = 0.f;
  bool grounded = false;
  V3 contactNormal{0, 1, 0};
  float wheelSpinRad = 0.f, slipRatio = 0.f, groundLoadN = 0.f;
  float angularSpeed = 0.f; // rad/s, positive when rolling forward
  V3 center{}, contactPoint{};
  float waterDepth = 0.f, roughness = 0.f;
};

struct BikeBasis {
  V3 left{1, 0, 0}, up{0, 1, 0}, forward{0, 0, 1};

  V3 toWorld(V3 v) const { return left * v.x + up * v.y + forward * v.z; }
  V3 toLocal(V3 v) const { return {dot(v, left), dot(v, up), dot(v, forward)}; }
};

struct PlanetPosition {
  planet::Axis dir{0, 1, 0};
  double altitude = 0.;
};

struct PlanetBasis {
  planet::Axis left{1, 0, 0}, up{0, 1, 0}, forward{0, 0, 1};

  planet::Axis toWorld(V3 v) const { return left * v.x + up * v.y + forward * v.z; }
  V3 toLocal(planet::Axis v) const {
    return {float(planet::inner(v, left)), float(planet::inner(v, up)), float(planet::inner(v, forward))};
  }
};

// A spherical chart centered at the bike's spawn. Its x/z are arc coordinates
// in metres and y is altitude. Re-anchor before reaching the antipodal cut.
class PlanetTangentFrame {
  PlanetBasis anchor_{};

public:
  void place(planet::Axis direction, planet::Axis bearing) {
    if (planet::inner(direction, direction) < 1e-20)
      direction = {0, 1, 0};
    anchor_.up = planet::normalized(direction);
    auto tangent = bearing - anchor_.up * planet::inner(bearing, anchor_.up);
    if (planet::inner(tangent, tangent) < 1e-12) {
      bearing = std::abs(anchor_.up.z) < .85 ? planet::Axis{0, 0, 1} : planet::Axis{1, 0, 0};
      tangent = bearing - anchor_.up * planet::inner(bearing, anchor_.up);
    }
    anchor_.forward = planet::normalized(tangent);
    anchor_.left = planet::wedge(anchor_.up, anchor_.forward);
  }

  PlanetBasis tangentBasis(V3 local) const {
    const double distance = std::hypot(double(local.x), double(local.z));
    if (distance < 1e-9)
      return anchor_;
    const auto along = (anchor_.left * local.x + anchor_.forward * local.z) * (1. / distance);
    const double angle = distance / planet::radius;
    const double c = std::cos(angle), s = std::sin(angle);
    const auto drift = along * (c - 1.) - anchor_.up * s;
    return {anchor_.left + drift * planet::inner(anchor_.left, along),
            anchor_.up * c + along * s,
            anchor_.forward + drift * planet::inner(anchor_.forward, along)};
  }

  PlanetPosition toPlanet(V3 local) const { return {tangentBasis(local).up, local.y}; }

  V3 toLocal(PlanetPosition point) const {
    const double x = planet::inner(point.dir, anchor_.left);
    const double z = planet::inner(point.dir, anchor_.forward);
    const double distance = std::hypot(x, z);
    if (distance < 1e-15)
      return {0.f, float(point.altitude), 0.f};
    const double angle = std::atan2(distance, planet::inner(point.dir, anchor_.up));
    const double scale = planet::radius * angle / distance;
    return {float(x * scale), float(point.altitude), float(z * scale)};
  }
};

namespace detail {

inline constexpr V3 up{0, 1, 0}, left{1, 0, 0}, forward{0, 0, 1};
inline constexpr V3 steeringAxis{0, .92718385f, -.37460659f};
inline constexpr float degrees(float d) { return d * pi / 180.f; }
inline float length(V3 v) { return std::sqrt(dot(v, v)); }
inline float bounded(float v, float lo, float hi, float fallback = 0.f) {
  return std::isfinite(v) ? std::clamp(v, lo, hi) : fallback;
}
inline float unitRange(float v) { return std::clamp(v, 0.f, 1.f); }
inline float mix(float a, float b, float f) { return a + (b - a) * f; }
inline V3 mix(V3 a, V3 b, float f) { return a + (b - a) * f; }
inline V3 project(V3 v, V3 n) { return v - n * dot(v, n); }

inline V3 rotate(V3 v, V3 axis, float angle) {
  const float s = std::sin(angle), c = std::cos(angle);
  return v * c + cross(axis, v) * s + axis * ((1.f - c) * dot(axis, v));
}

inline V3 transformVector(const Matrix &m, V3 v) {
  return {m.e[0] * v.x + m.e[4] * v.y + m.e[8] * v.z,
          m.e[1] * v.x + m.e[5] * v.y + m.e[9] * v.z,
          m.e[2] * v.x + m.e[6] * v.y + m.e[10] * v.z};
}

inline Matrix inverseRigid(const Matrix &m) {
  Matrix inverse{{{m.e[0], m.e[4], m.e[8], 0, m.e[1], m.e[5], m.e[9], 0,
                   m.e[2], m.e[6], m.e[10], 0, 0, 0, 0, 1}}};
  const V3 t = transformVector(inverse, {-m.e[12], -m.e[13], -m.e[14]});
  inverse.e[12] = t.x;
  inverse.e[13] = t.y;
  inverse.e[14] = t.z;
  return inverse;
}

inline void spring(float &value, float &velocity, float target, float frequency, float drag, float dt) {
  velocity += (frequency * frequency * (target - value) - drag * velocity) * dt;
  value += velocity * dt;
}

inline void spring(V3 &value, V3 &velocity, V3 target, float frequency, float drag, float dt) {
  velocity = velocity + ((target - value) * (frequency * frequency) - velocity * drag) * dt;
  value = value + velocity * dt;
}

inline TerrainSample terrainAt(const TerrainQueryFn &query, V3 point) {
  TerrainSample sample = query ? query(point.x, point.z) : TerrainSample{};
  sample.height = bounded(sample.height, -1e7f, 1e7f);
  sample.normal = {bounded(sample.normal.x, -1.f, 1.f), bounded(sample.normal.y, 0.f, 1.f),
                   bounded(sample.normal.z, -1.f, 1.f)};
  sample.normal = sample.normal.y > .08f ? unit(sample.normal) : up;
  sample.grip = bounded(sample.grip, 0.f, 1.5f, 1.f);
  sample.drag = bounded(sample.drag, 0.f, 2.f);
  sample.waterDepth = bounded(sample.waterDepth, 0.f, 8.f);
  sample.roughness = bounded(sample.roughness, 0.f, 1.f);
  return sample;
}

} // namespace detail

class BikeState {
  inline static constexpr double tickSeconds_ = 1. / 120.;
  inline static constexpr float dt_ = float(tickSeconds_);
  inline static constexpr float mass_ = 244.f; // bike plus rider
  inline static constexpr V3 centerOfMass_{0, .63f, -.105f};
  inline static constexpr std::array<float, 3> springRate_{9600.f, 9600.f, 12600.f};
  inline static constexpr std::array<float, 3> shockDamping_{1120.f, 1120.f, 1520.f};
  inline static constexpr std::array<float, 3> wheelInertia_{.57f, .57f, .86f};
  inline static constexpr std::array<float, 3> torqueShare_{.18f, .18f, .64f};
  inline static constexpr std::array<float, 3> brakeShare_{.35f, .35f, .30f};
  inline static constexpr std::array<const char *, 11> partNames_{
      "Chassis", "Steering", "ParallelogramUpper", "ParallelogramLower", "FrontCarrierL",
      "FrontWheelL", "FrontCarrierR", "FrontWheelR", "RearSwingarm", "RearWheel", "SamplePack"};
  enum PartIndex {
    Chassis, Steering, Upper, Lower, CarrierL, WheelL, CarrierR, WheelR, Swingarm, WheelRear, SamplePack
  };

  std::array<V3, 3> axle_{{{.38f, .30f, .64f}, {-.38f, .30f, .64f}, {0, .33f, -.66f}}};
  float wheelbase_ = 1.30f, track_ = .76f;
  V3 steeringPivot_{0, .78f, .46f}, swingPivot_{0, .47f, -.14f};
  float seatedEyeHeight_ = 1.38f;

  double accumulator_ = 0.;
  bool previousHop_ = false, previousToggle_ = false, previousReset_ = false;
  bool hopPending_ = false, resetPending_ = false;
  float reverseTimer_ = 0.f, hopPreload_ = -1.f, hopCooldown_ = 0.f, hopFlight_ = 0.f;
  float nudgeTimer_ = 0.f, impactCooldown_ = 0.f, wheelieBias_ = 0.f;
  float riderCrouch_ = 0.f, riderStand_ = 0.f;
  float lookYaw_ = 0.f, lookPitch_ = 0.f, lookIdle_ = 0.f;
  float headPitch_ = 0.f, headPitchVel_ = 0.f, headRoll_ = 0.f, headRollVel_ = 0.f;
  V3 headOffset_{}, headVelocity_{}, chaseEye_{}, chaseVelocity_{};
  V3 filteredAccel_{};
  std::array<float, 3> filteredSuspVel_{};
  float smoothLeanTarget_ = 0.f, crossSlope_ = 0.f, fpPitch_ = 0.f, fpRoll_ = 0.f, fpEyeY_ = 0.f;
  float chaseFloor_ = -1e7f, fovWiden_ = 0.f;
  float packPitch_ = 0.f, packPitchVel_ = 0.f, packRoll_ = 0.f, packRollVel_ = 0.f;
  float throttleLoad_ = 0.f;
  mutable const pbr_asset::Part *cachedParts_ = nullptr;
  mutable std::size_t cachedPartCount_ = 0;
  mutable std::array<int, 11> partIndices_{{-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}};

  struct Contact {
    V3 axis{0, 1, 0}, normal{0, 1, 0}, heading{0, 0, 1};
    V3 axle{1, 0, 0}, arm{}, velocity{};
    float grip = 0.f, drag = 0.f;
  };

  // Scale spring stiffness proportionally above canonical 9.81 m/s^2 gravity so
  // heavy-world static sag stays within suspension travel while keeping canonical
  // handling bit-for-bit identical.
  float gravitySpringScale() const {
    return gravity > 9.81f ? gravity / 9.81f : 1.f;
  }

  float effectiveSpringRate(std::size_t i) const {
    const float scale = gravitySpringScale();
    return scale > 1.f ? springRate_[i] * scale : springRate_[i];
  }

  float effectiveShockDamping(std::size_t i) const {
    const float scale = gravitySpringScale();
    return scale > 1.f ? shockDamping_[i] * std::sqrt(scale) : shockDamping_[i];
  }

  float staticSag(std::size_t i) const {
    const float rearShare = (axle_[FrontLeft].z + axle_[FrontRight].z - 2.f * centerOfMass_.z) /
                            (2.f * wheelbase_);
    const float share = i == Rear ? rearShare : .5f * (1.f - rearShare);
    return mass_ * gravity * share / effectiveSpringRate(i);
  }

  float tyreRadius(std::size_t i) const { return axle_[i].y; }

  void cacheParts(const pbr_asset::Package &pkg) const {
    if (cachedParts_ == pkg.parts.data() && cachedPartCount_ == pkg.parts.size())
      return;
    cachedParts_ = pkg.parts.data();
    cachedPartCount_ = pkg.parts.size();
    partIndices_.fill(-1);
    for (std::size_t i = 0; i < pkg.parts.size(); ++i)
      for (std::size_t part = 0; part < partNames_.size(); ++part)
        if (partIndices_[part] == -1 && pkg.parts[i].name == partNames_[part])
          partIndices_[part] = int(i);
  }

  float swingAngle(float offset) const {
    const V3 axleFromPivot = axle_[Rear] - swingPivot_;
    const float radius = std::hypot(axleFromPivot.y, axleFromPivot.z);
    const float start = std::atan2(axleFromPivot.y, -axleFromPivot.z);
    return std::asin(std::clamp((axleFromPivot.y + offset) / radius, -.99f, .99f)) - start;
  }

  BikeBasis yawBasis() const {
    const float c = std::cos(yaw), s = std::sin(yaw);
    return {{c, 0, -s}, detail::up, {s, 0, c}};
  }

  V3 chaseTarget() const {
    const BikeBasis frame = yawBasis();
    const float orbitElevation = std::clamp(.28f + lookPitch_, -.08f, .95f);
    const V3 orbit = detail::rotate(frame.forward, frame.up, lookYaw_);
    return chassisOrigin() + detail::up * (1.08f + 3.55f * std::sin(orbitElevation)) -
           orbit * (3.55f * std::cos(orbitElevation) + .025f * std::abs(speed));
  }

  void snapCameras() {
    headOffset_ = headVelocity_ = chaseVelocity_ = filteredAccel_ = {};
    headPitch_ = headPitchVel_ = headRoll_ = headRollVel_ = 0.f;
    lookYaw_ = lookPitch_ = lookIdle_ = 0.f;
    smoothLeanTarget_ = 0.f;
    fpPitch_ = pitch;
    fpRoll_ = roll;
    fpEyeY_ = chassisOrigin().y + seatedEyeHeight_;
    chaseEye_ = chaseTarget();
    chaseFloor_ = -1e7f;
    fovWiden_ = 0.f;
  }

  void recover(const TerrainQueryFn &terrain) {
    V3 origin = chassisOrigin();
    const BikeBasis frame = yawBasis();
    const auto center = detail::terrainAt(terrain, origin);
    origin.y = center.height;
    V3 avgNormal = center.normal;
    for (V3 wheel : axle_) {
      const V3 p = origin + frame.toWorld({wheel.x, 0, wheel.z});
      const auto s = detail::terrainAt(terrain, p);
      origin.y = std::max(origin.y, s.height);
      avgNormal = avgNormal + s.normal;
    }
    const float charge = boostCharge;
    place(origin, yaw);
    boostCharge = charge;
    const V3 groundUp = unit(avgNormal);
    crossSlope_ = std::asin(std::clamp(dot(groundUp, frame.left), -.52f, .52f));
  }

  float tilterOffset(std::size_t i) const {
    // Level the linkage's cross-axis to the local surface before measuring
    // independent shock travel. Both chassis lean, steering rake and cross-slope
    // camber shift the relative axle height across the parallelogram.
    const float angle = std::clamp(roll + crossSlope_, -.61f, .61f);
    const float c = std::cos(angle), s = std::sin(angle);
    const V3 worldUpInBody{std::cos(pitch) * s, std::cos(pitch) * c, std::sin(pitch)};
    const V3 across = detail::rotate(detail::left, detail::steeringAxis, steerAngle);
    const V3 travel = detail::rotate(detail::up, detail::steeringAxis, steerAngle);
    const float offset = axle_[i].x - .5f * (axle_[FrontLeft].x + axle_[FrontRight].x);
    return std::clamp(-offset * dot(across, worldUpInBody) / std::max(.5f, dot(travel, worldUpInBody)),
                      -.27f, .27f);
  }

  Contact sampleWheel(std::size_t i, const BikeBasis &body, V3 origin, V3 omega,
                      const TerrainQueryFn &query) {
    const bool front = i != Rear;
    const float steer = front ? steerAngle : 0.f;
    const auto steerVector = [&](V3 v) { return detail::rotate(v, detail::steeringAxis, steer); };
    const float sag = staticSag(i);
    auto &wheel = wheels[i];
    Contact c;
    c.axis = body.toWorld(steerVector(detail::up));
    c.axle = body.toWorld(steerVector(detail::left));
    c.heading = body.toWorld(steerVector(detail::forward));
    V3 axleLocal = axle_[i];
    if (front)
      axleLocal = steeringPivot_ + steerVector(axleLocal - steeringPivot_ +
                                              detail::up * (tilterOffset(i) - sag));
    else
      axleLocal.y -= sag;
    const V3 fullyExtended = origin + body.toWorld(axleLocal);
    const TerrainSample terrain = detail::terrainAt(query, fullyExtended);
    c.normal = terrain.normal;
    const V3 radial = detail::project(c.normal, c.axle);
    const float radialLength = detail::length(radial);
    const V3 radialDir = radialLength > .01f ? radial * (1.f / radialLength) : detail::up;
    const float support = tyreRadius(i) * radialLength;
    const float separation = (fullyExtended.y - terrain.height) * c.normal.y - support;
    const float rawCompression = -separation / std::max(.22f, dot(c.axis, c.normal));
    const float compression = std::clamp(rawCompression, 0.f, std::min(wheel.restLength, wheel.maxTravel));
    wheel.compressionVel = (compression - wheel.compression) / dt_;
    // Low-pass filter suspension velocity for the damper force only so single-tick
    // terrain steps and linkage tilt don't inject high-frequency chatter, while
    // keeping raw compressionVel available for audio and impact detection.
    filteredSuspVel_[i] += .45f * (wheel.compressionVel - filteredSuspVel_[i]);
    wheel.compression = compression;
    wheel.center = fullyExtended + c.axis * compression;
    if (!front) {
      const V3 swiveled = swingPivot_ +
                          detail::rotate(axle_[i] - swingPivot_, detail::left, swingAngle(compression - sag));
      wheel.center = origin + body.toWorld(swiveled);
    }
    wheel.contactNormal = c.normal;
    wheel.contactPoint = wheel.center - radialDir * tyreRadius(i);
    c.arm = wheel.contactPoint - position;
    c.velocity = velocity + cross(omega, c.arm);

    const float bottoming = std::max(rawCompression - wheel.maxTravel, 0.f);
    const float damperVel = std::clamp(filteredSuspVel_[i], -4.5f, 5.5f);
    // Strong compression damping absorbs hits; gentler rebound damping keeps
    // tyres planted on crests instead of flickering grounded on/off.
    const float damperGain = damperVel < 0.f ? .65f : 1.f;
    const float springForce = effectiveSpringRate(i) * compression + 32000.f * gravitySpringScale() * bottoming;
    wheel.groundLoadN = rawCompression > 0.f
        ? std::clamp(std::max(springForce * .35f, springForce + effectiveShockDamping(i) * damperGain * damperVel),
                     0.f, 4.8f * mass_ * gravity)
        : 0.f;
    wheel.grounded = wheel.groundLoadN > 1.f;
    wheel.waterDepth = std::max(0.f, terrain.waterDepth - std::max(0.f, wheel.contactPoint.y - terrain.height));
    wheel.roughness = wheel.grounded ? terrain.roughness : 0.f;
    const float wet = detail::unitRange((wheel.waterDepth - .05f) / .46f);
    c.grip = terrain.grip * (1.f - .54f * wet);
    c.drag = terrain.drag;
    return c;
  }

  V3 tyreForce(std::size_t i, const Contact &c, float driveTorque, float brakeTorque) {
    auto &wheel = wheels[i];
    const float radius = tyreRadius(i), inertia = wheelInertia_[i];
    const float freeSpin = wheel.angularSpeed + driveTorque * dt_ / inertia;
    const V3 projectedHeading = detail::project(c.heading, c.normal);
    const V3 forward = dot(projectedHeading, projectedHeading) > 1e-6f
        ? unit(projectedHeading) : unit(cross(c.axle, c.normal));
    const V3 lateral = cross(c.normal, forward);
    const float along = dot(c.velocity, forward), across = dot(c.velocity, lateral);
    const float maxForce = c.grip * wheel.groundLoadN;
    const float sideForce = std::clamp(-1350.f * across, -.98f * maxForce, .98f * maxForce);
    const float traction = std::sqrt(std::max(0.f, maxForce * maxForce - sideForce * sideForce));
    constexpr float tyreStiffness = 2600.f; // longitudinal N per m/s of tread slip

    // Solve the wheel and tread reaction together. A locked brake balances
    // the reaction torque before the wheel is released into a skid.
    const float lockedForce = std::clamp(-tyreStiffness * along, -traction, traction);
    const float lockTorque = freeSpin * inertia / dt_ - lockedForce * radius;
    float driveForce = lockedForce;
    if (std::abs(lockTorque) <= brakeTorque) {
      wheel.angularSpeed = 0.f;
    } else {
      const float unopposedSpin = freeSpin - std::copysign(brakeTorque * dt_ / inertia, lockTorque);
      const float stiffness = tyreStiffness / (1.f + tyreStiffness * dt_ * (radius * radius / inertia + 1.f / mass_));
      driveForce = std::clamp(stiffness * (unopposedSpin * radius - along), -traction, traction);
      wheel.angularSpeed = unopposedSpin - driveForce * radius * dt_ / inertia;
    }

    wheel.angularSpeed = std::clamp(wheel.angularSpeed, -150.f, 200.f);
    wheel.wheelSpinRad = std::remainder(wheel.wheelSpinRad + wheel.angularSpeed * dt_, 2.f * pi);
    wheel.slipRatio = std::clamp((wheel.angularSpeed * radius - along) /
                                     std::max(1.f, std::abs(along)), -3.f, 3.f);
    const float rolling = wheel.groundLoadN * (.011f + .13f * c.drag) * std::clamp(along * 2.f, -1.f, 1.f);
    const float wet = detail::unitRange((wheel.waterDepth - .05f) / .8f);
    const V3 waterVelocity = detail::project(c.velocity, c.normal);
    const V3 waterDrag = waterVelocity * (-wet * (16.f + 11.f * detail::length(waterVelocity)));
    return c.normal * wheel.groundLoadN + forward * (driveForce - rolling) + lateral * sideForce + waterDrag;
  }

  void updateRider(const BikeBasis &heading, V3 acceleration, float braking, float roughness,
                   const TerrainQueryFn &terrain) {
    // Biological low-pass filtering: rider's legs and neck absorb high-frequency
    // chassis vibration while still transmitting sustained G-forces and landings.
    filteredAccel_ = filteredAccel_ + (acceleration - filteredAccel_) * .18f;
    const V3 local = heading.toLocal(filteredAccel_);
    const float roughStand = detail::unitRange(.55f * roughness + .035f * std::abs(local.y));
    riderStand_ += .055f * (std::max(.72f * wheelieBias_, roughStand) - riderStand_);
    riderCrouch_ += .075f * (std::max(.40f * braking, hopPreload_ >= 0.f ? .92f : 0.f) - riderCrouch_);
    const V3 offset{
        std::clamp(-local.x * .0030f, -.055f, .055f),
        std::clamp(-local.y * .0024f, -.085f, .045f),
        std::clamp(-local.z * .0095f, -.10f, .10f)};
    detail::spring(headOffset_, headVelocity_, offset, 11.f, 22.f, dt_);
    detail::spring(headPitch_, headPitchVel_, std::clamp(local.z * .0060f - local.y * .0025f, -.075f, .075f),
                   8.f, 16.f, dt_);
    detail::spring(headRoll_, headRollVel_, std::clamp(local.x * .0038f, -.055f, .055f), 7.5f, 15.f, dt_);
    detail::spring(packPitch_, packPitchVel_, std::clamp(local.z * .009f - local.y * .005f, -.16f, .16f),
                   12.f, 20.f, dt_);
    detail::spring(packRoll_, packRollVel_, std::clamp(local.x * .010f + rollRate * .018f, -.14f, .14f),
                   11.f, 18.f, dt_);

    // Vestibulo-ocular stabilization smooths micro-chatter in first-person pitch,
    // roll and eye height while keeping the bike visibly working underneath.
    const float targetEyeY = chassisOrigin().y + seatedEyeHeight_ + .15f * riderStand_ - .13f * riderCrouch_;
    fpPitch_ += .11f * (pitch - fpPitch_);
    fpRoll_ += .11f * (roll - fpRoll_);
    fpEyeY_ += .16f * (targetEyeY - fpEyeY_);

    lookIdle_ += dt_;
    if (autoRecenter && !chaseCamera && lookIdle_ > 1.35f && speed > 2.f) {
      const float rate = 1.f - std::exp(-dt_ * std::min(.22f * (speed - 2.f), 1.65f));
      lookYaw_ *= 1.f - rate;
      lookPitch_ *= 1.f - rate;
    }
    V3 target = chaseTarget();
    if (chaseCamera) {
      target.y = std::max(target.y, detail::terrainAt(terrain, target).height + .30f);
      chaseFloor_ = detail::terrainAt(terrain, chaseEye_).height + .24f;
    }
    detail::spring(chaseEye_, chaseVelocity_, target, 8.f, 16.f, dt_);
    fovWiden_ += .047f * (6.5f * detail::unitRange(std::abs(speed) / 24.f) + 4.f * boostLevel - fovWiden_);
  }

  void tick(const BikeInput &in, const TerrainQueryFn &terrain) {
    using namespace detail;
    if (resetPending_) {
      recover(terrain);
      resetPending_ = false;
    }

    const BikeBasis body = bodyBasis(), heading = yawBasis();
    const V3 origin = position - body.toWorld(centerOfMass_);
    const V3 omega = heading.up * yawRate - body.left * pitchRate + body.forward * rollRate;
    const float forwardSpeed = dot(velocity, heading.forward);
    const float throttle = bounded(in.throttle, 0.f, 1.f), brake = bounded(in.brake, 0.f, 1.f);
    const float steer = bounded(in.steer, -1.f, 1.f);
    const float leanBias = bounded(in.leanBias, -1.f, 1.f);
    const float steerLimit = mix(.53f, .105f, unitRange(std::abs(forwardSpeed) / 18.f));
    const float steerTarget = tippedOver ? 0.f : steer * steerLimit;
    steerAngle += .115f * (steerTarget - steerAngle);

    const bool canReverse = brake > .35f && throttle < .05f && !in.handbrake && !tippedOver;
    if (!canReverse) {
      reverseTimer_ = 0.f;
      reversing = false;
    } else if (!reversing && std::abs(forwardSpeed) < .27f) {
      reverseTimer_ += dt_;
      reversing = reverseTimer_ >= .31f;
    } else if (!reversing) {
      reverseTimer_ = 0.f;
    }

    const bool boostRequested = in.boost && throttle > .12f && !reversing && !tippedOver;
    boostLevel = boostRequested ? unitRange(boostCharge * 12.f) : 0.f;
    boostCharge = std::clamp(boostCharge + dt_ * (boostRequested ? -.078f : .056f), 0.f, 1.f);
    throttleLoad_ = tippedOver ? 0.f : (reversing ? brake : throttle);
    const float speedLimit = reversing ? 5.2f : mix(18.f, 24.f, boostLevel);
    const float demandSpeed = reversing ? -forwardSpeed : forwardSpeed;
    const float torqueFalloff = unitRange((speedLimit - demandSpeed) / (reversing ? 1.4f : 3.8f));
    const float motorTorque = throttleLoad_ * torqueFalloff * (hopFlight_ > 0.f ? .12f : 1.f) *
                              (reversing ? -340.f : mix(590.f, 890.f, boostLevel));
    const float regen = !reversing ? (1.f - throttle) * 144.f * unitRange(std::abs(forwardSpeed) / 2.3f) : 0.f;

    std::array<Contact, 3> contacts{};
    int contactCount = 0;
    float gripSum = 0.f, roughness = 0.f, water = 0.f, landingImpulse = 0.f, landingSpeed = 0.f;
    V3 supportNormal{};
    for (std::size_t i = 0; i < wheels.size(); ++i) {
      const bool grounded = wheels[i].grounded;
      contacts[i] = sampleWheel(i, body, origin, omega, terrain);
      const auto &c = contacts[i];
      const auto &wheel = wheels[i];
      if (wheel.grounded) {
        ++contactCount;
        gripSum += c.grip;
        if (!grounded) {
          landingImpulse += wheel.groundLoadN * dt_;
          landingSpeed = std::max(landingSpeed, -dot(c.velocity, c.normal));
        }
        supportNormal = supportNormal + c.normal;
      }
      roughness = std::max(roughness, wheel.roughness);
      water = std::max(water, wheel.waterDepth);
    }

    const V3 groundUp = contactCount > 0 ? unit(supportNormal) : up;
    const float groundPitch = contactCount > 0
        ? std::asin(std::clamp(-dot(groundUp, heading.forward), -.7f, .7f))
        : 0.f;
    const float steepUp = std::max(0.f, groundPitch - .26f);
    const float steepDown = std::max(0.f, -groundPitch - .22f);
    const float brakePitch = pitch - std::min(0.f, groundPitch);
    const float serviceBrake = reversing ? 0.f : brake * 520.f * (1.f - .78f * unitRange((-brakePitch - .12f) / .20f));

    hopCooldown_ = std::max(0.f, hopCooldown_ - dt_);
    hopFlight_ = std::max(0.f, hopFlight_ - dt_);
    if (hopPending_ && forwardSpeed > 4.5f && contactCount >= 2 && hopCooldown_ == 0.f && !tippedOver)
      hopPreload_ = 0.f;
    hopPending_ = false;
    if (hopPreload_ >= 0.f && (contactCount == 0 || tippedOver))
      hopPreload_ = -1.f;
    const bool preloading = hopPreload_ >= 0.f;
    if (preloading)
      hopPreload_ += dt_;
    const float wheelieTarget = in.hopWheelie && !preloading && !tippedOver && forwardSpeed >= -.1f
        ? unitRange(throttle * 2.f) * (1.f - .75f * unitRange((forwardSpeed - 8.f) / 11.f))
        : 0.f;
    wheelieBias_ += .096f * (wheelieTarget - wheelieBias_);

    V3 force{0, -mass_ * gravity, 0}, torque{};
    for (std::size_t i = 0; i < wheels.size(); ++i) {
      const float wheelBrake = brakeShare_[i] * (serviceBrake + regen) +
                               (i == Rear && in.handbrake ? 620.f : 0.f);
      const V3 f = tyreForce(i, contacts[i], motorTorque * torqueShare_[i], wheelBrake);
      force = force + f;
      torque = torque + cross(contacts[i].arm, f);
    }
    const V3 horizontal{velocity.x, 0, velocity.z};
    force = force - horizontal * (.62f * planet::world.seed.atmosphereDensity * length(horizontal));

    // Reference handling was tuned at unit air density. The change in
    // dynamic pressure acts on the chassis's effective vertical aero area.
    // Thin air only removes that tuned load. It never lifts more than a
    // fraction of the bike's weight, so it cannot float off the ground.
    const float densityDelta = planet::world.seed.atmosphereDensity - 1.f;
    const float aeroLoad = .15f * densityDelta * dot(horizontal, horizontal);
    force.y -= std::max(aeroLoad, -.3f * mass_ * gravity);

    // While the rider pumps down on the pegs, the sprung mass and tyres store
    // energy. A fast extension uses a ground reaction along the support normal.
    if (preloading)
      force = force - up * (mass_ * 7.8f);
    if (hopPreload_ >= .125f && contactCount >= 2) {
      float energy = 410.f; // work from the rider's leg extension
      for (std::size_t i = 0; i < wheels.size(); ++i)
        if (wheels[i].grounded)
          energy += .5f * effectiveSpringRate(i) * std::max(0.f, wheels[i].compression * wheels[i].compression -
                                                                 staticSag(i) * staticSag(i));
      const V3 launchNormal = unit(supportNormal);
      const float launchSpeed = std::min(2.4f, std::sqrt(2.f * energy / mass_));
      velocity = velocity + launchNormal * std::max(0.f, launchSpeed - dot(velocity, launchNormal));
      hopPreload_ = -1.f;
      hopCooldown_ = .8f;
      hopFlight_ = .36f;
    }

    const float grip = contactCount > 0 ? gripSum / float(contactCount) : 0.f;
    const float camber = dot(groundUp, heading.left);
    const float leanLimit = degrees(28.f) * std::clamp(grip, .24f, 1.f) * (1.f - .65f * std::abs(camber));
    // Drive carving lean from kinematic centripetal demand (never instantaneous
    // lateral tyre force, which forms an underdamped roll-chatter feedback loop).
    const float kinematicDemand = forwardSpeed * forwardSpeed * std::tan(steerAngle) / (gravity * wheelbase_);
    const float yawDemand = forwardSpeed * yawRate / gravity;
    const float rawLeanTarget = -std::clamp(std::atan(.55f * kinematicDemand + .45f * yawDemand) + .22f * leanBias,
                                            -leanLimit, leanLimit);
    smoothLeanTarget_ += .11f * (rawLeanTarget - smoothLeanTarget_);
    float rollTorque = dot(torque, body.forward) - 180.f * rollRate;
    float pitchTorque = -dot(torque, body.left) - 195.f * pitchRate;
    float yawTorque = dot(torque, up) - 95.f * yawRate;
    if (hopFlight_ > 0.f)
      pitchTorque -= 2100.f * (pitch - .035f) + 210.f * pitchRate;
    if (contactCount > 0 && !tippedOver) {
      const float authority = contactCount == 1 ? .83f : 1.f;
      // Critically damped roll stabilizer (zeta ~ 0.95): crisp carving lean
      // against centrifugal torque with zero side-to-side wobble.
      rollTorque += authority * (3600.f * (smoothLeanTarget_ - roll) - 580.f * rollRate);
      // Weight shift loads the rear contact. Progressive pitch limiters preserve
      // flat/moderate-grade AWD load balance while following steep hills.
      pitchTorque += 780.f * wheelieBias_ - 2800.f * std::max(0.f, pitch - (mix(.105f, .28f, wheelieBias_) + steepUp));
      pitchTorque += 2400.f * std::max(0.f, -pitch - (.13f + steepDown));
    }

    if (std::abs(roll) > 1.01f || std::abs(pitch) > 1.02f)
      tippedOver = true;
    if (tippedOver) {
      const V3 skid = body.toWorld({-std::copysign(.36f, roll), .46f, pitch > 0.f ? -.44f : .46f});
      const V3 point = origin + skid;
      const auto surface = terrainAt(terrain, point);
      const float compression = std::max(0.f, surface.height + .045f - point.y);
      if (compression > 0.f) {
        const V3 skidVelocity = velocity + cross(omega, point - position);
        const float normalSpeed = dot(skidVelocity, surface.normal);
        const float load = std::clamp(38000.f * compression - 3200.f * normalSpeed, 0.f, 14000.f);
        const V3 scrape = surface.normal * load - project(skidVelocity, surface.normal) * (90.f + .13f * load);
        force = force + scrape;
        const V3 moment = cross(point - position, scrape);
        rollTorque += dot(moment, body.forward);
        pitchTorque -= dot(moment, body.left);
        yawTorque += dot(moment, up);
      }
      rollTorque += 480.f * (std::copysign(1.32f, roll) - roll) - 220.f * rollRate;
      pitchTorque -= 380.f * pitch + 165.f * pitchRate;
      nudgeTimer_ = std::abs(forwardSpeed) < 1.6f && (steer + leanBias) * roll > .4f
          ? nudgeTimer_ + dt_ : 0.f;
      if (nudgeTimer_ > .40f) {
        recover(terrain);
        return;
      }
    }

    const V3 acceleration = force * (1.f / mass_);
    impactCooldown_ = std::max(0.f, impactCooldown_ - dt_);
    if (landingImpulse > 0.f && landingSpeed > .48f) {
      const float impact = std::max(landingImpulse, landingSpeed * mass_ * .52f);
      if (impactCooldown_ == 0.f) {
        ++impactSequence;
        impactCooldown_ = .10f;
      }
      impactImpulse = std::max(impactImpulse, impact);
      lastImpactGs = std::max(lastImpactGs, std::max(0.f, acceleration.y / gravity));
    } else {
      impactImpulse *= .965f;
      lastImpactGs *= .978f;
    }
    if (impactCooldown_ > 0.f)
      lastImpactGs = std::max(lastImpactGs, acceleration.y / gravity);

    velocity = velocity + acceleration * dt_;
    V3 nextPos = position + velocity * dt_;
    {
      // Query overhead ceiling BEFORE updating position.y so an upward impulse
      // cannot step past a tunnel/overhang soffit before clamping against it.
      const TerrainSample roof = detail::terrainAt(terrain, nextPos);
      if (std::isfinite(roof.ceiling) && roof.ceiling < 1e8f && nextPos.y + .95f > roof.ceiling) {
        nextPos.y = std::max(roof.height + .25f, roof.ceiling - .95f);
        if (velocity.y > 0.f)
          velocity.y = 0.f;
      }
    }
    position = nextPos;
    if (obstacles && !obstacles->empty()) {
      const BikeBasis hBasis = yawBasis();
      const V3 baseOrigin = position - bodyBasis().toWorld(centerOfMass_);
      planet::ObstacleHit best;
      float hitArm = 0.f;
      for (float arm : {.52f, 0.f, -.52f}) {
        const V3 probe = baseOrigin + hBasis.forward * arm;
        const auto h = obstacles->resolveCapsule(probe, .50f, 1.28f, .24f);
        if (h.hit && (!best.hit || h.penetration > best.penetration)) {
          best = h;
          hitArm = arm;
        }
      }
      if (best.hit) {
        position = position + best.push;
        const float vn = dot(velocity, best.normal);
        if (vn < 0.f) {
          const V3 tangentVel = velocity - best.normal * vn;
          velocity = tangentVel * .86f - best.normal * (.22f * vn);
          const float closing = -vn;
          if (closing > .45f) {
            const float imp = closing * mass_ * .62f;
            if (impactCooldown_ == 0.f) {
              ++impactSequence;
              impactCooldown_ = .12f;
            }
            impactImpulse = std::max(impactImpulse, imp);
            lastImpactGs = std::max(lastImpactGs, std::min(6.f, closing * .65f));
            const float sideSign = dot(best.normal, hBasis.left);
            yawRate = std::clamp(
                yawRate + sideSign * (hitArm >= 0.f ? 1.f : -.6f) * std::min(2.2f, closing * .28f),
                -4.f, 4.f);
          }
        }
      }
    }
    rollRate = std::clamp(rollRate + rollTorque / 45.f * dt_, -6.5f, 6.5f);
    pitchRate = std::clamp(pitchRate + pitchTorque / 112.f * dt_, -6.5f, 6.5f);
    yawRate = std::clamp(yawRate + yawTorque / 117.f * dt_, -4.f, 4.f);
    roll = std::clamp(roll + rollRate * dt_, -1.63f, 1.63f);
    pitch = std::clamp(pitch + pitchRate * dt_, -1.31f, 1.31f);
    yaw = std::remainder(yaw + yawRate * dt_, 2.f * pi);
    speed = dot(velocity, yawBasis().forward);
    groundedWheels = contactCount;
    waterDepth = water;
    splashIntensity = unitRange((water - .05f) / .38f) *
                      unitRange((length(horizontal) + .38f * std::sqrt(std::max(0.f, landingImpulse))) / 11.f);
    suspOffsetL = tilterOffset(FrontLeft) + wheels[FrontLeft].compression - staticSag(FrontLeft);
    suspOffsetR = tilterOffset(FrontRight) + wheels[FrontRight].compression - staticSag(FrontRight);
    parallelogramTiltRad = std::atan2(suspOffsetL - suspOffsetR, track_);
    rearSwingarmPitch = swingAngle(wheels[Rear].compression - staticSag(Rear));
    const float targetCrossSlope = contactCount > 0 ? std::asin(std::clamp(camber, -.52f, .52f)) : 0.f;
    crossSlope_ += (contactCount > 0 ? .18f : .05f) * (targetCrossSlope - crossSlope_);
    updateWheelCenters();
    updateRider(yawBasis(), acceleration, serviceBrake / 520.f, roughness, terrain);
  }

  void updateWheelCenters() {
    const BikeBasis body = bodyBasis();
    const V3 origin = position - body.toWorld(centerOfMass_);
    for (std::size_t i = 0; i < wheels.size(); ++i) {
      const float offset = i == FrontLeft ? suspOffsetL : suspOffsetR;
      const V3 center = i == Rear
          ? swingPivot_ + detail::rotate(axle_[i] - swingPivot_, detail::left, rearSwingarmPitch)
          : steeringPivot_ + detail::rotate(axle_[i] - steeringPivot_ + detail::up * offset,
                                            detail::steeringAxis, steerAngle);
      wheels[i].center = origin + body.toWorld(center);
    }
  }

  void place(V3 at, float heading) {
    yaw = std::isfinite(heading) ? std::remainder(heading, 2.f * pi) : 0.f;
    position = at + yawBasis().toWorld(centerOfMass_);
    velocity = {};
    pitch = roll = yawRate = pitchRate = rollRate = speed = 0.f;
    boostCharge = 1.f;
    boostLevel = steerAngle = parallelogramTiltRad = rearSwingarmPitch = 0.f;
    suspOffsetL = suspOffsetR = waterDepth = splashIntensity = lastImpactGs = impactImpulse = 0.f;
    reversing = tippedOver = false;
    groundedWheels = 0;
    reverseTimer_ = hopCooldown_ = hopFlight_ = nudgeTimer_ = impactCooldown_ = 0.f;
    wheelieBias_ = riderStand_ = riderCrouch_ = 0.f;
    hopPreload_ = -1.f;
    hopPending_ = resetPending_ = false;
    throttleLoad_ = packPitch_ = packPitchVel_ = packRoll_ = packRollVel_ = 0.f;
    crossSlope_ = 0.f;
    filteredSuspVel_.fill(0.f);
    for (std::size_t i = 0; i < wheels.size(); ++i) {
      const float restLength = wheels[i].restLength, maxTravel = wheels[i].maxTravel;
      wheels[i] = {};
      wheels[i].restLength = restLength;
      wheels[i].maxTravel = maxTravel;
      wheels[i].compression = staticSag(i);
      wheels[i].center = at + yawBasis().toWorld(axle_[i]);
      wheels[i].contactPoint = wheels[i].center - detail::up * tyreRadius(i);
    }
    snapCameras();
  }

public:
  static constexpr int simulationHz = 120;
  V3 position = centerOfMass_, velocity{}; // centre of mass, in terrain coordinates
  float yaw = 0.f, pitch = 0.f, roll = 0.f; // positive yaw left, pitch up, roll right
  float yawRate = 0.f, pitchRate = 0.f, rollRate = 0.f;
  std::array<WheelState, 3> wheels{};
  float speed = 0.f; // signed forward speed, metres per second
  float boostCharge = 1.f, boostLevel = 0.f;
  float steerAngle = 0.f, parallelogramTiltRad = 0.f, rearSwingarmPitch = 0.f;
  float suspOffsetL = 0.f, suspOffsetR = 0.f;
  float waterDepth = 0.f, splashIntensity = 0.f;
  float lastImpactGs = 0.f, impactImpulse = 0.f;
  std::uint32_t impactSequence = 0;
  int groundedWheels = 0;
  bool reversing = false, tippedOver = false;
  bool chaseCamera = false, autoRecenter = true;
  const planet::SolidObstacleField *obstacles = nullptr;

  BikeState() {
    wheels[Rear].restLength = .28f;
    wheels[Rear].maxTravel = .23f;
    reset({});
  }

  // Optional before reset(). A rig with axle pivots supplies its dimensions.
  // Axle pivot Y is the radius when the model's tyre bottoms are at Y = 0.
  bool configureRig(const pbr_asset::Package &pkg) {
    cacheParts(pkg);
    if (partIndices_[WheelL] < 0 || partIndices_[WheelR] < 0 || partIndices_[WheelRear] < 0 ||
        partIndices_[Steering] < 0 || partIndices_[Swingarm] < 0)
      return false;
    const V3 l = pkg.parts[std::size_t(partIndices_[WheelL])].pivot;
    const V3 r = pkg.parts[std::size_t(partIndices_[WheelR])].pivot;
    const V3 rear = pkg.parts[std::size_t(partIndices_[WheelRear])].pivot;
    const V3 swing = pkg.parts[std::size_t(partIndices_[Swingarm])].pivot;
    const auto &steering = pkg.parts[std::size_t(partIndices_[Steering])];
    const V3 steer = steering.pivot;
    const auto axleValid = [](V3 p) {
      return p.y > .14f && p.y < .51f && std::abs(p.x) < 1.f && std::abs(p.z) < 1.5f;
    };
    if (!axleValid(l) || !axleValid(r) || !axleValid(rear) || l.x - r.x < .28f ||
        std::min(l.z, r.z) <= centerOfMass_.z + .25f || rear.z >= centerOfMass_.z - .25f ||
        swing.z - rear.z < .20f || swing.z - rear.z > .9f || std::abs(swing.y - rear.y) > .4f ||
        std::abs(steer.x) > .2f || steer.y < .35f || steer.y > 1.35f || std::abs(steer.z) > 1.f ||
        !std::isfinite(steer.x) || !std::isfinite(steer.y) || !std::isfinite(steer.z) ||
        !std::isfinite(swing.x) || !std::isfinite(swing.y) || !std::isfinite(swing.z))
      return false;
    axle_ = {l, r, rear};
    steeringPivot_ = steer;
    swingPivot_ = swing;
    track_ = l.x - r.x;
    wheelbase_ = .5f * (l.z + r.z) - rear.z;
    // Keep the resting sightline above tall handlebars and instrument blocks.
    // Part bounds are expressed relative to the steering pivot.
    seatedEyeHeight_ = detail::bounded(steer.y + steering.boundsHigh.y + .12f, 1.38f, 1.68f, 1.38f);
    return true;
  }

  void reset(V3 at, float heading = 0.f) {
    accumulator_ = 0.;
    previousHop_ = previousToggle_ = previousReset_ = false;
    place(at, heading);
  }

  // Place and settle the parked bike onto uneven ground or slopes so all three
  // tyres sit cleanly on the surface without rolling away or snapping flat.
  void park(V3 at, float heading, const TerrainQueryFn &terrain) {
    const float charge = boostCharge;
    const bool keepChase = chaseCamera;
    const float keepYaw = std::isfinite(heading) ? std::remainder(heading, 2.f * pi) : 0.f;
    const float c = std::cos(keepYaw), s = std::sin(keepYaw);
    const BikeBasis frame{{c, 0, -s}, detail::up, {s, 0, c}};
    V3 origin = at;
    position = origin + detail::up * centerOfMass_.y;
    const auto center = detail::terrainAt(terrain, origin);
    origin.y = center.height;
    V3 avgNormal = center.normal;
    float frontH = 0.f, rearH = center.height;
    for (std::size_t i = 0; i < axle_.size(); ++i) {
      const V3 p = origin + frame.toWorld({axle_[i].x, 0, axle_[i].z});
      const auto sample = detail::terrainAt(terrain, p);
      origin.y = std::max(origin.y, sample.height);
      avgNormal = avgNormal + sample.normal;
      if (i == Rear)
        rearH = sample.height;
      else
        frontH += .5f * sample.height;
    }
    reset(origin, keepYaw);
    chaseCamera = keepChase;
    boostCharge = charge;
    const V3 groundUp = unit(avgNormal);
    crossSlope_ = std::asin(std::clamp(dot(groundUp, frame.left), -.52f, .52f));
    pitch = std::clamp(std::atan2(frontH - rearH, wheelbase_), -.52f, .52f);
    position = origin + bodyBasis().toWorld(centerOfMass_);
    const float pinX = position.x, pinZ = position.z;
    BikeInput parkInput;
    parkInput.brake = 1.f;
    parkInput.handbrake = true;
    for (int i = 0; i < 120; ++i) {
      tick(parkInput, terrain);
      // Pin horizontal position and heading while letting suspension, height,
      // pitch and parallelogram camber settle onto the slope.
      position.x = pinX;
      position.z = pinZ;
      velocity.x = velocity.z = 0.f;
      yaw = keepYaw;
      yawRate = 0.f;
      if (tippedOver) {
        tippedOver = false;
        roll = 0.f;
        rollRate = 0.f;
      }
      if (i >= 24 && groundedWheels == 3 && std::abs(velocity.y) < .002f &&
          std::abs(pitchRate) < .002f && std::abs(rollRate) < .002f &&
          std::abs(wheels[0].compressionVel) < .005f &&
          std::abs(wheels[1].compressionVel) < .005f &&
          std::abs(wheels[2].compressionVel) < .005f)
        break;
    }
    velocity = {};
    speed = yawRate = pitchRate = rollRate = 0.f;
    impactImpulse = lastImpactGs = 0.f;
    impactSequence = 0;
    filteredSuspVel_.fill(0.f);
    for (auto &w : wheels) {
      w.angularSpeed = 0.f;
      w.compressionVel = 0.f;
      w.slipRatio = 0.f;
    }
    updateWheelCenters();
    snapCameras();
    if (chaseCamera)
      chaseFloor_ = detail::terrainAt(terrain, chaseEye_).height + .24f;
  }

  BikeBasis headingBasis() const { return yawBasis(); }

  // Shift the horizontal chart origin without restarting suspension or view springs.
  void shiftOrigin(float x, float z) {
    const V3 offset{x, 0, z};
    position = position - offset;
    chaseEye_ = chaseEye_ - offset;
    for (auto &wheel : wheels) {
      wheel.center = wheel.center - offset;
      wheel.contactPoint = wheel.contactPoint - offset;
    }
  }

  void step(float dt, const BikeInput &in, const TerrainQueryFn &sampleTerrain = {}) {
    if (in.toggleCamera && !previousToggle_) {
      chaseCamera = !chaseCamera;
      chaseFloor_ = -1e7f;
    }
    hopPending_ |= in.hopWheelie && !previousHop_;
    resetPending_ |= in.reset && !previousReset_;
    previousToggle_ = in.toggleCamera;
    previousHop_ = in.hopWheelie;
    previousReset_ = in.reset;

    const float yawDelta = detail::bounded(in.lookYawDelta, -2.f * pi, 2.f * pi);
    const float pitchDelta = detail::bounded(in.lookPitchDelta, -pi, pi);
    if (yawDelta != 0.f || pitchDelta != 0.f) {
      lookIdle_ = 0.f;
      lookYaw_ = std::clamp(lookYaw_ + yawDelta, -detail::degrees(110.f), detail::degrees(110.f));
      lookPitch_ = std::clamp(lookPitch_ + pitchDelta, -detail::degrees(45.f), detail::degrees(65.f));
    }
    // The tolerance only absorbs rounding at exact multiples of a float
    // frame duration. Integrate with the same tick size for every frame.
    accumulator_ += detail::bounded(dt, 0.f, .05f);
    while (accumulator_ + 1e-8 >= tickSeconds_) {
      accumulator_ = std::max(0., accumulator_ - tickSeconds_);
      tick(in, sampleTerrain);
    }
  }

  BikeBasis bodyBasis() const {
    const BikeBasis heading = yawBasis();
    const V3 forward = heading.forward * std::cos(pitch) + detail::up * std::sin(pitch);
    const V3 pitchedUp = cross(forward, heading.left);
    const float c = std::cos(roll), s = std::sin(roll);
    return {heading.left * c + pitchedUp * s, pitchedUp * c - heading.left * s, forward};
  }

  V3 chassisOrigin() const { return position - bodyBasis().toWorld(centerOfMass_); }

  Matrix chassisMatrix() const {
    const BikeBasis body = bodyBasis();
    const V3 origin = position - body.toWorld(centerOfMass_);
    return {{{body.left.x, body.left.y, body.left.z, 0, body.up.x, body.up.y, body.up.z, 0,
              body.forward.x, body.forward.y, body.forward.z, 0, origin.x, origin.y, origin.z, 1}}};
  }

  void computeCamera(V3 &outEye, V3 &outForward, V3 &outUp, float &outFovDeg) const {
    const BikeBasis heading = yawBasis();
    if (chaseCamera) {
      outEye = chaseEye_;
      outEye.y = std::max(outEye.y, chaseFloor_);
      const V3 focus = chassisOrigin() + detail::up * .90f + heading.forward * .62f;
      outForward = unit(focus - outEye);
      outFovDeg = 65.f + .75f * fovWiden_;
    } else {
      const V3 anchor{0, seatedEyeHeight_ + .15f * riderStand_ - .13f * riderCrouch_,
                      -.18f + .14f * riderCrouch_ - .14f * wheelieBias_ - .04f * riderStand_};
      outEye = chassisOrigin() + bodyBasis().toWorld(anchor + headOffset_);
      // Blend vertical eye height with stabilized rider eye to filter micro-bump chatter
      // while preserving large terrain elevation changes and jumps.
      outEye.y = detail::mix(outEye.y, fpEyeY_ + headOffset_.y, .45f);
      const V3 facing = detail::rotate(heading.forward, detail::up, lookYaw_);
      const float elevation = std::clamp(lookPitch_ + .48f * fpPitch_ + headPitch_ - .10f,
                                         -detail::degrees(78.f), detail::degrees(79.f));
      outForward = facing * std::cos(elevation) + detail::up * std::sin(elevation);
      outFovDeg = 72.f + fovWiden_;
    }
    const V3 nominalUp = unit(detail::project(detail::up, outForward));
    outUp = chaseCamera ? nominalUp :
        detail::rotate(nominalUp, outForward, std::clamp(.34f * roll + headRoll_, -.55f, .55f));
  }

  void computePartOverrides(const pbr_asset::Package &pkg, std::vector<Matrix> &out) const {
    using namespace pbr_asset;
    cacheParts(pkg);
    out.assign(pkg.parts.size(), identityMatrix());
    const Matrix steering = rotationAxisMatrix(detail::steeringAxis, steerAngle);
    const Matrix beam = rotationAxisMatrix(detail::forward, parallelogramTiltRad);
    const auto set = [&](PartIndex part, const Matrix &value) {
      const int index = partIndices_[part];
      if (index >= 0)
        out[std::size_t(index)] = value;
    };
    set(Steering, steering);
    set(Upper, beam);
    set(Lower, beam);
    set(Swingarm, rotationAxisMatrix(detail::left, rearSwingarmPitch));
    set(WheelRear, rotationAxisMatrix(detail::left, wheels[Rear].wheelSpinRad));
    set(SamplePack, rotationAxisMatrix(detail::forward, packRoll_) *
                        rotationAxisMatrix(detail::left, -packPitch_));

    // The pivots use asset coordinates. A carrier mounted under a moving beam
    // must cancel that inherited swivel. Steering still turns both carriers as
    // a unit, and the local Y slides and axle spins happen after steering.
    const int steeringIndex = partIndices_[Steering];
    const V3 rakePivot = steeringIndex >= 0 ? pkg.parts[std::size_t(steeringIndex)].pivot : steeringPivot_;
    const Matrix steeringPose = translationMatrix(rakePivot) * steering;
    std::vector<Matrix> evaluated(pkg.parts.size());
    for (std::size_t i = 0; i < pkg.parts.size(); ++i) {
      const auto &part = pkg.parts[i];
      const int parent = part.parentIndex;
      const Matrix beforeOverride = parent >= 0 && std::size_t(parent) < i
          ? evaluated[std::size_t(parent)] * translationMatrix(part.pivot - pkg.parts[std::size_t(parent)].pivot)
          : translationMatrix(part.pivot);
      if (int(i) == partIndices_[CarrierL] || int(i) == partIndices_[CarrierR]) {
        const float offset = int(i) == partIndices_[CarrierL] ? suspOffsetL : suspOffsetR;
        const Matrix carrier = steeringPose * translationMatrix(part.pivot - rakePivot + detail::up * offset);
        out[i] = detail::inverseRigid(beforeOverride) * carrier;
      }
      if (int(i) == partIndices_[WheelL] || int(i) == partIndices_[WheelR]) {
        const bool leftWheel = int(i) == partIndices_[WheelL];
        const int carrier = partIndices_[leftWheel ? CarrierL : CarrierR];
        const float spin = wheels[leftWheel ? FrontLeft : FrontRight].wheelSpinRad;
        const Matrix rotation = rotationAxisMatrix(detail::left, spin);
        if (parent >= 0 && parent == carrier) {
          out[i] = rotation;
        } else {
          const float offset = leftWheel ? suspOffsetL : suspOffsetR;
          const Matrix axle = steeringPose * translationMatrix(part.pivot - rakePivot + detail::up * offset);
          out[i] = detail::inverseRigid(beforeOverride) * axle * rotation;
        }
      }
      evaluated[i] = beforeOverride * out[i];
    }
  }

  std::vector<Matrix> computePartOverrides(const pbr_asset::Package &pkg) const {
    std::vector<Matrix> out;
    computePartOverrides(pkg, out);
    return out;
  }

  BikeAudioTelemetry audioTelemetry() const {
    BikeAudioTelemetry t;
    for (std::size_t i = 0; i < wheels.size(); ++i) {
      t.wheelRpm[i] = wheels[i].angularSpeed * (60.f / (2.f * pi));
      t.slipRatio[i] = wheels[i].slipRatio;
      t.compressionVel[i] = wheels[i].compressionVel;
      t.roughness = std::max(t.roughness, wheels[i].roughness);
    }
    t.speed = speed;
    t.throttle = throttleLoad_;
    t.boost = boostLevel;
    t.waterDepth = waterDepth;
    t.splashIntensity = splashIntensity;
    t.impactImpulse = impactImpulse;
    t.impactSequence = impactSequence;
    return t;
  }
};

} // namespace survey_bike
