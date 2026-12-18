#pragma once
#include "pbr_asset.hpp"
#include <limits>
#include <optional>

namespace motion_matching {

constexpr int BoneCount = 22, FeatureCount = 27;
constexpr float Hz = 60.f, Pi = 3.14159265358979323846f;
using Quat = pbr_asset::Quaternion;
using BonePose = pbr_asset::BonePose;
using Pose = std::array<BonePose, BoneCount>;
using Feature = std::array<float, FeatureCount>;

inline float magnitude(V3 v) { return std::sqrt(dot(v, v)); }
inline Quat inverse(Quat q) { return {-q[0], -q[1], -q[2], q[3]}; }
inline Quat product(Quat a, Quat b) { return pbr_asset::multiplyRotations(a, b); }
inline V3 rotate(Quat q, V3 v) {
  V3 axis{q[0], q[1], q[2]}, t = cross(axis, v) * 2;
  return v + t * q[3] + cross(axis, t);
}
inline V3 turn(V3 v, float yaw) {
  float c = std::cos(yaw), s = std::sin(yaw);
  return {c * v.x + s * v.z, v.y, -s * v.x + c * v.z};
}
inline Quat expRotation(V3 r) {
  float angle = magnitude(r);
  float s = angle < 1e-5f ? .5f : std::sin(.5f * angle) / angle;
  return {r.x * s, r.y * s, r.z * s, std::cos(.5f * angle)};
}
inline V3 logRotation(Quat q) {
  if (q[3] < 0)
    for (float &v : q)
      v = -v;
  V3 axis{q[0], q[1], q[2]};
  float len = magnitude(axis);
  return axis * (len < 1e-6f ? 2.f : 2.f * std::atan2(len, q[3]) / len);
}
inline Quat align(V3 from, V3 to) {
  from = unit(from);
  to = unit(to);
  V3 axis = cross(from, to);
  float cosine = std::clamp(dot(from, to), -1.f, 1.f), sine = magnitude(axis);
  if (sine < 1e-6f) {
    if (cosine >= 0)
      return {0, 0, 0, 1};
    return expRotation(unit(cross(from, std::abs(from.x) < .8f ? V3{1, 0, 0} : V3{0, 1, 0})) * Pi);
  }
  return expRotation(axis * (std::atan2(sine, cosine) / sine));
}

struct Range {
  std::string name;
  uint32_t begin, end;
}; // exclusive end
struct Frame {
  V3 delta;
  float deltaYaw;
  uint8_t contacts;
  Pose pose;
};

struct Database {
  std::array<std::string, BoneCount> names;
  std::array<int, BoneCount> parents{};
  Pose bind;
  std::vector<Range> ranges;
  Feature mean{}, deviation{};
  std::vector<Feature> features;
  std::vector<Frame> frames;

  bool hasTag(const std::string &tag) const {
    const std::string prefix = tag + "/";
    return std::any_of(ranges.begin(), ranges.end(),
                       [&](const Range &r) { return r.name.rfind(prefix, 0) == 0; });
  }

  int joint(const std::string &name) const {
    auto it = std::find(names.begin(), names.end(), name);
    if (it == names.end())
      throw std::runtime_error("Missing motion joint: " + name);
    return int(it - names.begin());
  }

  static Database load(const std::filesystem::path &path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    auto size = in.tellg();
    if (size < 32)
      throw std::runtime_error("Missing or truncated motion database: " + path.string());
    in.seekg(0);
    auto read = [&](void *dst, size_t n) {
      if (!in.read(static_cast<char *>(dst), static_cast<std::streamsize>(n)))
        throw std::runtime_error("Truncated motion database");
    };
    auto u32 = [&]() {
      uint32_t v;
      read(&v, 4);
      return v;
    };
    auto f32 = [&]() {
      float v;
      read(&v, 4);
      return v;
    };
    auto name = [&]() {
      auto n = u32();
      if (!n || n > 128)
        throw std::runtime_error("Invalid motion database name");
      std::string value(n, '\0');
      read(value.data(), n);
      return value;
    };
    char magic[8];
    read(magic, 8);
    if (std::memcmp(magic, "CWEMM1\0", 8) || u32() != 1 || f32() != Hz || u32() != BoneCount)
      throw std::runtime_error("Unsupported motion database");
    const uint32_t count = u32(), rangeCount = u32();
    if (u32() != FeatureCount || !count || !rangeCount || rangeCount > count / 2 ||
        uint64_t(count) * (sizeof(Feature) + 17 + sizeof(Pose)) > uint64_t(size))
      throw std::runtime_error("Invalid motion database dimensions");
    static_assert(sizeof(BonePose) == 10 * sizeof(float) && sizeof(V3) == 3 * sizeof(float));
    Database db;
    for (int i = 0; i < BoneCount; ++i) {
      db.names[i] = name();
      int32_t parent;
      read(&parent, 4);
      if (parent >= i || parent < -1 || (parent == -1) != (i == 0))
        throw std::runtime_error("Invalid motion hierarchy");
      db.parents[i] = parent;
      read(&db.bind[i], sizeof(BonePose));
    }
    uint32_t cursor = 0;
    for (uint32_t i = 0; i < rangeCount; ++i) {
      Range range{name(), u32(), u32()};
      if (range.begin != cursor || range.end > count || range.end - range.begin < 2 ||
          range.end <= range.begin)
        throw std::runtime_error("Invalid motion range");
      cursor = range.end;
      db.ranges.push_back(range);
    }
    const uint64_t payload = sizeof(Feature) * 2 + uint64_t(count) * (sizeof(Feature) + 17 + sizeof(Pose));
    if (!db.hasTag("idle"))
      throw std::runtime_error("Missing idle capture");
    if (cursor != count || uint64_t(size - in.tellg()) != payload)
      throw std::runtime_error("Invalid motion payload length");
    read(db.mean.data(), sizeof(Feature));
    read(db.deviation.data(), sizeof(Feature));
    for (int i = 0; i < FeatureCount; ++i)
      if (!std::isfinite(db.mean[i]) || !(db.deviation[i] > 0) || !std::isfinite(db.deviation[i]))
        throw std::runtime_error("Invalid motion normalization");
    db.features.resize(count);
    read(db.features.data(), sizeof(Feature) * count);
    for (const auto &v : db.features)
      for (float x : v)
        if (!std::isfinite(x))
          throw std::runtime_error("Nonfinite motion feature");
    auto validPose = [](const Pose &pose) {
      for (auto &p : pose) {
        float norm = 0;
        for (float v : p.rot)
          norm += v * v;
        if (!std::isfinite(dot(p.pos, p.pos)) || !(std::abs(norm - 1) < .001f) ||
            magnitude(p.scale - V3{1, 1, 1}) >= .0001f || !std::isfinite(dot(p.scale, p.scale)))
          return false;
      }
      return true;
    };
    if (!validPose(db.bind))
      throw std::runtime_error("Invalid motion bind pose");
    db.frames.resize(count);
    for (auto &frame : db.frames) {
      read(&frame.delta, sizeof(V3));
      frame.deltaYaw = f32();
      read(&frame.contacts, 1);
      read(frame.pose.data(), sizeof(Pose));
      if (!validPose(frame.pose) || frame.contacts > 3 || !std::isfinite(dot(frame.delta, frame.delta)) ||
          !std::isfinite(frame.deltaYaw))
        throw std::runtime_error("Invalid motion frame");
    }
    return db;
  }
};

// Exact solution of x'' + 2 lambda x' + lambda^2 x = 0. Half-life uses
// Holden's damping convention (lambda = 2 ln(2) / half-life).
inline void decay(V3 &x, V3 &v, float dt, float halfLife) {
  float lambda = 1.38629436f / halfLife, e = std::exp(-lambda * dt);
  V3 j = v + x * lambda;
  v = (v - j * (lambda * dt)) * e;
  x = (x + j * dt) * e;
}

// Left Jacobian of SO(3) and its inverse map rotation-vector derivatives
// to/from spatial angular velocity. Subtracting raw Euler velocities at a
// cut is incorrect for noncommuting rotations about different axes.
inline V3 angularJacobian(V3 r, V3 v, bool invert) {
  float t = magnitude(r);
  V3 c = cross(r, v), cc = cross(r, c);
  if (invert) {
    float b = t < .02f ? 1.f / 12.f + t * t / 720.f : (1.f - .5f * t / std::tan(.5f * t)) / (t * t);
    return v - c * .5f + cc * b;
  }
  float a = t < .02f ? .5f - t * t / 24.f : (1.f - std::cos(t)) / (t * t);
  float b = t < .02f ? 1.f / 6.f - t * t / 120.f : (t - std::sin(t)) / (t * t * t);
  return v + c * a + cc * b;
}
struct JointVelocity {
  V3 linear, angular;
};
using Velocity = std::array<JointVelocity, BoneCount>;
struct Inertializer {
  struct Offset {
    V3 pos, vel, rotation, rotationRate;
  };
  std::array<Offset, BoneCount> offsets{};
  float halfLife = .13f;

  void transition(const Pose &current, const Velocity &currentVelocity, const Pose &next,
                  const Velocity &nextVelocity) {
    for (int i = 0; i < BoneCount; ++i) {
      Quat q = product(current[i].rot, inverse(next[i].rot));
      V3 r = logRotation(q);
      offsets[i] = {
          current[i].pos - next[i].pos, currentVelocity[i].linear - nextVelocity[i].linear, r,
          angularJacobian(r, currentVelocity[i].angular - rotate(q, nextVelocity[i].angular), true)};
    }
  }
  void update(float dt, Pose &pose, Velocity &velocity) {
    for (int i = 0; i < BoneCount; ++i) {
      auto &o = offsets[i];
      decay(o.pos, o.vel, dt, halfLife);
      decay(o.rotation, o.rotationRate, dt, halfLife);
      Quat q = expRotation(o.rotation);
      pose[i].pos = pose[i].pos + o.pos;
      pose[i].rot = product(q, pose[i].rot);
      velocity[i].linear = velocity[i].linear + o.vel;
      velocity[i].angular =
          angularJacobian(o.rotation, o.rotationRate, false) + rotate(q, velocity[i].angular);
    }
  }
};

struct Trajectory {
  std::array<V3, 3> position, facing;
};
// Inputs in world space, samples in current character space. Integrate the
// critically damped velocity spring analytically over each lookahead.
inline Trajectory predictTrajectory(V3 velocity, float yaw, float yawRate, V3 desiredVelocity,
                                    float desiredYaw, V3 acceleration = {}, float travelTurnRate = 0,
                                    float facingTurnRate = 0) {
  Trajectory out{};
  desiredVelocity.y = velocity.y = acceleration.y = 0;
  constexpr float lambda = 1.38629436f / .15f;
  V3 x = velocity - desiredVelocity, j = acceleration + x * lambda;
  float yawOffset = std::remainder(yaw - desiredYaw, 2 * Pi);
  for (int i = 0; i < 3; ++i) {
    float t = .2f * (i + 1), e = std::exp(-lambda * t);
    V3 displacement =
        desiredVelocity * t + x * ((1 - e) / lambda) + j * ((1 - (1 + lambda * t) * e) / (lambda * lambda));
    float angle = desiredYaw + (yawOffset + (yawRate + lambda * yawOffset) * t) * e - yaw;
    // Integrate the commanded velocity along its observed arc. Body and
    // travel can rotate independently (e.g. circle strafing a fixed point).
    float arc = travelTurnRate * t;
    if (std::abs(arc) > .0001f) {
      displacement = displacement + desiredVelocity * (t * (std::sin(arc) / arc - 1.f)) +
                     V3{desiredVelocity.z, 0, -desiredVelocity.x} *
                         (2.f * std::sin(.5f * arc) * std::sin(.5f * arc) / travelTurnRate);
    }
    angle += facingTurnRate * t;
    out.position[i] = turn(displacement, -yaw);
    out.facing[i] = {std::sin(angle), 0, std::cos(angle)};
  }
  return out;
}

struct ModelPose {
  std::array<V3, BoneCount> position;
  std::array<Quat, BoneCount> rotation;
};
inline ModelPose modelPose(const Database &db, const Pose &local) {
  ModelPose out;
  for (int i = 0; i < BoneCount; ++i) {
    int p = db.parents[i];
    out.position[i] = p < 0 ? local[i].pos : out.position[p] + rotate(out.rotation[p], local[i].pos);
    out.rotation[i] = p < 0 ? local[i].rot : product(out.rotation[p], local[i].rot);
  }
  return out;
}

struct RootTransform {
  V3 position;
  float yaw;
  std::optional<V3> velocity{}; // Omitted by callers that supply only the two root endpoints.
};

class MotionMatcher {
  const Database &db;
  struct Leg {
    int thigh, shin, foot;
    bool planted = false;
    V3 anchor{}, release{}, releaseRate{};
  };
  std::array<Leg, 2> legs;
  Pose base{};
  Velocity baseVelocity{};
  Inertializer inertia;
  Feature currentFeatures{};
  size_t range_ = 0;
  uint32_t frame_ = 0;
  float fraction = 0, searchTime = 0, yawRate = 0, previousFacing = 0;
  V3 previousDesired{}, simulationVelocity{}, simulationAcceleration{}, rootVelocityOffset{};
  float yawRateOffset = 0, holdTime = 0, playbackRate = 1;
  float travelTurnRate = 0, facingTurnRate = 0, supportYaw = 0;
  // Use a short lookahead for cadence. Instantaneous pelvis speed pulses on every footfall.
  float capturedSpeed() const {
    const auto &feature = db.features[frame_];
    return 5.f * std::hypot(feature[15] * db.deviation[15] + db.mean[15],
                            feature[16] * db.deviation[16] + db.mean[16]);
  }
  std::array<V3, 3> previousJoints{};

  void sample(Pose &out, Velocity &v) const {
    uint32_t a = std::min(frame_, db.ranges[range_].end - 2);
    float t = frame_ == a ? fraction : 1.f;
    uint32_t prev = a > range().begin ? a - 1 : a, after = std::min(a + 2, range().end - 1);
    float t2 = t * t, h = t2 * (3 - 2 * t), l = t * (t - 1) * (t - 1), r = t2 * (t - 1);
    float dh = 6 * t * (1 - t), dl = 3 * t2 - 4 * t + 1, dr = 3 * t2 - 2 * t;
    for (int i = 0; i < BoneCount; ++i) {
      const auto &p = db.frames[a].pose[i], &q = db.frames[a + 1].pose[i];
      const auto &before = db.frames[prev].pose[i], &last = db.frames[after].pose[i];
      V3 delta = q.pos - p.pos;
      V3 v0 = (q.pos - before.pos) * (prev == a ? 1.f : .5f);
      V3 v1 = (last.pos - p.pos) * (after == a + 1 ? 1.f : .5f);
      // Hermite interpolate in the tangent space of the first rotation.
      // Adjacent segments share the same spatial angular velocity at the knot.
      V3 arc = logRotation(product(q.rot, inverse(p.rot)));
      V3 w0 = prev == a ? arc : (arc + logRotation(product(p.rot, inverse(before.rot)))) * .5f;
      V3 w1 = after == a + 1 ? arc : (arc + logRotation(product(last.rot, inverse(q.rot)))) * .5f;
      V3 endRate = angularJacobian(arc, w1, true);
      V3 offset = arc * h + w0 * l + endRate * r;
      out[i] = {p.pos + delta * h + v0 * l + v1 * r, product(expRotation(offset), p.rot), p.scale};
      v[i] = {(delta * dh + v0 * dl + v1 * dr) * (Hz * playbackRate),
              angularJacobian(offset, arc * dh + w0 * dl + endRate * dr, false) * (Hz * playbackRate)};
    }
  }

  void search(V3 desired, float desiredYaw, bool boundary) {
    Feature query = currentFeatures;
    const float desiredSpeed = magnitude(desired);
    // At rest physics can rotate with the camera while both feet stay planted.
    // Compare against the heading actually covered by captured steps.
    const bool atRest = desiredSpeed < .05f && magnitude(simulationVelocity) < .35f;
    float queryYaw = atRest ? supportYaw : yaw;
    float turnError = std::remainder(desiredYaw - queryYaw, 2 * Pi);
    auto trajectory = predictTrajectory(simulationVelocity, queryYaw, yawRate, desired, desiredYaw,
                                        simulationAcceleration, travelTurnRate, facingTurnRate);
    for (int i = 0; i < 3; ++i) {
      query[15 + i * 2] = trajectory.position[i].x;
      query[16 + i * 2] = trajectory.position[i].z;
      query[21 + i * 2] = trajectory.facing[i].x;
      query[22 + i * 2] = trajectory.facing[i].z;
    }
    // Scale the narrow lateral and longitudinal distributions as a group so
    // straight walks don't drown out a requested change in forward speed.
    V3 travel = turn(desired, -desiredYaw) * (1.f / std::max(desiredSpeed, .001f));
    // Score travel relative to the *future* body's forward axis. Facing and
    // displacement are independent for camera-relative strafe and backpedal.
    auto directionCost = [&](uint32_t index) {
      if (desiredSpeed < .3f || travel.z > .9f)
        return 0.f;
      const auto &v = db.features[index];
      auto raw = [&](int j) { return v[j] * db.deviation[j] + db.mean[j]; };
      V3 displacement{raw(19), 0, raw(20)};
      V3 facing{raw(25), 0, raw(26)};
      V3 local = {displacement.x * facing.z - displacement.z * facing.x, 0, dot(displacement, facing)};
      float alignment = dot(local, travel) / std::max(.08f, magnitude(local));
      return 24.f * (1.f - std::clamp(alignment, -1.f, 1.f));
    };
    Feature weight{};
    for (int i = 0; i < FeatureCount; ++i) {
      query[i] = (query[i] - db.mean[i]) / db.deviation[i];
      weight[i] = i < 6    ? ((contacts & (1u << (i / 3))) ? 1.2f : .55f)
                  : i < 15 ? .12f
                  : i < 21 ? 4.f + 3.f * ((i - 15) / 2)
                           : 2.5f;
      if (i >= 15) {
        int pair = 15 + (i - 15) / 2 * 2;
        float span = std::max(db.deviation[pair], db.deviation[pair + 1]);
        float factor = db.deviation[i] / span;
        weight[i] *= factor * factor;
      }
    }
    auto cost = [&](uint32_t index) {
      float sum = directionCost(index);
      for (int j = 0; j < FeatureCount; ++j) {
        float d = query[j] - db.features[index][j];
        sum += weight[j] * d * d;
      }
      return sum;
    };
    float turnThreshold = range().name.rfind("stand-turn/", 0) == 0 ? 12.f : 40.f;
    bool standingTurn = atRest && db.hasTag("stand-turn") &&
                        (std::abs(turnError) > turnThreshold * Pi / 180 || std::abs(facingTurnRate) > .65f);
    const bool wantsStop = desiredSpeed < .05f && !standingTurn && std::abs(turnError) < 40.f * Pi / 180;
    // Let a captured stop finish its recovery steps. An idle cut in the
    // middle of braking would pin its two contacts to the outgoing split stride.
    if (wantsStop && !boundary && range().name.find("-stop/") != std::string::npos) {
      searchTime = 0;
      return;
    }
    bool settled = wantsStop && (magnitude(velocity) < .15f || range().name.rfind("idle/", 0) == 0);
    bool braking = wantsStop && magnitude(velocity) > .8f && db.hasTag("walk-stop");
    auto eligible = [&](const Range &r) {
      if (standingTurn)
        return r.name.rfind("stand-turn/", 0) == 0;
      if (braking)
        return r.name.find("-stop/") != std::string::npos;
      return !settled || r.name.rfind("idle/", 0) == 0;
    };
    if (settled && !standingTurn && eligible(range()) && !boundary) {
      searchTime = 0;
      return;
    }
    float best =
        boundary || !eligible(range()) ? std::numeric_limits<float>::infinity() : cost(frame_) * .72f;
    uint32_t selected = frame_;
    size_t selectedRange = range_;
    for (size_t r = 0; r < db.ranges.size(); ++r) {
      const Range &clip = db.ranges[r];
      if (!eligible(clip))
        continue;
      // Leave enough frames to reach the next scheduled search.
      uint32_t margin = std::min(20u, (clip.end - clip.begin) / 2);
      uint32_t limit = settled && !standingTurn ? clip.begin + 1 : clip.end - margin;
      for (uint32_t f = clip.begin; f < limit; ++f) {
        if (r == range_ && !boundary && std::abs(int64_t(f) - frame_) < 10)
          continue;
        unsigned changed = (db.frames[f].contacts ^ contacts) & 3u;
        float score = cost(f) + 1.f + float((changed & 1u) + (changed >> 1)) * .8f;
        if (score < best) {
          best = score;
          selected = f;
          selectedRange = r;
        }
      }
    }
    if (selected != frame_ || boundary) {
      frame_ = selected;
      range_ = selectedRange;
      fraction = 0;
      Pose next;
      Velocity nextV;
      sample(next, nextV);
      // Faster, larger velocity changes need quicker recovery than a weight shift.
      float speed = capturedSpeed();
      float mismatch = magnitude(turn(db.frames[frame_].delta * (Hz * playbackRate), yaw) - velocity);
      inertia.halfLife = .16f - .07f * std::clamp((speed + .5f * mismatch - 1.f) / 5.f, 0.f, 1.f);
      inertia.transition(base, baseVelocity, next, nextV);
      holdTime = 0;
      rootVelocityOffset = velocity - turn(db.frames[frame_].delta * (Hz * playbackRate), yaw);
      yawRateOffset = yawRate - db.frames[frame_].deltaYaw * (Hz * playbackRate);
      ++transitions;
    }
    searchTime = 0;
  }

  // Solve in model space and restore ankle orientation after the two rotations.
  // Choose achievable ankle height at full extension while preserving locked XZ.
  void plant(Pose &local, const ModelPose &m, Leg &leg, bool contact, float dt) {
    const int a = leg.thigh, b = leg.shin, c = leg.foot;
    V3 footWorld = position + turn(m.position[c], yaw);
    if (contact && !leg.planted)
      leg.anchor = footWorld + leg.release;
    if (contact) {
      V3 previous = leg.release;
      leg.release = leg.anchor - footWorld;
      leg.release.y = 0;
      if (dt > 1e-6f && leg.planted)
        leg.releaseRate = (leg.release - previous) * (1 / dt);
      else
        leg.releaseRate = {};
    } else {
      decay(leg.release, leg.releaseRate, dt, .08f);
    }
    leg.planted = contact;
    V3 lateral = unit(m.position[legs[0].thigh] - m.position[legs[1].thigh]);
    lateral.y = 0;
    lateral = unit(lateral);
    V3 upperDirection = unit(m.position[b] - m.position[a]);
    V3 lowerDirection = unit(m.position[c] - m.position[b]);
    bool inverted = dot(cross(upperDirection, lowerDirection), lateral) < 0;
    if (!inverted && dot(leg.release, leg.release) < 1e-16f)
      return;
    V3 target = m.position[c] + turn(leg.release, -yaw);
    V3 fromHip = target - m.position[a];
    float upper = magnitude(m.position[b] - m.position[a]), lower = magnitude(m.position[c] - m.position[b]);
    float reach = upper + lower - .000001f, horizontal = std::hypot(fromHip.x, fromHip.z);
    // A hard clamp at full extension makes the knee's derivative singular
    // on release. Soften only the vertical reach; the stance XZ stays exact.
    float softZone = std::min(.035f, magnitude(leg.release) * .5f), distance = magnitude(fromHip);
    float onset = reach - softZone;
    if (softZone > 1e-6f && distance > onset) {
      float softReach = reach - softZone * std::exp(-(distance - onset) / softZone);
      float height = std::sqrt(std::max(0.f, softReach * softReach - horizontal * horizontal));
      fromHip.y = std::clamp(fromHip.y, -height, height);
    }
    V3 axis = unit(fromHip);
    float d = std::clamp(magnitude(fromHip), std::abs(upper - lower) + 1e-5f, reach);
    V3 animatedAxis = unit(m.position[c] - m.position[a]);
    V3 pole = m.position[b] - m.position[a];
    pole = pole - animatedAxis * dot(pole, animatedAxis);
    pole = pole - axis * dot(pole, axis);
    V3 forwardPole = unit(cross(axis, lateral));
    pole = pole + forwardPole * std::max(0.f, .025f - dot(pole, forwardPole));
    float along = (upper * upper - lower * lower + d * d) / (2 * d);
    V3 knee =
        m.position[a] + axis * along + unit(pole) * std::sqrt(std::max(0.f, upper * upper - along * along));
    Quat upperRot = product(align(m.position[b] - m.position[a], knee - m.position[a]), m.rotation[a]);
    Quat lowerRot =
        product(align(m.position[c] - m.position[b], m.position[a] + axis * d - knee), m.rotation[b]);
    local[a].rot = product(inverse(m.rotation[db.parents[a]]), upperRot);
    local[b].rot = product(inverse(upperRot), lowerRot);
    local[c].rot = product(inverse(lowerRot), m.rotation[c]);
  }

  void output(float dt) {
    Pose locked = base;
    ModelPose m = modelPose(db, base);
    uint8_t flags = db.frames[frame_].contacts;
    for (size_t i = 0; i < 2; ++i)
      plant(locked, m, legs[i], (flags & (1 << i)) != 0, dt);
    for (int i = 0; i < 2; ++i)
      if ((flags & ~contacts) & (1 << i))
        ++strikes[i];
    contacts = flags;
    pose.assign(locked.begin(), locked.end());
    ModelPose result = modelPose(db, locked);
    for (int k = 0; k < 3; ++k) {
      V3 p = result.position[k < 2 ? legs[k].foot : 0];
      V3 world = position + turn(p, yaw);
      if (k < 2) {
        currentFeatures[k * 3] = p.x;
        currentFeatures[k * 3 + 1] = p.y;
        currentFeatures[k * 3 + 2] = p.z;
      }
      if (dt > 0) {
        V3 v = turn((world - previousJoints[k]) * (1.f / dt), -yaw);
        currentFeatures[6 + k * 3] = v.x;
        currentFeatures[7 + k * 3] = v.y;
        currentFeatures[8 + k * 3] = v.z;
      }
      previousJoints[k] = world;
    }
  }

public:
  std::vector<BonePose> pose;
  V3 position{}, velocity{}, rootDelta{};
  float yaw = 0, rootDeltaYaw = 0;
  uint8_t contacts = 0;
  std::array<unsigned, 2> strikes{}; // contact rising edges accumulated over one display frame
  unsigned transitions = 0;
  float searchInterval = .08f;
  const Range &range() const { return db.ranges[range_]; }
  uint32_t frame() const { return frame_; }

  MotionMatcher(Database &&) = delete; // Keep the shared database alive for every player.
  explicit MotionMatcher(const Database &database) : db(database) {
    for (int i = 0; i < 2; ++i) {
      std::string s = i == 0 ? "_l" : "_r";
      legs[i] = {db.joint("thigh" + s), db.joint("shin" + s), db.joint("foot" + s)};
    }
    reset({}, 0);
  }
  void shift(float dx, float dz) {
    const V3 offset{dx, 0, dz};
    position = position - offset;
    for (auto &p : previousJoints)
      p = p - offset;
    for (auto &leg : legs)
      leg.anchor = leg.anchor - offset;
  }
  void reset(V3 origin, float heading) {
    auto idle = std::find_if(db.ranges.begin(), db.ranges.end(),
                             [](const Range &r) { return r.name.rfind("idle/", 0) == 0; });
    range_ = idle == db.ranges.end() ? 0 : size_t(idle - db.ranges.begin());
    frame_ = range().begin;
    fraction = 0;
    position = origin;
    yaw = previousFacing = supportYaw = heading;
    transitions = 0;
    yawRate = rootDeltaYaw = 0;
    velocity = rootDelta = previousDesired = {};
    simulationVelocity = simulationAcceleration = rootVelocityOffset = {};
    yawRateOffset = 0;
    inertia = {};
    holdTime = searchTime = 1.f;
    playbackRate = 1.f;
    travelTurnRate = facingTurnRate = 0;
    for (auto &leg : legs) {
      leg.planted = false;
      leg.release = leg.releaseRate = {};
    }
    for (int i = 0; i < FeatureCount; ++i)
      currentFeatures[i] = db.features[frame_][i] * db.deviation[i] + db.mean[i];
    sample(base, baseVelocity);
    output(0);
    strikes = {};
  }

  // desiredVelocity and desiredYaw are world-space, +Y up, +Z forward.
  // Read pose for evaluateSkinMatrices, or use rootDelta as a physics hint.
  void update(float dt, V3 desiredVelocity, float desiredYaw, const RootTransform *physicsRoot = nullptr) {
    if (!std::isfinite(dt) || dt < 0 || !std::isfinite(dot(desiredVelocity, desiredVelocity)) ||
        !std::isfinite(desiredYaw))
      throw std::invalid_argument("Invalid motion input");
    if (physicsRoot &&
        (!std::isfinite(dot(physicsRoot->position, physicsRoot->position)) ||
         !std::isfinite(physicsRoot->yaw) ||
         (physicsRoot->velocity && !std::isfinite(dot(*physicsRoot->velocity, *physicsRoot->velocity)))))
      throw std::invalid_argument("Invalid physics root");
    strikes = {};
    rootDelta = {};
    rootDeltaYaw = 0;
    if (dt == 0)
      return;
    V3 start = position;
    float startYaw = yaw, duration = dt;
    desiredVelocity.y = 0;
    const bool reversal = magnitude(desiredVelocity) > .15f && magnitude(previousDesired) > .15f &&
                          dot(unit(desiredVelocity), unit(previousDesired)) < -.34202014f;
    bool immediate = reversal || (magnitude(previousDesired) > 1.f && magnitude(desiredVelocity) < .05f) ||
                     std::abs(std::remainder(desiredYaw - previousFacing, 2 * Pi)) > .65f;
    if (physicsRoot) {
      simulationVelocity = physicsRoot->velocity.value_or((physicsRoot->position - start) * (1.f / duration));
      simulationVelocity.y = 0;
      simulationAcceleration = {};
      velocity = simulationVelocity;
      yawRate = std::remainder(physicsRoot->yaw - yaw, 2 * Pi) / duration;
    }
    // A discrete input change is a new target, not a sustained angular velocity.
    auto trend = [duration](float previous, float angle) {
      float rate = angle / duration;
      if (std::abs(rate) > 4.f)
        return 0.f;
      return previous + (rate - previous) * (-std::expm1(-10.f * duration));
    };
    facingTurnRate = trend(facingTurnRate, std::remainder(desiredYaw - previousFacing, 2 * Pi));
    travelTurnRate =
        dot(previousDesired, previousDesired) > .04f && dot(desiredVelocity, desiredVelocity) > .04f
            ? trend(travelTurnRate, std::atan2(cross(previousDesired, desiredVelocity).y,
                                               dot(previousDesired, desiredVelocity)))
            : 0.f;
    previousDesired = desiredVelocity;
    previousFacing = desiredYaw;
    while (dt > 1e-8f) {
      bool boundary = frame_ >= range().end - 1;
      if (boundary || (immediate && reversal) ||
          (holdTime >= .12f && (immediate || searchTime >= searchInterval)))
        search(desiredVelocity, desiredYaw, boundary);
      immediate = false;
      auto &f = db.frames[frame_];
      float speed = capturedSpeed();
      float groundSpeed = physicsRoot ? magnitude(simulationVelocity) : magnitude(desiredVelocity);
      float targetRate =
          speed > .35f && groundSpeed > .35f ? std::clamp(groundSpeed / speed, .85f, 1.18f) : 1.f;
      float remaining = (1 - fraction) / (Hz * playbackRate);
      float step = std::min(dt, remaining);
      V3 error = simulationVelocity - desiredVelocity;
      decay(error, simulationAcceleration, step, .15f);
      simulationVelocity = desiredVelocity + error;
      V3 v = turn(f.delta * (Hz * playbackRate), yaw - fraction * f.deltaYaw);
      constexpr float rootDamping = .69314718f / .075f;
      float fade = std::exp(-rootDamping * step), area = -std::expm1(-rootDamping * step) / rootDamping;
      V3 displacement = v * step + rootVelocityOffset * area;
      float rotation = f.deltaYaw * (Hz * playbackRate) * step + yawRateOffset * area;
      rootDelta = rootDelta + displacement;
      rootDeltaYaw += rotation;
      if (physicsRoot) {
        float t = 1 - (dt - step) / duration;
        position = start + (physicsRoot->position - start) * t;
        yaw = startYaw + std::remainder(physicsRoot->yaw - startYaw, 2 * Pi) * t;
      } else {
        position = position + displacement;
        yaw += rotation;
      }
      supportYaw = magnitude(desiredVelocity) < .05f ? supportYaw + rotation : yaw;
      rootVelocityOffset = rootVelocityOffset * fade;
      yawRateOffset *= fade;
      velocity = v + rootVelocityOffset;
      yawRate = f.deltaYaw * (Hz * playbackRate) + yawRateOffset;
      if (step >= remaining) {
        ++frame_;
        fraction = 0;
      } else
        fraction += step * (Hz * playbackRate);
      playbackRate += (targetRate - playbackRate) * (-std::expm1(-6.f * step));
      sample(base, baseVelocity);
      inertia.update(step, base, baseVelocity);
      output(step);
      holdTime += step;
      searchTime += step;
      dt -= step;
    }
  }
};

} // namespace motion_matching
