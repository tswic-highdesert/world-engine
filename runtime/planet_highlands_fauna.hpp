#pragma once
#include "creature_world.hpp"
#include "pbr_asset.hpp"
#include "planet_ecosystem.hpp"
#include "planet_fauna_macro.hpp"
#include "point_skeleton.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <optional>
#include <vector>

namespace creature {

enum class HighlandsRigKind : uint8_t {
  CragHornGrazer = 0,
  ThermalRidgeSoarer,
  ScreeBurrowScavenger,
  GlacierFrostMarmot,
  Count
};

enum class HighlandsBehaviour : uint16_t {
  SlopeStance = 0,
  Graze,
  Walk,
  Trot,
  Skitter,
  AlertPause,
  SentinelPerch,
  Scurry,
  ThermalSoar,
  ThermalFlap
};

namespace highlands_detail {

inline bool finiteV3(V3 v) {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

inline Quat quatAxisAngle(V3 axis, float radians) {
  if (!std::isfinite(radians) || !finiteV3(axis))
    return {0, 0, 0, 1};
  float mag = length(axis);
  if (mag < 1e-6f)
    return {0, 0, 0, 1};
  V3 a = axis * (1.f / mag);
  float half = 0.5f * radians;
  float s = std::sin(half), c = std::cos(half);
  return detail::normalizedQuat({a.x * s, a.y * s, a.z * s, c});
}

inline Quat quatEuler(float pitchX, float yawY, float rollZ) {
  Quat qy = quatAxisAngle({0, 1, 0}, yawY);
  Quat qx = quatAxisAngle({1, 0, 0}, pitchX);
  Quat qz = quatAxisAngle({0, 0, 1}, rollZ);
  return detail::compose(detail::compose(qy, qx), qz);
}

inline Quat quatInverse(Quat q) {
  return detail::normalizedQuat({-q.x, -q.y, -q.z, q.w});
}

inline float smoothstep(float a, float b, float x) {
  if (std::abs(b - a) < 1e-6f)
    return x >= b ? 1.f : 0.f;
  float t = std::clamp((x - a) / (b - a), 0.f, 1.f);
  return t * t * (3.f - 2.f * t);
}

inline std::array<V3, maxJoints> bindPositions(const SkeletonDef &def) {
  std::array<V3, maxJoints> bind{};
  for (size_t i = 0; i < def.joints.size() && i < size_t(maxJoints); ++i) {
    int p = def.joints[i].parent;
    bind[i] = p < 0 ? def.joints[i].rest : bind[size_t(p)] + def.joints[i].rest;
  }
  return bind;
}

inline int8_t addJointWorld(SkeletonDef &d, std::array<V3, maxJoints> &world,
                            const char *name, int parent, Role role,
                            V3 worldPos, float radius, int limb = -1) {
  int idx = int(d.joints.size());
  JointDef j{};
  std::snprintf(j.name, sizeof(j.name), "%s", name);
  j.parent = int8_t(parent);
  j.role = role;
  j.limb = int8_t(limb);
  j.radius = radius;
  j.rest = parent < 0 ? worldPos : worldPos - world[size_t(parent)];
  world[size_t(idx)] = worldPos;
  d.joints.push_back(j);
  return int8_t(idx);
}

inline void addQuadrupedLimb(SkeletonDef &d, std::array<V3, maxJoints> &world,
                             int parentJoint, int limbIndex, int side,
                             bool front, const std::array<V3, 4> &pts,
                             const std::array<float, 4> &radii,
                             const char *prefix) {
  constexpr std::array<Role, 4> roles{Role::Coxa, Role::Femur, Role::Tibia,
                                      Role::Foot};
  const std::array<const char *, 4> parts =
      front ? std::array<const char *, 4>{"shld", "elbw", "wrst", "foot"}
            : std::array<const char *, 4>{"hip", "knee", "hock", "foot"};
  LimbDef limb{};
  limb.count = 4;
  limb.side = uint8_t(side);
  limb.mirror = int8_t(limbIndex ^ 1);
  limb.restFoot = pts[3];
  limb.adhesionN = 0.f;
  float reach = 0.f;
  int prev = parentJoint;
  for (int k = 0; k < 4; ++k) {
    char nm[16]{};
    std::snprintf(nm, sizeof(nm), "%s.%s", prefix, parts[size_t(k)]);
    prev = addJointWorld(d, world, nm, prev, roles[size_t(k)], pts[size_t(k)],
                         radii[size_t(k)], limbIndex);
    limb.joints[size_t(k)] = int8_t(prev);
    if (k > 0)
      reach += length(pts[size_t(k)] - pts[size_t(k - 1)]);
  }
  limb.reach = reach;
  d.limbs.push_back(limb);
}

} // namespace highlands_detail

// ---------------------------------------------------------------------------
// 1. Crag-Horn Grazer (1.58 m long, 1.65 m tall to horn tips, -Z forward).
//    Joint positions measured directly from assets/highlands/cooked/crag-horn-grazer.pbrbin.
// ---------------------------------------------------------------------------
inline SkeletonDef cragHornGrazerDef() {
  SkeletonDef d{};
  d.species = "crag-horn-grazer";
  d.mass = 92.f;
  d.bodyLength = 1.58f;
  d.standHeight = 0.88f;
  std::array<V3, maxJoints> w{};
  using highlands_detail::addJointWorld;
  using highlands_detail::addQuadrupedLimb;

  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.88f, 0.18f}, 0.22f);
  int pelvis = addJointWorld(d, w, "pelvis", root, Role::Pelvis, {0, 0.86f, 0.48f}, 0.20f);
  int spine = addJointWorld(d, w, "spine", root, Role::Spine, {0, 0.90f, 0.12f}, 0.21f);
  int chest = addJointWorld(d, w, "chest", spine, Role::Spine, {0, 0.89f, -0.20f}, 0.22f);
  int neck = addJointWorld(d, w, "neck", chest, Role::Neck, {0, 1.07f, -0.44f}, 0.15f);
  addJointWorld(d, w, "head", neck, Role::Head, {0, 1.24f, -0.58f}, 0.16f);
  int t0 = addJointWorld(d, w, "tail.root", pelvis, Role::Tail, {0, 0.86f, 0.68f}, 0.06f);
  addJointWorld(d, w, "tail.tip", t0, Role::Tail, {0, 0.60f, 0.77f}, 0.035f);

  const std::array<float, 4> fRad{0.085f, 0.062f, 0.045f, 0.042f};
  const std::array<float, 4> rRad{0.095f, 0.068f, 0.048f, 0.044f};
  // Limb 0: Front-Left (-X), Limb 1: Front-Right (+X)
  addQuadrupedLimb(d, w, chest, 0, 0, true,
                   {V3{-0.140f, 0.720f, -0.210f}, V3{-0.128f, 0.450f, -0.135f},
                    V3{-0.120f, 0.220f, -0.148f}, V3{-0.131f, 0.000f, -0.200f}},
                   fRad, "FL");
  addQuadrupedLimb(d, w, chest, 1, 1, true,
                   {V3{0.140f, 0.720f, -0.210f}, V3{0.128f, 0.450f, -0.135f},
                    V3{0.120f, 0.220f, -0.148f}, V3{0.131f, 0.000f, -0.200f}},
                   fRad, "FR");
  // Limb 2: Rear-Left (-X), Limb 3: Rear-Right (+X)
  addQuadrupedLimb(d, w, pelvis, 2, 0, false,
                   {V3{-0.145f, 0.740f, 0.520f}, V3{-0.132f, 0.460f, 0.580f},
                    V3{-0.124f, 0.230f, 0.698f}, V3{-0.134f, 0.000f, 0.638f}},
                   rRad, "RL");
  addQuadrupedLimb(d, w, pelvis, 3, 1, false,
                   {V3{0.145f, 0.740f, 0.520f}, V3{0.132f, 0.460f, 0.580f},
                    V3{0.124f, 0.230f, 0.698f}, V3{0.134f, 0.000f, 0.638f}},
                   rRad, "RR");
  return d;
}

// ---------------------------------------------------------------------------
// 2. Thermal-Ridge Soarer (0.83 m perched height, unfolds to ~1.9 m soaring span).
//    Joint positions measured directly from assets/highlands/cooked/thermal-ridge-soarer.pbrbin.
// ---------------------------------------------------------------------------
inline SkeletonDef thermalRidgeSoarerDef() {
  SkeletonDef d{};
  d.species = "thermal-ridge-soarer";
  d.mass = 6.8f;
  d.bodyLength = 0.83f;
  d.standHeight = 0.44f;
  std::array<V3, maxJoints> w{};
  using highlands_detail::addJointWorld;

  // Spine (indices 0..4)
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.41f, -0.04f}, 0.105f);
  int pelvis = addJointWorld(d, w, "pelvis", root, Role::Pelvis, {0, 0.29f, 0.07f}, 0.092f);
  int chest = addJointWorld(d, w, "chest", root, Role::Spine, {0, 0.49f, -0.11f}, 0.102f);
  int neck = addJointWorld(d, w, "neck", chest, Role::Neck, {0, 0.64f, -0.20f}, 0.068f);
  addJointWorld(d, w, "head", neck, Role::Head, {0, 0.75f, -0.29f}, 0.064f);

  // Tail fan (indices 5..8)
  int tBase = addJointWorld(d, w, "tail.base", pelvis, Role::Tail, {0, 0.22f, 0.185f}, 0.056f);
  int tMid = addJointWorld(d, w, "tail.mid", tBase, Role::Tail, {0, 0.145f, 0.285f}, 0.048f);
  addJointWorld(d, w, "tail.L", tMid, Role::Tail, {-0.052f, 0.090f, 0.365f}, 0.036f);
  addJointWorld(d, w, "tail.R", tMid, Role::Tail, {0.052f, 0.090f, 0.365f}, 0.036f);

  // Left Wing (indices 9..12): folded along -X flank in bind pose
  int lw0 = addJointWorld(d, w, "L.wing.shld", chest, Role::Wing, {-0.105f, 0.500f, -0.125f}, 0.058f);
  int lw1 = addJointWorld(d, w, "L.wing.elbw", lw0, Role::Wing, {-0.148f, 0.395f, 0.010f}, 0.056f);
  int lw2 = addJointWorld(d, w, "L.wing.wrst", lw1, Role::Wing, {-0.132f, 0.300f, 0.138f}, 0.048f);
  addJointWorld(d, w, "L.wing.prim", lw2, Role::Wing, {-0.094f, 0.190f, 0.270f}, 0.042f);

  // Right Wing (indices 13..16): folded along +X flank in bind pose
  int rw0 = addJointWorld(d, w, "R.wing.shld", chest, Role::Wing, {0.105f, 0.500f, -0.125f}, 0.058f);
  int rw1 = addJointWorld(d, w, "R.wing.elbw", rw0, Role::Wing, {0.148f, 0.395f, 0.010f}, 0.056f);
  int rw2 = addJointWorld(d, w, "R.wing.wrst", rw1, Role::Wing, {0.132f, 0.300f, 0.138f}, 0.048f);
  addJointWorld(d, w, "R.wing.prim", rw2, Role::Wing, {0.094f, 0.190f, 0.270f}, 0.042f);

  // Left & Right Legs / Talons (indices 17..22)
  for (int side = 0; side < 2; ++side) {
    float s = side ? 1.f : -1.f;
    V3 hip{s * 0.082f, 0.250f, -0.055f};
    V3 knee{s * 0.081f, 0.125f, -0.090f};
    V3 foot{s * 0.080f, 0.000f, -0.120f};
    int j0 = addJointWorld(d, w, side ? "R.hip" : "L.hip", pelvis, Role::Femur, hip, 0.042f, side);
    int j1 = addJointWorld(d, w, side ? "R.knee" : "L.knee", j0, Role::Tibia, knee, 0.028f, side);
    int j2 = addJointWorld(d, w, side ? "R.talon" : "L.talon", j1, Role::Foot, foot, 0.032f, side);
    LimbDef limb{};
    limb.count = 3;
    limb.side = uint8_t(side);
    limb.mirror = int8_t(side ^ 1);
    limb.joints[0] = int8_t(j0);
    limb.joints[1] = int8_t(j1);
    limb.joints[2] = int8_t(j2);
    limb.restFoot = foot;
    limb.reach = length(knee - hip) + length(foot - knee);
    d.limbs.push_back(limb);
  }
  return d;
}

// ---------------------------------------------------------------------------
// 3. Scree-Burrow Scavenger (1.15 m long, 0.64 m tall, low armored badger/pangolin).
//    Joint positions measured directly from assets/highlands/cooked/scree-burrow-scavenger.pbrbin.
// ---------------------------------------------------------------------------
inline SkeletonDef screeBurrowScavengerDef() {
  SkeletonDef d{};
  d.species = "scree-burrow-scavenger";
  d.mass = 24.f;
  d.bodyLength = 1.15f;
  d.standHeight = 0.34f;
  std::array<V3, maxJoints> w{};
  using highlands_detail::addJointWorld;
  using highlands_detail::addQuadrupedLimb;

  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.34f, -0.01f}, 0.19f);
  int pelvis = addJointWorld(d, w, "pelvis", root, Role::Pelvis, {0, 0.32f, 0.17f}, 0.18f);
  int spine = addJointWorld(d, w, "spine", root, Role::Spine, {0, 0.36f, -0.02f}, 0.19f);
  int chest = addJointWorld(d, w, "chest", spine, Role::Spine, {0, 0.35f, -0.185f}, 0.18f);
  int neck = addJointWorld(d, w, "neck", chest, Role::Neck, {0, 0.415f, -0.345f}, 0.13f);
  addJointWorld(d, w, "head", neck, Role::Head, {0, 0.455f, -0.470f}, 0.11f);
  int t0 = addJointWorld(d, w, "tail.1", pelvis, Role::Tail, {0, 0.285f, 0.355f}, 0.075f);
  addJointWorld(d, w, "tail.tip", t0, Role::Tail, {0, 0.255f, 0.525f}, 0.042f);

  const std::array<float, 4> fRad{0.072f, 0.056f, 0.044f, 0.042f};
  const std::array<float, 4> rRad{0.076f, 0.058f, 0.046f, 0.042f};
  addQuadrupedLimb(d, w, chest, 0, 0, true,
                   {V3{-0.145f, 0.280f, -0.175f}, V3{-0.135f, 0.175f, -0.138f},
                    V3{-0.132f, 0.085f, -0.155f}, V3{-0.131f, 0.000f, -0.228f}},
                   fRad, "FL");
  addQuadrupedLimb(d, w, chest, 1, 1, true,
                   {V3{0.145f, 0.280f, -0.175f}, V3{0.135f, 0.175f, -0.138f},
                    V3{0.132f, 0.085f, -0.155f}, V3{0.131f, 0.000f, -0.228f}},
                   fRad, "FR");
  addQuadrupedLimb(d, w, pelvis, 2, 0, false,
                   {V3{-0.140f, 0.275f, 0.180f}, V3{-0.132f, 0.175f, 0.198f},
                    V3{-0.138f, 0.085f, 0.190f}, V3{-0.125f, 0.000f, 0.155f}},
                   rRad, "RL");
  addQuadrupedLimb(d, w, pelvis, 3, 1, false,
                   {V3{0.140f, 0.275f, 0.180f}, V3{0.132f, 0.175f, 0.198f},
                    V3{0.138f, 0.085f, 0.190f}, V3{0.125f, 0.000f, 0.155f}},
                   rRad, "RR");
  return d;
}

// ---------------------------------------------------------------------------
// 4. Glacier-Frost Marmot (0.66 m long, 0.42 m tall, sentinel perch + scurry).
//    Joint positions measured directly from assets/highlands/cooked/glacier-frost-marmot.pbrbin.
// ---------------------------------------------------------------------------
inline SkeletonDef glacierFrostMarmotDef() {
  SkeletonDef d{};
  d.species = "glacier-frost-marmot";
  d.mass = 5.4f;
  d.bodyLength = 0.66f;
  d.standHeight = 0.18f;
  std::array<V3, maxJoints> w{};
  using highlands_detail::addJointWorld;
  using highlands_detail::addQuadrupedLimb;

  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.175f, 0.015f}, 0.115f);
  int pelvis = addJointWorld(d, w, "pelvis", root, Role::Pelvis, {0, 0.165f, 0.068f}, 0.110f);
  int spine = addJointWorld(d, w, "spine", root, Role::Spine, {0, 0.195f, -0.032f}, 0.112f);
  int chest = addJointWorld(d, w, "chest", spine, Role::Spine, {0, 0.220f, -0.125f}, 0.105f);
  int neck = addJointWorld(d, w, "neck", chest, Role::Neck, {0, 0.280f, -0.195f}, 0.082f);
  addJointWorld(d, w, "head", neck, Role::Head, {0, 0.325f, -0.265f}, 0.076f);
  int t0 = addJointWorld(d, w, "tail.1", pelvis, Role::Tail, {0, 0.135f, 0.190f}, 0.044f);
  addJointWorld(d, w, "tail.tip", t0, Role::Tail, {0, 0.138f, 0.295f}, 0.038f);

  const std::array<float, 4> fRad{0.045f, 0.036f, 0.028f, 0.026f};
  const std::array<float, 4> rRad{0.052f, 0.040f, 0.030f, 0.028f};
  addQuadrupedLimb(d, w, chest, 0, 0, true,
                   {V3{-0.082f, 0.175f, -0.125f}, V3{-0.074f, 0.105f, -0.115f},
                    V3{-0.072f, 0.050f, -0.120f}, V3{-0.064f, 0.000f, -0.142f}},
                   fRad, "FL");
  addQuadrupedLimb(d, w, chest, 1, 1, true,
                   {V3{0.082f, 0.175f, -0.125f}, V3{0.074f, 0.105f, -0.115f},
                    V3{0.072f, 0.050f, -0.120f}, V3{0.064f, 0.000f, -0.142f}},
                   fRad, "FR");
  addQuadrupedLimb(d, w, pelvis, 2, 0, false,
                   {V3{-0.080f, 0.155f, 0.075f}, V3{-0.068f, 0.105f, 0.110f},
                    V3{-0.064f, 0.050f, 0.060f}, V3{-0.070f, 0.000f, 0.054f}},
                   rRad, "RL");
  addQuadrupedLimb(d, w, pelvis, 3, 1, false,
                   {V3{0.080f, 0.155f, 0.075f}, V3{0.068f, 0.105f, 0.110f},
                    V3{0.064f, 0.050f, 0.060f}, V3{0.070f, 0.000f, 0.054f}},
                   rRad, "RR");
  return d;
}

inline const SkeletonDef &highlandsSkeletonDef(HighlandsRigKind kind) {
  static const std::array<SkeletonDef, size_t(HighlandsRigKind::Count)> defs{
      cragHornGrazerDef(), thermalRidgeSoarerDef(), screeBurrowScavengerDef(),
      glacierFrostMarmotDef()};
  return defs[size_t(kind)];
}

inline bool isHighlandsFlyer(HighlandsRigKind kind) {
  return kind == HighlandsRigKind::ThermalRidgeSoarer;
}

// ---------------------------------------------------------------------------
// Stage 2 Point-Skeleton Drive: Alpine Quadruped (Grazer, Scavenger, Marmot)
// Deterministic 120 Hz fixed-step quadruped locomotion, FABRIK 4-leg terrain
// grounding, slope alignment, grazing/alert/sentinel-perch postures.
// ---------------------------------------------------------------------------
class AlpineQuadrupedDrive : public Drive {
public:
  struct GroundSample {
    float height = 0.f;
    V3 normal{0, 1, 0};
    bool glacier = false;
  };
  using GroundQuery = std::function<GroundSample(float, float)>;

private:
  HighlandsRigKind kind_ = HighlandsRigKind::CragHornGrazer;
  float phaseOffset_ = 0.f;
  float gaitCycle_ = 0.f;
  float perchBlend_ = 0.f;
  float grazeBlend_ = 0.f;
  float alertBlend_ = 0.f;
  float lookYaw_ = 0.f;
  float lookPitch_ = 0.f;
  std::array<V3, 4> swingStart_{};
  std::array<V3, 4> swingGoal_{};
  std::array<V3, 4> swingGoalNormal_{{V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}}};
  bool ready_ = false;

  static float gaitOffset(HighlandsRigKind k, int limb) {
    // Diagonal/lateral quadruped phase offsets across FL(0), FR(1), RL(2), RR(3).
    if (k == HighlandsRigKind::CragHornGrazer) {
      constexpr std::array<float, 4> p{0.00f, 0.50f, 0.72f, 0.22f};
      return p[size_t(limb)];
    }
    if (k == HighlandsRigKind::ScreeBurrowScavenger) {
      // Brisk alternating diagonal skitter.
      constexpr std::array<float, 4> p{0.00f, 0.50f, 0.50f, 0.00f};
      return p[size_t(limb)];
    }
    // Marmot bounding scurry (fore pair slightly offset from hind pair).
    constexpr std::array<float, 4> p{0.00f, 0.14f, 0.52f, 0.66f};
    return p[size_t(limb)];
  }

  static void solveLimbChain(const SkeletonDef &def,
                             const std::array<V3, maxJoints> &bind,
                             CreatureFrame &f, int limbIdx, V3 targetWorld,
                             V3 targetNormal, V3 poleLocal,
                             const BodyFrame &bodyFrame, float maxBend) {
    const auto &limb = def.limbs[size_t(limbIdx)];
    std::array<V3, maxChain> chain{};
    std::array<float, maxChain - 1> lengths{};
    const int n = limb.count;
    const int hipIdx = limb.joints[0];
    chain[0] = f.joint[size_t(hipIdx)];
    for (int k = 1; k < n; ++k) {
      lengths[size_t(k - 1)] =
          length(bind[size_t(limb.joints[size_t(k)])] -
                 bind[size_t(limb.joints[size_t(k - 1)])]);
      // Warm-start from bind geometry transformed into current body frame.
      V3 off = bind[size_t(limb.joints[size_t(k)])] - bind[size_t(hipIdx)];
      chain[size_t(k)] = chain[0] + bodyFrame.toWorldDir(off);
    }
    V3 poleWorld = safeUnit(bodyFrame.toWorldDir(poleLocal), {0, 0, 1});
    (void)solveFabrik(chain, lengths, n, targetWorld, poleWorld, maxBend);
    for (int k = 0; k < n; ++k)
      f.joint[size_t(limb.joints[size_t(k)])] = chain[size_t(k)];

    Quat bodyQ = Quat::fromFrame(bodyFrame);
    for (int k = 0; k < n - 1; ++k) {
      int ja = limb.joints[size_t(k)];
      int jb = limb.joints[size_t(k + 1)];
      V3 bindDir = bind[size_t(jb)] - bind[size_t(ja)];
      V3 posedDir = chain[size_t(k + 1)] - chain[size_t(k)];
      V3 posedLocal = bodyFrame.toLocalDir(posedDir);
      Quat segLocal = detail::alignBone(bindDir, posedLocal);
      f.rotation[size_t(ja)] = detail::compose(bodyQ, segLocal);
    }
    // Align distal hoof/paw to terrain normal when grounded (smoothly blended).
    int footJ = limb.joints[size_t(n - 1)];
    V3 nLocal = safeUnit(bodyFrame.toLocalDir(targetNormal), {0, 1, 0});
    Quat footTilt = detail::alignBone({0, 1, 0}, nLocal);
    f.rotation[size_t(footJ)] = detail::compose(bodyQ, footTilt);
  }

public:
  explicit AlpineQuadrupedDrive(
      HighlandsRigKind kind = HighlandsRigKind::CragHornGrazer,
      float phaseOffset = 0.f)
      : kind_(kind), phaseOffset_(phaseOffset) {}

  void setTargets(float graze, float perch, float alert, float lookYaw,
                  float lookPitch) {
    grazeBlend_ = std::clamp(graze, 0.f, 1.f);
    perchBlend_ = std::clamp(perch, 0.f, 1.f);
    alertBlend_ = std::clamp(alert, 0.f, 1.f);
    lookYaw_ = std::clamp(lookYaw, -0.85f, 0.85f);
    lookPitch_ = std::clamp(lookPitch, -0.55f, 0.55f);
  }

  float perchAmount() const { return perchBlend_; }
  float grazeAmount() const { return grazeBlend_; }

  void initialize(const SkeletonDef &def, CreatureFrame &f,
                  const GroundQuery &query, V3 startPos = {0, 0, 0},
                  V3 facing = {0, 0, -1}) {
    f = CreatureFrame{};
    f.tick = 0;
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    GroundSample gs = query(startPos.x, startPos.z);
    f.body.position = {startPos.x, gs.height, startPos.z};
    f.body.velocity = {0, 0, 0};
    f.body.gravityUp = {0, 1, 0};
    f.body.surfaceUp = safeUnit(gs.normal);
    V3 fwd = safeUnit(facing - f.body.surfaceUp * dot(facing, f.body.surfaceUp),
                      {0, 0, -1});
    f.body.facing = fwd;
    f.body.frame.up = f.body.surfaceUp;
    f.body.frame.forward = fwd;
    f.body.frame.orthonormalize();
    gaitCycle_ = std::fmod(std::abs(phaseOffset_) * 0.6180339f, 1.f);

    Rotations local{};
    forwardKinematics(def, f, local);
    const auto bind = highlands_detail::bindPositions(def);
    for (int i = 0; i < int(def.limbs.size()); ++i) {
      V3 footRest = bind[size_t(def.limbs[size_t(i)].joints[3])];
      V3 worldEst = f.body.position + f.body.frame.toWorldDir(footRest);
      GroundSample fg = query(worldEst.x, worldEst.z);
      V3 grounded{worldEst.x, fg.height, worldEst.z};
      auto &ft = f.feet[size_t(i)];
      ft.contact = ft.target = grounded;
      ft.contactNormal = ft.targetNormal = safeUnit(fg.normal);
      ft.state = FootPhase::Planted;
      ft.phase = gaitOffset(kind_, i);
      ft.swingT = 0.f;
      ft.load = 0.25f;
      ft.surface = cliff_flight::SurfaceKind::Ground;
      swingStart_[size_t(i)] = grounded;
      swingGoal_[size_t(i)] = grounded;
      swingGoalNormal_[size_t(i)] = ft.contactNormal;
    }
    ready_ = true;
  }

  void shiftHorizontal(CreatureFrame &f, V3 shift) {
    shift.y = 0.f;
    f.body.position = f.body.position - shift;
    for (int j = 0; j < f.jointCount; ++j)
      f.joint[size_t(j)] = f.joint[size_t(j)] - shift;
    for (int i = 0; i < f.footCount; ++i) {
      f.feet[size_t(i)].contact = f.feet[size_t(i)].contact - shift;
      f.feet[size_t(i)].target = f.feet[size_t(i)].target - shift;
      swingStart_[size_t(i)] = swingStart_[size_t(i)] - shift;
      swingGoal_[size_t(i)] = swingGoal_[size_t(i)] - shift;
    }
  }

  void stepQuery(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
                 const GroundQuery &query) {
    if (!ready_)
      initialize(def, f, query);
    const float dt = cliff_flight::dt;
    ++f.tick;
    f.behaviourClock += dt;

    // 1. Desired horizontal velocity & facing (clamped to anatomical speed).
    float maxSpeed = kind_ == HighlandsRigKind::CragHornGrazer      ? 2.2f
                     : kind_ == HighlandsRigKind::ScreeBurrowScavenger ? 1.8f
                                                                        : 1.15f;
    V3 desiredV{intent.desiredVelocity.x, 0.f, intent.desiredVelocity.z};
    float desiredMag = length(desiredV);
    if (desiredMag > maxSpeed)
      desiredV = desiredV * (maxSpeed / desiredMag);
    // Sentinel marmots and grazing grazers settle smoothly to zero walk speed.
    if (kind_ == HighlandsRigKind::GlacierFrostMarmot && perchBlend_ > 0.35f)
      desiredV = desiredV * std::max(0.f, 1.f - perchBlend_ * 1.4f);
    if (kind_ == HighlandsRigKind::CragHornGrazer && grazeBlend_ > 0.55f)
      desiredV = desiredV * 0.12f;

    float accelRate = 6.5f;
    float alpha = 1.f - std::exp(-accelRate * dt);
    f.body.velocity.x += (desiredV.x - f.body.velocity.x) * alpha;
    f.body.velocity.z += (desiredV.z - f.body.velocity.z) * alpha;
    f.body.velocity.y = 0.f;

    // Glacier exclusion guard: if next horizontal step enters glacier ice, stop!
    V3 nextPos{f.body.position.x + f.body.velocity.x * dt, f.body.position.y,
               f.body.position.z + f.body.velocity.z * dt};
    GroundSample nextGround = query(nextPos.x, nextPos.z);
    if (nextGround.glacier) {
      f.body.velocity = {0, 0, 0};
      nextPos = f.body.position;
      nextGround = query(nextPos.x, nextPos.z);
    }

    float speed = std::hypot(f.body.velocity.x, f.body.velocity.z);

    // 2. Smooth facing turn aligned with velocity or desiredFacing (no crabbing).
    V3 wantFacing = speed > 0.08f
                        ? V3{f.body.velocity.x / speed, 0.f, f.body.velocity.z / speed}
                        : safeUnit({intent.desiredFacing.x, 0.f, intent.desiredFacing.z},
                                   f.body.facing);
    V3 curFlat = safeUnit({f.body.facing.x, 0.f, f.body.facing.z}, {0, 0, -1});
    float crossY = curFlat.z * wantFacing.x - curFlat.x * wantFacing.z;
    float dotF = std::clamp(curFlat.x * wantFacing.x + curFlat.z * wantFacing.z, -1.f, 1.f);
    float turnAngle = std::atan2(crossY, dotF);
    float maxTurn = (kind_ == HighlandsRigKind::CragHornGrazer ? 2.4f : 4.2f) * dt;
    float stepTurn = std::clamp(turnAngle, -maxTurn, maxTurn);
    float ct = std::cos(stepTurn), st = std::sin(stepTurn);
    V3 newFlat = safeUnit({curFlat.x * ct + curFlat.z * st, 0.f,
                           -curFlat.x * st + curFlat.z * ct},
                          {0, 0, -1});

    // 3. Fit slope normal across the 4 footprints so the torso conforms to scree & ridges.
    const auto bind = highlands_detail::bindPositions(def);
    BodyFrame flatFrame{};
    flatFrame.up = {0, 1, 0};
    flatFrame.forward = newFlat;
    flatFrame.orthonormalize();

    std::array<GroundSample, 4> footGrounds{};
    float sumH = 0.f;
    V3 sumN{0, 0, 0};
    for (int i = 0; i < 4; ++i) {
      V3 rest = bind[size_t(def.limbs[size_t(i)].joints[3])];
      V3 wPos = nextPos + flatFrame.toWorldDir({rest.x, 0.f, rest.z});
      footGrounds[size_t(i)] = query(wPos.x, wPos.z);
      sumH += footGrounds[size_t(i)].height;
      sumN = sumN + footGrounds[size_t(i)].normal;
    }
    float meanFootH = 0.25f * sumH;
    // Slight slope-conforming body up (partial vertical gravity blend for natural posture).
    float slopeFollow = kind_ == HighlandsRigKind::CragHornGrazer ? 0.62f : 0.78f;
    V3 terrainN = safeUnit(sumN * 0.25f, {0, 1, 0});
    V3 targetUp = safeUnit(V3{0, 1, 0} * (1.f - slopeFollow) + terrainN * slopeFollow);
    float upAlpha = 1.f - std::exp(-10.f * dt);
    f.body.surfaceUp = safeUnit(f.body.surfaceUp * (1.f - upAlpha) + targetUp * upAlpha);
    f.body.gravityUp = {0, 1, 0};

    // Subtle gait vertical bob and spine pitch/roll (cadence scales with leg length).
    float strideFreq = kind_ == HighlandsRigKind::CragHornGrazer       ? 1.55f
                       : kind_ == HighlandsRigKind::ScreeBurrowScavenger ? 3.85f
                                                                          : 4.50f;
    float movingBlend = highlands_detail::smoothstep(0.04f, 0.22f, speed);
    gaitCycle_ += dt * strideFreq * (0.55f + 0.85f * std::min(1.6f, speed / std::max(0.25f, maxSpeed * 0.50f))) * movingBlend;
    if (gaitCycle_ >= 1000.f)
      gaitCycle_ -= 1000.f;

    float bob = movingBlend * def.standHeight * 0.022f *
                std::sin(gaitCycle_ * 4.f * cliff_flight::pi);
    float crouchDrop = intent.crouch * def.standHeight * 0.14f;
    // Slight hip drop when marmot sits back onto hind paws in sentinel perch.
    float perchDrop = (kind_ == HighlandsRigKind::GlacierFrostMarmot)
                          ? perchBlend_ * 0.018f
                          : 0.f;

    f.body.position = {nextPos.x, meanFootH + bob - crouchDrop - perchDrop, nextPos.z};
    f.body.facing = safeUnit(
        newFlat - f.body.surfaceUp * dot(newFlat, f.body.surfaceUp), {0, 0, -1});
    f.body.frame.up = f.body.surfaceUp;
    f.body.frame.forward = f.body.facing;
    f.body.frame.orthonormalize();

    // 4. Classify behavioral state for diagnostics & tests.
    if (kind_ == HighlandsRigKind::GlacierFrostMarmot) {
      f.behaviour = uint16_t(perchBlend_ > 0.45f
                                 ? HighlandsBehaviour::SentinelPerch
                                 : (speed > 0.12f ? HighlandsBehaviour::Scurry
                                                  : HighlandsBehaviour::AlertPause));
    } else if (kind_ == HighlandsRigKind::ScreeBurrowScavenger) {
      f.behaviour = uint16_t(speed > 0.12f ? HighlandsBehaviour::Skitter
                                           : HighlandsBehaviour::AlertPause);
    } else {
      f.behaviour = uint16_t(speed > 1.1f      ? HighlandsBehaviour::Trot
                             : speed > 0.10f   ? HighlandsBehaviour::Walk
                             : grazeBlend_ > .4f ? HighlandsBehaviour::Graze
                                                 : HighlandsBehaviour::SlopeStance);
    }

    // 5. Spine, neck, head, and tail articulation (local rotations on SkeletonDef).
    const float t = f.behaviourClock + phaseOffset_;
    const float breath = std::sin(t * 2.15f);
    Rotations local{};
    using highlands_detail::quatEuler;

    if (kind_ == HighlandsRigKind::CragHornGrazer) {
      float swayYaw = movingBlend * 0.055f * std::sin(gaitCycle_ * 2.f * cliff_flight::pi);
      float graze = grazeBlend_ * (1.f - 0.85f * movingBlend);
      float alert = alertBlend_;
      // Neck & head pitch down to graze alpine cushions, or lift & scan alertly.
      float neckPitch = -0.58f * graze + 0.16f * alert + 0.04f * std::sin(t * 1.1f);
      float headPitch = -0.34f * graze + 0.10f * alert + lookPitch_ * 0.5f +
                        0.05f * std::sin(t * 2.7f) * graze;
      float headYaw = lookYaw_ * (0.45f + 0.55f * alert) +
                      0.14f * std::sin(t * 0.68f) * (1.f - 0.5f * graze);
      local[1] = quatEuler(0.02f * breath, -swayYaw * 0.6f, 0.f);     // pelvis
      local[2] = quatEuler(-0.02f * graze, swayYaw, 0.02f * swayYaw); // spine
      local[3] = quatEuler(-0.05f * graze + 0.015f * breath, swayYaw * 0.7f, 0.f); // chest
      local[4] = quatEuler(neckPitch, headYaw * 0.45f, 0.f);          // neck
      local[5] = quatEuler(headPitch, headYaw * 0.55f, -headYaw * 0.10f); // head + horns
      // Occasional alpine tail flick
      float tailFlick = 0.16f * std::sin(t * 3.4f) *
                        highlands_detail::smoothstep(0.65f, 0.95f, std::sin(t * 0.55f));
      local[6] = quatEuler(0.08f + 0.06f * movingBlend, tailFlick, 0.f);
      local[7] = quatEuler(0.10f, tailFlick * 1.4f, 0.f);
    } else if (kind_ == HighlandsRigKind::ScreeBurrowScavenger) {
      float skitterWave = std::sin(gaitCycle_ * 2.f * cliff_flight::pi);
      float flexYaw = movingBlend * 0.16f * skitterWave;
      float pauseLift = (1.f - movingBlend) * (0.14f + 0.12f * alertBlend_);
      float scanYaw = (1.f - movingBlend) * (0.28f * std::sin(t * 1.35f) + lookYaw_ * 0.55f);
      local[1] = quatEuler(-0.05f * pauseLift, -flexYaw * 0.8f, 0.f);
      local[2] = quatEuler(0.09f * pauseLift, flexYaw, 0.04f * flexYaw);
      local[3] = quatEuler(0.11f * pauseLift, flexYaw * 0.7f, 0.f);
      local[4] = quatEuler(0.10f * pauseLift + lookPitch_ * 0.35f, scanYaw * 0.5f, 0.f);
      local[5] = quatEuler(0.06f * pauseLift + 0.04f * breath, scanYaw * 0.5f, 0.f);
      local[6] = quatEuler(0.05f * movingBlend, -flexYaw * 1.3f, 0.f);
      local[7] = quatEuler(0.08f * movingBlend, -flexYaw * 1.8f, 0.f);
    } else {
      // Glacier-Frost Marmot: sentinel upright perch OR rapid quadruped scree scurry!
      float p = perchBlend_ * (1.f - movingBlend);
      float scurryWave = std::sin(gaitCycle_ * 2.f * cliff_flight::pi);
      float flexPitch = movingBlend * 0.10f * scurryWave;
      float scanYaw = (0.34f * std::sin(t * 1.15f) + 0.12f * std::sin(t * 2.9f) +
                       lookYaw_ * 0.5f) * (0.35f + 0.65f * p);
      // Root/pelvis pitches back onto haunches; spine & chest erect vertically;
      // head counter-pitches forward so eyes stay level scanning the moraine!
      local[0] = quatEuler(0.28f * p, 0.f, 0.f);
      local[1] = quatEuler(-0.08f * p, 0.f, 0.f);
      local[2] = quatEuler(0.26f * p + flexPitch, 0.06f * scurryWave * movingBlend, 0.f);
      local[3] = quatEuler(0.22f * p - flexPitch * 0.5f, scanYaw * 0.25f, 0.f);
      local[4] = quatEuler(-0.34f * p + 0.05f * breath, scanYaw * 0.45f, 0.f);
      local[5] = quatEuler(-0.32f * p + lookPitch_ * 0.35f, scanYaw * 0.35f, -scanYaw * 0.08f);
      // Ringed tail anchors behind as counterbalance in sentinel perch, bobs on scurry.
      local[6] = quatEuler(-0.24f * p + 0.10f * scurryWave * movingBlend,
                           0.08f * std::sin(t * 1.8f), 0.f);
      local[7] = quatEuler(-0.14f * p + 0.12f * scurryWave * movingBlend,
                           0.14f * std::sin(t * 1.8f - 0.6f), 0.f);
    }

    // Run forward kinematics for spine/neck/head/tail & hip/shoulder sockets.
    forwardKinematics(def, f, local);

    // Slope-reach compliance: on steep moraine slopes or long strides, lower
    // the body slightly (just like a mountain goat crouching into a slope) so
    // every downhill planted hoof/paw stays well within FABRIK leg reach.
    {
      float extraDrop = 0.f;
      for (int i = 0; i < 4; ++i) {
        const auto &ft = f.feet[size_t(i)];
        if (ft.state != FootPhase::Planted)
          continue;
        const auto &limb = def.limbs[size_t(i)];
        V3 hipPos = f.joint[size_t(limb.joints[0])];
        V3 target = ft.contact;
        GroundSample gPin = query(target.x, target.z);
        target.y = gPin.height;
        float d = length(target - hipPos);
        float maxComfort = limb.reach * 0.985f;
        if (d > maxComfort)
          extraDrop = std::max(extraDrop, d - maxComfort + 0.008f);
      }
      if (extraDrop > 0.f) {
        extraDrop = std::min(extraDrop, def.standHeight * 0.25f);
        f.body.position.y -= extraDrop;
        forwardKinematics(def, f, local);
      }
    }

    // 6. Four-leg FABRIK stepping & exact terrain hoof/paw grounding.
    const float duty = kind_ == HighlandsRigKind::CragHornGrazer ? 0.68f : 0.58f;
    const float stepLift = kind_ == HighlandsRigKind::CragHornGrazer      ? 0.14f
                           : kind_ == HighlandsRigKind::ScreeBurrowScavenger ? 0.065f
                                                                              : 0.042f;
    const float strideHorizon =
        kind_ == HighlandsRigKind::CragHornGrazer       ? 0.20f
        : kind_ == HighlandsRigKind::ScreeBurrowScavenger ? 0.085f
                                                          : 0.062f;

    for (int i = 0; i < 4; ++i) {
      auto &ft = f.feet[size_t(i)];
      const auto &limb = def.limbs[size_t(i)];
      V3 restFoot = bind[size_t(limb.joints[3])];
      // Nominal ground target under this hip/shoulder + velocity lead.
      V3 lead = f.body.velocity * (strideHorizon * movingBlend);
      V3 nominalWorld = f.body.position + flatFrame.toWorldDir({restFoot.x, 0.f, restFoot.z}) + lead;
      GroundSample gNom = query(nominalWorld.x, nominalWorld.z);
      V3 idealFoot{nominalWorld.x, gNom.height, nominalWorld.z};

      // Special case: Marmot sentinel upright perch tucks forepaws neatly against chest!
      if (kind_ == HighlandsRigKind::GlacierFrostMarmot && i < 2 &&
          perchBlend_ * (1.f - movingBlend) > 0.02f) {
        float p = perchBlend_ * (1.f - movingBlend);
        float s = (i == 0) ? -1.f : 1.f;
        // Tuck target right in front of the elevated chest.
        V3 chestPos = f.joint[3];
        BodyFrame chestFrame = f.rotation[3].toFrame();
        V3 tuckedWorld = chestPos +
                         chestFrame.toWorldDir({s * 0.046f, -0.055f, -0.088f});
        V3 footGoal = idealFoot * (1.f - p) + tuckedWorld * p;
        ft.target = footGoal;
        ft.contact = footGoal;
        ft.contactNormal = safeUnit(gNom.normal);
        ft.targetNormal = ft.contactNormal;
        ft.state = p > 0.35f ? FootPhase::Lifting : FootPhase::Planted;
        ft.load = p > 0.35f ? 0.f : 0.25f;
        V3 poleLocal{s * 0.22f, -0.15f, 0.95f};
        solveLimbChain(def, bind, f, i, footGoal, ft.contactNormal, poleLocal,
                       f.body.frame, 2.55f);
        continue;
      }

      float ph = std::fmod(gaitCycle_ + gaitOffset(kind_, i), 1.f);
      if (ph < 0.f)
        ph += 1.f;
      ft.phase = ph;

      bool shouldSwing = (movingBlend > 0.15f) && (ph >= duty);
      // Natural stride cadence guard: never over-stretch a planted leg beyond
      // 95% of its anatomical reach on rapid skitters or steep scree.
      V3 hipNow = f.joint[size_t(limb.joints[0])];
      float plantedDist = length(ft.contact - hipNow);
      if (!shouldSwing && movingBlend > 0.15f && plantedDist > limb.reach * 0.94f)
        shouldSwing = true;
      // Also trigger a corrective step when standing if a foot drifted > 14% of leg reach.
      float drift = length({ft.contact.x - idealFoot.x, 0.f, ft.contact.z - idealFoot.z});
      if (!shouldSwing && movingBlend <= 0.15f && drift > limb.reach * 0.16f) {
        ft.contact = idealFoot;
        ft.contactNormal = safeUnit(gNom.normal);
        ++ft.contactSeq;
      }

      V3 footPos = ft.contact;
      if (shouldSwing) {
        float swingU = std::clamp((ph - duty) / std::max(0.05f, 1.f - duty), 0.f, 1.f);
        if (ft.state == FootPhase::Planted) {
          swingStart_[size_t(i)] = ft.contact;
          ft.state = FootPhase::Swinging;
        }
        swingGoal_[size_t(i)] = idealFoot;
        swingGoalNormal_[size_t(i)] = safeUnit(gNom.normal);
        float sSmooth = swingU * swingU * (3.f - 2.f * swingU);
        float arc = std::sin(swingU * cliff_flight::pi) * stepLift * movingBlend;
        V3 interp = swingStart_[size_t(i)] * (1.f - sSmooth) +
                    swingGoal_[size_t(i)] * sSmooth;
        GroundSample gMid = query(interp.x, interp.z);
        footPos = {interp.x, std::max(interp.y, gMid.height) + arc, interp.z};
        ft.target = swingGoal_[size_t(i)];
        ft.targetNormal = swingGoalNormal_[size_t(i)];
        ft.swingT = swingU;
        ft.load = 0.f;
      } else {
        if (ft.state != FootPhase::Planted) {
          // Touch down cleanly on queried terrain height with zero vertical gap.
          GroundSample gLand = query(swingGoal_[size_t(i)].x, swingGoal_[size_t(i)].z);
          ft.contact = {swingGoal_[size_t(i)].x, gLand.height, swingGoal_[size_t(i)].z};
          ft.contactNormal = safeUnit(gLand.normal);
          ft.state = FootPhase::Planted;
          ft.swingT = 0.f;
          ++ft.contactSeq;
        } else {
          // Keep planted hoof/paw locked strictly to terrain surface height.
          GroundSample gPin = query(ft.contact.x, ft.contact.z);
          ft.contact.y = gPin.height;
          ft.contactNormal = safeUnit(gPin.normal);
        }
        ft.target = ft.contact;
        ft.targetNormal = ft.contactNormal;
        ft.load = 0.25f;
        footPos = ft.contact;
      }

      float s = (limb.side == 0) ? -1.f : 1.f;
      V3 poleLocal = (i < 2) ? V3{s * 0.14f, 0.25f, 0.95f}
                             : V3{s * 0.16f, 0.20f, 0.96f};
      solveLimbChain(def, bind, f, i, footPos, ft.contactNormal, poleLocal,
                     f.body.frame, 2.35f);
    }
  }

  void step(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &world) override {
    auto query = [&](float x, float z) -> GroundSample {
      float h = world.heightSource ? world.heightSource(x, z) : 0.f;
      constexpr float eps = 0.08f;
      float hx = world.heightSource
                     ? world.heightSource(x + eps, z) - world.heightSource(x - eps, z)
                     : 0.f;
      float hz = world.heightSource
                     ? world.heightSource(x, z + eps) - world.heightSource(x, z - eps)
                     : 0.f;
      return {h, safeUnit({-hx, 2.f * eps, -hz}), false};
    };
    stepQuery(def, f, intent, query);
  }
};

// ---------------------------------------------------------------------------
// Stage 2 Point-Skeleton Drive: Thermal-Ridge Soarer
// Unfolds the perched raptor wings via real 4-bone articulated chains per wing
// with camber, thermal gliding, periodic 3-beat power flaps, banking roll,
// tail-fan rudder steering, horizon-stabilized head, and tucked talons.
// ---------------------------------------------------------------------------
class AlpineSoarerDrive : public Drive {
  float phaseOffset_ = 0.f;
  float wingSpanScale_ = 1.62f;

public:
  explicit AlpineSoarerDrive(float phaseOffset = 0.f)
      : phaseOffset_(phaseOffset) {}

  float wingSpanScale() const { return wingSpanScale_; }

  void evaluateAt(const SkeletonDef &def, CreatureFrame &f, float simTime,
                  float bankAngle, float thermalLift) {
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    f.body.position = {0, 0, 0};
    f.body.gravityUp = {0, 1, 0};
    f.body.surfaceUp = {0, 1, 0};
    f.body.facing = {0, 0, -1};
    f.body.frame.up = {0, 1, 0};
    f.body.frame.forward = {0, 0, -1};
    f.body.frame.orthonormalize();

    const float t = simTime + phaseOffset_;
    // Cycle between long calm thermal soaring (~75% of time) and occasional
    // 3-beat wing-flap surges (~25% of time).
    float cycle = std::fmod(std::abs(t * 0.14f), 1.f);
    float flapEnv = highlands_detail::smoothstep(0.72f, 0.80f, cycle) *
                    (1.f - highlands_detail::smoothstep(0.92f, 0.99f, cycle));
    float flapPhase = t * 5.2f;
    float soarFlex = std::sin(t * 1.35f) * 0.055f + 0.03f * thermalLift;
    float flapBeat = flapEnv * std::sin(flapPhase);
    float flapLag1 = flapEnv * std::sin(flapPhase - 0.55f);
    float flapLag2 = flapEnv * std::sin(flapPhase - 1.10f);

    f.behaviour = uint16_t(flapEnv > 0.25f ? HighlandsBehaviour::ThermalFlap
                                           : HighlandsBehaviour::ThermalSoar);
    f.behaviourClock = simTime;

    using highlands_detail::quatEuler;
    const auto bind = highlands_detail::bindPositions(def);
    Rotations local{};

    // Pitch body forward into sleek horizontal flight (-0.88 rad about X) + bank roll.
    const float flightPitch = -0.88f + 0.04f * flapBeat;
    const float bank = std::clamp(bankAngle, -0.55f, 0.55f);
    local[0] = quatEuler(flightPitch, 0.f, bank);                 // root
    local[1] = quatEuler(0.06f, 0.f, -bank * 0.08f);              // pelvis
    local[2] = quatEuler(-0.04f, 0.f, 0.f);                       // chest
    // Counter-pitch neck & head so eagle gazes level across the cliffs!
    local[3] = quatEuler(0.46f, -bank * 0.35f, -bank * 0.25f);    // neck
    local[4] = quatEuler(0.38f, 0.10f * std::sin(t * 0.85f) - bank * 0.25f,
                         -bank * 0.45f);                          // head

    // Tail fan: level into airflow, pitch for thermal trim, twist & fan for rudder!
    float rudderRoll = bank * 0.55f;
    float tailPitch = 0.22f - 0.12f * thermalLift - 0.06f * flapBeat;
    local[5] = quatEuler(tailPitch, -bank * 0.18f, rudderRoll);   // tail.base
    local[6] = quatEuler(0.08f, 0.f, 0.f);                        // tail.mid
    float fanSpread = 0.24f + 0.12f * std::abs(bank) + 0.08f * thermalLift;
    local[7] = quatEuler(0.f, -fanSpread, 0.04f);                 // tail.L
    local[8] = quatEuler(0.f, fanSpread, -0.04f);                 // tail.R

    // Tuck legs & talons neatly aft along the under-tail coverts in flight.
    for (int side = 0; side < 2; ++side) {
      int baseJ = 17 + side * 3;
      local[size_t(baseJ + 0)] = quatEuler(1.18f, 0.f, 0.f);
      local[size_t(baseJ + 1)] = quatEuler(0.45f, 0.f, 0.f);
      local[size_t(baseJ + 2)] = quatEuler(0.30f, 0.f, 0.f);
    }

    // Run spine/tail/leg FK first so chest world position/orientation is ready.
    forwardKinematics(def, f, local);

    // Articulate both 4-bone wing chains cleanly from folded bind pose into
    // wide, cambered thermal-soaring wings (shoulder -> elbow -> wrist -> primary).
    const BodyFrame chestFrame = f.rotation[2].toFrame();
    const Quat chestQ = f.rotation[2];

    for (int side = 0; side < 2; ++side) {
      const float s = side ? 1.f : -1.f;
      const int wBase = side ? 13 : 9;
      // Target wing segment directions in chest-local frame (remember chest is pitched
      // horizontal along -Z, so chest's +Y points up-aft; we express targets in
      // body-horizontal flight frame and convert into chest-local!).
      BodyFrame flightFrame{};
      flightFrame.up = {0, 1, 0};
      flightFrame.forward = {0, 0, -1};
      flightFrame.orthonormalize();
      Quat bankQ = quatEuler(0.f, 0.f, bank);
      BodyFrame bankedFlight = bankQ.toFrame();

      // Segment directions in banked flight frame:
      // 0: shoulder->elbow (inner arm: lateral + slight forward sweep + dihedral)
      // 1: elbow->wrist    (forearm: wide lateral + gentle camber arch)
      // 2: wrist->primary  (outer primaries: lateral + slight aft sweep + upturned tips)
      // 3: primary tip orientation (cambered aeroelastic tip)
      float dihedral = 0.14f + soarFlex + 0.34f * flapBeat;
      float midLift = 0.05f + soarFlex * 1.2f + 0.44f * flapLag1;
      float tipLift = 0.15f + soarFlex * 1.6f + 0.52f * flapLag2;

      std::array<V3, 3> targetDirs{
          safeUnit({s * 0.94f, dihedral, -0.18f}),
          safeUnit({s * 0.97f, midLift, 0.04f}),
          safeUnit({s * 0.93f, tipLift, 0.18f})};

      // Place shoulder socket slightly proud of chest ribcage.
      V3 shldRest = def.joints[size_t(wBase)].rest;
      f.joint[size_t(wBase)] = f.joint[2] + chestFrame.toWorldDir(shldRest);
      V3 bankedUp = bankedFlight.up;

      auto wingFrameQuat = [&](V3 bindSeg, V3 targetSpan, float camberAngle) -> Quat {
        V3 bSpan = safeUnit(bindSeg, {0, -1, 0});
        V3 bDorsalRaw{s, 0.25f, 0.f};
        V3 bDorsal = safeUnit(bDorsalRaw - bSpan * dot(bDorsalRaw, bSpan), {0, 1, 0});
        V3 bChord = safeUnit(cross(bDorsal, bSpan), {0, 0, 1});

        V3 tSpan = safeUnit(targetSpan, {s, 0, 0});
        V3 tDorsal = safeUnit(bankedUp - tSpan * dot(bankedUp, tSpan), {0, 1, 0});
        V3 tChord = safeUnit(cross(tDorsal, tSpan), {0, 0, 1});

        // Apply aerodynamic camber twist around tSpan.
        float cc = std::cos(camberAngle), sc = std::sin(camberAngle);
        V3 dTwisted = safeUnit(tDorsal * cc + tChord * sc, tDorsal);
        V3 cTwisted = safeUnit(cross(dTwisted, tSpan), tChord);

        // R = T * B^T maps bind basis (bSpan, bDorsal, bChord) -> (tSpan, dTwisted, cTwisted).
        auto col = [&](V3 e) {
          return tSpan * dot(bSpan, e) + dTwisted * dot(bDorsal, e) +
                 cTwisted * dot(bChord, e);
        };
        BodyFrame bf{};
        bf.right = col({1, 0, 0});
        bf.up = col({0, 1, 0});
        bf.forward = col({0, 0, -1});
        bf.orthonormalize();
        return Quat::fromFrame(bf);
      };

      for (int k = 0; k < 3; ++k) {
        int ja = wBase + k;
        int jb = wBase + k + 1;
        V3 bindSeg = bind[size_t(jb)] - bind[size_t(ja)];
        float segLen = length(bindSeg) * wingSpanScale_;
        V3 dirWorld = bankedFlight.toWorldDir(targetDirs[size_t(k)]);
        float camberTwist = s * (-0.10f - 0.16f * flapLag1 * float(k + 1) * 0.33f);
        f.rotation[size_t(ja)] = wingFrameQuat(bindSeg, dirWorld, camberTwist);
        f.joint[size_t(jb)] = f.joint[size_t(ja)] + dirWorld * segLen;
      }
      // Tip bone inherits outer primary orientation with slight upturned feather curl.
      V3 tipDir = bankedFlight.toWorldDir(safeUnit({s * 0.88f, tipLift + 0.14f, 0.24f}));
      V3 lastBind = bind[size_t(wBase + 3)] - bind[size_t(wBase + 2)];
      f.rotation[size_t(wBase + 3)] = wingFrameQuat(lastBind, tipDir, s * -0.06f);
    }

    // Keep chestQ referenced cleanly (avoids unused warning).
    (void)chestQ;

    // Feet in flight are Airborne (Lifting / tucked).
    for (int i = 0; i < 2; ++i) {
      f.feet[size_t(i)].contact = f.joint[size_t(19 + i * 3)];
      f.feet[size_t(i)].target = f.feet[size_t(i)].contact;
      f.feet[size_t(i)].state = FootPhase::Lifting;
      f.feet[size_t(i)].load = 0.f;
    }
  }

  void step(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &) override {
    ++f.tick;
    float t = float(f.tick) * cliff_flight::dt;
    float bank = std::clamp(intent.desiredFacing.x * 0.45f, -0.45f, 0.45f);
    evaluateAt(def, f, t, bank, 0.35f + 0.4f * intent.urgency);
  }
};

} // namespace creature

namespace planet::highlands_fauna {

namespace detail {

struct WeightAccum {
  std::array<int, 4> j{0, 0, 0, 0};
  std::array<float, 4> w{0.f, 0.f, 0.f, 0.f};

  void add(int joint, float weight) {
    if (weight <= 1e-6f || joint < 0 || joint >= creature::maxJoints)
      return;
    for (int i = 0; i < 4; ++i) {
      if (w[size_t(i)] > 0.f && j[size_t(i)] == joint) {
        w[size_t(i)] += weight;
        return;
      }
    }
    int slot = 0;
    for (int i = 1; i < 4; ++i)
      if (w[size_t(i)] < w[size_t(slot)])
        slot = i;
    if (weight > w[size_t(slot)]) {
      j[size_t(slot)] = joint;
      w[size_t(slot)] = weight;
    }
  }

  pbr_asset::SkinVertex finalize(int fallbackJoint = 0) const {
    pbr_asset::SkinVertex out{};
    float sum = w[0] + w[1] + w[2] + w[3];
    if (sum <= 1e-6f) {
      out.joints[0] = uint16_t(fallbackJoint);
      out.weights[0] = 1.f;
      return out;
    }
    float inv = 1.f / sum;
    for (int i = 0; i < 4; ++i) {
      out.joints[i] = uint16_t(std::clamp(j[size_t(i)], 0, creature::maxJoints - 1));
      out.weights[i] = w[size_t(i)] * inv;
    }
    return out;
  }
};

inline float pointSegDist2(V3 p, V3 a, V3 b, float &outT) {
  V3 ab = b - a;
  float len2 = dot(ab, ab);
  if (len2 < 1e-10f) {
    outT = 0.f;
    V3 d = p - a;
    return dot(d, d);
  }
  outT = std::clamp(dot(p - a, ab) / len2, 0.f, 1.f);
  V3 q = a + ab * outT;
  V3 d = p - q;
  return dot(d, d);
}

inline void addCapsuleChain(WeightAccum &acc,
                            const std::array<V3, creature::maxJoints> &bind,
                            const int *joints, int count, V3 p, float sigma,
                            float scale = 1.f) {
  if (scale <= 1e-5f || count < 1)
    return;
  if (count == 1) {
    acc.add(joints[0], scale);
    return;
  }
  float inv2s2 = 0.5f / (sigma * sigma);
  for (int k = 0; k < count - 1; ++k) {
    float t = 0.f;
    float d2 = pointSegDist2(p, bind[size_t(joints[k])],
                             bind[size_t(joints[k + 1])], t);
    float w = scale * std::exp(-d2 * inv2s2);
    acc.add(joints[k], w * (1.f - t));
    acc.add(joints[k + 1], w * t);
  }
}

inline void bindQuadrupedLimb(WeightAccum &acc,
                              const std::array<V3, creature::maxJoints> &bind,
                              const creature::LimbDef &limb, V3 p, float sigma,
                              float mask) {
  if (mask <= 1e-5f)
    return;
  int chain[4]{limb.joints[0], limb.joints[1], limb.joints[2], limb.joints[3]};
  addCapsuleChain(acc, bind, chain, 4, p, sigma, mask);
}

} // namespace detail

// ---------------------------------------------------------------------------
// In-memory smooth anatomical skin weight binding for all 4 cooked .pbrbin
// Highlands fauna packages (covers all LOD0/LOD1/LOD2 vertices seamlessly
// without mutating cooked .pbrbin files on disk).
// ---------------------------------------------------------------------------
inline void bindPackageSkin(pbr_asset::Package &pkg,
                            creature::HighlandsRigKind kind) {
  const auto &def = creature::highlandsSkeletonDef(kind);
  const auto bind = creature::highlands_detail::bindPositions(def);
  const size_t nBones = def.joints.size();

  pkg.bones.clear();
  pkg.bones.reserve(nBones);
  for (size_t i = 0; i < nBones; ++i) {
    pbr_asset::Bone b{};
    b.name = def.joints[i].name;
    b.parentIndex = def.joints[i].parent;
    b.bindPos = def.joints[i].rest;
    b.bindRot = {0, 0, 0, 1};
    b.bindScale = {1, 1, 1};
    b.inverseBindMatrix = pbr_asset::translationMatrix(bind[i] * -1.f);
    pkg.bones.push_back(std::move(b));
  }

  // Ensure the unfolded soaring wingspan is never frustum- or shadow-culled.
  if (kind == creature::HighlandsRigKind::ThermalRidgeSoarer)
    pkg.radius = std::max(pkg.radius, 1.65f);

  pkg.skinVertices.resize(pkg.vertices.size());
  using creature::highlands_detail::smoothstep;
  using detail::WeightAccum;

  for (size_t vi = 0; vi < pkg.vertices.size(); ++vi) {
    const V3 p = pkg.vertices[vi].pos;
    WeightAccum acc{};

    switch (kind) {
    case creature::HighlandsRigKind::CragHornGrazer: {
      // Legs below belly (Y < 0.62) split cleanly by front/rear (Z ~ 0.20) & side (X).
      float legHeight = 1.f - smoothstep(0.50f, 0.78f, p.y);
      float frontLegZ = 1.f - smoothstep(-0.02f, 0.16f, p.z);
      float rearLegZ = smoothstep(0.28f, 0.46f, p.z);
      float legMask = legHeight * std::max(frontLegZ, rearLegZ);

      // Tail isolated behind rump (Z > 0.65, Y > 0.54).
      float tailMask = smoothstep(0.64f, 0.72f, p.z) * smoothstep(0.50f, 0.64f, p.y) *
                       (1.f - smoothstep(0.06f, 0.12f, std::abs(p.x)));

      // Head + sweeping ribbed horns (Y > 1.15 OR Z < -0.50): rigid skull binding
      // so the curved horns never shear during grazing or alert scans!
      float hornHeadMask = std::max(
          smoothstep(1.14f, 1.24f, p.y),
          (1.f - smoothstep(-0.56f, -0.44f, p.z)) * smoothstep(0.95f, 1.10f, p.y));
      hornHeadMask *= (1.f - legMask);

      float bodyMask = std::max(0.f, 1.f - legMask - tailMask - hornHeadMask);

      if (legMask > 1e-4f) {
        int limbIdx = (p.z < 0.20f ? 0 : 2) + (p.x >= 0.f ? 1 : 0);
        detail::bindQuadrupedLimb(acc, bind, def.limbs[size_t(limbIdx)], p,
                                  0.13f, legMask);
      }
      if (tailMask > 1e-4f) {
        constexpr int tailChain[3]{1, 6, 7};
        detail::addCapsuleChain(acc, bind, tailChain, 3, p, 0.11f, tailMask);
      }
      if (hornHeadMask > 1e-4f) {
        // Blend base of horns/cranium slightly with neck near Y ~ 1.16.
        float rigid = smoothstep(1.16f, 1.28f, p.y);
        acc.add(5, hornHeadMask * (0.65f + 0.35f * rigid));
        acc.add(4, hornHeadMask * 0.35f * (1.f - rigid));
      }
      if (bodyMask > 1e-4f) {
        constexpr int spineChain[5]{1, 2, 3, 4, 5};
        detail::addCapsuleChain(acc, bind, spineChain, 5, p, 0.22f, bodyMask);
      }
      break;
    }

    case creature::HighlandsRigKind::ThermalRidgeSoarer: {
      // Separate the perched raptor into:
      // 1) Lower legs & talons (Y < 0.27, Z < 0.04)
      // 2) Tail fan (Z > 0.16, Y < 0.31, |X| < 0.095)
      // 3) Folded lateral wings (|X| > 0.055 along flanks, Y in [0.16, 0.62], Z in [-0.22, 0.34])
      // 4) Central torso, chest, neck, and head
      float legMask = (1.f - smoothstep(0.20f, 0.29f, p.y)) *
                      (1.f - smoothstep(-0.02f, 0.07f, p.z));
      float tailMask = smoothstep(0.15f, 0.24f, p.z) *
                       (1.f - smoothstep(0.22f, 0.34f, p.y)) *
                       (1.f - smoothstep(0.075f, 0.105f, std::abs(p.x))) *
                       (1.f - legMask);
      // Folded wings sit on the lateral flanks outside |X| ~ 0.068, sloping down-aft.
      float wingLineY = 0.44f - 0.72f * (p.z + 0.05f);
      float wingBandY = smoothstep(wingLineY - 0.18f, wingLineY - 0.05f, p.y) *
                        (1.f - smoothstep(wingLineY + 0.12f, wingLineY + 0.24f, p.y));
      float wingMask = smoothstep(0.058f, 0.105f, std::abs(p.x)) *
                       smoothstep(-0.24f, -0.14f, p.z) *
                       (1.f - smoothstep(0.28f, 0.37f, p.z)) *
                       wingBandY * (1.f - legMask) * (1.f - tailMask);
      // Keep the head & upper neck strictly wing-free.
      wingMask *= (1.f - smoothstep(0.56f, 0.65f, p.y));

      float bodyMask = std::max(0.f, 1.f - legMask - tailMask - wingMask);

      if (legMask > 1e-4f) {
        int baseJ = p.x < 0.f ? 17 : 20;
        int chain[3]{baseJ, baseJ + 1, baseJ + 2};
        detail::addCapsuleChain(acc, bind, chain, 3, p, 0.07f, legMask);
      }
      if (tailMask > 1e-4f) {
        float distal = smoothstep(0.24f, 0.35f, p.z);
        int sideJ = p.x < 0.f ? 7 : 8;
        float sideBlend = smoothstep(0.01f, 0.045f, std::abs(p.x)) * distal;
        acc.add(5, tailMask * (1.f - distal) * 0.65f);
        acc.add(6, tailMask * (1.f - sideBlend) * (0.35f + 0.65f * distal));
        acc.add(sideJ, tailMask * sideBlend);
      }
      if (wingMask > 1e-4f) {
        int wBase = p.x < 0.f ? 9 : 13;
        int wChain[4]{wBase, wBase + 1, wBase + 2, wBase + 3};
        detail::addCapsuleChain(acc, bind, wChain, 4, p, 0.085f, wingMask);
      }
      if (bodyMask > 1e-4f) {
        constexpr int spineChain[4]{1, 2, 3, 4};
        detail::addCapsuleChain(acc, bind, spineChain, 4, p, 0.12f, bodyMask);
      }
      break;
    }

    case creature::HighlandsRigKind::ScreeBurrowScavenger: {
      float legHeight = 1.f - smoothstep(0.18f, 0.31f, p.y);
      float frontLegZ = 1.f - smoothstep(-0.07f, 0.03f, p.z);
      float rearLegZ = smoothstep(0.05f, 0.14f, p.z);
      float legMask = legHeight * std::max(frontLegZ, rearLegZ);

      float tailMask = smoothstep(0.29f, 0.38f, p.z);
      float headMask = (1.f - smoothstep(-0.42f, -0.31f, p.z)) * (1.f - legMask);
      float bodyMask = std::max(0.f, 1.f - legMask - tailMask - headMask);

      if (legMask > 1e-4f) {
        int limbIdx = (p.z < 0.0f ? 0 : 2) + (p.x >= 0.f ? 1 : 0);
        detail::bindQuadrupedLimb(acc, bind, def.limbs[size_t(limbIdx)], p,
                                  0.085f, legMask);
      }
      if (tailMask > 1e-4f) {
        constexpr int tailChain[3]{1, 6, 7};
        detail::addCapsuleChain(acc, bind, tailChain, 3, p, 0.09f, tailMask);
      }
      if (headMask > 1e-4f) {
        float nose = 1.f - smoothstep(-0.46f, -0.37f, p.z);
        acc.add(5, headMask * (0.45f + 0.55f * nose));
        acc.add(4, headMask * 0.55f * (1.f - nose));
      }
      if (bodyMask > 1e-4f) {
        constexpr int spineChain[5]{1, 2, 3, 4, 5};
        detail::addCapsuleChain(acc, bind, spineChain, 5, p, 0.15f, bodyMask);
      }
      break;
    }

    case creature::HighlandsRigKind::GlacierFrostMarmot: {
      float legHeight = 1.f - smoothstep(0.11f, 0.19f, p.y);
      float frontLegZ = 1.f - smoothstep(-0.08f, -0.02f, p.z);
      float rearLegZ = smoothstep(-0.01f, 0.06f, p.z);
      float legMask = legHeight * std::max(frontLegZ, rearLegZ);

      float tailMask = smoothstep(0.14f, 0.21f, p.z);
      float headMask = (1.f - smoothstep(-0.24f, -0.17f, p.z)) *
                       smoothstep(0.20f, 0.28f, p.y) * (1.f - legMask);
      float bodyMask = std::max(0.f, 1.f - legMask - tailMask - headMask);

      if (legMask > 1e-4f) {
        int limbIdx = (p.z < -0.04f ? 0 : 2) + (p.x >= 0.f ? 1 : 0);
        detail::bindQuadrupedLimb(acc, bind, def.limbs[size_t(limbIdx)], p,
                                  0.055f, legMask);
      }
      if (tailMask > 1e-4f) {
        constexpr int tailChain[3]{1, 6, 7};
        detail::addCapsuleChain(acc, bind, tailChain, 3, p, 0.065f, tailMask);
      }
      if (headMask > 1e-4f) {
        float face = 1.f - smoothstep(-0.27f, -0.20f, p.z);
        acc.add(5, headMask * (0.45f + 0.55f * face));
        acc.add(4, headMask * 0.55f * (1.f - face));
      }
      if (bodyMask > 1e-4f) {
        constexpr int spineChain[5]{1, 2, 3, 4, 5};
        detail::addCapsuleChain(acc, bind, spineChain, 5, p, 0.095f, bodyMask);
      }
      break;
    }

    default:
      acc.add(0, 1.f);
      break;
    }

    pkg.skinVertices[vi] = acc.finalize(0);
  }
}

// ---------------------------------------------------------------------------
// Export model-local GPU skinning palette (size = def.joints.size() <= 48)
// directly consumable by PropInstance::boneMatrices & PropRenderer::setSkinning.
// ---------------------------------------------------------------------------
inline void evaluateBonePalette(const creature::SkeletonDef &def,
                                const creature::CreatureFrame &f,
                                creature::HighlandsRigKind kind,
                                std::vector<Matrix> &out,
                                float wingSpanScale = 1.62f,
                                V3 anchorOrigin = {0, 0, 0},
                                const cliff_flight::BodyFrame *anchorFrame = nullptr) {
  const auto bind = creature::highlands_detail::bindPositions(def);
  const Matrix id = pbr_asset::identityMatrix();
  const size_t n = std::min(def.joints.size(), size_t(creature::maxJoints));
  out.assign(n, id);

  creature::Quat invAnchor{0, 0, 0, 1};
  if (anchorFrame)
    invAnchor = creature::highlands_detail::quatInverse(
        creature::Quat::fromFrame(*anchorFrame));

  const float breath = 0.015f * std::sin(f.behaviourClock * 2.15f);

  for (size_t i = 0; i < n; ++i) {
    V3 p = anchorFrame
               ? anchorFrame->toLocalPoint(anchorOrigin, f.joint[i])
               : (f.joint[i] - anchorOrigin);
    creature::Quat q = anchorFrame
                           ? creature::detail::compose(invAnchor, f.rotation[i])
                           : f.rotation[i];
    auto pose = q.toFrame();

    V3 rx = pose.right;
    V3 ry = pose.up;
    V3 rz = pose.forward * -1.f;

    if (kind == creature::HighlandsRigKind::ThermalRidgeSoarer &&
        def.joints[i].role == creature::Role::Wing) {
      // Stretch along the exact posed wing-span direction so consecutive wing
      // bones join seamlessly with zero seam gaps and positive determinant (~1.25).
      V3 spanDir{};
      if ((i >= 9 && i <= 11) || (i >= 13 && i <= 15)) {
        V3 nextP = anchorFrame
                       ? anchorFrame->toLocalPoint(anchorOrigin, f.joint[i + 1])
                       : (f.joint[i + 1] - anchorOrigin);
        spanDir = cliff_flight::safeUnit(nextP - p, {i < 13 ? -1.f : 1.f, 0.f, 0.f});
      } else {
        V3 prevP = anchorFrame
                       ? anchorFrame->toLocalPoint(anchorOrigin, f.joint[i - 1])
                       : (f.joint[i - 1] - anchorOrigin);
        spanDir = cliff_flight::safeUnit(p - prevP, {i < 13 ? -1.f : 1.f, 0.f, 0.f});
      }
      constexpr float thick = 0.86f;
      auto stretch = [&](V3 c) {
        return c * thick + spanDir * (dot(c, spanDir) * (wingSpanScale - thick));
      };
      rx = stretch(rx);
      ry = stretch(ry);
      rz = stretch(rz);
    } else if (def.joints[i].role == creature::Role::Spine && i == 3) {
      // Subtle ribcage breathing expansion on chest bone.
      rx = rx * (1.f + breath);
      ry = ry * (1.f + breath * 0.65f);
    }

    V3 b = bind[i];
    V3 t = p - (rx * b.x + ry * b.y + rz * b.z);
    Matrix m{{{rx.x, rx.y, rx.z, 0.f,
               ry.x, ry.y, ry.z, 0.f,
               rz.x, rz.y, rz.z, 0.f,
               t.x,  t.y,  t.z,  1.f}}};
    bool ok = true;
    for (float v : m.e)
      ok &= std::isfinite(v);
    out[i] = ok ? m : id;
  }
}

// ---------------------------------------------------------------------------
// Glacier Exclusion & EcoBiome::montane / EcoBiome::talus Habitat Filter
// Strictly ZERO terrestrial fauna inside glacier ice faces!
// ---------------------------------------------------------------------------
inline float glacierCoverAt(Axis d) {
  if (d.y > 0.97) {
    double px = radius * d.x / d.y;
    double pz = radius * d.z / d.y;
    return watershed::iceTongue(float(px), float(pz)).cover;
  }
  return 0.f;
}

inline bool isGlacierIce(Axis d) { return glacierCoverAt(d) > 0.02f; }

struct HabitatSample {
  float elevation = 0.f;
  float waterLevel = 0.f;
  float slopeGrade = 0.f;
  float glacierIce = 0.f;
  float montane = 0.f;
  float talus = 0.f;
  bool suitableTerrestrial = false;
  bool suitableSoarer = false;
};

inline HabitatSample evaluateHabitat(const Geography &land, Axis d) {
  HabitatSample out{};
  d = normalized(d);
  auto g = land.terrain.ground({d.x, d.y, d.z}, 0.f);
  out.elevation = float(land.surfaceHeight(d));
  out.glacierIce = glacierCoverAt(d);

  // Surveyed watershed uses local river/tarn water level; global planet uses sea level 0.
  out.waterLevel = 0.f;
  if (d.y > 0.97) {
    double px = radius * d.x / d.y;
    double pz = radius * d.z / d.y;
    if (std::abs(px) < 24500. && std::abs(pz) < 24500.)
      out.waterLevel = watershed::level(float(pz));
  }

  // Local tangent slope grade over a 4 m footprint.
  Axis east = normalized(wedge(std::abs(d.z) < 0.95 ? Axis{0, 0, 1} : Axis{1, 0, 0}, d));
  Axis north = wedge(d, east);
  constexpr double span = 4.0;
  float hx = (land.elevation(normalized(d + east * (span / radius))) -
              land.elevation(normalized(d - east * (span / radius)))) /
             float(2. * span);
  float hz = (land.elevation(normalized(d + north * (span / radius))) -
              land.elevation(normalized(d - north * (span / radius)))) /
             float(2. * span);
  out.slopeGrade = std::hypot(hx, hz);

  V3 nrm = unit(d.render() - east.render() * hx - north.render() * hz);
  field::Ecology eco;
  field::vec3 pos{float(d.x), float(d.y), float(d.z)};
  field::vec3 nvec{nrm.x, nrm.y, nrm.z};
  float waterDepth = out.waterLevel - out.elevation;
  auto soil = eco.evaluateSoil(pos, nvec, out.elevation, out.slopeGrade, 0.f,
                               g.zone.x, g.zone.y, g.zone.z, waterDepth);
  auto biome = eco.evaluateBiome(soil, out.elevation, out.slopeGrade, waterDepth,
                                 g.zone.y, 0.5f, 0.5f);
  out.montane = biome.montane;
  out.talus = biome.talus;

  // Strictly exclude glacier ice faces, underwater terrain, and sheer vertical walls.
  bool dryLand = out.elevation > out.waterLevel + 0.35f;
  bool notGlacier = out.glacierIce <= 0.02f;
  bool walkableSlope = out.slopeGrade < 0.95f;
  bool alpineZone = (out.montane + out.talus > 0.04f) || out.elevation > 40.f;
  out.suitableTerrestrial = dryLand && notGlacier && walkableSlope && alpineZone;
  out.suitableSoarer = (out.elevation > out.waterLevel + 25.f) || out.glacierIce > 0.f;
  return out;
}

// ---------------------------------------------------------------------------
// Per-instance Highlands Fauna Controller used by planet::highlands::Layer.
// Drives persistent Stage 2 point-skeleton simulation (AlpineQuadrupedDrive or
// AlpineSoarerDrive) with exact terrain hoof/paw grounding, glacier repulsion,
// and live ecosystem/Cliff-Runner stimulus response.
// ---------------------------------------------------------------------------
struct FaunaController {
  creature::HighlandsRigKind kind = creature::HighlandsRigKind::CragHornGrazer;
  creature::CreatureFrame frame{};
  creature::AlpineQuadrupedDrive quadruped;
  creature::AlpineSoarerDrive soarer;
  bool initialized = false;
  double lastTime = -1.e9;
  float phaseOffset = 0.f;
  bool sentinelSite = false; // True when marmot perches on a moraine lichen boulder

  explicit FaunaController(
      creature::HighlandsRigKind k = creature::HighlandsRigKind::CragHornGrazer,
      float phase = 0.f, bool sentinel = false)
      : kind(k), quadruped(k, phase), soarer(phase), phaseOffset(phase),
        sentinelSite(sentinel) {}

  template <class GroundHeightFn, class GlacierFn>
  void updateTerrestrial(double simTime, const Axis &anchorFoot, const V3 &up,
                         const V3 &back, float scale,
                         GroundHeightFn &&groundAt, GlacierFn &&glacierAt,
                         const Axis *observerD, const V3 *observerVel,
                         std::vector<Matrix> &outPalette,
                         Axis &outWorldFoot, V3 &outUp, V3 &outBack) {
    const auto &def = creature::highlandsSkeletonDef(kind);
    V3 radial = normalized(anchorFoot).render();
    V3 baseUp = unit(up);
    V3 baseBack = unit(back - baseUp * dot(baseUp, back));
    V3 baseRight = unit(cross(baseUp, baseBack));
    const double invScale = 1.0 / std::max(0.15, double(scale));

    auto localToPlanet = [&](float lx, float lz) -> Axis {
      return anchorFoot + axis(baseRight * (lx * scale) + baseBack * (lz * scale));
    };

    auto queryObj = [&](float lx, float lz) -> creature::AlpineQuadrupedDrive::GroundSample {
      Axis wPt = localToPlanet(lx, lz);
      Axis n = normalized(wPt);
      double h = groundAt(n);
      Axis surfPt = n * (radius + h);
      double dy = inner(surfPt - anchorFoot, axis(radial)) * invScale;
      float clampedY = float(std::clamp(dy, -0.55 * double(def.standHeight),
                                        0.55 * double(def.standHeight)));
      constexpr float eps = 0.14f;
      Axis nX1 = normalized(localToPlanet(lx + eps, lz));
      Axis nX0 = normalized(localToPlanet(lx - eps, lz));
      Axis nZ1 = normalized(localToPlanet(lx, lz + eps));
      Axis nZ0 = normalized(localToPlanet(lx, lz - eps));
      float hx = float((groundAt(nX1) - groundAt(nX0)) * invScale);
      float hz = float((groundAt(nZ1) - groundAt(nZ0)) * invScale);
      V3 nrm = cliff_flight::safeUnit({-hx, 2.f * eps, -hz});
      return {clampedY, nrm, glacierAt(n)};
    };

    // Ecosystem stimulus: detect approaching Cliff Runner or observer.
    float obsDist = 1e6f;
    V3 toObsLocal{0, 0, -1};
    bool obsApproaching = false;
    if (observerD) {
      V3 delta = (*observerD - anchorFoot).render();
      obsDist = std::sqrt(dot(delta, delta));
      if (obsDist > 1e-3f) {
        V3 dirW = delta * (1.f / obsDist);
        toObsLocal = {dot(dirW, baseRight), dot(dirW, baseUp), dot(dirW, baseBack)};
        if (observerVel)
          obsApproaching = obsDist < 42.f && dot(*observerVel, dirW) < -2.2f;
      }
    }

    const float t = float(simTime) + phaseOffset;
    creature::Intent intent{};
    intent.desiredFacing = {0, 0, -1};
    float lookYaw = std::clamp(std::atan2(toObsLocal.x, -toObsLocal.z), -0.75f, 0.75f);
    float lookPitch = std::clamp(toObsLocal.y * 0.45f, -0.35f, 0.35f);

    if (kind == creature::HighlandsRigKind::CragHornGrazer) {
      // Alternate calm alpine grazing with alert head-up ridge stance & gentle pacing.
      float cycle = std::fmod(std::abs(t * 0.085f), 1.f);
      bool alert = obsDist < 28.f || obsApproaching;
      float graze = alert ? 0.f : (cycle < 0.52f ? 0.88f : 0.15f);
      float pace = (!alert && cycle > 0.70f && cycle < 0.90f) ? 0.42f : 0.f;
      quadruped.setTargets(graze, 0.f, alert ? 0.9f : 0.15f,
                           alert ? lookYaw : 0.25f * std::sin(t * 0.45f),
                           alert ? lookPitch : 0.f);
      intent.desiredVelocity = {0.f, 0.f, -pace};
    } else if (kind == creature::HighlandsRigKind::ScreeBurrowScavenger) {
      // Agile darting bursts between talus rocks followed by alert upright pauses.
      float cycle = std::fmod(std::abs(t * 0.16f), 1.f);
      bool darting = (cycle < 0.55f) || obsApproaching;
      float speed = darting ? (obsApproaching ? 1.35f : 0.78f) : 0.f;
      quadruped.setTargets(0.f, 0.f, darting ? 0.25f : 0.85f,
                           obsDist < 22.f ? lookYaw : 0.35f * std::sin(t * 1.1f),
                           obsDist < 22.f ? lookPitch : 0.05f);
      intent.desiredVelocity = {0.f, 0.f, -speed};
    } else {
      // Glacier-Frost Marmot: sentinel upright perch on boulders/scree vs brisk scurry.
      float cycle = std::fmod(std::abs(t * 0.12f), 1.f);
      bool perched = sentinelSite || obsDist < 26.f || (cycle < 0.68f);
      float perch = perched ? 1.f : 0.f;
      float scurry = perched ? 0.f : 0.58f;
      quadruped.setTargets(0.f, perch, perched ? 0.90f : 0.20f,
                           obsDist < 24.f ? lookYaw : 0.42f * std::sin(t * 0.95f),
                           obsDist < 24.f ? lookPitch : 0.08f);
      intent.desiredVelocity = {0.f, 0.f, -scurry};
    }

    // Keep quadruped centered on its authored/wild site anchor while stepping
    // cleanly through full FABRIK gait & terrain contact cycles.
    auto stepCentered = [&]() {
      quadruped.stepQuery(def, frame, intent, queryObj);
      V3 shift{frame.body.position.x, 0.f, frame.body.position.z};
      quadruped.shiftHorizontal(frame, shift);
    };

    double delta = simTime - lastTime;
    if (!initialized || delta < -0.001 || delta > 1.5) {
      quadruped.initialize(def, frame, queryObj, {0, 0, 0}, {0, 0, -1});
      int warmTicks = 36 + (int(std::floor(std::abs(simTime * 12.0 + double(phaseOffset) * 19.0))) % 60);
      for (int k = 0; k < warmTicks; ++k)
        stepCentered();
      initialized = true;
    } else if (delta > 1e-4) {
      int steps = std::clamp(int(std::round(delta / double(cliff_flight::dt))), 1, 24);
      for (int k = 0; k < steps; ++k)
        stepCentered();
    }
    lastTime = simTime;

    evaluateBonePalette(def, frame, kind, outPalette);
    outWorldFoot = anchorFoot;
    outUp = radial;
    outBack = unit(baseBack - radial * dot(radial, baseBack));
  }

  void updateSoarer(double simTime, const Axis &orbitCenterFoot, const V3 &orbitUp,
                    const V3 &orbitBack, float orbitRadius, float orbitSpeed,
                    std::vector<Matrix> &outPalette,
                    Axis &outWorldFoot, V3 &outUp, V3 &outBack) {
    const auto &def = creature::highlandsSkeletonDef(kind);
    double a = std::remainder(double(orbitSpeed) * simTime + double(phaseOffset),
                              2.0 * pi);
    V3 x = unit(cross(orbitUp, orbitBack));
    V3 z = orbitBack;
    float rx = orbitRadius;
    float rz = orbitRadius * 1.45f;
    // Gentle thermal climb & banking ellipse around basalt cliffs and alpine peaks.
    // Scale vertical climb amplitude to orbit radius so pitch stays graceful (<= 8 deg).
    float climbAmp = std::min(3.4f, orbitRadius * 0.08f);
    outWorldFoot = orbitCenterFoot +
                   axis(x * (rx * float(std::sin(a))) +
                        z * (rz * float(std::cos(a))) +
                        orbitUp * float(double(climbAmp) * std::sin(a * 2.0)));
    V3 vel = x * float(rx * std::cos(a)) - z * float(rz * std::sin(a)) +
             orbitUp * float(2.0 * double(climbAmp) * std::cos(a * 2.0));
    outBack = unit(vel) * -1.f;
    V3 side = unit(cross(orbitUp, outBack));
    outUp = unit(cross(outBack, side));

    float bankAngle = float(0.28 + 0.16 * std::cos(2.0 * a));
    float thermalLift = float(0.5 + 0.5 * std::cos(2.0 * a));
    soarer.evaluateAt(def, frame, float(simTime), bankAngle, thermalLift);
    evaluateBonePalette(def, frame, kind, outPalette, soarer.wingSpanScale());
    initialized = true;
    lastTime = simTime;
  }
};

} // namespace planet::highlands_fauna
