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

enum class JungleRigKind : uint8_t {
  DappledForestGrazer = 0,
  CanopyWingGlider,
  CreekCrestAmphibian,
  IridescentJungleBeetle,
  Count
};

enum class JungleBehaviour : uint16_t {
  Graze = 0,
  Walk,
  Trot,
  AlertScan,
  CanopySoar,
  CanopyFlap,
  LimbPerch,
  CreekCrouch,
  CreekHop,
  CreekSwim,
  SplashDive,
  TripodCrawl
};

namespace jungle_detail {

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

inline void addLimbChain(SkeletonDef &d, std::array<V3, maxJoints> &world,
                         int parentJoint, int limbIndex, int side,
                         int mirrorLimb, const std::array<V3, 4> &pts,
                         const std::array<float, 4> &radii,
                         const std::array<const char *, 4> &parts,
                         const char *prefix, float adhesionN = 0.f) {
  constexpr std::array<Role, 4> roles{Role::Coxa, Role::Femur, Role::Tibia,
                                      Role::Foot};
  LimbDef limb{};
  limb.count = 4;
  limb.side = uint8_t(side);
  limb.mirror = int8_t(mirrorLimb);
  limb.restFoot = pts[3];
  limb.adhesionN = adhesionN;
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

inline void solveLimbFabrik(const SkeletonDef &def,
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
  int footJ = limb.joints[size_t(n - 1)];
  V3 nLocal = safeUnit(bodyFrame.toLocalDir(targetNormal), {0, 1, 0});
  Quat footTilt = detail::alignBone({0, 1, 0}, nLocal);
  f.rotation[size_t(footJ)] = detail::compose(bodyQ, footTilt);
}

} // namespace jungle_detail

// ---------------------------------------------------------------------------
// 1. Dappled Forest Grazer (1.35 m long, 1.44 m tall to ear tips, -Z forward).
//    26 joints (incl. articulated ear.L / ear.R + tail), 4 FABRIK limbs.
//    Measured directly from assets/jungle/cooked/dappled-forest-grazer.pbrbin.
// ---------------------------------------------------------------------------
inline SkeletonDef dappledForestGrazerDef() {
  SkeletonDef d{};
  d.species = "dappled-forest-grazer";
  d.mass = 58.f;
  d.bodyLength = 1.35f;
  d.standHeight = 0.82f;
  std::array<V3, maxJoints> w{};
  using jungle_detail::addJointWorld;
  using jungle_detail::addLimbChain;

  // Spine, neck, head, independent alert ears, tail (indices 0..9)
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.82f, 0.15f}, 0.16f);
  int pelvis = addJointWorld(d, w, "pelvis", root, Role::Pelvis, {0, 0.81f, 0.44f}, 0.15f);
  int spine = addJointWorld(d, w, "spine", root, Role::Spine, {0, 0.84f, 0.15f}, 0.16f);
  int chest = addJointWorld(d, w, "chest", spine, Role::Spine, {0, 0.79f, -0.16f}, 0.16f);
  int neck = addJointWorld(d, w, "neck", chest, Role::Neck, {0, 1.00f, -0.35f}, 0.09f);
  int head = addJointWorld(d, w, "head", neck, Role::Head, {0, 1.19f, -0.49f}, 0.09f);
  addJointWorld(d, w, "ear.L", head, Role::Head, {-0.088f, 1.24f, -0.365f}, 0.045f);
  addJointWorld(d, w, "ear.R", head, Role::Head, {0.088f, 1.24f, -0.365f}, 0.045f);
  int t0 = addJointWorld(d, w, "tail.root", pelvis, Role::Tail, {0, 0.84f, 0.59f}, 0.042f);
  addJointWorld(d, w, "tail.tip", t0, Role::Tail, {0, 0.63f, 0.64f}, 0.028f);

  const std::array<const char *, 4> fNames{"shld", "elbw", "wrst", "foot"};
  const std::array<const char *, 4> rNames{"hip", "knee", "hock", "foot"};
  const std::array<float, 4> fRad{0.068f, 0.048f, 0.036f, 0.034f};
  const std::array<float, 4> rRad{0.078f, 0.056f, 0.040f, 0.036f};

  // FL(0), FR(1), RL(2), RR(3) — exact measured hoof contacts in bind space
  addLimbChain(d, w, chest, 0, 0, 1,
               {V3{-0.086f, 0.720f, -0.130f}, V3{-0.079f, 0.489f, -0.093f},
                V3{-0.064f, 0.280f, -0.111f}, V3{-0.072f, 0.000f, -0.145f}},
               fRad, fNames, "FL");
  addLimbChain(d, w, chest, 1, 1, 0,
               {V3{0.086f, 0.720f, -0.130f}, V3{0.079f, 0.489f, -0.093f},
                V3{0.064f, 0.280f, -0.111f}, V3{0.070f, 0.000f, -0.153f}},
               fRad, fNames, "FR");
  addLimbChain(d, w, pelvis, 2, 0, 3,
               {V3{-0.105f, 0.735f, 0.455f}, V3{-0.102f, 0.520f, 0.525f},
                V3{-0.076f, 0.318f, 0.629f}, V3{-0.093f, 0.000f, 0.586f}},
               rRad, rNames, "RL");
  addLimbChain(d, w, pelvis, 3, 1, 2,
               {V3{0.105f, 0.735f, 0.455f}, V3{0.102f, 0.520f, 0.525f},
                V3{0.076f, 0.318f, 0.610f}, V3{0.094f, 0.000f, 0.542f}},
               rRad, rNames, "RR");
  return d;
}

// ---------------------------------------------------------------------------
// 2. Canopy-Wing Glider (0.95 m long, 0.46 m perched height, unfolds to ~1.3 m span).
//    32 joints: spine/head/leaf-rudder tail (8) + 2x4 wing bones (8) + 4x4 limbs (16).
//    Measured directly from assets/jungle/cooked/canopy-wing-glider.pbrbin.
// ---------------------------------------------------------------------------
inline SkeletonDef canopyWingGliderDef() {
  SkeletonDef d{};
  d.species = "canopy-wing-glider";
  d.mass = 2.8f;
  d.bodyLength = 0.95f;
  d.standHeight = 0.25f;
  std::array<V3, maxJoints> w{};
  using jungle_detail::addJointWorld;
  using jungle_detail::addLimbChain;

  // Spine, neck, head, leaf-rudder tail (indices 0..7)
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.250f, -0.105f}, 0.068f);
  int pelvis = addJointWorld(d, w, "pelvis", root, Role::Pelvis, {0, 0.242f, 0.015f}, 0.062f);
  int chest = addJointWorld(d, w, "chest", root, Role::Spine, {0, 0.272f, -0.195f}, 0.066f);
  int neck = addJointWorld(d, w, "neck", chest, Role::Neck, {0, 0.350f, -0.269f}, 0.048f);
  addJointWorld(d, w, "head", neck, Role::Head, {0, 0.410f, -0.372f}, 0.052f);
  int t0 = addJointWorld(d, w, "tail.base", pelvis, Role::Tail, {0, 0.227f, 0.134f}, 0.030f);
  int t1 = addJointWorld(d, w, "tail.mid", t0, Role::Tail, {0, 0.218f, 0.278f}, 0.018f);
  addJointWorld(d, w, "tail.rudder", t1, Role::Tail, {0, 0.219f, 0.406f}, 0.024f);

  // Left Wing (indices 8..11): folded along dorsal -X flank in bind pose
  int lw0 = addJointWorld(d, w, "L.wing.shld", chest, Role::Wing, {-0.052f, 0.305f, -0.195f}, 0.036f);
  int lw1 = addJointWorld(d, w, "L.wing.mid1", lw0, Role::Wing, {-0.068f, 0.298f, -0.108f}, 0.034f);
  int lw2 = addJointWorld(d, w, "L.wing.mid2", lw1, Role::Wing, {-0.062f, 0.280f, -0.012f}, 0.030f);
  addJointWorld(d, w, "L.wing.tip", lw2, Role::Wing, {-0.042f, 0.252f, 0.088f}, 0.026f);

  // Right Wing (indices 12..15): mirrored along +X flank
  int rw0 = addJointWorld(d, w, "R.wing.shld", chest, Role::Wing, {0.052f, 0.305f, -0.195f}, 0.036f);
  int rw1 = addJointWorld(d, w, "R.wing.mid1", rw0, Role::Wing, {0.068f, 0.298f, -0.108f}, 0.034f);
  int rw2 = addJointWorld(d, w, "R.wing.mid2", rw1, Role::Wing, {0.062f, 0.280f, -0.012f}, 0.030f);
  addJointWorld(d, w, "R.wing.tip", rw2, Role::Wing, {0.042f, 0.252f, 0.088f}, 0.026f);

  // 4 Arborea-perching / flight-tucking limbs (indices 16..31)
  const std::array<const char *, 4> fNames{"shld", "elbw", "wrst", "foot"};
  const std::array<const char *, 4> rNames{"hip", "knee", "ankl", "foot"};
  const std::array<float, 4> rad{0.034f, 0.028f, 0.024f, 0.028f};
  addLimbChain(d, w, chest, 0, 0, 1,
               {V3{-0.058f, 0.238f, -0.222f}, V3{-0.062f, 0.155f, -0.220f},
                V3{-0.060f, 0.075f, -0.238f}, V3{-0.062f, 0.000f, -0.266f}},
               rad, fNames, "FL", 12.f);
  addLimbChain(d, w, chest, 1, 1, 0,
               {V3{0.058f, 0.238f, -0.222f}, V3{0.062f, 0.155f, -0.220f},
                V3{0.060f, 0.075f, -0.238f}, V3{0.061f, 0.000f, -0.266f}},
               rad, fNames, "FR", 12.f);
  addLimbChain(d, w, pelvis, 2, 0, 3,
               {V3{-0.068f, 0.225f, -0.014f}, V3{-0.076f, 0.145f, -0.026f},
                V3{-0.078f, 0.070f, 0.012f}, V3{-0.105f, 0.000f, -0.011f}},
               rad, rNames, "RL", 12.f);
  addLimbChain(d, w, pelvis, 3, 1, 2,
               {V3{0.068f, 0.225f, -0.014f}, V3{0.076f, 0.145f, -0.026f},
                V3{0.078f, 0.070f, 0.012f}, V3{0.105f, 0.000f, -0.012f}},
               rad, rNames, "RR", 12.f);
  return d;
}

// ---------------------------------------------------------------------------
// 3. Creek-Crest Amphibian (0.65 m long, 0.22 m tall, undulating crest & tail).
//    26 joints: spine/throat-sac/head/4-seg tail (10) + 4 sprawled limbs (16).
//    Measured directly from assets/jungle/cooked/creek-crest-amphibian.pbrbin.
// ---------------------------------------------------------------------------
inline SkeletonDef creekCrestAmphibianDef() {
  SkeletonDef d{};
  d.species = "creek-crest-amphibian";
  d.mass = 1.9f;
  d.bodyLength = 0.65f;
  d.standHeight = 0.125f;
  std::array<V3, maxJoints> w{};
  using jungle_detail::addJointWorld;
  using jungle_detail::addLimbChain;

  // Spine, throat sac, head, 4-segment swimming tail (indices 0..9)
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.132f, -0.068f}, 0.058f);
  int pelvis = addJointWorld(d, w, "pelvis", root, Role::Pelvis, {0, 0.119f, 0.022f}, 0.055f);
  int spine = addJointWorld(d, w, "spine", root, Role::Spine, {0, 0.140f, -0.068f}, 0.058f);
  int chest = addJointWorld(d, w, "chest", spine, Role::Spine, {0, 0.134f, -0.158f}, 0.056f);
  addJointWorld(d, w, "throat", chest, Role::Neck, {0, 0.092f, -0.210f}, 0.044f);
  addJointWorld(d, w, "head", chest, Role::Head, {0, 0.132f, -0.268f}, 0.052f);
  int t1 = addJointWorld(d, w, "tail.1", pelvis, Role::Tail, {0, 0.121f, 0.118f}, 0.042f);
  int t2 = addJointWorld(d, w, "tail.2", t1, Role::Tail, {0, 0.116f, 0.198f}, 0.034f);
  int t3 = addJointWorld(d, w, "tail.3", t2, Role::Tail, {0, 0.118f, 0.268f}, 0.026f);
  addJointWorld(d, w, "tail.tip", t3, Role::Tail, {0, 0.118f, 0.318f}, 0.018f);

  const std::array<const char *, 4> fNames{"shld", "elbw", "wrst", "foot"};
  const std::array<const char *, 4> rNames{"hip", "knee", "ankl", "foot"};
  const std::array<float, 4> rad{0.032f, 0.026f, 0.022f, 0.024f};

  addLimbChain(d, w, chest, 0, 0, 1,
               {V3{-0.048f, 0.100f, -0.148f}, V3{-0.092f, 0.074f, -0.142f},
                V3{-0.094f, 0.038f, -0.168f}, V3{-0.092f, 0.000f, -0.185f}},
               rad, fNames, "FL");
  addLimbChain(d, w, chest, 1, 1, 0,
               {V3{0.048f, 0.100f, -0.148f}, V3{0.092f, 0.074f, -0.142f},
                V3{0.094f, 0.038f, -0.168f}, V3{0.093f, 0.000f, -0.185f}},
               rad, fNames, "FR");
  addLimbChain(d, w, pelvis, 2, 0, 3,
               {V3{-0.048f, 0.094f, 0.018f}, V3{-0.090f, 0.072f, 0.024f},
                V3{-0.096f, 0.036f, 0.014f}, V3{-0.099f, 0.000f, 0.008f}},
               rad, rNames, "RL");
  addLimbChain(d, w, pelvis, 3, 1, 2,
               {V3{0.048f, 0.094f, 0.018f}, V3{0.090f, 0.072f, 0.024f},
                V3{0.096f, 0.036f, 0.014f}, V3{0.098f, 0.000f, 0.006f}},
               rad, rNames, "RR");
  return d;
}

// ---------------------------------------------------------------------------
// 4. Iridescent Jungle Beetle (0.26 m long, 0.13 m tall, 6-leg tripod gait).
//    31 joints: body/pronotum/head/2 antennae/elytra (7) + 6x4 legs (24).
//    Measured directly from assets/jungle/cooked/iridescent-jungle-beetle.pbrbin.
// ---------------------------------------------------------------------------
inline SkeletonDef iridescentJungleBeetleDef() {
  SkeletonDef d{};
  d.species = "iridescent-jungle-beetle";
  d.mass = 0.24f;
  d.bodyLength = 0.26f;
  d.standHeight = 0.070f;
  std::array<V3, maxJoints> w{};
  using jungle_detail::addJointWorld;
  using jungle_detail::addLimbChain;

  // Carapace, pronotum, horned head, 2 articulated antennae (indices 0..6)
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.072f, -0.004f}, 0.052f);
  int abdomen = addJointWorld(d, w, "abdomen", root, Role::Pelvis, {0, 0.076f, 0.032f}, 0.058f);
  int pronotum = addJointWorld(d, w, "pronotum", root, Role::Spine, {0, 0.077f, -0.052f}, 0.048f);
  int head = addJointWorld(d, w, "head", pronotum, Role::Head, {0, 0.070f, -0.096f}, 0.034f);
  addJointWorld(d, w, "ant.L", head, Role::Head, {-0.023f, 0.064f, -0.105f}, 0.012f);
  addJointWorld(d, w, "ant.R", head, Role::Head, {0.023f, 0.064f, -0.105f}, 0.012f);
  addJointWorld(d, w, "elytra", abdomen, Role::Mantle, {0, 0.094f, 0.048f}, 0.046f);

  const std::array<const char *, 4> parts{"coxa", "femr", "tibi", "foot"};
  const std::array<float, 4> rad{0.016f, 0.013f, 0.010f, 0.009f};

  // 6 Tripod legs: L1(0), R1(1), L2(2), R2(3), L3(4), R3(5)
  addLimbChain(d, w, pronotum, 0, 0, 1,
               {V3{-0.030f, 0.052f, -0.062f}, V3{-0.047f, 0.044f, -0.080f},
                V3{-0.046f, 0.026f, -0.098f}, V3{-0.043f, 0.000f, -0.114f}},
               rad, parts, "L1", 8.f);
  addLimbChain(d, w, pronotum, 1, 1, 0,
               {V3{0.030f, 0.052f, -0.062f}, V3{0.047f, 0.044f, -0.080f},
                V3{0.046f, 0.026f, -0.098f}, V3{0.043f, 0.000f, -0.114f}},
               rad, parts, "R1", 8.f);
  addLimbChain(d, w, root, 2, 0, 3,
               {V3{-0.038f, 0.048f, -0.006f}, V3{-0.062f, 0.042f, -0.004f},
                V3{-0.069f, 0.024f, 0.006f}, V3{-0.073f, 0.000f, 0.013f}},
               rad, parts, "L2", 8.f);
  addLimbChain(d, w, root, 3, 1, 2,
               {V3{0.038f, 0.048f, -0.006f}, V3{0.062f, 0.042f, -0.004f},
                V3{0.069f, 0.024f, 0.006f}, V3{0.072f, 0.000f, 0.012f}},
               rad, parts, "R2", 8.f);
  addLimbChain(d, w, abdomen, 4, 0, 5,
               {V3{-0.032f, 0.048f, 0.042f}, V3{-0.051f, 0.042f, 0.062f},
                V3{-0.049f, 0.024f, 0.084f}, V3{-0.046f, 0.000f, 0.102f}},
               rad, parts, "L3", 8.f);
  addLimbChain(d, w, abdomen, 5, 1, 4,
               {V3{0.032f, 0.048f, 0.042f}, V3{0.051f, 0.042f, 0.062f},
                V3{0.049f, 0.024f, 0.084f}, V3{0.045f, 0.000f, 0.102f}},
               rad, parts, "R3", 8.f);
  return d;
}

inline const SkeletonDef &jungleSkeletonDef(JungleRigKind kind) {
  static const std::array<SkeletonDef, size_t(JungleRigKind::Count)> defs{
      dappledForestGrazerDef(), canopyWingGliderDef(), creekCrestAmphibianDef(),
      iridescentJungleBeetleDef()};
  return defs[size_t(kind)];
}

struct JungleGroundSample {
  float height = 0.f;
  V3 normal{0, 1, 0};
  bool water = false;
};
using JungleGroundQuery = std::function<JungleGroundSample(float, float)>;

// ---------------------------------------------------------------------------
// Drive 1: JungleGrazerDrive (Dappled Forest Grazer)
// 4-leg FABRIK jungle-floor walk/trot/graze on mossy terrain & roots,
// alert head-turn + independent ear-perk on observer proximity, tail flick.
// ---------------------------------------------------------------------------
class JungleGrazerDrive : public Drive {
  float phaseOffset_ = 0.f;
  float gaitCycle_ = 0.f;
  float grazeBlend_ = 0.f;
  float alertBlend_ = 0.f;
  float earPerk_ = 0.f;
  float lookYaw_ = 0.f;
  float lookPitch_ = 0.f;
  std::array<V3, 4> swingStart_{};
  std::array<V3, 4> swingGoal_{};
  std::array<V3, 4> swingGoalNormal_{{V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}}};
  bool ready_ = false;

  static float gaitOffset(int limb, bool trotting) {
    if (trotting) {
      constexpr std::array<float, 4> trot{0.00f, 0.50f, 0.50f, 0.00f};
      return trot[size_t(limb)];
    }
    constexpr std::array<float, 4> walk{0.00f, 0.50f, 0.75f, 0.25f};
    return walk[size_t(limb)];
  }

public:
  explicit JungleGrazerDrive(float phaseOffset = 0.f)
      : phaseOffset_(phaseOffset) {}

  void setTargets(float graze, float alert, float lookYaw, float lookPitch) {
    grazeBlend_ = std::clamp(graze, 0.f, 1.f);
    alertBlend_ = std::clamp(alert, 0.f, 1.f);
    earPerk_ = std::clamp(alert * 1.15f, 0.f, 1.f);
    lookYaw_ = std::clamp(lookYaw, -0.85f, 0.85f);
    lookPitch_ = std::clamp(lookPitch, -0.45f, 0.45f);
  }

  float earPerkAmount() const { return earPerk_; }

  void initialize(const SkeletonDef &def, CreatureFrame &f,
                  const JungleGroundQuery &query, V3 startPos = {0, 0, 0},
                  V3 facing = {0, 0, -1}) {
    f = CreatureFrame{};
    f.tick = 0;
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    JungleGroundSample gs = query(startPos.x, startPos.z);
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
    const auto bind = jungle_detail::bindPositions(def);
    for (int i = 0; i < 4; ++i) {
      V3 footRest = bind[size_t(def.limbs[size_t(i)].joints[3])];
      V3 worldEst = f.body.position + f.body.frame.toWorldDir(footRest);
      JungleGroundSample fg = query(worldEst.x, worldEst.z);
      V3 grounded{worldEst.x, fg.height, worldEst.z};
      auto &ft = f.feet[size_t(i)];
      ft.contact = ft.target = grounded;
      ft.contactNormal = ft.targetNormal = safeUnit(fg.normal);
      ft.state = FootPhase::Planted;
      ft.phase = gaitOffset(i, false);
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
                 const JungleGroundQuery &query) {
    if (!ready_)
      initialize(def, f, query);
    const float dt = cliff_flight::dt;
    ++f.tick;
    f.behaviourClock += dt;

    constexpr float maxSpeed = 2.65f;
    V3 desiredV{intent.desiredVelocity.x, 0.f, intent.desiredVelocity.z};
    float desiredMag = length(desiredV);
    if (desiredMag > maxSpeed)
      desiredV = desiredV * (maxSpeed / desiredMag);
    if (grazeBlend_ > 0.55f && alertBlend_ < 0.3f)
      desiredV = desiredV * 0.14f;

    float alpha = 1.f - std::exp(-6.8f * dt);
    f.body.velocity.x += (desiredV.x - f.body.velocity.x) * alpha;
    f.body.velocity.z += (desiredV.z - f.body.velocity.z) * alpha;
    f.body.velocity.y = 0.f;

    V3 nextPos{f.body.position.x + f.body.velocity.x * dt, f.body.position.y,
               f.body.position.z + f.body.velocity.z * dt};
    float speed = std::hypot(f.body.velocity.x, f.body.velocity.z);
    bool trotting = speed > 1.25f;

    V3 wantFacing = speed > 0.08f
                        ? V3{f.body.velocity.x / speed, 0.f, f.body.velocity.z / speed}
                        : safeUnit({intent.desiredFacing.x, 0.f, intent.desiredFacing.z},
                                   f.body.facing);
    V3 curFlat = safeUnit({f.body.facing.x, 0.f, f.body.facing.z}, {0, 0, -1});
    float crossY = curFlat.z * wantFacing.x - curFlat.x * wantFacing.z;
    float dotF = std::clamp(curFlat.x * wantFacing.x + curFlat.z * wantFacing.z, -1.f, 1.f);
    float stepTurn = std::clamp(std::atan2(crossY, dotF), -2.6f * dt, 2.6f * dt);
    float ct = std::cos(stepTurn), st = std::sin(stepTurn);
    V3 newFlat = safeUnit({curFlat.x * ct + curFlat.z * st, 0.f,
                           -curFlat.x * st + curFlat.z * ct},
                          {0, 0, -1});

    const auto bind = jungle_detail::bindPositions(def);
    BodyFrame flatFrame{};
    flatFrame.up = {0, 1, 0};
    flatFrame.forward = newFlat;
    flatFrame.orthonormalize();

    float sumH = 0.f;
    V3 sumN{0, 0, 0};
    for (int i = 0; i < 4; ++i) {
      V3 rest = bind[size_t(def.limbs[size_t(i)].joints[3])];
      V3 wPos = nextPos + flatFrame.toWorldDir({rest.x, 0.f, rest.z});
      JungleGroundSample fg = query(wPos.x, wPos.z);
      sumH += fg.height;
      sumN = sumN + fg.normal;
    }
    float meanFootH = 0.25f * sumH;
    V3 terrainN = safeUnit(sumN * 0.25f, {0, 1, 0});
    V3 targetUp = safeUnit(V3{0, 1, 0} * 0.42f + terrainN * 0.58f);
    float upAlpha = 1.f - std::exp(-10.f * dt);
    f.body.surfaceUp = safeUnit(f.body.surfaceUp * (1.f - upAlpha) + targetUp * upAlpha);
    f.body.gravityUp = {0, 1, 0};

    float movingBlend = jungle_detail::smoothstep(0.04f, 0.22f, speed);
    float strideFreq = trotting ? 2.15f : 1.50f;
    gaitCycle_ += dt * strideFreq * (0.55f + 0.78f * std::min(1.6f, speed / 1.15f)) * movingBlend;
    if (gaitCycle_ >= 1000.f)
      gaitCycle_ -= 1000.f;

    float bob = movingBlend * def.standHeight * (trotting ? 0.032f : 0.020f) *
                std::sin(gaitCycle_ * 4.f * cliff_flight::pi);
    float crouchDrop = intent.crouch * def.standHeight * 0.14f;
    f.body.position = {nextPos.x, meanFootH + bob - crouchDrop, nextPos.z};
    f.body.facing = safeUnit(
        newFlat - f.body.surfaceUp * dot(newFlat, f.body.surfaceUp), {0, 0, -1});
    f.body.frame.up = f.body.surfaceUp;
    f.body.frame.forward = f.body.facing;
    f.body.frame.orthonormalize();

    f.behaviour = uint16_t(trotting             ? JungleBehaviour::Trot
                           : speed > 0.10f      ? JungleBehaviour::Walk
                           : alertBlend_ > 0.5f ? JungleBehaviour::AlertScan
                                                : JungleBehaviour::Graze);

    // Spine, neck, head, independent alert ear-perk & flicking tail.
    const float t = f.behaviourClock + phaseOffset_;
    const float breath = std::sin(t * 2.25f);
    float swayYaw = movingBlend * 0.055f * std::sin(gaitCycle_ * 2.f * cliff_flight::pi);
    float graze = grazeBlend_ * (1.f - 0.85f * movingBlend) * (1.f - alertBlend_);
    float alert = alertBlend_;

    float neckPitch = -0.62f * graze + 0.18f * alert + 0.035f * std::sin(t * 1.15f);
    float headPitch = -0.36f * graze + 0.09f * alert + lookPitch_ * 0.50f +
                      0.06f * std::sin(t * 2.9f) * graze;
    float headYaw = lookYaw_ * (0.45f + 0.55f * alert) +
                    0.16f * std::sin(t * 0.72f) * (1.f - 0.55f * graze);

    using jungle_detail::quatEuler;
    Rotations local{};
    local[1] = quatEuler(0.018f * breath, -swayYaw * 0.6f, 0.f);          // pelvis
    local[2] = quatEuler(-0.025f * graze, swayYaw, 0.02f * swayYaw);      // spine
    local[3] = quatEuler(-0.055f * graze + 0.015f * breath, swayYaw * 0.65f, 0.f); // chest
    local[4] = quatEuler(neckPitch, headYaw * 0.48f, 0.f);                // neck
    local[5] = quatEuler(headPitch, headYaw * 0.52f, -headYaw * 0.09f);   // head

    // Ear perk & swivel: perk forward/upward toward observer on alert, twitch gently otherwise.
    float earTwitchL = 0.09f * std::sin(t * 4.3f) *
                       jungle_detail::smoothstep(0.65f, 0.95f, std::sin(t * 0.73f));
    float earTwitchR = 0.09f * std::sin(t * 4.7f + 1.1f) *
                       jungle_detail::smoothstep(0.65f, 0.95f, std::sin(t * 0.61f + 0.9f));
    float earPerkPitch = 0.24f * earPerk_ - 0.08f * graze;
    float earFocusYaw = 0.28f * earPerk_ + 0.18f * lookYaw_;
    local[6] = quatEuler(earPerkPitch + earTwitchL, -earFocusYaw + 0.12f * earPerk_, -0.14f * earPerk_); // ear.L
    local[7] = quatEuler(earPerkPitch + earTwitchR, -earFocusYaw - 0.12f * earPerk_, 0.14f * earPerk_);  // ear.R

    // Brisk insect-swat tail flick & alert tail raise.
    float flickGate = jungle_detail::smoothstep(0.55f, 0.92f, std::sin(t * 0.62f));
    float tailWag = (0.34f * std::sin(t * 5.6f) * flickGate) + 0.10f * movingBlend * std::sin(t * 3.1f);
    local[8] = quatEuler(0.14f + 0.26f * alert + 0.08f * movingBlend, tailWag, 0.f);      // tail.root
    local[9] = quatEuler(0.12f + 0.16f * alert, tailWag * 1.45f, 0.f);                    // tail.tip

    forwardKinematics(def, f, local);

    // Slope/root-reach compliance so downhill planted hooves stay inside reach.
    {
      float extraDrop = 0.f;
      for (int i = 0; i < 4; ++i) {
        if (f.feet[size_t(i)].state != FootPhase::Planted)
          continue;
        const auto &limb = def.limbs[size_t(i)];
        V3 hipPos = f.joint[size_t(limb.joints[0])];
        V3 target = f.feet[size_t(i)].contact;
        target.y = query(target.x, target.z).height;
        float d = length(target - hipPos);
        if (d > limb.reach * 0.985f)
          extraDrop = std::max(extraDrop, d - limb.reach * 0.985f + 0.008f);
      }
      if (extraDrop > 0.f) {
        f.body.position.y -= std::min(extraDrop, def.standHeight * 0.24f);
        forwardKinematics(def, f, local);
      }
    }

    const float duty = trotting ? 0.56f : 0.68f;
    const float stepLift = trotting ? 0.16f : 0.12f;
    const float strideHorizon = trotting ? 0.22f : 0.18f;

    for (int i = 0; i < 4; ++i) {
      auto &ft = f.feet[size_t(i)];
      const auto &limb = def.limbs[size_t(i)];
      V3 restFoot = bind[size_t(limb.joints[3])];
      V3 lead = f.body.velocity * (strideHorizon * movingBlend);
      V3 nominalWorld = f.body.position + flatFrame.toWorldDir({restFoot.x, 0.f, restFoot.z}) + lead;
      JungleGroundSample gNom = query(nominalWorld.x, nominalWorld.z);
      V3 idealFoot{nominalWorld.x, gNom.height, nominalWorld.z};

      float ph = std::fmod(gaitCycle_ + gaitOffset(i, trotting), 1.f);
      if (ph < 0.f)
        ph += 1.f;
      ft.phase = ph;

      bool shouldSwing = (movingBlend > 0.15f) && (ph >= duty);
      V3 hipNow = f.joint[size_t(limb.joints[0])];
      if (!shouldSwing && movingBlend > 0.15f && length(ft.contact - hipNow) > limb.reach * 0.94f)
        shouldSwing = true;
      float drift = length({ft.contact.x - idealFoot.x, 0.f, ft.contact.z - idealFoot.z});
      if (!shouldSwing && movingBlend <= 0.15f && drift > limb.reach * 0.15f) {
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
        V3 interp = swingStart_[size_t(i)] * (1.f - sSmooth) + swingGoal_[size_t(i)] * sSmooth;
        JungleGroundSample gMid = query(interp.x, interp.z);
        footPos = {interp.x, std::max(interp.y, gMid.height) + arc, interp.z};
        ft.target = swingGoal_[size_t(i)];
        ft.targetNormal = swingGoalNormal_[size_t(i)];
        ft.swingT = swingU;
        ft.load = 0.f;
      } else {
        if (ft.state != FootPhase::Planted) {
          JungleGroundSample gLand = query(swingGoal_[size_t(i)].x, swingGoal_[size_t(i)].z);
          ft.contact = {swingGoal_[size_t(i)].x, gLand.height, swingGoal_[size_t(i)].z};
          ft.contactNormal = safeUnit(gLand.normal);
          ft.state = FootPhase::Planted;
          ft.swingT = 0.f;
          ++ft.contactSeq;
        } else {
          JungleGroundSample gPin = query(ft.contact.x, ft.contact.z);
          ft.contact.y = gPin.height;
          ft.contactNormal = safeUnit(gPin.normal);
        }
        ft.target = ft.contact;
        ft.targetNormal = ft.contactNormal;
        ft.load = 0.25f;
        footPos = ft.contact;
      }

      float s = (limb.side == 0) ? -1.f : 1.f;
      V3 poleLocal = (i < 2) ? V3{s * 0.10f, 0.20f, 0.96f}
                             : V3{s * 0.12f, 0.16f, 0.97f};
      jungle_detail::solveLimbFabrik(def, bind, f, i, footPos, ft.contactNormal,
                                     poleLocal, f.body.frame, 2.35f);
    }
  }

  void step(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &world) override {
    auto query = [&](float x, float z) -> JungleGroundSample {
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
// Drive 2: CanopyGliderDrive (Canopy-Wing Glider)
// Dual-mode Stage 2 drive:
//  - Soaring/Flapping: unfolds ribbed amber wings into wide cambered airfoil
//    span via 4-bone articulated wing chains, tail leaf-rudder bank steering,
//    periodic soaring thermal glide + flapping wingbeats, aft-tucked limbs.
//  - Vault Limb Perching: 4-leg FABRIK grip on bark shoulder, alert head scan,
//    breathing + startle half-fan wing readiness on observer approach.
// ---------------------------------------------------------------------------
class CanopyGliderDrive : public Drive {
  float phaseOffset_ = 0.f;
  float wingSpanScale_ = 1.92f;
  bool perched_ = false;
  float alertBlend_ = 0.f;
  float lookYaw_ = 0.f;
  float lookPitch_ = 0.f;

public:
  explicit CanopyGliderDrive(float phaseOffset = 0.f, bool perched = false)
      : phaseOffset_(phaseOffset), perched_(perched) {}

  float wingSpanScale() const { return perched_ ? 1.0f : wingSpanScale_; }
  bool isPerched() const { return perched_; }

  void setPerchStimulus(float alert, float lookYaw, float lookPitch) {
    alertBlend_ = std::clamp(alert, 0.f, 1.f);
    lookYaw_ = std::clamp(lookYaw, -0.85f, 0.85f);
    lookPitch_ = std::clamp(lookPitch, -0.45f, 0.45f);
  }

  void evaluateSoar(const SkeletonDef &def, CreatureFrame &f, float simTime,
                    float bankAngle, float thermalLift) {
    perched_ = false;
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
    float cycle = std::fmod(std::abs(t * 0.18f), 1.f);
    float flapEnv = jungle_detail::smoothstep(0.64f, 0.72f, cycle) *
                    (1.f - jungle_detail::smoothstep(0.90f, 0.98f, cycle));
    float flapPhase = t * 6.8f;
    float soarFlex = std::sin(t * 1.55f) * 0.065f + 0.035f * thermalLift;
    float flapBeat = flapEnv * std::sin(flapPhase);
    float flapLag1 = flapEnv * std::sin(flapPhase - 0.50f);
    float flapLag2 = flapEnv * std::sin(flapPhase - 1.02f);

    f.behaviour = uint16_t(flapEnv > 0.25f ? JungleBehaviour::CanopyFlap
                                           : JungleBehaviour::CanopySoar);
    f.behaviourClock = simTime;

    using jungle_detail::quatEuler;
    const auto bind = jungle_detail::bindPositions(def);
    Rotations local{};

    const float bank = std::clamp(bankAngle, -0.58f, 0.58f);
    // Streamlined horizontal glide posture with gentle flap pitch surge + bank roll.
    local[0] = quatEuler(0.05f * flapBeat - 0.06f, 0.f, bank);      // root
    local[1] = quatEuler(-0.04f, -bank * 0.14f, -bank * 0.08f);     // pelvis
    local[2] = quatEuler(0.04f, 0.f, 0.f);                          // chest
    // Stretch neck & head forward into the slipstream, horizon-leveled against bank.
    local[3] = quatEuler(-0.26f, -bank * 0.25f, -bank * 0.30f);     // neck
    local[4] = quatEuler(0.20f, 0.08f * std::sin(t * 0.9f) - bank * 0.22f,
                         -bank * 0.45f);                            // head

    // Long slender tail + leaf rudder paddle: twist and steer actively into bank!
    float tailPitch = 0.08f - 0.10f * thermalLift - 0.05f * flapBeat;
    local[5] = quatEuler(tailPitch, -bank * 0.24f, bank * 0.35f);   // tail.base
    local[6] = quatEuler(0.04f, -bank * 0.22f, bank * 0.38f);       // tail.mid
    local[7] = quatEuler(-0.04f + 0.06f * std::sin(t * 2.1f),
                         -bank * 0.18f, bank * 0.52f);              // tail.rudder

    // Tuck all 4 arboreal legs sleekly aft (+Z) against flanks/belly in flight.
    // Note: negative X-pitch swings a downward (-Y) limb backward toward +Z!
    for (int limbIdx = 0; limbIdx < 4; ++limbIdx) {
      const auto &limb = def.limbs[size_t(limbIdx)];
      float s = limb.side ? 1.f : -1.f;
      if (limbIdx < 2) {
        local[size_t(limb.joints[0])] = quatEuler(-1.18f, -s * 0.14f, s * 0.18f);
        local[size_t(limb.joints[1])] = quatEuler(-0.28f, 0.f, 0.f);
        local[size_t(limb.joints[2])] = quatEuler(-0.18f, 0.f, 0.f);
      } else {
        local[size_t(limb.joints[0])] = quatEuler(-1.26f, -s * 0.10f, s * 0.12f);
        local[size_t(limb.joints[1])] = quatEuler(-0.22f, 0.f, 0.f);
        local[size_t(limb.joints[2])] = quatEuler(-0.14f, 0.f, 0.f);
      }
    }

    forwardKinematics(def, f, local);

    // Unfold both 4-bone amber wing chains laterally into cambered gliding airfoils!
    const BodyFrame chestFrame = f.rotation[2].toFrame();
    const BodyFrame bankedFlight = quatEuler(0.f, 0.f, bank).toFrame();
    const V3 bankedUp = bankedFlight.up;

    for (int side = 0; side < 2; ++side) {
      const float s = side ? 1.f : -1.f;
      const int wBase = side ? 12 : 8;

      float dihedral = 0.16f + soarFlex + 0.36f * flapBeat;
      float midLift = 0.06f + soarFlex * 1.25f + 0.46f * flapLag1;
      float tipLift = 0.14f + soarFlex * 1.55f + 0.54f * flapLag2;

      std::array<V3, 3> targetDirs{
          safeUnit({s * 0.94f, dihedral, -0.14f}),
          safeUnit({s * 0.97f, midLift, 0.06f}),
          safeUnit({s * 0.92f, tipLift, 0.22f})};

      V3 shldRest = def.joints[size_t(wBase)].rest;
      f.joint[size_t(wBase)] = f.joint[2] + chestFrame.toWorldDir(shldRest);

      auto wingFrameQuat = [&](V3 bindSeg, V3 targetSpan, float camberAngle) -> Quat {
        V3 bSpan = safeUnit(bindSeg, {0, 0, 1});
        V3 bDorsalRaw{0.f, 1.f, 0.15f};
        V3 bDorsal = safeUnit(bDorsalRaw - bSpan * dot(bDorsalRaw, bSpan), {0, 1, 0});
        V3 bChord = safeUnit(cross(bDorsal, bSpan), {s, 0, 0});

        V3 tSpan = safeUnit(targetSpan, {s, 0, 0});
        V3 tDorsal = safeUnit(bankedUp - tSpan * dot(bankedUp, tSpan), {0, 1, 0});
        V3 tChord = safeUnit(cross(tDorsal, tSpan), {0, 0, 1});

        float cc = std::cos(camberAngle), sc = std::sin(camberAngle);
        V3 dTwisted = safeUnit(tDorsal * cc + tChord * sc, tDorsal);
        V3 cTwisted = safeUnit(cross(dTwisted, tSpan), tChord);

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
        float camberTwist = s * (-0.12f - 0.16f * flapLag1 * float(k + 1) * 0.33f);
        f.rotation[size_t(ja)] = wingFrameQuat(bindSeg, dirWorld, camberTwist);
        f.joint[size_t(jb)] = f.joint[size_t(ja)] + dirWorld * segLen;
      }
      V3 tipDir = bankedFlight.toWorldDir(safeUnit({s * 0.88f, tipLift + 0.12f, 0.28f}));
      V3 lastBind = bind[size_t(wBase + 3)] - bind[size_t(wBase + 2)];
      f.rotation[size_t(wBase + 3)] = wingFrameQuat(lastBind, tipDir, s * -0.08f);
    }

    for (int i = 0; i < 4; ++i) {
      int footJ = def.limbs[size_t(i)].joints[3];
      f.feet[size_t(i)].contact = f.joint[size_t(footJ)];
      f.feet[size_t(i)].target = f.feet[size_t(i)].contact;
      f.feet[size_t(i)].state = FootPhase::Lifting;
      f.feet[size_t(i)].load = 0.f;
    }
  }

  void evaluatePerch(const SkeletonDef &def, CreatureFrame &f, float simTime,
                     const JungleGroundQuery &limbQuery) {
    perched_ = true;
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    f.behaviour = uint16_t(JungleBehaviour::LimbPerch);
    f.behaviourClock = simTime;

    const float t = simTime + phaseOffset_;
    const float breath = std::sin(t * 2.6f);
    const auto bind = jungle_detail::bindPositions(def);

    JungleGroundSample gs = limbQuery(0.f, 0.f);
    f.body.gravityUp = {0, 1, 0};
    f.body.surfaceUp = safeUnit(gs.normal);
    f.body.facing = safeUnit(V3{0, 0, -1} - f.body.surfaceUp * dot(V3{0, 0, -1}, f.body.surfaceUp), {0, 0, -1});
    f.body.frame.up = f.body.surfaceUp;
    f.body.frame.forward = f.body.facing;
    f.body.frame.orthonormalize();
    float crouch = 0.014f * alertBlend_ + 0.004f * breath;
    f.body.position = {0.f, gs.height - crouch, 0.f};

    using jungle_detail::quatEuler;
    Rotations local{};
    // Curious head scan + alert crouch on Vault limb.
    float scanYaw = lookYaw_ * (0.35f + 0.65f * alertBlend_) + 0.24f * std::sin(t * 0.95f);
    float scanPitch = lookPitch_ * 0.45f + 0.08f * std::sin(t * 1.45f) + 0.10f * alertBlend_;
    local[1] = quatEuler(-0.04f * alertBlend_, 0.f, 0.f);
    local[2] = quatEuler(0.05f * alertBlend_ + 0.02f * breath, scanYaw * 0.15f, 0.f);
    local[3] = quatEuler(scanPitch * 0.55f, scanYaw * 0.45f, -scanYaw * 0.10f);
    local[4] = quatEuler(scanPitch * 0.45f, scanYaw * 0.55f, -scanYaw * 0.14f);

    // Leaf tail gently sways for arboreal balance on the limb.
    float tailSway = 0.16f * std::sin(t * 1.35f) + 0.12f * alertBlend_ * std::sin(t * 3.8f);
    local[5] = quatEuler(-0.08f + 0.10f * alertBlend_, tailSway * 0.7f, 0.f);
    local[6] = quatEuler(-0.05f, tailSway, 0.08f * tailSway);
    local[7] = quatEuler(0.04f, tailSway * 1.3f, 0.18f * tailSway);

    // Folded wings breathe & half-fan in launch-readiness when observer approaches!
    float wingFlick = 0.08f * std::sin(t * 2.2f) + 0.42f * alertBlend_;
    for (int side = 0; side < 2; ++side) {
      float s = side ? 1.f : -1.f;
      int wBase = side ? 12 : 8;
      local[size_t(wBase + 0)] = quatEuler(0.14f * wingFlick, -s * 0.36f * wingFlick, s * 0.22f * wingFlick);
      local[size_t(wBase + 1)] = quatEuler(0.06f * wingFlick, -s * 0.18f * wingFlick, s * 0.10f * wingFlick);
      local[size_t(wBase + 2)] = quatEuler(0.04f * wingFlick, -s * 0.10f * wingFlick, 0.f);
    }

    forwardKinematics(def, f, local);

    // 4-leg FABRIK grip onto the supporting Vault bark limb surface.
    for (int i = 0; i < 4; ++i) {
      const auto &limb = def.limbs[size_t(i)];
      V3 restFoot = bind[size_t(limb.joints[3])];
      V3 wPos = f.body.position + f.body.frame.toWorldDir({restFoot.x, 0.f, restFoot.z});
      JungleGroundSample fg = limbQuery(wPos.x, wPos.z);
      V3 footPos{wPos.x, fg.height, wPos.z};
      auto &ft = f.feet[size_t(i)];
      ft.contact = ft.target = footPos;
      ft.contactNormal = ft.targetNormal = safeUnit(fg.normal);
      ft.state = FootPhase::Planted;
      ft.load = 0.25f;
      float s = limb.side ? 1.f : -1.f;
      V3 poleLocal = (i < 2) ? V3{s * 0.20f, 0.15f, 0.94f}
                             : V3{s * 0.24f, 0.18f, -0.92f};
      jungle_detail::solveLimbFabrik(def, bind, f, i, footPos, ft.contactNormal,
                                     poleLocal, f.body.frame, 2.45f);
    }
  }

  void step(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &world) override {
    ++f.tick;
    float t = float(f.tick) * cliff_flight::dt;
    if (perched_) {
      auto query = [&](float x, float z) -> JungleGroundSample {
        float h = world.heightSource ? world.heightSource(x, z) : 0.f;
        return {h, {0, 1, 0}, false};
      };
      evaluatePerch(def, f, t, query);
    } else {
      float bank = std::clamp(intent.desiredFacing.x * 0.48f, -0.48f, 0.48f);
      evaluateSoar(def, f, t, bank, 0.40f + 0.45f * intent.urgency);
    }
  }
};

// ---------------------------------------------------------------------------
// Drive 3: CreekAmphibianDrive (Creek-Crest Amphibian)
// Creek-edge crouch/hop/swim cycle with traveling-wave spine & dorsal-crest
// tail undulation, rhythmic throat-sac breathing pulse, and splash-dive flee
// reaction when approached by Cliff Runner or observer.
// ---------------------------------------------------------------------------
class CreekAmphibianDrive : public Drive {
  float phaseOffset_ = 0.f;
  float gaitCycle_ = 0.f;
  float swimBlend_ = 0.f;
  float hopPhase_ = 0.f;
  float fleeTimer_ = 0.f;
  float throatPulse_ = 0.f;
  float lookYaw_ = 0.f;
  std::array<V3, 4> swingStart_{};
  std::array<V3, 4> swingGoal_{};
  std::array<V3, 4> swingGoalNormal_{{V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}}};
  bool ready_ = false;

  static float gaitOffset(int limb) {
    // Salamander diagonal-couplet sprawl gait.
    constexpr std::array<float, 4> p{0.00f, 0.50f, 0.50f, 0.00f};
    return p[size_t(limb)];
  }

public:
  explicit CreekAmphibianDrive(float phaseOffset = 0.f)
      : phaseOffset_(phaseOffset) {}

  void setStimulus(bool triggerSplashDive, bool inWater, float lookYaw) {
    if (triggerSplashDive && fleeTimer_ <= 0.05f)
      fleeTimer_ = 2.4f;
    if (inWater)
      swimBlend_ = std::min(1.f, swimBlend_ + 0.12f);
    lookYaw_ = std::clamp(lookYaw, -0.75f, 0.75f);
  }

  float throatPulse() const { return throatPulse_; }
  float fleeRemaining() const { return fleeTimer_; }
  float swimAmount() const { return swimBlend_; }

  void initialize(const SkeletonDef &def, CreatureFrame &f,
                  const JungleGroundQuery &query, V3 startPos = {0, 0, 0},
                  V3 facing = {0, 0, -1}) {
    f = CreatureFrame{};
    f.tick = 0;
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    JungleGroundSample gs = query(startPos.x, startPos.z);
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
    fleeTimer_ = 0.f;
    swimBlend_ = gs.water ? 1.f : 0.f;
    hopPhase_ = 0.f;

    Rotations local{};
    forwardKinematics(def, f, local);
    const auto bind = jungle_detail::bindPositions(def);
    for (int i = 0; i < 4; ++i) {
      V3 footRest = bind[size_t(def.limbs[size_t(i)].joints[3])];
      V3 worldEst = f.body.position + f.body.frame.toWorldDir(footRest);
      JungleGroundSample fg = query(worldEst.x, worldEst.z);
      V3 grounded{worldEst.x, fg.height, worldEst.z};
      auto &ft = f.feet[size_t(i)];
      ft.contact = ft.target = grounded;
      ft.contactNormal = ft.targetNormal = safeUnit(fg.normal);
      ft.state = FootPhase::Planted;
      ft.phase = gaitOffset(i);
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
                 const JungleGroundQuery &query) {
    if (!ready_)
      initialize(def, f, query);
    const float dt = cliff_flight::dt;
    ++f.tick;
    f.behaviourClock += dt;

    const float t = f.behaviourClock + phaseOffset_;
    if (fleeTimer_ > 0.f)
      fleeTimer_ = std::max(0.f, fleeTimer_ - dt);

    // Rhythmic throat-sac breathing pulse (faster when alert/fleeing).
    float breathRate = fleeTimer_ > 0.f ? 5.6f : 3.2f;
    throatPulse_ = 0.5f + 0.5f * std::sin(t * breathRate);

    // Detect splash-dive hop phase vs swim phase vs crouch/walk phase.
    bool splashDive = fleeTimer_ > 0.f;
    float diveHop = 0.f;
    if (splashDive && fleeTimer_ > 1.75f) {
      // First 0.65 s of flee: springy splash-dive launch arc!
      float u = std::clamp((2.4f - fleeTimer_) / 0.65f, 0.f, 1.f);
      diveHop = std::sin(u * cliff_flight::pi);
      hopPhase_ = u;
    } else if (intent.leap && hopPhase_ <= 0.f) {
      hopPhase_ = 0.01f;
    } else if (hopPhase_ > 0.f && !splashDive) {
      hopPhase_ += dt * 1.9f;
      if (hopPhase_ >= 1.f)
        hopPhase_ = 0.f;
      diveHop = std::sin(hopPhase_ * cliff_flight::pi);
    }

    float maxSpeed = splashDive ? 1.65f : 0.85f;
    V3 desiredV{intent.desiredVelocity.x, 0.f, intent.desiredVelocity.z};
    float desiredMag = length(desiredV);
    if (desiredMag > maxSpeed)
      desiredV = desiredV * (maxSpeed / desiredMag);
    if (splashDive && desiredMag < 0.4f)
      desiredV = safeUnit({f.body.facing.x, 0.f, f.body.facing.z}, {0, 0, -1}) * 1.35f;

    float alpha = 1.f - std::exp(-8.5f * dt);
    f.body.velocity.x += (desiredV.x - f.body.velocity.x) * alpha;
    f.body.velocity.z += (desiredV.z - f.body.velocity.z) * alpha;
    f.body.velocity.y = 0.f;

    V3 nextPos{f.body.position.x + f.body.velocity.x * dt, f.body.position.y,
               f.body.position.z + f.body.velocity.z * dt};
    JungleGroundSample centerSample = query(nextPos.x, nextPos.z);
    float targetSwim = (centerSample.water || (splashDive && fleeTimer_ <= 1.75f)) ? 1.f : 0.f;
    swimBlend_ += (targetSwim - swimBlend_) * (1.f - std::exp(-5.5f * dt));

    float speed = std::hypot(f.body.velocity.x, f.body.velocity.z);
    V3 wantFacing = speed > 0.06f
                        ? V3{f.body.velocity.x / speed, 0.f, f.body.velocity.z / speed}
                        : safeUnit({intent.desiredFacing.x, 0.f, intent.desiredFacing.z},
                                   f.body.facing);
    V3 curFlat = safeUnit({f.body.facing.x, 0.f, f.body.facing.z}, {0, 0, -1});
    float crossY = curFlat.z * wantFacing.x - curFlat.x * wantFacing.z;
    float dotF = std::clamp(curFlat.x * wantFacing.x + curFlat.z * wantFacing.z, -1.f, 1.f);
    float stepTurn = std::clamp(std::atan2(crossY, dotF), -4.5f * dt, 4.5f * dt);
    float ct = std::cos(stepTurn), st = std::sin(stepTurn);
    V3 newFlat = safeUnit({curFlat.x * ct + curFlat.z * st, 0.f,
                           -curFlat.x * st + curFlat.z * ct},
                          {0, 0, -1});

    const auto bind = jungle_detail::bindPositions(def);
    BodyFrame flatFrame{};
    flatFrame.up = {0, 1, 0};
    flatFrame.forward = newFlat;
    flatFrame.orthonormalize();

    float sumH = 0.f;
    V3 sumN{0, 0, 0};
    for (int i = 0; i < 4; ++i) {
      V3 rest = bind[size_t(def.limbs[size_t(i)].joints[3])];
      V3 wPos = nextPos + flatFrame.toWorldDir({rest.x, 0.f, rest.z});
      JungleGroundSample fg = query(wPos.x, wPos.z);
      sumH += fg.height;
      sumN = sumN + fg.normal;
    }
    float meanFootH = 0.25f * sumH;
    V3 terrainN = safeUnit(sumN * 0.25f, {0, 1, 0});
    V3 targetUp = safeUnit(V3{0, 1, 0} * (0.25f + 0.70f * swimBlend_) +
                           terrainN * (0.75f * (1.f - swimBlend_)));
    f.body.surfaceUp = safeUnit(f.body.surfaceUp * 0.85f + targetUp * 0.15f);
    f.body.gravityUp = {0, 1, 0};

    float movingBlend = jungle_detail::smoothstep(0.03f, 0.16f, speed);
    gaitCycle_ += dt * (2.6f + 1.8f * swimBlend_) *
                  (0.50f + 0.85f * std::min(1.8f, speed / 0.55f)) *
                  std::max(movingBlend, swimBlend_ * 0.8f);
    if (gaitCycle_ >= 1000.f)
      gaitCycle_ -= 1000.f;

    float crouchDrop = (1.f - swimBlend_) * (intent.crouch * 0.025f + 0.010f * (1.f - movingBlend));
    float hopLift = diveHop * 0.11f;
    float swimLift = swimBlend_ * 0.028f;
    f.body.position = {nextPos.x, meanFootH + hopLift + swimLift - crouchDrop, nextPos.z};
    f.body.facing = safeUnit(
        newFlat - f.body.surfaceUp * dot(newFlat, f.body.surfaceUp), {0, 0, -1});
    f.body.frame.up = f.body.surfaceUp;
    f.body.frame.forward = f.body.facing;
    f.body.frame.orthonormalize();

    if (splashDive && diveHop > 0.15f)
      f.behaviour = uint16_t(JungleBehaviour::SplashDive);
    else if (swimBlend_ > 0.45f)
      f.behaviour = uint16_t(JungleBehaviour::CreekSwim);
    else if (diveHop > 0.15f)
      f.behaviour = uint16_t(JungleBehaviour::CreekHop);
    else
      f.behaviour = uint16_t(JungleBehaviour::CreekCrouch);

    // Traveling-wave lateral spine & dorsal-crest tail undulation!
    float waveFreq = swimBlend_ > 0.3f ? 7.8f : (movingBlend > 0.2f ? 5.2f : 1.9f);
    float wavePhase = t * waveFreq;
    float waveAmp = 0.07f + 0.15f * movingBlend + 0.24f * swimBlend_;
    float hopPitch = diveHop > 0.05f ? (0.34f * std::cos(hopPhase_ * cliff_flight::pi)) : 0.f;

    using jungle_detail::quatEuler;
    Rotations local{};
    local[0] = quatEuler(hopPitch, 0.f, 0.f);
    local[1] = quatEuler(0.f, waveAmp * 0.65f * std::sin(wavePhase - 0.5f), 0.f);       // pelvis
    local[2] = quatEuler(0.03f * throatPulse_, waveAmp * 0.55f * std::sin(wavePhase), 0.f); // spine
    local[3] = quatEuler(0.06f * (1.f - swimBlend_), -waveAmp * 0.45f * std::sin(wavePhase + 0.4f), 0.f); // chest
    // Throat sac drops slightly on inhale (paired with smooth radial scale in evaluateBonePalette).
    local[4] = quatEuler(-0.14f * throatPulse_, 0.f, 0.f);                              // throat
    local[5] = quatEuler(0.06f * (1.f - swimBlend_) - 0.04f * throatPulse_,
                         lookYaw_ * 0.55f - waveAmp * 0.35f * std::sin(wavePhase + 0.8f), 0.f); // head
    // 4-segment traveling-wave tail & crest fin undulation!
    local[6] = quatEuler(0.f, waveAmp * 0.95f * std::sin(wavePhase - 1.15f), 0.f);      // tail.1
    local[7] = quatEuler(0.f, waveAmp * 1.25f * std::sin(wavePhase - 1.85f), 0.f);      // tail.2
    local[8] = quatEuler(0.f, waveAmp * 1.45f * std::sin(wavePhase - 2.55f), 0.f);      // tail.3
    local[9] = quatEuler(0.f, waveAmp * 1.55f * std::sin(wavePhase - 3.20f), 0.f);      // tail.tip

    // When swimming or mid-splash-dive, sweep legs sleekly aft along flanks!
    if (swimBlend_ > 0.55f || diveHop > 0.25f) {
      float tuck = std::max(swimBlend_, diveHop);
      for (int i = 0; i < 4; ++i) {
        const auto &limb = def.limbs[size_t(i)];
        float s = limb.side ? 1.f : -1.f;
        local[size_t(limb.joints[0])] = quatEuler(0.35f * tuck, s * 0.72f * tuck, -s * 0.20f * tuck);
        local[size_t(limb.joints[1])] = quatEuler(0.25f * tuck, s * 0.25f * tuck, 0.f);
        local[size_t(limb.joints[2])] = quatEuler(0.15f * tuck, 0.f, 0.f);
      }
      forwardKinematics(def, f, local);
      for (int i = 0; i < 4; ++i) {
        int footJ = def.limbs[size_t(i)].joints[3];
        f.feet[size_t(i)].contact = f.joint[size_t(footJ)];
        f.feet[size_t(i)].target = f.feet[size_t(i)].contact;
        f.feet[size_t(i)].state = FootPhase::Lifting;
        f.feet[size_t(i)].load = 0.f;
      }
      return;
    }

    forwardKinematics(def, f, local);

    // Slope-reach compliance for sprawled amphibian limbs.
    {
      float extraDrop = 0.f;
      for (int i = 0; i < 4; ++i) {
        if (f.feet[size_t(i)].state != FootPhase::Planted)
          continue;
        const auto &limb = def.limbs[size_t(i)];
        V3 hipPos = f.joint[size_t(limb.joints[0])];
        V3 target = f.feet[size_t(i)].contact;
        target.y = query(target.x, target.z).height;
        float d = length(target - hipPos);
        if (d > limb.reach * 0.98f)
          extraDrop = std::max(extraDrop, d - limb.reach * 0.98f + 0.004f);
      }
      if (extraDrop > 0.f) {
        f.body.position.y -= std::min(extraDrop, def.standHeight * 0.30f);
        forwardKinematics(def, f, local);
      }
    }

    constexpr float duty = 0.62f;
    constexpr float stepLift = 0.032f;
    constexpr float strideHorizon = 0.055f;

    for (int i = 0; i < 4; ++i) {
      auto &ft = f.feet[size_t(i)];
      const auto &limb = def.limbs[size_t(i)];
      V3 restFoot = bind[size_t(limb.joints[3])];
      V3 lead = f.body.velocity * (strideHorizon * movingBlend);
      V3 nominalWorld = f.body.position + flatFrame.toWorldDir({restFoot.x, 0.f, restFoot.z}) + lead;
      JungleGroundSample gNom = query(nominalWorld.x, nominalWorld.z);
      V3 idealFoot{nominalWorld.x, gNom.height, nominalWorld.z};

      float ph = std::fmod(gaitCycle_ + gaitOffset(i), 1.f);
      if (ph < 0.f)
        ph += 1.f;
      ft.phase = ph;

      bool shouldSwing = (movingBlend > 0.14f) && (ph >= duty);
      V3 hipNow = f.joint[size_t(limb.joints[0])];
      if (!shouldSwing && movingBlend > 0.14f && length(ft.contact - hipNow) > limb.reach * 0.97f)
        shouldSwing = true;
      float drift = length({ft.contact.x - idealFoot.x, 0.f, ft.contact.z - idealFoot.z});
      if (!shouldSwing && movingBlend <= 0.14f && drift > limb.reach * 0.18f) {
        ft.contact = idealFoot;
        ft.contactNormal = safeUnit(gNom.normal);
        ++ft.contactSeq;
      }

      V3 footPos = ft.contact;
      if (shouldSwing) {
        float swingU = std::clamp((ph - duty) / (1.f - duty), 0.f, 1.f);
        if (ft.state == FootPhase::Planted) {
          swingStart_[size_t(i)] = ft.contact;
          ft.state = FootPhase::Swinging;
        }
        swingGoal_[size_t(i)] = idealFoot;
        swingGoalNormal_[size_t(i)] = safeUnit(gNom.normal);
        float sSmooth = swingU * swingU * (3.f - 2.f * swingU);
        float arc = std::sin(swingU * cliff_flight::pi) * stepLift * movingBlend;
        V3 interp = swingStart_[size_t(i)] * (1.f - sSmooth) + swingGoal_[size_t(i)] * sSmooth;
        JungleGroundSample gMid = query(interp.x, interp.z);
        footPos = {interp.x, std::max(interp.y, gMid.height) + arc, interp.z};
        ft.target = swingGoal_[size_t(i)];
        ft.targetNormal = swingGoalNormal_[size_t(i)];
        ft.swingT = swingU;
        ft.load = 0.f;
      } else {
        if (ft.state != FootPhase::Planted) {
          JungleGroundSample gLand = query(swingGoal_[size_t(i)].x, swingGoal_[size_t(i)].z);
          ft.contact = {swingGoal_[size_t(i)].x, gLand.height, swingGoal_[size_t(i)].z};
          ft.contactNormal = safeUnit(gLand.normal);
          ft.state = FootPhase::Planted;
          ft.swingT = 0.f;
          ++ft.contactSeq;
        } else {
          JungleGroundSample gPin = query(ft.contact.x, ft.contact.z);
          ft.contact.y = gPin.height;
          ft.contactNormal = safeUnit(gPin.normal);
        }
        ft.target = ft.contact;
        ft.targetNormal = ft.contactNormal;
        ft.load = 0.25f;
        footPos = ft.contact;
      }

      float s = limb.side ? 1.f : -1.f;
      V3 poleLocal{s * 0.85f, 0.50f, i < 2 ? 0.22f : -0.18f};
      jungle_detail::solveLimbFabrik(def, bind, f, i, footPos, ft.contactNormal,
                                     poleLocal, f.body.frame, 2.50f);
    }
  }

  void step(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &world) override {
    auto query = [&](float x, float z) -> JungleGroundSample {
      float h = world.heightSource ? world.heightSource(x, z) : 0.f;
      return {h, {0, 1, 0}, false};
    };
    stepQuery(def, f, intent, query);
  }
};

// ---------------------------------------------------------------------------
// Drive 4: JungleBeetleDrive (Iridescent Jungle Beetle)
// True 6-leg alternating insect tripod gait (Tripod A: L1, R2, L3;
// Tripod B: R1, L2, R3) with FABRIK tarsus grounding over curved nurse logs
// and mossy boulders, plus articulated antennae sweep & pronotum probe.
// ---------------------------------------------------------------------------
class JungleBeetleDrive : public Drive {
  float phaseOffset_ = 0.f;
  float gaitCycle_ = 0.f;
  float alertBlend_ = 0.f;
  std::array<V3, 6> swingStart_{};
  std::array<V3, 6> swingGoal_{};
  std::array<V3, 6> swingGoalNormal_{{V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0},
                                      V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}}};
  bool ready_ = false;

  static float tripodOffset(int limb) {
    // Tripod A: L1(0), R2(3), L3(4) -> 0.0
    // Tripod B: R1(1), L2(2), R3(5) -> 0.5
    constexpr std::array<float, 6> off{0.0f, 0.5f, 0.5f, 0.0f, 0.0f, 0.5f};
    return off[size_t(limb)];
  }

public:
  explicit JungleBeetleDrive(float phaseOffset = 0.f)
      : phaseOffset_(phaseOffset) {}

  void setAlert(float alert) { alertBlend_ = std::clamp(alert, 0.f, 1.f); }

  void initialize(const SkeletonDef &def, CreatureFrame &f,
                  const JungleGroundQuery &query, V3 startPos = {0, 0, 0},
                  V3 facing = {0, 0, -1}) {
    f = CreatureFrame{};
    f.tick = 0;
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    JungleGroundSample gs = query(startPos.x, startPos.z);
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
    const auto bind = jungle_detail::bindPositions(def);
    for (int i = 0; i < 6; ++i) {
      V3 footRest = bind[size_t(def.limbs[size_t(i)].joints[3])];
      V3 worldEst = f.body.position + f.body.frame.toWorldDir(footRest);
      JungleGroundSample fg = query(worldEst.x, worldEst.z);
      V3 grounded{worldEst.x, fg.height, worldEst.z};
      auto &ft = f.feet[size_t(i)];
      ft.contact = ft.target = grounded;
      ft.contactNormal = ft.targetNormal = safeUnit(fg.normal);
      ft.state = FootPhase::Planted;
      ft.phase = tripodOffset(i);
      ft.swingT = 0.f;
      ft.load = 1.f / 6.f;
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
                 const JungleGroundQuery &query) {
    if (!ready_)
      initialize(def, f, query);
    const float dt = cliff_flight::dt;
    ++f.tick;
    f.behaviourClock += dt;

    constexpr float maxSpeed = 0.34f;
    V3 desiredV{intent.desiredVelocity.x, 0.f, intent.desiredVelocity.z};
    float desiredMag = length(desiredV);
    if (desiredMag > maxSpeed)
      desiredV = desiredV * (maxSpeed / desiredMag);

    float alpha = 1.f - std::exp(-11.f * dt);
    f.body.velocity.x += (desiredV.x - f.body.velocity.x) * alpha;
    f.body.velocity.z += (desiredV.z - f.body.velocity.z) * alpha;
    f.body.velocity.y = 0.f;

    V3 nextPos{f.body.position.x + f.body.velocity.x * dt, f.body.position.y,
               f.body.position.z + f.body.velocity.z * dt};
    float speed = std::hypot(f.body.velocity.x, f.body.velocity.z);

    V3 wantFacing = speed > 0.02f
                        ? V3{f.body.velocity.x / speed, 0.f, f.body.velocity.z / speed}
                        : safeUnit({intent.desiredFacing.x, 0.f, intent.desiredFacing.z},
                                   f.body.facing);
    V3 curFlat = safeUnit({f.body.facing.x, 0.f, f.body.facing.z}, {0, 0, -1});
    float crossY = curFlat.z * wantFacing.x - curFlat.x * wantFacing.z;
    float dotF = std::clamp(curFlat.x * wantFacing.x + curFlat.z * wantFacing.z, -1.f, 1.f);
    float stepTurn = std::clamp(std::atan2(crossY, dotF), -5.0f * dt, 5.0f * dt);
    float ct = std::cos(stepTurn), st = std::sin(stepTurn);
    V3 newFlat = safeUnit({curFlat.x * ct + curFlat.z * st, 0.f,
                           -curFlat.x * st + curFlat.z * ct},
                          {0, 0, -1});

    const auto bind = jungle_detail::bindPositions(def);
    BodyFrame flatFrame{};
    flatFrame.up = {0, 1, 0};
    flatFrame.forward = newFlat;
    flatFrame.orthonormalize();

    float sumH = 0.f;
    V3 sumN{0, 0, 0};
    for (int i = 0; i < 6; ++i) {
      V3 rest = bind[size_t(def.limbs[size_t(i)].joints[3])];
      V3 wPos = nextPos + flatFrame.toWorldDir({rest.x, 0.f, rest.z});
      JungleGroundSample fg = query(wPos.x, wPos.z);
      sumH += fg.height;
      sumN = sumN + fg.normal;
    }
    float meanFootH = sumH / 6.f;
    V3 terrainN = safeUnit(sumN * (1.f / 6.f), {0, 1, 0});
    f.body.surfaceUp = safeUnit(f.body.surfaceUp * 0.80f + terrainN * 0.20f);
    f.body.gravityUp = {0, 1, 0};

    float movingBlend = jungle_detail::smoothstep(0.015f, 0.06f, speed);
    gaitCycle_ += dt * 3.8f * (0.55f + 0.85f * std::min(1.6f, speed / 0.16f)) * movingBlend;
    if (gaitCycle_ >= 1000.f)
      gaitCycle_ -= 1000.f;

    float bob = movingBlend * 0.0028f * std::sin(gaitCycle_ * 4.f * cliff_flight::pi);
    f.body.position = {nextPos.x, meanFootH + bob, nextPos.z};
    f.body.facing = safeUnit(
        newFlat - f.body.surfaceUp * dot(newFlat, f.body.surfaceUp), {0, 0, -1});
    f.body.frame.up = f.body.surfaceUp;
    f.body.frame.forward = f.body.facing;
    f.body.frame.orthonormalize();
    f.behaviour = uint16_t(JungleBehaviour::TripodCrawl);

    // Rigid armored elytra + subtle pronotum probe + lively sweeping antennae!
    const float t = f.behaviourClock + phaseOffset_;
    float crawlRoll = movingBlend * 0.032f * std::sin(gaitCycle_ * 2.f * cliff_flight::pi);
    using jungle_detail::quatEuler;
    Rotations local{};
    local[0] = quatEuler(0.f, 0.f, crawlRoll);
    local[1] = quatEuler(0.01f * std::sin(t * 2.1f), 0.f, -crawlRoll * 0.4f);   // abdomen
    local[2] = quatEuler(0.035f * std::sin(t * 1.9f) + 0.06f * alertBlend_,
                         0.06f * std::sin(t * 1.4f), 0.f);                      // pronotum
    local[3] = quatEuler(0.08f * std::sin(t * 2.7f) + 0.12f * alertBlend_,
                         0.11f * std::sin(t * 2.1f), 0.f);                      // head + horn
    // Articulated antennae sweep actively ahead of travel!
    float sweepFreq = 5.4f + 2.8f * alertBlend_;
    local[4] = quatEuler(0.24f * std::sin(t * sweepFreq),
                         0.42f * std::sin(t * (sweepFreq * 0.72f)) - 0.14f, 0.f); // ant.L
    local[5] = quatEuler(0.24f * std::cos(t * sweepFreq + 0.4f),
                         0.42f * std::sin(t * (sweepFreq * 0.72f) + 1.3f) + 0.14f, 0.f); // ant.R
    local[6] = quatEuler(0.015f * std::sin(t * 2.5f), 0.f, 0.f);                // elytra crest

    forwardKinematics(def, f, local);

    // Log-curvature reach compliance so all planted tarsi grip curved bark cleanly.
    {
      float extraDrop = 0.f;
      for (int i = 0; i < 6; ++i) {
        if (f.feet[size_t(i)].state != FootPhase::Planted)
          continue;
        const auto &limb = def.limbs[size_t(i)];
        V3 hipPos = f.joint[size_t(limb.joints[0])];
        V3 target = f.feet[size_t(i)].contact;
        target.y = query(target.x, target.z).height;
        float d = length(target - hipPos);
        if (d > limb.reach * 0.98f)
          extraDrop = std::max(extraDrop, d - limb.reach * 0.98f + 0.002f);
      }
      if (extraDrop > 0.f) {
        f.body.position.y -= std::min(extraDrop, def.standHeight * 0.30f);
        forwardKinematics(def, f, local);
      }
    }

    // Duty > 0.55 guarantees at least 3 legs (a full tripod) are always planted!
    constexpr float duty = 0.58f;
    constexpr float stepLift = 0.016f;
    constexpr float strideHorizon = 0.028f;

    for (int i = 0; i < 6; ++i) {
      auto &ft = f.feet[size_t(i)];
      const auto &limb = def.limbs[size_t(i)];
      V3 restFoot = bind[size_t(limb.joints[3])];
      V3 lead = f.body.velocity * (strideHorizon * movingBlend);
      V3 nominalWorld = f.body.position + flatFrame.toWorldDir({restFoot.x, 0.f, restFoot.z}) + lead;
      JungleGroundSample gNom = query(nominalWorld.x, nominalWorld.z);
      V3 idealFoot{nominalWorld.x, gNom.height, nominalWorld.z};

      float ph = std::fmod(gaitCycle_ + tripodOffset(i), 1.f);
      if (ph < 0.f)
        ph += 1.f;
      ft.phase = ph;

      bool shouldSwing = (movingBlend > 0.14f) && (ph >= duty);
      float drift = length({ft.contact.x - idealFoot.x, 0.f, ft.contact.z - idealFoot.z});
      if (!shouldSwing && movingBlend <= 0.14f && drift > limb.reach * 0.22f) {
        ft.contact = idealFoot;
        ft.contactNormal = safeUnit(gNom.normal);
        ++ft.contactSeq;
      }

      V3 footPos = ft.contact;
      if (shouldSwing) {
        float swingU = std::clamp((ph - duty) / (1.f - duty), 0.f, 1.f);
        if (ft.state == FootPhase::Planted) {
          swingStart_[size_t(i)] = ft.contact;
          ft.state = FootPhase::Swinging;
        }
        swingGoal_[size_t(i)] = idealFoot;
        swingGoalNormal_[size_t(i)] = safeUnit(gNom.normal);
        float sSmooth = swingU * swingU * (3.f - 2.f * swingU);
        float arc = std::sin(swingU * cliff_flight::pi) * stepLift * movingBlend;
        V3 interp = swingStart_[size_t(i)] * (1.f - sSmooth) + swingGoal_[size_t(i)] * sSmooth;
        JungleGroundSample gMid = query(interp.x, interp.z);
        footPos = {interp.x, std::max(interp.y, gMid.height) + arc, interp.z};
        ft.target = swingGoal_[size_t(i)];
        ft.targetNormal = swingGoalNormal_[size_t(i)];
        ft.swingT = swingU;
        ft.load = 0.f;
      } else {
        if (ft.state != FootPhase::Planted) {
          JungleGroundSample gLand = query(swingGoal_[size_t(i)].x, swingGoal_[size_t(i)].z);
          ft.contact = {swingGoal_[size_t(i)].x, gLand.height, swingGoal_[size_t(i)].z};
          ft.contactNormal = safeUnit(gLand.normal);
          ft.state = FootPhase::Planted;
          ft.swingT = 0.f;
          ++ft.contactSeq;
        } else {
          JungleGroundSample gPin = query(ft.contact.x, ft.contact.z);
          ft.contact.y = gPin.height;
          ft.contactNormal = safeUnit(gPin.normal);
        }
        ft.target = ft.contact;
        ft.targetNormal = ft.contactNormal;
        ft.load = 1.f / 3.f;
        footPos = ft.contact;
      }

      float s = limb.side ? 1.f : -1.f;
      V3 poleLocal{s * 0.80f, 0.58f, i < 2 ? -0.15f : (i >= 4 ? 0.18f : 0.f)};
      jungle_detail::solveLimbFabrik(def, bind, f, i, footPos, ft.contactNormal,
                                     poleLocal, f.body.frame, 2.55f);
    }
  }

  void step(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &world) override {
    auto query = [&](float x, float z) -> JungleGroundSample {
      float h = world.heightSource ? world.heightSource(x, z) : 0.f;
      return {h, {0, 1, 0}, false};
    };
    stepQuery(def, f, intent, query);
  }
};

} // namespace creature

namespace planet::jungle_fauna {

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

inline void bindLimb(WeightAccum &acc,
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
// In-memory smooth anatomical skin weight binding across all 3 LODs for all
// 4 cooked Jungle fauna .pbrbin packages (NEVER mutates cooked files on disk).
// ---------------------------------------------------------------------------
inline void bindPackageSkin(pbr_asset::Package &pkg,
                            creature::JungleRigKind kind) {
  const auto &def = creature::jungleSkeletonDef(kind);
  const auto bind = creature::jungle_detail::bindPositions(def);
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

  // Ensure unfolded canopy glider wingspan is never frustum- or shadow-culled.
  if (kind == creature::JungleRigKind::CanopyWingGlider)
    pkg.radius = std::max(pkg.radius, 1.35f);

  pkg.skinVertices.resize(pkg.vertices.size());
  using creature::jungle_detail::smoothstep;
  using detail::WeightAccum;

  for (size_t vi = 0; vi < pkg.vertices.size(); ++vi) {
    const V3 p = pkg.vertices[vi].pos;
    WeightAccum acc{};

    switch (kind) {
    case creature::JungleRigKind::DappledForestGrazer: {
      // Legs below belly (Y < 0.60) split cleanly between front (Z < 0.15) & rear (Z > 0.25).
      float legHeight = 1.f - smoothstep(0.50f, 0.72f, p.y);
      float frontLegZ = 1.f - smoothstep(0.02f, 0.18f, p.z);
      float rearLegZ = smoothstep(0.28f, 0.44f, p.z);
      float legMask = legHeight * std::max(frontLegZ, rearLegZ);

      // Independent alert ears (Y > 1.20, |X| > 0.075, Z in [-0.48, -0.12]).
      float earMask = smoothstep(1.18f, 1.24f, p.y) *
                      smoothstep(0.068f, 0.098f, std::abs(p.x)) *
                      (1.f - legMask);

      // Rigid cranium + curved horns (Y > 1.12 or Z < -0.44, outside ears).
      float headMask = std::max(
          smoothstep(1.12f, 1.20f, p.y),
          (1.f - smoothstep(-0.48f, -0.38f, p.z)) * smoothstep(0.96f, 1.08f, p.y));
      headMask *= (1.f - legMask) * (1.f - earMask);

      // Small drooping tail behind rump (Z > 0.58, Y > 0.56, |X| < 0.065).
      float tailMask = smoothstep(0.56f, 0.62f, p.z) *
                       smoothstep(0.55f, 0.65f, p.y) *
                       (1.f - smoothstep(0.045f, 0.085f, std::abs(p.x)));

      float bodyMask = std::max(0.f, 1.f - legMask - earMask - headMask - tailMask);

      if (legMask > 1e-4f) {
        int limbIdx = (p.z < 0.22f ? 0 : 2) + (p.x >= 0.f ? 1 : 0);
        detail::bindLimb(acc, bind, def.limbs[size_t(limbIdx)], p, 0.11f, legMask);
      }
      if (earMask > 1e-4f) {
        int earJ = p.x < 0.f ? 6 : 7;
        float tip = smoothstep(0.085f, 0.145f, std::abs(p.x));
        acc.add(earJ, earMask * (0.45f + 0.55f * tip));
        acc.add(5, earMask * 0.55f * (1.f - tip));
      }
      if (headMask > 1e-4f) {
        float rigid = smoothstep(1.14f, 1.24f, p.y);
        acc.add(5, headMask * (0.62f + 0.38f * rigid));
        acc.add(4, headMask * 0.38f * (1.f - rigid));
      }
      if (tailMask > 1e-4f) {
        constexpr int tailChain[3]{1, 8, 9};
        detail::addCapsuleChain(acc, bind, tailChain, 3, p, 0.09f, tailMask);
      }
      if (bodyMask > 1e-4f) {
        constexpr int spineChain[5]{1, 2, 3, 4, 5};
        detail::addCapsuleChain(acc, bind, spineChain, 5, p, 0.19f, bodyMask);
      }
      break;
    }

    case creature::JungleRigKind::CanopyWingGlider: {
      // 1) 4 arboreal legs below belly (Y < 0.215)
      float legHeight = 1.f - smoothstep(0.165f, 0.225f, p.y);
      float frontLegZ = 1.f - smoothstep(-0.18f, -0.10f, p.z);
      float rearLegZ = smoothstep(-0.10f, -0.02f, p.z) * (1.f - smoothstep(0.06f, 0.13f, p.z));
      float legMask = legHeight * std::max(frontLegZ, rearLegZ);

      // 2) Long slender tail + leaf rudder paddle (Z > 0.095, strictly outside wings)
      float tailMask = smoothstep(0.095f, 0.145f, p.z) * (1.f - legMask);

      // 3) Folded dorsal amber wing membranes (Y > 0.23 - 0.26*Z, Y < 0.355 so ear frills stay pure head!)
      float wingFloor = 0.228f - 0.26f * p.z;
      float wingMask = smoothstep(-0.235f, -0.175f, p.z) *
                       (1.f - smoothstep(0.105f, 0.155f, p.z)) *
                       smoothstep(wingFloor - 0.020f, wingFloor + 0.022f, p.y) *
                       (1.f - smoothstep(0.342f, 0.365f, p.y)) *
                       smoothstep(0.014f, 0.036f, std::abs(p.x)) *
                       (1.f - legMask);

      // 4) Head + swept-back ear frills (Z < -0.28 or Y > 0.36)
      float headMask = std::max(
          (1.f - smoothstep(-0.31f, -0.24f, p.z)) * smoothstep(0.31f, 0.36f, p.y),
          smoothstep(0.355f, 0.385f, p.y)) * (1.f - legMask) * (1.f - wingMask);

      float bodyMask = std::max(0.f, 1.f - legMask - tailMask - wingMask - headMask);

      if (legMask > 1e-4f) {
        int limbIdx = (p.z < -0.13f ? 0 : 2) + (p.x >= 0.f ? 1 : 0);
        detail::bindLimb(acc, bind, def.limbs[size_t(limbIdx)], p, 0.055f, legMask);
      }
      if (wingMask > 1e-4f) {
        int wBase = p.x < 0.f ? 8 : 12;
        int wChain[4]{wBase, wBase + 1, wBase + 2, wBase + 3};
        detail::addCapsuleChain(acc, bind, wChain, 4, p, 0.055f, wingMask);
      }
      if (tailMask > 1e-4f) {
        constexpr int tailChain[4]{1, 5, 6, 7};
        detail::addCapsuleChain(acc, bind, tailChain, 4, p, 0.068f, tailMask);
      }
      if (headMask > 1e-4f) {
        float cranium = 1.f - smoothstep(-0.34f, -0.26f, p.z);
        acc.add(4, headMask * (0.55f + 0.45f * cranium));
        acc.add(3, headMask * 0.45f * (1.f - cranium));
      }
      if (bodyMask > 1e-4f) {
        constexpr int spineChain[4]{1, 0, 2, 3};
        detail::addCapsuleChain(acc, bind, spineChain, 4, p, 0.085f, bodyMask);
      }
      break;
    }

    case creature::JungleRigKind::CreekCrestAmphibian: {
      // 1) 4 sprawled amphibian legs (|X| > 0.052 or Y < 0.060 outside central belly)
      float legHeight = 1.f - smoothstep(0.055f, 0.105f, p.y);
      float legSide = smoothstep(0.048f, 0.072f, std::abs(p.x));
      float frontLegZ = (1.f - smoothstep(-0.11f, -0.07f, p.z)) * smoothstep(-0.23f, -0.20f, p.z);
      float rearLegZ = smoothstep(-0.06f, -0.02f, p.z) * (1.f - smoothstep(0.045f, 0.080f, p.z));
      float legMask = std::max(legHeight, legSide * (1.f - smoothstep(0.095f, 0.125f, p.y))) *
                      std::max(frontLegZ, rearLegZ);

      // 2) Ventral throat-sac region (Z in [-0.265, -0.155], Y < 0.115, |X| < 0.052)
      float throatMask = smoothstep(-0.275f, -0.240f, p.z) *
                         (1.f - smoothstep(-0.175f, -0.140f, p.z)) *
                         (1.f - smoothstep(0.095f, 0.120f, p.y)) *
                         (1.f - smoothstep(0.036f, 0.058f, std::abs(p.x))) *
                         (1.f - legMask);

      // 3) Swimming crest tail (Z > 0.060)
      float tailMask = smoothstep(0.055f, 0.095f, p.z) * (1.f - legMask);

      // 4) Head + external feathery gills (Z < -0.185, outside throat & front legs)
      float headMask = (1.f - smoothstep(-0.225f, -0.175f, p.z)) *
                       (1.f - legMask) * (1.f - throatMask);

      float bodyMask = std::max(0.f, 1.f - legMask - throatMask - tailMask - headMask);

      if (legMask > 1e-4f) {
        int limbIdx = (p.z < -0.08f ? 0 : 2) + (p.x >= 0.f ? 1 : 0);
        detail::bindLimb(acc, bind, def.limbs[size_t(limbIdx)], p, 0.038f, legMask);
      }
      if (throatMask > 1e-4f) {
        acc.add(4, throatMask * 0.78f);
        acc.add(3, throatMask * 0.22f);
      }
      if (headMask > 1e-4f) {
        acc.add(5, headMask * 0.78f);
        acc.add(3, headMask * 0.22f);
      }
      if (tailMask > 1e-4f) {
        constexpr int tailChain[5]{1, 6, 7, 8, 9};
        detail::addCapsuleChain(acc, bind, tailChain, 5, p, 0.048f, tailMask);
      }
      if (bodyMask > 1e-4f) {
        constexpr int spineChain[4]{1, 2, 3, 5};
        detail::addCapsuleChain(acc, bind, spineChain, 4, p, 0.068f, bodyMask);
      }
      break;
    }

    case creature::JungleRigKind::IridescentJungleBeetle: {
      // 1) 6 legs below carapace rim (Y < 0.054 and outside ventral sternum)
      float legHeight = 1.f - smoothstep(0.038f, 0.056f, p.y);
      float legLateral = smoothstep(0.024f, 0.042f, std::abs(p.x));
      float legMask = legHeight * (0.35f + 0.65f * legLateral);
      // Keep low legs below Y < 0.036 purely leg-weighted.
      legMask = std::max(legMask, 1.f - smoothstep(0.026f, 0.038f, p.y));

      // 2) Articulated antennae / front palps (Z < -0.090, Y in [0.048, 0.082], |X| in [0.015, 0.036])
      float antMask = (1.f - smoothstep(-0.096f, -0.084f, p.z)) *
                      smoothstep(0.046f, 0.056f, p.y) *
                      (1.f - smoothstep(0.078f, 0.090f, p.y)) *
                      smoothstep(0.013f, 0.022f, std::abs(p.x)) *
                      (1.f - smoothstep(0.034f, 0.044f, std::abs(p.x))) *
                      (1.f - legMask);

      // 3) Horned head capsule (Z < -0.078, Y > 0.044)
      float headMask = (1.f - smoothstep(-0.086f, -0.072f, p.z)) *
                       (1.f - legMask) * (1.f - antMask);

      // 4) Pronotum shield (Z in [-0.078, -0.022]) vs Abdomen/Elytra (Z > -0.022)
      float bodyMask = std::max(0.f, 1.f - legMask - antMask - headMask);

      if (legMask > 1e-4f) {
        int pair = (p.z < -0.036f) ? 0 : (p.z > 0.036f ? 4 : 2);
        int limbIdx = pair + (p.x >= 0.f ? 1 : 0);
        detail::bindLimb(acc, bind, def.limbs[size_t(limbIdx)], p, 0.022f, legMask);
      }
      if (antMask > 1e-4f) {
        int antJ = p.x < 0.f ? 4 : 5;
        acc.add(antJ, antMask * 0.80f);
        acc.add(3, antMask * 0.20f);
      }
      if (headMask > 1e-4f) {
        acc.add(3, headMask * 0.82f);
        acc.add(2, headMask * 0.18f);
      }
      if (bodyMask > 1e-4f) {
        float elytraBlend = smoothstep(-0.030f, -0.010f, p.z);
        float crest = smoothstep(0.085f, 0.115f, p.y) * elytraBlend;
        acc.add(2, bodyMask * (1.f - elytraBlend));
        acc.add(1, bodyMask * elytraBlend * (1.f - 0.35f * crest));
        acc.add(6, bodyMask * elytraBlend * 0.35f * crest);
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
                                creature::JungleRigKind kind,
                                std::vector<Matrix> &out,
                                float wingSpanScale = 1.92f,
                                float throatPulse = 0.f,
                                V3 anchorOrigin = {0, 0, 0},
                                const cliff_flight::BodyFrame *anchorFrame = nullptr) {
  const auto bind = creature::jungle_detail::bindPositions(def);
  const Matrix id = pbr_asset::identityMatrix();
  const size_t n = std::min(def.joints.size(), size_t(creature::maxJoints));
  out.assign(n, id);

  creature::Quat invAnchor{0, 0, 0, 1};
  if (anchorFrame)
    invAnchor = creature::jungle_detail::quatInverse(
        creature::Quat::fromFrame(*anchorFrame));

  const float breath = 0.016f * std::sin(f.behaviourClock * 2.35f);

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

    if (kind == creature::JungleRigKind::CanopyWingGlider &&
        def.joints[i].role == creature::Role::Wing && wingSpanScale > 1.05f) {
      // Stretch smoothly along the exact posed wing-span direction so consecutive
      // wing bones join with zero seam gaps and positive determinant (~1.18).
      V3 spanDir{};
      if ((i >= 8 && i <= 10) || (i >= 12 && i <= 14)) {
        V3 nextP = anchorFrame
                       ? anchorFrame->toLocalPoint(anchorOrigin, f.joint[i + 1])
                       : (f.joint[i + 1] - anchorOrigin);
        spanDir = cliff_flight::safeUnit(nextP - p, {i < 12 ? -1.f : 1.f, 0.f, 0.f});
      } else {
        V3 prevP = anchorFrame
                       ? anchorFrame->toLocalPoint(anchorOrigin, f.joint[i - 1])
                       : (f.joint[i - 1] - anchorOrigin);
        spanDir = cliff_flight::safeUnit(p - prevP, {i < 12 ? -1.f : 1.f, 0.f, 0.f});
      }
      constexpr float thick = 0.80f;
      auto stretch = [&](V3 c) {
        return c * thick + spanDir * (dot(c, spanDir) * (wingSpanScale - thick));
      };
      rx = stretch(rx);
      ry = stretch(ry);
      rz = stretch(rz);
    } else if (kind == creature::JungleRigKind::CreekCrestAmphibian && i == 4) {
      // Rhythmic throat-sac breathing expansion (positive bounded determinant ~1.0..1.24).
      float expand = 1.f + 0.085f * std::clamp(throatPulse, 0.f, 1.f);
      rx = rx * expand;
      ry = ry * (1.f + 0.065f * std::clamp(throatPulse, 0.f, 1.f));
    } else if (kind == creature::JungleRigKind::DappledForestGrazer && i == 3) {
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
// Per-instance Jungle Fauna Controller used by planet::jungle::Layer.
// Drives persistent Stage 2 point-skeleton simulation for all 4 species with
// live Cliff Runner / observer stimulus reactions.
// ---------------------------------------------------------------------------
struct FaunaController {
  creature::JungleRigKind kind = creature::JungleRigKind::DappledForestGrazer;
  creature::CreatureFrame frame{};
  creature::JungleGrazerDrive grazer;
  creature::CanopyGliderDrive glider;
  creature::CreekAmphibianDrive amphibian;
  creature::JungleBeetleDrive beetle;
  bool initialized = false;
  double lastTime = -1.e9;
  float phaseOffset = 0.f;
  bool perchedSite = false;
  bool heroShowcase = false;

  explicit FaunaController(
      creature::JungleRigKind k = creature::JungleRigKind::DappledForestGrazer,
      float phase = 0.f, bool perched = false, bool hero = false)
      : kind(k), grazer(phase), glider(phase, perched), amphibian(phase),
        beetle(phase), phaseOffset(phase), perchedSite(perched),
        heroShowcase(hero) {}

  template <class GroundHeightFn>
  void updateGrazer(double simTime, const Axis &anchorFoot, const V3 &up,
                    const V3 &back, float scale, GroundHeightFn &&groundAt,
                    const Axis *observerD, const V3 *observerVel,
                    std::vector<Matrix> &outPalette, Axis &outWorldFoot,
                    V3 &outUp, V3 &outBack) {
    const auto &def = creature::jungleSkeletonDef(kind);
    V3 radial = normalized(anchorFoot).render();
    V3 baseUp = unit(up);
    V3 baseBack = unit(back - baseUp * dot(baseUp, back));
    V3 baseRight = unit(cross(baseUp, baseBack));
    const double invScale = 1.0 / std::max(0.15, double(scale));

    auto localToPlanet = [&](float lx, float lz) -> Axis {
      return anchorFoot + axis(baseRight * (lx * scale) + baseBack * (lz * scale));
    };
    auto queryObj = [&](float lx, float lz) -> creature::JungleGroundSample {
      Axis wPt = localToPlanet(lx, lz);
      Axis n = normalized(wPt);
      double h = groundAt(n);
      Axis surfPt = n * (radius + h);
      double dy = inner(surfPt - anchorFoot, axis(radial)) * invScale;
      float clampedY = float(std::clamp(dy, -0.50 * double(def.standHeight),
                                        0.50 * double(def.standHeight)));
      constexpr float eps = 0.14f;
      Axis nX1 = normalized(localToPlanet(lx + eps, lz));
      Axis nX0 = normalized(localToPlanet(lx - eps, lz));
      Axis nZ1 = normalized(localToPlanet(lx, lz + eps));
      Axis nZ0 = normalized(localToPlanet(lx, lz - eps));
      float hx = float((groundAt(nX1) - groundAt(nX0)) * invScale);
      float hz = float((groundAt(nZ1) - groundAt(nZ0)) * invScale);
      return {clampedY, cliff_flight::safeUnit({-hx, 2.f * eps, -hz}), false};
    };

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
          obsApproaching = obsDist < 38.f && dot(*observerVel, dirW) < -2.0f;
      }
    }

    const float t = float(simTime) + phaseOffset;
    float cycle = std::fmod(std::abs(t * 0.09f), 1.f);
    bool alert = obsDist < 26.f || obsApproaching;
    float graze = alert ? 0.f : (cycle < 0.50f ? 0.90f : 0.12f);
    float pace = obsApproaching ? 1.55f : ((!alert && cycle > 0.65f && cycle < 0.92f) ? 0.62f : 0.f);
    float lookYaw = std::clamp(std::atan2(toObsLocal.x, -toObsLocal.z), -0.80f, 0.80f);
    float lookPitch = std::clamp(toObsLocal.y * 0.45f, -0.30f, 0.30f);

    grazer.setTargets(graze, alert ? 0.92f : 0.18f,
                      alert ? lookYaw : 0.28f * std::sin(t * 0.55f),
                      alert ? lookPitch : 0.f);
    creature::Intent intent{};
    intent.desiredFacing = {0, 0, -1};
    intent.desiredVelocity = {0.f, 0.f, -pace};

    auto stepCentered = [&]() {
      grazer.stepQuery(def, frame, intent, queryObj);
      grazer.shiftHorizontal(frame, {frame.body.position.x, 0.f, frame.body.position.z});
    };

    double delta = simTime - lastTime;
    if (!initialized || delta < -0.001 || delta > 1.5) {
      grazer.initialize(def, frame, queryObj, {0, 0, 0}, {0, 0, -1});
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

  void updateGliderAir(double simTime, const Axis &orbitCenterFoot,
                       const V3 &orbitUp, const V3 &orbitBack,
                       float rx, float rz, float orbitSpeed,
                       std::vector<Matrix> &outPalette, Axis &outWorldFoot,
                       V3 &outUp, V3 &outBack) {
    const auto &def = creature::jungleSkeletonDef(kind);
    double a = std::remainder(double(orbitSpeed) * simTime + double(phaseOffset),
                              2.0 * pi);
    V3 x = unit(cross(orbitUp, orbitBack));
    V3 z = orbitBack;
    float climbAmp = std::min(1.8f, rx * 0.14f);
    outWorldFoot = orbitCenterFoot +
                   axis(x * (rx * float(std::sin(a))) +
                        z * (rz * float(std::cos(a))) +
                        orbitUp * float(double(climbAmp) * std::sin(a * 2.0)));
    V3 vel = x * float(rx * std::cos(a)) - z * float(rz * std::sin(a)) +
             orbitUp * float(2.0 * double(climbAmp) * std::cos(a * 2.0));
    outBack = unit(vel) * -1.f;
    V3 side = unit(cross(orbitUp, outBack));
    outUp = unit(cross(outBack, side));

    float bankAngle = float(0.26 + 0.18 * std::cos(2.0 * a));
    float thermalLift = float(0.5 + 0.5 * std::cos(2.0 * a));
    glider.evaluateSoar(def, frame, float(simTime), bankAngle, thermalLift);
    evaluateBonePalette(def, frame, kind, outPalette, glider.wingSpanScale());
    initialized = true;
    lastTime = simTime;
  }

  void updateGliderPerch(double simTime, const Axis &anchorFoot, const V3 &up,
                         const V3 &back, const Axis *observerD,
                         const V3 *observerVel, std::vector<Matrix> &outPalette,
                         Axis &outWorldFoot, V3 &outUp, V3 &outBack) {
    const auto &def = creature::jungleSkeletonDef(kind);
    V3 baseUp = unit(up);
    V3 baseBack = unit(back - baseUp * dot(baseUp, back));
    V3 baseRight = unit(cross(baseUp, baseBack));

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
          obsApproaching = obsDist < 24.f && dot(*observerVel, dirW) < -1.8f;
      }
    }

    float alert = (obsApproaching || obsDist < 14.f) ? 0.85f : (obsDist < 22.f ? 0.35f : 0.08f);
    float lookYaw = std::clamp(std::atan2(toObsLocal.x, -toObsLocal.z), -0.75f, 0.75f);
    float lookPitch = std::clamp(toObsLocal.y * 0.40f, -0.35f, 0.35f);
    glider.setPerchStimulus(alert, lookYaw, lookPitch);

    auto barkPlane = [](float, float) -> creature::JungleGroundSample {
      return {0.f, {0, 1, 0}, false};
    };
    glider.evaluatePerch(def, frame, float(simTime), barkPlane);
    evaluateBonePalette(def, frame, kind, outPalette, 1.0f);
    outWorldFoot = anchorFoot;
    outUp = baseUp;
    outBack = baseBack;
    initialized = true;
    lastTime = simTime;
  }

  template <class GroundHeightFn>
  void updateAmphibian(double simTime, const Axis &anchorFoot, const V3 &up,
                       const V3 &back, float scale, bool onStone,
                       GroundHeightFn &&groundAt, const Axis *observerD,
                       const V3 *observerVel, std::vector<Matrix> &outPalette,
                       Axis &outWorldFoot, V3 &outUp, V3 &outBack) {
    const auto &def = creature::jungleSkeletonDef(kind);
    V3 baseUp = unit(up);
    V3 baseBack = unit(back - baseUp * dot(baseUp, back));
    V3 baseRight = unit(cross(baseUp, baseBack));
    V3 radial = normalized(anchorFoot).render();
    const double invScale = 1.0 / std::max(0.15, double(scale));

    auto queryObj = [&](float lx, float lz) -> creature::JungleGroundSample {
      if (onStone) {
        // Curved wet mossy boulder surface (gentle dome curvature matching boulder top).
        float r2 = lx * lx + lz * lz;
        float h = -0.18f * r2;
        V3 n = cliff_flight::safeUnit({0.36f * lx, 1.f, 0.36f * lz});
        return {h, n, false};
      }
      Axis wPt = anchorFoot + axis(baseRight * (lx * scale) + baseBack * (lz * scale));
      Axis n = normalized(wPt);
      double h = groundAt(n);
      Axis surfPt = n * (radius + h);
      double dy = inner(surfPt - anchorFoot, axis(radial)) * invScale;
      float clampedY = float(std::clamp(dy, -0.45 * double(def.standHeight),
                                        0.45 * double(def.standHeight)));
      constexpr float eps = 0.08f;
      Axis nX1 = normalized(anchorFoot + axis(baseRight * ((lx + eps) * scale) + baseBack * (lz * scale)));
      Axis nX0 = normalized(anchorFoot + axis(baseRight * ((lx - eps) * scale) + baseBack * (lz * scale)));
      Axis nZ1 = normalized(anchorFoot + axis(baseRight * (lx * scale) + baseBack * ((lz + eps) * scale)));
      Axis nZ0 = normalized(anchorFoot + axis(baseRight * (lx * scale) + baseBack * ((lz - eps) * scale)));
      float hx = float((groundAt(nX1) - groundAt(nX0)) * invScale);
      float hz = float((groundAt(nZ1) - groundAt(nZ0)) * invScale);
      return {clampedY, cliff_flight::safeUnit({-hx, 2.f * eps, -hz}), false};
    };

    float obsDist = 1e6f;
    V3 toObsLocal{0, 0, -1};
    bool approachFast = false;
    if (observerD) {
      V3 delta = (*observerD - anchorFoot).render();
      obsDist = std::sqrt(dot(delta, delta));
      if (obsDist > 1e-3f) {
        V3 dirW = delta * (1.f / obsDist);
        toObsLocal = {dot(dirW, baseRight), dot(dirW, baseUp), dot(dirW, baseBack)};
        if (observerVel)
          approachFast = obsDist < 12.f && dot(*observerVel, dirW) < -1.5f;
      }
    }

    const float t = float(simTime) + phaseOffset;
    float lookYaw = std::clamp(std::atan2(toObsLocal.x, -toObsLocal.z), -0.65f, 0.65f);
    // Only trigger splash-dive flee when actively approached (not for a stationary camera!).
    bool triggerFlee = !heroShowcase && approachFast;
    amphibian.setStimulus(triggerFlee, false, obsDist < 14.f ? lookYaw : 0.22f * std::sin(t * 0.8f));

    creature::Intent intent{};
    intent.desiredFacing = {0, 0, -1};
    float cycle = std::fmod(std::abs(t * 0.15f), 1.f);
    bool walking = !onStone && (cycle > 0.55f);
    intent.desiredVelocity = {0.f, 0.f, walking ? -0.35f : 0.f};
    intent.crouch = onStone ? 0.25f : 0.15f;

    auto stepCentered = [&]() {
      amphibian.stepQuery(def, frame, intent, queryObj);
      amphibian.shiftHorizontal(frame, {frame.body.position.x, 0.f, frame.body.position.z});
    };

    double delta = simTime - lastTime;
    if (!initialized || delta < -0.001 || delta > 1.5) {
      amphibian.initialize(def, frame, queryObj, {0, 0, 0}, {0, 0, -1});
      int warmTicks = 30 + (int(std::floor(std::abs(simTime * 12.0 + double(phaseOffset) * 17.0))) % 48);
      for (int k = 0; k < warmTicks; ++k)
        stepCentered();
      initialized = true;
    } else if (delta > 1e-4) {
      int steps = std::clamp(int(std::round(delta / double(cliff_flight::dt))), 1, 24);
      for (int k = 0; k < steps; ++k)
        stepCentered();
    }
    lastTime = simTime;

    evaluateBonePalette(def, frame, kind, outPalette, 1.0f, amphibian.throatPulse());
    outWorldFoot = anchorFoot;
    outUp = onStone ? baseUp : radial;
    outBack = unit(baseBack - outUp * dot(outUp, baseBack));
  }

  void updateBeetle(double simTime, const Axis &patrolFoot, const V3 &patrolUp,
                    const V3 &patrolBack, const Axis *observerD,
                    const V3 *observerVel, std::vector<Matrix> &outPalette,
                    Axis &outWorldFoot, V3 &outUp, V3 &outBack) {
    const auto &def = creature::jungleSkeletonDef(kind);
    V3 baseUp = unit(patrolUp);
    V3 baseBack = unit(patrolBack - baseUp * dot(baseUp, patrolBack));

    float obsDist = 1e6f;
    bool obsNear = false;
    if (observerD) {
      V3 delta = (*observerD - patrolFoot).render();
      obsDist = std::sqrt(dot(delta, delta));
      obsNear = obsDist < 4.5f;
      if (observerVel && obsDist < 8.f) {
        V3 dirW = delta * (1.f / std::max(obsDist, 1e-3f));
        if (dot(*observerVel, dirW) < -1.2f)
          obsNear = true;
      }
    }
    beetle.setAlert(obsNear ? 0.9f : 0.2f);

    // Subtle cylindrical bark-log curvature beneath the 6 beetle tarsi.
    auto logSurface = [](float lx, float) -> creature::JungleGroundSample {
      float h = -0.22f * lx * lx;
      V3 n = cliff_flight::safeUnit({0.44f * lx, 1.f, 0.f});
      return {h, n, false};
    };

    creature::Intent intent{};
    intent.desiredFacing = {0, 0, -1};
    intent.desiredVelocity = {0.f, 0.f, obsNear ? -0.24f : -0.15f};

    auto stepCentered = [&]() {
      beetle.stepQuery(def, frame, intent, logSurface);
      beetle.shiftHorizontal(frame, {frame.body.position.x, 0.f, frame.body.position.z});
    };

    double delta = simTime - lastTime;
    if (!initialized || delta < -0.001 || delta > 1.5) {
      beetle.initialize(def, frame, logSurface, {0, 0, 0}, {0, 0, -1});
      int warmTicks = 28 + (int(std::floor(std::abs(simTime * 16.0 + double(phaseOffset) * 23.0))) % 44);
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
    outWorldFoot = patrolFoot;
    outUp = baseUp;
    outBack = baseBack;
  }
};

} // namespace planet::jungle_fauna
