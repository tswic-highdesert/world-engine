#pragma once
#include "creature_world.hpp"
#include "pbr_asset.hpp"
#include "planet_seasons.hpp"
#include "point_skeleton.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <optional>
#include <vector>

namespace creature {

enum class WoodlandRigKind : uint8_t {
  CrestedWoodlandBrowser = 0,
  BarkClimberOmnivore,
  CrestedForagerBird,
  WoodlandSporeBeetle,
  Count
};

enum class WoodlandBehaviour : uint16_t {
  ForestBrowse = 0,
  ForestStride,
  ForestTrot,
  WinterSlowForage,
  AlertScan,
  FloorBound,
  TrunkClimbVertical,
  TrunkClimbDiagonal,
  GroundHopPeck,
  WingTakeoff,
  CanopyGlide,
  TripodCrawl,
  AntennaProbe,
  DefensiveTuck,
  WinterTorpor
};

namespace woodland_detail {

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
                             const char *prefix, float adhesionN = 0.f) {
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

inline void addThreeBoneLimb(SkeletonDef &d, std::array<V3, maxJoints> &world,
                             int parentJoint, int limbIndex, int side,
                             const std::array<V3, 3> &pts,
                             const std::array<float, 3> &radii,
                             const char *prefix, float adhesionN = 0.f) {
  constexpr std::array<Role, 3> roles{Role::Femur, Role::Tibia, Role::Foot};
  constexpr std::array<const char *, 3> parts{"hip", "knee", "foot"};
  LimbDef limb{};
  limb.count = 3;
  limb.side = uint8_t(side);
  limb.mirror = int8_t(limbIndex ^ 1);
  limb.restFoot = pts[2];
  limb.adhesionN = adhesionN;
  float reach = 0.f;
  int prev = parentJoint;
  for (int k = 0; k < 3; ++k) {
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

inline void solveLimbChain(const SkeletonDef &def,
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

} // namespace woodland_detail

// ---------------------------------------------------------------------------
// 1. Crested Woodland Browser (1.52 m long, 1.95 m tall to antler tips, -Z fwd).
//    24 joints, 4 limbs — measured directly from crested-woodland-browser.pbrbin.
// ---------------------------------------------------------------------------
inline SkeletonDef crestedWoodlandBrowserDef() {
  SkeletonDef d{};
  d.species = "crested-woodland-browser";
  d.mass = 115.f;
  d.bodyLength = 1.52f;
  d.standHeight = 0.88f;
  std::array<V3, maxJoints> w{};
  using woodland_detail::addJointWorld;
  using woodland_detail::addQuadrupedLimb;

  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.880f, 0.160f}, 0.20f);
  int pelvis = addJointWorld(d, w, "pelvis", root, Role::Pelvis, {0, 0.870f, 0.500f}, 0.19f);
  int spine = addJointWorld(d, w, "spine", root, Role::Spine, {0, 0.890f, 0.120f}, 0.20f);
  int chest = addJointWorld(d, w, "chest", spine, Role::Spine, {0, 0.880f, -0.150f}, 0.21f);
  int neck = addJointWorld(d, w, "neck", chest, Role::Neck, {0, 1.040f, -0.380f}, 0.14f);
  addJointWorld(d, w, "head", neck, Role::Head, {0, 1.245f, -0.490f}, 0.15f);
  int t0 = addJointWorld(d, w, "tail.root", pelvis, Role::Tail, {0, 0.940f, 0.680f}, 0.06f);
  addJointWorld(d, w, "tail.tip", t0, Role::Tail, {0, 0.830f, 0.745f}, 0.04f);

  const std::array<float, 4> fRad{0.075f, 0.052f, 0.038f, 0.036f};
  const std::array<float, 4> rRad{0.085f, 0.058f, 0.042f, 0.038f};
  addQuadrupedLimb(d, w, chest, 0, 0, true,
                   {V3{-0.108f, 0.690f, -0.135f}, V3{-0.084f, 0.490f, -0.135f},
                    V3{-0.085f, 0.285f, -0.148f}, V3{-0.099f, 0.000f, -0.205f}},
                   fRad, "FL");
  addQuadrupedLimb(d, w, chest, 1, 1, true,
                   {V3{0.108f, 0.690f, -0.135f}, V3{0.084f, 0.490f, -0.135f},
                    V3{0.085f, 0.285f, -0.148f}, V3{0.099f, 0.000f, -0.205f}},
                   fRad, "FR");
  addQuadrupedLimb(d, w, pelvis, 2, 0, false,
                   {V3{-0.095f, 0.710f, 0.540f}, V3{-0.086f, 0.490f, 0.630f},
                    V3{-0.086f, 0.285f, 0.668f}, V3{-0.116f, 0.000f, 0.597f}},
                   rRad, "RL");
  addQuadrupedLimb(d, w, pelvis, 3, 1, false,
                   {V3{0.095f, 0.710f, 0.540f}, V3{0.086f, 0.490f, 0.630f},
                    V3{0.086f, 0.285f, 0.668f}, V3{0.116f, 0.000f, 0.597f}},
                   rRad, "RR");
  return d;
}

// ---------------------------------------------------------------------------
// 2. Bark-Climber Omnivore (1.15 m long, 0.76 m tall, bushy counterbalance tail).
//    25 joints, 4 limbs (adhesionN = 65 N) — measured from bark-climber-omnivore.pbrbin.
// ---------------------------------------------------------------------------
inline SkeletonDef barkClimberOmnivoreDef() {
  SkeletonDef d{};
  d.species = "bark-climber-omnivore";
  d.mass = 7.8f;
  d.bodyLength = 1.15f;
  d.standHeight = 0.34f;
  std::array<V3, maxJoints> w{};
  using woodland_detail::addJointWorld;
  using woodland_detail::addQuadrupedLimb;

  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.340f, -0.060f}, 0.12f);
  int pelvis = addJointWorld(d, w, "pelvis", root, Role::Pelvis, {0, 0.330f, 0.115f}, 0.11f);
  int spine = addJointWorld(d, w, "spine", root, Role::Spine, {0, 0.355f, -0.055f}, 0.12f);
  int chest = addJointWorld(d, w, "chest", spine, Role::Spine, {0, 0.365f, -0.235f}, 0.12f);
  int neck = addJointWorld(d, w, "neck", chest, Role::Neck, {0, 0.460f, -0.345f}, 0.090f);
  addJointWorld(d, w, "head", neck, Role::Head, {0, 0.560f, -0.425f}, 0.095f);
  int t0 = addJointWorld(d, w, "tail.1", pelvis, Role::Tail, {0, 0.305f, 0.285f}, 0.060f);
  int t1 = addJointWorld(d, w, "tail.2", t0, Role::Tail, {0, 0.215f, 0.398f}, 0.054f);
  addJointWorld(d, w, "tail.tip", t1, Role::Tail, {0, 0.160f, 0.525f}, 0.044f);

  const std::array<float, 4> fRad{0.050f, 0.038f, 0.030f, 0.034f};
  const std::array<float, 4> rRad{0.056f, 0.042f, 0.032f, 0.034f};
  addQuadrupedLimb(d, w, chest, 0, 0, true,
                   {V3{-0.075f, 0.295f, -0.243f}, V3{-0.071f, 0.189f, -0.244f},
                    V3{-0.064f, 0.078f, -0.246f}, V3{-0.068f, 0.000f, -0.320f}},
                   fRad, "FL", 65.f);
  addQuadrupedLimb(d, w, chest, 1, 1, true,
                   {V3{0.075f, 0.295f, -0.243f}, V3{0.071f, 0.189f, -0.244f},
                    V3{0.064f, 0.078f, -0.246f}, V3{0.068f, 0.000f, -0.320f}},
                   fRad, "FR", 65.f);
  addQuadrupedLimb(d, w, pelvis, 2, 0, false,
                   {V3{-0.076f, 0.296f, 0.112f}, V3{-0.077f, 0.185f, 0.148f},
                    V3{-0.060f, 0.086f, 0.179f}, V3{-0.071f, 0.000f, 0.098f}},
                   rRad, "RL", 65.f);
  addQuadrupedLimb(d, w, pelvis, 3, 1, false,
                   {V3{0.076f, 0.296f, 0.112f}, V3{0.077f, 0.185f, 0.148f},
                    V3{0.060f, 0.086f, 0.179f}, V3{0.071f, 0.000f, 0.098f}},
                   rRad, "RR", 65.f);
  return d;
}

// ---------------------------------------------------------------------------
// 3. Crested Forager Bird (0.55 m tall, 0.53 m long, folded flank wings -> ~0.95 m span).
//    23 joints, 2 limbs + 2x4-bone wings + crest + tail fan — measured from crested-forager-bird.pbrbin.
// ---------------------------------------------------------------------------
inline SkeletonDef crestedForagerBirdDef() {
  SkeletonDef d{};
  d.species = "crested-forager-bird";
  d.mass = 0.65f;
  d.bodyLength = 0.53f;
  d.standHeight = 0.24f;
  std::array<V3, maxJoints> w{};
  using woodland_detail::addJointWorld;
  using woodland_detail::addThreeBoneLimb;

  // Spine, head, crest, tail fan (indices 0..8)
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.235f, -0.025f}, 0.095f);
  int pelvis = addJointWorld(d, w, "pelvis", root, Role::Pelvis, {0, 0.165f, 0.055f}, 0.085f);
  int chest = addJointWorld(d, w, "chest", root, Role::Spine, {0, 0.295f, -0.085f}, 0.095f);
  int neck = addJointWorld(d, w, "neck", chest, Role::Neck, {0, 0.375f, -0.115f}, 0.068f);
  int head = addJointWorld(d, w, "head", neck, Role::Head, {0, 0.445f, -0.135f}, 0.062f);
  addJointWorld(d, w, "crest", head, Role::Head, {0, 0.505f, -0.115f}, 0.042f);
  int tBase = addJointWorld(d, w, "tail.base", pelvis, Role::Tail, {0, 0.125f, 0.165f}, 0.044f);
  addJointWorld(d, w, "tail.L", tBase, Role::Tail, {-0.028f, 0.085f, 0.245f}, 0.030f);
  addJointWorld(d, w, "tail.R", tBase, Role::Tail, {0.028f, 0.085f, 0.245f}, 0.030f);

  // Left Wing (indices 9..12): folded along -X flank in bind pose
  int lw0 = addJointWorld(d, w, "L.wing.shld", chest, Role::Wing, {-0.092f, 0.310f, -0.095f}, 0.042f);
  int lw1 = addJointWorld(d, w, "L.wing.elbw", lw0, Role::Wing, {-0.112f, 0.255f, -0.010f}, 0.040f);
  int lw2 = addJointWorld(d, w, "L.wing.wrst", lw1, Role::Wing, {-0.098f, 0.210f, 0.065f}, 0.036f);
  addJointWorld(d, w, "L.wing.prim", lw2, Role::Wing, {-0.058f, 0.175f, 0.140f}, 0.032f);

  // Right Wing (indices 13..16): folded along +X flank in bind pose
  int rw0 = addJointWorld(d, w, "R.wing.shld", chest, Role::Wing, {0.092f, 0.310f, -0.095f}, 0.042f);
  int rw1 = addJointWorld(d, w, "R.wing.elbw", rw0, Role::Wing, {0.112f, 0.255f, -0.010f}, 0.040f);
  int rw2 = addJointWorld(d, w, "R.wing.wrst", rw1, Role::Wing, {0.098f, 0.210f, 0.065f}, 0.036f);
  addJointWorld(d, w, "R.wing.prim", rw2, Role::Wing, {0.058f, 0.175f, 0.140f}, 0.032f);

  // Left & Right Avian Legs (indices 17..22)
  const std::array<float, 3> lRad{0.032f, 0.020f, 0.028f};
  addThreeBoneLimb(d, w, pelvis, 0, 0,
                   {V3{-0.044f, 0.120f, -0.032f}, V3{-0.058f, 0.063f, -0.042f},
                    V3{-0.066f, 0.000f, -0.084f}},
                   lRad, "L", 8.f);
  addThreeBoneLimb(d, w, pelvis, 1, 1,
                   {V3{0.044f, 0.120f, -0.032f}, V3{0.058f, 0.063f, -0.042f},
                    V3{0.066f, 0.000f, -0.084f}},
                   lRad, "R", 8.f);
  return d;
}

// ---------------------------------------------------------------------------
// 4. Woodland Spore Beetle (0.32 m long, 0.16 m tall, 6 legs + 2 clubbed antennae).
//    26 joints, 6 limbs (adhesionN = 12 N) — measured from woodland-spore-beetle.pbrbin.
// ---------------------------------------------------------------------------
inline SkeletonDef woodlandSporeBeetleDef() {
  SkeletonDef d{};
  d.species = "woodland-spore-beetle";
  d.mass = 0.28f;
  d.bodyLength = 0.32f;
  d.standHeight = 0.072f;
  std::array<V3, maxJoints> w{};
  using woodland_detail::addJointWorld;
  using woodland_detail::addThreeBoneLimb;

  // Carapace, head, and paired clubbed antennae (indices 0..7)
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.072f, 0.000f}, 0.055f);
  int abdomen = addJointWorld(d, w, "abdomen", root, Role::Pelvis, {0, 0.078f, 0.065f}, 0.062f);
  int pronotum = addJointWorld(d, w, "pronotum", root, Role::Spine, {0, 0.082f, -0.052f}, 0.058f);
  int head = addJointWorld(d, w, "head", pronotum, Role::Head, {0, 0.074f, -0.105f}, 0.038f);
  int la0 = addJointWorld(d, w, "L.ant.base", head, Role::Mantle, {-0.020f, 0.076f, -0.122f}, 0.015f);
  addJointWorld(d, w, "L.ant.tip", la0, Role::Mantle, {-0.036f, 0.079f, -0.148f}, 0.012f);
  int ra0 = addJointWorld(d, w, "R.ant.base", head, Role::Mantle, {0.020f, 0.076f, -0.122f}, 0.015f);
  addJointWorld(d, w, "R.ant.tip", ra0, Role::Mantle, {0.036f, 0.079f, -0.148f}, 0.012f);

  // 6 Hexapod Legs (indices 8..25, 3 joints each)
  const std::array<float, 3> legRad{0.018f, 0.014f, 0.012f};
  addThreeBoneLimb(d, w, pronotum, 0, 0,
                   {V3{-0.048f, 0.058f, -0.075f}, V3{-0.054f, 0.032f, -0.108f},
                    V3{-0.051f, 0.000f, -0.141f}},
                   legRad, "FL", 12.f);
  addThreeBoneLimb(d, w, pronotum, 1, 1,
                   {V3{0.048f, 0.058f, -0.075f}, V3{0.054f, 0.032f, -0.108f},
                    V3{0.051f, 0.000f, -0.141f}},
                   legRad, "FR", 12.f);
  addThreeBoneLimb(d, w, root, 2, 0,
                   {V3{-0.062f, 0.058f, -0.008f}, V3{-0.084f, 0.030f, 0.008f},
                    V3{-0.093f, 0.000f, 0.036f}},
                   legRad, "ML", 12.f);
  addThreeBoneLimb(d, w, root, 3, 1,
                   {V3{0.062f, 0.058f, -0.008f}, V3{0.084f, 0.030f, 0.008f},
                    V3{0.093f, 0.000f, 0.036f}},
                   legRad, "MR", 12.f);
  addThreeBoneLimb(d, w, abdomen, 4, 0,
                   {V3{-0.054f, 0.055f, 0.072f}, V3{-0.057f, 0.030f, 0.112f},
                    V3{-0.058f, 0.000f, 0.156f}},
                   legRad, "RL", 12.f);
  addThreeBoneLimb(d, w, abdomen, 5, 1,
                   {V3{0.054f, 0.055f, 0.072f}, V3{0.057f, 0.030f, 0.112f},
                    V3{0.058f, 0.000f, 0.156f}},
                   legRad, "RR", 12.f);
  return d;
}

inline const SkeletonDef &woodlandSkeletonDef(WoodlandRigKind kind) {
  static const std::array<SkeletonDef, size_t(WoodlandRigKind::Count)> defs{
      crestedWoodlandBrowserDef(), barkClimberOmnivoreDef(),
      crestedForagerBirdDef(), woodlandSporeBeetleDef()};
  return defs[size_t(kind)];
}

// ---------------------------------------------------------------------------
// Analytic Northern Woodland Fluted Trunk Surface matching buildFlutedAsh()
// in planet_woodland_foliage.hpp so BarkClimberOmnivore claws grip real bark.
// ---------------------------------------------------------------------------
struct FlutedTrunkSurface {
  uint32_t seed = 107u;
  bool leaning = false;
  bool withScar = true;
  float treeScale = 1.14f;

  struct Sample {
    V3 pos{};
    V3 normal{1, 0, 0};
    V3 upTangent{0, 1, 0};
    V3 aroundTangent{0, 0, 1};
    float radiusM = 0.8f;
  };

  V3 centerline(float yUnscaled) const {
    const float leanX = leaning ? 2.45f : 0.28f;
    const float leanZ = leaning ? -0.65f : 0.20f;
    const float trunkH = leaning ? 10.6f : 9.2f;
    const float t = std::clamp((yUnscaled + 0.85f) / (trunkH + 0.85f), 0.f, 1.f);
    const float sway = std::sin(t * 2.9f + float(seed)) * 0.20f * t;
    return {leanX * t * t + sway, yUnscaled, leanZ * t * t - sway * 0.5f};
  }

  float baseRadiusUnscaled(float yUnscaled) const {
    const float trunkH = leaning ? 10.6f : 9.2f;
    const float baseR = leaning ? 0.66f : 0.96f;
    const float t = std::clamp((yUnscaled + 0.85f) / (trunkH + 0.85f), 0.f, 1.f);
    const float flare = 1.f + 0.62f * std::pow(1.f - t, 4.4f);
    const float crownNeck = 1.f - 0.68f * woodland_detail::smoothstep(0.76f, 1.0f, t);
    return std::max(0.08f, baseR * (0.50f + 0.50f * (1.f - t)) * flare * crownNeck);
  }

  Sample evaluate(float yWorldM, float azimuthRad) const {
    const float sc = std::max(0.25f, treeScale);
    const float yU = yWorldM / sc;
    const float trunkH = leaning ? 10.6f : 9.2f;
    const float t = std::clamp((yU + 0.85f) / (trunkH + 0.85f), 0.f, 1.f);

    V3 c = centerline(yU);
    V3 c1 = centerline(yU + 0.08f);
    V3 c0 = centerline(yU - 0.08f);
    V3 tang = safeUnit(c1 - c0, {0, 1, 0});
    V3 ref = std::abs(tang.z) < 0.85f ? V3{0, 0, 1} : V3{1, 0, 0};
    V3 right = safeUnit(cross(tang, ref), {1, 0, 0});
    V3 over = safeUnit(cross(tang, right), {0, 0, 1});

    constexpr float fluteAmp = 0.30f;
    constexpr int fluteCount = 9;
    float a = azimuthRad;
    float flute = std::cos(a * float(fluteCount) + 1.35f * t) *
                  (0.28f + 0.72f * std::pow(1.f - t, 2.4f));
    float r = baseRadiusUnscaled(yU) * (1.f + fluteAmp * flute);

    if (withScar && t > 0.18f && t < 0.54f) {
      float vt = (t - 0.18f) / 0.36f;
      float arch = std::pow(std::sin(vt * cliff_flight::pi), 1.08f);
      float dAng = std::remainder(a, 2.f * cliff_flight::pi);
      float halfW = 0.30f * arch;
      if (std::abs(dAng) < halfW) {
        float depth = std::cos((dAng / std::max(0.01f, halfW)) * cliff_flight::pi * 0.5f);
        r *= (1.f - 0.44f * depth * arch);
      } else if (std::abs(dAng) < halfW + 0.17f) {
        float lipT = 1.f - (std::abs(dAng) - halfW) / 0.17f;
        r *= 1.f + 0.12f * lipT * arch;
      }
    }

    V3 dir = safeUnit(right * std::cos(a) + over * std::sin(a), {1, 0, 0});
    V3 around = safeUnit(over * std::cos(a) - right * std::sin(a), {0, 0, 1});
    float df = -fluteAmp * float(fluteCount) *
               (0.28f + 0.72f * std::pow(1.f - t, 2.4f)) *
               std::sin(a * float(fluteCount) + 1.35f * t);
    // Smooth macro bark normal (damped flute derivative so climber paws stay
    // firmly seated across adjacent bark ridges without tipping violently).
    V3 n = safeUnit(dir - around * (df * 0.35f), dir);
    V3 upT = safeUnit(tang - n * dot(tang, n), {0, 1, 0});
    V3 sideT = safeUnit(cross(n, upT), around);
    return {(c + dir * r) * sc, n, upT, sideT, r * sc};
  }
};

// ---------------------------------------------------------------------------
// Stage 2 Drive 1: Crested Woodland Browser
// 4-leg FABRIK forest-floor stride/trot/browse on sloping woodland floor &
// autumn litter, articulated neck/crested head scan, seasonal winter slow-forage.
// ---------------------------------------------------------------------------
class WoodlandBrowserDrive : public Drive {
public:
  struct GroundSample {
    float height = 0.f;
    V3 normal{0, 1, 0};
  };
  using GroundQuery = std::function<GroundSample(float, float)>;

private:
  float phaseOffset_ = 0.f;
  float gaitCycle_ = 0.f;
  float browseBlend_ = 0.f;
  float alertBlend_ = 0.f;
  float snowDepth_ = 0.f;
  float lookYaw_ = 0.f;
  float lookPitch_ = 0.f;
  std::array<V3, 4> swingStart_{};
  std::array<V3, 4> swingGoal_{};
  std::array<V3, 4> swingGoalNormal_{{V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}}};
  bool ready_ = false;

  static float gaitOffset(int limb) {
    // 4-beat woodland cervid walk/stride transitioning smoothly into diagonal trot.
    constexpr std::array<float, 4> p{0.00f, 0.50f, 0.72f, 0.22f};
    return p[size_t(limb)];
  }

public:
  explicit WoodlandBrowserDrive(float phaseOffset = 0.f)
      : phaseOffset_(phaseOffset) {}

  void setTargets(float browse, float alert, float snow, float lookYaw,
                  float lookPitch) {
    browseBlend_ = std::clamp(browse, 0.f, 1.f);
    alertBlend_ = std::clamp(alert, 0.f, 1.f);
    snowDepth_ = std::clamp(snow, 0.f, 1.f);
    lookYaw_ = std::clamp(lookYaw, -0.90f, 0.90f);
    lookPitch_ = std::clamp(lookPitch, -0.50f, 0.50f);
  }

  float snowDepth() const { return snowDepth_; }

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
    const auto bind = woodland_detail::bindPositions(def);
    for (int i = 0; i < 4; ++i) {
      V3 footRest = bind[size_t(def.limbs[size_t(i)].joints[3])];
      V3 worldEst = f.body.position + f.body.frame.toWorldDir(footRest);
      GroundSample fg = query(worldEst.x, worldEst.z);
      V3 grounded{worldEst.x, fg.height, worldEst.z};
      auto &ft = f.feet[size_t(i)];
      ft.contact = ft.target = grounded;
      ft.contactNormal = ft.targetNormal = safeUnit(fg.normal);
      ft.state = FootPhase::Planted;
      ft.phase = gaitOffset(i);
      ft.swingT = 0.f;
      ft.load = 0.25f;
      ft.surface = SurfaceKind::Ground;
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

    // Seasonal winter pacing reduces peak speed & cadence while raising hoof lift.
    float winterSlow = 1.f - 0.42f * woodland_detail::smoothstep(0.25f, 0.75f, snowDepth_);
    float maxSpeed = 2.45f * winterSlow;
    V3 desiredV{intent.desiredVelocity.x, 0.f, intent.desiredVelocity.z};
    float desiredMag = length(desiredV);
    if (desiredMag > maxSpeed)
      desiredV = desiredV * (maxSpeed / desiredMag);
    if (browseBlend_ > 0.55f && alertBlend_ < 0.45f)
      desiredV = desiredV * (0.14f + 0.22f * snowDepth_);

    float alpha = 1.f - std::exp(-6.0f * dt);
    f.body.velocity.x += (desiredV.x - f.body.velocity.x) * alpha;
    f.body.velocity.z += (desiredV.z - f.body.velocity.z) * alpha;
    f.body.velocity.y = 0.f;

    V3 nextPos{f.body.position.x + f.body.velocity.x * dt, f.body.position.y,
               f.body.position.z + f.body.velocity.z * dt};
    float speed = std::hypot(f.body.velocity.x, f.body.velocity.z);

    V3 wantFacing = speed > 0.08f
                        ? V3{f.body.velocity.x / speed, 0.f, f.body.velocity.z / speed}
                        : safeUnit({intent.desiredFacing.x, 0.f, intent.desiredFacing.z},
                                   f.body.facing);
    V3 curFlat = safeUnit({f.body.facing.x, 0.f, f.body.facing.z}, {0, 0, -1});
    float crossY = curFlat.z * wantFacing.x - curFlat.x * wantFacing.z;
    float dotF = std::clamp(curFlat.x * wantFacing.x + curFlat.z * wantFacing.z, -1.f, 1.f);
    float stepTurn = std::clamp(std::atan2(crossY, dotF), -2.4f * dt, 2.4f * dt);
    float ct = std::cos(stepTurn), st = std::sin(stepTurn);
    V3 newFlat = safeUnit({curFlat.x * ct + curFlat.z * st, 0.f,
                           -curFlat.x * st + curFlat.z * ct},
                          {0, 0, -1});

    const auto bind = woodland_detail::bindPositions(def);
    BodyFrame flatFrame{};
    flatFrame.up = {0, 1, 0};
    flatFrame.forward = newFlat;
    flatFrame.orthonormalize();

    float sumH = 0.f;
    V3 sumN{0, 0, 0};
    for (int i = 0; i < 4; ++i) {
      V3 rest = bind[size_t(def.limbs[size_t(i)].joints[3])];
      V3 wPos = nextPos + flatFrame.toWorldDir({rest.x, 0.f, rest.z});
      GroundSample g = query(wPos.x, wPos.z);
      sumH += g.height;
      sumN = sumN + g.normal;
    }
    float meanFootH = 0.25f * sumH;
    V3 terrainN = safeUnit(sumN * 0.25f, {0, 1, 0});
    V3 targetUp = safeUnit(V3{0, 1, 0} * 0.38f + terrainN * 0.62f);
    float upAlpha = 1.f - std::exp(-9.5f * dt);
    f.body.surfaceUp = safeUnit(f.body.surfaceUp * (1.f - upAlpha) + targetUp * upAlpha);
    f.body.gravityUp = {0, 1, 0};

    float movingBlend = woodland_detail::smoothstep(0.04f, 0.22f, speed);
    float strideFreq = 1.48f * winterSlow;
    gaitCycle_ += dt * strideFreq *
                  (0.55f + 0.85f * std::min(1.6f, speed / std::max(0.25f, maxSpeed * 0.52f))) *
                  movingBlend;
    if (gaitCycle_ >= 1000.f)
      gaitCycle_ -= 1000.f;

    float bob = movingBlend * def.standHeight * 0.024f *
                std::sin(gaitCycle_ * 4.f * cliff_flight::pi);
    // Gentle anatomical knee-flex crouch while striding so straight cervid legs
    // have smooth FABRIK reach margin on sloping woodland terrain.
    float strideFlex = movingBlend * 0.024f;
    float crouchDrop = intent.crouch * def.standHeight * 0.12f + strideFlex;
    f.body.position = {nextPos.x, meanFootH + bob - crouchDrop, nextPos.z};
    f.body.facing = safeUnit(
        newFlat - f.body.surfaceUp * dot(newFlat, f.body.surfaceUp), {0, 0, -1});
    f.body.frame.up = f.body.surfaceUp;
    f.body.frame.forward = f.body.facing;
    f.body.frame.orthonormalize();

    if (alertBlend_ > 0.65f && speed < 0.35f)
      f.behaviour = uint16_t(WoodlandBehaviour::AlertScan);
    else if (snowDepth_ > 0.35f && speed > 0.06f && speed <= 0.85f)
      f.behaviour = uint16_t(WoodlandBehaviour::WinterSlowForage);
    else if (speed > 1.25f)
      f.behaviour = uint16_t(WoodlandBehaviour::ForestTrot);
    else if (speed > 0.08f)
      f.behaviour = uint16_t(WoodlandBehaviour::ForestStride);
    else
      f.behaviour = uint16_t(WoodlandBehaviour::ForestBrowse);

    const float t = f.behaviourClock + phaseOffset_;
    const float breath = std::sin(t * 1.95f);
    Rotations local{};
    using woodland_detail::quatEuler;

    float swayYaw = movingBlend * 0.052f * std::sin(gaitCycle_ * 2.f * cliff_flight::pi);
    float browse = browseBlend_ * (1.f - 0.80f * movingBlend) * (1.f - 0.85f * alertBlend_);
    float winterForageDip = snowDepth_ * 0.28f * (0.5f + 0.5f * std::sin(t * 0.72f)) * (1.f - alertBlend_);
    float neckPitch = -0.54f * browse - winterForageDip + 0.18f * alertBlend_ + 0.035f * std::sin(t * 1.05f);
    float headPitch = -0.30f * browse - 0.16f * winterForageDip + 0.10f * alertBlend_ +
                      lookPitch_ * 0.45f + 0.055f * std::sin(t * 2.6f) * (browse + 0.35f * snowDepth_);
    float headYaw = lookYaw_ * (0.45f + 0.55f * alertBlend_) +
                    0.18f * std::sin(t * 0.62f) * (1.f - 0.45f * browse);
    local[1] = quatEuler(0.018f * breath, -swayYaw * 0.55f, 0.f);
    local[2] = quatEuler(-0.02f * browse, swayYaw, 0.02f * swayYaw);
    local[3] = quatEuler(-0.045f * browse + 0.015f * breath, swayYaw * 0.65f, 0.f);
    local[4] = quatEuler(neckPitch, headYaw * 0.46f, 0.f);
    local[5] = quatEuler(headPitch, headYaw * 0.54f, -headYaw * 0.10f);
    float tailFlick = 0.18f * std::sin(t * 3.1f) *
                      woodland_detail::smoothstep(0.62f, 0.94f, std::sin(t * 0.52f));
    local[6] = quatEuler(0.08f + 0.08f * alertBlend_ + 0.05f * movingBlend, tailFlick, 0.f);
    local[7] = quatEuler(0.10f, tailFlick * 1.45f, 0.f);

    forwardKinematics(def, f, local);

    const float duty = 0.68f + 0.05f * snowDepth_;
    const float stepLift = 0.135f * (1.f + 0.30f * snowDepth_);
    const float strideHorizon = 0.20f * winterSlow;

    // Slope-reach compliance so downhill hooves always stay within FABRIK reach.
    {
      float extraDrop = 0.f;
      for (int i = 0; i < 4; ++i) {
        float ph = std::fmod(gaitCycle_ + gaitOffset(i), 1.f);
        if (ph < 0.f) ph += 1.f;
        if (movingBlend > 0.14f && ph >= duty)
          continue;
        const auto &ft = f.feet[size_t(i)];
        const auto &limb = def.limbs[size_t(i)];
        V3 hipPos = f.joint[size_t(limb.joints[0])];
        V3 target = (ft.state == FootPhase::Planted) ? ft.contact : swingGoal_[size_t(i)];
        target.y = query(target.x, target.z).height;
        float d = length(target - hipPos);
        float maxComfort = limb.reach * 0.985f;
        if (d > maxComfort)
          extraDrop = std::max(extraDrop, d - maxComfort + 0.008f);
      }
      if (extraDrop > 0.f) {
        f.body.position.y -= std::min(extraDrop, def.standHeight * 0.25f);
        forwardKinematics(def, f, local);
      }
    }

    for (int i = 0; i < 4; ++i) {
      auto &ft = f.feet[size_t(i)];
      const auto &limb = def.limbs[size_t(i)];
      V3 restFoot = bind[size_t(limb.joints[3])];
      V3 lead = f.body.velocity * (strideHorizon * movingBlend);
      V3 nominalWorld = f.body.position + flatFrame.toWorldDir({restFoot.x, 0.f, restFoot.z}) + lead;
      GroundSample gNom = query(nominalWorld.x, nominalWorld.z);
      V3 idealFoot{nominalWorld.x, gNom.height, nominalWorld.z};

      float ph = std::fmod(gaitCycle_ + gaitOffset(i), 1.f);
      if (ph < 0.f)
        ph += 1.f;
      ft.phase = ph;

      bool shouldSwing = (movingBlend > 0.14f) && (ph >= duty);
      float drift = length({ft.contact.x - idealFoot.x, 0.f, ft.contact.z - idealFoot.z});
      if (!shouldSwing && movingBlend <= 0.14f && drift > limb.reach * 0.15f) {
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
        GroundSample gMid = query(interp.x, interp.z);
        footPos = {interp.x, std::max(interp.y, gMid.height) + arc, interp.z};
        ft.target = swingGoal_[size_t(i)];
        ft.targetNormal = swingGoalNormal_[size_t(i)];
        ft.swingT = swingU;
        ft.load = 0.f;
      } else {
        if (ft.state != FootPhase::Planted) {
          GroundSample gLand = query(swingGoal_[size_t(i)].x, swingGoal_[size_t(i)].z);
          ft.contact = {swingGoal_[size_t(i)].x, gLand.height, swingGoal_[size_t(i)].z};
          ft.contactNormal = safeUnit(gLand.normal);
          ft.state = FootPhase::Planted;
          ft.swingT = 0.f;
          ++ft.contactSeq;
        } else {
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
      woodland_detail::solveLimbChain(def, bind, f, i, footPos, ft.contactNormal,
                                      poleLocal, f.body.frame, 2.35f);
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
      return {h, safeUnit({-hx, 2.f * eps, -hz})};
    };
    stepQuery(def, f, intent, query);
  }
};

// ---------------------------------------------------------------------------
// Stage 2 Drive 2: Bark-Climber Omnivore
// Dual-mode deterministic 120 Hz locomotion:
//   1) Vertical & diagonal 4-limb bark-grip climbing cycle on Northern Woodland
//      fluted trunks (strict < 1.5 cm claw-to-bark contact, 3-of-4 paws always
//      gripped, spine lateral undulation, articulated bushy tail counterbalance).
//   2) Bounding forest-floor & mossy nurse-log forage gait.
// ---------------------------------------------------------------------------
class WoodlandClimberDrive : public Drive {
public:
  struct SurfaceSample {
    float height = 0.f;
    V3 normal{0, 1, 0};
  };
  using SurfaceQuery = std::function<SurfaceSample(float, float)>;

private:
  float phaseOffset_ = 0.f;
  float gaitCycle_ = 0.f;
  bool climbing_ = false;
  float diagonalAngle_ = 0.f; // 0 = vertical climb, nonzero = diagonal trunk spiral
  float alertBlend_ = 0.f;
  float snowDepth_ = 0.f;
  float lookYaw_ = 0.f;
  float lookPitch_ = 0.f;
  std::array<V3, 4> swingStart_{};
  std::array<V3, 4> swingGoal_{};
  std::array<V3, 4> swingGoalNormal_{{V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}}};
  bool ready_ = false;

  float gaitOffset(int limb) const {
    if (climbing_) {
      // Diagonal-sequence arboreal climbing cycle: 3 paws gripped while 1 reaches!
      constexpr std::array<float, 4> p{0.00f, 0.50f, 0.75f, 0.25f};
      return p[size_t(limb)];
    }
    // Forest-floor agile bounding gait (paired fore/hind gallop offset).
    constexpr std::array<float, 4> p{0.00f, 0.14f, 0.52f, 0.66f};
    return p[size_t(limb)];
  }

public:
  explicit WoodlandClimberDrive(float phaseOffset = 0.f, bool climbing = false)
      : phaseOffset_(phaseOffset), climbing_(climbing) {}

  void setMode(bool climbing, float diagonalAngle, float alert, float snow,
               float lookYaw, float lookPitch) {
    climbing_ = climbing;
    diagonalAngle_ = std::clamp(diagonalAngle, -0.78f, 0.78f);
    alertBlend_ = std::clamp(alert, 0.f, 1.f);
    snowDepth_ = std::clamp(snow, 0.f, 1.f);
    lookYaw_ = std::clamp(lookYaw, -0.85f, 0.85f);
    lookPitch_ = std::clamp(lookPitch, -0.55f, 0.55f);
  }

  bool isClimbing() const { return climbing_; }

  void initialize(const SkeletonDef &def, CreatureFrame &f,
                  const SurfaceQuery &query, V3 startPos = {0, 0, 0},
                  V3 facing = {0, 0, -1}) {
    f = CreatureFrame{};
    f.tick = 0;
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    SurfaceSample gs = query(startPos.x, startPos.z);
    f.body.position = {startPos.x, gs.height, startPos.z};
    f.body.velocity = {0, 0, 0};
    f.body.gravityUp = climbing_ ? safeUnit({0, 0, -1}) : V3{0, 1, 0};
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
    const auto bind = woodland_detail::bindPositions(def);
    for (int i = 0; i < 4; ++i) {
      V3 footRest = bind[size_t(def.limbs[size_t(i)].joints[3])];
      // Splay climbing paws slightly wider around curved bark flutes.
      float splay = climbing_ ? 1.28f : 1.0f;
      V3 worldEst = f.body.position + f.body.frame.toWorldDir({footRest.x * splay, 0.f, footRest.z});
      SurfaceSample fg = query(worldEst.x, worldEst.z);
      V3 grounded{worldEst.x, fg.height, worldEst.z};
      auto &ft = f.feet[size_t(i)];
      ft.contact = ft.target = grounded;
      ft.contactNormal = ft.targetNormal = safeUnit(fg.normal);
      ft.state = FootPhase::Planted;
      ft.phase = gaitOffset(i);
      ft.swingT = 0.f;
      ft.load = 0.25f;
      ft.surface = climbing_ ? SurfaceKind::Bark : SurfaceKind::Ground;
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
                 const SurfaceQuery &query) {
    if (!ready_)
      initialize(def, f, query);
    const float dt = cliff_flight::dt;
    ++f.tick;
    f.behaviourClock += dt;

    float winterScale = 1.f - 0.25f * woodland_detail::smoothstep(0.3f, 0.8f, snowDepth_);
    float maxSpeed = (climbing_ ? 1.45f : 2.10f) * winterScale;
    V3 desiredV{intent.desiredVelocity.x, 0.f, intent.desiredVelocity.z};
    float desiredMag = length(desiredV);
    if (desiredMag > maxSpeed)
      desiredV = desiredV * (maxSpeed / desiredMag);

    float alpha = 1.f - std::exp(-8.0f * dt);
    f.body.velocity.x += (desiredV.x - f.body.velocity.x) * alpha;
    f.body.velocity.z += (desiredV.z - f.body.velocity.z) * alpha;
    f.body.velocity.y = 0.f;

    V3 nextPos{f.body.position.x + f.body.velocity.x * dt, f.body.position.y,
               f.body.position.z + f.body.velocity.z * dt};
    float speed = std::hypot(f.body.velocity.x, f.body.velocity.z);

    V3 wantFacing = speed > 0.08f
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

    const auto bind = woodland_detail::bindPositions(def);
    BodyFrame flatFrame{};
    flatFrame.up = {0, 1, 0};
    flatFrame.forward = newFlat;
    flatFrame.orthonormalize();

    float splay = climbing_ ? 1.28f : 1.0f;
    float sumH = 0.f;
    V3 sumN{0, 0, 0};
    for (int i = 0; i < 4; ++i) {
      V3 rest = bind[size_t(def.limbs[size_t(i)].joints[3])];
      V3 wPos = nextPos + flatFrame.toWorldDir({rest.x * splay, 0.f, rest.z});
      SurfaceSample g = query(wPos.x, wPos.z);
      sumH += g.height;
      sumN = sumN + g.normal;
    }
    float meanSurfH = 0.25f * sumH;
    V3 surfN = safeUnit(sumN * 0.25f, {0, 1, 0});
    float follow = climbing_ ? 0.92f : 0.78f;
    V3 targetUp = safeUnit(V3{0, 1, 0} * (1.f - follow) + surfN * follow);
    float upAlpha = 1.f - std::exp(-12.f * dt);
    f.body.surfaceUp = safeUnit(f.body.surfaceUp * (1.f - upAlpha) + targetUp * upAlpha);
    f.body.gravityUp = climbing_ ? safeUnit({-std::sin(diagonalAngle_), 0.f, -std::cos(diagonalAngle_)})
                                 : V3{0, 1, 0};

    float movingBlend = woodland_detail::smoothstep(0.04f, 0.18f, speed);
    float strideFreq = (climbing_ ? 2.45f : 3.25f) * winterScale;
    gaitCycle_ += dt * strideFreq *
                  (0.55f + 0.85f * std::min(1.6f, speed / std::max(0.20f, maxSpeed * 0.50f))) *
                  movingBlend;
    if (gaitCycle_ >= 1000.f)
      gaitCycle_ -= 1000.f;

    // Hug the fluted bark closer when climbing vertically; lively vertical bound on floor!
    float hugDrop = climbing_ ? 0.082f : 0.f;
    float boundBob = climbing_
                         ? movingBlend * 0.010f * std::sin(gaitCycle_ * 4.f * cliff_flight::pi)
                         : movingBlend * 0.036f * std::max(0.f, std::sin(gaitCycle_ * 2.f * cliff_flight::pi));
    float crouchDrop = intent.crouch * def.standHeight * 0.18f;
    f.body.position = {nextPos.x, meanSurfH + boundBob - hugDrop - crouchDrop, nextPos.z};
    f.body.facing = safeUnit(
        newFlat - f.body.surfaceUp * dot(newFlat, f.body.surfaceUp), {0, 0, -1});
    f.body.frame.up = f.body.surfaceUp;
    f.body.frame.forward = f.body.facing;
    f.body.frame.orthonormalize();

    if (climbing_) {
      f.behaviour = uint16_t(std::abs(diagonalAngle_) > 0.12f
                                 ? WoodlandBehaviour::TrunkClimbDiagonal
                                 : WoodlandBehaviour::TrunkClimbVertical);
    } else if (alertBlend_ > 0.65f && speed < 0.2f) {
      f.behaviour = uint16_t(WoodlandBehaviour::AlertScan);
    } else {
      f.behaviour = uint16_t(WoodlandBehaviour::FloorBound);
    }

    // Spine, head, and expressive 3-bone bushy tail counterbalance articulation.
    const float t = f.behaviourClock + phaseOffset_;
    const float breath = std::sin(t * 2.5f);
    const float cycleRad = gaitCycle_ * 2.f * cliff_flight::pi;
    Rotations local{};
    using woodland_detail::quatEuler;

    if (climbing_) {
      // Lateral serpentine reach along bark flutes + sleek upward head alignment.
      // Bind-pose neck already tilts ~40 deg upward, so subtle forward pitch keeps
      // the snout & pointed ears aligned cleanly up the fluted trunk!
      float climbYaw = movingBlend * 0.13f * std::sin(cycleRad);
      float climbPitch = movingBlend * 0.045f * std::cos(cycleRad * 2.f);
      float headScanYaw = 0.22f * std::sin(t * 1.15f) + lookYaw_ * 0.42f;
      float headPitch = -0.22f + 0.08f * alertBlend_ + lookPitch_ * 0.18f;
      local[1] = quatEuler(-0.04f, -climbYaw * 0.7f, 0.f);
      local[2] = quatEuler(climbPitch, climbYaw, -climbYaw * 0.15f);
      local[3] = quatEuler(0.02f - climbPitch * 0.5f, climbYaw * 0.70f, 0.f);
      local[4] = quatEuler(headPitch * 0.55f, headScanYaw * 0.45f, 0.f);
      local[5] = quatEuler(headPitch * 0.45f + 0.025f * breath, headScanYaw * 0.55f,
                           -headScanYaw * 0.10f);
      // 3-bone bushy tail sweeps smoothly opposite spine flexion as counterbalance!
      float tailSway = -climbYaw * 1.65f + 0.18f * std::sin(t * 1.6f) - diagonalAngle_ * 0.45f;
      float tailArch = 0.10f - 0.08f * snowDepth_;
      local[6] = quatEuler(tailArch, tailSway * 0.55f, 0.f);
      local[7] = quatEuler(tailArch * 0.75f + 0.06f * std::sin(cycleRad - 0.5f),
                           tailSway * 0.75f, 0.f);
      local[8] = quatEuler(0.06f + 0.08f * std::sin(cycleRad - 1.1f),
                           tailSway * 0.95f, 0.f);
    } else {
      // Forest-floor bounding flex/extend spine + floating counterbalance tail!
      float boundWave = std::sin(cycleRad);
      float boundArch = movingBlend * 0.16f * boundWave;
      float scanYaw = (1.f - 0.6f * movingBlend) *
                      (0.30f * std::sin(t * 1.25f) + lookYaw_ * 0.55f);
      local[1] = quatEuler(-boundArch * 0.65f, 0.04f * boundWave * movingBlend, 0.f);
      local[2] = quatEuler(boundArch, -0.05f * boundWave * movingBlend, 0.f);
      local[3] = quatEuler(-boundArch * 0.45f + 0.06f * alertBlend_, scanYaw * 0.25f, 0.f);
      local[4] = quatEuler(0.14f * alertBlend_ - boundArch * 0.35f, scanYaw * 0.45f, 0.f);
      local[5] = quatEuler(0.08f * alertBlend_ + lookPitch_ * 0.35f + 0.03f * breath,
                           scanYaw * 0.50f, -scanYaw * 0.10f);
      // Bushy tail counter-pitches opposite the bounding spine & floats horizontally!
      float tailLift = 0.34f + 0.12f * movingBlend - boundArch * 1.1f;
      float tailWhip = 0.22f * std::sin(t * 2.1f) + 0.14f * std::cos(cycleRad) * movingBlend;
      local[6] = quatEuler(tailLift * 0.55f, tailWhip * 0.45f, 0.f);
      local[7] = quatEuler(tailLift * 0.40f - 0.14f * boundWave * movingBlend,
                           tailWhip * 0.65f, 0.f);
      local[8] = quatEuler(0.10f - 0.18f * std::sin(cycleRad - 0.7f) * movingBlend,
                           tailWhip * 0.85f, 0.f);
    }

    forwardKinematics(def, f, local);

    const float duty = climbing_ ? 0.76f : 0.60f;
    const float stepLift = climbing_ ? 0.048f : 0.068f;
    const float strideHorizon = climbing_ ? 0.11f : 0.095f;

    // Reach compliance so paws stay strictly seated on curved fluted bark or steep logs.
    {
      float extraDrop = 0.f;
      for (int i = 0; i < 4; ++i) {
        float ph = std::fmod(gaitCycle_ + gaitOffset(i), 1.f);
        if (ph < 0.f) ph += 1.f;
        if (movingBlend > 0.14f && ph >= duty)
          continue;
        const auto &ft = f.feet[size_t(i)];
        const auto &limb = def.limbs[size_t(i)];
        V3 hipPos = f.joint[size_t(limb.joints[0])];
        V3 target = (ft.state == FootPhase::Planted) ? ft.contact : swingGoal_[size_t(i)];
        target.y = query(target.x, target.z).height;
        float d = length(target - hipPos);
        float maxComfort = limb.reach * 0.975f;
        if (d > maxComfort)
          extraDrop = std::max(extraDrop, d - maxComfort + 0.006f);
      }
      if (extraDrop > 0.f) {
        f.body.position.y -= std::min(extraDrop, def.standHeight * 0.28f);
        forwardKinematics(def, f, local);
      }
    }

    for (int i = 0; i < 4; ++i) {
      auto &ft = f.feet[size_t(i)];
      const auto &limb = def.limbs[size_t(i)];
      V3 restFoot = bind[size_t(limb.joints[3])];
      V3 lead = f.body.velocity * (strideHorizon * movingBlend);
      V3 nominalWorld = f.body.position +
                        flatFrame.toWorldDir({restFoot.x * splay, 0.f, restFoot.z}) + lead;
      SurfaceSample gNom = query(nominalWorld.x, nominalWorld.z);
      V3 idealFoot{nominalWorld.x, gNom.height, nominalWorld.z};

      float ph = std::fmod(gaitCycle_ + gaitOffset(i), 1.f);
      if (ph < 0.f)
        ph += 1.f;
      ft.phase = ph;

      bool shouldSwing = (movingBlend > 0.14f) && (ph >= duty);
      float drift = length({ft.contact.x - idealFoot.x, 0.f, ft.contact.z - idealFoot.z});
      if (!shouldSwing && movingBlend <= 0.14f && drift > limb.reach * 0.15f) {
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
        SurfaceSample gMid = query(interp.x, interp.z);
        footPos = {interp.x, std::max(interp.y, gMid.height) + arc, interp.z};
        ft.target = swingGoal_[size_t(i)];
        ft.targetNormal = swingGoalNormal_[size_t(i)];
        ft.swingT = swingU;
        ft.load = 0.f;
      } else {
        if (ft.state != FootPhase::Planted) {
          SurfaceSample gLand = query(swingGoal_[size_t(i)].x, swingGoal_[size_t(i)].z);
          ft.contact = {swingGoal_[size_t(i)].x, gLand.height, swingGoal_[size_t(i)].z};
          ft.contactNormal = safeUnit(gLand.normal);
          ft.state = FootPhase::Planted;
          ft.swingT = 0.f;
          ++ft.contactSeq;
        } else {
          SurfaceSample gPin = query(ft.contact.x, ft.contact.z);
          ft.contact.y = gPin.height;
          ft.contactNormal = safeUnit(gPin.normal);
        }
        ft.target = ft.contact;
        ft.targetNormal = ft.contactNormal;
        ft.load = 0.25f;
        footPos = ft.contact;
      }
      ft.surface = climbing_ ? SurfaceKind::Bark : SurfaceKind::Ground;

      float s = (limb.side == 0) ? -1.f : 1.f;
      // Splay elbows/knees gently outward when hugging curved fluted bark!
      V3 poleLocal = climbing_
                         ? (i < 2 ? V3{s * 0.65f, 0.35f, 0.65f} : V3{s * 0.65f, 0.30f, 0.68f})
                         : (i < 2 ? V3{s * 0.16f, 0.24f, 0.94f} : V3{s * 0.18f, 0.20f, 0.95f});
      woodland_detail::solveLimbChain(def, bind, f, i, footPos, ft.contactNormal,
                                      poleLocal, f.body.frame, 2.45f);
    }
  }

  void step(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &world) override {
    auto query = [&](float x, float z) -> SurfaceSample {
      float h = world.heightSource ? world.heightSource(x, z) : 0.f;
      constexpr float eps = 0.06f;
      float hx = world.heightSource
                     ? world.heightSource(x + eps, z) - world.heightSource(x - eps, z)
                     : 0.f;
      float hz = world.heightSource
                     ? world.heightSource(x, z + eps) - world.heightSource(x, z - eps)
                     : 0.f;
      return {h, safeUnit({-hx, 2.f * eps, -hz})};
    };
    stepQuery(def, f, intent, query);
  }
};

// ---------------------------------------------------------------------------
// Stage 2 Drive 3: Crested Forager Bird
// Dual-mode deterministic 120 Hz locomotion:
//   1) Ground / nurse-log hop-and-peck foraging gait with FABRIK 2-leg grounding
//      (< 1.5 cm), lively tail bob, crisp head pecks, and expressive crest raise.
//   2) Crisp unfolded-wing takeoff & glide through birch & pine shafts with
//      real 4-bone articulated cambered wing chains, burst-flap + glide cycles,
//      fanned tail rudder, and tucked avian feet.
// ---------------------------------------------------------------------------
class WoodlandForagerBirdDrive : public Drive {
public:
  struct GroundSample {
    float height = 0.f;
    V3 normal{0, 1, 0};
  };
  using GroundQuery = std::function<GroundSample(float, float)>;

private:
  float phaseOffset_ = 0.f;
  float wingSpread_ = 0.f;      // 0 = folded perched/foraging, 1 = full unfolded flight
  float maxWingSpanScale_ = 1.88f;
  float alertBlend_ = 0.f;
  float peckIntensity_ = 0.7f;
  float lookYaw_ = 0.f;
  float lookPitch_ = 0.f;
  float bankAngle_ = 0.f;
  float hopCycle_ = 0.f;
  bool airborneMode_ = false;
  bool ready_ = false;

  static Quat wingFrameQuat(V3 bindSeg, V3 targetSpan, V3 bankedUp, float sideSign,
                            float camberAngle) {
    V3 bSpan = safeUnit(bindSeg, {0, -1, 0});
    V3 bDorsalRaw{sideSign, 0.25f, 0.f};
    V3 bDorsal = safeUnit(bDorsalRaw - bSpan * dot(bDorsalRaw, bSpan), {0, 1, 0});
    V3 bChord = safeUnit(cross(bDorsal, bSpan), {0, 0, 1});

    V3 tSpan = safeUnit(targetSpan, {sideSign, 0, 0});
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
  }

  static Quat slerpQuat(Quat a, Quat b, float u) {
    float d = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    if (d < 0.f) {
      b = {-b.x, -b.y, -b.z, -b.w};
      d = -d;
    }
    if (d > 0.9995f) {
      return detail::normalizedQuat({a.x + (b.x - a.x) * u, a.y + (b.y - a.y) * u,
                                     a.z + (b.z - a.z) * u, a.w + (b.w - a.w) * u});
    }
    float theta = std::acos(std::clamp(d, -1.f, 1.f));
    float s = std::sin(theta);
    float w0 = std::sin((1.f - u) * theta) / s;
    float w1 = std::sin(u * theta) / s;
    return detail::normalizedQuat({a.x * w0 + b.x * w1, a.y * w0 + b.y * w1,
                                   a.z * w0 + b.z * w1, a.w * w0 + b.w * w1});
  }

public:
  explicit WoodlandForagerBirdDrive(float phaseOffset = 0.f, bool airborne = false)
      : phaseOffset_(phaseOffset), wingSpread_(airborne ? 1.f : 0.f),
        airborneMode_(airborne) {}

  void setTargets(bool airborne, float alert, float peckIntensity,
                  float bankAngle, float lookYaw, float lookPitch) {
    airborneMode_ = airborne;
    alertBlend_ = std::clamp(alert, 0.f, 1.f);
    peckIntensity_ = std::clamp(peckIntensity, 0.f, 1.f);
    bankAngle_ = std::clamp(bankAngle, -0.58f, 0.58f);
    lookYaw_ = std::clamp(lookYaw, -0.95f, 0.95f);
    lookPitch_ = std::clamp(lookPitch, -0.55f, 0.55f);
  }

  float wingSpread() const { return wingSpread_; }
  float currentWingSpanScale() const {
    return 1.f + (maxWingSpanScale_ - 1.f) * wingSpread_;
  }

  void initialize(const SkeletonDef &def, CreatureFrame &f,
                  const GroundQuery &query, V3 startPos = {0, 0, 0},
                  V3 facing = {0, 0, -1}) {
    f = CreatureFrame{};
    f.tick = 0;
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    GroundSample gs = query(startPos.x, startPos.z);
    f.body.position = {startPos.x, airborneMode_ ? startPos.y : gs.height, startPos.z};
    f.body.velocity = {0, 0, 0};
    f.body.gravityUp = {0, 1, 0};
    f.body.surfaceUp = airborneMode_ ? V3{0, 1, 0} : safeUnit(gs.normal);
    V3 fwd = safeUnit(facing - f.body.surfaceUp * dot(facing, f.body.surfaceUp),
                      {0, 0, -1});
    f.body.facing = fwd;
    f.body.frame.up = f.body.surfaceUp;
    f.body.frame.forward = fwd;
    f.body.frame.orthonormalize();
    wingSpread_ = airborneMode_ ? 1.f : 0.f;
    hopCycle_ = std::fmod(std::abs(phaseOffset_) * 0.6180339f, 1.f);

    Rotations local{};
    forwardKinematics(def, f, local);
    const auto bind = woodland_detail::bindPositions(def);
    for (int i = 0; i < 2; ++i) {
      V3 footRest = bind[size_t(def.limbs[size_t(i)].joints[2])];
      V3 worldEst = f.body.position + f.body.frame.toWorldDir(footRest);
      GroundSample fg = query(worldEst.x, worldEst.z);
      auto &ft = f.feet[size_t(i)];
      ft.contact = ft.target = {worldEst.x, fg.height, worldEst.z};
      ft.contactNormal = ft.targetNormal = safeUnit(fg.normal);
      ft.state = airborneMode_ ? FootPhase::Lifting : FootPhase::Planted;
      ft.load = airborneMode_ ? 0.f : 0.5f;
      ft.surface = SurfaceKind::Ground;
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
    }
  }

  void stepQuery(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
                 const GroundQuery &query) {
    if (!ready_)
      initialize(def, f, query);
    const float dt = cliff_flight::dt;
    ++f.tick;
    f.behaviourClock += dt;

    const float t = f.behaviourClock + phaseOffset_;
    const auto bind = woodland_detail::bindPositions(def);
    using woodland_detail::quatEuler;

    // Smoothly unfold wings on takeoff / airborne flight, refold when foraging on ground.
    bool wantFlight = airborneMode_ || intent.leap;
    float spreadTarget = wantFlight ? 1.f : 0.f;
    float spreadRate = wantFlight ? 8.5f : 5.5f;
    wingSpread_ += (spreadTarget - wingSpread_) * (1.f - std::exp(-spreadRate * dt));
    wingSpread_ = std::clamp(wingSpread_, 0.f, 1.f);

    if (wingSpread_ > 0.08f) {
      // Unfolded-wing takeoff & brisk burst-flap / glide through birch & pine shafts!
      float burstCycle = std::fmod(std::abs(t * 0.42f), 1.f);
      float flapEnv = wantFlight
                          ? (0.28f + 0.72f * woodland_detail::smoothstep(0.05f, 0.16f, burstCycle) *
                                         (1.f - woodland_detail::smoothstep(0.54f, 0.68f, burstCycle)))
                          : 0.9f;
      // Stronger rapid wingbeats during initial takeoff transition!
      float takeoffBoost = 1.f - woodland_detail::smoothstep(0.75f, 0.98f, wingSpread_);
      flapEnv = std::clamp(flapEnv + takeoffBoost * 0.8f, 0.f, 1.f);
      float flapPhase = t * 14.5f;
      float glideFlex = std::sin(t * 2.1f) * 0.06f;
      float flapBeat = flapEnv * std::sin(flapPhase);
      float flapLag1 = flapEnv * std::sin(flapPhase - 0.55f);
      float flapLag2 = flapEnv * std::sin(flapPhase - 1.05f);

      f.behaviour = uint16_t(takeoffBoost > 0.15f ? WoodlandBehaviour::WingTakeoff
                                                  : WoodlandBehaviour::CanopyGlide);
      f.body.gravityUp = {0, 1, 0};
      f.body.surfaceUp = {0, 1, 0};
      f.body.facing = {0, 0, -1};
      f.body.frame.up = {0, 1, 0};
      f.body.frame.forward = {0, 0, -1};
      f.body.frame.orthonormalize();
      f.body.position = {0.f, takeoffBoost * 0.18f, 0.f};

      Rotations local{};
      float flightPitch = (-0.82f + 0.16f * takeoffBoost + 0.05f * flapBeat) * wingSpread_;
      float bank = bankAngle_ * wingSpread_;
      local[0] = quatEuler(flightPitch, 0.f, bank);
      local[1] = quatEuler(0.05f * wingSpread_, 0.f, -bank * 0.08f);
      local[2] = quatEuler(-0.04f * wingSpread_, 0.f, 0.f);
      // Level horizon-stabilized neck & head peering between birch & pine shafts.
      local[3] = quatEuler(0.42f * wingSpread_, -bank * 0.32f, -bank * 0.20f);
      local[4] = quatEuler(0.36f * wingSpread_, 0.12f * std::sin(t * 1.6f) - bank * 0.25f,
                           -bank * 0.35f);
      local[5] = quatEuler((0.18f * takeoffBoost - 0.16f * (1.f - takeoffBoost)) * wingSpread_, 0.f, 0.f);

      // Tail rudder fan spreads cleanly in flight!
      float tailPitch = (0.20f - 0.08f * flapBeat) * wingSpread_;
      float fanSpread = (0.26f + 0.16f * std::abs(bank) + 0.14f * takeoffBoost) * wingSpread_;
      local[6] = quatEuler(tailPitch, -bank * 0.20f, bank * 0.45f);
      local[7] = quatEuler(0.f, -fanSpread, 0.04f);
      local[8] = quatEuler(0.f, fanSpread, -0.04f);

      // Tuck both avian legs cleanly aft under the belly during flight.
      for (int side = 0; side < 2; ++side) {
        int baseJ = 17 + side * 3;
        local[size_t(baseJ + 0)] = quatEuler(1.12f * wingSpread_, 0.f, 0.f);
        local[size_t(baseJ + 1)] = quatEuler(0.48f * wingSpread_, 0.f, 0.f);
        local[size_t(baseJ + 2)] = quatEuler(0.32f * wingSpread_, 0.f, 0.f);
      }

      forwardKinematics(def, f, local);

      // Fan tail.L and tail.R outward about tail.base so the avian rudder
      // physically widens during takeoff & banked woodland glides!
      {
        BodyFrame tBaseF = f.rotation[6].toFrame();
        Quat spreadL = quatEuler(0.f, -fanSpread, 0.04f * wingSpread_);
        Quat spreadR = quatEuler(0.f, fanSpread, -0.04f * wingSpread_);
        f.joint[7] = f.joint[6] + tBaseF.toWorldDir(spreadL.toFrame().toWorldDir(def.joints[7].rest));
        f.joint[8] = f.joint[6] + tBaseF.toWorldDir(spreadR.toFrame().toWorldDir(def.joints[8].rest));
      }

      // Blend each 4-bone wing chain cleanly from folded FK into full unfolded airfoil!
      Quat bankQ = quatEuler(0.f, 0.f, bank);
      BodyFrame bankedFlight = bankQ.toFrame();
      V3 bankedUp = bankedFlight.up;
      float spanScale = currentWingSpanScale();

      for (int side = 0; side < 2; ++side) {
        float s = side ? 1.f : -1.f;
        int wBase = side ? 13 : 9;

        float dihedral = 0.12f + glideFlex + 0.46f * flapBeat;
        float midLift = 0.04f + glideFlex * 1.2f + 0.56f * flapLag1;
        float tipLift = 0.10f + glideFlex * 1.5f + 0.64f * flapLag2;
        std::array<V3, 3> targetDirs{
            safeUnit({s * 0.94f, dihedral, -0.14f}),
            safeUnit({s * 0.96f, midLift, 0.06f}),
            safeUnit({s * 0.91f, tipLift, 0.22f})};

        std::array<V3, 4> foldedPos{};
        std::array<Quat, 4> foldedRot{};
        for (int k = 0; k < 4; ++k) {
          foldedPos[size_t(k)] = f.joint[size_t(wBase + k)];
          foldedRot[size_t(k)] = f.rotation[size_t(wBase + k)];
        }

        V3 curPos = foldedPos[0];
        for (int k = 0; k < 3; ++k) {
          int ja = wBase + k;
          int jb = wBase + k + 1;
          V3 bindSeg = bind[size_t(jb)] - bind[size_t(ja)];
          float segLen = length(bindSeg) * spanScale;
          V3 dirWorld = bankedFlight.toWorldDir(targetDirs[size_t(k)]);
          float camberTwist = s * (-0.10f - 0.18f * flapLag1 * float(k + 1) * 0.33f);
          Quat openQ = wingFrameQuat(bindSeg, dirWorld, bankedUp, s, camberTwist);
          f.rotation[size_t(ja)] = slerpQuat(foldedRot[size_t(k)], openQ, wingSpread_);
          V3 openNext = curPos + dirWorld * segLen;
          curPos = openNext;
          f.joint[size_t(jb)] = foldedPos[size_t(k + 1)] * (1.f - wingSpread_) + openNext * wingSpread_;
        }
        V3 tipDir = bankedFlight.toWorldDir(safeUnit({s * 0.86f, tipLift + 0.12f, 0.28f}));
        V3 lastBind = bind[size_t(wBase + 3)] - bind[size_t(wBase + 2)];
        Quat tipOpenQ = wingFrameQuat(lastBind, tipDir, bankedUp, s, s * -0.06f);
        f.rotation[size_t(wBase + 3)] = slerpQuat(foldedRot[3], tipOpenQ, wingSpread_);
      }

      for (int i = 0; i < 2; ++i) {
        f.feet[size_t(i)].contact = f.joint[size_t(19 + i * 3)];
        f.feet[size_t(i)].target = f.feet[size_t(i)].contact;
        f.feet[size_t(i)].state = FootPhase::Lifting;
        f.feet[size_t(i)].load = 0.f;
      }
      return;
    }

    // Ground / nurse-log hop-and-peck foraging gait!
    f.behaviour = uint16_t(WoodlandBehaviour::GroundHopPeck);
    float desiredSpd = std::hypot(intent.desiredVelocity.x, intent.desiredVelocity.z);
    float hopEnable = woodland_detail::smoothstep(0.05f, 0.20f, desiredSpd);
    hopCycle_ += dt * 2.15f * hopEnable;
    if (hopCycle_ >= 1000.f)
      hopCycle_ -= 1000.f;

    float hopPh = std::fmod(hopCycle_, 1.f);
    // Short crisp hop between 0.62 and 0.90 of cycle; firmly grounded the rest for pecking/scanning!
    bool inHop = hopEnable > 0.25f && hopPh > 0.62f && hopPh < 0.90f;
    float hopU = inHop ? std::clamp((hopPh - 0.62f) / 0.28f, 0.f, 1.f) : 0.f;
    float hopArc = inHop ? std::sin(hopU * cliff_flight::pi) * 0.095f * hopEnable : 0.f;
    float preCrouch = hopEnable * woodland_detail::smoothstep(0.46f, 0.62f, hopPh) *
                      (1.f - woodland_detail::smoothstep(0.62f, 0.68f, hopPh)) * 0.026f;

    V3 moveStep = inHop ? V3{intent.desiredVelocity.x, 0.f, intent.desiredVelocity.z} * (dt * 2.2f)
                        : V3{0, 0, 0};
    V3 nextPos{f.body.position.x + moveStep.x, f.body.position.y,
               f.body.position.z + moveStep.z};
    GroundSample gCenter = query(nextPos.x, nextPos.z);

    V3 wantFacing = desiredSpd > 0.08f
                        ? safeUnit({intent.desiredVelocity.x, 0.f, intent.desiredVelocity.z}, f.body.facing)
                        : safeUnit({intent.desiredFacing.x, 0.f, intent.desiredFacing.z}, f.body.facing);
    V3 curFlat = safeUnit({f.body.facing.x, 0.f, f.body.facing.z}, {0, 0, -1});
    float crossY = curFlat.z * wantFacing.x - curFlat.x * wantFacing.z;
    float dotF = std::clamp(curFlat.x * wantFacing.x + curFlat.z * wantFacing.z, -1.f, 1.f);
    float stepTurn = std::clamp(std::atan2(crossY, dotF), -5.0f * dt, 5.0f * dt);
    float ct = std::cos(stepTurn), st = std::sin(stepTurn);
    V3 newFlat = safeUnit({curFlat.x * ct + curFlat.z * st, 0.f,
                           -curFlat.x * st + curFlat.z * ct},
                          {0, 0, -1});

    f.body.velocity = inHop ? V3{intent.desiredVelocity.x, 0.f, intent.desiredVelocity.z} : V3{0, 0, 0};
    f.body.gravityUp = {0, 1, 0};
    f.body.surfaceUp = safeUnit(V3{0, 1, 0} * 0.72f + safeUnit(gCenter.normal) * 0.28f);
    f.body.position = {nextPos.x, gCenter.height + hopArc - preCrouch, nextPos.z};
    f.body.facing = safeUnit(newFlat - f.body.surfaceUp * dot(newFlat, f.body.surfaceUp), {0, 0, -1});
    f.body.frame.up = f.body.surfaceUp;
    f.body.frame.forward = f.body.facing;
    f.body.frame.orthonormalize();

    // Peck rhythm (double-tap beak peck when grounded & calm) + lively tail bob!
    float peckCycle = std::fmod(std::abs(t * 0.48f), 1.f);
    float peckEnv = (1.f - alertBlend_) * peckIntensity_ * (inHop ? 0.f : 1.f);
    float tap1 = std::exp(-std::pow((peckCycle - 0.22f) / 0.055f, 2.f));
    float tap2 = std::exp(-std::pow((peckCycle - 0.36f) / 0.050f, 2.f));
    float peck = peckEnv * std::min(1.f, tap1 + 0.85f * tap2);

    // Bird-like crisp head look snaps (stepped smooth harmonic).
    float headScanRaw = std::sin(t * 1.45f) + 0.35f * std::sin(t * 3.1f);
    float headYaw = (lookYaw_ * (0.35f + 0.65f * alertBlend_) +
                     0.42f * std::tanh(headScanRaw * 1.8f) * (1.f - 0.75f * peck));
    float headRoll = 0.16f * std::sin(t * 2.2f) * (1.f - peck);

    Rotations local{};
    float bodyPitch = -0.46f * peck - 0.14f * preCrouch * 12.f + 0.12f * hopArc * 8.f;
    local[0] = quatEuler(bodyPitch * 0.55f, 0.f, 0.f);
    local[1] = quatEuler(-bodyPitch * 0.15f, 0.f, 0.f);
    local[2] = quatEuler(bodyPitch * 0.45f, 0.f, 0.f);
    local[3] = quatEuler(-0.32f * peck + 0.12f * alertBlend_, headYaw * 0.45f, headRoll * 0.4f);
    local[4] = quatEuler(-0.38f * peck + lookPitch_ * 0.40f + 0.08f * alertBlend_,
                         headYaw * 0.55f, headRoll * 0.6f);
    // Expressive fiery orange crest raises crisply on alert or landing!
    float crestLift = 0.30f * alertBlend_ + 0.16f * std::max(0.f, std::sin(t * 2.4f)) * (1.f - peck);
    local[5] = quatEuler(crestLift, 0.f, 0.f);

    // Lively avian tail counter-bob (pitches up during pecks & right after hop landings!).
    float landBob = std::exp(-std::pow((hopPh - 0.94f) / 0.06f, 2.f)) * hopEnable;
    float tailBob = 0.34f * peck + 0.26f * landBob + 0.12f * std::sin(t * 3.8f);
    local[6] = quatEuler(tailBob, 0.05f * std::sin(t * 2.2f), 0.f);
    local[7] = quatEuler(0.f, -0.04f - 0.06f * landBob, 0.f);
    local[8] = quatEuler(0.f, 0.04f + 0.06f * landBob, 0.f);

    // Subtle wing flutter balance during hops.
    float hopFlut = inHop ? (0.28f * std::sin(hopU * cliff_flight::pi)) : 0.f;
    local[9] = quatEuler(0.f, 0.f, hopFlut);
    local[13] = quatEuler(0.f, 0.f, -hopFlut);

    forwardKinematics(def, f, local);

    // 2-leg FABRIK grounding (strict < 1.5 cm when standing/pecking on floor or nurse log!).
    for (int i = 0; i < 2; ++i) {
      auto &ft = f.feet[size_t(i)];
      const auto &limb = def.limbs[size_t(i)];
      V3 footRest = bind[size_t(limb.joints[2])];
      V3 nominalWorld = f.body.position + f.body.frame.toWorldDir({footRest.x, 0.f, footRest.z});
      GroundSample fg = query(nominalWorld.x, nominalWorld.z);
      V3 footTarget{nominalWorld.x, fg.height + (inHop ? hopArc * 0.85f : 0.f), nominalWorld.z};

      ft.contact = ft.target = footTarget;
      ft.contactNormal = ft.targetNormal = safeUnit(fg.normal);
      ft.state = inHop ? FootPhase::Swinging : FootPhase::Planted;
      ft.load = inHop ? 0.f : 0.5f;
      ft.surface = SurfaceKind::Ground;

      float s = i == 0 ? -1.f : 1.f;
      // Avian intertarsal ("knee/ankle") bends backward (+Z).
      V3 poleLocal{s * 0.12f, 0.10f, 0.98f};
      woodland_detail::solveLimbChain(def, bind, f, i, footTarget, ft.contactNormal,
                                      poleLocal, f.body.frame, 2.55f);
    }
  }

  void step(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &world) override {
    auto query = [&](float x, float z) -> GroundSample {
      float h = world.heightSource ? world.heightSource(x, z) : 0.f;
      constexpr float eps = 0.05f;
      float hx = world.heightSource
                     ? world.heightSource(x + eps, z) - world.heightSource(x - eps, z)
                     : 0.f;
      float hz = world.heightSource
                     ? world.heightSource(x, z + eps) - world.heightSource(x, z - eps)
                     : 0.f;
      return {h, safeUnit({-hx, 2.f * eps, -hz})};
    };
    stepQuery(def, f, intent, query);
  }
};

// ---------------------------------------------------------------------------
// Stage 2 Drive 4: Woodland Spore Beetle
// Deterministic 120 Hz 6-leg alternating tripod-gait crawl along mossy nurse
// logs, shattered stumps, and chanterelle/polypore clusters with 3-joint
// FABRIK tarsal grounding (< 1.5 cm) and asymmetric antennae articulation.
// ---------------------------------------------------------------------------
class WoodlandSporeBeetleDrive : public Drive {
public:
  struct SurfaceSample {
    float height = 0.f;
    V3 normal{0, 1, 0};
  };
  using SurfaceQuery = std::function<SurfaceSample(float, float)>;

private:
  float phaseOffset_ = 0.f;
  float gaitCycle_ = 0.f;
  float alertBlend_ = 0.f;
  float snowDepth_ = 0.f;
  std::array<V3, 6> swingStart_{};
  std::array<V3, 6> swingGoal_{};
  std::array<V3, 6> swingGoalNormal_{{V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0},
                                      V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}}};
  bool ready_ = false;

  static float tripodOffset(int limb) {
    // Alternating insect tripod gait:
    //   Tripod A = {FL(0), MR(3), RL(4)} -> 0.00
    //   Tripod B = {FR(1), ML(2), RR(5)} -> 0.50
    constexpr std::array<float, 6> p{0.00f, 0.50f, 0.50f, 0.00f, 0.00f, 0.50f};
    return p[size_t(limb)];
  }

public:
  explicit WoodlandSporeBeetleDrive(float phaseOffset = 0.f)
      : phaseOffset_(phaseOffset) {}

  void setTargets(float alert, float snow) {
    alertBlend_ = std::clamp(alert, 0.f, 1.f);
    snowDepth_ = std::clamp(snow, 0.f, 1.f);
  }

  void initialize(const SkeletonDef &def, CreatureFrame &f,
                  const SurfaceQuery &query, V3 startPos = {0, 0, 0},
                  V3 facing = {0, 0, -1}) {
    f = CreatureFrame{};
    f.tick = 0;
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    SurfaceSample gs = query(startPos.x, startPos.z);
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
    const auto bind = woodland_detail::bindPositions(def);
    for (int i = 0; i < 6; ++i) {
      V3 footRest = bind[size_t(def.limbs[size_t(i)].joints[2])];
      V3 worldEst = f.body.position + f.body.frame.toWorldDir(footRest);
      SurfaceSample fg = query(worldEst.x, worldEst.z);
      V3 grounded{worldEst.x, fg.height, worldEst.z};
      auto &ft = f.feet[size_t(i)];
      ft.contact = ft.target = grounded;
      ft.contactNormal = ft.targetNormal = safeUnit(fg.normal);
      ft.state = FootPhase::Planted;
      ft.phase = tripodOffset(i);
      ft.swingT = 0.f;
      ft.load = 1.f / 6.f;
      ft.surface = SurfaceKind::Bark;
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
                 const SurfaceQuery &query) {
    if (!ready_)
      initialize(def, f, query);
    const float dt = cliff_flight::dt;
    ++f.tick;
    f.behaviourClock += dt;

    float winterTorpor = woodland_detail::smoothstep(0.35f, 0.78f, snowDepth_);
    float maxSpeed = 0.32f * (1.f - 0.85f * winterTorpor) * (1.f - 0.90f * alertBlend_);
    V3 desiredV{intent.desiredVelocity.x, 0.f, intent.desiredVelocity.z};
    float desiredMag = length(desiredV);
    if (desiredMag > maxSpeed)
      desiredV = desiredV * (maxSpeed / desiredMag);

    float alpha = 1.f - std::exp(-12.f * dt);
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
    float stepTurn = std::clamp(std::atan2(crossY, dotF), -4.0f * dt, 4.0f * dt);
    float ct = std::cos(stepTurn), st = std::sin(stepTurn);
    V3 newFlat = safeUnit({curFlat.x * ct + curFlat.z * st, 0.f,
                           -curFlat.x * st + curFlat.z * ct},
                          {0, 0, -1});

    const auto bind = woodland_detail::bindPositions(def);
    BodyFrame flatFrame{};
    flatFrame.up = {0, 1, 0};
    flatFrame.forward = newFlat;
    flatFrame.orthonormalize();

    float sumH = 0.f;
    V3 sumN{0, 0, 0};
    for (int i = 0; i < 6; ++i) {
      V3 rest = bind[size_t(def.limbs[size_t(i)].joints[2])];
      V3 wPos = nextPos + flatFrame.toWorldDir({rest.x, 0.f, rest.z});
      SurfaceSample g = query(wPos.x, wPos.z);
      sumH += g.height;
      sumN = sumN + g.normal;
    }
    float meanSurfH = sumH / 6.f;
    V3 surfN = safeUnit(sumN * (1.f / 6.f), {0, 1, 0});
    float upAlpha = 1.f - std::exp(-14.f * dt);
    f.body.surfaceUp = safeUnit(f.body.surfaceUp * (1.f - upAlpha) + surfN * upAlpha);
    f.body.gravityUp = {0, 1, 0};

    float movingBlend = woodland_detail::smoothstep(0.015f, 0.06f, speed);
    float strideFreq = 3.20f * (1.f - 0.55f * winterTorpor);
    gaitCycle_ += dt * strideFreq *
                  (0.60f + 0.80f * std::min(1.6f, speed / std::max(0.05f, maxSpeed * 0.55f))) *
                  movingBlend;
    if (gaitCycle_ >= 1000.f)
      gaitCycle_ -= 1000.f;

    float tuckDrop = (alertBlend_ * 0.014f + winterTorpor * 0.010f);
    float bob = movingBlend * 0.0035f * std::sin(gaitCycle_ * 4.f * cliff_flight::pi);
    f.body.position = {nextPos.x, meanSurfH + bob - tuckDrop, nextPos.z};
    f.body.facing = safeUnit(
        newFlat - f.body.surfaceUp * dot(newFlat, f.body.surfaceUp), {0, 0, -1});
    f.body.frame.up = f.body.surfaceUp;
    f.body.frame.forward = f.body.facing;
    f.body.frame.orthonormalize();

    if (winterTorpor > 0.55f)
      f.behaviour = uint16_t(WoodlandBehaviour::WinterTorpor);
    else if (alertBlend_ > 0.55f)
      f.behaviour = uint16_t(WoodlandBehaviour::DefensiveTuck);
    else if (movingBlend > 0.25f)
      f.behaviour = uint16_t(WoodlandBehaviour::TripodCrawl);
    else
      f.behaviour = uint16_t(WoodlandBehaviour::AntennaProbe);

    // Rigid domed carapace micro-wobble + lively asymmetric clubbed antennae sweep!
    const float t = f.behaviourClock + phaseOffset_;
    const float tripodWave = std::sin(gaitCycle_ * 2.f * cliff_flight::pi);
    Rotations local{};
    using woodland_detail::quatEuler;

    float rockRoll = movingBlend * 0.045f * tripodWave;
    float headTuck = -0.18f * alertBlend_ - 0.14f * winterTorpor;
    local[0] = quatEuler(0.015f * movingBlend, 0.f, rockRoll);
    local[1] = quatEuler(0.012f * std::sin(t * 2.2f), 0.f, -rockRoll * 0.3f);
    local[2] = quatEuler(0.02f * std::sin(t * 1.8f) + headTuck * 0.25f,
                         0.035f * std::sin(t * 1.5f) * (1.f - alertBlend_), 0.f);
    local[3] = quatEuler(headTuck + 0.06f * std::sin(t * 2.8f) * (1.f - alertBlend_),
                         0.09f * std::sin(t * 1.9f) * (1.f - alertBlend_), 0.f);

    // Paired orange lamellate antennae sweep & tap spores/fungi asymmetrically!
    float antAct = (1.f - 0.78f * alertBlend_) * (1.f - 0.80f * winterTorpor);
    float antFold = 0.42f * alertBlend_ + 0.30f * winterTorpor;
    float lSweepYaw = antAct * (0.28f * std::sin(t * 4.6f) + 0.14f * std::sin(t * 9.3f)) - antFold;
    float rSweepYaw = antAct * (0.28f * std::sin(t * 4.1f + 1.4f) + 0.14f * std::cos(t * 8.7f)) + antFold;
    float lTapPitch = antAct * (0.26f * std::sin(t * 6.2f + 0.3f)) - 0.22f * antFold;
    float rTapPitch = antAct * (0.26f * std::sin(t * 5.8f + 2.1f)) - 0.22f * antFold;
    local[4] = quatEuler(lTapPitch * 0.6f, lSweepYaw * 0.55f, 0.f);
    local[5] = quatEuler(lTapPitch * 0.7f, lSweepYaw * 0.65f, 0.f);
    local[6] = quatEuler(rTapPitch * 0.6f, rSweepYaw * 0.55f, 0.f);
    local[7] = quatEuler(rTapPitch * 0.7f, rSweepYaw * 0.65f, 0.f);

    forwardKinematics(def, f, local);

    // Reach compliance across curved nurse logs & polypore caps.
    {
      float extraDrop = 0.f;
      for (int i = 0; i < 6; ++i) {
        const auto &ft = f.feet[size_t(i)];
        if (ft.state != FootPhase::Planted)
          continue;
        const auto &limb = def.limbs[size_t(i)];
        V3 hipPos = f.joint[size_t(limb.joints[0])];
        V3 target = ft.contact;
        target.y = query(target.x, target.z).height;
        float d = length(target - hipPos);
        float maxComfort = limb.reach * 0.975f;
        if (d > maxComfort)
          extraDrop = std::max(extraDrop, d - maxComfort + 0.002f);
      }
      if (extraDrop > 0.f) {
        f.body.position.y -= std::min(extraDrop, def.standHeight * 0.32f);
        forwardKinematics(def, f, local);
      }
    }

    // Duty factor 0.58 guarantees >= 3 legs in the support tripod at every tick!
    const float duty = 0.58f;
    const float stepLift = 0.022f;
    const float strideHorizon = 0.10f;

    for (int i = 0; i < 6; ++i) {
      auto &ft = f.feet[size_t(i)];
      const auto &limb = def.limbs[size_t(i)];
      V3 restFoot = bind[size_t(limb.joints[2])];
      V3 lead = f.body.velocity * (strideHorizon * movingBlend);
      V3 nominalWorld = f.body.position + flatFrame.toWorldDir({restFoot.x, 0.f, restFoot.z}) + lead;
      SurfaceSample gNom = query(nominalWorld.x, nominalWorld.z);
      V3 idealFoot{nominalWorld.x, gNom.height, nominalWorld.z};

      float ph = std::fmod(gaitCycle_ + tripodOffset(i), 1.f);
      if (ph < 0.f)
        ph += 1.f;
      ft.phase = ph;

      bool shouldSwing = (movingBlend > 0.15f) && (ph >= duty);
      float drift = length({ft.contact.x - idealFoot.x, 0.f, ft.contact.z - idealFoot.z});
      if (!shouldSwing && movingBlend <= 0.15f && drift > limb.reach * 0.18f) {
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
        SurfaceSample gMid = query(interp.x, interp.z);
        footPos = {interp.x, std::max(interp.y, gMid.height) + arc, interp.z};
        ft.target = swingGoal_[size_t(i)];
        ft.targetNormal = swingGoalNormal_[size_t(i)];
        ft.swingT = swingU;
        ft.load = 0.f;
      } else {
        if (ft.state != FootPhase::Planted) {
          SurfaceSample gLand = query(swingGoal_[size_t(i)].x, swingGoal_[size_t(i)].z);
          ft.contact = {swingGoal_[size_t(i)].x, gLand.height, swingGoal_[size_t(i)].z};
          ft.contactNormal = safeUnit(gLand.normal);
          ft.state = FootPhase::Planted;
          ft.swingT = 0.f;
          ++ft.contactSeq;
        } else {
          SurfaceSample gPin = query(ft.contact.x, ft.contact.z);
          ft.contact.y = gPin.height;
          ft.contactNormal = safeUnit(gPin.normal);
        }
        ft.target = ft.contact;
        ft.targetNormal = ft.contactNormal;
        ft.load = 1.f / 3.f;
        footPos = ft.contact;
      }
      ft.surface = SurfaceKind::Bark;

      float s = (limb.side == 0) ? -1.f : 1.f;
      // Insect femur-tibia joint arcs outward & slightly upward!
      V3 poleLocal = (i < 2)   ? V3{s * 0.65f, 0.72f, -0.25f}
                     : (i < 4) ? V3{s * 0.82f, 0.58f, 0.05f}
                               : V3{s * 0.65f, 0.68f, 0.35f};
      woodland_detail::solveLimbChain(def, bind, f, i, footPos, ft.contactNormal,
                                      poleLocal, f.body.frame, 2.50f);
    }
  }

  void step(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &world) override {
    auto query = [&](float x, float z) -> SurfaceSample {
      float h = world.heightSource ? world.heightSource(x, z) : 0.f;
      constexpr float eps = 0.03f;
      float hx = world.heightSource
                     ? world.heightSource(x + eps, z) - world.heightSource(x - eps, z)
                     : 0.f;
      float hz = world.heightSource
                     ? world.heightSource(x, z + eps) - world.heightSource(x, z - eps)
                     : 0.f;
      return {h, safeUnit({-hx, 2.f * eps, -hz})};
    };
    stepQuery(def, f, intent, query);
  }
};

} // namespace creature

namespace planet::woodland_fauna {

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
  int chain[creature::maxChain]{};
  for (int k = 0; k < limb.count; ++k)
    chain[k] = limb.joints[k];
  addCapsuleChain(acc, bind, chain, limb.count, p, sigma, mask);
}

} // namespace detail

// ---------------------------------------------------------------------------
// In-memory smooth anatomical skin weight binding for all 4 cooked Woodland
// fauna .pbrbin packages across all 3 LODs without mutating disk files.
// ---------------------------------------------------------------------------
inline void bindPackageSkin(pbr_asset::Package &pkg,
                            creature::WoodlandRigKind kind) {
  const auto &def = creature::woodlandSkeletonDef(kind);
  const auto bind = creature::woodland_detail::bindPositions(def);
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

  // Ensure unfolded woodland bird wings are never frustum- or shadow-culled.
  if (kind == creature::WoodlandRigKind::CrestedForagerBird)
    pkg.radius = std::max(pkg.radius, 1.15f);

  pkg.skinVertices.resize(pkg.vertices.size());
  using creature::woodland_detail::smoothstep;
  using detail::WeightAccum;

  for (size_t vi = 0; vi < pkg.vertices.size(); ++vi) {
    const V3 p = pkg.vertices[vi].pos;
    WeightAccum acc{};

    switch (kind) {
    case creature::WoodlandRigKind::CrestedWoodlandBrowser: {
      // Legs below belly (Y < 0.64) split cleanly by front/rear (Z ~ 0.22) & side (X).
      float legHeight = 1.f - smoothstep(0.52f, 0.74f, p.y);
      float frontLegZ = 1.f - smoothstep(0.02f, 0.18f, p.z);
      float rearLegZ = smoothstep(0.32f, 0.48f, p.z);
      float legMask = legHeight * std::max(frontLegZ, rearLegZ);

      // Short tufted tail behind rump (Z > 0.66, Y > 0.72).
      float tailMask = smoothstep(0.65f, 0.71f, p.z) * smoothstep(0.70f, 0.82f, p.y) *
                       (1.f - smoothstep(0.05f, 0.11f, std::abs(p.x)));

      // Head + palmate antlers + swept ears (Y > 1.22 OR Z < -0.52): rigid skull
      // binding so antlers & ears never shear during browsing or alert scans!
      float antlerHeadMask = std::max(
          smoothstep(1.20f, 1.32f, p.y),
          (1.f - smoothstep(-0.56f, -0.45f, p.z)) * smoothstep(1.02f, 1.16f, p.y));
      antlerHeadMask *= (1.f - legMask);

      float bodyMask = std::max(0.f, 1.f - legMask - tailMask - antlerHeadMask);

      if (legMask > 1e-4f) {
        int limbIdx = (p.z < 0.22f ? 0 : 2) + (p.x >= 0.f ? 1 : 0);
        detail::bindLimb(acc, bind, def.limbs[size_t(limbIdx)], p, 0.12f, legMask);
      }
      if (tailMask > 1e-4f) {
        constexpr int tailChain[3]{1, 6, 7};
        detail::addCapsuleChain(acc, bind, tailChain, 3, p, 0.09f, tailMask);
      }
      if (antlerHeadMask > 1e-4f) {
        float rigid = smoothstep(1.26f, 1.38f, p.y);
        acc.add(5, antlerHeadMask * (0.68f + 0.32f * rigid));
        acc.add(4, antlerHeadMask * 0.32f * (1.f - rigid));
      }
      if (bodyMask > 1e-4f) {
        constexpr int spineChain[5]{1, 2, 3, 4, 5};
        detail::addCapsuleChain(acc, bind, spineChain, 5, p, 0.21f, bodyMask);
      }
      break;
    }

    case creature::WoodlandRigKind::BarkClimberOmnivore: {
      // Gripping limbs below torso (Y < 0.28), split cleanly by front/rear (Z ~ -0.07).
      float legHeight = 1.f - smoothstep(0.20f, 0.31f, p.y);
      float frontLegZ = 1.f - smoothstep(-0.14f, -0.04f, p.z);
      float rearLegZ = smoothstep(-0.02f, 0.08f, p.z) * (1.f - smoothstep(0.20f, 0.28f, p.z));
      float legMask = legHeight * std::max(frontLegZ, rearLegZ);

      // Expressive 3-bone bushy ringed tail (Z > 0.22).
      float tailMask = smoothstep(0.21f, 0.29f, p.z) * (1.f - legMask);

      // Head + pointed ears (Y > 0.50 OR Z < -0.37): crisp skull rigidity.
      float headMask = std::max(
          smoothstep(0.50f, 0.59f, p.y) * (1.f - smoothstep(-0.34f, -0.24f, p.z)),
          (1.f - smoothstep(-0.44f, -0.36f, p.z)) * smoothstep(0.38f, 0.48f, p.y));
      headMask *= (1.f - legMask);

      float bodyMask = std::max(0.f, 1.f - legMask - tailMask - headMask);

      if (legMask > 1e-4f) {
        int limbIdx = (p.z < -0.07f ? 0 : 2) + (p.x >= 0.f ? 1 : 0);
        detail::bindLimb(acc, bind, def.limbs[size_t(limbIdx)], p, 0.068f, legMask);
      }
      if (tailMask > 1e-4f) {
        constexpr int tailChain[4]{1, 6, 7, 8};
        detail::addCapsuleChain(acc, bind, tailChain, 4, p, 0.082f, tailMask);
      }
      if (headMask > 1e-4f) {
        float rigid = smoothstep(0.54f, 0.64f, p.y);
        acc.add(5, headMask * (0.60f + 0.40f * rigid));
        acc.add(4, headMask * 0.40f * (1.f - rigid));
      }
      if (bodyMask > 1e-4f) {
        constexpr int spineChain[5]{1, 2, 3, 4, 5};
        detail::addCapsuleChain(acc, bind, spineChain, 5, p, 0.12f, bodyMask);
      }
      break;
    }

    case creature::WoodlandRigKind::CrestedForagerBird: {
      // 1) Slender avian legs & toes (Y < 0.135, Z < 0.03)
      float legMask = (1.f - smoothstep(0.095f, 0.140f, p.y)) *
                      (1.f - smoothstep(0.00f, 0.06f, p.z));
      // 2) Tail feathers (Z > 0.14, Y < 0.18, |X| < 0.065)
      float tailMask = smoothstep(0.135f, 0.185f, p.z) *
                       (1.f - smoothstep(0.145f, 0.210f, p.y)) *
                       (1.f - smoothstep(0.048f, 0.072f, std::abs(p.x))) *
                       (1.f - legMask);
      // 3) Fiery orange crest on crown (Y > 0.475)
      float crestMask = smoothstep(0.470f, 0.505f, p.y) * (1.f - legMask);
      // 4) Folded slate-blue wings along outer lateral flanks (diagonal band!)
      float wingLineY = 0.245f - 0.65f * p.z;
      float wingBandY = smoothstep(wingLineY - 0.115f, wingLineY - 0.035f, p.y) *
                        (1.f - smoothstep(wingLineY + 0.065f, wingLineY + 0.115f, p.y));
      float wingMask = smoothstep(0.050f, 0.086f, std::abs(p.x)) *
                       smoothstep(-0.175f, -0.095f, p.z) *
                       (1.f - smoothstep(0.140f, 0.195f, p.z)) *
                       wingBandY * (1.f - smoothstep(0.360f, 0.410f, p.y)) *
                       (1.f - legMask) * (1.f - tailMask) * (1.f - crestMask);

      float bodyMask = std::max(0.f, 1.f - legMask - tailMask - crestMask - wingMask);

      if (legMask > 1e-4f) {
        int limbIdx = p.x < 0.f ? 0 : 1;
        detail::bindLimb(acc, bind, def.limbs[size_t(limbIdx)], p, 0.045f, legMask);
      }
      if (tailMask > 1e-4f) {
        float distal = smoothstep(0.175f, 0.245f, p.z);
        int sideJ = p.x < 0.f ? 7 : 8;
        float sideBlend = smoothstep(0.008f, 0.032f, std::abs(p.x)) * distal;
        acc.add(6, tailMask * (1.f - sideBlend));
        acc.add(sideJ, tailMask * sideBlend);
      }
      if (crestMask > 1e-4f) {
        float tip = smoothstep(0.495f, 0.535f, p.y);
        acc.add(5, crestMask * (0.55f + 0.45f * tip));
        acc.add(4, crestMask * 0.45f * (1.f - tip));
      }
      if (wingMask > 1e-4f) {
        int wBase = p.x < 0.f ? 9 : 13;
        int wChain[4]{wBase, wBase + 1, wBase + 2, wBase + 3};
        detail::addCapsuleChain(acc, bind, wChain, 4, p, 0.055f, wingMask);
      }
      if (bodyMask > 1e-4f) {
        constexpr int spineChain[4]{1, 2, 3, 4};
        detail::addCapsuleChain(acc, bind, spineChain, 4, p, 0.090f, bodyMask);
      }
      break;
    }

    case creature::WoodlandRigKind::WoodlandSporeBeetle: {
      // 1) Paired bright orange clubbed antennae projecting forward above front legs!
      float antMask = (1.f - smoothstep(-0.122f, -0.106f, p.z)) *
                      smoothstep(0.048f, 0.062f, p.y) *
                      smoothstep(0.008f, 0.020f, std::abs(p.x));

      // 2) 6 articulated hexapod legs below the carapace rim (cleanly separated from antennae & dome).
      float frontLeg = (1.f - smoothstep(-0.055f, -0.035f, p.z)) *
                       (1.f - smoothstep(0.044f, 0.060f, p.y)) *
                       smoothstep(0.026f, 0.042f, std::abs(p.x)) * (1.f - antMask);
      float midLeg = smoothstep(-0.045f, -0.028f, p.z) *
                     (1.f - smoothstep(0.042f, 0.060f, p.z)) *
                     (1.f - smoothstep(0.046f, 0.064f, p.y)) *
                     smoothstep(0.048f, 0.066f, std::abs(p.x));
      float rearLeg = smoothstep(0.045f, 0.064f, p.z) *
                      (1.f - smoothstep(0.044f, 0.062f, p.y)) *
                      smoothstep(0.030f, 0.046f, std::abs(p.x));
      // Distal hind tarsi extend behind elytra (Z > 0.128, Y < 0.042).
      rearLeg = std::max(rearLeg, smoothstep(0.125f, 0.138f, p.z) *
                                      (1.f - smoothstep(0.034f, 0.048f, p.y)));
      float legMask = std::min(1.f, frontLeg + midLeg + rearLeg);

      float bodyMask = std::max(0.f, 1.f - antMask - legMask);

      if (antMask > 1e-4f) {
        int aBase = p.x < 0.f ? 4 : 6;
        int aChain[2]{aBase, aBase + 1};
        detail::addCapsuleChain(acc, bind, aChain, 2, p, 0.024f, antMask);
      }
      if (legMask > 1e-4f) {
        int pair = (p.z < -0.038f) ? 0 : (p.z < 0.052f ? 2 : 4);
        int limbIdx = pair + (p.x >= 0.f ? 1 : 0);
        detail::bindLimb(acc, bind, def.limbs[size_t(limbIdx)], p, 0.026f, legMask);
      }
      if (bodyMask > 1e-4f) {
        // Keep domed elytra (abdomen) & pronotum rigid with gentle seam blending!
        constexpr int bodyChain[4]{1, 0, 2, 3};
        detail::addCapsuleChain(acc, bind, bodyChain, 4, p, 0.058f, bodyMask);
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
                                creature::WoodlandRigKind kind,
                                std::vector<Matrix> &out,
                                float wingSpanScale = 1.f,
                                V3 anchorOrigin = {0, 0, 0},
                                const cliff_flight::BodyFrame *anchorFrame = nullptr) {
  const auto bind = creature::woodland_detail::bindPositions(def);
  const Matrix id = pbr_asset::identityMatrix();
  const size_t n = std::min(def.joints.size(), size_t(creature::maxJoints));
  out.assign(n, id);

  creature::Quat invAnchor{0, 0, 0, 1};
  if (anchorFrame)
    invAnchor = creature::woodland_detail::quatInverse(
        creature::Quat::fromFrame(*anchorFrame));

  const float breath = 0.014f * std::sin(f.behaviourClock * 2.05f);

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

    if (kind == creature::WoodlandRigKind::CrestedForagerBird &&
        def.joints[i].role == creature::Role::Wing && wingSpanScale > 1.01f) {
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
      float spreadBlend = std::clamp((wingSpanScale - 1.f) / 0.88f, 0.f, 1.f);
      float thick = 1.f - 0.15f * spreadBlend;
      auto stretch = [&](V3 c) {
        return c * thick + spanDir * (dot(c, spanDir) * (wingSpanScale - thick));
      };
      rx = stretch(rx);
      ry = stretch(ry);
      rz = stretch(rz);
    } else if ((kind == creature::WoodlandRigKind::CrestedWoodlandBrowser ||
                kind == creature::WoodlandRigKind::BarkClimberOmnivore) &&
               def.joints[i].role == creature::Role::Spine && i == 3) {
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
// Per-instance Woodland Fauna Controller used by planet::woodland::Layer.
// Drives persistent Stage 2 point-skeleton simulation for all 4 species across:
//   - Forest floor / sloping litter & winter slow-forage (Browser, Climber, Bird, Beetle)
//   - Curved mossy nurse-log / stump / chanterelle surfaces (Bird, Beetle, Climber)
//   - Vertical & diagonal fluted trunk climbing (Bark-Climber Omnivore)
//   - Unfolded-wing canopy glide through birch & pine shafts (Crested Forager Bird)
// Reacts live to observer / Cliff Runner proximity & approach velocity + seasons!
// ---------------------------------------------------------------------------
struct FaunaController {
  enum class Mode : uint8_t {
    Ground = 0,
    PerchSurface,
    FlutedTrunk,
    CanopyGlide
  };

  creature::WoodlandRigKind kind = creature::WoodlandRigKind::CrestedWoodlandBrowser;
  Mode mode = Mode::Ground;
  creature::CreatureFrame frame{};
  creature::WoodlandBrowserDrive browser;
  creature::WoodlandClimberDrive climber;
  creature::WoodlandForagerBirdDrive bird;
  creature::WoodlandSporeBeetleDrive beetle;
  bool initialized = false;
  double lastTime = -1.e9;
  float phaseOffset = 0.f;
  float startleTakeoff = 0.f; // Ground bird temporary burst takeoff when startled!
  // A rig that starts or restarts runs warm-up ticks before its first pose.
  // warmBudget caps how many of them one update may run, so an animal that
  // streams in far away can spread them over a few frames. It returns to no
  // cap when the warm-up ends.
  int warmLeft = 0;
  int warmBudget = std::numeric_limits<int>::max();

  // Starts the rig when it is new or the clock jumped, then runs what is left
  // of the warm-up, or else the ticks for the time that passed.
  template <class Start, class Tick>
  void advance(double simTime, int warm, Start &&start, Tick &&tick) {
    double delta = simTime - lastTime;
    if (!initialized || delta < -0.001 || delta > 1.5) {
      start();
      warmLeft = warm;
      initialized = true;
    } else if (warmLeft == 0) {
      if (delta > 1e-4) {
        int steps = std::clamp(int(std::round(delta / double(cliff_flight::dt))), 1, 24);
        for (int k = 0; k < steps; ++k) tick();
      }
      return;
    }
    int ticks = std::min(warmLeft, warmBudget);
    for (int k = 0; k < ticks; ++k) tick();
    warmLeft -= ticks;
    if (warmLeft == 0)
      warmBudget = std::numeric_limits<int>::max();
  }

  // Trunk climbing parameters (when mode == Mode::FlutedTrunk)
  creature::FlutedTrunkSurface trunk{};
  Axis trunkFootD{};
  V3 trunkRight{1, 0, 0}, trunkUp{0, 1, 0}, trunkBack{0, 0, 1};
  float climbBaseY = 2.0f;
  float climbSpanY = 2.6f;
  float climbAzimuth0 = 0.4f;
  float climbDiagonal = 0.24f; // radians off vertical (0 = pure vertical, >0 = diagonal spiral)

  // Canopy flight parameters (when mode == Mode::CanopyGlide)
  float flightRadiusX = 4.2f;
  float flightRadiusZ = 5.4f;
  float flightHeight = 3.2f;
  float flightSpeed = 0.58f;

  explicit FaunaController(
      creature::WoodlandRigKind k = creature::WoodlandRigKind::CrestedWoodlandBrowser,
      Mode m = Mode::Ground, float phase = 0.f)
      : kind(k), mode(m), browser(phase), climber(phase, m == Mode::FlutedTrunk),
        bird(phase, m == Mode::CanopyGlide), beetle(phase), phaseOffset(phase) {}

  template <class SurfaceFn>
  void updateSurface(double simTime, const Axis &anchorFoot, const V3 &up,
                     const V3 &back, float scale, float snow, float autumn,
                     SurfaceFn &&surfaceAt,
                     const Axis *observerD, const V3 *observerVel,
                     std::vector<Matrix> &outPalette,
                     Axis &outWorldFoot, V3 &outUp, V3 &outBack) {
    (void)autumn;
    const auto &def = creature::woodlandSkeletonDef(kind);
    V3 baseUp = unit(up);
    V3 baseBack = unit(back - baseUp * dot(baseUp, back));
    V3 baseRight = unit(cross(baseUp, baseBack));
    const double invScale = 1.0 / std::max(0.15, double(scale));

    auto localToPlanet = [&](float lx, float lz) -> Axis {
      return anchorFoot + axis(baseRight * (lx * scale) + baseBack * (lz * scale));
    };

    auto queryHeightNorm = [&](float lx, float lz, float &outH, V3 &outN) {
      Axis wPt = localToPlanet(lx, lz);
      Axis n = normalized(wPt);
      double h = surfaceAt(n, lx, lz);
      Axis surfPt = n * (radius + h);
      double dy = inner(surfPt - anchorFoot, axis(baseUp)) * invScale;
      float maxDisp = 0.58f * def.standHeight;
      outH = float(std::clamp(dy, -double(maxDisp), double(maxDisp)));
      float eps = kind == creature::WoodlandRigKind::WoodlandSporeBeetle ? 0.04f : 0.12f;
      Axis nX1 = normalized(localToPlanet(lx + eps, lz));
      Axis nX0 = normalized(localToPlanet(lx - eps, lz));
      Axis nZ1 = normalized(localToPlanet(lx, lz + eps));
      Axis nZ0 = normalized(localToPlanet(lx, lz - eps));
      float hx = float((surfaceAt(nX1, lx + eps, lz) - surfaceAt(nX0, lx - eps, lz)) * invScale);
      float hz = float((surfaceAt(nZ1, lx, lz + eps) - surfaceAt(nZ0, lx, lz - eps)) * invScale);
      outN = cliff_flight::safeUnit({-hx, 2.f * eps, -hz});
    };

    // Live observer / Cliff Runner stimulus detection.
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
          obsApproaching = obsDist < 36.f && dot(*observerVel, dirW) < -2.0f;
      }
    }

    const float t = float(simTime) + phaseOffset;
    creature::Intent intent{};
    intent.desiredFacing = {0, 0, -1};
    float lookYaw = std::clamp(std::atan2(toObsLocal.x, -toObsLocal.z), -0.85f, 0.85f);
    float lookPitch = std::clamp(toObsLocal.y * 0.45f, -0.35f, 0.35f);

    if (kind == creature::WoodlandRigKind::CrestedWoodlandBrowser) {
      float cycle = std::fmod(std::abs(t * 0.075f), 1.f);
      bool alert = obsDist < 16.f || obsApproaching;
      float browse = alert ? 0.f : (cycle < 0.48f ? 0.90f : 0.12f);
      float speed = alert && obsApproaching ? 1.45f
                    : (snow > 0.35f ? (cycle > 0.42f ? 0.38f : 0.08f)
                                    : (cycle > 0.56f && cycle < 0.88f ? 0.72f : 0.f));
      browser.setTargets(browse, alert ? 0.92f : 0.15f, snow,
                         alert ? lookYaw : 0.28f * std::sin(t * 0.48f),
                         alert ? lookPitch : 0.f);
      intent.desiredVelocity = {0.f, 0.f, -speed};

      auto q = [&](float lx, float lz) -> creature::WoodlandBrowserDrive::GroundSample {
        float h = 0.f; V3 n{0, 1, 0};
        queryHeightNorm(lx, lz, h, n);
        return {h, n};
      };
      auto stepCentered = [&]() {
        browser.stepQuery(def, frame, intent, q);
        browser.shiftHorizontal(frame, {frame.body.position.x, 0.f, frame.body.position.z});
      };
      advance(simTime, 40 + (int(std::floor(std::abs(simTime * 10.0 + double(phaseOffset) * 17.0))) % 64),
              [&] { browser.initialize(def, frame, q, {0, 0, 0}, {0, 0, -1}); }, [&] { stepCentered(); });
      evaluateBonePalette(def, frame, kind, outPalette);
    } else if (kind == creature::WoodlandRigKind::BarkClimberOmnivore) {
      float cycle = std::fmod(std::abs(t * 0.14f), 1.f);
      bool alert = obsDist < 12.f || obsApproaching;
      float speed = (mode == Mode::PerchSurface)
                        ? (cycle > 0.55f ? 0.48f : 0.f)
                        : ((cycle < 0.62f || obsApproaching) ? (obsApproaching ? 1.45f : 0.82f) : 0.f);
      climber.setMode(false, 0.f, alert ? 0.90f : 0.18f, snow,
                      obsDist < 18.f ? lookYaw : 0.34f * std::sin(t * 0.95f),
                      obsDist < 18.f ? lookPitch : 0.04f);
      intent.desiredVelocity = {0.f, 0.f, -speed};

      auto q = [&](float lx, float lz) -> creature::WoodlandClimberDrive::SurfaceSample {
        float h = 0.f; V3 n{0, 1, 0};
        queryHeightNorm(lx, lz, h, n);
        return {h, n};
      };
      auto stepCentered = [&]() {
        climber.stepQuery(def, frame, intent, q);
        climber.shiftHorizontal(frame, {frame.body.position.x, 0.f, frame.body.position.z});
      };
      advance(simTime, 36 + (int(std::floor(std::abs(simTime * 11.0 + double(phaseOffset) * 19.0))) % 56),
              [&] { climber.initialize(def, frame, q, {0, 0, 0}, {0, 0, -1}); }, [&] { stepCentered(); });
      evaluateBonePalette(def, frame, kind, outPalette);
    } else if (kind == creature::WoodlandRigKind::CrestedForagerBird) {
      bool startled = obsApproaching && obsDist < 11.f;
      if (startled)
        startleTakeoff = 1.f;
      else
        startleTakeoff = std::max(0.f, startleTakeoff - 0.02f);

      bool alert = obsDist < 9.f || startled;
      float hopSpeed = (mode == Mode::PerchSurface) ? 0.06f : 0.28f;
      bird.setTargets(startleTakeoff > 0.25f, alert ? 0.92f : 0.15f,
                      mode == Mode::PerchSurface ? 0.72f : 0.88f,
                      0.18f * std::sin(t * 1.4f),
                      obsDist < 14.f ? lookYaw : 0.36f * std::sin(t * 1.3f),
                      obsDist < 14.f ? lookPitch : 0.f);
      intent.desiredVelocity = {0.f, 0.f, alert ? 0.f : -hopSpeed};
      intent.leap = startled;

      auto q = [&](float lx, float lz) -> creature::WoodlandForagerBirdDrive::GroundSample {
        float h = 0.f; V3 n{0, 1, 0};
        queryHeightNorm(lx, lz, h, n);
        return {h, n};
      };
      auto stepCentered = [&]() {
        bird.stepQuery(def, frame, intent, q);
        bird.shiftHorizontal(frame, {frame.body.position.x, 0.f, frame.body.position.z});
      };
      advance(simTime, 30 + (int(std::floor(std::abs(simTime * 12.0 + double(phaseOffset) * 23.0))) % 48),
              [&] { bird.initialize(def, frame, q, {0, 0, 0}, {0, 0, -1}); }, [&] { stepCentered(); });
      evaluateBonePalette(def, frame, kind, outPalette, bird.currentWingSpanScale());
    } else {
      // Woodland Spore Beetle: 6-leg tripod crawl + antennae probe + defensive tuck!
      bool alert = (obsDist < 2.2f && obsApproaching);
      float cycle = std::fmod(std::abs(t * 0.18f), 1.f);
      float crawlSpeed = (cycle < 0.72f && !alert && snow < 0.45f) ? 0.16f : 0.f;
      beetle.setTargets(alert ? 0.90f : 0.f, snow);
      intent.desiredVelocity = {0.f, 0.f, -crawlSpeed};

      auto q = [&](float lx, float lz) -> creature::WoodlandSporeBeetleDrive::SurfaceSample {
        float h = 0.f; V3 n{0, 1, 0};
        queryHeightNorm(lx, lz, h, n);
        return {h, n};
      };
      auto stepCentered = [&]() {
        beetle.stepQuery(def, frame, intent, q);
        beetle.shiftHorizontal(frame, {frame.body.position.x, 0.f, frame.body.position.z});
      };
      advance(simTime, 28 + (int(std::floor(std::abs(simTime * 14.0 + double(phaseOffset) * 29.0))) % 44),
              [&] { beetle.initialize(def, frame, q, {0, 0, 0}, {0, 0, -1}); }, [&] { stepCentered(); });
      evaluateBonePalette(def, frame, kind, outPalette);
    }

    lastTime = simTime;
    outWorldFoot = anchorFoot;
    outUp = baseUp;
    outBack = baseBack;
  }

  // Vertical & diagonal trunk-climbing update for Bark-Climber Omnivore on a
  // real Northern Woodland fluted ash trunk!
  void updateTrunkClimb(double simTime, float scale, float snow,
                        const Axis *observerD, const V3 *observerVel,
                        std::vector<Matrix> &outPalette,
                        Axis &outWorldFoot, V3 &outUp, V3 &outBack) {
    const auto &def = creature::woodlandSkeletonDef(creature::WoodlandRigKind::BarkClimberOmnivore);
    const float t = float(simTime) + phaseOffset;
    const float winterSlow = 1.f - 0.30f * creature::woodland_detail::smoothstep(0.3f, 0.8f, snow);

    // Smooth vertical/diagonal trunk climbing patrol oscillating along fluted trunk height.
    float climbWave = 0.5f - 0.5f * std::cos(t * 0.32f * winterSlow);
    float climbDeriv = 0.5f * 0.32f * winterSlow * std::sin(t * 0.32f * winterSlow);
    float curY = climbBaseY + climbSpanY * climbWave;
    float curAz = climbAzimuth0 + std::sin(climbDiagonal) * (curY - climbBaseY) * 0.45f;
    auto centerSample = trunk.evaluate(curY, curAz);

    // Climbing tangent in trunk-local space (vertical or diagonal spiral around trunk).
    float cd = std::cos(climbDiagonal), sd = std::sin(climbDiagonal);
    V3 climbDirLocal = cliff_flight::safeUnit(
        centerSample.upTangent * cd + centerSample.aroundTangent * sd, centerSample.upTangent);
    V3 climbUpLocal = centerSample.normal;
    V3 climbBackLocal = climbDirLocal * -1.f;
    V3 climbRightLocal = cliff_flight::safeUnit(cross(climbUpLocal, climbBackLocal),
                                                centerSample.aroundTangent);

    auto trunkToWorldPoint = [&](V3 pLocal) -> Axis {
      return trunkFootD + axis(trunkRight * pLocal.x + trunkUp * pLocal.y + trunkBack * pLocal.z);
    };
    auto trunkToWorldDir = [&](V3 dLocal) -> V3 {
      return unit(trunkRight * dLocal.x + trunkUp * dLocal.y + trunkBack * dLocal.z);
    };

    outWorldFoot = trunkToWorldPoint(centerSample.pos);
    outUp = trunkToWorldDir(climbUpLocal);
    outBack = trunkToWorldDir(climbBackLocal);
    V3 outRight = unit(cross(outUp, outBack));

    // Observer / Cliff Runner alert stimulus while on trunk!
    float obsDist = 1e6f;
    V3 toObsLocal{0, 0, -1};
    bool obsApproaching = false;
    if (observerD) {
      V3 delta = (*observerD - outWorldFoot).render();
      obsDist = std::sqrt(dot(delta, delta));
      if (obsDist > 1e-3f) {
        V3 dirW = delta * (1.f / obsDist);
        toObsLocal = {dot(dirW, outRight), dot(dirW, outUp), dot(dirW, outBack)};
        if (observerVel)
          obsApproaching = obsDist < 28.f && dot(*observerVel, dirW) < -2.0f;
      }
    }

    const float invScale = 1.f / std::max(0.20f, scale);
    auto barkQuery = [&](float lx, float lz) -> creature::WoodlandClimberDrive::SurfaceSample {
      // Map climber-local (lx, lz) onto exact fluted bark height & azimuth!
      float dAlong = -lz * scale;
      float dSide = lx * scale;
      float sampleY = std::clamp(curY + dAlong * cd - dSide * sd, 0.35f, 8.6f * trunk.treeScale);
      float sampleAz = curAz + (dAlong * sd + dSide * cd) / std::max(0.28f, centerSample.radiusM);
      auto s = trunk.evaluate(sampleY, sampleAz);
      V3 rel = s.pos - centerSample.pos;
      float localY = std::clamp(dot(rel, climbUpLocal) * invScale, -0.22f, 0.22f);
      V3 localN = cliff_flight::safeUnit(
          {dot(s.normal, climbRightLocal), dot(s.normal, climbUpLocal),
           dot(s.normal, climbBackLocal)},
          {0, 1, 0});
      return {localY, localN};
    };

    bool alert = obsDist < 12.f || obsApproaching;
    float lookYaw = std::clamp(std::atan2(toObsLocal.x, -toObsLocal.z), -0.80f, 0.80f);
    float lookPitch = std::clamp(toObsLocal.y * 0.45f, -0.35f, 0.45f);
    float climbSpeed = std::max(0.32f, std::abs(climbDeriv * climbSpanY) * 2.2f);
    if (obsApproaching) climbSpeed = 1.25f;

    climber.setMode(true, climbDiagonal, alert ? 0.88f : 0.20f, snow,
                    obsDist < 18.f ? lookYaw : 0.28f * std::sin(t * 1.1f),
                    obsDist < 18.f ? lookPitch : 0.12f);
    creature::Intent intent{};
    intent.desiredFacing = {0, 0, -1};
    intent.desiredVelocity = {0.f, 0.f, -climbSpeed};

    auto stepCentered = [&]() {
      climber.stepQuery(def, frame, intent, barkQuery);
      climber.shiftHorizontal(frame, {frame.body.position.x, 0.f, frame.body.position.z});
    };
    advance(simTime, 36 + (int(std::floor(std::abs(simTime * 11.0 + double(phaseOffset) * 19.0))) % 48),
            [&] { climber.initialize(def, frame, barkQuery, {0, 0, 0}, {0, 0, -1}); }, [&] { stepCentered(); });
    lastTime = simTime;
    evaluateBonePalette(def, frame, creature::WoodlandRigKind::BarkClimberOmnivore, outPalette);
  }

  // Unfolded-wing takeoff & brisk glide loop weaving through birch & pine shafts!
  void updateCanopyGlide(double simTime, const Axis &centerFoot, const V3 &orbitUp,
                         const V3 &orbitBack,
                         std::vector<Matrix> &outPalette,
                         Axis &outWorldFoot, V3 &outUp, V3 &outBack) {
    const auto &def = creature::woodlandSkeletonDef(creature::WoodlandRigKind::CrestedForagerBird);
    double a = std::remainder(double(flightSpeed) * simTime + double(phaseOffset), 2.0 * pi);
    V3 x = unit(cross(orbitUp, orbitBack));
    V3 z = orbitBack;
    float bobAmp = std::min(0.85f, flightHeight * 0.24f);

    outWorldFoot = centerFoot +
                   axis(x * (flightRadiusX * float(std::sin(a))) +
                        z * (flightRadiusZ * float(std::cos(a))) +
                        orbitUp * (flightHeight + bobAmp * float(std::sin(2.0 * a))));
    V3 vel = x * float(flightRadiusX * std::cos(a)) -
             z * float(flightRadiusZ * std::sin(a)) +
             orbitUp * float(2.0 * bobAmp * std::cos(2.0 * a));
    outBack = unit(vel) * -1.f;
    V3 side = unit(cross(orbitUp, outBack));
    outUp = unit(cross(outBack, side));

    float bankAngle = float(0.32 * std::cos(a) + 0.14 * std::sin(2.0 * a));
    bird.setTargets(true, 0.1f, 0.f, bankAngle, 0.f, 0.f);
    creature::Intent intent{};
    intent.desiredFacing = {0, 0, -1};
    intent.leap = true;
    auto flat = [](float, float) {
      return creature::WoodlandForagerBirdDrive::GroundSample{0.f, {0, 1, 0}};
    };

    advance(simTime, 42 + (int(std::floor(std::abs(simTime * 15.0 + double(phaseOffset) * 21.0))) % 40),
            [&] { bird.initialize(def, frame, flat, {0, 0, 0}, {0, 0, -1}); }, [&] { bird.stepQuery(def, frame, intent, flat); });
    lastTime = simTime;
    evaluateBonePalette(def, frame, creature::WoodlandRigKind::CrestedForagerBird,
                        outPalette, bird.currentWingSpanScale());
  }
};

} // namespace planet::woodland_fauna
