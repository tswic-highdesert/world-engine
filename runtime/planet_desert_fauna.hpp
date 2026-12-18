#pragma once
#include "creature_world.hpp"
#include "fauna_audio_cue.hpp"
#include "pbr_asset.hpp"
#include "planet_shore_tracks.hpp"
#include "point_skeleton.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

namespace creature {

enum class DesertRigKind : uint8_t {
  DesertOryx = 0,
  CanyonLizard,
  DesertRaptor,
  DuneFox,
  ArmoredDuneBurrower,
  CarapaceSandBeetle,
  DuneStriderSkimmer,
  SunCrestedDesertReptile,
  Count
};

inline bool isCookedBatchBFauna(DesertRigKind kind) {
  return kind == DesertRigKind::ArmoredDuneBurrower ||
         kind == DesertRigKind::CarapaceSandBeetle ||
         kind == DesertRigKind::DuneStriderSkimmer ||
         kind == DesertRigKind::SunCrestedDesertReptile;
}

inline const char *cookedBatchBSlug(DesertRigKind kind) {
  switch (kind) {
  case DesertRigKind::ArmoredDuneBurrower:
    return "armored-dune-burrower";
  case DesertRigKind::CarapaceSandBeetle:
    return "carapace-sand-beetle";
  case DesertRigKind::DuneStriderSkimmer:
    return "dune-strider-skimmer";
  case DesertRigKind::SunCrestedDesertReptile:
    return "sun-crested-desert-reptile";
  default:
    return nullptr;
  }
}

enum class DesertBehaviour : uint16_t {
  ErgGraze = 0,
  ErgStride,
  ErgTrot,
  AlertScan,
  HaboobBrace,
  SunBask,
  ThroatDisplay,
  DuneScramble,
  ThermalSoar,
  ThermalFlap,
  MesaPerch,
  DuneTrot,
  EarListen,
  HaboobShelter,
  BurrowerStride,
  BurrowerForage,
  BeetleSkitter,
  BeetlePause,
  SkimmerLope,
  SkimmerAlert,
  ReptileBask,
  ReptileDart
};

namespace desert_detail {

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

inline void addThreeBoneLimb(SkeletonDef &d, std::array<V3, maxJoints> &world,
                             int parentJoint, int limbIndex, int side,
                             bool front, const std::array<V3, 3> &pts,
                             const std::array<float, 3> &radii,
                             const char *prefix) {
  constexpr std::array<Role, 3> roles{Role::Femur, Role::Tibia, Role::Foot};
  const std::array<const char *, 3> parts =
      front ? std::array<const char *, 3>{"shld", "knee", "hoof"}
            : std::array<const char *, 3>{"hip", "hock", "hoof"};
  LimbDef limb{};
  limb.count = 3;
  limb.side = uint8_t(side);
  limb.mirror = int8_t(limbIndex ^ 1);
  limb.restFoot = pts[2];
  limb.adhesionN = 0.f;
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

inline void addFourBoneLimb(SkeletonDef &d, std::array<V3, maxJoints> &world,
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

inline void addHexapodLimb(SkeletonDef &d, std::array<V3, maxJoints> &world,
                           int parentJoint, int limbIndex, int side,
                           const std::array<V3, 3> &pts,
                           const std::array<float, 3> &radii,
                           const char *prefix, float adhesionN = 10.f) {
  constexpr std::array<Role, 3> roles{Role::Femur, Role::Tibia, Role::Foot};
  constexpr std::array<const char *, 3> parts{"coxa", "tibi", "foot"};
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

struct DesertGroundSample {
  float height = 0.f;
  V3 normal{0, 1, 0};
  float sandMask = 1.f;
  bool onRock = false;
};
using DesertGroundQuery = std::function<DesertGroundSample(float, float)>;

} // namespace desert_detail

// ---------------------------------------------------------------------------
// 1. Erg Sand-Strider (DesertOryx) — 22 bones (within 16..22 budget), 4 limbs.
//    Slender pale-coat desert oryx (~1.72 m body, ~1.18 m shoulder, ~2.08 m to
//    swept ringed horn tips, -Z forward, hooves planted cleanly at y = 0).
// ---------------------------------------------------------------------------
inline SkeletonDef desertOryxDef() {
  SkeletonDef d{};
  d.species = "desert-oryx";
  d.mass = 138.f;
  d.bodyLength = 1.72f;
  d.standHeight = 1.06f;
  std::array<V3, maxJoints> w{};
  using desert_detail::addJointWorld;
  using desert_detail::addThreeBoneLimb;

  // Axial skeleton: spine, neck, head, swept ringed horns, flicking tail (0..9)
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 1.06f, 0.08f}, 0.22f);
  int pelvis = addJointWorld(d, w, "pelvis", root, Role::Pelvis, {0, 1.04f, 0.46f}, 0.21f);
  int spine = addJointWorld(d, w, "spine", root, Role::Spine, {0, 1.08f, -0.04f}, 0.22f);
  int chest = addJointWorld(d, w, "chest", spine, Role::Spine, {0, 1.12f, -0.34f}, 0.24f);
  int neck = addJointWorld(d, w, "neck", chest, Role::Neck, {0, 1.38f, -0.60f}, 0.13f);
  int head = addJointWorld(d, w, "head", neck, Role::Head, {0, 1.56f, -0.78f}, 0.12f);
  addJointWorld(d, w, "horn.L", head, Role::Head, {-0.075f, 1.94f, -0.36f}, 0.028f);
  addJointWorld(d, w, "horn.R", head, Role::Head, {0.075f, 1.94f, -0.36f}, 0.028f);
  int t0 = addJointWorld(d, w, "tail.root", pelvis, Role::Tail, {0, 1.02f, 0.66f}, 0.045f);
  addJointWorld(d, w, "tail.tip", t0, Role::Tail, {0, 0.60f, 0.75f}, 0.036f);

  // 4 slender articulated antelope legs with hoof IK (limbs 0..3, joints 10..21)
  const std::array<float, 3> fRad{0.075f, 0.042f, 0.038f};
  const std::array<float, 3> rRad{0.088f, 0.046f, 0.040f};
  addThreeBoneLimb(d, w, chest, 0, 0, true,
                   {V3{-0.145f, 0.85f, -0.37f}, V3{-0.132f, 0.47f, -0.23f},
                    V3{-0.125f, 0.00f, -0.37f}},
                   fRad, "FL");
  addThreeBoneLimb(d, w, chest, 1, 1, true,
                   {V3{0.145f, 0.85f, -0.37f}, V3{0.132f, 0.47f, -0.23f},
                    V3{0.125f, 0.00f, -0.37f}},
                   fRad, "FR");
  addThreeBoneLimb(d, w, pelvis, 2, 0, false,
                   {V3{-0.155f, 0.87f, 0.47f}, V3{-0.142f, 0.48f, 0.65f},
                    V3{-0.135f, 0.00f, 0.52f}},
                   rRad, "RL");
  addThreeBoneLimb(d, w, pelvis, 3, 1, false,
                   {V3{0.155f, 0.87f, 0.47f}, V3{0.142f, 0.48f, 0.65f},
                    V3{0.135f, 0.00f, 0.52f}},
                   rRad, "RR");
  return d;
}

// ---------------------------------------------------------------------------
// 2. Canyon Frilled Monitor (CanyonLizard) — 27 bones, 4 splayed limbs.
//    Sun-basking desert monitor (~1.24 m nose-to-whip-tail, pleated neck frill,
//    articulated throat bob, lateral S-wave spine/tail, splayed clawed feet).
// ---------------------------------------------------------------------------
inline SkeletonDef canyonLizardDef() {
  SkeletonDef d{};
  d.species = "canyon-lizard";
  d.mass = 4.2f;
  d.bodyLength = 1.24f;
  d.standHeight = 0.145f;
  std::array<V3, maxJoints> w{};
  using desert_detail::addFourBoneLimb;
  using desert_detail::addJointWorld;

  // Axial skeleton: torso, neck, frilled throat, head, 4-seg whip tail (0..10)
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.148f, -0.04f}, 0.078f);
  int pelvis = addJointWorld(d, w, "pelvis", root, Role::Pelvis, {0, 0.132f, 0.14f}, 0.070f);
  int spine = addJointWorld(d, w, "spine", root, Role::Spine, {0, 0.152f, -0.06f}, 0.078f);
  int chest = addJointWorld(d, w, "chest", spine, Role::Spine, {0, 0.156f, -0.22f}, 0.074f);
  int neck = addJointWorld(d, w, "neck", chest, Role::Neck, {0, 0.182f, -0.34f}, 0.058f);
  addJointWorld(d, w, "throat", neck, Role::Mantle, {0, 0.150f, -0.37f}, 0.064f);
  addJointWorld(d, w, "head", neck, Role::Head, {0, 0.198f, -0.46f}, 0.056f);
  int t1 = addJointWorld(d, w, "tail.1", pelvis, Role::Tail, {0, 0.105f, 0.30f}, 0.052f);
  int t2 = addJointWorld(d, w, "tail.2", t1, Role::Tail, {0, 0.074f, 0.48f}, 0.038f);
  int t3 = addJointWorld(d, w, "tail.3", t2, Role::Tail, {0, 0.046f, 0.65f}, 0.025f);
  addJointWorld(d, w, "tail.tip", t3, Role::Tail, {0, 0.024f, 0.80f}, 0.015f);

  // 4 splayed crawling reptile limbs (limbs 0..3, joints 11..26)
  const std::array<float, 4> rad{0.036f, 0.030f, 0.024f, 0.034f};
  addFourBoneLimb(d, w, chest, 0, 0, true,
                  {V3{-0.065f, 0.135f, -0.22f}, V3{-0.155f, 0.125f, -0.20f},
                   V3{-0.175f, 0.055f, -0.24f}, V3{-0.185f, 0.000f, -0.28f}},
                  rad, "FL", 18.f);
  addFourBoneLimb(d, w, chest, 1, 1, true,
                  {V3{0.065f, 0.135f, -0.22f}, V3{0.155f, 0.125f, -0.20f},
                   V3{0.175f, 0.055f, -0.24f}, V3{0.185f, 0.000f, -0.28f}},
                  rad, "FR", 18.f);
  addFourBoneLimb(d, w, pelvis, 2, 0, false,
                  {V3{-0.062f, 0.122f, 0.14f}, V3{-0.155f, 0.112f, 0.17f},
                   V3{-0.178f, 0.052f, 0.13f}, V3{-0.192f, 0.000f, 0.10f}},
                  rad, "RL", 18.f);
  addFourBoneLimb(d, w, pelvis, 3, 1, false,
                  {V3{0.062f, 0.122f, 0.14f}, V3{0.155f, 0.112f, 0.17f},
                   V3{0.178f, 0.052f, 0.13f}, V3{0.192f, 0.000f, 0.10f}},
                  rad, "RR", 18.f);
  return d;
}

// ---------------------------------------------------------------------------
// 3. Thermal Desert Raptor (DesertRaptor) — 23 bones, 2 talon limbs + 2x4 wings.
//    Red-tailed mesa hawk authored in crisp outstretched thermal-soaring bind
//    pose (~1.86 m span, slotted primary feather tips, fanned rufous tail).
// ---------------------------------------------------------------------------
inline SkeletonDef desertRaptorDef() {
  SkeletonDef d{};
  d.species = "desert-raptor";
  d.mass = 2.6f;
  d.bodyLength = 0.72f;
  d.standHeight = 0.24f;
  std::array<V3, maxJoints> w{};
  using desert_detail::addJointWorld;

  // Axial torso, neck, prey-scanning head, 3-way fanned brick-red tail (0..8)
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.24f, -0.02f}, 0.092f);
  int pelvis = addJointWorld(d, w, "pelvis", root, Role::Pelvis, {0, 0.23f, 0.12f}, 0.078f);
  int chest = addJointWorld(d, w, "chest", root, Role::Spine, {0, 0.26f, -0.14f}, 0.095f);
  int neck = addJointWorld(d, w, "neck", chest, Role::Neck, {0, 0.28f, -0.25f}, 0.055f);
  addJointWorld(d, w, "head", neck, Role::Head, {0, 0.30f, -0.35f}, 0.052f);
  int tBase = addJointWorld(d, w, "tail.base", pelvis, Role::Tail, {0, 0.23f, 0.22f}, 0.048f);
  addJointWorld(d, w, "tail.L", tBase, Role::Tail, {-0.10f, 0.23f, 0.42f}, 0.036f);
  addJointWorld(d, w, "tail.mid", tBase, Role::Tail, {0.00f, 0.235f, 0.45f}, 0.038f);
  addJointWorld(d, w, "tail.R", tBase, Role::Tail, {0.10f, 0.23f, 0.42f}, 0.036f);

  // Left Wing (9..12): outstretched cambered airfoil + slotted primary tips
  int lw0 = addJointWorld(d, w, "L.wing.shld", chest, Role::Wing, {-0.10f, 0.27f, -0.13f}, 0.055f);
  int lw1 = addJointWorld(d, w, "L.wing.elbw", lw0, Role::Wing, {-0.34f, 0.28f, -0.09f}, 0.052f);
  int lw2 = addJointWorld(d, w, "L.wing.wrst", lw1, Role::Wing, {-0.62f, 0.29f, -0.13f}, 0.044f);
  addJointWorld(d, w, "L.wing.prim", lw2, Role::Wing, {-0.92f, 0.31f, -0.08f}, 0.036f);

  // Right Wing (13..16): mirrored outstretched airfoil
  int rw0 = addJointWorld(d, w, "R.wing.shld", chest, Role::Wing, {0.10f, 0.27f, -0.13f}, 0.055f);
  int rw1 = addJointWorld(d, w, "R.wing.elbw", rw0, Role::Wing, {0.34f, 0.28f, -0.09f}, 0.052f);
  int rw2 = addJointWorld(d, w, "R.wing.wrst", rw1, Role::Wing, {0.62f, 0.29f, -0.13f}, 0.044f);
  addJointWorld(d, w, "R.wing.prim", rw2, Role::Wing, {0.92f, 0.31f, -0.08f}, 0.036f);

  // Left & Right Raptor Legs / Talons (limbs 0..1, joints 17..22)
  for (int side = 0; side < 2; ++side) {
    float s = side ? 1.f : -1.f;
    V3 hip{s * 0.058f, 0.185f, 0.06f};
    V3 knee{s * 0.060f, 0.095f, 0.09f};
    V3 foot{s * 0.062f, 0.000f, 0.05f};
    int j0 = addJointWorld(d, w, side ? "R.hip" : "L.hip", pelvis, Role::Femur, hip, 0.036f, side);
    int j1 = addJointWorld(d, w, side ? "R.knee" : "L.knee", j0, Role::Tibia, knee, 0.022f, side);
    int j2 = addJointWorld(d, w, side ? "R.talon" : "L.talon", j1, Role::Foot, foot, 0.028f, side);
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
// 4. Dune Kit-Fox (DuneFox) — 27 bones, 4 agile limbs + oversized cupped ears.
//    Nimble large-eared desert fox (~0.74 m body + 0.40 m tufted tail, 0.34 m
//    shoulder height, haboob hunker-down shelter behavior at haboob > 0.35).
// ---------------------------------------------------------------------------
inline SkeletonDef duneFoxDef() {
  SkeletonDef d{};
  d.species = "dune-fox";
  d.mass = 2.4f;
  d.bodyLength = 1.14f;
  d.standHeight = 0.34f;
  std::array<V3, maxJoints> w{};
  using desert_detail::addFourBoneLimb;
  using desert_detail::addJointWorld;

  // Axial skeleton + oversized cupped ears + 3-segment bushy tail (0..10)
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.340f, 0.02f}, 0.088f);
  int pelvis = addJointWorld(d, w, "pelvis", root, Role::Pelvis, {0, 0.335f, 0.19f}, 0.082f);
  int spine = addJointWorld(d, w, "spine", root, Role::Spine, {0, 0.348f, -0.02f}, 0.086f);
  int chest = addJointWorld(d, w, "chest", spine, Role::Spine, {0, 0.342f, -0.17f}, 0.088f);
  int neck = addJointWorld(d, w, "neck", chest, Role::Neck, {0, 0.408f, -0.27f}, 0.062f);
  int head = addJointWorld(d, w, "head", neck, Role::Head, {0, 0.458f, -0.36f}, 0.066f);
  addJointWorld(d, w, "ear.L", head, Role::Head, {-0.072f, 0.605f, -0.32f}, 0.048f);
  addJointWorld(d, w, "ear.R", head, Role::Head, {0.072f, 0.605f, -0.32f}, 0.048f);
  int t1 = addJointWorld(d, w, "tail.1", pelvis, Role::Tail, {0, 0.325f, 0.34f}, 0.054f);
  int t2 = addJointWorld(d, w, "tail.2", t1, Role::Tail, {0, 0.285f, 0.50f}, 0.052f);
  addJointWorld(d, w, "tail.tip", t2, Role::Tail, {0, 0.245f, 0.65f}, 0.036f);

  // 4 slender agile fox legs (limbs 0..3, joints 11..26)
  const std::array<float, 4> fRad{0.036f, 0.028f, 0.022f, 0.024f};
  const std::array<float, 4> rRad{0.044f, 0.032f, 0.024f, 0.024f};
  addFourBoneLimb(d, w, chest, 0, 0, true,
                  {V3{-0.066f, 0.275f, -0.175f}, V3{-0.062f, 0.185f, -0.120f},
                   V3{-0.058f, 0.088f, -0.175f}, V3{-0.056f, 0.000f, -0.195f}},
                  fRad, "FL");
  addFourBoneLimb(d, w, chest, 1, 1, true,
                  {V3{0.066f, 0.275f, -0.175f}, V3{0.062f, 0.185f, -0.120f},
                   V3{0.058f, 0.088f, -0.175f}, V3{0.056f, 0.000f, -0.195f}},
                  fRad, "FR");
  addFourBoneLimb(d, w, pelvis, 2, 0, false,
                  {V3{-0.072f, 0.285f, 0.195f}, V3{-0.066f, 0.190f, 0.245f},
                   V3{-0.062f, 0.095f, 0.305f}, V3{-0.060f, 0.000f, 0.232f}},
                  rRad, "RL");
  addFourBoneLimb(d, w, pelvis, 3, 1, false,
                  {V3{0.072f, 0.285f, 0.195f}, V3{0.066f, 0.190f, 0.245f},
                   V3{0.062f, 0.095f, 0.305f}, V3{0.060f, 0.000f, 0.232f}},
                  rRad, "RR");
  return d;
}

// ---------------------------------------------------------------------------
// 5. Armored Dune Burrower (Batch B cooked Tripo specimen — 0.95 m long,
//    0.52 m tall, -Z forward, bottom-center pivot). 24 joints, 4 limbs.
//    Joint positions measured directly from assets/desert/cooked/armored-dune-burrower.pbrbin.
// ---------------------------------------------------------------------------
inline SkeletonDef armoredDuneBurrowerDef() {
  SkeletonDef d{};
  d.species = "armored-dune-burrower";
  d.mass = 26.f;
  d.bodyLength = 0.95f;
  d.standHeight = 0.285f;
  std::array<V3, maxJoints> w{};
  using desert_detail::addFourBoneLimb;
  using desert_detail::addJointWorld;

  // Axial armored spine, digging snout, tapering scaly tail (indices 0..7)
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.285f, -0.010f}, 0.145f);
  int pelvis = addJointWorld(d, w, "pelvis", root, Role::Pelvis, {0, 0.275f, 0.145f}, 0.135f);
  int spine = addJointWorld(d, w, "spine", root, Role::Spine, {0, 0.305f, -0.035f}, 0.145f);
  int chest = addJointWorld(d, w, "chest", spine, Role::Spine, {0, 0.305f, -0.175f}, 0.140f);
  int neck = addJointWorld(d, w, "neck", chest, Role::Neck, {0, 0.360f, -0.315f}, 0.100f);
  addJointWorld(d, w, "head", neck, Role::Head, {0, 0.375f, -0.425f}, 0.085f);
  int t0 = addJointWorld(d, w, "tail.1", pelvis, Role::Tail, {0, 0.225f, 0.305f}, 0.065f);
  addJointWorld(d, w, "tail.tip", t0, Role::Tail, {0, 0.155f, 0.425f}, 0.040f);

  // 4 sturdy armored digging limbs (limbs 0..3, joints 8..23)
  const std::array<float, 4> fRad{0.062f, 0.050f, 0.040f, 0.042f};
  const std::array<float, 4> rRad{0.066f, 0.052f, 0.042f, 0.042f};
  addFourBoneLimb(d, w, chest, 0, 0, true,
                  {V3{-0.122f, 0.275f, -0.170f}, V3{-0.122f, 0.175f, -0.118f},
                   V3{-0.116f, 0.082f, -0.148f}, V3{-0.106f, 0.000f, -0.206f}},
                  fRad, "FL");
  addFourBoneLimb(d, w, chest, 1, 1, true,
                  {V3{0.122f, 0.275f, -0.170f}, V3{0.122f, 0.175f, -0.118f},
                   V3{0.116f, 0.082f, -0.148f}, V3{0.106f, 0.000f, -0.206f}},
                  fRad, "FR");
  addFourBoneLimb(d, w, pelvis, 2, 0, false,
                  {V3{-0.124f, 0.270f, 0.148f}, V3{-0.115f, 0.175f, 0.152f},
                   V3{-0.110f, 0.085f, 0.175f}, V3{-0.106f, 0.000f, 0.126f}},
                  rRad, "RL");
  addFourBoneLimb(d, w, pelvis, 3, 1, false,
                  {V3{0.124f, 0.270f, 0.148f}, V3{0.115f, 0.175f, 0.152f},
                   V3{0.110f, 0.085f, 0.175f}, V3{0.106f, 0.000f, 0.126f}},
                  rRad, "RR");
  return d;
}

// ---------------------------------------------------------------------------
// 6. Carapace Sand Beetle (Batch B cooked Tripo specimen — 0.14 m long,
//    0.065 m tall, -Z forward, bottom-center pivot). 26 joints, 6 limbs.
//    Joint positions measured directly from assets/desert/cooked/carapace-sand-beetle.pbrbin.
// ---------------------------------------------------------------------------
inline SkeletonDef carapaceSandBeetleDef() {
  SkeletonDef d{};
  d.species = "carapace-sand-beetle";
  d.mass = 0.09f;
  d.bodyLength = 0.14f;
  d.standHeight = 0.036f;
  std::array<V3, maxJoints> w{};
  using desert_detail::addHexapodLimb;
  using desert_detail::addJointWorld;

  // Carapace dome, pronotum, head, paired probing antennae (indices 0..7)
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.036f, 0.000f}, 0.026f);
  int abdomen = addJointWorld(d, w, "abdomen", root, Role::Pelvis, {0, 0.038f, 0.028f}, 0.028f);
  int pronotum = addJointWorld(d, w, "pronotum", root, Role::Spine, {0, 0.038f, -0.028f}, 0.025f);
  int head = addJointWorld(d, w, "head", pronotum, Role::Head, {0, 0.029f, -0.048f}, 0.016f);
  int la0 = addJointWorld(d, w, "L.ant.base", head, Role::Mantle, {-0.008f, 0.030f, -0.053f}, 0.006f);
  addJointWorld(d, w, "L.ant.tip", la0, Role::Mantle, {-0.018f, 0.033f, -0.067f}, 0.005f);
  int ra0 = addJointWorld(d, w, "R.ant.base", head, Role::Mantle, {0.008f, 0.030f, -0.053f}, 0.006f);
  addJointWorld(d, w, "R.ant.tip", ra0, Role::Mantle, {0.018f, 0.033f, -0.067f}, 0.005f);

  // 6 Hexapod Legs (limbs 0..5, joints 8..25)
  const std::array<float, 3> legRad{0.009f, 0.007f, 0.006f};
  addHexapodLimb(d, w, pronotum, 0, 0,
                 {V3{-0.020f, 0.024f, -0.032f}, V3{-0.023f, 0.013f, -0.046f},
                  V3{-0.022f, 0.000f, -0.061f}},
                 legRad, "FL", 10.f);
  addHexapodLimb(d, w, pronotum, 1, 1,
                 {V3{0.020f, 0.024f, -0.032f}, V3{0.023f, 0.013f, -0.046f},
                  V3{0.022f, 0.000f, -0.061f}},
                 legRad, "FR", 10.f);
  addHexapodLimb(d, w, root, 2, 0,
                 {V3{-0.024f, 0.024f, -0.002f}, V3{-0.036f, 0.013f, 0.001f},
                  V3{-0.041f, 0.000f, 0.014f}},
                 legRad, "ML", 10.f);
  addHexapodLimb(d, w, root, 3, 1,
                 {V3{0.024f, 0.024f, -0.002f}, V3{0.036f, 0.013f, 0.001f},
                  V3{0.041f, 0.000f, 0.014f}},
                 legRad, "MR", 10.f);
  addHexapodLimb(d, w, abdomen, 4, 0,
                 {V3{-0.022f, 0.024f, 0.030f}, V3{-0.025f, 0.013f, 0.050f},
                  V3{-0.025f, 0.000f, 0.067f}},
                 legRad, "RL", 10.f);
  addHexapodLimb(d, w, abdomen, 5, 1,
                 {V3{0.022f, 0.024f, 0.030f}, V3{0.025f, 0.013f, 0.050f},
                  V3{0.025f, 0.000f, 0.067f}},
                 legRad, "RR", 10.f);
  return d;
}

// ---------------------------------------------------------------------------
// 7. Dune Strider Skimmer (Batch B cooked Tripo specimen — 1.10 m tall,
//    1.13 m long, -Z forward, bottom-center pivot). 22 joints, 4 limbs.
//    Joint positions measured directly from assets/desert/cooked/dune-strider-skimmer.pbrbin.
// ---------------------------------------------------------------------------
inline SkeletonDef duneStriderSkimmerDef() {
  SkeletonDef d{};
  d.species = "dune-strider-skimmer";
  d.mass = 22.f;
  d.bodyLength = 1.13f;
  d.standHeight = 0.61f;
  std::array<V3, maxJoints> w{};
  using desert_detail::addJointWorld;
  using desert_detail::addThreeBoneLimb;

  // Axial skeleton, slender neck, alert cupped desert ears, dark-tipped tail (indices 0..9)
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.610f, 0.080f}, 0.115f);
  int pelvis = addJointWorld(d, w, "pelvis", root, Role::Pelvis, {0, 0.615f, 0.300f}, 0.112f);
  int spine = addJointWorld(d, w, "spine", root, Role::Spine, {0, 0.615f, 0.040f}, 0.112f);
  int chest = addJointWorld(d, w, "chest", spine, Role::Spine, {0, 0.610f, -0.150f}, 0.115f);
  int neck = addJointWorld(d, w, "neck", chest, Role::Neck, {0, 0.750f, -0.280f}, 0.075f);
  int head = addJointWorld(d, w, "head", neck, Role::Head, {0, 0.855f, -0.410f}, 0.070f);
  addJointWorld(d, w, "ear.L", head, Role::Head, {-0.115f, 0.985f, -0.280f}, 0.045f);
  addJointWorld(d, w, "ear.R", head, Role::Head, {0.115f, 0.985f, -0.280f}, 0.045f);
  int t0 = addJointWorld(d, w, "tail.root", pelvis, Role::Tail, {0, 0.585f, 0.435f}, 0.032f);
  addJointWorld(d, w, "tail.tip", t0, Role::Tail, {0, 0.355f, 0.530f}, 0.025f);

  // 4 slender long-limbed desert gazelle legs (3-bone chains matching DesertOryx:
  // shoulder/hip pivot stays anchored cleanly in torso; knee/hock sits in free
  // slender limb below brisket/rump for pinch-free articulation; joints 10..21).
  const std::array<float, 3> fRad{0.052f, 0.030f, 0.030f};
  const std::array<float, 3> rRad{0.062f, 0.034f, 0.032f};
  addThreeBoneLimb(d, w, chest, 0, 0, true,
                   {V3{-0.066f, 0.515f, -0.145f}, V3{-0.052f, 0.255f, -0.132f},
                    V3{-0.056f, 0.000f, -0.158f}},
                   fRad, "FL");
  addThreeBoneLimb(d, w, chest, 1, 1, true,
                   {V3{0.066f, 0.515f, -0.145f}, V3{0.052f, 0.255f, -0.132f},
                    V3{0.056f, 0.000f, -0.158f}},
                   fRad, "FR");
  addThreeBoneLimb(d, w, pelvis, 2, 0, false,
                   {V3{-0.074f, 0.525f, 0.345f}, V3{-0.062f, 0.275f, 0.415f},
                    V3{-0.073f, 0.000f, 0.378f}},
                   rRad, "RL");
  addThreeBoneLimb(d, w, pelvis, 3, 1, false,
                   {V3{0.074f, 0.525f, 0.345f}, V3{0.062f, 0.275f, 0.415f},
                    V3{0.073f, 0.000f, 0.378f}},
                   rRad, "RR");
  return d;
}

// ---------------------------------------------------------------------------
// 8. Sun-Crested Desert Reptile (Batch B cooked Tripo specimen — 0.62 m long,
//    0.23 m tall, -Z forward, bottom-center pivot). 26 joints, 4 splayed limbs.
//    Joint positions measured directly from assets/desert/cooked/sun-crested-desert-reptile.pbrbin.
// ---------------------------------------------------------------------------
inline SkeletonDef sunCrestedDesertReptileDef() {
  SkeletonDef d{};
  d.species = "sun-crested-desert-reptile";
  d.mass = 1.6f;
  d.bodyLength = 0.62f;
  d.standHeight = 0.115f;
  std::array<V3, maxJoints> w{};
  using desert_detail::addFourBoneLimb;
  using desert_detail::addJointWorld;

  // Axial crested torso, elevated basking head, 4-segment banded tail (indices 0..9)
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.115f, -0.065f}, 0.048f);
  int pelvis = addJointWorld(d, w, "pelvis", root, Role::Pelvis, {0, 0.105f, 0.025f}, 0.045f);
  int spine = addJointWorld(d, w, "spine", root, Role::Spine, {0, 0.120f, -0.075f}, 0.048f);
  int chest = addJointWorld(d, w, "chest", spine, Role::Spine, {0, 0.125f, -0.145f}, 0.046f);
  int neck = addJointWorld(d, w, "neck", chest, Role::Neck, {0, 0.150f, -0.205f}, 0.038f);
  addJointWorld(d, w, "head", neck, Role::Head, {0, 0.172f, -0.268f}, 0.036f);
  int t1 = addJointWorld(d, w, "tail.1", pelvis, Role::Tail, {0, 0.088f, 0.100f}, 0.032f);
  int t2 = addJointWorld(d, w, "tail.2", t1, Role::Tail, {0, 0.062f, 0.175f}, 0.024f);
  int t3 = addJointWorld(d, w, "tail.3", t2, Role::Tail, {0, 0.040f, 0.238f}, 0.017f);
  addJointWorld(d, w, "tail.tip", t3, Role::Tail, {0, 0.022f, 0.295f}, 0.011f);

  // 4 splayed clawed canyon-basking limbs (limbs 0..3, joints 10..25)
  const std::array<float, 4> rad{0.024f, 0.020f, 0.016f, 0.022f};
  addFourBoneLimb(d, w, chest, 0, 0, true,
                  {V3{-0.048f, 0.106f, -0.140f}, V3{-0.066f, 0.076f, -0.137f},
                   V3{-0.074f, 0.044f, -0.140f}, V3{-0.076f, 0.000f, -0.170f}},
                  rad, "FL", 18.f);
  addFourBoneLimb(d, w, chest, 1, 1, true,
                  {V3{0.048f, 0.106f, -0.140f}, V3{0.066f, 0.076f, -0.137f},
                   V3{0.074f, 0.044f, -0.140f}, V3{0.076f, 0.000f, -0.170f}},
                  rad, "FR", 18.f);
  addFourBoneLimb(d, w, pelvis, 2, 0, false,
                  {V3{-0.045f, 0.102f, 0.016f}, V3{-0.066f, 0.074f, 0.024f},
                   V3{-0.080f, 0.046f, 0.026f}, V3{-0.096f, 0.000f, 0.017f}},
                  rad, "RL", 18.f);
  addFourBoneLimb(d, w, pelvis, 3, 1, false,
                  {V3{0.045f, 0.102f, 0.016f}, V3{0.066f, 0.074f, 0.024f},
                   V3{0.080f, 0.046f, 0.026f}, V3{0.096f, 0.000f, 0.017f}},
                  rad, "RR", 18.f);
  return d;
}

inline const SkeletonDef &desertSkeletonDef(DesertRigKind kind) {
  static const std::array<SkeletonDef, size_t(DesertRigKind::Count)> defs{
      desertOryxDef(), canyonLizardDef(), desertRaptorDef(), duneFoxDef(),
      armoredDuneBurrowerDef(), carapaceSandBeetleDef(),
      duneStriderSkimmerDef(), sunCrestedDesertReptileDef()};
  return defs[size_t(kind)];
}

// ===========================================================================
// Drive 1: DesertOryxDrive (Erg Sand-Strider)
// 120 Hz deterministic quadruped herding stride/trot/graze along erg dune
// troughs & salt-pan rims, 4-leg FABRIK hoof ground-contact IK, swept-horn
// alert head scan, brisk tail flick, and subtle windward haboob brace.
// ===========================================================================
class DesertOryxDrive : public Drive {
  float phaseOffset_ = 0.f;
  float gaitCycle_ = 0.f;
  float grazeBlend_ = 0.f;
  float alertBlend_ = 0.f;
  float haboobBlend_ = 0.f;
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
    constexpr std::array<float, 4> walk{0.00f, 0.50f, 0.74f, 0.24f};
    return walk[size_t(limb)];
  }

public:
  explicit DesertOryxDrive(float phaseOffset = 0.f)
      : phaseOffset_(phaseOffset) {}

  void setTargets(float graze, float alert, float haboobIntensity,
                  float lookYaw, float lookPitch) {
    grazeBlend_ = std::clamp(graze, 0.f, 1.f);
    alertBlend_ = std::clamp(alert, 0.f, 1.f);
    haboobBlend_ = desert_detail::smoothstep(0.32f, 0.72f, haboobIntensity);
    lookYaw_ = std::clamp(lookYaw, -0.85f, 0.85f);
    lookPitch_ = std::clamp(lookPitch, -0.45f, 0.45f);
  }

  void initialize(const SkeletonDef &def, CreatureFrame &f,
                  const desert_detail::DesertGroundQuery &query,
                  V3 startPos = {0, 0, 0}, V3 facing = {0, 0, -1}) {
    f = CreatureFrame{};
    f.tick = 0;
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    auto gs = query(startPos.x, startPos.z);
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
    const auto bind = desert_detail::bindPositions(def);
    for (int i = 0; i < 4; ++i) {
      int footJ = def.limbs[size_t(i)].joints[def.limbs[size_t(i)].count - 1];
      V3 footRest = bind[size_t(footJ)];
      V3 worldEst = f.body.position + f.body.frame.toWorldDir(footRest);
      auto fg = query(worldEst.x, worldEst.z);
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
                 const desert_detail::DesertGroundQuery &query) {
    if (!ready_)
      initialize(def, f, query);
    const float dt = cliff_flight::dt;
    ++f.tick;
    f.behaviourClock += dt;

    constexpr float maxSpeed = 3.1f;
    V3 desiredV{intent.desiredVelocity.x, 0.f, intent.desiredVelocity.z};
    float desiredMag = length(desiredV);
    if (desiredMag > maxSpeed)
      desiredV = desiredV * (maxSpeed / desiredMag);
    if (grazeBlend_ > 0.55f && alertBlend_ < 0.35f)
      desiredV = desiredV * 0.14f;
    if (haboobBlend_ > 0.25f)
      desiredV = desiredV * (1.f - 0.72f * haboobBlend_);

    float alpha = 1.f - std::exp(-6.2f * dt);
    f.body.velocity.x += (desiredV.x - f.body.velocity.x) * alpha;
    f.body.velocity.z += (desiredV.z - f.body.velocity.z) * alpha;
    f.body.velocity.y = 0.f;

    V3 nextPos{f.body.position.x + f.body.velocity.x * dt, f.body.position.y,
               f.body.position.z + f.body.velocity.z * dt};
    float speed = std::hypot(f.body.velocity.x, f.body.velocity.z);
    bool trotting = speed > 1.45f;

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

    const auto bind = desert_detail::bindPositions(def);
    BodyFrame flatFrame{};
    flatFrame.up = {0, 1, 0};
    flatFrame.forward = newFlat;
    flatFrame.orthonormalize();

    float sumH = 0.f;
    V3 sumN{0, 0, 0};
    for (int i = 0; i < 4; ++i) {
      int footJ = def.limbs[size_t(i)].joints[def.limbs[size_t(i)].count - 1];
      V3 rest = bind[size_t(footJ)];
      V3 wPos = nextPos + flatFrame.toWorldDir({rest.x, 0.f, rest.z});
      auto fg = query(wPos.x, wPos.z);
      sumH += fg.height;
      sumN = sumN + fg.normal;
    }
    float meanFootH = 0.25f * sumH;
    V3 terrainN = safeUnit(sumN * 0.25f, {0, 1, 0});
    V3 targetUp = safeUnit(V3{0, 1, 0} * 0.48f + terrainN * 0.52f);
    float upAlpha = 1.f - std::exp(-9.5f * dt);
    f.body.surfaceUp = safeUnit(f.body.surfaceUp * (1.f - upAlpha) + targetUp * upAlpha);
    f.body.gravityUp = {0, 1, 0};

    float movingBlend = desert_detail::smoothstep(0.04f, 0.22f, speed);
    float strideFreq = trotting ? 2.05f : 1.38f;
    gaitCycle_ += dt * strideFreq * (0.55f + 0.72f * std::min(1.6f, speed / 1.25f)) * movingBlend;
    if (gaitCycle_ >= 1000.f)
      gaitCycle_ -= 1000.f;

    float bob = movingBlend * def.standHeight * (trotting ? 0.028f : 0.018f) *
                std::sin(gaitCycle_ * 4.f * cliff_flight::pi);
    float braceDrop = (intent.crouch * 0.14f + haboobBlend_ * 0.11f) * def.standHeight;
    f.body.position = {nextPos.x, meanFootH + bob - braceDrop, nextPos.z};
    f.body.facing = safeUnit(
        newFlat - f.body.surfaceUp * dot(newFlat, f.body.surfaceUp), {0, 0, -1});
    f.body.frame.up = f.body.surfaceUp;
    f.body.frame.forward = f.body.facing;
    f.body.frame.orthonormalize();

    f.behaviour = uint16_t(haboobBlend_ > 0.45f  ? DesertBehaviour::HaboobBrace
                           : trotting            ? DesertBehaviour::ErgTrot
                           : speed > 0.10f       ? DesertBehaviour::ErgStride
                           : alertBlend_ > 0.45f ? DesertBehaviour::AlertScan
                                                 : DesertBehaviour::ErgGraze);

    // Spine, regal neck, swept-horn head scan, and brisk desert tail flick
    const float t = f.behaviourClock + phaseOffset_;
    const float breath = std::sin(t * 2.05f);
    float swayYaw = movingBlend * 0.048f * std::sin(gaitCycle_ * 2.f * cliff_flight::pi);
    float graze = grazeBlend_ * (1.f - 0.85f * movingBlend) * (1.f - alertBlend_) * (1.f - haboobBlend_);
    float alert = alertBlend_ * (1.f - 0.6f * haboobBlend_);

    float neckPitch = -0.58f * graze - 0.26f * haboobBlend_ + 0.16f * alert +
                      0.032f * std::sin(t * 1.1f);
    float headPitch = -0.32f * graze - 0.16f * haboobBlend_ + 0.08f * alert +
                      lookPitch_ * 0.45f + 0.05f * std::sin(t * 2.6f) * graze;
    float headYaw = lookYaw_ * (0.45f + 0.55f * alert) +
                    0.18f * std::sin(t * 0.68f) * (1.f - 0.5f * graze) * (1.f - 0.7f * haboobBlend_);

    using desert_detail::quatEuler;
    Rotations local{};
    local[1] = quatEuler(0.015f * breath, -swayYaw * 0.55f, 0.f);                  // pelvis
    local[2] = quatEuler(-0.025f * graze, swayYaw, 0.02f * swayYaw);               // spine
    local[3] = quatEuler(-0.050f * graze + 0.014f * breath, swayYaw * 0.65f, 0.f); // chest
    local[4] = quatEuler(neckPitch, headYaw * 0.46f, 0.f);                         // neck
    local[5] = quatEuler(headPitch, headYaw * 0.54f, -headYaw * 0.08f);            // head
    local[6] = quatEuler(0.f, 0.f, 0.f);                                           // horn.L
    local[7] = quatEuler(0.f, 0.f, 0.f);                                           // horn.R

    // Brisk insect-swat tail flick + alert lift
    float flickGate = desert_detail::smoothstep(0.42f, 0.88f, std::sin(t * 0.72f));
    float tailWag = 0.42f * std::sin(t * 6.2f) * flickGate +
                    0.12f * movingBlend * std::sin(t * 3.0f);
    local[8] = quatEuler(0.10f + 0.22f * alert + 0.08f * movingBlend - 0.18f * haboobBlend_,
                         tailWag, 0.f);
    local[9] = quatEuler(0.10f + 0.14f * alert, tailWag * 1.48f, 0.f);

    forwardKinematics(def, f, local);

    // Erg slope-reach compliance so downhill planted hooves stay inside reach.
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
          extraDrop = std::max(extraDrop, d - limb.reach * 0.985f + 0.010f);
      }
      if (extraDrop > 0.f) {
        f.body.position.y -= std::min(extraDrop, def.standHeight * 0.24f);
        forwardKinematics(def, f, local);
      }
    }

    const float duty = trotting ? 0.56f : 0.68f;
    const float stepLift = trotting ? 0.16f : 0.12f;
    const float strideHorizon = trotting ? 0.13f : 0.15f;

    for (int i = 0; i < 4; ++i) {
      auto &ft = f.feet[size_t(i)];
      const auto &limb = def.limbs[size_t(i)];
      int footJ = limb.joints[limb.count - 1];
      V3 restFoot = bind[size_t(footJ)];
      V3 lead = f.body.velocity * (strideHorizon * movingBlend);
      float leadMag = length(lead);
      float maxLead = limb.reach * 0.22f;
      if (leadMag > maxLead)
        lead = lead * (maxLead / leadMag);
      V3 nominalWorld = f.body.position + flatFrame.toWorldDir({restFoot.x, 0.f, restFoot.z}) + lead;
      auto gNom = query(nominalWorld.x, nominalWorld.z);
      V3 idealFoot{nominalWorld.x, gNom.height, nominalWorld.z};

      float ph = std::fmod(gaitCycle_ + gaitOffset(i, trotting), 1.f);
      if (ph < 0.f)
        ph += 1.f;
      ft.phase = ph;

      bool shouldSwing = (movingBlend > 0.14f) && (ph >= duty);
      V3 hipNow = f.joint[size_t(limb.joints[0])];
      if (!shouldSwing && ft.state == FootPhase::Planted && movingBlend > 0.14f &&
          length(ft.contact - hipNow) > limb.reach * 0.96f)
        shouldSwing = true;
      float drift = length({ft.contact.x - idealFoot.x, 0.f, ft.contact.z - idealFoot.z});
      if (!shouldSwing && movingBlend <= 0.14f && drift > limb.reach * 0.16f) {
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
        auto gMid = query(interp.x, interp.z);
        footPos = {interp.x, std::max(interp.y, gMid.height) + arc, interp.z};
        ft.target = swingGoal_[size_t(i)];
        ft.targetNormal = swingGoalNormal_[size_t(i)];
        ft.swingT = swingU;
        ft.load = 0.f;
      } else {
        if (ft.state != FootPhase::Planted) {
          auto gLand = query(swingGoal_[size_t(i)].x, swingGoal_[size_t(i)].z);
          ft.contact = {swingGoal_[size_t(i)].x, gLand.height, swingGoal_[size_t(i)].z};
          ft.contactNormal = safeUnit(gLand.normal);
          ft.state = FootPhase::Planted;
          ft.swingT = 0.f;
          ++ft.contactSeq;
        } else {
          auto gPin = query(ft.contact.x, ft.contact.z);
          ft.contact.y = gPin.height;
          ft.contactNormal = safeUnit(gPin.normal);
        }
        ft.target = ft.contact;
        ft.targetNormal = ft.contactNormal;
        ft.load = 0.25f;
        footPos = ft.contact;
      }

      float s = (limb.side == 0) ? -1.f : 1.f;
      V3 poleLocal = (i < 2) ? V3{s * 0.08f, 0.15f, 0.98f}
                             : V3{s * 0.10f, 0.12f, 0.98f};
      desert_detail::solveLimbChain(def, bind, f, i, footPos, ft.contactNormal,
                                    poleLocal, f.body.frame, 2.35f);
    }
  }

  void step(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &world) override {
    auto query = [&](float x, float z) -> desert_detail::DesertGroundSample {
      float h = world.heightSource ? world.heightSource(x, z) : 0.f;
      constexpr float eps = 0.08f;
      float hx = world.heightSource
                     ? world.heightSource(x + eps, z) - world.heightSource(x - eps, z)
                     : 0.f;
      float hz = world.heightSource
                     ? world.heightSource(x, z + eps) - world.heightSource(x, z - eps)
                     : 0.f;
      return {h, safeUnit({-hx, 2.f * eps, -hz}), 1.f, false};
    };
    stepQuery(def, f, intent, query);
  }
};

// ===========================================================================
// Drive 2: CanyonLizardDrive (Canyon Frilled Monitor)
// 120 Hz deterministic sun-basking on sandstone boulders & rapid lateral
// S-wave spine/tail undulation scramble with splayed limb FABRIK IK and
// rhythmic throat-bob / pleated frill flare display.
// ===========================================================================
class CanyonLizardDrive : public Drive {
  float phaseOffset_ = 0.f;
  float gaitCycle_ = 0.f;
  float baskBlend_ = 0.f;
  float displayBlend_ = 0.f;
  float haboobBlend_ = 0.f;
  float lookYaw_ = 0.f;
  float throatBobVal_ = 0.f;
  std::array<V3, 4> swingStart_{};
  std::array<V3, 4> swingGoal_{};
  std::array<V3, 4> swingGoalNormal_{{V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}}};
  bool ready_ = false;

  static float gaitOffset(int limb) {
    // Classic diagonal reptilian sprawling trot: FL(0)+RR(3) vs FR(1)+RL(2)
    constexpr std::array<float, 4> p{0.00f, 0.50f, 0.50f, 0.00f};
    return p[size_t(limb)];
  }

public:
  explicit CanyonLizardDrive(float phaseOffset = 0.f)
      : phaseOffset_(phaseOffset) {}

  void setTargets(float bask, float display, float haboobIntensity,
                  float lookYaw) {
    baskBlend_ = std::clamp(bask, 0.f, 1.f);
    displayBlend_ = std::clamp(display, 0.f, 1.f);
    haboobBlend_ = desert_detail::smoothstep(0.32f, 0.72f, haboobIntensity);
    lookYaw_ = std::clamp(lookYaw, -0.95f, 0.95f);
  }

  float throatBobValue() const { return throatBobVal_; }

  void initialize(const SkeletonDef &def, CreatureFrame &f,
                  const desert_detail::DesertGroundQuery &query,
                  V3 startPos = {0, 0, 0}, V3 facing = {0, 0, -1}) {
    f = CreatureFrame{};
    f.tick = 0;
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    auto gs = query(startPos.x, startPos.z);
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
    const auto bind = desert_detail::bindPositions(def);
    for (int i = 0; i < 4; ++i) {
      V3 footRest = bind[size_t(def.limbs[size_t(i)].joints[3])];
      V3 worldEst = f.body.position + f.body.frame.toWorldDir(footRest);
      auto fg = query(worldEst.x, worldEst.z);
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
                 const desert_detail::DesertGroundQuery &query) {
    if (!ready_)
      initialize(def, f, query);
    const float dt = cliff_flight::dt;
    ++f.tick;
    f.behaviourClock += dt;

    constexpr float maxSpeed = 1.85f;
    V3 desiredV{intent.desiredVelocity.x, 0.f, intent.desiredVelocity.z};
    float desiredMag = length(desiredV);
    if (desiredMag > maxSpeed)
      desiredV = desiredV * (maxSpeed / desiredMag);
    if (baskBlend_ > 0.5f || haboobBlend_ > 0.4f)
      desiredV = desiredV * (1.f - 0.85f * std::max(baskBlend_, haboobBlend_));

    float alpha = 1.f - std::exp(-8.5f * dt);
    f.body.velocity.x += (desiredV.x - f.body.velocity.x) * alpha;
    f.body.velocity.z += (desiredV.z - f.body.velocity.z) * alpha;
    f.body.velocity.y = 0.f;

    V3 nextPos{f.body.position.x + f.body.velocity.x * dt, f.body.position.y,
               f.body.position.z + f.body.velocity.z * dt};
    float speed = std::hypot(f.body.velocity.x, f.body.velocity.z);

    V3 wantFacing = speed > 0.06f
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

    const auto bind = desert_detail::bindPositions(def);
    BodyFrame flatFrame{};
    flatFrame.up = {0, 1, 0};
    flatFrame.forward = newFlat;
    flatFrame.orthonormalize();

    float sumH = 0.f;
    V3 sumN{0, 0, 0};
    for (int i = 0; i < 4; ++i) {
      V3 rest = bind[size_t(def.limbs[size_t(i)].joints[3])];
      V3 wPos = nextPos + flatFrame.toWorldDir({rest.x, 0.f, rest.z});
      auto fg = query(wPos.x, wPos.z);
      sumH += fg.height;
      sumN = sumN + fg.normal;
    }
    float meanFootH = 0.25f * sumH;
    V3 terrainN = safeUnit(sumN * 0.25f, {0, 1, 0});
    V3 targetUp = safeUnit(V3{0, 1, 0} * 0.15f + terrainN * 0.85f);
    float upAlpha = 1.f - std::exp(-12.f * dt);
    f.body.surfaceUp = safeUnit(f.body.surfaceUp * (1.f - upAlpha) + targetUp * upAlpha);
    f.body.gravityUp = {0, 1, 0};

    float movingBlend = desert_detail::smoothstep(0.03f, 0.18f, speed);
    gaitCycle_ += dt * 3.15f * (0.55f + 0.80f * std::min(1.6f, speed / 0.85f)) * movingBlend;
    if (gaitCycle_ >= 1000.f)
      gaitCycle_ -= 1000.f;

    float t = f.behaviourClock + phaseOffset_;
    // Classic monitor push-up throat bob when basking/displaying on warm rock
    float bobCycle = std::max(0.f, std::sin(t * 5.2f)) * (0.35f + 0.65f * displayBlend_);
    float baskPushup = (1.f - movingBlend) * (0.015f + 0.022f * bobCycle) * (1.f - haboobBlend_);
    float crouchDrop = (haboobBlend_ * 0.048f + intent.crouch * 0.035f);
    f.body.position = {nextPos.x, meanFootH + baskPushup - crouchDrop, nextPos.z};
    f.body.facing = safeUnit(
        newFlat - f.body.surfaceUp * dot(newFlat, f.body.surfaceUp), {0, 0, -1});
    f.body.frame.up = f.body.surfaceUp;
    f.body.frame.forward = f.body.facing;
    f.body.frame.orthonormalize();

    f.behaviour = uint16_t(haboobBlend_ > 0.45f   ? DesertBehaviour::HaboobShelter
                           : speed > 0.10f        ? DesertBehaviour::DuneScramble
                           : displayBlend_ > 0.4f ? DesertBehaviour::ThroatDisplay
                                                  : DesertBehaviour::SunBask);

    // Strong traveling lateral S-wave spine & 4-segment whip-tail undulation!
    float wavePhase = gaitCycle_ * 2.f * cliff_flight::pi;
    float sAmp = 0.08f + 0.24f * movingBlend; // Gentle basking sway -> vigorous S-wave crawl
    float w0 = std::sin(wavePhase + t * 0.9f * (1.f - movingBlend));
    float w1 = std::sin(wavePhase - 0.72f + t * 0.9f * (1.f - movingBlend));
    float w2 = std::sin(wavePhase - 1.48f + t * 0.9f * (1.f - movingBlend));
    float w3 = std::sin(wavePhase - 2.25f + t * 0.9f * (1.f - movingBlend));
    float w4 = std::sin(wavePhase - 3.05f + t * 0.9f * (1.f - movingBlend));

    float throatBob = (0.14f + 0.34f * displayBlend_) * std::sin(t * 5.2f) * (1.f - haboobBlend_);
    throatBobVal_ = throatBob;
    float headLift = (0.18f + 0.16f * displayBlend_) * (1.f - haboobBlend_) + 0.08f * bobCycle;
    float headYaw = lookYaw_ * 0.55f + 0.18f * std::sin(t * 1.15f) * (1.f - movingBlend) - 0.35f * sAmp * w0;

    using desert_detail::quatEuler;
    Rotations local{};
    local[1] = quatEuler(-0.04f * baskPushup, -sAmp * 0.75f * w0, 0.f);               // pelvis
    local[2] = quatEuler(0.06f * headLift, sAmp * 0.95f * w0, 0.05f * sAmp * w0);     // spine
    local[3] = quatEuler(0.10f * headLift, sAmp * 0.75f * w0, 0.f);                   // chest
    local[4] = quatEuler(0.16f * headLift - 0.15f * haboobBlend_, headYaw * 0.45f, 0.f); // neck
    local[5] = quatEuler(-0.22f * displayBlend_ - std::abs(throatBob) * 0.45f,
                         0.08f * std::sin(t * 7.0f) * displayBlend_, 0.f);            // throat + frill
    local[6] = quatEuler(-0.08f * headLift + throatBob * 0.35f, headYaw * 0.55f, 0.f);// head

    // Traveling lateral S-wave along the 4-segment monitor whip tail
    local[7] = quatEuler(-0.05f, sAmp * 1.05f * w1, 0.f);  // tail.1
    local[8] = quatEuler(-0.04f, sAmp * 1.25f * w2, 0.f);  // tail.2
    local[9] = quatEuler(-0.02f, sAmp * 1.40f * w3, 0.f);  // tail.3
    local[10] = quatEuler(0.0f, sAmp * 1.55f * w4, 0.f);   // tail.tip

    forwardKinematics(def, f, local);

    // Keep tail tip softly skimming above terrain (never buried deep under slope)
    for (int tj = 7; tj <= 10; ++tj) {
      auto tg = query(f.joint[size_t(tj)].x, f.joint[size_t(tj)].z);
      float minY = tg.height + 0.015f;
      if (f.joint[size_t(tj)].y < minY)
        f.joint[size_t(tj)].y = minY;
    }

    const float duty = 0.58f;
    const float stepLift = 0.042f;
    const float strideHorizon = 0.095f;

    for (int i = 0; i < 4; ++i) {
      auto &ft = f.feet[size_t(i)];
      const auto &limb = def.limbs[size_t(i)];
      V3 restFoot = bind[size_t(limb.joints[3])];
      V3 lead = f.body.velocity * (strideHorizon * movingBlend);
      float leadMag = length(lead);
      float maxLead = limb.reach * 0.24f;
      if (leadMag > maxLead)
        lead = lead * (maxLead / leadMag);
      V3 nominalWorld = f.body.position + flatFrame.toWorldDir({restFoot.x, 0.f, restFoot.z}) + lead;
      auto gNom = query(nominalWorld.x, nominalWorld.z);
      V3 idealFoot{nominalWorld.x, gNom.height, nominalWorld.z};

      float ph = std::fmod(gaitCycle_ + gaitOffset(i), 1.f);
      if (ph < 0.f)
        ph += 1.f;
      ft.phase = ph;

      bool shouldSwing = (movingBlend > 0.14f) && (ph >= duty);
      V3 hipNow = f.joint[size_t(limb.joints[0])];
      if (!shouldSwing && ft.state == FootPhase::Planted && movingBlend > 0.14f &&
          length(ft.contact - hipNow) > limb.reach * 0.96f)
        shouldSwing = true;
      float drift = length({ft.contact.x - idealFoot.x, 0.f, ft.contact.z - idealFoot.z});
      if (!shouldSwing && movingBlend <= 0.14f && drift > limb.reach * 0.18f) {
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
        auto gMid = query(interp.x, interp.z);
        footPos = {interp.x, std::max(interp.y, gMid.height) + arc, interp.z};
        ft.target = swingGoal_[size_t(i)];
        ft.targetNormal = swingGoalNormal_[size_t(i)];
        ft.swingT = swingU;
        ft.load = 0.f;
      } else {
        if (ft.state != FootPhase::Planted) {
          auto gLand = query(swingGoal_[size_t(i)].x, swingGoal_[size_t(i)].z);
          ft.contact = {swingGoal_[size_t(i)].x, gLand.height, swingGoal_[size_t(i)].z};
          ft.contactNormal = safeUnit(gLand.normal);
          ft.state = FootPhase::Planted;
          ft.swingT = 0.f;
          ++ft.contactSeq;
        } else {
          auto gPin = query(ft.contact.x, ft.contact.z);
          ft.contact.y = gPin.height;
          ft.contactNormal = safeUnit(gPin.normal);
        }
        ft.target = ft.contact;
        ft.targetNormal = ft.contactNormal;
        ft.load = 0.25f;
        footPos = ft.contact;
      }

      // Splayed reptilian elbow/knee poles pointing strongly outward & slightly up
      float s = (limb.side == 0) ? -1.f : 1.f;
      V3 poleLocal = (i < 2) ? V3{s * 0.88f, 0.42f, 0.22f}
                             : V3{s * 0.88f, 0.42f, 0.28f};
      desert_detail::solveLimbChain(def, bind, f, i, footPos, ft.contactNormal,
                                    poleLocal, f.body.frame, 2.45f);
    }
  }

  void step(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &world) override {
    auto query = [&](float x, float z) -> desert_detail::DesertGroundSample {
      float h = world.heightSource ? world.heightSource(x, z) : 0.f;
      return {h, {0, 1, 0}, 1.f, false};
    };
    stepQuery(def, f, intent, query);
  }
};

// ===========================================================================
// Drive 3: DesertRaptorDrive (Thermal Desert Raptor)
// 120 Hz deterministic mesa thermal circling/banking with articulated 4-bone
// flapping/soaring wings, aeroelastic slotted primary tips, fanned rufous tail
// bank-rudder, prey-scanning head turn, plus optional perched boulder pose.
// ===========================================================================
class DesertRaptorDrive : public Drive {
  float phaseOffset_ = 0.f;
  float lookYaw_ = 0.f;
  float lookPitch_ = -0.22f;
  bool perched_ = false;

public:
  explicit DesertRaptorDrive(float phaseOffset = 0.f, bool perched = false)
      : phaseOffset_(phaseOffset), perched_(perched) {}

  void setPreyLook(float yaw, float pitch) {
    lookYaw_ = std::clamp(yaw, -1.05f, 1.05f);
    lookPitch_ = std::clamp(pitch, -0.65f, 0.45f);
  }

  void evaluateSoar(const SkeletonDef &def, CreatureFrame &f, float simTime,
                    float bankAngle, float thermalLift) {
    perched_ = false;
    ++f.tick;
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    f.body.position = {0, 0, 0};
    f.body.gravityUp = {0, 1, 0};
    f.body.surfaceUp = {0, 1, 0};
    f.body.facing = {0, 0, -1};
    f.body.frame.up = {0, 1, 0};
    f.body.frame.forward = {0, 0, -1};
    f.body.frame.orthonormalize();
    f.behaviourClock = simTime;

    const float t = simTime + phaseOffset_;
    // Alternating majestic dihedral thermal soaring & crisp 4-beat flapping bursts
    float cycle = std::fmod(std::abs(t * 0.16f), 1.f);
    float flapEnv = desert_detail::smoothstep(0.58f, 0.66f, cycle) *
                    (1.f - desert_detail::smoothstep(0.88f, 0.96f, cycle));
    float flapPhase = t * 7.4f;
    float soarFlex = std::sin(t * 1.45f) * 0.055f + 0.045f * thermalLift;
    float beat0 = flapEnv * std::sin(flapPhase);
    float beat1 = flapEnv * std::sin(flapPhase - 0.55f);
    float beat2 = flapEnv * std::sin(flapPhase - 1.15f);

    f.behaviour = uint16_t(flapEnv > 0.25f ? DesertBehaviour::ThermalFlap
                                           : DesertBehaviour::ThermalSoar);

    const float bank = std::clamp(bankAngle, -0.55f, 0.55f);
    // Prey-scanning head turn sweeps smoothly across desert floor below
    float scanYaw = lookYaw_ * 0.55f + 0.48f * std::sin(t * 1.25f) + 0.16f * std::sin(t * 2.7f);
    float scanPitch = lookPitch_ - 0.12f * std::abs(std::sin(t * 0.9f));

    using desert_detail::quatEuler;
    Rotations local{};
    local[0] = quatEuler(0.06f * beat0, 0.f, bank);                                 // root
    local[1] = quatEuler(-0.04f, -bank * 0.16f, -bank * 0.08f);                     // pelvis
    local[2] = quatEuler(0.04f * beat0, 0.f, 0.f);                                  // chest
    // Horizon-stabilized neck & sharp prey-scanning head swivel
    local[3] = quatEuler(-0.08f + scanPitch * 0.35f, scanYaw * 0.42f, -bank * 0.35f);
    local[4] = quatEuler(scanPitch * 0.65f, scanYaw * 0.58f, -bank * 0.48f);

    // Fanned red-tailed hawk tail rudder twists cleanly into the bank
    float fanSpread = 0.14f + 0.12f * std::abs(bank) + 0.08f * flapEnv;
    local[5] = quatEuler(-0.08f - 0.06f * beat0, -bank * 0.24f, -bank * 0.32f);     // tail.base
    local[6] = quatEuler(0.f, -fanSpread, 0.f);                                     // tail.L
    local[7] = quatEuler(-0.03f, 0.f, 0.f);                                         // tail.mid
    local[8] = quatEuler(0.f, fanSpread, 0.f);                                      // tail.R

    // 4-bone articulated Left & Right Wings (outstretched in bind pose!)
    // Dihedral upward tilt in thermal soar, powerful figure-8 wave in flap,
    // and upward aeroelastic flex at slotted primary feather tips!
    for (int side = 0; side < 2; ++side) {
      float s = side ? 1.f : -1.f; // -1 Left, +1 Right
      int base = side ? 13 : 9;
      float rollShld = s * (0.10f + soarFlex + 0.46f * beat0);
      float rollElbw = s * (0.04f + 0.36f * beat1);
      float rollWrst = s * (0.08f + 0.30f * beat2);
      float tipAeroUp = s * (0.20f + 0.12f * thermalLift + 0.18f * std::max(0.f, beat2));
      float sweepYaw = s * (-0.06f + 0.16f * beat0 * 0.5f);
      local[size_t(base + 0)] = quatEuler(0.08f * beat0, sweepYaw, rollShld);
      local[size_t(base + 1)] = quatEuler(-0.10f * beat1, s * 0.05f, rollElbw);
      local[size_t(base + 2)] = quatEuler(-0.06f * beat2, -s * 0.06f, rollWrst);
      local[size_t(base + 3)] = quatEuler(0.04f, -s * 0.04f, tipAeroUp);
    }

    // Tuck talons streamlined aft beneath tail during flight
    for (int side = 0; side < 2; ++side) {
      int legBase = side ? 20 : 17;
      local[size_t(legBase + 0)] = quatEuler(-1.18f, 0.f, 0.f);
      local[size_t(legBase + 1)] = quatEuler(0.45f, 0.f, 0.f);
      local[size_t(legBase + 2)] = quatEuler(0.32f, 0.f, 0.f);
    }

    forwardKinematics(def, f, local);
    for (int i = 0; i < 2; ++i) {
      auto &ft = f.feet[size_t(i)];
      int tipJ = def.limbs[size_t(i)].joints[2];
      ft.contact = ft.target = f.joint[size_t(tipJ)];
      ft.contactNormal = ft.targetNormal = {0, 1, 0};
      ft.state = FootPhase::Swinging;
      ft.load = 0.f;
      ft.surface = cliff_flight::SurfaceKind::None;
    }
  }

  void evaluatePerch(const SkeletonDef &def, CreatureFrame &f, float simTime) {
    perched_ = true;
    ++f.tick;
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    f.body.position = {0, 0, 0};
    f.body.gravityUp = {0, 1, 0};
    f.body.surfaceUp = {0, 1, 0};
    f.body.facing = {0, 0, -1};
    f.body.frame.up = {0, 1, 0};
    f.body.frame.forward = {0, 0, -1};
    f.body.frame.orthonormalize();
    f.behaviourClock = simTime;
    f.behaviour = uint16_t(DesertBehaviour::MesaPerch);

    const float t = simTime + phaseOffset_;
    float scanYaw = lookYaw_ * 0.6f + 0.42f * std::sin(t * 1.1f);
    float breath = std::sin(t * 2.4f);

    using desert_detail::quatEuler;
    Rotations local{};
    // Upright proud raptor posture on sandstone boulder/hoodoo perch
    local[0] = quatEuler(0.55f, 0.f, 0.f);
    local[1] = quatEuler(-0.18f, 0.f, 0.f);
    local[2] = quatEuler(0.10f + 0.02f * breath, 0.f, 0.f);
    local[3] = quatEuler(-0.35f, scanYaw * 0.45f, 0.f);
    local[4] = quatEuler(-0.22f + lookPitch_ * 0.4f, scanYaw * 0.55f, -scanYaw * 0.10f);
    local[5] = quatEuler(-0.32f, 0.f, 0.f);

    // Fold outstretched wings neatly against flanks
    for (int side = 0; side < 2; ++side) {
      float s = side ? 1.f : -1.f;
      int base = side ? 13 : 9;
      local[size_t(base + 0)] = quatEuler(-0.18f, s * 1.15f, -s * 0.92f);
      local[size_t(base + 1)] = quatEuler(0.08f, s * 0.35f, -s * 0.25f);
      local[size_t(base + 2)] = quatEuler(0.05f, s * 0.18f, -s * 0.10f);
      local[size_t(base + 3)] = quatEuler(0.0f, 0.f, 0.f);
    }

    forwardKinematics(def, f, local);
    const auto bind = desert_detail::bindPositions(def);
    for (int i = 0; i < 2; ++i) {
      V3 restFoot = bind[size_t(def.limbs[size_t(i)].joints[2])];
      V3 footTarget{restFoot.x, 0.f, restFoot.z};
      desert_detail::solveLimbChain(def, bind, f, i, footTarget, {0, 1, 0},
                                    {0, 0.2f, 0.95f}, f.body.frame, 2.2f);
      auto &ft = f.feet[size_t(i)];
      ft.contact = ft.target = footTarget;
      ft.contactNormal = ft.targetNormal = {0, 1, 0};
      ft.state = FootPhase::Planted;
      ft.load = 0.5f;
      ft.surface = cliff_flight::SurfaceKind::Ground;
    }
  }

  void step(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &) override {
    if (perched_)
      evaluatePerch(def, f, f.behaviourClock + cliff_flight::dt);
    else
      evaluateSoar(def, f, f.behaviourClock + cliff_flight::dt,
                   std::clamp(intent.desiredVelocity.x * 0.12f, -0.45f, 0.45f),
                   0.5f);
  }
};

// ===========================================================================
// Drive 4: DuneFoxDrive (Dune Kit-Fox)
// 120 Hz deterministic nimble leeward dune slip-face trot, independent
// oversized ear swivel listening, bushy tufted tail counterbalance, AND
// haboob hunker-down shelter behavior when haboobIntensity > 0.35!
// ===========================================================================
class DuneFoxDrive : public Drive {
  float phaseOffset_ = 0.f;
  float gaitCycle_ = 0.f;
  float alertBlend_ = 0.f;
  float haboobIntensity_ = 0.f;
  float shelterBlend_ = 0.f;
  float lookYaw_ = 0.f;
  float lookPitch_ = 0.f;
  std::array<V3, 4> swingStart_{};
  std::array<V3, 4> swingGoal_{};
  std::array<V3, 4> swingGoalNormal_{{V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}}};
  bool ready_ = false;

  static float gaitOffset(int limb) {
    // Nimble diagonal canid trot
    constexpr std::array<float, 4> p{0.00f, 0.50f, 0.50f, 0.00f};
    return p[size_t(limb)];
  }

public:
  explicit DuneFoxDrive(float phaseOffset = 0.f)
      : phaseOffset_(phaseOffset) {}

  void setTargets(float alert, float haboobIntensity, float lookYaw,
                  float lookPitch) {
    alertBlend_ = std::clamp(alert, 0.f, 1.f);
    haboobIntensity_ = std::clamp(haboobIntensity, 0.f, 1.f);
    lookYaw_ = std::clamp(lookYaw, -1.05f, 1.05f);
    lookPitch_ = std::clamp(lookPitch, -0.45f, 0.45f);
  }

  float shelterAmount() const { return shelterBlend_; }
  bool isSheltering() const { return haboobIntensity_ > 0.35f && shelterBlend_ > 0.35f; }

  void initialize(const SkeletonDef &def, CreatureFrame &f,
                  const desert_detail::DesertGroundQuery &query,
                  V3 startPos = {0, 0, 0}, V3 facing = {0, 0, -1}) {
    f = CreatureFrame{};
    f.tick = 0;
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    auto gs = query(startPos.x, startPos.z);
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
    shelterBlend_ = haboobIntensity_ > 0.35f ? 1.f : 0.f;

    Rotations local{};
    forwardKinematics(def, f, local);
    const auto bind = desert_detail::bindPositions(def);
    for (int i = 0; i < 4; ++i) {
      V3 footRest = bind[size_t(def.limbs[size_t(i)].joints[3])];
      V3 worldEst = f.body.position + f.body.frame.toWorldDir(footRest);
      auto fg = query(worldEst.x, worldEst.z);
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
                 const desert_detail::DesertGroundQuery &query) {
    if (!ready_)
      initialize(def, f, query);
    const float dt = cliff_flight::dt;
    ++f.tick;
    f.behaviourClock += dt;

    // Haboob shelter trigger strictly activates when haboobIntensity > 0.35!
    float wantShelter =
        haboobIntensity_ > 0.35f
            ? desert_detail::smoothstep(0.35f, 0.58f, haboobIntensity_)
            : 0.f;
    float sAlpha = 1.f - std::exp(-5.0f * dt);
    shelterBlend_ += (wantShelter - shelterBlend_) * sAlpha;

    constexpr float maxSpeed = 2.55f;
    V3 desiredV{intent.desiredVelocity.x, 0.f, intent.desiredVelocity.z};
    float desiredMag = length(desiredV);
    if (desiredMag > maxSpeed)
      desiredV = desiredV * (maxSpeed / desiredMag);
    // Hunkered fox stops trotting and curls tightly down in dune lee!
    desiredV = desiredV * std::max(0.f, 1.f - shelterBlend_ * 1.35f);

    float alpha = 1.f - std::exp(-7.5f * dt);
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
    float stepTurn = std::clamp(std::atan2(crossY, dotF), -4.2f * dt, 4.2f * dt);
    float ct = std::cos(stepTurn), st = std::sin(stepTurn);
    V3 newFlat = safeUnit({curFlat.x * ct + curFlat.z * st, 0.f,
                           -curFlat.x * st + curFlat.z * ct},
                          {0, 0, -1});

    const auto bind = desert_detail::bindPositions(def);
    BodyFrame flatFrame{};
    flatFrame.up = {0, 1, 0};
    flatFrame.forward = newFlat;
    flatFrame.orthonormalize();

    float sumH = 0.f;
    V3 sumN{0, 0, 0};
    for (int i = 0; i < 4; ++i) {
      V3 rest = bind[size_t(def.limbs[size_t(i)].joints[3])];
      V3 wPos = nextPos + flatFrame.toWorldDir({rest.x, 0.f, rest.z});
      auto fg = query(wPos.x, wPos.z);
      sumH += fg.height;
      sumN = sumN + fg.normal;
    }
    float meanFootH = 0.25f * sumH;
    V3 terrainN = safeUnit(sumN * 0.25f, {0, 1, 0});
    V3 targetUp = safeUnit(V3{0, 1, 0} * 0.35f + terrainN * 0.65f);
    float upAlpha = 1.f - std::exp(-10.5f * dt);
    f.body.surfaceUp = safeUnit(f.body.surfaceUp * (1.f - upAlpha) + targetUp * upAlpha);
    f.body.gravityUp = {0, 1, 0};

    float movingBlend = desert_detail::smoothstep(0.04f, 0.20f, speed);
    gaitCycle_ += dt * 3.10f * (0.55f + 0.85f * std::min(1.6f, speed / 1.15f)) * movingBlend;
    if (gaitCycle_ >= 1000.f)
      gaitCycle_ -= 1000.f;

    float bob = movingBlend * def.standHeight * 0.036f *
                std::sin(gaitCycle_ * 4.f * cliff_flight::pi);
    // Low sand-hugging hunker drop during haboob shelter!
    float hunkerDrop = shelterBlend_ * 0.145f + intent.crouch * 0.06f;
    f.body.position = {nextPos.x, meanFootH + bob - hunkerDrop, nextPos.z};
    f.body.facing = safeUnit(
        newFlat - f.body.surfaceUp * dot(newFlat, f.body.surfaceUp), {0, 0, -1});
    f.body.frame.up = f.body.surfaceUp;
    f.body.frame.forward = f.body.facing;
    f.body.frame.orthonormalize();

    f.behaviour = uint16_t(shelterBlend_ > 0.35f ? DesertBehaviour::HaboobShelter
                           : speed > 0.12f       ? DesertBehaviour::DuneTrot
                                                 : DesertBehaviour::EarListen);

    const float t = f.behaviourClock + phaseOffset_;
    const float breath = std::sin(t * 2.8f);
    float trotWave = movingBlend * std::sin(gaitCycle_ * 2.f * cliff_flight::pi);
    float sh = shelterBlend_;

    // Listening head scan when calm; curled low tuck during haboob shelter
    float headYaw = (lookYaw_ * (0.45f + 0.55f * alertBlend_) +
                     0.26f * std::sin(t * 1.35f)) * (1.f - 0.85f * sh) +
                    0.55f * sh;
    float headPitch = lookPitch_ * 0.45f * (1.f - sh) - 0.42f * sh;

    using desert_detail::quatEuler;
    Rotations local{};
    // Curl spine laterally & downward during haboob hunker-down
    local[1] = quatEuler(-0.18f * sh + 0.02f * breath, -0.22f * sh - 0.07f * trotWave, 0.f);
    local[2] = quatEuler(-0.14f * sh, 0.24f * sh + 0.08f * trotWave, 0.04f * trotWave);
    local[3] = quatEuler(-0.16f * sh + 0.02f * breath, 0.26f * sh + 0.05f * trotWave, 0.f);
    local[4] = quatEuler(-0.24f * sh + 0.06f * alertBlend_, headYaw * 0.45f, 0.f);
    local[5] = quatEuler(headPitch, headYaw * 0.55f, -headYaw * 0.12f * (1.f - sh));

    // Oversized triangular kit-fox ears: independent alert radar swivel when calm,
    // pinned tightly back & flat against blowing sand during haboob shelter!
    float earSwivelL = (0.30f * std::sin(t * 2.1f) + 0.22f * lookYaw_) * (1.f - sh);
    float earSwivelR = (0.30f * std::sin(t * 2.5f + 1.3f) + 0.22f * lookYaw_) * (1.f - sh);
    float earFlattenPitch = -0.88f * sh + 0.14f * alertBlend_ * (1.f - sh);
    local[6] = quatEuler(earFlattenPitch, earSwivelL - 0.25f * sh, 0.42f * sh - 0.08f * alertBlend_);
    local[7] = quatEuler(earFlattenPitch, earSwivelR + 0.25f * sh, -0.42f * sh + 0.08f * alertBlend_);

    // Bushy tufted tail: dynamic level counterbalance during trot, wrapped snugly
    // around flank/nose during haboob hunker-down!
    float tailSway = (0.28f * trotWave + 0.12f * std::sin(t * 2.3f)) * (1.f - sh);
    local[8] = quatEuler(0.18f * movingBlend - 0.26f * sh, tailSway + 0.82f * sh, 0.f);
    local[9] = quatEuler(0.10f * movingBlend - 0.14f * sh, tailSway * 1.25f + 0.78f * sh, 0.f);
    local[10] = quatEuler(0.06f * movingBlend, tailSway * 1.45f + 0.65f * sh, 0.f);

    forwardKinematics(def, f, local);

    const float duty = 0.56f;
    const float stepLift = 0.078f;
    const float strideHorizon = 0.14f;

    for (int i = 0; i < 4; ++i) {
      auto &ft = f.feet[size_t(i)];
      const auto &limb = def.limbs[size_t(i)];
      V3 restFoot = bind[size_t(limb.joints[3])];
      // Slight inward paw tuck when hunkered down in sandstorm
      V3 restAdj{restFoot.x * (1.f - 0.15f * sh), 0.f,
                 restFoot.z * (1.f - 0.18f * sh)};
      V3 lead = f.body.velocity * (strideHorizon * movingBlend);
      float leadMag = length(lead);
      float maxLead = limb.reach * 0.22f;
      if (leadMag > maxLead)
        lead = lead * (maxLead / leadMag);
      V3 nominalWorld = f.body.position + flatFrame.toWorldDir(restAdj) + lead;
      auto gNom = query(nominalWorld.x, nominalWorld.z);
      V3 idealFoot{nominalWorld.x, gNom.height, nominalWorld.z};

      float ph = std::fmod(gaitCycle_ + gaitOffset(i), 1.f);
      if (ph < 0.f)
        ph += 1.f;
      ft.phase = ph;

      bool shouldSwing = (movingBlend > 0.14f) && (ph >= duty) && (sh < 0.35f);
      V3 hipNow = f.joint[size_t(limb.joints[0])];
      if (!shouldSwing && ft.state == FootPhase::Planted && movingBlend > 0.14f &&
          sh < 0.35f && length(ft.contact - hipNow) > limb.reach * 0.96f)
        shouldSwing = true;
      float drift = length({ft.contact.x - idealFoot.x, 0.f, ft.contact.z - idealFoot.z});
      if (!shouldSwing && (movingBlend <= 0.14f || sh >= 0.35f) && drift > limb.reach * 0.14f) {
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
        auto gMid = query(interp.x, interp.z);
        footPos = {interp.x, std::max(interp.y, gMid.height) + arc, interp.z};
        ft.target = swingGoal_[size_t(i)];
        ft.targetNormal = swingGoalNormal_[size_t(i)];
        ft.swingT = swingU;
        ft.load = 0.f;
      } else {
        if (ft.state != FootPhase::Planted) {
          auto gLand = query(swingGoal_[size_t(i)].x, swingGoal_[size_t(i)].z);
          ft.contact = {swingGoal_[size_t(i)].x, gLand.height, swingGoal_[size_t(i)].z};
          ft.contactNormal = safeUnit(gLand.normal);
          ft.state = FootPhase::Planted;
          ft.swingT = 0.f;
          ++ft.contactSeq;
        } else {
          auto gPin = query(ft.contact.x, ft.contact.z);
          ft.contact.y = gPin.height;
          ft.contactNormal = safeUnit(gPin.normal);
        }
        ft.target = ft.contact;
        ft.targetNormal = ft.contactNormal;
        ft.load = 0.25f;
        footPos = ft.contact;
      }

      float s = (limb.side == 0) ? -1.f : 1.f;
      V3 poleLocal = (i < 2) ? V3{s * 0.14f, 0.18f, 0.96f}
                             : V3{s * 0.14f, 0.15f, 0.96f};
      desert_detail::solveLimbChain(def, bind, f, i, footPos, ft.contactNormal,
                                    poleLocal, f.body.frame, 2.55f);
    }
  }

  void step(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &world) override {
    auto query = [&](float x, float z) -> desert_detail::DesertGroundSample {
      float h = world.heightSource ? world.heightSource(x, z) : 0.f;
      return {h, {0, 1, 0}, 1.f, false};
    };
    stepQuery(def, f, intent, query);
  }
};

// ===========================================================================
// Drive 5: ArmoredDuneBurrowerDrive (Batch B cooked Tripo quadruped)
// Grounded 4-beat quadruped stride across erg sand banks & talus aprons,
// slight armored-spine lateral flex, tail counterbalance, and periodic
// sand-bank forage pauses where the snout dips to root in sand.
// ===========================================================================
class ArmoredDuneBurrowerDrive : public Drive {
  float phaseOffset_ = 0.f;
  float gaitCycle_ = 0.f;
  float forageBlend_ = 0.f;
  float haboobBlend_ = 0.f;
  float lookYaw_ = 0.f;
  std::array<V3, 4> swingStart_{};
  std::array<V3, 4> swingGoal_{};
  std::array<V3, 4> swingGoalNormal_{{V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}}};
  bool ready_ = false;

  static float gaitOffset(int limb) {
    // Grounded 4-beat quadruped lateral walk: FL(0), RR(3), FR(1), RL(2)
    constexpr std::array<float, 4> p{0.00f, 0.50f, 0.74f, 0.24f};
    return p[size_t(limb)];
  }

public:
  explicit ArmoredDuneBurrowerDrive(float phaseOffset = 0.f)
      : phaseOffset_(phaseOffset) {}

  void setTargets(float forage, float haboobIntensity, float lookYaw) {
    forageBlend_ = std::clamp(forage, 0.f, 1.f);
    haboobBlend_ = desert_detail::smoothstep(0.32f, 0.72f, haboobIntensity);
    lookYaw_ = std::clamp(lookYaw, -0.65f, 0.65f);
  }

  void initialize(const SkeletonDef &def, CreatureFrame &f,
                  const desert_detail::DesertGroundQuery &query,
                  V3 startPos = {0, 0, 0}, V3 facing = {0, 0, -1}) {
    f = CreatureFrame{};
    f.tick = 0;
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    auto gs = query(startPos.x, startPos.z);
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
    const auto bind = desert_detail::bindPositions(def);
    for (int i = 0; i < 4; ++i) {
      int footJ = def.limbs[size_t(i)].joints[def.limbs[size_t(i)].count - 1];
      V3 footRest = bind[size_t(footJ)];
      V3 worldEst = f.body.position + f.body.frame.toWorldDir(footRest);
      auto fg = query(worldEst.x, worldEst.z);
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
                 const desert_detail::DesertGroundQuery &query) {
    if (!ready_)
      initialize(def, f, query);
    const float dt = cliff_flight::dt;
    ++f.tick;
    f.behaviourClock += dt;

    constexpr float maxSpeed = 1.15f;
    V3 desiredV{intent.desiredVelocity.x, 0.f, intent.desiredVelocity.z};
    float desiredMag = length(desiredV);
    if (desiredMag > maxSpeed)
      desiredV = desiredV * (maxSpeed / desiredMag);
    if (forageBlend_ > 0.45f)
      desiredV = desiredV * (1.f - 0.85f * forageBlend_);
    if (haboobBlend_ > 0.25f)
      desiredV = desiredV * (1.f - 0.82f * haboobBlend_);

    float alpha = 1.f - std::exp(-7.5f * dt);
    f.body.velocity.x += (desiredV.x - f.body.velocity.x) * alpha;
    f.body.velocity.z += (desiredV.z - f.body.velocity.z) * alpha;
    f.body.velocity.y = 0.f;

    V3 nextPos{f.body.position.x + f.body.velocity.x * dt, f.body.position.y,
               f.body.position.z + f.body.velocity.z * dt};
    float speed = std::hypot(f.body.velocity.x, f.body.velocity.z);

    V3 wantFacing = speed > 0.05f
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

    const auto bind = desert_detail::bindPositions(def);
    BodyFrame flatFrame{};
    flatFrame.up = {0, 1, 0};
    flatFrame.forward = newFlat;
    flatFrame.orthonormalize();

    float sumH = 0.f;
    V3 sumN{0, 0, 0};
    for (int i = 0; i < 4; ++i) {
      int footJ = def.limbs[size_t(i)].joints[def.limbs[size_t(i)].count - 1];
      V3 rest = bind[size_t(footJ)];
      V3 wPos = nextPos + flatFrame.toWorldDir({rest.x, 0.f, rest.z});
      auto fg = query(wPos.x, wPos.z);
      sumH += fg.height;
      sumN = sumN + fg.normal;
    }
    float meanFootH = 0.25f * sumH;
    V3 terrainN = safeUnit(sumN * 0.25f, {0, 1, 0});
    V3 targetUp = safeUnit(V3{0, 1, 0} * 0.30f + terrainN * 0.70f);
    float upAlpha = 1.f - std::exp(-10.f * dt);
    f.body.surfaceUp = safeUnit(f.body.surfaceUp * (1.f - upAlpha) + targetUp * upAlpha);
    f.body.gravityUp = {0, 1, 0};

    float movingBlend = desert_detail::smoothstep(0.03f, 0.16f, speed);
    float strideFreq = 1.65f;
    gaitCycle_ += dt * strideFreq * (0.55f + 0.75f * std::min(1.5f, speed / 0.65f)) * movingBlend;
    if (gaitCycle_ >= 1000.f)
      gaitCycle_ -= 1000.f;

    float bob = movingBlend * def.standHeight * 0.025f *
                std::sin(gaitCycle_ * 4.f * cliff_flight::pi);
    float crouchDrop = (forageBlend_ * 0.10f + haboobBlend_ * 0.18f) * def.standHeight;
    f.body.position = {nextPos.x, meanFootH + bob - crouchDrop, nextPos.z};
    f.body.facing = safeUnit(
        newFlat - f.body.surfaceUp * dot(newFlat, f.body.surfaceUp), {0, 0, -1});
    f.body.frame.up = f.body.surfaceUp;
    f.body.frame.forward = f.body.facing;
    f.body.frame.orthonormalize();

    f.behaviour = uint16_t(haboobBlend_ > 0.45f  ? DesertBehaviour::HaboobShelter
                           : speed > 0.08f       ? DesertBehaviour::BurrowerStride
                                                 : DesertBehaviour::BurrowerForage);

    const float t = f.behaviourClock + phaseOffset_;
    float breath = std::sin(t * 2.1f);
    float spineYaw = movingBlend * 0.068f * std::sin(gaitCycle_ * 2.f * cliff_flight::pi);
    float forage = forageBlend_ * (1.f - 0.8f * movingBlend) * (1.f - haboobBlend_);
    float rootDip = -0.26f * forage - 0.18f * haboobBlend_ +
                    0.055f * forage * std::sin(t * 4.4f);
    float snoutYaw = lookYaw_ * 0.55f + 0.16f * forage * std::sin(t * 2.3f);

    using desert_detail::quatEuler;
    Rotations local{};
    local[1] = quatEuler(0.014f * breath - 0.04f * haboobBlend_, -spineYaw * 0.55f, 0.f);
    local[2] = quatEuler(-0.045f * forage + 0.012f * breath, spineYaw, spineYaw * 0.12f);
    local[3] = quatEuler(-0.065f * forage, spineYaw * 0.65f, 0.f);
    local[4] = quatEuler(rootDip * 0.55f, snoutYaw * 0.45f, 0.f);
    local[5] = quatEuler(rootDip * 0.65f, snoutYaw * 0.55f, 0.f);
    float tailSway = -spineYaw * 1.45f + 0.08f * std::sin(t * 1.8f);
    local[6] = quatEuler(-0.06f * haboobBlend_ + 0.04f * movingBlend, tailSway * 0.65f, 0.f);
    local[7] = quatEuler(0.05f * movingBlend, tailSway * 0.95f, 0.f);

    forwardKinematics(def, f, local);

    // Slope reach compliance so downhill paws remain inside limb reach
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
          extraDrop = std::max(extraDrop, d - limb.reach * 0.98f + 0.006f);
      }
      if (extraDrop > 0.f) {
        f.body.position.y -= std::min(extraDrop, def.standHeight * 0.22f);
        forwardKinematics(def, f, local);
      }
    }

    constexpr float duty = 0.68f;
    constexpr float stepLift = 0.052f;
    constexpr float strideHorizon = 0.14f;

    for (int i = 0; i < 4; ++i) {
      auto &ft = f.feet[size_t(i)];
      const auto &limb = def.limbs[size_t(i)];
      int footJ = limb.joints[limb.count - 1];
      V3 restFoot = bind[size_t(footJ)];
      V3 lead = f.body.velocity * (strideHorizon * movingBlend);
      float leadMag = length(lead);
      float maxLead = limb.reach * 0.21f;
      if (leadMag > maxLead)
        lead = lead * (maxLead / leadMag);
      V3 nominalWorld = f.body.position + flatFrame.toWorldDir({restFoot.x, 0.f, restFoot.z}) + lead;
      auto gNom = query(nominalWorld.x, nominalWorld.z);
      V3 idealFoot{nominalWorld.x, gNom.height, nominalWorld.z};

      float ph = std::fmod(gaitCycle_ + gaitOffset(i), 1.f);
      if (ph < 0.f)
        ph += 1.f;
      ft.phase = ph;

      bool shouldSwing = (movingBlend > 0.14f) && (ph >= duty);
      V3 hipNow = f.joint[size_t(limb.joints[0])];
      if (!shouldSwing && ft.state == FootPhase::Planted && movingBlend > 0.14f &&
          length(ft.contact - hipNow) > limb.reach * 0.95f)
        shouldSwing = true;
      float drift = length({ft.contact.x - idealFoot.x, 0.f, ft.contact.z - idealFoot.z});
      if (!shouldSwing && movingBlend <= 0.14f && drift > limb.reach * 0.16f) {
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
        auto gMid = query(interp.x, interp.z);
        footPos = {interp.x, std::max(interp.y, gMid.height) + arc, interp.z};
        ft.target = swingGoal_[size_t(i)];
        ft.targetNormal = swingGoalNormal_[size_t(i)];
        ft.swingT = swingU;
        ft.load = 0.f;
      } else {
        if (ft.state != FootPhase::Planted) {
          auto gLand = query(swingGoal_[size_t(i)].x, swingGoal_[size_t(i)].z);
          ft.contact = {swingGoal_[size_t(i)].x, gLand.height, swingGoal_[size_t(i)].z};
          ft.contactNormal = safeUnit(gLand.normal);
          ft.state = FootPhase::Planted;
          ft.swingT = 0.f;
          ++ft.contactSeq;
        } else {
          auto gPin = query(ft.contact.x, ft.contact.z);
          ft.contact.y = gPin.height;
          ft.contactNormal = safeUnit(gPin.normal);
        }
        // Periodic subtle front-right paw sand-scratch during forage pause
        if (forage > 0.55f && i == 1) {
          float digGate = desert_detail::smoothstep(0.55f, 0.85f, std::sin(t * 1.15f));
          if (digGate > 0.05f) {
            float scratch = std::sin(t * 9.5f);
            float lift = std::max(0.f, scratch) * 0.022f * digGate;
            V3 fwdPush = flatFrame.forward * (0.025f * std::cos(t * 9.5f) * digGate);
            V3 probe = ft.contact + fwdPush;
            auto gP = query(probe.x, probe.z);
            footPos = {probe.x, gP.height + lift, probe.z};
          }
        }
        ft.target = ft.contact;
        ft.targetNormal = ft.contactNormal;
        ft.load = 0.25f;
      }

      float s = (limb.side == 0) ? -1.f : 1.f;
      V3 poleLocal = {s * 0.14f, 0.10f, 0.98f};
      desert_detail::solveLimbChain(def, bind, f, i, footPos, ft.contactNormal,
                                    poleLocal, f.body.frame, 2.35f);
    }
  }

  void step(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &world) override {
    auto query = [&](float x, float z) -> desert_detail::DesertGroundSample {
      float h = world.heightSource ? world.heightSource(x, z) : 0.f;
      return {h, {0, 1, 0}, 1.f, false};
    };
    stepQuery(def, f, intent, query);
  }
};

// ===========================================================================
// Drive 6: CarapaceSandBeetleDrive (Batch B cooked Tripo 6-leg hexapod)
// Deterministic 120 Hz alternating tripod skitter across dune flanks & sand
// banks with crisp tarsal FABRIK grounding and asymmetric antennae probing.
// ===========================================================================
class CarapaceSandBeetleDrive : public Drive {
  float phaseOffset_ = 0.f;
  float gaitCycle_ = 0.f;
  float alertBlend_ = 0.f;
  float haboobBlend_ = 0.f;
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
  explicit CarapaceSandBeetleDrive(float phaseOffset = 0.f)
      : phaseOffset_(phaseOffset) {}

  void setTargets(float alert, float haboobIntensity) {
    alertBlend_ = std::clamp(alert, 0.f, 1.f);
    haboobBlend_ = desert_detail::smoothstep(0.32f, 0.72f, haboobIntensity);
  }

  void initialize(const SkeletonDef &def, CreatureFrame &f,
                  const desert_detail::DesertGroundQuery &query,
                  V3 startPos = {0, 0, 0}, V3 facing = {0, 0, -1}) {
    f = CreatureFrame{};
    f.tick = 0;
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    auto gs = query(startPos.x, startPos.z);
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
    const auto bind = desert_detail::bindPositions(def);
    for (int i = 0; i < 6; ++i) {
      V3 footRest = bind[size_t(def.limbs[size_t(i)].joints[2])];
      V3 worldEst = f.body.position + f.body.frame.toWorldDir(footRest);
      auto fg = query(worldEst.x, worldEst.z);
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
                 const desert_detail::DesertGroundQuery &query) {
    if (!ready_)
      initialize(def, f, query);
    const float dt = cliff_flight::dt;
    ++f.tick;
    f.behaviourClock += dt;

    float maxSpeed = 0.24f * (1.f - 0.88f * alertBlend_) * (1.f - 0.85f * haboobBlend_);
    V3 desiredV{intent.desiredVelocity.x, 0.f, intent.desiredVelocity.z};
    float desiredMag = length(desiredV);
    if (desiredMag > maxSpeed)
      desiredV = desiredV * (maxSpeed / desiredMag);

    float alpha = 1.f - std::exp(-14.f * dt);
    f.body.velocity.x += (desiredV.x - f.body.velocity.x) * alpha;
    f.body.velocity.z += (desiredV.z - f.body.velocity.z) * alpha;
    f.body.velocity.y = 0.f;

    V3 nextPos{f.body.position.x + f.body.velocity.x * dt, f.body.position.y,
               f.body.position.z + f.body.velocity.z * dt};
    float speed = std::hypot(f.body.velocity.x, f.body.velocity.z);

    V3 wantFacing = speed > 0.015f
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

    const auto bind = desert_detail::bindPositions(def);
    BodyFrame flatFrame{};
    flatFrame.up = {0, 1, 0};
    flatFrame.forward = newFlat;
    flatFrame.orthonormalize();

    float sumH = 0.f;
    V3 sumN{0, 0, 0};
    for (int i = 0; i < 6; ++i) {
      V3 rest = bind[size_t(def.limbs[size_t(i)].joints[2])];
      V3 wPos = nextPos + flatFrame.toWorldDir({rest.x, 0.f, rest.z});
      auto fg = query(wPos.x, wPos.z);
      sumH += fg.height;
      sumN = sumN + fg.normal;
    }
    float meanSurfH = sumH / 6.f;
    V3 surfN = safeUnit(sumN * (1.f / 6.f), {0, 1, 0});
    float upAlpha = 1.f - std::exp(-16.f * dt);
    f.body.surfaceUp = safeUnit(f.body.surfaceUp * (1.f - upAlpha) + surfN * upAlpha);
    f.body.gravityUp = {0, 1, 0};

    float movingBlend = desert_detail::smoothstep(0.012f, 0.048f, speed);
    constexpr float strideFreq = 4.20f;
    gaitCycle_ += dt * strideFreq * (0.65f + 0.70f * std::min(1.6f, speed / 0.14f)) * movingBlend;
    if (gaitCycle_ >= 1000.f)
      gaitCycle_ -= 1000.f;

    float tripodRoll = movingBlend * 0.032f * std::sin(gaitCycle_ * 2.f * cliff_flight::pi);
    float tuckDrop = (alertBlend_ * 0.10f + haboobBlend_ * 0.16f) * def.standHeight;
    f.body.position = {nextPos.x, meanSurfH - tuckDrop, nextPos.z};
    f.body.facing = safeUnit(
        newFlat - f.body.surfaceUp * dot(newFlat, f.body.surfaceUp), {0, 0, -1});
    f.body.frame.up = f.body.surfaceUp;
    f.body.frame.forward = f.body.facing;
    f.body.frame.orthonormalize();

    f.behaviour = uint16_t(speed > 0.025f ? DesertBehaviour::BeetleSkitter
                                          : DesertBehaviour::BeetlePause);

    const float t = f.behaviourClock + phaseOffset_;
    using desert_detail::quatEuler;
    Rotations local{};
    local[0] = quatEuler(0.f, 0.f, tripodRoll);
    local[1] = quatEuler(0.012f * std::sin(t * 2.6f), -tripodRoll * 0.4f, 0.f);
    local[2] = quatEuler(-0.025f * alertBlend_, tripodRoll * 0.6f, 0.f);
    local[3] = quatEuler(-0.08f * alertBlend_ + 0.04f * std::sin(t * 3.8f),
                         0.10f * std::sin(t * 2.1f), 0.f);
    // Asymmetric brisk probing antennae
    float antL = 0.18f * std::sin(t * 7.2f) + 0.10f * std::sin(t * 11.4f);
    float antR = 0.18f * std::cos(t * 6.8f) + 0.10f * std::sin(t * 10.6f);
    local[4] = quatEuler(0.08f * std::sin(t * 5.2f), antL * 0.6f, 0.f);
    local[5] = quatEuler(0.10f * std::cos(t * 8.1f), antL * 0.8f, 0.f);
    local[6] = quatEuler(0.08f * std::cos(t * 5.0f), antR * 0.6f, 0.f);
    local[7] = quatEuler(0.10f * std::sin(t * 7.8f), antR * 0.8f, 0.f);

    forwardKinematics(def, f, local);

    constexpr float duty = 0.54f;
    constexpr float stepLift = 0.0105f;
    constexpr float strideHorizon = 0.060f;

    for (int i = 0; i < 6; ++i) {
      auto &ft = f.feet[size_t(i)];
      const auto &limb = def.limbs[size_t(i)];
      V3 restFoot = bind[size_t(limb.joints[2])];
      V3 lead = f.body.velocity * (strideHorizon * movingBlend);
      float leadMag = length(lead);
      float maxLead = limb.reach * 0.24f;
      if (leadMag > maxLead)
        lead = lead * (maxLead / leadMag);
      V3 nominalWorld = f.body.position + flatFrame.toWorldDir({restFoot.x, 0.f, restFoot.z}) + lead;
      auto gNom = query(nominalWorld.x, nominalWorld.z);
      V3 idealFoot{nominalWorld.x, gNom.height, nominalWorld.z};

      float ph = std::fmod(gaitCycle_ + tripodOffset(i), 1.f);
      if (ph < 0.f)
        ph += 1.f;
      ft.phase = ph;

      bool shouldSwing = (movingBlend > 0.12f) && (ph >= duty);
      float drift = length({ft.contact.x - idealFoot.x, 0.f, ft.contact.z - idealFoot.z});
      if (!shouldSwing && movingBlend <= 0.12f && drift > limb.reach * 0.18f) {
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
        auto gMid = query(interp.x, interp.z);
        footPos = {interp.x, std::max(interp.y, gMid.height) + arc, interp.z};
        ft.target = swingGoal_[size_t(i)];
        ft.targetNormal = swingGoalNormal_[size_t(i)];
        ft.swingT = swingU;
        ft.load = 0.f;
      } else {
        if (ft.state != FootPhase::Planted) {
          auto gLand = query(swingGoal_[size_t(i)].x, swingGoal_[size_t(i)].z);
          ft.contact = {swingGoal_[size_t(i)].x, gLand.height, swingGoal_[size_t(i)].z};
          ft.contactNormal = safeUnit(gLand.normal);
          ft.state = FootPhase::Planted;
          ft.swingT = 0.f;
          ++ft.contactSeq;
        } else {
          auto gPin = query(ft.contact.x, ft.contact.z);
          ft.contact.y = gPin.height;
          ft.contactNormal = safeUnit(gPin.normal);
        }
        ft.target = ft.contact;
        ft.targetNormal = ft.contactNormal;
        ft.load = 1.f / 6.f;
        footPos = ft.contact;
      }

      float s = (limb.side == 0) ? -1.f : 1.f;
      V3 poleLocal = (i < 2)   ? V3{s * 0.55f, 0.80f, -0.22f}
                     : (i < 4) ? V3{s * 0.65f, 0.76f, 0.05f}
                               : V3{s * 0.55f, 0.80f, 0.28f};
      desert_detail::solveLimbChain(def, bind, f, i, footPos, ft.contactNormal,
                                    poleLocal, f.body.frame, 2.35f);
    }
  }

  void step(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &world) override {
    auto query = [&](float x, float z) -> desert_detail::DesertGroundSample {
      float h = world.heightSource ? world.heightSource(x, z) : 0.f;
      return {h, {0, 1, 0}, 1.f, false};
    };
    stepQuery(def, f, intent, query);
  }
};

// ===========================================================================
// Drive 7: DuneStriderSkimmerDrive (Batch B cooked Tripo long-limbed gazelle)
// Brisk agile loping/skimming stride along erg dune shoulders with springy
// suspension, tail counterbalance, alert large-ear swivels & scan pauses.
// ===========================================================================
class DuneStriderSkimmerDrive : public Drive {
  float phaseOffset_ = 0.f;
  float gaitCycle_ = 0.f;
  float alertBlend_ = 0.f;
  float haboobBlend_ = 0.f;
  float lookYaw_ = 0.f;
  float lookPitch_ = 0.f;
  std::array<V3, 4> swingStart_{};
  std::array<V3, 4> swingGoal_{};
  std::array<V3, 4> swingGoalNormal_{{V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}}};
  bool ready_ = false;

  static float gaitOffset(int limb, bool loping) {
    if (loping) {
      // Crisp diagonal desert gazelle lope/trot: FL(0)+RR(3) vs FR(1)+RL(2)
      // with slight leading stagger so at least two hooves anchor on sand.
      constexpr std::array<float, 4> lope{0.00f, 0.50f, 0.46f, 0.96f};
      return lope[size_t(limb)];
    }
    constexpr std::array<float, 4> trot{0.00f, 0.50f, 0.50f, 0.00f};
    return trot[size_t(limb)];
  }

public:
  explicit DuneStriderSkimmerDrive(float phaseOffset = 0.f)
      : phaseOffset_(phaseOffset) {}

  void setTargets(float alert, float haboobIntensity, float lookYaw, float lookPitch) {
    alertBlend_ = std::clamp(alert, 0.f, 1.f);
    haboobBlend_ = desert_detail::smoothstep(0.32f, 0.72f, haboobIntensity);
    lookYaw_ = std::clamp(lookYaw, -0.80f, 0.80f);
    lookPitch_ = std::clamp(lookPitch, -0.38f, 0.38f);
  }

  void initialize(const SkeletonDef &def, CreatureFrame &f,
                  const desert_detail::DesertGroundQuery &query,
                  V3 startPos = {0, 0, 0}, V3 facing = {0, 0, -1}) {
    f = CreatureFrame{};
    f.tick = 0;
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    auto gs = query(startPos.x, startPos.z);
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
    const auto bind = desert_detail::bindPositions(def);
    for (int i = 0; i < 4; ++i) {
      int footJ = def.limbs[size_t(i)].joints[def.limbs[size_t(i)].count - 1];
      V3 footRest = bind[size_t(footJ)];
      V3 worldEst = f.body.position + f.body.frame.toWorldDir(footRest);
      auto fg = query(worldEst.x, worldEst.z);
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
                 const desert_detail::DesertGroundQuery &query) {
    if (!ready_)
      initialize(def, f, query);
    const float dt = cliff_flight::dt;
    ++f.tick;
    f.behaviourClock += dt;

    constexpr float maxSpeed = 3.2f;
    V3 desiredV{intent.desiredVelocity.x, 0.f, intent.desiredVelocity.z};
    float desiredMag = length(desiredV);
    if (desiredMag > maxSpeed)
      desiredV = desiredV * (maxSpeed / desiredMag);
    if (haboobBlend_ > 0.25f)
      desiredV = desiredV * (1.f - 0.70f * haboobBlend_);

    float alpha = 1.f - std::exp(-7.2f * dt);
    f.body.velocity.x += (desiredV.x - f.body.velocity.x) * alpha;
    f.body.velocity.z += (desiredV.z - f.body.velocity.z) * alpha;
    f.body.velocity.y = 0.f;

    V3 nextPos{f.body.position.x + f.body.velocity.x * dt, f.body.position.y,
               f.body.position.z + f.body.velocity.z * dt};
    float speed = std::hypot(f.body.velocity.x, f.body.velocity.z);
    bool loping = speed > 1.25f;

    V3 wantFacing = speed > 0.08f
                        ? V3{f.body.velocity.x / speed, 0.f, f.body.velocity.z / speed}
                        : safeUnit({intent.desiredFacing.x, 0.f, intent.desiredFacing.z},
                                   f.body.facing);
    V3 curFlat = safeUnit({f.body.facing.x, 0.f, f.body.facing.z}, {0, 0, -1});
    float crossY = curFlat.z * wantFacing.x - curFlat.x * wantFacing.z;
    float dotF = std::clamp(curFlat.x * wantFacing.x + curFlat.z * wantFacing.z, -1.f, 1.f);
    float stepTurn = std::clamp(std::atan2(crossY, dotF), -3.2f * dt, 3.2f * dt);
    float ct = std::cos(stepTurn), st = std::sin(stepTurn);
    V3 newFlat = safeUnit({curFlat.x * ct + curFlat.z * st, 0.f,
                           -curFlat.x * st + curFlat.z * ct},
                          {0, 0, -1});

    const auto bind = desert_detail::bindPositions(def);
    BodyFrame flatFrame{};
    flatFrame.up = {0, 1, 0};
    flatFrame.forward = newFlat;
    flatFrame.orthonormalize();

    float sumH = 0.f;
    V3 sumN{0, 0, 0};
    for (int i = 0; i < 4; ++i) {
      int footJ = def.limbs[size_t(i)].joints[def.limbs[size_t(i)].count - 1];
      V3 rest = bind[size_t(footJ)];
      V3 wPos = nextPos + flatFrame.toWorldDir({rest.x, 0.f, rest.z});
      auto fg = query(wPos.x, wPos.z);
      sumH += fg.height;
      sumN = sumN + fg.normal;
    }
    float meanFootH = 0.25f * sumH;
    V3 terrainN = safeUnit(sumN * 0.25f, {0, 1, 0});
    V3 targetUp = safeUnit(V3{0, 1, 0} * 0.50f + terrainN * 0.50f);
    float upAlpha = 1.f - std::exp(-10.f * dt);
    f.body.surfaceUp = safeUnit(f.body.surfaceUp * (1.f - upAlpha) + targetUp * upAlpha);
    f.body.gravityUp = {0, 1, 0};

    float movingBlend = desert_detail::smoothstep(0.05f, 0.25f, speed);
    float strideFreq = loping ? 2.25f : 1.75f;
    gaitCycle_ += dt * strideFreq * (0.58f + 0.65f * std::min(1.6f, speed / 1.4f)) * movingBlend;
    if (gaitCycle_ >= 1000.f)
      gaitCycle_ -= 1000.f;

    float phaseRad = gaitCycle_ * 2.f * cliff_flight::pi;
    float springBob = movingBlend * def.standHeight * (loping ? 0.024f : 0.016f) *
                      std::sin(phaseRad * 2.f);
    float braceDrop = haboobBlend_ * 0.12f * def.standHeight;
    f.body.position = {nextPos.x, meanFootH + springBob - braceDrop, nextPos.z};
    f.body.facing = safeUnit(
        newFlat - f.body.surfaceUp * dot(newFlat, f.body.surfaceUp), {0, 0, -1});
    f.body.frame.up = f.body.surfaceUp;
    f.body.frame.forward = f.body.facing;
    f.body.frame.orthonormalize();

    f.behaviour = uint16_t(haboobBlend_ > 0.45f  ? DesertBehaviour::HaboobBrace
                           : speed > 0.14f       ? DesertBehaviour::SkimmerLope
                                                 : DesertBehaviour::SkimmerAlert);

    const float t = f.behaviourClock + phaseOffset_;
    float breath = std::sin(t * 2.4f);
    float lopeFlex = (loping ? 0.075f : 0.032f) * movingBlend * std::cos(phaseRad);
    float swayYaw = movingBlend * 0.042f * std::sin(phaseRad);
    float alert = alertBlend_ * (1.f - 0.5f * haboobBlend_);

    float neckPitch = 0.14f * alert - 0.22f * haboobBlend_ - 0.06f * movingBlend +
                      0.03f * std::sin(t * 1.3f);
    float headPitch = 0.06f * alert + lookPitch_ * 0.40f - 0.10f * haboobBlend_;
    float headYaw = lookYaw_ * (0.45f + 0.55f * alert) +
                    0.22f * std::sin(t * 0.85f) * (1.f - 0.6f * movingBlend);

    using desert_detail::quatEuler;
    Rotations local{};
    local[1] = quatEuler(-lopeFlex * 0.65f + 0.014f * breath, -swayYaw * 0.5f, 0.f);
    local[2] = quatEuler(lopeFlex, swayYaw, 0.f);
    local[3] = quatEuler(lopeFlex * 0.65f + 0.015f * breath, swayYaw * 0.5f, 0.f);
    local[4] = quatEuler(neckPitch, headYaw * 0.48f, 0.f);
    local[5] = quatEuler(headPitch, headYaw * 0.52f, -headYaw * 0.06f);

    // Subtle alert cupped-ear swivel (small angles keep ear base pinch-free)
    float earSweep = 0.11f * std::sin(t * 1.9f) + 0.06f * alert;
    float earBack = -0.14f * haboobBlend_;
    local[6] = quatEuler(earBack, earSweep, -0.05f * haboobBlend_);
    local[7] = quatEuler(earBack, -earSweep * 0.85f, 0.05f * haboobBlend_);

    // Tail counterbalance during brisk lope + crisp flick on alert
    float tailLift = 0.28f * movingBlend + 0.18f * alert - 0.14f * haboobBlend_;
    float tailWag = 0.26f * std::sin(phaseRad) * movingBlend +
                    0.22f * std::sin(t * 4.8f) * desert_detail::smoothstep(0.45f, 0.90f, std::sin(t * 0.85f));
    local[8] = quatEuler(tailLift, tailWag * 0.7f, 0.f);
    local[9] = quatEuler(tailLift * 0.5f, tailWag * 1.1f, 0.f);

    forwardKinematics(def, f, local);

    // Slope reach compliance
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
        f.body.position.y -= std::min(extraDrop, def.standHeight * 0.22f);
        forwardKinematics(def, f, local);
      }
    }

    const float duty = loping ? 0.62f : 0.68f;
    const float stepLift = loping ? 0.058f : 0.048f;
    const float strideHorizon = loping ? 0.085f : 0.095f;

    for (int i = 0; i < 4; ++i) {
      auto &ft = f.feet[size_t(i)];
      const auto &limb = def.limbs[size_t(i)];
      int footJ = limb.joints[limb.count - 1];
      V3 restFoot = bind[size_t(footJ)];
      V3 lead = f.body.velocity * (strideHorizon * movingBlend);
      float leadMag = length(lead);
      float maxLead = limb.reach * 0.16f;
      if (leadMag > maxLead)
        lead = lead * (maxLead / leadMag);
      V3 nominalWorld = f.body.position + flatFrame.toWorldDir({restFoot.x, 0.f, restFoot.z}) + lead;
      auto gNom = query(nominalWorld.x, nominalWorld.z);
      V3 idealFoot{nominalWorld.x, gNom.height, nominalWorld.z};

      float ph = std::fmod(gaitCycle_ + gaitOffset(i, loping), 1.f);
      if (ph < 0.f)
        ph += 1.f;
      ft.phase = ph;

      bool shouldSwing = (movingBlend > 0.14f) && (ph >= duty);
      V3 hipNow = f.joint[size_t(limb.joints[0])];
      if (!shouldSwing && ft.state == FootPhase::Planted && movingBlend > 0.14f &&
          length(ft.contact - hipNow) > limb.reach * 0.96f)
        shouldSwing = true;
      float drift = length({ft.contact.x - idealFoot.x, 0.f, ft.contact.z - idealFoot.z});
      if (!shouldSwing && movingBlend <= 0.14f && drift > limb.reach * 0.14f) {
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
        auto gMid = query(interp.x, interp.z);
        footPos = {interp.x, std::max(interp.y, gMid.height) + arc, interp.z};
        ft.target = swingGoal_[size_t(i)];
        ft.targetNormal = swingGoalNormal_[size_t(i)];
        ft.swingT = swingU;
        ft.load = 0.f;
      } else {
        if (ft.state != FootPhase::Planted) {
          auto gLand = query(swingGoal_[size_t(i)].x, swingGoal_[size_t(i)].z);
          ft.contact = {swingGoal_[size_t(i)].x, gLand.height, swingGoal_[size_t(i)].z};
          ft.contactNormal = safeUnit(gLand.normal);
          ft.state = FootPhase::Planted;
          ft.swingT = 0.f;
          ++ft.contactSeq;
        } else {
          auto gPin = query(ft.contact.x, ft.contact.z);
          ft.contact.y = gPin.height;
          ft.contactNormal = safeUnit(gPin.normal);
        }
        ft.target = ft.contact;
        ft.targetNormal = ft.contactNormal;
        ft.load = 0.25f;
        footPos = ft.contact;
      }

      float s = (limb.side == 0) ? -1.f : 1.f;
      // Front carpus bends gracefully forward (-Z); rear hock bends rearward (+Z).
      V3 poleLocal = (i < 2) ? V3{s * 0.06f, 0.10f, -0.98f}
                             : V3{s * 0.08f, 0.10f, 0.98f};
      desert_detail::solveLimbChain(def, bind, f, i, footPos, ft.contactNormal,
                                    poleLocal, f.body.frame, 2.25f);
    }
  }

  void step(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &world) override {
    auto query = [&](float x, float z) -> desert_detail::DesertGroundSample {
      float h = world.heightSource ? world.heightSource(x, z) : 0.f;
      return {h, {0, 1, 0}, 1.f, false};
    };
    stepQuery(def, f, intent, query);
  }
};

// ===========================================================================
// Drive 8: SunCrestedDesertReptileDrive (Batch B cooked Tripo canyon agamid)
// Warm-rock basking posture with rhythmic territorial head-bob / chest push-up
// and crest lift, transitioning into rapid splayed-leg diagonal dart with
// reptilian S-wave spine and banded tail undulation along canyon benches.
// ===========================================================================
class SunCrestedDesertReptileDrive : public Drive {
  float phaseOffset_ = 0.f;
  float gaitCycle_ = 0.f;
  float baskBlend_ = 0.f;
  float haboobBlend_ = 0.f;
  float lookYaw_ = 0.f;
  float headBobVal_ = 0.f;
  std::array<V3, 4> swingStart_{};
  std::array<V3, 4> swingGoal_{};
  std::array<V3, 4> swingGoalNormal_{{V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}}};
  bool ready_ = false;

  static float gaitOffset(int limb) {
    // Diagonal reptilian sprawling dart: FL(0)+RR(3) vs FR(1)+RL(2)
    constexpr std::array<float, 4> p{0.00f, 0.50f, 0.50f, 0.00f};
    return p[size_t(limb)];
  }

public:
  explicit SunCrestedDesertReptileDrive(float phaseOffset = 0.f)
      : phaseOffset_(phaseOffset) {}

  void setTargets(float bask, float haboobIntensity, float lookYaw) {
    baskBlend_ = std::clamp(bask, 0.f, 1.f);
    haboobBlend_ = desert_detail::smoothstep(0.32f, 0.72f, haboobIntensity);
    lookYaw_ = std::clamp(lookYaw, -0.85f, 0.85f);
  }

  float headBobValue() const { return headBobVal_; }

  void initialize(const SkeletonDef &def, CreatureFrame &f,
                  const desert_detail::DesertGroundQuery &query,
                  V3 startPos = {0, 0, 0}, V3 facing = {0, 0, -1}) {
    f = CreatureFrame{};
    f.tick = 0;
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    auto gs = query(startPos.x, startPos.z);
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
    const auto bind = desert_detail::bindPositions(def);
    for (int i = 0; i < 4; ++i) {
      V3 footRest = bind[size_t(def.limbs[size_t(i)].joints[3])];
      V3 worldEst = f.body.position + f.body.frame.toWorldDir(footRest);
      auto fg = query(worldEst.x, worldEst.z);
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
                 const desert_detail::DesertGroundQuery &query) {
    if (!ready_)
      initialize(def, f, query);
    const float dt = cliff_flight::dt;
    ++f.tick;
    f.behaviourClock += dt;

    constexpr float maxSpeed = 1.45f;
    V3 desiredV{intent.desiredVelocity.x, 0.f, intent.desiredVelocity.z};
    float desiredMag = length(desiredV);
    if (desiredMag > maxSpeed)
      desiredV = desiredV * (maxSpeed / desiredMag);
    if (baskBlend_ > 0.5f || haboobBlend_ > 0.4f)
      desiredV = desiredV * (1.f - 0.90f * std::max(baskBlend_, haboobBlend_));

    float alpha = 1.f - std::exp(-10.f * dt);
    f.body.velocity.x += (desiredV.x - f.body.velocity.x) * alpha;
    f.body.velocity.z += (desiredV.z - f.body.velocity.z) * alpha;
    f.body.velocity.y = 0.f;

    V3 nextPos{f.body.position.x + f.body.velocity.x * dt, f.body.position.y,
               f.body.position.z + f.body.velocity.z * dt};
    float speed = std::hypot(f.body.velocity.x, f.body.velocity.z);

    V3 wantFacing = speed > 0.05f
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

    const auto bind = desert_detail::bindPositions(def);
    BodyFrame flatFrame{};
    flatFrame.up = {0, 1, 0};
    flatFrame.forward = newFlat;
    flatFrame.orthonormalize();

    float sumH = 0.f;
    V3 sumN{0, 0, 0};
    for (int i = 0; i < 4; ++i) {
      V3 rest = bind[size_t(def.limbs[size_t(i)].joints[3])];
      V3 wPos = nextPos + flatFrame.toWorldDir({rest.x, 0.f, rest.z});
      auto fg = query(wPos.x, wPos.z);
      sumH += fg.height;
      sumN = sumN + fg.normal;
    }
    float meanFootH = 0.25f * sumH;
    V3 terrainN = safeUnit(sumN * 0.25f, {0, 1, 0});
    V3 targetUp = safeUnit(V3{0, 1, 0} * 0.20f + terrainN * 0.80f);
    float upAlpha = 1.f - std::exp(-12.f * dt);
    f.body.surfaceUp = safeUnit(f.body.surfaceUp * (1.f - upAlpha) + targetUp * upAlpha);
    f.body.gravityUp = {0, 1, 0};

    float movingBlend = desert_detail::smoothstep(0.04f, 0.18f, speed);
    constexpr float strideFreq = 3.15f;
    gaitCycle_ += dt * strideFreq * (0.60f + 0.72f * std::min(1.6f, speed / 0.85f)) * movingBlend;
    if (gaitCycle_ >= 1000.f)
      gaitCycle_ -= 1000.f;

    const float t = f.behaviourClock + phaseOffset_;
    float bask = baskBlend_ * (1.f - 0.85f * movingBlend) * (1.f - haboobBlend_);
    // Signature desert agamid head-bob / front push-up display burst while basking
    float bobGate = desert_detail::smoothstep(0.20f, 0.65f, std::sin(t * 1.15f));
    headBobVal_ = bask * bobGate * (0.5f + 0.5f * std::sin(t * 7.8f));
    float pushUpY = 0.011f * headBobVal_ - 0.016f * haboobBlend_;

    f.body.position = {nextPos.x, meanFootH + pushUpY, nextPos.z};
    f.body.facing = safeUnit(
        newFlat - f.body.surfaceUp * dot(newFlat, f.body.surfaceUp), {0, 0, -1});
    f.body.frame.up = f.body.surfaceUp;
    f.body.frame.forward = f.body.facing;
    f.body.frame.orthonormalize();

    f.behaviour = uint16_t(haboobBlend_ > 0.45f ? DesertBehaviour::HaboobShelter
                           : speed > 0.09f      ? DesertBehaviour::ReptileDart
                                                : DesertBehaviour::ReptileBask);

    // Lateral reptilian S-wave along spine and 4-segment banded tail during dart
    float wavePhase = gaitCycle_ * 2.f * cliff_flight::pi;
    float sAmp = movingBlend * 0.16f + 0.028f * (1.f - movingBlend);
    float spYaw = sAmp * std::sin(wavePhase);
    float chYaw = sAmp * std::sin(wavePhase + 0.85f);
    float pelYaw = -sAmp * std::sin(wavePhase - 0.65f);
    float chestLift = 0.10f * bask + 0.09f * headBobVal_ - 0.12f * haboobBlend_;
    float headPitch = 0.14f * bask + 0.22f * headBobVal_ - 0.14f * haboobBlend_;
    float headYaw = lookYaw_ * 0.60f + 0.14f * std::sin(t * 0.95f) * bask;

    using desert_detail::quatEuler;
    Rotations local{};
    local[1] = quatEuler(-0.02f * bask, pelYaw, 0.f);
    local[2] = quatEuler(chestLift * 0.35f, spYaw, spYaw * 0.08f);
    local[3] = quatEuler(chestLift * 0.65f, chYaw * 0.65f, 0.f);
    local[4] = quatEuler(headPitch * 0.48f, headYaw * 0.48f, 0.f);
    local[5] = quatEuler(headPitch * 0.58f, headYaw * 0.52f, 0.f);
    // Propagating S-wave down 4-segment banded tail
    local[6] = quatEuler(0.03f * movingBlend, sAmp * 1.15f * std::sin(wavePhase - 1.2f), 0.f);
    local[7] = quatEuler(0.02f * movingBlend, sAmp * 1.30f * std::sin(wavePhase - 1.9f), 0.f);
    local[8] = quatEuler(0.02f * movingBlend, sAmp * 1.40f * std::sin(wavePhase - 2.6f), 0.f);
    local[9] = quatEuler(0.01f * movingBlend, sAmp * 1.25f * std::sin(wavePhase - 3.2f), 0.f);

    forwardKinematics(def, f, local);

    // Slope reach compliance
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
        if (d > limb.reach * 0.97f)
          extraDrop = std::max(extraDrop, d - limb.reach * 0.97f + 0.004f);
      }
      if (extraDrop > 0.f) {
        f.body.position.y -= std::min(extraDrop, def.standHeight * 0.22f);
        forwardKinematics(def, f, local);
      }
    }

    constexpr float duty = 0.58f;
    constexpr float stepLift = 0.026f;
    constexpr float strideHorizon = 0.075f;

    for (int i = 0; i < 4; ++i) {
      auto &ft = f.feet[size_t(i)];
      const auto &limb = def.limbs[size_t(i)];
      V3 restFoot = bind[size_t(limb.joints[3])];
      V3 lead = f.body.velocity * (strideHorizon * movingBlend);
      float leadMag = length(lead);
      float maxLead = limb.reach * 0.24f;
      if (leadMag > maxLead)
        lead = lead * (maxLead / leadMag);
      V3 nominalWorld = f.body.position + flatFrame.toWorldDir({restFoot.x, 0.f, restFoot.z}) + lead;
      auto gNom = query(nominalWorld.x, nominalWorld.z);
      V3 idealFoot{nominalWorld.x, gNom.height, nominalWorld.z};

      float ph = std::fmod(gaitCycle_ + gaitOffset(i), 1.f);
      if (ph < 0.f)
        ph += 1.f;
      ft.phase = ph;

      bool shouldSwing = (movingBlend > 0.12f) && (ph >= duty);
      V3 hipNow = f.joint[size_t(limb.joints[0])];
      if (!shouldSwing && ft.state == FootPhase::Planted && movingBlend > 0.12f &&
          length(ft.contact - hipNow) > limb.reach * 0.94f)
        shouldSwing = true;
      float drift = length({ft.contact.x - idealFoot.x, 0.f, ft.contact.z - idealFoot.z});
      if (!shouldSwing && movingBlend <= 0.12f && drift > limb.reach * 0.16f) {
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
        auto gMid = query(interp.x, interp.z);
        footPos = {interp.x, std::max(interp.y, gMid.height) + arc, interp.z};
        ft.target = swingGoal_[size_t(i)];
        ft.targetNormal = swingGoalNormal_[size_t(i)];
        ft.swingT = swingU;
        ft.load = 0.f;
      } else {
        if (ft.state != FootPhase::Planted) {
          auto gLand = query(swingGoal_[size_t(i)].x, swingGoal_[size_t(i)].z);
          ft.contact = {swingGoal_[size_t(i)].x, gLand.height, swingGoal_[size_t(i)].z};
          ft.contactNormal = safeUnit(gLand.normal);
          ft.state = FootPhase::Planted;
          ft.swingT = 0.f;
          ++ft.contactSeq;
        } else {
          auto gPin = query(ft.contact.x, ft.contact.z);
          ft.contact.y = gPin.height;
          ft.contactNormal = safeUnit(gPin.normal);
        }
        ft.target = ft.contact;
        ft.targetNormal = ft.contactNormal;
        ft.load = 0.25f;
        footPos = ft.contact;
      }

      float s = (limb.side == 0) ? -1.f : 1.f;
      V3 poleLocal = (i < 2) ? V3{s * 0.82f, 0.42f, 0.35f}
                             : V3{s * 0.85f, 0.45f, 0.20f};
      desert_detail::solveLimbChain(def, bind, f, i, footPos, ft.contactNormal,
                                    poleLocal, f.body.frame, 2.55f);
    }
  }

  void step(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &world) override {
    auto query = [&](float x, float z) -> desert_detail::DesertGroundSample {
      float h = world.heightSource ? world.heightSource(x, z) : 0.f;
      return {h, {0, 1, 0}, 1.f, false};
    };
    stepQuery(def, f, intent, query);
  }
};

} // namespace creature

// ===========================================================================
// planet::desert_fauna — Sculpted Procedural PBR Skinned Mesh Builder,
// GPU Bone Palette Evaluator, Sand Track Events & FaunaController
// ===========================================================================
namespace planet::desert_fauna {

namespace mesh_detail {

inline float hash21(float x, float y) {
  float h = std::sin(x * 127.1f + y * 311.7f) * 43758.5453f;
  return h - std::floor(h);
}

inline float vnoise(float x, float y) {
  float ix = std::floor(x), iy = std::floor(y);
  float fx = x - ix, fy = y - iy;
  fx = fx * fx * (3.f - 2.f * fx);
  fy = fy * fy * (3.f - 2.f * fy);
  float a = hash21(ix, iy);
  float b = hash21(ix + 1.f, iy);
  float c = hash21(ix, iy + 1.f);
  float d = hash21(ix + 1.f, iy + 1.f);
  return (a * (1.f - fx) + b * fx) * (1.f - fy) +
         (c * (1.f - fx) + d * fx) * fy;
}

inline float fbm(float x, float y) {
  return 0.55f * vnoise(x, y) + 0.30f * vnoise(x * 2.07f + 7.1f, y * 2.07f + 3.4f) +
         0.15f * vnoise(x * 4.31f + 19.2f, y * 4.31f + 11.7f);
}

inline uint8_t toByte(float v) {
  return uint8_t(std::clamp(int(std::round(v * 255.f)), 0, 255));
}

inline uint8_t toSrgbByte(float lin) {
  float c = std::clamp(lin, 0.f, 1.f);
  float s = c <= 0.0031308f ? (12.92f * c) : (1.055f * std::pow(c, 1.f / 2.4f) - 0.055f);
  return toByte(s);
}

inline pbr_asset::SkinVertex makeSkin2(uint16_t j0, float w0, uint16_t j1, float w1) {
  pbr_asset::SkinVertex sv{};
  float sum = w0 + w1;
  if (sum <= 1e-6f) {
    sv.joints[0] = j0;
    sv.weights[0] = 1.f;
    return sv;
  }
  if (j0 == j1 || w1 <= 1e-4f) {
    sv.joints[0] = j0;
    sv.weights[0] = 1.f;
    return sv;
  }
  sv.joints[0] = j0;
  sv.joints[1] = j1;
  sv.weights[0] = w0 / sum;
  sv.weights[1] = w1 / sum;
  return sv;
}

struct LoftRing {
  V3 center{};
  float rx = 0.05f;
  float ryTop = 0.05f;
  float ryBot = 0.05f;
  float v = 0.f;
  uint16_t j0 = 0;
  uint16_t j1 = 0;
  float w1 = 0.f;
  float ridge = 0.f;   // Dorsal ridge height boost at theta = pi/2
  float flatten = 0.f; // Ventral flattening [0..1]
};

struct SculptBuilder {
  std::vector<pbr_asset::PbrVertex> verts;
  std::vector<pbr_asset::SkinVertex> skins;
  std::vector<uint32_t> indices;

  // Add a smooth organic lofted tube with closed caps and exact bone weighting.
  void addLoft(const std::vector<LoftRing> &rings, int segs = 14,
               bool capStart = true, bool capEnd = true,
               V3 preferredUp = {0, 1, 0}, float uMin = 0.f, float uMax = 1.f) {
    if (rings.size() < 2 || segs < 4)
      return;
    const size_t nR = rings.size();
    const uint32_t baseV = uint32_t(verts.size());

    std::vector<V3> tangents(nR);
    for (size_t i = 0; i < nR; ++i) {
      V3 dir = (i == 0) ? (rings[1].center - rings[0].center)
               : (i + 1 == nR) ? (rings[nR - 1].center - rings[nR - 2].center)
                               : (rings[i + 1].center - rings[i - 1].center);
      tangents[i] = cliff_flight::safeUnit(dir, {0, 0, -1});
    }

    // Parallel-transport orthonormal cross-section frame along the spline
    V3 up = preferredUp - tangents[0] * dot(preferredUp, tangents[0]);
    if (cliff_flight::length(up) < 1e-3f)
      up = V3{1, 0, 0} - tangents[0] * dot(V3{1, 0, 0}, tangents[0]);
    up = cliff_flight::safeUnit(up, {0, 1, 0});
    V3 right = cliff_flight::safeUnit(cross(tangents[0], up), {1, 0, 0});
    up = cliff_flight::safeUnit(cross(right, tangents[0]), {0, 1, 0});

    const int stride = segs + 1;
    for (size_t i = 0; i < nR; ++i) {
      if (i > 0) {
        up = up - tangents[i] * dot(up, tangents[i]);
        if (cliff_flight::length(up) < 1e-3f)
          up = preferredUp - tangents[i] * dot(preferredUp, tangents[i]);
        up = cliff_flight::safeUnit(up, {0, 1, 0});
        right = cliff_flight::safeUnit(cross(tangents[i], up), {1, 0, 0});
        up = cliff_flight::safeUnit(cross(right, tangents[i]), {0, 1, 0});
      }
      const auto &r = rings[i];
      const auto sv = makeSkin2(r.j0, 1.f - r.w1, r.j1, r.w1);
      for (int s = 0; s <= segs; ++s) {
        float frac = float(s) / float(segs);
        float ang = frac * 2.f * cliff_flight::pi;
        float ca = std::cos(ang), sa = std::sin(ang);
        float ry = sa >= 0.f ? r.ryTop : r.ryBot;
        if (sa < 0.f && r.flatten > 0.f)
          ry *= (1.f - 0.35f * r.flatten * (-sa));
        float dorsalBoost =
            r.ridge * std::pow(std::max(0.f, sa), 6.f);
        V3 offset = right * (ca * r.rx) + up * (sa * ry + dorsalBoost);
        pbr_asset::PbrVertex pv{};
        pv.pos = r.center + offset;
        pv.normal = cliff_flight::safeUnit(offset, up);
        pv.u = uMin + frac * (uMax - uMin);
        pv.v = r.v;
        verts.push_back(pv);
        skins.push_back(sv);
      }
    }

    for (size_t i = 0; i + 1 < nR; ++i) {
      uint32_t r0 = baseV + uint32_t(i) * uint32_t(stride);
      uint32_t r1 = baseV + uint32_t(i + 1) * uint32_t(stride);
      for (int s = 0; s < segs; ++s) {
        uint32_t a = r0 + uint32_t(s);
        uint32_t b = r0 + uint32_t(s + 1);
        uint32_t c = r1 + uint32_t(s);
        uint32_t d = r1 + uint32_t(s + 1);
        // Outward-facing CCW winding
        indices.push_back(a);
        indices.push_back(c);
        indices.push_back(b);
        indices.push_back(b);
        indices.push_back(c);
        indices.push_back(d);
      }
    }

    if (capStart) {
      uint32_t cIdx = uint32_t(verts.size());
      pbr_asset::PbrVertex cv{};
      cv.pos = rings.front().center - tangents.front() * (0.28f * std::min(rings.front().rx, rings.front().ryTop));
      cv.normal = tangents.front() * -1.f;
      cv.u = 0.5f * (uMin + uMax);
      cv.v = rings.front().v;
      verts.push_back(cv);
      skins.push_back(makeSkin2(rings.front().j0, 1.f - rings.front().w1,
                                rings.front().j1, rings.front().w1));
      for (int s = 0; s < segs; ++s) {
        indices.push_back(cIdx);
        indices.push_back(baseV + uint32_t(s));
        indices.push_back(baseV + uint32_t(s + 1));
      }
    }
    if (capEnd) {
      uint32_t cIdx = uint32_t(verts.size());
      uint32_t rLast = baseV + uint32_t(nR - 1) * uint32_t(stride);
      pbr_asset::PbrVertex cv{};
      cv.pos = rings.back().center + tangents.back() * (0.28f * std::min(rings.back().rx, rings.back().ryTop));
      cv.normal = tangents.back();
      cv.u = 0.5f * (uMin + uMax);
      cv.v = rings.back().v;
      verts.push_back(cv);
      skins.push_back(makeSkin2(rings.back().j0, 1.f - rings.back().w1,
                                rings.back().j1, rings.back().w1));
      for (int s = 0; s < segs; ++s) {
        indices.push_back(cIdx);
        indices.push_back(rLast + uint32_t(s + 1));
        indices.push_back(rLast + uint32_t(s));
      }
    }
  }

  // Add a smooth ellipsoid/sphere (eyes, snout tips, knuckles, joint pads)
  void addEllipsoid(V3 center, V3 rad, uint16_t joint, float uMid, float vMid,
                    int stacks = 7, int slices = 10) {
    uint32_t base = uint32_t(verts.size());
    auto sv = makeSkin2(joint, 1.f, joint, 0.f);
    for (int i = 0; i <= stacks; ++i) {
      float vf = float(i) / float(stacks);
      float phi = vf * cliff_flight::pi;
      float sp = std::sin(phi), cp = std::cos(phi);
      for (int j = 0; j <= slices; ++j) {
        float uf = float(j) / float(slices);
        float th = uf * 2.f * cliff_flight::pi;
        V3 dir{sp * std::cos(th), cp, sp * std::sin(th)};
        pbr_asset::PbrVertex pv{};
        pv.pos = {center.x + dir.x * rad.x, center.y + dir.y * rad.y,
                  center.z + dir.z * rad.z};
        pv.normal = cliff_flight::safeUnit(
            {dir.x / std::max(1e-4f, rad.x), dir.y / std::max(1e-4f, rad.y),
             dir.z / std::max(1e-4f, rad.z)},
            {0, 1, 0});
        pv.u = uMid + (uf - 0.5f) * 0.06f;
        pv.v = vMid + (vf - 0.5f) * 0.04f;
        verts.push_back(pv);
        skins.push_back(sv);
      }
    }
    int stride = slices + 1;
    for (int i = 0; i < stacks; ++i) {
      for (int j = 0; j < slices; ++j) {
        uint32_t a = base + uint32_t(i * stride + j);
        uint32_t b = a + 1u;
        uint32_t c = a + uint32_t(stride);
        uint32_t d = c + 1u;
        indices.push_back(a);
        indices.push_back(b);
        indices.push_back(c);
        indices.push_back(b);
        indices.push_back(d);
        indices.push_back(c);
      }
    }
  }

  // Add a sculpted feather/ear/frill airfoil blade (solid thin double-faced shell)
  void addBlade(V3 basePos, V3 tipPos, V3 widthAxis, V3 upAxis,
                float baseHalfW, float midHalfW, float tipHalfW,
                float thickness, float camber, float cup,
                uint16_t jBase, uint16_t jTip,
                float u0, float u1, float v0, float v1,
                int lenSegs = 6, int widSegs = 4) {
    V3 axis = tipPos - basePos;
    V3 wDir = cliff_flight::safeUnit(widthAxis, {1, 0, 0});
    V3 nDir = cliff_flight::safeUnit(upAxis, {0, 1, 0});
    // Ensure consistent right-handed frame so front/back faces wind outward
    if (dot(cross(axis, wDir), nDir) < 0.f)
      wDir = wDir * -1.f;

    auto emitSheet = [&](float sideSign) {
      uint32_t start = uint32_t(verts.size());
      int stride = widSegs + 1;
      for (int i = 0; i <= lenSegs; ++i) {
        float t = float(i) / float(lenSegs);
        float w = (t < 0.45f)
                      ? (baseHalfW + (midHalfW - baseHalfW) * (t / 0.45f))
                      : (midHalfW + (tipHalfW - midHalfW) * ((t - 0.45f) / 0.55f));
        float thick = thickness * (1.f - 0.65f * t);
        V3 spine = basePos + axis * t + nDir * (camber * std::sin(t * cliff_flight::pi));
        auto sv = makeSkin2(jBase, 1.f - t, jTip, t);
        for (int j = 0; j <= widSegs; ++j) {
          float s = float(j) / float(widSegs); // 0..1 across width
          float sx = s * 2.f - 1.f;            // -1..1
          float edgeArch = (1.f - sx * sx);
          V3 pos = spine + wDir * (sx * w) +
                   nDir * (sideSign * thick * (0.25f + 0.75f * edgeArch) -
                           cup * edgeArch * std::sin(t * cliff_flight::pi));
          pbr_asset::PbrVertex pv{};
          pv.pos = pos;
          pv.normal = nDir * sideSign;
          pv.u = u0 + s * (u1 - u0);
          pv.v = v0 + t * (v1 - v0);
          verts.push_back(pv);
          skins.push_back(sv);
        }
      }
      for (int i = 0; i < lenSegs; ++i) {
        for (int j = 0; j < widSegs; ++j) {
          uint32_t a = start + uint32_t(i * stride + j);
          uint32_t b = a + 1u;
          uint32_t c = a + uint32_t(stride);
          uint32_t d = c + 1u;
          if (sideSign > 0.f) {
            indices.push_back(a);
            indices.push_back(c);
            indices.push_back(b);
            indices.push_back(b);
            indices.push_back(c);
            indices.push_back(d);
          } else {
            indices.push_back(a);
            indices.push_back(b);
            indices.push_back(c);
            indices.push_back(b);
            indices.push_back(d);
            indices.push_back(c);
          }
        }
      }
    };
    emitSheet(1.f);
    emitSheet(-1.f);
  }

  // Smooth vertex normals & Gram-Schmidt tangents across the full mesh
  void finalizeNormalsAndTangents() {
    std::vector<V3> nAcc(verts.size(), {0, 0, 0});
    std::vector<V3> tAcc(verts.size(), {0, 0, 0});
    for (size_t k = 0; k + 2 < indices.size(); k += 3) {
      uint32_t i0 = indices[k], i1 = indices[k + 1], i2 = indices[k + 2];
      const auto &v0 = verts[i0];
      const auto &v1 = verts[i1];
      const auto &v2 = verts[i2];
      V3 e1 = v1.pos - v0.pos;
      V3 e2 = v2.pos - v0.pos;
      V3 fn = cross(e1, e2);
      nAcc[i0] = nAcc[i0] + fn;
      nAcc[i1] = nAcc[i1] + fn;
      nAcc[i2] = nAcc[i2] + fn;

      float du1 = v1.u - v0.u, dv1 = v1.v - v0.v;
      float du2 = v2.u - v0.u, dv2 = v2.v - v0.v;
      float det = du1 * dv2 - du2 * dv1;
      if (std::abs(det) > 1e-8f) {
        float inv = 1.f / det;
        V3 tan = (e1 * dv2 - e2 * dv1) * inv;
        tAcc[i0] = tAcc[i0] + tan;
        tAcc[i1] = tAcc[i1] + tan;
        tAcc[i2] = tAcc[i2] + tan;
      }
    }
    for (size_t i = 0; i < verts.size(); ++i) {
      V3 n = cliff_flight::safeUnit(nAcc[i], verts[i].normal);
      if (cliff_flight::length(n) < 0.5f)
        n = {0, 1, 0};
      verts[i].normal = n;
      V3 t = tAcc[i] - n * dot(tAcc[i], n);
      if (cliff_flight::length(t) < 1e-4f) {
        V3 ref = std::abs(n.y) < 0.9f ? V3{0, 1, 0} : V3{1, 0, 0};
        t = cross(ref, n);
      }
      t = cliff_flight::safeUnit(t, {1, 0, 0});
      verts[i].tx = t.x;
      verts[i].ty = t.y;
      verts[i].tz = t.z;
      verts[i].tw = 1.f;
    }
  }
};

// Build deterministic 256x256 procedural PBR texture triplet (Albedo sRGB,
// Normal linear, ORM linear) tailored to each desert fauna species' anatomy.
inline void generateSpeciesTextures(creature::DesertRigKind kind,
                                    pbr_asset::PreparedUpload &up) {
  constexpr uint32_t W = 256, H = 256;
  pbr_asset::DecodedTexture alb{W, H, std::vector<uint8_t>(size_t(W) * H * 4u)};
  pbr_asset::DecodedTexture nrm{W, H, std::vector<uint8_t>(size_t(W) * H * 4u)};
  pbr_asset::DecodedTexture orm{W, H, std::vector<uint8_t>(size_t(W) * H * 4u)};

  std::vector<float> heightMap(size_t(W) * H, 0.5f);

  auto mix3 = [](V3 a, V3 b, float t) -> V3 {
    t = std::clamp(t, 0.f, 1.f);
    return a * (1.f - t) + b * t;
  };
  auto ss = creature::desert_detail::smoothstep;

  for (uint32_t y = 0; y < H; ++y) {
    float v = (float(y) + 0.5f) / float(H);
    for (uint32_t x = 0; x < W; ++x) {
      float u = (float(x) + 0.5f) / float(W);
      size_t idx = size_t(y) * W + x;
      float n1 = fbm(u * 14.f, v * 14.f);
      float nFine = vnoise(u * 64.f, v * 48.f);

      V3 col{0.6f, 0.5f, 0.4f};
      float rough = 0.78f;
      float ao = 0.92f;
      float metal = 0.f;
      float hVal = 0.5f;

      // Angular position around lofted tube: sin(2*pi*u) == +1 dorsal top, -1 belly
      float sa = std::sin(u * 2.f * cliff_flight::pi);
      float dorsal = ss(-0.15f, 0.65f, sa);
      float belly = ss(0.15f, -0.70f, sa);

      if (kind == creature::DesertRigKind::DesertOryx) {
        // Erg Sand-Strider: luminous pale desert-ivory coat, espresso facial bridle,
        // dark flank band, dark lower leg stockings, ringed ebony horns.
        float fur = vnoise(u * 90.f, v * 180.f);
        hVal = 0.5f + 0.16f * (fur - 0.5f) + 0.08f * (n1 - 0.5f);
        if (v < 0.36f) {
          // Torso: pale desert-cream coat with warm sandy back + bold dark flank stripe
          V3 ivory{0.84f, 0.79f, 0.70f};
          V3 warmSand{0.73f, 0.63f, 0.49f};
          V3 darkStripe{0.11f, 0.09f, 0.08f};
          V3 creamBelly{0.90f, 0.87f, 0.81f};
          col = mix3(ivory, warmSand, dorsal * 0.55f);
          col = mix3(col, creamBelly, belly * 0.85f);
          // Crisp iconic Oryx dark lateral flank stripe separating ivory upper coat & belly
          float flankBand = (1.f - ss(0.06f, 0.24f, std::abs(sa + 0.26f))) *
                            ss(0.05f, 0.12f, v) * (1.f - ss(0.28f, 0.34f, v));
          col = mix3(col, darkStripe, flankBand * 0.88f);
          // Narrow dark dorsal spine line
          float spineLine = ss(0.92f, 0.99f, sa);
          col = mix3(col, darkStripe, spineLine * 0.65f);
          col = col * (0.93f + 0.14f * n1);
          rough = 0.82f - 0.06f * fur;
          ao = 0.88f + 0.12f * dorsal;
        } else if (v < 0.58f) {
          // Neck & Head: ivory with iconic dark espresso bridle mask & throat blaze
          V3 ivory{0.86f, 0.82f, 0.75f};
          V3 maskDark{0.09f, 0.075f, 0.065f};
          col = ivory;
          // Dark cheek/eye bridle stripe & forehead patch
          float headZone = ss(0.45f, 0.50f, v);
          float cheekBand = headZone * (1.f - ss(0.08f, 0.28f, std::abs(std::abs(std::cos(u * 2.f * cliff_flight::pi)) - 0.72f)));
          float browPatch = headZone * ss(0.45f, 0.82f, sa) * (1.f - ss(0.53f, 0.57f, v));
          float throatMane = (1.f - headZone) * ss(0.84f, 0.96f, std::abs(sa));
          float m = std::clamp(std::max({cheekBand * 0.85f, browPatch * 0.90f, throatMane * 0.72f}), 0.f, 1.f);
          col = mix3(col, maskDark, m) * (0.94f + 0.12f * n1);
          rough = 0.80f;
        } else if (v < 0.78f) {
          // Slender legs: ivory upper -> espresso stockings -> dark glossy hooves
          float legT = (v - 0.58f) / 0.20f;
          V3 upper{0.82f, 0.76f, 0.66f};
          V3 stocking{0.12f, 0.095f, 0.08f};
          V3 hoof{0.05f, 0.045f, 0.04f};
          float stockMask = ss(0.28f, 0.45f, legT) * (1.f - ss(0.78f, 0.88f, legT));
          float hoofMask = ss(0.86f, 0.93f, legT);
          col = mix3(upper, stocking, stockMask);
          col = mix3(col, hoof, hoofMask) * (0.92f + 0.16f * nFine);
          rough = mix3({0.80f, 0, 0}, {0.32f, 0, 0}, hoofMask).x;
        } else if (v < 0.90f) {
          // Ringed ebony spear horns!
          float hornT = (v - 0.78f) / 0.12f;
          float rings = 0.5f + 0.5f * std::sin(hornT * 95.f);
          float ringMask = 1.f - ss(0.65f, 0.92f, hornT);
          V3 ebony{0.075f, 0.068f, 0.060f};
          V3 ridgeTan{0.18f, 0.155f, 0.125f};
          col = mix3(ebony, ridgeTan, rings * ringMask * 0.55f);
          hVal = 0.5f + 0.40f * (rings - 0.5f) * ringMask;
          rough = 0.44f - 0.12f * (1.f - ringMask);
          ao = 0.78f + 0.22f * rings;
        } else {
          // Glossy dark eyes, nostrils & black tufted tail brush
          col = {0.045f, 0.038f, 0.034f};
          rough = (u < 0.5f) ? 0.12f : 0.85f;
        }
      } else if (kind == creature::DesertRigKind::CanyonLizard) {
        // Canyon Frilled Monitor: sandstone-terracotta pebbled scales, dark dorsal
        // cross-bands, crimson-ochre pleated canyon frill, amber reptile eyes.
        float scaleX = u * 44.f, scaleY = v * 44.f;
        float cellRow = std::floor(scaleY);
        float sx = scaleX + 0.5f * std::fmod(cellRow, 2.f);
        float fx = sx - std::floor(sx) - 0.5f;
        float fy = scaleY - std::floor(scaleY) - 0.5f;
        float pebble = std::clamp(1.f - 1.85f * std::hypot(fx, fy), 0.f, 1.f);
        hVal = 0.35f + 0.55f * pebble;

        if (v < 0.44f) {
          // Banded sandstone-ochre monitor torso
          V3 sandstone{0.62f, 0.41f, 0.23f};
          V3 burntBand{0.22f, 0.13f, 0.085f};
          V3 creamBelly{0.78f, 0.68f, 0.52f};
          V3 ocelli{0.84f, 0.64f, 0.34f};
          float bands = 0.5f + 0.5f * std::sin(v * 72.f + n1 * 2.4f);
          float bandMask = ss(0.58f, 0.86f, bands) * dorsal;
          float spot = ss(0.72f, 0.88f, vnoise(u * 26.f, v * 26.f)) * dorsal;
          col = mix3(sandstone, burntBand, bandMask * 0.78f);
          col = mix3(col, ocelli, spot * 0.55f);
          col = mix3(col, creamBelly, belly * 0.82f);
          col = col * (0.80f + 0.28f * pebble);
          rough = 0.52f - 0.14f * pebble;
          ao = 0.72f + 0.28f * pebble;
        } else if (v < 0.68f) {
          // Pleated terracotta-crimson & golden-ochre neck frill!
          float frillT = (v - 0.44f) / 0.24f;
          float pleat = 0.5f + 0.5f * std::sin(u * 56.f);
          V3 crimson{0.68f, 0.22f, 0.11f};
          V3 ochre{0.82f, 0.52f, 0.20f};
          V3 darkRim{0.18f, 0.08f, 0.06f};
          col = mix3(ochre, crimson, ss(0.15f, 0.75f, frillT) * (0.45f + 0.55f * pleat));
          col = mix3(col, darkRim, ss(0.84f, 0.98f, frillT) * 0.75f);
          hVal = 0.35f + 0.50f * pleat;
          rough = 0.56f;
          ao = 0.75f + 0.25f * pleat;
        } else if (v < 0.88f) {
          // Banded muscular legs, claws, and ringed whip tail
          float bands = 0.5f + 0.5f * std::sin(v * 90.f);
          V3 tan{0.58f, 0.39f, 0.22f};
          V3 umber{0.19f, 0.12f, 0.08f};
          col = mix3(tan, umber, ss(0.45f, 0.82f, bands) * 0.72f) * (0.82f + 0.24f * pebble);
          rough = 0.54f - 0.10f * pebble;
          ao = 0.76f + 0.24f * pebble;
        } else {
          // Amber reptile eyes + dark claws
          col = (u < 0.5f) ? V3{0.86f, 0.58f, 0.10f} : V3{0.08f, 0.06f, 0.05f};
          rough = (u < 0.5f) ? 0.14f : 0.45f;
        }
      } else if (kind == creature::DesertRigKind::DesertRaptor) {
        // Thermal Desert Raptor (Red-tailed Mesa Hawk): warm chestnut-umber dorsal
        // plumage, creamy-buff dark-barred underwings, dark slotted primary tips,
        // unmistakable brick-rufous fanned tail, yellow cere & hooked dark beak.
        float barb = 0.5f + 0.5f * std::sin(u * 140.f + v * 32.f);
        hVal = 0.45f + 0.22f * (barb - 0.5f) + 0.12f * (n1 - 0.5f);

        if (v < 0.34f) {
          // Torso & head: chestnut-brown crown/back, creamy dark-streaked breast
          V3 umberBack{0.28f, 0.17f, 0.10f};
          V3 buffBreast{0.84f, 0.75f, 0.58f};
          V3 streak{0.20f, 0.12f, 0.07f};
          float bellyBand = ss(0.10f, 0.24f, v) * (1.f - ss(0.24f, 0.32f, v)) *
                            ss(0.48f, 0.78f, vnoise(u * 38.f, v * 22.f));
          col = mix3(buffBreast, umberBack, dorsal * 0.92f);
          col = mix3(col, streak, bellyBand * (1.f - dorsal) * 0.72f);
          col = col * (0.90f + 0.20f * n1);
          rough = 0.72f;
        } else if (v < 0.64f) {
          // Wings: rich umber coverts, buff dark-barred flight feathers, dark slotted tips
          float spanT = (v - 0.34f) / 0.30f;
          V3 covert{0.30f, 0.18f, 0.10f};
          V3 buffVane{0.76f, 0.64f, 0.44f};
          V3 darkTip{0.10f, 0.08f, 0.07f};
          float bars = ss(0.45f, 0.78f, 0.5f + 0.5f * std::sin(u * 36.f));
          col = mix3(covert, mix3(buffVane, darkTip, bars * 0.55f), ss(0.20f, 0.75f, spanT));
          col = mix3(col, darkTip, ss(0.72f, 0.95f, spanT) * 0.88f);
          float featherRidges = 0.5f + 0.5f * std::sin(spanT * 52.f);
          hVal = 0.42f + 0.30f * featherRidges;
          rough = 0.70f;
          ao = 0.80f + 0.20f * featherRidges;
        } else if (v < 0.84f) {
          // Iconic Red-Tailed Hawk brick-rufous fanned tail with dark subterminal band!
          float tailT = (v - 0.64f) / 0.20f;
          V3 rufous{0.58f, 0.20f, 0.095f};
          V3 paleTip{0.82f, 0.72f, 0.56f};
          V3 subBand{0.10f, 0.06f, 0.05f};
          col = rufous * (0.90f + 0.20f * barb);
          float band = ss(0.76f, 0.82f, tailT) * (1.f - ss(0.89f, 0.94f, tailT));
          col = mix3(col, subBand, band * 0.85f);
          col = mix3(col, paleTip, ss(0.93f, 0.99f, tailT) * 0.80f);
          rough = 0.68f;
        } else {
          // Yellow cere & tarsus (u < 0.38), hooked dark beak/talons (0.38..0.72), amber eye (>0.72)
          if (u < 0.38f) {
            col = {0.86f, 0.68f, 0.14f};
            rough = 0.48f;
          } else if (u < 0.72f) {
            col = {0.09f, 0.085f, 0.08f};
            rough = 0.32f;
          } else {
            col = {0.90f, 0.62f, 0.08f};
            rough = 0.10f;
          }
        }
      } else {
        // Dune Kit-Fox: warm sun-bleached sand-buff fur, creamy inner ears & chest,
        // subtle rufous dorsal wash, plush sandy tail with charcoal-black brush tip!
        float fur = vnoise(u * 100.f, v * 160.f);
        hVal = 0.5f + 0.18f * (fur - 0.5f) + 0.08f * (n1 - 0.5f);
        if (v < 0.42f) {
          V3 sandBuff{0.78f, 0.62f, 0.42f};
          V3 rufousBack{0.64f, 0.43f, 0.25f};
          V3 cream{0.91f, 0.85f, 0.73f};
          col = mix3(sandBuff, rufousBack, dorsal * 0.52f);
          col = mix3(col, cream, belly * 0.85f);
          col = col * (0.92f + 0.16f * n1);
          rough = 0.85f;
          ao = 0.86f + 0.14f * dorsal;
        } else if (v < 0.64f) {
          // Face & Oversized Cupped Ears: warm sandy outer, velvety cream inner
          V3 earOuter{0.72f, 0.54f, 0.35f};
          V3 earInner{0.92f, 0.85f, 0.74f};
          V3 earTip{0.46f, 0.32f, 0.21f};
          float earT = (v - 0.42f) / 0.22f;
          col = mix3(earInner, earOuter, ss(0.45f, 0.55f, u));
          col = mix3(col, earTip, ss(0.75f, 0.98f, earT) * 0.55f);
          col = col * (0.94f + 0.12f * fur);
          rough = 0.86f;
        } else if (v < 0.82f) {
          // Slender agile desert legs & pale sandy paws
          V3 legSand{0.76f, 0.60f, 0.41f};
          V3 pawCream{0.88f, 0.81f, 0.68f};
          float legT = (v - 0.64f) / 0.18f;
          col = mix3(legSand, pawCream, ss(0.65f, 0.95f, legT)) * (0.92f + 0.16f * fur);
          rough = 0.84f;
        } else if (v < 0.94f) {
          // Bushy tufted tail -> distinctive charcoal-black brush tip!
          float tailT = (v - 0.82f) / 0.12f;
          V3 sandTail{0.77f, 0.61f, 0.41f};
          V3 blackTip{0.085f, 0.075f, 0.070f};
          col = mix3(sandTail, blackTip, ss(0.56f, 0.84f, tailT)) * (0.90f + 0.20f * fur);
          rough = 0.86f;
        } else {
          // Expressive dark fox eyes & black nose tip
          col = {0.045f, 0.038f, 0.035f};
          rough = 0.14f;
        }
      }

      heightMap[idx] = hVal;
      alb.rgba[idx * 4u + 0u] = toSrgbByte(col.x);
      alb.rgba[idx * 4u + 1u] = toSrgbByte(col.y);
      alb.rgba[idx * 4u + 2u] = toSrgbByte(col.z);
      alb.rgba[idx * 4u + 3u] = 255u;

      orm.rgba[idx * 4u + 0u] = toByte(ao);
      orm.rgba[idx * 4u + 1u] = toByte(rough);
      orm.rgba[idx * 4u + 2u] = toByte(metal);
      orm.rgba[idx * 4u + 3u] = 255u;
    }
  }

  // Sobel tangent-space normal map from heightMap
  for (uint32_t y = 0; y < H; ++y) {
    uint32_t ym = (y + H - 1u) % H, yp = (y + 1u) % H;
    for (uint32_t x = 0; x < W; ++x) {
      uint32_t xm = (x + W - 1u) % W, xp = (x + 1u) % W;
      float dx = (heightMap[size_t(y) * W + xp] - heightMap[size_t(y) * W + xm]) * 2.2f;
      float dy = (heightMap[size_t(yp) * W + x] - heightMap[size_t(ym) * W + x]) * 2.2f;
      V3 n = cliff_flight::safeUnit({-dx, -dy, 1.f}, {0, 0, 1});
      size_t idx = size_t(y) * W + x;
      nrm.rgba[idx * 4u + 0u] = toByte(n.x * 0.5f + 0.5f);
      nrm.rgba[idx * 4u + 1u] = toByte(n.y * 0.5f + 0.5f);
      nrm.rgba[idx * 4u + 2u] = toByte(n.z * 0.5f + 0.5f);
      nrm.rgba[idx * 4u + 3u] = 255u;
    }
  }

  up.package.textures = {
      {W, H, 4u, true, {}},
      {W, H, 4u, false, {}},
      {W, H, 4u, false, {}},
  };
  up.textures = {std::move(alb), std::move(nrm), std::move(orm)};
}

inline void buildOryxMesh(SculptBuilder &b) {
  // 1. Athletic vaulted desert oryx torso, arched neck & sculpted antelope head
  b.addLoft({
      {{0, 0.99f, 0.66f}, 0.085f, 0.082f, 0.075f, 0.02f, 1, 1, 0.f, 0.f, 0.f},
      {{0, 1.05f, 0.54f}, 0.195f, 0.165f, 0.185f, 0.07f, 1, 1, 0.f, 0.01f, 0.f},
      {{0, 1.06f, 0.30f}, 0.215f, 0.180f, 0.225f, 0.14f, 1, 0, 0.55f, 0.01f, 0.f},
      {{0, 1.06f, 0.02f}, 0.220f, 0.190f, 0.240f, 0.21f, 0, 2, 0.65f, 0.02f, 0.f},
      {{0, 1.11f, -0.24f}, 0.235f, 0.235f, 0.265f, 0.28f, 2, 3, 0.75f, 0.042f, 0.f},
      {{0, 1.13f, -0.44f}, 0.205f, 0.220f, 0.245f, 0.34f, 3, 3, 0.f, 0.032f, 0.f},
      // Arched neck with upright dorsal mane ridge
      {{0, 1.25f, -0.52f}, 0.140f, 0.158f, 0.160f, 0.39f, 3, 4, 0.52f, 0.036f, 0.f},
      {{0, 1.40f, -0.62f}, 0.112f, 0.130f, 0.125f, 0.43f, 4, 4, 0.f, 0.028f, 0.f},
      // Sculpted antelope skull, cheek bridge & tapered muzzle
      {{0, 1.54f, -0.72f}, 0.105f, 0.116f, 0.106f, 0.47f, 4, 5, 0.75f, 0.f, 0.f},
      {{0, 1.56f, -0.80f}, 0.095f, 0.096f, 0.092f, 0.50f, 5, 5, 0.f, 0.f, 0.f},
      {{0, 1.53f, -0.92f}, 0.068f, 0.066f, 0.064f, 0.53f, 5, 5, 0.f, 0.f, 0.f},
      {{0, 1.48f, -1.04f}, 0.046f, 0.044f, 0.042f, 0.56f, 5, 5, 0.f, 0.f, 0.f},
  }, 18, true, true);

  // Smooth muscular shoulder & haunch flares so legs blend organically into torso
  b.addEllipsoid({-0.140f, 0.96f, -0.35f}, {0.092f, 0.135f, 0.135f}, 3, 0.25f, 0.28f, 6, 10);
  b.addEllipsoid({0.140f, 0.96f, -0.35f}, {0.092f, 0.135f, 0.135f}, 3, 0.25f, 0.28f, 6, 10);
  b.addEllipsoid({-0.145f, 0.96f, 0.46f}, {0.098f, 0.145f, 0.160f}, 1, 0.25f, 0.10f, 6, 10);
  b.addEllipsoid({0.145f, 0.96f, 0.46f}, {0.098f, 0.145f, 0.160f}, 1, 0.25f, 0.10f, 6, 10);

  // Dark glossy eyes & nose tip
  b.addEllipsoid({-0.078f, 1.575f, -0.82f}, {0.020f, 0.019f, 0.020f}, 5, 0.25f, 0.94f, 6, 8);
  b.addEllipsoid({0.078f, 1.575f, -0.82f}, {0.020f, 0.019f, 0.020f}, 5, 0.25f, 0.94f, 6, 8);
  b.addEllipsoid({0.f, 1.478f, -1.055f}, {0.030f, 0.024f, 0.020f}, 5, 0.75f, 0.95f, 5, 8);

  // Pointed alert ears
  for (int side = 0; side < 2; ++side) {
    float s = side ? 1.f : -1.f;
    b.addBlade({s * 0.072f, 1.60f, -0.71f}, {s * 0.21f, 1.72f, -0.65f},
               {0, 0.1f, 1.f}, {s * 0.2f, 0.95f, 0.2f},
               0.026f, 0.042f, 0.008f, 0.010f, 0.014f, 0.012f,
               5, 5, 0.05f, 0.45f, 0.46f, 0.54f, 5, 3);
  }

  // Dramatic 0.96 m gently swept ringed ebony oryx spear horns!
  for (int side = 0; side < 2; ++side) {
    float s = side ? 1.f : -1.f;
    uint16_t hJoint = side ? 7 : 6;
    std::vector<LoftRing> hr;
    for (int k = 0; k <= 16; ++k) {
      float t = float(k) / 16.f;
      float arch = std::sin(t * cliff_flight::pi) * 0.078f;
      V3 c{s * (0.040f + 0.098f * t),
           1.630f + 0.62f * t + arch,
           -0.750f + 0.70f * t};
      float baseR = 0.032f * (1.f - 0.85f * std::pow(t, 0.85f));
      float ringBump = (t < 0.68f) ? (1.f + 0.15f * std::sin(t * 96.f)) : 1.f;
      float r = std::max(0.0045f, baseR * ringBump);
      hr.push_back({c, r, r, r, 0.79f + 0.10f * t, 5, hJoint, std::min(1.f, t * 1.4f), 0.f, 0.f});
    }
    b.addLoft(hr, 10, false, true);
  }

  // Flowing tail with dark tufted brush tip
  b.addLoft({
      {{0, 1.02f, 0.64f}, 0.034f, 0.034f, 0.034f, 0.06f, 1, 8, 0.5f, 0.f, 0.f},
      {{0, 0.88f, 0.70f}, 0.024f, 0.024f, 0.024f, 0.08f, 8, 8, 0.f, 0.f, 0.f},
      {{0, 0.72f, 0.73f}, 0.022f, 0.022f, 0.022f, 0.92f, 8, 9, 0.55f, 0.f, 0.f},
      {{0, 0.56f, 0.75f}, 0.048f, 0.048f, 0.048f, 0.95f, 9, 9, 0.f, 0.f, 0.f},
      {{0, 0.44f, 0.76f}, 0.018f, 0.018f, 0.018f, 0.97f, 9, 9, 0.f, 0.f, 0.f},
  }, 10, true, true);

  // 4 slender articulated legs with sculpted cloven hooves flush at y = 0
  auto addLeg = [&](float sx, bool front, uint16_t j0, uint16_t j1, uint16_t j2) {
    float zTop = front ? -0.37f : 0.47f;
    float zMid = front ? -0.23f : 0.65f;
    float zBot = front ? -0.37f : 0.52f;
    float xTop = sx * (front ? 0.145f : 0.155f);
    float xMid = sx * (front ? 0.132f : 0.142f);
    float xBot = sx * (front ? 0.125f : 0.135f);
    b.addLoft({
        {{xTop, front ? 0.94f : 0.96f, zTop}, front ? 0.088f : 0.105f, front ? 0.095f : 0.120f, front ? 0.085f : 0.110f, 0.59f, j0, j0, 0.f, 0.f, 0.f},
        {{xMid * 1.03f, 0.67f, (zTop + zMid) * 0.5f}, 0.056f, 0.062f, 0.058f, 0.63f, j0, j1, 0.35f, 0.f, 0.f},
        {{xMid, 0.47f, zMid}, 0.040f, 0.044f, 0.042f, 0.67f, j0, j1, 0.90f, 0.f, 0.f},
        {{(xMid + xBot) * 0.5f, 0.24f, (zMid + zBot) * 0.5f}, 0.030f, 0.032f, 0.032f, 0.71f, j1, j2, 0.45f, 0.f, 0.f},
        {{xBot, 0.075f, zBot - 0.01f}, 0.032f, 0.036f, 0.034f, 0.745f, j1, j2, 0.88f, 0.f, 0.f},
        {{xBot, 0.006f, zBot - 0.025f}, 0.038f, 0.044f, 0.042f, 0.775f, j2, j2, 0.f, 0.f, 0.f},
    }, 10, true, true, {0, 0, -1});
  };
  addLeg(-1.f, true, 10, 11, 12);
  addLeg(1.f, true, 13, 14, 15);
  addLeg(-1.f, false, 16, 17, 18);
  addLeg(1.f, false, 19, 20, 21);
}

inline void buildLizardMesh(SculptBuilder &b) {
  // 1. Muscular monitor body, integrated gular throat dewlap, wedge skull & whip tail
  b.addLoft({
      {{0, 0.024f, 0.82f}, 0.010f, 0.010f, 0.009f, 0.84f, 10, 10, 0.f, 0.004f, 0.2f},
      {{0, 0.044f, 0.66f}, 0.021f, 0.022f, 0.018f, 0.80f, 9, 10, 0.45f, 0.007f, 0.2f},
      {{0, 0.072f, 0.48f}, 0.035f, 0.036f, 0.028f, 0.76f, 8, 9, 0.40f, 0.010f, 0.2f},
      {{0, 0.104f, 0.30f}, 0.052f, 0.050f, 0.040f, 0.72f, 7, 8, 0.30f, 0.012f, 0.2f},
      {{0, 0.132f, 0.14f}, 0.072f, 0.064f, 0.052f, 0.38f, 1, 7, 0.25f, 0.016f, 0.35f},
      {{0, 0.150f, -0.04f}, 0.092f, 0.074f, 0.058f, 0.28f, 0, 2, 0.55f, 0.020f, 0.40f},
      {{0, 0.156f, -0.22f}, 0.086f, 0.072f, 0.056f, 0.18f, 2, 3, 0.80f, 0.018f, 0.35f},
      // Muscular neck with smoothly integrated expandable gular throat keel (ryBot deepened)
      {{0, 0.175f, -0.32f}, 0.066f, 0.056f, 0.068f, 0.13f, 3, 4, 0.65f, 0.015f, 0.15f},
      {{0, 0.186f, -0.39f}, 0.064f, 0.052f, 0.066f, 0.10f, 4, 5, 0.55f, 0.012f, 0.15f},
      // Angular flattened wedge monitor skull & tapered snout
      {{0, 0.198f, -0.46f}, 0.064f, 0.048f, 0.044f, 0.07f, 4, 6, 0.85f, 0.008f, 0.30f},
      {{0, 0.194f, -0.56f}, 0.042f, 0.030f, 0.026f, 0.04f, 6, 6, 0.f, 0.f, 0.35f},
      {{0, 0.186f, -0.64f}, 0.018f, 0.015f, 0.013f, 0.02f, 6, 6, 0.f, 0.f, 0.35f},
  }, 18, true, true);

  // Sculpted pleated terracotta-crimson canyon frill collar fanning cleanly from jaw hinge!
  for (int lobe = -4; lobe <= 4; ++lobe) {
    if (lobe == 0)
      continue;
    float s = (lobe < 0) ? -1.f : 1.f;
    float idx = float(std::abs(lobe) - 1) / 3.f; // 0 (dorsal) .. 1 (ventral jaw)
    float ang = (0.14f + 0.78f * idx) * cliff_flight::pi * 0.52f;
    V3 dir{s * std::cos(ang * 0.62f), std::sin(0.78f - ang * 0.92f), 0.44f};
    dir = cliff_flight::safeUnit(dir, {s, 0.25f, 0.44f});
    V3 baseP{s * 0.042f, 0.182f - 0.036f * idx, -0.375f};
    V3 tipP = baseP + dir * (0.115f + 0.024f * std::sin(idx * cliff_flight::pi));
    V3 wAx = cliff_flight::safeUnit(cross(dir, {0, 0, -1}), {0, 1, 0});
    b.addBlade(baseP, tipP, wAx, {0, 0, -1},
               0.022f, 0.040f, 0.018f, 0.007f, 0.016f, 0.005f,
               4, 5, 0.05f, 0.95f, 0.46f, 0.66f, 5, 3);
  }

  // Amber reptile eyes with crisp dark inner pupils beneath brow ridges
  b.addEllipsoid({-0.046f, 0.212f, -0.48f}, {0.013f, 0.012f, 0.014f}, 6, 0.25f, 0.94f, 5, 8);
  b.addEllipsoid({0.046f, 0.212f, -0.48f}, {0.013f, 0.012f, 0.014f}, 6, 0.25f, 0.94f, 5, 8);
  b.addEllipsoid({-0.056f, 0.212f, -0.484f}, {0.004f, 0.007f, 0.006f}, 6, 0.75f, 0.94f, 4, 6);
  b.addEllipsoid({0.056f, 0.212f, -0.484f}, {0.004f, 0.007f, 0.006f}, 6, 0.75f, 0.94f, 4, 6);

  // 4 splayed muscular crawling legs + splayed clawed toes flush at y = 0
  auto addSplayedLeg = [&](float sx, bool front, uint16_t j0, uint16_t j1,
                           uint16_t j2, uint16_t j3) {
    V3 p0{sx * (front ? 0.065f : 0.062f), front ? 0.135f : 0.122f, front ? -0.22f : 0.14f};
    V3 p1{sx * 0.155f, front ? 0.125f : 0.112f, front ? -0.20f : 0.17f};
    V3 p2{sx * (front ? 0.175f : 0.178f), 0.055f, front ? -0.24f : 0.13f};
    V3 p3{sx * (front ? 0.185f : 0.192f), 0.014f, front ? -0.28f : 0.10f};
    b.addLoft({
        {p0, 0.040f, 0.036f, 0.034f, 0.70f, j0, j0, 0.f, 0.f, 0.f},
        {p1, 0.032f, 0.030f, 0.028f, 0.75f, j0, j1, 0.80f, 0.f, 0.f},
        {p2, 0.025f, 0.024f, 0.022f, 0.80f, j1, j2, 0.85f, 0.f, 0.f},
        {p3, 0.030f, 0.018f, 0.014f, 0.85f, j2, j3, 0.90f, 0.f, 0.f},
    }, 10, true, true, {0, 1, 0});
    // 4 splayed clawed reptile toes fanning forward/outward from foot
    for (int t = -1; t <= 2; ++t) {
      float spread = (float(t) - 0.5f) * 0.38f;
      V3 dir{sx * 0.35f + std::sin(spread) * 0.65f, -0.18f, -std::cos(spread) * 0.85f};
      dir = cliff_flight::safeUnit(dir, {0, 0, -1});
      b.addLoft({
          {p3, 0.011f, 0.010f, 0.008f, 0.84f, j3, j3, 0.f, 0.f, 0.f},
          {p3 + dir * 0.055f, 0.007f, 0.007f, 0.006f, 0.86f, j3, j3, 0.f, 0.f, 0.f},
          {p3 + dir * 0.082f + V3{0, -0.006f, 0}, 0.003f, 0.003f, 0.003f, 0.94f, j3, j3, 0.f, 0.f, 0.f},
      }, 6, false, true);
    }
  };
  addSplayedLeg(-1.f, true, 11, 12, 13, 14);
  addSplayedLeg(1.f, true, 15, 16, 17, 18);
  addSplayedLeg(-1.f, false, 19, 20, 21, 22);
  addSplayedLeg(1.f, false, 23, 24, 25, 26);
}

inline void buildRaptorMesh(SculptBuilder &b) {
  // 1. Streamlined aerodynamic hawk torso, deep sternum keel, neck & head
  b.addLoft({
      {{0, 0.23f, 0.24f}, 0.044f, 0.036f, 0.036f, 0.04f, 1, 5, 0.5f, 0.f, 0.f},
      {{0, 0.235f, 0.10f}, 0.088f, 0.072f, 0.078f, 0.11f, 1, 0, 0.55f, 0.f, 0.f},
      {{0, 0.245f, -0.04f}, 0.106f, 0.088f, 0.105f, 0.18f, 0, 2, 0.65f, 0.f, 0.f},
      {{0, 0.262f, -0.17f}, 0.095f, 0.080f, 0.092f, 0.24f, 2, 2, 0.f, 0.f, 0.f},
      {{0, 0.282f, -0.27f}, 0.062f, 0.056f, 0.056f, 0.28f, 2, 3, 0.75f, 0.f, 0.f},
      {{0, 0.302f, -0.35f}, 0.056f, 0.054f, 0.048f, 0.31f, 3, 4, 0.85f, 0.f, 0.f},
      {{0, 0.296f, -0.41f}, 0.034f, 0.032f, 0.028f, 0.33f, 4, 4, 0.f, 0.f, 0.f},
  }, 16, true, true);

  // Bright yellow cere + fierce hooked dark raptor beak!
  b.addLoft({
      {{0, 0.295f, -0.405f}, 0.024f, 0.024f, 0.020f, 0.88f, 4, 4, 0.f, 0.f, 0.f},
      {{0, 0.290f, -0.445f}, 0.017f, 0.018f, 0.014f, 0.90f, 4, 4, 0.f, 0.f, 0.f},
      {{0, 0.268f, -0.478f}, 0.010f, 0.014f, 0.008f, 0.93f, 4, 4, 0.f, 0.f, 0.f},
      {{0, 0.244f, -0.474f}, 0.003f, 0.004f, 0.003f, 0.95f, 4, 4, 0.f, 0.f, 0.f},
  }, 8, false, true, {0, 1, 0}, 0.15f, 0.65f);

  // Fierce golden-amber raptor eyes
  b.addEllipsoid({-0.044f, 0.315f, -0.37f}, {0.013f, 0.013f, 0.014f}, 4, 0.85f, 0.92f, 5, 8);
  b.addEllipsoid({0.044f, 0.315f, -0.37f}, {0.013f, 0.013f, 0.014f}, 4, 0.85f, 0.92f, 5, 8);

  // Wide outstretched cambered airfoil wings along the 4-bone wing chain!
  for (int side = 0; side < 2; ++side) {
    float s = side ? 1.f : -1.f;
    uint16_t w0 = side ? 13 : 9;
    uint16_t w1 = side ? 14 : 10;
    uint16_t w2 = side ? 15 : 11;
    uint16_t w3 = side ? 16 : 12;

    // Inner wing: shoulder -> elbow -> wrist (thick cambered airfoil shell)
    b.addBlade({s * 0.08f, 0.265f, -0.05f}, {s * 0.36f, 0.280f, -0.02f},
               {0, 0, 1}, {0, 1, 0},
               0.155f, 0.175f, 0.165f, 0.024f, 0.018f, 0.014f,
               w0, w1, 0.05f, 0.95f, 0.35f, 0.45f, 6, 5);
    b.addBlade({s * 0.35f, 0.280f, -0.02f}, {s * 0.65f, 0.292f, -0.05f},
               {0, 0, 1}, {0, 1, 0},
               0.165f, 0.155f, 0.130f, 0.018f, 0.014f, 0.012f,
               w1, w2, 0.05f, 0.95f, 0.45f, 0.55f, 6, 5);
    // Outer wing hand + leading primary airfoil
    b.addBlade({s * 0.63f, 0.292f, -0.05f}, {s * 0.86f, 0.305f, -0.04f},
               {0, 0, 1}, {0, 1, 0},
               0.125f, 0.105f, 0.058f, 0.012f, 0.010f, 0.008f,
               w2, w3, 0.05f, 0.95f, 0.55f, 0.61f, 5, 4);

    // 5 sculpted slotted "finger" primary wingtip feathers fanning out!
    for (int f = 0; f < 5; ++f) {
      float ff = float(f) / 4.f;
      V3 rootP{s * (0.74f + 0.08f * (1.f - ff)), 0.302f, -0.10f + 0.14f * ff};
      V3 tipP{s * (1.03f - 0.10f * ff), 0.335f + 0.022f * (1.f - ff), -0.15f + 0.28f * ff};
      b.addBlade(rootP, tipP, {0, 0, 1}, {0, 1, 0},
                 0.022f, 0.020f, 0.007f, 0.005f, 0.012f, 0.004f,
                 w2, w3, 0.05f, 0.95f, 0.58f, 0.635f, 4, 2);
    }
  }

  // 7 overlapping sculpted brick-rufous fanned red-tailed hawk rectrix feathers!
  for (int f = -3; f <= 3; ++f) {
    float frac = float(f) / 3.f;
    uint16_t tJ = (f < 0) ? 6 : (f > 0 ? 8 : 7);
    V3 baseP{frac * 0.032f, 0.232f + 0.003f * (1.f - std::abs(frac)), 0.21f};
    V3 tipP{frac * 0.175f, 0.230f, 0.485f - 0.035f * frac * frac};
    b.addBlade(baseP, tipP, {1, 0, 0}, {0, 1, 0},
               0.026f, 0.038f, 0.030f, 0.006f, 0.006f, 0.003f,
               5, tJ, 0.1f, 0.9f, 0.65f, 0.835f, 5, 3);
  }

  // Feathered legs, scaly yellow tarsus & curved grasping talons
  for (int side = 0; side < 2; ++side) {
    float s = side ? 1.f : -1.f;
    uint16_t j0 = side ? 20 : 17;
    uint16_t j1 = side ? 21 : 18;
    uint16_t j2 = side ? 22 : 19;
    b.addLoft({
        {{s * 0.058f, 0.205f, 0.055f}, 0.038f, 0.038f, 0.038f, 0.20f, j0, j0, 0.f, 0.f, 0.f},
        {{s * 0.060f, 0.105f, 0.088f}, 0.020f, 0.020f, 0.020f, 0.88f, j0, j1, 0.85f, 0.f, 0.f},
        {{s * 0.062f, 0.015f, 0.052f}, 0.015f, 0.015f, 0.015f, 0.88f, j1, j2, 0.90f, 0.f, 0.f},
    }, 8, true, true, {0, 0, -1}, 0.05f, 0.34f);
    // 3 forward + 1 rear curved talons
    for (int t = 0; t < 4; ++t) {
      V3 dir = (t == 3) ? V3{0, -0.25f, 1.f}
                        : V3{(float(t) - 1.f) * 0.38f, -0.25f, -0.92f};
      dir = cliff_flight::safeUnit(dir, {0, 0, -1});
      V3 pFoot{s * 0.062f, 0.014f, 0.052f};
      b.addLoft({
          {pFoot, 0.009f, 0.009f, 0.008f, 0.88f, j2, j2, 0.f, 0.f, 0.f},
          {pFoot + dir * 0.042f, 0.005f, 0.005f, 0.005f, 0.92f, j2, j2, 0.f, 0.f, 0.f},
          {pFoot + dir * 0.060f + V3{0, -0.012f, 0}, 0.002f, 0.002f, 0.002f, 0.94f, j2, j2, 0.f, 0.f, 0.f},
      }, 6, false, true, {0, 1, 0}, 0.42f, 0.68f);
    }
  }
}

inline void buildFoxMesh(SculptBuilder &b) {
  // 1. Slender nimble dune kit-fox torso, soft chest ruff, delicate pointed fox muzzle
  b.addLoft({
      {{0, 0.328f, 0.28f}, 0.058f, 0.058f, 0.052f, 0.04f, 1, 8, 0.25f, 0.f, 0.f},
      {{0, 0.338f, 0.16f}, 0.092f, 0.086f, 0.086f, 0.12f, 1, 0, 0.45f, 0.f, 0.f},
      {{0, 0.348f, -0.02f}, 0.088f, 0.084f, 0.090f, 0.22f, 0, 2, 0.65f, 0.f, 0.f},
      {{0, 0.346f, -0.17f}, 0.098f, 0.092f, 0.105f, 0.32f, 2, 3, 0.78f, 0.f, 0.f},
      {{0, 0.398f, -0.26f}, 0.074f, 0.072f, 0.076f, 0.38f, 3, 4, 0.72f, 0.f, 0.f},
      // Triangular fox head + soft cheek ruff + slender pointed muzzle
      {{0, 0.454f, -0.35f}, 0.078f, 0.066f, 0.064f, 0.41f, 4, 5, 0.85f, 0.f, 0.f},
      {{0, 0.448f, -0.44f}, 0.042f, 0.036f, 0.034f, 0.42f, 5, 5, 0.f, 0.f, 0.f},
      {{0, 0.436f, -0.525f}, 0.020f, 0.018f, 0.016f, 0.42f, 5, 5, 0.f, 0.f, 0.f},
  }, 18, true, true);

  // Smooth muscular fox shoulders & haunches blending legs seamlessly into torso
  b.addEllipsoid({-0.064f, 0.305f, -0.17f}, {0.046f, 0.062f, 0.066f}, 3, 0.25f, 0.30f, 6, 8);
  b.addEllipsoid({0.064f, 0.305f, -0.17f}, {0.046f, 0.062f, 0.066f}, 3, 0.25f, 0.30f, 6, 8);
  b.addEllipsoid({-0.070f, 0.308f, 0.19f}, {0.052f, 0.068f, 0.076f}, 1, 0.25f, 0.14f, 6, 8);
  b.addEllipsoid({0.070f, 0.308f, 0.19f}, {0.052f, 0.068f, 0.076f}, 1, 0.25f, 0.14f, 6, 8);

  // Bright dark fox eyes & pointed black nose button
  b.addEllipsoid({-0.045f, 0.472f, -0.41f}, {0.015f, 0.015f, 0.015f}, 5, 0.5f, 0.96f, 6, 8);
  b.addEllipsoid({0.045f, 0.472f, -0.41f}, {0.015f, 0.015f, 0.015f}, 5, 0.5f, 0.96f, 6, 8);
  b.addEllipsoid({0.f, 0.438f, -0.538f}, {0.014f, 0.012f, 0.012f}, 5, 0.5f, 0.97f, 5, 8);

  // Unmistakable oversized cupped triangular desert kit-fox / fennec ears (~17 cm tall)!
  for (int side = 0; side < 2; ++side) {
    float s = side ? 1.f : -1.f;
    uint16_t eJoint = side ? 7 : 6;
    b.addBlade({s * 0.042f, 0.495f, -0.34f}, {s * 0.132f, 0.658f, -0.305f},
               {s * 0.25f, 0.f, 0.96f}, {s * 0.42f, 0.25f, -0.86f},
               0.036f, 0.064f, 0.010f, 0.009f, 0.016f, 0.022f,
               5, eJoint, 0.05f, 0.95f, 0.43f, 0.63f, 6, 4);
  }

  // Plush cylindrical sandy counterbalance tail blending seamlessly out of pelvis
  b.addLoft({
      {{0, 0.330f, 0.22f}, 0.056f, 0.056f, 0.052f, 0.822f, 1, 8, 0.35f, 0.f, 0.f},
      {{0, 0.322f, 0.35f}, 0.066f, 0.068f, 0.066f, 0.855f, 8, 8, 0.f, 0.f, 0.f},
      {{0, 0.285f, 0.50f}, 0.070f, 0.072f, 0.070f, 0.890f, 8, 9, 0.80f, 0.f, 0.f},
      {{0, 0.250f, 0.63f}, 0.054f, 0.056f, 0.054f, 0.920f, 9, 10, 0.75f, 0.f, 0.f},
      {{0, 0.232f, 0.72f}, 0.018f, 0.018f, 0.018f, 0.935f, 10, 10, 0.f, 0.f, 0.f},
  }, 16, true, true);

  // 4 slender agile fox legs & neat furry paws flush at y = 0
  auto addFoxLeg = [&](float sx, bool front, uint16_t j0, uint16_t j1,
                       uint16_t j2, uint16_t j3) {
    V3 p0{sx * (front ? 0.066f : 0.072f), front ? 0.275f : 0.285f, front ? -0.175f : 0.195f};
    V3 p1{sx * (front ? 0.062f : 0.066f), front ? 0.185f : 0.190f, front ? -0.120f : 0.245f};
    V3 p2{sx * (front ? 0.058f : 0.062f), front ? 0.088f : 0.095f, front ? -0.175f : 0.305f};
    V3 p3{sx * (front ? 0.056f : 0.060f), 0.012f, front ? -0.195f : 0.232f};
    b.addLoft({
        {p0, front ? 0.044f : 0.056f, front ? 0.048f : 0.062f, front ? 0.044f : 0.056f, 0.65f, j0, j0, 0.f, 0.f, 0.f},
        {p1, 0.032f, 0.034f, 0.032f, 0.70f, j0, j1, 0.80f, 0.f, 0.f},
        {p2, 0.024f, 0.026f, 0.024f, 0.75f, j1, j2, 0.85f, 0.f, 0.f},
        {p3 + V3{0, 0.008f, -0.015f}, 0.028f, 0.020f, 0.016f, 0.80f, j2, j3, 0.90f, 0.f, 0.f},
    }, 10, true, true, {0, 0, -1});
  };
  addFoxLeg(-1.f, true, 11, 12, 13, 14);
  addFoxLeg(1.f, true, 15, 16, 17, 18);
  addFoxLeg(-1.f, false, 19, 20, 21, 22);
  addFoxLeg(1.f, false, 23, 24, 25, 26);
}

} // namespace mesh_detail

// Build a complete deterministic GPU-skinned PBR PreparedUpload for any of the
// 4 Desert Point-Skeleton Stage 2 species (zero external disk assets required!).
inline pbr_asset::PreparedUpload buildDesertFaunaUpload(creature::DesertRigKind kind) {
  const auto &def = creature::desertSkeletonDef(kind);
  const auto bind = creature::desert_detail::bindPositions(def);

  mesh_detail::SculptBuilder sb;
  switch (kind) {
  case creature::DesertRigKind::DesertOryx:
    mesh_detail::buildOryxMesh(sb);
    break;
  case creature::DesertRigKind::CanyonLizard:
    mesh_detail::buildLizardMesh(sb);
    break;
  case creature::DesertRigKind::DesertRaptor:
    mesh_detail::buildRaptorMesh(sb);
    break;
  case creature::DesertRigKind::DuneFox:
    mesh_detail::buildFoxMesh(sb);
    break;
  case creature::DesertRigKind::ArmoredDuneBurrower:
  case creature::DesertRigKind::CarapaceSandBeetle:
  case creature::DesertRigKind::DuneStriderSkimmer:
  case creature::DesertRigKind::SunCrestedDesertReptile:
  case creature::DesertRigKind::Count:
    break;
  }
  sb.finalizeNormalsAndTangents();

  pbr_asset::PreparedUpload up{};
  auto &pkg = up.package;
  pkg.flags = pbr_asset::kFlagSkinned;
  pkg.vertices = std::move(sb.verts);
  pkg.skinVertices = std::move(sb.skins);
  pkg.indices = std::move(sb.indices);

  V3 lo{1e9f, 1e9f, 1e9f}, hi{-1e9f, -1e9f, -1e9f};
  for (const auto &v : pkg.vertices) {
    lo.x = std::min(lo.x, v.pos.x);
    lo.y = std::min(lo.y, v.pos.y);
    lo.z = std::min(lo.z, v.pos.z);
    hi.x = std::max(hi.x, v.pos.x);
    hi.y = std::max(hi.y, v.pos.y);
    hi.z = std::max(hi.z, v.pos.z);
  }
  pkg.boundsLow = lo;
  pkg.boundsHigh = hi;
  pkg.center = (lo + hi) * 0.5f;
  pkg.radius = std::max(0.25f, cliff_flight::length((hi - lo) * 0.5f));

  pbr_asset::Part rootPart{};
  rootPart.name = def.species;
  rootPart.parentIndex = -1;
  rootPart.boundsLow = lo;
  rootPart.boundsHigh = hi;
  pkg.parts.push_back(rootPart);

  pbr_asset::Material mat{};
  mat.name = std::string(def.species) + "-mat";
  mat.baseColor = {1.f, 1.f, 1.f, 1.f};
  mat.roughness = 1.f;
  mat.metallic = 0.f;
  mat.normalScale = 1.f;
  mat.occlusionStrength = 1.f;
  mat.albedoTex = 0;
  mat.normalTex = 1;
  mat.ormTex = 2;
  mat.doubleSided = false;
  pkg.materials.push_back(mat);

  pbr_asset::Submesh sm{};
  sm.lod = 0;
  sm.partIndex = 0;
  sm.materialIndex = 0;
  sm.firstIndex = 0;
  sm.indexCount = uint32_t(pkg.indices.size());
  pkg.submeshes.push_back(sm);
  pkg.lods.push_back({0u, 1u});

  // Populate exact anatomical bones matching SkeletonDef
  pkg.bones.clear();
  pkg.bones.reserve(def.joints.size());
  for (size_t i = 0; i < def.joints.size(); ++i) {
    pbr_asset::Bone bone{};
    bone.name = def.joints[i].name;
    bone.parentIndex = def.joints[i].parent;
    bone.bindPos = def.joints[i].rest;
    bone.bindRot = {0, 0, 0, 1};
    bone.bindScale = {1, 1, 1};
    bone.inverseBindMatrix = pbr_asset::translationMatrix(bind[i] * -1.f);
    pkg.bones.push_back(std::move(bone));
  }

  mesh_detail::generateSpeciesTextures(kind, up);
  return up;
}

namespace skin_detail {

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
  if (mask <= 1e-5f || limb.count < 2)
    return;
  int chain[creature::maxChain]{};
  for (int k = 0; k < limb.count; ++k)
    chain[k] = limb.joints[size_t(k)];
  addCapsuleChain(acc, bind, chain, int(limb.count), p, sigma, mask);
}

} // namespace skin_detail

// ---------------------------------------------------------------------------
// In-memory smooth anatomical skin weight binding for all 4 cooked Batch B
// Desert fauna .pbrbin packages (covers LOD0/LOD1/LOD2 seamlessly without
// mutating cooked .pbrbin files on disk).
// ---------------------------------------------------------------------------
inline void bindBatchBPackageSkin(pbr_asset::Package &pkg,
                                  creature::DesertRigKind kind) {
  const auto &def = creature::desertSkeletonDef(kind);
  const auto bind = creature::desert_detail::bindPositions(def);
  const size_t nBones = def.joints.size();

  pkg.flags |= pbr_asset::kFlagSkinned;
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

  pkg.skinVertices.resize(pkg.vertices.size());
  using creature::desert_detail::smoothstep;
  using skin_detail::WeightAccum;

  for (size_t vi = 0; vi < pkg.vertices.size(); ++vi) {
    const V3 p = pkg.vertices[vi].pos;
    WeightAccum acc{};

    switch (kind) {
    case creature::DesertRigKind::ArmoredDuneBurrower: {
      // Legs below belly (Y < 0.25), split cleanly by front/rear (Z ~ -0.02) & side (|X| > 0.03)
      float legHeight = 1.f - smoothstep(0.165f, 0.270f, p.y);
      float frontLegZ = 1.f - smoothstep(-0.075f, 0.005f, p.z);
      float rearLegZ = smoothstep(0.015f, 0.095f, p.z) *
                       (1.f - smoothstep(0.225f, 0.295f, p.z));
      float legSide = smoothstep(0.022f, 0.058f, std::abs(p.x));
      float legMask = legHeight * std::max(frontLegZ, rearLegZ) * legSide;

      float tailMask = smoothstep(0.235f, 0.315f, p.z) * (1.f - legMask);
      float headMask = (1.f - smoothstep(-0.375f, -0.285f, p.z)) *
                       smoothstep(0.255f, 0.320f, p.y) * (1.f - legMask);
      float bodyMask = std::max(0.f, 1.f - legMask - tailMask - headMask);

      if (legMask > 1e-4f) {
        int limbIdx = (p.z < -0.015f ? 0 : 2) + (p.x >= 0.f ? 1 : 0);
        skin_detail::bindLimb(acc, bind, def.limbs[size_t(limbIdx)], p, 0.075f, legMask);
      }
      if (tailMask > 1e-4f) {
        constexpr int tailChain[3]{1, 6, 7};
        skin_detail::addCapsuleChain(acc, bind, tailChain, 3, p, 0.085f, tailMask);
      }
      if (headMask > 1e-4f) {
        float snout = 1.f - smoothstep(-0.420f, -0.340f, p.z);
        acc.add(5, headMask * (0.45f + 0.55f * snout));
        acc.add(4, headMask * 0.55f * (1.f - snout));
      }
      if (bodyMask > 1e-4f) {
        constexpr int spineChain[5]{1, 2, 3, 4, 5};
        skin_detail::addCapsuleChain(acc, bind, spineChain, 5, p, 0.140f, bodyMask);
      }
      break;
    }

    case creature::DesertRigKind::CarapaceSandBeetle: {
      // Paired probing antennae projecting forward above front legs (Z < -0.048, Y > 0.022)
      float antMask = (1.f - smoothstep(-0.054f, -0.047f, p.z)) *
                      smoothstep(0.021f, 0.027f, p.y) *
                      smoothstep(0.004f, 0.009f, std::abs(p.x));

      // 6 hexapod legs cleanly separated by Z intervals (front <-0.018, mid [-0.018,0.021], rear >0.021)
      float legY = 1.f - smoothstep(0.018f, 0.027f, p.y);
      float legX = smoothstep(0.011f, 0.017f, std::abs(p.x));
      float distalFrontRear = (1.f - smoothstep(0.016f, 0.022f, p.y)) *
                              std::max(1.f - smoothstep(-0.056f, -0.048f, p.z),
                                       smoothstep(0.052f, 0.060f, p.z));
      float legMask = std::min(1.f, std::max(legY * legX, distalFrontRear)) * (1.f - antMask);

      float bodyMask = std::max(0.f, 1.f - antMask - legMask);

      if (antMask > 1e-4f) {
        int aBase = p.x < 0.f ? 4 : 6;
        int aChain[2]{aBase, aBase + 1};
        skin_detail::addCapsuleChain(acc, bind, aChain, 2, p, 0.010f, antMask);
      }
      if (legMask > 1e-4f) {
        int pair = (p.z < -0.018f) ? 0 : (p.z < 0.021f ? 2 : 4);
        int limbIdx = pair + (p.x >= 0.f ? 1 : 0);
        skin_detail::bindLimb(acc, bind, def.limbs[size_t(limbIdx)], p, 0.012f, legMask);
      }
      if (bodyMask > 1e-4f) {
        // Keep domed carapace & pronotum cohesive with gentle seam blend
        constexpr int bodyChain[4]{1, 0, 2, 3};
        skin_detail::addCapsuleChain(acc, bind, bodyChain, 4, p, 0.028f, bodyMask);
      }
      break;
    }

    case creature::DesertRigKind::DuneStriderSkimmer: {
      // 4 long slender 3-bone gazelle legs: smooth transition up into shoulder
      // (Y ~ 0.48) and haunch (Y ~ 0.52) with midline fade so brisket & rump
      // stay 100% continuous across X = 0 while upper limbs swing cleanly!
      float frontLegMask = (1.f - smoothstep(0.390f, 0.500f, p.y)) *
                           (1.f - smoothstep(-0.045f, 0.045f, p.z)) *
                           smoothstep(0.014f, 0.044f, std::abs(p.x) + (0.415f - p.y) * 0.5f);
      float rearLegMask = (1.f - smoothstep(0.430f, 0.540f, p.y)) *
                          smoothstep(0.185f, 0.285f, p.z) *
                          (1.f - smoothstep(0.440f, 0.485f, p.z)) *
                          smoothstep(0.016f, 0.046f, std::abs(p.x) + (0.455f - p.y) * 0.5f);
      float legMask = std::max(frontLegMask, rearLegMask);

      // Hanging dark-tipped tail behind rump (Z > 0.44, |X| < 0.045)
      float tailMask = smoothstep(0.435f, 0.475f, p.z) *
                       smoothstep(0.280f, 0.345f, p.y) *
                       (1.f - smoothstep(0.035f, 0.065f, std::abs(p.x))) *
                       (1.f - legMask);

      // Large cupped alert desert ears (Y > 0.89, |X| > 0.045, Z < -0.14)
      float earMask = smoothstep(0.885f, 0.940f, p.y) *
                      smoothstep(0.042f, 0.078f, std::abs(p.x)) *
                      (1.f - smoothstep(-0.180f, -0.115f, p.z));

      // Slender head & muzzle (Z < -0.32, Y > 0.65)
      float headMask = (1.f - smoothstep(-0.375f, -0.285f, p.z)) *
                       smoothstep(0.655f, 0.755f, p.y) *
                       (1.f - earMask) * (1.f - legMask);

      float bodyMask = std::max(0.f, 1.f - legMask - tailMask - earMask - headMask);

      if (legMask > 1e-4f) {
        int limbIdx = (p.z < 0.12f ? 0 : 2) + (p.x >= 0.f ? 1 : 0);
        skin_detail::bindLimb(acc, bind, def.limbs[size_t(limbIdx)], p, 0.090f, legMask);
      }
      if (tailMask > 1e-4f) {
        constexpr int tailChain[3]{1, 8, 9};
        skin_detail::addCapsuleChain(acc, bind, tailChain, 3, p, 0.075f, tailMask);
      }
      if (earMask > 1e-4f) {
        int earJ = p.x < 0.f ? 6 : 7;
        float tip = smoothstep(0.92f, 1.02f, p.y);
        acc.add(earJ, earMask * (0.35f + 0.65f * tip));
        acc.add(5, earMask * 0.65f * (1.f - tip));
      }
      if (headMask > 1e-4f) {
        float face = 1.f - smoothstep(-0.440f, -0.340f, p.z);
        acc.add(5, headMask * (0.55f + 0.45f * face));
        acc.add(4, headMask * 0.45f * (1.f - face));
      }
      if (bodyMask > 1e-4f) {
        constexpr int spineChain[5]{1, 2, 3, 4, 5};
        skin_detail::addCapsuleChain(acc, bind, spineChain, 5, p, 0.155f, bodyMask);
      }
      break;
    }

    case creature::DesertRigKind::SunCrestedDesertReptile: {
      // 4 splayed clawed limbs outside central torso (|X| > 0.036, Y < 0.12)
      float legX = smoothstep(0.032f, 0.054f, std::abs(p.x));
      float legY = 1.f - smoothstep(0.082f, 0.126f, p.y);
      float frontLegZ = (1.f - smoothstep(-0.102f, -0.068f, p.z)) *
                        smoothstep(-0.222f, -0.188f, p.z);
      float rearLegZ = smoothstep(-0.048f, -0.020f, p.z) *
                       (1.f - smoothstep(0.056f, 0.082f, p.z));
      float legMask = legX * legY * std::max(frontLegZ, rearLegZ);

      // Banded tapered tail (Z > 0.065)
      float tailMask = smoothstep(0.058f, 0.095f, p.z) * (1.f - legMask);

      // Raised crested head (Z < -0.20, Y > 0.11)
      float headMask = (1.f - smoothstep(-0.225f, -0.185f, p.z)) *
                       smoothstep(0.110f, 0.155f, p.y) * (1.f - legMask);

      float bodyMask = std::max(0.f, 1.f - legMask - tailMask - headMask);

      if (legMask > 1e-4f) {
        int limbIdx = (p.z < -0.065f ? 0 : 2) + (p.x >= 0.f ? 1 : 0);
        skin_detail::bindLimb(acc, bind, def.limbs[size_t(limbIdx)], p, 0.036f, legMask);
      }
      if (tailMask > 1e-4f) {
        constexpr int tailChain[5]{1, 6, 7, 8, 9};
        skin_detail::addCapsuleChain(acc, bind, tailChain, 5, p, 0.045f, tailMask);
      }
      if (headMask > 1e-4f) {
        float snout = 1.f - smoothstep(-0.265f, -0.215f, p.z);
        acc.add(5, headMask * (0.50f + 0.50f * snout));
        acc.add(4, headMask * 0.50f * (1.f - snout));
      }
      if (bodyMask > 1e-4f) {
        constexpr int spineChain[5]{1, 2, 3, 4, 5};
        skin_detail::addCapsuleChain(acc, bind, spineChain, 5, p, 0.068f, bodyMask);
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

// Evaluate model-local GPU skinning palette (<= 48 bones, positive det, finite).
inline void evaluateBonePalette(const creature::SkeletonDef &def,
                                const creature::CreatureFrame &f,
                                creature::DesertRigKind kind,
                                std::vector<Matrix> &out,
                                V3 frameOffset = {0, 0, 0}) {
  const size_t n = def.joints.size();
  const Matrix id = pbr_asset::identityMatrix();
  out.assign(n, id);
  const auto bind = creature::desert_detail::bindPositions(def);
  const float breath = 0.012f * std::sin(f.behaviourClock * 2.2f);

  for (size_t i = 0; i < n; ++i) {
    V3 p = f.joint[i] - frameOffset;
    auto rotF = f.rotation[i].toFrame();
    V3 rx = rotF.right;
    V3 ry = rotF.up;
    V3 rz = rotF.forward * -1.f;

    // Subtle anatomical ribcage / throat-frill volume breathing
    if ((kind == creature::DesertRigKind::DesertOryx ||
         kind == creature::DesertRigKind::DuneFox ||
         kind == creature::DesertRigKind::ArmoredDuneBurrower ||
         kind == creature::DesertRigKind::DuneStriderSkimmer) &&
        i == 3) {
      rx = rx * (1.f + breath);
      ry = ry * (1.f + breath * 0.6f);
    } else if (kind == creature::DesertRigKind::CanyonLizard && i == 5) {
      // Subtle gular pouch / frill expansion on throat bob display
      float flare = (f.behaviour == uint16_t(creature::DesertBehaviour::ThroatDisplay))
                        ? (0.10f + 0.08f * std::abs(std::sin(f.behaviourClock * 5.2f)))
                        : 0.02f;
      rx = rx * (1.f + flare);
      ry = ry * (1.f + flare * 0.65f);
    } else if (kind == creature::DesertRigKind::SunCrestedDesertReptile && i == 4) {
      // Subtle throat/crest basking posture pulse
      float flare = (f.behaviour == uint16_t(creature::DesertBehaviour::ReptileBask))
                        ? (0.04f + 0.03f * std::abs(std::sin(f.behaviourClock * 3.6f)))
                        : 0.01f;
      rx = rx * (1.f + flare);
      ry = ry * (1.f + flare * 0.55f);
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

struct DesertTrackEvent {
  Axis worldPos{};
  V3 forward{};
  float scale = 1.f;
  float sandMask = 1.f;
  creature::DesertRigKind kind = creature::DesertRigKind::DesertOryx;
};

struct DesertAudioSnapshot {
  Axis worldPos{};
  creature::DesertRigKind kind = creature::DesertRigKind::DesertOryx;
  float level = 0.f;
  float gaitRate = 0.f;
  bool haboobHunker = false;
};

// Per-instance Desert Fauna Controller driven by planet::desert::Layer.
struct FaunaController {
  enum class Mode : uint8_t { Ground = 0, BoulderBask, ThermalCircle, MesaPerch };

  creature::DesertRigKind kind = creature::DesertRigKind::DesertOryx;
  Mode mode = Mode::Ground;
  creature::CreatureFrame frame{};
  creature::DesertOryxDrive oryx;
  creature::CanyonLizardDrive lizard;
  creature::DesertRaptorDrive raptor;
  creature::DuneFoxDrive fox;
  creature::ArmoredDuneBurrowerDrive burrower;
  creature::CarapaceSandBeetleDrive beetle;
  creature::DuneStriderSkimmerDrive skimmer;
  creature::SunCrestedDesertReptileDrive reptile;
  std::array<uint32_t, creature::maxLimbs> lastContactSeq{};
  bool initialized = false;
  double lastTime = -1.e9;
  double lastTailDragTime = -1.e9;
  float phaseOffset = 0.f;
  float patrolRadius = 0.f;
  // A rig that starts or restarts runs warm-up ticks before its first pose.
  // warmBudget is the most of them one update may run. With no cap they all
  // run at once, as a still or a cut needs. An animal that comes into reach
  // while the observer travels spreads them over a few frames, and one that
  // nothing can see yet holds them (a budget of 0) until it is.
  int warmLeft = 0;
  int warmBudget = std::numeric_limits<int>::max();
  // Thermal circle parameters for DesertRaptor
  float soarRadiusX = 9.5f;
  float soarRadiusZ = 11.5f;
  float soarHeight = 6.2f;
  float soarSpeed = 0.36f;

  explicit FaunaController(creature::DesertRigKind k = creature::DesertRigKind::DesertOryx,
                           Mode m = Mode::Ground, float phase = 0.f,
                           float patrol = 0.f)
      : kind(k), mode(m), oryx(phase), lizard(phase),
        raptor(phase, m == Mode::MesaPerch), fox(phase), burrower(phase),
        beetle(phase), skimmer(phase), reptile(phase), phaseOffset(phase),
        patrolRadius(patrol) {}

  // Holds the rig still for a frame in which nothing can see or hear the
  // animal. Its clock follows the scene's, so the next update walks on from
  // this pose and does not restart. A jump of the scene's time restarts it
  // then, as it restarts every other animal.
  void rest(double simTime) {
    double delta = simTime - lastTime;
    if (delta < -0.001 || delta > 1.5)
      initialized = false;
    lastTime = simTime;
  }

  template <class GroundFn, class SandMaskFn>
  void update(double simTime, const Axis &anchorFoot, const V3 &up,
              const V3 &back, float scale, float haboobIntensity,
              GroundFn &&groundAt, SandMaskFn &&sandMaskAt,
              const Axis *observerD, const V3 *observerVel,
              std::vector<Matrix> &outPalette, Axis &outWorldFoot, V3 &outUp,
              V3 &outBack, std::vector<DesertTrackEvent> *outTracks = nullptr,
              DesertAudioSnapshot *outAudio = nullptr) {
    const auto &def = creature::desertSkeletonDef(kind);
    V3 radial = normalized(anchorFoot).render();
    V3 baseUp = (mode == Mode::BoulderBask || mode == Mode::MesaPerch) ? unit(up) : radial;
    V3 baseBack = unit(back - baseUp * dot(baseUp, back));
    V3 baseRight = unit(cross(baseUp, baseBack));

    // Special airborne path: Thermal Desert Raptor circling & banking above erg canyons!
    if (kind == creature::DesertRigKind::DesertRaptor && mode == Mode::ThermalCircle) {
      float t = float(simTime) * soarSpeed + phaseOffset;
      float ox = soarRadiusX * std::cos(t);
      float oz = soarRadiusZ * std::sin(t);
      float vx = -soarRadiusX * soarSpeed * std::sin(t);
      float vz = soarRadiusZ * soarSpeed * std::cos(t);
      float bobY = 0.85f * std::sin(t * 1.5f + phaseOffset);

      Axis flyDir = normalized(anchorFoot + axis(baseRight * ox + baseBack * oz));
      double gH = double(groundAt(flyDir));
      outWorldFoot = flyDir * (double(radius) + gH + double(soarHeight + bobY));
      V3 flyUp = flyDir.render();
      V3 fwdW = unit(baseRight * vx + baseBack * vz);
      fwdW = unit(fwdW - flyUp * dot(flyUp, fwdW));
      outUp = flyUp;
      outBack = fwdW * -1.f; // -Z forward in model space

      float lookYaw = 0.f, lookPitch = -0.24f;
      if (observerD) {
        V3 rel = (*observerD - outWorldFoot).render();
        float dist = cliff_flight::length(rel);
        if (dist > 0.5f && dist < 160.f) {
          V3 rDir = rel * (1.f / dist);
          V3 sideW = unit(cross(flyUp, outBack));
          lookYaw = std::atan2(dot(rDir, sideW), dot(rDir, fwdW));
          lookPitch = std::clamp(dot(rDir, flyUp), -0.60f, 0.25f);
        }
      }
      raptor.setPreyLook(lookYaw, lookPitch);
      float bank = 0.28f + 0.14f * std::sin(t * 2.f);
      float lift = 0.55f + 0.45f * std::cos(t * 1.5f);
      raptor.evaluateSoar(def, frame, float(simTime), bank, lift);
      evaluateBonePalette(def, frame, kind, outPalette, {0, 0, 0});
      if (outAudio)
        *outAudio = {outWorldFoot, kind, 0.62f, 0.f, false};
      return;
    }

    if (kind == creature::DesertRigKind::DesertRaptor && mode == Mode::MesaPerch) {
      float lookYaw = 0.f, lookPitch = -0.15f;
      if (observerD) {
        V3 rel = (*observerD - anchorFoot).render();
        float dist = cliff_flight::length(rel);
        if (dist > 0.2f && dist < 120.f) {
          V3 rDir = rel * (1.f / dist);
          lookYaw = std::atan2(dot(rDir, baseRight), -dot(rDir, baseBack));
          lookPitch = std::clamp(dot(rDir, baseUp) * 0.5f, -0.45f, 0.35f);
        }
      }
      raptor.setPreyLook(lookYaw, lookPitch);
      raptor.evaluatePerch(def, frame, float(simTime));
      evaluateBonePalette(def, frame, kind, outPalette, {0, 0, 0});
      outWorldFoot = anchorFoot;
      outUp = baseUp;
      outBack = baseBack;
      if (outAudio)
        *outAudio = {outWorldFoot, kind, 0.35f, 0.f, false};
      return;
    }

    const double invScale = 1.0 / std::max(0.15, double(scale));
    auto localToPlanet = [&](float lx, float lz) -> Axis {
      return anchorFoot + axis(baseRight * (lx * scale) + baseBack * (lz * scale));
    };

    auto queryObj = [&](float lx, float lz) -> creature::desert_detail::DesertGroundSample {
      if (mode == Mode::BoulderBask)
        return {0.f, {0, 1, 0}, 0.f, true};
      Axis wPt = localToPlanet(lx, lz);
      Axis n = normalized(wPt);
      double gH = double(groundAt(n));
      Axis surfPt = n * (double(radius) + gH);
      double dyG = inner(surfPt - anchorFoot, axis(baseUp)) * invScale;
      float clampedG = float(std::clamp(dyG, -0.90, 0.90));
      const float eps =
          (kind == creature::DesertRigKind::CarapaceSandBeetle)      ? 0.04f
          : (kind == creature::DesertRigKind::SunCrestedDesertReptile) ? 0.09f
                                                                       : 0.16f;
      Axis nX1 = normalized(localToPlanet(lx + eps, lz));
      Axis nX0 = normalized(localToPlanet(lx - eps, lz));
      Axis nZ1 = normalized(localToPlanet(lx, lz + eps));
      Axis nZ0 = normalized(localToPlanet(lx, lz - eps));
      float hx = float((double(groundAt(nX1)) - double(groundAt(nX0))) * invScale);
      float hz = float((double(groundAt(nZ1)) - double(groundAt(nZ0))) * invScale);
      V3 nrm = cliff_flight::safeUnit({-hx, 2.f * eps, -hz});
      return {clampedG, nrm, sandMaskAt(n), false};
    };

    // Observer proximity stimulus
    float obsDist = 1e6f;
    V3 toObsLocal{0, 0, -1};
    bool obsApproaching = false;
    if (observerD) {
      V3 rel = (*observerD - anchorFoot).render();
      obsDist = cliff_flight::length(rel);
      if (obsDist > 0.05f && obsDist < 180.f) {
        V3 dirW = rel * (1.f / obsDist);
        toObsLocal = {dot(dirW, baseRight), dot(dirW, baseUp), dot(dirW, baseBack)};
        if (observerVel) {
          float approach = dot(*observerVel, dirW * -1.f);
          obsApproaching = (obsDist < 24.f && approach > 1.2f);
        }
      }
    }
    float lookYaw = std::clamp(std::atan2(toObsLocal.x, -toObsLocal.z), -0.95f, 0.95f);
    float lookPitch = std::clamp(toObsLocal.y * 0.45f, -0.35f, 0.35f);

    const float t = float(simTime) + phaseOffset;
    creature::Intent intent{};
    intent.desiredFacing = {0, 0, -1};
    float gaitRate = 0.f;
    bool hunkered = haboobIntensity > 0.35f;

    if (kind == creature::DesertRigKind::DesertOryx) {
      float alert = creature::desert_detail::smoothstep(24.f, 9.f, obsDist);
      if (obsApproaching)
        alert = std::max(alert, 0.85f);
      float cycle = std::fmod(std::abs(t * 0.12f), 1.f);
      float graze = (alert < 0.35f && cycle > 0.58f && cycle < 0.86f) ? 0.88f : 0.f;
      float spd = (graze > 0.4f) ? 0.f : (alert > 0.65f ? 1.55f : 0.92f);
      oryx.setTargets(graze, alert, haboobIntensity,
                      alert > 0.25f ? lookYaw : 0.24f * std::sin(t * 0.65f),
                      lookPitch);
      intent.desiredVelocity = {0.f, 0.f, -spd};
      gaitRate = spd * (hunkered ? 0.3f : 1.f);
    } else if (kind == creature::DesertRigKind::CanyonLizard) {
      float display = creature::desert_detail::smoothstep(15.f, 5.f, obsDist);
      float cycle = std::fmod(std::abs(t * 0.20f), 1.f);
      float bask = (mode == Mode::BoulderBask || cycle > 0.55f) ? 0.90f : 0.f;
      float spd = (bask > 0.4f) ? 0.f : 0.68f;
      lizard.setTargets(bask, std::max(display, 0.45f * bask), haboobIntensity,
                        obsDist < 20.f ? lookYaw : 0.32f * std::sin(t * 1.1f));
      intent.desiredVelocity = {0.f, 0.f, -spd};
      gaitRate = spd;
    } else if (kind == creature::DesertRigKind::DuneFox) {
      float alert = creature::desert_detail::smoothstep(22.f, 7.f, obsDist);
      float cycle = std::fmod(std::abs(t * 0.16f), 1.f);
      float spd = (cycle < 0.68f && !hunkered) ? 1.05f : 0.f;
      fox.setTargets(alert, haboobIntensity,
                     obsDist < 24.f ? lookYaw : 0.38f * std::sin(t * 1.2f),
                     lookPitch);
      intent.desiredVelocity = {0.f, 0.f, -spd};
      gaitRate = hunkered ? 0.f : spd;
    } else if (kind == creature::DesertRigKind::ArmoredDuneBurrower) {
      float cycle = std::fmod(std::abs(t * 0.11f), 1.f);
      float forage = (cycle > 0.60f && cycle < 0.92f) ? 0.90f : 0.f;
      float spd = (forage > 0.45f || hunkered) ? 0.f : 0.68f;
      burrower.setTargets(forage, haboobIntensity,
                          obsDist < 16.f ? lookYaw : 0.22f * std::sin(t * 0.75f));
      intent.desiredVelocity = {0.f, 0.f, -spd};
      gaitRate = hunkered ? 0.f : spd;
    } else if (kind == creature::DesertRigKind::CarapaceSandBeetle) {
      float alert = creature::desert_detail::smoothstep(2.2f, 0.6f, obsDist);
      float cycle = std::fmod(std::abs(t * 0.24f), 1.f);
      float spd = (cycle < 0.78f && !hunkered && alert < 0.65f) ? 0.18f : 0.f;
      beetle.setTargets(alert, haboobIntensity);
      intent.desiredVelocity = {0.f, 0.f, -spd};
      gaitRate = spd;
    } else if (kind == creature::DesertRigKind::DuneStriderSkimmer) {
      float alert = creature::desert_detail::smoothstep(28.f, 10.f, obsDist);
      if (obsApproaching)
        alert = std::max(alert, 0.90f);
      float cycle = std::fmod(std::abs(t * 0.14f), 1.f);
      bool loping = (cycle < 0.70f) || obsApproaching;
      float spd = (hunkered || (!loping && alert < 0.4f))
                      ? 0.f
                      : (obsApproaching ? 2.15f : 1.55f);
      skimmer.setTargets(alert, haboobIntensity,
                         alert > 0.25f ? lookYaw : 0.28f * std::sin(t * 0.85f),
                         lookPitch);
      intent.desiredVelocity = {0.f, 0.f, -spd};
      gaitRate = hunkered ? 0.f : spd;
    } else if (kind == creature::DesertRigKind::SunCrestedDesertReptile) {
      float cycle = std::fmod(std::abs(t * 0.18f), 1.f);
      bool dart = (mode != Mode::BoulderBask) && (cycle < 0.48f || obsApproaching) && !hunkered;
      float bask = dart ? 0.f : 0.92f;
      float spd = dart ? (obsApproaching ? 1.20f : 0.92f) : 0.f;
      reptile.setTargets(bask, haboobIntensity,
                         obsDist < 16.f ? lookYaw : 0.28f * std::sin(t * 1.05f));
      intent.desiredVelocity = {0.f, 0.f, -spd};
      gaitRate = spd;
    }

    auto stepOne = [&]() {
      auto clampPatrol = [&](auto &drive) {
        if (patrolRadius <= 0.01f) {
          drive.shiftHorizontal(frame, {frame.body.position.x, 0.f, frame.body.position.z});
        } else {
          float r = std::hypot(frame.body.position.x, frame.body.position.z);
          float maxR = patrolRadius * float(invScale);
          if (r > maxR)
            drive.shiftHorizontal(frame, {frame.body.position.x * 0.5f, 0.f,
                                          frame.body.position.z * 0.5f});
        }
      };
      if (kind == creature::DesertRigKind::DesertOryx) {
        oryx.stepQuery(def, frame, intent, queryObj);
        clampPatrol(oryx);
      } else if (kind == creature::DesertRigKind::CanyonLizard) {
        lizard.stepQuery(def, frame, intent, queryObj);
        clampPatrol(lizard);
      } else if (kind == creature::DesertRigKind::DuneFox) {
        fox.stepQuery(def, frame, intent, queryObj);
        clampPatrol(fox);
      } else if (kind == creature::DesertRigKind::ArmoredDuneBurrower) {
        burrower.stepQuery(def, frame, intent, queryObj);
        clampPatrol(burrower);
      } else if (kind == creature::DesertRigKind::CarapaceSandBeetle) {
        beetle.stepQuery(def, frame, intent, queryObj);
        clampPatrol(beetle);
      } else if (kind == creature::DesertRigKind::DuneStriderSkimmer) {
        skimmer.stepQuery(def, frame, intent, queryObj);
        clampPatrol(skimmer);
      } else if (kind == creature::DesertRigKind::SunCrestedDesertReptile) {
        reptile.stepQuery(def, frame, intent, queryObj);
        clampPatrol(reptile);
      }
    };

    double delta = simTime - lastTime;
    if (!initialized || delta < -0.001 || delta > 1.5) {
      if (kind == creature::DesertRigKind::DesertOryx)
        oryx.initialize(def, frame, queryObj, {0, 0, 0}, {0, 0, -1});
      else if (kind == creature::DesertRigKind::CanyonLizard)
        lizard.initialize(def, frame, queryObj, {0, 0, 0}, {0, 0, -1});
      else if (kind == creature::DesertRigKind::DuneFox)
        fox.initialize(def, frame, queryObj, {0, 0, 0}, {0, 0, -1});
      else if (kind == creature::DesertRigKind::ArmoredDuneBurrower)
        burrower.initialize(def, frame, queryObj, {0, 0, 0}, {0, 0, -1});
      else if (kind == creature::DesertRigKind::CarapaceSandBeetle)
        beetle.initialize(def, frame, queryObj, {0, 0, 0}, {0, 0, -1});
      else if (kind == creature::DesertRigKind::DuneStriderSkimmer)
        skimmer.initialize(def, frame, queryObj, {0, 0, 0}, {0, 0, -1});
      else if (kind == creature::DesertRigKind::SunCrestedDesertReptile)
        reptile.initialize(def, frame, queryObj, {0, 0, 0}, {0, 0, -1});
      warmLeft = 28 + (int(std::floor(std::abs(simTime * 10.0 + double(phaseOffset) * 19.0))) % 44);
      initialized = true;
    }
    if (warmLeft > 0) {
      // Warm-up ticks stand in for the clock until they are done, and the
      // feet they plant leave no tracks.
      int ticks = std::min(warmLeft, warmBudget);
      for (int k = 0; k < ticks; ++k)
        stepOne();
      warmLeft -= ticks;
      for (int i = 0; i < frame.footCount; ++i)
        lastContactSeq[size_t(i)] = frame.feet[size_t(i)].contactSeq;
    } else if (delta > 1e-4) {
      int steps = std::clamp(int(std::round(delta / double(cliff_flight::dt))), 1, 24);
      for (int k = 0; k < steps; ++k)
        stepOne();
    }
    lastTime = simTime;

    // Emit persistent sand dune tracks on hoof/paw touchdown & lizard tail drag!
    if (outTracks && warmLeft == 0 && mode == Mode::Ground &&
        kind != creature::DesertRigKind::CarapaceSandBeetle) {
      V3 fwdW = unit(baseRight * frame.body.facing.x + baseBack * frame.body.facing.z);
      if (kind == creature::DesertRigKind::CanyonLizard ||
          kind == creature::DesertRigKind::SunCrestedDesertReptile) {
        if (gaitRate > 0.1f && (simTime - lastTailDragTime > 0.28 || simTime < lastTailDragTime)) {
          lastTailDragTime = simTime;
          size_t tailIdx = (kind == creature::DesertRigKind::CanyonLizard) ? 8 : 7;
          V3 tailP = frame.joint[tailIdx];
          Axis tailW = anchorFoot + axis(baseRight * (tailP.x * scale) +
                                         baseUp * (tailP.y * scale) +
                                         baseBack * (tailP.z * scale));
          float sm = sandMaskAt(normalized(tailW));
          if (sm > 0.2f)
            outTracks->push_back({tailW, fwdW, scale, sm, kind});
        }
      } else {
        for (int i = 0; i < frame.footCount; ++i) {
          const auto &ft = frame.feet[size_t(i)];
          if (ft.contactSeq != lastContactSeq[size_t(i)] &&
              ft.state == creature::FootPhase::Planted) {
            lastContactSeq[size_t(i)] = ft.contactSeq;
            Axis footW = anchorFoot +
                         axis(baseRight * (ft.contact.x * scale) +
                              baseUp * (ft.contact.y * scale) +
                              baseBack * (ft.contact.z * scale));
            float sm = sandMaskAt(normalized(footW));
            if (sm > 0.2f)
              outTracks->push_back({footW, fwdW, scale, sm, kind});
          }
        }
      }
    }

    V3 frameOff{frame.body.position.x, 0.f, frame.body.position.z};
    evaluateBonePalette(def, frame, kind, outPalette, frameOff);
    outWorldFoot = anchorFoot +
                   axis(baseRight * (frame.body.position.x * scale) +
                        baseBack * (frame.body.position.z * scale));
    outUp = baseUp;
    outBack = baseBack;

    if (outAudio) {
      float lvl = (kind == creature::DesertRigKind::DesertOryx)          ? 0.56f
                  : (kind == creature::DesertRigKind::DuneFox)           ? 0.48f
                  : (kind == creature::DesertRigKind::DuneStriderSkimmer) ? 0.46f
                  : (kind == creature::DesertRigKind::ArmoredDuneBurrower) ? 0.40f
                  : (kind == creature::DesertRigKind::CarapaceSandBeetle) ? 0.22f
                                                                         : 0.36f;
      *outAudio = {outWorldFoot, kind, lvl, gaitRate,
                   kind == creature::DesertRigKind::DuneFox ? fox.isSheltering()
                                                            : hunkered};
    }
  }
};

} // namespace planet::desert_fauna
