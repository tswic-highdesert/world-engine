#pragma once
#include "creature_world.hpp"
#include "pbr_asset.hpp"
#include "planet_marine_specimens.hpp"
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

enum class MarineRigKind : uint8_t {
  AbyssalLeviathanEel = 0,
  AbyssalAnglerPredator,
  AbyssalDumboOctopod,
  BlindVentCrab,
  CanyonEelProwler,
  TwilightKelpRay,
  KelpLeafAmbushPredator,
  BenthicSpiderCrab,
  Count
};

namespace marine_detail {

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

} // namespace marine_detail

// 1. Abyssal Leviathan Eel (12.0 m long, Z in [-6, +6], -Z forward, +Y up).
inline SkeletonDef leviathanEelDef() {
  SkeletonDef d{};
  d.species = "abyssal-leviathan-eel";
  d.mass = 1850.f;
  d.bodyLength = 12.0f;
  d.standHeight = 1.77f;
  std::array<V3, maxJoints> w{};
  using marine_detail::addJointWorld;
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.05f, -2.0f}, 0.82f);
  addJointWorld(d, w, "head", root, Role::Head, {0, 0.05f, -4.65f}, 0.72f);
  constexpr float spineZ[10] = {-0.85f, 0.15f, 1.10f, 2.00f, 2.85f,
                                3.65f,  4.35f, 4.95f, 5.45f, 5.88f};
  constexpr float spineR[10] = {0.78f, 0.70f, 0.62f, 0.54f, 0.46f,
                                0.39f, 0.32f, 0.26f, 0.20f, 0.14f};
  int prev = root;
  for (int i = 0; i < 10; ++i) {
    char nm[16]{};
    std::snprintf(nm, sizeof(nm), i < 6 ? "spine.%d" : "tail.%d",
                  i < 6 ? i + 1 : i - 5);
    prev = addJointWorld(d, w, nm, prev, i < 6 ? Role::Spine : Role::Tail,
                         {0, 0.02f - 0.03f * float(i), spineZ[i]}, spineR[i]);
  }
  int lp = addJointWorld(d, w, "L.pec.root", root, Role::Fin,
                         {-0.85f, -0.45f, -2.80f}, 0.32f);
  addJointWorld(d, w, "L.pec.tip", lp, Role::Fin, {-1.92f, -1.20f, -1.25f}, 0.18f);
  int rp = addJointWorld(d, w, "R.pec.root", root, Role::Fin,
                         {0.85f, -0.45f, -2.80f}, 0.32f);
  addJointWorld(d, w, "R.pec.tip", rp, Role::Fin, {1.92f, -1.20f, -1.25f}, 0.18f);
  return d;
}

// 2. Abyssal Angler Predator (0.62 m long, Z in [-0.31, +0.31]).
inline SkeletonDef anglerPredatorDef() {
  SkeletonDef d{};
  d.species = "abyssal-angler-predator";
  d.mass = 4.2f;
  d.bodyLength = 0.62f;
  d.standHeight = 0.15f;
  std::array<V3, maxJoints> w{};
  using marine_detail::addJointWorld;
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, -0.015f, -0.03f}, 0.085f);
  int head = addJointWorld(d, w, "head", root, Role::Head, {0, -0.02f, -0.17f}, 0.080f);
  int s1 = addJointWorld(d, w, "spine.1", root, Role::Spine, {0, -0.018f, 0.06f}, 0.065f);
  int t1 = addJointWorld(d, w, "tail.1", s1, Role::Tail, {0, -0.015f, 0.145f}, 0.042f);
  int t2 = addJointWorld(d, w, "tail.2", t1, Role::Tail, {0, -0.015f, 0.225f}, 0.026f);
  addJointWorld(d, w, "tail.tip", t2, Role::Tail, {0, -0.015f, 0.298f}, 0.016f);
  // Arched dorsal illicium stalk and glowing esca lure tip.
  int stalk = addJointWorld(d, w, "lure.stalk", head, Role::Fin,
                            {0, 0.112f, -0.155f}, 0.018f);
  addJointWorld(d, w, "lure.esca", stalk, Role::Fin, {0, 0.118f, -0.270f}, 0.024f);
  // Hovering pectoral fins.
  int lp = addJointWorld(d, w, "L.pec.root", root, Role::Fin,
                         {-0.088f, -0.008f, 0.006f}, 0.022f);
  addJointWorld(d, w, "L.pec.tip", lp, Role::Fin, {-0.138f, -0.008f, 0.012f}, 0.016f);
  int rp = addJointWorld(d, w, "R.pec.root", root, Role::Fin,
                         {0.088f, -0.008f, 0.006f}, 0.022f);
  addJointWorld(d, w, "R.pec.tip", rp, Role::Fin, {0.138f, -0.008f, 0.012f}, 0.016f);
  return d;
}

// 3. Abyssal Dumbo Octopod (0.38 m tall, Y in [-0.19, +0.19]).
inline SkeletonDef dumboOctopodDef() {
  SkeletonDef d{};
  d.species = "abyssal-dumbo-octopod";
  d.mass = 1.6f;
  d.bodyLength = 0.38f;
  d.standHeight = 0.19f;
  std::array<V3, maxJoints> w{};
  using marine_detail::addJointWorld;
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.0f, 0.0f}, 0.058f);
  int mMid = addJointWorld(d, w, "mantle.mid", root, Role::Mantle,
                           {0, 0.068f, 0.010f}, 0.056f);
  addJointWorld(d, w, "mantle.dome", mMid, Role::Mantle,
                {0, 0.152f, 0.012f}, 0.048f);
  // Ear-like lateral fins on upper mantle flanks.
  int le = addJointWorld(d, w, "L.ear.root", mMid, Role::Fin,
                         {-0.058f, 0.060f, 0.028f}, 0.018f);
  addJointWorld(d, w, "L.ear.tip", le, Role::Fin, {-0.115f, 0.062f, 0.028f}, 0.014f);
  int re = addJointWorld(d, w, "R.ear.root", mMid, Role::Fin,
                         {0.058f, 0.060f, 0.028f}, 0.018f);
  addJointWorld(d, w, "R.ear.tip", re, Role::Fin, {0.115f, 0.062f, 0.028f}, 0.014f);
  // Eight radial webbed arms below the head/eyes.
  for (int k = 0; k < 8; ++k) {
    float az = (float(k) + 0.5f) * (2.f * cliff_flight::pi / 8.f);
    float ca = std::cos(az), sa = std::sin(az);
    char nmMid[16]{}, nmTip[16]{};
    std::snprintf(nmMid, sizeof(nmMid), "arm%d.mid", k);
    std::snprintf(nmTip, sizeof(nmTip), "arm%d.tip", k);
    int am = addJointWorld(d, w, nmMid, root, Role::Tail,
                           {ca * 0.062f, -0.078f, sa * 0.054f}, 0.024f);
    addJointWorld(d, w, nmTip, am, Role::Tail,
                  {ca * 0.078f, -0.170f, sa * 0.066f}, 0.015f);
  }
  return d;
}

// 4. Blind Vent Crab (0.48 m wide, Y in [0, 0.241], 4 pairs = 8 walking legs).
inline SkeletonDef blindVentCrabDef() {
  SkeletonDef d{};
  d.species = "blind-vent-crab";
  d.mass = 0.85f;
  d.bodyLength = 0.33f;
  d.standHeight = 0.145f;
  std::array<V3, maxJoints> w{};
  using marine_detail::addJointWorld;
  int root = addJointWorld(d, w, "carapace", -1, Role::Root,
                           {0, d.standHeight, 0.010f}, 0.085f);
  addJointWorld(d, w, "L.claw", root, Role::Fin, {-0.105f, 0.125f, -0.125f}, 0.042f);
  addJointWorld(d, w, "R.claw", root, Role::Fin, {0.105f, 0.125f, -0.125f}, 0.042f);

  // Exact foot tips measured from assets/abyssal-vents/cooked/blind-vent-crab.pbrbin.
  constexpr float footX[4] = {0.131f, 0.204f, 0.207f, 0.125f};
  constexpr float footZ[4] = {-0.075f, 0.000f, 0.092f, 0.160f};
  constexpr float hipX[4] = {0.078f, 0.092f, 0.088f, 0.066f};
  constexpr float hipZ[4] = {-0.046f, 0.002f, 0.052f, 0.090f};
  constexpr Role roles[4] = {Role::Coxa, Role::Femur, Role::Tibia, Role::Foot};
  constexpr const char *partNames[4] = {"coxa", "femur", "tibia", "foot"};
  constexpr float radii[4] = {0.018f, 0.015f, 0.012f, 0.009f};

  for (int i = 0; i < 8; ++i) {
    int pair = i / 2;
    int side = i % 2;
    float s = side ? 1.f : -1.f;
    V3 coxa{s * hipX[pair], 0.132f, hipZ[pair]};
    V3 foot{s * footX[pair], 0.0f, footZ[pair]};
    V3 lateral = safeUnit({foot.x - coxa.x, 0.f, foot.z - coxa.z}, {s, 0, 0});
    float horiz = length({foot.x - coxa.x, 0.f, foot.z - coxa.z});
    V3 femur = coxa + lateral * (0.48f * horiz) + V3{0, -0.005f, 0};
    V3 tibia = coxa + lateral * (0.86f * horiz) + V3{0, -0.062f, 0};
    V3 pts[4] = {coxa, femur, tibia, foot};

    LimbDef limb{};
    limb.count = 4;
    limb.side = uint8_t(side);
    limb.mirror = int8_t(i ^ 1);
    limb.restFoot = foot;
    limb.reach = length(femur - coxa) + length(tibia - femur) + length(foot - tibia);
    limb.adhesionN = 3.5f;
    for (int j = 0; j < 4; ++j) {
      char nm[16]{};
      std::snprintf(nm, sizeof(nm), "%c%d.%s", side ? 'R' : 'L', pair + 1, partNames[j]);
      int parent = j == 0 ? root : limb.joints[j - 1];
      limb.joints[j] = addJointWorld(d, w, nm, parent, roles[j], pts[j], radii[j], i);
    }
    d.limbs.push_back(limb);
  }
  return d;
}

// 5. Canyon Eel Prowler (3.6 m long, Z in [-1.8, +1.8]).
inline SkeletonDef canyonEelProwlerDef() {
  SkeletonDef d{};
  d.species = "canyon-eel-prowler";
  d.mass = 68.f;
  d.bodyLength = 3.6f;
  d.standHeight = 0.38f;
  std::array<V3, maxJoints> w{};
  using marine_detail::addJointWorld;
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.0f, -0.65f}, 0.22f);
  addJointWorld(d, w, "head", root, Role::Head, {0, 0.0f, -1.52f}, 0.18f);
  constexpr float spineZ[10] = {-0.30f, 0.02f, 0.34f, 0.64f, 0.92f,
                                1.18f,  1.40f, 1.56f, 1.68f, 1.77f};
  constexpr float spineR[10] = {0.21f, 0.19f, 0.17f, 0.15f, 0.13f,
                                0.11f, 0.09f, 0.075f, 0.06f, 0.045f};
  int prev = root;
  for (int i = 0; i < 10; ++i) {
    char nm[16]{};
    std::snprintf(nm, sizeof(nm), i < 6 ? "spine.%d" : "tail.%d",
                  i < 6 ? i + 1 : i - 5);
    prev = addJointWorld(d, w, nm, prev, i < 6 ? Role::Spine : Role::Tail,
                         {0, 0.0f, spineZ[i]}, spineR[i]);
  }
  addJointWorld(d, w, "L.pec", root, Role::Fin, {-0.31f, -0.05f, -0.32f}, 0.08f);
  addJointWorld(d, w, "R.pec", root, Role::Fin, {0.31f, -0.05f, -0.32f}, 0.08f);
  return d;
}

inline SkeletonDef eelDef() { return canyonEelProwlerDef(); }

// 6. Twilight Kelp Ray (2.8 m wingspan, X in [-1.4, +1.4], Z in [-1.44, +1.44]).
inline SkeletonDef twilightKelpRayDef() {
  SkeletonDef d{};
  d.species = "twilight-kelp-ray";
  d.mass = 115.f;
  d.bodyLength = 2.88f;
  d.standHeight = 0.38f;
  std::array<V3, maxJoints> w{};
  using marine_detail::addJointWorld;
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.0f, -0.25f}, 0.24f);
  addJointWorld(d, w, "head", root, Role::Head, {0, -0.03f, -1.16f}, 0.18f);
  int t1 = addJointWorld(d, w, "tail.1", root, Role::Tail, {0, -0.04f, 0.42f}, 0.14f);
  int t2 = addJointWorld(d, w, "tail.2", t1, Role::Tail, {0, -0.03f, 0.92f}, 0.09f);
  addJointWorld(d, w, "tail.tip", t2, Role::Tail, {0, 0.02f, 1.38f}, 0.07f);

  // Dual chordwise pectoral wing chains (leading + trailing) x 4 spanwise stations per wing.
  constexpr float spanX[4] = {0.30f, 0.65f, 1.00f, 1.34f};
  constexpr float leadZ[4] = {-0.56f, -0.34f, -0.20f, -0.10f};
  constexpr float trailZ[4] = {0.18f, 0.12f, 0.06f, 0.02f};
  for (int side = 0; side < 2; ++side) {
    float s = side ? 1.f : -1.f;
    char prefix = side ? 'R' : 'L';
    int pLead = root;
    for (int k = 0; k < 4; ++k) {
      char nm[16]{};
      std::snprintf(nm, sizeof(nm), "%c.wLead.%d", prefix, k);
      pLead = addJointWorld(d, w, nm, pLead, Role::Wing,
                            {s * spanX[k], -0.02f, leadZ[k]}, 0.14f - 0.025f * float(k));
    }
    int pTrail = root;
    for (int k = 0; k < 4; ++k) {
      char nm[16]{};
      std::snprintf(nm, sizeof(nm), "%c.wTrail.%d", prefix, k);
      pTrail = addJointWorld(d, w, nm, pTrail, Role::Wing,
                             {s * spanX[k], -0.03f, trailZ[k]}, 0.13f - 0.025f * float(k));
    }
  }
  return d;
}

// 7. Kelp Leaf Ambush Predator (1.45 m long, Z in [-0.725, +0.725]).
inline SkeletonDef kelpLeafAmbushDef() {
  SkeletonDef d{};
  d.species = "kelp-leaf-ambush-predator";
  d.mass = 26.f;
  d.bodyLength = 1.45f;
  d.standHeight = 0.45f;
  std::array<V3, maxJoints> w{};
  using marine_detail::addJointWorld;
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0, 0.0f, -0.14f}, 0.18f);
  addJointWorld(d, w, "head", root, Role::Head, {0, -0.03f, -0.56f}, 0.15f);
  int s1 = addJointWorld(d, w, "spine.1", root, Role::Spine, {0, 0.0f, 0.08f}, 0.15f);
  int t1 = addJointWorld(d, w, "tail.1", s1, Role::Tail, {0, -0.01f, 0.28f}, 0.11f);
  int t2 = addJointWorld(d, w, "tail.2", t1, Role::Tail, {0, -0.01f, 0.48f}, 0.08f);
  addJointWorld(d, w, "tail.tip", t2, Role::Tail, {0, -0.01f, 0.68f}, 0.05f);
  // Hovering pectoral fins.
  addJointWorld(d, w, "L.pec", root, Role::Fin, {-0.23f, -0.12f, -0.14f}, 0.06f);
  addJointWorld(d, w, "R.pec", root, Role::Fin, {0.23f, -0.12f, -0.14f}, 0.06f);
  // Tall lobed dorsal & ventral leafy fins for secondary kelp-drift motion.
  addJointWorld(d, w, "crest.fore", root, Role::Fin, {0, 0.34f, -0.24f}, 0.08f);
  addJointWorld(d, w, "crest.mid", s1, Role::Fin, {0, 0.39f, 0.00f}, 0.09f);
  addJointWorld(d, w, "crest.aft", t1, Role::Fin, {0, 0.32f, 0.24f}, 0.08f);
  addJointWorld(d, w, "ventral.fore", root, Role::Fin, {0, -0.34f, -0.12f}, 0.07f);
  addJointWorld(d, w, "ventral.aft", s1, Role::Fin, {0, -0.28f, 0.24f}, 0.07f);
  return d;
}

// 8. Benthic Spider Crab (1.15 m wide, Y in [0, 0.674], 3 walking pairs + 2 articulated pincers).
inline SkeletonDef benthicSpiderCrabDef() {
  SkeletonDef d{};
  d.species = "benthic-spider-crab";
  d.mass = 2.4f;
  d.bodyLength = 0.74f;
  d.standHeight = 0.42f;
  std::array<V3, maxJoints> w{};
  using marine_detail::addJointWorld;
  int root = addJointWorld(d, w, "carapace", -1, Role::Root,
                           {0, d.standHeight, 0.02f}, 0.22f);
  int lc = addJointWorld(d, w, "L.claw.arm", root, Role::Fin,
                         {-0.28f, 0.34f, -0.22f}, 0.07f);
  addJointWorld(d, w, "L.claw.tip", lc, Role::Fin, {-0.18f, 0.24f, -0.34f}, 0.06f);
  int rc = addJointWorld(d, w, "R.claw.arm", root, Role::Fin,
                         {0.28f, 0.34f, -0.22f}, 0.07f);
  addJointWorld(d, w, "R.claw.tip", rc, Role::Fin, {0.18f, 0.24f, -0.34f}, 0.06f);

  // Exact walking foot tips measured from assets/kelp-canyon/cooked/benthic-spider-crab.pbrbin.
  constexpr float footX[3] = {0.413f, 0.484f, 0.308f};
  constexpr float footZ[3] = {-0.196f, 0.101f, 0.348f};
  constexpr float hipX[3] = {0.21f, 0.23f, 0.18f};
  constexpr float hipZ[3] = {-0.10f, 0.05f, 0.18f};
  constexpr Role roles[4] = {Role::Coxa, Role::Femur, Role::Tibia, Role::Foot};
  constexpr const char *partNames[4] = {"coxa", "femur", "tibia", "foot"};
  constexpr float radii[4] = {0.042f, 0.036f, 0.028f, 0.020f};

  for (int i = 0; i < 6; ++i) {
    int pair = i / 2;
    int side = i % 2;
    float s = side ? 1.f : -1.f;
    V3 coxa{s * hipX[pair], 0.39f, hipZ[pair]};
    V3 foot{s * footX[pair], 0.0f, footZ[pair]};
    V3 lateral = safeUnit({foot.x - coxa.x, 0.f, foot.z - coxa.z}, {s, 0, 0});
    float horiz = length({foot.x - coxa.x, 0.f, foot.z - coxa.z});
    V3 femur = coxa + lateral * (0.52f * horiz) + V3{0, 0.015f, 0};
    V3 tibia = coxa + lateral * (0.90f * horiz) + V3{0, -0.175f, 0};
    V3 pts[4] = {coxa, femur, tibia, foot};

    LimbDef limb{};
    limb.count = 4;
    limb.side = uint8_t(side);
    limb.mirror = int8_t(i ^ 1);
    limb.restFoot = foot;
    limb.reach = length(femur - coxa) + length(tibia - femur) + length(foot - tibia);
    limb.adhesionN = 8.0f;
    for (int j = 0; j < 4; ++j) {
      char nm[16]{};
      std::snprintf(nm, sizeof(nm), "%c%d.%s", side ? 'R' : 'L', pair + 1, partNames[j]);
      int parent = j == 0 ? root : limb.joints[j - 1];
      limb.joints[j] = addJointWorld(d, w, nm, parent, roles[j], pts[j], radii[j], i);
    }
    d.limbs.push_back(limb);
  }
  return d;
}

inline const SkeletonDef &marineSkeletonDef(MarineRigKind kind) {
  static const std::array<SkeletonDef, size_t(MarineRigKind::Count)> defs{{
      leviathanEelDef(),
      anglerPredatorDef(),
      dumboOctopodDef(),
      blindVentCrabDef(),
      canyonEelProwlerDef(),
      twilightKelpRayDef(),
      kelpLeafAmbushDef(),
      benthicSpiderCrabDef(),
  }};
  return defs.at(size_t(kind));
}

inline bool isMarineCrab(MarineRigKind kind) {
  return kind == MarineRigKind::BlindVentCrab || kind == MarineRigKind::BenthicSpiderCrab;
}

// Point-skeleton Stage 2 swimming drive for all 6 pelagic/benthopelagic marine species.
class SwimDrive : public Drive {
  static constexpr float dt = cliff_flight::dt;
  MarineRigKind kind_;
  float phaseOffset_ = 0.f;
  float swimPhase_ = 0.f;

  static void fillLocalPose(MarineRigKind kind, const SkeletonDef &def,
                            float t, float phase, float speedNorm,
                            BodyFrame &outBodyFrame, V3 &outBodyHeave,
                            Rotations &local) {
    using marine_detail::quatAxisAngle;
    using marine_detail::quatEuler;
    local.fill({0, 0, 0, 1});
    outBodyFrame = BodyFrame{};
    outBodyHeave = {};
    float sp = std::clamp(speedNorm, 0.35f, 1.8f);

    if (kind == MarineRigKind::AbyssalLeviathanEel ||
        kind == MarineRigKind::CanyonEelProwler) {
      // Exact Lighthill/Gray anguilliform traveling wave propagating head-to-tail:
      // centerline lateral displacement X(s, t) = A(s) * sin(omega * t - kappa * s),
      // converted to exact tangent-aligned per-segment local FK yaw increments.
      const bool levi = (kind == MarineRigKind::AbyssalLeviathanEel);
      const float omega = (levi ? 2.15f : 3.10f) * (0.75f + 0.35f * sp);
      const float kappa = levi ? 6.80f : 7.40f; // > 1 full wavelength along spine
      const float waveT = t * omega + phase;
      const auto bind = marine_detail::bindPositions(def);
      const float zHead = bind[1].z;
      const float zTail = bind[11].z;
      const float invSpan = 1.f / std::max(0.01f, zTail - zHead);
      const float maxAmp = (levi ? 0.102f : 0.112f) * def.bodyLength * (0.85f + 0.20f * sp);

      auto waveX = [&](float z) -> float {
        float s = std::clamp((z - zHead) * invSpan, 0.f, 1.f);
        float env = 0.08f + 0.92f * s * s;
        return maxAmp * env * std::sin(waveT - kappa * s);
      };

      // Root (joint 0) orientates along the first spine link (0 -> 2).
      float psiPrev = std::clamp(
          std::atan2(waveX(bind[2].z) - waveX(bind[0].z), bind[2].z - bind[0].z),
          -0.45f, 0.45f);
      float rootRoll = (levi ? 0.055f : 0.075f) * std::cos(waveT);
      outBodyFrame =
          quatEuler(0.025f * std::sin(waveT * 0.5f), psiPrev, rootRoll).toFrame();
      outBodyHeave = {waveX(bind[0].z), (levi ? 0.14f : 0.05f) * std::sin(waveT * 0.5f), 0.f};

      // Head (joint 1) counter-steers slightly so snout tracks swimming path smoothly.
      float psiHead = std::clamp(
          std::atan2(waveX(bind[0].z) - waveX(bind[1].z), bind[0].z - bind[1].z),
          -0.35f, 0.35f);
      local[1] = quatEuler(0.02f * std::cos(waveT * 0.5f), psiHead - psiPrev, 0.f);

      // Spine/tail joints 2..11: match exact tangent of each outgoing link.
      for (int i = 0; i < 10; ++i) {
        int j = 2 + i;
        float zA = bind[size_t(j)].z;
        float zB = (i < 9) ? bind[size_t(j + 1)].z : (zA + 0.35f * (zA - bind[size_t(j - 1)].z));
        float psi = std::clamp(std::atan2(waveX(zB) - waveX(zA), zB - zA), -0.68f, 0.68f);
        float dYaw = std::clamp(psi - psiPrev, -0.38f, 0.38f);
        psiPrev += dYaw;
        float s = float(i) / 9.f;
        float pitch = (levi ? 0.018f : 0.024f) * (0.3f + 0.7f * s) *
                      std::cos(waveT * 0.5f - 0.65f * kappa * s);
        local[size_t(j)] = quatEuler(pitch, dYaw, 0.f);
      }
      // Pectoral stabilizers (joints 12..15 on leviathan, 12..13 on prowler).
      float pecFlap = 0.20f * std::sin(waveT * 0.85f + 0.9f);
      if (levi && def.joints.size() >= 16) {
        local[12] = quatEuler(0.08f * std::cos(waveT * 0.85f), 0.06f, pecFlap);
        local[13] = quatEuler(0.f, 0.f, 0.14f * std::sin(waveT * 0.85f + 0.3f));
        local[14] = quatEuler(0.08f * std::cos(waveT * 0.85f), -0.06f, -pecFlap);
        local[15] = quatEuler(0.f, 0.f, -0.14f * std::sin(waveT * 0.85f + 0.3f));
      } else if (!levi && def.joints.size() >= 14) {
        local[12] = quatEuler(0.12f * std::cos(waveT), 0.14f * std::sin(waveT), 0.22f * std::sin(waveT));
        local[13] = quatEuler(0.12f * std::cos(waveT + 0.4f), -0.14f * std::sin(waveT + 0.4f), -0.22f * std::sin(waveT + 0.4f));
      }
      return;
    }

    if (kind == MarineRigKind::AbyssalAnglerPredator) {
      // Carangiform tail sweep + hovering pectoral oscillation + bobbing esca lure.
      const float omega = 2.85f * (0.80f + 0.25f * sp);
      const float w = t * omega + phase;
      outBodyFrame = BodyFrame::fromYawPitchBank(
          0.035f * std::sin(w + 0.4f),
          0.06f + 0.045f * std::sin(w * 0.45f),
          0.04f * std::cos(w * 0.55f));
      outBodyHeave = {0.f, 0.022f * std::sin(w * 0.45f), 0.f};

      local[1] = quatEuler(0.03f * std::sin(w * 0.6f), -0.025f * std::sin(w + 0.4f), 0.f);
      // Carangiform posterior spine/tail (joints 2..5).
      local[2] = quatEuler(0.f, 0.09f * std::sin(w - 0.35f), 0.f);
      local[3] = quatEuler(0.f, 0.19f * std::sin(w - 0.95f), 0.f);
      local[4] = quatEuler(0.f, 0.28f * std::sin(w - 1.55f), 0.f);
      local[5] = quatEuler(0.f, 0.33f * std::sin(w - 2.15f), 0.f);
      // Bobbing dorsal illicium stalk (6) and glowing esca lure (7).
      float lureT = t * 2.1f + phase * 1.3f;
      local[6] = quatEuler(0.18f * std::sin(lureT), 0.10f * std::cos(lureT * 0.7f),
                           0.19f * std::sin(lureT * 0.85f));
      local[7] = quatEuler(0.24f * std::sin(lureT - 0.85f), 0.16f * std::sin(lureT * 1.15f),
                           0.22f * std::cos(lureT - 0.7f));
      // Hovering pectoral fin sculling (joints 8..11).
      float pecL = t * 4.2f + phase;
      float pecR = pecL + 0.65f;
      local[8] = quatEuler(0.18f * std::cos(pecL), 0.28f * std::sin(pecL), 0.20f * std::sin(pecL + 0.7f));
      local[9] = quatEuler(0.f, 0.18f * std::sin(pecL - 0.5f), 0.14f * std::cos(pecL));
      local[10] = quatEuler(0.18f * std::cos(pecR), -0.28f * std::sin(pecR), -0.20f * std::sin(pecR + 0.7f));
      local[11] = quatEuler(0.f, -0.18f * std::sin(pecR - 0.5f), -0.14f * std::cos(pecR));
      return;
    }

    if (kind == MarineRigKind::AbyssalDumboOctopod) {
      // Rhythmic ear-fin flapping + coordinated jet-pulse mantle & 8-arm undulation.
      const float omegaEar = 2.60f * (0.85f + 0.20f * sp);
      const float omegaJet = 1.65f;
      const float wEar = t * omegaEar + phase;
      const float wJet = t * omegaJet + phase * 0.7f;
      float pulse = 0.5f - 0.5f * std::cos(wJet);

      // Graceful forward-gliding mantle tilt (-X pitch tips +Y mantle dome
      // forward along -Z and sweeps the 8 webbed arms aft) matching approved target.
      float glidePitch = -0.58f + 0.085f * std::sin(wJet);
      outBodyFrame =
          quatEuler(glidePitch, 0.06f * std::sin(wJet * 0.5f), 0.07f * std::cos(wEar * 0.5f)).toFrame();
      outBodyHeave = {0.f, 0.028f * std::sin(wJet - 0.6f), 0.f};

      // Mantle bell pitch flex (joints 1..2).
      local[1] = quatEuler(0.06f * std::sin(wJet - 0.4f), 0.f, 0.04f * std::cos(wEar * 0.5f));
      local[2] = quatEuler(0.08f * std::sin(wJet - 0.9f), 0.f, 0.f);

      // Rhythmic ear-fin flapping (joints 3..6).
      float flap = 0.44f * std::sin(wEar);
      float tipLag = 0.26f * std::sin(wEar - 0.85f);
      float feather = 0.18f * std::cos(wEar);
      local[3] = quatEuler(feather, 0.12f * std::cos(wEar), flap);
      local[4] = quatEuler(0.f, 0.f, tipLag);
      local[5] = quatEuler(feather, -0.12f * std::cos(wEar), -flap);
      local[6] = quatEuler(0.f, 0.f, -tipLag);

      // Eight radial webbed arms (joints 7..22): flare on intake, streamline on jet pulse.
      float flare = 0.22f * (0.5f - pulse);
      for (int k = 0; k < 8; ++k) {
        float az = (float(k) + 0.5f) * (2.f * cliff_flight::pi / 8.f);
        // Tangent axis for radial flare outward/inward in XZ.
        V3 tang{-std::sin(az), 0.f, std::cos(az)};
        float armPhase = wJet - 0.55f + 0.35f * std::sin(az * 2.f);
        float baseAngle = flare + 0.12f * std::sin(armPhase);
        float tipAngle = 0.24f * std::sin(armPhase - 0.95f);
        local[size_t(7 + 2 * k)] = quatAxisAngle(tang, baseAngle);
        local[size_t(8 + 2 * k)] = quatAxisAngle(tang, tipAngle);
      }
      return;
    }

    if (kind == MarineRigKind::TwilightKelpRay) {
      // Smooth mobuliform sinusoidal pectoral-wing undulation (spanwise + chordwise wave).
      const float omega = 1.95f * (0.82f + 0.28f * sp);
      const float w = t * omega + phase;
      outBodyFrame = BodyFrame::fromYawPitchBank(
          0.03f * std::sin(w * 0.5f),
          0.055f * std::sin(w - 0.4f),
          0.055f * std::cos(w * 0.5f));
      outBodyHeave = {0.f, 0.11f * std::cos(w - 0.3f), 0.f};

      local[1] = quatEuler(-0.04f * std::sin(w), 0.f, 0.f);
      // Trailing rudder tail (joints 2..4).
      local[2] = quatEuler(0.06f * std::sin(w - 0.8f), 0.06f * std::sin(w * 0.5f - 0.5f), 0.f);
      local[3] = quatEuler(0.09f * std::sin(w - 1.4f), 0.10f * std::sin(w * 0.5f - 1.1f), 0.f);
      local[4] = quatEuler(0.11f * std::sin(w - 2.0f), 0.13f * std::sin(w * 0.5f - 1.7f), 0.f);

      // Wing chains: joints 5..8 (L lead), 9..12 (L trail), 13..16 (R lead), 17..20 (R trail).
      for (int side = 0; side < 2; ++side) {
        float s = side ? 1.f : -1.f;
        int leadBase = side == 0 ? 5 : 13;
        int trailBase = side == 0 ? 9 : 17;
        for (int k = 0; k < 4; ++k) {
          float u = float(k) / 3.f;
          float amp = 0.13f + 0.17f * u;
          float rollLead = s * amp * std::sin(w - 0.62f * float(k));
          float rollTrail = s * (amp * 1.08f) * std::sin(w - 0.62f * float(k) - 0.82f);
          float pitchTwist = 0.05f * std::cos(w - 0.62f * float(k));
          local[size_t(leadBase + k)] = quatEuler(pitchTwist, 0.f, rollLead);
          local[size_t(trailBase + k)] = quatEuler(pitchTwist * 0.8f, 0.f, rollTrail);
        }
      }
      return;
    }

    if (kind == MarineRigKind::KelpLeafAmbushPredator) {
      // Carangiform ambush hover + drifting leafy-fin secondary motion.
      const float omega = 2.25f * (0.82f + 0.25f * sp);
      const float w = t * omega + phase;
      outBodyFrame = BodyFrame::fromYawPitchBank(
          0.03f * std::sin(w + 0.4f),
          0.04f * std::sin(w * 0.45f),
          0.045f * std::cos(w * 0.5f));
      outBodyHeave = {0.f, 0.045f * std::sin(w * 0.45f), 0.f};

      local[1] = quatEuler(0.02f * std::sin(w * 0.5f), -0.025f * std::sin(w + 0.4f), 0.f);
      // Carangiform body/caudal sweep (joints 2..5).
      local[2] = quatEuler(0.f, 0.08f * std::sin(w - 0.4f), 0.f);
      local[3] = quatEuler(0.f, 0.17f * std::sin(w - 1.0f), 0.f);
      local[4] = quatEuler(0.f, 0.25f * std::sin(w - 1.6f), 0.f);
      local[5] = quatEuler(0.f, 0.30f * std::sin(w - 2.2f), 0.f);
      // Hovering pectorals (joints 6..7).
      local[6] = quatEuler(0.16f * std::cos(w * 1.4f), 0.24f * std::sin(w * 1.4f), 0.18f * std::sin(w * 1.4f + 0.6f));
      local[7] = quatEuler(0.16f * std::cos(w * 1.4f + 0.7f), -0.24f * std::sin(w * 1.4f + 0.7f), -0.18f * std::sin(w * 1.4f + 1.3f));
      // Drifting leafy dorsal crests (joints 8..10) and ventral leafy fins (joints 11..12).
      float drift = t * 1.55f + phase * 1.2f;
      local[8] = quatEuler(0.05f * std::sin(drift), 0.12f * std::sin(drift), 0.24f * std::sin(drift + 0.2f));
      local[9] = quatEuler(0.05f * std::sin(drift - 0.7f), 0.14f * std::sin(drift - 0.7f), 0.28f * std::sin(drift - 0.5f));
      local[10] = quatEuler(0.06f * std::sin(drift - 1.4f), 0.16f * std::sin(drift - 1.4f), 0.30f * std::sin(drift - 1.2f));
      local[11] = quatEuler(0.04f * std::cos(drift), 0.10f * std::sin(drift - 0.4f), -0.22f * std::sin(drift - 0.3f));
      local[12] = quatEuler(0.04f * std::cos(drift - 0.9f), 0.12f * std::sin(drift - 1.1f), -0.26f * std::sin(drift - 1.0f));
      return;
    }
  }

public:
  explicit SwimDrive(MarineRigKind kind = MarineRigKind::CanyonEelProwler,
                     float phaseOffset = 0.f)
      : kind_(kind), phaseOffset_(phaseOffset) {}

  MarineRigKind kind() const { return kind_; }

  void initialize(const SkeletonDef &def, CreatureFrame &f, V3 pos = {},
                  V3 facing = {0, 0, -1}) {
    f = CreatureFrame{};
    f.body.position = pos;
    f.body.gravityUp = {0, 1, 0};
    f.body.surfaceUp = {0, 1, 0};
    V3 fwd = safeUnit(facing, {0, 0, -1});
    f.body.facing = fwd;
    f.body.frame.up = {0, 1, 0};
    f.body.frame.forward = fwd;
    f.body.frame.orthonormalize();
    swimPhase_ = 0.f;
    evaluateAt(def, f, 0.f, phaseOffset_, 1.f);
  }

  // Deterministic stateless evaluation at any simulation time (ideal for
  // offline captures at arbitrary --time T and smooth shader sync).
  void evaluateAt(const SkeletonDef &def, CreatureFrame &f, float simTime,
                  float phaseOffset, float speedNorm = 1.f) {
    if (!std::isfinite(simTime))
      simTime = 0.f;
    if (!std::isfinite(phaseOffset))
      phaseOffset = 0.f;
    f.behaviourClock = simTime;
    BodyFrame bodyFrame{};
    V3 heave{};
    Rotations local{};
    fillLocalPose(kind_, def, simTime, phaseOffset, speedNorm, bodyFrame, heave, local);
    f.body.frame = bodyFrame;
    f.body.position = heave;
    f.body.facing = bodyFrame.forward;
    f.body.surfaceUp = bodyFrame.up;
    f.body.gravityUp = {0, 1, 0};
    forwardKinematics(def, f, local);
  }

  void step(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &w) override {
    ++f.tick;
    f.behaviourClock += dt;
    f.body.gravityUp = w.gravityUp(f.body.position);
    float desiredSpeed = length(intent.desiredVelocity);
    float speedNorm = std::clamp(desiredSpeed / std::max(0.25f, def.bodyLength * 0.45f), 0.45f, 1.8f);
    swimPhase_ += dt;

    V3 targetVel = marine_detail::finiteV3(intent.desiredVelocity) ? intent.desiredVelocity : V3{};
    f.body.velocity = cliff_flight::lerp(f.body.velocity, targetVel, 1.f - std::exp(-6.f * dt));
    f.body.position = f.body.position + f.body.velocity * dt;

    BodyFrame localFrame{};
    V3 heave{};
    Rotations local{};
    fillLocalPose(kind_, def, swimPhase_, phaseOffset_, speedNorm, localFrame, heave, local);

    V3 heading = safeUnit(intent.desiredFacing, safeUnit(f.body.velocity, f.body.facing));
    BodyFrame nav{};
    nav.up = safeUnit(f.body.gravityUp);
    nav.forward = safeUnit(heading - nav.up * dot(heading, nav.up), {0, 0, -1});
    nav.orthonormalize();
    Quat qNav = Quat::fromFrame(nav);
    Quat qAnim = Quat::fromFrame(localFrame);
    f.body.frame = detail::compose(qNav, qAnim).toFrame();
    f.body.facing = nav.forward;
    f.body.surfaceUp = nav.up;

    V3 basePos = f.body.position;
    f.body.position = basePos + nav.toWorldDir(heave);
    forwardKinematics(def, f, local);
    f.body.position = basePos;
  }
};

// Point-skeleton Stage 2 buoyancy-reduced benthic crab drive using solveFabrik
// and strict terrain-normal ground contact clamping for both BlindVentCrab
// (8 walking legs, alternating tetrapod/metachronal gait) and BenthicSpiderCrab
// (6 walking legs, alternating tripod gait + 2 articulated crusher pincers).
class BenthicCrabDrive : public Drive {
public:
  struct GroundSample {
    float height = 0.f;
    V3 normal{0, 1, 0};
  };

private:
  static constexpr float dt = cliff_flight::dt;
  static constexpr float gEff = 0.22f * 9.81f; // Buoyancy-reduced underwater gravity

  MarineRigKind kind_;
  float gait_ = 0.f;
  float phaseOffset_ = 0.f;
  std::array<V3, maxLimbs> swingStart_{};
  std::array<float, maxLimbs> liftHeight_{};

  static V3 tangent(V3 v, V3 n) { return v - n * dot(v, n); }

  template <class GroundQuery>
  static GroundSample sampleGround(const GroundQuery &query, float x, float z) {
    GroundSample s = query(x, z);
    if (!std::isfinite(s.height))
      s.height = 0.f;
    s.normal = safeUnit(marine_detail::finiteV3(s.normal) ? s.normal : V3{0, 1, 0});
    if (s.normal.y < 0.25f)
      s.normal = safeUnit({s.normal.x, 0.25f, s.normal.z});
    return s;
  }

  static V3 hipWorld(const SkeletonDef &def, const CreatureFrame &f, int leg) {
    const auto &limb = def.limbs[size_t(leg)];
    V3 rootOffset = def.joints[size_t(limb.joints[0])].rest;
    return f.body.frame.toWorldPoint(f.body.position, rootOffset);
  }

  template <class GroundQuery>
  void solvePose(const SkeletonDef &def, CreatureFrame &f,
                 const GroundQuery &query) const {
    const auto &b = f.body;
    f.joint[0] = b.position;
    f.rotation[0] = Quat::fromFrame(b.frame);

    // Subtle articulated forward pincer/claw probing & guarding motion.
    float clawWave = f.behaviourClock * 1.45f + phaseOffset_;
    if (kind_ == MarineRigKind::BlindVentCrab && def.joints.size() >= 3) {
      for (int c = 0; c < 2; ++c) {
        float s = c ? 1.f : -1.f;
        int j = 1 + c;
        Quat qClaw = marine_detail::quatEuler(
            0.09f * std::sin(clawWave + float(c) * 1.1f),
            s * (0.06f + 0.08f * std::sin(clawWave * 0.7f + float(c))),
            0.f);
        f.rotation[size_t(j)] = detail::compose(f.rotation[0], qClaw);
        f.joint[size_t(j)] = b.frame.toWorldPoint(b.position, def.joints[size_t(j)].rest);
      }
    } else if (kind_ == MarineRigKind::BenthicSpiderCrab && def.joints.size() >= 5) {
      for (int c = 0; c < 2; ++c) {
        float s = c ? 1.f : -1.f;
        int arm = 1 + 2 * c;
        int tip = arm + 1;
        Quat qArm = marine_detail::quatEuler(
            0.08f * std::sin(clawWave + float(c) * 1.2f),
            s * (0.08f * std::cos(clawWave * 0.8f + float(c))),
            s * 0.05f * std::sin(clawWave));
        Quat qTip = marine_detail::quatEuler(
            0.10f * std::sin(clawWave - 0.6f + float(c)),
            -s * 0.07f * std::sin(clawWave * 0.8f),
            0.f);
        f.rotation[size_t(arm)] = detail::compose(f.rotation[0], qArm);
        f.joint[size_t(arm)] = b.frame.toWorldPoint(b.position, def.joints[size_t(arm)].rest);
        f.rotation[size_t(tip)] = detail::compose(f.rotation[size_t(arm)], qTip);
        f.joint[size_t(tip)] =
            f.joint[size_t(arm)] +
            f.rotation[size_t(arm)].toFrame().toWorldDir(def.joints[size_t(tip)].rest);
      }
    }

    // Solve every walking leg with point_skeleton::solveFabrik and clamp feet to seabed.
    for (int i = 0; i < f.footCount; ++i) {
      const auto &limb = def.limbs[size_t(i)];
      const auto &foot = f.feet[size_t(i)];
      V3 target = foot.contact;
      if (foot.state != FootPhase::Planted) {
        float t = std::clamp(foot.swingT, 0.f, 1.f);
        float smooth = t * t * (3.f - 2.f * t);
        V3 n = safeUnit(foot.contactNormal + foot.targetNormal, foot.targetNormal);
        target = cliff_flight::lerp(swingStart_[size_t(i)], foot.target, smooth) +
                 n * (4.f * t * (1.f - t) * liftHeight_[size_t(i)]);
        GroundSample g = sampleGround(query, target.x, target.z);
        if (target.y < g.height)
          target.y = g.height;
      }

      std::array<V3, maxChain> chain{};
      std::array<float, maxChain - 1> lengths{};
      chain[0] = hipWorld(def, f, i);
      for (int j = 1; j < limb.count; ++j) {
        V3 rest = def.joints[size_t(limb.joints[j])].rest;
        chain[size_t(j)] = chain[size_t(j - 1)] + b.frame.toWorldDir(rest);
        lengths[size_t(j - 1)] = length(rest);
      }

      // Clamp target within leg reach so FABRIK never collapses or loses foot pin.
      float maxR = limb.reach * 0.992f;
      V3 toTarget = target - chain[0];
      float dist = length(toTarget);
      if (dist > maxR && dist > 1e-5f)
        target = chain[0] + toTarget * (maxR / dist);

      // Pole follows each leg's true outward-and-upward anatomical plane so
      // knees arch smoothly above the flanks without hairpin folding.
      V3 legOutLocal = limb.restFoot - def.joints[size_t(limb.joints[0])].rest;
      legOutLocal.y = 0.f;
      V3 legOutWorld = safeUnit(b.frame.toWorldDir(legOutLocal),
                                b.frame.right * (limb.side ? 1.f : -1.f));
      V3 pole = safeUnit(b.frame.up * 0.72f + legOutWorld * 0.69f, b.frame.up);
      solveFabrik(chain, lengths, limb.count, target, pole, 1.25f);

      // Enforce non-penetration of the solved toe against the seabed.
      GroundSample tipGround = sampleGround(query, chain[size_t(limb.count - 1)].x,
                                            chain[size_t(limb.count - 1)].z);
      if (chain[size_t(limb.count - 1)].y < tipGround.height - 0.001f) {
        chain[size_t(limb.count - 1)].y = tipGround.height;
        solveFabrik(chain, lengths, limb.count, chain[size_t(limb.count - 1)], pole, 1.25f);
      }

      Quat bodyQ = Quat::fromFrame(b.frame);
      for (int j = 0; j < limb.count; ++j) {
        int idx = limb.joints[j];
        f.joint[size_t(idx)] = chain[size_t(j)];
        int bone = std::min(j + 1, int(limb.count) - 1);
        V3 restDir = b.frame.toWorldDir(def.joints[size_t(limb.joints[bone])].rest);
        V3 posedDir = chain[size_t(bone)] - chain[size_t(bone - 1)];
        f.rotation[size_t(idx)] =
            detail::compose(detail::alignBone(restDir, posedDir), bodyQ);
      }
    }
  }

  template <class GroundQuery>
  void stepWithQuery(const SkeletonDef &def, CreatureFrame &f,
                     const Intent &intent, const GroundQuery &query) {
    auto &b = f.body;
    ++f.tick;
    f.behaviourClock += dt;

    // Average terrain normal across planted feet for smooth carapace alignment.
    V3 avgNormal{};
    float avgGroundY = 0.f;
    int plantedCount = 0;
    for (int i = 0; i < f.footCount; ++i) {
      if (f.feet[size_t(i)].state == FootPhase::Planted) {
        avgNormal = avgNormal + f.feet[size_t(i)].contactNormal;
        avgGroundY += f.feet[size_t(i)].contact.y;
        ++plantedCount;
      }
    }
    GroundSample centerG = sampleGround(query, b.position.x, b.position.z);
    V3 targetUp = plantedCount > 0 ? safeUnit(avgNormal, centerG.normal) : centerG.normal;
    b.surfaceUp = targetUp;

    // Smoothly align carapace up to seabed normal.
    V3 oldUp = b.frame.up;
    V3 rollAxis = cross(oldUp, targetUp);
    float sinA = length(rollAxis);
    if (sinA > 1e-6f) {
      float angle = std::atan2(sinA, dot(oldUp, targetUp)) * (1.f - std::exp(-7.5f * dt));
      V3 axis = rollAxis * (1.f / sinA);
      b.frame.up = cliff_flight::rotateAroundAxis(oldUp, axis, angle);
      b.frame.forward = cliff_flight::rotateAroundAxis(b.frame.forward, axis, angle);
    }

    // Yaw gently toward desired facing.
    V3 desiredHeading = safeUnit(tangent(intent.desiredFacing, b.frame.up), b.frame.forward);
    float yawErr = std::atan2(dot(cross(b.frame.forward, desiredHeading), b.frame.up),
                              dot(b.frame.forward, desiredHeading));
    float maxYaw = 2.4f * dt;
    float yawStep = std::clamp(yawErr, -maxYaw, maxYaw);
    b.frame.forward = cliff_flight::rotateAroundAxis(b.frame.forward, b.frame.up, yawStep);
    b.frame.orthonormalize();
    b.facing = b.frame.forward;

    // Buoyancy-reduced horizontal velocity with hydrodynamic water drag.
    V3 desiredVel = tangent(marine_detail::finiteV3(intent.desiredVelocity)
                                ? intent.desiredVelocity
                                : V3{},
                            targetUp);
    float speed = length(desiredVel);
    b.velocity = cliff_flight::lerp(b.velocity, desiredVel, 1.f - std::exp(-5.5f * dt));
    b.position = b.position + b.velocity * dt;

    // Buoyancy-reduced vertical spring-damper keeping carapace seated above seabed.
    GroundSample nextG = sampleGround(query, b.position.x, b.position.z);
    float baseY = plantedCount > 0 ? 0.55f * (avgGroundY / float(plantedCount)) + 0.45f * nextG.height
                                   : nextG.height;
    float bob = 0.012f * def.standHeight * std::sin(gait_ * 4.f * cliff_flight::pi);
    float targetY = baseY + def.standHeight + bob;
    float errY = targetY - b.position.y;
    float velY = dot(b.velocity, {0, 1, 0});
    float accY = 38.f * errY - 9.5f * velY - 0.15f * gEff * (plantedCount == 0 ? 1.f : 0.f);
    velY += accY * dt;
    b.position.y = std::max(nextG.height + 0.55f * def.standHeight,
                            std::min(nextG.height + 1.35f * def.standHeight,
                                     b.position.y + velY * dt));
    b.velocity.y = velY;

    // Metachronal / tripod gait clock scaled by speed.
    const bool eightLeg = (f.footCount == 8);
    const float duty = eightLeg ? 0.68f : 0.66f;
    const float cycleSec = std::clamp(def.bodyLength * 2.1f / std::max(0.08f, speed), 0.75f, 2.2f);
    gait_ += (speed > 0.004f ? dt / cycleSec : 0.f);
    gait_ -= std::floor(gait_);

    const int minSupport = eightLeg ? 4 : 3;
    auto countPlanted = [&]() {
      int n = 0;
      for (int i = 0; i < f.footCount; ++i)
        n += (f.feet[size_t(i)].state == FootPhase::Planted);
      return n;
    };

    V3 lead = tangent(b.velocity, targetUp) * (0.45f * (1.f - duty) * cycleSec);
    for (int i = 0; i < f.footCount; ++i) {
      int pair = i / 2;
      int side = i % 2;
      // Alternating tetrapod/metachronal wave (8 legs) or alternating tripod (6 legs).
      float offset = eightLeg ? (0.5f * float(side) + 0.25f * float(pair))
                              : (0.5f * float((pair + side) % 2));
      float ph = gait_ + offset + phaseOffset_ * 0.15f;
      ph -= std::floor(ph);
      auto &foot = f.feet[size_t(i)];
      foot.phase = ph;

      const auto &limb = def.limbs[size_t(i)];
      V3 hip = hipWorld(def, f, i);
      V3 neutralOffset = limb.restFoot - def.joints[size_t(limb.joints[0])].rest;
      V3 ideal = hip + b.frame.toWorldDir(neutralOffset) + lead;
      GroundSample idealG = sampleGround(query, ideal.x, ideal.z);
      ideal.y = idealG.height;

      if (foot.state == FootPhase::Planted) {
        // Keep planted foot clamped strictly to seabed height.
        GroundSample pinG = sampleGround(query, foot.contact.x, foot.contact.z);
        foot.contact.y = pinG.height;
        foot.contactNormal = pinG.normal;
        float distFromHip = length(foot.contact - hip);
        bool overStretched = distFromHip > limb.reach * 0.88f;
        bool wantSwing = (speed > 0.005f && ph >= duty) || overStretched;
        bool neighborSwinging =
            (i >= 2 && f.feet[size_t(i - 2)].state != FootPhase::Planted) ||
            (i + 2 < f.footCount && f.feet[size_t(i + 2)].state != FootPhase::Planted);
        if (wantSwing && !neighborSwinging && countPlanted() > minSupport) {
          swingStart_[size_t(i)] = foot.contact;
          foot.target = ideal;
          foot.targetNormal = idealG.normal;
          liftHeight_[size_t(i)] = std::clamp(0.28f * def.standHeight, 0.032f, 0.12f);
          foot.swingT = 0.f;
          foot.state = FootPhase::Swinging;
          foot.load = 0.f;
        } else {
          foot.load = def.mass * gEff / float(std::max(1, countPlanted()));
        }
      } else {
        float swingDur = std::max(0.16f, (1.f - duty) * cycleSec);
        foot.swingT = std::min(1.f, foot.swingT + dt / swingDur);
        foot.target = ideal;
        foot.targetNormal = idealG.normal;
        if (foot.swingT >= 1.f) {
          foot.contact = ideal;
          foot.contactNormal = idealG.normal;
          foot.state = FootPhase::Planted;
          foot.surface = SurfaceKind::Ground;
          foot.swingT = 0.f;
          ++foot.contactSeq;
          ++f.eventSeq;
        }
      }
    }

    // Keep planted hips strictly inside leg reach so FABRIK hits every pinned
    // seabed contact with sub-millimetre accuracy.
    for (int pass = 0; pass < 3; ++pass) {
      bool adjusted = false;
      for (int i = 0; i < f.footCount; ++i) {
        const auto &foot = f.feet[size_t(i)];
        if (foot.state != FootPhase::Planted)
          continue;
        V3 delta = foot.contact - hipWorld(def, f, i);
        float span = length(delta);
        float maxSpan = def.limbs[size_t(i)].reach * 0.985f;
        if (span > maxSpan && span > 1e-5f) {
          b.position = b.position + delta * ((span - maxSpan) / span);
          adjusted = true;
        }
      }
      if (!adjusted)
        break;
    }

    solvePose(def, f, query);
  }

public:
  explicit BenthicCrabDrive(MarineRigKind kind = MarineRigKind::BlindVentCrab,
                            float phaseOffset = 0.f)
      : kind_(kind), phaseOffset_(phaseOffset) {}

  void shiftHorizontal(CreatureFrame &f, V3 shift) {
    f.body.position = f.body.position - shift;
    for (int i = 0; i < f.jointCount; ++i)
      f.joint[size_t(i)] = f.joint[size_t(i)] - shift;
    for (int i = 0; i < f.footCount; ++i) {
      f.feet[size_t(i)].contact = f.feet[size_t(i)].contact - shift;
      f.feet[size_t(i)].target = f.feet[size_t(i)].target - shift;
      swingStart_[size_t(i)] = swingStart_[size_t(i)] - shift;
    }
  }

  template <class GroundQuery>
  void initialize(const SkeletonDef &def, CreatureFrame &f,
                  const GroundQuery &query, V3 startXZ = {},
                  V3 facing = {0, 0, -1}) {
    f = CreatureFrame{};
    GroundSample g = sampleGround(query, startXZ.x, startXZ.z);
    auto &b = f.body;
    b.gravityUp = {0, 1, 0};
    b.surfaceUp = g.normal;
    b.frame.up = g.normal;
    b.frame.forward = safeUnit(tangent(facing, g.normal), {0, 0, -1});
    b.frame.orthonormalize();
    b.facing = b.frame.forward;
    b.position = {startXZ.x, g.height + def.standHeight, startXZ.z};
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    gait_ = 0.f;

    for (int i = 0; i < f.footCount; ++i) {
      const auto &limb = def.limbs[size_t(i)];
      V3 hip = hipWorld(def, f, i);
      V3 neutralOffset = limb.restFoot - def.joints[size_t(limb.joints[0])].rest;
      V3 pt = hip + b.frame.toWorldDir(neutralOffset);
      GroundSample fg = sampleGround(query, pt.x, pt.z);
      pt.y = fg.height;
      auto &foot = f.feet[size_t(i)];
      foot.contact = foot.target = pt;
      foot.contactNormal = foot.targetNormal = fg.normal;
      foot.state = FootPhase::Planted;
      foot.surface = SurfaceKind::Ground;
      foot.load = def.mass * gEff / float(std::max<int>(1, f.footCount));
      swingStart_[size_t(i)] = pt;
      liftHeight_[size_t(i)] = 0.25f * def.standHeight;
    }
    // Keep planted hips strictly inside leg reach so FABRIK hits every pinned
    // seabed contact with sub-millimetre accuracy.
    for (int pass = 0; pass < 3; ++pass) {
      bool adjusted = false;
      for (int i = 0; i < f.footCount; ++i) {
        const auto &foot = f.feet[size_t(i)];
        if (foot.state != FootPhase::Planted)
          continue;
        V3 delta = foot.contact - hipWorld(def, f, i);
        float span = length(delta);
        float maxSpan = def.limbs[size_t(i)].reach * 0.985f;
        if (span > maxSpan && span > 1e-5f) {
          b.position = b.position + delta * ((span - maxSpan) / span);
          adjusted = true;
        }
      }
      if (!adjusted)
        break;
    }

    solvePose(def, f, query);
  }

  void initialize(const SkeletonDef &def, CreatureFrame &f,
                  const CreatureWorld &w, V3 startXZ = {},
                  V3 facing = {0, 0, -1}) {
    auto query = [&](float x, float z) -> GroundSample {
      Hit h = w.ray({x, startXZ.y + 2.5f, z}, {0, -1, 0}, 6.f);
      if (h.hit)
        return {h.point.y, h.normal};
      float h0 = float(w.column(x, z).solid);
      return {h0, {0, 1, 0}};
    };
    initialize(def, f, query, startXZ, facing);
  }

  template <class GroundQuery>
  void stepQuery(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
                 const GroundQuery &query) {
    stepWithQuery(def, f, intent, query);
  }

  void step(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &w) override {
    auto query = [&](float x, float z) -> GroundSample {
      float refY = f.body.position.y;
      Hit h = w.ray({x, refY + 1.5f, z}, {0, -1, 0}, 4.f);
      if (h.hit)
        return {h.point.y, h.normal};
      float h0 = float(w.column(x, z).solid);
      constexpr float eps = 0.12f;
      float hx = float(w.column(x + eps, z).solid) - float(w.column(x - eps, z).solid);
      float hz = float(w.column(x, z + eps).solid) - float(w.column(x, z - eps).solid);
      V3 n = safeUnit({-hx, 2.f * eps, -hz});
      return {h0, n};
    };
    stepWithQuery(def, f, intent, query);
  }
};

} // namespace creature

namespace planet::marine_life {

inline std::optional<creature::MarineRigKind> rigKindFor(specimens::Species s) {
  using S = specimens::Species;
  using K = creature::MarineRigKind;
  switch (s) {
  case S::Leviathan:  return K::AbyssalLeviathanEel;
  case S::Angler:     return K::AbyssalAnglerPredator;
  case S::Octopod:    return K::AbyssalDumboOctopod;
  case S::VentCrab:   return K::BlindVentCrab;
  case S::Prowler:    return K::CanyonEelProwler;
  case S::Ray:        return K::TwilightKelpRay;
  case S::AmbushFish: return K::KelpLeafAmbushPredator;
  case S::SpiderCrab: return K::BenthicSpiderCrab;
  default:            return std::nullopt;
  }
}

inline int biolumGlowKind(specimens::Species s) {
  switch (s) {
  case specimens::Leviathan: return 1;
  case specimens::Angler:    return 2;
  case specimens::Prowler:   return 3;
  case specimens::Octopod:   return 4;
  default:                   return 0;
  }
}

namespace detail {

struct WeightAccum {
  std::array<uint16_t, 4> j{0, 0, 0, 0};
  std::array<float, 4> w{0, 0, 0, 0};

  void add(int joint, float weight) {
    if (!(weight > 1e-6f) || joint < 0)
      return;
    for (int k = 0; k < 4; ++k) {
      if (w[size_t(k)] > 0.f && j[size_t(k)] == uint16_t(joint)) {
        w[size_t(k)] += weight;
        return;
      }
    }
    int slot = 0;
    for (int k = 1; k < 4; ++k)
      if (w[size_t(k)] < w[size_t(slot)])
        slot = k;
    if (weight > w[size_t(slot)]) {
      j[size_t(slot)] = uint16_t(joint);
      w[size_t(slot)] = weight;
    }
  }

  pbr_asset::SkinVertex finish(uint16_t fallbackJoint = 0) const {
    pbr_asset::SkinVertex out{};
    float sum = w[0] + w[1] + w[2] + w[3];
    if (!(sum > 1e-6f)) {
      out.joints[0] = fallbackJoint;
      out.weights[0] = 1.f;
      return out;
    }
    float inv = 1.f / sum;
    for (int k = 0; k < 4; ++k) {
      out.joints[k] = w[size_t(k)] > 0.f ? j[size_t(k)] : fallbackJoint;
      out.weights[k] = w[size_t(k)] * inv;
    }
    return out;
  }
};

inline float smoothstep(float e0, float e1, float x) {
  float t = std::clamp((x - e0) / std::max(1e-6f, e1 - e0), 0.f, 1.f);
  return t * t * (3.f - 2.f * t);
}

inline float pointSegmentDistSq(V3 p, V3 a, V3 b, float &outT) {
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

// Smooth Gaussian weights along an ordered chain of longitudinal Z joints.
inline void addZChain(WeightAccum &acc, const std::array<V3, creature::maxJoints> &bind,
                      const int *joints, int count, float z, float sigma, float scale = 1.f) {
  if (scale <= 1e-5f)
    return;
  float inv2s2 = 0.5f / (sigma * sigma);
  for (int i = 0; i < count; ++i) {
    float dz = z - bind[size_t(joints[i])].z;
    acc.add(joints[i], scale * std::exp(-dz * dz * inv2s2));
  }
}

} // namespace detail

// Binds smooth, anatomical point-skeleton skin weights onto a loaded CWEPBR1
// package in memory (covers all LOD0/LOD1/LOD2 vertices seamlessly without
// mutating cooked .pbrbin files on disk).
inline void bindPackageSkin(pbr_asset::Package &pkg, creature::MarineRigKind kind) {
  const auto &def = creature::marineSkeletonDef(kind);
  const auto bind = creature::marine_detail::bindPositions(def);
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

  pkg.skinVertices.resize(pkg.vertices.size());
  using detail::WeightAccum;
  using detail::smoothstep;

  for (size_t vi = 0; vi < pkg.vertices.size(); ++vi) {
    const V3 p = pkg.vertices[vi].pos;
    WeightAccum acc{};

    switch (kind) {
    case creature::MarineRigKind::AbyssalLeviathanEel: {
      constexpr int chain[12] = {1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
      float pecMask = smoothstep(0.68f, 1.05f, std::abs(p.x)) *
                      smoothstep(-4.2f, -3.2f, p.z) *
                      (1.f - smoothstep(-0.6f, 0.4f, p.z));
      detail::addZChain(acc, bind, chain, 12, p.z, 0.92f, 1.f - pecMask);
      if (pecMask > 1e-4f) {
        int rj = p.x < 0.f ? 12 : 14;
        int tj = rj + 1;
        float t = smoothstep(0.82f, 1.85f, std::abs(p.x));
        acc.add(rj, pecMask * (1.f - t));
        acc.add(tj, pecMask * t);
      }
      break;
    }
    case creature::MarineRigKind::CanyonEelProwler: {
      constexpr int chain[12] = {1, 0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
      float pecMask = smoothstep(0.20f, 0.30f, std::abs(p.x)) *
                      smoothstep(-0.62f, -0.45f, p.z) *
                      (1.f - smoothstep(-0.14f, 0.02f, p.z));
      detail::addZChain(acc, bind, chain, 12, p.z, 0.28f, 1.f - pecMask);
      if (pecMask > 1e-4f) {
        acc.add(p.x < 0.f ? 12 : 13, pecMask);
      }
      break;
    }
    case creature::MarineRigKind::AbyssalAnglerPredator: {
      constexpr int chain[6] = {1, 0, 2, 3, 4, 5};
      // Arched dorsal illicium & glowing esca lure above the forehead.
      float lureMask = smoothstep(0.068f, 0.092f, p.y) *
                       (1.f - smoothstep(-0.065f, -0.025f, p.z)) *
                       (1.f - smoothstep(0.022f, 0.042f, std::abs(p.x)));
      // Lateral pectoral fins.
      float pecMask = smoothstep(0.082f, 0.106f, std::abs(p.x)) *
                      smoothstep(-0.042f, -0.015f, p.z) *
                      (1.f - smoothstep(0.032f, 0.058f, p.z)) * (1.f - lureMask);
      float bodyMask = std::max(0.f, 1.f - lureMask - pecMask);
      detail::addZChain(acc, bind, chain, 6, p.z, 0.075f, bodyMask);
      if (lureMask > 1e-4f) {
        float tip = smoothstep(-0.155f, -0.255f, p.z);
        acc.add(6, lureMask * (1.f - tip));
        acc.add(7, lureMask * tip);
      }
      if (pecMask > 1e-4f) {
        int rj = p.x < 0.f ? 8 : 10;
        float tip = smoothstep(0.092f, 0.135f, std::abs(p.x));
        acc.add(rj, pecMask * (1.f - tip));
        acc.add(rj + 1, pecMask * tip);
      }
      break;
    }
    case creature::MarineRigKind::AbyssalDumboOctopod: {
      // Lateral ear fins at upper mantle sides.
      float earMask = smoothstep(0.050f, 0.070f, std::abs(p.x)) *
                      smoothstep(0.018f, 0.038f, p.y) *
                      (1.f - smoothstep(0.085f, 0.112f, p.y));
      if (earMask > 1e-4f) {
        int rj = p.x < 0.f ? 3 : 5;
        float tip = smoothstep(0.062f, 0.110f, std::abs(p.x));
        acc.add(rj, earMask * (1.f - tip));
        acc.add(rj + 1, earMask * tip);
      }
      float rem = 1.f - earMask;
      if (rem > 1e-4f) {
        float upperMask = smoothstep(-0.025f, 0.025f, p.y);
        if (upperMask > 1e-4f) {
          float dome = smoothstep(0.06f, 0.145f, p.y);
          float mid = smoothstep(0.0f, 0.065f, p.y) * (1.f - dome);
          float rootW = 1.f - smoothstep(0.0f, 0.065f, p.y);
          acc.add(0, rem * upperMask * rootW);
          acc.add(1, rem * upperMask * mid);
          acc.add(2, rem * upperMask * dome);
        }
        float armMask = 1.f - upperMask;
        if (armMask > 1e-4f) {
          // Smooth angular softmax across the 8 radial webbed arms (joints 7..22).
          float az = std::atan2(p.z, p.x);
          if (az < 0.f)
            az += 2.f * cliff_flight::pi;
          float fArm = az / (2.f * cliff_flight::pi / 8.f) - 0.5f;
          int a0 = (int(std::floor(fArm)) % 8 + 8) % 8;
          int a1 = (a0 + 1) % 8;
          float frac = fArm - std::floor(fArm);
          float w1 = frac * frac * (3.f - 2.f * frac);
          float w0 = 1.f - w1;
          float down = smoothstep(-0.015f, -0.155f, p.y);
          float tipW = smoothstep(-0.075f, -0.165f, p.y);
          float midW = down * (1.f - tipW);
          float rootW = 1.f - down;
          acc.add(0, rem * armMask * rootW);
          acc.add(7 + 2 * a0, rem * armMask * midW * w0);
          acc.add(8 + 2 * a0, rem * armMask * tipW * w0);
          acc.add(7 + 2 * a1, rem * armMask * midW * w1);
          acc.add(8 + 2 * a1, rem * armMask * tipW * w1);
        }
      }
      break;
    }
    case creature::MarineRigKind::TwilightKelpRay: {
      constexpr int spine[5] = {1, 0, 2, 3, 4};
      float wingMask = smoothstep(0.20f, 0.36f, std::abs(p.x)) *
                       smoothstep(-1.12f, -0.82f, p.z) *
                       (1.f - smoothstep(0.32f, 0.62f, p.z));
      detail::addZChain(acc, bind, spine, 5, p.z, 0.42f, 1.f - wingMask);
      if (wingMask > 1e-4f) {
        int leadBase = p.x < 0.f ? 5 : 13;
        int trailBase = p.x < 0.f ? 9 : 17;
        float ax = std::abs(p.x);
        // Spanwise interpolation across the 4 wing stations.
        float spanU = std::clamp((ax - 0.30f) / (1.34f - 0.30f), 0.f, 1.f) * 3.f;
        int s0 = std::min(2, int(std::floor(spanU)));
        int s1 = s0 + 1;
        float sf = spanU - float(s0);
        // Chordwise interpolation between leading and trailing wing chains.
        float zL = bind[size_t(leadBase + s0)].z * (1.f - sf) +
                   bind[size_t(leadBase + s1)].z * sf;
        float zT = bind[size_t(trailBase + s0)].z * (1.f - sf) +
                   bind[size_t(trailBase + s1)].z * sf;
        float cf = smoothstep(zL, zT, p.z);
        acc.add(leadBase + s0, wingMask * (1.f - sf) * (1.f - cf));
        acc.add(leadBase + s1, wingMask * sf * (1.f - cf));
        acc.add(trailBase + s0, wingMask * (1.f - sf) * cf);
        acc.add(trailBase + s1, wingMask * sf * cf);
      }
      break;
    }
    case creature::MarineRigKind::KelpLeafAmbushPredator: {
      constexpr int chain[6] = {1, 0, 2, 3, 4, 5};
      float crestMask = smoothstep(0.18f, 0.28f, p.y) *
                        smoothstep(-0.46f, -0.32f, p.z) *
                        (1.f - smoothstep(0.28f, 0.42f, p.z));
      float ventMask = smoothstep(-0.18f, -0.27f, p.y) *
                       smoothstep(-0.32f, -0.18f, p.z) *
                       (1.f - smoothstep(0.28f, 0.40f, p.z));
      float pecMask = smoothstep(0.145f, 0.205f, std::abs(p.x)) *
                      smoothstep(-0.32f, -0.22f, p.z) *
                      (1.f - smoothstep(-0.02f, 0.08f, p.z)) *
                      (1.f - crestMask) * (1.f - ventMask);
      float bodyMask = std::max(0.f, 1.f - crestMask - ventMask - pecMask);
      detail::addZChain(acc, bind, chain, 6, p.z, 0.19f, bodyMask);
      if (crestMask > 1e-4f) {
        constexpr int crests[3] = {8, 9, 10};
        detail::addZChain(acc, bind, crests, 3, p.z, 0.18f, crestMask);
      }
      if (ventMask > 1e-4f) {
        constexpr int vents[2] = {11, 12};
        detail::addZChain(acc, bind, vents, 2, p.z, 0.20f, ventMask);
      }
      if (pecMask > 1e-4f) {
        acc.add(p.x < 0.f ? 6 : 7, pecMask);
      }
      break;
    }
    case creature::MarineRigKind::BlindVentCrab:
    case creature::MarineRigKind::BenthicSpiderCrab: {
      const bool vent = (kind == creature::MarineRigKind::BlindVentCrab);
      // Carapace central dome vs forward claws vs individual walking legs.
      float coreRx = vent ? 0.105f : 0.24f;
      float coreRz = vent ? 0.095f : 0.22f;
      float coreY = vent ? 0.115f : 0.34f;
      float ellipse = (p.x * p.x) / (coreRx * coreRx) +
                      ((p.z - 0.015f) * (p.z - 0.015f)) / (coreRz * coreRz);
      float carapaceMask = (1.f - smoothstep(0.75f, 1.35f, ellipse)) *
                           smoothstep(coreY - (vent ? 0.045f : 0.10f), coreY, p.y);
      float clawMask = (1.f - smoothstep(vent ? -0.095f : -0.22f,
                                         vent ? -0.065f : -0.15f, p.z)) *
                       smoothstep(vent ? 0.055f : 0.12f,
                                  vent ? 0.095f : 0.20f, p.y) *
                       (1.f - carapaceMask);
      float legMask = std::max(0.f, 1.f - carapaceMask - clawMask);

      acc.add(0, carapaceMask);
      if (clawMask > 1e-4f) {
        if (vent) {
          acc.add(p.x < 0.f ? 1 : 2, clawMask);
        } else {
          int arm = p.x < 0.f ? 1 : 3;
          float tip = smoothstep(-0.24f, -0.34f, p.z);
          acc.add(arm, clawMask * (1.f - tip));
          acc.add(arm + 1, clawMask * tip);
        }
      }
      if (legMask > 1e-4f) {
        // Assign to closest walking leg on the matching left/right side.
        uint8_t side = p.x >= 0.f ? 1 : 0;
        int bestLimb = -1;
        int bestSeg = 0;
        float bestSegT = 0.f;
        float bestD2 = 1e30f;
        for (size_t li = 0; li < def.limbs.size(); ++li) {
          const auto &limb = def.limbs[li];
          if (limb.side != side)
            continue;
          for (int seg = 0; seg < limb.count - 1; ++seg) {
            float t = 0.f;
            float d2 = detail::pointSegmentDistSq(
                p, bind[size_t(limb.joints[seg])],
                bind[size_t(limb.joints[seg + 1])], t);
            if (d2 < bestD2) {
              bestD2 = d2;
              bestLimb = int(li);
              bestSeg = seg;
              bestSegT = t;
            }
          }
        }
        if (bestLimb >= 0) {
          const auto &limb = def.limbs[size_t(bestLimb)];
          // Smooth blend along the matched leg segment + soft root transition to carapace.
          float wA = 1.f - bestSegT;
          float wB = bestSegT;
          int jA = limb.joints[bestSeg];
          int jB = limb.joints[bestSeg + 1];
          float rootBlend = bestSeg == 0 ? (1.f - smoothstep(0.0f, 0.45f, bestSegT)) * 0.45f : 0.f;
          acc.add(0, legMask * rootBlend);
          acc.add(jA, legMask * (1.f - rootBlend) * wA);
          acc.add(jB, legMask * (1.f - rootBlend) * wB);
        } else {
          acc.add(0, legMask);
        }
      }
      break;
    }
    default:
      acc.add(0, 1.f);
      break;
    }

    pkg.skinVertices[vi] = acc.finish(0);
  }
}

// Convert a point-skeleton CreatureFrame into model-local 4x4 bone skin matrices
// ready for GPU SSBO upload (binding 15).
inline void evaluateLocalBonePalette(const creature::SkeletonDef &def,
                                     const creature::CreatureFrame &f,
                                     creature::MarineRigKind kind,
                                     std::array<Matrix, creature::maxJoints> &out,
                                     V3 anchorOrigin = {},
                                     const cliff_flight::BodyFrame *anchorFrame = nullptr) {
  const auto bind = creature::marine_detail::bindPositions(def);
  const Matrix id = pbr_asset::identityMatrix();
  out.fill(id);

  const creature::Quat invAnchor =
      anchorFrame ? creature::marine_detail::quatInverse(creature::Quat::fromFrame(*anchorFrame))
                  : creature::Quat{0, 0, 0, 1};

  // Volume-preserving mantle jet-pulse radial breathing on Dumbo Octopod.
  float octoPulse = 0.f;
  if (kind == creature::MarineRigKind::AbyssalDumboOctopod)
    octoPulse = 0.5f - 0.5f * std::cos(f.behaviourClock * 1.65f);

  const int n = std::min(int(f.jointCount), std::min(int(def.joints.size()), creature::maxJoints));
  for (int i = 0; i < n; ++i) {
    V3 p = anchorFrame ? anchorFrame->toLocalPoint(anchorOrigin, f.joint[size_t(i)])
                       : (f.joint[size_t(i)] - anchorOrigin);
    creature::Quat q = anchorFrame
                           ? creature::detail::compose(invAnchor, f.rotation[size_t(i)])
                           : f.rotation[size_t(i)];
    auto pose = q.toFrame();

    float sx = 1.f, sy = 1.f, sz = 1.f;
    if (kind == creature::MarineRigKind::AbyssalDumboOctopod &&
        def.joints[size_t(i)].role == creature::Role::Mantle) {
      float squeeze = 0.065f * octoPulse;
      sx = 1.f - squeeze;
      sz = 1.f - squeeze;
      sy = 1.f + squeeze * 1.15f;
    }

    V3 rx = pose.right * sx;
    V3 ry = pose.up * sy;
    V3 rz = (pose.forward * -1.f) * sz;
    V3 b = bind[size_t(i)];
    V3 t = p - (rx * b.x + ry * b.y + rz * b.z);
    Matrix m{{{rx.x, rx.y, rx.z, 0.f,
               ry.x, ry.y, ry.z, 0.f,
               rz.x, rz.y, rz.z, 0.f,
               t.x,  t.y,  t.z,  1.f}}};
    bool ok = true;
    for (float v : m.e)
      ok &= std::isfinite(v);
    out[size_t(i)] = ok ? m : id;
  }
}

// Per-instance marine fauna controller used by planet::specimens::Layer.
// Maintains persistent point-skeleton state (SwimDrive or BenthicCrabDrive)
// and exports model-local bone palettes for GPU skinning.
struct FaunaController {
  creature::MarineRigKind kind = creature::MarineRigKind::CanyonEelProwler;
  creature::CreatureFrame frame{};
  creature::SwimDrive swim;
  creature::BenthicCrabDrive crab;
  bool initialized = false;
  double lastTime = -1.e9;
  // A crab that starts or restarts runs warm-up ticks before its first pose.
  // warmBudget caps how many of them one update may run, so a crab that
  // streams in can spread them over a few frames. It returns to no cap when
  // the warm-up ends.
  int warmLeft = 0;
  int warmBudget = std::numeric_limits<int>::max();

  explicit FaunaController(creature::MarineRigKind k = creature::MarineRigKind::CanyonEelProwler,
                           float phaseOffset = 0.f)
      : kind(k), swim(k, phaseOffset), crab(k, phaseOffset) {}

  template <class GroundHeightFn>
  void update(double simTime, float phaseOffset, const specimens::Pose &basePose,
              GroundHeightFn &&groundAt,
              std::array<Matrix, creature::maxJoints> &outPalette) {
    const auto &def = creature::marineSkeletonDef(kind);
    if (!creature::isMarineCrab(kind)) {
      swim.evaluateAt(def, frame, float(simTime), phaseOffset, 1.f);
      evaluateLocalBonePalette(def, frame, kind, outPalette);
      initialized = true;
      lastTime = simTime;
      return;
    }

    // Local tangent-space ground query around the crab's seabed Pose.
    // Converts local asset (x, z) metres -> planet radial -> height offset in local Y.
    const double invScale = 1.0 / std::max(0.05, basePose.scale);
    auto localGroundY = [&](float lx, float lz) -> float {
      Axis worldPt = basePose.point({double(lx), 0.0, double(lz)});
      Axis n = normalized(worldPt);
      double bed = groundAt(n);
      Axis bedPt = n * (radius + bed);
      double dy = inner(bedPt - basePose.foot, basePose.axes.y) * invScale;
      // Clamp steep micro-steps cleanly so crab stays well-proportioned on boulders.
      return float(std::clamp(dy, -0.65 * double(def.standHeight), 0.65 * double(def.standHeight)));
    };
    auto queryObj = [&](float lx, float lz) -> creature::BenthicCrabDrive::GroundSample {
      float h0 = localGroundY(lx, lz);
      constexpr float eps = 0.06f;
      float hx = localGroundY(lx + eps, lz) - localGroundY(lx - eps, lz);
      float hz = localGroundY(lx, lz + eps) - localGroundY(lx, lz - eps);
      V3 n = cliff_flight::safeUnit({-hx, 2.f * eps, -hz});
      return {h0, n};
    };

    // Because Pose already translates the crab along its seabed patrol loop,
    // keep the crab centered at local XZ = (0, 0) while feeding its patrol
    // forward velocity so legs execute full metachronal/tripod stepping and
    // ground-contact IK over local terrain relief.
    const float walkSpeed = kind == creature::MarineRigKind::BlindVentCrab ? 0.14f : 0.24f;
    creature::Intent intent{};
    intent.desiredFacing = {0, 0, -1};
    intent.desiredVelocity = {0, 0, -walkSpeed};

    auto stepCentered = [&]() {
      crab.stepQuery(def, frame, intent, queryObj);
      V3 shift{frame.body.position.x, 0.f, frame.body.position.z};
      crab.shiftHorizontal(frame, shift);
    };

    double delta = simTime - lastTime;
    if (!initialized || delta < -0.001 || delta > 1.5) {
      crab.initialize(def, frame, queryObj, {0, 0, 0}, {0, 0, -1});
      warmLeft = 48 + (int(std::floor(std::abs(simTime * 15.0 + double(phaseOffset) * 23.0))) % 72);
      initialized = true;
    } else if (warmLeft == 0 && delta > 1e-4) {
      int steps = std::clamp(int(std::round(delta / double(cliff_flight::dt))), 1, 30);
      for (int k = 0; k < steps; ++k)
        stepCentered();
    }
    if (warmLeft > 0) {
      int ticks = std::min(warmLeft, warmBudget);
      for (int k = 0; k < ticks; ++k)
        stepCentered();
      warmLeft -= ticks;
      if (warmLeft == 0)
        warmBudget = std::numeric_limits<int>::max();
    }
    lastTime = simTime;
    evaluateLocalBonePalette(def, frame, kind, outPalette);
  }
};

} // namespace planet::marine_life
