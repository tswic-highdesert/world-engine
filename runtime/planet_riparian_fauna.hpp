#pragma once
#include "creature_world.hpp"
#include "pbr_asset.hpp"
#include "planet_ecosystem.hpp"
#include "point_skeleton.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <optional>
#include <vector>

namespace creature {

enum class RiparianRigKind : uint8_t {
  ArmoredMudSkittererCrab = 0,
  EstuarineWaderBird,
  AmphibiousCreekOtter,
  Count
};

enum class RiparianBehaviour : uint16_t {
  Idle = 0,
  CrabScuttle,
  CrabThreatRaise,
  WaderWade,
  WaderDipForage,
  WaderStartleFlap,
  OtterBask,
  OtterLandBound,
  OtterSwimUndulate
};

namespace riparian_detail {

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

inline void addFourJointLimb(SkeletonDef &d, std::array<V3, maxJoints> &world,
                             int parentJoint, int limbIndex, int side,
                             const std::array<V3, 4> &pts,
                             const std::array<float, 4> &radii,
                             const std::array<const char *, 4> &parts,
                             const char *prefix, float adhesionN = 0.f) {
  constexpr std::array<Role, 4> roles{Role::Coxa, Role::Femur, Role::Tibia,
                                      Role::Foot};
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
  V3 poleWorld = safeUnit(bodyFrame.toWorldDir(poleLocal), {0, 1, 0});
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

inline void solveFreeChain(const std::array<V3, maxJoints> &bind,
                           CreatureFrame &f, const int *joints, int count,
                           const std::array<V3, 3> &targetDirsWorld,
                           const BodyFrame &refFrame, float rollTwist = 0.f) {
  Quat refQ = Quat::fromFrame(refFrame);
  for (int k = 0; k < count - 1; ++k) {
    int ja = joints[k];
    int jb = joints[k + 1];
    V3 bindSeg = bind[size_t(jb)] - bind[size_t(ja)];
    float segLen = length(bindSeg);
    V3 dirW = safeUnit(targetDirsWorld[size_t(k)], refFrame.toWorldDir(bindSeg));
    f.joint[size_t(jb)] = f.joint[size_t(ja)] + dirW * segLen;
    V3 dirLocal = refFrame.toLocalDir(dirW);
    Quat segQ = detail::alignBone(bindSeg, dirLocal);
    if (std::abs(rollTwist) > 1e-4f)
      segQ = detail::compose(segQ, quatAxisAngle(safeUnit(dirLocal), rollTwist));
    f.rotation[size_t(ja)] = detail::compose(refQ, segQ);
  }
  f.rotation[size_t(joints[count - 1])] = f.rotation[size_t(joints[count - 2])];
}

struct ShoreSample {
  float groundY = 0.f;
  float waterY = -10.f;
  V3 normal{0, 1, 0};
  bool onRock = false;
  float waterDepth() const { return std::max(0.f, waterY - groundY); }
};

using ShoreQuery = std::function<ShoreSample(float, float)>;

} // namespace riparian_detail

// ---------------------------------------------------------------------------
// 1. Armored Mud-Skitterer Crab (0.68 m wide, 0.38 m tall, 0.61 m deep, -Z fwd).
//    33 joints (3 carapace + 6x4 walking legs + 2x3 articulated pincer arms).
//    Joint coordinates measured directly from armored-mud-skitterer-crab.pbrbin.
// ---------------------------------------------------------------------------
inline SkeletonDef armoredMudSkittererCrabDef() {
  SkeletonDef d{};
  d.species = "armored-mud-skitterer-crab";
  d.mass = 4.6f;
  d.bodyLength = 0.61f;
  d.standHeight = 0.22f;
  std::array<V3, maxJoints> w{};
  using riparian_detail::addFourJointLimb;
  using riparian_detail::addJointWorld;

  // Carapace core (0..2)
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0.f, 0.220f, 0.055f}, 0.145f);
  int thorax = addJointWorld(d, w, "thorax", root, Role::Spine, {0.f, 0.245f, -0.045f}, 0.135f);
  addJointWorld(d, w, "abdomen", root, Role::Pelvis, {0.f, 0.225f, 0.155f}, 0.130f);

  // 6 Walking Legs (limbs 0..5, joints 3..26): 3 left/right pairs
  const std::array<const char *, 4> parts{"coxa", "femr", "tibi", "foot"};
  const std::array<float, 4> rad{0.036f, 0.030f, 0.022f, 0.018f};
  struct PairSpec {
    const char *lName, *rName;
    V3 coxa, femur, tibia, foot;
  };
  constexpr std::array<PairSpec, 3> pairs{{
      {"L1", "R1", {0.140f, 0.210f, -0.015f}, {0.240f, 0.215f, -0.025f},
       {0.238f, 0.125f, -0.042f}, {0.214f, 0.000f, -0.056f}},
      {"L2", "R2", {0.165f, 0.215f, 0.095f}, {0.285f, 0.210f, 0.112f},
       {0.322f, 0.120f, 0.114f}, {0.312f, 0.000f, 0.112f}},
      {"L3", "R3", {0.145f, 0.205f, 0.185f}, {0.268f, 0.200f, 0.218f},
       {0.265f, 0.110f, 0.252f}, {0.210f, 0.000f, 0.274f}},
  }};
  for (int p = 0; p < 3; ++p) {
    const auto &sp = pairs[size_t(p)];
    auto mirrorX = [](V3 v, float s) { return V3{v.x * s, v.y, v.z}; };
    addFourJointLimb(d, w, root, p * 2 + 0, 0,
                     {mirrorX(sp.coxa, -1.f), mirrorX(sp.femur, -1.f),
                      mirrorX(sp.tibia, -1.f), mirrorX(sp.foot, -1.f)},
                     rad, parts, sp.lName, 25.f);
    addFourJointLimb(d, w, root, p * 2 + 1, 1,
                     {mirrorX(sp.coxa, 1.f), mirrorX(sp.femur, 1.f),
                      mirrorX(sp.tibia, 1.f), mirrorX(sp.foot, 1.f)},
                     rad, parts, sp.rName, 25.f);
  }

  // 2 Articulated Front Pincers / Chelipeds (joints 27..32)
  for (int side = 0; side < 2; ++side) {
    float s = side ? 1.f : -1.f;
    int c0 = addJointWorld(d, w, side ? "R.claw.shld" : "L.claw.shld", thorax,
                           Role::Coxa, {s * 0.195f, 0.250f, -0.095f}, 0.045f);
    int c1 = addJointWorld(d, w, side ? "R.claw.elbw" : "L.claw.elbw", c0,
                           Role::Femur, {s * 0.160f, 0.232f, -0.170f}, 0.048f);
    addJointWorld(d, w, side ? "R.claw.tip" : "L.claw.tip", c1, Role::Mantle,
                  {s * 0.095f, 0.215f, -0.255f}, 0.052f);
  }
  return d;
}

// ---------------------------------------------------------------------------
// 2. Estuarine Wader Bird (1.18 m tall, 0.98 m beak-to-tail, -Z forward).
//    24 joints (8 spine/S-neck/head/tail + 8 wing + 8 long wading legs).
//    Joint coordinates measured directly from estuarine-wader-bird.pbrbin.
// ---------------------------------------------------------------------------
inline SkeletonDef estuarineWaderBirdDef() {
  SkeletonDef d{};
  d.species = "estuarine-wader-bird";
  d.mass = 3.8f;
  d.bodyLength = 0.98f;
  d.standHeight = 0.56f;
  std::array<V3, maxJoints> w{};
  using riparian_detail::addFourJointLimb;
  using riparian_detail::addJointWorld;

  // Spine, S-neck, skull+spear beak, tail (0..7)
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0.f, 0.560f, 0.050f}, 0.115f);
  int pelvis = addJointWorld(d, w, "pelvis", root, Role::Pelvis, {0.f, 0.530f, 0.170f}, 0.105f);
  int chest = addJointWorld(d, w, "chest", root, Role::Spine, {0.f, 0.650f, -0.090f}, 0.112f);
  int nLo = addJointWorld(d, w, "neck.lo", chest, Role::Neck, {0.f, 0.780f, -0.155f}, 0.055f);
  int nMid = addJointWorld(d, w, "neck.mid", nLo, Role::Neck, {0.f, 0.920f, -0.205f}, 0.042f);
  int nHi = addJointWorld(d, w, "neck.hi", nMid, Role::Neck, {0.f, 1.045f, -0.175f}, 0.038f);
  addJointWorld(d, w, "head", nHi, Role::Head, {0.f, 1.105f, -0.170f}, 0.050f);
  addJointWorld(d, w, "tail", pelvis, Role::Tail, {0.f, 0.480f, 0.330f}, 0.068f);

  // Left & Right Folded Wings (8..15)
  for (int side = 0; side < 2; ++side) {
    float s = side ? 1.f : -1.f;
    int w0 = addJointWorld(d, w, side ? "R.wing.shld" : "L.wing.shld", chest,
                           Role::Wing, {s * 0.105f, 0.660f, -0.080f}, 0.052f);
    int w1 = addJointWorld(d, w, side ? "R.wing.elbw" : "L.wing.elbw", w0,
                           Role::Wing, {s * 0.135f, 0.610f, 0.065f}, 0.050f);
    int w2 = addJointWorld(d, w, side ? "R.wing.wrst" : "L.wing.wrst", w1,
                           Role::Wing, {s * 0.115f, 0.555f, 0.210f}, 0.044f);
    addJointWorld(d, w, side ? "R.wing.prim" : "L.wing.prim", w2, Role::Wing,
                  {s * 0.070f, 0.480f, 0.390f}, 0.038f);
  }

  // Left & Right Long Wading Legs (limbs 0..1, joints 16..23)
  const std::array<const char *, 4> legParts{"hip", "knee", "ankl", "foot"};
  const std::array<float, 4> legRad{0.034f, 0.022f, 0.018f, 0.048f};
  addFourJointLimb(d, w, pelvis, 0, 0,
                   {V3{-0.070f, 0.500f, 0.060f}, V3{-0.072f, 0.300f, 0.074f},
                    V3{-0.080f, 0.130f, 0.062f}, V3{-0.092f, 0.000f, 0.002f}},
                   legRad, legParts, "L");
  addFourJointLimb(d, w, pelvis, 1, 1,
                   {V3{0.070f, 0.500f, 0.060f}, V3{0.072f, 0.300f, 0.074f},
                    V3{0.080f, 0.130f, 0.062f}, V3{0.092f, 0.000f, 0.002f}},
                   legRad, legParts, "R");
  return d;
}

// ---------------------------------------------------------------------------
// 3. Amphibious Creek Otter (1.35 m long, swim pivot with min_y = -0.1835 m).
//    25 joints (9 spine/neck/head/3-seg tail + 4x4 webbed legs).
//    Joint coordinates measured directly from amphibious-creek-otter.pbrbin.
// ---------------------------------------------------------------------------
inline SkeletonDef amphibiousCreekOtterDef() {
  SkeletonDef d{};
  d.species = "amphibious-creek-otter";
  d.mass = 11.5f;
  d.bodyLength = 1.35f;
  d.standHeight = 0.1835f; // Feet sit at y = -0.1835 in local swim-pivot coords.
  std::array<V3, maxJoints> w{};
  using riparian_detail::addFourJointLimb;
  using riparian_detail::addJointWorld;

  // Spine, head, and 3-segment undulating swimming tail (0..8)
  int root = addJointWorld(d, w, "root", -1, Role::Root, {0.f, 0.015f, -0.110f}, 0.118f);
  int pelvis = addJointWorld(d, w, "pelvis", root, Role::Pelvis, {0.f, -0.010f, 0.095f}, 0.112f);
  int spine = addJointWorld(d, w, "spine", root, Role::Spine, {0.f, 0.025f, -0.210f}, 0.114f);
  int chest = addJointWorld(d, w, "chest", spine, Role::Spine, {0.f, 0.035f, -0.345f}, 0.110f);
  int neck = addJointWorld(d, w, "neck", chest, Role::Neck, {0.f, 0.075f, -0.495f}, 0.082f);
  addJointWorld(d, w, "head", neck, Role::Head, {0.f, 0.105f, -0.610f}, 0.072f);
  int t1 = addJointWorld(d, w, "tail.1", pelvis, Role::Tail, {0.f, -0.005f, 0.250f}, 0.058f);
  int t2 = addJointWorld(d, w, "tail.2", t1, Role::Tail, {0.f, 0.005f, 0.415f}, 0.038f);
  addJointWorld(d, w, "tail.tip", t2, Role::Tail, {0.f, -0.005f, 0.610f}, 0.022f);

  // 4 Webbed Legs (limbs 0..3, joints 9..24)
  const std::array<const char *, 4> fParts{"shld", "elbw", "wrst", "foot"};
  const std::array<const char *, 4> rParts{"hip", "knee", "ankl", "foot"};
  const std::array<float, 4> fRad{0.044f, 0.036f, 0.030f, 0.038f};
  const std::array<float, 4> rRad{0.048f, 0.038f, 0.032f, 0.042f};
  addFourJointLimb(d, w, chest, 0, 0,
                   {V3{-0.115f, -0.015f, -0.315f}, V3{-0.118f, -0.085f, -0.295f},
                    V3{-0.118f, -0.140f, -0.335f}, V3{-0.118f, -0.1835f, -0.365f}},
                   fRad, fParts, "FL");
  addFourJointLimb(d, w, chest, 1, 1,
                   {V3{0.115f, -0.015f, -0.315f}, V3{0.118f, -0.085f, -0.295f},
                    V3{0.118f, -0.140f, -0.335f}, V3{0.118f, -0.1835f, -0.365f}},
                   fRad, fParts, "FR");
  addFourJointLimb(d, w, pelvis, 2, 0,
                   {V3{-0.115f, -0.020f, 0.115f}, V3{-0.118f, -0.085f, 0.130f},
                    V3{-0.118f, -0.145f, 0.095f}, V3{-0.118f, -0.1835f, 0.065f}},
                   rRad, rParts, "RL");
  addFourJointLimb(d, w, pelvis, 3, 1,
                   {V3{0.115f, -0.020f, 0.115f}, V3{0.118f, -0.085f, 0.130f},
                    V3{0.118f, -0.145f, 0.095f}, V3{0.118f, -0.1835f, 0.065f}},
                   rRad, rParts, "RR");
  return d;
}

inline const SkeletonDef &riparianSkeletonDef(RiparianRigKind kind) {
  static const SkeletonDef crab = armoredMudSkittererCrabDef();
  static const SkeletonDef wader = estuarineWaderBirdDef();
  static const SkeletonDef otter = amphibiousCreekOtterDef();
  switch (kind) {
  case RiparianRigKind::ArmoredMudSkittererCrab:
    return crab;
  case RiparianRigKind::EstuarineWaderBird:
    return wader;
  case RiparianRigKind::AmphibiousCreekOtter:
    return otter;
  default:
    return crab;
  }
}

// ---------------------------------------------------------------------------
// Drive 1: Armored Mud-Skitterer Crab (120 Hz deterministic)
// Lateral 6-leg tripod FABRIK scuttle on wet mud & tidepool rock, plus
// articulated twin-pincer defensive threat-raise on observer proximity.
// ---------------------------------------------------------------------------
class CoastalCrabDrive : public Drive {
  float phaseOffset_ = 0.f;
  float gaitCycle_ = 0.f;
  float threatBlend_ = 0.f;
  float targetThreat_ = 0.f;
  float lookYaw_ = 0.f;
  std::array<V3, 6> swingStart_{};
  std::array<V3, 6> swingGoal_{};
  std::array<V3, 6> swingGoalNormal_{};
  bool ready_ = false;

  // Classic alternating hexapod tripod gait: {L1, R2, L3} vs {R1, L2, R3}
  static float tripodOffset(int limb) {
    constexpr std::array<float, 6> p{0.00f, 0.50f, 0.50f, 0.00f, 0.00f, 0.50f};
    return p[size_t(limb)];
  }

public:
  explicit CoastalCrabDrive(float phaseOffset = 0.f) : phaseOffset_(phaseOffset) {
    swingGoalNormal_.fill({0, 1, 0});
  }

  void setStimulus(float threat, float lookYaw) {
    targetThreat_ = std::clamp(threat, 0.f, 1.f);
    lookYaw_ = std::clamp(lookYaw, -1.1f, 1.1f);
  }
  float threatAmount() const { return threatBlend_; }

  void initialize(const SkeletonDef &def, CreatureFrame &f,
                  const riparian_detail::ShoreQuery &query,
                  V3 startPos = {0, 0, 0}, V3 facing = {0, 0, -1}) {
    f = CreatureFrame{};
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    f.behaviour = uint16_t(RiparianBehaviour::Idle);
    auto g = query(startPos.x, startPos.z);
    f.body.position = {startPos.x, g.groundY, startPos.z};
    f.body.facing = safeUnit({facing.x, 0.f, facing.z}, {0, 0, -1});
    f.body.gravityUp = {0, 1, 0};
    f.body.surfaceUp = safeUnit(g.normal);
    f.body.frame.up = safeUnit(f.body.surfaceUp * 0.55f + V3{0, 0.45f, 0});
    f.body.frame.forward =
        safeUnit(f.body.facing - f.body.frame.up * dot(f.body.facing, f.body.frame.up),
                 {0, 0, -1});
    f.body.frame.orthonormalize();

    Rotations local{};
    forwardKinematics(def, f, local);
    const auto bind = riparian_detail::bindPositions(def);
    for (int i = 0; i < int(def.limbs.size()); ++i) {
      V3 footRest = bind[size_t(def.limbs[size_t(i)].joints[3])];
      V3 worldEst = f.body.position + f.body.frame.toWorldDir(footRest);
      auto fg = query(worldEst.x, worldEst.z);
      V3 grounded{worldEst.x, fg.groundY, worldEst.z};
      auto &ft = f.feet[size_t(i)];
      ft.contact = ft.target = grounded;
      ft.contactNormal = ft.targetNormal = safeUnit(fg.normal);
      ft.state = FootPhase::Planted;
      ft.phase = tripodOffset(i);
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
                 const riparian_detail::ShoreQuery &query) {
    if (!ready_)
      initialize(def, f, query);
    const float dt = cliff_flight::dt;
    ++f.tick;
    f.behaviourClock += dt;

    threatBlend_ += (targetThreat_ - threatBlend_) * (1.f - std::exp(-5.5f * dt));

    // Lateral scuttle velocity (crabs naturally move sideways relative to carapace).
    V3 desiredV{intent.desiredVelocity.x, 0.f, intent.desiredVelocity.z};
    float maxSpd = 0.92f;
    float dMag = length(desiredV);
    if (dMag > maxSpd)
      desiredV = desiredV * (maxSpd / dMag);
    float vAlpha = 1.f - std::exp(-9.0f * dt);
    f.body.velocity.x += (desiredV.x - f.body.velocity.x) * vAlpha;
    f.body.velocity.z += (desiredV.z - f.body.velocity.z) * vAlpha;
    f.body.velocity.y = 0.f;

    f.body.position.x += f.body.velocity.x * dt;
    f.body.position.z += f.body.velocity.z * dt;
    float speed = std::hypot(f.body.velocity.x, f.body.velocity.z);
    float movingBlend = riparian_detail::smoothstep(0.03f, 0.16f, speed);

    // Keep carapace facing desiredFacing (observer during threat, or perpendicular to scuttle).
    V3 wantF = safeUnit({intent.desiredFacing.x, 0.f, intent.desiredFacing.z}, f.body.facing);
    V3 curF = safeUnit({f.body.facing.x, 0.f, f.body.facing.z}, {0, 0, -1});
    float turnAngle = std::atan2(curF.z * wantF.x - curF.x * wantF.z,
                                 std::clamp(curF.x * wantF.x + curF.z * wantF.z, -1.f, 1.f));
    float stepTurn = std::clamp(turnAngle, -3.5f * dt, 3.5f * dt);
    float ct = std::cos(stepTurn), st = std::sin(stepTurn);
    V3 newF = safeUnit({curF.x * ct + curF.z * st, 0.f, -curF.x * st + curF.z * ct}, curF);
    f.body.facing = newF;

    if (speed > 0.03f) {
      float cadence = std::clamp(1.75f + speed * 2.95f, 1.75f, 4.6f);
      gaitCycle_ = std::fmod(gaitCycle_ + cadence * dt, 1.f);
    }

    auto gCenter = query(f.body.position.x, f.body.position.z);
    f.body.surfaceUp = safeUnit(f.body.surfaceUp * 0.85f + safeUnit(gCenter.normal) * 0.15f);

    const float t = f.behaviourClock + phaseOffset_;
    float bob = movingBlend * 0.008f * std::sin(gaitCycle_ * 4.f * cliff_flight::pi) +
                threatBlend_ * 0.022f;
    f.body.position.y = gCenter.groundY + bob;

    BodyFrame flatFrame{};
    flatFrame.up = {0, 1, 0};
    flatFrame.forward = newF;
    flatFrame.orthonormalize();

    // Carapace tilts back (raises front) during threat-raise and rocks subtly during scuttle.
    V3 bodyUp = safeUnit(f.body.surfaceUp * 0.62f + V3{0, 0.38f, 0});
    f.body.frame.up = bodyUp;
    f.body.frame.forward = safeUnit(newF - bodyUp * dot(newF, bodyUp), newF);
    f.body.frame.orthonormalize();

    f.behaviour = uint16_t(threatBlend_ > 0.35f ? RiparianBehaviour::CrabThreatRaise
                           : movingBlend > 0.15f ? RiparianBehaviour::CrabScuttle
                                                 : RiparianBehaviour::Idle);

    const auto bind = riparian_detail::bindPositions(def);
    Rotations local{};
    using riparian_detail::quatEuler;
    float scuttleRoll = movingBlend * 0.055f * std::sin(gaitCycle_ * 2.f * cliff_flight::pi);
    float threatPitch = 0.24f * threatBlend_ + 0.03f * std::sin(t * 4.2f) * threatBlend_;
    local[0] = quatEuler(threatPitch, 0.f, scuttleRoll);
    local[1] = quatEuler(0.10f * threatBlend_, lookYaw_ * 0.12f * threatBlend_, 0.f);
    local[2] = quatEuler(-0.08f * threatBlend_, 0.f, 0.f);

    forwardKinematics(def, f, local);

    // Slope compliance so every walking leg stays within FABRIK reach.
    {
      float drop = 0.f;
      for (int i = 0; i < 6; ++i) {
        if (f.feet[size_t(i)].state != FootPhase::Planted)
          continue;
        const auto &limb = def.limbs[size_t(i)];
        V3 cPos = f.joint[size_t(limb.joints[0])];
        V3 tgt = f.feet[size_t(i)].contact;
        tgt.y = query(tgt.x, tgt.z).groundY;
        float d = length(tgt - cPos);
        if (d > limb.reach * 0.97f)
          drop = std::max(drop, d - limb.reach * 0.97f + 0.004f);
      }
      if (drop > 0.f) {
        f.body.position.y -= std::min(drop, 0.045f);
        forwardKinematics(def, f, local);
      }
    }

    // 6-leg FABRIK tripod stepping & exact terrain grounding
    const float duty = 0.56f;
    const float stepLift = 0.036f;
    const float strideHorizon = 0.068f;
    for (int i = 0; i < 6; ++i) {
      auto &ft = f.feet[size_t(i)];
      const auto &limb = def.limbs[size_t(i)];
      V3 restFoot = bind[size_t(limb.joints[3])];
      V3 lead = f.body.velocity * (strideHorizon * movingBlend);
      V3 nomW = f.body.position + flatFrame.toWorldDir({restFoot.x, 0.f, restFoot.z}) + lead;
      auto gNom = query(nomW.x, nomW.z);
      V3 idealFoot{nomW.x, gNom.groundY, nomW.z};

      float ph = std::fmod(gaitCycle_ + tripodOffset(i), 1.f);
      if (ph < 0.f)
        ph += 1.f;
      ft.phase = ph;

      bool shouldSwing = (movingBlend > 0.12f) && (ph >= duty);
      float plantedDist = length(ft.contact - f.joint[size_t(limb.joints[0])]);
      if (!shouldSwing && movingBlend > 0.12f && plantedDist > limb.reach * 0.94f)
        shouldSwing = true;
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
        V3 interp = swingStart_[size_t(i)] * (1.f - sSmooth) +
                    swingGoal_[size_t(i)] * sSmooth;
        auto gMid = query(interp.x, interp.z);
        footPos = {interp.x, std::max(interp.y, gMid.groundY) + arc, interp.z};
        ft.target = swingGoal_[size_t(i)];
        ft.targetNormal = swingGoalNormal_[size_t(i)];
        ft.swingT = swingU;
        ft.load = 0.f;
      } else {
        if (ft.state != FootPhase::Planted) {
          auto gLand = query(swingGoal_[size_t(i)].x, swingGoal_[size_t(i)].z);
          ft.contact = {swingGoal_[size_t(i)].x, gLand.groundY, swingGoal_[size_t(i)].z};
          ft.contactNormal = safeUnit(gLand.normal);
          ft.state = FootPhase::Planted;
          ft.swingT = 0.f;
          ++ft.contactSeq;
        } else {
          auto gPin = query(ft.contact.x, ft.contact.z);
          ft.contact.y = gPin.groundY;
          ft.contactNormal = safeUnit(gPin.normal);
        }
        ft.target = ft.contact;
        ft.targetNormal = ft.contactNormal;
        ft.load = 1.f / 6.f;
        footPos = ft.contact;
      }

      float s = (limb.side == 0) ? -1.f : 1.f;
      // Crab knees arch high & outward!
      V3 poleLocal{s * 0.52f, 0.85f, 0.f};
      riparian_detail::solveLimbChain(def, bind, f, i, footPos, ft.contactNormal,
                                      poleLocal, f.body.frame, 2.35f);
    }

    // Articulate twin front pincers (joints 27..32):
    // Calm idle holds claws tucked slightly forward; threat-raise spreads and
    // elevates both armored chelipeds upward & outward with snappy wave cycles!
    const BodyFrame thoraxFrame = f.rotation[1].toFrame();
    for (int side = 0; side < 2; ++side) {
      float s = side ? 1.f : -1.f;
      int baseJ = 27 + side * 3;
      int cJoints[3]{baseJ, baseJ + 1, baseJ + 2};
      float idleBreath = std::sin(t * 2.2f + float(side) * 1.1f);
      float threatSnap = std::sin(t * 5.8f + float(side) * 0.7f);
      float raise = threatBlend_;
      // Shoulder-to-elbow & elbow-to-claw target directions in thorax frame
      V3 bindD0 = safeUnit(bind[size_t(baseJ + 1)] - bind[size_t(baseJ)]);
      V3 bindD1 = safeUnit(bind[size_t(baseJ + 2)] - bind[size_t(baseJ + 1)]);
      V3 threatD0 = safeUnit({s * (0.48f + 0.10f * threatSnap),
                              0.68f + 0.14f * threatSnap, -0.55f});
      V3 threatD1 = safeUnit({s * (0.18f + 0.12f * threatSnap),
                              0.52f + 0.18f * threatSnap, -0.82f});
      V3 idleD0 = safeUnit(bindD0 + V3{0.f, 0.08f * idleBreath, 0.f});
      V3 idleD1 = safeUnit(bindD1 + V3{0.f, 0.10f * idleBreath, 0.f});
      V3 d0 = safeUnit(idleD0 * (1.f - raise) + threatD0 * raise);
      V3 d1 = safeUnit(idleD1 * (1.f - raise) + threatD1 * raise);
      std::array<V3, 3> dirsW{thoraxFrame.toWorldDir(d0),
                              thoraxFrame.toWorldDir(d1),
                              thoraxFrame.toWorldDir(d1)};
      riparian_detail::solveFreeChain(bind, f, cJoints, 3, dirsW, thoraxFrame,
                                      s * 0.18f * raise);
    }
  }

  void step(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &world) override {
    auto query = [&](float x, float z) -> riparian_detail::ShoreSample {
      float h = world.heightSource ? world.heightSource(x, z) : 0.f;
      constexpr float eps = 0.06f;
      float hx = world.heightSource
                     ? world.heightSource(x + eps, z) - world.heightSource(x - eps, z)
                     : 0.f;
      float hz = world.heightSource
                     ? world.heightSource(x, z + eps) - world.heightSource(x, z - eps)
                     : 0.f;
      return {h, -10.f, safeUnit({-hx, 2.f * eps, -hz}), false};
    };
    stepQuery(def, f, intent, query);
  }
};

// ---------------------------------------------------------------------------
// Drive 2: Estuarine Wader Bird (120 Hz deterministic)
// Long-legged bipedal wading stride with backward-bending ankle/knee FABRIK,
// periodic S-neck/beak dip-forage cycle, avian head stabilization, and
// observer-triggered wing-spread startle flap.
// ---------------------------------------------------------------------------
class EstuarineWaderDrive : public Drive {
  float phaseOffset_ = 0.f;
  float gaitCycle_ = 0.f;
  float forageBlend_ = 0.f;
  float startleBlend_ = 0.f;
  float targetForage_ = 0.f;
  float targetStartle_ = 0.f;
  float lookYaw_ = 0.f;
  std::array<V3, 2> swingStart_{};
  std::array<V3, 2> swingGoal_{};
  std::array<V3, 2> swingGoalNormal_{{V3{0, 1, 0}, V3{0, 1, 0}}};
  bool ready_ = false;

public:
  explicit EstuarineWaderDrive(float phaseOffset = 0.f) : phaseOffset_(phaseOffset) {}

  void setTargets(float forage, float startle, float lookYaw) {
    targetForage_ = std::clamp(forage, 0.f, 1.f);
    targetStartle_ = std::clamp(startle, 0.f, 1.f);
    lookYaw_ = std::clamp(lookYaw, -0.95f, 0.95f);
  }
  float startleAmount() const { return startleBlend_; }
  float forageAmount() const { return forageBlend_; }

  void initialize(const SkeletonDef &def, CreatureFrame &f,
                  const riparian_detail::ShoreQuery &query,
                  V3 startPos = {0, 0, 0}, V3 facing = {0, 0, -1}) {
    f = CreatureFrame{};
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    f.behaviour = uint16_t(RiparianBehaviour::Idle);
    auto g = query(startPos.x, startPos.z);
    f.body.position = {startPos.x, g.groundY, startPos.z};
    f.body.facing = safeUnit({facing.x, 0.f, facing.z}, {0, 0, -1});
    f.body.gravityUp = {0, 1, 0};
    f.body.surfaceUp = safeUnit(g.normal);
    f.body.frame.up = {0, 1, 0};
    f.body.frame.forward = f.body.facing;
    f.body.frame.orthonormalize();

    Rotations local{};
    forwardKinematics(def, f, local);
    const auto bind = riparian_detail::bindPositions(def);
    for (int i = 0; i < 2; ++i) {
      V3 footRest = bind[size_t(def.limbs[size_t(i)].joints[3])];
      V3 worldEst = f.body.position + f.body.frame.toWorldDir(footRest);
      auto fg = query(worldEst.x, worldEst.z);
      V3 grounded{worldEst.x, fg.groundY, worldEst.z};
      auto &ft = f.feet[size_t(i)];
      ft.contact = ft.target = grounded;
      ft.contactNormal = ft.targetNormal = safeUnit(fg.normal);
      ft.state = FootPhase::Planted;
      ft.phase = i == 0 ? 0.f : 0.5f;
      ft.load = 0.5f;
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
                 const riparian_detail::ShoreQuery &query) {
    if (!ready_)
      initialize(def, f, query);
    const float dt = cliff_flight::dt;
    ++f.tick;
    f.behaviourClock += dt;

    forageBlend_ += (targetForage_ * (1.f - targetStartle_) - forageBlend_) *
                    (1.f - std::exp(-3.2f * dt));
    startleBlend_ += (targetStartle_ - startleBlend_) * (1.f - std::exp(-6.5f * dt));

    V3 desiredV{intent.desiredVelocity.x, 0.f, intent.desiredVelocity.z};
    float dMag = length(desiredV);
    if (dMag > 1.25f)
      desiredV = desiredV * (1.25f / dMag);
    if (forageBlend_ > 0.45f)
      desiredV = desiredV * (1.f - 0.85f * forageBlend_);
    float vAlpha = 1.f - std::exp(-5.5f * dt);
    f.body.velocity.x += (desiredV.x - f.body.velocity.x) * vAlpha;
    f.body.velocity.z += (desiredV.z - f.body.velocity.z) * vAlpha;
    f.body.velocity.y = 0.f;

    f.body.position.x += f.body.velocity.x * dt;
    f.body.position.z += f.body.velocity.z * dt;
    float speed = std::hypot(f.body.velocity.x, f.body.velocity.z);
    float movingBlend = riparian_detail::smoothstep(0.04f, 0.20f, speed);

    V3 wantF = speed > 0.08f
                   ? V3{f.body.velocity.x / speed, 0.f, f.body.velocity.z / speed}
                   : safeUnit({intent.desiredFacing.x, 0.f, intent.desiredFacing.z},
                              f.body.facing);
    V3 curF = safeUnit({f.body.facing.x, 0.f, f.body.facing.z}, {0, 0, -1});
    float turnAngle = std::atan2(curF.z * wantF.x - curF.x * wantF.z,
                                 std::clamp(curF.x * wantF.x + curF.z * wantF.z, -1.f, 1.f));
    float stepTurn = std::clamp(turnAngle, -2.6f * dt, 2.6f * dt);
    float ct = std::cos(stepTurn), st = std::sin(stepTurn);
    V3 newF = safeUnit({curF.x * ct + curF.z * st, 0.f, -curF.x * st + curF.z * ct}, curF);
    f.body.facing = newF;

    if (speed > 0.04f) {
      float cadence = std::clamp(0.85f + speed * 1.15f, 0.85f, 2.2f);
      gaitCycle_ = std::fmod(gaitCycle_ + cadence * dt, 1.f);
    }

    auto gCenter = query(f.body.position.x, f.body.position.z);
    f.body.surfaceUp = safeUnit(gCenter.normal);

    const float t = f.behaviourClock + phaseOffset_;
    float strideBob = movingBlend * 0.016f * std::cos(gaitCycle_ * 4.f * cliff_flight::pi);
    float forageDrop = forageBlend_ * 0.045f;
    float flapLift = startleBlend_ * 0.032f * std::max(0.f, std::sin(t * 9.2f));
    f.body.position.y = gCenter.groundY + strideBob - forageDrop + flapLift;

    BodyFrame flatFrame{};
    flatFrame.up = {0, 1, 0};
    flatFrame.forward = newF;
    flatFrame.orthonormalize();
    f.body.frame = flatFrame;

    f.behaviour = uint16_t(startleBlend_ > 0.30f  ? RiparianBehaviour::WaderStartleFlap
                           : forageBlend_ > 0.35f ? RiparianBehaviour::WaderDipForage
                           : movingBlend > 0.15f  ? RiparianBehaviour::WaderWade
                                                  : RiparianBehaviour::Idle);

    const auto bind = riparian_detail::bindPositions(def);
    Rotations local{};
    using riparian_detail::quatEuler;

    float gaitWave = std::sin(gaitCycle_ * 2.f * cliff_flight::pi);
    float bodyPitch = -0.32f * forageBlend_ + 0.14f * startleBlend_ +
                      movingBlend * 0.035f * std::sin(gaitCycle_ * 4.f * cliff_flight::pi);
    float bodyRoll = movingBlend * 0.045f * gaitWave;
    float bodyYaw = movingBlend * 0.04f * gaitWave;

    // S-neck dip-forage cycle + avian head stabilization:
    // During normal wading, upper neck & head counter-pitch and counter-roll
    // against torso pitch/bob so the bird's gaze stays rock-steady and level!
    float dipPulse = forageBlend_ * (0.78f + 0.22f * std::sin(t * 2.9f));
    float neckLoPitch = -0.58f * dipPulse + 0.18f * startleBlend_ - bodyPitch * 0.45f;
    float neckMidPitch = -0.52f * dipPulse + 0.06f * startleBlend_ - bodyPitch * 0.35f;
    float neckHiPitch = 0.28f * dipPulse - bodyPitch * 0.25f;
    // Head counter-rotates cleanly for level horizon stabilization (unless plunging beak down).
    float headPitch = -0.20f * dipPulse - (bodyPitch + neckLoPitch + neckMidPitch + neckHiPitch) *
                                              (1.f - 0.85f * dipPulse);
    float headYaw = (lookYaw_ * (0.5f + 0.5f * startleBlend_) +
                     0.14f * std::sin(t * 1.1f)) * (1.f - 0.65f * dipPulse);

    local[0] = quatEuler(bodyPitch, bodyYaw, bodyRoll); // root
    local[1] = quatEuler(-0.04f * forageBlend_, -bodyYaw * 0.4f, 0.f); // pelvis
    local[2] = quatEuler(0.05f * startleBlend_ + 0.015f * std::sin(t * 2.4f), 0.f, 0.f); // chest
    local[3] = quatEuler(neckLoPitch, headYaw * 0.30f, -bodyRoll * 0.35f);
    local[4] = quatEuler(neckMidPitch, headYaw * 0.35f, -bodyRoll * 0.35f);
    local[5] = quatEuler(neckHiPitch, headYaw * 0.20f, -bodyRoll * 0.20f);
    local[6] = quatEuler(headPitch, headYaw * 0.15f, -bodyRoll * 0.10f);
    local[7] = quatEuler(0.18f * forageBlend_ - 0.15f * startleBlend_ +
                             0.06f * std::sin(t * 3.1f),
                         0.f, 0.f); // tail

    forwardKinematics(def, f, local);

    // Slope compliance so long wading legs stay comfortably within FABRIK reach.
    // Run BEFORE wing articulation so wing-spread transforms are never overwritten!
    {
      float drop = 0.f;
      for (int i = 0; i < 2; ++i) {
        if (f.feet[size_t(i)].state != FootPhase::Planted)
          continue;
        const auto &limb = def.limbs[size_t(i)];
        V3 hipP = f.joint[size_t(limb.joints[0])];
        V3 tgt = f.feet[size_t(i)].contact;
        tgt.y = query(tgt.x, tgt.z).groundY;
        float d = length(tgt - hipP);
        if (d > limb.reach * 0.985f)
          drop = std::max(drop, d - limb.reach * 0.985f + 0.006f);
      }
      if (drop > 0.f) {
        f.body.position.y -= std::min(drop, 0.10f);
        forwardKinematics(def, f, local);
      }
    }

    // Wing-spread startle flap (joints 8..11 Left, 12..15 Right)
    if (startleBlend_ > 0.01f) {
      const BodyFrame chestFrame = f.rotation[2].toFrame();
      float flapBeat = std::sin(t * 9.2f);
      float flapLag1 = std::sin(t * 9.2f - 0.55f);
      float flapLag2 = std::sin(t * 9.2f - 1.10f);
      for (int side = 0; side < 2; ++side) {
        float s = side ? 1.f : -1.f;
        int wBase = side ? 12 : 8;
        int wJoints[4]{wBase, wBase + 1, wBase + 2, wBase + 3};
        V3 b0 = safeUnit(bind[size_t(wBase + 1)] - bind[size_t(wBase)]);
        V3 b1 = safeUnit(bind[size_t(wBase + 2)] - bind[size_t(wBase + 1)]);
        V3 b2 = safeUnit(bind[size_t(wBase + 3)] - bind[size_t(wBase + 2)]);
        V3 s0 = safeUnit({s * 0.74f, 0.44f + 0.30f * flapBeat, -0.05f});
        V3 s1 = safeUnit({s * 0.80f, 0.30f + 0.38f * flapLag1, 0.10f});
        V3 s2 = safeUnit({s * 0.78f, 0.18f + 0.42f * flapLag2, 0.24f});
        float u = startleBlend_;
        std::array<V3, 3> dirsW{
            chestFrame.toWorldDir(safeUnit(b0 * (1.f - u) + s0 * u)),
            chestFrame.toWorldDir(safeUnit(b1 * (1.f - u) + s1 * u)),
            chestFrame.toWorldDir(safeUnit(b2 * (1.f - u) + s2 * u))};
        riparian_detail::solveFreeChain(bind, f, wJoints, 4, dirsW, chestFrame,
                                        s * 0.22f * u * flapBeat);
      }
    }

    // 2-leg bipedal wading stride with backward-bending avian knee/ankle pole (+Z)!
    const float duty = 0.62f;
    const float stepLift = 0.145f; // Graceful high lift above shallow estuary water
    const float strideHorizon = 0.18f;
    for (int i = 0; i < 2; ++i) {
      auto &ft = f.feet[size_t(i)];
      const auto &limb = def.limbs[size_t(i)];
      V3 restFoot = bind[size_t(limb.joints[3])];
      V3 lead = f.body.velocity * (strideHorizon * movingBlend);
      V3 nomW = f.body.position + flatFrame.toWorldDir({restFoot.x, 0.f, restFoot.z}) + lead;
      auto gNom = query(nomW.x, nomW.z);
      V3 idealFoot{nomW.x, gNom.groundY, nomW.z};

      float ph = std::fmod(gaitCycle_ + (i == 0 ? 0.f : 0.5f), 1.f);
      if (ph < 0.f)
        ph += 1.f;
      ft.phase = ph;

      bool shouldSwing = (movingBlend > 0.14f) && (ph >= duty);
      float plantedDist = length(ft.contact - f.joint[size_t(limb.joints[0])]);
      if (!shouldSwing && movingBlend > 0.14f && plantedDist > limb.reach * 0.94f)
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
        V3 interp = swingStart_[size_t(i)] * (1.f - sSmooth) +
                    swingGoal_[size_t(i)] * sSmooth;
        auto gMid = query(interp.x, interp.z);
        footPos = {interp.x, std::max(interp.y, gMid.groundY) + arc, interp.z};
        ft.target = swingGoal_[size_t(i)];
        ft.targetNormal = swingGoalNormal_[size_t(i)];
        ft.swingT = swingU;
        ft.load = 0.f;
      } else {
        if (ft.state != FootPhase::Planted) {
          auto gLand = query(swingGoal_[size_t(i)].x, swingGoal_[size_t(i)].z);
          ft.contact = {swingGoal_[size_t(i)].x, gLand.groundY, swingGoal_[size_t(i)].z};
          ft.contactNormal = safeUnit(gLand.normal);
          ft.state = FootPhase::Planted;
          ft.swingT = 0.f;
          ++ft.contactSeq;
        } else {
          auto gPin = query(ft.contact.x, ft.contact.z);
          ft.contact.y = gPin.groundY;
          ft.contactNormal = safeUnit(gPin.normal);
        }
        ft.target = ft.contact;
        ft.targetNormal = ft.contactNormal;
        ft.load = 0.5f;
        footPos = ft.contact;
      }

      float s = (limb.side == 0) ? -1.f : 1.f;
      // Bird intertarsal ankle bends cleanly backward (+Z pole)!
      V3 poleLocal{s * 0.08f, 0.12f, 0.98f};
      riparian_detail::solveLimbChain(def, bind, f, i, footPos, ft.contactNormal,
                                      poleLocal, f.body.frame, 2.30f);
    }
  }

  void step(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &world) override {
    auto query = [&](float x, float z) -> riparian_detail::ShoreSample {
      float h = world.heightSource ? world.heightSource(x, z) : 0.f;
      constexpr float eps = 0.08f;
      float hx = world.heightSource
                     ? world.heightSource(x + eps, z) - world.heightSource(x - eps, z)
                     : 0.f;
      float hz = world.heightSource
                     ? world.heightSource(x, z + eps) - world.heightSource(x, z - eps)
                     : 0.f;
      return {h, -10.f, safeUnit({-hx, 2.f * eps, -hz}), false};
    };
    stepQuery(def, f, intent, query);
  }
};

// ---------------------------------------------------------------------------
// Drive 3: Amphibious Creek Otter (120 Hz deterministic)
// Seamless amphibious transition: undulating 3-segment spine/tail swim in
// shallow water <-> quadrupedal bounding/waddling FABRIK gait on mudbanks
// and rock shelves (plus relaxed snag-basking when perched on driftwood).
// ---------------------------------------------------------------------------
class AmphibiousOtterDrive : public Drive {
  float phaseOffset_ = 0.f;
  float gaitCycle_ = 0.f;
  float swimBlend_ = 0.f;
  float baskBlend_ = 0.f;
  float targetBask_ = 0.f;
  float alertBlend_ = 0.f;
  float lookYaw_ = 0.f;
  float lookPitch_ = 0.f;
  std::array<V3, 4> swingStart_{};
  std::array<V3, 4> swingGoal_{};
  std::array<V3, 4> swingGoalNormal_{{V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}, V3{0, 1, 0}}};
  bool ready_ = false;

  // Otter bounding / waddling gallop phase offsets: fore pair slightly offset from hind pair
  static float boundOffset(int limb) {
    constexpr std::array<float, 4> p{0.00f, 0.16f, 0.50f, 0.66f};
    return p[size_t(limb)];
  }

public:
  explicit AmphibiousOtterDrive(float phaseOffset = 0.f) : phaseOffset_(phaseOffset) {}

  void setTargets(float bask, float alert, float lookYaw, float lookPitch) {
    targetBask_ = std::clamp(bask, 0.f, 1.f);
    alertBlend_ = std::clamp(alert, 0.f, 1.f);
    lookYaw_ = std::clamp(lookYaw, -0.95f, 0.95f);
    lookPitch_ = std::clamp(lookPitch, -0.45f, 0.45f);
  }
  float swimAmount() const { return swimBlend_; }

  void initialize(const SkeletonDef &def, CreatureFrame &f,
                  const riparian_detail::ShoreQuery &query,
                  V3 startPos = {0, 0, 0}, V3 facing = {0, 0, -1}) {
    f = CreatureFrame{};
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    f.behaviour = uint16_t(RiparianBehaviour::Idle);
    auto g = query(startPos.x, startPos.z);
    swimBlend_ = riparian_detail::smoothstep(0.06f, 0.28f, g.waterDepth());
    // Recall otter mesh has swim pivot: feet sit at y = -0.1835 (= -def.standHeight).
    float landOriginY = g.groundY + def.standHeight;
    float swimOriginY = g.waterY - 0.025f;
    f.body.position = {startPos.x, landOriginY * (1.f - swimBlend_) + swimOriginY * swimBlend_,
                       startPos.z};
    f.body.facing = safeUnit({facing.x, 0.f, facing.z}, {0, 0, -1});
    f.body.gravityUp = {0, 1, 0};
    f.body.surfaceUp = safeUnit(g.normal);
    f.body.frame.up = safeUnit(f.body.surfaceUp * (1.f - swimBlend_) + V3{0, 1, 0} * swimBlend_);
    f.body.frame.forward =
        safeUnit(f.body.facing - f.body.frame.up * dot(f.body.facing, f.body.frame.up),
                 {0, 0, -1});
    f.body.frame.orthonormalize();

    Rotations local{};
    forwardKinematics(def, f, local);
    const auto bind = riparian_detail::bindPositions(def);
    for (int i = 0; i < 4; ++i) {
      V3 footRest = bind[size_t(def.limbs[size_t(i)].joints[3])];
      V3 worldEst = f.body.position + f.body.frame.toWorldDir(footRest);
      auto fg = query(worldEst.x, worldEst.z);
      V3 grounded{worldEst.x, fg.groundY, worldEst.z};
      auto &ft = f.feet[size_t(i)];
      ft.contact = ft.target = grounded;
      ft.contactNormal = ft.targetNormal = safeUnit(fg.normal);
      ft.state = swimBlend_ > 0.5f ? FootPhase::Lifting : FootPhase::Planted;
      ft.phase = boundOffset(i);
      ft.load = swimBlend_ > 0.5f ? 0.f : 0.25f;
      ft.surface = swimBlend_ > 0.5f ? cliff_flight::SurfaceKind::Water
                                     : cliff_flight::SurfaceKind::Ground;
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
                 const riparian_detail::ShoreQuery &query) {
    if (!ready_)
      initialize(def, f, query);
    const float dt = cliff_flight::dt;
    ++f.tick;
    f.behaviourClock += dt;

    auto gCenter = query(f.body.position.x, f.body.position.z);
    float targetSwim = riparian_detail::smoothstep(0.06f, 0.28f, gCenter.waterDepth());
    swimBlend_ += (targetSwim - swimBlend_) * (1.f - std::exp(-4.8f * dt));
    baskBlend_ += (targetBask_ * (1.f - swimBlend_) - baskBlend_) *
                  (1.f - std::exp(-3.5f * dt));

    V3 desiredV{intent.desiredVelocity.x, 0.f, intent.desiredVelocity.z};
    float maxSpd = swimBlend_ > 0.5f ? 1.85f : 1.35f;
    float dMag = length(desiredV);
    if (dMag > maxSpd)
      desiredV = desiredV * (maxSpd / dMag);
    if (baskBlend_ > 0.45f)
      desiredV = desiredV * (1.f - baskBlend_);
    float vAlpha = 1.f - std::exp(-6.2f * dt);
    f.body.velocity.x += (desiredV.x - f.body.velocity.x) * vAlpha;
    f.body.velocity.z += (desiredV.z - f.body.velocity.z) * vAlpha;
    f.body.velocity.y = 0.f;

    f.body.position.x += f.body.velocity.x * dt;
    f.body.position.z += f.body.velocity.z * dt;
    gCenter = query(f.body.position.x, f.body.position.z);

    float speed = std::hypot(f.body.velocity.x, f.body.velocity.z);
    float movingBlend = riparian_detail::smoothstep(0.04f, 0.18f, speed);

    V3 wantF = speed > 0.08f
                   ? V3{f.body.velocity.x / speed, 0.f, f.body.velocity.z / speed}
                   : safeUnit({intent.desiredFacing.x, 0.f, intent.desiredFacing.z},
                              f.body.facing);
    V3 curF = safeUnit({f.body.facing.x, 0.f, f.body.facing.z}, {0, 0, -1});
    float turnAngle = std::atan2(curF.z * wantF.x - curF.x * wantF.z,
                                 std::clamp(curF.x * wantF.x + curF.z * wantF.z, -1.f, 1.f));
    float stepTurn = std::clamp(turnAngle, -3.4f * dt, 3.4f * dt);
    float ct = std::cos(stepTurn), st = std::sin(stepTurn);
    V3 newF = safeUnit({curF.x * ct + curF.z * st, 0.f, -curF.x * st + curF.z * ct}, curF);
    f.body.facing = newF;

    if (speed > 0.03f || swimBlend_ > 0.35f) {
      float cadence = swimBlend_ > 0.5f ? (1.95f + speed * 1.15f)
                                        : (1.55f + speed * 1.85f);
      gaitCycle_ = std::fmod(gaitCycle_ + std::clamp(cadence, 1.2f, 4.2f) * dt, 1.f);
    }

    f.body.surfaceUp = safeUnit(f.body.surfaceUp * 0.85f + safeUnit(gCenter.normal) * 0.15f);
    const float t = f.behaviourClock + phaseOffset_;
    float boundBounce = (1.f - swimBlend_) * movingBlend *
                        (0.012f * std::sin(gaitCycle_ * 2.f * cliff_flight::pi) - 0.012f);
    float swimBob = swimBlend_ * 0.014f * std::sin(t * 3.4f);
    float landOriginY = gCenter.groundY + def.standHeight - 0.008f + boundBounce;
    float swimOriginY = std::max(gCenter.groundY + def.standHeight * 0.85f,
                                 gCenter.waterY - 0.025f) + swimBob;
    f.body.position.y = landOriginY * (1.f - swimBlend_) + swimOriginY * swimBlend_;

    BodyFrame flatFrame{};
    flatFrame.up = {0, 1, 0};
    flatFrame.forward = newF;
    flatFrame.orthonormalize();

    V3 bodyUp = safeUnit(f.body.surfaceUp * (0.68f * (1.f - swimBlend_)) +
                         V3{0, 1, 0} * (0.32f + 0.68f * swimBlend_));
    f.body.frame.up = bodyUp;
    f.body.frame.forward = safeUnit(newF - bodyUp * dot(newF, bodyUp), newF);
    f.body.frame.orthonormalize();

    f.behaviour = uint16_t(swimBlend_ > 0.45f     ? RiparianBehaviour::OtterSwimUndulate
                           : baskBlend_ > 0.45f   ? RiparianBehaviour::OtterBask
                           : movingBlend > 0.15f  ? RiparianBehaviour::OtterLandBound
                                                  : RiparianBehaviour::Idle);

    const auto bind = riparian_detail::bindPositions(def);
    Rotations local{};
    using riparian_detail::quatEuler;

    // Traveling dorso-ventral & sinuous lateral wave along spine & 3-segment tail!
    float swimPhase = gaitCycle_ * 2.f * cliff_flight::pi;
    float boundFlex = (1.f - swimBlend_) * movingBlend * std::sin(swimPhase);
    float swimW = swimBlend_ * (0.45f + 0.55f * movingBlend);
    float sPitch0 = swimW * 0.14f * std::sin(swimPhase) + boundFlex * 0.18f;
    float sPitch1 = swimW * 0.22f * std::sin(swimPhase - 0.85f) - boundFlex * 0.14f;
    float sPitch2 = swimW * 0.30f * std::sin(swimPhase - 1.70f);
    float sPitch3 = swimW * 0.36f * std::sin(swimPhase - 2.55f);
    float sYaw0 = swimW * 0.16f * std::cos(swimPhase) +
                  (1.f - swimBlend_) * 0.06f * std::sin(t * 1.2f);
    float sYaw1 = swimW * 0.24f * std::cos(swimPhase - 0.9f) +
                  baskBlend_ * 0.16f * std::sin(t * 0.9f);
    float sYaw2 = swimW * 0.32f * std::cos(swimPhase - 1.8f) +
                  baskBlend_ * 0.22f * std::sin(t * 0.9f - 0.5f);
    float sYaw3 = swimW * 0.38f * std::cos(swimPhase - 2.7f) +
                  baskBlend_ * 0.26f * std::sin(t * 0.9f - 1.0f);

    float headYaw = lookYaw_ * (0.35f + 0.65f * alertBlend_) +
                    0.22f * std::sin(t * 0.95f) * (1.f - 0.5f * swimBlend_);
    float headPitch = (0.14f * swimBlend_) + (0.10f * alertBlend_) +
                      lookPitch_ * 0.45f + 0.03f * std::sin(t * 2.3f);

    local[0] = quatEuler(0.06f * swimBlend_, sYaw0 * 0.4f,
                         swimW * 0.08f * std::cos(swimPhase));
    local[1] = quatEuler(-sPitch0 * 0.6f, -sYaw0 * 0.8f, 0.f);     // pelvis
    local[2] = quatEuler(sPitch0, sYaw0 * 0.7f, 0.f);              // spine
    local[3] = quatEuler(-sPitch0 * 0.5f + 0.04f * alertBlend_,
                         headYaw * 0.18f, 0.f);                    // chest
    local[4] = quatEuler(headPitch * 0.55f, headYaw * 0.45f, 0.f); // neck
    local[5] = quatEuler(headPitch * 0.45f, headYaw * 0.37f, -headYaw * 0.08f); // head
    local[6] = quatEuler(sPitch1 - 0.10f * baskBlend_, sYaw1, 0.f); // tail.1
    local[7] = quatEuler(sPitch2 - 0.08f * baskBlend_, sYaw2, 0.f); // tail.2
    local[8] = quatEuler(sPitch3 - 0.04f * baskBlend_, sYaw3, 0.f); // tail.tip

    forwardKinematics(def, f, local);

    // Slope compliance on land so all 4 short webbed paws ground with zero gap.
    if (swimBlend_ < 0.75f) {
      float drop = 0.f;
      for (int i = 0; i < 4; ++i) {
        if (f.feet[size_t(i)].state != FootPhase::Planted)
          continue;
        const auto &limb = def.limbs[size_t(i)];
        V3 hPos = f.joint[size_t(limb.joints[0])];
        V3 tgt = f.feet[size_t(i)].contact;
        tgt.y = query(tgt.x, tgt.z).groundY;
        float d = length(tgt - hPos);
        if (d > limb.reach * 0.97f)
          drop = std::max(drop, d - limb.reach * 0.97f + 0.004f);
      }
      if (drop > 0.f) {
        f.body.position.y -= std::min(drop, 0.068f) * (1.f - swimBlend_);
        forwardKinematics(def, f, local);
      }
    }

    // 4 Webbed Legs: blend smoothly between land FABRIK bounding/waddling &
    // sleek swimming paddle/tuck!
    const float duty = 0.58f;
    const float stepLift = 0.048f;
    const float strideHorizon = 0.085f;
    for (int i = 0; i < 4; ++i) {
      auto &ft = f.feet[size_t(i)];
      const auto &limb = def.limbs[size_t(i)];
      V3 restFoot = bind[size_t(limb.joints[3])];
      V3 lead = f.body.velocity * (strideHorizon * movingBlend);
      V3 nomW = f.body.position + flatFrame.toWorldDir({restFoot.x, 0.f, restFoot.z}) + lead;
      auto gNom = query(nomW.x, nomW.z);
      V3 idealFoot{nomW.x, gNom.groundY, nomW.z};

      // Swimming target: forepaws tuck sleekly along ribs; hind webbed feet paddle aft!
      float s = (limb.side == 0) ? -1.f : 1.f;
      float kick = std::sin(swimPhase - (i >= 2 ? 1.2f : 0.4f));
      V3 swimTargetLocal = (i < 2)
                               ? V3{s * 0.105f, -0.095f + 0.015f * kick,
                                    -0.235f + 0.025f * kick}
                               : V3{s * 0.125f, -0.085f + 0.032f * kick,
                                    0.195f + 0.045f * kick};
      V3 swimFootW = f.body.position + f.body.frame.toWorldDir(swimTargetLocal);

      float ph = std::fmod(gaitCycle_ + boundOffset(i), 1.f);
      if (ph < 0.f)
        ph += 1.f;
      ft.phase = ph;

      V3 landFoot = ft.contact;
      if (swimBlend_ > 0.65f) {
        ft.contact = swimFootW;
        ft.target = swimFootW;
        swingStart_[size_t(i)] = idealFoot;
        swingGoal_[size_t(i)] = idealFoot;
        swingGoalNormal_[size_t(i)] = safeUnit(gNom.normal);
        ft.state = FootPhase::Lifting;
        ft.load = 0.f;
        ft.surface = cliff_flight::SurfaceKind::Water;
        landFoot = idealFoot;
      } else {
        bool shouldSwing = (movingBlend > 0.14f) && (ph >= duty);
        float plantedDist = length(ft.contact - f.joint[size_t(limb.joints[0])]);
        if (!shouldSwing && ft.state == FootPhase::Planted && movingBlend > 0.14f &&
            plantedDist > limb.reach * 0.97f)
          shouldSwing = true;
        float drift = length({ft.contact.x - idealFoot.x, 0.f, ft.contact.z - idealFoot.z});
        if (!shouldSwing && movingBlend <= 0.14f && drift > limb.reach * 0.18f) {
          ft.contact = idealFoot;
          ft.contactNormal = safeUnit(gNom.normal);
          ++ft.contactSeq;
        }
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
          auto gMid = query(interp.x, interp.z);
          landFoot = {interp.x, std::max(interp.y, gMid.groundY) + arc, interp.z};
          ft.target = swingGoal_[size_t(i)];
          ft.targetNormal = swingGoalNormal_[size_t(i)];
          ft.swingT = swingU;
          ft.load = 0.f;
          ft.surface = cliff_flight::SurfaceKind::Ground;
        } else {
          if (ft.state != FootPhase::Planted) {
            auto gLand = query(swingGoal_[size_t(i)].x, swingGoal_[size_t(i)].z);
            ft.contact = {swingGoal_[size_t(i)].x, gLand.groundY, swingGoal_[size_t(i)].z};
            ft.contactNormal = safeUnit(gLand.normal);
            ft.state = FootPhase::Planted;
            ft.swingT = 0.f;
            ++ft.contactSeq;
          } else {
            auto gPin = query(ft.contact.x, ft.contact.z);
            ft.contact.y = gPin.groundY;
            ft.contactNormal = safeUnit(gPin.normal);
          }
          ft.target = ft.contact;
          ft.targetNormal = ft.contactNormal;
          ft.load = 0.25f * (1.f - swimBlend_);
          ft.surface = cliff_flight::SurfaceKind::Ground;
          landFoot = ft.contact;
        }
      }

      V3 goalPos = landFoot * (1.f - swimBlend_) + swimFootW * swimBlend_;
      V3 poleLocal = (i < 2) ? V3{s * 0.25f, 0.15f, 0.94f}
                             : V3{s * 0.25f, 0.15f, 0.94f};
      riparian_detail::solveLimbChain(def, bind, f, i, goalPos, ft.contactNormal,
                                      poleLocal, f.body.frame, 2.35f);
    }
  }

  void step(const SkeletonDef &def, CreatureFrame &f, const Intent &intent,
            const CreatureWorld &world) override {
    auto query = [&](float x, float z) -> riparian_detail::ShoreSample {
      float h = world.heightSource ? world.heightSource(x, z) : 0.f;
      constexpr float eps = 0.08f;
      float hx = world.heightSource
                     ? world.heightSource(x + eps, z) - world.heightSource(x - eps, z)
                     : 0.f;
      float hz = world.heightSource
                     ? world.heightSource(x, z + eps) - world.heightSource(x, z - eps)
                     : 0.f;
      return {h, -10.f, safeUnit({-hx, 2.f * eps, -hz}), false};
    };
    stepQuery(def, f, intent, query);
  }
};

} // namespace creature

// ===========================================================================
// In-memory Smooth Anatomical Skin Weight Binding, Bone Palette Evaluation,
// and Live Per-Instance Controller for Riparian & Rocky Coast Fauna.
// ===========================================================================
namespace planet::riparian_fauna {

namespace detail {

struct WeightAccum {
  uint16_t j[4]{0, 0, 0, 0};
  float w[4]{0, 0, 0, 0};

  void add(int joint, float weight) {
    if (joint < 0 || weight <= 1e-6f || !std::isfinite(weight))
      return;
    for (int k = 0; k < 4; ++k) {
      if (w[k] > 0.f && j[k] == uint16_t(joint)) {
        w[k] += weight;
        return;
      }
    }
    int slot = 0;
    for (int k = 1; k < 4; ++k)
      if (w[k] < w[slot])
        slot = k;
    if (weight > w[slot]) {
      j[slot] = uint16_t(joint);
      w[slot] = weight;
    }
  }

  pbr_asset::SkinVertex finalize(uint16_t fallback = 0) const {
    pbr_asset::SkinVertex sv{};
    float sum = w[0] + w[1] + w[2] + w[3];
    if (sum <= 1e-6f) {
      sv.joints[0] = fallback;
      sv.weights[0] = 1.f;
      return sv;
    }
    float inv = 1.f / sum;
    for (int k = 0; k < 4; ++k) {
      sv.joints[k] = j[k];
      sv.weights[k] = w[k] * inv;
    }
    return sv;
  }
};

inline float segmentDistSq(V3 p, V3 a, V3 b, float &outT) {
  V3 ab = b - a;
  float len2 = dot(ab, ab);
  float t = len2 > 1e-8f ? std::clamp(dot(p - a, ab) / len2, 0.f, 1.f) : 0.f;
  outT = t;
  V3 q = a + ab * t;
  V3 d = p - q;
  return dot(d, d);
}

inline void addCapsuleChain(WeightAccum &acc,
                            const std::array<V3, creature::maxJoints> &bind,
                            const int *joints, int count, V3 p, float sigma,
                            float scale) {
  if (scale <= 1e-5f || count < 2)
    return;
  float inv2s2 = 1.f / (2.f * sigma * sigma);
  for (int k = 0; k < count - 1; ++k) {
    float t = 0.f;
    float d2 = segmentDistSq(p, bind[size_t(joints[k])],
                             bind[size_t(joints[k + 1])], t);
    float w = scale * std::exp(-d2 * inv2s2);
    acc.add(joints[k], w * (1.f - t));
    acc.add(joints[k + 1], w * t);
  }
}

inline void bindFourLimb(WeightAccum &acc,
                         const std::array<V3, creature::maxJoints> &bind,
                         const creature::LimbDef &limb, V3 p, float sigma,
                         float mask) {
  if (mask <= 1e-5f)
    return;
  int chain[4]{limb.joints[0], limb.joints[1], limb.joints[2], limb.joints[3]};
  addCapsuleChain(acc, bind, chain, 4, p, sigma, mask);
}

} // namespace detail

// Smooth in-memory anatomical skin binding across all LOD0/LOD1/LOD2 vertices.
// Never mutates cooked .pbrbin files on disk!
inline void bindPackageSkin(pbr_asset::Package &pkg,
                            creature::RiparianRigKind kind) {
  const auto &def = creature::riparianSkeletonDef(kind);
  const auto bind = creature::riparian_detail::bindPositions(def);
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

  // Keep wing-spread wader bird & raised-pincer crab generously bounded against culling.
  if (kind == creature::RiparianRigKind::EstuarineWaderBird)
    pkg.radius = std::max(pkg.radius, 1.35f);
  else if (kind == creature::RiparianRigKind::ArmoredMudSkittererCrab)
    pkg.radius = std::max(pkg.radius, 0.72f);

  pkg.skinVertices.resize(pkg.vertices.size());
  using creature::riparian_detail::smoothstep;
  using detail::WeightAccum;

  for (size_t vi = 0; vi < pkg.vertices.size(); ++vi) {
    const V3 p = pkg.vertices[vi].pos;
    WeightAccum acc{};

    switch (kind) {
    case creature::RiparianRigKind::ArmoredMudSkittererCrab: {
      // 1) Front articulated pincers (chelipeds): forward of z = -0.075 and above ground.
      float clawMask = (1.f - smoothstep(-0.115f, -0.055f, p.z)) *
                       smoothstep(0.11f, 0.165f, p.y);
      // 2) Walking legs: below carapace belly OR outside oval carapace rim (z >= -0.07).
      float oval = (p.x * p.x) / (0.165f * 0.165f) +
                   ((p.z - 0.065f) * (p.z - 0.065f)) / (0.155f * 0.155f);
      float outsideCarapace = smoothstep(0.78f, 1.18f, oval);
      float belowCarapace = 1.f - smoothstep(0.14f, 0.215f, p.y);
      float legMask = std::max(outsideCarapace, belowCarapace) *
                      smoothstep(-0.085f, -0.045f, p.z) * (1.f - clawMask);
      float bodyMask = std::max(0.f, 1.f - clawMask - legMask);

      if (clawMask > 1e-4f) {
        int baseJ = p.x < 0.f ? 27 : 30;
        int cChain[3]{baseJ, baseJ + 1, baseJ + 2};
        detail::addCapsuleChain(acc, bind, cChain, 3, p, 0.065f, clawMask);
      }
      if (legMask > 1e-4f) {
        // Assign to nearest of the 3 walking leg pairs on this side by Z band.
        int pairIdx = p.z < 0.040f ? 0 : (p.z < 0.175f ? 1 : 2);
        int limbIdx = pairIdx * 2 + (p.x >= 0.f ? 1 : 0);
        detail::bindFourLimb(acc, bind, def.limbs[size_t(limbIdx)], p, 0.062f,
                             legMask);
      }
      if (bodyMask > 1e-4f) {
        constexpr int bodyChain[3]{2, 0, 1};
        detail::addCapsuleChain(acc, bind, bodyChain, 3, p, 0.14f, bodyMask);
      }
      break;
    }

    case creature::RiparianRigKind::EstuarineWaderBird: {
      // 1) Long slender wading legs + toe fans (y < 0.51, z < 0.18).
      float legMask = (1.f - smoothstep(0.43f, 0.525f, p.y)) *
                      (1.f - smoothstep(0.14f, 0.22f, p.z));
      // 2) Skull + long spear beak (y > 1.01 OR z < -0.27): rigid head binding
      //    so the needle beak stays razor-straight during dip-forage!
      float headBeakMask = std::max(
          smoothstep(1.02f, 1.09f, p.y),
          (1.f - smoothstep(-0.31f, -0.24f, p.z)) * smoothstep(0.86f, 0.96f, p.y));
      // 3) S-curved neck (y in [0.71, 1.07], z < -0.02, excluding head/beak).
      float neckMask = smoothstep(0.70f, 0.78f, p.y) *
                       (1.f - smoothstep(-0.04f, 0.06f, p.z)) *
                       (1.f - headBeakMask);
      // 4) Tail coverts (z > 0.25, |x| < 0.095, y < 0.59).
      float tailMask = smoothstep(0.24f, 0.32f, p.z) *
                       (1.f - smoothstep(0.53f, 0.61f, p.y)) *
                       (1.f - smoothstep(0.075f, 0.105f, std::abs(p.x))) *
                       (1.f - legMask);
      // 5) Folded lateral wings on flanks (|x| > 0.075, y in [0.46, 0.78], z in [-0.14, 0.44]).
      float wingMask = smoothstep(0.068f, 0.108f, std::abs(p.x)) *
                       smoothstep(0.44f, 0.51f, p.y) *
                       (1.f - smoothstep(0.72f, 0.80f, p.y)) *
                       smoothstep(-0.18f, -0.08f, p.z) *
                       (1.f - smoothstep(0.42f, 0.48f, p.z)) *
                       (1.f - legMask) * (1.f - neckMask) * (1.f - headBeakMask) *
                       (1.f - tailMask);
      float bodyMask = std::max(0.f, 1.f - legMask - headBeakMask - neckMask -
                                         tailMask - wingMask);

      if (legMask > 1e-4f) {
        int limbIdx = p.x >= 0.f ? 1 : 0;
        detail::bindFourLimb(acc, bind, def.limbs[size_t(limbIdx)], p, 0.075f,
                             legMask);
      }
      if (headBeakMask > 1e-4f) {
        float rigid = smoothstep(1.04f, 1.10f, p.y) +
                      (1.f - smoothstep(-0.33f, -0.26f, p.z));
        rigid = std::clamp(rigid, 0.f, 1.f);
        acc.add(6, headBeakMask * (0.55f + 0.45f * rigid));
        acc.add(5, headBeakMask * 0.45f * (1.f - rigid));
      }
      if (neckMask > 1e-4f) {
        constexpr int neckChain[5]{2, 3, 4, 5, 6};
        detail::addCapsuleChain(acc, bind, neckChain, 5, p, 0.085f, neckMask);
      }
      if (tailMask > 1e-4f) {
        constexpr int tailChain[2]{1, 7};
        detail::addCapsuleChain(acc, bind, tailChain, 2, p, 0.10f, tailMask);
      }
      if (wingMask > 1e-4f) {
        int wBase = p.x < 0.f ? 8 : 12;
        int wChain[4]{wBase, wBase + 1, wBase + 2, wBase + 3};
        detail::addCapsuleChain(acc, bind, wChain, 4, p, 0.095f, wingMask);
      }
      if (bodyMask > 1e-4f) {
        constexpr int torsoChain[3]{1, 0, 2};
        detail::addCapsuleChain(acc, bind, torsoChain, 3, p, 0.14f, bodyMask);
      }
      break;
    }

    case creature::RiparianRigKind::AmphibiousCreekOtter: {
      // Swim-pivot local coordinates: feet at y = -0.1835, snout z = -0.675, tail z = +0.675.
      float legHeight = 1.f - smoothstep(-0.095f, -0.025f, p.y);
      float frontLegZ = smoothstep(-0.46f, -0.39f, p.z) *
                        (1.f - smoothstep(-0.24f, -0.16f, p.z));
      float rearLegZ = smoothstep(-0.05f, 0.02f, p.z) *
                       (1.f - smoothstep(0.18f, 0.25f, p.z));
      float legMask = legHeight * std::max(frontLegZ, rearLegZ) *
                      smoothstep(0.035f, 0.075f, std::abs(p.x));

      float tailMask = smoothstep(0.18f, 0.27f, p.z) * (1.f - legMask);
      float headMask = (1.f - smoothstep(-0.56f, -0.45f, p.z)) * (1.f - legMask);
      float bodyMask = std::max(0.f, 1.f - legMask - tailMask - headMask);

      if (legMask > 1e-4f) {
        int limbIdx = (p.z < -0.10f ? 0 : 2) + (p.x >= 0.f ? 1 : 0);
        detail::bindFourLimb(acc, bind, def.limbs[size_t(limbIdx)], p, 0.068f,
                             legMask);
      }
      if (tailMask > 1e-4f) {
        constexpr int tailChain[4]{1, 6, 7, 8};
        detail::addCapsuleChain(acc, bind, tailChain, 4, p, 0.105f, tailMask);
      }
      if (headMask > 1e-4f) {
        float snout = 1.f - smoothstep(-0.62f, -0.52f, p.z);
        acc.add(5, headMask * (0.45f + 0.55f * snout));
        acc.add(4, headMask * 0.55f * (1.f - snout));
      }
      if (bodyMask > 1e-4f) {
        constexpr int spineChain[6]{1, 0, 2, 3, 4, 5};
        detail::addCapsuleChain(acc, bind, spineChain, 6, p, 0.145f, bodyMask);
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
                                creature::RiparianRigKind kind,
                                std::vector<Matrix> &out,
                                V3 frameOffset = {0, 0, 0}) {
  const size_t n = def.joints.size();
  const Matrix id = pbr_asset::identityMatrix();
  out.assign(n, id);
  const auto bind = creature::riparian_detail::bindPositions(def);
  const float breath = 0.011f * std::sin(f.behaviourClock * 2.4f);

  for (size_t i = 0; i < n; ++i) {
    V3 p = f.joint[i] - frameOffset;
    auto rotF = f.rotation[i].toFrame();
    V3 rx = rotF.right;
    V3 ry = rotF.up;
    V3 rz = rotF.forward * -1.f;

    if (kind == creature::RiparianRigKind::EstuarineWaderBird &&
        def.joints[i].role == creature::Role::Spine) {
      rx = rx * (1.f + breath);
      ry = ry * (1.f + breath * 0.6f);
    } else if (kind == creature::RiparianRigKind::AmphibiousCreekOtter &&
               i == 3) {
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

// Foot touchdown event emitted by rigged shore wildlife so the track system
// can stamp wet mud / intertidal sand prints directly at live foot contacts.
struct WildlifeFootEvent {
  Axis worldPos{};
  V3 forward{};
  float scale = 1.f;
  creature::RiparianRigKind kind = creature::RiparianRigKind::ArmoredMudSkittererCrab;
};

// Per-instance Riparian & Coastal Fauna Controller used by planet::shore::Layer.
struct FaunaController {
  creature::RiparianRigKind kind = creature::RiparianRigKind::ArmoredMudSkittererCrab;
  creature::CreatureFrame frame{};
  creature::CoastalCrabDrive crab;
  creature::EstuarineWaderDrive wader;
  creature::AmphibiousOtterDrive otter;
  std::array<uint32_t, creature::maxLimbs> lastContactSeq{};
  bool initialized = false;
  double lastTime = -1.e9;
  float phaseOffset = 0.f;
  bool perchedOnProp = false;
  float patrolRadius = 0.f; // Optional gentle shoreline roam radius (m)

  explicit FaunaController(
      creature::RiparianRigKind k = creature::RiparianRigKind::ArmoredMudSkittererCrab,
      float phase = 0.f, bool perched = false, float patrol = 0.f)
      : kind(k), crab(phase), wader(phase), otter(phase), phaseOffset(phase),
        perchedOnProp(perched), patrolRadius(patrol) {}

  template <class GroundFn, class WaterFn>
  void update(double simTime, const Axis &anchorFoot, const V3 &up,
              const V3 &back, float scale, GroundFn &&groundAt,
              WaterFn &&waterAt, const Axis *observerD, const V3 *observerVel,
              std::vector<Matrix> &outPalette, Axis &outWorldFoot, V3 &outUp,
              V3 &outBack, std::vector<WildlifeFootEvent> *outFootEvents = nullptr) {
    const auto &def = creature::riparianSkeletonDef(kind);
    V3 radial = normalized(anchorFoot).render();
    V3 baseUp = perchedOnProp ? unit(up) : radial;
    V3 baseBack = unit(back - baseUp * dot(baseUp, back));
    V3 baseRight = unit(cross(baseUp, baseBack));
    const double invScale = 1.0 / std::max(0.15, double(scale));

    auto localToPlanet = [&](float lx, float lz) -> Axis {
      return anchorFoot + axis(baseRight * (lx * scale) + baseBack * (lz * scale));
    };

    auto queryObj = [&](float lx, float lz) -> creature::riparian_detail::ShoreSample {
      if (perchedOnProp) {
        // Perched cleanly on top of a mossy snag or sculpted rock surface:
        // keep local ground flat at y = 0 (or -standHeight for otter swim pivot).
        float gY = (kind == creature::RiparianRigKind::AmphibiousCreekOtter)
                       ? -def.standHeight
                       : 0.f;
        return {gY, -10.f, {0, 1, 0}, true};
      }
      Axis wPt = localToPlanet(lx, lz);
      Axis n = normalized(wPt);
      double gH = double(groundAt(n));
      double wH = double(waterAt(n));
      Axis surfPt = n * (double(radius) + gH);
      Axis waterPt = n * (double(radius) + wH);
      double dyG = inner(surfPt - anchorFoot, axis(baseUp)) * invScale;
      double dyW = inner(waterPt - anchorFoot, axis(baseUp)) * invScale;
      float clampedG = float(std::clamp(dyG, -0.75, 0.75));
      float clampedW = float(std::clamp(dyW, -2.0, 2.0));
      constexpr float eps = 0.14f;
      Axis nX1 = normalized(localToPlanet(lx + eps, lz));
      Axis nX0 = normalized(localToPlanet(lx - eps, lz));
      Axis nZ1 = normalized(localToPlanet(lx, lz + eps));
      Axis nZ0 = normalized(localToPlanet(lx, lz - eps));
      float hx = float((double(groundAt(nX1)) - double(groundAt(nX0))) * invScale);
      float hz = float((double(groundAt(nZ1)) - double(groundAt(nZ0))) * invScale);
      V3 nrm = cliff_flight::safeUnit({-hx, 2.f * eps, -hz});
      return {clampedG, clampedW, nrm, false};
    };

    // Observer / Cliff Runner / Survey Bike proximity stimulus
    float obsDist = 1e6f;
    V3 toObsLocal{0, 0, -1};
    bool obsApproaching = false;
    if (observerD) {
      Axis relA = *observerD - anchorFoot;
      V3 rel = relA.render();
      obsDist = cliff_flight::length(rel);
      if (obsDist > 0.05f && obsDist < 200.f) {
        V3 dirW = rel * (1.f / obsDist);
        toObsLocal = {dot(dirW, baseRight), dot(dirW, baseUp), dot(dirW, baseBack)};
        if (observerVel) {
          float approach = dot(*observerVel, dirW * -1.f);
          obsApproaching = (obsDist < 22.f && approach > 1.2f);
        }
      }
    }
    float lookYaw = std::clamp(std::atan2(toObsLocal.x, -toObsLocal.z), -0.95f, 0.95f);
    float lookPitch = std::clamp(toObsLocal.y * 0.45f, -0.35f, 0.35f);

    const float t = float(simTime) + phaseOffset;
    creature::Intent intent{};
    intent.desiredFacing = {0, 0, -1};

    if (kind == creature::RiparianRigKind::ArmoredMudSkittererCrab) {
      // Defensive pincer threat-raise when observer is close (< 12 m) or approaching;
      // otherwise lateral sideways scuttle bursts along wet mud/rock!
      float proxThreat = creature::riparian_detail::smoothstep(13.5f, 5.5f, obsDist);
      float threat = obsApproaching ? std::max(proxThreat, 0.85f) : proxThreat;
      crab.setStimulus(threat, lookYaw);
      float cycle = std::fmod(std::abs(t * 0.22f), 1.f);
      float sideDir = (std::sin(t * 0.48f) >= 0.f) ? 1.f : -1.f;
      float spd = perchedOnProp ? (cycle < 0.35f ? 0.14f : 0.f)
                                : (cycle < 0.62f ? 0.42f : 0.f);
      intent.desiredVelocity = {sideDir * spd, 0.f, 0.f};
    } else if (kind == creature::RiparianRigKind::EstuarineWaderBird) {
      // Startle wing-spread flap on close/fast observer approach; otherwise graceful
      // alternating wading strides and S-neck dip-foraging in shallows!
      float startle = (obsDist < 9.5f || obsApproaching)
                          ? creature::riparian_detail::smoothstep(14.f, 5.5f, obsDist)
                          : 0.f;
      float cycle = std::fmod(std::abs(t * 0.14f), 1.f);
      float forage = (startle < 0.2f && cycle > 0.45f && cycle < 0.78f) ? 0.92f : 0.f;
      float wadeSpd = (startle < 0.2f && cycle <= 0.45f) ? 0.52f : 0.f;
      wader.setTargets(forage, startle, obsDist < 22.f ? lookYaw : 0.28f * std::sin(t * 0.8f));
      intent.desiredVelocity = {0.f, 0.f, -wadeSpd};
    } else {
      // Amphibious Creek Otter: basks on mossy snag if perched; otherwise smoothly
      // swims with undulating spine/tail in shallow creek water and bounds on mudbanks!
      bool alert = obsDist < 18.f || obsApproaching;
      float bask = perchedOnProp ? (alert ? 0.25f : 0.92f) : 0.f;
      otter.setTargets(bask, alert ? 0.85f : 0.20f,
                       alert ? lookYaw : 0.32f * std::sin(t * 0.85f),
                       alert ? lookPitch : 0.04f);
      float cycle = std::fmod(std::abs(t * 0.18f), 1.f);
      float spd = perchedOnProp ? 0.f : (cycle < 0.72f ? 0.78f : 0.f);
      intent.desiredVelocity = {0.f, 0.f, -spd};
    }

    auto stepOne = [&]() {
      if (kind == creature::RiparianRigKind::ArmoredMudSkittererCrab) {
        crab.stepQuery(def, frame, intent, queryObj);
        if (patrolRadius <= 0.01f)
          crab.shiftHorizontal(frame, {frame.body.position.x, 0.f, frame.body.position.z});
        else if (std::hypot(frame.body.position.x, frame.body.position.z) > patrolRadius * float(invScale))
          crab.shiftHorizontal(frame, {frame.body.position.x * 0.5f, 0.f, frame.body.position.z * 0.5f});
      } else if (kind == creature::RiparianRigKind::EstuarineWaderBird) {
        wader.stepQuery(def, frame, intent, queryObj);
        if (patrolRadius <= 0.01f)
          wader.shiftHorizontal(frame, {frame.body.position.x, 0.f, frame.body.position.z});
        else if (std::hypot(frame.body.position.x, frame.body.position.z) > patrolRadius * float(invScale))
          wader.shiftHorizontal(frame, {frame.body.position.x * 0.5f, 0.f, frame.body.position.z * 0.5f});
      } else {
        otter.stepQuery(def, frame, intent, queryObj);
        if (patrolRadius <= 0.01f)
          otter.shiftHorizontal(frame, {frame.body.position.x, 0.f, frame.body.position.z});
        else if (std::hypot(frame.body.position.x, frame.body.position.z) > patrolRadius * float(invScale))
          otter.shiftHorizontal(frame, {frame.body.position.x * 0.5f, 0.f, frame.body.position.z * 0.5f});
      }
    };

    double delta = simTime - lastTime;
    if (!initialized || delta < -0.001 || delta > 1.5) {
      if (kind == creature::RiparianRigKind::ArmoredMudSkittererCrab)
        crab.initialize(def, frame, queryObj, {0, 0, 0}, {0, 0, -1});
      else if (kind == creature::RiparianRigKind::EstuarineWaderBird)
        wader.initialize(def, frame, queryObj, {0, 0, 0}, {0, 0, -1});
      else
        otter.initialize(def, frame, queryObj, {0, 0, 0}, {0, 0, -1});
      int warmTicks = 30 + (int(std::floor(std::abs(simTime * 10.0 + double(phaseOffset) * 17.0))) % 48);
      for (int k = 0; k < warmTicks; ++k)
        stepOne();
      for (int i = 0; i < frame.footCount; ++i)
        lastContactSeq[size_t(i)] = frame.feet[size_t(i)].contactSeq;
      initialized = true;
    } else if (delta > 1e-4) {
      int steps = std::clamp(int(std::round(delta / double(cliff_flight::dt))), 1, 24);
      for (int k = 0; k < steps; ++k)
        stepOne();
    }
    lastTime = simTime;

    // Emit foot touchdown events for wet mud/sand track stamping!
    if (outFootEvents && !perchedOnProp) {
      V3 fwdW = unit(baseRight * frame.body.facing.x + baseBack * frame.body.facing.z);
      for (int i = 0; i < frame.footCount; ++i) {
        const auto &ft = frame.feet[size_t(i)];
        if (ft.contactSeq != lastContactSeq[size_t(i)] &&
            ft.state == creature::FootPhase::Planted &&
            ft.surface == creature::SurfaceKind::Ground) {
          lastContactSeq[size_t(i)] = ft.contactSeq;
          Axis footW = anchorFoot +
                       axis(baseRight * (ft.contact.x * scale) +
                            baseUp * (ft.contact.y * scale) +
                            baseBack * (ft.contact.z * scale));
          outFootEvents->push_back({footW, fwdW, scale, kind});
        }
      }
    }

    // For otter perched on prop, anchor sits at swim pivot so local frameOffset is {0, 0, 0}.
    V3 frameOff{frame.body.position.x, 0.f, frame.body.position.z};
    if (kind == creature::RiparianRigKind::AmphibiousCreekOtter && !perchedOnProp) {
      // Shift world anchor to ground/water origin and keep palette centered cleanly.
      evaluateBonePalette(def, frame, kind, outPalette, frameOff);
    } else {
      evaluateBonePalette(def, frame, kind, outPalette, frameOff);
    }

    outWorldFoot = anchorFoot +
                   axis(baseRight * (frame.body.position.x * scale) +
                        baseBack * (frame.body.position.z * scale));
    outUp = baseUp;
    outBack = baseBack;
  }
};

} // namespace planet::riparian_fauna
