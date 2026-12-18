#pragma once
#include "flight_shader.hpp" // CPU mirror of the Runner trunk rig
#include "flight_state.hpp"
#include "planet_chart.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <type_traits>

namespace creature {
using ::V3;
using cliff_flight::BodyFrame;
using cliff_flight::length;
using cliff_flight::safeUnit;
using cliff_flight::SurfaceKind;
using planet::Axis;

constexpr uint32_t abiVersion = 1;
constexpr int maxJoints = 48, maxLimbs = 8, maxChain = 5;
enum class Role : uint8_t {
  Root,
  Pelvis,
  Spine,
  Neck,
  Head,
  Tail,
  Coxa,
  Femur,
  Tibia,
  Tarsus,
  Foot,
  Fin,
  Wing,
  Mantle
};
struct JointDef {
  char name[16]{};
  int8_t parent = -1;
  Role role = Role::Root;
  int8_t limb = -1;
  float radius = 0;
  V3 rest{};
};
struct LimbDef {
  int8_t joints[maxChain]{};
  uint8_t count = 0, side = 2;
  int8_t mirror = -1;
  float reach = 0;
  V3 restFoot{};
  float adhesionN = 0;
};
struct SkeletonDef {
  const char *species{};
  std::vector<JointDef> joints;
  std::vector<LimbDef> limbs;
  float mass = 0, bodyLength = 0, standHeight = 0;
  uint64_t hash() const;
};
SkeletonDef spiderDef(), runnerDef(), grazerDef(), predatorDef(), eelDef();
SkeletonDef leviathanEelDef(), anglerPredatorDef(), dumboOctopodDef(),
    blindVentCrabDef(), canyonEelProwlerDef(), twilightKelpRayDef(),
    kelpLeafAmbushDef(), benthicSpiderCrabDef();
SkeletonDef dappledForestGrazerDef(), canopyWingGliderDef(),
    creekCrestAmphibianDef(), iridescentJungleBeetleDef();
SkeletonDef cragHornGrazerDef(), thermalRidgeSoarerDef(),
    screeBurrowScavengerDef(), glacierFrostMarmotDef();
SkeletonDef armoredMudSkittererCrabDef(), estuarineWaderBirdDef(),
    amphibiousCreekOtterDef();
SkeletonDef crestedWoodlandBrowserDef(), barkClimberOmnivoreDef(),
    crestedForagerBirdDef(), woodlandSporeBeetleDef();
SkeletonDef desertOryxDef(), canyonLizardDef(), desertRaptorDef(), duneFoxDef();
SkeletonDef armoredDuneBurrowerDef(), carapaceSandBeetleDef(),
    duneStriderSkimmerDef(), sunCrestedDesertReptileDef();

struct Quat {
  float x = 0, y = 0, z = 0, w = 1;
  static Quat fromFrame(const BodyFrame &frame);
  BodyFrame toFrame() const;
};
enum class FootPhase : uint8_t {
  Planted,
  Lifting,
  Swinging,
  Reaching,
  Missed,
  Slipping
};
struct FootState {
  V3 target{}, targetNormal{0, 1, 0}, contact{}, contactNormal{0, 1, 0};
  float phase = 0, swingT = 0, load = 0, slip = 0;
  uint32_t contactSeq = 0;
  FootPhase state = FootPhase::Planted;
  SurfaceKind surface = SurfaceKind::None;
};
struct BodyState {
  V3 position{}, velocity{}, angularVelocity{};
  BodyFrame frame{};
  V3 facing{0, 0, -1}, surfaceUp{0, 1, 0}, gravityUp{0, 1, 0};
};
struct CreatureFrame {
  uint64_t tick = 0;
  uint32_t chartEpoch = 0;
  BodyState body{};
  uint8_t jointCount = 0, footCount = 0;
  std::array<V3, maxJoints> joint{};
  std::array<Quat, maxJoints> rotation{};
  std::array<FootState, maxLimbs> feet{};
  uint16_t behaviour = 0;
  float behaviourClock = 0;
  uint32_t eventSeq = 0;
};
static_assert(std::is_trivially_copyable_v<CreatureFrame>);
static_assert(sizeof(Quat) == 16 && sizeof(FootState) == 72 &&
              sizeof(BodyState) == 108);
static_assert(sizeof(CreatureFrame) == 2056 &&
              offsetof(CreatureFrame, body) == 12 &&
              offsetof(CreatureFrame, joint) == 124 &&
              offsetof(CreatureFrame, rotation) == 700 &&
              offsetof(CreatureFrame, feet) == 1468 &&
              offsetof(CreatureFrame, eventSeq) == 2052);

struct ChartKey : planet::RunnerAnchor {
  ChartKey() = default;
  ChartKey(const planet::RunnerAnchor &anchor) : RunnerAnchor(anchor) {}
  ChartKey(Axis r, Axis e, Axis n, double h) : RunnerAnchor{r, e, n, h} {}
  Axis point(V3 p) const {
    return direction(p.x, p.z) * (double(planet::radius) + base + p.y);
  }
  V3 gravityUp(V3 p) const {
    Axis up = direction(p.x, p.z);
    return {float(inner(up, east)), float(inner(up, radial)),
            float(-inner(up, north))};
  }
};
struct Mat34 {
  std::array<float, 12> e{}; // Three rows of (rotation, translation).
  V3 point(V3 p) const {
    return {e[0] * p.x + e[1] * p.y + e[2] * p.z + e[3],
            e[4] * p.x + e[5] * p.y + e[6] * p.z + e[7],
            e[8] * p.x + e[9] * p.y + e[10] * p.z + e[11]};
  }
};
using Rotations = std::array<Quat, maxJoints>;
void forwardKinematics(const SkeletonDef &, CreatureFrame &,
                       const Rotations &local = {});
void palette(const SkeletonDef &, const CreatureFrame &, const ChartKey &,
             Axis eyeD, std::array<Mat34, maxJoints> &out);
CreatureFrame fromRunner(const cliff_flight::RunnerState &,
                         const planet::RunnerAnchor &);
float crabAngle(const BodyState &); // radians
uint64_t frameHash(const CreatureFrame &);
uint64_t hash64(uint32_t seed, uint32_t id, uint64_t tick, uint32_t stream);
struct Rng {
  uint32_t seed = 0, id = 0;
  uint64_t tick = 0;
  float uniform(uint32_t stream) const {
    return float(hash64(seed, id, tick, stream) >> 40) * (1.f / 16777216.f);
  }
};

struct Intent {
  V3 desiredVelocity{}, desiredFacing{};
  float crouch = 0, urgency = 0;
  bool leap = false;
};
struct CreatureWorld;
struct Herd;
class Drive {
public:
  virtual void step(const SkeletonDef &, CreatureFrame &, const Intent &,
                    const CreatureWorld &) = 0;
  virtual ~Drive() = default;
};
class LeggedDrive;
class SwimDrive;
class BenthicCrabDrive;
class JungleGrazerDrive;
class CanopyGliderDrive;
class CreekAmphibianDrive;
class JungleBeetleDrive;
class AlpineQuadrupedDrive;
class AlpineSoarerDrive;
class CoastalCrabDrive;
class EstuarineWaderDrive;
class AmphibiousOtterDrive;
class WoodlandBrowserDrive;
class WoodlandClimberDrive;
class WoodlandForagerBirdDrive;
class WoodlandSporeBeetleDrive;
class DesertOryxDrive;
class CanyonLizardDrive;
class DesertRaptorDrive;
class DuneFoxDrive;
class ArmoredDuneBurrowerDrive;
class CarapaceSandBeetleDrive;
class DuneStriderSkimmerDrive;
class SunCrestedDesertReptileDrive;
class Behaviour {
public:
  virtual Intent think(const CreatureFrame &, const Herd &,
                       const CreatureWorld &, Rng &) = 0;
  virtual ~Behaviour() = default;
};
struct Creature {
  const SkeletonDef *def{};
  std::unique_ptr<Drive> drive;
  std::unique_ptr<Behaviour> mind;
  CreatureFrame frame;
  uint32_t id = 0, seed = 0;
};

// joint[0] is the fixed hip. lengths[i] connects joint i to i+1.
// maxBend is the largest turn away from straight at an interior joint, radians.
struct FabrikResult {
  int iterations;
  float error;
};
FabrikResult solveFabrik(std::array<V3, maxChain> &joint,
                         const std::array<float, maxChain - 1> &lengths,
                         int count, V3 target, V3 up,
                         float maxBend = cliff_flight::pi);
void solveTwoBoneIK(V3 root, V3 restEndOffset, V3 pole, float upper,
                    float lower, V3 target, V3 normal,
                    cliff_flight::LimbState &out);

struct SupportPolygon {
  std::array<int, maxLimbs> indices{};
  int count = 0;
  float margin = -std::numeric_limits<float>::infinity();
  V3 projectedCom{};
};
SupportPolygon supportPolygon(const V3 *pins, int count, V3 com, V3 planeNormal,
                              V3 gravityUp);

struct LoadContact {
  V3 point, normal;
  float adhesionN = 0;
};
struct LoadResult {
  std::array<float, maxLimbs> force{};  // signed force along contact normal
  std::array<bool, maxLimbs> limited{}; // active pull-off limit
  V3 residualForce{}, residualMoment{};
};
LoadResult solveLoads(const LoadContact *pins, int count, V3 com,
                      V3 requiredForce);

namespace detail {
// Hash explicit little-endian scalars. Padding, pointers, and unused slots
// never enter recordings, even when two frames came from different allocators.
struct Hash {
  uint64_t value = 14695981039346656037ull;
  void byte(uint8_t b) { value = (value ^ b) * 1099511628211ull; }
  void word(uint64_t u, int bytes) {
    for (int i = 0; i < bytes; ++i, u >>= 8)
      byte(uint8_t(u));
  }
  void scalar(float x, double units) {
    word(uint64_t(std::llround(double(x) * units)), 8);
  }
  void vec(V3 v, double units) {
    scalar(v.x, units);
    scalar(v.y, units);
    scalar(v.z, units);
  }
};

inline V3 perpendicular(V3 v) {
  return safeUnit(cross(v, std::abs(v.y) < .8f ? V3{0, 1, 0} : V3{1, 0, 0}));
}
inline Quat normalizedQuat(Quat q) {
  float k = 1.f / std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
  return {q.x * k, q.y * k, q.z * k, q.w * k};
}
inline Quat compose(Quat a, Quat b) {
  return normalizedQuat({a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
                         a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
                         a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
                         a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z});
}
// Shortest rotation from a bind bone to its posed direction, in body axes.
inline Quat alignBone(V3 bind, V3 posed) {
  V3 a = safeUnit(bind), b = safeUnit(posed, a);
  float w = 1.f + dot(a, b);
  V3 axis = cross(a, b);
  if (w < 1e-6f) {
    axis = perpendicular(a);
    return {axis.x, axis.y, axis.z, 0};
  }
  return normalizedQuat({axis.x, axis.y, axis.z, w});
}
} // namespace detail

inline uint64_t SkeletonDef::hash() const {
  detail::Hash h;
  h.word(abiVersion, 4);
  for (const auto &j : joints) {
    for (char c : j.name) {
      if (!c)
        break;
      h.byte(uint8_t(c));
    }
    h.byte(0);
    h.byte(uint8_t(j.parent));
    h.vec(j.rest, 1e5);
  }
  return h.value;
}

inline uint64_t frameHash(const CreatureFrame &f) {
  if (f.jointCount > maxJoints || f.footCount > maxLimbs)
    throw std::invalid_argument(
        "CreatureFrame exceeds point-skeleton ABI limits");
  detail::Hash h;
  h.word(abiVersion, 4);
  h.word(f.tick, 8);
  h.word(f.chartEpoch, 4);
  h.vec(f.body.position, 1e4);
  h.vec(f.body.velocity, 1e4);
  h.vec(f.body.angularVelocity, 1e5);
  h.vec(f.body.frame.right, 1e5);
  h.vec(f.body.frame.up, 1e5);
  h.vec(f.body.frame.forward, 1e5);
  h.vec(f.body.facing, 1e5);
  h.vec(f.body.surfaceUp, 1e5);
  h.vec(f.body.gravityUp, 1e5);
  h.byte(f.jointCount);
  h.byte(f.footCount);
  for (int j = 0; j < f.jointCount; ++j) {
    h.vec(f.joint[j], 1e4);
    auto q = f.rotation[j];
    h.vec({q.x, q.y, q.z}, 1e5);
    h.scalar(q.w, 1e5);
  }
  for (int i = 0; i < f.footCount; ++i) {
    const auto &foot = f.feet[i];
    h.vec(foot.target, 1e4);
    h.vec(foot.contact, 1e4);
    h.vec(foot.targetNormal, 1e5);
    h.vec(foot.contactNormal, 1e5);
    h.scalar(foot.phase, 1e5);
    h.scalar(foot.swingT, 1e5);
    h.scalar(foot.load, 1e4);
    h.scalar(foot.slip, 1e4);
    h.word(foot.contactSeq, 4);
    h.byte(uint8_t(foot.state));
    h.byte(uint8_t(foot.surface));
  }
  h.word(f.behaviour, 2);
  h.scalar(f.behaviourClock, 1e4);
  h.word(f.eventSeq, 4);
  return h.value;
}

inline uint64_t hash64(uint32_t seed, uint32_t id, uint64_t tick,
                       uint32_t stream) {
  // SplitMix64 avalanche after each independent counter component.
  auto mix = [](uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
  };
  return mix(mix(mix((uint64_t(seed) << 32) | id) ^ tick) ^ stream);
}

inline Quat Quat::fromFrame(const BodyFrame &f) {
  // Matrix columns are right, up, and back. Select the largest diagonal
  // term for 180-degree rotations, where extracting w from trace fails.
  V3 a = f.right, b = f.up, c = f.forward * -1.f;
  float trace = a.x + b.y + c.z;
  Quat q;
  if (trace > 0) {
    float s = 2.f * std::sqrt(1.f + trace);
    q = {(b.z - c.y) / s, (c.x - a.z) / s, (a.y - b.x) / s, .25f * s};
  } else if (a.x >= b.y && a.x >= c.z) {
    float s = 2.f * std::sqrt(1.f + a.x - b.y - c.z);
    q = {.25f * s, (b.x + a.y) / s, (c.x + a.z) / s, (b.z - c.y) / s};
  } else if (b.y >= c.z) {
    float s = 2.f * std::sqrt(1.f + b.y - a.x - c.z);
    q = {(b.x + a.y) / s, .25f * s, (c.y + b.z) / s, (c.x - a.z) / s};
  } else {
    float s = 2.f * std::sqrt(1.f + c.z - a.x - b.y);
    q = {(c.x + a.z) / s, (c.y + b.z) / s, .25f * s, (a.y - b.x) / s};
  }
  return detail::normalizedQuat(q);
}
inline BodyFrame Quat::toFrame() const {
  return {
      {1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)},
      {2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)},
      {-2 * (x * z + w * y), -2 * (y * z - w * x), 2 * (x * x + y * y) - 1}};
}

inline void forwardKinematics(const SkeletonDef &def, CreatureFrame &f,
                              const Rotations &local) {
  if (def.joints.size() > maxJoints || def.limbs.size() > maxLimbs)
    throw std::invalid_argument(
        "SkeletonDef exceeds point-skeleton ABI limits");
  f.jointCount = uint8_t(def.joints.size());
  f.footCount = uint8_t(def.limbs.size());
  Quat body = Quat::fromFrame(f.body.frame);
  for (int i = 0; i < f.jointCount; ++i) {
    const auto &j = def.joints[i];
    if ((i == 0 && j.parent != -1) ||
        (i > 0 && (j.parent < 0 || j.parent >= i)))
      throw std::invalid_argument(
          "SkeletonDef requires topological joint order");
    Quat parent = j.parent < 0 ? body : f.rotation[j.parent];
    V3 origin = j.parent < 0 ? f.body.position : f.joint[j.parent];
    f.joint[i] = origin + parent.toFrame().toWorldDir(j.rest);
    f.rotation[i] = detail::compose(parent, local[i]);
  }
}

inline void palette(const SkeletonDef &def, const CreatureFrame &f,
                    const ChartKey &chart, Axis eyeD,
                    std::array<Mat34, maxJoints> &out) {
  if (f.jointCount > maxJoints || def.joints.size() != f.jointCount)
    throw std::invalid_argument(
        "Skin palette requires a matching skeleton and frame");
  std::array<V3, maxJoints> bind{};
  Axis east, up, north;
  chart.frame(f.body.position.x, f.body.position.z, east, up, north);
  auto turn = [&](V3 v) { return east * v.x + up * v.y - north * v.z; };
  Axis origin = chart.point(f.body.position) - eyeD;
  for (int j = 0; j < f.jointCount; ++j) {
    int parent = def.joints[j].parent;
    if (parent >= j || parent < -1)
      throw std::invalid_argument("Invalid skin palette parent");
    bind[j] = def.joints[j].rest + (parent < 0 ? V3{} : bind[parent]);
    auto pose = f.rotation[j].toFrame();
    // All bind joint axes coincide with the rest body frame, so inverse
    // bind is translation by -bind[j]. Subtract the eye in double.
    V3 t =
        (origin + turn(f.joint[j] - f.body.position - pose.toWorldDir(bind[j])))
            .render();
    V3 x = turn(pose.right).render(), y = turn(pose.up).render(),
       z = turn(pose.forward * -1.f).render();
    out[j].e = {x.x, y.x, z.x, t.x, x.y, y.y, z.y, t.y, x.z, y.z, z.z, t.z};
  }
}

inline float crabAngle(const BodyState &body) {
  V3 up = safeUnit(body.gravityUp);
  V3 v = body.velocity - up * dot(body.velocity, up);
  V3 h = body.facing - up * dot(body.facing, up);
  // Written so NaN or infinite input reports no crab angle rather than NaN.
  if (!(dot(v, v) >= 1e-10f) || !(dot(h, h) >= 1e-10f))
    return 0;
  float angle = std::atan2(length(cross(h, v)), dot(h, v));
  return std::isfinite(angle) ? angle : 0.f;
}

inline void solveTwoBoneIK(V3 root, V3 restEndOffset, V3 pole, float upper,
                           float lower, V3 target, V3 normal,
                           cliff_flight::LimbState &out) {
  // Preserve the runner's sole clearance, soft full extension and bend-pole
  // fallback for arbitrary sockets. tests compare with loco::solveTwoBoneIK.
  auto finite = [](V3 p) {
    return std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z);
  };
  V3 to = finite(target - root) ? target - root : restEndOffset;
  float d = length(to), chain = upper + lower;
  V3 dir = d > 1e-5f ? to * (1.f / d) : safeUnit(restEndOffset, {0, -1, 0});
  out.localRoot = root;
  out.localNormal = safeUnit(finite(normal) ? normal : V3{0, 1, 0});
  if (chain <= 0) {
    out.localMid = out.localEnd = root;
    return;
  }
  float limit = 1.12f * chain;
  float folded =
      std::min(limit, std::max(std::abs(upper - lower) + .006f, .16f * chain));
  float reach = std::clamp(d, folded, limit);
  float stretch = std::max(1.f, reach / (chain * .998f));
  upper *= stretch;
  lower *= stretch;
  float along = (upper * upper - lower * lower + reach * reach) / (2.f * reach);
  float height = std::sqrt(std::max(0.f, upper * upper - along * along));
  V3 bend = pole - dir * dot(pole, dir);
  if (dot(bend, bend) < 1e-3f) {
    V3 other{pole.x, .9f, 0};
    bend = other - dir * dot(other, dir);
  }
  out.localMid = root + dir * along + safeUnit(bend) * height;
  out.localEnd = root + dir * reach;
}

namespace detail {
// Split the chain at the knee. Each side contains at most two bones, so
// three planar triangles can close the arm exactly near a FABRIK singularity.
inline void closePlanarChain(std::array<V3, maxChain> &p,
                             const std::array<float, maxChain - 1> &lengths,
                             int count, V3 goal, V3 bend, V3 normal,
                             float maxBend) {
  V3 root = p[0];
  int knee = (count - 1) / 2;
  float cosLimit = std::cos(maxBend);
  auto bounds = [&](int first, int last) {
    float a = lengths[first], b = first == last ? 0.f : lengths[last];
    return std::array<float, 2>{
        std::sqrt(std::max(0.f, a * a + b * b + 2 * a * b * cosLimit)), a + b};
  };
  auto hip = bounds(0, knee - 1), foot = bounds(knee, count - 2);
  float d = length(goal - root);
  // For very short reaches the two chords must match. Intersect both
  // annuli before choosing any candidates, including when the tip is at hip.
  float low = std::max({hip[0], foot[0] - d, d - foot[1]});
  float high = std::min(hip[1], d + foot[1]);
  auto elbow = [&](V3 a, V3 end, float upper, float lower) {
    V3 delta = end - a;
    double span = length(delta);
    if (span < 1e-7)
      return a + bend * upper;
    V3 axis = delta * float(1. / span);
    double x = (span * span + double(upper) * upper - double(lower) * lower) /
               (2 * span);
    x = std::clamp(x, -double(upper), double(upper));
    float height =
        float(std::sqrt(std::max(0., double(upper) * upper - x * x)));
    return a + axis * float(x) + cross(normal, axis) * height;
  };
  if (low <= high + 1e-6f) {
    for (float t : {.5f, 0.f, 1.f, .25f, .75f}) {
      float a = low + (high - low) * t;
      float bMin = std::max(foot[0], std::abs(d - a)),
            bMax = std::min(foot[1], d + a);
      if (bMin > bMax + 1e-6f)
        continue;
      for (float u : {.5f, 0.f, 1.f, .25f, .75f}) {
        float b = bMin + (bMax - bMin) * u;
        auto candidate = p;
        candidate[knee] = elbow(root, goal, a, b);
        candidate[count - 1] = goal;
        if (knee == 2)
          candidate[1] = elbow(root, candidate[knee], lengths[0], lengths[1]);
        if (count - 1 - knee == 2)
          candidate[knee + 1] =
              elbow(candidate[knee], goal, lengths[knee], lengths[knee + 1]);
        V3 toKnee = candidate[knee] - candidate[knee - 1];
        V3 fromKnee = candidate[knee + 1] - candidate[knee];
        if (dot(safeUnit(toKnee), safeUnit(fromKnee)) >= cosLimit - 1e-6f) {
          p = candidate;
          return;
        }
      }
    }
  }
}
} // namespace detail

inline FabrikResult solveFabrik(std::array<V3, maxChain> &p,
                                const std::array<float, maxChain - 1> &lengths,
                                int count, V3 target, V3 up, float maxBend) {
  if (count < 2 || count > maxChain)
    return {0, length(target - p[0])};
  const V3 root = p[0];
  V3 delta = target - root;
  V3 along = safeUnit(delta, safeUnit(p[count - 1] - root, {1, 0, 0}));
  V3 bend = safeUnit(up - along * dot(up, along), detail::perpendicular(along));
  V3 normal = cross(along, bend);
  float sum = 0, longest = 0;
  for (int i = 0; i < count - 1; ++i) {
    sum += lengths[i];
    longest = std::max(longest, lengths[i]);
  }
  float distance = length(delta);
  if (distance >= sum) {
    for (int i = 1; i < count; ++i)
      p[i] = p[i - 1] + along * lengths[i - 1];
    return {0, length(p[count - 1] - target)};
  }

  // Project the warm start into the target plane and choose the knee branch
  // facing the pole. Seed collinear chains away from the singular straight arm.
  for (int i = 1; i < count - 1; ++i) {
    V3 d = p[i] - root;
    float height = std::abs(dot(d, bend));
    if (height < 1e-5f)
      height =
          .15f * sum * std::sin(cliff_flight::pi * float(i) / float(count - 1));
    p[i] = root + along * dot(d, along) + bend * height;
  }
  V3 goal = root + along * std::max(distance, 2.f * longest - sum);
  maxBend = std::clamp(maxBend, 0.f, cliff_flight::pi);
  constexpr int maxIterations = 10;
  int iterations = 0;
  for (; iterations < maxIterations;) {
    ++iterations;
    // A warm start from the opposite side of a joint stop can lock the
    // wrong fold. Restart once from the straight, upward-bending branch.
    if (iterations == maxIterations / 2) {
      for (int i = 1; i < count; ++i)
        p[i] = p[i - 1] + along * lengths[i - 1];
      for (int i = 1; i < count - 1; ++i)
        p[i] = p[i] + bend * (sum * .02f);
    }
    p[count - 1] = goal;
    for (int i = count - 2; i >= 0; --i)
      p[i] = p[i + 1] + safeUnit(p[i] - p[i + 1], along * -1.f) * lengths[i];
    p[0] = root;
    V3 previous = along;
    for (int i = 1; i < count; ++i) {
      V3 dir = safeUnit(p[i] - p[i - 1], previous);
      if (i > 1 && maxBend < cliff_flight::pi) {
        float angle =
            std::atan2(dot(normal, cross(previous, dir)), dot(previous, dir));
        if (std::abs(angle) > maxBend) {
          float limit = std::copysign(maxBend, angle);
          dir = previous * std::cos(limit) +
                cross(normal, previous) * std::sin(limit);
        }
      }
      p[i] = p[i - 1] + dir * lengths[i - 1];
      previous = dir;
    }
    if (length(p[count - 1] - goal) <= 2e-5f)
      break;
  }

  if (length(p[count - 1] - goal) > 2e-5f && count >= 3)
    detail::closePlanarChain(p, lengths, count, goal, bend, normal, maxBend);

  // The knee (second interior joint on a five-joint spider leg) faces up.
  // Mirroring about the root-to-goal line preserves lengths and error.
  int knee = (count - 1) / 2;
  if (dot(p[knee] - root, bend) < 0)
    for (int i = 1; i < count; ++i)
      p[i] = p[i] - bend * (2 * dot(p[i] - root, bend));
  return {iterations, length(target - p[count - 1])};
}

inline SupportPolygon supportPolygon(const V3 *pins, int count, V3 com,
                                     V3 planeNormal, V3 gravityUp) {
  SupportPolygon out;
  if (count <= 0 || count > maxLimbs)
    return out;
  V3 origin{};
  for (int i = 0; i < count; ++i)
    origin = origin + pins[i] * (1.f / float(count));
  V3 n = safeUnit(planeNormal), g = safeUnit(gravityUp),
     u = detail::perpendicular(n), v = cross(n, u);
  float cosine = dot(n, g), height = dot(n, com - origin);
  bool parallel = std::abs(cosine) < 1e-6f;
  out.projectedCom = parallel ? com - n * height : com - g * (height / cosine);
  struct Point {
    float x, y;
    int pin;
  };
  std::array<Point, maxLimbs> sorted{};
  for (int i = 0; i < count; ++i) {
    V3 d = pins[i] - origin;
    sorted[i] = {dot(d, u), dot(d, v), i};
  }
  auto before = [](Point a, Point b) {
    if (a.x != b.x)
      return a.x < b.x;
    if (a.y != b.y)
      return a.y < b.y;
    return a.pin < b.pin;
  };
  for (int i = 1; i < count; ++i) {
    Point p = sorted[i];
    int j = i;
    while (j > 0 && before(p, sorted[j - 1])) {
      sorted[j] = sorted[j - 1];
      --j;
    }
    sorted[j] = p;
  }
  int unique = int(
      std::unique(sorted.begin(), sorted.begin() + count,
                  [](Point a, Point b) { return a.x == b.x && a.y == b.y; }) -
      sorted.begin());
  auto turn = [](Point a, Point b, Point c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
  };
  std::array<Point, 2 * maxLimbs> hull{};
  int k = 0;
  for (int i = 0; i < unique; ++i) {
    while (k >= 2 && turn(hull[k - 2], hull[k - 1], sorted[i]) <= 0)
      --k;
    hull[k++] = sorted[i];
  }
  int lower = k;
  for (int i = unique - 2; i >= 0; --i) {
    while (k > lower && turn(hull[k - 2], hull[k - 1], sorted[i]) <= 0)
      --k;
    hull[k++] = sorted[i];
  }
  out.count = unique > 1 ? k - 1 : 1;
  Point q{dot(out.projectedCom - origin, u), dot(out.projectedCom - origin, v),
          -1};
  float closest = std::numeric_limits<float>::infinity();
  bool inside = out.count >= 3;
  for (int i = 0; i < out.count; ++i) {
    Point a = hull[i], b = hull[(i + 1) % out.count];
    out.indices[i] = a.pin;
    inside = inside && turn(a, b, q) >= 0;
    float dx = b.x - a.x, dy = b.y - a.y;
    float t = std::clamp(((q.x - a.x) * dx + (q.y - a.y) * dy) /
                             std::max(1e-20f, dx * dx + dy * dy),
                         0.f, 1.f);
    closest =
        std::min(closest, std::hypot(q.x - a.x - t * dx, q.y - a.y - t * dy));
  }
  if (!parallel)
    out.margin = inside ? closest : -closest;
  return out;
}

inline LoadResult solveLoads(const LoadContact *pins, int count, V3 com,
                             V3 requiredForce) {
  LoadResult out;
  out.residualForce = requiredForce;
  if (count <= 0 || count > maxLimbs)
    return out;
  using Wrench = std::array<double, 6>;
  std::array<Wrench, maxLimbs> columns{};
  std::array<double, maxLimbs> force{}, lower{};
  for (int i = 0; i < count; ++i) {
    V3 n = safeUnit(pins[i].normal), m = cross(pins[i].point - com, n);
    columns[i] = {n.x, n.y, n.z, m.x, m.y, m.z};
    lower[i] = -std::max(0.f, pins[i].adhesionN);
  }
  const Wrench desired = {
      requiredForce.x, requiredForce.y, requiredForce.z, 0, 0, 0};

  // Bound-constrained minimum-norm least squares. With saturated feet fixed,
  // solve (A A^T + lambda I)y = wrench and f_free = A^T y. Regularisation
  // selects the minimum load norm on rank-deficient (e.g. planar) supports.
  constexpr double damping = 1e-10;
  for (int step = 0; step < 8 * maxLimbs; ++step) {
    std::array<Wrench, 6> L{};
    Wrench y = desired;
    for (int j = 0; j < 6; ++j)
      L[j][j] = damping;
    for (int i = 0; i < count; ++i) {
      const auto &a = columns[i];
      if (out.limited[i]) {
        for (int j = 0; j < 6; ++j)
          y[j] -= a[j] * force[i];
      } else {
        for (int j = 0; j < 6; ++j)
          for (int k = 0; k <= j; ++k)
            L[j][k] += a[j] * a[k];
      }
    }
    for (int j = 0; j < 6; ++j) {
      for (int k = 0; k <= j; ++k) {
        double d = L[j][k];
        for (int h = 0; h < k; ++h)
          d -= L[j][h] * L[k][h];
        L[j][k] = j == k ? std::sqrt(std::max(d, damping * .01)) : d / L[k][k];
      }
      for (int k = 0; k < j; ++k)
        y[j] -= L[j][k] * y[k];
      y[j] /= L[j][j];
    }
    for (int j = 5; j >= 0; --j) {
      for (int k = j + 1; k < 6; ++k)
        y[j] -= L[k][j] * y[k];
      y[j] /= L[j][j];
    }

    std::array<double, maxLimbs> candidate{};
    double fraction = 1, worst = 1e-7;
    int hit = -1, release = -1;
    for (int i = 0; i < count; ++i) {
      for (int j = 0; j < 6; ++j)
        candidate[i] += columns[i][j] * y[j];
      if (out.limited[i]) {
        // A positive dual step into the feasible set releases this bound.
        if (candidate[i] - lower[i] > worst) {
          worst = candidate[i] - lower[i];
          release = i;
        }
      } else if (candidate[i] < lower[i] - 1e-9) {
        double ratio = (force[i] - lower[i]) / (force[i] - candidate[i]);
        if (ratio < fraction) {
          fraction = ratio;
          hit = i;
        }
      }
    }
    for (int i = 0; i < count; ++i)
      if (!out.limited[i])
        force[i] += fraction * (candidate[i] - force[i]);
    if (hit >= 0) {
      force[hit] = lower[hit];
      out.limited[hit] = true;
    } else if (release >= 0) {
      out.limited[release] = false;
    } else {
      break;
    }
  }
  Wrench residual = desired;
  for (int i = 0; i < count; ++i) {
    out.force[i] = float(std::max(lower[i], force[i]));
    for (int j = 0; j < 6; ++j)
      residual[j] -= columns[i][j] * out.force[i];
  }
  out.residualForce = {float(residual[0]), float(residual[1]),
                       float(residual[2])};
  out.residualMoment = {float(residual[3]), float(residual[4]),
                        float(residual[5])};
  return out;
}

// Overlay mark sizing. These stay free of GL so tests can bound every
// diagnostic vector. A fast Runner or a squeezed pad must never draw a ray
// across the screen.
namespace overlay {
// Proportional near zero and asymptotic to cap.
inline float softLength(float raw, float cap) {
  if (!(raw > 0) || !(cap > 0) || !std::isfinite(cap))
    return 0;
  return std::isfinite(raw) ? cap * std::tanh(raw / cap) : cap;
}
struct Vector {
  V3 start{}, delta{};
  float radius = 0;
};
// Half a second of travel at walking pace. The arrow saturates near 1.4 body
// lengths and thickens up to 1.8x so higher speeds still read as faster.
inline Vector velocityArrow(V3 position, V3 velocity, float bodyLength) {
  // Normalise by the largest component first so a huge finite velocity
  // cannot overflow the squared length and lose its arrow.
  float largest = std::max({std::abs(velocity.x), std::abs(velocity.y),
                            std::abs(velocity.z)});
  if (!std::isfinite(largest) || largest < 1e-5f)
    return {position, {}, 0};
  V3 scaled = velocity * (1.f / largest);
  float speed = largest * length(scaled), scale = std::max(.01f, bodyLength);
  if (speed < 1e-4f)
    return {position, {}, 0};
  float raw = .5f * speed, cap = 1.4f * scale, shown = softLength(raw, cap);
  float excess = std::clamp((raw - shown) / cap, 0.f, 1.f);
  return {position, safeUnit(scaled) * shown,
          .013f * scale * (1.f + .8f * excess)};
}
// One body weight on one pad draws about 0.6 body lengths. Larger squeezes
// saturate at 0.9. Pushes leave the surface; adhesive pulls point into the
// surface and end at the contact so they stay outside the rock.
inline Vector loadArrow(V3 contact, V3 normal, float load, float weight,
                        float bodyLength, float pin) {
  float scale = std::max(.01f, bodyLength);
  float share = std::abs(load) / std::max(.001f, weight);
  float shown = softLength(share * .7f * scale, .9f * scale);
  V3 n = safeUnit(normal);
  if (shown < 1e-4f)
    return {contact, {}, 0};
  if (load >= 0)
    return {contact, n * shown, pin * .36f};
  return {contact + n * shown, n * -shown, pin * .36f};
}
// The gravity line meets a steep support plane far from the body, and a
// static margin means nothing to adhesive pads there. Show it on walkable
// ground only, where the adhesion bar is not the deciding test.
inline bool showsBalance(V3 surfaceUp, V3 gravityUp) {
  return dot(safeUnit(surfaceUp), safeUnit(gravityUp)) > .5f;
}
} // namespace overlay

inline cliff_flight::LimbState solveTwoBone(V3 root, V3 target, V3 pole,
                                            float upper, float lower) {
  cliff_flight::LimbState out;
  solveTwoBoneIK(root, {0, -1, 0}, pole, upper, lower, target, {0, 1, 0}, out);
  return out;
}

inline SkeletonDef runnerDef() {
  using Rig = cliff_flight::RestRig;
  SkeletonDef d;
  d.species = "runner";
  // Runner locomotion uses specific forces and normalized limb loads.
  // A unit reference mass converts its weight fractions to overlay newtons.
  d.mass = 1.f;
  d.bodyLength = .45f;
  d.standHeight = Rig::nominalHeight;
  std::array<V3, maxJoints> rest{};
  auto add = [&](const char *name, int parent, Role role, V3 p, float radius,
                 int limb = -1) {
    int i = int(d.joints.size());
    JointDef j;
    std::snprintf(j.name, sizeof(j.name), "%s", name);
    j.parent = int8_t(parent);
    j.role = role;
    j.limb = int8_t(limb);
    j.rest = parent < 0 ? p : p - rest[parent];
    j.radius = radius;
    rest[i] = p;
    d.joints.push_back(j);
    return int8_t(i);
  };
  add("root", -1, Role::Root, {}, .012f);
  add("pelvis", 0, Role::Pelvis, {0, .055f, .095f}, .021f);
  add("spine.1", 1, Role::Spine, {0, .068f, .008f}, .021f);
  add("spine.2", 2, Role::Spine, {0, .075f, -.083f}, .018f);
  add("neck", 3, Role::Neck, {0, .085f, -.125f}, .015f);
  add("head", 4, Role::Head, {0, .165f, -.185f}, .019f);
  add("tail", 1, Role::Tail, {0, .129f, .4758f}, .010f);
  constexpr const char *names[4][3] = {{"FL.shoulder", "FL.elbow", "FL.foot"},
                                       {"FR.shoulder", "FR.elbow", "FR.foot"},
                                       {"HL.hip", "HL.hock", "HL.foot"},
                                       {"HR.hip", "HR.hock", "HR.foot"}};
  for (int i = 0; i < 4; ++i) {
    LimbDef limb;
    limb.side = uint8_t(i % 2);
    limb.mirror = int8_t(i ^ 1);
    limb.count = 3;
    limb.joints[0] =
        add(names[i][0], i < 2 ? 3 : 1, Role::Femur, Rig::root[i], .009f, i);
    limb.joints[1] =
        add(names[i][1], limb.joints[0], Role::Tibia, Rig::mid[i], .008f, i);
    limb.joints[2] =
        add(names[i][2], limb.joints[1], Role::Foot, Rig::end[i], .007f, i);
    limb.restFoot = Rig::end[i];
    limb.reach =
        length(Rig::mid[i] - Rig::root[i]) + length(Rig::end[i] - Rig::mid[i]);
    d.limbs.push_back(limb);
  }
  return d;
}

// The Runner retains the latest eight paw events. Sequential consumers can
// carry the previous frame to preserve older per-foot touchdown identities.
inline CreatureFrame fromRunner(const cliff_flight::RunnerState &s,
                                const planet::RunnerAnchor &anchor,
                                const CreatureFrame *previous) {
  static const SkeletonDef def = runnerDef();
  CreatureFrame f;
  auto &b = f.body;
  b.position = s.pos;
  b.velocity = s.velocity;
  b.angularVelocity =
      s.frame.right * s.pitchRate + s.frame.forward * s.rollRate;
  b.frame = s.frame;
  b.surfaceUp = s.surfaceUp;
  b.gravityUp = ChartKey(anchor).gravityUp(s.pos);
  V3 facing = s.frame.forward;
  b.facing =
      safeUnit(facing - b.gravityUp * dot(facing, b.gravityUp), s.forward());
  forwardKinematics(def, f);
  f.eventSeq = s.pawEventCount + s.vocalSeq;
  f.behaviour = uint16_t(s.contact);

  // Carry the anatomical trunk landmarks with the same CPU cross-section
  // deformation as the rendered skin. LimbState already contains solved poses.
  cliff_flight::glsl::RigMirror rig(s);
  Quat body = Quat::fromFrame(s.frame);
  std::array<V3, 7> rest{};
  for (int i = 1; i < int(rest.size()); ++i) {
    auto &j = def.joints[i];
    rest[i] = rest[j.parent] + j.rest;
    V3 p = rest[i];
    float station = p.z;
    float gain = 1.f;
    if (j.role == Role::Head) {
      const V3 look = s.rig.head;
      auto neck = BodyFrame::fromYawPitchBank(.38f * look.x, .38f * look.y,
                                              .38f * look.z);
      p = neck.toWorldPoint(rest[4], p - rest[4]);
      gain = .55f;
    } else if (j.role == Role::Tail) {
      // Four angular stations of the simulated whip, integrated in body space.
      // This landmark follows the chain before the leaf's render-only flutter.
      station = .160f;
      V3 tip{0, .107f, station};
      float prevYaw = 0, prevPitch = 0;
      for (int k = 0; k < 4; ++k) {
        float yaw = .5f * (prevYaw + s.rig.tailYaw[k]);
        float slope = (.008f + .028f * (float(k) + .5f) * .25f) / .3158f;
        float pitch = std::atan(slope) + .5f * (prevPitch + s.rig.tailPitch[k]);
        float ds = .3158f * .25f * std::sqrt(1.f + slope * slope);
        tip = tip + V3{std::sin(yaw) * std::cos(pitch), std::sin(pitch),
                       std::cos(yaw) * std::cos(pitch)} *
                        ds;
        prevYaw = s.rig.tailYaw[k];
        prevPitch = s.rig.tailPitch[k];
      }
      p = tip;
    }
    auto posed = rig.spineStation(p, station, gain);
    V3 joint{posed.x, posed.y, posed.z};
    f.joint[i] = s.frame.toWorldPoint(s.pos, joint);
    V3 parent = s.frame.toLocalPoint(s.pos, f.joint[j.parent]);
    f.rotation[i] =
        detail::compose(body, detail::alignBone(j.rest, joint - parent));
  }

  for (int i = 0; i < 4; ++i) {
    const auto &limb = s.limbs[i];
    const auto &j = def.limbs[i].joints;
    f.joint[j[0]] = s.frame.toWorldPoint(s.pos, limb.localRoot);
    f.joint[j[1]] = s.frame.toWorldPoint(s.pos, limb.localMid);
    f.joint[j[2]] = s.frame.toWorldPoint(s.pos, limb.localEnd);
    f.rotation[j[0]] = detail::compose(
        body, detail::alignBone(def.joints[j[1]].rest,
                                limb.localMid - limb.localRoot));
    f.rotation[j[1]] =
        detail::compose(body, detail::alignBone(def.joints[j[2]].rest,
                                                limb.localEnd - limb.localMid));
    f.rotation[j[2]] =
        detail::compose(body, detail::alignBone({0, 1, 0}, limb.localNormal));

    FootState &foot = f.feet[i];
    foot.target = limb.swingTarget;
    foot.targetNormal = limb.swingNormal;
    foot.contact = limb.worldGrip;
    foot.contactNormal = limb.gripNormal;
    foot.swingT = foot.phase = limb.swingT;
    foot.load = limb.planted ? limb.load * (def.mass * 9.81f) : 0.f;
    foot.state = limb.planted ? FootPhase::Planted : FootPhase::Swinging;
    foot.surface = limb.surface;
    if (previous && i < previous->footCount)
      foot.contactSeq = previous->feet[i].contactSeq;
    for (const auto &event : s.pawEvents)
      if (event.limb == i && !event.isRelease)
        foot.contactSeq = std::max(foot.contactSeq, event.seq);
  }
  return f;
}
inline CreatureFrame fromRunner(const cliff_flight::RunnerState &s,
                                const planet::RunnerAnchor &anchor) {
  return fromRunner(s, anchor, nullptr);
}

// Deterministic recorded movement sequence for replaying an accepted
// locomotion cycle with the approved skinned Cliff Runner mesh bound over the
// point-skeleton debug overlay.
struct RunnerReplaySample {
  uint64_t tick = 0;
  uint64_t hash = 0;
  planet::RunnerAnchor anchor{};
  cliff_flight::RunnerState state{};
  CreatureFrame pose{};
};
struct RunnerReplay {
  uint64_t skeletonHash = 0;
  std::vector<RunnerReplaySample> samples;

  void clear() {
    skeletonHash = runnerDef().hash();
    samples.clear();
  }
  void record(const cliff_flight::RunnerState &state,
              const planet::RunnerAnchor &anchor, uint64_t tick,
              uint32_t chartEpoch) {
    if (!skeletonHash)
      skeletonHash = runnerDef().hash();
    const CreatureFrame *previous =
        samples.empty() ? nullptr : &samples.back().pose;
    CreatureFrame pose = fromRunner(state, anchor, previous);
    pose.tick = tick;
    pose.chartEpoch = chartEpoch;
    samples.push_back({tick, frameHash(pose), anchor, state, pose});
  }
  bool empty() const { return samples.empty(); }
  size_t size() const { return samples.size(); }
  const RunnerReplaySample &at(size_t index) const {
    return samples[std::min(index, samples.size() - 1)];
  }
  bool verifyAt(size_t index) const {
    if (index >= samples.size() || skeletonHash != runnerDef().hash())
      return false;
    const auto &sample = samples[index];
    const CreatureFrame *previous =
        index ? &samples[index - 1].pose : nullptr;
    CreatureFrame rebuilt = fromRunner(sample.state, sample.anchor, previous);
    rebuilt.tick = sample.pose.tick;
    rebuilt.chartEpoch = sample.pose.chartEpoch;
    return frameHash(rebuilt) == sample.hash;
  }
};
} // namespace creature
