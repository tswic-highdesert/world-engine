#pragma once
#include "flight_contact.hpp"
#include "landscape.hpp"
#include <array>
#include <cmath>
#include <cstdint>

// Shared physical state, anatomical rig constants, and environment helpers
// for the Cliff Runner locomotion, climbing, and aerodynamic flight engine.
// One metre in this model is one metre in the Brackwater coast renderer.
namespace cliff_flight {

constexpr float pi = 3.14159265f;
constexpr float dt = 1.f / 120.f;
constexpr float sea = outcrop_terrain::seaLevel;

inline float length(V3 v) { return std::sqrt(dot(v, v)); }
inline float ease(float x) { return outcrop_terrain::smooth(x); }
inline float clampUnit(float x) { return std::clamp(x, -1.f, 1.f); }
inline V3 lerp(V3 a, V3 b, float t) { return a + (b - a) * t; }

inline V3 safeUnit(V3 v, V3 fallback = {0, 1, 0}) {
  float d = dot(v, v);
  return d > 1e-10f ? v * (1.f / std::sqrt(d)) : fallback;
}

inline V3 rotateAroundAxis(V3 v, V3 axis, float angle) {
  float c = std::cos(angle), s = std::sin(angle);
  return v * c + cross(axis, v) * s + axis * (dot(axis, v) * (1.f - c));
}

// Orthonormal body-to-world frame: right (+X), up (+Y), forward (-Z in rest).
// Note: flight-body.bin faces -Z, with +X right and +Y up.
// So local point (lx, ly, lz) maps to world:
//   pos + right * lx + up * ly - forward * lz
struct BodyFrame {
  V3 right{1, 0, 0};
  V3 up{0, 1, 0};
  V3 forward{0, 0, -1};

  V3 toWorldDir(V3 local) const {
    return right * local.x + up * local.y - forward * local.z;
  }
  V3 toWorldPoint(V3 origin, V3 local) const {
    return origin + toWorldDir(local);
  }
  V3 toLocalDir(V3 worldDir) const {
    return {dot(worldDir, right), dot(worldDir, up), -dot(worldDir, forward)};
  }
  V3 toLocalPoint(V3 origin, V3 worldPt) const {
    return toLocalDir(worldPt - origin);
  }
  void orthonormalize() {
    forward = safeUnit(forward, {0, 0, -1});
    right = safeUnit(cross(forward, up), {1, 0, 0});
    up = safeUnit(cross(right, forward), {0, 1, 0});
  }
  static BodyFrame fromYawPitchBank(float yaw, float pitch, float bank) {
    // Matches legacy shader order:
    //   1. p.xy = turn(-bank) * p.xy
    //   2. p.yz = turn(pitch) * p.yz
    //   3. p.xz = turn(yaw)   * p.xz
    // where turn(a) = mat2(cos, sin, -sin, cos) applied to column vector:
    //   (x', y') = (x*c - y*s, x*s + y*c)
    auto apply = [&](V3 p) {
      float cb = std::cos(-bank), sb = std::sin(-bank);
      p = {p.x * cb - p.y * sb, p.x * sb + p.y * cb, p.z};
      float cp = std::cos(pitch), sp = std::sin(pitch);
      p = {p.x, p.y * cp - p.z * sp, p.y * sp + p.z * cp};
      float cy = std::cos(yaw), sy = std::sin(yaw);
      p = {p.x * cy - p.z * sy, p.y, p.x * sy + p.z * cy};
      return p;
    };
    BodyFrame f;
    f.right = safeUnit(apply({1, 0, 0}), {1, 0, 0});
    f.up = safeUnit(apply({0, 1, 0}), {0, 1, 0});
    f.forward = safeUnit(apply({0, 0, -1}), {0, 0, -1});
    f.orthonormalize();
    return f;
  }
};

struct Perch {
  V3 center;
  float radius;
};

// The Brackwater coast is the world these routines know. A host that sets
// `floor` supplies the standing surface instead, in its own local metres with
// +Y up, and the two stumps of the coast are absent. A host keeps its heights
// above `sea`: locomotion reads ground at the tide line as open water.
struct TerrainHost {
  float (*floor)(const void *world, float x, float z) = nullptr;
  const void *world = nullptr;
};
inline TerrainHost terrainHost;

inline Perch perch(int i) {
  if (terrainHost.floor)
    return {{1e9f, -1e9f, 1e9f}, 0.f};
  float z = outcrop_terrain::nearShore(-26.f) + 11.f;
  return {{-26.f, sea + (i ? 7.f : 22.f), z - (i ? 60.f : 0.f)}, 2.25f};
}

inline float floorAt(V3 p) {
  if (terrainHost.floor)
    return terrainHost.floor(terrainHost.world, p.x, p.z);
  return std::max(sea, outcrop_terrain::meadowGround(p.x, p.z));
}

// Westerly air splits around the island stump. Windward face lifts upward;
// leeward wake drops and eddies.
inline V3 windAt(V3 p, float time, float strength) {
  auto island = perch(1).center;
  float x = p.x - island.x, z = p.z - island.z;
  auto plume = [](float px, float py, float pz) {
    return std::exp(-px * px - py * py - pz * pz);
  };
  float rising = plume((x + 5) / 5, (p.y - island.y - 3) / 12, z / 14);
  float wake = plume((x - 6) / 8, (p.y - island.y - 2) / 9, z / 12);
  float exposure = .25f + .75f * ease((perch(0).center.z - p.z + 3) / 37);
  float ripple = std::sin(.51f * time - p.x * .19f + p.z * .14f);
  return V3{exposure * (2.25f + .55f * ripple) - wake * .8f,
            3.65f * rising - wake * (1.15f + .7f * ripple) +
                exposure * .24f * ripple,
            exposure * (.24f + .38f * std::sin(.83f * time + p.z * .19f))} *
         strength;
}

struct Input {
  float bank = 0, pitch = 0;
  bool beat = false, flare = false;
  // Interactive camera-relative steering & movement modifiers (default off so
  // scripted demos and unit tests retain exact body-relative semantics).
  bool cameraRelative = false;
  float cameraYaw = 0.f; // Chase-camera world yaw (radians, matching RunnerState::yaw)
  bool walkMod = false;  // Gentle stalking walk on keyboard (Ctrl / Alt)
  bool sprintMod = false;// Extra agility / full gallop urge
  bool hop = false;      // Explicit terrestrial pounce-hop / directional wall-leap
};

enum class Contact { Shelf, Bark, Ground, Air, Water, Boundary };

enum class SurfaceKind : uint8_t {
  None = 0,
  Ground = 1,
  Shelf = 2,
  Bark = 3,
  Rock = 4,
  Water = 5
};

// Measured anatomical rest-pose landmarks from the Tripo v3 Cliff Runner
// (flight-body.bin, metres, local space: +X right, +Y up, -Z forward).
// Indices: 0 = FL, 1 = FR, 2 = HL, 3 = HR.
struct RestRig {
  static constexpr std::array<V3, 4> root{{
      {-0.035f,  0.003f, -0.080f}, // FL shoulder
      { 0.035f,  0.003f, -0.080f}, // FR shoulder
      {-0.040f, -0.005f,  0.109f}, // HL hip
      { 0.040f, -0.005f,  0.109f}, // HR hip
  }};
  static constexpr std::array<V3, 4> mid{{
      {-0.036f, -0.075f, -0.079f}, // FL elbow (bends aft)
      { 0.036f, -0.075f, -0.079f}, // FR elbow (bends aft)
      {-0.038f, -0.069f,  0.130f}, // HL hock (bends aft)
      { 0.038f, -0.069f,  0.130f}, // HR hock (bends aft)
  }};
  static constexpr std::array<V3, 4> end{{
      {-0.037f, -0.154f, -0.125f}, // FL forepaw
      { 0.037f, -0.154f, -0.125f}, // FR forepaw
      {-0.051f, -0.153f,  0.098f}, // HL hindpaw
      { 0.051f, -0.153f,  0.098f}, // HR hindpaw
  }};
  // Preferred pole direction in local space for 2-bone IK bend plane:
  // Forelimbs bend elbows backward & slightly outward;
  // Hindlimbs bend hocks backward & slightly outward (matching standing quadruped anatomy).
  static constexpr std::array<V3, 4> pole{{
      {-0.28f,  0.06f,  0.96f}, // FL elbow pole (+Z aft, -X out)
      { 0.28f,  0.06f,  0.96f}, // FR elbow pole (+Z aft, +X out)
      {-0.32f,  0.08f,  0.94f}, // HL hock pole (+Z aft, -X out)
      { 0.32f,  0.08f,  0.94f}, // HR hock pole (+Z aft, +X out)
  }};
  static constexpr float nominalHeight = 0.160f;

  // The chains the skin hangs on, measured on the sculpt. The solver above
  // keeps its own shorter chain to the sole. The foreleg below the chest is
  // one straight forearm, so its joint is the elbow at the belly line and its
  // root the point of the shoulder inside the chest. The hind leg has three
  // bones: the thigh runs forward to the stifle at the front of the haunch,
  // the shank back to the hock, and the foot bone down to the ankle.
  // poseLimb() in flight_shader.hpp carries the same numbers.
  static constexpr std::array<V3, 4> skinRoot{{
      {-0.034f,  0.045f, -0.100f}, // FL point of the shoulder
      { 0.034f,  0.045f, -0.100f}, // FR point of the shoulder
      {-0.040f,  0.040f,  0.130f}, // HL hip
      { 0.040f,  0.040f,  0.130f}, // HR hip
  }};
  static constexpr std::array<V3, 4> skinMid{{
      {-0.0369f, -0.0099f, -0.0681f}, // FL elbow
      { 0.0369f, -0.0099f, -0.0681f}, // FR elbow
      {-0.0385f, -0.0779f,  0.1413f}, // HL hock
      { 0.0385f, -0.0779f,  0.1413f}, // HR hock
  }};
  static constexpr std::array<V3, 4> skinEnd{{
      {-0.030f, -0.135f, -0.092f}, // FL wrist
      { 0.030f, -0.135f, -0.092f}, // FR wrist
      {-0.044f, -0.136f,  0.122f}, // HL ankle
      { 0.044f, -0.136f,  0.122f}, // HR ankle
  }};
  static constexpr std::array<V3, 2> skinKnee{{
      {-0.045f, -0.022f, 0.078f}, // HL stifle
      { 0.045f, -0.022f, 0.078f}, // HR stifle
  }};
};

struct LimbState {
  V3 worldGrip{};        // Current world-space paw position (pinned while planted)
  V3 gripNormal{0, 1, 0};// World surface normal at grip
  V3 swingStart{};       // World start of current swing arc
  V3 swingTarget{};      // World destination of current swing arc
  V3 swingNormal{0, 1, 0};
  float swingT = 1.f;    // 0..1 progress while swinging; 1 when planted
  float swingDuration = 0.16f;
  float swingLift = 0.06f;
  float gripStrength = 1.f; // 0 in air, ramps to 1 on grab
  float load = 0.25f;    // Normalized weight/pull carried by this limb
  bool planted = true;
  SurfaceKind surface = SurfaceKind::Shelf;

  // Solved body-local 2-bone IK joints (uploaded directly to vertex shader)
  V3 localRoot{};
  V3 localMid{};
  V3 localEnd{};
  V3 localNormal{0, 1, 0};
};

// The audible covering can differ from the collision surface beneath it.
enum class PawCover : uint8_t { Bare, Mud, Scree, Splash, Snow, Basalt, LeafLitter };

// Discrete paw contact / takeoff / catch event emitted for audio & VFX.
struct PawEvent {
  uint32_t seq = 0;      // Monotonic counter; increments on every new contact
  int limb = 0;          // 0=FL, 1=FR, 2=HL, 3=HR
  V3 worldPos{};
  V3 worldNormal{0, 1, 0};
  float impulse = 0.f;   // 0..1 strength
  SurfaceKind surface = SurfaceKind::Ground;
  bool isRelease = false;// true on vigorous bark push-off / launch kick
  PawCover cover = PawCover::Bare;
};

// Spine, head, ear, and wing articulation targets uploaded to poseRunner().
struct RigPose {
  // Spine deformation: x = lateral S-bend (-1..1), y = dorsal arch/hollow,
  // z = chest-vs-pelvis roll twist
  V3 spine{0, 0, 0};
  // Head look-at in local space: x = yaw, y = pitch, z = roll stabilization
  V3 head{0, 0, 0};
  // Independent ear articulation: x = left ear swivel/alert, y = right ear,
  // z = slipstream layback (0..1)
  V3 ears{0, 0, 0};
  // Wing articulation: x = diveSweep (0..1), y = aeroelastic load flex,
  // z = stall buffet flutter amplitude (0..1)
  V3 wingAero{0, 0, 0};
  // The coat shaken dry: x = how hard (0..1), y = the phase of the twist that
  // runs down the spine, z = how far the folded wings lift and ruffle (0..1)
  V3 life{0, 0, 0};
  // Trim of each wing tip against the air it meets: x = left, y = right (-1..1)
  V3 trim{0, 0, 0};
  // Tail: x = swish to the right, y = lift, z = curl of the tip (-1..1)
  V3 tail{0, 0, 0};
  // 4-station flexible whip-chain tail angles (radians at t = 0.25, 0.50, 0.75, 1.0):
  // yaw > 0 bends right (+X), pitch > 0 lifts dorsally (+Y).
  std::array<float, 4> tailYaw{0.f, 0.f, 0.f, 0.f};
  std::array<float, 4> tailPitch{0.f, 0.f, 0.f, 0.f};
  // Leaf-vane axial roll twist (radians) and slipstream wake flutter (0..1)
  float tailRoll = 0.f;
  float tailFlutter = 0.f;
  // Facial & body aliveness: x = eyelid blink (0..1), y = exertion breathing
  // intensity (0..1), z = landing squash/chest dip (0..1)
  V3 expression{0, 0, 0};
  // Climbing tail & balance flare: x = climbing gravity hang (0..1),
  // y = tail wall clearance push (0..1), z = wing balance micro-flare (0..1)
  V3 climbTail{0, 0, 0};
  // Wall-normal wing fold-back (0..1) so braking wings sweep clear of trunks/cliffs
  float wallFoldBack = 0.f;
};

// Complete runtime state of the Cliff Runner.
struct RunnerState {
  // Core spatial state
  V3 pos{}, velocity{}, eye{}, look{}, air{};
  BodyFrame frame{};     // Physical 3D torso orientation (used for rendering!)
  float yaw = 0, bank = 0, pitch = 0, rollRate = 0, pitchRate = 0;
  float phase = 0, effort = 0, stroke = 0;
  float load = 0, speed = 0, spread = 0, braking = 0, climbPhase = 0;
  float gustRoll = 0, wingSweep = 0, groundEffect = 0, skimSpray = 0;
  float releaseTime = 0, lastCatch = 0, separation = 0;

  static constexpr float coilTime = .10f;
  float coil = 0, impact = 0, bodyPitch = 0, bodyPitchRate = 0, bodyYaw = 0;
  float wingTrim = 0, tailTurn = 0, lensSpeed = 0, climbing = 0;
  float groundSpeed = 0, gaitBlend = 0; // 0=idle, 0.33=walk, 0.66=trot, 1=gallop
  float catchStage = 0;  // 0..1 progress from forepaw grab -> hindfoot lock
  float cameraRoll = 0;  // Subtle horizon bank in flight (radians)
  float cameraShake = 0; // Decaying impact / high-G micro-impulse
  float orbitYaw = 0, orbitPitch = 0, cameraZoom = 1.f;
  float orbitIdle = 0.f; // Seconds since last manual orbit input (for soft ground auto-align)
  bool orbiting = false;
  V3 cameraCarry{};

  // Agile running, pounce-hop, climbing & living creature telemetry
  bool hopping = false;     // Terrestrial hop / wall-leap with wings folded
  float hopTime = 0.f;      // Elapsed seconds in current hop
  float coyoteTimer = 0.f;  // Grace period after stepping off a ledge (seconds)
  float jumpBuffer = 0.f;   // Buffered Space press prior to touchdown (seconds)
  float skidAmount = 0.f;   // 0..1 hard braking / sharp-turn skid intensity
  float exertion = 0.f;     // 0..1 metabolic effort (drives breathing & soft pant)
  float blink = 0.f;        // 0..1 eyelid closure
  float wetLevel = 0.f;     // 0..1 coat wetness from swimming / rain
  float climbSlide = 0.f;   // 0..1 claw bite/drag intensity on rock & bark
  float seaLevel = sea;     // Active local water elevation (-1e9f when dry on planet)
  uint32_t vocalSeq = 0;    // Monotonic trigger for subtle breath / chirp foley
  uint8_t vocalKind = 0;    // 1=launch/hop, 2=catch, 3=curious chitter, 4=land, 5=shake, 6=bio-sonar chirp
  bool hasObstacles = false;// True when 3D cliff/tree/prop ContactMesh is active
  float nightAdapt = 0.f;   // 0..1 biological rhodopsin/tapetum dark adaptation
  float echoPing = 0.f;     // 0..1 active Pinna-Pulse ear-prick & echolocation reflex

  void emitVocal(uint8_t kind) {
    vocalKind = kind;
    ++vocalSeq;
  }

  // Perch / contact tracking
  int tree = 0, cameraDetour = 0;
  V3 gripNormal{0, 1, 0};
  V3 surfaceUp{0, 1, 0};
  bool beatHeld = false, flapping = false, mantling = false;
  Contact contact = Contact::Shelf;
  SurfaceKind surfaceKind = SurfaceKind::Shelf;

  // Landing anticipation (ears & eyes lock on before paws hit)
  V3 landingTarget{};
  float landingAnticipation = 0.f;

  // Articulated physical limbs & procedural rig pose
  std::array<LimbState, 4> limbs{};
  RigPose rig{};
  PawEvent lastPawEvent{};
  // Ring buffer of recent paw events so 60Hz audio/VFX never misses a 120Hz step
  static constexpr int maxEvents = 8;
  std::array<PawEvent, maxEvents> pawEvents{};
  uint32_t pawEventCount = 0;

  // World-space wingtip positions (for air-ribbon trails & water skim spray)
  V3 wingTipL{}, wingTipR{};

  V3 forward() const { return {std::sin(yaw), 0, -std::cos(yaw)}; }
  V3 right() const { return {std::cos(yaw), 0, std::sin(yaw)}; }

  void emitPawEvent(int limbIdx, V3 p, V3 n, float imp, SurfaceKind surf,
                    bool release = false) {
    PawEvent ev;
    ev.seq = ++pawEventCount;
    ev.limb = limbIdx;
    ev.worldPos = p;
    ev.worldNormal = n;
    ev.impulse = std::clamp(imp, 0.f, 1.f);
    ev.surface = surf;
    ev.isRelease = release;
    lastPawEvent = ev;
    pawEvents[(ev.seq - 1) % maxEvents] = ev;
  }
};

} // namespace cliff_flight
