#pragma once

#include "common.hpp"
#include <cstdint>
#include <functional>

namespace human_char {

// Tangent-frame metres. At yaw zero +X is character-left, +Y up and +Z forward.
// Position is between the soles of the 1.78 m standing rig.
struct HumanInput {
  float moveForward = 0.f, moveRight = 0.f;
  float lookYawDelta = 0.f, lookPitchDelta = 0.f; // radians, positive left/up
  bool sprint = false, walkToggle = false, crouch = false;
  bool jumpPressed = false, aimHeld = false;
  bool togglePerspectivePressed = false;
  bool interactPressed = false; // consumed by the world interaction controller
  bool reset = false;
};

enum class Perspective { ThirdPersonNear, ThirdPersonFar, FirstPerson };
enum class LocomotionMode { Grounded, Crouching, Airborne, Vaulting, Wading, Swimming, MountedBike };
enum class SurfaceKind { Soil, Rock, Sand, Mud, Grass, ShallowWater, DeepWater, Snow, Basalt, LeafLitter, Bark };

struct TerrainSample {
  float height = 0.f;
  V3 normal{0, 1, 0};
  float grip = 1.f, waterDepth = 0.f; // depth above the sampled bed, in metres
  SurfaceKind surface = SurfaceKind::Soil;
  float ceiling = 1e9f; // finite overhead soffit altitude under tunnels/overhangs
};
using TerrainQueryFn = std::function<TerrainSample(float x, float z)>;

struct FootIKSolution {
  V3 targetPos{}, poleHint{}; // sole position and knee bend direction in tangent-frame axes
  V3 groundNormal{0, 1, 0};
  float lockWeight = 0.f, stepHeight = 0.f;
  V3 knee{}, ankle{}; // solved joint positions including pelvis adjustment
};

struct AnimBlendState {
  float wIdle = 1.f, wWalk = 0.f, wJog = 0.f, wSprint = 0.f;
  float wCrouchIdle = 0.f, wCrouchWalk = 0.f;
  float wTurnLeft = 0.f, wTurnRight = 0.f;
  float wAir = 0.f, wSwimTread = 0.f, wSwimForward = 0.f, wBikeRide = 0.f;
  float wJumpStart = 0.f, wJumpLand = 0.f;
  float takeoffPhase = 1.f, landingPhase = 1.f;
  float stridePhase = 0.f, strideSpeed = 0.f;
  float leanForward = 0.f, leanBank = 0.f;
  float headAimYaw = 0.f, headAimPitch = 0.f;
  float pelvisDrop = 0.f;
  FootIKSolution leftFoot, rightFoot;
};

struct HumanAudioTelemetry {
  float speed = 0.f, waterDepth = 0.f, breathIntensity = 0.f;
  float landImpact = 0.f, stepPulseL = 0.f, stepPulseR = 0.f, swimStrokePulse = 0.f;
  SurfaceKind surface = SurfaceKind::Soil;
  LocomotionMode mode = LocomotionMode::Grounded;
  // Audio callbacks can span several physics frames. Counters preserve missed edges.
  std::uint32_t stepSequenceL = 0, stepSequenceR = 0, landSequence = 0, strokeSequence = 0;
  float lastLandImpact = 0.f;
  float footDistance[2]{}, footPan[2]{-.42f, .42f};
};

} // namespace human_char
