#pragma once
#include "common.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace planet {

// Biological nocturnal sensory system for the Cliff Runner:
// 1. Asymmetric rhodopsin dark adaptation & tapetum lucidum scotopic gain
//    (slow organic dilation into darkness, rapid photobleach dazzle in bright sun).
// 2. Pinna-Pulse acoustic echolocation using the animal's oversized veined ears:
//    periodic subtle bio-sonar chirps in deep darkness (or manual V trigger) that
//    send an expanding 3D wavefront tracing climbable cliff edges, ledges, and trees.
struct BioNightVision {
  enum class Mode : uint8_t { Auto = 0, ForcedOn = 1, Off = 2 };

  Mode mode = Mode::Auto;
  float adaptation = 0.f;       // 0..1 scotopic rod/tapetum adaptation
  float dazzle = 0.f;           // 0..1 momentary photobleach glare on sudden bright light
  float ambientDarkness = 0.f;  // 0..1 darkness from solar elevation + cave/canopy cover
  float pupilDilation = 0.f;    // 0..1 eye dilation & tapetum lucidum eyeshine
  float earPrick = 0.f;         // 0..1 active pinna-prick reflex during acoustic chirp

  // Expanding 3D acoustic echolocation wavefront (metres from pulseOrigin).
  float pulseRadius = -1.f;     // < 0 when inactive
  float pulseStrength = 0.f;    // 0..1 envelope
  float pulseAge = 0.f;         // seconds since last ping
  float pulseCooldown = 1.4f;   // seconds until next automatic dark ping
  uint32_t pulseSeq = 0;        // increments on every ping (drives audio + ear prick)
  bool pulseOriginValid = false;
  V3 pulseOriginFromEye{};      // updated each frame relative to current camera eye

  static constexpr float pulseSpeed = 44.f;     // m/s (artistically readable bio-sonar sweep)
  static constexpr float pulseMaxRange = 84.f;  // metres
  static constexpr float pulseDuration = 2.15f; // seconds

  const char *modeName() const {
    switch (mode) {
    case Mode::Auto:
      return "auto";
    case Mode::ForcedOn:
      return "on";
    case Mode::Off:
      return "off";
    }
    return "auto";
  }

  void cycleMode() {
    mode = mode == Mode::Auto     ? Mode::ForcedOn
           : mode == Mode::ForcedOn ? Mode::Off
                                    : Mode::Auto;
    if (mode == Mode::Off) {
      pulseRadius = -1.f;
      pulseStrength = 0.f;
    }
  }

  static float computeDarkness(float sunElevation, bool inCave,
                               float canopyCover = 0.f) {
    // Twilight begins around +0.11 rad (~6.3 deg above horizon) and reaches full
    // scotopic night below -0.09 rad (~5 deg below horizon).
    float t = std::clamp((.11f - sunElevation) / .20f, 0.f, 1.f);
    float night = t * t * (3.f - 2.f * t);
    float shelter = inCave ? .92f : std::clamp(canopyCover * .35f, 0.f, .35f);
    return std::clamp(std::max(night, shelter), 0.f, 1.f);
  }

  // Trigger a Pinna-Pulse acoustic echolocation sweep immediately.
  bool triggerPulse() {
    if (mode == Mode::Off)
      return false;
    pulseRadius = 0.15f;
    pulseAge = 0.f;
    pulseStrength = 1.f;
    earPrick = 1.f;
    pulseCooldown = 3.2f;
    ++pulseSeq;
    return true;
  }

  // Snap state cleanly for staged proof shots or teleports.
  void prime(float sunElevation, bool inCave, bool adaptedImmediately = true) {
    ambientDarkness = computeDarkness(sunElevation, inCave);
    float target = mode == Mode::Off      ? 0.f
                   : mode == Mode::ForcedOn ? 1.f
                                            : ambientDarkness;
    adaptation = adaptedImmediately ? target : 0.f;
    pupilDilation = adaptation;
    dazzle = 0.f;
    earPrick = 0.f;
    pulseRadius = -1.f;
    pulseStrength = 0.f;
    pulseAge = 0.f;
    pulseCooldown = adaptedImmediately ? 0.65f : 2.15f;
  }

  // Advance biological kinetics by dt seconds. Returns true if a new bio-sonar
  // pulse fired on this step.
  bool step(float dt, float sunElevation, bool inCave, float speed,
            bool climbing, float canopyCover = 0.f) {
    dt = std::clamp(dt, 0.f, .1f);
    ambientDarkness = computeDarkness(sunElevation, inCave, canopyCover);
    float target = mode == Mode::Off      ? 0.f
                   : mode == Mode::ForcedOn ? 1.f
                                            : ambientDarkness;

    // Asymmetric mammalian visual adaptation:
    // - Rhodopsin dark adaptation: organic ~3.4 s time constant (tau ~ 1.65 s).
    // - Bright-light photobleach: rapid ~0.45 s constriction + momentary dazzle.
    if (target > adaptation) {
      float tau = mode == Mode::ForcedOn ? .75f : 1.55f;
      adaptation += (target - adaptation) * (1.f - std::exp(-dt / tau));
    } else {
      float drop = adaptation - target;
      if (drop > .28f && mode == Mode::Auto)
        dazzle = std::max(dazzle, std::min(1.f, (drop - .22f) * 1.15f));
      float tau = .32f;
      adaptation += (target - adaptation) * (1.f - std::exp(-dt / tau));
    }
    adaptation = std::clamp(adaptation, 0.f, 1.f);
    dazzle *= std::exp(-dt * 2.4f);
    if (dazzle < 1e-4f)
      dazzle = 0.f;

    // Pupil dilates slightly faster than chemical rhodopsin regeneration.
    float pupilTarget = std::clamp(adaptation * 1.15f, 0.f, 1.f);
    pupilDilation +=
        (pupilTarget - pupilDilation) * (1.f - std::exp(-dt * 3.8f));
    earPrick *= std::exp(-dt * 4.5f);
    if (earPrick < 1e-4f)
      earPrick = 0.f;

    bool fired = false;
    // Automatic subtle acoustic echolocation when adapted to deep darkness and
    // navigating (flying, climbing, or moving across cliffs/forest).
    if (mode != Mode::Off && adaptation > .48f) {
      float cadence = climbing ? 2.6f : (speed > 4.f ? 3.1f : 4.6f);
      pulseCooldown -= dt * (speed > .4f || climbing ? 1.f : .55f);
      if (pulseCooldown <= 0.f) {
        triggerPulse();
        pulseCooldown = cadence;
        fired = true;
      }
    } else {
      pulseCooldown = std::min(pulseCooldown, 1.1f);
    }

    if (pulseRadius >= 0.f) {
      pulseAge += dt;
      pulseRadius += pulseSpeed * dt;
      float fadeIn = std::clamp(pulseAge / .08f, 0.f, 1.f);
      float fadeOut =
          1.f - std::clamp((pulseAge - .65f) / (pulseDuration - .65f), 0.f, 1.f);
      float rangeFade =
          1.f - std::clamp((pulseRadius - pulseMaxRange * .72f) /
                               (pulseMaxRange * .28f),
                           0.f, 1.f);
      pulseStrength = fadeIn * fadeOut * fadeOut * rangeFade;
      if (pulseAge >= pulseDuration || pulseRadius > pulseMaxRange) {
        pulseRadius = -1.f;
        pulseStrength = 0.f;
      }
    }
    return fired;
  }
};

// GPU uniforms passed from PlanetScene to PostPipeline::finish().
struct NightVisionRender {
  float adaptation = 0.f;       // 0..1 scotopic vision intensity
  float dazzle = 0.f;           // 0..1 photobleach golden glare
  float pulseRadius = -1.f;     // metres from pulseOriginFromEye (<0 inactive)
  float pulseStrength = 0.f;    // 0..1 acoustic wavefront intensity
  V3 pulseOriginFromEye{};      // runner head position minus camera eye (world axes)
  V3 planetUp{0, 1, 0};         // local up vector at camera for sky/cliff orientation
};

} // namespace planet
