#pragma once

#include "scout_types.hpp"
#include "living_world_audio.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if !defined(SCOUT_AUDIO_NO_SDL) && defined(__has_include)
#if __has_include(<SDL3/SDL.h>)
#define SCOUT_AUDIO_HAS_SDL3 1
#include <SDL3/SDL.h>
#include <iostream>
#endif
#endif

namespace orbital_scout {

// Procedural 48 kHz stereo DSP synthesizer for the orbital-to-atmospheric scout
// craft. Compiles and runs standalone without SDL; wrap with ScoutAudioDevice
// when SDL3 is available.
class ScoutAudioState {
  static constexpr float kTau = 6.28318530718f;

  // Lightweight one-pole difference bandpass (unconditionally stable).
  struct NoiseBand {
    float low = 0.f;
    float high = 0.f;

    float step(float white, float lowCoeff, float highCoeff) {
      low += lowCoeff * (white - low);
      high += highCoeff * (white - high);
      return high - low;
    }
  };

  // Clamped Chamberlin state-variable filter for resonant sweeps & crackles.
  struct StateVarFilter {
    float low = 0.f;
    float band = 0.f;

    float bandpass(float input, float hz, float damping) {
      const float clampedHz = std::clamp(hz, 20.f, 11000.f);
      const float f = std::min(1.1f, 2.f * std::sin(0.5f * kTau * clampedHz / float(sampleRate)));
      const float q = std::clamp(damping, 0.12f, 2.0f);
      low += f * band;
      const float high = input - low - q * band;
      band += f * high;
      if (!std::isfinite(low) || !std::isfinite(band)) {
        low = 0.f;
        band = 0.f;
      }
      return band * std::min(q, 1.0f);
    }
  };

  struct EarState {
    NoiseBand aeroLow, aeroMid, aeroHigh;
    NoiseBand plasmaWash, plasmaHiss;
    NoiseBand engineRoar, afterburner, retroHiss;
    NoiseBand rcsHiss, avionicsAir;
    NoiseBand vtolWash;
    StateVarFilter shockFilter, crackleFilter;
    float crackleEnv = 0.f;
    float crackleHz = 3400.f;
    float cracklePop = 0.f;
  };

  struct OneShot {
    float timer = 0.f;
    float duration = 0.f;
    float gain = 0.f;
    float phaseA = 0.f;
    float phaseB = 0.f;
    float direction = 1.f; // +1 deploy/open, -1 stow/close
    bool active = false;
    NoiseBand noise;
  };

  std::array<EarState, 2> ears_{};
  std::uint32_t rng_ = 0x51a7c309u;

  // Smoothed continuous telemetry parameters.
  float airDensity_ = 0.f;
  float dynPressure_ = 0.f;
  float alphaAbs_ = 0.f;
  float betaPan_ = 0.f;
  float mach_ = 0.f;
  float aeroBuffet_ = 0.f;
  float reentryHeat_ = 0.f;
  float hullTemp_ = 0.f;
  float mainThrottle_ = 0.f;
  float boost_ = 0.f;
  float retroThrottle_ = 0.f;
  float vtolLevel_ = 0.f;
  float rcsLevel_ = 0.f;
  float rcsPan_ = 0.f;
  float dockedFactor_ = 1.f;
  float speedNorm_ = 0.f;

  // Continuous oscillator phases.
  float reactorPhase_ = 0.f;
  float reactorLfoPhase_ = 0.f;
  float turbinePhase_ = 0.f;
  float avionicsPhase_ = 0.f;
  float engineGrowlPhase_ = 0.f;
  float vtolPhaseA_ = 0.f;
  float vtolPhaseB_ = 0.f;
  float buffetLfoPhase_ = 0.f;
  float shockPhase_ = 0.f;
  float rcsValveEnv_ = 0.f;
  float prevRcsTarget_ = 0.f;
  float prevMach_ = 0.f;
  float boomEnv_ = 0.f;
  float boomPhase_ = 0.f;
  float boostIgniteEnv_ = 0.f;
  bool prevBoostActive_ = false;
  float thermalCreakEnv_ = 0.f;
  float thermalCreakPhase_ = 0.f;
  float prevHullTemp_ = 0.f;

  // Discrete mechanical / scanner one-shots.
  std::uint32_t lastSFoilSeq_ = 0;
  std::uint32_t lastGearSeq_ = 0;
  std::uint32_t lastUndockSeq_ = 0;
  std::uint32_t lastTouchdownSeq_ = 0;
  std::uint32_t lastScanSeq_ = 0;

  OneShot sFoilShot_{};
  OneShot gearShot_{};
  OneShot undockShot_{};
  bool sampledClamp_ = false;
  OneShot touchdownShot_{};
  OneShot scanShot_{};

  static float sanitize(float v, float lo, float hi) {
    return std::isfinite(v) ? std::clamp(v, lo, hi) : 0.f;
  }

  float nextRandom01() {
    rng_ ^= rng_ << 13;
    rng_ ^= rng_ >> 17;
    rng_ ^= rng_ << 5;
    return float(rng_ >> 8) * (1.f / 16777216.f);
  }

  float nextNoise() { return 2.f * nextRandom01() - 1.f; }

  static float advanceOsc(float &phase, float hz) {
    phase += (kTau / float(sampleRate)) * hz;
    if (phase >= kTau)
      phase -= kTau * std::floor(phase / kTau);
    return std::sin(phase);
  }

  static void startOneShot(OneShot &s, float duration, float gain, float direction = 1.f) {
    s.timer = 0.f;
    s.duration = duration;
    s.gain = gain;
    s.phaseA = 0.f;
    s.phaseB = 0.f;
    s.direction = direction;
    s.active = true;
  }

  void mixOneShots(float &outL, float &outR, float dt, float sharedNoise) {
    // 1. S-Foil hydraulic/servo whirr + mechanical lock clunk (~0.90 s).
    if (sFoilShot_.active) {
      const float t = sFoilShot_.timer;
      const float u = std::clamp(t / sFoilShot_.duration, 0.f, 1.f);
      float sample = 0.f;
      if (t < 0.72f) {
        const float su = t / 0.72f;
        const float env = std::sin(std::clamp(su, 0.f, 1.f) * 3.14159265f);
        const float hz = sFoilShot_.direction > 0.f ? (250.f + 290.f * su) : (510.f - 260.f * su);
        const float servo = 0.55f * advanceOsc(sFoilShot_.phaseA, hz) +
                            0.25f * advanceOsc(sFoilShot_.phaseB, hz * 2.02f);
        const float hyd = sFoilShot_.noise.step(sharedNoise, 0.14f, 0.44f);
        sample += sFoilShot_.gain * env * (0.24f * servo + 0.22f * hyd);
      } else {
        const float ct = t - 0.72f;
        const float clunkEnv = std::exp(-ct * 26.f);
        const float ringEnv = std::exp(-ct * 44.f);
        const float thump = advanceOsc(sFoilShot_.phaseA, 92.f + 45.f * clunkEnv);
        const float latch = advanceOsc(sFoilShot_.phaseB, 1180.f);
        const float snap = sFoilShot_.noise.step(sharedNoise, 0.08f, 0.55f);
        sample += sFoilShot_.gain * (0.42f * clunkEnv * thump + 0.16f * ringEnv * latch +
                                     0.24f * ringEnv * snap);
      }
      // Subtle stereo sweep outward/inward as wings lock.
      const float pan = 0.18f * std::sin(u * kTau) * sFoilShot_.direction;
      outL += sample * (1.f - pan);
      outR += sample * (1.f + pan);
      sFoilShot_.timer += dt;
      if (sFoilShot_.timer >= sFoilShot_.duration)
        sFoilShot_.active = false;
    }

    // 2. Landing gear heavy strut actuator + latch thud (~0.70 s).
    if (gearShot_.active) {
      const float t = gearShot_.timer;
      float sample = 0.f;
      if (t < 0.54f) {
        const float gu = t / 0.54f;
        const float env = std::sin(std::clamp(gu, 0.f, 1.f) * 3.14159265f);
        const float hz = gearShot_.direction > 0.f ? (145.f + 85.f * gu) : (225.f - 80.f * gu);
        const float motor = 0.65f * advanceOsc(gearShot_.phaseA, hz) +
                            0.25f * advanceOsc(gearShot_.phaseB, hz * 1.5f);
        const float pneu = gearShot_.noise.step(sharedNoise, 0.09f, 0.36f);
        sample += gearShot_.gain * env * (0.28f * motor + 0.24f * pneu);
      } else {
        const float ct = t - 0.54f;
        const float thudEnv = std::exp(-ct * 22.f);
        const float clackEnv = std::exp(-ct * 50.f);
        const float thud = advanceOsc(gearShot_.phaseA, 68.f + 32.f * thudEnv);
        const float clack = advanceOsc(gearShot_.phaseB, 640.f);
        const float grit = gearShot_.noise.step(sharedNoise, 0.05f, 0.38f);
        sample += gearShot_.gain * (0.48f * thudEnv * thud + 0.18f * clackEnv * clack +
                                    0.22f * clackEnv * grit);
      }
      outL += sample;
      outR += sample;
      gearShot_.timer += dt;
      if (gearShot_.timer >= gearShot_.duration)
        gearShot_.active = false;
    }

    // 3. Undock magnetic clamp release clank + bay depressurization hiss (~0.80 s).
    if (undockShot_.active) {
      const float t = undockShot_.timer;
      float sample = 0.f;
      if (t < 0.26f && !sampledClamp_) {
        const float clankEnv = std::exp(-t * 24.f);
        const float metalEnv = std::exp(-t * 36.f);
        const float body = advanceOsc(undockShot_.phaseA, 132.f + 58.f * clankEnv);
        const float ring = 0.6f * advanceOsc(undockShot_.phaseB, 590.f) +
                           0.4f * std::sin(2.24f * undockShot_.phaseB);
        sample += undockShot_.gain * (0.44f * clankEnv * body + 0.22f * metalEnv * ring);
      }
      if (t >= 0.06f) {
        const float ht = t - 0.06f;
        const float hissEnv = std::min(ht / 0.05f, 1.f) * std::exp(-ht * 4.4f);
        const float sweep = std::exp(-ht * 2.8f);
        const float hiss = undockShot_.noise.step(sharedNoise, 0.04f + 0.10f * sweep,
                                                  0.24f + 0.42f * sweep);
        sample += undockShot_.gain * 0.62f * hissEnv * hiss;
      }
      outL += sample * 0.96f;
      outR += sample * 1.04f;
      undockShot_.timer += dt;
      if (undockShot_.timer >= undockShot_.duration)
        undockShot_.active = false;
    }

    // 4. Touchdown oleo suspension thump (~0.45 s, scaled by touchdownImpulse).
    if (touchdownShot_.active) {
      const float t = touchdownShot_.timer;
      const float subEnv = std::exp(-t * 11.5f);
      const float rattleEnv = std::exp(-t * 28.f);
      const float sub = advanceOsc(touchdownShot_.phaseA, 42.f + 46.f * subEnv);
      const float chassis = advanceOsc(touchdownShot_.phaseB, 310.f + 120.f * rattleEnv);
      const float damper = touchdownShot_.noise.step(sharedNoise, 0.02f, 0.19f);
      const float sample = touchdownShot_.gain *
                           (0.62f * subEnv * sub + 0.14f * rattleEnv * chassis +
                            0.28f * subEnv * damper);
      outL += sample;
      outR += sample;
      touchdownShot_.timer += dt;
      if (touchdownShot_.timer >= touchdownShot_.duration)
        touchdownShot_.active = false;
    }

    // 5. Survey radar ping sweep + harmonic shimmer (~1.40 s).
    if (scanShot_.active) {
      const float t = scanShot_.timer;
      float pingL = 0.f;
      float pingR = 0.f;
      if (t < 0.30f) {
        const float pu = t / 0.30f;
        const float env = std::min(pu / 0.08f, 1.f) * std::exp(-pu * 4.2f);
        const float hz = 520.f + 780.f * pu * pu;
        const float chirp = 0.68f * advanceOsc(scanShot_.phaseA, hz) +
                            0.32f * std::sin(1.5f * scanShot_.phaseA);
        pingL += 0.34f * env * chirp;
        pingR += 0.34f * env * chirp;
      }
      if (t >= 0.10f) {
        const float st = t - 0.10f;
        const float env = std::min(st / 0.08f, 1.f) * std::exp(-st * 2.5f);
        const float shimmerBase = advanceOsc(scanShot_.phaseB, 640.f);
        const float chorus = 0.55f + 0.45f * std::sin(st * kTau * 5.2f);
        const float fifth = std::sin(1.5f * scanShot_.phaseB + 0.35f * st);
        const float octave = std::sin(2.0f * scanShot_.phaseB - 0.50f * st);
        const float air = scanShot_.noise.step(sharedNoise, 0.16f, 0.46f);
        pingL += env * (0.14f * shimmerBase + 0.10f * fifth * chorus + 0.07f * octave +
                        0.05f * air);
        pingR += env * (0.14f * shimmerBase + 0.10f * fifth * (1.1f - chorus) +
                        0.07f * std::cos(2.0f * scanShot_.phaseB) + 0.05f * air);
      }
      outL += scanShot_.gain * pingL;
      outR += scanShot_.gain * pingR;
      scanShot_.timer += dt;
      if (scanShot_.timer >= scanShot_.duration)
        scanShot_.active = false;
    }
  }

public:
  static constexpr int sampleRate = 48000;
  static constexpr int channels = 2;

  void reset() { *this = ScoutAudioState{}; }

  void synthesize(float *interleavedStereo, int frameCount, const ScoutTelemetry &t,
                  const SurveyScanState &scan = SurveyScanState{}, living_audio::Mixer *samples = nullptr) {
    if (!interleavedStereo || frameCount <= 0)
      return;

    // Sanitize all telemetry channels up front so non-finite inputs never corrupt DSP state.
    const float targetAirDensity = sanitize(t.airDensity, 0.f, 1.25f);
    const float targetDynPress = sanitize(t.dynamicPressure, 0.f, 250.f);
    const float targetAlpha = sanitize(std::abs(t.alphaRad), 0.f, 1.6f);
    const float targetBeta = sanitize(t.betaRad, -1.2f, 1.2f);
    const float targetMach = sanitize(t.machNumber, 0.f, 25.f);
    const float targetBuffet = sanitize(t.aeroBuffet, 0.f, 1.5f);
    const float targetReentry = sanitize(t.reentryHeat, 0.f, 1.5f);
    const float targetHullTemp = sanitize(t.hullTemp, 0.f, 1.5f);
    const float targetMainThrottle = sanitize(t.mainThrottle, 0.f, 1.6f);
    const float targetBoost =
        t.boostActive ? 1.f : std::clamp((targetMainThrottle - 1.f) * 2.f, 0.f, 1.f);
    const float targetRetro = sanitize(t.retroThrottle, 0.f, 1.f);
    const float targetVtol =
        sanitize(t.vtolThrottle, 0.f, 1.f) * sanitize(t.vtolDeploy, 0.f, 1.f);
    const float rcsLinLen = std::sqrt(sanitize(t.rcsLinear.x, -2.f, 2.f) * sanitize(t.rcsLinear.x, -2.f, 2.f) +
                                      sanitize(t.rcsLinear.y, -2.f, 2.f) * sanitize(t.rcsLinear.y, -2.f, 2.f) +
                                      sanitize(t.rcsLinear.z, -2.f, 2.f) * sanitize(t.rcsLinear.z, -2.f, 2.f));
    const float rcsAngLen = std::sqrt(sanitize(t.rcsAngular.x, -2.f, 2.f) * sanitize(t.rcsAngular.x, -2.f, 2.f) +
                                      sanitize(t.rcsAngular.y, -2.f, 2.f) * sanitize(t.rcsAngular.y, -2.f, 2.f) +
                                      sanitize(t.rcsAngular.z, -2.f, 2.f) * sanitize(t.rcsAngular.z, -2.f, 2.f));
    const float targetRcs = std::clamp(rcsLinLen + 0.85f * rcsAngLen, 0.f, 1.5f);
    const float targetRcsPan = std::clamp(
        0.55f * sanitize(t.rcsLinear.x, -1.f, 1.f) + 0.35f * sanitize(t.rcsAngular.y, -1.f, 1.f) +
            0.25f * sanitize(t.rcsAngular.z, -1.f, 1.f),
        -0.85f, 0.85f);
    const float targetDocked = t.regime == FlightRegime::Docked ? 1.f : 0.f;
    const float targetSpeedNorm = std::clamp(sanitize(t.speed, 0.f, 1200.f) / 340.f, 0.f, 2.5f);

    // Trigger discrete mechanical & scanner one-shots from sequence counters.
    if (t.sFoilSeq != lastSFoilSeq_) {
      lastSFoilSeq_ = t.sFoilSeq;
      startOneShot(sFoilShot_, 0.90f, 0.55f, t.sFoilsTarget ? 1.f : -1.f);
    }
    if (t.gearSeq != lastGearSeq_) {
      lastGearSeq_ = t.gearSeq;
      startOneShot(gearShot_, 0.70f, 0.58f, t.gearTarget ? 1.f : -1.f);
    }
    if (t.undockSeq != lastUndockSeq_) {
      lastUndockSeq_ = t.undockSeq;
      // Keep the synthesized clank when the sampled voice is refused (cooldown
      // or a full pool) so an undock is never silent.
      sampledClamp_ = samples && samples->play(living_audio::Cue::Metal, 1.1f, .12f, .63f);
      startOneShot(undockShot_, 0.80f, 0.65f, 1.f);
    }
    if (t.touchdownSeq != lastTouchdownSeq_) {
      lastTouchdownSeq_ = t.touchdownSeq;
      const float imp = sanitize(t.touchdownImpulse, 0.f, 25000.f);
      const float gain = imp <= 2.5f ? std::clamp(0.28f + 0.55f * imp, 0.28f, 1.15f)
                                     : std::clamp(std::sqrt(imp / 1400.f), 0.35f, 1.25f);
      startOneShot(touchdownShot_, 0.45f, gain, 1.f);
    }
    if (scan.pulseSeq != lastScanSeq_) {
      lastScanSeq_ = scan.pulseSeq;
      startOneShot(scanShot_, 1.40f, 0.62f, 1.f);
    }

    // Trigger edge transients for RCS solenoid click, afterburner ignition, and Mach 1 crossing.
    if (targetRcs > 0.14f && prevRcsTarget_ <= 0.14f)
      rcsValveEnv_ = std::max(rcsValveEnv_, std::min(0.9f, 0.45f + 0.5f * targetRcs));
    prevRcsTarget_ = targetRcs;

    if (t.boostActive && !prevBoostActive_)
      boostIgniteEnv_ = 1.f;
    prevBoostActive_ = t.boostActive;

    if (targetAirDensity > 0.03f &&
        ((prevMach_ < 1.0f && targetMach >= 1.0f) || (prevMach_ > 1.0f && targetMach <= 1.0f))) {
      boomEnv_ = std::max(boomEnv_, std::min(1.f, 0.35f + 0.65f * targetAirDensity));
      boomPhase_ = 0.f;
    }
    prevMach_ = targetMach;

    if (targetHullTemp > 0.35f && std::abs(targetHullTemp - prevHullTemp_) > 0.004f) {
      thermalCreakEnv_ = std::max(thermalCreakEnv_, 0.35f * targetHullTemp);
    }
    prevHullTemp_ = targetHullTemp;

    constexpr float dt = 1.f / float(sampleRate);

    for (int frame = 0; frame < frameCount; ++frame) {
      // Per-sample exponential smoothing to eliminate parameter stepping clicks.
      airDensity_ += 0.0014f * (targetAirDensity - airDensity_);
      dynPressure_ += 0.0016f * (targetDynPress - dynPressure_);
      alphaAbs_ += 0.0018f * (targetAlpha - alphaAbs_);
      betaPan_ += 0.0015f * (targetBeta - betaPan_);
      mach_ += 0.0015f * (targetMach - mach_);
      aeroBuffet_ += 0.0022f * (targetBuffet - aeroBuffet_);
      reentryHeat_ += 0.0018f * (targetReentry - reentryHeat_);
      hullTemp_ += 0.0008f * (targetHullTemp - hullTemp_);
      mainThrottle_ += 0.0020f * (targetMainThrottle - mainThrottle_);
      boost_ += 0.0028f * (targetBoost - boost_);
      retroThrottle_ += 0.0024f * (targetRetro - retroThrottle_);
      vtolLevel_ += 0.0020f * (targetVtol - vtolLevel_);
      rcsLevel_ += 0.0055f * (targetRcs - rcsLevel_);
      rcsPan_ += 0.0040f * (targetRcsPan - rcsPan_);
      dockedFactor_ += 0.0009f * (targetDocked - dockedFactor_);
      speedNorm_ += 0.0014f * (targetSpeedNorm - speedNorm_);

      const float atmo = std::clamp(airDensity_, 0.f, 1.f);
      const float sharedNoise = nextNoise();

      // --- 1. Hull-conducted Fusion/Ion Drive Hum + Cockpit Avionics Ambiance ---
      const float lfo = 0.5f + 0.5f * advanceOsc(reactorLfoPhase_, 0.42f + 0.35f * mainThrottle_);
      const float reactorHz = 41.f + 17.f * mainThrottle_ + 11.f * boost_ - 5.f * dockedFactor_;
      const float r1 = advanceOsc(reactorPhase_, reactorHz);
      const float reactorHum =
          (0.036f + 0.048f * mainThrottle_ + 0.030f * boost_) * (1.f - 0.38f * dockedFactor_) *
          (0.62f * r1 + 0.26f * std::sin(2.f * reactorPhase_) +
           0.12f * std::sin(3.f * reactorPhase_) * (0.75f + 0.25f * lfo));

      const float turbineHz = 325.f + 245.f * mainThrottle_ + 135.f * boost_;
      const float turbine = (0.007f + 0.022f * mainThrottle_ + 0.015f * boost_) *
                            (0.75f * advanceOsc(turbinePhase_, turbineHz) +
                             0.25f * std::sin(2.f * turbinePhase_));

      const float avionicsTone =
          (0.006f + 0.003f * (1.f - dockedFactor_)) * advanceOsc(avionicsPhase_, 182.f);

      // --- 2. Main Engine Core Growl & Afterburner Ignition ---
      const float growlHz = 58.f + 56.f * mainThrottle_ + 34.f * boost_;
      const float engineCore =
          (mainThrottle_ * 0.14f + boost_ * 0.11f) *
          (0.65f * advanceOsc(engineGrowlPhase_, growlHz) +
           0.35f * std::sin(2.f * engineGrowlPhase_ + 0.4f * sharedNoise));

      boostIgniteEnv_ *= 0.99968f;
      const float boostPop = boostIgniteEnv_ * 0.26f * std::sin(engineGrowlPhase_ * 0.85f);

      // --- 3. VTOL Vectored-Fan Whine ---
      const float vtolHz = 410.f + 460.f * vtolLevel_;
      const float vtolTone = vtolLevel_ * 0.085f *
                             (0.62f * advanceOsc(vtolPhaseA_, vtolHz) +
                              0.38f * advanceOsc(vtolPhaseB_, vtolHz * 1.018f));

      // --- 4. Aerodynamic Buffet LFO & Supersonic Shock Boom (strictly scaled by atmo) ---
      const float buffetLfo =
          0.5f + 0.5f * advanceOsc(buffetLfoPhase_, 15.f + 13.f * aeroBuffet_);
      const float transonic =
          atmo * std::exp(-std::pow((mach_ - 1.0f) / 0.16f, 2.f));
      const float shockSweepHz = 310.f + 680.f * std::clamp((mach_ - 0.78f) / 0.44f, 0.f, 1.f);
      const float shockTone = transonic * 0.09f * advanceOsc(shockPhase_, shockSweepHz);

      boomEnv_ *= 0.99955f;
      const float machBoom =
          atmo * boomEnv_ * 0.48f * advanceOsc(boomPhase_, 46.f + 38.f * boomEnv_);

      // --- 5. RCS Solenoid Valve Click & Hull Thermal Creak ---
      rcsValveEnv_ *= 0.9945f;
      const float rcsClick = rcsValveEnv_ * 0.18f * sharedNoise;

      thermalCreakEnv_ *= 0.9994f;
      const float thermalCreak =
          thermalCreakEnv_ * 0.06f * advanceOsc(thermalCreakPhase_, 420.f + 140.f * hullTemp_);

      // --- 6. Discrete Mechanical & Survey Scanner One-Shots ---
      float shotL = 0.f;
      float shotR = 0.f;
      mixOneShots(shotL, shotR, dt, sharedNoise);

      // Aerodynamic intensity drives wind rush; completely zero when airDensity == 0.
      const float qNorm = std::clamp(std::sqrt(dynPressure_ / 38.f), 0.f, 1.75f);
      const float aeroEnergy =
          atmo * std::clamp(0.65f * qNorm + 0.35f * speedNorm_ * (0.4f + 0.8f * alphaAbs_), 0.f,
                            1.85f);
      const float aoaShear = atmo * std::clamp(alphaAbs_ * 1.35f, 0.f, 1.2f) *
                             std::min(qNorm + 0.3f * speedNorm_, 1.2f);
      const float buffetGain = atmo * aeroBuffet_ * (0.35f + 0.65f * buffetLfo);

      const std::size_t outIdx = std::size_t(frame) * std::size_t(channels);
      for (int ear = 0; ear < channels; ++ear) {
        auto &e = ears_[std::size_t(ear)];
        const float w = nextNoise();
        const float stereoAir = 0.55f * sharedNoise + 0.45f * w;
        const float earSign = ear == 0 ? -1.f : 1.f;

        // Cockpit console/recirculator ambiance (subtle, present even in vacuum).
        const float cockpitHiss =
            (0.008f + 0.004f * (1.f - dockedFactor_)) * e.avionicsAir.step(w, 0.09f, 0.28f);

        // External aerodynamic rush (multi-band) — strictly multiplied by atmo -> 0 in vacuum.
        float aeroOut = 0.f;
        if (atmo > 1e-5f) {
          const float windPan = 1.f + 0.24f * earSign * std::clamp(betaPan_, -1.f, 1.f);
          const float lowRush = e.aeroLow.step(stereoAir, 0.004f, 0.036f);
          const float midRush =
              e.aeroMid.step(stereoAir, 0.032f, 0.16f + 0.12f * std::min(qNorm, 1.f));
          const float highRush = e.aeroHigh.step(w, 0.18f, 0.56f);
          const float shockBand = e.shockFilter.bandpass(stereoAir, shockSweepHz, 0.38f);
          aeroOut = windPan * (aeroEnergy * (0.38f * lowRush + 0.26f * midRush + 0.11f * highRush) +
                               aoaShear * (0.24f * midRush + 0.14f * highRush) +
                               buffetGain * 0.68f * lowRush) +
                    transonic * (0.34f * shockBand + shockTone) + machBoom;
        }

        // Reentry plasma roar + crisp random plasma crackles/pops.
        float reentryOut = 0.f;
        if (reentryHeat_ > 1e-4f || e.crackleEnv > 1e-4f) {
          const float wash = e.plasmaWash.step(stereoAir, 0.007f, 0.085f);
          const float hiss = e.plasmaHiss.step(w, 0.12f, 0.58f);
          const float crackleProb = (18.f + 150.f * reentryHeat_) * dt;
          if (reentryHeat_ > 0.02f && nextRandom01() < crackleProb) {
            e.crackleEnv = std::max(e.crackleEnv, (0.35f + 0.65f * nextRandom01()) * reentryHeat_);
            e.crackleHz = 2100.f + 4600.f * nextRandom01();
            e.cracklePop = (nextRandom01() > 0.5f ? 1.f : -1.f) * 0.42f * reentryHeat_;
          }
          e.crackleEnv *= 0.9962f;
          e.cracklePop *= 0.965f;
          const float spark = e.crackleFilter.bandpass(w, e.crackleHz, 0.22f);
          reentryOut = reentryHeat_ * (0.48f * wash + 0.34f * hiss) +
                       e.crackleEnv * 0.85f * spark + e.cracklePop;
        }

        // Main engine & afterburner exhaust roar (richer & wider in atmosphere, tighter in vacuum).
        const float engLow = e.engineRoar.step(stereoAir, 0.005f, 0.055f + 0.045f * atmo);
        const float abBand = e.afterburner.step(w, 0.055f, 0.28f + 0.18f * boost_);
        const float mainJet =
            mainThrottle_ * ((0.18f + 0.24f * atmo) * engLow + (0.06f + 0.14f * atmo) * abBand) +
            boost_ * (0.28f * engLow + 0.30f * abBand) + boostPop;

        // Retro-burn pressurized braking hiss.
        const float retroOut =
            retroThrottle_ * 0.32f * e.retroHiss.step(stereoAir, 0.07f, 0.38f);

        // VTOL ventral fan wash.
        const float vtolOut = vtolTone + vtolLevel_ * 0.24f * e.vtolWash.step(w, 0.018f, 0.14f);

        // Cold-gas RCS thruster puffs (crisp, stereo-panned, audible in vacuum & atmo).
        const float rcsGainEar = std::clamp(1.f + earSign * rcsPan_, 0.25f, 1.75f);
        const float rcsOut =
            rcsGainEar *
            (rcsLevel_ * 0.24f * e.rcsHiss.step(w, 0.16f, 0.62f) + rcsClick);

        const float raw = reactorHum + turbine + avionicsTone + cockpitHiss + engineCore +
                          mainJet + retroOut + vtolOut + rcsOut + aeroOut + reentryOut +
                          thermalCreak + (ear == 0 ? shotL : shotR);

        // Soft limiter / tanh saturation strictly within [-0.95, 0.95].
        const float limited = 0.95f * std::tanh(raw / 0.95f);
        interleavedStereo[outIdx + std::size_t(ear)] =
            std::isfinite(limited) ? std::clamp(limited, -0.95f, 0.95f) : 0.f;
      }
    }
    if (samples)
      samples->mix(interleavedStereo, frameCount);
  }
};

#if defined(SCOUT_AUDIO_HAS_SDL3)
// Lightweight optional SDL3 audio stream wrapper matching WindAudio's low-latency queue pattern.
class ScoutAudioDevice {
  static constexpr int kQueueFrames = ScoutAudioState::sampleRate / 20; // 50 ms queue
  static constexpr int kFrameBytes = ScoutAudioState::channels * int(sizeof(float));

  ScoutAudioState synth_{};
  living_audio::Mixer samples_;
  SDL_AudioStream *stream_ = nullptr;
  bool initialized_ = false;
  bool paused_ = true;
  bool muted_ = false;

public:
  ScoutAudioDevice() = default;
  ScoutAudioDevice(const ScoutAudioDevice &) = delete;
  ScoutAudioDevice &operator=(const ScoutAudioDevice &) = delete;

  ~ScoutAudioDevice() { close(); }

  bool open() {
    if (stream_)
      return true;
    initialized_ = SDL_InitSubSystem(SDL_INIT_AUDIO);
    if (initialized_) {
      const SDL_AudioSpec spec{SDL_AUDIO_F32, ScoutAudioState::channels,
                               ScoutAudioState::sampleRate};
      stream_ = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec, nullptr,
                                          nullptr);
    }
    if (!stream_) {
      std::clog << "Scout audio unavailable: " << SDL_GetError() << '\n';
      return false;
    }
    paused_ = true;
    SDL_SetAudioStreamGain(stream_, muted_ ? 0.f : 1.f);
    return true;
  }

  void close() {
    if (stream_) {
      SDL_DestroyAudioStream(stream_);
      stream_ = nullptr;
    }
    if (initialized_) {
      SDL_QuitSubSystem(SDL_INIT_AUDIO);
      initialized_ = false;
    }
    paused_ = true;
  }

  bool isOpen() const { return stream_ != nullptr; }

  void restart() {
    synth_.reset();
    samples_.reset();
    if (stream_)
      SDL_ClearAudioStream(stream_);
  }

  void setMuted(bool muted) {
    muted_ = muted;
    if (stream_)
      SDL_SetAudioStreamGain(stream_, muted_ ? 0.f : 1.f);
  }

  bool isMuted() const { return muted_; }

  ScoutAudioState &state() { return synth_; }

  void update(const ScoutTelemetry &t, const SurveyScanState &scan = SurveyScanState{},
              bool shouldPause = false) {
    if (!stream_)
      return;
    if (shouldPause) {
      if (!paused_) {
        SDL_PauseAudioStreamDevice(stream_);
        SDL_ClearAudioStream(stream_);
        paused_ = true;
      }
      return;
    }
    const int queuedBytes = SDL_GetAudioStreamQueued(stream_);
    if (queuedBytes < 0)
      return;
    const int queuedFrames = queuedBytes / kFrameBytes;
    const int neededFrames = std::max(0, kQueueFrames - queuedFrames);
    if (neededFrames > 0) {
      std::array<float, std::size_t(kQueueFrames) * std::size_t(ScoutAudioState::channels)> buffer{};
      synth_.synthesize(buffer.data(), neededFrames, t, scan, &samples_);
      SDL_PutAudioStreamData(stream_, buffer.data(), neededFrames * kFrameBytes);
    }
    if (paused_)
      paused_ = !SDL_ResumeAudioStreamDevice(stream_);
  }
};
#endif

} // namespace orbital_scout
