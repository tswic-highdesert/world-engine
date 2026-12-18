#pragma once

#include "human_types.hpp"
#include "living_world_audio.hpp"
#include <array>

namespace human_char {

class HumanAudioState {
public:
  static constexpr int sampleRate = 48000, channels = 2;

private:
  static constexpr float tau = 6.28318530718f;
  struct Event {
    std::uint32_t last = 0;
    bool held = false;

    bool consume(float pulse, std::uint32_t sequence) {
      const bool high = pulse > 0.f && std::isfinite(pulse);
      const bool triggered = (sequence != 0 && sequence != last) || (high && !held);
      last = sequence;
      held = high;
      return triggered;
    }
  };

  // Tone frequency, tone level, grain level, low-pass coefficient, amplitude decay.
  struct Material {
    float hz, tone, grain, cutoff, decay;
    bool wet;
  };
  static living_audio::Cue contactCue(SurfaceKind kind) {
    using Cue = living_audio::Cue;
    switch (kind) {
    case SurfaceKind::Basalt: return Cue::Basalt;
    case SurfaceKind::Snow: return Cue::Snow;
    case SurfaceKind::Rock: return Cue::Scree;
    case SurfaceKind::Mud: return Cue::Mud;
    case SurfaceKind::Bark: return Cue::Bark;
    case SurfaceKind::ShallowWater:
    case SurfaceKind::DeepWater: return Cue::Splash;
    default: return Cue::Count;
    }
  }
  static Material material(SurfaceKind kind) {
    switch (kind) {
    case SurfaceKind::Snow:
      return {83.f, .08f, .60f, .23f, .9994f, false};
    case SurfaceKind::Basalt:
      return {520.f, .30f, .14f, .33f, .9987f, false};
    case SurfaceKind::Rock:
      return {880.f, .26f, .19f, .48f, .99850f, false};
    case SurfaceKind::Grass:
      return {110.f, .14f, .46f, .12f, .99942f, false};
    case SurfaceKind::Sand:
      return {84.f, .12f, .69f, .09f, .99950f, false};
    case SurfaceKind::Mud:
      return {65.f, .23f, .52f, .055f, .99961f, true};
    case SurfaceKind::LeafLitter:
      return {165.f, .06f, .72f, .38f, .99932f, false};
    case SurfaceKind::Bark:
      return {142.f, .28f, .38f, .27f, .99910f, false};
    case SurfaceKind::ShallowWater:
    case SurfaceKind::DeepWater:
      return {245.f, .12f, .67f, .31f, .99962f, true};
    default:
      return {128.f, .23f, .35f, .13f, .99930f, false};
    }
  }

  static float oscillator(float &phase, float hz) {
    phase += tau * hz / sampleRate;
    if (phase > tau)
      phase -= tau;
    return std::sin(phase);
  }
  static float bounded(float x, float high) { return std::isfinite(x) ? std::clamp(x, 0.f, high) : 0.f; }
  struct FootVoice {
    Material mat = material(SurfaceKind::Soil);
    Event plant;
    float tonePhase = 0.f, shimmerPhase = 0.f, level = 0.f, attack = 0.f, grain = 0.f;

    void strike(Material surface, float force) {
      mat = surface;
      level = force;
      attack = tonePhase = shimmerPhase = 0.f;
    }
    float sample(float white) {
      level *= mat.decay;
      attack += .025f * (1.f - attack);
      grain += mat.cutoff * (white - grain);
      float tone = mat.tone * oscillator(tonePhase, mat.hz * (.83f + .42f * level));
      if (mat.wet)
        tone += .11f * oscillator(shimmerPhase, mat.hz * (1.6f + 2.7f * (1.f - level)));
      return attack * level * (tone + mat.grain * grain);
    }
  };
  FootVoice feet_[2]{};
  Event landing_, stroke_;
  std::uint32_t rng_ = 0xc3914d2fu;
  float land_ = 0.f, landPhase_ = 0.f, splash_ = 0.f, wash_ = 0.f;
  float breath_ = 0.f, breathPhase_ = 0.f, breathNoise_ = 0.f;
  float cloth_ = 0.f, clothNoise_ = 0.f;
  float noise() {
    rng_ ^= rng_ << 13;
    rng_ ^= rng_ >> 17;
    rng_ ^= rng_ << 5;
    return float(rng_ >> 8) * (2.f / 16777216.f) - 1.f;
  }

public:
  // Audio thread owns this instance. Pass one coherent telemetry snapshot per buffer.
  void synthesize(float *interleavedStereo, int frameCount, const HumanAudioTelemetry &t,
                  living_audio::Mixer *samples = nullptr) {
    if (!interleavedStereo || frameCount <= 0)
      return;
    const float speed = bounded(t.speed, 9.f);
    const bool walking = t.mode == LocomotionMode::Grounded || t.mode == LocomotionMode::Crouching ||
                         t.mode == LocomotionMode::Wading;
    float *output = interleavedStereo;
    const auto surface = t.mode == LocomotionMode::Wading ? SurfaceKind::ShallowWater : t.surface;
    const auto cue = contactCue(surface);
    for (int i = 0; i < 2; ++i) {
      if (feet_[i].plant.consume(i == 0 ? t.stepPulseL : t.stepPulseR,
                                 i == 0 ? t.stepSequenceL : t.stepSequenceR)) {
        const float force = .48f + .065f * speed;
        if (samples && cue != living_audio::Cue::Count && samples->has(cue))
          samples->play(cue, t.footDistance[i], t.footPan[i], force);
        else {
          feet_[i].strike(material(surface), force);
          if (surface == SurfaceKind::LeafLitter && samples &&
              samples->has(living_audio::Cue::Bark))
            samples->play(living_audio::Cue::Bark, t.footDistance[i],
                          t.footPan[i], .22f * force, 1.24f);
        }
      }
    }
    if (landing_.consume(t.landImpact, t.landSequence)) {
      land_ = std::max(bounded(t.landImpact, 1.f), bounded(t.lastLandImpact, 1.f));
      landPhase_ = 0.f;
      if (samples && land_ > .10f) {
        const auto landCue =
            (surface == SurfaceKind::ShallowWater || surface == SurfaceKind::DeepWater)
                ? living_audio::Cue::Splash
                : cue;
        if (landCue != living_audio::Cue::Count && samples->has(landCue)) {
          const float dist = .5f * (t.footDistance[0] + t.footDistance[1]);
          const float pan = .5f * (t.footPan[0] + t.footPan[1]);
          samples->play(landCue, dist, pan, std::min(1.f, .38f + .52f * land_), .90f);
        }
      }
    }
    if (stroke_.consume(t.swimStrokePulse, t.strokeSequence) && t.mode == LocomotionMode::Swimming) {
      if (samples && samples->has(living_audio::Cue::Splash))
        samples->play(living_audio::Cue::Splash, t.footDistance[0], 0.f, .6f + .06f * speed);
      else
        splash_ = .6f + .12f * speed;
    }
    const float breathTarget = bounded(t.breathIntensity, 1.f);
    const float clothTarget = walking ? std::min(1.f, speed / 5.f) : 0.f;
    for (int n = 0; n < frameCount; ++n) {
      const float left = feet_[0].sample(noise()), right = feet_[1].sample(noise());
      cloth_ += .001f * (clothTarget - cloth_);
      breath_ += .0006f * (breathTarget - breath_);
      const float white = noise();
      clothNoise_ += .24f * (white - clothNoise_);
      breathNoise_ += .06f * (white - breathNoise_);
      wash_ += (.03f + .16f * splash_) * (noise() - wash_);
      const float inhale = .5f + .5f * oscillator(breathPhase_, .30f + .43f * breath_);
      const float thud = land_ * .50f * oscillator(landPhase_, 47.f + 34.f * land_);
      const float center = thud + .75f * splash_ * wash_ + .17f * breath_ * inhale * inhale * breathNoise_ +
                           .045f * cloth_ * (white - clothNoise_);
      land_ *= .99959f;
      splash_ *= .99986f;
      const auto limit = [](float s) { return std::isfinite(s) ? .98f * std::tanh(s) : 0.f; };
      *interleavedStereo++ = limit(center + .83f * left + .53f * right);
      *interleavedStereo++ = limit(center + .53f * left + .83f * right);
    }
    if (samples)
      samples->mix(output, frameCount);
  }
};

} // namespace human_char
