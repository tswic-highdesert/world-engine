#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace survey_bike {

struct BikeAudioTelemetry {
  // Per-wheel channels are front left, front right, rear.
  std::array<float, 3> wheelRpm{}, slipRatio{}, compressionVel{};
  float speed = 0.f;           // m/s
  float throttle = 0.f;        // 0..1 motor load request
  float boost = 0.f;           // 0..1 applied boost
  float waterDepth = 0.f;      // metres at the tyres
  float roughness = 0.f;       // 0..1
  float splashIntensity = 0.f; // 0..1
  float impactImpulse = 0.f;   // N s
  std::uint32_t impactSequence = 0;
};

class BikeAudioState {
  static constexpr float tau = 6.28318530718f;
  struct NoiseBand {
    float low = 0.f, high = 0.f;

    float step(float white, float lowCoefficient, float highCoefficient) {
      low += lowCoefficient * (white - low);
      high += highCoefficient * (white - high);
      return high - low;
    }
  };
  struct TyreVoice {
    float roll = 0.f, slip = 0.f, hiss = 0.f, knock = 0.f;
    bool strikeArmed = true;
    NoiseBand tread, grit, hydraulic;
  };
  struct Ear {
    NoiseBand wind, wash, droplets;
    float splash = 0.f;
  };
  std::array<TyreVoice, 3> tyres_{};
  std::array<Ear, 2> ears_{};
  std::uint32_t random_ = 0x72e0a361u, lastImpactSequence_ = 0;
  float motorPhase_ = 0.f, inverterPhase_ = 0.f, thudPhase_ = 0.f;
  float motorHz_ = 50.f, inverterHz_ = 820.f, motorLevel_ = 0.f;
  float windLevel_ = 0.f, wet_ = 0.f, splash_ = 0.f, roughness_ = 0.f;
  float impact_ = 0.f, thudLevel_ = 0.f;
  bool impactArmed_ = true;

  static float channel(float v, float maximum) {
    return std::isfinite(v) ? std::clamp(v, 0.f, maximum) : 0.f;
  }
  float noise() {
    random_ ^= random_ << 13;
    random_ ^= random_ >> 17;
    random_ ^= random_ << 5;
    return float(random_ >> 8) * (2.f / 16777216.f) - 1.f;
  }
  static float oscillator(float &phase, float hz) {
    phase += tau / sampleRate * hz;
    if (phase >= tau)
      phase -= tau;
    return std::sin(phase);
  }

public:
  static constexpr int sampleRate = 48000;
  static constexpr int channels = 2;

  void synthesize(float *interleavedStereo, int frameCount, const BikeAudioTelemetry &t) {
    if (!interleavedStereo || frameCount <= 0)
      return;

    const float boost = channel(t.boost, 1.f);
    const float throttle = channel(t.throttle, 1.f);
    const float speed = channel(std::abs(t.speed), 45.f);
    const float depth = channel(t.waterDepth, 2.f);
    const float wet = std::clamp((depth - .05f) / .28f, 0.f, 1.f);
    const float roughness = channel(t.roughness, 1.f);
    const float splash = std::max(channel(t.splashIntensity, 1.f), wet * std::min(speed / 11.f, 1.f));

    const float impulse = channel(t.impactImpulse, 1800.f);
    if (impulse > 10.f && (t.impactSequence != lastImpactSequence_ || impactArmed_)) {
      impact_ = std::max(impact_, std::sqrt(impulse / 1800.f));
      impactArmed_ = false;
    }
    if (impulse < 5.f)
      impactArmed_ = true;
    lastImpactSequence_ = t.impactSequence;

    std::array<float, 3> rolling{}, slipping{}, hydraulic{};
    for (std::size_t i = 0; i < tyres_.size(); ++i) {
      rolling[i] = channel(std::abs(t.wheelRpm[i]), 1600.f);
      slipping[i] = channel(std::abs(t.slipRatio[i]), 1.5f);
      const float travel = channel(std::abs(t.compressionVel[i]), 10.f);
      hydraulic[i] = std::min(.25f * travel, 1.f);
      auto &tyre = tyres_[i];
      if (travel > 1.25f && tyre.strikeArmed) {
        tyre.knock = std::min(.22f * travel, 1.f);
        tyre.strikeArmed = false;
      }
      if (travel < .55f)
        tyre.strikeArmed = true;
    }

    // Rear-biased electrical load and separate commutation/carrier harmonics.
    const float rpm = .18f * (rolling[0] + rolling[1]) + .64f * rolling[2];
    const float motorHz = 47.f + rpm * (1.76f + .18f * boost);
    const float inverterHz = 815.f + .56f * rpm + 280.f * boost;
    const float motorLevel = .009f + .080f * throttle + .025f * boost + .022f * std::min(rpm / 700.f, 1.f);
    const float windLevel = .21f * std::pow(std::min(speed / 24.f, 1.5f), 1.55f);

    for (int frame = 0; frame < frameCount; ++frame) {
      motorHz_ += .0016f * (motorHz - motorHz_);
      inverterHz_ += .0016f * (inverterHz - inverterHz_);
      motorLevel_ += .002f * (motorLevel - motorLevel_);
      windLevel_ += .0009f * (windLevel - windLevel_);
      wet_ += .0008f * (wet - wet_);
      splash_ += .0012f * (splash - splash_);
      roughness_ += .0011f * (roughness - roughness_);

      const float fundamental = oscillator(motorPhase_, motorHz_);
      const float carrier = oscillator(inverterPhase_, inverterHz_);
      const float motor = motorLevel_ * (.69f * fundamental + .21f * std::sin(2.f * motorPhase_) +
                                        .15f * carrier * (.8f + .2f * fundamental));
      float knock = impact_;
      float gear[2]{};
      for (std::size_t wheel = 0; wheel < tyres_.size(); ++wheel) {
        auto &tyre = tyres_[wheel];
        tyre.roll += .0013f * (std::min(rolling[wheel] / 680.f, 1.4f) - tyre.roll);
        tyre.slip += .0015f * (slipping[wheel] - tyre.slip);
        tyre.hiss += .003f * (hydraulic[wheel] - tyre.hiss);
        tyre.knock *= .9991f;
        knock += .25f * tyre.knock;
        const float white = noise();
        const float tread = tyre.tread.step(white, .005f, .035f + .045f * tyre.roll);
        const float grit = tyre.grit.step(white, .08f, .40f);
        const float hiss = tyre.hydraulic.step(white, .13f, .67f);
        const float scrabble = std::min(tyre.roll + tyre.slip, 1.8f);
        const float dry = .15f * tyre.roll * tread +
                          (.15f * roughness_ + .14f * tyre.slip) * scrabble * grit;
        const float mud = (.23f * tyre.roll + .22f * tyre.slip) * tread * (.7f + white * white);
        const float sound = dry * (1.f - .72f * wet_) + wet_ * mud + .12f * tyre.hiss * hiss;
        gear[0] += sound * (wheel == 0 ? .83f : wheel == 1 ? .28f : .57f);
        gear[1] += sound * (wheel == 1 ? .83f : wheel == 0 ? .28f : .57f);
      }

      impact_ *= .99962f;
      thudLevel_ += .012f * (knock - thudLevel_);
      const float thud = thudLevel_ * .66f * oscillator(thudPhase_, 48.f + 24.f * thudLevel_);
      const float sharedAir = noise();
      const std::size_t offset = channels * std::size_t(frame);
      for (std::size_t ear = 0; ear < ears_.size(); ++ear) {
        auto &state = ears_[ear];
        const float white = noise();
        const float wind = state.wind.step(.65f * sharedAir + .35f * white, .002f, .047f);
        const float wash = state.wash.step(white, .013f, .135f);
        const float droplets = state.droplets.step(white, .09f, .48f);
        const float spray = white > .9993f - .0034f * splash_ ? splash_ : 0.f;
        state.splash += .027f * (spray - state.splash);
        const float water = splash_ * (.53f * wash + .16f * droplets) +
                            2.1f * state.splash * droplets;
        const float sample = motor + gear[ear] + thud + windLevel_ * 2.6f * wind + water;
        interleavedStereo[offset + ear] = .95f * std::tanh(sample / .95f);
      }
    }
  }
};

} // namespace survey_bike
