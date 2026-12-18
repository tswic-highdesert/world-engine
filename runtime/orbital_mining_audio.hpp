#pragma once
#include "living_world_audio.hpp"
#include "orbital_mining_sim.hpp"
#include <SDL3/SDL.h>
#include <ostream>

namespace planet::mining {
class Audio {
  using Cue = living_audio::Cue;
  static constexpr int queueFrames = 3072, frameBytes = 2 * sizeof(float);
  living_audio::Mixer samples;
  SDL_AudioStream *stream = nullptr;
  uint32_t seed = 77881, cuts = 0, shocks = 0;
  double phase = 0;
  float low[2]{}, rumble = 0, pop = 0, level = 0, charging = 0, lastLock = 0;
  float steamEnv = 0, craterEnv = 0;
  bool initialized = false;

  float noise() {
    seed = 1664525U * seed + 1013904223U;
    return float(seed >> 8) * (2.f / 16777216.f) - 1.f;
  }

  void render(float *pcm, int frames, const Simulation &s, Axis eye, V3 right) {
    const Axis offset = s.contact - eye;
    const double distance = std::sqrt(inner(offset, offset));
    const float pan = float(std::clamp(inner(offset, axis(right)) / std::max(1., distance), -1., 1.));
    // The strike is an extended, high-energy source. Its sound falls to half
    // level 120 m from the impact. Retain this calibration for every layer.
    const float gain = 1.f / (1.f + float(distance / 120.));
    const float earGain[] = {gain * std::sqrt(1.f - .85f * pan), gain * std::sqrt(1.f + .85f * pan)};
    if (s.lock > 0 && (lastLock <= 0 || s.lock < lastLock))
      samples.play(Cue::Charge, 0, pan, .63f * gain);
    lastLock = s.lock;
    // Pre-warm the beam bed during the final ~110 ms of full lock (> 0.905) so
    // the 1.05 s lock-to-beam handoff crossfades seamlessly with zero trough
    // (leaving lock <= 0.90 strictly unaffected for one-shot retrigger tests).
    const float preIgnition =
        s.lock > .905f ? std::clamp((s.lock - .905f) / .095f, 0.f, 1.f) : 0.f;
    const float beamDrive = std::max(s.beam, preIgnition * .75f);
    samples.bed(Cue::Beam, .70f * gain * beamDrive, pan,
                float(std::max(0., distance - 12.)));
    if (cuts != s.fractureSequence) {
      if (samples.has(Cue::Fracture))
        samples.play(Cue::Fracture, 0, pan, .82f * gain);
      else
        pop = .64f;
    }
    if (shocks != s.shockSequence) {
      if (samples.has(Cue::Rumble))
        samples.play(Cue::Rumble, 0, pan, .73f * gain);
      else
        rumble = 1;
    }
    cuts = s.fractureSequence;
    shocks = s.shockSequence;
    const float chargeGain =
        samples.has(Cue::Charge) ? preIgnition * .55f : s.lock;
    const float beamGain = samples.has(Cue::Beam) ? 0.f : s.beam;
    const float targetCrater =
        (!s.scars.empty() && s.beam <= 0.f)
            ? std::clamp(s.scars.back().heat(), 0.f, 1.f)
            : 0.f;
    for (int i = 0; i < frames; ++i) {
      level += (beamGain - level) * .0017f;
      // The lock drops to zero the instant the beam fires. Glide the
      // procedural charge out over ~12 ms instead of stepping it.
      charging += (chargeGain - charging) * .0017f;
      steamEnv += (s.steam - steamEnv) * .0008f;
      craterEnv += (targetCrater - craterEnv) * .0005f;
      double hz = 31. + s.lock * 62. + level * 8. + rumble * 17.;
      phase = std::fmod(phase + hz / 48000., 1.);
      float fundamental = float(std::sin(phase * 2 * pi)),
            harmonic = float(std::sin(phase * 6 * pi));
      for (int c = 0; c < 2; ++c) {
        float white = noise();
        low[c] += .037f * (white - low[c]);
        float charge = charging * (.12f * fundamental + .065f * harmonic);
        float roar = level * (.12f * fundamental + .44f * low[c] + .025f * harmonic);
        float thunder = rumble * (.28f * fundamental + .82f * low[c]);
        float crater = craterEnv * (.085f * low[c] + .028f * white);
        pcm[2 * i + c] = std::tanh(earGain[c] * (charge + roar + thunder + pop * white + .12f * steamEnv * white + crater));
      }
      rumble *= .999954f;
      pop *= .9984f;
    }
    samples.mix(pcm, frames);
    for (int i = 0; i < 2 * frames; ++i)
      pcm[i] = living_audio::Mixer::softCeiling(pcm[i], .72f, .885f);
  }

public:
  Audio() = default;
  explicit Audio(const std::filesystem::path &bankDirectory)
      : samples(bankDirectory) {}
  ~Audio() {
    if (stream)
      SDL_DestroyAudioStream(stream);
    if (initialized)
      SDL_QuitSubSystem(SDL_INIT_AUDIO);
  }
  // Offline stereo render into caller-owned interleaved float32 buffer.
  void renderBuffer(float *pcm, int frames, const Simulation &s, Axis eye,
                    V3 right) {
    if (!pcm || frames <= 0)
      return;
    for (int done = 0; done < frames;) {
      int count = std::min(queueFrames, frames - done);
      render(pcm + 2 * done, count, s, eye, right);
      done += count;
    }
  }
  // Mix orbital strike audio additively into an existing stereo buffer with
  // soft ceiling protection <= -1.0 dBTP.
  void mixAdd(float *interleaved, int frames, const Simulation &s, Axis eye,
              V3 right) {
    if (!interleaved || frames <= 0)
      return;
    std::array<float, 2 * queueFrames> scratch;
    for (int done = 0; done < frames;) {
      int count = std::min(queueFrames, frames - done);
      render(scratch.data(), count, s, eye, right);
      for (int i = 0; i < 2 * count; ++i)
        interleaved[2 * done + i] = living_audio::Mixer::softCeiling(
            interleaved[2 * done + i] + scratch[i], .72f, .885f);
      done += count;
    }
  }
  void open() {
    initialized = SDL_InitSubSystem(SDL_INIT_AUDIO);
    if (!initialized)
      return;
    SDL_AudioSpec spec{SDL_AUDIO_F32, 2, 48000};
    stream = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec,
                                       nullptr, nullptr);
    if (stream)
      SDL_ResumeAudioStreamDevice(stream);
  }
  void restart() {
    samples.reset();
    seed = 77881;
    cuts = shocks = 0;
    phase = 0;
    low[0] = low[1] = rumble = pop = level = charging = lastLock = steamEnv = craterEnv = 0;
    if (stream)
      SDL_ClearAudioStream(stream);
  }
  // A still can jump minutes ahead before its first audio block.
  void prime(const Simulation &s) {
    cuts = s.fractureSequence;
    shocks = s.shockSequence;
    lastLock = s.lock;
  }
  void update(const Simulation &s, bool mute, Axis eye, V3 right) {
    if (!stream)
      return;
    SDL_SetAudioStreamGain(stream, mute ? 0.f : 1.f);
    int queued = SDL_GetAudioStreamQueued(stream);
    if (queued < 0)
      return;
    int frames = std::max(0, queueFrames - queued / frameBytes);
    if (frames) {
      std::array<float, 2 * queueFrames> pcm;
      render(pcm.data(), frames, s, eye, right);
      SDL_PutAudioStreamData(stream, pcm.data(), frames * frameBytes);
    }
  }
  void writeFrame(std::ostream &out, int frame, int fps, const Simulation &s, Axis eye, V3 right) {
    const auto boundary = [fps](int64_t f) { return f * 48000 / fps; };
    int remaining = int(boundary(int64_t(frame) + 1) - boundary(frame));
    std::array<float, 2 * queueFrames> pcm;
    while (remaining > 0) {
      int count = std::min(queueFrames, remaining);
      render(pcm.data(), count, s, eye, right);
      out.write(reinterpret_cast<const char *>(pcm.data()), count * frameBytes);
      remaining -= count;
    }
  }
};
} // namespace planet::mining
