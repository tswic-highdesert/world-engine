#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace living_audio {

enum class Cue {
  Bark,
  Mud,
  Scree,
  Splash,
  Snow,
  Metal,
  Basalt,
  Wingbeat,
  Swoosh,
  Strider,
  Hound,
  Chitin,
  Raptor,
  Leviathan,
  Chorus,
  Jungle,
  Rain,
  Surf,
  Kelp,
  Bubbles,
  Vent,
  Ridge,
  Charge,
  Beam,
  Fracture,
  Rumble,
  Count
};

// Construct on the loading thread. One audio owner then calls play, bed, mix
// and reset. All sample storage stays immutable for the lifetime of the bank.
class Mixer {
public:
  static constexpr int sampleRate = 48000;
  static constexpr int voiceCount = 16;
  Mixer();
  explicit Mixer(const std::filesystem::path &bankDirectory);

  Mixer(const Mixer &) = default;
  Mixer &operator=(const Mixer &) = default;

  static constexpr bool isUnderwaterCue(Cue cue) noexcept {
    return cue == Cue::Kelp || cue == Cue::Bubbles || cue == Cue::Vent ||
           cue == Cue::Leviathan;
  }

  // Transparent unity gain up to knee, smooth soft-ceiling below -1.0 dBTP.
  static float softCeiling(float sample, float knee = .72f,
                           float ceiling = .885f) noexcept {
    if (!std::isfinite(sample))
      return 0.f;
    const float mag = std::abs(sample);
    if (mag <= knee)
      return sample;
    const float headroom = std::max(.01f, ceiling - knee);
    const float excess = mag - knee;
    return std::copysign(knee + headroom * std::tanh(excess / headroom), sample);
  }

  bool has(Cue cue) const noexcept {
    return index(cue) < cueCount && !(*bank_)[index(cue)].mono.empty();
  }

  int activeVoiceCount() const noexcept {
    int count = 0;
    for (const auto &s : shots_)
      if (s.cue != Cue::Count)
        ++count;
    return count;
  }

  bool isBedActive(Cue cue) const noexcept {
    return index(cue) < cueCount && beds_[index(cue)].active;
  }

  std::size_t loopLengthFrames(Cue cue) const noexcept {
    if (!has(cue))
      return 0;
    const std::size_t sz = (*bank_)[index(cue)].mono.size();
    return sz - bedFadeFrames(sz);
  }

  int cooldownRemaining(Cue cue) const noexcept {
    return index(cue) < cueCount ? cooldown_[index(cue)] : 0;
  }

  void setSubmersion(float amount, float seaDepthMetres = 0.f) noexcept {
    submergedTarget_ =
        std::isfinite(amount) ? std::clamp(amount, 0.f, 1.f) : 0.f;
    seaDepth_ = std::isfinite(seaDepthMetres)
                    ? std::clamp(seaDepthMetres, 0.f, 500.f)
                    : 0.f;
  }

  bool play(Cue cue, float distanceMetres, float pan, float gain,
            float pitchScale = 1.f) noexcept {
    if (!has(cue) || !std::isfinite(distanceMetres) || !std::isfinite(pan) ||
        !std::isfinite(gain) || !std::isfinite(pitchScale) || gain <= 0 ||
        pitchScale <= 0 || cooldown_[index(cue)] > 0)
      return false;
    const float distance = std::max(0.f, distanceMetres);
    // Inverse distance with a 3 m reference radius and a finite near field.
    const float level = std::min(gain, 1.f) / (1.f + distance / 3.f);
    auto slot = std::find_if(shots_.begin(), shots_.end(),
                             [](const Shot &s) { return s.cue == Cue::Count; });
    if (slot == shots_.end()) {
      slot = std::min_element(
          shots_.begin(), shots_.end(),
          [](const Shot &a, const Shot &b) { return a.level < b.level; });
      if (level <= slot->level)
        return false;
    }
    *slot = {};
    slot->cue = cue;
    slot->level = level;
    slot->spatial = placement(pan, level * (.94f + .06f * randomUnit()));
    slot->step = double((*bank_)[index(cue)].rate) / sampleRate *
                 (.96 + .08 * randomUnit());
    if (pitchScale != 1.f)
      slot->step *= double(std::clamp(pitchScale, .5f, 2.f));
    slot->filter = 1.f / (1.f + .018f * distance);
    // Close contacts can follow each other quickly. Calls leave breathing room.
    cooldown_[index(cue)] = cue >= Cue::Strider && cue <= Cue::Chorus
                                ? int(sampleRate * (.9f + .55f * randomUnit()))
                                : sampleRate / 40;
    return true;
  }

  void bed(Cue cue, float gain, float pan = 0,
           float distanceMetres = 0.f) noexcept {
    if (!has(cue))
      return;
    auto &b = beds_[index(cue)];
    const float level = std::isfinite(gain) ? std::clamp(gain, 0.f, 1.f) : 0.f;
    if (level == 0) {
      // Fade in place, including the last ear delay, when the caller drops a
      // bed.
      b.target.left = b.target.right = 0;
      b.targetDelay = b.signedDelay;
      return;
    }
    const float clampedPan =
        std::isfinite(pan) ? std::clamp(pan, -1.f, 1.f) : 0.f;
    const float distance =
        std::isfinite(distanceMetres) ? std::max(0.f, distanceMetres) : 0.f;
    b.target = placement(clampedPan, level);
    b.targetDelay = 31.f * clampedPan;
    b.targetFilter = distance > 0.f ? 1.f / (1.f + .018f * distance) : 1.f;
    if (!b.active) {
      b.active = true;
      b.step = double((*bank_)[index(cue)].rate) / sampleRate;
      b.current.delay = b.target.delay;
      b.current.delayLeft = b.target.delayLeft;
      b.signedDelay = b.targetDelay;
      b.filter = b.targetFilter;
      b.filtered = 0.f;
    }
  }

  // Add the sampled bus into the caller's interleaved stereo signal. Scratch,
  // voices and delay lines have fixed capacities regardless of callback size.
  void mix(float *interleaved, int frames) noexcept {
    if (!interleaved || frames <= 0)
      return;
    for (int &remaining : cooldown_)
      remaining = std::max(0, remaining - frames);
    constexpr int blockSize = 128;
    constexpr float delaySlew = 160.f / sampleRate;
    constexpr float filterSlew = 1.f / (.06f * sampleRate);
    while (frames > 0) {
      const int count = std::min(frames, blockSize);
      float wetSurface[blockSize][2]{};
      float wetUnderwater[blockSize][2]{};
      for (auto &s : shots_) {
        if (s.cue == Cue::Count)
          continue;
        auto &dest = isUnderwaterCue(s.cue) ? wetUnderwater : wetSurface;
        const auto &clip = (*bank_)[index(s.cue)].mono;
        for (int n = 0; n < count; ++n) {
          float source = 0;
          if (s.position < clip.size()) {
            source = interpolate(clip, s.position, false);
            // Takes trimmed mid-waveform start with a DC step. A 0.5 ms ramp
            // removes the click and keeps the attack.
            if (s.onset < onsetFrames)
              source *= float(++s.onset) / onsetFrames;
            s.position += s.step;
          } else if (s.tail++ >= s.spatial.delay) {
            s.cue = Cue::Count;
            break;
          }
          s.filtered += s.filter * (source - s.filtered);
          // Zero-padded clips decay the distance filter towards subnormals.
          if (std::abs(s.filtered) < 1e-20f)
            s.filtered = 0;
          s.history.add(dest[n], s.filtered, s.spatial);
        }
      }
      for (std::size_t i = 0; i < beds_.size(); ++i) {
        auto &b = beds_[i];
        if (!b.active)
          continue;
        auto &dest =
            isUnderwaterCue(static_cast<Cue>(i)) ? wetUnderwater : wetSurface;
        const auto &clip = (*bank_)[i].mono;
        const std::size_t loopFade = bedFadeFrames(clip.size());
        const double loopLen = double(clip.size() - loopFade);
        for (int n = 0; n < count; ++n) {
          b.current.left = approach(b.current.left, b.target.left);
          b.current.right = approach(b.current.right, b.target.right);
          if (b.current.left == 0 && b.current.right == 0) {
            b = {};
            break;
          }
          b.signedDelay +=
              std::clamp(b.targetDelay - b.signedDelay, -delaySlew, delaySlew);
          b.filter +=
              std::clamp(b.targetFilter - b.filter, -filterSlew, filterSlew);
          float sample = interpolateLoop(clip, b.position, loopFade);
          if (b.filter < .9999f) {
            b.filtered += b.filter * (sample - b.filtered);
            if (std::abs(b.filtered) < 1e-20f)
              b.filtered = 0.f;
            sample = b.filtered;
          } else {
            b.filtered = sample;
          }
          b.history.addSmooth(dest[n], sample, b.current.left, b.current.right,
                              b.signedDelay);
          b.position += b.step;
          if (b.position >= loopLen)
            b.position = std::fmod(b.position, loopLen);
        }
      }
      const float subCutoff =
          .047f / (1.f + .013f * std::min(200.f, seaDepth_));
      for (int n = 0; n < count; ++n) {
        if (submerged_ > .0005f || submergedTarget_ > .0005f) {
          submerged_ += .002f * (submergedTarget_ - submerged_);
          if (submerged_ < .0001f && submergedTarget_ == 0.f)
            submerged_ = 0.f;
        }
        for (int ear = 0; ear < 2; ++ear) {
          float surf = wetSurface[n][ear];
          if (submerged_ > 0.f) {
            subLow_[ear] += subCutoff * (surf - subLow_[ear]);
            if (std::abs(subLow_[ear]) < 1e-20f)
              subLow_[ear] = 0.f;
            surf = surf + submerged_ * (.22f * subLow_[ear] - surf);
          } else {
            subLow_[ear] = surf;
          }
          float sampled = surf + wetUnderwater[n][ear];
          const float dry = std::isfinite(*interleaved) ? *interleaved : 0.f;
          // Soft knee above 0.55, leaving 0.15 full-scale for other buses.
          const float excess = std::max(0.f, std::abs(sampled) - .55f);
          if (excess > 0)
            sampled =
                std::copysign(.55f + .30f * excess / (.30f + excess), sampled);
          *interleaved++ = std::clamp(dry + sampled, -1.f, 1.f);
        }
      }
      frames -= count;
    }
  }

  void reset() noexcept {
    shots_ = {};
    beds_ = {};
    cooldown_ = {};
    submerged_ = submergedTarget_ = seaDepth_ = 0.f;
    subLow_ = {};
    rng_ = seed;
  }

private:
  static constexpr std::size_t index(Cue cue) {
    return static_cast<std::size_t>(cue);
  }
  static constexpr std::size_t cueCount = static_cast<std::size_t>(Cue::Count);
  struct Clip {
    std::vector<float> mono;
    unsigned rate = sampleRate;
  };
  using Bank = std::array<Clip, cueCount>;
  static std::shared_ptr<const Bank>
  loadBank(const std::filesystem::path &directory);
  static Clip load(const std::filesystem::path &file);
  struct Spatial {
    float left = 0, right = 0;
    int delay = 0;
    bool delayLeft = false;
  };
  static Spatial placement(float pan, float gain) noexcept {
    pan = std::clamp(pan, -1.f, 1.f);
    // Keep sound in the shadowed ear. At full pan it trails by 0.65 ms.
    return {gain * std::sqrt(.5f - .46f * pan),
            gain * std::sqrt(.5f + .46f * pan),
            int(std::lround(31.f * std::abs(pan))), pan > 0};
  }
  struct DelayLine {
    std::array<float, 32> samples{};
    unsigned write = 0;
    void add(float (&wet)[2], float sample, const Spatial &s) noexcept {
      samples[write] = sample;
      float far = samples[(write - unsigned(s.delay)) & 31u];
      wet[0] += s.left * (s.delayLeft ? far : sample);
      wet[1] += s.right * (s.delayLeft ? sample : far);
      write = (write + 1) & 31u;
    }
    void addSmooth(float (&wet)[2], float sample, float leftGain,
                   float rightGain, float signedDelay) noexcept {
      samples[write] = sample;
      const float mag = std::clamp(std::abs(signedDelay), 0.f, 31.f);
      const unsigned d0 = static_cast<unsigned>(mag);
      const unsigned d1 = std::min(31u, d0 + 1u);
      const float frac = mag - float(d0);
      const float s0 = samples[(write - d0) & 31u];
      const float s1 = samples[(write - d1) & 31u];
      const float far = s0 + frac * (s1 - s0);
      const bool delayLeft = signedDelay > 0.f;
      wet[0] += leftGain * (delayLeft ? far : sample);
      wet[1] += rightGain * (delayLeft ? sample : far);
      write = (write + 1) & 31u;
    }
  };
  struct Shot {
    Cue cue = Cue::Count;
    Spatial spatial;
    DelayLine history;
    double position = 0, step = 1;
    float level = 0, filter = 1, filtered = 0;
    int tail = 0, onset = 0;
  };
  static constexpr int onsetFrames = sampleRate / 2000;
  struct Bed {
    Spatial current, target;
    DelayLine history;
    double position = 0, step = 1;
    float signedDelay = 0.f, targetDelay = 0.f;
    float filter = 1.f, targetFilter = 1.f, filtered = 0.f;
    bool active = false;
  };
  static constexpr std::size_t bedFadeFrames(std::size_t clipSize) noexcept {
    // 50 ms equal-power overlap-add crossfade for real looping beds (>= 0.5 s),
    // guaranteeing C1 continuity across the wrap point without modifying masters.
    return clipSize >= 24000u ? 2400u : 0u;
  }
  static float interpolate(const std::vector<float> &clip, double pos,
                           bool loop) noexcept {
    const auto first = static_cast<std::size_t>(pos);
    const float frac = float(pos - double(first));
    const float next =
        first + 1 < clip.size() ? clip[first + 1] : (loop ? clip.front() : 0.f);
    return clip[first] + frac * (next - clip[first]);
  }
  static float interpolateLoop(const std::vector<float> &clip, double pos,
                               std::size_t fade) noexcept {
    if (fade == 0)
      return interpolate(clip, pos, true);
    const double loopLen = double(clip.size() - fade);
    if (pos >= loopLen)
      pos = std::fmod(pos, loopLen);
    if (pos < double(fade)) {
      const float u = float(pos / double(fade));
      const float angle = 1.5707963268f * u;
      const float head = interpolate(clip, pos, false);
      const float tail = interpolate(clip, loopLen + pos, false);
      return tail * std::cos(angle) + head * std::sin(angle);
    }
    return interpolate(clip, pos, false);
  }
  static float approach(float value, float target) noexcept {
    constexpr float step = 1.f / (.08f * sampleRate);
    return value + std::clamp(target - value, -step, step);
  }
  static constexpr std::uint32_t seed = 0x71ace901u;
  std::uint32_t rng_ = seed;
  float randomUnit() noexcept {
    rng_ ^= rng_ << 13;
    rng_ ^= rng_ >> 17;
    rng_ ^= rng_ << 5;
    return float(rng_ >> 8) / 16777216.f;
  }
  std::shared_ptr<const Bank> bank_;
  std::array<Shot, voiceCount> shots_{};
  std::array<Bed, cueCount> beds_{};
  std::array<int, cueCount> cooldown_{};
  float submerged_ = 0.f, submergedTarget_ = 0.f, seaDepth_ = 0.f;
  std::array<float, 2> subLow_{};
};

} // namespace living_audio
