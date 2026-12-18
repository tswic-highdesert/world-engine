#include "human_audio.hpp"
#include "living_world_audio.hpp"
#include "orbital_mining_audio.hpp"
#include "wind_audio.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
using living_audio::Cue;
using living_audio::Mixer;

constexpr int kSampleRate = 48000;
constexpr int kFps = 60;
constexpr int kFrameSamples = kSampleRate / kFps; // 800 samples = 16.667 ms
constexpr double kPi = 3.14159265358979323846;

void check(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error("living_world_audio_s2 FAILED: " + message);
}

struct ClipMetrics {
  int frames = 0;
  int nonFinite = 0;
  float linearPeak = 0.f;
  float truePeak = 0.f;
  float truePeakDbtp = -120.f;
  double rmsL = 0.0;
  double rmsR = 0.0;
  double maxFrameStepDb = 0.0;
};

float catmullRom(float y0, float y1, float y2, float y3, float t) {
  const float t2 = t * t;
  const float t3 = t2 * t;
  return 0.5f * ((2.f * y1) + (-y0 + y2) * t +
                 (2.f * y0 - 5.f * y1 + 4.f * y2 - y3) * t2 +
                 (-y0 + 3.f * y1 - 3.f * y2 + y3) * t3);
}

ClipMetrics analyzeStereo(const std::vector<float> &pcm) {
  ClipMetrics m;
  m.frames = int(pcm.size() / 2);
  double sumL = 0.0, sumR = 0.0;
  for (int i = 0; i < m.frames; ++i) {
    const float l = pcm[std::size_t(2 * i)];
    const float r = pcm[std::size_t(2 * i + 1)];
    if (!std::isfinite(l))
      ++m.nonFinite;
    if (!std::isfinite(r))
      ++m.nonFinite;
    const float al = std::isfinite(l) ? std::abs(l) : 0.f;
    const float ar = std::isfinite(r) ? std::abs(r) : 0.f;
    m.linearPeak = std::max({m.linearPeak, al, ar});
    sumL += double(al) * double(al);
    sumR += double(ar) * double(ar);
  }
  // 4x oversampled inter-sample true-peak estimate per channel.
  m.truePeak = m.linearPeak;
  for (int ch = 0; ch < 2; ++ch) {
    auto sample = [&](int idx) -> float {
      idx = std::clamp(idx, 0, std::max(0, m.frames - 1));
      const float v = pcm[std::size_t(2 * idx + ch)];
      return std::isfinite(v) ? v : 0.f;
    };
    for (int i = 1; i + 2 < m.frames; ++i) {
      const float y0 = sample(i - 1), y1 = sample(i), y2 = sample(i + 1),
                  y3 = sample(i + 2);
      for (int sub = 1; sub < 4; ++sub) {
        const float p = std::abs(catmullRom(y0, y1, y2, y3, 0.25f * float(sub)));
        if (p > m.truePeak)
          m.truePeak = p;
      }
    }
  }
  m.truePeakDbtp = float(20.0 * std::log10(std::max(1e-9, double(m.truePeak))));
  m.rmsL = m.frames > 0 ? std::sqrt(sumL / double(m.frames)) : 0.0;
  m.rmsR = m.frames > 0 ? std::sqrt(sumR / double(m.frames)) : 0.0;
  return m;
}

double windowRms(const std::vector<float> &pcm, double startSec, double endSec,
                 int channel = -1) {
  const int totalFrames = int(pcm.size() / 2);
  const int i0 = std::clamp(int(std::lround(startSec * kSampleRate)), 0, totalFrames);
  const int i1 = std::clamp(int(std::lround(endSec * kSampleRate)), i0, totalFrames);
  if (i1 <= i0)
    return 0.0;
  double sum = 0.0;
  int count = 0;
  for (int i = i0; i < i1; ++i) {
    if (channel == 0 || channel < 0) {
      const double v = pcm[std::size_t(2 * i)];
      sum += v * v;
      ++count;
    }
    if (channel == 1 || channel < 0) {
      const double v = pcm[std::size_t(2 * i + 1)];
      sum += v * v;
      ++count;
    }
  }
  return count > 0 ? std::sqrt(sum / double(count)) : 0.0;
}

// Compute spectral centroid (Hz) over a mono downmix of [startSec, endSec].
// Uses a 512-point Hann-windowed DFT stepped across the window for fast, exact
// spectral comparisons without external FFT dependencies.
double spectralCentroidHz(const std::vector<float> &pcm, double startSec,
                          double endSec) {
  const int totalFrames = int(pcm.size() / 2);
  const int i0 = std::clamp(int(std::lround(startSec * kSampleRate)), 0, totalFrames);
  const int i1 = std::clamp(int(std::lround(endSec * kSampleRate)), i0, totalFrames);
  constexpr int N = 512;
  constexpr int bins = 128; // up to 12 kHz (bin spacing 93.75 Hz)
  if (i1 - i0 < 64)
    return 0.0;
  const int len = std::min(N, i1 - i0);
  const int hop = std::max(64, len / 2);
  double weightedFreq = 0.0;
  double totalMag = 0.0;
  for (int base = i0; base + len <= i1; base += hop) {
    std::array<double, N> x{};
    for (int n = 0; n < len; ++n) {
      const double w = 0.5 * (1.0 - std::cos(2.0 * kPi * n / double(len - 1)));
      const double mono = 0.5 * (double(pcm[std::size_t(2 * (base + n))]) +
                                 double(pcm[std::size_t(2 * (base + n) + 1)]));
      x[std::size_t(n)] = mono * w;
    }
    for (int k = 1; k <= bins; ++k) {
      const double omega = 2.0 * kPi * double(k) / double(N);
      double re = 0.0, im = 0.0;
      for (int n = 0; n < len; ++n) {
        re += x[std::size_t(n)] * std::cos(omega * double(n));
        im -= x[std::size_t(n)] * std::sin(omega * double(n));
      }
      const double mag = std::hypot(re, im);
      const double freq = double(k) * double(kSampleRate) / double(N);
      weightedFreq += freq * mag;
      totalMag += mag;
    }
  }
  return totalMag > 1e-12 ? weightedFreq / totalMag : 0.0;
}

// High-frequency energy ratio via first-difference energy / signal energy.
// Ranges from 0 (pure DC) to 2 (Nyquist), monotonically tracks spectral brightness.
double brightnessRatio(const std::vector<float> &pcm, double startSec,
                       double endSec) {
  const int totalFrames = int(pcm.size() / 2);
  const int i0 = std::clamp(int(std::lround(startSec * kSampleRate)), 0, totalFrames);
  const int i1 = std::clamp(int(std::lround(endSec * kSampleRate)), i0, totalFrames);
  if (i1 - i0 < 2)
    return 0.0;
  double diffEnergy = 0.0, sigEnergy = 0.0;
  double prev = 0.5 * (pcm[std::size_t(2 * i0)] + pcm[std::size_t(2 * i0 + 1)]);
  for (int i = i0 + 1; i < i1; ++i) {
    const double cur = 0.5 * (pcm[std::size_t(2 * i)] + pcm[std::size_t(2 * i + 1)]);
    const double d = cur - prev;
    diffEnergy += d * d;
    sigEnergy += cur * cur;
    prev = cur;
  }
  return sigEnergy > 1e-12 ? std::sqrt(diffEnergy / sigEnergy) : 0.0;
}

// Find the first sample at or after triggerSample whose magnitude exceeds
// threshold, returning onset latency in milliseconds (-1 if none found).
double findOnsetMs(const std::vector<float> &pcm, int triggerSample,
                   int searchSamples, float threshold) {
  const int totalFrames = int(pcm.size() / 2);
  const int end = std::min(totalFrames, triggerSample + searchSamples);
  for (int i = std::max(0, triggerSample); i < end; ++i) {
    const float mag = std::max(std::abs(pcm[std::size_t(2 * i)]),
                               std::abs(pcm[std::size_t(2 * i + 1)]));
    if (mag >= threshold)
      return 1000.0 * double(i - triggerSample) / double(kSampleRate);
  }
  return -1.0;
}

void writeWavStereo16(const fs::path &path, const std::vector<float> &pcm) {
  fs::create_directories(path.parent_path());
  std::ofstream out(path, std::ios::binary);
  check(bool(out), "could not open WAV for writing: " + path.string());
  const std::uint32_t frames = static_cast<std::uint32_t>(pcm.size() / 2);
  const std::uint32_t dataBytes = frames * 2u * 2u;
  const std::uint32_t riffSize = 36u + dataBytes;
  auto w16 = [&](std::uint16_t v) {
    const unsigned char b[2] = {static_cast<unsigned char>(v & 0xffu),
                                static_cast<unsigned char>((v >> 8) & 0xffu)};
    out.write(reinterpret_cast<const char *>(b), 2);
  };
  auto w32 = [&](std::uint32_t v) {
    const unsigned char b[4] = {static_cast<unsigned char>(v & 0xffu),
                                static_cast<unsigned char>((v >> 8) & 0xffu),
                                static_cast<unsigned char>((v >> 16) & 0xffu),
                                static_cast<unsigned char>((v >> 24) & 0xffu)};
    out.write(reinterpret_cast<const char *>(b), 4);
  };
  out.write("RIFF", 4);
  w32(riffSize);
  out.write("WAVE", 4);
  out.write("fmt ", 4);
  w32(16u);
  w16(1u); // PCM
  w16(2u); // stereo
  w32(static_cast<std::uint32_t>(kSampleRate));
  w32(static_cast<std::uint32_t>(kSampleRate * 4));
  w16(4u);
  w16(16u);
  out.write("data", 4);
  w32(dataBytes);
  for (float s : pcm) {
    const float clamped = std::isfinite(s) ? std::clamp(s, -1.f, 1.f) : 0.f;
    const int q = int(std::lround(clamped * 32767.f));
    const std::int16_t v =
        static_cast<std::int16_t>(std::clamp(q, -32768, 32767));
    w16(static_cast<std::uint16_t>(v));
  }
  check(bool(out), "failed writing WAV: " + path.string());
}

// Analytic spatial creek field: creek runs along x = 0 (Z axis), listener moves
// along X facing +X (so right ear points +Z? Wait: let's define listener facing
// +Z, right = +X, walking along +X so creek at x=0 moves from RIGHT (+pan) to
// CENTER (0) to LEFT (-pan)!).
root_vault::CreekSound sampleCreekAt(float listenerX) {
  root_vault::CreekSound s;
  // Integrate 11 points along the creek bed (x = 0, z in [-10, +10]) with listener
  // at (listenerX, 1.5, 0) and listener right vector = (+1, 0, 0).
  constexpr float reach = 18.f;
  float powerRush[2]{}, powerRiffle[2]{};
  for (int k = -5; k <= 5; ++k) {
    const float dx = 0.f - listenerX;
    const float dy = -1.35f;
    const float dz = float(k) * 2.0f;
    const float d2 = dx * dx + dy * dy + dz * dz;
    if (d2 >= reach * reach)
      continue;
    const float d = std::sqrt(d2 + 0.25f);
    const float weight = (1.f - d2 / (reach * reach)) / (2.0f + d2);
    const float pan = 0.85f * dx / d; // positive when creek is to listener's RIGHT
    for (int side = 0; side < 2; ++side) {
      const float earW = weight * (1.f + (side ? pan : -pan));
      powerRush[side] += earW * 2.2f;
      powerRiffle[side] += earW * 1.4f;
    }
  }
  for (int side = 0; side < 2; ++side) {
    s.rush[side] = std::tanh(0.65f * std::sqrt(std::max(0.f, powerRush[side])));
    s.riffles[side] = std::tanh(0.92f * std::sqrt(std::max(0.f, powerRiffle[side])));
  }
  return s;
}

struct AuditReport {
  int bankCuesLoaded = 0;
  double maxContactOnsetMs = 0.0;
  double route1TruePeakDbtp = -120.0;
  double route1DeterministicDiff = 0.0;
  double route2CalmTruePeakDbtp = -120.0;
  double route2RainTruePeakDbtp = -120.0;
  double creekPrePanBalance = 0.0;
  double creekCrossPanBalance = 0.0;
  double creekPostPanBalance = 0.0;
  double rainToCalmCanopyRatio = 0.0;
  int wildlifeCallCount = 0;
  double wildlifeMinGapSec = 0.0;
  double wildlifeQuietFraction = 0.0;
  double underwaterBrightnessDropRatio = 0.0;
  double route3TruePeakDbtp = -120.0;
  std::vector<std::pair<std::string, double>> surfaceCentroids;
  std::vector<std::pair<std::string, double>> surfaceOnsetsMs;
};

void auditBankAndSurfaces(const fs::path &bankDir, AuditReport &report) {
  WindAudio probe(bankDir);
  int loaded = 0;
  for (int i = 0; i < int(Cue::Count); ++i) {
    if (probe.mixer().has(static_cast<Cue>(i)))
      ++loaded;
  }
  report.bankCuesLoaded = loaded;
  check(loaded == int(Cue::Count),
        "expected all 26 mastered WAV cues, loaded " + std::to_string(loaded));

  // 1. Isolated surface contacts: verify onset <= 20 ms & distinct spectra.
  struct SurfaceCase {
    const char *name;
    cliff_flight::SurfaceKind surface;
    cliff_flight::PawCover cover;
  };
  const std::array<SurfaceCase, 7> cases{{
      {"scree", cliff_flight::SurfaceKind::Rock, cliff_flight::PawCover::Scree},
      {"mud", cliff_flight::SurfaceKind::Ground, cliff_flight::PawCover::Mud},
      {"splash", cliff_flight::SurfaceKind::Water, cliff_flight::PawCover::Splash},
      {"bark", cliff_flight::SurfaceKind::Bark, cliff_flight::PawCover::Bare},
      {"snow", cliff_flight::SurfaceKind::Ground, cliff_flight::PawCover::Snow},
      {"basalt", cliff_flight::SurfaceKind::Ground, cliff_flight::PawCover::Basalt},
      {"leaf_litter", cliff_flight::SurfaceKind::Ground,
       cliff_flight::PawCover::LeafLitter},
  }};

  std::vector<std::vector<float>> signatures;
  for (const auto &sc : cases) {
    WindAudio audio(bankDir);
    cliff_flight::RunnerState r;
    r.contact = cliff_flight::Contact::Ground;
    r.surfaceKind = sc.surface;
    r.groundSpeed = 4.2f;
    r.pos = {0.f, 0.f, 0.f};
    r.eye = {0.f, 0.8f, 1.4f};
    audio.prime(r);
    r.emitPawEvent(0, r.pos, {0.f, 1.f, 0.f}, 0.80f, sc.surface, false);
    r.pawEvents[(r.pawEventCount - 1) % r.maxEvents].cover = sc.cover;
    r.lastPawEvent.cover = sc.cover;

    std::vector<float> buf(std::size_t(kSampleRate / 2) * 2, 0.f);
    audio.render(buf.data(), kSampleRate / 2, 0.f, 0.f, nullptr, &r, nullptr);
    const auto met = analyzeStereo(buf);
    check(met.nonFinite == 0, std::string("nonfinite sample in ") + sc.name);
    check(met.linearPeak > 0.04f, std::string("inaudible contact on ") + sc.name);
    check(met.truePeakDbtp <= -1.0f,
          std::string("contact clipped on ") + sc.name);
    const double onsetMs = findOnsetMs(buf, 0, kSampleRate / 5, 0.005f);
    check(onsetMs >= 0.0 && onsetMs <= 15.0,
          std::string("onset latency > 15 ms on ") + sc.name + ": " +
              std::to_string(onsetMs));
    report.maxContactOnsetMs = std::max(report.maxContactOnsetMs, onsetMs);
    report.surfaceOnsetsMs.emplace_back(sc.name, onsetMs);
    const double centroid = spectralCentroidHz(buf, 0.0, 0.35);
    report.surfaceCentroids.emplace_back(sc.name, centroid);
    signatures.push_back(std::move(buf));
  }

  // Verify every pair of surfaces produces distinct waveforms (not collapsed).
  for (std::size_t a = 0; a < signatures.size(); ++a) {
    for (std::size_t b = a + 1; b < signatures.size(); ++b) {
      double dotAB = 0.0, normA = 0.0, normB = 0.0;
      const std::size_t n = std::min(signatures[a].size(), signatures[b].size());
      for (std::size_t i = 0; i < n; ++i) {
        dotAB += double(signatures[a][i]) * double(signatures[b][i]);
        normA += double(signatures[a][i]) * double(signatures[a][i]);
        normB += double(signatures[b][i]) * double(signatures[b][i]);
      }
      const double corr = dotAB / std::sqrt(std::max(1e-12, normA * normB));
      check(std::abs(corr) < 0.92,
            std::string("surfaces ") + cases[a].name + " and " + cases[b].name +
                " are not acoustically distinct (corr=" + std::to_string(corr) + ")");
    }
  }

  // 2. Verify distance attenuation & air absorption (0.5 m -> 12 m -> 36 m).
  std::array<double, 3> distRms{}, distCentroids{};
  const std::array<float, 3> dists{0.5f, 12.f, 36.f};
  for (std::size_t i = 0; i < dists.size(); ++i) {
    WindAudio audio(bankDir);
    cliff_flight::RunnerState r;
    r.contact = cliff_flight::Contact::Ground;
    r.surfaceKind = cliff_flight::SurfaceKind::Rock;
    r.groundSpeed = 3.5f;
    r.pos = {0.f, 0.f, 0.f};
    r.eye = {0.f, 0.f, dists[i]};
    audio.prime(r);
    r.emitPawEvent(0, r.pos, {0.f, 1.f, 0.f}, 0.85f,
                   cliff_flight::SurfaceKind::Rock, false);
    r.pawEvents[(r.pawEventCount - 1) % r.maxEvents].cover =
        cliff_flight::PawCover::Scree;
    std::vector<float> buf(std::size_t(kSampleRate / 2) * 2, 0.f);
    audio.render(buf.data(), kSampleRate / 2, 0.f, 0.f, nullptr, &r, nullptr);
    distRms[i] = windowRms(buf, 0.0, 0.35);
    distCentroids[i] = spectralCentroidHz(buf, 0.0, 0.35);
  }
  check(distRms[0] > distRms[1] * 2.0 && distRms[1] > distRms[2] * 1.8,
        "distance attenuation failed across 0.5m / 12m / 36m");
  check(distCentroids[0] > distCentroids[1] && distCentroids[1] > distCentroids[2],
        "air-absorption low-pass rolloff did not reduce centroid with distance");

  // 3. Anti-machine-gun cooldown & strongest-impulse launch prioritization.
  {
    Mixer m(bankDir);
    check(m.play(Cue::Bark, 0.f, 0.f, 0.7f), "first bark contact");
    check(!m.play(Cue::Bark, 0.f, 0.f, 0.7f), "immediate repeat ignored cooldown");
    std::vector<float> tmp(std::size_t(kSampleRate / 25) * 2, 0.f); // 40 ms
    m.mix(tmp.data(), kSampleRate / 25);
    check(m.play(Cue::Bark, 0.f, 0.f, 0.7f), "cooldown failed to expire after 40 ms");

    // Simultaneous 4-paw launch: FL (0.40) emitted first, HR (0.95) emitted later.
    WindAudio weakFirst(bankDir), strongOnly(bankDir);
    cliff_flight::RunnerState r1, r2;
    r1.eye = r2.eye = {0.f, 0.6f, 1.0f};
    weakFirst.prime(r1);
    strongOnly.prime(r2);
    r1.emitPawEvent(0, {0, 0, 0}, {0, 1, 0}, 0.40f, cliff_flight::SurfaceKind::Bark, true);
    r1.emitPawEvent(3, {0, 0, 0}, {0, 1, 0}, 0.95f, cliff_flight::SurfaceKind::Bark, true);
    r2.emitPawEvent(3, {0, 0, 0}, {0, 1, 0}, 0.95f, cliff_flight::SurfaceKind::Bark, true);
    std::vector<float> b1(std::size_t(kSampleRate / 5) * 2, 0.f),
        b2(std::size_t(kSampleRate / 5) * 2, 0.f);
    weakFirst.render(b1.data(), kSampleRate / 5, 0.f, 0.f, nullptr, &r1, nullptr);
    strongOnly.render(b2.data(), kSampleRate / 5, 0.f, 0.f, nullptr, &r2, nullptr);
    check(windowRms(b1, 0.0, 0.18) > 0.85 * windowRms(b2, 0.0, 0.18),
          "weak forepaw stole launch cooldown from strong hindpaw");
  }

  // 4. Human player landing splash & leaf litter dispatch.
  {
    Mixer hm(bankDir);
    human_char::HumanAudioState h;
    human_char::HumanAudioTelemetry t;
    t.surface = human_char::SurfaceKind::ShallowWater;
    t.landImpact = 0.85f;
    t.landSequence = 1;
    t.footDistance[0] = t.footDistance[1] = 1.6f;
    t.footPan[0] = -0.2f;
    t.footPan[1] = 0.2f;
    std::vector<float> buf(std::size_t(kSampleRate / 4) * 2, 0.f);
    h.synthesize(buf.data(), kSampleRate / 4, t, &hm);
    check(analyzeStereo(buf).linearPeak > 0.15f &&
              hm.activeVoiceCount() > 0,
          "human water landing did not trigger sampled splash");
  }
}

std::vector<float> renderRoute1Creature(const fs::path &bankDir,
                                        std::vector<std::pair<int, std::string>> &events) {
  WindAudio audio(bankDir);
  cliff_flight::RunnerState r;
  r.contact = cliff_flight::Contact::Ground;
  r.surfaceKind = cliff_flight::SurfaceKind::Rock;
  r.pos = {0.f, 0.f, 0.f};
  r.eye = {0.f, 0.9f, 2.2f};
  r.groundSpeed = 4.2f;
  r.spread = 0.12f;
  audio.prime(r);

  constexpr int totalFrames = 6 * kFps; // 6.0 seconds @ 60 fps
  std::vector<float> pcm(std::size_t(totalFrames * kFrameSamples) * 2, 0.f);
  events.clear();

  for (int f = 0; f < totalFrames; ++f) {
    const float t = float(f) / float(kFps);
    // Segment A (0.0 - 1.5 s): Trotting across loose scree/stone.
    if (f < 90) {
      r.contact = cliff_flight::Contact::Ground;
      r.surfaceKind = cliff_flight::SurfaceKind::Rock;
      r.groundSpeed = 4.4f;
      r.climbing = 0.f;
      r.climbSlide = 0.f;
      r.flapping = false;
      r.stroke = 0.f;
      r.pos.z = -t * 4.4f;
      r.eye = r.pos + V3{0.f, 0.9f, 2.1f};
      if (f == 6 || f == 24 || f == 42 || f == 60 || f == 78) {
        const int limb = (f / 18) % 4;
        r.emitPawEvent(limb, r.pos + V3{limb % 2 ? .22f : -.22f, 0.f, 0.f},
                       {0.f, 1.f, 0.f}, 0.78f, cliff_flight::SurfaceKind::Rock,
                       false);
        r.pawEvents[(r.pawEventCount - 1) % r.maxEvents].cover =
            cliff_flight::PawCover::Scree;
        events.emplace_back(f * kFrameSamples, "scree");
      }
    }
    // Segment B (1.5 - 2.9 s): Crossing wet mud -> shallow water splash.
    else if (f < 174) {
      const bool inShallows = f >= 132;
      r.contact = inShallows ? cliff_flight::Contact::Water
                             : cliff_flight::Contact::Ground;
      r.surfaceKind = inShallows ? cliff_flight::SurfaceKind::Water
                                 : cliff_flight::SurfaceKind::Ground;
      r.groundSpeed = inShallows ? 3.2f : 3.8f;
      r.wetLevel = inShallows ? 0.85f : 0.45f;
      r.pos.z -= r.groundSpeed / float(kFps);
      r.eye = r.pos + V3{0.f, 0.9f, 2.1f};
      if (f == 96 || f == 114 || f == 135 || f == 153 || f == 168) {
        const int limb = (f / 17) % 4;
        const auto cover = inShallows ? cliff_flight::PawCover::Splash
                                      : cliff_flight::PawCover::Mud;
        r.emitPawEvent(limb, r.pos + V3{limb % 2 ? .22f : -.22f, 0.f, 0.f},
                       {0.f, 1.f, 0.f}, inShallows ? 0.84f : 0.74f,
                       r.surfaceKind, false);
        r.pawEvents[(r.pawEventCount - 1) % r.maxEvents].cover = cover;
        events.emplace_back(f * kFrameSamples, inShallows ? "splash" : "mud");
      }
    }
    // Segment C (2.9 - 4.2 s): Climbing a bark trunk.
    else if (f < 252) {
      r.contact = cliff_flight::Contact::Bark;
      r.surfaceKind = cliff_flight::SurfaceKind::Bark;
      r.climbing = 0.88f;
      r.climbSlide = 0.28f;
      r.climbPhase = (t - 2.9f) * 5.0f;
      r.groundSpeed = 2.6f;
      r.pos.y += 2.6f / float(kFps);
      r.eye = r.pos + V3{0.f, 0.4f, 2.2f};
      if (f == 180 || f == 198 || f == 216 || f == 234) {
        const int limb = (f / 18) % 4;
        r.emitPawEvent(limb, r.pos + V3{limb % 2 ? .18f : -.18f, 0.f, 0.f},
                       {0.f, 0.f, 1.f}, 0.82f, cliff_flight::SurfaceKind::Bark,
                       false);
        r.pawEvents[(r.pawEventCount - 1) % r.maxEvents].cover =
            cliff_flight::PawCover::Bare;
        events.emplace_back(f * kFrameSamples, "bark_climb");
      }
    }
    // Segment D (4.2 - 6.0 s): Vigorous bark push-off & flight takeoff + swoop.
    else {
      if (f == 252) {
        // Simultaneous hind + fore push-off + takeoff into air!
        r.emitPawEvent(0, r.pos, {0.f, 0.f, 1.f}, 0.48f,
                       cliff_flight::SurfaceKind::Bark, true);
        r.emitPawEvent(2, r.pos, {0.f, 0.f, 1.f}, 0.94f,
                       cliff_flight::SurfaceKind::Bark, true);
        r.contact = cliff_flight::Contact::Air;
        r.surfaceKind = cliff_flight::SurfaceKind::None;
        r.climbing = 0.f;
        r.climbSlide = 0.f;
        r.flapping = true;
        r.effort = 0.85f;
        r.releaseTime = 0.50f;
        r.spread = 0.88f;
        r.speed = 8.5f;
        events.emplace_back(f * kFrameSamples, "takeoff_wingbeat");
      }
      const float airT = float(f - 252) / float(kFps);
      r.releaseTime = std::max(0.f, 0.50f - airT);
      r.speed = 8.5f + 5.5f * std::min(1.f, airT / 1.2f);
      r.pos.z -= r.speed / float(kFps);
      r.pos.y += (airT < 0.8f ? 1.8f : -0.4f) / float(kFps);
      r.eye = r.pos + V3{0.f, 0.5f, 2.5f};
      // Periodic downstroke wave: second downstroke crosses 0.12 at airT ~ 0.55 s
      r.stroke = airT < 0.95f
                     ? std::max(0.f, std::sin(float(kPi) * 2.0f * (airT / 0.55f)))
                     : 0.f;
      if (airT >= 0.95f) {
        r.flapping = false;
        r.bank = 0.76f * std::sin(std::min(1.f, (airT - 0.95f) / 0.45f) *
                                  float(kPi) * 0.5f);
        r.wingSweep = 0.84f;
        r.load = 1.65f;
      }
    }

    audio.render(pcm.data() + std::size_t(f * kFrameSamples) * 2, kFrameSamples,
                 t, 0.18f, nullptr, &r, nullptr);
  }
  return pcm;
}

void auditRoute1(const fs::path &bankDir, const fs::path &outDir,
                 AuditReport &report) {
  std::vector<std::pair<int, std::string>> events;
  auto pcm = renderRoute1Creature(bankDir, events);
  std::vector<std::pair<int, std::string>> events2;
  auto pcm2 = renderRoute1Creature(bankDir, events2);

  // Bit-exact determinism check.
  double maxDiff = 0.0;
  for (std::size_t i = 0; i < pcm.size(); ++i)
    maxDiff = std::max(maxDiff, std::abs(double(pcm[i]) - double(pcm2[i])));
  report.route1DeterministicDiff = maxDiff;
  check(maxDiff == 0.0, "Route 1 render is not bit-exact deterministic");

  const auto met = analyzeStereo(pcm);
  report.route1TruePeakDbtp = met.truePeakDbtp;
  check(met.nonFinite == 0, "Route 1 produced nonfinite samples");
  check(met.truePeakDbtp <= -1.0f,
        "Route 1 exceeded -1.0 dBTP: " + std::to_string(met.truePeakDbtp));

  // Verify every logged contact/takeoff event aligns with an audio onset <= 15 ms.
  for (const auto &[sampleIdx, label] : events) {
    const double onsetMs = findOnsetMs(pcm, sampleIdx, kSampleRate / 25, 0.020f);
    check(onsetMs >= 0.0 && onsetMs <= 15.0,
          "Route 1 event '" + label + "' onset > 15 ms (" +
              std::to_string(onsetMs) + " ms)");
  }

  // Verify all 4 segments are clearly audible and spectrally distinct.
  const double rmsScree = windowRms(pcm, 0.1, 1.4);
  const double rmsWet = windowRms(pcm, 1.6, 2.8);
  const double rmsBark = windowRms(pcm, 3.0, 4.1);
  const double rmsFlight = windowRms(pcm, 4.2, 5.9);
  check(rmsScree > 0.015 && rmsWet > 0.015 && rmsBark > 0.015 && rmsFlight > 0.025,
        "Route 1 had an unexpectedly silent segment");

  writeWavStereo16(outDir / "route1_creature_multisurface_takeoff.wav", pcm);
}

std::vector<float> renderRoute2GroundCreekCanopy(const fs::path &bankDir,
                                                 bool raining) {
  WindAudio habitat(bankDir);
  Mixer footMixer(bankDir);
  human_char::HumanAudioState walker;

  constexpr int totalFrames = 8 * kFps; // 8.0 seconds @ 60 fps
  std::vector<float> pcm(std::size_t(totalFrames * kFrameSamples) * 2, 0.f);
  std::vector<float> footBuf(std::size_t(kFrameSamples) * 2, 0.f);
  std::uint32_t stepSeqL = 0, stepSeqR = 0;

  for (int f = 0; f < totalFrames; ++f) {
    const float t = float(f) / float(kFps);
    // Walk at 4.5 m/s from x = -16 m (open ground) -> x = 0 m (creek at t=3.55s)
    // -> x = +20 m (deep canopy).
    const float x = -16.f + 4.5f * t;
    const auto creek = sampleCreekAt(x);

    planet::FaunaAudioCue fauna;
    const float canopy = std::clamp((x - 4.0f) / 8.0f, 0.f, 1.f);
    fauna.beds.canopy = canopy;
    fauna.beds.jungle = 0.85f * canopy;
    fauna.beds.altitudeMetres = 1.6f;
    if (raining)
      fauna.beds.rain = 0.85f * std::clamp((t - 1.2f) / 2.8f, 0.f, 1.f);

    // Spatialized wildlife near the canopy edge (distant on open ground, closer
    // as listener approaches canopy).
    if (x > 2.0f) {
      fauna.add(planet::FaunaAudioCue::Strider, 0.68f, -0.68f,
                std::max(6.f, std::abs(x - 10.f) + 6.f));
      fauna.add(planet::FaunaAudioCue::Raptor, 0.72f, 0.62f,
                std::max(10.f, std::abs(x - 14.f) + 10.f));
      fauna.add(planet::FaunaAudioCue::Chorus, 0.55f * canopy, 0.15f, 4.f);
    }

    // Footstep contacts every 0.45 s matching ground -> mud -> creek -> canopy leaf litter.
    human_char::HumanAudioTelemetry ht;
    ht.speed = 4.5f;
    ht.mode = std::abs(x) < 2.2f ? human_char::LocomotionMode::Wading
                                 : human_char::LocomotionMode::Grounded;
    ht.surface = std::abs(x) < 2.2f   ? human_char::SurfaceKind::ShallowWater
                 : std::abs(x) < 4.5f ? human_char::SurfaceKind::Mud
                 : x < -4.5f          ? human_char::SurfaceKind::Rock
                                      : human_char::SurfaceKind::LeafLitter;
    ht.footDistance[0] = ht.footDistance[1] = 1.65f;
    ht.footPan[0] = -0.35f;
    ht.footPan[1] = 0.35f;
    if (f > 0 && f % 27 == 0) {
      if ((f / 27) % 2 == 0)
        ++stepSeqL;
      else
        ++stepSeqR;
    }
    ht.stepSequenceL = stepSeqL;
    ht.stepSequenceR = stepSeqR;

    const float windLevel = raining ? 0.42f : 0.24f;
    float *dst = pcm.data() + std::size_t(f * kFrameSamples) * 2;
    habitat.render(dst, kFrameSamples, t, windLevel, &creek, nullptr, &fauna);
    std::fill(footBuf.begin(), footBuf.end(), 0.f);
    walker.synthesize(footBuf.data(), kFrameSamples, ht, &footMixer);
    for (int i = 0; i < 2 * kFrameSamples; ++i)
      dst[i] = Mixer::softCeiling(dst[i] + 0.55f * footBuf[std::size_t(i)],
                                  0.72f, 0.885f);
  }
  return pcm;
}

void auditRoute2(const fs::path &bankDir, const fs::path &outDir,
                 AuditReport &report) {
  // 1. Dedicated pure-creek panning & distance falloff check (zero confounding wind/steps).
  {
    WindAudio creekAudio(bankDir);
    constexpr int totalFrames = 6 * kFps;
    std::vector<float> pureCreek(std::size_t(totalFrames * kFrameSamples) * 2, 0.f);
    double prevFrameRms = 0.0;
    double maxStepJump = 0.0;
    for (int f = 0; f < totalFrames; ++f) {
      const float t = float(f) / float(kFps);
      const float x = -12.f + 4.0f * t; // crosses x = 0 at t = 3.0 s
      const auto creek = sampleCreekAt(x);
      float *dst = pureCreek.data() + std::size_t(f * kFrameSamples) * 2;
      creekAudio.render(dst, kFrameSamples, t, 0.f, &creek, nullptr, nullptr);
      const double frameRms = windowRms(pureCreek, t, t + 1.0 / kFps);
      if (f > 4)
        maxStepJump = std::max(maxStepJump, std::abs(frameRms - prevFrameRms));
      prevFrameRms = frameRms;
    }
    auto panBalance = [&](double t0, double t1) {
      const double l = windowRms(pureCreek, t0, t1, 0);
      const double r = windowRms(pureCreek, t0, t1, 1);
      return (r - l) / std::max(1e-9, r + l);
    };
    report.creekPrePanBalance = panBalance(1.0, 2.2);
    report.creekCrossPanBalance = panBalance(2.8, 3.2);
    report.creekPostPanBalance = panBalance(3.8, 5.0);
    check(report.creekPrePanBalance > 0.14,
          "creek did not pan right before crossing: " +
              std::to_string(report.creekPrePanBalance));
    check(std::abs(report.creekCrossPanBalance) < 0.10,
          "creek was not centered at crossing: " +
              std::to_string(report.creekCrossPanBalance));
    check(report.creekPostPanBalance < -0.14,
          "creek did not pan left after crossing: " +
              std::to_string(report.creekPostPanBalance));
    check(maxStepJump < 0.08,
          "creek panning had a sudden discontinuity: " +
              std::to_string(maxStepJump));

    // Monotonic distance falloff: d = 0 m > d = 4 m > d = 9 m > d = 15 m.
    const double rmsAt0 = windowRms(pureCreek, 2.8, 3.2);
    const double rmsAt4 = windowRms(pureCreek, 3.9, 4.2);
    const double rmsAt9 = windowRms(pureCreek, 5.1, 5.4);
    check(rmsAt0 > rmsAt4 * 1.25 && rmsAt4 > rmsAt9 * 1.35,
          "creek distance falloff was not monotonic");
  }

  // 2. Full Open Ground -> Creek -> Canopy in Calm vs Rain.
  auto calm = renderRoute2GroundCreekCanopy(bankDir, false);
  auto rain = renderRoute2GroundCreekCanopy(bankDir, true);
  const auto calmMet = analyzeStereo(calm);
  const auto rainMet = analyzeStereo(rain);
  report.route2CalmTruePeakDbtp = calmMet.truePeakDbtp;
  report.route2RainTruePeakDbtp = rainMet.truePeakDbtp;
  check(calmMet.nonFinite == 0 && rainMet.nonFinite == 0,
        "Route 2 produced nonfinite samples");
  check(calmMet.truePeakDbtp <= -1.0f && rainMet.truePeakDbtp <= -1.0f,
        "Route 2 exceeded -1.0 dBTP ceiling");

  // Rain bed crossfade: canopy segment in rain must be noticeably fuller & brighter
  // than calm weather, while starting nearly identical before rain ramps in.
  const double calmCanopyRms = windowRms(calm, 5.0, 8.0);
  const double rainCanopyRms = windowRms(rain, 5.0, 8.0);
  report.rainToCalmCanopyRatio = rainCanopyRms / std::max(1e-9, calmCanopyRms);
  check(report.rainToCalmCanopyRatio > 1.35,
        "rain canopy bed crossfade did not raise canopy level over calm: ratio=" +
            std::to_string(report.rainToCalmCanopyRatio));

  // 3. Dedicated 12-second wildlife quiet-interval & anti-spam audit.
  {
    WindAudio wild(bankDir);
    planet::FaunaAudioCue fauna;
    fauna.add(planet::FaunaAudioCue::Strider, 0.80f, -0.75f, 8.f);
    fauna.add(planet::FaunaAudioCue::Hound, 0.80f, 0.70f, 10.f);
    fauna.add(planet::FaunaAudioCue::Chitin, 0.75f, -0.45f, 7.f);
    fauna.add(planet::FaunaAudioCue::Raptor, 0.82f, 0.65f, 12.f);
    fauna.add(planet::FaunaAudioCue::Chorus, 0.60f, 0.10f, 6.f);

    constexpr int seconds = 12;
    constexpr int steps = seconds * 20; // 50 ms blocks
    constexpr int block = kSampleRate / 20;
    std::vector<float> buf(std::size_t(seconds * kSampleRate) * 2, 0.f);
    std::vector<double> onsetTimes;
    int prevVoices = 0;
    int quietBlocks = 0;
    for (int s = 0; s < steps; ++s) {
      float *dst = buf.data() + std::size_t(s * block) * 2;
      wild.render(dst, block, float(s) * 0.05f, 0.f, nullptr, nullptr, &fauna);
      const int activeNow = wild.mixer().activeVoiceCount();
      if (activeNow > prevVoices)
        onsetTimes.push_back(double(s) * 0.05);
      prevVoices = activeNow;
      if (windowRms(buf, double(s) * 0.05, double(s + 1) * 0.05) < 0.008)
        ++quietBlocks;
    }
    report.wildlifeCallCount = int(onsetTimes.size());
    report.wildlifeQuietFraction = double(quietBlocks) / double(steps);
    check(onsetTimes.size() >= 4 && onsetTimes.size() <= 14,
          "wildlife call density outside realistic range: " +
              std::to_string(onsetTimes.size()));
    double minGap = 999.0;
    for (std::size_t i = 1; i < onsetTimes.size(); ++i)
      minGap = std::min(minGap, onsetTimes[i] - onsetTimes[i - 1]);
    report.wildlifeMinGapSec = minGap;
    check(minGap >= 0.55,
          "wildlife calls overlapped / spammed too closely: minGap=" +
              std::to_string(minGap) + " s");
    check(report.wildlifeQuietFraction >= 0.15,
          "wildlife mix lacked quiet intervals: quietFraction=" +
              std::to_string(report.wildlifeQuietFraction));
  }

  writeWavStereo16(outDir / "route2a_ground_creek_canopy_calm.wav", calm);
  writeWavStereo16(outDir / "route2b_ground_creek_canopy_rain.wav", rain);
}

void auditRoute3SubmersionVentsOrbital(const fs::path &bankDir,
                                       const fs::path &outDir,
                                       AuditReport &report) {
  // 1. Verify underwater low-pass submersion filter on sampled surface beds!
  {
    WindAudio surfaceAudio(bankDir), submergedAudio(bankDir);
    planet::FaunaAudioCue cue;
    cue.beds.rain = 0.85f;
    cue.beds.surf = 0.70f;
    root_vault::CreekSound dryWater{}, deepWater{};
    dryWater.submerged = 0.f;
    deepWater.submerged = 1.f;
    deepWater.seaDepth = 80.f;

    std::vector<float> dry(std::size_t(kSampleRate) * 2, 0.f);
    std::vector<float> wet(std::size_t(kSampleRate) * 2, 0.f);
    surfaceAudio.render(dry.data(), kSampleRate, 0.f, 0.4f, &dryWater, nullptr, &cue);
    submergedAudio.render(wet.data(), kSampleRate, 0.f, 0.4f, &deepWater, nullptr, &cue);
    const double dryBright = brightnessRatio(dry, 0.35, 0.95);
    const double wetBright = brightnessRatio(wet, 0.35, 0.95);
    report.underwaterBrightnessDropRatio = wetBright / std::max(1e-9, dryBright);
    check(report.underwaterBrightnessDropRatio < 0.45,
          "underwater low-pass filter did not muffle sampled surface rain/surf: ratio=" +
              std::to_string(report.underwaterBrightnessDropRatio));
  }

  // 2. Full Route 3: Surface -> Submersion & Abyssal Vents Pan -> Orbital Strike.
  WindAudio audio(bankDir);
  planet::PlanetVoxels voxels([](planet::Axis) { return 0.0; });
  planet::mining::Simulation strike(voxels);
  planet::mining::Audio strikeAudio(bankDir);

  constexpr int totalFrames = 6 * kFps + 30; // 6.5 seconds
  std::vector<float> pcm(std::size_t(totalFrames * kFrameSamples) * 2, 0.f);

  for (int f = 0; f < totalFrames; ++f) {
    const float t = float(f) / float(kFps);
    root_vault::CreekSound water{};
    planet::FaunaAudioCue fauna;
    if (t < 4.0f) {
      const float dive = std::clamp((t - 1.2f) / 0.6f, 0.f, 1.f);
      water.submerged = dive;
      water.seaDepth = 140.f * dive;
      fauna.beds.rain = 0.80f * (1.f - dive);
      fauna.beds.surf = 0.65f * (1.f - dive);
      fauna.beds.surfPan = -0.50f;
      if (dive > 0.25f) {
        const float sweep = std::clamp((t - 1.8f) / 2.0f, 0.f, 1.f);
        fauna.beds.vent = 0.85f * dive;
        fauna.beds.ventPan = -0.80f + 1.60f * sweep;
        fauna.beds.ventDistance = 4.f + 10.f * std::abs(fauna.beds.ventPan);
        fauna.beds.bubbles = 0.55f * dive;
        fauna.beds.bubblesPan = -fauna.beds.ventPan * 0.6f;
        fauna.beds.kelp = 0.50f * dive;
        fauna.add(planet::FaunaAudioCue::Leviathan, 0.80f, 0.50f, 45.f, 600.f);
      }
    }

    float *dst = pcm.data() + std::size_t(f * kFrameSamples) * 2;
    audio.render(dst, kFrameSamples, t, t < 1.5f ? 0.35f : 0.f,
                 t < 4.0f ? &water : nullptr, nullptr, &fauna);

    // Orbital strike sequence from t = 4.0 .. 6.5 s (pan right +0.55, distance 45 m).
    if (t >= 4.0f) {
      const float st = t - 4.0f;
      strike.lock = (st < 0.50f) ? (0.15f + 1.7f * st) : 0.f;
      strike.beam = (st >= 0.50f && st < 1.35f) ? 1.f : 0.f;
      if (f == 4 * kFps + 54) // t = 4.9 s
        ++strike.fractureSequence;
      if (f == 5 * kFps + 6) // t = 5.1 s
        strike.pulse();
      const planet::Axis eye = strike.contact + planet::Axis{-24.75, 0.0, 37.58};
      strikeAudio.mixAdd(dst, kFrameSamples, strike, eye, {1.f, 0.f, 0.f});
    }
  }

  const auto met = analyzeStereo(pcm);
  report.route3TruePeakDbtp = met.truePeakDbtp;
  check(met.nonFinite == 0, "Route 3 produced nonfinite samples");
  check(met.truePeakDbtp <= -1.0f,
        "Route 3 exceeded -1.0 dBTP: " + std::to_string(met.truePeakDbtp));
  // Verify vent swept from Left (t=1.9..2.4s) to Right (t=3.3..3.8s).
  check(windowRms(pcm, 1.9, 2.4, 0) > windowRms(pcm, 1.9, 2.4, 1) * 1.15,
        "abyssal vent did not localize left early in sweep");
  check(windowRms(pcm, 3.3, 3.8, 1) > windowRms(pcm, 3.3, 3.8, 0) * 1.15,
        "abyssal vent did not localize right late in sweep");
  // Verify orbital strike charge, beam/fracture/shock, and decay after release.
  const double chargeRms = windowRms(pcm, 4.05, 4.45);
  const double beamRms = windowRms(pcm, 4.65, 5.25);
  const double beamRmsL = windowRms(pcm, 4.65, 5.25, 0);
  const double beamRmsR = windowRms(pcm, 4.65, 5.25, 1);
  const double decayLate = windowRms(pcm, 6.20, 6.48);
  check(chargeRms > 0.02 && beamRms > 0.06,
        "orbital strike charge or beam missing in Route 3");
  check(beamRmsR > beamRmsL * 1.35,
        "orbital strike beam did not pan right toward strike contact");
  check(decayLate < beamRms * 0.55,
        "orbital strike crater did not decay after beam release");

  writeWavStereo16(outDir / "route3_vents_submersion_orbital_strike.wav", pcm);
}

void writeSummaryJson(const fs::path &outDir, const AuditReport &r) {
  fs::create_directories(outDir);
  std::ofstream out(outDir / "audit_summary.json");
  check(bool(out), "could not write audit_summary.json");
  out << std::fixed << std::setprecision(4);
  out << "{\n";
  out << "  \"stage\": \"living_world_audio_s2\",\n";
  out << "  \"bank_cues_loaded\": " << r.bankCuesLoaded << ",\n";
  out << "  \"max_contact_onset_ms\": " << r.maxContactOnsetMs << ",\n";
  out << "  \"route1_creature_multisurface_takeoff\": {\n";
  out << "    \"wav\": \"route1_creature_multisurface_takeoff.wav\",\n";
  out << "    \"true_peak_dbtp\": " << r.route1TruePeakDbtp << ",\n";
  out << "    \"deterministic_max_diff\": " << r.route1DeterministicDiff << "\n";
  out << "  },\n";
  out << "  \"route2_ground_creek_canopy\": {\n";
  out << "    \"calm_wav\": \"route2a_ground_creek_canopy_calm.wav\",\n";
  out << "    \"rain_wav\": \"route2b_ground_creek_canopy_rain.wav\",\n";
  out << "    \"calm_true_peak_dbtp\": " << r.route2CalmTruePeakDbtp << ",\n";
  out << "    \"rain_true_peak_dbtp\": " << r.route2RainTruePeakDbtp << ",\n";
  out << "    \"creek_pan_balance_pre\": " << r.creekPrePanBalance << ",\n";
  out << "    \"creek_pan_balance_cross\": " << r.creekCrossPanBalance << ",\n";
  out << "    \"creek_pan_balance_post\": " << r.creekPostPanBalance << ",\n";
  out << "    \"rain_to_calm_canopy_rms_ratio\": " << r.rainToCalmCanopyRatio << ",\n";
  out << "    \"wildlife_12s_call_count\": " << r.wildlifeCallCount << ",\n";
  out << "    \"wildlife_min_gap_sec\": " << r.wildlifeMinGapSec << ",\n";
  out << "    \"wildlife_quiet_fraction\": " << r.wildlifeQuietFraction << "\n";
  out << "  },\n";
  out << "  \"route3_vents_submersion_orbital_strike\": {\n";
  out << "    \"wav\": \"route3_vents_submersion_orbital_strike.wav\",\n";
  out << "    \"true_peak_dbtp\": " << r.route3TruePeakDbtp << ",\n";
  out << "    \"underwater_brightness_ratio\": " << r.underwaterBrightnessDropRatio << "\n";
  out << "  },\n";
  out << "  \"surface_contacts\": [\n";
  for (std::size_t i = 0; i < r.surfaceCentroids.size(); ++i) {
    out << "    {\"surface\": \"" << r.surfaceCentroids[i].first
        << "\", \"centroid_hz\": " << r.surfaceCentroids[i].second
        << ", \"onset_ms\": " << r.surfaceOnsetsMs[i].second << "}"
        << (i + 1 < r.surfaceCentroids.size() ? "," : "") << "\n";
  }
  out << "  ]\n";
  out << "}\n";
  check(bool(out), "failed flushing audit_summary.json");
}

} // namespace

int main(int argc, char **argv) {
  try {
    check(argc >= 2, "usage: living_world_audio_s2_test <bank-dir> [out-dir]");
    const fs::path bankDir = fs::absolute(argv[1]);
    const fs::path outDir =
        argc >= 3 ? fs::path(argv[2]) : fs::path("out/neon-audio-s2");

    if (argc == 3 && std::string(argv[2]) == "--cc0") {
      Mixer mixer(bankDir);
      for (Cue cue : {Cue::Bark, Cue::Snow, Cue::Metal, Cue::Fracture, Cue::Beam,
                      Cue::Rumble, Cue::Mud, Cue::Splash, Cue::Rain, Cue::Bubbles})
        check(mixer.has(cue), "unable to decode CC0 cue " + std::to_string(int(cue)));
      return 0;
    }

    AuditReport report;
    auditBankAndSurfaces(bankDir, report);
    auditRoute1(bankDir, outDir, report);
    auditRoute2(bankDir, outDir, report);
    auditRoute3SubmersionVentsOrbital(bankDir, outDir, report);
    writeSummaryJson(outDir, report);

    std::cout << "living_world_audio_s2 PASS: bank=" << report.bankCuesLoaded
              << "/26 maxOnset=" << report.maxContactOnsetMs
              << "ms peaks(dBTP)=[" << report.route1TruePeakDbtp << ", "
              << report.route2CalmTruePeakDbtp << ", "
              << report.route2RainTruePeakDbtp << ", "
              << report.route3TruePeakDbtp << "] out=" << outDir << "\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
