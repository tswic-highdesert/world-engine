#pragma once
// Toggleable playtest voice feedback recorder built on SDL3's native audio
// recording stream (16 kHz, 16-bit mono PCM -> standard RIFF/WAV + paired
// screenshot + voice_notes.jsonl bound to exact start/end game states).
// Cross-platform (Linux + Windows MinGW-w64 / MSVC); zero external audio deps.

#include "playtest_telemetry.hpp"
#include <SDL3/SDL.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <json-c/json.h>
#include <memory>
#include <string>
#include <vector>

namespace playtest {

inline constexpr int kVoiceSampleRateHz = 16000;
inline constexpr int kVoiceChannels = 1;
inline constexpr size_t kVoiceMaxSamples =
    size_t(kVoiceSampleRateHz) * 600u; // 10-minute safety cap per clip.
inline constexpr double kVoiceSavedToastSec = 2.5;
inline constexpr double kVoiceWarningToastSec = 3.0;

struct VoiceHudState {
  bool recording = false;
  double elapsedSec = 0.0;
  std::string toastText;
  bool toastIsWarning = false;
  double toastRemainingSec = 0.0;

  bool visible() const noexcept {
    return recording || (toastRemainingSec > 0.0 && !toastText.empty());
  }
};

inline bool writeWav16Mono(const std::filesystem::path &path,
                           const std::vector<int16_t> &samples,
                           uint32_t sampleRate = uint32_t(kVoiceSampleRateHz),
                           std::string *error = nullptr) {
  if (sampleRate == 0) {
    if (error)
      *error = "Invalid WAV sample rate 0";
    return false;
  }
  if (!path.parent_path().empty()) {
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) {
      if (error)
        *error = "Cannot create WAV directory " + path.parent_path().string() +
                 ": " + ec.message();
      return false;
    }
  }
  const uint64_t dataBytes64 = uint64_t(samples.size()) * 2u;
  if (dataBytes64 > 0xFFFFFFFFu - 36u) {
    if (error)
      *error = "WAV payload exceeds 4 GB RIFF limit";
    return false;
  }
  const uint32_t dataBytes = uint32_t(dataBytes64);
  const uint32_t riffChunkSize = 36u + dataBytes;
  const uint16_t audioFormat = 1u; // PCM
  const uint16_t numChannels = 1u;
  const uint16_t bitsPerSample = 16u;
  const uint16_t blockAlign = uint16_t(numChannels * (bitsPerSample / 8u));
  const uint32_t byteRate = sampleRate * uint32_t(blockAlign);

  uint8_t header[44]{};
  auto put4 = [&](size_t off, const char tag[4]) {
    std::memcpy(header + off, tag, 4);
  };
  auto putU16 = [&](size_t off, uint16_t v) {
    header[off + 0] = uint8_t(v & 0xFFu);
    header[off + 1] = uint8_t((v >> 8) & 0xFFu);
  };
  auto putU32 = [&](size_t off, uint32_t v) {
    header[off + 0] = uint8_t(v & 0xFFu);
    header[off + 1] = uint8_t((v >> 8) & 0xFFu);
    header[off + 2] = uint8_t((v >> 16) & 0xFFu);
    header[off + 3] = uint8_t((v >> 24) & 0xFFu);
  };

  put4(0, "RIFF");
  putU32(4, riffChunkSize);
  put4(8, "WAVE");
  put4(12, "fmt ");
  putU32(16, 16u);
  putU16(20, audioFormat);
  putU16(22, numChannels);
  putU32(24, sampleRate);
  putU32(28, byteRate);
  putU16(32, blockAlign);
  putU16(34, bitsPerSample);
  put4(36, "data");
  putU32(40, dataBytes);

  std::ofstream out(path, std::ios::binary | std::ios::out | std::ios::trunc);
  if (!out.is_open()) {
    if (error)
      *error = "Failed to open WAV file for writing: " + path.string();
    return false;
  }
  out.write(reinterpret_cast<const char *>(header), sizeof(header));
  if (!samples.empty()) {
    std::vector<uint8_t> pcmBytes(samples.size() * 2u);
    for (size_t i = 0; i < samples.size(); ++i) {
      const uint16_t u = static_cast<uint16_t>(samples[i]);
      pcmBytes[i * 2u + 0u] = uint8_t(u & 0xFFu);
      pcmBytes[i * 2u + 1u] = uint8_t((u >> 8) & 0xFFu);
    }
    out.write(reinterpret_cast<const char *>(pcmBytes.data()),
              std::streamsize(pcmBytes.size()));
  }
  out.flush();
  if (!out) {
    if (error)
      *error = "Failed writing WAV payload: " + path.string();
    return false;
  }
  return true;
}

struct VoiceNoteRecord {
  int clipId = 0;
  std::string wavFile;
  std::string screenshotFile;
  double durationSec = 0.0;
  int sampleRateHz = kVoiceSampleRateHz;
  uint64_t sampleCount = 0;
  double startTSec = 0.0;
  double endTSec = 0.0;
  std::string startWallUtc;
  std::string endWallUtc;
  GameStateSnapshot startState;
  GameStateSnapshot endState;
};

inline bool appendVoiceNoteJsonl(const std::filesystem::path &jsonlPath,
                                 const VoiceNoteRecord &rec,
                                 std::string *error = nullptr) {
  if (!jsonlPath.parent_path().empty()) {
    std::error_code ec;
    std::filesystem::create_directories(jsonlPath.parent_path(), ec);
  }
  std::unique_ptr<json_object, decltype(&json_object_put)> obj(
      json_object_new_object(), json_object_put);
  json_object_object_add(obj.get(), "clip_id",
                         json_object_new_int(rec.clipId));
  json_object_object_add(obj.get(), "wav_file",
                         json_object_new_string(rec.wavFile.c_str()));
  json_object_object_add(obj.get(), "screenshot_file",
                         json_object_new_string(rec.screenshotFile.c_str()));
  json_object_object_add(obj.get(), "duration_sec",
                         json_object_new_double(sanitizeFinite(rec.durationSec)));
  json_object_object_add(obj.get(), "sample_rate_hz",
                         json_object_new_int(rec.sampleRateHz));
  json_object_object_add(obj.get(), "sample_count",
                         json_object_new_int64(int64_t(rec.sampleCount)));
  json_object_object_add(obj.get(), "start_t_sec",
                         json_object_new_double(sanitizeFinite(rec.startTSec)));
  json_object_object_add(obj.get(), "end_t_sec",
                         json_object_new_double(sanitizeFinite(rec.endTSec)));
  json_object_object_add(obj.get(), "start_wall_utc",
                         json_object_new_string(rec.startWallUtc.c_str()));
  json_object_object_add(obj.get(), "end_wall_utc",
                         json_object_new_string(rec.endWallUtc.c_str()));
  json_object_object_add(obj.get(), "start_state",
                         gameStateToJson(rec.startState));
  json_object_object_add(obj.get(), "end_state", gameStateToJson(rec.endState));

  const char *line = json_object_to_json_string_ext(
      obj.get(), JSON_C_TO_STRING_PLAIN | JSON_C_TO_STRING_NOSLASHESCAPE);
  if (!line) {
    if (error)
      *error = "Failed to serialize voice note JSONL";
    return false;
  }
  std::ofstream out(jsonlPath, std::ios::out | std::ios::app);
  if (!out.is_open()) {
    if (error)
      *error = "Failed to open " + jsonlPath.string();
    return false;
  }
  out << line << '\n';
  out.flush();
  if (!out) {
    if (error)
      *error = "Failed to write " + jsonlPath.string();
    return false;
  }
  return true;
}

class VoiceRecorder {
public:
  VoiceRecorder() = default;
  VoiceRecorder(const VoiceRecorder &) = delete;
  VoiceRecorder &operator=(const VoiceRecorder &) = delete;

  ~VoiceRecorder() { shutdown(); }

  void init(const std::filesystem::path &sessionDir) {
    shutdown();
    sessionDir_ = sessionDir;
    std::error_code ec;
    std::filesystem::create_directories(sessionDir_, ec);
    active_ = true;
    nextClipId_ = 1;
    savedClipCount_ = 0;
    hud_ = {};
  }

  bool active() const noexcept { return active_; }
  bool isRecording() const noexcept { return recording_; }
  int savedClipCount() const noexcept { return savedClipCount_; }
  const VoiceHudState &hudState() const noexcept { return hud_; }

  std::filesystem::path consumePendingScreenshot() {
    std::filesystem::path p = std::move(pendingScreenshotPath_);
    pendingScreenshotPath_.clear();
    return p;
  }

  bool toggle(double tSec, const FrameMetrics &metrics,
              const GameStateSnapshot &state,
              TelemetrySession *telemetry = nullptr,
              std::string *error = nullptr) {
    if (!active_)
      return false;
    if (recording_)
      return stopRecording(tSec, metrics, state, telemetry, error);
    return startRecording(tSec, metrics, state, telemetry, error);
  }

  bool startRecording(double tSec, const FrameMetrics &metrics,
                      const GameStateSnapshot &state,
                      TelemetrySession *telemetry = nullptr,
                      std::string *error = nullptr) {
    if (!active_ || recording_)
      return false;

    if (!audioSubSystemInit_)
      audioSubSystemInit_ = SDL_InitSubSystem(SDL_INIT_AUDIO);

    int devCount = 0;
    SDL_AudioDeviceID *devs =
        audioSubSystemInit_ ? SDL_GetAudioRecordingDevices(&devCount) : nullptr;
    if (devs)
      SDL_free(devs);

    if (!audioSubSystemInit_ || devCount <= 0) {
      setNoMicNotice(error, "No microphone detected");
      return false;
    }

    SDL_AudioSpec spec{};
    spec.format = SDL_AUDIO_S16;
    spec.channels = kVoiceChannels;
    spec.freq = kVoiceSampleRateHz;

    stream_ = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_RECORDING,
                                        &spec, nullptr, nullptr);
    if (!stream_) {
      setNoMicNotice(error, std::string("No microphone detected: ") +
                                SDL_GetError());
      return false;
    }
    if (!SDL_ResumeAudioStreamDevice(stream_)) {
      std::string errMsg =
          std::string("No microphone detected: ") + SDL_GetError();
      SDL_DestroyAudioStream(stream_);
      stream_ = nullptr;
      setNoMicNotice(error, errMsg);
      return false;
    }

    beginClipState(tSec, metrics, state, telemetry);
    return true;
  }

  // Headless / deterministic testing entry point (no physical mic required).
  bool startSyntheticRecording(double tSec, const FrameMetrics &metrics,
                               const GameStateSnapshot &state,
                               TelemetrySession *telemetry = nullptr) {
    if (!active_ || recording_)
      return false;
    beginClipState(tSec, metrics, state, telemetry);
    return true;
  }

  void pushSyntheticSamples(const std::vector<int16_t> &samples) {
    if (!recording_ || samples.empty())
      return;
    const size_t room =
        pcm_.size() < kVoiceMaxSamples ? (kVoiceMaxSamples - pcm_.size()) : 0u;
    const size_t count = std::min(room, samples.size());
    if (count > 0)
      pcm_.insert(pcm_.end(), samples.begin(),
                  samples.begin() + std::ptrdiff_t(count));
    hud_.elapsedSec = double(pcm_.size()) / double(kVoiceSampleRateHz);
  }

  void pump(double dt) {
    if (hud_.toastRemainingSec > 0.0) {
      hud_.toastRemainingSec =
          std::max(0.0, hud_.toastRemainingSec - std::max(0.0, dt));
      if (hud_.toastRemainingSec <= 0.0)
        hud_.toastText.clear();
    }
    if (!recording_) {
      hud_.recording = false;
      hud_.elapsedSec = 0.0;
      return;
    }
    drainStream();
    hud_.recording = true;
    const double wallElapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                      recStartClock_)
            .count();
    hud_.elapsedSec = std::max(0.0, wallElapsed);
  }

  bool stopRecording(double tSec, const FrameMetrics &metrics,
                     const GameStateSnapshot &endState,
                     TelemetrySession *telemetry = nullptr,
                     std::string *error = nullptr) {
    if (!recording_)
      return false;
    if (stream_) {
      SDL_PauseAudioStreamDevice(stream_);
      SDL_FlushAudioStream(stream_);
      drainStream();
      SDL_DestroyAudioStream(stream_);
      stream_ = nullptr;
    }

    const std::filesystem::path wavPath = sessionDir_ / activeWavName_;
    std::string wavErr;
    const bool wavOk =
        writeWav16Mono(wavPath, pcm_, uint32_t(kVoiceSampleRateHz), &wavErr);

    const double sampleDur = double(pcm_.size()) / double(kVoiceSampleRateHz);
    const double clockDur = std::max(0.0, tSec - startTSec_);
    const double durationSec = sampleDur > 0.0 ? sampleDur : clockDur;

    VoiceNoteRecord rec;
    rec.clipId = activeClipId_;
    rec.wavFile = activeWavName_;
    rec.screenshotFile = activeScreenshotName_;
    rec.durationSec = durationSec;
    rec.sampleRateHz = kVoiceSampleRateHz;
    rec.sampleCount = uint64_t(pcm_.size());
    rec.startTSec = startTSec_;
    rec.endTSec = std::max(startTSec_, sanitizeFinite(tSec));
    rec.startWallUtc = startWallUtc_;
    rec.endWallUtc = formatUtcIso8601();
    rec.startState = startState_;
    rec.endState = endState;

    std::string jsonErr;
    const bool jsonOk = appendVoiceNoteJsonl(
        sessionDir_ / "voice_notes.jsonl", rec, &jsonErr);

    recording_ = false;
    hud_.recording = false;
    hud_.elapsedSec = 0.0;
    pendingScreenshotPath_.clear();
    pcm_.clear();

    if (wavOk && jsonOk) {
      ++savedClipCount_;
      hud_.toastText =
          "SAVED VOICE NOTE #" + std::to_string(activeClipId_);
      hud_.toastIsWarning = false;
      hud_.toastRemainingSec = kVoiceSavedToastSec;
      if (telemetry) {
        telemetry->incrementVoiceNoteCount();
        telemetry->recordEvent("voice_stop", tSec, metrics, endState,
                               activeWavName_);
      }
      return true;
    }

    if (error)
      *error = !wavOk ? wavErr : jsonErr;
    hud_.toastText = "VOICE NOTE SAVE ERROR";
    hud_.toastIsWarning = true;
    hud_.toastRemainingSec = kVoiceWarningToastSec;
    return false;
  }

  void shutdown() {
    if (recording_) {
      FrameMetrics emptyMetrics{};
      stopRecording(startTSec_ + hud_.elapsedSec, emptyMetrics, startState_,
                    nullptr, nullptr);
    }
    if (stream_) {
      SDL_DestroyAudioStream(stream_);
      stream_ = nullptr;
    }
    if (audioSubSystemInit_) {
      SDL_QuitSubSystem(SDL_INIT_AUDIO);
      audioSubSystemInit_ = false;
    }
    active_ = false;
    recording_ = false;
    pendingScreenshotPath_.clear();
    pcm_.clear();
  }

private:
  void setNoMicNotice(std::string *error, const std::string &msg) {
    if (error)
      *error = msg;
    hud_.recording = false;
    hud_.elapsedSec = 0.0;
    hud_.toastText = "NO MICROPHONE DETECTED";
    hud_.toastIsWarning = true;
    hud_.toastRemainingSec = kVoiceWarningToastSec;
  }

  void beginClipState(double tSec, const FrameMetrics &metrics,
                      const GameStateSnapshot &state,
                      TelemetrySession *telemetry) {
    activeClipId_ = nextClipId_++;
    char base[32]{};
    std::snprintf(base, sizeof(base), "clip_%03d", activeClipId_);
    activeWavName_ = std::string(base) + ".wav";
    activeScreenshotName_ = std::string(base) + ".png";
    pendingScreenshotPath_ = sessionDir_ / activeScreenshotName_;

    startState_ = state;
    startTSec_ = std::max(0.0, sanitizeFinite(tSec));
    startWallUtc_ = formatUtcIso8601();
    recStartClock_ = std::chrono::steady_clock::now();
    pcm_.clear();
    pcm_.reserve(size_t(kVoiceSampleRateHz) * 10u);

    recording_ = true;
    hud_.recording = true;
    hud_.elapsedSec = 0.0;
    hud_.toastText.clear();
    hud_.toastRemainingSec = 0.0;

    if (telemetry) {
      telemetry->recordEvent("voice_start", startTSec_, metrics, state,
                             activeWavName_);
    }
  }

  void drainStream() {
    if (!stream_)
      return;
    int avail = SDL_GetAudioStreamAvailable(stream_);
    while (avail > 0) {
      int chunkBytes = std::min(avail, 16384);
      chunkBytes -= (chunkBytes % 2);
      if (chunkBytes <= 0)
        break;
      std::vector<int16_t> tmp(size_t(chunkBytes / 2));
      int got = SDL_GetAudioStreamData(stream_, tmp.data(), chunkBytes);
      if (got <= 0)
        break;
      const size_t gotSamples = size_t(got / 2);
      if (pcm_.size() < kVoiceMaxSamples) {
        const size_t take =
            std::min(gotSamples, kVoiceMaxSamples - pcm_.size());
        pcm_.insert(pcm_.end(), tmp.begin(),
                    tmp.begin() + std::ptrdiff_t(take));
      }
      avail = SDL_GetAudioStreamAvailable(stream_);
    }
  }

  std::filesystem::path sessionDir_;
  bool active_ = false;
  bool audioSubSystemInit_ = false;
  bool recording_ = false;
  SDL_AudioStream *stream_ = nullptr;
  int nextClipId_ = 1;
  int activeClipId_ = 0;
  std::string activeWavName_;
  std::string activeScreenshotName_;
  std::filesystem::path pendingScreenshotPath_;
  GameStateSnapshot startState_{};
  double startTSec_ = 0.0;
  std::string startWallUtc_;
  std::chrono::steady_clock::time_point recStartClock_{};
  std::vector<int16_t> pcm_;
  VoiceHudState hud_{};
  int savedClipCount_ = 0;
};

} // namespace playtest
