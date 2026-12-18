#include "graphics_settings.hpp"
#include "playtest_telemetry.hpp"
#include "test_temp.hpp"
#include "playtest_voice.hpp"
#include <SDL3/SDL.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <json-c/json.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void require(bool cond, const std::string &msg) {
  if (!cond)
    throw std::runtime_error("FAILED: " + msg);
}

uint16_t readU16LE(const std::vector<uint8_t> &b, size_t off) {
  return uint16_t(uint16_t(b[off]) | (uint16_t(b[off + 1]) << 8));
}

uint32_t readU32LE(const std::vector<uint8_t> &b, size_t off) {
  return uint32_t(b[off]) | (uint32_t(b[off + 1]) << 8) |
         (uint32_t(b[off + 2]) << 16) | (uint32_t(b[off + 3]) << 24);
}

std::vector<uint8_t> readBinary(const fs::path &p) {
  std::ifstream in(p, std::ios::binary);
  require(in.is_open(), "open binary file " + p.string());
  return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)),
                              std::istreambuf_iterator<char>());
}

std::string readText(const fs::path &p) {
  std::ifstream in(p);
  require(in.is_open(), "open text file " + p.string());
  return std::string((std::istreambuf_iterator<char>(in)),
                     std::istreambuf_iterator<char>());
}

using JsonPtr = std::unique_ptr<json_object, decltype(&json_object_put)>;

JsonPtr parseJsonString(const std::string &s, const std::string &label) {
  json_tokener_error jerr = json_tokener_success;
  json_object *raw = json_tokener_parse_verbose(s.c_str(), &jerr);
  require(raw != nullptr && jerr == json_tokener_success,
          "parse JSON (" + label + "): " + json_tokener_error_desc(jerr));
  return JsonPtr(raw, json_object_put);
}

json_object *requireField(json_object *obj, const char *key,
                          const std::string &ctx) {
  json_object *val = nullptr;
  require(json_object_object_get_ex(obj, key, &val) && val != nullptr,
          "missing key '" + std::string(key) + "' in " + ctx);
  return val;
}

void verifyWavFile(const fs::path &path, const std::vector<int16_t> &expected,
                   uint32_t expectedRate) {
  auto bytes = readBinary(path);
  const uint32_t expectedDataBytes = uint32_t(expected.size() * 2u);
  require(bytes.size() == 44u + expectedDataBytes,
          "WAV byte length mismatch for " + path.string());
  require(std::memcmp(bytes.data() + 0, "RIFF", 4) == 0, "RIFF tag");
  require(readU32LE(bytes, 4) == 36u + expectedDataBytes, "RIFF chunk size");
  require(std::memcmp(bytes.data() + 8, "WAVE", 4) == 0, "WAVE tag");
  require(std::memcmp(bytes.data() + 12, "fmt ", 4) == 0, "fmt tag");
  require(readU32LE(bytes, 16) == 16u, "fmt chunk size");
  require(readU16LE(bytes, 20) == 1u, "PCM format");
  require(readU16LE(bytes, 22) == 1u, "mono channels");
  require(readU32LE(bytes, 24) == expectedRate, "sample rate");
  require(readU32LE(bytes, 28) == expectedRate * 2u, "byte rate");
  require(readU16LE(bytes, 32) == 2u, "block align");
  require(readU16LE(bytes, 34) == 16u, "bits per sample");
  require(std::memcmp(bytes.data() + 36, "data", 4) == 0, "data tag");
  require(readU32LE(bytes, 40) == expectedDataBytes, "data byte count");

  for (size_t i = 0; i < expected.size(); ++i) {
    const int16_t got = static_cast<int16_t>(readU16LE(bytes, 44u + i * 2u));
    require(got == expected[i], "PCM sample mismatch at " + std::to_string(i));
  }
}

void testWavWriter(const fs::path &root) {
  std::vector<int16_t> pcm(8000);
  for (size_t i = 0; i < pcm.size(); ++i) {
    double t = double(i) / 16000.0;
    pcm[i] = static_cast<int16_t>(std::lround(14000.0 * std::sin(2.0 * 3.14159265358979323846 * 440.0 * t)));
  }
  fs::path wavPath = root / "standalone_tone.wav";
  std::string err;
  require(playtest::writeWav16Mono(wavPath, pcm, 16000u, &err),
          "writeWav16Mono: " + err);
  verifyWavFile(wavPath, pcm, 16000u);
}

void testTelemetryAndVoiceSession(const fs::path &root) {
  fs::path sessionDir = root / "session_full";

  playtest::SystemSpecs specs =
      playtest::collectSystemSpecsBase(nullptr, 1920, 1080, "TestPlayer");
  specs.glVendor = "TestVendor";
  specs.glRenderer = "TestGPU RTX 5090";
  specs.glVersion = "4.6.0 Test";
  specs.glslVersion = "4.60 Test";
  specs.gpuVramMb = 32768;
  specs.displayWidth = 2560;
  specs.displayHeight = 1440;
  specs.displayRefreshHz = 144.0;

  playtest::TelemetrySession telemetry;
  std::string err;
  require(telemetry.open(sessionDir, specs, &err),
          "TelemetrySession::open: " + err);

  // 1. Validate system_specs.json
  auto specsJson = parseJsonString(readText(sessionDir / "system_specs.json"),
                                   "system_specs.json");
  const char *specKeys[] = {
      "platform",     "cpu_cores",         "cpu_brand",      "ram_mb",
      "gl_vendor",    "gl_renderer",       "gl_version",     "glsl_version",
      "gpu_vram_mb",  "window_width",      "window_height",  "display_width",
      "display_height", "display_refresh_hz", "build_commit", "started_utc",
      "tester"};
  for (const char *k : specKeys)
    requireField(specsJson.get(), k, "system_specs.json");
  require(std::string(json_object_get_string(
              requireField(specsJson.get(), "tester", "specs"))) ==
              "TestPlayer",
          "tester name mismatch");
  require(json_object_get_int(
              requireField(specsJson.get(), "gpu_vram_mb", "specs")) == 32768,
          "gpu_vram_mb mismatch");

  // 2. Feed frames across 6 distinct places + hitch burst + teleport + voice note.
  auto makeState = [](const std::string &shot, const std::string &place,
                      const std::string &mode, double alt, double spd) {
    playtest::GameStateSnapshot st;
    st.shot = shot;
    st.place = place;
    st.mode = mode;
    st.radial = {0.1, 0.99, 0.1};
    st.altitudeM = alt;
    st.yaw = 1.25;
    st.pitch = -0.15;
    st.speedMps = spd;
    st.season = "autumn";
    st.weather = "clear";
    return st;
  };
  auto makeMetrics = [](double cpuMs, double gpuMs) {
    playtest::FrameMetrics m;
    m.frameCpuMs = cpuMs;
    m.frameGpuMs = gpuMs;
    double eff = std::max(cpuMs, gpuMs);
    m.fps = eff > 0.0 ? 1000.0 / eff : 0.0;
    m.passes = {{"terrain_heightfield", gpuMs * 0.35},
                {"clouds_atmosphere", gpuMs * 0.25},
                {"shadow_maps", gpuMs * 0.20}};
    return m;
  };

  // Steady samples across 6 places with known distinct frame times so worst 5 order is deterministic.
  struct SpotSpec {
    const char *shot;
    const char *place;
    double cpuMs;
    double gpuMs;
  };
  const SpotSpec spots[] = {
      {"planet-jungle", "Jungle Canopy", 12.0, 28.0},
      {"planet-desert", "Red Erg", 9.0, 14.0},
      {"ocean-reef", "Coral Shelf", 11.0, 22.0},
      {"planet-mountains", "Granite Ridge", 10.0, 18.0},
      {"world-falls", "Brackwater Falls", 15.0, 34.0},
      {"world-plains", "Calm Plains", 6.0, 8.0},
  };
  double t = 0.0;
  for (const auto &sp : spots) {
    auto st = makeState(sp.shot, sp.place, "Free Camera", 120.0, 35.0);
    telemetry.recordEvent("teleport", t, makeMetrics(sp.cpuMs, sp.gpuMs), st,
                          sp.shot);
    for (int i = 0; i < 6; ++i) {
      telemetry.recordFrame(t, makeMetrics(sp.cpuMs, sp.gpuMs), st);
      t += 0.25;
    }
  }

  // Burst of 8 hitch frames (>50 ms) inside a single 0.4-second span:
  // all 8 must be counted in hitch_count, at most 4 logged to telemetry.jsonl!
  auto hitchSpot = makeState("planet-jungle", "Hitch Gorge", "Cliff Runner",
                             42.0, 26.0);
  const double hitchBurstStart = t + 1.0;
  for (int i = 0; i < 8; ++i) {
    double ht = hitchBurstStart + double(i) * 0.05;
    telemetry.recordFrame(ht, makeMetrics(68.0 + double(i), 54.0), hitchSpot);
  }
  t = hitchBurstStart + 1.5;

  // Synthetic voice note with distinct start_state and end_state.
  playtest::VoiceRecorder voice;
  voice.init(sessionDir);
  auto voiceStartState = makeState("world-falls", "Brackwater Falls",
                                   "Human", 18.5, 4.2);
  auto voiceEndState = makeState("world-falls", "Brackwater Terrace",
                                 "Survey Bike", 21.0, 19.8);
  require(voice.startSyntheticRecording(t, makeMetrics(11.0, 15.0),
                                        voiceStartState, &telemetry),
          "startSyntheticRecording");
  require(voice.isRecording(), "voice.isRecording after start");
  require(voice.hudState().recording, "hud recording active");
  auto pendingShot = voice.consumePendingScreenshot();
  require(pendingShot.filename() == "clip_001.png",
          "pending screenshot filename");

  std::vector<int16_t> voicePcm(16000); // 1.0 s synthetic voice clip
  for (size_t i = 0; i < voicePcm.size(); ++i)
    voicePcm[i] = static_cast<int16_t>((int(i * 37) % 16000) - 8000);
  voice.pushSyntheticSamples(voicePcm);

  t += 1.0;
  require(voice.stopRecording(t, makeMetrics(12.0, 16.0), voiceEndState,
                              &telemetry, &err),
          "stopRecording: " + err);
  require(!voice.isRecording(), "voice stopped");
  require(voice.savedClipCount() == 1, "savedClipCount == 1");
  require(voice.hudState().toastText == "SAVED VOICE NOTE #1",
          "saved toast text");
  require(!voice.hudState().toastIsWarning, "saved toast not warning");
  require(voice.hudState().toastRemainingSec > 2.0, "saved toast duration");

  verifyWavFile(sessionDir / "clip_001.wav", voicePcm, 16000u);

  // Finalize session.
  require(telemetry.finalize(t, &err), "TelemetrySession::finalize: " + err);

  // 3. Validate telemetry.jsonl line by line.
  {
    std::ifstream in(sessionDir / "telemetry.jsonl");
    require(in.is_open(), "open telemetry.jsonl");
    std::string line;
    int lineCount = 0;
    int sampleEvents = 0, hitchEvents = 0, teleportEvents = 0,
        voiceStartEvents = 0, voiceStopEvents = 0;
    const char *reqKeys[] = {"t_sec",      "wall_utc",   "event",
                             "fps",        "frame_cpu_ms", "frame_gpu_ms",
                             "passes",     "shot",       "place",
                             "mode",       "radial",     "altitude_m",
                             "yaw",        "pitch",      "speed_mps",
                             "season",     "weather"};
    while (std::getline(in, line)) {
      if (line.empty())
        continue;
      ++lineCount;
      auto rec = parseJsonString(line, "telemetry.jsonl line " +
                                           std::to_string(lineCount));
      for (const char *k : reqKeys)
        requireField(rec.get(), k, "telemetry.jsonl");
      auto *rad = requireField(rec.get(), "radial", "telemetry.jsonl");
      require(json_object_is_type(rad, json_type_array) &&
                  json_object_array_length(rad) == 3,
              "radial is 3-element array");
      auto *passes = requireField(rec.get(), "passes", "telemetry.jsonl");
      require(json_object_is_type(passes, json_type_object),
              "passes is JSON object");
      std::string ev =
          json_object_get_string(requireField(rec.get(), "event", "telemetry"));
      if (ev == "sample")
        ++sampleEvents;
      else if (ev == "hitch")
        ++hitchEvents;
      else if (ev == "teleport")
        ++teleportEvents;
      else if (ev == "voice_start")
        ++voiceStartEvents;
      else if (ev == "voice_stop")
        ++voiceStopEvents;
    }
    require(lineCount > 0, "telemetry.jsonl non-empty");
    require(sampleEvents >= 5, "1 Hz periodic samples present");
    require(hitchEvents == 4,
            "hitch burst throttled to max 4/sec (got " +
                std::to_string(hitchEvents) + ")");
    require(teleportEvents == 6, "6 teleport events recorded");
    require(voiceStartEvents == 1, "1 voice_start event");
    require(voiceStopEvents == 1, "1 voice_stop event");
  }

  // 4. Validate voice_notes.jsonl start/end state binding.
  {
    std::ifstream in(sessionDir / "voice_notes.jsonl");
    require(in.is_open(), "open voice_notes.jsonl");
    std::string line;
    require(bool(std::getline(in, line)) && !line.empty(),
            "voice_notes.jsonl has entry");
    auto vn = parseJsonString(line, "voice_notes.jsonl");
    require(json_object_get_int(requireField(vn.get(), "clip_id", "vn")) == 1,
            "clip_id == 1");
    require(std::string(json_object_get_string(
                requireField(vn.get(), "wav_file", "vn"))) == "clip_001.wav",
            "wav_file");
    require(std::string(json_object_get_string(requireField(
                vn.get(), "screenshot_file", "vn"))) == "clip_001.png",
            "screenshot_file");
    require(std::abs(json_object_get_double(
                         requireField(vn.get(), "duration_sec", "vn")) -
                     1.0) < 0.01,
            "duration_sec == 1.0");
    auto *st0 = requireField(vn.get(), "start_state", "vn");
    auto *st1 = requireField(vn.get(), "end_state", "vn");
    require(std::string(json_object_get_string(
                requireField(st0, "place", "start_state"))) ==
                "Brackwater Falls",
            "start_state.place");
    require(std::string(json_object_get_string(
                requireField(st0, "mode", "start_state"))) == "Human",
            "start_state.mode");
    require(std::string(json_object_get_string(
                requireField(st1, "place", "end_state"))) ==
                "Brackwater Terrace",
            "end_state.place");
    require(std::string(json_object_get_string(
                requireField(st1, "mode", "end_state"))) == "Survey Bike",
            "end_state.mode");
  }

  // 5. Validate session_summary.json and summary.txt.
  {
    auto sum = parseJsonString(readText(sessionDir / "session_summary.json"),
                               "session_summary.json");
    require(json_object_get_int64(
                requireField(sum.get(), "total_frames", "summary")) == 44,
            "total_frames == 44");
    require(json_object_get_int64(
                requireField(sum.get(), "hitch_count", "summary")) == 8,
            "hitch_count == 8 (all hitches counted even when JSONL throttled)");
    require(json_object_get_int64(
                requireField(sum.get(), "voice_note_count", "summary")) == 1,
            "voice_note_count == 1");
    auto *fpsObj = requireField(sum.get(), "fps", "summary");
    requireField(fpsObj, "p50", "fps");
    requireField(fpsObj, "p95", "fps");
    requireField(fpsObj, "p99", "fps");
    auto *fmObj = requireField(sum.get(), "frame_ms", "summary");
    require(json_object_get_double(requireField(fmObj, "p95", "frame_ms")) >=
                50.0,
            "frame_ms.p95 reflects hitch burst");
    auto *worst = requireField(sum.get(), "worst_places", "summary");
    require(json_object_is_type(worst, json_type_array) &&
                json_object_array_length(worst) == 5,
            "worst_places capped at top 5");
    auto *first = json_object_array_get_idx(worst, 0);
    require(std::string(json_object_get_string(
                requireField(first, "place", "worst[0]"))) == "Hitch Gorge",
            "worst[0] is Hitch Gorge");
    auto *second = json_object_array_get_idx(worst, 1);
    require(std::string(json_object_get_string(
                requireField(second, "place", "worst[1]"))) ==
                "Brackwater Falls",
            "worst[1] is Brackwater Falls");

    std::string txt = readText(sessionDir / "summary.txt");
    require(txt.find("World Engine Playtest Summary") != std::string::npos,
            "summary.txt header");
    require(txt.find("Hitch Gorge") != std::string::npos,
            "summary.txt worst place");
    require(txt.find("Voice Notes:       1") != std::string::npos,
            "summary.txt voice note count");
  }
}

void testGraphicsSettingsEvent(const fs::path &root) {
  fs::path sessionDir = root / "session_graphics";
  playtest::SystemSpecs specs =
      playtest::collectSystemSpecsBase(nullptr, 1280, 720, "Laptop");
  playtest::TelemetrySession telemetry;
  std::string err;
  require(telemetry.open(sessionDir, specs, &err),
          "TelemetrySession::open (graphics): " + err);

  playtest::GameStateSnapshot st;
  st.shot = "planet";
  st.place = "Brackwater";
  st.mode = "Free Camera";
  playtest::FrameMetrics fm;
  fm.frameCpuMs = 9.0;
  fm.frameGpuMs = 14.0;
  fm.fps = 1000.0 / 14.0;

  auto settings = planet::graphics::GraphicsSettings::fromPreset(
      planet::graphics::QualityPreset::Low);
  require(settings.setRenderScale(0.75f), "render scale change");
  require(telemetry.recordGraphicsSettings(1.5, fm, st, settings.toJson()),
          "recordGraphicsSettings returns true");
  require(telemetry.recordGraphicsSettings(2.0, fm, st, "not json"),
          "recordGraphicsSettings keeps unparsable payloads");
  require(telemetry.finalize(-1.0, &err), "finalize (graphics): " + err);

  std::ifstream in(sessionDir / "telemetry.jsonl");
  std::string line;
  int graphicsRecords = 0;
  while (std::getline(in, line)) {
    if (line.empty())
      continue;
    auto rec = parseJsonString(line, "telemetry.jsonl graphics line");
    const std::string ev = json_object_get_string(
        requireField(rec.get(), "event", "graphics record"));
    if (ev != "graphics_settings")
      continue;
    json_object *payload = requireField(rec.get(), "settings", "graphics record");
    if (graphicsRecords == 0) {
      require(json_object_is_type(payload, json_type_object),
              "settings is a JSON object");
      require(std::string(json_object_get_string(
                  requireField(payload, "preset", "settings"))) == "Custom" ||
                  std::string(json_object_get_string(
                      requireField(payload, "preset", "settings"))) == "Low",
              "settings preset recorded");
      require(std::abs(json_object_get_double(requireField(
                  payload, "render_scale", "settings")) - 0.75) < 1e-6,
              "settings render_scale recorded");
      require(std::string(json_object_get_string(
                  requireField(rec.get(), "place", "graphics record"))) ==
                  "Brackwater",
              "graphics record carries game state");
    } else {
      require(json_object_is_type(payload, json_type_string),
              "unparsable settings kept as string");
    }
    ++graphicsRecords;
  }
  require(graphicsRecords == 2, "two graphics_settings records logged");
}

void testGracefulNoMic(const fs::path &root) {
  // Force SDL audio init to fail cleanly so the no-mic safety path is tested
  // deterministically even on machines with a physical microphone attached.
  SDL_SetHintWithPriority(SDL_HINT_AUDIO_DRIVER,
                          "nonexistent_audio_driver_for_playtest_test",
                          SDL_HINT_OVERRIDE);
  playtest::VoiceRecorder voice;
  voice.init(root / "no_mic_session");
  playtest::FrameMetrics fm;
  playtest::GameStateSnapshot st;
  st.shot = "planet";
  st.place = "Brackwater";
  std::string err;
  bool started = voice.startRecording(1.0, fm, st, nullptr, &err);
  require(!started, "startRecording returns false when no mic/driver");
  require(!voice.isRecording(), "not recording after failed open");
  require(voice.hudState().visible(), "no-mic HUD notice visible");
  require(voice.hudState().toastIsWarning, "no-mic toast marked warning");
  require(voice.hudState().toastText == "NO MICROPHONE DETECTED",
          "no-mic toast text: " + voice.hudState().toastText);
  require(voice.hudState().toastRemainingSec > 0.0, "no-mic toast timer > 0");
  // Pump past toast timeout and ensure notice clears cleanly.
  voice.pump(4.0);
  require(!voice.hudState().visible(), "no-mic toast clears after timeout");
  SDL_ResetHint(SDL_HINT_AUDIO_DRIVER);
}

} // namespace

int main() {
  fs::path root = test_temp::makeDir("outcrop_playtest_telemetry_test");
  std::error_code ec;

  testWavWriter(root);
  testTelemetryAndVoiceSession(root);
  testGraphicsSettingsEvent(root);
  testGracefulNoMic(root);

  fs::remove_all(root, ec);
  std::cout << "playtest_telemetry_test: PASS\n";
  return 0;
}
