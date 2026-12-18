#pragma once
// Playtest telemetry & hardware/system-specs collector.
// Cross-platform (Linux GCC/Clang + Windows MinGW-w64 / MSVC): zero unguarded
// POSIX headers or APIs. Writes system_specs.json, telemetry.jsonl,
// session_summary.json, and summary.txt.

#include <SDL3/SDL.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <json-c/json.h>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#elif (defined(__GNUC__) || defined(__clang__)) &&                             \
    (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#endif

#ifndef OUTCROP_BUILD_COMMIT
#define OUTCROP_BUILD_COMMIT "unknown"
#endif

namespace playtest {

inline constexpr double kHitchThresholdMs = 50.0;
inline constexpr size_t kMaxHitchesPerSec = 4;
inline constexpr double kPeriodicSampleIntervalSec = 1.0;
inline constexpr size_t kMaxPassesPerRecord = 8;

inline double sanitizeFinite(double v, double fallback = 0.0) noexcept {
  return std::isfinite(v) ? v : fallback;
}

inline std::string formatUtcIso8601(
    std::chrono::system_clock::time_point tp =
        std::chrono::system_clock::now()) {
  std::time_t tt = std::chrono::system_clock::to_time_t(tp);
  std::tm tmBuf{};
#if defined(_WIN32)
  gmtime_s(&tmBuf, &tt);
#else
  gmtime_r(&tt, &tmBuf);
#endif
  auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                tp.time_since_epoch()) %
            1000;
  if (ms.count() < 0)
    ms += std::chrono::milliseconds(1000);
  char buf[80]{};
  std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ",
                tmBuf.tm_year + 1900, tmBuf.tm_mon + 1, tmBuf.tm_mday,
                tmBuf.tm_hour, tmBuf.tm_min, tmBuf.tm_sec, int(ms.count()));
  return std::string(buf);
}

inline std::string trimWhitespace(const std::string &s) {
  size_t start = 0;
  while (start < s.size() &&
         (s[start] == ' ' || s[start] == '\t' || s[start] == '\r' ||
          s[start] == '\n' || s[start] == '\0'))
    ++start;
  size_t end = s.size();
  while (end > start &&
         (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\r' ||
          s[end - 1] == '\n' || s[end - 1] == '\0'))
    --end;
  return s.substr(start, end - start);
}

inline std::string detectCpuBrand() {
  std::string brand;
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  int regs[4]{0, 0, 0, 0};
  __cpuid(regs, static_cast<int>(0x80000000u));
  unsigned int maxExt = static_cast<unsigned int>(regs[0]);
  if (maxExt >= 0x80000004u) {
    char buf[49]{};
    for (unsigned int i = 0; i < 3; ++i) {
      __cpuid(regs, static_cast<int>(0x80000002u + i));
      std::memcpy(buf + i * 16, regs, 16);
    }
    brand = trimWhitespace(std::string(buf, 48));
  }
#elif (defined(__GNUC__) || defined(__clang__)) &&                             \
    (defined(__x86_64__) || defined(__i386__))
  unsigned int maxExt = __get_cpuid_max(0x80000000u, nullptr);
  if (maxExt >= 0x80000004u) {
    char buf[49]{};
    for (unsigned int i = 0; i < 3; ++i) {
      unsigned int regs[4]{0, 0, 0, 0};
      if (__get_cpuid(0x80000002u + i, &regs[0], &regs[1], &regs[2], &regs[3]))
        std::memcpy(buf + i * 16, regs, 16);
    }
    brand = trimWhitespace(std::string(buf, 48));
  }
#endif
#if !defined(_WIN32)
  if (brand.empty()) {
    std::ifstream in("/proc/cpuinfo");
    std::string line;
    while (std::getline(in, line)) {
      auto colon = line.find(':');
      if (colon == std::string::npos)
        continue;
      std::string key = trimWhitespace(line.substr(0, colon));
      if (key == "model name" || key == "Hardware" || key == "Processor") {
        brand = trimWhitespace(line.substr(colon + 1));
        if (!brand.empty())
          break;
      }
    }
  }
#endif
  return brand.empty() ? std::string("unknown") : brand;
}

struct SystemSpecs {
  std::string platform = "unknown";
  int cpuCores = 0;
  std::string cpuBrand = "unknown";
  int ramMb = 0;
  std::string glVendor = "unknown";
  std::string glRenderer = "unknown";
  std::string glVersion = "unknown";
  std::string glslVersion = "unknown";
  int gpuVramMb = -1;
  int windowWidth = 0;
  int windowHeight = 0;
  int displayWidth = 0;
  int displayHeight = 0;
  double displayRefreshHz = 0.0;
  std::string buildCommit = OUTCROP_BUILD_COMMIT;
  std::string startedUtc;
  std::string tester;
};

inline SystemSpecs collectSystemSpecsBase(SDL_Window *win, int fallbackW,
                                          int fallbackH,
                                          const std::string &tester) {
  SystemSpecs s;
  const char *plat = SDL_GetPlatform();
  s.platform = plat ? plat : "unknown";
  s.cpuCores = SDL_GetNumLogicalCPUCores();
  s.cpuBrand = detectCpuBrand();
  s.ramMb = SDL_GetSystemRAM();
  s.windowWidth = fallbackW;
  s.windowHeight = fallbackH;
  if (win) {
    int pw = 0, ph = 0;
    if (SDL_GetWindowSizeInPixels(win, &pw, &ph) && pw > 0 && ph > 0) {
      s.windowWidth = pw;
      s.windowHeight = ph;
    } else if (SDL_GetWindowSize(win, &pw, &ph) && pw > 0 && ph > 0) {
      s.windowWidth = pw;
      s.windowHeight = ph;
    }
    SDL_DisplayID disp = SDL_GetDisplayForWindow(win);
    if (disp == 0)
      disp = SDL_GetPrimaryDisplay();
    if (disp != 0) {
      if (const SDL_DisplayMode *mode = SDL_GetCurrentDisplayMode(disp)) {
        s.displayWidth = mode->w;
        s.displayHeight = mode->h;
        s.displayRefreshHz = sanitizeFinite(double(mode->refresh_rate), 0.0);
      }
    }
  }
  s.buildCommit = OUTCROP_BUILD_COMMIT;
  s.startedUtc = formatUtcIso8601();
  s.tester = tester;
  return s;
}

#if defined(GL_VERSION)
inline void populateSystemSpecsGl(SystemSpecs &s) {
  auto glStr = [](GLenum e) -> std::string {
    const GLubyte *raw = glGetString(e);
    return raw ? std::string(reinterpret_cast<const char *>(raw))
               : std::string("unknown");
  };
  s.glVendor = glStr(GL_VENDOR);
  s.glRenderer = glStr(GL_RENDERER);
  s.glVersion = glStr(GL_VERSION);
#if defined(GL_SHADING_LANGUAGE_VERSION)
  s.glslVersion = glStr(GL_SHADING_LANGUAGE_VERSION);
#endif
  s.gpuVramMb = -1;
#if defined(GLEW_VERSION)
  if (glewIsSupported("GL_NVX_gpu_memory_info")) {
    constexpr GLenum kTotalVidmemNvx = 0x9048;
    GLint totalKb = 0;
    glGetIntegerv(kTotalVidmemNvx, &totalKb);
    if (glGetError() == GL_NO_ERROR && totalKb > 0)
      s.gpuVramMb = totalKb / 1024;
  } else if (glewIsSupported("GL_ATI_meminfo")) {
    constexpr GLenum kTextureFreeMemoryAti = 0x87FC;
    GLint info[4]{0, 0, 0, 0};
    glGetIntegerv(kTextureFreeMemoryAti, info);
    if (glGetError() == GL_NO_ERROR && info[0] > 0)
      s.gpuVramMb = info[0] / 1024;
  }
#endif
}

inline SystemSpecs collectSystemSpecs(SDL_Window *win, int fallbackW,
                                      int fallbackH,
                                      const std::string &tester) {
  SystemSpecs s = collectSystemSpecsBase(win, fallbackW, fallbackH, tester);
  populateSystemSpecsGl(s);
  return s;
}
#endif

inline bool writeSystemSpecsJson(const std::filesystem::path &path,
                                 const SystemSpecs &s,
                                 std::string *error = nullptr) {
  if (!path.parent_path().empty()) {
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) {
      if (error)
        *error = "Cannot create directory " + path.parent_path().string() +
                 ": " + ec.message();
      return false;
    }
  }
  std::unique_ptr<json_object, decltype(&json_object_put)> root(
      json_object_new_object(), json_object_put);
  json_object_object_add(root.get(), "platform",
                         json_object_new_string(s.platform.c_str()));
  json_object_object_add(root.get(), "cpu_cores",
                         json_object_new_int(s.cpuCores));
  json_object_object_add(root.get(), "cpu_brand",
                         json_object_new_string(s.cpuBrand.c_str()));
  json_object_object_add(root.get(), "ram_mb", json_object_new_int(s.ramMb));
  json_object_object_add(root.get(), "gl_vendor",
                         json_object_new_string(s.glVendor.c_str()));
  json_object_object_add(root.get(), "gl_renderer",
                         json_object_new_string(s.glRenderer.c_str()));
  json_object_object_add(root.get(), "gl_version",
                         json_object_new_string(s.glVersion.c_str()));
  json_object_object_add(root.get(), "glsl_version",
                         json_object_new_string(s.glslVersion.c_str()));
  json_object_object_add(root.get(), "gpu_vram_mb",
                         json_object_new_int(s.gpuVramMb));
  json_object_object_add(root.get(), "window_width",
                         json_object_new_int(s.windowWidth));
  json_object_object_add(root.get(), "window_height",
                         json_object_new_int(s.windowHeight));
  json_object_object_add(root.get(), "display_width",
                         json_object_new_int(s.displayWidth));
  json_object_object_add(root.get(), "display_height",
                         json_object_new_int(s.displayHeight));
  json_object_object_add(root.get(), "display_refresh_hz",
                         json_object_new_double(sanitizeFinite(s.displayRefreshHz)));
  json_object_object_add(root.get(), "build_commit",
                         json_object_new_string(s.buildCommit.c_str()));
  json_object_object_add(root.get(), "started_utc",
                         json_object_new_string(s.startedUtc.c_str()));
  json_object_object_add(root.get(), "tester",
                         json_object_new_string(s.tester.c_str()));

  if (json_object_to_file_ext(path.string().c_str(), root.get(),
                              JSON_C_TO_STRING_PRETTY |
                                  JSON_C_TO_STRING_NOSLASHESCAPE) != 0) {
    if (error)
      *error = "Failed to write system specs JSON to " + path.string();
    return false;
  }
  return true;
}

struct GameStateSnapshot {
  std::string shot;
  std::string place;
  std::string mode = "Free Camera";
  std::array<double, 3> radial{0.0, 1.0, 0.0};
  double altitudeM = 0.0;
  double yaw = 0.0;
  double pitch = 0.0;
  double speedMps = 0.0;
  std::string season = "unknown";
  std::string weather = "clear";
};

inline json_object *gameStateToJson(const GameStateSnapshot &st) {
  auto *obj = json_object_new_object();
  json_object_object_add(obj, "shot", json_object_new_string(st.shot.c_str()));
  json_object_object_add(obj, "place", json_object_new_string(st.place.c_str()));
  json_object_object_add(obj, "mode", json_object_new_string(st.mode.c_str()));
  auto *rad = json_object_new_array();
  for (double c : st.radial)
    json_object_array_add(rad, json_object_new_double(sanitizeFinite(c)));
  json_object_object_add(obj, "radial", rad);
  json_object_object_add(obj, "altitude_m",
                         json_object_new_double(sanitizeFinite(st.altitudeM)));
  json_object_object_add(obj, "yaw",
                         json_object_new_double(sanitizeFinite(st.yaw)));
  json_object_object_add(obj, "pitch",
                         json_object_new_double(sanitizeFinite(st.pitch)));
  json_object_object_add(obj, "speed_mps",
                         json_object_new_double(sanitizeFinite(st.speedMps)));
  json_object_object_add(obj, "season",
                         json_object_new_string(st.season.c_str()));
  json_object_object_add(obj, "weather",
                         json_object_new_string(st.weather.c_str()));
  return obj;
}

struct FrameMetrics {
  double fps = 0.0;
  double frameCpuMs = 0.0;
  double frameGpuMs = 0.0;
  std::vector<std::pair<std::string, double>> passes;
};

struct PlaceSummary {
  std::string place;
  uint64_t samples = 0;
  double p50Ms = 0.0;
  double p95Ms = 0.0;
  double p99Ms = 0.0;
  double maxMs = 0.0;
  double meanMs = 0.0;
  double meanFps = 0.0;
};

struct PercentileStats {
  double minVal = 0.0;
  double meanVal = 0.0;
  double p50 = 0.0;
  double p95 = 0.0;
  double p99 = 0.0;
  double maxVal = 0.0;
};

inline PercentileStats computePercentiles(std::vector<double> values) {
  PercentileStats st;
  if (values.empty())
    return st;
  double sum = 0.0;
  for (double &v : values) {
    v = sanitizeFinite(v);
    sum += v;
  }
  std::sort(values.begin(), values.end());
  auto pct = [&](double p) -> double {
    size_t idx = size_t(std::ceil(p * double(values.size())));
    if (idx > 0)
      --idx;
    if (idx >= values.size())
      idx = values.size() - 1;
    return values[idx];
  };
  st.minVal = values.front();
  st.meanVal = sum / double(values.size());
  st.p50 = pct(0.50);
  st.p95 = pct(0.95);
  st.p99 = pct(0.99);
  st.maxVal = values.back();
  return st;
}

struct SessionSummary {
  double durationSec = 0.0;
  uint64_t totalFrames = 0;
  PercentileStats fps;
  double fpsP05Low = 0.0;
  double fpsP01Low = 0.0;
  PercentileStats frameMs;
  PercentileStats frameCpuMs;
  PercentileStats frameGpuMs;
  uint64_t hitchCount = 0;
  uint64_t voiceNoteCount = 0;
  std::vector<PlaceSummary> worstPlaces;
  SystemSpecs specs;
  std::string endedUtc;
};

class TelemetrySession {
public:
  TelemetrySession() = default;
  TelemetrySession(const TelemetrySession &) = delete;
  TelemetrySession &operator=(const TelemetrySession &) = delete;

  ~TelemetrySession() { finalize(); }

  bool open(const std::filesystem::path &sessionDir, const SystemSpecs &specs,
            std::string *error = nullptr) {
    closeStreams();
    std::error_code ec;
    std::filesystem::create_directories(sessionDir, ec);
    if (ec) {
      if (error)
        *error = "Cannot create playtest session dir " + sessionDir.string() +
                 ": " + ec.message();
      return false;
    }
    sessionDir_ = sessionDir;
    specs_ = specs;
    if (specs_.startedUtc.empty())
      specs_.startedUtc = formatUtcIso8601();

    if (!writeSystemSpecsJson(sessionDir_ / "system_specs.json", specs_, error))
      return false;

    telemetryStream_.open(sessionDir_ / "telemetry.jsonl",
                          std::ios::out | std::ios::trunc);
    if (!telemetryStream_.is_open()) {
      if (error)
        *error = "Failed to open " +
                 (sessionDir_ / "telemetry.jsonl").string();
      return false;
    }

    startClock_ = std::chrono::steady_clock::now();
    active_ = true;
    finalized_ = false;
    hasPeriodicSample_ = false;
    lastPeriodicTSec_ = -1e9;
    lastTSec_ = 0.0;
    totalFrames_ = 0;
    hitchCount_ = 0;
    voiceNoteCount_ = 0;
    hitchWindow_.clear();
    frameMsHistory_.clear();
    cpuMsHistory_.clear();
    gpuMsHistory_.clear();
    fpsHistory_.clear();
    placeFrameMs_.clear();
    return true;
  }

  bool active() const noexcept { return active_ && !finalized_; }
  const std::filesystem::path &sessionDir() const noexcept {
    return sessionDir_;
  }
  const SystemSpecs &specs() const noexcept { return specs_; }
  uint64_t totalFrames() const noexcept { return totalFrames_; }
  uint64_t hitchCount() const noexcept { return hitchCount_; }
  uint64_t voiceNoteCount() const noexcept { return voiceNoteCount_; }

  double elapsedSec() const noexcept {
    if (!active_)
      return 0.0;
    return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                         startClock_)
        .count();
  }

  void incrementVoiceNoteCount() noexcept { ++voiceNoteCount_; }

  bool recordFrame(double tSec, const FrameMetrics &metrics,
                   const GameStateSnapshot &state,
                   const std::string &wallUtc = {}) {
    if (!active())
      return false;
    tSec = std::max(0.0, sanitizeFinite(tSec));
    lastTSec_ = std::max(lastTSec_, tSec);
    ++totalFrames_;

    const double cpuMs = std::max(0.0, sanitizeFinite(metrics.frameCpuMs));
    const double gpuMs = std::max(0.0, sanitizeFinite(metrics.frameGpuMs));
    double effMs = std::max(cpuMs, gpuMs);
    double fps = sanitizeFinite(metrics.fps);
    if (effMs <= 1e-6 && fps > 1e-4)
      effMs = 1000.0 / fps;
    if (fps <= 1e-6 && effMs > 1e-4)
      fps = std::min(9999.9, 1000.0 / effMs);

    frameMsHistory_.push_back(effMs);
    cpuMsHistory_.push_back(cpuMs);
    if (gpuMs > 0.0)
      gpuMsHistory_.push_back(gpuMs);
    if (fps > 0.0)
      fpsHistory_.push_back(fps);

    const std::string placeKey =
        !state.place.empty()
            ? state.place
            : (!state.shot.empty() ? state.shot : std::string("unknown"));
    placeFrameMs_[placeKey].push_back(effMs);

    FrameMetrics normalized = metrics;
    normalized.fps = fps;
    normalized.frameCpuMs = cpuMs;
    normalized.frameGpuMs = gpuMs;

    bool ok = true;
    bool emittedHitch = false;
    const bool isHitch =
        (cpuMs > kHitchThresholdMs) || (gpuMs > kHitchThresholdMs);
    if (isHitch) {
      ++hitchCount_;
      while (!hitchWindow_.empty() && tSec - hitchWindow_.front() >= 1.0)
        hitchWindow_.pop_front();
      if (hitchWindow_.size() < kMaxHitchesPerSec) {
        hitchWindow_.push_back(tSec);
        ok &= writeRecord("hitch", tSec, normalized, state, {}, wallUtc);
        emittedHitch = true;
      }
    }

    if (!hasPeriodicSample_ ||
        (tSec - lastPeriodicTSec_ >= kPeriodicSampleIntervalSec)) {
      hasPeriodicSample_ = true;
      lastPeriodicTSec_ = tSec;
      if (!emittedHitch)
        ok &= writeRecord("sample", tSec, normalized, state, {}, wallUtc);
    }
    return ok;
  }

  bool recordEvent(const std::string &eventName, double tSec,
                   const FrameMetrics &metrics, const GameStateSnapshot &state,
                   const std::string &detail = {},
                   const std::string &wallUtc = {}) {
    if (!active())
      return false;
    tSec = std::max(0.0, sanitizeFinite(tSec));
    lastTSec_ = std::max(lastTSec_, tSec);
    return writeRecord(eventName, tSec, metrics, state, detail, wallUtc);
  }

  // Logs an "event": "graphics_settings" record whose "settings" field holds
  // the active graphics settings as a JSON object (preset, render scale, ...).
  // `settingsJson` must be a flat JSON object; anything unparsable is kept as
  // a raw string so the record is never lost.
  bool recordGraphicsSettings(double tSec, const FrameMetrics &metrics,
                              const GameStateSnapshot &state,
                              const std::string &settingsJson,
                              const std::string &wallUtc = {}) {
    if (!active())
      return false;
    tSec = std::max(0.0, sanitizeFinite(tSec));
    lastTSec_ = std::max(lastTSec_, tSec);
    return writeRecord("graphics_settings", tSec, metrics, state, {}, wallUtc,
                       settingsJson);
  }

  SessionSummary buildSummary(double durationSec = -1.0,
                              const std::string &endedUtc = {}) const {
    SessionSummary s;
    s.specs = specs_;
    s.endedUtc = endedUtc.empty() ? formatUtcIso8601() : endedUtc;
    s.durationSec =
        durationSec >= 0.0 ? sanitizeFinite(durationSec)
                           : std::max(lastTSec_, elapsedSec());
    s.totalFrames = totalFrames_;
    s.hitchCount = hitchCount_;
    s.voiceNoteCount = voiceNoteCount_;
    s.frameMs = computePercentiles(frameMsHistory_);
    s.frameCpuMs = computePercentiles(cpuMsHistory_);
    s.frameGpuMs = computePercentiles(gpuMsHistory_);
    s.fps = computePercentiles(fpsHistory_);
    s.fpsP05Low = s.frameMs.p95 > 1e-4 ? std::min(9999.9, 1000.0 / s.frameMs.p95)
                                       : 0.0;
    s.fpsP01Low = s.frameMs.p99 > 1e-4 ? std::min(9999.9, 1000.0 / s.frameMs.p99)
                                       : 0.0;

    std::vector<PlaceSummary> places;
    places.reserve(placeFrameMs_.size());
    for (const auto &kv : placeFrameMs_) {
      if (kv.second.empty())
        continue;
      PercentileStats ps = computePercentiles(kv.second);
      PlaceSummary p;
      p.place = kv.first;
      p.samples = uint64_t(kv.second.size());
      p.p50Ms = ps.p50;
      p.p95Ms = ps.p95;
      p.p99Ms = ps.p99;
      p.maxMs = ps.maxVal;
      p.meanMs = ps.meanVal;
      p.meanFps = ps.meanVal > 1e-4 ? std::min(9999.9, 1000.0 / ps.meanVal) : 0.0;
      places.push_back(std::move(p));
    }
    std::sort(places.begin(), places.end(),
              [](const PlaceSummary &a, const PlaceSummary &b) {
                if (std::abs(a.p95Ms - b.p95Ms) > 1e-9)
                  return a.p95Ms > b.p95Ms;
                if (std::abs(a.maxMs - b.maxMs) > 1e-9)
                  return a.maxMs > b.maxMs;
                return a.place < b.place;
              });
    if (places.size() > 5)
      places.resize(5);
    s.worstPlaces = std::move(places);
    return s;
  }

  bool finalize(double durationSec = -1.0, std::string *error = nullptr) {
    if (!active_ || finalized_)
      return true;
    finalized_ = true;
    if (telemetryStream_.is_open()) {
      telemetryStream_.flush();
      telemetryStream_.close();
    }
    SessionSummary summary = buildSummary(durationSec);
    bool okJson = writeSummaryJson(sessionDir_ / "session_summary.json",
                                   summary, error);
    bool okTxt = writeSummaryTxt(sessionDir_ / "summary.txt", summary, error);
    active_ = false;
    return okJson && okTxt;
  }

  static bool writeSummaryJson(const std::filesystem::path &path,
                               const SessionSummary &s,
                               std::string *error = nullptr) {
    std::unique_ptr<json_object, decltype(&json_object_put)> root(
        json_object_new_object(), json_object_put);
    json_object_object_add(root.get(), "tester",
                           json_object_new_string(s.specs.tester.c_str()));
    json_object_object_add(root.get(), "build_commit",
                           json_object_new_string(s.specs.buildCommit.c_str()));
    json_object_object_add(root.get(), "started_utc",
                           json_object_new_string(s.specs.startedUtc.c_str()));
    json_object_object_add(root.get(), "ended_utc",
                           json_object_new_string(s.endedUtc.c_str()));
    json_object_object_add(root.get(), "duration_sec",
                           json_object_new_double(sanitizeFinite(s.durationSec)));
    json_object_object_add(root.get(), "total_frames",
                           json_object_new_int64(int64_t(s.totalFrames)));
    json_object_object_add(root.get(), "hitch_count",
                           json_object_new_int64(int64_t(s.hitchCount)));
    json_object_object_add(root.get(), "voice_note_count",
                           json_object_new_int64(int64_t(s.voiceNoteCount)));

    auto addStats = [](const PercentileStats &p) {
      auto *o = json_object_new_object();
      json_object_object_add(o, "min", json_object_new_double(p.minVal));
      json_object_object_add(o, "mean", json_object_new_double(p.meanVal));
      json_object_object_add(o, "p50", json_object_new_double(p.p50));
      json_object_object_add(o, "p95", json_object_new_double(p.p95));
      json_object_object_add(o, "p99", json_object_new_double(p.p99));
      json_object_object_add(o, "max", json_object_new_double(p.maxVal));
      return o;
    };

    auto *fpsObj = addStats(s.fps);
    json_object_object_add(fpsObj, "p05_low",
                           json_object_new_double(s.fpsP05Low));
    json_object_object_add(fpsObj, "p01_low",
                           json_object_new_double(s.fpsP01Low));
    json_object_object_add(root.get(), "fps", fpsObj);
    json_object_object_add(root.get(), "frame_ms", addStats(s.frameMs));
    json_object_object_add(root.get(), "frame_cpu_ms", addStats(s.frameCpuMs));
    json_object_object_add(root.get(), "frame_gpu_ms", addStats(s.frameGpuMs));

    auto *worst = json_object_new_array();
    for (const auto &p : s.worstPlaces) {
      auto *po = json_object_new_object();
      json_object_object_add(po, "place",
                             json_object_new_string(p.place.c_str()));
      json_object_object_add(po, "samples",
                             json_object_new_int64(int64_t(p.samples)));
      json_object_object_add(po, "p50_ms", json_object_new_double(p.p50Ms));
      json_object_object_add(po, "p95_ms", json_object_new_double(p.p95Ms));
      json_object_object_add(po, "p99_ms", json_object_new_double(p.p99Ms));
      json_object_object_add(po, "max_ms", json_object_new_double(p.maxMs));
      json_object_object_add(po, "mean_ms", json_object_new_double(p.meanMs));
      json_object_object_add(po, "mean_fps", json_object_new_double(p.meanFps));
      json_object_array_add(worst, po);
    }
    json_object_object_add(root.get(), "worst_places", worst);

    if (json_object_to_file_ext(path.string().c_str(), root.get(),
                                JSON_C_TO_STRING_PRETTY |
                                    JSON_C_TO_STRING_NOSLASHESCAPE) != 0) {
      if (error)
        *error = "Failed to write session summary JSON to " + path.string();
      return false;
    }
    return true;
  }

  static bool writeSummaryTxt(const std::filesystem::path &path,
                              const SessionSummary &s,
                              std::string *error = nullptr) {
    std::ofstream out(path, std::ios::out | std::ios::trunc);
    if (!out.is_open()) {
      if (error)
        *error = "Failed to open summary.txt at " + path.string();
      return false;
    }
    out << std::fixed << std::setprecision(2);
    out << "World Engine Playtest Summary\n";
    out << "=============================\n";
    out << "Tester:            "
        << (s.specs.tester.empty() ? "anonymous" : s.specs.tester) << "\n";
    out << "Build Commit:      " << s.specs.buildCommit << "\n";
    out << "Started (UTC):     " << s.specs.startedUtc << "\n";
    out << "Ended (UTC):       " << s.endedUtc << "\n";
    out << "Platform:          " << s.specs.platform << "\n";
    out << "CPU:               " << s.specs.cpuBrand << " (" << s.specs.cpuCores
        << " logical cores)\n";
    out << "RAM:               " << s.specs.ramMb << " MB\n";
    out << "GPU:               " << s.specs.glRenderer << " ["
        << s.specs.glVendor << "]";
    if (s.specs.gpuVramMb > 0)
      out << " (" << s.specs.gpuVramMb << " MB VRAM)";
    out << "\n";
    out << "OpenGL / GLSL:     " << s.specs.glVersion << " / "
        << s.specs.glslVersion << "\n";
    out << "Window / Display:  " << s.specs.windowWidth << "x"
        << s.specs.windowHeight;
    if (s.specs.displayWidth > 0 && s.specs.displayHeight > 0) {
      out << " (display " << s.specs.displayWidth << "x"
          << s.specs.displayHeight << " @ " << std::setprecision(1)
          << s.specs.displayRefreshHz << " Hz)" << std::setprecision(2);
    }
    out << "\n\n";

    out << "Performance\n";
    out << "-----------\n";
    out << "Duration:          " << s.durationSec << " s\n";
    out << "Total Frames:      " << s.totalFrames << "\n";
    out << "FPS (p50/p95/p99): " << s.fps.p50 << " / " << s.fps.p95 << " / "
        << s.fps.p99 << "  (mean " << s.fps.meanVal << ", 5% low "
        << s.fpsP05Low << ", 1% low " << s.fpsP01Low << ")\n";
    out << "Frame ms (p50/p95/p99/max): " << s.frameMs.p50 << " / "
        << s.frameMs.p95 << " / " << s.frameMs.p99 << " / " << s.frameMs.maxVal
        << "\n";
    out << "CPU ms   (p50/p95/p99):     " << s.frameCpuMs.p50 << " / "
        << s.frameCpuMs.p95 << " / " << s.frameCpuMs.p99 << "\n";
    out << "GPU ms   (p50/p95/p99):     " << s.frameGpuMs.p50 << " / "
        << s.frameGpuMs.p95 << " / " << s.frameGpuMs.p99 << "\n";
    out << "Hitches (>50ms):   " << s.hitchCount << "\n";
    out << "Voice Notes:       " << s.voiceNoteCount << "\n\n";

    out << "Worst 5 Places by p95 Frame Time\n";
    out << "--------------------------------\n";
    if (s.worstPlaces.empty()) {
      out << "  (no frame samples recorded)\n";
    } else {
      for (size_t i = 0; i < s.worstPlaces.size(); ++i) {
        const auto &p = s.worstPlaces[i];
        out << "  " << (i + 1) << ". " << std::left << std::setw(28) << p.place
            << std::right << "  p95=" << std::setw(6) << p.p95Ms
            << " ms  p50=" << std::setw(6) << p.p50Ms
            << " ms  max=" << std::setw(6) << p.maxMs << " ms  (" << p.samples
            << " frames)\n";
      }
    }
    out.flush();
    if (!out) {
      if (error)
        *error = "Failed to write summary.txt at " + path.string();
      return false;
    }
    return true;
  }

private:
  void closeStreams() {
    if (telemetryStream_.is_open()) {
      telemetryStream_.flush();
      telemetryStream_.close();
    }
    active_ = false;
    finalized_ = false;
  }

  bool writeRecord(const std::string &eventName, double tSec,
                   const FrameMetrics &metrics, const GameStateSnapshot &state,
                   const std::string &detail, const std::string &wallUtc,
                   const std::string &settingsJson = {}) {
    if (!telemetryStream_.is_open())
      return false;
    std::unique_ptr<json_object, decltype(&json_object_put)> obj(
        json_object_new_object(), json_object_put);
    const std::string utc = wallUtc.empty() ? formatUtcIso8601() : wallUtc;
    json_object_object_add(obj.get(), "t_sec",
                           json_object_new_double(sanitizeFinite(tSec)));
    json_object_object_add(obj.get(), "wall_utc",
                           json_object_new_string(utc.c_str()));
    json_object_object_add(obj.get(), "event",
                           json_object_new_string(eventName.c_str()));
    if (!detail.empty()) {
      json_object_object_add(obj.get(), "detail",
                             json_object_new_string(detail.c_str()));
    }
    if (!settingsJson.empty()) {
      json_object *settings = json_tokener_parse(settingsJson.c_str());
      if (!settings || !json_object_is_type(settings, json_type_object)) {
        if (settings)
          json_object_put(settings);
        settings = json_object_new_string(settingsJson.c_str());
      }
      json_object_object_add(obj.get(), "settings", settings);
    }
    json_object_object_add(obj.get(), "fps",
                           json_object_new_double(sanitizeFinite(metrics.fps)));
    json_object_object_add(
        obj.get(), "frame_cpu_ms",
        json_object_new_double(sanitizeFinite(metrics.frameCpuMs)));
    json_object_object_add(
        obj.get(), "frame_gpu_ms",
        json_object_new_double(sanitizeFinite(metrics.frameGpuMs)));

    auto *passesObj = json_object_new_object();
    std::vector<std::pair<std::string, double>> sortedPasses = metrics.passes;
    std::sort(sortedPasses.begin(), sortedPasses.end(),
              [](const auto &a, const auto &b) {
                if (std::abs(a.second - b.second) > 1e-9)
                  return a.second > b.second;
                return a.first < b.first;
              });
    size_t added = 0;
    for (const auto &kv : sortedPasses) {
      if (added >= kMaxPassesPerRecord)
        break;
      if (kv.first.empty() || !std::isfinite(kv.second) || kv.second < 0.001)
        continue;
      json_object_object_add(passesObj, kv.first.c_str(),
                             json_object_new_double(kv.second));
      ++added;
    }
    json_object_object_add(obj.get(), "passes", passesObj);

    json_object_object_add(obj.get(), "shot",
                           json_object_new_string(state.shot.c_str()));
    json_object_object_add(obj.get(), "place",
                           json_object_new_string(state.place.c_str()));
    json_object_object_add(obj.get(), "mode",
                           json_object_new_string(state.mode.c_str()));
    auto *rad = json_object_new_array();
    for (double c : state.radial)
      json_object_array_add(rad, json_object_new_double(sanitizeFinite(c)));
    json_object_object_add(obj.get(), "radial", rad);
    json_object_object_add(
        obj.get(), "altitude_m",
        json_object_new_double(sanitizeFinite(state.altitudeM)));
    json_object_object_add(obj.get(), "yaw",
                           json_object_new_double(sanitizeFinite(state.yaw)));
    json_object_object_add(obj.get(), "pitch",
                           json_object_new_double(sanitizeFinite(state.pitch)));
    json_object_object_add(
        obj.get(), "speed_mps",
        json_object_new_double(sanitizeFinite(state.speedMps)));
    json_object_object_add(obj.get(), "season",
                           json_object_new_string(state.season.c_str()));
    json_object_object_add(obj.get(), "weather",
                           json_object_new_string(state.weather.c_str()));

    const char *line = json_object_to_json_string_ext(
        obj.get(), JSON_C_TO_STRING_PLAIN | JSON_C_TO_STRING_NOSLASHESCAPE);
    if (!line)
      return false;
    telemetryStream_ << line << '\n';
    telemetryStream_.flush();
    return bool(telemetryStream_);
  }

  std::filesystem::path sessionDir_;
  SystemSpecs specs_{};
  std::ofstream telemetryStream_;
  std::chrono::steady_clock::time_point startClock_{};
  bool active_ = false;
  bool finalized_ = false;
  bool hasPeriodicSample_ = false;
  double lastPeriodicTSec_ = -1e9;
  double lastTSec_ = 0.0;
  uint64_t totalFrames_ = 0;
  uint64_t hitchCount_ = 0;
  uint64_t voiceNoteCount_ = 0;
  std::deque<double> hitchWindow_;
  std::vector<double> frameMsHistory_;
  std::vector<double> cpuMsHistory_;
  std::vector<double> gpuMsHistory_;
  std::vector<double> fpsHistory_;
  std::unordered_map<std::string, std::vector<double>> placeFrameMs_;
};

} // namespace playtest
