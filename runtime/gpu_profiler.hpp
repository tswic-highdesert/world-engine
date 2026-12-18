#pragma once

#include <GL/glew.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <json-c/json.h>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace gpu_prof {

struct Distribution {
  int samples = 0;
  double minMs = 0.0;
  double meanMs = 0.0;
  double p50Ms = 0.0;
  double p95Ms = 0.0;
  double p99Ms = 0.0;
  double maxMs = 0.0;
};

struct PassReport {
  std::string name;
  Distribution dist;
  // CPU wall time spent inside the pass scope (submission and any CPU work
  // interleaved with it), measured on the render thread.
  Distribution cpu;
  double sharePct = 0.0;
  // A detail pass times a stretch inside a top-level pass. It is left out of
  // the pass sum and of the ordering checks.
  bool detail = false;
};

struct Invariants {
  uint64_t monotonicViolations = 0;
  uint64_t passSumExceedsFrame = 0;
  uint64_t ringStalls = 0;
  uint64_t droppedFrames = 0;
};

struct Report {
  int schemaVersion = 1;
  std::string renderer;
  std::string vendor;
  std::string glVersion;
  std::string preset;
  std::string vmpBackend = "Off";
  std::string vmpBackendApi = "None";
  int width = 0;
  int height = 0;
  int requestedFrames = 0;
  int ringSize = 0;
  Distribution frameMs;
  // Render-thread time between beginFrame and endFrame.
  Distribution cpuFrameMs;
  // Render-thread time between consecutive beginFrame calls. The first frame
  // has no predecessor and is left out.
  Distribution wallFrameMs;
  double passSumMeanMs = 0.0;
  double passSumP50Ms = 0.0;
  Invariants invariants;
  std::vector<PassReport> passes;
};

inline Distribution computeDistribution(std::vector<double> values) {
  Distribution d;
  if (values.empty())
    return d;
  d.samples = int(values.size());
  double sum = 0.0;
  for (double v : values)
    sum += v;
  std::sort(values.begin(), values.end());
  auto pct = [&](double p) -> double {
    size_t idx = size_t(std::ceil(p * double(values.size())));
    if (idx > 0)
      --idx;
    if (idx >= values.size())
      idx = values.size() - 1;
    return values[idx];
  };
  d.minMs = values.front();
  d.meanMs = sum / double(values.size());
  d.p50Ms = pct(0.50);
  d.p95Ms = pct(0.95);
  d.p99Ms = pct(0.99);
  d.maxMs = values.back();
  return d;
}

class GpuProfiler {
public:
  static constexpr int kDefaultRingSize = 4;
  static constexpr int kMinRingSize = 2;
  static constexpr int kMaxRingSize = 8;
  static constexpr int kMaxPasses = 96;

  struct FrameSample {
    uint64_t frameIndex = 0;
    uint64_t frameNs = 0;
    uint64_t passSumNs = 0;
    double frameMs = 0.0;
    double passSumMs = 0.0;
    double cpuFrameMs = 0.0;
    double wallMs = -1.0; // negative: no previous frame to measure against
    std::vector<std::pair<std::string, double>> passes;
    std::vector<double> passCpuMs; // parallel to passes
    std::vector<uint8_t> passDetail; // parallel to passes
  };

  // OUTCROP_PROFILE_DETAIL=1 also times the stretches marked with Detail
  // inside the top-level passes (GTAO inside screen_lighting, and so on).
  static bool detailEnabled() noexcept {
    static const bool on = [] {
      const char *v = std::getenv("OUTCROP_PROFILE_DETAIL");
      return v && *v && *v != '0';
    }();
    return on;
  }
  // The profiler whose frame is open on this thread, for Detail scopes in
  // code that has no profiler passed to it.
  static GpuProfiler *&current() noexcept {
    static GpuProfiler *open = nullptr;
    return open;
  }

  // OUTCROP_PREPARE_PROFILE=<ms> also prints the main-thread time of every
  // pass that takes at least that long, to find CPU frame spikes.
  static double cpuThreshold() noexcept {
    static const double ms = [] {
      const char *v = std::getenv("OUTCROP_PREPARE_PROFILE");
      return v ? std::max(0., std::atof(v)) : -1.;
    }();
    return ms;
  }

  struct Scope {
    GpuProfiler *profiler = nullptr;
    int passIdx = -1;
    const char *name = nullptr;
    std::chrono::steady_clock::time_point start{};

    Scope(GpuProfiler *p, const char *passName) noexcept : profiler(p), name(passName) {
      if (cpuThreshold() >= 0.)
        start = std::chrono::steady_clock::now();
      if (p && p->active())
        passIdx = p->beginPass(passName);
    }
    ~Scope() noexcept {
      if (profiler && passIdx >= 0)
        profiler->endPass(passIdx);
      if (cpuThreshold() >= 0.) {
        double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start)
                        .count();
        if (ms >= cpuThreshold())
          std::fprintf(stderr, "cpu %-24s %7.2f ms\n", name, ms);
      }
    }
    Scope(const Scope &) = delete;
    Scope &operator=(const Scope &) = delete;
  };

  struct Detail {
    GpuProfiler *profiler = nullptr;
    int passIdx = -1;
    explicit Detail(const char *passName) noexcept {
      if (!detailEnabled())
        return;
      profiler = current();
      if (profiler && profiler->active())
        passIdx = profiler->beginPass(passName, true);
    }
    ~Detail() noexcept {
      if (profiler && passIdx >= 0)
        profiler->endPass(passIdx);
    }
    Detail(const Detail &) = delete;
    Detail &operator=(const Detail &) = delete;
  };

  explicit GpuProfiler(int ringSize = kDefaultRingSize)
      : ringSize_(std::clamp(ringSize, kMinRingSize, kMaxRingSize)) {}

  ~GpuProfiler() {
    if (current() == this)
      current() = nullptr;
    destroy();
  }

  GpuProfiler(const GpuProfiler &) = delete;
  GpuProfiler &operator=(const GpuProfiler &) = delete;

  void setEnabled(bool enabled) noexcept { enabled_ = enabled; }
  bool enabled() const noexcept { return enabled_; }
  bool active() const noexcept { return enabled_ && activeSlot_ != nullptr; }

  void setNonBlocking(bool nonBlocking) noexcept { nonBlocking_ = nonBlocking; }
  bool nonBlocking() const noexcept { return nonBlocking_; }

  // Optional bounded history for interactive live telemetry overlays (0 = unbounded).
  void setRollingCapacity(size_t capacity) noexcept { rollingCapacity_ = capacity; }
  size_t rollingCapacity() const noexcept { return rollingCapacity_; }

  void setVmpBackend(std::string backend, std::string api = "None") {
    vmpBackend_ = std::move(backend);
    vmpBackendApi_ = std::move(api);
  }
  const std::string &vmpBackend() const noexcept { return vmpBackend_; }
  const std::string &vmpBackendApi() const noexcept { return vmpBackendApi_; }

  int ringSize() const noexcept { return ringSize_; }
  size_t inFlightCount() const noexcept { return writeCursor_ - readCursor_; }
  size_t sampleCount() const noexcept { return samples_.size(); }
  uint64_t queriesAllocated() const noexcept { return queriesAllocated_; }
  const Invariants &invariants() const noexcept { return invariants_; }
  const std::vector<FrameSample> &samples() const noexcept { return samples_; }
  const FrameSample *latestSample() const noexcept {
    return samples_.empty() ? nullptr : &samples_.back();
  }

  void resetSamples() {
    samples_.clear();
    passOrder_.clear();
    passOrderDetail_.clear();
    passIndexMap_.clear();
    invariants_ = {};
    submittedFrames_ = 0;
    lastBeginNs_ = 0;
  }

  void destroy() {
    for (int i = 0; i < kMaxRingSize; ++i) {
      auto &s = ring_[i];
      if (s.frameBegin) {
        glDeleteQueries(1, &s.frameBegin);
        s.frameBegin = 0;
      }
      if (s.frameEnd) {
        glDeleteQueries(1, &s.frameEnd);
        s.frameEnd = 0;
      }
      if (s.passBegin[0]) {
        glDeleteQueries(kMaxPasses, s.passBegin.data());
        s.passBegin.fill(0);
      }
      if (s.passEnd[0]) {
        glDeleteQueries(kMaxPasses, s.passEnd.data());
        s.passEnd.fill(0);
      }
      s.pending = false;
      s.passCount = 0;
    }
    readCursor_ = 0;
    writeCursor_ = 0;
    activeSlot_ = nullptr;
    queriesAllocated_ = 0;
  }

  // Non-blocking harvest of any completed GPU frames in FIFO order.
  size_t pollCompleted() {
    if (!enabled_)
      return 0;
    size_t collected = 0;
    while (readCursor_ < writeCursor_) {
      FrameSlot &slot = ring_[readCursor_ % size_t(ringSize_)];
      GLuint available = GL_FALSE;
      glGetQueryObjectuiv(slot.frameEnd, GL_QUERY_RESULT_AVAILABLE, &available);
      if (available == GL_FALSE)
        break;
      collectSlot(slot);
      ++readCursor_;
      ++collected;
    }
    return collected;
  }

  void beginFrame() {
    if (!enabled_)
      return;
    pollCompleted();
    if (inFlightCount() >= size_t(ringSize_)) {
      if (nonBlocking_) {
        ++invariants_.droppedFrames;
        activeSlot_ = nullptr;
        return;
      }
      FrameSlot &oldest = ring_[readCursor_ % size_t(ringSize_)];
      GLuint available = GL_FALSE;
      glGetQueryObjectuiv(oldest.frameEnd, GL_QUERY_RESULT_AVAILABLE, &available);
      if (available == GL_FALSE)
        ++invariants_.ringStalls;
      collectSlot(oldest);
      ++readCursor_;
    }
    FrameSlot &slot = ring_[writeCursor_ % size_t(ringSize_)];
    ensureSlotQueries(slot);
    slot.passCount = 0;
    slot.pending = false;
    slot.frameIndex = submittedFrames_++;
    activeSlot_ = &slot;
    const uint64_t now = cpuNowNs();
    slot.wallNs = lastBeginNs_ ? int64_t(now - lastBeginNs_) : -1;
    lastBeginNs_ = now;
    slot.cpuBeginNs = now;
    current() = this;
    glQueryCounter(slot.frameBegin, GL_TIMESTAMP);
  }

  int beginPass(const char *name, bool detail = false) {
    if (!activeSlot_ || !name)
      return -1;
    if (activeSlot_->passCount >= kMaxPasses)
      return -1;
    int idx = activeSlot_->passCount++;
    activeSlot_->passNames[idx] = name;
    activeSlot_->passDetail[idx] = detail;
    glQueryCounter(activeSlot_->passBegin[idx], GL_TIMESTAMP);
    activeSlot_->passCpuBeginNs[idx] = cpuNowNs();
    return idx;
  }

  void endPass(int idx) {
    if (!activeSlot_ || idx < 0 || idx >= activeSlot_->passCount)
      return;
    activeSlot_->passCpuNs[idx] = cpuNowNs() - activeSlot_->passCpuBeginNs[idx];
    glQueryCounter(activeSlot_->passEnd[idx], GL_TIMESTAMP);
  }

  // Strictly non-stalling: only submits the closing timestamp query.
  void endFrame() {
    if (!activeSlot_)
      return;
    glQueryCounter(activeSlot_->frameEnd, GL_TIMESTAMP);
    activeSlot_->cpuFrameNs = cpuNowNs() - activeSlot_->cpuBeginNs;
    activeSlot_->pending = true;
    ++writeCursor_;
    activeSlot_ = nullptr;
    if (current() == this)
      current() = nullptr;
  }

  // Drains all pending ring slots (called once at shutdown / before reporting).
  void finish() {
    if (!enabled_)
      return;
    if (activeSlot_)
      endFrame();
    while (readCursor_ < writeCursor_) {
      FrameSlot &slot = ring_[readCursor_ % size_t(ringSize_)];
      collectSlot(slot);
      ++readCursor_;
    }
  }

  Report buildReport(const std::string &preset, int width, int height,
                     int requestedFrames) const {
    Report r;
    auto glStr = [](GLenum e) -> std::string {
      const GLubyte *s = glGetString(e);
      return s ? reinterpret_cast<const char *>(s) : "unknown";
    };
    r.renderer = glStr(GL_RENDERER);
    r.vendor = glStr(GL_VENDOR);
    r.glVersion = glStr(GL_VERSION);
    r.preset = preset;
    r.vmpBackend = vmpBackend_;
    r.vmpBackendApi = vmpBackendApi_;
    r.width = width;
    r.height = height;
    r.requestedFrames = requestedFrames;
    r.ringSize = ringSize_;
    r.invariants = invariants_;

    std::vector<double> frameVals;
    std::vector<double> passSumVals;
    std::vector<double> cpuFrameVals;
    std::vector<double> wallVals;
    frameVals.reserve(samples_.size());
    passSumVals.reserve(samples_.size());
    cpuFrameVals.reserve(samples_.size());
    wallVals.reserve(samples_.size());
    std::vector<std::vector<double>> perPass(passOrder_.size());
    std::vector<std::vector<double>> perPassCpu(passOrder_.size());
    for (auto &v : perPass)
      v.reserve(samples_.size());
    for (auto &v : perPassCpu)
      v.reserve(samples_.size());

    for (const auto &s : samples_) {
      frameVals.push_back(s.frameMs);
      passSumVals.push_back(s.passSumMs);
      cpuFrameVals.push_back(s.cpuFrameMs);
      if (s.wallMs >= 0.0)
        wallVals.push_back(s.wallMs);
      std::vector<double> framePassMs(passOrder_.size(), 0.0);
      std::vector<double> framePassCpuMs(passOrder_.size(), 0.0);
      for (size_t k = 0; k < s.passes.size(); ++k) {
        auto it = passIndexMap_.find(s.passes[k].first);
        if (it == passIndexMap_.end())
          continue;
        framePassMs[it->second] += s.passes[k].second;
        if (k < s.passCpuMs.size())
          framePassCpuMs[it->second] += s.passCpuMs[k];
      }
      for (size_t i = 0; i < passOrder_.size(); ++i) {
        perPass[i].push_back(framePassMs[i]);
        perPassCpu[i].push_back(framePassCpuMs[i]);
      }
    }

    r.frameMs = computeDistribution(frameVals);
    r.cpuFrameMs = computeDistribution(cpuFrameVals);
    r.wallFrameMs = computeDistribution(wallVals);
    Distribution sumDist = computeDistribution(passSumVals);
    r.passSumMeanMs = sumDist.meanMs;
    r.passSumP50Ms = sumDist.p50Ms;

    r.passes.reserve(passOrder_.size());
    const double denom = r.frameMs.meanMs > 1e-9 ? r.frameMs.meanMs : 1.0;
    for (size_t i = 0; i < passOrder_.size(); ++i) {
      PassReport pr;
      pr.name = passOrder_[i];
      pr.detail = passOrderDetail_[i];
      pr.dist = computeDistribution(perPass[i]);
      pr.cpu = computeDistribution(perPassCpu[i]);
      pr.sharePct = r.frameMs.meanMs > 1e-9 ? (100.0 * pr.dist.meanMs / denom) : 0.0;
      r.passes.push_back(std::move(pr));
    }
    return r;
  }

  // One CSV row per frame, for finding the frames behind a p99 or a maximum.
  // Columns are the frame's GPU, CPU and wall time, then the GPU and CPU time
  // of every pass. A pass that did not run in a frame has empty cells.
  static bool writeTrace(const std::filesystem::path &path,
                         const std::vector<FrameSample> &samples,
                         std::string *error = nullptr) {
    if (!path.parent_path().empty()) {
      std::error_code ec;
      std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::vector<std::string> names;
    for (const auto &s : samples)
      for (const auto &pass : s.passes)
        if (std::find(names.begin(), names.end(), pass.first) == names.end())
          names.push_back(pass.first);
    std::ofstream out(path);
    out << "frame,gpu_ms,cpu_ms,wall_ms";
    for (const auto &name : names)
      out << ',' << name << "_gpu_ms," << name << "_cpu_ms";
    out << '\n';
    for (const auto &s : samples) {
      out << s.frameIndex << ',' << s.frameMs << ',' << s.cpuFrameMs << ',';
      if (s.wallMs >= 0.0)
        out << s.wallMs;
      for (const auto &name : names) {
        // A pass that ran more than once in a frame reports its total.
        double gpu = 0.0, cpu = 0.0;
        bool ran = false;
        for (size_t i = 0; i < s.passes.size(); ++i)
          if (s.passes[i].first == name) {
            gpu += s.passes[i].second;
            cpu += i < s.passCpuMs.size() ? s.passCpuMs[i] : 0.0;
            ran = true;
          }
        if (ran)
          out << ',' << gpu << ',' << cpu;
        else
          out << ",,";
      }
      out << '\n';
    }
    out.flush();
    if (!out) {
      if (error)
        *error = "Failed to write GPU profile trace: " + path.string();
      return false;
    }
    return true;
  }

  static bool writeJson(const std::filesystem::path &path, const Report &r,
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
    json_object_object_add(root.get(), "schema_version",
                           json_object_new_int(r.schemaVersion));

    auto *hw = json_object_new_object();
    json_object_object_add(hw, "renderer",
                           json_object_new_string(r.renderer.c_str()));
    json_object_object_add(hw, "vendor",
                           json_object_new_string(r.vendor.c_str()));
    json_object_object_add(hw, "gl_version",
                           json_object_new_string(r.glVersion.c_str()));
    json_object_object_add(root.get(), "hardware", hw);

    auto *settings = json_object_new_object();
    json_object_object_add(settings, "preset",
                           json_object_new_string(r.preset.c_str()));
    json_object_object_add(settings, "width", json_object_new_int(r.width));
    json_object_object_add(settings, "height", json_object_new_int(r.height));
    json_object_object_add(settings, "frames",
                           json_object_new_int(r.requestedFrames));
    json_object_object_add(settings, "ring_size",
                           json_object_new_int(r.ringSize));
    json_object_object_add(settings, "vmp_backend",
                           json_object_new_string(r.vmpBackend.c_str()));
    json_object_object_add(settings, "vmp_backend_api",
                           json_object_new_string(r.vmpBackendApi.c_str()));
    json_object_object_add(root.get(), "settings", settings);

    auto makeDist = [](const Distribution &d) {
      auto *o = json_object_new_object();
      json_object_object_add(o, "samples", json_object_new_int(d.samples));
      json_object_object_add(o, "min", json_object_new_double(d.minMs));
      json_object_object_add(o, "mean", json_object_new_double(d.meanMs));
      json_object_object_add(o, "p50", json_object_new_double(d.p50Ms));
      json_object_object_add(o, "p95", json_object_new_double(d.p95Ms));
      json_object_object_add(o, "p99", json_object_new_double(d.p99Ms));
      json_object_object_add(o, "max", json_object_new_double(d.maxMs));
      return o;
    };
    json_object_object_add(root.get(), "frame_ms", makeDist(r.frameMs));
    json_object_object_add(root.get(), "cpu_frame_ms", makeDist(r.cpuFrameMs));
    json_object_object_add(root.get(), "wall_frame_ms",
                           makeDist(r.wallFrameMs));

    auto *passSum = json_object_new_object();
    json_object_object_add(passSum, "mean",
                           json_object_new_double(r.passSumMeanMs));
    json_object_object_add(passSum, "p50",
                           json_object_new_double(r.passSumP50Ms));
    json_object_object_add(root.get(), "pass_sum_ms", passSum);

    auto *inv = json_object_new_object();
    json_object_object_add(
        inv, "monotonic_violations",
        json_object_new_int64(int64_t(r.invariants.monotonicViolations)));
    json_object_object_add(
        inv, "pass_sum_exceeds_frame",
        json_object_new_int64(int64_t(r.invariants.passSumExceedsFrame)));
    json_object_object_add(
        inv, "ring_stalls",
        json_object_new_int64(int64_t(r.invariants.ringStalls)));
    json_object_object_add(
        inv, "dropped_frames",
        json_object_new_int64(int64_t(r.invariants.droppedFrames)));
    json_object_object_add(root.get(), "invariants", inv);

    auto *passes = json_object_new_array();
    for (const auto &p : r.passes) {
      auto *po = json_object_new_object();
      json_object_object_add(po, "name",
                             json_object_new_string(p.name.c_str()));
      json_object_object_add(po, "samples",
                             json_object_new_int(p.dist.samples));
      json_object_object_add(po, "min_ms",
                             json_object_new_double(p.dist.minMs));
      json_object_object_add(po, "mean_ms",
                             json_object_new_double(p.dist.meanMs));
      json_object_object_add(po, "p50_ms",
                             json_object_new_double(p.dist.p50Ms));
      json_object_object_add(po, "p95_ms",
                             json_object_new_double(p.dist.p95Ms));
      json_object_object_add(po, "p99_ms",
                             json_object_new_double(p.dist.p99Ms));
      json_object_object_add(po, "max_ms",
                             json_object_new_double(p.dist.maxMs));
      json_object_object_add(po, "share_pct",
                             json_object_new_double(p.sharePct));
      json_object_object_add(po, "cpu_mean_ms",
                             json_object_new_double(p.cpu.meanMs));
      json_object_object_add(po, "cpu_p50_ms",
                             json_object_new_double(p.cpu.p50Ms));
      json_object_object_add(po, "cpu_p95_ms",
                             json_object_new_double(p.cpu.p95Ms));
      json_object_object_add(po, "cpu_max_ms",
                             json_object_new_double(p.cpu.maxMs));
      if (p.detail)
        json_object_object_add(po, "detail", json_object_new_boolean(1));
      json_object_array_add(passes, po);
    }
    json_object_object_add(root.get(), "passes", passes);

    if (json_object_to_file_ext(path.string().c_str(), root.get(),
                                JSON_C_TO_STRING_PRETTY) != 0) {
      if (error)
        *error = "Failed to write GPU profile JSON to " + path.string();
      return false;
    }
    return true;
  }

  static void printSummary(std::ostream &out, const Report &r,
                           const std::filesystem::path &path = {}) {
    std::ios_base::fmtflags saved = out.flags();
    out << std::fixed << std::setprecision(3);
    out << "GPU Profile [" << r.preset << "] " << r.width << "x" << r.height
        << " | " << r.frameMs.samples << " frames | " << r.renderer;
    if (!r.vmpBackend.empty() && r.vmpBackend != "Off") {
      out << " | VMP: " << r.vmpBackend;
      if (!r.vmpBackendApi.empty() && r.vmpBackendApi != "None")
        out << " (" << r.vmpBackendApi << ")";
    }
    out << "\n";
    out << "  Frame GPU ms: p50=" << r.frameMs.p50Ms
        << "  p95=" << r.frameMs.p95Ms << "  p99=" << r.frameMs.p99Ms
        << "  max=" << r.frameMs.maxMs << "  mean=" << r.frameMs.meanMs
        << "  (pass_sum=" << r.passSumMeanMs << " ms)\n";
    out << "  Frame CPU ms: p50=" << r.cpuFrameMs.p50Ms
        << "  p95=" << r.cpuFrameMs.p95Ms << "  max=" << r.cpuFrameMs.maxMs
        << "  | wall p50=" << r.wallFrameMs.p50Ms
        << "  p95=" << r.wallFrameMs.p95Ms << "\n";
    std::vector<const PassReport *> sorted;
    sorted.reserve(r.passes.size());
    for (const auto &p : r.passes)
      sorted.push_back(&p);
    std::sort(sorted.begin(), sorted.end(),
              [](const PassReport *a, const PassReport *b) {
                return a->dist.meanMs > b->dist.meanMs;
              });
    for (bool detail : {false, true}) {
      bool headed = false;
      for (const auto *p : sorted) {
        if (p->detail != detail ||
            (p->dist.meanMs < 0.0005 && p->dist.maxMs < 0.001))
          continue;
        if (!headed)
          out << (detail ? "  Detail inside the passes above (mean / p50 / p95 ms, share%):\n"
                         : "  Passes (mean / p50 / p95 ms, share%):\n");
        headed = true;
        out << "    " << std::left << std::setw(24) << p->name << std::right
            << std::setw(7) << p->dist.meanMs << " / " << std::setw(7)
            << p->dist.p50Ms << " / " << std::setw(7) << p->dist.p95Ms
            << " ms  (" << std::setw(5) << std::setprecision(1) << p->sharePct
            << "%)\n"
            << std::setprecision(3);
      }
    }
    if (!path.empty())
      out << "  JSON written: " << path.string() << "\n";
    out.flags(saved);
  }

private:
  struct FrameSlot {
    GLuint frameBegin = 0;
    GLuint frameEnd = 0;
    std::array<GLuint, kMaxPasses> passBegin{};
    std::array<GLuint, kMaxPasses> passEnd{};
    std::array<const char *, kMaxPasses> passNames{};
    std::array<bool, kMaxPasses> passDetail{};
    std::array<uint64_t, kMaxPasses> passCpuBeginNs{};
    std::array<uint64_t, kMaxPasses> passCpuNs{};
    uint64_t cpuBeginNs = 0;
    uint64_t cpuFrameNs = 0;
    int64_t wallNs = -1;
    int passCount = 0;
    bool pending = false;
    uint64_t frameIndex = 0;
  };

  static uint64_t cpuNowNs() noexcept {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count());
  }

  void ensureSlotQueries(FrameSlot &s) {
    if (s.frameBegin)
      return;
    glGenQueries(1, &s.frameBegin);
    glGenQueries(1, &s.frameEnd);
    glGenQueries(kMaxPasses, s.passBegin.data());
    glGenQueries(kMaxPasses, s.passEnd.data());
    queriesAllocated_ += uint64_t(2 + 2 * kMaxPasses);
  }

  void collectSlot(FrameSlot &slot) {
    GLuint64 fBegin = 0, fEnd = 0;
    glGetQueryObjectui64v(slot.frameBegin, GL_QUERY_RESULT, &fBegin);
    glGetQueryObjectui64v(slot.frameEnd, GL_QUERY_RESULT, &fEnd);

    FrameSample sample;
    sample.frameIndex = slot.frameIndex;
    if (fEnd < fBegin) {
      ++invariants_.monotonicViolations;
      sample.frameNs = 0;
    } else {
      sample.frameNs = fEnd - fBegin;
    }

    uint64_t prevTs = fBegin;
    uint64_t sumNs = 0;
    sample.passes.reserve(size_t(slot.passCount));
    for (int i = 0; i < slot.passCount; ++i) {
      GLuint64 pBegin = 0, pEnd = 0;
      glGetQueryObjectui64v(slot.passBegin[i], GL_QUERY_RESULT, &pBegin);
      glGetQueryObjectui64v(slot.passEnd[i], GL_QUERY_RESULT, &pEnd);
      const bool detail = slot.passDetail[i];
      if (pEnd < pBegin || pEnd > fEnd || (!detail && pBegin < prevTs))
        ++invariants_.monotonicViolations;
      uint64_t durNs = pEnd >= pBegin ? (pEnd - pBegin) : 0;
      if (!detail) {
        prevTs = std::max(prevTs, pEnd);
        sumNs += durNs;
      }

      std::string name(slot.passNames[i]);
      if (passIndexMap_.find(name) == passIndexMap_.end()) {
        passIndexMap_[name] = passOrder_.size();
        passOrder_.push_back(name);
        passOrderDetail_.push_back(detail);
      }
      sample.passes.emplace_back(std::move(name), double(durNs) * 1e-6);
      sample.passDetail.push_back(uint8_t(detail));
      sample.passCpuMs.push_back(double(slot.passCpuNs[i]) * 1e-6);
    }
    sample.cpuFrameMs = double(slot.cpuFrameNs) * 1e-6;
    sample.wallMs = slot.wallNs >= 0 ? double(slot.wallNs) * 1e-6 : -1.0;

    if (sumNs > sample.frameNs)
      ++invariants_.passSumExceedsFrame;

    sample.passSumNs = sumNs;
    sample.frameMs = double(sample.frameNs) * 1e-6;
    sample.passSumMs = double(sumNs) * 1e-6;
    if (rollingCapacity_ > 0 && samples_.size() >= rollingCapacity_)
      samples_.erase(samples_.begin());
    samples_.push_back(std::move(sample));
    slot.pending = false;
  }

  int ringSize_ = kDefaultRingSize;
  bool enabled_ = false;
  bool nonBlocking_ = false;
  size_t rollingCapacity_ = 0;
  std::array<FrameSlot, kMaxRingSize> ring_{};
  size_t readCursor_ = 0;
  size_t writeCursor_ = 0;
  FrameSlot *activeSlot_ = nullptr;
  uint64_t submittedFrames_ = 0;
  uint64_t lastBeginNs_ = 0;
  uint64_t queriesAllocated_ = 0;
  Invariants invariants_{};
  std::vector<FrameSample> samples_;
  std::vector<std::string> passOrder_;
  std::vector<bool> passOrderDetail_;
  std::unordered_map<std::string, size_t> passIndexMap_;
  std::string vmpBackend_ = "Off";
  std::string vmpBackendApi_ = "None";
};

} // namespace gpu_prof
