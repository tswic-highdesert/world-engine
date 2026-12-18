#pragma once
// Portable in-game graphics settings state, laptop quality presets,
// JSON persistence (graphics_settings.json), and menu row model.
// Pure C++17 (no POSIX-only headers, no OpenGL/SDL dependency).
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

namespace planet::graphics {

enum class QualityPreset : int {
  Low = 0,
  Medium = 1,
  High = 2,
  Ultra = 3,
  Custom = 4,
};

enum class ShadowQuality : int {
  Low = 0,
  Medium = 1,
  High = 2,
};

enum class VolumetricQuality : int {
  Off = 0,
  Low = 1,
  Medium = 2,
  High = 3,
};

enum class ReflectionsQuality : int {
  Off = 0,
  On = 1,
};

enum class AoGiQuality : int {
  Off = 0,
  Low = 1,  // GTAO only
  High = 2, // GTAO + SSGI
};

enum class FoliageQuality : int {
  Low = 0,
  Medium = 1,
  High = 2,
};

enum class PostFxQuality : int {
  Off = 0,
  Bloom = 1,
  Full = 2, // Bloom + Macro DoF
};

enum class VSyncMode : int {
  Adaptive = 0, // SDL_GL_SetSwapInterval(-1) with fallback to 1
  On = 1,       // SDL_GL_SetSwapInterval(1)
  Off = 2,      // SDL_GL_SetSwapInterval(0)
};

inline constexpr std::array<float, 5> kRenderScaleSteps{
    0.50f, 0.67f, 0.75f, 0.85f, 1.00f};

inline constexpr int kMinRenderWidth = 320;
inline constexpr int kMinRenderHeight = 180;

inline int renderScaleIndex(float scale) noexcept {
  if (!std::isfinite(scale))
    return int(kRenderScaleSteps.size()) - 1;
  float clamped = std::clamp(scale, kRenderScaleSteps.front(),
                             kRenderScaleSteps.back());
  int best = 0;
  float bestDist = std::abs(clamped - kRenderScaleSteps[0]);
  for (int i = 1; i < int(kRenderScaleSteps.size()); ++i) {
    float d = std::abs(clamped - kRenderScaleSteps[size_t(i)]);
    if (d < bestDist) {
      bestDist = d;
      best = i;
    }
  }
  return best;
}

inline float snapRenderScale(float scale) noexcept {
  return kRenderScaleSteps[size_t(renderScaleIndex(scale))];
}

// Compute internal scene render dimensions from window pixel size and render
// scale. At native scale (1.00) returns the exact window dimensions unchanged.
// Below 1.00 clamps to at least 320x180 and never exceeds the window size when
// the window is at least 320x180.
inline std::pair<int, int> renderDimensions(int windowW, int windowH,
                                            float scale) noexcept {
  int w = std::max(1, windowW);
  int h = std::max(1, windowH);
  float s = snapRenderScale(scale);
  if (s >= 0.999f)
    return {w, h};
  int rw = std::max(kMinRenderWidth, int(std::lround(double(w) * double(s))));
  int rh = std::max(kMinRenderHeight, int(std::lround(double(h) * double(s))));
  if (w >= kMinRenderWidth)
    rw = std::min(rw, w);
  if (h >= kMinRenderHeight)
    rh = std::min(rh, h);
  return {rw, rh};
}

inline const char *presetName(QualityPreset p) noexcept {
  switch (p) {
  case QualityPreset::Low:
    return "Low";
  case QualityPreset::Medium:
    return "Medium";
  case QualityPreset::High:
    return "High";
  case QualityPreset::Ultra:
    return "Ultra";
  case QualityPreset::Custom:
    return "Custom";
  }
  return "High";
}

inline const char *shadowName(ShadowQuality q) noexcept {
  switch (q) {
  case ShadowQuality::Low:
    return "Low";
  case ShadowQuality::Medium:
    return "Medium";
  case ShadowQuality::High:
    return "High";
  }
  return "High";
}

inline const char *volumetricName(VolumetricQuality q) noexcept {
  switch (q) {
  case VolumetricQuality::Off:
    return "Off";
  case VolumetricQuality::Low:
    return "Low";
  case VolumetricQuality::Medium:
    return "Medium";
  case VolumetricQuality::High:
    return "High";
  }
  return "High";
}

inline const char *reflectionsName(ReflectionsQuality q) noexcept {
  return q == ReflectionsQuality::On ? "On" : "Off";
}

inline const char *aoGiName(AoGiQuality q) noexcept {
  switch (q) {
  case AoGiQuality::Off:
    return "Off";
  case AoGiQuality::Low:
    return "Low";
  case AoGiQuality::High:
    return "High";
  }
  return "High";
}

inline const char *foliageName(FoliageQuality q) noexcept {
  switch (q) {
  case FoliageQuality::Low:
    return "Low";
  case FoliageQuality::Medium:
    return "Medium";
  case FoliageQuality::High:
    return "High";
  }
  return "High";
}

inline const char *postFxName(PostFxQuality q) noexcept {
  switch (q) {
  case PostFxQuality::Off:
    return "Off";
  case PostFxQuality::Bloom:
    return "Bloom";
  case PostFxQuality::Full:
    return "Full";
  }
  return "Full";
}

inline const char *vsyncName(VSyncMode m) noexcept {
  switch (m) {
  case VSyncMode::Adaptive:
    return "Adaptive";
  case VSyncMode::On:
    return "On";
  case VSyncMode::Off:
    return "Off";
  }
  return "Adaptive";
}

namespace detail {

inline std::string toLowerAscii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char ch : s)
    out.push_back(char(std::tolower(ch)));
  return out;
}

inline std::string toUpperAscii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char ch : s)
    out.push_back(char(std::toupper(ch)));
  return out;
}

inline int wrapIndex(int idx, int delta, int count) noexcept {
  if (count <= 0)
    return 0;
  int v = (idx + delta) % count;
  if (v < 0)
    v += count;
  return v;
}

} // namespace detail

inline std::optional<QualityPreset> parsePresetArg(std::string_view text) {
  auto low = detail::toLowerAscii(text);
  if (low == "low")
    return QualityPreset::Low;
  if (low == "medium" || low == "med")
    return QualityPreset::Medium;
  if (low == "high")
    return QualityPreset::High;
  if (low == "ultra")
    return QualityPreset::Ultra;
  return std::nullopt;
}

struct GraphicsSettings {
  QualityPreset preset = QualityPreset::High;
  float renderScale = 1.00f;
  ShadowQuality shadows = ShadowQuality::Medium;
  VolumetricQuality volumetrics = VolumetricQuality::Medium;
  ReflectionsQuality reflections = ReflectionsQuality::On;
  AoGiQuality aoGi = AoGiQuality::Low;
  FoliageQuality foliage = FoliageQuality::High;
  PostFxQuality postFx = PostFxQuality::Bloom;
  VSyncMode vsync = VSyncMode::Adaptive;
  uint64_t revision = 1;

  bool qualityEquals(const GraphicsSettings &o) const noexcept {
    return renderScaleIndex(renderScale) == renderScaleIndex(o.renderScale) &&
           shadows == o.shadows && volumetrics == o.volumetrics &&
           reflections == o.reflections && aoGi == o.aoGi &&
           foliage == o.foliage && postFx == o.postFx;
  }

  static GraphicsSettings fromPreset(QualityPreset p,
                                     VSyncMode vsync = VSyncMode::Adaptive) noexcept {
    GraphicsSettings s{};
    s.vsync = vsync;
    switch (p) {
    case QualityPreset::Low:
      s.preset = QualityPreset::Low;
      s.renderScale = 0.67f;
      s.shadows = ShadowQuality::Low;
      s.volumetrics = VolumetricQuality::Off;
      s.reflections = ReflectionsQuality::Off;
      s.aoGi = AoGiQuality::Off;
      s.foliage = FoliageQuality::Low;
      s.postFx = PostFxQuality::Off;
      break;
    case QualityPreset::Medium:
      s.preset = QualityPreset::Medium;
      s.renderScale = 0.75f;
      s.shadows = ShadowQuality::Medium;
      s.volumetrics = VolumetricQuality::Low;
      s.reflections = ReflectionsQuality::Off;
      s.aoGi = AoGiQuality::Low;
      s.foliage = FoliageQuality::Medium;
      s.postFx = PostFxQuality::Bloom;
      break;
    case QualityPreset::High:
    case QualityPreset::Custom:
      s.preset = QualityPreset::High;
      s.renderScale = 1.00f;
      s.shadows = ShadowQuality::Medium;
      s.volumetrics = VolumetricQuality::Medium;
      s.reflections = ReflectionsQuality::On;
      s.aoGi = AoGiQuality::Low;
      s.foliage = FoliageQuality::High;
      s.postFx = PostFxQuality::Bloom;
      break;
    case QualityPreset::Ultra:
      s.preset = QualityPreset::Ultra;
      s.renderScale = 1.00f;
      s.shadows = ShadowQuality::High;
      s.volumetrics = VolumetricQuality::High;
      s.reflections = ReflectionsQuality::On;
      s.aoGi = AoGiQuality::High;
      s.foliage = FoliageQuality::High;
      s.postFx = PostFxQuality::Full;
      break;
    }
    return s;
  }

  QualityPreset detectPreset() const noexcept {
    for (QualityPreset p : {QualityPreset::Low, QualityPreset::Medium,
                            QualityPreset::High, QualityPreset::Ultra}) {
      if (qualityEquals(fromPreset(p, vsync)))
        return p;
    }
    return QualityPreset::Custom;
  }

  void clampAndSyncPreset() noexcept {
    renderScale = snapRenderScale(renderScale);
    shadows = static_cast<ShadowQuality>(std::clamp(int(shadows), 0, 2));
    volumetrics =
        static_cast<VolumetricQuality>(std::clamp(int(volumetrics), 0, 3));
    reflections =
        static_cast<ReflectionsQuality>(std::clamp(int(reflections), 0, 1));
    aoGi = static_cast<AoGiQuality>(std::clamp(int(aoGi), 0, 2));
    foliage = static_cast<FoliageQuality>(std::clamp(int(foliage), 0, 2));
    postFx = static_cast<PostFxQuality>(std::clamp(int(postFx), 0, 2));
    vsync = static_cast<VSyncMode>(std::clamp(int(vsync), 0, 2));
    preset = detectPreset();
  }

  bool applyPreset(QualityPreset p) noexcept {
    if (p == QualityPreset::Custom)
      return false;
    GraphicsSettings target = fromPreset(p, vsync);
    bool changed = !qualityEquals(target) || preset != p;
    renderScale = target.renderScale;
    shadows = target.shadows;
    volumetrics = target.volumetrics;
    reflections = target.reflections;
    aoGi = target.aoGi;
    foliage = target.foliage;
    postFx = target.postFx;
    preset = p;
    if (changed)
      ++revision;
    return changed;
  }

  bool cyclePreset(int delta) noexcept {
    int base = preset == QualityPreset::Custom
                   ? (delta >= 0 ? -1 : 0)
                   : int(preset);
    int next = detail::wrapIndex(base, delta, 4);
    return applyPreset(static_cast<QualityPreset>(next));
  }

  bool setRenderScale(float scale) noexcept {
    float snapped = snapRenderScale(scale);
    if (renderScaleIndex(snapped) == renderScaleIndex(renderScale))
      return false;
    renderScale = snapped;
    preset = detectPreset();
    ++revision;
    return true;
  }

  bool cycleRenderScale(int delta) noexcept {
    int cur = renderScaleIndex(renderScale);
    int next = detail::wrapIndex(cur, delta, int(kRenderScaleSteps.size()));
    return setRenderScale(kRenderScaleSteps[size_t(next)]);
  }

  bool setShadows(ShadowQuality q) noexcept {
    q = static_cast<ShadowQuality>(std::clamp(int(q), 0, 2));
    if (shadows == q)
      return false;
    shadows = q;
    preset = detectPreset();
    ++revision;
    return true;
  }

  bool cycleShadows(int delta) noexcept {
    return setShadows(
        static_cast<ShadowQuality>(detail::wrapIndex(int(shadows), delta, 3)));
  }

  bool setVolumetrics(VolumetricQuality q) noexcept {
    q = static_cast<VolumetricQuality>(std::clamp(int(q), 0, 3));
    if (volumetrics == q)
      return false;
    volumetrics = q;
    preset = detectPreset();
    ++revision;
    return true;
  }

  bool cycleVolumetrics(int delta) noexcept {
    return setVolumetrics(static_cast<VolumetricQuality>(
        detail::wrapIndex(int(volumetrics), delta, 4)));
  }

  bool setReflections(ReflectionsQuality q) noexcept {
    q = static_cast<ReflectionsQuality>(std::clamp(int(q), 0, 1));
    if (reflections == q)
      return false;
    reflections = q;
    preset = detectPreset();
    ++revision;
    return true;
  }

  bool cycleReflections(int delta) noexcept {
    return setReflections(static_cast<ReflectionsQuality>(
        detail::wrapIndex(int(reflections), delta, 2)));
  }

  bool setAoGi(AoGiQuality q) noexcept {
    q = static_cast<AoGiQuality>(std::clamp(int(q), 0, 2));
    if (aoGi == q)
      return false;
    aoGi = q;
    preset = detectPreset();
    ++revision;
    return true;
  }

  bool cycleAoGi(int delta) noexcept {
    return setAoGi(
        static_cast<AoGiQuality>(detail::wrapIndex(int(aoGi), delta, 3)));
  }

  bool setFoliage(FoliageQuality q) noexcept {
    q = static_cast<FoliageQuality>(std::clamp(int(q), 0, 2));
    if (foliage == q)
      return false;
    foliage = q;
    preset = detectPreset();
    ++revision;
    return true;
  }

  bool cycleFoliage(int delta) noexcept {
    return setFoliage(static_cast<FoliageQuality>(
        detail::wrapIndex(int(foliage), delta, 3)));
  }

  bool setPostFx(PostFxQuality q) noexcept {
    q = static_cast<PostFxQuality>(std::clamp(int(q), 0, 2));
    if (postFx == q)
      return false;
    postFx = q;
    preset = detectPreset();
    ++revision;
    return true;
  }

  bool cyclePostFx(int delta) noexcept {
    return setPostFx(
        static_cast<PostFxQuality>(detail::wrapIndex(int(postFx), delta, 3)));
  }

  bool setVSync(VSyncMode m) noexcept {
    m = static_cast<VSyncMode>(std::clamp(int(m), 0, 2));
    if (vsync == m)
      return false;
    vsync = m;
    ++revision;
    return true;
  }

  bool cycleVSync(int delta) noexcept {
    return setVSync(
        static_cast<VSyncMode>(detail::wrapIndex(int(vsync), delta, 3)));
  }

  // Compact JSON (default) for telemetry logs, or pretty JSON for disk file.
  std::string toJson(bool pretty = false) const {
    char scaleBuf[16]{};
    std::snprintf(scaleBuf, sizeof(scaleBuf), "%.2f",
                  double(snapRenderScale(renderScale)));
    const char *nl = pretty ? "\n" : "";
    const char *ind = pretty ? "  " : "";
    const char *sp = pretty ? " " : "";
    std::ostringstream os;
    os << "{" << nl
       << ind << "\"preset\":" << sp << "\"" << presetName(preset) << "\"," << nl
       << ind << "\"render_scale\":" << sp << scaleBuf << "," << nl
       << ind << "\"shadows\":" << sp << "\"" << shadowName(shadows) << "\"," << nl
       << ind << "\"volumetrics\":" << sp << "\"" << volumetricName(volumetrics) << "\"," << nl
       << ind << "\"reflections\":" << sp << "\"" << reflectionsName(reflections) << "\"," << nl
       << ind << "\"ao_gi\":" << sp << "\"" << aoGiName(aoGi) << "\"," << nl
       << ind << "\"foliage\":" << sp << "\"" << foliageName(foliage) << "\"," << nl
       << ind << "\"post_fx\":" << sp << "\"" << postFxName(postFx) << "\"," << nl
       << ind << "\"vsync\":" << sp << "\"" << vsyncName(vsync) << "\"," << nl
       << ind << "\"revision\":" << sp << revision << nl
       << "}";
    if (pretty)
      os << "\n";
    return os.str();
  }

  // Parse a flat JSON object into `out`. Any invalid or out-of-range values are
  // clamped cleanly to valid bounds rather than throwing.
  static bool parseJson(std::string_view text, GraphicsSettings &out,
                        std::string *error = nullptr) {
    size_t pos = 0;
    auto skipWs = [&] {
      while (pos < text.size() &&
             (text[pos] == ' ' || text[pos] == '\t' || text[pos] == '\r' ||
              text[pos] == '\n'))
        ++pos;
    };
    auto parseString = [&](std::string &s) -> bool {
      skipWs();
      if (pos >= text.size() || text[pos] != '"')
        return false;
      ++pos;
      s.clear();
      while (pos < text.size()) {
        char c = text[pos++];
        if (c == '"')
          return true;
        if (c == '\\' && pos < text.size()) {
          char esc = text[pos++];
          switch (esc) {
          case '"':
          case '\\':
          case '/':
            s.push_back(esc);
            break;
          case 'n':
            s.push_back('\n');
            break;
          case 'r':
            s.push_back('\r');
            break;
          case 't':
            s.push_back('\t');
            break;
          default:
            s.push_back(esc);
            break;
          }
        } else {
          s.push_back(c);
        }
      }
      return false;
    };
    auto parseRawValue = [&](std::string &val, bool &isString) -> bool {
      skipWs();
      if (pos >= text.size())
        return false;
      if (text[pos] == '"') {
        isString = true;
        return parseString(val);
      }
      isString = false;
      size_t start = pos;
      if (text[pos] == '{' || text[pos] == '[') {
        int depth = 0;
        bool inStr = false;
        while (pos < text.size()) {
          char c = text[pos++];
          if (inStr) {
            if (c == '\\' && pos < text.size())
              ++pos;
            else if (c == '"')
              inStr = false;
          } else {
            if (c == '"')
              inStr = true;
            else if (c == '{' || c == '[')
              ++depth;
            else if (c == '}' || c == ']') {
              if (--depth == 0)
                break;
            }
          }
        }
        val.assign(text.substr(start, pos - start));
        return depth == 0;
      }
      while (pos < text.size() && text[pos] != ',' && text[pos] != '}' &&
             text[pos] != ' ' && text[pos] != '\t' && text[pos] != '\r' &&
             text[pos] != '\n')
        ++pos;
      val.assign(text.substr(start, pos - start));
      return !val.empty();
    };

    skipWs();
    if (pos >= text.size() || text[pos] != '{') {
      if (error)
        *error = "Expected JSON object";
      return false;
    }
    ++pos;

    GraphicsSettings parsed = GraphicsSettings::fromPreset(QualityPreset::High);
    bool presetSeen = false;
    bool hasRenderScale = false, hasShadows = false, hasVolumetrics = false,
         hasReflections = false, hasAoGi = false, hasFoliage = false,
         hasPostFx = false, hasVsync = false;
    GraphicsSettings explicitFields = parsed;
    QualityPreset requestedPreset = QualityPreset::High;

    auto parseDouble = [](const std::string &s, double &v) -> bool {
      char *end = nullptr;
      v = std::strtod(s.c_str(), &end);
      return end && end != s.c_str() && *end == '\0' && std::isfinite(v);
    };

    while (pos < text.size()) {
      skipWs();
      if (pos < text.size() && text[pos] == '}') {
        ++pos;
        break;
      }
      std::string key;
      if (!parseString(key)) {
        if (error)
          *error = "Malformed JSON key";
        return false;
      }
      skipWs();
      if (pos >= text.size() || text[pos] != ':') {
        if (error)
          *error = "Expected ':' after key " + key;
        return false;
      }
      ++pos;
      std::string val;
      bool isStr = false;
      if (!parseRawValue(val, isStr)) {
        if (error)
          *error = "Malformed JSON value for key " + key;
        return false;
      }
      std::string low = detail::toLowerAscii(val);
      double num = 0.0;
      bool hasNum = !isStr && parseDouble(val, num);

      if (key == "preset") {
        if (auto p = parsePresetArg(val)) {
          requestedPreset = *p;
          presetSeen = true;
        } else if (hasNum) {
          int iv = std::clamp(int(std::lround(num)), 0, 3);
          requestedPreset = static_cast<QualityPreset>(iv);
          presetSeen = true;
        }
      } else if (key == "render_scale") {
        if (hasNum) {
          explicitFields.renderScale = snapRenderScale(float(num));
          hasRenderScale = true;
        } else if (parseDouble(val, num)) {
          explicitFields.renderScale = snapRenderScale(float(num));
          hasRenderScale = true;
        }
      } else if (key == "shadows") {
        if (low == "low") {
          explicitFields.shadows = ShadowQuality::Low;
          hasShadows = true;
        } else if (low == "medium" || low == "med") {
          explicitFields.shadows = ShadowQuality::Medium;
          hasShadows = true;
        } else if (low == "high") {
          explicitFields.shadows = ShadowQuality::High;
          hasShadows = true;
        } else if (hasNum) {
          explicitFields.shadows =
              static_cast<ShadowQuality>(std::clamp(int(std::lround(num)), 0, 2));
          hasShadows = true;
        }
      } else if (key == "volumetrics") {
        if (low == "off") {
          explicitFields.volumetrics = VolumetricQuality::Off;
          hasVolumetrics = true;
        } else if (low == "low") {
          explicitFields.volumetrics = VolumetricQuality::Low;
          hasVolumetrics = true;
        } else if (low == "medium" || low == "med") {
          explicitFields.volumetrics = VolumetricQuality::Medium;
          hasVolumetrics = true;
        } else if (low == "high") {
          explicitFields.volumetrics = VolumetricQuality::High;
          hasVolumetrics = true;
        } else if (hasNum) {
          explicitFields.volumetrics = static_cast<VolumetricQuality>(
              std::clamp(int(std::lround(num)), 0, 3));
          hasVolumetrics = true;
        }
      } else if (key == "reflections") {
        if (low == "off" || low == "false" || low == "0") {
          explicitFields.reflections = ReflectionsQuality::Off;
          hasReflections = true;
        } else if (low == "on" || low == "true" || low == "1") {
          explicitFields.reflections = ReflectionsQuality::On;
          hasReflections = true;
        } else if (hasNum) {
          explicitFields.reflections = num >= 0.5 ? ReflectionsQuality::On
                                                  : ReflectionsQuality::Off;
          hasReflections = true;
        }
      } else if (key == "ao_gi") {
        if (low == "off") {
          explicitFields.aoGi = AoGiQuality::Off;
          hasAoGi = true;
        } else if (low == "low" || low == "gtao") {
          explicitFields.aoGi = AoGiQuality::Low;
          hasAoGi = true;
        } else if (low == "high" || low == "ssgi") {
          explicitFields.aoGi = AoGiQuality::High;
          hasAoGi = true;
        } else if (hasNum) {
          explicitFields.aoGi =
              static_cast<AoGiQuality>(std::clamp(int(std::lround(num)), 0, 2));
          hasAoGi = true;
        }
      } else if (key == "foliage") {
        if (low == "low") {
          explicitFields.foliage = FoliageQuality::Low;
          hasFoliage = true;
        } else if (low == "medium" || low == "med") {
          explicitFields.foliage = FoliageQuality::Medium;
          hasFoliage = true;
        } else if (low == "high") {
          explicitFields.foliage = FoliageQuality::High;
          hasFoliage = true;
        } else if (hasNum) {
          explicitFields.foliage = static_cast<FoliageQuality>(
              std::clamp(int(std::lround(num)), 0, 2));
          hasFoliage = true;
        }
      } else if (key == "post_fx") {
        if (low == "off") {
          explicitFields.postFx = PostFxQuality::Off;
          hasPostFx = true;
        } else if (low == "bloom") {
          explicitFields.postFx = PostFxQuality::Bloom;
          hasPostFx = true;
        } else if (low == "full") {
          explicitFields.postFx = PostFxQuality::Full;
          hasPostFx = true;
        } else if (hasNum) {
          explicitFields.postFx =
              static_cast<PostFxQuality>(std::clamp(int(std::lround(num)), 0, 2));
          hasPostFx = true;
        }
      } else if (key == "vsync") {
        if (low == "adaptive") {
          explicitFields.vsync = VSyncMode::Adaptive;
          hasVsync = true;
        } else if (low == "on" || low == "true" || low == "1") {
          explicitFields.vsync = VSyncMode::On;
          hasVsync = true;
        } else if (low == "off" || low == "false" || low == "0") {
          explicitFields.vsync = VSyncMode::Off;
          hasVsync = true;
        } else if (hasNum) {
          int iv = std::clamp(int(std::lround(num)), 0, 2);
          explicitFields.vsync = static_cast<VSyncMode>(iv);
          hasVsync = true;
        }
      }

      skipWs();
      if (pos < text.size() && text[pos] == ',') {
        ++pos;
      } else if (pos < text.size() && text[pos] == '}') {
        ++pos;
        break;
      } else {
        if (error)
          *error = "Expected ',' or '}' in JSON object";
        return false;
      }
    }

    if (presetSeen)
      parsed = GraphicsSettings::fromPreset(requestedPreset);
    if (hasRenderScale)
      parsed.renderScale = explicitFields.renderScale;
    if (hasShadows)
      parsed.shadows = explicitFields.shadows;
    if (hasVolumetrics)
      parsed.volumetrics = explicitFields.volumetrics;
    if (hasReflections)
      parsed.reflections = explicitFields.reflections;
    if (hasAoGi)
      parsed.aoGi = explicitFields.aoGi;
    if (hasFoliage)
      parsed.foliage = explicitFields.foliage;
    if (hasPostFx)
      parsed.postFx = explicitFields.postFx;
    if (hasVsync)
      parsed.vsync = explicitFields.vsync;
    parsed.revision = std::max<uint64_t>(1, out.revision + 1);
    parsed.clampAndSyncPreset();
    out = parsed;
    return true;
  }

  static bool loadFromFile(const std::filesystem::path &path,
                           GraphicsSettings &out,
                           std::string *error = nullptr) {
    std::error_code ec;
    if (!std::filesystem::exists(path, ec) || ec) {
      if (error)
        *error = "File does not exist";
      return false;
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) {
      if (error)
        *error = "Cannot open file for reading";
      return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    return parseJson(ss.str(), out, error);
  }

  bool saveToFile(const std::filesystem::path &path,
                  std::string *error = nullptr) const {
    std::error_code ec;
    if (path.has_parent_path())
      std::filesystem::create_directories(path.parent_path(), ec);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
      if (error)
        *error = "Cannot open file for writing";
      return false;
    }
    const std::string data = toJson(true);
    out.write(data.data(), std::streamsize(data.size()));
    out.flush();
    if (!out.good()) {
      if (error)
        *error = "Failed writing graphics settings JSON";
      return false;
    }
    return true;
  }
};

// Interactive menu state and row formatting for the Esc Graphics Settings HUD.
enum class MenuRow : int {
  Preset = 0,
  RenderScale = 1,
  Shadows = 2,
  Volumetrics = 3,
  Reflections = 4,
  AoGi = 5,
  Foliage = 6,
  PostFx = 7,
  VSync = 8,
  Close = 9,
  Count = 10,
};

struct MenuAction {
  bool changed = false;
  bool vsyncChanged = false;
  bool renderScaleChanged = false;
  bool closeRequested = false;
};

struct GraphicsMenuState {
  bool open = false;
  int selectedRow = 0;
  bool hadRelativeMouse = false;
  double fpsEma = 0.0;
  double frameMsEma = 0.0;
  bool hasTiming = false;

  static constexpr int kRowCount = int(MenuRow::Count);

  void moveSelection(int delta) noexcept {
    selectedRow = detail::wrapIndex(selectedRow, delta, kRowCount);
  }

  void updateFrameTiming(double frameMs) noexcept {
    if (!(frameMs > 0.0) || !std::isfinite(frameMs))
      return;
    double clamped = std::clamp(frameMs, 0.05, 500.0);
    if (!hasTiming) {
      frameMsEma = clamped;
      hasTiming = true;
    } else {
      frameMsEma = frameMsEma * 0.85 + clamped * 0.15;
    }
    fpsEma = frameMsEma > 1e-4 ? std::min(9999.9, 1000.0 / frameMsEma) : 0.0;
  }

  MenuAction adjustSelected(GraphicsSettings &settings, int delta) noexcept {
    MenuAction act{};
    const float prevScale = settings.renderScale;
    switch (static_cast<MenuRow>(selectedRow)) {
    case MenuRow::Preset:
      act.changed = settings.cyclePreset(delta);
      act.renderScaleChanged =
          renderScaleIndex(prevScale) != renderScaleIndex(settings.renderScale);
      break;
    case MenuRow::RenderScale:
      act.changed = settings.cycleRenderScale(delta);
      act.renderScaleChanged = act.changed;
      break;
    case MenuRow::Shadows:
      act.changed = settings.cycleShadows(delta);
      break;
    case MenuRow::Volumetrics:
      act.changed = settings.cycleVolumetrics(delta);
      break;
    case MenuRow::Reflections:
      act.changed = settings.cycleReflections(delta);
      break;
    case MenuRow::AoGi:
      act.changed = settings.cycleAoGi(delta);
      break;
    case MenuRow::Foliage:
      act.changed = settings.cycleFoliage(delta);
      break;
    case MenuRow::PostFx:
      act.changed = settings.cyclePostFx(delta);
      break;
    case MenuRow::VSync:
      act.changed = settings.cycleVSync(delta);
      act.vsyncChanged = act.changed;
      break;
    case MenuRow::Close:
      act.closeRequested = true;
      break;
    case MenuRow::Count:
      break;
    }
    return act;
  }

  static const char *rowLabel(int row) noexcept {
    switch (static_cast<MenuRow>(row)) {
    case MenuRow::Preset:
      return "PRESET";
    case MenuRow::RenderScale:
      return "RENDER SCALE";
    case MenuRow::Shadows:
      return "SHADOWS";
    case MenuRow::Volumetrics:
      return "VOLUMETRICS";
    case MenuRow::Reflections:
      return "REFLECTIONS";
    case MenuRow::AoGi:
      return "AO & GI";
    case MenuRow::Foliage:
      return "FOLIAGE & DETAIL";
    case MenuRow::PostFx:
      return "POST FX";
    case MenuRow::VSync:
      return "VSYNC";
    case MenuRow::Close:
      return "CLOSE [ESC]";
    case MenuRow::Count:
      break;
    }
    return "";
  }

  static std::string rowValue(int row, const GraphicsSettings &s) {
    switch (static_cast<MenuRow>(row)) {
    case MenuRow::Preset:
      return detail::toUpperAscii(presetName(s.preset));
    case MenuRow::RenderScale: {
      char buf[16]{};
      std::snprintf(buf, sizeof(buf), "%d%%",
                    int(std::lround(double(snapRenderScale(s.renderScale)) * 100.0)));
      return std::string(buf);
    }
    case MenuRow::Shadows:
      return detail::toUpperAscii(shadowName(s.shadows));
    case MenuRow::Volumetrics:
      return detail::toUpperAscii(volumetricName(s.volumetrics));
    case MenuRow::Reflections:
      return detail::toUpperAscii(reflectionsName(s.reflections));
    case MenuRow::AoGi:
      switch (s.aoGi) {
      case AoGiQuality::Off:
        return "OFF";
      case AoGiQuality::Low:
        return "LOW (GTAO)";
      case AoGiQuality::High:
        return "HIGH (GTAO+SSGI)";
      }
      return "HIGH";
    case MenuRow::Foliage:
      return detail::toUpperAscii(foliageName(s.foliage));
    case MenuRow::PostFx:
      return detail::toUpperAscii(postFxName(s.postFx));
    case MenuRow::VSync:
      return detail::toUpperAscii(vsyncName(s.vsync));
    case MenuRow::Close:
      return "ENTER";
    case MenuRow::Count:
      break;
    }
    return "";
  }
};

} // namespace planet::graphics
