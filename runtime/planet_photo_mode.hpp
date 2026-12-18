#pragma once
// Interactive Photo Mode (physical camera controls, spherical orbit/dolly/roll,
// time-of-day sun & cloudiness scrub, optical DoF parameters, rule-of-thirds
// viewfinder, lossless PNG capture to screenshots/) and Live Minimal GPU
// Telemetry Overlay wired to Wave 4's non-stalling GL_TIMESTAMP GpuProfiler.
#include "gpu_profiler.hpp"
#include "graphics_settings.hpp"
#include "planet_frame.hpp"
#include "planet_render_state.hpp"
#include "planet_tour.hpp"
#include <GL/glew.h>
#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <iomanip>
#include <png.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace planet::photo {

// 35 mm full-frame sensor (36 mm x 24 mm) physical optical constants.
inline constexpr float kSensorHeightMm = 24.0f;
inline constexpr float kMinFocalMm = 24.0f;
inline constexpr float kMaxFocalMm = 135.0f;
inline constexpr float kMinEvBias = -2.0f;
inline constexpr float kMaxEvBias = 2.0f;
inline constexpr float kMinFStop = 1.4f;
inline constexpr float kMaxFStop = 16.0f;
inline constexpr float kMinFocusM = 0.5f;
inline constexpr float kMaxFocusM = 5000.0f;
inline constexpr float kMaxRollDeg = 45.0f;
inline constexpr float kMinSunElevDeg = -10.0f;
inline constexpr float kMaxSunElevDeg = 85.0f;

inline float clampFocalMm(float mm) noexcept {
  return std::clamp(mm, kMinFocalMm, kMaxFocalMm);
}
inline float clampEvBias(float ev) noexcept {
  return std::clamp(ev, kMinEvBias, kMaxEvBias);
}
inline float clampFStop(float n) noexcept {
  return std::clamp(n, kMinFStop, kMaxFStop);
}
inline float clampFocusM(float d) noexcept {
  return std::clamp(d, kMinFocusM, kMaxFocusM);
}
inline float clampRollDeg(float deg) noexcept {
  return std::clamp(deg, -kMaxRollDeg, kMaxRollDeg);
}
inline float clampCloudiness(float c) noexcept {
  return std::clamp(c, 0.0f, 1.0f);
}

inline float focalLengthToVerticalFovRad(float focalMm) noexcept {
  float f = clampFocalMm(focalMm);
  return 2.0f * std::atan((0.5f * kSensorHeightMm) / f);
}

inline float verticalFovRadToFocalLength(float vfovRad) noexcept {
  float half = std::clamp(vfovRad * 0.5f, 0.04f, 1.35f);
  float mm = (0.5f * kSensorHeightMm) / std::tan(half);
  return clampFocalMm(mm);
}

inline float exposureBiasToGain(float evBias) noexcept {
  return std::exp2(clampEvBias(evBias));
}

// Thin-lens physical signed Circle-of-Confusion radius in pixels.
// Negative = foreground nearer than focus plane; positive = background farther.
// depthM <= 0 or non-finite represents sky at optical infinity.
inline float computeSignedCocPx(float depthM, float focusDistanceM,
                                float focalLengthMm, float fStop,
                                int viewportHeightPx,
                                float maxRadiusPx = 18.0f) noexcept {
  float f = clampFocalMm(focalLengthMm) * 0.001f;
  float s1 = std::max(f + 0.05f, clampFocusM(focusDistanceM));
  float N = clampFStop(fStop);
  float factor = (f * f) / (N * (s1 - f));
  float rel = 1.0f;
  if (depthM > 0.0f && std::isfinite(depthM)) {
    rel = (depthM - s1) / std::max(depthM, 0.05f);
  }
  float cocMm = factor * rel * 1000.0f;
  float rPx = 0.5f * (cocMm / kSensorHeightMm) * float(std::max(1, viewportHeightPx));
  float cap = std::max(0.5f, maxRadiusPx);
  return std::clamp(rPx, -cap, cap);
}

inline float cloudinessToBias(float cloudiness) noexcept {
  return (clampCloudiness(cloudiness) - 0.5f) * 1.10f;
}

// Local tangent basis (east, north, up) on the planet sphere.
inline void localTangentBasis(const Axis &radialUp, Axis &east,
                              Axis &north) noexcept {
  Axis up = tour::safeNormalized(radialUp, Axis{0., 1., 0.});
  Axis pole = std::abs(up.z) < 0.92 ? Axis{0., 0., 1.} : Axis{0., 1., 0.};
  east = tour::safeNormalized(wedge(pole, up), Axis{1., 0., 0.});
  north = tour::safeNormalized(wedge(up, east), Axis{0., 0., 1.});
}

inline V3 computeSunDirectionLocal(const Axis &radialUp, float elevationDeg,
                                   float azimuthDeg) noexcept {
  Axis up = tour::safeNormalized(radialUp, Axis{0., 1., 0.});
  Axis east{}, north{};
  localTangentBasis(up, east, north);
  double elev =
      double(std::clamp(elevationDeg, kMinSunElevDeg, kMaxSunElevDeg)) *
      (pi / 180.0);
  double az = double(azimuthDeg) * (pi / 180.0);
  double ce = std::cos(elev), se = std::sin(elev);
  Axis horiz = north * std::cos(az) + east * std::sin(az);
  return tour::safeNormalized(horiz * ce + up * se, up).render();
}

inline void extractSunAnglesLocal(const Axis &radialUp, V3 sunDir,
                                  float &elevationDeg,
                                  float &azimuthDeg) noexcept {
  Axis up = tour::safeNormalized(radialUp, Axis{0., 1., 0.});
  Axis east{}, north{};
  localTangentBasis(up, east, north);
  Axis s = tour::safeNormalized(axis(sunDir), up);
  double sinE = std::clamp(inner(s, up), -1.0, 1.0);
  elevationDeg = std::clamp(float(std::asin(sinE) * (180.0 / pi)),
                            kMinSunElevDeg, kMaxSunElevDeg);
  double nComp = inner(s, north);
  double eComp = inner(s, east);
  double az = std::atan2(eComp, nComp) * (180.0 / pi);
  if (az < 0.0)
    az += 360.0;
  azimuthDeg = float(az);
}

inline void applyCameraBasis(const FlightFrame &cam, float focalMm,
                             float rollDeg, RenderFrame &out) noexcept {
  out.eyeD = cam.radial * (double(radius) + cam.altitude);
  out.eye = out.eyeD.render();
  out.forward = cam.forward();
  V3 r = cam.right();
  V3 u = cam.up();
  float rollRad = clampRollDeg(rollDeg) * float(pi / 180.0);
  if (std::abs(rollRad) > 1e-5f) {
    float c = std::cos(rollRad), s = std::sin(rollRad);
    out.right = unit(r * c - u * s);
    out.up = unit(u * c + r * s);
  } else {
    out.right = r;
    out.up = u;
  }
  out.fov = focalLengthToVerticalFovRad(focalMm);
}

inline std::string sanitizeSlug(const std::string &raw) {
  std::string out;
  out.reserve(raw.size());
  bool lastDash = false;
  for (unsigned char ch : raw) {
    if (std::isalnum(ch)) {
      out.push_back(char(std::tolower(ch)));
      lastDash = false;
    } else if ((ch == '-' || ch == '_' || ch == ' ') && !out.empty() &&
               !lastDash) {
      out.push_back('-');
      lastDash = true;
    }
  }
  while (!out.empty() && out.back() == '-')
    out.pop_back();
  return out.empty() ? std::string("planet") : out;
}

inline std::filesystem::path
makeScreenshotPath(const std::filesystem::path &dir,
                   const std::string &biomeSlug) {
  auto now = std::chrono::system_clock::now();
  std::time_t tt = std::chrono::system_clock::to_time_t(now);
  std::tm tmBuf{};
#if defined(_WIN32)
  localtime_s(&tmBuf, &tt);
#else
  localtime_r(&tt, &tmBuf);
#endif
  char ts[32]{};
  std::snprintf(ts, sizeof(ts), "%04d%02d%02d_%02d%02d%02d",
                tmBuf.tm_year + 1900, tmBuf.tm_mon + 1, tmBuf.tm_mday,
                tmBuf.tm_hour, tmBuf.tm_min, tmBuf.tm_sec);
  std::string slug = sanitizeSlug(biomeSlug);
  std::filesystem::path candidate = dir / (std::string(ts) + "_" + slug + ".png");
  for (int suffix = 1; std::filesystem::exists(candidate) && suffix < 1000;
       ++suffix) {
    char idx[16]{};
    std::snprintf(idx, sizeof(idx), "_%02d", suffix);
    candidate = dir / (std::string(ts) + "_" + slug + idx + ".png");
  }
  return candidate;
}

inline bool writeFramebufferPng(const std::filesystem::path &path, int w, int h,
                                std::string *error = nullptr) {
  if (w <= 0 || h <= 0) {
    if (error)
      *error = "Invalid framebuffer size";
    return false;
  }
  if (!path.parent_path().empty()) {
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) {
      if (error)
        *error = "Cannot create " + path.parent_path().string() + ": " +
                 ec.message();
      return false;
    }
  }
  std::vector<uint8_t> pixels(size_t(w) * size_t(h) * 3);
  glPixelStorei(GL_PACK_ALIGNMENT, 1);
  glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());
  png_image image{};
  image.version = PNG_IMAGE_VERSION;
  image.width = png_uint_32(w);
  image.height = png_uint_32(h);
  image.flags = PNG_IMAGE_FLAG_FAST;
  image.format = PNG_FORMAT_RGB;
  if (!png_image_write_to_file(&image, path.string().c_str(), 0, pixels.data(),
                               -w * 3, nullptr)) {
    if (error)
      *error = std::string("PNG write failed: ") + image.message;
    return false;
  }
  return true;
}

enum class PhotoParam : int {
  Focal = 0,
  ExposureEV = 1,
  Aperture = 2,
  FocusDist = 3,
  SunElev = 4,
  SunAzim = 5,
  Clouds = 6,
  Roll = 7,
  Count = 8
};

struct PhotoModeState {
  bool active = false;
  float focalLengthMm = 35.0f;
  float exposureBiasEV = 0.0f;
  bool dofEnabled = false;
  float focusDistanceM = 18.0f;
  float fStop = 5.6f;
  bool sunOverrideActive = false;
  float sunElevationDeg = 32.0f;
  float sunAzimuthDeg = 135.0f;
  bool cloudOverrideActive = false;
  float cloudiness = 0.5f;
  bool ruleOfThirds = false;
  bool hudHidden = false;
  float rollDeg = 0.0f;

  double frozenTime = 0.0;
  FlightFrame entryCamera{};
  FlightFrame camera{};
  float entryFocalMm = 35.0f;
  Axis orbitPivot{0., double(radius), 0.};
  double orbitRadiusM = 16.0;
  bool enteredUnderwater = false;

  int selectedParam = int(PhotoParam::Focal);
  std::string biomeSlug = "planet";
  std::string biomeLabel = "PLANET";
  std::string lastSavedName;
  double saveBannerRemainingSec = 0.0;
  bool pendingCapture = false;

  void enter(const FlightFrame &currentCam, float currentFovRad, double simTime,
             V3 currentSun, const std::string &slug, const std::string &label,
             bool preservePresetOverrides = false) {
    active = true;
    frozenTime = simTime;
    entryCamera = currentCam;
    camera = currentCam;
    enteredUnderwater = currentCam.altitude < -0.2;
    entryFocalMm = verticalFovRadToFocalLength(currentFovRad);
    biomeSlug = sanitizeSlug(slug);
    biomeLabel = label.empty() ? biomeSlug : label;

    Axis eye = currentCam.radial * (double(radius) + currentCam.altitude);
    orbitRadiusM = std::clamp(std::abs(currentCam.altitude) * 0.25 + 12.0, 6.0,
                              2500.0);
    orbitPivot = eye + axis(currentCam.forward()) * orbitRadiusM;

    if (!preservePresetOverrides) {
      focalLengthMm = entryFocalMm;
      exposureBiasEV = 0.0f;
      dofEnabled = false;
      focusDistanceM = std::clamp(float(orbitRadiusM), kMinFocusM, kMaxFocusM);
      fStop = 5.6f;
      sunOverrideActive = false;
      extractSunAnglesLocal(currentCam.radial, currentSun, sunElevationDeg,
                            sunAzimuthDeg);
      cloudOverrideActive = false;
      cloudiness = 0.5f;
      rollDeg = 0.0f;
      hudHidden = false;
    } else if (!sunOverrideActive) {
      extractSunAnglesLocal(currentCam.radial, currentSun, sunElevationDeg,
                            sunAzimuthDeg);
    }
  }

  void exit() noexcept {
    active = false;
    pendingCapture = false;
  }

  void resetFraming() noexcept {
    camera = entryCamera;
    focalLengthMm = entryFocalMm;
    rollDeg = 0.0f;
    Axis eye = entryCamera.radial * (double(radius) + entryCamera.altitude);
    orbitPivot = eye + axis(entryCamera.forward()) * orbitRadiusM;
  }

  void selectNext(int delta) noexcept {
    int count = int(PhotoParam::Count);
    selectedParam = ((selectedParam + delta) % count + count) % count;
  }

  void adjustSelected(float dir, bool fine = false) noexcept {
    float scale = fine ? 0.25f : 1.0f;
    switch (PhotoParam(selectedParam)) {
    case PhotoParam::Focal:
      focalLengthMm = clampFocalMm(focalLengthMm + dir * 4.0f * scale);
      break;
    case PhotoParam::ExposureEV:
      exposureBiasEV = clampEvBias(exposureBiasEV + dir * 0.15f * scale);
      break;
    case PhotoParam::Aperture:
      dofEnabled = true;
      fStop = clampFStop(fStop * std::pow(1.1892071f, dir * scale));
      break;
    case PhotoParam::FocusDist:
      dofEnabled = true;
      focusDistanceM = clampFocusM(
          focusDistanceM * std::pow(1.16f, dir * scale) +
          (focusDistanceM < 5.0f ? dir * 0.25f * scale : 0.0f));
      break;
    case PhotoParam::SunElev:
      sunOverrideActive = true;
      sunElevationDeg = std::clamp(sunElevationDeg + dir * 3.0f * scale,
                                   kMinSunElevDeg, kMaxSunElevDeg);
      break;
    case PhotoParam::SunAzim:
      sunOverrideActive = true;
      sunAzimuthDeg = std::fmod(sunAzimuthDeg + dir * 8.0f * scale + 360.0f,
                                360.0f);
      break;
    case PhotoParam::Clouds:
      cloudOverrideActive = true;
      cloudiness = clampCloudiness(cloudiness + dir * 0.08f * scale);
      break;
    case PhotoParam::Roll:
      rollDeg = clampRollDeg(rollDeg + dir * 2.0f * scale);
      break;
    case PhotoParam::Count:
      break;
    }
  }

  // Spherical orbit around orbitPivot (left-drag) or pure free look (right-drag).
  template <class FloorFn>
  void drag(double dxPx, double dyPx, bool freeLook, const FloorFn &floorAt) {
    const double sens = 0.0042;
    if (freeLook) {
      camera.look(dxPx * sens, -dyPx * sens);
      Axis eye = camera.radial * (double(radius) + camera.altitude);
      orbitPivot = eye + axis(camera.forward()) * orbitRadiusM;
      return;
    }
    // Orbit around orbitPivot in local tangent coordinates on the sphere.
    Axis eye = camera.radial * (double(radius) + camera.altitude);
    Axis offset = eye - orbitPivot;
    double dist = std::sqrt(std::max(1e-6, inner(offset, offset)));
    orbitRadiusM = std::clamp(dist, 2.0, 4000.0);

    Axis pivotUp = tour::safeNormalized(orbitPivot, camera.radial);
    Axis fromPivot = offset * (1.0 / dist);
    Axis horiz = fromPivot - pivotUp * inner(fromPivot, pivotUp);
    double hLen = std::sqrt(std::max(0.0, inner(horiz, horiz)));
    Axis horizDir = hLen > 1e-6 ? horiz * (1.0 / hLen) : camera.heading * -1.0;
    Axis sideDir = tour::safeNormalized(wedge(pivotUp, horizDir),
                                        camera.starboard());

    double yaw = -dxPx * sens;
    Axis rotHoriz =
        tour::safeNormalized(horizDir * std::cos(yaw) + sideDir * std::sin(yaw),
                             horizDir);
    double elev = std::asin(std::clamp(inner(fromPivot, pivotUp), -0.99, 0.99));
    elev = std::clamp(elev + dyPx * sens, -pi * 0.45, pi * 0.47);
    Axis newDir =
        tour::safeNormalized(rotHoriz * std::cos(elev) + pivotUp * std::sin(elev),
                             pivotUp);
    Axis newEye = orbitPivot + newDir * orbitRadiusM;
    Axis newRadial = tour::safeNormalized(newEye, camera.radial);
    double newAlt = std::sqrt(inner(newEye, newEye)) - double(radius);
    double ground = double(floorAt(newRadial.render()));
    double minAlt = enteredUnderwater ? (ground + 0.35)
                                      : (std::max(ground, 0.0) + 0.35);
    newAlt = std::clamp(newAlt, minAlt, maxAltitude);
    newEye = newRadial * (double(radius) + newAlt);
    Axis aim = tour::safeNormalized(orbitPivot - newEye, axis(camera.forward()));
    camera.radial = newRadial;
    camera.altitude = newAlt;
    camera.heading = tour::tangentProject(aim, newRadial);
    camera.pitch = std::clamp(std::asin(std::clamp(inner(aim, newRadial), -1.0, 1.0)),
                              -pi * 0.48, pi * 0.48);
  }

  template <class FloorFn>
  void dolly(double wheelDelta, bool zoomFocal, const FloorFn &floorAt) {
    if (zoomFocal) {
      focalLengthMm = clampFocalMm(focalLengthMm + float(wheelDelta) * 5.0f);
      return;
    }
    Axis eye = camera.radial * (double(radius) + camera.altitude);
    Axis toPivot = orbitPivot - eye;
    double dist = std::sqrt(std::max(1e-6, inner(toPivot, toPivot)));
    double nextDist = std::clamp(dist * std::exp(-wheelDelta * 0.14), 1.5, 4000.0);
    Axis dir = toPivot * (1.0 / dist);
    Axis newEye = orbitPivot - dir * nextDist;
    Axis newRadial = tour::safeNormalized(newEye, camera.radial);
    double newAlt = std::sqrt(inner(newEye, newEye)) - double(radius);
    double ground = double(floorAt(newRadial.render()));
    double minAlt = enteredUnderwater ? (ground + 0.35)
                                      : (std::max(ground, 0.0) + 0.35);
    newAlt = std::clamp(newAlt, minAlt, maxAltitude);
    camera.radial = newRadial;
    camera.altitude = newAlt;
    orbitRadiusM = nextDist;
  }

  template <class FloorFn>
  void pan(double forward, double right, double climb, double dt, bool fast,
           const FloorFn &floorAt) {
    if (forward == 0.0 && right == 0.0 && climb == 0.0)
      return;
    double ground = double(floorAt(camera.radial.render()));
    double clear = std::max(0.5, camera.altitude - ground);
    double speed = (4.5 + clear * 0.35) * (fast ? 3.5 : 1.0) * dt;
    FlightFrame trial = camera;
    double fwdHoriz = forward * std::cos(camera.pitch);
    double fwdVert = forward * std::sin(camera.pitch) + climb;
    trial.arc(fwdHoriz * speed, right * speed);
    double nextGround = double(floorAt(trial.radial.render()));
    double minAlt = enteredUnderwater ? (nextGround + 0.35)
                                      : (std::max(nextGround, 0.0) + 0.35);
    trial.altitude = std::clamp(trial.altitude + fwdVert * speed, minAlt,
                                maxAltitude);
    camera = trial;
    Axis eye = camera.radial * (double(radius) + camera.altitude);
    orbitPivot = eye + axis(camera.forward()) * orbitRadiusM;
  }

  V3 sunDirection() const noexcept {
    return computeSunDirectionLocal(camera.radial, sunElevationDeg,
                                    sunAzimuthDeg);
  }

  float cloudBias() const noexcept {
    return (active && cloudOverrideActive) ? cloudinessToBias(cloudiness) : 0.0f;
  }

  PhotoPostParams toPostParams() const noexcept {
    PhotoPostParams p;
    if (!active)
      return p;
    p.exposureBiasEV = clampEvBias(exposureBiasEV);
    p.dofEnabled = dofEnabled;
    p.focusDistanceM = clampFocusM(focusDistanceM);
    p.focalLengthMm = clampFocalMm(focalLengthMm);
    p.fStop = clampFStop(fStop);
    p.maxBokehPx = 18.0f;
    return p;
  }

  void applyToFrame(RenderFrame &frame) const noexcept {
    applyCameraBasis(camera, focalLengthMm, rollDeg, frame);
  }
};

} // namespace planet::photo

namespace planet::telemetry {

struct PassStat {
  std::string name;
  double ms = 0.0;
  double sharePct = 0.0;
};

struct TelemetrySnapshot {
  bool valid = false;
  double frameMs = 0.0;
  double fps = 0.0;
  double passSumMs = 0.0;
  uint64_t samples = 0;
  uint64_t ringStalls = 0;
  int width = 0;
  int height = 0;
  int totalPassCount = 0;
  int vramUsedMB = -1;
  int vramTotalMB = -1;
  std::string vmpBackend;
  std::array<PassStat, 5> topPasses{};
  int topPassCount = 0;
};

inline std::string formatShortPassName(const std::string &raw) {
  static const std::pair<const char *, const char *> kAliases[] = {
      {"clouds_atmosphere", "CLOUDS_ATMOS"},
      {"terrain_heightfield", "TERRAIN_HF"},
      {"foliage_ground_cover", "FOLIAGE_COV"},
      {"post_bloom_tonemap", "POST_TONEMAP"},
      {"screen_lighting", "SCREEN_LIGHT"},
      {"terrain_depth_prepass", "DEPTH_PRE"},
      {"pbrbin_specimens", "PBRBIN_PROPS"},
      {"cull_and_prepare", "CULL_PREP"},
      {"terrain_prepare", "TERRAIN_PREP"},
      {"canopy_prepare", "CANOPY_PREP"},
      {"weathering_sim", "WEATHER_SIM"},
      {"shadow_maps", "SHADOW_MAPS"},
      {"ocean_water", "OCEAN_WATER"},
      {"ocean_fft", "OCEAN_FFT"},
      {"water_sim", "WATER_SIM"},
      {"cliffs_rocks", "CLIFFS_ROCKS"},
      {"creatures_fur", "CREATURES"},
      {"visbuf_raster", "VISBUF_RAST"},
      {"visbuf_resolve", "VISBUF_RSLV"}};
  for (const auto &[k, v] : kAliases) {
    if (raw == k)
      return v;
  }
  std::string out;
  out.reserve(13);
  for (unsigned char ch : raw) {
    if (out.size() >= 13)
      break;
    out.push_back(char(std::toupper(ch)));
  }
  return out.empty() ? std::string("PASS") : out;
}

inline std::string formatHeader(const TelemetrySnapshot &s) {
  char buf[64]{};
  if (s.width > 0 && s.height > 0)
    std::snprintf(buf, sizeof(buf), "GPU TELEMETRY  %dX%d", s.width, s.height);
  else
    std::snprintf(buf, sizeof(buf), "GPU TELEMETRY");
  return buf;
}

inline std::string formatPrimaryMetrics(const TelemetrySnapshot &s) {
  char buf[64]{};
  if (!s.valid) {
    std::snprintf(buf, sizeof(buf), "FPS --.-   -.-- MS");
    return buf;
  }
  std::snprintf(buf, sizeof(buf), "FPS %5.1f   %5.2f MS", s.fps, s.frameMs);
  return buf;
}

inline std::string formatPassRow(const PassStat &p) {
  char buf[64]{};
  std::string label = formatShortPassName(p.name);
  std::snprintf(buf, sizeof(buf), "%-12s %5.2f MS %3.0f%%", label.c_str(), p.ms,
                std::clamp(p.sharePct, 0.0, 100.0));
  return buf;
}

inline std::string formatFooter(const TelemetrySnapshot &s) {
  char buf[96]{};
  if (s.vramUsedMB >= 0 && s.vramTotalMB > 0) {
    std::snprintf(buf, sizeof(buf), "VRAM %.1f/%.1fG  SUM %.2f MS  [F10]",
                  double(s.vramUsedMB) / 1024.0,
                  double(s.vramTotalMB) / 1024.0, s.passSumMs);
  } else {
    std::snprintf(buf, sizeof(buf), "PASS %2d  SUM %.2f MS  [F10]",
                  s.totalPassCount, s.passSumMs);
  }
  return buf;
}

class TelemetrySampler {
public:
  void reset() {
    snapshot_ = {};
    emaPasses_.clear();
    lastConsumedFrame_ = UINT64_MAX;
    emaAlpha_ = 0.20;
  }

  void pushSample(const gpu_prof::GpuProfiler::FrameSample &sample,
                  uint64_t ringStalls, int width, int height,
                  int vramUsedMB = -1, int vramTotalMB = -1) {
    const double alpha = snapshot_.valid ? emaAlpha_ : 1.0;
    const double frameMs = std::max(0.0, sample.frameMs);
    const double passSumMs = std::max(0.0, sample.passSumMs);

    snapshot_.frameMs =
        snapshot_.valid ? (snapshot_.frameMs * (1.0 - alpha) + frameMs * alpha)
                        : frameMs;
    snapshot_.passSumMs =
        snapshot_.valid
            ? (snapshot_.passSumMs * (1.0 - alpha) + passSumMs * alpha)
            : passSumMs;
    snapshot_.fps =
        snapshot_.frameMs > 1e-4 ? std::min(9999.9, 1000.0 / snapshot_.frameMs)
                                 : 0.0;
    snapshot_.samples += 1;
    snapshot_.ringStalls = ringStalls;
    snapshot_.width = width;
    snapshot_.height = height;
    snapshot_.vramUsedMB = vramUsedMB;
    snapshot_.vramTotalMB = vramTotalMB;
    snapshot_.valid = true;

    // Aggregate duplicate pass scopes within one frame (e.g. shadow_maps).
    std::unordered_map<std::string, double> frameAgg;
    frameAgg.reserve(sample.passes.size());
    for (const auto &kv : sample.passes)
      frameAgg[kv.first] += std::max(0.0, kv.second);

    for (auto &kv : emaPasses_) {
      auto it = frameAgg.find(kv.first);
      double v = (it != frameAgg.end()) ? it->second : 0.0;
      kv.second = kv.second * (1.0 - alpha) + v * alpha;
    }
    for (const auto &kv : frameAgg) {
      if (emaPasses_.find(kv.first) == emaPasses_.end())
        emaPasses_[kv.first] = kv.second;
    }

    std::vector<std::pair<std::string, double>> ranked;
    ranked.reserve(emaPasses_.size());
    for (const auto &kv : emaPasses_) {
      if (kv.second >= 0.001)
        ranked.push_back(kv);
    }
    std::sort(ranked.begin(), ranked.end(), [](const auto &a, const auto &b) {
      if (std::abs(a.second - b.second) > 1e-9)
        return a.second > b.second;
      return a.first < b.first;
    });

    snapshot_.totalPassCount = int(frameAgg.size());
    snapshot_.topPassCount = int(std::min<size_t>(5, ranked.size()));
    const double denom = std::max(snapshot_.frameMs, 1e-5);
    for (int i = 0; i < 5; ++i) {
      if (i < snapshot_.topPassCount) {
        snapshot_.topPasses[size_t(i)] = {
            ranked[size_t(i)].first, ranked[size_t(i)].second,
            std::clamp(100.0 * ranked[size_t(i)].second / denom, 0.0, 100.0)};
      } else {
        snapshot_.topPasses[size_t(i)] = {};
      }
    }
  }

  void syncFromProfiler(gpu_prof::GpuProfiler &profiler, int width,
                        int height) {
    if (!profiler.enabled())
      return;
    profiler.pollCompleted();
    const auto &samples = profiler.samples();
    if (samples.empty())
      return;

    int vramUsed = -1, vramTotal = -1;
    queryVramMB(vramUsed, vramTotal);

    snapshot_.vmpBackend = profiler.vmpBackend();
    // Consume all newly harvested frames in FIFO order (non-blocking).
    for (const auto &s : samples) {
      if (lastConsumedFrame_ != UINT64_MAX && s.frameIndex <= lastConsumedFrame_)
        continue;
      pushSample(s, profiler.invariants().ringStalls, width, height, vramUsed,
                 vramTotal);
      lastConsumedFrame_ = s.frameIndex;
    }
  }

  const TelemetrySnapshot &snapshot() const noexcept { return snapshot_; }

private:
  static void queryVramMB(int &usedMB, int &totalMB) {
    static int nvxSupported = -1;
    if (nvxSupported < 0)
      nvxSupported = glewIsSupported("GL_NVX_gpu_memory_info") ? 1 : 0;
    if (!nvxSupported)
      return;
    constexpr GLenum kTotalVidmemNvx = 0x9048;
    constexpr GLenum kCurrentAvailVidmemNvx = 0x9049;
    GLint totalKB = 0, availKB = 0;
    glGetIntegerv(kTotalVidmemNvx, &totalKB);
    glGetIntegerv(kCurrentAvailVidmemNvx, &availKB);
    if (glGetError() == GL_NO_ERROR && totalKB > 0 && availKB >= 0 &&
        availKB <= totalKB) {
      totalMB = totalKB / 1024;
      usedMB = (totalKB - availKB) / 1024;
    }
  }

  TelemetrySnapshot snapshot_{};
  std::unordered_map<std::string, double> emaPasses_;
  uint64_t lastConsumedFrame_ = UINT64_MAX;
  double emaAlpha_ = 0.20;
};

} // namespace planet::telemetry

namespace planet::photo {

// Single-draw batched 2D overlay renderer for Photo Mode viewfinder/controls,
// Tour vista badge, and Live GPU Telemetry card. Lazy-initialized on first
// draw so there is zero GPU allocation or shader work when overlays are hidden.
class Overlay2DRenderer {
  struct Point {
    float x, y;
  };
  struct Color {
    float r, g, b, a;
  };
  struct Ink {
    Point p;
    Color c;
    float edge;
  };

  static constexpr Color kGlass{0.035f, 0.048f, 0.062f, 0.80f};
  static constexpr Color kGlassDeep{0.020f, 0.028f, 0.038f, 0.86f};
  static constexpr Color kBorder{0.78f, 0.86f, 0.92f, 0.24f};
  static constexpr Color kAccent{0.34f, 0.92f, 0.82f, 0.98f};
  static constexpr Color kGold{0.96f, 0.78f, 0.36f, 0.96f};
  static constexpr Color kCoral{0.96f, 0.44f, 0.34f, 0.96f};
  static constexpr Color kBone{0.94f, 0.95f, 0.96f, 0.95f};
  static constexpr Color kMuted{0.64f, 0.72f, 0.78f, 0.85f};
  static constexpr Color kBarBg{0.72f, 0.82f, 0.90f, 0.14f};

  std::vector<Ink> ink_;
  GLuint program_ = 0, vao_ = 0, buffer_ = 0;
  float vw_ = 1920.f, vh_ = 1080.f, pixel_ = 1.f;

  static GLuint compileStage(GLenum type, const char *src) {
    GLuint id = glCreateShader(type);
    glShaderSource(id, 1, &src, nullptr);
    glCompileShader(id);
    GLint ok = 0, logLen = 0;
    glGetShaderiv(id, GL_COMPILE_STATUS, &ok);
    glGetShaderiv(id, GL_INFO_LOG_LENGTH, &logLen);
    if (!ok || (logLen > 1 && std::getenv("OUTCROP_STRICT_SHADER_LOG"))) {
      char log[2048]{};
      glGetShaderInfoLog(id, sizeof(log), nullptr, log);
      glDeleteShader(id);
      throw std::runtime_error(std::string("Overlay2D shader: ") + log);
    }
    return id;
  }

  void ensureInit() {
    if (program_)
      return;
    static constexpr char kVs[] = R"(#version 460 core
layout(location=0) in vec2 point;
layout(location=1) in vec4 color;
layout(location=2) in float edge;
layout(location=0) uniform vec2 size;
out vec4 tint;
noperspective out float distanceToEdge;
void main(){
  gl_Position=vec4(point/size*vec2(2.,-2.)+vec2(-1.,1.),0.,1.);
  tint=color;
  distanceToEdge=edge;
})";
    static constexpr char kFs[] = R"(#version 460 core
in vec4 tint;
noperspective in float distanceToEdge;
layout(location=0) out vec4 color;
void main(){
  color=vec4(tint.rgb,tint.a*clamp(1.5-abs(distanceToEdge),0.,1.));
})";
    GLuint vs = compileStage(GL_VERTEX_SHADER, kVs), fs = 0, prog = 0;
    try {
      fs = compileStage(GL_FRAGMENT_SHADER, kFs);
      prog = glCreateProgram();
      glAttachShader(prog, vs);
      glAttachShader(prog, fs);
      glLinkProgram(prog);
      GLint ok = 0, logLen = 0;
      glGetProgramiv(prog, GL_LINK_STATUS, &ok);
      glGetProgramiv(prog, GL_INFO_LOG_LENGTH, &logLen);
      if (!ok || (logLen > 1 && std::getenv("OUTCROP_STRICT_SHADER_LOG"))) {
        char log[2048]{};
        glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
        throw std::runtime_error(std::string("Overlay2D link: ") + log);
      }
    } catch (...) {
      glDeleteShader(vs);
      if (fs)
        glDeleteShader(fs);
      if (prog)
        glDeleteProgram(prog);
      throw;
    }
    glDeleteShader(vs);
    glDeleteShader(fs);
    program_ = prog;
    glCreateVertexArrays(1, &vao_);
    glCreateBuffers(1, &buffer_);
    glVertexArrayVertexBuffer(vao_, 0, buffer_, 0, sizeof(Ink));
    for (GLuint i = 0; i < 3; ++i) {
      glEnableVertexArrayAttrib(vao_, i);
      glVertexArrayAttribBinding(vao_, i, 0);
    }
    glVertexArrayAttribFormat(vao_, 0, 2, GL_FLOAT, GL_FALSE, offsetof(Ink, p));
    glVertexArrayAttribFormat(vao_, 1, 4, GL_FLOAT, GL_FALSE, offsetof(Ink, c));
    glVertexArrayAttribFormat(vao_, 2, 1, GL_FLOAT, GL_FALSE,
                              offsetof(Ink, edge));
  }

  void quad(Point a, Point b, Point c, Point d, Color col, float top = 0.f,
            float bottom = 0.f) {
    ink_.insert(ink_.end(), {{a, col, top},
                             {b, col, top},
                             {c, col, bottom},
                             {a, col, top},
                             {c, col, bottom},
                             {d, col, bottom}});
  }

  void rect(float x, float y, float w, float h, Color c) {
    quad({x, y}, {x + w, y}, {x + w, y + h}, {x, y + h}, c);
  }

  void frameRect(float x, float y, float w, float h, Color fill, Color border,
                 float bw = 1.0f) {
    rect(x, y, w, h, fill);
    rect(x, y, w, bw, border);
    rect(x, y + h - bw, w, bw, border);
    rect(x, y, bw, h, border);
    rect(x + w - bw, y, bw, h, border);
  }

  void line(float x, float y, float xx, float yy, Color c, float width = 1.2f) {
    float dx = xx - x, dy = yy - y, len = std::hypot(dx, dy);
    if (len < 0.001f)
      return;
    float nx = -dy / len, ny = dx / len;
    float half = width * 0.5f;
    float core = std::max(0.f, half - 0.5f * pixel_);
    float outer = half + 0.5f * pixel_;
    auto strip = [&](float a, float b, float ea, float eb) {
      quad({x + nx * a, y + ny * a}, {xx + nx * a, yy + ny * a},
           {xx + nx * b, yy + ny * b}, {x + nx * b, y + ny * b}, c, ea, eb);
    };
    strip(-outer, -core, 1.5f, 0.5f);
    if (core > 0.f)
      strip(-core, core, 0.f, 0.f);
    strip(core, outer, 0.5f, 1.5f);
  }

  void ring(float cx, float cy, float r, Color c, float width = 1.25f) {
    constexpr int kSegs = 36;
    float px = cx + r, py = cy;
    for (int i = 1; i <= kSegs; ++i) {
      float a = float(i) * float(2.0 * pi / kSegs);
      float nx = cx + r * std::cos(a), ny = cy + r * std::sin(a);
      line(px, py, nx, ny, c, width);
      px = nx;
      py = ny;
    }
  }

  void filledCircle(float cx, float cy, float r, Color c) {
    constexpr int kSegs = 24;
    Point center{cx, cy};
    for (int i = 0; i < kSegs; ++i) {
      float a0 = float(i) * float(2.0 * pi / kSegs);
      float a1 = float(i + 1) * float(2.0 * pi / kSegs);
      Point p0{cx + r * std::cos(a0), cy + r * std::sin(a0)};
      Point p1{cx + r * std::cos(a1), cy + r * std::sin(a1)};
      ink_.insert(ink_.end(), {{center, c, 0.f}, {p0, c, 0.f}, {p1, c, 0.f}});
    }
  }

  // 5x7 crisp bitmap glyphs (low bit at top).
  static const unsigned char *glyph(char ch) {
    static constexpr unsigned char alphabet[][5] = {
        {126, 9, 9, 9, 126},   {127, 73, 73, 73, 54},  {62, 65, 65, 65, 34},
        {127, 65, 65, 34, 28}, {127, 73, 73, 73, 65},  {127, 9, 9, 9, 1},
        {62, 65, 73, 73, 122}, {127, 8, 8, 8, 127},    {0, 65, 127, 65, 0},
        {32, 64, 65, 63, 1},   {127, 8, 20, 34, 65},   {127, 64, 64, 64, 64},
        {127, 2, 12, 2, 127},  {127, 4, 8, 16, 127},   {62, 65, 65, 65, 62},
        {127, 9, 9, 9, 6},     {62, 65, 81, 33, 94},   {127, 9, 25, 41, 70},
        {38, 73, 73, 73, 50},  {1, 1, 127, 1, 1},      {63, 64, 64, 64, 63},
        {31, 32, 64, 32, 31},  {127, 32, 24, 32, 127}, {99, 20, 8, 20, 99},
        {3, 4, 120, 4, 3},     {97, 81, 73, 69, 67}};
    static constexpr unsigned char digits[][5] = {
        {62, 81, 73, 69, 62}, {0, 66, 127, 64, 0},   {66, 97, 81, 73, 70},
        {33, 65, 69, 75, 49}, {24, 20, 18, 127, 16}, {39, 69, 69, 69, 57},
        {60, 74, 73, 73, 48}, {1, 113, 9, 5, 3},     {54, 73, 73, 73, 54},
        {6, 73, 73, 41, 30}};
    static constexpr unsigned char signs[][5] = {
        {8, 8, 62, 8, 8},     // +
        {8, 8, 8, 8, 8},      // -
        {0, 0, 96, 0, 0},     // .
        {32, 16, 8, 4, 2},    // /
        {0, 0, 54, 0, 0},     // :
        {99, 19, 8, 100, 99}, // %
        {0, 127, 65, 65, 0},  // [
        {0, 65, 65, 127, 0},  // ]
        {0, 0, 127, 0, 0},    // |
        {64, 64, 64, 64, 64}, // _
        {0, 28, 34, 65, 0},   // (
        {0, 65, 34, 28, 0},   // )
        {0, 6, 9, 6, 0},      // ^ (degree symbol)
        {8, 20, 34, 65, 0},   // <
        {0, 65, 34, 20, 8},   // >
        {54, 73, 85, 34, 80}, // &
        {20, 127, 20, 127, 20}, // #
        {0, 1, 2, 4, 0},        // `
        {0, 0, 0, 0, 0}};     // space / fallback
    if (ch >= 'a' && ch <= 'z')
      ch = char(ch - 'a' + 'A');
    if (ch >= 'A' && ch <= 'Z')
      return alphabet[ch - 'A'];
    if (ch >= '0' && ch <= '9')
      return digits[ch - '0'];
    auto i = std::string_view("+-./:%[]|_()^<>&#`").find(ch);
    return signs[i == std::string_view::npos ? 18 : i];
  }

  static float textWidth(std::string_view s, float cell) {
    return s.empty() ? 0.f : (6.f * float(s.size()) - 1.f) * cell;
  }

  void text(float x, float y, std::string_view s, float cell, Color col) {
    auto snap = [&](float v) { return std::round(v / pixel_) * pixel_; };
    for (char ch : s) {
      const auto *g = glyph(ch);
      for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 7;) {
          if (!(g[i] & (1 << j))) {
            ++j;
            continue;
          }
          int start = j;
          while (j < 7 && (g[i] & (1 << j)))
            ++j;
          float l = snap(x + float(i) * cell);
          float r = snap(x + float(i + 1) * cell);
          float t = snap(y + float(start) * cell);
          float b = snap(y + float(j) * cell);
          rect(l, t, r - l, b - t, col);
        }
      }
      x += 6.f * cell;
    }
  }

  void textRight(float rightX, float y, std::string_view s, float cell,
                 Color col) {
    text(rightX - textWidth(s, cell), y, s, cell, col);
  }

  void beginFrame(int w, int h) {
    vw_ = float(w);
    vh_ = float(h);
    pixel_ = 1.0f;
    ink_.clear();
  }

  void flush(int w, int h) {
    if (ink_.empty())
      return;
    ensureInit();
    GLboolean blendWas = glIsEnabled(GL_BLEND);
    GLboolean depthWas = glIsEnabled(GL_DEPTH_TEST);
    GLboolean cullWas = glIsEnabled(GL_CULL_FACE);
    GLboolean scissorWas = glIsEnabled(GL_SCISSOR_TEST);

    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    glDisable(GL_SCISSOR_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glViewport(0, 0, w, h);

    glNamedBufferData(buffer_, GLsizeiptr(ink_.size() * sizeof(Ink)),
                      ink_.data(), GL_STREAM_DRAW);
    glUseProgram(program_);
    glUniform2f(0, vw_, vh_);
    glBindVertexArray(vao_);
    glDrawArrays(GL_TRIANGLES, 0, GLsizei(ink_.size()));
    glBindVertexArray(0);
    glUseProgram(0);

    if (!blendWas)
      glDisable(GL_BLEND);
    if (depthWas)
      glEnable(GL_DEPTH_TEST);
    if (cullWas)
      glEnable(GL_CULL_FACE);
    if (scissorWas)
      glEnable(GL_SCISSOR_TEST);
  }

  void buildRuleOfThirds(const PhotoModeState &photo) {
    const float w = vw_, h = vh_;
    const Color shadow{0.f, 0.f, 0.f, 0.24f};
    const Color gridCol{1.f, 1.f, 1.f, 0.36f};
    const float x1 = w / 3.f, x2 = (2.f * w) / 3.f;
    const float y1 = h / 3.f, y2 = (2.f * h) / 3.f;
    line(x1 + 1.f, 0.f, x1 + 1.f, h, shadow, 1.0f);
    line(x2 + 1.f, 0.f, x2 + 1.f, h, shadow, 1.0f);
    line(0.f, y1 + 1.f, w, y1 + 1.f, shadow, 1.0f);
    line(0.f, y2 + 1.f, w, y2 + 1.f, shadow, 1.0f);
    line(x1, 0.f, x1, h, gridCol, 1.0f);
    line(x2, 0.f, x2, h, gridCol, 1.0f);
    line(0.f, y1, w, y1, gridCol, 1.0f);
    line(0.f, y2, w, y2, gridCol, 1.0f);

    // Subtle viewfinder corner L-brackets.
    const float pad = std::round(std::min(w, h) * 0.028f);
    const float arm = std::round(std::min(w, h) * 0.024f);
    const Color brk{1.f, 1.f, 1.f, 0.62f};
    line(pad, pad, pad + arm, pad, brk, 1.5f);
    line(pad, pad, pad, pad + arm, brk, 1.5f);
    line(w - pad, pad, w - pad - arm, pad, brk, 1.5f);
    line(w - pad, pad, w - pad, pad + arm, brk, 1.5f);
    line(pad, h - pad, pad + arm, h - pad, brk, 1.5f);
    line(pad, h - pad, pad, h - pad - arm, brk, 1.5f);
    line(w - pad, h - pad, w - pad - arm, h - pad, brk, 1.5f);
    line(w - pad, h - pad, w - pad, h - pad - arm, brk, 1.5f);

    // Subtle center focus cross / DoF ring.
    const float cx = w * 0.5f, cy = h * 0.5f;
    const float tick = 7.f;
    line(cx - tick, cy, cx - 2.f, cy, brk, 1.1f);
    line(cx + 2.f, cy, cx + tick, cy, brk, 1.1f);
    line(cx, cy - tick, cx, cy - 2.f, brk, 1.1f);
    line(cx, cy + 2.f, cx, cy + tick, brk, 1.1f);
    if (photo.dofEnabled)
      ring(cx, cy, 18.f, Color{kAccent.r, kAccent.g, kAccent.b, 0.55f}, 1.2f);
  }

  void buildPhotoBar(const PhotoModeState &photo) {
    const float scale = std::clamp(vh_ / 1080.f, 0.72f, 2.0f);
    const float cell = std::max(1.5f, std::round(2.0f * scale));
    const float smallCell = std::max(1.25f, std::round(1.5f * scale));
    const float margin = std::round(24.f * scale);

    // Compact top-left mode badge.
    {
      std::string tag = "PHOTO  |  " + photo.biomeLabel + "  |  PAUSED";
      float tw = textWidth(tag, cell);
      float bw = tw + 24.f * scale;
      float bh = 7.f * cell + 14.f * scale;
      frameRect(margin, margin, bw, bh, kGlass, kBorder, 1.f);
      rect(margin, margin, 3.f * scale, bh, kAccent);
      text(margin + 12.f * scale, margin + 7.f * scale, tag, cell, kBone);

      if (photo.saveBannerRemainingSec > 0.0 && !photo.lastSavedName.empty()) {
        std::string saved = "SAVED  " + photo.lastSavedName;
        float sw = textWidth(saved, smallCell) + 20.f * scale;
        float sh = 7.f * smallCell + 10.f * scale;
        frameRect(margin, margin + bh + 8.f * scale, sw, sh, kGlassDeep,
                  kAccent, 1.f);
        text(margin + 10.f * scale, margin + bh + 13.f * scale, saved,
             smallCell, kAccent);
      }
    }

    // Sleek camera readout strip along the bottom edge (8 live optical slots).
    struct ReadoutCell {
      const char *label;
      std::string value;
      bool highlight;
    };
    auto fmt = [](const char *pattern, auto... args) {
      char buf[64]{};
      std::snprintf(buf, sizeof(buf), pattern, args...);
      return std::string(buf);
    };
    const std::array<ReadoutCell, 8> cells{{
        {"FOCAL", fmt("%.0f MM", photo.focalLengthMm),
         photo.selectedParam == int(PhotoParam::Focal)},
        {"EXPOSURE", fmt("%+.1f EV", photo.exposureBiasEV),
         photo.selectedParam == int(PhotoParam::ExposureEV)},
        {"APERTURE",
         photo.dofEnabled ? fmt("F/%.1f", photo.fStop) : std::string("DOF OFF"),
         photo.selectedParam == int(PhotoParam::Aperture)},
        {"FOCUS",
         photo.dofEnabled ? fmt("%.1f M", photo.focusDistanceM)
                          : std::string("--"),
         photo.selectedParam == int(PhotoParam::FocusDist)},
        {"SUN ELEV", fmt("%.0f^", photo.sunElevationDeg),
         photo.selectedParam == int(PhotoParam::SunElev)},
        {"SUN AZIM", fmt("%.0f^", photo.sunAzimuthDeg),
         photo.selectedParam == int(PhotoParam::SunAzim)},
        {"CLOUDS", fmt("%.0f%%", photo.cloudiness * 100.f),
         photo.selectedParam == int(PhotoParam::Clouds)},
        {"ROLL", fmt("%+.0f^", photo.rollDeg),
         photo.selectedParam == int(PhotoParam::Roll)},
    }};

    const float barW = std::min(vw_ - 2.f * margin, 1180.f * scale);
    const float barX = std::round((vw_ - barW) * 0.5f);
    const float topRowH = 7.f * smallCell + 7.f * cell + 22.f * scale;
    const float hintRowH = 7.f * smallCell + 14.f * scale;
    const float barH = topRowH + hintRowH;
    const float barY = vh_ - margin - barH;

    frameRect(barX, barY, barW, barH, kGlassDeep, kBorder, 1.f);
    const float slotW = barW / float(cells.size());
    for (size_t i = 0; i < cells.size(); ++i) {
      float sx = barX + float(i) * slotW;
      if (cells[i].highlight) {
        rect(sx + 2.f, barY + 2.f, slotW - 4.f, topRowH - 4.f,
             Color{kAccent.r, kAccent.g, kAccent.b, 0.14f});
        rect(sx + 2.f, barY + 2.f, slotW - 4.f, 2.f * scale, kAccent);
      }
      if (i > 0)
        rect(sx, barY + 8.f * scale, 1.f, topRowH - 16.f * scale, kBorder);
      float lx = sx + 12.f * scale;
      text(lx, barY + 8.f * scale, cells[i].label, smallCell,
           cells[i].highlight ? kAccent : kMuted);
      text(lx, barY + 13.f * scale + 7.f * smallCell, cells[i].value, cell,
           cells[i].highlight ? kBone : Color{0.90f, 0.92f, 0.94f, 0.90f});
    }

    // Divider + compact single-line key hints (zero narrator text).
    rect(barX + 1.f, barY + topRowH, barW - 2.f, 1.f, kBorder);
    std::string hints =
        std::string("[UP/DN] SEL  [LT/RT] ADJ  [DRAG] ORBIT  [D] DOF  [G] GRID ") +
        (photo.ruleOfThirds ? "ON" : "OFF") +
        "  [H] HUD  [SPACE] SNAP  [F9] EXIT";
    float hw = textWidth(hints, smallCell);
    text(barX + std::max(12.f * scale, (barW - hw) * 0.5f),
         barY + topRowH + 7.f * scale, hints, smallCell, kMuted);
  }

  void buildTourPill(const tour::TourSample &sample) {
    const float scale = std::clamp(vh_ / 1080.f, 0.72f, 2.0f);
    const float cell = std::max(1.5f, std::round(2.0f * scale));
    const float smallCell = std::max(1.25f, std::round(1.5f * scale));
    const float margin = std::round(24.f * scale);

    char header[96]{};
    std::snprintf(header, sizeof(header), "TOUR  %02d/%02d  %s",
                  sample.vistaIndex, sample.vistaCount, sample.vistaName);
    const char *hint = "[ESC] EXIT";
    float hw = textWidth(header, cell);
    float kw = textWidth(hint, smallCell);
    float pw = std::max(270.f * scale, hw + kw + 40.f * scale);
    float ph = 7.f * cell + 26.f * scale;
    float px = margin;
    float py = vh_ - margin - ph;

    frameRect(px, py, pw, ph, kGlass, kBorder, 1.f);
    rect(px, py, 3.f * scale, ph, kGold);
    text(px + 12.f * scale, py + 8.f * scale, header, cell, kBone);
    textRight(px + pw - 10.f * scale, py + 10.f * scale, hint, smallCell,
              kMuted);

    // Sleek progress bar.
    float barX = px + 12.f * scale;
    float barY = py + ph - 9.f * scale;
    float barW = pw - 24.f * scale;
    rect(barX, barY, barW, 3.f * scale, kBarBg);
    rect(barX, barY, barW * float(std::clamp(sample.progress, 0.0, 1.0)),
         3.f * scale, kGold);
  }

  void buildTelemetryCard(const telemetry::TelemetrySnapshot &snap) {
    const float scale = std::clamp(vh_ / 1080.f, 0.72f, 2.0f);
    const float cell = std::max(1.5f, std::round(2.0f * scale));
    const float smallCell = std::max(1.25f, std::round(1.5f * scale));
    const float margin = std::round(22.f * scale);
    const float pad = std::round(14.f * scale);

    std::string footer = telemetry::formatFooter(snap);
    const float footerNeed = textWidth(footer, smallCell) + 2.f * pad + 6.f * scale;
    const float cardW = std::round(std::max(380.f * scale, footerNeed));
    const int rows = std::max(1, snap.topPassCount);
    const bool showVmp = !snap.vmpBackend.empty() && snap.vmpBackend != "Off";
    const float rowH = 7.f * smallCell + 15.f * scale;
    const float headerH = 7.f * smallCell + 10.f * scale;
    const float vmpH = showVmp ? (7.f * smallCell + 10.f * scale) : 0.f;
    const float heroH = 7.f * cell + 14.f * scale;
    const float footerH = 7.f * smallCell + 12.f * scale;
    const float cardH = pad + headerH + vmpH + heroH + 8.f * scale +
                        float(rows) * rowH + 8.f * scale + footerH + pad * 0.5f;
    const float x = vw_ - margin - cardW;
    const float y = margin;

    frameRect(x, y, cardW, cardH, kGlassDeep, kBorder, 1.f);
    rect(x, y, cardW, 2.f * scale, kAccent);

    float cy = y + pad;
    // Header
    text(x + pad, cy, "GPU TELEMETRY", smallCell, kAccent);
    if (snap.width > 0 && snap.height > 0) {
      char res[32]{};
      std::snprintf(res, sizeof(res), "%dX%d", snap.width, snap.height);
      textRight(x + cardW - pad, cy, res, smallCell, kMuted);
    }
    cy += headerH;

    if (showVmp) {
      std::string upper;
      upper.reserve(snap.vmpBackend.size());
      for (unsigned char ch : snap.vmpBackend)
        upper.push_back(char(std::toupper(ch)));
      const bool isMesh = (snap.vmpBackend == "MeshShader");
      text(x + pad, cy, "VMP BACKEND", smallCell, kMuted);
      textRight(x + cardW - pad, cy, upper, smallCell, isMesh ? kAccent : kGold);
      cy += vmpH;
    }

    // Primary FPS + Frame ms readout
    if (snap.valid) {
      char fpsBuf[32]{}, msBuf[32]{};
      std::snprintf(fpsBuf, sizeof(fpsBuf), "FPS %.1f", snap.fps);
      std::snprintf(msBuf, sizeof(msBuf), "%.2f MS", snap.frameMs);
      Color msColor = snap.frameMs <= 8.33
                          ? kAccent
                          : (snap.frameMs <= 16.67 ? kGold : kCoral);
      text(x + pad, cy, fpsBuf, cell, kBone);
      textRight(x + cardW - pad, cy, msBuf, cell, msColor);
    } else {
      text(x + pad, cy, "FPS --.-", cell, kMuted);
      textRight(x + cardW - pad, cy, "-.-- MS", cell, kMuted);
    }
    cy += heroH;

    rect(x + pad, cy, cardW - 2.f * pad, 1.f, kBorder);
    cy += 8.f * scale;

    // Top-5 GPU passes with proportional color-coded horizontal bars
    static constexpr std::array<Color, 5> kPassColors{{
        {0.34f, 0.92f, 0.82f, 0.95f},
        {0.46f, 0.78f, 0.98f, 0.92f},
        {0.96f, 0.78f, 0.36f, 0.92f},
        {0.82f, 0.62f, 0.98f, 0.90f},
        {0.96f, 0.54f, 0.40f, 0.90f},
    }};
    const float barW = cardW - 2.f * pad;
    if (snap.topPassCount > 0) {
      const double maxBarMs =
          std::max({snap.frameMs, snap.topPasses[0].ms, 0.1});
      for (int i = 0; i < snap.topPassCount; ++i) {
        const auto &p = snap.topPasses[size_t(i)];
        std::string pname = telemetry::formatShortPassName(p.name);
        char valBuf[32]{};
        std::snprintf(valBuf, sizeof(valBuf), "%.2f MS  %2.0f%%", p.ms,
                      std::clamp(p.sharePct, 0.0, 100.0));
        text(x + pad, cy, pname, smallCell, kBone);
        textRight(x + cardW - pad, cy, valBuf, smallCell, kMuted);
        float by = cy + 7.f * smallCell + 5.f * scale;
        float fillFrac = float(std::clamp(p.ms / maxBarMs, 0.0, 1.0));
        rect(x + pad, by, barW, 4.f * scale, kBarBg);
        rect(x + pad, by, std::max(2.f, barW * fillFrac), 4.f * scale,
             kPassColors[size_t(i)]);
        cy += rowH;
      }
    } else {
      text(x + pad, cy, "SAMPLING...", smallCell, kMuted);
      cy += rowH;
    }

    cy += 2.f * scale;
    rect(x + pad, cy, cardW - 2.f * pad, 1.f, kBorder);
    cy += 7.f * scale;

    // Compact VRAM / pass-sum / toggle hint footer
    text(x + pad, cy, footer, smallCell, kMuted);
  }

  void buildGraphicsMenu(const graphics::GraphicsSettings &s,
                         const graphics::GraphicsMenuState &menu,
                         const telemetry::TelemetrySnapshot *gpuSnap,
                         int renderW, int renderH) {
    const float scale = std::clamp(vh_ / 1080.f, 0.72f, 2.0f);
    const float titleCell = std::max(1.75f, std::round(2.4f * scale));
    const float cell = std::max(1.5f, std::round(2.0f * scale));
    const float smallCell = std::max(1.25f, std::round(1.5f * scale));
    const float pad = std::round(20.f * scale);
    const float rowH = std::round(7.f * cell + 18.f * scale);
    const float headerH = std::round(7.f * titleCell + 28.f * scale);
    const float footerH = std::round(7.f * smallCell + 16.f * scale);
    const float dividerGap = std::round(10.f * scale);

    const float panelW = std::round(std::min(vw_ - 48.f * scale, 700.f * scale));
    const float panelH =
        pad + headerH + dividerGap +
        float(graphics::GraphicsMenuState::kRowCount) * rowH + dividerGap +
        footerH + pad * 0.5f;
    const float x = std::round((vw_ - panelW) * 0.5f);
    const float y = std::round((vh_ - panelH) * 0.5f);

    // Subtle full-screen scrim so dark panel & crisp typography stay legible.
    rect(0.f, 0.f, vw_, vh_, Color{0.008f, 0.012f, 0.018f, 0.36f});
    frameRect(x, y, panelW, panelH, kGlassDeep, kBorder, 1.f);
    rect(x, y, panelW, 2.5f * scale, kAccent);

    // Top bar: GRAPHICS SETTINGS on left, live FPS / ms readout on right.
    float cy = y + pad;
    text(x + pad, cy, "GRAPHICS SETTINGS", titleCell, kBone);

    double liveMs = 0.0, liveFps = 0.0;
    bool haveTiming = false;
    if (gpuSnap && gpuSnap->valid && gpuSnap->frameMs > 0.0) {
      liveMs = gpuSnap->frameMs;
      liveFps = gpuSnap->fps;
      haveTiming = true;
    } else if (menu.hasTiming && menu.frameMsEma > 0.0) {
      liveMs = menu.frameMsEma;
      liveFps = menu.fpsEma;
      haveTiming = true;
    }

    char perfBuf[64]{};
    Color perfCol = kMuted;
    if (haveTiming) {
      std::snprintf(perfBuf, sizeof(perfBuf), "%.1f FPS  |  %.2f MS", liveFps,
                    liveMs);
      perfCol = liveMs <= 8.33 ? kAccent : (liveMs <= 16.67 ? kGold : kCoral);
    } else {
      std::snprintf(perfBuf, sizeof(perfBuf), "--.- FPS  |  -.-- MS");
    }
    textRight(x + panelW - pad, cy + (7.f * (titleCell - cell)) * 0.5f, perfBuf,
              cell, perfCol);

    // Compact live internal render resolution badge under the FPS readout.
    if (renderW > 0 && renderH > 0) {
      char resBuf[48]{};
      std::snprintf(resBuf, sizeof(resBuf), "%dX%d", renderW, renderH);
      textRight(x + panelW - pad, cy + 7.f * titleCell + 4.f * scale, resBuf,
                smallCell, kMuted);
    }

    cy += headerH;
    rect(x + pad, cy, panelW - 2.f * pad, 1.f, kBorder);
    cy += dividerGap;

    const float rowW = panelW - 2.f * pad;
    const float textOffY = std::round((rowH - 7.f * cell) * 0.5f);

    for (int i = 0; i < graphics::GraphicsMenuState::kRowCount; ++i) {
      const bool selected = (i == menu.selectedRow);
      const bool isClose = (i == int(graphics::MenuRow::Close));
      if (isClose) {
        rect(x + pad, cy + 2.f * scale, rowW, 1.f, kBorder);
        cy += dividerGap;
      }

      if (selected) {
        rect(x + pad, cy, rowW, rowH - 2.f * scale,
             Color{kAccent.r, kAccent.g, kAccent.b, 0.16f});
        rect(x + pad, cy, 3.f * scale, rowH - 2.f * scale, kAccent);
      } else if ((i & 1) == 1 && !isClose) {
        rect(x + pad, cy, rowW, rowH - 2.f * scale,
             Color{0.72f, 0.82f, 0.90f, 0.035f});
      }

      const char *label = graphics::GraphicsMenuState::rowLabel(i);
      std::string rawVal = graphics::GraphicsMenuState::rowValue(i, s);
      std::string displayVal = isClose ? rawVal
                                       : (selected ? ("< " + rawVal + " >")
                                                   : rawVal);

      Color labelCol = selected ? kBone : Color{0.84f, 0.88f, 0.92f, 0.90f};
      Color valCol = selected
                         ? kAccent
                         : (i == int(graphics::MenuRow::Preset) ? kGold
                                                                : kBone);
      if (isClose) {
        labelCol = selected ? kAccent : kBone;
        valCol = selected ? kBone : kMuted;
      }

      text(x + pad + 12.f * scale, cy + textOffY, label, cell, labelCol);
      textRight(x + panelW - pad - 12.f * scale, cy + textOffY, displayVal,
                cell, valCol);
      cy += rowH;
    }

    rect(x + pad, cy, rowW, 1.f, kBorder);
    cy += std::round(8.f * scale);

    const std::string hints =
        "[UP/DN W/S] SELECT  [LT/RT A/D] CHANGE  [ESC] CLOSE";
    float hw = textWidth(hints, smallCell);
    text(x + std::max(pad, (panelW - hw) * 0.5f), cy, hints, smallCell, kMuted);
  }

public:
  struct VoiceOverlayState {
    bool recording = false;
    double elapsedSec = 0.0;
    std::string toastText;
    bool toastIsWarning = false;
    double toastRemainingSec = 0.0;

    bool visible() const noexcept {
      return recording || (toastRemainingSec > 0.0 && !toastText.empty());
    }
  };

private:
  void buildVoicePill(const VoiceOverlayState &voice, bool offsetBelowPhoto) {
    const float scale = std::clamp(vh_ / 1080.f, 0.72f, 2.0f);
    const float cell = std::max(1.5f, std::round(2.0f * scale));
    const float smallCell = std::max(1.25f, std::round(1.5f * scale));
    const float margin = std::round(24.f * scale);
    const float topY = offsetBelowPhoto ? (margin + 56.f * scale) : margin;

    if (voice.recording) {
      const int totalSec = std::max(0, int(std::floor(voice.elapsedSec)));
      const int mins = totalSec / 60;
      const int secs = totalSec % 60;
      char recLabel[32]{};
      std::snprintf(recLabel, sizeof(recLabel), "REC %02d:%02d", mins, secs);
      const char *hint = "[` TO STOP]";

      const float dotR = 5.5f * scale;
      const float recW = textWidth(recLabel, cell);
      const float hintW = textWidth(hint, smallCell);
      const float padX = 14.f * scale;
      const float gap = 14.f * scale;
      const float bw = padX + dotR * 2.f + 10.f * scale + recW + gap + hintW + padX;
      const float bh = 7.f * cell + 16.f * scale;

      const Color kRecRed{0.96f, 0.22f, 0.22f, 0.98f};
      const Color kRecBorder{0.96f, 0.26f, 0.26f, 0.65f};
      frameRect(margin, topY, bw, bh, kGlassDeep, kRecBorder, 1.5f);
      rect(margin, topY, 3.5f * scale, bh, kRecRed);

      const float pulse =
          0.62f + 0.38f * float(0.5 + 0.5 * std::cos(voice.elapsedSec * 2.0 * pi * 1.25));
      const float cx = margin + padX + dotR;
      const float cy = topY + bh * 0.5f;
      filledCircle(cx, cy, dotR * 1.45f, Color{0.96f, 0.18f, 0.18f, 0.22f * pulse});
      filledCircle(cx, cy, dotR, Color{0.98f, 0.24f, 0.24f, pulse});

      const float recX = cx + dotR + 10.f * scale;
      const float recY = topY + (bh - 7.f * cell) * 0.5f;
      text(recX, recY, recLabel, cell, kBone);
      const float hintY = topY + (bh - 7.f * smallCell) * 0.5f;
      text(recX + recW + gap, hintY, hint, smallCell, kMuted);
    } else if (voice.toastRemainingSec > 0.0 && !voice.toastText.empty()) {
      const Color accent = voice.toastIsWarning ? kCoral : kAccent;
      const float tw = textWidth(voice.toastText, cell);
      const float bw = tw + 28.f * scale;
      const float bh = 7.f * cell + 16.f * scale;
      frameRect(margin, topY, bw, bh, kGlassDeep, accent, 1.2f);
      rect(margin, topY, 3.5f * scale, bh, accent);
      text(margin + 14.f * scale, topY + (bh - 7.f * cell) * 0.5f,
           voice.toastText, cell, voice.toastIsWarning ? kBone : accent);
    }
  }

public:
  Overlay2DRenderer() = default;
  Overlay2DRenderer(const Overlay2DRenderer &) = delete;
  Overlay2DRenderer &operator=(const Overlay2DRenderer &) = delete;
  ~Overlay2DRenderer() {
    if (program_)
      glDeleteProgram(program_);
    if (vao_)
      glDeleteVertexArrays(1, &vao_);
    if (buffer_)
      glDeleteBuffers(1, &buffer_);
  }

  void draw(int w, int h, const PhotoModeState *photo,
            const tour::TourSample *tourSample,
            const telemetry::TelemetrySnapshot *telemetry,
            const graphics::GraphicsSettings *gfxSettings = nullptr,
            const graphics::GraphicsMenuState *gfxMenu = nullptr,
            int renderW = 0, int renderH = 0,
            const VoiceOverlayState *voice = nullptr) {
    bool wantMenu = gfxSettings && gfxMenu && gfxMenu->open;
    bool wantPhoto = photo && photo->active && !photo->hudHidden && !wantMenu;
    bool wantTour = tourSample != nullptr && (!photo || !photo->active) && !wantMenu;
    bool wantTelemetry = telemetry != nullptr;
    bool wantVoice = voice && voice->visible();
    if (!wantPhoto && !wantTour && !wantTelemetry && !wantMenu && !wantVoice)
      return;
    beginFrame(w, h);
    if (wantPhoto && photo->ruleOfThirds)
      buildRuleOfThirds(*photo);
    if (wantPhoto)
      buildPhotoBar(*photo);
    if (wantTour)
      buildTourPill(*tourSample);
    if (wantTelemetry)
      buildTelemetryCard(*telemetry);
    if (wantMenu)
      buildGraphicsMenu(*gfxSettings, *gfxMenu, telemetry,
                        renderW > 0 ? renderW : w, renderH > 0 ? renderH : h);
    if (wantVoice)
      buildVoicePill(*voice, wantPhoto);
    flush(w, h);
  }
};

} // namespace planet::photo
