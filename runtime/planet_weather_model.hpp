#pragma once
#include "planet_frame.hpp"
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string_view>

namespace planet {
// Optical coefficients are per kilometre at the reference pressure. A fictional
// nitrogen / argon / CO2 mixture carries a suspended, shortwave-absorbing haze.
// Three visible bands approximate scattering and absorption in linear RGB.
struct AirColumn {
  inline static const float &seaRadius = world.radiusKm, &top = world.airTopKm;
  static constexpr V3 rayleigh{.0042f, .0102f, .0204f};
  static constexpr V3 aerosol{.0052f, .0054f, .0057f};
  static constexpr V3 ozone{.0024f, .0040f, .00028f};
  static constexpr V3 trace{.00030f, .00085f, .00135f};
  static V3 extinction(float altitude) {
    float h = std::max(0.f, altitude) / world.heightRatio;
    V3 tint = world.seed.rayleighTint;
    V3 gas{rayleigh.x * tint.x, rayleigh.y * tint.y, rayleigh.z * tint.z};
    return (gas * std::exp(-h / 6.8f) +
            aerosol * (1.12f * world.seed.mieHaze * std::exp(-h / 1.85f)) +
            ozone * std::exp(-std::pow((h - 20.0f) / 6.2f, 2.f)) +
            trace * std::exp(-std::pow((h - 9.5f) / 4.8f, 2.f))) *
           world.seed.atmosphereDensity;
  }
  // Sunlight optical depth toward space, including occultation by the globe.
  static V3 sunlightDepth(float altitude, float cosine) {
    float r = seaRadius + std::max(.005f, altitude);
    float b = r * cosine;
    float tangent = r * r - b * b;
    if (b < 0 && tangent < seaRadius * seaRadius)
      return {32, 32, 32};
    float discriminant = (seaRadius + top) * (seaRadius + top) - tangent;
    if (discriminant <= 0.f)
      return {};
    float root = std::sqrt(discriminant);
    float start = std::max(0.f, -b - root), end = -b + root;
    if (end <= start)
      return {};
    V3 optical{};
    constexpr int samples = 96;
    for (int i = 0; i < samples; ++i) {
      float t = start + (end - start) * (i + .5f) / samples;
      float h = std::sqrt(t * t + 2 * b * t + r * r) - seaRadius;
      optical = optical + extinction(h) * ((end - start) / samples);
    }
    return optical;
  }
};

inline constexpr double weatherTau = 6.283185307179586;
inline const double &dayLength = world.seed.rotationPeriodSec;
inline const double &daySeconds = dayLength, &yearSeconds = world.year;
inline const float &obliquity = world.tilt;
inline const double lambda0 = std::asin(-.225 / std::sin(double(.410152f))); // Hero epoch shared across worlds.
inline double seasonPhase(double seconds) {
  double turns =
      lambda0 / weatherTau + std::remainder(seconds, yearSeconds) / yearSeconds;
  // Adding one to a tiny negative phase can round up at the equinox.
  return std::min(turns - std::floor(turns), std::nextafter(1., 0.));
}
inline double dayOfYear(double seconds) { return 120. * seasonPhase(seconds); }
inline float solarDeclination(double seconds) {
  return float(std::asin(std::sin(double(obliquity)) *
                         std::sin(weatherTau * seasonPhase(seconds))));
}
inline float itczLatitude(double seconds) {
  return .45f * solarDeclination(seconds);
}
inline constexpr std::array<std::string_view, 4> seasons{"spring", "summer",
                                                         "autumn", "winter"};
inline std::string_view seasonName(double seconds) {
  return seasons[int(4 * seasonPhase(seconds))];
}
inline double seasonTimestamp(std::string_view name) {
  auto i = std::find(seasons.begin(), seasons.end(), name);
  if (i == seasons.end())
    throw std::invalid_argument("Unknown season: " + std::string(name));
  // Observe seven days into the season, allowing soil and foliage to respond.
  // An integer solar day repeats the established daytime camera longitude.
  return daySeconds * std::round(7. + 30. * (i - seasons.begin()) -
                                 120. * lambda0 / weatherTau);
}
inline V3 sunDirection(double seconds) {
  double a =
      1.991 + std::remainder(seconds, dayLength) * weatherTau / dayLength;
  double decl = solarDeclination(seconds);
  return {float(std::cos(a) * std::cos(decl)),
          float(std::sin(a) * std::cos(decl)), float(std::sin(decl))};
}

struct Vortex {
  float longitude, latitude, radiusKm, drift, phase;
};
// Seeded worlds keep the hero storm count, sizes and drift rates within a
// band of the authored tracks, but place each storm on its own longitude,
// hemisphere and latitude. Built on first use, after the world is locked.
inline const std::array<Vortex, 4> &worldVortices() {
  static constexpr std::array<Vortex, 4> hero{
      {{1.23f, -.20f, 111.f, .000027f, .3f},
       {2.91f, .67f, 109.f, -.000018f, 2.1f},
       {-1.13f, -.51f, 120.f, .000021f, 3.8f},
       {-2.33f, .20f, 64.f, .000034f, 1.9f}}};
  if (!world.weatherSeed)
    return hero;
  static const auto seeded = [] {
    auto result = hero;
    double spin = weatherTau * world.weatherUnit(0);
    for (unsigned i = 0; i < result.size(); ++i) {
      auto u = [&](unsigned channel) { return world.weatherUnit(8 * i + channel + 1); };
      Vortex &v = result[i];
      double lng = v.longitude + spin + 1.1 * (u(0) - .5);
      v.latitude = float((u(1) < .5 ? -1. : 1.) * (.16 + .46 * u(2)));
      // Start every seeded storm away from the hero's signature cyclone.
      auto offHero = [&] {
        double c = std::sin(v.latitude) * std::sin(hero[0].latitude) +
                   std::cos(v.latitude) * std::cos(hero[0].latitude) *
                       std::cos(lng - hero[0].longitude);
        return c < std::cos(.55);
      };
      for (int tries = 0; tries < 4 && !offHero(); ++tries)
        lng += 2.399963229728653;
      v.longitude = float(std::remainder(lng, weatherTau));
      v.radiusKm *= float(.8 + .45 * u(3));
      v.drift *= float(.7 + .6 * u(4));
      v.phase = float(weatherTau * u(5));
    }
    return result;
  }();
  return seeded;
}
struct VortexTable {
  const Vortex &operator[](int i) const { return worldVortices()[i]; }
};
inline constexpr VortexTable vortices{};
// Rotation of the global cloud field about the spin axis.
inline double cloudFlowAngle(double seconds) {
  double angle = -.000026 * seconds;
  return world.weatherSeed ? angle + weatherTau * world.weatherUnit(63) : angle;
}
inline V3 vortexCenter(int index, double seconds) {
  const auto &v = vortices[index];
  double lng = std::remainder(v.longitude + seconds * v.drift, weatherTau);
  double lat = v.latitude + .17 * solarDeclination(seconds) +
               .055 * std::sin(.00013 * seconds + v.phase);
  double c = std::cos(lat);
  return {float(c * std::cos(lng)), float(c * std::sin(lng)),
          float(std::sin(lat))};
}
inline V3 stormDirection(double seconds, int index = 0) {
  V3 center = vortexCenter(index, seconds);
  V3 east = unit(cross({0, 0, 1}, center));
  float offset = .25f * vortices[index].radiusKm / AirColumn::seaRadius;
  return unit(center + east * offset); // active eyewall, outside the clear eye
}

// Ten-metre wind in world tangent metres/second. The leading quadrant of
// each moving front strengthens continuously into its cyclonic eyewall.
inline V3 surfaceWind(V3 n, double seconds) {
  V3 east = unit(cross({0, 0, 1}, n));
  V3 wind = east * 7.f;
  for (int i = 0; i < 4; ++i) {
    V3 c = vortexCenter(i, seconds), delta = n - c;
    float r = std::sqrt(dot(delta, delta)) * AirColumn::seaRadius /
              vortices[i].radiusKm;
    if (r > 1.6f)
      continue;
    V3 tangent = unit(cross(c, n)) * (c.z > 0 ? 1.f : -1.f);
    float wall = (r - .32f) / .27f, front = (r - .67f) / .32f;
    float gust =
        5.f * std::exp(-front * front) * (.5f + .5f * dot(unit(delta), east));
    float intensity = world.seed.stormIntensity;
    float cyclonic = 34.f * std::exp(-wall * wall) + gust;
    if (intensity != 1.f)
      cyclonic *= intensity;
    wind = wind + tangent * cyclonic;
  }
  float cap = world.seed.stormIntensity != 1.f
                  ? 38.f * std::clamp(std::sqrt(std::max(.1f, world.seed.stormIntensity)), 1.f, 1.35f)
                  : 38.f;
  return wind * world.seed.windScale * std::min(1.f, cap / std::max(1.f, std::sqrt(dot(wind, wind))));
}

// Transport starts above the threshold for loose, dry snow. The same wind
// drives both the source strength and the parcel displacement in the march.
inline constexpr float snowTransportWind = 6.f, bannerElevation = 1800.f;
// Track water mixing ratios through a moving column. Boundary evaporation feeds
// vapour. Convergence lifts and cools it, condensation supplies rain, and the
// remainder evaporates or falls out. Fixed steps and a bounded spin-up give the
// same forecast after seeking, pausing or changing render frame rate.
struct CloudWater {
  float vapour = .74f, liquid = .28f, rain = .16f;
};
inline float surfaceMoisture(float heightMetres, float wet, float dry) {
  if (heightMetres < 0)
    return 1.f;
  return std::clamp(.29f + .66f * wet - .27f * dry, .02f, .98f);
}
using MoistureSource = std::function<float(V3)>;
inline void weatherStep(CloudWater &w, int index, double seconds, float dt,
                        const MoistureSource &moisture = {}) {
  auto c = vortexCenter(index, seconds);
  double phase = vortices[index].phase;
  float sea = moisture ? std::clamp(moisture(c), 0.f, 1.f) : .65f;
  float convergence = float(.5 + .5 * std::cos(seconds * .00041 + phase));
  float wetBulb = .46f - .235f * convergence;
  float source = world.seed.climateMoistureScale * (.00019f + .00059f * sea) * (1.18f - w.vapour);
  float condense =
      std::max(0.f, w.vapour - wetBulb) * (.0021f + .0029f * convergence);
  float evaporate = .00054f * w.liquid * (1.16f - w.vapour);
  float coalesce = .0025f * std::max(0.f, w.liquid - .095f);
  if (world.seed.stormIntensity != 1.f) {
    float boost = std::clamp(world.seed.stormIntensity, .1f, 4.f);
    condense *= (.55f + .45f * boost);
    coalesce *= (.55f + .45f * boost);
  }
  w.vapour += dt * (source + evaporate - condense);
  w.liquid += dt * (condense - evaporate - coalesce);
  w.rain += dt * (coalesce - .0028f * w.rain);
}
struct Forecast {
  std::array<V3, 4> centers{};
  std::array<CloudWater, 4> water{};
};
inline Forecast forecastAt(double seconds,
                           const MoistureSource &moisture = {}) {
  constexpr double step = 30.;
  double tick = std::floor(seconds / step) * step;
  Forecast forecast;
  for (int i = 0; i < 4; ++i) {
    auto &w = forecast.water[i];
    for (int n = 400; n > 0; --n)
      weatherStep(w, i, tick - n * step, float(step), moisture);
    weatherStep(w, i, tick, float(seconds - tick), moisture);
    forecast.centers[i] = vortexCenter(i, seconds);
  }
  return forecast;
}
// Each discharge has a fast leader, a second stroke, and a short afterglow.
inline float lightningPulse(int storm, double time) {
  double period = 8.7 + storm * 2.49;
  double t = time + .052 + storm * 3.52;
  t -= period * std::floor(t / period);
  return float(std::exp(-t * t / .0040) +
               .68 * std::exp(-std::pow((t - .17) / .052, 2.)) +
               .18 * std::exp(-std::pow((t - .31) / .13, 2.)));
}
inline V3 lightningLocation(int i, double time) {
  V3 n = vortexCenter(i, time), east = unit(cross({0, 0, 1}, n)),
     north = cross(n, east);
  double event = std::floor((time + .052 + i * 3.52) / (8.7 + i * 2.49));
  double a = std::remainder(event * 2.39996 + i, weatherTau);
  return unit(n + (east * float(std::cos(a)) + north * float(std::sin(a))) *
                      (.25f * vortices[i].radiusKm / AirColumn::seaRadius));
}
inline float localRain(V3 eye, const Forecast &forecast) {
  V3 n = unit(eye);
  float strength = 0.f;
  for (int i = 0; i < 4; ++i) {
    V3 offset = n - forecast.centers[i];
    float r = std::sqrt(dot(offset, offset)) * AirColumn::seaRadius /
              vortices[i].radiusKm;
    float ring = std::exp(-std::pow((r - .32f) / .21f, 2.f));
    strength = std::max(strength, ring * forecast.water[i].rain * 7.7f);
  }
  float height = std::sqrt(dot(eye, eye)) - radius;
  float rainTop = world.heightRatio == 1.f ? 2300.f : 2300.f * world.heightRatio;
  float rainSpan = world.heightRatio == 1.f ? 750.f : 750.f * world.heightRatio;
  if (world.seed.stormIntensity != 1.f)
    strength *= world.seed.stormIntensity;
  return std::clamp(strength * std::clamp((rainTop - height) / rainSpan, 0.f, 1.f),
                    0.f, 1.f);
}
} // namespace planet
