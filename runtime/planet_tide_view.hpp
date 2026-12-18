#pragma once
#include "planet_night_sky.hpp"
#include "planet_render_state.hpp"
#include "planet_tides.hpp"

namespace planet::tides {
// Fraction of the stellar disc covered by a circular occulter. Angles are
// measured at the observer, so the shadow moves across the planet's surface.
inline double solarOccultation(double separation, double occulterRadius) {
  constexpr double starRadius = .00707;
  if (separation >= starRadius + occulterRadius)
    return 0.;
  if (separation <= std::abs(starRadius - occulterRadius))
    return std::min(1., std::pow(occulterRadius / starRadius, 2));
  auto sector = [](double r, double x) {
    double a = std::acos(std::clamp(x / r, -1., 1.));
    return r * r * (a - .5 * std::sin(2. * a));
  };
  double x = .5 * (separation + (starRadius - occulterRadius) *
                                    (starRadius + occulterRadius) / separation);
  return (sector(starRadius, x) + sector(occulterRadius, separation - x)) /
         (pi * starRadius * starRadius);
}

inline void skyLighting(RenderFrame &frame, const TideField &field) {
  Axis sun = normalized(axis(frame.sun)), up = normalized(frame.eyeD);
  double eyeRadius = std::sqrt(inner(frame.eyeD, frame.eyeD));
  double sunElev = inner(up, sun);
  frame.nightWeight = nightWeightFromSunElev(float(sunElev));
  frame.moonIrradiance = 0.f;
  frame.moon2Irradiance = 0.f;
  frame.moonPhase = 0.f;
  // At altitude the geometric horizon lies below the local tangent.
  double horizon =
      -std::sqrt(std::max(0., 1. - std::pow(radius / eyeRadius, 2)));
  double twilight = std::clamp((sunElev - horizon + .12) / .05, 0., 1.);
  double night = 1. - twilight * twilight * (3. - 2. * twilight);
  const auto &moons = field.system().moons;
  for (size_t j = 0; j < moons.size(); ++j) {
    auto state = field.moon(int(j), frame.time);
    Axis ray = state.position - frame.eyeD;
    double distance = std::sqrt(inner(ray, ray));
    Axis direction = ray * (1. / distance);
    double angularRadius = std::asin(std::min(1., moons[j].radiusM / distance));
    if (inner(direction, up) < horizon - angularRadius)
      continue;
    double elongation = std::acos(std::clamp(inner(direction, sun), -1., 1.));
    frame.sunOcclusion = std::max(
        frame.sunOcclusion, float(solarOccultation(elongation, angularRadius)));
    // Follow the drawn disc's phase law, including its opposition surge.
    double irradiance = night * moons[j].albedo *
                        regolithPhase(pi - elongation, moons[j].roughness) *
                        std::pow(moons[j].radiusM / distance, 2);
    // Shadow on the moon also reduces its contribution to surface lighting.
    double shadow =
        std::acos(std::clamp(-inner(state.direction, sun), -1., 1.));
    irradiance *= 1. - .98 * solarOccultation(
                                 shadow, std::asin(radius / state.distanceM));
    float irrF = float(irradiance);
    if (irrF > frame.moonIrradiance) {
      frame.moon2Irradiance = frame.moonIrradiance;
      frame.moon2Direction = frame.moonDirection;
      frame.moonIrradiance = irrF;
      frame.moonDirection = direction.render();
      frame.moonPhase = float(.5 * (1. - std::cos(elongation)));
    } else if (irrF > frame.moon2Irradiance) {
      frame.moon2Irradiance = irrF;
      frame.moon2Direction = direction.render();
    }
  }
}

// Resolve the requested extremum at the selected gate gauge. Use one
// astronomical time for hydrodynamics, the camera, weather and sunlight.
inline double gatePhaseTime(const TideField &field, Axis gauge, double start,
                            std::string_view phase) {
  if (phase.empty() || field.system().moons.empty() ||
      field.system().gain == 0.)
    return start;
  bool rate = phase == "flood" || phase == "ebb";
  double sign = phase == "low" || phase == "ebb" ? -1. : 1.;
  auto score = [&](double t) {
    if (rate)
      return sign *
             (field.level(gauge, t + .5) - field.level(gauge, t - .5));
    return sign * field.level(gauge, t);
  };
  // At synchronous rotation the semidiurnal period diverges. Eccentricity
  // and inclination can still drive a daily tide.
  const double end = start + std::min(2. * dayLength, field.highMarkSpan());
  double peak = start, best = score(start);
  for (double t = start + 10.; t <= end; t += 10.) {
    double value = score(t);
    if (value > best) {
      best = value;
      peak = t;
    }
  }
  if (score(end) > best)
    return end;
  if (peak == start || peak == end)
    return peak;
  double lo = peak - 10., hi = std::min(end, peak + 10.);
  constexpr double ratio = .61803398874989485;
  double a = hi - ratio * (hi - lo), b = lo + ratio * (hi - lo);
  double va = score(a), vb = score(b);
  while (hi - lo > .01) {
    if (va < vb) {
      lo = a;
      a = b;
      va = vb;
      b = lo + ratio * (hi - lo);
      vb = score(b);
    } else {
      hi = b;
      b = a;
      vb = va;
      a = hi - ratio * (hi - lo);
      va = score(a);
    }
  }
  return .5 * (lo + hi);
}
} // namespace planet::tides
