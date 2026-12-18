#pragma once
// Flight feel for interactive planet flight: thrust that builds and coasts, a
// lean into turns, a wider lens at speed, buffeting inside weather, and the
// levels for the wind that goes with them. Everything here is an offset on the
// view or a filter on the controls. The navigation frame is never altered, so
// captures and tests render the exact camera they place.
#include "planet_dust.hpp"
#include "planet_frame.hpp"
#include "planet_weather_model.hpp"
#include <limits>

namespace planet {

// Critically damped follower, integrated exactly. It cannot overshoot or go
// unstable at any frame time.
struct Damped {
  double value = 0, rate = 0;
  void follow(double target, double stiffness, double dt) {
    double offset = value - target, carry = (rate + stiffness * offset) * dt,
           decay = std::exp(-stiffness * dt);
    value = target + (offset + carry) * decay;
    rate = (rate - stiffness * carry) * decay;
  }
};

inline double easeStep(double from, double to, double x) {
  x = std::clamp((x - from) / (to - from), 0., 1.);
  return x * x * (3. - 2. * x);
}

// The air around the eye: density relative to sea level, and how far inside
// a storm, its rain and a dust front the viewer is. Each term follows the
// field the weather shader draws, evaluated at one point.
struct Air {
  float density = 1, storm = 0, rain = 0, dust = 0;
  V3 u10{};
};

class AirSampler {
  MoistureSource moisture;
  Forecast forecast;
  double forecastTime = std::numeric_limits<double>::infinity();

public:
  explicit AirSampler(MoistureSource evaporation = {})
      : moisture(std::move(evaporation)) {}

  // Altitude is above sea level and clearance above the local surface, both
  // in metres. A negative clearance is underground.
  Air at(V3 direction, double altitude, double clearance, double seconds) {
    Air air;
    // Sound and drag need air. Scale height and surface density follow the locked world.
    const double hScale = world.heightRatio == 1.f ? 1. : double(world.heightRatio);
    air.density = world.seed.atmosphereDensity *
                  float(std::exp(-std::max(0., altitude) / (7000. * hScale)) *
                        (1. - easeStep(26000. * hScale, 35000. * hScale, altitude)));
    if (air.density <= 0)
      return air;
    air.u10 = surfaceWind(direction, seconds);
    double tick = 30. * std::floor(seconds / 30.);
    if (tick != forecastTime) {
      forecast = forecastAt(tick, moisture);
      forecastTime = tick;
    }
    for (int i = 0; i < 4; ++i) {
      CloudWater water = forecast.water[i];
      weatherStep(water, i, tick, float(seconds - tick), moisture);
      V3 delta = direction - vortexCenter(i, seconds);
      float d = std::sqrt(dot(delta, delta)) * AirColumn::seaRadius /
                vortices[i].radiusKm;
      float fall = water.rain * 7.7f;
      if (world.seed.stormIntensity != 1.f)
        fall *= world.seed.stormIntensity;
      // Rain falls from the eyewall. The convection around it stays rough
      // for some distance beyond.
      air.rain = std::max(air.rain,
                          std::exp(-std::pow((d - .32f) / .21f, 2.f)) * fall);
      float cell = std::exp(-std::pow((d - .32f) / .50f, 2.f)) *
                   (.35f + .65f * std::min(1.f, fall));
      if (world.seed.stormIntensity != 1.f)
        cell = std::min(1.5f, cell * world.seed.stormIntensity);
      air.storm = std::max(air.storm, cell);
    }
    air.rain *= clearance < -1. ? 0.f
                                : float(std::clamp((2100. * hScale - altitude) / (750. * hScale),
                                                   0., 1.));
    air.storm *= float(1. - easeStep(7000. * hScale, 11000. * hScale, altitude));
    auto front = dustFront(seconds);
    if (front.strength > .001f && dot(direction, front.center) > .981f) {
      float km = AirColumn::seaRadius;
      float across = dot(direction, cross(front.center, front.wind)) * km;
      float along = dot(direction, front.wind) * km;
      float bow = -.0041f * across * across + 1.3f * std::sin(.17f * across);
      float x = along - bow;
      float z = float(std::max(0., clearance) * .001);
      if (x < 8 && x > -95) {
        float head = std::exp(-.098f * (x - 1.7f) * (x - 1.7f)) *
                     float(1. - easeStep(.3, 1.9, z));
        float wake = float(1. - easeStep(-5., 2., x)) *
                     std::exp(std::min(0.f, x) / 28) * std::exp(-z / .7f);
        air.dust = front.strength *
                   float(1. - easeStep(41., 70., std::abs(across))) *
                   std::min(1.f, head + .5f * wake);
      }
    }
    return air;
  }
};

// Offsets applied to the rendered view only, in radians.
struct ViewFeel {
  double roll = 0, widen = 0, yaw = 0, pitch = 0;
};

// Levels for the wind synthesiser, in the ranges its other scenes use.
struct WindMix {
  float ambient = 0, slipstream = 0, strain = 0, lean = 0, buffet = 0, rain = 0;
};

class FlightFeel {
  Damped ahead, side, climb, boost, bank, breath, rough;
  double gust = 0;

public:
  // Forget all motion, as after a jump to another site.
  void rest() { *this = {}; }

  // Thrust reaches the commanded speed in about a third of a second and
  // coasts a little longer once released. Shift and Ctrl change speed by
  // ratios, so the multiplier eases in log space.
  FlightInput drive(FlightInput keys, double dt) {
    auto ease = [&](Damped &axis, double want) {
      axis.follow(want, std::abs(want) > std::abs(axis.value) ? 9. : 5., dt);
      if (want == 0 && std::abs(axis.value) < 1e-4 &&
          std::abs(axis.rate) < 1e-3)
        axis = {};
    };
    ease(ahead, keys.ahead);
    ease(side, keys.sideways);
    ease(climb, keys.climb);
    boost.follow(std::log(keys.multiplier), 5., dt);
    return {ahead.value, side.value, climb.value, std::exp(boost.value)};
  }
  // Fraction of the commanded speed the viewer is moving at, and the
  // multiplier on it.
  double pace() const {
    return std::min(1., std::sqrt(ahead.value * ahead.value +
                                  side.value * side.value +
                                  climb.value * climb.value));
  }
  double surge() const { return std::exp(boost.value); }

  // turnRate is the yaw the pilot commanded this frame, in radians a second.
  ViewFeel view(double dt, double turnRate, double altitude, double clearance,
                const Air &air) {
    // From orbit the view is a map. The airframe fades out with the air.
    double low = 1. - easeStep(20000., 60000., altitude);
    double lean = turnRate * .055 * (.4 + .6 * pace()) + side.value * .045;
    bank.follow(std::clamp(lean, -.14, .14) * low, 4.5, dt);
    // The lens opens a few degrees for a fast pass near the ground.
    double rush = pace() * easeStep(1., 9., surge()) *
                  (1. - easeStep(2000., 30000., clearance));
    breath.follow(.09 * rush * low, 3., dt);
    rough.follow(air.density * std::max(air.storm, air.dust) *
                     (.4 + .6 * pace()),
                 2.5, dt);
    gust += dt * (1. + .6 * rough.value);
    // Three unrelated rates per axis never repeat within a flight.
    auto wobble = [&](double a, double b, double c) {
      return .5 * std::sin(gust * a) + .3 * std::sin(gust * b + 1.3) +
             .2 * std::sin(gust * c + 4.1);
    };
    double r = rough.value;
    return {bank.value + .012 * r * wobble(5.1, 8.7, 13.3), breath.value,
            .0045 * r * wobble(6.3, 10.9, 17.1),
            .0055 * r * wobble(4.7, 9.5, 15.7)};
  }

  // Wind is carried by the air: every level falls with density and reaches
  // silence where the air ends.
  WindMix wind(const Air &air) const {
    float thick = air.density, moving = float(pace());
    float rate = moving * float(.35 + .65 * easeStep(.12, 9., surge()));
    WindMix mix;
    const float worldWind = world.seed.windScale;
    const float worldStorm = world.seed.stormIntensity;
    mix.ambient = thick * worldWind * (.42f + .9f * air.storm * worldStorm + .7f * air.dust);
    mix.slipstream = thick * 1.6f * rate;
    mix.strain = thick * (.8f * rate * rate + .4f * float(rough.value));
    mix.lean = float(std::clamp(bank.value / .14, -1., 1.));
    mix.buffet = thick * std::min(.55f, .7f * float(rough.value) * worldStorm);
    mix.rain = std::min(1.f, air.rain);
    return mix;
  }
};

} // namespace planet
