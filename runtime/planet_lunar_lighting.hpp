#pragma once
#include "planet_render_state.hpp"
#include "planet_weather_model.hpp"

namespace planet {
// Directional irradiance for diffuse receivers. The ephemeris supplies the
// brightest moon's phase, apparent solid angle and planetary shadow.
inline V3 surfaceMoonLight(const RenderFrame &frame) {
  if (frame.moonIrradiance <= 0.f)
    return {};
  V3 up = unit(frame.eye);
  float heightKm = (std::sqrt(dot(frame.eye, frame.eye)) - radius) * .001f;
  V3 tau = AirColumn::sunlightDepth(heightKm, dot(up, frame.moonDirection));
  return V3{1.53f * std::exp(-tau.x), 1.48f * std::exp(-tau.y),
            1.37f * std::exp(-tau.z)} * frame.moonIrradiance;
}
} // namespace planet
