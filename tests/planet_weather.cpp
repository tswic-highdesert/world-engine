#include "planet_dust.hpp"
#include "planet_weather_model.hpp"
#include <iostream>
#include <stdexcept>

namespace {
void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
float magnitude(V3 d) { return std::sqrt(dot(d, d)); }
} // namespace
int main() {
  using namespace planet;
  try {
    auto noon = AirColumn::sunlightDepth(.2f, 1);
    auto grazing = AirColumn::sunlightDepth(.2f, .055f);
    auto night = AirColumn::sunlightDepth(.2f, -.25f);
    auto upper = AirColumn::sunlightDepth(33.f, .2f);
    require(grazing.x > noon.x * 3 && noon.z > noon.x,
            "Grazing optical path or spectral scattering missing");
    require(night.x > 20 && upper.x < .03f,
            "Missing planetary occultation or atmospheric falloff");
    require(std::abs(sunDirection(0).x * sunDirection(daySeconds).y -
                     sunDirection(0).y * sunDirection(daySeconds).x) < 1e-5f &&
                dot(sunDirection(0), sunDirection(9900)) < -.85f,
            "Solar day does not close");
    bool lifted = false, rained = false;
    CloudWater w{.95f, .05f, 0.f};
    for (int i = 0; i < 120; i++) {
      auto before = w;
      weatherStep(w, 0, i * 30., 30);
      lifted |= w.vapour < before.vapour && w.liquid > before.liquid;
      rained |= w.rain > .1f;
      require(w.vapour >= 0 && w.liquid >= 0 && w.rain >= 0,
              "Negative atmospheric water");
    }
    require(lifted && rained, "Cloud water fails to form precipitation");
    auto first = forecastAt(0.), later = forecastAt(3600.),
         repeat = forecastAt(3600.);
    require(magnitude(first.centers[0] - later.centers[0]) > .075f &&
                std::abs(first.water[0].rain - later.water[0].rain) > .025f,
            "Synoptic front is stationary or precipitation is constant");
    auto wet = forecastAt(0., [](V3) { return surfaceMoisture(-40, 0, 0); });
    auto dry = forecastAt(0., [](V3) { return surfaceMoisture(200, 0, 1); });
    require(wet.water[0].rain > 2.f * dry.water[0].rain,
            "Storm precipitation ignores surface evaporation");
    auto before = forecastAt(29.99), after = forecastAt(30.01);
    for (unsigned i = 0; i < later.water.size(); i++) {
      require(std::abs(magnitude(later.centers[i]) - 1) < 1e-5f,
              "Storm leaves spherical shell");
      require(later.water[i].rain == repeat.water[i].rain,
              "Weather seek is not deterministic");
      require(std::abs(after.water[i].rain - before.water[i].rain) < .00015f,
              "Forecast jumps at fixed-step boundary");
    }
    float eyeDistance =
        magnitude(stormDirection(0) - first.centers[0]) * AirColumn::seaRadius;
    require(eyeDistance > 15 && eyeDistance < 31 && first.water[0].rain > .12f,
            "Storm viewpoint misses the active eyewall");
    auto gust = dustFront(0), moved = dustFront(900), settled = dustFront(4000);
    require(gust.strength > .9f && settled.strength < .001f,
            "Dust front fails to entrain and settle");
    require(std::abs(magnitude(moved.center) - 1.f) < 1e-5f &&
                std::abs(dot(moved.center, moved.wind)) < 1e-5f &&
                dot(moved.center - gust.center, gust.wind) > .02f,
            "Dust front fails to advance tangentially");
    std::cout << "Atmospheric optical paths, solar rotation, storm advection, "
                 "water transfer and replay passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
