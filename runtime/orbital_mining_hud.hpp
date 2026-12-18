#pragma once
#include "scout_hud.hpp"

namespace planet::mining {
class Hud {
  orbital_scout::ScoutHudRenderer ink;

public:
  void draw(int w, int h, float x, float y, const Simulation &s) {
    constexpr const char *layers[] = {
        "HUMUS", "CLAY", "SANDSTONE", "HIGHLAND", "BASALT", "GRAVEL", "ORE"};
    std::ostringstream power, composition;
    power << std::fixed << std::setprecision(1) << "POWER  "
          << tools[s.mode].gw * s.beam << " GW";
    composition << "STRATA ";
    for (size_t i = 0; i < s.strata.size(); ++i)
      if (s.strata[i] > .01 * s.volume)
        composition << " " << layers[i] << " "
                    << std::lround(100 * s.strata[i] / s.volume) << "%";
    ink.telemetryPanel(
        w, h, x, y,
        {{std::string("MODE  ") + tools[s.mode].name, power.str(),
          "TEMP  " + std::to_string(int(s.temperature())) + " K",
          "EXCAVATED  " + std::to_string(std::lround(s.volume)) + " M3",
          composition.str()}});
  }
};
} // namespace planet::mining
