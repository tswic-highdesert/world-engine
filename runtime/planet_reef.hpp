#pragma once
#include "planet_marine_physics.hpp"

namespace planet::reef {
enum Species {
  Arch,
  Outcrop,
  Pearl,
  Staghorn,
  Fan,
  Drifter,
  Ribbon,
  Shoal,
  Count
};
constexpr std::array<const char *, Count> names{
    "fluted-basalt-arch",       "basalt-polyp-outcrop",
    "pearlescent-bulb-coral",   "ochre-staghorn-coral",
    "crimson-ribbed-fan-coral", "amber-spore-drifter",
    "ribbon-fin-swimmer",       "amber-reef-fish"};

inline bool resident(double height, double bed, bool warm) {
  return bed < (warm ? .5 : -.5) && bed > (warm ? -45. : -32.) &&
         height < (warm ? 20. : 9.) && height > bed - 3.;
}

struct Seat {
  Axis foot, right, up, back;
};
template <class Ground>
Seat seat(Axis radial, Axis right, double span, double sink, Ground ground) {
  Axis back = normalized(wedge(right, radial));
  right = wedge(radial, back);
  auto sample = [&](double x, double z) {
    return double(
        ground(normalized(radial + (right * x + back * z) * (1. / radius))));
  };
  double dx = (sample(span, 0) - sample(-span, 0)) / (2 * span);
  double dz = (sample(0, span) - sample(0, -span)) / (2 * span);
  Axis up = normalized(radial - right * dx - back * dz);
  // The lowest support sets the foot on convex or broken ledges.
  double floor = std::min(
      {sample(0, 0), sample(span, 0) - dx * span, sample(-span, 0) + dx * span,
       sample(0, span) - dz * span, sample(0, -span) + dz * span});
  back = normalized(wedge(right, up));
  return {radial * (radius + floor - sink), wedge(up, back), up, back};
}
} // namespace planet::reef
