#pragma once
#include "planet_voxels.hpp"
#include "world_terrain.hpp"

namespace planet {
// Two surveyed sites on the Brackwater. All coordinates are metres along
// the original survey, so the capture and the GPU test cut identical banks.
struct VoxelStudy {
  static constexpr double shoreX = 1815.6, shoreZ = 1800., tunnelX = 853.60,
                          tunnelZ = -782.;
  static Axis direction(double x, double z) {
    return normalized({x, radius, z});
  }
  static Axis shore(double x, double z = 0) {
    return direction(shoreX + x, shoreZ + z);
  }
  static float stage() { return watershed::level(shoreZ); }
  static void basin(PlanetVoxels &layer) {
    layer.carveCapsule(shore(15.), stage() - .65, shore(15.), stage() + 5.6,
                       4.45, .18);
  }
  static void channel(PlanetVoxels &layer) {
    layer.carveCapsule(shore(-8.), stage() + .65, shore(15.), stage() + 1.15,
                       3.8, .14);
  }
  static void dam(PlanetVoxels &layer) {
    layer.addCapsule(shore(3., -6.), stage() - .5, shore(3., 6.), stage() - .5,
                     3.9, PlanetVoxels::Clay);
  }
  static void blast(PlanetVoxels &layer) {
    layer.carveCapsule(shore(-1.8), stage() + .75, shore(7.8), stage() + .65,
                       3.65, .26);
  }
  static void place(FlightFrame &camera, Axis d, double alt, Axis target,
                    double h) {
    V3 aim = unit((PlanetVoxels::point(target, h) - PlanetVoxels::point(d, alt))
                      .render());
    camera.place(d.render(), alt, aim,
                 std::asin(std::clamp(dot(aim, d.render()), -1.f, 1.f)));
  }
  static void tunnel(PlanetVoxels &layer, FlightFrame &camera) {
    // Bore through the narrow ridge above the lake. Both ends emerge on
    // the original hillside; the far bank is visible through the opening.
    auto at = [](double along, double across = 0.) {
      return direction(tunnelX + .556 * along - .831 * across,
                       tunnelZ + .831 * along + .556 * across);
    };
    constexpr double h = 53.28;
    layer.carveCapsule(at(-23., -.4), h, at(2., .3), h + .25, 3.55, .48);
    layer.carveCapsule(at(-2., .4), h + .25, at(23., -.2), h + .6, 3.25, .4);
    layer.carveSphere(at(2., 2.3), h + .2, 3.2, .35);
    place(camera, at(-18.5, -.7), h + .25, at(8., .1), h + .75);
  }
  static void bankCamera(FlightFrame &camera) {
    place(camera, shore(5., -20.), stage() + 20., shore(6., .0), stage() - .4);
  }
};
} // namespace planet
