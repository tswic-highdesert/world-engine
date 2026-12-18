#include "planet_frame.hpp"
#include "world_explorer.hpp"
#include <iostream>
#include <stdexcept>

using namespace planet;
void require(bool pass, const char *msg) {
  if (!pass)
    throw std::runtime_error(msg);
}

void fullCircuit(Axis start, Axis direction) {
  FlightFrame frame;
  frame.place(start.render(), 1900., direction.render(), 0.);
  const auto radial = frame.radial, heading = frame.heading;
  const auto floor = [](V3) { return 0.; };
  const auto clear = [](V3, double h) { return h >= eyeClearance; };
  const double distance = 2 * pi * (radius + frame.altitude);
  for (int i = 0; i < 720; ++i) {
    advance(frame, distance / 720, 0, 0, floor, clear);
    require(std::abs(inner(frame.radial, frame.heading)) < 1e-10,
            "Tilt after pole crossing");
    if (i == 359)
      require(inner(frame.radial, radial) < -.9999999, "Missed antipode");
  }
  require(inner(frame.radial, radial) > 1. - 1e-10,
          "Flight did not close its great circle");
  require(inner(frame.heading, heading) > 1. - 1e-10,
          "Heading changed after circuit");
  require(frame.altitude == 1900., "Uncommanded radial drift");
}

int main(int argc, char **argv) {
  try {
    fullCircuit({0, 1, 0}, {0, 0, 1});
    fullCircuit({1, 0, 0}, {0, 1, 0});
    fullCircuit(normalized({-.4, .56, -.72}), normalized({.81, .21, .55}));
    FlightFrame frame;
    frame.place({0, 0, 1}, 2.2, {0, 0, 1}, 0.);
    auto floor = [](V3) { return 0.; };
    auto clear = [](V3, double h) { return h >= eyeClearance - .00001; };
    for (int i = 0; i < 32; ++i)
      dolly(frame, .42, floor, clear);
    require(frame.altitude > 3 * radius && frame.pitch < -1.,
            "Zoom did not reach orbit");
    for (int i = 0; i < 40; ++i)
      dolly(frame, -.42, floor, clear);
    require(std::abs(frame.altitude - eyeClearance) < .001,
            "Zoom through ground or above landing");
    require(std::abs(frame.pitch) < 1e-8,
            "Zoom did not restore local attitude");
    require(argc == 2, "Missing survey path");
    massif::load(argv[1]);
    watershed::Terrain land;
    land.bake();
    auto patch = [](V3 d, double h) {
      return V3{radius * d.x / d.y, float(h), radius * d.z / d.y};
    };
    auto realFloor = [&](V3 d) {
      auto p = patch(d, 0);
      return land.ground(p.x, p.z);
    };
    auto realClear = [&](V3 d, double h) {
      return watershed::clear(land, patch(d, h));
    };
    for (auto &cave : watershed::caves) {
      V3 middle = cave.center(.5f);
      auto dir = patchDirection(middle.x, middle.z);
      frame.place(dir, middle.y, {1, 0, 0}, 0.);
      advance(frame, 0., 0., 5000., realFloor, realClear);
      require(frame.altitude < middle.y + cave.at(middle.z).ry * 1.4,
              "Crossed cave roof");
      require(realClear(dir, frame.altitude), "Camera in cave wall");
      V3 p = cave.center(0);
      frame.place(patchDirection(p.x, p.z), p.y, {0, 0, 1}, 0.);
      for (int i = 1; i <= 1400; ++i) {
        p = cave.center(float(i) / 1400);
        Axis next = normalized(axis(patchDirection(p.x, p.z)));
        double cosine = std::clamp(inner(next, frame.radial), -1., 1.);
        Axis tangent = next - frame.radial * cosine;
        double sine = std::sqrt(inner(tangent, tangent));
        double distance = std::atan2(sine, cosine) * (radius + frame.altitude);
        advance(frame, distance * inner(tangent, frame.heading) / sine,
                distance * inner(tangent, frame.starboard()) / sine,
                p.y - frame.altitude, realFloor, realClear);
        require(std::abs(frame.altitude - p.y) < .09 &&
                    inner(next, frame.radial) > 1. - 1e-11,
                "Spherical cave passage blocked");
      }
    }
    std::cout << "Three complete flights, both poles, surface/orbit return, "
                 "three cave passages\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
