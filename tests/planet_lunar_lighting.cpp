#include "planet_lunar_lighting.hpp"
#include <iostream>
#include <stdexcept>

int main() {
  using namespace planet;
  RenderFrame frame;
  frame.eye = {0, radius + 10, 0};
  const auto check = [](bool value, const char *message) {
    if (!value) throw std::runtime_error(message);
  };
  check(dot(surfaceMoonLight(frame), surfaceMoonLight(frame)) == 0, "absent moon illuminates scene");
  frame.moonIrradiance = 1e-5f;
  frame.moonDirection = {0, 1, 0};
  V3 high = surfaceMoonLight(frame);
  frame.moonDirection = unit({1,.012f,0});
  V3 low = surfaceMoonLight(frame);
  check(low.x > 0 && low.x < high.x && low.x/low.z > high.x/high.z,
        "rising moon must dim and redden");
  frame.moonDirection = {0,-1,0};
  check(surfaceMoonLight(frame).x < 1e-12f, "solid planet must block moonlight");
  frame.eye.y = radius + 500000;
  frame.moonDirection = {0,1,0};
  V3 vacuum = surfaceMoonLight(frame);
  check(std::abs(vacuum.x/frame.moonIrradiance - 1.53f) < 1e-6f,
        "vacuum moonlight must retain its irradiance");
  std::cout << "Lunar irradiance and atmospheric extinction pass\n";
}
