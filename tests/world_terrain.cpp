#include "world_explorer.hpp"
#include <iostream>
#include <stdexcept>

namespace ws = watershed;
void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

// Follow connected wet intervals downstream. This admits islands in a lake
// but catches a solid sill accidentally blocking the entire watershed.
void downstream(const ws::Terrain &terrain) {
  std::vector<bool> previous(ws::cells + 1, true), current(ws::cells + 1);
  for (int z = -ws::extent; z <= ws::extent; z += ws::spacing) {
    float rx = ws::riverX(z);
    int lo =
        std::max(0, int((rx - ws::bankWidth(z, -1) * 1.12f - 72 + ws::extent) /
                        ws::spacing));
    int hi = std::min(ws::cells,
                      int((rx + ws::bankWidth(z, 1) * 1.12f + 72 + ws::extent) /
                          ws::spacing));
    std::fill(current.begin(), current.end(), false);
    bool reached = false;
    for (int i = lo; i <= hi;) {
      int begin = i;
      bool fed = false;
      for (; i <= hi; ++i) {
        float x = float(i * ws::spacing - ws::extent);
        if (terrain.ground(x, z) >= ws::sillHeight(x, z))
          break;
        fed = fed || previous[i] || (i > 0 && previous[i - 1]) ||
              (i < ws::cells && previous[i + 1]);
      }
      if (fed) {
        std::fill(current.begin() + begin, current.begin() + i, true);
        reached = true;
      }
      ++i;
    }
    if (!reached)
      throw std::runtime_error("Disconnected main river at z=" +
                               std::to_string(z));
    current.swap(previous);
  }
}

int main(int argc, char **argv) {
  try {
    require(argc == 2, "Missing survey path");
    massif::load(argv[1]);
    ws::Terrain terrain;
    terrain.bake();
    downstream(terrain);
    for (float z = -ws::extent; z < ws::extent; z += 6)
      require(ws::level(z) >= ws::level(z + 6), "Uphill river");
    require(ws::level(-11100) == ws::level(-8300) &&
                ws::level(-1600) == ws::level(1500),
            "Sloping lake");
    require(ws::level(ws::upperFall) - ws::level(ws::upperFall + 48) > 190 &&
                ws::level(ws::lowerFall) - ws::level(ws::lowerFall + 48) > 155,
            "Missing waterfall");
    for (auto &s : ws::streams) {
      float mouth = ws::mouthDistance(s);
      require(std::abs(ws::creekLevel(s, mouth) -
                       ws::level(ws::creekZ(s, mouth))) < .01f,
              "Disconnected confluence");
      for (float d = mouth + 24; d < s.length - 480; d += 24) {
        float x = ws::riverX(s.join) + s.side * d, z = ws::creekZ(s, d),
              y = ws::creekLevel(s, d);
        require(terrain.ground(x, z) < y, "Dry tributary bed");
        if (s.side > 0 && d > 3500 && d < 10000)
          require(terrain.ground(x, z + ws::braidOffset(d)) < y,
                  "Dry braided channel");
      }
    }
    for (auto &c : ws::caves) {
      ws::Explorer camera;
      camera.eye = c.center(0);
      for (int i = 1; i <= 1024; ++i) {
        auto dest = c.center(float(i) / 1024);
        camera.move(dest - camera.eye, terrain);
        require(dot(camera.eye - dest, camera.eye - dest) < .02f,
                "Blocked cave passage");
      }
      for (float t : {0.f, 1.f}) {
        auto p = c.center(t);
        require(terrain.ground(p.x, p.z) < p.y - 5, "Buried cave mouth");
      }
      auto middle = c.center(.5f);
      auto section = c.at(middle.z);
      for (float side : {-1.f, 1.f})
        require(
            !ws::clear(terrain, middle + V3{1.65f * section.rx * side, 0, 0}),
            "Open cave sidewall");
      require(!ws::clear(terrain, middle + V3{0, 1.35f * section.ry, 0}),
              "Missing cave roof");
    }
    for (auto &site : ws::viewpoints(terrain))
      require(ws::shotName(site.shot) && ws::clear(terrain, site.eye),
              "Invalid landmark spawn");
    auto extremes =
        std::minmax_element(terrain.heights.begin(), terrain.heights.end());
    std::cout << "Elevation range " << *extremes.first << " to "
              << *extremes.second << " m\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
