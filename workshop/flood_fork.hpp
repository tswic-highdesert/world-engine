#pragma once
#include "creek_buttress.hpp"

// Flood abrasion strips the face between two spreading toes. The last narrow
// strand of dark wood follows the scour. Material boundaries follow the scar.
namespace flood_fork {
using namespace creek_buttress;
inline Buffer build(const Patch &p, const mesh_displacement::ScanPair &scans,
                    const Sampling &res) {
  auto scar = [](float y) {
    float t = std::clamp((y - .78f) / 3.22f, 0.f, 1.f);
    float open = std::pow(4.f * t * (1.f - t), .82f);
    float lean = smooth((5.f - y) * 1.6f);
    float center = seam + lean * (-.95f + .49f * y + .15f * std::sin(y * 3.8f));
    float rag = .20f * std::sin(y * 7.7f) + .085f * std::sin(y * 19.f);
    return std::array<float, 3>{center, open * (1.05f + .48f * t + rag), open};
  };
  auto surface = [&](float x, float y) {
    V3 pos = p.host(x, y).pos;
    V3 radial = unit({pos.x - p.axis.x, 0, pos.z - p.axis.z});
    auto [center, width, open] = scar(y);
    float lateral = x - center, spread = 2.1f - .34f * y;
    float left = bell((lateral + spread) / .83f);
    float right = bell((lateral - spread - .27f * std::sin(1.9f * y)) / .64f);
    float toe = (2.15f * left + 1.38f * right) * (1.f - smooth(y / 4.65f));
    // The upstream lip stands proud of the worn channel. The dark fibre
    // within it is a raised remnant of the original wood.
    float rim = .11f * bell((lateral + width + .12f) / .23f);
    float remnant =
        .07f * bell((lateral + width * (.61f - .1f * std::sin(5 * y))) / .12f);
    float wear =
        open * (rim + remnant - .34f * bell(lateral / std::max(.2f, width)));
    float fibres = .040f * std::sin(8.f * lateral + 1.1f * std::sin(2.f * y)) +
                   .017f * std::sin(16.f * lateral + 2.5f * y);
    float mask = Patch::border(x, y);
    V3 moved = pos + radial * (mask * (toe + wear + fibres));
    moved.y += (p.soil(moved.x, moved.z) - p.soil(pos.x, pos.z)) *
               (1.f - smooth((y - .6f) / 3.f));
    return moved;
  };
  auto vertex = [&](float x, float y) {
    Vertex v = p.host(x, y);
    float mask = Patch::border(x, y);
    V3 n = unit(cross(surface(x, y + .006f) - surface(x, y - .006f),
                      surface(x + .012f, y) - surface(x - .012f, y)));
    v.normal = unit(v.normal * (1.f - mask) + n * mask);
    v.pos = surface(x, y);
    v.kind = bark + .25f * mask;
    return v;
  };
  Buffer mesh;
  constexpr float levels[] = {0, .78f, 1, 2, 3, 4, 5};
  for (size_t j = 1; j < std::size(levels); ++j) {
    float low = levels[j - 1], high = levels[j];
    for (int band = 0; band < 5; ++band) {
      bool outside = band == 0 || band == 4;
      if (!outside && (high <= .78f || low >= 4.f))
        continue;
      sheet(mesh, outside ? res.halfWidth : res.wall * 3,
            std::max(3, int(std::ceil(res.rows * (high - low)))),
            [&](float u, float t) {
              float y = mix(low, high, t);
              auto [c, w, open] = scar(y);
              float splinter = -.61f + .10f * std::sin(5.f * y);
              float cuts[] = {float(first),
                              c - w,
                              c + w * splinter,
                              c + w * (splinter + .09f * open),
                              c + w,
                              float(last)};
              float x = mix(cuts[band], cuts[band + 1], u);
              auto v = vertex(x, y);
              if (!outside) {
                v.kind = band == 2 ? heartwood + .18f * open : sapwood;
                v.u = .53f * (x - c) + .08f * y;
                v.v = .89f * y;
              }
              return v;
            });
    }
  }
  displace(mesh, scans);
  // Clusters emerge through the bark on the sheltered shoulder. Sink their
  // fringes into the displaced bark so only the upper cushions break through.
  struct Cushion {
    float low, length, offset, width, height;
  };
  constexpr Cushion pads[] = {
      {1.23f, .46f, .86f, .67f, .047f}, {1.53f, .31f, 1.01f, .40f, .033f},
      {1.90f, .62f, .73f, .91f, .066f}, {2.12f, .29f, 1.04f, .56f, .046f},
      {2.47f, .32f, .67f, .44f, .032f}, {2.94f, .24f, .83f, .33f, .031f}};
  for (auto pad : pads) {
    sheet(
        mesh, res.flake, res.peelRows,
        [&](float u, float t) {
          float y = pad.low + pad.length * t;
          auto [center, width, open] = scar(y);
          (void)open;
          float margin = std::sin(3.14159265f * t);
          float x = center + width + pad.offset + .13f * std::sin(y * 11.f) +
                    (u - .5f) * margin * pad.width *
                        (1.f + .19f * std::sin(17.f * t + y));
          auto v = vertex(x, y);
          float height = scans.bark.sample(v.u * 1.95f, v.v * 1.04f) * .085f;
          float lobes = .84f + .21f * std::sin(16.f * u + 7.f * t) +
                        .11f * std::cos(22.f * t);
          float tuft = margin * std::sin(3.14159265f * u) * pad.height * lobes;
          v.pos = v.pos + v.normal * (height + tuft - .017f);
          v.kind = 19;
          return v;
        },
        true);
  }
  return mesh;
}
} // namespace flood_fork
