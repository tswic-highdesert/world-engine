#include "creek_surface.hpp"
#include <iostream>
#include <stdexcept>

namespace {
using root_vault::CreekSurface;
using root_vault::SurfaceCell;
using Grid = creek_bed::Bed;

void require(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}

bool identical(const std::vector<SurfaceCell> &a, const std::vector<SurfaceCell> &b) {
  return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(),
      [](SurfaceCell x, SurfaceCell y) {
        return x.elevation == y.elevation && x.vx == y.vx && x.vz == y.vz && x.foam == y.foam;
      });
}
}

int main() {
  try {
    std::vector<Vertex> mesh;
    root_vault::ground(mesh);
    // Bank grass uses the continuous height field. A coarse rendered slope
    // can bury whole blades or leave their crowns suspended over the soil.
    unsigned grassSamples = 0;
    for (size_t i = 0; i < mesh.size(); i += 3) {
      if (mesh[i].kind != 14.f) continue;
      V3 p = (mesh[i].pos + mesh[i + 1].pos + mesh[i + 2].pos) * (1.f / 3.f);
      float edge = std::abs(p.x - root_vault::streamCenter(p.z)) - root_vault::streamWidth(p.z);
      if (p.z < -28.f || p.z > 17.f || edge < .12f || edge > 6.f) continue;
      require(std::abs(p.y - root_vault::height(p.x, p.z)) < .02f,
              "Rendered bank misses grass roots by more than two centimetres");
      ++grassSamples;
    }
    require(grassSamples > 0, "Missing grassy bank surface");
    auto sediment = creek_bed::bake(mesh);
    root_vault::riffle(mesh, .6f, -.3f, 2.45f, .25f, 817);
    auto sill = creek_bed::bake(mesh);
    int raised = 0;
    for (size_t i = 0; i < sill.height.size(); ++i)
      raised += sill.height[i] > sediment.height[i] + .12f;
    require(raised >= 12, "Rendered sill did not enter the physical bed");

    CreekSurface creek(mesh);
    creek.seek(1.5, true);
    auto before = creek.pixels();
    creek.seek(1.7, true);
    auto impact = creek.pixels();
    creek.seek(1.5);
    require(identical(before, creek.pixels()), "Seeking back did not reproduce the pre-impact surface");
    creek.seek(1.7);
    const V3 contact = root_vault::creekContact;
    float distantCrest = 0;
    for (int z = 0; z < Grid::nz; ++z) {
      for (int x = 0; x < Grid::nx; ++x) {
        int i = z * Grid::nx + x;
        float distance = std::hypot(Grid::x(x) - contact.x, Grid::z(z) - contact.z);
        if (distance > .8f && impact[i].foam >= 0 && creek.pixels()[i].foam >= 0)
          distantCrest = std::max(distantCrest, std::abs(impact[i].elevation - creek.pixels()[i].elevation));
      }
    }
    require(distantCrest > .006f, "Contact wave failed to leave its original footprint");
    creek.seek(1.7, true);
    require(identical(impact, creek.pixels()), "Direct and sequential impact replays diverged");
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
