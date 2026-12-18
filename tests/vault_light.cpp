#include "vault_light.hpp"
#include <iostream>

int main() {
  // A vertical wall of warm rock. The probe near its west face should see
  // less sky and more warm bounce to the east than to the open west.
  std::vector<Vertex> mesh;
  for (V3 p : std::array<V3, 6>{{{0,-6,-50},{0,29,-50},{0,29,-5},
                                 {0,-6,-50},{0,29,-5},{0,-6,-5}}})
    mesh.push_back({p, {-1,0,0}, 0, 0, 17});
  auto volume = vault_light::bake(mesh);
  using namespace canopy_light;
  if (volume.rgba.size() != size_t(probeCount) * 32) return 1;
  auto sample = [&](int x, int y, int z, int face, int channel) {
    x += (face & 1) * nx;
    y += ((face >> 1) & 1) * ny;
    z += (face >> 2) * nz;
    return int(volume.rgba[4 * ((z * 2 * ny + y) * 2 * nx + x) + channel]);
  };
  // Outside the wall's footprint, the upward face sees an open hemisphere.
  // The downward face has zero direct sky. Values are packed in alpha.
  if (sample(4,30,4,3,3) < 250 || sample(4,30,4,4,3) != 0) {
    std::cerr << "Incorrect open-sky irradiance or atlas layout\n";
    return 1;
  }
  int east = sample(26,12,42,1,3), west = sample(26,12,42,2,3);
  if (west - east < 38 || sample(26,12,42,1,0) <= sample(26,12,42,2,0) + 12) {
    std::cerr << "Wall failed to occlude sky or return diffuse light\n";
    return 1;
  }
  return 0;
}
