#include "root_vault.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>

// Export the same world-space triangles used in the scene, with indexed OBJ
// corners and the physical PBR charts (OBJ coordinates use a lower-left UV
// origin). The native material also blends moss and water in world space.
int main(int argc, char **argv) try {
  if (argc != 3) {
    std::cerr << "Usage: buttress_mesh SCAN_DIRECTORY OUTPUT.obj\n";
    return 2;
  }
  mesh_displacement::ScanPair scans(argv[1]);
  if (!scans.bark.present || !scans.wood.present)
    throw std::runtime_error(
        "The export requires both registered displacement tiles");
  auto patch = root_vault::creekPatch();
  auto mesh = creek_buttress::build(patch, scans);
  std::filesystem::path dest = argv[2];
  std::ofstream file(dest);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  file << std::fixed << std::setprecision(7)
       << "# Metres, Y up. World-space splice.\nmtllib buttress.mtl\no "
          "creek_buttress\n";
  using Attributes = std::array<float, 8>;
  std::map<Attributes, size_t> lookup;
  std::vector<size_t> indices;
  std::array<double, 3> lo = {1e9, 1e9, 1e9}, hi = {-1e9, -1e9, -1e9};
  float deepest = 0, highest = 0;
  for (const auto &v : mesh) {
    bool bark = int(v.kind) == creek_buttress::bark;
    float u = v.u * (bark ? 1.95f : .87f), t = v.v * (bark ? 1.04f : 1.19f);
    Attributes a = {v.pos.x,    v.pos.y,    v.pos.z, v.normal.x,
                    v.normal.y, v.normal.z, u,       t};
    for (float f : a)
      if (!std::isfinite(f))
        throw std::runtime_error("Nonfinite mesh attribute");
    auto [it, added] = lookup.try_emplace(a, lookup.size() + 1);
    indices.push_back(it->second);
    if (!added)
      continue;
    for (int k = 0; k < 3; ++k) {
      lo[k] = std::min(lo[k], double(a[k]));
      hi[k] = std::max(hi[k], double(a[k]));
    }
    float soil = v.pos.y - root_vault::height(v.pos.x, v.pos.z);
    deepest = std::min(deepest, soil);
    highest = std::max(highest, soil);
    file << "v " << a[0] << ' ' << a[1] << ' ' << a[2] << "\nvn " << a[3] << ' '
         << a[4] << ' ' << a[5] << "\nvt " << u << ' ' << t << '\n';
  }
  int previous = -1;
  for (size_t i = 0; i < indices.size(); i += 3) {
    int kind = int(mesh[i].kind);
    if (kind != previous) {
      file << "usemtl "
           << (kind == 30   ? "bark"
               : kind == 31 ? "sapwood"
                            : "heartwood")
           << '\n';
      previous = kind;
    }
    file << "f";
    for (int k = 0; k < 3; ++k) {
      auto id = indices[i + k];
      file << ' ' << id << '/' << id << '/' << id;
    }
    file << '\n';
  }
  file.close();
  std::cout << mesh.size() / 3 << " triangles, " << lookup.size()
            << " indexed corners, " << mesh.size() * sizeof(Vertex)
            << " native vertex bytes\n"
            << "AABB (m) " << lo[0] << ' ' << lo[1] << ' ' << lo[2] << " to "
            << hi[0] << ' ' << hi[1] << ' ' << hi[2]
            << "\nHeights relative to bank: " << deepest << " to " << highest
            << " m\n";
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
