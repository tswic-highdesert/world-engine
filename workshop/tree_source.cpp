#include "flood_fork.hpp"
#include "root_vault.hpp"
#include <iostream>

// Private interchange with the offline cooker. Each corner is nine float32s.
int main(int argc, char **argv) try {
  if (argc != 8)
    throw std::runtime_error("tree_source BARK.r8 WOOD.r8 HOST SECTOR FORM LOD OUTPUT");
  int host = std::stoi(argv[3]), sector = std::stoi(argv[4]),
      lod = std::stoi(argv[6]);
  if (host < -1 || host >= int(std::size(root_vault::landmarks)) ||
      sector < 0 ||
      sector + creek_buttress::last - creek_buttress::first >
          outcrop_forest::nearTrunkSides ||
      lod < 0 || lod > 2)
    throw std::runtime_error("Invalid tree site, sector or detail level");
  auto tree = host < 0 ? root_vault::hero() : root_vault::landmarkTree(host);
  root_vault::Buffer trunk;
  root_vault::bankTrunk(trunk, tree, true);
  creek_buttress::Patch patch(trunk, tree.center(0), root_vault::height,
                              sector);
  mesh_displacement::ScanPair scans(argv[1], argv[2]);
  if (!scans.bark.present || !scans.wood.present)
    throw std::runtime_error("Both registered height tiles are required");
  constexpr creek_buttress::Sampling levels[] = {
      creek_buttress::close, creek_buttress::flight, creek_buttress::distant};
  std::string form = argv[5];
  root_vault::Buffer vertices;
  if (form == "buttress")
    vertices = creek_buttress::build(patch, scans, levels[lod]);
  else if (form == "flood-fork")
    vertices = flood_fork::build(patch, scans, levels[lod]);
  else
    throw std::runtime_error("Unknown tree form: " + form);
  static_assert(sizeof(Vertex) == 36);
  std::ofstream file(argv[7], std::ios::binary);
  file.exceptions(std::ios::badbit | std::ios::failbit);
  file.write(reinterpret_cast<const char *>(vertices.data()),
             vertices.size() * sizeof(Vertex));
  file.close();
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
