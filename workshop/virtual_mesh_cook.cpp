#include "cluster_pages.hpp"
#include "pbr_asset.hpp"
#include "voxel_crown.hpp"
#include <iostream>

namespace fs = std::filesystem;

static void cookCrown(const fs::path &source, const fs::path &output) {
  tree_bundle::Bundle tree;
  tree.load(source, 1, 0);
  planet::crown::LeafPigment pigment(fs::path(WORLD_DATA_DIR) /
                                     "rosette_leaves/rosette.png");
  auto crown = planet::crown::cook(tree, &pigment);
  if (crown.words.empty())
    throw std::runtime_error("Tree has no crown geometry");
  std::ofstream out(output, std::ios::binary);
  out.exceptions(std::ios::failbit | std::ios::badbit);
  const float extent[] = {crown.radius, crown.bottom, crown.top};
  out.write("C6CROWN1", 8);
  out.write(reinterpret_cast<const char *>(extent), sizeof(extent));
  out.write(reinterpret_cast<const char *>(crown.words.data()),
            crown.words.size() * sizeof(uint32_t));
  out.close();
}

static void cookPages(const fs::path &source, const fs::path &directory) {
  using namespace planet::cluster;
  auto pkg = pbr_asset::Package::load(source);
  if (!pkg.skinVertices.empty() || !pkg.morphTargets.empty())
    throw std::runtime_error("Cluster pages require a rigid asset");
  fs::create_directories(directory);
  std::vector<V3> positions;
  positions.reserve(pkg.vertices.size());
  for (const auto &vertex : pkg.vertices)
    positions.push_back(vertex.pos);
  for (const auto &part : pkg.submeshes) {
    if (part.lod || !part.indexCount ||
        pkg.materials.at(part.materialIndex).alphaMode !=
            pbr_asset::AlphaMode::Opaque)
      continue;
    const auto *indices = pkg.indices.data() + part.firstIndex;
    auto key = signature(positions, indices, part.indexCount);
    writeDag(pagePath(directory, key),
             cook(positions, indices, part.indexCount), key);
  }
}

int main(int argc, char **argv) {
  try {
    if (argc != 3)
      throw std::runtime_error(
          "Usage: virtual_mesh_cook <tree.bin|asset.pbrbin> <crown file|page "
          "directory>");
    fs::path input = argv[1];
    if (input.extension() == ".pbrbin")
      cookPages(input, argv[2]);
    else if (input.extension() == ".bin")
      cookCrown(input, argv[2]);
    else
      throw std::runtime_error("Unknown input format");
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
