#pragma once
#include "asset_paths.hpp"
#include "voxel_crown.hpp"

namespace planet::crown {
class Species {
  GLuint storage = 0;
  std::array<int, 3> bases{};
  std::array<V3, 3> extents{}, densityScale{};

public:
  Species() {
    constexpr int seeds[] = {2107, 4519, 8873};
    std::vector<uint32_t> data;
    for (int i = 0; i < 3; ++i) {
      Volume v;
      std::string key = std::to_string(seeds[i]);
#ifdef CROWN_BRICK_DIR
      std::ifstream f(fs::path(CROWN_BRICK_DIR) / (key + ".crown"),
                      std::ios::binary | std::ios::ate);
      if (f) {
        auto bytes = std::streamoff(f.tellg()) - 20;
        if (bytes < directorySize * 4 || bytes > std::streamoff(maxBytes) ||
            bytes % 4)
          throw std::runtime_error("Invalid crown file size");
        f.seekg(0);
        char tag[8];
        float extent[3];
        f.read(tag, 8);
        f.read(reinterpret_cast<char *>(extent), 12);
        v.radius = extent[0];
        v.bottom = extent[1];
        v.top = extent[2];
        v.words.resize(size_t(bytes) / 4);
        f.read(reinterpret_cast<char *>(v.words.data()), bytes);
        if (!f || std::memcmp(tag, "C6CROWN1", 8) ||
            !(v.radius > 0 && v.top > v.bottom))
          throw std::runtime_error("Invalid crown file header");
      }
#endif
      if (v.words.empty()) {
        tree_bundle::Bundle tree;
        tree.load(fs::path(WORLD_DATA_DIR).parent_path() / "assets/trees" /
                      ("vault-tree-" + key + ".bin"),
                  1, 0);
        LeafPigment pigment(fs::path(WORLD_DATA_DIR) /
                            "rosette_leaves/rosette.png");
        v = cook(tree, &pigment);
      }
      if (v.words.empty())
        throw std::runtime_error("Missing tree crown " + key);
      extents[i] = {v.radius, v.bottom, v.top};
      // Store one area-filtered layer per height for clipmap cells wider
      // than the crown. Small cells query the full 3D field.
      std::array<std::array<float, 3>, 32> layers{};
      for (int b = 0; b < directorySize; ++b) {
        uint32_t off = v.words[b];
        if (!off)
          continue;
        if (off < directorySize || off > v.words.size() - brickWords)
          throw std::runtime_error("Invalid brick offset");
        for (int j = 0; j < 64; ++j) {
          uint32_t medium = v.words[off + 66 + j / 2] >> (16 * (j % 2));
          float opacity = float(medium & 255) / 255,
                leaf = float((medium >> 8) & 15) / 15;
          auto &layer = layers[4 * (b / 8 % 8) + j / 4 % 4];
          layer[0] += opacity * leaf / 1024;
          layer[1] += opacity * (1 - leaf) / 1024;
          layer[2] +=
              opacity * float((v.words[off + 2 + j] >> 5) & 63) / (1024 * 63);
        }
      }
      // C2 stores extinction per metre. Conserve its integrated leaf/wood
      // budgets when converting surface coverage to a volumetric medium.
      // These integrals are independent of the spatial distribution.
      float r = i == 1 ? .54f : .40f;
      float sliceVolume = 4 * v.radius * v.radius * (v.top - v.bottom) / 32;
      float leafMass = 0, woodMass = 0;
      for (auto layer : layers) {
        leafMass += layer[0] * sliceVolume;
        woodMass += layer[1] * sliceVolume;
      }
      densityScale[i] = {float(8 * pi / 15) * .32f * r * r /
                             std::max(leafMass, 1e-8f),
                         float(.3 * pi) * .65f * .12f * .12f * r * r /
                             std::max(woodMass, 1e-8f),
                         0};
      for (auto layer : layers) {
        float density = layer[0] + layer[1];
        unsigned tint =
            uint32_t(std::round(255 * layer[2] / std::max(1e-9f, density)));
        data.push_back(uint32_t(std::round(4095 * layer[0])) |
                       (uint32_t(std::round(4095 * layer[1])) << 12) |
                       (tint << 24));
      }
      bases[i] = int(data.size());
      data.insert(data.end(), v.words.begin(), v.words.end());
      if (std::getenv("OUTCROP_CANOPY_PROFILE"))
        std::fprintf(stderr, "species %d crown %zu bytes\n", seeds[i],
                     (v.words.size() + 32) * 4);
    }
    glCreateBuffers(1, &storage);
    glNamedBufferStorage(storage, GLsizeiptr(data.size() * 4), data.data(), 0);
  }
  Species(const Species &) = delete;
  ~Species() { glDeleteBuffers(1, &storage); }
  void bind(Program &p) const {
    p.set("useCrownBricks", 1);
    p.set("debugCrowns", int(hiz::flag("OUTCROP_C6_DEBUG")));
    glUniform3iv(p.loc("crownBase"), 1, bases.data());
    p.set("crownDensityScale[0]", densityScale.data(), 3);
    p.set("crownExtent[0]", extents.data(), 3);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 11, storage);
  }
};
} // namespace planet::crown
