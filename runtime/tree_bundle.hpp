#pragma once
#include "common.hpp"
#include <cstdint>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>

// RVBASE01, little endian. All three LODs share the renderer's vertex layout
// and use local 16-bit indices. Vertices stay in each host's seated world
// frame.
namespace tree_bundle {
struct Draw {
  int firstVertex = 0, count = 0;
  size_t firstIndex = 0;
};
struct Site {
  int host;
  V3 low, high;
  std::array<Draw, 3> levels;
  int level = -1;
  bool wholeTree = false;
  int blendFine = -1, blendFrames = 0;
  float fineCoverage = 1;
  std::array<int, 3> frames{};
  void select(V3 eye, float focalPixels, int overrideLevel) {
    V3 delta = {eye.x - std::clamp(eye.x, low.x, high.x),
                eye.y - std::clamp(eye.y, low.y, high.y),
                eye.z - std::clamp(eye.z, low.z, high.z)};
    float density = focalPixels / std::sqrt(std::max(.01f, dot(delta, delta)));
    blendFine = -1;
    if (overrideLevel >= 0) {
      level = overrideLevel;
    } else if (wholeTree) {
      // The nearest metre of a crown may still fill the screen. Blend the
      // actual indexed meshes while its projected density crosses each band.
      level = density > 58.f ? 0 : density > 11.f ? 1 : 2;
      if (density > 50.f && density < 66.f) {
        blendFine = 0;
        fineCoverage = (density - 50.f) / 16.f;
      } else if (density > 9.f && density < 13.f) {
        blendFine = 1;
        fineCoverage = (density - 9.f) / 4.f;
      }
      blendFrames += blendFine >= 0;
    } else {
      float near = level == 0 ? 74.f : 84.f;
      float far = level == 2 ? 32.f : 28.f;
      level = density > near ? 0 : density > far ? 1 : 2;
    }
    ++frames[level];
  }
  bool visible(const Matrix &vp) const { return visibleBox(vp, low, high); }
};

struct Bundle {
  std::vector<Site> sites;
  std::map<int, int> sectors;
  std::array<std::string, 4> materials{"willow.ktx", "wood.ktx", "moss.png",
                                       "moss_normal.png"};
  std::vector<Vertex> vertices;
  std::vector<uint16_t> indices;

  void load(const std::filesystem::path &path, int hosts, int maxSector) {
    if (!std::filesystem::exists(path))
      return; // Existing asset directories retain the original generated hero.
    std::ifstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    auto read = [&](auto &value) {
      file.read(reinterpret_cast<char *>(&value), sizeof(value));
    };
    auto require = [&](bool ok) {
      if (!ok)
        throw std::runtime_error("Invalid tree bundle: " + path.string());
    };
    char magic[8];
    uint32_t count;
    read(magic);
    read(count);
    require(std::string(magic, 8) == "RVBASE01" &&
            count <= unsigned(hosts + 1));
    for (auto &material : materials) {
      std::array<char, 64> name;
      read(name);
      require(name[0] && name.back() == 0);
      material = name.data();
      require(std::filesystem::path(material).filename() == material &&
              material != "." && material != "..");
    }
    static_assert(sizeof(Vertex) == 36 && sizeof(V3) == 12 && sizeof(int) == 4);
    for (uint32_t i = 0; i < count; ++i) {
      Site site{};
      int sector;
      read(site.host);
      read(sector);
      read(site.low);
      read(site.high);
      require(site.host >= -1 && site.host < hosts && sector >= 0 &&
              sector <= maxSector);
      require(sectors.emplace(site.host, sector).second);
      require(std::isfinite(site.high.x - site.low.x) &&
              std::isfinite(site.high.y - site.low.y) &&
              std::isfinite(site.high.z - site.low.z) &&
              site.low.x <= site.high.x && site.low.y <= site.high.y &&
              site.low.z <= site.high.z);
      for (auto &draw : site.levels) {
        uint32_t nv, ni;
        read(nv);
        read(ni);
        require(nv > 0 && nv <= 65536 && ni > 0 && ni <= 3000000 &&
                ni % 3 == 0);
        draw = {int(vertices.size()), int(ni), indices.size()};
        vertices.resize(vertices.size() + nv);
        indices.resize(indices.size() + ni);
        file.read(reinterpret_cast<char *>(vertices.data() + draw.firstVertex),
                  nv * sizeof(Vertex));
        file.read(reinterpret_cast<char *>(indices.data() + draw.firstIndex),
                  ni * sizeof(uint16_t));
        require(*std::max_element(indices.begin() + draw.firstIndex,
                                  indices.end()) < nv);
      }
      sites.push_back(site);
    }
    require(file.peek() == EOF);
  }
  void appendLightingMesh(std::vector<Vertex> &out) const {
    for (const auto &site : sites) {
      auto &draw = site.levels[1];
      for (int i = 0; i < draw.count; ++i)
        out.push_back(
            vertices[draw.firstVertex + indices[draw.firstIndex + i]]);
    }
  }
};
} // namespace tree_bundle
