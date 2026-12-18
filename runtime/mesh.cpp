#include "common.hpp"
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;
namespace {
int materialIndex(const std::string &name) {
  if (name == "rock")
    return 0;
  if (name == "stem")
    return 1;
  if (name == "blade")
    return 2;
  if (name == "leaf_upper")
    return 52;
  if (name == "leaf_lower")
    return 53;
  if (name == "leaf_rim")
    return 54;
  throw std::runtime_error("Unknown OBJ material: " + name);
}
} // namespace
Mesh loadObj(const fs::path &path) {
  std::ifstream stream(path);
  if (!stream)
    throw std::runtime_error("Cannot open mesh: " + path.string());
  std::vector<V3> positions, normals;
  std::vector<std::array<float, 3>> uv;
  Mesh mesh;
  std::string line;
  int material = 0;
  for (int k = 0; k < 3; k++)
    mesh.albedo[k] =
        path.parent_path() /
        (std::array<std::string, 3>{"rock.png", "stem.png", "blade.png"}[k]);
  while (std::getline(stream, line)) {
    std::istringstream s(line);
    std::string key;
    s >> key;
    if (key == "v" || key == "vn") {
      V3 p;
      if (!(s >> p.x >> p.y >> p.z))
        throw std::runtime_error("Malformed OBJ vector");
      (key == "v" ? positions : normals).push_back(p);
    } else if (key == "vt") {
      std::array<float, 3> t{};
      if (!(s >> t[0] >> t[1]))
        throw std::runtime_error("Malformed OBJ uv");
      s >> t[2];  // Optional Wavefront W stores wind weight on scanned leaves.
      uv.push_back(t);
    } else if (key == "usemtl") {
      std::string name;
      s >> name;
      material = materialIndex(name);
    } else if (key == "mtllib") {
      std::string file;
      std::getline(s >> std::ws, file);
      auto mtlPath = path.parent_path() / file;
      std::ifstream mtl(mtlPath);
      if (!mtl)
        throw std::runtime_error("Cannot open material library: " +
                                 mtlPath.string());
      std::string row;
      int id = 0;
      while (std::getline(mtl, row)) {
        std::istringstream m(row);
        std::string k, name;
        m >> k;
        if (k == "newmtl") {
          m >> name;
          id = materialIndex(name);
        } else if (k == "map_Kd") {
          std::getline(m >> std::ws, name);
          mesh.albedo[id >= 52 ? 2 : id] = mtlPath.parent_path() / name;
        }
      }
    } else if (key == "f") {
      std::string token;
      int count = 0;
      while (s >> token) {
        if (token[0] == '#')
          break;
        std::istringstream i(token);
        int vi, ti, ni;
        char a, b;
        if (!(i >> vi >> a >> ti >> b >> ni) || a != '/' || b != '/' ||
            vi < 1 || ti < 1 || ni < 1)
          throw std::runtime_error("Expected triangle v/vt/vn indices: " +
                                   token);
        auto t = uv.at(ti - 1);
        // Keep the existing vertex layout. The vertex shader decodes this
        // per-corner weight before interpolation, including in the shadow pass.
        float kind = float(material);
        if (material >= 52)
          kind += .25f * std::clamp(t[2], 0.f, 1.f);
        mesh.vertices.push_back({positions.at(vi - 1), normals.at(ni - 1), t[0],
                                 t[1], kind});
        ++count;
      }
      if (count != 3)
        throw std::runtime_error("OBJ faces must be triangulated");
    }
  }
  if (mesh.vertices.empty())
    throw std::runtime_error("Empty mesh: " + path.string());
  return mesh;
}
