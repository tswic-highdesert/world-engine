#pragma once
#include "cluster_dag.hpp"
#include <fstream>
#include <limits>

namespace planet::cluster {
// The source signature includes positions as well as the material's index
// range. Re-cooked assets cannot accidentally consume stale hierarchy pages.
inline uint64_t signature(const std::vector<V3> &positions,
                          const uint32_t *indices, size_t count) {
  uint64_t h = 14695981039346656037ull;
  auto hash = [&](const void *ptr, size_t bytes) {
    auto p = static_cast<const unsigned char *>(ptr);
    for (size_t i = 0; i < bytes; ++i)
      h = (h ^ p[i]) * 1099511628211ull;
  };
  hash(positions.data(), positions.size() * sizeof(V3));
  hash(indices, count * sizeof(uint32_t));
  return h;
}
inline std::filesystem::path pagePath(const std::filesystem::path &dir,
                                      uint64_t key) {
  return dir / (std::to_string(key) + ".c6dag");
}
inline void writeDag(const std::filesystem::path &file, const Dag &dag,
                     uint64_t key) {
  std::ofstream out(file, std::ios::binary);
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.write("C6DAG001", 8);
  out.write(reinterpret_cast<const char *>(&key), 8);
  uint32_t counts[] = {uint32_t(dag.groups.size()), uint32_t(dag.nodes.size()),
                       uint32_t(dag.indices.size())};
  out.write(reinterpret_cast<const char *>(counts), sizeof(counts));
  auto write = [&](const auto &v) {
    out.write(reinterpret_cast<const char *>(v.data()),
              v.size() * sizeof(v[0]));
  };
  write(dag.groups);
  write(dag.nodes);
  write(dag.indices);
}
inline Dag readDag(const std::filesystem::path &file, uint64_t key,
                   size_t vertices) {
  std::ifstream in(file, std::ios::binary | std::ios::ate);
  if (!in)
    return {};
  uint64_t bytes = uint64_t(in.tellg());
  in.seekg(0);
  char tag[8];
  uint64_t stored;
  uint32_t n[3];
  in.read(tag, 8);
  in.read(reinterpret_cast<char *>(&stored), 8);
  in.read(reinterpret_cast<char *>(n), sizeof(n));
  if (!in || std::string_view(tag, 8) != "C6DAG001" || stored != key || !n[0] ||
      !n[1] ||
      bytes != 28ull + uint64_t(n[0]) * sizeof(Group) +
                   uint64_t(n[1]) * sizeof(Node) + uint64_t(n[2]) * 4)
    return {};
  Dag dag;
  auto read = [&](auto &v, unsigned size) {
    v.resize(size);
    in.read(reinterpret_cast<char *>(v.data()), v.size() * sizeof(v[0]));
  };
  read(dag.groups, n[0]);
  read(dag.nodes, n[1]);
  read(dag.indices, n[2]);
  if (!in)
    return {};
  for (const auto &node : dag.nodes)
    if (node.group >= n[0] || node.refined < -1 ||
        node.refined >= int64_t(node.group) || !node.count ||
        node.count > 384 || node.count % 3 ||
        uint64_t(node.first) + node.count > n[2])
      return {};
  for (auto index : dag.indices)
    if (index >= vertices)
      return {};
  return dag;
}
} // namespace planet::cluster
