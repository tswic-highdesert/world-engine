#include "cluster_dag.hpp"
#include "meshoptimizer.h"
#define CLUSTERLOD_IMPLEMENTATION
#include "clusterlod.h"
#include <stdexcept>
#include <unordered_map>

namespace planet::cluster {
namespace {
// Skilling's axes-to-transpose transform, followed by bit interleaving.
// Sorting within each depth keeps sibling surface patches close on disk.
uint32_t hilbert(std::array<uint32_t, 3> p) {
  for (uint32_t bit = 512; bit > 1; bit >>= 1) {
    uint32_t low = bit - 1;
    for (int k = 0; k < 3; ++k) {
      if (p[k] & bit)
        p[0] ^= low;
      else {
        uint32_t swap = (p[0] ^ p[k]) & low;
        p[0] ^= swap;
        p[k] ^= swap;
      }
    }
  }
  p[1] ^= p[0];
  p[2] ^= p[1];
  uint32_t mask = 0, value = 0;
  for (uint32_t bit = 512; bit > 1; bit >>= 1)
    if (p[2] & bit)
      mask ^= bit - 1;
  for (uint32_t bit = 512; bit; bit >>= 1)
    for (auto axis : p)
      value = (value << 1) | uint32_t(bool((axis ^ mask) & bit));
  return value;
}
void orderPages(Dag &dag) {
  if (dag.nodes.size() < 2)
    return;
  V3 lo = dag.nodes.front().center, hi = lo;
  for (const Node &n : dag.nodes) {
    V3 c = n.center;
    lo = {std::min(lo.x, c.x), std::min(lo.y, c.y), std::min(lo.z, c.z)};
    hi = {std::max(hi.x, c.x), std::max(hi.y, c.y), std::max(hi.z, c.z)};
  }
  auto extent = hi - lo;
  float scale = 1023.f / std::max({extent.x, extent.y, extent.z, 1e-20f});
  std::vector<std::pair<uint64_t, size_t>> order;
  for (size_t i = 0; i < dag.nodes.size(); ++i) {
    const auto &n = dag.nodes[i];
    auto c = (n.center - lo) * scale;
    uint32_t key = hilbert({uint32_t(c.x), uint32_t(c.y), uint32_t(c.z)});
    order.emplace_back((uint64_t(dag.groups[n.group].depth) << 32) | key, i);
  }
  std::sort(order.begin(), order.end());
  std::vector<Node> nodes;
  nodes.reserve(order.size());
  std::vector<uint32_t> indices;
  indices.reserve(dag.indices.size());
  for (auto item : order) {
    auto n = dag.nodes[item.second];
    auto start = dag.indices.begin() + n.first;
    n.first = uint32_t(indices.size());
    indices.insert(indices.end(), start, start + n.count);
    nodes.push_back(n);
  }
  dag.nodes.swap(nodes);
  dag.indices.swap(indices);
}
} // namespace

Dag cook(const std::vector<V3> &positions, const uint32_t *indices,
         size_t count) {
  Dag result;
  if (!count)
    return result;
  if (count % 3 || !indices || count > UINT32_MAX || positions.empty() ||
      positions.size() > UINT32_MAX)
    throw std::invalid_argument("Invalid indexed triangle range");
  std::unordered_map<uint64_t, unsigned> edges;
  for (size_t i = 0; i < count; i += 3) {
    for (int k = 0; k < 3; ++k) {
      uint32_t a = indices[i + k], b = indices[i + (k + 1) % 3];
      if (a >= positions.size())
        throw std::out_of_range("Cluster vertex index");
      if (b < a)
        std::swap(a, b);
      ++edges[(uint64_t(a) << 32) | b];
    }
  }
  std::vector<unsigned char> locks(positions.size());
  for (auto [edge, uses] : edges) {
    if (uses != 2)
      locks[edge >> 32] = locks[uint32_t(edge)] = 1;
  }
  auto cfg = clodDefaultConfig(128);
  cfg.max_vertices = 64;
  cfg.partition_size = 8;
  cfg.simplify_permissive = cfg.simplify_fallback_sloppy = false;
  cfg.simplify_error_merge_additive = 1;
  clodMesh mesh{};
  mesh.indices = indices;
  mesh.index_count = count;
  mesh.vertex_count = positions.size();
  mesh.vertex_positions = &positions.front().x;
  mesh.vertex_positions_stride = sizeof(V3);
  mesh.vertex_lock = locks.data();
  clodBuild(
      cfg, mesh, [&](clodGroup group, const clodCluster *clusters, size_t n) {
        const int id = int(result.groups.size());
        const auto &b = group.simplified;
        Group parent{{b.center[0], b.center[1], b.center[2]},
                     b.radius,
                     b.error,
                     uint32_t(group.depth),
                     {}};
        float childError = 0;
        for (size_t i = 0; i < n; ++i) {
          const auto &c = clusters[i];
          if (c.refined >= 0) {
            const Group &child = result.groups[c.refined];
            childError = std::max(childError, child.error);
            V3 d = child.center - parent.center;
            parent.radius =
                std::max(parent.radius, std::sqrt(dot(d, d)) + child.radius);
          }
          auto bounds = meshopt_computeClusterBounds(
              c.indices, c.index_count, mesh.vertex_positions, positions.size(),
              sizeof(V3));
          result.nodes.push_back(
              {{bounds.center[0], bounds.center[1], bounds.center[2]},
               bounds.radius,
               {bounds.cone_axis[0], bounds.cone_axis[1], bounds.cone_axis[2]},
               bounds.cone_cutoff,
               uint32_t(result.indices.size()),
               uint32_t(c.index_count),
               uint32_t(id),
               c.refined});
          result.indices.insert(result.indices.end(), c.indices,
                                c.indices + c.index_count);
        }
        // Exact planar reductions can return zero at several levels. Give each
        // group a strictly increasing error even in that case.
        parent.error = std::max(
            parent.error, childError + std::max(1e-8f, childError * 1e-6f));
        result.groups.push_back(parent);
        return id;
      });
  orderPages(result);
  return result;
}

MeshletData buildMeshlets(const float *positions, size_t vertexCount,
                          size_t positionStride, const uint32_t *indices,
                          size_t indexCount) {
  MeshletData out;
  if (!indexCount || !indices || !positions || !vertexCount)
    return out;
  if (indexCount % 3u != 0u)
    throw std::invalid_argument("Meshlet index count must be a multiple of 3");

  constexpr size_t kMaxVerts = 64u;
  constexpr size_t kMaxTris = 128u;
  constexpr float kConeWeight = 0.25f;

  size_t maxMeshlets =
      meshopt_buildMeshletsBound(indexCount, kMaxVerts, kMaxTris);
  std::vector<meshopt_Meshlet> rawMeshlets(maxMeshlets);
  std::vector<unsigned int> rawVertices(maxMeshlets * kMaxVerts);
  std::vector<unsigned char> rawTriangles(maxMeshlets * kMaxTris * 3u);

  size_t count = meshopt_buildMeshlets(
      rawMeshlets.data(), rawVertices.data(), rawTriangles.data(), indices,
      indexCount, positions, vertexCount, positionStride, kMaxVerts, kMaxTris,
      kConeWeight);
  rawMeshlets.resize(count);

  out.meshlets.reserve(count);
  out.firstIndices.reserve(count);
  out.flatIndices.reserve(indexCount);
  out.packedTriangles.reserve(indexCount / 3u);

  for (size_t i = 0; i < count; ++i) {
    const auto &m = rawMeshlets[i];
    const unsigned int *mVerts = rawVertices.data() + m.vertex_offset;
    const unsigned char *mTris = rawTriangles.data() + m.triangle_offset;
    meshopt_Bounds bounds = meshopt_computeMeshletBounds(
        mVerts, mTris, m.triangle_count, positions, vertexCount, positionStride);

    MeshletDesc desc{};
    desc.center = {bounds.center[0], bounds.center[1], bounds.center[2]};
    desc.radius = bounds.radius;
    desc.coneAxis = {bounds.cone_axis[0], bounds.cone_axis[1],
                     bounds.cone_axis[2]};
    desc.coneCutoff = bounds.cone_cutoff;
    desc.vertexOffset = uint32_t(out.vertices.size());
    desc.vertexCount = uint32_t(m.vertex_count);
    desc.triangleOffset = uint32_t(out.packedTriangles.size());
    desc.triangleCount = uint32_t(m.triangle_count);

    out.firstIndices.push_back(uint32_t(out.flatIndices.size()));
    out.vertices.insert(out.vertices.end(), mVerts, mVerts + m.vertex_count);
    for (uint32_t t = 0; t < m.triangle_count; ++t) {
      uint32_t a = mTris[t * 3u + 0u];
      uint32_t b = mTris[t * 3u + 1u];
      uint32_t c = mTris[t * 3u + 2u];
      out.packedTriangles.push_back((a & 0xFFu) | ((b & 0xFFu) << 8u) |
                                    ((c & 0xFFu) << 16u));
      out.flatIndices.push_back(mVerts[a]);
      out.flatIndices.push_back(mVerts[b]);
      out.flatIndices.push_back(mVerts[c]);
    }
    out.meshlets.push_back(desc);
  }
  return out;
}
} // namespace planet::cluster
