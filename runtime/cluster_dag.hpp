#pragma once
#include "common.hpp"
#include <cstdint>

namespace planet::cluster {
struct Group {
  V3 center;
  float radius;
  float error;
  uint32_t depth, pad[2];
};
struct Node {
  V3 center;
  float radius;
  V3 coneAxis;
  float coneCutoff;
  uint32_t first, count, group;
  int32_t refined;
};
static_assert(sizeof(Group) == 32 && sizeof(Node) == 48);
struct Dag {
  std::vector<Group> groups;
  std::vector<Node> nodes;
  std::vector<uint32_t> indices;
};

// GPU std430 descriptor for a single <=64-vertex, <=128-triangle meshlet
// consumed by both GL_EXT_mesh_shader and GL_NV_mesh_shader Task+Mesh passes.
struct MeshletDesc {
  V3 center;
  float radius;
  V3 coneAxis;
  float coneCutoff;
  uint32_t vertexOffset;
  uint32_t vertexCount;
  uint32_t triangleOffset;
  uint32_t triangleCount;
};
static_assert(sizeof(MeshletDesc) == 48);

struct MeshletData {
  std::vector<MeshletDesc> meshlets;
  std::vector<uint32_t> firstIndices;
  std::vector<uint32_t> vertices;
  std::vector<uint32_t> packedTriangles;
  std::vector<uint32_t> flatIndices;
};

// Partition an indexed triangle range into spatially coherent <=64-vertex,
// <=128-triangle meshlets with bounding spheres and normal cones.
MeshletData buildMeshlets(const float *positions, size_t vertexCount,
                          size_t positionStride, const uint32_t *indices,
                          size_t indexCount);

// One indexed material range. External edges stay fixed, including splits at
// UV and material seams. Generated indices still address the source VBO.
Dag cook(const std::vector<V3> &positions, const uint32_t *indices,
         size_t count);
} // namespace planet::cluster
