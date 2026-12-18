#pragma once
#include "cluster_dag.hpp"
#include "planet_hiz.hpp"

namespace planet::cluster {
inline const std::string selector =
    "#version 460 core\n" + hiz::testGLSL + R"GLSL(
layout(local_size_x=64) in;
struct Group { vec4 sphere; float error; uint depth, pad0, pad1; };
struct Node { vec4 sphere, cone; uint first, count, group; int refined; };
struct Draw { uint count, instances, first, baseVertex, baseInstance; };
layout(std430,binding=0) readonly buffer Groups { Group groups[]; };
layout(std430,binding=1) readonly buffer Nodes { Node nodes[]; };
layout(std430,binding=2) buffer Commands { Draw draws[]; };
uniform mat4 model, vp;
uniform float focal, target, nearPlane, boundScale, mirror;
uniform vec3 eyeObject;
uniform int total;
uniform bool singleSided, predict, confirm;
float pixels(Group g) {
  vec3 center=(model*vec4(g.sphere.xyz,1)).xyz;
  float z=(vp*vec4(center,1)).w;
  return g.error*boundScale*focal/max(nearPlane,z-boundScale*g.sphere.w);
}
bool outside(vec4 c, float radius) {
  mat4 rows=transpose(vp);
  for(int i=0;i<2;++i)
    for(int sign_=-1;sign_<=1;sign_+=2)
      if(c.w+float(sign_)*c[i] < -radius*length(rows[3].xyz+float(sign_)*rows[i].xyz))
        return true;
  return c.w+radius<nearPlane;
}
void main(){
  uint i=gl_GlobalInvocationID.x;
  if(i>=uint(total)) return;
  Node n=nodes[i];
  vec3 c=(model*vec4(n.sphere.xyz,1)).xyz;
  float r=n.sphere.w*boundScale;
  if(confirm){
    if(draws[i].instances==2u) draws[i].instances=uint(!hizOccluded(c,r,true));
    return;
  }
  uint deferred=0u;
  bool keep=(n.refined<0 || pixels(groups[n.refined])<=target) && pixels(groups[n.group])>target;
  if(keep){
    keep=!outside(vp*vec4(c,1),r);
    // Evaluate the cone in object space, including perspective divergence
    // across the sphere. Reflections reverse triangle winding.
    if(keep && singleSided && n.cone.w<1.){
      vec3 ray=n.sphere.xyz-eyeObject;
      float facing=mirror*dot(ray,n.cone.xyz);
      if(facing>n.cone.w*length(ray)+n.sphere.w) keep=false;
    }
    if(keep && hizValid && hizOccluded(c,r,!predict)){
      keep=false;
      deferred=predict?2u:0u;
    }
  }
  draws[i]=Draw(n.count,uint(keep)+deferred,n.first,0u,0u);
}
)GLSL";

class GpuDag {
  GLuint buffers[4]{};
  GLuint meshletBuffers[3]{};
  bool meshletsValid = false;
  GLsizei count;
  std::vector<uint32_t> firstIndices;

public:
  explicit GpuDag(const Dag &dag) : count(GLsizei(dag.nodes.size())) {
    firstIndices.reserve(dag.nodes.size());
    for (const auto &n : dag.nodes)
      firstIndices.push_back(n.first);
    glCreateBuffers(4, buffers);
    auto upload = [](GLuint buf, const auto &data) {
      glNamedBufferData(buf, GLsizeiptr(data.size() * sizeof(data[0])),
                        data.data(), GL_STATIC_DRAW);
    };
    upload(buffers[0], dag.groups);
    upload(buffers[1], dag.nodes);
    upload(buffers[3], dag.indices);
    glNamedBufferData(buffers[2], GLsizeiptr(count) * 20, nullptr,
                      GL_DYNAMIC_COPY);

    // Build compact <=64-vertex / <=128-triangle meshlet tables directly from
    // DAG nodes so GL_EXT_mesh_shader / GL_NV_mesh_shader can rasterize C6 cuts
    // with bit-identical clusterSlot/triId encoding.
    std::vector<MeshletDesc> descs;
    std::vector<uint32_t> mVerts;
    std::vector<uint32_t> mTris;
    descs.reserve(dag.nodes.size());
    mVerts.reserve(dag.nodes.size() * 48u);
    mTris.reserve(dag.indices.size() / 3u);
    bool allFit = !dag.nodes.empty();
    for (const auto &n : dag.nodes) {
      uint32_t triCount = n.count / 3u;
      if (triCount > 128u || n.first + n.count > dag.indices.size()) {
        allFit = false;
        break;
      }
      uint32_t localVerts[64];
      uint32_t localCount = 0u;
      uint32_t vOff = uint32_t(mVerts.size());
      uint32_t tOff = uint32_t(mTris.size());
      auto mapVertex = [&](uint32_t globalIdx) -> uint32_t {
        for (uint32_t k = 0; k < localCount; ++k)
          if (localVerts[k] == globalIdx)
            return k;
        if (localCount >= 64u)
          return 0xFFFFFFFFu;
        localVerts[localCount] = globalIdx;
        return localCount++;
      };
      for (uint32_t t = 0; t < triCount; ++t) {
        uint32_t a = mapVertex(dag.indices[n.first + t * 3u + 0u]);
        uint32_t b = mapVertex(dag.indices[n.first + t * 3u + 1u]);
        uint32_t c = mapVertex(dag.indices[n.first + t * 3u + 2u]);
        if ((a | b | c) == 0xFFFFFFFFu) {
          allFit = false;
          break;
        }
        mTris.push_back((a & 0xFFu) | ((b & 0xFFu) << 8u) |
                        ((c & 0xFFu) << 16u));
      }
      if (!allFit)
        break;
      mVerts.insert(mVerts.end(), localVerts, localVerts + localCount);
      descs.push_back({n.center, n.radius, n.coneAxis, n.coneCutoff, vOff,
                       localCount, tOff, triCount});
    }
    if (allFit && !descs.empty()) {
      glCreateBuffers(3, meshletBuffers);
      upload(meshletBuffers[0], descs);
      upload(meshletBuffers[1], mVerts);
      upload(meshletBuffers[2], mTris);
      meshletsValid = true;
    }
  }
  GpuDag(const GpuDag &) = delete;
  ~GpuDag() {
    glDeleteBuffers(4, buffers);
    if (meshletBuffers[0])
      glDeleteBuffers(3, meshletBuffers);
  }

  GLuint indicesId() const { return buffers[3]; }
  GLuint commandsId() const { return buffers[2]; }
  GLuint meshletDescId() const { return meshletBuffers[0]; }
  GLuint meshletVertId() const { return meshletBuffers[1]; }
  GLuint meshletTriId() const { return meshletBuffers[2]; }
  bool hasMeshlets() const { return meshletsValid; }
  GLsizei nodeCount() const { return count; }
  const std::vector<uint32_t> &nodeFirstIndices() const { return firstIndices; }

  void select(Program &cut, const RenderFrame &frame, const Matrix &model,
              GLuint sceneDepth, float focal, bool singleSided,
              float target = 1.f,
              const hiz::Pyramid *history = nullptr) const {
    cut.use();
    Matrix vp = hiz::viewProj(frame);
    cut.set("model", model);
    cut.set("vp", vp);
    cut.set("focal", focal);
    cut.set("nearPlane", frame.nearZ);
    cut.set("target", target);
    cut.set("singleSided", int(singleSided));
    // Gershgorin bound on the largest eigenvalue of A^T A. Exact for
    // rotated uniform scale and conservative for sheared or nonuniform parts.
    std::array<V3, 3> axis{};
    for (int k = 0; k < 3; ++k)
      axis[k] = {model.e[4 * k], model.e[4 * k + 1], model.e[4 * k + 2]};
    float scale2 = 0;
    for (auto a : axis)
      scale2 = std::max(scale2, std::abs(dot(a, axis[0])) +
                                    std::abs(dot(a, axis[1])) +
                                    std::abs(dot(a, axis[2])));
    cut.set("boundScale", std::sqrt(scale2));
    // The eye sits at the render origin. Solve model * eyeObject = 0 once per
    // draw (Cramer's rule) instead of inverting the matrix in every thread.
    V3 shift{-model.e[12], -model.e[13], -model.e[14]};
    float det = dot(axis[0], cross(axis[1], axis[2]));
    V3 eyeObject{};
    if (det != 0.f)
      eyeObject = V3{dot(shift, cross(axis[1], axis[2])),
                     dot(axis[0], cross(shift, axis[2])),
                     dot(axis[0], cross(axis[1], shift))} *
                  (1.f / det);
    cut.set("eyeObject", eyeObject);
    cut.set("mirror", det > 0.f ? 1.f : det < 0.f ? -1.f : 0.f);
    cut.set("total", count);
    cut.set("hizValid", int(sceneDepth && frame.reversedZ));
    bool predict = sceneDepth && frame.reversedZ && history && history->ready();
    cut.set("predict", int(predict));
    cut.set("confirm", 0);
    if (predict)
      history->bind(cut, frame);
    else if (sceneDepth && frame.reversedZ)
      hiz::Pyramid::bindCamera(cut, sceneDepth, vp, {}, frame.nearZ);
    for (int i = 0; i < 3; ++i)
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, i, buffers[i]);
    glDispatchCompute((count + 63) / 64, 1, 1);
    if (predict) {
      // A moving eye may reveal last frame's hidden cluster. Confirm against
      // the current opaque depth before submitting any indirect command.
      glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
      cut.set("confirm", 1);
      hiz::Pyramid::bindCamera(cut, sceneDepth, vp, {}, frame.nearZ);
      glDispatchCompute((count + 63) / 64, 1, 1);
    }
    glMemoryBarrier(GL_COMMAND_BARRIER_BIT);
  }

  void draw(Program &cut, Program &shade, const RenderFrame &frame,
            const Matrix &model, GLuint vao, GLuint originalElements,
            GLuint sceneDepth, float focal, bool singleSided,
            float target = 1.f, const hiz::Pyramid *history = nullptr) const {
    select(cut, frame, model, sceneDepth, focal, singleSided, target, history);
    shade.use();
    glVertexArrayElementBuffer(vao, buffers[3]);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, buffers[2]);
    glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_INT, nullptr, count,
                                0);
    glVertexArrayElementBuffer(vao, originalElements);
  }
};
} // namespace planet::cluster
