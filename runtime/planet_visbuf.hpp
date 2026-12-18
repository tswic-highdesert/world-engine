#pragma once
// Virtual Mesh Pipeline Stage 3: Hardware R32UI Visibility Buffer + 8x8 Tile
// Classification + Compute Material Resolve.
//
// Rigid opaque cluster meshes (both C6 128-triangle cluster DAGs and chunked
// 128-triangle rigid LOD submeshes) rasterize compact 32-bit visibility IDs
// ((clusterSlot + 1) << 7 | triId) into a full-resolution GL_R32UI target
// sharing the reversed-Z hardware depth buffer, eliminating fragment shading
// overdraw. An 8x8 tile classification compute pass compacts occupied tiles per
// material batch into indirect compute dispatches, and an 8x8 compute resolve
// pass reconstructs exact perspective-correct barycentrics and analytic
// screen-space partial derivatives (dUV/dx, dUV/dy, dRel/dx, dRel/dy) directly
// from vertex/index SSBOs, shading each visible pixel once and writing exact
// linear HDR radiance plus thin G-buffer albedo/roughness and octahedral world
// normals consumed by planet_gtao.hpp (GTAO + SSILVB + SSGI).

#include "cluster_draw.hpp"
#include "gpu_profiler.hpp"
#include "material_texture.hpp"
#include "pbr_asset.hpp"
#include "planet_frame.hpp"
#include "planet_gbuffer.hpp"
#include "planet_hiz.hpp"
#include "planet_surface_shaders.hpp"
#include <SDL3/SDL.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace planet::visbuf {

// Active Virtual Mesh Pipeline rasterization backend.
enum class Backend { ComputeMDI, MeshShader };
enum class MeshShaderPref { Off, Auto };
enum class MeshShaderApi { None, Ext, Nv };

inline const char *backendName(Backend b) noexcept {
  return b == Backend::MeshShader ? "MeshShader" : "ComputeMDI";
}

inline const char *meshShaderApiName(MeshShaderApi api) noexcept {
  switch (api) {
  case MeshShaderApi::Ext:
    return "GL_EXT_mesh_shader";
  case MeshShaderApi::Nv:
    return "GL_NV_mesh_shader";
  default:
    return "None";
  }
}

inline MeshShaderPref meshShaderPrefFromEnv() {
  const char *v = std::getenv("OUTCROP_MESH_SHADER");
  if (!v)
    return MeshShaderPref::Off;
  std::string_view sv(v);
  if (sv == "1" || sv == "on" || sv == "ON" || sv == "auto" || sv == "AUTO" ||
      sv == "true" || sv == "TRUE")
    return MeshShaderPref::Auto;
  return MeshShaderPref::Off;
}

struct DrawMeshTasksIndirectCommandEXT {
  GLuint numGroupsX;
  GLuint numGroupsY;
  GLuint numGroupsZ;
};
static_assert(sizeof(DrawMeshTasksIndirectCommandEXT) == 12);

struct DrawMeshTasksIndirectCommandNV {
  GLuint count;
  GLuint first;
};
static_assert(sizeof(DrawMeshTasksIndirectCommandNV) == 8);

struct MeshShaderCaps {
  MeshShaderApi api = MeshShaderApi::None;
  bool hasExt = false;
  bool hasNv = false;
  PFNGLDRAWMESHTASKSEXTPROC drawMeshTasksEXT = nullptr;
  PFNGLDRAWMESHTASKSINDIRECTEXTPROC drawMeshTasksIndirectEXT = nullptr;
  PFNGLDRAWMESHTASKSNVPROC drawMeshTasksNV = nullptr;
  PFNGLDRAWMESHTASKSINDIRECTNVPROC drawMeshTasksIndirectNV = nullptr;
  GLint maxOutputVertices = 0;
  GLint maxOutputPrimitives = 0;
  GLint maxTaskWorkGroupSizeX = 0;
  GLint maxMeshWorkGroupSizeX = 0;
  GLint maxTaskTextureUnits = 0;

  bool supported() const noexcept { return api != MeshShaderApi::None; }
  const char *apiName() const noexcept { return meshShaderApiName(api); }

  GLenum taskShaderStage() const noexcept {
    return api == MeshShaderApi::Ext ? GL_TASK_SHADER_EXT : GL_TASK_SHADER_NV;
  }
  GLenum meshShaderStage() const noexcept {
    return api == MeshShaderApi::Ext ? GL_MESH_SHADER_EXT : GL_MESH_SHADER_NV;
  }

  void drawMeshTasks(GLuint taskGroups) const noexcept {
    if (taskGroups == 0u)
      return;
    if (api == MeshShaderApi::Ext && drawMeshTasksEXT)
      drawMeshTasksEXT(taskGroups, 1u, 1u);
    else if (api == MeshShaderApi::Nv && drawMeshTasksNV)
      drawMeshTasksNV(0u, taskGroups);
  }

  void drawMeshTasksIndirect(GLintptr offsetBytes) const noexcept {
    if (api == MeshShaderApi::Ext && drawMeshTasksIndirectEXT)
      drawMeshTasksIndirectEXT(offsetBytes);
    else if (api == MeshShaderApi::Nv && drawMeshTasksIndirectNV)
      drawMeshTasksIndirectNV(offsetBytes);
  }
};

inline bool hasGlExtension(const char *extName) {
  GLint numExt = 0;
  glGetIntegerv(GL_NUM_EXTENSIONS, &numExt);
  for (GLint i = 0; i < numExt; ++i) {
    const GLubyte *s = glGetStringi(GL_EXTENSIONS, GLuint(i));
    if (s && std::strcmp(reinterpret_cast<const char *>(s), extName) == 0)
      return true;
  }
  return false;
}

template <class Fn>
inline Fn resolveGlProc(Fn glewPtr, const char *name) noexcept {
  if (glewPtr)
    return glewPtr;
  auto p = SDL_GL_GetProcAddress(name);
  Fn out = nullptr;
  if (p)
    std::memcpy(&out, &p, sizeof(out));
  return out;
}

inline MeshShaderCaps probeMeshShaderCaps() {
  MeshShaderCaps caps{};
  const bool extAdvertised = hasGlExtension("GL_EXT_mesh_shader");
  const bool nvAdvertised = hasGlExtension("GL_NV_mesh_shader");

  GLint extVerts = 0, extPrims = 0, extTaskX = 0, extMeshX = 0, extTaskTex = 0;
  if (extAdvertised) {
    caps.drawMeshTasksEXT =
        resolveGlProc(glDrawMeshTasksEXT, "glDrawMeshTasksEXT");
    caps.drawMeshTasksIndirectEXT =
        resolveGlProc(glDrawMeshTasksIndirectEXT, "glDrawMeshTasksIndirectEXT");
    glGetIntegerv(GL_MAX_MESH_OUTPUT_VERTICES_EXT, &extVerts);
    glGetIntegerv(GL_MAX_MESH_OUTPUT_PRIMITIVES_EXT, &extPrims);
    glGetIntegeri_v(GL_MAX_TASK_WORK_GROUP_SIZE_EXT, 0, &extTaskX);
    glGetIntegeri_v(GL_MAX_MESH_WORK_GROUP_SIZE_EXT, 0, &extMeshX);
    glGetIntegerv(GL_MAX_TASK_TEXTURE_IMAGE_UNITS_EXT, &extTaskTex);
    caps.hasExt = caps.drawMeshTasksEXT != nullptr &&
                  caps.drawMeshTasksIndirectEXT != nullptr &&
                  extVerts >= 64 && extPrims >= 128 && extTaskX >= 32 &&
                  extMeshX >= 32 && extTaskTex >= 1;
  }

  GLint nvVerts = 0, nvPrims = 0, nvTaskX = 0, nvMeshX = 0, nvTaskTex = 0;
  if (nvAdvertised) {
    caps.drawMeshTasksNV =
        resolveGlProc(glDrawMeshTasksNV, "glDrawMeshTasksNV");
    caps.drawMeshTasksIndirectNV =
        resolveGlProc(glDrawMeshTasksIndirectNV, "glDrawMeshTasksIndirectNV");
    glGetIntegerv(GL_MAX_MESH_OUTPUT_VERTICES_NV, &nvVerts);
    glGetIntegerv(GL_MAX_MESH_OUTPUT_PRIMITIVES_NV, &nvPrims);
    glGetIntegeri_v(GL_MAX_TASK_WORK_GROUP_SIZE_NV, 0, &nvTaskX);
    glGetIntegeri_v(GL_MAX_MESH_WORK_GROUP_SIZE_NV, 0, &nvMeshX);
    glGetIntegerv(GL_MAX_TASK_TEXTURE_IMAGE_UNITS_NV, &nvTaskTex);
    caps.hasNv = caps.drawMeshTasksNV != nullptr &&
                 caps.drawMeshTasksIndirectNV != nullptr &&
                 nvVerts >= 64 && nvPrims >= 128 && nvTaskX >= 32 &&
                 nvMeshX >= 32 && nvTaskTex >= 1;
  }

  const char *forceApi = std::getenv("OUTCROP_MESH_SHADER_API");
  bool preferNv = forceApi && std::string_view(forceApi) == "nv";
  bool preferExt = forceApi && std::string_view(forceApi) == "ext";

  if (preferNv && caps.hasNv) {
    caps.api = MeshShaderApi::Nv;
  } else if (preferExt && caps.hasExt) {
    caps.api = MeshShaderApi::Ext;
  } else if (caps.hasExt) {
    caps.api = MeshShaderApi::Ext;
  } else if (caps.hasNv) {
    caps.api = MeshShaderApi::Nv;
  }

  if (caps.api == MeshShaderApi::Ext) {
    caps.maxOutputVertices = extVerts;
    caps.maxOutputPrimitives = extPrims;
    caps.maxTaskWorkGroupSizeX = extTaskX;
    caps.maxMeshWorkGroupSizeX = extMeshX;
    caps.maxTaskTextureUnits = extTaskTex;
  } else if (caps.api == MeshShaderApi::Nv) {
    caps.maxOutputVertices = nvVerts;
    caps.maxOutputPrimitives = nvPrims;
    caps.maxTaskWorkGroupSizeX = nvTaskX;
    caps.maxMeshWorkGroupSizeX = nvMeshX;
    caps.maxTaskTextureUnits = nvTaskTex;
  }
  return caps;
}

// Packed R32UI visibility payload layout:
//   0u                                       -> empty / non-visbuf pixel
//   bits [31:7] (25 bits, 1-based)           -> clusterSlot + 1 (up to 33.5M)
//   bits [ 6:0] ( 7 bits, 0..127)            -> triId inside 128-tri cluster
inline constexpr uint32_t kTriBits = 7u;
inline constexpr uint32_t kTriMask = (1u << kTriBits) - 1u;
inline constexpr uint32_t kMaxTrisPerCluster = 1u << kTriBits;
inline constexpr uint32_t kMaxClusterSlots = (1u << (32u - kTriBits)) - 1u;
inline constexpr uint32_t kTileSize = 8u;
inline constexpr uint32_t kMaxBatches = 256u;

inline constexpr uint32_t packVisId(uint32_t clusterSlot, uint32_t triId) {
  return ((clusterSlot + 1u) << kTriBits) | (triId & kTriMask);
}
inline constexpr bool validVisId(uint32_t packed) { return packed != 0u; }
inline constexpr uint32_t unpackClusterSlot(uint32_t packed) {
  return (packed >> kTriBits) - 1u;
}
inline constexpr uint32_t unpackTriId(uint32_t packed) {
  return packed & kTriMask;
}

// CPU oracle matching the GLSL pixel-centered homogeneous barycentric and
// analytic partial derivative reconstruction.
struct BaryDeriv {
  V3 lambda{};
  V3 ddx{};
  V3 ddy{};
  bool frontFacing = true;
};

inline BaryDeriv
reconstructBarycentrics(const std::array<std::array<float, 4>, 3> &clip,
                        float ndcX, float ndcY, float invWidth,
                        float invHeight) {
  V3 q0{clip[0][0] - ndcX * clip[0][3], clip[0][1] - ndcY * clip[0][3],
        clip[0][3]};
  V3 q1{clip[1][0] - ndcX * clip[1][3], clip[1][1] - ndcY * clip[1][3],
        clip[1][3]};
  V3 q2{clip[2][0] - ndcX * clip[2][3], clip[2][1] - ndcY * clip[2][3],
        clip[2][3]};
  V3 r0 = cross(q1, q2);
  V3 r1 = cross(q2, q0);
  V3 r2 = cross(q0, q1);
  V3 u{r0.z, r1.z, r2.z};
  float sum = u.x + u.y + u.z;
  BaryDeriv out{};
  if (std::abs(sum) <= 1e-30f) {
    out.lambda = {1.f / 3.f, 1.f / 3.f, 1.f / 3.f};
    out.frontFacing = true;
    return out;
  }
  out.frontFacing = sum > 0.f;
  float invS = 1.f / sum;
  out.lambda = u * invS;
  V3 rx{r0.x, r1.x, r2.x};
  V3 ry{r0.y, r1.y, r2.y};
  float sx = rx.x + rx.y + rx.z;
  float sy = ry.x + ry.y + ry.z;
  float stepX = 2.f * invWidth;
  float stepY = 2.f * invHeight;
  out.ddx = (rx - out.lambda * sx) * (invS * stepX);
  out.ddy = (ry - out.lambda * sy) * (invS * stepY);
  return out;
}

inline constexpr uint32_t kFlagNormalMap = 1u << 0;
inline constexpr uint32_t kFlagDoubleSided = 1u << 1;
inline constexpr uint32_t kFlagForestHabitat = 1u << 2;
inline constexpr uint32_t kFlagHighlandsHabitat = 1u << 3;
inline constexpr uint32_t kFlagDesertHabitat = 1u << 4;
inline constexpr uint32_t kFlagReefHabitat = 1u << 5;
inline constexpr uint32_t kFlagGlacialIce = 1u << 6;
inline constexpr uint32_t kFlagFrostBasalt = 1u << 7;
inline constexpr uint32_t kFlagAlpineFlora = 1u << 8;
inline constexpr uint32_t kFlagNectarBell = 1u << 9;
inline constexpr uint32_t kFlagWaxyLeaves = 1u << 10;
inline constexpr uint32_t kFlagMossyProp = 1u << 11;
inline constexpr uint32_t kFlagDesertSandBank = 1u << 12;
inline constexpr uint32_t kFlagDesertCrystal = 1u << 13;
inline constexpr uint32_t kFlagDesertStrata = 1u << 14;

struct ClusterRecord {
  uint32_t firstIndex = 0;
  uint32_t drawIndex = 0;
  uint32_t batchId = 0;
  uint32_t debugId = 0;
};
static_assert(sizeof(ClusterRecord) == 16);

struct DrawRecord {
  std::array<float, 16> modelRel{};
  std::array<float, 4> normalCol0{}; // xyz = col0, w = propAltitude
  std::array<float, 4> normalCol1{}; // xyz = col1, w = propScale
  std::array<float, 4> normalCol2{}; // xyz = col2, w = propMinY
  std::array<float, 4> baseColorFactor{1.f, 1.f, 1.f, 1.f};
  std::array<float, 4> emissiveHeight{0.f, 0.f, 0.f, 1.f}; // xyz = emissive, w = propHeight
  std::array<float, 4> pbrParams{0.f, 0.65f, 1.f, 1.f};    // metallic, roughness, normalScale, occlusionStrength
  std::array<float, 4> propUpWeather{0.f, 1.f, 0.f, -1.f}; // xyz = propUp, w = float(weatherKind)
  std::array<float, 4> propFootFlags{0.f, 0.f, 0.f, 0.f};  // xyz = propFootRel, w = uintBitsToFloat(flags)
  std::array<float, 4> reefGlow{1.f, 1.f, 1.f, 0.f};
  std::array<float, 4> reefAura{0.f, 0.f, 0.f, 0.f};
  std::array<float, 4> specimenTint{1.f, 1.f, 1.f, 0.f};
  std::array<float, 4> extra{0.f, 1.f, 1.f, 0.f}; // reefTissue, habitatFade, propRadius, 0
};
static_assert(sizeof(DrawRecord) == 256);

struct Targets {
  GLuint sceneFbo = 0;
  GLuint sceneDepth = 0;
  GLuint sceneColor = 0;
  GLuint sceneAlbedo = 0;
  GLuint sceneNormal = 0;
  int width = 0;
  int height = 0;
};

struct DrawElementsIndirectCommand {
  GLuint count;
  GLuint instanceCount;
  GLuint firstIndex;
  GLint baseVertex;
  GLuint baseInstance;
};
static_assert(sizeof(DrawElementsIndirectCommand) == 20);

inline constexpr char packGLSL[] = R"GLSL(
const uint VIS_TRI_BITS = 7u;
const uint VIS_TRI_MASK = 127u;
uint packVisId(uint clusterSlot, uint triId) {
  return ((clusterSlot + 1u) << VIS_TRI_BITS) | (triId & VIS_TRI_MASK);
}
uint unpackClusterSlot(uint visId) {
  return (visId >> VIS_TRI_BITS) - 1u;
}
uint unpackTriId(uint visId) {
  return visId & VIS_TRI_MASK;
}
)GLSL";

inline constexpr char baryGLSL[] = R"GLSL(
struct BaryDeriv {
  vec3 lambda;
  vec3 ddx;
  vec3 ddy;
  bool frontFacing;
};
// Exact perspective-correct barycentrics and analytic screen-space partial
// derivatives using pixel-centered homogeneous coordinates (no division by w,
// no catastrophic cancellation on sub-pixel micro-triangles).
BaryDeriv reconstructBarycentrics(vec4 c0, vec4 c1, vec4 c2, vec2 ndc, vec2 invViewport) {
  vec3 q0 = vec3(c0.xy - ndc * c0.w, c0.w);
  vec3 q1 = vec3(c1.xy - ndc * c1.w, c1.w);
  vec3 q2 = vec3(c2.xy - ndc * c2.w, c2.w);
  vec3 r0 = cross(q1, q2);
  vec3 r1 = cross(q2, q0);
  vec3 r2 = cross(q0, q1);
  vec3 u = vec3(r0.z, r1.z, r2.z);
  float sum = u.x + u.y + u.z;
  BaryDeriv b;
  if (abs(sum) <= 1e-30) {
    b.lambda = vec3(1.0 / 3.0);
    b.ddx = vec3(0.0);
    b.ddy = vec3(0.0);
    b.frontFacing = true;
    return b;
  }
  b.frontFacing = sum > 0.0;
  float invS = 1.0 / sum;
  b.lambda = u * invS;
  vec3 rx = vec3(r0.x, r1.x, r2.x);
  vec3 ry = vec3(r0.y, r1.y, r2.y);
  float sx = rx.x + rx.y + rx.z;
  float sy = ry.x + ry.y + ry.z;
  vec2 ndcStep = 2.0 * invViewport;
  b.ddx = (rx - b.lambda * sx) * (invS * ndcStep.x);
  b.ddy = (ry - b.lambda * sy) * (invS * ndcStep.y);
  return b;
}
)GLSL";

inline const std::string rasterVertexSource = R"GLSL(#version 460 core
layout(location = 0) in vec3 inPos;
invariant gl_Position;
uniform mat4 projection;
uniform mat4 modelRel;
uniform vec3 forwardDir, rightDir, upDir;
uniform uint baseClusterSlot;
flat out uint vClusterSlot;
void main() {
  vClusterSlot = baseClusterSlot + uint(gl_DrawID);
  vec3 rel = (modelRel * vec4(inPos, 1.0)).xyz;
  gl_Position = projection * vec4(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir), 1.0);
}
)GLSL";

inline const std::string rasterFragmentOpaqueSource =
    std::string("#version 460 core\nlayout(early_fragment_tests) in;\n") +
    packGLSL + R"GLSL(
flat in uint vClusterSlot;
layout(location = 0) out uint outVis;
void main() {
  outVis = packVisId(vClusterSlot, uint(gl_PrimitiveID));
}
)GLSL";

inline const std::string rasterFragmentDitherSource =
    std::string("#version 460 core\n") + packGLSL + R"GLSL(
flat in uint vClusterSlot;
uniform float habitatFade;
layout(location = 0) out uint outVis;
void main() {
  if (habitatFade < 0.999 &&
      fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) >= habitatFade)
    discard;
  outVis = packVisId(vClusterSlot, uint(gl_PrimitiveID));
}
)GLSL";

struct MeshDrawParams {
  std::array<float, 16> modelRel{};
  float eyeObject[3]{};
  float boundScale = 1.f;
  float mirror = 1.f;
  uint32_t singleSided = 1u;
  uint32_t usePreselectedCmds = 0u;
  uint32_t clusterCount = 0u;
  uint32_t baseClusterSlot = 0u;
  float habitatFade = 1.f;
  uint32_t pad[2]{};
};
static_assert(sizeof(MeshDrawParams) == 112);

// ---------------------------------------------------------------------------
// Virtual Mesh Pipeline Stage 3b: Task + Mesh Shader Visibility Buffer Pass
// Supports both GL_EXT_mesh_shader (Mesa/AMD/Intel/cross-vendor) and
// GL_NV_mesh_shader (native NVIDIA OpenGL 4.6) with identical packed
// (clusterSlot, triId) R32UI output so the 8x8 tile resolve pass is bit-exact.
// Per-draw parameters are streamed via std430 SSBO binding 4 (glBindBufferRange)
// to avoid per-draw glUniform* overhead and work cleanly across Mesa & NVIDIA.
// ---------------------------------------------------------------------------
inline std::string meshTaskShaderSource(MeshShaderApi api) {
  const bool isExt = (api == MeshShaderApi::Ext);
  std::string src = "#version 460 core\n";
  src += isExt ? "#extension GL_EXT_mesh_shader : require\n"
               : "#extension GL_NV_mesh_shader : require\n";
  src += hiz::testGLSL;
  src += isExt
             ? "layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;\n"
               "struct TaskPayload { uint meshletIds[32]; };\n"
               "taskPayloadSharedEXT TaskPayload payload;\n"
             : "layout(local_size_x = 32) in;\n"
               "taskNV out TaskPayload { uint meshletIds[32]; } payload;\n";
  src += R"GLSL(
struct MeshletDesc {
  vec4 sphere;
  vec4 cone;
  uint vertexOffset;
  uint vertexCount;
  uint triangleOffset;
  uint triangleCount;
};
layout(std430, binding = 1) readonly buffer Meshlets { MeshletDesc meshlets[]; };
layout(std430, binding = 4) readonly buffer DrawParams {
  mat4 modelRel;
  vec3 eyeObject;
  float boundScale;
  float mirror;
  uint singleSided;
  uint usePreselectedCmds;
  uint clusterCount;
  uint baseClusterSlot;
  float habitatFade;
  uint pad0;
  uint pad1;
};
layout(std430, binding = 5) readonly buffer PreselectCmds { uint cmdWords[]; };

uniform mat4 vp;
uniform float nearPlane;

shared uint sPrefix[32];

bool outsideFrustum(vec4 c, float radius) {
  mat4 rows = transpose(vp);
  for (int i = 0; i < 2; ++i) {
    for (int s = -1; s <= 1; s += 2) {
      if (c.w + float(s) * c[i] < -radius * length(rows[3].xyz + float(s) * rows[i].xyz))
        return true;
    }
  }
  return c.w + radius < nearPlane;
}

void main() {
  uint lid = gl_LocalInvocationID.x;
  uint meshletIdx = gl_WorkGroupID.x * 32u + lid;
  bool keep = false;
  if (meshletIdx < clusterCount) {
    if (usePreselectedCmds != 0u) {
      keep = (cmdWords[meshletIdx * 5u + 1u] != 0u);
    } else {
      MeshletDesc desc = meshlets[meshletIdx];
      vec3 worldC = (modelRel * vec4(desc.sphere.xyz, 1.0)).xyz;
      float worldR = desc.sphere.w * boundScale;
      keep = !outsideFrustum(vp * vec4(worldC, 1.0), worldR);
      if (keep && singleSided != 0u && desc.cone.w < 1.0) {
        vec3 ray = desc.sphere.xyz - eyeObject;
        float facing = mirror * dot(ray, desc.cone.xyz);
        if (facing > desc.cone.w * length(ray) + desc.sphere.w)
          keep = false;
      }
      if (keep && hizValid && hizOccluded(worldC, worldR, false))
        keep = false;
    }
  }

  // Deterministic 32-lane inclusive prefix sum in shared memory (zero atomics).
  uint val = keep ? 1u : 0u;
  sPrefix[lid] = val;
  barrier();
  for (uint stride = 1u; stride < 32u; stride <<= 1u) {
    uint add = (lid >= stride) ? sPrefix[lid - stride] : 0u;
    barrier();
    val += add;
    sPrefix[lid] = val;
    barrier();
  }
  if (keep)
    payload.meshletIds[val - 1u] = meshletIdx;
  barrier();
  uint surviving = sPrefix[31];
)GLSL";
  src += isExt ? "  EmitMeshTasksEXT(surviving, 1u, 1u);\n}\n"
               : "  if (lid == 0u)\n    gl_TaskCountNV = surviving;\n}\n";
  return src;
}

inline std::string meshShaderSource(MeshShaderApi api) {
  const bool isExt = (api == MeshShaderApi::Ext);
  std::string src = "#version 460 core\n";
  src += isExt ? "#extension GL_EXT_mesh_shader : require\n"
               : "#extension GL_NV_mesh_shader : require\n";
  if (isExt)
    src += packGLSL;
  src += isExt
             ? "layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;\n"
               "layout(triangles, max_vertices = 64, max_primitives = 128) out;\n"
               "struct TaskPayload { uint meshletIds[32]; };\n"
               "taskPayloadSharedEXT TaskPayload payload;\n"
               "layout(location = 0) perprimitiveEXT out uint outVisId[];\n"
             : "layout(local_size_x = 32) in;\n"
               "layout(triangles, max_vertices = 64, max_primitives = 128) out;\n"
               "taskNV in TaskPayload { uint meshletIds[32]; } payload;\n"
               "out PerVertexData { flat uint clusterSlot; } v_out[];\n";
  src += R"GLSL(
struct MeshletDesc {
  vec4 sphere;
  vec4 cone;
  uint vertexOffset;
  uint vertexCount;
  uint triangleOffset;
  uint triangleCount;
};
layout(std430, binding = 0) readonly buffer Vertices { float vdata[]; };
layout(std430, binding = 1) readonly buffer Meshlets { MeshletDesc meshlets[]; };
layout(std430, binding = 2) readonly buffer MeshletVerts { uint meshletVertices[]; };
layout(std430, binding = 3) readonly buffer MeshletTris { uint meshletTriangles[]; };
layout(std430, binding = 4) readonly buffer DrawParams {
  mat4 modelRel;
  vec3 eyeObject;
  float boundScale;
  float mirror;
  uint singleSided;
  uint usePreselectedCmds;
  uint clusterCount;
  uint baseClusterSlot;
  float habitatFade;
  uint pad0;
  uint pad1;
};

uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir;

void main() {
  uint lid = gl_LocalInvocationID.x;
  uint meshletIdx = payload.meshletIds[gl_WorkGroupID.x];
  MeshletDesc desc = meshlets[meshletIdx];
  uint vCount = min(desc.vertexCount, 64u);
  uint tCount = min(desc.triangleCount, 128u);
  uint clusterSlot = baseClusterSlot + meshletIdx;
)GLSL";
  if (isExt) {
    src += R"GLSL(
  SetMeshOutputsEXT(vCount, tCount);
  for (uint v = lid; v < vCount; v += 32u) {
    uint gIdx = meshletVertices[desc.vertexOffset + v];
    uint b = gIdx * 12u;
    vec3 pos = vec3(vdata[b + 0u], vdata[b + 1u], vdata[b + 2u]);
    vec3 rel = (modelRel * vec4(pos, 1.0)).xyz;
    gl_MeshVerticesEXT[v].gl_Position =
        projection * vec4(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir), 1.0);
  }
  for (uint t = lid; t < tCount; t += 32u) {
    uint triPacked = meshletTriangles[desc.triangleOffset + t];
    gl_PrimitiveTriangleIndicesEXT[t] =
        uvec3(triPacked & 0xFFu, (triPacked >> 8u) & 0xFFu, (triPacked >> 16u) & 0xFFu);
    outVisId[t] = packVisId(clusterSlot, t);
  }
}
)GLSL";
  } else {
    src += R"GLSL(
  for (uint v = lid; v < vCount; v += 32u) {
    uint gIdx = meshletVertices[desc.vertexOffset + v];
    uint b = gIdx * 12u;
    vec3 pos = vec3(vdata[b + 0u], vdata[b + 1u], vdata[b + 2u]);
    vec3 rel = (modelRel * vec4(pos, 1.0)).xyz;
    gl_MeshVerticesNV[v].gl_Position =
        projection * vec4(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir), 1.0);
    v_out[v].clusterSlot = clusterSlot;
  }
  for (uint t = lid; t < tCount; t += 32u) {
    uint triPacked = meshletTriangles[desc.triangleOffset + t];
    gl_PrimitiveIndicesNV[t * 3u + 0u] = triPacked & 0xFFu;
    gl_PrimitiveIndicesNV[t * 3u + 1u] = (triPacked >> 8u) & 0xFFu;
    gl_PrimitiveIndicesNV[t * 3u + 2u] = (triPacked >> 16u) & 0xFFu;
    gl_MeshPrimitivesNV[t].gl_PrimitiveID = int(t);
  }
  if (lid == 0u)
    gl_PrimitiveCountNV = tCount;
}
)GLSL";
  }
  return src;
}

inline std::string meshFragmentSource(MeshShaderApi api, bool dither) {
  const bool isExt = (api == MeshShaderApi::Ext);
  std::string src = "#version 460 core\n";
  if (isExt)
    src += "#extension GL_EXT_mesh_shader : require\n";
  if (!dither)
    src += "layout(early_fragment_tests) in;\n";
  if (isExt) {
    src += "layout(location = 0) perprimitiveEXT in uint inVisId;\n";
  } else {
    src += packGLSL;
    src += "in PerVertexData { flat uint clusterSlot; } v_in;\n";
  }
  if (dither) {
    src += "layout(std430, binding = 4) readonly buffer DrawParams {\n"
           "  mat4 modelRel;\n"
           "  vec3 eyeObject;\n"
           "  float boundScale;\n"
           "  float mirror;\n"
           "  uint singleSided;\n"
           "  uint usePreselectedCmds;\n"
           "  uint clusterCount;\n"
           "  uint baseClusterSlot;\n"
           "  float habitatFade;\n"
           "  uint pad0;\n"
           "  uint pad1;\n"
           "};\n"
           "layout(location = 0) out uint outVis;\n"
           "void main() {\n"
           "  if (habitatFade < 0.999 &&\n"
           "      fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715)))) >= habitatFade)\n"
           "    discard;\n";
  } else {
    src += "layout(location = 0) out uint outVis;\n"
           "void main() {\n";
  }
  src += isExt ? "  outVis = inVisId;\n}\n"
               : "  outVis = packVisId(v_in.clusterSlot, uint(gl_PrimitiveID));\n}\n";
  return src;
}

inline const std::string classifyComputeSource =
    std::string("#version 460 core\n") + packGLSL + R"GLSL(
layout(local_size_x = 8, local_size_y = 8) in;
struct ClusterRec { uint firstIndex, drawIndex, batchId, debugId; };
layout(binding = 10) uniform usampler2D visBuffer;
layout(std430, binding = 0) readonly buffer Clusters { ClusterRec clusters[]; };
layout(std430, binding = 1) buffer DispatchCmds { uint dispatchWords[]; };
layout(std430, binding = 2) writeonly buffer TileLists { uint tileLists[]; };
uniform ivec2 viewportSize;
uniform uint tileListStride;
uniform uint batchCount;
shared uint sBatchMask[8];
void main() {
  uint lid = gl_LocalInvocationIndex;
  if (lid < 8u) sBatchMask[lid] = 0u;
  barrier();
  ivec2 px = ivec2(gl_GlobalInvocationID.xy);
  if (px.x < viewportSize.x && px.y < viewportSize.y) {
    uint visId = texelFetch(visBuffer, px, 0).r;
    if (visId != 0u) {
      uint batchId = clusters[unpackClusterSlot(visId)].batchId;
      if (batchId < 256u)
        atomicOr(sBatchMask[batchId >> 5u], 1u << (batchId & 31u));
    }
  }
  barrier();
  if (lid < 8u) {
    uint mask = sBatchMask[lid];
    uint tilePacked = (gl_WorkGroupID.x & 0xFFFFu) | ((gl_WorkGroupID.y & 0xFFFFu) << 16u);
    while (mask != 0u) {
      int bit = findLSB(mask);
      mask &= mask - 1u;
      uint b = (lid << 5u) | uint(bit);
      if (b < batchCount) {
        uint slot = atomicAdd(dispatchWords[b * 3u], 1u);
        tileLists[b * tileListStride + slot] = tilePacked;
      }
    }
  }
}
)GLSL";

inline const std::string resolveComputeSource =
    std::string(R"GLSL(#version 460 core
#define VISBUF_COMPUTE 1
layout(local_size_x = 8, local_size_y = 8) in;

vec2 visFragCoord = vec2(0.0);
vec3 visRelDx = vec3(0.0);
vec3 visRelDy = vec3(0.0);

struct ClusterRec { uint firstIndex, drawIndex, batchId, debugId; };
struct DrawRec {
  mat4 modelRel;
  vec4 normalCol0;
  vec4 normalCol1;
  vec4 normalCol2;
  vec4 baseColorFactor;
  vec4 emissiveHeight;
  vec4 pbrParams;
  vec4 propUpWeather;
  vec4 propFootFlags;
  vec4 reefGlow;
  vec4 reefAura;
  vec4 specimenTint;
  vec4 extra;
};

layout(std430, binding = 0) readonly buffer Clusters { ClusterRec clusters[]; };
layout(std430, binding = 1) readonly buffer Draws { DrawRec draws[]; };
layout(std430, binding = 2) readonly buffer Vertices { float vdata[]; };
layout(std430, binding = 3) readonly buffer Indices { uint indices[]; };
layout(std430, binding = 4) readonly buffer TileLists { uint tileLists[]; };

layout(rgba16f, binding = 0) writeonly uniform image2D outSceneColor;
layout(rgba8, binding = 1) writeonly uniform image2D outSceneAlbedo;
layout(rg16_snorm, binding = 2) writeonly uniform image2D outSceneNormal;

layout(binding = 0) uniform sampler2D albedoMap;
layout(binding = 1) uniform sampler2D normalMap;
layout(binding = 2) uniform sampler2D ormMap;
layout(binding = 3) uniform sampler2D emissiveMap;
layout(binding = 9) uniform sampler2DShadow heroShadowMap;
layout(binding = 10) uniform usampler2D visBuffer;

uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir;
uniform ivec2 viewportSize;
uniform vec2 invViewport;
uniform uint uBatchId;
uniform uint uTileListOffset;
uniform int debugMode;
uniform mat4 heroLightVP;
uniform float heroShadowTexel;
uniform float windTime;
uniform vec3 materialOrigin, eyeInMaterial;
uniform float rainWetness;
)GLSL") +
    packGLSL + baryGLSL + gbuffer::octGLSL + pbrGLSL + skyProbeGLSL +
    shadowGLSL + farShadowGLSL + terrainLightGLSL +
    material_texture::stochasticGLSL + weatheringGLSL + desertStrataGLSL + field::opticalShader +
    field::columnSampler + field::reefLensGLSL + marineLightGLSL + R"GLSL(
float sampleHeroShadowVis(vec3 rel, vec3 flatN, vec3 sunDir) {
  if (heroShadowTexel <= 0.0) return 1.0;
  float grazing = clamp(1.0 - max(dot(flatN, sunDir), 0.0), 0.0, 1.0);
  vec3 biased = rel + flatN * (heroShadowTexel * (1.2 + 2.4 * grazing))
                    + sunDir * (heroShadowTexel * 0.9);
  vec3 clip = (heroLightVP * vec4(biased, 1.0)).xyz;
  vec2 edge = abs(clip.xy);
  float inside = (1.0 - smoothstep(0.86, 0.98, max(edge.x, edge.y)))
               * step(0.0, clip.z) * step(clip.z, 1.0);
  if (inside <= 0.0) return 1.0;
  vec2 uv = clip.xy * 0.5 + 0.5;
  float turn = 6.2831853 * fract(52.9829189 * fract(dot(visFragCoord, vec2(0.06711056, 0.00583715))));
  mat2 spin = mat2(cos(turn), sin(turn), -sin(turn), cos(turn));
  float spread = 1.65 / float(textureSize(heroShadowMap, 0).x);
  float sum = 0.0;
  for (int k = 0; k < 16; ++k)
    sum += texture(heroShadowMap, vec3(uv + spin * csmDisk[k] * spread, clip.z));
  return mix(1.0, sum / 16.0, inside);
}

struct LoadedVertex {
  vec3 pos;
  vec3 normal;
  vec4 tangent;
  vec2 uv;
};
LoadedVertex loadVertex(uint idx) {
  uint b = idx * 12u;
  LoadedVertex v;
  v.pos = vec3(vdata[b + 0u], vdata[b + 1u], vdata[b + 2u]);
  v.normal = vec3(vdata[b + 3u], vdata[b + 4u], vdata[b + 5u]);
  v.tangent = vec4(vdata[b + 6u], vdata[b + 7u], vdata[b + 8u], vdata[b + 9u]);
  v.uv = vec2(vdata[b + 10u], vdata[b + 11u]);
  return v;
}

vec4 projectRel(vec3 rel) {
  return projection * vec4(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir), 1.0);
}

void main() {
  uint tilePacked = tileLists[uTileListOffset + gl_WorkGroupID.x];
  ivec2 tileCoord = ivec2(int(tilePacked & 0xFFFFu), int(tilePacked >> 16u));
  ivec2 px = tileCoord * 8 + ivec2(gl_LocalInvocationID.xy);
  if (px.x >= viewportSize.x || px.y >= viewportSize.y) return;

  uint visId = texelFetch(visBuffer, px, 0).r;
  if (visId == 0u) return;

  uint clusterSlot = unpackClusterSlot(visId);
  ClusterRec cl = clusters[clusterSlot];
  if (cl.batchId != uBatchId) return;

  uint triId = unpackTriId(visId);
  uint baseIdx = cl.firstIndex + triId * 3u;
  uint i0 = indices[baseIdx + 0u];
  uint i1 = indices[baseIdx + 1u];
  uint i2 = indices[baseIdx + 2u];

  LoadedVertex v0 = loadVertex(i0);
  LoadedVertex v1 = loadVertex(i1);
  LoadedVertex v2 = loadVertex(i2);

  DrawRec d = draws[cl.drawIndex];
  mat3 normalMat = mat3(d.normalCol0.xyz, d.normalCol1.xyz, d.normalCol2.xyz);
  float propAltitude = d.normalCol0.w;
  float propScale = d.normalCol1.w;
  float propMinY = d.normalCol2.w;
  float propHeight = max(d.emissiveHeight.w, 0.5);
  int weatherKind = int(floor(d.propUpWeather.w + 0.5));
  uint flags = floatBitsToUint(d.propFootFlags.w);

  vec3 rel0 = (d.modelRel * vec4(v0.pos, 1.0)).xyz;
  vec3 rel1 = (d.modelRel * vec4(v1.pos, 1.0)).xyz;
  vec3 rel2 = (d.modelRel * vec4(v2.pos, 1.0)).xyz;
  vec4 c0 = projectRel(rel0);
  vec4 c1 = projectRel(rel1);
  vec4 c2 = projectRel(rel2);

  visFragCoord = vec2(px) + 0.5;
  vec2 ndc = visFragCoord * invViewport * 2.0 - 1.0;
  BaryDeriv b = reconstructBarycentrics(c0, c1, c2, ndc, invViewport);

  vec3 vRelative = rel0 * b.lambda.x + rel1 * b.lambda.y + rel2 * b.lambda.z;
  visRelDx = rel0 * b.ddx.x + rel1 * b.ddx.y + rel2 * b.ddx.z;
  visRelDy = rel0 * b.ddy.x + rel1 * b.ddy.y + rel2 * b.ddy.z;
  float footprint = max(length(visRelDx), length(visRelDy));

  vec3 lpos0 = v0.pos * propScale;
  vec3 lpos1 = v1.pos * propScale;
  vec3 lpos2 = v2.pos * propScale;
  vec3 vLocalPos = lpos0 * b.lambda.x + lpos1 * b.lambda.y + lpos2 * b.lambda.z;
  vec3 lposDx = lpos0 * b.ddx.x + lpos1 * b.ddx.y + lpos2 * b.ddx.z;
  vec3 lposDy = lpos0 * b.ddy.x + lpos1 * b.ddy.y + lpos2 * b.ddy.z;
  float localSpan = max(length(lposDx), length(lposDy));

  vec3 vn0 = normalize(normalMat * v0.normal);
  vec3 vn1 = normalize(normalMat * v1.normal);
  vec3 vn2 = normalize(normalMat * v2.normal);
  vec3 vNormal = vn0 * b.lambda.x + vn1 * b.lambda.y + vn2 * b.lambda.z;

  vec3 vt0 = normalize(normalMat * v0.tangent.xyz);
  vec3 vt1 = normalize(normalMat * v1.tangent.xyz);
  vec3 vt2 = normalize(normalMat * v2.tangent.xyz);
  vec4 vTangent = vec4(vt0 * b.lambda.x + vt1 * b.lambda.y + vt2 * b.lambda.z,
                       v0.tangent.w * b.lambda.x + v1.tangent.w * b.lambda.y + v2.tangent.w * b.lambda.z);

  vec2 vUV = v0.uv * b.lambda.x + v1.uv * b.lambda.y + v2.uv * b.lambda.z;
  vec2 uvDx = v0.uv * b.ddx.x + v1.uv * b.ddx.y + v2.uv * b.ddx.z;
  vec2 uvDy = v0.uv * b.ddy.x + v1.uv * b.ddy.y + v2.uv * b.ddy.z;

  float nh0 = clamp((v0.pos.y - propMinY) / propHeight, 0.0, 1.0);
  float nh1 = clamp((v1.pos.y - propMinY) / propHeight, 0.0, 1.0);
  float nh2 = clamp((v2.pos.y - propMinY) / propHeight, 0.0, 1.0);
  float vNormHeight = nh0 * b.lambda.x + nh1 * b.lambda.y + nh2 * b.lambda.z;

  vec4 baseSample = textureGrad(albedoMap, vUV, uvDx, uvDy);
  vec3 albedo = baseSample.rgb * d.baseColorFactor.rgb;

  vec4 ormSample = textureGrad(ormMap, vUV, uvDx, uvDy);
  vec3 orm = ormSample.rgb;
  float ormExtra = ormSample.a;
  float ao = mix(1.0, orm.r, d.pbrParams.w);
  float roughness = clamp(orm.g * d.pbrParams.y, 0.04, 1.0);
  float metallic = clamp(orm.b * d.pbrParams.x, 0.0, 1.0);

  vec3 flatN = normalize(vNormal);
  if (!b.frontFacing) flatN = -flatN;
  vec3 n = flatN;
  if ((flags & 1u) != 0u) {
    vec3 t = vTangent.xyz - flatN * dot(flatN, vTangent.xyz);
    float tLen = length(t);
    if (tLen > 1e-4) {
      t /= tLen;
      vec3 bitan = cross(flatN, t) * vTangent.w;
      vec3 tn = textureGrad(normalMap, vUV, uvDx, uvDy).xyz * 2.0 - 1.0;
      tn.xy *= d.pbrParams.z;
      n = normalize(t * tn.x + bitan * tn.y + flatN * max(tn.z, 0.001));
    }
  }

  vec3 propUp = d.propUpWeather.xyz;
  vec3 propFootRel = d.propFootFlags.xyz;
  bool forestHabitat = (flags & 4u) != 0u;
  bool highlandsHabitat = (flags & 8u) != 0u;
  bool desertHabitat = (flags & 16u) != 0u;
  bool reefHabitat = (flags & 32u) != 0u;
  bool glacialIce = (flags & 64u) != 0u;
  bool frostBasalt = (flags & 128u) != 0u;
  bool alpineFlora = (flags & 256u) != 0u;
  bool nectarBell = (flags & 512u) != 0u;
  bool waxyLeaves = (flags & 1024u) != 0u;
  bool mossyProp = (flags & 2048u) != 0u;
  bool desertSandBank = (flags & 4096u) != 0u;
  bool desertCrystal = (flags & 8192u) != 0u;
  bool desertStrata = (flags & 16384u) != 0u;

  if (reefHabitat) {
    vec3 up = normalize(propUp), V = normalize(-vRelative), L = -refract(-sun, up, 1.0 / 1.333);
    float depth = max(0.0, -propAltitude - dot(vRelative - propFootRel, up));
    float focus = reefLens(materialOrigin, eyeInMaterial + vRelative, up, L, depth, windTime, footprint);
    float visibility = terrainShadow(vRelative, flatN, up, 0.0);
    vec3 incident = sunColorAt(up, 0.0) * bandRGB(reefThrough(depth / max(0.28, dot(up, L)), depth, columnAt(up)));
    vec3 h = normalize(V + L);
    float nl = dot(n, L), nv = max(0.012, dot(n, V)), nh = max(0.0, dot(n, h)), vh = max(0.0, dot(V, h));
    float a = max(0.024, roughness * roughness);
    vec3 fresnel = fresnelSchlick(mix(vec3(0.026), albedo, metallic), vh);
    vec3 spec = fresnel * PI * distributionGGX(nh, a) * visibilityGGX(nv, max(0.002, nl), a);
    albedo *= mix(vec3(1.0), vec3(1.0, 0.56, 0.20), 0.70 * step(0.001, d.reefAura.w));
    vec3 glow = textureGrad(emissiveMap, vUV, uvDx, uvDy).rgb * d.emissiveHeight.xyz * d.reefGlow.rgb;
    float glowing = d.reefGlow.w * smoothstep(0.015, 0.22, max(glow.r, max(glow.g, glow.b)));
    vec3 diffuse = albedo * (1.0 - metallic) * (1.0 - fresnel) * (1.0 - glowing);
    vec3 radiance = (diffuse + spec) * max(0.0, nl) * incident * focus * visibility;
    float reefTissue = d.extra.x;
    radiance += reefTissue * sqrt(albedo) * vec3(0.82, 0.49, 0.25) * max(0.0, -nl) * incident * visibility * 0.46;
    float hemisphere = 0.30 + 0.70 * clamp(0.5 + 0.5 * dot(n, up), 0.0, 1.0);
    float foot = mix(0.59, 1.0, smoothstep(0.0, 0.21, vNormHeight));
    radiance += albedo * (1.0 - glowing) * ao * foot * (hemisphere * (vec3(0.22, 0.30, 0.33) + incident * 0.54) + vec3(1.0, 0.86, 0.65) * 0.80 / (1.0 + 0.047 * dot(vRelative, vRelative)));
    float blade = smoothstep(0.9, 1.0, reefTissue);
    if (blade > 0.0) {
      vec3 through = pow(max(albedo, vec3(0.0)), vec3(0.55)) * vec3(1.7, 0.96, 0.30);
      float forward = pow(max(0.0, dot(-V, L)), 3.0), back = abs(nl);
      radiance += blade * through * incident * visibility * (0.30 + 0.55 * back + 1.6 * forward) * mix(1.0, focus, 0.7);
    }
    radiance += glow * mix(2.2, 3.4, d.reefGlow.w) + albedo * workLight(vRelative);
    radiance += d.reefAura.rgb * d.reefAura.w * (0.35 + 0.65 * pow(1.0 - nv, 2.0)) * (0.45 + 0.55 * clamp(dot(n, up), 0.0, 1.0));
    vec3 matDiff = albedo * (1.0 - metallic) * (1.0 - glowing) * d.specimenTint.rgb;
    if (debugMode != 0) {
      vec3 cHue = 0.18 + 0.78 * fract(vec3(0.61803399, 0.37319, 0.78723) * float(cl.debugId + 1u));
      float triShade = 0.72 + 0.28 * fract(float(triId) * 0.381966);
      radiance = cHue * triShade;
    }
    imageStore(outSceneColor, px, vec4(radiance, 1.0));
    imageStore(outSceneAlbedo, px, vec4(matDiff, max(2.0 / 255.0, roughness)));
    imageStore(outSceneNormal, px, vec4(encodeMaterialNormal(n), 0.0, 0.0));
    return;
  }

  float transmission = 0.0;
  vec3 up = normalize(propUp);
  float above = max(0.001, dot(vRelative - propFootRel, up)), weatherF0 = 1.0;
  WeatherSample weather = weatheringAt(SurfaceQuery(vRelative, n, up, above,
      vRelative - up * above, weatherKind, 1.0 - ao, footprint));
  if (weatherKind >= 0) applyWeathering(albedo, roughness, n, weatherF0, weather, weatherKind);
  else {
    albedo *= 1.0 - 0.28 * weather.wet * (1.0 - metallic);
    roughness = mix(roughness, min(roughness, 0.22), 0.75 * weather.wet);
  }
  float honey = 0.0;
  if (forestHabitat) {
    float green = smoothstep(0.002, 0.030, albedo.g - max(albedo.r * 0.92, albedo.b)) *
                  smoothstep(-0.05, 0.52, dot(n, up));
    float crimson = smoothstep(0.010, 0.055, albedo.r - max(albedo.g, albedo.b));
    if (waxyLeaves) {
      albedo *= mix(vec3(1.0), vec3(1.12, 1.32, 0.96), green);
      albedo *= mix(vec3(1.0), vec3(1.32, 0.86, 0.88), crimson * 0.82);
      roughness = mix(roughness, min(roughness, 0.10 + 0.12 * orm.g), green);
    } else if (mossyProp) {
      vec3 velvetMoss = mix(vec3(0.048, 0.138, 0.020), vec3(0.145, 0.285, 0.038), clamp(albedo.g * 8.0, 0.0, 1.0));
      albedo *= mix(vec3(1.28, 1.20, 1.10), vec3(1.12, 1.62, 0.82), green);
      albedo = mix(albedo, velvetMoss, green * 0.55);
      roughness = mix(roughness, max(roughness, 0.78 - 0.10 * weather.wet), green);
    }
    if (nectarBell) {
      honey = smoothstep(0.015, 0.095, albedo.r - albedo.b) * smoothstep(0.08, 0.34, vNormHeight);
      albedo = mix(albedo, albedo * vec3(1.52, 1.26, 0.56), honey);
      roughness = mix(roughness, 0.22, honey);
    }
  }
  float iceScatter = 0.0;
  float frostMask = 0.0;
  if (highlandsHabitat) {
    float upFace = clamp(dot(n, up), 0.0, 1.0);
    if (glacialIce) {
      iceScatter = clamp(mix(0.35, 0.85, ormExtra), 0.0, 1.0);
      float snowCap = smoothstep(0.44, 0.82, upFace) * (1.0 - 0.35 * iceScatter);
      float lum = smoothstep(0.08, 0.58, dot(albedo, vec3(0.3, 0.5, 0.2)));
      vec3 glacialCore = mix(vec3(0.08, 0.24, 0.36), vec3(0.38, 0.64, 0.78), lum);
      albedo = mix(albedo * vec3(0.86, 0.96, 1.04), glacialCore, 0.30 * iceScatter);
      albedo = mix(albedo, vec3(0.92, 0.96, 0.99), clamp(snowCap * 0.85 + 0.16 * lum, 0.0, 1.0));
      roughness = mix(clamp(roughness, 0.14, 0.48), 0.18, 0.45 * iceScatter * (1.0 - snowCap));
      roughness = mix(roughness, 0.66, snowCap);
    } else if (frostBasalt) {
      frostMask = clamp(ormExtra, 0.0, 1.0);
      float frostCap = clamp(frostMask * 0.85 + smoothstep(0.76, 0.96, upFace) * 0.22 * smoothstep(0.35, 0.75, frostMask + 0.35), 0.0, 1.0);
      float darkRock = 1.0 - smoothstep(0.18, 0.45, dot(albedo, vec3(0.3, 0.5, 0.2)));
      albedo *= mix(1.0, 0.80, darkRock * (1.0 - frostCap));
      albedo = mix(albedo, vec3(0.86, 0.91, 0.96), frostCap * 0.68);
      roughness = mix(roughness, 0.54, frostCap * 0.55);
    } else if (alpineFlora) {
      transmission = max(transmission, 0.26);
      float frostTip = smoothstep(0.55, 0.92, upFace) * smoothstep(0.42, 0.88, vNormHeight);
      albedo = mix(albedo, albedo * 1.12 + vec3(0.03, 0.035, 0.045), frostTip * 0.22);
    }
  }
  if (desertHabitat) {
    if (desertSandBank) {
      if (desertStrata) {
        float bedAlt = propAltitude + dot(vRelative - propFootRel, up);
        albedo = ergStrata(albedo, bedAlt, vLocalPos, vNormHeight, localSpan);
      }
      float baseBank = smoothstep(0.26, 0.0, vNormHeight) * smoothstep(-0.15, 0.65, dot(n, up));
      float ledgeDust = smoothstep(0.52, 0.94, dot(n, up)) * smoothstep(0.05, 0.35, vNormHeight) * 0.38;
      float bank = clamp(baseBank * 0.72 + ledgeDust, 0.0, 0.78);
      vec3 sandTint = vec3(0.52, 0.29, 0.115);
      albedo = mix(albedo, sandTint, bank);
      roughness = mix(roughness, 0.78, bank);
    }
    if (desertCrystal) {
      roughness = mix(roughness, min(roughness, 0.24 + 0.14 * orm.g), 0.72);
    }
  }

  vec3 view = normalize(-vRelative);
  vec3 halfway = normalize(view + sun);
  float NoL = max(dot(n, sun), 0.0);
  float NoV = clamp(dot(n, view), 1e-4, 1.0);
  float NoH = max(dot(n, halfway), 0.0);
  float VoH = max(dot(view, halfway), 0.0);
  float a = max(roughness * roughness, 0.0025);

  vec3 f0 = mix(vec3(0.04 * weatherF0), albedo, metallic);
  vec3 diffuseColor = albedo * (1.0 - metallic);
  vec2 dfg = textureLod(iblBRDF, vec2(NoV, roughness), 0.0).rg;
  vec3 energyComp = 1.0 + f0 * (1.0 / max(dfg.x + dfg.y, 0.14) - 1.0);

  vec3 F = fresnelSchlick(f0, VoH);
  vec3 specDirect = F * PI * distributionGGX(NoH, a) * visibilityGGX(NoV, NoL, a) * energyComp;
  vec3 direct = (diffuseColor * (1.0 - F) + specDirect) * NoL;

  float signedNoL = dot(n, sun);
  float csmLit = terrainShadow(vRelative, flatN, up, propAltitude);
  float heroLit = sampleHeroShadowVis(vRelative, flatN, sun);
  float lit = min(csmLit, heroLit);

  vec3 sunCol = sunColorAt(up, propAltitude);
  float sunUp = smoothstep(-0.05, 0.28, dot(up, sun));

  vec3 mirror = f0 * dfg.x + dfg.y;
  float specOcc = clamp(pow(NoV + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
  vec3 skyDiff = skyIrradiance(n, up, sun);
  vec3 skySpec = nightMirror(skyReflection(reflect(-view, n), up, sun, roughness), up);
  float sideAndDown = clamp(0.62 - 0.52 * dot(n, up), 0.0, 1.0);
  vec3 terrainBounce = sunCol * vec3(0.28, 0.21, 0.15) * (0.55 * sideAndDown * sunUp);
  vec3 fillSky = skyIrradiance(up, up, sun) * (0.28 * sideAndDown);
  float contactAO = 1.0;
  float specBoost = 1.15;
  if (forestHabitat) {
    skyDiff *= mix(0.76, 1.12, ao);
    terrainBounce *= 0.56;
    fillSky *= 0.68;
    contactAO = mix(0.48, 1.0, smoothstep(0.0, 0.18, vNormHeight)) * (0.82 + 0.18 * ao);
    specOcc *= mix(0.64, 1.0, contactAO);
    specBoost = waxyLeaves ? 1.78 : 1.50;
  } else if (highlandsHabitat) {
    contactAO = mix(glacialIce ? 0.72 : 0.42, 1.0, smoothstep(0.0, 0.20, vNormHeight)) * (0.82 + 0.18 * ao);
    terrainBounce *= glacialIce ? 0.35 : 0.48;
    fillSky *= glacialIce ? 0.85 : 0.55;
    specBoost = glacialIce ? 1.55 : 1.25;
  } else if (desertHabitat) {
    terrainBounce *= vec3(2.10, 1.75, 1.25);
    contactAO = mix(0.42, 1.0, smoothstep(0.0, 0.24, vNormHeight)) * (0.78 + 0.22 * ao);
    specOcc *= mix(0.65, 1.0, contactAO);
    specBoost = desertCrystal ? 1.65 : 1.05;
  }
  vec3 ambient = diffuseColor * (1.0 - mirror) * (skyDiff + terrainBounce + fillSky) * ao * contactAO
               + mirror * energyComp * skySpec * specOcc * specBoost;
  if (forestHabitat && mossyProp) {
    float upWrap = smoothstep(-0.20, 0.72, dot(n, up));
    ambient += max(diffuseColor, vec3(0.020, 0.026, 0.015)) *
               skyIrradiance(up, up, sun) * (0.20 + 0.42 * upWrap) * (0.45 + 0.55 * ao);
  }

  vec3 sss = vec3(0.0);
  if (transmission > 0.001) {
    float wrapBack = max(dot(-n, sun), 0.0) * 0.75 + 0.25 * max(dot(up, sun), 0.0);
    float forwardScatter = 0.42 + 0.58 * pow(max(dot(-sun, view), 0.0), 2.0);
    float back = transmission * wrapBack * forwardScatter;
    float canopySun = mix(0.45, 1.0, csmLit) * sunUp;
    vec3 sssTint = mix(vec3(1.22, 1.06, 0.68), vec3(1.85, 0.78, 0.62), smoothstep(0.01, 0.05, albedo.r - albedo.g));
    sss += (albedo + vec3(0.035, 0.018, 0.012)) * sssTint * sunCol * canopySun * back * (0.60 + 0.40 * ao);
    sss += skyIrradiance(up, up, sun) * (albedo + vec3(0.02, 0.014, 0.01)) * (0.55 + 0.45 * ao)
         * (1.45 * transmission) * vec3(1.12, 1.16, 0.92);
  }

  vec3 emissive = textureGrad(emissiveMap, vUV, uvDx, uvDy).rgb * d.emissiveHeight.xyz;
  vec3 radiance = direct * sunCol * lit + ambient + sss + emissive;
  radiance += headlampSurface(vRelative, n, view, albedo, roughness, f0);
  if (honey > 0.0) {
    float rim = pow(1.0 - NoV, 1.85);
    float forwardBell = pow(max(dot(view, -sun), 0.0), 2.6);
    radiance += vec3(1.28, 0.58, 0.065) * honey * (0.38 + 1.15 * rim + 0.75 * forwardBell) *
                (skyIrradiance(up, up, sun) * 1.25 + sunCol * lit * (0.45 + max(-signedNoL, 0.0)));
    radiance += vec3(0.42, 0.18, 0.018) * honey * (0.55 + 0.45 * rim);
  }
  if (iceScatter > 0.001) {
    float wrapIce = max(0.0, (signedNoL + 0.52) / 1.52) - NoL;
    float backIce = pow(max(dot(view, -sun), 0.0), 3.5) * (1.0 - NoL);
    float fresnelRim = pow(1.0 - NoV, 2.8);
    vec3 iceGlow = vec3(0.07, 0.28, 0.46) * (wrapIce * 0.42 + backIce * 0.68 + fresnelRim * 0.18);
    radiance += iceScatter * iceGlow * (sunCol * (0.28 + 0.72 * lit) + skyIrradiance(up, up, sun) * 0.55) * ao;
    radiance += iceScatter * vec3(0.012, 0.075, 0.14) * skyIrradiance(up, up, sun) * (1.0 - ao * 0.50);
  }
  if (frostMask > 0.05 && localSpan < 0.08) {
    vec3 cell = floor(vLocalPos * 28.0);
    vec3 h3 = fract(sin(vec3(dot(cell, vec3(12.9898, 78.233, 37.719)),
                             dot(cell, vec3(39.346, 11.135, 83.155)),
                             dot(cell, vec3(73.156, 52.235, 9.151)))) * 43758.5453);
    vec3 crystalN = normalize(n + (h3 - 0.5) * 0.9);
    float glint = pow(max(dot(crystalN, halfway), 0.0), 420.0) * (1.0 - smoothstep(0.015, 0.08, localSpan));
    radiance += vec3(3.2, 3.6, 4.1) * frostMask * glint * NoL * lit * sunCol;
  }
  if (forestHabitat) {
    vec3 dome = skyIrradiance(up, up, sun);
    float haze = (1.0 - exp(-length(vRelative) * 0.00034)) * (0.16 + 0.16 * rainWetness);
    radiance = mix(radiance, dome * vec3(0.65, 0.78, 0.76), haze);
  } else if (highlandsHabitat) {
    float distM = length(vRelative);
    float haze = (1.0 - exp(-distM * 0.00004)) * smoothstep(1100.0, 2800.0, distM);
    vec3 alpineAirCol = skyIrradiance(up, up, sun) * vec3(0.78, 0.86, 0.96);
    radiance = mix(radiance, alpineAirCol, haze * 0.14);
  } else if (desertHabitat) {
    if (desertCrystal) {
      float rim = pow(1.0 - NoV, 2.6);
      vec3 glintCol = mix(vec3(0.75, 0.95, 0.92), vec3(1.15, 0.74, 0.24), smoothstep(0.02, 0.12, albedo.r - albedo.b));
      radiance += glintCol * rim * (0.28 * sunUp * (0.35 + 0.65 * lit));
    }
    vec3 dome = skyIrradiance(up, up, sun);
    float haze = (1.0 - exp(-length(vRelative) * 0.00024)) * 0.48 * sunUp;
    radiance = mix(radiance, mix(dome, vec3(0.84, 0.69, 0.48), 0.58), haze);
  }

  if (debugMode != 0) {
    vec3 cHue = 0.18 + 0.78 * fract(vec3(0.61803399, 0.37319, 0.78723) * float(cl.debugId + 1u));
    float triShade = 0.72 + 0.28 * fract(float(triId) * 0.381966);
    vec3 col = cHue * triShade;
    // Subtle 8x8 tile edge accent to make compute tile boundaries visible.
    if (gl_LocalInvocationID.x == 0u || gl_LocalInvocationID.y == 0u)
      col = mix(col, vec3(0.04, 0.05, 0.06), 0.22);
    radiance = col;
  }

  imageStore(outSceneColor, px, vec4(radiance, 1.0));
  imageStore(outSceneAlbedo, px, vec4(diffuseColor, max(2.0 / 255.0, roughness)));
  imageStore(outSceneNormal, px, vec4(encodeMaterialNormal(n), 0.0, 0.0));
}
)GLSL";

struct SubmeshClusters {
  GLuint cmdBuf = 0;
  GLuint meshletEbo = 0;
  GLuint meshletDescBuf = 0;
  GLuint meshletVertBuf = 0;
  GLuint meshletTriBuf = 0;
  bool hasMeshlets = false;
  GLsizei clusterCount = 0;
  std::vector<uint32_t> firstIndices;
  SubmeshClusters() = default;
  SubmeshClusters(uint32_t firstIndex, uint32_t indexCount) {
    uint32_t tris = indexCount / 3u;
    uint32_t n = (tris + kMaxTrisPerCluster - 1u) / kMaxTrisPerCluster;
    clusterCount = GLsizei(n);
    std::vector<DrawElementsIndirectCommand> cmds;
    cmds.reserve(n);
    firstIndices.reserve(n);
    for (uint32_t c = 0; c < n; ++c) {
      uint32_t triOff = c * kMaxTrisPerCluster;
      uint32_t triCnt = std::min(kMaxTrisPerCluster, tris - triOff);
      uint32_t idxOff = firstIndex + triOff * 3u;
      firstIndices.push_back(idxOff);
      cmds.push_back({triCnt * 3u, 1u, idxOff, 0, 0});
    }
    glCreateBuffers(1, &cmdBuf);
    glNamedBufferData(cmdBuf,
                      GLsizeiptr(cmds.size() * sizeof(DrawElementsIndirectCommand)),
                      cmds.data(), GL_STATIC_DRAW);
  }
  SubmeshClusters(const float *positions, size_t vertexCount,
                  size_t positionStride, const uint32_t *indices,
                  uint32_t firstIndex, uint32_t indexCount) {
    auto data = cluster::buildMeshlets(positions, vertexCount, positionStride,
                                       indices + firstIndex, indexCount);
    clusterCount = GLsizei(data.meshlets.size());
    firstIndices = std::move(data.firstIndices);
    if (data.meshlets.empty())
      return;
    std::vector<DrawElementsIndirectCommand> cmds;
    cmds.reserve(data.meshlets.size());
    for (size_t c = 0; c < data.meshlets.size(); ++c) {
      cmds.push_back(
          {data.meshlets[c].triangleCount * 3u, 1u, firstIndices[c], 0, 0});
    }
    glCreateBuffers(1, &cmdBuf);
    glNamedBufferData(cmdBuf,
                      GLsizeiptr(cmds.size() * sizeof(DrawElementsIndirectCommand)),
                      cmds.data(), GL_STATIC_DRAW);
    glCreateBuffers(1, &meshletEbo);
    glNamedBufferData(meshletEbo,
                      GLsizeiptr(data.flatIndices.size() * sizeof(uint32_t)),
                      data.flatIndices.data(), GL_STATIC_DRAW);
    glCreateBuffers(1, &meshletDescBuf);
    glNamedBufferData(
        meshletDescBuf,
        GLsizeiptr(data.meshlets.size() * sizeof(cluster::MeshletDesc)),
        data.meshlets.data(), GL_STATIC_DRAW);
    glCreateBuffers(1, &meshletVertBuf);
    glNamedBufferData(meshletVertBuf,
                      GLsizeiptr(data.vertices.size() * sizeof(uint32_t)),
                      data.vertices.data(), GL_STATIC_DRAW);
    glCreateBuffers(1, &meshletTriBuf);
    glNamedBufferData(
        meshletTriBuf,
        GLsizeiptr(data.packedTriangles.size() * sizeof(uint32_t)),
        data.packedTriangles.data(), GL_STATIC_DRAW);
    hasMeshlets = true;
  }
  SubmeshClusters(const SubmeshClusters &) = delete;
  SubmeshClusters &operator=(const SubmeshClusters &) = delete;
  ~SubmeshClusters() {
    for (GLuint b :
         {cmdBuf, meshletEbo, meshletDescBuf, meshletVertBuf, meshletTriBuf})
      if (b)
        glDeleteBuffers(1, &b);
  }
};

struct BatchKey {
  GLuint vbo = 0;
  GLuint ebo = 0;
  GLuint albedoTex = 0;
  GLuint normalTex = 0;
  GLuint ormTex = 0;
  GLuint emissiveTex = 0;
  bool operator<(const BatchKey &o) const {
    return std::tie(vbo, ebo, albedoTex, normalTex, ormTex, emissiveTex) <
           std::tie(o.vbo, o.ebo, o.albedoTex, o.normalTex, o.ormTex,
                    o.emissiveTex);
  }
};

struct RasterSubmit {
  GLuint vao = 0;
  GLuint vbo = 0;
  GLuint originalEbo = 0;
  GLuint drawEbo = 0;
  GLuint cmdBuf = 0;
  GLuint meshletDescBuf = 0;
  GLuint meshletVertBuf = 0;
  GLuint meshletTriBuf = 0;
  bool hasMeshlets = false;
  GLsizei clusterCount = 0;
  uint32_t baseClusterSlot = 0;
  Matrix modelRel{};
  float habitatFade = 1.f;
  bool doubleSided = false;
  const cluster::GpuDag *dag = nullptr;
};

struct FrameStats {
  uint32_t draws = 0;
  uint32_t clusters = 0;
  uint32_t batches = 0;
  Backend backend = Backend::ComputeMDI;
  MeshShaderApi meshApi = MeshShaderApi::None;
  double rasterMs = 0.0;
  double classifyMs = 0.0;
  double resolveMs = 0.0;
};

class Renderer {
  std::unique_ptr<Program> rasterOpaque;
  std::unique_ptr<Program> rasterDither;
  std::unique_ptr<Program> meshRasterOpaque;
  std::unique_ptr<Program> meshRasterDither;
  std::unique_ptr<Program> classify;
  std::unique_ptr<Program> resolve;

  MeshShaderPref meshPref = meshShaderPrefFromEnv();
  MeshShaderCaps meshCaps{};
  bool meshCapsProbed = false;
  bool meshProgramsFailed = false;
  bool useIndirectMeshTasks = false;
  GLuint emptyVao = 0;
  GLuint meshIndirectBuf = 0;
  size_t meshIndirectCap = 0;
  GLuint meshDrawParamsBuf = 0;
  size_t meshDrawParamsCap = 0;
  size_t meshDrawParamStride = 256u;

  GLuint visTex = 0;
  GLuint visFbo = 0;
  GLuint attachedDepth = 0;
  int width = 0, height = 0;

  GLuint clusterBuf = 0, drawBuf = 0, dispatchBuf = 0, tileListBuf = 0;
  size_t clusterCap = 0, drawCap = 0, dispatchCap = 0, tileListCap = 0;

  std::vector<ClusterRecord> frameClusters;
  std::vector<DrawRecord> frameDraws;
  std::vector<BatchKey> frameBatches;
  std::map<BatchKey, uint32_t> batchLookup;
  std::vector<RasterSubmit> frameSubmits;

  using SubmeshCacheKey = std::pair<const pbr_asset::GpuAsset *, uint32_t>;
  std::map<std::weak_ptr<pbr_asset::GpuAsset>,
           std::map<uint32_t, std::unique_ptr<SubmeshClusters>>,
           std::owner_less<std::weak_ptr<pbr_asset::GpuAsset>>>
      submeshClusters;

  GLuint queries[4]{};
  bool profile = false;
  FrameStats lastStats{};

  void ensureMeshCaps() {
    if (meshCapsProbed)
      return;
    meshCaps = probeMeshShaderCaps();
    meshCapsProbed = true;
  }

  void ensureMeshPrograms() {
    ensureMeshCaps();
    if (meshPref != MeshShaderPref::Auto || !meshCaps.supported() ||
        meshRasterOpaque || meshProgramsFailed)
      return;
    try {
      const std::string ts = meshTaskShaderSource(meshCaps.api);
      const std::string ms = meshShaderSource(meshCaps.api);
      const std::string fsOpaque = meshFragmentSource(meshCaps.api, false);
      const std::string fsDither = meshFragmentSource(meshCaps.api, true);
      meshRasterOpaque =
          buildMeshProgram("visbuf-mesh-raster-opaque",
                           meshCaps.taskShaderStage(),
                           meshCaps.meshShaderStage(), ts, ms, fsOpaque);
      meshRasterDither =
          buildMeshProgram("visbuf-mesh-raster-dither",
                           meshCaps.taskShaderStage(),
                           meshCaps.meshShaderStage(), ts, ms, fsDither);
      if (!emptyVao)
        glCreateVertexArrays(1, &emptyVao);
      if (!meshIndirectBuf)
        glCreateBuffers(1, &meshIndirectBuf);
      if (!meshDrawParamsBuf)
        glCreateBuffers(1, &meshDrawParamsBuf);
      GLint ssboAlign = 256;
      glGetIntegerv(GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT, &ssboAlign);
      size_t align = size_t(std::max(ssboAlign, 16));
      meshDrawParamStride =
          ((sizeof(MeshDrawParams) + align - 1u) / align) * align;
    } catch (const std::exception &e) {
      meshRasterOpaque.reset();
      meshRasterDither.reset();
      meshProgramsFailed = true;
      if (std::getenv("OUTCROP_STRICT_SHADER_LOG"))
        throw;
      std::fprintf(stderr,
                   "visbuf: %s program build failed (%s); falling back to "
                   "ComputeMDI\n",
                   meshCaps.apiName(), e.what());
    }
  }

  void ensurePrograms() {
    if (!rasterOpaque) {
      rasterOpaque = buildProgram("visbuf-raster-opaque", rasterVertexSource,
                                  rasterFragmentOpaqueSource);
      rasterDither = buildProgram("visbuf-raster-dither", rasterVertexSource,
                                  rasterFragmentDitherSource);
      classify = buildProgram("visbuf-classify.comp", classifyComputeSource);
      resolve = buildProgram("visbuf-resolve.comp", resolveComputeSource);
      glCreateBuffers(1, &clusterBuf);
      glCreateBuffers(1, &drawBuf);
      glCreateBuffers(1, &dispatchBuf);
      glCreateBuffers(1, &tileListBuf);
      profile = hiz::flag("OUTCROP_VISBUF_PROFILE");
      if (profile)
        glGenQueries(4, queries);
    }
    ensureMeshPrograms();
  }

  static void computeObjectCullingParams(const Matrix &model, float &boundScale,
                                         V3 &eyeObject, float &mirror) {
    std::array<V3, 3> axis{};
    for (int k = 0; k < 3; ++k)
      axis[k] = {model.e[4 * k], model.e[4 * k + 1], model.e[4 * k + 2]};
    float scale2 = 0.f;
    for (auto a : axis)
      scale2 = std::max(scale2, std::abs(dot(a, axis[0])) +
                                    std::abs(dot(a, axis[1])) +
                                    std::abs(dot(a, axis[2])));
    boundScale = std::sqrt(scale2);
    V3 shift{-model.e[12], -model.e[13], -model.e[14]};
    float det = dot(axis[0], cross(axis[1], axis[2]));
    eyeObject = {};
    if (det != 0.f)
      eyeObject = V3{dot(shift, cross(axis[1], axis[2])),
                     dot(axis[0], cross(shift, axis[2])),
                     dot(axis[0], cross(axis[1], shift))} *
                  (1.f / det);
    mirror = det > 0.f ? 1.f : (det < 0.f ? -1.f : 0.f);
  }

  void ensureTarget(int w, int h, GLuint depthTex) {
    if (w != width || h != height) {
      width = w;
      height = h;
      if (visTex)
        glDeleteTextures(1, &visTex);
      glCreateTextures(GL_TEXTURE_2D, 1, &visTex);
      glTextureStorage2D(visTex, 1, GL_R32UI, width, height);
      glTextureParameteri(visTex, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
      glTextureParameteri(visTex, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
      glTextureParameteri(visTex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
      glTextureParameteri(visTex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
      if (!visFbo)
        glCreateFramebuffers(1, &visFbo);
      glNamedFramebufferTexture(visFbo, GL_COLOR_ATTACHMENT0, visTex, 0);
      attachedDepth = 0;
    }
    if (attachedDepth != depthTex) {
      glNamedFramebufferTexture(visFbo, GL_DEPTH_ATTACHMENT, depthTex, 0);
      attachedDepth = depthTex;
    }
  }

  static void ensureBuffer(GLuint buf, size_t &cap, size_t bytes,
                           GLenum usage) {
    if (bytes > cap) {
      cap = std::max(bytes, cap * 2u);
      glNamedBufferData(buf, GLsizeiptr(cap), nullptr, usage);
    }
  }

public:
  bool debugMode = false;

  Renderer() : debugMode(hiz::flag("OUTCROP_VISBUF_DEBUG")) {}
  Renderer(const Renderer &) = delete;
  ~Renderer() {
    if (visFbo)
      glDeleteFramebuffers(1, &visFbo);
    if (visTex)
      glDeleteTextures(1, &visTex);
    if (emptyVao)
      glDeleteVertexArrays(1, &emptyVao);
    for (GLuint b : {clusterBuf, drawBuf, dispatchBuf, tileListBuf,
                     meshIndirectBuf, meshDrawParamsBuf})
      if (b)
        glDeleteBuffers(1, &b);
    if (queries[0])
      glDeleteQueries(4, queries);
  }

  void setMeshShaderPreference(MeshShaderPref pref) {
    meshPref = pref;
    if (pref == MeshShaderPref::Auto && meshCapsProbed && meshCaps.supported())
      ensureMeshPrograms();
  }
  MeshShaderPref meshShaderPreference() const noexcept { return meshPref; }
  void setUseIndirectMeshTasks(bool indirect) noexcept {
    useIndirectMeshTasks = indirect;
  }

  const MeshShaderCaps &meshShaderCaps() {
    ensureMeshCaps();
    return meshCaps;
  }

  Backend resolveBackend() {
    ensureMeshPrograms();
    return (meshPref == MeshShaderPref::Auto && meshCaps.supported() &&
            meshRasterOpaque != nullptr)
               ? Backend::MeshShader
               : Backend::ComputeMDI;
  }

  Backend activeBackend() const noexcept {
    return (meshPref == MeshShaderPref::Auto && meshCaps.supported() &&
            meshRasterOpaque != nullptr)
               ? Backend::MeshShader
               : Backend::ComputeMDI;
  }

  const char *activeBackendName() { return backendName(resolveBackend()); }
  const char *activeBackendApi() {
    return resolveBackend() == Backend::MeshShader ? meshCaps.apiName()
                                                   : "None";
  }

  void beginFrame() {
    frameClusters.clear();
    frameDraws.clear();
    frameBatches.clear();
    batchLookup.clear();
    frameSubmits.clear();
    for (auto it = submeshClusters.begin(); it != submeshClusters.end();) {
      if (it->first.expired())
        it = submeshClusters.erase(it);
      else
        ++it;
    }
  }

  bool canAcceptBatch(const BatchKey &key) const {
    return batchLookup.count(key) > 0 || frameBatches.size() < kMaxBatches;
  }

  uint32_t findOrAddBatch(const BatchKey &key) {
    auto it = batchLookup.find(key);
    if (it != batchLookup.end())
      return it->second;
    uint32_t id = uint32_t(frameBatches.size());
    frameBatches.push_back(key);
    batchLookup.emplace(key, id);
    return id;
  }

  const SubmeshClusters &
  getSubmeshClusters(const std::shared_ptr<pbr_asset::GpuAsset> &asset,
                     uint32_t submeshIndex) {
    auto &slot = submeshClusters[asset][submeshIndex];
    if (!slot) {
      const auto &pkg = asset->pkg;
      const auto &sm = pkg.submeshes[submeshIndex];
      if (!pkg.vertices.empty() && !pkg.indices.empty() &&
          sm.firstIndex + sm.indexCount <= pkg.indices.size()) {
        slot = std::make_unique<SubmeshClusters>(
            &pkg.vertices[0].pos.x, pkg.vertices.size(),
            sizeof(pbr_asset::PbrVertex), pkg.indices.data(), sm.firstIndex,
            sm.indexCount);
      } else {
        slot = std::make_unique<SubmeshClusters>(sm.firstIndex, sm.indexCount);
      }
    }
    return *slot;
  }

  bool enqueueDraw(const std::shared_ptr<pbr_asset::GpuAsset> &asset,
                   uint32_t submeshIndex, const DrawRecord &drawRec,
                   const Matrix &modelRel, float habitatFade, bool doubleSided,
                   GLuint albedoTex, GLuint normalTex, GLuint ormTex,
                   GLuint emissiveTex, const cluster::GpuDag *dag = nullptr) {
    const std::vector<uint32_t> *firsts = nullptr;
    GLuint drawEbo = 0;
    GLuint cmdBuf = 0;
    GLuint mDescBuf = 0, mVertBuf = 0, mTriBuf = 0;
    bool hasMeshlets = false;
    GLsizei count = 0;
    if (dag) {
      drawEbo = dag->indicesId();
      firsts = &dag->nodeFirstIndices();
      cmdBuf = dag->commandsId();
      mDescBuf = dag->meshletDescId();
      mVertBuf = dag->meshletVertId();
      mTriBuf = dag->meshletTriId();
      hasMeshlets = dag->hasMeshlets();
      count = dag->nodeCount();
    } else {
      const auto &sc = getSubmeshClusters(asset, submeshIndex);
      drawEbo = sc.meshletEbo ? sc.meshletEbo : asset->elementsId();
      firsts = &sc.firstIndices;
      cmdBuf = sc.cmdBuf;
      mDescBuf = sc.meshletDescBuf;
      mVertBuf = sc.meshletVertBuf;
      mTriBuf = sc.meshletTriBuf;
      hasMeshlets = sc.hasMeshlets;
      count = sc.clusterCount;
    }
    if (count <= 0)
      return true;
    BatchKey key{asset->verticesId(), drawEbo, albedoTex, normalTex, ormTex,
                 emissiveTex};
    if (!canAcceptBatch(key))
      return false;
    if (frameClusters.size() + size_t(count) > kMaxClusterSlots)
      return false;

    uint32_t batchId = findOrAddBatch(key);
    uint32_t drawIdx = uint32_t(frameDraws.size());
    frameDraws.push_back(drawRec);
    uint32_t baseSlot = uint32_t(frameClusters.size());
    frameClusters.reserve(frameClusters.size() + size_t(count));
    for (GLsizei c = 0; c < count; ++c) {
      frameClusters.push_back(
          {(*firsts)[size_t(c)], drawIdx, batchId, baseSlot + uint32_t(c)});
    }
    frameSubmits.push_back({asset->vaoId(), asset->verticesId(),
                            asset->elementsId(), drawEbo, cmdBuf, mDescBuf,
                            mVertBuf, mTriBuf, hasMeshlets, count, baseSlot,
                            modelRel, habitatFade, doubleSided, dag});
    return true;
  }

  bool empty() const { return frameSubmits.empty(); }
  GLuint visibilityTexture() const { return visTex; }
  const FrameStats &stats() const { return lastStats; }

  void execute(const Targets &targets, const RenderFrame &frame,
               const Matrix &proj, const SurfaceLighting &light,
               GLuint heroShadowTex, const Matrix &heroLightVP,
               float heroShadowTexel, Program *selectClusters = nullptr,
               float clusterFocal = 0.f,
               const hiz::Pyramid *history = nullptr,
               gpu_prof::GpuProfiler *prof = nullptr) {
    if (frameSubmits.empty())
      return;
    ensurePrograms();
    ensureTarget(targets.width, targets.height, targets.sceneDepth);

    const Backend backend = activeBackend();
    if (prof) {
      prof->setVmpBackend(
          backendName(backend),
          backend == Backend::MeshShader ? meshCaps.apiName() : "None");
    }

    const uint32_t numClusters = uint32_t(frameClusters.size());
    const uint32_t numDraws = uint32_t(frameDraws.size());
    const uint32_t numBatches = uint32_t(frameBatches.size());
    const uint32_t tilesX = (uint32_t(width) + kTileSize - 1u) / kTileSize;
    const uint32_t tilesY = (uint32_t(height) + kTileSize - 1u) / kTileSize;
    const uint32_t numTiles = tilesX * tilesY;

    ensureBuffer(clusterBuf, clusterCap, numClusters * sizeof(ClusterRecord),
                 GL_STREAM_DRAW);
    glNamedBufferSubData(clusterBuf, 0,
                         GLsizeiptr(numClusters * sizeof(ClusterRecord)),
                         frameClusters.data());
    ensureBuffer(drawBuf, drawCap, numDraws * sizeof(DrawRecord),
                 GL_STREAM_DRAW);
    glNamedBufferSubData(drawBuf, 0, GLsizeiptr(numDraws * sizeof(DrawRecord)),
                         frameDraws.data());

    std::vector<GLuint> initDispatch(size_t(numBatches) * 3u);
    for (uint32_t b = 0; b < numBatches; ++b) {
      initDispatch[b * 3u + 0u] = 0u;
      initDispatch[b * 3u + 1u] = 1u;
      initDispatch[b * 3u + 2u] = 1u;
    }
    ensureBuffer(dispatchBuf, dispatchCap,
                 initDispatch.size() * sizeof(GLuint), GL_DYNAMIC_COPY);
    glNamedBufferSubData(dispatchBuf, 0,
                         GLsizeiptr(initDispatch.size() * sizeof(GLuint)),
                         initDispatch.data());

    ensureBuffer(tileListBuf, tileListCap,
                 size_t(numBatches) * size_t(numTiles) * sizeof(GLuint),
                 GL_DYNAMIC_COPY);

    // ------------------------------------------------------------------
    // Pass 1: Hardware R32UI Visibility Buffer Raster Pass (zero shading)
    // ------------------------------------------------------------------
    {
      gpu_prof::GpuProfiler::Scope s(prof, "visbuf_raster");
      if (profile)
        glQueryCounter(queries[0], GL_TIMESTAMP);

      // Run C6 DAG compute selectors before binding the visbuf framebuffer so
      // compute culling writes indirect commands cleanly.
      if (selectClusters) {
        for (const auto &sub : frameSubmits) {
          if (sub.dag) {
            sub.dag->select(*selectClusters, frame, sub.modelRel,
                            targets.sceneDepth, clusterFocal, !sub.doubleSided,
                            1.f, history);
          }
        }
        if (backend == Backend::MeshShader)
          glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
      }

      const GLuint zero = 0u;
      glClearTexImage(visTex, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, &zero);

      glBindFramebuffer(GL_FRAMEBUFFER, visFbo);
      glViewport(0, 0, width, height);
      const GLenum visDrawBuf = GL_COLOR_ATTACHMENT0;
      glDrawBuffers(1, &visDrawBuf);
      glEnable(GL_DEPTH_TEST);
      glDepthFunc(sceneDepthFunc(frame));
      glDepthMask(GL_TRUE);
      glDisable(GL_BLEND);
      glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

      const Matrix vp = hiz::viewProj(frame);
      const bool useHizHistory =
          frame.reversedZ && history && history->ready();

      auto setupComputeMdi = [&](Program &p) {
        p.use();
        p.set("projection", proj);
        p.set("forwardDir", frame.forward);
        p.set("rightDir", frame.right);
        p.set("upDir", frame.up);
      };
      auto setupMeshShader = [&](Program &p) {
        p.use();
        p.set("projection", proj);
        p.set("forwardDir", frame.forward);
        p.set("rightDir", frame.right);
        p.set("upDir", frame.up);
        p.set("vp", vp);
        p.set("nearPlane", frame.nearZ);
        if (useHizHistory)
          history->bind(p, frame);
        else
          p.set("hizValid", 0);
      };

      // Bulk-upload aligned per-draw parameters for the Task+Mesh+Frag pipeline
      // (zero per-draw glUniform* calls; guarantees driver-invariant updates
      // across both GL_EXT_mesh_shader Mesa and GL_NV_mesh_shader NVIDIA).
      if (backend == Backend::MeshShader && meshDrawParamsBuf) {
        std::vector<uint8_t> paramBytes(
            frameSubmits.size() * meshDrawParamStride, 0u);
        for (size_t i = 0; i < frameSubmits.size(); ++i) {
          const auto &sub = frameSubmits[i];
          MeshDrawParams mp{};
          mp.modelRel = sub.modelRel.e;
          V3 eyeObject{};
          computeObjectCullingParams(sub.modelRel, mp.boundScale, eyeObject,
                                     mp.mirror);
          mp.eyeObject[0] = eyeObject.x;
          mp.eyeObject[1] = eyeObject.y;
          mp.eyeObject[2] = eyeObject.z;
          mp.singleSided = sub.doubleSided ? 0u : 1u;
          mp.usePreselectedCmds =
              (sub.dag != nullptr && selectClusters != nullptr) ? 1u : 0u;
          mp.clusterCount = uint32_t(sub.clusterCount);
          mp.baseClusterSlot = sub.baseClusterSlot;
          mp.habitatFade = sub.habitatFade;
          std::memcpy(paramBytes.data() + i * meshDrawParamStride, &mp,
                      sizeof(mp));
        }
        ensureBuffer(meshDrawParamsBuf, meshDrawParamsCap, paramBytes.size(),
                     GL_STREAM_DRAW);
        glNamedBufferSubData(meshDrawParamsBuf, 0,
                             GLsizeiptr(paramBytes.size()), paramBytes.data());
      }

      // Optional indirect command buffer for glDrawMeshTasksIndirect*.
      size_t indirectStride = 0;
      if (backend == Backend::MeshShader && useIndirectMeshTasks &&
          meshIndirectBuf) {
        if (meshCaps.api == MeshShaderApi::Ext) {
          std::vector<DrawMeshTasksIndirectCommandEXT> cmds;
          cmds.reserve(frameSubmits.size());
          for (const auto &sub : frameSubmits) {
            GLuint groups = (GLuint(sub.clusterCount) + 31u) / 32u;
            cmds.push_back({groups, 1u, 1u});
          }
          indirectStride = sizeof(DrawMeshTasksIndirectCommandEXT);
          ensureBuffer(meshIndirectBuf, meshIndirectCap,
                       cmds.size() * indirectStride, GL_STREAM_DRAW);
          glNamedBufferSubData(meshIndirectBuf, 0,
                               GLsizeiptr(cmds.size() * indirectStride),
                               cmds.data());
        } else {
          std::vector<DrawMeshTasksIndirectCommandNV> cmds;
          cmds.reserve(frameSubmits.size());
          for (const auto &sub : frameSubmits) {
            GLuint groups = (GLuint(sub.clusterCount) + 31u) / 32u;
            cmds.push_back({groups, 0u});
          }
          indirectStride = sizeof(DrawMeshTasksIndirectCommandNV);
          ensureBuffer(meshIndirectBuf, meshIndirectCap,
                       cmds.size() * indirectStride, GL_STREAM_DRAW);
          glNamedBufferSubData(meshIndirectBuf, 0,
                               GLsizeiptr(cmds.size() * indirectStride),
                               cmds.data());
        }
      }

      // activePipe: 0 = MDI opaque, 1 = MDI dither, 2 = Mesh opaque, 3 = Mesh dither
      int activePipe = -1;
      GLuint boundVbo = 0, boundDesc = 0, boundVerts = 0, boundTris = 0;
      for (size_t subIdx = 0; subIdx < frameSubmits.size(); ++subIdx) {
        const auto &sub = frameSubmits[subIdx];
        const bool dither = sub.habitatFade < 0.999f;
        const bool drawMesh = (backend == Backend::MeshShader) &&
                              sub.hasMeshlets && meshRasterOpaque != nullptr;
        const int wantPipe = (drawMesh ? 2 : 0) + (dither ? 1 : 0);
        if (wantPipe != activePipe) {
          activePipe = wantPipe;
          if (drawMesh) {
            setupMeshShader(dither ? *meshRasterDither : *meshRasterOpaque);
            glBindVertexArray(emptyVao);
            if (useIndirectMeshTasks && meshIndirectBuf)
              glBindBuffer(GL_DRAW_INDIRECT_BUFFER, meshIndirectBuf);
          } else {
            setupComputeMdi(dither ? *rasterDither : *rasterOpaque);
          }
        }
        if (sub.doubleSided)
          glDisable(GL_CULL_FACE);
        else {
          glEnable(GL_CULL_FACE);
          glCullFace(GL_BACK);
        }

        if (drawMesh) {
          if (sub.vbo != boundVbo) {
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, sub.vbo);
            boundVbo = sub.vbo;
          }
          if (sub.meshletDescBuf != boundDesc) {
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, sub.meshletDescBuf);
            boundDesc = sub.meshletDescBuf;
          }
          if (sub.meshletVertBuf != boundVerts) {
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, sub.meshletVertBuf);
            boundVerts = sub.meshletVertBuf;
          }
          if (sub.meshletTriBuf != boundTris) {
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, sub.meshletTriBuf);
            boundTris = sub.meshletTriBuf;
          }
          glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 4, meshDrawParamsBuf,
                            GLintptr(subIdx * meshDrawParamStride),
                            GLsizeiptr(sizeof(MeshDrawParams)));
          glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, sub.cmdBuf);

          if (useIndirectMeshTasks && indirectStride > 0) {
            meshCaps.drawMeshTasksIndirect(
                GLintptr(subIdx * indirectStride));
          } else {
            GLuint taskGroups = (GLuint(sub.clusterCount) + 31u) / 32u;
            meshCaps.drawMeshTasks(taskGroups);
          }
        } else {
          Program &rp = dither ? *rasterDither : *rasterOpaque;
          rp.set("modelRel", sub.modelRel);
          glUniform1ui(rp.loc("baseClusterSlot"), sub.baseClusterSlot);
          if (dither)
            rp.set("habitatFade", sub.habitatFade);

          glBindVertexArray(sub.vao);
          if (sub.drawEbo != sub.originalEbo)
            glVertexArrayElementBuffer(sub.vao, sub.drawEbo);
          glBindBuffer(GL_DRAW_INDIRECT_BUFFER, sub.cmdBuf);
          glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_INT, nullptr,
                                      sub.clusterCount, 0);
          if (sub.drawEbo != sub.originalEbo)
            glVertexArrayElementBuffer(sub.vao, sub.originalEbo);
        }
      }
      glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
      glBindVertexArray(0);
      glBindFramebuffer(GL_FRAMEBUFFER, targets.sceneFbo);
      gbuffer::drawTargets(true);

      if (profile)
        glQueryCounter(queries[1], GL_TIMESTAMP);
    }

    // ------------------------------------------------------------------
    // Pass 2: 8x8 Tile Classification + Compute Material Resolve
    // ------------------------------------------------------------------
    {
      gpu_prof::GpuProfiler::Scope s(prof, "visbuf_resolve");

      glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                      GL_FRAMEBUFFER_BARRIER_BIT);

      // 2a: 8x8 tile classification -> compact per-batch indirect dispatches
      classify->use();
      glBindTextureUnit(10, visTex);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, clusterBuf);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, dispatchBuf);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, tileListBuf);
      glUniform2i(classify->loc("viewportSize"), width, height);
      glUniform1ui(classify->loc("tileListStride"), numTiles);
      glUniform1ui(classify->loc("batchCount"), numBatches);
      glDispatchCompute(tilesX, tilesY, 1u);

      if (profile)
        glQueryCounter(queries[2], GL_TIMESTAMP);

      glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_COMMAND_BARRIER_BIT);

      // 2b: 8x8 compute material resolve per occupied batch
      resolve->use();
      resolve->set("projection", proj);
      resolve->set("forwardDir", frame.forward);
      resolve->set("rightDir", frame.right);
      resolve->set("upDir", frame.up);
      glUniform2i(resolve->loc("viewportSize"), width, height);
      resolve->set("invViewport", 1.f / float(width), 1.f / float(height));
      resolve->set("debugMode", int(debugMode));
      resolve->set("heroLightVP", heroLightVP);
      resolve->set("heroShadowTexel", heroShadowTexel);
      resolve->set("windTime", float(frame.time));
      light.apply(*resolve, 4);
      glBindTextureUnit(9, heroShadowTex);
      glBindTextureUnit(10, visTex);

      glBindImageTexture(0, targets.sceneColor, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                         GL_RGBA16F);
      glBindImageTexture(1, targets.sceneAlbedo, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                         gbuffer::albedoFormat);
      glBindImageTexture(2, targets.sceneNormal, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                         gbuffer::normalFormat);

      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, clusterBuf);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, drawBuf);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, tileListBuf);
      glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, dispatchBuf);

      const GLint locBatchId = resolve->loc("uBatchId");
      const GLint locTileOff = resolve->loc("uTileListOffset");
      for (uint32_t b = 0; b < numBatches; ++b) {
        const auto &bk = frameBatches[b];
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, bk.vbo);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, bk.ebo);
        glBindTextureUnit(0, bk.albedoTex);
        glBindTextureUnit(1, bk.normalTex);
        glBindTextureUnit(2, bk.ormTex);
        glBindTextureUnit(3, bk.emissiveTex);
        glUniform1ui(locBatchId, b);
        glUniform1ui(locTileOff, b * numTiles);
        glDispatchComputeIndirect(GLintptr(b * 3u * sizeof(GLuint)));
      }
      glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, 0);
      glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                      GL_TEXTURE_FETCH_BARRIER_BIT |
                      GL_FRAMEBUFFER_BARRIER_BIT);

      if (profile)
        glQueryCounter(queries[3], GL_TIMESTAMP);
    }

    lastStats.draws = numDraws;
    lastStats.clusters = numClusters;
    lastStats.batches = numBatches;
    lastStats.backend = backend;
    lastStats.meshApi =
        backend == Backend::MeshShader ? meshCaps.api : MeshShaderApi::None;
    if (profile) {
      GLuint64 t[4]{};
      for (int i = 0; i < 4; ++i)
        glGetQueryObjectui64v(queries[i], GL_QUERY_RESULT, &t[i]);
      lastStats.rasterMs = double(t[1] - t[0]) * 1e-6;
      lastStats.classifyMs = double(t[2] - t[1]) * 1e-6;
      lastStats.resolveMs = double(t[3] - t[2]) * 1e-6;
      std::fprintf(stderr,
                   "visbuf[%s/%s]: draws=%u clusters=%u batches=%u "
                   "raster=%.3fms classify=%.3fms resolve=%.3fms "
                   "total=%.3fms\n",
                   backendName(backend),
                   meshShaderApiName(lastStats.meshApi), numDraws, numClusters,
                   numBatches, lastStats.rasterMs, lastStats.classifyMs,
                   lastStats.resolveMs,
                   lastStats.rasterMs + lastStats.classifyMs +
                       lastStats.resolveMs);
    }

    glActiveTexture(GL_TEXTURE0);
    glDisable(GL_CULL_FACE);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
  }
};

} // namespace planet::visbuf
