#pragma once
// Shared GPU-driven instancing for the woodland, jungle and riparian foliage
// layers, plus the Beer-Lambert turf canopy that darkens the inside of moss
// cushions and low groundcover.
//
// A. Indirect instancing. Each layer uploads its instances once, when it
//    repopulates, relative to a double-precision cell origin. Every pass
//    (main view, each shadow cascade, the overhead weather rasters) runs one
//    64-thread compute dispatch that applies the instance reach, a six-plane
//    frustum test and a distance-band LOD choice, then appends the survivors
//    to a per-prototype run of visible indices and bumps that prototype's
//    DrawElementsIndirectCommand. One glMultiDrawElementsIndirect draws them.
//    The CPU only computes cellOrigin - eye in doubles and a handful of
//    uniforms per pass; no instance data crosses the bus after population.
//
// B. Turf canopy. A height map of the top of the low groundcover is baked on
//    the CPU when the instance set changes. The fragment shader marches six
//    quadratically spaced steps toward the sun through it and applies
//    exp(-kappa * opticalDepth) to direct light, and attenuates sky light by
//    the depth of the fragment below the local canopy top.
#include "planet_surface_shaders.hpp"
#include "planet_tile_cache.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <vector>

namespace planet::foliage_indirect {

// ---------------------------------------------------------------------------
// CPU mirrors of the cull math (also exercised by planet_foliage_indirect_test)
// ---------------------------------------------------------------------------

struct Plane {
  V3 n;
  float d = 0.f;
  float distance(V3 p) const { return dot(n, p) + d; }
};
using Frustum = std::array<Plane, 6>;

inline Plane normalizedPlane(V3 n, float d) {
  float len = std::sqrt(dot(n, n));
  if (len < 1e-20f)
    return {{0.f, 0.f, 0.f}, 1.f}; // Degenerate: accept everything.
  return {n * (1.f / len), d / len};
}

// Main-view frustum in eye-relative world space. The foliage vertex shaders
// build view space as (dot(rel, right), dot(rel, up), -dot(rel, forward)), so
// the clip rows are projection rows applied to that basis. Side planes come
// from Gribb-Hartmann; near rejects anything behind the eye and far is the
// longest instance reach (the projection may have an infinite far plane).
inline Frustum viewFrustum(const Matrix &proj, V3 right, V3 up, V3 forward, float farDist) {
  auto row = [&](int i) {
    float p0 = proj.e[0 * 4 + i], p1 = proj.e[1 * 4 + i];
    float p2 = proj.e[2 * 4 + i], p3 = proj.e[3 * 4 + i];
    return Plane{right * p0 + up * p1 + forward * (-p2), p3};
  };
  Plane r0 = row(0), r1 = row(1), r3 = row(3);
  auto add = [](Plane a, Plane b, float s) {
    return normalizedPlane(a.n + b.n * s, a.d + b.d * s);
  };
  return {add(r3, r0, 1.f), add(r3, r0, -1.f), add(r3, r1, 1.f), add(r3, r1, -1.f),
          normalizedPlane(forward, 0.f), normalizedPlane(forward * -1.f, farDist)};
}

// Shadow / overhead caster frustum from an eye-relative orthographic light
// matrix. Only the four side planes cull: casters in front of the light near
// plane still shadow the cascade, so depth is never used to reject them.
inline Frustum casterFrustum(const Matrix &lightVP) {
  auto row = [&](int i) {
    return Plane{{lightVP.e[0 * 4 + i], lightVP.e[1 * 4 + i], lightVP.e[2 * 4 + i]},
                 lightVP.e[3 * 4 + i]};
  };
  Plane r0 = row(0), r1 = row(1), r3 = row(3);
  auto add = [](Plane a, Plane b, float s) {
    return normalizedPlane(a.n + b.n * s, a.d + b.d * s);
  };
  Plane open{{0.f, 0.f, 0.f}, 1.f};
  return {add(r3, r0, 1.f), add(r3, r0, -1.f), add(r3, r1, 1.f), add(r3, r1, -1.f), open, open};
}

inline bool sphereVisible(const Frustum &f, V3 c, float r) {
  for (const auto &p : f)
    if (p.distance(c) < -r)
      return false;
  return true;
}

// LOD distance bands for one mesh kind, in metres for an instance of scale 1
// seen through a 60 degree lens. lod1 == 0 means the kind has one prototype.
struct KindLod {
  float lod1 = 0.f, lod2 = 0.f;
  int count() const { return lod1 <= 0.f ? 1 : (lod2 <= 0.f ? 2 : 3); }
};

// Non-overlapping band choice: every distance inside the reach maps to exactly
// one LOD, so an instance is never drawn twice and never dropped.
inline int selectLod(float dist, float reach, float scale, float lodDistScale, KindLod k) {
  if (!(dist <= reach))
    return -1;
  float s = std::max(scale, 0.05f) * lodDistScale;
  int n = k.count();
  int lod = 0;
  if (n > 1 && dist >= k.lod1 * s) lod = 1;
  if (n > 2 && dist >= k.lod2 * s) lod = 2;
  return lod;
}

// Lens factor: a telephoto lens keeps the full prototype further out.
inline float lodDistanceScale(float verticalFov) {
  float f = 1.f / std::tan(std::max(verticalFov, 1e-3f) * .5f);
  return std::clamp(f / 1.7320508f, 1.f, 8.f);
}

// ---------------------------------------------------------------------------
// Prototype geometry helpers
// ---------------------------------------------------------------------------

struct Sphere {
  V3 c;
  float r = 0.f;
};

// Bounding sphere of a set of index ranges in a shared vertex/index pool.
template <class Vtx>
Sphere boundsOf(const std::vector<Vtx> &verts, const std::vector<uint32_t> &inds,
                const std::vector<std::pair<uint32_t, uint32_t>> &ranges) {
  V3 lo{1e30f, 1e30f, 1e30f}, hi{-1e30f, -1e30f, -1e30f};
  bool any = false;
  for (auto [first, count] : ranges)
    for (uint32_t i = first; i < first + count; ++i) {
      V3 p = verts[inds[i]].pos;
      lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
      hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
      any = true;
    }
  if (!any)
    return {};
  V3 c = (lo + hi) * .5f;
  float r2 = 0.f;
  for (auto [first, count] : ranges)
    for (uint32_t i = first; i < first + count; ++i) {
      V3 d = verts[inds[i]].pos - c;
      r2 = std::max(r2, dot(d, d));
    }
  return {c, std::sqrt(r2)};
}

inline uint32_t decimateHash(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

// Coverage-preserving component decimation for card clusters (leaf piles,
// needle mats, grass blades). Vertex-connected components are the individual
// cards. A deterministic `keep` fraction survives and each survivor grows by
// `grow` in the horizontal plane about its lowest vertex, so the cluster keeps
// its height and projected coverage with 1/keep fewer triangles. Appends the
// new prototype and returns {firstIndex, indexCount}; returns the source range
// unchanged when the kind has too few cards to thin.
template <class Vtx>
std::pair<uint32_t, uint32_t> decimateComponents(std::vector<Vtx> &verts, std::vector<uint32_t> &inds,
                                                 uint32_t first, uint32_t count, float keep,
                                                 float grow, uint32_t seed, int minComponents = 12) {
  std::vector<uint32_t> parent;
  std::vector<uint32_t> local; // vertex id -> local slot
  std::vector<uint32_t> ids;   // local slot -> vertex id
  auto slotOf = [&](uint32_t v) {
    if (v >= local.size()) local.resize(size_t(v) + 1, UINT32_MAX);
    if (local[v] == UINT32_MAX) {
      local[v] = uint32_t(ids.size());
      ids.push_back(v);
      parent.push_back(local[v]);
    }
    return local[v];
  };
  std::function<uint32_t(uint32_t)> find = [&](uint32_t a) {
    while (parent[a] != a) {
      parent[a] = parent[parent[a]];
      a = parent[a];
    }
    return a;
  };
  for (uint32_t i = first; i + 2 < first + count; i += 3) {
    uint32_t a = find(slotOf(inds[i])), b = find(slotOf(inds[i + 1])), c = find(slotOf(inds[i + 2]));
    parent[b] = a;
    parent[find(c)] = find(a);
  }
  // Component ids in first-seen order (deterministic).
  std::vector<int> compOf(ids.size(), -1);
  std::vector<uint32_t> roots;
  for (uint32_t s = 0; s < ids.size(); ++s) {
    uint32_t r = find(s);
    if (compOf[r] < 0) {
      compOf[r] = int(roots.size());
      roots.push_back(r);
    }
    compOf[s] = compOf[r];
  }
  const size_t comps = roots.size();
  if (int(comps) < minComponents)
    return {first, count};
  // Keep an exact, evenly spread subset of the components.
  std::vector<uint32_t> order(comps);
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
    return decimateHash(a * 2654435761u ^ seed) < decimateHash(b * 2654435761u ^ seed);
  });
  size_t keepCount = std::max<size_t>(1, size_t(std::lround(double(comps) * keep)));
  std::vector<char> kept(comps, 0);
  for (size_t i = 0; i < keepCount; ++i) kept[order[i]] = 1;
  // Anchor = lowest vertex of each component.
  std::vector<V3> anchor(comps, V3{0.f, 1e30f, 0.f});
  for (uint32_t s = 0; s < ids.size(); ++s) {
    V3 p = verts[ids[s]].pos;
    auto &a = anchor[size_t(compOf[s])];
    if (p.y < a.y) a = p;
  }
  std::vector<uint32_t> remap(ids.size(), UINT32_MAX);
  uint32_t outFirst = uint32_t(inds.size());
  for (uint32_t i = first; i + 2 < first + count; i += 3) {
    uint32_t s0 = local[inds[i]];
    if (!kept[size_t(compOf[s0])]) continue;
    for (int k = 0; k < 3; ++k) {
      uint32_t s = local[inds[i + k]];
      if (remap[s] == UINT32_MAX) {
        Vtx v = verts[ids[s]];
        V3 a = anchor[size_t(compOf[s])];
        v.pos = {a.x + (v.pos.x - a.x) * grow, v.pos.y, a.z + (v.pos.z - a.z) * grow};
        v.normal = unit({v.normal.x / grow, v.normal.y, v.normal.z / grow});
        remap[s] = uint32_t(verts.size());
        verts.push_back(v);
      }
      inds.push_back(remap[s]);
    }
  }
  return {outFirst, uint32_t(inds.size()) - outFirst};
}

// ---------------------------------------------------------------------------
// GPU indirect instance set
// ---------------------------------------------------------------------------

struct CullRecord {
  float sphere[4];    // cell-local bounding sphere centre, radius
  float footReach[4]; // cell-local foot, reach
  uint32_t meta[4];   // kind, scale bits, 0, 0
};
static_assert(sizeof(CullRecord) == 48);

struct DrawCommand {
  uint32_t count, instanceCount, firstIndex;
  int32_t baseVertex;
  uint32_t baseInstance;
};
static_assert(sizeof(DrawCommand) == 20);

// Wind sway never moves a vertex further than this past the static bounds.
inline float swayMargin(float scale) { return 0.25f + 0.20f * std::min(scale, 2.2f); }

inline CullRecord makeRecord(V3 footLocal, V3 right, V3 up, V3 back, float scale, float reach,
                             uint32_t kind, const Sphere &bounds) {
  V3 c = footLocal + (right * bounds.c.x + up * bounds.c.y + back * bounds.c.z) * scale;
  float r = bounds.r * scale * 1.02f + swayMargin(scale);
  CullRecord rec{};
  rec.sphere[0] = c.x;
  rec.sphere[1] = c.y;
  rec.sphere[2] = c.z;
  rec.sphere[3] = r;
  rec.footReach[0] = footLocal.x;
  rec.footReach[1] = footLocal.y;
  rec.footReach[2] = footLocal.z;
  rec.footReach[3] = reach;
  rec.meta[0] = kind;
  std::memcpy(&rec.meta[1], &scale, 4);
  return rec;
}

// Vertex-shader side: fetch the instance id the cull pass compacted for this
// draw. Instance data stays at binding 0 in each layer's own layout.
inline const std::string visibleGLSL = R"GLSL(
layout(std430, binding = 21) readonly buffer FoliageVisible { uint foliageVisible[]; };
uniform vec3 cellOriginRel;
uint foliageInstance() { return foliageVisible[gl_BaseInstance + gl_InstanceID]; }
)GLSL";

inline const std::string cullComputeSource = R"GLSL(#version 460 core
layout(local_size_x = 64) in;
struct CullRecord { vec4 sphere; vec4 footReach; uvec4 meta; };
struct DrawCmd { uint count; uint instanceCount; uint firstIndex; int baseVertex; uint baseInstance; };
layout(std430, binding = 23) readonly buffer CullRecords { CullRecord recs[]; };
layout(std430, binding = 21) writeonly buffer FoliageVisible { uint visIdx[]; };
layout(std430, binding = 24) buffer IndirectCmds { DrawCmd cmds[]; };

uniform vec3 cellOriginRel;     // cellOriginD - eyeD, computed in double precision
uniform vec4 frustumPlanes[6];  // eye-relative, normalised
uniform vec4 kindLod[32];       // lod1 dist, lod2 dist, first prototype, lod count
uniform uint instanceTotal;
uniform uint cmdBase;
uniform uint kindMask;
uniform float lodDistScale;
uniform float reachScale;
uniform float densityKeep;

void main() {
  uint id = gl_GlobalInvocationID.x;
  if (id >= instanceTotal) return;
  CullRecord r = recs[id];
  uint kind = r.meta.x;
  if ((kindMask & (1u << kind)) == 0u) return;
  if (densityKeep < 0.999) {
    uint h = id * 2654435761u;
    h ^= h >> 16;
    if (float(h & 0xFFFFu) > densityKeep * 65535.0) return;
  }
  vec3 foot = cellOriginRel + r.footReach.xyz;
  float dist = length(foot);
  if (!(dist <= r.footReach.w * reachScale)) return;
  vec3 c = cellOriginRel + r.sphere.xyz;
  float rad = r.sphere.w;
  for (int i = 0; i < 6; ++i)
    if (dot(frustumPlanes[i].xyz, c) + frustumPlanes[i].w < -rad) return;
  vec4 kl = kindLod[kind];
  uint lodCount = uint(kl.w + 0.5);
  float s = max(uintBitsToFloat(r.meta.y), 0.05) * lodDistScale;
  uint lod = 0u;
  if (lodCount > 1u && dist >= kl.x * s) lod = 1u;
  if (lodCount > 2u && dist >= kl.y * s) lod = 2u;
  uint cmd = cmdBase + uint(kl.z + 0.5) + lod;
  uint slot = atomicAdd(cmds[cmd].instanceCount, 1u);
  visIdx[cmds[cmd].baseInstance + slot] = id;
}
)GLSL";

class IndirectSet {
public:
  struct Prototype {
    uint32_t firstIndex = 0, indexCount = 0;
  };
  static constexpr int maxKinds = 32;
  static constexpr int slotCount = 12;

  IndirectSet() = default;
  IndirectSet(const IndirectSet &) = delete;
  IndirectSet &operator=(const IndirectSet &) = delete;
  ~IndirectSet() {
    GLuint bufs[]{instBuf, recordBuf, visibleBuf, cmdBuf, templateBuf};
    for (GLuint b : bufs)
      if (b) glDeleteBuffers(1, &b);
  }

  // protosByKind[k] lists LOD0..LODn prototypes of kind k.
  void init(const char *name, const std::vector<std::vector<Prototype>> &protosByKind,
            const std::vector<KindLod> &lods) {
    kinds = int(protosByKind.size());
    if (kinds > maxKinds)
      throw std::runtime_error("foliage_indirect: too many mesh kinds");
    protos.clear();
    kindFirst.assign(size_t(kinds), 0);
    kindLodCount.assign(size_t(kinds), 1);
    kindLods.assign(size_t(kinds), KindLod{});
    for (int k = 0; k < kinds; ++k) {
      kindFirst[size_t(k)] = uint32_t(protos.size());
      KindLod l = k < int(lods.size()) ? lods[size_t(k)] : KindLod{};
      int n = std::min<int>(l.count(), int(protosByKind[size_t(k)].size()));
      n = std::max(n, 1);
      if (n < 2) l.lod1 = 0.f;
      if (n < 3) l.lod2 = 0.f;
      kindLods[size_t(k)] = l;
      kindLodCount[size_t(k)] = uint32_t(n);
      for (int i = 0; i < n; ++i)
        protos.push_back(i < int(protosByKind[size_t(k)].size()) ? protosByKind[size_t(k)][size_t(i)]
                                                                  : Prototype{});
    }
    cullProg = buildProgram(name, cullComputeSource);
    glCreateBuffers(1, &instBuf);
    glCreateBuffers(1, &recordBuf);
    glCreateBuffers(1, &visibleBuf);
    glCreateBuffers(1, &cmdBuf);
    glCreateBuffers(1, &templateBuf);
  }

  // Upload one population. `instanceBytes` is the layer's own per-instance
  // layout (cell-local), `records` the cull records in the same order.
  void upload(Axis originD, const void *instanceBytes, size_t instanceStride,
              const std::vector<CullRecord> &records) {
    origin = originD;
    total = uint32_t(records.size());
    kindCount.assign(size_t(kinds), 0);
    for (const auto &r : records) ++kindCount[r.meta[0]];
    // Visible runs: one per prototype, sized by the instances of its kind.
    std::vector<uint32_t> protoRun(protos.size(), 0);
    perSlot = 0;
    for (int k = 0; k < kinds; ++k)
      for (uint32_t l = 0; l < kindLodCount[size_t(k)]; ++l) {
        protoRun[kindFirst[size_t(k)] + l] = perSlot;
        perSlot += kindCount[size_t(k)];
      }
    std::vector<DrawCommand> tmpl(size_t(slotCount) * protos.size());
    for (int s = 0; s < slotCount; ++s)
      for (size_t p = 0; p < protos.size(); ++p)
        tmpl[size_t(s) * protos.size() + p] = {protos[p].indexCount, 0u, protos[p].firstIndex, 0,
                                               uint32_t(s) * perSlot + protoRun[p]};
    if (total == 0)
      return;
    auto store = [](GLuint buf, size_t &cap, const void *data, size_t bytes) {
      if (bytes > cap) {
        cap = bytes + bytes / 4;
        glNamedBufferData(buf, GLsizeiptr(cap), nullptr, GL_STATIC_DRAW);
      }
      if (data && bytes)
        glNamedBufferSubData(buf, 0, GLsizeiptr(bytes), data);
    };
    store(instBuf, instCap, instanceBytes, size_t(total) * instanceStride);
    store(recordBuf, recordCap, records.data(), records.size() * sizeof(CullRecord));
    store(visibleBuf, visibleCap, nullptr, size_t(slotCount) * std::max<uint32_t>(perSlot, 1u) * 4u);
    store(cmdBuf, cmdCap, nullptr, tmpl.size() * sizeof(DrawCommand));
    store(templateBuf, templateCap, tmpl.data(), tmpl.size() * sizeof(DrawCommand));
  }

  uint32_t instanceCount() const { return total; }
  uint32_t residentOf(int kind) const {
    return kind < int(kindCount.size()) ? kindCount[size_t(kind)] : 0u;
  }
  Axis originD() const { return origin; }
  const KindLod &lodOf(int kind) const { return kindLods[size_t(kind)]; }
  int lodCountOf(int kind) const { return int(kindLodCount[size_t(kind)]); }
  const Prototype &prototype(int kind, int lod) const { return protos[kindFirst[size_t(kind)] + uint32_t(lod)]; }

  // Called once per frame before any pass.
  void beginFrame(const RenderFrame &frame) {
    cursor = 0;
    originRel = (origin - frame.eyeD).render();
    lodScale = lodDistanceScale(frame.fov);
  }
  V3 cellOriginRel() const { return originRel; }
  float lodDistScale() const { return lodScale; }
  void setQuality(float reach, float density) noexcept {
    reachScale = std::clamp(reach, 0.2f, 1.f);
    densityKeep = std::clamp(density, 0.1f, 1.f);
  }

  // Cull into the next slot. Returns the slot to draw, or -1 when empty.
  int cull(const Frustum &frustum, uint32_t kindMask) const {
    if (total == 0 || !cullProg)
      return -1;
    int slot = cursor;
    cursor = (cursor + 1) % slotCount;
    const size_t cmdBytes = protos.size() * sizeof(DrawCommand);
    glCopyNamedBufferSubData(templateBuf, cmdBuf, GLintptr(size_t(slot) * cmdBytes),
                             GLintptr(size_t(slot) * cmdBytes), GLsizeiptr(cmdBytes));
    cullProg->use();
    cullProg->set("cellOriginRel", originRel);
    float planes[24];
    for (int i = 0; i < 6; ++i) {
      planes[i * 4 + 0] = frustum[size_t(i)].n.x;
      planes[i * 4 + 1] = frustum[size_t(i)].n.y;
      planes[i * 4 + 2] = frustum[size_t(i)].n.z;
      planes[i * 4 + 3] = frustum[size_t(i)].d;
    }
    glUniform4fv(cullProg->loc("frustumPlanes[0]"), 6, planes);
    std::array<float, maxKinds * 4> kl{};
    for (int k = 0; k < kinds; ++k) {
      kl[size_t(k) * 4 + 0] = kindLods[size_t(k)].lod1;
      kl[size_t(k) * 4 + 1] = kindLods[size_t(k)].lod2;
      kl[size_t(k) * 4 + 2] = float(kindFirst[size_t(k)]);
      kl[size_t(k) * 4 + 3] = float(kindLodCount[size_t(k)]);
    }
    glUniform4fv(cullProg->loc("kindLod[0]"), kinds, kl.data());
    glUniform1ui(cullProg->loc("instanceTotal"), total);
    glUniform1ui(cullProg->loc("cmdBase"), uint32_t(size_t(slot) * protos.size()));
    glUniform1ui(cullProg->loc("kindMask"), kindMask);
    cullProg->set("lodDistScale", lodScale * reachScale);
    cullProg->set("reachScale", reachScale);
    cullProg->set("densityKeep", densityKeep);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 23, recordBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 21, visibleBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 24, cmdBuf);
    glDispatchCompute((total + 63u) / 64u, 1, 1);
    glMemoryBarrier(GL_COMMAND_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
    return slot;
  }

  // Bind instance data (binding 0) and visible ids (binding 21) for drawing.
  void bindForDraw(Program &p) const {
    p.set("cellOriginRel", originRel);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, instBuf);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 21, visibleBuf);
  }

  // Draw a culled slot with the layer's VAO already bound.
  void draw(int slot) const {
    if (slot < 0) return;
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, cmdBuf);
    glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_INT,
                                reinterpret_cast<void *>(size_t(slot) * protos.size() * sizeof(DrawCommand)),
                                GLsizei(protos.size()), 0);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
  }

  // Test hook: read back one slot's commands and visible ids.
  std::vector<DrawCommand> readCommands(int slot) const {
    std::vector<DrawCommand> out(protos.size());
    glGetNamedBufferSubData(cmdBuf, GLintptr(size_t(slot) * protos.size() * sizeof(DrawCommand)),
                            GLsizeiptr(out.size() * sizeof(DrawCommand)), out.data());
    return out;
  }
  std::vector<uint32_t> readVisible() const {
    std::vector<uint32_t> out(size_t(slotCount) * perSlot);
    if (!out.empty())
      glGetNamedBufferSubData(visibleBuf, 0, GLsizeiptr(out.size() * 4), out.data());
    return out;
  }
  size_t prototypeCount() const { return protos.size(); }

private:
  int kinds = 0;
  std::vector<Prototype> protos;
  std::vector<uint32_t> kindFirst, kindLodCount, kindCount;
  std::vector<KindLod> kindLods;
  std::unique_ptr<Program> cullProg;
  GLuint instBuf = 0, recordBuf = 0, visibleBuf = 0, cmdBuf = 0, templateBuf = 0;
  size_t instCap = 0, recordCap = 0, visibleCap = 0, cmdCap = 0, templateCap = 0;
  uint32_t total = 0, perSlot = 0;
  Axis origin{0, 0, 0};
  V3 originRel{};
  float lodScale = 1.f;
  float reachScale = 1.f;
  float densityKeep = 1.f;
  mutable int cursor = 0;
};

// Main-pass frustum for a frame, reaching as far as the longest instance reach.
inline Frustum frameFrustum(const RenderFrame &frame, float farDist) {
  return viewFrustum(sceneProjection(frame), frame.right, frame.up, frame.forward, farDist);
}

// ---------------------------------------------------------------------------
// B. Beer-Lambert turf canopy
// ---------------------------------------------------------------------------

constexpr float turfMarchDistance = 0.65f; // metres along the sun
constexpr int turfMarchSteps = 6;

// CPU twin of throughTurf(): `canopy(x, z)` returns the canopy top height in
// the map frame. Quadratic spacing puts most samples near the fragment, where
// the turf that shades it actually is.
template <class Canopy>
float throughTurfCpu(V3 cellPos, V3 sunDir, float kappa, Canopy &&canopy, float bias = 0.f) {
  float opticalDepth = 0.f;
  for (int i = 0; i < turfMarchSteps; ++i) {
    float u = (float(i) + .5f) / float(turfMarchSteps);
    float t = u * u * turfMarchDistance;
    float dt = (2.f * u / float(turfMarchSteps)) * turfMarchDistance;
    V3 q = cellPos + sunDir * t;
    opticalDepth += std::max(canopy(q.x, q.z) - q.y - bias, 0.f) * dt;
  }
  return std::exp(-kappa * opticalDepth);
}

inline float turfAmbientCpu(float canopyY, float y, float kappa, float bias = 0.f) {
  return std::exp(-.5f * kappa * std::max(canopyY - y - bias, 0.f));
}

// Fragment-side helper. Needs vRel-style eye-relative positions.
inline const std::string turfGLSL = R"GLSL(
layout(binding = 15) uniform sampler2D canopyHeightTex;
uniform int turfEnabled;
uniform vec3 turfOriginRel, turfEast, turfUp, turfNorth;
uniform vec4 turfRect;        // min x, min z, 1/size x, 1/size z
uniform float turfInvTwoR;    // curvature drop 1/(2 R)
uniform float turfBias;

vec3 turfCellPos(vec3 rel) {
  vec3 p = rel - turfOriginRel;
  float x = dot(p, turfEast), z = dot(p, turfNorth);
  return vec3(x, dot(p, turfUp) + (x * x + z * z) * turfInvTwoR, z);
}
float turfCanopyY(vec2 xz) {
  vec2 huv = (xz - turfRect.xy) * turfRect.zw;
  return textureLod(canopyHeightTex, clamp(huv, 0.0, 1.0), 0.0).r;
}
// 1 inside the map, fading to 0 over its outer eighth.
float turfCoverage(vec2 xz) {
  vec2 huv = (xz - turfRect.xy) * turfRect.zw;
  vec2 e = min(huv, 1.0 - huv);
  return smoothstep(0.0, 0.125, min(e.x, e.y));
}
// Beer-Lambert optical depth through the turf canopy toward the sun.
float throughTurf(vec3 cellPos, vec3 sunDir, float kappa) {
  float opticalDepth = 0.0;
  const int STEPS = 6;
  const float MAX_DIST = 0.65;
  for (int i = 0; i < STEPS; ++i) {
    float u = (float(i) + 0.5) / float(STEPS);
    float t = u * u * MAX_DIST;
    float dt = (2.0 * u / float(STEPS)) * MAX_DIST;
    vec3 q = cellPos + sunDir * t;
    opticalDepth += max(turfCanopyY(q.xz) - q.y - turfBias, 0.0) * dt;
  }
  return exp(-kappa * opticalDepth);
}
// x = direct sun transmittance, y = sky ambient transmittance.
vec2 turfLight(vec3 rel, vec3 sunWorld, float kappa) {
  if (turfEnabled == 0 || kappa <= 0.0) return vec2(1.0);
  vec3 cp = turfCellPos(rel);
  float cover = turfCoverage(cp.xz);
  if (cover <= 0.0) return vec2(1.0);
  vec3 sunL = normalize(vec3(dot(sunWorld, turfEast), dot(sunWorld, turfUp), dot(sunWorld, turfNorth)));
  float direct = throughTurf(cp, sunL, kappa);
  float amb = exp(-0.5 * kappa * max(turfCanopyY(cp.xz) - cp.y - turfBias, 0.0));
  return mix(vec2(1.0), vec2(direct, amb), cover);
}
)GLSL";

class TurfCanopy {
public:
  static constexpr int size = 512;
  static constexpr float maxExtent = 192.f; // metres, longest side
  // Height drop per metre away from splatted turf when filling empty texels.
  static constexpr float skirtSlope = 0.9f;

  TurfCanopy() = default;
  TurfCanopy(const TurfCanopy &) = delete;
  TurfCanopy &operator=(const TurfCanopy &) = delete;
  ~TurfCanopy() {
    if (tex) glDeleteTextures(1, &tex);
  }

  struct Splat {
    Axis foot;
    V3 right, up, back;
    float scale;
    const std::vector<V3> *points; // model-space top samples
  };

  // Rebuild from a set of turf instances. Skips the bake when the set is the
  // same as last time (the glade content repeats across stream cells).
  void bake(const std::vector<Splat> &splats) {
    uint64_t key = 1469598103934665603ull;
    auto mix = [&](double v) {
      uint64_t b;
      std::memcpy(&b, &v, 8);
      key = (key ^ b) * 1099511628211ull;
    };
    mix(double(splats.size()));
    for (const auto &s : splats) {
      mix(s.foot.x);
      mix(s.foot.y);
      mix(s.foot.z);
      mix(double(s.scale));
    }
    if (key == bakedKey && valid == !splats.empty())
      return;
    bakedKey = key;
    valid = false;
    if (splats.empty())
      return;
    // Frame at the centroid of the feet.
    Axis c{0, 0, 0};
    for (const auto &s : splats) c = c + s.foot;
    c = c * (1. / double(splats.size()));
    Axis upD = normalized(c);
    Axis ref = std::abs(upD.y) < .9 ? Axis{0, 1, 0} : Axis{1, 0, 0};
    Axis eastD = normalized(wedge(ref, upD));
    Axis northD = wedge(upD, eastD);
    east = eastD.render();
    up = upD.render();
    north = northD.render();
    origin = c;
    invTwoR = float(1. / (2. * std::sqrt(inner(c, c))));
    // Extent from the feet, capped around the centroid.
    float x0 = 1e30f, x1 = -1e30f, z0 = 1e30f, z1 = -1e30f;
    std::vector<V3> local(splats.size());
    for (size_t i = 0; i < splats.size(); ++i) {
      V3 p = (splats[i].foot - c).render();
      local[i] = p;
      float x = dot(p, east), z = dot(p, north);
      x0 = std::min(x0, x);
      x1 = std::max(x1, x);
      z0 = std::min(z0, z);
      z1 = std::max(z1, z);
    }
    const float pad = 3.f, half = maxExtent * .5f;
    x0 = std::max(x0 - pad, -half);
    x1 = std::min(x1 + pad, half);
    z0 = std::max(z0 - pad, -half);
    z1 = std::min(z1 + pad, half);
    float side = std::max({x1 - x0, z1 - z0, 4.f});
    float cx = (x0 + x1) * .5f, cz = (z0 + z1) * .5f;
    rect = {cx - side * .5f, cz - side * .5f, side, side};
    const float texel = side / float(size);
    const float none = -1.0e4f;
    std::vector<float> h(size_t(size) * size, none);
    for (size_t i = 0; i < splats.size(); ++i) {
      const auto &s = splats[i];
      for (V3 m : *s.points) {
        V3 p = local[i] + (s.right * m.x + s.up * m.y + s.back * m.z) * s.scale;
        float x = dot(p, east), z = dot(p, north);
        float y = dot(p, up) + (x * x + z * z) * invTwoR;
        int ix = int(std::floor((x - rect[0]) / texel));
        int iz = int(std::floor((z - rect[1]) / texel));
        if (ix < 0 || iz < 0 || ix >= size || iz >= size) continue;
        float &t = h[size_t(iz) * size + size_t(ix)];
        t = std::max(t, y);
      }
    }
    // Max-plus chamfer: every empty texel takes the highest neighbour minus a
    // slope, so bilinear filtering never blends a real height with "none".
    const float d1 = skirtSlope * texel, d2 = skirtSlope * texel * 1.41421356f;
    auto at = [&](int x, int z) -> float & { return h[size_t(z) * size + size_t(x)]; };
    for (int z = 0; z < size; ++z)
      for (int x = 0; x < size; ++x) {
        float v = at(x, z);
        if (x > 0) v = std::max(v, at(x - 1, z) - d1);
        if (z > 0) {
          v = std::max(v, at(x, z - 1) - d1);
          if (x > 0) v = std::max(v, at(x - 1, z - 1) - d2);
          if (x + 1 < size) v = std::max(v, at(x + 1, z - 1) - d2);
        }
        at(x, z) = v;
      }
    for (int z = size - 1; z >= 0; --z)
      for (int x = size - 1; x >= 0; --x) {
        float v = at(x, z);
        if (x + 1 < size) v = std::max(v, at(x + 1, z) - d1);
        if (z + 1 < size) {
          v = std::max(v, at(x, z + 1) - d1);
          if (x + 1 < size) v = std::max(v, at(x + 1, z + 1) - d2);
          if (x > 0) v = std::max(v, at(x - 1, z + 1) - d2);
        }
        at(x, z) = v;
      }
    for (float &v : h) v = std::clamp(v, -6.0e4f, 6.0e4f);
    if (!tex) {
      glCreateTextures(GL_TEXTURE_2D, 1, &tex);
      glTextureStorage2D(tex, 1, GL_R16F, size, size);
      glTextureParameteri(tex, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
      glTextureParameteri(tex, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
      glTextureParameteri(tex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
      glTextureParameteri(tex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }
    glTextureSubImage2D(tex, 0, 0, 0, size, size, GL_RED, GL_FLOAT, h.data());
    valid = true;
  }

  void clear() {
    valid = false;
    bakedKey = 0;
  }

  bool enabled = true;

  // Bind to unit 15 and set uniforms. Disabled maps still bind a texture so
  // the sampler never reads an incomplete unit.
  void bind(Program &p, const RenderFrame &frame, float bias = 0.035f) const {
    const bool active = enabled && valid && tex;
    p.set("turfEnabled", int(active));
    if (tex) glBindTextureUnit(15, tex);
    if (!active) return;
    p.set("turfOriginRel", (origin - frame.eyeD).render());
    p.set("turfEast", east);
    p.set("turfUp", up);
    p.set("turfNorth", north);
    p.set("turfRect", rect[0], rect[1], 1.f / rect[2], 1.f / rect[3]);
    p.set("turfInvTwoR", invTwoR);
    p.set("turfBias", bias);
  }

  bool ready() const { return valid; }
  GLuint texture() const { return tex; }

private:
  GLuint tex = 0;
  bool valid = false;
  uint64_t bakedKey = 0;
  Axis origin{0, 0, 0};
  V3 east{1, 0, 0}, up{0, 1, 0}, north{0, 0, 1};
  std::array<float, 4> rect{0, 0, 1, 1};
  float invTwoR = 0.f;
};

// Up to `budget` evenly strided top-facing samples from a prototype, for the
// turf bake.
template <class Vtx>
std::vector<V3> turfSamples(const std::vector<Vtx> &verts, const std::vector<uint32_t> &inds,
                            uint32_t first, uint32_t count, size_t budget = 128) {
  std::vector<uint32_t> ids(inds.begin() + first, inds.begin() + first + count);
  std::sort(ids.begin(), ids.end());
  ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  std::vector<V3> out;
  size_t stride = std::max<size_t>(1, ids.size() / std::max<size_t>(budget, 1));
  for (size_t i = 0; i < ids.size(); i += stride) out.push_back(verts[ids[i]].pos);
  return out;
}

} // namespace planet::foliage_indirect
