#pragma once
#include "flight_state.hpp"
#include "forest.hpp"
#include "fur_system.hpp"
#include <cstdint>
#include <cstring>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace cliff_flight {
// Dedicated vertex layout for the Cliff Runner VAO (keeps terrain/trees lean
// while giving the creature Tripo PBR UVs, anatomical fur length, groom, and
// Laplacian-smoothed extrusion normals).
struct RunnerVertex {
  V3 pos{}, normal{};
  float u = 0, v = 0, kind = 70; // locations 0..3 (identical to Vertex)
  float texU = 0, texV = 0;      // location 4: PBR atlas UV (body or wing)
  float furLen = 0;              // location 5.x: body furMask 0..1 | wing boneFlag 0/1
  V3 groom{0, 0, 1};             // location 5.yzw: body groom tangent | wing 3D bone offset
  V3 smoothNormal{0, 1, 0};      // location 6: Laplacian-smoothed extrusion normal
};

// One groomed lock of long hair: the body vertex it grows from and its cut.
// A renderer that poses the body once draws each lock as a ribbon from the
// posed root (planet_runner_view.hpp).
struct HairLock {
  enum Zone { Ruff, Mane, Plume, Mantle, Breeches, Belly };
  uint32_t vertex = 0;
  float length = 0, halfWidth = 0; // metres
  float seed = 0;                  // zone + a fraction that tells locks apart
};

struct RunnerMesh {
  std::vector<RunnerVertex> verts;
  std::vector<uint32_t> indices;
  uint32_t bodyIndexCount = 0;   // indices [0 .. bodyIndexCount): body/ears/eyes/tail
  uint32_t wingIndexCount = 0;   // indices [bodyIndexCount .. end): sculpted 3D wings
  std::vector<fur_system::HairCardVertex> hairCards;
  std::vector<HairLock> hairLocks;
  bool hasSculptedWings = false;
};

// Rig attributes that appendBody() writes into RunnerVertex::u and v of the
// sculpt (kinds 70, 71, 73, 74) for poseRunner() in flight_shader.hpp.
//   floor(u)  0 torso, 1..4 limb FL FR HL HR, 5 head group
//   fract(u)  limbs: share of the bone pose over the torso pose, rig::full
//             once the skin is clear of the shoulder or hip
//             ears: distance along the pinna from base to tip
//   v         limbs: 0 at the shoulder or hip, .5 at the elbow or knee, rising
//             toward the wrist or ankle, and rig::paw on the paw itself
//             head group: 0 at the neck base, 1 on skull, eyes, ears and nose
//             tail (kind 74): 0 at tail root to 1 at leaf vane tip
namespace rig {
constexpr float full = .99f;
constexpr float claw = .995f;   // digit tips ride the paw and shade as keratin
constexpr float limbEnd = .94f; // limb skin stays below the paw threshold
constexpr float paw = 1.f;
constexpr float headGroup = 5.f;
constexpr float centerX = 0.f;  // Tripo v3 sculpt is centered on X = 0
// poseRunner() pivots on the same landmarks; keep the two files in step.
constexpr V3 neckBase{0.f, .085f, -.125f}, skullBase{0.f, .165f, -.185f};
// The tail as scripts/cook_tripo_runner.py reshapes it: TAIL_ROOT_Z, TAIL_LEN.
constexpr float tailRootZ = .160f, tailLen = .3158f;
// Measured ear base and tip for wingless Tripo pinnae (right ear; left mirrors X).
constexpr V3 earBase{.0410f, .2294f, -.1618f}, earTip{.1353f, .3636f, -.0490f};
struct Skin {
  // blend: share of the limb pose. core: skin that is the limb itself.
  // fixed: skin that is trunk and stays so. along: place down the limb.
  float blend = 0, along = 0, core = 0;
  bool fixed = true;
};
inline float segmentDistance(V3 p, V3 a, V3 b) {
  V3 d = b - a;
  V3 q = a + d * std::clamp(dot(p - a, d) / dot(d, d), 0.f, 1.f);
  return length(p - q);
}
// How strongly a point of the body mesh follows one limb, and where it sits
// between the point of the shoulder or the hip (0), the elbow or hock (.5)
// and the wrist or ankle (1). rigBody() spreads the share evenly through the
// skin between the limb proper and the trunk that stays fixed.
inline Skin limbSkin(V3 p, int limb, float pawDistance) {
  const V3 root = RestRig::skinRoot[limb], mid = RestRig::skinMid[limb],
           end = RestRig::skinEnd[limb];
  const bool hind = limb >= 2;
  // The far side of the body, the midline and the other girdle are out of
  // reach, and so is everything beyond a hand's width of the bones.
  float outward = (p.x - centerX) * (limb % 2 ? 1.f : -1.f);
  float shaft = segmentDistance(p, mid, end);
  float arm = hind ? std::min(segmentDistance(p, root, RestRig::skinKnee[limb - 2]),
                              segmentDistance(p, RestRig::skinKnee[limb - 2], mid))
                   : segmentDistance(p, root, mid);
  if (outward <= .005f || (hind ? p.z < .01f : p.z > .01f) ||
      std::min(shaft, arm) > (hind ? .082f : .066f) ||
      p.y > (hind ? .062f : .078f))
    return {};
  V3 upper = mid - root, lower = end - mid;
  float upperLength = length(upper), lowerLength = length(lower);
  V3 a = upper * (1 / upperLength), b = lower * (1 / lowerLength);
  V3 halving = unit(a + b);
  float reach = dot(a, halving), side = dot(p - mid, halving);
  float towardRoot = 1 - std::clamp(dot(p - root, a) / upperLength, 0.f, 1.f);
  float towardEnd = std::clamp(dot(p - mid, b) / lowerLength, 0.f, 1.f);
  auto fraction = [&](float planar, float axial) {
    planar = std::clamp(planar, 0.f, 1.f);
    return planar + (axial - planar) * ease((planar - .3f) / .4f);
  };
  Skin skin;
  skin.fixed = false;
  skin.along =
      side < 0 ? .5f - .5f * fraction(-side / (upperLength * reach), towardRoot)
               : .5f + .5f * fraction(side / (lowerLength * reach), towardEnd);
  // The free limb below the body: the forearm, or the shank under the hock.
  float free = (1 - ease((shaft - (hind ? .026f : .024f)) / (hind ? .020f : .016f))) *
               (1 - ease((p.y - (hind ? -.085f : -.040f)) / (hind ? .035f : .030f)));
  float cuff = 1 - ease((pawDistance - .012f) / .022f);
  // Everything that hangs below the belly near the shaft is limb.
  float below = (1 - ease((p.y - (-.060f)) / .035f)) * (1 - ease((shaft - .045f) / .030f));
  // The haunch over the thigh and shank turns with them as one mass.
  float haunch = hind ? (1 - ease((arm - .030f) / .012f)) *
                            (1 - ease((p.y + .005f) / .020f)) *
                            ease((outward - .022f) / .012f)
                      : 0.f;
  skin.core = std::max({free, cuff, below, haunch});
  // A first guess for the skin over the upper arm or thigh.
  float socket = (1 - ease((arm - (hind ? .034f : .020f)) / (hind ? .040f : .036f))) *
                 ease((dot(p - root, a) / upperLength + .25f) / .85f);
  skin.blend = std::max(skin.core, socket);
  skin.along += (limbEnd - skin.along) * cuff;
  return skin;
}
} // namespace rig

// Label every vertex of the Cliff Runner mesh with the bone it follows.
// Works seamlessly on single-shell Tripo meshes (CRF2) where paws, head, ears,
// and tail are cleanly welded into one manifold surface.
inline void rigBody(std::vector<RunnerVertex> &verts,
                    const std::vector<uint32_t> &index) {
  const uint32_t count = uint32_t(verts.size());
  // Collect paw vertices (below ankle y < -0.140 near each RestRig::end[limb])
  std::array<std::vector<V3>, 4> paws;
  std::vector<int> pawOwner(count, -1);
  for (uint32_t i = 0; i < count; ++i) {
    const V3 p = verts[i].pos;
    if (verts[i].kind == 70.f && p.y < -.138f) {
      int bestLimb = -1;
      float bestDist = .065f;
      for (int limb = 0; limb < 4; ++limb) {
        float d = length(p - RestRig::end[limb]);
        if (d < bestDist) {
          bestDist = d;
          bestLimb = limb;
        }
      }
      if (bestLimb >= 0) {
        pawOwner[i] = bestLimb;
        paws[bestLimb].push_back(p);
      }
    }
  }

  // Compute per-vertex limb skin weights on body (kind 70)
  std::vector<std::array<rig::Skin, 4>> skins(count);
  for (uint32_t i = 0; i < count; ++i) {
    if (verts[i].kind != 70.f || pawOwner[i] >= 0)
      continue;
    V3 p = verts[i].pos;
    for (int limb = 0; limb < 4; ++limb) {
      float gap = 1.f;
      if (length(p - RestRig::end[limb]) < .095f)
        for (V3 q : paws[limb])
          gap = std::min(gap, dot(q - p, q - p));
      skins[i][limb] = rig::limbSkin(p, limb, std::sqrt(gap));
    }
  }

  // Relax limb blend weights across mesh edges for smooth shoulder and hip
  // transitions. The sculpt is split along its UV seams, so the copies of one
  // point are first gathered: left apart they would relax to different
  // weights and the skin would open along every seam as the limb moved.
  std::vector<uint32_t> same(count);
  {
    std::unordered_map<uint64_t, uint32_t> first;
    first.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
      const V3 p = verts[i].pos;
      auto cell = [](float x) { return uint64_t(std::llround(x * 2e5f) + (1 << 20)); };
      uint64_t key = cell(p.x) << 42 | cell(p.y) << 21 | cell(p.z);
      same[i] = first.emplace(key, i).first->second;
    }
  }
  std::vector<uint32_t> edges;
  edges.reserve(index.size() * 2);
  for (size_t i = 0; i + 2 < index.size(); i += 3) {
    if (verts[index[i]].kind == 70.f)
      for (int k = 0; k < 3; ++k)
        edges.insert(edges.end(),
                     {same[index[i + k]], same[index[i + (k + 1) % 3]]});
  }
  // Skin that is plainly limb keeps its whole share and skin that is plainly
  // trunk keeps none. Between them the share settles to the mean of its
  // neighbours, which spreads the shear of a moving limb as evenly as the
  // mesh allows instead of gathering it in a crease.
  std::vector<std::array<float, 5>> sum(count);
  for (int pass = 0; pass < 160; ++pass) {
    std::fill(sum.begin(), sum.end(), std::array<float, 5>{});
    for (size_t i = 0; i < edges.size(); i += 2) {
      uint32_t a = edges[i], b = edges[i + 1];
      if (pawOwner[a] >= 0)
        continue;
      // Near neighbours count for more, so a sliver takes one share whole.
      float pull = 1 / std::max(length(verts[a].pos - verts[b].pos), 2e-4f);
      auto &to = sum[a];
      for (int limb = 0; limb < 4; ++limb) {
        float w = (pawOwner[b] == limb) ? 1.f : skins[b][limb].blend;
        to[limb] += w * pull;
      }
      to[4] += pull;
    }
    for (uint32_t i = 0; i < count; ++i)
      if (sum[i][4] > 0 && pawOwner[i] < 0)
        for (int limb = 0; limb < 4; ++limb) {
          auto &skin = skins[i][limb];
          if (!skin.fixed && skin.core < .97f)
            skin.blend = sum[i][limb] / sum[i][4];
        }
  }
  for (uint32_t i = 0; i < count; ++i)
    if (same[i] != i)
      skins[i] = skins[same[i]];

  const V3 neck = rig::skullBase - rig::neckBase;
  const float neckLen2 = dot(neck, neck);
  const V3 earAxisR = rig::earTip - rig::earBase;
  const float earLen2 = dot(earAxisR, earAxisR);
  const V3 earBaseL{-rig::earBase.x, rig::earBase.y, rig::earBase.z};
  const V3 earAxisL{-earAxisR.x, earAxisR.y, earAxisR.z};

  for (uint32_t i = 0; i < count; ++i) {
    auto &v = verts[i];
    v.u = v.v = 0.f;
    if (v.kind == 71.f) {
      // Pinna: u = 5 + 0.99 * alongPinna, v = 1
      bool right = v.pos.x >= 0.f;
      V3 base = right ? rig::earBase : earBaseL;
      V3 axis = right ? earAxisR : earAxisL;
      float along = std::clamp(dot(v.pos - base, axis) / std::max(1e-5f, earLen2), 0.f, 1.f);
      v.u = rig::headGroup + rig::full * along;
      v.v = 1.f;
    } else if (v.kind == 73.f) {
      // Eyes & nose ride the skull rigidly
      v.u = rig::headGroup;
      v.v = 1.f;
    } else if (v.kind == 74.f) {
      // Real Tripo sculpted leaf-vaned tail: v runs 0 (rump root) to 1 (leaf tip)
      v.u = 0.f;
      v.v = std::clamp((v.pos.z - rig::tailRootZ) / rig::tailLen, 0.f, 1.f);
    } else if (pawOwner[i] >= 0) {
      // Paw rides the IK contact foot cleanly
      v.u = float(pawOwner[i] + 1) + rig::full;
      v.v = rig::paw;
    } else {
      // Neck and head: everything above and ahead of the plane through the
      // base of the neck. The weight is nothing at the plane itself, so the
      // nape and the throat stay whole as the head turns.
      float neckAlong = dot(v.pos - rig::neckBase, neck) / std::max(1e-5f, neckLen2);
      if (neckAlong > 0.f) {
        v.u = rig::headGroup;
        v.v = std::clamp(neckAlong, 0.f, 1.f);
      } else {
        rig::Skin best;
        int owner = -1;
        for (int limb = 0; limb < 4; ++limb)
          if (skins[i][limb].blend > best.blend)
            best = skins[i][limb], owner = limb;
        if (owner >= 0 && best.blend > .02f) {
          v.u = float(owner + 1) + rig::full * std::min(best.blend, 1.f);
          v.v = std::min(best.along, rig::limbEnd);
        }
      }
    }
  }
}

inline void computeSmoothNormals(std::vector<RunnerVertex> &verts,
                                 const std::vector<uint32_t> &index,
                                 int passes = 10) {
  const size_t n = verts.size();
  std::vector<V3> cur(n), acc(n);
  std::vector<float> wt(n);
  for (size_t i = 0; i < n; ++i)
    cur[i] = verts[i].normal;
  for (int p = 0; p < passes; ++p) {
    std::fill(acc.begin(), acc.end(), V3{0, 0, 0});
    std::fill(wt.begin(), wt.end(), 0.f);
    for (size_t i = 0; i + 2 < index.size(); i += 3) {
      uint32_t tri[3] = {index[i], index[i + 1], index[i + 2]};
      for (int k = 0; k < 3; ++k) {
        uint32_t a = tri[k], b = tri[(k + 1) % 3];
        acc[a] = acc[a] + cur[b];
        wt[a] += 1.f;
        acc[b] = acc[b] + cur[a];
        wt[b] += 1.f;
      }
    }
    for (size_t i = 0; i < n; ++i) {
      if (wt[i] > 0.f) {
        V3 avg = acc[i] * (1.f / wt[i]);
        V3 blended = cur[i] * 0.45f + avg * 0.55f;
        float len = length(blended);
        cur[i] = len > 1e-5f ? blended * (1.f / len) : verts[i].normal;
      }
    }
  }
  for (size_t i = 0; i < n; ++i)
    verts[i].smoothNormal = cur[i];
}

inline bool loadBodyIndexed(std::vector<RunnerVertex> &verts,
                            std::vector<uint32_t> &index,
                            const std::filesystem::path &path) {
  std::ifstream stream(path, std::ios::binary);
  auto readBytes = [&](void *dst, size_t n) {
    if (!stream.read(reinterpret_cast<char *>(dst), std::streamsize(n)))
      throw std::runtime_error("Incomplete Cliff Runner mesh: " + path.string());
  };
  auto readU32 = [&]() {
    uint32_t v = 0;
    readBytes(&v, 4);
    return v;
  };
  uint32_t magic = readU32();
  auto count = readU32(), faces = readU32();
  if (count > 150000 || faces > 300000)
    throw std::runtime_error("Invalid Cliff Runner counts");

  verts.assign(count, RunnerVertex{});
  bool hasTripoTail = false;
  bool hasSmoothNormals = false;

  if (magic == 0x33465243u) { // "CRF3" (Tripo PBR + SmoothNormals + RelaxedFur + Groom + Tail)
    hasSmoothNormals = true;
    for (auto &v : verts) {
      float f[15];
      uint8_t kind = 70;
      readBytes(f, sizeof(f));
      readBytes(&kind, 1);
      v.pos = {f[0], f[1], f[2]};
      v.normal = {f[3], f[4], f[5]};
      v.smoothNormal = {f[6], f[7], f[8]};
      v.texU = f[9];
      v.texV = f[10];
      v.furLen = f[11];
      v.groom = {f[12], f[13], f[14]};
      v.kind = float(kind);
      if (kind == 74)
        hasTripoTail = true;
    }
  } else if (magic == 0x32465243u) { // "CRF2" (Tripo PBR + Fur + Groom + Tail)
    for (auto &v : verts) {
      float f[12];
      uint8_t kind = 70;
      readBytes(f, sizeof(f));
      readBytes(&kind, 1);
      v.pos = {f[0], f[1], f[2]};
      v.normal = {f[3], f[4], f[5]};
      v.smoothNormal = v.normal;
      v.texU = f[6];
      v.texV = f[7];
      v.furLen = f[8];
      v.groom = {f[9], f[10], f[11]};
      v.kind = float(kind);
      if (kind == 74)
        hasTripoTail = true;
    }
  } else if (magic == 0x31465243u) { // "CRF1" legacy fallback
    auto readU16 = [&]() {
      uint16_t u = 0;
      readBytes(&u, 2);
      int val = int(u);
      return (val >= 32768 ? val - 65536 : val) / 30000.f;
    };
    for (auto &v : verts) {
      v.pos = {readU16(), readU16(), readU16()};
      v.normal = {readU16(), readU16(), readU16()};
      v.smoothNormal = v.normal;
      uint8_t kind = 70;
      readBytes(&kind, 1);
      v.kind = float(kind);
    }
  } else {
    throw std::runtime_error("Invalid Cliff Runner mesh header");
  }

  index.resize(3 * size_t(faces));
  readBytes(index.data(), index.size() * sizeof(uint32_t));
  for (auto i : index)
    if (i >= count)
      throw std::runtime_error("Invalid Cliff Runner index");

  if (!hasSmoothNormals)
    computeSmoothNormals(verts, index, 10);
  // Sanitize any degenerate zero-length rest normals or groom tangents so GPU
  // transform-feedback posing never emits NaN normals into the G-buffer.
  for (auto &v : verts) {
    if (dot(v.smoothNormal, v.smoothNormal) < 1e-8f)
      v.smoothNormal = dot(v.normal, v.normal) >= 1e-8f ? unit(v.normal) : V3{0.f, 1.f, 0.f};
    if (dot(v.normal, v.normal) < 1e-8f)
      v.normal = v.smoothNormal;
    if (dot(v.groom, v.groom) < 1e-8f)
      v.groom = {0.f, 0.f, 1.f};
  }
  rigBody(verts, index);
  return hasTripoTail;
}

// Generate silky multi-segment groomed hair-card ribbons ONLY on anatomical hair zones
// (NEVER plastered across the smooth flanks/ribs!).
//   Tier 0: subtle wispy chest ruff & haunch-edge feathering (delicate in default ShortFur)
//   Tier 1: silky flowing golden dorsal neck/spine mane, plush chest ruff & tail-base plume (LongFlowing / Hybrid)
inline void buildHairCards(const std::vector<RunnerVertex> &bodyVerts,
                           std::vector<fur_system::HairCardVertex> &out) {
  out.clear();
  std::array<std::unordered_set<int64_t>, 2> grid;

  auto hashCell = [](V3 p, float step) -> int64_t {
    int64_t ix = int64_t(std::floor(p.x / step)) + 4096;
    int64_t iy = int64_t(std::floor(p.y / step)) + 4096;
    int64_t iz = int64_t(std::floor(p.z / step)) + 4096;
    return (ix << 28) ^ (iy << 14) ^ iz;
  };

  uint32_t rng = 0x9E3779B9u;
  auto nextF = [&]() {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return float(rng & 0x00FFFFFFu) / float(0x01000000u);
  };

  auto emitRibbon = [&](const RunnerVertex &v, int tier, float baseLen, float halfW) {
    constexpr int segs = 10;
    float seedVal = float(tier) + 0.01f + 0.98f * nextF();
    float len = baseLen * (0.80f + 0.40f * nextF());
    float hw = halfW * (0.85f + 0.30f * nextF());
    auto mk = [&](float cu, float cv) {
      fur_system::HairCardVertex h;
      h.rootPos = v.pos;
      h.rootNormal = v.smoothNormal;
      h.rigU = v.u;
      h.rigV = v.v;
      h.kind = v.kind;
      h.bodyU = v.texU;
      h.bodyV = v.texV;
      h.cardU = cu;
      h.cardV = cv;
      h.baseLen = len;
      h.cardW = hw;
      h.groom = v.groom;
      h.seed = seedVal;
      return h;
    };
    for (int s = 0; s < segs; ++s) {
      float v0 = float(s) / float(segs);
      float v1 = float(s + 1) / float(segs);
      auto a = mk(-1.f, v0), b = mk(1.f, v0), c = mk(1.f, v1), d = mk(-1.f, v1);
      out.insert(out.end(), {a, b, c, a, c, d});
    }
  };

  for (const auto &v : bodyVerts) {
    if (v.kind != 70.f && v.kind != 74.f)
      continue;
    if (v.furLen < 0.28f)
      continue;
    const V3 p = v.pos;
    const float ax = std::fabs(p.x);

    // Strictly exclude face, muzzle, cheeks, ears, lower legs/paws, and tail leaf vane!
    if (p.z < -0.172f) continue;
    if (p.y < -0.025f) continue;

    // Tier 0: Delicate wispy chest/throat ruff (active subtly in ShortFur, blooms in LongFlowing)
    bool isChestRuff = (p.z > -0.172f && p.z < -0.082f && p.y > -0.005f && p.y < 0.120f &&
                        ax < 0.050f && v.smoothNormal.z < 0.15f);
    if (isChestRuff && grid[0].insert(hashCell(p, 0.0068f)).second) {
      emitRibbon(v, 0, 0.022f, 0.0046f);
      continue;
    }

    // Tier 1: Silky golden dorsal neck/spine mane, cheek-jaw feathering & tail-base plume
    bool isDorsalMane = (p.z > -0.168f && p.z < 0.160f && p.y > 0.090f &&
                         ax < 0.036f && v.smoothNormal.y > 0.36f);
    bool isNeckMane = (p.z > -0.168f && p.z < -0.072f && p.y > 0.050f && p.y < 0.165f &&
                       ax < 0.052f && v.smoothNormal.z < 0.30f);
    // The furred stalk of the tail, as far as the bare leaf vane.
    bool isTailPlume = (v.kind == 74.f && v.furLen > 0.38f);
    if ((isDorsalMane || isNeckMane || isTailPlume) &&
        grid[1].insert(hashCell(p, 0.0068f)).second) {
      float len = isTailPlume ? 0.026f : (isDorsalMane ? 0.022f : 0.023f);
      emitRibbon(v, 1, len, 0.0048f);
    }
  }
}

// The long hair of the wild coat, one lock to a patch of skin: a ruff on the
// chest, a crest down the neck and back, a plume along the stalk of the tail,
// a mantle that feathers over the root of each wing, breeches behind the
// thighs and a fringe under the belly. The flanks and legs stay sleek.
inline void buildHairLocks(const std::vector<RunnerVertex> &verts,
                           std::vector<HairLock> &out) {
  out.clear();
  std::array<std::unordered_set<int64_t>, 6> taken;
  auto cell = [](V3 p, float step) -> int64_t {
    int64_t ix = int64_t(std::floor(p.x / step)) + 4096;
    int64_t iy = int64_t(std::floor(p.y / step)) + 4096;
    int64_t iz = int64_t(std::floor(p.z / step)) + 4096;
    return (ix << 28) ^ (iy << 14) ^ iz;
  };
  uint32_t rng = 0x7F4A7C15u;
  auto draw = [&]() {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return float(rng & 0x00FFFFFFu) / float(0x01000000u);
  };
  for (uint32_t i = 0; i < verts.size(); ++i) {
    const auto &v = verts[i];
    if ((v.kind != 70.f && v.kind != 74.f) || v.furLen < .25f)
      continue;
    const V3 p = v.pos, n = v.smoothNormal;
    const float ax = std::fabs(p.x);
    int zone = -1;
    float length = 0, width = .0050f, spacing = .0068f;
    if (v.kind == 74.f) {
      // Sleek furred tail stalk tapering cleanly into the amber leaf vane.
      zone = HairLock::Plume;
      float along = (p.z - rig::tailRootZ) / rig::tailLen;
      length = .016f + .018f * ease(along / .15f) * ease((v.furLen - .25f) / .5f);
      width = .0048f;
      spacing = .0054f;
    } else if (p.z < -.172f || p.y < -.030f) {
      continue; // the face and the legs stay clean
    } else if (p.z > -.172f && p.z < -.082f && p.y > -.005f && p.y < .120f &&
               ax < .050f && n.z < .15f) {
      zone = HairLock::Ruff;
      length = .020f;
      width = .0030f;
      spacing = .0048f;
    } else if ((p.z > -.168f && p.z < .160f && p.y > .090f && ax < .034f &&
                n.y > .40f) ||
               (p.z > -.168f && p.z < -.072f && p.y > .050f && p.y < .165f &&
                ax < .052f && n.z < .30f)) {
      zone = HairLock::Mane;
      // A crisp crest on the neck that runs out along the dorsal ochre stripe.
      length = .018f - .006f * ease((p.z + .06f) / .12f);
      width = .0042f;
      spacing = .0058f;
    } else if (p.z > -.115f && p.z < .055f && p.y > .068f && p.y < .152f &&
               ax > .020f && n.y > -.15f) {
      // Shoulder-wing-torso mantle: fine combed locks feather smoothly across
      // the scapular wing root without hiding joint bends or the folding wing.
      zone = HairLock::Mantle;
      length = .019f;
      width = .0044f;
      spacing = .0052f;
    } else if (p.z > .105f && p.y > -.060f && p.y < .068f && n.z > .34f) {
      zone = HairLock::Breeches;
      length = .014f;
      width = .0038f;
      spacing = .0068f;
    } else if (p.y < .012f && p.z > -.060f && p.z < .100f && ax < .050f &&
               n.y < -.45f) {
      zone = HairLock::Belly;
      length = .013f;
      width = .0040f;
    }
    if (zone < 0 || !taken[zone].insert(cell(p, spacing)).second)
      continue;
    out.push_back({i, length * (.80f + .40f * draw()), width * (.85f + .30f * draw()),
                   float(zone) + .01f + .98f * draw()});
  }
}

// Wing membranes carry fan coordinates for poseRunner(): floor(u) is the
// panel around the wrist, fract(u) runs across it and v runs wrist to rim.
// The points are wingWrist and wingRim of flight_shader.hpp, which places
// every wing vertex; these only shape the fallback when no sculpt is found.
namespace wing {
constexpr int panels = 7, across = 8, along = 8;
constexpr float seam = .002f; // keeps floor(u) on the vertex's own panel
constexpr float scallop = .0975f;
constexpr V3 wrist{.3818f, .1744f, -.1204f};
constexpr V3 rim[panels + 1] = {
    {.0360f, .1120f, -.0580f}, {.0420f, .0420f, .1300f},
    {.2843f, .0470f, .3560f},  {.5573f, .0210f, .3320f},
    {.8017f, .0002f, .2605f},  {.9538f, -.0219f, .1032f},
    {.7393f, .0756f, -.0008f}, {.5300f, .1432f, -.0775f}};
} // namespace wing

inline bool appendSculptedWings(std::vector<RunnerVertex> &verts,
                                std::vector<uint32_t> &indices,
                                const std::filesystem::path &wingsPath) {
  if (!std::filesystem::exists(wingsPath))
    return false;
  std::ifstream stream(wingsPath, std::ios::binary);
  if (!stream)
    return false;
  auto readBytes = [&](void *dst, size_t n) {
    return bool(stream.read(reinterpret_cast<char *>(dst), std::streamsize(n)));
  };
  uint32_t magic = 0, nVerts = 0, nTris = 0;
  if (!readBytes(&magic, 4) || magic != 0x31575243u) // "CRW1"
    return false;
  if (!readBytes(&nVerts, 4) || !readBytes(&nTris, 4) || nVerts > 100000 || nTris > 200000)
    return false;

  const uint32_t base = uint32_t(verts.size());
  verts.reserve(verts.size() + nVerts);
  for (uint32_t i = 0; i < nVerts; ++i) {
    float f[14];
    if (!readBytes(f, sizeof(f)))
      return false;
    RunnerVertex rv;
    rv.pos = {f[0], f[1], f[2]};
    rv.normal = {f[3], f[4], f[5]};
    rv.smoothNormal = rv.normal;
    rv.u = f[6];
    rv.v = f[7];
    rv.kind = 72.f;
    rv.texU = f[8];
    rv.texV = f[9];
    rv.furLen = f[10]; // boneFlag: 0 = membrane, 1 = sculpted 3D wing bone/arm/claw
    rv.groom = {f[11], f[12], f[13]}; // local 3D bone offset (offU, offV, offN)
    verts.push_back(rv);
  }
  std::vector<uint32_t> wIdx(size_t(nTris) * 3);
  if (!readBytes(wIdx.data(), wIdx.size() * sizeof(uint32_t)))
    return false;
  indices.reserve(indices.size() + wIdx.size());
  for (uint32_t idx : wIdx)
    indices.push_back(base + idx);
  return true;
}

inline RunnerMesh buildRunnerMesh(const std::filesystem::path &bodyPath) {
  RunnerMesh mesh;
  const bool hasTripoTail = loadBodyIndexed(mesh.verts, mesh.indices, bodyPath);
  buildHairCards(mesh.verts, mesh.hairCards);
  buildHairLocks(mesh.verts, mesh.hairLocks);

  auto emitQuad = [&](const RunnerVertex &a, const RunnerVertex &b,
                      const RunnerVertex &c, const RunnerVertex &d) {
    uint32_t base = uint32_t(mesh.verts.size());
    mesh.verts.insert(mesh.verts.end(), {a, b, c, d});
    mesh.indices.insert(mesh.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
  };
  if (!hasTripoTail) {
    auto tail = [](float t, float a) {
      float vane = ease((t - .60f) / .25f) * ease((1 - t) / .15f);
      float r = .042f * (1 - t) + .001f;
      V3 p = {std::cos(a) * (r + vane * .028f),
              .086f + .024f * t + r * .72f * std::sin(a),
              rig::tailRootZ + t * rig::tailLen};
      RunnerVertex rv;
      rv.pos = p;
      rv.normal = unit({std::cos(a), std::sin(a), .07f});
      rv.smoothNormal = rv.normal;
      rv.u = a;
      rv.v = t;
      rv.kind = 74.f;
      return rv;
    };
    for (int j = 0; j < 24; ++j)
      for (int k = 0; k < 12; ++k) {
        float t = j / 24.f, a = k * 2 * pi / 12;
        emitQuad(tail(t, a), tail(t, a + 2 * pi / 12),
                 tail(t + 1 / 24.f, a + 2 * pi / 12), tail(t + 1 / 24.f, a));
      }
  }
  mesh.bodyIndexCount = uint32_t(mesh.indices.size());

  // Append sculpted 3D bat-wings (CRW1) if present, else procedural fallback
  auto wingsPath = bodyPath.parent_path() / "runner-wings.bin";
  mesh.hasSculptedWings = appendSculptedWings(mesh.verts, mesh.indices, wingsPath);
  if (!mesh.hasSculptedWings) {
    for (float hand : {-1.f, 1.f}) {
      for (int panel = 0; panel < wing::panels; ++panel) {
        auto point = [&](float u, float v) {
          V3 rim = wing::rim[panel] * (1 - u) + wing::rim[panel + 1] * u;
          if (panel >= 1 && panel <= 4)
            rim.z -= wing::scallop * std::sin(pi * u);
          auto p = wing::wrist * (1 - v) + rim * v;
          p.y += .0325f * std::sin(pi * v) + .0247f * std::sin(pi * u) * v;
          return V3{p.x * hand, p.y, p.z};
        };
        auto vertex = [&](float u, float v) {
          auto n = unit(cross(point(u + .001f, v) - point(u - .001f, v),
                              point(u, v + .001f) - point(u, v - .001f)));
          if (n.y < 0) n = n * -1.f;
          RunnerVertex rv;
          rv.pos = point(u, v);
          rv.normal = n;
          rv.smoothNormal = n;
          rv.u = float(panel) + wing::seam + u * (1 - 2 * wing::seam);
          rv.v = v;
          rv.kind = 72.f;
          rv.texU = 0.02f + 0.96f * ((panel + u) / float(wing::panels));
          rv.texV = 0.02f + 0.96f * v;
          rv.furLen = 0.f;
          rv.groom = {0, 0, 0};
          return rv;
        };
        for (int j = 0; j < wing::along; ++j)
          for (int k = 0; k < wing::across; ++k) {
            float u0 = k / float(wing::across), u1 = (k + 1) / float(wing::across);
            float v0 = j / float(wing::along), v1 = (j + 1) / float(wing::along);
            emitQuad(vertex(u0, v0), vertex(u1, v0), vertex(u1, v1), vertex(u0, v1));
          }
      }
    }
  }
  mesh.wingIndexCount = uint32_t(mesh.indices.size()) - mesh.bodyIndexCount;
  return mesh;
}

inline void appendCrossing(std::vector<Vertex> &out) {
  using namespace outcrop_forest;
  auto home = perch(0).center, island = perch(1).center;
  // Living shore trees bracket the launch. Across the water only the old
  // root flares and broken wood remain above the tide.
  for (int j = 0; j < 9; ++j) {
    float side = j % 2 ? 1.f : -1.f;
    float x = home.x + side * (5.6f + 2.8f * j),
          z = home.z + 3.f + (j % 3) * 5.f;
    makeTree(out, x, z, 1.1f + .17f * (j % 4), 23.f + 2.7f * (j % 5), false,
             981 + j * 712, j < 4);
  }
  for (int j = 0; j < 3; ++j) {
    V3 root = island + V3{j == 0   ? -12.f
                          : j == 1 ? 11.f
                                   : -19.f,
                          0,
                          j == 0   ? 13.f
                          : j == 1 ? 29.f
                                   : -4.f};
    float y = outcrop_terrain::height(root.x, root.z) - .3f;
    Tree snag{
        root.x,   root.z, y,    1.27f + .21f * j,    sea - y + 3.f + j * 1.7f,
        1.1f * j, 1.5f,   -.7f, 2308u + uint32_t(j), true};
    trunk(out, snag, true);
  }
  for (int i = 0; i < 2; ++i) {
    auto p = perch(i);
    float base = outcrop_terrain::height(p.center.x, p.center.z) - .3f;
    // A splintered crown surrounds the pale heartwood landing surface.
    auto ring = [&](float a, float t) {
      float root = (1 - ease(t / .72f));
      float flare = root * std::pow(.5f + .5f * std::cos(7 * a + .6f * t), 3.f);
      float r = p.radius + .076f * std::sin(11 * a + .5f * t) + flare * 3.4f +
                (.42f + .26f * std::cos(3 * a)) * std::sin(pi * t);
      return Vertex{{p.center.x + r * std::cos(a),
                     base + (p.center.y - base) * t,
                     p.center.z + r * std::sin(a)},
                    unit({std::cos(a), root * .12f, std::sin(a)}),
                    a * p.radius * .65f,
                    t * (p.center.y - base) * .45f,
                    78};
    };
    constexpr int sides = 64;
    for (int j = 0; j < sides; ++j) {
      float a = j * tau / sides, b = (j + 1) * tau / sides;
      for (int k = 0; k < 8; ++k)
        quad(out, ring(a, k / 8.f), ring(b, k / 8.f), ring(b, (k + 1) / 8.f),
             ring(a, (k + 1) / 8.f));
      auto top = [&](float angle, float radius) {
        auto v = ring(angle, 1);
        v.pos = p.center + (v.pos - p.center) * radius;
        v.normal = {0, 1, 0};
        v.kind = 76;
        v.u = v.pos.x - p.center.x;
        v.v = v.pos.z - p.center.z;
        return v;
      };
      out.insert(out.end(), {top(a, 0), top(a, 1), top(b, 1)});
    }
    // Shattered cambium around the cut. Each tooth runs continuously down
    // into a fluted root at the tide line instead of ending at the shelf.
    float foot = i ? sea - .65f : base;
    auto shell = [&](float a, float t) {
      float wave = std::cos(a), flank = std::pow(std::abs(wave), 3.f);
      float ridges =
          std::pow(.5f + .5f * std::cos(17 * a + .48f * std::sin(4 * a)), 2.5f);
      float tooth =
          std::pow(.5f + .5f * std::cos(29 * a + .81f * std::sin(9 * a)), 3.f);
      float crest = p.center.y - .27f +
                    flank * (1.0f + tooth * 1.52f + ridges * 2.28f) *
                        (wave < 0 ? 1.33f : .85f);
      float toe = std::pow(1.f - t, 3.f);
      float span = p.radius + .065f + .095f * std::sin(11 * a) +
                   (.39f + 1.16f * ridges) * (1 - t) +
                   toe * (2.5f + 4.5f * ridges) +
                   flank * (.12f + .15f * ridges);
      return V3{p.center.x + std::cos(a) * span, foot + (crest - foot) * t,
                p.center.z + std::sin(a) * span};
    };
    auto fluting = [&](float a, float t) {
      auto n = unit(cross(shell(a, t + .001f) - shell(a, t - .001f),
                          shell(a + .001f, t) - shell(a - .001f, t)));
      return Vertex{shell(a, t), n, a * 2.3f, t * (p.center.y - foot) * .55f,
                    6.f};
    };
    constexpr int flutes = 230, bands = 12;
    for (int j = 0; j < flutes; ++j) {
      float a = tau * j / flutes, b = tau * (j + 1) / flutes;
      for (int k = 0; k < bands; ++k)
        quad(out, fluting(a, k / float(bands)), fluting(b, k / float(bands)),
             fluting(b, (k + 1) / float(bands)),
             fluting(a, (k + 1) / float(bands)));
      auto inside = [&](float angle) {
        auto v = ring(angle, 1.f);
        v.pos = p.center + (v.pos - p.center) * .96f;
        v.normal = {0, 1, 0};
        v.u = angle * 2.3f;
        v.v = 1.f;
        v.kind = 6;
        return v;
      };
      quad(out, fluting(a, 1), fluting(b, 1), inside(b), inside(a));
    }
    if (i) {
      // Silt and ledges collect between the spreading toes.
      for (int j = 0; j < 55; ++j) {
        float a = j * 2.39996f, d = 4.3f + 3.6f * random01(281 + j);
        float size = .45f + 1.35f * random01(187 + j);
        V3 c = p.center +
               V3{d * std::cos(a), sea - p.center.y - .27f, d * std::sin(a)};
        auto rock = [&](float phi, float lat) {
          float rr = size * (1 + .13f * std::sin(3 * phi + .87f * j) +
                             .081f * std::cos(7 * phi - lat));
          V3 n = {std::cos(phi) * std::cos(lat), std::sin(lat),
                  std::sin(phi) * std::cos(lat)};
          V3 v = c + V3{n.x * rr * 1.4f, n.y * rr * .70f, n.z * rr};
          return Vertex{v, unit({n.x * .72f, n.y * 1.43f, n.z}), v.x, v.z, 11};
        };
        for (int h = 0; h < 4; ++h)
          for (int r = 0; r < 12; ++r) {
            float a0 = r * tau / 12, a1 = (r + 1) * tau / 12,
                  l0 = -.36f + h * .48f, l1 = l0 + .48f;
            quad(out, rock(a0, l0), rock(a1, l0), rock(a1, l1), rock(a0, l1));
          }
      }
    }
    for (int j = 0; j < 10; ++j) {
      float a = j * 2.39996f + .31f * i;
      auto c = p.center + V3{2.1f * std::cos(a), -.09f, 2.1f * std::sin(a)};
      if (std::abs(std::cos(a)) > .36f) {
        frond(out, c, a, .41f + .14f * std::sin(j * 13.f), .16f, .19f, 9, .42f,
              a, Spray::GroundFern, true);
      }
    }
    for (int j = 0; j < (i ? 6 : 5); ++j) {
      float hand = j % 2 ? 1.f : -1.f,
            x = hand * (1.75f + .18f * std::sin(j * 17.f)),
            z = (j / 2 - 1) * .97f;
      float h = (j < 2 ? (i ? (j ? 5.6f : 8.8f) : 3.8f) : 1.9f) +
                .89f * std::sin(j * 5.f);
      auto c = p.center + V3{x, 0, z};
      std::array<V3, 5> spine{{c + V3{-hand * .35f, -4.3f, 0},
                               c + V3{0, -.2f, 0},
                               c + V3{hand * .26f, .46f * h, -.24f},
                               c + V3{hand * .61f, .89f * h, -.55f},
                               c + V3{hand * .84f, h, -.48f}}};
      limb(out, spine, std::array<float, 5>{.86f, .71f, .44f, .21f, .065f},
           j * .69f, 17);
      if (j < 2) {
        V3 elbow = spine[2];
        std::array<V3, 4> bough{{elbow, elbow + V3{hand * 1.1f, .30f, -.33f},
                                 elbow + V3{hand * 1.92f, .51f, -1.13f},
                                 elbow + V3{hand * 2.44f, 1.85f, -1.87f}}};
        limb(out, bough, std::array<float, 4>{.36f, .26f, .17f, .025f},
             .73f * j, 11);
      }
    }
  }
}
} // namespace cliff_flight
