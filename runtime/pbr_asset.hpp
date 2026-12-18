#pragma once
#include "common.hpp"
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <png.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace pbr_asset {

inline constexpr char kMagic[8] = {'C', 'W', 'E', 'P', 'B', 'R', '1', '\0'};
inline constexpr uint32_t kVersion = 1;
inline constexpr uint32_t kVersionSkinned = 2;
inline constexpr uint32_t kFlagSkinned = 1u << 2;
inline constexpr uint32_t kFlagMorphTargets = 1u << 3;
inline constexpr uint32_t kFlagBodyRegionMask = 1u << 4;
inline constexpr uint32_t kFlagMaterialProfiles = 1u << 5;
enum BodyRegionBit : uint32_t {
  RegionNone = 0, RegionHead = 1 << 0, RegionNeck = 1 << 1, RegionTorso = 1 << 2,
  RegionUpperArms = 1 << 3, RegionForearms = 1 << 4, RegionHands = 1 << 5,
  RegionPelvis = 1 << 6, RegionThighs = 1 << 7, RegionShins = 1 << 8, RegionFeet = 1 << 9
};
// Region indices 10..15 are reserved. The cooker uses 15 for unassigned vertices.
enum class ShadingModel : uint8_t { Standard, Skin, Eye, Hair };
struct MorphDelta { uint32_t vertexIndex; V3 deltaPos, deltaNormal; };
static_assert(sizeof(MorphDelta) == 28);
struct MorphTarget { std::string name; std::vector<MorphDelta> deltas; };

inline constexpr uint32_t kMaxSkinBones = 96;
inline constexpr uint32_t kBoneFlagHeadMask = 1u << 0;
inline constexpr uint32_t kFlagOrganicDetail = 1u << 0;
inline constexpr uint32_t kFlagWindSway = 1u << 1;

struct PbrVertex {
  V3 pos{};
  V3 normal{};
  float tx = 1.f, ty = 0.f, tz = 0.f, tw = 1.f;
  float u = 0.f, v = 0.f;
};
static_assert(sizeof(PbrVertex) == 48, "PbrVertex must be 48 bytes");

struct LodRange {
  uint32_t firstSubmesh = 0;
  uint32_t submeshCount = 0;
};

struct Part {
  std::string name;
  int32_t parentIndex = -1;
  V3 pivot{};
  V3 boundsLow{};
  V3 boundsHigh{};
};

enum class AlphaMode : uint32_t {
  Opaque = 0,
  Mask = 1,
  Blend = 2,
};

struct Material {
  std::string name;
  std::array<float, 4> baseColor{1.f, 1.f, 1.f, 1.f};
  float metallic = 0.f;
  float roughness = 0.65f;
  std::array<float, 3> emissive{0.f, 0.f, 0.f};
  float normalScale = 1.f;
  float occlusionStrength = 1.f;
  float alphaCutoff = 0.5f;
  AlphaMode alphaMode = AlphaMode::Opaque;
  bool doubleSided = false;
  int32_t albedoTex = -1;
  int32_t normalTex = -1;
  int32_t ormTex = -1;
  int32_t emissiveTex = -1;
  ShadingModel shadingModel = ShadingModel::Standard;
  V3 subsurfaceColor{.95f, .32f, .18f}, specularTint{1, 1, 1};
};

struct TextureBlob {
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t channels = 4;
  bool isSrgb = true;
  std::vector<uint8_t> pngBytes;
};

struct Submesh {
  uint32_t lod = 0;
  uint32_t partIndex = 0;
  uint32_t materialIndex = 0;
  uint32_t firstIndex = 0;
  uint32_t indexCount = 0;
};

inline Matrix identityMatrix() {
  return {{{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}}};
}

struct SkinVertex {
  uint16_t joints[4]{0, 0, 0, 0};
  float weights[4]{1, 0, 0, 0};
};
static_assert(sizeof(SkinVertex) == 24);

using Quaternion = std::array<float, 4>; // xyzw

struct BonePose {
  V3 pos{};
  Quaternion rot{0, 0, 0, 1};
  V3 scale{1, 1, 1};
};

struct Bone {
  std::string name;
  int32_t parentIndex = -1;
  uint32_t flags = 0;
  Matrix inverseBindMatrix = identityMatrix();
  V3 bindPos{};
  Quaternion bindRot{0, 0, 0, 1};
  V3 bindScale{1, 1, 1};
};

struct AnimClip {
  std::string name;
  float duration = 0.f, sampleRate = 30.f;
  uint32_t frameCount = 0, boneCount = 0;
  std::vector<V3> posSamples;
  std::vector<Quaternion> rotSamples;
  std::vector<V3> scaleSamples;
};

inline Matrix translationMatrix(V3 t) {
  return {{{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, t.x, t.y, t.z, 1}}};
}

inline Matrix rotationAxisMatrix(V3 axis, float radians) {
  V3 a = unit(axis);
  float c = std::cos(radians), s = std::sin(radians), ic = 1.f - c;
  return {{{c + a.x * a.x * ic, a.y * a.x * ic + a.z * s, a.z * a.x * ic - a.y * s, 0,
            a.x * a.y * ic - a.z * s, c + a.y * a.y * ic, a.z * a.y * ic + a.x * s, 0,
            a.x * a.z * ic + a.y * s, a.y * a.z * ic - a.x * s, c + a.z * a.z * ic, 0,
            0, 0, 0, 1}}};
}

inline std::vector<uint8_t> decodePngRgba(const std::vector<uint8_t> &pngBytes,
                                          uint32_t &outW, uint32_t &outH) {
  if (pngBytes.empty())
    throw std::runtime_error("Empty embedded PNG texture");
  png_image img{};
  img.version = PNG_IMAGE_VERSION;
  if (!png_image_begin_read_from_memory(&img, pngBytes.data(), pngBytes.size()))
    throw std::runtime_error(std::string("Invalid embedded PNG: ") + img.message);
  img.format = PNG_FORMAT_RGBA;
  outW = img.width;
  outH = img.height;
  std::vector<uint8_t> pixels(PNG_IMAGE_SIZE(img));
  if (!png_image_finish_read(&img, nullptr, pixels.data(), 0, nullptr)) {
    std::string msg = img.message;
    png_image_free(&img);
    throw std::runtime_error("Failed decoding embedded PNG: " + msg);
  }
  png_image_free(&img);
  return pixels;
}

struct Package {
  uint32_t flags = 0;
  V3 boundsLow{};
  V3 boundsHigh{};
  V3 center{};
  float radius = 1.f;
  std::vector<LodRange> lods;
  std::vector<Part> parts;
  std::vector<Material> materials;
  std::vector<TextureBlob> textures;
  std::vector<Submesh> submeshes;
  std::vector<PbrVertex> vertices;
  std::vector<uint32_t> indices;

  std::vector<SkinVertex> skinVertices;
  std::vector<Bone> bones;
  std::vector<AnimClip> clips;

  std::vector<MorphTarget> morphTargets;
  std::vector<uint8_t> bodyRegions;

  bool hasSkinning() const { return !bones.empty(); }

  int findBone(const std::string &name) const {
    for (size_t i = 0; i < bones.size(); ++i)
      if (bones[i].name == name) return int(i);
    return -1;
  }
  int findClip(const std::string &name) const {
    for (size_t i = 0; i < clips.size(); ++i)
      if (clips[i].name == name) return int(i);
    return -1;
  }
  std::vector<BonePose> bindPose() const {
    std::vector<BonePose> poses;
    poses.reserve(bones.size());
    for (const auto &b : bones) poses.push_back({b.bindPos, b.bindRot, b.bindScale});
    return poses;
  }

  // Evaluate hierarchical part-to-asset transforms (parts are stored in
  // topological parent-before-child order by cook_glb.py).
  std::vector<Matrix> evaluateParts(const std::vector<Matrix> *localOverrides = nullptr) const {
    std::vector<Matrix> out(parts.size(), identityMatrix());
    for (size_t i = 0; i < parts.size(); ++i) {
      const Matrix local = (localOverrides && i < localOverrides->size())
                               ? (*localOverrides)[i]
                               : identityMatrix();
      int32_t p = parts[i].parentIndex;
      if (p >= 0 && size_t(p) < i) {
        V3 delta = parts[i].pivot - parts[size_t(p)].pivot;
        out[i] = out[size_t(p)] * translationMatrix(delta) * local;
      } else {
        out[i] = translationMatrix(parts[i].pivot) * local;
      }
    }
    return out;
  }

  int findPart(const std::string &substr) const {
    for (size_t i = 0; i < parts.size(); ++i)
      if (parts[i].name.find(substr) != std::string::npos)
        return int(i);
    return -1;
  }

  static Package load(const std::filesystem::path &path, bool loadTextures = true) {
    if (!std::filesystem::exists(path))
      throw std::runtime_error("Missing CWEPBR1 package: " + path.string());
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in)
      throw std::runtime_error("Cannot open CWEPBR1 package: " + path.string());
    auto sz = in.tellg();
    if (sz < 84)
      throw std::runtime_error("Truncated CWEPBR1 package: " + path.string());
    in.seekg(0);
    std::vector<uint8_t> data(static_cast<size_t>(sz));
    in.read(reinterpret_cast<char *>(data.data()), sz);
    if (!in)
      throw std::runtime_error("Failed reading CWEPBR1 package: " + path.string());

    size_t pos = 0;
    auto readRaw = [&](void *dst, size_t n) {
      if (pos + n > data.size())
        throw std::runtime_error("Unexpected EOF in CWEPBR1 package: " + path.string());
      std::memcpy(dst, data.data() + pos, n);
      pos += n;
    };
    auto readU32 = [&]() {
      uint32_t v = 0;
      readRaw(&v, sizeof(v));
      return v;
    };
    auto readI32 = [&]() {
      int32_t v = 0;
      readRaw(&v, sizeof(v));
      return v;
    };
    auto readF32 = [&]() {
      float v = 0.f;
      readRaw(&v, sizeof(v));
      return v;
    };
    auto readV3 = [&]() {
      V3 v;
      v.x = readF32();
      v.y = readF32();
      v.z = readF32();
      return v;
    };
    auto readStr = [&](uint32_t len) {
      if (len > 4096)
        throw std::runtime_error("Invalid string length in CWEPBR1: " + path.string());
      std::string s(len, '\0');
      if (len > 0)
        readRaw(s.data(), len);
      return s;
    };

    char magic[8]{};
    readRaw(magic, 8);
    if (std::memcmp(magic, kMagic, 8) != 0)
      throw std::runtime_error("Bad CWEPBR1 magic: " + path.string());
    uint32_t version = readU32();
    if (version != kVersion && version != kVersionSkinned)
      throw std::runtime_error("Unsupported CWEPBR1 version " + std::to_string(version));
    uint32_t flags = readU32();

    uint32_t lodCount = readU32();
    uint32_t partCount = readU32();
    uint32_t materialCount = readU32();
    uint32_t textureCount = readU32();
    uint32_t submeshCount = readU32();
    uint32_t vertexCount = readU32();
    uint32_t indexCount = readU32();

    Package pkg;
    pkg.flags = flags;
    pkg.boundsLow = readV3();
    pkg.boundsHigh = readV3();
    pkg.center = readV3();
    pkg.radius = readF32();

    pkg.lods.resize(lodCount);
    for (uint32_t i = 0; i < lodCount; ++i) {
      pkg.lods[i].firstSubmesh = readU32();
      pkg.lods[i].submeshCount = readU32();
    }

    pkg.parts.resize(partCount);
    for (uint32_t i = 0; i < partCount; ++i) {
      auto &p = pkg.parts[i];
      p.parentIndex = readI32();
      p.pivot = readV3();
      p.boundsLow = readV3();
      p.boundsHigh = readV3();
      uint32_t nameLen = readU32();
      p.name = readStr(nameLen);
    }

    pkg.materials.resize(materialCount);
    for (uint32_t i = 0; i < materialCount; ++i) {
      auto &m = pkg.materials[i];
      for (int k = 0; k < 4; ++k)
        m.baseColor[k] = readF32();
      m.metallic = readF32();
      m.roughness = readF32();
      for (int k = 0; k < 3; ++k)
        m.emissive[k] = readF32();
      m.normalScale = readF32();
      m.occlusionStrength = readF32();
      m.alphaCutoff = readF32();
      m.alphaMode = static_cast<AlphaMode>(readU32());
      m.doubleSided = readU32() != 0;
      m.albedoTex = readI32();
      m.normalTex = readI32();
      m.ormTex = readI32();
      m.emissiveTex = readI32();
      uint32_t nameLen = readU32();
      m.name = readStr(nameLen);
    }

    pkg.textures.resize(textureCount);
    for (uint32_t i = 0; i < textureCount; ++i) {
      auto &t = pkg.textures[i];
      t.width = readU32();
      t.height = readU32();
      t.channels = readU32();
      t.isSrgb = readU32() != 0;
      uint32_t byteLen = readU32();
      if (byteLen > 0) {
        if (loadTextures) {
          t.pngBytes.resize(byteLen);
          readRaw(t.pngBytes.data(), byteLen);
        } else {
          if (pos + byteLen > data.size())
            throw std::runtime_error("Unexpected EOF in CWEPBR1 package: " + path.string());
          pos += byteLen;
        }
      }
    }

    pkg.submeshes.resize(submeshCount);
    for (uint32_t i = 0; i < submeshCount; ++i) {
      auto &s = pkg.submeshes[i];
      s.lod = readU32();
      s.partIndex = readU32();
      s.materialIndex = readU32();
      s.firstIndex = readU32();
      s.indexCount = readU32();
    }

    pkg.vertices.resize(vertexCount);
    if (vertexCount > 0)
      readRaw(pkg.vertices.data(), size_t(vertexCount) * sizeof(PbrVertex));

    pkg.indices.resize(indexCount);
    if (indexCount > 0)
      readRaw(pkg.indices.data(), size_t(indexCount) * sizeof(uint32_t));

    // v2 appends its skin stream, bones, then frame-major interleaved TRS samples.
    if (version == kVersionSkinned && (flags & kFlagSkinned)) {
      auto invalid = [&]() { throw std::runtime_error("Invalid CWEPBR1 skin data: " + path.string()); };
      uint32_t boneCount = readU32(), clipCount = readU32();
      if (!boneCount || boneCount > kMaxSkinBones ||
          vertexCount > (data.size() - pos) / sizeof(SkinVertex)) invalid();
      pkg.skinVertices.resize(vertexCount);
      if (vertexCount) readRaw(pkg.skinVertices.data(), size_t(vertexCount) * sizeof(SkinVertex));
      for (const auto &v : pkg.skinVertices) {
        float total = 0;
        for (int j = 0; j < 4; ++j) {
          if (v.joints[j] >= boneCount || !(v.weights[j] >= 0.f)) invalid();
          total += v.weights[j];
        }
        if (std::abs(total - 1.f) > 0.001f) invalid();
      }
      for (uint32_t i = 0; i < boneCount; ++i) {
        auto &b = pkg.bones.emplace_back();
        b.name = readStr(readU32());
        b.parentIndex = readI32();
        if (b.parentIndex < -1 || b.parentIndex >= int32_t(i)) invalid();
        b.flags = readU32();
        readRaw(b.inverseBindMatrix.e.data(), 16 * sizeof(float));
        b.bindPos = readV3();
        readRaw(b.bindRot.data(), 4 * sizeof(float));
        b.bindScale = readV3();
      }
      for (uint32_t i = 0; i < clipCount; ++i) {
        auto &c = pkg.clips.emplace_back();
        c.name = readStr(readU32());
        c.duration = readF32();
        c.sampleRate = readF32();
        c.frameCount = readU32();
        c.boneCount = boneCount;
        const size_t count = size_t(c.frameCount) * boneCount;
        if (!c.frameCount || !(c.duration >= 0.f) || !(c.sampleRate > 0.f) ||
            !std::isfinite(c.duration * c.sampleRate) ||
            count > (data.size() - pos) / (10 * sizeof(float))) invalid();
        c.posSamples.resize(count);
        c.rotSamples.resize(count);
        c.scaleSamples.resize(count);
        for (size_t j = 0; j < count; ++j) {
          c.posSamples[j] = readV3();
          readRaw(c.rotSamples[j].data(), 4 * sizeof(float));
          c.scaleSamples[j] = readV3();
        }
      }
    }
    // Optional v2 extensions follow the entire legacy payload, in flag order.
    auto invalidExtension = [&]() {
      throw std::runtime_error("Invalid CWEPBR1 character extension: " + path.string());
    };
    auto readByte = [&]() { uint8_t value; readRaw(&value, 1); return value; };
    auto finite = [](V3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); };
    if (version == kVersionSkinned && (flags & kFlagMorphTargets)) {
      uint32_t count = readU32();
      if (count > (data.size() - pos) / 8) invalidExtension();
      for (uint32_t i = 0; i < count; ++i) {
        auto &target = pkg.morphTargets.emplace_back();
        target.name = readStr(readU32());
        uint32_t n = readU32();
        if (n > vertexCount || n > (data.size() - pos) / sizeof(MorphDelta)) invalidExtension();
        target.deltas.resize(n);
        if (n) readRaw(target.deltas.data(), n * sizeof(MorphDelta));
        for (uint32_t j = 0; j < n; ++j) {
          const auto &d = target.deltas[j];
          if (d.vertexIndex >= vertexCount || (j && d.vertexIndex <= target.deltas[j-1].vertexIndex) ||
              !finite(d.deltaPos) || !finite(d.deltaNormal)) invalidExtension();
        }
      }
    }
    if (version == kVersionSkinned && (flags & kFlagBodyRegionMask)) {
      if (vertexCount > data.size() - pos) invalidExtension();
      pkg.bodyRegions.resize(vertexCount);
      if (vertexCount) readRaw(pkg.bodyRegions.data(), vertexCount);
      for (auto region : pkg.bodyRegions) if (region > 15) invalidExtension();
    }
    if (version == kVersionSkinned && (flags & kFlagMaterialProfiles)) {
      for (auto &m : pkg.materials) {
        uint8_t model = readByte(), colors = readByte();
        if (model > 3 || colors > 3) invalidExtension();
        m.shadingModel = static_cast<ShadingModel>(model);
        if (colors & 1) m.subsurfaceColor = readV3();
        if (colors & 2) m.specularTint = readV3();
        if (!finite(m.subsurfaceColor) || !finite(m.specularTint)) invalidExtension();
      }
    }
    // Basic integrity validation.
    for (const auto &l : pkg.lods) {
      if (l.firstSubmesh + l.submeshCount > pkg.submeshes.size())
        throw std::runtime_error("LOD submesh range out of bounds in " + path.string());
    }
    for (const auto &s : pkg.submeshes) {
      if (s.partIndex >= pkg.parts.size() || s.materialIndex >= pkg.materials.size() ||
          s.firstIndex + s.indexCount > pkg.indices.size())
        throw std::runtime_error("Submesh reference out of bounds in " + path.string());
    }
    return pkg;
  }
};

inline Quaternion slerp(Quaternion a, Quaternion b, float t) {
  float d = a[0]*b[0] + a[1]*b[1] + a[2]*b[2] + a[3]*b[3];
  if (d < 0.f) {
    for (auto &v : b) v = -v;
    d = -d;
  }
  float wa = 1.f - t, wb = t;
  if (d < 0.9995f) {
    float angle = std::acos(d);
    wa = std::sin(wa * angle) / std::sin(angle);
    wb = std::sin(wb * angle) / std::sin(angle);
  }
  float norm = 0.f;
  for (size_t k = 0; k < 4; ++k) {
    a[k] = wa * a[k] + wb * b[k];
    norm += a[k] * a[k];
  }
  float invNorm = 1.f / std::sqrt(std::max(norm, 1e-12f));
  for (float &v : a) v *= invNorm;
  return a;
}

inline BonePose interpolate(const BonePose &a, const BonePose &b, float t) {
  return {a.pos + (b.pos - a.pos) * t, slerp(a.rot, b.rot, t),
          a.scale + (b.scale - a.scale) * t};
}

inline void sampleClip(const Package &pkg, int clipIndex, float timeSeconds, bool loop,
                       std::vector<BonePose> &out) {
  if (clipIndex < 0 || size_t(clipIndex) >= pkg.clips.size()) {
    out = pkg.bindPose();
    return;
  }
  const auto &c = pkg.clips[size_t(clipIndex)];
  float t = std::isfinite(timeSeconds) ? timeSeconds : 0.f;
  if (loop && c.duration > 0) {
    t = std::fmod(t, c.duration);
    if (t < 0.f) t += c.duration;
  } else t = std::clamp(t, 0.f, c.duration);
  // The last sample may end on a fractional 30 Hz interval.
  uint32_t last = c.frameCount - 1;
  uint32_t f = t >= c.duration ? last : uint32_t(std::min(double(last), double(t) * c.sampleRate));
  uint32_t next = std::min(f + 1, last);
  float start = float(f) / c.sampleRate;
  float end = next == last ? c.duration : float(next) / c.sampleRate;
  float alpha = end > start ? std::clamp((t - start) / (end - start), 0.f, 1.f) : 0.f;
  out.resize(c.boneCount);
  auto pose = [&](size_t j) -> BonePose { return {c.posSamples[j], c.rotSamples[j], c.scaleSamples[j]}; };
  for (size_t i = 0; i < out.size(); ++i)
    out[i] = interpolate(pose(size_t(f)*c.boneCount+i), pose(size_t(next)*c.boneCount+i), alpha);
}

// A mask has one weight per bone, e.g. zero below the spine and one on the arms.
inline void blendPoses(const std::vector<BonePose> &a, const std::vector<BonePose> &b,
                       float alpha, std::vector<BonePose> &out,
                       const std::vector<float> &mask = {}) {
  if (a.size() != b.size() || (!mask.empty() && mask.size() != a.size()))
    throw std::invalid_argument("Pose blend size mismatch");
  out.resize(a.size());
  for (size_t i = 0; i < a.size(); ++i)
    out[i] = interpolate(a[i], b[i], std::clamp(alpha * (mask.empty() ? 1.f : mask[i]), 0.f, 1.f));
}

inline Quaternion multiplyRotations(Quaternion a, Quaternion b) {
  const auto [x,y,z,w] = a;
  const auto [i,j,k,r] = b;
  return {w*i + x*r + y*k - z*j, w*j - x*k + y*r + z*i,
          w*k + x*j - y*i + z*r, w*r - x*i - y*j - z*k};
}

// Apply a local-space motion relative to its reference pose, e.g. an aim or
// breathing layer. A zero mask weight preserves that bone's locomotion pose.
inline void blendAdditiveMasked(const std::vector<BonePose> &base,
                                const std::vector<BonePose> &reference,
                                const std::vector<BonePose> &layer, const std::vector<float> &mask,
                                float alpha, std::vector<BonePose> &out) {
  if (base.size() != reference.size() || base.size() != layer.size() || base.size() != mask.size())
    throw std::invalid_argument("Additive pose size mismatch");
  out.resize(base.size());
  for (size_t i = 0; i < base.size(); ++i) {
    const auto &r = reference[i], &l = layer[i], &b = base[i];
    float t = std::clamp(alpha * mask[i], 0.f, 1.f);
    Quaternion inverse{-r.rot[0], -r.rot[1], -r.rot[2], r.rot[3]};
    Quaternion delta = slerp({0,0,0,1}, multiplyRotations(inverse, l.rot), t);
    auto applyScale = [t](float baseScale, float ref, float sample) {
      return std::abs(ref) > 1e-6f ? baseScale * (1.f + t*(sample/ref - 1.f))
                                   : baseScale + t*(sample-ref);
    };
    out[i] = {b.pos + (l.pos-r.pos)*t, multiplyRotations(b.rot, delta),
              {applyScale(b.scale.x, r.scale.x, l.scale.x), applyScale(b.scale.y, r.scale.y, l.scale.y),
               applyScale(b.scale.z, r.scale.z, l.scale.z)}};
  }
}

inline Matrix poseMatrix(const BonePose &p) {
  const auto [x,y,z,w] = p.rot;
  const V3 s = p.scale;
  return {{{s.x*(1-2*(y*y+z*z)), s.x*2*(x*y+z*w), s.x*2*(x*z-y*w), 0,
            s.y*2*(x*y-z*w), s.y*(1-2*(x*x+z*z)), s.y*2*(y*z+x*w), 0,
            s.z*2*(x*z+y*w), s.z*2*(y*z-x*w), s.z*(1-2*(x*x+y*y)), 0,
            p.pos.x, p.pos.y, p.pos.z, 1}}};
}

// Override receives the complete model-space pose after FK and before palette construction.
// An IK solver can update an entire chain, including any dependent children, in one call.
inline void evaluateSkinMatrices(const Package &pkg, const std::vector<BonePose> &local,
                                 std::vector<Matrix> &skin, std::vector<Matrix> &model,
                                 const std::function<void(std::vector<Matrix>&)> &overrideModel = {}) {
  if (local.size() != pkg.bones.size()) throw std::invalid_argument("Skin pose size mismatch");
  model.resize(local.size());
  for (size_t i = 0; i < local.size(); ++i) {
    int parent = pkg.bones[i].parentIndex;
    Matrix m = poseMatrix(local[i]);
    model[i] = parent >= 0 ? model[size_t(parent)] * m : m;
  }
  if (overrideModel) overrideModel(model);
  skin.resize(local.size());
  for (size_t i = 0; i < local.size(); ++i) skin[i] = model[i] * pkg.bones[i].inverseBindMatrix;
}

#ifdef __glew_h__

// Decode one streaming package off the render thread. Its GL upload stays on
// the context owner. Conventional callers can still load directly from a path.
struct DecodedTexture {
  uint32_t width = 0, height = 0;
  std::vector<uint8_t> rgba;
};
struct PreparedUpload {
  Package package;
  std::vector<DecodedTexture> textures;
  static PreparedUpload read(const std::filesystem::path &path) {
    PreparedUpload upload{Package::load(path), {}};
    for (auto &blob : upload.package.textures) {
      auto &t = upload.textures.emplace_back();
      t.rgba = decodePngRgba(blob.pngBytes, t.width, t.height);
      std::vector<uint8_t>().swap(blob.pngBytes);
    }
    return upload;
  }
};

class GpuAsset {
  GLuint vao = 0, vbo = 0, ebo = 0, skinVbo = 0, regionVbo = 0;
  std::vector<float> appliedWeights;
  struct MorphVertex { V3 pos, normal; };
  GLuint morphVbo = 0;
  std::vector<MorphVertex> morphed, morphBase;
  size_t cachedTarget = SIZE_MAX;
  // Consecutive dirty pages share one upload. A blink need only touch the eyelids.
  static constexpr size_t pageSize = 128;
  std::vector<uint8_t> dirtyPages;
  std::vector<std::vector<size_t>> targetPages;
  std::vector<GLuint> glTextures;

  static GLuint uploadTextureRgba(const uint8_t *rgba, uint32_t w, uint32_t h, bool srgb) {
    GLuint id = 0;
    glGenTextures(1, &id);
    glBindTexture(GL_TEXTURE_2D, id);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, srgb ? GL_SRGB8_ALPHA8 : GL_RGBA8,
                 GLsizei(w), GLsizei(h), 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    finishTexture();
    return id;
  }
  // Mip chain and sampling of the bound texture, once its top level is in.
  static void finishTexture() {
    glGenerateMipmap(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    if (GLEW_EXT_texture_filter_anisotropic) {
      float maxAniso = 1.f;
      glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT, &maxAniso);
      glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY_EXT,
                      std::min(8.f, maxAniso));
    }
  }
  // Decoded textures a staged asset has still to upload, and how far it got.
  std::vector<DecodedTexture> stagedTextures;
  bool staged = false;
  size_t stagedDone = 0;
  uint32_t stagedRow = 0;

public:
  Package pkg;

private:
  GpuAsset() = default;
public:
  explicit GpuAsset(const std::filesystem::path &path)
      : GpuAsset(PreparedUpload{Package::load(path), {}}) {}
  explicit GpuAsset(PreparedUpload upload) : GpuAsset() {
    pkg = std::move(upload.package);
    uploadGeometry();

    glTextures.reserve(pkg.textures.size());
    for (size_t i = 0; i < pkg.textures.size(); ++i) {
      const auto &blob = pkg.textures[i];
      DecodedTexture t;
      if (upload.textures.empty())
        t.rgba = decodePngRgba(blob.pngBytes, t.width, t.height);
      else
        t = std::move(upload.textures.at(i));
      glTextures.push_back(uploadTextureRgba(t.rgba.data(), t.width, t.height, blob.isSrgb));
    }
  }

  // A staged asset holds its decoded package and uploads nothing until
  // uploadStep is called, so a package that streams in while the camera moves
  // can reach the GPU a slice a frame. It must not be drawn before ready().
  struct Staged {};
  GpuAsset(PreparedUpload upload, Staged) : GpuAsset() {
    pkg = std::move(upload.package);
    stagedTextures = std::move(upload.textures);
    if (stagedTextures.empty())
      for (const auto &blob : pkg.textures) {
        auto &t = stagedTextures.emplace_back();
        t.rgba = decodePngRgba(blob.pngBytes, t.width, t.height);
      }
    staged = true;
  }
  bool ready() const { return !staged; }
  // Uploads until about `budgetMs` has passed and returns ready(). Every call
  // makes progress, and the finished asset matches one built in a single go.
  bool uploadStep(double budgetMs = std::numeric_limits<double>::infinity()) {
    if (!staged)
      return true;
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    auto spent = [&] {
      return std::chrono::duration<double, std::milli>(Clock::now() - start).count() >=
             budgetMs;
    };
    bool moved = false;
    if (!vao) {
      uploadGeometry();
      glTextures.reserve(pkg.textures.size());
      moved = true;
    }
    // A band is one megabyte of a 2048-wide texture.
    constexpr uint32_t bandRows = 128;
    while (stagedDone < pkg.textures.size()) {
      auto &t = stagedTextures.at(stagedDone);
      if (glTextures.size() == stagedDone) {
        if (moved && spent())
          return false;
        GLuint id = 0;
        glGenTextures(1, &id);
        glBindTexture(GL_TEXTURE_2D, id);
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexImage2D(GL_TEXTURE_2D, 0,
                     pkg.textures[stagedDone].isSrgb ? GL_SRGB8_ALPHA8 : GL_RGBA8,
                     GLsizei(t.width), GLsizei(t.height), 0, GL_RGBA, GL_UNSIGNED_BYTE,
                     nullptr);
        glTextures.push_back(id);
        stagedRow = 0;
        moved = true;
      } else {
        glBindTexture(GL_TEXTURE_2D, glTextures.back());
        glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
      }
      while (stagedRow < t.height) {
        if (moved && spent())
          return false;
        uint32_t rows = std::min(bandRows, t.height - stagedRow);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, GLint(stagedRow), GLsizei(t.width),
                        GLsizei(rows), GL_RGBA, GL_UNSIGNED_BYTE,
                        t.rgba.data() + size_t(stagedRow) * t.width * 4);
        stagedRow += rows;
        moved = true;
      }
      // The mip chain cannot be split and costs several times a band, so a
      // sliced upload gives it a step of its own.
      const bool sliced = budgetMs < std::numeric_limits<double>::infinity();
      if (sliced && moved)
        return false;
      finishTexture();
      std::vector<uint8_t>().swap(t.rgba);
      ++stagedDone;
      moved = true;
      if (sliced && stagedDone < pkg.textures.size())
        return false;
    }
    stagedTextures.clear();
    staged = false;
    return true;
  }

private:
  // Everything but the textures.
  void uploadGeometry() {
    if (!pkg.morphTargets.empty()) {
      morphed.reserve(pkg.vertices.size());
      for (const auto &v : pkg.vertices) morphed.push_back({v.pos, v.normal});
      morphBase = morphed;
      appliedWeights.resize(pkg.morphTargets.size());
      dirtyPages.resize((morphed.size() + pageSize - 1) / pageSize);
      for (const auto &target : pkg.morphTargets) {
        auto &pages = targetPages.emplace_back();
        for (const auto &d : target.deltas) {
          size_t page = d.vertexIndex / pageSize;
          if (pages.empty() || pages.back() != page) pages.push_back(page);
        }
      }
    }
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(pkg.vertices.size() * sizeof(PbrVertex)),
                 pkg.vertices.data(), GL_STATIC_DRAW);
    glGenBuffers(1, &ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, GLsizeiptr(pkg.indices.size() * sizeof(uint32_t)),
                 pkg.indices.data(), GL_STATIC_DRAW);

    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(PbrVertex),
                          reinterpret_cast<void *>(offsetof(PbrVertex, pos)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(PbrVertex),
                          reinterpret_cast<void *>(offsetof(PbrVertex, normal)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 4, GL_FLOAT, GL_FALSE, sizeof(PbrVertex),
                          reinterpret_cast<void *>(offsetof(PbrVertex, tx)));
    glEnableVertexAttribArray(3);
    glVertexAttribPointer(3, 2, GL_FLOAT, GL_FALSE, sizeof(PbrVertex),
                          reinterpret_cast<void *>(offsetof(PbrVertex, u)));
    if (!morphed.empty()) {
      glGenBuffers(1, &morphVbo);
      glBindBuffer(GL_ARRAY_BUFFER, morphVbo);
      glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(morphed.size() * sizeof(MorphVertex)),
                   morphed.data(), GL_DYNAMIC_DRAW);
      glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(MorphVertex), nullptr);
      glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(MorphVertex),
                            reinterpret_cast<void *>(offsetof(MorphVertex, normal)));
    }
    if (pkg.hasSkinning()) {
      glGenBuffers(1, &skinVbo);
      glBindBuffer(GL_ARRAY_BUFFER, skinVbo);
      glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(pkg.skinVertices.size() * sizeof(SkinVertex)),
                   pkg.skinVertices.data(), GL_STATIC_DRAW);
      glEnableVertexAttribArray(4);
      glVertexAttribIPointer(4, 4, GL_UNSIGNED_SHORT, sizeof(SkinVertex), nullptr);
      glEnableVertexAttribArray(5);
      glVertexAttribPointer(5, 4, GL_FLOAT, GL_FALSE, sizeof(SkinVertex),
                            reinterpret_cast<void *>(offsetof(SkinVertex, weights)));
    } else {
      glVertexAttribI4ui(4, 0, 0, 0, 0);
      glVertexAttrib4f(5, 1.f, 0.f, 0.f, 0.f);
    }
    if (!pkg.bodyRegions.empty()) {
      glGenBuffers(1, &regionVbo);
      glBindBuffer(GL_ARRAY_BUFFER, regionVbo);
      glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(pkg.bodyRegions.size()), pkg.bodyRegions.data(), GL_STATIC_DRAW);
      glEnableVertexAttribArray(6);
      glVertexAttribIPointer(6, 1, GL_UNSIGNED_BYTE, 1, nullptr);
    } else {
      glVertexAttribI4ui(6, 0, 0, 0, 0);
    }
    glBindVertexArray(0);
  }

public:
  GpuAsset(const GpuAsset &) = delete;
  GpuAsset &operator=(const GpuAsset &) = delete;
  ~GpuAsset() {
    if (!glTextures.empty())
      glDeleteTextures(GLsizei(glTextures.size()), glTextures.data());
    if (morphVbo) glDeleteBuffers(1, &morphVbo);
    if (regionVbo) glDeleteBuffers(1, &regionVbo);
    if (skinVbo) glDeleteBuffers(1, &skinVbo);
    if (ebo) glDeleteBuffers(1, &ebo);
    if (vbo) glDeleteBuffers(1, &vbo);
    if (vao) glDeleteVertexArrays(1, &vao);
  }

  void applyMorphWeights(const std::vector<float> &weights) {
    if (weights.size() != appliedWeights.size())
      throw std::invalid_argument("Wrong number of morph weights");
    if (weights == appliedWeights) return;
    for (float w : weights)
      if (!std::isfinite(w)) throw std::invalid_argument("Nonfinite morph weight");
    size_t changingTarget = SIZE_MAX, changes = 0;
    for (size_t t = 0; t < weights.size(); ++t) {
      if (weights[t] == appliedWeights[t]) continue;
      changingTarget = t;
      ++changes;
      for (size_t page : targetPages[t]) dirtyPages[page] = 1;
    }
    // Bake the other shapes once when a slider starts moving. Subsequent
    // frames scatter just that target against an immutable base (no drift).
    if (changes != 1 || changingTarget != cachedTarget) {
      for (size_t i = 0; i < morphBase.size(); ++i)
        morphBase[i] = {pkg.vertices[i].pos, pkg.vertices[i].normal};
      for (size_t t = 0; t < weights.size(); ++t) {
        if (t == changingTarget || weights[t] == 0.f) continue;
        for (const auto &d : pkg.morphTargets[t].deltas) {
          auto &v = morphBase[d.vertexIndex];
          v.pos = v.pos + d.deltaPos * weights[t];
          v.normal = v.normal + d.deltaNormal * weights[t];
        }
      }
      morphed = morphBase;
      cachedTarget = changingTarget;
    }
    float w = weights[changingTarget];
    for (const auto &d : pkg.morphTargets[changingTarget].deltas) {
      const auto &base = morphBase[d.vertexIndex];
      morphed[d.vertexIndex] = {base.pos + d.deltaPos*w, base.normal + d.deltaNormal*w};
    }
    appliedWeights = weights;
    for (size_t page = 0; page < dirtyPages.size();) {
      if (!dirtyPages[page]) { ++page; continue; }
      size_t start = page * pageSize;
      do { dirtyPages[page++] = 0; } while (page < dirtyPages.size() && dirtyPages[page]);
      size_t end = std::min(page * pageSize, morphed.size());
      glNamedBufferSubData(morphVbo, GLintptr(start * sizeof(MorphVertex)),
                           GLsizeiptr((end - start) * sizeof(MorphVertex)), morphed.data() + start);
    }
  }

  GLuint verticesId() const { return vbo; }
  GLuint elementsId() const { return ebo; }
  GLuint vaoId() const { return vao; }
  GLuint textureId(int32_t index, GLuint fallback) const {
    if (index < 0 || size_t(index) >= glTextures.size())
      return fallback;
    return glTextures[size_t(index)];
  }
  uint32_t chooseLod(float distanceMetres, float scale) const {
    if (pkg.lods.size() <= 1)
      return 0;
    float r = std::max(0.25f, pkg.radius * scale);
    float d = distanceMetres / r;
    if (d < 22.f)
      return 0;
    if (d < 85.f || pkg.lods.size() == 2)
      return 1;
    return uint32_t(pkg.lods.size() - 1);
  }
};

#endif // __glew_h__

} // namespace pbr_asset
