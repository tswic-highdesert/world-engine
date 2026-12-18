#include "pbr_asset.hpp"
#include "test_temp.hpp"
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>

namespace {

int failures = 0;

void check(bool cond, const char *msg) {
  if (!cond) {
    std::cerr << "FAIL: " << msg << "\n";
    ++failures;
  }
}

std::vector<uint8_t> makeTestPng2x2() {
  // Encode a 2x2 RGBA PNG into memory via libpng.
  png_image img{};
  img.version = PNG_IMAGE_VERSION;
  img.width = 2;
  img.height = 2;
  img.format = PNG_FORMAT_RGBA;
  std::array<uint8_t, 16> px{
      255, 0,   0,   255, 0,   255, 0,   255,
      0,   0,   255, 255, 255, 255, 255, 255,
  };
  png_alloc_size_t bytes = 0;
  check(png_image_write_to_memory(&img, nullptr, &bytes, 0, px.data(), 0, nullptr) != 0,
        "libpng size query");
  std::vector<uint8_t> out(bytes);
  check(png_image_write_to_memory(&img, out.data(), &bytes, 0, px.data(), 0, nullptr) != 0,
        "libpng encode 2x2");
  out.resize(bytes);
  return out;
}

V3 transformPoint(const Matrix &m, V3 p) {
  return {
      m.e[0] * p.x + m.e[4] * p.y + m.e[8] * p.z + m.e[12],
      m.e[1] * p.x + m.e[5] * p.y + m.e[9] * p.z + m.e[13],
      m.e[2] * p.x + m.e[6] * p.y + m.e[10] * p.z + m.e[14],
  };
}

void testSyntheticRoundTrip() {
  using namespace pbr_asset;
  auto png = makeTestPng2x2();

  test_temp::ScopedDir scratch("cwe-pbr-asset-test");
  auto tmp = scratch / "fixture.pbrbin";
  std::vector<uint8_t> buf;
  auto pushRaw = [&](const void *p, size_t n) {
    auto *b = static_cast<const uint8_t *>(p);
    buf.insert(buf.end(), b, b + n);
  };
  auto pushU32 = [&](uint32_t v) { pushRaw(&v, 4); };
  auto pushI32 = [&](int32_t v) { pushRaw(&v, 4); };
  auto pushF32 = [&](float v) { pushRaw(&v, 4); };
  auto pushV3 = [&](V3 v) { pushF32(v.x); pushF32(v.y); pushF32(v.z); };

  // Header
  pushRaw(kMagic, 8);
  pushU32(kVersion);
  pushU32(kFlagOrganicDetail | kFlagWindSway); // flags
  pushU32(1); // lodCount
  pushU32(2); // partCount
  pushU32(1); // materialCount
  pushU32(1); // textureCount
  pushU32(1); // submeshCount
  pushU32(3); // vertexCount
  pushU32(3); // indexCount
  pushV3({-1, 0, -1}); // boundsLow
  pushV3({1, 2, 1});   // boundsHigh
  pushV3({0, 1, 0});   // center
  pushF32(1.5f);       // radius

  // LOD 0
  pushU32(0);
  pushU32(1);

  // Part 0: chassis (pivot at (0, 1, 0))
  pushI32(-1);
  pushV3({0, 1, 0});
  pushV3({-1, -1, -1});
  pushV3({1, 1, 1});
  std::string p0 = "Chassis";
  pushU32(uint32_t(p0.size()));
  pushRaw(p0.data(), p0.size());

  // Part 1: wheel child of Chassis (pivot at (1, 0.5, 0))
  pushI32(0);
  pushV3({1, 0.5f, 0});
  pushV3({-0.5f, -0.5f, -0.2f});
  pushV3({0.5f, 0.5f, 0.2f});
  std::string p1 = "FrontWheel";
  pushU32(uint32_t(p1.size()));
  pushRaw(p1.data(), p1.size());

  // Material 0
  pushF32(1); pushF32(1); pushF32(1); pushF32(1);
  pushF32(0.8f); // metallic
  pushF32(0.3f); // roughness
  pushF32(0); pushF32(0); pushF32(0);
  pushF32(1.f); // normalScale
  pushF32(1.f); // occlusionStrength
  pushF32(0.5f); // alphaCutoff
  pushU32(0); // opaque
  pushU32(0); // single-sided
  pushI32(0); // albedoTex = 0
  pushI32(-1); pushI32(-1); pushI32(-1);
  std::string m0 = "PaintedMetal";
  pushU32(uint32_t(m0.size()));
  pushRaw(m0.data(), m0.size());

  // Texture 0
  pushU32(2); pushU32(2); pushU32(4); pushU32(1);
  pushU32(uint32_t(png.size()));
  pushRaw(png.data(), png.size());

  // Submesh 0
  pushU32(0); pushU32(1); pushU32(0); pushU32(0); pushU32(3);

  // 3 vertices
  PbrVertex verts[3] = {
      {{0, 0, 0}, {0, 1, 0}, 1, 0, 0, 1, 0, 0},
      {{1, 0, 0}, {0, 1, 0}, 1, 0, 0, 1, 1, 0},
      {{0, 0, 1}, {0, 1, 0}, 1, 0, 0, 1, 0, 1},
  };
  pushRaw(verts, sizeof(verts));
  uint32_t inds[3] = {0, 1, 2};
  pushRaw(inds, sizeof(inds));

  {
    std::ofstream out(tmp, std::ios::binary);
    out.write(reinterpret_cast<const char *>(buf.data()), std::streamsize(buf.size()));
  }

  Package pkg = Package::load(tmp);
  check(pkg.flags == (kFlagOrganicDetail | kFlagWindSway), "package flags round-trip");
  check(pkg.parts.size() == 2, "2 parts loaded");
  check(pkg.materials.size() == 1, "1 material loaded");
  check(pkg.textures.size() == 1, "1 texture loaded");
  check(pkg.findPart("Wheel") == 1, "findPart locates FrontWheel");

  uint32_t w = 0, h = 0;
  auto rgba = decodePngRgba(pkg.textures[0].pngBytes, w, h);
  check(w == 2 && h == 2 && rgba.size() == 16, "PNG decoded 2x2 RGBA");
  check(rgba[0] == 255 && rgba[1] == 0 && rgba[2] == 0 && rgba[3] == 255, "pixel (0,0) red");
  check(rgba[4] == 0 && rgba[5] == 255 && rgba[6] == 0 && rgba[7] == 255, "pixel (1,0) green");

  // Rest pose: child local origin (0,0,0) maps to child pivot (1, 0.5, 0).
  auto rest = pkg.evaluateParts();
  V3 restOrigin = transformPoint(rest[1], {0, 0, 0});
  check(std::abs(restOrigin.x - 1.f) < 1e-4f &&
        std::abs(restOrigin.y - 0.5f) < 1e-4f &&
        std::abs(restOrigin.z) < 1e-4f,
        "rest hierarchy maps child origin to child pivot");

  // Rotate parent (Chassis) by +90 deg around Y (at pivot (0,1,0)):
  // child pivot delta (1, -0.5, 0) rotates to (0, -0.5, -1) -> world (0, 0.5, -1).
  std::vector<Matrix> overrides{
      rotationAxisMatrix({0, 1, 0}, 3.14159265f * 0.5f),
      identityMatrix(),
  };
  auto posed = pkg.evaluateParts(&overrides);
  V3 posedOrigin = transformPoint(posed[1], {0, 0, 0});
  check(std::abs(posedOrigin.x) < 1e-4f &&
        std::abs(posedOrigin.y - 0.5f) < 1e-4f &&
        std::abs(posedOrigin.z + 1.f) < 1e-4f,
        "parent rotation orbits child wheel around parent pivot");

  check(pkg.morphTargets.empty() && pkg.bodyRegions.empty() && pkg.materials[0].shadingModel == ShadingModel::Standard, "v1 extension defaults");
  check(!pkg.hasSkinning() && pkg.bindPose().empty(), "v1 package has no skin stream");
  // Reuse the literal v1 geometry; only the version, flag and appended tail differ.
  buf[8] = kVersionSkinned;
  buf[12] |= kFlagSkinned;
  pushU32(2); pushU32(1);
  SkinVertex skinVerts[3]{};
  skinVerts[2].joints[0] = 1;
  pushRaw(skinVerts, sizeof(skinVerts));
  auto pushName = [&](const std::string &name) {
    pushU32(uint32_t(name.size()));
    pushRaw(name.data(), name.size());
  };
  auto pushPose = [&](V3 pos, Quaternion q) {
    pushV3(pos);
    pushRaw(q.data(), 4*sizeof(float));
    pushV3({1,1,1});
  };
  Quaternion identity{0,0,0,1};
  for (int bone = 0; bone < 2; ++bone) {
    pushName(bone ? "head" : "hips");
    pushI32(bone - 1);
    pushU32(bone ? kBoneFlagHeadMask : 0);
    auto inv = translationMatrix({0,float(-1-bone),0});
    pushRaw(inv.e.data(), 16*sizeof(float));
    pushPose({0,1,0}, identity);
  }
  pushName("turn");
  pushF32(1); pushF32(1); pushU32(2);
  for (int frame = 0; frame < 2; ++frame) {
    pushPose({float(frame),1,0}, frame ? Quaternion{0,0,1,0} : identity);
    pushPose({0,1,0}, frame ? Quaternion{0,0,0,-1} : identity);
  }
  auto writeFixture = [&]() {
    std::ofstream out(tmp, std::ios::binary);
    out.write(reinterpret_cast<const char *>(buf.data()), std::streamsize(buf.size()));
  };
  writeFixture();
  pkg = Package::load(tmp);
  check(pkg.hasSkinning() && pkg.skinVertices[2].joints[0] == 1, "parallel v2 skin stream");
  check(pkg.findBone("head") == 1 && pkg.bones[1].parentIndex == 0 &&
        pkg.bones[1].flags == kBoneFlagHeadMask, "head flag and parent");
  check(pkg.findClip("turn") == 0 && pkg.findClip("missing") == -1, "clip lookup");
  auto bind = pkg.bindPose();
  std::vector<Matrix> skinMats, model;
  evaluateSkinMatrices(pkg, bind, skinMats, model);
  for (const auto &m : skinMats) check(m.e == identityMatrix().e, "inverse bind cancels FK");
  std::vector<BonePose> halfway, end, blend;
  sampleClip(pkg, 0, -.5f, true, halfway);
  sampleClip(pkg, 0, 2.f, false, end);
  check(end[0].pos.x == 1.f && halfway[0].pos.x == .5f, "wrap negative and clamp end time");
  blendPoses(bind, end, .5f, blend);
  evaluateSkinMatrices(pkg, blend, skinMats, model);
  check(std::abs(model[1].e[12] + .5f) < 1e-5f && std::abs(model[1].e[13] - 1.f) < 1e-5f,
        "slerped parent rotates head through 90 degrees");
  check(std::abs(halfway[0].rot[2] - blend[0].rot[2]) < 1e-6f && halfway[1].rot[3] == 1.f,
        "clip interpolation and crossfade use shortest arc");
  blendAdditiveMasked(bind, bind, end, {0,1}, 1.f, blend);
  check(blend[0].pos.x == 0.f && blend[0].rot == identity, "masked lower body stays planted");
  blendAdditiveMasked(bind, bind, end, {1,0}, .5f, blend);
  check(blend[0].pos.x == .5f && std::abs(blend[0].rot[2] - halfway[0].rot[2]) < 1e-6f,
        "additive translation and rotation");
  evaluateSkinMatrices(pkg, bind, skinMats, model, [](auto &m) { m[1].e[12] += .25f; });
  check(skinMats[1].e[12] == .25f, "post-FK override reaches GPU palette");
  check(pkg.morphTargets.empty() && pkg.bodyRegions.empty() &&
        pkg.materials[0].shadingModel == ShadingModel::Standard, "legacy v2 extension defaults");
  auto legacy = buf;
  buf[12] |= kFlagMorphTargets | kFlagBodyRegionMask | kFlagMaterialProfiles;
  pushU32(1);
  pushName("blink");
  size_t countOffset = buf.size();
  pushU32(1);
  size_t vertexOffset = buf.size();
  pushU32(2);
  pushV3({0,-.01f,0}); pushV3({.1f,0,0});
  size_t regionOffset = buf.size();
  buf.insert(buf.end(), {0, 8, 15, 1, 3});
  pushV3({.9f,.4f,.2f}); pushV3({1,.8f,.7f});
  writeFixture();
  pkg = Package::load(tmp);
  check(pkg.morphTargets[0].name == "blink" && pkg.morphTargets[0].deltas[0].deltaPos.y == -.01f &&
        pkg.bodyRegions[1] == 8 && pkg.materials[0].shadingModel == ShadingModel::Skin &&
        pkg.materials[0].specularTint.z == .7f && pkg.materials[0].subsurfaceColor.y == .4f,
        "character extension follows skin and clips");
  auto valid = buf;
  auto rejects = [&]() {
    writeFixture();
    try { (void)Package::load(tmp); return false; } catch (const std::runtime_error &) { return true; }
  };
  for (size_t offset : {countOffset, vertexOffset, regionOffset, regionOffset+3, regionOffset+4}) {
    buf[offset] = 255;
    check(rejects(), "invalid extension count, vertex index, region, model or color bits");
    buf = valid;
  }
  for (size_t n = legacy.size(); n < valid.size(); ++n) {
    buf.resize(n);
    check(rejects(), "truncated character extension");
    buf = valid;
  }
  buf = legacy;
  buf.pop_back();
  writeFixture();
  bool truncated = false;
  try { (void)Package::load(tmp); } catch (const std::runtime_error &) { truncated = true; }
  check(truncated, "truncated animation rejected");
  std::filesystem::remove(tmp);

  // Bad file must throw.
  bool threw = false;
  try {
    (void)Package::load(tmp);
  } catch (const std::exception &) {
    threw = true;
  }
  check(threw, "missing file throws");
}

void testCookedAsset(const std::filesystem::path &path) {
  using namespace pbr_asset;
  Package pkg = Package::load(path);
  check(!pkg.lods.empty(), "cooked asset has LODs");
  check(!pkg.parts.empty(), "cooked asset has parts");
  check(!pkg.materials.empty(), "cooked asset has materials");
  check(!pkg.vertices.empty() && !pkg.indices.empty(), "cooked asset has geometry");
  check(pkg.radius > 0.05f && std::isfinite(pkg.radius), "valid bounding radius");
  check(std::abs(pkg.boundsLow.y) < 0.01f, "ground-aligned minY near 0");

  // Verify LOD triangle counts are non-increasing.
  uint32_t prevTris = UINT32_MAX;
  for (const auto &lr : pkg.lods) {
    uint32_t tris = 0;
    for (uint32_t i = 0; i < lr.submeshCount; ++i) {
      const auto &sm = pkg.submeshes[lr.firstSubmesh + i];
      check(sm.indexCount % 3 == 0, "triangle index count divisible by 3");
      tris += sm.indexCount / 3;
    }
    check(tris > 0 && tris <= prevTris, "LOD triangles positive and non-increasing");
    prevTris = tris;
  }

  for (uint32_t idx : pkg.indices)
    check(idx < pkg.vertices.size(), "index in range");

  for (size_t i = 0; i < pkg.vertices.size(); i += std::max<size_t>(1, pkg.vertices.size() / 200)) {
    const auto &v = pkg.vertices[i];
    float nLen = std::sqrt(dot(v.normal, v.normal));
    check(std::isfinite(nLen) && std::abs(nLen - 1.f) < 0.02f, "unit finite normal");
    check(std::abs(v.tw) > 0.5f, "valid bitangent sign");
  }

  for (const auto &tb : pkg.textures) {
    uint32_t w = 0, h = 0;
    auto rgba = decodePngRgba(tb.pngBytes, w, h);
    check(w == tb.width && h == tb.height && rgba.size() == size_t(w) * h * 4,
          "embedded PNG dimensions match header");
  }
}

void testMannequin(const std::filesystem::path &path) {
  using namespace pbr_asset;
  testCookedAsset(path);
  auto pkg = Package::load(path);
  check(pkg.bones.size() == 22 && pkg.skinVertices.size() == pkg.vertices.size(), "canonical rig");
  check(std::abs(pkg.boundsHigh.y - 1.78f) < .002f, "1.78 m crown");
  auto bind = pkg.bindPose();
  std::vector<Matrix> skin, model;
  evaluateSkinMatrices(pkg, bind, skin, model);
  for (size_t i = 0; i < pkg.bones.size(); ++i) {
    check(pkg.bones[i].parentIndex < int(i), "topological skeleton");
    for (size_t k = 0; k < 16; ++k)
      check(std::abs(skin[i].e[k] - identityMatrix().e[k]) < .0002f, "mannequin bind palette");
    bool masked = pkg.bones[i].name == "head" || pkg.bones[i].name == "neck";
    check(bool(pkg.bones[i].flags & kBoneFlagHeadMask) == masked, "only head and neck masked");
  }
  for (auto name : {"idle","walk","jog","sprint","turn_left","turn_right","jump_air","crouch_idle",
                    "crouch_walk","swim_tread","swim_forward","bike_ride"}) {
    int index = pkg.findClip(name);
    check(index >= 0, "required clip");
    if (index < 0) continue;
    const auto &clip = pkg.clips[size_t(index)];
    check(clip.sampleRate == 30.f && clip.frameCount >= 2, "sampled 30 Hz clip");
    std::vector<BonePose> a, b;
    sampleClip(pkg, index, 0, false, a);
    sampleClip(pkg, index, clip.duration, false, b);
    for (size_t i = 0; i < a.size(); ++i) {
      auto start = poseMatrix(a[i]), finish = poseMatrix(b[i]);
      for (size_t j = 0; j < 16; ++j)
        check(std::abs(start.e[j] - finish.e[j]) < .0002f, "loop endpoint matches start");
    }
    sampleClip(pkg, index, clip.duration * .25f, false, b);
    bool moving = false;
    for (size_t i = 0; i < a.size(); ++i) {
      auto start = poseMatrix(a[i]), mid = poseMatrix(b[i]);
      for (size_t j = 0; j < 16; ++j)
        moving |= std::abs(start.e[j] - mid.e[j]) > .001f;
    }
    check(moving, "clip animates the rig");
  }
}

// Exercise Blender evaluation, split vertices, relative shape keys, material
// inference/overrides and the binary reader together. The wardrobe GL test
// reuses this cooked fixture, including the real skin and region streams.
void cookCharacter(const std::filesystem::path &blender, const std::filesystem::path &output) {
  using namespace pbr_asset;
  std::filesystem::create_directories(output.parent_path());
  auto script = output.parent_path() / "make-character.py";
  std::ofstream(script) << R"PY(
import bpy, runpy, sys
from pathlib import Path
cook, output = sys.argv[sys.argv.index("--") + 1:]
output = Path(output)
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.object.armature_add()
rig = bpy.context.object
rig.data.bones[0].name = "head"
for i, name in enumerate(("Chair", "Head_Skin", "Cornea", "Eyebrow")):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=72, ring_count=52, radius=0.42,
                                         location=((i-1.5)*0.95, 0, 0))
    obj = bpy.context.object
    obj.name = str(i)
    for f in obj.data.polygons:
        f.use_smooth = True
    material = bpy.data.materials.new(name)
    material.diffuse_color = (0.46, 0.26, 0.15, 1.0)
    if i == 1:
        material["cwe_subsurface_color"] = (0.93, 0.32, 0.18)
    if i == 2:
        material.name = "Lens"
        material["cwe_shading_model"] = "eye"
    obj.data.materials.append(material)
    ids = list(range(len(obj.data.vertices)))
    obj.vertex_groups.new(name="head").add(ids, 1.0, "REPLACE")
    if i < 3:
        obj.vertex_groups.new(name=("body_torso","body_shins","body_hands")[i]).add(ids, 1.0, "REPLACE")
    if i == 2:
        attr = obj.data.attributes.new(name="_BODY_REGION", type="FLOAT", domain="POINT")
        attr.data.foreach_set("value", [512.0] * len(ids))
    obj.parent = rig
    obj.modifiers.new("Armature", "ARMATURE").object = rig
    obj.shape_key_add(name="Basis")
    wide = obj.shape_key_add(name="width")
    for v in wide.data:
        v.co.x *= 1.1
    wide.value = 0
    blink = obj.shape_key_add(name="blink", from_mix=False)
    for v in blink.data:
        if v.co.z > 0.39:
            v.co.z -= 0.045
    blink.value = 0.7
source = output.with_suffix(".blend")
bpy.ops.wm.save_as_mainfile(filepath=str(source))
glb = source.with_suffix(".glb")
bpy.ops.export_scene.gltf(filepath=str(glb), export_attributes=True, export_extras=True)
module = runpy.run_path(cook)
module["run_cook"](module["parse_args"]([str(glb), "-o", str(output.with_suffix(".glb.pbrbin")),
                                         "--lods", "0", "--tag-body-regions", "--shading-model", "hair"]))
module["run_cook"](module["parse_args"]([str(source), "-o", str(output), "--no-ground-align",
                                         "--lods", "0,800", "--tag-body-regions"]))
)PY";
  auto quote = [](const std::filesystem::path &path) {
    std::string result = "'";
    for (char c : path.string()) result += c == 39 ? "'\\''" : std::string(1, c);
    return result + "'";
  };
  auto cooker = std::filesystem::path(__FILE__).parent_path().parent_path() / "scripts/cook_glb.py";
  auto cmd = quote(blender) + " -b --factory-startup --python-exit-code 1 -P " + quote(script) +
             " -- " + quote(cooker) + " " + quote(output);
  if (std::system(cmd.c_str()) != 0) throw std::runtime_error("Blender character cook failed");
  auto importedPath = output;
  importedPath.replace_extension(".glb.pbrbin");
  auto imported = Package::load(importedPath);
  check(std::count(imported.bodyRegions.begin(), imported.bodyRegions.end(), 9) > 0,
        "glTF point attribute survives actual GLB export/import");
  for (const auto &mat : imported.materials)
    check(mat.shadingModel == ShadingModel::Hair, "CLI override wins over imported material");
  auto pkg = Package::load(output);
  check(pkg.hasSkinning() && pkg.morphTargets.size() == 2 && pkg.bodyRegions.size() == pkg.vertices.size(),
        "cooked character streams");
  for (int i = 0; i < 4; ++i) {
    auto &mat = pkg.materials.at(i);
    check(int(mat.shadingModel) == i, "cooked material shading model");
  }
  check(pkg.materials[1].subsurfaceColor.x == .93f, "custom profile color");
  for (int region : {0, 2, 8, 9})
    check(std::count(pkg.bodyRegions.begin(), pkg.bodyRegions.end(), region) > 0,
          "explicit and inferred anatomical regions");
  check(std::count(pkg.bodyRegions.begin(), pkg.bodyRegions.end(), 5) == 0, "point bit overrides authored group");
  const auto &blink = pkg.morphTargets.at(1);
  check(blink.name == "blink" && !blink.deltas.empty() && blink.deltas.size() < pkg.vertices.size()/4,
        "sparse eyelid vertices");
  const auto &far = pkg.submeshes.at(pkg.lods.at(1).firstSubmesh);
  auto farStart = pkg.indices.at(far.firstIndex);
  bool movedNormal = false, movedLod = false, engineAxis = true;
  for (auto &d : blink.deltas) {
    engineAxis &= std::abs(d.deltaPos.y + .045f) < .00001f && std::abs(d.deltaPos.x) < .00001f;
    movedNormal |= dot(d.deltaNormal, d.deltaNormal) > .00001f;
    movedLod |= d.vertexIndex >= farStart;
  }
  check(engineAxis, "Blender Z delta maps to engine Y");
  check(movedNormal && movedLod, "split normals and decimated LOD morph");
}

} // namespace

int main(int argc, char **argv) {
  if (argc == 4 && std::string(argv[1]) == "--cook-character") {
    cookCharacter(argv[2], argv[3]);
    return failures ? 1 : 0;
  }
  testSyntheticRoundTrip();
  auto mannequin = std::filesystem::path(__FILE__).parent_path().parent_path() /
                   "out/cooked/human-mannequin.pbrbin";
  if (std::filesystem::exists(mannequin)) testMannequin(mannequin);
  for (int i = 1; i < argc; ++i)
    testCookedAsset(argv[i]);
  if (failures != 0) {
    std::cerr << failures << " PBR asset test(s) failed\n";
    return 1;
  }
  std::cout << "pbr_asset_test passed\n";
  return 0;
}
