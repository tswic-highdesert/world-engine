// Phase 2F modular shared-skeleton wardrobe, morph presets, under-cloth masking,
// 1PP head-hide + shadow silhouette, and OpenGL 4.6 strict sampler/render test.
#define main outcrop_main
#include "main.cpp"
#undef main
#include "human_wardrobe.hpp"
#include <cmath>

namespace {
using namespace planet;
using namespace human_char;
using namespace pbr_asset;

void require(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}

bool isSamplerType(GLenum type) {
  switch (type) {
  case GL_SAMPLER_1D:
  case GL_SAMPLER_2D:
  case GL_SAMPLER_3D:
  case GL_SAMPLER_CUBE:
  case GL_SAMPLER_1D_SHADOW:
  case GL_SAMPLER_2D_SHADOW:
  case GL_SAMPLER_1D_ARRAY:
  case GL_SAMPLER_2D_ARRAY:
  case GL_SAMPLER_1D_ARRAY_SHADOW:
  case GL_SAMPLER_2D_ARRAY_SHADOW:
  case GL_SAMPLER_2D_MULTISAMPLE:
  case GL_SAMPLER_2D_MULTISAMPLE_ARRAY:
  case GL_SAMPLER_CUBE_SHADOW:
  case GL_SAMPLER_BUFFER:
  case GL_SAMPLER_2D_RECT:
  case GL_SAMPLER_2D_RECT_SHADOW:
  case GL_INT_SAMPLER_1D:
  case GL_INT_SAMPLER_2D:
  case GL_INT_SAMPLER_3D:
  case GL_INT_SAMPLER_CUBE:
  case GL_INT_SAMPLER_1D_ARRAY:
  case GL_INT_SAMPLER_2D_ARRAY:
  case GL_UNSIGNED_INT_SAMPLER_1D:
  case GL_UNSIGNED_INT_SAMPLER_2D:
  case GL_UNSIGNED_INT_SAMPLER_3D:
  case GL_UNSIGNED_INT_SAMPLER_CUBE:
  case GL_UNSIGNED_INT_SAMPLER_1D_ARRAY:
  case GL_UNSIGNED_INT_SAMPLER_2D_ARRAY:
    return true;
  default:
    return false;
  }
}

int verifyProgramStrict(const std::string &vertex, const std::string &fragment, const char *label) {
  Program program(vertex.c_str(), fragment.c_str());
  GLint length = 0;
  glGetProgramiv(program.id, GL_INFO_LOG_LENGTH, &length);
  require(length <= 1, (std::string(label) + ": link log non-empty").c_str());
  GLuint shaders[2]{};
  GLsizei count = 0;
  glGetAttachedShaders(program.id, 2, &count, shaders);
  require(count == 2, (std::string(label) + ": missing shader stage").c_str());
  for (auto s : shaders) {
    glGetShaderiv(s, GL_INFO_LOG_LENGTH, &length);
    require(length <= 1, (std::string(label) + ": shader compile log non-empty").c_str());
  }
  GLint activeUniforms = 0;
  glGetProgramiv(program.id, GL_ACTIVE_UNIFORMS, &activeUniforms);
  int samplerCount = 0;
  for (GLint i = 0; i < activeUniforms; ++i) {
    GLint size = 0;
    GLenum type = 0;
    char name[128]{};
    GLsizei nlen = 0;
    glGetActiveUniform(program.id, GLuint(i), sizeof(name), &nlen, &size, &type, name);
    if (isSamplerType(type)) samplerCount += std::max(1, int(size));
  }
  std::cout << label << ": active samplers = " << samplerCount << " (cap <= 32)\n";
  require(samplerCount <= 32, (std::string(label) + ": exceeds 32 active fragment samplers").c_str());
  return samplerCount;
}

V3 readGpuVertexPos(const GpuAsset &asset, uint32_t index) {
  GLint buffer = 0, stride = 0;
  glGetVertexArrayIndexediv(asset.vaoId(), 0, GL_VERTEX_BINDING_BUFFER, &buffer);
  glGetVertexArrayIndexediv(asset.vaoId(), 0, GL_VERTEX_BINDING_STRIDE, &stride);
  V3 pos{};
  glGetNamedBufferSubData(GLuint(buffer), GLintptr(size_t(index) * size_t(stride)), sizeof(V3), &pos);
  return pos;
}

const MorphTarget *findMorph(const Package &pkg, const std::string &name) {
  for (const auto &t : pkg.morphTargets)
    if (t.name == name) return &t;
  return nullptr;
}

} // namespace

int main(int argc, char **argv) {
  if (argc > 1) fs::current_path(argv[1]);

  Display display;
  try {
    Options o;
    o.width = 640;
    o.height = 480;
    o.capture = "hidden";
    display.open(o);
    if (!GLEW_VERSION_4_6) return 77;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 77;
  }

  try {
    // 1. Strict shader log & <= 32 active sampler budget verification.
    verifyProgramStrict(planet::propVertexSource, planet::propFragmentSource, "prop_main");
    verifyProgramStrict(planet::propCasterVertexSource, planet::propCasterFragmentSource, "prop_caster");

    // 2. Verify CLI parsers and modular cooked asset suite presence.
    require(parseOutfit("street") == OutfitId::Street &&
            parseOutfit("survey") == OutfitId::Survey &&
            parseOutfit("alpine") == OutfitId::Alpine &&
            !parseOutfit("invalid").has_value(), "outfit parser failed");
    require(parsePreset("explorer") == PresetId::Explorer &&
            parsePreset("heavy_miner") == PresetId::HeavyMiner &&
            parsePreset("lean_scout") == PresetId::LeanScout &&
            !parsePreset("invalid").has_value(), "preset parser failed");
    require(hasModularWardrobeAssets(), "modular wardrobe assets missing in assets/characters/cooked/");

    PropRenderer props;
    HumanWardrobe wardrobe(props);

    const uint32_t expectedMask = RegionTorso | RegionUpperArms | RegionForearms |
                                  RegionPelvis | RegionThighs | RegionShins | RegionFeet;

    // 3. Load and verify all 3 outfits sharing the exact 22-bone canonical skeleton.
    for (OutfitId oid : {OutfitId::Street, OutfitId::Survey, OutfitId::Alpine}) {
      wardrobe.applyRecipe(buildWardrobeRecipe(oid, PresetId::Explorer));
      const auto *body = wardrobe.instance(WardrobeSlot::Body);
      const auto *eyes = wardrobe.instance(WardrobeSlot::Eyes);
      const auto *hair = wardrobe.instance(WardrobeSlot::Hair);
      const auto *top = wardrobe.instance(WardrobeSlot::Top);
      const auto *bot = wardrobe.instance(WardrobeSlot::Bottom);
      const auto *foot = wardrobe.instance(WardrobeSlot::Footwear);
      const auto *headgear = wardrobe.instance(WardrobeSlot::Headgear);

      require(body && eyes && hair && top && bot && foot, "missing required wardrobe slot");
      require((oid == OutfitId::Alpine) == (headgear != nullptr), "alpine headgear slot mismatch");
      require(wardrobe.combinedHideBodyMask() == expectedMask, "under-cloth hideBodyMask incomplete");
      require((wardrobe.combinedHideBodyMask() & (RegionHead | RegionNeck | RegionHands)) == 0,
              "exposed head/neck/hands accidentally masked");

      const auto &bpkg = body->asset->pkg;
      require(bpkg.bones.size() == 22, "body skeleton must have 22 canonical bones");
      require(!bpkg.clips.empty(), "body package missing fallback animation clips");
      require(!bpkg.bodyRegions.empty(), "body package missing _BODY_REGION stream");
      require(findMorph(bpkg, "muscle") && findMorph(bpkg, "weight") &&
              findMorph(bpkg, "jaw_width") && findMorph(bpkg, "brow_heavy") &&
              findMorph(bpkg, "height_prop") && findMorph(bpkg, "blink"),
              "body package missing canonical morph targets");

      bool hasSkin = false, hasEye = false, hasHair = false;
      for (const auto &m : bpkg.materials)
        if (m.shadingModel == ShadingModel::Skin) hasSkin = true;
      for (const auto &m : eyes->asset->pkg.materials)
        if (m.shadingModel == ShadingModel::Eye) hasEye = true;
      for (const auto &m : hair->asset->pkg.materials)
        if (m.shadingModel == ShadingModel::Hair) hasHair = true;
      require(hasSkin && hasEye && hasHair, "missing Skin, Eye, or Hair shading profile");
      require(top->asset->pkg.bones.size() == 22 && bot->asset->pkg.bones.size() == 22 &&
              foot->asset->pkg.bones.size() == 22, "garment skeleton bone count mismatch");
    }

    // 4. Verify all 3 parametric morph presets displace live GPU VBOs across Body & Garments.
    wardrobe.applyRecipe(buildWardrobeRecipe(OutfitId::Survey, PresetId::Explorer));
    const auto *bodyInst = wardrobe.instance(WardrobeSlot::Body);
    const auto *topInst = wardrobe.instance(WardrobeSlot::Top);
    const auto *bodyWeight = findMorph(bodyInst->asset->pkg, "weight");
    const auto *topWeight = findMorph(topInst->asset->pkg, "weight");
    const auto *blinkTarget = findMorph(bodyInst->asset->pkg, "blink");
    require(bodyWeight && !bodyWeight->deltas.empty() && topWeight && !topWeight->deltas.empty() &&
            blinkTarget && !blinkTarget->deltas.empty(), "empty morph delta streams");

    auto pickLargestDelta = [](const MorphTarget &mt) -> uint32_t {
      uint32_t bestIdx = mt.deltas[0].vertexIndex;
      float bestLen = 0.f;
      for (const auto &d : mt.deltas) {
        float l = d.deltaPos.x * d.deltaPos.x + d.deltaPos.y * d.deltaPos.y + d.deltaPos.z * d.deltaPos.z;
        if (l > bestLen) { bestLen = l; bestIdx = d.vertexIndex; }
      }
      return bestIdx;
    };
    const uint32_t bodyTestV = pickLargestDelta(*bodyWeight);
    const uint32_t topTestV = pickLargestDelta(*topWeight);
    const uint32_t blinkTestV = pickLargestDelta(*blinkTarget);

    const V3 explorerBodyPos = readGpuVertexPos(*bodyInst->asset, bodyTestV);
    const V3 explorerTopPos = readGpuVertexPos(*topInst->asset, topTestV);

    wardrobe.applyRecipe(buildWardrobeRecipe(OutfitId::Survey, PresetId::HeavyMiner));
    const V3 minerBodyPos = readGpuVertexPos(*wardrobe.instance(WardrobeSlot::Body)->asset, bodyTestV);
    const V3 minerTopPos = readGpuVertexPos(*wardrobe.instance(WardrobeSlot::Top)->asset, topTestV);

    wardrobe.applyRecipe(buildWardrobeRecipe(OutfitId::Survey, PresetId::LeanScout));
    const V3 scoutBodyPos = readGpuVertexPos(*wardrobe.instance(WardrobeSlot::Body)->asset, bodyTestV);
    const V3 scoutTopPos = readGpuVertexPos(*wardrobe.instance(WardrobeSlot::Top)->asset, topTestV);

    auto dist = [](V3 a, V3 b) {
      return std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
    };
    std::cout << "Morph span (heavy_miner vs lean_scout): body=" << dist(minerBodyPos, scoutBodyPos) * 1000.f
              << " mm, top=" << dist(minerTopPos, scoutTopPos) * 1000.f << " mm\n";
    require(dist(minerBodyPos, scoutBodyPos) > 0.015f, "heavy_miner vs lean_scout body morph too small");
    require(dist(minerTopPos, scoutTopPos) > 0.015f, "heavy_miner vs lean_scout top garment morph too small");
    require(dist(explorerBodyPos, minerBodyPos) > 0.005f && dist(explorerTopPos, minerTopPos) > 0.005f,
            "explorer vs heavy_miner morph delta missing");

    // Verify procedural eye blink morph fires and recovers cleanly.
    const V3 openLidPos = readGpuVertexPos(*wardrobe.instance(WardrobeSlot::Body)->asset, blinkTestV);
    float blinkClock = 0.f;
    wardrobe.updateMorphs(4.116f, blinkClock); // right near peak of first 4.2s blink interval
    const V3 closedLidPos = readGpuVertexPos(*wardrobe.instance(WardrobeSlot::Body)->asset, blinkTestV);
    require(dist(openLidPos, closedLidPos) > 0.003f, "procedural eye blink did not displace eyelid");
    wardrobe.updateMorphs(0.18f, blinkClock);
    const V3 restoredLidPos = readGpuVertexPos(*wardrobe.instance(WardrobeSlot::Body)->asset, blinkTestV);
    require(dist(openLidPos, restoredLidPos) < 1e-5f, "procedural eye blink did not restore open eyelid");

    // 5. Exercise HumanRig across walk, sprint, crouch, and Survey Bike riding + live GL 4.6 render.
    HumanRig rig(wardrobe.instance(WardrobeSlot::Body)->asset->pkg, nullptr);
    std::vector<Matrix> palette;
    TerrainQueryFn flatGround = [](float, float) { return TerrainSample{0.f, {0, 1, 0}, 1.f, 0.f, SurfaceKind::Grass}; };

    RenderFrame frame;
    frame.eyeD = Axis{0, radius + 1.1, 2.8};
    frame.forward = {0, 0, -1};
    frame.right = {1, 0, 0};
    frame.up = {0, 1, 0};
    frame.sun = unit(V3{-.35f, .65f, .68f});
    frame.reversedZ = false;
    frame.aspect = 640.f / 480.f;
    SkyIBL ibl;
    SkyProbeBindings sky;
    ibl.update(sky);
    ShadowBindings shadowsBind;
    std::array<float, 48> waves{};
    SurfaceLighting light{frame, shadowsBind, sky, ibl, 0, 0, waves, waves};

    const Axis charOrigin{0, radius, 0};
    const std::array<V3, 3> charBasis{{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}};

    auto clearBuf = [] {
      glBindFramebuffer(GL_FRAMEBUFFER, 0);
      glViewport(0, 0, 640, 480);
      glClipControl(GL_LOWER_LEFT, GL_NEGATIVE_ONE_TO_ONE);
      glDepthMask(GL_TRUE);
      glClearDepth(1.0);
      glClearColor(0.f, 0.f, 0.f, 1.f);
      glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    };

    auto countLitPixels = [&]() -> size_t {
      clearBuf();
      props.draw(frame, light);
      require(glGetError() == GL_NO_ERROR, "GL error in main pass");
      std::vector<uint8_t> rgb(640 * 480 * 3);
      glReadPixels(0, 0, 640, 480, GL_RGB, GL_UNSIGNED_BYTE, rgb.data());
      size_t lit = 0;
      for (size_t i = 0; i < rgb.size(); i += 3)
        if (rgb[i] || rgb[i + 1] || rgb[i + 2]) ++lit;
      return lit;
    };

    for (OutfitId oid : {OutfitId::Street, OutfitId::Survey, OutfitId::Alpine}) {
      wardrobe.applyRecipe(buildWardrobeRecipe(oid, PresetId::Explorer));
      wardrobe.setWeather(oid == OutfitId::Survey ? 0.65f : 0.f, oid == OutfitId::Alpine ? 0.75f : 0.f);
      HumanState h;
      h.reset({0, 0, 0}, 0.f, Perspective::ThirdPersonNear);
      h.speed = 4.2f; // sprint
      rig.evaluate(h, 1.2, palette, nullptr, flatGround);
      wardrobe.syncPose(charOrigin, charBasis, palette, false);
      size_t lit = countLitPixels();
      std::cout << "Outfit " << outfitName(oid) << " 3PP lit pixels = " << lit << "\n";
      require(lit > 8000, "3PP outfit render produced too few lit pixels");

      // Also evaluate crouch and mounted bike pose cleanly with finite bone matrices.
      h.mode = LocomotionMode::Crouching;
      rig.evaluate(h, 1.8, palette, nullptr, flatGround);
      for (const auto &m : palette)
        for (float e : m.e) require(std::isfinite(e), "non-finite bone matrix in crouch");
      h.mode = LocomotionMode::MountedBike;
      RiderContacts bikeContacts{{.35f, 1.1f, .45f}, {-.35f, 1.1f, .45f}, {.24f, .25f, .05f}, {-.24f, .25f, .05f}};
      rig.evaluate(h, 2.4, palette, &bikeContacts, flatGround);
      for (const auto &m : palette)
        for (float e : m.e) require(std::isfinite(e), "non-finite bone matrix in mounted bike");
    }

    // 6. Verify 1PP head-hide (Body head/neck + Eyes + Hair + Headgear hidden in main pass,
    //    complete head+beanie shadow silhouette cast in shadow pass!).
    wardrobe.applyRecipe(buildWardrobeRecipe(OutfitId::Alpine, PresetId::Explorer));
    HumanState stand;
    stand.reset({0, 0, 0}, 0.f, Perspective::FirstPerson);
    rig.evaluate(stand, 0.5, palette, nullptr, flatGround);
    wardrobe.syncPose(charOrigin, charBasis, palette, true);

    require(wardrobe.instance(WardrobeSlot::Body)->hideHeadInMainPass, "1PP Body hideHeadInMainPass unset");
    require(!wardrobe.instance(WardrobeSlot::Body)->hideInMainPass, "1PP Body should stay visible for hands");
    require(wardrobe.instance(WardrobeSlot::Eyes)->hideInMainPass, "1PP Eyes must hide in main pass");
    require(wardrobe.instance(WardrobeSlot::Hair)->hideInMainPass, "1PP Hair must hide in main pass");
    require(wardrobe.instance(WardrobeSlot::Headgear)->hideInMainPass, "1PP Headgear must hide in main pass");
    require(!wardrobe.instance(WardrobeSlot::Top)->hideInMainPass, "1PP Top must stay visible");

    // Frame strictly on the head zone (y = 1.66 m) in 1PP vs 3PP.
    frame.eyeD = Axis{0, radius + 1.68, 0.95};
    frame.fov = 0.30f;
    size_t headMain1pp = countLitPixels();
    wardrobe.syncPose(charOrigin, charBasis, palette, false);
    size_t headMain3pp = countLitPixels();
    std::cout << "Head-band lit pixels: 3PP=" << headMain3pp << ", 1PP=" << headMain1pp << "\n";
    require(headMain3pp > 15000 && headMain1pp < headMain3pp / 4,
            "1PP head-hide did not clear head/eyes/hair/headgear from main pass");

    // Verify overhead shadow caster renders head/beanie depth even when 1PP head-hide is active.
    wardrobe.syncPose(charOrigin, charBasis, palette, true);
    Shadows shadows;
    clearBuf();
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    Matrix ortho = identityMatrix();
    ortho.e[0] = 0.8f;
    ortho.e[5] = 0.8f;
    ortho.e[10] = 0.2f;
    // Center ortho shadow view directly on head height (y = 1.68 relative to eyeD at y=1.68 -> rel=(0,0,-0.95)).
    props.drawCasters(frame, shadows, 0, ortho, 0, true);
    float centerDepth = 1.f;
    glReadPixels(320, 240, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT, &centerDepth);
    std::cout << "1PP head shadow caster center depth = " << centerDepth << "\n";
    require(centerDepth < 1.f, "1PP shadow pass dropped head/headgear silhouette");
    require(glGetError() == GL_NO_ERROR, "GL error after shadow pass");

    std::cout << "PASS: Phase 2F modular wardrobe (3 outfits, 3 morph presets, eye blink, under-cloth mask, 1PP head-hide + shadow, <=32 samplers, GL 0x0)\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
