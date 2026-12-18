// Exercise production prop colors, shadow casters and morphed VBOs in a GL context.
#define main outcrop_main
#include "main.cpp"
#undef main
#include "human_wardrobe.hpp"

namespace {
using namespace planet;
using namespace human_char;
using namespace pbr_asset;

void require(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}

void checkShaderLogs(const std::string &vertex, const std::string &fragment) {
  Program program(vertex.c_str(), fragment.c_str());
  GLint length = 0;
  glGetProgramiv(program.id, GL_INFO_LOG_LENGTH, &length);
  require(length <= 1, "prop program link produced a diagnostic");
  GLuint shaders[2];
  GLsizei count = 0;
  glGetAttachedShaders(program.id, 2, &count, shaders);
  require(count == 2, "missing production shader stages");
  for (auto shader : shaders) {
    glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &length);
    require(length <= 1, "prop shader compile produced a diagnostic");
  }
}

PbrVertex readVertex(const GpuAsset &asset, size_t index) {
  GLint buffer = 0;
  glGetVertexArrayIndexediv(asset.vaoId(), 0, GL_VERTEX_BINDING_BUFFER, &buffer);
  GLint stride = 0;
  glGetVertexArrayIndexediv(asset.vaoId(), 0, GL_VERTEX_BINDING_STRIDE, &stride);
  std::array<V3,2> attributes{};
  glGetNamedBufferSubData(GLuint(buffer), GLintptr(index * size_t(stride)), sizeof(attributes), attributes.data());
  return {attributes[0], attributes[1]};
}

void wardrobeChecks(const fs::path &path) {
  PropRenderer props;
  HumanWardrobe wardrobe(props);
  const std::array<V3,3> basis{{{1,0,0},{0,1,0},{0,0,1}}};
  const Axis origin{0, radius, 3};
  std::vector<Matrix> pose{translationMatrix({.1f,0,0})};
  CharacterRecipe recipe;
  recipe.name = "fixture";
  recipe.heightScale = 1.1f;
  recipe.morphWeights["width"] = .5f;
  for (auto &slot : recipe.slots) slot.assetPath = path;
  recipe.slots[size_t(WardrobeSlot::Top)].hideBodyRegions = RegionTorso | RegionPelvis;
  recipe.slots[size_t(WardrobeSlot::Bottom)].hideBodyRegions = RegionPelvis | RegionThighs;
  wardrobe.applyRecipe(recipe);
  wardrobe.syncPose(origin, basis, pose, true);
  auto body = wardrobe.instance(WardrobeSlot::Body);
  require(body->hideBodyRegionMask == (RegionTorso | RegionPelvis | RegionThighs) &&
          body->hideHeadInMainPass && !body->hideInMainPass, "1PP body or garment mask union");
  for (size_t i = 0; i < wardrobeSlotCount; ++i) {
    auto slot = WardrobeSlot(i);
    auto p = wardrobe.instance(slot);
    require(p && p->sharedBoneMatrices == body->sharedBoneMatrices && p->palette()[0].e == pose[0].e &&
            p->customAnchorD.z == origin.z && p->customRight.x == 1 && p->scale == 1.1f, "shared pose");
    require(p->hideInMainPass == (slot == WardrobeSlot::Eyes || slot == WardrobeSlot::Hair ||
            slot == WardrobeSlot::FacialHair || slot == WardrobeSlot::Headgear), "head-slot visibility");
  }
  const auto &wide = body->asset->pkg.morphTargets.at(0).deltas.front();
  auto checkWidth = [&](WardrobeSlot slot) {
    const auto &asset = *wardrobe.instance(slot)->asset;
    const auto &base = asset.pkg.vertices.at(wide.vertexIndex);
    auto result = readVertex(asset, wide.vertexIndex);
    require(std::abs(result.pos.x - base.pos.x - .5f * wide.deltaPos.x) < 1e-6f, "recipe morph position");
    require(std::abs(result.normal.x - base.normal.x - .5f * wide.deltaNormal.x) < 1e-6f, "recipe morph normal");
  };
  checkWidth(WardrobeSlot::Body);
  checkWidth(WardrobeSlot::Top);
  const auto &blink = body->asset->pkg.morphTargets.at(1).deltas.front();
  float y = readVertex(*body->asset, blink.vertexIndex).pos.y;
  float timer = 0;
  wardrobe.updateMorphs(4.116f, timer);
  for (auto slot : {WardrobeSlot::Body, WardrobeSlot::Top}) {
    auto &asset = *wardrobe.instance(slot)->asset;
    require(std::abs(readVertex(asset, blink.vertexIndex).pos.y - y - blink.deltaPos.y) < 1e-5f,
            "eyelid closure on matching morphs");
  }
  wardrobe.updateMorphs(.041f, timer);
  float mid = (readVertex(*body->asset, blink.vertexIndex).pos.y - y) / blink.deltaPos.y;
  require(mid > .45f && mid < .6f, "smooth blink recovery");
  wardrobe.updateMorphs(.1f, timer);
  require(readVertex(*body->asset, blink.vertexIndex).pos.y == y, "blink restored exact authored shape");

  auto vao = wardrobe.instance(WardrobeSlot::Top)->asset->vaoId();
  wardrobe.equipSlot(WardrobeSlot::Top, {});
  require(!glIsVertexArray(vao) && wardrobe.combinedHideBodyMask() == (RegionPelvis | RegionThighs),
          "unequip released GPU mesh and updated mask");
  auto originalBodyVao = body->asset->vaoId();
  bool failed = false;
  try { wardrobe.equipSlot(WardrobeSlot::Body, {path.string()+".missing"}); }
  catch (const std::runtime_error &) { failed = true; }
  require(failed && wardrobe.instance(WardrobeSlot::Body)->asset->vaoId() == originalBodyVao,
          "failed equipment swap modified the live outfit");
  wardrobe.equipSlot(WardrobeSlot::Top, {path, RegionUpperArms, true});
  require(props.all().size() == wardrobeSlotCount && wardrobe.instance(WardrobeSlot::Top)->hideInMainPass,
          "live slot did not reuse its entry or inherit the current view");
}

void renderChecks(const fs::path &path, const fs::path &proof) {
  constexpr int width = 1920, height = 1080;
  PropRenderer props;
  HumanWardrobe wardrobe(props);
  CharacterRecipe recipe;
  recipe.slots[0].assetPath = path;
  wardrobe.applyRecipe(recipe);
  auto &body = props.at(0);
  auto &asset = *body.asset;
  // Time the sparse dirty upload including CPU scatter and driver submission.
  std::vector<double> samples;
  std::vector<float> weights{.5f, 0.f};
  for (int i = 0; i < 240; ++i) {
    weights[1] = float(i%60) / 60;
    auto start = std::chrono::steady_clock::now();
    asset.applyMorphWeights(weights);
    auto elapsed = std::chrono::steady_clock::now() - start;
    if (i >= 40) samples.push_back(std::chrono::duration<double, std::milli>(elapsed).count());
  }
  std::sort(samples.begin(), samples.end());
  std::cout << asset.pkg.vertices.size() << " vertices, sparse blink submission median "
            << samples[100] << " ms, p95 " << samples[190] << " ms\n";
  asset.applyMorphWeights({0,0});

  RenderFrame frame;
  frame.forward = {0,0,-1};
  frame.sun = unit(V3{-.35f,.65f,.68f});
  frame.reversedZ = false;
  frame.aspect = float(width)/height;
  SkyIBL ibl;
  SkyProbeBindings sky;
  ibl.update(sky);
  ShadowBindings bindings;
  std::array<float,48> waves{};
  SurfaceLighting light{frame,bindings,sky,ibl,0,0,waves,waves};
  std::array<V3,3> basis{{{1,0,0},{0,1,0},{0,0,1}}};
  Axis anchor = frame.eyeD + Axis{0,0,-3};
  std::vector<Matrix> pose{identityMatrix()};
  wardrobe.syncPose(anchor, basis, pose, false);
  auto clear = [&] {
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glViewport(0,0,width,height);
    glClipControl(GL_LOWER_LEFT, GL_NEGATIVE_ONE_TO_ONE);
    glDepthMask(GL_TRUE);
    glClearDepth(1);
    glClearColor(0,0,0,1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  };
  auto draw = [&] {
    clear();
    props.draw(frame, light);
    std::vector<uint8_t> rgb(width * height * 3);
    glReadPixels(0,0,width,height,GL_RGB,GL_UNSIGNED_BYTE,rgb.data());
    require(glGetError() == GL_NO_ERROR, "OpenGL error in main pass");
    return rgb;
  };
  auto centers = [&](int i) {
    float x = (i-1.5f)*.95f;
    return int(width*.5f + x/(3.f*std::tan(frame.fov*.5f))*(height*.5f));
  };
  auto lit = [&](const auto &pixels, int i) {
    size_t p = (size_t(height/2)*width + centers(i))*3;
    return pixels[p] || pixels[p+1] || pixels[p+2];
  };
  auto profiles = draw();
  if (!proof.empty()) {
    fs::create_directories(proof);
    capturePng(proof, 0, width, height);
  }
  for (int i = 0; i < 4; ++i) require(lit(profiles,i), "missing material in color pass");
  for (auto &m : asset.pkg.materials) m.shadingModel = ShadingModel::Standard;
  auto standard = draw();
  for (int i = 0; i < 4; ++i) {
    size_t different = 0;
    for (int dy = -60; dy < 60; ++dy)
      for (int dx = -60; dx < 60; ++dx) {
        size_t p = (size_t(height/2+dy)*width + centers(i)+dx)*3;
        different += !std::equal(profiles.data()+p, profiles.data()+p+3, standard.data()+p);
      }
    std::cout << "Material " << i << " changed " << different << " sample pixels\n";
    require(i ? different > 25 : different == 0, "profile comparison against Standard failed");
  }
  auto &hair = asset.pkg.materials[3];
  hair.shadingModel = ShadingModel::Hair;
  hair.alphaMode = AlphaMode::Mask;
  hair.baseColor[3] = .35f;
  auto strands = draw();
  int covered = 0;
  for (int y = -50; y < 50; ++y) for (int x = -50; x < 50; ++x) {
    size_t p = (size_t(height/2+y) * width + centers(3)+x) * 3;
    covered += strands[p] || strands[p+1] || strands[p+2];
  }
  require(covered > 2000 && covered < 8000, "hair alpha mask lost stochastic strand coverage");
  hair.alphaMode = AlphaMode::Opaque;
  hair.baseColor[3] = 1;
  body.hideBodyRegionMask = RegionShins;
  auto masked = draw();
  require(lit(masked,0) && !lit(masked,1) && lit(masked,2) && lit(masked,3), "main-pass region mask");
  body.hideHeadInMainPass = true;
  auto first = draw();
  for (int i = 0; i < 4; ++i) require(!lit(first,i), "head bone leaked into first person");

  // Render overhead casters through the production path. Ignore the first-person
  // head flag; keep the garment mask. Inspect actual depth at each sphere centre.
  Shadows shadows;
  auto checkShadow = [&](int hidden) {
    clear();
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    Matrix ortho = identityMatrix();
    ortho.e[0] = .45f;
    ortho.e[10] = .1f;
    props.drawCasters(frame, shadows, 0, ortho, 0, true);
    for (int i = 0; i < 4; ++i) {
      float depth = 1;
      int x = int(width*.5f*(1+(i-1.5f)*.95f*.45f));
      glReadPixels(x,height/2,1,1,GL_DEPTH_COMPONENT,GL_FLOAT,&depth);
      require((depth < 1) == (i != hidden), "shadow silhouette or under-cloth region incorrect");
    }
  };
  checkShadow(1);
  recipe.slots[0] = {};
  recipe.slots[size_t(WardrobeSlot::Eyes)].assetPath = path;
  wardrobe.applyRecipe(recipe);
  wardrobe.syncPose(anchor, basis, pose, true);
  auto eyes = draw();
  require(std::none_of(eyes.begin(), eyes.end(), [](auto v) { return v != 0; }), "first-person head slot visible");
  checkShadow(-1);
  require(glGetError() == GL_NO_ERROR, "OpenGL error in shadow pass");
}
} // namespace

int main(int argc, char **argv) {
  if (argc < 2) return 1;
  Display display;
  try {
    Options o;
    o.width = 1920; o.height = 1080; o.capture = "hidden";
    display.open(o);
    if (!GLEW_VERSION_4_6) return 77;
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 77; }
  try {
    checkShaderLogs(planet::propVertexSource, planet::propFragmentSource);
    checkShaderLogs(planet::propCasterVertexSource, planet::propCasterFragmentSource);
    wardrobeChecks(argv[1]);
    renderChecks(argv[1], argc > 2 ? argv[2] : "");
    require(glGetError() == GL_NO_ERROR, "OpenGL error after wardrobe teardown");
  } catch (const std::exception &e) { std::cerr << e.what() << '\n'; return 1; }
  std::cout << "Wardrobe color and shadow passes clean. Shader compile and link logs empty.\n";
}
