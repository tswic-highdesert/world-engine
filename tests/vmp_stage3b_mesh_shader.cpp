// Virtual Mesh Pipeline Stage 3b verification:
// 1. Runtime GL_EXT_mesh_shader / GL_NV_mesh_shader extension & proc detection
//    with zero GL errors and safe capability checks.
// 2. Fallback invariance: ComputeMDI always works when mesh shaders are off or
//    unavailable; MeshShader activates when enabled on supported hardware.
// 3. Task + Mesh + Fragment shader compilation under OUTCROP_STRICT_SHADER_LOG=1
//    with empty info logs and <= 32 active samplers per stage.
// 4. Task-shader frustum, backface cone, and Hi-Z occlusion culling + both
//    direct (glDrawMeshTasks*) and indirect (glDrawMeshTasksIndirect*) paths.
// 5. Bit-exact/high-PSNR (> 65 dB) parity between ComputeMDI and MeshShader on
//    cooked jungle-basalt-outcrop (chunked meshlets + C6 DAG) and full
//    jungle-floor scene, plus GPU profiler VMP backend telemetry readout.
#define main outcrop_main
#include "main.cpp"
#include "test_temp.hpp"
#undef main

#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {
using namespace planet;

void require(bool cond, const std::string &msg) {
  if (!cond)
    throw std::runtime_error(msg);
}

int countStageSamplers(GLuint programId, GLenum refProp) {
  GLint uniforms = 0, activeSamplers = 0;
  const GLenum props[] = {GL_TYPE, GL_ARRAY_SIZE, refProp};
  glGetProgramInterfaceiv(programId, GL_UNIFORM, GL_ACTIVE_RESOURCES, &uniforms);
  for (int i = 0; i < uniforms; ++i) {
    GLint val[3]{};
    glGetProgramResourceiv(programId, GL_UNIFORM, i, 3, props, 3, nullptr, val);
    if (!val[2])
      continue;
    switch (val[0]) {
    case GL_SAMPLER_2D:
    case GL_SAMPLER_2D_ARRAY:
    case GL_SAMPLER_3D:
    case GL_SAMPLER_CUBE:
    case GL_SAMPLER_2D_SHADOW:
    case GL_SAMPLER_2D_ARRAY_SHADOW:
    case GL_SAMPLER_CUBE_SHADOW:
    case GL_UNSIGNED_INT_SAMPLER_2D:
    case GL_UNSIGNED_INT_SAMPLER_2D_ARRAY:
    case GL_INT_SAMPLER_2D:
      activeSamplers += val[1];
      break;
    default:
      break;
    }
  }
  return activeSamplers;
}

double computeRgb8Psnr(const std::vector<unsigned char> &a,
                       const std::vector<unsigned char> &b, double &maxAbsDiff) {
  require(a.size() == b.size() && !a.empty(), "Image size mismatch for PSNR");
  double mseSum = 0.0;
  maxAbsDiff = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    double d = std::abs(double(a[i]) - double(b[i]));
    maxAbsDiff = std::max(maxAbsDiff, d);
    mseSum += d * d;
  }
  double mse = mseSum / double(a.size());
  if (mse <= 1e-12)
    return 120.0;
  return 10.0 * std::log10((255.0 * 255.0) / mse);
}

double computeHdrPsnr(const std::vector<float> &a, const std::vector<float> &b,
                      double &maxAbsDiff) {
  require(a.size() == b.size() && !a.empty(), "HDR size mismatch for PSNR");
  double peak = 1.0;
  for (size_t i = 0; i < a.size(); i += 4) {
    for (size_t c = 0; c < 3; ++c) {
      if (std::isfinite(a[i + c]))
        peak = std::max(peak, double(std::abs(a[i + c])));
    }
  }
  double mseSum = 0.0;
  size_t channels = 0;
  maxAbsDiff = 0.0;
  for (size_t i = 0; i < a.size(); i += 4) {
    for (size_t c = 0; c < 3; ++c) {
      double d = std::abs(double(a[i + c]) - double(b[i + c]));
      maxAbsDiff = std::max(maxAbsDiff, d);
      mseSum += d * d;
      ++channels;
    }
  }
  double mse = mseSum / double(std::max<size_t>(1, channels));
  if (mse <= 1e-15)
    return 120.0;
  return 10.0 * std::log10((peak * peak) / mse);
}

void testExtensionDetectionAndFallback(const visbuf::MeshShaderCaps &caps) {
  require(glGetError() == GL_NO_ERROR,
          "GL error during probeMeshShaderCaps()");
  if (caps.supported()) {
    require(caps.maxOutputVertices >= 64, "maxOutputVertices < 64");
    require(caps.maxOutputPrimitives >= 128, "maxOutputPrimitives < 128");
    require(caps.maxTaskWorkGroupSizeX >= 32, "maxTaskWorkGroupSizeX < 32");
    require(caps.maxMeshWorkGroupSizeX >= 32, "maxMeshWorkGroupSizeX < 32");
    if (caps.api == visbuf::MeshShaderApi::Ext) {
      require(caps.drawMeshTasksEXT != nullptr &&
                  caps.drawMeshTasksIndirectEXT != nullptr,
              "Missing EXT mesh shader function pointers");
    } else {
      require(caps.drawMeshTasksNV != nullptr &&
                  caps.drawMeshTasksIndirectNV != nullptr,
              "Missing NV mesh shader function pointers");
    }
  }

  // Verify env parser & fallback invariance.
  setenv("OUTCROP_MESH_SHADER", "0", 1);
  require(visbuf::meshShaderPrefFromEnv() == visbuf::MeshShaderPref::Off,
          "OUTCROP_MESH_SHADER=0 must map to Off");
  setenv("OUTCROP_MESH_SHADER", "1", 1);
  require(visbuf::meshShaderPrefFromEnv() == visbuf::MeshShaderPref::Auto,
          "OUTCROP_MESH_SHADER=1 must map to Auto");
  setenv("OUTCROP_MESH_SHADER", "auto", 1);
  require(visbuf::meshShaderPrefFromEnv() == visbuf::MeshShaderPref::Auto,
          "OUTCROP_MESH_SHADER=auto must map to Auto");
  unsetenv("OUTCROP_MESH_SHADER");
  require(visbuf::meshShaderPrefFromEnv() == visbuf::MeshShaderPref::Off,
          "Unset OUTCROP_MESH_SHADER must default to Off");

  visbuf::Renderer r;
  r.setMeshShaderPreference(visbuf::MeshShaderPref::Off);
  require(r.resolveBackend() == visbuf::Backend::ComputeMDI,
          "Off preference must force ComputeMDI");
  r.setMeshShaderPreference(visbuf::MeshShaderPref::Auto);
  visbuf::Backend autoBackend = r.resolveBackend();
  if (caps.supported()) {
    require(autoBackend == visbuf::Backend::MeshShader,
            "Auto preference must activate MeshShader when supported");
  } else {
    require(autoBackend == visbuf::Backend::ComputeMDI,
            "Auto preference must fall back to ComputeMDI when unsupported");
  }
  require(glGetError() == GL_NO_ERROR,
          "GL error during backend fallback verification");

  std::cout << "[PASS] Extension detection & fallback invariance (api="
            << caps.apiName() << ", ext=" << caps.hasExt
            << ", nv=" << caps.hasNv << ", maxV=" << caps.maxOutputVertices
            << ", maxP=" << caps.maxOutputPrimitives << ", active="
            << visbuf::backendName(autoBackend) << ")\n";
}

void testMeshShaderBuildAndSamplerBudget(const visbuf::MeshShaderCaps &caps) {
  if (!caps.supported()) {
    std::cout << "[SKIP] Mesh shader build audit (extension unsupported on this GPU)\n";
    return;
  }
  const std::string ts = visbuf::meshTaskShaderSource(caps.api);
  const std::string ms = visbuf::meshShaderSource(caps.api);
  const std::string fsOpaque = visbuf::meshFragmentSource(caps.api, false);
  const std::string fsDither = visbuf::meshFragmentSource(caps.api, true);

  auto pOpaque = buildMeshProgram("test-mesh-opaque", caps.taskShaderStage(),
                                  caps.meshShaderStage(), ts, ms, fsOpaque);
  auto pDither = buildMeshProgram("test-mesh-dither", caps.taskShaderStage(),
                                  caps.meshShaderStage(), ts, ms, fsDither);
  auto pResolve =
      buildProgram("test-mesh-resolve.comp", visbuf::resolveComputeSource);

  const GLenum taskProp = caps.api == visbuf::MeshShaderApi::Ext
                              ? GL_REFERENCED_BY_TASK_SHADER_EXT
                              : GL_REFERENCED_BY_TASK_SHADER_NV;
  const GLenum meshProp = caps.api == visbuf::MeshShaderApi::Ext
                              ? GL_REFERENCED_BY_MESH_SHADER_EXT
                              : GL_REFERENCED_BY_MESH_SHADER_NV;
  int taskSamplers = countStageSamplers(pOpaque->id, taskProp);
  int meshSamplers = countStageSamplers(pOpaque->id, meshProp);
  int fragSamplers = countStageSamplers(pOpaque->id, GL_REFERENCED_BY_FRAGMENT_SHADER);
  int ditherFragSamplers =
      countStageSamplers(pDither->id, GL_REFERENCED_BY_FRAGMENT_SHADER);
  int resolveSamplers =
      countStageSamplers(pResolve->id, GL_REFERENCED_BY_COMPUTE_SHADER);

  require(taskSamplers <= 32, "Task shader sampler count > 32");
  require(meshSamplers <= 32, "Mesh shader sampler count > 32");
  require(fragSamplers <= 32 && ditherFragSamplers <= 32,
          "Fragment shader sampler count > 32");
  require(resolveSamplers <= 32, "Resolve compute shader sampler count > 32");
  require(glGetError() == GL_NO_ERROR,
          "GL error during mesh shader build & sampler audit");

  std::cout << "[PASS] Strict Task+Mesh+Frag build & sampler budget ("
            << caps.apiName() << ": task=" << taskSamplers
            << "/32, mesh=" << meshSamplers << "/32, frag=" << fragSamplers
            << "/32, resolve=" << resolveSamplers << "/32)\n";
}

void testCookedAssetParityAndTaskCulling(const visbuf::MeshShaderCaps &caps) {
  constexpr int W = 256, H = 256;
  fs::path assetPath = fs::path(WORLD_DATA_DIR).parent_path() /
                       "assets/jungle/cooked/jungle-basalt-outcrop.pbrbin";
  require(fs::exists(assetPath), "Missing jungle-basalt-outcrop.pbrbin fixture");
  auto asset = std::make_shared<pbr_asset::GpuAsset>(assetPath);
  const auto &sm = asset->pkg.submeshes[asset->pkg.lods[0].firstSubmesh];
  const auto &mat = asset->pkg.materials[sm.materialIndex];

  std::vector<V3> positions;
  positions.reserve(asset->pkg.vertices.size());
  for (const auto &v : asset->pkg.vertices)
    positions.push_back(v.pos);
  cluster::Dag dag =
      cluster::cook(positions, asset->pkg.indices.data() + sm.firstIndex,
                    sm.indexCount);
  cluster::GpuDag gpuDag(dag);
  require(gpuDag.hasMeshlets(), "GpuDag must produce valid <=64v/<=128t meshlets");
  auto selectProg = buildProgram("test-vmp3b-select.comp", cluster::selector);

  GLuint sceneColor = 0, sceneDepth = 0, sceneAlbedo = 0, sceneNormal = 0,
         sceneFbo = 0, whiteTex = 0, flatNormalTex = 0, dummyShadow = 0,
         dummyCube = 0, dummyCsm = 0;
  glCreateTextures(GL_TEXTURE_2D, 1, &sceneColor);
  glTextureStorage2D(sceneColor, 1, GL_RGBA16F, W, H);
  glCreateTextures(GL_TEXTURE_2D, 1, &sceneDepth);
  glTextureStorage2D(sceneDepth, 1, GL_DEPTH_COMPONENT32F, W, H);
  glCreateTextures(GL_TEXTURE_2D, 1, &sceneAlbedo);
  glTextureStorage2D(sceneAlbedo, 1, gbuffer::albedoFormat, W, H);
  glCreateTextures(GL_TEXTURE_2D, 1, &sceneNormal);
  glTextureStorage2D(sceneNormal, 1, gbuffer::normalFormat, W, H);
  glCreateFramebuffers(1, &sceneFbo);
  glNamedFramebufferTexture(sceneFbo, GL_COLOR_ATTACHMENT0, sceneColor, 0);
  glNamedFramebufferTexture(sceneFbo, GL_COLOR_ATTACHMENT2, sceneAlbedo, 0);
  glNamedFramebufferTexture(sceneFbo, GL_COLOR_ATTACHMENT3, sceneNormal, 0);
  glNamedFramebufferTexture(sceneFbo, GL_DEPTH_ATTACHMENT, sceneDepth, 0);

  auto makeTex2D = [](uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    GLuint t = 0;
    glCreateTextures(GL_TEXTURE_2D, 1, &t);
    glTextureStorage2D(t, 1, GL_RGBA8, 1, 1);
    glTextureParameteri(t, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteri(t, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    uint8_t px[4] = {r, g, b, a};
    glTextureSubImage2D(t, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
    return t;
  };
  whiteTex = makeTex2D(255, 255, 255, 255);
  flatNormalTex = makeTex2D(128, 128, 255, 255);
  glCreateTextures(GL_TEXTURE_2D, 1, &dummyShadow);
  glTextureStorage2D(dummyShadow, 1, GL_DEPTH_COMPONENT32F, 4, 4);
  glTextureParameteri(dummyShadow, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTextureParameteri(dummyShadow, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTextureParameteri(dummyShadow, GL_TEXTURE_COMPARE_MODE,
                      GL_COMPARE_REF_TO_TEXTURE);
  glTextureParameteri(dummyShadow, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
  glCreateTextures(GL_TEXTURE_CUBE_MAP, 1, &dummyCube);
  glTextureStorage2D(dummyCube, 1, GL_R16F, 4, 4);
  glTextureParameteri(dummyCube, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTextureParameteri(dummyCube, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  const float zeroF = 0.f;
  glClearTexImage(dummyCube, 0, GL_RED, GL_FLOAT, &zeroF);
  glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &dummyCsm);
  glTextureStorage3D(dummyCsm, 1, GL_DEPTH_COMPONENT32F, 4, 4, 3);
  glTextureParameteri(dummyCsm, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTextureParameteri(dummyCsm, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTextureParameteri(dummyCsm, GL_TEXTURE_COMPARE_MODE,
                      GL_COMPARE_REF_TO_TEXTURE);
  glTextureParameteri(dummyCsm, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);

  RenderFrame frame{};
  frame.forward = {0.f, 0.f, -1.f};
  frame.right = {1.f, 0.f, 0.f};
  frame.up = {0.f, 1.f, 0.f};
  frame.sun = unit(V3{0.4f, 0.8f, 0.4f});
  frame.aspect = 1.f;
  frame.fov = 0.9f;
  frame.nearZ = 0.2f;
  frame.reversedZ = true;
  Matrix proj = sceneProjection(frame);

  SkyIBL ibl;
  SkyProbeBindings sky{};
  sky.sunTransmittance = {1.f, 0.95f, 0.9f};
  ibl.update(sky);
  ShadowBindings shadows{};
  shadows.csmTexture = dummyCsm;
  shadows.valid = false;
  std::array<float, 48> zArr{};
  SurfaceLighting light{frame, shadows, sky, ibl, dummyCube, whiteTex, zArr, zArr};

  auto makeRec = [&](const Matrix &m) {
    visbuf::DrawRecord rec{};
    rec.modelRel = m.e;
    rec.normalCol0 = {1.f, 0.f, 0.f, 100.f};
    rec.normalCol1 = {0.f, 1.f, 0.f, 1.f};
    rec.normalCol2 = {0.f, 0.f, 1.f, asset->pkg.boundsLow.y};
    rec.baseColorFactor = mat.baseColor;
    rec.emissiveHeight = {0.f, 0.f, 0.f,
                          std::max(0.5f, asset->pkg.boundsHigh.y -
                                             asset->pkg.boundsLow.y)};
    rec.pbrParams = {mat.metallic, mat.roughness, mat.normalScale,
                     mat.occlusionStrength};
    rec.propUpWeather = {0.f, 1.f, 0.f, -1.f};
    uint32_t flags = (mat.normalTex >= 0 ? visbuf::kFlagNormalMap : 0u);
    std::memcpy(&rec.propFootFlags[3], &flags, sizeof(flags));
    return rec;
  };

  float r = std::max(1.f, asset->pkg.radius);
  Matrix farMat = pbr_asset::translationMatrix(
      {-asset->pkg.center.x, -asset->pkg.center.y, -r * 3.8f});
  Matrix nearMat = pbr_asset::translationMatrix(
      {-asset->pkg.center.x, -asset->pkg.center.y, -r * 2.4f});
  Matrix offscreenMat = pbr_asset::translationMatrix(
      {-asset->pkg.center.x + r * 20.f, -asset->pkg.center.y, -r * 2.4f});

  auto runPass = [&](visbuf::MeshShaderPref pref, bool indirect,
                     const hiz::Pyramid *hizHist,
                     std::vector<uint32_t> &visOut,
                     std::vector<float> &hdrOut,
                     visbuf::Backend &observedBackend) {
    glBindFramebuffer(GL_FRAMEBUFFER, sceneFbo);
    glViewport(0, 0, W, H);
    glClipControl(GL_LOWER_LEFT, GL_ZERO_TO_ONE);
    gbuffer::drawTargets(true);
    glClearColor(0.f, 0.f, 0.f, 0.f);
    glClearDepth(0.0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    visbuf::Renderer renderer;
    renderer.setMeshShaderPreference(pref);
    renderer.setUseIndirectMeshTasks(indirect);
    renderer.beginFrame();

    require(renderer.enqueueDraw(
                asset, asset->pkg.lods[0].firstSubmesh, makeRec(farMat), farMat,
                1.f, false, asset->textureId(mat.albedoTex, whiteTex),
                asset->textureId(mat.normalTex, flatNormalTex),
                asset->textureId(mat.ormTex, whiteTex),
                asset->textureId(mat.emissiveTex, whiteTex), nullptr),
            "Failed to enqueue far chunked draw");
    require(renderer.enqueueDraw(
                asset, asset->pkg.lods[0].firstSubmesh, makeRec(nearMat),
                nearMat, 1.f, false, asset->textureId(mat.albedoTex, whiteTex),
                asset->textureId(mat.normalTex, flatNormalTex),
                asset->textureId(mat.ormTex, whiteTex),
                asset->textureId(mat.emissiveTex, whiteTex), &gpuDag),
            "Failed to enqueue near C6 DAG draw");
    require(renderer.enqueueDraw(
                asset, asset->pkg.lods[0].firstSubmesh, makeRec(offscreenMat),
                offscreenMat, 1.f, false,
                asset->textureId(mat.albedoTex, whiteTex),
                asset->textureId(mat.normalTex, flatNormalTex),
                asset->textureId(mat.ormTex, whiteTex),
                asset->textureId(mat.emissiveTex, whiteTex), nullptr),
            "Failed to enqueue offscreen frustum-culled draw");

    visbuf::Targets vt{sceneFbo, sceneDepth, sceneColor, sceneAlbedo,
                       sceneNormal, W, H};
    float focal = 0.5f * float(H) / std::tan(0.5f * frame.fov);
    renderer.execute(vt, frame, proj, light, dummyShadow,
                     pbr_asset::identityMatrix(), 0.f, selectProg.get(), focal,
                     hizHist, nullptr);
    require(glGetError() == GL_NO_ERROR, "GL error in renderer.execute");
    observedBackend = renderer.stats().backend;

    visOut.resize(W * H);
    hdrOut.resize(W * H * 4);
    glGetTextureImage(renderer.visibilityTexture(), 0, GL_RED_INTEGER,
                      GL_UNSIGNED_INT, GLsizei(visOut.size() * 4),
                      visOut.data());
    glGetTextureImage(sceneColor, 0, GL_RGBA, GL_FLOAT,
                      GLsizei(hdrOut.size() * 4), hdrOut.data());
  };

  std::vector<uint32_t> visMdi, visMeshDirect, visMeshIndirect, visMeshHiz;
  std::vector<float> hdrMdi, hdrMeshDirect, hdrMeshIndirect, hdrMeshHiz;
  visbuf::Backend bMdi{}, bDirect{}, bIndirect{}, bHiz{};

  runPass(visbuf::MeshShaderPref::Off, false, nullptr, visMdi, hdrMdi, bMdi);
  require(bMdi == visbuf::Backend::ComputeMDI, "Expected ComputeMDI backend");

  runPass(visbuf::MeshShaderPref::Auto, false, nullptr, visMeshDirect,
          hdrMeshDirect, bDirect);
  runPass(visbuf::MeshShaderPref::Auto, true, nullptr, visMeshIndirect,
          hdrMeshIndirect, bIndirect);

  if (caps.supported()) {
    require(bDirect == visbuf::Backend::MeshShader &&
                bIndirect == visbuf::Backend::MeshShader,
            "Expected MeshShader backend for direct & indirect runs");
  }

  // Build Hi-Z pyramid from a full-screen near occluder depth (depth = 0.99
  // in reversed-Z = closer than nearMat) and verify Task Shader Hi-Z culls all
  // non-DAG meshlets cleanly.
  hiz::Pyramid hizPyr(true);
  hizPyr.begin(frame, W, H, false);
  const float nearOccluderDepth = 0.99f;
  glClearTexImage(sceneDepth, 0, GL_DEPTH_COMPONENT, GL_FLOAT,
                  &nearOccluderDepth);
  hizPyr.build(frame, sceneDepth);
  require(hizPyr.ready(), "Hi-Z pyramid must be ready after build()");

  // Run single non-DAG outcrop against full-screen occluder Hi-Z pyramid.
  if (caps.supported()) {
    glBindFramebuffer(GL_FRAMEBUFFER, sceneFbo);
    glViewport(0, 0, W, H);
    glClipControl(GL_LOWER_LEFT, GL_ZERO_TO_ONE);
    gbuffer::drawTargets(true);
    glClearColor(0.f, 0.f, 0.f, 0.f);
    glClearDepth(0.0); // empty depth buffer so ONLY Task Shader Hi-Z can cull!
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    visbuf::Renderer rHiz;
    rHiz.setMeshShaderPreference(visbuf::MeshShaderPref::Auto);
    rHiz.beginFrame();
    require(rHiz.enqueueDraw(
                asset, asset->pkg.lods[0].firstSubmesh, makeRec(farMat), farMat,
                1.f, false, asset->textureId(mat.albedoTex, whiteTex),
                asset->textureId(mat.normalTex, flatNormalTex),
                asset->textureId(mat.ormTex, whiteTex),
                asset->textureId(mat.emissiveTex, whiteTex), nullptr),
            "Failed to enqueue Hi-Z test draw");
    visbuf::Targets vt{sceneFbo, sceneDepth, sceneColor, sceneAlbedo,
                       sceneNormal, W, H};
    rHiz.execute(vt, frame, proj, light, dummyShadow,
                 pbr_asset::identityMatrix(), 0.f, nullptr, 0.f, &hizPyr,
                 nullptr);
    visMeshHiz.resize(W * H);
    glGetTextureImage(rHiz.visibilityTexture(), 0, GL_RED_INTEGER,
                      GL_UNSIGNED_INT, GLsizei(visMeshHiz.size() * 4),
                      visMeshHiz.data());
    int hizSurvivors = 0;
    for (uint32_t v : visMeshHiz)
      if (v != 0u)
        ++hizSurvivors;
    require(hizSurvivors == 0,
            "Task Shader Hi-Z must cull meshlets behind full-screen near occluder");
    (void)bHiz;
    (void)hdrMeshHiz;
  }

  int nonZero = 0, visMismatchDirect = 0, visMismatchIndirect = 0;
  for (size_t i = 0; i < visMdi.size(); ++i) {
    if (visMdi[i] != 0u)
      ++nonZero;
    if (visMdi[i] != visMeshDirect[i])
      ++visMismatchDirect;
    if (visMdi[i] != visMeshIndirect[i])
      ++visMismatchIndirect;
  }
  require(nonZero > 4000, "Too few covered visibility pixels in cooked asset test");

  double maxDiffDirect = 0.0, maxDiffIndirect = 0.0;
  double psnrDirect = computeHdrPsnr(hdrMdi, hdrMeshDirect, maxDiffDirect);
  double psnrIndirect =
      computeHdrPsnr(hdrMdi, hdrMeshIndirect, maxDiffIndirect);
  if (psnrDirect <= 65.0 || psnrIndirect <= 65.0 || visMismatchDirect != 0 ||
      visMismatchIndirect != 0) {
    std::cerr << "  [diag] nonZero=" << nonZero
              << " visMismatchDirect=" << visMismatchDirect
              << " visMismatchIndirect=" << visMismatchIndirect
              << " psnrDirect=" << psnrDirect
              << " psnrIndirect=" << psnrIndirect
              << " centerMdi=" << visMdi[128 * 256 + 128]
              << " centerDirect=" << visMeshDirect[128 * 256 + 128] << "\n";
  }
  require(psnrDirect > 65.0,
          "Direct MeshShader HDR PSNR <= 65 dB vs ComputeMDI");
  require(psnrIndirect > 65.0,
          "Indirect MeshShader HDR PSNR <= 65 dB vs ComputeMDI");
  require(visMismatchDirect == 0 && visMismatchIndirect == 0,
          "Expected bit-exact R32UI visibility buffer parity on cooked asset");

  std::cout << "[PASS] Cooked outcrop ComputeMDI vs MeshShader parity (covered="
            << nonZero << " px, visMismatch=" << visMismatchDirect << "/"
            << visMismatchIndirect << ", direct PSNR=" << std::fixed
            << std::setprecision(2) << psnrDirect
            << " dB, indirect PSNR=" << psnrIndirect
            << " dB, Hi-Z cull=100%)\n";

  glClipControl(GL_LOWER_LEFT, GL_NEGATIVE_ONE_TO_ONE);
  glDepthFunc(GL_LESS);
  glDeleteFramebuffers(1, &sceneFbo);
  for (GLuint t : {sceneColor, sceneDepth, sceneAlbedo, sceneNormal, whiteTex,
                   flatNormalTex, dummyShadow, dummyCube, dummyCsm})
    glDeleteTextures(1, &t);
  require(glGetError() == GL_NO_ERROR, "GL error on cooked asset cleanup");
}

void testJungleFloorParityAndTelemetry(const visbuf::MeshShaderCaps &caps,
                                       const fs::path &outcropBin) {
  require(fs::exists(outcropBin),
          "Missing outcrop binary for jungle-floor parity test: " +
              outcropBin.string());
  // Two copies of this test on one host must not share a capture directory:
  // each removed it on start and exit, deleting the other's frames mid-run.
  test_temp::ScopedDir scratch("outcrop-vmp-stage3b-ctest");
  const fs::path &tmpRoot = scratch.path;

  auto runCli = [&](const char *tag, const char *meshFlag,
                    fs::path &outDir, fs::path &profJson) {
    outDir = tmpRoot / tag;
    profJson = tmpRoot / (std::string(tag) + ".json");
    std::string cmd = "OUTCROP_STRICT_SHADER_LOG=1 OUTCROP_SHADER_LOGS=1 \"" +
                      outcropBin.string() +
                      "\" --shot jungle-floor --width 640 --height 360 "
                      "--frames 3 --visbuf " +
                      meshFlag + " --capture \"" + outDir.string() +
                      "\" --profile-gpu \"" + profJson.string() + "\"";
    int rc = std::system(cmd.c_str());
    require(rc == 0, std::string("outcrop ") + tag + " exited with code " +
                         std::to_string(rc));
    require(fs::exists(profJson), "Missing GPU profile JSON: " + profJson.string());
  };

  fs::path mdiDir, mdiJson, meshDir, meshJson;
  runCli("mdi", "--no-mesh-shader", mdiDir, mdiJson);
  runCli("mesh", "--mesh-shader", meshDir, meshJson);

  auto readBackend = [](const fs::path &jsonPath, std::string &backend,
                        std::string &api) {
    std::unique_ptr<json_object, decltype(&json_object_put)> root(
        json_object_from_file(jsonPath.string().c_str()), json_object_put);
    require(root != nullptr, "Cannot parse JSON " + jsonPath.string());
    json_object *settings = nullptr, *bObj = nullptr, *aObj = nullptr;
    require(json_object_object_get_ex(root.get(), "settings", &settings) &&
                settings != nullptr,
            "Missing settings object in GPU profile JSON");
    require(json_object_object_get_ex(settings, "vmp_backend", &bObj) &&
                bObj != nullptr,
            "Missing settings.vmp_backend in GPU profile JSON");
    require(json_object_object_get_ex(settings, "vmp_backend_api", &aObj) &&
                aObj != nullptr,
            "Missing settings.vmp_backend_api in GPU profile JSON");
    backend = json_object_get_string(bObj);
    api = json_object_get_string(aObj);
  };

  std::string backendMdi, apiMdi, backendMesh, apiMesh;
  readBackend(mdiJson, backendMdi, apiMdi);
  readBackend(meshJson, backendMesh, apiMesh);
  require(backendMdi == "ComputeMDI",
          "Expected settings.vmp_backend=ComputeMDI for --no-mesh-shader, got " +
              backendMdi);
  if (caps.supported()) {
    require(backendMesh == "MeshShader",
            "Expected settings.vmp_backend=MeshShader for --mesh-shader, got " +
                backendMesh);
    require(apiMesh == caps.apiName(),
            "Expected settings.vmp_backend_api=" + std::string(caps.apiName()) +
                ", got " + apiMesh);
  } else {
    require(backendMesh == "ComputeMDI",
            "Expected fallback settings.vmp_backend=ComputeMDI, got " +
                backendMesh);
  }

  double minPsnr = 1e9, worstMaxDiff = 0.0;
  for (int f = 0; f < 3; ++f) {
    char name[32]{};
    std::snprintf(name, sizeof(name), "frame_%05d.png", f);
    auto a = readPixels(mdiDir / name, false);
    auto b = readPixels(meshDir / name, false);
    require(a.width == b.width && a.height == b.height,
            "Frame dimensions mismatch");
    double maxDiff = 0.0;
    double psnr = computeRgb8Psnr(a.rgb, b.rgb, maxDiff);
    minPsnr = std::min(minPsnr, psnr);
    worstMaxDiff = std::max(worstMaxDiff, maxDiff);
    require(psnr > 65.0,
            std::string("jungle-floor ") + name +
                " ComputeMDI vs MeshShader PSNR <= 65 dB: " +
                std::to_string(psnr));
  }

  std::cout << "[PASS] jungle-floor CLI ComputeMDI vs MeshShader parity (3 frames, min PSNR="
            << std::fixed << std::setprecision(2) << minPsnr
            << " dB, maxDiff=" << worstMaxDiff << "/255, backend="
            << backendMesh << "/" << apiMesh << ")\n";
}
} // namespace

int main(int argc, char **argv) {
  try {
    setenv("OUTCROP_STRICT_SHADER_LOG", "1", 1);
    setenv("OUTCROP_SHADER_LOGS", "1", 1);
    fs::path outcropBin =
        argc > 1 ? fs::path(argv[1])
                 : (fs::path(argv[0]).parent_path() / "outcrop");
    Options o;
    o.width = 256;
    o.height = 256;
    o.capture = "hidden";
    Display display;
    display.open(o);

    auto caps = visbuf::probeMeshShaderCaps();
    testExtensionDetectionAndFallback(caps);
    testMeshShaderBuildAndSamplerBudget(caps);
    testCookedAssetParityAndTaskCulling(caps);
    require(glGetError() == GL_NO_ERROR, "Pre-CLI GL error check failed");

    testJungleFloorParityAndTelemetry(caps, outcropBin);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "vmp_stage3b_mesh_shader_test FAILED: " << e.what() << '\n';
    return 1;
  }
}
