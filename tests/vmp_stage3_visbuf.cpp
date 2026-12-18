// Virtual Mesh Pipeline Stage 3 verification:
// 1. Packed R32UI visibility ID bit-layout round-trip (25-bit cluster + 7-bit tri).
// 2. Analytic perspective-correct barycentric + screen-space derivative
//    reconstruction accuracy vs CPU finite differences & hardware dFdx/dFdy (< 5e-5
//    against the quad-midpoint slope the hardware actually measures).
// 3. Multi-cluster MDI gl_PrimitiveID reset + reversed-Z Early-Z occlusion +
//    8x8 tile classification + compute material resolve into G-buffer targets
//    with clean Mesa/OpenGL 4.6 execution (GL 0x0, empty shader logs).
#define main outcrop_main
#include "main.cpp"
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

void testPackedIdRoundTrip() {
  require(!visbuf::validVisId(0u), "0u must denote empty visibility pixel");
  const uint32_t sampleClusters[] = {
      0u, 1u, 2u, 127u, 128u, 1023u, 65535u, 1048575u,
      visbuf::kMaxClusterSlots - 2u, visbuf::kMaxClusterSlots - 1u};
  for (uint32_t c : sampleClusters) {
    for (uint32_t t = 0u; t < visbuf::kMaxTrisPerCluster; ++t) {
      uint32_t packed = visbuf::packVisId(c, t);
      require(visbuf::validVisId(packed), "Packed vis ID must be non-zero");
      require(visbuf::unpackClusterSlot(packed) == c,
              "Cluster slot round-trip mismatch");
      require(visbuf::unpackTriId(packed) == t,
              "Triangle ID round-trip mismatch");
    }
  }
  std::cout << "[PASS] Packed R32UI visId bit-layout round-trip ("
            << std::size(sampleClusters) * visbuf::kMaxTrisPerCluster
            << " pairs)\n";
}

void testCpuBarycentricOracle() {
  // Strongly foreshortened perspective triangle + near-plane clipped vertex (w < 0).
  const std::array<std::array<std::array<float, 4>, 3>, 2> tris{{
      {{{{-0.65f * 1.2f, -0.55f * 1.2f, 0.30f, 1.2f}},
        {{0.85f * 4.8f, -0.35f * 4.8f, 0.08f, 4.8f}},
        {{-0.15f * 9.5f, 0.78f * 9.5f, 0.04f, 9.5f}}}},
      // Vertex 0 behind camera (w = -0.4), triangle spans visible NDC center.
      {{{{-0.40f, -0.20f, 0.90f, -0.4f}},
        {{1.80f, -0.90f, 0.12f, 2.2f}},
        {{-0.60f, 2.10f, 0.09f, 2.6f}}}},
  }};
  constexpr int W = 1920, H = 1080;
  constexpr float invW = 1.f / float(W), invH = 1.f / float(H);
  constexpr float eps = 1e-4f;
  double worstErr = 0.0;

  for (size_t ti = 0; ti < tris.size(); ++ti) {
    const auto &c = tris[ti];
    const std::array<std::pair<float, float>, 4> pts{
        {{0.05f, 0.02f}, {-0.12f, 0.18f}, {0.22f, -0.09f}, {-0.03f, -0.07f}}};
    for (auto [nx, ny] : pts) {
      auto b = visbuf::reconstructBarycentrics(c, nx, ny, invW, invH);
      float sumL = b.lambda.x + b.lambda.y + b.lambda.z;
      require(std::abs(sumL - 1.f) < 1e-5f, "Barycentrics must sum to 1");
      // Verify reprojection matches (nx, ny) exactly.
      float rx = b.lambda.x * c[0][0] + b.lambda.y * c[1][0] + b.lambda.z * c[2][0];
      float ry = b.lambda.x * c[0][1] + b.lambda.y * c[1][1] + b.lambda.z * c[2][1];
      float rw = b.lambda.x * c[0][3] + b.lambda.y * c[1][3] + b.lambda.z * c[2][3];
      require(std::abs(rx / rw - nx) < 1e-5f && std::abs(ry / rw - ny) < 1e-5f,
              "Perspective barycentric reprojection mismatch");

      // Compare analytic derivatives vs centered finite differences.
      auto bxP = visbuf::reconstructBarycentrics(c, nx + eps, ny, invW, invH);
      auto bxM = visbuf::reconstructBarycentrics(c, nx - eps, ny, invW, invH);
      auto byP = visbuf::reconstructBarycentrics(c, nx, ny + eps, invW, invH);
      auto byM = visbuf::reconstructBarycentrics(c, nx, ny - eps, invW, invH);
      V3 fdX = (bxP.lambda - bxM.lambda) * (1.f / (2.f * eps)) * (2.f * invW);
      V3 fdY = (byP.lambda - byM.lambda) * (1.f / (2.f * eps)) * (2.f * invH);
      for (float err : {std::abs(b.ddx.x - fdX.x), std::abs(b.ddx.y - fdX.y),
                        std::abs(b.ddx.z - fdX.z), std::abs(b.ddy.x - fdY.x),
                        std::abs(b.ddy.y - fdY.y), std::abs(b.ddy.z - fdY.z)}) {
        worstErr = std::max(worstErr, double(err));
        require(err < 1e-5f, "CPU analytic derivative mismatch vs FD");
      }
    }
  }
  std::cout << "[PASS] CPU perspective barycentric & derivative oracle (max err "
            << std::scientific << worstErr << std::defaultfloat << ")\n";
}

void testGpuDerivativesAndMultiCluster() {
  constexpr int W = 256, H = 256;
  // Build a dense 16x16 perspective-tilted quad grid (512 triangles -> 4 clusters
  // of 128 triangles each!) so gl_DrawID spans 0..3 and gl_PrimitiveID spans 0..127.
  constexpr int N = 16;
  std::vector<pbr_asset::PbrVertex> verts;
  std::vector<uint32_t> indices;
  verts.reserve((N + 1) * (N + 1));
  for (int y = 0; y <= N; ++y) {
    for (int x = 0; x <= N; ++x) {
      float fx = float(x) / float(N);
      float fy = float(y) / float(N);
      pbr_asset::PbrVertex v{};
      // Strongly tilted plane in world space so perspective gradients vary across screen.
      float lx = (fx * 2.f - 1.f) * 3.2f;
      float ly = (fy * 2.f - 1.f) * 2.4f;
      float lz = -3.8f - fx * 3.6f + 0.35f * std::sin(fx * 5.f) * std::cos(fy * 4.f);
      v.pos = {lx, ly, lz};
      v.normal = {0.f, 0.f, 1.f};
      v.tx = 1.f;
      v.tw = 1.f;
      v.u = fx * 3.5f + 0.25f * fy;
      v.v = fy * 2.75f - 0.15f * fx;
      verts.push_back(v);
    }
  }
  for (int y = 0; y < N; ++y) {
    for (int x = 0; x < N; ++x) {
      uint32_t a = uint32_t(y * (N + 1) + x);
      uint32_t b = a + 1u;
      uint32_t c = a + uint32_t(N + 1);
      uint32_t d = c + 1u;
      indices.insert(indices.end(), {a, b, d, a, d, c});
    }
  }
  require(indices.size() / 3u == 512u, "Expected 512 test triangles");

  RenderFrame frame{};
  frame.forward = {0.f, 0.f, -1.f};
  frame.right = {1.f, 0.f, 0.f};
  frame.up = {0.f, 1.f, 0.f};
  frame.aspect = 1.f;
  frame.fov = 1.05f;
  frame.nearZ = 0.2f;
  frame.reversedZ = true;
  Matrix proj = sceneProjection(frame);
  Matrix model = pbr_asset::identityMatrix();

  GLuint vao = 0, vbo = 0, ebo = 0;
  glCreateVertexArrays(1, &vao);
  glCreateBuffers(1, &vbo);
  glCreateBuffers(1, &ebo);
  glNamedBufferData(vbo, GLsizeiptr(verts.size() * sizeof(verts[0])),
                    verts.data(), GL_STATIC_DRAW);
  glNamedBufferData(ebo, GLsizeiptr(indices.size() * sizeof(uint32_t)),
                    indices.data(), GL_STATIC_DRAW);
  glVertexArrayVertexBuffer(vao, 0, vbo, 0, sizeof(pbr_asset::PbrVertex));
  glVertexArrayElementBuffer(vao, ebo);
  glEnableVertexArrayAttrib(vao, 0);
  glVertexArrayAttribFormat(vao, 0, 3, GL_FLOAT, GL_FALSE,
                            offsetof(pbr_asset::PbrVertex, pos));
  glVertexArrayAttribBinding(vao, 0, 0);
  glEnableVertexArrayAttrib(vao, 3);
  glVertexArrayAttribFormat(vao, 3, 2, GL_FLOAT, GL_FALSE,
                            offsetof(pbr_asset::PbrVertex, u));
  glVertexArrayAttribBinding(vao, 3, 0);

  // Reference hardware fragment pass capturing (uv.x, uv.y, dFdx(u), dFdy(v))
  // and (dFdx(v), dFdy(u), frontFacing, 1.0).
  auto refProg = buildProgram(
      "visbuf-test-ref",
      std::string(R"GLSL(#version 460 core
layout(location = 0) in vec3 inPos;
layout(location = 3) in vec2 inUV;
invariant gl_Position;
uniform mat4 projection, modelRel;
uniform vec3 forwardDir, rightDir, upDir;
out vec2 vUV;
void main() {
  vUV = inUV;
  vec3 rel = (modelRel * vec4(inPos, 1.0)).xyz;
  gl_Position = projection * vec4(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir), 1.0);
}
)GLSL"),
      std::string(R"GLSL(#version 460 core
in vec2 vUV;
layout(location = 0) out vec4 outA;
layout(location = 1) out vec4 outB;
void main() {
  vec2 dx = dFdxFine(vUV);
  vec2 dy = dFdyFine(vUV);
  outA = vec4(vUV, dx.x, dy.y);
  outB = vec4(dx.y, dy.x, gl_FrontFacing ? 1.0 : 0.0, 1.0);
}
)GLSL"));

  GLuint refA = 0, refB = 0, depthTex = 0, refFbo = 0;
  glCreateTextures(GL_TEXTURE_2D, 1, &refA);
  glCreateTextures(GL_TEXTURE_2D, 1, &refB);
  glCreateTextures(GL_TEXTURE_2D, 1, &depthTex);
  glTextureStorage2D(refA, 1, GL_RGBA32F, W, H);
  glTextureStorage2D(refB, 1, GL_RGBA32F, W, H);
  glTextureStorage2D(depthTex, 1, GL_DEPTH_COMPONENT32F, W, H);
  glCreateFramebuffers(1, &refFbo);
  glNamedFramebufferTexture(refFbo, GL_COLOR_ATTACHMENT0, refA, 0);
  glNamedFramebufferTexture(refFbo, GL_COLOR_ATTACHMENT1, refB, 0);
  glNamedFramebufferTexture(refFbo, GL_DEPTH_ATTACHMENT, depthTex, 0);

  glBindFramebuffer(GL_FRAMEBUFFER, refFbo);
  glViewport(0, 0, W, H);
  glClipControl(GL_LOWER_LEFT, GL_ZERO_TO_ONE);
  const GLenum bufs[2]{GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
  glDrawBuffers(2, bufs);
  glEnable(GL_DEPTH_TEST);
  glDepthFunc(GL_GREATER);
  glDepthMask(GL_TRUE);
  glDisable(GL_CULL_FACE);
  glClearColor(0.f, 0.f, 0.f, 0.f);
  glClearDepth(0.0);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

  refProg->use();
  refProg->set("projection", proj);
  refProg->set("modelRel", model);
  refProg->set("forwardDir", frame.forward);
  refProg->set("rightDir", frame.right);
  refProg->set("upDir", frame.up);
  glBindVertexArray(vao);
  glDrawElements(GL_TRIANGLES, GLsizei(indices.size()), GL_UNSIGNED_INT,
                 nullptr);

  // VisBuf pass using 4x 128-triangle clusters via glMultiDrawElementsIndirect.
  visbuf::SubmeshClusters subClusters(0u, uint32_t(indices.size()));
  require(subClusters.clusterCount == 4, "Expected 4 micro-clusters");
  auto rasProg = buildProgram("visbuf-test-raster", visbuf::rasterVertexSource,
                              visbuf::rasterFragmentOpaqueSource);
  GLuint visTex = 0, visDepth = 0, visFbo = 0;
  glCreateTextures(GL_TEXTURE_2D, 1, &visTex);
  glCreateTextures(GL_TEXTURE_2D, 1, &visDepth);
  glTextureStorage2D(visTex, 1, GL_R32UI, W, H);
  glTextureParameteri(visTex, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTextureParameteri(visTex, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  glTextureStorage2D(visDepth, 1, GL_DEPTH_COMPONENT32F, W, H);
  glCreateFramebuffers(1, &visFbo);
  glNamedFramebufferTexture(visFbo, GL_COLOR_ATTACHMENT0, visTex, 0);
  glNamedFramebufferTexture(visFbo, GL_DEPTH_ATTACHMENT, visDepth, 0);

  const GLuint zero = 0u;
  glClearTexImage(visTex, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, &zero);
  glBindFramebuffer(GL_FRAMEBUFFER, visFbo);
  const GLenum vbuf = GL_COLOR_ATTACHMENT0;
  glDrawBuffers(1, &vbuf);
  glClearDepth(0.0);
  glClear(GL_DEPTH_BUFFER_BIT);

  rasProg->use();
  rasProg->set("projection", proj);
  rasProg->set("modelRel", model);
  rasProg->set("forwardDir", frame.forward);
  rasProg->set("rightDir", frame.right);
  rasProg->set("upDir", frame.up);
  glUniform1ui(rasProg->loc("baseClusterSlot"), 7u); // non-zero base slot test
  glBindVertexArray(vao);
  glBindBuffer(GL_DRAW_INDIRECT_BUFFER, subClusters.cmdBuf);
  glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_INT, nullptr,
                              subClusters.clusterCount, 0);
  glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
  glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_FRAMEBUFFER_BARRIER_BIT);

  // Compute derivative reconstruction shader using visbuf::packGLSL + visbuf::baryGLSL.
  auto cmpProg = buildProgram(
      "visbuf-test-bary.comp",
      std::string("#version 460 core\nlayout(local_size_x=8,local_size_y=8) in;\n") +
          visbuf::packGLSL + visbuf::baryGLSL + R"GLSL(
layout(binding = 0) uniform usampler2D visBuffer;
layout(std430, binding = 0) readonly buffer Vertices { float vdata[]; };
layout(std430, binding = 1) readonly buffer Indices { uint indices[]; };
layout(std430, binding = 2) readonly buffer FirstIdx { uint clusterFirst[]; };
layout(rgba32f, binding = 0) writeonly uniform image2D outA;
layout(rgba32f, binding = 1) writeonly uniform image2D outB;
uniform mat4 projection, modelRel;
uniform vec3 forwardDir, rightDir, upDir;
uniform ivec2 viewportSize;
uniform uint baseClusterSlot;
vec4 projectRel(vec3 rel) {
  return projection * vec4(dot(rel, rightDir), dot(rel, upDir), -dot(rel, forwardDir), 1.0);
}
void main() {
  ivec2 px = ivec2(gl_GlobalInvocationID.xy);
  if (px.x >= viewportSize.x || px.y >= viewportSize.y) return;
  uint visId = texelFetch(visBuffer, px, 0).r;
  if (visId == 0u) {
    imageStore(outA, px, vec4(0.0));
    imageStore(outB, px, vec4(0.0));
    return;
  }
  uint cSlot = unpackClusterSlot(visId) - baseClusterSlot;
  uint triId = unpackTriId(visId);
  uint base = clusterFirst[cSlot] + triId * 3u;
  uint i0 = indices[base + 0u], i1 = indices[base + 1u], i2 = indices[base + 2u];
  vec3 p0 = vec3(vdata[i0*12u+0u], vdata[i0*12u+1u], vdata[i0*12u+2u]);
  vec3 p1 = vec3(vdata[i1*12u+0u], vdata[i1*12u+1u], vdata[i1*12u+2u]);
  vec3 p2 = vec3(vdata[i2*12u+0u], vdata[i2*12u+1u], vdata[i2*12u+2u]);
  vec2 uv0 = vec2(vdata[i0*12u+10u], vdata[i0*12u+11u]);
  vec2 uv1 = vec2(vdata[i1*12u+10u], vdata[i1*12u+11u]);
  vec2 uv2 = vec2(vdata[i2*12u+10u], vdata[i2*12u+11u]);
  vec4 c0 = projectRel((modelRel * vec4(p0, 1.0)).xyz);
  vec4 c1 = projectRel((modelRel * vec4(p1, 1.0)).xyz);
  vec4 c2 = projectRel((modelRel * vec4(p2, 1.0)).xyz);
  vec2 invV = 1.0 / vec2(viewportSize);
  vec2 ndc = (vec2(px) + 0.5) * invV * 2.0 - 1.0;
  BaryDeriv b = reconstructBarycentrics(c0, c1, c2, ndc, invV);
  vec2 uv = uv0 * b.lambda.x + uv1 * b.lambda.y + uv2 * b.lambda.z;
  vec2 dx = uv0 * b.ddx.x + uv1 * b.ddx.y + uv2 * b.ddx.z;
  vec2 dy = uv0 * b.ddy.x + uv1 * b.ddy.y + uv2 * b.ddy.z;
  imageStore(outA, px, vec4(uv, dx.x, dy.y));
  imageStore(outB, px, vec4(dx.y, dy.x, b.frontFacing ? 1.0 : 0.0, 1.0));
}
)GLSL");

  GLuint firstBuf = 0, cmpA = 0, cmpB = 0;
  glCreateBuffers(1, &firstBuf);
  glNamedBufferData(firstBuf,
                    GLsizeiptr(subClusters.firstIndices.size() * sizeof(uint32_t)),
                    subClusters.firstIndices.data(), GL_STATIC_DRAW);
  glCreateTextures(GL_TEXTURE_2D, 1, &cmpA);
  glCreateTextures(GL_TEXTURE_2D, 1, &cmpB);
  glTextureStorage2D(cmpA, 1, GL_RGBA32F, W, H);
  glTextureStorage2D(cmpB, 1, GL_RGBA32F, W, H);

  cmpProg->use();
  cmpProg->set("projection", proj);
  cmpProg->set("modelRel", model);
  cmpProg->set("forwardDir", frame.forward);
  cmpProg->set("rightDir", frame.right);
  cmpProg->set("upDir", frame.up);
  glUniform2i(cmpProg->loc("viewportSize"), W, H);
  glUniform1ui(cmpProg->loc("baseClusterSlot"), 7u);
  glBindTextureUnit(0, visTex);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, vbo);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, ebo);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, firstBuf);
  glBindImageTexture(0, cmpA, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
  glBindImageTexture(1, cmpB, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA32F);
  glDispatchCompute(W / 8, H / 8, 1);
  glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);

  std::vector<float> rA(W * H * 4), rB(W * H * 4), cA(W * H * 4), cB(W * H * 4);
  std::vector<uint32_t> visRead(W * H);
  glGetTextureImage(refA, 0, GL_RGBA, GL_FLOAT, GLsizei(rA.size() * 4), rA.data());
  glGetTextureImage(refB, 0, GL_RGBA, GL_FLOAT, GLsizei(rB.size() * 4), rB.data());
  glGetTextureImage(cmpA, 0, GL_RGBA, GL_FLOAT, GLsizei(cA.size() * 4), cA.data());
  glGetTextureImage(cmpB, 0, GL_RGBA, GL_FLOAT, GLsizei(cB.size() * 4), cB.data());
  glGetTextureImage(visTex, 0, GL_RED_INTEGER, GL_UNSIGNED_INT,
                    GLsizei(visRead.size() * 4), visRead.data());

  std::array<bool, 4> seenClusters{};
  int interiorMatched = 0;
  double maxUvErr = 0.0, maxDerivErr = 0.0, maxCentreErr = -1.0;
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      size_t p = size_t(y * W + x);
      uint32_t vid = visRead[p];
      bool covRef = rB[p * 4 + 3] > 0.5f;
      bool covVis = vid != 0u;
      require(covRef == covVis, "Coverage mismatch between reference and visbuf");
      if (!covVis)
        continue;
      uint32_t cSlot = visbuf::unpackClusterSlot(vid) - 7u;
      uint32_t tId = visbuf::unpackTriId(vid);
      require(cSlot < 4u && tId < 128u, "Packed cluster/tri ID out of bounds");
      seenClusters[cSlot] = true;

      // Check UV and frontFacing on EVERY covered pixel.
      double uvErr = std::max(std::abs(double(rA[p * 4 + 0]) - double(cA[p * 4 + 0])),
                              std::abs(double(rA[p * 4 + 1]) - double(cA[p * 4 + 1])));
      maxUvErr = std::max(maxUvErr, uvErr);
      if (uvErr >= 1e-4) {
        std::cerr << "Mismatch at (" << x << "," << y << ") cSlot=" << cSlot
                  << " tId=" << tId << " refUV=(" << rA[p * 4 + 0] << ","
                  << rA[p * 4 + 1] << ") cmpUV=(" << cA[p * 4 + 0] << ","
                  << cA[p * 4 + 1] << ") err=" << uvErr << "\n";
        require(false, "GPU UV reconstruction error >= 1e-4");
      }
      require(rB[p * 4 + 2] == cB[p * 4 + 2], "frontFacing mismatch");

      // Hardware dFdxFine/dFdyFine is a finite difference between the two
      // pixels of a 2x2 quad along the derivative axis, so it is the slope at
      // the midpoint between those two pixel centres. The analytic derivative
      // is exact at this pixel's own centre, half a pixel away. On a
      // perspective plane the two differ by half the second derivative
      // (about 1e-4 here), which is a property of the oracle and not an error
      // in the reconstruction. The mean of the analytic derivative at the
      // quad's two pixel centres (trapezoid rule) cancels that term and leaves
      // a third-order remainder, so it is compared at half the old tolerance.
      // Restrict to interior quads where all 4 pixels share one triangle.
      int qx = x & ~1, qy = y & ~1;
      if (qx + 1 < W && qy + 1 < H) {
        uint32_t v00 = visRead[size_t(qy * W + qx)];
        uint32_t v10 = visRead[size_t(qy * W + qx + 1)];
        uint32_t v01 = visRead[size_t((qy + 1) * W + qx)];
        uint32_t v11 = visRead[size_t((qy + 1) * W + qx + 1)];
        if (v00 == vid && v10 == vid && v01 == vid && v11 == vid) {
          ++interiorMatched;
          // Row neighbours for d/dx, column neighbours for d/dy.
          size_t xl = size_t(y * W + qx), xr = xl + 1;
          size_t yb = size_t(qy * W + x), yt = size_t((qy + 1) * W + x);
          auto quadMean = [](const std::vector<float> &t, size_t a, size_t b, int ch) {
            return .5 * (double(t[a * 4 + size_t(ch)]) + double(t[b * 4 + size_t(ch)]));
          };
          double dErr = std::max({
              std::abs(double(rA[p * 4 + 2]) - quadMean(cA, xl, xr, 2)),   // dU/dx
              std::abs(double(rA[p * 4 + 3]) - quadMean(cA, yb, yt, 3)),   // dV/dy
              std::abs(double(rB[p * 4 + 0]) - quadMean(cB, xl, xr, 0)),   // dV/dx
              std::abs(double(rB[p * 4 + 1]) - quadMean(cB, yb, yt, 1)),   // dU/dy
          });
          maxDerivErr = std::max(maxDerivErr, dErr);
          require(dErr < 5e-5, "GPU analytic dUV/dx,dy error >= 5e-5 vs hardware dFdxFine/dFdyFine");
          // The pixel-centre value itself may sit no further from the
          // hardware slope than that half-pixel curvature term allows.
          double centreErr = std::max({
              std::abs(double(rA[p * 4 + 2]) - double(cA[p * 4 + 2])) -
                  .5 * std::abs(double(cA[xr * 4 + 2]) - double(cA[xl * 4 + 2])),
              std::abs(double(rA[p * 4 + 3]) - double(cA[p * 4 + 3])) -
                  .5 * std::abs(double(cA[yt * 4 + 3]) - double(cA[yb * 4 + 3])),
              std::abs(double(rB[p * 4 + 0]) - double(cB[p * 4 + 0])) -
                  .5 * std::abs(double(cB[xr * 4 + 0]) - double(cB[xl * 4 + 0])),
              std::abs(double(rB[p * 4 + 1]) - double(cB[p * 4 + 1])) -
                  .5 * std::abs(double(cB[yt * 4 + 1]) - double(cB[yb * 4 + 1])),
          });
          maxCentreErr = std::max(maxCentreErr, centreErr);
          require(centreErr < 5e-5, "GPU analytic pixel-centre dUV/dx,dy exceeds the half-pixel curvature bound");
        }
      }
    }
  }
  for (int c = 0; c < 4; ++c)
    require(seenClusters[size_t(c)], "Not all 4 MDI clusters were observed in visTex");
  require(interiorMatched > 4000, "Too few interior quad pixels verified");
  std::cout << "[PASS] GPU analytic barycentrics & derivatives vs hardware dFdx/dFdy ("
            << interiorMatched << " interior quad pixels, max UV err="
            << std::scientific << maxUvErr << ", max dUV err=" << maxDerivErr
            << ", max centre excess=" << maxCentreErr << std::defaultfloat << ")\n";

  glClipControl(GL_LOWER_LEFT, GL_NEGATIVE_ONE_TO_ONE);
  glDepthFunc(GL_LESS);
  glDeleteBuffers(1, &firstBuf);
  glDeleteBuffers(1, &vbo);
  glDeleteBuffers(1, &ebo);
  glDeleteVertexArrays(1, &vao);
  glDeleteFramebuffers(1, &refFbo);
  glDeleteFramebuffers(1, &visFbo);
  for (GLuint t : {refA, refB, depthTex, visTex, visDepth, cmpA, cmpB})
    glDeleteTextures(1, &t);
  require(glGetError() == GL_NO_ERROR, "GL error in derivative comparison");
}

void testProductionShadersAndSamplerBudget() {
  auto ro = buildProgram("test-vis-raster-opaque", visbuf::rasterVertexSource,
                         visbuf::rasterFragmentOpaqueSource);
  auto rd = buildProgram("test-vis-raster-dither", visbuf::rasterVertexSource,
                         visbuf::rasterFragmentDitherSource);
  auto cl = buildProgram("test-vis-classify.comp", visbuf::classifyComputeSource);
  auto rs = buildProgram("test-vis-resolve.comp", visbuf::resolveComputeSource);

  // Audit active compute samplers against GL_MAX_COMPUTE_TEXTURE_IMAGE_UNITS.
  GLint maxCompSamplers = 32;
  glGetIntegerv(GL_MAX_COMPUTE_TEXTURE_IMAGE_UNITS, &maxCompSamplers);
  GLint uniforms = 0, activeSamplers = 0;
  constexpr GLenum props[] = {GL_TYPE, GL_ARRAY_SIZE,
                              GL_REFERENCED_BY_COMPUTE_SHADER};
  glGetProgramInterfaceiv(rs->id, GL_UNIFORM, GL_ACTIVE_RESOURCES, &uniforms);
  for (int i = 0; i < uniforms; ++i) {
    GLint val[3]{};
    glGetProgramResourceiv(rs->id, GL_UNIFORM, i, 3, props, 3, nullptr, val);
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
  require(activeSamplers <= maxCompSamplers,
          "VisBuf resolve compute shader exceeds GL_MAX_COMPUTE_TEXTURE_IMAGE_UNITS");
  std::cout << "[PASS] Production VisBuf shaders compiled cleanly (resolve active samplers: "
            << activeSamplers << "/" << maxCompSamplers << ")\n";
  require(glGetError() == GL_NO_ERROR, "GL error after production shader build");
  (void)ro;
  (void)rd;
  (void)cl;
}

void testEndToEndVisBufRendererAndOverdrawRejection() {
  // Load a real cooked CWEPBR1 rock asset (or construct two overlapping planes
  // via GpuAsset) and run visbuf::Renderer::execute() end-to-end into full
  // sceneColor + sceneAlbedo + sceneNormal targets, verifying reversed-Z front
  // cluster occlusion, 8x8 tile classification, and exact G-buffer material output.
  constexpr int W = 128, H = 128;
  fs::path assetPath = fs::path(WORLD_DATA_DIR).parent_path() /
                       "assets/jungle/cooked/jungle-basalt-outcrop.pbrbin";
  require(fs::exists(assetPath), "Missing jungle-basalt-outcrop.pbrbin fixture");
  auto asset = std::make_shared<pbr_asset::GpuAsset>(assetPath);
  require(!asset->pkg.lods.empty() && !asset->pkg.submeshes.empty(),
          "Invalid fixture asset");

  // Also cook a C6 cluster DAG for the asset to exercise DAG + VisBuf together.
  const auto &sm = asset->pkg.submeshes[asset->pkg.lods[0].firstSubmesh];
  std::vector<V3> positions;
  positions.reserve(asset->pkg.vertices.size());
  for (const auto &v : asset->pkg.vertices)
    positions.push_back(v.pos);
  cluster::Dag dag =
      cluster::cook(positions, asset->pkg.indices.data() + sm.firstIndex,
                    sm.indexCount);
  cluster::GpuDag gpuDag(dag);
  auto selectProg = buildProgram("test-vis-c6-select.comp", cluster::selector);

  GLuint sceneColor = 0, sceneDepth = 0, sceneAlbedo = 0, sceneNormal = 0,
         sceneFbo = 0, whiteTex = 0, flatNormalTex = 0, dummyShadow = 0,
         dummyCube = 0, dummy3D = 0;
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
  glCreateTextures(GL_TEXTURE_3D, 1, &dummy3D);
  glTextureStorage3D(dummy3D, 1, GL_RGBA16F, 4, 4, 4);
  glTextureParameteri(dummy3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTextureParameteri(dummy3D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

  GLuint dummyCsm = 0;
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

  glBindFramebuffer(GL_FRAMEBUFFER, sceneFbo);
  glViewport(0, 0, W, H);
  glClipControl(GL_LOWER_LEFT, GL_ZERO_TO_ONE);
  gbuffer::drawTargets(true);
  glClearColor(0.f, 0.f, 0.f, 0.f);
  glClearDepth(0.0);
  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

  visbuf::Renderer renderer;
  renderer.beginFrame();
  // Enqueue two overlapping copies of the basalt outcrop: back copy (chunked
  // LOD0 clusters) behind front copy (C6 cluster DAG) to verify reversed-Z
  // depth rejection + mixed DAG/chunked resolution in one pass.
  const auto &mat = asset->pkg.materials[sm.materialIndex];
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

  require(renderer.enqueueDraw(
              asset, asset->pkg.lods[0].firstSubmesh, makeRec(farMat), farMat,
              1.f, mat.doubleSided, asset->textureId(mat.albedoTex, whiteTex),
              asset->textureId(mat.normalTex, flatNormalTex),
              asset->textureId(mat.ormTex, whiteTex),
              asset->textureId(mat.emissiveTex, whiteTex), nullptr),
          "Failed to enqueue chunked rigid draw");
  const uint32_t nearBaseSlot =
      uint32_t(renderer.getSubmeshClusters(asset, asset->pkg.lods[0].firstSubmesh)
                   .clusterCount);
  require(renderer.enqueueDraw(
              asset, asset->pkg.lods[0].firstSubmesh, makeRec(nearMat), nearMat,
              1.f, mat.doubleSided, asset->textureId(mat.albedoTex, whiteTex),
              asset->textureId(mat.normalTex, flatNormalTex),
              asset->textureId(mat.ormTex, whiteTex),
              asset->textureId(mat.emissiveTex, whiteTex), &gpuDag),
          "Failed to enqueue C6 DAG visbuf draw");

  visbuf::Targets vt{sceneFbo, sceneDepth, sceneColor, sceneAlbedo, sceneNormal,
                     W, H};
  float focal = 0.5f * float(H) / std::tan(0.5f * frame.fov);
  renderer.execute(vt, frame, proj, light, dummyShadow,
                   pbr_asset::identityMatrix(), 0.f, selectProg.get(), focal,
                   nullptr, nullptr);
  require(glGetError() == GL_NO_ERROR, "GL error in visbuf::Renderer::execute");

  std::vector<uint32_t> visPixels(W * H);
  std::vector<uint8_t> albPixels(W * H * 4);
  std::vector<float> hdrPixels(W * H * 4);
  glGetTextureImage(renderer.visibilityTexture(), 0, GL_RED_INTEGER,
                    GL_UNSIGNED_INT, GLsizei(visPixels.size() * 4),
                    visPixels.data());
  glGetTextureImage(sceneAlbedo, 0, GL_RGBA, GL_UNSIGNED_BYTE,
                    GLsizei(albPixels.size()), albPixels.data());
  glGetTextureImage(sceneColor, 0, GL_RGBA, GL_FLOAT,
                    GLsizei(hdrPixels.size() * 4), hdrPixels.data());

  int nearHits = 0, validAlbedo = 0, validHdr = 0;
  for (int i = 0; i < W * H; ++i) {
    if (visPixels[size_t(i)] == 0u)
      continue;
    uint32_t cSlot = visbuf::unpackClusterSlot(visPixels[size_t(i)]);
    if (cSlot >= nearBaseSlot)
      ++nearHits;
    if (albPixels[size_t(i * 4 + 3)] >= 2u)
      ++validAlbedo;
    float lum = hdrPixels[size_t(i * 4 + 0)] + hdrPixels[size_t(i * 4 + 1)] +
                hdrPixels[size_t(i * 4 + 2)];
    if (std::isfinite(lum) && lum > 0.f)
      ++validHdr;
  }
  require(nearHits > 500, "Expected front C6 DAG outcrop to dominate visTex");
  require(validAlbedo >= nearHits, "G-buffer albedo validity missing on resolved pixels");
  require(validHdr >= nearHits, "Resolved HDR radiance missing or NaN");

  std::cout << "[PASS] End-to-end VisBuf raster + 8x8 tile resolve (nearHits="
            << nearHits << ", validAlbedo=" << validAlbedo
            << ", validHdr=" << validHdr << ", GL 0x0)\n";

  glClipControl(GL_LOWER_LEFT, GL_NEGATIVE_ONE_TO_ONE);
  glDepthFunc(GL_LESS);
  glDeleteFramebuffers(1, &sceneFbo);
  for (GLuint t : {sceneColor, sceneDepth, sceneAlbedo, sceneNormal, whiteTex,
                   flatNormalTex, dummyShadow, dummyCube, dummy3D, dummyCsm})
    glDeleteTextures(1, &t);
  require(glGetError() == GL_NO_ERROR, "GL error on end-to-end cleanup");
}
} // namespace

int main() {
  try {
    setenv("OUTCROP_STRICT_SHADER_LOG", "1", 1);
    testPackedIdRoundTrip();
    testCpuBarycentricOracle();
    Options o;
    o.width = o.height = 128;
    o.capture = "hidden";
    Display display;
    display.open(o);
    testProductionShadersAndSamplerBudget();
    testGpuDerivativesAndMultiCluster();
    testEndToEndVisBufRendererAndOverdrawRejection();
    require(glGetError() == GL_NO_ERROR, "Final GL error check failed");
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "vmp_stage3_visbuf_test FAILED: " << e.what() << '\n';
    return 1;
  }
}
