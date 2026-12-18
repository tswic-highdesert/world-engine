// Use the production shader generators, texture formats and GL context.
#define main outcrop_main
#include "main.cpp"
#undef main

namespace {
using namespace planet;

void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}

void cameraPrograms() {
  for (int group = 0; group < 3; ++group) {
    bool cards = group != 0, far = group == 2;
    auto vertex = flora::foliageVertex(false, cards, far);
    require(vertex.find("invariant gl_Position;") != std::string::npos,
            "Camera depth requires invariant vertex positions");
    auto coverage =
        flora::foliageFragment(false, cards, far, flora::CameraPass::Coverage);
    auto equal =
        flora::foliageFragment(false, cards, far, flora::CameraPass::Equal);
    auto forward =
        flora::foliageFragment(false, cards, far, flora::CameraPass::Forward);
    for (const char *gate :
         {"reachCut>=opacity", "leafGap(tissue,scanUV,scanDx,scanDy)",
          "textureGrad(outline,scanUV,scanDx,scanDy).r<.28", "cluster>retain",
          "atlas.a<mix(.14+.36*dice", "atlas.a<.14+.36*dice"}) {
      require(coverage.find(gate) != std::string::npos &&
                  forward.find(gate) != std::string::npos,
              "Camera coverage missing from depth or forward shader");
    }
    // Outline tests after a discard sample with gradients taken before it.
    for (const std::string *source : {&coverage, &forward})
      require(source->find("dFdx(scanUV)") < source->find("discard"),
              "Coverage differentiates after a discard");
    require(equal.find("layout(early_fragment_tests) in;") !=
                    std::string::npos &&
                equal.find("discard") == std::string::npos &&
                equal.find("gl_FragDepth") == std::string::npos,
            "Equal-depth material pass can alter fragment coverage or depth");
    require(coverage.find("early_fragment_tests") == std::string::npos &&
                coverage.find("storeMaterial") == std::string::npos,
            "Coverage test must precede depth writes");
    buildProgram("test-foliage-depth", vertex, coverage);
    buildProgram("test-foliage-color", vertex, equal);
  }
}

// Identical HDR and incoming light illuminate matte red, glossy green, an
// uncovered pixel and a water pixel. The last two use the fallback reflectance.
void coloredBounce() {
  auto shader =
      buildProgram("test-exact-bounce.comp", std::string(screen_light::common) +
                                                 gbuffer::octGLSL +
                                                 screen_light::compositePass);
  constexpr int width = 4;
  GLuint maps[5];
  glCreateTextures(GL_TEXTURE_2D, 5, maps);
  const GLenum formats[]{GL_R32F, GL_RGBA32F, GL_RGBA16F, GL_RGBA8, GL_RGBA16F};
  for (int i = 0; i < 5; ++i)
    glTextureStorage2D(maps[i], 1, formats[i], width, 1);
  const float geometry[]{0, 0, -1, 1}, light[]{.25f, .25f, .25f, 1};
  const unsigned char albedo[]{204, 26, 9, 255, 26, 204, 9, 38,
                               255, 0, 0, 0,    0, 0, 0, 1};
  glClearTexImage(maps[1], 0, GL_RGBA, GL_FLOAT, geometry);
  glClearTexImage(maps[2], 0, GL_RGBA, GL_FLOAT, light);
  glTextureSubImage2D(maps[3], 0, 0, 0, width, 1, GL_RGBA, GL_UNSIGNED_BYTE,
                      albedo);
  glClearTexImage(maps[4], 0, GL_RGBA, GL_FLOAT, light);
  glBindTextureUnit(0, maps[0]);
  glBindTextureUnit(1, maps[1]);
  glBindTextureUnit(6, maps[2]);
  glBindTextureUnit(8, maps[3]);
  glBindImageTexture(0, maps[4], 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA16F);
  shader->use();
  shader->set("bounceOn", 1);
  shader->set("exactMaterial", 1);
  shader->set("altitudeWeight", 1.f);
  shader->set("tangent", 1.f, 1.f);
  glUniform2i(shader->loc("screenSize"), width, 1);
  shader->set("projScale", 2.f / width, 2.f);
  shader->set("projBias", 1.f / width - 1.f, 0.f);
  shader->set("screenScale", .5f * width, .5f);
  shader->set("screenBias", .5f * width, .5f);
  shader->set("fpScale", 2.f);
  glDispatchCompute(1, 1, 1);
  glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
  std::array<float, width * 4> result;
  glGetTextureImage(maps[4], 0, GL_RGBA, GL_FLOAT, sizeof(result),
                    result.data());
  float scale = .52f * .25f / (1.f + 1.4f * .25f * .25f);
  for (int pixel = 0; pixel < width; ++pixel)
    for (int c = 0; c < 3; ++c) {
      float reflectance = pixel >= 2 ? (.25f + .015f) / (.19f + .25f)
                                     : albedo[4 * pixel + c] / 255.f;
      require(
          std::abs(result[4 * pixel + c] - (.25f + scale * reflectance)) <
              .0005f,
          "Bounce lost exact reflectance or sampled stale uncovered material");
    }
  glDeleteTextures(5, maps);
}

// A normal map can face the light while the rasterized plane faces away.
// It must not turn its own sheet of sand into a contact-shadow caster.
void planarContact() {
  auto shader = buildProgram("test-planar-contact.comp",
                             std::string(screen_light::common) +
                                 screen_light::contactPass);
  constexpr int side = 64;
  GLuint textures[5];
  glCreateTextures(GL_TEXTURE_2D, 5, textures);
  const GLenum formats[]{GL_R32F, GL_RGBA32F, GL_R8, GL_R16F, GL_R32F};
  for (int i = 0; i < 5; ++i)
    glTextureStorage2D(textures[i], 1, formats[i], side, side);
  constexpr float nearZ = .1f, z = 2.f, depth = nearZ / z;
  const float tilted[]{.96f, 0.f, -.28f, z};
  glClearTexImage(textures[0], 0, GL_RED, GL_FLOAT, &depth);
  glClearTexImage(textures[1], 0, GL_RGBA, GL_FLOAT, tilted);
  glClearTexImage(textures[2], 0, GL_RED, GL_FLOAT, nullptr);
  glClearTexImage(textures[4], 0, GL_RED, GL_FLOAT, &z);
  for (int i = 0; i < 3; ++i)
    glBindTextureUnit(i, textures[i]);
  glBindTextureUnit(10, textures[4]);
  glBindImageTexture(0, textures[3], 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R16F);
  shader->use();
  shader->set("exactMaterial", 1);
  shader->set("nearZ", nearZ);
  shader->set("sunView", V3{.8f, 0.f, .6f});
  shader->set("tangent", .4f, .4f);
  glUniform2i(shader->loc("screenSize"), side, side);
  shader->set("projScale", 2.f * .4f / side, 2.f * .4f / side);
  shader->set("projBias", (1.f / side - 1.f) * .4f, (1.f / side - 1.f) * .4f);
  shader->set("screenScale", .5f * side / .4f, .5f * side / .4f);
  shader->set("screenBias", .5f * side, .5f * side);
  shader->set("fpScale", 2.f * .4f / side);
  glDispatchCompute(side / 8, side / 8, 1);
  glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
  std::array<float, side * side> shadows;
  glGetTextureImage(textures[3], 0, GL_RED, GL_FLOAT, sizeof(shadows),
                    shadows.data());
  require(*std::max_element(shadows.begin(), shadows.end()) == 0.f,
          "Perturbed normal cast a contact shadow on a flat surface");
  glDeleteTextures(5, textures);
}

void normalRoundTrip() {
  constexpr int side = 128, count = side * side;
  // Include both poles, axes, fold edges and near-pole directions.
  std::vector<std::array<float, 4>> directions(count), decoded(count);
  directions[0] = {0, 0, 1, 0};
  directions[1] = {0, 0, -1, 0};
  directions[2] = {1, 0, 0, 0};
  directions[3] = {-1, 0, 0, 0};
  directions[4] = {0, 1, 0, 0};
  directions[5] = {0, -1, 0, 0};
  for (int i = 6; i < count; ++i) {
    double z = 1. - 2. * (i - 5.5) / (count - 6), theta = i * 2.399963229728653;
    double r = std::sqrt(1. - z * z);
    directions[i] = {float(r * std::cos(theta)), float(r * std::sin(theta)),
                     float(z), 0};
  }
  GLuint tex[2], buffer;
  glCreateTextures(GL_TEXTURE_2D, 2, tex);
  glTextureStorage2D(tex[0], 1, gbuffer::albedoFormat, side, side);
  glTextureStorage2D(tex[1], 1, gbuffer::normalFormat, side, side);
  int bits = 0;
  for (auto texture : tex) {
    for (GLenum channel : {GL_TEXTURE_RED_SIZE, GL_TEXTURE_GREEN_SIZE,
                           GL_TEXTURE_BLUE_SIZE, GL_TEXTURE_ALPHA_SIZE}) {
      GLint width;
      glGetTextureLevelParameteriv(texture, 0, channel, &width);
      bits += width;
    }
  }
  require(bits == 64 && size_t(bits / 8) == gbuffer::bytesPerPixel &&
              1920 * 1080 * bits / 8 <= 18 * 1024 * 1024,
          "1080p material storage budget");
  glCreateBuffers(1, &buffer);
  glNamedBufferData(buffer, count * sizeof(directions[0]), directions.data(),
                    GL_DYNAMIC_DRAW);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buffer);
  auto codec =
      buildProgram("test-gbuffer-oct.comp",
                   std::string("#version 460 core\n") + gbuffer::octGLSL + R"(
    layout(local_size_x=8,local_size_y=8) in;
    layout(rg16_snorm,binding=0) uniform image2D normals;
    layout(std430,binding=0) buffer Results { vec4 vectors[]; };
    uniform int decode;
    void main(){
      ivec2 q=ivec2(gl_GlobalInvocationID.xy);
      int i=q.y*imageSize(normals).x+q.x;
      if(decode!=0) vectors[i]=vec4(decodeMaterialNormal(imageLoad(normals,q).xy),0.);
      else imageStore(normals,q,vec4(encodeMaterialNormal(vectors[i].xyz),0.,0.));
    })");
  glBindImageTexture(0, tex[1], 0, GL_FALSE, 0, GL_READ_WRITE,
                     gbuffer::normalFormat);
  codec->use();
  codec->set("decode", 0);
  glDispatchCompute(side / 8, side / 8, 1);
  glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
  codec->set("decode", 1);
  glDispatchCompute(side / 8, side / 8, 1);
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
  glGetNamedBufferSubData(buffer, 0, count * sizeof(decoded[0]),
                          decoded.data());
  double worst = 0.;
  for (int i = 0; i < count; ++i) {
    double d = 0., a = 0., b = 0.;
    for (int j = 0; j < 3; ++j) {
      double x = directions[i][j], y = decoded[i][j];
      d += x * y;
      a += x * x;
      b += y * y;
    }
    double angle =
        std::acos(std::clamp(d / std::sqrt(a * b), -1., 1.)) * 180. / pi;
    require(angle < .05, "Octahedral normal error exceeds 0.05 degrees");
    worst = std::max(worst, angle);
  }
  std::cout << "Maximum angular error " << worst << " degrees\n";
  glDeleteTextures(2, tex);
  glDeleteBuffers(1, &buffer);
}
} // namespace
int main() {
  try {
    Display display;
    Options options;
    options.width = options.height = 64;
    options.capture = "hidden";
    display.open(options);
    cameraPrograms();
    normalRoundTrip();
    coloredBounce();
    planarContact();
    require(glGetError() == GL_NO_ERROR, "G-buffer test GL error");
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
