// Exercise the same GPU kernels and atlas layout used by planet frames.
#define main outcrop_main
#include "main.cpp"
#undef main

namespace {
using namespace planet;
void require(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}
void strips() {
  constexpr int oldX = -138, oldY = 65;
  for (int dx : {-150, -128, -127, -4, 0, 3, 127, 128, 142})
    for (int dy : {-129, -127, -4, 0, 3, 127, 128}) {
      int x = oldX + dx, y = oldY + dy;
      std::array<int, 128 * 128> writes{};
      for (auto s : canopy::entering(x, y, oldX, oldY, false))
        for (int j = s.y; j < s.y + s.h; ++j)
          for (int i = s.x; i < s.x + s.w; ++i) {
            require(i >= x && i < x + 128 && j >= y && j < y + 128,
                    "strip escaped window");
            ++writes[(j & 127) * 128 + (i & 127)];
          }
      for (int j = y; j < y + 128; ++j)
        for (int i = x; i < x + 128; ++i) {
          bool retained =
              i >= oldX && i < oldX + 128 && j >= oldY && j < oldY + 128;
          require(writes[(j & 127) * 128 + (i & 127)] == int(!retained),
                  "strip omitted or overwrote a toroidal voxel");
        }
    }
  require(canopy::entering(0, 0, 0, 0, true)[0].w == 128,
          "cut did not evict old chart");
}
struct Texture {
  GLuint id;
  Texture(GLenum format, int width, int height) {
    glCreateTextures(GL_TEXTURE_3D, 1, &id);
    glTextureStorage3D(id, 1, format, width, width, height);
    glTextureParameteri(id, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTextureParameteri(id, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  }
  ~Texture() { glDeleteTextures(1, &id); }
  std::array<float, 4> pixel(int x, int y, int z) const {
    std::array<float, 4> value;
    glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
    glGetTextureSubImage(id, 0, x, y, z, 1, 1, 1, GL_RGBA, GL_FLOAT,
                         sizeof(value), value.data());
    return value;
  }
};
void image(int slot, const Texture &tex) {
  glBindImageTexture(slot, tex.id, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA16F);
}
void transport() {
  Texture density(GL_RGBA8, 128, 128), atlas(GL_RGBA16F, 128, 260),
      probes(GL_RGBA16F, 32, 32), gathered(GL_RGBA16F, 32, 16);
  auto inject = buildProgram("test-forest-inject.comp", canopy::injectSource);
  auto gather = buildProgram("test-forest-gather.comp", canopy::gatherSource);
  auto resolve =
      buildProgram("test-forest-resolve.comp", canopy::resolveSource);
  auto setup = [](Program &p) {
    p.use();
    p.set("cellSize", 2.f);
    glUniform2i(p.loc("gridMin"), -64, -64);
  };
  const std::array<float, 4> zero{};
  glClearTexImage(atlas.id, 0, GL_RGBA, GL_FLOAT, zero.data());
  setup(*inject);
  inject->set("sunDir", V3{0, 0, 1});
  inject->set("sunPower", 1.f);
  glBindTextureUnit(0, density.id);
  glBindTextureUnit(1, atlas.id);
  image(0, probes);
  for (unsigned char leaf : {0, 64, 180, 255}) {
    std::array<unsigned char, 4> d{leaf, 0, 128, leaf};
    glClearTexImage(density.id, 0, GL_RGBA, GL_UNSIGNED_BYTE, d.data());
    glDispatchCompute(4, 4, 8);
    auto sample = probes.pixel(0, 0, 0);
    // The probe sits 4 m above the floor; the march reaches the 64 m top.
    float expected = std::exp(-.115f * 60 * leaf / 255.f);
    require(std::abs(sample[2] - expected) < .001,
            "16-step vertical march disagrees with Beer-Lambert");
    require(sample[3] >= 0 && sample[3] <= 1,
            "sky visibility outside unit interval");
    if (!leaf)
      require(sample[2] == 1 && sample[3] == 1 && sample[0] == 0,
              "empty air intercepted flux");
  }
  // Place a tree behind a camera looking along +X. Only the negative-X
  // entering slab may receive its crown, even though it crosses the wrap.
  auto splat = buildProgram("test-forest-splat.comp", canopy::splatSource);
  GLuint view, nursery;
  glGenTextures(1, &view);
  glTextureView(view, GL_TEXTURE_3D, density.id, GL_R32UI, 0, 1, 0, 1);
  glClearTexImage(density.id, 0, GL_RGBA, GL_FLOAT, zero.data());
  std::array<float, 12> plant{-1, 0, 0, 32, 0, 0, 0, 1, 0, 0, 0, 0};
  glCreateBuffers(1, &nursery);
  glNamedBufferData(nursery, sizeof(plant), plant.data(), GL_STATIC_DRAW);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, nursery);
  setup(*splat);
  glUniform4i(splat->loc("slab"), -16, -16, 16, 32);
  glUniform4i(splat->loc("nurseryWindow"), 0, 0, 1, 1);
  splat->set("east", V3{1, 0, 0});
  splat->set("north", V3{0, 1, 0});
  splat->set("up", V3{0, 0, 1});
  glBindImageTexture(0, view, 0, GL_TRUE, 0, GL_READ_WRITE, GL_R32UI);
  glBindImageTexture(1, atlas.id, 0, GL_TRUE, 0, GL_READ_ONLY, GL_RGBA16F);
  glDispatchCompute(1, 1, 1);
  glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                  GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
  require(density.pixel(127, 0, 10)[0] > .8f &&
              density.pixel(0, 0, 10)[0] == 0.f,
          "off-screen crown failed to stop at entering slab");
  setup(*inject);
  image(0, probes);
  glDispatchCompute(4, 4, 8);
  auto underCrown = probes.pixel(31, 0, 0), leaf = probes.pixel(31, 0, 2);
  require(underCrown[2] < .8f && leaf[0] > .01f,
          "off-screen crown failed to shade or record its leaves");
  glDeleteTextures(1, &view);
  glDeleteBuffers(1, &nursery);
  // A uniform canopy over flat ground. Mirror the gather's quadrature on
  // the CPU and check the decoded SH, transmittance and sky visibility.
  const float sigma = .02f, sunT = .6f, skyT = .7f, sunPower = .5f,
              skyPower = .1f;
  std::vector<std::array<float, 4>> field(32 * 32 * 8,
                                          {sigma, sigma, sunT, skyT});
  glTextureSubImage3D(probes.id, 0, 0, 0, 0, 32, 32, 8, GL_RGBA, GL_FLOAT,
                      field.data());
  glClearTexImage(atlas.id, 0, GL_RGBA, GL_FLOAT, zero.data());
  setup(*gather);
  gather->set("sunPower", sunPower);
  gather->set("skyPower", skyPower);
  gather->set("feedback", 0.f);
  glBindTextureUnit(0, probes.id);
  glBindTextureUnit(1, atlas.id);
  image(1, gathered);
  glDispatchCompute(4, 4, 8);
  glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                  GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
  setup(*resolve);
  glBindTextureUnit(0, gathered.id);
  image(1, atlas);
  glDispatchCompute(16, 16, 32);
  glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                  GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
  const float incident = skyPower * skyT + sunPower * sunT;
  const std::array<float, 3> leafDye{.36f, .49f, .16f}, soil{.11f, .17f, .07f};
  std::array<float, 3> dc{}, l1{};
  float sky = 0;
  for (int i = 0; i < 12; ++i) {
    float z = i == 0 ? 1.f : i == 11 ? -1.f : i < 6 ? .4472136f : -.4472136f;
    std::array<float, 3> radiance{};
    float through = 1;
    for (int step = 0; step < 4; ++step) {
      float ds = 4.f * float(1 << step), h = 4 + z * (1.5f * ds - 4);
      if (h >= 64)
        break;
      if (h < 0) {
        for (int c = 0; c < 3; ++c)
          radiance[c] += through * soil[c] * incident;
        through = 0;
        break;
      }
      float opacity = 1 - std::exp(-sigma * ds);
      for (int c = 0; c < 3; ++c)
        radiance[c] += through * opacity * leafDye[c] * incident;
      through *= 1 - opacity;
    }
    float lum = .2126f * radiance[0] + .7152f * radiance[1] +
                .0722f * radiance[2];
    for (int c = 0; c < 3; ++c)
      dc[c] += radiance[c] / 12;
    l1[2] += z * 2 / 12 * lum; // Opposite azimuths cancel laterally.
    sky += std::max(z, 0.f) * through;
  }
  sky /= 3.236068f;
  auto sample =
      buildProgram("test-forest-decode.comp",
                   "#version 460 core\n" + canopy::sampleGLSL + R"GLSL(
    layout(local_size_x=1) in;
    layout(rgba16f,binding=0) uniform writeonly image3D outputLight;
    const vec3 normals[3]=vec3[](vec3(0,0,1),vec3(0,0,-1),vec3(1,0,0));
    void main(){
      int x=int(gl_GlobalInvocationID.x);
      ForestLight f=forestSample(vec3(5,5,3),normals[x]);
      imageStore(outputLight,ivec3(x,0,0),vec4(f.bounce,f.sunT));
      imageStore(outputLight,ivec3(x,1,0),vec4(f.skyT));
    }
  )GLSL");
  canopy::Bindings bindings;
  bindings.atlas = atlas.id;
  bindings.axes = {V3{1, 0, 0}, V3{0, 1, 0}, V3{0, 0, 1}};
  bindings.origin.fill({-64, -64});
  sample->use();
  bindings.bind(*sample);
  image(0, probes);
  glDispatchCompute(3, 1, 1);
  float lum = .2126f * dc[0] + .7152f * dc[1] + .0722f * dc[2];
  for (int x = 0; x < 3; ++x) {
    float facing = x == 0 ? l1[2] : x == 1 ? -l1[2] : 0.f;
    auto c = probes.pixel(x, 0, 0);
    for (int i = 0; i < 3; ++i) {
      float expected = dc[i] * std::max(0.f, 1 + facing / lum);
      require(std::abs(c[i] - expected) < .002f + .004f * expected,
              "SH decode differs from the gathered directional irradiance");
    }
    require(std::abs(c[3] - sunT) < .002f &&
                std::abs(probes.pixel(x, 1, 0)[0] - sky) < .002f,
            "sun or sky visibility lost in SH atlas");
  }
  require(probes.pixel(0, 0, 0)[1] > probes.pixel(2, 0, 0)[1] &&
              probes.pixel(2, 0, 0)[1] > 0.f,
          "canopy bounce should favour up-facing surfaces yet reach trunks");
}
// Sweep real receiver GLSL across a known middle/far overlap. A lit near
// map must keep all its sun flecks. A dark far terrain map must stay dark
// even when the forest volume transmits direct sun.
void cascadeHandoff() {
  auto p =
      buildProgram("test-cascade-handoff.comp",
                   std::string("#version 460 core\n#define CSM_COMPUTE\n") +
                       shadowGLSL + R"GLSL(
    layout(local_size_x=1) in;
    layout(std430,binding=0) writeonly buffer Samples { float visible[]; };
    void main() {
      uint i=gl_GlobalInvocationID.x;
      float x=.80+.20*float(i)/100., covered, share;
      float lit=csmShadowAngle(vec3(x,0.,0.),vec3(0,1,0),vec3(0,1,0),0.,covered,share);
      visible[i]=lit*mix(1.,.25,share);
    }
  )GLSL");
  GLuint depth, result;
  glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &depth);
  glTextureStorage3D(depth, 1, GL_DEPTH_COMPONENT32F, 16, 16, 3);
  glTextureParameteri(depth, GL_TEXTURE_COMPARE_MODE,
                      GL_COMPARE_REF_TO_TEXTURE);
  glTextureParameteri(depth, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTextureParameteri(depth, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  glCreateBuffers(1, &result);
  std::array<float, 101> samples{};
  glNamedBufferData(result, sizeof(samples), nullptr, GL_STREAM_READ);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, result);
  ShadowBindings maps;
  maps.csmTexture = depth;
  maps.valid = true;
  for (int i = 0; i < 3; ++i) {
    maps.lightVP[i].e[0] = i == 2 ? .1f : 1.f;
    maps.lightVP[i].e[12] = i == 0 ? 3.f : 0.f;
    maps.lightVP[i].e[14] = .5f;
  }
  Axis eye{432107.437, -215000.271, 318761.589};
  maps.cascadeOrigin.fill(eye);
  maps.cascadeOrigin[1] = eye + Axis{2.125, 0, 0};
  maps.lightVP[1].e[12] = 2.125f;
  maps.cascadeOrigin[2] = eye + Axis{10, 0, 0};
  maps.lightVP[2].e[12] = 1.f;
  // Populate cached cascade layers through a depth framebuffer, as in the
  // renderer. On NVIDIA a texture clear can leave the comparison sampler
  // reading old depth even when a CPU readback sees the new value.
  GLuint fbo;
  glCreateFramebuffers(1, &fbo);
  glNamedFramebufferDrawBuffer(fbo, GL_NONE);
  glNamedFramebufferReadBuffer(fbo, GL_NONE);
  auto clearLayer = [&](int layer, float depthValue) {
    glNamedFramebufferTextureLayer(fbo, GL_DEPTH_ATTACHMENT, depth, 0, layer);
    glClearNamedFramebufferfv(fbo, GL_DEPTH, 0, &depthValue);
  };
  p->use();
  Shadows::bind(*p, maps, eye, 9);
  for (float middle : {0.f, 1.f})
    for (float far : {0.f, 1.f}) {
      clearLayer(1, middle);
      clearLayer(2, far);
      glDispatchCompute(samples.size(), 1, 1);
      glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
      glGetNamedBufferSubData(result, 0, sizeof(samples), samples.data());
      for (int i = 0; i <= 100; ++i) {
        float x = .8f + .2f * i / 100,
              w = std::clamp((x - .84f) / .13f, 0.f, 1.f);
        w = w * w * (3 - 2 * w);
        float expected = (1 - w) * middle + w * far * .25f;
        require(std::abs(samples[i] - expected) < .0001f,
                "canopy handoff lost or counted light twice");
      }
    }
  // Canopy mist sharpens only the shafts the maps resolve, never above full
  // sun, and passes just the far-map share through the volume.
  auto mist = buildProgram("test-mist-handoff.comp",
                           std::string("#version 460 core\n") + mistShadow + R"GLSL(
    layout(local_size_x=1) in;
    layout(std430,binding=0) writeonly buffer Samples { float visible[]; };
    void main() {
      uint i=gl_GlobalInvocationID.x;
      float x=.80+.20*float(i)/100., share;
      float lit=mistSun(vec3(x,0.,0.),share);
      visible[i]=min(lit*(.77+.48*lit),1.)*mix(1.,.25,share);
    }
  )GLSL");
  mist->use();
  Shadows::bind(*mist, maps, eye, 9);
  for (float middle : {0.f, 1.f})
    for (float far : {0.f, 1.f}) {
      clearLayer(1, middle);
      clearLayer(2, far);
      glDispatchCompute(samples.size(), 1, 1);
      glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
      glGetNamedBufferSubData(result, 0, sizeof(samples), samples.data());
      for (int i = 0; i <= 100; ++i) {
        float x = .8f + .2f * i / 100,
              w = std::clamp((x - .84f) / .13f, 0.f, 1.f);
        w = w * w * (3 - 2 * w);
        float lit = (1 - w) * middle + w * far,
              share = lit > 0.f ? w * far / lit : 1.f;
        float expected = std::min(lit * (.77f + .48f * lit), 1.f) *
                         (1.f + (.25f - 1.f) * share);
        require(std::abs(samples[i] - expected) < .0001f,
                "canopy mist brightened shafts or lost the handoff");
      }
    }
  glDeleteBuffers(1, &result);
  glDeleteFramebuffers(1, &fbo);
  glDeleteTextures(1, &depth);
}
void visibilityMask() {
  auto p =
      buildProgram("test-visibility-sectors.comp",
                   "#version 460 core\n" + screen_light::sectorGLSL + R"GLSL(
    layout(local_size_x=1) in;
    layout(std430,binding=0) writeonly buffer Output { uint masks[]; };
    void main(){
      uvec2 i=gl_GlobalInvocationID.xy;
      masks[i.y*37u+i.x]=sectorMask((float(i.x)-2.)/32.,(float(i.y)-2.)/32.);
    }
  )GLSL");
  GLuint buf;
  glCreateBuffers(1, &buf);
  std::array<GLuint, 37 * 37> masks{};
  glNamedBufferData(buf, sizeof(masks), nullptr, GL_STREAM_READ);
  p->use();
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buf);
  glDispatchCompute(37, 37, 1);
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
  glGetNamedBufferSubData(buf, 0, sizeof(masks), masks.data());
  for (int a = -2; a <= 34; ++a)
    for (int b = -2; b <= 34; ++b) {
      uint32_t expected = 0;
      for (int i = 0; i < 32; ++i)
        if (i >= a && i < b)
          expected |= 1u << i;
      require(masks[(b + 2) * 37 + (a + 2)] == expected,
              "visibility sector escaped hemisphere or closed a gap");
    }
  glDeleteBuffers(1, &buf);
}
} // namespace
int main() {
  try {
    strips();
    Display display;
    Options options;
    options.width = options.height = 64;
    options.capture = "hidden";
    display.open(options);
    transport();
    visibilityMask();
    cascadeHandoff();
    require(glGetError() == GL_NO_ERROR, "canopy GPU test produced GL error");
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
