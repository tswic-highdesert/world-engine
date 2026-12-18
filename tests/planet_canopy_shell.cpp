// Run the production placement, reduction and shadow shaders on known
// landscapes.
#define main outcrop_main
#include "main.cpp"
#undef main

namespace {
using namespace planet;
void require(bool value, const char *why) {
  if (!value)
    throw std::runtime_error(why);
}

void transition() {
  field::CanopyRange law;
  for (float d : {0.f, 5999.f, 6999.f, 7000.f})
    require(law.shellShare(d) == 0, "skin below transition");
  float previous = 0;
  for (int d = 7001; d <= 12000; ++d) {
    float weight = law.shellShare(float(d));
    require(weight >= previous && weight - previous < .00031f,
            "handoff discontinuity");
    previous = weight;
  }
  require(law.shellShare(9500) == .5f, "transition midpoint");
  for (float altitude : {12000.f, 13500.f, 15000.f, 30000.f, 600000.f})
    require(law.shellShare(altitude) == 1, "high camera lost canopy");
}

std::array<float, 2> dispatch(GLuint output) {
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, output);
  glDispatchCompute(1, 1, 1);
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
  std::array<float, 2> value{};
  glGetNamedBufferSubData(output, 0, sizeof(value), value.data());
  return value;
}

void placement(GLuint output) {
  // A tilted plane through +X. Sampling its orthogonal neighbours at 5 m
  // exercises the same grade rejection as the actual terrain kernel.
  auto source = std::string("#version 460 core\n") + faceFrameGLSL +
                fieldHostGLSL + unfoldGLSL(field::fieldNoiseGLSL) + R"(
struct Ground { float h,overlay; };
uniform float bed,grade;
Ground ground(dvec3 d,float texel){return Ground(bed+float(d.z)*600000.*grade,0.);}
)" + forestBakeGLSL +
                R"(
layout(local_size_x=1) in;
layout(std430,binding=0) buffer Result { vec2 crown; };
uniform int glacierTest;
void main(){
  crown=glacierTest!=0 ? forestCanopy(2,dvec2(-.01,-.02),normalize(dvec3(-.01,1,-.02)),0.)
                       : forestCanopy(0,dvec2(0),dvec3(1,0,0),0.);
}
)";
  auto program = buildProgram("canopy-law-test", source);
  GLuint climate;
  glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &climate);
  glTextureStorage3D(climate, 1, GL_RGBA32F, 1, 1, 6);
  glBindTextureUnit(9, climate);
  program->use();
  // Align with monsoon climate but keep the point outside the gate reserve.
  const auto rings = flora::defaultRings;
  program->set("cohortCells", V3{float(rings[1].cells), float(rings[2].cells),
                                 float(rings[3].cells)});
  program->set("jungleAxis", V3{1, 0, 0});
  program->set("gateExtent", 0.f, 0.f);
  auto sample = [&](float h, float slope, float wet, float dry) {
    std::array<float, 4> data{0, wet, dry, .8f};
    glClearTexImage(climate, 0, GL_RGBA, GL_FLOAT, data.data());
    program->set("bed", h);
    program->set("grade", slope);
    return dispatch(output);
  };
  const auto wet = sample(100, .1, 1, 0);
  field::FieldNoise law;
  field::dvec3 site{600000., 0., 0.};
  float pockets = .5f + .5f * law.lnoise(site, 54, 0, 1367u);
  float grove = law.ease(.3f, .62f,
                         .72f * (.5f + .5f * law.lnoise(site, 167, 0, 771u)) +
                             .28f * pockets);
  float base = .96f * (.014f + .986f * grove), area = 0, moment = 0;
  for (int ring = 1; ring <= 3; ++ring) {
    float mature = base * (ring == 1 ? .245f : 1.f) *
                   (.28f + .72f * law.ease(.28f, .66f, pockets));
    float occ = law.treeOccupancy(mature, pockets, grove, 1, ring);
    float adult =
        25.f * law.canopyScale(.70f, 1, false, ring) * (.77f + .35f * grove);
    float young =
        25.f * law.canopyScale(.70f, 1, true, ring) * (.77f + .35f * grove);
    float height = young + (adult - young) * mature / occ;
    float width = 942477.8f / flora::defaultRings[ring].cells;
    float contribution = occ * 3.14159f * std::pow(.44f * height / width, 2);
    area += contribution;
    moment += contribution * height;
  }
  require(std::abs(wet[0] - moment / area / 64) < .0001 &&
              std::abs(wet[1] - (1 - std::exp(-area))) < .0001,
          "GPU canopy disagrees with nursery law");
  require(wet == sample(100, .1, 1, 0), "stand bake is nondeterministic");
  require(wet[0] > .25 && wet[0] < 1 && wet[1] > .10 && wet[1] <= 1,
          "monsoon crown missing");
  const auto temperate = sample(100, .1, 0, .1);
  require(temperate[1] > 0 && temperate[1] < wet[1], "temperate stand density");
  for (auto value :
       {sample(3.99, 0, 1, 0), sample(-5, 0, 1, 0), sample(1450, 0, 1, 0),
        sample(100, .43, 1, 0), sample(100, 0, 0, .61)})
    require(value[0] == 0 && value[1] == 0,
            "water, alpine, scarp or desert grew crowns");
  require(sample(100, .419, 1, 0)[1] > 0, "eligible slope lost forest");
  // Even a low, wet, nearly level site cannot carry crowns on the ice lobe.
  GLuint elevation;
  glCreateTextures(GL_TEXTURE_2D, 1, &elevation);
  glTextureStorage2D(elevation, 1, GL_RG32F, 1, 1);
  glBindTextureUnit(2, elevation);
  program->set("elevation", 2);
  program->set("glacierTest", 1);
  for (float cover : {0.f, .35f, .351f, 1.f}) {
    const std::array<float,2> pixel{90.f,cover};
    glClearTexImage(elevation, 0, GL_RG, GL_FLOAT, pixel.data());
    require((sample(90, 0, 1, 0)[1] > 0.f) == (cover <= .35f),
            "snow or glacier mask disagrees with crown placement");
  }
  glDeleteTextures(1, &elevation);
  glDeleteTextures(1, &climate);
}

void mipReduction() {
  auto reduce = buildProgram("canopy-mip-test", std::string(tileReduceSource));
  GLuint canopy, jobs;
  glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &canopy);
  glTextureStorage3D(canopy, 5, GL_RG8, 16, 16, 1);
  unsigned char source[]{192, 255, 64, 85, 0, 0, 0, 0};
  glTextureSubImage3D(canopy, 3, 0, 0, 0, 2, 2, 1, GL_RG, GL_UNSIGNED_BYTE,
                      source);
  glBindTextureUnit(8, canopy);
  glBindImageTexture(3, canopy, 4, GL_TRUE, 0, GL_WRITE_ONLY, GL_RG8);
  glCreateBuffers(1, &jobs);
  std::array<float, 512> blank{};
  glNamedBufferStorage(jobs, sizeof(blank), blank.data(), 0);
  glBindBufferBase(GL_UNIFORM_BUFFER, 0, jobs);
  reduce->use();
  reduce->set("sourceLevel", 3);
  glDispatchCompute(1, 1, 1);
  glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
  std::array<float, 2> result{};
  glGetTextureImage(canopy, 4, GL_RG, GL_FLOAT, sizeof(result), result.data());
  require(std::abs(result[0] * 255 - 160) < 1 &&
              std::abs(result[1] * 255 - 85) < 1,
          "bare area flattened crown height or inflated coverage");
  glDeleteBuffers(1, &jobs);
  glDeleteTextures(1, &canopy);
}

// Count the actual 12-cell block draws emitted by the scene light/cull kernel.
void shellDraws() {
  auto program = buildProgram("canopy-block-test", shellLightSource);
  GLuint slots[4], map, light;
  glCreateBuffers(4, slots);
  glNamedBufferData(slots[0], 4, nullptr, GL_STREAM_READ);
  glNamedBufferData(slots[1], 80, nullptr, GL_STREAM_DRAW);
  std::array<unsigned, 32> spans{};
  for (int i = 0; i < 16; ++i) {
    spans[2 * i] = i * 864;
    spans[2 * i + 1] = 864;
  }
  glNamedBufferData(slots[2], sizeof(spans), spans.data(), GL_STATIC_DRAW);
  glNamedBufferData(slots[3], 16 * 5 * 4, nullptr, GL_STREAM_DRAW);
  for (int i = 0; i < 4; ++i)
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4 + i, slots[i]);
  glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &map);
  glTextureStorage3D(map, 8, GL_RG8, 128, 128, 1);
  glBindTextureUnit(0, map);
  glBindTextureUnit(1, map);
  glCreateTextures(GL_TEXTURE_2D, 1, &light);
  glTextureStorage2D(light, 1, GL_RGBA16F, 9, 9);
  glBindImageTexture(0, light, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
  program->use();
  program->set("iblSky", 11);
  program->set("farHeight", 12);
  program->set("rightDir", V3{0, 0, 1});
  program->set("upDir", V3{0, 1, 0});
  program->set("forwardDir", V3{-1, 0, 0});
  program->set("viewTangent", 1.f, 1.f);
  program->set("horizonReach", 1e9f);
  auto draw = [&](float altitude, bool forest, bool strips = false) {
    std::array<float, 2> c =
        forest ? std::array<float, 2>{.4f, .8f} : std::array<float, 2>{};
    for (int lod = 0; lod < 8; ++lod)
      glClearTexImage(map, lod, GL_RG, GL_FLOAT, c.data());
    if (strips) {
      std::array<unsigned char, 128> pattern{};
      for (int y = 0; y < 8; ++y)
        for (int x : {0, 7})
          pattern[2 * (8 * y + x)] = 255;
      glTextureSubImage3D(map, 4, 0, 0, 0, 8, 8, 1, GL_RG, GL_UNSIGNED_BYTE,
                          pattern.data());
    }
    const float tile[]{-.0005f, -.0005f, .001f, 0, -altitude, 0, 0, 0, 1, 0,
                       0,       0,       0,     0, 1,         0, 0, 0, 0, 0};
    unsigned n = 0;
    glNamedBufferSubData(slots[1], 0, sizeof(tile), tile);
    glNamedBufferSubData(slots[0], 0, sizeof(n), &n);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetNamedBufferSubData(slots[0], 0, sizeof(n), &n);
    return n;
  };
  require(draw(5000, true) == 0, "near forest emitted skin draws");
  for (float altitude : {15000.f, 30000.f, 600000.f}) {
    require(draw(altitude, true) == 1,
            "high-altitude forest lost visible draws");
    std::array<unsigned, 5> command{};
    glGetNamedBufferSubData(slots[3], 0, sizeof(command), command.data());
    require(command[0] == 16 * 864 && command[1] == 1 && command[2] == 0,
            "coalescing lost full-tile indices");
    require(draw(altitude, true, true) == 5,
            "disjoint strips merged across a gap");
    require(draw(altitude, false) == 0, "empty tile emitted shell draws");
  }
  // A stand wholly beyond the horizon reach submits nothing.
  program->set("horizonReach", 20000.f);
  require(draw(15000, true) == 1, "horizon cull hid a visible stand");
  require(draw(30000, true) == 0, "stand beyond the horizon emitted draws");
  glDeleteBuffers(4, slots);
  glDeleteTextures(1, &map);
  glDeleteTextures(1, &light);
}

void shadow(GLuint output) {
  auto program =
      buildProgram("canopy-shadow-test",
                   std::string("#version 460 core\n") + farShadowGLSL + R"(
layout(local_size_x=1) in;
layout(std430,binding=0) buffer Result { vec2 light; };
void main(){light=vec2(farShadow(vec3(0,1,0),100.,normalize(vec3(1,.005,0)),420.),
                        farShadow(vec3(0,1,0),100.,vec3(0,1,0),420.));}
)");
  // One cube holds the 100 m bed plus any crown, as the tile cache bakes it.
  GLuint far;
  glCreateTextures(GL_TEXTURE_CUBE_MAP, 1, &far);
  glTextureStorage2D(far, 1, GL_R16F, 512, 512);
  float height = 100, crowned = 164;
  auto ground = [&](float h) { glClearTexImage(far, 0, GL_RED, GL_FLOAT, &h); };
  ground(height);
  program->use();
  program->set("farHeight", 0);
  glBindTextureUnit(0, far);
  auto bare = dispatch(output);
  // At this sun elevation the original bare-terrain ray gives a soft penumbra
  // even on a level sphere. An even-height forest must preserve that bias.
  require(std::abs(bare[0] - .97786f) < .004f, "bare grazing shadow changed");
  ground(crowned);
  auto flatStand = dispatch(output);
  require(std::abs(flatStand[0] - bare[0]) < .004f && flatStand[1] == 1,
          "uniform forest shaded its own receiver");
  ground(height);
  glClearTexSubImage(far, 0, 257, 250, 2, 10, 12, 1, GL_RED, GL_FLOAT,
                     &crowned);
  auto ridge = dispatch(output);
  require(bare[0] > ridge[0] + .18f && bare[1] == 1 && ridge[1] == 1,
          "forested ridge failed to intercept grazing sun");
  ground(height);
  require(dispatch(output) == bare, "bare-ground shadow changed");
  glDeleteTextures(1, &far);
}
} // namespace

int main() {
  try {
    transition();
    Options options;
    options.width = options.height = 64;
    options.capture = "hidden";
    Display display;
    display.open(options);
    GLuint output;
    glCreateBuffers(1, &output);
    glNamedBufferStorage(output, 2 * sizeof(float), nullptr, 0);
    placement(output);
    mipReduction();
    shadow(output);
    shellDraws();
    glDeleteBuffers(1, &output);
    require(glGetError() == GL_NO_ERROR, "canopy shell GL error");
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
