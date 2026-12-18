// Exercise the production wake compute, chart rollover and vertex response on
// GL.
#define main outcrop_main
#include "main.cpp"
#undef main

using namespace planet;
using namespace planet::flora;
namespace {
void require(bool ok, const char *what) {
  if (!ok)
    throw std::runtime_error(what);
}

void fieldTest() {
  BrushWake field;
  Axis eye{0, radius, 0};
  BrushBodies actors{};
  actors[15] = {eye + Axis{4, 0, 0}, {}, .5f, 1.f, .8f, BodyType::Runner};
  field.step(eye, 0, actors);
  actors[15].position = eye + Axis{-4, 0, 0};
  field.step(eye, .125, actors);
  std::vector<float> pixels(256 * 256 * 4);
  auto read = [&] {
    glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
    glGetTextureImage(field.texture(), 0, GL_RGBA, GL_FLOAT,
                      GLsizei(pixels.size() * sizeof(float)), pixels.data());
  };
  auto sample = [&](int x, int y, int c) {
    return pixels[(y * 256 + x) * 4 + c];
  };
  read();
  for (int x = 112; x < 144; ++x)
    require(sample(x, 129, 2) > .25f && sample(x, 129, 1) > .1f,
            "gap in swept capsule");
  auto before = pixels;
  // Opposite edges move in both axes, including a fractional camera cell.
  field.step(eye + Axis{-3.09, .6, 1.46}, .5, {});
  read();
  for (int y = 1; y < 250; ++y)
    for (int x = 1; x < 244; ++x) {
      int source = ((y + 6) * 256 + x + 12) * 4;
      require(std::abs(sample(x, y, 0) - before[source]) < .002f &&
                  std::abs(sample(x, y, 2) - before[source + 2]) < .002f,
              "world-fixed wake changed across rebase");
    }
  require(std::abs(sample(116, 123, 3) - .5) < .001, "recovery clock");
  for (int i = 0; i < 25; ++i)
    field.step(eye, .5, {});
  require(!field.active(), "wake did not sleep after recovery");
  actors[15].position = eye + Axis{21, 0, 0};
  field.step(eye, .1, actors);
  read();
  require(sample(128, 129, 2) == 0, "stale wake connected across inactivity");

  // A fast craft may cross the entire patch between two frames. Neither
  // endpoint is resident, but the intervening sweep still reaches the viewer.
  actors = {};
  actors[8] = {eye + Axis{104, 0, 0}, {-1050, 0, 0}, 1.2f, 2.f, 0,
               BodyType::Scout};
  field.step(eye, .2, actors, true);
  actors[8].position = eye + Axis{-106, 0, 0};
  field.step(eye, .2, actors);
  read();
  require(sample(128, 129, 2) > .5f, "offscreen swept hull skipped");

  for (int i = 0; i < 16; ++i)
    actors[i] = {
        eye + Axis{3. * i - 22.5, 0, 7}, {}, .45f, .8f, .9f, BodyType::Runner};
  field.step(eye, .1, actors, true);
  read();
  for (int i = 0; i < 16; ++i)
    require(sample(218 - 12 * i, 156, 2) > .8f,
            "missing simultaneous interactor");

  // Cross the 2 km tangent-basis change with a brush mark on the seam.
  BrushWake rolling;
  Axis moving = eye;
  actors = {};
  for (int k = 0; k <= 64; ++k) {
    moving = normalized(eye + Axis{32. * k, 0, 0}) * radius;
    actors[0] = {moving, {}, .45f, 1.f, .8f, BodyType::Player};
    rolling.step(moving, .3, actors);
  }
  moving = normalized(eye + Axis{2050, 0, 0}) * radius;
  rolling.step(moving, .1, {});
  glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
  glGetTextureImage(rolling.texture(), 0, GL_RGBA, GL_FLOAT,
                    GLsizei(pixels.size() * sizeof(float)), pixels.data());
  require(sample(136, 128, 2) > .5, "wake lost at tangent basis change");

  GLuint query[2];
  glGenQueries(2, query);
  std::vector<double> times;
  for (int i = 0; i < 72; ++i) {
    glQueryCounter(query[0], GL_TIMESTAMP);
    actors[0] = {eye + Axis{0, 0, i * .04}, {0, 0, 2.4f}, .4f, 1.6f, .3f,
                 BodyType::Player};
    field.step(eye, 1. / 60, actors);
    glQueryCounter(query[1], GL_TIMESTAMP);
    GLuint64 a, b;
    glGetQueryObjectui64v(query[0], GL_QUERY_RESULT, &a);
    glGetQueryObjectui64v(query[1], GL_QUERY_RESULT, &b);
    if (i >= 8)
      times.push_back((b - a) * 1.e-6);
  }
  glDeleteQueries(2, query);
  std::sort(times.begin(), times.end());
  std::printf("256x256 wake, one moving-body slot, 64 samples, GPU median %.4f "
              "ms, p95 %.4f ms\n",
              times[32], times[60]);
}

// Teleports, spawns, pauses and still frames must never draw a trench or
// leave a mark at the planet centre.
void edgeTest() {
  Axis eye{0, radius, 0};
  std::vector<float> pixels(256 * 256 * 4);
  auto read = [&](const BrushWake &field) {
    glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
    glGetTextureImage(field.texture(), 0, GL_RGBA, GL_FLOAT,
                      GLsizei(pixels.size() * sizeof(float)), pixels.data());
  };
  auto strongest = [&](int x0, int x1, int y0, int y1) {
    float m = 0;
    for (int y = y0; y < y1; ++y)
      for (int x = x0; x < x1; ++x)
        m = std::max(m, std::hypot(pixels[(y * 256 + x) * 4],
                                   pixels[(y * 256 + x) * 4 + 1],
                                   pixels[(y * 256 + x) * 4 + 2]));
    return m;
  };

  // An inactive vehicle reports the origin of the planet.
  {
    BrushWake field;
    BrushBodies ghost{};
    ghost[8] = {{}, {}, 2.4f, 2.1f, 1.f, BodyType::Scout};
    for (int i = 0; i < 3; ++i)
      field.step(eye, 1. / 60, ghost);
    require(!field.active(), "ghost body at planet centre woke the field");
  }

  // The last wildlife slot bends leaves along a continuous hoof sweep. Two
  // different animals reusing that slot must never connect their tracks.
  {
    BrushWake field;
    BrushBodies animals{};
    auto &body = animals[9 + MicroHydrator::capacity - 1];
    body = {eye + Axis{-7, 0, 0}, {5, 0, 0}, .45f, 1.3f, 0,
            BodyType::Fauna, 1};
    field.step(eye, .1, animals);
    body.position = eye + Axis{-3, 0, 0};
    field.step(eye, .1, animals);
    body.position = eye + Axis{5, 0, 0};
    ++body.identity;
    field.step(eye, .1, animals);
    read(field);
    require(strongest(146, 150, 126, 132) > .3f, "missing hoof sweep");
    require(strongest(123, 132, 126, 132) == 0, "reused animal slot swept a false track");
  }

  // A 40 m jump within one frame marks both ends and nothing between.
  {
    BrushWake field;
    BrushBodies actors{};
    actors[1] = {eye + Axis{-20, 0, 0}, {}, .3f, .4f, .8f, BodyType::Runner};
    field.step(eye, 1. / 60, actors);
    actors[1].position = eye + Axis{20, 0, 0};
    field.step(eye, 1. / 60, actors);
    read(field);
    require(strongest(96, 160, 120, 138) == 0, "teleport drew a trench");
    require(strongest(40, 56, 120, 138) > .2f &&
                strongest(200, 216, 120, 138) > .2f,
            "teleport lost an endpoint");

    // Still captures hold every mark at its age.
    auto held = pixels;
    for (int i = 0; i < 4; ++i)
      field.step(eye, 0, {});
    read(field);
    require(field.active() && pixels == held, "zero dt aged the wake");

    // A long pause drops history and draws no sweep across the gap.
    actors[1].position = eye + Axis{-4, 0, 0};
    field.step(eye, 30, actors);
    actors[1].position = eye + Axis{4, 0, 0};
    field.step(eye, 30, actors);
    read(field);
    require(strongest(40, 56, 120, 138) == 0 &&
                strongest(200, 216, 120, 138) == 0,
            "pause kept stale history");
    require(strongest(116, 140, 120, 138) == 0 &&
                std::max(strongest(108, 116, 120, 138),
                         strongest(140, 148, 120, 138)) > .2f,
            "pause swept across the gap");
  }
}

void responseTest() {
  auto program =
      buildProgram("brush-profile-test.comp",
                   std::string("#version 460 core\n") + responseGLSL + R"(
layout(local_size_x=1) in;
layout(std430,binding=0) buffer Samples { vec4 offsets[]; };
uniform float age;
void main() {
  int i=int(gl_GlobalInvocationID.x);
  int k=i%14;
  float tissue=i>=28?16.:4.;
  if(i>=42) {
    const float treeTissues[8]=float[](0.,7.,8.,9.,10.,16.,-1.,1.);
    k=-1; tissue=treeTissues[i-42];
  }
  vec3 point=i>=14 && i<28?vec3(.21,0,.13):vec3(.21,.70,.13);
  int p=responseProfile(k,tissue);
  offsets[i]=vec4(brushOffset(p,point,vec4(.8,.25,.75,age),.7),float(p));
})");
  GLuint buffer;
  glCreateBuffers(1, &buffer);
  using Output = std::array<std::array<float, 4>, 50>;
  glNamedBufferData(buffer, sizeof(Output), nullptr, GL_DYNAMIC_READ);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buffer);
  auto evaluate = [&](float age) {
    Output v{};
    program->use();
    program->set("age", age);
    glDispatchCompute(v.size(), 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetNamedBufferSubData(buffer, 0, sizeof(v), v.data());
    return v;
  };
  auto peak = evaluate(0), spring = evaluate(.66), wake = evaluate(1.4),
       late = evaluate(11.9);
  auto length = [](const auto &v) { return std::hypot(v[0], v[1], v[2]); };
  const int profiles[]{1, 2, 3, 0, 1, 4, 2, 5, 0, 0, 0, 5, 3, 0};
  for (int i = 0; i < 14; ++i) {
    require(peak[i][3] == profiles[i], "unclassified ground mesh");
    if (profiles[i] == 0)
      require(length(peak[i]) == 0, "rigid mesh displaced");
    if (profiles[i] != 5)
      require(length(peak[i + 14]) == 0, "detached root plane");
    require(length(peak[i + 28]) == 0, "root collar displaced");
  }
  // Bark, moss, capsules, bracts, roots and crown cards stay on the tree.
  for (int i = 42; i < 49; ++i)
    require(length(peak[i]) == 0, "woody tree structure displaced");
  require(length(peak[49]) > 0, "low canopy leaf did not respond");
  require(peak[0][0] > .4 && spring[0][0] < -.1 && wake[0][0] > .1,
          "fern lacks spring overshoot");
  require(peak[6][0] > peak[0][0] && peak[6][1] < peak[0][1],
          "grass slipstream signature");
  require(length(peak[2]) < .40 * length(peak[0]) &&
              std::abs(peak[2][2] - evaluate(.08f)[2][2]) > .04,
          "stiff shrub tremor");
  require(peak[5][0] < 0 && peak[5][1] < -.3 && wake[5][1] < -.1,
          "sorrel fold and slow unfurl");
  require(peak[11][1] > 0 && peak[11][1] < .03 && wake[11][1] < .001,
          "litter lift/settle");
  for (int i = 0; i < 14; ++i)
    require(length(late[i]) < .009, "did not recover");
  glDeleteBuffers(1, &buffer);
}

void projectionTest() {
  // Exercise the actual GLSL lookup, including exact grid nodes and open
  // triangle interiors. CPU tests cover the derivative limits on both sides.
  struct Sample {
    std::array<float, 4> direction;
    std::array<int, 4> triangle;
    std::array<float, 4> weights;
  };
  std::vector<Sample> samples;
  for (int y = 0; y <= 64; ++y)
    for (int x = 0; x <= 64; ++x) {
      V3 ray = impostor::decode({x / 32.f - 1, y / 32.f - 1});
      samples.push_back({{ray.x, ray.y, ray.z, 0}, {}, {}});
    }
  auto program = buildProgram("test-crown-lookup.comp",
                              "#version 460 core\n" + crownGLSL + R"GLSL(
layout(local_size_x=1) in;
struct Sample { vec4 ray; ivec4 triangle; vec4 weights; };
layout(std430,binding=0) buffer Grid { Sample sampleGrid[]; };
void main() {
  uint i=gl_GlobalInvocationID.x;
  int t; ivec3 ids; vec3 w;
  projection(sampleGrid[i].ray.xyz,t,ids,w);
  sampleGrid[i].triangle=ivec4(ids,t);
  sampleGrid[i].weights=vec4(w,0);
}
)GLSL");
  GLuint buffer;
  glCreateBuffers(1, &buffer);
  auto bytes = GLsizeiptr(samples.size() * sizeof(Sample));
  glNamedBufferData(buffer, bytes, samples.data(), GL_DYNAMIC_READ);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buffer);
  program->use();
  glDispatchCompute(GLuint(samples.size()), 1, 1);
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
  glGetNamedBufferSubData(buffer, 0, bytes, samples.data());
  glDeleteBuffers(1, &buffer);
  for (auto &s : samples) {
    auto d = s.direction;
    auto expected = impostor::lookup(impostor::encode({d[0], d[1], d[2]}));
    auto ids = impostor::nodes(expected.triangle);
    std::array<float, impostor::views> difference{};
    difference[ids[0]] = expected.weights.x;
    difference[ids[1]] = expected.weights.y;
    difference[ids[2]] = expected.weights.z;
    require(s.triangle[3] >= 0 && s.triangle[3] < impostor::triangles,
            "GPU chart index");
    auto chart = impostor::nodes(s.triangle[3]);
    // Either adjacent triangle can own a point exactly on its shared edge.
    for (int i = 0; i < 3; ++i) {
      require(s.triangle[i] == chart[i], "GPU chart and view packing disagree");
      difference[chart[i]] -= s.weights[i];
    }
    for (float e : difference)
      require(std::abs(e) < 2.e-5f, "GPU crown blend differs from baker");
  }
}

void cleanShader(GLenum stage, const std::string &source) {
  GLuint shader = glCreateShader(stage);
  auto specialized = planet::worldShaderSource(source);
  auto code = specialized.c_str();
  glShaderSource(shader, 1, &code, nullptr);
  glCompileShader(shader);
  GLint ok = 0, log = 0;
  glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
  glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &log);
  if (log > 1) {
    std::string text(size_t(log), '\0');
    glGetShaderInfoLog(shader, log, nullptr, text.data());
    std::cerr << text << '\n';
  }
  glDeleteShader(shader);
  require(ok && log <= 1, "foliage shader compile log");
}
} // namespace

int main() {
  Display display;
  try {
    Options o;
    o.width = o.height = 64;
    o.capture = "hidden";
    display.open(o);
    if (!GLEW_VERSION_4_6)
      throw std::runtime_error("OpenGL 4.6 required");
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 77;
  }
  try {
    for (bool caster : {false, true})
      for (bool cards : {false, true}) {
        cleanShader(GL_VERTEX_SHADER, foliageVertex(caster, cards));
        cleanShader(GL_FRAGMENT_SHADER, foliageFragment(caster, cards));
        auto program =
            buildProgram("brush-parity.glsl", foliageVertex(caster, cards),
                         foliageFragment(caster, cards));
        GLint log = 0;
        glGetProgramiv(program->id, GL_INFO_LOG_LENGTH, &log);
        require(log <= 1, "foliage link log");
      }
    cleanShader(GL_VERTEX_SHADER, bakeVertex);
    cleanShader(GL_FRAGMENT_SHADER, bakeFragment);
    auto bake = buildProgram("test-crown-bake.glsl", bakeVertex, bakeFragment);
    cleanShader(GL_COMPUTE_SHADER, wakeCompute);
    cleanShader(GL_COMPUTE_SHADER, cullSource);
    cleanShader(GL_VERTEX_SHADER, pollenVertex);
    cleanShader(GL_FRAGMENT_SHADER, pollenFragment);
    auto wakeProgram = buildProgram("brush-deposit.comp", wakeCompute);
    auto cullProgram = buildProgram("brush-cull.comp", cullSource);
    auto moteProgram =
        buildProgram("brush-mote.glsl", pollenVertex, pollenFragment);
    for (const auto *program : {wakeProgram.get(), cullProgram.get(),
                                moteProgram.get(), bake.get()}) {
      GLint log = 0;
      glGetProgramiv(program->id, GL_INFO_LOG_LENGTH, &log);
      require(log <= 1, "brush program link log");
    }
    projectionTest();
    fieldTest();
    edgeTest();
    responseTest();
    require(glGetError() == GL_NO_ERROR, "foliage GL error");
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
