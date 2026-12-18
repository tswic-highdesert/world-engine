// Use the same projection, compute program and texture storage as a scene.
#define main outcrop_main
#include "main.cpp"
#undef main
#include <cstring>
#include <random>

using namespace planet;
namespace {
void require(bool yes, const char *what) {
  if (!yes)
    throw std::runtime_error(what);
}

void reduction() {
  // Every source texel must contribute exactly once, including both odd
  // edges and their corner. A sky pixel anywhere must reach the final mip.
  for (int width = 1; width <= 17; ++width)
    for (int height = 1; height <= 15; ++height) {
      for (int axis : {width, height}) {
        int parents = std::max(1, axis / 2), total = 0;
        for (int i = 0; i < parents; ++i) {
          int end = hiz::edgeEnd(i, parents, axis);
          require(2 * i == total && end <= axis && end > 2 * i,
                  "Gap or overlap in min reduction");
          total = end;
        }
        require(total == axis, "Odd final texel was dropped");
      }
    }
}

void projection() {
  constexpr float nearZ = .25f;
  require(!hiz::canProject(-3, 1, nearZ) && !hiz::canProject(1.25f, 1, nearZ),
          "Behind-eye or near-plane intersection was eligible for culling");
  std::mt19937 rng(51);
  std::uniform_real_distribution<float> random(-1, 1);
  for (int i = 0; i < 30000; ++i) {
    const float z = 24 + 20 * random(rng), x = 31 * random(rng), r = 1.7f;
    const float scale = 1.8f, jitter = .0011f;
    const float clip = x * scale + jitter * z,
                pad = r * std::hypot(scale, jitter);
    V3 sample = unit({random(rng), random(rng), random(rng)}) * r;
    float pixel = (x + sample.x) * scale / (z + sample.z) + jitter;
    require(hiz::lowerEdge(clip, pad, z, r) <= pixel &&
                hiz::upperEdge(clip, pad, z, r) >= pixel,
            "Projected sphere bound shrank");
    float nearest = nearZ / (z - r), surface = nearZ / (z + sample.z);
    require(!hiz::hidden(nearest, surface) && !hiz::hidden(nearest, 0.f),
            "Visible sphere or sky falsely occluded");
    require(hiz::hidden(nearest, nearZ / (z - r - .5f)),
            "Solid front occluder missed");
  }
  for (int z = 2; z < 3000; ++z)
    require(hiz::crownPixels(10, 800, z) < hiz::crownPixels(10, 800, z - 1),
            "Projected height increases with distance");
  require(hiz::crownPixels(10, 800, 2000) == 4, "Four-pixel far bin threshold");
}

void cameraHistory() {
  RenderFrame f;
  f.historyReset = false;
  require(hiz::cameraContinuous(f, f, false, true),
          "Steady camera lost history");
  require(!hiz::cameraContinuous(f, f, true, true),
          "Explicit cut kept history");
  require(!hiz::cameraContinuous(f, f, false, false), "Resize kept history");
  RenderFrame moved = f;
  moved.historyReset = true;
  require(!hiz::cameraContinuous(f, moved, false, true),
          "History reset ignored");
  moved = f;
  moved.reversedZ = false;
  require(!hiz::cameraContinuous(moved, f, false, true),
          "Forward-Z history accepted");
  moved = f;
  moved.eyeD.x += 600;
  require(!hiz::cameraContinuous(f, moved, false, true),
          "Teleport kept history");
  moved = f;
  moved.forward = moved.forward * -1;
  require(!hiz::cameraContinuous(f, moved, false, true),
          "Rotation cut kept history");
}

void pyramidTest() {
  hiz::Pyramid pyramid(true);
  RenderFrame f;
  f.historyReset = false;
  for (auto [w, h] : {std::pair{17, 9}, std::pair{1, 13}, std::pair{18, 1},
                      std::pair{3, 5}}) {
    std::vector<float> input(w * h);
    for (int i = 0; i < w * h; ++i)
      input[i] = float((i * 13) % 41 + 1) / 48;
    input.back() = 0;
    GLuint source;
    glCreateTextures(GL_TEXTURE_2D, 1, &source);
    glTextureStorage2D(source, 1, GL_R32F, w, h);
    glTextureSubImage2D(source, 0, 0, 0, w, h, GL_RED, GL_FLOAT, input.data());
    pyramid.begin(f, w, h, false);
    require(!pyramid.ready(), "Resize kept old depth");
    pyramid.build(f, source);
    GLint output = 0;
    glGetIntegeri_v(GL_IMAGE_BINDING_NAME, 0, &output);
    glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
    int nx = w, ny = h;
    for (int level = 0;; ++level) {
      std::vector<float> actual(nx * ny);
      glGetTextureImage(output, level, GL_RED, GL_FLOAT,
                        GLsizei(actual.size() * 4), actual.data());
      require(actual == input, "GPU mip disagrees with conservative minimum");
      if (nx == 1 && ny == 1)
        break;
      int mx = std::max(1, nx / 2), my = std::max(1, ny / 2);
      std::vector<float> reference(mx * my, 1);
      // Independent oracle: every parent receives all children, including
      // the unpaired right column/bottom row of a floor-sized mip level.
      for (int y = 0; y < ny; ++y)
        for (int x = 0; x < nx; ++x) {
          auto &parent =
              reference[std::min(my - 1, y / 2) * mx + std::min(mx - 1, x / 2)];
          parent = std::min(parent, input[y * nx + x]);
        }
      input = std::move(reference);
      nx = mx;
      ny = my;
    }
    pyramid.begin(f, w, h, false);
    require(pyramid.ready(), "Steady camera lost valid history");
    pyramid.build(f, source);
    pyramid.begin(f, w, h, true);
    require(!pyramid.ready(), "Explicit cut kept previous pyramid");
    glDeleteTextures(1, &source);
  }
}
// Random spheres against a pyramid with odd axes. A sphere reported hidden
// must be behind every full-resolution pixel of its guarded rectangle, and
// the exact-level test must still reject most of the spheres that are.
void footprintTest() {
  constexpr int w = 67, h = 41, n = 4096;
  RenderFrame f;
  f.nearZ = 1;
  f.aspect = float(w) / h;
  f.historyReset = false;
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> unit(0, 1);
  std::vector<float> depth(w * h);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      // Occluder blocks of varying distance, a few sky pixels and one
      // narrow gap column so footprints that straddle it stay visible.
      std::mt19937 block(unsigned((y / 5) * 97 + x / 3));
      float z = 3 + 30 * std::uniform_real_distribution<float>(0, 1)(block);
      depth[y * w + x] = x == 40 || (x * 7 + y * 3) % 113 == 0 ? 0 : 1 / z;
    }
  GLuint tex;
  glCreateTextures(GL_TEXTURE_2D, 1, &tex);
  glTextureStorage2D(tex, 1, GL_R32F, w, h);
  glTextureSubImage2D(tex, 0, 0, 0, w, h, GL_RED, GL_FLOAT, depth.data());
  hiz::Pyramid pyramid(true);
  pyramid.begin(f, w, h, false);
  pyramid.build(f, tex);
  auto shader = buildProgram("test-hiz-footprint.comp",
                             "#version 460 core\n" + hiz::testGLSL + R"GLSL(
    layout(local_size_x=64) in;
    layout(std430,binding=1) readonly buffer Spheres { vec4 spheres[]; };
    layout(std430,binding=2) writeonly buffer Results { ivec4 results[]; };
    void main() {
      uint i=gl_GlobalInvocationID.x;
      vec4 s=spheres[i];
      // The guarded rectangle, as hizOccluded computes it.
      vec4 c=hizVP*vec4(s.xyz+hizEyeDelta,1.);
      vec2 pad=s.w*hizRowLength;
      vec2 lo=vec2(lowerEdge(c.x,pad.x,c.w,s.w),lowerEdge(c.y,pad.y,c.w,s.w));
      vec2 hi=vec2(upperEdge(c.x,pad.x,c.w,s.w),upperEdge(c.y,pad.y,c.w,s.w));
      ivec2 size=textureSize(hizDepth,0);
      ivec2 a=ivec2(floor((.5*lo+.5)*size))-1, b=ivec2(floor((.5*hi+.5)*size))+1;
      bool hiddenSphere=hizOccluded(s.xyz,s.w);
      // The original C1 test: four texels one level above the footprint.
      bool coarse=false;
      if(hiddenSphere || all(greaterThanEqual(a,ivec2(0))) && all(lessThan(b,size))) {
        ivec2 span=b-a;
        int level=min(textureQueryLevels(hizDepth)-1,findMSB(max(1,max(span.x,span.y)))+1);
        ivec2 last=textureSize(hizDepth,level)-1, p=min(a>>level,last), q=min(b>>level,last);
        float d=min(min(texelFetch(hizDepth,p,level).r,texelFetch(hizDepth,q,level).r),
                    min(texelFetch(hizDepth,ivec2(p.x,q.y),level).r,
                        texelFetch(hizDepth,ivec2(q.x,p.y),level).r));
        coarse=canProject(c.w,s.w,hizNear) && all(greaterThanEqual(lo,vec2(-1))) &&
               all(lessThanEqual(hi,vec2(1))) && hidden(hizNear/(c.w-s.w),d);
      }
      results[2*i]=ivec4(hiddenSphere,a,floatBitsToInt(hizNear/(c.w-s.w)));
      results[2*i+1]=ivec4(b,int(canProject(c.w,s.w,hizNear)),int(coarse));
    }
  )GLSL");
  std::vector<std::array<float, 4>> spheres(n);
  for (auto &s : spheres) {
    float z = 2 + 70 * unit(rng), r = .05f + 4 * unit(rng) * unit(rng);
    s = {(unit(rng) * 2 - 1) * z * f.aspect * .6f,
         (unit(rng) * 2 - 1) * z * .6f, z, r};
  }
  GLuint buffers[2];
  glCreateBuffers(2, buffers);
  glNamedBufferData(buffers[0], n * 16, spheres.data(), GL_STATIC_DRAW);
  glNamedBufferData(buffers[1], n * 32, nullptr, GL_DYNAMIC_READ);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, buffers[0]);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, buffers[1]);
  shader->use();
  pyramid.bind(*shader, f);
  glDispatchCompute(n / 64, 1, 1);
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
  std::vector<std::array<int, 8>> results(n);
  glGetNamedBufferSubData(buffers[1], 0, n * 32, results.data());
  int culled = 0, behind = 0, coarse = 0;
  for (auto &r : results) {
    float nearest;
    std::memcpy(&nearest, &r[3], 4);
    bool inside = r[6] && r[1] >= 0 && r[2] >= 0 && r[4] < w && r[5] < h;
    bool covered = inside;
    for (int y = r[2]; covered && y <= r[5]; ++y)
      for (int x = r[1]; covered && x <= r[4]; ++x)
        covered = hiz::hidden(nearest, depth[y * w + x]);
    require(!r[0] || covered, "Hi-Z culled a sphere with a visible pixel");
    culled += r[0];
    behind += covered;
    coarse += r[7];
  }
  std::fprintf(stderr, "Hi-Z footprint: %d of %d hidden spheres culled, %d "
               "by the coarse test\n", culled, behind, coarse);
  require(behind > n / 20 && culled * 10 >= behind * 8 && culled > coarse,
          "Exact-level Hi-Z test rejects too few hidden spheres");
  glDeleteBuffers(2, buffers);
  glDeleteTextures(1, &tex);
}
// Feed a compact list directly to the production indirect rescue. The second
// workgroup is partial. Equal-sized trees straddle a wall's silhouette.
void rescueTest() {
  constexpr int w = 65, h = 37, n = 67;
  RenderFrame f;
  f.nearZ = 1;
  f.aspect = float(w) / h;
  f.historyReset = false;
  std::vector<float> depth(w * h, 0);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w / 2; ++x)
      depth[y * w + x] = .2f;
  GLuint tex;
  glCreateTextures(GL_TEXTURE_2D, 1, &tex);
  glTextureStorage2D(tex, 1, GL_R32F, w, h);
  glTextureSubImage2D(tex, 0, 0, 0, w, h, GL_RED, GL_FLOAT, depth.data());
  hiz::Pyramid pyramid(true);
  pyramid.begin(f, w, h, false);
  pyramid.build(f, tex);
  auto shader = buildProgram("test-tree-rescue.comp", flora::rescueSource);
  shader->use();
  pyramid.bind(*shader, f);
  shader->set("ahead", f.forward);
  shader->set("countStats", 1);
  shader->set("focalPixels", 0.f);
  // The pre-measurement tree sphere: centre at 0.52, radius 1.65 heights,
  // for both the detailed meshes and the crown cards.
  std::array<float, 8> bounds{.52f, 1.65f, 1.65f, 0, 0, 0, 0, 0};
  glUniform4fv(shader->loc("plantBounds[0]"), 2, bounds.data());
  glUniform4fv(shader->loc("plantBounds[34]"), 2, bounds.data());
  std::array<std::array<float, 32>, n> instances{};

  for (int i = 0; i < n; ++i) {
    instances[i][0] = (i % 2) ? 40.f : -40.f;
    instances[i][2] = 100;
    instances[i][3] = 1;
    instances[i][9] = 1;
  }
  std::array<flora::Command, flora::meshCount * 5> draws{};
  GLuint buffers[3];
  glCreateBuffers(3, buffers);
  glNamedBufferData(buffers[0], sizeof(draws), draws.data(), GL_DYNAMIC_DRAW);
  glNamedBufferData(buffers[1], sizeof(instances), instances.data(),
                    GL_STATIC_DRAW);
  glNamedBufferData(buffers[2], 8 * n, nullptr, GL_DYNAMIC_DRAW);

  for (int i = 0; i < 3; ++i)
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, i + 1, buffers[i]);
  hiz::RescueList queue;
  auto fill = buildProgram("test-queue.comp",
                           "#version 460 core\n" + hiz::rescueGLSL + R"GLSL(
    layout(local_size_x=64) in;
    void main() {
      uint i=gl_GlobalInvocationID.x;
      if(i<67u) deferCandidate(i<<5);
    }
  )GLSL");
  queue.reset(n);
  fill->use();
  glDispatchCompute(2, 1, 1);
  shader->use();
  queue.dispatch();
  glGetNamedBufferSubData(buffers[0], 0, sizeof(draws), draws.data());
  require(queue.counts().rescued == n / 2,
          "Partial workgroup failed to rescue visible crowns");
  for (int i = 0; i < int(draws.size()); ++i)
    require(draws[i].instances == (i == 4 * flora::meshCount + 9 ? n / 2u : 0u),
            "Rescue changed another color or shadow bin");
  std::array<GLuint, n * 2> refs;
  glGetNamedBufferSubData(buffers[2], 0, sizeof(refs), refs.data());
  std::array<bool, n> seen{};
  for (int i = 0; i < n / 2; ++i) {
    GLuint id = refs[2 * i];
    require(id < n && id % 2 && !seen[id], "Wrong or duplicate rescued tree");
    seen[id] = true;
  }
  glDeleteBuffers(3, buffers);
  glDeleteTextures(1, &tex);
}
} // namespace
int main(int argc, char **argv) {
  try {
    reduction();
    projection();
    cameraHistory();
    if (argc == 2 && std::string_view(argv[1]) == "--cpu-only")
      return 0;
    Display display;
    Options o;
    o.width = o.height = 64;
    o.capture = "hidden";
    display.open(o);
    pyramidTest();
    footprintTest();
    rescueTest();
    require(glGetError() == GL_NO_ERROR, "Hi-Z OpenGL error");
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
