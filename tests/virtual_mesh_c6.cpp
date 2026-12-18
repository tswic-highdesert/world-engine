// Exercise the hierarchy and the exact shader used by rigid planet props.
#define main outcrop_main
#include "main.cpp"
#undef main
#include <set>
namespace {
using namespace planet;
void require(bool v, const char *s) {
  if (!v)
    throw std::runtime_error(s);
}
struct Patch {
  static constexpr int side = 65;
  std::vector<V3> p;
  std::vector<uint32_t> indices;
  cluster::Dag dag;
  Patch() {
    for (int y = 0; y < side; ++y)
      for (int x = 0; x < side; ++x) {
        float xx = x / 32.f - 1, yy = y / 32.f - 1;
        p.push_back({xx, yy, .07f * std::sin(8 * xx) * std::cos(6 * yy)});
        if (!x || !y)
          continue;
        uint32_t a = uint32_t(y * side + x - side - 1), b = a + 1, c = a + side,
                 d = c + 1;
        indices.insert(indices.end(), {a, b, c, b, d, c});
      }
    dag = cluster::cook(p, indices.data(), indices.size());
  }
};
void topology(const Patch &patch) {
  const auto &d = patch.dag;
  require(d.nodes.size() > 100, "Missing hierarchy");
  for (const auto &n : d.nodes) {
    require(n.count > 0 && n.count <= 384, "Triangle budget");
    auto it = d.indices.begin() + n.first;
    std::set<uint32_t> vertices(it, it + n.count);
    require(vertices.size() <= 64, "Vertex budget");
    for (auto i : vertices) {
      V3 v = patch.p[i] - n.center;
      require(dot(v, v) <= n.radius * n.radius + 1e-5f, "Sphere");
    }
    if (n.refined >= 0) {
      auto &g = d.groups[n.group], &h = d.groups[n.refined];
      V3 delta = g.center - h.center;
      require(g.error > h.error &&
                  g.radius + 1e-5f >= h.radius + std::sqrt(dot(delta, delta)),
              "DAG monotonicity");
    }
  }
  size_t minTris = patch.indices.size() / 3, maxTris = 0;
  for (float distance : {.5f, 1.f, 3.f, 7.f, 17.f, 50.f, 150.f, 1400.f, 9000.f})
    for (float target : {0.f, .1f, .5f, 1.f, 2.f}) {
      auto error = [&](int id) {
        auto g = d.groups[id];
        return g.error * 935.f /
               std::max(.24f, distance - g.center.z - g.radius);
      };
      std::map<std::pair<unsigned, unsigned>, std::pair<int, int>> edges;
      double area = 0;
      size_t tris = 0;
      for (auto n : d.nodes)
        if ((n.refined < 0 || error(n.refined) <= target) &&
            error(n.group) > target) {
          for (unsigned j = n.first; j < n.first + n.count; j += 3) {
            unsigned a = d.indices[j], b = d.indices[j + 1],
                     c = d.indices[j + 2];
            float face =
                cross(patch.p[b] - patch.p[a], patch.p[c] - patch.p[a]).z;
            require(face >= 0 && a != b && b != c && c != a,
                    "Inverted or duplicate face");
            area += .5 * face;
            ++tris;
            for (int k = 0; k < 3; ++k) {
              auto u = d.indices[j + k], v = d.indices[j + (k + 1) % 3];
              auto &e = edges[std::minmax(u, v)];
              ++e.first;
              e.second += u < v ? 1 : -1;
            }
          }
        }
      int perimeter = 0;
      for (auto [edge, e] : edges) {
        if (e.first == 2) {
          require(e.second == 0, "Doubled or inverted interior edge");
          continue;
        }
        auto [u, v] = edge;
        bool border =
            (u / 65 == v / 65 && (u / 65 == 0 || u / 65 == 64) && v == u + 1) ||
            (u % 65 == v % 65 && (u % 65 == 0 || u % 65 == 64) && v == u + 65);
        require(e.first == 1 && border,
                "Open interior edge or changed exterior boundary");
        ++perimeter;
      }
      require(perimeter == 256 && std::abs(area - 4) < 1e-5,
              "Surface coverage");
      minTris = std::min(minTris, tris);
      maxTris = std::max(maxTris, tris);
    }
  require(maxTris == patch.indices.size() / 3 && minTris < maxTris / 2,
          "Cut did not simplify");
}
void bricks() {
  for (int seed : {2107, 4519, 8873}) {
    tree_bundle::Bundle tree;
    tree.load(fs::path(WORLD_DATA_DIR).parent_path() / "assets/trees" /
                  ("vault-tree-" + std::to_string(seed) + ".bin"),
              1, 0);
    auto v = crown::cook(tree);
    require(v.words.size() * 4 + 128 <= 256 * 1024 && v.occupied > 100,
            "Species budget");
    unsigned count = 0;
    for (int b = 0; b < 512; ++b)
      if (auto off = v.words[b]) {
        for (int j = 0; j < 64; ++j) {
          bool bit = (v.words[off + j / 32] >> (j % 32)) & 1;
          bool density = (v.words[off + 66 + j / 2] >> (16 * (j % 2))) & 255;
          require(bit == density, "Brick occupancy mismatch");
          count += bit;
        }
      }
    require(count == v.occupied, "Lost occupied voxel");
  }
  // A right triangle spanning the unit square at fixed Z occupies exactly
  // 32+31+...+1 cells. Touching a corner contributes zero area.
  tree_bundle::Bundle fixture;
  tree_bundle::Site site{};
  site.high = {1, 1, 0};
  site.levels[0] = {0, 3, 0};
  fixture.sites.push_back(site);
  for (V3 p : {V3{-1, 0, 0}, V3{1, 0, 0}, V3{-1, 1, 0}})
    fixture.vertices.push_back({p, {0, 0, 1}, 0, 0, 55});
  fixture.indices = {0, 1, 2};
  require(crown::cook(fixture).occupied == 528, "Triangle area voxelization");
  crown::PageCache cache;
  for (int i = 0; i < crown::PageCache::slots; ++i)
    require(cache.touch(i).slot == i, "Page alias");
  cache.touch(0);
  require(cache.touch(99999).slot == 1 && cache.touch(0).slot == 0 &&
              cache.evictions == 1,
          "LRU eviction");
  require(cache.size() * crown::PageCache::pageBytes == 64u * 1024 * 1024,
          "Arena budget");
}
void samplerBudget() {
  auto audit = [](const Program &p) {
    // Count each stage separately: per-stage texture unit limits apply.
    GLint uniforms = 0, samplers[2]{};
    constexpr GLenum props[] = {GL_TYPE, GL_ARRAY_SIZE,
                                GL_REFERENCED_BY_VERTEX_SHADER,
                                GL_REFERENCED_BY_FRAGMENT_SHADER};
    glGetProgramInterfaceiv(p.id, GL_UNIFORM, GL_ACTIVE_RESOURCES, &uniforms);
    for (int i = 0; i < uniforms; ++i) {
      GLint value[4]{};
      glGetProgramResourceiv(p.id, GL_UNIFORM, i, 4, props, 4, nullptr, value);
      switch (value[0]) {
      case GL_SAMPLER_2D:
      case GL_SAMPLER_2D_ARRAY:
      case GL_SAMPLER_3D:
      case GL_SAMPLER_CUBE:
      case GL_SAMPLER_2D_SHADOW:
      case GL_SAMPLER_2D_ARRAY_SHADOW:
      case GL_SAMPLER_CUBE_SHADOW:
      case GL_SAMPLER_CUBE_MAP_ARRAY:
      case GL_SAMPLER_2D_MULTISAMPLE:
      case GL_SAMPLER_BUFFER:
      case GL_INT_SAMPLER_2D:
      case GL_INT_SAMPLER_3D:
      case GL_INT_SAMPLER_2D_ARRAY:
      case GL_UNSIGNED_INT_SAMPLER_2D:
      case GL_UNSIGNED_INT_SAMPLER_3D:
      case GL_UNSIGNED_INT_SAMPLER_2D_ARRAY:
      case GL_UNSIGNED_INT_SAMPLER_BUFFER:
        for (int stage = 0; stage < 2; ++stage)
          if (value[2 + stage])
            samplers[stage] += value[1];
      }
    }
    require(samplers[0] <= 31, "Vertex sampler budget");
    require(samplers[1] <= 31, "Fragment sampler budget");
    return std::max(samplers[0], samplers[1]);
  };
  int peak = 0;
  for (auto pass : {flora::CameraPass::Coverage, flora::CameraPass::Equal,
                    flora::CameraPass::Forward}) {
    auto program =
        buildProgram("c6-far-test", flora::foliageVertex(false, true, true),
                     flora::foliageFragment(false, true, true, pass));
    peak = std::max(peak, audit(*program));
  }
  for (auto source : {std::pair{&propVertexSource, &propFragmentSource},
                      std::pair{&shellVertex, &shellFragment}}) {
    auto program =
        buildProgram("c6-material-test", *source.first, *source.second);
    peak = std::max(peak, audit(*program));
  }
  std::cout << "C6 maximum active samplers per stage " << peak << "\n";
}
void gpu(const Patch &patch) {
  RenderFrame frame;
  frame.forward = {0, 0, -1};
  frame.right = {1, 0, 0};
  frame.aspect = 1;
  auto cut = buildProgram("test-cut.comp", cluster::selector);
  Program shade(
      "#version 460 core\nlayout(location=0) in vec3 p;void "
      "main(){gl_Position=vec4(.5*p,1);}",
      "#version 460 core\nout vec4 color;void main(){color=vec4(1);}");
  cluster::GpuDag mesh(patch.dag);
  GLuint vao, vbo, q, depth;
  glCreateVertexArrays(1, &vao);
  glCreateBuffers(1, &vbo);
  glNamedBufferData(vbo, GLsizeiptr(patch.p.size() * sizeof(V3)),
                    patch.p.data(), GL_STATIC_DRAW);
  glVertexArrayVertexBuffer(vao, 0, vbo, 0, sizeof(V3));
  glEnableVertexArrayAttrib(vao, 0);
  glVertexArrayAttribFormat(vao, 0, 3, GL_FLOAT, GL_FALSE, 0);
  glBindVertexArray(vao);
  glCreateTextures(GL_TEXTURE_2D, 1, &depth);
  glTextureStorage2D(depth, 1, GL_R32F, 64, 64);
  float opaque = 1.f;
  glClearTexImage(depth, 0, GL_RED, GL_FLOAT, &opaque);
  glGenQueries(1, &q);
  auto submit = [&](float distance, float x, float mirror, float target,
                    GLuint occluder, const hiz::Pyramid *history = nullptr) {
    Matrix m = pbr_asset::identityMatrix();
    m.e[0] = mirror;
    m.e[12] = x;
    m.e[14] = -distance;
    glBeginQuery(GL_PRIMITIVES_GENERATED, q);
    mesh.draw(*cut, shade, frame, m, vao, 0, occluder, 935, true, target,
              history);
    glEndQuery(GL_PRIMITIVES_GENERATED);
    GLuint tris;
    glGetQueryObjectuiv(q, GL_QUERY_RESULT, &tris);
    return tris;
  };
  require(submit(4, 0, 1, 0, 0) == patch.indices.size() / 3,
          "Front-facing fine MDI draw");
  auto far = submit(150, 0, 1, 1, 0);
  require(far > 0 && far < patch.indices.size() / 3, "GPU coarse cut");
  // Fine mesh normals all lie in a hemisphere. A coarse meshlet can
  // contain an edge-on triangle and must fail open if its cone is too wide.
  require(submit(150, 0, -1, 0, 0) == 0, "Back-facing fine cone");
  require(submit(150, 0, -1, 1, 0) < far, "Back-facing coarse cones");
  require(submit(150, 400, 1, 1, 0) == 0, "Frustum cull");
  require(submit(150, 0, 1, 1, depth) == 0, "Current reversed-Z occluder");
  hiz::Pyramid history(true);
  history.begin(frame, 64, 64, true);
  history.build(frame, depth);
  frame.historyReset = false;
  history.begin(frame, 64, 64, false);
  require(history.ready(), "Previous pyramid");
  require(submit(150, 0, 1, 1, depth, &history) == 0, "Confirmed occluder");
  float sky = 0;
  glClearTexImage(depth, 0, GL_RED, GL_FLOAT, &sky);
  require(submit(150, 0, 1, 1, depth, &history) == far,
          "Disoccluded DAG cut not rescued");
  GLuint field;
  glCreateTextures(GL_TEXTURE_3D, 1, &field);
  glTextureStorage3D(field, 1, GL_RGBA8, 128, 128, 128);
  std::array<uint8_t, 4> medium{128, 0, 64, 128};
  glClearTexImage(field, 0, GL_RGBA, GL_UNSIGNED_BYTE, medium.data());
  crown::Tiles tiles;
  tiles.update(field, -64, -64, true);
  int page;
  glGetNamedBufferSubData(tiles.table(), 0, sizeof(page), &page);
  require(page >= 0, "Missing tile at chart origin");
  uint32_t word;
  glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
  glGetNamedBufferSubData(tiles.arena(),
                          page * crown::PageCache::pageBytes + 31 * 64 * 4, 4,
                          &word);
  require((word & 255) == 255 && ((word >> 8) & 255) >= 254 &&
              ((word >> 16) & 255) == 64,
          "Instance-free tile height, opacity or pigment");
  GLint64 size = 0;
  glGetNamedBufferParameteri64v(tiles.arena(), GL_BUFFER_SIZE, &size);
  require(size == crown::PageCache::budget, "Physical GPU arena allocation");
  glDeleteTextures(1, &field);
  glDeleteTextures(1, &depth);
  glDeleteQueries(1, &q);
  glDeleteBuffers(1, &vbo);
  glDeleteVertexArrays(1, &vao);
  require(glGetError() == GL_NO_ERROR, "GPU submission error");
}
} // namespace
int main() {
  try {
    Patch patch;
    topology(patch);
    bricks();
    Options o;
    o.width = o.height = 64;
    o.capture = "hidden";
    Display display;
    display.open(o);
    gpu(patch);
    samplerBudget();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
