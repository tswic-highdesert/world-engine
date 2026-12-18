#pragma once
#include "asset_paths.hpp"
#include "material_texture.hpp"
#include "planet_biosphere_shaders.hpp"
#include "planet_canopy_volume.hpp"
#include "planet_sites.hpp"
#include "planet_surface.hpp"
#include "planet_weather_model.hpp"
#include "tree_bundle.hpp"
#include "world_caves.hpp"
#include <json-c/json.h>

namespace planet::flora {
constexpr int passCount = 5;
struct Command {
  GLuint count, instances, firstIndex, baseVertex, firstInstance;
};
static_assert(sizeof(Command) == 20);
struct FoliageVertex {
  V3 p, n;
  float side, t, tissue, flex, u, v, ao;
};

struct Specimens {
  using Row = std::array<float, 4>;
  std::array<std::vector<Row>, 5> profiles;
  Specimens() {
    auto path = fs::path(WORLD_DATA_DIR) / "rosette_leaves/outlines.json";
    if (!fs::exists(path))
      return;
    std::unique_ptr<json_object, decltype(&json_object_put)> file(
        json_object_from_file(path.string().c_str()), json_object_put);
    if (!file || json_object_array_length(file.get()) != profiles.size())
      throw std::runtime_error("Invalid rosette outlines: " + path.string());
    for (size_t i = 0; i < profiles.size(); ++i) {
      auto *rows = json_object_array_get_idx(file.get(), i);
      for (size_t j = 0; j < json_object_array_length(rows); ++j) {
        auto *entry = json_object_array_get_idx(rows, j);
        Row row{};
        for (int k = 0; k < 4; ++k)
          row[k] = float(
              json_object_get_double(json_object_array_get_idx(entry, k)));
        profiles[i].push_back(row);
      }
      if (profiles[i].empty())
        throw std::runtime_error("Empty rosette outline");
    }
  }
  GLuint coverage() const {
    // The KTX alpha channel stores roughness. Reconstruct coverage from the
    // photographer's traced margins for both the shadow and colour passes.
    constexpr int dim = 1024;
    std::vector<uint8_t> pixels(dim * dim, 0);
    if (profiles[0].empty())
      return 0;
    for (const auto &profile : profiles) {
      for (int y = 0; y < dim; ++y) {
        float v = (y + .5f) / dim;
        auto it = std::lower_bound(
            profile.begin(), profile.end(), v,
            [](const Row &r, float value) { return r[3] < value; });
        if (it == profile.begin() || it == profile.end())
          continue;
        const Row &a = it[-1], &b = *it;
        float f = (v - a[3]) / (b[3] - a[3]);
        float left = (a[0] + f * (b[0] - a[0])) * dim,
              right = (a[2] + f * (b[2] - a[2])) * dim;
        for (int x = std::max(0, int(left)); x < std::min(dim, int(right) + 1);
             ++x)
          pixels[y * dim + x] = uint8_t(
              255 * std::clamp(std::min(x + 1.f - left, right - x), 0.f, 1.f));
      }
    }
    GLuint mask;
    glCreateTextures(GL_TEXTURE_2D, 1, &mask);
    glTextureStorage2D(mask, 11, GL_R8, dim, dim);
    glTextureSubImage2D(mask, 0, 0, 0, dim, dim, GL_RED, GL_UNSIGNED_BYTE,
                        pixels.data());
    glGenerateTextureMipmap(mask);
    glTextureParameteri(mask, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTextureParameteri(mask, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    return mask;
  }
  float bladeSide(float u, float v) const {
    int tile =
        std::clamp(int(u * profiles.size()), 0, int(profiles.size()) - 1);
    const auto &rows = profiles[tile];
    if (rows.empty())
      return std::clamp((u - (tile + .5f) / profiles.size()) / .08f, -1.f, 1.f);
    float t = std::clamp(
        (v - rows.front()[3]) / (rows.back()[3] - rows.front()[3]), 0.f, 1.f);
    auto profile = row(tile, t);
    float side = u - profile[1];
    return std::clamp(side / std::max(.001f, side < 0
                                                 ? profile[1] - profile[0]
                                                 : profile[2] - profile[1]),
                      -1.f, 1.f);
  }
  Row row(int specimen, float t) const {
    const auto &outline = profiles[specimen];
    if (!outline.empty())
      return outline[size_t(std::round(t * (outline.size() - 1)))];
    // Standalone builds without the scan assets keep the procedural blade.
    float rib = (specimen + .5f) / profiles.size();
    return {rib - .08f, rib, rib + .08f, t};
  }
};

struct MeshBuilder {
  std::vector<FoliageVertex> vertices;
  std::vector<GLuint> indices;
  std::array<Command, meshCount> meshes{};
  std::array<impostor::Atlas, 3> projections{};
  std::array<float, 3 * 32> rootRadius{};
  Specimens scans;
  int species = 0, detail = 0;
  static V3 radial(float a) { return {std::cos(a), 0, std::sin(a)}; }
  static float hash(int i) {
    return (geology::hash(uint32_t(i)) >> 8) * (1.f / 16777216);
  }
  void quad(unsigned a, unsigned b, unsigned c, unsigned d) {
    indices.insert(indices.end(), {a, c, b, b, c, d});
  }
  void tube(const std::vector<V3> &path, const std::vector<float> &width,
            int sides, bool fluted = false) {
    auto base = GLuint(vertices.size());
    for (size_t j = 0; j < path.size(); ++j) {
      float t = float(j) / (path.size() - 1);
      V3 tangent =
          unit(path[std::min(j + 1, path.size() - 1)] - path[j ? j - 1 : 0]);
      V3 right = unit(cross(tangent, std::abs(tangent.z) < .85f ? V3{0, 0, 1}
                                                                : V3{1, 0, 0}));
      V3 over = cross(tangent, right);
      for (int k = 0; k <= sides; ++k) {
        float u = float(k) / sides, a = 2.f * pi * u,
              flute = fluted ? std::cos(a * 6 + .85 * t) : 0;
        float r = width[j] * (1 + (.10f + .45f * std::pow(1 - t, 5.f)) * flute);
        V3 n = right * std::cos(a) + over * std::sin(a);
        V3 p = path[j] + n * r;
        V3 around = over * std::cos(a) - right * std::sin(a);
        if (fluted)
          n = unit(n + around * (6.f * (.10f + .45f * std::pow(1 - t, 5.f)) *
                                 std::sin(a * 6 + .85f * t)));
        if (j + 1 < path.size()) {
          V3 step = path[j + 1] - path[j];
          n = unit(n + tangent * ((width[j] - width[j + 1]) /
                                  std::max(.001f, std::sqrt(dot(step, step)))));
        }
        vertices.push_back({p, n, u, t, 0, 0,
                            float(u * (2. * pi * width.front())),
                            t * std::sqrt(dot(path.back() - path.front(),
                                              path.back() - path.front())),
                            .57f + .38f * t});
        if (j && k) {
          unsigned q = base + unsigned(j) * (sides + 1) + k;
          quad(q - sides - 2, q - sides - 1, q - 1, q);
        }
      }
    }
    if (species == 6 || species == 16) {
      for (int end : {0, 1}) {
        size_t j = end ? path.size() - 1 : 0;
        V3 n = unit(path[j] - path[end ? j - 1 : 1]);
        auto cap = GLuint(vertices.size());
        vertices.push_back({path[j], n, 0, 0, 7, 0, .5f, .5f, .7f});
        for (int k = 0; k <= sides; ++k) {
          auto v = vertices[base + j * (sides + 1) + k];
          v.n = n;
          v.tissue = 7;
          float angle = float(2 * pi * k / sides);
          v.u = .5f + .5f * std::cos(angle);
          v.v = .5f + .5f * std::sin(angle);
          vertices.push_back(v);
          if (k)
            indices.insert(indices.end(),
                           {cap, cap + GLuint(k), cap + GLuint(k + 1)});
        }
      }
    }
  }
  void blade(V3 start, float angle, float reach, float rise, float drop,
             float width, int segments, int choice, float stiffness = .8f,
             float material = -1.f) {
    V3 out = radial(angle), across = radial(angle + float(pi * .5));
    auto first = GLuint(vertices.size());
    int columns =
        !detail && (species == 3 || species == 8 || segments >= 6) ? 5 : 3;
    for (int j = 0; j <= segments; ++j) {
      float t = float(j) / segments, arch = std::sin(float(pi) * t);
      auto row = scans.row(choice % 5, t);
      auto widest = scans.row(choice % 5, .5f);
      float w = width * (.014f + .71f * std::pow(std::max(0.f, arch), .72f) +
                         .28f * (row[2] - row[0]) /
                             std::max(.001f, widest[2] - widest[0]));
      V3 mid = start + out * (reach * t) +
               V3{0, rise * (1.5f * t - .5f * t * t) - drop * t * t * t, 0} +
               across * (.075f * reach * arch * std::sin(float(choice)));
      for (int k = 0; k < columns; ++k) {
        float s = 2.f * k / (columns - 1) - 1.f, side = std::abs(s);
        float scallop = 1.f + .065f * side * std::sin(t * 31.f + choice);
        float twist =
            .31f * std::sin(t * 4 + choice) + .14f * std::sin(t * 9.f + choice);
        V3 p = mid + across * (s * w * scallop) +
               V3{0, w * (side * .36f + s * twist), 0};
        V3 forward =
            out * reach + V3{0, rise * (1.5f - t) - 3 * drop * t * t, 0};
        V3 n = unit(cross(across + V3{0, s * .40f + twist, 0}, forward));
        float u = row[1] + s * (s < 0 ? row[1] - row[0] : row[2] - row[1]);
        vertices.push_back(
            {p, n, s, t,
             material >= 0 ? material
                           : (species == 7 ? 4.f : float(species + 1)),
             stiffness * t * t, u, row[3],
             std::clamp(.41f + .33f * p.y + .24f * t, .35f, 1.f)});
        if (j && k) {
          unsigned q = first + j * columns + k;
          quad(q - columns - 1, q - columns, q - 1, q);
        }
      }
    }
  }
  void cookedTree(const tree_bundle::Bundle &tree) {
    if (tree.sites.empty())
      return;
    const auto &site = tree.sites.front();
    const auto &draw = site.levels[detail];
    int end = detail == 2 ? int(tree.vertices.size())
                          : site.levels[detail + 1].firstVertex;
    auto base = GLuint(vertices.size());
    // The cooker seats the flared root collar at (0,0,0). Its negative Y
    // vertices are intentionally buried. Preserve that pivot at every LOD.
    for (int i = draw.firstVertex; i < end; ++i) {
      const Vertex &v = tree.vertices[i];
      V3 p = v.pos * (1.f / site.high.y);
      // Conservative polar footprint of the first 8% of the cooked trunk.
      // Include adjacent bins so children clear the faces between vertices.
      if (detail == 0 && p.y < .08f && int(v.kind) != 55) {
        int bin = int(std::floor(std::atan2(p.z, p.x) * (32 / (2 * pi))));
        for (int k = -1; k <= 1; ++k) {
          float &r = rootRadius[32 * species + ((bin + k) & 31)];
          r = std::max(r, std::hypot(p.x, p.z));
        }
      }
      int kind = int(v.kind);
      float tissue = kind == 55   ? 1
                     : kind == 30 ? 0
                     : kind == 31 ? 7
                     : kind == 32 ? 8
                     : kind == 22 ? 22  // nectar capsule
                     : kind == 23 ? 23  // enclosing bracts
                     : kind == 19 ? 9
                                  : 10;
      float bend = kind == 55 ? 4.f * (v.kind - 55.f) : 0;
      float ao = std::clamp(.42f + .48f * p.y + .19f * std::hypot(p.x, p.z),
                            .34f, 1.f);
      if (kind == 55) {
        float rim = std::clamp(std::hypot(p.x, p.z) * 1.65f, 0.f, 1.f);
        ao = std::clamp(.37f + .39f * p.y + .29f * rim, .35f, 1.f);
      }
      float side = kind == 55 ? scans.bladeSide(v.u, v.v) : 0;
      vertices.push_back({p, v.normal, side, p.y, tissue, bend, v.u, v.v, ao});
    }
    for (int i = 0; i < draw.count; ++i)
      indices.push_back(base + tree.indices[draw.firstIndex + i]);
    if (detail != 0)
      return;
    std::vector<V3> points;
    points.reserve(end - draw.firstVertex);
    for (size_t j = base; j < vertices.size(); ++j)
      points.push_back(vertices[j].p);
    std::vector<unsigned> local(tree.indices.begin() + draw.firstIndex,
                                tree.indices.begin() + draw.firstIndex +
                                    draw.count);
    projections[species] = impostor::bake(points, local);
  }

  void deadwood() {
    // A fallen nurse log rests on a root plate. Broken limbs lean in the
    // direction of the fall and the upper bark takes the moss material.
    auto start = vertices.size();
    tube({{-.8f, .12f, .07f},
          {-.56f, .12f, .03f},
          {-.2f, .14f, -.04f},
          {.23f, .10f, -.06f},
          {.63f, .09f, .03f},
          {.88f, .07f, .10f}},
         {.065f, .14f, .125f, .105f, .078f, .034f}, detail ? 7 : 12, true);
    for (int j = 0; j < 5; ++j) {
      V3 dir = radial(j * 2.4f);
      tube({{-.56f, .14f, .03f},
            {-.56f + dir.x * .18f, .24f, .03f + dir.z * .19f},
            {-.56f + dir.x * .32f, .11f + .32f * hash(j), .03f + dir.z * .31f}},
           {.055f, .036f, .013f}, 5);
    }
    tube({{.21f, .11f, -.05f}, {.31f, .24f, -.14f}, {.53f, .28f, -.25f}},
         {.061f, .039f, .014f}, 6);
    for (size_t i = start; i < vertices.size(); ++i) {
      auto &v = vertices[i];
      if (v.n.y > .42f + .22f * std::sin(v.p.x * 13))
        v.tissue = 9;
      v.ao = std::clamp(.40f + 2.f * v.p.y, .4f, .95f);
    }
    // Overlapping brackets emerge from the bark along the near flank.
    for (int j = 0; j < (detail ? 3 : 6); ++j) {
      float x = -.45f + .85f * hash(j + 29);
      V3 foot{x, .16f + .045f * hash(j + 8), .018f};
      auto first = GLuint(vertices.size());
      for (int k = 0; k <= 8; ++k) {
        float a = -.5f * pi + float(pi) * k / 8;
        V3 rim{.092f * std::sin(a), 0, .12f * std::cos(a)};
        for (int ring = 0; ring < 3; ++ring) {
          float r = .5f * ring;
          V3 pin = foot + rim * r + V3{0, .018f * (1 - r * r), 0};
          vertices.push_back({pin, unit(V3{rim.x * r, .16f, rim.z * r}), r, r,
                              13, 0, r, k / 8.f, .66f});
          if (k && ring) {
            auto q = first + k * 3 + ring;
            quad(q - 4, q - 3, q - 1, q);
          }
        }
      }
    }
  }
  void understory() {
    int blades = detail ? 8 : species == 3 ? 15 : species == 4 ? 22 : 12;
    for (int i = 0; i < blades; ++i) {
      float age = (i + .5f) / blades, a = 2.399963f * i + .36f * hash(i + 10);
      V3 stem = radial(a) * ((species == 4 ? .29f : .09f) * age);
      float reach = species == 3   ? .32f + .83f * age
                    : species == 4 ? .12f + .51f * age
                                   : .20f + .52f * age;
      float rise = .95f - .22f * age + .19f * hash(i),
            drop = age * age * (species == 4 ? .34f : .59f);
      blade(stem + V3{0, -.045f, 0}, a, reach, rise, drop,
            species == 3   ? .055f + .10f * age
            : species == 4 ? .018f
                           : .11f,
            detail         ? 2
            : species == 3 ? 9
                           : 4,
            i);
    }
  }
  void reedHeads() {
    for(int i=0;i<(detail?2:5);++i) {
      float a=2.4f*i+.8f*hash(i+24), h=.94f+.36f*hash(i+33);
      V3 base=radial(a)*(.09f+.17f*hash(i)), top=base+radial(a)*.17f+V3{0,h,0};
      size_t start=vertices.size();
      tube({base,base+(top-base)*.58f,top,top+V3{0,.095f,0},top+V3{0,.14f,0}},
           {.009f,.007f,.014f,.012f,.002f},detail?3:5);
      for(size_t j=start;j<vertices.size();++j)
        vertices[j].tissue=18;
    }
  }
  void fern() {
    // Pinnate fronds with paired leaflets attached along the recurved rib.
    int fronds = detail ? 5 : 8, pairs = detail ? 5 : 11;
    for (int j = 0; j < fronds; ++j) {
      float a = j * 2.4f + .4f * hash(j), length = .57f + .66f * hash(j + 8);
      float lift = .94f - .24f * length, droop = .48f * length;
      V3 dir = radial(a);
      blade({}, a, length, lift, droop, .013f, detail ? 5 : 12, j, .42f);
      for (int k = 1; k <= pairs; ++k) {
        float t = float(k) / (pairs + 1);
        V3 node = dir * (length * t) +
                  V3{0, lift * (1.5f * t - .5f * t * t) - droop * t * t * t, 0};
        float span = .27f * length * std::sqrt(1.f - t) *
                     (.70f + .30f * std::sin(t * float(pi)));
        for (float side : {-1.f, 1.f})
          blade(node, a + side * (1.18f - .49f * t), span, .08f * length,
                .10f * length, span * .19f, detail ? 2 : 4, k + j, .64f);
      }
    }
    if (!detail) {
      std::vector<V3> curl{{0, 0, 0}, {.04f, .35f, 0}};
      std::vector<float> widths{.025f, .020f};
      for (int j = 0; j <= 12; ++j) {
        float t = j / 12.f, a = t * float(2 * pi) * 1.12f,
              r = .105f * (1 - .74f * t);
        curl.push_back(
            {.15f - r * std::cos(a), .60f + r * std::sin(a), .015f * t});
        widths.push_back(.014f + .009f * t);
      }
      auto start = vertices.size();
      tube(curl, widths, 6);
      for (size_t i = start; i < vertices.size(); ++i)
        vertices[i].tissue = 9;
    }
  }
  // Each lobe intersects the soil at its outer rim. The same continuous
  // height function supplies the shading normal on both levels of detail.
  void hummock(V3 center, float width, float depth, float high, float phase) {
    const int sectors = detail ? 12 : 23, rows = detail ? 4 : 7;
    auto first = GLuint(vertices.size());
    auto surface = [&](float x, float z) {
      float r = std::hypot(x, z), a = std::atan2(z, x);
      float edge =
          1.f + .12f * std::sin(3 * a + phase) + .09f * std::cos(5 * a - phase);
      float dome = std::max(0.f, 1.f - r * r / (edge * edge));
      return high *
             (std::pow(dome, .73f) *
                  (.89f + .13f * std::sin(5 * x + phase) * std::cos(6 * z) +
                   .08f * std::sin(12 * z + 7 * x)) -
              .16f);
    };
    for (int j = 0; j <= rows; ++j)
      for (int k = 0; k <= sectors; ++k) {
        float a = float(2 * pi * (k % sectors) / sectors), r = float(j) / rows;
        r *= 1.f + .12f * std::sin(3 * a + phase) +
             .09f * std::cos(5 * a - phase);
        float x = r * std::cos(a), z = r * std::sin(a), y = surface(x, z);
        V3 at = center + V3{x * width, y, z * depth};
        V3 n = unit(V3{
            (surface(x - .015f, z) - surface(x + .015f, z)) / (width * .03f), 1,
            (surface(x, z - .015f) - surface(x, z + .015f)) / (depth * .03f)});
        vertices.push_back({at, n, 0, 0, 14, 0, at.x, at.z,
                            .64f + .27f * (1.f - float(j) / rows)});
        if (j && k) {
          auto q = first + j * (sectors + 1) + k;
          quad(q - sectors - 2, q - sectors - 1, q - 1, q);
        }
      }
  }
  void mossBank() {
    hummock({}, .74f, .50f, .40f, 1.7f);
    hummock({.39f, -.012f, .24f}, .44f, .34f, .27f, 4.f);
    hummock({-.39f, -.02f, -.19f}, .34f, .28f, .23f, .2f);
    for (int i = 0; i < (detail ? 4 : 9); ++i) {
      float a = i * 2.39996f;
      float r = .18f + .20f * hash(i + 313);
      V3 foot{.66f * std::cos(a), -.012f, .38f * std::sin(a)};
      hummock(foot, r, r * .68f, .08f + .14f * hash(i + 291), a);
    }
    // Upright, folded moss shoots break the edge against low-angle light.
    for (int i = 0; i < (detail ? 12 : 41); ++i) {
      float a = i * 2.39996f, r = .60f + .38f * hash(i + 98);
      V3 foot{.68f * r * std::cos(a), .22f * (1.f - r), .48f * r * std::sin(a)};
      for (int j = 0; j < 3; ++j)
        blade(foot, a + 2.1f * j, .038f, .078f + .038f * hash(i), .025f, .014f,
              2, i, .18f, 18);
    }
  }
  void cobbles() {
    for (auto stone : {"b", "c"}) {
      auto path = fs::path(WORLD_DATA_DIR).parent_path() / "assets/rocks" /
                  (std::string("forest-cobble-") + stone + "-" +
                   std::to_string(detail) + ".obj");
      auto mesh = loadObj(path);
      for (const auto &v : mesh.vertices) {
        indices.push_back(GLuint(vertices.size()));
        V3 seated = v.pos;
        seated.y = .73f * seated.y - .048f;
        vertices.push_back(
            {seated, unit(V3{v.normal.x, v.normal.y / .73f, v.normal.z}), 0, 0,
             17, 0, v.pos.x + .24f * v.pos.y, v.pos.z + .55f * v.pos.y,
             std::clamp(.55f + v.pos.y, .44f, .96f)});
      }
    }
  }
  // A buttress has a broad foot in the earth and a narrow ridge. Sweep its
  // cross-section about local up so it cannot twist when the root turns.
  void rootRidge(const std::vector<V3> &path, const std::vector<float> &widths,
                 V3 collar, V3 direction, float reach, float phase) {
    auto first = GLuint(vertices.size());
    int sides = detail ? 6 : 12;
    float metres = 0;
    for (size_t j = 0; j < path.size(); ++j) {
      if (j) {
        V3 edge = path[j] - path[j - 1];
        metres += 24.f * std::sqrt(dot(edge, edge));
      }
      V3 tangent = path[std::min(j + 1, path.size() - 1)] - path[j ? j - 1 : j];
      V3 side = unit(V3{-tangent.z, 0, tangent.x});
      // Spread the root from the trunk centre through its measured flare.
      float spread =
          std::clamp(dot(path[j], direction) / (reach * .58f), 0.f, 1.f);
      spread *= spread * (3 - 2 * spread);
      for (int k = 0; k <= sides; ++k) {
        float a = float(pi) * k / sides, sine = std::sin(a),
              cosine = std::cos(a);
        float w = widths[j];
        float flute = 1.f + .085f * std::cos(6 * a + phase + metres * .6f);
        V3 point = path[j] + side * (w * cosine);
        point.y = -.0034f + (path[j].y + .0034f) * sine * flute;
        V3 n = unit(side * (cosine * (path[j].y + .0034f)) +
                    V3{0, w * sine, 0} + direction * (.045f * sine * w));
        vertices.push_back({point, n, collar.x * spread,
                            float(j) / (path.size() - 1), 16, collar.z * spread,
                            a * widths.front() * 24.f, metres,
                            .57f + .37f * sine});
        if (j && k) {
          auto q = first + GLuint(j) * (sides + 1) + k;
          quad(q - sides - 2, q - sides - 1, q - 1, q);
        }
      }
    }
  }
  void treeRoots() {
    for (int j = 0; j < 9; ++j) {
      float a = (j + .32f * hash(j + species * 37)) * float(2 * pi / 9);
      V3 along = radial(a), across = radial(a + float(pi / 2));
      int sector = int(std::floor(a * float(32 / (2 * pi)))) & 31;
      V3 collar = along * (.58f * rootRadius[32 * species + sector]);
      float reach = .18f + .05f * hash(j + 18),
            bend = .15f + .23f * hash(j + 21);
      std::vector<V3> path;
      std::vector<float> widths;
      int rows = detail ? 10 : 20;
      for (int k = 0; k <= rows; ++k) {
        float t = float(k) / rows;
        V3 point = along * (t * reach) +
                   across * (reach * bend * t * std::sin(6 * t + j));
        point.y = (1 - t) * (.046f * std::exp(-4 * t) + .007f +
                             .006f * std::sin(10 * t + j));
        path.push_back(point);
        widths.push_back(.028f * std::pow(1 - t, 1.2f) + .0016f);
      }
      rootRidge(path, widths, collar, along, reach, a);
      auto node = path[rows / 2];
      V3 elbow = node + along * .028f + across * .022f,
         tip = node + along * .05f + across * .065f;
      elbow.y = node.y * .55f;
      tip.y = 0;
      rootRidge({node, elbow, tip}, {.009f, .005f, .0014f}, collar, along,
                reach, a);
    }
  }
  void fallenLeaf(V3 foot, float angle, float length, int seed) {
    // Contours traced on a 768px reference of the bundled forest-litter scan.
    // Each row gives left margin, right margin and Y in the photograph.
    static constexpr int spotted[][3] = {
        {47, 48, 6},  {27, 53, 10}, {21, 51, 18}, {17, 47, 26}, {12, 42, 34},
        {10, 34, 42}, {8, 26, 50},  {10, 20, 54}, {13, 14, 55}};
    static constexpr int ochre[][3] = {
        {15, 16, 5}, {11, 22, 12}, {6, 29, 20},  {5, 33, 28}, {6, 33, 38},
        {8, 30, 46}, {12, 23, 54}, {15, 18, 57}, {16, 17, 58}};
    bool speckled = (seed % 3) != 0;
    const auto &outline = speckled ? spotted : ochre;
    V3 forward = radial(angle), side = radial(angle + float(pi / 2));
    auto first = GLuint(vertices.size());
    int stride = detail ? 2 : 1;
    float curl = .12f + .32f * hash(seed + 736), roll = hash(seed + 763) - .5f;
    for (int j = 0; j <= 8; j += stride) {
      float t = j / 8.f, mid = .5f * (outline[j][0] + outline[j][1]);
      for (int k = 0; k < 5; ++k) {
        float s = (k - 2) * .5f;
        float x = mid + .5f * s * (outline[j][1] - outline[j][0]);
        float lateral = (x - mid) * length / 54.f;
        V3 p = foot + forward * (t * length) + side * lateral;
        p.y += length *
               (curl * std::sin(float(pi) * t) +
                std::abs(lateral / length) * (.25f + .8f * t) +
                roll * s * t * .25f + .048f * std::sin(13 * t + seed) * s);
        V3 n = unit(V3{0, 1, 0} - side * (s * .60f + roll) -
                    forward * (curl * float(pi) * std::cos(float(pi) * t)));
        vertices.push_back(
            {p, n, s, t, 20, 0, ((speckled ? 656 : 585) + x) / 768.f,
             1.f - ((speckled ? 31 : 294) + outline[j][2]) / 768.f,
             .74f + .23f * t});
        if (j && k) {
          auto q = first + j / stride * 5 + k;
          quad(q - 6, q - 5, q - 1, q);
        }
      }
    }
  }
  void leafDrift() {
    // Windrows accumulate elongated splinters across clusters of curled leaves.
    for (int k = 0; k < (detail ? 2 : 4); ++k) {
      float a = 4.3f * hash(k + 14), len = .22f + .65f * hash(k + 7);
      V3 dir = radial(a), side = radial(a + float(pi / 2)),
         p = radial(k * 2.4f) * .31f;
      V3 elbow = p + dir * (len * .43f) + V3{0, .033f, 0};
      tube({p, elbow, p + dir * (len * .77f) + side * .045f + V3{0, .052f, 0},
            p + dir * len},
           {.017f, .022f, .014f, .007f}, detail ? 4 : 6);
      tube({elbow, elbow + dir * .07f + side * .075f,
            elbow + side * .19f + V3{0, .067f, 0}},
           {.011f, .008f, .003f}, 4);
    }
    for (int i = 0; i < (detail ? 9 : 23); ++i) {
      V3 p{.91f * (hash(i + 410) - .5f), .027f + .024f * hash(i + 131),
           .76f * (hash(i + 240) - .5f)};
      float len = .079f + .13f * hash(i + 91);
      fallenLeaf(p, 6.28f * hash(i + 9), len, i);
    }
    // A detached strip of bark curls away from the wet underside.
    blade({-.21f, .018f, .12f}, .7f, .35f, .12f, .095f, .058f, 5, 4, 0, 7);
  }
  void sorrelLeaflet(V3 node, float a, float length, int index) {
    // Each leaflet folds along its midrib. The two lobes end beyond the
    // notched tip, producing the heart-shaped outline of wood sorrel.
    int rows = detail ? 4 : 7;
    auto first = GLuint(vertices.size());
    V3 out = radial(a), across = radial(a + float(pi / 2));
    for (int j = 0; j <= rows; ++j)
      for (int k = 0; k < 5; ++k) {
        float t = float(j) / rows, s = (k - 2) * .5f;
        float w = length * (.018f + .65f * std::sin(float(pi) * (.79f * t)));
        float lobe = t * t * t *
                     (.24f * std::sin(float(pi) * std::abs(s)) - .18f * s * s);
        V3 p = node + out * (length * (t + lobe)) + across * (s * w);
        p.y += length * (.38f * std::sin(float(pi) * t) +
                         .20f * std::abs(s) * t - .13f * t * t);
        auto row = scans.row(index % 5, t);
        vertices.push_back(
            {p,
             unit(V3{0, 1, 0} + out * (.36f * t - .14f) - across * (s * .42f)),
             s, t, 19, .25f * t * t, row[1] + s * (row[2] - row[0]) * .5f,
             row[3], .69f + .29f * t});
        if (j && k) {
          auto q = first + j * 5 + k;
          quad(q - 6, q - 5, q - 1, q);
        }
      }
  }
  void carpet() {
    // Creeping trifoliate ground cover. Each rosette has a buried crown
    // and three cupped leaflets attached to the end of each short petiole.
    for (int i = 0; i < (detail ? 5 : 9); ++i) {
      float a = i * 2.39996f;
      V3 dir = radial(a);
      V3 crown = dir * (.18f + .50f * hash(i + 35));
      float h = .09f + .11f * hash(i + 21);
      V3 node = crown + dir * .16f + V3{0, h, 0};
      blade(crown, a, .16f, h, 0, .014f, 2, i, .15f, 9);
      for (int j = -1; j <= 1; ++j)
        sorrelLeaflet(node, a + j * 1.88f, .115f + .085f * hash(i + 4),
                      i + j + 1);
    }
  }
  // The petiole meets the underside inside a peltate leaf, ahead of its
  // paired basal lobes. Mature shields turn down along a thick midrib.
  void elephantEars() {
    for (int j = 0; j < (detail ? 4 : 6); ++j) {
      float angle = j * 2.39996f, age = (j + 1) / 6.f;
      V3 out = radial(angle), side = radial(angle + float(pi / 2));
      float reach = .32f + .30f * age, high = .44f + .41f * hash(j + 53);
      V3 seat = out * (.10f + .28f * age) + V3{0, high, 0};
      auto start = vertices.size();
      tube({out * .055f, out * .15f + V3{0, high * .55f, 0}, seat},
           {.021f, .016f, .012f}, detail ? 4 : 7);
      for (size_t i = start; i < vertices.size(); ++i)
        vertices[i].tissue = 9;
      auto point = [&](float t, float s) {
        float lobes = .27f * std::abs(s) * (1 - t) * (1 - t);
        float half = .43f * std::pow(std::max(0.f, 1 - t), .70f) *
                     (.56f + .44f * std::sin(float(pi) * std::sqrt(t)));
        V3 p = seat + out * (reach * (t - .23f - lobes)) +
               side * (reach * half * s);
        p.y += reach * (.14f * std::sin(float(pi) * t) - .42f * t * t +
                        .11f * std::abs(s) + lobes * .31f);
        return p;
      };
      const int rows = detail ? 5 : 10, cols = detail ? 5 : 9;
      auto first = GLuint(vertices.size());
      for (int y = 0; y <= rows; ++y)
        for (int x = 0; x < cols; ++x) {
          float t = float(y) / rows, s = 2.f * x / (cols - 1) - 1.f;
          auto row = scans.row(j % 5, .12f + .88f * t);
          V3 n = unit(cross(point(t, s + .01f) - point(t, s - .01f),
                            point(std::min(1.f, t + .01f), s) -
                                point(std::max(0.f, t - .01f), s)));
          if (dot(n, n) < .5f)
            n = {0, 1, 0};
          vertices.push_back(
              {point(t, s), n, s, t, 21, .35f * t * t,
               row[1] + s * (s < 0 ? row[1] - row[0] : row[2] - row[1]), row[3],
               .64f + .27f * t});
          if (y && x) {
            auto q = first + y * cols + x;
            quad(q - cols - 1, q - cols, q - 1, q);
          }
        }
    }
  }
  void forestGrass() {
    for (int i = 0; i < (detail ? 12 : 25); ++i) {
      float a = i * 2.39996f, age = hash(i + 9);
      V3 foot = radial(a) * (.10f + .36f * hash(i + 8));
      blade(foot, a, .20f + .50f * age, .35f + .35f * hash(i + 4), .33f * age,
            .024f + .025f * age, detail ? 2 : 4, i, .7f, 11);
    }
  }
  void litterPatch() {
    tube({{-.54f, .015f, -.16f},
          {-.20f, .051f, -.08f},
          {.13f, .045f, .03f},
          {.51f, .018f, .18f}},
         {.033f, .037f, .026f, .009f}, 5);
    tube({{.05f, .04f, .01f}, {.18f, .055f, -.08f}, {.37f, .09f, -.22f}},
         {.020f, .014f, .006f}, 4);
    for (int i = 0; i < (detail ? 8 : 16); ++i) {
      float a = i * 2.39996f;
      V3 foot = radial(a) * (.13f + .45f * hash(i));
      fallenLeaf(foot, a + 1.4f, .14f + .15f * hash(i + 7), i);
    }
  }
  // Closed spheroid with analytic normals. Gas floats and polyp knuckles read
  // as soft volumes at arm's length instead of faceted stacked rings.
  void spheroid(V3 centre, float radius, float half, int rings, int sides,
                float swell = 0) {
    auto first = GLuint(vertices.size());
    for (int j = 0; j <= rings; ++j) {
      float polar = float(pi) * j / rings, ring = std::sin(polar);
      // A teardrop swells the lower half of the float slightly.
      float r = radius * ring * (1 + swell * std::cos(polar));
      float y = -half * std::cos(polar);
      for (int k = 0; k <= sides; ++k) {
        float a = float(2 * pi) * k / sides;
        V3 radialDir = radial(a);
        V3 n = unit(V3{radialDir.x * ring / radius, -std::cos(polar) / half,
                       radialDir.z * ring / radius});
        vertices.push_back({centre + V3{radialDir.x * r, y, radialDir.z * r}, n,
                            float(k) / sides, float(j) / rings, 0, 0,
                            float(k) / sides, float(j) / rings,
                            .62f + .30f * float(j) / rings});
        if (j && k) {
          unsigned q = first + unsigned(j) * (sides + 1) + k;
          quad(q - sides - 2, q - sides - 1, q - 1, q);
        }
      }
    }
  }
  // Calcareous reef rock that a colony grows from. Its vertices carry their
  // own tissue so the colony pigment does not paint the outcrop.
  void bommie(float width, float depth, float high, float phase) {
    auto first = vertices.size();
    hummock({}, width, depth, high, phase);
    hummock({.32f * width, -.02f, -.28f * depth}, .58f * width, .55f * depth,
            .72f * high, phase + 2.1f);
    hummock({-.36f * width, -.03f, .22f * depth}, .52f * width, .62f * depth,
            .64f * high, phase + 4.3f);
    // Rubble and smaller heads cluster round the foot of the outcrop.
    for (int j = 0; j < (detail ? 2 : 5); ++j) {
      V3 at = radial(phase + j * 2.4f) * (.85f + .25f * hash(j + 91));
      float r = .14f + .12f * hash(j + 57);
      hummock({at.x * width, -.02f, at.z * depth}, r * width * 1.6f,
              r * depth * 1.5f, r * high * 2.2f, phase + j);
    }
    for (auto k = first; k < vertices.size(); ++k)
      vertices[k].tissue = 39;
  }
  // Surface of revolution around a bowed axis. Keep the angular seam in
  // place as the profile turns inward through the osculum.
  void chimney(V3 base, float angle, float height, float radius, int seed) {
    const V3 outward = radial(angle);
    constexpr std::array<float, 9> level{-.08f,.09f,.32f,.66f,.92f,1.f,1.02f,.91f,.31f};
    constexpr std::array<float, 9> width{.60f,.91f,1.f,.90f,.80f,.86f,.62f,.54f,.29f};
    int sides = detail ? 10 : 20;
    unsigned first = GLuint(vertices.size());
    for (int row = 0; row < int(level.size()); ++row) {
      float t = level[row];
      V3 centre = base + V3{0,height*t,0} + outward*(height*.38f*t*t);
      for (int i = 0; i <= sides; ++i) {
        float a = 2.f*float(pi)*i/sides;
        V3 axis = radial(a);
        float ridge = std::sin(7.f*a+.8f*t+seed)+.45f*std::sin(3.f*a-.9f*t);
        float r = radius*width[row]*(1.f+.065f*ridge);
        V3 pos = centre + axis*r + V3{0,.09f*r*(ridge+dot(axis,outward))*t,0};
        int lo = std::max(0,row-1), hi = std::min(int(level.size()-1),row+1);
        V3 along = V3{0,height*(level[hi]-level[lo]),0}
                   + outward*(.38f*height*(level[hi]*level[hi]-level[lo]*level[lo]))
                   + axis*(radius*(width[hi]-width[lo]));
        V3 n = unit(cross(along,radial(a+float(pi*.5))));
        float ao = row>6 ? .28f : .60f+.3f*std::max(0.f,t);
        vertices.push_back({pos,n,float(i)/sides,t,34,0,float(i)/sides,t,ao});
        if (i && row) {
          unsigned q = first + row*(sides+1)+i;
          quad(q-sides-2,q-sides-1,q-1,q);
        }
      }
    }
  }
  void kelpBlade(V3 root, float angle, int seed, float height) {
    const V3 out=radial(angle), across=radial(angle+float(pi*.5));
    float phase=6.28f*hash(seed+314), reach=.104f+.054f*hash(seed+74);
    float width=.0096f+.0104f*hash(seed+17), rise=.030f+.048f*height;
    float twistRate=1.35f+2.15f*hash(seed+35);
    auto point=[&](float t,float side) {
      float arc=std::max(0.f,std::sin(float(pi)*t));
      float w=width*(.010f+std::pow(arc,.72f))*(.76f+.34f*t);
      float bend=std::sin(6.4f*t+phase), twist=phase+.7f+twistRate*t+.72f*bend;
      float scallop=1.f+.13f*std::sin(29.f*t+phase+2.f*side)
                          +.052f*std::sin(53.f*t-phase+side);
      V3 centre=root+out*(reach*t)+across*(.016f*t*bend)
                    +V3{0,rise*t-.068f*t*t+.014f*t*std::sin(7.5f*t+phase),0};
      V3 span=across*std::cos(twist)+V3{0,std::sin(twist),0};
      V3 lift=cross(out,span);
      return centre+span*(w*side*scallop)
                   +lift*(w*(.28f*side*side+.36f*side*side*std::sin(19*t+phase+side)));
    };
    unsigned first=GLuint(vertices.size());
    int rows=detail ? 10 : 30, cols=detail ? 3 : 5;
    for(int j=0;j<=rows;++j) for(int i=0;i<cols;++i) {
      float t=float(j)/rows, side=2.f*i/(cols-1)-1.f;
      V3 n=unit(cross(point(t,side+.01f)-point(t,side-.01f),
                      point(std::min(1.f,t+.002f),side)-point(std::max(0.f,t-.002f),side)));
      vertices.push_back({point(t,side),n,side,t,31,.05f+.65f*t*t,(side+1.f)*.5f,t,.77f+.19f*t});
      if(i && j) {
        unsigned q=first+j*cols+i;
        quad(q-cols-1,q-cols,q-1,q);
      }
    }
  }
  // Marine meshes share the root pivot and unit-height convention. Negative
  // first rows keep holdfasts and colonies embedded across terrain LODs.
  void marineSpecimen() {
    size_t first = vertices.size();
    if (species == 17) {
      for (int j = 0; j < (detail ? 14 : 37); ++j) {
        float a = 6.283f * hash(j + 61), age = hash(j + 23);
        blade(radial(a) * (.34f * age), a, .14f + .45f * age, .5f + .68f * age,
              .14f * age, .012f + .021f * age, detail ? 4 : 8, j);
      }
    } else if (species == 18) {
      // The holdfast wraps the same stone that lifts the three living stipes.
      bommie(.082f, .071f, .044f, 2.3f);
      for (int i = 0; i < (detail ? 5 : 10); ++i) {
        float a = i * 2.4f, reach = .073f + .025f * hash(13 + i);
        V3 end = radial(a) * reach;
        tube({{0,.047f,0}, radial(a+.45f)*.026f+V3{0,.043f,0},
              radial(a+.19f)*.053f+V3{0,.031f,0}, end+V3{0,.006f,0},
              end+radial(a-.5f)*.018f+V3{0,-.005f,0}},
             {.0045f,.0047f,.0035f,.0024f,.0006f}, detail ? 5 : 8);
      }
      for (int j = 0; j < (detail ? 2 : 3); ++j) {
        float a = j * 2.41f, height = .94f - .15f * j;
        auto axis = [&](float t) {
          return radial(a + 4.1f*t + .55f*std::sin(5*t+a)) * (.009f+.115f*t)
                 + radial(a+.8f)*(.035f*t*std::sin(8*t+a))
                 + V3{0,.039f+t*height,0};
        };
        std::vector<V3> path;
        std::vector<float> widths;
        int segments = detail ? 19 : 49;
        for (int k=0; k<=segments; ++k) {
          float t=float(k)/segments;
          path.push_back(axis(t));
          widths.push_back(.0066f-.0036f*t);
        }
        tube(path,widths,detail ? 7 : 12);
        int nodes = 15 + int(5*hash(j+410));
        for (int k=1; k<=nodes; k+=detail ? 2 : 1) {
          float t=(float(k)-.5f+.5f*hash(51*k+j))/nodes;
          float angle=a+k*2.4f+.69f*hash(31*k+j);
          V3 at=axis(t), arm=radial(angle);
          V3 pod=at+arm*.0082f+V3{0,.0088f,0};
          tube({at,pod}, {.0024f,.0032f}, detail ? 5 : 7);
          auto start=vertices.size();
          spheroid(pod,.0084f,.0124f,detail ? 7 : 14,detail ? 10 : 21,-.29f);
          for (auto n=start; n<vertices.size(); ++n) {
            auto &v=vertices[n];
            float flute=1.f+.065f*std::cos(7.f*2.f*pi*v.u+.75f*v.v);
            v.p.x=pod.x+(v.p.x-pod.x)*flute+.0018f*v.v*v.v*arm.x;
            v.p.z=pod.z+(v.p.z-pod.z)*flute+.0018f*v.v*v.v*arm.z;
            v.tissue=46;
          }
          kelpBlade(pod+V3{0,.0067f,0},angle,k+37*j,t);
        }
      }
    } else if (species == 20) {
      V3 base{0, -.035f, 0}, hub{0, .18f, 0};
      bommie(.30f, .26f, .11f, 2.7f);
      tube({base, (base + hub) * .5f + V3{.01f, 0, 0}, hub},
           {.061f, .050f, .042f}, detail ? 7 : 11);
      int rays = detail ? 10 : 19, levels = detail ? 4 : 8;
      std::vector<V3> previous(levels + 1, hub);
      for (int j = 0; j < rays; ++j) {
        float a = -1.12f + 2.24f * j / (rays - 1),
              r = .69f + .17f * hash(j + 23);
        std::vector<V3> path{hub};
        std::vector<float> widths{.023f};
        for (int k = 1; k <= levels; ++k) {
          float t = float(k) / levels, th = a + .052f * std::sin(4 * t + j);
          V3 p = hub + V3{std::sin(th) * t * r, std::cos(th) * t * r,
                          .11f * t * std::sin(4 * a + 3 * t)};
          path.push_back(p);
          widths.push_back(.015f * (1.2f - .91f * t));
          if (j > 0 && k > 1 && hash(j * 63 + k) > .18f) {
            int other = k - (j + k) % 2;
            tube({p, (p + previous[other]) * .5f + V3{.005f, .012f, .008f},
                  previous[other]},
                 {.0048f, .0038f, .0052f}, 4);
          }
        }
        tube(path, widths, detail ? 4 : 6);
        previous = path;
      }
    } else if (species == 19) {
      bommie(.66f, .56f, .27f, 1.5f);
      // Each daughter's first ring sits on a node of its parent branch. A
      // branch bows upward along its length and ends in a rounded growing tip.
      auto branch = [&](auto &&self, V3 start, float a, float len, int level,
                        int key) -> void {
        V3 dir = radial(a) * (.43f + .31f * hash(key)) + V3{0, .86f, 0};
        V3 mid = start + dir * (len * .55f),
           tip = start + dir * len + V3{0, .08f * len, 0};
        V3 bow = V3{0, .035f * len, 0};
        float end = len * (level ? .046f : .030f);
        V3 ahead = unit(tip - mid);
        int sides = detail ? 5 : 8;
        tube({start, mid + bow, tip, tip + ahead * (end * .55f),
              tip + ahead * (end * .92f)},
             {len * .13f, len * .083f, end, end * .72f, end * .18f}, sides);
        // Thick lower forks swell into a knuckle; thin twigs need none.
        if (level >= 3 && !detail)
          spheroid(mid + bow, len * .086f, len * .086f, 4, sides);
        if (!level)
          return;
        self(self, mid, a + .37f + .73f * hash(key + 13), len * .76f, level - 1,
             key * 3 + 1);
        self(self, tip, a - .53f - .78f * hash(key + 21), len * .69f, level - 1,
             key * 3 + 2);
      };
      for (int j = 0; j < 6; ++j)
        branch(branch, radial(j * 2.4f) * .12f, j * 2.4f, .35f + .11f * hash(j),
               detail ? 2 : 5, 31 + j);
    } else if (species == 21) {
      // Open inner lip and narrower, dark interior of the osculum.
      if (species == 21) {
        for (int j=0; j<5; ++j) {
          float a=j*2.4f+.42f*hash(j+761);
          V3 at=radial(a)*(.22f+.14f*hash(j+39));
          chimney(at,a,.44f+.54f*hash(j+75),.105f+.084f*hash(j+126),j);
        }
      } else for (int j = 0; j < 3; ++j) {
        V3 at = radial(j * 2.2f) * (.17f * j),
           up = {.09f * hash(j), .62f + .17f * j, .06f};
        tube({at, at + up * .16f, at + up * .55f, at + up, at + up * 1.01f,
              at + up * .61f},
             {.15f, .23f, .29f, .20f, .155f, .10f}, detail ? 9 : 21, true);
      }
      if(species==21) {
        // Short, flared calcite tests collect around the feet of the tubes.
        for(int j=0;j<(detail?5:17);++j) {
          float a=j*2.4f, r=.043f+.046f*hash(j+76);
          V3 base=radial(a)*(.29f+.31f*hash(j+79));
          size_t start=vertices.size();
          tube({base,base+V3{0,r*.82f,0},base+V3{0,r*.90f,0},base+V3{0,r*.36f,0}},
               {r,r*.67f,r*.38f,r*.28f},detail?6:10);
          for(auto k=start;k<vertices.size();++k) vertices[k].tissue=j%5==0?49:48;
        }
      }
    } else if (species == 22) {
      // A colony grows out of one fissure. A few large adults stand above
      // shorter tubes. The first nine plants survive the change of LOD.
      for (int j = 0; j < (detail ? 9 : 16); ++j) {
        float a = j * 2.4f + hash(j + 8), age = hash(j + 18);
        float h = .25f + .64f * age, width = .016f + .020f * age;
        V3 base = radial(a) * (.36f * std::sqrt(hash(j + 43)));
        base.z *= .55f;
        base.y = -.035f;
        V3 bow = radial(a + .64f) * (.12f + .13f * hash(j + 7));
        V3 lean = radial(a - .76f) * (.19f + .32f * hash(j + 38));
        int rings = detail ? 5 : 11;
        std::vector<V3> spine;
        std::vector<float> widths;
        for (int k = 0; k <= rings; ++k) {
          float t = float(k) / rings;
          spine.push_back(base + V3{0, h * t, 0} +
                          (bow * std::sin(float(pi) * t) + lean * (t * t)) * h);
          widths.push_back(width * (1.f - .18f * t + .065f * (k % 2)));
        }
        V3 tip = spine.back(), axis = unit(tip - spine[spine.size() - 2]);
        spine.push_back(tip + axis * .012f);
        widths.push_back(width * 1.05f);
        tube(spine, widths, detail ? 6 : 10);

        // Opposed gill fans curve back over the lip. The pleats share the
        // same swept envelope even when only three ribs resolve per fan.
        auto firstGill = vertices.size();
        V3 side = unit(cross(axis, radial(a))), out = cross(side, axis);
        int pleats = detail ? 5 : 9;
        for (int face : {-1, 1}) {
          for (int k = 0; k < pleats; ++k) {
            float u = 2.f * k / (pleats - 1) - 1.f;
            float span = width * (4.9f - 1.6f * u * u) * (.9f + .16f * hash(k + 17*j));
            V3 root =
                tip + side * (u * width * .68f) + out * (face * width * .24f);
            V3 spread = out * (.63f + .40f * face) + side * (.73f * u);
            // Each plume is a fan of flattened vascular lamellae. Their
            // broad bases overlap and their serrated free edges catch the lamps.
            constexpr int segments = 8;
            auto blade = GLuint(vertices.size());
            V3 across = unit(side - axis * dot(side, axis));
            for (int row = 0; row <= segments; ++row) {
              float t = float(row) / segments;
              float bend = 2.02f*t;
              V3 centre = root + (axis*std::sin(bend) + spread*(1.f-std::cos(bend))) * span;
              float fringe = row % 2 ? .78f : 1.f;
              float breadth = width*(.17f + .61f*std::sin(float(pi)*std::pow(t,.78f)))*
                              (1.f-.85f*t*t*t)*fringe;
              V3 along = axis*std::cos(bend) + spread*std::sin(bend);
              V3 n = unit(cross(across, along));
              for (int col = -1; col <= 1; ++col) {
                float fold = col == 0 ? .27f*breadth : 0.f;
                vertices.push_back({centre + across*(col*breadth) + n*fold,
                                    unit(n + across*(col*.29f)), .5f*(col+1), t,
                                    45, 0, .5f*(col+1), t, .65f+.32f*t});
                if (row && col > -1) {
                  auto v = blade + 3*row + col + 1;
                  quad(v-4,v-3,v-1,v);
                }
              }
            }
          }
        }
        for (auto k = firstGill; k < vertices.size(); ++k)
          vertices[k].tissue = 45;
      }
    } else if (species == 23) {
      auto stalk = [](float t) { return V3{.14f * t * t, t, .035f * t * t}; };
      tube({stalk(-.055f), stalk(.07f), stalk(.24f), stalk(.52f), stalk(.76f),
            stalk(.94f)},
           {.026f, .043f, .025f, .020f, .014f, .003f}, detail ? 6 : 10);
      int rows = detail ? 9 : 16;
      for (int k = 0; k < rows; ++k) {
        for (int side : {-1, 1}) {
          float t = (k + .35f * (side > 0)) / rows;
          V3 root = stalk(.23f + .69f * t);
          float span = .047f + .18f * std::sin(float(pi) * std::pow(t, .79f));
          V3 ray{side * span, .024f + span * .54f, span * (.20f + .32f * t)};
          auto leafRay = vertices.size();
          tube({root, root + ray * .42f, root + ray}, {.014f, .011f, .0035f},
               detail ? 4 : 5);
          // Flex marks a leaf ray, whose polyp row glows in the shader.
          for (auto j = leafRay; j < vertices.size(); ++j)
            vertices[j].flex = .5f;
          auto polyps = vertices.size();
          int buds = detail ? 3 : 6;
          for (int j = 0; j < buds; ++j) {
            float u = (j + .7f) / buds;
            V3 at = root + ray * u;
            V3 rise{side * .013f, .020f + .027f * std::sin(float(pi) * u),
                    .013f};
            tube({at, at + rise * .76f, at + rise}, {.0045f, .0075f, .002f},
                 detail ? 3 : 5);
          }
          for (auto j = polyps; j < vertices.size(); ++j)
            vertices[j].tissue = 47; // Sea-pen polyp. Kelp floats use tissue 46.
        }
      }
    } else if (species == 24) {
      // The osculum and basket are genuinely open, including in shadow.
      // Two spiral families meet on the same lobed, outward-flaring cup.
      tube({{0, -.04f, 0}, {0, .06f, 0}, {.016f, .23f, 0}, {.028f, .37f, 0}},
           {.085f, .052f, .025f, .041f}, detail ? 8 : 14);
      auto basket = [&](float t, float a) {
        float r = (.038f + .245f * std::sin(1.92f * t) * t + .028f * t) *
                  (1.f + .07f * std::sin(5 * a + 1.2f * t));
        return V3{.028f + .08f * t * t,
                  .37f + .53f * t + .025f * t * t * std::sin(3 * a + .6f), 0} +
               radial(a) * r;
      };
      int ribs = detail ? 10 : 18, steps = detail ? 8 : 15;
      for (int hand : {-1, 1}) {
        for (int k = 0; k < ribs; ++k) {
          std::vector<V3> path;
          std::vector<float> widths;
          for (int j = 0; j <= steps; ++j) {
            float t = float(j) / steps;
            float a =
                2.f * float(pi) * k / ribs + hand * (1.85f * t + .65f * t * t);
            path.push_back(basket(t, a));
            widths.push_back((detail ? .009f : .006f) * (.76f + .25f * t));
          }
          tube(path, widths, detail ? 3 : 5);
        }
      }
      for (float level : {.44f, .73f, 1.f}) {
        std::vector<V3> loop;
        for (int k = 0; k <= 2 * ribs; ++k)
          loop.push_back(basket(level, float(pi) * (k % (2 * ribs)) / ribs));
        tube(loop,
             std::vector<float>(loop.size(), level == 1.f ? .012f : .0055f), 5);
      }
      // The woven silica wall between the struts: one open, double-sided
      // cup a little inside them. Flex marks it as wall for the shader.
      {
        auto first = GLuint(vertices.size());
        int around = detail ? 16 : 36, rows = detail ? 7 : 16;
        for (int j = 0; j <= rows; ++j) {
          float t = .02f + .98f * j / rows;
          for (int k = 0; k <= around; ++k) {
            float a = 2.f * float(pi) * k / around;
            V3 p = basket(t, a), centre = basket(t, a + float(pi));
            V3 axis = (p + centre) * .5f;
            p = axis + (p - axis) * .975f;
            V3 dt = basket(std::min(1.f, t + .01f), a) -
                    basket(std::max(0.f, t - .01f), a);
            V3 da = basket(t, a + .01f) - basket(t, a - .01f);
            V3 n = unit(cross(da, dt));
            vertices.push_back({p, n, float(k) / around, t, 0, 1,
                                float(k) / around, t, .55f + .40f * t});
            if (j && k) {
              unsigned q = first + unsigned(j) * (around + 1) + k;
              quad(q - around - 2, q - around - 1, q - 1, q);
            }
          }
        }
      }
    } else {
      for (int j = 0; j < (detail ? 11 : 22); ++j) {
        V3 base = radial(j * 2.4f + .47f*hash(j + 11)) * std::sqrt(hash(j + 6)) * 1.27f;
        float r = .09f + .23f * hash(j);
        float height = r * (.62f + .27f * hash(j + 53));
        base.y = .15f*height;
        spheroid(base, r, height, detail ? 6 : 10, detail ? 9 : 16, .12f);
        V3 knob = base + radial(j + .8f) * (.68f*r) + V3{0,.12f*r,0};
        spheroid(knob, .58f*r, .66f*height, detail ? 5 : 8, detail ? 8 : 13);
      }
    }
    for (size_t k = first; k < vertices.size(); ++k)
      if (vertices[k].tissue < 39)
        vertices[k].tissue = float(30 + species - 17);
  }
  void alpine() {
    size_t first = vertices.size();
    if (species == 26) {
      // Prostrate leader turns up at the tip. Branches on the sheltered side
      // keep their needles and extend farther than the exposed ones.
      auto leader = [](float t) { return V3{.48f*t*t,t,.09f*t}; };
      tube({leader(0),leader(.36f),leader(.74f),leader(1)}, {.064f,.048f,.029f,.008f}, 6);
      for (int j = 0; j < (detail ? 13 : 27); ++j) {
        float t = .18f + .80f * hash(j+534), a = 2.4f*j;
        V3 root = leader(t), dir = radial(a);
        float span = (.77f-.45f*t)*(.73f+.36f*dir.x);
        V3 elbow = root + dir*(.52f*span) + V3{.05f,-.07f,0};
        V3 tip = elbow + dir*(.48f*span) + V3{.06f,.16f,0};
        tube({root,elbow,tip},{.031f*(1-t)+.009f,.017f,.004f},4);
        for (int k = 0; k < (detail ? 3 : 7); ++k) {
          float u = float(k+1)/(detail ? 4.f : 8.f);
          blade(elbow*(1-u)+tip*u,a+(k%2?1.f:-1.f),.15f,.10f,.04f,.055f,3,j+k,.15f,24);
        }
      }
    } else if (species == 27) {
      for (int j=0; j<(detail?7:17); ++j) {
        float a=2.4f*j, r=.48f*std::sqrt(hash(j+21));
        V3 foot=radial(a)*r;
        float height=.12f+.13f*(1-r);
        hummock(foot,.25f,.21f,height,a);
        // Paired shoots interrupt the low cushion silhouette at player distance.
        if (!detail)
          for (int k=0;k<5;++k) {
            float bearing=a+2.4f*k;
            V3 tip=foot+radial(bearing)*.13f+V3{0,.62f*height,0};
            blade(tip,bearing,.045f,.057f,.028f,.022f,2,j+k,.3f,25);
          }
      }
      for(size_t k=first;k<vertices.size();++k) vertices[k].tissue=25;
    } else if (species == 28) {
      for(int j=0;j<(detail?14:33);++j) {
        float a=2.4f*j, age=hash(j+190);
        blade(radial(a)*(.07f+.12f*age),a,.09f+.36f*age,.41f+.19f*age,
              .36f*age,.015f,detail?3:6,j,.62f,26);
      }
    } else {
      cobbles();
      for(size_t k=first;k<vertices.size();++k) vertices[k].tissue=27;
    }
  }
  void cards() {
    for (int slice = impostor::slices - 1; slice >= 0; --slice) {
      auto first = GLuint(vertices.size());
      for (int i = 0; i < impostor::corners; ++i)
        vertices.push_back(
            {{}, {0, 1, 0}, 0, 0, float(-1 - slice), 0, float(i), 0, 1});
      // A strip through the interior avoids a fan of thin triangles at
      // one corner of a subpixel crown.
      unsigned lo = first, hi = first + impostor::corners - 1;
      while (hi - lo > 1) {
        indices.insert(indices.end(), {lo, lo + 1, hi});
        ++lo;
        if (hi - lo > 1) {
          indices.insert(indices.end(), {lo, hi - 1, hi});
          --hi;
        }
      }
    }
  }
  MeshBuilder() {
    std::array<tree_bundle::Bundle, 3> trees;
    constexpr std::array<int, 3> seeds{2107, 4519, 8873};
    for (int i = 0; i < 3; ++i)
      trees[i].load(fs::path(WORLD_DATA_DIR).parent_path() / "assets/trees" /
                        ("vault-tree-" + std::to_string(seeds[i]) + ".bin"),
                    1, 0);
    auto fallback = std::find_if(trees.begin(), trees.end(), [](const auto &t) {
      return !t.sites.empty();
    });
    const auto stones = rocks::scree(107);
    for (int i = 0; i < farCrownBin; ++i) {
      species = i < 12 ? i / 4 : 3 + (i - 12) % groundKinds;
      detail = i < 12 ? i % 4 : (i - 12) / groundKinds;
      auto &cmd = meshes[i];
      cmd.firstIndex = unsigned(indices.size());

      if (species >= 26)
        alpine();
      else if (species >= 17)
        marineSpecimen();
      else if (species == 12)
        mossBank();
      else if (species == 13)
        cobbles();
      else if (species == 14)
        leafDrift();
      else if (species == 15)
        elephantEars();
      else if (species == 16)
        deadwood();
      else if (species == 11) {
        const auto &chips = stones.detail[detail + 1];
        auto first = GLuint(vertices.size());
        for (const auto &v : chips.vertices)
          vertices.push_back({v.pos, v.normal, v.tint, 0, 15, 0, 0, 0, v.sky});
        for (auto index : chips.indices)
          indices.push_back(first + index);
      } else if (species == 10)
        litterPatch();
      else if (species == 9)
        forestGrass();
      else if (species == 8)
        carpet();
      else if (species == 7)
        fern();
      else if (species == 6)
        deadwood();
      else if (species >= 3) {
        understory();
        if (species == 4) reedHeads();
      }
      else if (fallback != trees.end()) {
        if (detail == 3)
          cards();
        else {
          cookedTree(trees[species].sites.empty() ? *fallback : trees[species]);
          treeRoots();
        }
      }
      cmd.count = unsigned(indices.size()) - cmd.firstIndex;
    }
  }
  // Conservative occlusion spheres in specimen units. Entries 0-16 cover the
  // detailed meshes of each species, 17-19 the crown cards of the three
  // trees. Each is (centre height, radius upright, radius at the steepest
  // lean, grade reach) then (root reach, root offset, root height, unused).
  // The vertex shader widens a specimen by up to 1.17, leans a tree by up to
  // 0.176 of its height and folds the grade into the collar. The cull shader
  // adds wind, grade and wake margins per instance.
  static constexpr float widest = 1.17f, steepestLean = .176f;
  static std::array<float, 8> sphere(const std::vector<V3> &points,
                                     bool collared) {
    if (points.empty())
      return {.52f, 1.7f, 1.7f, 0, 0, 0, 0, 0};
    float low = 1.e9f, high = -1.e9f, slope = 0;
    for (auto q : points) {
      low = std::min(low, q.y);
      high = std::max(high, q.y);
      // The vertex shader's collar: 1 - smoothstep(0.025, 0.30, y).
      float t = std::clamp((q.y - .025f) / .275f, 0.f, 1.f);
      float collar = collared ? 1 - t * t * (3 - 2 * t) : 1.f;
      slope = std::max(slope, collar * widest * std::hypot(q.x, q.z));
    }
    auto radius = [&](float centre, float lean) {
      float r = 0;
      for (auto q : points) {
        float across =
            widest * std::hypot(q.x, q.z) + lean * std::max(q.y, 0.f);
        r = std::max(r, std::hypot(across, q.y - centre));
      }
      return r;
    };
    float best = .5f * (low + high), smallest = radius(best, 0);
    for (int i = 0; i <= 64; ++i) {
      float c = low + (high - low) * i / 64.f, r = radius(c, 0);
      if (r < smallest)
        smallest = r, best = c;
    }
    // Seating lowers stems by up to 0.016. Pad for float rounding.
    return {best, smallest + .02f, radius(best, steepestLean) + .02f, slope,
            0,    0,               0,                                 0};
  }
  std::array<std::array<float, 8>, 20> plantBounds() const {
    std::array<std::array<float, 8>, 20> out{};
    for (int kind = 0; kind < 17; ++kind) {
      std::vector<V3> body;
      float rootA = 0, rootB = 0, rootY = 0;
      auto collect = [&](int mesh) {
        const auto &cmd = meshes[mesh];
        for (unsigned i = 0; i < cmd.count; ++i) {
          const auto &v = vertices[indices[cmd.firstIndex + i]];
          if (kind < 3 && v.tissue == 16) {
            rootA = std::max(rootA, std::hypot(v.p.x, v.p.z));
            rootB = std::max(rootB, std::hypot(v.side, v.flex));
            rootY = std::max(rootY, v.p.y);
          } else
            body.push_back(v.p);
        }
      };
      if (kind < 3)
        for (int lod = 0; lod < 3; ++lod)
          collect(kind * 4 + lod);
      else {
        collect(12 + kind - 3);
        collect(12 + groundKinds + kind - 3);
      }
      out[kind] = sphere(body, kind < 3);
      out[kind][4] = rootA;
      out[kind][5] = rootB;
      out[kind][6] = rootY;
      if (kind >= 3 || body.empty())
        continue;
      // Crown cards lie on the charts of their baked views. The vertex
      // shader reseats each corner along the view ray through (0, 0.55, 0)
      // onto a slab centre, keeping its offset across that ray.
      const auto &atlas = projections[kind];
      V3 seat{0, .55f, 0};
      float depth = 0, across = 0;
      for (const auto &v : atlas.view)
        for (int s = 0; s < impostor::slices; ++s)
          depth = std::max(
              depth,
              std::abs(impostor::slabCentre(v, s) -
                       dot(seat, V3{v.front[0], v.front[1], v.front[2]})));
      // A ray stays within 45 degrees of each view that it blends.
      depth *= std::sqrt(2.f);
      auto reach = [&](const impostor::Chart &c) {
        for (const auto &q : c.point) {
          V3 d = V3{q[0], q[1], q[2]} - seat;
          across = std::max(across, std::sqrt(dot(d, d)));
        }
      };
      for (const auto &c : atlas.chart)
        reach(c);
      for (const auto &c : atlas.outline)
        reach(c);
      float ball = std::hypot(across, depth);
      // Sample the card ball's boundary in the vertical plane.
      std::vector<V3> cards;
      for (int i = 0; i <= 180; ++i) {
        float a = float(pi) * i / 180;
        cards.push_back({ball * std::sin(a), .55f + ball * std::cos(a), 0});
      }
      out[17 + kind] = sphere(cards, true);
    }
    return out;
  }
  // Measured maximum specimen-space height (+2% safety pad) per species,
  // used for physical sub-texel shadow-caster culling.
  std::array<float, 3 + groundKinds> plantMaxY() const {
    std::array<float, 3 + groundKinds> out{};
    out.fill(1.f);
    for (int kind = 0; kind < 3 + groundKinds; ++kind) {
      float high = 0.f;
      auto scan = [&](int mesh) {
        const auto &cmd = meshes[mesh];
        for (unsigned i = 0; i < cmd.count; ++i)
          high = std::max(high, vertices[indices[cmd.firstIndex + i]].p.y);
      };
      if (kind < 3) {
        for (int lod = 0; lod < 3; ++lod)
          scan(kind * 4 + lod);
      } else {
        scan(12 + kind - 3);
        scan(12 + groundKinds + kind - 3);
      }
      if (high > 0.f)
        out[kind] = high + .02f;
    }
    return out;
  }
};

struct Rect {
  int x = 0, y = 0, w = 0, h = 0;
  int area() const { return w * h; }
};
// Bound a spherical cap on EACH face it intersects. Extremal chart slopes
// solve (u*n-o)^2 = sin(theta)^2*(1+u^2). This includes seams and poles.
inline Rect cap(Axis eye, int face, int cells, double metres) {
  Axis d = normalized(eye);
  double n[] = {d.x, -d.x, d.y, -d.y, d.z, -d.z};
  double u[] = {-d.z, d.z, d.x, d.x, d.x, -d.x};
  double v[] = {-d.y, -d.y, d.z, -d.z, -d.y, -d.y};
  double a = n[face], s = std::min(.1, metres / (radius - 500.));
  if (a < .54)
    return {};
  auto interval = [&](double b) {
    double den = a * a - s * s, center = a * b / den,
           r = s * std::sqrt(a * a + b * b - s * s) / den;
    auto cell = [&](double t) {
      return (std::atan(t) * (2 / pi) + .5) * cells;
    };
    return std::array<int, 2>{
        std::clamp(int(std::floor(cell(center - r))), 0, cells),
        std::clamp(int(std::ceil(cell(center + r))), 0, cells)};
  };
  auto x = interval(u[face]), y = interval(v[face]);
  return {x[0], y[0], x[1] - x[0], y[1] - y[0]};
}

// Camera windows are small. A designer's footprint may span several cube
// faces, so use the full projected chord bounds for large edit caps.
inline Rect editCap(Axis d, int face, int cells, double metres) {
  if (metres < .03 * radius)
    return cap(d, face, cells, metres);
  double n[] = {d.x, -d.x, d.y, -d.y, d.z, -d.z};
  double u[] = {-d.z, d.z, d.x, d.x, d.x, -d.x};
  double v[] = {-d.y, -d.y, d.z, -d.z, -d.y, -d.y};
  double s = metres / radius, a = n[face];
  if (a + s < 1. / std::sqrt(3.))
    return {};
  if (a <= s)
    return {0, 0, cells, cells};
  auto interval = [&](double b) {
    double lo = (b - s) / (b < s ? a - s : a + s),
           hi = (b + s) / (b > -s ? a - s : a + s);
    auto cell = [&](double t) {
      return (std::atan(t) * (2. / pi) + .5) * cells;
    };
    return std::array<int, 2>{std::clamp(int(std::floor(cell(lo))), 0, cells),
                              std::clamp(int(std::ceil(cell(hi))), 0, cells)};
  };
  auto x = interval(u[face]), y = interval(v[face]);
  return {x[0], y[0], x[1] - x[0], y[1] - y[0]};
}

struct Window {
  GLuint nursery = 0;
  int side = 0;
  Rect old{}, rect{};
  unsigned offset = 0;
  size_t changeCursor = 0;
};

// Stable slot identities keep paws, chassis and head sweeps independent when
// another body leaves the field. World positions retain the navigation
// precision.
enum class BodyType { Player, Runner, Bike, Scout, Fauna };
struct BrushBody {
  Axis position{};
  V3 velocity{};
  float radius = 0, height = 0, impact = 0;
  BodyType type = BodyType::Player;
  uint64_t identity = 0;
};
using BrushBodies = std::array<BrushBody, 240>;

class BrushWake {
  static constexpr int side = 256;
  struct Chart {
    Axis center{}, east{}, north{};
    std::array<float, 2> project(Axis v) const {
      return {float(inner(v, east)), float(inner(v, north))};
    }
  } chart;
  std::unique_ptr<Program> compute =
      buildProgram("foliage-wake.comp", wakeCompute);
  GLuint textures[2]{}, upload = 0;
  int front = 0;
  BrushBodies previous{};
  Axis tangentOrigin{};
  std::array<float, 2> eyeOffset{};
  double clock = 0, remaining = 0, strideMetres = 0;

public:
  BrushWake() {
    glCreateTextures(GL_TEXTURE_2D, 2, textures);
    for (GLuint texture : textures) {
      glTextureStorage2D(texture, 1, GL_RGBA16F, side, side);
      glTextureParameteri(texture, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
      glTextureParameteri(texture, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
      glTextureParameteri(texture, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
      glTextureParameteri(texture, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    }
    glCreateBuffers(1, &upload);
  }
  BrushWake(const BrushWake &) = delete;
  ~BrushWake() {
    glDeleteBuffers(1, &upload);
    glDeleteTextures(2, textures);
  }
  bool active() const { return remaining > 0; }
  GLuint texture() const { return textures[front]; }
  V3 east() const { return chart.east.render(); }
  V3 north() const { return chart.north.render(); }
  std::array<float, 2> eye() const { return eyeOffset; }
  float phase() const { return float(std::remainder(clock * 22., 2. * pi)); }
  void bind(Program &program) const {
    program.set("brushPhase", phase());
    program.set("wakeEast", chart.east.render());
    program.set("wakeNorth", chart.north.render());
    program.set("wakeEye", eyeOffset[0], eyeOffset[1]);
  }
  void step(Axis eye, double dt, const BrushBodies &bodies, bool cut = false) {
    dt = std::max(0., dt);
    Chart old = chart;
    Axis moved = eye - old.center;
    bool keep = active() && inner(moved, moved) < 96. * 96. && dt < 12.;
    remaining = keep ? std::max(0., remaining - dt) : 0.;
    struct Entry {
      V3 end;
      float radius;
      V3 start;
      float height;
      V3 velocity;
      float pulse;
      int identity[4];
    };
    static_assert(sizeof(Entry) == 64);
    std::array<Entry, std::tuple_size<BrushBodies>::value> block{};
    unsigned count = 0;
    for (size_t i = 0; i < bodies.size(); ++i) {
      const auto &b = bodies[i], &last = previous[i];
      if (b.radius <= 0)
        continue;
      V3 end = (b.position - eye).render();
      const Axis motion = b.position - last.position;
      // A camera can outrun its old texture. Keep a physically continuous
      // hull sweep even when both endpoints lie outside the new chart.
      double maxTravel = std::max(
          12., dt * (100. + 2. * std::sqrt(dot(b.velocity, b.velocity))));
      const bool swept = !cut && dt < 12. && last.radius > 0 &&
                         b.type == last.type && b.identity == last.identity &&
                         inner(motion, motion) <= maxTravel * maxTravel;
      V3 start = swept ? (last.position - eye).render() : end;
      V3 segment = end - start;
      V3 nearest =
          start +
          segment * std::clamp(-dot(start, segment) /
                                   std::max(.000001f, dot(segment, segment)),
                               0.f, 1.f);
      if (dot(nearest, nearest) > 96.f * 96.f)
        continue;
      V3 velocity = b.velocity;
      if (swept && dt > 1.e-5 &&
          (b.type == BodyType::Player || b.type == BodyType::Runner))
        velocity = motion.render() * float(1. / dt);
      float pulse = b.impact;
      if (swept && b.type == BodyType::Player && dt > 1.e-5) {
        auto up = normalized(b.position);
        Axis planar = motion - up * inner(motion, up);
        double step = std::sqrt(inner(planar, planar));
        strideMetres = std::fmod(strideMetres + step, .78);
        pulse = float(
            std::min(1., step / dt) *
            std::pow(.5 + .5 * std::cos(strideMetres * 2. * pi / .78), 6.));
      }
      block[count++] = {end,
                        b.radius,
                        start,
                        b.height,
                        velocity,
                        pulse,
                        {int(b.type), 0, 0, 0}};
    }
    previous = bodies;
    if (count)
      remaining = 12.;
    if (!active())
      return;

    Axis travel = eye - tangentOrigin;
    if (!keep || inner(travel, travel) > 2048. * 2048.) {
      tangentOrigin = eye;
      Axis up = normalized(eye);
      chart.east = normalized(
          wedge(std::abs(up.z) < .9 ? Axis{0, 0, 1} : Axis{1, 0, 0}, up));
      chart.north = wedge(up, chart.east);
    }
    // Snap in double before uploading camera-relative metres. Only the newly
    // exposed strip falls outside history. A tangent change reprojects it.
    Axis shift = eye - tangentOrigin;
    double x = std::remainder(inner(shift, chart.east), .25),
           z = std::remainder(inner(shift, chart.north), .25);
    chart.center = eye - chart.east * x - chart.north * z;
    eyeOffset = {float(x), float(z)};
    auto pair = [&](const char *name, std::array<float, 2> v) {
      compute->set(name, v[0], v[1]);
    };
    compute->use();
    bind(*compute);
    pair("previousOffset", old.project(chart.center - old.center));
    pair("oldEast", old.project(chart.east));
    pair("oldNorth", old.project(chart.north));
    compute->set("keepHistory", int(keep));
    compute->set("bodyCount", int(count));
    // A binary tick is exact in FP16 over the 12-second recovery interval,
    // even when rendering much faster than one tick per frame.
    double ticks = std::floor(clock * 64.);
    clock += dt;
    compute->set("elapsed", float((std::floor(clock * 64.) - ticks) / 64.));
    glNamedBufferData(upload, sizeof(block), block.data(), GL_STREAM_DRAW);
    glBindBufferBase(GL_UNIFORM_BUFFER, 2, upload);
    glBindTextureUnit(0, textures[front]);
    front ^= 1;
    glBindImageTexture(0, textures[front], 0, GL_FALSE, 0, GL_WRITE_ONLY,
                       GL_RGBA16F);
    glDispatchCompute(side / 8, side / 8, 1);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                    GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
  }
};

// One metre per texel in the regional tangent plane. Only tall nursery plants
// yield to hero footprints. Moss, litter and low groundcover remain continuous.
struct UnderstoryMask {
  GLuint texture = 0;
  Axis center{};
  V3 east{}, north{};
  // Shore stands clear every understory kind, not only the jungle guild.
  bool everyKind = false;
  static constexpr int side = 320;
};

class Biosphere {
  friend struct GenesisNurseryProbe;
  std::array<Ring, 6> rings = forestRings();
  BrushWake wake;
  canopy::PlanetCanopyVolume forest;
  GLuint farImages[2]{}, crownQueries[4]{};
  hiz::RescueList rescueList;
  float focalPixels = 0;
  bool predict = false;
  const bool farCrownsEnabled = !hiz::flag("OUTCROP_LOD3B_DISABLE");
  // Per-group colour timings for the standalone benchmark: detailed trees,
  // ground flora, crown cards, far crowns, then the rescue phase.
  const bool breakdown = hiz::flag("OUTCROP_BIOSPHERE_BREAKDOWN");
  // Foliage is fragment bound: overlapping leaves shade once after a depth
  // prepass. OUTCROP_FOLIAGE_PREPASS=0 restores the single colour pass.
  const bool prepass = [] {
    auto v = std::getenv("OUTCROP_FOLIAGE_PREPASS");
    return !v || std::string_view(v) != "0";
  }();
  const CameraPass cameraColor = prepass ? CameraPass::Equal : CameraPass::Forward;
  GLuint cameraQueries[2][4]{};
  bool rescued = false;
  std::unique_ptr<Program> cameraProgram(const char *name, bool cards, bool far, CameraPass pass) {
    return buildProgram(name, foliageVertex(false, cards, far, pass == CameraPass::Coverage),
                        foliageFragment(false, cards, far, pass));
  }
  std::unique_ptr<Program> coverage = prepass ? cameraProgram("foliage-depth.glsl", false, false, CameraPass::Coverage) : nullptr,
                           cardCoverage = prepass ? cameraProgram("crown-depth.glsl", true, false, CameraPass::Coverage) : nullptr,
                           farCoverage = prepass ? cameraProgram("crown-far-depth.glsl", true, true, CameraPass::Coverage) : nullptr;
  GLuint groupQueries[48]{};
  unsigned groupStamps = 0;
  void groupMark(int group) {
    if (breakdown && groupStamps < 48) {
      groupSlots[groupStamps / 2] = group;
      glQueryCounter(groupQueries[groupStamps++], GL_TIMESTAMP);
    }
  }
  int groupSlots[24]{};
  std::unique_ptr<Program> rescue = buildProgram("foliage-rescue.comp",
                                                 rescueSource),
                           farScene =
                               cameraProgram("crown-far.glsl", true, true, cameraColor);
  std::array<int,3> bubbleCell{{-1,0,0}};
  std::vector<Axis> seeps;
  GLuint pollenBuffer = 0;
  std::unique_ptr<Program> pollen =
      buildProgram("brush-pollen.glsl", pollenVertex, pollenFragment);
  std::unique_ptr<Program>
      scatter = buildProgram("foliage-plant.comp", plantSource),
      macro = buildProgram("foliage-macro.glsl", macroVertex, macroFragment),
      mist = buildProgram("foliage-mist.glsl", mistVertex, mistFragment),
      cull = buildProgram("foliage-cull.comp", cullSource),
      scene = cameraProgram("foliage-scene.glsl", false, false, cameraColor),
      shadow = buildProgram("foliage-caster.glsl", foliageVertex(true, false),
                            foliageFragment(true, false)),
      shadowOpaque = buildProgram(
          "foliage-caster-opaque.glsl",
          foliageVertex(true, false, false, false, true),
          foliageFragment(true, false, false, CameraPass::Forward, true)),
      cardScene = cameraProgram("crown-scene.glsl", true, false, cameraColor),
      cardShadow = buildProgram("crown-caster.glsl", foliageVertex(true, true),
                                foliageFragment(true, true));
  GLuint vao = 0, buffers[8]{}, images[3]{}, scan = 0, outline = 0;
  GLuint bark = 0, barkNormal = 0, barkRough = 0, moss = 0, grass = 0,
         litter = 0, mossyStone = 0;
  enum {
    verts,
    elements,
    commands,
    instances,
    references,
    crownViews,
    windBlock,
    stoneParents
  };
  std::array<Command, meshCount> templates{};
  std::array<std::array<Window, 6>, defaultRings.size()> windows{};
  std::unique_ptr<EcosystemQuery> rockSites;
  std::unique_ptr<Program> editedScatter;
  std::array<float, 96> rootRadius{};
  size_t changeCursor = 0;
  Axis stoneCenter{};
  using Stone = std::array<float, 4>;
  std::vector<Stone> stones;
  unsigned instanceCapacity = 0, referenceCapacity = 0;
  uint64_t nurseryRevision = 0, nurseryEditRevision = 0,
           nurseryTreeRevision = 0;
  bool active = false;
  std::array<std::array<float, 4>, 3> lastWind{};
  // Enabled by the standalone benchmark. Queries enclose only foliage work.
  bool profiling = std::getenv("OUTCROP_BIOSPHERE_PROFILE") != nullptr;
  // Scatter, two sun layers, up to two overhead strips per level, colour.
  GLuint queries[20]{};
  unsigned stamps = 0;
  void mark() {
    if (profiling)
      glQueryCounter(queries[stamps++], GL_TIMESTAMP);
  }

  void bakeCrowns() {
    constexpr int dim = impostor::resolution;
    constexpr int layersPerSpecies = impostor::views * impostor::slices;
    constexpr int layers = 3 * layersPerSpecies;
    auto bake = buildProgram("foliage-impostor.glsl", bakeVertex, bakeFragment);
    GLint previous, viewport[4], oldDepth, drawRead;
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &previous);
    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &drawRead);
    glGetIntegerv(GL_VIEWPORT, viewport);
    glGetIntegerv(GL_DEPTH_FUNC, &oldDepth);
    bool cullWasOn = glIsEnabled(GL_CULL_FACE),
         depthWasOn = glIsEnabled(GL_DEPTH_TEST);
    glCreateTextures(GL_TEXTURE_2D_ARRAY, 3, images);
    for (auto tex : images) {
      glTextureStorage3D(tex, 8, tex == images[2] ? GL_RG8 : GL_RGBA8, dim, dim,
                         layers);
      glTextureParameteri(tex, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
      glTextureParameteri(tex, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
      for (auto key : {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T})
        glTextureParameteri(tex, key, GL_CLAMP_TO_BORDER);
    }
    GLuint fb, depth;
    glCreateFramebuffers(1, &fb);
    glCreateRenderbuffers(1, &depth);
    glNamedRenderbufferStorage(depth, GL_DEPTH_COMPONENT24, dim, dim);
    glNamedFramebufferRenderbuffer(fb, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER,
                                   depth);
    GLenum colors[] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1,
                       GL_COLOR_ATTACHMENT2};
    glNamedFramebufferDrawBuffers(fb, 3, colors);
    glBindFramebuffer(GL_FRAMEBUFFER, fb);
    glViewport(0, 0, dim, dim);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDisable(GL_CULL_FACE);
    glBindVertexArray(vao);
    bake->use();
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, buffers[crownViews]);
    glBindTextureUnit(2, scan);
    glBindTextureUnit(8, outline);
    bake->set("hasOutline", int(outline != 0));
    bake->set("hasScan", int(scan != 0));
    const float clear[4]{}, one = 1;
    for (int i = 0; i < layers; ++i) {
      for (int j = 0; j < 3; ++j)
        glNamedFramebufferTextureLayer(fb, colors[j], images[j], 0, i);
      if (glCheckNamedFramebufferStatus(fb, GL_FRAMEBUFFER) !=
          GL_FRAMEBUFFER_COMPLETE)
        throw std::runtime_error("Incomplete foliage impostor framebuffer");
      glClearBufferfv(GL_COLOR, 0, clear);
      glClearBufferfv(GL_COLOR, 1, clear);
      glClearBufferfv(GL_COLOR, 2, clear);
      glClearBufferfv(GL_DEPTH, 0, &one);
      bake->set("layer", i);
      const auto &mesh = templates[(i / layersPerSpecies) * 4];
      glDrawElements(GL_TRIANGLES, mesh.count, GL_UNSIGNED_INT,
                     reinterpret_cast<void *>(uintptr_t(mesh.firstIndex) *
                                              sizeof(GLuint)));
    }
    // A complete single-slab bake preserves both halves of the silhouette.
    // 32 texels comfortably oversample the 4-pixel transition.
    constexpr int farDim = 32;
    if (!forest.hasBricks()) {
      glCreateTextures(GL_TEXTURE_2D_ARRAY, 2, farImages);
      for (auto tex : farImages) {
        glTextureStorage3D(tex, 6, GL_RGBA8, farDim, farDim,
                           3 * impostor::views);
        glTextureParameteri(tex, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTextureParameteri(tex, GL_TEXTURE_MIN_FILTER,
                            GL_LINEAR_MIPMAP_LINEAR);
        for (auto key : {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T})
          glTextureParameteri(tex, key, GL_CLAMP_TO_BORDER);
      }
      glNamedFramebufferDrawBuffers(fb, 2, colors);
      glNamedFramebufferTexture(fb, GL_COLOR_ATTACHMENT2, 0, 0);
      glViewport(0, 0, farDim, farDim);
      bake->set("wholeCrown", 1);
      for (int i = 0; i < 3 * impostor::views; ++i) {
        for (int j = 0; j < 2; ++j) {
          glNamedFramebufferTextureLayer(fb, colors[j], farImages[j], 0, i);
        }
        glClearBufferfv(GL_COLOR, 0, clear);
        glClearBufferfv(GL_COLOR, 1, clear);
        glClearBufferfv(GL_DEPTH, 0, &one);
        bake->set("layer", i * impostor::slices);
        const auto &mesh = templates[4 * (i / impostor::views)];
        glDrawElements(GL_TRIANGLES, mesh.count, GL_UNSIGNED_INT,
                       reinterpret_cast<void *>(uintptr_t(mesh.firstIndex) *
                                                sizeof(GLuint)));
      }
      for (auto tex : farImages)
        glGenerateTextureMipmap(tex);
    }
    for (auto tex : images)
      glGenerateTextureMipmap(tex);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, previous);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, drawRead);
    glViewport(viewport[0], viewport[1], viewport[2], viewport[3]);
    glDepthFunc(oldDepth);
    if (cullWasOn)
      glEnable(GL_CULL_FACE);
    if (!depthWasOn)
      glDisable(GL_DEPTH_TEST);
    glDeleteFramebuffers(1, &fb);
    glDeleteRenderbuffers(1, &depth);
  }
  // The near carpet uses the same deterministic rock footprints as collision
  // and rendering. Cache a disk that encloses every corner of its chart window.
  void collectStones(Axis center, const Surface &surface) {
    if (!rockSites)
      rockSites = std::make_unique<EcosystemQuery>(surface.field());
    stones.clear();
    for (const auto &o : rockSites->obstaclesNear(center, 165.)) {
      if (o.kind == EcosystemQuery::Kind::Rock)
        stones.push_back({float(o.position.x), float(o.position.y),
                          float(o.position.z), o.radiusM});
    }
    glNamedBufferData(buffers[stoneParents], stones.size() * sizeof(Stone),
                      stones.data(), GL_STREAM_DRAW);
    stoneCenter = center;
  }

  std::vector<outpost::Change> changedSkirts(const GenesisChanges &changes,
                                             const Surface &surface) {
    std::vector<outpost::Change> result;
    if (changes.empty() || !rockSites)
      return result;
    const auto &radii = ecosystemRockShapes().maxRadius;
    double widest = *std::max_element(radii.begin(), radii.end());
    if (!changes.intersects(normalized(stoneCenter), 165. + 2. * widest + 25.))
      return result;

    // A displaced boulder can have a skirt on the opposite side of its
    // footprint. Replant the old/new footprints of changed stones only.
    auto previous = stones;
    collectStones(stoneCenter, surface);
    std::sort(previous.begin(), previous.end());
    std::sort(stones.begin(), stones.end());
    std::vector<Stone> changed;
    std::set_symmetric_difference(previous.begin(), previous.end(),
                                  stones.begin(), stones.end(),
                                  std::back_inserter(changed));
    for (auto &r : changed)
      result.push_back({0, normalized({r[0], r[1], r[2]}), r[3] + 4.});
    return result;
  }

  void skirtParents(int face, Axis eye, const Surface &surface,
                    Program &program) {
    Axis center = normalized(eye) * double(radius);
    if (inner(center - stoneCenter, center - stoneCenter) > 24. * 24.)
      collectStones(center, surface);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, buffers[stoneParents]);
    program.set("stoneCount", int(stones.size()));
    std::array<int, 4> masks, cells;
    std::array<int, 16> bounds;
    for (int i = 0; i < 4; ++i) {
      const auto &w = windows[i][face];
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, i + 1, w.nursery);
      const auto &r = w.rect;
      bounds[4 * i] = r.x;
      bounds[4 * i + 1] = r.y;
      bounds[4 * i + 2] = r.x + r.w;
      bounds[4 * i + 3] = r.y + r.h;
      cells[i] = rings[i].cells;
      masks[i] = w.side - 1;
    }
    glUniform4iv(program.loc("parentWindow[0]"), 4, bounds.data());
    glUniform4iv(program.loc("parentMask"), 1, masks.data());
    glUniform4iv(program.loc("parentCells"), 1, cells.data());
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
  }
  // Regenerate only the two entering strips of the torus. Disjoint strips
  // never alias in one dispatch, including a diagonal move across a corner.
  void plant(Window &w, int face, int ring, const Surface &surface, Axis eye,
             bool &bound, const GenesisChanges &changes,
             const std::vector<outpost::Change> &stoneChanges) {
    Rect r = w.rect, b = w.old;
    int x0 = std::max(r.x, b.x), x1 = std::min(r.x + r.w, b.x + b.w);
    int y0 = std::max(r.y, b.y), y1 = std::min(r.y + r.h, b.y + b.h);
    bool parentsBound = false;
    auto fill = [&](Rect part) {
      if (part.area() <= 0)
        return;
      if (surface.field().hasOutposts() && !editedScatter) {
        editedScatter = buildProgram("foliage-plant-outpost.comp",
                                     foliagePlantSource(true));
        editedScatter->use();
        glUniform1fv(editedScatter->loc("rootRadius[0]"), rootRadius.size(),
                     rootRadius.data());
      }
      Program &program =
          surface.field().hasOutposts() ? *editedScatter : *scatter;
      if (!bound) {
        surface.bindTerrainField(program);
        glBindTextureUnit(5, surface.provinceTexture());
        glBindTextureUnit(6, surface.tiles().forestWaterways());
        V3 archUp=unit(reefChannel.radial);
        V3 right=unit(cross(reefChannel.bearing,archUp));
        program.set("reefArchUp", archUp);
        program.set("reefArchRight", right);
        program.set("reefArchAhead", cross(archUp, right));
        program.set("gateExtent", TideGate::halfX + 80, TideGate::halfZ + 80);
        bound = true;
      }
      if (ring >= 4 && !parentsBound) {
        skirtParents(face, eye, surface, program);
        parentsBound = true;
      }
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, w.nursery);
      program.set("wrapMask", w.side - 1);
      program.set("face", face);
      program.set("ring", ring);
      program.set("faceCells", rings[ring].cells);
      glUniform2i(program.loc("firstCell"), part.x, part.y);
      glUniform2i(program.loc("gridSize"), part.w, part.h);
      glDispatchCompute((part.w + 7) / 8, (part.h + 7) / 8, 1);
    };
    if (x1 <= x0 || y1 <= y0)
      fill(r);
    else {
      fill({r.x, r.y, r.w, y0 - r.y});
      fill({r.x, y1, r.w, r.y + r.h - y1});
      fill({r.x, y0, x0 - r.x, y1 - y0});
      fill({x1, y0, r.x + r.w - x1, y1 - y0});
      // Entering strips already have fresh roots. Regrow the portion of each
      // old/new cap that survived the torus move, in parent-before-child order.
      auto refresh = [&](const outpost::Change &c, double halo) {
        auto a = editCap(c.centre, face, rings[ring].cells, c.radiusM + halo);
        int x = std::max(x0, a.x), y = std::max(y0, a.y);
        int right = std::min(x1, a.x + a.w), bottom = std::min(y1, a.y + a.h);
        if (right <= x || bottom <= y)
          return;
        int cells = rings[ring].cells;
        auto slope = [&](int i) {
          return std::tan(((i + .5) / cells - .5) * (.5 * pi));
        };
        // Jittered roots stay within their equiangular cell. On a cube
        // face the tangent derivative is at most two, and normalization
        // can only shorten the chart offset. Include GPU float roundoff.
        double reach = halo + 2.23 * radius / cells + .2;
        Rect pending;
        auto flush = [&] {
          if (pending.h) {
            glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
            fill(pending);
            ++nurseryRevision;
            ++nurseryEditRevision;
            ++nurseryTreeRevision;
            pending = {};
          }
        };
        for (int row = y; row < bottom; ++row) {
          double v = slope(row);
          int first = right, last = x;
          for (int col = x; col < right; ++col) {
            if (c.intersects(cubeAxis(face, slope(col), v), reach)) {
              first = std::min(first, col);
              last = col + 1;
            }
          }
          if (last <= first) { flush(); continue; }
          if (pending.h && pending.x == first && pending.w == last - first)
            ++pending.h;
          else {
            flush();
            pending = {first, row, last - first, 1};
          }
        }
        flush();
      };
      // 36 m is the desert shrub's basin stencil. Carpet recruitment also
      // depends on the root flare or fallen log of a nearby parent.
      double halo = ring == 0 ? 36. : ring >= 4 ? 24. : 5.;
      for (const auto &c : changes)
        refresh(c, halo);
      if (ring >= 4)
        for (const auto &c : stoneChanges)
          refresh(c, 0.);
    }
    w.old = r;
  }
  static void grow(GLuint buf, unsigned &capacity, unsigned need,
                   unsigned bytes) {
    if (need <= capacity)
      return;
    capacity = (need + 4095u) & ~4095u;
    glNamedBufferData(buf, GLsizeiptr(capacity) * bytes, nullptr,
                      GL_DYNAMIC_DRAW);
  }
  static void depthView(Program &p, const RenderFrame &f) {
    p.set("eyeCenter", f.eye);
    p.set("ahead", f.forward);
    float tanY = std::tan(f.fov * .5f);
    p.set("rightRay", f.right * (tanY * f.aspect));
    p.set("upRay", f.up * tanY);
    p.set("nearZ", f.nearZ);
    p.set("farZ", f.farZ);
    p.set("reversed", int(f.reversedZ));
    p.set("jitter", f.jitterX, f.jitterY);
  }
  void bindStand(Program &p, const RenderFrame &f, const Window &stand) {
    auto rect = stand.rect;
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, stand.nursery);
    glUniform4i(p.loc("standWindow"), rect.x, rect.y, rect.x + rect.w,
                rect.y + rect.h);
    p.set("standMask", stand.side - 1);
    p.set("standCells", rings[1].cells);
    p.set("eyeResidual", (f.eyeD - axis(f.eye)).render());
  }
  void drawMacro(const RenderFrame &f, const ShadowBindings &shadows,
                 GLuint depth, GLuint province, GLuint waterways, GLuint elevation) {
    // Above 19 km every planet surface pixel has shellShare == 1.0 (100% discarded);
    // below -250 m abyssal depth no land >= 3 m is visible.
    double eyeAlt = std::sqrt(inner(f.eyeD, f.eyeD)) - radius;
    if (eyeAlt > 19000. || eyeAlt < -250.)
      return;
    macro->use();
    V3 jungle = jungleRegion(), east = unit(cross({0, 0, 1}, jungle));
    macro->set("highlandAxis", mountainRegion());
    macro->set("jungleAxis", jungle);
    macro->set("jungleEast", east);
    macro->set("jungleNorth", cross(jungle, east));
    macro->set("gateExtent", TideGate::halfX + 80, TideGate::halfZ + 80);
    depthView(*macro, f);
    int face = cubePoint(f.eye).face;
    const auto &stand = windows[1][face];
    macro->set("standFace", active && stand.rect.area() ? face : -1);
    if (active && stand.rect.area()) {
      bindStand(*macro, f, stand);
      const auto &carpet = windows[4][face];
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, carpet.nursery);
      glUniform4i(macro->loc("matWindow"), carpet.rect.x, carpet.rect.y,
                  carpet.rect.x + carpet.rect.w, carpet.rect.y + carpet.rect.h);
      macro->set("matMask", carpet.side - 1);
      macro->set("matCells", rings[4].cells);
      Shadows::bind(*macro, shadows, f.eyeD, 9);
      macro->set("sun", f.sun);
      // Keep sub-metre scan coordinates relative to the double camera.
      auto eye = f.eyeD;
      double u = face == 0   ? -eye.z
                 : face == 1 ? eye.z
                 : face == 5 ? -eye.x
                             : eye.x;
      double v = face == 2 ? eye.z : face == 3 ? -eye.z : -eye.y;
      macro->set("soilOrigin", float(std::fmod(u / 1.26, 128.)),
                 float(std::fmod(v / 1.26, 128.)));
      macro->set("soilBlock", float(128.*std::trunc(u/(1.26*128.))),
                 float(128.*std::trunc(v/(1.26*128.))));
      macro->set("hasLitter", int(litter != 0));
      macro->set("hasGroundMoss", int(moss != 0));
      glBindTextureUnit(7, litter);
      glBindTextureUnit(8, moss);
    }
    glBindTextureUnit(4, depth);
    glBindTextureUnit(5, province);
    glBindTextureUnit(3, elevation);
    glBindTextureUnit(6, waterways);
    // This pass reads the terrain depth and writes only RGB.
    glTextureBarrier();
    glDepthMask(GL_FALSE);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    glEnable(GL_BLEND);
    glBlendFuncSeparate(GL_DST_COLOR, GL_ZERO, GL_ZERO, GL_ONE);
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glDisable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ZERO);
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
  }
  void drawMist(const RenderFrame &f, const ShadowBindings &lights,
                GLuint depth) {
    if (!lights.valid || lights.splits[0] > 245.f)
      return;
    auto chart = cubePoint(f.eye);
    const auto &stand = windows[1][chart.face];
    if (!stand.rect.area())
      return;
    mist->use();
    forest.bindings().bind(*mist);
    depthView(*mist, f);
    bindStand(*mist, f, stand);
    auto cell = [&](float u) {
      return float((std::atan(u) * 2. / pi + .5) * rings[1].cells);
    };
    mist->set("eyeCell", cell(chart.u), cell(chart.v));
    mist->set("sun", f.sun);
    mist->set("nearestLight", lights.lightVP[0]);
    mist->set("nearestOffset", (f.eyeD - lights.cascadeOrigin[0]).render());
    glBindTextureUnit(4, depth);
    glBindTextureUnit(9, lights.csmTexture);
    glTextureBarrier();
    glDepthMask(GL_FALSE);
    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFuncSeparate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glDisable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ZERO);
    glDepthMask(GL_TRUE);
    glEnable(GL_DEPTH_TEST);
  }
  void submit(Program &p, Program &cards, int pass, const Matrix &vp,
              bool depthOnly = false) {
    p.use();
    // Rescue reuses the same uniforms and indirect command buffer.
    if (pass != 4) {
      p.set("vp", vp);
      p.set("monsoonAxis", jungleRegion());
      p.set("hasWake", int(wake.active()));
      wake.bind(p);
      glBindTextureUnit(16, wake.texture());
      p.set("hasOutline", int(outline != 0));
      glBindTextureUnit(8, outline);
      glBindTextureUnit(1, images[1]);
      glBindTextureUnit(17, images[2]);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, buffers[crownViews]);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, buffers[instances]);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, buffers[references]);
      glBindBuffer(GL_DRAW_INDIRECT_BUFFER, buffers[commands]);
      glBindVertexArray(vao);
    }
    glBindTextureUnit(0, images[0]);
    auto draw = [&](int first, int count) {
      auto offset = uintptr_t(pass * meshCount + first) * sizeof(Command);
      glMultiDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_INT,
                                  reinterpret_cast<void *>(offset), count, 0);
    };
    auto detailed = [&](int first, int count, int group) {
      if (!depthOnly) groupMark(group);
      p.set("firstSlot", first);
      draw(first, count);
      if (!depthOnly) groupMark(group);
    };
    bool color = pass == 0 || pass == 4;
    bool split = breakdown && color && !depthOnly;
    if (color) {
      // Roughly front to back: near trees, near flora, mid trees, far flora,
      // then distant trees. Opaque foliage then rejects hidden fragments
      // before shading.
      for (int lod = 0; lod < 3; ++lod) {
        detailed(3 + 3 * lod, 3, 0);
        if (lod < 2)
          detailed(12 + groundKinds * lod, groundKinds, 1);
      }
    } else {
      // Alpha-tested shadow casters (trees + leaf-cutout ground flora) run
      // the minimal cutout shader; solid/opaque ground, marine, and alpine
      // species run an empty-fragment depth-only shader for hardware fast-Z.
      auto drawSpan = [&](Program &prog, int first, int count) {
        prog.set("firstSlot", first);
        draw(first, count);
      };
      const bool wakeOn = wake.active();
      drawSpan(p, 3, 9); // Tree LOD0..2
      if (wakeOn) {
        // Under active brush wake, ground kinds 3..16 may LOD-crossfade.
        drawSpan(p, 12, 14);
        drawSpan(p, 12 + groundKinds, 14);
      } else {
        // Near LOD0 rosettes, desert shrubs, and ferns keep alpha cutout;
        // distant LOD1 tapered blades and all solid species use fast-Z opaque.
        drawSpan(p, 12 + 0, 1); // kind 3 LOD0
        drawSpan(p, 12 + 2, 1); // kind 5 LOD0
        drawSpan(p, 12 + 4, 1); // kind 7 LOD0
      }
      shadowOpaque->use();
      shadowOpaque->set("vp", vp);
      shadowOpaque->set("monsoonAxis", jungleRegion());
      shadowOpaque->set("hasWake", int(wakeOn));
      wake.bind(*shadowOpaque);
      if (wakeOn) {
        drawSpan(*shadowOpaque, 12 + 14, groundKinds - 14);
        drawSpan(*shadowOpaque, 12 + groundKinds + 14, groundKinds - 14);
      } else {
        drawSpan(*shadowOpaque, 12 + 1, 1);                     // kind 4 LOD0
        drawSpan(*shadowOpaque, 12 + 3, 1);                     // kind 6 LOD0
        drawSpan(*shadowOpaque, 12 + 5, groundKinds - 5);       // kinds 8..29 LOD0
        drawSpan(*shadowOpaque, 12 + groundKinds, groundKinds); // all LOD1
      }
    }
    bool measureCards = profiling && color && !depthOnly;
    int stamp = pass == 4 ? 2 : 0;
    if (measureCards)
      glQueryCounter(crownQueries[stamp], GL_TIMESTAMP);
    cards.use();
    if (pass != 4) {
      cards.set("vp", vp);
      cards.set("monsoonAxis", jungleRegion());
    }
    if (split)
      groupMark(2);
    draw(0, 3);
    if (split)
      groupMark(2);
    if (color && focalPixels > 0) {
      Program &far = depthOnly ? *farCoverage : *farScene;
      far.use();
      forest.bindBricks(far);
      if (pass != 4) {
        far.set("vp", vp);
        far.set("monsoonAxis", jungleRegion());
      }
      glBindTextureUnit(0, farImages[0]);
      glBindTextureUnit(1, farImages[1]);
      if (split)
        groupMark(3);
      draw(farCrownBin, 3);
      if (split)
        groupMark(3);
      glBindTextureUnit(1, images[1]);
    }
    if (measureCards)
      glQueryCounter(crownQueries[stamp + 1], GL_TIMESTAMP);
  }

  void cameraDraw(const RenderFrame &frame, int commandPass, bool depthOnly) {
    auto *clock = cameraQueries[commandPass == 4] + (depthOnly ? 0 : 2);
    if (profiling) glQueryCounter(clock[0], GL_TIMESTAMP);
    if (depthOnly) {
      glDrawBuffer(GL_NONE);
    } else {
      gbuffer::drawTargets(true);
      if (prepass) {
        glDepthFunc(GL_EQUAL);
        glDepthMask(GL_FALSE);
      }
    }
    submit(depthOnly ? *coverage : *scene, depthOnly ? *cardCoverage : *cardScene,
           commandPass, hiz::viewProj(frame), depthOnly);
    if (profiling) glQueryCounter(clock[1], GL_TIMESTAMP);
  }

public:
  V3 woodlandClearCenter{};
  float woodlandClearRadius = 0.f;
  V3 riparianClearCenter{};
  float riparianClearRadius = 0.f;
  const canopy::Bindings &forestLight() const { return forest.bindings(); }
  uint64_t obstacleRevision() const { return nurseryRevision; }
  uint64_t editRevision() const { return nurseryEditRevision; }
  uint64_t treeStreamRevision() const { return nurseryTreeRevision; }
  bool drawing() const { return active; }
  bool usesPrepass() const { return prepass; }
  const std::array<std::array<float, 4>, 3> &windUniforms() const { return lastWind; }
  bool wakeActive() const { return wake.active(); }
  GLuint wakeTexture() const { return wake.texture(); }
  V3 wakeEast() const { return wake.east(); }
  V3 wakeNorth() const { return wake.north(); }
  std::array<float, 2> wakeEye() const { return wake.eye(); }
  float brushPhase() const { return wake.phase(); }
  void sculptVolumes(int cullCount, int macroCount = -1,
                     std::array<float, 4> cullBounds = {0.f, 0.f, 0.f, 0.f},
                     std::array<float, 4> macroBounds = {0.f, 0.f, 0.f, 0.f}) {
    voxelCount(*cull, cullCount, cullBounds);
    voxelCount(*macro, macroCount >= 0 ? macroCount : cullCount,
               macroCount >= 0 ? macroBounds : cullBounds);
  }
  Biosphere() {
    glCreateBuffers(1, &pollenBuffer);
    glNamedBufferData(pollenBuffer, 32 + 256 * 48, nullptr, GL_DYNAMIC_COPY);
    MeshBuilder mesh;
    templates = mesh.meshes;
    rootRadius = mesh.rootRadius;
    scatter->use();
    glUniform1fv(scatter->loc("rootRadius[0]"), mesh.rootRadius.size(),
                 mesh.rootRadius.data());
    auto spheres = mesh.plantBounds();
    auto heights = mesh.plantMaxY();
    for (Program *p : {cull.get(), rescue.get()}) {
      p->use();
      glUniform4fv(p->loc("plantBounds[0]"), GLsizei(2 * spheres.size()),
                   spheres[0].data());
    }
    cull->use();
    glUniform1fv(cull->loc("plantMaxY[0]"), GLsizei(heights.size()),
                 heights.data());
    if (std::getenv("OUTCROP_HIZ_STATS"))
      for (int k = 0; k < 20; ++k)
        std::fprintf(stderr,
                     "plant bound %d centre %.3f radius %.3f lean %.3f slope "
                     "%.3f roots %.3f %.3f %.3f\n",
                     k, spheres[k][0], spheres[k][1], spheres[k][2],
                     spheres[k][3], spheres[k][4], spheres[k][5],
                     spheres[k][6]);
    glCreateBuffers(8, buffers);
    glNamedBufferData(buffers[crownViews], sizeof(mesh.projections),
                      mesh.projections.data(), GL_STATIC_DRAW);
    glCreateVertexArrays(1, &vao);
    glNamedBufferData(buffers[verts],
                      mesh.vertices.size() * sizeof(FoliageVertex),
                      mesh.vertices.data(), GL_STATIC_DRAW);
    glNamedBufferData(buffers[elements], mesh.indices.size() * sizeof(GLuint),
                      mesh.indices.data(), GL_STATIC_DRAW);
    glVertexArrayElementBuffer(vao, buffers[elements]);
    glVertexArrayVertexBuffer(vao, 0, buffers[verts], 0, sizeof(FoliageVertex));
    for (GLuint i = 0; i < 4; ++i) {
      constexpr int sizes[] = {3, 3, 4, 3}, offsets[] = {0, 3, 6, 10};
      glEnableVertexArrayAttrib(vao, i);
      glVertexArrayAttribFormat(vao, i, sizes[i], GL_FLOAT, GL_FALSE,
                                offsets[i] * sizeof(float));
      glVertexArrayAttribBinding(vao, i, 0);
    }
    auto data = fs::path(WORLD_DATA_DIR);
    auto optionalTexture = [&](const char *name) -> GLuint {
      return fs::exists(data / name) ? ::texture(data / name) : 0;
    };
    scan = material_texture::pack(data / "rosette_leaves/rosette.ktx");
    bark = optionalTexture("forest_bark/albedo.png");
    barkNormal = optionalTexture("forest_bark/normal.png");
    barkRough = optionalTexture("forest_bark/roughness.png");
    mossyStone = ::texture(data / "root_vault_bank/mossy_rock.png");
    moss = optionalTexture("root_vault_bank/moss.png");
    grass = optionalTexture("withered_grass/albedo.png");
    litter = optionalTexture("forest_litter/albedo.png");
    outline = mesh.scans.coverage();
    bakeCrowns();
    if (profiling) {
      glGenQueries(std::size(queries), queries);
      glGenQueries(4, crownQueries);
      for (auto &phase : cameraQueries) glGenQueries(4, phase);
    }
    if (breakdown)
      glGenQueries(48, groupQueries);
  }
  Biosphere(const Biosphere &) = delete;
  ~Biosphere() {
    if (profiling)
      glDeleteQueries(std::size(queries), queries);
    for (auto &ring : windows)
      for (auto &w : ring)
        glDeleteBuffers(1, &w.nursery);
    glDeleteBuffers(1, &pollenBuffer);
    glDeleteTextures(2, farImages);
    glDeleteQueries(4, crownQueries);
    for (auto &phase : cameraQueries) glDeleteQueries(4, phase);
    if (breakdown)
      glDeleteQueries(48, groupQueries);
    glDeleteTextures(3, images);
    glDeleteTextures(1, &scan);
    const GLuint surfaces[]{outline, bark,  barkNormal, barkRough,
                            moss,    grass, litter};
    glDeleteTextures(7, surfaces);
    glDeleteTextures(1, &mossyStone);
    glDeleteBuffers(8, buffers);
    glDeleteVertexArrays(1, &vao);
  }
  // Dissolved gas escapes from fixed sediment pockets between holdfasts.
  // Rebuild roots only when entering another shelf cell.
  const std::vector<Axis> &bubbleSources(Axis eye,const Geography &ground) {
    Axis up=normalized(eye);
    double altitude=std::sqrt(inner(eye,eye))-radius;
    if(altitude>1. || altitude < -90.) {
      bubbleCell[0]=-1; seeps.clear();
      return seeps;
    }
    auto q=cubePoint(up.render());
    constexpr double spacing=24.;
    std::array<int,3> cell{q.face,int(std::floor(q.u*radius/spacing)),int(std::floor(q.v*radius/spacing))};
    if(cell==bubbleCell) return seeps;
    bubbleCell=cell; seeps.clear();
    // Gas also escapes through the fractured basalt at the surveyed arch:
    // at the foot of each pier and beside the polyp outcrops.
    Axis archUp=normalized(axis(reefChannel.radial));
    Axis gap=up-archUp;
    if(std::sqrt(inner(gap,gap))*radius<120.) {
      Axis side=normalized(wedge(axis(reefChannel.bearing),archUp)),ahead=wedge(archUp,side);
      constexpr std::array<std::array<double,2>,5> vents{{{-.9,14.2},{5.9,15.4},{-3.4,5.1},{6.7,11.2},{-6.2,16.6}}};
      for(auto v:vents) {
        Axis n=normalized(archUp+(side*v[0]+ahead*v[1])*(1./radius));
        float bed=ground.elevation(n);
        if(bed < -1.f && bed > -95.f) seeps.push_back(n*(radius+bed+.08));
      }
    }
    for(int z=cell[2]-1; z<=cell[2]+1; ++z) for(int x=cell[1]-1; x<=cell[1]+1; ++x) {
      uint32_t h=geology::hash(uint32_t(x)*73856093u^uint32_t(z)*19349663u^uint32_t(q.face));
      Axis n=cubeAxis(q.face,(x+.12+.76*(h&65535)/65535.)*spacing/radius,
                           (z+.12+.76*(h>>16)/65535.)*spacing/radius);
      float bed=ground.elevation(n);
      if(bed < -1.f && bed > -95.f) seeps.push_back(n*(radius+bed+.08));
    }
    return seeps;
  }
  float reachScale = 1.f;
  void setQuality(int q) noexcept {
    q = std::clamp(q, 0, 2);
    reachScale = (q == 0) ? 0.55f : (q == 1 ? 0.78f : 1.0f);
  }
  float effectiveReach(int k) const noexcept {
    const float base = rings[size_t(k)].reach;
    if (reachScale >= 0.999f)
      return base;
    const float treeScale = std::max(0.60f, reachScale);
    return base * ((k >= 1 && k <= 3) ? treeScale : reachScale);
  }
  void stepFaunaWake(Axis eye,double dt,const BrushBodies &bodies,bool cut) { wake.step(eye,dt,bodies,cut); }
  struct CasterPasses { unsigned sun, weather; };
  void prepare(const RenderFrame &frame, const ShadowBindings &lights,
               const SkyProbeBindings &sky, const Surface &surface,
               const BrushBodies &bodies = {}, double dt = 0, bool cut = false,
               const WaterBindings *waterField = nullptr,
               const std::function<CasterPasses()> &planCasters = {},
               const UnderstoryMask *clearings = nullptr,
               const hiz::Pyramid *pyramid = nullptr, int viewportHeight = 0,
               V3 fixtureClearCenter = {}, float fixtureClearRadius = 0.f) {
    surface.bindSeasons();
    stamps = 0;
    groupStamps = 0;
    predict = pyramid && pyramid->ready();
    focalPixels = farCrownsEnabled && pyramid && pyramid->enabled
                      ? viewportHeight / (2.f * std::tan(frame.fov * .5f))
                      : 0.f;
    double altitude = std::sqrt(inner(frame.eyeD, frame.eyeD)) - radius;
    active = altitude <= 1450. + 42. + rings[3].reach;
    mark();
    wake.step(frame.eyeD, dt, bodies, cut);
    if (!active) {
      lastWind = {};
      if (planCasters) planCasters();
      forest.suspend();
      mark();
      return;
    }
    const auto &terrain = surface.field().terrain;
    auto wave = [&](field::vec3 direction, float frequency, double speed) {
      V3 k{direction.x * frequency, direction.y * frequency,
           direction.z * frequency};
      return std::array<float, 4>{
          k.x, k.y, k.z,
          float(std::remainder(inner(frame.eyeD, axis(k)) - frame.time * speed,
                               2. * pi))};
    };
    std::array<std::array<float, 4>, 3> gust{
        wave(terrain.windMain, .135f, 1.06),
        wave(terrain.windCross, .074f, .23),
        std::array<float, 4>{
            float(std::remainder(frame.time * 2.8, 2. * pi)),
            float(std::remainder(frame.time * 14.1, 2. * pi)),
            .68f + 1.35f * sky.wetness + 1.05f * sky.dustIntensity, 0.f}};
    lastWind = gust;
    lastWind[2][3] = 1.f;
    glNamedBufferData(buffers[windBlock], sizeof(gust), gust.data(),
                      GL_STREAM_DRAW);
    glBindBufferBase(GL_UNIFORM_BUFFER, 1, buffers[windBlock]);
    std::array<unsigned, meshCount> capacity{};
    unsigned total = 0;
    bool bound = false;
    auto changes = consumeGenesisChanges(surface.field(), changeCursor);
    auto stoneChanges = changedSkirts(changes, surface);
    for (int k = 0; k < int(rings.size()); ++k)
      for (int f = 0; f < 6; ++f) {
        auto &w = windows[k][f];
        bool trees = k >= 1 && k <= 3;
        if (trees && !templates[0].count)
          continue;
        const auto &ring = rings[k];
        const float ringReach = effectiveReach(k);
        const Rect previous = w.rect;
        w.rect = cap(frame.eyeD, f, ring.cells, ringReach + 4.);
        if ((previous.area() || w.rect.area()) &&
            (w.rect.x != previous.x || w.rect.y != previous.y ||
             w.rect.w != previous.w || w.rect.h != previous.h)) {
          ++nurseryRevision;
          if (k <= 3)
            ++nurseryTreeRevision;
        }
        if (!w.rect.area()) {
          // The near carpet's parent disk follows the camera to its new face.
          // Reconstruct the carpet when it next streams onto this face.
          if (k >= 4 && previous.area())
            w.old = {};
          continue;
        }
        int side = 1;
        while (side < std::max(w.rect.w, w.rect.h))
          side *= 2;
        if (side > w.side) {
          if (!w.nursery)
            glCreateBuffers(1, &w.nursery);
          glNamedBufferData(w.nursery, GLsizeiptr(side) * side * 48, nullptr,
                            GL_DYNAMIC_COPY);
          w.side = side;
          w.old = {};
        }
        plant(w, f, k, surface, frame.eyeD, bound,
              consumeGenesisChanges(surface.field(), w.changeCursor),
              stoneChanges);
        w.offset = total;
        total += w.rect.area();
        // Per-bin upper bounds count even dead cells. A dense biome or a flight
        // across two face seams cannot overflow an atomic append.
        if (trees) {
          for (int lod = 0; lod < 4; ++lod) {
            constexpr int bounds[]{44, 96, 1220};
            unsigned n =
                lod == 3
                    ? unsigned(w.rect.area())
                    : unsigned(
                          cap(frame.eyeD, f, ring.cells, bounds[lod]).area());
            for (int kind = 0; kind < 3; ++kind)
              capacity[kind * 4 + lod] += n;
          }
        } else {
          auto near = k == 5 ? w.rect.area()
                             : cap(frame.eyeD, f, ring.cells, 45).area();
          // Reserve both mesh LODs for each species that can settle in this cohort.
          auto reserveSpecies = [&](int species) {
            int kind = species - 3;
            capacity[12 + kind] += near;
            capacity[12 + groundKinds + kind] += w.rect.area();
          };
          if (k == 0)
            for (int species : {18, 19, 20, 21, 23, 24, 26, 27})
              reserveSpecies(species);
          if (k == 4)
            for (int species : {17, 19, 20, 21, 22, 23, 28})
              reserveSpecies(species);
          if (k == 5) {
            reserveSpecies(25);
            reserveSpecies(29);
          }
          for (int kind = k == 0   ? 0
                          : k == 4 ? 4
                                   : 9;
               kind < (k == 0   ? 5
                       : k == 4 ? 9
                                : 14);
               ++kind) {
            capacity[12 + kind] += near;
            capacity[12 + groundKinds + kind] += w.rect.area();
          }
        }
      }
    if (bound)
      glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    auto visitNurseries = [&](int level, Axis middle, double reach, auto visit) {
      // Coarser levels use the cohorts resident over their full footprint.
      for (int ring = std::max(1, level); ring <= 3; ++ring)
        for (int face = 0; face < 6; ++face) {
          const auto &w = windows[ring][face];
          if (!w.rect.area()) continue;
          Rect a = cap(middle, face, rings[ring].cells, reach);
          int x = std::max(a.x,w.rect.x), y = std::max(a.y,w.rect.y);
          Rect overlap{x,y,std::min(a.x+a.w,w.rect.x+w.rect.w)-x,
                           std::min(a.y+a.h,w.rect.y+w.rect.h)-y};
          if (overlap.w > 0 && overlap.h > 0)
            visit(w.nursery, w.side - 1, overlap, ring, face);
        }
    };
    forest.update(frame, sky, surface, visitNurseries, fixtureClearCenter,
                  fixtureClearRadius, changes);
    unsigned slots = 0;
    std::array<Command, meshCount * passCount> list;
    for (int pass = 0; pass < passCount; ++pass) {
      for (int mesh = 0; mesh < meshCount; ++mesh) {
        // Mirrored by appendPlant in the cull shader.
        int slot = mesh >= 12      ? mesh
                   : mesh % 4 == 3 ? mesh / 4
                                   : 3 + 3 * (mesh % 4) + mesh / 4;
        auto &draw = list[pass * meshCount + slot];
        bool far = mesh >= farCrownBin;
        int source = far ? 4 * (mesh - farCrownBin) + 3 : mesh;
        draw = templates[source];
        // A shadow takes one crown card. It samples every slab itself.
        if (far || (pass > 0 && pass < 4 && slot < 3))
          draw.count /= impostor::slices;
        draw.firstInstance = slots;
        bool color = pass == 0 || pass == 4;
        if ((pass != 4 || predict) &&
            (!far || (color && focalPixels > 0)))
          slots += capacity[source];
      }
    }
    grow(buffers[instances], instanceCapacity, total, 128);
    grow(buffers[references], referenceCapacity, slots, 8);
    glNamedBufferData(buffers[commands], sizeof(list), list.data(),
                      GL_STREAM_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, buffers[commands]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, buffers[instances]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, buffers[references]);
    // Trees and resting flora can defer. Reserve one index per candidate.
    rescueList.reset(predict ? total : 0);
    cull->use();
    cull->set("hizValid", 0);
    if (pyramid)
      pyramid->bind(*cull, frame);
    surface.bindSeasons(26);
    cull->set("focalPixels", focalPixels);
    cull->set("countStats", int(pyramid && pyramid->stats));
    bool ocean = waterField && waterField->live && waterField->coastalStage;
    cull->set("marineGrid", int(ocean));
    cull->set("marineWind", surfaceWind(unit(frame.eye),frame.time));
    cull->set("marinePhase", float(std::remainder(frame.time * .73, 2. * pi)));
    if (ocean) {
      const auto &w = *waterField;
      cull->set("marineEast", w.east);
      cull->set("marineNorth", w.north);
      cull->set("marineEye", w.eye);
      cull->set("marineExtent", 2 * w.halfExtent);
      cull->set("marineAxis", w.anchorX, w.anchorZ, w.cell, w.side);
      glBindTextureUnit(27, w.coastalStage);
      glBindTextureUnit(28, w.coastalMotion);
      glBindTextureUnit(29, w.surface);
    }
    cull->set("hasClearings", int(clearings && clearings->texture));
    cull->set("clearEveryKind", int(clearings && clearings->everyKind));
    cull->set("fixtureClear", fixtureClearCenter.x, fixtureClearCenter.y,
              fixtureClearCenter.z, fixtureClearRadius);
    cull->set("woodlandClear", woodlandClearCenter.x, woodlandClearCenter.y,
              woodlandClearCenter.z, woodlandClearRadius);
    cull->set("riparianClear", riparianClearCenter.x, riparianClearCenter.y,
              riparianClearCenter.z, riparianClearRadius);
    if (clearings && clearings->texture) {
      glBindTextureUnit(10, clearings->texture);
      cull->set("grovePoolRel", (junglePoolAxis() * radius - frame.eyeD).render());
      cull->set("clearingCenter", (clearings->center - frame.eyeD).render());
      cull->set("clearingEast", clearings->east);
      cull->set("clearingNorth", clearings->north);
    }
    cull->set("hasWake", int(wake.active()));
    wake.bind(*cull);
    glBindTextureUnit(0, wake.texture());
    if (wake.active()) {
      const GLuint command[]{60, 0, 0, 0, 0};
      glNamedBufferSubData(pollenBuffer, 0, sizeof(command), command);
    }
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, pollenBuffer);
    glUniform3d(cull->loc("eye"), frame.eyeD.x, frame.eyeD.y, frame.eyeD.z);
    cull->set("ahead", frame.forward);
    cull->set("upDir", frame.up);
    cull->set("rightDir", frame.right);
    float tanY = std::tan(frame.fov * .5f);
    cull->set("tangent", tanY * frame.aspect, tanY);
    // Nursery residency for this frame is now known. The sun and overhead
    // passes share bins, but only requested layers need references.
    CasterPasses passes = planCasters ? planCasters() : CasterPasses{lights.valid ? 3u : 0u, 0};
    cull->set("sunLayers", int(passes.sun));
    cull->set("weatherLayers", int(passes.weather));
    cull->set("monsoonAxis", jungleRegion());
    cull->set("shadowTexel",
              V3{lights.splits[0], lights.splits[1], lights.splits[2]} *
                  (2.f / (1.6f * float(std::max(1, lights.mapSize)))));
    glUniformMatrix4fv(cull->loc("lightVP"), 3, GL_FALSE,
                       lights.lightVP[0].e.data());
    for (int k = 0; k < int(rings.size()); ++k)
      for (int f = 0; f < 6; ++f) {
        auto &w = windows[k][f];
        if (!w.rect.area())
          continue;
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, w.nursery);
        cull->set("face", f);
        cull->set("ring", k);
        cull->set("wrapMask", w.side - 1);
        cull->set("reach", effectiveReach(k));
        cull->set("plantOffset", int(w.offset));
        glUniform2i(cull->loc("firstCell"), w.rect.x, w.rect.y);
        glUniform2i(cull->loc("gridSize"), w.rect.w, w.rect.h);
        glDispatchCompute((w.rect.w + 7) / 8, (w.rect.h + 7) / 8, 1);
      }
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_COMMAND_BARRIER_BIT |
                    GL_BUFFER_UPDATE_BARRIER_BIT);
    mark();
  }
  void drawCasters(const RenderFrame &frame, int cascade, const Matrix &lightVP,
                   bool overhead = false) {
    if (!active)
      return;
    mark();
    V3 casterLight = overhead ? unit(frame.eye) : frame.sun;
    shadow->use();
    shadow->set("lightDir", casterLight);
    cardShadow->use();
    cardShadow->set("lightDir", casterLight);
    submit(*shadow, *cardShadow, cascade + 1, lightVP);
    mark();
  }
  void drawDepthPrepass(const RenderFrame &frame, const Surface &surface) {
    if (!active || !prepass)
      return;
    mark();
    surface.bindSeasons();
    rescued = false;
    glProgramUniform1i(coverage->id, coverage->loc("hasScan"), scan != 0);
    glBindTextureUnit(1, images[1]);
    glBindTextureUnit(2, scan);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(sceneDepthFunc(frame));
    glDepthMask(GL_TRUE);
    glDisable(GL_CULL_FACE);
    glDisable(GL_BLEND);
    cameraDraw(frame, 0, true);
  }
  void drawMacroAndShade(const RenderFrame &frame, const SurfaceLighting &light,
                         GLuint depth, const Surface &surface) {
    surface.bindSeasons();
    gbuffer::drawTargets(false);
    drawMacro(frame, light.shadows, depth, surface.provinceTexture(),
              surface.tiles().forestWaterways(), surface.surveyElevation());
    if (active && prepass) {
      if (focalPixels > 0) {
        farScene->use();
        light.apply(*farScene, 9);
      }
      cardScene->use();
      light.apply(*cardScene, 9);
      scene->use();
      light.apply(*scene, 9);
      scene->set("hasBark", int(bark && barkNormal && barkRough));
      scene->set("hasMoss", int(moss != 0));
      scene->set("hasGrass", int(grass != 0));
      // The foliage material owns units 15 and 16 for moss and brush wake.
      for (Program *p : {scene.get(), cardScene.get()}) {
        p->use();
        p->set("waterSurface", 29);
        p->set("waterShape", 18);
      }
      scene->use();
      if (light.water && light.water->live) {
        glBindTextureUnit(29, light.water->surface);
        glBindTextureUnit(18, light.water->shape);
      }
      glBindTextureUnit(14, surface.groundMaterials());
      glBindTextureUnit(15, mossyStone);
      glBindTextureUnit(4, barkNormal);
      glBindTextureUnit(5, barkRough);
      glBindTextureUnit(6, moss);
      glBindTextureUnit(7, grass);
      glBindTextureUnit(3, bark);
      scene->set("hasScan", int(scan != 0));
      scene->set("marineClock", float(std::fmod(frame.time, 1000.)));
      glBindTextureUnit(1, images[1]);
      glBindTextureUnit(2, scan);
      glEnable(GL_DEPTH_TEST);
      glDisable(GL_CULL_FACE);
      glDisable(GL_BLEND);
      shadeOpaque(frame);
    }
  }
  void drawOpaque(const RenderFrame &frame, const SurfaceLighting &light,
                  GLuint depth, const Surface &surface) {
    mark();
    surface.bindSeasons();
    rescued = false;
    gbuffer::drawTargets(false);
    drawMacro(frame, light.shadows, depth, surface.provinceTexture(),
              surface.tiles().forestWaterways(), surface.surveyElevation());
    if (active) {
      if (focalPixels > 0) {
        farScene->use();
        light.apply(*farScene, 9);
      }
      cardScene->use();
      light.apply(*cardScene, 9);
      scene->use();
      light.apply(*scene, 9);
      scene->set("hasBark", int(bark && barkNormal && barkRough));
      scene->set("hasMoss", int(moss != 0));
      scene->set("hasGrass", int(grass != 0));
      // The foliage material owns units 15 and 16 for moss and brush wake.
      for (Program *p : {scene.get(), cardScene.get()}) {
        p->use();
        p->set("waterSurface", 29);
        p->set("waterShape", 18);
      }
      scene->use();
      if (light.water && light.water->live) {
        glBindTextureUnit(29, light.water->surface);
        glBindTextureUnit(18, light.water->shape);
      }
      glBindTextureUnit(14, surface.groundMaterials());
      glBindTextureUnit(15, mossyStone);
      glBindTextureUnit(4, barkNormal);
      glBindTextureUnit(5, barkRough);
      glBindTextureUnit(6, moss);
      glBindTextureUnit(7, grass);
      glBindTextureUnit(3, bark);
      if (prepass) glProgramUniform1i(coverage->id, coverage->loc("hasScan"), scan != 0);
      scene->set("hasScan", int(scan != 0));
      scene->set("marineClock", float(std::fmod(frame.time, 1000.)));
      glBindTextureUnit(1, images[1]);
      glBindTextureUnit(2, scan);
      glEnable(GL_DEPTH_TEST);
      glDepthFunc(sceneDepthFunc(frame));
      glDepthMask(GL_TRUE);
      glDisable(GL_CULL_FACE);
      glDisable(GL_BLEND);
      cameraDraw(frame, 0, prepass);
    }
  }
  void drawRescued(const RenderFrame &frame, const hiz::Pyramid &pyramid, const Surface &surface) {
    if (!active || !predict)
      return;
    groupMark(4);
    rescue->use();
    pyramid.bind(*rescue, frame);
    rescue->set("ahead", frame.forward);
    rescue->set("focalPixels", focalPixels);
    rescue->set("countStats", int(pyramid.stats));
    rescue->set("wakeMargin", wake.active() ? .6f : 0.f);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, buffers[commands]);
    rescueList.dispatch();
    groupMark(4);
    surface.bindSeasons(); // rescue samples its Hi-Z pyramid on unit 30
    cameraDraw(frame, 4, prepass);
    rescued = true;
  }
  void shadeOpaque(const RenderFrame &frame) {
    if (active && prepass) {
      // Final depth includes both disjoint command lists before either is shaded.
      cameraDraw(frame, 0, false);
      if (rescued) cameraDraw(frame, 4, false);
      glDepthFunc(sceneDepthFunc(frame));
      glDepthMask(GL_TRUE);
    }
    gbuffer::drawTargets(false);
  }
  void finish(const RenderFrame &frame, const SurfaceLighting &light,
              GLuint depth, const hiz::Pyramid &pyramid) {
    gbuffer::drawTargets(false);
    if (active) {
      if (wake.active()) {
        pollen->use();
        pollen->set("vp", hiz::viewProj(frame));
        pollen->set("right", frame.right);
        pollen->set("up", frame.up);
        pollen->set("sun", frame.sun);
        pollen->set("monsoon", geology::ease(.998f, .9997f, dot(unit(frame.eye), jungleRegion())));
        Shadows::bind(*pollen, light.shadows, frame.eyeD, 9);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, pollenBuffer);
        glDepthMask(GL_FALSE);
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE);
        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, pollenBuffer);
        glDrawArraysIndirect(GL_TRIANGLES, nullptr);
        glDisable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ZERO);
        glDepthMask(GL_TRUE);
      }
      drawMist(frame, light.shadows, depth);
    }
    mark();
    if (active && pyramid.stats) {
      uint64_t triangles = 0;
      // Instances and triangles by group: cards, tree LOD 0-2, near and far
      // ground flora, far crowns.
      uint64_t groupInstances[7]{}, groupTriangles[7]{};
      for (int pass : {0, 4}) {
        std::array<Command, meshCount> draws;
        glGetNamedBufferSubData(buffers[commands], pass * sizeof(draws),
                                sizeof(draws), draws.data());
        for (int bin = 0; bin < meshCount; ++bin) {
          uint64_t n = draws[bin].instances, t = n * (draws[bin].count / 3);
          if (bin < 12 || bin >= farCrownBin)
            triangles += t;
          int group = bin < 3                     ? 0
                      : bin < 12                  ? 1 + (bin - 3) / 3
                      : bin < 12 + groundKinds    ? 4
                      : bin < farCrownBin         ? 5
                                                  : 6;
          groupInstances[group] += n;
          groupTriangles[group] += t;
        }
      }
      std::fprintf(stderr, "foliage bins");
      for (int g = 0; g < 7; ++g)
        std::fprintf(stderr, " %llu/%llu",
                     static_cast<unsigned long long>(groupInstances[g]),
                     static_cast<unsigned long long>(groupTriangles[g]));
      std::fprintf(stderr, "\n");
      auto counts = rescueList.counts();
      std::fprintf(stderr,
                   "Hi-Z culled %u rescued %u LOD3b %u build %.4f ms visible "
                   "%u tree triangles %llu ground culled %u of %u\n",
                   counts.culled - counts.culledGround, counts.rescued,
                   counts.farCrowns,
                   pyramid.enabled ? pyramid.milliseconds() : 0.,
                   counts.visibleTrees,
                   static_cast<unsigned long long>(triangles),
                   counts.culledGround, counts.visibleGround);
    }
    if (breakdown && groupStamps) {
      double t[6]{};
      for (unsigned i = 0; i + 1 < groupStamps; i += 2) {
        GLuint64 a, b;
        glGetQueryObjectui64v(groupQueries[i], GL_QUERY_RESULT, &a);
        glGetQueryObjectui64v(groupQueries[i + 1], GL_QUERY_RESULT, &b);
        t[groupSlots[i / 2]] += (b - a) * 1.e-6;
      }
      std::fprintf(stderr,
                   "foliage groups trees %.4f ground %.4f cards %.4f far "
                   "%.4f rescue %.4f\n",
                   t[0], t[1], t[2], t[3], t[4]);
    }
    if (profiling) {
      forest.report();
      GLuint64 times[sizeof(queries) / sizeof(queries[0])]{};
      for (unsigned i = 0; i < stamps; ++i)
        glGetQueryObjectui64v(queries[i], GL_QUERY_RESULT, &times[i]);
      double sum = 0, casters = 0;
      for (unsigned i = 0; i < stamps; i += 2) {
        double ms = (times[i + 1] - times[i]) * 1.e-6;
        sum += ms;
        if (i && i + 2 < stamps)
          casters += ms;
      }
      if (active) {
        double depthMs = 0., colorMs = 0.;
        for (int phase = 0; phase < (rescued ? 2 : 1); ++phase) {
          for (int pass = prepass ? 0 : 1; pass < 2; ++pass) {
            GLuint64 a, b;
            glGetQueryObjectui64v(cameraQueries[phase][2*pass], GL_QUERY_RESULT, &a);
            glGetQueryObjectui64v(cameraQueries[phase][2*pass+1], GL_QUERY_RESULT, &b);
            (pass ? colorMs : depthMs) += (b-a)*1.e-6;
          }
        }
        std::fprintf(stderr, "foliage camera GPU ms depth %.4f color %.4f\n", depthMs, colorMs);
      }
      double crowns = 0;
      for (int i = 0; active && i < (predict ? 4 : 2); i += 2) {
        GLuint64 a, b;
        glGetQueryObjectui64v(crownQueries[i], GL_QUERY_RESULT, &a);
        glGetQueryObjectui64v(crownQueries[i + 1], GL_QUERY_RESULT, &b);
        crowns += (b - a) * 1.e-6;
      }
      std::fprintf(stderr,
                   "biosphere GPU %.3f ms, scatter/cull %.3f, casters %.3f, "
                   "scene %.3f, crown cards %.4f\n",
                   sum, (times[1] - times[0]) * 1.e-6, casters,
                   (times[stamps - 1] - times[stamps - 2]) * 1.e-6, crowns);
    }
  }
};

// The capture harness can visit these by name. F7-F9 use the same poses.
constexpr std::array<Destination, 7> proofViews{
    {{"jungle-canopy", "Monsoon canopy"},
     {"jungle-floor", "Monsoon forest floor"},
     {"brackwater-forest", "Brackwater forest"},
     {"riparian-estuary", "Brackwater forest"},
     {"riparian-delta-wild", "Planetary river delta"},
     {"coast-wild-strand", "Wild rocky coastline"},
     {"jungle-backlit", "Monsoon canopy from below"}}};
inline const char *placeProof(FlightFrame &camera, const Surface &surface,
                              const std::string &shot) {
  auto pose = std::find_if(proofViews.begin(), proofViews.end(),
                           [&](const auto &s) { return shot == s.shot; });
  if (pose == proofViews.end())
    return nullptr;
  V3 dir = jungleRegion(), east = unit(cross({0, 0, 1}, dir)),
     north = cross(dir, east);
  if (shot == "brackwater-forest" || shot == "riparian-estuary") {
    dir = patchDirection(3600, -1300);
    camera.place(dir, surface.ground(dir) + 3.3, {0, 0, 1}, -.015);
    camera.look(1.15, 0);
  } else if (shot == "riparian-delta-wild") {
    // Non-hero planetary river delta (~290 km from Brackwater showcase).
    Axis anchor = normalized(Axis{0.701607, 0.695508, -0.154971});
    auto rs = riparian_scatter::collectRegion(surface.field(), anchor);
    // Pick a wading mangrove sitting right on an open tidal channel edge.
    Axis focus = anchor, bestEye = anchor;
    double bestScore = -1e9;
    for (const auto &p : rs.placements) {
      if (p.kind != riparian_scatter::PlacementKind::MangroveHeroA &&
          p.kind != riparian_scatter::PlacementKind::MangroveHeroB)
        continue;
      if (p.relElev > 0.15f || p.relElev < -0.75f)
        continue;
      Axis ref = std::abs(p.dir.y) < 0.9 ? Axis{0, 1, 0} : Axis{1, 0, 0};
      Axis e = normalized(wedge(p.dir, ref)), n = wedge(p.dir, e);
      for (int i = 0; i < 16; ++i) {
        double a = double(i) * (2. * pi / 16.);
        Axis cand = normalized(p.dir + (e * std::cos(a) + n * std::sin(a)) * (16.5 / double(radius)));
        Axis waterProbe = normalized(p.dir - (e * std::cos(a) + n * std::sin(a)) * (24.0 / double(radius)));
        Axis midProbe = normalized(p.dir + (e * std::cos(a) + n * std::sin(a)) * (8.0 / double(radius)));
        float hCand = surface.field().elevation(cand);
        float hWater = surface.field().elevation(waterProbe);
        float hMid = surface.field().elevation(midProbe);
        if (hCand < -0.05f || hCand > 1.8f || hWater > -0.35f)
          continue;
        double sc = -double(hWater) * 4.0 - double(std::abs(hMid)) * 1.5 -
                    0.015 * riparian_scatter::arcMetres(p.dir, anchor) -
                    2.5 * double(std::abs(p.relElev + 0.30f));
        if (sc > bestScore) {
          bestScore = sc;
          focus = p.dir;
          bestEye = cand;
        }
      }
    }
    V3 toFocus = (focus - bestEye).render();
    V3 up = bestEye.render();
    V3 bearing = unit(toFocus - up * dot(toFocus, up));
    double eyeAlt = std::max(0.35, double(surface.ground(up))) + 2.85;
    camera.place(up, eyeAlt, bearing, -0.11f);
  } else if (shot == "coast-wild-strand") {
    // Non-hero northern-hemisphere wild rocky coastline (~390 km from hero coast).
    Axis anchor = normalized(Axis{0.612145, 0.552722, 0.565488});
    auto rs = riparian_scatter::collectRegion(surface.field(), anchor);
    // Find a shoreline fractured basalt rockpool shelf paired with an offshore sea stack!
    Axis poolDir = anchor, stackDir{};
    double poolAlt = 0.5;
    bool foundPair = false;
    double bestPair = -1e9;
    for (const auto &pool : rs.pools) {
      float poolGround = surface.field().elevation(pool.centerDir);
      for (const auto &st : rs.placements) {
        if (st.kind != riparian_scatter::PlacementKind::SeaStackPinnacle)
          continue;
        double dist = riparian_scatter::arcMetres(pool.centerDir, st.dir);
        if (dist < 100. || dist > 560.)
          continue;
        // Prefer pools right on the active surf bench (~0.1..0.5 m) with a close sea stack!
        double sc = -std::abs(dist - 210.) - 180. * std::abs(double(poolGround) - 0.25) -
                    0.25 * riparian_scatter::arcMetres(pool.centerDir, anchor);
        if (sc > bestPair) {
          bestPair = sc;
          poolDir = pool.centerDir;
          poolAlt = pool.waterAlt;
          stackDir = st.dir;
          foundPair = true;
        }
      }
    }
    if (foundPair) {
      V3 toStack = (stackDir - poolDir).render();
      V3 upP = poolDir.render();
      V3 seaDir = unit(toStack - upP * dot(toStack, upP));
      // Step 5.6 m landward behind the rockpool shelf so the glassy anemone
      // tidepool fills the lower foreground and the chalk-banded sea stack rises
      // cleanly across the turquoise surf ahead!
      Axis eyeDir = normalized(poolDir - axis(seaDir) * (5.2 / double(radius)));
      V3 upE = eyeDir.render();
      V3 bearing = unit(seaDir - upE * dot(seaDir, upE));
      double eyeAlt = std::max(double(surface.ground(upE)) + 1.4, poolAlt + 2.05);
      camera.place(upE, eyeAlt, bearing, -0.22f);
    } else {
      V3 up = anchor.render();
      V3 e = unit(cross({0, 0, 1}, up));
      camera.place(up, std::max(0.0, double(surface.ground(up))) + 3.5, e, -0.18f);
    }
  } else {
    bool backlit = shot == "jungle-backlit";
    bool floor = shot == "jungle-floor" || backlit;
    dir = unit(dir + east * ((floor ? 260.f : 1300.f) / radius) +
               north * ((floor ? 4800.f : 2400.f) / radius));
    if (backlit) {
      V3 light = sunDirection(0.);
      camera.place(dir, surface.ground(dir) + 1.9, light,
                   std::asin(dot(dir, light)) + .13);
    } else {
      camera.place(dir, surface.ground(dir) + (floor ? 2.7 : 53.), {0, 0, 1},
                   floor ? .13 : -.23);
      camera.look(floor ? 1.174 : .356, 0);
    }
  }
  return pose->name;
}
} // namespace planet::flora
