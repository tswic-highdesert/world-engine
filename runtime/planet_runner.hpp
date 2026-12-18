#pragma once
// The Cliff Runner at large on the planet.
//
// The animal's own engine (flight_locomotion.hpp, flight_aero.hpp) works in
// single-precision metres over a floor with +Y up. Here that floor is a chart
// laid on the sphere at an anchor: x and z are distances along the ground east
// and south of the anchor, measured along great circles, and y is altitude
// above a datum the anchor carries. On the chart gravity is straight down, the
// sea is level, and within two kilometres of the anchor distances are true to
// a part in a million. When the animal strays 1.5 km the anchor moves under
// it. The local axes are carried along the great circle without turning, so
// every position shifts by one offset and no velocity, heading or paw hold
// changes. Nothing here depends on longitude, so the poles are ordinary
// ground.
#include "asset_paths.hpp"
#include "cliff_flight.hpp"
#include "planet_chart.hpp"
#include "planet_ecosystem.hpp"
#include "planet_flight_feel.hpp"
#include "planet_tide_gate.hpp"
#include "planet_voxels.hpp"
#include "tree_bundle.hpp"
#include "world_caves.hpp"
#include <functional>
#include <memory>
#include <unordered_map>

namespace planet {

// The ground as the planet draws it, in double precision.
//
// Navigation asks Surface::floorAt with a float direction, which steps every
// four centimetres, and receives the analytic field, which crosses a cliff in
// no distance at all. An animal sixteen centimetres tall has to stand on the
// mesh its paws are seen against: the finest tile the renderer bakes round a
// nearby eye, with its own vertices and its two triangles to a cell. The
// surveyed watershed, the Tide Gate and the galleries answer from the same
// sources as their meshes.
class RunnerGround {
  // These follow Surface::select, TileCache and globeVertexBody.
  static constexpr int samples = 128, cells = 48, deepest = 16;
  static constexpr float finest = 32; // metres across the smallest tile in view
  static constexpr double surveyHalf = 15360;
  const watershed::Terrain &survey;
  std::optional<Geography> ownedGeography;
  const Geography &geography;
  mutable uint64_t vertexRevision = 0;
  TideGate gate{geography.noise};
  mutable std::unordered_map<uint64_t, float> vertices;

  struct FacePoint64 {
    int face;
    double u, v;
  };
  static FacePoint64 facePoint(Axis d) {
    double x = std::abs(d.x), y = std::abs(d.y), z = std::abs(d.z);
    if (x >= y && x >= z)
      return d.x > 0 ? FacePoint64{0, -d.z / x, -d.y / x}
                     : FacePoint64{1, d.z / x, -d.y / x};
    if (y >= z)
      return d.y > 0 ? FacePoint64{2, d.x / y, d.z / y}
                     : FacePoint64{3, d.x / y, -d.z / y};
    return d.z > 0 ? FacePoint64{4, d.x / z, -d.y / z}
                   : FacePoint64{5, -d.x / z, -d.y / z};
  }
  struct Leaf {
    int face, level;
    double u, v, span;
    float texel;
    uint32_t ix, iy;
  };
  // The quadtree node a nearby eye draws at this place.
  static Leaf leafAt(const FacePoint64 &q) {
    for (int level = 0;; ++level) {
      double span = std::ldexp(2., -level), last = std::ldexp(1., level) - 1;
      double ix = std::clamp(std::floor((q.u + 1) / span), 0., last),
             iy = std::clamp(std::floor((q.v + 1) / span), 0., last);
      double u = ix * span - 1, v = iy * span - 1, uc = u + span * .5,
             vc = v + span * .5;
      float texel = float(span * radius / (samples - 1) *
                          std::pow(1 + uc * uc + vc * vc, -.75));
      if (!(texel * (samples - 1) > finest) || level == deepest)
        return {q.face, level, u, v, span, texel, uint32_t(ix), uint32_t(iy)};
    }
  }
  // A baked tile, read the way the vertex shader reads it.
  double baked(const Leaf &l, double s, double t) const {
    double x = std::clamp(s, 0., 1.) * (samples - 1),
           y = std::clamp(t, 0., 1.) * (samples - 1);
    int i = std::min(int(x), samples - 2), j = std::min(int(y), samples - 2);
    double fx = x - i, fy = y - j;
    auto at = [&](int a, int b) {
      return double(
          geography.elevation(cubeAxis(l.face, l.u + l.span * a / (samples - 1.),
                                       l.v + l.span * b / (samples - 1.)),
                              l.texel));
    };
    return (at(i, j) * (1 - fx) + at(i + 1, j) * fx) * (1 - fy) +
           (at(i, j + 1) * (1 - fx) + at(i + 1, j + 1) * fx) * fy;
  }
  // Bed height of one mesh vertex: nine weighted reads, along the edge alone
  // on a tile edge.
  float vertexBed(const Leaf &l, int i, int j) const {
    uint64_t key = uint64_t(l.face) << 61 | uint64_t(l.level) << 56 |
                   uint64_t(l.ix * cells + i) << 28 |
                   uint64_t(l.iy * cells + j);
    if (auto it = vertices.find(key); it != vertices.end())
      return it->second;
    if (vertices.size() > 400000)
      vertices.clear();
    double s = double(i) / cells, t = double(j) / cells;
    double rs = i > 0 && i < cells ? .75 / cells : 0.,
           rt = j > 0 && j < cells ? .75 / cells : 0., sum = 0;
    for (int b = -1; b <= 1; ++b)
      for (int a = -1; a <= 1; ++a)
        sum += (2 - std::abs(a)) * (2 - std::abs(b)) *
               baked(l, s + a * rs, t + b * rt);
    return vertices[key] = float(sum / 16);
  }
public:
  // The drawn mesh at one direction: its own height, and the bed where the
  // sea covers it.
  void mesh(Axis d, double &drawn, double &bed) const {
    if (vertexRevision != geography.outpostChanges().revision) {
      vertices.clear();
      vertexRevision = geography.outpostChanges().revision;
    }
    FacePoint64 q = facePoint(d);
    Leaf l = leafAt(q);
    double s = std::clamp((q.u - l.u) / l.span, 0., 1.) * cells,
           t = std::clamp((q.v - l.v) / l.span, 0., 1.) * cells;
    int i = std::min(int(s), cells - 1), j = std::min(int(t), cells - 1);
    double fx = s - i, fy = t - j, low[4], top[4];
    for (int k = 0; k < 4; ++k) {
      int a = i + (k & 1), b = j + (k >> 1);
      low[k] = vertexBed(l, a, b);
      if (q.face == 2) {
        // The globe steps down under the rim of the surveyed watershed.
        double edge = std::max(std::abs(l.u + l.span * a / cells),
                               std::abs(l.v + l.span * b / cells)) *
                      radius;
        low[k] -= 8 * (1 - easeStep(surveyHalf, surveyHalf + 60, edge));
      }
      top[k] = std::max(0., low[k]);
    }
    // Diagonals alternate from cell to cell, as Surface::grid lays them.
    auto plane = [&](const double *h) {
      if ((i + j) & 1)
        return fx + fy < 1
                   ? h[0] + (h[1] - h[0]) * fx + (h[2] - h[0]) * fy
                   : h[3] + (h[2] - h[3]) * (1 - fx) + (h[1] - h[3]) * (1 - fy);
      return fx > fy ? h[0] + (h[1] - h[0]) * fx + (h[3] - h[1]) * fy
                     : h[0] + (h[3] - h[2]) * fx + (h[2] - h[0]) * fy;
    };
    drawn = plane(top);
    bed = plane(low);
  }
private:
  bool surveyed(Axis d, double &x, double &z) const {
    if (d.y < .998)
      return false;
    x = radius * d.x / d.y;
    z = radius * d.z / d.y;
    return std::max(std::abs(x), std::abs(z)) < surveyHalf;
  }
  // Floor and roof of a gallery around a point inside it.
  static bool gallery(double x, double z, double reference, GroundColumn &c) {
    V3 p{float(x), float(reference), float(z)};
    for (const auto &cave : watershed::caves) {
      if (!cave.contains(p))
        continue;
      auto wall = [&](float toward) {
        float open = p.y, shut = p.y;
        do {
          open = shut;
          shut += toward;
        } while (cave.contains({p.x, shut, p.z}) && std::abs(shut - p.y) < 200);
        for (int k = 0; k < 14; ++k) {
          float mid = .5f * (open + shut);
          (cave.contains({p.x, mid, p.z}) ? open : shut) = mid;
        }
        return double(open);
      };
      c.solid = wall(-1);
      c.ceiling = wall(1);
      c.water = -1e9;
      return true;
    }
    return false;
  }

public:
  explicit RunnerGround(const watershed::Terrain &land)
      : survey(land), ownedGeography(std::in_place, land), geography(*ownedGeography) {}
  RunnerGround(const watershed::Terrain &land, const Geography &shared)
      : survey(land), geography(shared) {}

  // `reference` picks the storey where rock lies over air: below the middle
  // of the Tide Gate's sheet the column is the estuary under its soffit, and
  // inside a gallery it is the gallery.
  GroundColumn column(Axis d, double reference, double coastalLevel = 0.) const {
    GroundColumn c;
    double x, z;
    if (surveyed(d, x, z)) {
      float fx = float(x), fz = float(z);
      c.solid = survey.ground(fx, fz);
      if (auto edits = geography.outpostOverlay())
        c.solid = edits->evaluate(d, c.solid).height;
      float river = watershed::riverX(fz);
      if (std::abs(fx - river) <
          1.12f * watershed::bankWidth(fz, fx < river ? -1.f : 1.f) + 72)
        c.water = watershed::level(fz);
      if (reference < c.solid)
        gallery(x, z, reference, c);
      return c;
    }
    double drawn, bed;
    mesh(d, drawn, bed);
    if (bed < coastalLevel)
      c.water = coastalLevel;
    // Land stands where the mesh does; under the sea the bed carries on down.
    c.solid = bed + (drawn - bed) * easeStep(-.05, 0., bed);
    Axis centre = axis(jungleRegion());
    if (inner(d, centre) > .9998) {
      Axis p = d * double(radius) - axis(gate.origin);
      auto sheet = gate.interval(float(inner(p, axis(gate.along))),
                                 float(inner(p, axis(gate.across))));
      if (sheet[1] > sheet[0]) {
        if (reference < .5 * (sheet[0] + sheet[1]) && sheet[0] > c.surface())
          c.ceiling = sheet[0];
        else
          c.solid = std::max(c.solid, double(sheet[1]));
      }
    }
    return c;
  }
  // Relief with everything narrower than a few hundred metres smoothed away:
  // the scale at which a wind is turned upward.
  double relief(Axis d) const {
    return std::max(0.f, geography.elevation(d, 120.f));
  }
  geology::Sample province(Axis d) const {
    return geography.sample(d.render());
  }
  // The wind that builds the Glass Dune Sea, as a direction through the
  // planet.
  Axis prevailingWind() const {
    auto w = geography.terrain.windMain;
    return normalized({w.x, w.y, w.z});
  }
  const Geography &worldGeography() const { return geography; }
};

// Everything the animal asks of the world it is in. Only `column` is needed;
// the rest default to still, dry air over featureless ground.
struct RunnerWorld {
  std::function<GroundColumn(Axis direction, double reference)> column;
  std::function<double(Axis direction)> relief;
  std::function<geology::Sample(Axis direction)> province;
  std::function<Air(Axis direction, double altitude, double clearance,
                    double seconds)>
      weather;
  // Axis of the prevailing wind and its speed at the surface, m/s.
  std::function<void(Axis, double, double, double &, Axis &)> movingWater;
  Axis wind{.31, 0, .95};
  double breeze = 4.2;
  // Optional planet geography for streaming local 3D cliffs, boulders and trees.
  const Geography *geography = nullptr;
  std::function<float(Axis)> snowpack;
};

namespace runner_obstacles {

inline const std::vector<rocks::Form> &rockLibrary() {
  static const std::vector<rocks::Form> forms = rocks::library();
  return forms;
}

// The near-field foliage draw uses LOD 0. Keep its wood and procedural roots,
// including the per-vertex collar offset which scales separately from the root.
struct BarkVertex {
  V3 point;
  V3 collar{};
  bool supportsPerch = true;
};
struct BarkMesh {
  static constexpr size_t batchIndices = 64 * 3;
  std::vector<BarkVertex> vertices;
  std::vector<unsigned> indices;
  struct Batch {
    size_t first, end, firstVertex, endVertex;
    V3 center;
    float radius, collar;
  };
  std::vector<Batch> batches;

  // Keep consecutive triangles together (the cooker emits each limb in order).
  // A conservative sphere lets contact skip entire limbs before transforming
  // them.
  void finish() {
    std::vector<BarkVertex> packed;
    std::vector<int> remap(vertices.size(), -1);
    for (size_t first = 0; first < indices.size(); first += batchIndices) {
      size_t firstVertex = packed.size();
      const size_t end = std::min(first + batchIndices, indices.size());
      V3 lo = vertices[indices[first]].point, hi = lo;
      float collar = 0;
      for (size_t i = first; i < end; ++i) {
        unsigned src = indices[i];
        const auto &v = vertices[src];
        if (remap[src] < int(firstVertex)) {
          remap[src] = int(packed.size());
          packed.push_back(v);
        }
        indices[i] = unsigned(remap[src] - int(firstVertex));
        lo = {std::min(lo.x, v.point.x), std::min(lo.y, v.point.y),
              std::min(lo.z, v.point.z)};
        hi = {std::max(hi.x, v.point.x), std::max(hi.y, v.point.y),
              std::max(hi.z, v.point.z)};
        collar = std::max(collar, cliff_flight::length(v.collar));
      }
      batches.push_back({first, end, firstVertex, packed.size(),
                         (lo + hi) * .5f, cliff_flight::length(hi - lo) * .5f,
                         collar});
    }
    vertices = std::move(packed);
  }
};

inline BarkMesh cookedWood(const tree_bundle::Bundle &tree, int lod,
                           float horizontal) {
  BarkMesh mesh;
  const auto &site = tree.sites.front();
  const auto &draw = site.levels[lod];
  float height = site.high.y, vertical = 1.f / height;
  const Vertex *source = tree.vertices.data() + draw.firstVertex;
  for (int i = draw.firstVertex; i < site.levels[lod + 1].firstVertex; ++i) {
    const auto &vertex = tree.vertices[i];
    const V3 p = vertex.pos;
    const int kind = int(vertex.kind);
    mesh.vertices.push_back({{p.x * horizontal, lod == 0 ? p.y * vertical : p.y / height,
                              p.z * horizontal}, {}, kind >= 30 && kind <= 32});
  }
  for (int i = 0; i < draw.count; i += 3) {
    const auto *tri = tree.indices.data() + draw.firstIndex + i;
    if (int(source[tri[0]].kind) != 55 && int(source[tri[1]].kind) != 55 &&
        int(source[tri[2]].kind) != 55)
      mesh.indices.insert(mesh.indices.end(), tri, tri + 3);
  }
  mesh.finish();
  return mesh;
}

// Match MeshBuilder::treeRoots/rootRidge at close range, including the fork
// and the nine sector-specific offsets measured from the cooked root flare.
inline BarkMesh buttressRoots(const tree_bundle::Bundle &tree, int species) {
  const auto &site = tree.sites.front();
  std::array<float, 32> radius{};
  for (int i = site.levels[0].firstVertex; i < site.levels[1].firstVertex;
       ++i) {
    const auto &v = tree.vertices[i];
    V3 p = v.pos * (1.f / site.high.y);
    if (p.y >= .08f || int(v.kind) == 55)
      continue;
    int bin = int(std::floor(std::atan2(p.z, p.x) * (32 / (2 * pi))));
    for (int k = -1; k <= 1; ++k)
      radius[(bin + k) & 31] =
          std::max(radius[(bin + k) & 31], std::hypot(p.x, p.z));
  }
  BarkMesh mesh;
  auto hash = [](int i) {
    return (geology::hash(uint32_t(i)) >> 8) * (1.f / 16777216);
  };
  for (int j = 0; j < 9; ++j) {
    float phase = (j + .32f * hash(j + species * 37)) * float(2 * pi / 9);
    V3 along{std::cos(phase), 0, std::sin(phase)};
    float angle = phase + float(pi / 2);
    V3 across{std::cos(angle), 0, std::sin(angle)};
    V3 collar =
        along *
        (.58f * radius[int(std::floor(phase * float(32 / (2 * pi)))) & 31]);
    float reach = .18f + .05f * hash(j + 18), bend = .15f + .23f * hash(j + 21);
    auto ridge = [&](const std::vector<V3> &path,
                     const std::vector<float> &width) {
      constexpr int sides = 12;
      float metres = 0;
      for (size_t r = 0; r < path.size(); ++r) {
        if (r)
          metres += 24.f * cliff_flight::length(path[r] - path[r - 1]);
        V3 t = path[std::min(r + 1, path.size() - 1)] - path[r ? r - 1 : r];
        V3 side = unit({-t.z, 0, t.x});
        float spread =
            std::clamp(dot(path[r], along) / (reach * .58f), 0.f, 1.f);
        spread *= spread * (3 - 2 * spread);
        for (int k = 0; k <= sides; ++k) {
          float a = float(pi) * k / sides;
          V3 p = path[r] + side * (width[r] * std::cos(a));
          p.y = -.0034f +
                (path[r].y + .0034f) * std::sin(a) *
                    (1.f + .085f * std::cos(6 * a + phase + metres * .6f));
          unsigned q = unsigned(mesh.vertices.size());
          mesh.vertices.push_back({p, collar * spread});
          if (r && k)
            mesh.indices.insert(
                mesh.indices.end(),
                {q - sides - 2, q - 1, q - sides - 1, q - sides - 1, q - 1, q});
        }
      }
    };
    std::vector<V3> path;
    std::vector<float> widths;
    for (int k = 0; k <= 20; ++k) {
      float t = float(k) / 20;
      V3 p = along * (t * reach) +
             across * (reach * bend * t * std::sin(6 * t + j));
      p.y = (1 - t) *
            (.046f * std::exp(-4 * t) + .007f + .006f * std::sin(10 * t + j));
      path.push_back(p);
      widths.push_back(.028f * std::pow(1 - t, 1.2f) + .0016f);
    }
    ridge(path, widths);
    V3 node = path[10], elbow = node + along * .028f + across * .022f,
       tip = node + along * .05f + across * .065f;
    elbow.y = node.y * .55f;
    tip.y = 0;
    ridge({node, elbow, tip}, {.009f, .005f, .0014f});
  }
  mesh.finish();
  return mesh;
}

struct TreeForms {
  std::array<BarkMesh, 3> wood, roots;
  BarkMesh emergent;
};
inline const TreeForms &treeForms() {
  static const TreeForms forms = [] {
    TreeForms f;
#ifdef WORLD_DATA_DIR
    const auto dir =
        std::filesystem::path(WORLD_DATA_DIR).parent_path() / "assets/trees";
    constexpr int seeds[] = {2107, 4519, 8873};
    std::array<tree_bundle::Bundle, 3> trees;
    for (int i = 0; i < 3; ++i)
      trees[i].load(dir / ("vault-tree-" + std::to_string(seeds[i]) + ".bin"),
                    1, 0);
    auto first = std::find_if(trees.begin(), trees.end(),
                              [](const auto &t) { return !t.sites.empty(); });
    if (first == trees.end())
      return f;
    for (int i = 0; i < 3; ++i) {
      const auto &tree = trees[i].sites.empty() ? *first : trees[i];
      float height = tree.sites.front().high.y;
      f.wood[i] = cookedWood(tree, 0, 1.f / height);
      f.roots[i] = buttressRoots(tree, i);
      if (i == 0 && !trees[0].sites.empty()) {
        float collar = 0;
        for (const auto &v : tree.vertices)
          if (int(v.kind) != 55 && v.pos.y >= 0 && v.pos.y < .2f * height)
            collar = std::max(collar, std::hypot(v.pos.x, v.pos.z));
        if (collar > 0)
          f.emergent = cookedWood(tree, 1, .19f / collar);
      }
    }
#endif
    return f;
  }();
  return forms;
}

// Recover exact tumble angle for stance-2 boulders by matching yaw hash in the
// 3x3 cube-chart neighborhood (identical to planet_cliffs.hpp settle()).
inline float recoverBoulderTilt(const EcosystemQuery::Obstacle &o) {
  Axis dir = normalized(o.position);
  double ax = std::abs(dir.x), ay = std::abs(dir.y), az = std::abs(dir.z);
  int face = 0;
  double u = 0, v = 0;
  if (ax >= ay && ax >= az) {
    face = dir.x > 0 ? 0 : 1;
    u = (dir.x > 0 ? -dir.z : dir.z) / ax;
    v = -dir.y / ax;
  } else if (ay >= az) {
    face = dir.y > 0 ? 2 : 3;
    u = dir.x / ay;
    v = (dir.y > 0 ? dir.z : -dir.z) / ay;
  } else {
    face = dir.z > 0 ? 4 : 5;
    u = (dir.z > 0 ? dir.x : -dir.x) / az;
    v = -dir.y / az;
  }
  field::SiteField sf;
  for (int layer : {3, 2}) {
    int cells = 1 << (12 + 2 * layer);
    int cx0 = int(std::floor((u + 1.0) * 0.5 * cells));
    int cy0 = int(std::floor((v + 1.0) * 0.5 * cells));
    for (int dy = -1; dy <= 1; ++dy)
      for (int dx = -1; dx <= 1; ++dx) {
        int cx = cx0 + dx, cy = cy0 + dy;
        if (cx < 0 || cx >= cells || cy < 0 || cy >= cells)
          continue;
        uint32_t h = sf.hashCell(cx, cy, face, uint32_t(layer + 203));
        float testYaw = 6.2831853f * sf.siteRoll(h, 11u);
        if (std::abs(testYaw - o.yaw) < 1e-4f)
          return 3.14159265f * sf.siteRoll(h, 12u);
      }
  }
  return 0.f;
}

// Exact mirror of planet_biosphere_shaders.hpp hash/pick and face axes.
inline uint32_t bioScramble(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  return x ^ (x >> 16);
}
inline uint32_t bioSeedAt(int cx, int cy, int face, int ring) {
  return bioScramble(uint32_t(cx) * 0x9e3779b9u ^ uint32_t(cy) * 0x85ebca6bu ^
                     uint32_t(face + 6 * ring + 1) * 0xc2b2ae35u ^ planet::world.detailSeed);
}
inline float bioPick(uint32_t seed, uint32_t stream) {
  return float(bioScramble(seed + stream) >> 8) * (1.f / 16777216.f);
}
inline V3 faceAxisU(int face) {
  return face == 0   ? V3{0, 0, -1}
         : face == 1 ? V3{0, 0, 1}
         : face == 5 ? V3{-1, 0, 0}
                     : V3{1, 0, 0};
}
inline V3 faceAxisV(int face) {
  return face == 2 ? V3{0, 0, 1} : face == 3 ? V3{0, 0, -1} : V3{0, -1, 0};
}
inline float smoothstepF(float a, float b, float x) {
  float t = std::clamp((x - a) / (b - a), 0.f, 1.f);
  return t * t * (3.f - 2.f * t);
}
// Sample the same waterMask strips (12 m spacing and linear filtering) as
// protectedWaterway. The activation channel also interpolates at strip ends.
inline bool protectedWaterway(float x, float z) {
  auto sample = [](int row, float coord) -> V3 {
    if (!row) {
      float mid = watershed::riverX(coord);
      return {mid - 1.12f * watershed::bankWidth(coord, -1) - 82,
              mid + 1.12f * watershed::bankWidth(coord, 1) + 82, 1};
    }
    if (row <= 4) {
      const auto &s = watershed::streams[(row - 1) % 3];
      float d = (coord - watershed::riverX(s.join)) * s.side;
      float mid = watershed::creekZ(s, d),
            width = 1.5f * watershed::creekWidth(s, d) + 8;
      bool active = d >= -12 && d < s.length + 500;
      if (row == 4) {
        mid += watershed::braidOffset(d);
        width = 1.03f * watershed::creekWidth(s, d) + 8;
        active = d >= 3170 && d <= 10535;
      }
      return {mid - width, mid + width, float(active)};
    }
    const auto &c = watershed::caves[row - 5];
    auto section = c.at(coord);
    float pad = section.rx * 1.55f + 36.f;
    return {section.x - pad, section.x + pad,
            float(coord > c.start - 130 && coord < c.start + c.length + 130)};
  };
  for (int row = 0; row < 8; ++row) {
    bool crossValley = row >= 1 && row <= 4;
    float at = ((crossValley ? x : z) + watershed::extent) / 12.f;
    int i = int(std::floor(at));
    float t = at - i, coord = float(i * 12 - watershed::extent);
    V3 a = sample(row, coord), b = sample(row, coord + 12);
    V3 strip = a + (b - a) * t;
    float v = crossValley ? z : x;
    if (strip.z > .001f && v > strip.x && v < strip.y)
      return true;
  }
  return false;
}

struct Pose {
  Axis origin, east, up, north;
  // A local point near the animal, planet-centred.
  Axis point(V3 local, V3 from) const {
    V3 d = local - from;
    return origin + east * d.x + up * d.y - north * d.z;
  }
  // A local direction in planet axes.
  V3 turn(V3 v) const { return (east * v.x + up * v.y - north * v.z).render(); }
  // A planet direction in local axes.
  V3 local(Axis v) const {
    return {float(inner(v, east)), float(inner(v, up)),
            float(-inner(v, north))};
  }
};

struct ForestTree {
  Axis root;
  V3 x, up, z;
  float height, width, gradX, gradZ, lean;
  int species;
};

// Four metres of landing lookahead remain after travelling to the next rebuild.
inline constexpr float woodReach = 5.5f;
inline void addObstacleTri(cliff_flight::ContactMesh &localObstacles, V3 a,
                           V3 b, V3 c, bool bark, V3 center,
                           float woodMargin = woodReach, bool closed = false) {
  float minX = std::min({a.x, b.x, c.x}), maxX = std::max({a.x, b.x, c.x});
  float minY = std::min({a.y, b.y, c.y}), maxY = std::max({a.y, b.y, c.y});
  float minZ = std::min({a.z, b.z, c.z}), maxZ = std::max({a.z, b.z, c.z});
  float horizontal = bark ? woodMargin : 36.f,
        vertical = bark ? woodMargin : 65.f;
  if (maxX < center.x - horizontal || minX > center.x + horizontal ||
      maxZ < center.z - horizontal || minZ > center.z + horizontal ||
      maxY < center.y - vertical || minY > center.y + vertical)
    return;
  V3 n = cross(b - a, c - a);
  float area2 = dot(n, n);
  if (!(area2 > 1e-8f) || !std::isfinite(area2))
    return;
  V3 un = n * (1.f / std::sqrt(area2));
  unsigned index = unsigned(localObstacles.faces.size());
  localObstacles.faces.push_back({a, b, c, un, bark, closed});
  int x0 = cliff_flight::ContactMesh::cell(minX);
  int x1 = cliff_flight::ContactMesh::cell(maxX);
  int z0 = cliff_flight::ContactMesh::cell(minZ);
  int z1 = cliff_flight::ContactMesh::cell(maxZ);
  for (int x = x0; x <= x1; ++x)
    for (int z = z0; z <= z1; ++z)
      localObstacles.cells[{x, z}].push_back(index);
}
// Only material within the runner/camera travel margin enters ContactMesh.
// Test conservative batch bounds in tree space before touching vertices.
enum class WoodPart { Trunk, Roots, Emergent };
inline void appendWood(cliff_flight::ContactMesh &localObstacles,
                       const runner_obstacles::BarkMesh &mesh, V3 base, V3 x,
                       V3 up, V3 z, float size, float width, float gradX,
                       float gradZ, float lean, WoodPart part, V3 center,
                       float woodMargin = woodReach, bool perchOnly = false) {
  const bool roots = part == WoodPart::Roots;
  float reach = roots ? std::clamp(size, 14.f, 26.f) : size;
  float sink = roots                        ? .011f
               : part == WoodPart::Emergent ? 0.f
                                            : .016f * size;
  V3 delta = center - base;
  V3 eye{dot(delta, x), dot(delta, up), dot(delta, z)};
  auto vertex = [&](const runner_obstacles::BarkVertex &v) {
    V3 p = v.point * reach + v.collar * size;
    p.x *= width;
    p.z *= width;
    float collar =
        roots ? 1.f
              : 1.f - runner_obstacles::smoothstepF(.025f, .30f, v.point.y);
    p.y += collar * (gradX * p.x + gradZ * p.z) - sink;
    p.x += lean * std::max(p.y, 0.f);
    return base + x * p.x + up * p.y + z * p.z;
  };
  for (const auto &batch : mesh.batches) {
    V3 c = batch.center * reach;
    c.x *= width;
    c.z *= width;
    float r = batch.radius * reach * std::max(1.f, width) +
              batch.collar * size * width;
    float grade = (std::abs(gradX) * (std::abs(c.x) + r) +
                   std::abs(gradZ) * (std::abs(c.z) + r));
    c.y -= sink;
    float shift = lean * std::max(c.y + r + grade, 0.f);
    if (std::abs(c.z - eye.z) > r + woodMargin ||
        std::abs(c.y - eye.y) > r + woodMargin + grade ||
        eye.x < c.x - r - woodMargin || eye.x > c.x + r + shift + woodMargin)
      continue;
    std::array<V3, runner_obstacles::BarkMesh::batchIndices> points;
    for (size_t i = batch.firstVertex; i < batch.endVertex; ++i)
      points[i - batch.firstVertex] = vertex(mesh.vertices[i]);
    for (size_t i = batch.first; i < batch.end; i += 3) {
      // Capsules and lianas have solid contact, but cannot carry a glider.
      if (perchOnly && !mesh.vertices[batch.firstVertex + mesh.indices[i]].supportsPerch)
        continue;
      addObstacleTri(localObstacles, points[mesh.indices[i]],
                     points[mesh.indices[i + 1]], points[mesh.indices[i + 2]],
                     true, center, woodMargin);
    }
  }
}

// Immutable tree sites outlive the smaller moving window of contact faces.
inline void gatherForestTrees(const Geography &geo, Axis dir,
                              std::vector<ForestTree> &forestTrees,
                              float woodMargin, float siteRadius = 0.f) {
  using namespace runner_obstacles;
  forestTrees.clear();
  field::TerrainField tf = geo.terrain;
  constexpr std::array<std::pair<int, int>, 3> treeRings{
      {{1, 83000}, {2, 24000}, {3, 8000}}};
  // A 52 m tree can carry a bough more than 59 m from the root.
  // Include ten metres of travel before the next nursery refresh.
  double capMetres = std::max(80.f, siteRadius);
  const double nAxis[6] = {dir.x, -dir.x, dir.y, -dir.y, dir.z, -dir.z};
  const double uAxis[6] = {-dir.z, dir.z, dir.x, dir.x, dir.x, -dir.x};
  const double vAxis[6] = {-dir.y, -dir.y, dir.z, -dir.z, -dir.y, -dir.y};
  const double sCap =
      std::min(.1, (capMetres + 5.0) / (double(radius) - 500.));
  const V3 jAxis{tf.jungleAxis.x, tf.jungleAxis.y, tf.jungleAxis.z};
  const Axis jEast{tf.jungleEast.x, tf.jungleEast.y, tf.jungleEast.z};
  const Axis jNorth{tf.jungleNorth.x, tf.jungleNorth.y, tf.jungleNorth.z};
  const auto edits = geo.outpostNearby(dir, capMetres + 5.) ? geo.outpostOverlay() : nullptr;
  const float gateX = TideGate::halfX + 80.f, gateZ = TideGate::halfZ + 80.f;

  for (auto [ring, faceCells] : treeRings) {
    for (int face = 0; face < 6; ++face) {
      double a = nAxis[face];
      if (a < .54)
        continue;
      auto interval = [&](double b) {
        double den = a * a - sCap * sCap;
        double c = a * b / den;
        double r = sCap * std::sqrt(a * a + b * b - sCap * sCap) / den;
        auto cellOf = [&](double t) {
          return (std::atan(t) * (2.0 / pi) + 0.5) * double(faceCells);
        };
        return std::array<int, 2>{
            std::clamp(int(std::floor(cellOf(c - r))), 0, faceCells),
            std::clamp(int(std::ceil(cellOf(c + r))), 0, faceCells)};
      };
      auto xs = interval(uAxis[face]), ys = interval(vAxis[face]);
      for (int cy = ys[0]; cy < ys[1]; ++cy)
        for (int cx = xs[0]; cx < xs[1]; ++cx) {
          uint32_t seed = bioSeedAt(cx, cy, face, ring);
          // Ring 1 thins every possible density by at least this factor.
          if (ring == 1 && bioPick(seed, 3u) > .245f)
            continue;
          auto slope = [&](int cell, unsigned stream) {
            double uv = (cell + double(.07f + .86f * bioPick(seed, stream))) *
                            (2. / faceCells) -
                        1.;
            float angle = float(uv) * .78539816339f;
            double st = std::tan(angle);
            return st + (1. + st * st) * (uv * (pi * .25) - angle);
          };
          double stx = slope(cx, 1u), sty = slope(cy, 2u);
          Axis d = cubeAxis(face, stx, sty);
          Axis diff = d - dir;
          float age = bioPick(seed, 4u);
          float maxHeight = 28.f * std::max(tf.canopyScale(age, 1.f, false, ring),
                                           tf.canopyScale(age, 1.f, true, ring));
          float reach = std::max(32.f, 1.2f * maxHeight + woodMargin) + 10.f;
          if (siteRadius > 0.f) reach = siteRadius;
          if (inner(diff, diff) * double(radius) * radius > reach * reach)
            continue;
          V3 up = d.render();
          auto climate = geo.sample(up);
          float localX = float(stx) * radius, localY = float(sty) * radius;
          bool survey = face == 2 &&
                        std::max(std::abs(localX), std::abs(localY)) < 24000.;
          float wet = climate.wet, dry = climate.dry, belt = climate.belt;
          if (!survey && dry > .60f)
            continue;
          if (dot(up, jAxis) > .9995f) {
            float px = float(inner(d, jEast)) * radius - 2550.f;
            float py = float(inner(d, jNorth)) * radius - 5760.f;
            float gx = px * .96f + py * .28f;
            float gy = -px * .28f + py * .96f;
            if (std::abs(gx) < gateX && std::abs(gy) < gateZ)
              continue;
          }
          if (survey && (protectedWaterway(localX, localY) ||
                         geo.watershed.frozenCoverAt(localX, localY) > .35f))
            continue;
          V3 fu = faceAxisU(face);
          V3 east = unit(fu - up * dot(up, fu));
          V3 north = cross(up, east);
          auto land = tf.ground({d.x, d.y, d.z}, 2.f);
          float h = land.h;
          if (edits) {
            auto site = edits->evaluate(d, h);
            if (site.cleared) continue;
            h = float(site.height);
            wet = std::clamp(wet + float(site.drainageDelta), 0.f, 1.f);
          }
          if (h > 1449.875f || h < 2.125f)
            continue;
          float slopeX = 0.f, slopeY = 0.f;
          float signedGrade[2]{};
          for (int i = 0; i < 4; ++i) {
            V3 ax = i < 2 ? east : north;
            double delta = double((i % 2 == 0 ? 5.f : -5.f) / radius);
            Axis nd = normalized(d + axis(ax) * delta);
            float nh = tf.ground({nd.x, nd.y, nd.z}, 2.f).h;
            if (edits) nh = float(edits->evaluate(nd, nh).height);
            signedGrade[i / 2] += (i % 2 == 0 ? .5f : -.5f) * (nh - h) / 5.f;
            float sl = std::abs(nh - h) / 5.f;
            if (i < 2)
              slopeX = std::max(slopeX, sl);
            else
              slopeY = std::max(slopeY, sl);
          }
          if (std::hypot(slopeX, slopeY) > .42f)
            continue;
          float shore = h;
          field::dvec3 wp{d.x * double(radius), d.y * double(radius),
                          d.z * double(radius)};
          float groveNoise = .5f + .5f * tf.lnoise(wp, 167.f, 0.f, 771u);
          float pockets = .5f + .5f * tf.lnoise(wp, 54.f, 0.f, 1367u);
          float grove =
              smoothstepF(.30f, .62f, .72f * groveNoise + .28f * pockets);
          float jungle = smoothstepF(.30f, .55f, wet) *
                         (1.f - smoothstepF(450.f, 1150.f, h)) *
                         (1.f - land.overlay);
          float temperate =
              .62f * (1.f - dry) *
                  std::max(.22f, std::max(belt, std::abs(up.y) * .78f)) *
                  (1.f - land.overlay) +
              .89f * land.overlay;
          float density = (temperate + (0.96f - temperate) * jungle) *
                          (.014f + .986f * grove) *
                          (1.f - smoothstepF(1150.f, 1450.f, h));
          if (ring == 1)
            density *= .145f + (.245f - .145f) * jungle;
          density *= .28f + .72f * smoothstepF(.28f, .66f, pockets);
          float monsoon = tf.monsoonStand(dot(up, jAxis), jungle);
          float rPick = bioPick(seed, 3u);
          bool sapling = rPick > density * smoothstepF(3.f, 13.f, shore);
          density = tf.treeOccupancy(density, pockets, grove, monsoon, ring);
          if (shore < 4.f || rPick > density * smoothstepF(3.f, 13.f, shore))
            continue;
          float guild = bioPick(seed, 5u);
          int species = guild < .46f
                            ? 0
                            : (guild < .46f + (.12f + .14f * jungle) ? 1 : 2);
          float scale = tf.canopyScale(age, monsoon, sapling, ring);
          float height =
              (12.5f + 12.5f * jungle) * scale * (.77f + .35f * grove);
          float yaw = bioPick(seed, 11u) * 6.2831853f;
          float variant = bioPick(seed, 12u);
          float xzScale = .85f + .32f * variant;
          float lean = .035f + (.176f - .035f) * bioPick(seed, 14u);
          Axis root = d * (double(radius) + h);
          up = unit(root.render());
          V3 side = unit(std::abs(up.z) < .95f ? cross(up, V3{0, 0, 1})
                                               : cross(up, V3{1, 0, 0}));
          V3 axisX = side * std::cos(yaw) + cross(side, up) * std::sin(yaw);
          V3 axisZ = cross(axisX, up);
          V3 grade = east * signedGrade[0] + north * signedGrade[1];
          forestTrees.push_back({root, axisX, up, axisZ, height, xzScale,
                                 dot(grade, axisX), dot(grade, axisZ), lean,
                                 species});
        }
    }
  }
}

struct ObstacleRayHit {
  V3 point{}, normal{0, 1, 0};
  float dist = 1e9f;
  bool bark = false, found = false;
};

inline ObstacleRayHit raycastContactMesh(const cliff_flight::ContactMesh *obs,
                                         V3 origin, V3 dir, float maxDist) {
  ObstacleRayHit best;
  best.dist = maxDist;
  if (!obs)
    return best;
  V3 end = origin + dir * maxDist;
  int x0 = cliff_flight::ContactMesh::cell(std::min(origin.x, end.x) - .2f);
  int x1 = cliff_flight::ContactMesh::cell(std::max(origin.x, end.x) + .2f);
  int z0 = cliff_flight::ContactMesh::cell(std::min(origin.z, end.z) - .2f);
  int z1 = cliff_flight::ContactMesh::cell(std::max(origin.z, end.z) + .2f);
  float loY = std::min(origin.y, end.y) - .2f;
  float hiY = std::max(origin.y, end.y) + .2f;
  for (int x = x0; x <= x1; ++x)
    for (int z = z0; z <= z1; ++z) {
      auto it = obs->cells.find({x, z});
      if (it == obs->cells.end())
        continue;
      for (unsigned idx : it->second) {
        const auto &f = obs->faces[idx];
        if (hiY < std::min({f.a.y, f.b.y, f.c.y}) ||
            loY > std::max({f.a.y, f.b.y, f.c.y}))
          continue;
        float facing = dot(dir, f.normal);
        if (std::abs(facing) < 1e-4f)
          continue;
        float t = dot(f.a - origin, f.normal) / facing;
        if (t < 0.f || t >= best.dist)
          continue;
        V3 hit = origin + dir * t;
        if (dot(cross(f.b - f.a, hit - f.a), f.normal) < 0.f ||
            dot(cross(f.c - f.b, hit - f.b), f.normal) < 0.f ||
            dot(cross(f.a - f.c, hit - f.c), f.normal) < 0.f)
          continue;
        best = {hit, f.normal * (facing > 0.f ? -1.f : 1.f), t, f.bark, true};
      }
    }
  return best;
}

// Intersect rigid bark in the tree's metre-space basis, including its grade and lean.
inline ObstacleRayHit barkContact(const ForestTree &tree, V3 origin,
                                  V3 direction, float reach,
                                  bool perchOnly = false) {
  cliff_flight::ContactMesh mesh;
  appendWood(mesh, treeForms().wood[tree.species], {}, {1, 0, 0}, {0, 1, 0},
             {0, 0, 1}, tree.height, tree.width, tree.gradX, tree.gradZ,
             tree.lean, WoodPart::Trunk, origin + direction * (.5f * reach),
             .5f * reach + .2f, perchOnly);
  return raycastContactMesh(&mesh, origin, direction, reach);
}

} // namespace runner_obstacles
} // namespace planet

#include "planet_jungle_obstacles.hpp"
#include "solid_props.hpp"

namespace planet {
namespace runner_obstacles {

// Player and wild climbers use the same settled rock and trunk geometry.
inline void build(
    cliff_flight::ContactMesh &localObstacles, const Pose &here, V3 center,
    const Geography &geo, EcosystemQuery &query, bool detailed = false,
    const std::vector<ForestTree> *cachedTrees = nullptr,
    bool *outNearTree = nullptr, double radiusM = 34., const PlanetVoxels *ground = nullptr) {
  using namespace runner_obstacles;
  localObstacles.faces.clear();
  localObstacles.cells.clear();
  const Axis dir = here.up;
  const float woodMargin = detailed ? 28.f : woodReach;
  bool hasTree = false;
  auto toLocal = [&](Axis planetPt) {
    Axis delta = planetPt - here.origin;
    return V3{center.x + float(inner(delta, here.east)),
              center.y + float(inner(delta, here.up)),
              center.z - float(inner(delta, here.north))};
  };

  // (a) 3D Basalt Cliffs, Buttresses, Spires, Boulders & Emergent Trees.
  const auto obstacles = query.obstaclesNear(dir, radiusM);
  const auto &rockLib = rockLibrary();
  for (const auto &o : obstacles) {
    Axis oDir = normalized(o.position);
    if (ground && ground->disturbedSurface(oDir)) continue;
    double h0 = std::sqrt(inner(o.position, o.position)) - double(radius);
    V3 d = oDir.render();
    V3 ref = std::abs(d.y) < .9f ? V3{0, 1, 0} : V3{1, 0, 0};
    V3 t1 = unit(cross(d, ref));
    V3 t2 = cross(d, t1);
    V3 back = t1 * std::cos(o.yaw) + t2 * std::sin(o.yaw);
    V3 right = cross(d, back);
    V3 baseLocal = toLocal(o.position);

    if (o.kind == EcosystemQuery::Kind::Tree ||
        o.species == field::emergentTree) {
      V3 lx = here.local(axis(right));
      V3 ly = here.local(axis(d));
      V3 lz = here.local(axis(back));
      hasTree = true;
      appendWood(localObstacles, treeForms().emergent, baseLocal, lx, ly, lz,
                 o.scale, 1.f, 0, 0, 0, WoodPart::Emergent, center,
                 woodMargin);
      continue;
    }

    if (o.species < 0 || o.species >= rocks::FormCount)
      continue;
    const rocks::Form &form = rockLib[o.species];
    const rocks::Sculpt &sculpt = form.detail[0];
    V3 obsX = right, obsY = d, obsZ = back;
    if (form.stance == 2) {
      float tilt = recoverBoulderTilt(o);
      obsY = d * std::cos(tilt) + back * std::sin(tilt);
      obsZ = cross(right, obsY);
    }
    bool rooted = form.stance == 0;
    float fall0 = 0, fall1 = 0, fall2 = 0, fall3 = 0, side0 = 0, side1 = 0;
    float halfW = std::max(form.halfWidth * o.scale, 1e-4f);
    float halfD = std::max(form.halfDepth * o.scale, 1e-4f);
    if (rooted) {
      auto stepDir = [&](V3 along, float metres) {
        Axis q = oDir + axis(along) * double(metres / radius);
        return normalized(q);
      };
      fall0 = geo.elevation(stepDir(back, -halfD), 0.f) - float(h0);
      fall1 = geo.elevation(stepDir(back, -.5f * halfD), 0.f) - float(h0);
      fall2 = geo.elevation(stepDir(back, .5f * halfD), 0.f) - float(h0);
      fall3 = geo.elevation(stepDir(back, halfD), 0.f) - float(h0);
      side0 = geo.elevation(stepDir(right, -halfW), 0.f) - float(h0);
      side1 = geo.elevation(stepDir(right, halfW), 0.f) - float(h0);
    }
    auto groundUnder = [&](float ax, float az) {
      float t = std::clamp(az / halfD, -1.f, 1.f) * 2.f + 2.f;
      float x = std::clamp(ax / halfW, -1.f, 1.f);
      float along =
          t < 1.f   ? fall0 + (fall1 - fall0) * t
          : t < 2.f ? fall1 + (0.f - fall1) * (t - 1.f)
          : t < 3.f ? 0.f + (fall2 - 0.f) * (t - 2.f)
                    : fall2 + (fall3 - fall2) * (t - 3.f);
      return along + .5f * (side1 - side0) * x +
             .5f * (side0 + side1) * x * x;
    };
    V3 lx = here.local(axis(obsX));
    V3 ly = here.local(axis(obsY));
    V3 lz = here.local(axis(obsZ));
    const float s = o.scale;
    std::vector<V3> pts(sculpt.vertices.size());
    for (size_t i = 0; i < sculpt.vertices.size(); ++i) {
      const auto &v = sculpt.vertices[i];
      float under = rooted ? groundUnder(v.axisX * s, v.axisZ * s) : 0.f;
      pts[i] = baseLocal + lx * (v.pos.x * s) +
               ly * (v.pos.y * s + v.follow * under) + lz * (v.pos.z * s);
    }
    for (size_t i = 0; i + 2 < sculpt.indices.size(); i += 3)
      addObstacleTri(localObstacles, pts[sculpt.indices[i]], pts[sculpt.indices[i + 1]],
                     pts[sculpt.indices[i + 2]], false, center);
  }

  std::vector<ForestTree> scratchTrees;
  const auto &trees = cachedTrees ? *cachedTrees : (gatherForestTrees(geo, dir, scratchTrees, woodMargin), scratchTrees);
  hasTree = hasTree || !trees.empty();
  for (const auto &tree : trees) {
    if (ground && ground->disturbedSurface(normalized(tree.root))) continue;
    V3 base = toLocal(tree.root);
    float reach = std::max(32.f, 1.2f * tree.height + woodMargin);
    V3 delta = base - center;
    if (delta.x * delta.x + delta.z * delta.z > reach * reach)
      continue;
    const auto &forms = treeForms();
    for (WoodPart part : {WoodPart::Trunk, WoodPart::Roots})
      appendWood(localObstacles,
                 part == WoodPart::Roots ? forms.roots[tree.species]
                                         : forms.wood[tree.species],
                 base, here.local(axis(tree.x)), here.local(axis(tree.up)),
                 here.local(axis(tree.z)), tree.height, tree.width,
                 tree.gradX, tree.gradZ, tree.lean, part, center, woodMargin);
  }
  // (c) Placed monsoon jungle landmarks (basalt arches, outcrops, hollow nurse logs, creek boulders, tree-fern trunks).
  if (jungle::appendContactMesh(localObstacles, here, center, geo, query,
                                woodMargin, radiusM, ground))
    hasTree = true;
  // (d) Solid props the streamed biome layers placed: woodland trunks, logs and
  // boulders, highland basalt and seracs, desert outcrops, shore rocks and
  // driftwood, riparian mangroves and basalt. Each layer publishes the exact
  // pose it renders, so collision never drifts from what is on screen.
  solid_props::registry().forEachNear(
      dir, std::max(radiusM, 36.), [&](const solid_props::Solid &s) {
        if (!s.shape || s.shape->tris.empty())
          return;
        if (ground && ground->disturbedSurface(s.dir))
          return;
        const bool bark = s.surface == solid_props::Surface::Bark;
        V3 base = toLocal(s.foot);
        V3 offset = base - center;
        float reach = s.reach + (bark ? woodMargin : 36.f);
        if (offset.x * offset.x + offset.z * offset.z > reach * reach)
          return;
        if (bark)
          hasTree = true;
        V3 lx = here.local(axis(s.right)) * s.scale;
        V3 ly = here.local(axis(s.up)) * s.scale;
        V3 lz = here.local(axis(s.back)) * s.scale;
        const auto &t = s.shape->tris;
        auto at = [&](V3 p) { return base + lx * p.x + ly * p.y + lz * p.z; };
        // Rock and ice are closed bodies. Wind them outward in this frame (a
        // mirrored basis or an inward-wound model flips them) so contact can
        // tell inside from outside.
        const bool closed = !bark;
        const size_t flip =
            closed && (dot(lx, cross(ly, lz)) < 0.f) != (s.shape->volume < 0.f);
        for (size_t i = 0; i + 2 < t.size(); i += 3)
          addObstacleTri(localObstacles, at(t[i]), at(t[i + 1 + flip]),
                         at(t[i + 2 - flip]), bark, center, woodMargin, closed);
      });
  if (outNearTree)
    *outNearTree = hasTree;
}

} // namespace runner_obstacles

// Rising air over heated ground: columns a few hundred metres apart that
// swell and die over a quarter of an hour. `at` is a point of the datum
// sphere in metres. Returns the lift at the core's own height in m/s and,
// in `toCore`, the level offset to the nearest strong column.
inline float convection(Axis at, Axis up, double seconds, Axis &toCore) {
  constexpr double cell = 850;
  auto unitHash = [](uint32_t n) {
    return float(geology::hash(n) >> 8) * (1.f / 16777216.f);
  };
  double cx = std::floor(at.x / cell), cy = std::floor(at.y / cell),
         cz = std::floor(at.z / cell);
  float total = 0, best = 0;
  toCore = {0, 0, 0};
  for (int k = -1; k <= 1; ++k)
    for (int j = -1; j <= 1; ++j)
      for (int i = -1; i <= 1; ++i) {
        double x = cx + i, y = cy + j, z = cz + k;
        uint32_t seed = geology::hash(uint32_t(int64_t(x)) * 73856093u ^
                                      uint32_t(int64_t(y)) * 19349663u ^
                                      uint32_t(int64_t(z)) * 83492791u);
        Axis centre{(x + .15 + .7 * unitHash(seed + 1)) * cell,
                    (y + .15 + .7 * unitHash(seed + 2)) * cell,
                    (z + .15 + .7 * unitHash(seed + 3)) * cell};
        Axis off = centre - at;
        double rise = inner(off, up);
        // One layer of the lattice lies along the ground at any place.
        if (std::abs(rise) > .5 * cell)
          continue;
        off = off - up * rise;
        float reach = 95 + 85 * unitHash(seed + 4);
        float r2 = float(inner(off, off)) / (reach * reach);
        if (r2 > 9)
          continue;
        double age = seconds / (620. + 520. * unitHash(seed + 5)) +
                     unitHash(seed + 6);
        age -= std::floor(age);
        float life = float(easeStep(0., .14, age) * (1 - easeStep(.72, 1., age)));
        float lift = (2.4f + 2.6f * unitHash(seed + 7)) * life * std::exp(-r2);
        total += lift;
        if (lift > best) {
          best = lift;
          toCore = off;
        }
      }
  return total;
}

class PlanetRunner {
public:
  // Local heights stay between `low` and `high`, well above the tide line of
  // the Brackwater coast that TerrainHost warns about.
  static constexpr float home = 512, low = 128, high = 1536;
  static constexpr double range = 1500;
  static_assert(low > cliff_flight::sea + 64);
  // Air pressure falls by e in this many metres.
  inline static const float &scaleHeight = planet::world.seed.atmosphereScaleHeight;
  // Past this distance a wing casts no shadow worth drawing.
  static constexpr float shadowLimit = 96;

  cliff_flight::RunnerState state;
  RunnerAnchor anchor;

  // The ground and air around the animal at the last step.
  struct Surroundings {
    GroundColumn ground;
    geology::Sample province{};
    Air weather;
    double altitude = 0, clearance = 0;
    float density = 1;
    V3 wind{};           // local axes, m/s, the lift in y
    float ridge = 0, thermal = 0, storm = 0; // the parts of that lift
    float turbulence = 0; // 0 calm, 1 a storm cell
    float open = 1;       // 0 under a roof of rock, where the air is still
    float tilt = 0;       // how sharply the lift changes across the span
    V3 core{};            // level direction to the nearest thermal, planet axes
    float heating = 0;    // 0 night or sea, 1 noon over dry sand
    bool rock = false;    // bare rock underfoot, for the sound of the paws
    // How far the animal's shadow travels before it meets ground, rock or
    // water, and how much of that shadow is left when it does: a wing's
    // umbra narrows as it falls and is gone within a hundred metres.
    float shadowThrow = 0, shade = 1;
  } around;

  // Mist off the wing tips, about four metres of it. Node 0 rides the tip.
  struct Wisp {
    V3 position{};
    float strength = 0;
  };
  static constexpr int wisps = 24;
  static constexpr float wispSpacing = .18f;
  std::array<std::array<Wisp, wisps>, 2> ribbons{};
  // Spray thrown off the water, biome dust, mist, and rock/bark chips.
  struct Mote {
    enum Kind { Droplet, Dust, Mist, Chip };
    V3 position{}, velocity{};
    V3 tint{1.f, 1.f, 1.f};
    float age = 1, life = .6f, size = 0; // size is a radius in metres
    Kind kind = Droplet;
  };
  std::array<Mote, 256> motes{};

  // Streamed 3D collision triangles (basalt cliffs, boulders, emergent &
  // biosphere forest trees) in anchor-local metres around the runner.
  cliff_flight::ContactMesh localObstacles;
  V3 obstacleOrigin{1e9f, 1e9f, 1e9f};
  bool obstaclesReady = false;
  std::unique_ptr<EcosystemQuery> ecoQuery;
  const PlanetVoxels *voxelGround = nullptr;

  bool alive() const { return world != nullptr; }
  int64_t ticks() const { return tick; }
  double seconds() const { return double(tick) * cliff_flight::dt; }
  // How many times the anchor has moved.
  int anchors() const { return moves; }

  // Place the animal at `altitude` over `direction`, facing along `heading`.
  // Within a stride of the surface it stands, or floats; higher it is in
  // flight at `speed`. `seconds` is the planetary time it arrives at.
  void spawn(const RunnerWorld &in, Axis direction, Axis heading,
             double altitude, float speed = 10.5f, double seconds = 0) {
    using namespace cliff_flight;
    world = &in;
    direction = normalized(direction);
    GroundColumn c = world->column(direction, altitude + .3);
    bool flying = altitude > c.surface() + 1.2;
    if (!flying)
      altitude = c.wet() ? c.water + .14 : c.solid + RestRig::nominalHeight;
    anchor = RunnerAnchor::at(direction, heading, altitude - home);
    state = {};
    locomotion = {};
    ribbons = {};
    motes = {};
    tick = 0;
    seenPaws = draws = 0;
    moves = 0;
    mist = sprayDue = skidDue = climbDue = shakeDue = wetRunDue = landingReach = 0;
    around = {};
    invalidateObstacles(true);
    RunnerState &s = state;
    s.pos = {0, home, 0};
    s.tree = -1;
    s.frame = BodyFrame::fromYawPitchBank(0, 0, 0);
    Host host(*this);
    sense(seconds);
    ensureObstacles();
    const ContactMesh *obs = activeObstacles();
    if (flying) {
      s.contact = Contact::Air;
      s.surfaceKind = SurfaceKind::None;
      s.velocity = V3{0, -.1f, -1} * speed;
      s.speed = speed;
      s.pitch = s.bodyPitch = .04f;
      s.spread = 1;
      locomotion.solveAirLimbs(s, 0);
    } else if (c.wet()) {
      s.contact = Contact::Water;
      s.surfaceKind = SurfaceKind::Water;
      s.wetLevel = 1.f;
      s.frame = BodyFrame::fromYawPitchBank(0, .12f, 0);
      locomotion.solveAirLimbs(s, 0);
    } else {
      s.contact = Contact::Ground;
      s.surfaceKind = SurfaceKind::Ground;
      // If a 3D rock or root mesh sits at the spawn column, stand cleanly on
      // top of it rather than buried inside.
      if (obs) {
        float floorY = s.pos.y - RestRig::nominalHeight;
        float topY = floorY;
        bool topBark = false;
        if (obstacleTopAt(s.pos.x, s.pos.z, floorY - .5f, floorY + 18.f, topY,
                          topBark) &&
            topY > floorY + .02f) {
          s.pos.y = topY + RestRig::nominalHeight;
          s.surfaceKind = topBark ? SurfaceKind::Bark : SurfaceKind::Rock;
        }
      }
      locomotion.resetLimbs(s, obs);
    }
    updateWingtips(s);
    s.eye = s.pos + V3{.40f, .70f, 1.75f};
    s.look = s.pos + V3{0, .20f, -.80f};
    settleCamera();
  }

  // One 120 Hz tick. `seconds` is planetary time, which drives the weather.
  void step(cliff_flight::Input in, double seconds) {
    using namespace cliff_flight;
    if (!world)
      return;
    RunnerState &s = state;
    float time = float(tick) * dt;
    in.bank = std::isfinite(in.bank) ? clampUnit(in.bank) : 0.f;
    in.pitch = std::isfinite(in.pitch) ? clampUnit(in.pitch) : 0.f;
    {
      Host host(*this);
      sense(seconds);
      ensureObstacles();
      const ContactMesh *obs = activeObstacles();
      bool launch = in.beat && !s.beatHeld;
      s.beatHeld = in.beat;
      s.releaseTime = std::max(0.f, s.releaseTime - dt);
      s.lastCatch = std::max(0.f, s.lastCatch - dt);

      Contact prevContact = s.contact;
      if (s.contact == Contact::Water) {
        swim(in, time, launch);
      } else if (s.contact != Contact::Air) {
        // The wind the ears and the coat stand in.
        s.air = around.wind;
        locomotion.stepSurface(s, in, time, obs, launch);
        // Spawn takeoff downwash or wall-launch grit when leaving a surface.
        if (s.contact == Contact::Air) {
          if (prevContact == Contact::Bark) {
            spawnChips(s.pos - s.gripNormal * .12f, s.gripNormal,
                       s.surfaceKind == SurfaceKind::Bark, 8, .9f);
          } else if (prevContact == Contact::Ground) {
            V3 foot = s.pos - s.surfaceUp * RestRig::nominalHeight;
            if (!s.hopping) {
              // Coiled wing-powered takeoff downwash ring.
              for (int i = 0; i < 10; ++i) {
                float a = 2.f * pi * (float(i) + chance()) / 10.f;
                V3 rad{std::cos(a), 0.f, std::sin(a)};
                if (around.weather.rain > .25f || s.wetLevel > .45f)
                  droplet(foot + rad * .10f,
                          rad * (1.2f + .9f * chance()) +
                              V3{0, .6f + .8f * chance(), 0});
                else
                  puff(foot + rad * .10f, s.surfaceUp, 1.05f,
                       rad * (1.1f + .7f * chance()));
              }
            } else {
              // Compact terrestrial pounce-hop kick-off burst.
              for (int i = 0; i < 4; ++i)
                puff(foot - s.frame.forward * .08f, s.surfaceUp, .7f);
            }
          }
        }
        wade();
      }
      if (s.contact == Contact::Air) {
        locomotion.handleAirJump(s, in, time, launch);
        fly(in, time, launch);
      }

      // Update coat wetness from swimming, rain, water skimming, and drying.
      if (s.contact == Contact::Water) {
        s.wetLevel = 1.f;
      } else {
        float rain = around.weather.rain * around.open;
        if (rain > .05f) {
          float targetWet = std::min(1.f, rain * 1.15f);
          if (s.wetLevel < targetWet)
            s.wetLevel = std::min(targetWet, s.wetLevel + .15f * rain * dt);
        }
        if (s.contact == Contact::Air && s.skimSpray > .1f)
          s.wetLevel = std::min(1.f, s.wetLevel + .35f * s.skimSpray * dt);
        if (rain <= .05f) {
          float dryRate = s.contact == Contact::Air ? .055f : .022f;
          if (s.rig.life.x > .18f)
            dryRate += .55f * s.rig.life.x;
          s.wetLevel = std::max(0.f, s.wetLevel - dryRate * dt);
        }
      }

      if (s.contact == Contact::Air) {
        locomotion.solveAirLimbs(s, time);
      } else {
        if (s.contact == Contact::Water)
          locomotion.solveAirLimbs(s, time);
        // Wings fold and the flight terms run down, as on the coast.
        s.flapping = false;
        s.hopping = false;
        s.hopTime = 0.f;
        s.effort += (0.f - s.effort) * dt * 9.f;
        s.stroke = 0.f;
        s.braking += (0.f - s.braking) * dt * 7.f;
        s.wingSweep += (0.f - s.wingSweep) * dt * 10.f;
        s.separation += (0.f - s.separation) * dt * 8.f;
        s.groundEffect = s.skimSpray = 0.f;
        s.load = s.gustRoll = s.speed = 0.f;
        float catchHold = (s.contact == Contact::Bark && s.catchStage < .92f)
                              ? .96f
                              : .96f * ease((s.lastCatch - .10f) / .22f);
        float span = s.coil > 0.f ? .57f * ease(s.coil / RunnerState::coilTime)
                                  : catchHold;
        if (s.contact == Contact::Water)
          span = .22f; // half open on the water, ready for the stroke out
        // Shaking its coat the animal half lifts its wings.
        span = std::max(span, .13f * s.rig.life.z);
        s.spread += (span - s.spread) * dt * 14.f;
        s.rig.wingAero = {s.wingSweep, 0.f, 0.f};
        s.wingTrim += (0.f - s.wingTrim) * dt * 10.f;
        s.tailTurn +=
            (clampUnit(-s.rig.spine.x * .65f - in.bank * .35f) - s.tailTurn) *
            dt * 6.f;
      }
      updateWingtips(s);
      wake();
    }
    {
      // The camera keeps clear of water as well as of ground.
      Host host(*this, true);
      stepCamera(s, activeObstacles());
      clearCamera();
    }
    sound();
    ++tick;
    if (std::hypot(s.pos.x, s.pos.z) > range || s.pos.y < low || s.pos.y > high)
      recentre();
  }

  // Move the anchor under the animal. Called by step(); public so a test can
  // force it in mid-stride.
  void recentre() {
    using cliff_flight::RunnerState;
    RunnerState &s = state;
    float rise = std::round(s.pos.y - home);
    anchor.move(s.pos.x, s.pos.z, rise);
    V3 shift{-s.pos.x, -rise, -s.pos.z};
    for (V3 *p : {&s.pos, &s.eye, &s.look, &s.landingTarget, &s.wingTipL,
                  &s.wingTipR, &s.lastPawEvent.worldPos})
      *p = *p + shift;
    for (auto &limb : s.limbs)
      for (V3 *p : {&limb.worldGrip, &limb.swingStart, &limb.swingTarget})
        *p = *p + shift;
    for (auto &event : s.pawEvents)
      event.worldPos = event.worldPos + shift;
    for (auto &ribbon : ribbons)
      for (auto &wisp : ribbon)
        wisp.position = wisp.position + shift;
    for (auto &mote : motes)
      mote.position = mote.position + shift;
    locomotion.rebase(shift);
    invalidateObstacles(true);
    ++moves;
  }

  // Where the animal is on the planet, and the local axes there.
  using Pose = runner_obstacles::Pose;
  Pose pose() const {
    Pose p;
    anchor.frame(state.pos.x, state.pos.z, p.east, p.up, p.north);
    p.origin = p.up * (double(radius) + anchor.base + state.pos.y);
    return p;
  }
  Axis point(V3 local) const { return pose().point(local, state.pos); }
  double altitude() const { return anchor.base + state.pos.y; }
  // Least height of a local point above ground or water within `reach`
  // metres of it sideways. Negative beside a wall that stands higher.
  float room(V3 at, float reach) const {
    float least = 1e9f;
    for (auto [dx, dz] : {std::pair{0.f, 0.f},
                          {reach, 0.f},
                          {-reach, 0.f},
                          {0.f, reach},
                          {0.f, -reach}})
      least = std::min(least,
                       at.y - float(columnAt(at.x + dx, at.z + dz).surface() -
                                    anchor.base));
    return least;
  }
  // Vertical field of view of the chase camera: it opens with airspeed.
  float lens() const {
    using cliff_flight::ease;
    return .80f + .26f * ease(state.lensSpeed / 24.f) +
           .10f * ease((state.lensSpeed - 24.f) / 16.f);
  }
  // Relative air density at an altitude in metres.
  static float density(double altitude) {
    return planet::world.seed.atmosphereDensity * float(std::exp(-std::max(0., altitude) / scaleHeight) *
                 (1 - easeStep(26000., 35000., altitude / planet::world.heightRatio)));
  }

  // The air moving past a place: wind in planet axes without its vertical
  // part, and the lift in Surroundings. Public for tests and for a HUD.
  Surroundings airAt(Axis direction, double altitude, double clearance,
                     double seconds, Axis &windOut) const {
    Surroundings a;
    a.altitude = altitude;
    a.clearance = clearance;
    a.density = density(altitude);
    if (world->weather)
      a.weather = world->weather(direction, altitude, clearance, seconds);
    if (world->province)
      a.province = world->province(direction);
    // Uniform flow past a sphere: the axis of the wind laid flat on the
    // ground. It dies away only at the two points the axis passes through.
    Axis flat = world->wind - direction * inner(world->wind, direction);
    double aloft = 1 + .8 * easeStep(0., 3000., altitude);
    Axis wind = flat * (world->breeze * planet::world.seed.windScale * aloft *
                        (.55 + .45 * easeStep(0., 60., clearance)));
    if (dot(a.weather.u10, a.weather.u10) > 0 && a.weather.storm > .01f) {
      double share = easeStep(.01, .28, a.weather.storm);
      wind = wind * (1. - share) + axis(a.weather.u10) * (aloft * share);
    } else if (a.weather.storm > .01f) {
      int nearest = 0;
      float least = 1e9f;
      for (int i = 0; i < 4; ++i) {
        V3 c = vortexCenter(i, seconds), delta = direction.render() - c;
        float d = std::sqrt(dot(delta, delta)) * AirColumn::seaRadius /
                  vortices[i].radiusKm;
        if (std::abs(d - .32f) < least) {
          least = std::abs(d - .32f);
          nearest = i;
        }
      }
      Axis round = wedge(axis(vortexCenter(nearest, seconds)), direction);
      double size = std::sqrt(inner(round, round));
      if (size > 1e-9)
        wind = wind + round * (15. * a.weather.storm / size);
    }
    if (a.weather.dust > .01f)
      wind = wind + axis(dustFront(seconds).wind) * (13. * a.weather.dust);
    windOut = wind;

    // Ridge lift: air that meets rising ground goes up it. The lee sinks.
    double speed = std::sqrt(inner(wind, wind));
    if (world->relief && speed > .5 && clearance < 1500) {
      constexpr double reach = 90;
      Axis along = wind * (reach / (speed * radius));
      double slope = (world->relief(normalized(direction + along)) -
                      world->relief(normalized(direction - along))) /
                     (2 * reach);
      a.ridge = float(std::clamp(speed * slope * (slope > 0 ? 1. : .6), -5., 7.) *
                      std::exp(-std::max(0., clearance) / 420.));
    }
    // Thermals: the sun on dry ground, less through cloud, none over water.
    // A world that does not say what its ground is has none.
    float sun = dot(sunDirection(seconds), direction.render());
    float ground = !world->province    ? 0.f
                   : a.province.h < 0 ? .04f
                                      : std::clamp(.30f + .70f * a.province.dry -
                                                       .25f * a.province.wet,
                                                   .10f, 1.f);
    a.heating = std::clamp(1.6f * sun, 0.f, 1.f) * ground *
                (1 - .85f * std::min(1.f, a.weather.rain + .6f * a.weather.storm));
    float thermalEdge = 0;
    if (a.heating > .02f) {
      double top = 700 + 2300 * a.heating;
      double profile = easeStep(0., 60., clearance) *
                       (1 - easeStep(.7 * top, top, clearance));
      Axis toCore;
      float core = convection(direction * double(radius), direction, seconds,
                              toCore);
      a.thermal = a.heating * float(profile) * (core - .22f);
      // The wing nearer a core is lifted first.
      double away = std::sqrt(inner(toCore, toCore));
      if (away > 1 && core > .3f)
        thermalEdge = float(profile) * a.heating * core *
                      float(std::min(1., away / 120.));
      if (away > 1)
        a.core = (toCore * (1. / away)).render();
    }
    a.tilt = thermalEdge;
    // Storm cells and the head of a dust front throw air upward in bursts
    // sixty metres across.
    double pulse =
        .5 + .5 * std::sin(seconds * .9 + inner(direction, {1.7, .6, 2.3}) *
                                              (radius / 10.));
    a.storm = a.weather.storm * float(2.5 + 4.5 * pulse) +
              a.weather.dust * float(1.2 + 2.0 * pulse);
    if (planet::world.seed.stormIntensity != 1.f)
      a.storm *= planet::world.seed.stormIntensity;
    a.storm *= float(easeStep(0., 40., clearance));
    a.turbulence = std::min(
        1.5f, 1.1f * a.weather.storm + .9f * a.weather.dust +
                  .07f * std::abs(a.thermal) + .30f * std::max(0.f, -a.ridge));
    a.turbulence *= a.density;
    return a;
  }

private:
  const RunnerWorld *world = nullptr;
  const Geography *ecoGeography = nullptr;
  cliff_flight::LocomotionSolver locomotion;
  cliff_flight::ContactMesh localObstaclesAlt;
public:
  using ForestTree = runner_obstacles::ForestTree;
private:
  std::vector<ForestTree> forestTrees;
  Axis forestCenter{};
  bool nearTree = false;
  bool useAltObstacles = false;
  bool obstacleCacheBust = false;
  int64_t tick = 0;
  uint32_t seenPaws = 0, draws = 0;
  int moves = 0;
  double reference = 0; // altitude that picks the storey of a column
  Axis windAxis{0, 0, 0}, waterVelocity{};
  float mist = 0, sprayDue = 0;
  float skidDue = 0, climbDue = 0, shakeDue = 0, wetRunDue = 0;

  void invalidateObstacles(bool bustCache = true) {
    obstaclesReady = false;
    obstacleOrigin = {1e9f, 1e9f, 1e9f};
    if (bustCache)
      obstacleCacheBust = true;
  }
  const cliff_flight::ContactMesh *activeObstacles() const {
    const auto &mesh = useAltObstacles ? localObstaclesAlt : localObstacles;
    return mesh.faces.empty() ? nullptr : &mesh;
  }
  bool obstacleTopAt(float x, float z, float minY, float maxY, float &outY,
                     bool &outBark) const {
    const auto *obs = activeObstacles();
    if (!obs)
      return false;
    int cx = cliff_flight::ContactMesh::cell(x);
    int cz = cliff_flight::ContactMesh::cell(z);
    bool found = false;
    float bestY = minY;
    bool bestBark = false;
    for (int dx = -1; dx <= 1; ++dx)
      for (int dz = -1; dz <= 1; ++dz) {
        auto it = obs->cells.find({cx + dx, cz + dz});
        if (it == obs->cells.end())
          continue;
        for (unsigned idx : it->second) {
          const auto &f = obs->faces[idx];
          if (f.normal.y < .35f)
            continue;
          if (x < std::min({f.a.x, f.b.x, f.c.x}) - 1e-4f ||
              x > std::max({f.a.x, f.b.x, f.c.x}) + 1e-4f ||
              z < std::min({f.a.z, f.b.z, f.c.z}) - 1e-4f ||
              z > std::max({f.a.z, f.b.z, f.c.z}) + 1e-4f)
            continue;
          // 2D barycentric test in XZ.
          float d00 = f.b.x - f.a.x, d01 = f.c.x - f.a.x;
          float d10 = f.b.z - f.a.z, d11 = f.c.z - f.a.z;
          float det = d00 * d11 - d01 * d10;
          if (std::abs(det) < 1e-9f)
            continue;
          float px = x - f.a.x, pz = z - f.a.z;
          float u = (px * d11 - d01 * pz) / det;
          float v = (d00 * pz - px * d10) / det;
          if (u < -1e-4f || v < -1e-4f || u + v > 1.f + 1e-4f)
            continue;
          float y = f.a.y + u * (f.b.y - f.a.y) + v * (f.c.y - f.a.y);
          if (y >= minY && y <= maxY && (!found || y > bestY)) {
            found = true;
            bestY = y;
            bestBark = f.bark;
          }
        }
      }
    if (found) {
      outY = bestY;
      outBark = bestBark;
    }
    return found;
  }
public:
  using ObstacleRayHit = runner_obstacles::ObstacleRayHit;
  static ObstacleRayHit raycastContactMesh(const cliff_flight::ContactMesh *obs, V3 origin, V3 dir, float maxDist) {
    return runner_obstacles::raycastContactMesh(obs, origin, dir, maxDist);
  }
private:
  ObstacleRayHit raycastObstacles(V3 origin, V3 dir, float maxDist) const {
    return raycastContactMesh(activeObstacles(), origin, dir, maxDist);
  }
  uint64_t obstacleTerrainRevision = 0, forestRevision = 0, solidsRevision = 0;
  void ensureObstacles() {
    if (voxelGround && voxelGround->revision() != obstacleTerrainRevision) {
      invalidateObstacles();
      obstacleTerrainRevision = voxelGround->revision();
    }
    // A biome layer repopulated: its trunks and rocks may have entered range.
    if (solid_props::registry().revision() != solidsRevision) {
      invalidateObstacles();
      solidsRevision = solid_props::registry().revision();
    }
    using namespace cliff_flight;
    if (!world || !world->geography) {
      if (!localObstacles.faces.empty() || !localObstaclesAlt.faces.empty()) {
        localObstacles.faces.clear();
        localObstacles.cells.clear();
        localObstaclesAlt.faces.clear();
        localObstaclesAlt.cells.clear();
      }
      obstaclesReady = true;
      state.hasObstacles = false;
      return;
    }
    const auto &changes = world->geography->outpostChanges();
    if (forestRevision != changes.revision) {
      for (auto it = changes.history.rbegin();
           it != changes.history.rend() && it->revision > forestRevision; ++it) {
        if (it->intersects(forestCenter, 100.)) {
          forestCenter = {};
          invalidateObstacles();
          break;
        }
      }
      forestRevision = changes.revision;
    }
    if (obstaclesReady && length(state.pos - obstacleOrigin) <=
                              (nearTree ? runner_obstacles::woodReach - 4.f : 10.f))
      return;
    // Skip streaming far above any possible basalt colonnade or emergent tree.
    if (state.contact == Contact::Air && around.clearance > 180.) {
      localObstacles.faces.clear();
      localObstacles.cells.clear();
      localObstaclesAlt.faces.clear();
      localObstaclesAlt.cells.clear();
      obstacleOrigin = state.pos;
      obstaclesReady = true;
      obstacleCacheBust = false;
      useAltObstacles = false;
      state.hasObstacles = false;
      return;
    }
    if (!ecoQuery || ecoGeography != world->geography) {
      ecoQuery = std::make_unique<EcosystemQuery>(*world->geography);
      ecoGeography = world->geography;
      forestCenter = {};
    }
    rebuildObstacles();
  }
public:
  // Player and wild climbers use the same settled rock and trunk geometry.
  static void buildContactMesh(
      cliff_flight::ContactMesh &localObstacles, const Pose &here, V3 center,
      const Geography &geo, EcosystemQuery &query, bool detailed = false,
      const std::vector<ForestTree> *cachedTrees = nullptr,
      bool *outNearTree = nullptr, const PlanetVoxels *ground = nullptr) {
    runner_obstacles::build(localObstacles, here, center, geo, query, detailed, cachedTrees, outNearTree, 34., ground);
  }

private:
  void rebuildObstacles() {
    const Pose here = pose();
    Axis step = here.up - forestCenter;
    if (inner(step, step) * double(radius) * radius > 100.) {
      gatherForestTrees(*world->geography, here.up, forestTrees, runner_obstacles::woodReach);
      forestCenter = here.up;
    }
    buildContactMesh(localObstacles, here, state.pos, *world->geography,
                     *ecoQuery, false, &forestTrees, &nearTree, voxelGround);
    if (obstacleCacheBust) {
      useAltObstacles = !useAltObstacles;
      if (useAltObstacles)
        localObstaclesAlt = localObstacles;
      else {
        localObstaclesAlt.faces.clear();
        localObstaclesAlt.cells.clear();
      }
      obstacleCacheBust = false;
    } else if (useAltObstacles) {
      useAltObstacles = false;
      localObstaclesAlt.faces.clear();
      localObstaclesAlt.cells.clear();
    }
    obstacleOrigin = state.pos;
    obstaclesReady = true;
    state.hasObstacles = !localObstacles.faces.empty();
  }

public:
  // Intersect rigid bark in the tree's metre-space basis, including its grade and lean.
  static ObstacleRayHit barkContact(const ForestTree &tree, V3 origin, V3 direction, float reach, bool perchOnly = false) {
    return runner_obstacles::barkContact(tree, origin, direction, reach, perchOnly);
  }

  // Immutable tree sites outlive the smaller moving window of contact faces.
  static void gatherForestTrees(const Geography &geo, Axis dir,
                                std::vector<ForestTree> &forestTrees,
                                float woodMargin, float siteRadius = 0.f) {
    runner_obstacles::gatherForestTrees(geo, dir, forestTrees, woodMargin, siteRadius);
  }

private:
  // While one of these lives, the animal's engine stands on the planet.
  struct Host {
    cliff_flight::TerrainHost saved = cliff_flight::terrainHost;
    explicit Host(const PlanetRunner &runner, bool overWater = false) {
      cliff_flight::terrainHost = {overWater ? surfaceUnder : solidUnder,
                                   &runner};
    }
    ~Host() { cliff_flight::terrainHost = saved; }
    Host(const Host &) = delete;
  };
  GroundColumn columnAt(float x, float z) const {
    return world->column(anchor.direction(x, z), reference);
  }
  static float solidUnder(const void *self, float x, float z) {
    auto &runner = *static_cast<const PlanetRunner *>(self);
    return float(runner.columnAt(x, z).solid - runner.anchor.base);
  }
  static float surfaceUnder(const void *self, float x, float z) {
    auto &runner = *static_cast<const PlanetRunner *>(self);
    return float(runner.columnAt(x, z).surface() - runner.anchor.base);
  }
  float chance() { return outcrop_terrain::random01(++draws * 2654435761u); }

  void sense(double seconds) {
    auto &s = state;
    Axis direction = anchor.direction(s.pos.x, s.pos.z);
    double altitude = anchor.base + s.pos.y;
    reference = altitude + .3;
    GroundColumn ground = world->column(direction, reference);
    waterVelocity = {};
    if (world->movingWater && ground.wet() &&
        std::abs(altitude - ground.water) < 20.)
      world->movingWater(direction, altitude, seconds, ground.water,
                         waterVelocity);
    double clearance = altitude - ground.surface();
    // Weather moves slowly. Thirty looks a second is plenty.
    if (tick % 4 == 0) {
      Axis wind;
      Surroundings air = airAt(direction, altitude, clearance, seconds, wind);
      air.shadowThrow = around.shadowThrow;
      air.shade = around.shade;
      around = air;
      windAxis = wind;
      around.rock = around.province.belt > .45f;
    }
    around.ground = ground;
    around.altitude = altitude;
    around.clearance = clearance;
    // Shallow beach water (< 17 cm deep) remains walkable wading ground; deep
    // water is marked as seaLevel so locomotion treats it as open water.
    s.seaLevel = ground.water > -1e8
                     ? float(ground.water - anchor.base) - .17f
                     : -1e9f;
    Pose here = pose();
    V3 wind = here.local(windAxis);
    wind.y = around.ridge + around.thermal + around.storm;
    // Wind and weather stop at the mouth of a gallery.
    around.open = float(easeStep(8., 60., ground.ceiling - altitude));
    around.wind = wind * around.open;
    // Ten looks a second down the path of the animal's shadow. A cliff
    // beside it catches the shadow however far below the valley floor lies.
    if (tick % 12 == 0) {
      V3 sun = here.local(axis(sunDirection(seconds)));
      float reach = shadowLimit, last = 0;
      for (float t = .4f; sun.y > .02f && t < shadowLimit; last = t, t *= 1.7f) {
        V3 p = s.pos - sun * t;
        if (p.y > surfaceUnder(this, p.x, p.z))
          continue;
        for (int k = 0; k < 4; ++k) {
          float mid = .5f * (last + t);
          V3 q = s.pos - sun * mid;
          (q.y > surfaceUnder(this, q.x, q.z) ? last : t) = mid;
        }
        reach = t;
        break;
      }
      around.shadowThrow = reach;
    }
    float shade = 1 - cliff_flight::ease((around.shadowThrow - 14) / 70);
    around.shade = tick ? around.shade + (shade - around.shade) *
                                             cliff_flight::dt * 6
                        : shade;
  }

  // Afloat. A and D turn, W paddles, Space strikes out of the water.
  void swim(cliff_flight::Input in, float time, bool launch) {
    using namespace cliff_flight;
    RunnerState &s = state;
    float level = float(around.ground.water - anchor.base);
    if (launch) {
      s.velocity = s.forward() * 5.8f + V3{0, 4.4f, 0};
      s.pos.y = level + .30f;
      s.contact = Contact::Air;
      s.surfaceKind = SurfaceKind::None;
      s.hopping = false;
      s.hopTime = 0.f;
      s.tree = -1;
      s.releaseTime = .5f;
      s.phase = 0.f;
      s.flapping = true;
      s.spread = .75f;
      s.bodyYaw = s.yaw;
      s.bodyPitch = s.pitch = .2f;
      s.bank = s.rollRate = s.pitchRate = s.bodyPitchRate = 0;
      s.emitPawEvent(2, s.pos - V3{0, .12f, 0}, {0, 1, 0}, .7f,
                     SurfaceKind::Water, true);
      splash(s.pos - V3{0, .16f, 0}, 14, 1.f);
      return;
    }
    V3 want = s.forward() * (1.1f * std::max(0.f, in.pitch));
    auto flow = pose().local(waterVelocity);
    float target = level + .14f + .02f * std::sin(time * 3.1f);
    if (std::isfinite(around.ground.ceiling))
      target = std::min(target, float(around.ground.ceiling - anchor.base) - .22f);
    float vy = s.velocity.y +
               (20.f * (target - s.pos.y) + 7.f * (flow.y - s.velocity.y)) * dt;
    s.velocity = lerp(s.velocity, want + flow, 1 - std::exp(-dt * 4.f));
    s.velocity.y = vy;
    s.pos = s.pos + s.velocity * dt;

    s.yaw += in.bank * dt * 1.4f;
    s.bodyYaw +=
        std::remainder(s.yaw - s.bodyYaw, 2 * cliff_flight::pi) *
        (1.f - std::exp(-dt * 8.f));
    s.frame = BodyFrame::fromYawPitchBank(s.bodyYaw, .12f, 0.f);
    s.bank = s.pitch = 0;
    // Shoaling water: the paws find the bed and the animal walks out.
    if (around.ground.solid > around.ground.water - .10) {
      s.pos.y = float(around.ground.solid - anchor.base) +
                RestRig::nominalHeight;
      s.contact = Contact::Ground;
      s.surfaceKind = SurfaceKind::Ground;
      locomotion.beginLanding(s, s.velocity, SurfaceKind::Ground,
                              activeObstacles());
    }
  }

  // A walk that leads into water deep enough to lift the belly ends afloat.
  void wade() {
    using namespace cliff_flight;
    RunnerState &s = state;
    if (s.contact != Contact::Ground || !around.ground.wet())
      return;
    GroundColumn c = columnAt(s.pos.x, s.pos.z);
    if (c.water - c.solid < .17)
      return;
    s.contact = Contact::Water;
    s.surfaceKind = SurfaceKind::Water;
    s.tree = -1;
    s.velocity = s.velocity * .4f;
    s.coil = 0;
    s.mantling = false;
    s.yaw = s.bodyYaw;
    splash({s.pos.x, float(c.water - anchor.base), s.pos.z}, 8, .6f);
  }

  // Gliding flight, powered wingbeats, and ballistic pounce-hops/wall-leaps
  // with 3D cliff/boulder/tree collision and mid-air wall-catching.
  void fly(cliff_flight::Input in, float time, bool beatPressed) {
    using namespace cliff_flight;
    RunnerState &s = state;
    const ContactMesh *obs = activeObstacles();
    const float thin = around.density,
                rough = around.turbulence * around.open;
    s.surfaceKind = SurfaceKind::None;

    if (s.hopping) {
      s.hopTime += dt;
      // Seamlessly unfold into powered/gliding flight on sustained Space,
      // mid-hop re-press, or fast drop.
      if ((in.beat && s.hopTime > .16f) || (beatPressed && s.hopTime > .03f) ||
          s.velocity.y < -6.8f) {
        s.hopping = false;
        s.hopTime = 0.f;
        if (in.beat) {
          s.flapping = true;
          s.phase = 0.f;
        }
      }
    }

    float clearance = float(around.clearance);
    if (s.hopping) {
      // Ballistic terrestrial pounce-hop / wall-leap with subtle air-steer and
      // balance-flared wings.
      s.air = around.wind;
      V3 steerDir{};
      if (in.cameraRelative) {
        V3 cf{std::sin(in.cameraYaw), 0.f, -std::cos(in.cameraYaw)};
        V3 cr{std::cos(in.cameraYaw), 0.f, std::sin(in.cameraYaw)};
        steerDir = cf * in.pitch + cr * in.bank;
      } else {
        steerDir = s.forward() * in.pitch + s.right() * in.bank;
      }
      float smag = length(steerDir);
      if (smag > .05f) {
        V3 wantDir = steerDir * (1.f / std::max(smag, 1.f));
        V3 horiz{s.velocity.x, 0.f, s.velocity.z};
        if (length(horiz) < 7.5f || dot(horiz, wantDir) < 0.f)
          s.velocity = s.velocity + wantDir * (3.8f * dt);
        float wantYaw = std::atan2(wantDir.x, -wantDir.z);
        s.yaw += std::remainder(wantYaw - s.yaw, 2.f * pi) *
                 (1.f - std::exp(-5.5f * dt));
      }
      s.velocity.y -= 10.8f * (planet::world.gravity / 9.81f) * dt;
      s.velocity = s.velocity * (1.f - .18f * dt);
      s.speed = length(s.velocity - s.air);
      s.flapping = false;
      s.stroke = 0.f;
      s.effort += (0.f - s.effort) * dt * 12.f;
      float balanceSpread =
          .18f + .10f * std::clamp(std::abs(s.velocity.y) / 6.f +
                                       std::abs(in.bank) * .4f,
                                   0.f, 1.f);
      s.spread += (balanceSpread - s.spread) * dt * 14.f;
      s.braking += (float(in.flare) * .4f - s.braking) * dt * 10.f;
      s.wingSweep += (0.f - s.wingSweep) * dt * 12.f;
      s.separation += (0.f - s.separation) * dt * 10.f;
      s.load = s.gustRoll = s.groundEffect = s.skimSpray = 0.f;
      float horizSpeed = std::hypot(s.velocity.x, s.velocity.z);
      float arcPitch = std::clamp(
          std::atan2(s.velocity.y, std::max(1.8f, horizSpeed)) * .65f, -.55f,
          .55f);
      s.pitch += (arcPitch - s.pitch) * dt * 12.f;
      s.bodyPitch += (arcPitch - s.bodyPitch) * dt * 14.f;
      s.bank += (in.bank * .25f - s.bank) * dt * 10.f;
      s.bodyYaw += std::remainder(s.yaw - s.bodyYaw, 2.f * pi) *
                   (1.f - std::exp(-12.f * dt));
      s.frame = BodyFrame::fromYawPitchBank(s.bodyYaw, s.bodyPitch, s.bank);
      s.rig.wingAero = {0.f, 0.f, 0.f};
      s.wingTrim += (clampUnit(in.bank * .45f) - s.wingTrim) * dt * 10.f;
      s.tailTurn += (s.wingTrim * .5f - s.tailTurn) * dt * 6.f;
    } else {
      aero::stepBeat(s, in);

      // Gusts: three unrelated rates on each axis never repeat within a flight.
      auto gust = [&](float a, float b, float c) {
        return .5f * std::sin(time * a) + .3f * std::sin(time * b + 1.3f) +
               .2f * std::sin(time * c + 4.1f);
      };
      s.air = around.wind + V3{1.8f * gust(1.9f, 3.1f, 5.3f),
                               2.2f * gust(2.3f, 3.7f, 6.1f),
                               1.8f * gust(1.7f, 2.9f, 4.7f)} *
                                rough;
      V3 relative = s.velocity - s.air;
      s.speed = length(relative);
      V3 flow = safeUnit(relative, s.forward());
      V3 right = s.right();
      s.braking += (float(in.flare) - s.braking) * dt * 9.f;
      float tuck = !in.flare && !s.flapping ? ease((-in.pitch - .15f) / .43f) *
                                                  ease((s.speed - 9.f) / 4.f)
                                            : 0.f;
      s.wingSweep +=
          (tuck - s.wingSweep) * dt * (tuck > s.wingSweep ? 3.8f : 16.f);

      float flowPitch = std::asin(clampUnit(flow.y));
      // With a planet below there is room for a steeper dive than the inlet
      // allowed.
      float command =
          .015f + (in.pitch < 0 ? .92f : .60f) * in.pitch + .43f * s.braking;
      float trim =
          command + .11f * (flowPitch - command) - .12f * s.separation;
      float stiffness = 32.f + std::min(26.f, 1.7f * s.speed * std::sqrt(thin));
      s.pitchRate += ((trim - s.pitch) * stiffness -
                      1.55f * std::sqrt(stiffness) * s.pitchRate) *
                     dt;
      s.pitch += s.pitchRate * dt;
      float alpha = s.pitch - flowPitch;
      float stall = ease((alpha - .34f) / .47f);
      s.separation +=
          (stall - s.separation) * dt * (stall > s.separation ? 16.f : 8.f);

      // Lift that differs across the span rolls the animal away from it: the
      // edge of a thermal, and every gust of a storm.
      s.gustRoll = std::clamp(
          -.35f * around.tilt * around.open *
                  dot(pose().local(axis(around.core)), right) +
              rough * 1.5f * gust(4.3f, 7.9f, 11.3f),
          -1.6f, 1.6f);
      float rollTarget = 1.12f * in.bank + .46f * s.gustRoll;
      float buffet =
          (s.separation + .6f * rough) *
          (std::sin(time * 67.f) + .42f * std::sin(time * 91.f + .7f));
      s.rollRate += ((rollTarget - s.bank) * (19.f + 9.f * s.wingSweep) -
                     s.rollRate * 5.2f + 1.6f * buffet) *
                    dt;
      s.bank += s.rollRate * dt;
      float slip = dot(flow, right);
      s.yaw += (std::sin(s.bank) * std::min(s.load, 2.f) * planet::world.gravity /
                    std::max(4.f, s.speed) +
                slip * 1.8f) *
               dt;
      V3 across = safeUnit(cross(flow, {0, 1, 0}), right);
      V3 liftAxis = safeUnit(cross(across, flow) * std::cos(s.bank) +
                             across * std::sin(s.bank));

      // A wing within its own chord of a surface rides on the air it traps.
      // Water gives the cleanest cushion and throws spray.
      bool skimming = clearance > .16f && clearance < 1.35f;
      bool overWater = around.ground.wet();
      s.groundEffect = skimming ? ease((1.35f - clearance) / 1.19f) *
                                      (overWater ? 1.f : .7f)
                                : 0.f;
      s.skimSpray = skimming && overWater ? ease((.55f - clearance) / .39f) *
                                                ease((s.speed - 6.f) / 4.f)
                                          : 0.f;

      float lift = std::clamp(.64f + 3.1f * alpha, -.8f, 1.65f) *
                   (1.f - .65f * s.separation);
      float recovery = s.effort * std::max(0.f, -std::sin(s.phase));
      float q = .145f * thin * s.speed * s.speed;
      float parasitic =
          .077f * (1.f - .46f * s.wingSweep) * (1.f - .18f * recovery);
      float induced = .068f * lift * lift * (1.f - .36f * s.wingSweep) *
                      (1.f - .15f * s.groundEffect);
      float drag = parasitic + induced + .62f * s.separation + .86f * s.braking;
      float sail =
          q * lift * (1.f - .19f * s.wingSweep) * (1.f + .28f * s.groundEffect);
      // A stroke moves less air where the air is thin.
      float bite = std::sqrt(thin);
      float support = sail + 21.f * s.stroke * bite;
      s.load = std::max(0.f, support / planet::world.gravity);
      V3 acceleration = liftAxis * support - flow * (q * drag) +
                        s.forward() * (15.5f * s.stroke * bite) -
                        right * (slip * s.speed * .8f * thin) + V3{0, -planet::world.gravity, 0};
      s.velocity = s.velocity + acceleration * dt;
      float attitude = s.pitch + .34f * ease(s.releaseTime / .5f) +
                       .12f * s.effort * std::sin(s.phase - .45f);
      s.bodyPitchRate +=
          ((attitude - s.bodyPitch) * 195.f - s.bodyPitchRate * 17.f) * dt;
      s.bodyPitch += s.bodyPitchRate * dt;
      s.bodyYaw += std::remainder(s.yaw - s.bodyYaw, 2 * cliff_flight::pi) *
                   (1.f - std::exp(-13.f * dt));
      s.frame = BodyFrame::fromYawPitchBank(s.bodyYaw, s.bodyPitch, s.bank);
      s.rig.wingAero = {s.wingSweep,
                        std::clamp((s.load - .8f) * .65f, -.3f, 1.5f),
                        std::max(s.separation, std::min(1.f, .5f * rough))};
      s.wingTrim +=
          (clampUnit(.74f * in.bank + .36f * s.gustRoll) - s.wingTrim) * dt *
          10.f;
      s.tailTurn +=
          (s.wingTrim * .55f + s.bank * .60f - s.tailTurn) * dt * 4.1f;
      if (rough > .3f)
        s.cameraShake = std::max(s.cameraShake, .22f * (rough - .3f));
    }

    // Ground, cliff or trunk coming up ahead: ears, eyes and paws go to it first.
    V3 direction = safeUnit(s.velocity, s.forward());
    if (tick % 4 == 0) {
      float reach = 0.f;
      float bestDist = 4.f;
      if (obs) {
        auto rh = raycastObstacles(s.pos, direction, 4.f);
        if (rh.found && rh.normal.y >= -.25f) {
          s.landingTarget = rh.point;
          bestDist = rh.dist;
          reach = ease(1.f - rh.dist / 4.f);
        }
      }
      if (clearance < 6 && (direction.y < -.05f || in.flare || s.hopping))
        for (float d = .5f; d <= bestDist; d += .5f) {
          V3 p = s.pos + direction * d;
          float floor = surfaceUnder(this, p.x, p.z);
          if (p.y <= floor + .1f) {
            s.landingTarget = {p.x, floor, p.z};
            reach = columnAt(p.x, p.z).wet() ? 0.f : ease(1.f - d / 4.f);
            break;
          }
        }
      landingReach = reach;
    }
    s.landingAnticipation += (landingReach - s.landingAnticipation) * dt * 16.f;

    V3 next = s.pos + s.velocity * dt;
    V3 impact = s.velocity;
    float impactSpeed = length(impact);
    auto glance = [&](V3 normal) {
      s.velocity =
          (impact - normal * (1.22f * std::min(0.f, dot(impact, normal)))) *
          .86f;
      s.cameraShake = std::max(s.cameraShake, .5f);
      s.pos = s.pos + normal * .02f;
    };
    auto landBurst = [&](V3 at, V3 normal, SurfaceKind surf) {
      float strength = std::clamp(impactSpeed / 10.f, .25f, 1.f);
      int count = 5 + int(7.f * strength);
      for (int i = 0; i < count; ++i) {
        float a = 2.f * pi * (float(i) + chance()) / float(count);
        V3 tang = safeUnit(
            cross(normal, std::abs(normal.y) < .9f ? V3{0, 1, 0} : V3{1, 0, 0}),
            {1, 0, 0});
        V3 bitang = cross(normal, tang);
        V3 rad = tang * std::cos(a) + bitang * std::sin(a);
        if (around.weather.rain > .3f || s.wetLevel > .45f)
          droplet(at + normal * .02f,
                  rad * ((.6f + 1.1f * chance()) * strength) +
                      normal * ((.7f + 1.1f * chance()) * strength));
        else
          puff(at + rad * .06f, normal, .45f + .75f * strength,
               rad * ((.55f + .85f * chance()) * strength));
      }
      if (surf == SurfaceKind::Rock || surf == SurfaceKind::Bark)
        spawnChips(at, normal, surf == SurfaceKind::Bark,
                   4 + int(5.f * strength), .55f + .65f * strength);
    };

    // Test 3D basalt cliffs, boulders, emergent & biosphere trees first.
    if (obs) {
      float stepLen = length(next - s.pos);
      ContactMesh::Hit hit = obs->query(next, .155f);
      if (stepLen > 1e-4f) {
        auto rh = raycastObstacles(s.pos, direction, stepLen + .155f);
        if (rh.found && (!hit.found || rh.dist <= stepLen))
          hit = {rh.point, rh.normal, rh.bark, true};
      }
      if (hit.found) {
        if (dot(hit.normal, s.pos - hit.point) < 0.f)
          hit.normal = hit.normal * -1.f;
        V3 N = safeUnit(hit.normal, {0, 1, 0});
        SurfaceKind surf = hit.bark ? SurfaceKind::Bark : SurfaceKind::Rock;
        bool justReleased =
            s.releaseTime > .34f ||
            (s.releaseTime > 0.f && dot(impact, N) >= -.05f);
        if (!justReleased) {
          if (N.y >= .55f && dot(impact, N) < .5f) {
            // Walkable top of a boulder, basalt column, or branch.
            s.pos = hit.point + N * .16f;
            s.hopping = false;
            s.hopTime = 0.f;
            s.velocity = {};
            s.contact = Contact::Ground;
            s.surfaceKind = surf;
            s.tree = -1;
            locomotion.beginLanding(s, impact, surf, obs);
            landBurst(hit.point, N, surf);
            return;
          }
          bool canCatch =
              N.y >= -.25f &&
              (s.hopping || (in.flare && s.speed < 15.5f) ||
               (s.speed < 9.5f && dot(direction, N) < -.20f) ||
               (hit.bark && s.speed < 11.5f && dot(direction, N) < -.15f));
          if (canCatch) {
            s.pos = hit.point + N * .15f;
            s.hopping = false;
            s.hopTime = 0.f;
            s.tree = -1;
            s.surfaceKind = surf;
            s.contact = Contact::Bark;
            s.velocity = {};
            s.lastCatch = .45f;
            s.impact = std::clamp(impactSpeed / 11.f, .28f, 1.f);
            s.cameraShake = std::max(s.cameraShake, s.impact * .65f);
            s.gripNormal = N;
            s.yaw = std::atan2(-N.x, N.z);
            locomotion.beginBarkCatch(s, impact, hit.point, N, -1, obs);
            spawnChips(hit.point, N, hit.bark, 6 + int(6.f * s.impact),
                       .7f + .6f * s.impact);
            return;
          }
          // High-speed glancing impact or steep overhang deflection.
          s.emitPawEvent(0, hit.point, N, std::clamp(impactSpeed / 16.f, .3f, 1.f),
                         surf, false);
          spawnChips(hit.point, N, hit.bark, 5, .75f);
          s.pos = hit.point + N * .16f;
          glance(N);
          return;
        } else {
          // Moving away right after launch: push clear without re-grabbing.
          float pen = .155f - dot(next - hit.point, N);
          if (pen > 0.f)
            next = next + N * pen;
        }
      }
    }

    GroundColumn c = columnAt(next.x, next.z);
    float surface = float(c.surface() - anchor.base),
          roof = float(c.ceiling - anchor.base);
    if (next.y > roof - .14f) {
      if (next.y > roof + .4f) {
        // The face of the dike, met from the side.
        glance(safeUnit(V3{-impact.x, 0, -impact.z}, s.forward() * -1.f));
        return;
      }
      // Its soffit, or the roof of a gallery.
      next.y = roof - .14f;
      s.velocity.y = std::min(s.velocity.y, 0.f) - .6f;
      s.velocity = s.velocity * .92f;
      s.cameraShake = std::max(s.cameraShake, .35f);
    }
    if (next.y > surface + .16f) {
      s.pos = next;
      return;
    }
    if (c.wet()) {
      // Down on the water, which takes the speed in a length or two.
      s.pos = {next.x, surface + .16f, next.z};
      s.hopping = false;
      s.hopTime = 0.f;
      s.velocity = V3{impact.x, 0, impact.z} * .35f;
      s.contact = Contact::Water;
      s.surfaceKind = SurfaceKind::Water;
      s.wetLevel = 1.f;
      s.tree = -1;
      s.yaw = s.bodyYaw;
      s.cameraShake = std::max(s.cameraShake, .3f);
      splash({next.x, surface, next.z}, 10 + int(14 * ease(s.speed / 14.f)),
             .6f + .6f * ease(s.speed / 14.f));
      return;
    }
    auto land = [&](V3 at, float floor) {
      s.pos = {at.x, floor + .16f, at.z};
      s.hopping = false;
      s.hopTime = 0.f;
      s.velocity = {};
      s.contact = Contact::Ground;
      s.surfaceKind = SurfaceKind::Ground;
      s.tree = -1;
      locomotion.beginLanding(s, impact, SurfaceKind::Ground, obs);
      landBurst({at.x, floor, at.z}, loco::floorNormal(at.x, at.z),
                around.rock ? SurfaceKind::Rock : SurfaceKind::Ground);
    };
    if (surface + .16f - next.y < .5f &&
        loco::floorNormal(next.x, next.z).y >= .5f) {
      // Ground to run out the landing on.
      land(next, surface);
      return;
    }
    // The step ends inside rising ground. Find where the path met it.
    float clear = 0, sunk = 1;
    for (int k = 0; k < 9; ++k) {
      float mid = .5f * (clear + sunk);
      V3 p = lerp(s.pos, next, mid);
      (p.y > solidUnder(this, p.x, p.z) + .16f ? clear : sunk) = mid;
    }
    V3 met = lerp(s.pos, next, clear);
    float floor = solidUnder(this, met.x, met.z);
    V3 normal = loco::floorNormal(met.x, met.z);
    if (normal.y >= .5f && met.y - floor < .5f) {
      land(met, floor);
      return;
    }
    if (normal.y > .9f)
      normal = safeUnit(V3{-impact.x, 0, -impact.z}, s.forward() * -1.f);
    // Steep, vertical, or slightly overhanging cliff face: catchable when
    // flared, slow, or hopping.
    if (normal.y >= -.25f && met.y - floor < .8f &&
        (s.hopping || (in.flare && s.speed < 15.5f) ||
         (s.speed < 9.5f && dot(direction, normal) < -.20f))) {
      s.pos = met;
      s.hopping = false;
      s.hopTime = 0.f;
      s.tree = -1;
      s.surfaceKind = SurfaceKind::Rock;
      s.contact = Contact::Bark;
      s.velocity = {};
      s.lastCatch = .45f;
      s.impact = std::clamp(impactSpeed / 11.f, .28f, 1.f);
      s.cameraShake = s.impact * .65f;
      s.gripNormal = normal;
      s.yaw = std::atan2(-normal.x, normal.z);
      locomotion.beginBarkCatch(s, impact, {met.x, floor, met.z}, normal, -1,
                                obs);
      spawnChips({met.x, floor, met.z}, normal, false,
                 6 + int(6.f * s.impact), .7f + .6f * s.impact);
      return;
    }
    // Otherwise it glances off and flies on.
    s.emitPawEvent(0, met, normal, std::clamp(impactSpeed / 16.f, .3f, 1.f),
                   SurfaceKind::Rock, false);
    spawnChips(met, normal, false, 5, .75f);
    glance(normal);
  }

  // Keep the lens out of the ground between it and the animal, out of the
  // water and under any roof.
  void clearCamera() {
    using namespace cliff_flight;
    RunnerState &s = state;
    for (int k = 1; k <= 3; ++k) {
      V3 p = lerp(s.pos, s.eye, k / 3.f);
      float need = floorAt(p) + (k == 3 ? .24f : .08f) - p.y;
      if (need > 0)
        s.eye.y += need * 3.f / k;
    }
    float roof = float(columnAt(s.eye.x, s.eye.z).ceiling - anchor.base);
    s.eye.y = std::min(s.eye.y, roof - .25f);
  }
  // Run the boom to rest behind an animal that has just appeared.
  void settleCamera() {
    Host host(*this, true);
    V3 velocity = state.velocity;
    state.velocity = {};
    const auto *obs = activeObstacles();
    for (int i = 0; i < 360; ++i)
      cliff_flight::stepCamera(state, obs);
    state.velocity = state.cameraCarry = velocity;
    clearCamera();
  }

  // Biome-tinted soil/sand/ash colour for ground dust bursts.
  V3 biomeDustTint() const {
    const auto &p = around.province;
    V3 base{.50f, .41f, .31f};
    V3 sand{.74f, .57f, .38f};
    V3 loam{.30f, .24f, .17f};
    V3 basalt{.38f, .36f, .35f};
    V3 c = base + (sand - base) * std::clamp(p.dry, 0.f, 1.f);
    c = c + (loam - c) * std::clamp(p.wet, 0.f, 1.f);
    c = c + (basalt - c) * std::clamp(p.belt * .85f + (around.rock ? .4f : 0.f),
                                      0.f, 1.f);
    return c;
  }

  // Paws on bare rock click; on sand, soil and silt they thud; bark & rock
  // strikes throw splinters and grit.
  void sound() {
    using namespace cliff_flight;
    RunnerState &s = state;
    for (; seenPaws < s.pawEventCount; ++seenPaws) {
      auto &event = s.pawEvents[seenPaws % RunnerState::maxEvents];
      if (event.seq != seenPaws + 1)
        continue;
      if (event.surface == SurfaceKind::Ground) {
        Axis at = anchor.direction(event.worldPos.x, event.worldPos.z);
        if (around.ground.wet() && anchor.base + event.worldPos.y <= around.ground.water + .035)
          event.cover = PawCover::Splash;
        else if (world->snowpack && event.worldNormal.y > .68f &&
                 around.ground.ceiling > around.altitude + 20. && world->snowpack(at) > .025f)
          event.cover = PawCover::Snow;
        else {
          bool talus = false, basalt = around.rock, leafLitter = false;
          if (world->geography) {
            auto land = world->geography->terrain.ground({at.x, at.y, at.z}, 1.f);
            talus = land.trait.x > .25f;
            basalt = basalt && land.cover.y > .25f;
            leafLitter = !talus && !basalt && land.h > 1.f && land.h < 420.f &&
                         land.zone.x > .22f && land.cover.x < .25f;
          }
          if (talus)
            event.cover = PawCover::Scree;
          else if (basalt)
            event.cover = PawCover::Basalt;
          else if (around.province.wet > .32f || around.weather.rain > .18f)
            event.cover = PawCover::Mud;
          else if (leafLitter)
            event.cover = PawCover::LeafLitter;
        }
      } else if (event.surface == SurfaceKind::Rock && around.rock) {
        event.cover = PawCover::Basalt;
      }
      if (event.surface == SurfaceKind::Ground &&
          (around.rock || event.worldNormal.y < .8f))
        event.surface = SurfaceKind::Rock;
      if (event.seq == s.lastPawEvent.seq)
        s.lastPawEvent = event;
      if (event.surface == SurfaceKind::Bark ||
          event.surface == SurfaceKind::Rock) {
        if (event.impulse > .20f || event.isRelease) {
          int count =
              (event.isRelease ? 3 : 1) + int(3.f * event.impulse);
          spawnChips(event.worldPos, event.worldNormal,
                     event.surface == SurfaceKind::Bark, count,
                     .4f + .75f * event.impulse);
        }
      } else if (event.surface == SurfaceKind::Ground &&
                 !around.ground.wet() &&
                 (event.impulse > .25f || s.groundSpeed > 1.8f)) {
        if (around.weather.rain > .25f || s.wetLevel > .40f) {
          for (int i = 0, n = 1 + int(2.f * event.impulse); i < n; ++i)
            droplet(event.worldPos + event.worldNormal * .01f,
                    event.worldNormal * (.5f + .9f * chance()) -
                        s.velocity * .18f +
                        V3{(chance() - .5f) * .9f, .3f * chance(),
                           (chance() - .5f) * .9f});
        } else {
          float aridBoost = .55f + .65f * std::clamp(around.province.dry, 0.f, 1.f);
          int n = 1 + int(2.6f * event.impulse * aridBoost);
          for (int i = 0; i < n; ++i)
            puff(event.worldPos, event.worldNormal,
                 (.28f + .65f * event.impulse) * aridBoost);
        }
      }
      if (event.seq == s.lastPawEvent.seq)
        s.lastPawEvent.surface = event.surface;
    }
  }

  Mote &mote() {
    return *std::min_element(motes.begin(), motes.end(),
                             [](const Mote &a, const Mote &b) {
                               return a.life - a.age < b.life - b.age;
                             });
  }
  void droplet(V3 at, V3 velocity) {
    Mote &m = mote();
    m.position = at;
    m.velocity = velocity;
    m.tint = {1.05f, 1.08f, 1.10f};
    m.age = 0;
    m.life = .32f + .36f * chance();
    m.size = .0024f + .0038f * chance();
    m.kind = Mote::Droplet;
  }
  // One drop of spray, or now and then the mist that hangs where it broke.
  void spray(V3 at, V3 velocity) {
    Mote &m = mote();
    bool mist = chance() < .35f;
    m.position = at;
    m.velocity = velocity * (mist ? .45f : 1.f);
    m.tint = mist ? V3{.86f, .90f, .92f} : V3{1.05f, 1.08f, 1.10f};
    m.age = 0;
    m.life = mist ? .55f + .5f * chance() : .35f + .40f * chance();
    m.size = mist ? .06f + .08f * chance() : .0025f + .004f * chance();
    m.kind = mist ? Mote::Mist : Mote::Droplet;
  }
  void splash(V3 at, int count, float force) {
    for (int i = 0; i < 3 * count; ++i) {
      float turn = 2 * cliff_flight::pi * chance(), out = chance();
      spray(at + V3{.14f * out * std::cos(turn), .01f,
                    .14f * out * std::sin(turn)},
            state.velocity * (.15f + .25f * chance()) +
                V3{std::cos(turn), 0, std::sin(turn)} *
                    ((.4f + 1.6f * out) * force) +
                V3{0, (1.2f + 2.4f * chance()) * force, 0});
    }
  }
  void puff(V3 at, V3 normal, float force, V3 extraVel = {}) {
    Mote &m = mote();
    float turn = 2 * cliff_flight::pi * chance();
    float shade = .85f + .30f * chance();
    m.position = at + normal * .01f;
    m.velocity = V3{std::cos(turn), 0, std::sin(turn)} * (.35f * force) +
                 normal * ((.25f + .5f * chance()) * force) +
                 state.velocity * -.06f + extraVel;
    m.tint = biomeDustTint() * shade;
    m.age = 0;
    m.life = .52f + .48f * chance();
    m.size = .032f + .042f * chance();
    m.kind = Mote::Dust;
  }
  void spawnChips(V3 at, V3 normal, bool bark, int count, float force) {
    V3 n = cliff_flight::safeUnit(normal, {0, 1, 0});
    V3 tang = cliff_flight::safeUnit(
        cross(n, std::abs(n.y) < .9f ? V3{0, 1, 0} : V3{1, 0, 0}), {1, 0, 0});
    V3 bitang = cross(n, tang);
    V3 baseTint = bark ? V3{.11f, .065f, .038f}
                       : (around.province.dry > .5f ? V3{.18f, .13f, .09f}
                                                    : V3{.075f, .072f, .078f});
    for (int i = 0; i < count; ++i) {
      Mote &m = mote();
      float a = 2.f * cliff_flight::pi * chance();
      float spread = .4f + 1.1f * chance();
      V3 side = tang * std::cos(a) + bitang * std::sin(a);
      m.position = at + n * .012f + side * (.025f * chance());
      m.velocity = n * ((.55f + 1.35f * chance()) * force) +
                   side * (spread * force) +
                   V3{0.f, (.35f + .75f * chance()) * force, 0.f} -
                   state.velocity * .10f;
      m.tint = baseTint * (.75f + .50f * chance());
      m.age = 0.f;
      m.life = .30f + .38f * chance();
      m.size = (bark ? .0055f : .0042f) + .0055f * chance();
      m.kind = Mote::Chip;
    }
  }

  // What the animal leaves in the air, on cliffs, and on the water behind it.
  void wake() {
    using namespace cliff_flight;
    RunnerState &s = state;
    bool flying = s.contact == Contact::Air;
    // Tips shed mist under load, in a hard bank and at the bottom of a dive.
    // Damp air shows it sooner.
    float damp = .75f + .5f * std::min(1.f, around.province.wet +
                                                around.weather.rain);
    float target =
        flying && !s.hopping
            ? std::clamp((s.load - 1.25f) * .7f +
                             std::abs(s.bank) * s.speed * .022f +
                             ease((s.speed - 20.f) / 12.f) * .8f +
                             s.braking * .5f,
                         0.f, 1.f) *
                  ease((s.spread - .5f) / .4f) * damp * around.density
            : 0.f;
    mist += (target - mist) * (1 - std::exp(-dt * 14.f));
    float drawn = ease((mist - .10f) / .45f);
    std::array<V3, 2> tips{s.wingTipL, s.wingTipR};
    V3 drift = V3{around.wind.x, 0, around.wind.z} * .35f - V3{0, .12f, 0};
    for (int side = 0; side < 2; ++side) {
      auto &ribbon = ribbons[side];
      V3 tip = tips[side];
      // A fresh start leaves no streak across the scene.
      if (length(tip - ribbon[0].position) > 3.f)
        for (auto &wisp : ribbon)
          wisp = {tip, 0};
      // Wisps are shed at even spacing along the path, so the ribbon keeps
      // its length at any airspeed.
      for (int shed = 0; shed < 6; ++shed) {
        V3 gap = tip - ribbon[1].position;
        if (length(gap) <= wispSpacing)
          break;
        for (int i = wisps - 1; i > 1; --i)
          ribbon[i] = ribbon[i - 1];
        ribbon[1] = {ribbon[1].position + unit(gap) * wispSpacing,
                     drawn * (chance() < .25f ? .3f : .65f + .35f * chance())};
      }
      for (int i = 1; i < wisps; ++i) {
        ribbon[i].position = ribbon[i].position + drift * dt;
        ribbon[i].strength *= 1 - 3.4f * dt;
      }
      ribbon[0] = {tip, drawn};
    }

    // Skimming throws spray from under the body and the lower tip.
    float level = float(around.ground.water - anchor.base);
    sprayDue += s.skimSpray > .05f ? 260.f * s.skimSpray * dt : -sprayDue;
    for (; sprayDue >= 1; sprayDue -= 1) {
      float pick = chance();
      V3 source = pick < .5f ? s.pos : tips[pick < .75f ? 0 : 1];
      if (source.y - level > .45f)
        source = s.pos;
      float lift = .5f + .5f * s.skimSpray;
      spray({source.x + (chance() - .5f) * .12f, level + .01f,
             source.z + (chance() - .5f) * .12f},
            s.velocity * (.25f + .30f * chance()) +
                s.frame.right * ((chance() - .5f) * 2.6f * lift) +
                V3{0, (1.1f + 1.9f * chance()) * lift, 0});
    }

    // Hard braking and sharp turn skids kick up biome dust (or grit/droplets).
    if (s.contact == Contact::Ground && s.skidAmount > .35f &&
        !around.ground.wet()) {
      skidDue += 55.f * (s.skidAmount - .25f) * dt;
      for (; skidDue >= 1.f; skidDue -= 1.f) {
        int li = int(chance() * 4.f) & 3;
        const auto &limb = s.limbs[li];
        V3 at = limb.planted ? limb.worldGrip
                             : s.pos - s.surfaceUp * RestRig::nominalHeight;
        V3 n = limb.planted ? limb.gripNormal : s.surfaceUp;
        if (around.weather.rain > .25f || s.wetLevel > .40f)
          droplet(at + n * .01f,
                  s.velocity * .35f + n * (.7f + .8f * chance()) +
                      s.frame.right * ((chance() - .5f) * 1.4f));
        else
          puff(at, n, .55f + .65f * s.skidAmount, s.velocity * .22f);
        if (s.surfaceKind == SurfaceKind::Rock || around.rock)
          spawnChips(at, n, false, 1, .55f * s.skidAmount);
      }
    } else {
      skidDue = 0.f;
    }

    // Climbing claw drag sheds bark splinters / rock grit down the face.
    if (s.contact == Contact::Bark && s.climbSlide > .15f) {
      climbDue += 48.f * s.climbSlide * dt;
      for (; climbDue >= 1.f; climbDue -= 1.f) {
        int li = int(chance() * 4.f) & 3;
        const auto &limb = s.limbs[li];
        V3 at = limb.planted ? limb.worldGrip
                             : s.pos - s.gripNormal * .12f;
        V3 n = limb.planted ? limb.gripNormal : s.gripNormal;
        spawnChips(at, n, s.surfaceKind == SurfaceKind::Bark, 1,
                   .45f + .65f * s.climbSlide);
      }
    } else {
      climbDue = 0.f;
    }

    // Wet coat-shake flings a radial spray of water droplets off the fur.
    if (s.rig.life.x > .22f && s.wetLevel > .15f) {
      shakeDue += 160.f * s.rig.life.x * s.wetLevel * dt;
      for (; shakeDue >= 1.f; shakeDue -= 1.f) {
        float along = (chance() - .5f) * .34f;
        float theta = 2.f * pi * chance();
        V3 rad = s.frame.right * std::cos(theta) + s.frame.up * std::sin(theta);
        V3 tang =
            s.frame.right * -std::sin(theta) + s.frame.up * std::cos(theta);
        float whip = (1.5f + 2.3f * chance()) * s.rig.life.x;
        droplet(s.pos + s.frame.forward * along + rad * .075f,
                rad * (whip * .75f) + tang * (whip * .65f) +
                    V3{0.f, .45f * chance(), 0.f});
      }
    } else {
      shakeDue = 0.f;
    }

    // Wet-ground running throws occasional spray off the paws.
    if (s.contact == Contact::Ground && s.groundSpeed > 2.2f &&
        (s.wetLevel > .30f || around.weather.rain > .28f)) {
      float wetFactor = std::max(s.wetLevel, around.weather.rain);
      wetRunDue += 28.f * wetFactor * std::min(1.f, s.groundSpeed / 5.5f) * dt;
      for (; wetRunDue >= 1.f; wetRunDue -= 1.f) {
        V3 foot = s.pos - s.surfaceUp * RestRig::nominalHeight -
                  s.frame.forward * (.06f + .08f * chance()) +
                  s.frame.right * ((chance() - .5f) * .12f);
        droplet(foot + s.surfaceUp * .01f,
                s.velocity * -.25f + s.surfaceUp * (.6f + 1.0f * chance()) +
                    s.frame.right * ((chance() - .5f) * .9f));
      }
    } else {
      wetRunDue = 0.f;
    }

    for (auto &m : motes) {
      if (m.age >= m.life)
        continue;
      bool ballistic = m.kind == Mote::Droplet || m.kind == Mote::Chip;
      m.age += dt;
      // Drops and chips fall ballistically. Mist and dust hang and drift.
      m.velocity.y -= (ballistic ? planet::world.gravity : 1.2f) * dt;
      m.velocity = m.velocity * (1 - (ballistic ? .65f : 3.2f) * dt);
      m.position = m.position + m.velocity * dt;
      if (!ballistic)
        m.position = m.position + drift * (.6f * dt);
    }
  }

  float landingReach = 0;
};

} // namespace planet
