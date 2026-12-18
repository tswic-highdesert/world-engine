#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

// The ground the globe pass rasterises, rebuilt on the CPU from one baked
// tile. Navigation asks the terrain field for every octave of relief; the mesh
// is a 48-cell grid over a 128-texel bake that keeps only what its texels can
// carry, and each vertex averages the texels it stands for. Near the eye the
// two differ by centimetres, which is enough to bury or float anything a few
// centimetres tall that was stood on the field. Standing it on the triangle
// the frame draws needs the same heights the vertex shader reads, in the same
// order: tileLookup() and meshHeight() in globeVertexBody
// (runtime/planet_surface_shaders.hpp) and the grid Surface::grid() builds
// (runtime/planet_surface.hpp). Keep this file in step with both.
namespace planet::drawn_ground {

inline constexpr int kTileTexels = 128; // TileCache::resolution
inline constexpr int kMeshCells = 48;   // Surface::cells
inline constexpr int kMeshRow = kMeshCells + 1;

// One GL_LINEAR, GL_CLAMP_TO_EDGE read of a baked height layer. `x` and `y`
// count texels from the centre of the first one.
inline float filteredTexel(const float *texels, float x, float y) {
  x = std::clamp(x, 0.f, float(kTileTexels - 1));
  y = std::clamp(y, 0.f, float(kTileTexels - 1));
  const int i = std::min(int(x), kTileTexels - 2), j = std::min(int(y), kTileTexels - 2);
  const float fx = x - float(i), fy = y - float(j);
  const float *row = texels + j * kTileTexels + i;
  const float a = row[0] + (row[1] - row[0]) * fx;
  const float b = row[kTileTexels] + (row[kTileTexels + 1] - row[kTileTexels]) * fx;
  return a + (b - a) * fy;
}

// Where a leaf reads its heights: all of its own bake, or the corner of an
// ancestor's that covers it while its own waits for a slot (Instance::window).
struct Window {
  float x = 0.f, y = 0.f, scale = 1.f;
};

// meshHeight(): the height the vertex shader gives grid vertex (i, j). Each
// vertex is a 3x3 tent over the texels within three quarters of a mesh
// interval. On a tile edge the tent runs along that edge only.
inline float vertexHeight(const float *texels, int i, int j, const Window &window = {}) {
  constexpr float step = 1.f / kMeshCells;
  const float gx = float(i) / kMeshCells, gy = float(j) / kMeshCells;
  const float reachX = gx > .001f && gx < .999f ? .75f * step : 0.f;
  const float reachY = gy > .001f && gy < .999f ? .75f * step : 0.f;
  float sum = 0.f;
  for (int dj = -1; dj <= 1; ++dj)
    for (int di = -1; di <= 1; ++di) {
      // tileLookup() maps the unit square onto texel centres 0 to 127.
      const float sx = (window.x + (gx + float(di) * reachX) * window.scale) * float(kTileTexels - 1);
      const float sy = (window.y + (gy + float(dj) * reachY) * window.scale) * float(kTileTexels - 1);
      sum += float((2 - std::abs(di)) * (2 - std::abs(dj))) * filteredTexel(texels, sx, sy);
    }
  return sum * (1.f / 16.f);
}

struct Sample {
  float height = 0.f; // metres above the datum, on the drawn triangle
  // Fall of that triangle: metres of height per unit of face coordinate.
  float slopeU = 0.f, slopeV = 0.f;
};

// The mesh of one leaf of the quadtree: the square of a cube face it covers
// and the height of each of its 49 x 49 vertices.
struct Patch {
  int face = -1;
  double u = 0., v = 0., span = 0.;
  std::array<float, kMeshRow * kMeshRow> heights{};

  // `texels` is the 128 x 128 layer the leaf samples, row by row.
  void build(int leafFace, double leafU, double leafV, double leafSpan, const float *texels,
             const Window &window = {}) {
    face = leafFace;
    u = leafU;
    v = leafV;
    span = leafSpan;
    for (int j = 0; j < kMeshRow; ++j)
      for (int i = 0; i < kMeshRow; ++i)
        heights[size_t(j * kMeshRow + i)] = vertexHeight(texels, i, j, window);
  }

  bool contains(int atFace, double atU, double atV) const {
    return atFace == face && atU >= u && atU <= u + span && atV >= v && atV <= v + span;
  }

  // The triangle over one point of the face. Surface::grid() turns the
  // diagonal from quad to quad, so the split depends on the cell's parity.
  // Heights run straight along the face between vertices: on a 0.4 m triangle
  // of a 600 km globe that is the flat triangle to well under a micrometre.
  Sample sample(double atU, double atV) const {
    const double gx = std::clamp((atU - u) / span * kMeshCells, 0., double(kMeshCells));
    const double gy = std::clamp((atV - v) / span * kMeshCells, 0., double(kMeshCells));
    const int i = std::min(int(gx), kMeshCells - 1), j = std::min(int(gy), kMeshCells - 1);
    const float fx = float(gx - i), fy = float(gy - j);
    const float *p = heights.data() + j * kMeshRow + i;
    const float a = p[0], b = p[1], c = p[kMeshRow], d = p[kMeshRow + 1];
    float du, dv, h;
    if ((i + j) & 1) {
      // Diagonal from (i+1, j) to (i, j+1).
      if (fx + fy <= 1.f) {
        du = b - a;
        dv = c - a;
        h = a + du * fx + dv * fy;
      } else {
        du = d - c;
        dv = d - b;
        h = d - du * (1.f - fx) - dv * (1.f - fy);
      }
    } else {
      // Diagonal from (i, j) to (i+1, j+1).
      if (fx >= fy) {
        du = b - a;
        dv = d - b;
      } else {
        du = d - c;
        dv = c - a;
      }
      h = a + du * fx + dv * fy;
    }
    const float perUnit = float(double(kMeshCells) / span);
    return {h, du * perUnit, dv * perUnit};
  }

  struct Normal {
    float x = 0.f, y = 0.f, z = 0.f;
  };
  // The outward unit normal of that triangle in the planet's frame.
  // `direction(u, v)` is the chart of this face (cubeAxis): the unit vector
  // from the planet's centre, with double members x, y and z.
  template <class Chart>
  Normal normal(const Sample &at, double atU, double atV, double radius, Chart &&direction) const {
    // Two more points on the plane of the triangle, centimetres away.
    constexpr double reach = 1e-7;
    const auto o = direction(atU, atV), a = direction(atU + reach, atV),
               b = direction(atU, atV + reach);
    const double r = radius + double(at.height);
    const double ra = r + double(at.slopeU) * reach, rb = r + double(at.slopeV) * reach;
    const double ax = a.x * ra - o.x * r, ay = a.y * ra - o.y * r, az = a.z * ra - o.z * r;
    const double bx = b.x * rb - o.x * r, by = b.y * rb - o.y * r, bz = b.z * rb - o.z * r;
    double nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
    const double out = nx * o.x + ny * o.y + nz * o.z;
    const double k = (out < 0. ? -1. : 1.) / std::sqrt(nx * nx + ny * ny + nz * nz);
    return {float(nx * k), float(ny * k), float(nz * k)};
  }
};

} // namespace planet::drawn_ground
