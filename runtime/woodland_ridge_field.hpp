#pragma once
#include "pbr_asset.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace planet::woodland {

// Sample highest LOD0 vertex Y at (lx, lz) for exact bird/beetle perching on logs.
// Scans every triangle: the reference that RidgeField must reproduce.
inline float ridgeTop(const pbr_asset::Package &pkg, float lx, float lz) {
  float best = -1e6f;
  auto parts = pkg.evaluateParts();
  const auto &lod = pkg.lods.front();
  for (unsigned s = 0; s < lod.submeshCount; ++s) {
    const auto &sub = pkg.submeshes[lod.firstSubmesh + s];
    const auto &m = parts[sub.partIndex].e;
    auto pt = [&](unsigned i) {
      V3 v = pkg.vertices[pkg.indices[i]].pos;
      return V3{m[0] * v.x + m[4] * v.y + m[8] * v.z + m[12],
                m[1] * v.x + m[5] * v.y + m[9] * v.z + m[13],
                m[2] * v.x + m[6] * v.y + m[10] * v.z + m[14]};
    };
    for (unsigned k = sub.firstIndex; k < sub.firstIndex + sub.indexCount; k += 3) {
      V3 a = pt(k), b = pt(k + 1) - a, d = pt(k + 2) - a;
      float det = b.x * d.z - b.z * d.x;
      if (std::abs(det) < 1e-9f) continue;
      float u = ((lx - a.x) * d.z - (lz - a.z) * d.x) / det;
      float v = (b.x * (lz - a.z) - b.z * (lx - a.x)) / det;
      if (u >= 0.f && v >= 0.f && u + v <= 1.f)
        best = std::max(best, a.y + u * b.y + v * d.y);
    }
  }
  return best;
}

// The LOD0 triangles of one package bucketed on the local XZ plane. A
// perching animal samples its host's ridge several times a frame, and a scan
// of every triangle for each sample cost about 390 ms a frame on the woodland
// floor. Each bucket keeps the very terms ridgeTop derives, and a triangle
// lies in every cell where its inside test can pass in float arithmetic, so
// top() returns the same float as ridgeTop() for every query.
class RidgeField {
  struct Triangle {
    V3 a, b, d;
    float det;
  };
  static constexpr int kCells = 64;
  std::vector<Triangle> triangles;
  // Buckets in compressed rows: order[first[c] .. first[c + 1]) for cell c.
  std::vector<uint32_t> first, order;
  // Triangles too thin on the XZ plane to bound, tested on every query.
  std::vector<uint32_t> everywhere;
  float lowX = 0.f, lowZ = 0.f, perX = 0.f, perZ = 0.f;

  // Monotone in value, so a padded triangle span always holds its own points.
  static int cellOf(float value, float low, float per) {
    float c = std::floor((value - low) * per);
    if (!(c > 0.f)) return 0;
    return c >= float(kCells - 1) ? kCells - 1 : int(c);
  }

public:
  explicit RidgeField(const pbr_asset::Package &pkg) {
    struct Span {
      float x0, x1, z0, z1;
    };
    std::vector<Span> spans;
    std::vector<uint32_t> bucketed;
    auto parts = pkg.evaluateParts();
    const auto &lod = pkg.lods.front();
    float highX = 0.f, highZ = 0.f;
    bool any = false;
    for (unsigned s = 0; s < lod.submeshCount; ++s) {
      const auto &sub = pkg.submeshes[lod.firstSubmesh + s];
      const auto &m = parts[sub.partIndex].e;
      auto pt = [&](unsigned i) {
        V3 v = pkg.vertices[pkg.indices[i]].pos;
        return V3{m[0] * v.x + m[4] * v.y + m[8] * v.z + m[12],
                  m[1] * v.x + m[5] * v.y + m[9] * v.z + m[13],
                  m[2] * v.x + m[6] * v.y + m[10] * v.z + m[14]};
      };
      for (unsigned k = sub.firstIndex; k < sub.firstIndex + sub.indexCount; k += 3) {
        V3 a = pt(k), p1 = pt(k + 1), p2 = pt(k + 2), b = p1 - a, d = p2 - a;
        float det = b.x * d.z - b.z * d.x;
        if (std::abs(det) < 1e-9f) continue;
        uint32_t id = uint32_t(triangles.size());
        triangles.push_back({a, b, d, det});
        float x0 = std::min({a.x, p1.x, p2.x}), x1 = std::max({a.x, p1.x, p2.x});
        float z0 = std::min({a.z, p1.z, p2.z}), z1 = std::max({a.z, p1.z, p2.z});
        float size = std::max(x1 - x0, z1 - z0);
        // The barycentric terms carry a rounding error near 1e-6 / shape,
        // where shape is the doubled area over the squared extent. A point
        // outside the triangle fails the test once it stands further off
        // than that error can reach: a quarter of the extent for a
        // well-shaped triangle, more as the shape thins. Past 0.0042 no
        // finite distance is safe.
        float shape = std::abs(det) / (size * size);
        float pad = size * std::max(.25f, 1e-4f / (shape * shape)) + 1e-3f;
        if (!(shape >= .0042f) || !std::isfinite(pad) || !std::isfinite(x0 + x1 + z0 + z1)) {
          everywhere.push_back(id);
          continue;
        }
        Span span{x0 - pad, x1 + pad, z0 - pad, z1 + pad};
        lowX = any ? std::min(lowX, span.x0) : span.x0;
        lowZ = any ? std::min(lowZ, span.z0) : span.z0;
        highX = any ? std::max(highX, span.x1) : span.x1;
        highZ = any ? std::max(highZ, span.z1) : span.z1;
        any = true;
        spans.push_back(span);
        bucketed.push_back(id);
      }
    }
    if (!any) return;
    perX = float(kCells) / std::max(highX - lowX, 1e-6f);
    perZ = float(kCells) / std::max(highZ - lowZ, 1e-6f);
    first.assign(size_t(kCells) * kCells + 1, 0u);
    auto visit = [&](const Span &span, auto &&cell) {
      int i0 = cellOf(span.x0, lowX, perX), i1 = cellOf(span.x1, lowX, perX);
      int j0 = cellOf(span.z0, lowZ, perZ), j1 = cellOf(span.z1, lowZ, perZ);
      for (int j = j0; j <= j1; ++j)
        for (int i = i0; i <= i1; ++i)
          cell(size_t(j) * kCells + size_t(i));
    };
    for (const Span &span : spans)
      visit(span, [&](size_t c) { ++first[c + 1]; });
    for (size_t c = 0; c + 1 < first.size(); ++c)
      first[c + 1] += first[c];
    order.resize(first.back());
    std::vector<uint32_t> cursor(first.begin(), first.end() - 1);
    for (size_t t = 0; t < spans.size(); ++t)
      visit(spans[t], [&](size_t c) { order[cursor[c]++] = bucketed[t]; });
  }

  float top(float lx, float lz) const {
    float best = -1e6f;
    auto test = [&](const Triangle &t) {
      float u = ((lx - t.a.x) * t.d.z - (lz - t.a.z) * t.d.x) / t.det;
      float v = (t.b.x * (lz - t.a.z) - t.b.z * (lx - t.a.x)) / t.det;
      if (u >= 0.f && v >= 0.f && u + v <= 1.f)
        best = std::max(best, t.a.y + u * t.b.y + v * t.d.y);
    };
    const uint32_t *thin = everywhere.data(), *thinEnd = thin + everywhere.size();
    const uint32_t *cell = nullptr, *cellEnd = nullptr;
    if (!first.empty()) {
      size_t c = size_t(cellOf(lz, lowZ, perZ)) * kCells + size_t(cellOf(lx, lowX, perX));
      cell = order.data() + first[c];
      cellEnd = order.data() + first[c + 1];
    }
    // Both lists ascend, so this visits triangles in the reference's order.
    while (thin != thinEnd || cell != cellEnd) {
      if (cell == cellEnd || (thin != thinEnd && *thin < *cell))
        test(triangles[*thin++]);
      else
        test(triangles[*cell++]);
    }
    return best;
  }
  size_t unbounded() const { return everywhere.size(); }
  size_t size() const { return triangles.size(); }
};

} // namespace planet::woodland
