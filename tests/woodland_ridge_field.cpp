// RidgeField must return the very float the reference triangle scan returns:
// the perching animals read their height from it every frame.
#include "woodland_ridge_field.hpp"
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using planet::woodland::RidgeField;
using planet::woodland::ridgeTop;

void require(bool ok, const std::string &what) {
  if (!ok) throw std::runtime_error(what);
}

struct Builder {
  pbr_asset::Package pkg;
  std::mt19937 rng{20261207u};
  float pick(float lo, float hi) {
    return std::uniform_real_distribution<float>(lo, hi)(rng);
  }
  void triangle(V3 a, V3 b, V3 c) {
    for (V3 p : {a, b, c}) {
      pbr_asset::PbrVertex v;
      v.pos = p;
      pkg.indices.push_back(uint32_t(pkg.vertices.size()));
      pkg.vertices.push_back(v);
    }
  }
  void close(uint32_t part, uint32_t &firstIndex) {
    pbr_asset::Submesh sub;
    sub.partIndex = part;
    sub.firstIndex = firstIndex;
    sub.indexCount = uint32_t(pkg.indices.size()) - firstIndex;
    pkg.submeshes.push_back(sub);
    firstIndex = uint32_t(pkg.indices.size());
  }
};

// A fallen log: a bumpy half cylinder whose flanks stand near vertical, so
// the XZ projection of its side triangles thins out to slivers.
pbr_asset::Package logPackage() {
  Builder b;
  b.pkg.parts.resize(2);
  b.pkg.parts[0].pivot = {.31f, .07f, -.23f};
  b.pkg.parts[1].parentIndex = 0;
  b.pkg.parts[1].pivot = {.46f, .19f, .11f};
  uint32_t firstIndex = 0;
  const int rings = 48, sides = 40;
  auto at = [&](int i, int j) {
    float t = float(i) / rings, turn = 3.14159265f * float(j) / sides;
    float r = .32f + .05f * std::sin(9.f * t + 3.f * turn);
    return V3{-r * std::cos(turn), r * std::sin(turn), -1.6f + 3.2f * t};
  };
  for (int i = 0; i < rings; ++i)
    for (int j = 0; j < sides; ++j) {
      b.triangle(at(i, j), at(i + 1, j), at(i, j + 1));
      b.triangle(at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
    }
  b.close(0, firstIndex);
  // Loose chips of every shape and size, some far thinner than float can
  // resolve, some exactly degenerate, on the child part.
  for (int i = 0; i < 6000; ++i) {
    V3 a{b.pick(-.7f, .7f), b.pick(-.2f, .6f), b.pick(-2.f, 2.f)};
    float size = std::pow(10.f, b.pick(-4.f, -.3f));
    V3 e{b.pick(-size, size), b.pick(-size, size), b.pick(-size, size)};
    float thin = i % 3 == 0 ? std::pow(10.f, b.pick(-7.f, -1.f)) : 1.f;
    V3 f{e.x * b.pick(.2f, 1.4f) - e.z * thin, b.pick(-size, size),
         e.z * b.pick(.2f, 1.4f) + e.x * thin};
    if (i % 3 != 0)
      f = {b.pick(-size, size), b.pick(-size, size), b.pick(-size, size)};
    if (i % 97 == 0) f = e * 2.f;
    b.triangle(a, a + e, a + f);
  }
  // Vertical walls: no area at all on the XZ plane.
  for (int i = 0; i < 200; ++i) {
    V3 a{b.pick(-.5f, .5f), 0.f, b.pick(-1.5f, 1.5f)};
    V3 e{b.pick(-.1f, .1f), 0.f, b.pick(-.1f, .1f)};
    b.triangle(a, a + e, a + V3{0.f, .3f, 0.f});
  }
  b.close(1, firstIndex);
  // A coarser LOD that the field must ignore.
  b.triangle({-9, 50, -9}, {9, 50, -9}, {0, 50, 9});
  b.close(0, firstIndex);
  b.pkg.lods = {{0, 2}, {2, 1}};
  return b.pkg;
}

bool same(float a, float b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }
} // namespace

int main() {
  try {
    pbr_asset::Package pkg = logPackage();
    RidgeField field(pkg);
    require(field.size() > 9000, "the field holds the LOD0 triangles");
    require(field.unbounded() > 0 && field.unbounded() < field.size() / 4,
            "only the thin triangles are tested on every query");
    std::mt19937 rng(77u);
    auto pick = [&](float lo, float hi) {
      return std::uniform_real_distribution<float>(lo, hi)(rng);
    };
    auto parts = pkg.evaluateParts();
    size_t hits = 0, queries = 0;
    auto check = [&](float x, float z) {
      float want = ridgeTop(pkg, x, z), got = field.top(x, z);
      if (!same(want, got)) {
        char text[160];
        std::snprintf(text, sizeof(text), "ridge at (%.9g, %.9g): scan %.9g, field %.9g",
                      double(x), double(z), double(want), double(got));
        throw std::runtime_error(text);
      }
      hits += want > -1e5f;
      ++queries;
    };
    // Over and around the log, far outside it, and on its own vertices and
    // edges, where the inside test balances on rounding.
    for (int i = 0; i < 6000; ++i)
      check(pick(-1.2f, 1.9f), pick(-2.6f, 2.9f));
    for (int i = 0; i < 400; ++i)
      check(pick(-300.f, 300.f), pick(-300.f, 300.f));
    const auto &lod = pkg.lods.front();
    for (unsigned s = 0; s < lod.submeshCount; ++s) {
      const auto &sub = pkg.submeshes[lod.firstSubmesh + s];
      const auto &m = parts[sub.partIndex].e;
      for (unsigned k = sub.firstIndex; k < sub.firstIndex + sub.indexCount; k += 41) {
        V3 v = pkg.vertices[pkg.indices[k]].pos, w = pkg.vertices[pkg.indices[k - k % 3 + (k + 1) % 3]].pos;
        float x = m[0] * v.x + m[4] * v.y + m[8] * v.z + m[12];
        float z = m[2] * v.x + m[6] * v.y + m[10] * v.z + m[14];
        float x1 = m[0] * w.x + m[4] * w.y + m[8] * w.z + m[12];
        float z1 = m[2] * w.x + m[6] * w.y + m[10] * w.z + m[14];
        check(x, z);
        check(std::nextafter(x, 9.f), std::nextafter(z, -9.f));
        check(.5f * (x + x1), .5f * (z + z1));
      }
    }
    check(std::nanf(""), 0.f);
    check(1e30f, -1e30f);
    require(hits > 2000 && hits < queries, "queries land both on and off the log");
    std::printf("PASS: woodland_ridge_field (%zu triangles, %zu unbounded, %zu queries, %zu on the log)\n",
                field.size(), field.unbounded(), queries, hits);
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
