#pragma once
#include "tree_bundle.hpp"
#include <cstring>
#include <list>
#include <png.h>
#include <unordered_map>

namespace planet::crown {
constexpr int side = 32, brickSide = 4, directorySize = 512, brickWords = 98;
constexpr size_t maxBytes =
    (directorySize + brickWords * directorySize) * sizeof(uint32_t);
static_assert(maxBytes < 256 * 1024);
struct Volume {
  float radius = 0, bottom = 0, top = 0;
  std::vector<uint32_t> words;
  unsigned occupied = 0;
};

struct LeafPigment {
  unsigned width = 0, height = 0;
  std::vector<uint8_t> pixels;
  explicit LeafPigment(const std::filesystem::path &path) {
    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    if (!png_image_begin_read_from_file(&image, path.string().c_str()))
      return;
    image.format = PNG_FORMAT_RGB;
    pixels.resize(PNG_IMAGE_SIZE(image));
    width = image.width;
    height = image.height;
    if (!png_image_finish_read(&image, nullptr, pixels.data(), 0, nullptr))
      throw std::runtime_error("Cannot decode leaf pigment " + path.string());
    png_image_free(&image);
  }
  V3 sample(float u, float v) const {
    if (pixels.empty())
      return {.095f, .22f, .07f};
    unsigned x = std::min(width - 1, unsigned((u - std::floor(u)) * width));
    unsigned y =
        std::min(height - 1, unsigned((1 - v + std::floor(v)) * height));
    const auto *p = pixels.data() + 3 * (size_t(y) * width + x);
    auto linear = [](uint8_t c) { return std::pow(c / 255.f, 1.9f); };
    V3 dye{linear(p[0]), linear(p[1]), linear(p[2])};
    float grey = dot(dye, {.26f, .60f, .14f});
    return dye * .76f + V3{grey, grey, grey} * .24f;
  }
};
// Clip each source triangle to its voxel boxes. Accumulating area (rather
// than vertex hits) handles tiny leaves and long triangles at the same scale.
inline Volume cook(const tree_bundle::Bundle &tree,
                   const LeafPigment *pigment = nullptr) {
  Volume out;
  if (tree.sites.empty())
    return out;
  const auto &site = tree.sites.front();
  auto draw = site.levels[0];
  auto vertex = [&](int i) -> const Vertex & {
    return tree.vertices[draw.firstVertex + tree.indices[draw.firstIndex + i]];
  };
  float normalize = 1.f / site.high.y;
  for (int i = 0; i < draw.count; ++i) {
    V3 p = vertex(i).pos * normalize;
    out.radius = std::max({out.radius, std::abs(p.x), std::abs(p.z)});
    out.bottom = std::min(out.bottom, p.y);
    out.top = std::max(out.top, p.y);
  }
  if (!(out.radius > 0 && out.top > out.bottom))
    return out;
  auto grid = [&](V3 p) {
    p = p * normalize;
    return V3{16 + 16 * p.x / out.radius,
              32 * (p.y - out.bottom) / (out.top - out.bottom),
              16 + 16 * p.z / out.radius};
  };
  struct Mass {
    float leaf = 0, wood = 0;
    V3 normal{}, pigment{};
  };
  std::vector<Mass> cells(side * side * side);
  auto component = [](V3 p, int k) {
    return k == 0 ? p.x : k == 1 ? p.y : p.z;
  };
  for (int i = 0; i < draw.count; i += 3) {
    V3 a = grid(vertex(i).pos), b = grid(vertex(i + 1).pos),
       c = grid(vertex(i + 2).pos);
    V3 normal = unit(cross(vertex(i + 1).pos - vertex(i).pos,
                           vertex(i + 2).pos - vertex(i).pos));
    bool leaf = int(vertex(i).kind) == 55;
    V3 dye = leaf ? V3{.095f, .22f, .07f} : V3{.120f, .085f, .055f};
    if (leaf && pigment) {
      // Triangles in the source bundle preserve their scanned blade UVs.
      const auto &v0 = vertex(i), &v1 = vertex(i + 1), &v2 = vertex(i + 2);
      dye = pigment->sample((v0.u + v1.u + v2.u) / 3, (v0.v + v1.v + v2.v) / 3);
    }
    int lo[3], hi[3];
    for (int k = 0; k < 3; ++k) {
      lo[k] =
          std::clamp(int(std::floor(std::min(
                         {component(a, k), component(b, k), component(c, k)}))),
                     0, 31);
      hi[k] =
          std::clamp(int(std::floor(std::max(
                         {component(a, k), component(b, k), component(c, k)}))),
                     0, 31);
    }
    for (int z = lo[2]; z <= hi[2]; ++z)
      for (int y = lo[1]; y <= hi[1]; ++y)
        for (int x = lo[0]; x <= hi[0]; ++x) {
          std::array<V3, 12> poly{a, b, c}, next;
          int n = 3, base[] = {x, y, z};
          for (int plane = 0; plane < 6 && n >= 3; ++plane) {
            int k = plane / 2, count = 0;
            auto dist = [&](V3 p) {
              float d = component(p, k) - base[k];
              return plane % 2 ? 1 - d : d;
            };
            for (int j = 0; j < n; ++j) {
              V3 u = poly[j], v = poly[(j + 1) % n];
              float du = dist(u), dv = dist(v);
              if (du >= 0)
                next[count++] = u;
              if ((du < 0 && dv > 0) || (du > 0 && dv < 0))
                next[count++] = u + (v - u) * (du / (du - dv));
            }
            std::copy_n(next.begin(), count, poly.begin());
            n = count;
          }
          V3 areaVector{};
          for (int j = 1; j + 1 < n; ++j)
            areaVector =
                areaVector + cross(poly[j] - poly[0], poly[j + 1] - poly[0]);
          float area = .5f * std::sqrt(dot(areaVector, areaVector));
          auto &m = cells[x + 32 * y + 1024 * z];
          (leaf ? m.leaf : m.wood) += area;
          m.normal = m.normal + normal * area;
          m.pigment = m.pigment + dye * area;
        }
  }
  out.words.resize(directorySize);
  auto byte = [](float f) {
    return uint32_t(std::round(255 * std::clamp(f, 0.f, 1.f)));
  };
  for (unsigned b = 0; b < directorySize; ++b) {
    uint32_t off = 0;
    for (unsigned v = 0; v < 64; ++v) {
      int x = 4 * (b % 8) + v % 4, y = 4 * (b / 8 % 8) + v / 4 % 4,
          z = 4 * (b / 64) + v / 16;
      const auto &m = cells[x + 32 * y + 1024 * z];
      float area = m.leaf + m.wood;
      if (area <= 1e-7f)
        continue;
      if (!off) {
        out.words[b] = off = uint32_t(out.words.size());
        out.words.resize(off + brickWords);
      }
      ++out.occupied;
      out.words[off + v / 32] |= 1u << (v % 32);
      V3 color = m.pigment * (1 / area), n = unit(m.normal);
      // Six bytes per voxel: RGB565, octahedral normal, extinction,
      // leaf fraction (transmission tint), and normal coherence.
      uint32_t rgb = (byte(color.x) >> 3) | ((byte(color.y) >> 2) << 5) |
                     ((byte(color.z) >> 3) << 11);
      float norm = std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
      n = norm > 0 ? n * (1 / norm) : V3{0, 1, 0};
      if (n.z < 0)
        n = {std::copysign(1 - std::abs(n.y), n.x),
             std::copysign(1 - std::abs(n.x), n.y), 0};
      out.words[off + 2 + v] =
          rgb | (byte(.5f + .5f * n.x) << 16) | (byte(.5f + .5f * n.y) << 24);
      unsigned medium =
          std::max(1u, byte(1 - std::exp(-area))) |
          ((byte(m.leaf / area) >> 4) << 8) |
          ((byte(std::sqrt(dot(m.normal, m.normal)) / area) >> 4) << 12);
      out.words[off + 66 + v / 2] |= medium << (16 * (v % 2));
    }
  }
  return out;
}

struct PageCache {
  static constexpr int pageBytes = 8 * 8 * 32 * 4, budget = 64 * 1024 * 1024,
                       slots = budget / pageBytes;
  struct Entry {
    int slot;
    bool fresh;
  };
  explicit PageCache(unsigned capacity = slots) : capacity(capacity) {
    if (!capacity || capacity > slots)
      throw std::invalid_argument("Invalid crown page capacity");
  }
  PageCache(const PageCache &) = delete;
  Entry touch(uint64_t key) {
    auto existing = pages.find(key);
    if (existing != pages.end()) {
      used.splice(used.begin(), used, existing->second);
      int slot = existing->second->second;
      bool stale = dirty[slot];
      dirty[slot] = false;
      return {slot, stale};
    }
    int slot = int(pages.size());
    if (pages.size() == capacity) {
      slot = used.back().second;
      pages.erase(used.back().first);
      used.pop_back();
      ++evictions;
    }
    used.emplace_front(key, slot);
    pages.emplace(key, used.begin());
    dirty[slot] = false;
    return {slot, true};
  }
  template <class Predicate> void invalidate(Predicate affected) {
    for (const auto &page : used)
      if (affected(page.first))
        dirty[page.second] = true;
  }
  void reset() {
    pages.clear();
    used.clear();
  }
  size_t size() const { return pages.size(); }
  unsigned evictions = 0;

private:
  unsigned capacity;
  std::array<bool, slots> dirty{};
  std::list<std::pair<uint64_t, int>> used;
  std::unordered_map<uint64_t, decltype(used)::iterator> pages;
};
} // namespace planet::crown
