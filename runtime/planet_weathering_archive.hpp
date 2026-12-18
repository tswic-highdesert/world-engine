#pragma once
#include "planet_voxels.hpp"
#include "planet_weathering_field.hpp"
#include <map>
#include <memory>

namespace planet::weathering {
struct Rect {
  int x = 0, y = 0, w = 0, h = 0;
  bool empty() const { return w <= 0 || h <= 0; }
};

inline Rect overlap(Rect a, Rect b) {
  int x = std::max(a.x, b.x), y = std::max(a.y, b.y);
  return {x, y, std::max(0, std::min(a.x + a.w, b.x + b.w) - x),
          std::max(0, std::min(a.y + a.h, b.y + b.h) - y)};
}

// Disjoint strips covering the part of a that isn't retained.
template <class Visit> void outside(Rect a, Rect retained, Visit visit) {
  if (a.empty())
    return;
  Rect r = overlap(a, retained);
  if (r.empty()) {
    visit(a);
    return;
  }
  for (Rect strip : {Rect{a.x, a.y, a.w, r.y - a.y},
                     Rect{a.x, r.y + r.h, a.w, a.y + a.h - r.y - r.h},
                     Rect{a.x, r.y, r.x - a.x, r.h},
                     Rect{r.x + r.w, r.y, a.x + a.w - r.x - r.w, r.h}})
    if (!strip.empty())
      visit(strip);
}

// Native RGBA16F and RG8_SNORM payloads, kept separate for rectangle DMA.
// A reader that keeps the payloads in device memory leaves the vectors empty
// and records its sheet and the patch's corner on it instead.
struct WeatherPixels {
  using Half4 = std::array<uint16_t, 4>;
  using Drift = std::array<int8_t, 2>;
  std::vector<Half4> state, checkpoint;
  std::vector<Drift> drift;
  std::vector<std::array<uint8_t, 2>> runoff;
  std::shared_ptr<void> device;
  int deviceX = 0, deviceY = 0;
};

// The pieces of a rectangle of cells on the wrapping field: each lies inside
// the field's side x side texels. visit(x, y, tx, ty, w, h) takes the piece's
// first cell, the texel that holds it and its size.
template <class Visit> void torusPieces(Rect cells, Visit visit) {
  for (int y = cells.y; y < cells.y + cells.h;) {
    int ty = torus(y), h = std::min(cells.y + cells.h - y, side - ty);
    for (int x = cells.x; x < cells.x + cells.w;) {
      int tx = torus(x), w = std::min(cells.x + cells.w - x, side - tx);
      visit(x, y, tx, ty, w, h);
      x += w;
    }
    y += h;
  }
}

// Where patches kept in device memory sit. Every rectangle captured from a
// level in one frame goes onto shared sheets, one texel per cell, so a frame
// that saves many edit footprints makes a few textures and not one for each.
struct SheetPacking {
  struct Place {
    int sheet, x, y;
  };
  std::vector<Place> places;             // one per rectangle, in the order given
  std::vector<std::array<int, 2>> sizes; // width and height of each sheet
};
// Rows of rectangles, left to right in the order given. A row ends at
// `rowWidth` texels and is as tall as its tallest rectangle; a sheet ends at
// `maxSide` texels. No rectangle may be wider or taller than `maxSide`.
inline SheetPacking packSheets(const std::vector<Rect> &rects, int maxSide,
                               int rowWidth = 1024) {
  SheetPacking out;
  rowWidth = std::min(rowWidth, maxSide);
  int x = 0, y = 0, rowHeight = 0;
  for (Rect r : rects) {
    if (out.sizes.empty() || (x > 0 && x + r.w > rowWidth)) {
      // Next row, on a new sheet when this one has no room for it.
      y += rowHeight;
      x = rowHeight = 0;
      if (out.sizes.empty() || y + r.h > maxSide) {
        out.sizes.push_back({0, 0});
        y = 0;
      }
    } else if (y + r.h > maxSide) {
      out.sizes.push_back({0, 0});
      x = y = rowHeight = 0;
    }
    out.places.push_back({int(out.sizes.size()) - 1, x, y});
    x += r.w;
    rowHeight = std::max(rowHeight, r.h);
    auto &size = out.sizes.back();
    size = {std::max(size[0], x), std::max(size[1], y + rowHeight)};
  }
  return out;
}

struct SavedWeather {
  struct Patch {
    int face, level;
    Rect cells, storage;
    double time;
    std::shared_ptr<WeatherPixels> pixels;
  };
  std::vector<Patch> patches;
};

class WeatherArchive {
  std::map<uint64_t, SavedWeather> saved;

  // Project the two endpoint brush bounds onto this face. Dividing by
  // the nearest depth accounts for chart stretch near cube edges.
  static Rect footprint(const PlanetVoxels::Edit &e, const WeatherChart &chart,
                        float cell, Rect valid) {
    if (valid.empty())
      return {};
    double reach = e.reach() + PlanetVoxels::spacing;
    // A visible cube-face window is at least R/sqrt(3) in front of its plane.
    if (std::max(inner(e.a, chart.n), inner(e.b, chart.n)) + reach <
        radius * .5)
      return {};
    // Clip the projected bounds to the live window before converting to int.
    int low[2]{valid.x + valid.w, valid.y + valid.h}, high[2]{valid.x, valid.y};
    for (Axis p : {e.a, e.b}) {
      double depth = inner(p, chart.n);
      if (depth <= reach)
        return valid; // exceptionally long capsule intersecting the chart plane
      auto m = chart.metres(p);
      for (int k = 0; k < 2; ++k) {
        double margin = reach * (radius + std::abs(m[k])) / (depth - reach);
        double start = k ? valid.y : valid.x,
               end = start + (k ? valid.h : valid.w);
        low[k] = std::min(
            low[k],
            int(std::clamp(std::floor((m[k] - margin) / cell), start, end)));
        high[k] = std::max(
            high[k],
            int(std::clamp(std::ceil((m[k] + margin) / cell), start, end)));
      }
    }
    return {low[0], low[1], high[0] - low[0], high[1] - low[1]};
  }

public:
  bool empty() const { return saved.empty(); }

  // A backward time seek starts a new replay. Keep patches from the past,
  // so returning to a pinned camera can still recover its exact edit state.
  void rewind(double now) {
    for (auto it = saved.begin(); it != saved.end();) {
      auto &p = it->second.patches;
      p.erase(
          std::remove_if(p.begin(), p.end(),
                         [now](const auto &patch) { return patch.time > now; }),
          p.end());
      if (p.empty())
        it = saved.erase(it);
      else
        ++it;
    }
  }

  void forgetRemoved(const std::vector<PlanetVoxels::Edit> &edits) {
    for (auto it = saved.begin(); it != saved.end();) {
      auto e = std::lower_bound(
          edits.begin(), edits.end(), it->first,
          [](const auto &edit, uint64_t stamp) { return edit.stamp < stamp; });
      if (e == edits.end() || e->stamp != it->first)
        it = saved.erase(it);
      else
        ++it;
    }
  }

  template <class Read>
  void remember(const std::vector<PlanetVoxels::Edit> &edits,
                uint64_t lastStamp, const WeatherChart &chart, int level,
                Rect valid, Rect retained, double time, Read read) {
    for (const auto &e : edits) {
      if (e.stamp > lastStamp)
        break;
      outside(footprint(e, chart, cellSize[level], valid), retained,
              [&](Rect r) {
                auto pixels = std::make_shared<WeatherPixels>();
                read(r, *pixels);
                saved[e.stamp].patches.push_back(
                    {chart.face, level, r, r, time, std::move(pixels)});
              });
    }
  }

  template <class Write>
  void restore(int face, int level, Rect valid, Write write) {
    // Consume only the cells actually seeded. The rest wait for later
    // strips, even when a second roll interrupts this one.
    for (auto it = saved.begin(); it != saved.end();) {
      auto &patches = it->second.patches;
      for (size_t i = patches.size(); i-- > 0;) {
        const auto &candidate = patches[i];
        if (candidate.face != face || candidate.level != level)
          continue;
        Rect hit = overlap(candidate.cells, valid);
        if (hit.empty())
          continue;
        auto p = std::move(patches[i]);
        write(it->first, SavedWeather::Patch{face, level, hit, p.storage,
                                             p.time, p.pixels});
        patches[i] = std::move(patches.back());
        patches.pop_back();
        outside(p.cells, hit, [&](Rect r) {
          patches.push_back({face, level, r, p.storage, p.time, p.pixels});
        });
      }
      if (patches.empty())
        it = saved.erase(it);
      else
        ++it;
    }
  }
};
} // namespace planet::weathering
