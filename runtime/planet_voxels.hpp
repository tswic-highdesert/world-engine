#pragma once
#include "planet_frame.hpp"
#include <array>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <vector>

namespace planet {
// The lattice is indexed in planet-centred doubles. A chunk has an exact
// 10 m Cartesian origin and shares its integer lattice with all six faces.
// Only camera-relative or chunk-relative metres ever become floats.
class PlanetVoxels {
public:
  static constexpr int cells = 16;
  static constexpr double spacing = .625, span = cells * spacing;
  using Key = std::array<int, 3>;
  enum Material : uint8_t { Humus, Clay, Sandstone, Highland, Basalt, Gravel };
  enum Kind : uint8_t { Carve, Add, Box, Flatten, CarveBench, AddBench, AddRamp };
  struct Edit {
    Kind kind;
    Material material;
    Axis a, b;
    double brush, rough;
    Axis half; // box half extents (east/up/north), flatten vertical extent,
               // bench (topRadius, height, aspect), or ramp (batter, fillDepth, 0)
    uint64_t stamp = 0;
    Axis up() const { return normalized(a); }
    Axis east() const {
      Axis u = up();
      return normalized(
          wedge(std::abs(u.z) < .9 ? Axis{0, 0, 1} : Axis{0, 1, 0}, u));
    }
    double reach() const {
      if (kind == Box)
        return std::sqrt(inner(half, half));
      if (kind == Flatten)
        return std::hypot(brush, half.y);
      if (kind == CarveBench || kind == AddBench) {
        double aspect = half.z > .01 ? half.z : 1.;
        double rMax = std::max(brush, half.x) * std::max(1., aspect);
        return std::hypot(rMax, half.y) + rough;
      }
      if (kind == AddRamp) {
        double wMax = brush + std::max(0., half.y) * std::max(0., half.x);
        return std::hypot(wMax, std::max(.5, half.y)) + rough;
      }
      return brush + rough;
    }
  };
  struct Sample {
    float sdf, depth;
    Material material;
  };
  struct Column {
    double open, floor, ceiling;
    bool edited;
  };
  struct CavityColumn {
    Axis dir;
    double floor, roof;
  };
  struct Cavity {
    uint64_t stamp = 0;
    Axis portal{}, east{}, north{};
    std::vector<CavityColumn> columns;
    double cell = spacing, sill = 0, crown = 0, width = 0, volume = 0;
    double waterTable = 0;
    bool vented = false, hasPortal = false, submerged = false;
    double minFloor() const {
      if (columns.empty())
        return sill;
      double lo = columns.front().floor;
      for (const auto &c : columns)
        lo = std::min(lo, c.floor);
      return lo;
    }
    double maxRoof() const {
      if (columns.empty())
        return crown;
      double hi = columns.front().roof;
      for (const auto &c : columns)
        hi = std::max(hi, c.roof);
      return hi;
    }
    double volumeAt(double level) const {
      double v = 0;
      for (const auto &c : columns)
        v += std::clamp(level - c.floor, 0., c.roof - c.floor);
      return v * cell * cell;
    }
    double stage() const {
      if (columns.empty())
        return sill;
      double low = columns.front().floor, high = columns.front().roof;
      for (auto &c : columns) {
        low = std::min(low, c.floor);
        high = std::max(high, c.roof);
      }
      for (int i = 0; i < 24; ++i) {
        double mid = (low + high) * .5;
        if (volumeAt(mid) > volume)
          high = mid;
        else
          low = mid;
      }
      return (low + high) * .5;
    }
    // One signed transfer. The caller debits precisely this volume from
    // the exterior cell. Never cross equilibrium in a large time step.
    double exchange(double exterior, double available, double area,
                    double dt) const {
      if ((!vented && !(hasPortal && submerged)) || width <= 0 || area <= 0 ||
          dt <= 0)
        return 0;
      double inside = stage(), high = std::max(exterior, inside),
             low = std::min(exterior, inside);
      double opening = std::max(0., std::min(high, crown) - sill);
      if (opening <= 0)
        return 0;
      double q = low > sill
                     ? .62 * width * opening * std::sqrt(19.62 * (high - low))
                     : 1.70 * width * opening * std::sqrt(opening);
      double amount = std::min(q * dt, exterior > inside ? available : volume);
      // Coupled equilibrium accounts for the finite exterior control volume.
      double sign = exterior > inside ? 1. : -1., lo = 0, hi = amount;
      for (int i = 0; i < 20; ++i) {
        double dv = (lo + hi) * .5;
        double room = volumeAt(exterior - sign * dv / area) - volume;
        if (sign * room >= dv)
          lo = dv;
        else
          hi = dv;
      }
      return sign * lo;
    }
    // Hydrostatic groundwater infiltration for open-portal tunnels carved
    // below the local water table. Converges cleanly to volumeAt(targetStage).
    double infiltrate(double targetStage, double dt, double rate = .24) {
      if (!hasPortal || !submerged || columns.empty() || dt <= 0 || rate <= 0)
        return 0.;
      double targetVol = volumeAt(targetStage);
      if (targetVol <= volume + 1e-9)
        return 0.;
      double wetArea = 0.;
      for (const auto &c : columns)
        if (c.floor < targetStage)
          wetArea += cell * cell;
      if (wetArea <= 0.)
        return 0.;
      double head = std::max(0., targetStage - stage());
      double dv = std::min(targetVol - volume,
                           wetArea * rate * std::clamp(head / .45, .15, 1.) * dt);
      volume += dv;
      return dv;
    }
  };
  using WaterTable = std::function<double(Axis)>;
  using Height = std::function<double(Axis)>;
  using Geology = std::function<Material(Axis)>;
  struct Chunk {
    std::vector<size_t> edits;
    uint64_t revision = 0;
    mutable std::vector<Sample> nodes; // includes the negative-side halo
    bool operator==(const Chunk &c) const { return edits == c.edits; }
  };
  using ChunkMap = std::map<Key, Chunk>;

private:
  Height height;
  Geology bedrock;
  std::vector<Edit> log;
  size_t generatedCount = 0;
  ChunkMap regions;
  // Index edit footprints on the datum sphere. A ground query touches one
  // bucket irrespective of the number of excavations on other continents.
  std::map<Key, std::vector<size_t>> columns;
  static Key columnKey(Axis p) {
    return {int(std::floor(p.x / 64)), int(std::floor(p.y / 64)),
            int(std::floor(p.z / 64))};
  }

  uint64_t sequence = 0;

  void index(size_t i) {
    const Edit &e = log[i];
    double r = e.reach() + 5 * spacing;
    Axis a = e.up() * radius, b = normalized(e.b) * radius;
    double margin =
        r * radius / (radius + std::min(altitude(e.a), altitude(e.b)) - r) + 2.;
    auto first =
        columnKey({std::min(a.x, b.x) - margin, std::min(a.y, b.y) - margin,
                   std::min(a.z, b.z) - margin});
    auto last =
        columnKey({std::max(a.x, b.x) + margin, std::max(a.y, b.y) + margin,
                   std::max(a.z, b.z) + margin});
    for (int x = first[0]; x <= last[0]; ++x)
      for (int y = first[1]; y <= last[1]; ++y)
        for (int z = first[2]; z <= last[2]; ++z)
          columns[{x, y, z}].push_back(i);
    auto lo = key({std::min(e.a.x, e.b.x) - r, std::min(e.a.y, e.b.y) - r,
                   std::min(e.a.z, e.b.z) - r});
    auto hi = key({std::max(e.a.x, e.b.x) + r, std::max(e.a.y, e.b.y) + r,
                   std::max(e.a.z, e.b.z) + r});
    const bool isBench = e.kind == CarveBench || e.kind == AddBench;
    const Axis benchUp = isBench ? e.up() : Axis{};
    const double benchAspect = isBench && e.half.z > .01 ? e.half.z : 1.;
    const double benchRMax =
        isBench ? std::max(e.brush, e.half.x) * std::max(1., benchAspect) +
                      e.rough + 10.5
                : 0.;
    for (int x = lo[0]; x <= hi[0]; ++x)
      for (int y = lo[1]; y <= hi[1]; ++y)
        for (int z = lo[2]; z <= hi[2]; ++z) {
          Key k{x, y, z};
          Axis centre = origin(k) + Axis{5, 5, 5};
          if (isBench) {
            Axis q = centre - e.a;
            double h = inner(q, benchUp);
            if (h < -10.5 || h > e.half.y + 10.5)
              continue;
            double horiz2 = std::max(0., inner(q, q) - h * h);
            if (horiz2 > benchRMax * benchRMax)
              continue;
          } else if (distanceToSegment(centre, e.a, e.b) > r + 10.8)
            continue;
          auto &chunk = regions[k];
          chunk.edits.push_back(i);
          chunk.revision = sequence;
          chunk.nodes.clear();
        }
  }
  void append(Edit e) {
    e.stamp = ++sequence;
    log.push_back(e);
    index(log.size() - 1);
  }
  void rebuild() {
    regions.clear();
    columns.clear();
    ++sequence;
    for (size_t i = 0; i < log.size(); ++i)
      index(i);
  }
  static double density(const Edit &e, Axis p, double previous) {
    Axis q = p - e.a;
    if (e.kind == Flatten) {
      Axis up = e.up();
      double y = inner(q, up);
      double r = std::sqrt(std::max(0., inner(q, q) - y * y));
      double w = std::clamp((e.brush - r) / std::max(.001, e.rough), 0., 1.);
      if (std::abs(y) > e.half.y)
        return previous;
      return previous + (y - previous) * w * w * (3 - 2 * w);
    }
    double d;
    if (e.kind == Box) {
      Axis u = e.up(), x = e.east(), z = wedge(u, x);
      Axis edge{std::abs(inner(q, x)) - e.half.x,
                std::abs(inner(q, u)) - e.half.y,
                std::abs(inner(q, z)) - e.half.z};
      Axis out{std::max(0., edge.x), std::max(0., edge.y),
               std::max(0., edge.z)};
      d = std::sqrt(inner(out, out)) +
          std::min(0., std::max({edge.x, edge.y, edge.z}));
    } else if (e.kind == CarveBench || e.kind == AddBench) {
      Axis u = e.up(), x = e.east(), z = wedge(u, x);
      double y = inner(q, u);
      double lx = inner(q, x), lz = inner(q, z);
      double aspect = e.half.z > .01 ? e.half.z : 1.;
      double rho = std::hypot(lx, lz / aspect);
      double h = std::max(.01, e.half.y);
      double slope = (e.half.x - e.brush) / h;
      double rAtY = e.brush + slope * std::clamp(y, 0., h);
      double dSide = (rho - rAtY) * std::min(1., aspect) /
                     std::sqrt(1. + slope * slope);
      if (e.rough > 0 && std::abs(dSide) < e.rough + 2.)
        dSide += e.rough * (.55 * std::sin(.42 * lx + .38 * y) *
                                std::sin(.37 * lz - .29 * y) +
                            .30 * std::cos(.85 * y + .31 * lz) +
                            .15 * std::sin(1.45 * lx - .72 * lz));
      d = std::max({-y, y - h, dSide});
    } else if (e.kind == AddRamp) {
      Axis u = e.up(), v = e.b - e.a;
      Axis vh = v - u * inner(v, u);
      double vh2 = inner(vh, vh);
      double s = vh2 > 1e-12 ? std::clamp(inner(q, vh) / vh2, 0., 1.) : 0.;
      Axis c = e.a + v * s;
      Axis along = vh2 > 1e-12 ? vh * (1. / std::sqrt(vh2)) : e.east();
      Axis side = wedge(u, along);
      Axis rq = p - c;
      double y = inner(rq, u);
      double lat = std::abs(inner(rq, side));
      double endOver = std::abs(inner(rq, along));
      double batter = std::max(0., e.half.x);
      double wAtY = e.brush + std::max(0., -y) * batter;
      double dSide = (lat - wAtY) / std::sqrt(1. + batter * batter);
      double dTop = y;
      double dBot = -y - std::max(.5, e.half.y);
      double dEnd = endOver - .35 * e.brush;
      d = std::max({dTop, dBot, dSide, dEnd});
    } else {
      d = distanceToSegment(p, e.a, e.b) - e.brush;
      if (e.rough > 0 && std::abs(d) < e.rough + 2.)
        d += e.rough * (.55 * std::sin(.89 * q.x + .52 * q.y) *
                            std::sin(.68 * q.z - .33 * q.y) +
                        .3 * std::cos(1.36 * q.y + .47 * q.z) +
                        .15 * std::sin(2.6 * q.x - .92 * q.z));
    }
    // Round the lip where a carve meets existing ground. Deep inside a
    // gallery this is exactly the original brush surface.
    if (e.kind == Carve || e.kind == CarveBench) {
      const double blend = e.kind == CarveBench ? .28 : .65;
      double overlap = std::max(0., blend - std::abs(previous + d));
      return std::max(previous, -d) + overlap * overlap / (4 * blend);
    }
    return std::min(previous, d);
  }

public:
  explicit PlanetVoxels(Height base, Geology rock = {})
      : height(std::move(base)), bedrock(std::move(rock)) {}
  // Regenerated geology precedes player edits in the SDF. It is never
  // serialized and remains in place across undo, local clear and load.
  void installGeology(std::vector<Edit> stamps) {
    log.erase(log.begin(),log.begin()+generatedCount);
    for(auto &e:stamps) e.stamp=++sequence;
    generatedCount=stamps.size();
    log.insert(log.begin(),stamps.begin(),stamps.end());
    rebuild();
  }
  // Stamp edits change the analytic base of an existing excavation. Keep its
  // CSG commands and invalidate only mesh/SDF samples above the changed caps.
  template<class Intersects> void baseChanged(Intersects intersects) {
    uint64_t next = sequence + 1;
    for (auto &[key, chunk] : regions) {
      Axis centre = origin(key) + Axis{span*.5, span*.5, span*.5};
      double length = std::sqrt(inner(centre, centre));
      double halo = std::sqrt(3.) * (span*.5 + 2.*spacing);
      if (!intersects(centre*(1./length), halo*radius/(length-halo))) continue;
      chunk.nodes.clear();
      chunk.revision = next;
      sequence = next;
    }
  }
  const auto &edits() const { return log; }
  const auto &chunks() const { return regions; }
  uint64_t revision() const { return sequence; }
  uint64_t revision(Key k) const { return regions.at(k).revision; }
  static Axis point(Axis dir, double alt) {
    return normalized(dir) * (radius + alt);
  }
  static double altitude(Axis p) { return std::sqrt(inner(p, p)) - radius; }
  static double distanceToSegment(Axis p, Axis a, Axis b) {
    Axis v = b - a, q = p - a;
    double t = std::clamp(inner(q, v) / std::max(1.e-20, inner(v, v)), 0., 1.);
    q = q - v * t;
    return std::sqrt(inner(q, q));
  }
  static Key key(Axis p) {
    return {int(std::floor(p.x / span)), int(std::floor(p.y / span)),
            int(std::floor(p.z / span))};
  }
  static Axis origin(Key k) { return {span * k[0], span * k[1], span * k[2]}; }
  // Resolve a side entrance from sampled free-space intervals. A covered
  // column is connected only across faces whose vertical apertures overlap.
  // Exterior columns never contribute to the retained chamber volume.
  // Works at sea level AND inland rivers/lakes via `waterTable`.
  std::vector<Cavity> waterCavities(const WaterTable &waterTable) const {
    std::vector<Cavity> result;
    std::vector<bool> used(log.size());
    for (size_t start = 0; start < log.size(); ++start) {
      if (used[start] || (log[start].kind != Carve && log[start].kind != CarveBench))
        continue;
      std::vector<size_t> group{start};
      used[start] = true;
      for (size_t i = 0; i < group.size(); ++i) {
        const auto &e = log[group[i]];
        for (size_t j = start + 1; j < log.size(); ++j) {
          if (used[j] || (log[j].kind != Carve && log[j].kind != CarveBench))
            continue;
          const auto &o = log[j];
          double reach = e.reach() + o.reach() + spacing;
          if (std::min({distanceToSegment(o.a, e.a, e.b),
                        distanceToSegment(o.b, e.a, e.b),
                        distanceToSegment(e.a, o.a, o.b),
                        distanceToSegment(e.b, o.a, o.b)}) > reach)
            continue;
          used[j] = true;
          group.push_back(j);
        }
      }
      Axis up = log[start].up(), east = log[start].east(),
           north = wedge(up, east);
      double localTable = waterTable ? waterTable(up) : 0.;
      double minGroupAlt = std::numeric_limits<double>::infinity();
      double left = 0, right = 0, bottom = 0, top = 0;
      for (auto i : group) {
        const double r = log[i].reach() + spacing;
        for (auto p : {log[i].a, log[i].b}) {
          minGroupAlt = std::min(minGroupAlt, altitude(p) - r);
          double x = inner(p, east), y = inner(p, north);
          left = std::min(left, x - r);
          right = std::max(right, x + r);
          bottom = std::min(bottom, y - r);
          top = std::max(top, y + r);
        }
      }
      // Skip excavations far above the local water table.
      if (minGroupAlt > localTable + 18.)
        continue;
      double step =
          std::max({spacing, (right - left) / 192., (top - bottom) / 192.});
      int w = int(std::ceil((right - left) / step)) + 1,
          h = int(std::ceil((top - bottom) / step)) + 1;
      struct Interval {
        Axis d{};
        double floor = 0, roof = 0;
        bool seen = false;
      };
      std::vector<Interval> cells(size_t(w) * h);
      for (int j = 0; j < h; ++j)
        for (int i = 0; i < w; ++i) {
          auto &v = cells[j * w + i];
          v.d = normalized(up * radius + east * (left + i * step) +
                           north * (bottom + j * step));
          double best = 1e20, ref = 0;
          for (auto k : group) {
            const auto &e = log[k];
            Axis a = e.a - v.d * inner(e.a, v.d),
                 b = e.b - v.d * inner(e.b, v.d), ab = b - a;
            double t = std::clamp(
                -inner(a, ab) / std::max(1e-12, inner(ab, ab)), 0., 1.);
            Axis delta = a + ab * t;
            double gap = std::sqrt(inner(delta, delta)) - e.brush;
            if (gap < best) {
              best = gap;
              ref = altitude(e.a + (e.b - e.a) * t);
            }
          }
          if (best > 0.)
            continue;
          auto c = sampleColumn(v.d, ref);
          if (ref <= c.floor || ref >= c.ceiling)
            continue;
          v.floor = c.floor;
          v.roof = c.ceiling;
        }
      for (int k = 0; k < w * h; ++k) {
        auto &root = cells[k];
        if (root.seen || root.roof <= root.floor || !std::isfinite(root.roof))
          continue;
        Cavity cave;
        cave.stamp = log[start].stamp;
        cave.east = east;
        cave.north = north;
        cave.cell = step;
        cave.waterTable = localTable;
        double lowestFloor = std::numeric_limits<double>::infinity();
        std::vector<int> queue{k};
        root.seen = true;
        for (size_t n = 0; n < queue.size(); ++n) {
          int at = queue[n];
          const auto &v = cells[at];
          cave.columns.push_back({v.d, v.floor, v.roof});
          lowestFloor = std::min(lowestFloor, v.floor);
          for (int next : {at - 1, at + 1, at - w, at + w}) {
            if (next < 0 || next >= w * h || std::abs(next % w - at % w) > 1)
              continue;
            auto &o = cells[next];
            double sill = std::max(v.floor, o.floor);
            if (o.roof <= o.floor || std::min(v.roof, o.roof) <= sill + .02)
              continue;
            if (!std::isfinite(o.roof)) {
              cave.hasPortal = true;
              if (!cave.width || sill < cave.sill) {
                cave.sill = sill;
                cave.crown = v.roof;
                cave.portal = o.d;
              }
              cave.width += step;
              cave.vented = cave.vented || v.roof > localTable;
            } else if (!o.seen) {
              o.seen = true;
              queue.push_back(next);
            }
          }
        }
        // Ignore tiny 1-3 cell rim slivers on steep open basin walls.
        if (cave.columns.size() < 4)
          continue;
        cave.submerged = lowestFloor < localTable - .02;
        if (start < generatedCount && cave.width > 0. && cave.crown < localTable)
          cave.volume = cave.volumeAt(localTable);
        result.push_back(std::move(cave));
      }
    }
    return result;
  }
  std::vector<Cavity> coastalCavities() const {
    return waterCavities([](Axis) { return 0.; });
  }
  double base(Axis d) const { return height(d); }
  void carveCapsule(Axis a, double ha, Axis b, double hb, double r,
                    double noise = 0) {
    append({Carve, Humus, point(a, ha), point(b, hb), r, noise, {}});
  }
  void carveSphere(Axis d, double h, double r, double noise = 0) {
    carveCapsule(d, h, d, h, r, noise);
  }
  void addCapsule(Axis a, double ha, Axis b, double hb, double r,
                  Material m = Clay, double rough = 0) {
    append({Add, m, point(a, ha), point(b, hb), r, rough, {}});
  }
  void addSphere(Axis d, double h, double r, Material m = Clay) {
    addCapsule(d, h, d, h, r, m);
  }
  void addBox(Axis d, double h, Axis half, Material m = Clay) {
    append({Box, m, point(d, h), point(d, h), 0, 0, half});
  }
  void flattenDisc(Axis d, double h, double r, double blend) {
    Edit e{Flatten, Clay, point(d, h), point(d, h), r, blend, {}};
    Axis u = e.up(), x = e.east(), z = wedge(u, x);
    double depth = std::abs(base(u) - h) + 2;
    for (int j = -2; j <= 2; ++j)
      for (int i = -2; i <= 2; ++i) {
        auto dir = normalized(e.a + (x * i + z * j) * (.5 * r));
        depth = std::max(depth, std::abs(sampleColumn(dir, h).open - h) + 2);
      }
    e.half.y = depth;
    append(e);
  }
  void carveBench(Axis d, double floorAlt, double bottomRadius,
                  double topRadius, double height, double aspect = 1.,
                  double rough = 0., Material m = Basalt) {
    Axis p = point(d, floorAlt);
    append({CarveBench, m, p, p, std::max(.5, bottomRadius),
            std::max(0., rough),
            {std::max(.5, topRadius), std::max(.5, height),
             std::max(.25, aspect)}});
  }
  void addBench(Axis d, double baseAlt, double bottomRadius, double topRadius,
                double height, Material m = Gravel, double aspect = 1.,
                double rough = 0.) {
    Axis p = point(d, baseAlt);
    append({AddBench, m, p, p, std::max(.5, bottomRadius), std::max(0., rough),
            {std::max(.5, topRadius), std::max(.5, height),
             std::max(.25, aspect)}});
  }
  void addRamp(Axis a, double ha, Axis b, double hb, double halfWidth,
               double fillDepth, double batter = .72, Material m = Gravel,
               double rough = 0.) {
    append({AddRamp, m, point(a, ha), point(b, hb), std::max(.5, halfWidth),
            std::max(0., rough),
            {std::max(0., batter), std::max(.5, fillDepth), 0.}});
  }
  void clear() {
    if (log.size()>generatedCount) { log.resize(generatedCount); rebuild(); }
  }
  void undo() {
    if (log.size()>generatedCount) {
      log.pop_back();
      rebuild();
    }
  }
  void clearLocal(Axis p, double range) {
    auto it = std::remove_if(log.begin()+generatedCount, log.end(), [&](const Edit &e) {
      return distanceToSegment(p, e.a, e.b) <= range + e.reach();
    });
    if (it != log.end()) {
      log.erase(it, log.end());
      rebuild();
    }
  }
  Sample evaluate(Axis p, double baseHeight, Material rock,
                  const std::vector<size_t> *ids) const {
    double depth = baseHeight - altitude(p), sdf = -depth;
    Material m = depth < .55   ? Humus
                 : depth < 2.3 ? Clay
                 : depth < 5.5 ? Sandstone
                               : rock;
    if (ids)
      for (auto i : *ids) {
        auto &e = log[i];
        double next = density(e, p, sdf);
        if (e.kind != Carve && e.kind != CarveBench && next < sdf)
          m = e.material;
        sdf = next;
      }
    return {float(sdf), float(depth), m};
  }
  Material geology(Axis d) const { return bedrock ? bedrock(d) : Highland; }
  Sample sample(Axis p) const {
    Axis d = normalized(p);
    auto it = regions.find(key(p));
    return evaluate(p, height(d), geology(d),
                    it == regions.end() ? nullptr : &it->second.edits);
  }
  // Outside an edit's vertical interval the base is exact. Walk only the
  // intersecting edit intervals, taking the uppermost solid for the fluid.
  bool hasColumn(Axis dir) const {
    return !columns.empty() &&
           columns.count(columnKey(normalized(dir) * radius));
  }
  bool disturbedSurface(Axis dir) const {
    if (!hasColumn(dir)) return false;
    double h = base(dir);
    return std::abs(sampleColumn(dir, h).open - h) > .22;
  }
  Column sampleColumn(Axis dir, double ref) const {
    dir = normalized(dir);
    double h = height(dir), inf = std::numeric_limits<double>::infinity();
    Column col{h, h, inf, false};
    std::vector<size_t> ids;
    double low = h, high = h;
    auto bucket = columns.find(columnKey(dir * radius));
    if (bucket == columns.end())
      return col;
    for (size_t i : bucket->second) {
      auto &e = log[i];
      Axis mid = (e.a + e.b) * .5;
      double reach = e.reach() + spacing;
      Axis a = e.a - dir * inner(e.a, dir), b = e.b - dir * inner(e.b, dir);
      if (inner(mid, dir) < 0 || distanceToSegment({}, a, b) > reach)
        continue;
      ids.push_back(i);
      low = std::min(low, std::min(inner(e.a, dir), inner(e.b, dir)) - radius -
                              reach);
      high = std::max(high, std::max(inner(e.a, dir), inner(e.b, dir)) -
                                radius + reach);
    }
    if (ids.empty())
      return col;
    auto value = [&](double y) {
      return evaluate(dir * (radius + y), h, Highland, &ids).sdf;
    };
    col.edited = true;
    bool found = false;
    double ceiling = inf, y = high + spacing;
    float prev = value(y);
    while (y > low - spacing) {
      double next = std::max(
          low - spacing, y - std::clamp(.7 * std::abs(prev), spacing * .4, 4.));
      float v = value(next);
      if ((v < 0) != (prev < 0)) {
        double a = next, b = y;
        for (int k = 0; k < 13; ++k) {
          double m = (a + b) * .5;
          if ((value(m) < 0) == (v < 0))
            a = m;
          else
            b = m;
        }
        double hit = (a + b) * .5;
        if (v < 0) {
          if (!found) {
            col.open = col.floor = hit;
            found = true;
          }
          if (ref >= hit - .001 && ref < ceiling) {
            col.floor = hit;
            col.ceiling = ceiling;
            return col;
          }
        } else
          ceiling = hit;
      }
      y = next;
      prev = v;
    }
    return col;
  }
  bool raycast(Axis eye, V3 direction, double limit, Axis &hit) const {
    Axis ray = normalized(axis(direction));
    double t = 0;
    float v = sample(eye).sdf;
    while (t < limit) {
      double next = std::min(limit, t + std::clamp(std::abs(v) * .35, .09, 2.));
      float w = sample(eye + ray * next).sdf;
      if ((v < 0) != (w < 0)) {
        for (int k = 0; k < 15; ++k) {
          double m = (t + next) * .5;
          if ((sample(eye + ray * m).sdf < 0) == (v < 0))
            t = m;
          else
            next = m;
        }
        hit = eye + ray * ((t + next) * .5);
        return true;
      }
      t = next;
      v = w;
    }
    return false;
  }
  static std::filesystem::path seedSavePath(const std::filesystem::path &dir,
                                            uint64_t seed) {
    return dir / ("terrain-" + std::to_string(seed) + ".pvxl");
  }
  size_t playerEditCount() const { return log.size() - generatedCount; }
  // Deterministic per-seed sparse chunk manifest (only chunks touched by player edits).
  std::vector<std::pair<Key, uint32_t>> playerChunkManifest() const {
    std::vector<std::pair<Key, uint32_t>> out;
    for (const auto &[k, chunk] : regions) {
      uint32_t playerRefs = 0;
      for (size_t id : chunk.edits)
        if (id >= generatedCount)
          ++playerRefs;
      if (playerRefs > 0)
        out.emplace_back(k, playerRefs);
    }
    return out;
  }
  // Little-endian fixed-width PVXL v2 binary persistence (with v1 read support).
  // Keyed by 64-bit WorldSeed hash, protected by FNV-1a 64-bit payload checksum
  // and sparse chunk manifest verification. Atomic rename preserves live saves.
  bool save(const std::filesystem::path &path, uint64_t seed) const {
    constexpr uint32_t kFormatVersion = 2;
    const auto manifest = playerChunkManifest();
    const size_t playerEdits = log.size() - generatedCount;
    std::vector<uint8_t> payload;
    payload.reserve(playerEdits * 90 + manifest.size() * 16);
    auto pushInt = [&](uint64_t v, int bytes) {
      for (int i = 0; i < bytes; ++i)
        payload.push_back(uint8_t((v >> (8 * i)) & 0xffu));
    };
    auto pushDouble = [&](double d) {
      uint64_t v = 0;
      std::memcpy(&v, &d, 8);
      pushInt(v, 8);
    };
    for (size_t i = generatedCount; i < log.size(); ++i) {
      const auto &e = log[i];
      pushInt(e.kind, 1);
      pushInt(e.material, 1);
      for (auto a : {e.a, e.b, e.half})
        for (double d : {a.x, a.y, a.z})
          pushDouble(d);
      pushDouble(e.brush);
      pushDouble(e.rough);
    }
    for (const auto &[k, count] : manifest) {
      pushInt(uint32_t(k[0]), 4);
      pushInt(uint32_t(k[1]), 4);
      pushInt(uint32_t(k[2]), 4);
      pushInt(count, 4);
    }
    uint64_t checksum = UINT64_C(14695981039346656037);
    for (uint8_t b : payload)
      checksum = (checksum ^ b) * UINT64_C(1099511628211);

    auto tmp = path;
    tmp += "." + std::to_string(std::random_device{}()) + ".tmp";
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    auto putInt = [&](uint64_t v, int bytes) {
      for (int i = 0; i < bytes; ++i)
        f.put(char((v >> (8 * i)) & 0xffu));
    };
    f.write("PVXL", 4);
    putInt(kFormatVersion, 4);
    putInt(seed, 8);
    putInt(playerEdits, 4);
    putInt(manifest.size(), 4);
    putInt(checksum, 8);
    if (!payload.empty())
      f.write(reinterpret_cast<const char *>(payload.data()),
              std::streamsize(payload.size()));
    f.close();
    std::error_code ec;
    if (f) {
      std::filesystem::rename(tmp, path, ec);
      if (!ec)
        return true;
    }
    std::filesystem::remove(tmp, ec);
    return false;
  }
  bool load(const std::filesystem::path &path, uint64_t seed) {
    std::ifstream f(path, std::ios::binary);
    auto integer = [&](int n) {
      uint64_t v = 0;
      for (int i = 0; i < n; ++i) {
        int ch = f.get();
        if (ch == std::char_traits<char>::eof())
          return uint64_t(0);
        v |= uint64_t(uint8_t(ch)) << (i * 8);
      }
      return v;
    };
    char magic[4];
    if (!f.read(magic, 4) || std::memcmp(magic, "PVXL", 4))
      return false;
    const uint64_t version = integer(4);
    if ((version != 1 && version != 2) || integer(8) != seed)
      return false;
    const uint64_t n = integer(4);
    uint64_t chunkCount = 0;
    uint64_t expectedChecksum = 0;
    if (version == 2) {
      chunkCount = integer(4);
      expectedChecksum = integer(8);
    }
    if (!f)
      return false;
    std::error_code ec;
    const uint64_t headerBytes = version == 2 ? 32 : 20;
    const uint64_t payloadBytes = n * 90 + chunkCount * 16;
    if (n > 100000 || chunkCount > 2000000 ||
        std::filesystem::file_size(path, ec) != headerBytes + payloadBytes || ec)
      return false;
    std::vector<uint8_t> payload(static_cast<size_t>(payloadBytes));
    if (payloadBytes > 0 &&
        !f.read(reinterpret_cast<char *>(payload.data()),
                std::streamsize(payloadBytes)))
      return false;
    if (version == 2) {
      uint64_t actual = UINT64_C(14695981039346656037);
      for (uint8_t b : payload)
        actual = (actual ^ b) * UINT64_C(1099511628211);
      if (actual != expectedChecksum)
        return false;
    }
    size_t cursor = 0;
    auto readInt = [&](int bytes) {
      uint64_t v = 0;
      for (int i = 0; i < bytes; ++i)
        v |= uint64_t(payload[cursor++]) << (i * 8);
      return v;
    };
    auto readDouble = [&]() {
      uint64_t v = readInt(8);
      double d = 0.;
      std::memcpy(&d, &v, 8);
      return d;
    };
    std::vector<Edit> read;
    read.reserve(size_t(n));
    for (size_t i = 0; i < n; ++i) {
      Edit e{};
      e.kind = Kind(readInt(1));
      e.material = Material(readInt(1));
      for (auto *a : {&e.a, &e.b, &e.half})
        *a = {readDouble(), readDouble(), readDouble()};
      e.brush = readDouble();
      e.rough = readDouble();
      if (e.kind > AddRamp || e.material > Gravel ||
          !(e.brush >= 0 && e.rough >= 0 && e.reach() <= 256) ||
          !(std::abs(altitude(e.a)) < 50000 &&
            std::abs(altitude(e.b)) < 50000) ||
          !(inner(e.a - e.b, e.a - e.b) <= 2048. * 2048.))
        return false;
      read.push_back(e);
    }
    std::vector<std::pair<Key, uint32_t>> savedManifest;
    if (version == 2) {
      savedManifest.reserve(size_t(chunkCount));
      for (size_t i = 0; i < chunkCount; ++i) {
        int32_t x = int32_t(uint32_t(readInt(4)));
        int32_t y = int32_t(uint32_t(readInt(4)));
        int32_t z = int32_t(uint32_t(readInt(4)));
        uint32_t cnt = uint32_t(readInt(4));
        savedManifest.push_back({{x, y, z}, cnt});
      }
    }
    const auto backup = log;
    for (auto &e : read)
      e.stamp = ++sequence;
    log.resize(generatedCount);
    log.insert(log.end(), read.begin(), read.end());
    rebuild();
    if (version == 2 && playerChunkManifest() != savedManifest) {
      log = backup;
      rebuild();
      return false;
    }
    return true;
  }
};
} // namespace planet
