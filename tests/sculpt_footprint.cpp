// The terrain shadow casters draw a tile with the depth-only program when
// SculptFootprints says no edit reaches it. That is only correct if the
// answer is conservative: wherever the caster shader would discard a
// fragment, the tile holding that fragment must be reported as touched.
#include "planet_sculpt_footprint.hpp"
#include <cstdio>
#include <random>
#include <stdexcept>

namespace {
using namespace planet;
using Edit = PlanetVoxels::Edit;

void require(bool ok, const char *check) {
  if (!ok)
    throw std::runtime_error(check);
  std::printf("ok  %s\n", check);
}
double length(Axis a) { return std::sqrt(inner(a, a)); }

// skinDistance() of planet_voxel_gpu.hpp for one brush, in doubles. `noise`
// scales the roughness term, so -1 and 1 bracket whatever the shader adds.
double shaderDistance(Axis p, const Edit &e, double noise) {
  Axis up = e.up(), east = e.east(), q = p - e.a, v = e.b - e.a;
  double t = std::clamp(inner(q, v) / std::max(inner(v, v), 1e-12), 0., 1.);
  double d = length(q - v * t) - e.brush;
  if (e.kind == PlanetVoxels::Box) {
    Axis north = wedge(up, east);
    double b[3] = {std::abs(inner(q, east)) - e.half.x,
                   std::abs(inner(q, up)) - e.half.y,
                   std::abs(inner(q, north)) - e.half.z};
    Axis outside{std::max(b[0], 0.), std::max(b[1], 0.), std::max(b[2], 0.)};
    return length(outside) + std::min(0., std::max({b[0], b[1], b[2]}));
  }
  if (e.kind == PlanetVoxels::Flatten) {
    double y = inner(q, up);
    return std::max(length(q - up * y) - e.brush, std::abs(y) - e.half.y);
  }
  if (e.kind == PlanetVoxels::CarveBench || e.kind == PlanetVoxels::AddBench) {
    Axis z = wedge(up, east);
    double y = inner(q, up), lx = inner(q, east), lz = inner(q, z);
    double aspect = e.half.z > .01 ? e.half.z : 1.;
    double rho = std::hypot(lx, lz / aspect);
    double h = std::max(.01, e.half.y);
    double slope = (e.half.x - e.brush) / h;
    double rAtY = e.brush + slope * std::clamp(y, 0., h);
    double side = (rho - rAtY) * std::min(1., aspect) / std::sqrt(1. + slope * slope);
    if (e.rough > 0 && std::abs(side) < e.rough + 2.)
      side += e.rough * noise;
    return std::max({-y, y - h, side});
  }
  if (e.kind == PlanetVoxels::AddRamp) {
    Axis vh = v - up * inner(v, up);
    double vh2 = inner(vh, vh);
    double s = vh2 > 1e-10 ? std::clamp(inner(q, vh) / vh2, 0., 1.) : 0.;
    Axis c = e.a + v * s;
    Axis along = vh2 > 1e-10 ? vh * (1. / std::sqrt(vh2)) : east;
    Axis side = wedge(up, along), rq = p - c;
    double y = inner(rq, up), lat = std::abs(inner(rq, side)),
           endOver = std::abs(inner(rq, along));
    double batter = std::max(0., e.half.x);
    double wAtY = e.brush + std::max(0., -y) * batter;
    double dSide = (lat - wAtY) / std::sqrt(1. + batter * batter);
    return std::max({y, -y - std::max(.5, e.half.y), dSide, endOver - .35 * e.brush});
  }
  if (e.rough > 0)
    d += e.rough * noise;
  return d;
}

// The quadtree tile of `level` whose radial column holds the direction of p.
struct Tile {
  int face;
  double u, v, span;
};
Tile tileOf(Axis p, int level) {
  double x = std::abs(p.x), y = std::abs(p.y), z = std::abs(p.z);
  int face;
  double u, v;
  if (x >= y && x >= z) {
    face = p.x > 0 ? 0 : 1;
    u = p.x > 0 ? -p.z / x : p.z / x;
    v = -p.y / x;
  } else if (y >= z) {
    face = p.y > 0 ? 2 : 3;
    u = p.x / y;
    v = p.y > 0 ? p.z / y : -p.z / y;
  } else {
    face = p.z > 0 ? 4 : 5;
    u = p.z > 0 ? p.x / z : -p.x / z;
    v = -p.y / z;
  }
  double span = std::ldexp(2., -level);
  double count = std::ldexp(1., level);
  double iu = std::clamp(std::floor((u + 1.) / span), 0., count - 1.);
  double iv = std::clamp(std::floor((v + 1.) / span), 0., count - 1.);
  return {face, iu * span - 1., iv * span - 1., span};
}

Edit randomEdit(std::mt19937_64 &rng, Axis site) {
  std::uniform_real_distribution<double> unit(0., 1.), signedUnit(-1., 1.);
  Axis up = normalized(site);
  Axis east = normalized(wedge(std::abs(up.z) < .9 ? Axis{0, 0, 1} : Axis{0, 1, 0}, up));
  Axis north = wedge(up, east);
  auto offset = [&](double horizontal, double vertical) {
    return east * (signedUnit(rng) * horizontal) + north * (signedUnit(rng) * horizontal) +
           up * (signedUnit(rng) * vertical);
  };
  Edit e{};
  e.kind = PlanetVoxels::Kind(rng() % 7);
  e.material = PlanetVoxels::Clay;
  e.a = site + offset(400., 60.);
  e.b = e.a + offset(rng() % 4 == 0 ? 900. : 40., 25.);
  e.brush = .5 + 14. * unit(rng);
  e.rough = rng() % 2 ? 0. : 1.5 * unit(rng);
  switch (e.kind) {
  case PlanetVoxels::Box:
    e.half = {1. + 20. * unit(rng), 1. + 12. * unit(rng), 1. + 20. * unit(rng)};
    break;
  case PlanetVoxels::Flatten:
    e.half = {0, 1. + 20. * unit(rng), 0};
    break;
  case PlanetVoxels::CarveBench:
  case PlanetVoxels::AddBench:
    // Top radius, height and plan aspect.
    e.half = {e.brush + 6. * signedUnit(rng), 1. + 15. * unit(rng),
              rng() % 3 == 0 ? 0. : .3 + 2.5 * unit(rng)};
    e.half.x = std::max(.2, e.half.x);
    break;
  case PlanetVoxels::AddRamp:
    e.half = {2.5 * unit(rng), 12. * unit(rng), 0};
    break;
  default:
    break;
  }
  return e;
}

void reachCoversShader() {
  std::mt19937_64 rng(0x5c01f7);
  std::uniform_real_distribution<double> unit(0., 1.), signedUnit(-1., 1.);
  size_t inside = 0;
  bool covered = true;
  for (int n = 0; n < 4000 && covered; ++n) {
    Axis site = normalized({signedUnit(rng), signedUnit(rng), signedUnit(rng)}) * radius;
    Edit e = randomEdit(rng, site);
    double reach = sculptCutReach(e);
    Axis v = e.b - e.a;
    for (int k = 0; k < 400; ++k) {
      Axis from = e.a + v * unit(rng);
      Axis p = from + normalized({signedUnit(rng), signedUnit(rng), signedUnit(rng)}) *
                          (reach * 1.6 * unit(rng));
      double low = std::min(shaderDistance(p, e, -1.), shaderDistance(p, e, 1.));
      if (low >= sculptCutLevel)
        continue;
      ++inside;
      if (PlanetVoxels::distanceToSegment(p, e.a, e.b) > reach - 1.)
        covered = false;
    }
  }
  require(inside > 100000, "samples land inside every kind of edit");
  require(covered, "no edit cuts the ground beyond its reach");
}

void tilesHoldEveryCut() {
  std::mt19937_64 rng(0x7113ca57);
  std::uniform_real_distribution<double> unit(0., 1.), signedUnit(-1., 1.);
  size_t cuts = 0, touchedFar = 0, far = 0;
  bool conservative = true, grouped = true;
  for (int world = 0; world < 24 && conservative && grouped; ++world) {
    // A few camps of edits with open ground between them, as in a played save.
    std::vector<Edit> edits;
    std::vector<Axis> camps;
    for (int c = 0; c < 5; ++c) {
      // Put some camps on the seams and corners between cube faces.
      Axis dir = c == 0   ? Axis{1, signedUnit(rng) * .02 + 1., signedUnit(rng)}
                 : c == 1 ? Axis{1, 1, 1}
                          : Axis{signedUnit(rng), signedUnit(rng), signedUnit(rng)};
      camps.push_back(normalized(dir) * (radius + 400. * signedUnit(rng)));
      for (int i = 0; i < 40; ++i)
        edits.push_back(randomEdit(rng, camps.back()));
    }
    SculptFootprints all;
    if (!all.sync(edits) || all.sync(edits) || !all.ready() ||
        all.size() != edits.size())
      throw std::runtime_error("footprints rebuild once for an unchanged edit log");
    Edit moved = edits.front();
    moved.brush += .25;
    std::vector<Edit> changed = edits;
    changed.front() = moved;
    if (!all.sync(changed) || !all.sync(edits))
      throw std::runtime_error("footprints rebuild when an edit changes");
    std::vector<SculptFootprints> single(edits.size());
    for (size_t i = 0; i < edits.size(); ++i)
      single[i].sync({edits[i]});

    for (size_t i = 0; i < edits.size() && conservative; ++i) {
      const Edit &e = edits[i];
      double reach = sculptCutReach(e);
      Axis v = e.b - e.a;
      for (int k = 0; k < 160 && conservative; ++k) {
        Axis p = e.a + v * unit(rng) +
                 normalized({signedUnit(rng), signedUnit(rng), signedUnit(rng)}) *
                     (reach * 1.1 * unit(rng));
        if (std::min(shaderDistance(p, e, -1.), shaderDistance(p, e, 1.)) >=
            sculptCutLevel)
          continue;
        ++cuts;
        for (int level : {3, 9, 14, 17, 20}) {
          Tile t = tileOf(p, level);
          TileCap cap = tileCap(t.face, t.u, t.v, t.span);
          // The cap really holds the fragment that the shader discards.
          Axis d = normalized(p) - cap.dir;
          if (inner(d, d) > cap.chord * cap.chord * (1. + 1e-9) + 1e-18 ||
              !single[i].touches(cap) || !all.touches(cap))
            conservative = false;
        }
      }
    }
    // The grouped search must agree with a search of each edit on its own,
    // and open ground between the camps must stay on the depth-only path.
    for (int k = 0; k < 6000 && grouped; ++k) {
      Axis p = camps[rng() % camps.size()] +
               normalized({signedUnit(rng), signedUnit(rng), signedUnit(rng)}) *
                   (12000. * unit(rng));
      Tile t = tileOf(p, 14 + int(rng() % 6));
      TileCap cap = tileCap(t.face, t.u, t.v, t.span);
      bool any = false;
      for (auto &one : single)
        any = any || one.touches(cap);
      if (any != all.touches(cap))
        grouped = false;
      // Measured over the ground: a column reaches any depth below its tile.
      bool clear = true;
      for (auto &c : camps)
        clear = clear && length(normalized(p) - normalized(c)) * radius > 3000.;
      if (clear) {
        ++far;
        touchedFar += any;
      }
    }
  }
  require(conservative, "every discarded fragment lies in a tile marked as touched");
  require(cuts > 100000, "samples reach the cut of every kind of edit");
  require(grouped, "grouped search matches the search of each edit alone");
  require(far > 10000 && touchedFar == 0,
          "tiles kilometres from every edit keep the depth-only caster");
}

void emptyLog() {
  SculptFootprints none;
  require(!none.ready(), "footprints start unsynced");
  none.sync({});
  TileCap cap = tileCap(2, -.25, .5, .25);
  require(none.ready() && !none.touches(cap), "an empty edit log touches no tile");
  Edit deep{};
  deep.kind = PlanetVoxels::Carve;
  deep.a = {0, 5., 0};
  deep.b = {0, 9., 0};
  deep.brush = 4.;
  none.sync({deep});
  require(none.touches(cap) && none.touches(tileCap(5, 0., 0., .5)),
          "an edit at the planet centre touches every tile");
}
} // namespace

int main() {
  try {
    reachCoversShader();
    tilesHoldEveryCut();
    emptyLog();
  } catch (const std::exception &e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
  }
  std::puts("PASS");
  return 0;
}
