#pragma once
#include "common.hpp"
#include <cstdint>
#include <iterator>
#include <map>

// Rock built as geometry: colonnades of jointed basalt, bedded buttresses and
// spires, angular talus and the sinter a hot spring leaves. Everything here
// is sculpted once at start-up from a seed. Nothing in it touches OpenGL.
namespace planet::rocks {

// One corner of a rock. Rocks are flat-shaded, so a face owns its corners.
struct Point {
  V3 pos, normal;
  // Where the column, slab or stone this corner belongs to stands, in mesh
  // units, and how far the corner follows the ground there: one for a foot
  // that roots where the ground is, less for a top that keeps to the level
  // of the lava flow it was cut from.
  float axisX, axisZ, follow;
  // Open sky above the corner, wear of its edge, a tint for the whole
  // piece, and a feature code: 1 the floor of a pool, 2 the throat of a vent.
  float sky, wear, tint, feature;
};
static_assert(sizeof(Point) == 52, "Rock vertices upload as thirteen floats");

struct Dice {
  uint32_t state;
  explicit Dice(uint32_t seed) : state(seed * 747796405u + 2891336453u) {}
  uint32_t next() {
    state = state * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
  }
  float unit() { return float(next() >> 8) * (1.f / 16777216.f); }
  float range(float lo, float hi) { return lo + (hi - lo) * unit(); }
  bool chance(float p) { return unit() < p; }
};

struct Corner {
  V3 at;
  float sky = 1, follow = 1;
};
struct Spot {
  float x = 0, z = 0;
};
// The plan of one piece: a ring of points in x and z, star-shaped about its
// own centre. `across` names the neighbour that lies beyond each edge, or -1.
struct Outline {
  std::vector<Spot> ring;
  std::vector<int> across;
  Spot centre() const {
    Spot c;
    for (auto p : ring) {
      c.x += p.x / ring.size();
      c.z += p.z / ring.size();
    }
    return c;
  }
  Outline grown(float factor, Spot about) const {
    Outline o = *this;
    for (auto &p : o.ring)
      p = {about.x + (p.x - about.x) * factor,
           about.z + (p.z - about.z) * factor};
    return o;
  }
  Outline moved(float dx, float dz) const {
    Outline o = *this;
    for (auto &p : o.ring)
      p = {p.x + dx, p.z + dz};
    return o;
  }
};

class Sculpt {
public:
  std::vector<Point> vertices;
  std::vector<uint32_t> indices;
  float axisX = 0, axisZ = 0, tint = .5f, feature = 0;

  // A flat face seen from the side `out` points to.
  void face(const std::vector<Corner> &ring, V3 out, float wear) {
    if (ring.size() < 3)
      return;
    V3 n{};
    for (size_t i = 0; i < ring.size(); ++i) {
      V3 a = ring[i].at, b = ring[(i + 1) % ring.size()].at;
      n = n + V3{(a.y - b.y) * (a.z + b.z), (a.z - b.z) * (a.x + b.x),
                 (a.x - b.x) * (a.y + b.y)};
    }
    float len = std::sqrt(dot(n, n));
    if (len < 1e-9f)
      return;
    n = n * (1 / len);
    bool flip = dot(n, out) < 0;
    if (flip)
      n = n * -1.f;
    uint32_t first = uint32_t(vertices.size());
    for (const auto &c : ring)
      vertices.push_back(
          {c.at, n, axisX, axisZ, c.follow, c.sky, wear, tint, feature});
    for (uint32_t i = 1; i + 1 < ring.size(); ++i) {
      indices.push_back(first);
      indices.push_back(first + (flip ? i + 1 : i));
      indices.push_back(first + (flip ? i : i + 1));
    }
  }
  // A face about a point of its own, for outlines that are not convex.
  void fan(Corner hub, const std::vector<Corner> &rim, V3 out, float wear) {
    for (size_t i = 0; i < rim.size(); ++i)
      face({hub, rim[i], rim[(i + 1) % rim.size()]}, out, wear);
  }
  void append(const Sculpt &other) {
    uint32_t first = uint32_t(vertices.size());
    vertices.insert(vertices.end(), other.vertices.begin(),
                    other.vertices.end());
    for (auto i : other.indices)
      indices.push_back(first + i);
  }
};

// An upright piece: an outline carried from `foot` to `top`.
struct Prism {
  float foot = 0, top = 1;
  float bevel = 0;            // chamfer round the top
  float leanX = 0, leanZ = 0; // tilt of the top
  float skyFoot = .35f;       // open sky at the foot of the sides
  float followTop = 1, followFoot = 1;
  float shoulder =
      0; // height below the top where the shade of the sides breaks
  bool lid = true, floor = false;
  bool convex = true; // the outline has no bays, so the lid is one face
  float rim = 0,
        basin = 0;   // a raised rim round a sunken floor: width and depth
  bool pool = false; // the lid holds water even without a rim
  // Sides are drawn down to these heights instead of the foot where a
  // neighbour hides the rest. One entry an edge, or empty.
  std::vector<float> hem;
};
inline void prism(Sculpt &s, const Outline &o, const Prism &p) {
  const size_t n = o.ring.size();
  if (n < 3)
    return;
  Spot c = o.centre();
  float radius = 0;
  for (auto q : o.ring)
    radius += std::hypot(q.x - c.x, q.z - c.z) / n;
  auto height = [&](Spot q) {
    return p.top + p.leanX * (q.x - c.x) + p.leanZ * (q.z - c.z);
  };
  auto inset = [&](Spot q, float by) {
    float f = 1 - std::min(.8f, by / std::max(radius, 1e-4f));
    return Spot{c.x + (q.x - c.x) * f, c.z + (q.z - c.z) * f};
  };
  auto corner = [&](Spot q, float y, float sky, float follow) {
    return Corner{{q.x, y, q.z}, sky, follow};
  };
  std::vector<Corner> crown, brim;
  for (auto q : o.ring) {
    Spot in = inset(q, p.bevel);
    crown.push_back(corner(in, height(in), 1, p.followTop));
    brim.push_back(corner(q, height(q) - p.bevel, 1, p.followTop));
  }
  if (p.lid) {
    if (p.rim > 0) {
      // The rim stands proud; the floor inside it holds water.
      std::vector<Corner> lip, bed;
      for (auto q : o.ring) {
        Spot in = inset(q, p.bevel + p.rim);
        lip.push_back(corner(in, height(in), 1, p.followTop));
        Spot low = inset(q, p.bevel + p.rim * 1.6f);
        bed.push_back(corner(low, height(low) - p.basin, .8f, p.followTop));
      }
      for (size_t i = 0; i < n; ++i) {
        size_t j = (i + 1) % n;
        s.face({crown[i], crown[j], lip[j], lip[i]}, {0, 1, 0}, .5f);
        s.face({lip[i], lip[j], bed[j], bed[i]}, {0, 1, 0}, 0);
      }
      float kept = s.feature;
      s.feature = 1;
      s.fan(corner(c, p.top - p.basin, .8f, p.followTop), bed, {0, 1, 0}, 0);
      s.feature = kept;
    } else {
      float kept = s.feature;
      if (p.pool)
        s.feature = 1;
      if (p.convex)
        s.face(crown, {0, 1, 0}, 0);
      else
        s.fan(corner(c, p.top, 1, p.followTop), crown, {0, 1, 0}, 0);
      s.feature = kept;
    }
  }
  for (size_t i = 0; i < n; ++i) {
    size_t j = (i + 1) % n;
    Spot a = o.ring[i], b = o.ring[j];
    V3 out{b.z - a.z, 0, a.x - b.x};
    if (out.x * ((a.x + b.x) * .5f - c.x) + out.z * ((a.z + b.z) * .5f - c.z) <
        0)
      out = out * -1.f;
    if (p.bevel > 0)
      s.face({crown[i], crown[j], brim[j], brim[i]},
             out + V3{0, std::sqrt(dot(out, out)), 0}, 1);
    bool hemmed = !p.hem.empty();
    float low = hemmed ? p.hem[i] : p.foot;
    float follow = hemmed && p.hem[i] > p.foot ? p.followTop : p.followFoot;
    if (hemmed && low >= std::min(brim[i].at.y, brim[j].at.y))
      continue;
    Corner fa = corner(a, low, p.skyFoot, follow),
           fb = corner(b, low, p.skyFoot, follow);
    float break_ = std::min(brim[i].at.y, brim[j].at.y) - p.shoulder;
    if (p.shoulder > 0 && break_ > low + .05f) {
      float shade = p.skyFoot + (1 - p.skyFoot) * .45f;
      Corner ma = corner(a, break_, shade, p.followTop),
             mb = corner(b, break_, shade, p.followTop);
      s.face({brim[i], brim[j], mb, ma}, out, 0);
      s.face({ma, mb, fb, fa}, out, 0);
    } else
      s.face({brim[i], brim[j], fb, fa}, out, 0);
  }
  if (p.floor) {
    std::vector<Corner> under;
    for (auto q : o.ring)
      under.push_back(corner(q, p.foot, p.skyFoot * .7f, p.followFoot));
    if (p.convex)
      s.face(under, {0, -1, 0}, 0);
    else
      s.fan(corner(c, p.foot, p.skyFoot * .7f, p.followFoot), under, {0, -1, 0},
            0);
  }
}

// Keeps the part of a convex outline where nx x + nz z <= d. The cut edge is
// recorded as facing `neighbour`.
inline Outline clipped(const Outline &o, float nx, float nz, float d,
                       int neighbour) {
  Outline r;
  const size_t n = o.ring.size();
  for (size_t i = 0; i < n; ++i) {
    Spot a = o.ring[i], b = o.ring[(i + 1) % n];
    float da = nx * a.x + nz * a.z - d, db = nx * b.x + nz * b.z - d;
    if (da <= 0) {
      r.ring.push_back(a);
      r.across.push_back(o.across[i]);
    }
    if ((da <= 0) != (db <= 0)) {
      float t = da / (da - db);
      r.ring.push_back({a.x + (b.x - a.x) * t, a.z + (b.z - a.z) * t});
      r.across.push_back(da <= 0 ? neighbour : o.across[i]);
    }
  }
  return r;
}
// Smallest convex outline round a set of points.
inline Outline hull(std::vector<Spot> points) {
  std::sort(points.begin(), points.end(), [](Spot a, Spot b) {
    return a.x < b.x || (a.x == b.x && a.z < b.z);
  });
  auto turn = [](Spot o, Spot a, Spot b) {
    return (a.x - o.x) * (b.z - o.z) - (a.z - o.z) * (b.x - o.x);
  };
  std::vector<Spot> h(points.size() * 2);
  size_t k = 0;
  for (size_t i = 0; i < points.size(); ++i) {
    while (k >= 2 && turn(h[k - 2], h[k - 1], points[i]) <= 0)
      --k;
    h[k++] = points[i];
  }
  for (size_t i = points.size() - 1, t = k + 1; i > 0; --i) {
    while (k >= t && turn(h[k - 2], h[k - 1], points[i - 1]) <= 0)
      --k;
    h[k++] = points[i - 1];
  }
  h.resize(k > 1 ? k - 1 : k);
  Outline o;
  o.ring = h;
  o.across.assign(h.size(), -1);
  return o;
}

// Cooling joints: a jittered triangular lattice of column axes and the cell
// each one owns. A border ring of axes that carry no column squares off the
// cells along the edge.
struct Lattice {
  int cols = 0, rows = 0;
  float pitch = 1;
  std::vector<Spot> sites; // (cols + 2) x (rows + 2)
  std::vector<Outline> cells;
  int index(int i, int j) const { return (j + 1) * (cols + 2) + i + 1; }
  bool inner(int site) const {
    int i = site % (cols + 2) - 1, j = site / (cols + 2) - 1;
    return i >= 0 && i < cols && j >= 0 && j < rows;
  }
  float halfWidth() const { return .5f * pitch * (cols + .5f); }
  float halfDepth() const { return .5f * pitch * .866f * rows; }
};
inline Lattice lattice(int cols, int rows, float pitch, float jitter, float gap,
                       Dice &dice) {
  Lattice l;
  l.cols = cols;
  l.rows = rows;
  l.pitch = pitch;
  for (int j = -1; j <= rows; ++j)
    for (int i = -1; i <= cols; ++i)
      l.sites.push_back({pitch * (i - (cols - 1) * .5f + .5f * (j & 1) - .25f +
                                  jitter * (dice.unit() - .5f)),
                         pitch * ((j - (rows - 1) * .5f) * .866f +
                                  jitter * (dice.unit() - .5f))});
  l.cells.resize(l.sites.size());
  for (size_t s = 0; s < l.sites.size(); ++s) {
    if (!l.inner(int(s)))
      continue;
    Spot at = l.sites[s];
    Outline cell;
    float r = 1.5f * pitch;
    cell.ring = {{at.x - r, at.z - r},
                 {at.x + r, at.z - r},
                 {at.x + r, at.z + r},
                 {at.x - r, at.z + r}};
    cell.across.assign(4, -1);
    for (size_t k = 0; k < l.sites.size(); ++k) {
      if (k == s)
        continue;
      float dx = l.sites[k].x - at.x, dz = l.sites[k].z - at.z,
            far = dx * dx + dz * dz;
      if (far > 5.3f * pitch * pitch)
        continue;
      cell = clipped(cell, dx, dz,
                     dx * (at.x + dx * .5f) + dz * (at.z + dz * .5f), int(k));
    }
    l.cells[s] = cell.grown(1 - gap, cell.centre());
  }
  return l;
}

// One column of a colonnade.
struct Stand {
  float top = 0;
  bool present = false;
  float leanX = 0, leanZ = 0, tint = .5f;
};
// A rock as the renderer draws it: three levels of detail and how it meets
// the ground.
struct Form {
  std::array<Sculpt, 3> detail;
  float halfWidth = 1,
        halfDepth = 1; // of the ground it stands on, in mesh units
  int kind = 0; // 0 jointed basalt, 1 bedded rock, 2 loose stone, 3 sinter
  // How it stands: 0 rooted, upright with each piece set where its own
  // ground is; 1 upright in one body; 2 tumbled, lying any way up.
  int stance = 0;
  // Reach of the part above ground from the origin, and of everything.
  float seen() const { return extent(-.6f); }
  float bound() const {
    return extent(-1e9f) + (stance == 0 ? 2 * halfDepth : 0);
  }

private:
  float extent(float above) const {
    float far = 0;
    for (const auto &v : detail[0].vertices)
      if (v.pos.y >= above)
        far = std::max(far, dot(v.pos, v.pos));
    return std::sqrt(far);
  }
};

// Columns of one flow. Their tops keep `followTop` of the rise of the ground
// under them, so a colonnade set on a scarp steps up it in tiers: the front
// ranks stand tall above the foot of the slope and the rear ranks run into
// it. A side is drawn only as far down as a neighbour could leave it bare.
inline Sculpt colonnade(const Lattice &l, const std::vector<Stand> &stands,
                        float followTop, float root, int detail) {
  Sculpt s;
  for (size_t site = 0; site < l.sites.size(); ++site) {
    if (!l.inner(int(site)) || !stands[site].present)
      continue;
    const Outline &cell = l.cells[site];
    const Stand &stand = stands[site];
    Prism p;
    p.top = stand.top * l.pitch;
    p.foot = -root * l.pitch;
    p.bevel = detail == 0 ? .075f * l.pitch : 0;
    p.leanX = stand.leanX;
    p.leanZ = stand.leanZ;
    p.followTop = followTop;
    p.skyFoot = .5f;
    p.shoulder = detail == 0 ? 1.1f * l.pitch : 0;
    // The ground may differ by nearly two pitches between neighbours on the
    // steepest scarp, and a top follows a share of that.
    float slack = (1.9f * (1 - followTop) + .35f) * l.pitch;
    for (int next : cell.across) {
      bool open = next < 0 || !l.inner(next) || !stands[next].present;
      float hem = open
                      ? p.foot
                      : std::min(stand.top, stands[next].top) * l.pitch - slack;
      // From far off only the risers between tiers and the outer faces show.
      if (!open && detail == 2 && stands[next].top > stand.top - .5f)
        hem = p.top;
      p.hem.push_back(hem);
    }
    s.axisX = l.sites[site].x;
    s.axisZ = l.sites[site].z;
    s.tint = stand.tint;
    prism(s, cell, p);
  }
  return s;
}
// The same columns at a quarter of the count for the far level: each coarse
// column takes the tallest fine column it replaces.
inline Sculpt colonnadeFar(const Lattice &fine,
                           const std::vector<Stand> &stands, float followTop,
                           float root, uint32_t seed) {
  Dice dice(seed);
  Lattice coarse = lattice((fine.cols + 1) / 2, (fine.rows + 1) / 2,
                           fine.pitch * 2, .18f, .03f, dice);
  std::vector<Stand> merged(coarse.sites.size());
  for (size_t site = 0; site < fine.sites.size(); ++site) {
    if (!fine.inner(int(site)) || !stands[site].present)
      continue;
    size_t best = 0;
    float nearest = 1e9f;
    for (size_t k = 0; k < coarse.sites.size(); ++k) {
      if (!coarse.inner(int(k)))
        continue;
      float d = std::hypot(coarse.sites[k].x - fine.sites[site].x,
                           coarse.sites[k].z - fine.sites[site].z);
      if (d < nearest) {
        nearest = d;
        best = k;
      }
    }
    Stand &m = merged[best];
    m.top = m.present ? std::max(m.top, stands[site].top / 2)
                      : stands[site].top / 2;
    m.present = true;
    m.tint = stands[site].tint;
  }
  return colonnade(coarse, merged, followTop, root * .5f, 2);
}

// A slab of the flow's rubbly top left standing on a few columns: it
// overhangs them and throws its shadow down the colonnade.
inline void capstone(Sculpt &s, const Lattice &l,
                     const std::vector<Stand> &stands, int site,
                     float followTop, Dice &dice, int detail) {
  std::vector<Spot> points;
  float seat = 0;
  Spot at = l.sites[site];
  for (size_t k = 0; k < l.sites.size(); ++k) {
    if (!l.inner(int(k)) || !stands[k].present)
      continue;
    if (std::hypot(l.sites[k].x - at.x, l.sites[k].z - at.z) > 1.25f * l.pitch)
      continue;
    seat = std::max(seat, stands[k].top * l.pitch);
    for (auto p : l.cells[k].ring)
      points.push_back(p);
  }
  if (points.size() < 3)
    return;
  Outline o = hull(points);
  Spot c = o.centre();
  o = o.grown(1.16f, {c.x, c.z - .2f * l.pitch});
  Prism p;
  p.foot = seat - .05f * l.pitch;
  p.top = seat + dice.range(.45f, .95f) * l.pitch;
  p.bevel = detail == 0 ? .11f * l.pitch : 0;
  p.leanX = dice.range(-.07f, .07f);
  p.leanZ = dice.range(-.07f, .07f);
  p.followTop = p.followFoot = followTop;
  p.skyFoot = .28f;
  p.floor = true;
  s.axisX = c.x;
  s.axisZ = c.z;
  s.tint = dice.unit();
  prism(s, o, p);
}

inline float ease(float lo, float hi, float value) {
  float x = std::clamp((value - lo) / (hi - lo), 0.f, 1.f);
  return x * x * (3 - 2 * x);
}
// Smooth pseudo-random value along a line, for tier lines that wander.
inline float wander(float x, uint32_t seed) {
  auto knot = [&](int i) {
    uint32_t h = (uint32_t(i) * 2654435761u) ^ (seed * 40503u);
    h ^= h >> 15;
    h *= 2246822519u;
    h ^= h >> 13;
    return float(h & 0xffff) / 65535.f;
  };
  float f = std::floor(x), t = x - f;
  t = t * t * (3 - 2 * t);
  return knot(int(f)) * (1 - t) + knot(int(f) + 1) * t;
}

enum class Colonnade { Tiers, Wall, Prow, Pillars, Pavement };
inline Form basalt(Colonnade style, uint32_t seed) {
  Dice dice(seed);
  int cols = 13, rows = 8;
  float followTop = .45f;
  if (style == Colonnade::Wall) {
    cols = 16;
    rows = 6;
    followTop = .40f;
  } else if (style == Colonnade::Prow) {
    cols = 10;
    rows = 9;
    followTop = .50f;
  } else if (style == Colonnade::Pillars) {
    cols = 9;
    rows = 8;
    followTop = .85f;
  } else if (style == Colonnade::Pavement) {
    cols = 11;
    rows = 11;
    followTop = 1;
  }
  Lattice l = lattice(cols, rows, 1, .34f, .045f, dice);
  std::vector<Stand> stands(l.sites.size());
  float hw = l.halfWidth(), hd = l.halfDepth();
  for (size_t site = 0; site < l.sites.size(); ++site) {
    if (!l.inner(int(site)))
      continue;
    Spot at = l.sites[site];
    float x = at.x / hw,
          z = at.z /
              hd; // -1 at the left and the front, 1 at the right and the back
    Stand &stand = stands[site];
    stand.present = true;
    stand.tint = dice.unit();
    stand.leanX = dice.range(-.09f, .09f);
    stand.leanZ = dice.range(-.09f, .09f);
    float ragged = dice.unit();
    // The cluster has no corners: its plan is a lens along the scarp, frayed
    // at the rim, and it sinks toward both ends so that the next cluster
    // along takes over without a gable between them.
    float edge = std::hypot(x, z * .92f) +
                 .16f * (wander(std::atan2(z, x) * 2.6f + 40, seed) - .5f);
    if (edge > .86f && dice.chance((edge - .86f) * 5.f))
      stand.present = false;
    float wane = 1 - .55f * ease(.45f, 1.05f, std::abs(x));
    if (style == Colonnade::Tiers) {
      // Three tiers whose risers wander across the cluster.
      float first = -.55f + .30f * (wander(at.x * .31f, seed) - .5f),
            second = .12f + .34f * (wander(at.x * .27f + 9, seed) - .5f);
      stand.top = z < first ? .25f + 1.5f * ragged * ragged
                            : (z < second ? 5.4f + 1.3f * ragged
                                          : 8.6f + 1.6f * ragged) *
                                  wane;
      if (z < first && dice.chance(.30f))
        stand.present = false;
    } else if (style == Colonnade::Wall) {
      float lip = -.62f + .26f * (wander(at.x * .36f, seed) - .5f);
      stand.top =
          z < lip
              ? .2f + 1.2f * ragged * ragged
              : (7.2f + 1.8f * wander(at.x * .22f + 3, seed) + .9f * ragged) *
                    wane;
      if (z < lip && dice.chance(.38f))
        stand.present = false;
    } else if (style == Colonnade::Prow) {
      float crest = 1 - .62f * std::pow(std::abs(x), 1.4f);
      float tier = z < -.5f ? .35f : z < .1f ? .68f : 1;
      stand.top = (9.8f * crest * tier + 1.1f * ragged) * (.55f + .45f * crest);
      if (stand.top < 1.6f && dice.chance(.4f))
        stand.present = false;
    } else if (style == Colonnade::Pillars) {
      // A few pillars the retreating scarp left behind, in stubs and rubble.
      float knot = std::hypot(x + .25f, z + .1f),
            other = std::hypot(x - .45f, z - .3f) * 1.5f;
      float core = std::min(knot, other);
      stand.top = core < .34f   ? 9.5f + 4.5f * ragged
                  : core < .52f ? 3.f + 3.5f * ragged
                                : .2f + .9f * ragged;
      stand.present = core < .52f ? !dice.chance(.12f) : dice.chance(.34f);
    } else {
      // Stubs, tallest in the middle of the patch and down to nothing at
      // its rim.
      stand.top =
          (.10f + 1.05f * ragged * ragged) * (1 - .8f * ease(.3f, 1.f, edge));
      stand.present = stand.present && !dice.chance(.14f);
      stand.leanX *= .5f;
      stand.leanZ *= .5f;
    }
    // Here and there a column has broken off short.
    if (stand.top > 3 && dice.chance(.13f)) {
      stand.top *= dice.range(.35f, .72f);
      stand.leanX = dice.range(-.3f, .3f);
      stand.leanZ = dice.range(-.3f, .3f);
    }
  }
  Form form;
  form.kind = 0;
  form.stance = 0;
  form.halfWidth = hw;
  form.halfDepth = hd;
  const float root = 2.6f;
  for (int detail = 0; detail < 2; ++detail) {
    form.detail[detail] = colonnade(l, stands, followTop, root, detail);
    if (style == Colonnade::Pavement)
      continue;
    Dice caps(seed * 31u + 7u);
    for (size_t site = 0; site < l.sites.size(); ++site) {
      if (!l.inner(int(site)) || !stands[site].present || stands[site].top < 5)
        continue;
      if (caps.chance(style == Colonnade::Pillars ? .07f : .03f))
        capstone(form.detail[detail], l, stands, int(site), followTop, caps,
                 detail);
    }
  }
  form.detail[2] = colonnadeFar(l, stands, followTop, root, seed * 13u + 5u);
  return form;
}

// ---------------------------------------------------------------------------
// Convex blocks: a box cut by planes until it looks broken off a face.
struct Block {
  std::vector<std::vector<V3>> faces;
  std::vector<V3> normals;
};
inline Block boxBlock(float hx, float hy, float hz) {
  Block b;
  auto quad = [&](V3 n, V3 a, V3 c, V3 d, V3 e) {
    b.faces.push_back({a, c, d, e});
    b.normals.push_back(n);
  };
  quad({1, 0, 0}, {hx, -hy, -hz}, {hx, hy, -hz}, {hx, hy, hz}, {hx, -hy, hz});
  quad({-1, 0, 0}, {-hx, -hy, hz}, {-hx, hy, hz}, {-hx, hy, -hz},
       {-hx, -hy, -hz});
  quad({0, 1, 0}, {-hx, hy, -hz}, {-hx, hy, hz}, {hx, hy, hz}, {hx, hy, -hz});
  quad({0, -1, 0}, {-hx, -hy, hz}, {-hx, -hy, -hz}, {hx, -hy, -hz},
       {hx, -hy, hz});
  quad({0, 0, 1}, {-hx, -hy, hz}, {hx, -hy, hz}, {hx, hy, hz}, {-hx, hy, hz});
  quad({0, 0, -1}, {hx, -hy, -hz}, {-hx, -hy, -hz}, {-hx, hy, -hz},
       {hx, hy, -hz});
  return b;
}
// Keeps the part of the block where n . p <= d.
inline void cut(Block &b, V3 n, float d) {
  n = unit(n);
  std::vector<V3> rim;
  Block r;
  for (size_t f = 0; f < b.faces.size(); ++f) {
    const auto &poly = b.faces[f];
    std::vector<V3> kept;
    for (size_t i = 0; i < poly.size(); ++i) {
      V3 a = poly[i], c = poly[(i + 1) % poly.size()];
      float da = dot(n, a) - d, dc = dot(n, c) - d;
      if (da <= 0)
        kept.push_back(a);
      if ((da <= 0) != (dc <= 0)) {
        V3 hit = a + (c - a) * (da / (da - dc));
        kept.push_back(hit);
        rim.push_back(hit);
      }
    }
    if (kept.size() >= 3) {
      r.faces.push_back(kept);
      r.normals.push_back(b.normals[f]);
    }
  }
  if (rim.size() >= 3) {
    V3 centre{};
    for (auto p : rim)
      centre = centre + p * (1.f / rim.size());
    V3 u = unit(cross(n, std::abs(n.y) < .9f ? V3{0, 1, 0} : V3{1, 0, 0})),
       v = cross(n, u);
    std::sort(rim.begin(), rim.end(), [&](V3 a, V3 c) {
      return std::atan2(dot(a - centre, v), dot(a - centre, u)) <
             std::atan2(dot(c - centre, v), dot(c - centre, u));
    });
    std::vector<V3> cap;
    for (auto p : rim)
      if (cap.empty() || dot(p - cap.back(), p - cap.back()) > 1e-8f)
        cap.push_back(p);
    if (cap.size() > 1 &&
        dot(cap.front() - cap.back(), cap.front() - cap.back()) < 1e-8f)
      cap.pop_back();
    if (cap.size() >= 3) {
      r.faces.push_back(cap);
      r.normals.push_back(n);
    }
  }
  b = r;
}
// Emits a block with every edge chamfered by `bevel` and every corner
// faceted. Faces, chamfers and corner facets are all flat.
inline void emit(Sculpt &s, const Block &b, float bevel, V3 scale, V3 offset,
                 float lowSky) {
  auto place = [&](V3 p) {
    return V3{p.x * scale.x + offset.x, p.y * scale.y + offset.y,
              p.z * scale.z + offset.z};
  };
  auto sky = [&](V3 p, V3 n) {
    return std::clamp(lowSky + (1 - lowSky) * (.5f + .35f * p.y + .35f * n.y),
                      lowSky, 1.f);
  };
  // Weld corners so that faces know which of them meet.
  std::vector<V3> points;
  std::vector<std::vector<int>> loops;
  auto weld = [&](V3 p) {
    for (size_t i = 0; i < points.size(); ++i)
      if (dot(points[i] - p, points[i] - p) < 1e-7f)
        return int(i);
    points.push_back(p);
    return int(points.size() - 1);
  };
  std::vector<V3> normals;
  for (size_t f = 0; f < b.faces.size(); ++f) {
    std::vector<int> loop;
    for (auto p : b.faces[f]) {
      int id = weld(p);
      if (loop.empty() || (loop.back() != id && loop.front() != id))
        loop.push_back(id);
    }
    if (loop.size() < 3)
      continue;
    // Counter-clockwise seen from outside.
    V3 n{};
    for (size_t i = 0; i < loop.size(); ++i) {
      V3 a = points[loop[i]], c = points[loop[(i + 1) % loop.size()]];
      n = n + V3{(a.y - c.y) * (a.z + c.z), (a.z - c.z) * (a.x + c.x),
                 (a.x - c.x) * (a.y + c.y)};
    }
    if (dot(n, b.normals[f]) < 0)
      std::reverse(loop.begin(), loop.end());
    loops.push_back(loop);
    normals.push_back(unit(b.normals[f]));
  }
  if (bevel <= 0) {
    for (size_t f = 0; f < loops.size(); ++f) {
      std::vector<Corner> ring;
      for (int id : loops[f])
        ring.push_back({place(points[id]), sky(points[id], normals[f]), 1});
      s.face(ring, normals[f], 0);
    }
    return;
  }
  // Each face drawn inside its own outline.
  std::vector<std::vector<V3>> inner(loops.size());
  std::map<std::pair<int, int>, std::pair<int, int>>
      edges; // directed edge to face and corner
  for (size_t f = 0; f < loops.size(); ++f) {
    const auto &loop = loops[f];
    float shortest = 1e9f;
    for (size_t i = 0; i < loop.size(); ++i)
      shortest =
          std::min(shortest,
                   std::sqrt(dot(
                       points[loop[i]] - points[loop[(i + 1) % loop.size()]],
                       points[loop[i]] - points[loop[(i + 1) % loop.size()]])));
    float by = std::min(bevel, .3f * shortest);
    for (size_t i = 0; i < loop.size(); ++i) {
      V3 before = points[loop[(i + loop.size() - 1) % loop.size()]],
         here = points[loop[i]], after = points[loop[(i + 1) % loop.size()]];
      V3 m1 = cross(normals[f], unit(here - before)),
         m2 = cross(normals[f], unit(after - here));
      inner[f].push_back(here +
                         (m1 + m2) * (by / std::max(.35f, 1 + dot(m1, m2))));
      edges[{loop[i], loop[(i + 1) % loop.size()]}] = {int(f), int(i)};
    }
    std::vector<Corner> ring;
    for (auto p : inner[f])
      ring.push_back({place(p), sky(p, normals[f]), 1});
    s.face(ring, normals[f], 0);
  }
  for (const auto &[edge, where] : edges) {
    auto twin = edges.find({edge.second, edge.first});
    if (twin == edges.end() || where.first > twin->second.first)
      continue;
    int fa = where.first, ia = where.second, fb = twin->second.first,
        ib = twin->second.second;
    size_t na = loops[fa].size(), nb = loops[fb].size();
    V3 a0 = inner[fa][ia], a1 = inner[fa][(ia + 1) % na], b0 = inner[fb][ib],
       b1 = inner[fb][(ib + 1) % nb];
    V3 out = normals[fa] + normals[fb];
    s.face({{place(a0), sky(a0, out), 1},
            {place(b1), sky(b1, out), 1},
            {place(b0), sky(b0, out), 1},
            {place(a1), sky(a1, out), 1}},
           out, .8f);
  }
  for (size_t v = 0; v < points.size(); ++v) {
    std::vector<V3> fanned;
    V3 out{};
    for (size_t f = 0; f < loops.size(); ++f)
      for (size_t i = 0; i < loops[f].size(); ++i)
        if (loops[f][i] == int(v)) {
          fanned.push_back(inner[f][i]);
          out = out + normals[f];
        }
    if (fanned.size() < 3)
      continue;
    out = unit(out);
    V3 centre{};
    for (auto p : fanned)
      centre = centre + p * (1.f / fanned.size());
    V3 u = unit(cross(out, std::abs(out.y) < .9f ? V3{0, 1, 0} : V3{1, 0, 0})),
       w = cross(out, u);
    std::sort(fanned.begin(), fanned.end(), [&](V3 a, V3 c) {
      return std::atan2(dot(a - centre, w), dot(a - centre, u)) <
             std::atan2(dot(c - centre, w), dot(c - centre, u));
    });
    std::vector<Corner> ring;
    for (auto p : fanned)
      ring.push_back({place(p), sky(p, out), 1});
    s.face(ring, out, 1);
  }
}
// A block broken off a face: `cuts` planes at random, the deepest first so
// that a coarser level made from fewer of them keeps the same bulk.
inline Block boulder(Dice &dice, int cuts, float squat, float slab) {
  struct Plane {
    V3 n;
    float d;
  };
  std::vector<Plane> planes;
  for (int i = 0; i < 16; ++i) {
    float y = dice.range(-1, 1), a = dice.range(0, 6.2831853f),
          r = std::sqrt(std::max(0.f, 1 - y * y));
    V3 n{r * std::cos(a), y, r * std::sin(a)};
    planes.push_back({n, dice.range(.52f, .93f)});
  }
  std::sort(planes.begin(), planes.end(),
            [](const Plane &a, const Plane &c) { return a.d < c.d; });
  Block b = boxBlock(.95f, .95f * squat, .95f * (1 - .25f * slab));
  for (int i = 0; i < cuts && i < int(planes.size()); ++i)
    cut(b, {planes[i].n.x, planes[i].n.y / squat, planes[i].n.z}, planes[i].d);
  return b;
}
inline Form stone(uint32_t seed, float squat, float slab) {
  Form form;
  form.kind = 2;
  form.stance = 2;
  for (int detail = 0; detail < 3; ++detail) {
    Dice dice(seed);
    Block b = boulder(dice, detail == 2 ? 6 : 13, squat, slab);
    form.detail[detail].tint = Dice(seed * 7u).unit();
    emit(form.detail[detail], b, detail == 0 ? .075f : 0, {1, 1, 1}, {0, 0, 0},
         .35f);
  }
  return form;
}
// A fan of scree: a few dozen stones, each rooted where its own ground is.
inline Form scree(uint32_t seed) {
  Form form;
  form.kind = 2;
  form.stance = 0;
  form.halfWidth = form.halfDepth = 1;
  struct Stone {
    float x, z, size, squat, sink;
    uint32_t seed;
    float tint;
  };
  Dice dice(seed);
  std::vector<Stone> stones;
  for (int i = 0; i < 30; ++i) {
    float r = std::sqrt(dice.unit()) * .95f, a = dice.range(0, 6.2831853f),
          u = dice.unit();
    stones.push_back({r * std::cos(a), r * std::sin(a), .06f + .24f * u * u * u,
                      dice.range(.55f, .95f), dice.range(.28f, .5f),
                      dice.next(), dice.unit()});
  }
  std::sort(stones.begin(), stones.end(),
            [](const Stone &a, const Stone &b) { return a.size > b.size; });
  const int counts[3] = {30, 14, 6}, cuts[3] = {9, 6, 4};
  for (int detail = 0; detail < 3; ++detail)
    for (int i = 0; i < counts[detail]; ++i) {
      const Stone &st = stones[i];
      Dice own(st.seed);
      Block b = boulder(own, cuts[detail], st.squat, 0);
      Sculpt &s = form.detail[detail];
      s.axisX = st.x;
      s.axisZ = st.z;
      s.tint = st.tint;
      emit(s, b, detail == 0 && i < 4 ? .08f : 0, {st.size, st.size, st.size},
           {st.x, st.size * st.squat * (.9f - 2 * st.sink), st.z}, .4f);
    }
  return form;
}

// ---------------------------------------------------------------------------
// Bedded rock: a pile of beds, each a slab broken off along its joints. The
// massive beds stand proud and the partings between them are cut back, so the
// pile reads from a distance as the mesa wall it was left standing from.
inline Block slab(Dice &dice, float hx, float hy, float hz, int cuts) {
  Block b = boxBlock(hx, hy, hz);
  for (int i = 0; i < cuts; ++i) {
    // Joints stand near the vertical, so the bedding planes stay level.
    float a = dice.range(0, 6.2831853f), tilt = dice.range(-.3f, .3f);
    V3 n{std::cos(a), tilt, std::sin(a)};
    float reach = std::abs(n.x) * hx + std::abs(n.z) * hz;
    cut(b, n, reach * dice.range(.60f, .93f));
  }
  return b;
}
// `girth` and `reach` give the half-width and the half-depth of the pile at
// each height from 0 at the ground to 1 at the top. A pile that is `backed`
// keeps its rear face in one plane, the wall it stands against, and its
// beds step in from the front as it rises.
template <class Girth, class Reach>
Form bedded(uint32_t seed, float tall, bool backed, Girth girth, Reach reach) {
  struct Bed {
    float foot, top, halfX, halfZ, x, z, tint;
    bool massive;
    uint32_t seed;
  };
  Dice dice(seed);
  std::vector<Bed> beds;
  auto centre = [&](float halfZ) { return backed ? reach(0) - halfZ : 0.f; };
  // The root: one block well into the ground.
  beds.push_back({-3, .35f, girth(0) * 1.08f, reach(0) * 1.08f, 0,
                  centre(reach(0) * 1.08f), dice.unit(), true, dice.next()});
  float y = .35f, driftX = 0, driftZ = 0;
  bool massive = false;
  while (y < tall - .05f) {
    Bed b;
    b.massive = massive;
    float thick = massive ? dice.range(.9f, 2.3f) : dice.range(.16f, .34f);
    b.foot = y;
    b.top = std::min(tall, y + thick);
    float at = std::clamp(.5f * (b.foot + b.top) / tall, 0.f, 1.f);
    float grow = massive ? dice.range(.94f, 1.12f) : dice.range(.70f, .82f);
    b.halfX = girth(at) * grow;
    b.halfZ = reach(at) * grow;
    // The pile wanders as it climbs.
    driftX += dice.range(-.11f, .11f) * girth(at);
    driftZ += dice.range(-.07f, .07f) * reach(at);
    b.x = driftX;
    b.z = centre(b.halfZ) + (backed ? 0 : driftZ);
    b.tint = dice.unit();
    b.seed = dice.next();
    beds.push_back(b);
    y = b.top;
    massive = !massive;
  }
  Form form;
  form.kind = 1;
  form.stance = 1;
  form.halfWidth = girth(0) * 1.1f;
  form.halfDepth = reach(0) * 1.1f;
  for (int detail = 0; detail < 3; ++detail) {
    Sculpt &s = form.detail[detail];
    for (size_t i = 0; i < beds.size(); ++i) {
      Bed b = beds[i];
      if (detail == 2) {
        // The far level keeps the massive beds and closes the partings.
        if (!b.massive)
          continue;
        if (i + 1 < beds.size())
          b.top = beds[i + 1].top;
      }
      Dice own(b.seed);
      float hy = .5f * (b.top - b.foot);
      Block block = slab(own, b.halfX, hy, b.halfZ,
                         detail == 2 ? 3
                         : b.massive ? 7
                                     : 5);
      s.tint = b.tint;
      float bevel =
          detail == 0 ? std::min(b.massive ? .16f : .05f, .35f * hy) : 0;
      emit(s, block, bevel, {1, 1, 1}, {b.x, b.foot + hy, b.z},
           b.massive ? .5f : .34f);
    }
  }
  return form;
}
// A fin of the wall left standing proud of it. Its crest runs down and out
// from the wall to a foot well in front.
inline Form buttress(uint32_t seed, float width, float depth) {
  return bedded(
      seed, 10.5f, true,
      [width](float t) { return width * (1 - .38f * std::pow(t, 1.3f)); },
      [depth](float t) { return depth * (1 - .74f * std::pow(t, .85f)); });
}
// A hoodoo: the wind has cut the shaft back under a cap of harder rock.
inline Form spire(uint32_t seed) {
  float neck = .56f + .12f * Dice(seed).unit();
  auto girth = [neck](float t) {
    float shaft = 1.9f * (1 - .70f * std::pow(std::min(t / neck, 1.f), .75f));
    float cap = 1.25f * std::exp(-std::pow((t - .84f) / .11f, 2.f));
    return std::max(.34f, std::max(shaft, cap));
  };
  return bedded(seed, 13, false, girth,
                [girth](float t) { return .86f * girth(t); });
}

// ---------------------------------------------------------------------------
// Sinter: silica a hot spring lays down. Terraces of rimmed pools step down
// from the vent, and cones and pipes stand where steam still escapes.
inline Outline scalloped(Dice &dice, float radius, int lobes, float depth,
                         Spot at) {
  Outline o;
  int points = lobes * 5;
  float phase = dice.range(0, 6.2831853f);
  for (int i = 0; i < points; ++i) {
    float a = 6.2831853f * i / points;
    float r =
        radius *
        (1 - depth +
         depth * std::pow(std::abs(std::sin(.5f * lobes * a + phase)), .6f));
    o.ring.push_back({at.x + r * std::cos(a), at.z + r * std::sin(a)});
    o.across.push_back(-1);
  }
  return o;
}
// A surface of revolution about an upright axis, faceted. `profile` runs
// from the foot upward as pairs of radius and height.
inline void lathe(Sculpt &s, Spot at,
                  const std::vector<std::array<float, 2>> &profile, int sides,
                  float lumps, Dice &dice, int throatFrom) {
  std::vector<float> wobble(sides);
  for (auto &w : wobble)
    w = 1 + lumps * (dice.unit() - .5f);
  s.axisX = at.x;
  s.axisZ = at.z;
  float kept = s.feature;
  for (size_t k = 0; k + 1 < profile.size(); ++k) {
    s.feature = int(k) >= throatFrom ? 2 : kept;
    for (int i = 0; i < sides; ++i) {
      int j = (i + 1) % sides;
      float a = 6.2831853f * i / sides, b = 6.2831853f * j / sides;
      auto point = [&](size_t ring, float angle, float w) {
        float sky = int(ring) > throatFrom
                        ? .25f
                        : std::clamp(.45f + .12f * profile[ring][1], .45f, 1.f);
        return Corner{{at.x + profile[ring][0] * w * std::cos(angle),
                       profile[ring][1],
                       at.z + profile[ring][0] * w * std::sin(angle)},
                      sky,
                      1};
      };
      Corner p0 = point(k, a, wobble[i]), p1 = point(k, b, wobble[j]),
             p2 = point(k + 1, b, wobble[j]), p3 = point(k + 1, a, wobble[i]);
      float mid = .5f * (a + b);
      // Outward and a little up on the flank, inward in the throat.
      bool throat = int(k) >= throatFrom;
      V3 out{std::cos(mid) * (throat ? -1.f : 1.f), .3f,
             std::sin(mid) * (throat ? -1.f : 1.f)};
      s.face({p0, p1, p2, p3}, out, throat ? 0 : .3f);
    }
  }
  s.feature = kept;
}
inline Form sinterMound(uint32_t seed) {
  Form form;
  form.kind = 3;
  form.stance = 1;
  form.halfWidth = form.halfDepth = 3.2f;
  for (int detail = 0; detail < 3; ++detail) {
    Dice dice(seed);
    Sculpt &s = form.detail[detail];
    float radius = 3.1f, y = 0;
    Spot at{0, 0};
    int terraces = 6;
    for (int k = 0; k < terraces; ++k) {
      float rise = dice.range(.22f, .46f);
      int lobes = detail == 2 ? 3 : 5 + int(dice.unit() * 3);
      Outline o = scalloped(dice, radius, lobes, detail == 2 ? .08f : .16f, at);
      if (detail == 2) {
        // The far level keeps one corner a lobe.
        Outline thin;
        for (size_t i = 0; i < o.ring.size(); i += 3) {
          thin.ring.push_back(o.ring[i]);
          thin.across.push_back(-1);
        }
        o = thin;
      }
      Prism p;
      p.foot = k == 0 ? -1.6f : y - .05f;
      p.top = y + rise;
      p.bevel = detail == 0 ? .05f : 0;
      p.skyFoot = .5f;
      p.rim = detail == 2 ? 0 : .13f + .05f * dice.unit();
      p.basin = .07f;
      p.convex = false;
      p.pool = true;
      s.tint = dice.unit();
      prism(s, o, p);
      y += rise;
      // Each terrace sits off-centre on the one below, toward the vent.
      float step = radius * dice.range(.16f, .30f),
            turn = dice.range(-.6f, .6f);
      at = {at.x + .5f * step * std::cos(turn),
            at.z + .5f * step * std::sin(turn)};
      radius -= step;
      if (radius < .5f)
        break;
    }
  }
  return form;
}
inline Form sinterCone(uint32_t seed) {
  Form form;
  form.kind = 3;
  form.stance = 1;
  form.halfWidth = form.halfDepth = 1.6f;
  const int sides[3] = {18, 12, 7};
  for (int detail = 0; detail < 3; ++detail) {
    Dice dice(seed);
    Sculpt &s = form.detail[detail];
    s.tint = dice.unit();
    float tall = dice.range(1.1f, 1.6f);
    // A flaring apron, the cone, the beaded lip and the throat inside it.
    std::vector<std::array<float, 2>> profile = {
        {1.75f, -1.2f},      {1.60f, .0f},        {1.20f, .16f * tall},
        {.78f, .42f * tall}, {.52f, .80f * tall}, {.50f, tall},
        {.36f, tall - .02f}, {.26f, .55f * tall}};
    lathe(s, {0, 0}, profile, sides[detail], .22f, dice, 6);
    // The throat needs a bottom, or the sky shows through the cone.
    std::vector<Corner> plug;
    for (int i = 0; i < 6; ++i) {
      float a = 6.2831853f * i / 6;
      plug.push_back(
          {{.30f * std::cos(a), .56f * tall, .30f * std::sin(a)}, .15f, 1});
    }
    s.feature = 2;
    s.face(plug, {0, 1, 0}, 0);
    s.feature = 0;
  }
  return form;
}
// Sulfides precipitate in knobby layers around a narrow conduit. Keep
// the axis, throat elevation and buried foot of the sinter placement mesh.
inline void sulfideFlue(Sculpt &s, Spot at, float tall, float girth, int detail,
                        Dice &dice) {
  const int sides = detail == 0 ? 32 : detail == 1 ? 18 : 10;
  // Accretion terraces: a rounded, undercut lip over a long sloping upper
  // face. Each terrace bulges toward its own side and tilts a little, so the
  // stack reads as mineral ledges rather than stacked discs.
  constexpr int terraces = 5;
  constexpr std::array<float, terraces> terraceAt{.14f, .31f, .49f, .66f,
                                                  .81f};
  constexpr std::array<float, terraces> terraceReach{.92f, .68f, .78f, .52f,
                                                     .40f};
  constexpr float span = .05f; // terrace thickness as a fraction of height
  const float phase = dice.range(0.f, 6.283f);
  std::array<float, terraces> lobe{}, tilt{};
  for (int k = 0; k < terraces; ++k) {
    lobe[k] = phase + 2.4f * k + dice.range(-.9f, .9f);
    tilt[k] = dice.range(-.035f, .035f);
  }
  // Rings through the growth height: an even spread plus extra rings that
  // round each lip, so every level of detail keeps the same ledges.
  std::vector<float> rings;
  const int even = detail == 0 ? 16 : detail == 1 ? 10 : 6;
  for (int j = 0; j <= even; ++j)
    rings.push_back(float(j) / even);
  static constexpr float lipFine[] = {-.55f, -.36f, -.16f, 0.f, .32f, .8f, 1.5f};
  static constexpr float lipMid[] = {-.5f, -.18f, 0.f, .55f, 1.4f};
  static constexpr float lipCoarse[] = {-.42f, 0.f, .9f};
  for (int k = 0; k < terraces; ++k) {
    if (detail == 0)
      for (float o : lipFine)
        rings.push_back(terraceAt[k] + o * span);
    else if (detail == 1)
      for (float o : lipMid)
        rings.push_back(terraceAt[k] + o * span);
    else
      for (float o : lipCoarse)
        rings.push_back(terraceAt[k] + o * span);
  }
  std::sort(rings.begin(), rings.end());
  std::vector<float> level;
  for (float t : rings)
    if (t >= 0.f && t <= 1.f && (level.empty() || t - level.back() > .006f))
      level.push_back(t);
  level.back() = 1.f;
  const int lip = int(level.size()) - 1;
  s.axisX = at.x;
  s.axisZ = at.z;
  auto corner = [&](int band, int side) {
    float a = 6.2831853f * (side % sides) / sides;
    int ring = std::clamp(band, 0, lip);
    float t = level[ring], shoulder = std::sin(3.14159f * t);
    float ribs = .09f * std::cos(3 * a + phase + 2 * t) +
                 .05f * std::sin(5 * a - phase - 4 * t);
    float stem = .64f + .54f * (1 - t) + .67f * std::exp(-6 * t);
    float flange = 0, under = 0;
    for (int k = 0; k < terraces; ++k) {
      float centre = terraceAt[k] + tilt[k] * std::sin(a - lobe[k] + 1.1f);
      float x = (t - centre) / span;
      float bump = 0;
      if (x < 0)
        bump = x > -.55f ? std::sqrt(1.f - (x / .55f) * (x / .55f)) : 0.f;
      else
        bump = 1.f - std::clamp(x / 1.8f, 0.f, 1.f) *
                         std::clamp(x / 1.8f, 0.f, 1.f) *
                         (3.f - 2.f * std::clamp(x / 1.8f, 0.f, 1.f));
      float facing = .5f + .5f * std::cos(a - lobe[k]);
      float reach = terraceReach[k] * (.30f + .70f * facing * std::sqrt(facing)) *
                    (1.f + .10f * std::sin(3 * a + 1.7f * k));
      if (bump * reach > flange) {
        flange = bump * reach;
        under = x < 0 ? bump : 0.f;
      }
    }
    // Small, rounded knobs of fresh sulfide; never sharp spikes.
    float knobs = std::sin(7 * a + phase + 11 * t) * std::cos(5 * a - 9 * t);
    float w = girth * (stem * (1 + ribs) + .95f * flange) *
              (1.f + .035f * knobs);
    float rim = .5f + .5f * std::cos(3 * a + phase);
    float y = tall * t +
              girth * (.12f * shoulder * std::sin(2 * a + phase + 3 * t) -
                       .22f * rim * t * t * t);
    // The outer lip of a ledge sags under its own weight.
    y -= girth * .07f * flange * (1.f - under);
    if (band < 0)
      y = -1.f;
    if (band > lip) {
      w *= band == lip + 1 ? .67f : .43f;
      y -= band == lip + 1 ? .035f * girth : .25f * tall;
    }
    return Corner{{at.x + w * std::cos(a) +
                       .65f * girth * shoulder * std::cos(phase + 4 * t),
                   y,
                   at.z + w * std::sin(a) +
                       .58f * girth * shoulder * std::sin(phase + 3 * t)},
                  band > lip ? .22f : .62f + .20f * t - .34f * under,
                  1};
  };
  size_t start = s.vertices.size();
  for (int band = -1; band <= lip + 1; ++band) {
    // Keep growth height separate from the positive pool and throat tags.
    s.feature = band > lip ? 2.f : -1.f - level[std::max(0, band)];
    for (int j = 0; j < sides; ++j) {
      float a = 6.2831853f * (j + .5f) / sides;
      float facing = band > lip ? -1.f : 1.f;
      size_t face = s.vertices.size();
      s.face({corner(band, j), corner(band, j + 1), corner(band + 1, j + 1),
              corner(band + 1, j)},
             {facing * std::cos(a), band == lip ? 1.f : .05f,
              facing * std::sin(a)},
             .18f);
      if (band < lip && s.vertices.size() == face + 4) {
        float next = -1.f - level[band + 1];
        s.vertices[face + 2].feature = s.vertices[face + 3].feature = next;
      }
    }
  }
  std::vector<Corner> floor;
  for (int j = 0; j < sides; ++j)
    floor.push_back(corner(lip + 2, j));
  s.fan({{at.x, .74f * tall, at.z}, .15f, 1}, floor, {0, 1, 0}, 0);

  // Mineral crusts are smooth at the scale of the mesh: share normals
  // across faces and leave the fine relief to the material.
  std::map<std::array<float, 4>, V3> shared;
  for (size_t i = start; i < s.vertices.size(); ++i) {
    const auto &v = s.vertices[i];
    auto &n = shared[{v.pos.x, v.pos.y, v.pos.z, v.feature}];
    n = n + v.normal;
  }
  for (size_t i = start; i < s.vertices.size(); ++i) {
    auto &v = s.vertices[i];
    V3 neighbour = unit(shared[{v.pos.x, v.pos.y, v.pos.z, v.feature}]);
    v.normal = unit(v.normal * .12f + neighbour * .88f);
  }
  s.feature = 0;
}
inline Form sulfideCone(uint32_t seed) {
  Form form;
  form.kind = 3;
  form.stance = 1;
  form.halfWidth = form.halfDepth = 1.6f;
  for (int detail = 0; detail < 3; ++detail) {
    Dice dice(seed);
    auto &s = form.detail[detail];
    s.tint = dice.unit();
    float tall = dice.range(1.1f, 1.6f);
    sulfideFlue(s, {0, 0}, tall, .72f, detail, dice);
  }
  return form;
}
inline Form sinterPipes(uint32_t seed, bool submarine = false) {
  Form form;
  form.kind = 3;
  form.stance = 0;
  form.halfWidth = form.halfDepth = 1.4f;
  const int sides[3] = {10, 7, 5}, counts[3] = {9, 7, 4};
  for (int detail = 0; detail < 3; ++detail) {
    Dice dice(seed);
    Sculpt &s = form.detail[detail];
    for (int i = 0; i < (submarine ? counts[0] : counts[detail]); ++i) {
      float r = std::sqrt(dice.unit()) * 1.1f, a = dice.range(0, 6.2831853f);
      float tall = dice.range(.5f, 2.4f) * (1 - .45f * r),
            girth = dice.range(.16f, .30f);
      s.tint = dice.unit();
      std::vector<std::array<float, 2>> profile = {
          {girth * 1.9f, -1.f},       {girth * 1.5f, .0f},
          {girth, .35f * tall},       {girth * .85f, tall},
          {girth * .6f, tall - .01f}, {girth * .45f, .6f * tall}};
      Dice lumps(dice.next());
      Spot axis{r * std::cos(a), r * std::sin(a)};
      if (submarine)
        sulfideFlue(s, axis, tall, girth, detail, lumps);
      else
        lathe(s, axis, profile, sides[detail], .25f, lumps, 4);
    }
    s.axisX = s.axisZ = 0;
  }
  return form;
}

// A breached sill. Two remnants of the cooling colonnade support a ragged
// bridge of entablature. The inner faces continue across its underside.
struct FissureVent {
  Spot foot;
  float height, girth;
};
inline constexpr std::array<FissureVent, 2> fissureVents{{
    {{-.94f, -7.4f}, 2.45f, .55f}, {{1.28f, -8.65f}, 1.73f, .36f}}};
inline Form fissureArch(uint32_t seed) {
  Form form;
  form.halfWidth = 7.5f;
  form.halfDepth = 9.5f;
  // Cross-sections follow a split through the flow from one foot to the other.
  // The two lines describe its eroded opening and its broken outer crest.
  struct Cut {
    float innerX, innerY, outerX, outerY;
  };
  constexpr Cut cuts[] = {
      {-2.72f, -.85f, -5.05f, -.85f}, {-2.43f, 1.04f, -4.47f, 1.63f},
      {-2.30f, 2.34f, -4.10f, 2.96f}, {-1.83f, 3.34f, -3.45f, 4.14f},
      {-1.50f, 3.99f, -2.32f, 4.72f}, {-.75f, 4.42f, -1.28f, 5.40f},
      {-.21f, 4.53f, -.53f, 5.36f},   {.31f, 4.84f, .43f, 5.73f},
      {1.06f, 4.69f, 1.44f, 5.53f},   {1.62f, 4.23f, 2.24f, 5.26f},
      {2.08f, 3.36f, 3.25f, 4.66f},   {2.35f, 2.65f, 3.86f, 3.75f},
      {2.45f, 1.53f, 4.41f, 2.32f},   {2.87f, -.85f, 5.53f, -.85f}};
  for (int lod = 0; lod < 3; ++lod) {
    auto &s = form.detail[lod];
    Dice dice(seed);
    s.feature = -3.f; // Sulfur crust on the exposed entablature.
    const size_t nCuts = std::size(cuts);
    const int sub = lod == 0 ? 3 : lod == 1 ? 2 : 1;
    const size_t totalSteps = (nCuts - 1) * size_t(sub);
    auto sampleCut = [&](float u) -> Cut {
      float f = std::clamp(u, 0.f, float(nCuts - 1));
      size_t i1 = std::min(size_t(f), nCuts - 2);
      size_t i0 = i1 > 0 ? i1 - 1 : 0;
      size_t i2 = i1 + 1;
      size_t i3 = std::min(i1 + 2, nCuts - 1);
      float t = f - float(i1);
      auto catmull = [&](float p0, float p1, float p2, float p3) {
        return .5f * ((2.f * p1) + (-p0 + p2) * t +
                      (2.f * p0 - 5.f * p1 + 4.f * p2 - p3) * t * t +
                      (-p0 + 3.f * p1 - 3.f * p2 + p3) * t * t * t);
      };
      return {catmull(cuts[i0].innerX, cuts[i1].innerX, cuts[i2].innerX, cuts[i3].innerX),
              catmull(cuts[i0].innerY, cuts[i1].innerY, cuts[i2].innerY, cuts[i3].innerY),
              catmull(cuts[i0].outerX, cuts[i1].outerX, cuts[i2].outerX, cuts[i3].outerX),
              catmull(cuts[i0].outerY, cuts[i1].outerY, cuts[i2].outerY, cuts[i3].outerY)};
    };
    constexpr size_t ringN = 12;
    std::array<Corner, ringN> previous{};
    V3 last{};
    for (size_t step = 0; step <= totalSteps; ++step) {
      float u = float(step) / float(sub);
      float frac = float(step) / float(totalSteps);
      Cut cut = sampleCut(u);
      // Organic rocky crags along the basalt span so it never reads as flat slabs.
      float cragIn = .11f * std::sin(u * 2.9f + .4f) + .06f * std::cos(u * 6.3f);
      float cragOut = .18f * std::sin(u * 2.4f + 1.1f) + .09f * std::cos(u * 5.7f + .8f);
      float endTaper = std::sin(3.14159265f * frac);
      V3 inner{cut.innerX + cragIn * .45f * endTaper,
               cut.innerY + cragIn * .65f * endTaper,
               .16f * std::sin(u * 1.8f + .5f)};
      V3 outer{cut.outerX + cragOut * .55f * endTaper,
               cut.outerY + cragOut * endTaper,
               .22f * std::cos(u * 1.5f + .9f)};
      float depth = .94f + .24f * std::sin(u * 2.1f + 1.3f) + .09f * std::cos(u * 4.9f);
      auto edge = [&](float t, float z, float sky, int k) {
        float rib = .07f * std::sin(u * 3.8f + float(k) * 1.7f) +
                    .04f * std::cos(u * 7.1f - float(k) * 2.3f);
        V3 dir = outer - inner;
        return Corner{inner + dir * (t + rib * .28f) + V3{0, rib * .45f * endTaper, (z + rib * .6f) * depth},
                      sky, 0};
      };
      std::array<Corner, ringN> rim{
          edge(0.f, -.48f, .30f, 0),   edge(.14f, -.92f, .44f, 1),
          edge(.42f, -1.08f, .58f, 2), edge(.74f, -1.04f, .72f, 3),
          edge(.96f, -.62f, .90f, 4),  edge(1.f, -.12f, .96f, 5),
          edge(.98f, .48f, 1.f, 6),    edge(.82f, .96f, .82f, 7),
          edge(.48f, 1.04f, .66f, 8),  edge(.18f, .88f, .50f, 9),
          edge(.03f, .52f, .34f, 10),  edge(0.f, .02f, .28f, 11)};
      V3 center = (inner + outer) * .5f;
      s.tint = .24f + .50f * (.5f + .5f * std::sin(u * 3.1f + .7f));
      if (step > 0) {
        for (size_t j = 0; j < rim.size(); ++j) {
          size_t k = (j + 1) % rim.size();
          V3 out =
              (rim[j].at + rim[k].at + previous[j].at + previous[k].at) * .25f -
              (center + last) * .5f;
          s.face({previous[j], previous[k], rim[k]}, out, .32f);
          s.face({previous[j], rim[k], rim[j]}, out, .32f);
        }
      }
      if (step == 0 || step == totalSteps)
        s.face({rim.begin(), rim.end()}, {0, -1, 0}, 0);
      previous = rim;
      last = center;
    }
    // Bury the feet at their local floor height and leave the roof rigid.
    for (auto &p : s.vertices) {
      p.axisX = p.pos.x;
      p.axisZ = p.pos.z;
      p.follow = std::clamp(1.f - p.pos.y / 2.4f, 0.f, 1.f);
    }
    // The ends split into clusters of close, polygonal cooling columns.
    // Weathering lowers the exposed columns and opens long vertical grooves.
    s.feature = -4.f; // Chalk marker bed across the jointed colonnade.
    for (int cluster = 0; cluster < 3; ++cluster) {
      Spot at = cluster == 0   ? Spot{-3.45f, -.28f}
                : cluster == 1 ? Spot{3.70f, .07f}
                               : Spot{-6.55f, -1.03f};
      float pitch = cluster == 2 ? .42f : .48f;
      auto bed = lattice(5, 5, pitch, .43f, .035f, dice);
      for (int row = 0; row < bed.rows; ++row)
        for (int col = 0; col < bed.cols; ++col) {
          int k = bed.index(col, row);
          auto p = bed.sites[k];
          float distance = std::hypot(p.x / .99f, p.z / 1.15f);
          float top = (cluster == 0   ? 5.65f
                       : cluster == 1 ? 6.35f
                                      : 2.8f) +
                      dice.range(-.42f, .29f) -
                      3.1f * std::max(0.f, distance - .53f);
          float topSlope = dice.range(-.72f, .57f);
          float tint = dice.range(.13f, .88f);
          if (distance > 1.25f || top < .4f)
            continue;
          auto column = bed.cells[k].moved(at.x, at.z);
          Prism pr;
          pr.foot = -.75f;
          pr.top = top;
          pr.floor = true;
          pr.bevel = lod == 0 ? .04f : 0;
          pr.leanX = topSlope;
          pr.leanZ = -.27f;
          size_t first = s.vertices.size();
          s.tint = tint;
          s.axisX = at.x + p.x;
          s.axisZ = at.z + p.z;
          pr.followTop = 0;
          prism(s, column, pr);
          // The rock leans as one flow, including each column's fractures.
          float lean = cluster == 1 ? -.12f : .10f;
          for (size_t v = first; v < s.vertices.size(); ++v) {
            auto &pt = s.vertices[v];
            pt.pos.x += lean * pt.pos.y;
            pt.normal = unit(
                {pt.normal.x, pt.normal.y - lean * pt.normal.x, pt.normal.z});
          }
        }
    }
    // Angular blocks shed down either flank. Keep a clear channel under
    // the bridge and the largest blocks at every level of detail.
    s.feature = 0;
    for (int i = 0; i < 46; ++i) {
      float side = dice.chance(.5f) ? -1.f : 1.f;
      float x = side * dice.range(2.80f, 6.38f), z = dice.range(-2.35f, 2.32f);
      float size = dice.range(.16f, .76f), squash = dice.range(.43f, .84f);
      Dice chip(dice.next());
      if (size < .16f + .12f * lod)
        continue;
      s.tint = chip.unit();
      s.axisX = x;
      s.axisZ = z;
      emit(s, boulder(chip, lod == 2 ? 6 : 10, squash, 0), 0,
           {size, size, size}, {x, .27f * size, z}, .39f);
    }
    // Fluid follows the fractured sill and exits beyond the arch at its
    // contact with the ooze. Keep the walkable opening clear at every LOD.
    for (const auto &vent : fissureVents) {
      Dice crust(173 + unsigned(vent.height * 100));
      sulfideFlue(s, vent.foot, vent.height, vent.girth, lod, crust);
    }
  }
  return form;
}

// Every rock the planet stands on its slopes. The order is the mesh index
// the placement shader writes.
enum Index {
  BasaltTiers,
  BasaltWall,
  BasaltProw,
  BasaltPillars,
  BasaltPavement,
  ButtressBroad,
  ButtressNarrow,
  SpireTall,
  SpireCapped,
  BoulderA,
  BoulderB,
  BoulderC,
  BoulderSlab,
  ScreeA,
  ScreeB,
  SinterMound,
  SinterCone,
  SinterPipes,
  EmergentTree, // occupied by the cooked tree in the render library
  FissureArch,
  FormCount
};
// The same list by the names the placement shader knows them by.
struct Named {
  Index index;
  const char *name;
};
inline constexpr Named names[] = {{BasaltTiers, "BASALT_TIERS"},
                                  {BasaltWall, "BASALT_WALL"},
                                  {BasaltProw, "BASALT_PROW"},
                                  {BasaltPillars, "BASALT_PILLARS"},
                                  {BasaltPavement, "BASALT_PAVEMENT"},
                                  {ButtressBroad, "BUTTRESS_BROAD"},
                                  {ButtressNarrow, "BUTTRESS_NARROW"},
                                  {SpireTall, "SPIRE_TALL"},
                                  {SpireCapped, "SPIRE_CAPPED"},
                                  {BoulderA, "BOULDER_A"},
                                  {BoulderB, "BOULDER_B"},
                                  {BoulderC, "BOULDER_C"},
                                  {BoulderSlab, "BOULDER_SLAB"},
                                  {ScreeA, "SCREE_A"},
                                  {ScreeB, "SCREE_B"},
                                  {SinterMound, "SINTER_MOUND"},
                                  {SinterCone, "SINTER_CONE"},
                                  {SinterPipes, "SINTER_PIPES"},
                                  {EmergentTree, "EMERGENT_TREE"},
                                  {FissureArch, "FISSURE_ARCH"}};
static_assert(std::size(names) == FormCount,
              "Every rock form needs its name in the placement shader");
inline std::vector<Form> library() {
  std::vector<Form> forms(FormCount);
  forms[BasaltTiers] = basalt(Colonnade::Tiers, 11);
  forms[BasaltWall] = basalt(Colonnade::Wall, 23);
  forms[BasaltProw] = basalt(Colonnade::Prow, 37);
  forms[BasaltPillars] = basalt(Colonnade::Pillars, 41);
  forms[BasaltPavement] = basalt(Colonnade::Pavement, 53);
  forms[ButtressBroad] = buttress(61, 2.5f, 2.5f);
  forms[ButtressNarrow] = buttress(67, 1.35f, 3.5f);
  forms[SpireTall] = spire(71);
  forms[SpireCapped] = spire(79);
  forms[BoulderA] = stone(83, .82f, 0);
  forms[BoulderB] = stone(89, .70f, 0);
  forms[BoulderC] = stone(97, .92f, 0);
  forms[BoulderSlab] = stone(101, .42f, 1);
  forms[ScreeA] = scree(103);
  forms[ScreeB] = scree(107);
  forms[SinterMound] = sinterMound(109);
  forms[SinterCone] = sinterCone(113);
  forms[SinterPipes] = sinterPipes(127);
  forms[FissureArch] = fissureArch(137);
  return forms;
}
} // namespace planet::rocks
