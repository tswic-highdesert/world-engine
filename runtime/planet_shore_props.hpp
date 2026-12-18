#pragma once
#include "asset_paths.hpp"
#include "planet_ecosystem.hpp"
#include "planet_jungle_props.hpp"
#include "planet_riparian_fauna.hpp"
#include "planet_shore_tracks.hpp"
#include "planet_sites.hpp"
#include "solid_props.hpp"
#include <functional>
#include <optional>

// Compact solid cooked photogrammetry props & fauna for the Brackwater estuary
// and Rocky Intertidal Coast. Strictly excludes Tripo tree/mangrove blobs and
// rounded cobble/rockpool domes — full branching mangroves, dense 3D bank
// clutter, steep canyon cliffs, and sharp angular fractured basalt tidepool
// ledges with glassy water are built in runtime/planet_riparian_foliage.hpp.
namespace planet::shore {

enum Species {
  Otter = 0,
  Crab,
  Boulder,
  Driftwood,
  Pitcher,
  Wader,
  MossSnag,
  Knees,
  Lotus,
  Ledge,
  SeaStack,
  Count
};

constexpr std::array<const char *, Count> names{
    "amphibious-creek-otter",
    "armored-mud-skitterer-crab",
    "barnacle-mussel-basalt-boulder",
    "bleached-coastal-driftwood-snag",
    "brackwater-marsh-pitcher-tuft",
    "estuarine-wader-bird",
    "moss-draped-driftwood-snag",
    "pneumatophore-root-cluster",
    "riparian-cup-lotus-clump",
    "wave-cut-basalt-ledge-cluster",
    "coastal-sea-stack-pinnacle",
};

inline std::optional<float> surveyStage(Axis d) {
  if (d.y <= .99)
    return {};
  float x = float(radius * d.x / d.y), z = float(radius * d.z / d.y);
  if (std::max(std::abs(x), std::abs(z)) >= watershed::extent - 200)
    return {};
  float best = 1e9f;
  std::optional<float> stage;
  auto consider = [&](float offset, float width, float level) {
    float margin = std::abs(offset) - width;
    if (margin < 140 && margin < best) {
      best = margin;
      stage = level;
    }
  };
  float rx = watershed::riverX(z);
  consider(x - rx, x > rx ? watershed::bankWidth(z, 1) : watershed::bankWidth(z, -1),
           watershed::level(z));
  for (int i = 0; i < 4; ++i) {
    const auto &s = watershed::streams[i % 3];
    float along = (x - watershed::riverX(s.join)) * s.side;
    if (along < -12 || along > s.length + 500)
      continue;
    float mid = watershed::creekZ(s, along), width = watershed::creekWidth(s, along);
    if (i == 3) {
      if (along < 3170 || along > 10535)
        continue;
      mid += watershed::braidOffset(along);
      width *= .69f;
    }
    consider(z - mid, width, watershed::creekLevel(s, along));
  }
  return stage;
}

inline std::optional<creature::RiparianRigKind> rigKindFor(Species s) {
  switch (s) {
  case Crab:
    return creature::RiparianRigKind::ArmoredMudSkittererCrab;
  case Wader:
    return creature::RiparianRigKind::EstuarineWaderBird;
  case Otter:
    return creature::RiparianRigKind::AmphibiousCreekOtter;
  default:
    return std::nullopt;
  }
}

using Packages = std::array<std::shared_ptr<pbr_asset::GpuAsset>, Count>;
using Ground = std::function<float(Axis)>;

struct Site {
  Species species;
  jungle::Pose pose;
  float wetLine = -1e9f, damp = 0.f, reach = 0.f;
  float aspectY = 1.f;
  std::array<float, 4> tint{1.f, 1.f, 1.f, 0.f};
  bool perched = false;
  float patrolRadius = 0.f;
  float phase = 0.f;
};

struct Stand {
  enum Kind { Estuary, Strand } kind;
  jungle::Chart chart;
  static Stand estuary() {
    return {Estuary, jungle::Chart::patch(axis(patchDirection(3600, -1300)), 1.15)};
  }
  static Stand strand() {
    const auto &site = marineSites.back();
    FlightFrame f;
    f.place(site.radial, 0, site.bearing, 0);
    return {Strand, {f.radial, f.starboard(), f.heading}};
  }
};

// The Brackwater gorge is flooded valley floor, so its walls are standing
// escarpments rather than terrain: each one is a terraced columnar basalt
// mesh with its own bank apron (runtime/planet_riparian_foliage.hpp). The
// layout lives here so bank props and bank foliage land on the same aprons.
// Positions are estuary chart metres; a wall's foot sits on still water and
// its face looks along `yaw` from the chart's ahead axis.
struct GorgeWall {
  double x, z;
  float yaw, scale;
  int variant;
  // Chart position of a point `along` the wall and `out` in front of its
  // foot, both in unscaled mesh metres.
  std::pair<double, double> chartAt(float along, float out) const {
    double fx = std::sin(yaw), fz = std::cos(yaw);
    return {x + double(scale) * (-fz * along + fx * out),
            z + double(scale) * (fx * along + fz * out)};
  }
};
inline const std::vector<GorgeWall> &gorgeWalls() {
  static const std::vector<GorgeWall> walls = [] {
    std::vector<GorgeWall> w;
    // Segments overlap by two fifths of their span so no wall end shows, and
    // alternate between the two meshes with a little in-and-out so the run
    // never reads as one extrusion.
    auto run = [&](double x0, double z0, double x1, double z1, float s0, float s1,
                   int count, double side, int phase) {
      double dx = x1 - x0, dz = z1 - z0;
      float yaw = float(std::atan2(side * dz, -side * dx));
      for (int i = 0; i < count; ++i) {
        double t = (i + .5) / count;
        double nudge = double((i * 37 + phase * 11) % 7 - 3) * 1.5;
        w.push_back({x0 + dx * t + nudge * std::sin(yaw), z0 + dz * t + nudge * std::cos(yaw),
                     yaw + float((i + phase) % 3 - 1) * .03f, s0 + (s1 - s0) * float(t),
                     (i + phase) & 1});
      }
    };
    run(-158., -20., -58., 700., 1.04f, .90f, 5, 1., 0);    // left wall, balanced terraced gorge height
    run(194., 0., 76., 700., .94f, .96f, 6, -1., 1);        // right wall, frames alpine snow peak cleanly
    // The walls close to a gap where the valley turns.
    w.push_back({-48., 830., 1.690f, .92f, 1});
    w.push_back({68., 860., -1.700f, .90f, 0});
    // Far walls beyond the turn, a backdrop for the falls' mist.
    w.push_back({-110., 1190., 2.95f, 1.28f, 0});
    w.push_back({150., 1270., -2.85f, 1.36f, 1});
    return w;
  }();
  return walls;
}
// Height of the bank apron above still water, `out` unscaled metres in front
// of a wall's foot: talus against the columns, a level bank, then a beach
// that slides under the river.
inline float gorgeApronHeight(float out) {
  auto ramp = [](float a, float b, float v) {
    float t = std::clamp((v - a) / (b - a), 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
  };
  float talus = 4.6f - 3.1f * ramp(0.f, 6.f, out);
  float bank = -.75f * ramp(6.f, 18.f, out);
  float beach = -1.35f * ramp(18.f, 23.f, out) - 4.4f * ramp(23.f, 30.f, out);
  return talus + bank + beach;
}
constexpr float gorgeApronReach = 30.f;

class Composer {
  const Packages &assets;
  const Ground &ground, &water;
  jungle::Chart chart;
  float splash;

public:
  std::vector<Site> sites;
  Composer(const Packages &a, const Ground &g, const Ground &w,
           jungle::Chart c, float splashZone)
      : assets(a), ground(g), water(w), chart(c), splash(splashZone) {}

  float above(double x, double z) const {
    Axis d = chart.at(x, z);
    return ground(d) - water(d);
  }
  double waterline(double z, double from, double to, double fallback,
                   float rise = 0.f) const {
    for (double x = from; x <= to; x += .25)
      if (above(x, z) >= rise)
        return x;
    return fallback;
  }
  jungle::Pose seat(Species kind, double x, double z, float scale, float yaw,
                    float lean = .55f, float sink = .04f) const {
    const auto &pkg = assets[kind]->pkg;
    float span = std::clamp(
        .5f * scale * std::max(pkg.boundsHigh.x - pkg.boundsLow.x,
                               pkg.boundsHigh.z - pkg.boundsLow.z),
        .25f, 6.f);
    Axis d = chart.at(x, z);
    Axis e = normalized(chart.right - d * inner(chart.right, d)),
         n = wedge(d, e);
    auto rise = [&](Axis t) {
      return (ground(normalized(d + t * (span / radius))) -
              ground(normalized(d - t * (span / radius)))) /
             (2 * span);
    };
    V3 radial = d.render();
    V3 normal = unit(radial - e.render() * rise(e) - n.render() * rise(n));
    V3 up = unit(radial * (1.f - lean) + normal * lean);
    V3 back = chart.right.render() * std::sin(yaw) +
              chart.ahead.render() * std::cos(yaw);
    back = unit(back - up * dot(up, back));
    float low = ground(d);
    for (V3 edge : {unit(cross(up, back)) * span, unit(cross(up, back)) * -span,
                    back * span, back * -span}) {
      Axis tip = normalized(d + axis(edge) * (1. / radius));
      low = std::min(low, ground(tip));
    }
    float height = pkg.boundsHigh.y - pkg.boundsLow.y;
    double base = .5 * (ground(d) + low) - sink * height * scale;
    return {d * (radius + base), up, back, scale};
  }
  Site &put(Species kind, double x, double z, float scale, float yaw,
            float lean = .55f, float sink = .04f, float damp = .25f) {
    auto p = seat(kind, x, z, scale, yaw, lean, sink);
    Axis d = normalized(p.foot);
    float foot = float(std::sqrt(inner(p.foot, p.foot)) - radius);
    sites.push_back({kind, p, water(d) - foot + splash, damp});
    return sites.back();
  }
  Site &putAtHeight(Species kind, double x, double z, double elevOffset,
                    float scale, float yaw, float damp = .45f,
                    bool perched = false) {
    Axis d = chart.at(x, z);
    V3 up = d.render();
    V3 back = chart.right.render() * std::sin(yaw) +
              chart.ahead.render() * std::cos(yaw);
    back = unit(back - up * dot(up, back));
    double alt = double(std::max(water(d), ground(d))) + elevOffset;
    jungle::Pose p{d * (radius + alt), up, back, scale};
    Site s{kind, p, water(d) - float(alt) + splash, damp};
    s.perched = perched;
    s.phase = float(sites.size()) * 0.73f;
    sites.push_back(s);
    return sites.back();
  }
  Site *perch(Species kind, const Site &host, float u, float v, float scale,
              float yaw, float sink = .01f) {
    const auto &pkg = assets[host.species]->pkg;
    float h = jungle::contactExtent(pkg, u, v);
    if (h < -1e5f)
      return nullptr;
    float dx = (jungle::contactExtent(pkg, u + .08f, v) -
                jungle::contactExtent(pkg, u - .08f, v)) / .16f;
    float dz = (jungle::contactExtent(pkg, u, v + .08f) -
                jungle::contactExtent(pkg, u, v - .08f)) / .16f;
    if (!std::isfinite(dx) || std::abs(dx) > 3 || std::abs(dz) > 3)
      dx = dz = 0;
    const auto &hp = host.pose;
    V3 up = unit(hp.up - hp.right() * dx - hp.back * dz);
    up = unit(up + hp.up);
    V3 b = unit(hp.back * std::cos(yaw) + hp.right() * std::sin(yaw));
    b = unit(b - up * dot(up, b));
    jungle::Pose p{hp.point({u, h, v}) - axis(up) * double(sink), up, b, scale};
    Axis d = normalized(p.foot);
    float foot = float(std::sqrt(inner(p.foot, p.foot)) - radius);
    Site s{kind, p, water(d) - foot + splash, host.damp};
    s.perched = true;
    s.phase = float(sites.size()) * 0.73f;
    sites.push_back(s);
    return &sites.back();
  }
  std::pair<double, double> find(double x, double z, float lo, float hi,
                                 float search = 6.f) const {
    for (int i = 0; i < 96; ++i) {
      float a = 2.39996f * i, r = search * std::sqrt(i / 95.f);
      double u = x + r * std::cos(a), v = z + r * std::sin(a);
      float h = above(u, v);
      if (h >= lo && h <= hi)
        return {u, v};
    }
    return {x, z};
  }
  Site &place(Species kind, double x, double z, float lo, float hi,
              float scale, float yaw, float lean = .55f, float sink = .04f,
              float damp = .25f, float search = 6.f) {
    auto [u, v] = find(x, z, lo, hi, search);
    return put(kind, u, v, scale, yaw, lean, sink, damp);
  }
  Site &slab(Species kind, double x, double z, float scale, float yaw,
             float crest, float damp = .45f, float lean = 0.f,
             float rise = 0.f, float aspectY = 1.f) {
    jungle::Pose p = seat(kind, x, z, scale, yaw, lean, 0.f);
    Axis d = normalized(p.foot);
    const auto &pkg = assets[kind]->pkg;
    double surface = std::max(water(d) + rise, ground(d));
    double top = surface + crest - double(pkg.boundsHigh.y) * scale * aspectY;
    p.foot = d * (radius + top);
    sites.push_back({kind, p, water(d) - float(top) + splash, damp, 0.f, aspectY});
    return sites.back();
  }
};

class Layer {
  Packages assets{};
  std::future<pbr_asset::PreparedUpload> pending;
  int loaded = 0;
  bool loadFailed = false;
  int activeStand = -1;
  bool hasGlobal = false;
  int cachedFace = -1;
  int64_t cachedCellX = 0, cachedCellZ = 0;
  std::vector<Site> sites;
  std::vector<std::optional<riparian_fauna::FaunaController>> controllers;
  std::vector<size_t> animatedFauna;
  std::vector<riparian_fauna::WildlifeFootEvent> footEvents;
  flora::UnderstoryMask mask{};
  uint64_t revision = 0, populations = 0;
  // The 48 m streaming key, held with hysteresis, and the habitat test for it.
  int keyFace = -1;
  // Centre of the held 48 m streaming key cell. Global scatter is gathered
  // around it rather than the eye, so a cell's contents never depend on where
  // in it the observer stood.
  Axis keyCentre() const {
    return cubeAxis(keyFace, (double(keyX) + .5) * 48. / double(radius),
                    (double(keyZ) + .5) * 48. / double(radius));
  }
  int64_t keyX = 0, keyZ = 0;
  bool keyHabitat = false;

  static bool isSolid(Species s) {
    switch (s) {
    case Boulder: case Ledge: case SeaStack: case Driftwood: case MossSnag:
    case Knees:
      return true;
    default:
      return false;
    }
  }

  void publishSolids() const {
    std::vector<solid_props::Solid> solids;
    for (const Site &s : sites) {
      if (!isSolid(s.species) || !assets[s.species])
        continue;
      const bool wood = s.species == Driftwood || s.species == MossSnag || s.species == Knees;
      solids.push_back(solid_props::make(
          s.pose.foot, s.pose.right(), s.pose.up * s.aspectY, s.pose.back,
          s.pose.scale,
          wood ? solid_props::Surface::Bark : solid_props::Surface::Rock,
          uint16_t(s.species), solid_props::shapeFor(assets[s.species])));
    }
    solid_props::registry().publish(solid_props::Source::Shore, std::move(solids));
  }

  struct Glade { float x0, x1, z0, z1, cover = 1.f; };

  void refreshMask(const Stand &stand, std::initializer_list<Glade> glades) {
    constexpr int side = flora::UnderstoryMask::side;
    std::vector<unsigned char> coverage(size_t(side) * side, 0);
    const auto &chart = stand.chart;
    double cx0 = 0, cz0 = 110;
    mask.center = chart.at(cx0, cz0) * (radius + 0.);
    mask.east = chart.right.render();
    mask.north = chart.ahead.render();
    mask.everyKind = true;
    auto stamp = [&](float x, float z, float value) {
      int i = int(std::floor(x - cx0 + side * .5)), j = int(std::floor(z - cz0 + side * .5));
      if (i < 0 || j < 0 || i >= side || j >= side)
        return;
      auto &c = coverage[size_t(j) * side + size_t(i)];
      c = std::max<unsigned char>(c, (unsigned char)(255 * std::clamp(value, 0.f, 1.f)));
    };
    for (const Glade &g : glades)
      for (float z = g.z0 - 3; z <= g.z1 + 3; z += 1)
        for (float x = g.x0 - 3; x <= g.x1 + 3; x += 1) {
          float edge = std::min({x - g.x0, g.x1 - x, z - g.z0, g.z1 - z});
          stamp(x, z, g.cover * std::min(1.f, 1.f + edge / 3.f));
        }
    for (const Site &s : sites) {
      Axis offset = s.pose.foot - chart.up * (radius + 0.);
      float x = float(inner(offset, chart.right)), z = float(inner(offset, chart.ahead));
      const auto &pkg = assets[s.species]->pkg;
      float r = std::max(pkg.boundsHigh.x - pkg.boundsLow.x,
                         pkg.boundsHigh.z - pkg.boundsLow.z) * .5f * s.pose.scale + 1.2f;
      for (float dz = -r - 2; dz <= r + 2; dz += 1)
        for (float dx = -r - 2; dx <= r + 2; dx += 1)
          stamp(x + dx, z + dz, (r + 2 - std::hypot(dx, dz)) / 2.f);
    }
    if (!mask.texture) {
      glCreateTextures(GL_TEXTURE_2D, 1, &mask.texture);
      glTextureStorage2D(mask.texture, 1, GL_R8, side, side);
      glTextureParameteri(mask.texture, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
      glTextureParameteri(mask.texture, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
      glTextureParameteri(mask.texture, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
      glTextureParameteri(mask.texture, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    }
    glTextureSubImage2D(mask.texture, 0, 0, 0, side, side, GL_RED,
                        GL_UNSIGNED_BYTE, coverage.data());
  }

  bool load(bool settle) {
    if (loadFailed)
      return false;
    auto root = fs::path(WORLD_DATA_DIR).parent_path() / "assets/riparian-coast/cooked";
    while (loaded < Count) {
      if (!pending.valid())
        pending = std::async(std::launch::async,
                             pbr_asset::PreparedUpload::read,
                             root / (std::string(names[loaded]) + ".pbrbin"));
      if (!settle && pending.wait_for(std::chrono::seconds(0)) !=
                         std::future_status::ready)
        return false;
      try {
        auto upload = pending.get();
        if (auto rk = rigKindFor(Species(loaded)))
          riparian_fauna::bindPackageSkin(upload.package, *rk);
        assets[loaded] = std::make_shared<pbr_asset::GpuAsset>(std::move(upload));
      } catch (const std::exception &e) {
        std::fprintf(stderr, "shore specimens disabled: %s\n", e.what());
        loadFailed = true;
        return false;
      }
      ++loaded;
      if (!settle)
        break;
    }
    return loaded == Count;
  }

  static double metresTo(Axis eye, Axis root) {
    Axis d = normalized(eye) - root;
    return std::sqrt(inner(d, d)) * radius;
  }

  void estuary(Composer &c);
  void strand(Composer &c);

public:
  static constexpr double reach = 1400.;
  struct ClearBand {
    Axis center{};
    float radiusM = 0.f;
  };
  ~Layer() {
    if (mask.texture)
      glDeleteTextures(1, &mask.texture);
    if (populations)
      solid_props::registry().clear(solid_props::Source::Shore);
  }
  uint64_t populateCount() const { return populations; }
  const flora::UnderstoryMask *clearings() const {
    return activeStand >= 0 && mask.texture ? &mask : nullptr;
  }
  ClearBand clearBand() const {
    if (activeStand == 0)
      return {Stand::estuary().chart.up, 260.f};
    if (activeStand == 1)
      return {Stand::strand().chart.up, 180.f};
    return {};
  }
  uint64_t obstacleRevision() const { return revision; }
  const std::vector<Site> &placements() const { return sites; }

  void prepare(const RenderFrame &frame, double agl, const Geography &land,
               PropRenderer &renderer, const Ground &ground,
               const Ground &water, bool settle,
               const Axis *observerD = nullptr, const V3 *observerVel = nullptr,
               shore_tracks::TrackSystem *tracks = nullptr) {
    auto &instances = renderer.shoreInstances();
    Axis eye = normalized(frame.eyeD);
    std::array<Stand, 2> stands{Stand::estuary(), Stand::strand()};
    int want = -1;
    if (world.heroCoast) {
      for (int i = 0; i < 2; ++i)
        if (agl < 900. && metresTo(eye, stands[i].chart.up) <
                              reach * (activeStand == i ? 1.15 : 1.))
          want = i;
    }
    Ground meanWater = [](Axis d) {
      if (auto st = surveyStage(d))
        return *st;
      return 0.f;
    };
    // Streaming key on a 48 m cube-face grid. Keep the current cell until the
    // observer is 6 m into a neighbour so edge positions never thrash, and only
    // re-run the habitat survey when the key changes.
    auto fp = cubePoint(eye.render());
    const double fu = double(fp.u) * double(radius) / 48.0;
    const double fv = double(fp.v) * double(radius) / 48.0;
    int64_t qx = int64_t(std::floor(fu));
    int64_t qz = int64_t(std::floor(fv));
    if (fp.face == keyFace && fu > double(keyX) - .125 && fu < double(keyX) + 1.125 &&
        fv > double(keyZ) - .125 && fv < double(keyZ) + 1.125) {
      qx = keyX;
      qz = keyZ;
    }
    if (fp.face != keyFace || qx != keyX || qz != keyZ) {
      keyFace = fp.face;
      keyX = qx;
      keyZ = qz;
      keyHabitat = riparian_scatter::regionHasHabitat(land, eye, ground, meanWater);
    }
    const bool nearGlobal = agl < 1350. && keyHabitat;
    if (want < 0 && !nearGlobal) {
      if (activeStand >= 0 || hasGlobal) {
        activeStand = -1;
        hasGlobal = false;
        cachedFace = -1;
        instances.clear();
        sites.clear();
        controllers.clear();
        animatedFauna.clear();
        ++revision;
        solid_props::registry().clear(solid_props::Source::Shore);
      }
      return;
    }
    if (!load(settle))
      return;
    bool rebuild = !(want == activeStand && hasGlobal == nearGlobal &&
                     (!nearGlobal || (fp.face == cachedFace && qx == cachedCellX &&
                                      qz == cachedCellZ)));
    if (rebuild) {
      activeStand = want;
      hasGlobal = nearGlobal;
      cachedFace = fp.face;
      cachedCellX = qx;
      cachedCellZ = qz;
      sites.clear();
      if (want >= 0) {
        const Stand &stand = stands[want];
        Composer c(assets, ground, water, stand.chart,
                   stand.kind == Stand::Strand ? .55f : .12f);
        if (stand.kind == Stand::Estuary)
          estuary(c);
        else
          strand(c);
        sites = std::move(c.sites);
        if (stand.kind == Stand::Estuary)
          refreshMask(stand, {{-45, 2.2f, -6, 36, .98f}, {-65, 0, 36, 150, .98f}, {28, 80, -6, 65, .75f}, {-12.f, 8.f, -20.f, -0.5f, 1.f}});
        else
          refreshMask(stand, {{-18, 22, -4, 60, .95f}});
      }
      if (nearGlobal) {
        auto region = riparian_scatter::collectRegion(land, keyCentre(), ground, meanWater);
        for (const auto &p : region.placements) {
          if (!riparian_scatter::isShorePropKind(p.kind))
            continue;
          Species sp = Boulder;
          switch (p.kind) {
          case riparian_scatter::PlacementKind::ShoreKnees: sp = Knees; break;
          case riparian_scatter::PlacementKind::ShoreLotus: sp = Lotus; break;
          case riparian_scatter::PlacementKind::ShorePitcher: sp = Pitcher; break;
          case riparian_scatter::PlacementKind::ShoreMossSnag: sp = MossSnag; break;
          case riparian_scatter::PlacementKind::ShoreDriftwood: sp = Driftwood; break;
          case riparian_scatter::PlacementKind::ShoreBoulder: sp = Boulder; break;
          case riparian_scatter::PlacementKind::ShoreLedge: sp = Ledge; break;
          case riparian_scatter::PlacementKind::ShoreCrab: sp = Crab; break;
          case riparian_scatter::PlacementKind::ShoreWader: sp = Wader; break;
          case riparian_scatter::PlacementKind::ShoreOtter: sp = Otter; break;
          case riparian_scatter::PlacementKind::SeaStackPinnacle: sp = SeaStack; break;
          default: continue;
          }
          Axis d = p.dir;
          Axis ref = std::abs(d.y) < 0.9 ? Axis{0, 1, 0} : Axis{1, 0, 0};
          Axis east = normalized(wedge(d, ref));
          Axis north = wedge(d, east);
          V3 up = d.render();
          if (p.follow > 0.01f) {
            float span = 0.6f;
            float hx = (ground(normalized(d + east * (double(span) / radius))) -
                        ground(normalized(d - east * (double(span) / radius)))) / (2.f * span);
            float hz = (ground(normalized(d + north * (double(span) / radius))) -
                        ground(normalized(d - north * (double(span) / radius)))) / (2.f * span);
            V3 nrm = unit(up - east.render() * hx - north.render() * hz);
            up = unit(up * (1.f - p.follow) + nrm * p.follow);
          }
          V3 back = east.render() * std::sin(p.yaw) + north.render() * std::cos(p.yaw);
          back = unit(back - up * dot(up, back));
          jungle::Pose pose{d * (double(radius) + p.footAlt), up, back, p.scale};
          float liveWetLine = p.wetLine + (water(d) - p.waterH);
          Site s{sp, pose, liveWetLine, p.damp, p.reach, p.aspectY, p.tint};
          if (sp == Crab) {
            s.patrolRadius = 0.70f;
            s.phase = p.yaw;
          } else if (sp == Wader) {
            s.patrolRadius = 0.85f;
            s.phase = p.yaw;
          } else if (sp == Otter) {
            s.patrolRadius = 0.95f;
            s.phase = p.yaw;
          }
          sites.push_back(s);
        }
      }
      instances.clear();
      controllers.clear();
      animatedFauna.clear();
      ++revision;
      ++populations;
      publishSolids();
      for (const Site &s : sites) {
        auto &inst = instances.emplace_back();
        inst.asset = assets[s.species];
        inst.scale = s.pose.scale;
        inst.useCustomTransform = true;
        inst.customAnchorD = s.pose.foot;
        inst.customUp = s.pose.up * s.aspectY;
        inst.customRight = s.pose.right();
        inst.customForward = s.pose.back;
        inst.dir = normalized(s.pose.foot).render();
        inst.altitude = std::sqrt(inner(s.pose.foot, s.pose.foot)) - radius;
        inst.wetLine = s.wetLine;
        inst.dampness = s.damp;
        inst.maxDrawDistance = s.reach;
        inst.shoreTint = s.tint;
        inst.grade = (s.species == Boulder || s.species == Ledge || s.species == SeaStack) ? 1.f : 0.f;
        inst.windSway = s.species == Lotus || s.species == Pitcher;
        inst.windPhase = float(&s - sites.data()) * .37f;
        inst.waxyLeaves = s.species == Lotus || s.species == Pitcher;
        inst.mossyProp = s.species == MossSnag || s.species == Driftwood || s.species == Knees;
        inst.faunaPose = 0; // Pure Stage 2 Point-Skeleton GPU skinning for coastal fauna!
        if (auto rk = rigKindFor(s.species)) {
          controllers.emplace_back(std::in_place, *rk, s.phase, s.perched, s.patrolRadius);
          animatedFauna.push_back(instances.size() - 1);
        } else {
          controllers.emplace_back(std::nullopt);
        }
      }
      if (want >= 0 && tracks) {
        const Stand &stand = stands[want];
        tracks->ensureShoreTracksSeeded(activeStand, stand.chart.up,
                                        stand.chart.right, stand.chart.ahead,
                                        ground, water);
      }
    }

    // Step Stage 2 Point-Skeleton controllers every frame & stamp live wildlife tracks!
    footEvents.clear();
    for (size_t idx : animatedFauna) {
      if (idx >= instances.size() || idx >= sites.size() || !controllers[idx])
        continue;
      auto &inst = instances[idx];
      const Site &s = sites[idx];
      Axis worldFoot{};
      V3 up{}, back{};
      controllers[idx]->update(frame.time, s.pose.foot, s.pose.up, s.pose.back,
                               s.pose.scale, ground, water, observerD,
                               observerVel, inst.boneMatrices, worldFoot, up,
                               back, tracks ? &footEvents : nullptr);
      inst.customAnchorD = worldFoot;
      inst.customUp = up * s.aspectY;
      inst.customForward = back;
      inst.customRight = unit(cross(up, back));
      inst.dir = normalized(worldFoot).render();
      inst.altitude = std::sqrt(inner(worldFoot, worldFoot)) - radius;
    }
    if (tracks) {
      for (const auto &ev : footEvents) {
        Axis d = normalized(ev.worldPos);
        float gH = ground(d);
        float wH = water(d);
        if (ev.kind == creature::RiparianRigKind::ArmoredMudSkittererCrab) {
          tracks->stamp(ev.worldPos, ev.forward,
                        shore_tracks::TrackKind::CrabScuttleMark,
                        0.16f * ev.scale, 0.12f * ev.scale, 1.05f, gH, wH);
        } else if (ev.kind == creature::RiparianRigKind::EstuarineWaderBird) {
          tracks->stamp(ev.worldPos, ev.forward,
                        shore_tracks::TrackKind::WaderBirdPrint,
                        0.13f * ev.scale, 0.10f * ev.scale, 1.05f, gH, wH);
        } else {
          tracks->stamp(ev.worldPos, ev.forward,
                        shore_tracks::TrackKind::OtterWebbedPaw,
                        0.14f * ev.scale, 0.11f * ev.scale, 1.15f, gH, wH);
        }
      }
    }
  }
};

inline void Layer::estuary(Composer &c) {
  // Knobby breathing pneumatophores standing crisply in the glistening wet mud & shallow
  // margin right beneath our real-foliage hero mangrove & palmate sapling (target right-mid!).
  struct KneeSpot { double x, z; float sc, yaw; };
  constexpr KneeSpot knees[]{
      { 6.2, 14.8, 1.18f, 0.4f},
      { 6.9, 14.4, 1.28f, 1.7f},
      { 7.7, 14.3, 1.14f, 2.9f},
      { 8.5, 14.7, 1.24f, 4.1f},
      { 5.8, 15.8, 1.10f, 5.2f},
      { 7.4, 15.9, 1.32f, 0.9f},
      { 9.1, 16.2, 1.18f, 3.3f},
  };
  for (const auto &k : knees) {
    auto &ks = c.place(Knees, k.x, k.z, -.15f, .40f, k.sc, k.yaw, .16f, -.06f, .40f, 2.2f);
    ks.tint = {.66f, .58f, .40f, .42f};
  }

  // Giant fluted jade-and-burgundy cup lotus clumps filling the lower-right foreground bank.
  struct Spot { float x, z, s, yaw; };
  constexpr Spot lilies[]{
      {3.8f,  5.0f, 1.32f, 0.35f},
      {5.1f,  5.6f, 1.48f, 2.05f},
      {3.5f,  6.8f, 1.15f, 4.10f},
      {6.6f,  6.5f, 1.56f, 1.25f},
      {4.8f,  8.4f, 1.28f, 5.15f},
      {7.8f,  8.8f, 1.42f, 3.25f},
      {6.4f, 10.6f, 1.26f, 0.90f},
      {9.2f,  7.4f, 1.46f, 2.60f},
      {8.6f, 12.2f, 1.22f, 4.40f},
  };
  for (auto l : lilies) {
    auto &ls = c.place(Lotus, l.x, l.z, -.20f, .75f, l.s, l.yaw, .42f, .05f, .24f, 2.5f);
    ls.tint = {1.06f, 1.18f, 1.02f, .22f};
  }

  constexpr Spot pitchers[]{
      {6.0f,  7.4f, 0.85f, 2.9f},
      {10.2f,13.5f, 0.92f, 4.2f},
  };
  for (auto p : pitchers)
    c.place(Pitcher, p.x, p.z, -.10f, .75f, p.s, p.yaw, .48f, .05f, .26f, 2.f);

  // Foreground-left hero: moss-draped driftwood snag jutting diagonally out of
  // crystal-clear shallow water, with the glossy amphibious creek otter/salamander
  // basking along its emerald-mossy spine facing right!
  Site snag = c.place(MossSnag, -3.20, 6.20, -.52f, .12f, 1.30f, -.52f, .40f, .18f, .46f, 3.f);
  // The basking salamander wears a paler wet slate than the dark log under it.
  if (Site *basker = c.perch(Otter, snag, .18f, .02f, 1.58f, 1.68f, .01f))
    basker->tint = {.50f, .56f, .62f, .46f};

  // Bleached driftwood stranded low along the bank under the left gorge wall.
  struct Log { float along, out, scale, yaw; };
  constexpr Log logs[]{{40.f, 15.5f, 1.55f, 0.85f}, {62.f, 13.f, 1.75f, 1.35f},
                       {84.f, 16.f, 1.50f, 2.55f}, {100.f, 14.f, 1.65f, 0.45f}};
  for (auto l : logs) {
    const GorgeWall &wall = gorgeWalls()[0];
    auto [lx, lz] = wall.chartAt(l.along, l.out);
    auto &log = c.putAtHeight(Driftwood, lx, lz, gorgeApronHeight(l.out) * wall.scale - .10,
                              l.scale, l.yaw, .20f);
    log.tint = {.86f, .88f, .86f, .85f};
    log.aspectY = .40f;
    log.reach = 900.f;
  }

  // Hero mud-skitterer crab perched right on top of our procedural wet mossy
  // rounded dark basalt boulder at (x = 1.45, z = 5.85) at bottom-center-right!
  auto &estCrab = c.putAtHeight(Crab, 1.45, 5.85, 0.42, 0.68f, 2.80f, .48f, true);
  estCrab.tint = {.86f, .56f, .40f, .58f};

  // Slender estuarine wader bird standing crisply in the bright open glassy shallows
  // to the LEFT of the hero mangrove stilt roots, in clean left-facing profile with mirror reflection.
  auto &wader = c.putAtHeight(Wader, 3.55, 16.0, -0.05, 1.56f, 1.55f, .35f, false);
  wader.tint = {1.22f, 1.21f, 1.15f, .78f};
  wader.patrolRadius = 0.0f;
  wader.phase = 1.25f;

  // Dedicated Riparian Fauna Hero triad along the bare glistening Brackwater
  // waterline & shallow margin behind the brackwater-forest camera (z = -12..-15 m),
  // showcasing all 3 Stage-2 rigged species cleanly without blocking reeds or
  // altering the target-matched brackwater-forest composition.
  {
    double wlHero = c.waterline(-13.4, -18., 12., 0.0, 0.0f);
    // Center-right: Armored Mud-Skitterer Crab on bare wet mud margin facing camera
    auto &heroCrab = c.put(Crab, wlHero + 0.85, -12.4, 1.05f, 0.10f, .22f, 0.f, .52f);
    heroCrab.patrolRadius = 0.70f;
    heroCrab.phase = 0.4f;

    // Left-mid: Amphibious Creek Otter emerging from glassy shallow water onto mudbank
    // in sleek 3/4 side profile facing camera-right!
    auto &heroOtter = c.put(Otter, wlHero - 0.55, -13.2, 1.38f, 1.92f, .18f, 0.f, .62f);
    heroOtter.patrolRadius = 0.95f;
    heroOtter.phase = 1.15f;

    // Right-back: Estuarine Wader Bird wading in shallow mirror water in 3/4 profile
    // with unobstructed long legs, water reflection, and startle wing spread!
    auto &heroWader = c.put(Wader, wlHero - 1.55, -14.4, 1.28f, 2.38f, .04f, 0.f, .44f);
    heroWader.tint = {.94f, .95f, .93f, .32f};
    heroWader.patrolRadius = 0.90f;
    heroWader.phase = 2.1f;
  }
}

inline void Layer::strand(Composer &c) {
  constexpr float swash = .24f;
  // Compact dark barnacle/mussel basalt boulders stepping out along the mid-distance
  // surf edge (z = 16 .. 50 m) — keeping the immediate foreground (z = 3 .. 14 m)
  // 100% dedicated to our sharp angular fractured basalt tidepool terrace!
  struct Slab { float across, z, s, yaw, crest, ay; };
  auto rock = [&](Species kind, Slab s, float damp, float raise = .10f) -> Site & {
    double x = c.waterline(s.z, -10., 22., 4., swash) + s.across;
    return c.slab(kind, x, s.z, s.s, s.yaw, s.crest + raise, damp, 0.f, swash, s.ay);
  };
  constexpr Slab midLedges[]{
      {-1.8f, 16.5f, 1.45f, 1.2f, .18f, .38f},
      { 1.4f, 19.0f, 1.65f, 2.8f, .34f, .42f},
      {-1.4f, 24.0f, 1.55f, 0.4f, .22f, .40f},
      { 2.0f, 28.0f, 1.75f, 4.1f, .38f, .44f},
  };
  for (auto l : midLedges) {
    auto &site = rock(Ledge, l, .62f);
    site.tint = {.36f, .40f, .46f, .78f};
  }

  constexpr Slab surfBoulders[]{
      {-2.6f, 15.5f, 0.72f, 0.6f, .02f, .40f},
      {-2.2f, 22.5f, 0.86f, 2.1f, .06f, .42f},
      {-3.0f, 30.0f, 0.98f, 3.8f, .08f, .44f},
      {-2.4f, 38.0f, 0.90f, 1.3f, .06f, .42f},
      {-2.8f, 46.0f, 1.02f, 4.9f, .08f, .44f},
  };
  for (auto b : surfBoulders) {
    auto &sb = rock(Boulder, b, .68f, 0.f);
    sb.tint = {.34f, .38f, .44f, .76f};
  }

  // Align foreground hero crab & bleached driftwood directly to the primary
  // tidepool anchor (p1z = 5.8, p1x = wl(5.8) - 1.65, poolWaterAlt = surf + 0.34)!
  double wl1 = c.waterline(5.8, -10., 22., 4., swash);
  double p1x = wl1 - 1.65, p1z = 5.8;

  // Hero intertidal crab perched crisply on the lower-right sharp angular dark basalt
  // shelf rim right next to the dense blue-black mussel bed (dark glossy wet basalt carapace!).
  auto &coastCrab = c.putAtHeight(Crab, p1x + 1.52, p1z - 1.18, 0.36, 1.24f, 2.28f, .62f, true);
  coastCrab.tint = {.36f, .33f, .29f, .54f};

  // Pale salt-bleached silver-grey coastal driftwood snag wedged diagonally
  // across the upper-right dry angular basalt tidepool rim (target mid-right edge!).
  auto &dw1 = c.putAtHeight(Driftwood, p1x + 2.85, p1z + 1.25, 0.42, 0.66f, 2.55f, .08f);
  dw1.tint = {.94f, .96f, .98f, .96f};
  dw1.aspectY = 0.46f;

  // No second snag: placed by ground height alone it landed in the surf zone
  // and stood out of the swash as two bare grey stakes.

  // Two slender wader birds walking the sleek wet silver-charcoal sand beach cove
  // in right midground (clearly visible with crisp wet-sand reflections!).
  double wWl1 = c.waterline(21.5, -10., 22., 4., swash);
  double wWl2 = c.waterline(23.5, -10., 22., 4., swash);
  auto &w1 = c.putAtHeight(Wader, wWl1 + 0.75, 21.5, 0.02, 1.34f, 2.55f, .42f);
  auto &w2 = c.putAtHeight(Wader, wWl2 + 1.65, 23.5, 0.02, 1.28f, 2.15f, .42f);
  w1.tint = {1.08f, 1.08f, 1.05f, .62f};
  w2.tint = {1.08f, 1.08f, 1.05f, .62f};
  w1.patrolRadius = 0.90f;
  w1.phase = 0.55f;
  w2.patrolRadius = 0.90f;
  w2.phase = 2.35f;
}

} // namespace planet::shore
