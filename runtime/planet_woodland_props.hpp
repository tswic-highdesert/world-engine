#pragma once
#include "asset_paths.hpp"
#include "planet_jungle_props.hpp"
#include "planet_seasons.hpp"
#include "planet_woodland_fauna.hpp"
#include "planet_woodland_foliage.hpp"
#include "solid_props.hpp"
#include "world_grid.hpp"
#include "woodland_ridge_field.hpp"
#include "worker_pool.hpp"
#include <algorithm>
#include <array>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

// Compact photogrammetry .pbrbin props & Point-Skeleton Stage 2 rigged fauna
// for Northern Woodland. Trees and smooth moss blobs are strictly excluded here:
// real branching trees, alpha-cutout leaf/needle cards, velvety tufted 3D moss
// cushions, and dense 3D leaf/needle/twig floor clutter live in
// planet_woodland_foliage.hpp.
namespace planet::woodland {

using Ground = woodland_foliage::Ground;
using jungle::Chart;
using jungle::Pose;

enum Species {
  NurseLog = 0,
  Stump,
  Boulder,
  Polypore,
  Puffball,
  Chanterelle,
  Fern,
  Bramble,
  Rosette,
  Browser,
  Bird,
  Climber,
  Beetle,
  Count
};

constexpr std::array<const char *, Count> names{
    "woodland-hollow-nurse-log",     "shattered-timber-stump",
    "mossy-erratic-boulder",         "tiered-shelf-polypore-cluster",
    "speckled-puffball-colony",      "amber-bell-chanterelle-cluster",
    "boreal-sword-fern-crown",       "crimson-berry-bramble-shrub",
    "autumn-pleated-rosette-clump",  "crested-woodland-browser",
    "crested-forager-bird",          "bark-climber-omnivore",
    "woodland-spore-beetle"};

inline std::optional<creature::WoodlandRigKind> rigKindFor(Species s) {
  switch (s) {
  case Browser:
    return creature::WoodlandRigKind::CrestedWoodlandBrowser;
  case Climber:
    return creature::WoodlandRigKind::BarkClimberOmnivore;
  case Bird:
    return creature::WoodlandRigKind::CrestedForagerBird;
  case Beetle:
    return creature::WoodlandRigKind::WoodlandSporeBeetle;
  default:
    return std::nullopt;
  }
}

// Material styles handled in planet_props.hpp (woodlandStyle uniform).
enum Style {
  StyleWoody = 1,       // NurseLog, Stump, Boulder (velvet matte moss, damp crevices)
  StylePuffball = 2,    // Muted pale cream/ivory-ochre puffballs (never neon orange)
  StyleChanterelle = 3, // Natural warm golden-yellow matte-satin chanterelles
  StylePolypore = 4,    // Rich russet-umber tiered bracket fungi
  StyleFoliage = 5,     // Boreal fern & berry bramble (crisp green/crimson, natural SSS)
  StyleGilded = 6,      // Pleated autumn rosette accents
  StyleFaunaFur = 7,    // Crested woodland browser & bark-climber omnivore
  StyleFaunaFeather = 8,// Crested forager bird
  StyleFaunaChitin = 9  // Woodland spore beetle
};

inline int styleOf(Species s) {
  switch (s) {
  case NurseLog:
  case Stump:
  case Boulder:
    return StyleWoody;
  case Puffball:
    return StylePuffball;
  case Chanterelle:
    return StyleChanterelle;
  case Polypore:
    return StylePolypore;
  case Fern:
  case Bramble:
    return StyleFoliage;
  case Rosette:
    return StyleGilded;
  case Browser:
  case Climber:
    return StyleFaunaFur;
  case Bird:
    return StyleFaunaFeather;
  case Beetle:
    return StyleFaunaChitin;
  default:
    return StyleWoody;
  }
}

inline float reachOf(Species s) {
  switch (s) {
  case Browser:
    return 185.f;
  case Boulder:
  case NurseLog:
    return 165.f;
  case Stump:
    return 135.f;
  case Fern:
  case Bramble:
  case Rosette:
    return 110.f;
  case Climber:
    return 115.f;
  case Bird:
    return 105.f;
  case Polypore:
    return 44.f;
  default:
    return 42.f;
  }
}

using Packages = std::array<std::shared_ptr<pbr_asset::GpuAsset>, Count>;

// Sample outward radial bark extent along angle at local height y.
inline float barkFlank(const pbr_asset::Package &pkg, float angle, float y) {
  V3 dir{std::cos(angle), 0.f, std::sin(angle)};
  V3 side{-dir.z, 0.f, dir.x};
  float best = -1.f;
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
      V3 p[3] = {pt(k), pt(k + 1), pt(k + 2)};
      float loY = std::min({p[0].y, p[1].y, p[2].y});
      float hiY = std::max({p[0].y, p[1].y, p[2].y});
      if (y < loY || y > hiY) continue;
      V3 a{dot(p[0], side), p[0].y, dot(p[0], dir)};
      V3 b{dot(p[1], side), p[1].y, dot(p[1], dir)};
      V3 c{dot(p[2], side), p[2].y, dot(p[2], dir)};
      V3 e1 = b - a, e2 = c - a;
      float det = e1.x * e2.y - e1.y * e2.x;
      if (std::abs(det) < 1e-9f) continue;
      float u = ((0.f - a.x) * e2.y - (y - a.y) * e2.x) / det;
      float v = (e1.x * (y - a.y) - e1.y * (0.f - a.x)) / det;
      if (u >= 0.f && v >= 0.f && u + v <= 1.f)
        best = std::max(best, a.z + u * e1.z + v * e2.z);
    }
  }
  return best;
}

struct TrunkAnchor {
  uint32_t seed = 107u;
  bool leaning = false;
  bool withScar = true;
  float treeScale = 1.14f;
  Axis footD{};
  V3 right{1, 0, 0}, up{0, 1, 0}, back{0, 0, 1};
  float baseY = 2.0f;
  float spanY = 2.4f;
  float azimuth0 = 0.85f;
  float diagonal = 0.20f;
};

struct FlightSpec {
  float radiusX = 4.2f;
  float radiusZ = 5.4f;
  float height = 3.2f;
  float speed = 0.56f;
};

struct Site {
  Species species;
  Pose pose;
  float phase;
  woodland_fauna::FaunaController::Mode faunaMode =
      woodland_fauna::FaunaController::Mode::Ground;
  std::optional<TrunkAnchor> trunk;
  std::optional<FlightSpec> flight;
  int hostIndex = -1; // Index into sites when perched on a NurseLog/Stump
  V3 hostLocal{};     // Local (lx, topY, lz) on host prop for curved surface queries
};

struct ClearBand {
  Axis center{};
  float radiusM = 0.f;
};

class Layer {
  Packages assets{};
  bool loaded = false;
  bool available = false;
  bool active = false;
  ClearBand clear{};
  uint64_t revision = 0;
  world_grid::Cell cachedCell{};
  float cachedSnow = -1.f;
  uint64_t populations = 0;
  std::vector<Site> sites;
  std::vector<std::optional<woodland_fauna::FaunaController>> controllers;
  std::vector<size_t> animatedFauna;
  // What the instances in the renderer were last built from.
  struct InstanceKey {
    uint64_t populations = 0, voxelRevision = 0;
    bool operator==(const InstanceKey &o) const {
      return populations == o.populations && voxelRevision == o.voxelRevision;
    }
  };
  InstanceKey instanceKey;
  std::array<float, 4> instanceSeason{};
  // Each site's index in the renderer's instances, or -1 when it is hidden.
  std::vector<int> slotOf;
  bool instancesLive = false;
  size_t instanceCount = 0;
  uint64_t instanceReuses = 0;
  uint64_t faunaKept = 0;
  // Built on first use for each host species that an animal perches on.
  std::array<std::unique_ptr<RidgeField>, Count> ridges{};
  // Each animal steps its own rig against the ground, which costs more than
  // everything else here together. The animals share nothing they write.
  std::unique_ptr<WorkerPool> faunaPool;

  RidgeField &ridgeOf(Species host) {
    auto &field = ridges[host];
    if (!field)
      field = std::make_unique<RidgeField>(assets[host]->pkg);
    return *field;
  }
  float ridgeTopOf(Species host, float lx, float lz) { return ridgeOf(host).top(lx, lz); }

  void ensureLoaded(PropRenderer &props) {
    if (loaded) return;
    loaded = true;
    fs::path dir = fs::path(WORLD_DATA_DIR).parent_path() / "assets/woodland/cooked";
    available = true;
    for (int i = 0; i < Count; ++i) {
      fs::path path = dir / (std::string(names[i]) + ".pbrbin");
      if (!fs::exists(path)) {
        available = false;
        return;
      }
      if (auto rk = rigKindFor(Species(i))) {
        // Bind Stage 2 anatomical Point-Skeleton skin weights in memory without
        // mutating cooked .pbrbin assets on disk!
        auto upload = pbr_asset::PreparedUpload::read(path);
        woodland_fauna::bindPackageSkin(upload.package, *rk);
        assets[i] = std::make_shared<pbr_asset::GpuAsset>(std::move(upload));
      } else {
        assets[i] = props.loadAsset(path);
      }
    }
  }

  static void makeTreeBasis(const Chart &c, const Ground &ground, double x, double z,
                            float yaw, float follow, float bury,
                            Axis &outFoot, V3 &outRight, V3 &outUp, V3 &outBack) {
    Axis d = c.at(x, z);
    float h0 = ground(d);
    Axis ex = normalized(c.right - d * inner(c.right, d));
    Axis ez = wedge(d, ex);
    constexpr float span = 0.65f;
    float hx = (ground(normalized(d + ex * (span / radius))) -
                ground(normalized(d - ex * (span / radius)))) / (2.f * span);
    float hz = (ground(normalized(d + ez * (span / radius))) -
                ground(normalized(d - ez * (span / radius)))) / (2.f * span);
    V3 rad = d.render();
    V3 nrm = unit(rad - ex.render() * hx - ez.render() * hz);
    outUp = unit(rad * (1.f - follow) + nrm * follow);
    V3 fwd = ex.render() * std::sin(yaw) + ez.render() * std::cos(yaw);
    outBack = unit(fwd - outUp * dot(outUp, fwd));
    outRight = unit(cross(outUp, outBack));
    outFoot = d * (radius + double(h0) - double(bury));
  }

  static std::optional<Pose> seat(const Chart &chart, const Ground &ground,
                                  const Packages &assets, Species s,
                                  double x, double z, float scale, float yaw,
                                  float follow, float bury) {
    Axis d = chart.at(x, z);
    const auto &pkg = assets[s]->pkg;
    float hx = std::max(std::abs(pkg.boundsLow.x), std::abs(pkg.boundsHigh.x)) * scale;
    float hz = std::max(std::abs(pkg.boundsLow.z), std::abs(pkg.boundsHigh.z)) * scale;
    float span = std::clamp(std::max(hx, hz), 0.3f, 2.5f);
    Axis ex = normalized(chart.right - d * inner(chart.right, d));
    Axis ez = wedge(d, ex);
    float h0 = ground(d);
    auto rise = [&](Axis t) {
      return (ground(normalized(d + t * (span / radius))) -
              ground(normalized(d - t * (span / radius)))) / (2.f * span);
    };
    V3 rad = d.render();
    V3 nrm = unit(rad - ex.render() * rise(ex) - ez.render() * rise(ez));
    V3 up = unit(rad * (1.f - follow) + nrm * follow);
    V3 back = ex.render() * std::sin(yaw) + ez.render() * std::cos(yaw);
    back = unit(back - up * dot(up, back));
    V3 right = unit(cross(up, back));
    Axis foot = d * (radius + double(h0));
    double sink = 0.;
    // Rigged terrestrial fauna use zero vertical sinking because Stage 2 FABRIK
    // grounds every hoof, paw, talon, and beetle tarsus individually to exact height.
    if (!rigKindFor(s)) {
      for (int i = 0; i < 4; ++i) {
        float a = float(i) * float(pi) * 0.5f;
        Axis tip = foot + axis(right * (std::cos(a) * hx * 0.7f) + back * (std::sin(a) * hz * 0.7f));
        Axis dir = normalized(tip);
        sink = std::max(sink, inner(tip, dir) - radius - double(ground(dir)));
      }
      foot = foot - d * (sink + double(bury));
    }
    return Pose{foot, up, back, scale};
  }

  // `streamed` says the observer walked into the next cell: the animals that
  // come into reach then are far off, so they spread their warm-up over a few
  // frames. Any other build shows its animals fully warmed up at once.
  void buildSites(const Geography &land, const Ground &ground, Axis eyeDir, float snow,
                  bool streamed) {
    // Kept until the end so an animal that is still there keeps its rig.
    std::vector<Site> oldSites = std::move(sites);
    auto oldControllers = std::move(controllers);
    sites.clear();
    controllers.clear();
    animatedFauna.clear();
    bool snowy = snow > 0.30f;
    const Chart glade = woodland_foliage::reviewChart();
    double gladeDist = std::sqrt(std::max(0., 2. - 2. * inner(eyeDir, glade.up))) * radius;

    auto put = [&](const Chart &c, Species s, double x, double z, float scale,
                   float yaw, float follow, float bury, uint32_t seed) -> int {
      auto p = seat(c, ground, assets, s, x, z, scale, yaw, follow, bury);
      if (!p) return -1;
      Site site{};
      site.species = s;
      site.pose = *p;
      site.phase = woodland_foliage::hash01(seed) * 6.28318f;
      site.faunaMode = woodland_fauna::FaunaController::Mode::Ground;
      sites.push_back(site);
      return int(sites.size()) - 1;
    };

    auto perchOn = [&](int hostIdx, Species guest, float lx, float lz,
                       float yaw, float scale, float sink, uint32_t seed) {
      if (hostIdx < 0 || hostIdx >= int(sites.size())) return;
      const Site &host = sites[size_t(hostIdx)];
      float topY = ridgeTopOf(host.species, lx, lz);
      if (topY <= -1e5f) return;
      V3 up = normalized(host.pose.foot).render();
      V3 ref = std::abs(up.z) < 0.99f ? V3{0, 0, 1} : V3{1, 0, 0};
      V3 east = unit(cross(ref, up));
      V3 north = cross(up, east);
      V3 back = unit(east * std::sin(yaw) + north * std::cos(yaw));
      float effSink = rigKindFor(guest) ? 0.002f : sink;
      Pose p{host.pose.point({lx, topY - effSink, lz}), up, back, scale};
      Site site{};
      site.species = guest;
      site.pose = p;
      site.phase = woodland_foliage::hash01(seed) * 6.28318f;
      site.faunaMode = woodland_fauna::FaunaController::Mode::PerchSurface;
      site.hostIndex = hostIdx;
      site.hostLocal = {lx, topY, lz};
      sites.push_back(site);
    };

    auto putTrunkClimber = [&](const Chart &c, double tx, double tz,
                               float treeScale, float treeYaw, float follow, float bury,
                               uint32_t treeSeed, bool leaning, bool withScar,
                               float climberScale, float baseY, float spanY,
                               float azimuth0, float diagonal, uint32_t seed) {
      TrunkAnchor ta{};
      ta.seed = treeSeed;
      ta.leaning = leaning;
      ta.withScar = withScar;
      ta.treeScale = treeScale;
      ta.baseY = baseY;
      ta.spanY = spanY;
      ta.azimuth0 = azimuth0;
      ta.diagonal = diagonal;
      makeTreeBasis(c, ground, tx, tz, treeYaw, follow, bury,
                    ta.footD, ta.right, ta.up, ta.back);
      Site site{};
      site.species = Climber;
      site.pose = Pose{ta.footD, ta.up, ta.back, climberScale};
      site.phase = woodland_foliage::hash01(seed) * 6.28318f;
      site.faunaMode = woodland_fauna::FaunaController::Mode::FlutedTrunk;
      site.trunk = ta;
      sites.push_back(site);
    };

    auto putCanopyBird = [&](const Chart &c, double cx, double cz, float scale,
                             float radiusX, float radiusZ, float heightM,
                             float speed, uint32_t seed) {
      Axis d = c.at(cx, cz);
      float h0 = ground(d);
      Axis foot = d * (radius + double(h0));
      V3 up = d.render();
      Axis ex = normalized(c.right - d * inner(c.right, d));
      Axis ez = wedge(d, ex);
      Site site{};
      site.species = Bird;
      site.pose = Pose{foot, up, ez.render(), scale};
      site.phase = woodland_foliage::hash01(seed) * 6.28318f;
      site.faunaMode = woodland_fauna::FaunaController::Mode::CanopyGlide;
      site.flight = FlightSpec{radiusX, radiusZ, heightM, speed};
      sites.push_back(site);
    };

    auto addBrackets = [&](const Site &host, int count, float lowY, float highY, uint32_t seed) {
      if (snowy) return;
      const auto &pkg = assets[host.species]->pkg;
      float rear = assets[Polypore]->pkg.boundsHigh.z;
      for (int i = 0; i < count; ++i) {
        float ang = woodland_foliage::hash01(seed + i * 17u) * 6.28318f;
        float y = lowY + (highY - lowY) * woodland_foliage::hash01(seed + i * 29u);
        float r = barkFlank(pkg, ang, y);
        if (r <= 0.f) continue;
        V3 out = host.pose.right() * std::cos(ang) + host.pose.back * std::sin(ang);
        float sc = 0.65f + 0.40f * woodland_foliage::hash01(seed + i * 37u);
        Pose shelf{host.pose.point({std::cos(ang) * r, y, std::sin(ang) * r}),
                   host.pose.up, out * -1.f, sc};
        shelf.foot = shelf.foot + axis(out) * double(rear * sc * 0.70f);
        Site site{};
        site.species = Polypore;
        site.pose = shelf;
        site.phase = woodland_foliage::hash01(seed + i * 43u) * 6.28318f;
        sites.push_back(site);
      }
    };

    if (gladeDist < 420.) {
      // =====================================================================
      // 1. WOODLAND-FLOOR HERO COMPACT PROPS & FAUNA (z = 1.0 .. 5.5 m)
      //    Exact horizontal hollow nurse log framed cleanly across the middle
      //    of the frame + proud perched crested forager bird (hopping/pecking
      //    with tail bob) + 6-leg tripod spore beetle + polypore bracket +
      //    pale cream puffballs + golden chanterelles + sword fern + brambles.
      // =====================================================================
      int floorLogIdx = put(glade, NurseLog, -0.50, 3.88, 0.67f, 1.54f, 0.25f, 0.30f, 8001u);
      if (floorLogIdx >= 0) {
        Site log = sites[size_t(floorLogIdx)];
        if (!snowy) {
          const auto &pkg = assets[NurseLog]->pkg;
          // Front-right camera-facing flank directly beneath the warm splintered hollow cavity!
          float ang = 2.68f, y = 0.24f;
          float r = barkFlank(pkg, ang, y);
          if (r > 0.f) {
            V3 out = log.pose.right() * std::cos(ang) + log.pose.back * std::sin(ang);
            float sc = 0.24f;
            Pose shelf{log.pose.point({std::cos(ang) * r, y, std::sin(ang) * r}),
                       log.pose.up, out * -1.f, sc};
            shelf.foot = shelf.foot + axis(out) * double(assets[Polypore]->pkg.boundsHigh.z * sc * 0.56f);
            Site bs{};
            bs.species = Polypore;
            bs.pose = shelf;
            bs.phase = 1.2f;
            sites.push_back(bs);
          }
        }
        // Crested forager bird perched proudly in clean profile on top of the mossy hollow nurse log,
        // framed clearly inside the upper-middle window with luminous sunlit birch trunks rising above its crest!
        perchOn(floorLogIdx, Bird, -0.02f, 0.40f, -1.32f, 0.70f, 0.002f, 8020u);
        if (!snowy)
          perchOn(floorLogIdx, Beetle, 0.34f, -0.88f, 0.80f, 0.36f, 0.002f, 8025u);
      }

      if (!snowy) {
        put(glade, Puffball, -0.58, 1.32, 0.62f, 0.65f, 0.85f, 0.036f, 8030u);
        put(glade, Chanterelle, 0.64, 1.12, 1.06f, 2.75f, 0.85f, 0.058f, 8031u);
        put(glade, Chanterelle, 0.86, 1.40, 0.76f, 0.85f, 0.85f, 0.055f, 8032u);
        put(glade, Boulder, -0.66, 1.82, 0.38f, 0.42f, 0.72f, 0.38f, 8035u);
        put(glade, Fern, 1.12, 2.28, 1.18f, 1.92f, 0.28f, 0.06f, 8040u);
        put(glade, Fern, 1.64, 2.68, 1.24f, 2.40f, 0.25f, 0.08f, 8043u);
        put(glade, Bramble, 1.56, 2.45, 0.82f, 0.25f, 0.22f, 0.08f, 8041u);
        put(glade, Bramble, 2.02, 3.18, 0.90f, 1.15f, 0.22f, 0.08f, 8044u);
        put(glade, Bramble, -1.52, 2.65, 0.72f, 2.55f, 0.25f, 0.08f, 8042u);
        // Woodland spore beetle tripod-crawling across foreground leaf litter.
        put(glade, Beetle, -0.18, 1.54, 0.38f, 2.1f, 0.85f, 0.0f, 8045u);
      }
      put(glade, Stump, 4.2, 7.8, 0.84f, 1.9f, 0.15f, 0.14f, 8050u);

      // =====================================================================
      // 2. WOODLAND-CANOPY, WOODLAND-WINTER & WOODLAND-FAUNA-HERO GLADE
      //    All 4 rigged Northern Woodland fauna species active in concert:
      //    - Pair of Crested Woodland Browsers striding/browsing by the creek
      //      (winter slow-forage pacing in snow!)
      //    - Bark-Climber Omnivore actively climbing vertically/diagonally UP
      //      the hero FlutedAshA trunk at (-4.2, 34.5) + second climber on
      //      the left-mid mossy nurse log (-11.8, 33.5) + third on (-21.6, 19.2)
      //    - Crested Forager Birds: ground hop/peck on autumn litter & hero
      //      nurse log + crisp unfolded-wing canopy gliders weaving through
      //      the sunlit birch & pine shafts!
      //    - Woodland Spore Beetles: 6-leg tripod crawl along mossy nurse logs,
      //      shattered stumps, and chanterelle/polypore clusters!
      // =====================================================================
      // Grazing / striding pair of antlered crested woodland browsers beside the misty creek
      // (framed cleanly in the open clearing against cool silvery valley mist!).
      put(glade, Browser, 3.15, 42.4, 1.88f, 1.10f, 0.30f, 0.0f, 8101u);
      put(glade, Browser, 1.05, 44.0, 1.70f, 0.84f, 0.30f, 0.0f, 8102u);

      // Bark-Climber Omnivore gripping & climbing UP the iconic hero FlutedAshA trunk at (-4.2, 34.5)!
      putTrunkClimber(glade, -4.2, 34.5, 1.14f, -1.70f, 0.04f, 0.22f,
                      107u, false, true, 1.12f, 1.75f, 2.35f, 0.88f, 0.22f, 8103u);
      // Second Bark-Climber Omnivore spiraling diagonally up the far-left hero fluted ash (-19.2, 19.6).
      putTrunkClimber(glade, -19.2, 19.6, 1.72f, -2.28f, 0.04f, 0.25f,
                      107u, false, true, 1.18f, 2.20f, 3.10f, 0.45f, 0.34f, 8104u);

      // Foreground Crested Forager Bird hopping & pecking on autumn leaves (bottom-left of woodland-canopy).
      put(glade, Bird, -5.8, 26.5, 1.15f, 1.08f, 0.55f, 0.0f, 8105u);

      // Unfolded-wing Crested Forager Birds weaving through the sunlit birch & pine shafts!
      putCanopyBird(glade, -2.75, 35.6, 1.45f, 1.5f, 1.6f, 3.85f, 0.58f, 8108u);
      putCanopyBird(glade, -9.8, 43.5, 1.32f, 6.2f, 7.8f, 7.40f, 0.44f, 8107u);

      // Hero mossy nurse log & chanterelle/polypore foreground cluster for woodland-fauna-hero!
      int heroLogIdx = put(glade, NurseLog, -1.05, 32.8, 0.56f, 1.32f, 0.88f, 0.22f, 8108u);
      if (heroLogIdx >= 0) {
        addBrackets(sites[size_t(heroLogIdx)], 2, 0.35f, 0.72f, 8109u);
        // Hopping/pecking Crested Forager Bird on the mossy hero nurse log!
        perchOn(heroLogIdx, Bird, -0.35f, -0.25f, 0.75f, 1.05f, 0.002f, 8115u);
        // 6-leg tripod-crawling Woodland Spore Beetle on the mossy hero nurse log!
        perchOn(heroLogIdx, Beetle, 0.38f, 0.42f, -0.65f, 1.35f, 0.002f, 8116u);
      }
      if (!snowy) {
        put(glade, Chanterelle, -0.22, 31.85, 1.12f, 1.85f, 0.85f, 0.05f, 8117u);
        put(glade, Beetle, 0.18, 32.05, 1.35f, -1.05f, 0.85f, 0.0f, 8118u);
      }

      // Hero mossy erratic boulders flanking the rocky forest creek (broad face toward camera).
      put(glade, Boulder, -12.6, 33.8, 1.74f, 0.18f, 0.78f, 1.05f, 8110u);
      put(glade, Boulder, 18.2, 39.5, 1.72f, 3.05f, 0.78f, 1.04f, 8111u);
      put(glade, Boulder, 12.8, 20.0, 1.66f, 0.35f, 0.82f, 0.96f, 8112u);

      // Mossy fallen nurse log in left-mid foreground with bounding Bark-Climber Omnivore!
      int log2Idx = put(glade, NurseLog, -11.8, 33.5, 0.82f, 2.10f, 0.90f, 0.24f, 8120u);
      if (log2Idx >= 0) {
        addBrackets(sites[size_t(log2Idx)], 3, 0.45f, 0.88f, 8121u);
        perchOn(log2Idx, Climber, 0.05f, -0.22f, 1.20f, 1.05f, 0.002f, 8122u);
      }

      // Scattered mossy fallen logs, stumps, ferns & selective autumn rosettes across glade banks.
      for (int i = 0; i < 64; ++i) {
        double u = woodland_foliage::hash01(8200u + i * 7u);
        double z = 19.0 + u * u * 66.0;
        double xSpan = std::min(48.0, 1.10 * z + 5.0);
        double x = (woodland_foliage::hash01(8200u + i * 11u) * 2.0 - 1.0) * xSpan;
        double cx = woodland_foliage::creekCenterX(z), hw = woodland_foliage::creekHalfWidth(z);
        if (std::abs(x - cx) < hw + 1.0) continue;
        if (std::hypot(x, z - 38.8) < 4.8) continue; // Keep browsers clear!
        if (std::hypot(x + 1.2, z - 32.8) < 3.6) continue; // Keep woodland-fauna-hero foreground clean!
        float pick = woodland_foliage::hash01(8200u + i * 13u);
        float yaw = woodland_foliage::hash01(8200u + i * 17u) * 6.28318f;
        if (!snowy && pick < 0.42f) {
          put(glade, Fern, x, z, 0.95f + 0.65f * woodland_foliage::hash01(8200u + i * 19u),
              yaw, 0.35f, 0.06f, 8300u + i);
        } else if (!snowy && pick < 0.68f) {
          put(glade, Rosette, x, z, 0.92f + 0.55f * woodland_foliage::hash01(8200u + i * 23u),
              yaw, 0.72f, 0.05f, 8300u + i);
        } else if (!snowy && pick < 0.82f) {
          put(glade, Bramble, x, z, 0.80f + 0.45f * woodland_foliage::hash01(8200u + i * 29u),
              yaw, 0.25f, 0.08f, 8300u + i);
        } else if (pick < 0.91f && (!snowy || (i % 3 == 0))) {
          int nlIdx = put(glade, NurseLog, x, z, 0.68f + 0.32f * woodland_foliage::hash01(8200u + i * 31u),
                          yaw, 0.92f, 0.26f, 8300u + i);
          if (nlIdx >= 0) {
            addBrackets(sites[size_t(nlIdx)], 2, 0.45f, 0.85f, 8400u + i);
            if (!snowy && (i % 4 == 0))
              perchOn(nlIdx, Beetle, 0.12f, -0.18f, yaw + 0.7f, 0.65f, 0.002f, 8450u + i);
          }
        } else if (!snowy || (i % 2 == 0)) {
          int stIdx = put(glade, Stump, x, z, 0.78f + 0.35f * woodland_foliage::hash01(8200u + i * 37u),
                          yaw, 0.15f, 0.14f, 8300u + i);
          if (stIdx >= 0 && !snowy && (i % 5 == 0))
            perchOn(stIdx, Beetle, 0.0f, 0.0f, yaw, 0.62f, 0.002f, 8470u + i);
        }
      }
    }

    // =======================================================================
    // 3. PROCEDURAL STREAMING WOODLAND FAUNA OUTSIDE THE HERO GLADE
    //    Populates rigged browsers, bark-climbers, forager birds, and beetles
    //    across the surrounding Northern Woodland biome cells!
    // =======================================================================
    // Fauna home cells come from the same fixed world grid as the trees.
    // Gathered around the held cell's centre, never the observer's exact spot.
    const int cells = world_grid::cellsPerFace(faunaSpacing);
    world_grid::forEachCellNear(world_grid::centreOf(cachedCell, cells), cells,
                                faunaReach + .5 * faunaSpacing, [&](const world_grid::Cell &cell, Axis cellDir) {
      double dGlade = std::sqrt(std::max(0., 2. - 2. * inner(cellDir, glade.up))) * radius;
      if (dGlade < 155.) return;
      float h = ground(cellDir);
      if (woodland_foliage::woodlandWeight(land, cellDir, h) < 0.15f) return;
      uint32_t cSeed = world_grid::seedOf(cell, 9137u);
      Axis home = world_grid::pointIn(cell, cells, 0.14 + 0.72 * woodland_foliage::hash01(cSeed + 2u),
                                      0.14 + 0.72 * woodland_foliage::hash01(cSeed + 3u));
      Axis east, north;
      world_grid::tangentFrame(home, east, north);
      const Chart local{home, east, north};
      float pick = woodland_foliage::hash01(cSeed + 1u);
      float fyaw = woodland_foliage::hash01(cSeed + 4u) * 6.28318f;
      if (pick < 0.34f) {
        put(local, Browser, 0., 0., 1.45f + 0.30f * woodland_foliage::hash01(cSeed + 5u),
            fyaw, 0.30f, 0.0f, cSeed + 10u);
      } else if (pick < 0.62f) {
        put(local, Climber, 0., 0., 0.95f + 0.20f * woodland_foliage::hash01(cSeed + 6u),
            fyaw, 0.45f, 0.0f, cSeed + 20u);
      } else if (pick < 0.84f) {
        if (woodland_foliage::hash01(cSeed + 7u) < 0.5f)
          putCanopyBird(local, 0., 0., 1.05f, 5.5f, 6.5f, 5.2f, 0.48f, cSeed + 30u);
        else
          put(local, Bird, 0., 0., 0.95f, fyaw, 0.55f, 0.0f, cSeed + 31u);
      } else if (!snowy) {
        put(local, Beetle, 0., 0., 0.68f, fyaw, 0.85f, 0.0f, cSeed + 40u);
      }
    });

    // Build persistent Point-Skeleton Stage 2 controllers for every fauna site.
    // An animal that was already there keeps its controller, so crossing a
    // cell neither restarts its gait nor pays for its warm-up again.
    std::vector<size_t> oldFauna;
    for (size_t i = 0; i < oldControllers.size(); ++i)
      if (oldControllers[i])
        oldFauna.push_back(i);
    controllers.resize(sites.size());
    for (size_t i = 0; i < sites.size(); ++i) {
      const auto &s = sites[i];
      if (auto rk = rigKindFor(s.species)) {
        auto kept = std::find_if(oldFauna.begin(), oldFauna.end(), [&](size_t k) {
          return oldControllers[k] && sameAnimal(oldSites[k], s);
        });
        if (kept != oldFauna.end()) {
          controllers[i] = std::move(oldControllers[*kept]);
          oldControllers[*kept].reset();
          ++faunaKept;
          animatedFauna.push_back(i);
          continue;
        }
        auto &ctrl = controllers[i].emplace(*rk, s.faunaMode, s.phase);
        if (streamed)
          ctrl.warmBudget = streamedWarmTicks;
        if (s.trunk) {
          ctrl.trunk.seed = s.trunk->seed;
          ctrl.trunk.leaning = s.trunk->leaning;
          ctrl.trunk.withScar = s.trunk->withScar;
          ctrl.trunk.treeScale = s.trunk->treeScale;
          ctrl.trunkFootD = s.trunk->footD;
          ctrl.trunkRight = s.trunk->right;
          ctrl.trunkUp = s.trunk->up;
          ctrl.trunkBack = s.trunk->back;
          ctrl.climbBaseY = s.trunk->baseY;
          ctrl.climbSpanY = s.trunk->spanY;
          ctrl.climbAzimuth0 = s.trunk->azimuth0;
          ctrl.climbDiagonal = s.trunk->diagonal;
        }
        if (s.flight) {
          ctrl.flightRadiusX = s.flight->radiusX;
          ctrl.flightRadiusZ = s.flight->radiusZ;
          ctrl.flightHeight = s.flight->height;
          ctrl.flightSpeed = s.flight->speed;
        }
        animatedFauna.push_back(i);
      }
    }

    publishSolids();
    ++populations;
    ++revision;
  }

  // True when two builds placed the same animal: every site comes from fixed
  // seeds, so the same animal lands on exactly the same numbers.
  static bool sameAnimal(const Site &a, const Site &b) {
    auto same = [](Axis p, Axis q) { return p.x == q.x && p.y == q.y && p.z == q.z; };
    auto sameV = [](V3 p, V3 q) { return p.x == q.x && p.y == q.y && p.z == q.z; };
    if (a.species != b.species || a.faunaMode != b.faunaMode || a.phase != b.phase ||
        a.pose.scale != b.pose.scale || !same(a.pose.foot, b.pose.foot) ||
        !sameV(a.pose.up, b.pose.up) || !sameV(a.pose.back, b.pose.back) ||
        a.trunk.has_value() != b.trunk.has_value() ||
        a.flight.has_value() != b.flight.has_value())
      return false;
    if (a.trunk && (a.trunk->seed != b.trunk->seed || !same(a.trunk->footD, b.trunk->footD) ||
                    a.trunk->baseY != b.trunk->baseY || a.trunk->spanY != b.trunk->spanY ||
                    a.trunk->azimuth0 != b.trunk->azimuth0))
      return false;
    return true;
  }

  void publishSolids() const {
    std::vector<solid_props::Solid> solids;
    for (const Site &site : sites) {
      if (site.species != NurseLog && site.species != Stump && site.species != Boulder)
        continue;
      const auto &asset = assets[site.species];
      if (!asset) continue;
      solids.push_back(solid_props::make(
          site.pose.foot, site.pose.right(), site.pose.up, site.pose.back, site.pose.scale,
          site.species == Boulder ? solid_props::Surface::Rock : solid_props::Surface::Bark,
          uint16_t(site.species), solid_props::shapeFor(asset)));
    }
    solid_props::registry().publish(solid_props::Source::WoodlandProps, std::move(solids));
  }

  void updateFaunaSite(size_t idx, PropInstance &inst, const Ground &ground,
                       double simTime, float snow, float autumn,
                       const Axis *observerD, const V3 *observerVel) {
    const auto &site = sites[idx];
    auto &ctrl = *controllers[idx];
    Axis worldFoot = site.pose.foot;
    V3 up = site.pose.up;
    V3 back = site.pose.back;

    if (site.faunaMode == woodland_fauna::FaunaController::Mode::FlutedTrunk) {
      ctrl.updateTrunkClimb(simTime, site.pose.scale, snow, observerD, observerVel,
                            inst.boneMatrices, worldFoot, up, back);
    } else if (site.faunaMode == woodland_fauna::FaunaController::Mode::CanopyGlide) {
      ctrl.updateCanopyGlide(simTime, site.pose.foot, site.pose.up, site.pose.back,
                             inst.boneMatrices, worldFoot, up, back);
    } else if (site.faunaMode == woodland_fauna::FaunaController::Mode::PerchSurface &&
               site.hostIndex >= 0 && site.hostIndex < int(sites.size())) {
      const Site &host = sites[size_t(site.hostIndex)];
      const double hostBaseAlt = std::sqrt(inner(site.pose.foot, site.pose.foot)) - radius;
      const V3 baseUp = unit(site.pose.up);
      const V3 baseBack = unit(site.pose.back - baseUp * dot(baseUp, site.pose.back));
      const V3 baseRight = unit(cross(baseUp, baseBack));
      const V3 hostR = host.pose.right();
      const V3 hostU = host.pose.up;
      const V3 hostB = host.pose.back;
      const float hostScale = std::max(0.1f, host.pose.scale);
      auto perchSurface = [&](Axis, float lx, float lz) -> double {
        V3 deltaW = baseRight * (lx * site.pose.scale) + baseBack * (lz * site.pose.scale);
        float hlx = site.hostLocal.x + dot(deltaW, hostR) / hostScale;
        float hlz = site.hostLocal.z + dot(deltaW, hostB) / hostScale;
        float topY = ridgeTopOf(host.species, hlx, hlz);
        if (topY <= -1e5f)
          return hostBaseAlt;
        float dy = (topY - site.hostLocal.y) * hostScale * dot(hostU, baseUp);
        return hostBaseAlt + double(std::clamp(dy, -0.18f, 0.18f));
      };
      ctrl.updateSurface(simTime, site.pose.foot, site.pose.up, site.pose.back,
                         site.pose.scale, snow, autumn, perchSurface,
                         observerD, observerVel, inst.boneMatrices,
                         worldFoot, up, back);
    } else {
      auto groundSurface = [&ground](Axis n, float, float) -> double {
        return double(ground(n));
      };
      ctrl.updateSurface(simTime, site.pose.foot, site.pose.up, site.pose.back,
                         site.pose.scale, snow, autumn, groundSurface,
                         observerD, observerVel, inst.boneMatrices,
                         worldFoot, up, back);
    }

    inst.customAnchorD = worldFoot;
    inst.customUp = up;
    inst.customForward = back;
    inst.customRight = unit(cross(up, back));
    inst.dir = normalized(worldFoot).render();
    inst.surfaceUp = up;
    inst.altitude = std::sqrt(inner(worldFoot, worldFoot)) - radius;
  }

public:
  static constexpr double faunaSpacing = 42.0, faunaReach = 100.0;
  // Warm-up ticks a frame for an animal that streams in at the edge of reach.
  static constexpr int streamedWarmTicks = 6;
  ~Layer() {
    if (loaded)
      solid_props::registry().clear(solid_props::Source::WoodlandProps);
  }
  uint64_t obstacleRevision() const { return revision; }
  uint64_t populateCount() const { return populations; }
  // Frames that kept the previous frame's static instances.
  uint64_t instanceReuseCount() const { return instanceReuses; }
  // Animals that kept their controller through a rebuild of the sites.
  uint64_t faunaKeptCount() const { return faunaKept; }
  const std::vector<Site> &placements() const { return sites; }
  ClearBand clearBand() const { return active ? clear : ClearBand{}; }

  void prepare(const RenderFrame &frame, double eyeClearance, const Geography &land,
               const Ground &ground, const SeasonState &season,
               const PlanetVoxels &voxels, PropRenderer &props, bool jungleActive,
               const Axis *observerD = nullptr, const V3 *observerVel = nullptr) {
    auto deactivate = [&] {
      instancesLive = false;
      if (active) {
        props.habitatInstances().clear();
        active = false;
      }
      cachedCell = {};
      solid_props::registry().clear(solid_props::Source::WoodlandProps);
    };
    if (jungleActive) {
      // Jungle owns habitatInstances() while it is active.
      instancesLive = false;
      active = false;
      cachedCell = {};
      solid_props::registry().clear(solid_props::Source::WoodlandProps);
      return;
    }
    Axis eyeDir = normalized(frame.eyeD);
    float eyeH = ground(eyeDir);
    float w = woodland_foliage::woodlandWeight(land, eyeDir, eyeH);
    const Chart glade = woodland_foliage::reviewChart();
    double gladeDist = std::sqrt(std::max(0., 2. - 2. * inner(eyeDir, glade.up))) * radius;
    bool inBand = (w > (active ? 0.035f : 0.05f) || gladeDist < (active ? 400. : 380.)) &&
                  eyeClearance < (active ? 680. : 620.);
    if (!inBand) {
      deactivate();
      return;
    }
    ensureLoaded(props);
    if (!available) return;

    active = true;
    clear = {eyeDir, 380.f};

    float snow = std::max(woodland_foliage::ease(0.004f, 0.030f, season.climate.snowpackM),
                          woodland_foliage::ease(1.5f, -2.5f, season.climate.tempC));
    float phase = season.flora.phenology;
    float autumn = woodland_foliage::ease(0.66f, 0.80f, phase) *
                   (1.f - woodland_foliage::ease(0.94f, 1.f, phase));
    float spring = woodland_foliage::ease(0.22f, 0.32f, phase) *
                   (1.f - woodland_foliage::ease(0.45f, 0.56f, phase));
    float frost = woodland_foliage::ease(0.004f, 0.045f, season.climate.snowpackM) *
                  (1.f - woodland_foliage::ease(-1.f, 3.f, season.climate.tempC));

    const world_grid::Cell cell =
        world_grid::track(cachedCell, eyeDir, world_grid::cellsPerFace(faunaSpacing));
    if (cell != cachedCell || std::abs(snow - cachedSnow) > 0.04f) {
      const bool streamed =
          instancesLive && cachedCell.valid() && cell.face == cachedCell.face &&
          std::max(std::abs(cell.x - cachedCell.x), std::abs(cell.y - cachedCell.y)) == 1;
      cachedCell = cell;
      cachedSnow = snow;
      buildSites(land, ground, eyeDir, snow, streamed);
    }

    // A site's instance changes only with the placement, the voxel edits that
    // can hide it and the season. Between those, rebuild only the animated
    // fauna in their slots and leave every other instance as it was.
    auto &out = props.habitatInstances();
    const InstanceKey key{populations, voxels.revision()};
    const std::array<float, 4> seasonNow{autumn, snow, frost, spring};
    auto instanceOf = [&](size_t i, bool animate = true) {
      const auto &site = sites[i];
      PropInstance inst;
      inst.asset = assets[site.species];
      inst.useCustomTransform = true;
      inst.parkedVehicle = !rigKindFor(site.species).has_value();
      inst.customAnchorD = site.pose.foot;
      inst.customRight = site.pose.right();
      inst.customUp = site.pose.up;
      inst.customForward = site.pose.back;
      inst.dir = normalized(site.pose.foot).render();
      inst.surfaceUp = site.pose.up;
      inst.altitude = std::sqrt(inner(site.pose.foot, site.pose.foot)) - radius;
      inst.scale = site.pose.scale;
      inst.windPhase = site.phase;
      inst.windSway = (site.species == Fern || site.species == Bramble || site.species == Rosette);
      // Pure Stage 2 GPU Point-Skeleton skinning for all 4 Woodland fauna!
      inst.faunaPose = 0;
      inst.woodlandStyle = styleOf(site.species);
      inst.woodlandReach = reachOf(site.species);
      inst.woodlandSeason = {autumn, snow, frost, spring};
      inst.weatherKind = (site.species == NurseLog || site.species == Stump || site.species == Boulder) ? 2 : -1;

      if (animate && controllers[i])
        updateFaunaSite(i, inst, ground, frame.time, snow, autumn, observerD, observerVel);
      return inst;
    };
    // Runs job(i) for every animal across the pool. The ridge fields are built
    // on first use, so build them before the animals that read them run side
    // by side.
    auto forEachAnimal = [&](auto &&job) {
      for (size_t i : animatedFauna)
        if (int host = sites[i].hostIndex; host >= 0 && host < int(sites.size()))
          ridgeOf(sites[size_t(host)].species);
      if (!faunaPool)
        faunaPool = std::make_unique<WorkerPool>(
            std::min(3u, std::max(1u, std::thread::hardware_concurrency()) - 1u));
      faunaPool->run(animatedFauna.size(), [&](size_t k) { job(animatedFauna[k]); });
    };
    // The jungle layer shares this list; a size it changed means a rebuild.
    if (instancesLive && key == instanceKey && out.size() == instanceCount) {
      if (seasonNow != instanceSeason) {
        for (auto &inst : out)
          inst.woodlandSeason = {autumn, snow, frost, spring};
        instanceSeason = seasonNow;
      }
      forEachAnimal([&](size_t i) {
        if (slotOf[i] >= 0)
          out[size_t(slotOf[i])] = instanceOf(i);
      });
      ++instanceReuses;
      return;
    }
    out.clear();
    slotOf.assign(sites.size(), -1);
    for (size_t i = 0; i < sites.size(); ++i) {
      const auto &site = sites[i];
      if (site.faunaMode != woodland_fauna::FaunaController::Mode::CanopyGlide &&
          voxels.disturbedSurface(normalized(site.pose.foot)))
        continue;
      slotOf[i] = int(out.size());
      out.push_back(instanceOf(i, false));
    }
    // A new animal warms its rig up here, which is the costly part of a
    // rebuild, so the animals share the pool as they do on every other frame.
    forEachAnimal([&](size_t i) {
      if (slotOf[i] >= 0)
        updateFaunaSite(i, out[size_t(slotOf[i])], ground, frame.time, snow, autumn,
                        observerD, observerVel);
    });
    instanceKey = key;
    instanceCount = out.size();
    instanceSeason = seasonNow;
    instancesLive = true;
  }
};

} // namespace planet::woodland
