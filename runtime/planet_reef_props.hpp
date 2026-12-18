#pragma once
#include "asset_paths.hpp"
#include "planet_marine_scene.hpp"
#include "planet_props.hpp"
#include "planet_reef_kelp.hpp"
#include "planet_sites.hpp"

namespace planet::reef {
class Layer {
  std::array<std::shared_ptr<pbr_asset::GpuAsset>, Count> assets{};
  // Kelp hanging from the arch span, built from the arch's own mesh.
  std::shared_ptr<pbr_asset::GpuAsset> curtain;
  std::future<pbr_asset::PreparedUpload> pending;
  int next = 0;
  bool warm = false;
  std::array<int, 3> previous{{-1, 0, 0}};
  uint64_t casterRevision = 0;
  uint64_t revision = 0;
  GLuint schoolBuffer = 0;
  size_t grounded = 0;
  static constexpr double spacing = 42.;
  void stream(bool settle) {
    while (next < Count) {
      if (!pending.valid()) {
        auto path = fs::path(WORLD_DATA_DIR).parent_path() /
                    "assets/underwater/cooked" /
                    (std::string(names[next]) + ".pbrbin");
        pending = std::async(std::launch::async,
                             pbr_asset::PreparedUpload::read, path);
      }
      if (!settle && pending.wait_for(std::chrono::seconds(0)) !=
                         std::future_status::ready)
        return;
      try {
        assets[next] = std::make_shared<pbr_asset::GpuAsset>(pending.get());
        if (next == Arch) {
          auto drape = kelpCurtain(assets[next]->pkg);
          if (!drape.package.vertices.empty()) {
            pbr_asset::PreparedUpload upload{std::move(drape.package), {}};
            upload.textures.push_back(
                {drape.width, drape.height, std::move(drape.rgba)});
            curtain = std::make_shared<pbr_asset::GpuAsset>(std::move(upload));
          }
        }
      } catch (const std::exception &e) {
        std::fprintf(stderr, "reef asset %s unavailable: %s\n", names[next],
                     e.what());
      }
      ++next;
      if (!settle)
        return;
    }
  }

  void groundProps(std::array<int, 3> cell, const Geography &geo,
                   const PlanetVoxels &voxels, std::deque<PropInstance> &floorProps) {
    floorProps.clear();
    auto ground = [&](Axis n) { return geo.elevation(n); };
    auto place = [&](Species species, Axis n, Axis right, double size) {
      if (!assets[species])
        return;
      double bed = ground(n);
      if (bed >= -.55 || bed < -25.)
        return;
      if (voxels.hasColumn(n) &&
          std::abs(voxels.sampleColumn(n, bed).open - bed) > .25)
        return;
      const auto &pkg = assets[species]->pkg;
      float archHeightScale = species == Arch ? .72f : 1.f;
      size = std::min(size, (-bed - .35) / std::max(.05f, pkg.boundsHigh.y * archHeightScale));
      if (size < .36)
        return;
      auto site =
          seat(n, right, std::max(.18, double(pkg.boundsHigh.x) * size * (species == Arch ? 1.05 : .76)),
               size * (species == Arch      ? .54
                       : species == Outcrop ? .14
                                            : .082),
               ground);
      auto &inst = floorProps.emplace_back();
      inst.asset = assets[species];
      inst.scale = float(size);
      inst.useCustomTransform = true;
      inst.parkedVehicle = true;
      inst.customAnchorD = site.foot;
      if (species == Arch) {
        // Broaden and lower the reef arch into a sweeping weathered basalt
        // sea-bridge rather than a tall narrow symmetrical horseshoe.
        inst.customRight = site.right.render() * 1.48f;
        inst.customUp = site.up.render() * .72f;
        inst.customForward = site.back.render() * 1.14f;
      } else {
        inst.customRight = site.right.render();
        inst.customUp = site.up.render();
        inst.customForward = site.back.render();
      }
      inst.dir = n.render();
      inst.altitude = marine::magnitude(site.foot) - radius;
      inst.reefTissue = species >= Pearl ? .78f : 0.f;
      if (species == Outcrop)
        inst.reefGlow = {.02f, 1.85f, 2.55f, .97f};
      if (species == Arch && curtain) {
        PropInstance drape = inst;
        drape.asset = curtain;
        drape.reefTissue = 1.f;
        drape.faunaPose = 6;
        drape.castsShadow = false;
        drape.windPhase = float(std::fmod(std::abs(site.foot.x * 3.1 + site.foot.z * 1.7), 6.2832));
        floorProps.push_back(std::move(drape));
      }
    };
    // The surveyed reef has an open sand channel framed by basalt and fans.
    auto channelSite = reefChannel;
    Axis up = normalized(axis(channelSite.radial));
    Axis side = normalized(wedge(axis(channelSite.bearing), up)),
         ahead = wedge(up, side);
    struct Colony {
      Species species;
      double x, z, yaw, scale;
    };
    constexpr Colony channel[]{
        // Broad organic weathered sea-bridge arch framed by tall asymmetric right
        // striated basalt pillar, lower left buttress & lower-left cyan-polyp ledge.
        {Arch, 1.5, 15.8, .16, 1.02},     {Outcrop, -4.9, 4.6, 1.52, 1.02},
        {Outcrop, 7.1, 14.2, .32, 1.56},  {Outcrop, -4.2, 16.5, 1.84, 1.06},
        {Pearl, -3.2, 3.6, .4, .88},      {Pearl, -4.2, 4.3, -.74, 1.02},
        {Pearl, 4.4, 6.4, .78, .86},      {Staghorn, 3.6, 3.7, -.32, 1.08},
        {Staghorn, 5.4, 6.0, 1.02, .92},  {Fan, -5.1, 3.1, -.20, .92},
        {Fan, 2.9, 2.8, .22, .88},        {Fan, -3.6, 8.6, .87, .92},
        // Mid-shelf coral heads flanking the sunlit golden-cream caustic sand aisle.
        {Staghorn, -3.1, 9.6, .6, .82},   {Fan, 4.6, 9.2, -.5, .90},
        {Pearl, -2.8, 11.6, .2, .74},     {Staghorn, 6.0, 10.0, .9, .95},
        {Fan, -5.5, 11.2, 1.1, .96},      {Pearl, 5.2, 12.8, -.9, .78},
        {Staghorn, -3.6, 13.2, 1.7, .76}, {Staghorn, 2.8, 5.4, -.85, .60},
        {Pearl, -6.4, 8.7, .3, .88},      {Fan, 7.2, 7.8, -1.2, .92},
        {Staghorn, 7.4, 14.4, -.4, .84},  {Pearl, 3.4, 10.6, 1.2, .66}};
    Axis cellDir = cubeAxis(cell[0], (cell[1] + .5) * spacing / radius,
                            (cell[2] + .5) * spacing / radius);
    if (marine::magnitude(cellDir - up) * radius < 210.)
      for (auto c : channel) {
        Axis n = normalized(up + (side * c.x + ahead * c.z) * (1. / radius));
        place(c.species, n, side * std::cos(c.yaw) + ahead * std::sin(c.yaw),
              c.scale);
      }

    // Additional colonies follow the same sunlit, warm hard-bottom guild as
    // the procedural nursery. Cube-face cells remain fixed during flight.
    field::Ecology ecology;
    for (int y = cell[2] - 3; y <= cell[2] + 3; ++y)
      for (int x = cell[1] - 3; x <= cell[1] + 3; ++x) {
        uint32_t seed =
            geology::hash(uint32_t(x) * 73856093u ^ uint32_t(y) * 19349663u ^
                          uint32_t(cell[0]));
        auto pick = [&] {
          seed = geology::hash(seed + 1);
          return double(seed) / 4294967296.;
        };
        double u = (x + pick()) * spacing / radius,
               v = (y + pick()) * spacing / radius;
        if (std::max(std::abs(u), std::abs(v)) > 1.)
          continue;
        Axis n = cubeAxis(cell[0], u, v);
        if (marine::magnitude(n - up) * radius < 26.)
          continue;
        auto land = geo.terrain.ground({n.x, n.y, n.z}, 1.);
        if (land.h >= -.55f || land.h < -25.f)
          continue;
        field::vec3 d{float(n.x), float(n.y), float(n.z)};
        auto habitat = ecology.evaluateMarine(d, d, -land.h, 0, 0, land.cover.y,
                                              land.trait.y, land.trait.w,
                                              geo.sample(n.render()).wet);
        auto reef =
            ecology.evaluateReef(habitat, -land.h, 0, .5f, land.cover.w);
        if (pick() > reef.reef)
          continue;
        Axis east = normalized(
            wedge(std::abs(n.z) < .94 ? Axis{0, 0, 1} : Axis{0, 1, 0}, n));
        Axis north = wedge(n, east);
        double yaw = pick() * 2 * pi;
        if (pick() < .38) {
          Species rock = pick() < .12 ? Arch : Outcrop;
          place(rock, n,
                east * std::cos(yaw) + north * std::sin(yaw),
                .75 + .3 * pick());
        }
        for (int i = 0; i < 6; ++i) {
          double angle = 2 * pi * pick(), r = 1. + 4. * pick();
          Axis site = normalized(
              n + (east * std::cos(angle) + north * std::sin(angle)) *
                      (r / radius));
          Species coral = Species(int(Pearl) + int(3 * pick()));
          place(coral, site, east * std::cos(angle) + north * std::sin(angle),
                .60 + .55 * pick());
        }
      }
  }

public:
  uint64_t obstacleRevision() const { return casterRevision; }
  ~Layer() {
    if (schoolBuffer)
      glDeleteBuffers(1, &schoolBuffer);
  }
  bool ready(Species species) const { return warm && bool(assets[species]); }
  void prepare(const RenderFrame &f, const Geography &geo,
               const PlanetVoxels &voxels, PropRenderer &props,
               const marine::MarineScene &scene, bool settle) {
    Axis n = normalized(f.eyeD);
    double height = marine::magnitude(f.eyeD) - radius;
    warm = height < 21. && height > -49. &&
           resident(height, geo.elevation(n), warm);
    auto &instances = props.reefInstances();
    if (!warm) {
      if (grounded) ++casterRevision;
      instances.clear();
      grounded = 0;
      previous[0] = -1;
      // Keep ownership of a running decode until it can be discarded without
      // waiting on the render thread. No worker owns or destroys GL objects.
      if (pending.valid() && pending.wait_for(std::chrono::seconds(0)) !=
                                 std::future_status::ready)
        return;
      pending = {};
      assets = {};
      curtain.reset();
      next = 0;
      return;
    }
    int loaded = next;
    stream(settle);
    auto q = cubePoint(n.render());
    std::array<int, 3> cell{q.face, int(std::floor(q.u * radius / spacing)),
                            int(std::floor(q.v * radius / spacing))};
    if (cell != previous || loaded != next || revision != voxels.revision()) {
      ++casterRevision;
      groundProps(cell, geo, voxels, instances);
      grounded = instances.size();
      previous = cell;
      revision = voxels.revision();
    }
    instances.resize(grounded);
    std::vector<Matrix> school;
    Axis center{};
    scene.swimmers([&](Species species, Axis p, marine::Basis b, double size,
                       float phase) {
      if (!assets[species])
        return;
      PropInstance inst;
      inst.asset = assets[species];
      inst.scale = float(size);
      inst.useCustomTransform = true;
      inst.customAnchorD = p;
      inst.customRight = b.x.render();
      inst.customUp = b.y.render();
      inst.customForward = b.z.render();
      inst.dir = normalized(p).render();
      inst.altitude = marine::magnitude(p) - radius;
      inst.faunaPose = species == Ribbon ? 3 : species == Drifter ? 4 : 5;
      inst.windPhase = phase;
      inst.reefTissue = species == Shoal ? .50f : species == Drifter ? .84f : .52f;
      // Bladder chambers glow warm luminous translucent golden amber through the drifter's skin.
      if (species == Drifter)
        inst.reefGlow = {1.85f, 1.02f, .18f, .34f}, inst.reefAura = {1.85f, .88f, .12f, 4.4f};
      if (species != Shoal)
        instances.push_back(std::move(inst));
      else {
        V3 rel;
        school.push_back(inst.instanceRelMatrix(f, rel));
        center = center + p;
      }
    });
    if (school.empty())
      return;
    if (!schoolBuffer)
      glCreateBuffers(1, &schoolBuffer);
    glNamedBufferData(schoolBuffer, school.size() * sizeof(Matrix),
                      school.data(), GL_STREAM_DRAW);
    auto &shoal = instances.emplace_back();
    shoal.asset = assets[Shoal];
    shoal.faunaPose = 5;
    shoal.schoolBuffer = schoolBuffer;
    shoal.schoolCount = GLsizei(school.size());
    shoal.useCustomTransform = true;
    shoal.customAnchorD = center * (1. / school.size());
    shoal.dir = normalized(shoal.customAnchorD).render();
    shoal.altitude = marine::magnitude(shoal.customAnchorD) - radius;
    V3 anchor = (shoal.customAnchorD - f.eyeD).render();
    for (auto &m : school) {
      V3 offset = V3{m.e[12], m.e[13], m.e[14]} - anchor;
      shoal.schoolRadius =
          std::max(shoal.schoolRadius, std::sqrt(dot(offset, offset)));
    }
  }
};
} // namespace planet::reef
