#include "planet_marine_specimens.hpp"
#include "pbr_asset.hpp"
#include "planet_geography.hpp"
#include <iostream>
#include <json-c/json.h>
#include <set>

using namespace planet;
using namespace planet::specimens;
namespace fs = std::filesystem;

static void require(bool valid, const std::string &reason) {
  if (!valid)
    throw std::runtime_error(reason);
}
static void verifyPack(const fs::path &root, Species first,
                       const Geography &geo) {
  auto dir = root / "assets" / directory(first) / "cooked";
  std::unique_ptr<json_object, decltype(&json_object_put)> manifest(
      json_object_from_file((dir / "manifest.json").c_str()), json_object_put);
  require(bool(manifest), "missing manifest in " + dir.string());
  auto rows = json_object_object_get(manifest.get(), "assets");
  require(rows && json_object_array_length(rows) == 16,
          "expected 16 manifest entries");
  std::set<std::string> seen;
  for (int i = 0; i < 16; ++i) {
    auto row = json_object_array_get_idx(rows, i);
    auto get = [&](const char *key) {
      auto value = json_object_object_get(row, key);
      require(value != nullptr, std::string("missing manifest field ") + key);
      return value;
    };
    std::string name = json_object_get_string(get("slug"));
    auto start = names.begin() + first;
    auto it = std::find(start, start + 16, name);
    require(it != start + 16 && seen.insert(name).second,
            "unexpected species " + name);
    auto s = Species(it - names.begin());
    auto path = root / json_object_get_string(get("cooked"));
    require(path == dir / (name + ".pbrbin") &&
                fs::file_size(path) ==
                    size_t(json_object_get_int64(get("bytes"))),
            name + " package");
    auto pkg = pbr_asset::Package::load(path);
    require(pkg.lods.size() == 3 && pkg.radius > 0 && std::isfinite(pkg.radius),
            name + " bounds/LODs");
    for (int lod = 0; lod < 3; ++lod) {
      const auto &range = pkg.lods[lod];
      size_t indices = 0;
      for (unsigned j = 0; j < range.submeshCount; ++j) {
        const auto &mesh = pkg.submeshes.at(range.firstSubmesh + j);
        require(mesh.lod == unsigned(lod) &&
                    size_t(mesh.firstIndex) + mesh.indexCount <=
                        pkg.indices.size(),
                name + " LOD range");
        indices += mesh.indexCount;
      }
      require(indices &&
                  indices == 3u * json_object_get_int(json_object_array_get_idx(
                                      get("lod_triangles"), lod)),
              name + " geometry");
    }
    require(!pkg.textures.empty(), name + " textures");
    for (const auto &blob : pkg.textures) {
      uint32_t w = 0, h = 0;
      auto pixels = pbr_asset::decodePngRgba(blob.pngBytes, w, h);
      require(w == blob.width && h == blob.height &&
                  pixels.size() == 4ull * w * h,
              name + " texture decode");
    }
    for (const auto &v : pkg.vertices)
      require(std::isfinite(dot(v.pos, v.pos)) &&
                  std::isfinite(dot(v.normal, v.normal)),
              name + " nonfinite mesh");
    if (json_object_object_get(row, "emissive"))
      require(std::any_of(pkg.materials.begin(), pkg.materials.end(),
                          [&](const auto &m) {
                            return m.emissiveTex >= 0 &&
                                   size_t(m.emissiveTex) <
                                       pkg.textures.size() &&
                                   *std::max_element(m.emissive.begin(),
                                                     m.emissive.end()) > 0;
                          }),
              name + " emission channel");
    pbr_asset::Package holdfast;
    if (s == Pods)
      holdfast = pbr_asset::Package::load(
          dir / (std::string(names[Holdfast]) + ".pbrbin"));
    size_t placed = 0;
    for (Habitat h : {Vents, Trench, Kelp, Canyon}) {
      auto chart = survey(h);
      auto ground = [&](Axis n) { return geo.elevation(n); };
      auto checkPose = [&](const Colony &c) {
        if (c.species != (s == Pods ? Holdfast : s))
          return;
        Axis last{};
        for (double time : {0., 2.7, 971.}) {
          auto p = pose(chart, c, pkg.boundsLow, pkg.boundsHigh, time, ground);
          if (s == Pods) {
            auto rootPose = pose(chart, c, holdfast.boundsLow,
                                 holdfast.boundsHigh, time, ground);
            auto socket = stipeSocket(holdfast);
            p = mountPods(rootPose, socket);
            require(marine::magnitude(rootPose.point(socket) - p.foot) <
                        .1 * c.scale,
                    name + " stipe contact");
          }
          double alt = marine::magnitude(p.foot) - radius;
          require(alt < 0 && std::isfinite(alt), name + " underwater pivot");
          require(std::abs(inner(wedge(p.axes.x, p.axes.y), p.axes.z) - 1.) <
                      1.e-5,
                  name + " handedness");
          double bed = ground(normalized(p.foot));
          if (animal(s) && !crab(s))
            require(alt + pkg.boundsLow.y * c.scale > bed,
                    name + " floor clearance");
          else if (s != Pods)
            require(alt <= bed + .04 &&
                        bed - alt < std::max(2.f, pkg.radius) * c.scale,
                    name + " seat");
          if (time > 0.)
            require(animal(s) == (marine::magnitude(p.foot - last) > .0001),
                    name + " motion");
          if (submerged(p, pkg.boundsLow, pkg.boundsHigh))
            ++placed;
          last = p.foot;
        }
      };
      colonies(h, checkPose);
      if (h == Vents)
        checkPose({Smoker, 0, 12});
      if (h == Trench)
        checkPose({Arch, 0, 16});
    }
    require(placed > 0, name + " absent from habitats");
    if (s == Smoker)
      for (Axis mouth : throats) {
        double nearest = 1.e6;
        for (const auto &v : pkg.vertices)
          nearest = std::min(nearest, marine::magnitude(axis(v.pos) - mouth));
        require(nearest < .25, "chimney attachment misses rim");
      }
  }
}
static void verifyPackChoice() {
  int shelfReads = 0;
  auto onShelf = [&] { ++shelfReads; return true; };
  auto offShelf = [&] { ++shelfReads; return false; };
  require(packAt(2., -80., false, onShelf) < 0 && packAt(-.3, -80., false, onShelf) < 0,
          "no pack above the waterline");
  require(packAt(-30., -60., false, offShelf) == Ledge, "kelp canyon bed");
  require(packAt(-3., -10., false, onShelf) == Ledge, "shallow canyon shelf");
  require(packAt(-3., -10., false, offShelf) < 0, "shallow bed off the shelf");
  require(packAt(-2., -3., false, onShelf) < 0, "surf zone");
  require(packAt(-150., -200., false, offShelf) == Smoker, "vent field");
  require(packAt(-40., -200., false, offShelf) < 0, "open water over the vents");
  shelfReads = 0;
  require(packAt(-150., -200., false, onShelf) == Smoker &&
              packAt(-30., -60., false, onShelf) == Ledge && shelfReads == 0,
          "the shelf is only read where it decides");
  // The pack in use holds on a little past its edge, so an eye that sits on
  // the boundary does not swap packs back and forth.
  require(packAt(-70., -115., false, offShelf) == Ledge &&
              packAt(-70., -115., true, offShelf) == Smoker,
          "the vents pack holds past its bed limit");
  require(packAt(-55., -130., false, offShelf) < 0 &&
              packAt(-55., -130., true, offShelf) == Smoker,
          "the vents pack holds past its depth limit");

  // A world whose pack depends only on how far east the eye is.
  auto packOf = [](Axis eye) { return eye.x < 100. ? int(Ledge) : int(Smoker); };
  Axis east{14., 0., 0.};
  require(packAhead({0., 0., 0.}, east, Ledge, packOf) == Smoker,
          "the next pack on the path must be found");
  require(packAhead({0., 0., 0.}, east * -1., Ledge, packOf) < 0,
          "no prefetch when the path stays in the held pack");
  require(packAhead({0., 0., 0.}, east * .01, Ledge, packOf) < 0,
          "no prefetch for a still eye");
  require(packAhead({0., 0., 0.}, east, Ledge, packOf, {1., 2.}) < 0,
          "no prefetch beyond the horizons");
  require(packAhead({0., 0., 0.}, east, -1, packOf) == Ledge,
          "the nearest pack ahead wins");
  require(packAhead({0., 0., 0.}, east, Ledge,
                    [](Axis eye) { return eye.x < 100. ? int(Ledge) : -1; }) < 0,
          "open water ahead needs no pack");
  require(Smoker / packSize == 0 && Ledge / packSize == 1 && Count == 2 * packSize,
          "two packs of sixteen");
}

int main(int argc, char **argv) {
  try {
    require(argc == 2, "missing source root");
    fs::path root = argv[1];
    massif::load((root / "third_party/teton_relief/relief.pgm").string());
    watershed::Terrain survey;
    survey.bake();
    Geography geo(survey);
    verifyPack(root, Smoker, geo);
    verifyPack(root, Ledge, geo);
    verifyPackChoice();
    for (float distance : {0.f, 22.f, 40.f, 85.f, 130.f}) {
      float sum = 0.f;
      int count = 0;
      lods(distance, [&](int lod, float coverage) {
        require(lod >= 0 && lod < 3, "invalid LOD");
        sum += coverage >= 0.f ? coverage : 1.f + coverage;
        ++count;
      });
      require(std::abs(sum - 1.f) < 1.e-6f &&
                  count == (distance == 22.f || distance == 85.f ? 2 : 1),
              "non-complementary LOD coverage");
    }
    std::cout << "32 packages, 96 LODs, all texture maps and four surveyed "
                 "habitats passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
