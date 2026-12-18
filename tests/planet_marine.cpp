#include "pbr_asset.hpp"
#include "planet_ocean_optics.hpp"
#include "planet_reef.hpp"
#include "planet_reef_kelp.hpp"
#include <cstdio>
#include <json-c/json.h>
#include <stdexcept>
using namespace planet;
using namespace planet::marine;
namespace {
void check(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}
void cookedReef() {
  namespace fs = std::filesystem;
  fs::path root = REEF_SOURCE_DIR;
  std::unique_ptr<json_object, decltype(&json_object_put)> manifest(
      json_object_from_file(
          (root / "assets/underwater/cooked/manifest.json").c_str()),
      json_object_put);
  check(bool(manifest), "Missing marine manifest");
  auto rows = json_object_object_get(manifest.get(), "assets");
  check(rows && json_object_array_length(rows) == reef::Count,
        "Incomplete reef manifest");
  std::array<bool, reef::Count> found{};
  for (size_t i = 0; i < json_object_array_length(rows); ++i) {
    auto row = json_object_array_get_idx(rows, i);
    auto key = [&](const char *name) {
      return json_object_object_get(row, name);
    };
    std::string slug = json_object_get_string(key("slug"));
    auto it = std::find(reef::names.begin(), reef::names.end(), slug);
    check(it != reef::names.end(), "Unexpected reef species");
    size_t kind = it - reef::names.begin();
    check(!found[kind], "Duplicate reef species");
    found[kind] = true;
    auto path = root / json_object_get_string(key("cooked"));
    check(path.filename() == slug + ".pbrbin" &&
              fs::file_size(path) ==
                  size_t(json_object_get_int64(key("bytes"))),
          "Unhydrated or incorrect marine LFS package");
    auto pkg = pbr_asset::Package::load(path);
    check(pkg.lods.size() == 3 && !pkg.textures.empty(),
          "Missing marine LODs or textures");
    for (size_t lod = 0; lod < pkg.lods.size(); ++lod) {
      const auto &range = pkg.lods[lod];
      uint32_t indices = 0;
      for (uint32_t j = 0; j < range.submeshCount; ++j)
        indices += pkg.submeshes.at(range.firstSubmesh + j).indexCount;
      check(indices == 3u * json_object_get_int(json_object_array_get_idx(
                                key("lod_triangles"), lod)),
            "Marine LOD count");
    }
    if (kind == reef::Arch) {
      // The kelp curtain finds the vault and hangs inside the opening:
      // roots sunk into the span, tips clear of the bed, middle left open.
      auto shape = reef::measureArch(pkg);
      check(shape.first >= 0 && shape.last - shape.first > 8,
            "Arch opening not found");
      auto drape = reef::kelpCurtain(pkg);
      const auto &kelp = drape.package;
      check(!kelp.vertices.empty() && kelp.lods.size() == 1 &&
                kelp.textures.size() == 1 &&
                drape.rgba.size() == size_t(drape.width) * drape.height * 4 &&
                kelp.materials.at(0).doubleSided,
            "Kelp curtain package");
      check(kelp.indices.size() % 3 == 0 &&
                *std::max_element(kelp.indices.begin(), kelp.indices.end()) <
                    kelp.vertices.size(),
            "Kelp curtain indices");
      float left = shape.x0 + shape.step * float(shape.first),
            right = shape.x0 + shape.step * float(shape.last + 1);
      float bed = pkg.boundsLow.y + .12f * (pkg.boundsHigh.y - pkg.boundsLow.y);
      size_t middle = 0;
      for (const auto &v : kelp.vertices) {
        check(v.pos.x > left - .5f && v.pos.x < right + .5f && v.pos.y > bed,
              "Kelp curtain leaves the opening");
        if (v.v < .02f)
          check(v.pos.y > shape.at(v.pos.x) - .05f, "Kelp holdfast below vault");
        middle += std::abs(v.pos.x - .5f * (left + right)) < .12f * (right - left);
      }
      check(middle * 10 < kelp.vertices.size(), "Kelp curtain closes the arch");
    }
    auto box = pkg.boundsHigh - pkg.boundsLow;
    std::array<float, 3> extent{box.x, box.y, box.z};
    for (int axis = 0; axis < 3; ++axis)
      check(std::abs(extent[axis] -
                     json_object_get_double(json_object_array_get_idx(
                         key("dimensions_xyz_m"), axis))) < .025,
            "Cooked marine scale in metres");
    check(kind < reef::Drifter
              ? std::abs(pkg.boundsLow.y) < .025
              : std::abs(pkg.boundsLow.z + pkg.boundsHigh.z) < .025,
          "Cooked marine pivot");
  }
}
void reefPlacementAndLight() {
  Axis up{0, 1, 0}, right{1, 0, 0};
  auto bed = [](Axis n) {
    return -12. + radius * (.17 * n.x - .23 * n.z) / n.y;
  };
  auto site = reef::seat(up, right, 2., .14, bed);
  check(std::abs(magnitude(site.foot) - radius - bed(up) + .14) < 1e-6,
        "Root sink on shelf");
  check(inner(site.up, normalized({-.17, 1, .23})) > .99999 &&
            inner(wedge(site.right, site.up), site.back) > .99999,
        "Root slope basis");
  check(!reef::resident(-20, -39, false) && reef::resident(-20, -39, true) &&
            !reef::resident(-10, -90, true),
        "Shelf residency hysteresis");
  for (Axis v :
       {Axis{0, 0, 0}, Axis{.5, .7, -1.1}, Axis{0, 1, 0}, Axis{0, -1, 0}}) {
    auto b = swimHeading(v);
    check(inner(wedge(b.x, b.y), b.z) > .999999 &&
              std::abs(inner(b.z, b.x)) < 1e-6,
          "Swimmer orthonormal basis");
    if (magnitude(v) > 0.)
      check(inner(b.z, normalized(v)) < -.99999, "Minus-Z forward");
  }
  double lastLight = 1e6, lastRatio = 1e6, lastThrough = 1.;
  for (float depth : {0.f, 3.f, 12.f, 25.f, 40.f, 60.f, 120.f, 300.f}) {
    auto ambient = field::bandRGB(field::waterInscatter(depth));
    double light = ambient.x + ambient.y + ambient.z,
           ratio = ambient.y / ambient.z;
    check(light < lastLight && ratio < lastRatio,
          "Emerald to sapphire scattering with depth");
    lastLight = light;
    lastRatio = ratio;
    auto t = field::reefThrough(8.f, depth, field::vec4(.1f, .03f, 0.f, 0.f));
    check(t.x <= t.y && t.y <= t.z && t.z <= t.w && t.w <= lastThrough,
          "Spectral extinction with depth");
    lastThrough = t.w;
    auto near = field::reefFocusReach(depth, .02f),
         far = field::reefFocusReach(depth, 1.f);
    check(far == 0 && near >= 0 && near <= 1 && (depth < 45 || near == 0),
          "Caustic footprint and depth limits");
    for (float fold : {0.f, .4f, 1.f, 2.f})
      for (float opening : {0.f, 1.f}) {
        auto shaft = field::shaftGain(fold, opening, depth);
        check(std::isfinite(shaft) && shaft >= .18f && shaft <= 5.5f,
              "Bounded wave caustic gain");
      }
  }
}
void hydro() {
  auto still = [](Axis) { return Fluid{}; };
  Hull vessel;
  vessel.pos.y = .7;
  double a = .16;
  vessel.axes.x = {std::cos(a), std::sin(a), 0};
  vessel.axes.y = {-std::sin(a), std::cos(a), 0};
  for (int i = 0; i < 120 * 55; ++i)
    vessel.step(still, {});
  check(std::abs(vessel.pos.y) < .031 && std::abs(vessel.axes.x.y) < .025,
        "Boat draft / roll release");
  auto stream = [](Axis) { return Fluid{0, {0, 1, 0}, {.85, 0, 0}}; };
  for (int i = 0; i < 120 * 90; ++i)
    vessel.step(stream, {});
  check(vessel.vel.x > .79 && vessel.vel.x <= .851,
        "Boat drifts with the current");
  Hull impact;
  impact.pos.y = 2.2;
  impact.vel.y = -2.;
  for (int i = 0; i < 120; ++i)
    impact.step(still, {});
  check(impact.slamEvents == 1, "A bow entry produces one slam");
  Hull planing;
  planing.vel.z = -6.;
  planing.step(still, {});
  check(planing.vel.y > 0 && planing.reaction.y < 0,
        "Forward chine lift transfers downward momentum to the water");
  Hull sub;
  sub.sub = true;
  sub.pos.y = -100;
  for (int i = 0; i < 7200; i++)
    sub.step(still, {});
  check(std::abs(sub.pos.y + 100) < .2 &&
            std::abs(sub.pressure - 1005525) < 1500,
        "Neutral sub draft and pressure");
  sub.pos.y = -330;
  sub.step(still, {});
  check(sub.overstressed(), "Pressure rating");
  Controls dive;
  dive.planes = .62;
  dive.throttle = .4;
  auto other = sub;
  sub.vel.z = other.vel.z = -3.;
  for (int i = 0; i < 180; i++) {
    sub.step(still, dive);
    auto opposite = dive;
    opposite.planes = -.62;
    other.step(still, opposite);
  }
  check(sub.axes.z.y > .02 && other.axes.z.y < -.02,
        "Dive planes reverse pitching moment");
  Hull turning;
  turning.sub = true;
  turning.pos.y = -50.;
  turning.vel.z = -3.;
  Controls steer;
  steer.rudder = .7;
  for (int i = 0; i < 120; ++i)
    turning.step(still, steer);
  check(turning.axes.z.x > .005, "Submerged rudder produces a turn");
  Hull sinking;
  sinking.sub = true;
  sinking.pos.y = -10.;
  dive = {};
  dive.ballast = 1.;
  for (int i = 0; i < 1800; i++)
    sinking.step(still, dive);
  check(sinking.pos.y < -12. && sinking.ballast > .59,
        "Ballast flood rate and dive");
}
void biology() {
  School a, b;
  a.seed({0, -6, 0});
  b = a;
  for (int i = 0; i < 900; i++) {
    for (auto &s : {&a, &b})
      s->step(1. / 30, i / 30., {.28, 0, 0}, {0, -8, 1}, {-4, -6, 0}, -10.);
    for (auto &f : a.fish)
      check(f.p.y >= -9.6 && f.p.y <= -.55 && magnitude(f.v) <= 2.501 &&
                magnitude(f.p - a.home) < 13,
            "Photic school escaped habitat");
  }
  check(a.fish[42].p.x == b.fish[42].p.x, "Deterministic school");
}
void mining() {
  auto bed = [](Axis) { return -12.; };
  Sediment sediment;
  sediment.seed({0, -12, 0}, bed);
  auto mass = [&] {
    double m = sediment.recovered + sediment.buried;
    for (auto &n : sediment.nodules)
      m += n.mass;
    for (auto &p : sediment.clouds)
      m += p.suspended + p.deposit;
    return m;
  };
  double initial = mass();
  check(!sediment.dredge({0, 0, 0}), "Intake reaches through water");
  check(sediment.dredge({0, -12, 0}), "No deposit underneath intake");
  auto &p = sediment.clouds[0];
  double x = p.p.x;
  for (int i = 0; i < 360; i++)
    sediment.step(1. / 30, {.4, 0, 0}, bed);
  check(p.p.x > x + 4.7 && p.dustCenter.x > x && p.dustCenter.x < p.p.x &&
            p.deposit > .03,
        "Downstream sediment transport and deposition");
  double dust = p.deposit;
  for (int i = 0; i < 5400; i++)
    sediment.step(1. / 30, {.4, 0, 0}, bed);
  check(p.deposit < dust * .02 && std::abs(mass() - initial) < 1e-8,
        "Ecological recovery and material balance");
}
} // namespace
int main() {
  try {
    cookedReef();
    reefPlacementAndLight();
    hydro();
    biology();
    mining();
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
