#include "outpost_stamps.hpp"
#include "world_seed_json.hpp"
#include "planet_geography.hpp"
#include "test_temp.hpp"
#include <fstream>
#include <iostream>
#include <limits>
#include <unistd.h>

using namespace planet;
using namespace planet::outpost;
namespace {
void check(bool ok, const std::string &why) {
  if (!ok)
    throw std::runtime_error(why);
}
void near(double a, double b, double tolerance, const std::string &why) {
  check(std::abs(a - b) <= tolerance,
        why + ": " + std::to_string(a) + " vs " + std::to_string(b));
}
struct TempDirectory : test_temp::ScopedDir {
  TempDirectory() : ScopedDir("outpost-test") {}
};
std::string contents(const std::filesystem::path &p) {
  std::ifstream in(p, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

Manifest fixture() {
  Manifest m;
  m.seed = UINT32_MAX;
  Pose exact{12.123456789012345, -179.98765432109876, 2.25, 23.456789012345678,
             1.25};
  Ellipse e{22., 8.5, .5};
  m.stamps = {{"2 trench", StampKind::CarveTrench, exact, e, 0., 4.},
              {"0 pad", StampKind::FlattenPad, exact, e},
              {"1 road", StampKind::GradeRamp, exact, e, -.125}};
  m.structures = {{"3 \"observatory\"", "outposts/observatório", exact, e}};
  return m;
}
void manifestIO() {
  TempDirectory tmp;
  auto a = tmp.path / "first.json", b = tmp.path / "second.json";
  Manifest m = fixture(), round;
  std::string error;
  check(save(a, m, error), error);
  const auto canonical = contents(a);
  check(canonical.find("grade_ramp") != std::string::npos &&
            canonical.find("4294967295") != std::string::npos,
        "JSON names and seed are human readable");
  check(load(a, round, error) && round == m,
        "exact manifest round trip: " + error);
  check(save(b, round, error) && canonical == contents(b),
        "repeat save changed canonical bytes");

  auto bad = m;
  bad.structures[0].id = bad.stamps[0].id;
  check(!save(a, bad, error) && !error.empty() && contents(a) == canonical,
        "invalid save disturbed the last good file");
  check(!save(tmp.path, m, error) && !error.empty(),
        "failed replacement must report failure");
  for (auto &entry : std::filesystem::directory_iterator(tmp.path))
    check(entry.path() == a || entry.path() == b,
          "failed replacement leaked temporary file");

  auto reject = [&](const std::string &s) {
    std::ofstream(b, std::ios::binary) << s;
    check(!load(b, round, error) && !error.empty() && round == m,
          "invalid load accepted or previous manifest disturbed");
  };
  auto replace = [&](std::string s, const std::string &from,
                     const std::string &to) {
    auto i = s.find(from);
    check(i != s.npos, "test replacement missing: " + from);
    s.replace(i, from.size(), to);
    reject(s);
  };
  reject(canonical.substr(0, canonical.size() / 2));
  reject(canonical + "{}");
  reject(canonical + std::string("\0bad", 4));
  replace(canonical, "4294967295", "4294967296");
  replace(canonical, "4294967295", "-1");
  replace(canonical, "4294967295", "\"4\"");
  replace(canonical, "\"version\": 1", "\"version\": 2");
  replace(canonical, "\"seed\":", "\"s\\u0065ed\": 0, \"seed\":");
  replace(canonical, "\"seed\":", "\"seed\\u0000extra\":");
  replace(canonical, "flatten_pad", "terrace");
  replace(canonical, "\"scale\"", "\"wrong\"");
  replace(canonical, "2 trench", "0 pad");
  replace(canonical, "2 trench", "a\\u0000b");
  replace(canonical, "\"latitudeDeg\": 12", "\"latitudeDeg\": 92");
  replace(canonical, "\"depth\": 4", "\"depth\": null");
  check(!load(tmp.path / "missing", round, error) && round == m,
        "missing file disturbed state");

  Manifest clean;
  clean.seed = 2107;
  check(save(a, clean, error) && load(a, round, error) && clean == round,
        "replace populated manifest with empty one");

  m.version = 2;
  m.seed = UINT64_MAX;
  m.worldLock = planet::seed_io::encode(planet::numericWorld(m.seed));
  check(save(a, m, error) && load(a, round, error) && round == m, "locked world round trip: " + error);
  check(save(b, round, error) && contents(a) == contents(b), "locked layout save changed bytes");
}
void validationAndPreparation() {
  std::string error;
  auto m = fixture();
  auto reject = [&](auto mutate) {
    auto invalid = m;
    mutate(invalid);
    check(!validate(invalid, error) && !error.empty(),
          "malformed record accepted");
  };
  reject([](auto &v) { v.stamps[0].pose.latitudeDeg = NAN; });
  reject([](auto &v) { v.structures[0].pose.longitudeDeg = -181.; });
  reject([](auto &v) { v.stamps[0].pose.headingDeg = INFINITY; });
  reject([](auto &v) { v.stamps[0].footprint.halfLength = 0.; });
  reject([](auto &v) { v.stamps[0].footprint.shoulder = 0.; });
  reject([](auto &v) { v.stamps[0].footprint.halfWidth = radius * pi; });
  reject([](auto &v) { v.stamps[0].pose.scale = -1.; });
  reject([](auto &v) { v.stamps[0].kind = static_cast<StampKind>(123); });
  reject([](auto &v) { v.stamps[1].grade = 1.; });
  reject(
      [](auto &v) { v.stamps[0].depth = .1; }); // offset would raise the ground
  reject([](auto &v) { v.structures[0].asset.clear(); });
  reject([](auto &v) { v.structures[0].asset = std::string(1, char(0xff)); });
  PreparedOverlay o;
  int calls = 0;
  auto ground = [&](Axis) {
    ++calls;
    return 50.;
  };
  check(prepare(m, ground, o, error) && calls == 4,
        "one native anchor per record");
  auto before = o.footprints;
  std::reverse(m.stamps.begin(), m.stamps.end());
  check(prepare(m, ground, o, error) && o.footprints == before,
        "stable ID order");
  Axis up = frame(m.stamps[0].pose).up;
  auto s = o.evaluate(up, 100.);
  near(s.height, 52.25 - (4. * 1.25 - 2.25), 1e-10,
       "additive trench follows pad and ramp; foundation preserves height");
  check(calls == 8 && s.cleared, "sampling called native anchors again");
  check(!prepare(
            m, [](Axis) { return NAN; }, o, error) &&
            o.footprints == before,
        "failed anchor replaced live overlay");
  check(!prepare(
            m,
            [](Axis) -> double {
              throw std::runtime_error("missing native tile");
            },
            o, error) &&
            o.footprints == before && error == "missing native tile",
        "callback failure replaced live overlay");
  check(prepare(
            m, [](Axis) { return 51.; }, o, error) &&
            o.footprints != before,
        "changed native anchor missing from invalidation");
  check(prepare(Manifest{}, {}, o, error) && o.footprints.empty(),
        "empty overlay sampled ground");
  auto identity = o.evaluate(up, -0.);
  check(std::signbit(identity.height) && !identity.cleared &&
            identity.soilDepthDelta == 0. && identity.screeDelta == 0. &&
            identity.drainageDelta == 0.,
        "empty overlay changed native sample bits");
}

void frameMath() {
  for (double lat : {-90., -89.9999999, 0., 36.7, 89.9999999, 90.}) {
    Pose p{lat, 179.9999999, 20., 61.5};
    auto f = frame(p);
    near(inner(wedge(f.forward, f.up), f.right), 1., 4e-15, "frame handedness");
    near(inner(f.forward, f.right), 0., 3e-15, "frame orthogonality");
    for (double d : {1.e-4, 24., 500000.}) {
      Axis v = offset(f, d, -.35 * d);
      auto c = coordinates(f, v);
      near(c.forward, d, 6e-10, "spherical forward round trip");
      near(c.right, -.35 * d, 6e-10, "spherical right round trip");
      auto rebuilt = frame(location(v)).up;
      auto delta = rebuilt - v;
      near(std::sqrt(inner(delta, delta)) * radius, 0., 8e-10,
           "location round trip");
    }
  }
  auto g = frame({});
  check(g.up.x == 1. && g.forward.z == 1. && g.right.y == 1.,
        "geographic north and east");
}

void smoothTerrain(StampKind kind) {
  auto m = fixture();
  Stamp s = m.stamps[kind == StampKind::CarveTrench  ? 0
                     : kind == StampKind::FlattenPad ? 1
                                                     : 2];
  s.pose = {0., 179.99999, -2., 90., 2.};
  s.footprint = {20., 8., .5};
  m.stamps = {s};
  m.structures.clear();
  PreparedOverlay o;
  std::string error;
  check(prepare(m, [](Axis) { return 40.; }, o, error), error);
  const Frame f = frame(s.pose);
  auto sample = [&](double x, double y) {
    return o.evaluate(offset(f, x, y), 40. + .33 * x + .45 * y);
  };
  double expected = kind == StampKind::CarveTrench
                        ? 40. + .33 * 8. + .45 * 3. - 10.
                    : kind == StampKind::GradeRamp ? 38. + s.grade * 8.
                                                   : 38.;
  near(sample(8., 3.).height, expected, 1e-9, "edited core height");
  check(sample(0., 15.99).cleared && !sample(0., 16.01).cleared,
        "oriented clearance");
  auto edge = sample(0., 20.);
  check(edge.screeDelta > .5 &&
            edge.soilDepthDelta > sample(0., 0.).soilDepthDelta,
        "embankment material transition");
  for (double y : {24.01, 100., pi * radius}) {
    auto outside = sample(0., y);
    check(outside.height == 40. + .45 * y && outside.screeDelta == 0. &&
              outside.soilDepthDelta == 0. && outside.drainageDelta == 0. &&
              !outside.cleared,
          "outside must be bit-identical");
  }
  for (double join : {-24., -16., 16., 24.}) {
    // One-sided derivatives at both joins. The native surface has nonzero
    // grade, so a missing derivative blend at the outer join would be visible.
    double h = .0005;
    auto left = sample(0., join - h), at = sample(0., join),
         right = sample(0., join + h);
    for (auto component : {&Effect::height, &Effect::drainageDelta,
                           &Effect::soilDepthDelta, &Effect::screeDelta}) {
      double l = (at.*component - left.*component) / h;
      double r = (right.*component - at.*component) / h;
      near(l, r, 1e-6, "shoulder derivative continuity");
    }
  }
  // Signed longitude jumps by nearly 360 degrees across this short transect.
  auto west = offset(f, -1.5, 0.), east = offset(f, 1.5, 0.);
  check(location(west).longitudeDeg * location(east).longitudeDeg < 0.,
        "test crosses antimeridian");
  near(sample(1.5, 0.).height - sample(-1.5, 0.).height,
       3. * (kind == StampKind::GradeRamp     ? s.grade
             : kind == StampKind::CarveTrench ? .33
                                              : 0.),
       1e-9, "terrain continuity at antimeridian");
}

void cubeSeams() {
  Manifest m;
  Pose p = location(cubeAxis(0, -1., -1.));
  p.headingDeg = 18.;
  p.altitudeOffset = 3.;
  std::string error;
  for (auto k :
       {StampKind::FlattenPad, StampKind::GradeRamp, StampKind::CarveTrench}) {
    Stamp s{"corner", k, p, {120., 40., .4}};
    if (k == StampKind::GradeRamp)
      s.grade = .25;
    if (k == StampKind::CarveTrench)
      s.depth = 12.;
    m.stamps = {s};
    PreparedOverlay o;
    check(prepare(m, [](Axis) { return 10.; }, o, error), error);
    auto effect = [&](Axis d) { return o.evaluate(d, 13. + d.x); };
    for (double t : {1., .99996, .99990, .99980}) {
      // The same edge vertex reached from different faces (triple at t=1).
      auto a = effect(cubeAxis(0, -1., -t)), b = effect(cubeAxis(4, 1., -t));
      check(a.height == b.height && a.drainageDelta == b.drainageDelta &&
                a.soilDepthDelta == b.soilDepthDelta &&
                a.screeDelta == b.screeDelta && a.cleared == b.cleared,
            "cube-edge mismatch");
      if (t == 1.)
        check(effect(cubeAxis(2, 1., 1.)).height == a.height,
              "cube corner mismatch");
      constexpr double step = 1e-10;
      auto onX = effect(cubeAxis(0, -1. + step, -t)),
           onZ = effect(cubeAxis(4, 1. - step, -t));
      near(onX.height, onZ.height, 5e-5, "one-sided cube seam height");
      near(onX.screeDelta, onZ.screeDelta, 3e-5, "one-sided cube seam scree");
    }
  }
}
} // namespace

int main() {
  try {
    manifestIO();
    validationAndPreparation();
    frameMath();
    for (auto k :
         {StampKind::FlattenPad, StampKind::GradeRamp, StampKind::CarveTrench})
      smoothTerrain(k);
    cubeSeams();
    std::cout
        << "Outpost manifest, geodesic stamps and ecology checks passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
