#include "outpost_editor.hpp"
#include "planet_geography.hpp"
#include <iostream>

namespace {
using namespace planet;
using namespace planet::outpost;

void check(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
double length(Axis a) { return std::sqrt(inner(a, a)); }

void surveyMath() {
  Pose pose{48.3, 179.9999999998, 1.625, 38.};
  auto f = frame(pose);
  auto field = [&](Axis d) {
    auto xy = coordinates(f, d);
    return 31.25 + .3 * xy.forward - .2 * xy.right;
  };
  auto placed = snap(pose, field);
  check(length(placed.position - f.up * (radius + 32.875)) < 2e-10,
        "snap altitude");
  double radialFactor = (radius + 31.25) / radius;
  auto expected = normalized(f.up - f.forward * (.3 / radialFactor) +
                             f.right * (.2 / radialFactor));
  check(length(placed.normal - expected) < 1e-8,
        "snap normal on inclined ground");
  check(std::abs(inner(placed.normal, placed.forward)) < 1e-12 &&
            length(wedge(placed.forward, placed.normal) - placed.right) < 1e-12,
        "snap tangent handedness");
  auto subMillimetre = location(offset(f, .0003, 0));
  auto second = snap(subMillimetre, field);
  check(inner(second.position - placed.position, f.forward) > .0002999,
        "submillimetre surface snap");

  auto sphere = [](Axis) { return -72.25; };
  Axis origin = f.up * (radius + 903000.);
  auto hit = pick(origin, f.up * (-2), sphere, -100., 200.);
  check(hit && std::abs(hit->distance - 903072.25) < 1e-6 &&
            length(hit->direction - f.up) < 1e-14,
        "ocean bed pick from orbit");
  check(!pick(origin, f.forward, sphere, -100., 200.) &&
            !pick(origin, f.up, sphere, -100., 200.),
        "ray miss");
  auto exit = pick({0, 0, 0}, {0, 1, 0}, sphere, -100., 200.);
  check(exit && std::abs(exit->distance - (radius - 72.25)) < 1e-7,
        "exit pick from below ground");
  auto tangent =
      pick({radius, -5432, 0}, {0, 1, 0}, [](Axis) { return 0.; }, 0., 0.);
  check(tangent && tangent->distance == 5432., "limb pick");
  auto slope = pick(f.up * (radius + 45), normalized(f.forward - f.up), field,
                    25., 55., .2);
  check(slope && inner(slope->direction - f.up, f.forward) > 0. &&
            std::abs(length(slope->position) - radius -
                     field(slope->direction)) < 1e-7,
        "angled ground pick");
}

void editLifecycle(const char *relief) {
  massif::load(relief);
  watershed::Terrain survey;
  survey.bake();
  Geography geo(survey, 4294967291u);
  Axis here = cubeAxis(4, 1., -.2);
  auto native = geo.elevation(here);
  Manifest m;
  m.seed = 4294967291u;
  bool reject = false;
  auto publish = [&](const Manifest &diff, std::string &err) {
    if (reject) {
      err = "fixture rejected";
      return false;
    }
    return geo.setOutposts(diff, err);
  };
  Editor layout(m, publish);
  auto &journal = geo.outpostChanges();
  check(!geo.hasOutposts() && geo.elevation(here) == native &&
            journal.revision == 0,
        "empty identity");
  std::string error;
  Stamp pad{"pad", StampKind::FlattenPad, location(here), {40, 8, .4}, 0, 0};
  pad.pose.altitudeOffset = 7.125;
  auto opposite = here * -1.;
  auto farHeight = geo.elevation(opposite);
  check(layout.place(pad, error), "place pad");
  check(geo.elevation(here) == float(native + 7.125) &&
            geo.elevation(opposite) == farHeight,
        "edited elevation");
  check(geo.outpostEcology(here).soil < 0. && geo.outpostClearance(here, 0.),
        "foundation soil and clearance");
  auto padFrame = frame(pad.pose);
  check(geo.outpostClearance(offset(padFrame, 0, 9.), 1.01) &&
            !geo.outpostClearance(offset(padFrame, 0, 10.), 1.5),
        "collider crossing edge");
  auto destination = location(opposite);
  check(layout.move("pad", destination.latitudeDeg, destination.longitudeDeg,
                    5., error),
        "move pad");
  check(journal.revision == 2 && journal.history.size() == 3 &&
            geo.elevation(here) == native &&
            !geo.outpostEcology(here).cleared &&
            geo.outpostEcology(opposite).cleared,
        "old and new caps on move");
  check(layout.rotate("pad", -23., error), "rotate pad");
  const auto &oldRoad = journal.history[journal.history.size()-2];
  const auto &newRoad = journal.history.back();
  auto roadTip = offset(frame(layout.manifest().stamps.front().pose), 48., 0.);
  check(!oldRoad.intersects(roadTip, 1.) && newRoad.intersects(roadTip, 1.),
        "rotation must invalidate both oriented footprints");
  Structure relay{"relay", "hab/relay", pad.pose, {3, 2, .2}};
  check(layout.place(relay, error), "structure placement");
  auto poses =
      layout.structureTransforms([&](Axis d) { return geo.surfaceHeight(d); });
  check(poses.size() == 1 &&
            length(poses.front().position -
                   padFrame.up * (radius + geo.surfaceHeight(padFrame.up) +
                                  relay.pose.altitudeOffset)) < 1e-7,
        "structure transforms follow edited terrain");
  check(poses[0].scale == relay.pose.scale, "structure scale");
  auto state = layout.manifest();
  auto revision = journal.revision;
  check(!layout.place(pad, error) && !layout.move("pad", 91., 0., 0., error) &&
            journal.revision == revision && layout.manifest() == state,
        "rejected edits mutate state");
  check(layout.remove("pad", error) && layout.remove("relay", error) &&
            !geo.hasOutposts(),
        "last removal");
  check(layout.undo(error) && layout.undo(error) && layout.manifest() == state,
        "restore deleted records");
  for (int i = 0; i < 4; ++i)
    check(layout.undo(error), "undo chain");
  check(layout.manifest() == m && geo.elevation(here) == native &&
            geo.elevation(opposite) == farHeight,
        "undo restores seed");
  reject = true;
  check(!layout.redo(error) && layout.manifest() == m && !geo.hasOutposts(),
        "failed publish changed cursor");
  reject = false;
  for (int i = 0; i < 4; ++i)
    check(layout.redo(error), "redo chain");
  check(layout.manifest() == state, "redo changed order or transforms");
  check(layout.undo(error) && layout.rotate("pad", 115., error) &&
            !layout.redo(error),
        "branched history");
  m.seed = 0;
  revision = journal.revision;
  check(!geo.setOutposts(m, error) && journal.revision == revision &&
            geo.hasOutposts(),
        "seed mismatch mutated overlay");
}
} // namespace

int main(int argc, char **argv) {
  try {
    check(argc == 2, "missing relief fixture");
    surveyMath();
    editLifecycle(argv[1]);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
