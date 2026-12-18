#include "outpost_editor.hpp"
#include "planet_ecosystem.hpp"
#include "planet_geography.hpp"
#include "world_seed_json.hpp"
#include "test_temp.hpp"
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

namespace {
using namespace planet;
using namespace planet::outpost;

void check(bool ok, const std::string &msg) {
  if (!ok)
    throw std::runtime_error(msg);
}
double len(Axis a) { return std::sqrt(inner(a, a)); }

struct TempDir : test_temp::ScopedDir {
  TempDir() : ScopedDir("outpost-s2") {}
};

void testOrbitCamera() {
  auto flat = [](Axis) { return 42.5; };
  OrbitCamera cam;
  Axis site = normalized({0.42, 0.71, 0.56});
  // 1. Orbital altitude (~1,200 km) down to 2 m surface inspection.
  cam.focusOn(site, 42.5, 1.2e6, 0.4, 0.75, true);
  FlightFrame ff;
  cam.step(0., flat, ff);
  check(ff.altitude > 6.e5 && std::isfinite(ff.altitude),
        "orbit camera should reach orbital altitude");
  // Zoom continuously down to 2 m minimum distance.
  for (int i = 0; i < 120; ++i)
    cam.zoom(1.0);
  for (int i = 0; i < 120; ++i)
    cam.step(0.05, flat, ff);
  check(std::abs(cam.distance - OrbitCamera::minDistanceM) < 0.05,
        "orbit camera must clamp smoothly to 2 m surface inspection");
  check(ff.altitude >= 42.5 + 0.74, "orbit camera must not clip below terrain");

  // 2. Geodesic pan across the north pole preserves orthonormal tangent basis.
  Axis nearPole = normalized({0.001, 0.0, 0.9999995});
  cam.focusOn(nearPole, 42.5, 80., 0.0, 0.55, true);
  for (int i = 0; i < 40; ++i)
    cam.pan(150., 25., flat);
  cam.step(0.016, flat, ff);
  check(std::abs(len(cam.targetDir) - 1.) < 1e-12 &&
            std::abs(inner(cam.targetDir, cam.tangentForward)) < 1e-12 &&
            std::isfinite(ff.radial.x) && std::isfinite(ff.heading.x),
        "polar geodesic pan must keep orthonormal spherical frame");

  // 3. Seamless entry from FlightFrame.
  OrbitCamera entered;
  entered.enterFrom(ff, flat);
  check(entered.active && entered.distance >= OrbitCamera::minDistanceM &&
            std::isfinite(entered.yaw) && std::isfinite(entered.pitch),
        "enterFrom(FlightFrame) must initialize valid orbit state");
}

void testGizmoRaycastAndDrag() {
  Pose base{32.4, -118.2, 0.0, 25.0, 1.0};
  Frame f = frame(base);
  auto slopedGround = [&](Axis d) {
    auto xy = coordinates(f, d);
    return 120.0 + 0.30 * xy.forward - 0.15 * xy.right;
  };
  Axis origin = f.up * (double(radius) + slopedGround(f.up));
  Axis eye = origin + f.right * 18. - f.forward * 22. + f.up * 14.;
  GizmoFrame g = makeGizmoFrame(base, false, slopedGround, eye, 4.0);
  check(g.scale >= 4.0, "gizmo scale respects minScale");

  // Hit-test Right, Forward, Up, TangentPlane in Translate mode.
  auto hitTarget = [&](Axis pt, GizmoMode mode) {
    return hitTestGizmo(eye, normalized(pt - eye), g, mode);
  };
  check(hitTarget(g.origin + g.right * (0.70 * g.scale), GizmoMode::Translate) ==
            GizmoAxis::Right,
        "raycast hit Right gizmo arrow");
  check(hitTarget(g.origin + g.forward * (0.70 * g.scale), GizmoMode::Translate) ==
            GizmoAxis::Forward,
        "raycast hit Forward gizmo arrow");
  check(hitTarget(g.origin + g.radialUp * (0.70 * g.scale), GizmoMode::Translate) ==
            GizmoAxis::Up,
        "raycast hit Up gizmo arrow");
  check(hitTarget(g.origin + (g.right * 0.40 + g.forward * 0.40) * g.scale,
                  GizmoMode::Translate) == GizmoAxis::TangentPlane,
        "raycast hit TangentPlane gizmo handle");
  check(hitTarget(g.origin + g.right * (1.05 * g.scale), GizmoMode::Rotate) ==
            GizmoAxis::YawRing,
        "raycast hit YawRing in Rotate mode");
  check(hitTestGizmo(eye, normalized(f.up), g, GizmoMode::Translate) ==
            GizmoAxis::None,
        "ray away from gizmo returns None");

  // Dragging Forward by +12.5 m translates cleanly along local forward geodesic.
  Axis startPt = g.origin + g.forward * (0.65 * g.scale);
  auto dragFwd = beginGizmoDrag(GizmoAxis::Forward, "hab-1", base, g, eye,
                                normalized(startPt - eye));
  Axis movedPt = startPt + f.forward * 12.5;
  Pose afterFwd = evaluateGizmoDrag(dragFwd, eye, normalized(movedPt - eye),
                                    slopedGround);
  auto deltaFwd = coordinates(f, frame(afterFwd).up);
  check(std::abs(deltaFwd.forward - 12.5) < 1e-3 &&
            std::abs(deltaFwd.right) < 1e-3,
        "Forward gizmo drag geodesic accuracy");

  // Dragging Up by +3.75 m updates altitudeOffset cleanly.
  Axis startUp = g.origin + g.radialUp * (0.65 * g.scale);
  auto dragUp = beginGizmoDrag(GizmoAxis::Up, "hab-1", base, g, eye,
                               normalized(startUp - eye));
  Axis movedUp = startUp + f.up * 3.75;
  Pose afterUp =
      evaluateGizmoDrag(dragUp, eye, normalized(movedUp - eye), slopedGround);
  check(std::abs(afterUp.altitudeOffset - 3.75) < 1e-3,
        "Up gizmo drag altitudeOffset accuracy");

  // Dragging YawRing by +45 degrees rotates heading around local spherical up.
  Axis startRing = g.origin + f.forward * (1.05 * g.scale);
  auto dragYaw = beginGizmoDrag(GizmoAxis::YawRing, "hab-1", base, g, eye,
                                normalized(startRing - eye));
  double rad45 = 45. * (pi / 180.);
  Axis endRing = g.origin + (f.forward * std::cos(rad45) +
                             f.right * std::sin(rad45)) *
                                (1.05 * g.scale);
  Pose afterYaw =
      evaluateGizmoDrag(dragYaw, eye, normalized(endRing - eye), slopedGround);
  check(std::abs(std::remainder(afterYaw.headingDeg - (base.headingDeg + 45.),
                                360.)) < 1e-2,
        "YawRing gizmo drag rotation accuracy");

  // Normal snapping on sloped terrain: plumb vs terrain normal.
  Structure st{"slope-hab", "outpost/hab", base, {5.5, 4.2, .35}, false};
  SurfacePose plumbPose = resolveStructurePose(st, slopedGround);
  check(len(plumbPose.normal - f.up) < 1e-12,
        "snapNormal=false keeps radial spherical up");
  st.snapNormal = true;
  SurfacePose snappedPose = resolveStructurePose(st, slopedGround);
  double radialFactor = (double(radius) + 120.0) / double(radius);
  Axis expectedNormal = normalized(f.up - f.forward * (0.30 / radialFactor) +
                                   f.right * (0.15 / radialFactor));
  check(len(snappedPose.normal - expectedNormal) < 1e-7 &&
            std::abs(inner(snappedPose.normal, snappedPose.forward)) < 1e-12 &&
            len(wedge(snappedPose.forward, snappedPose.normal) -
                snappedPose.right) < 1e-12,
        "snapNormal=true aligns cleanly to sloped terrain normal");
}

void testGenesisMoveAndRegrowth(const char *relief) {
  massif::load(relief);
  watershed::Terrain survey;
  survey.bake();
  Geography geo(survey, 0);
  EcosystemQuery eco(geo);

  // Pick a real monsoon jungle site with dense native trees/rocks.
  Axis jOrigin = normalized(axis(jungleRegion()));
  Axis jEast = normalized(wedge({0., 0., 1.}, jOrigin));
  Axis jNorth = wedge(jOrigin, jEast);
  Axis center = normalized(jOrigin * double(radius) + jEast * 260. + jNorth * 4800.);
  Frame cf = frame(location(center));
  Axis siteA = offset(cf, 0., -18.);
  Axis siteB = offset(cf, 0., 18.);

  double nativeA = geo.surfaceHeight(siteA);
  double nativeB = geo.surfaceHeight(siteB);
  auto baselineA = eco.obstaclesNear(siteA, 9.);
  auto baselineB = eco.obstaclesNear(siteB, 9.);

  Manifest m;
  m.version = 2;
  m.seed = world.seed.masterSeed;
  m.worldLock = seed_io::encode(world.seed);
  Editor editor(m, [&](const Manifest &diff, std::string &err) {
    return geo.setOutposts(diff, err);
  });

  std::string err;
  Pose poseA = location(siteA);
  poseA.altitudeOffset = 2.25;
  Pose poseB = location(siteB);
  poseB.altitudeOffset = 1.75;

  Stamp pad{"pad-1", StampKind::FlattenPad, poseA, {12., 10., .45}, 0., 0.};
  Structure hab{"hab-1", "outpost/hab", poseA, {5.5, 4.2, .35}, false};
  check(editor.place(pad, err) && editor.place(hab, err),
        "place pad and structure at Site A: " + err);
  check(geo.outpostEcology(siteA).cleared && !geo.outpostEcology(siteB).cleared,
        "Site A cleared and Site B untouched before move");
  check(std::abs(geo.surfaceHeight(siteA) - (nativeA + 2.25)) < 1e-4,
        "Site A flattened pad elevation");
  // Perimeter shoulder (r = 1.20) is NOT cleared and enriches moisture/scree so
  // undergrowth hugs the pad edge cleanly on the graded shoulder.
  Axis shoulderA = offset(frame(poseA), 12. * 1.20, 0.);
  auto shEco = geo.outpostEcology(shoulderA);
  check(!shEco.cleared && shEco.scree > 0. && shEco.drainage > 0.,
        "shoulder perimeter remains growable for natural undergrowth");

  // All obstacles inside core footprint at Site A must clear cleanly.
  auto clearedA = eco.obstaclesNear(siteA, 4.);
  for (const auto &o : clearedA) {
    check(!geo.outpostEcology(normalized(o.position)).cleared,
          "no Genesis obstacle may remain inside cleared pad core");
  }

  // Test duplicate, snapNormal toggle, and coalesced drag undo.
  check(editor.setSnapNormal("hab-1", true, err), "setSnapNormal on structure");
  check(editor.manifest().structures[0].snapNormal, "snapNormal persisted");
  check(editor.duplicate("hab-1", "hab-2", 14., err), "duplicate structure");
  check(editor.manifest().structures.size() == 2, "duplicate added record");
  check(editor.remove("hab-2", err), "remove duplicate");

  // Live move from Site A to Site B using coalesced drag steps.
  size_t changesBeforeMove = geo.outpostChanges().history.size();
  Pose midPose = location(offset(cf, 0., 0.));
  midPose.altitudeOffset = 1.75;
  check(editor.setPose("pad-1", midPose, err, false), "drag pad step 1");
  check(editor.setPose("pad-1", poseB, err, true), "drag pad step 2 coalesced");
  check(editor.move("hab-1", poseB.latitudeDeg, poseB.longitudeDeg,
                    poseB.altitudeOffset, err),
        "move structure to Site B");
  check(geo.outpostChanges().history.size() >= changesBeforeMove + 2,
        "move recorded both old and new footprint invalidation caps");
  check(!geo.outpostEcology(siteA).cleared && geo.outpostEcology(siteB).cleared,
        "Site A vacated and Site B cleared after move");
  check(std::abs(geo.surfaceHeight(siteA) - nativeA) < 1e-4 &&
            std::abs(geo.surfaceHeight(siteB) - (nativeB + 1.75)) < 1e-4,
        "Site A restored to native terrain and Site B graded");

  // Deterministic regrowth at vacated Site A!
  auto regrownA = eco.obstaclesNear(siteA, 9.);
  check(regrownA.size() == baselineA.size(),
        "vacated Site A deterministically regrew native Genesis obstacles");
  (void)baselineB;

  // Test coalesced undo: undoing hab-1 move + 1 single undo for pad-1 drag restores Site A!
  check(editor.undo(err) && editor.undo(err), "undo coalesced move");
  check(geo.outpostEcology(siteA).cleared && !geo.outpostEcology(siteB).cleared,
        "single coalesced undo restored Site A");

  // Environmental weathering variation across arid desert vs humid jungle.
  Axis desertDir = normalized(axis(desertRegion()));
  Axis jungleDir = normalized(axis(jungleRegion()));
  auto dProv = geo.sample(desertDir.render());
  auto jProv = geo.sample(jungleDir.render());
  const auto &wm = geo.terrain.windMain;
  const auto &wc = geo.terrain.windCross;
  auto dWear = computeStructureWeathering(desertDir, dProv.wet, dProv.dry,
                                          V3{wm.x, wm.y, wm.z},
                                          V3{wc.x, wc.y, wc.z});
  auto jWear = computeStructureWeathering(jungleDir, jProv.wet, jProv.dry,
                                          V3{wm.x, wm.y, wm.z},
                                          V3{wc.x, wc.y, wc.z});
  check(dWear.sandDepthM > 0.50f && jWear.sandDepthM < 0.05f,
        "desert outpost gathers windward sand while jungle does not");
  check(jWear.mossFactor > 0.50f && dWear.mossFactor < 0.05f,
        "humid jungle outpost grows moss while arid desert does not");

  // Face-level weathering: windward vs leeward sand banking, lower masonry moss,
  // and vertical rain runoff streaks below overhanging eaves.
  Axis desertWindwardNormal = dWear.windDir * -1.;
  Axis desertLeewardNormal = dWear.windDir;
  auto dWindBase = evaluateFaceWeathering(dWear, desertWindwardNormal, desertDir,
                                          0.22f, 3.0f, 0.30f);
  auto dLeeBase = evaluateFaceWeathering(dWear, desertLeewardNormal, desertDir,
                                         0.22f, 3.0f, 0.30f);
  auto dWindHigh = evaluateFaceWeathering(dWear, desertWindwardNormal, desertDir,
                                          2.60f, 1.0f, 0.30f);
  check(dWindBase.sandBank > 0.65f && dWindBase.sandBank > dLeeBase.sandBank &&
            dWindHigh.sandBank < 0.05f,
        "desert windward base banks sand higher than leeward or upper walls");

  Axis jSide = normalized(wedge({0., 0., 1.}, jungleDir));
  auto jLower = evaluateFaceWeathering(jWear, jSide, jungleDir, 0.30f, 0.40f, 0.35f);
  auto jUpper = evaluateFaceWeathering(jWear, jSide, jungleDir, 3.10f, 0.40f, 0.10f);
  auto jDeepDrop = evaluateFaceWeathering(jWear, jSide, jungleDir, 0.30f, 3.20f, 0.35f);
  check(jLower.moss > 0.50f && jLower.moss > jUpper.moss &&
            jLower.moss > dWindBase.moss * 5.f,
        "humid jungle lower masonry grows substantially more moss than upper wall or desert");
  check(jLower.runoffStreak > 0.30f && jLower.runoffStreak > jDeepDrop.runoffStreak,
        "vertical rain runoff streaks peak beneath overhanging eaves and decay downward");

  // JSON manifest save/load round-trip with Stage 2 snapNormal field.
  TempDir tmp;
  auto outPath = tmp.path / "stage2-layout.json";
  auto repeatPath = tmp.path / "stage2-repeat.json";
  Manifest round = editor.manifest();
  // Add a second structure with snapNormal=false and a ramp + trench to cover all kinds.
  Stamp ramp{"ramp-1", StampKind::GradeRamp, poseB, {18., 4., .5}, 0.08, 0.};
  Stamp trench{"trench-1", StampKind::CarveTrench, poseB, {14., 3.5, .45}, 0., 3.5};
  Structure tower{"tower-1", "outpost/tower", poseB, {3.5, 3.5, .35}, false};
  round.stamps.push_back(ramp);
  round.stamps.push_back(trench);
  round.structures.push_back(tower);
  check(save(outPath, round, err), "save stage2 manifest: " + err);
  Manifest loaded;
  check(load(outPath, loaded, err) && loaded == round,
        "load stage2 manifest exact round-trip: " + err);
  check(save(repeatPath, loaded, err), "repeat save stage2 manifest: " + err);
  auto slurp = [](const std::filesystem::path &p) {
    std::ifstream in(p, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in),
                       std::istreambuf_iterator<char>());
  };
  std::string bytesA = slurp(outPath), bytesB = slurp(repeatPath);
  check(bytesA == bytesB, "canonical stage2 manifest JSON must be byte-stable");
  check(bytesA.find("\"snapNormal\": true") != std::string::npos,
        "snapNormal=true serialized cleanly");
}
} // namespace

int main(int argc, char **argv) {
  try {
    check(argc == 2, "missing relief.pgm fixture path");
    testOrbitCamera();
    testGizmoRaycastAndDrag();
    testGenesisMoveAndRegrowth(argv[1]);
    std::cout << "outpost_editor_s2_test: ALL PASSED\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "outpost_editor_s2_test FAILED: " << e.what() << '\n';
    return 1;
  }
}
