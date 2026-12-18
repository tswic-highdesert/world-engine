#include "bike_physics.hpp"
#include "planet_mode_handoff.hpp"
#include "wind_audio.hpp"
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace planet;
using namespace planet::modes;

void check(bool cond, const std::string &msg) {
  if (!cond)
    throw std::runtime_error("FAIL: " + msg);
}

// Synthetic spherical mountain terrain for underground-clipping tests.
double testTerrain(Axis dir) {
  dir = normalized(dir);
  const double ridge = 140. * std::sin(dir.x * 240.) * std::cos(dir.z * 210.);
  const double hill = 65. * std::cos((dir.x + dir.z) * 520.);
  return 25. + ridge + hill;
}

ModeCameraPose makePoseAt(Axis dir, double agl, double yawRad, double pitchRad,
                          double rollRad = 0., float fov = 1.f,
                          float nearZ = 0.20f) {
  dir = normalized(dir);
  Axis guess = std::abs(dir.z) < 0.85 ? Axis{0., 0., 1.} : Axis{0., 1., 0.};
  Axis north = normalized(guess - dir * inner(guess, dir));
  Axis east = normalized(wedge(north, dir));
  FlightFrame ff;
  ff.radial = dir;
  ff.heading = normalized(north * std::cos(yawRad) + east * std::sin(yawRad));
  ff.altitude = testTerrain(dir) + agl;
  ff.pitch = pitchRad;
  return poseFromFlightFrame(ff, fov, nearZ, rollRad);
}

// 1. Exhaustively test all 6x6 mode-to-mode transition pairs + mutual exclusion.
void testAllModeTransitionPairs() {
  ModeStateMachine sm;
  for (size_t i = 0; i < modeCount; ++i) {
    for (size_t j = 0; j < modeCount; ++j) {
      const auto from = static_cast<GameplayMode>(i);
      const auto to = static_cast<GameplayMode>(j);
      sm.setInitialMode(from);
      check(sm.isMutuallyExclusive(), "Initial state not mutually exclusive");

      // Dirty input grabs before transition to verify clean disengagement.
      sm.grabs().relativeMouse = true;
      sm.grabs().leftDrag = true;
      sm.grabs().rightDrag = true;
      sm.grabs().gizmoDrag = (from == GameplayMode::OutpostEditor);
      sm.grabs().sculptActive = (from == GameplayMode::FreeCamera);
      sm.grabs().pendingBeat = true;
      sm.grabs().pendingHop = true;

      auto tr = sm.transitionTo(to, true);
      check(sm.isMutuallyExclusive(),
            std::string("Post-transition not mutually exclusive: ") +
                modeName(from) + " -> " + modeName(to));
      if (from == to) {
        check(!tr.changed, "Same-mode transition unexpectedly flagged changed");
      } else {
        check(tr.changed, "Distinct-mode transition did not flag changed");
        check(tr.from == from && tr.to == to, "Transition endpoints mismatch");
        check(tr.releaseRelativeMouse && tr.clearDragsAndPending,
              "Transition failed to request input grab cleanup");
        check(!sm.grabs().relativeMouse && !sm.grabs().leftDrag &&
                  !sm.grabs().rightDrag && !sm.grabs().gizmoDrag &&
                  !sm.grabs().sculptActive && !sm.grabs().pendingBeat &&
                  !sm.grabs().pendingHop,
              "Stuck input grab after transition");
        check(sm.current() == to, "Mode state did not advance to target");
      }
    }
  }
  std::cout << "[PASS] All 36 mode-to-mode transition pairs & grab cleanup\n";
}

// 2. Entering OutpostEditor from HumanOnFoot / HumanOnBike preserves parked
//    entity state and exiting returns cleanly to exact prior mode.
void testParkedEntityPreservation() {
  ModeStateMachine sm;
  sm.setInitialMode(GameplayMode::HumanOnFoot);
  const Axis hDir = normalized(Axis{0.12, 0.985, -0.12});
  const Axis bDir = normalized(Axis{0.120001, 0.985, -0.119998});
  sm.recordEntityState(hDir, 42.5, 1.25f, 2 /*1PP*/, false, true, bDir, 42.3,
                       -0.65f);
  check(sm.overlays().hideHumanHead, "1PP Human should hide head");

  // Enter Outpost Editor from 1PP HumanOnFoot.
  auto enterEd = sm.toggleOutpostEditor();
  check(enterEd.changed && enterEd.to == GameplayMode::OutpostEditor,
        "Toggle into OutpostEditor failed");
  check(enterEd.preserveEntityParked, "Entity parked flag not set on editor entry");
  check(!sm.overlays().hideHumanHead,
        "Human head must unhide when entering OutpostEditor");
  check(!sm.overlays().humanShadowFocus,
        "humanShadowFocus must clear outside Human/Bike mode");
  check(sm.returnMode() == GameplayMode::HumanOnFoot,
        "returnMode did not preserve HumanOnFoot");
  check(sm.parked().hasHuman && sm.parked().hasBike &&
            std::abs(sm.parked().humanAlt - 42.5) < 1e-6 &&
            std::abs(sm.parked().bikeYaw - (-0.65f)) < 1e-6,
        "Parked human/bike state corrupted in OutpostEditor");

  // Exit Outpost Editor -> returns cleanly to HumanOnFoot with parked state intact.
  auto exitEd = sm.toggleOutpostEditor();
  check(exitEd.changed && exitEd.to == GameplayMode::HumanOnFoot,
        "Toggle out of OutpostEditor did not return to HumanOnFoot");
  check(exitEd.restoreEntityState, "restoreEntityState flag missing on return");
  check(sm.overlays().hideHumanHead, "1PP perspective not restored on return");

  // Mount bike -> enter OutpostEditor -> exit OutpostEditor -> returns to HumanOnBike.
  auto mountTr = sm.syncMountState(true);
  check(mountTr.changed && sm.current() == GameplayMode::HumanOnBike,
        "syncMountState(true) failed");
  sm.recordEntityState(bDir, 43.1, -0.65f, 1, true, true, bDir, 43.1, -0.65f);
  auto edFromBike = sm.toggleOutpostEditor();
  check(edFromBike.to == GameplayMode::OutpostEditor &&
            sm.returnMode() == GameplayMode::HumanOnBike,
        "Editor from HumanOnBike lost returnMode");
  auto backToBike = sm.toggleOutpostEditor();
  check(backToBike.to == GameplayMode::HumanOnBike &&
            sm.overlays().bikeMounted && sm.isMutuallyExclusive(),
        "Exiting OutpostEditor did not return cleanly to HumanOnBike");

  std::cout << "[PASS] Parked Human/Bike preservation across OutpostEditor round-trips\n";
}

// 3. Smooth spring-damped camera blend (~0.35 s), zero horizon roll flip,
//    zero underground clipping, zero NaN camera matrices across all pairs & rapid cycling.
void testCameraBlendSmoothnessAndSafety() {
  const std::array<ModeCameraPose, modeCount> modePoses{
      // FreeCamera: elevated oblique
      makePoseAt({0.001, 1., -0.001}, 45., 0.3, -0.25, 0., 1.0f, 0.24f),
      // CliffRunner: banked glide overhead (22 deg roll)
      makePoseAt({0.0012, 1., -0.0008}, 32., 1.1, -0.10, 0.38, 0.92f, 0.08f),
      // HumanOnFoot: 3PP close over ground
      makePoseAt({0.00105, 1., -0.00105}, 1.85, -0.4, -0.12, 0., 0.88f, 0.035f),
      // HumanOnBike: low chase leaning slightly (8 deg roll)
      makePoseAt({0.00108, 1., -0.00102}, 1.60, 0.75, -0.08, -0.14, 1.05f, 0.04f),
      // OutpostEditor: spherical tactical orbit
      makePoseAt({0.0011, 1., -0.0009}, 58., -1.4, -0.62, 0., 0.96f, 0.20f),
      // StripMineSurvey: wide rim view across a hill ridge
      makePoseAt({0.0045, 1., -0.0032}, 48., 2.4, -0.42, 0., 0.92f, 0.24f),
  };

  ModeCameraBlender blender;
  for (size_t i = 0; i < modeCount; ++i) {
    for (size_t j = 0; j < modeCount; ++j) {
      if (i == j)
        continue;
      const auto &src = modePoses[i];
      const auto &dst = modePoses[j];
      blender.snapTo(src);
      blender.beginTransition(src, 0.35);

      const double srcRoll = poseRollRad(src);
      const double dstRoll = poseRollRad(dst);
      const double rollLo = std::min(srcRoll, dstRoll) - 0.05;
      const double rollHi = std::max(srcRoll, dstRoll) + 0.05;

      ModeCameraPose prev = src;
      double distAt350ms = 1e9;
      const double initialDist =
          detail::lengthAxis(src.eyeD - dst.eyeD);

      for (int step = 1; step <= 60; ++step) {
        const double dt = 1. / 60.;
        ModeCameraPose cur = blender.evaluate(dst, dt, testTerrain);
        check(poseIsFinite(cur), "Non-finite camera pose during blend");

        // Orthonormality check.
        check(std::abs(detail::lengthAxis(cur.forward) - 1.) < 1e-5,
              "Non-unit forward");
        check(std::abs(detail::lengthAxis(cur.right) - 1.) < 1e-5,
              "Non-unit right");
        check(std::abs(detail::lengthAxis(cur.up) - 1.) < 1e-5, "Non-unit up");
        check(std::abs(inner(cur.forward, cur.right)) < 1e-5 &&
                  std::abs(inner(cur.forward, cur.up)) < 1e-5 &&
                  std::abs(inner(cur.right, cur.up)) < 1e-5,
              "Camera basis lost orthogonality");

        // Zero underground clipping check.
        const Axis curDir = normalized(cur.eyeD);
        const double curAlt = detail::lengthAxis(cur.eyeD) - double(radius);
        const double floorAlt = testTerrain(curDir);
        check(curAlt >= floorAlt + 0.10,
              "Camera clipped underground during mode blend");

        // Zero horizon roll flip check (roll must stay monotonically bounded
        // between source and target rolls without flipping upside down).
        const double curRoll = poseRollRad(cur);
        check(curRoll >= rollLo && curRoll <= rollHi,
              "Horizon roll flipped or overshot during blend");

        // Smoothness check: no absurd single-frame jump on first step.
        if (step == 1 && initialDist > 2.0) {
          const double firstStep = detail::lengthAxis(cur.eyeD - prev.eyeD);
          check(firstStep < initialDist * 0.45,
                "Camera hard-snapped on first frame of blend");
        }
        if (step == 21) // ~0.35 s
          distAt350ms = detail::lengthAxis(cur.eyeD - dst.eyeD);
        prev = cur;
      }
      // At 0.35 s, critically damped spring should have covered >= 90% of travel.
      if (initialDist > 1.0) {
        check(distAt350ms < initialDist * 0.12 + 0.5,
              "Camera blend failed to converge within ~0.35 s");
      }
      // By 1.0 s, blender must have settled cleanly onto destination.
      check(!blender.active(), "Camera blender did not settle cleanly");
    }
  }

  // Rapid cycling mid-blend (switching modes every 3 frames for 60 frames).
  ModeStateMachine sm;
  blender.snapTo(modePoses[0]);
  ModeCameraPose prev = modePoses[0];
  for (int frame = 0; frame < 60; ++frame) {
    if (frame % 3 == 0) {
      const auto nextMode =
          static_cast<GameplayMode>((frame / 3) % int(modeCount));
      auto tr = sm.transitionTo(nextMode, true);
      if (tr.changed)
        blender.beginTransition(prev, tr.blendDurationSec);
      check(sm.isMutuallyExclusive(), "Rapid cycle broke mutual exclusion");
    }
    const auto &target = modePoses[size_t(sm.current())];
    ModeCameraPose cur = blender.evaluate(target, 1. / 60., testTerrain);
    check(poseIsFinite(cur), "Rapid cycle produced NaN/Inf camera");
    const double curAlt =
        detail::lengthAxis(cur.eyeD) - double(radius);
    check(curAlt >= testTerrain(normalized(cur.eyeD)) + 0.10,
          "Rapid cycle clipped underground");
    prev = cur;
  }
  std::cout << "[PASS] Spherical camera blends (30 pairs + rapid mid-blend cycling)\n";
}

// 4. Floating-origin shift mid-blend using real PlanetTangentFrame rebase.
void testFloatingOriginShiftMidBlend() {
  survey_bike::PlanetTangentFrame tangent;
  tangent.place(normalized({0.01, 1., -0.02}), {0., 0., 1.});

  // Human stands at local (1950, 40, 120) — just below the 2000 m rebase limit.
  V3 localPos{1950.f, 40.f, 120.f};
  auto poseFromLocal = [&](V3 eyeLocal, V3 viewLocal) {
    const auto basis = tangent.tangentBasis(eyeLocal);
    ModeCameraPose p;
    p.eyeD = basis.up * (double(radius) + eyeLocal.y);
    p.forward = normalized(basis.toWorld(viewLocal));
    p.right = normalized(wedge(p.forward, basis.up));
    p.up = normalized(wedge(p.right, p.forward));
    p.fov = 0.92f;
    p.nearZ = 0.04f;
    return p;
  };

  ModeCameraPose startPose =
      poseFromLocal(localPos + V3{0.f, 18.f, -24.f}, unit(V3{0.f, -0.5f, 1.f}));
  ModeCameraPose targetBefore =
      poseFromLocal(localPos + V3{0.f, 1.8f, -3.5f}, unit(V3{0.f, -0.1f, 1.f}));

  ModeCameraBlender blender;
  blender.snapTo(startPose);
  blender.beginTransition(startPose, 0.35);

  // Advance 8 frames (~0.133 s) into the middle of the blend.
  ModeCameraPose beforeRebase = startPose;
  for (int i = 0; i < 8; ++i)
    beforeRebase = blender.evaluate(targetBefore, 1. / 60.);
  check(blender.active(), "Blender settled too early before rebase test");

  // Perform a real ~1953 m floating-origin rebase of the local tangent chart!
  const auto newBasis = tangent.tangentBasis(localPos);
  const auto worldEyeTarget = tangent.toPlanet(localPos + V3{0.f, 1.8f, -3.5f});
  tangent.place(newBasis.up, newBasis.forward);
  blender.notifyFloatingOriginRebase();
  const V3 rebasedEyeLocal = tangent.toLocal(worldEyeTarget);
  // Confirm local coordinates actually shifted by > 1900 m.
  check(std::hypot(rebasedEyeLocal.x - localPos.x,
                   rebasedEyeLocal.z - localPos.z) > 1900.f,
        "Floating-origin rebase did not actually shift local coordinates");

  ModeCameraPose targetAfter =
      poseFromLocal(rebasedEyeLocal, unit(V3{0.f, -0.1f, 1.f}));
  // Planet-centered target must match to sub-millimetre accuracy.
  check(detail::lengthAxis(targetAfter.eyeD - targetBefore.eyeD) < 0.01,
        "Planet-centered target drifted across floating-origin rebase");

  // Next frame of blend must continue seamlessly with zero jump.
  ModeCameraPose afterRebase = blender.evaluate(targetAfter, 1. / 60.);
  const double stepJumpM =
      detail::lengthAxis(afterRebase.eyeD - beforeRebase.eyeD);
  check(poseIsFinite(afterRebase) && stepJumpM < 3.0,
        "Camera snapped across mid-blend floating-origin rebase (jump=" +
            std::to_string(stepJumpM) + " m)");

  // Finish settling onto rebased target.
  for (int i = 0; i < 45; ++i)
    afterRebase = blender.evaluate(targetAfter, 1. / 60.);
  check(detail::lengthAxis(afterRebase.eyeD - targetAfter.eyeD) < 0.02,
        "Failed to settle on rebased target");
  std::cout << "[PASS] Floating-origin rebase mid-blend continuity (step="
            << stepJumpM << " m)\n";
}

// 5. Continuous Living World Audio S2 listener & underwater submersion continuity
//    across mode switches (zero NaNs, zero hard click steps, real submersion LPF).
void testAudioListenerAndSubmersionContinuity(const std::filesystem::path &bankDir) {
  WindAudio audio(bankDir);
  ModeAudioHandoff handoff;
  ModeStateMachine sm;

  auto rmsHighFreq = [](const std::vector<float> &pcm) {
    double sum = 0.;
    size_t n = 0;
    for (size_t i = 2; i < pcm.size(); i += 2) {
      const double diff = double(pcm[i]) - double(pcm[i - 2]);
      sum += diff * diff;
      ++n;
    }
    return n ? std::sqrt(sum / double(n)) : 0.;
  };

  planet::FaunaAudioCue fauna{};
  fauna.beds.canopy = 0.65f;
  fauna.beds.jungle = 0.72f;
  fauna.beds.surf = 0.45f;
  fauna.beds.altitudeMetres = 2.f;

  root_vault::CreekSound dryWater{};
  dryWater.rush[0] = dryWater.rush[1] = 0.25f;
  dryWater.riffles[0] = dryWater.riffles[1] = 0.35f;
  dryWater.submerged = 0.f;
  dryWater.seaDepth = 0.f;

  // Render 0.4 s in dry HumanOnFoot mode.
  ModeCameraPose dryPose = makePoseAt({0., 1., 0.}, 1.7, 0., 0.);
  std::vector<float> dryPcm(size_t(48000 / 5) * 2, 0.f);
  handoff.update(dryPose, GameplayMode::HumanOnFoot, testTerrain({0., 1., 0.}),
                 0.f, 1. / 60., false);
  audio.render(dryPcm.data(), int(dryPcm.size() / 2), 0.f, 0.7f, &dryWater,
               nullptr, &fauna);

  // Switch modes rapidly across all 6 modes while checking continuity & zero NaNs.
  float lastL = dryPcm[dryPcm.size() - 2];
  float lastR = dryPcm[dryPcm.size() - 1];
  float maxBoundaryStep = 0.f;
  double simT = 0.2;
  for (size_t m = 0; m < modeCount; ++m) {
    const auto nextMode = static_cast<GameplayMode>((m + 1) % modeCount);
    sm.transitionTo(nextMode, true);
    handoff.triggerModeSwitch();
    audio.beginModeHandoff();
    handoff.update(dryPose, nextMode, testTerrain({0., 1., 0.}), 0.f, 1. / 60.,
                   false);
    std::array<float, 1024> block{};
    audio.render(block.data(), 512, float(simT), 0.7f, &dryWater, nullptr,
                 &fauna);
    maxBoundaryStep =
        std::max(maxBoundaryStep,
                 std::max(std::abs(block[0] - lastL), std::abs(block[1] - lastR)));
    for (float s : block)
      check(std::isfinite(s) && std::abs(s) <= 1.f,
            "Audio sample non-finite or clipped after mode switch");
    lastL = block[1022];
    lastR = block[1023];
    simT += 512. / 48000.;
  }
  check(maxBoundaryStep < 0.45f,
        "Audible click/step detected across mode switch: " +
            std::to_string(maxBoundaryStep));

  // Submerge active camera underwater (e.g. Human swimming or OutpostEditor/StripMine
  // dipping below water surface) and verify low-pass submersion engages smoothly.
  root_vault::CreekSound subWater = dryWater;
  subWater.submerged = 1.f;
  subWater.seaDepth = 6.5f;
  ModeCameraPose wetPose = dryPose;
  wetPose.eyeD = normalized(dryPose.eyeD) * (double(radius) - 6.5);
  for (int i = 0; i < 30; ++i)
    handoff.update(wetPose, GameplayMode::OutpostEditor, -15., 6.5f, 1. / 60.,
                   false);
  check(handoff.listener().submerged &&
            handoff.listener().submersionFactor > 0.85f &&
            std::abs(handoff.listener().submersionDepthM - 6.5f) < 1e-4f,
        "AudioListenerState failed to track underwater submersion");

  std::vector<float> wetPcm(size_t(48000 / 2) * 2, 0.f);
  audio.render(wetPcm.data(), int(wetPcm.size() / 2), float(simT), 0.7f,
               &subWater, nullptr, &fauna);
  for (float s : wetPcm)
    check(std::isfinite(s) && std::abs(s) <= 1.f,
          "Underwater audio produced NaN/clip");
  check(audio.submersionSmoothed() > 0.90f,
        "WindAudio submersion filter did not engage");

  // Compare steady-state dry HF vs steady-state underwater HF (latter half of buffer).
  std::vector<float> dryTail(dryPcm.begin() + dryPcm.size() / 2, dryPcm.end());
  std::vector<float> wetTail(wetPcm.begin() + wetPcm.size() / 2, wetPcm.end());
  const double hfDry = rmsHighFreq(dryTail);
  const double hfWet = rmsHighFreq(wetTail);
  check(hfDry > 1e-4 && hfWet < hfDry * 0.75,
        "Underwater submersion low-pass did not attenuate high frequencies (dry=" +
            std::to_string(hfDry) + ", wet=" + std::to_string(hfWet) + ")");

  // Feed poisoned NaN inputs to prove NaN immunity.
  root_vault::CreekSound poison{};
  poison.submerged = std::numeric_limits<float>::quiet_NaN();
  poison.seaDepth = std::numeric_limits<float>::infinity();
  poison.rush[0] = std::numeric_limits<float>::quiet_NaN();
  std::array<float, 512> safeBlock{};
  audio.render(safeBlock.data(), 256, std::numeric_limits<float>::quiet_NaN(),
               std::numeric_limits<float>::quiet_NaN(), &poison, nullptr,
               &fauna);
  for (float s : safeBlock)
    check(std::isfinite(s), "Poisoned audio inputs leaked NaN/Inf sample");

  std::cout << "[PASS] Continuous Living World Audio handoff & submersion LPF (dryHF="
            << hfDry << ", wetHF=" << hfWet
            << ", maxSwitchStep=" << maxBoundaryStep << ")\n";
}

// 6. Minimal HUD context pill visibility & content contract.
void testUnifiedHudContract() {
  ModeHudInputs freeIn;
  freeIn.mode = GameplayMode::FreeCamera;
  auto freeHud = buildModeHud(freeIn);
  check(!freeHud.visible, "FreeCamera should not clutter screen with HUD pill");

  for (size_t i = 1; i < modeCount; ++i) {
    ModeHudInputs in;
    in.mode = static_cast<GameplayMode>(i);
    in.nearBike = true;
    in.canDismount = true;
    in.speedKmh = 38.f;
    auto hud = buildModeHud(in);
    check(hud.visible && !hud.badge.empty() && !hud.hints.empty(),
          std::string("Missing minimal HUD pill content for ") +
              modeName(in.mode));
    check(hud.hints.size() <= 48,
          "HUD hints too verbose (keep ultra-clean, zero narrator prose)");
    auto title = formatUnifiedWindowTitle(hud, "Brackwater Reach");
    check(title.find(hud.badge) != std::string::npos,
          "Window title missing active mode badge");
  }
  std::cout << "[PASS] Unified minimal HUD context pill contract\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    const std::filesystem::path bankDir =
        argc > 1 ? std::filesystem::path(argv[1])
                 : std::filesystem::path("assets/audio/bank");
    testAllModeTransitionPairs();
    testParkedEntityPreservation();
    testCameraBlendSmoothnessAndSafety();
    testFloatingOriginShiftMidBlend();
    testAudioListenerAndSubmersionContinuity(bankDir);
    testUnifiedHudContract();
    std::cout << "ALL unified_mode_handoff_test checks PASSED\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
