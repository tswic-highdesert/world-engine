#define main outcrop_main
#include "main.cpp"
#undef main
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace creature;
using namespace planet;
using namespace planet::woodland_fauna;
namespace fs = std::filesystem;

void check(bool ok, const std::string &msg) {
  if (!ok)
    throw std::runtime_error("woodland_fauna_skeleton: " + msg);
}

bool finiteMatrix(const Matrix &m) {
  for (float v : m.e)
    if (!std::isfinite(v))
      return false;
  return true;
}

float det3x3(const Matrix &m) {
  V3 c0{m.e[0], m.e[1], m.e[2]};
  V3 c1{m.e[4], m.e[5], m.e[6]};
  V3 c2{m.e[8], m.e[9], m.e[10]};
  return dot(c0, cross(c1, c2));
}

V3 transformPoint(const Matrix &m, V3 p) {
  return {m.e[0] * p.x + m.e[4] * p.y + m.e[8] * p.z + m.e[12],
          m.e[1] * p.x + m.e[5] * p.y + m.e[9] * p.z + m.e[13],
          m.e[2] * p.x + m.e[6] * p.y + m.e[10] * p.z + m.e[14]};
}

V3 cofactorNormal(const Matrix &m, V3 n) {
  V3 c0{m.e[0], m.e[1], m.e[2]};
  V3 c1{m.e[4], m.e[5], m.e[6]};
  V3 c2{m.e[8], m.e[9], m.e[10]};
  V3 r0 = cross(c1, c2);
  V3 r1 = cross(c2, c0);
  V3 r2 = cross(c0, c1);
  return r0 * n.x + r1 * n.y + r2 * n.z;
}

void validatePalette(const SkeletonDef &def, const CreatureFrame &f,
                     const std::vector<Matrix> &pal, const std::string &label) {
  check(f.jointCount == def.joints.size(), label + ": jointCount mismatch");
  check(f.footCount == def.limbs.size(), label + ": footCount mismatch");
  check(pal.size() == def.joints.size(), label + ": palette size mismatch");
  check(pal.size() <= size_t(maxJoints), label + ": exceeded 48-bone budget");
  check(woodland_detail::finiteV3(f.body.position), label + ": nonfinite body pos");
  for (size_t i = 0; i < pal.size(); ++i) {
    check(woodland_detail::finiteV3(f.joint[i]), label + ": nonfinite joint");
    auto q = f.rotation[i];
    float qLen = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    check(std::isfinite(qLen) && std::abs(qLen - 1.f) < 1e-3f,
          label + ": non-unit quaternion");
    check(finiteMatrix(pal[i]), label + ": nonfinite bone matrix");
    float d = det3x3(pal[i]);
    check(std::isfinite(d) && d > 0.70f && d < 1.50f,
          label + ": determinant out of bounds (" + std::to_string(d) + ")");
  }
}

void testSkeletonDefinitions() {
  for (size_t k = 0; k < size_t(WoodlandRigKind::Count); ++k) {
    auto kind = WoodlandRigKind(k);
    const auto &def = woodlandSkeletonDef(kind);
    check(!def.joints.empty() && def.joints.size() <= size_t(maxJoints),
          "invalid joint count");
    check(def.limbs.size() <= size_t(maxLimbs), "invalid limb count");
    check(def.mass > 0.f && def.bodyLength > 0.f && def.standHeight > 0.f,
          "invalid dimensions");
    check(def.hash() != 0, "zero skeleton hash");
    for (size_t i = 0; i < def.joints.size(); ++i) {
      if (i == 0)
        check(def.joints[i].parent == -1, "root parent must be -1");
      else
        check(def.joints[i].parent >= 0 && def.joints[i].parent < int(i),
              "non-topological parent order");
    }
  }
}

// 1. Deterministic 5 s (600 ticks @ 120 Hz) simulation, FABRIK foot/claw
//    grounding (< 1.5 cm), vertical/diagonal bark climbing, bird takeoff/glide,
//    beetle 6-leg tripod gait + antennae articulation, and winter pacing.
void testSlicedWarmUp() {
  int starts = 0, ticks = 0;
  auto start = [&] { ++starts; };
  auto tick = [&] { ++ticks; };

  // With no cap the whole warm-up runs in the first update.
  FaunaController whole;
  whole.advance(10., 90, start, tick);
  whole.lastTime = 10.;
  check(starts == 1 && ticks == 90 && whole.warmLeft == 0,
        "uncapped warm-up must finish in one update");
  whole.advance(10. + 2. * double(cliff_flight::dt), 90, start, tick);
  check(starts == 1 && ticks == 92, "a settled animal must step with the clock");

  // A capped animal spreads the same ticks over several updates and takes no
  // clock steps until they are done.
  starts = ticks = 0;
  FaunaController sliced;
  sliced.warmBudget = 6;
  double time = 10.;
  int updates = 0;
  do {
    sliced.advance(time, 90, start, tick);
    sliced.lastTime = time;
    time += 1. / 60.;
    ++updates;
    check(ticks == std::min(90, 6 * updates), "a capped update must run exactly its budget");
  } while (sliced.warmLeft > 0);
  check(starts == 1 && ticks == 90 && updates == 15,
        "sliced warm-up must run the same ticks as one pass");
  check(sliced.warmBudget == std::numeric_limits<int>::max(),
        "the cap must lift when the warm-up ends");

  // A time jump restarts the animal with a full warm-up.
  sliced.advance(time + 30., 40, start, tick);
  check(starts == 2 && ticks == 130 && sliced.warmLeft == 0,
        "a restart with no cap must finish at once");
}

void testDeterministicLocomotionAndGrounding() {
  constexpr int ticks = 600; // Exact 5.0 s at 120 Hz

  // Sloping autumn woodland floor (~13 deg grade + root/litter undulation).
  auto floorHeight = [](float x, float z) -> float {
    return 0.18f * x - 0.15f * z + 0.025f * std::sin(x * 1.3f + z * 0.8f);
  };
  auto floorNormal = [&](float x, float z) -> V3 {
    constexpr float eps = 0.05f;
    float hx = floorHeight(x + eps, z) - floorHeight(x - eps, z);
    float hz = floorHeight(x, z + eps) - floorHeight(x, z - eps);
    return cliff_flight::safeUnit({-hx, 2.f * eps, -hz});
  };

  // --- 1A. Crested Woodland Browser (autumn browse/stride/trot + winter slow-forage) ---
  {
    const auto &def = crestedWoodlandBrowserDef();
    const auto bind = woodland_detail::bindPositions(def);
    auto q = [&](float x, float z) -> WoodlandBrowserDrive::GroundSample {
      return {floorHeight(x, z), floorNormal(x, z)};
    };
    WoodlandBrowserDrive dA(0.3f), dB(0.3f);
    CreatureFrame fA{}, fB{};
    dA.initialize(def, fA, q);
    dB.initialize(def, fB, q);

    double maxErr = 0.;
    int planted = 0, swinging = 0;
    float maxHeadDisp = 0.f;
    bool sawBrowse = false, sawStride = false, sawWinter = false;
    std::vector<Matrix> pal;

    for (int tick = 0; tick < ticks; ++tick) {
      Intent intent{};
      intent.desiredFacing = {0, 0, -1};
      bool browsing = tick < 200;
      bool winter = tick >= 400;
      float spd = browsing ? 0.f : (winter ? 0.52f : 1.15f);
      float yaw = 0.35f * std::sin(float(tick) * 0.025f);
      dA.setTargets(browsing ? 0.92f : 0.08f, 0.1f, winter ? 0.80f : 0.f, yaw, 0.f);
      dB.setTargets(browsing ? 0.92f : 0.08f, 0.1f, winter ? 0.80f : 0.f, yaw, 0.f);
      intent.desiredVelocity = {0.f, 0.f, -spd};

      dA.stepQuery(def, fA, intent, q);
      dB.stepQuery(def, fB, intent, q);
      check(frameHash(fA) == frameHash(fB),
            "crested-woodland-browser: non-deterministic frameHash at tick " + std::to_string(tick));

      if (fA.behaviour == uint16_t(WoodlandBehaviour::ForestBrowse)) sawBrowse = true;
      if (fA.behaviour == uint16_t(WoodlandBehaviour::ForestStride)) sawStride = true;
      if (fA.behaviour == uint16_t(WoodlandBehaviour::WinterSlowForage)) sawWinter = true;

      evaluateBonePalette(def, fA, WoodlandRigKind::CrestedWoodlandBrowser, pal, 1.f, fA.body.position);
      validatePalette(def, fA, pal, def.species);

      for (int l = 0; l < 4; ++l) {
        V3 tip = fA.joint[size_t(def.limbs[size_t(l)].joints[3])];
        if (fA.feet[size_t(l)].state == FootPhase::Planted) {
          ++planted;
          double err = std::abs(double(tip.y) - double(floorHeight(tip.x, tip.z)));
          maxErr = std::max(maxErr, err);
          check(err < 0.015, "crested-woodland-browser: hoof error exceeded 1.5 cm (" +
                                 std::to_string(err * 100.0) + " cm)");
        } else {
          ++swinging;
        }
      }
      V3 headP = transformPoint(pal[5], bind[5]);
      maxHeadDisp = std::max(maxHeadDisp, length(headP - bind[5]));
    }
    check(planted > 1200 && swinging > 80,
          "crested-woodland-browser: insufficient gait samples (planted=" +
              std::to_string(planted) + ", swinging=" + std::to_string(swinging) + ")");
    check(sawBrowse && sawStride && sawWinter,
          "crested-woodland-browser: missing browse/stride/winter behaviour coverage");
    check(maxHeadDisp > 0.10f, "crested-woodland-browser: head/neck did not articulate");
    std::cout << "  crested-woodland-browser: 600 ticks deterministic, max hoof error "
              << maxErr * 1000.0 << " mm, head excursion " << maxHeadDisp * 100.0 << " cm\n";
  }

  // --- 1B. Bark-Climber Omnivore: Forest-floor bounding + Vertical & Diagonal Fluted-Trunk Climbing ---
  {
    const auto &def = barkClimberOmnivoreDef();
    const auto bind = woodland_detail::bindPositions(def);

    // First verify forest-floor bounding forage!
    auto floorQ = [&](float x, float z) -> WoodlandClimberDrive::SurfaceSample {
      return {floorHeight(x, z), floorNormal(x, z)};
    };
    WoodlandClimberDrive gA(0.4f, false), gB(0.4f, false);
    CreatureFrame fA{}, fB{};
    gA.initialize(def, fA, floorQ);
    gB.initialize(def, fB, floorQ);
    double maxFloorErr = 0.;
    float maxTailFloor = 0.f;
    std::vector<Matrix> pal;
    for (int tick = 0; tick < ticks; ++tick) {
      Intent intent{};
      intent.desiredFacing = {0, 0, -1};
      intent.desiredVelocity = {0, 0, -1.10f};
      gA.setMode(false, 0.f, 0.2f, 0.f, 0.25f, 0.f);
      gB.setMode(false, 0.f, 0.2f, 0.f, 0.25f, 0.f);
      gA.stepQuery(def, fA, intent, floorQ);
      gB.stepQuery(def, fB, intent, floorQ);
      check(frameHash(fA) == frameHash(fB), "bark-climber floor: non-deterministic frameHash");
      evaluateBonePalette(def, fA, WoodlandRigKind::BarkClimberOmnivore, pal, 1.f, fA.body.position);
      validatePalette(def, fA, pal, "bark-climber-floor");
      for (int l = 0; l < 4; ++l) {
        if (fA.feet[size_t(l)].state == FootPhase::Planted) {
          V3 tip = fA.joint[size_t(def.limbs[size_t(l)].joints[3])];
          double err = std::abs(double(tip.y) - double(floorHeight(tip.x, tip.z)));
          maxFloorErr = std::max(maxFloorErr, err);
          check(err < 0.015, "bark-climber floor: paw error exceeded 1.5 cm");
        }
      }
      V3 tailTip = transformPoint(pal[8], bind[8]);
      maxTailFloor = std::max(maxTailFloor, length(tailTip - bind[8]));
    }
    check(maxTailFloor > 0.06f, "bark-climber floor: bushy tail did not counterbalance");

    // Now verify vertical AND diagonal trunk-climbing attachment on real FlutedTrunkSurface!
    FlutedTrunkSurface trunk{};
    trunk.seed = 107u;
    trunk.leaning = false;
    trunk.withScar = true;
    trunk.treeScale = 1.14f;

    for (float diag : {0.0f, 0.28f}) {
      float cd = std::cos(diag), sd = std::sin(diag);
      float curY = 2.6f, curAz = 0.88f;
      auto center = trunk.evaluate(curY, curAz);
      V3 climbDir = cliff_flight::safeUnit(center.upTangent * cd + center.aroundTangent * sd);
      V3 climbUp = center.normal;
      V3 climbBack = climbDir * -1.f;
      V3 climbRight = cliff_flight::safeUnit(cross(climbUp, climbBack));

      auto barkQ = [&](float lx, float lz) -> WoodlandClimberDrive::SurfaceSample {
        float sampleY = std::clamp(curY - lz * cd - lx * sd, 0.4f, 8.5f);
        float sampleAz = curAz + (-lz * sd + lx * cd) / std::max(0.28f, center.radiusM);
        auto s = trunk.evaluate(sampleY, sampleAz);
        V3 rel = s.pos - center.pos;
        float localY = std::clamp(dot(rel, climbUp), -0.22f, 0.22f);
        V3 localN = cliff_flight::safeUnit(
            {dot(s.normal, climbRight), dot(s.normal, climbUp), dot(s.normal, climbBack)},
            {0, 1, 0});
        return {localY, localN};
      };

      WoodlandClimberDrive cA(0.5f, true), cB(0.5f, true);
      CreatureFrame cfA{}, cfB{};
      cA.initialize(def, cfA, barkQ);
      cB.initialize(def, cfB, barkQ);
      double maxBarkErr = 0.;
      int minGripped = 4;
      int barkSwingSamples = 0;
      float maxTailClimb = 0.f;

      for (int tick = 0; tick < ticks; ++tick) {
        Intent intent{};
        intent.desiredFacing = {0, 0, -1};
        intent.desiredVelocity = {0, 0, -0.82f};
        cA.setMode(true, diag, 0.25f, 0.f, 0.30f * std::sin(float(tick) * 0.02f), 0.1f);
        cB.setMode(true, diag, 0.25f, 0.f, 0.30f * std::sin(float(tick) * 0.02f), 0.1f);
        cA.stepQuery(def, cfA, intent, barkQ);
        cB.stepQuery(def, cfB, intent, barkQ);
        // Keep centered on trunk sample patch just like FaunaController::updateTrunkClimb
        cA.shiftHorizontal(cfA, {cfA.body.position.x, 0.f, cfA.body.position.z});
        cB.shiftHorizontal(cfB, {cfB.body.position.x, 0.f, cfB.body.position.z});
        check(frameHash(cfA) == frameHash(cfB), "bark-climber trunk: non-deterministic frameHash");

        evaluateBonePalette(def, cfA, WoodlandRigKind::BarkClimberOmnivore, pal);
        validatePalette(def, cfA, pal, "bark-climber-trunk");

        int gripped = 0;
        for (int l = 0; l < 4; ++l) {
          check(cfA.feet[size_t(l)].surface == SurfaceKind::Bark,
                "bark-climber trunk: foot surface must be Bark");
          V3 tip = cfA.joint[size_t(def.limbs[size_t(l)].joints[3])];
          if (cfA.feet[size_t(l)].state == FootPhase::Planted) {
            ++gripped;
            auto bSurf = barkQ(tip.x, tip.z);
            double err = std::abs(double(tip.y) - double(bSurf.height));
            maxBarkErr = std::max(maxBarkErr, err);
            check(err < 0.015, "bark-climber trunk: claw-to-bark error exceeded 1.5 cm (" +
                                   std::to_string(err * 100.0) + " cm)");
          } else {
            ++barkSwingSamples;
          }
        }
        minGripped = std::min(minGripped, gripped);
        V3 tailTip = transformPoint(pal[8], bind[8]);
        maxTailClimb = std::max(maxTailClimb, length(tailTip - bind[8]));
      }
      check(minGripped >= 2 && barkSwingSamples > 80,
            "bark-climber trunk: invalid climbing grip cycle");
      check(maxTailClimb > 0.05f, "bark-climber trunk: bushy tail counterbalance inactive");
      std::cout << "  bark-climber-omnivore (diag=" << diag << " rad): 600 ticks deterministic, "
                << "max bark-claw error " << maxBarkErr * 1000.0 << " mm, min gripped paws "
                << minGripped << ", floor err " << maxFloorErr * 1000.0 << " mm\n";
    }
  }

  // --- 1C. Crested Forager Bird: Ground hop/peck + Unfolded-wing takeoff/glide ---
  {
    const auto &def = crestedForagerBirdDef();
    const auto bind = woodland_detail::bindPositions(def);
    auto groundQ = [&](float x, float z) -> WoodlandForagerBirdDrive::GroundSample {
      return {floorHeight(x, z), floorNormal(x, z)};
    };

    // Ground hop/peck foraging gait!
    WoodlandForagerBirdDrive bA(0.2f, false), bB(0.2f, false);
    CreatureFrame fA{}, fB{};
    bA.initialize(def, fA, groundQ);
    bB.initialize(def, fB, groundQ);
    double maxFootErr = 0.;
    int planted = 0, hopped = 0;
    float maxTailBob = 0.f, maxHeadDip = 0.f;
    std::vector<Matrix> pal;
    for (int tick = 0; tick < ticks; ++tick) {
      Intent intent{};
      intent.desiredFacing = {0, 0, -1};
      intent.desiredVelocity = {0, 0, -0.28f};
      bA.setTargets(false, 0.15f, 0.90f, 0.f, 0.30f, 0.f);
      bB.setTargets(false, 0.15f, 0.90f, 0.f, 0.30f, 0.f);
      bA.stepQuery(def, fA, intent, groundQ);
      bB.stepQuery(def, fB, intent, groundQ);
      check(frameHash(fA) == frameHash(fB), "crested-forager-bird hop/peck: non-deterministic");
      evaluateBonePalette(def, fA, WoodlandRigKind::CrestedForagerBird, pal,
                          bA.currentWingSpanScale(), fA.body.position);
      validatePalette(def, fA, pal, "crested-forager-bird-ground");
      for (int l = 0; l < 2; ++l) {
        V3 tip = fA.joint[size_t(def.limbs[size_t(l)].joints[2])];
        if (fA.feet[size_t(l)].state == FootPhase::Planted) {
          ++planted;
          double err = std::abs(double(tip.y) - double(floorHeight(tip.x, tip.z)));
          maxFootErr = std::max(maxFootErr, err);
          check(err < 0.015, "crested-forager-bird: planted foot error exceeded 1.5 cm");
        } else {
          ++hopped;
        }
      }
      maxTailBob = std::max(maxTailBob, length(transformPoint(pal[7], bind[7]) - bind[7]));
      maxHeadDip = std::max(maxHeadDip, length(transformPoint(pal[4], bind[4]) - bind[4]));
    }
    check(planted > 600 && hopped > 80, "crested-forager-bird: insufficient hop/stand samples");
    check(maxTailBob > 0.03f && maxHeadDip > 0.05f,
          "crested-forager-bird: peck/tail-bob did not articulate");

    // Crisp unfolded-wing takeoff & glide!
    WoodlandForagerBirdDrive flyA(0.35f, false), flyB(0.35f, false);
    CreatureFrame ffA{}, ffB{};
    auto flat = [](float, float) {
      return WoodlandForagerBirdDrive::GroundSample{0.f, {0, 1, 0}};
    };
    flyA.initialize(def, ffA, flat);
    flyB.initialize(def, ffB, flat);
    float maxWingSpan = 0.f, minWingY = 10.f, maxWingY = -10.f, maxTailSpread = 0.f;
    bool sawTakeoff = false, sawGlide = false;
    for (int tick = 0; tick < ticks; ++tick) {
      Intent intent{};
      intent.desiredFacing = {0, 0, -1};
      intent.leap = true;
      flyA.setTargets(true, 0.2f, 0.f, 0.30f, 0.f, 0.f);
      flyB.setTargets(true, 0.2f, 0.f, 0.30f, 0.f, 0.f);
      flyA.stepQuery(def, ffA, intent, flat);
      flyB.stepQuery(def, ffB, intent, flat);
      check(frameHash(ffA) == frameHash(ffB), "crested-forager-bird flight: non-deterministic");
      if (ffA.behaviour == uint16_t(WoodlandBehaviour::WingTakeoff)) sawTakeoff = true;
      if (ffA.behaviour == uint16_t(WoodlandBehaviour::CanopyGlide)) sawGlide = true;
      evaluateBonePalette(def, ffA, WoodlandRigKind::CrestedForagerBird, pal,
                          flyA.currentWingSpanScale());
      validatePalette(def, ffA, pal, "crested-forager-bird-flight");
      V3 lTip = transformPoint(pal[12], bind[12]);
      V3 rTip = transformPoint(pal[16], bind[16]);
      maxWingSpan = std::max(maxWingSpan, std::abs(rTip.x - lTip.x));
      minWingY = std::min(minWingY, lTip.y);
      maxWingY = std::max(maxWingY, lTip.y);
      V3 tL = transformPoint(pal[7], bind[7]);
      V3 tR = transformPoint(pal[8], bind[8]);
      maxTailSpread = std::max(maxTailSpread, std::abs(tR.x - tL.x));
    }
    check(sawTakeoff && sawGlide, "crested-forager-bird: missing takeoff/glide states");
    check(maxWingSpan > 0.65f, "crested-forager-bird: wings did not unfold cleanly (" +
                                   std::to_string(maxWingSpan) + " m)");
    check(maxWingY - minWingY > 0.14f, "crested-forager-bird: wingtip flap stroke too small");
    check(maxTailSpread > 0.07f, "crested-forager-bird: tail fan did not spread in flight");
    std::cout << "  crested-forager-bird: 600 ticks deterministic, ground foot err "
              << maxFootErr * 1000.0 << " mm, unfolded span " << maxWingSpan
              << " m, wingtip stroke " << (maxWingY - minWingY) << " m\n";
  }

  // --- 1D. Woodland Spore Beetle: 6-leg alternating tripod gait + antennae articulation ---
  {
    const auto &def = woodlandSporeBeetleDef();
    const auto bind = woodland_detail::bindPositions(def);
    // Curved mossy nurse-log ridge surface.
    auto logHeight = [](float x, float z) -> float {
      return -0.22f * x * x + 0.08f * z + 0.008f * std::sin(z * 6.f);
    };
    auto logQ = [&](float x, float z) -> WoodlandSporeBeetleDrive::SurfaceSample {
      constexpr float eps = 0.025f;
      float h = logHeight(x, z);
      float hx = logHeight(x + eps, z) - logHeight(x - eps, z);
      float hz = logHeight(x, z + eps) - logHeight(x, z - eps);
      return {h, cliff_flight::safeUnit({-hx, 2.f * eps, -hz})};
    };

    WoodlandSporeBeetleDrive kA(0.25f), kB(0.25f);
    CreatureFrame fA{}, fB{};
    kA.initialize(def, fA, logQ);
    kB.initialize(def, fB, logQ);
    double maxTarsusErr = 0.;
    int minTripodPlanted = 6, swingCount = 0;
    float maxAntDisp = 0.f;
    std::vector<Matrix> pal;
    for (int tick = 0; tick < ticks; ++tick) {
      Intent intent{};
      intent.desiredFacing = {0, 0, -1};
      intent.desiredVelocity = {0, 0, -0.18f};
      kA.setTargets(0.f, 0.f);
      kB.setTargets(0.f, 0.f);
      kA.stepQuery(def, fA, intent, logQ);
      kB.stepQuery(def, fB, intent, logQ);
      check(frameHash(fA) == frameHash(fB), "woodland-spore-beetle: non-deterministic frameHash");
      evaluateBonePalette(def, fA, WoodlandRigKind::WoodlandSporeBeetle, pal, 1.f, fA.body.position);
      validatePalette(def, fA, pal, def.species);

      int plantedNow = 0;
      for (int l = 0; l < 6; ++l) {
        V3 tip = fA.joint[size_t(def.limbs[size_t(l)].joints[2])];
        if (fA.feet[size_t(l)].state == FootPhase::Planted) {
          ++plantedNow;
          double err = std::abs(double(tip.y) - double(logHeight(tip.x, tip.z)));
          maxTarsusErr = std::max(maxTarsusErr, err);
          check(err < 0.015, "woodland-spore-beetle: tarsal error exceeded 1.5 cm (" +
                                 std::to_string(err * 100.0) + " cm)");
        } else {
          ++swingCount;
        }
      }
      minTripodPlanted = std::min(minTripodPlanted, plantedNow);
      V3 antL = transformPoint(pal[5], bind[5]);
      maxAntDisp = std::max(maxAntDisp, length(antL - bind[5]));
    }
    check(minTripodPlanted >= 3,
          "woodland-spore-beetle: tripod support broken (< 3 legs planted)");
    check(swingCount > 400, "woodland-spore-beetle: legs did not cycle in tripod gait");
    check(maxAntDisp > 0.008f, "woodland-spore-beetle: antennae did not articulate");
    std::cout << "  woodland-spore-beetle: 600 ticks deterministic, max tarsal error "
              << maxTarsusErr * 1000.0 << " mm, min tripod legs " << minTripodPlanted
              << ", antenna excursion " << maxAntDisp * 1000.0 << " mm\n";
  }
}

// 2. Test all 4 cooked .pbrbin LODs AND live OpenGL 4.6 compile + GPU skin upload (GL 0x0).
void testCookedAssetsAndLiveGL(const fs::path &rootDir) {
  struct Spec {
    const char *slug;
    WoodlandRigKind kind;
  };
  constexpr std::array<Spec, 4> specs{{
      {"crested-woodland-browser", WoodlandRigKind::CrestedWoodlandBrowser},
      {"bark-climber-omnivore", WoodlandRigKind::BarkClimberOmnivore},
      {"crested-forager-bird", WoodlandRigKind::CrestedForagerBird},
      {"woodland-spore-beetle", WoodlandRigKind::WoodlandSporeBeetle},
  }};

  std::vector<pbr_asset::PreparedUpload> uploads;
  uploads.reserve(specs.size());

  for (const auto &s : specs) {
    fs::path p = rootDir / "assets/woodland/cooked" / (std::string(s.slug) + ".pbrbin");
    auto diskSizeBefore = fs::file_size(p);
    auto upload = pbr_asset::PreparedUpload::read(p);
    auto &pkg = upload.package;
    check(pkg.lods.size() == 3, std::string(s.slug) + ": expected 3 LODs");

    bindPackageSkin(pkg, s.kind);
    const auto &def = woodlandSkeletonDef(s.kind);
    check(pkg.hasSkinning(), std::string(s.slug) + ": package hasSkinning() false");
    check(pkg.bones.size() == def.joints.size(), std::string(s.slug) + ": bone count mismatch");
    check(pkg.skinVertices.size() == pkg.vertices.size(),
          std::string(s.slug) + ": skinVertices size mismatch");
    check(fs::file_size(p) == diskSizeBefore,
          std::string(s.slug) + ": cooked .pbrbin on disk must never be mutated");

    // Evaluate a live animated bone palette and verify every LOD!
    CreatureFrame f{};
    std::vector<Matrix> pal;
    if (s.kind == WoodlandRigKind::CrestedWoodlandBrowser) {
      WoodlandBrowserDrive d(0.4f);
      auto flat = [](float, float) { return WoodlandBrowserDrive::GroundSample{0.f, {0, 1, 0}}; };
      d.initialize(def, f, flat);
      d.setTargets(0.8f, 0.2f, 0.f, 0.25f, 0.f);
      Intent intent{}; intent.desiredFacing = {0, 0, -1}; intent.desiredVelocity = {0, 0, -0.6f};
      for (int k = 0; k < 60; ++k) {
        d.stepQuery(def, f, intent, flat);
        d.shiftHorizontal(f, {f.body.position.x, 0.f, f.body.position.z});
      }
      evaluateBonePalette(def, f, s.kind, pal);
    } else if (s.kind == WoodlandRigKind::BarkClimberOmnivore) {
      WoodlandClimberDrive d(0.4f, true);
      auto flat = [](float, float) { return WoodlandClimberDrive::SurfaceSample{0.f, {0, 1, 0}}; };
      d.initialize(def, f, flat);
      d.setMode(true, 0.25f, 0.3f, 0.f, 0.2f, 0.1f);
      Intent intent{}; intent.desiredFacing = {0, 0, -1}; intent.desiredVelocity = {0, 0, -0.8f};
      for (int k = 0; k < 60; ++k) {
        d.stepQuery(def, f, intent, flat);
        d.shiftHorizontal(f, {f.body.position.x, 0.f, f.body.position.z});
      }
      evaluateBonePalette(def, f, s.kind, pal);
    } else if (s.kind == WoodlandRigKind::CrestedForagerBird) {
      WoodlandForagerBirdDrive d(0.4f, true);
      auto flat = [](float, float) { return WoodlandForagerBirdDrive::GroundSample{0.f, {0, 1, 0}}; };
      d.initialize(def, f, flat);
      d.setTargets(true, 0.1f, 0.f, 0.25f, 0.f, 0.f);
      Intent intent{}; intent.desiredFacing = {0, 0, -1}; intent.leap = true;
      for (int k = 0; k < 60; ++k)
        d.stepQuery(def, f, intent, flat);
      evaluateBonePalette(def, f, s.kind, pal, d.currentWingSpanScale());
    } else {
      WoodlandSporeBeetleDrive d(0.4f);
      auto flat = [](float, float) { return WoodlandSporeBeetleDrive::SurfaceSample{0.f, {0, 1, 0}}; };
      d.initialize(def, f, flat);
      d.setTargets(0.f, 0.f);
      Intent intent{}; intent.desiredFacing = {0, 0, -1}; intent.desiredVelocity = {0, 0, -0.18f};
      for (int k = 0; k < 60; ++k) {
        d.stepQuery(def, f, intent, flat);
        d.shiftHorizontal(f, {f.body.position.x, 0.f, f.body.position.z});
      }
      evaluateBonePalette(def, f, s.kind, pal);
    }
    validatePalette(def, f, pal, s.slug);

    for (uint32_t lod = 0; lod < pkg.lods.size(); ++lod) {
      const auto &lr = pkg.lods[lod];
      check(lr.submeshCount > 0, std::string(s.slug) + ": empty LOD");
      size_t checkedVerts = 0;
      for (uint32_t si = 0; si < lr.submeshCount; ++si) {
        const auto &sm = pkg.submeshes[lr.firstSubmesh + si];
        for (uint32_t ii = 0; ii < sm.indexCount; ii += 7) {
          uint32_t vi = pkg.indices[sm.firstIndex + ii];
          const auto &sv = pkg.skinVertices[vi];
          const auto &v = pkg.vertices[vi];
          float wSum = sv.weights[0] + sv.weights[1] + sv.weights[2] + sv.weights[3];
          check(std::abs(wSum - 1.f) < 1e-3f, std::string(s.slug) + ": skin weight sum != 1");
          Matrix skin{};
          for (int k = 0; k < 4; ++k) {
            check(sv.joints[k] < pkg.bones.size(), std::string(s.slug) + ": joint index OOB");
            for (int e = 0; e < 16; ++e)
              skin.e[size_t(e)] += sv.weights[k] * pal[sv.joints[k]].e[size_t(e)];
          }
          V3 sp = transformPoint(skin, v.pos);
          V3 sn = cofactorNormal(skin, v.normal);
          check(woodland_detail::finiteV3(sp) && woodland_detail::finiteV3(sn) &&
                    dot(sn, sn) > 1e-8f,
                std::string(s.slug) + ": nonfinite skinned vertex or degenerate cofactor normal");
          ++checkedVerts;
        }
      }
      check(checkedVerts > 100, std::string(s.slug) + ": too few LOD vertices checked");
    }
    std::cout << "  " << s.slug << ": all 3 LODs (" << pkg.vertices.size()
              << " verts, " << pkg.bones.size() << " bones) skinned & verified\n";
    uploads.push_back(std::move(upload));
  }

  // Live OpenGL 4.6 Core shader compilation + GpuAsset skin upload + <= 32 sampler check!
  if (!SDL_Init(SDL_INIT_VIDEO)) {
    std::cout << "  Skipping live GL check (headless SDL init unavailable)\n";
    return;
  }
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS, SDL_GL_CONTEXT_FORWARD_COMPATIBLE_FLAG);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 6);
  SDL_Window *win = SDL_CreateWindow("woodland_fauna_skeleton_test", 128, 128,
                                     SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
  SDL_GLContext ctx = win ? SDL_GL_CreateContext(win) : nullptr;
  if (!ctx) {
    if (win) SDL_DestroyWindow(win);
    SDL_Quit();
    std::cout << "  Skipping live GL check (OpenGL 4.6 context unavailable)\n";
    return;
  }
  glewExperimental = GL_TRUE;
  glewInit();
  while (glGetError() != GL_NO_ERROR) {
  }

  try {
    Program mainProg(propVertexSource.c_str(), propFragmentSource.c_str());
    Program castProg(propCasterVertexSource.c_str(), propCasterFragmentSource.c_str());

    GLint activeUniforms = 0;
    glGetProgramiv(mainProg.id, GL_ACTIVE_UNIFORMS, &activeUniforms);
    int samplerCount = 0;
    for (GLint i = 0; i < activeUniforms; ++i) {
      GLsizei len = 0;
      GLint size = 0;
      GLenum type = 0;
      char name[128]{};
      glGetActiveUniform(mainProg.id, GLuint(i), sizeof(name), &len, &size, &type, name);
      if (type == GL_SAMPLER_2D || type == GL_SAMPLER_2D_ARRAY ||
          type == GL_SAMPLER_2D_SHADOW || type == GL_SAMPLER_2D_ARRAY_SHADOW ||
          type == GL_SAMPLER_3D || type == GL_SAMPLER_CUBE)
        samplerCount += size;
    }
    check(samplerCount <= 32,
          "PropRenderer exceeded 32 fragment sampler limit (" +
              std::to_string(samplerCount) + ")");

    std::vector<std::unique_ptr<pbr_asset::GpuAsset>> gpuAssets;
    for (auto &up : uploads)
      gpuAssets.push_back(std::make_unique<pbr_asset::GpuAsset>(std::move(up)));

    GLenum err = glGetError();
    check(err == GL_NO_ERROR,
          "OpenGL error during Woodland fauna shader compile/upload: " +
              std::to_string(err));
    std::cout << "  Live OpenGL 4.6 compile & GPU skin upload passed (GL 0x0, samplers="
              << samplerCount << "/32)\n";
    gpuAssets.clear();
  } catch (...) {
    SDL_GL_DestroyContext(ctx);
    SDL_DestroyWindow(win);
    SDL_Quit();
    throw;
  }
  SDL_GL_DestroyContext(ctx);
  SDL_DestroyWindow(win);
  SDL_Quit();
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2) {
      std::cerr << "Usage: woodland_fauna_skeleton_test <repo_root>\n";
      return 2;
    }
    std::cout << "Running woodland_fauna_skeleton_test...\n";
    testSkeletonDefinitions();
    testSlicedWarmUp();
    testDeterministicLocomotionAndGrounding();
    testCookedAssetsAndLiveGL(fs::path(argv[1]));
    std::cout << "woodland_fauna_skeleton_test: ALL PASS\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
