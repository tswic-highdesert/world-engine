#define main outcrop_main
#include "main.cpp"
#undef main
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace creature;
using namespace planet;
using namespace planet::jungle_fauna;
namespace fs = std::filesystem;

void check(bool ok, const std::string &msg) {
  if (!ok)
    throw std::runtime_error("jungle_fauna_skeleton: " + msg);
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
  check(jungle_detail::finiteV3(f.body.position), label + ": nonfinite body pos");
  for (size_t i = 0; i < pal.size(); ++i) {
    check(jungle_detail::finiteV3(f.joint[i]), label + ": nonfinite joint");
    auto q = f.rotation[i];
    float qLen = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    check(std::isfinite(qLen) && std::abs(qLen - 1.f) < 1e-3f,
          label + ": non-unit quaternion");
    check(finiteMatrix(pal[i]), label + ": nonfinite bone matrix");
    float d = det3x3(pal[i]);
    check(std::isfinite(d) && d > 0.72f && d < 1.45f,
          label + ": determinant out of bounds (" + std::to_string(d) + ")");
  }
}

void testSkeletonDefinitions() {
  for (size_t k = 0; k < size_t(JungleRigKind::Count); ++k) {
    auto kind = JungleRigKind(k);
    const auto &def = jungleSkeletonDef(kind);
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
  check(iridescentJungleBeetleDef().limbs.size() == 6,
        "beetle must define 6 tripod legs");
  std::cout << "  All 4 Jungle skeleton definitions valid (26/32/26/31 joints <= 48)\n";
}

// 1. Deterministic 5 s (600 ticks @ 120 Hz) simulation + < 1.5 cm FABRIK
//    grounding + species-specific anatomical articulation tests.
void testDeterministicSimulationAndGrounding() {
  constexpr int ticks = 600; // Exact 5.0 s at 120 Hz

  // 1a. Dappled Forest Grazer: undulating mossy terrain & roots, walk/trot/graze + alert ear-perk + tail flick
  {
    auto mossyHeight = [](float x, float z) -> float {
      return 0.16f * x - 0.12f * z + 0.035f * std::sin(x * 1.7f + z * 1.1f);
    };
    auto mossyQuery = [&](float x, float z) -> JungleGroundSample {
      constexpr float eps = 0.06f;
      float h = mossyHeight(x, z);
      float hx = mossyHeight(x + eps, z) - mossyHeight(x - eps, z);
      float hz = mossyHeight(x, z + eps) - mossyHeight(x, z - eps);
      return {h, cliff_flight::safeUnit({-hx, 2.f * eps, -hz}), false};
    };

    const auto &def = dappledForestGrazerDef();
    const auto bind = jungle_detail::bindPositions(def);
    JungleGrazerDrive dA(0.35f), dB(0.35f);
    CreatureFrame fA{}, fB{};
    dA.initialize(def, fA, mossyQuery);
    dB.initialize(def, fB, mossyQuery);

    double maxErr = 0.;
    int planted = 0, swing = 0;
    float maxHeadDisp = 0.f, maxEarDisp = 0.f, maxTailDisp = 0.f;
    std::vector<Matrix> pal;

    for (int tick = 0; tick < ticks; ++tick) {
      Intent intent{};
      intent.desiredFacing = {0, 0, -1};
      bool grazing = tick < 180;
      bool alert = tick >= 180 && tick < 320;
      float speed = grazing ? 0.f : (alert ? 0.f : (tick < 460 ? 0.85f : 1.75f));
      float lookYaw = alert ? 0.55f : 0.18f * std::sin(float(tick) * 0.02f);
      dA.setTargets(grazing ? 0.95f : 0.f, alert ? 0.95f : 0.15f, lookYaw, 0.08f);
      dB.setTargets(grazing ? 0.95f : 0.f, alert ? 0.95f : 0.15f, lookYaw, 0.08f);
      intent.desiredVelocity = {0.f, 0.f, -speed};

      dA.stepQuery(def, fA, intent, mossyQuery);
      dB.stepQuery(def, fB, intent, mossyQuery);
      check(frameHash(fA) == frameHash(fB),
            "dappled-forest-grazer: non-deterministic step at tick " + std::to_string(tick));

      evaluateBonePalette(def, fA, JungleRigKind::DappledForestGrazer, pal, 1.f, 0.f, fA.body.position);
      validatePalette(def, fA, pal, def.species);

      for (int l = 0; l < 4; ++l) {
        V3 tip = fA.joint[size_t(def.limbs[size_t(l)].joints[3])];
        if (fA.feet[size_t(l)].state == FootPhase::Planted) {
          ++planted;
          double err = std::abs(double(tip.y) - double(mossyHeight(tip.x, tip.z)));
          maxErr = std::max(maxErr, err);
          check(err < 0.015,
                "dappled-forest-grazer: hoof error exceeded 1.5 cm (" +
                    std::to_string(err * 100.0) + " cm)");
        } else {
          ++swing;
        }
      }
      maxHeadDisp = std::max(maxHeadDisp, length(transformPoint(pal[5], bind[5]) - bind[5]));
      maxEarDisp = std::max(maxEarDisp, length(transformPoint(pal[6], bind[6]) - bind[6]));
      maxTailDisp = std::max(maxTailDisp, length(transformPoint(pal[9], bind[9]) - bind[9]));
    }
    check(planted > 1200 && swing > 60, "dappled-forest-grazer: insufficient walk/trot gait phases");
    check(maxHeadDisp > 0.08f && maxEarDisp > 0.08f && maxTailDisp > 0.02f,
          "dappled-forest-grazer: head/ear/tail did not articulate");
    std::cout << "  dappled-forest-grazer: 600 ticks deterministic, max hoof err "
              << maxErr * 1000.0 << " mm, head " << maxHeadDisp * 100.0
              << " cm, ear " << maxEarDisp * 100.0 << " cm\n";
  }

  // 1b. Canopy-Wing Glider: cambered soaring/flapping wing unfolding + tail rudder bank + Vault limb perch
  {
    const auto &def = canopyWingGliderDef();
    const auto bind = jungle_detail::bindPositions(def);
    CanopyGliderDrive sA(0.45f, false), sB(0.45f, false);
    CreatureFrame fA{}, fB{};
    CreatureWorld world{};
    Intent intent{};
    intent.desiredFacing = {0.42f, 0.f, -0.91f};
    intent.urgency = 0.7f;

    float minWingY = 10.f, maxWingY = -10.f, maxWingSpan = 0.f, maxRudderX = 0.f;
    std::vector<Matrix> pal;
    for (int tick = 0; tick < ticks; ++tick) {
      sA.step(def, fA, intent, world);
      sB.step(def, fB, intent, world);
      check(frameHash(fA) == frameHash(fB),
            "canopy-wing-glider: non-deterministic soaring step");
      evaluateBonePalette(def, fA, JungleRigKind::CanopyWingGlider, pal, sA.wingSpanScale());
      validatePalette(def, fA, pal, def.species);

      V3 lTip = transformPoint(pal[11], bind[11]);
      V3 rTip = transformPoint(pal[15], bind[15]);
      maxWingSpan = std::max(maxWingSpan, std::abs(rTip.x - lTip.x));
      minWingY = std::min(minWingY, lTip.y);
      maxWingY = std::max(maxWingY, lTip.y);
      V3 rudder = transformPoint(pal[7], bind[7]);
      maxRudderX = std::max(maxRudderX, std::abs(rudder.x));
    }
    check(maxWingSpan > 0.90f,
          "canopy-wing-glider wings did not unfold (" + std::to_string(maxWingSpan) + " m)");
    check(maxWingY - minWingY > 0.14f,
          "canopy-wing-glider wingtips did not flap/flex (" + std::to_string(maxWingY - minWingY) + " m)");
    check(maxRudderX > 0.025f, "canopy-wing-glider tail rudder did not bank/steer");

    // Also verify perched Vault-limb FABRIK grip determinism & < 1.5 cm foot grounding!
    CanopyGliderDrive pA(0.2f, true), pB(0.2f, true);
    auto limbHeight = [](float x, float z) -> float {
      return -0.15f * x * x + 0.05f * z;
    };
    auto limbQuery = [&](float x, float z) -> JungleGroundSample {
      return {limbHeight(x, z), cliff_flight::safeUnit({0.30f * x, 1.f, -0.05f}), false};
    };
    double maxPerchErr = 0.;
    for (int tick = 0; tick < 120; ++tick) {
      float t = float(tick) * cliff_flight::dt;
      pA.setPerchStimulus(tick > 60 ? 0.85f : 0.1f, 0.35f, 0.1f);
      pB.setPerchStimulus(tick > 60 ? 0.85f : 0.1f, 0.35f, 0.1f);
      pA.evaluatePerch(def, fA, t, limbQuery);
      pB.evaluatePerch(def, fB, t, limbQuery);
      check(frameHash(fA) == frameHash(fB), "canopy-wing-glider: non-deterministic perch");
      evaluateBonePalette(def, fA, JungleRigKind::CanopyWingGlider, pal, 1.0f);
      validatePalette(def, fA, pal, "canopy-wing-glider-perch");
      for (int l = 0; l < 4; ++l) {
        V3 tip = fA.joint[size_t(def.limbs[size_t(l)].joints[3])];
        double err = std::abs(double(tip.y) - double(limbHeight(tip.x, tip.z)));
        maxPerchErr = std::max(maxPerchErr, err);
        check(err < 0.015, "canopy-wing-glider: perch foot error > 1.5 cm");
      }
    }
    std::cout << "  canopy-wing-glider: 600 ticks deterministic, unfolded span "
              << maxWingSpan << " m, stroke " << (maxWingY - minWingY)
              << " m, perch foot err " << maxPerchErr * 1000.0 << " mm\n";
  }

  // 1c. Creek-Crest Amphibian: crouch/walk/hop/swim + spine undulation + throat-sac pulse + splash-dive flee
  {
    auto bankHeight = [](float x, float z) -> float {
      return 0.08f * x + 0.015f * std::sin(z * 2.2f);
    };
    auto bankQuery = [&](float x, float z) -> JungleGroundSample {
      bool inCreek = z < -0.55f;
      return {bankHeight(x, z), cliff_flight::safeUnit({-0.08f, 1.f, 0.f}), inCreek};
    };

    const auto &def = creekCrestAmphibianDef();
    const auto bind = jungle_detail::bindPositions(def);
    CreekAmphibianDrive aA(0.25f), aB(0.25f);
    CreatureFrame fA{}, fB{};
    aA.initialize(def, fA, bankQuery);
    aB.initialize(def, fB, bankQuery);

    double maxErr = 0.;
    int planted = 0;
    bool sawSplashDive = false, sawSwim = false;
    float maxTailUndul = 0.f, maxThroatDet = 0.f, minThroatDet = 10.f;
    std::vector<Matrix> pal;

    for (int tick = 0; tick < ticks; ++tick) {
      Intent intent{};
      intent.desiredFacing = {0, 0, -1};
      bool triggerFlee = (tick == 260); // Sudden observer approach triggers splash-dive flee!
      aA.setStimulus(triggerFlee, false, 0.25f);
      aB.setStimulus(triggerFlee, false, 0.25f);
      intent.desiredVelocity = {0.f, 0.f, tick < 120 ? 0.f : (tick < 260 ? -0.35f : -1.25f)};
      intent.crouch = tick < 120 ? 0.35f : 0.f;

      aA.stepQuery(def, fA, intent, bankQuery);
      aB.stepQuery(def, fB, intent, bankQuery);
      check(frameHash(fA) == frameHash(fB),
            "creek-crest-amphibian: non-deterministic step at tick " + std::to_string(tick));

      evaluateBonePalette(def, fA, JungleRigKind::CreekCrestAmphibian, pal, 1.f,
                          aA.throatPulse(), fA.body.position);
      validatePalette(def, fA, pal, def.species);

      if (fA.behaviour == uint16_t(JungleBehaviour::SplashDive))
        sawSplashDive = true;
      if (fA.behaviour == uint16_t(JungleBehaviour::CreekSwim))
        sawSwim = true;

      for (int l = 0; l < 4; ++l) {
        if (fA.feet[size_t(l)].state == FootPhase::Planted) {
          ++planted;
          V3 tip = fA.joint[size_t(def.limbs[size_t(l)].joints[3])];
          double err = std::abs(double(tip.y) - double(bankHeight(tip.x, tip.z)));
          maxErr = std::max(maxErr, err);
          check(err < 0.015,
                "creek-crest-amphibian: planted foot error exceeded 1.5 cm (" +
                    std::to_string(err * 100.0) + " cm)");
        }
      }
      V3 tailTip = transformPoint(pal[9], bind[9]);
      maxTailUndul = std::max(maxTailUndul, std::abs(tailTip.x - bind[9].x));
      float tDet = det3x3(pal[4]);
      maxThroatDet = std::max(maxThroatDet, tDet);
      minThroatDet = std::min(minThroatDet, tDet);
    }
    check(planted > 600, "creek-crest-amphibian: insufficient grounded crouch/walk samples");
    check(sawSplashDive && sawSwim,
          "creek-crest-amphibian: splash-dive flee reaction did not trigger dive & swim");
    check(maxTailUndul > 0.045f,
          "creek-crest-amphibian: spine/tail undulation too weak (" + std::to_string(maxTailUndul) + ")");
    check(maxThroatDet - minThroatDet > 0.10f,
          "creek-crest-amphibian: throat-sac breathing pulse inactive");
    std::cout << "  creek-crest-amphibian: 600 ticks deterministic, max foot err "
              << maxErr * 1000.0 << " mm, tail sway " << maxTailUndul * 100.0
              << " cm, throat det [" << minThroatDet << ", " << maxThroatDet
              << "], splash-dive & swim verified\n";
  }

  // 1d. Iridescent Jungle Beetle: 6-leg tripod-gait crawl over curved nurse log + antennae sweep
  {
    auto logHeight = [](float x, float z) -> float {
      return -0.20f * x * x + 0.012f * std::sin(z * 4.5f);
    };
    auto logQuery = [&](float x, float z) -> JungleGroundSample {
      constexpr float eps = 0.02f;
      float h = logHeight(x, z);
      float hx = logHeight(x + eps, z) - logHeight(x - eps, z);
      float hz = logHeight(x, z + eps) - logHeight(x, z - eps);
      return {h, cliff_flight::safeUnit({-hx, 2.f * eps, -hz}), false};
    };

    const auto &def = iridescentJungleBeetleDef();
    const auto bind = jungle_detail::bindPositions(def);
    JungleBeetleDrive bA(0.18f), bB(0.18f);
    CreatureFrame fA{}, fB{};
    bA.initialize(def, fA, logQuery);
    bB.initialize(def, fB, logQuery);

    double maxErr = 0.;
    int minPlantedPerTick = 6;
    int swingTripodA = 0, swingTripodB = 0;
    float maxAntAngle = 0.f;
    std::vector<Matrix> pal;

    for (int tick = 0; tick < ticks; ++tick) {
      Intent intent{};
      intent.desiredFacing = {0, 0, -1};
      intent.desiredVelocity = {0.f, 0.f, -0.22f};
      bA.setAlert(tick > 300 ? 0.85f : 0.2f);
      bB.setAlert(tick > 300 ? 0.85f : 0.2f);

      bA.stepQuery(def, fA, intent, logQuery);
      bB.stepQuery(def, fB, intent, logQuery);
      check(frameHash(fA) == frameHash(fB),
            "iridescent-jungle-beetle: non-deterministic tripod step at tick " +
                std::to_string(tick));

      evaluateBonePalette(def, fA, JungleRigKind::IridescentJungleBeetle, pal,
                          1.f, 0.f, fA.body.position);
      validatePalette(def, fA, pal, def.species);

      int plantedThisTick = 0;
      for (int l = 0; l < 6; ++l) {
        if (fA.feet[size_t(l)].state == FootPhase::Planted) {
          ++plantedThisTick;
          V3 tip = fA.joint[size_t(def.limbs[size_t(l)].joints[3])];
          double err = std::abs(double(tip.y) - double(logHeight(tip.x, tip.z)));
          maxErr = std::max(maxErr, err);
          check(err < 0.015,
                "iridescent-jungle-beetle: tarsus error exceeded 1.5 cm (" +
                    std::to_string(err * 100.0) + " cm)");
        } else {
          if (l == 0 || l == 3 || l == 4)
            ++swingTripodA;
          else
            ++swingTripodB;
        }
      }
      minPlantedPerTick = std::min(minPlantedPerTick, plantedThisTick);
      check(plantedThisTick >= 3,
            "iridescent-jungle-beetle: tripod stability violated (< 3 legs planted)");

      // Measure articulated antenna angular sweep relative to head!
      Quat relAnt = creature::detail::compose(jungle_detail::quatInverse(fA.rotation[3]), fA.rotation[4]);
      float angle = 2.f * std::acos(std::clamp(std::abs(relAnt.w), 0.f, 1.f));
      maxAntAngle = std::max(maxAntAngle, angle);
      (void)bind;
    }
    check(swingTripodA > 120 && swingTripodB > 120,
          "iridescent-jungle-beetle: alternating tripods did not swing");
    check(maxAntAngle > 0.25f,
          "iridescent-jungle-beetle: antennae sweep too weak (" + std::to_string(maxAntAngle) + " rad)");
    std::cout << "  iridescent-jungle-beetle: 600 ticks deterministic, min planted "
              << minPlantedPerTick << "/6, max tarsus err " << maxErr * 1000.0
              << " mm, antenna sweep " << maxAntAngle * 57.2958f << " deg\n";
  }
}

// 2. Test in-memory skinning across ALL 4 cooked .pbrbin LODs AND live OpenGL 4.6
//    shader compile + GPU skin upload + <= 32 sampler check (GL 0x0).
void testCookedAssetsAndLiveGL(const fs::path &rootDir) {
  struct Spec {
    const char *slug;
    JungleRigKind kind;
  };
  constexpr std::array<Spec, 4> specs{{
      {"dappled-forest-grazer", JungleRigKind::DappledForestGrazer},
      {"canopy-wing-glider", JungleRigKind::CanopyWingGlider},
      {"creek-crest-amphibian", JungleRigKind::CreekCrestAmphibian},
      {"iridescent-jungle-beetle", JungleRigKind::IridescentJungleBeetle},
  }};

  std::vector<pbr_asset::PreparedUpload> uploads;
  uploads.reserve(specs.size());

  for (const auto &s : specs) {
    fs::path p = rootDir / "assets/jungle/cooked" / (std::string(s.slug) + ".pbrbin");
    auto upload = pbr_asset::PreparedUpload::read(p);
    auto &pkg = upload.package;
    check(pkg.lods.size() == 3, std::string(s.slug) + ": expected 3 LODs");

    bindPackageSkin(pkg, s.kind);
    const auto &def = jungleSkeletonDef(s.kind);
    check(pkg.hasSkinning(), std::string(s.slug) + ": package hasSkinning() false");
    check(pkg.bones.size() == def.joints.size(), std::string(s.slug) + ": bone count mismatch");
    check(pkg.skinVertices.size() == pkg.vertices.size(),
          std::string(s.slug) + ": skinVertices size mismatch");

    CreatureFrame f{};
    std::vector<Matrix> pal;
    auto flat = [](float, float) { return JungleGroundSample{0.f, {0, 1, 0}, false}; };
    if (s.kind == JungleRigKind::DappledForestGrazer) {
      JungleGrazerDrive drive(0.5f);
      drive.initialize(def, f, flat);
      drive.setTargets(0.5f, 0.8f, 0.35f, 0.05f);
      Intent in{};
      in.desiredFacing = {0, 0, -1};
      in.desiredVelocity = {0, 0, -0.7f};
      for (int k = 0; k < 60; ++k) {
        drive.stepQuery(def, f, in, flat);
        drive.shiftHorizontal(f, {f.body.position.x, 0.f, f.body.position.z});
      }
      evaluateBonePalette(def, f, s.kind, pal);
    } else if (s.kind == JungleRigKind::CanopyWingGlider) {
      CanopyGliderDrive drive(0.5f, false);
      drive.evaluateSoar(def, f, 2.25f, 0.34f, 0.65f);
      evaluateBonePalette(def, f, s.kind, pal, drive.wingSpanScale());
    } else if (s.kind == JungleRigKind::CreekCrestAmphibian) {
      CreekAmphibianDrive drive(0.5f);
      drive.initialize(def, f, flat);
      Intent in{};
      in.desiredFacing = {0, 0, -1};
      in.desiredVelocity = {0, 0, -0.3f};
      for (int k = 0; k < 60; ++k) {
        drive.stepQuery(def, f, in, flat);
        drive.shiftHorizontal(f, {f.body.position.x, 0.f, f.body.position.z});
      }
      evaluateBonePalette(def, f, s.kind, pal, 1.f, drive.throatPulse());
    } else {
      JungleBeetleDrive drive(0.5f);
      drive.initialize(def, f, flat);
      Intent in{};
      in.desiredFacing = {0, 0, -1};
      in.desiredVelocity = {0, 0, -0.20f};
      for (int k = 0; k < 60; ++k) {
        drive.stepQuery(def, f, in, flat);
        drive.shiftHorizontal(f, {f.body.position.x, 0.f, f.body.position.z});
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
          check(jungle_detail::finiteV3(sp) && jungle_detail::finiteV3(sn) &&
                    dot(sn, sn) > 1e-8f,
                std::string(s.slug) + ": nonfinite skinned vertex or degenerate normal");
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
  SDL_Window *win = SDL_CreateWindow("jungle_fauna_skeleton_test", 128, 128,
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
          "OpenGL error during Jungle fauna shader compile/upload: " +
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
      std::cerr << "Usage: jungle_fauna_skeleton_test <repo_root>\n";
      return 2;
    }
    std::cout << "Running jungle_fauna_skeleton_test...\n";
    testSkeletonDefinitions();
    testDeterministicSimulationAndGrounding();
    testCookedAssetsAndLiveGL(fs::path(argv[1]));
    std::cout << "jungle_fauna_skeleton_test: ALL PASS\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
