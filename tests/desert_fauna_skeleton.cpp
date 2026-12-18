#define main outcrop_main
#include "main.cpp"
#undef main
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace creature;
using namespace planet;
using namespace planet::desert_fauna;
using namespace planet::shore_tracks;
namespace fs = std::filesystem;

void check(bool ok, const std::string &msg) {
  if (!ok)
    throw std::runtime_error("desert_fauna_skeleton_test: " + msg);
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
  check(desert_detail::finiteV3(f.body.position), label + ": nonfinite body pos");
  for (size_t i = 0; i < pal.size(); ++i) {
    check(desert_detail::finiteV3(f.joint[i]), label + ": nonfinite joint");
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

void testSkeletonTopology() {
  const auto &oryx = desertSkeletonDef(DesertRigKind::DesertOryx);
  check(oryx.joints.size() >= 16 && oryx.joints.size() <= 22,
        "DesertOryx bone count must be within 16..22, got " +
            std::to_string(oryx.joints.size()));
  check(oryx.limbs.size() == 4, "DesertOryx must have 4 limbs");

  for (size_t k = 0; k < size_t(DesertRigKind::Count); ++k) {
    auto kind = DesertRigKind(k);
    const auto &def = desertSkeletonDef(kind);
    check(!def.joints.empty() && def.joints.size() <= size_t(maxJoints),
          "invalid joint count");
    check(def.limbs.size() <= size_t(maxLimbs), "invalid limb count");
    check(def.mass > 0.f && def.bodyLength > 0.f && def.standHeight > 0.f,
          "invalid physical dimensions");
    check(def.hash() != 0, "zero skeleton hash");
    for (size_t i = 0; i < def.joints.size(); ++i) {
      if (i == 0)
        check(def.joints[i].parent == -1, "root parent must be -1");
      else
        check(def.joints[i].parent >= 0 && def.joints[i].parent < int(i),
              "non-topological parent ordering");
    }
  }
  std::cout << "[PASS] Desert S2 skeleton topology (Oryx "
            << desertSkeletonDef(DesertRigKind::DesertOryx).joints.size()
            << "j/4L, Lizard "
            << desertSkeletonDef(DesertRigKind::CanyonLizard).joints.size()
            << "j/4L, Raptor "
            << desertSkeletonDef(DesertRigKind::DesertRaptor).joints.size()
            << "j/2L, Fox "
            << desertSkeletonDef(DesertRigKind::DuneFox).joints.size()
            << "j/4L, Burrower "
            << desertSkeletonDef(DesertRigKind::ArmoredDuneBurrower).joints.size()
            << "j/4L, Beetle "
            << desertSkeletonDef(DesertRigKind::CarapaceSandBeetle).joints.size()
            << "j/6L, Skimmer "
            << desertSkeletonDef(DesertRigKind::DuneStriderSkimmer).joints.size()
            << "j/4L, Reptile "
            << desertSkeletonDef(DesertRigKind::SunCrestedDesertReptile).joints.size()
            << "j/4L <= 48)\n";
}

void testDeterministicLocomotionAndBehaviours() {
  // Gently sloping wind-rippled erg dune surface (~10 deg grade + sand undulation)
  auto duneHeight = [](float x, float z) -> float {
    return 0.16f * x - 0.12f * z + 0.03f * std::sin(x * 1.1f + z * 0.9f);
  };
  auto duneQuery = [&](float x, float z) -> desert_detail::DesertGroundSample {
    constexpr float eps = 0.06f;
    float h = duneHeight(x, z);
    float hx = duneHeight(x + eps, z) - duneHeight(x - eps, z);
    float hz = duneHeight(x, z + eps) - duneHeight(x, z - eps);
    return {h, cliff_flight::safeUnit({-hx, 2.f * eps, -hz}), 1.f, false};
  };

  constexpr int ticks = 600; // Exact 5.0 s at 120 Hz

  // 1. Erg Sand-Strider (DesertOryx): herding stride, trot, graze, horn head-turn & tail flick
  {
    const auto &def = desertSkeletonDef(DesertRigKind::DesertOryx);
    const auto bind = desert_detail::bindPositions(def);
    DesertOryxDrive dA(0.35f), dB(0.35f);
    CreatureFrame fA{}, fB{};
    dA.initialize(def, fA, duneQuery);
    dB.initialize(def, fB, duneQuery);

    double maxHoofErr = 0.;
    int planted = 0, swinging = 0;
    float maxHornDisp = 0.f, maxTailDisp = 0.f;
    bool sawGraze = false, sawStride = false, sawTrot = false;
    std::vector<Matrix> pal;

    for (int tick = 0; tick < ticks; ++tick) {
      bool grazing = tick < 180;
      bool trotting = tick >= 400;
      float spd = grazing ? 0.f : (trotting ? 1.85f : 0.95f);
      float yaw = 0.42f * std::sin(float(tick) * 0.025f);
      dA.setTargets(grazing ? 0.92f : 0.05f, trotting ? 0.7f : 0.1f, 0.f, yaw, 0.f);
      dB.setTargets(grazing ? 0.92f : 0.05f, trotting ? 0.7f : 0.1f, 0.f, yaw, 0.f);
      Intent intent{};
      intent.desiredFacing = {0, 0, -1};
      intent.desiredVelocity = {0, 0, -spd};

      dA.stepQuery(def, fA, intent, duneQuery);
      dB.stepQuery(def, fB, intent, duneQuery);
      check(frameHash(fA) == frameHash(fB),
            "DesertOryx non-deterministic at tick " + std::to_string(tick));

      if (fA.behaviour == uint16_t(DesertBehaviour::ErgGraze)) sawGraze = true;
      if (fA.behaviour == uint16_t(DesertBehaviour::ErgStride)) sawStride = true;
      if (fA.behaviour == uint16_t(DesertBehaviour::ErgTrot)) sawTrot = true;

      evaluateBonePalette(def, fA, DesertRigKind::DesertOryx, pal,
                          {fA.body.position.x, 0.f, fA.body.position.z});
      validatePalette(def, fA, pal, "desert-oryx");

      for (int l = 0; l < 4; ++l) {
        int footJ = def.limbs[size_t(l)].joints[def.limbs[size_t(l)].count - 1];
        if (fA.feet[size_t(l)].state == FootPhase::Planted) {
          ++planted;
          V3 tip = fA.joint[size_t(footJ)];
          double err = std::abs(double(tip.y) - double(duneHeight(tip.x, tip.z)));
          maxHoofErr = std::max(maxHoofErr, err);
          check(err < 0.015, "DesertOryx hoof IK error exceeded 1.5 cm: " +
                                 std::to_string(err * 100.0) + " cm");
        } else {
          ++swinging;
        }
      }
      V3 hornTip = transformPoint(pal[6], bind[6]);
      V3 tailTip = transformPoint(pal[9], bind[9]);
      maxHornDisp = std::max(maxHornDisp, length(hornTip - bind[6]));
      maxTailDisp = std::max(maxTailDisp, length(tailTip - bind[9]));
    }
    check(planted > 1000 && swinging > 100, "DesertOryx gait did not cycle");
    check(sawGraze && sawStride && sawTrot, "DesertOryx missing graze/stride/trot states");
    check(maxHornDisp > 0.14f, "DesertOryx swept horns/head did not articulate");
    check(maxTailDisp > 0.04f, "DesertOryx tail flick did not articulate");
    std::cout << "[PASS] DesertOryx 120 Hz 5s determinism, max hoof err "
              << maxHoofErr * 1000.0 << " mm, horn disp " << maxHornDisp * 100.f
              << " cm, tail flick " << maxTailDisp * 100.f << " cm\n";
  }

  // 2. Canyon Frilled Monitor (CanyonLizard): sun-bask throat bob + lateral S-wave scramble
  {
    const auto &def = desertSkeletonDef(DesertRigKind::CanyonLizard);
    CanyonLizardDrive dA(0.25f), dB(0.25f);
    CreatureFrame fA{}, fB{};
    dA.initialize(def, fA, duneQuery);
    dB.initialize(def, fB, duneQuery);

    double maxFootErr = 0.;
    int planted = 0, swinging = 0;
    float minTailLat = 1e9f, maxTailLat = -1e9f;
    float minThroat = 1e9f, maxThroat = -1e9f;
    std::vector<Matrix> pal;

    for (int tick = 0; tick < ticks; ++tick) {
      bool basking = tick < 240;
      dA.setTargets(basking ? 0.92f : 0.f, basking ? 0.88f : 0.25f, 0.f, 0.3f);
      dB.setTargets(basking ? 0.92f : 0.f, basking ? 0.88f : 0.25f, 0.f, 0.3f);
      Intent intent{};
      intent.desiredFacing = {0, 0, -1};
      intent.desiredVelocity = {0, 0, basking ? 0.f : -0.85f};

      dA.stepQuery(def, fA, intent, duneQuery);
      dB.stepQuery(def, fB, intent, duneQuery);
      check(frameHash(fA) == frameHash(fB),
            "CanyonLizard non-deterministic at tick " + std::to_string(tick));

      evaluateBonePalette(def, fA, DesertRigKind::CanyonLizard, pal,
                          {fA.body.position.x, 0.f, fA.body.position.z});
      validatePalette(def, fA, pal, "canyon-lizard");

      for (int l = 0; l < 4; ++l) {
        if (fA.feet[size_t(l)].state == FootPhase::Planted) {
          ++planted;
          V3 tip = fA.joint[size_t(def.limbs[size_t(l)].joints[3])];
          double err = std::abs(double(tip.y) - double(duneHeight(tip.x, tip.z)));
          maxFootErr = std::max(maxFootErr, err);
          check(err < 0.015, "CanyonLizard splayed foot error exceeded 1.5 cm");
        } else {
          ++swinging;
        }
      }
      if (!basking) {
        float tailLat = fA.joint[10].x - fA.body.position.x;
        minTailLat = std::min(minTailLat, tailLat);
        maxTailLat = std::max(maxTailLat, tailLat);
      } else {
        minThroat = std::min(minThroat, dA.throatBobValue());
        maxThroat = std::max(maxThroat, dA.throatBobValue());
      }
    }
    check(planted > 600 && swinging > 100, "CanyonLizard splayed crawl did not cycle");
    check(maxTailLat - minTailLat > 0.16f,
          "CanyonLizard lateral S-wave spine/tail undulation too weak: " +
              std::to_string(maxTailLat - minTailLat));
    check(maxThroat - minThroat > 0.35f,
          "CanyonLizard throat bob did not oscillate during bask display");
    std::cout << "[PASS] CanyonLizard 120 Hz 5s determinism, S-wave tail sweep "
              << (maxTailLat - minTailLat) * 100.f << " cm, throat bob "
              << (maxThroat - minThroat) << ", max foot err "
              << maxFootErr * 1000.0 << " mm\n";
  }

  // 3. Thermal Desert Raptor (DesertRaptor): soaring/flapping wings + fanned tail + prey scan
  {
    const auto &def = desertSkeletonDef(DesertRigKind::DesertRaptor);
    DesertRaptorDrive dA(0.4f, false), dB(0.4f, false);
    CreatureFrame fA{}, fB{};
    float minWingY = 1e9f, maxWingY = -1e9f;
    float minHeadX = 1e9f, maxHeadX = -1e9f;
    bool sawSoar = false, sawFlap = false;
    std::vector<Matrix> pal;

    for (int tick = 0; tick < ticks; ++tick) {
      float t = float(tick) * cliff_flight::dt;
      float bank = 0.32f * std::sin(t * 0.8f);
      float lift = 0.6f + 0.4f * std::cos(t * 1.1f);
      dA.setPreyLook(0.45f * std::sin(t * 1.4f), -0.25f);
      dB.setPreyLook(0.45f * std::sin(t * 1.4f), -0.25f);
      dA.evaluateSoar(def, fA, t, bank, lift);
      dB.evaluateSoar(def, fB, t, bank, lift);
      check(frameHash(fA) == frameHash(fB),
            "DesertRaptor non-deterministic at tick " + std::to_string(tick));

      if (fA.behaviour == uint16_t(DesertBehaviour::ThermalSoar)) sawSoar = true;
      if (fA.behaviour == uint16_t(DesertBehaviour::ThermalFlap)) sawFlap = true;
      evaluateBonePalette(def, fA, DesertRigKind::DesertRaptor, pal, {0, 0, 0});
      validatePalette(def, fA, pal, "desert-raptor");

      minWingY = std::min(minWingY, fA.joint[16].y);
      maxWingY = std::max(maxWingY, fA.joint[16].y);
      minHeadX = std::min(minHeadX, fA.joint[4].x);
      maxHeadX = std::max(maxHeadX, fA.joint[4].x);
    }
    check(sawSoar && sawFlap, "DesertRaptor missing soar/flap cycle");
    check(maxWingY - minWingY > 0.35f,
          "DesertRaptor wingtip excursion too small: " + std::to_string(maxWingY - minWingY));
    check(maxHeadX - minHeadX > 0.03f, "DesertRaptor prey-scanning head turn too small");
    // Also verify MesaPerch mode
    CreatureFrame perchF{};
    dA.evaluatePerch(def, perchF, 2.0f);
    evaluateBonePalette(def, perchF, DesertRigKind::DesertRaptor, pal, {0, 0, 0});
    validatePalette(def, perchF, pal, "desert-raptor-perch");
    std::cout << "[PASS] DesertRaptor 120 Hz 5s determinism, wingtip flap arc "
              << (maxWingY - minWingY) * 100.f << " cm, prey scan + perch verified\n";
  }

  // 4. Dune Kit-Fox (DuneFox): leeward dune trot + ear swivel + HABOOB HUNKER-DOWN SHELTER (>0.35)!
  {
    const auto &def = desertSkeletonDef(DesertRigKind::DuneFox);
    DuneFoxDrive dA(0.15f), dB(0.15f);
    CreatureFrame fA{}, fB{};
    dA.initialize(def, fA, duneQuery);
    dB.initialize(def, fB, duneQuery);

    double maxPawErr = 0.;
    int planted = 0, swinging = 0;
    float calmRootClearance = 0.f, shelterRootClearance = 10.f;
    float calmEarY = 0.f, shelterEarY = 10.f;
    bool sawTrot = false, sawShelter = false;
    std::vector<Matrix> pal;

    for (int tick = 0; tick < ticks; ++tick) {
      bool haboob = tick >= 320;
      float haboobVal = haboob ? 0.78f : 0.10f; // > 0.35 triggers hunker-down!
      dA.setTargets(0.45f, haboobVal, 0.35f * std::sin(float(tick) * 0.04f), 0.f);
      dB.setTargets(0.45f, haboobVal, 0.35f * std::sin(float(tick) * 0.04f), 0.f);
      Intent intent{};
      intent.desiredFacing = {0, 0, -1};
      intent.desiredVelocity = {0, 0, -1.25f};

      dA.stepQuery(def, fA, intent, duneQuery);
      dB.stepQuery(def, fB, intent, duneQuery);
      check(frameHash(fA) == frameHash(fB),
            "DuneFox non-deterministic at tick " + std::to_string(tick));

      if (fA.behaviour == uint16_t(DesertBehaviour::DuneTrot)) sawTrot = true;
      if (fA.behaviour == uint16_t(DesertBehaviour::HaboobShelter)) sawShelter = true;

      evaluateBonePalette(def, fA, DesertRigKind::DuneFox, pal,
                          {fA.body.position.x, 0.f, fA.body.position.z});
      validatePalette(def, fA, pal, "dune-fox");

      for (int l = 0; l < 4; ++l) {
        if (fA.feet[size_t(l)].state == FootPhase::Planted) {
          ++planted;
          V3 tip = fA.joint[size_t(def.limbs[size_t(l)].joints[3])];
          double err = std::abs(double(tip.y) - double(duneHeight(tip.x, tip.z)));
          maxPawErr = std::max(maxPawErr, err);
          check(err < 0.015, "DuneFox paw IK error exceeded 1.5 cm");
        } else {
          ++swinging;
        }
      }

      float groundY = duneHeight(fA.body.position.x, fA.body.position.z);
      float rootClear = fA.joint[0].y - groundY;
      float earClear = fA.joint[6].y - groundY;
      if (tick == 200) {
        calmRootClearance = rootClear;
        calmEarY = earClear;
      }
      if (tick == 560) {
        shelterRootClearance = rootClear;
        shelterEarY = earClear;
      }
    }
    check(planted > 700 && swinging > 100, "DuneFox dune trot did not cycle");
    check(sawTrot && sawShelter, "DuneFox missing DuneTrot or HaboobShelter states");
    check(dA.isSheltering(), "DuneFox failed to enter shelter at haboobIntensity > 0.35");
    check(calmRootClearance - shelterRootClearance > 0.10f,
          "DuneFox did not hunker torso down during haboob");
    check(calmEarY - shelterEarY > 0.14f,
          "DuneFox did not flatten oversized ears during haboob shelter");
    std::cout << "[PASS] DuneFox 120 Hz 5s determinism, max paw err "
              << maxPawErr * 1000.0 << " mm, haboob hunker drop -"
              << (calmRootClearance - shelterRootClearance) * 100.f
              << " cm, ear flatten -" << (calmEarY - shelterEarY) * 100.f << " cm\n";
  }
}

void testProceduralSkinnedMeshes() {
  for (size_t k = 0; k < size_t(DesertRigKind::Count); ++k) {
    auto kind = DesertRigKind(k);
    if (isCookedBatchBFauna(kind))
      continue;
    const auto &def = desertSkeletonDef(kind);
    auto up = buildDesertFaunaUpload(kind);
    const auto &pkg = up.package;
    check(pkg.hasSkinning(), std::string(def.species) + ": missing skinning");
    check(!pkg.vertices.empty() && !pkg.indices.empty(),
          std::string(def.species) + ": empty geometry");
    check(pkg.skinVertices.size() == pkg.vertices.size(),
          std::string(def.species) + ": skinVertices size mismatch");
    check(pkg.bones.size() == def.joints.size(),
          std::string(def.species) + ": bone count mismatch");
    check(up.textures.size() == 3,
          std::string(def.species) + ": expected 3 PBR textures (albedo/normal/ORM)");

    // Build a live non-trivial posed bone palette and verify every vertex & cofactor normal
    CreatureFrame f{};
    f.jointCount = uint8_t(def.joints.size());
    f.footCount = uint8_t(def.limbs.size());
    f.body.frame.orthonormalize();
    Rotations local{};
    local[1] = desert_detail::quatEuler(0.08f, 0.14f, 0.f);
    local[2] = desert_detail::quatEuler(-0.06f, -0.12f, 0.f);
    forwardKinematics(def, f, local);
    std::vector<Matrix> pal;
    evaluateBonePalette(def, f, kind, pal);

    for (size_t vi = 0; vi < pkg.vertices.size(); ++vi) {
      const auto &v = pkg.vertices[vi];
      const auto &sv = pkg.skinVertices[vi];
      float wSum = sv.weights[0] + sv.weights[1] + sv.weights[2] + sv.weights[3];
      check(std::abs(wSum - 1.f) < 1e-3f, std::string(def.species) + ": unnormalized skin weights");
      Matrix skin{};
      for (int c = 0; c < 4; ++c) {
        if (sv.weights[c] <= 0.f)
          continue;
        check(sv.joints[c] < pal.size(), std::string(def.species) + ": out-of-range joint index");
        const auto &bm = pal[sv.joints[c]];
        for (int e = 0; e < 16; ++e)
          skin.e[size_t(e)] += bm.e[size_t(e)] * sv.weights[c];
      }
      V3 pDef = transformPoint(skin, v.pos);
      V3 nDef = cofactorNormal(skin, v.normal);
      check(desert_detail::finiteV3(pDef) && desert_detail::finiteV3(nDef) &&
                dot(nDef, nDef) > 1e-6f,
            std::string(def.species) + ": degenerate skinned vertex or cofactor normal");
    }
    std::cout << "[PASS] Procedural skinned PBR mesh validated: " << def.species
              << " (" << pkg.vertices.size() << " verts, " << pkg.indices.size() / 3
              << " tris, " << pkg.bones.size() << " bones)\n";
  }
}

void testBatchBCookedSkinningAndLocomotion() {
  fs::path cookedDir =
      fs::path(WORLD_DATA_DIR).parent_path() / "assets" / "desert" / "cooked";

  auto duneHeight = [](float x, float z) -> float {
    return 0.14f * x - 0.10f * z + 0.02f * std::sin(x * 1.1f + z * 0.9f);
  };
  auto duneQuery = [&](float x, float z) -> desert_detail::DesertGroundSample {
    constexpr float eps = 0.04f;
    float h = duneHeight(x, z);
    float hx = duneHeight(x + eps, z) - duneHeight(x - eps, z);
    float hz = duneHeight(x, z + eps) - duneHeight(x, z - eps);
    return {h, cliff_flight::safeUnit({-hx, 2.f * eps, -hz}), 1.f, false};
  };

  constexpr int ticks = 600; // Exact 5.0 s at 120 Hz

  // 1. Armored Dune Burrower: quadruped stride + sand-bank forage pause
  {
    const auto kind = DesertRigKind::ArmoredDuneBurrower;
    const auto &def = desertSkeletonDef(kind);
    ArmoredDuneBurrowerDrive dA(0.30f), dB(0.30f);
    CreatureFrame fA{}, fB{};
    dA.initialize(def, fA, duneQuery);
    dB.initialize(def, fB, duneQuery);

    double maxErr = 0.;
    int planted = 0, swinging = 0;
    bool sawStride = false, sawForage = false;
    std::vector<Matrix> pal;
    CreatureFrame sampleFrame{};

    for (int tick = 0; tick < ticks; ++tick) {
      bool forage = tick >= 340;
      dA.setTargets(forage ? 0.92f : 0.f, 0.f, 0.25f * std::sin(float(tick) * 0.03f));
      dB.setTargets(forage ? 0.92f : 0.f, 0.f, 0.25f * std::sin(float(tick) * 0.03f));
      Intent intent{};
      intent.desiredFacing = {0, 0, -1};
      intent.desiredVelocity = {0, 0, forage ? 0.f : -0.72f};
      dA.stepQuery(def, fA, intent, duneQuery);
      dB.stepQuery(def, fB, intent, duneQuery);
      check(frameHash(fA) == frameHash(fB),
            "ArmoredDuneBurrower non-deterministic at tick " + std::to_string(tick));
      if (fA.behaviour == uint16_t(DesertBehaviour::BurrowerStride)) sawStride = true;
      if (fA.behaviour == uint16_t(DesertBehaviour::BurrowerForage)) sawForage = true;
      evaluateBonePalette(def, fA, kind, pal,
                          {fA.body.position.x, 0.f, fA.body.position.z});
      validatePalette(def, fA, pal, "armored-dune-burrower");
      if (tick == 160) sampleFrame = fA;
      for (int l = 0; l < 4; ++l) {
        if (fA.feet[size_t(l)].state == FootPhase::Planted) {
          ++planted;
          if (!forage || l != 1) {
            V3 tip = fA.joint[size_t(def.limbs[size_t(l)].joints[3])];
            double err = std::abs(double(tip.y) - double(duneHeight(tip.x, tip.z)));
            maxErr = std::max(maxErr, err);
            check(err < 0.015, "ArmoredDuneBurrower foot IK err > 1.5 cm");
          }
        } else {
          ++swinging;
        }
      }
    }
    check(planted > 800 && swinging > 80, "ArmoredDuneBurrower gait did not cycle");
    check(sawStride && sawForage, "ArmoredDuneBurrower missing stride/forage states");

    auto pkg = pbr_asset::Package::load(cookedDir / "armored-dune-burrower.pbrbin", false);
    bindBatchBPackageSkin(pkg, kind);
    check(pkg.hasSkinning() && pkg.skinVertices.size() == pkg.vertices.size() &&
              pkg.bones.size() == def.joints.size(),
          "ArmoredDuneBurrower skin binding invalid");
    evaluateBonePalette(def, sampleFrame, kind, pal,
                        {sampleFrame.body.position.x, 0.f, sampleFrame.body.position.z});
    for (size_t vi = 0; vi < pkg.vertices.size(); ++vi) {
      const auto &sv = pkg.skinVertices[vi];
      float wSum = sv.weights[0] + sv.weights[1] + sv.weights[2] + sv.weights[3];
      check(std::abs(wSum - 1.f) < 1e-3f, "ArmoredDuneBurrower unnormalized weight");
      Matrix skin{};
      for (int c = 0; c < 4; ++c) {
        if (sv.weights[c] <= 0.f) continue;
        check(sv.joints[c] < pal.size(), "ArmoredDuneBurrower joint OOB");
        for (int e = 0; e < 16; ++e)
          skin.e[size_t(e)] += pal[sv.joints[c]].e[size_t(e)] * sv.weights[c];
      }
      V3 pDef = transformPoint(skin, pkg.vertices[vi].pos);
      V3 nDef = cofactorNormal(skin, pkg.vertices[vi].normal);
      check(desert_detail::finiteV3(pDef) && desert_detail::finiteV3(nDef) &&
                dot(nDef, nDef) > 1e-6f,
            "ArmoredDuneBurrower degenerate skinned vertex");
    }
    std::cout << "[PASS] ArmoredDuneBurrower S2 rig + cooked skin (" << pkg.vertices.size()
              << " verts, " << def.joints.size() << " bones, max paw err "
              << maxErr * 1000.0 << " mm)\n";
  }

  // 2. Carapace Sand Beetle: 6-leg alternating tripod skitter + antennae probe
  {
    const auto kind = DesertRigKind::CarapaceSandBeetle;
    const auto &def = desertSkeletonDef(kind);
    const auto bind = desert_detail::bindPositions(def);
    CarapaceSandBeetleDrive dA(0.20f), dB(0.20f);
    CreatureFrame fA{}, fB{};
    dA.initialize(def, fA, duneQuery);
    dB.initialize(def, fB, duneQuery);

    double maxErr = 0.;
    int planted = 0, swinging = 0;
    bool sawSkitter = false, sawPause = false;
    float maxAntDisp = 0.f;
    std::vector<Matrix> pal;
    CreatureFrame sampleFrame{};

    for (int tick = 0; tick < ticks; ++tick) {
      bool pause = tick >= 420;
      dA.setTargets(pause ? 0.9f : 0.f, 0.f);
      dB.setTargets(pause ? 0.9f : 0.f, 0.f);
      Intent intent{};
      intent.desiredFacing = {0, 0, -1};
      intent.desiredVelocity = {0, 0, pause ? 0.f : -0.18f};
      dA.stepQuery(def, fA, intent, duneQuery);
      dB.stepQuery(def, fB, intent, duneQuery);
      check(frameHash(fA) == frameHash(fB),
            "CarapaceSandBeetle non-deterministic at tick " + std::to_string(tick));
      if (fA.behaviour == uint16_t(DesertBehaviour::BeetleSkitter)) sawSkitter = true;
      if (fA.behaviour == uint16_t(DesertBehaviour::BeetlePause)) sawPause = true;
      evaluateBonePalette(def, fA, kind, pal,
                          {fA.body.position.x, 0.f, fA.body.position.z});
      validatePalette(def, fA, pal, "carapace-sand-beetle");
      if (tick == 180) sampleFrame = fA;
      for (int l = 0; l < 6; ++l) {
        if (fA.feet[size_t(l)].state == FootPhase::Planted) {
          ++planted;
          V3 tip = fA.joint[size_t(def.limbs[size_t(l)].joints[2])];
          double err = std::abs(double(tip.y) - double(duneHeight(tip.x, tip.z)));
          maxErr = std::max(maxErr, err);
          check(err < 0.006, "CarapaceSandBeetle tarsus IK err > 6 mm");
        } else {
          ++swinging;
        }
      }
      V3 antTip = transformPoint(pal[5], bind[5]);
      maxAntDisp = std::max(maxAntDisp, length(antTip - bind[5]));
    }
    check(planted > 1500 && swinging > 300, "CarapaceSandBeetle 6-leg tripod gait did not cycle");
    check(sawSkitter && sawPause, "CarapaceSandBeetle missing skitter/pause states");
    check(maxAntDisp > 0.002f, "CarapaceSandBeetle antennae did not articulate");

    auto pkg = pbr_asset::Package::load(cookedDir / "carapace-sand-beetle.pbrbin", false);
    bindBatchBPackageSkin(pkg, kind);
    check(pkg.hasSkinning() && pkg.skinVertices.size() == pkg.vertices.size() &&
              pkg.bones.size() == def.joints.size(),
          "CarapaceSandBeetle skin binding invalid");
    evaluateBonePalette(def, sampleFrame, kind, pal,
                        {sampleFrame.body.position.x, 0.f, sampleFrame.body.position.z});
    for (size_t vi = 0; vi < pkg.vertices.size(); ++vi) {
      const auto &sv = pkg.skinVertices[vi];
      float wSum = sv.weights[0] + sv.weights[1] + sv.weights[2] + sv.weights[3];
      check(std::abs(wSum - 1.f) < 1e-3f, "CarapaceSandBeetle unnormalized weight");
      Matrix skin{};
      for (int c = 0; c < 4; ++c) {
        if (sv.weights[c] <= 0.f) continue;
        check(sv.joints[c] < pal.size(), "CarapaceSandBeetle joint OOB");
        for (int e = 0; e < 16; ++e)
          skin.e[size_t(e)] += pal[sv.joints[c]].e[size_t(e)] * sv.weights[c];
      }
      V3 pDef = transformPoint(skin, pkg.vertices[vi].pos);
      V3 nDef = cofactorNormal(skin, pkg.vertices[vi].normal);
      check(desert_detail::finiteV3(pDef) && desert_detail::finiteV3(nDef) &&
                dot(nDef, nDef) > 1e-6f,
            "CarapaceSandBeetle degenerate skinned vertex");
    }
    std::cout << "[PASS] CarapaceSandBeetle S2 6-leg tripod rig + cooked skin ("
              << pkg.vertices.size() << " verts, " << def.joints.size()
              << " bones, max tarsus err " << maxErr * 1000.0 << " mm)\n";
  }

  // 3. Dune Strider Skimmer: brisk loping stride + tail counterbalance + ear swivel
  {
    const auto kind = DesertRigKind::DuneStriderSkimmer;
    const auto &def = desertSkeletonDef(kind);
    const auto bind = desert_detail::bindPositions(def);
    DuneStriderSkimmerDrive dA(0.40f), dB(0.40f);
    CreatureFrame fA{}, fB{};
    dA.initialize(def, fA, duneQuery);
    dB.initialize(def, fB, duneQuery);

    double maxErr = 0.;
    int planted = 0, swinging = 0;
    bool sawLope = false, sawAlert = false;
    float maxTailDisp = 0.f;
    std::vector<Matrix> pal;
    CreatureFrame sampleFrame{};

    for (int tick = 0; tick < ticks; ++tick) {
      bool alertPause = tick >= 380;
      dA.setTargets(alertPause ? 0.9f : 0.1f, 0.f, 0.35f * std::sin(float(tick) * 0.03f), 0.f);
      dB.setTargets(alertPause ? 0.9f : 0.1f, 0.f, 0.35f * std::sin(float(tick) * 0.03f), 0.f);
      Intent intent{};
      intent.desiredFacing = {0, 0, -1};
      intent.desiredVelocity = {0, 0, alertPause ? 0.f : -1.75f};
      dA.stepQuery(def, fA, intent, duneQuery);
      dB.stepQuery(def, fB, intent, duneQuery);
      check(frameHash(fA) == frameHash(fB),
            "DuneStriderSkimmer non-deterministic at tick " + std::to_string(tick));
      if (fA.behaviour == uint16_t(DesertBehaviour::SkimmerLope)) sawLope = true;
      if (fA.behaviour == uint16_t(DesertBehaviour::SkimmerAlert)) sawAlert = true;
      evaluateBonePalette(def, fA, kind, pal,
                          {fA.body.position.x, 0.f, fA.body.position.z});
      validatePalette(def, fA, pal, "dune-strider-skimmer");
      if (tick == 160) sampleFrame = fA;
      for (int l = 0; l < 4; ++l) {
        if (fA.feet[size_t(l)].state == FootPhase::Planted) {
          ++planted;
          int footJ = def.limbs[size_t(l)].joints[def.limbs[size_t(l)].count - 1];
          V3 tip = fA.joint[size_t(footJ)];
          double err = std::abs(double(tip.y) - double(duneHeight(tip.x, tip.z)));
          maxErr = std::max(maxErr, err);
          check(err < 0.015, "DuneStriderSkimmer hoof IK err > 1.5 cm");
        } else {
          ++swinging;
        }
      }
      V3 tailTip = transformPoint(pal[9], bind[9]);
      maxTailDisp = std::max(maxTailDisp, length(tailTip - bind[9]));
    }
    check(planted > 900 && swinging > 180, "DuneStriderSkimmer lope gait did not cycle");
    check(sawLope && sawAlert, "DuneStriderSkimmer missing lope/alert states");
    check(maxTailDisp > 0.05f, "DuneStriderSkimmer tail counterbalance did not articulate");

    auto pkg = pbr_asset::Package::load(cookedDir / "dune-strider-skimmer.pbrbin", false);
    bindBatchBPackageSkin(pkg, kind);
    check(pkg.hasSkinning() && pkg.skinVertices.size() == pkg.vertices.size() &&
              pkg.bones.size() == def.joints.size(),
          "DuneStriderSkimmer skin binding invalid");
    evaluateBonePalette(def, sampleFrame, kind, pal,
                        {sampleFrame.body.position.x, 0.f, sampleFrame.body.position.z});
    for (size_t vi = 0; vi < pkg.vertices.size(); ++vi) {
      const auto &sv = pkg.skinVertices[vi];
      float wSum = sv.weights[0] + sv.weights[1] + sv.weights[2] + sv.weights[3];
      check(std::abs(wSum - 1.f) < 1e-3f, "DuneStriderSkimmer unnormalized weight");
      Matrix skin{};
      for (int c = 0; c < 4; ++c) {
        if (sv.weights[c] <= 0.f) continue;
        check(sv.joints[c] < pal.size(), "DuneStriderSkimmer joint OOB");
        for (int e = 0; e < 16; ++e)
          skin.e[size_t(e)] += pal[sv.joints[c]].e[size_t(e)] * sv.weights[c];
      }
      V3 pDef = transformPoint(skin, pkg.vertices[vi].pos);
      V3 nDef = cofactorNormal(skin, pkg.vertices[vi].normal);
      check(desert_detail::finiteV3(pDef) && desert_detail::finiteV3(nDef) &&
                dot(nDef, nDef) > 1e-6f,
            "DuneStriderSkimmer degenerate skinned vertex");
    }
    std::cout << "[PASS] DuneStriderSkimmer S2 lope rig + cooked skin ("
              << pkg.vertices.size() << " verts, " << def.joints.size()
              << " bones, max hoof err " << maxErr * 1000.0 << " mm)\n";
  }

  // 4. Sun-Crested Desert Reptile: warm-rock bask/head-bob + splayed-leg dart
  {
    const auto kind = DesertRigKind::SunCrestedDesertReptile;
    const auto &def = desertSkeletonDef(kind);
    SunCrestedDesertReptileDrive dA(0.25f), dB(0.25f);
    CreatureFrame fA{}, fB{};
    dA.initialize(def, fA, duneQuery);
    dB.initialize(def, fB, duneQuery);

    double maxErr = 0.;
    int planted = 0, swinging = 0;
    bool sawBask = false, sawDart = false;
    float minTailLat = 1e9f, maxTailLat = -1e9f;
    float minBob = 1e9f, maxBob = -1e9f;
    std::vector<Matrix> pal;
    CreatureFrame sampleFrame{};

    for (int tick = 0; tick < ticks; ++tick) {
      bool basking = tick < 260;
      dA.setTargets(basking ? 0.94f : 0.f, 0.f, 0.25f * std::sin(float(tick) * 0.03f));
      dB.setTargets(basking ? 0.94f : 0.f, 0.f, 0.25f * std::sin(float(tick) * 0.03f));
      Intent intent{};
      intent.desiredFacing = {0, 0, -1};
      intent.desiredVelocity = {0, 0, basking ? 0.f : -0.95f};
      dA.stepQuery(def, fA, intent, duneQuery);
      dB.stepQuery(def, fB, intent, duneQuery);
      check(frameHash(fA) == frameHash(fB),
            "SunCrestedDesertReptile non-deterministic at tick " + std::to_string(tick));
      if (fA.behaviour == uint16_t(DesertBehaviour::ReptileBask)) sawBask = true;
      if (fA.behaviour == uint16_t(DesertBehaviour::ReptileDart)) sawDart = true;
      evaluateBonePalette(def, fA, kind, pal,
                          {fA.body.position.x, 0.f, fA.body.position.z});
      validatePalette(def, fA, pal, "sun-crested-desert-reptile");
      if (tick == 400) sampleFrame = fA;
      for (int l = 0; l < 4; ++l) {
        if (fA.feet[size_t(l)].state == FootPhase::Planted) {
          ++planted;
          V3 tip = fA.joint[size_t(def.limbs[size_t(l)].joints[3])];
          double err = std::abs(double(tip.y) - double(duneHeight(tip.x, tip.z)));
          maxErr = std::max(maxErr, err);
          check(err < 0.015, "SunCrestedDesertReptile foot IK err > 1.5 cm");
        } else {
          ++swinging;
        }
      }
      if (basking) {
        minBob = std::min(minBob, dA.headBobValue());
        maxBob = std::max(maxBob, dA.headBobValue());
      } else {
        float tailLat = fA.joint[9].x - fA.body.position.x;
        minTailLat = std::min(minTailLat, tailLat);
        maxTailLat = std::max(maxTailLat, tailLat);
      }
    }
    check(planted > 700 && swinging > 100, "SunCrestedDesertReptile dart gait did not cycle");
    check(sawBask && sawDart, "SunCrestedDesertReptile missing bask/dart states");
    check(maxBob - minBob > 0.30f, "SunCrestedDesertReptile basking head-bob did not oscillate");
    check(maxTailLat - minTailLat > 0.06f,
          "SunCrestedDesertReptile lateral S-wave tail sweep too weak");

    auto pkg = pbr_asset::Package::load(cookedDir / "sun-crested-desert-reptile.pbrbin", false);
    bindBatchBPackageSkin(pkg, kind);
    check(pkg.hasSkinning() && pkg.skinVertices.size() == pkg.vertices.size() &&
              pkg.bones.size() == def.joints.size(),
          "SunCrestedDesertReptile skin binding invalid");
    evaluateBonePalette(def, sampleFrame, kind, pal,
                        {sampleFrame.body.position.x, 0.f, sampleFrame.body.position.z});
    for (size_t vi = 0; vi < pkg.vertices.size(); ++vi) {
      const auto &sv = pkg.skinVertices[vi];
      float wSum = sv.weights[0] + sv.weights[1] + sv.weights[2] + sv.weights[3];
      check(std::abs(wSum - 1.f) < 1e-3f, "SunCrestedDesertReptile unnormalized weight");
      Matrix skin{};
      for (int c = 0; c < 4; ++c) {
        if (sv.weights[c] <= 0.f) continue;
        check(sv.joints[c] < pal.size(), "SunCrestedDesertReptile joint OOB");
        for (int e = 0; e < 16; ++e)
          skin.e[size_t(e)] += pal[sv.joints[c]].e[size_t(e)] * sv.weights[c];
      }
      V3 pDef = transformPoint(skin, pkg.vertices[vi].pos);
      V3 nDef = cofactorNormal(skin, pkg.vertices[vi].normal);
      check(desert_detail::finiteV3(pDef) && desert_detail::finiteV3(nDef) &&
                dot(nDef, nDef) > 1e-6f,
            "SunCrestedDesertReptile degenerate skinned vertex");
    }
    std::cout << "[PASS] SunCrestedDesertReptile S2 bask/dart rig + cooked skin ("
              << pkg.vertices.size() << " verts, " << def.joints.size()
              << " bones, tail sweep " << (maxTailLat - minTailLat) * 100.f
              << " cm, max foot err " << maxErr * 1000.0 << " mm)\n";
  }
}

void testSandDuneTracksWindErosionAndWorldSeedDeterminism() {
  Axis up{0, 1, 0}, right{1, 0, 0}, ahead{0, 0, 1};
  auto groundAt = [](Axis) -> float { return 420.f; };

  // 1. WorldSeed determinism: two TrackSystems seeded with same WorldSeed match bit-for-bit!
  TrackSystem sA, sB, sDiff;
  sA.ensureDesertTracksSeeded(424242u, up, right, ahead, 0.0, 0.0, groundAt);
  sB.ensureDesertTracksSeeded(424242u, up, right, ahead, 0.0, 0.0, groundAt);
  sDiff.ensureDesertTracksSeeded(999999u, up, right, ahead, 0.0, 0.0, groundAt);
  check(sA.count() > 30 && sA.count() == sB.count(),
        "Expected deterministic seeded desert sand tracks");
  for (size_t i = 0; i < sA.count(); ++i) {
    check(sA.tracks()[i].kind == sB.tracks()[i].kind &&
              std::abs(sA.tracks()[i].strength - sB.tracks()[i].strength) < 1e-6f &&
              inner(sA.tracks()[i].worldPos - sB.tracks()[i].worldPos,
                    sA.tracks()[i].worldPos - sB.tracks()[i].worldPos) < 1e-12,
          "WorldSeed desert track seeding not deterministic");
  }
  bool anySeedDiff = false;
  for (size_t i = 0; i < std::min(sA.count(), sDiff.count()); ++i) {
    Axis d = sA.tracks()[i].worldPos - sDiff.tracks()[i].worldPos;
    if (inner(d, d) > 1e-6)
      anySeedDiff = true;
  }
  check(anySeedDiff, "Different WorldSeed should vary seeded desert track jitter");

  // 2. Verify all 3 desert track kinds + calm persistence vs accelerated haboob wind erosion!
  TrackSystem calmSys, haboobSys;
  auto pt = [&](double x, double z) -> Axis {
    Axis d = normalized(up + right * (x / double(radius)) + ahead * (z / double(radius)));
    return d * (double(radius) + 420.0);
  };
  for (auto *sys : {&calmSys, &haboobSys}) {
    check(sys->stampDesertSand(pt(0.0, 0.0), {0, 0, 1}, TrackKind::DesertOryxHoof,
                               0.15f, 0.115f, 1.45f, 420.f, 1.f, 1.f),
          "DesertOryxHoof stamp failed");
    check(sys->stampDesertSand(pt(1.5, 0.0), {0, 0, 1}, TrackKind::DuneFoxPaw,
                               0.105f, 0.082f, 1.38f, 420.f, 1.f, 1.f),
          "DuneFoxPaw stamp failed");
    check(sys->stampDesertSand(pt(3.0, 0.0), {0, 0, 1}, TrackKind::CanyonLizardTailDrag,
                               0.22f, 0.145f, 1.35f, 420.f, 1.f, 1.f),
          "CanyonLizardTailDrag stamp failed");
    // Hard rock (sandMask = 0.05) should reject desert sand prints
    check(!sys->stampDesertSand(pt(5.0, 0.0), {0, 0, 1}, TrackKind::DesertOryxHoof,
                                0.15f, 0.115f, 1.45f, 420.f, 0.05f, 1.f),
          "Bare rock with low sandMask must not accept sand tracks");
  }

  // Step 8.0 seconds in calm desert air vs active haboob (haboobIntensity = 0.85)
  for (int i = 0; i < 80; ++i) {
    calmSys.step(0.1, double(i) * 0.1, [](Axis, double) { return 0.f; }, 0.0f);
    haboobSys.step(0.1, double(i) * 0.1, [](Axis, double) { return 0.f; }, 0.85f);
  }
  check(calmSys.count() == 3, "Calm desert sand tracks vanished prematurely");
  check(haboobSys.lastWindErodedCount() == 3, "Haboob wind erosion did not flag tracks");
  float calmStr = calmSys.tracks()[0].strength;
  float haboobStr = haboobSys.tracks().empty() ? 0.f : haboobSys.tracks()[0].strength;
  check(calmStr > 0.95f, "Calm desert sand tracks decayed too fast: " + std::to_string(calmStr));
  check(haboobStr < 0.06f,
        "Haboob wind erosion too slow (expected < 0.06, got " + std::to_string(haboobStr) + ")");

  // Ring-buffer cap <= kMaxTracks (256)
  for (int i = 0; i < 310; ++i) {
    calmSys.stampDesertSand(pt(double(i) * 0.6, 8.0), {1, 0, 0},
                            TrackKind::DesertOryxHoof, 0.15f, 0.115f, 1.4f, 420.f);
  }
  check(calmSys.count() <= kMaxTracks, "Track SSBO exceeded kMaxTracks cap");
  std::cout << "[PASS] Sand dune tracks (OryxHoof/FoxPaw/LizardTailDrag), WorldSeed determinism, calm="
            << calmStr << " vs haboob=" << haboobStr << ", cap <= " << kMaxTracks << "\n";
}

void testAudioTriggerIntegration() {
  FaunaAudioCue cue{};
  wildlife_s3::WildlifeAudioBridge bridge;
  bridge.advanceClock(10.0);

  // Trigger all 4 desert species into both WildlifeAudioBridge and FaunaAudioCue
  for (int sp = 0; sp < 4; ++sp) {
    bridge.advanceClock(0.35);
    bool emitted = bridge.emitDesertFaunaCue(sp, uint32_t(100 + sp), 18.f,
                                             sp % 2 ? 0.45f : -0.45f, 0.55f,
                                             sp == 3, nullptr, &cue);
    check(emitted, "Desert species audio trigger failed for kind " + std::to_string(sp));
    cue.addDesertSpecies(sp, 0.55f, sp % 2 ? 0.45f : -0.45f, 18.f,
                         sp == 0 ? 1.2f : 0.f, sp == 3);
  }
  check(cue.gains[FaunaAudioCue::Strider][0] + cue.gains[FaunaAudioCue::Strider][1] > 0.05f,
        "DesertOryx Strider audio voice silent");
  check(cue.gains[FaunaAudioCue::Steps][0] + cue.gains[FaunaAudioCue::Steps][1] > 0.05f,
        "DesertOryx Steps hoof audio silent");
  check(cue.gains[FaunaAudioCue::Chitin][0] + cue.gains[FaunaAudioCue::Chitin][1] > 0.05f,
        "CanyonLizard Chitin audio voice silent");
  check(cue.gains[FaunaAudioCue::Raptor][0] + cue.gains[FaunaAudioCue::Raptor][1] > 0.05f,
        "DesertRaptor Raptor audio voice silent");
  check(cue.gains[FaunaAudioCue::Hound][0] + cue.gains[FaunaAudioCue::Hound][1] > 0.01f,
        "DuneFox Hound audio voice silent");
  std::cout << "[PASS] Desert fauna audio triggers routed cleanly into FaunaAudioCue & WildlifeAudioBridge\n";
}

int countActiveFragmentSamplers(GLuint program) {
  GLint numUniforms = 0;
  glGetProgramiv(program, GL_ACTIVE_UNIFORMS, &numUniforms);
  int samplers = 0;
  for (GLint i = 0; i < numUniforms; ++i) {
    GLint size = 0;
    GLenum type = 0;
    char name[256]{};
    glGetActiveUniform(program, GLuint(i), sizeof(name), nullptr, &size, &type, name);
    bool isSampler = (type == GL_SAMPLER_2D || type == GL_SAMPLER_3D ||
                      type == GL_SAMPLER_CUBE || type == GL_SAMPLER_2D_ARRAY ||
                      type == GL_SAMPLER_2D_SHADOW || type == GL_SAMPLER_2D_ARRAY_SHADOW ||
                      type == GL_UNSIGNED_INT_SAMPLER_2D || type == GL_UNSIGNED_INT_SAMPLER_2D_ARRAY ||
                      type == GL_INT_SAMPLER_2D || type == GL_INT_SAMPLER_2D_ARRAY);
    if (isSampler)
      samplers += size;
  }
  return samplers;
}

void assertEmptyInfoLog(GLuint program, const std::string &name) {
  GLint len = 0;
  glGetProgramiv(program, GL_INFO_LOG_LENGTH, &len);
  if (len > 1) {
    std::string log(size_t(len), '\0');
    glGetProgramInfoLog(program, len, nullptr, log.data());
    throw std::runtime_error("Non-empty shader program log for " + name + ": " + log);
  }
}

void testStrictOpenGL46ShadersAndGpuUpload() {
  if (!SDL_Init(SDL_INIT_VIDEO)) {
    std::cout << "[SKIP] No display/video for headless GL check\n";
    return;
  }
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 6);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
  SDL_Window *win = SDL_CreateWindow("desert_fauna_skeleton_test", 128, 128,
                                     SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
  check(win != nullptr, "Failed to create hidden GL 4.6 window");
  SDL_GLContext ctx = SDL_GL_CreateContext(win);
  check(ctx != nullptr, "Failed to create GL 4.6 context");
  glewExperimental = GL_TRUE;
  auto glewErr = glewInit();
  check(glewErr == GLEW_OK || glCreateShader != nullptr, "glewInit failed");
  while (glGetError() != GL_NO_ERROR) {}

  // 1. PropRenderer skinned shader
  Program propProg(propVertexSource.c_str(), propFragmentSource.c_str());
  assertEmptyInfoLog(propProg.id, "PropRenderer");
  int propSamplers = countActiveFragmentSamplers(propProg.id);
  check(propSamplers <= 32, "PropRenderer samplers > 32: " + std::to_string(propSamplers));
  check(glGetError() == GL_NO_ERROR, "GL error after PropRenderer compile");

  // 2. Globe surface shader with desert sand tracks (zero new samplers!)
  std::string globeFrag = globeFragmentSource("");
  Program globeProg(globeVertex.c_str(), globeFrag.c_str());
  assertEmptyInfoLog(globeProg.id, "GlobeSurface");
  int globeSamplers = countActiveFragmentSamplers(globeProg.id);
  check(globeSamplers <= 32, "Globe samplers > 32: " + std::to_string(globeSamplers));
  check(glGetError() == GL_NO_ERROR, "GL error after Globe compile");

  // 3. Watershed surface shader with shoreTracksGLSL
  Program wsProg(
      watershed::terrainVertexSource(true).c_str(),
      watershed::terrainFragmentSource(true, watershedLightingGLSL.c_str(), true).c_str());
  assertEmptyInfoLog(wsProg.id, "WatershedSurface");
  int wsSamplers = countActiveFragmentSamplers(wsProg.id);
  check(wsSamplers <= 32, "Watershed samplers > 32: " + std::to_string(wsSamplers));
  check(glGetError() == GL_NO_ERROR, "GL error after Watershed compile");

  // 4. Upload all 8 GPU-skinned desert fauna GpuAssets (4 procedural + 4 Batch B cooked)
  fs::path cookedDir =
      fs::path(WORLD_DATA_DIR).parent_path() / "assets" / "desert" / "cooked";
  for (size_t k = 0; k < size_t(DesertRigKind::Count); ++k) {
    auto kind = DesertRigKind(k);
    pbr_asset::PreparedUpload up{};
    if (isCookedBatchBFauna(kind)) {
      up = pbr_asset::PreparedUpload::read(
          cookedDir / (std::string(cookedBatchBSlug(kind)) + ".pbrbin"));
      bindBatchBPackageSkin(up.package, kind);
    } else {
      up = buildDesertFaunaUpload(kind);
    }
    pbr_asset::GpuAsset gpu(std::move(up));
    check(gpu.pkg.hasSkinning() && !gpu.pkg.skinVertices.empty(),
          "Missing GPU skin stream on desert fauna GpuAsset");
    check(glGetError() == GL_NO_ERROR, "GL error uploading desert fauna GpuAsset");
  }

  // 5. Upload desert sand tracks to SSBO binding=20
  TrackSystem tracks;
  Axis eye{0, double(radius) + 422.0, 0};
  Axis d = normalized(Axis{0, double(radius) + 420.0, 3.0});
  tracks.stampDesertSand(d * (double(radius) + 420.0), {0, 0, 1},
                         TrackKind::DesertOryxHoof, 0.15f, 0.115f, 1.45f, 420.f);
  tracks.stampDesertSand(d * (double(radius) + 420.0) + Axis{1.2, 0, 0}, {0, 0, 1},
                         TrackKind::DuneFoxPaw, 0.10f, 0.08f, 1.38f, 420.f);
  tracks.stampDesertSand(d * (double(radius) + 420.0) + Axis{-1.2, 0, 0}, {0, 0, 1},
                         TrackKind::CanyonLizardTailDrag, 0.22f, 0.145f, 1.35f, 420.f);
  int uploaded = tracks.uploadAndBind(eye);
  check(uploaded == 3, "Expected 3 uploaded desert sand tracks");
  check(glGetError() == GL_NO_ERROR, "GL error 0x0 check failed after SSBO bind");

  std::cout << "[PASS] Strict OpenGL 4.6 compile & GPU skin/SSBO upload (GL 0x0, empty logs; samplers: Prop="
            << propSamplers << "/32, Globe=" << globeSamplers << "/32, Watershed="
            << wsSamplers << "/32)\n";

  SDL_GL_DestroyContext(ctx);
  SDL_DestroyWindow(win);
  SDL_Quit();
}


// Desert Batch B: 16/16 cooked catalog, ground-pivoted flora/fauna packages,
// and the sand-bank / canyon-bench gate that keeps new flora off salt crust.
void testBatchBCookedCatalogAndDrylandGating() {
  namespace dz = planet::desert;
  fs::path assets = fs::path(WORLD_DATA_DIR).parent_path() / "assets" / "desert";
  std::ifstream in(assets / "cooked" / "manifest.json");
  check(bool(in), "desert cooked manifest missing");
  std::string manifest((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  size_t slugs = 0;
  for (size_t at = manifest.find("\"slug\": \""); at != std::string::npos;
       at = manifest.find("\"slug\": \"", at + 1))
    ++slugs;
  check(slugs == 16, "desert manifest must list 16 specimens, got " + std::to_string(slugs));

  auto listed = [&](const std::string &slug) {
    return manifest.find("\"slug\": \"" + slug + "\"") != std::string::npos;
  };
  for (size_t k = 0; k < size_t(dz::Soarer); ++k) {
    std::string slug = dz::names[k];
    check(listed(slug), slug + " missing from desert manifest");
    check(fs::exists(assets / "cooked" / (slug + ".pbrbin")), slug + " package missing");
  }
  check(dz::kStaticPropCount == size_t(dz::Soarer) + 1, "static prop count drifted");

  struct Expect {
    const char *slug;
    int axis;
    float metres;
  };
  const Expect batchB[] = {
      {"amber-resin-barrel-succulent", 1, 1.1f}, {"desiccated-saltbush-scrub", 0, 1.6f},
      {"armored-dune-burrower", 2, .95f},        {"carapace-sand-beetle", 2, .14f},
      {"dune-strider-skimmer", 1, 1.1f},         {"sun-crested-desert-reptile", 2, .62f}};
  for (const auto &e : batchB) {
    check(listed(e.slug), std::string(e.slug) + " missing from desert manifest");
    auto pkg = pbr_asset::Package::load(assets / "cooked" / (std::string(e.slug) + ".pbrbin"));
    V3 lo = pkg.boundsLow, hi = pkg.boundsHigh;
    float dims[3] = {hi.x - lo.x, hi.y - lo.y, hi.z - lo.z};
    check(std::abs(dims[e.axis] - e.metres) < 1e-3f * e.metres + 1e-4f,
          std::string(e.slug) + ": scale reference drifted");
    check(std::abs(lo.y) < 1e-4f && std::abs(lo.x + hi.x) < 1e-3f &&
              std::abs(lo.z + hi.z) < 1e-3f,
          std::string(e.slug) + ": pivot is not bottom-center");
    check(pkg.lods.size() == 3 && pkg.textures.size() == 3,
          std::string(e.slug) + ": expected 3 LODs and 3 PBR maps");
  }

  // New flora: sand banks and canyon benches yes; any evaporite no.
  check(dz::drylandFloraGround(.82f, .02f, 0.f), "golden sand bank rejected");
  check(dz::drylandFloraGround(.20f, .55f, .04f), "rocky canyon bench rejected");
  check(!dz::drylandFloraGround(.10f, .00f, .92f), "flat salt crust accepted");
  check(!dz::drylandFloraGround(.70f, .00f, .26f), "salt-crusted shoreline accepted");
  check(!dz::drylandFloraGround(.05f, .40f, .30f), "rocky brine-pan rim accepted");
  check(!dz::drylandFloraGround(.30f, .10f, 0.f), "bare interdune hardpan accepted");
  check(!dz::isFauna(dz::BarrelSucculent) && !dz::isFauna(dz::Saltbush),
        "Batch B flora must stay static props");
  check(dz::swaysInWind(dz::Saltbush) && !dz::swaysInWind(dz::BarrelSucculent),
        "saltbush sways, barrel succulent stays rigid");
  check(!dz::isSandBanked(dz::BarrelSucculent) && !dz::isSandBanked(dz::Saltbush),
        "buff sandstone recolour must not touch green flora");

  // Batch B ground fauna: strict dryland placement hygiene (sand banks & canyon
  // benches above sea/brine level only; zero brine lagoons, salt crust, or underwater).
  check(dz::drylandFaunaGround(.80f, .04f, 0.f, 45.f), "golden dune bank rejected for fauna");
  check(dz::drylandFaunaGround(.18f, .48f, .05f, 80.f), "rocky canyon bench rejected for fauna");
  check(!dz::drylandFaunaGround(.80f, .00f, 0.f, 2.f), "underwater/low-tide bank accepted for fauna");
  check(!dz::drylandFaunaGround(.12f, .00f, .88f, 35.f), "evaporite salt crust accepted for fauna");
  check(!dz::drylandFaunaGround(.65f, .00f, .28f, 35.f), "brine-pan shoreline accepted for fauna");
  check(!dz::drylandFaunaGround(.25f, .10f, 0.f, 35.f), "bare interdune hardpan accepted for fauna");
  for (auto sp : {dz::DuneBurrower, dz::SandBeetle, dz::DuneSkimmer, dz::SunCrestedReptile}) {
    check(dz::isFauna(sp), std::string(dz::names[sp]) + " must be registered as live fauna");
    check(dz::rigKindFor(sp).has_value() && creature::isCookedBatchBFauna(*dz::rigKindFor(sp)),
          std::string(dz::names[sp]) + " missing Batch B rig kind");
    check(dz::extraSink(sp) == 0.f, std::string(dz::names[sp]) + " must not statically sink");
  }
  std::cout << "[PASS] Desert Batch B: 16/16 cooked catalog, bottom-center flora/fauna "
               "packages & salt-free dryland flora/fauna placement gate\n";
}

// An animal out of reach holds its pose and walks on from it, a capped
// warm-up ends where an uncapped one does, and the reach covers everything
// the frame can show of an animal.
void testRestingAnimalsAndSlicedWarmUp() {
  namespace dz = planet::desert;
  using Controller = FaunaController;
  const Axis foot = normalized(Axis{.31, .22, .92}) * (double(radius) + 14.);
  const V3 up = normalized(foot).render();
  const V3 back = unit(cross(up, V3{0.f, 0.f, 1.f}));
  auto ground = [](Axis d) { return 14.f + .4f * float(std::sin(d.x * 3.e5) * std::cos(d.y * 2.e5)); };
  auto sand = [](Axis) { return 1.f; };
  const V3 calm{0.f, 0.f, 0.f};
  const Axis observer = foot + axis(back * 400.f);
  struct Posed {
    std::vector<Matrix> bones;
    Axis foot{};
    std::vector<DesertTrackEvent> tracks;
  };
  auto update = [&](Controller &c, double time) {
    Posed out;
    V3 outUp, outBack;
    c.update(time, foot, up, back, 1.f, 0.f, ground, sand, &observer, &calm, out.bones,
             out.foot, outUp, outBack, &out.tracks);
    return out;
  };
  auto samePose = [](const Posed &a, const Posed &b) {
    if (a.bones.size() != b.bones.size() || a.foot.x != b.foot.x || a.foot.y != b.foot.y ||
        a.foot.z != b.foot.z)
      return false;
    for (size_t i = 0; i < a.bones.size(); ++i)
      for (size_t k = 0; k < 16; ++k)
        if (a.bones[i].e[k] != b.bones[i].e[k])
          return false;
    return true;
  };
  constexpr double start = 40.25, frameDt = 1. / 60.;
  for (auto kind : {DesertRigKind::DesertOryx, DesertRigKind::CanyonLizard, DesertRigKind::DuneFox,
                    DesertRigKind::ArmoredDuneBurrower, DesertRigKind::CarapaceSandBeetle,
                    DesertRigKind::DuneStriderSkimmer,
                    DesertRigKind::SunCrestedDesertReptile}) {
    const std::string name = "desert rig " + std::to_string(int(kind));
    // With no cap the whole warm-up runs in the first update.
    Controller whole(kind, Controller::Mode::Ground, .7f, 2.f);
    Posed wholePose = update(whole, start);
    check(whole.initialized && whole.warmLeft == 0,
          name + ": an uncapped warm-up must finish in one update");

    // A capped animal runs exactly its budget per update and ends in the
    // same pose, bit for bit. Its warm-up leaves no tracks.
    Controller sliced(kind, Controller::Mode::Ground, .7f, 2.f);
    sliced.warmBudget = 0;
    Posed held = update(sliced, start);
    const int warm = sliced.warmLeft;
    check(sliced.initialized && warm >= 28 && warm < 72 && held.tracks.empty(),
          name + ": a budget of 0 must start the rig and hold its whole warm-up");
    check(update(sliced, start).bones.size() == held.bones.size() && sliced.warmLeft == warm,
          name + ": a held warm-up must not run");
    sliced.warmBudget = dz::Layer::streamedWarmTicks;
    Posed slicedPose = held;
    int updates = 0;
    while (sliced.warmLeft > 0) {
      const int before = sliced.warmLeft;
      slicedPose = update(sliced, start);
      ++updates;
      check(sliced.warmLeft == std::max(0, before - dz::Layer::streamedWarmTicks),
            name + ": a capped update must run exactly its budget");
      check(sliced.warmLeft == 0 || slicedPose.tracks.empty(),
            name + ": a warming animal must leave no tracks");
    }
    check(updates == (warm + dz::Layer::streamedWarmTicks - 1) / dz::Layer::streamedWarmTicks,
          name + ": a sliced warm-up must take warm / budget updates");
    check(samePose(slicedPose, wholePose),
          name + ": a sliced warm-up must end in the uncapped pose");
    check(samePose(update(sliced, start + frameDt), update(whole, start + frameDt)),
          name + ": both must step alike once warmed up");

    // Resting holds the rig still, and the next update walks on without a
    // restart: a restart would leave its warm-up waiting under a budget of 0.
    double time = start + frameDt;
    for (int frame = 0; frame < 600; ++frame)
      sliced.rest(time += frameDt);
    check(sliced.initialized && sliced.lastTime == time,
          name + ": a resting rig must follow the scene's clock");
    sliced.warmBudget = 0;
    Posed woken = update(sliced, time += frameDt);
    check(sliced.warmLeft == 0, name + ": waking a rested rig must not restart it");
    const Axis moved = woken.foot - slicedPose.foot;
    check(std::sqrt(inner(moved, moved)) < .5,
          name + ": a rested rig must walk on from where it stood");

    // A jump of the scene's time while it rests restarts it on waking.
    sliced.rest(time + 30.);
    check(!sliced.initialized, name + ": a time jump must restart a resting rig");
    sliced.warmBudget = std::numeric_limits<int>::max();
    update(sliced, time + 30. + frameDt);
    check(sliced.initialized && sliced.warmLeft == 0,
          name + ": a restarted rig must warm up at once with no cap");
  }

  // The reach covers the renderer's cutoff from the centre of the bounds,
  // the 160 m its tracks upload within and the 165 m it is heard within.
  for (float bound : {.02f, .3f, .75f, 1.6f, 4.f, 20.f}) {
    const float drawn = std::clamp(230.f * bound, 140.f, 3000.f);
    const float reach = dz::Layer::faunaReachM(bound);
    check(reach >= drawn + bound + dz::Layer::faunaReachMarginM &&
              reach >= 165.f + bound + dz::Layer::faunaReachMarginM,
          "an animal inside its draw, track or hearing range must stay awake");
    check(reach <= std::max(drawn, 165.f) + bound + dz::Layer::faunaReachMarginM + 1e-3f,
          "the reach must not keep animals awake past what the frame can show");
    check(dz::Layer::faunaReachM(bound, 2400.f) >= 2400.f + bound,
          "an instance's own draw distance must extend its reach");
  }
  // A warming animal is out of sight until its warm-up ends, up to 60 m/s.
  check(dz::Layer::faunaReachMarginM >=
            60.f * float(std::ceil(72. / dz::Layer::streamedWarmTicks)) / 60.f,
        "the reach margin must cover a sliced warm-up");
  std::cout << "[PASS] Desert fauna: resting rigs, sliced warm-up and reach\n";
}

} // namespace

int main() {
  try {
    testSkeletonTopology();
    testDeterministicLocomotionAndBehaviours();
    testProceduralSkinnedMeshes();
    testBatchBCookedSkinningAndLocomotion();
    testSandDuneTracksWindErosionAndWorldSeedDeterminism();
    testAudioTriggerIntegration();
    testStrictOpenGL46ShadersAndGpuUpload();
    testBatchBCookedCatalogAndDrylandGating();
    testRestingAnimalsAndSlicedWarmUp();
    std::cout << "desert_fauna_skeleton_test: ALL PASSED\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}
