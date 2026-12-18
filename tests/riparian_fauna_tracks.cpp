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
using namespace planet::riparian_fauna;
using namespace planet::shore_tracks;
namespace fs = std::filesystem;

void check(bool ok, const std::string &msg) {
  if (!ok)
    throw std::runtime_error("riparian_fauna_tracks_test: " + msg);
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
  check(riparian_detail::finiteV3(f.body.position), label + ": nonfinite body pos");
  for (size_t i = 0; i < pal.size(); ++i) {
    check(riparian_detail::finiteV3(f.joint[i]), label + ": nonfinite joint");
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
  for (size_t k = 0; k < size_t(RiparianRigKind::Count); ++k) {
    auto kind = RiparianRigKind(k);
    const auto &def = riparianSkeletonDef(kind);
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
  std::cout << "[PASS] Stage 2 skeleton definitions (Crab 33j/6L, Wader 24j/2L, Otter 25j/4L <= 48)\n";
}

// Deterministic 5 s (600 ticks @ 120 Hz) gait, grounding, and behaviour tests
void testDeterministicGaitAndGrounding() {
  // Gently sloped wet mudbank & intertidal rock shelf (~9 deg slope + micro-undulation)
  auto bankHeight = [](float x, float z) -> float {
    return 0.14f * x - 0.10f * z + 0.02f * std::sin(x * 1.6f + z * 1.1f);
  };
  auto bankQuery = [&](float x, float z) -> riparian_detail::ShoreSample {
    constexpr float eps = 0.06f;
    float h = bankHeight(x, z);
    float hx = bankHeight(x + eps, z) - bankHeight(x - eps, z);
    float hz = bankHeight(x, z + eps) - bankHeight(x, z - eps);
    return {h, -5.f, cliff_flight::safeUnit({-hx, 2.f * eps, -hz}), false};
  };

  constexpr int ticks = 600; // 5.0 s at 120 Hz

  // 1. Armored Mud-Skitterer Crab: lateral scuttle + pincer threat-raise
  {
    const auto &def = riparianSkeletonDef(RiparianRigKind::ArmoredMudSkittererCrab);
    CoastalCrabDrive dA(0.25f), dB(0.25f);
    CreatureFrame fA{}, fB{};
    dA.initialize(def, fA, bankQuery);
    dB.initialize(def, fB, bankQuery);

    double maxPlantedErr = 0.;
    int plantedSamples = 0, swingSamples = 0;
    float calmClawY = 0.f, threatClawY = 0.f;
    std::vector<Matrix> pal;

    for (int tick = 0; tick < ticks; ++tick) {
      bool threat = tick >= 300;
      Intent intent{};
      intent.desiredFacing = {0, 0, -1};
      intent.desiredVelocity = {threat ? 0.25f : 0.65f, 0.f, 0.f}; // Lateral scuttle!
      dA.setStimulus(threat ? 1.f : 0.f, threat ? 0.35f : 0.f);
      dB.setStimulus(threat ? 1.f : 0.f, threat ? 0.35f : 0.f);

      dA.stepQuery(def, fA, intent, bankQuery);
      dB.stepQuery(def, fB, intent, bankQuery);
      check(frameHash(fA) == frameHash(fB), "Crab non-deterministic at tick " + std::to_string(tick));

      evaluateBonePalette(def, fA, RiparianRigKind::ArmoredMudSkittererCrab, pal,
                          {fA.body.position.x, 0.f, fA.body.position.z});
      validatePalette(def, fA, pal, "crab");

      for (int li = 0; li < 6; ++li) {
        if (fA.feet[size_t(li)].state == FootPhase::Planted) {
          V3 footJ = fA.joint[size_t(def.limbs[size_t(li)].joints[3])];
          double err = std::abs(double(footJ.y) - double(bankHeight(footJ.x, footJ.z)));
          maxPlantedErr = std::max(maxPlantedErr, err);
          ++plantedSamples;
        } else {
          ++swingSamples;
        }
      }
      float clawRelY = fA.joint[29].y - fA.body.position.y;
      if (tick == 200) calmClawY = clawRelY;
      if (tick == 520) threatClawY = std::max(threatClawY, clawRelY);
    }
    check(plantedSamples > 500 && swingSamples > 100, "Crab tripod gait did not cycle");
    check(maxPlantedErr < 0.015, "Crab FABRIK foot grounding error exceeded 1.5 cm: " + std::to_string(maxPlantedErr));
    check(threatClawY > calmClawY + 0.06f, "Crab pincer threat-raise did not elevate claws");
    std::cout << "[PASS] Crab 120 Hz 5s determinism, tripod scuttle, pincer raise (+"
              << (threatClawY - calmClawY) * 100.f << " cm), max foot err "
              << maxPlantedErr * 100. << " cm\n";
  }

  // 2. Estuarine Wader Bird: wading stride + dip-forage + head stabilization + startle wing flap
  {
    const auto &def = riparianSkeletonDef(RiparianRigKind::EstuarineWaderBird);
    EstuarineWaderDrive dA(0.4f), dB(0.4f);
    CreatureFrame fA{}, fB{};
    dA.initialize(def, fA, bankQuery);
    dB.initialize(def, fB, bankQuery);

    double maxPlantedErr = 0.;
    int plantedSamples = 0, swingSamples = 0;
    float uprightHeadY = 0.f, forageHeadY = 10.f;
    float foldedWingX = 0.f, startleWingX = 0.f;
    std::vector<Matrix> pal;

    for (int tick = 0; tick < ticks; ++tick) {
      bool wading = tick < 220;
      bool foraging = tick >= 220 && tick < 420;
      bool startled = tick >= 420;
      Intent intent{};
      intent.desiredFacing = {0, 0, -1};
      intent.desiredVelocity = {0.f, 0.f, wading ? -0.65f : 0.f};
      dA.setTargets(foraging ? 1.f : 0.f, startled ? 1.f : 0.f, 0.25f);
      dB.setTargets(foraging ? 1.f : 0.f, startled ? 1.f : 0.f, 0.25f);

      dA.stepQuery(def, fA, intent, bankQuery);
      dB.stepQuery(def, fB, intent, bankQuery);
      check(frameHash(fA) == frameHash(fB), "Wader non-deterministic at tick " + std::to_string(tick));

      evaluateBonePalette(def, fA, RiparianRigKind::EstuarineWaderBird, pal,
                          {fA.body.position.x, 0.f, fA.body.position.z});
      validatePalette(def, fA, pal, "wader");

      for (int li = 0; li < 2; ++li) {
        if (fA.feet[size_t(li)].state == FootPhase::Planted) {
          V3 footJ = fA.joint[size_t(def.limbs[size_t(li)].joints[3])];
          double err = std::abs(double(footJ.y) - double(bankHeight(footJ.x, footJ.z)));
          maxPlantedErr = std::max(maxPlantedErr, err);
          ++plantedSamples;
        } else {
          ++swingSamples;
        }
      }
      float headRelY = fA.joint[6].y - fA.body.position.y;
      float wingTipSpread = std::abs(fA.joint[15].x - fA.body.position.x);
      if (tick == 120) {
        uprightHeadY = headRelY;
        foldedWingX = wingTipSpread;
      }
      if (foraging && tick > 320)
        forageHeadY = std::min(forageHeadY, headRelY);
      if (startled && tick > 480)
        startleWingX = std::max(startleWingX, wingTipSpread);
    }
    check(plantedSamples > 200 && swingSamples > 30, "Wader bipedal wading stride did not cycle");
    check(maxPlantedErr < 0.015, "Wader FABRIK foot grounding error exceeded 1.5 cm: " + std::to_string(maxPlantedErr));
    check(uprightHeadY - forageHeadY > 0.14f, "Wader dip-forage did not lower neck/beak");
    check(startleWingX > foldedWingX + 0.18f, "Wader startle wing flap did not spread wings");
    std::cout << "[PASS] Wader 120 Hz 5s determinism, dip-forage (-"
              << (uprightHeadY - forageHeadY) * 100.f << " cm), wing spread (+"
              << (startleWingX - foldedWingX) * 100.f << " cm), max foot err "
              << maxPlantedErr * 100. << " cm\n";
  }

  // 3. Amphibious Creek Otter: shallow-water swim undulation -> mudbank bounding transition
  {
    const auto &def = riparianSkeletonDef(RiparianRigKind::AmphibiousCreekOtter);
    // Waterline at z = -1.5 m: deeper water for z > -1.5, rising mudbank for z < -1.5!
    auto amphQuery = [](float x, float z) -> riparian_detail::ShoreSample {
      float gY = -0.22f * (z + 1.5f) + 0.015f * std::sin(x * 1.3f);
      float wY = 0.f;
      V3 nrm = cliff_flight::safeUnit({0.f, 1.f, 0.22f});
      return {gY, wY, nrm, false};
    };

    AmphibiousOtterDrive dA(0.15f), dB(0.15f);
    CreatureFrame fA{}, fB{};
    dA.initialize(def, fA, amphQuery, {0.f, 0.f, 0.8f}, {0, 0, -1});
    dB.initialize(def, fB, amphQuery, {0.f, 0.f, 0.8f}, {0, 0, -1});

    float startSwim = dA.swimAmount();
    float endSwim = 1.f;
    float minTailLat = 1e9f, maxTailLat = -1e9f;
    double maxLandErr = 0.;
    int landPlanted = 0;
    std::vector<Matrix> pal;

    for (int tick = 0; tick < ticks; ++tick) {
      Intent intent{};
      intent.desiredFacing = {0, 0, -1};
      intent.desiredVelocity = {0.f, 0.f, -0.95f}; // Swim ashore onto mudbank!
      dA.setTargets(0.f, 0.2f, 0.1f, 0.f);
      dB.setTargets(0.f, 0.2f, 0.1f, 0.f);

      dA.stepQuery(def, fA, intent, amphQuery);
      dB.stepQuery(def, fB, intent, amphQuery);
      check(frameHash(fA) == frameHash(fB), "Otter non-deterministic at tick " + std::to_string(tick));

      evaluateBonePalette(def, fA, RiparianRigKind::AmphibiousCreekOtter, pal,
                          {fA.body.position.x, 0.f, fA.body.position.z});
      validatePalette(def, fA, pal, "otter");

      if (dA.swimAmount() > 0.6f) {
        float lat = fA.joint[8].x - fA.body.position.x;
        minTailLat = std::min(minTailLat, lat);
        maxTailLat = std::max(maxTailLat, lat);
      }
      if (dA.swimAmount() < 0.05f) {
        for (int li = 0; li < 4; ++li) {
          if (fA.feet[size_t(li)].state == FootPhase::Planted) {
            V3 footJ = fA.joint[size_t(def.limbs[size_t(li)].joints[3])];
            float gY = amphQuery(footJ.x, footJ.z).groundY;
            maxLandErr = std::max(maxLandErr, std::abs(double(footJ.y) - double(gY)));
            ++landPlanted;
          }
        }
      }
    }
    endSwim = dA.swimAmount();
    check(startSwim > 0.85f && endSwim < 0.05f,
          "Otter did not transition smoothly from swimming (" + std::to_string(startSwim) +
              ") to land (" + std::to_string(endSwim) + ")");
    check((maxTailLat - minTailLat) > 0.08f, "Otter tail did not undulate while swimming");
    check(landPlanted > 100 && maxLandErr < 0.015,
          "Otter land FABRIK paw grounding exceeded 1.5 cm: " + std::to_string(maxLandErr));
    std::cout << "[PASS] Otter 120 Hz 5s determinism, swim->land (" << startSwim << "->" << endSwim
              << "), tail sweep " << (maxTailLat - minTailLat) * 100.f << " cm, max paw err "
              << maxLandErr * 100. << " cm\n";
  }
}

void testCookedAssetSkinBinding(const fs::path &repoRoot) {
  struct Spec {
    const char *slug;
    RiparianRigKind kind;
  };
  constexpr std::array<Spec, 3> specs{{
      {"armored-mud-skitterer-crab", RiparianRigKind::ArmoredMudSkittererCrab},
      {"estuarine-wader-bird", RiparianRigKind::EstuarineWaderBird},
      {"amphibious-creek-otter", RiparianRigKind::AmphibiousCreekOtter},
  }};
  for (const auto &sp : specs) {
    fs::path p = repoRoot / "assets/riparian-coast/cooked" / (std::string(sp.slug) + ".pbrbin");
    auto pkg = pbr_asset::Package::load(p);
    check(pkg.lods.size() == 3, std::string(sp.slug) + ": expected 3 LODs");
    check(!pkg.hasSkinning(), std::string(sp.slug) + ": cooked .pbrbin must remain unmodified on disk");

    bindPackageSkin(pkg, sp.kind);
    const auto &def = riparianSkeletonDef(sp.kind);
    check(pkg.bones.size() == def.joints.size(), std::string(sp.slug) + ": bone count mismatch");
    check(pkg.skinVertices.size() == pkg.vertices.size(), std::string(sp.slug) + ": skin vertex count mismatch");

    for (size_t i = 0; i < pkg.skinVertices.size(); ++i) {
      const auto &sv = pkg.skinVertices[i];
      float sum = sv.weights[0] + sv.weights[1] + sv.weights[2] + sv.weights[3];
      check(std::abs(sum - 1.f) < 1e-4f, std::string(sp.slug) + ": unnormalized skin weights");
      for (int k = 0; k < 4; ++k) {
        check(sv.joints[k] < pkg.bones.size(), std::string(sp.slug) + ": bone index out of range");
        check(sv.weights[k] >= 0.f && sv.weights[k] <= 1.0001f, std::string(sp.slug) + ": invalid weight");
      }
    }
    // Verify smooth cofactor normal transform stays unit-length under posed palette
    CreatureFrame f{};
    auto flatQ = [](float, float) -> riparian_detail::ShoreSample { return {0.f, -5.f, {0, 1, 0}, false}; };
    if (sp.kind == RiparianRigKind::ArmoredMudSkittererCrab) {
      CoastalCrabDrive d;
      d.setStimulus(1.f, 0.3f);
      d.initialize(def, f, flatQ);
      for (int i = 0; i < 60; ++i)
        d.stepQuery(def, f, {{0.4f, 0, 0}, {0, 0, -1}}, flatQ);
    } else if (sp.kind == RiparianRigKind::EstuarineWaderBird) {
      EstuarineWaderDrive d;
      d.setTargets(0.f, 1.f, 0.2f);
      d.initialize(def, f, flatQ);
      for (int i = 0; i < 60; ++i)
        d.stepQuery(def, f, {{0, 0, -0.4f}, {0, 0, -1}}, flatQ);
    } else {
      AmphibiousOtterDrive d;
      d.initialize(def, f, flatQ);
      for (int i = 0; i < 60; ++i)
        d.stepQuery(def, f, {{0, 0, -0.6f}, {0, 0, -1}}, flatQ);
    }
    std::vector<Matrix> pal;
    evaluateBonePalette(def, f, sp.kind, pal, {f.body.position.x, 0.f, f.body.position.z});
    for (size_t i = 0; i < pkg.vertices.size(); i += 19) {
      const auto &v = pkg.vertices[i];
      const auto &sv = pkg.skinVertices[i];
      Matrix skin{};
      for (int k = 0; k < 4; ++k) {
        const auto &bm = pal[sv.joints[k]];
        for (int e = 0; e < 16; ++e)
          skin.e[size_t(e)] += bm.e[size_t(e)] * sv.weights[k];
      }
      V3 pDef = transformPoint(skin, v.pos);
      V3 nDef = cofactorNormal(skin, v.normal);
      check(riparian_detail::finiteV3(pDef) && riparian_detail::finiteV3(nDef) &&
                dot(nDef, nDef) > 1e-6f,
            std::string(sp.slug) + ": degenerate skinned vertex/normal");
    }
    std::cout << "[PASS] In-memory anatomical skinning validated across 3 LODs for "
              << sp.slug << " (" << pkg.vertices.size() << " verts, " << pkg.bones.size() << " bones)\n";
  }
}

void testTrackStampingAndTidalWashAway() {
  TrackSystem sys;
  Axis pole{0, 1, 0};
  Axis east{1, 0, 0};
  Axis north{0, 0, 1};
  auto pt = [&](double x, double z, double alt) -> Axis {
    Axis d = normalized(pole + east * (x / double(radius)) + north * (z / double(radius)));
    return d * (double(radius) + alt);
  };

  // Stamp all 6 track kinds: dry upper mud (alt 1.4 m) and low tidal sand (alt 0.10 m)
  check(sys.stamp(pt(0.0, 0.0, 1.4), {0, 0, 1}, TrackKind::HumanBoot, 0.18f, 0.09f, 1.2f, 1.4f, 0.0f),
        "HumanBoot stamp failed");
  check(sys.stamp(pt(1.0, 0.0, 1.4), {0, 0, 1}, TrackKind::SurveyBikeTire, 0.25f, 0.11f, 1.3f, 1.4f, 0.0f),
        "SurveyBikeTire stamp failed");
  check(sys.stamp(pt(2.0, 0.0, 1.4), {0, 0, 1}, TrackKind::CliffRunnerPaw, 0.16f, 0.11f, 1.2f, 1.4f, 0.0f),
        "CliffRunnerPaw stamp failed");
  check(sys.stamp(pt(0.0, 2.0, 0.10), {0, 0, 1}, TrackKind::WaderBirdPrint, 0.14f, 0.10f, 1.1f, 0.10f, 0.0f),
        "WaderBirdPrint stamp failed");
  check(sys.stamp(pt(1.0, 2.0, 0.10), {0, 0, 1}, TrackKind::OtterWebbedPaw, 0.14f, 0.11f, 1.2f, 0.10f, 0.0f),
        "OtterWebbedPaw stamp failed");
  check(sys.stamp(pt(2.0, 2.0, 0.10), {1, 0, 0}, TrackKind::CrabScuttleMark, 0.18f, 0.13f, 1.1f, 0.10f, 0.0f),
        "CrabScuttleMark stamp failed");
  // Out-of-shoreline-band high dry cliff should be rejected
  check(!sys.stamp(pt(5.0, 5.0, 25.0), {0, 0, 1}, TrackKind::HumanBoot, 0.18f, 0.09f, 1.0f, 25.0f, 0.0f),
        "High dry terrain (>3.8 m above water) should not accept shore mud tracks");
  check(sys.count() == 6, "Expected 6 active tracks");

  // Simulate incoming tide rising to +0.55 m (submerges the 0.10 m intertidal prints,
  // leaves the 1.4 m upper mudbank tracks dry) for 8 seconds!
  int totalWashed = 0;
  for (int i = 0; i < 80; ++i) {
    totalWashed += sys.step(0.1, double(i) * 0.1, [](Axis, double) { return 0.55f; });
  }
  check(totalWashed >= 60, "Expected intertidal tracks to undergo tidal wash-away");

  float upperStrength = 0.f;
  float submergedStrength = 0.f;
  for (const auto &r : sys.tracks()) {
    if (r.groundAlt > 1.0f)
      upperStrength = std::max(upperStrength, r.strength);
    else
      submergedStrength = std::max(submergedStrength, r.strength);
  }
  check(upperStrength > 0.90f, "Upper mudbank tracks decayed too rapidly: " + std::to_string(upperStrength));
  check(submergedStrength < 0.08f, "Tide-submerged coastal tracks did not wash away quickly: " + std::to_string(submergedStrength));

  // Ring-buffer cap stability: stamp 320 tracks and verify cap <= kMaxTracks
  for (int i = 0; i < 320; ++i) {
    sys.stamp(pt(double(i) * 0.6, 10.0, 0.8), {1, 0, 0}, TrackKind::HumanBoot, 0.18f, 0.09f, 1.0f, 0.8f, 0.0f);
  }
  check(sys.count() <= kMaxTracks, "Track ring buffer exceeded kMaxTracks");
  std::cout << "[PASS] Shore tracks stamping, dry persistence (" << upperStrength
            << "), accelerated tidal wash-away (" << submergedStrength << "), cap <= " << kMaxTracks << "\n";
}

// A track reads the sea ten times a second on its own phase and holds the
// wash rate between readings. Under a steady sea that must not change the
// decay, and a rising sea must still reach every track within one period.
void testTrackWashReadings() {
  Axis pole{0, 1, 0};
  Axis east{1, 0, 0};
  Axis north{0, 0, 1};
  auto pt = [&](double x, double z, double alt) -> Axis {
    Axis d = normalized(pole + east * (x / double(radius)) + north * (z / double(radius)));
    return d * (double(radius) + alt);
  };
  auto shore = [&](TrackSystem &sys) {
    for (int i = 0; i < 48; ++i)
      check(sys.stamp(pt(double(i) * 0.6, 0.0, 0.10), {0, 0, 1}, TrackKind::HumanBoot,
                      0.28f, 0.12f, 1.0f, 0.10f, 0.0f),
            "intertidal stamp failed");
  };
  const double dt = 1. / 60.;
  const int steps = 120, tracks = 48;

  TrackSystem steady;
  shore(steady);
  std::vector<int> readings(steps, 0);
  for (int i = 0; i < steps; ++i)
    steady.step(dt, double(i) * dt, [&](Axis, double) {
      ++readings[size_t(i)];
      return 0.55f;
    });
  int total = 0, busiest = 0;
  for (int i = 1; i < steps; ++i) {
    total += readings[size_t(i)];
    busiest = std::max(busiest, readings[size_t(i)]);
  }
  check(readings[0] == tracks, "a new track must read the sea on its first step");
  check(total >= tracks * 18 && total <= tracks * 21,
        "tracks must read the sea ten times a second, got " + std::to_string(total));
  check(busiest <= tracks / 2,
        "readings must spread over the frames, busiest frame took " + std::to_string(busiest));
  // 0.0055 base decay plus the full 0.80 wash of a print half a metre under.
  const float expected = std::exp(-(0.0055f + 0.80f) * float(steps * dt));
  for (const auto &r : steady.tracks())
    check(std::abs(r.strength - expected) < 2e-3f,
          "held wash rate changed the decay under a steady sea: " + std::to_string(r.strength));

  TrackSystem rising;
  shore(rising);
  auto tide = [](Axis, double t) { return t < 1. ? -1.f : 0.55f; };
  int i = 0;
  for (; double(i) * dt < 1.; ++i)
    rising.step(dt, double(i) * dt, tide);
  for (const auto &r : rising.tracks())
    check(r.washAccumulator == 0.f, "a dry track must not wash");
  for (; double(i) * dt < 1.12; ++i)
    rising.step(dt, double(i) * dt, tide);
  for (const auto &r : rising.tracks())
    check(r.washAccumulator > 0.f, "the rising sea must reach every track within one period");

  // A cut back in time invalidates every held reading.
  int afterCut = 0;
  rising.step(dt, 0.25, [&](Axis, double) {
    ++afterCut;
    return -1.f;
  });
  check(afterCut == tracks, "a cut back in time must read the sea again");
  std::cout << "[PASS] Shore tracks hold wash readings: " << total << " readings over "
            << steps << " steps for " << tracks << " tracks, busiest frame " << busiest << "\n";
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

void testOpenGL46ShadersAndGpuUpload(const fs::path &repoRoot) {
  if (!SDL_Init(SDL_INIT_VIDEO)) {
    std::cout << "[SKIP] No display/video for headless GL check\n";
    return;
  }
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 6);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
  SDL_Window *win = SDL_CreateWindow("riparian_fauna_tracks_test", 128, 128,
                                     SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
  check(win != nullptr, "Failed to create hidden GL 4.6 window");
  SDL_GLContext ctx = SDL_GL_CreateContext(win);
  check(ctx != nullptr, "Failed to create GL 4.6 context");
  glewExperimental = GL_TRUE;
  auto glewErr = glewInit();
  check(glewErr == GLEW_OK || glCreateShader != nullptr, "glewInit failed");
  while (glGetError() != GL_NO_ERROR) {}

  // 1. Compile PropRenderer skinned shader (with cofactor normal + Gram-Schmidt tangent)
  Program propProg(propVertexSource.c_str(), propFragmentSource.c_str());
  int propSamplers = countActiveFragmentSamplers(propProg.id);
  check(propSamplers <= 32, "PropRenderer active samplers exceeded 32: " + std::to_string(propSamplers));
  check(glGetError() == GL_NO_ERROR, "GL error after PropRenderer compile");

  // 2. Compile Watershed terrain shader with shoreTracksGLSL
  Program watershedProg(
      watershed::terrainVertexSource(true).c_str(),
      watershed::terrainFragmentSource(true, watershedLightingGLSL.c_str(), true).c_str());
  int wsSamplers = countActiveFragmentSamplers(watershedProg.id);
  check(wsSamplers <= 32, "Watershed active samplers exceeded 32: " + std::to_string(wsSamplers));
  check(glGetError() == GL_NO_ERROR, "GL error after Watershed compile");

  // 3. Compile Globe surface shader with shoreTracksGLSL
  std::string globeFrag = globeFragmentSource("");
  Program globeProg(globeVertex.c_str(), globeFrag.c_str());
  int globeSamplers = countActiveFragmentSamplers(globeProg.id);
  check(globeSamplers <= 32, "Globe active samplers exceeded 32: " + std::to_string(globeSamplers));
  check(glGetError() == GL_NO_ERROR, "GL error after Globe compile");

  // 4. Upload all 3 in-memory skinned .pbrbin fauna assets to GPU + bone palette + track SSBO
  constexpr std::array<std::pair<const char *, RiparianRigKind>, 3> fauna{{
      {"armored-mud-skitterer-crab", RiparianRigKind::ArmoredMudSkittererCrab},
      {"estuarine-wader-bird", RiparianRigKind::EstuarineWaderBird},
      {"amphibious-creek-otter", RiparianRigKind::AmphibiousCreekOtter},
  }};
  for (auto [slug, kind] : fauna) {
    fs::path p = repoRoot / "assets/riparian-coast/cooked" / (std::string(slug) + ".pbrbin");
    auto upload = pbr_asset::PreparedUpload::read(p);
    bindPackageSkin(upload.package, kind);
    pbr_asset::GpuAsset gpu(std::move(upload));
    check(gpu.pkg.hasSkinning() && !gpu.pkg.skinVertices.empty(),
          std::string(slug) + ": missing GPU skin stream");
    check(glGetError() == GL_NO_ERROR, std::string(slug) + ": GL error on GpuAsset upload");
  }

  TrackSystem tracks;
  Axis eye{0, double(radius) + 2.0, 0};
  tracks.stamp(Axis{0, double(radius) + 0.5, 2.0}, {0, 0, 1}, TrackKind::HumanBoot,
               0.18f, 0.09f, 1.2f, 0.5f, 0.0f);
  int uploaded = tracks.uploadAndBind(eye);
  check(uploaded == 1, "Expected 1 uploaded shore track");
  check(glGetError() == GL_NO_ERROR, "GL error after shore track SSBO upload");

  std::cout << "[PASS] Live OpenGL 4.6 compile & GPU skin/SSBO upload (GL 0x0; samplers: Prop="
            << propSamplers << "/32, Watershed=" << wsSamplers << "/32, Globe=" << globeSamplers << "/32)\n";

  SDL_GL_DestroyContext(ctx);
  SDL_DestroyWindow(win);
  SDL_Quit();
}

} // namespace

int main(int argc, char **argv) {
  try {
    fs::path repoRoot = argc > 1 ? fs::path(argv[1]) : fs::current_path();
    testSkeletonDefinitions();
    testDeterministicGaitAndGrounding();
    testCookedAssetSkinBinding(repoRoot);
    testTrackStampingAndTidalWashAway();
    testTrackWashReadings();
    testOpenGL46ShadersAndGpuUpload(repoRoot);
    std::cout << "riparian_fauna_tracks_test: ALL PASSED\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}
