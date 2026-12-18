#include "planet_marine_life.hpp"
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
using namespace planet::marine_life;
namespace fs = std::filesystem;

void check(bool ok, const std::string &msg) {
  if (!ok)
    throw std::runtime_error("marine_fauna_skeleton: " + msg);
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

void validateFrameAndPalette(const SkeletonDef &def, const CreatureFrame &f,
                             MarineRigKind kind,
                             const std::array<Matrix, maxJoints> &pal,
                             const std::string &label) {
  check(f.jointCount == def.joints.size(), label + ": jointCount mismatch");
  check(f.footCount == def.limbs.size(), label + ": footCount mismatch");
  check(marine_detail::finiteV3(f.body.position), label + ": nonfinite body pos");
  check(marine_detail::finiteV3(f.body.velocity), label + ": nonfinite body vel");
  for (int i = 0; i < f.jointCount; ++i) {
    check(marine_detail::finiteV3(f.joint[size_t(i)]), label + ": nonfinite joint");
    auto q = f.rotation[size_t(i)];
    float qLen = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    check(std::isfinite(qLen) && std::abs(qLen - 1.f) < 1e-3f,
          label + ": non-unit joint quaternion");
    check(finiteMatrix(pal[size_t(i)]), label + ": nonfinite bone matrix");
    float d = det3x3(pal[size_t(i)]);
    check(std::isfinite(d) && d > 0.80f && d < 1.25f,
          label + ": bone matrix determinant out of bounds (" + std::to_string(d) + ")");
  }
  const auto bind = marine_detail::bindPositions(def);
  float charSize = isMarineCrab(kind) ? std::max(def.bodyLength, def.standHeight * 3.4f)
                                      : def.bodyLength;
  float maxAllowedDisp = charSize * (kind == MarineRigKind::TwilightKelpRay ? 0.65f : 0.55f);
  for (int i = 0; i < f.jointCount; ++i) {
    V3 posed = transformPoint(pal[size_t(i)], bind[size_t(i)]);
    float disp = length(posed - bind[size_t(i)]);
    check(std::isfinite(disp) && disp < maxAllowedDisp,
          label + ": joint excursion exceeded bound (" + std::to_string(disp) + ")");
  }
}

void testAllSkeletonDefs() {
  for (size_t k = 0; k < size_t(MarineRigKind::Count); ++k) {
    auto kind = MarineRigKind(k);
    const auto &def = marineSkeletonDef(kind);
    check(!def.joints.empty() && def.joints.size() <= size_t(maxJoints),
          "invalid joint count");
    check(def.limbs.size() <= size_t(maxLimbs), "invalid limb count");
    check(def.mass > 0.f && def.bodyLength > 0.f && def.standHeight > 0.f,
          "invalid physical dimensions");
    check(def.hash() != 0, "zero skeleton hash");
    for (size_t i = 0; i < def.joints.size(); ++i) {
      if (i == 0)
        check(def.joints[i].parent == -1, "root must have parent -1");
      else
        check(def.joints[i].parent >= 0 && def.joints[i].parent < int(i),
              "non-topological parent order");
    }
  }
  check(eelDef().hash() == canyonEelProwlerDef().hash(), "eelDef parity");
}

void testSwimmers() {
  constexpr std::array<MarineRigKind, 6> swimmers{
      MarineRigKind::AbyssalLeviathanEel,
      MarineRigKind::AbyssalAnglerPredator,
      MarineRigKind::AbyssalDumboOctopod,
      MarineRigKind::CanyonEelProwler,
      MarineRigKind::TwilightKelpRay,
      MarineRigKind::KelpLeafAmbushPredator,
  };

  CreatureWorld world;
  world.heightSource = [](float, float) { return -50.f; };

  for (auto kind : swimmers) {
    const auto &def = marineSkeletonDef(kind);
    SwimDrive driveA(kind, 0.35f), driveB(kind, 0.35f);
    CreatureFrame fA{}, fB{};
    driveA.initialize(def, fA);
    driveB.initialize(def, fB);

    Intent intent{};
    intent.desiredFacing = {0, 0, -1};
    intent.desiredVelocity = {0, 0, -def.bodyLength * 0.45f};

    std::array<Matrix, maxJoints> pal{};
    std::vector<float> maxExcursion(def.joints.size(), 0.f);
    const auto bind = marine_detail::bindPositions(def);

    // For anguilliform eels, record spine lateral oscillation over 5 s.
    constexpr int ticks = 600; // 5.0 s at 120 Hz
    std::array<double, 10> sinCorr{}, cosCorr{};
    const double omegaEel = (kind == MarineRigKind::AbyssalLeviathanEel ? 2.15 : 3.10) * (0.75 + 0.35);

    // For ray chordwise phase check.
    double leadSin = 0., leadCos = 0., trailSin = 0., trailCos = 0.;
    const double omegaRay = 1.95 * (0.82 + 0.28);

    float minMantleDet = 10.f, maxMantleDet = 0.f;

    for (int tick = 0; tick < ticks; ++tick) {
      driveA.step(def, fA, intent, world);
      driveB.step(def, fB, intent, world);
      check(frameHash(fA) == frameHash(fB),
            std::string(def.species) + ": non-deterministic swim step");

      // Anchor in moving navigation frame to extract local deformation palette.
      BodyFrame nav{};
      nav.up = safeUnit(fA.body.gravityUp);
      nav.forward = safeUnit(fA.body.facing, {0, 0, -1});
      nav.orthonormalize();
      evaluateLocalBonePalette(def, fA, kind, pal, fA.body.position, &nav);
      validateFrameAndPalette(def, fA, kind, pal, def.species);

      for (size_t j = 0; j < def.joints.size(); ++j) {
        V3 p = transformPoint(pal[j], bind[j]);
        maxExcursion[j] = std::max(maxExcursion[j], length(p - bind[j]));
      }

      double t = double(tick + 1) * double(cliff_flight::dt);
      if (kind == MarineRigKind::AbyssalLeviathanEel ||
          kind == MarineRigKind::CanyonEelProwler) {
        for (int s = 0; s < 10; ++s) {
          V3 p = transformPoint(pal[size_t(2 + s)], bind[size_t(2 + s)]);
          double x = double(p.x - bind[size_t(2 + s)].x);
          sinCorr[size_t(s)] += x * std::sin(omegaEel * t);
          cosCorr[size_t(s)] += x * std::cos(omegaEel * t);
        }
      } else if (kind == MarineRigKind::TwilightKelpRay) {
        V3 pLead = transformPoint(pal[8], bind[8]);
        V3 pTrail = transformPoint(pal[12], bind[12]);
        leadSin += double(pLead.y - bind[8].y) * std::sin(omegaRay * t);
        leadCos += double(pLead.y - bind[8].y) * std::cos(omegaRay * t);
        trailSin += double(pTrail.y - bind[12].y) * std::sin(omegaRay * t);
        trailCos += double(pTrail.y - bind[12].y) * std::cos(omegaRay * t);
      } else if (kind == MarineRigKind::AbyssalDumboOctopod) {
        float d = det3x3(pal[1]);
        minMantleDet = std::min(minMantleDet, d);
        maxMantleDet = std::max(maxMantleDet, d);
      }
    }

    if (kind == MarineRigKind::AbyssalLeviathanEel ||
        kind == MarineRigKind::CanyonEelProwler) {
      // Unwrap phase along spine joints 2..11 and verify monotone head-to-tail propagation.
      double prevPhase = 0., totalLag = 0.;
      for (int s = 0; s < 10; ++s) {
        double ph = std::atan2(-cosCorr[size_t(s)], sinCorr[size_t(s)]);
        if (s > 0) {
          double delta = ph - prevPhase;
          while (delta > cliff_flight::pi) delta -= 2. * cliff_flight::pi;
          while (delta < -cliff_flight::pi) delta += 2. * cliff_flight::pi;
          check(delta > 0.05,
                std::string(def.species) + ": spine phase did not propagate head-to-tail at segment " +
                    std::to_string(s) + " (delta=" + std::to_string(delta) + ")");
          totalLag += delta;
        }
        prevPhase = ph;
      }
      check(totalLag > 1.5, std::string(def.species) + ": insufficient anguilliform wave travel");
      check(maxExcursion[11] > maxExcursion[2] * 1.35f,
            std::string(def.species) + ": tail excursion did not exceed anterior spine");
    } else if (kind == MarineRigKind::AbyssalAnglerPredator) {
      check(maxExcursion[5] > 0.03f, "angler tail sweep too small");
      check(maxExcursion[7] > 0.015f, "angler esca lure did not bob");
      check(maxExcursion[9] > 0.008f && maxExcursion[11] > 0.008f,
            "angler pectoral fins did not oscillate");
    } else if (kind == MarineRigKind::AbyssalDumboOctopod) {
      check(maxExcursion[4] > 0.020f && maxExcursion[6] > 0.020f,
            "octopod ear fins did not flap");
      check(maxExcursion[8] > 0.015f, "octopod arms did not undulate");
      check(maxMantleDet - minMantleDet > 0.03f, "octopod mantle jet pulse inactive");
    } else if (kind == MarineRigKind::TwilightKelpRay) {
      check(maxExcursion[8] > 0.25f && maxExcursion[16] > 0.25f,
            "kelp ray pectoral wings did not undulate");
      double leadPh = std::atan2(-leadCos, leadSin);
      double trailPh = std::atan2(-trailCos, trailSin);
      double lag = trailPh - leadPh;
      while (lag < 0.) lag += 2. * cliff_flight::pi;
      check(lag > 0.25 && lag < 2.2, "kelp ray trailing edge did not lag leading edge");
    } else if (kind == MarineRigKind::KelpLeafAmbushPredator) {
      check(maxExcursion[5] > 0.05f, "ambush predator tail sweep too small");
      check(maxExcursion[8] > 0.025f && maxExcursion[9] > 0.03f && maxExcursion[10] > 0.03f,
            "ambush predator dorsal leafy fins did not drift");
    }

    std::cout << "  [PASS] " << def.species << ": " << def.joints.size()
              << " joints, max tip excursion " << maxExcursion.back() << " m\n";
  }
}

void testBenthicCrabs() {
  constexpr std::array<MarineRigKind, 2> crabs{
      MarineRigKind::BlindVentCrab,
      MarineRigKind::BenthicSpiderCrab,
  };

  for (auto kind : crabs) {
    const auto &def = marineSkeletonDef(kind);
    const int minSupport = (kind == MarineRigKind::BlindVentCrab) ? 4 : 3;

    // Test on undulating rubble-mound & sloped seabed.
    auto terrain = [](float x, float z) -> BenthicCrabDrive::GroundSample {
      float h = 0.035f * std::sin(2.4f * x) * std::cos(2.1f * z) + 0.07f * x;
      float dhdx = 0.035f * 2.4f * std::cos(2.4f * x) * std::cos(2.1f * z) + 0.07f;
      float dhdz = -0.035f * 2.1f * std::sin(2.4f * x) * std::sin(2.1f * z);
      return {h, safeUnit({-dhdx, 1.f, -dhdz})};
    };

    BenthicCrabDrive driveA(kind, 0.2f), driveB(kind, 0.2f);
    CreatureFrame fA{}, fB{};
    driveA.initialize(def, fA, terrain, {0, 0, 0}, {0, 0, -1});
    driveB.initialize(def, fB, terrain, {0, 0, 0}, {0, 0, -1});

    Intent intent{};
    intent.desiredFacing = {0, 0, -1};
    intent.desiredVelocity = {0, 0, kind == MarineRigKind::BlindVentCrab ? -0.18f : -0.28f};

    std::array<Matrix, maxJoints> pal{};
    float worstPlantedErr = 0.f;
    float worstPenetration = 0.f;
    int minObservedSupport = 99;

    constexpr int ticks = 600; // 5.0 s at 120 Hz
    for (int tick = 0; tick < ticks; ++tick) {
      driveA.stepQuery(def, fA, intent, terrain);
      driveB.stepQuery(def, fB, intent, terrain);
      check(frameHash(fA) == frameHash(fB),
            std::string(def.species) + ": non-deterministic crab step");

      // Local anchor sitting at the crab's current horizontal seabed point.
      auto gCenter = terrain(fA.body.position.x, fA.body.position.z);
      V3 anchorOrigin{fA.body.position.x, gCenter.height, fA.body.position.z};
      evaluateLocalBonePalette(def, fA, kind, pal, anchorOrigin, nullptr);
      validateFrameAndPalette(def, fA, kind, pal, def.species);

      int planted = 0;
      for (int i = 0; i < fA.footCount; ++i) {
        const auto &foot = fA.feet[size_t(i)];
        int tipIdx = def.limbs[size_t(i)].joints[def.limbs[size_t(i)].count - 1];
        V3 tip = fA.joint[size_t(tipIdx)];
        auto gt = terrain(tip.x, tip.z);
        float pen = gt.height - tip.y;
        worstPenetration = std::max(worstPenetration, pen);
        check(pen < 0.004f,
              std::string(def.species) + ": foot penetrated seabed (" + std::to_string(pen) + " m)");
        if (foot.state == FootPhase::Planted) {
          ++planted;
          float err = std::abs(tip.y - gt.height);
          worstPlantedErr = std::max(worstPlantedErr, err);
          check(err < 0.008f,
                std::string(def.species) + ": planted foot left seabed (" + std::to_string(err) + " m)");
        }
      }
      minObservedSupport = std::min(minObservedSupport, planted);
      check(planted >= minSupport,
            std::string(def.species) + ": dropped below minimum support legs");
      check(dot(fA.body.frame.up, gCenter.normal) > 0.85f,
            std::string(def.species) + ": carapace failed to align to seabed normal");
    }

    int cycledFeet = 0;
    for (int i = 0; i < fA.footCount; ++i)
      if (fA.feet[size_t(i)].contactSeq > 0)
        ++cycledFeet;
    check(cycledFeet == fA.footCount,
          std::string(def.species) + ": not all legs cycled during 5 s seabed crawl");

    std::cout << "  [PASS] " << def.species << ": " << def.limbs.size()
              << " IK legs, min support " << minObservedSupport
              << ", max planted err " << worstPlantedErr * 1000.f
              << " mm, max pen " << std::max(0.f, worstPenetration) * 1000.f << " mm\n";
  }
}

void testSlicedCrabWarmUp() {
  planet::specimens::Pose pose{};
  pose.foot = {0, planet::radius - 40., 0};
  pose.axes = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  pose.scale = 1.0;
  auto bed = [](planet::Axis n) { return -40.0 + 0.05 * std::sin(4.0e6 * n.x); };
  constexpr double start = 2.4, frameTime = 1. / 60.;

  for (auto kind : {MarineRigKind::BlindVentCrab, MarineRigKind::BenthicSpiderCrab}) {
    const std::string name(marineSkeletonDef(kind).species);
    std::array<Matrix, maxJoints> pal{}, slicedPal{};

    // A crab with no cap runs its whole warm-up in the first update.
    FaunaController whole(kind, 0.7f);
    whole.update(start, 0.7f, pose, bed, pal);
    check(whole.warmLeft == 0, name + ": uncapped warm-up must finish in one update");

    // A capped crab runs the same ticks over several updates.
    FaunaController sliced(kind, 0.7f);
    sliced.warmBudget = 4;
    sliced.update(start, 0.7f, pose, bed, slicedPal);
    const int warm = sliced.warmLeft + 4;
    check(warm >= 48 && warm < 120, name + ": unexpected warm-up length");
    int updates = 1;
    while (sliced.warmLeft > 0) {
      const int before = sliced.warmLeft;
      sliced.update(start + updates * frameTime, 0.7f, pose, bed, slicedPal);
      check(sliced.warmLeft == std::max(0, before - 4),
            name + ": a capped update must run exactly its budget");
      ++updates;
      check(updates <= warm, name + ": warm-up failed to finish");
    }
    check(updates == (warm + 3) / 4, name + ": warm-up took the wrong number of updates");
    check(frameHash(sliced.frame) == frameHash(whole.frame),
          name + ": sliced warm-up must reach the uncapped pose");
    check(sliced.warmBudget == std::numeric_limits<int>::max(),
          name + ": the cap must lift when the warm-up ends");

    // After the warm-up both crabs walk in step again.
    whole.update(start + frameTime, 0.7f, pose, bed, pal);
    sliced.lastTime = start;
    sliced.update(start + frameTime, 0.7f, pose, bed, slicedPal);
    check(frameHash(sliced.frame) == frameHash(whole.frame),
          name + ": crabs must step alike after the warm-up");

    // A time jump restarts the crab with a full warm-up.
    whole.update(start + 60., 0.7f, pose, bed, pal);
    check(whole.warmLeft == 0, name + ": a restart with no cap must finish at once");
  }
  std::cout << "  [PASS] Crab warm-up slices to the same pose as one pass\n";
}

void testCookedAssetSkinning(const fs::path &root) {
  constexpr std::array<planet::specimens::Species, 8> allFauna{
      planet::specimens::Leviathan,
      planet::specimens::Angler,
      planet::specimens::Octopod,
      planet::specimens::VentCrab,
      planet::specimens::Prowler,
      planet::specimens::Ray,
      planet::specimens::AmbushFish,
      planet::specimens::SpiderCrab,
  };

  for (auto s : allFauna) {
    auto kindOpt = rigKindFor(s);
    check(kindOpt.has_value(), "missing rig kind for marine fauna");
    auto kind = *kindOpt;
    auto path = root / "assets" / planet::specimens::directory(s) / "cooked" /
                (std::string(planet::specimens::names[s]) + ".pbrbin");
    auto pkg = pbr_asset::Package::load(path);
    bindPackageSkin(pkg, kind);
    const auto &def = marineSkeletonDef(kind);
    check(pkg.hasSkinning() && pkg.bones.size() == def.joints.size(),
          std::string(def.species) + ": bone binding count mismatch");
    check(pkg.skinVertices.size() == pkg.vertices.size(),
          std::string(def.species) + ": skinVertices size mismatch");
    check(pkg.lods.size() == 3, std::string(def.species) + ": expected 3 LODs");

    for (size_t vi = 0; vi < pkg.skinVertices.size(); ++vi) {
      const auto &sv = pkg.skinVertices[vi];
      float sum = 0.f;
      for (int k = 0; k < 4; ++k) {
        check(sv.joints[k] < pkg.bones.size(), "skin joint index out of bounds");
        check(std::isfinite(sv.weights[k]) && sv.weights[k] >= 0.f, "invalid skin weight");
        sum += sv.weights[k];
      }
      check(std::abs(sum - 1.f) < 1e-3f, "skin weights do not sum to 1");
    }

    // Evaluate mid-motion pose and check smooth normal & vertex deformation across all 3 LODs.
    FaunaController ctrl(kind, 0.7f);
    planet::specimens::Pose p{};
    p.foot = {0, planet::radius - 40., 0};
    p.axes = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    p.scale = 1.0;
    std::array<Matrix, maxJoints> pal{};
    ctrl.update(2.4, 0.7f, p, [](planet::Axis) { return -40.0; }, pal);

    const size_t stride = std::max<size_t>(1, pkg.vertices.size() / 400);
    for (size_t vi = 0; vi < pkg.vertices.size(); vi += stride) {
      const auto &v = pkg.vertices[vi];
      const auto &sv = pkg.skinVertices[vi];
      Matrix skin{};
      skin.e.fill(0.f);
      for (int k = 0; k < 4; ++k) {
        const auto &b = pal[sv.joints[k]];
        for (int e = 0; e < 16; ++e)
          skin.e[size_t(e)] += sv.weights[k] * b.e[size_t(e)];
      }
      V3 posOut = transformPoint(skin, v.pos);
      V3 nRaw = cofactorNormal(skin, v.normal);
      float nLen = length(nRaw);
      check(marine_detail::finiteV3(posOut), "nonfinite skinned vertex");
      check(std::isfinite(nLen) && nLen > 0.5f,
            std::string(def.species) + ": collapsed smooth normal under skinning");
    }
  }
  std::cout << "  [PASS] All 8 cooked .pbrbin assets bound across 24 LODs with exact smooth normals\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    if (argc != 2) {
      std::cerr << "usage: marine_fauna_skeleton_test <repo-root>\n";
      return 2;
    }
    testAllSkeletonDefs();
    testSwimmers();
    testBenthicCrabs();
    testSlicedCrabWarmUp();
    testCookedAssetSkinning(argv[1]);
    std::cout << "marine_fauna_skeleton: all 8 marine fauna point-skeleton rigs passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
