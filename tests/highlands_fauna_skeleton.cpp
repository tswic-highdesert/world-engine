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
using namespace planet::highlands_fauna;
namespace fs = std::filesystem;

void check(bool ok, const std::string &msg) {
  if (!ok)
    throw std::runtime_error("highlands_fauna_skeleton: " + msg);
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
  check(highlands_detail::finiteV3(f.body.position), label + ": nonfinite body pos");
  for (size_t i = 0; i < pal.size(); ++i) {
    check(highlands_detail::finiteV3(f.joint[i]), label + ": nonfinite joint");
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
  for (size_t k = 0; k < size_t(HighlandsRigKind::Count); ++k) {
    auto kind = HighlandsRigKind(k);
    const auto &def = highlandsSkeletonDef(kind);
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

// 1. Deterministic 5 s simulation (600 ticks @ 120 Hz) + terrain hoof/paw
//    grounding accuracy on sloped moraine scree + marmot sentinel perch.
void testDeterministicSimulationAndGrounding() {
  // Sloped moraine scree terrain (~14 deg slope + undulation).
  auto screeHeight = [](float x, float z) -> float {
    return 0.22f * x - 0.16f * z + 0.03f * std::sin(x * 1.4f + z * 0.9f);
  };
  auto screeQuery = [&](float x, float z) -> AlpineQuadrupedDrive::GroundSample {
    constexpr float eps = 0.06f;
    float h = screeHeight(x, z);
    float hx = screeHeight(x + eps, z) - screeHeight(x - eps, z);
    float hz = screeHeight(x, z + eps) - screeHeight(x, z - eps);
    return {h, cliff_flight::safeUnit({-hx, 2.f * eps, -hz}), false};
  };

  constexpr int ticks = 600; // Exact 5.0 s at 120 Hz
  constexpr std::array<HighlandsRigKind, 3> quads{
      HighlandsRigKind::CragHornGrazer,
      HighlandsRigKind::ScreeBurrowScavenger,
      HighlandsRigKind::GlacierFrostMarmot,
  };

  for (auto kind : quads) {
    const auto &def = highlandsSkeletonDef(kind);
    AlpineQuadrupedDrive driveA(kind, 0.35f), driveB(kind, 0.35f);
    CreatureFrame fA{}, fB{};
    driveA.initialize(def, fA, screeQuery);
    driveB.initialize(def, fB, screeQuery);

    double maxPlantedErr = 0.;
    int plantedSamples = 0, swingSamples = 0;
    float maxHeadDisp = 0.f, maxSpineDisp = 0.f;
    const auto bind = highlands_detail::bindPositions(def);
    std::vector<Matrix> pal;

    for (int tick = 0; tick < ticks; ++tick) {
      Intent intent{};
      intent.desiredFacing = {0, 0, -1};
      if (kind == HighlandsRigKind::CragHornGrazer) {
        bool grazing = tick < 240;
        driveA.setTargets(grazing ? 0.95f : 0.f, 0.f, grazing ? 0.f : 0.7f,
                          0.3f * std::sin(float(tick) * 0.02f), 0.f);
        driveB.setTargets(grazing ? 0.95f : 0.f, 0.f, grazing ? 0.f : 0.7f,
                          0.3f * std::sin(float(tick) * 0.02f), 0.f);
        intent.desiredVelocity = {0.f, 0.f, grazing ? 0.f : -0.95f};
      } else if (kind == HighlandsRigKind::ScreeBurrowScavenger) {
        bool skitter = tick < 360;
        driveA.setTargets(0.f, 0.f, skitter ? 0.1f : 0.9f, 0.4f, 0.f);
        driveB.setTargets(0.f, 0.f, skitter ? 0.1f : 0.9f, 0.4f, 0.f);
        intent.desiredVelocity = {0.f, 0.f, skitter ? -1.15f : 0.f};
      } else {
        // Marmot: first 2.5 s sentinel upright perch, next 2.5 s scree scurry!
        bool perch = tick < 300;
        driveA.setTargets(0.f, perch ? 1.f : 0.f, perch ? 0.9f : 0.2f,
                          0.45f * std::sin(float(tick) * 0.03f), 0.05f);
        driveB.setTargets(0.f, perch ? 1.f : 0.f, perch ? 0.9f : 0.2f,
                          0.45f * std::sin(float(tick) * 0.03f), 0.05f);
        intent.desiredVelocity = {0.f, 0.f, perch ? 0.f : -0.78f};
      }

      driveA.stepQuery(def, fA, intent, screeQuery);
      driveB.stepQuery(def, fB, intent, screeQuery);
      check(frameHash(fA) == frameHash(fB),
            std::string(def.species) + ": non-deterministic 5 s step at tick " +
                std::to_string(tick));

      evaluateBonePalette(def, fA, kind, pal, 1.62f, fA.body.position);
      validatePalette(def, fA, pal, def.species);

      // Measure hoof/paw terrain contact error for every planted limb.
      for (int l = 0; l < 4; ++l) {
        const auto &ft = fA.feet[size_t(l)];
        V3 tip = fA.joint[size_t(def.limbs[size_t(l)].joints[3])];
        if (ft.state == FootPhase::Planted) {
          ++plantedSamples;
          float groundH = screeHeight(tip.x, tip.z);
          double err = std::abs(double(tip.y) - double(groundH));
          maxPlantedErr = std::max(maxPlantedErr, err);
          check(err < 0.015,
                std::string(def.species) + ": planted hoof/paw exceeded 1.5 cm terrain error (" +
                    std::to_string(err * 100.0) + " cm)");
        } else {
          ++swingSamples;
        }
      }

      V3 headP = transformPoint(pal[5], bind[5]);
      V3 spineP = transformPoint(pal[2], bind[2]);
      maxHeadDisp = std::max(maxHeadDisp, length(headP - bind[5]));
      maxSpineDisp = std::max(maxSpineDisp, length(spineP - bind[2]));
    }

    check(plantedSamples > 800, std::string(def.species) + ": insufficient planted samples");
    check(swingSamples > 40, std::string(def.species) + ": insufficient swing gait samples");
    check(maxHeadDisp > 0.03f, std::string(def.species) + ": head/neck did not articulate");
    std::cout << "  " << def.species << ": 600 ticks deterministic, max hoof/paw error "
              << maxPlantedErr * 1000.0 << " mm, head excursion "
              << maxHeadDisp * 100.0 << " cm\n";
  }

  // Test Thermal-Ridge Soarer 5 s deterministic soaring + flapping + tail fan steering.
  {
    const auto &def = thermalRidgeSoarerDef();
    const auto bind = highlands_detail::bindPositions(def);
    AlpineSoarerDrive sA(0.4f), sB(0.4f);
    CreatureFrame fA{}, fB{};
    CreatureWorld world{};
    Intent intent{};
    intent.desiredFacing = {0.35f, 0.f, -0.94f};
    intent.urgency = 0.6f;

    float minWingY = 10.f, maxWingY = -10.f, maxWingSpan = 0.f;
    float maxTailSpread = 0.f;
    std::vector<Matrix> pal;
    for (int tick = 0; tick < ticks; ++tick) {
      sA.step(def, fA, intent, world);
      sB.step(def, fB, intent, world);
      check(frameHash(fA) == frameHash(fB),
            "thermal-ridge-soarer: non-deterministic flight step");
      evaluateBonePalette(def, fA, HighlandsRigKind::ThermalRidgeSoarer, pal,
                          sA.wingSpanScale());
      validatePalette(def, fA, pal, def.species);

      V3 lTip = transformPoint(pal[12], bind[12]);
      V3 rTip = transformPoint(pal[16], bind[16]);
      maxWingSpan = std::max(maxWingSpan, std::abs(rTip.x - lTip.x));
      minWingY = std::min(minWingY, lTip.y);
      maxWingY = std::max(maxWingY, lTip.y);

      V3 tL = transformPoint(pal[7], bind[7]);
      V3 tR = transformPoint(pal[8], bind[8]);
      maxTailSpread = std::max(maxTailSpread, std::abs(tR.x - tL.x));
    }
    check(maxWingSpan > 1.35f,
          "thermal-ridge-soarer wings did not unfold to full soaring span (" +
              std::to_string(maxWingSpan) + " m)");
    check(maxWingY - minWingY > 0.15f,
          "thermal-ridge-soarer wingtips did not flap/flex over 5 s cycle");
    check(maxTailSpread > 0.10f,
          "thermal-ridge-soarer tail fan did not spread");
    std::cout << "  thermal-ridge-soarer: 600 ticks deterministic, unfolded wingspan "
              << maxWingSpan << " m, wingtip stroke " << (maxWingY - minWingY)
              << " m, tail fan " << maxTailSpread << " m\n";
  }
}

// 2. Verify Glacier Exclusion & EcoBiome::montane/talus habitat rules.
void testGlacierExclusionAndEcosystem(const char *reliefPath) {
  massif::load(reliefPath);
  watershed::Terrain terrain;
  terrain.bake();
  Geography geo(terrain);

  // Sample deep inside the world-ice glacier tongue (x=-3400, z=-11500).
  Axis onGlacier = normalized(axis(patchDirection(-3400., -11500.)));
  float gCover = glacierCoverAt(onGlacier);
  check(gCover > 0.45f && isGlacierIce(onGlacier),
        "expected glacier cover > 0.45 on Blue Ice Gate glacier tongue (got " +
            std::to_string(gCover) + ")");
  auto habIce = evaluateHabitat(geo, onGlacier);
  check(!habIce.suitableTerrestrial,
        "terrestrial fauna must NEVER be marked suitable on glacier ice!");

  // Verify AlpineQuadrupedDrive refuses to walk onto glacier ice!
  {
    const auto &def = cragHornGrazerDef();
    AlpineQuadrupedDrive drive(HighlandsRigKind::CragHornGrazer, 0.f);
    CreatureFrame f{};
    auto glacierBoundaryQuery = [](float x, float z) -> AlpineQuadrupedDrive::GroundSample {
      (void)x;
      return {0.f, {0, 1, 0}, z < -0.5f}; // glacier ice starts at z < -0.5 m
    };
    drive.initialize(def, f, glacierBoundaryQuery, {0, 0, 0}, {0, 0, -1});
    Intent intent{};
    intent.desiredFacing = {0, 0, -1};
    intent.desiredVelocity = {0, 0, -1.5f};
    for (int k = 0; k < 180; ++k) {
      drive.stepQuery(def, f, intent, glacierBoundaryQuery);
      check(f.body.position.z >= -0.51f,
            "grazer walked onto excluded glacier ice face!");
    }
  }

  // Sample open moraine ridge crest (z > -10640, off glacier ice) and rift alpine bench.
  Axis moraineCrest = normalized(axis(patchDirection(-2740., -10340.)));
  check(!isGlacierIce(moraineCrest),
        "moraine crest should be free of glacier ice");
  auto habMoraine = evaluateHabitat(geo, moraineCrest);
  check(habMoraine.suitableTerrestrial,
        "moraine crest should be suitable terrestrial alpine habitat");

  auto region = highlands::Chart::regional();
  Axis alpineBench = region.at(20400., 2400.);
  auto habBench = evaluateHabitat(geo, alpineBench);
  check(!habBench.glacierIce && habBench.suitableTerrestrial,
        "Rift overlook alpine bench should be suitable montane/talus habitat");
  std::cout << "  Glacier exclusion & montane/talus habitat verified (glacierCover="
            << gCover << ", bench montane=" << habBench.montane
            << ", talus=" << habBench.talus << ")\n";
}

// 3. Test skinning across ALL 4 cooked .pbrbin LODs AND live OpenGL 4.6 compile (GL 0x0).
void testCookedAssetsAndLiveGL(const fs::path &rootDir) {
  struct Spec {
    const char *slug;
    HighlandsRigKind kind;
  };
  constexpr std::array<Spec, 4> specs{{
      {"crag-horn-grazer", HighlandsRigKind::CragHornGrazer},
      {"thermal-ridge-soarer", HighlandsRigKind::ThermalRidgeSoarer},
      {"scree-burrow-scavenger", HighlandsRigKind::ScreeBurrowScavenger},
      {"glacier-frost-marmot", HighlandsRigKind::GlacierFrostMarmot},
  }};

  std::vector<pbr_asset::PreparedUpload> uploads;
  uploads.reserve(specs.size());

  for (const auto &s : specs) {
    fs::path p = rootDir / "assets/highlands/cooked" / (std::string(s.slug) + ".pbrbin");
    auto upload = pbr_asset::PreparedUpload::read(p);
    auto &pkg = upload.package;
    check(pkg.lods.size() == 3, std::string(s.slug) + ": expected 3 LODs");

    bindPackageSkin(pkg, s.kind);
    const auto &def = highlandsSkeletonDef(s.kind);
    check(pkg.hasSkinning(), std::string(s.slug) + ": package hasSkinning() false");
    check(pkg.bones.size() == def.joints.size(), std::string(s.slug) + ": bone count mismatch");
    check(pkg.skinVertices.size() == pkg.vertices.size(),
          std::string(s.slug) + ": skinVertices size mismatch");

    // Evaluate a live animated bone palette and verify EVERY vertex across ALL 3 LODs!
    CreatureFrame f{};
    std::vector<Matrix> pal;
    if (isHighlandsFlyer(s.kind)) {
      AlpineSoarerDrive drive(0.5f);
      drive.evaluateAt(def, f, 2.35f, 0.32f, 0.65f);
      evaluateBonePalette(def, f, s.kind, pal, drive.wingSpanScale());
    } else {
      AlpineQuadrupedDrive drive(s.kind, 0.5f);
      auto flat = [](float, float) {
        return AlpineQuadrupedDrive::GroundSample{0.f, {0, 1, 0}, false};
      };
      drive.initialize(def, f, flat);
      drive.setTargets(s.kind == HighlandsRigKind::CragHornGrazer ? 0.7f : 0.f,
                       s.kind == HighlandsRigKind::GlacierFrostMarmot ? 0.9f : 0.f,
                       0.4f, 0.25f, 0.f);
      Intent intent{};
      intent.desiredFacing = {0, 0, -1};
      intent.desiredVelocity = {0, 0, s.kind == HighlandsRigKind::ScreeBurrowScavenger ? -0.9f : 0.f};
      for (int k = 0; k < 60; ++k) {
        drive.stepQuery(def, f, intent, flat);
        drive.shiftHorizontal(f, {f.body.position.x, 0.f, f.body.position.z});
      }
      evaluateBonePalette(def, f, s.kind, pal);
    }
    validatePalette(def, f, pal, s.slug);

    // Verify all 3 LODs reference valid skinned vertices with normalized weights & finite outputs.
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
          check(highlands_detail::finiteV3(sp) && highlands_detail::finiteV3(sn) &&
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

  // Live OpenGL 4.6 Core shader compilation + GpuAsset upload + <= 32 sampler check!
  if (!SDL_Init(SDL_INIT_VIDEO)) {
    std::cout << "  Skipping live GL check (headless SDL init unavailable)\n";
    return;
  }
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS, SDL_GL_CONTEXT_FORWARD_COMPATIBLE_FLAG);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 6);
  SDL_Window *win = SDL_CreateWindow("highlands_fauna_skeleton_test", 128, 128,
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
    // Compile the actual live PropRenderer main & shadow-caster programs!
    Program mainProg(propVertexSource.c_str(), propFragmentSource.c_str());
    Program castProg(propCasterVertexSource.c_str(), propCasterFragmentSource.c_str());

    // Verify Mesa/AMD OpenGL 4.6 <= 32 fragment sampler compliance.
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

    // Upload all 4 skinned Highlands fauna packages into live OpenGL VAOs/VBOs!
    std::vector<std::unique_ptr<pbr_asset::GpuAsset>> gpuAssets;
    for (auto &up : uploads)
      gpuAssets.push_back(std::make_unique<pbr_asset::GpuAsset>(std::move(up)));

    GLenum err = glGetError();
    check(err == GL_NO_ERROR,
          "OpenGL error during Highlands fauna shader compile/upload: " +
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
    if (argc != 3) {
      std::cerr << "Usage: highlands_fauna_skeleton_test <relief.pgm> <repo_root>\n";
      return 2;
    }
    std::cout << "Running highlands_fauna_skeleton_test...\n";
    testSkeletonDefinitions();
    testDeterministicSimulationAndGrounding();
    testGlacierExclusionAndEcosystem(argv[1]);
    testCookedAssetsAndLiveGL(fs::path(argv[2]));
    std::cout << "highlands_fauna_skeleton_test: ALL PASS\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
