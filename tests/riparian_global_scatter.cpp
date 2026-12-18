// Strict-GL validation for planetary EcoBiome::riparian & coastal strand global
// scatter: deterministic WorldSeed coupling, multi-site non-hero lat-lon
// coverage across estuaries and rocky coasts, strict elevation/depth gating
// (-0.8..+1.2 m mangroves, offshore seabed grounding for sea stacks), zero
// floating assets, <= 32 active fragment samplers, empty shader logs, GL 0x0.
#define main outcrop_main
#include "main.cpp"
#undef main

#include <cmath>
#include <iomanip>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace planet;
using namespace planet::riparian_scatter;

void require(bool cond, const std::string &msg) {
  if (!cond)
    throw std::runtime_error("riparian_global_scatter_test failed: " + msg);
}

void compileCheck(GLenum stage, const std::string &src, const char *label) {
  std::string patched = planet::worldShaderSource(src);
  GLuint s = glCreateShader(stage);
  const char *p = patched.c_str();
  glShaderSource(s, 1, &p, nullptr);
  glCompileShader(s);
  GLint ok = 0, len = 0;
  glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
  glGetShaderiv(s, GL_INFO_LOG_LENGTH, &len);
  std::string log;
  if (len > 1) {
    log.resize(size_t(len));
    glGetShaderInfoLog(s, len, nullptr, log.data());
  }
  glDeleteShader(s);
  if (!ok)
    throw std::runtime_error(std::string(label) + " compile failed: " + log);
  if (len > 1 && log.find_first_not_of(" \t\r\n\0") != std::string::npos)
    throw std::runtime_error(std::string(label) + " emitted shader log: " + log);
}

int countActiveSamplers(GLuint prog) {
  GLint numUniforms = 0;
  glGetProgramiv(prog, GL_ACTIVE_UNIFORMS, &numUniforms);
  int samplers = 0;
  for (GLint i = 0; i < numUniforms; ++i) {
    GLint size = 0;
    GLenum type = 0;
    char name[128]{};
    glGetActiveUniform(prog, GLuint(i), sizeof(name), nullptr, &size, &type, name);
    switch (type) {
    case GL_SAMPLER_1D:
    case GL_SAMPLER_2D:
    case GL_SAMPLER_3D:
    case GL_SAMPLER_CUBE:
    case GL_SAMPLER_1D_SHADOW:
    case GL_SAMPLER_2D_SHADOW:
    case GL_SAMPLER_1D_ARRAY:
    case GL_SAMPLER_2D_ARRAY:
    case GL_SAMPLER_1D_ARRAY_SHADOW:
    case GL_SAMPLER_2D_ARRAY_SHADOW:
    case GL_SAMPLER_CUBE_SHADOW:
    case GL_INT_SAMPLER_2D:
    case GL_UNSIGNED_INT_SAMPLER_2D:
      samplers += size;
      break;
    default:
      break;
    }
  }
  return samplers;
}

void linkAndCheckSamplers(const std::string &vsSrc, const std::string &fsSrc,
                          const char *label) {
  std::string vsP = planet::worldShaderSource(vsSrc);
  std::string fsP = planet::worldShaderSource(fsSrc);
  auto compile = [&](GLenum stage, const std::string &src) {
    GLuint s = glCreateShader(stage);
    const char *p = src.c_str();
    glShaderSource(s, 1, &p, nullptr);
    glCompileShader(s);
    GLint ok = 0, len = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    glGetShaderiv(s, GL_INFO_LOG_LENGTH, &len);
    std::string log;
    if (len > 1) {
      log.resize(size_t(len));
      glGetShaderInfoLog(s, len, nullptr, log.data());
    }
    if (!ok) {
      glDeleteShader(s);
      throw std::runtime_error(std::string(label) + " compile failed: " + log);
    }
    if (len > 1 && log.find_first_not_of(" \t\r\n\0") != std::string::npos) {
      glDeleteShader(s);
      throw std::runtime_error(std::string(label) + " shader log non-empty: " + log);
    }
    return s;
  };
  GLuint vs = compile(GL_VERTEX_SHADER, vsP);
  GLuint fs = compile(GL_FRAGMENT_SHADER, fsP);
  GLuint prog = glCreateProgram();
  glAttachShader(prog, vs);
  glAttachShader(prog, fs);
  glLinkProgram(prog);
  GLint ok = 0, len = 0;
  glGetProgramiv(prog, GL_LINK_STATUS, &ok);
  glGetProgramiv(prog, GL_INFO_LOG_LENGTH, &len);
  std::string log;
  if (len > 1) {
    log.resize(size_t(len));
    glGetProgramInfoLog(prog, len, nullptr, log.data());
  }
  int samplers = ok ? countActiveSamplers(prog) : 999;
  glDeleteShader(vs);
  glDeleteShader(fs);
  glDeleteProgram(prog);
  if (!ok)
    throw std::runtime_error(std::string(label) + " link failed: " + log);
  if (len > 1 && log.find_first_not_of(" \t\r\n\0") != std::string::npos)
    throw std::runtime_error(std::string(label) + " link log non-empty: " + log);
  std::cout << "  Shader " << label << ": active samplers = " << samplers << " (<= 32)\n";
  require(samplers <= 32, std::string(label) + " exceeded 32 active samplers (" +
                              std::to_string(samplers) + ")");
}

void validatePlacementGrounding(const Geography &land, const RegionScatter &rs,
                                const char *siteLabel) {
  for (const auto &p : rs.placements) {
    require(std::isfinite(p.footAlt) && std::isfinite(p.scale) && p.scale > 0.f &&
                std::isfinite(p.yaw),
            std::string(siteLabel) + ": non-finite placement");
    if (p.kind == PlacementKind::MangroveHeroA ||
        p.kind == PlacementKind::MangroveHeroB ||
        p.kind == PlacementKind::MangroveSmall) {
      require(p.relElev >= -0.80f - 1e-4f && p.relElev <= 1.20f + 1e-4f,
              std::string(siteLabel) + ": mangrove out of [-0.8, +1.2] m band: " +
                  std::to_string(p.relElev));
      HabitatSample hs = evaluateHabitat(land, p.dir);
      require(hs.waveExposure < 0.55f,
              std::string(siteLabel) + ": mangrove on high wave exposure shore");
      double lowestRoot = p.footAlt - 1.05 * double(p.scale);
      require(lowestRoot <= double(p.minFootGround) - 0.15 * double(p.scale),
              std::string(siteLabel) + ": floating mangrove stilt root");
    } else if (p.kind == PlacementKind::SeaStackPinnacle) {
      require(p.relElev >= -16.0f - 1e-4f && p.relElev <= -1.20f + 1e-4f,
              std::string(siteLabel) + ": sea stack outside offshore shoal [-16, -1.2] m");
      require(p.footAlt <= double(p.minFootGround) - 1.50,
              std::string(siteLabel) + ": floating sea stack (not embedded in seabed)");
      require(p.footAlt + 36.0 * double(p.scale) >= double(p.waterH) + 8.0,
              std::string(siteLabel) + ": sea stack crest submerged");
    } else if (p.kind == PlacementKind::BasaltShelfSlabA) {
      require(p.relElev >= -0.25f - 1e-4f && p.relElev <= 1.20f + 1e-4f,
              std::string(siteLabel) + ": rockpool shelf outside intertidal bench");
      double outerSkirt = p.footAlt - 1.18 * double(p.scale);
      require(outerSkirt <= double(p.minFootGround) - 0.25 * double(p.scale),
              std::string(siteLabel) + ": floating basalt rockpool shelf skirt");
    } else if (p.kind == PlacementKind::ShoreKnees) {
      require(p.relElev >= -0.25f - 1e-4f && p.relElev <= 0.85f + 1e-4f,
              std::string(siteLabel) + ": pneumatophore knees outside saturated flat");
      require(p.footAlt <= double(p.minFootGround) + 0.005,
              std::string(siteLabel) + ": floating pneumatophore knees");
    } else if (p.kind == PlacementKind::ShoreBoulder ||
               p.kind == PlacementKind::ShoreLedge ||
               p.kind == PlacementKind::ShoreLotus ||
               p.kind == PlacementKind::ShorePitcher ||
               p.kind == PlacementKind::ShoreMossSnag ||
               p.kind == PlacementKind::ShoreDriftwood ||
               p.kind == PlacementKind::AngularCoastBoulder ||
               p.kind == PlacementKind::RiparianSedgeClump ||
               p.kind == PlacementKind::RiparianReedClump) {
      require(p.footAlt <= double(p.minFootGround) + 0.01,
              std::string(siteLabel) + ": floating shore/riparian asset");
    }
  }
}

struct SiteSummary {
  Axis dir{};
  double latDeg = 0, lonDeg = 0;
  int mangroves = 0, knees = 0, sedgeLotus = 0;
  int rockpools = 0, anemonesKelp = 0, boulders = 0, seaStacks = 0;
  int total = 0;
};

SiteSummary summarize(Axis dir, const RegionScatter &rs) {
  SiteSummary s{};
  s.dir = normalized(dir);
  s.latDeg = std::asin(std::clamp(s.dir.z, -1., 1.)) * (180. / pi);
  s.lonDeg = std::atan2(s.dir.y, s.dir.x) * (180. / pi);
  s.total = int(rs.placements.size());
  for (const auto &p : rs.placements) {
    switch (p.kind) {
    case PlacementKind::MangroveHeroA:
    case PlacementKind::MangroveHeroB:
    case PlacementKind::MangroveSmall:
      ++s.mangroves;
      break;
    case PlacementKind::ShoreKnees:
      ++s.knees;
      break;
    case PlacementKind::RiparianSedgeClump:
    case PlacementKind::RiparianReedClump:
    case PlacementKind::ShoreLotus:
    case PlacementKind::ShorePitcher:
      ++s.sedgeLotus;
      break;
    case PlacementKind::BasaltShelfSlabA:
      ++s.rockpools;
      break;
    case PlacementKind::AnemoneCrimson:
    case PlacementKind::AnemoneTeal:
    case PlacementKind::DrapedKelpRibbon:
    case PlacementKind::BarnacleCrustPatch:
    case PlacementKind::MusselBedCluster:
      ++s.anemonesKelp;
      break;
    case PlacementKind::ShoreBoulder:
    case PlacementKind::ShoreLedge:
    case PlacementKind::AngularCoastBoulder:
      ++s.boulders;
      break;
    case PlacementKind::SeaStackPinnacle:
      ++s.seaStacks;
      break;
    default:
      break;
    }
  }
  return s;
}

std::vector<Axis> discoverNonHeroSites(const Geography &land, bool wantEstuary,
                                       size_t maxSites) {
  std::vector<Axis> found;
  const int stride = 4;
  for (int face = 0; face < 6 && found.size() < maxSites * 4; ++face) {
    for (int y = 2; y < Geography::intervals - 2; y += stride) {
      for (int x = 2; x < Geography::intervals - 2; x += stride) {
        double u = 2.0 * double(x) / double(Geography::intervals) - 1.0;
        double v = 2.0 * double(y) / double(Geography::intervals) - 1.0;
        Axis d = cubeAxis(face, u, v);
        // Must be far outside both curated hero sites (> 15 km away!).
        if (arcMetres(d, heroEstuaryAxis()) < 15000. ||
            arcMetres(d, heroStrandAxis()) < 15000.)
          continue;
        auto sample = land.sample(d.render());
        if (sample.h < -35.f || sample.h > 35.f)
          continue;
        if (wantEstuary && (sample.wet < 0.25f || sample.dry > 0.45f))
          continue;
        if (!wantEstuary && !land.connectedCoast(d.render()))
          continue;
        // Refine along local gradient toward waterline (h ~ 0.1 m).
        Axis cur = d;
        for (int step = 0; step < 14; ++step) {
          float h0 = land.terrain.ground({cur.x, cur.y, cur.z}, 0.f).h;
          if (std::abs(h0 - 0.15f) < 0.45f)
            break;
          Axis ref = std::abs(cur.y) < 0.9 ? Axis{0, 1, 0} : Axis{1, 0, 0};
          Axis e = normalized(wedge(cur, ref)), n = wedge(cur, e);
          float hx = land.terrain.ground({(cur + e * (15. / radius)).x,
                                          (cur + e * (15. / radius)).y,
                                          (cur + e * (15. / radius)).z}, 0.f).h - h0;
          float hz = land.terrain.ground({(cur + n * (15. / radius)).x,
                                          (cur + n * (15. / radius)).y,
                                          (cur + n * (15. / radius)).z}, 0.f).h - h0;
          float g2 = hx * hx + hz * hz;
          if (g2 < 1e-6f)
            break;
          float dist = std::clamp(-(h0 - 0.15f) * 15.f / std::sqrt(g2), -450.f, 450.f);
          Axis gradDir = normalized(e * hx + n * hz);
          cur = normalized(cur + gradDir * (double(dist) / radius));
        }
        if (arcMetres(cur, heroEstuaryAxis()) < 15000. ||
            arcMetres(cur, heroStrandAxis()) < 15000.)
          continue;
        bool tooClose = false;
        for (Axis prev : found)
          if (arcMetres(cur, prev) < 25000.)
            tooClose = true;
        if (tooClose)
          continue;
        HabitatSample hs = evaluateHabitat(land, cur);
        if (wantEstuary) {
          if (hs.estuaryWeight < 0.28f || hs.waveExposure >= 0.55f ||
              hs.relElev < -0.75f || hs.relElev > 1.15f)
            continue;
        } else {
          if (hs.strandWeight < 0.26f || !hs.connectedOcean ||
              hs.relElev < -0.25f || hs.relElev > 1.8f)
            continue;
        }
        auto rs = collectRegion(land, cur);
        auto sum = summarize(cur, rs);
        if (wantEstuary && sum.mangroves >= 3 && sum.knees >= 4 && sum.sedgeLotus >= 6) {
          found.push_back(cur);
        } else if (!wantEstuary && sum.rockpools >= 1 && sum.boulders >= 4 &&
                   sum.seaStacks >= 1) {
          found.push_back(cur);
        }
        if (found.size() >= maxSites)
          return found;
      }
    }
  }
  return found;
}

} // namespace

int main() {
  try {
    massif::load((fs::path(WORLD_DATA_DIR) / "teton_relief/relief.pgm").string());
    watershed::Terrain survey;
    survey.bake();
    Geography land(survey);

    // 1. Discover multiple distinct non-hero calm estuaries & rocky coastlines globally.
    auto estuaries = discoverNonHeroSites(land, true, 4);
    auto coasts = discoverNonHeroSites(land, false, 4);
    std::cout << "Discovered " << estuaries.size() << " non-hero estuary sites and "
              << coasts.size() << " non-hero rocky coastline sites:\n";
    for (size_t i = 0; i < estuaries.size(); ++i) {
      auto rs = collectRegion(land, estuaries[i]);
      validatePlacementGrounding(land, rs, "non-hero-estuary");
      auto s = summarize(estuaries[i], rs);
      std::cout << std::fixed << std::setprecision(6)
                << "  Estuary[" << i << "] dir=(" << s.dir.x << ", " << s.dir.y << ", " << s.dir.z
                << ") lat=" << std::setprecision(2) << s.latDeg << " lon=" << s.lonDeg
                << " mangroves=" << s.mangroves << " knees=" << s.knees
                << " sedge/lotus=" << s.sedgeLotus << " total=" << s.total << "\n";
    }
    for (size_t i = 0; i < coasts.size(); ++i) {
      auto rs = collectRegion(land, coasts[i]);
      validatePlacementGrounding(land, rs, "non-hero-coast");
      auto s = summarize(coasts[i], rs);
      std::cout << std::fixed << std::setprecision(6)
                << "  Coast  [" << i << "] dir=(" << s.dir.x << ", " << s.dir.y << ", " << s.dir.z
                << ") lat=" << std::setprecision(2) << s.latDeg << " lon=" << s.lonDeg
                << " rockpools=" << s.rockpools << " pools=" << rs.pools.size()
                << " anemones/kelp=" << s.anemonesKelp << " boulders=" << s.boulders
                << " seaStacks=" << s.seaStacks << " total=" << s.total << "\n";
      require(rs.pools.size() >= 1, "rocky coast must produce glassy tidepool surfaces");
    }
    require(estuaries.size() >= 3, "Expected >= 3 distinct non-hero riparian estuaries globally");
    require(coasts.size() >= 3, "Expected >= 3 distinct non-hero rocky coastlines with sea stacks globally");

    // 2. Verify hero showcase exclusion parity on canonical world.
    require(inHeroExclusion(heroEstuaryAxis()), "Hero estuary must be excluded");
    require(inHeroExclusion(heroStrandAxis()), "Hero strand must be excluded");
    for (Axis hero : {heroEstuaryAxis(), heroStrandAxis()}) {
      auto rs = collectRegion(land, hero);
      for (const auto &p : rs.placements) {
        double minDist = p.kind == PlacementKind::SeaStackPinnacle ? 1459. : 359.;
        require(arcMetres(p.dir, hero) >= minDist,
                "Global scatter intruded into hero showcase exclusion zone");
      }
    }

    // 3. Verify deterministic WorldSeed coupling (identical for same seed, distinct across seeds).
    const Axis testEstuary = estuaries.front();
    const Axis testCoast = coasts.front();
    SeedKey kCanon = SeedKey::fromWorldSeed(WorldSeed::canonical());
    SeedKey kStorm = SeedKey::fromWorldSeed(presetWorld("storm-archipelago"));
    SeedKey kNum = SeedKey::fromWorldSeed(numericWorld(20261207ULL));

    auto rA = collectRegion(land, testEstuary, {}, {}, kCanon);
    auto rB = collectRegion(land, testEstuary, {}, {}, kCanon);
    require(rA.placements.size() == rB.placements.size() && !rA.placements.empty(),
            "Determinism check: repeated canonical query size mismatch");
    for (size_t i = 0; i < rA.placements.size(); ++i) {
      const auto &a = rA.placements[i], &b = rB.placements[i];
      require(a.kind == b.kind && a.seed == b.seed && a.footAlt == b.footAlt &&
                  a.scale == b.scale && a.yaw == b.yaw &&
                  arcMetres(a.dir, b.dir) == 0.,
              "Determinism check: repeated canonical placement differed");
    }

    auto rStorm = collectRegion(land, testEstuary, {}, {}, kStorm);
    auto rNum = collectRegion(land, testCoast, {}, {}, kNum);
    validatePlacementGrounding(land, rStorm, "storm-archipelago-seed");
    validatePlacementGrounding(land, rNum, "numeric-seed-20261207");
    require(!rStorm.placements.empty() && !rNum.placements.empty(),
            "Alternate WorldSeeds must still populate riparian/coastal habitats");
    bool differs = rStorm.placements.size() != rA.placements.size();
    if (!differs) {
      for (size_t i = 0; i < rA.placements.size(); ++i)
        if (rStorm.placements[i].seed != rA.placements[i].seed ||
            arcMetres(rStorm.placements[i].dir, rA.placements[i].dir) > 0.01) {
          differs = true;
          break;
        }
    }
    require(differs, "Distinct WorldSeed must alter scatter placement deterministically");

    // 4. Strict OpenGL 4.6 verification: empty shader logs, <= 32 samplers, live GPU streaming, GL 0x0.
    Display display;
    try {
      Options o;
      o.width = 64;
      o.height = 64;
      o.capture = "hidden";
      display.open(o);
      if (!GLEW_VERSION_4_6)
        return 77;
    } catch (const std::exception &e) {
      std::cerr << "Skipping GL checks: " << e.what() << "\n";
      return 77;
    }
    while (glGetError() != GL_NO_ERROR) {}

    // Strict compile/link & active sampler budget checks (<= 32 samplers, empty logs).
    compileCheck(GL_COMPUTE_SHADER, flora::foliagePlantSource(false), "biosphere-plant");
    compileCheck(GL_COMPUTE_SHADER, flora::foliagePlantSource(true), "biosphere-plant-outpost");
    linkAndCheckSamplers(riparian_foliage::vertexSource,
                         riparian_foliage::fragmentSource, "riparian-foliage");
    linkAndCheckSamplers(riparian_foliage::poolWaterVertexSource,
                         riparian_foliage::poolWaterFragmentSource, "riparian-poolwater");
    linkAndCheckSamplers(flora::foliageVertex(false, false, false),
                         flora::foliageFragment(false, false, false, flora::CameraPass::Forward),
                         "biosphere-foliage-scene");

    Surface surface(survey);
    PropRenderer propRenderer;
    shore::Layer shoreLayer;
    riparian_foliage::FoliageRenderer foliageRenderer;
    shore::Ground gFn = [&](Axis d) { return surface.field().elevation(d); };
    shore::Ground wFn = [](Axis) { return 0.f; };

    // Stream non-hero estuary site into live GPU buffers & verify non-zero instances.
    {
      RenderFrame f;
      f.eyeD = testEstuary * (double(radius) + gFn(testEstuary) + 3.0);
      f.eye = f.eyeD.render();
      shoreLayer.prepare(f, 3.0, surface.field(), propRenderer, gFn, wFn, true);
      foliageRenderer.prepare(f, 3.0, surface.field(), gFn, wFn);
      require(!shoreLayer.placements().empty(), "GPU non-hero estuary shore props empty");
      require(foliageRenderer.activeInstanceCount() > 0, "GPU non-hero estuary foliage empty");
      std::cout << "  GPU non-hero estuary: shoreProps=" << shoreLayer.placements().size()
                << " foliageInstances=" << foliageRenderer.activeInstanceCount() << "\n";
    }
    // Stream non-hero rocky coastline site into live GPU buffers & verify pools + sea stacks.
    {
      RenderFrame f;
      f.eyeD = testCoast * (double(radius) + gFn(testCoast) + 4.0);
      f.eye = f.eyeD.render();
      shoreLayer.prepare(f, 4.0, surface.field(), propRenderer, gFn, wFn, true);
      foliageRenderer.prepare(f, 4.0, surface.field(), gFn, wFn);
      bool hasSeaStack = std::any_of(shoreLayer.placements().begin(),
                                     shoreLayer.placements().end(),
                                     [](const shore::Site &s) { return s.species == shore::SeaStack; });
      require(hasSeaStack, "GPU non-hero rocky coast missing SeaStack prop");
      require(foliageRenderer.activeInstanceCount() > 0, "GPU non-hero rocky coast foliage empty");
      require(foliageRenderer.activePoolIndexCount() > 0, "GPU non-hero rocky coast pool mesh empty");
      std::cout << "  GPU non-hero coast  : shoreProps=" << shoreLayer.placements().size()
                << " foliageInstances=" << foliageRenderer.activeInstanceCount()
                << " poolIndices=" << foliageRenderer.activePoolIndexCount() << "\n";
    }

    // A surveyed stand is planted once. Walking across streaming cells reuses
    // that planting, and it is planted again only when the ground or the water
    // stage it was fitted to has changed.
    {
      const Axis up = normalized(shore::Stand::strand().chart.up);
      Axis ref{0, 1, 0};
      if (std::abs(inner(ref, up)) > .9)
        ref = {1, 0, 0};
      const Axis tangent = normalized(ref - up * inner(ref, up));
      auto frameAt = [&](double metres) {
        RenderFrame f;
        Axis d = normalized(up + tangent * (metres / double(radius)));
        f.eyeD = d * (double(radius) + gFn(d) + 3.0);
        f.eye = f.eyeD.render();
        return f;
      };
      using Placed = std::vector<std::array<double, 4>>;
      auto placed = [](const riparian_foliage::FoliageRenderer &r) {
        Placed out;
        r.forEachInstance([&](int kind, const Axis &foot) {
          out.push_back({double(kind), foot.x, foot.y, foot.z});
        });
        return out;
      };
      riparian_foliage::FoliageRenderer walker;
      double at = 0;
      // Walks on until the streaming key changes and the scatter is rebuilt.
      auto walk = [&](uint64_t groundRevision, const shore::Ground &stage) {
        const uint64_t before = walker.populateCount();
        for (int step = 0; step < 12 && walker.populateCount() == before; ++step) {
          at += 30.;
          walker.prepare(frameAt(at), 3.0, surface.field(), gFn, stage, groundRevision);
        }
        require(walker.populateCount() == before + 1,
                "riparian walk never crossed a streaming cell");
      };
      walker.prepare(frameAt(at), 3.0, surface.field(), gFn, wFn, 7);
      require(walker.standPlantCount() == 1, "hero strand was not planted on arrival");
      require(!placed(walker).empty(), "hero strand planted nothing");

      walk(7, wFn);
      require(walker.standPlantCount() == 1,
              "hero strand was planted again on unchanged ground");
      riparian_foliage::FoliageRenderer fresh;
      fresh.prepare(frameAt(at), 3.0, surface.field(), gFn, wFn, 7);
      require(fresh.standPlantCount() == 1, "fresh renderer did not plant the strand");
      require(placed(walker) == placed(fresh),
              "reused strand planting differs from a fresh planting");

      walk(8, wFn);
      require(walker.standPlantCount() == 2,
              "hero strand kept a planting from before a ground edit");
      shore::Ground risen = [](Axis) { return .5f; };
      walk(8, risen);
      require(walker.standPlantCount() == 3,
              "hero strand kept a planting from another water stage");
      walk(8, risen);
      require(walker.standPlantCount() == 3,
              "hero strand was planted again at an unchanged water stage");
      std::cout << "  stand planting cache: " << placed(walker).size()
                << " instances, 3 plantings over 5 scatters\n";
    }

    GLenum err = glGetError();
    require(err == GL_NO_ERROR, "GL error after riparian global scatter GPU test: " + std::to_string(err));
    std::cout << "riparian_global_scatter_test PASSED (GL 0x0, empty shader logs)\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
