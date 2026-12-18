// Micro-World Stage 6 unit + strict-GL verification test:
// covers biome surface classification, ring-buffer capacity & deterministic
// decay, static-vista & underwater zero-draw culling, startled micro-flush,
// NaN/Inf safety, A/B OUTCROP_NO_MICRO_DISTURBANCE=1 toggle, and strict-GL
// shader compilation & rendering (OUTCROP_STRICT_SHADER_LOG=1, GL 0x0).
#define main outcrop_main
#include "main.cpp"
#undef main

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using namespace planet::micro_disturbance;

void check(bool cond, const char *msg) {
  if (!cond)
    throw std::runtime_error(std::string("planet_micro_disturbance_test failed: ") + msg);
}

void testSurfaceClassification() {
  // 1. Dry desert sand
  SurfaceProbe desert{};
  desert.biome.desert = 0.92f;
  desert.slope = 0.08f;
  desert.wetness = 0.05f;
  desert.waterDepthM = -120.f;
  check(classifySurface(desert) == SurfaceType::DrySand,
        "dry desert dune must classify as DrySand");

  // 2. Steep rocky desert cliff falls through to AlpineScree
  SurfaceProbe desertCliff = desert;
  desertCliff.slope = 0.56f;
  check(classifySurface(desertCliff) == SurfaceType::AlpineScree,
        "steep desert rock face must classify as AlpineScree");

  // 3. Woodland & jungle leaf-litter / humus
  SurfaceProbe woodland{};
  woodland.biome.woodland = 0.88f;
  woodland.wetness = 0.35f;
  woodland.waterDepthM = -15.f;
  check(classifySurface(woodland) == SurfaceType::LeafLitter,
        "woodland floor must classify as LeafLitter");

  SurfaceProbe jungle{};
  jungle.biome.jungle = 0.90f;
  jungle.wetness = 0.65f;
  jungle.waterDepthM = -5.f;
  check(classifySurface(jungle) == SurfaceType::LeafLitter,
        "jungle floor must classify as LeafLitter");

  // 4. Alpine scree / basalt rock
  SurfaceProbe scree{};
  scree.biome.highlands = 0.85f;
  scree.slope = 0.28f;
  scree.waterDepthM = -400.f;
  check(classifySurface(scree) == SurfaceType::AlpineScree,
        "alpine moraine scree must classify as AlpineScree");

  // 5. Snowpack / glacier & high-altitude permanent alpine snow
  SurfaceProbe snow{};
  snow.biome.highlands = 0.70f;
  snow.biome.snow = 0.78f;
  snow.snowpackM = 0.25f;
  snow.waterDepthM = -500.f;
  check(classifySurface(snow) == SurfaceType::Snow,
        "snow-covered ground must classify as Snow");

  SurfaceProbe alpineSnow{};
  alpineSnow.biome.highlands = 0.85f;
  alpineSnow.elevationM = 840.f;
  alpineSnow.slope = 0.08f;
  alpineSnow.waterDepthM = -840.f;
  check(classifySurface(alpineSnow) == SurfaceType::Snow,
        "high-altitude gentle alpine snowfield must classify as Snow");

  SurfaceProbe alpineCliff = alpineSnow;
  alpineCliff.slope = 0.50f;
  check(classifySurface(alpineCliff) == SurfaceType::AlpineScree,
        "steep high-altitude cliff must shed snow and classify as AlpineScree");

  // 6. Shallow water & saturated wet riparian shoreline film
  SurfaceProbe shallowWater{};
  shallowWater.biome.riparianCoast = 0.80f;
  shallowWater.waterDepthM = 0.08f;
  shallowWater.wetness = 1.0f;
  check(classifySurface(shallowWater) == SurfaceType::ShallowWater,
        "shallow creek/shore water must classify as ShallowWater");

  SurfaceProbe wetShoreFilm{};
  wetShoreFilm.biome.riparianCoast = 0.82f;
  wetShoreFilm.waterDepthM = -0.02f;
  wetShoreFilm.wetness = 0.88f;
  check(classifySurface(wetShoreFilm) == SurfaceType::ShallowWater,
        "saturated shoreline film must classify as ShallowWater");
}

void testDistanceFadeAndNaNGuards() {
  check(distanceFade(0.0f) == 0.0f, "fade at 0 m must be 0");
  check(distanceFade(0.5f) == 1.0f, "fade at 0.5 m must be 1");
  check(distanceFade(9.5f) == 1.0f, "fade at 9.5 m must be 1");
  float prev = 1.0f;
  for (int i = 1; i < 25; ++i) {
    const float d = 9.5f + float(i) * 0.1f;
    const float w = distanceFade(d);
    check(w < prev && w > 0.f, "fade across (9.5 m, 12.0 m) must strictly decrease");
    prev = w;
  }
  check(distanceFade(12.0f) == 0.0f, "fade at 12.0 m must be 0");
  check(distanceFade(25.0f) == 0.0f, "fade beyond 12.0 m must be 0");
  check(distanceFade(-2.0f) == 0.0f, "negative distance must return 0");
  check(distanceFade(std::numeric_limits<float>::quiet_NaN()) == 0.0f, "NaN distance must return 0");
  check(distanceFade(std::numeric_limits<float>::infinity()) == 0.0f, "Inf distance must return 0");
}

void testRingBufferDeterminismDecayAndPhysics() {
  const Vec3d basePos{0.0, 600040.0, 0.0};
  const Vec3d eyePos{0.0, 600041.2, -1.5};
  const Vec3f up{0.f, 1.f, 0.f};

  // 1. Determinism parity across two independent DisturbanceSim instances
  DisturbanceSim simA, simB;
  for (int s = 0; s < int(SurfaceType::Count); ++s) {
    ContactEvent ev{};
    ev.worldPos = basePos + Vec3d{double(s) * 0.4, 0.0, 0.0};
    ev.velocity = {1.8f, 0.f, 0.5f};
    ev.up = up;
    ev.surface = SurfaceType(s);
    ev.kind = ContactKind::Footstep;
    ev.impulse = 0.95f;
    ev.waterDepthM = (ev.surface == SurfaceType::ShallowWater) ? 0.06f : -5.f;
    ev.biomeWoodland = 0.85f;
    ev.seed = 0x12345678u + uint32_t(s * 997);
    simA.emitContact(ev);
    simB.emitContact(ev);
  }
  check(simA.activeParticleCount() > 60, "all 5 surface types must emit rich particles");
  check(simA.activeCrownCount() == 1, "shallow water step must emit 1 splash crown");
  check(simA.activeParticleCount() == simB.activeParticleCount(),
        "deterministic emission count must match");

  for (int step = 0; step < 20; ++step) {
    simA.step(1.f / 60.f, eyePos, {1.2f, 0.f, 0.4f}, 1.2, 10.0);
    simB.step(1.f / 60.f, eyePos, {1.2f, 0.f, 0.4f}, 1.2, 10.0);
  }
  check(simA.activeParticleCount() == simB.activeParticleCount(),
        "deterministic step counts must match");
  for (size_t i = 0; i < kMaxParticles; ++i) {
    const auto &pa = simA.particles()[i];
    const auto &pb = simB.particles()[i];
    check(pa.alive == pb.alive, "deterministic alive flag must match");
    if (pa.alive) {
      check(isFinite3d(pa.worldPos) && isFinite3f(pa.vel) && std::isfinite(pa.age),
            "every stepped particle must remain strictly finite");
      check(std::abs(pa.worldPos.x - pb.worldPos.x) < 1e-9 &&
                std::abs(pa.worldPos.y - pb.worldPos.y) < 1e-9 &&
                std::abs(pa.worldPos.z - pb.worldPos.z) < 1e-9,
            "deterministic stepped world positions must match");
      // Ground bounce guard: ballistic particles must never tunnel below local plane
      if (pa.kind == ParticleKind::BallisticGrain ||
          pa.kind == ParticleKind::TumblingLeaf) {
        const double h = pa.worldPos.y - pa.planeOrigin.y;
        check(h >= -0.005, "ballistic particles must bounce cleanly above ground plane");
      }
    }
  }

  // 2. Ring-buffer saturation capacity cap
  for (int i = 0; i < 120; ++i) {
    ContactEvent ev{};
    ev.worldPos = basePos;
    ev.velocity = {2.5f, 0.f, 0.f};
    ev.up = up;
    ev.surface = SurfaceType(i % int(SurfaceType::Count));
    ev.kind = ContactKind::SprintStep;
    ev.impulse = 1.2f;
    ev.waterDepthM = (ev.surface == SurfaceType::ShallowWater) ? 0.05f : -5.f;
    ev.seed = uint32_t(i + 1) * 7919u;
    simA.emitContact(ev);
  }
  check(simA.activeParticleCount() <= kMaxParticles,
        "ring buffer must cap active particles at kMaxParticles");
  check(simA.activeCrownCount() <= kMaxCrowns,
        "ring buffer must cap active splash crowns at kMaxCrowns");

  // 3. Complete deterministic decay to 0 particles/crowns after ~3.2 s
  for (int i = 0; i < 120; ++i)
    simA.step(0.03f, eyePos, {0.5f, 0.f, 0.f}, 1.2, 10.0);
  check(simA.activeCount() == 0,
        "all particles and splash crowns must decay cleanly to 0");

  // 4. Startled micro-flush count strictly in [2..5] upward spores
  DisturbanceSim flushSim;
  ContactEvent flushEv{};
  flushEv.worldPos = basePos;
  flushEv.velocity = {1.0f, 0.f, 0.f};
  flushEv.up = up;
  flushEv.surface = SurfaceType::LeafLitter;
  flushEv.kind = ContactKind::BrushFlush;
  flushEv.impulse = 0.8f;
  flushEv.seed = 0x55aa3311u;
  flushSim.emitContact(flushEv);
  check(flushSim.activeParticleCount() >= 2 && flushSim.activeParticleCount() <= 5,
        "startled micro-flush must emit strictly 2..5 pollen/spore specks");
  for (const auto &p : flushSim.particles()) {
    if (p.alive) {
      check(p.kind == ParticleKind::SporeMote, "brush flush must emit SporeMote");
      check(p.vel.y > 0.05f, "brush flush spores must drift upward");
    }
  }
}

void testVistaCullNaNAndToggle() {
  const Vec3d basePos{0.0, 600040.0, 0.0};
  const Vec3d eyePos{0.0, 600041.2, -1.5};
  DisturbanceSim sim;

  // Zero-emission idle state
  sim.step(0.016f, eyePos, {}, 1.2, 10.0);
  check(sim.activeCount() == 0, "idle sim with zero contacts must remain at 0 active");

  // Emit valid contact, then verify high-vista clearance cull (> 14 m)
  ContactEvent ev{};
  ev.worldPos = basePos;
  ev.velocity = {1.5f, 0.f, 0.f};
  ev.up = {0.f, 1.f, 0.f};
  ev.surface = SurfaceType::DrySand;
  ev.impulse = 1.0f;
  ev.seed = 42u;
  sim.emitContact(ev);
  check(sim.activeCount() > 0, "valid sand contact must emit particles");
  sim.step(0.016f, eyePos, {}, kMaxEyeClearanceM + 1.0, 20.0);
  check(sim.activeCount() == 0, "high-vista eye clearance must clear to 0 active");

  // Underwater camera cull (< -0.05 m water clearance)
  sim.emitContact(ev);
  check(sim.activeCount() > 0, "re-emitted contact must activate");
  sim.step(0.016f, eyePos, {}, 0.5, -0.25);
  check(sim.activeCount() == 0, "underwater camera must clear to 0 active");

  // NaN / Inf safety
  const float nanF = std::numeric_limits<float>::quiet_NaN();
  const double nanD = std::numeric_limits<double>::quiet_NaN();
  const float infF = std::numeric_limits<float>::infinity();
  ContactEvent bad = ev;
  bad.worldPos = {nanD, 600000.0, 0.0};
  sim.emitContact(bad);
  check(sim.activeCount() == 0, "NaN worldPos contact must be rejected");
  bad = ev;
  bad.velocity = {infF, 0.f, 0.f};
  sim.emitContact(bad);
  check(sim.activeCount() == 0, "Inf velocity contact must be rejected");
  bad = ev;
  bad.impulse = nanF;
  sim.emitContact(bad);
  check(sim.activeCount() == 0, "NaN impulse contact must be rejected");

  sim.emitContact(ev);
  sim.step(nanF, eyePos, {nanF, 0.f, 0.f}, 1.0, 10.0);
  check(sim.activeCount() > 0, "NaN dt/wind must safely no-op without corrupting state");
  for (const auto &p : sim.particles()) {
    if (p.alive)
      check(isFinite3d(p.worldPos) && isFinite3f(p.vel),
            "particles must stay strictly finite after NaN dt/wind");
  }

  // A/B toggle (setEnabled(false) + OUTCROP_NO_MICRO_DISTURBANCE=1)
  sim.setEnabled(false);
  check(sim.activeCount() == 0, "setEnabled(false) must immediately clear active particles");
  sim.emitContact(ev);
  check(sim.activeCount() == 0, "disabled sim must emit 0 particles");

  setenv("OUTCROP_NO_MICRO_DISTURBANCE", "1", 1);
  {
    MicroDisturbanceRenderer disabledRenderer;
    check(!disabledRenderer.enabled,
          "OUTCROP_NO_MICRO_DISTURBANCE=1 must disable MicroDisturbanceRenderer");
    check(!disabledRenderer.drawing(),
          "disabled renderer must report drawing() == false");
  }
  unsetenv("OUTCROP_NO_MICRO_DISTURBANCE");
}

void testStrictGlShadersAndSceneWiring() {
  setenv("OUTCROP_STRICT_SHADER_LOG", "1", 1);
  unsetenv("OUTCROP_NO_MICRO_DISTURBANCE");

  Display display;
  Options o;
  o.width = 128;
  o.height = 128;
  o.capture = "hidden";
  try {
    display.open(o);
    if (!GLEW_VERSION_4_6)
      std::exit(77);
  } catch (const std::exception &e) {
    std::printf("skip GPU micro-disturbance test: %s\n", e.what());
    std::exit(77);
  }
  while (glGetError() != GL_NO_ERROR) {}

  // 1. Direct strict-GL shader compilation (throws on any warning or non-empty log)
  {
    Program particleProg(disturbanceParticleVertex.c_str(),
                         disturbanceParticleFragment.c_str());
    Program crownProg(disturbanceCrownVertex.c_str(),
                      disturbanceCrownFragment.c_str());
    check(particleProg.id != 0 && crownProg.id != 0,
          "both micro-disturbance GLSL 460 programs must compile and link cleanly");
    check(glGetError() == GL_NO_ERROR,
          "GL error after strict-GL shader compilation");
  }

  // 2. End-to-end PlanetScene verification:
  //    a) Static vista shot -> strictly 0 particles, drawing() == false, GL 0x0
  //    b) Demo mode on micro-woodland -> active particles, drawing() == true, GL 0x0
  //    c) Demo mode on micro-riparian -> active splash crown + droplets/ripples, GL 0x0
  {
    planet::PlanetScene scene;
    scene.offline = true;
    scene.microDisturbanceDemo = false;

    scene.visit("woodland-canopy", 2500.0);
    scene.draw(128, 128, 2500.0, 0.0);
    check(!scene.microDisturbance.drawing() &&
              scene.microDisturbance.activeParticleCount() == 0 &&
              scene.microDisturbance.activeCrownCount() == 0,
          "static woodland-canopy vista must have strictly 0 disturbance draws");
    check(glGetError() == GL_NO_ERROR, "GL 0x0 on static vista");

    scene.microDisturbanceDemo = true;
    scene.visit("micro-woodland", 2500.0);
    scene.draw(128, 128, 2500.0, 1.0 / 60.0);
    check(scene.microDisturbance.drawing() &&
              scene.microDisturbance.activeParticleCount() > 10,
          "micro-woodland demo must render active leaf-litter/spore disturbance");
    check(glGetError() == GL_NO_ERROR, "GL 0x0 on micro-woodland demo render");

    scene.microDisturbance.clear();
    scene.visit("micro-riparian", 1200.0);
    scene.draw(128, 128, 1200.0, 1.0 / 60.0);
    check(scene.microDisturbance.drawing() &&
              scene.microDisturbance.activeParticleCount() > 10 &&
              scene.microDisturbance.activeCrownCount() > 0,
          "micro-riparian demo must render active shallow-water splash crown + droplets");
    check(glGetError() == GL_NO_ERROR, "GL 0x0 on micro-riparian demo render");
  }
}

} // namespace

int main() {
  try {
    testSurfaceClassification();
    testDistanceFadeAndNaNGuards();
    testRingBufferDeterminismDecayAndPhysics();
    testVistaCullNaNAndToggle();
    testStrictGlShadersAndSceneWiring();
    std::printf("planet_micro_disturbance_test: ALL PASS\n");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
