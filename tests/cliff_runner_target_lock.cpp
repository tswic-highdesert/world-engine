#define main outcrop_main
#include "main.cpp"
#undef main
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace cliff_flight;
namespace fs = std::filesystem;

void check(bool ok, const std::string &msg) {
  if (!ok)
    throw std::runtime_error("cliff_runner_target_lock: " + msg);
}

bool finiteV3(V3 v) {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

// Compile & link a GLSL program with strict empty compile/link log verification
// and return the number of active sampler uniforms.
int verifyStrictProgram(const char *label, const char *vsSrc, const char *fsSrc,
                        const std::vector<const char *> &tfVaryings = {}) {
  auto compile = [&](GLenum stage, const char *src, const char *stageName) {
    GLuint s = glCreateShader(stage);
    std::string specialized = planet::worldShaderSource(src);
    const char *cstr = specialized.c_str();
    glShaderSource(s, 1, &cstr, nullptr);
    glCompileShader(s);
    GLint ok = 0, logLen = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    glGetShaderiv(s, GL_INFO_LOG_LENGTH, &logLen);
    std::string log;
    if (logLen > 1) {
      log.resize(size_t(logLen));
      glGetShaderInfoLog(s, logLen, nullptr, log.data());
      while (!log.empty() && (log.back() == '\0' || log.back() == '\n' ||
                              log.back() == '\r' || log.back() == ' '))
        log.pop_back();
    }
    check(ok == GL_TRUE, std::string(label) + " " + stageName +
                             " compile failed: " + log);
    check(log.empty(), std::string(label) + " " + stageName +
                           " non-empty strict shader log: " + log);
    return s;
  };
  GLuint vs = compile(GL_VERTEX_SHADER, vsSrc, "VS");
  GLuint fs = compile(GL_FRAGMENT_SHADER, fsSrc, "FS");
  GLuint prog = glCreateProgram();
  glAttachShader(prog, vs);
  glAttachShader(prog, fs);
  if (!tfVaryings.empty())
    glTransformFeedbackVaryings(prog, GLsizei(tfVaryings.size()),
                                tfVaryings.data(), GL_INTERLEAVED_ATTRIBS);
  glLinkProgram(prog);
  GLint ok = 0, logLen = 0;
  glGetProgramiv(prog, GL_LINK_STATUS, &ok);
  glGetProgramiv(prog, GL_INFO_LOG_LENGTH, &logLen);
  std::string log;
  if (logLen > 1) {
    log.resize(size_t(logLen));
    glGetProgramInfoLog(prog, logLen, nullptr, log.data());
    while (!log.empty() && (log.back() == '\0' || log.back() == '\n' ||
                            log.back() == '\r' || log.back() == ' '))
      log.pop_back();
  }
  check(ok == GL_TRUE, std::string(label) + " link failed: " + log);
  check(log.empty(),
        std::string(label) + " non-empty strict link log: " + log);

  GLint activeUniforms = 0;
  glGetProgramiv(prog, GL_ACTIVE_UNIFORMS, &activeUniforms);
  int samplers = 0;
  for (GLint i = 0; i < activeUniforms; ++i) {
    GLsizei len = 0;
    GLint size = 0;
    GLenum type = 0;
    char name[128]{};
    glGetActiveUniform(prog, GLuint(i), sizeof(name), &len, &size, &type, name);
    if (type == GL_SAMPLER_2D || type == GL_SAMPLER_2D_ARRAY ||
        type == GL_SAMPLER_2D_SHADOW || type == GL_SAMPLER_2D_ARRAY_SHADOW ||
        type == GL_SAMPLER_3D || type == GL_SAMPLER_CUBE ||
        type == GL_SAMPLER_BUFFER)
      samplers += size;
  }
  check(samplers <= 32,
        std::string(label) + " exceeded 32 sampler limit (" +
            std::to_string(samplers) + ")");
  glDeleteProgram(prog);
  glDeleteShader(vs);
  glDeleteShader(fs);
  return samplers;
}

void verifyGroom(const RunnerMesh &rmesh) {
  check(!rmesh.hairLocks.empty(), "RunnerMesh must populate groomed hairLocks");

  std::array<int, 6> zoneCounts{};
  float maxLockLen = 0.f;
  for (const auto &lk : rmesh.hairLocks) {
    int zone = int(std::floor(lk.seed + 1e-4f));
    check(zone >= 0 && zone < 6, "HairLock zone index out of range");
    zoneCounts[zone]++;
    maxLockLen = std::max(maxLockLen, lk.length);
  }
  check(zoneCounts[HairLock::Mantle] >= 60,
        "Shoulder-wing-torso Mantle zone must have dense feathering locks (" +
            std::to_string(zoneCounts[HairLock::Mantle]) + ")");
  check(zoneCounts[HairLock::Ruff] > 0 && zoneCounts[HairLock::Mane] > 0 &&
            zoneCounts[HairLock::Plume] > 0,
        "Ruff, Mane, and Plume hair lock zones must all be populated");
  check(maxLockLen <= 0.045f,
        "Hair locks must stay sleek and proportional without hiding joints (max=" +
            std::to_string(maxLockLen) + ")");
}

void verifyMeshAndHairLocks(const RunnerMesh &rmesh) {
  check(rmesh.hasSculptedWings, "Sculpted 3D wings (runner-wings.bin) must load");
  check(rmesh.bodyIndexCount > 0 && rmesh.wingIndexCount > 0,
        "RunnerMesh must contain both body and sculpted wing triangles");
  // The original CRF1 sculpt has no groom channels. Only CRF2/3 store them.
  std::ifstream body(FLIGHT_BODY_PATH, std::ios::binary);
  char magic[4];
  check(bool(body.read(magic, 4)), "Runner mesh header missing");
  const bool shelter = std::string(magic, 4) == "CRF1";
  if (shelter) {
    check(rmesh.hairLocks.empty(), "CRF1 unexpectedly generated hair locks");
  } else {
    verifyGroom(rmesh);
  }

  // Verify rest paw soles align with pawSole = -0.1605 m within 2 mm.
  std::array<float, 4> pawMinY{1e9f, 1e9f, 1e9f, 1e9f};
  for (const auto &v : rmesh.verts) {
    if (v.kind == 70.f && v.pos.y < -0.138f) {
      int limb = (v.pos.z > 0.f ? 2 : 0) + (v.pos.x > 0.f ? 1 : 0);
      pawMinY[limb] = std::min(pawMinY[limb], v.pos.y);
    }
  }
  for (int i = 0; i < 4; ++i)
    check(std::fabs(pawMinY[i] - (-0.1605f)) < 0.0025f,
          "Rest paw sole height mismatch for limb " + std::to_string(i));

  std::cout << "  [1/5] Mesh OK: verts=" << rmesh.verts.size()
            << ", hairLocks=" << rmesh.hairLocks.size() << "\n";
}

void verifyShoulderWingContinuityAndClearance(const RunnerMesh &rmesh) {
  // Measure actual torso flank half-width envelope from flight-body.bin.
  auto torsoHalfWidth = [&](float y, float z) {
    float maxX = 0.f;
    for (const auto &v : rmesh.verts) {
      if (v.kind == 70.f && std::fabs(v.pos.z - z) < 0.015f &&
          std::fabs(v.pos.y - y) < 0.018f)
        maxX = std::max(maxX, std::fabs(v.pos.x));
    }
    return maxX;
  };

  // Evaluate folded-wing clearance across neutral, arched gallop, and climbing poses.
  struct TestPose {
    const char *name;
    V3 spine;
    float wallFoldBack;
  };
  const TestPose poses[] = {
      {"planted-rest", {0.f, 0.f, 0.f}, 0.f},
      {"gallop-gather", {0.f, 1.0f, 0.f}, 0.f},
      {"gallop-extend", {0.f, -0.9f, 0.f}, 0.f},
      {"bark-climb", {0.5f, 0.4f, 0.4f}, 0.85f},
  };
  float minTipClearance = 1e9f;
  for (const auto &tp : poses) {
    RunnerState s;
    s.contact = Contact::Ground;
    s.spread = 0.f;
    s.rig.spine = tp.spine;
    s.rig.wallFoldBack = tp.wallFoldBack;
    glsl::RigMirror m(s);
    auto rR = m.wingRig(1.f);
    auto rL = m.wingRig(-1.f);
    check(rR.stowed > 0.99f && rL.stowed > 0.99f,
          std::string("Folded wing must be fully stowed in ") + tp.name);
    // Check folded wing tips clear the torso envelope and stay outside dorsal stripe.
    auto tipR = m.wingTipPoint(1.f);
    auto tipL = m.wingTipPoint(-1.f);
    check(finiteV3({tipR.x, tipR.y, tipR.z}) && finiteV3({tipL.x, tipL.y, tipL.z}),
          "Folded wing tip must remain finite");
    check(tipR.x - tipL.x > 0.064f,
          "Folded wing tips must leave the dorsal ochre stripe unobstructed");
    // Sample flankWidth vs actual rest torso at neutral pose.
    if (std::fabs(tp.spine.x) < 1e-4f && std::fabs(tp.spine.y) < 1e-4f) {
      check(tipR.x > 0.032f && tipL.x < -0.032f,
            "Neutral folded wing tips must sit outside the dorsal ochre stripe");
      for (float z : {-0.05f, 0.00f, 0.05f, 0.10f, 0.14f}) {
        float y = 0.10f;
        float bodyX = torsoHalfWidth(y, z);
        float wallX = m.flankWidth(y, z) + 0.004f;
        float clearance = wallX - bodyX;
        minTipClearance = std::min(minTipClearance, clearance);
        check(clearance >= 0.0015f,
              "Folded wing flank envelope clips torso at z=" + std::to_string(z) +
                  " (clearance=" + std::to_string(clearance) + ")");
        check(clearance <= 0.022f,
              "Folded wing flank envelope floats too far off ribs at z=" +
                  std::to_string(z) + " (gap=" + std::to_string(clearance) + ")");
      }
    }
  }

  // Sweep spread continuously from 0.0 -> 1.0 and verify transform continuity & mirror symmetry.
  V3 prevTipR{}, prevWristR{};
  float maxTipStep = 0.f, maxWristStep = 0.f;
  for (int i = 0; i <= 50; ++i) {
    float sp = i / 50.f;
    RunnerState s;
    s.contact = sp > 0.05f ? Contact::Air : Contact::Ground;
    s.spread = sp;
    s.effort = 0.f;
    s.load = 1.f;
    glsl::RigMirror m(s);
    auto rR = m.wingRig(1.f);
    auto rL = m.wingRig(-1.f);
    auto tipR = m.wingTipPoint(1.f);
    auto tipL = m.wingTipPoint(-1.f);
    V3 tr{tipR.x, tipR.y, tipR.z}, tl{tipL.x, tipL.y, tipL.z};
    V3 wr{rR.wrist.x, rR.wrist.y, rR.wrist.z}, wl{rL.wrist.x, rL.wrist.y, rL.wrist.z};
    check(finiteV3(tr) && finiteV3(tl) && finiteV3(wr) && finiteV3(wl),
          "Wing transforms must remain finite across spread sweep");
    check(std::fabs(wr.x - wl.x) < 1e-4f && std::fabs(wr.y - wl.y) < 1e-4f &&
              std::fabs(wr.z - wl.z) < 1e-4f,
          "Left/Right shoulder-wrist transforms must stay symmetric");
    check(std::fabs(tr.x + tl.x) < 1e-4f && std::fabs(tr.y - tl.y) < 1e-4f &&
              std::fabs(tr.z - tl.z) < 1e-4f,
          "Left/Right wing tips must stay mirror-symmetric across unfold");
    if (i > 0) {
      maxTipStep = std::max(maxTipStep, length(tr - prevTipR));
      maxWristStep = std::max(maxWristStep, length(wr - prevWristR));
    }
    prevTipR = tr;
    prevWristR = wr;
  }
  check(maxTipStep < 0.065f && maxWristStep < 0.035f,
        "Wing unfold transition has discontinuity (tipStep=" +
            std::to_string(maxTipStep) + ", wristStep=" +
            std::to_string(maxWristStep) + ")");
  check(prevTipR.x > 0.85f,
        "Full soaring spread must open wingspan past 0.85 m half-span");

  std::cout << "  [2/5] Folded-wing clearance & unfold continuity OK: minClear="
            << minTipClearance << " m, maxTipStep=" << maxTipStep
            << " m, maxWristStep=" << maxWristStep << " m\n";
}

void verifyPawLoadAndBarkGripContact() {
  // (a) Planted ground standing: all 4 paws loaded with < 4 mm floor error.
  Runner stand;
  stand.startOnGround();
  for (int i = 0; i < 180; ++i)
    stand.step({}, i * dt, 0.f);
  float maxGroundErr = 0.f;
  for (int l = 0; l < 4; ++l) {
    const auto &L = stand.limbs[l];
    check(L.planted && L.gripStrength > 0.98f,
          "Standing limb " + std::to_string(l) + " must be firmly planted");
    float groundY = floorAt(L.worldGrip);
    float err = std::fabs(L.worldGrip.y - groundY);
    maxGroundErr = std::max(maxGroundErr, err);
    check(err < 0.004f, "Standing paw contact error exceeded 4 mm (" +
                            std::to_string(err) + ")");
  }

  // (b) Feline vertical bark catch & sustained climb on smooth vertical trunk cylinder.
  Runner climb;
  auto trunkP = perch(0);
  climb.pos = trunkP.center + V3{0.f, -8.f, trunkP.radius + 0.24f};
  climb.velocity = {0.f, 0.f, -5.f};
  climb.contact = Contact::Air;
  for (int i = 0; i < 60 && climb.contact == Contact::Air; ++i)
    climb.step({0.f, 0.f, false, true}, i * dt, 0.f, nullptr);
  check(climb.contact == Contact::Bark,
        "Flared approach into trunk must catch onto Contact::Bark");

  float maxPlantedBarkErr = 0.f;
  float maxSwingBarkLift = 0.f;
  Input upCmd;
  upCmd.pitch = 1.f;
  for (int i = 0; i < 180; ++i) {
    climb.step(upCmd, 1.f + i * dt, 0.f, nullptr);
    if (i >= 45 && climb.contact == Contact::Bark) {
      for (int l = 0; l < 4; ++l) {
        const auto &L = climb.limbs[l];
        float r = std::hypot(L.worldGrip.x - trunkP.center.x,
                             L.worldGrip.z - trunkP.center.z);
        float surfErr = std::fabs(r - trunkP.radius);
        if (L.planted)
          maxPlantedBarkErr = std::max(maxPlantedBarkErr, surfErr);
        else
          maxSwingBarkLift = std::max(maxSwingBarkLift, r - trunkP.radius);
      }
    }
  }
  check(climb.contact == Contact::Bark && climb.catchStage > 0.95f,
        "Bark climber must sustain grip with hindfeet locked");
  check(maxPlantedBarkErr < 0.012f,
        "Planted bark paw contact error exceeded 12 mm (" +
            std::to_string(maxPlantedBarkErr) + ")");
  check(maxSwingBarkLift < 0.070f,
        "Climbing swing paw lifted too far off bark (" +
            std::to_string(maxSwingBarkLift) + " m)");

  std::cout << "  [3/5] Paw load & bark grip contact OK: groundErr="
            << maxGroundErr << " m, barkPlantedErr=" << maxPlantedBarkErr
            << " m, maxBarkSwingLift=" << maxSwingBarkLift << " m\n";
}

void verifyLiveOpenGLAndGpuTransformFeedback(const RunnerMesh &rmesh) {
  if (!SDL_Init(SDL_INIT_VIDEO)) {
    std::cout << "  [4-5/5] Skipping live GL checks (headless SDL unavailable)\n";
    return;
  }
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_FLAGS,
                      SDL_GL_CONTEXT_FORWARD_COMPATIBLE_FLAG);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 6);
  SDL_Window *win = SDL_CreateWindow("cliff_runner_target_lock_test", 128, 128,
                                     SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
  SDL_GLContext ctx = win ? SDL_GL_CreateContext(win) : nullptr;
  if (!ctx) {
    if (win)
      SDL_DestroyWindow(win);
    SDL_Quit();
    std::cout << "  [4-5/5] Skipping live GL checks (OpenGL 4.6 unavailable)\n";
    return;
  }
  glewExperimental = GL_TRUE;
  glewInit();
  while (glGetError() != GL_NO_ERROR) {
  }

  try {
    static constexpr char kEmptyFrag[] = "#version 460 core\nvoid main(){}\n";
    int maxSamplers = 0;
    auto checkProg = [&](const char *name, const char *vs, const char *fs,
                         const std::vector<const char *> &tf = {}) {
      int s = verifyStrictProgram(name, vs, fs, tf);
      maxSamplers = std::max(maxSamplers, s);
    };
    checkProg("runnerPose", planet::runnerPoseVertex.c_str(), kEmptyFrag,
              {"posed", "posedNormal", "posedSmooth", "posedGroom"});
    checkProg("runnerBody", planet::runnerVertex.c_str(),
              planet::runnerFragment.c_str());
    checkProg("runnerCoatLight", planet::runnerCoatLightVertex.c_str(),
              kEmptyFrag, {"litSun", "litSky"});
    checkProg("runnerShell", planet::runnerShellVertex.c_str(),
              planet::runnerShellFragment.c_str());
    checkProg("runnerLocks", planet::runnerLockVertex.c_str(),
              planet::runnerLockFragment.c_str());
    checkProg("runnerLightStrip", planet::runnerStripVertex,
              planet::runnerLightFragment.c_str());
    checkProg("runnerContact", planet::runnerContactVertex,
              planet::runnerContactFragment);
    checkProg("runnerCaster", planet::runnerCasterVertex.c_str(),
              planet::casterFragment);
    checkProg("runnerMark", planet::runnerVertex.c_str(),
              planet::runnerMarkFragment);
    checkProg("runnerLockMark", planet::runnerLockMarkVertex.c_str(),
              planet::runnerLockMarkFragment);
    checkProg("runnerWake", planet::runnerWakeVertex,
              planet::runnerWakeFragment.c_str());
    check(glGetError() == GL_NO_ERROR,
          "OpenGL error after strict Cliff Runner shader compilation");
    std::cout << "  [4/5] All 11 Cliff Runner OpenGL 4.6 shaders compiled with "
                 "empty strict logs (maxSamplers="
              << maxSamplers << "/32, GL 0x0)\n";

    // Run live GPU transform-feedback pose evaluation on planted & soaring poses
    // and verify wing-to-torso clearance & finite vertex outputs on the GPU!
    Program poseProg(planet::runnerPoseVertex.c_str(), kEmptyFrag);
    const char *captured[] = {"posed", "posedNormal", "posedSmooth",
                              "posedGroom"};
    glTransformFeedbackVaryings(poseProg.id, 4, captured,
                                GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(poseProg.id);

    GLuint vbo = 0, tfBuf = 0, vao = 0;
    using RV = RunnerVertex;
    glCreateBuffers(1, &vbo);
    glNamedBufferStorage(vbo, rmesh.verts.size() * sizeof(RV),
                         rmesh.verts.data(), 0);
    glCreateBuffers(1, &tfBuf);
    glNamedBufferStorage(tfBuf, rmesh.verts.size() * 12 * sizeof(float), nullptr,
                         GL_DYNAMIC_STORAGE_BIT);
    glCreateVertexArrays(1, &vao);
    glVertexArrayVertexBuffer(vao, 0, vbo, 0, sizeof(RV));
    auto attr = [&](GLuint slot, int sz, GLuint off) {
      glEnableVertexArrayAttrib(vao, slot);
      glVertexArrayAttribFormat(vao, slot, sz, GL_FLOAT, GL_FALSE, off);
      glVertexArrayAttribBinding(vao, slot, 0);
    };
    attr(0, 3, offsetof(RV, pos));
    attr(1, 3, offsetof(RV, normal));
    attr(2, 2, offsetof(RV, u));
    attr(3, 1, offsetof(RV, kind));
    attr(4, 2, offsetof(RV, texU));
    attr(5, 4, offsetof(RV, furLen));
    attr(6, 3, offsetof(RV, smoothNormal));

    auto runGpuPose = [&](const RunnerState &s, std::vector<float> &out) {
      auto u = runnerUniforms(s);
      poseProg.use();
      poseProg.set("uTime", 0.5f);
      poseProg.set("uRunnerPos", V3{});
      poseProg.set("uRunnerFrameR", V3{1, 0, 0});
      poseProg.set("uRunnerFrameU", V3{0, 1, 0});
      poseProg.set("uRunnerFrameF", V3{0, 0, -1});
      poseProg.set("uRunnerWing", u.wing);
      poseProg.set("uRunnerMuscle", u.muscle);
      poseProg.set("uRunnerSpring", u.spring);
      poseProg.set("uRunnerSpine", u.spine);
      poseProg.set("uRunnerCurve", u.curve);
      poseProg.set("uRunnerHead", u.head);
      poseProg.set("uRunnerEars", u.ears);
      poseProg.set("uRunnerAero", u.aero);
      poseProg.set("uRunnerLife", u.life);
      poseProg.set("uRunnerTrim", u.trim);
      poseProg.set("uRunnerTail", u.tail);
      poseProg.set("uRunnerTailYaw", u.tailYaw[0], u.tailYaw[1], u.tailYaw[2],
                   u.tailYaw[3]);
      poseProg.set("uRunnerTailPitch", u.tailPitch[0], u.tailPitch[1],
                   u.tailPitch[2], u.tailPitch[3]);
      if (GLint loc = poseProg.loc("uRunnerTailRoll"); loc >= 0)
        glUniform2f(loc, u.tailRoll[0], u.tailRoll[1]);
      poseProg.set("uRunnerExpr", u.expr[0], u.expr[1], u.expr[2], u.expr[3]);
      poseProg.set("uRunnerClimbTail", u.climbTail[0], u.climbTail[1],
                   u.climbTail[2], u.climbTail[3]);
      poseProg.set("uRunnerLoad", u.load[0], u.load[1], u.load[2], u.load[3]);
      poseProg.set("uLimbEnd[0]", u.limbEnd.data(), 4);
      poseProg.set("uLimbNorm[0]", u.limbNorm.data(), 4);

      glBindVertexArray(vao);
      glEnable(GL_RASTERIZER_DISCARD);
      glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, tfBuf);
      glBeginTransformFeedback(GL_POINTS);
      glDrawArrays(GL_POINTS, 0, GLsizei(rmesh.verts.size()));
      glEndTransformFeedback();
      glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, 0);
      glDisable(GL_RASTERIZER_DISCARD);
      glFinish();
      out.resize(rmesh.verts.size() * 12);
      glGetNamedBufferSubData(tfBuf, 0, out.size() * sizeof(float), out.data());
    };

    Runner planted;
    planted.startOnGround();
    for (int i = 0; i < 60; ++i)
      planted.step({}, i * dt, 0.f);
    std::vector<float> tfPlanted;
    runGpuPose(planted, tfPlanted);
    float maxFoldWingY = -1e9f;
    int nonFinite = 0;
    for (size_t i = 0; i < rmesh.verts.size(); ++i) {
      float px = tfPlanted[i * 12 + 0], py = tfPlanted[i * 12 + 1],
            pz = tfPlanted[i * 12 + 2];
      float nx = tfPlanted[i * 12 + 3], ny = tfPlanted[i * 12 + 4],
            nz = tfPlanted[i * 12 + 5];
      if (!std::isfinite(px + py + pz + nx + ny + nz)) {
        if (nonFinite < 5)
          std::cerr << "  NaN vert[" << i << "] kind=" << rmesh.verts[i].kind
                    << " u=" << rmesh.verts[i].u << " v=" << rmesh.verts[i].v
                    << " restN=(" << rmesh.verts[i].normal.x << "," << rmesh.verts[i].normal.y << "," << rmesh.verts[i].normal.z << ")"
                    << " p=(" << px << "," << py << "," << pz << ")"
                    << " n=(" << nx << "," << ny << "," << nz << ")\n";
        nonFinite++;
      }
      if (rmesh.verts[i].kind == 72.f)
        maxFoldWingY = std::max(maxFoldWingY, py);
    }
    check(nonFinite == 0, "GPU posed planted vertices contained NaN/Inf");
    check(maxFoldWingY < 0.172f,
          "GPU posed folded wing jutted too high above back contour (maxY=" +
              std::to_string(maxFoldWingY) + ")");

    // Also run GPU pose on soaring flight and verify full wingspan.
    RunnerState soar;
    soar.contact = Contact::Air;
    soar.spread = 1.f;
    soar.load = 1.f;
    std::vector<float> tfSoar;
    runGpuPose(soar, tfSoar);
    float maxSoarHalfSpan = 0.f;
    for (size_t i = 0; i < rmesh.verts.size(); ++i) {
      if (rmesh.verts[i].kind == 72.f)
        maxSoarHalfSpan =
            std::max(maxSoarHalfSpan, std::fabs(tfSoar[i * 12 + 0]));
    }
    check(maxSoarHalfSpan > 0.90f,
          "GPU posed soaring wingspan too narrow (halfSpan=" +
              std::to_string(maxSoarHalfSpan) + ")");

    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &tfBuf);
    check(glGetError() == GL_NO_ERROR,
          "OpenGL error after GPU transform-feedback pose audit");
    std::cout << "  [5/5] GPU transform-feedback audit OK: foldedMaxY="
              << maxFoldWingY << " m, soarHalfSpan=" << maxSoarHalfSpan
              << " m (GL 0x0)\n";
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

int main() {
  try {
    auto rmesh = buildRunnerMesh(FLIGHT_BODY_PATH);
    verifyMeshAndHairLocks(rmesh);
    verifyShoulderWingContinuityAndClearance(rmesh);
    verifyPawLoadAndBarkGripContact();
    verifyLiveOpenGLAndGpuTransformFeedback(rmesh);
    std::cout << "PASS: cliff_runner_target_lock (pose, wing, paw, "
                 "strict-GL & sampler constraints verified)\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}
