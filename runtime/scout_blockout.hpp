#pragma once
#include "world_seed_shader.hpp"

#include "common.hpp"
#include "planet_render_state.hpp"
#include "scout_types.hpp"

#include <GL/glew.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace orbital_scout {

// Concept-faithful, articulated hard-surface 3D blockout renderer for the
// Crusader/Aero Lifting-Body Swing-X Orbital Scout (orbital-scout-v1-aero-lifting).
//
// Body frame convention (+X right, +Y up, -Z nose, +Z aft):
//   - Overall length: ~15.0 m (z = -7.60 nosecap to +7.35 aft thruster nozzles)
//   - Open X-wing span: ~14.4 m (sFoilDeploy = 1.0)
//   - Closed hypersonic delta span: ~8.2 m (sFoilDeploy = 0.0)
//   - Deployed uncompressed wheel bottom: y = -2.05 m
class ScoutBlockoutRenderer {
public:
  ScoutBlockoutRenderer() = default;
  ScoutBlockoutRenderer(const ScoutBlockoutRenderer &) = delete;
  ScoutBlockoutRenderer &operator=(const ScoutBlockoutRenderer &) = delete;

  ScoutBlockoutRenderer(ScoutBlockoutRenderer &&other) noexcept { *this = std::move(other); }
  ScoutBlockoutRenderer &operator=(ScoutBlockoutRenderer &&other) noexcept {
    if (this == &other)
      return *this;
    destroyGL();
    initialized_ = other.initialized_;
    opaqueProg_ = other.opaqueProg_;
    shadowProg_ = other.shadowProg_;
    vao_ = other.vao_;
    vbo_ = other.vbo_;
    ibo_ = other.ibo_;
    parts_ = other.parts_;
    uOpaque_ = other.uOpaque_;
    uShadowMvp_ = other.uShadowMvp_;
    other.initialized_ = false;
    other.opaqueProg_ = 0;
    other.shadowProg_ = 0;
    other.vao_ = 0;
    other.vbo_ = 0;
    other.ibo_ = 0;
    return *this;
  }

  ~ScoutBlockoutRenderer() { destroyGL(); }

  // ---------------------------------------------------------------------------
  // Exact Anchor Query Helpers (craft body frame: +X right, +Y up, -Z nose)
  // ---------------------------------------------------------------------------

  // Returns the 4 main aft thruster nozzle exit centers in craft-local space.
  // Order: [0]=Upper-Left, [1]=Upper-Right, [2]=Lower-Left, [3]=Lower-Right.
  static std::array<V3, 4> nozzleLocalPositions(float sFoilDeploy) {
    const float s = smooth01(sFoilDeploy);
    std::array<V3, 4> out{};
    for (int i = 0; i < 4; ++i) {
      const WingKinematics k = wingKinematics(i, s);
      // Nacelle barrel aft exit sits at local z = +4.88 behind nacelle root.
      out[i] = transformPoint(k.nacelleModel, V3{0.f, 0.f, 4.88f});
    }
    return out;
  }

  // Returns the 4 wingtip sensor pod / contrail anchor points in craft-local space.
  // Order: [0]=Upper-Left, [1]=Upper-Right, [2]=Lower-Left, [3]=Lower-Right.
  static std::array<V3, 4> wingtipLocalPositions(float sFoilDeploy) {
    const float s = smooth01(sFoilDeploy);
    std::array<V3, 4> out{};
    for (int i = 0; i < 4; ++i) {
      const WingKinematics k = wingKinematics(i, s);
      const float sx = (i == 0 || i == 2) ? -1.f : 1.f;
      // Outer blade tip sits at u = kOuterLen along local span (+/-X).
      out[i] = transformPoint(k.outerWingModel, V3{sx * kOuterWingLen, 0.f, 0.f});
    }
    return out;
  }

  // First-person pilot eye point inside the bubble canopy (clear view over MFD dash).
  static V3 cockpitEyeLocal() { return V3{0.f, 1.15f, -2.55f}; }

  // Positive vertical distance (metres) from craft origin down to lowest ground contact.
  // Fully deployed & uncompressed (gearDeploy=1, gearCompression=0) => 2.05 m
  // (wheel bottoms at local y = -2.05 m). Compresses up to 0.28 m; retracted belly = 0.58 m.
  static float gearGroundOffset(float gearDeploy, float gearCompression) {
    const float strutT = smoothRange(0.18f, 1.00f, gearDeploy);
    const float comp = std::clamp(gearCompression, 0.f, 1.f);
    const float deployedDist = kGearWheelBottomDist - kGearOleoStroke * comp;
    return kBellyClearanceDist + (deployedDist - kBellyClearanceDist) * strutT;
  }

  // Optional eager GPU initialization (also triggered lazily on first draw call).
  void init() { ensureInitialized(); }

  // ---------------------------------------------------------------------------
  // Phase 2 Opaque + Canopy Glass Pass (Reversed-Z & Camera-Relative Double)
  // ---------------------------------------------------------------------------
  void drawOpaque(const planet::RenderFrame &frame,
                  const planet::SkyProbeBindings &sky,
                  const ScoutTelemetry &t,
                  bool cockpitView = false) {
    ensureInitialized();

    const Matrix proj = frame.reversedZ
                            ? perspectiveReversedZ(frame.fov, frame.aspect, frame.nearZ,
                                                   frame.jitterX, frame.jitterY)
                            : perspective(frame.fov, frame.aspect, frame.nearZ, frame.farZ);
    const Matrix craftToCamRel = craftWorldToRelative(t, frame.eyeD);
    const V3 planetUp = planetUpAt(t.position);

    // Save GL state we touch so PlanetScene passes remain undisturbed.
    const GLboolean prevCull = glIsEnabled(GL_CULL_FACE);
    GLint prevCullFace = GL_BACK;
    glGetIntegerv(GL_CULL_FACE_MODE, &prevCullFace);
    const GLboolean prevBlend = glIsEnabled(GL_BLEND);
    GLint prevSrcRgb = GL_ONE, prevDstRgb = GL_ZERO, prevSrcA = GL_ONE, prevDstA = GL_ZERO;
    glGetIntegerv(GL_BLEND_SRC_RGB, &prevSrcRgb);
    glGetIntegerv(GL_BLEND_DST_RGB, &prevDstRgb);
    glGetIntegerv(GL_BLEND_SRC_ALPHA, &prevSrcA);
    glGetIntegerv(GL_BLEND_DST_ALPHA, &prevDstA);
    GLboolean prevDepthMask = GL_TRUE;
    glGetBooleanv(GL_DEPTH_WRITEMASK, &prevDepthMask);

    glUseProgram(opaqueProg_);
    glBindVertexArray(vao_);

    // Common per-frame uniforms.
    glUniformMatrix4fv(uOpaque_.projection, 1, GL_FALSE, proj.e.data());
    glUniformMatrix4fv(uOpaque_.craftToCamRel, 1, GL_FALSE, craftToCamRel.e.data());
    glUniform3f(uOpaque_.camRight, frame.right.x, frame.right.y, frame.right.z);
    glUniform3f(uOpaque_.camUp, frame.up.x, frame.up.y, frame.up.z);
    glUniform3f(uOpaque_.camForward, frame.forward.x, frame.forward.y, frame.forward.z);
    glUniform3f(uOpaque_.sunDir, frame.sun.x, frame.sun.y, frame.sun.z);
    glUniform3f(uOpaque_.planetUp, planetUp.x, planetUp.y, planetUp.z);
    glUniform1f(uOpaque_.altitudeASL, std::max(0.f, t.altitudeASL));
    glUniform3f(uOpaque_.skyZenith, sky.zenithColor.x, sky.zenithColor.y, sky.zenithColor.z);
    glUniform3f(uOpaque_.skyHorizon, sky.horizonColor.x, sky.horizonColor.y, sky.horizonColor.z);
    glUniform3f(uOpaque_.groundBounce, sky.groundBounce.x, sky.groundBounce.y, sky.groundBounce.z);
    glUniform3f(uOpaque_.sunTransmittance, sky.sunTransmittance.x, sky.sunTransmittance.y,
                sky.sunTransmittance.z);
    glUniform1f(uOpaque_.wetness, std::clamp(sky.wetness, 0.f, 1.f));
    glUniform1f(uOpaque_.lightningFlash, std::max(0.f, sky.lightningFlash));
    glUniform1f(uOpaque_.reentryHeat, std::clamp(t.reentryHeat, 0.f, 1.5f));
    glUniform1f(uOpaque_.hullTemp, std::clamp(t.hullTemp, 0.f, 1.5f));
    glUniform1f(uOpaque_.mainThrottle, std::clamp(t.mainThrottle, 0.f, 1.6f));
    glUniform1f(uOpaque_.vtolThrottle, std::clamp(t.vtolThrottle, 0.f, 1.2f));
    glUniform1f(uOpaque_.boostActive, t.boostActive ? 1.f : 0.f);
    glUniform1f(uOpaque_.canopyTint, std::clamp(t.canopyTint, 0.f, 1.f));

    // 1) Opaque hard-surface geometry pass.
    glDisable(GL_BLEND);
    glDepthMask(GL_TRUE);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);
    glUniform1f(uOpaque_.glassPass, 0.f);

    const Matrix id = matIdentity();
    drawPart(parts_.fuselage, id);
    drawPart(parts_.cockpitInterior, id);
    drawPart(parts_.canopyFrame, id);
    if (!cockpitView)
      drawPart(parts_.pilot, id);

    // 4 Articulated Variable-Geometry S-Foils + Nacelles + Elevons.
    const float s = smooth01(t.sFoilDeploy);
    for (int i = 0; i < 4; ++i) {
      const WingKinematics k = wingKinematics(i, s);
      const bool left = (i == 0 || i == 2);
      const float sx = left ? -1.f : 1.f;
      drawPart(left ? parts_.nacelleLeft : parts_.nacelleRight, k.nacelleModel);
      drawPart(left ? parts_.innerWingLeft : parts_.innerWingRight, k.innerWingModel);
      drawPart(left ? parts_.outerWingLeft : parts_.outerWingRight, k.outerWingModel);

      // Trailing-edge elevon deflection (pitch elevator + differential roll aileron).
      const float elevDeg =
          std::clamp(t.elevator * 18.f + sx * t.aileron * 16.f, -26.f, 26.f) *
          (0.35f + 0.65f * s);
      const float elevRad = elevDeg * kDeg2Rad;
      // Local hinge runs along the trailing edge of the inner wing at z = +1.05, y = 0.0.
      const Matrix elevonLocal =
          matTranslate(0.f, 0.f, kElevonHingeZ) *
          matRotateX(-elevRad) *
          matTranslate(0.f, 0.f, -kElevonHingeZ);
      drawPart(left ? parts_.elevonLeft : parts_.elevonRight, k.innerWingModel * elevonLocal);
    }

    // Ventral VTOL bay doors + dual recessed VTOL nozzles.
    const float vtolT = smooth01(t.vtolDeploy);
    const float vtolAngle = vtolT * 84.f * kDeg2Rad;
    drawPart(parts_.vtolNozzles, id);
    drawPart(parts_.vtolDoorLeft,
             matTranslate(-kVtolDoorHingeX, kBellyY, kVtolBayZ) *
                 matRotateZ(-vtolAngle));
    drawPart(parts_.vtolDoorRight,
             matTranslate(kVtolDoorHingeX, kBellyY, kVtolBayZ) *
                 matRotateZ(vtolAngle));

    // Tricycle twin-wheel landing gear + bay doors.
    drawLandingGear(t, [&](const MeshSlice &slice, const Matrix &m) { drawPart(slice, m); });

    // 2) Translucent panoramic bubble canopy + chin observation glass pass.
    //    Skip inner glass in 1st-person cockpitView so the mountain/orbital view
    //    through the 3D ochre canopy ribs stays razor-sharp without opaque-pass grid artifacts.
    if (!cockpitView) {
      glEnable(GL_BLEND);
      glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
      glDepthMask(GL_FALSE);
      glUniform1f(uOpaque_.glassPass, 1.f);
      glDisable(GL_CULL_FACE);
      drawPart(parts_.canopyGlass, id);
    }

    // Restore GL state cleanly.
    glDepthMask(prevDepthMask);
    if (prevBlend)
      glEnable(GL_BLEND);
    else
      glDisable(GL_BLEND);
    glBlendFuncSeparate(prevSrcRgb, prevDstRgb, prevSrcA, prevDstA);
    if (prevCull)
      glEnable(GL_CULL_FACE);
    else
      glDisable(GL_CULL_FACE);
    glCullFace(static_cast<GLenum>(prevCullFace));
    glBindVertexArray(0);
    glUseProgram(0);
  }

  // ---------------------------------------------------------------------------
  // Cascaded Shadow Map Caster Pass
  // ---------------------------------------------------------------------------
  void drawShadow(const Matrix &lightVP,
                  const planet::Axis &cascadeOriginWorld,
                  const ScoutTelemetry &t) {
    ensureInitialized();

    const Matrix craftToCascade = craftWorldToRelative(t, cascadeOriginWorld);
    const Matrix craftLightVP = lightVP * craftToCascade;

    glUseProgram(shadowProg_);
    glBindVertexArray(vao_);

    auto drawCaster = [&](const MeshSlice &slice, const Matrix &partModel) {
      const Matrix mvp = craftLightVP * partModel;
      glUniformMatrix4fv(uShadowMvp_, 1, GL_FALSE, mvp.e.data());
      glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(slice.count), GL_UNSIGNED_INT,
                     reinterpret_cast<const void *>(
                         static_cast<std::uintptr_t>(slice.firstIndex) * sizeof(std::uint32_t)));
    };

    const Matrix id = matIdentity();
    drawCaster(parts_.fuselage, id);
    drawCaster(parts_.canopyFrame, id);

    const float s = smooth01(t.sFoilDeploy);
    for (int i = 0; i < 4; ++i) {
      const WingKinematics k = wingKinematics(i, s);
      const bool left = (i == 0 || i == 2);
      const float sx = left ? -1.f : 1.f;
      drawCaster(left ? parts_.nacelleLeft : parts_.nacelleRight, k.nacelleModel);
      drawCaster(left ? parts_.innerWingLeft : parts_.innerWingRight, k.innerWingModel);
      drawCaster(left ? parts_.outerWingLeft : parts_.outerWingRight, k.outerWingModel);

      const float elevDeg =
          std::clamp(t.elevator * 18.f + sx * t.aileron * 16.f, -26.f, 26.f) *
          (0.35f + 0.65f * s);
      const Matrix elevonLocal =
          matTranslate(0.f, 0.f, kElevonHingeZ) *
          matRotateX(-elevDeg * kDeg2Rad) *
          matTranslate(0.f, 0.f, -kElevonHingeZ);
      drawCaster(left ? parts_.elevonLeft : parts_.elevonRight, k.innerWingModel * elevonLocal);
    }

    const float vtolT = smooth01(t.vtolDeploy);
    if (vtolT > 0.01f) {
      const float vtolAngle = vtolT * 84.f * kDeg2Rad;
      drawCaster(parts_.vtolDoorLeft,
                 matTranslate(-kVtolDoorHingeX, kBellyY, kVtolBayZ) * matRotateZ(-vtolAngle));
      drawCaster(parts_.vtolDoorRight,
                 matTranslate(kVtolDoorHingeX, kBellyY, kVtolBayZ) * matRotateZ(vtolAngle));
    }

    drawLandingGear(t, drawCaster);

    glBindVertexArray(0);
    glUseProgram(0);
  }

private:
  // ---------------------------------------------------------------------------
  // Constants & Dimension Blueprint
  // ---------------------------------------------------------------------------
  static constexpr float kPi = 3.14159265358979323846f;
  static constexpr float kDeg2Rad = kPi / 180.f;

  // Wing & span metrics (closed ~8.2 m, open ~14.4 m)
  static constexpr float kInnerWingLen = 2.75f;
  static constexpr float kOuterWingLen = 2.75f;
  static constexpr float kElevonHingeZ = 1.02f;

  // Belly, VTOL, and landing gear metrics
  static constexpr float kBellyY = -0.58f;
  static constexpr float kBellyClearanceDist = 0.58f;
  static constexpr float kGearWheelBottomDist = 2.05f;
  static constexpr float kGearOleoStroke = 0.28f;
  static constexpr float kNoseWheelRadius = 0.20f;
  static constexpr float kMainWheelRadius = 0.24f;
  static constexpr float kNoseGearZ = -4.55f;
  static constexpr float kMainGearX = 1.42f;
  static constexpr float kMainGearZ = 1.35f;
  static constexpr float kVtolBayZ = 0.85f;
  static constexpr float kVtolDoorHingeX = 0.92f;

  struct ScoutVertex {
    V3 pos;
    V3 normal;
    V3 color;       // Linear albedo (or emissive HDR base hue)
    float rough;    // [0.04..0.98]
    float metal;    // [0..1]
    float emissive; // Base emissive intensity
    float matTag;   // 0=ceramic, 1=carbon-hex, 2=slate-metal, 3=ochre, 4=glass, 5=emissive, 6=tire, 7=main-nozzle, 8=vtol-nozzle
    float heat;     // [0..1] reentry thermal sensitivity
    float u;        // Procedural panel U
    float v;        // Procedural panel V
  };

  struct Material {
    V3 color;
    float rough;
    float metal;
    float emissive;
    float tag;
  };

  struct MeshSlice {
    std::uint32_t firstIndex = 0;
    std::uint32_t count = 0;
  };

  struct Parts {
    MeshSlice fuselage;
    MeshSlice cockpitInterior;
    MeshSlice pilot;
    MeshSlice canopyFrame;
    MeshSlice canopyGlass;

    MeshSlice nacelleLeft;
    MeshSlice nacelleRight;
    MeshSlice innerWingLeft;
    MeshSlice innerWingRight;
    MeshSlice outerWingLeft;
    MeshSlice outerWingRight;
    MeshSlice elevonLeft;
    MeshSlice elevonRight;

    MeshSlice vtolNozzles;
    MeshSlice vtolDoorLeft;
    MeshSlice vtolDoorRight;

    MeshSlice noseGearUpper;
    MeshSlice noseGearLower; // Origin at wheel axle center
    MeshSlice noseDoorLeft;
    MeshSlice noseDoorRight;

    MeshSlice mainGearUpperLeft;
    MeshSlice mainGearUpperRight;
    MeshSlice mainGearLower; // Origin at wheel axle center (symmetric twin wheels)
    MeshSlice mainDoorLeft;
    MeshSlice mainDoorRight;
  };

  struct OpaqueUniforms {
    GLint projection = -1;
    GLint craftToCamRel = -1;
    GLint partModel = -1;
    GLint camRight = -1;
    GLint camUp = -1;
    GLint camForward = -1;
    GLint sunDir = -1;
    GLint planetUp = -1;
    GLint altitudeASL = -1;
    GLint skyZenith = -1;
    GLint skyHorizon = -1;
    GLint groundBounce = -1;
    GLint sunTransmittance = -1;
    GLint wetness = -1;
    GLint lightningFlash = -1;
    GLint reentryHeat = -1;
    GLint hullTemp = -1;
    GLint mainThrottle = -1;
    GLint vtolThrottle = -1;
    GLint boostActive = -1;
    GLint canopyTint = -1;
    GLint glassPass = -1;
  };

  struct WingKinematics {
    Matrix nacelleModel;
    Matrix innerWingModel;
    Matrix outerWingModel;
  };

  // ---------------------------------------------------------------------------
  // Math Utilities
  // ---------------------------------------------------------------------------
  static float smooth01(float x) {
    const float t = std::clamp(x, 0.f, 1.f);
    return t * t * (3.f - 2.f * t);
  }

  static float smoothRange(float edge0, float edge1, float x) {
    return smooth01((x - edge0) / std::max(1e-5f, edge1 - edge0));
  }

  static float lerp(float a, float b, float t) { return a + (b - a) * t; }

  static Matrix matIdentity() {
    return {{{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}}};
  }

  static Matrix matTranslate(float x, float y, float z) {
    return {{{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1}}};
  }

  static Matrix matRotateX(float rad) {
    const float c = std::cos(rad), s = std::sin(rad);
    return {{{1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1}}};
  }

  static Matrix matRotateZ(float rad) {
    const float c = std::cos(rad), s = std::sin(rad);
    return {{{c, s, 0, 0, -s, c, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}}};
  }

  static Matrix matFromBasis(V3 colX, V3 colY, V3 colZ, V3 origin) {
    return {{{colX.x, colX.y, colX.z, 0.f, colY.x, colY.y, colY.z, 0.f, colZ.x, colZ.y, colZ.z,
              0.f, origin.x, origin.y, origin.z, 1.f}}};
  }

  static V3 transformPoint(const Matrix &m, V3 p) {
    return {
        m.e[0] * p.x + m.e[4] * p.y + m.e[8] * p.z + m.e[12],
        m.e[1] * p.x + m.e[5] * p.y + m.e[9] * p.z + m.e[13],
        m.e[2] * p.x + m.e[6] * p.y + m.e[10] * p.z + m.e[14],
    };
  }

  static Matrix craftWorldToRelative(const ScoutTelemetry &t, const planet::Axis &refWorldD) {
    const QuatD q = t.orientation.normalized();
    const V3 r = q.right().render();
    const V3 u = q.up().render();
    const V3 b = (q.forward() * -1.0).render(); // Body +Z = aft = -forward
    const V3 relOrigin = (t.position - refWorldD).render();
    return matFromBasis(r, u, b, relOrigin);
  }

  static V3 planetUpAt(const planet::Axis &pos) {
    const double len2 = planet::inner(pos, pos);
    if (len2 < 1.0)
      return V3{0.f, 1.f, 0.f};
    return (pos * (1.0 / std::sqrt(len2))).render();
  }

  // Shared S-foil kinematics used identically by drawOpaque, drawShadow,
  // nozzleLocalPositions, and wingtipLocalPositions.
  static WingKinematics wingKinematics(int idx, float s) {
    const float sx = (idx == 0 || idx == 2) ? -1.f : 1.f;
    const float sy = (idx == 0 || idx == 1) ? 1.f : -1.f;

    // 0.0 (Hypersonic Delta Reentry): ±2.5 deg dihedral, 34 deg aft sweep, tucked span (~8.2 m)
    // 1.0 (Deployed X-Wing Scouting): ±23.0 deg dihedral, 12 deg sweep, extended span (~14.4 m)
    const float dihedralRad = sy * lerp(2.5f, 23.0f, s) * kDeg2Rad;
    const float sweepRad = lerp(34.0f, 12.0f, s) * kDeg2Rad;

    const float cd = std::cos(dihedralRad);
    const float sd = std::sin(dihedralRad);
    const float cs = std::cos(sweepRad);
    const float ss = std::sin(sweepRad);

    // Outward span unit vector along the wing blade.
    const V3 spanDir{sx * cd * cs, sd, cd * ss};
    // Chord-aft unit vector strictly orthogonal to spanDir.
    const V3 chordAft{-sx * ss, 0.f, cs};
    // Pure right-handed (det = +1) wing basis:
    //   Right wings (sx=+1) extend along +X in local mesh space;
    //   Left wings  (sx=-1) extend along -X in local mesh space.
    const V3 colX = spanDir * sx;
    const V3 colY = unit(cross(chordAft, colX));

    // Wing root hinge location in craft body frame.
    const V3 root{
        sx * lerp(1.78f, 2.22f, s),
        (sy > 0.f) ? lerp(0.38f, 0.58f, s) : lerp(0.14f, 0.18f, s),
        lerp(2.40f, 2.30f, s),
    };

    const Matrix innerModel = matFromBasis(colX, colY, chordAft, root);

    // Telescoping outer blade slides cleanly inside inner wing sleeve without penetrating fuselage.
    const float outerSlide = lerp(0.05f, 2.67f, s);
    const V3 outerOrigin = root + spanDir * outerSlide;
    const Matrix outerModel = matFromBasis(colX, colY, chordAft, outerOrigin);

    // Wing-root engine nacelle / intake housing tracks ~35% of the S-foil split angle
    // while keeping its aft vectoring nozzle cleanly aligned with craft +Z.
    const float nacRoll = sx * sy * lerp(0.f, 7.5f, s) * kDeg2Rad;
    const V3 nacOrigin{
        sx * lerp(1.48f, 1.72f, s),
        (sy > 0.f) ? lerp(0.56f, 0.72f, s) : lerp(-0.08f, -0.22f, s),
        2.40f,
    };
    const Matrix nacelleModel =
        matTranslate(nacOrigin.x, nacOrigin.y, nacOrigin.z) * matRotateZ(nacRoll);

    return {nacelleModel, innerModel, outerModel};
  }

  template <typename DrawFn>
  void drawLandingGear(const ScoutTelemetry &t, DrawFn &&drawFn) const {
    const float deploy = std::clamp(t.gearDeploy, 0.f, 1.f);
    const float comp = std::clamp(t.gearCompression, 0.f, 1.f);
    const float doorT = smoothRange(0.00f, 0.38f, deploy);
    const float strutT = smoothRange(0.18f, 1.00f, deploy);

    // Bay doors always draw (flush with belly when retracted, open when deploying).
    const float noseDoorAngle = doorT * 88.f * kDeg2Rad;
    drawFn(parts_.noseDoorLeft,
           matTranslate(-0.34f, -0.46f, kNoseGearZ) * matRotateZ(-noseDoorAngle));
    drawFn(parts_.noseDoorRight,
           matTranslate(0.34f, -0.46f, kNoseGearZ) * matRotateZ(noseDoorAngle));

    const float mainDoorAngle = doorT * 86.f * kDeg2Rad;
    drawFn(parts_.mainDoorLeft,
           matTranslate(-1.68f, kBellyY, kMainGearZ) * matRotateZ(-mainDoorAngle));
    drawFn(parts_.mainDoorRight,
           matTranslate(1.68f, kBellyY, kMainGearZ) * matRotateZ(mainDoorAngle));

    // Skip retracted struts completely so zero geometry protrudes through closed bays.
    if (strutT <= 0.01f)
      return;

    const float oleoUp = kGearOleoStroke * comp * strutT;

    // Nose twin-wheel shock strut (swings aft into belly bay when retracting).
    const float noseSwing = (1.f - strutT) * 86.f * kDeg2Rad;
    const Matrix noseUpperM =
        matTranslate(0.f, -0.44f, kNoseGearZ) * matRotateX(-noseSwing);
    drawFn(parts_.noseGearUpper, noseUpperM);

    // Lower oleo + twin nose wheels: uncompressed wheel bottom sits at y = -2.05 m.
    const float noseAxleY = -(kGearWheelBottomDist - kNoseWheelRadius) - (-0.44f) + oleoUp;
    const Matrix noseLowerM = noseUpperM * matTranslate(0.f, noseAxleY, 0.f);
    drawFn(parts_.noseGearLower, noseLowerM);

    // Left & Right Main twin-wheel shock struts (fold inward into belly bays when retracting).
    const float mainSwing = (1.f - strutT) * 84.f * kDeg2Rad;
    const float mainAxleY = -(kGearWheelBottomDist - kMainWheelRadius) - (-0.50f) + oleoUp;

    const Matrix mainUpperL =
        matTranslate(-kMainGearX, -0.50f, kMainGearZ) * matRotateZ(mainSwing);
    drawFn(parts_.mainGearUpperLeft, mainUpperL);
    drawFn(parts_.mainGearLower, mainUpperL * matTranslate(-0.08f, mainAxleY, 0.f));

    const Matrix mainUpperR =
        matTranslate(kMainGearX, -0.50f, kMainGearZ) * matRotateZ(-mainSwing);
    drawFn(parts_.mainGearUpperRight, mainUpperR);
    drawFn(parts_.mainGearLower, mainUpperR * matTranslate(0.08f, mainAxleY, 0.f));
  }

  // ---------------------------------------------------------------------------
  // Concept-Art Material Palette (Linear Radiance)
  // ---------------------------------------------------------------------------
  static constexpr Material matCeramic() {
    return {{0.71f, 0.67f, 0.57f}, 0.38f, 0.05f, 0.0f, 0.0f}; // Bone-white ceramic
  }
  static constexpr Material matCarbon() {
    return {{0.036f, 0.040f, 0.047f}, 0.56f, 0.14f, 0.0f, 1.0f}; // Dark carbon-carbon TPS
  }
  static constexpr Material matSlate() {
    return {{0.058f, 0.092f, 0.138f}, 0.34f, 0.78f, 0.0f, 2.0f}; // Slate-blue metallic bays
  }
  static constexpr Material matOchre() {
    return {{0.67f, 0.35f, 0.036f}, 0.32f, 0.12f, 0.0f, 3.0f}; // Ochre-yellow livery trim
  }
  static constexpr Material matGunmetal() {
    return {{0.045f, 0.050f, 0.058f}, 0.42f, 0.85f, 0.0f, 2.0f}; // Dark interior / nozzle petals
  }
  static constexpr Material matChrome() {
    return {{0.76f, 0.79f, 0.84f}, 0.12f, 0.96f, 0.0f, 2.0f}; // Hydraulic oleo piston
  }
  static constexpr Material matTire() {
    return {{0.025f, 0.026f, 0.029f}, 0.88f, 0.00f, 0.0f, 6.0f}; // Rubber landing tires
  }
  static constexpr Material matGlass() {
    return {{0.06f, 0.13f, 0.16f}, 0.06f, 0.08f, 0.0f, 4.0f}; // Tinted canopy polycarbonate
  }
  static constexpr Material matCyanGlow(float intensity = 2.6f) {
    return {{0.14f, 0.92f, 1.00f}, 0.15f, 0.00f, intensity, 5.0f};
  }
  static constexpr Material matAmberGlow(float intensity = 2.3f) {
    return {{1.00f, 0.54f, 0.10f}, 0.15f, 0.00f, intensity, 5.0f};
  }
  static constexpr Material matMainNozzleGlow() {
    return {{0.24f, 0.88f, 1.00f}, 0.20f, 0.00f, 1.0f, 7.0f};
  }
  static constexpr Material matVtolNozzleGlow() {
    return {{0.95f, 0.58f, 0.18f}, 0.20f, 0.00f, 1.0f, 8.0f};
  }

  // ---------------------------------------------------------------------------
  // Hard-Surface Procedural Geometry Builder (Strictly Outward CCW Winding)
  // ---------------------------------------------------------------------------
  struct Builder {
    std::vector<ScoutVertex> verts;
    std::vector<std::uint32_t> indices;

    std::uint32_t beginPart() const { return static_cast<std::uint32_t>(indices.size()); }
    MeshSlice endPart(std::uint32_t start) const {
      return {start, static_cast<std::uint32_t>(indices.size()) - start};
    }

    std::uint32_t pushVertex(V3 p, V3 n, Material m, float heat, float u, float v) {
      const auto id = static_cast<std::uint32_t>(verts.size());
      verts.push_back({p, n, m.color, m.rough, m.metal, m.emissive, m.tag, heat, u, v});
      return id;
    }

    void addTri(V3 a, V3 b, V3 c, Material m, float ha, float hb, float hc,
                V3 uv0 = {0, 0, 0}, V3 uv1 = {1, 0, 0}, V3 uv2 = {0, 1, 0}) {
      const V3 n = unit(cross(b - a, c - a));
      const auto i0 = pushVertex(a, n, m, ha, uv0.x, uv0.y);
      const auto i1 = pushVertex(b, n, m, hb, uv1.x, uv1.y);
      const auto i2 = pushVertex(c, n, m, hc, uv2.x, uv2.y);
      indices.insert(indices.end(), {i0, i1, i2});
    }

    void addQuad(V3 p0, V3 p1, V3 p2, V3 p3, Material m,
                 float h0, float h1, float h2, float h3,
                 float u0 = 0.f, float v0 = 0.f, float u1 = 1.f, float v1 = 1.f) {
      const V3 e1 = p1 - p0;
      const V3 e2 = p2 - p0;
      V3 n = cross(e1, e2);
      if (dot(n, n) < 1e-10f)
        n = cross(p2 - p0, p3 - p0);
      n = unit(n);
      const auto i0 = pushVertex(p0, n, m, h0, u0, v0);
      const auto i1 = pushVertex(p1, n, m, h1, u1, v0);
      const auto i2 = pushVertex(p2, n, m, h2, u1, v1);
      const auto i3 = pushVertex(p3, n, m, h3, u0, v1);
      indices.insert(indices.end(), {i0, i1, i2, i0, i2, i3});
    }

    void addQuadSmooth(V3 p0, V3 p1, V3 p2, V3 p3,
                       V3 n0, V3 n1, V3 n2, V3 n3, Material m,
                       float h0, float h1, float h2, float h3,
                       float u0, float v0, float u1, float v1) {
      const auto i0 = pushVertex(p0, unit(n0), m, h0, u0, v0);
      const auto i1 = pushVertex(p1, unit(n1), m, h1, u1, v0);
      const auto i2 = pushVertex(p2, unit(n2), m, h2, u1, v1);
      const auto i3 = pushVertex(p3, unit(n3), m, h3, u0, v1);
      indices.insert(indices.end(), {i0, i1, i2, i0, i2, i3});
    }

    // Crisp outward-winding axis-aligned box.
    void addBox(V3 c, V3 h, Material m, float heat = 0.f) {
      const V3 p000{c.x - h.x, c.y - h.y, c.z - h.z};
      const V3 p100{c.x + h.x, c.y - h.y, c.z - h.z};
      const V3 p110{c.x + h.x, c.y + h.y, c.z - h.z};
      const V3 p010{c.x - h.x, c.y + h.y, c.z - h.z};
      const V3 p001{c.x - h.x, c.y - h.y, c.z + h.z};
      const V3 p101{c.x + h.x, c.y - h.y, c.z + h.z};
      const V3 p111{c.x + h.x, c.y + h.y, c.z + h.z};
      const V3 p011{c.x - h.x, c.y + h.y, c.z + h.z};
      const float sx = h.x * 2.f, sy = h.y * 2.f, sz = h.z * 2.f;
      // +Z (aft), -Z (front), +X (right), -X (left), +Y (top), -Y (bottom)
      addQuad(p001, p101, p111, p011, m, heat, heat, heat, heat, 0, 0, sx, sy);
      addQuad(p100, p000, p010, p110, m, heat, heat, heat, heat, 0, 0, sx, sy);
      addQuad(p101, p100, p110, p111, m, heat, heat, heat, heat, 0, 0, sz, sy);
      addQuad(p000, p001, p011, p010, m, heat, heat, heat, heat, 0, 0, sz, sy);
      addQuad(p011, p111, p110, p010, m, heat, heat, heat, heat, 0, 0, sx, sz);
      addQuad(p000, p100, p101, p001, m, heat, heat, heat, heat, 0, 0, sx, sz);
    }

    // Tapered frustum / cylinder between p0 and p1 with outward CCW winding.
    void addCylinder(V3 p0, V3 p1, float r0, float r1, int segs, Material m,
                     bool cap0 = true, bool cap1 = true, bool smooth = true,
                     float h0 = 0.f, float h1 = 0.f) {
      const V3 axisVec = p1 - p0;
      const float len = std::sqrt(dot(axisVec, axisVec));
      if (len < 1e-5f || segs < 3)
        return;
      const V3 ax = axisVec * (1.f / len);
      const V3 ref = (std::abs(ax.y) < 0.9f) ? V3{0, 1, 0} : V3{1, 0, 0};
      const V3 u = unit(cross(ref, ax));
      const V3 v = cross(ax, u); // Right-handed: cross(u, v) = ax

      const float slope = (r0 - r1) / len;
      for (int i = 0; i < segs; ++i) {
        const float a0 = (2.f * kPi * static_cast<float>(i)) / static_cast<float>(segs);
        const float a1 = (2.f * kPi * static_cast<float>(i + 1)) / static_cast<float>(segs);
        const V3 d0 = u * std::cos(a0) + v * std::sin(a0);
        const V3 d1 = u * std::cos(a1) + v * std::sin(a1);
        const V3 q0 = p0 + d0 * r0;
        const V3 q1 = p0 + d1 * r0;
        const V3 q2 = p1 + d1 * r1;
        const V3 q3 = p1 + d0 * r1;

        const float u0 = static_cast<float>(i) / static_cast<float>(segs) * 2.f;
        const float u1 = static_cast<float>(i + 1) / static_cast<float>(segs) * 2.f;
        // Winding check: (q1-q0) is +theta, (q3-q0) is +ax; cross(+theta, +ax) = outward radial!
        if (smooth) {
          const V3 n0 = unit(d0 + ax * slope);
          const V3 n1 = unit(d1 + ax * slope);
          addQuadSmooth(q0, q1, q2, q3, n0, n1, n1, n0, m, h0, h0, h1, h1, u0, 0.f, u1, len);
        } else {
          addQuad(q0, q1, q2, q3, m, h0, h0, h1, h1, u0, 0.f, u1, len);
        }

        if (cap0 && r0 > 1e-4f) {
          // Outward normal is -ax: cross(q1-p0, q0-p0) = -ax
          addTri(p0, q1, q0, m, h0, h0, h0);
        }
        if (cap1 && r1 > 1e-4f) {
          // Outward normal is +ax: cross(q3-p1, q2-p1) = +ax
          addTri(p1, q3, q2, m, h1, h1, h1);
        }
      }
    }

    // Builds an armored wheel + tire + slate-blue hub + ochre center cap along X axis.
    void addWheel(V3 center, float radius, float halfWidth) {
      const V3 pL{center.x - halfWidth, center.y, center.z};
      const V3 pR{center.x + halfWidth, center.y, center.z};
      addCylinder(pL, pR, radius, radius, 16, matTire(), true, true, true);
      const V3 hL{center.x - halfWidth * 1.06f, center.y, center.z};
      const V3 hR{center.x + halfWidth * 1.06f, center.y, center.z};
      addCylinder(hL, hR, radius * 0.56f, radius * 0.56f, 12, matSlate(), true, true, true);
      const V3 cL{center.x - halfWidth * 1.12f, center.y, center.z};
      const V3 cR{center.x + halfWidth * 1.12f, center.y, center.z};
      addCylinder(cL, cR, radius * 0.24f, radius * 0.24f, 10, matOchre(), true, true, true);
    }

    // Builds a single beveled airfoil section (right if sx=+1, left if sx=-1) along span u0..u1.
    void addWingSegment(float sx, float u0, float u1,
                        float leZ0, float teZ0, float thick0,
                        float leZ1, float teZ1, float thick1,
                        float rootStripeEnd, float heatScale) {
      // 8-point faceted supercritical lifting airfoil profile (clockwise from leading edge):
      // 0: LE tip, 1: Upper carbon-ceramic break (22% chord), 2: Upper max camber (45%),
      // 3: Upper aft deck (84%), 4: TE top, 5: TE bottom, 6: Lower max (42%), 7: Lower LE bevel (20%)
      auto sampleProfile = [&](float uSpan, float leZ, float teZ, float th) -> std::array<V3, 8> {
        const float ch = teZ - leZ;
        const float x = sx * uSpan;
        return {{
            {x, 0.00f * th, leZ},
            {x, 0.52f * th, leZ + 0.22f * ch},
            {x, 0.62f * th, leZ + 0.46f * ch},
            {x, 0.34f * th, leZ + 0.84f * ch},
            {x, 0.09f * th, teZ},
            {x, -0.09f * th, teZ},
            {x, -0.44f * th, leZ + 0.42f * ch},
            {x, -0.34f * th, leZ + 0.20f * ch},
        }};
      };

      // Spanwise stations (split at ochre survey stripe boundary if inside this segment).
      std::vector<float> us{u0};
      if (rootStripeEnd > u0 + 0.05f && rootStripeEnd < u1 - 0.05f) {
        us.push_back(rootStripeEnd - 0.28f);
        us.push_back(rootStripeEnd);
      }
      us.push_back(u1);

      for (std::size_t s = 0; s + 1 < us.size(); ++s) {
        const float ua = us[s], ub = us[s + 1];
        const float ta = (ua - u0) / std::max(1e-4f, u1 - u0);
        const float tb = (ub - u0) / std::max(1e-4f, u1 - u0);
        const auto pa = sampleProfile(ua, lerp(leZ0, leZ1, ta), lerp(teZ0, teZ1, ta),
                                      lerp(thick0, thick1, ta));
        const auto pb = sampleProfile(ub, lerp(leZ0, leZ1, tb), lerp(teZ0, teZ1, tb),
                                      lerp(thick0, thick1, tb));

        const bool isOchreBand =
            (rootStripeEnd > u0 + 0.05f && ua >= rootStripeEnd - 0.30f && ub <= rootStripeEnd + 0.01f);

        for (int j = 0; j < 8; ++j) {
          const int jn = (j + 1) % 8;
          Material mat = matCeramic();
          float hVal = 0.0f;
          if (j == 0 || j == 7) {
            // Thermal carbon leading-edge wrap
            mat = matCarbon();
            hVal = 0.95f * heatScale;
          } else if (j == 1 || j == 2) {
            mat = isOchreBand ? matOchre() : matCeramic();
            hVal = 0.08f * heatScale;
          } else if (j == 3 || j == 4) {
            mat = matSlate();
            hVal = 0.0f;
          } else {
            // Lower thermal belly skin (j == 5, 6)
            mat = matCarbon();
            hVal = 0.55f * heatScale;
          }

          // Check outward winding:
          // Profile goes clockwise in (Z, Y) around +X (0=LE -Z -> 1=+Y -> 4=+Z -> 6=-Y).
          // For sx = +1 (pb.x > pa.x): (pb[j]-pa[j])=(+dx,0,0), (pa[jn]-pa[j])=(0,+dy,+dz)
          //   cross((+1,0,0), (0,+1,+1)) = (0, -1, +1) -> INWARD!
          //   So outward for sx=+1 is (pa[j], pa[jn], pb[jn], pb[j])!
          // For sx = -1 (pb.x < pa.x): outward is (pa[j], pb[j], pb[jn], pa[jn])!
          if (sx > 0.f) {
            addQuad(pa[j], pa[jn], pb[jn], pb[j], mat, hVal, hVal, hVal, hVal,
                    ua, static_cast<float>(j) * 0.35f, ub, static_cast<float>(j + 1) * 0.35f);
          } else {
            addQuad(pa[j], pb[j], pb[jn], pa[jn], mat, hVal, hVal, hVal, hVal,
                    ua, static_cast<float>(j) * 0.35f, ub, static_cast<float>(j + 1) * 0.35f);
          }
        }
      }

      // Root & tip end caps.
      const auto pRoot = sampleProfile(u0, leZ0, teZ0, thick0);
      const auto pTip = sampleProfile(u1, leZ1, teZ1, thick1);
      V3 cRoot{sx * u0, 0.f, 0.5f * (leZ0 + teZ0)};
      V3 cTip{sx * u1, 0.f, 0.5f * (leZ1 + teZ1)};
      for (int j = 0; j < 8; ++j) {
        const int jn = (j + 1) % 8;
        if (sx > 0.f) {
          addTri(cRoot, pRoot[jn], pRoot[j], matSlate(), 0.f, 0.f, 0.f);
          addTri(cTip, pTip[j], pTip[jn], matSlate(), 0.f, 0.f, 0.f);
        } else {
          addTri(cRoot, pRoot[j], pRoot[jn], matSlate(), 0.f, 0.f, 0.f);
          addTri(cTip, pTip[jn], pTip[j], matSlate(), 0.f, 0.f, 0.f);
        }
      }
    }
  };

  // ---------------------------------------------------------------------------
  // Complete Vehicle Geometry Assembly (Concept-Art Faithful)
  // ---------------------------------------------------------------------------
  void buildAllParts(std::vector<ScoutVertex> &verts, std::vector<std::uint32_t> &indices) {
    Builder b;
    verts.clear();
    indices.clear();

    buildFuselage(b);
    buildCockpitInterior(b);
    buildPilot(b);
    buildCanopyFrameAndGlass(b);

    buildWingNacelle(b, -1.f, parts_.nacelleLeft);
    buildWingNacelle(b, 1.f, parts_.nacelleRight);
    buildInnerWing(b, -1.f, parts_.innerWingLeft);
    buildInnerWing(b, 1.f, parts_.innerWingRight);
    buildOuterWingAndProbe(b, -1.f, parts_.outerWingLeft);
    buildOuterWingAndProbe(b, 1.f, parts_.outerWingRight);
    buildElevon(b, -1.f, parts_.elevonLeft);
    buildElevon(b, 1.f, parts_.elevonRight);

    buildVtolAssembly(b);
    buildLandingGearMeshes(b);

    verts = std::move(b.verts);
    indices = std::move(b.indices);
  }

  // 1) Sculpted Lifting-Body Fuselage (pointed flattened carbon nose -> chined lifting body
  //    -> recessed cockpit tub -> dorsal spine radiator -> quad rear engine bulkhead)
  void buildFuselage(Builder &b) {
    const auto start = b.beginPart();

    struct Station {
      float z;
      float wShoulder, yShoulder;
      float yTop;
      float wCheek, yCheek;
      float wChine, yChine;
      float wBellyEdge, yBellyEdge;
      float wBellyFlat, yBelly;
      bool allCarbon;
      bool cockpitDip;
      float heat;
    };

    // 13 cross-section stations from z = -7.60 (flattened nosecap) to z = +6.55 (aft deck).
    const std::array<Station, 13> st = {{
        //  z       wSh    ySh    yTop   wChk   yChk   wChn   yChn   wBEd   yBEd   wBFl   yBly  carb  dip   heat
        {-7.60f, 0.22f, 0.06f, 0.09f, 0.32f, 0.01f, 0.36f, -0.06f, 0.28f, -0.14f, 0.16f, -0.17f, true,  false, 1.00f},
        {-7.05f, 0.44f, 0.22f, 0.27f, 0.62f, 0.10f, 0.72f, -0.04f, 0.56f, -0.22f, 0.36f, -0.27f, true,  false, 0.94f},
        {-6.15f, 0.64f, 0.40f, 0.48f, 0.88f, 0.22f, 1.04f, -0.02f, 0.82f, -0.32f, 0.56f, -0.38f, false, false, 0.76f},
        {-5.15f, 0.74f, 0.56f, 0.64f, 1.08f, 0.34f, 1.26f,  0.00f, 1.02f, -0.39f, 0.72f, -0.46f, false, false, 0.58f},
        {-4.25f, 0.72f, 0.76f, 0.76f, 1.24f, 0.46f, 1.46f,  0.02f, 1.20f, -0.44f, 0.88f, -0.51f, false, true,  0.46f},
        {-2.85f, 0.82f, 0.84f, 0.84f, 1.50f, 0.58f, 1.80f,  0.02f, 1.46f, -0.48f, 1.10f, -0.56f, false, true,  0.34f},
        {-1.35f, 0.86f, 1.02f, 1.18f, 1.68f, 0.66f, 2.02f,  0.00f, 1.62f, -0.50f, 1.22f, -0.58f, false, false, 0.24f},
        { 0.35f, 1.10f, 1.38f, 1.56f, 1.78f, 0.78f, 2.12f, -0.02f, 1.68f, -0.51f, 1.26f, -0.58f, false, false, 0.16f},
        { 2.15f, 1.14f, 1.40f, 1.58f, 1.68f, 0.76f, 1.98f, -0.04f, 1.58f, -0.49f, 1.18f, -0.56f, false, false, 0.10f},
        { 4.35f, 1.08f, 1.32f, 1.50f, 1.56f, 0.72f, 1.82f, -0.02f, 1.46f, -0.45f, 1.08f, -0.52f, false, false, 0.06f},
        { 5.65f, 0.96f, 1.12f, 1.28f, 1.38f, 0.62f, 1.60f,  0.04f, 1.28f, -0.38f, 0.94f, -0.44f, false, false, 0.04f},
        { 6.35f, 0.86f, 0.96f, 1.08f, 1.24f, 0.52f, 1.42f,  0.08f, 1.12f, -0.32f, 0.82f, -0.36f, false, false, 0.02f},
        { 6.55f, 0.78f, 0.88f, 0.98f, 1.12f, 0.46f, 1.28f,  0.10f, 1.00f, -0.28f, 0.72f, -0.32f, false, false, 0.00f},
    }};

    // 12-point clockwise perimeter ring (looking toward +Z):
    // 0:TopCenter, 1:+Shoulder, 2:+Cheek, 3:+Chine, 4:+BellyEdge, 5:+BellyFlat,
    // 6:BellyCenter, 7:-BellyFlat, 8:-BellyEdge, 9:-Chine, 10:-Cheek, 11:-Shoulder
    auto makeRing = [](const Station &s) -> std::array<V3, 12> {
      const float yCenterTop = s.cockpitDip ? 0.24f : s.yTop;
      return {{
          {0.0f, yCenterTop, s.z},
          {s.wShoulder, s.yShoulder, s.z},
          {s.wCheek, s.yCheek, s.z},
          {s.wChine, s.yChine, s.z},
          {s.wBellyEdge, s.yBellyEdge, s.z},
          {s.wBellyFlat, s.yBelly, s.z},
          {0.0f, s.yBelly, s.z},
          {-s.wBellyFlat, s.yBelly, s.z},
          {-s.wBellyEdge, s.yBellyEdge, s.z},
          {-s.wChine, s.yChine, s.z},
          {-s.wCheek, s.yCheek, s.z},
          {-s.wShoulder, s.yShoulder, s.z},
      }};
    };

    for (std::size_t i = 0; i + 1 < st.size(); ++i) {
      const auto r0 = makeRing(st[i]);
      const auto r1 = makeRing(st[i + 1]);
      const bool carbonSection = st[i].allCarbon && st[i + 1].allCarbon;
      const bool carbonTransition = st[i].allCarbon && !st[i + 1].allCarbon;
      const bool aftTransom = (i + 2 >= st.size());
      const bool cockpitWell = st[i].cockpitDip && st[i + 1].cockpitDip;

      for (int j = 0; j < 12; ++j) {
        const int jn = (j + 1) % 12;
        Material mat = matCeramic();
        float h0 = 0.f, h1 = 0.f;

        if (carbonSection) {
          mat = matCarbon();
          h0 = st[i].heat;
          h1 = st[i + 1].heat;
        } else if (aftTransom) {
          mat = matSlate();
        } else if (cockpitWell && (j == 0 || j == 11)) {
          // Recessed interior cockpit tub walls
          mat = matGunmetal();
        } else if (j >= 3 && j <= 8) {
          // Chined thermal underbelly (carbon-carbon TPS tiles from nose to tail)
          mat = matCarbon();
          h0 = st[i].heat * 0.85f;
          h1 = st[i + 1].heat * 0.85f;
        } else if (carbonTransition && (j == 2 || j == 9)) {
          mat = matCeramic();
          h0 = 0.35f;
          h1 = 0.15f;
        } else {
          mat = matCeramic();
          h0 = st[i].heat * 0.15f;
          h1 = st[i + 1].heat * 0.15f;
        }

        // Verified outward CCW quad winding: (r0[j], r1[j], r1[jn], r0[jn])
        b.addQuad(r0[j], r1[j], r1[jn], r0[jn], mat, h0, h1, h1, h0,
                  st[i].z * 0.35f, static_cast<float>(j) * 0.45f,
                  st[i + 1].z * 0.35f, static_cast<float>(j + 1) * 0.45f);
      }
    }

    // Front flattened nosecap face (-Z outward).
    const auto rFront = makeRing(st.front());
    const V3 cFront{0.f, -0.03f, st.front().z - 0.12f};
    for (int j = 0; j < 12; ++j) {
      const int jn = (j + 1) % 12;
      b.addTri(cFront, rFront[j], rFront[jn], matCarbon(), 1.0f, 0.96f, 0.96f);
    }

    // Aft engine transom bulkhead (+Z outward).
    const auto rBack = makeRing(st.back());
    const V3 cBack{0.f, 0.25f, st.back().z};
    for (int j = 0; j < 12; ++j) {
      const int jn = (j + 1) % 12;
      b.addTri(cBack, rBack[jn], rBack[j], matGunmetal(), 0.f, 0.f, 0.f);
    }

    // Ochre-yellow survey livery stripes along both forebody cheeks (above the dark carbon chine).
    for (float sx : {-1.f, 1.f}) {
      // Forebody ochre stripe band (z = -6.20 .. -2.60)
      const V3 a0{sx * 0.99f, 0.10f, -6.10f};
      const V3 a1{sx * 1.44f, 0.14f, -4.15f};
      const V3 a2{sx * 1.41f, 0.28f, -4.15f};
      const V3 a3{sx * 0.95f, 0.22f, -6.10f};
      if (sx > 0.f)
        b.addQuad(a0, a1, a2, a3, matOchre(), 0.1f, 0.05f, 0.05f, 0.1f);
      else
        b.addQuad(a0, a3, a2, a1, matOchre(), 0.1f, 0.1f, 0.05f, 0.05f);

      const V3 b0{sx * 1.44f, 0.14f, -4.15f};
      const V3 b1{sx * 1.72f, 0.16f, -2.75f};
      const V3 b2{sx * 1.66f, 0.30f, -2.75f};
      const V3 b3{sx * 1.41f, 0.28f, -4.15f};
      if (sx > 0.f)
        b.addQuad(b0, b1, b2, b3, matOchre(), 0.05f, 0.f, 0.f, 0.05f);
      else
        b.addQuad(b0, b3, b2, b1, matOchre(), 0.05f, 0.05f, 0.f, 0.f);

      // Forward nose cheek amber navigation / lidar sensor bezel (matches hero art)
      b.addBox({sx * 0.72f, 0.08f, -6.65f}, {0.06f, 0.045f, 0.18f}, matSlate());
      b.addBox({sx * 0.76f, 0.08f, -6.65f}, {0.03f, 0.025f, 0.11f}, matAmberGlow(1.9f));

      // Forward recessed slate-blue cheek intake pocket & louver slats (z = -2.85 .. -1.35)
      b.addBox({sx * 1.56f, 0.34f, -2.15f}, {0.26f, 0.20f, 0.72f}, matSlate());
      b.addBox({sx * 1.68f, 0.34f, -2.28f}, {0.16f, 0.14f, 0.44f}, matGunmetal());
      for (int slat = 0; slat < 3; ++slat) {
        const float syOff = 0.26f + static_cast<float>(slat) * 0.075f;
        b.addBox({sx * 1.74f, syOff, -2.28f}, {0.12f, 0.015f, 0.38f}, matSlate());
      }

      // Dorsal-flank maneuvering RCS quad blisters (aft & forward)
      b.addBox({sx * 1.18f, 1.16f, 4.75f}, {0.14f, 0.09f, 0.28f}, matSlate());
      b.addBox({sx * 1.24f, 0.96f, -0.55f}, {0.12f, 0.08f, 0.22f}, matSlate());
    }

    // Ochre dorsal collar accent directly behind canopy arch (z = -1.15 .. -0.45)
    b.addBox({0.f, 1.36f, -0.78f}, {0.58f, 0.08f, 0.32f}, matOchre());
    b.addBox({0.f, 1.43f, -0.78f}, {0.34f, 0.04f, 0.20f}, matSlate());

    // Dorsal recessed slate-blue radiator / docking-latch grille (z = +2.05 .. +4.70)
    // Clearly prominent in both the 3/4 hero view and the top-right reentry inset.
    b.addBox({0.f, 1.52f, 3.38f}, {0.66f, 0.07f, 1.34f}, matSlate());
    b.addBox({0.f, 1.55f, 3.38f}, {0.52f, 0.05f, 1.16f}, matGunmetal());
    for (int rib = -4; rib <= 4; ++rib) {
      b.addBox({0.f, 1.59f, 3.38f + static_cast<float>(rib) * 0.25f},
               {0.50f, 0.018f, 0.045f}, matSlate());
    }
    // Center dorsal spine keel bar across radiator
    b.addBox({0.f, 1.60f, 3.38f}, {0.06f, 0.024f, 1.24f}, matCeramic());

    // Aft engine transom thermal radiator core between the 4 nacelles
    b.addBox({0.f, 0.34f, 6.54f}, {0.72f, 0.38f, 0.14f}, matGunmetal());
    b.addBox({0.f, 0.34f, 6.62f}, {0.58f, 0.05f, 0.06f}, matSlate());
    b.addBox({0.f, 0.52f, 6.62f}, {0.58f, 0.05f, 0.06f}, matSlate());
    b.addBox({0.f, 0.16f, 6.62f}, {0.58f, 0.05f, 0.06f}, matSlate());

    parts_.fuselage = b.endPart(start);
  }

  // 2) Visible Cockpit Interior Tub, Pilot Seat, Control Stick & Glowing MFD Console
  void buildCockpitInterior(Builder &b) {
    const auto start = b.beginPart();

    // Cockpit tub floor & rear pressure bulkhead
    b.addBox({0.f, 0.28f, -2.75f}, {0.62f, 0.06f, 1.35f}, matGunmetal());
    b.addBox({0.f, 0.72f, -1.45f}, {0.66f, 0.44f, 0.10f}, matSlate());

    // Left & right angled side consoles with glowing cyan/amber switch strips
    for (float sx : {-1.f, 1.f}) {
      b.addBox({sx * 0.54f, 0.54f, -2.70f}, {0.14f, 0.16f, 0.92f}, matGunmetal());
      b.addBox({sx * 0.52f, 0.71f, -2.75f}, {0.09f, 0.015f, 0.72f}, matSlate());
      b.addBox({sx * 0.50f, 0.725f, -3.00f}, {0.045f, 0.012f, 0.22f}, matCyanGlow(1.8f));
      b.addBox({sx * 0.50f, 0.725f, -2.55f}, {0.045f, 0.012f, 0.16f}, matAmberGlow(1.6f));
    }

    // Main MFD instrument dashboard & glare shield (top lip at y=0.84 -> clean sightline from y=1.05!)
    b.addBox({0.f, 0.64f, -3.38f}, {0.56f, 0.18f, 0.28f}, matGunmetal());
    // Glare shield brow
    b.addBox({0.f, 0.83f, -3.44f}, {0.58f, 0.03f, 0.34f}, matSlate());
    // Three recessed glowing MFD instrument screens facing pilot (+Z)
    b.addBox({0.00f, 0.69f, -3.10f}, {0.15f, 0.10f, 0.018f}, matCyanGlow(2.5f));
    b.addBox({-0.34f, 0.68f, -3.13f}, {0.13f, 0.09f, 0.018f}, matAmberGlow(2.2f));
    b.addBox({0.34f, 0.68f, -3.13f}, {0.13f, 0.09f, 0.018f}, matCyanGlow(2.1f));
    // Subtle translucent-look HUD combiner frame posts on glare shield
    b.addBox({-0.14f, 0.90f, -3.30f}, {0.012f, 0.06f, 0.012f}, matSlate());
    b.addBox({0.14f, 0.90f, -3.30f}, {0.012f, 0.06f, 0.012f}, matSlate());

    // Center flight stick & left throttle quadrant
    b.addCylinder({0.f, 0.34f, -2.85f}, {0.f, 0.64f, -2.78f}, 0.025f, 0.022f, 8, matSlate());
    b.addBox({0.f, 0.66f, -2.77f}, {0.028f, 0.045f, 0.032f}, matGunmetal());
    b.addBox({-0.44f, 0.74f, -2.88f}, {0.055f, 0.03f, 0.045f}, matOchre());

    // Ejection seat (pan, reclined backrest, side bolsters, armored headrest, ochre pull handle)
    b.addBox({0.f, 0.38f, -2.28f}, {0.26f, 0.07f, 0.28f}, matSlate());
    b.addBox({0.f, 0.74f, -1.94f}, {0.25f, 0.36f, 0.08f}, matSlate());
    b.addBox({0.f, 1.18f, -1.86f}, {0.17f, 0.14f, 0.09f}, matGunmetal());
    b.addBox({0.f, 1.24f, -1.86f}, {0.19f, 0.03f, 0.10f}, matOchre());
    b.addBox({0.f, 0.42f, -2.56f}, {0.055f, 0.025f, 0.03f}, matOchre());

    parts_.cockpitInterior = b.endPart(start);
  }

  // 3) Pilot Torso & Flight Helmet Silhouette (skipped in 1st-person cockpitView)
  void buildPilot(Builder &b) {
    const auto start = b.beginPart();

    // Armored flight suit torso & shoulders
    b.addBox({0.f, 0.68f, -2.14f}, {0.20f, 0.22f, 0.13f}, matSlate());
    b.addBox({0.f, 0.84f, -2.14f}, {0.24f, 0.06f, 0.12f}, matCeramic());
    // Arms reaching toward stick & throttle
    b.addCylinder({-0.23f, 0.80f, -2.14f}, {-0.38f, 0.72f, -2.76f}, 0.055f, 0.045f, 8, matSlate());
    b.addCylinder({0.23f, 0.80f, -2.14f}, {0.06f, 0.65f, -2.74f}, 0.055f, 0.045f, 8, matSlate());
    // Flight helmet & dark reflective visor centered near cockpitEyeLocal()
    const V3 head{0.f, 1.07f, -2.22f};
    b.addCylinder({head.x, head.y - 0.13f, head.z}, {head.x, head.y + 0.13f, head.z},
                  0.125f, 0.115f, 14, matCeramic(), true, true, true);
    // Helmet visor facing nose (-Z)
    b.addBox({head.x, head.y + 0.01f, head.z - 0.105f}, {0.095f, 0.065f, 0.045f}, matGunmetal());
    b.addBox({head.x, head.y + 0.09f, head.z - 0.02f}, {0.035f, 0.055f, 0.12f}, matOchre());

    parts_.pilot = b.endPart(start);
  }

  // 4) Panoramic Bubble-Ribbed Canopy Frame + Translucent Bubble Glass + Lower Chin Window
  void buildCanopyFrameAndGlass(Builder &b) {
    // Bubble canopy longitudinal arch stations from z = -4.25 (front bow) to z = -1.20 (rear spine).
    struct Arch {
      float z;
      float halfW;
      float baseY;
      float peakY;
    };
    const std::array<Arch, 7> arches = {{
        {-4.25f, 0.48f, 0.76f, 0.94f},
        {-3.75f, 0.66f, 0.80f, 1.24f},
        {-3.15f, 0.77f, 0.84f, 1.54f},
        {-2.50f, 0.82f, 0.86f, 1.70f},
        {-1.90f, 0.82f, 0.90f, 1.66f},
        {-1.45f, 0.76f, 0.98f, 1.54f},
        {-1.18f, 0.64f, 1.08f, 1.38f},
    }};

    constexpr int kSegs = 8; // Circumferential arch segments from -X sill over top to +X sill
    auto archPoint = [&](const Arch &a, int k, float inflate) -> V3 {
      const float t = static_cast<float>(k) / static_cast<float>(kSegs); // 0 (-X) .. 1 (+X)
      const float ang = kPi * (1.f - t);                                 // pi .. 0
      const float c = std::cos(ang);
      const float s = std::sin(ang);
      const float x = (a.halfW + inflate) * c;
      const float y = a.baseY + (a.peakY - a.baseY + inflate) * std::pow(std::max(0.f, s), 0.78f);
      return {x, y, a.z};
    };

    // --- 4A: Structural Canopy Ribs & Chin Window Surround (Opaque) ---
    {
      const auto start = b.beginPart();

      // Side canopy sill rails (ochre-yellow outer frame + slate-blue inner rail)
      for (std::size_t i = 0; i + 1 < arches.size(); ++i) {
        for (int side : {0, kSegs}) {
          const V3 p0 = archPoint(arches[i], side, 0.015f);
          const V3 p1 = archPoint(arches[i + 1], side, 0.015f);
          b.addCylinder(p0, p1, 0.055f, 0.055f, 8, matOchre(), true, true, false);
          b.addCylinder({p0.x * 0.95f, p0.y - 0.03f, p0.z},
                        {p1.x * 0.95f, p1.y - 0.03f, p1.z},
                        0.042f, 0.042f, 6, matSlate(), true, true, false);
        }
      }

      // Transverse structural hoops at front bow (idx 0), mid-canopy rib (idx 2),
      // aft-canopy rib (idx 5), and rear bulkhead arch (idx 6).
      for (int idx : {0, 2, 5, 6}) {
        const float rOuter = (idx == 0 || idx == 6) ? 0.056f : 0.040f;
        const Material ribMat = (idx == 0 || idx == 2 || idx == 6) ? matOchre() : matSlate();
        for (int k = 0; k < kSegs; ++k) {
          const V3 p0 = archPoint(arches[idx], k, 0.018f);
          const V3 p1 = archPoint(arches[idx], k + 1, 0.018f);
          b.addCylinder(p0, p1, rOuter, rOuter, 8, ribMat, true, true, false);
        }
      }

      // Dual angled forward windshield bow struts framing the front glass
      for (float sx : {-1.f, 1.f}) {
        const int kSlot = (sx < 0.f) ? 2 : (kSegs - 2);
        const V3 p0 = archPoint(arches[0], kSlot, 0.016f);
        const V3 p1 = archPoint(arches[1], kSlot, 0.016f);
        const V3 p2 = archPoint(arches[2], kSlot, 0.016f);
        b.addCylinder(p0, p1, 0.034f, 0.034f, 6, matSlate(), true, true, false);
        b.addCylinder(p1, p2, 0.034f, 0.032f, 6, matOchre(), true, true, false);
      }

      // Lower chin observation window frame (ahead of front canopy bow: z = -5.22 .. -4.25)
      // Matches the iconic angled chin nose glass in the hero 3/4 view!
      const V3 chinFL{-0.38f, 0.56f, -5.20f};
      const V3 chinFR{0.38f, 0.56f, -5.20f};
      const V3 chinBL{-0.52f, 0.78f, -4.25f};
      const V3 chinBR{0.52f, 0.78f, -4.25f};
      b.addCylinder(chinFL, chinFR, 0.042f, 0.042f, 8, matOchre(), true, true, false);
      b.addCylinder(chinFL, chinBL, 0.042f, 0.044f, 8, matOchre(), true, true, false);
      b.addCylinder(chinFR, chinBR, 0.042f, 0.044f, 8, matOchre(), true, true, false);
      b.addCylinder(chinBL, chinBR, 0.046f, 0.046f, 8, matSlate(), true, true, false);

      parts_.canopyFrame = b.endPart(start);
    }

    // --- 4B: Translucent Canopy Bubble Glass & Chin Glass (Outward CCW Winding) ---
    {
      const auto start = b.beginPart();

      auto archNormal = [&](const Arch &a, int k) -> V3 {
        const V3 p = archPoint(a, k, 0.f);
        const V3 c{0.f, a.baseY - 0.15f, a.z};
        return unit(p - c);
      };

      for (std::size_t i = 0; i + 1 < arches.size(); ++i) {
        for (int k = 0; k < kSegs; ++k) {
          const V3 p00 = archPoint(arches[i], k, 0.f);
          const V3 p01 = archPoint(arches[i], k + 1, 0.f);
          const V3 p11 = archPoint(arches[i + 1], k + 1, 0.f);
          const V3 p10 = archPoint(arches[i + 1], k, 0.f);
          const V3 n00 = archNormal(arches[i], k);
          const V3 n01 = archNormal(arches[i], k + 1);
          const V3 n11 = archNormal(arches[i + 1], k + 1);
          const V3 n10 = archNormal(arches[i + 1], k);

          // Winding check: k goes from -X to +X (+X), i goes from -Z to +Z (+Z).
          // cross(p10 - p00, p01 - p00) = cross((0,0,+1), (+1,0,0)) = (0, +1, 0) OUTWARD!
          b.addQuadSmooth(p00, p10, p11, p01, n00, n10, n11, n01, matGlass(),
                          0.f, 0.f, 0.f, 0.f,
                          static_cast<float>(k) / kSegs, static_cast<float>(i) / 6.f,
                          static_cast<float>(k + 1) / kSegs, static_cast<float>(i + 1) / 6.f);
        }
      }

      // Lower chin observation window glass pane (outward normal points +Y / -Z)
      const V3 gFL{-0.36f, 0.565f, -5.18f};
      const V3 gFR{0.36f, 0.565f, -5.18f};
      const V3 gBL{-0.50f, 0.775f, -4.26f};
      const V3 gBR{0.50f, 0.775f, -4.26f};
      // cross(gBL - gFL, gFR - gFL) = cross((0,+,+), (+,0,0)) = (0, +, -) OUTWARD!
      b.addQuad(gFL, gBL, gBR, gFR, matGlass(), 0.25f, 0.1f, 0.1f, 0.25f);

      parts_.canopyGlass = b.endPart(start);
    }
  }

  // 5A) Wing-Root Recessed Engine Nacelle, Cyan-Lit Intake & Aft Vectoring Nozzle
  void buildWingNacelle(Builder &b, float sx, MeshSlice &outSlice) {
    const auto start = b.beginPart();

    // Armored slate-blue nacelle body (z = 0.00 .. +3.95 relative to nacelle origin z=+2.40)
    b.addBox({0.f, 0.f, 2.00f}, {0.42f, 0.27f, 1.92f}, matSlate(), 0.05f);
    // Bone-white upper aerodynamic fairing cap
    b.addBox({sx * 0.06f, 0.27f, 2.10f}, {0.36f, 0.07f, 1.65f}, matCeramic());
    // Carbon lower fairing plate
    b.addBox({sx * 0.06f, -0.27f, 2.10f}, {0.36f, 0.06f, 1.65f}, matCarbon(), 0.25f);

    // Forward beveled intake cowling (z = -0.35 .. +0.35) with ochre outer lip + glowing cyan ring!
    b.addBox({0.f, 0.24f, 0.05f}, {0.43f, 0.045f, 0.34f}, matOchre(), 0.25f);
    b.addBox({0.f, -0.24f, 0.05f}, {0.43f, 0.045f, 0.34f}, matOchre(), 0.35f);
    b.addBox({sx * 0.40f, 0.f, 0.05f}, {0.045f, 0.26f, 0.34f}, matOchre(), 0.25f);
    b.addBox({-sx * 0.40f, 0.f, 0.05f}, {0.045f, 0.26f, 0.34f}, matSlate(), 0.15f);
    // Dark recessed intake duct interior
    b.addBox({0.f, 0.f, 0.22f}, {0.33f, 0.18f, 0.12f}, matGunmetal());
    // Glowing cyan intake ring + amber inner vane (iconic signature from hero art!)
    b.addBox({0.f, 0.15f, 0.08f}, {0.31f, 0.028f, 0.14f}, matCyanGlow(3.2f));
    b.addBox({0.f, -0.15f, 0.08f}, {0.31f, 0.028f, 0.14f}, matCyanGlow(3.2f));
    b.addBox({sx * 0.30f, 0.f, 0.08f}, {0.028f, 0.17f, 0.14f}, matCyanGlow(3.0f));
    b.addBox({0.f, 0.f, 0.10f}, {0.26f, 0.025f, 0.12f}, matAmberGlow(2.4f));

    // Aft vectoring thruster nozzle barrel (z = +3.90 .. +4.88 -> world local z = +7.28!)
    b.addCylinder({0.f, 0.f, 3.85f}, {0.f, 0.f, 4.35f}, 0.36f, 0.34f, 14, matSlate(), false, false, true);
    // Ochre mechanical collar ring around thruster base
    b.addCylinder({0.f, 0.f, 3.92f}, {0.f, 0.f, 4.08f}, 0.38f, 0.38f, 14, matOchre(), false, false, true);
    // Tapered metallic nozzle petals
    b.addCylinder({0.f, 0.f, 4.35f}, {0.f, 0.f, 4.88f}, 0.34f, 0.28f, 14, matGunmetal(), false, true, false);
    // Glowing dynamic main thruster inner throat core (matTag = 7.0)
    b.addCylinder({0.f, 0.f, 4.42f}, {0.f, 0.f, 4.89f}, 0.24f, 0.21f, 12, matMainNozzleGlow(), false, true, true);

    outSlice = b.endPart(start);
  }

  // 5B) Inner Swept Airfoil Wing Blade (hinged at wing root)
  void buildInnerWing(Builder &b, float sx, MeshSlice &outSlice) {
    const auto start = b.beginPart();

    // Inner wing blade: u = 0.0 .. kInnerWingLen (2.75 m), chord tapers 2.45 m -> 1.48 m
    b.addWingSegment(sx, 0.0f, kInnerWingLen,
                     -1.38f, 1.04f, 0.26f,
                     -0.58f, 0.90f, 0.16f,
                     0.92f, 1.0f);

    // Slate-blue armored root hinge fairing collar & actuator housing
    b.addBox({sx * 0.28f, 0.f, -0.08f}, {0.34f, 0.17f, 0.88f}, matSlate());
    // Subtle dark actuator track recess near trailing edge
    b.addBox({sx * 1.45f, 0.08f, 0.72f}, {0.92f, 0.04f, 0.12f}, matGunmetal());

    outSlice = b.endPart(start);
  }

  // 5C) Outer Telescoping Wing Blade + Wingtip Sensor Probe Pod + Cyan Sensor Tip
  void buildOuterWingAndProbe(Builder &b, float sx, MeshSlice &outSlice) {
    const auto start = b.beginPart();

    // Outer blade (slightly slimmer than inner sleeve so telescopic slide never z-fights)
    b.addWingSegment(sx, 0.0f, kOuterWingLen,
                     -0.52f, 0.84f, 0.135f,
                     -0.14f, 0.62f, 0.080f,
                     -1.f, 0.95f);

    // Wingtip streamlined sensor pod at u = kOuterWingLen
    const float tipX = sx * (kOuterWingLen + 0.04f);
    // Main ceramic/slate pod fairing
    b.addCylinder({tipX, 0.f, 0.72f}, {tipX, 0.f, -0.52f}, 0.075f, 0.088f, 12, matCeramic(), true, true, true);
    // Slate-blue mounting cuff & ochre sensor bezel collar
    b.addCylinder({tipX, 0.f, 0.24f}, {tipX, 0.f, -0.22f}, 0.095f, 0.095f, 12, matSlate(), true, true, true);
    b.addCylinder({tipX, 0.f, -0.44f}, {tipX, 0.f, -0.60f}, 0.090f, 0.074f, 12, matOchre(), false, true, true);

    // Slender forward-pointing tapered wingtip sensor probe needle (hero art signature!)
    b.addCylinder({tipX, 0.f, -0.58f}, {tipX, 0.f, -1.32f}, 0.044f, 0.022f, 10, matSlate(), false, true, true);
    b.addCylinder({tipX, 0.f, -1.32f}, {tipX, 0.f, -1.78f}, 0.022f, 0.012f, 8, matChrome(), false, true, true);
    // Glowing cyan sensor tip emitter
    b.addCylinder({tipX, 0.f, -1.74f}, {tipX, 0.f, -1.90f}, 0.020f, 0.008f, 8, matCyanGlow(3.4f), true, true, true);

    outSlice = b.endPart(start);
  }

  // 5D) Animated Trailing-Edge Elevon Flap
  void buildElevon(Builder &b, float sx, MeshSlice &outSlice) {
    const auto start = b.beginPart();
    // Hinged along z = kElevonHingeZ (+1.02) on inner wing trailing edge
    b.addWingSegment(sx, 0.52f, 2.52f,
                     kElevonHingeZ, kElevonHingeZ + 0.38f, 0.08f,
                     kElevonHingeZ - 0.10f, kElevonHingeZ + 0.26f, 0.06f,
                     -1.f, 0.2f);
    outSlice = b.endPart(start);
  }

  // 6) Ventral VTOL Bay Doors & Dual Recessed VTOL Nozzles
  void buildVtolAssembly(Builder &b) {
    // Dual recessed VTOL thruster nozzles inside mid-belly bay
    {
      const auto start = b.beginPart();
      for (float sx : {-1.f, 1.f}) {
        const float nx = sx * 0.46f;
        // Outer slate-blue VTOL duct housing
        b.addCylinder({nx, kBellyY + 0.22f, kVtolBayZ}, {nx, kBellyY - 0.02f, kVtolBayZ},
                      0.35f, 0.31f, 16, matSlate(), true, false, true);
        // Inner dark nozzle collar
        b.addCylinder({nx, kBellyY + 0.16f, kVtolBayZ}, {nx, kBellyY - 0.035f, kVtolBayZ},
                      0.26f, 0.23f, 14, matGunmetal(), false, true, true);
        // Dynamic VTOL core glow ring (matTag = 8.0, 5 mm proud of gunmetal throat disc)
        b.addCylinder({nx, kBellyY + 0.12f, kVtolBayZ}, {nx, kBellyY - 0.042f, kVtolBayZ},
                      0.20f, 0.18f, 12, matVtolNozzleGlow(), false, true, true);
      }
      parts_.vtolNozzles = b.endPart(start);
    }

    // Left & right hinged VTOL belly doors (local origin at outboard hinge edge)
    {
      const auto start = b.beginPart();
      b.addBox({0.46f, 0.f, 0.f}, {0.45f, 0.035f, 1.02f}, matCarbon(), 0.35f);
      b.addBox({0.46f, 0.03f, 0.f}, {0.40f, 0.015f, 0.94f}, matSlate());
      parts_.vtolDoorLeft = b.endPart(start);
    }
    {
      const auto start = b.beginPart();
      b.addBox({-0.46f, 0.f, 0.f}, {0.45f, 0.035f, 1.02f}, matCarbon(), 0.35f);
      b.addBox({-0.46f, 0.03f, 0.f}, {0.40f, 0.015f, 0.94f}, matSlate());
      parts_.vtolDoorRight = b.endPart(start);
    }
  }

  // 7) Tricycle Twin-Wheel Landing Gear Struts, Wheels & Hinged Bay Doors
  void buildLandingGearMeshes(Builder &b) {
    // Nose gear bay doors (hinged along x = ±0.34)
    {
      const auto start = b.beginPart();
      b.addBox({0.17f, 0.f, 0.f}, {0.165f, 0.03f, 0.64f}, matCarbon(), 0.45f);
      b.addBox({0.17f, 0.025f, 0.f}, {0.13f, 0.012f, 0.56f}, matSlate());
      parts_.noseDoorLeft = b.endPart(start);
    }
    {
      const auto start = b.beginPart();
      b.addBox({-0.17f, 0.f, 0.f}, {0.165f, 0.03f, 0.64f}, matCarbon(), 0.45f);
      b.addBox({-0.17f, 0.025f, 0.f}, {0.13f, 0.012f, 0.56f}, matSlate());
      parts_.noseDoorRight = b.endPart(start);
    }

    // Nose gear upper shock cylinder & diagonal drag brace (local origin at belly hinge y=-0.44)
    {
      const auto start = b.beginPart();
      b.addCylinder({0.f, 0.05f, 0.f}, {0.f, -0.92f, 0.f}, 0.095f, 0.082f, 12, matSlate());
      b.addBox({0.f, -0.18f, 0.f}, {0.12f, 0.08f, 0.14f}, matOchre());
      // Diagonal forward drag brace
      b.addCylinder({0.f, 0.02f, -0.44f}, {0.f, -0.78f, -0.04f}, 0.036f, 0.032f, 8, matSlate());
      parts_.noseGearUpper = b.endPart(start);
    }

    // Nose gear lower chrome oleo piston, steering yoke & twin nose wheels (origin at wheel axle)
    {
      const auto start = b.beginPart();
      b.addCylinder({0.f, 0.05f, 0.f}, {0.f, 0.78f, 0.f}, 0.056f, 0.056f, 10, matChrome());
      // Torque scissor link
      b.addCylinder({0.f, 0.46f, 0.06f}, {0.f, 0.30f, 0.18f}, 0.022f, 0.022f, 6, matSlate());
      b.addCylinder({0.f, 0.30f, 0.18f}, {0.f, 0.14f, 0.06f}, 0.022f, 0.022f, 6, matSlate());
      // Twin-wheel horizontal axle + twin nose wheels (radius = 0.20 m)
      b.addCylinder({-0.22f, 0.f, 0.f}, {0.22f, 0.f, 0.f}, 0.045f, 0.045f, 10, matSlate());
      b.addWheel({-0.16f, 0.f, 0.f}, kNoseWheelRadius, 0.058f);
      b.addWheel({0.16f, 0.f, 0.f}, kNoseWheelRadius, 0.058f);
      parts_.noseGearLower = b.endPart(start);
    }

    // Main gear bay doors (hinged along outboard edge x = ±1.68)
    {
      const auto start = b.beginPart();
      b.addBox({0.34f, 0.f, 0.f}, {0.33f, 0.035f, 0.80f}, matCarbon(), 0.30f);
      b.addBox({0.34f, 0.028f, 0.f}, {0.28f, 0.015f, 0.72f}, matSlate());
      parts_.mainDoorLeft = b.endPart(start);
    }
    {
      const auto start = b.beginPart();
      b.addBox({-0.34f, 0.f, 0.f}, {0.33f, 0.035f, 0.80f}, matCarbon(), 0.30f);
      b.addBox({-0.34f, 0.028f, 0.f}, {0.28f, 0.015f, 0.72f}, matSlate());
      parts_.mainDoorRight = b.endPart(start);
    }

    // Main gear upper shock struts (left & right, slightly canted outward + inboard side brace)
    auto buildMainUpper = [&](float sx, MeshSlice &out) {
      const auto start = b.beginPart();
      b.addCylinder({0.f, 0.06f, 0.f}, {sx * 0.08f, -0.88f, 0.f}, 0.115f, 0.095f, 12, matSlate());
      b.addBox({sx * 0.02f, -0.22f, 0.f}, {0.14f, 0.10f, 0.16f}, matOchre());
      // Inboard diagonal side-brace link
      b.addCylinder({-sx * 0.46f, 0.04f, 0.f}, {sx * 0.04f, -0.74f, 0.f}, 0.040f, 0.034f, 8, matSlate());
      // Forward drag link
      b.addCylinder({0.f, 0.04f, -0.52f}, {sx * 0.06f, -0.68f, -0.04f}, 0.036f, 0.032f, 8, matSlate());
      out = b.endPart(start);
    };
    buildMainUpper(-1.f, parts_.mainGearUpperLeft);
    buildMainUpper(1.f, parts_.mainGearUpperRight);

    // Main gear lower chrome oleo piston + twin side-by-side main wheels (origin at wheel axle)
    {
      const auto start = b.beginPart();
      b.addCylinder({0.f, 0.04f, 0.f}, {0.f, 0.74f, 0.f}, 0.068f, 0.068f, 12, matChrome());
      // Torque scissor link
      b.addCylinder({0.f, 0.44f, -0.07f}, {0.f, 0.28f, -0.20f}, 0.026f, 0.026f, 6, matSlate());
      b.addCylinder({0.f, 0.28f, -0.20f}, {0.f, 0.12f, -0.07f}, 0.026f, 0.026f, 6, matSlate());
      // Twin-wheel axle & twin main wheels (radius = 0.24 m)
      b.addCylinder({-0.28f, 0.f, 0.f}, {0.28f, 0.f, 0.f}, 0.056f, 0.056f, 10, matSlate());
      b.addWheel({-0.19f, 0.f, 0.f}, kMainWheelRadius, 0.072f);
      b.addWheel({0.19f, 0.f, 0.f}, kMainWheelRadius, 0.072f);
      parts_.mainGearLower = b.endPart(start);
    }
  }

  // ---------------------------------------------------------------------------
  // OpenGL 4.6 Shaders & Resource Lifecycle
  // ---------------------------------------------------------------------------
  static GLuint compileShader(GLenum type, const char *src, const char *label) {
    const GLuint id = glCreateShader(type);
    auto specialized = planet::worldShaderSource(src);
    src = specialized.c_str();
    glShaderSource(id, 1, &src, nullptr);
    glCompileShader(id);
    GLint ok = 0;
    glGetShaderiv(id, GL_COMPILE_STATUS, &ok);
    if (!ok) {
      char log[2048]{};
      glGetShaderInfoLog(id, static_cast<GLsizei>(sizeof(log)), nullptr, log);
      glDeleteShader(id);
      throw std::runtime_error(std::string("ScoutBlockout shader (") + label + "): " + log);
    }
    return id;
  }

  static GLuint linkProgram(const char *vsSrc, const char *fsSrc, const char *label) {
    const GLuint vs = compileShader(GL_VERTEX_SHADER, vsSrc, label);
    GLuint fs = 0;
    GLuint prog = 0;
    try {
      fs = compileShader(GL_FRAGMENT_SHADER, fsSrc, label);
      prog = glCreateProgram();
      glAttachShader(prog, vs);
      glAttachShader(prog, fs);
      glLinkProgram(prog);
      GLint ok = 0;
      glGetProgramiv(prog, GL_LINK_STATUS, &ok);
      if (!ok) {
        char log[2048]{};
        glGetProgramInfoLog(prog, static_cast<GLsizei>(sizeof(log)), nullptr, log);
        throw std::runtime_error(std::string("ScoutBlockout link (") + label + "): " + log);
      }
    } catch (...) {
      glDeleteShader(vs);
      if (fs)
        glDeleteShader(fs);
      if (prog)
        glDeleteProgram(prog);
      throw;
    }
    glDeleteShader(vs);
    glDeleteShader(fs);
    return prog;
  }

  void ensureInitialized() {
    if (initialized_)
      return;

    static constexpr char kOpaqueVS[] = R"GLSL(#version 460 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;
layout(location = 3) in vec4 aPbr; // x=rough, y=metal, z=emissive, w=matTag
layout(location = 4) in vec3 aAux; // x=heatWeight, y=u, z=v

uniform mat4 uProjection;
uniform mat4 uCraftToCamRel;
uniform mat4 uPartModel;
uniform vec3 uCamRight;
uniform vec3 uCamUp;
uniform vec3 uCamForward;

out vec3 vRelPos;
out vec3 vWorldNormal;
out vec3 vCraftPos;
out vec3 vColor;
out vec4 vPbr;
out vec3 vAux;

void main() {
  vec4 craftP = uPartModel * vec4(aPos, 1.0);
  vec3 craftN = normalize(mat3(uPartModel) * aNormal);
  vec3 relP = (uCraftToCamRel * craftP).xyz;
  vRelPos = relP;
  vWorldNormal = normalize(mat3(uCraftToCamRel) * craftN);
  vCraftPos = craftP.xyz;
  vColor = aColor;
  vPbr = aPbr;
  vAux = aAux;

  vec3 viewP = vec3(dot(relP, uCamRight), dot(relP, uCamUp), -dot(relP, uCamForward));
  gl_Position = uProjection * vec4(viewP, 1.0);
}
)GLSL";

    static constexpr char kOpaqueFS[] = R"GLSL(#version 460 core
in vec3 vRelPos;
in vec3 vWorldNormal;
in vec3 vCraftPos;
in vec3 vColor;
in vec4 vPbr;
in vec3 vAux;

uniform vec3 uSunDir;
uniform vec3 uPlanetUp;
uniform float uAltitudeASL;
uniform vec3 uSkyZenith;
uniform vec3 uSkyHorizon;
uniform vec3 uGroundBounce;
uniform vec3 uSunTransmittance;
uniform float uWetness;
uniform float uLightningFlash;
uniform float uReentryHeat;
uniform float uHullTemp;
uniform float uMainThrottle;
uniform float uVtolThrottle;
uniform float uBoostActive;
uniform float uCanopyTint;
uniform float uGlassPass;

layout(location = 0) out vec4 fragColor;
layout(location = 2) out vec4 materialAlbedo;

const float PI = 3.14159265;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

// Returns vec3(hexEdgeDist, cellId.x, cellId.y) for procedural carbon-carbon TPS tiles.
vec3 hexGrid(vec2 p) {
  const vec2 s = vec2(1.0, 1.7320508);
  vec4 hC = floor(vec4(p, p - vec2(0.5, 1.0)) / s.xyxy) + 0.5;
  vec4 h = vec4(p - hC.xy * s, p - (hC.zw + 0.5) * s);
  vec2 d = dot(h.xy, h.xy) < dot(h.zw, h.zw) ? h.xy : h.zw;
  vec2 id = dot(h.xy, h.xy) < dot(h.zw, h.zw) ? hC.xy : hC.zw + 0.5;
  vec2 ad = abs(d);
  float edge = 0.5 - max(dot(ad, s * 0.5), ad.x);
  return vec3(edge, id);
}

float distributionGGX(float NoH, float alpha) {
  float a2 = alpha * alpha;
  float d = (NoH * a2 - NoH) * NoH + 1.0;
  return a2 / max(PI * d * d, 1e-6);
}

float visibilityGGX(float NoV, float NoL, float alpha) {
  float a2 = alpha * alpha;
  float v = NoL * sqrt(NoV * NoV * (1.0 - a2) + a2);
  float l = NoV * sqrt(NoL * NoL * (1.0 - a2) + a2);
  return 0.5 / max(v + l, 1e-5);
}

vec3 fresnelSchlick(vec3 f0, float VoH) {
  return f0 + (1.0 - f0) * pow(clamp(1.0 - VoH, 0.0, 1.0), 5.0);
}

vec3 blackbodyGlow(float t) {
  vec3 c1 = vec3(1.10, 0.07, 0.01);
  vec3 c2 = vec3(3.80, 0.72, 0.07);
  vec3 c3 = vec3(7.60, 3.30, 0.90);
  return mix(mix(vec3(0.0), c1, smoothstep(0.0, 0.35, t)),
             mix(c2, c3, smoothstep(0.65, 1.0, t)),
             smoothstep(0.28, 0.85, t));
}

void main() {
  vec3 N = normalize(vWorldNormal);
  if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(-vRelPos);
  vec3 L = normalize(uSunDir);
  vec3 H = normalize(V + L);

  vec3 albedo = vColor;
  float rough = clamp(vPbr.x, 0.04, 0.98);
  float metal = clamp(vPbr.y, 0.0, 1.0);
  float emissive = vPbr.z;
  float tag = vPbr.w;
  float heatW = vAux.x;
  vec2 puv = vAux.yz;

  // Procedural spacecraft micro-detail (anti-aliased via fwidth so zero shimmer).
  float seamHotspot = 1.0;
  if (abs(tag - 1.0) < 0.35) {
    // Dark hexagonal carbon-carbon thermal tiles
    vec2 tileUv = vec2(vCraftPos.x + vCraftPos.y * 0.45, vCraftPos.z) * 5.2;
    vec3 hx = hexGrid(tileUv);
    float fw = max(fwidth(hx.x), 0.008);
    float groove = 1.0 - smoothstep(0.025, 0.025 + fw * 1.6, hx.x);
    float cellVar = hash21(hx.yz) - 0.5;
    albedo *= (1.0 + cellVar * 0.16) * (1.0 - 0.42 * groove);
    rough = clamp(rough + cellVar * 0.07 + 0.14 * groove, 0.18, 0.95);
    seamHotspot = 1.0 + 0.35 * groove;
  } else if (tag < 0.35) {
    // Bone-white ceramic hull panels & inspection seams
    vec2 gp = puv * 1.65;
    vec2 cell = floor(gp);
    vec2 f = fract(gp);
    vec2 fw = max(fwidth(gp), vec2(0.004));
    vec2 edge = min(f, 1.0 - f);
    float line = 1.0 - min(smoothstep(0.012, 0.012 + fw.x * 1.5, edge.x),
                           smoothstep(0.012, 0.012 + fw.y * 1.5, edge.y));
    float panelVar = hash21(cell) - 0.5;
    albedo *= (1.0 + panelVar * 0.065) * (1.0 - 0.18 * line);
    rough = clamp(rough + panelVar * 0.04 + 0.10 * line, 0.16, 0.85);
  } else if (abs(tag - 2.0) < 0.35) {
    // Slate-blue metallic bay panel lines
    vec2 gp = puv * 2.2;
    vec2 f = fract(gp);
    vec2 fw = max(fwidth(gp), vec2(0.005));
    vec2 edge = min(f, 1.0 - f);
    float line = 1.0 - min(smoothstep(0.014, 0.014 + fw.x * 1.5, edge.x),
                           smoothstep(0.014, 0.014 + fw.y * 1.5, edge.y));
    albedo *= (1.0 - 0.24 * line);
    rough = clamp(rough + 0.12 * line, 0.12, 0.90);
  }

  // Local rain wetness darkening & glossy film when in low atmosphere.
  float atmoFactor = 1.0 - smoothstep(14000.0, 48000.0, uAltitudeASL);
  float wet = uWetness * atmoFactor;
  if (uGlassPass < 0.5 && tag < 4.5) {
    albedo *= mix(1.0, 0.72, wet * 0.65);
    rough = mix(rough, min(rough, 0.20), wet * 0.75);
  }

  // Sun visibility over the 600 km spherical planet horizon.
  float sunCos = dot(uPlanetUp, L);
  float horizonCos = -sqrt(max(0.0, 2.0 * max(0.0, uAltitudeASL) / WORLD_RADIUS_M));
  float sunVis = smoothstep(horizonCos - 0.008, horizonCos + 0.014, sunCos);
  vec3 daySun = mix(vec3(0.94, 0.50, 0.29), vec3(1.22, 1.12, 0.96), smoothstep(-0.01, 0.27, sunCos));
  vec3 spaceSun = vec3(1.32, 1.28, 1.22);
  vec3 sunColor = mix(spaceSun, daySun * uSunTransmittance, atmoFactor) * sunVis * 1.20;

  // Hemisphere Sky + Ground / Planet Earthshine IBL.
  float upN = dot(N, uPlanetUp);
  float dayLift = smoothstep(-0.14, 0.22, sunCos);
  vec3 skyTop = mix(vec3(0.010, 0.014, 0.022), uSkyZenith * (0.25 + 0.95 * dayLift), atmoFactor);
  vec3 skyMid = mix(vec3(0.016, 0.022, 0.032), uSkyHorizon * (0.20 + 0.95 * dayLift), atmoFactor);
  vec3 earthBounce = mix(vec3(0.11, 0.17, 0.22) * (0.08 + 0.92 * dayLift),
                         uGroundBounce * (0.25 + 1.05 * dayLift), atmoFactor);

  vec3 hemiDiffuse = upN >= 0.0
      ? mix(skyMid, skyTop, pow(upN, 0.65))
      : mix(skyMid * 0.72, earthBounce, pow(-upN, 0.70));
  hemiDiffuse += vec3(0.65, 0.75, 0.95) * uLightningFlash * 0.35;

  vec3 R = reflect(-V, N);
  float upR = dot(R, uPlanetUp);
  vec3 hemiSpec = upR >= 0.0
      ? mix(skyMid * 1.15, skyTop * 1.10, pow(upR, 0.55))
      : mix(skyMid * 0.65, earthBounce * 0.95, pow(-upR, 0.65));
  hemiSpec += vec3(0.75, 0.85, 1.0) * uLightningFlash * 0.45;

  float NoL = max(dot(N, L), 0.0);
  float NoV = clamp(dot(N, V), 1e-4, 1.0);
  float NoH = max(dot(N, H), 0.0);
  float VoH = max(dot(V, H), 0.0);
  float alpha = max(rough * rough, 0.0025);

  vec3 f0 = mix(vec3(0.045), albedo, metal);
  vec3 F = fresnelSchlick(f0, VoH);
  float D = distributionGGX(NoH, alpha);
  float Vis = visibilityGGX(NoV, NoL, alpha);

  vec3 direct = (albedo * (1.0 - metal) * (vec3(1.0) - F) + F * PI * D * Vis) * NoL * sunColor;

  vec3 Fenv = fresnelSchlick(f0, NoV);
  float envSpecWeight = mix(0.95, 0.16, rough);
  vec3 ambient = albedo * (1.0 - metal) * (vec3(1.0) - Fenv) * hemiDiffuse * 0.95 +
                 Fenv * hemiSpec * envSpecWeight;

  // Crisp silhouette rim lighting so dark carbon nose & slate bays read cleanly from orbit or canyons.
  float rim = pow(1.0 - NoV, 4.0) * (0.14 + 0.35 * max(0.0, dot(N, L) * 0.5 + 0.5));
  vec3 rimColor = mix(skyMid + vec3(0.06, 0.08, 0.11), sunColor * 0.35, sunVis * 0.5);
  vec3 color = direct + ambient + rimColor * rim * (1.0 - rough * 0.55);

  // Translucent canopy & chin glass pass.
  if (uGlassPass > 0.5) {
    float fGlass = 0.06 + 0.94 * pow(1.0 - NoV, 4.5);
    vec3 glassTint = mix(vec3(0.04, 0.10, 0.13), vec3(0.015, 0.025, 0.035), uCanopyTint);
    vec3 specSun = vec3(1.0) * PI * distributionGGX(NoH, 0.008) * visibilityGGX(NoV, NoL, 0.008) * NoL * sunColor;
    vec3 glassCol = glassTint * (hemiDiffuse + sunColor * 0.18) + hemiSpec * fGlass * 1.15 + specSun * 0.85;
    float glassAlpha = clamp(0.24 + 0.54 * fGlass + 0.32 * uCanopyTint, 0.22, 0.92);
    materialAlbedo = vec4(0); // Zero source alpha preserves the underlying material.
    fragColor = vec4(glassCol, glassAlpha);
    return;
  }

  // Dynamic emissives: cyan/amber intakes, MFD screens, wingtip probes, main & VTOL thrusters.
  if (abs(tag - 7.0) < 0.35) {
    // Main engine inner nozzle throat glow
    float drive = 0.42 + 2.2 * uMainThrottle + 1.8 * uBoostActive;
    vec3 nozzleHue = mix(vec3(0.95, 0.52, 0.14), vec3(0.24, 0.92, 1.00),
                         clamp(uMainThrottle * 0.85 + 0.25, 0.0, 1.0));
    nozzleHue = mix(nozzleHue, vec3(0.85, 0.96, 1.00), uBoostActive * 0.65);
    color += nozzleHue * drive;
  } else if (abs(tag - 8.0) < 0.35) {
    // Ventral VTOL thruster inner throat glow
    float drive = 0.25 + 2.6 * uVtolThrottle;
    vec3 vtolHue = mix(vec3(1.00, 0.46, 0.12), vec3(0.45, 0.94, 1.00), clamp(uVtolThrottle, 0.0, 1.0));
    color += vtolHue * drive;
  } else if (emissive > 0.001) {
    float boostMul = (abs(tag - 5.0) < 0.35) ? (1.0 + 0.35 * uMainThrottle) : 1.0;
    color += vColor * emissive * boostMul;
  }

  // Incandescent reentry thermal glow along carbon nosecap, chined belly & wing leading edges.
  float thermalDrive = max(uReentryHeat, uHullTemp * 0.55) * heatW;
  if (thermalDrive > 0.01) {
    // Concentrate hottest glow toward forward nose (-Z) and carbon hex seams.
    float noseBias = smoothstep(4.5, -7.6, vCraftPos.z);
    float glowAmt = clamp(thermalDrive * (0.65 + 0.55 * noseBias) * seamHotspot, 0.0, 1.25);
    color += blackbodyGlow(glowAmt) * glowAmt;
  }

  materialAlbedo = vec4(0);
  fragColor = vec4(color, 1.0);
}
)GLSL";

    static constexpr char kShadowVS[] = R"GLSL(#version 460 core
layout(location = 0) in vec3 aPos;
uniform mat4 uMvp;
void main() {
  gl_Position = uMvp * vec4(aPos, 1.0);
}
)GLSL";

    static constexpr char kShadowFS[] = R"GLSL(#version 460 core
void main() {}
)GLSL";

    opaqueProg_ = linkProgram(kOpaqueVS, kOpaqueFS, "opaque");
    shadowProg_ = linkProgram(kShadowVS, kShadowFS, "shadow");

    uOpaque_.projection = glGetUniformLocation(opaqueProg_, "uProjection");
    uOpaque_.craftToCamRel = glGetUniformLocation(opaqueProg_, "uCraftToCamRel");
    uOpaque_.partModel = glGetUniformLocation(opaqueProg_, "uPartModel");
    uOpaque_.camRight = glGetUniformLocation(opaqueProg_, "uCamRight");
    uOpaque_.camUp = glGetUniformLocation(opaqueProg_, "uCamUp");
    uOpaque_.camForward = glGetUniformLocation(opaqueProg_, "uCamForward");
    uOpaque_.sunDir = glGetUniformLocation(opaqueProg_, "uSunDir");
    uOpaque_.planetUp = glGetUniformLocation(opaqueProg_, "uPlanetUp");
    uOpaque_.altitudeASL = glGetUniformLocation(opaqueProg_, "uAltitudeASL");
    uOpaque_.skyZenith = glGetUniformLocation(opaqueProg_, "uSkyZenith");
    uOpaque_.skyHorizon = glGetUniformLocation(opaqueProg_, "uSkyHorizon");
    uOpaque_.groundBounce = glGetUniformLocation(opaqueProg_, "uGroundBounce");
    uOpaque_.sunTransmittance = glGetUniformLocation(opaqueProg_, "uSunTransmittance");
    uOpaque_.wetness = glGetUniformLocation(opaqueProg_, "uWetness");
    uOpaque_.lightningFlash = glGetUniformLocation(opaqueProg_, "uLightningFlash");
    uOpaque_.reentryHeat = glGetUniformLocation(opaqueProg_, "uReentryHeat");
    uOpaque_.hullTemp = glGetUniformLocation(opaqueProg_, "uHullTemp");
    uOpaque_.mainThrottle = glGetUniformLocation(opaqueProg_, "uMainThrottle");
    uOpaque_.vtolThrottle = glGetUniformLocation(opaqueProg_, "uVtolThrottle");
    uOpaque_.boostActive = glGetUniformLocation(opaqueProg_, "uBoostActive");
    uOpaque_.canopyTint = glGetUniformLocation(opaqueProg_, "uCanopyTint");
    uOpaque_.glassPass = glGetUniformLocation(opaqueProg_, "uGlassPass");

    uShadowMvp_ = glGetUniformLocation(shadowProg_, "uMvp");

    std::vector<ScoutVertex> verts;
    std::vector<std::uint32_t> indices;
    buildAllParts(verts, indices);

    glCreateVertexArrays(1, &vao_);
    glCreateBuffers(1, &vbo_);
    glCreateBuffers(1, &ibo_);

    glNamedBufferData(vbo_, static_cast<GLsizeiptr>(verts.size() * sizeof(ScoutVertex)),
                      verts.data(), GL_STATIC_DRAW);
    glNamedBufferData(ibo_, static_cast<GLsizeiptr>(indices.size() * sizeof(std::uint32_t)),
                      indices.data(), GL_STATIC_DRAW);

    glVertexArrayVertexBuffer(vao_, 0, vbo_, 0, static_cast<GLsizei>(sizeof(ScoutVertex)));
    glVertexArrayElementBuffer(vao_, ibo_);

    for (GLuint loc = 0; loc < 5; ++loc) {
      glEnableVertexArrayAttrib(vao_, loc);
      glVertexArrayAttribBinding(vao_, loc, 0);
    }
    glVertexArrayAttribFormat(vao_, 0, 3, GL_FLOAT, GL_FALSE, offsetof(ScoutVertex, pos));
    glVertexArrayAttribFormat(vao_, 1, 3, GL_FLOAT, GL_FALSE, offsetof(ScoutVertex, normal));
    glVertexArrayAttribFormat(vao_, 2, 3, GL_FLOAT, GL_FALSE, offsetof(ScoutVertex, color));
    glVertexArrayAttribFormat(vao_, 3, 4, GL_FLOAT, GL_FALSE, offsetof(ScoutVertex, rough));
    glVertexArrayAttribFormat(vao_, 4, 3, GL_FLOAT, GL_FALSE, offsetof(ScoutVertex, heat));

    initialized_ = true;
  }

  void drawPart(const MeshSlice &slice, const Matrix &partModel) const {
    if (slice.count == 0)
      return;
    glUniformMatrix4fv(uOpaque_.partModel, 1, GL_FALSE, partModel.e.data());
    glDrawElements(GL_TRIANGLES, static_cast<GLsizei>(slice.count), GL_UNSIGNED_INT,
                   reinterpret_cast<const void *>(
                       static_cast<std::uintptr_t>(slice.firstIndex) * sizeof(std::uint32_t)));
  }

  void destroyGL() {
    if (!initialized_)
      return;
    if (vao_)
      glDeleteVertexArrays(1, &vao_);
    if (vbo_)
      glDeleteBuffers(1, &vbo_);
    if (ibo_)
      glDeleteBuffers(1, &ibo_);
    if (opaqueProg_)
      glDeleteProgram(opaqueProg_);
    if (shadowProg_)
      glDeleteProgram(shadowProg_);
    vao_ = vbo_ = ibo_ = opaqueProg_ = shadowProg_ = 0;
    initialized_ = false;
  }

  bool initialized_ = false;
  GLuint opaqueProg_ = 0;
  GLuint shadowProg_ = 0;
  GLuint vao_ = 0;
  GLuint vbo_ = 0;
  GLuint ibo_ = 0;
  Parts parts_{};
  OpaqueUniforms uOpaque_{};
  GLint uShadowMvp_ = -1;
};

} // namespace orbital_scout
