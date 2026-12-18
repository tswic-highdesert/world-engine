#pragma once

#include "planet_render_state.hpp"
#include "scout_blockout.hpp"
#include "scout_types.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace orbital_scout {

// Canonical craft rig dimensions & anchor points (craft body frame:
// +X starboard, +Y dorsal, -Z nose, +Z aft) shared across VFX, proxy hull,
// and upcoming blockout / Tripo mesh rigs.
struct ScoutRigLayout {
  static constexpr float kPi = 3.14159265358979323846f;
  static constexpr float kMaxSFoilHalfAngleRad = 26.f * kPi / 180.f;

  // Wing index order: 0=Upper-Port, 1=Upper-Starboard, 2=Lower-Port, 3=Lower-Starboard.
  static constexpr float wingSide(int i) { return (i & 1) ? 1.f : -1.f; }
  static constexpr float wingVert(int i) { return (i < 2) ? 1.f : -1.f; }

  static float sFoilHalfAngleRad(float sFoilDeploy) {
    return std::clamp(sFoilDeploy, 0.f, 1.f) * kMaxSFoilHalfAngleRad;
  }

  static V3 wingPivotLocal(int wingIndex) {
    return {wingSide(wingIndex) * 1.15f, wingVert(wingIndex) * 0.30f, 0.85f};
  }

  // Transform a point expressed relative to a wing's hinge pivot into craft local coords.
  static V3 wingToCraftLocal(int wingIndex, float sFoilDeploy, V3 offsetFromPivot) {
    const float side = wingSide(wingIndex);
    const float vert = wingVert(wingIndex);
    const float theta = side * vert * sFoilHalfAngleRad(sFoilDeploy);
    const float c = std::cos(theta);
    const float s = std::sin(theta);
    const V3 pivot = wingPivotLocal(wingIndex);
    return {
        pivot.x + offsetFromPivot.x * c - offsetFromPivot.y * s,
        pivot.y + offsetFromPivot.x * s + offsetFromPivot.y * c,
        pivot.z + offsetFromPivot.z,
    };
  }

  // 4 articulated S-foil main engine nozzle exits (locked to approved #3 blockout).
  static V3 sFoilNozzleLocal(int wingIndex, float sFoilDeploy) {
    const auto pts = ScoutBlockoutRenderer::nozzleLocalPositions(sFoilDeploy);
    return pts[std::size_t(std::clamp(wingIndex, 0, 3))];
  }

  // 4 articulated S-foil wingtip contrail emitters (locked to approved #3 blockout).
  static V3 sFoilWingtipLocal(int wingIndex, float sFoilDeploy) {
    const auto pts = ScoutBlockoutRenderer::wingtipLocalPositions(sFoilDeploy);
    return pts[std::size_t(std::clamp(wingIndex, 0, 3))];
  }

  // 3 ventral VTOL nozzle origins (port, starboard recessed VTOL bays + chin trim).
  static V3 vtolNozzleLocal(int idx) {
    constexpr std::array<V3, 3> kPos{{
        {-0.46f, -0.62f, 0.85f},
        {0.46f, -0.62f, 0.85f},
        {0.00f, -0.58f, -4.25f},
    }};
    return kPos[std::size_t(std::clamp(idx, 0, 2))];
  }

  // 2 forward-facing retro thruster exits (cheek intake thruster vents).
  static V3 retroNozzleLocal(int idx) {
    return {idx == 0 ? -1.42f : 1.42f, 0.05f, -3.45f};
  }

  static planet::Axis localToWorldD(const planet::Axis &originD, const QuatD &q, V3 local) {
    return originD + q.rotate({double(local.x), double(local.y), double(local.z)});
  }

  // Double-precision camera-relative conversion: subtracts eyeD in double BEFORE float cast.
  static V3 localToRel(const planet::Axis &originD, const QuatD &q, const planet::Axis &eyeD,
                       V3 local) {
    const planet::Axis relOrigin = originD - eyeD;
    const planet::Axis offset = q.rotate({double(local.x), double(local.y), double(local.z)});
    return (relOrigin + offset).render();
  }
};

// Camera-relative double-precision-safe OpenGL 4.6 procedural VFX & proxy renderer:
//   A. Orbital Mothership Proxy (~180 m carrier with illuminated bay & orbital glint)
//   B. Quad S-Foil Engine Plumes (vacuum expansion vs atmo Mach-diamonds) + VTOL/RCS/Retro
//   C. Atmospheric Reentry Plasma Bow-Shock Shell
//   D. Wingtip Contrail Ribbons + Expanding Holographic Survey Scan Wave Shell
//   E. Articulated X-Wing Scout Proxy Hull (animating S-foils, VTOL, gear, elevons, rudder)
class ScoutVfxRenderer {
  struct SolidVertex {
    V3 pos;
    V3 normal;
    V3 albedo;
    V3 emissive;
    V3 matParams; // x = roughness, y = metallic, z = material tag
  };

  struct PlumeVertex {
    V3 pos;    // unit cone coords: x,y radial, z in [0,1] along exhaust axis
    V3 normal; // radial outward normal
    float u;   // [0,1] around circumference
    float v;   // [0,1] along plume (0 = nozzle, 1 = tip)
  };

  struct RibbonVertex {
    V3 posRel;
    V3 color;
    float alpha;
    float edge; // -1..+1 across ribbon width
  };

  struct TrailSample {
    planet::Axis posD{0, 0, 0};
    float age = 0.f;
    float maxAge = 2.6f;
    float intensity = 0.f;
    float heat = 0.f;
    float halfWidth = 0.24f;
  };

  struct TrailBuffer {
    static constexpr std::size_t kCapacity = 96;
    std::array<TrailSample, kCapacity> ring{};
    std::size_t head = 0;
    std::size_t count = 0;
    bool hasLastPos = false;
    planet::Axis lastPosD{0, 0, 0};

    void clear() {
      head = 0;
      count = 0;
      hasLastPos = false;
    }

    void push(const TrailSample &s) {
      ring[head] = s;
      head = (head + 1) % kCapacity;
      if (count < kCapacity)
        ++count;
      lastPosD = s.posD;
      hasLastPos = true;
    }

    const TrailSample &atOldest(std::size_t i) const {
      const std::size_t start = (head + kCapacity - count) % kCapacity;
      return ring[(start + i) % kCapacity];
    }

    TrailSample &atOldestMut(std::size_t i) {
      const std::size_t start = (head + kCapacity - count) % kCapacity;
      return ring[(start + i) % kCapacity];
    }
  };

  // GL programs
  GLuint solidProg_ = 0;
  GLuint plumeProg_ = 0;
  GLuint reentryProg_ = 0;
  GLuint ribbonProg_ = 0;
  GLuint scanProg_ = 0;
  GLuint beaconProg_ = 0;

  // Static & dynamic geometry buffers
  GLuint mothershipVao_ = 0, mothershipVbo_ = 0;
  GLsizei mothershipVertCount_ = 0;
  planet::Axis builtBayOffset_{0.0, -18.0, 0.0};
  bool mothershipBuilt_ = false;

  GLuint craftVao_ = 0, craftVbo_ = 0;
  std::size_t craftCapacity_ = 0;

  GLuint coneVao_ = 0, coneVbo_ = 0;
  GLsizei coneVertCount_ = 0;

  GLuint bowShockVao_ = 0, bowShockVbo_ = 0;
  GLsizei bowShockVertCount_ = 0;

  GLuint sphereVao_ = 0, sphereVbo_ = 0;
  GLsizei sphereVertCount_ = 0;

  GLuint ribbonVao_ = 0, ribbonVbo_ = 0;
  std::size_t ribbonCapacity_ = 0;

  GLuint dummyVao_ = 0;

  std::array<TrailBuffer, 4> trails_{};
  bool initialized_ = false;
  planet::Axis lastCraftPosD_{0, 0, 0};
  bool hasLastCraftPos_ = false;

  // Scratch vectors reused across frames to avoid per-frame allocations.
  std::vector<SolidVertex> craftScratch_;
  std::vector<RibbonVertex> ribbonScratch_;

  // --- Shader compilation helpers ---
  static GLuint compileShader(GLenum stage, const char *src) {
    GLuint shader = glCreateShader(stage);
    glShaderSource(shader, 1, &src, nullptr);
    glCompileShader(shader);
    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
      GLint len = 0;
      glGetShaderiv(shader, GL_INFO_LOG_LENGTH, &len);
      std::string log(std::size_t(std::max(len, 1)), '\0');
      glGetShaderInfoLog(shader, len, nullptr, log.data());
      glDeleteShader(shader);
      throw std::runtime_error("ScoutVfxRenderer shader compile failed: " + log);
    }
    return shader;
  }

  static GLuint linkProgram(const char *vertSrc, const char *fragSrc) {
    GLuint vs = compileShader(GL_VERTEX_SHADER, vertSrc);
    GLuint fs = 0;
    try {
      fs = compileShader(GL_FRAGMENT_SHADER, fragSrc);
    } catch (...) {
      glDeleteShader(vs);
      throw;
    }
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
      GLint len = 0;
      glGetProgramiv(prog, GL_INFO_LOG_LENGTH, &len);
      std::string log(std::size_t(std::max(len, 1)), '\0');
      glGetProgramInfoLog(prog, len, nullptr, log.data());
      glDeleteProgram(prog);
      throw std::runtime_error("ScoutVfxRenderer program link failed: " + log);
    }
    return prog;
  }

  static Matrix frameProjection(const planet::RenderFrame &frame) {
    if (frame.reversedZ) {
      return perspectiveReversedZ(frame.fov, frame.aspect, frame.nearZ, frame.jitterX,
                                  frame.jitterY);
    }
    return perspective(frame.fov, frame.aspect, frame.nearZ, frame.farZ);
  }

  static void setCameraUniforms(GLuint prog, const planet::RenderFrame &frame, const Matrix &proj) {
    glUniformMatrix4fv(glGetUniformLocation(prog, "uProjection"), 1, GL_FALSE, proj.e.data());
    glUniform3f(glGetUniformLocation(prog, "uCamRight"), frame.right.x, frame.right.y,
                frame.right.z);
    glUniform3f(glGetUniformLocation(prog, "uCamUp"), frame.up.x, frame.up.y, frame.up.z);
    glUniform3f(glGetUniformLocation(prog, "uCamForward"), frame.forward.x, frame.forward.y,
                frame.forward.z);
  }

  // --- Procedural hard-surface mesh builders ---
  static void pushQuad(std::vector<SolidVertex> &out, V3 p0, V3 p1, V3 p2, V3 p3, V3 albedo,
                       V3 emissive, V3 matParams) {
    const V3 n = unit(cross(p1 - p0, p2 - p0));
    out.push_back({p0, n, albedo, emissive, matParams});
    out.push_back({p1, n, albedo, emissive, matParams});
    out.push_back({p2, n, albedo, emissive, matParams});
    out.push_back({p0, n, albedo, emissive, matParams});
    out.push_back({p2, n, albedo, emissive, matParams});
    out.push_back({p3, n, albedo, emissive, matParams});
  }

  static void pushTri(std::vector<SolidVertex> &out, V3 p0, V3 p1, V3 p2, V3 albedo, V3 emissive,
                      V3 matParams) {
    const V3 n = unit(cross(p1 - p0, p2 - p0));
    out.push_back({p0, n, albedo, emissive, matParams});
    out.push_back({p1, n, albedo, emissive, matParams});
    out.push_back({p2, n, albedo, emissive, matParams});
  }

  // Oriented box given center, half-extents, and local basis vectors (rx, uy, bz).
  static void pushOrientedBox(std::vector<SolidVertex> &out, V3 c, V3 half, V3 rx, V3 uy, V3 bz,
                              V3 albedo, V3 emissive, V3 matParams) {
    const V3 dx = rx * half.x;
    const V3 dy = uy * half.y;
    const V3 dz = bz * half.z;
    const V3 p000 = c - dx - dy - dz;
    const V3 p100 = c + dx - dy - dz;
    const V3 p110 = c + dx + dy - dz;
    const V3 p010 = c - dx + dy - dz;
    const V3 p001 = c - dx - dy + dz;
    const V3 p101 = c + dx - dy + dz;
    const V3 p111 = c + dx + dy + dz;
    const V3 p011 = c - dx + dy + dz;

    pushQuad(out, p001, p101, p111, p011, albedo, emissive, matParams); // +Z
    pushQuad(out, p100, p000, p010, p110, albedo, emissive, matParams); // -Z
    pushQuad(out, p101, p100, p110, p111, albedo, emissive, matParams); // +X
    pushQuad(out, p000, p001, p011, p010, albedo, emissive, matParams); // -X
    pushQuad(out, p011, p111, p110, p010, albedo, emissive, matParams); // +Y
    pushQuad(out, p000, p100, p101, p001, albedo, emissive, matParams); // -Y
  }

  static void pushBox(std::vector<SolidVertex> &out, V3 center, V3 half, V3 albedo, V3 emissive,
                      V3 matParams) {
    pushOrientedBox(out, center, half, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}, albedo, emissive,
                    matParams);
  }

  // Tapered frustum aligned along local Z (z0 -> z1) with arbitrary basis.
  static void pushTaperedBox(std::vector<SolidVertex> &out, V3 c0, V3 half0, V3 c1, V3 half1,
                             V3 rx, V3 uy, V3 albedo, V3 emissive, V3 matParams) {
    const V3 a00 = c0 - rx * half0.x - uy * half0.y;
    const V3 a10 = c0 + rx * half0.x - uy * half0.y;
    const V3 a11 = c0 + rx * half0.x + uy * half0.y;
    const V3 a01 = c0 - rx * half0.x + uy * half0.y;

    const V3 b00 = c1 - rx * half1.x - uy * half1.y;
    const V3 b10 = c1 + rx * half1.x - uy * half1.y;
    const V3 b11 = c1 + rx * half1.x + uy * half1.y;
    const V3 b01 = c1 - rx * half1.x + uy * half1.y;

    pushQuad(out, a10, a00, a01, a11, albedo, emissive, matParams); // cap 0 (-Z)
    pushQuad(out, b00, b10, b11, b01, albedo, emissive, matParams); // cap 1 (+Z)
    pushQuad(out, b10, a10, a11, b11, albedo, emissive, matParams); // +X
    pushQuad(out, a00, b00, b01, a01, albedo, emissive, matParams); // -X
    pushQuad(out, b01, b11, a11, a01, albedo, emissive, matParams); // +Y
    pushQuad(out, a00, a10, b10, b00, albedo, emissive, matParams); // -Y
  }

  // Cylinder/frustum tube along arbitrary axis with end caps (used for engines, struts, nacelles).
  static void pushCylinder(std::vector<SolidVertex> &out, V3 p0, V3 p1, float r0, float r1,
                           int segs, V3 albedo, V3 emissive, V3 matParams,
                           bool cap0 = true, bool cap1 = true,
                           V3 cap1Emissive = {0, 0, 0}, float cap1Tag = -1.f) {
    const V3 axis = unit(p1 - p0);
    const V3 ref = std::abs(axis.y) < 0.92f ? V3{0, 1, 0} : V3{1, 0, 0};
    const V3 u = unit(cross(ref, axis));
    const V3 v = cross(axis, u);

    for (int i = 0; i < segs; ++i) {
      const float a0 = (2.f * ScoutRigLayout::kPi * float(i)) / float(segs);
      const float a1 = (2.f * ScoutRigLayout::kPi * float(i + 1)) / float(segs);
      const V3 d0 = u * std::cos(a0) + v * std::sin(a0);
      const V3 d1 = u * std::cos(a1) + v * std::sin(a1);
      const V3 v00 = p0 + d0 * r0;
      const V3 v10 = p0 + d1 * r0;
      const V3 v11 = p1 + d1 * r1;
      const V3 v01 = p1 + d0 * r1;
      pushQuad(out, v00, v10, v11, v01, albedo, emissive, matParams);
      if (cap0 && r0 > 1e-4f)
        pushTri(out, p0, v10, v00, albedo, emissive, matParams);
      if (cap1 && r1 > 1e-4f) {
        V3 cMat = matParams;
        if (cap1Tag >= 0.f)
          cMat.z = cap1Tag;
        const V3 cEm = cap1Tag >= 0.f ? cap1Emissive : emissive;
        pushTri(out, p1, v01, v11, albedo, cEm, cMat);
      }
    }
  }

  // Build ~180 m procedural orbital carrier mothership mesh centered at origin,
  // with illuminated warm-amber ventral launch bay aligned to bayOffset.
  void buildMothershipMesh(const planet::Axis &bayOffset) {
    std::vector<SolidVertex> v;
    v.reserve(6000);

    // Palette
    const V3 bone{0.80f, 0.78f, 0.72f};
    const V3 slate{0.23f, 0.32f, 0.42f};
    const V3 darkSteel{0.13f, 0.15f, 0.19f};
    const V3 ochre{0.85f, 0.52f, 0.16f};
    const V3 noEmit{0.f, 0.f, 0.f};
    const V3 bayGlow{2.8f, 1.55f, 0.42f};
    const V3 bridgeGlow{0.85f, 2.10f, 2.60f};
    const V3 driveCyan{1.20f, 4.40f, 6.80f};
    const V3 strobeRed{6.2f, 0.65f, 0.35f};
    const V3 strobeOchre{5.4f, 2.80f, 0.45f};

    const V3 matBone{0.42f, 0.18f, 0.f};
    const V3 matSlate{0.36f, 0.45f, 0.f};
    const V3 matDark{0.30f, 0.75f, 0.f};
    const V3 matOchre{0.40f, 0.25f, 0.f};
    const V3 matStrobe{0.20f, 0.10f, 1.f};

    const V3 bay{float(bayOffset.x), float(bayOffset.y), float(bayOffset.z)};
    const float bayRoofY = bay.y + 6.0f;

    // 1. Armored main hull spine (~180 m: z from -92 nose to +88 stern)
    // Forward tapered command prow (-92 .. -46)
    pushTaperedBox(v, {0, 1.5f, -92.f}, {5.5f, 3.2f, 0.f}, {0, 2.0f, -46.f}, {15.5f, 9.5f, 0.f},
                   {1, 0, 0}, {0, 1, 0}, bone, noEmit, matBone);
    // Forward prow ventral armored chin
    pushTaperedBox(v, {0, -2.5f, -86.f}, {4.0f, 2.2f, 0.f}, {0, -7.5f, -38.f}, {11.5f, 5.2f, 0.f},
                   {1, 0, 0}, {0, 1, 0}, slate, noEmit, matSlate);
    // Prow sensor needles
    pushCylinder(v, {-2.6f, 1.2f, -92.f}, {-2.6f, 1.2f, -102.f}, 0.55f, 0.18f, 8, darkSteel,
                 noEmit, matDark);
    pushCylinder(v, {2.6f, 1.2f, -92.f}, {2.6f, 1.2f, -102.f}, 0.55f, 0.18f, 8, darkSteel, noEmit,
                 matDark);

    // Mid-ship upper spine above the ventral launch bay (-46 .. +34)
    const float midBottomY = std::max(bayRoofY + 0.5f, -11.5f);
    const float midTopY = 13.5f;
    const float midCenterY = 0.5f * (midBottomY + midTopY);
    const float midHalfY = 0.5f * (midTopY - midBottomY);
    pushBox(v, {0, midCenterY, -6.f}, {16.5f, midHalfY, 40.f}, bone, noEmit, matBone);
    // Mid-ship slate-blue armor ribs & ochre expedition stripes
    for (int i = -3; i <= 3; ++i) {
      const float rz = -6.f + float(i) * 11.f;
      pushBox(v, {0, midTopY + 0.8f, rz}, {14.5f, 1.1f, 2.6f}, slate, noEmit, matSlate);
      if (i == -2 || i == 2) {
        pushBox(v, {-16.8f, midCenterY, rz}, {0.45f, midHalfY * 0.65f, 4.2f}, ochre, noEmit,
                matOchre);
        pushBox(v, {16.8f, midCenterY, rz}, {0.45f, midHalfY * 0.65f, 4.2f}, ochre, noEmit,
                matOchre);
      }
    }

    // Aft reactor deck & engine housing (+34 .. +84)
    pushTaperedBox(v, {0, 1.5f, 34.f}, {16.5f, 12.0f, 0.f}, {0, 1.0f, 82.f}, {18.5f, 10.5f, 0.f},
                   {1, 0, 0}, {0, 1, 0}, slate, noEmit, matSlate);
    pushBox(v, {0, 11.5f, 56.f}, {11.0f, 3.2f, 20.f}, bone, noEmit, matBone);

    // 2. Dorsal Command Bridge Tower (-42 .. -14)
    pushTaperedBox(v, {0, 13.0f, -40.f}, {6.8f, 3.0f, 0.f}, {0, 18.5f, -18.f}, {9.5f, 5.2f, 0.f},
                   {1, 0, 0}, {0, 1, 0}, bone, noEmit, matBone);
    pushBox(v, {0, 21.8f, -28.f}, {7.8f, 2.6f, 8.5f}, slate, noEmit, matSlate);
    // Bridge viewport glow strip
    pushBox(v, {0, 22.0f, -36.7f}, {6.4f, 0.85f, 0.35f}, bone, bridgeGlow, matBone);
    // Comms mast
    pushCylinder(v, {0, 24.4f, -24.f}, {0, 36.5f, -21.f}, 0.9f, 0.25f, 8, darkSteel, noEmit,
                 matDark);
    pushBox(v, {0, 36.8f, -21.f}, {0.8f, 0.8f, 0.8f}, ochre, strobeRed, matStrobe);

    // 3. Illuminated Ventral Launch Bay Cavity (aligned directly to bayOffset!)
    // Bay ceiling plate (sits bayRoofY = bay.y + 6.0 m)
    pushBox(v, {bay.x, bayRoofY + 0.6f, bay.z}, {14.5f, 0.8f, 19.5f}, darkSteel, noEmit, matDark);
    // Warm-amber interior bay ceiling light strips
    pushBox(v, {bay.x - 6.8f, bayRoofY - 0.15f, bay.z}, {1.1f, 0.25f, 15.5f}, ochre, bayGlow,
            matOchre);
    pushBox(v, {bay.x + 6.8f, bayRoofY - 0.15f, bay.z}, {1.1f, 0.25f, 15.5f}, ochre, bayGlow,
            matOchre);
    pushBox(v, {bay.x, bayRoofY - 0.15f, bay.z - 12.5f}, {9.0f, 0.25f, 1.0f}, ochre, bayGlow,
            matOchre);
    pushBox(v, {bay.x, bayRoofY - 0.15f, bay.z + 12.5f}, {9.0f, 0.25f, 1.0f}, ochre, bayGlow,
            matOchre);

    // Port & Starboard armored bay gantry walls flanking bay.x ± 13.5 m
    for (float side : {-1.f, 1.f}) {
      pushBox(v, {bay.x + side * 14.5f, bay.y + 1.5f, bay.z}, {2.4f, 5.2f, 20.5f}, slate, noEmit,
              matSlate);
      // Ochre guide rail + glowing approach edge strip along bay lip
      pushBox(v, {bay.x + side * 12.0f, bay.y - 2.4f, bay.z}, {0.55f, 0.55f, 18.5f}, ochre,
              bayGlow * 0.7f, matOchre);
      // Corner bay navigation strobes
      pushBox(v, {bay.x + side * 14.6f, bay.y - 3.6f, bay.z - 19.2f}, {0.65f, 0.65f, 0.65f}, ochre,
              strobeOchre, matStrobe);
      pushBox(v, {bay.x + side * 14.6f, bay.y - 3.6f, bay.z + 19.2f}, {0.65f, 0.65f, 0.65f}, ochre,
              strobeOchre, matStrobe);
    }
    // Fore & Aft bay bulkheads framing bay.z ± 19.5 m
    pushBox(v, {bay.x, bay.y + 1.5f, bay.z - 20.5f}, {14.5f, 5.0f, 2.0f}, bone, noEmit, matBone);
    pushBox(v, {bay.x, bay.y + 1.5f, bay.z + 20.5f}, {14.5f, 5.0f, 2.0f}, bone, noEmit, matBone);
    // Overhead magnetic docking cradle arms reaching down to bay.y + 2.2 m
    for (float zc : {-3.4f, 3.4f}) {
      pushBox(v, {bay.x, bayRoofY - 1.9f, bay.z + zc}, {2.4f, 1.9f, 0.85f}, darkSteel, noEmit,
              matDark);
      pushBox(v, {bay.x, bay.y + 2.15f, bay.z + zc}, {2.8f, 0.35f, 0.95f}, ochre, bayGlow * 0.45f,
              matOchre);
    }

    // 4. Twin Outrigger Sensor / Radiator Booms (port & starboard ±46 m span)
    for (float side : {-1.f, 1.f}) {
      // Main lateral structural boom trusses
      pushBox(v, {side * 28.5f, 3.5f, 4.f}, {14.5f, 2.2f, 4.5f}, slate, noEmit, matSlate);
      pushBox(v, {side * 28.5f, 3.5f, 26.f}, {14.5f, 1.8f, 3.2f}, darkSteel, noEmit, matDark);

      // Outrigger armored survey pod (length 68 m at x = ±44 m)
      pushTaperedBox(v, {side * 44.f, 3.5f, -24.f}, {3.2f, 3.0f, 0.f}, {side * 44.f, 3.5f, 14.f},
                     {5.2f, 4.6f, 0.f}, {1, 0, 0}, {0, 1, 0}, bone, noEmit, matBone);
      pushBox(v, {side * 44.f, 3.5f, 28.f}, {4.8f, 4.2f, 15.f}, slate, noEmit, matSlate);
      // Warm ochre survey stripe along outrigger
      pushBox(v, {side * 49.0f, 3.5f, 12.f}, {0.45f, 1.6f, 22.f}, ochre, noEmit, matOchre);

      // Thin thermal radiator / solar array fins projecting above & below outrigger
      pushBox(v, {side * 44.f, 15.5f, 18.f}, {0.35f, 8.5f, 19.f}, darkSteel, noEmit, matDark);
      pushBox(v, {side * 44.f, -8.5f, 18.f}, {0.35f, 8.5f, 19.f}, darkSteel, noEmit, matDark);

      // Outrigger tip navigation strobes
      const V3 tipGlow = side < 0.f ? strobeRed : V3{0.45f, 5.2f, 1.4f};
      pushBox(v, {side * 44.f, 3.5f, -25.2f}, {0.9f, 0.9f, 0.9f}, bone, tipGlow, matStrobe);
      pushBox(v, {side * 44.f, 24.3f, 18.f}, {0.75f, 0.75f, 0.75f}, ochre, strobeOchre, matStrobe);
    }

    // 5. Four Main Glowing Cyan Orbital Drives at Stern (+Z = +82 .. +91 m)
    constexpr std::array<V3, 4> kDrivePos{{
        {-10.5f, 5.2f, 82.f},
        {10.5f, 5.2f, 82.f},
        {-10.5f, -4.8f, 82.f},
        {10.5f, -4.8f, 82.f},
    }};
    for (const V3 &dp : kDrivePos) {
      pushCylinder(v, dp, dp + V3{0, 0, 8.5f}, 4.3f, 5.2f, 16, darkSteel, noEmit, matDark, false,
                   true, driveCyan, 4.f);
    }
    // Secondary outrigger station-keeping drives
    for (float side : {-1.f, 1.f}) {
      pushCylinder(v, {side * 44.f, 3.5f, 43.f}, {side * 44.f, 3.5f, 48.f}, 2.4f, 2.8f, 12,
                   darkSteel, noEmit, matDark, false, true, driveCyan * 0.75f, 4.f);
    }

    // Prow forward strobe
    pushBox(v, {0, 4.8f, -90.5f}, {0.8f, 0.8f, 0.8f}, ochre, strobeOchre, matStrobe);

    mothershipVertCount_ = GLsizei(v.size());
    glBindBuffer(GL_ARRAY_BUFFER, mothershipVbo_);
    glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(v.size() * sizeof(SolidVertex)), v.data(),
                 GL_STATIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    builtBayOffset_ = bayOffset;
    mothershipBuilt_ = true;
  }

  void buildConeMesh() {
    constexpr int kSegs = 24;
    constexpr int kRings = 12;
    std::vector<PlumeVertex> verts;
    verts.reserve(std::size_t(kSegs * kRings * 6));

    for (int r = 0; r < kRings; ++r) {
      const float v0 = float(r) / float(kRings);
      const float v1 = float(r + 1) / float(kRings);
      for (int s = 0; s < kSegs; ++s) {
        const float u0 = float(s) / float(kSegs);
        const float u1 = float(s + 1) / float(kSegs);
        const float a0 = u0 * 2.f * ScoutRigLayout::kPi;
        const float a1 = u1 * 2.f * ScoutRigLayout::kPi;
        const V3 n0{std::cos(a0), std::sin(a0), 0.f};
        const V3 n1{std::cos(a1), std::sin(a1), 0.f};

        const PlumeVertex p00{{n0.x, n0.y, v0}, n0, u0, v0};
        const PlumeVertex p10{{n1.x, n1.y, v0}, n1, u1, v0};
        const PlumeVertex p11{{n1.x, n1.y, v1}, n1, u1, v1};
        const PlumeVertex p01{{n0.x, n0.y, v1}, n0, u0, v1};
        verts.push_back(p00);
        verts.push_back(p10);
        verts.push_back(p11);
        verts.push_back(p00);
        verts.push_back(p11);
        verts.push_back(p01);
      }
    }

    coneVertCount_ = GLsizei(verts.size());
    glBindBuffer(GL_ARRAY_BUFFER, coneVbo_);
    glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(verts.size() * sizeof(PlumeVertex)), verts.data(),
                 GL_STATIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
  }

  // Sculpted reentry bow-shock paraboloid shell wrapping around nose & leading wings.
  void buildBowShockMesh() {
    constexpr int kSegs = 36;
    constexpr int kRings = 24;
    std::vector<PlumeVertex> verts;
    verts.reserve(std::size_t(kSegs * kRings * 6));

    auto evalPoint = [](float u, float v) -> PlumeVertex {
      const float a = u * 2.f * ScoutRigLayout::kPi;
      const float ca = std::cos(a);
      const float sa = std::sin(a);
      // Parabolic envelope starting ahead of nose (z = -1) sweeping aft to z = +1.
      const float radial = std::sqrt(std::max(0.f, v));
      // Wider horizontally across wingspan than vertically.
      const float rx = radial * (1.0f + 0.35f * v);
      const float ry = radial * (0.48f + 0.22f * v);
      const float px = ca * rx;
      const float py = sa * ry;
      const float pz = -1.0f + 2.0f * v;
      // Approximate outward normal of the paraboloid.
      const V3 n = unit({ca / std::max(rx, 0.15f), sa / std::max(ry, 0.15f), -0.65f * (1.f - v)});
      return {{px, py, pz}, n, u, v};
    };

    for (int r = 0; r < kRings; ++r) {
      const float v0 = float(r) / float(kRings);
      const float v1 = float(r + 1) / float(kRings);
      for (int s = 0; s < kSegs; ++s) {
        const float u0 = float(s) / float(kSegs);
        const float u1 = float(s + 1) / float(kSegs);
        const PlumeVertex p00 = evalPoint(u0, v0);
        const PlumeVertex p10 = evalPoint(u1, v0);
        const PlumeVertex p11 = evalPoint(u1, v1);
        const PlumeVertex p01 = evalPoint(u0, v1);
        verts.push_back(p00);
        verts.push_back(p10);
        verts.push_back(p11);
        verts.push_back(p00);
        verts.push_back(p11);
        verts.push_back(p01);
      }
    }

    bowShockVertCount_ = GLsizei(verts.size());
    glBindBuffer(GL_ARRAY_BUFFER, bowShockVbo_);
    glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(verts.size() * sizeof(PlumeVertex)), verts.data(),
                 GL_STATIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
  }

  void buildSphereMesh() {
    constexpr int kLat = 28;
    constexpr int kLon = 56;
    std::vector<PlumeVertex> verts;
    verts.reserve(std::size_t(kLat * kLon * 6));

    auto eval = [](float u, float v) -> PlumeVertex {
      const float phi = u * 2.f * ScoutRigLayout::kPi;
      const float theta = v * ScoutRigLayout::kPi;
      const float st = std::sin(theta);
      const V3 p{st * std::cos(phi), std::cos(theta), st * std::sin(phi)};
      return {p, p, u, v};
    };

    for (int j = 0; j < kLat; ++j) {
      const float v0 = float(j) / float(kLat);
      const float v1 = float(j + 1) / float(kLat);
      for (int i = 0; i < kLon; ++i) {
        const float u0 = float(i) / float(kLon);
        const float u1 = float(i + 1) / float(kLon);
        const PlumeVertex p00 = eval(u0, v0);
        const PlumeVertex p10 = eval(u1, v0);
        const PlumeVertex p11 = eval(u1, v1);
        const PlumeVertex p01 = eval(u0, v1);
        verts.push_back(p00);
        verts.push_back(p10);
        verts.push_back(p11);
        verts.push_back(p00);
        verts.push_back(p11);
        verts.push_back(p01);
      }
    }

    sphereVertCount_ = GLsizei(verts.size());
    glBindBuffer(GL_ARRAY_BUFFER, sphereVbo_);
    glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(verts.size() * sizeof(PlumeVertex)), verts.data(),
                 GL_STATIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
  }

  static void setupSolidVao(GLuint vao, GLuint vbo) {
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(SolidVertex),
                          reinterpret_cast<const void *>(offsetof(SolidVertex, pos)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(SolidVertex),
                          reinterpret_cast<const void *>(offsetof(SolidVertex, normal)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, sizeof(SolidVertex),
                          reinterpret_cast<const void *>(offsetof(SolidVertex, albedo)));
    glEnableVertexAttribArray(3);
    glVertexAttribPointer(3, 3, GL_FLOAT, GL_FALSE, sizeof(SolidVertex),
                          reinterpret_cast<const void *>(offsetof(SolidVertex, emissive)));
    glEnableVertexAttribArray(4);
    glVertexAttribPointer(4, 3, GL_FLOAT, GL_FALSE, sizeof(SolidVertex),
                          reinterpret_cast<const void *>(offsetof(SolidVertex, matParams)));
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
  }

  static void setupPlumeVao(GLuint vao, GLuint vbo) {
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(PlumeVertex),
                          reinterpret_cast<const void *>(offsetof(PlumeVertex, pos)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(PlumeVertex),
                          reinterpret_cast<const void *>(offsetof(PlumeVertex, normal)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, sizeof(PlumeVertex),
                          reinterpret_cast<const void *>(offsetof(PlumeVertex, u)));
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
  }

  void ensureInitialized() {
    if (initialized_)
      return;

    // 1. Hard-surface PBR-inspired lit shader (mothership + placeholder scout hull)
    static constexpr char kSolidVert[] = R"GLSL(#version 460 core
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec3 inAlbedo;
layout(location = 3) in vec3 inEmissive;
layout(location = 4) in vec3 inMat;

uniform mat4 uProjection;
uniform vec3 uCamRight, uCamUp, uCamForward;
uniform vec3 uOriginRel;
uniform vec3 uBasisRight, uBasisUp, uBasisBack;

out vec3 vRel;
out vec3 vNormal;
out vec3 vLocalPos;
out vec3 vAlbedo;
out vec3 vEmissive;
out vec3 vMat;

void main() {
  vec3 worldOffset = uBasisRight * inPos.x + uBasisUp * inPos.y + uBasisBack * inPos.z;
  vec3 rel = uOriginRel + worldOffset;
  vRel = rel;
  vNormal = normalize(uBasisRight * inNormal.x + uBasisUp * inNormal.y + uBasisBack * inNormal.z);
  vLocalPos = inPos;
  vAlbedo = inAlbedo;
  vEmissive = inEmissive;
  vMat = inMat;
  vec3 viewPos = vec3(dot(rel, uCamRight), dot(rel, uCamUp), -dot(rel, uCamForward));
  gl_Position = uProjection * vec4(viewPos, 1.0);
}
)GLSL";

    static constexpr char kSolidFrag[] = R"GLSL(#version 460 core
in vec3 vRel;
in vec3 vNormal;
in vec3 vLocalPos;
in vec3 vAlbedo;
in vec3 vEmissive;
in vec3 vMat;

uniform vec3 uSunDir;
uniform vec3 uPlanetUp;
uniform float uTime;
uniform float uStrobeGain;
uniform float uCanopyTint;
uniform float uHullTemp;
uniform float uEngineGlow;
uniform float uPanelScale;

layout(location=0) out vec4 outColor;
layout(location=2) out vec4 materialAlbedo;

void main() {
  materialAlbedo=vec4(0);
  vec3 N = normalize(vNormal);
  if (!gl_FrontFacing) N = -N;
  vec3 V = normalize(-vRel);
  vec3 L = normalize(uSunDir);
  vec3 H = normalize(L + V);

  float rough = clamp(vMat.x, 0.06, 0.96);
  float metal = clamp(vMat.y, 0.0, 1.0);
  int tag = int(vMat.z + 0.5);

  // Subtle hard-surface armor panel seams (object-space, zero swimming).
  vec3 pGrid = abs(fract(vLocalPos * uPanelScale + 0.5) - 0.5);
  float seam = 1.0 - 0.16 * (1.0 - smoothstep(0.012, 0.045, min(min(pGrid.x, pGrid.y), pGrid.z)));

  vec3 albedo = vAlbedo * seam;
  vec3 emissive = vEmissive;

  if (tag == 1) {
    // Navigation strobe / beacon.
    emissive *= uStrobeGain;
  } else if (tag == 2) {
    // Tinted cockpit canopy glass (reflective sapphire-gold).
    float fres = pow(1.0 - max(dot(N, V), 0.0), 4.0);
    albedo = mix(vec3(0.04, 0.08, 0.14), vec3(0.015, 0.02, 0.03), uCanopyTint);
    rough = 0.07;
    metal = 0.65;
    emissive += mix(vec3(0.18, 0.34, 0.52), vec3(0.55, 0.36, 0.12), uCanopyTint) * fres * 0.65;
  } else if (tag == 3) {
    // Leading-edge thermal shield glow under atmospheric reentry load.
    float heat = clamp(uHullTemp, 0.0, 1.5);
    vec3 heatCol = mix(vec3(1.8, 0.32, 0.05), vec3(4.2, 2.3, 0.85), clamp(heat, 0.0, 1.0));
    emissive += heatCol * (heat * heat * 1.35);
  } else if (tag == 4) {
    // Main engine throat / orbital drive core.
    emissive *= uEngineGlow;
  }

  float NdotL = max(dot(N, L), 0.0);
  float NdotV = max(dot(N, V), 0.001);
  float NdotH = max(dot(N, H), 0.0);

  vec3 F0 = mix(vec3(0.04), albedo, metal);
  vec3 F = F0 + (1.0 - F0) * pow(1.0 - max(dot(H, V), 0.0), 5.0);
  float a2 = rough * rough * rough * rough;
  float denom = NdotH * NdotH * (a2 - 1.0) + 1.0;
  float D = a2 / max(3.14159265 * denom * denom, 1e-5);
  float specScale = 0.25 / max(NdotL + NdotV, 0.25);

  vec3 sunRad = vec3(3.2, 3.05, 2.85);
  vec3 kD = (1.0 - F) * (1.0 - metal);
  vec3 direct = (kD * albedo / 3.14159265 + F * D * specScale) * sunRad * NdotL;

  // Hemisphere ambient: cool zenith/space + warm planet-albedo earthshine from below.
  float upDot = dot(N, normalize(uPlanetUp));
  vec3 skyFill = vec3(0.10, 0.16, 0.24) * max(0.0, upDot * 0.5 + 0.5);
  vec3 planetBounce = vec3(0.16, 0.20, 0.22) * max(0.0, -upDot * 0.5 + 0.5);
  vec3 ambient = albedo * (skyFill + planetBounce) * (1.0 - 0.5 * metal) +
                 F0 * (skyFill * 1.4 + planetBounce * 0.9);

  vec3 color = direct + ambient + emissive;
  outColor = vec4(max(color, vec3(0.0)), 1.0);
}
)GLSL";

    // 2. Volumetric additive engine plume / VTOL / RCS shader
    static constexpr char kPlumeVert[] = R"GLSL(#version 460 core
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;

uniform mat4 uProjection;
uniform vec3 uCamRight, uCamUp, uCamForward;
uniform vec3 uNozzleRel;
uniform vec3 uAxisU, uAxisV, uAxisExhaust;
uniform float uRadiusBase;
uniform float uLength;
uniform float uExpand;
uniform float uTime;

out vec3 vRel;
out vec3 vNormal;
out vec2 vUV;

void main() {
  float t = inUV.y;
  // Bell profile: expands wide in vacuum (uExpand > 1), pinches collimated in atmosphere.
  float profile = mix(1.0, uExpand, pow(t, 0.72)) * (1.0 - 0.68 * t * t);
  float flicker = 1.0 + 0.045 * sin(uTime * 52.0 - t * 14.0 + inUV.x * 6.28318);
  float r = uRadiusBase * max(profile, 0.08) * flicker;
  float z = t * uLength;

  vec3 localOff = uAxisU * (inPos.x * r) + uAxisV * (inPos.y * r) + uAxisExhaust * z;
  vec3 rel = uNozzleRel + localOff;
  vRel = rel;
  vNormal = normalize(uAxisU * inNormal.x + uAxisV * inNormal.y);
  vUV = inUV;

  vec3 viewPos = vec3(dot(rel, uCamRight), dot(rel, uCamUp), -dot(rel, uCamForward));
  gl_Position = uProjection * vec4(viewPos, 1.0);
}
)GLSL";

    static constexpr char kPlumeFrag[] = R"GLSL(#version 460 core
in vec3 vRel;
in vec3 vNormal;
in vec2 vUV;

layout(binding = 0) uniform sampler2D uSceneDepth;
uniform int uUseSceneDepth;
uniform int uReversedZ;
uniform float uTime;
uniform float uAirDensity;
uniform float uThrottle;
uniform float uBoost;
uniform vec3 uCoreColor;
uniform vec3 uOuterColor;
uniform float uMachDiamonds;

out vec4 outColor;

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

float vnoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
             mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x), f.y);
}

void main() {
  if (uUseSceneDepth != 0) {
    float sceneZ = texelFetch(uSceneDepth, ivec2(gl_FragCoord.xy), 0).r;
    if (uReversedZ != 0) {
      if (sceneZ > 0.0 && gl_FragCoord.z < sceneZ) discard;
    } else {
      if (gl_FragCoord.z > sceneZ) discard;
    }
  }

  float t = vUV.y;
  vec3 V = normalize(-vRel);
  vec3 N = normalize(vNormal);
  float facing = pow(abs(dot(N, V)), 0.75);

  // Turbulent exhaust streaks flowing away from nozzle.
  float n1 = vnoise(vec2(vUV.x * 8.0, t * 6.5 - uTime * 22.0));
  float n2 = vnoise(vec2(vUV.x * 16.0 + 3.1, t * 13.0 - uTime * 38.0));
  float turb = 0.70 + 0.30 * (0.65 * n1 + 0.35 * n2);

  // Mach-diamond standing shock rings in dense atmosphere.
  float shockWave = pow(0.5 + 0.5 * cos(t * 24.0 - uTime * 14.0), 4.0);
  float diamonds = uMachDiamonds * uAirDensity * shockWave * exp(-t * 2.1);

  float lengthFade = smoothstep(0.0, 0.06, t) * pow(1.0 - t, 1.45);
  float hotCore = exp(-t * 4.2) * (0.65 + 0.35 * facing);
  vec3 col = mix(uOuterColor, uCoreColor, clamp(hotCore + diamonds * 0.85, 0.0, 1.0));
  col += vec3(3.8, 3.2, 2.2) * diamonds * (0.7 + 0.6 * uBoost);

  float intensity = uThrottle * (0.55 + 0.75 * uBoost) * lengthFade * (0.35 + 0.85 * facing) * turb;
  // Low alpha marks transient VFX for TAA so fast plumes never smear.
  outColor = vec4(col * intensity, clamp(intensity * 0.12, 0.0, 0.25));
}
)GLSL";

    // 3. Atmospheric Reentry Plasma Bow-Shock Shell shader
    static constexpr char kReentryVert[] = R"GLSL(#version 460 core
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;

uniform mat4 uProjection;
uniform vec3 uCamRight, uCamUp, uCamForward;
uniform vec3 uOriginRel;
uniform vec3 uFlowRight, uFlowUp, uFlowBack;
uniform vec3 uShellScale;
uniform float uTime;

out vec3 vRel;
out vec3 vNormal;
out vec2 vUV;

void main() {
  float ripple = 1.0 + 0.03 * sin(uTime * 36.0 - inUV.y * 16.0 + inUV.x * 12.566);
  vec3 scaled = vec3(inPos.x * uShellScale.x * ripple, inPos.y * uShellScale.y * ripple,
                     inPos.z * uShellScale.z);
  vec3 worldOff = uFlowRight * scaled.x + uFlowUp * scaled.y + uFlowBack * scaled.z;
  vec3 rel = uOriginRel + worldOff;
  vRel = rel;
  vNormal = normalize(uFlowRight * inNormal.x + uFlowUp * inNormal.y + uFlowBack * inNormal.z);
  vUV = inUV;

  vec3 viewPos = vec3(dot(rel, uCamRight), dot(rel, uCamUp), -dot(rel, uCamForward));
  gl_Position = uProjection * vec4(viewPos, 1.0);
}
)GLSL";

    static constexpr char kReentryFrag[] = R"GLSL(#version 460 core
in vec3 vRel;
in vec3 vNormal;
in vec2 vUV;

layout(binding = 0) uniform sampler2D uSceneDepth;
uniform int uUseSceneDepth;
uniform int uReversedZ;
uniform float uTime;
uniform float uHeat;

out vec4 outColor;

float hash21(vec2 p) {
  p = fract(p * vec2(217.43, 512.19));
  p += dot(p, p + 31.7);
  return fract(p.x * p.y);
}

float vnoise(vec2 p) {
  vec2 i = floor(p);
  vec2 f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
             mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x), f.y);
}

void main() {
  if (uUseSceneDepth != 0) {
    float sceneZ = texelFetch(uSceneDepth, ivec2(gl_FragCoord.xy), 0).r;
    if (uReversedZ != 0) {
      if (sceneZ > 0.0 && gl_FragCoord.z < sceneZ) discard;
    } else {
      if (gl_FragCoord.z > sceneZ) discard;
    }
  }

  float t = vUV.y;
  vec3 N = normalize(vNormal);
  vec3 V = normalize(-vRel);
  float rim = pow(1.0 - abs(dot(N, V)), 1.65);

  // Fast ionized plasma filaments whipping aft along the shock envelope.
  float s1 = vnoise(vec2(vUV.x * 14.0, t * 7.5 - uTime * 26.0));
  float s2 = vnoise(vec2(vUV.x * 28.0 + 4.7, t * 16.0 - uTime * 44.0));
  float streaks = 0.55 + 0.75 * (0.65 * s1 + 0.35 * s2);

  // Color gradient: incandescent white-amber stagnation -> fiery orange -> ionized magenta wake.
  vec3 whiteAmber = vec3(4.8, 3.7, 2.2);
  vec3 fieryOrange = vec3(3.4, 0.92, 0.16);
  vec3 ionizedMagenta = vec3(1.85, 0.18, 0.68);
  vec3 col = t < 0.38
      ? mix(whiteAmber, fieryOrange, smoothstep(0.0, 0.38, t))
      : mix(fieryOrange, ionizedMagenta, smoothstep(0.38, 0.92, t));

  float noseHot = exp(-t * 3.8);
  float tailFade = pow(max(0.0, 1.0 - t), 1.35);
  float shell = (0.32 * noseHot + 0.85 * rim) * tailFade * streaks;
  float alpha = clamp(uHeat * shell, 0.0, 1.5);
  outColor = vec4(col * alpha * (0.75 + 0.55 * uHeat), clamp(alpha * 0.14, 0.0, 0.25));
}
)GLSL";

    // 4. Wingtip Contrail / Condensation Ribbon shader
    static constexpr char kRibbonVert[] = R"GLSL(#version 460 core
layout(location = 0) in vec3 inPosRel;
layout(location = 1) in vec3 inColor;
layout(location = 2) in float inAlpha;
layout(location = 3) in float inEdge;

uniform mat4 uProjection;
uniform vec3 uCamRight, uCamUp, uCamForward;

out vec3 vColor;
out float vAlpha;
out float vEdge;

void main() {
  vColor = inColor;
  vAlpha = inAlpha;
  vEdge = inEdge;
  vec3 viewPos = vec3(dot(inPosRel, uCamRight), dot(inPosRel, uCamUp), -dot(inPosRel, uCamForward));
  gl_Position = uProjection * vec4(viewPos, 1.0);
}
)GLSL";

    static constexpr char kRibbonFrag[] = R"GLSL(#version 460 core
in vec3 vColor;
in float vAlpha;
in float vEdge;

layout(binding = 0) uniform sampler2D uSceneDepth;
uniform int uUseSceneDepth;
uniform int uReversedZ;

out vec4 outColor;

void main() {
  if (uUseSceneDepth != 0) {
    float sceneZ = texelFetch(uSceneDepth, ivec2(gl_FragCoord.xy), 0).r;
    if (uReversedZ != 0) {
      if (sceneZ > 0.0 && gl_FragCoord.z < sceneZ) discard;
    } else {
      if (gl_FragCoord.z > sceneZ) discard;
    }
  }
  float crossProfile = exp(-vEdge * vEdge * 3.2);
  float a = clamp(vAlpha * crossProfile, 0.0, 0.85);
  if (a < 0.002) discard;
  outColor = vec4(vColor, a);
}
)GLSL";

    // 5. Expanding Holographic Survey Scan Wave Shell shader
    static constexpr char kScanVert[] = R"GLSL(#version 460 core
layout(location = 0) in vec3 inPos;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inUV;

uniform mat4 uProjection;
uniform vec3 uCamRight, uCamUp, uCamForward;
uniform vec3 uOriginRel;
uniform float uRadius;

out vec3 vRel;
out vec3 vNormal;
out vec3 vUnitPos;
out float vLinZ;

void main() {
  vec3 rel = uOriginRel + inPos * uRadius;
  vRel = rel;
  vNormal = inNormal;
  vUnitPos = inPos;
  vec3 viewPos = vec3(dot(rel, uCamRight), dot(rel, uCamUp), -dot(rel, uCamForward));
  vLinZ = max(-viewPos.z, 0.01);
  gl_Position = uProjection * vec4(viewPos, 1.0);
}
)GLSL";

    static constexpr char kScanFrag[] = R"GLSL(#version 460 core
in vec3 vRel;
in vec3 vNormal;
in vec3 vUnitPos;
in float vLinZ;

layout(binding = 0) uniform sampler2D uSceneDepth;
uniform int uUseSceneDepth;
uniform int uReversedZ;
uniform float uNearZ;
uniform float uTime;
uniform float uProgress; // 0..1 radius / maxRadius
uniform float uRadius;

out vec4 outColor;

void main() {
  float terrainRing = 0.0;
  if (uUseSceneDepth != 0) {
    float sceneZ = texelFetch(uSceneDepth, ivec2(gl_FragCoord.xy), 0).r;
    if (uReversedZ != 0) {
      if (sceneZ > 0.0) {
        if (gl_FragCoord.z < sceneZ) discard;
        float sceneLinZ = uNearZ / max(sceneZ, 1e-7);
        float dz = abs(sceneLinZ - vLinZ);
        float band = clamp(uRadius * 0.025, 4.0, 160.0);
        terrainRing = exp(-dz / band);
      }
    } else {
      if (gl_FragCoord.z > sceneZ) discard;
    }
  }

  vec3 N = normalize(vNormal);
  vec3 V = normalize(-vRel);
  float fresnel = pow(1.0 - abs(dot(N, V)), 2.2);

  // Spherical holographic grid + pulsing sweep bands.
  float lat = abs(fract(acos(clamp(vUnitPos.y, -1.0, 1.0)) * 9.0 / 3.14159265) - 0.5);
  float lon = abs(fract(atan(vUnitPos.z, vUnitPos.x) * 18.0 / 6.28318530) - 0.5);
  float grid = max(1.0 - smoothstep(0.015, 0.06, lat), 1.0 - smoothstep(0.015, 0.06, lon));
  float pulse = 0.65 + 0.35 * sin(vUnitPos.y * 28.0 - uTime * 11.0);

  vec3 cyan = vec3(0.20, 1.45, 1.95);
  vec3 ochre = vec3(2.20, 1.25, 0.28);
  vec3 baseCol = mix(cyan, ochre, 0.28 + 0.45 * terrainRing + 0.20 * uProgress);

  float fade = smoothstep(0.0, 0.05, uProgress) * pow(max(0.0, 1.0 - uProgress), 1.35);
  float glow = fade * (0.12 + 0.62 * fresnel + 0.32 * grid * pulse + 2.4 * terrainRing);
  outColor = vec4(baseCol * glow, clamp(glow * 0.12, 0.0, 0.25));
}
)GLSL";

    // 6. Long-range Orbital Mothership Glint / Beacon Flare billboard
    static constexpr char kBeaconVert[] = R"GLSL(#version 460 core
uniform mat4 uProjection;
uniform vec3 uCamRight, uCamUp, uCamForward;
uniform vec3 uOriginRel;
uniform float uHalfSize;

out vec2 vQuad;

void main() {
  const vec2 corners[6] = vec2[6](
    vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0),
    vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0)
  );
  vec2 c = corners[gl_VertexID];
  vQuad = c;
  vec3 rel = uOriginRel + (uCamRight * c.x + uCamUp * c.y) * uHalfSize;
  vec3 viewPos = vec3(dot(rel, uCamRight), dot(rel, uCamUp), -dot(rel, uCamForward));
  gl_Position = uProjection * vec4(viewPos, 1.0);
}
)GLSL";

    static constexpr char kBeaconFrag[] = R"GLSL(#version 460 core
in vec2 vQuad;
layout(binding = 0) uniform sampler2D uSceneDepth;
uniform int uUseSceneDepth;
uniform int uReversedZ;
uniform float uPulse;
uniform float uFade;

out vec4 outColor;

void main() {
  if (uUseSceneDepth != 0) {
    float sceneZ = texelFetch(uSceneDepth, ivec2(gl_FragCoord.xy), 0).r;
    if (uReversedZ != 0) {
      if (sceneZ > 0.0 && gl_FragCoord.z < sceneZ) discard;
    } else {
      if (gl_FragCoord.z > sceneZ) discard;
    }
  }
  float r = length(vQuad);
  if (r > 1.0) discard;
  float core = exp(-r * r * 14.0);
  float crossStreak = exp(-abs(vQuad.y) * 18.0) * exp(-abs(vQuad.x) * 3.2) +
                      exp(-abs(vQuad.x) * 20.0) * exp(-abs(vQuad.y) * 4.5);
  vec3 sunGlint = vec3(2.8, 2.7, 2.4) * (core + 0.45 * crossStreak);
  vec3 navBeacon = vec3(3.6, 1.4, 0.35) * core * uPulse;
  vec3 col = (sunGlint + navBeacon) * uFade;
  outColor = vec4(col, 0.12);
}
)GLSL";

    solidProg_ = linkProgram(kSolidVert, kSolidFrag);
    plumeProg_ = linkProgram(kPlumeVert, kPlumeFrag);
    reentryProg_ = linkProgram(kReentryVert, kReentryFrag);
    ribbonProg_ = linkProgram(kRibbonVert, kRibbonFrag);
    scanProg_ = linkProgram(kScanVert, kScanFrag);
    beaconProg_ = linkProgram(kBeaconVert, kBeaconFrag);

    glGenVertexArrays(1, &mothershipVao_);
    glGenBuffers(1, &mothershipVbo_);
    setupSolidVao(mothershipVao_, mothershipVbo_);

    glGenVertexArrays(1, &craftVao_);
    glGenBuffers(1, &craftVbo_);
    setupSolidVao(craftVao_, craftVbo_);

    glGenVertexArrays(1, &coneVao_);
    glGenBuffers(1, &coneVbo_);
    setupPlumeVao(coneVao_, coneVbo_);
    buildConeMesh();

    glGenVertexArrays(1, &bowShockVao_);
    glGenBuffers(1, &bowShockVbo_);
    setupPlumeVao(bowShockVao_, bowShockVbo_);
    buildBowShockMesh();

    glGenVertexArrays(1, &sphereVao_);
    glGenBuffers(1, &sphereVbo_);
    setupPlumeVao(sphereVao_, sphereVbo_);
    buildSphereMesh();

    glGenVertexArrays(1, &ribbonVao_);
    glGenBuffers(1, &ribbonVbo_);
    glBindVertexArray(ribbonVao_);
    glBindBuffer(GL_ARRAY_BUFFER, ribbonVbo_);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(RibbonVertex),
                          reinterpret_cast<const void *>(offsetof(RibbonVertex, posRel)));
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(RibbonVertex),
                          reinterpret_cast<const void *>(offsetof(RibbonVertex, color)));
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 1, GL_FLOAT, GL_FALSE, sizeof(RibbonVertex),
                          reinterpret_cast<const void *>(offsetof(RibbonVertex, alpha)));
    glEnableVertexAttribArray(3);
    glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, sizeof(RibbonVertex),
                          reinterpret_cast<const void *>(offsetof(RibbonVertex, edge)));
    glBindVertexArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    glGenVertexArrays(1, &dummyVao_);

    buildMothershipMesh(builtBayOffset_);
    initialized_ = true;
  }

  void bindTranslucentDepthState(bool reversedZ, GLuint sceneDepth) const {
    if (sceneDepth != 0) {
      glDisable(GL_DEPTH_TEST);
      glBindTextureUnit(0, sceneDepth);
    } else {
      glEnable(GL_DEPTH_TEST);
      glDepthFunc(reversedZ ? GL_GREATER : GL_LESS);
    }
    glDepthMask(GL_FALSE);
    glDisable(GL_CULL_FACE);
    glEnable(GL_BLEND);
  }

  void restoreDefaultState() const {
    glUseProgram(0);
    glBindVertexArray(0);
    glDisable(GL_BLEND);
    glDepthMask(GL_TRUE);
  }

  void drawPlumeCone(const V3 &nozzleRel, const V3 &exhaustDirWorld, float radiusBase,
                     float length, float expand, float airDensity, float throttle, float boost,
                     const V3 &coreCol, const V3 &outerCol, float machDiamonds, float timeSec,
                     GLuint sceneDepth, bool reversedZ) const {
    if (length <= 0.02f || throttle <= 0.005f)
      return;
    const V3 exhaust = unit(exhaustDirWorld);
    const V3 ref = std::abs(exhaust.y) < 0.92f ? V3{0, 1, 0} : V3{1, 0, 0};
    const V3 axisU = unit(cross(ref, exhaust));
    const V3 axisV = cross(exhaust, axisU);

    glUniform3f(glGetUniformLocation(plumeProg_, "uNozzleRel"), nozzleRel.x, nozzleRel.y,
                nozzleRel.z);
    glUniform3f(glGetUniformLocation(plumeProg_, "uAxisU"), axisU.x, axisU.y, axisU.z);
    glUniform3f(glGetUniformLocation(plumeProg_, "uAxisV"), axisV.x, axisV.y, axisV.z);
    glUniform3f(glGetUniformLocation(plumeProg_, "uAxisExhaust"), exhaust.x, exhaust.y, exhaust.z);
    glUniform1f(glGetUniformLocation(plumeProg_, "uRadiusBase"), radiusBase);
    glUniform1f(glGetUniformLocation(plumeProg_, "uLength"), length);
    glUniform1f(glGetUniformLocation(plumeProg_, "uExpand"), expand);
    glUniform1f(glGetUniformLocation(plumeProg_, "uTime"), timeSec);
    glUniform1f(glGetUniformLocation(plumeProg_, "uAirDensity"), airDensity);
    glUniform1f(glGetUniformLocation(plumeProg_, "uThrottle"), throttle);
    glUniform1f(glGetUniformLocation(plumeProg_, "uBoost"), boost);
    glUniform3f(glGetUniformLocation(plumeProg_, "uCoreColor"), coreCol.x, coreCol.y, coreCol.z);
    glUniform3f(glGetUniformLocation(plumeProg_, "uOuterColor"), outerCol.x, outerCol.y,
                outerCol.z);
    glUniform1f(glGetUniformLocation(plumeProg_, "uMachDiamonds"), machDiamonds);
    glUniform1i(glGetUniformLocation(plumeProg_, "uUseSceneDepth"), sceneDepth != 0 ? 1 : 0);
    glUniform1i(glGetUniformLocation(plumeProg_, "uReversedZ"), reversedZ ? 1 : 0);

    glDrawArrays(GL_TRIANGLES, 0, coneVertCount_);
  }

public:
  ScoutVfxRenderer() = default;
  ScoutVfxRenderer(const ScoutVfxRenderer &) = delete;
  ScoutVfxRenderer &operator=(const ScoutVfxRenderer &) = delete;

  ~ScoutVfxRenderer() { release(); }

  void release() {
    auto delProg = [](GLuint &p) {
      if (p) {
        glDeleteProgram(p);
        p = 0;
      }
    };
    auto delVao = [](GLuint &v) {
      if (v) {
        glDeleteVertexArrays(1, &v);
        v = 0;
      }
    };
    auto delBuf = [](GLuint &b) {
      if (b) {
        glDeleteBuffers(1, &b);
        b = 0;
      }
    };
    delProg(solidProg_);
    delProg(plumeProg_);
    delProg(reentryProg_);
    delProg(ribbonProg_);
    delProg(scanProg_);
    delProg(beaconProg_);
    delVao(mothershipVao_);
    delBuf(mothershipVbo_);
    delVao(craftVao_);
    delBuf(craftVbo_);
    delVao(coneVao_);
    delBuf(coneVbo_);
    delVao(bowShockVao_);
    delBuf(bowShockVbo_);
    delVao(sphereVao_);
    delBuf(sphereVbo_);
    delVao(ribbonVao_);
    delBuf(ribbonVbo_);
    delVao(dummyVao_);
    initialized_ = false;
    mothershipBuilt_ = false;
  }

  void clearTrails() {
    for (auto &t : trails_)
      t.clear();
    hasLastCraftPos_ = false;
  }

  // Update wingtip contrail ring buffers (also called automatically by renderTrailsAndScan).
  void updateTrails(const ScoutTelemetry &t, float dt) {
    if (dt <= 0.f || !std::isfinite(dt))
      return;
    const float clampedDt = std::min(dt, 0.2f);

    // Clear trails on teleport / reset (> 500 m single-frame jump).
    if (hasLastCraftPos_) {
      const planet::Axis delta = t.position - lastCraftPosD_;
      if (planet::inner(delta, delta) > 500.0 * 500.0)
        clearTrails();
    }
    lastCraftPosD_ = t.position;
    hasLastCraftPos_ = true;

    const float contrail = std::clamp(t.contrailIntensity, 0.f, 1.f);
    const float heat = std::clamp(t.reentryHeat, 0.f, 1.f);
    const float emitStrength = std::max(contrail, heat * 0.9f);

    for (int w = 0; w < 4; ++w) {
      auto &buf = trails_[std::size_t(w)];
      // Age existing samples and prune expired oldest samples.
      std::size_t expired = 0;
      for (std::size_t i = 0; i < buf.count; ++i) {
        auto &s = buf.atOldestMut(i);
        s.age += clampedDt;
        if (s.age >= s.maxAge && i == expired)
          ++expired;
      }
      if (expired > 0)
        buf.count = expired >= buf.count ? 0 : (buf.count - expired);

      if (emitStrength <= 0.02f || t.regime == FlightRegime::Docked ||
          t.regime == FlightRegime::Landed)
        continue;

      const planet::Axis tipWorldD =
          ScoutRigLayout::localToWorldD(t.position, t.orientation,
                                        ScoutRigLayout::sFoilWingtipLocal(w, t.sFoilDeploy));
      double stepSq = 999.0;
      if (buf.hasLastPos && buf.count > 0) {
        const planet::Axis d = tipWorldD - buf.lastPosD;
        stepSq = planet::inner(d, d);
      }
      const double minStep = heat > 0.15f ? 3.5 : 1.4;
      if (stepSq >= minStep * minStep) {
        TrailSample s{};
        s.posD = tipWorldD;
        s.age = 0.f;
        s.maxAge = heat > 0.15f ? 1.8f : 3.2f;
        s.intensity = emitStrength;
        s.heat = heat;
        s.halfWidth = heat > 0.15f ? 0.42f : (0.18f + 0.18f * contrail);
        buf.push(s);
      }
    }
  }

  // A. Procedural ~180 m orbital carrier / survey mothership with illuminated launch bay.
  void renderMothership(const planet::RenderFrame &frame, const MothershipState &ship,
                        GLuint sceneDepthForBeacon = 0) {
    ensureInitialized();

    const planet::Axis bayDelta = ship.bayLocalOffset - builtBayOffset_;
    if (!mothershipBuilt_ || planet::inner(bayDelta, bayDelta) > 1e-4)
      buildMothershipMesh(ship.bayLocalOffset);

    const planet::Axis relD = ship.position - frame.eyeD;
    const double dist = std::sqrt(planet::inner(relD, relD));
    const V3 originRel = relD.render();
    const Matrix proj = frameProjection(frame);

    const V3 bRight = ship.orientation.right().render();
    const V3 bUp = ship.orientation.up().render();
    const V3 bBack = (ship.orientation.forward() * -1.0).render();
    const V3 planetUp = planet::normalized(ship.position).render();

    const float pulse =
        ship.beaconPulse > 0.f
            ? ship.beaconPulse
            : (0.25f + 0.75f * std::pow(0.5f + 0.5f * std::sin(float(frame.time) * 4.2f), 6.f));

    // Opaque hull pass
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(frame.reversedZ ? GL_GREATER : GL_LESS);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);

    glUseProgram(solidProg_);
    setCameraUniforms(solidProg_, frame, proj);
    glUniform3f(glGetUniformLocation(solidProg_, "uOriginRel"), originRel.x, originRel.y,
                originRel.z);
    glUniform3f(glGetUniformLocation(solidProg_, "uBasisRight"), bRight.x, bRight.y, bRight.z);
    glUniform3f(glGetUniformLocation(solidProg_, "uBasisUp"), bUp.x, bUp.y, bUp.z);
    glUniform3f(glGetUniformLocation(solidProg_, "uBasisBack"), bBack.x, bBack.y, bBack.z);
    glUniform3f(glGetUniformLocation(solidProg_, "uSunDir"), frame.sun.x, frame.sun.y, frame.sun.z);
    glUniform3f(glGetUniformLocation(solidProg_, "uPlanetUp"), planetUp.x, planetUp.y, planetUp.z);
    glUniform1f(glGetUniformLocation(solidProg_, "uTime"), float(frame.time));
    glUniform1f(glGetUniformLocation(solidProg_, "uStrobeGain"), 0.25f + 1.85f * pulse);
    glUniform1f(glGetUniformLocation(solidProg_, "uCanopyTint"), 0.35f);
    glUniform1f(glGetUniformLocation(solidProg_, "uHullTemp"), 0.f);
    glUniform1f(glGetUniformLocation(solidProg_, "uEngineGlow"), 1.0f);
    glUniform1f(glGetUniformLocation(solidProg_, "uPanelScale"), 0.14f);

    glBindVertexArray(mothershipVao_);
    glDrawArrays(GL_TRIANGLES, 0, mothershipVertCount_);

    // Long-distance orbital glint/beacon flare (> 2.5 km) so mothership reads from 40+ km below.
    if (dist > 2500.0) {
      const float fade = float(std::clamp((dist - 2500.0) / 8000.0, 0.0, 1.0));
      const float halfSize = float(std::clamp(dist * 0.011, 45.0, 1400.0));
      bindTranslucentDepthState(frame.reversedZ, sceneDepthForBeacon);
      glColorMaski(2, GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
      glBlendFuncSeparate(GL_ONE, GL_ONE, GL_ZERO, GL_ONE);
      glUseProgram(beaconProg_);
      setCameraUniforms(beaconProg_, frame, proj);
      glUniform3f(glGetUniformLocation(beaconProg_, "uOriginRel"), originRel.x, originRel.y,
                  originRel.z);
      glUniform1f(glGetUniformLocation(beaconProg_, "uHalfSize"), halfSize);
      glUniform1f(glGetUniformLocation(beaconProg_, "uPulse"), pulse);
      glUniform1f(glGetUniformLocation(beaconProg_, "uFade"), fade);
      glUniform1i(glGetUniformLocation(beaconProg_, "uUseSceneDepth"),
                  sceneDepthForBeacon != 0 ? 1 : 0);
      glUniform1i(glGetUniformLocation(beaconProg_, "uReversedZ"), frame.reversedZ ? 1 : 0);
      glBindVertexArray(dummyVao_);
      glDrawArrays(GL_TRIANGLES, 0, 6);
      glColorMaski(2, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    }

    glDisable(GL_CULL_FACE);
    restoreDefaultState();
  }

  // B. Quad S-foil engine plumes (vacuum expansion vs atmo Mach-diamonds) + VTOL, retro & RCS jets.
  void renderThrusters(const planet::RenderFrame &frame, const ScoutTelemetry &t,
                       GLuint sceneDepth = 0) {
    ensureInitialized();

    const Matrix proj = frameProjection(frame);
    const float timeSec = float(frame.time);
    const float air = std::clamp(t.airDensity, 0.f, 1.f);
    const float mainTh = std::clamp(t.mainThrottle, 0.f, 1.5f);
    const float boost = t.boostActive ? 1.f : std::clamp((mainTh - 1.f) * 2.f, 0.f, 1.f);
    const float retroTh = std::clamp(t.retroThrottle, 0.f, 1.f);
    const float vtolDep = std::clamp(t.vtolDeploy, 0.f, 1.f);
    const float vtolTh = std::clamp(t.vtolThrottle, 0.f, 1.f);

    const V3 rightW = t.orientation.right().render();
    const V3 upW = t.orientation.up().render();
    const V3 fwdW = t.orientation.forward().render();
    const V3 aftW = fwdW * -1.f;

    bindTranslucentDepthState(frame.reversedZ, sceneDepth);
    glBlendFuncSeparate(GL_ONE, GL_ONE, GL_ZERO, GL_ONE_MINUS_SRC_ALPHA);
    glUseProgram(plumeProg_);
    setCameraUniforms(plumeProg_, frame, proj);
    glBindVertexArray(coneVao_);

    // 1. Quad S-foil main engine plumes (keep a crisp idle plasma glow while airborne/orbital)
    const float idleGlow =
        (t.regime != FlightRegime::Landed && t.regime != FlightRegime::Docked) ? 0.30f : 0.f;
    const float plumeTh = std::max(mainTh, idleGlow);
    if (plumeTh > 0.015f) {
      // Vacuum: wider cyan-violet expansion bell; Atmosphere: tight incandescent Mach-diamond cone.
      const float outerExpand = 1.85f * (1.f - air) + 0.78f * air;
      const float innerExpand = 1.15f * (1.f - air) + 0.52f * air;
      const float baseLen = (2.4f + 6.4f * plumeTh) * (1.f + 0.55f * boost) * (1.18f - 0.24f * air);

      const V3 vacCore{0.95f, 2.35f, 3.80f};
      const V3 vacOuter{0.70f, 0.35f, 2.40f};
      const V3 atmoCore{3.60f, 2.95f, 1.85f};
      const V3 atmoOuter{0.65f, 1.45f, 3.10f};
      const V3 coreCol = vacCore * (1.f - air) + atmoCore * air;
      const V3 outerCol = vacOuter * (1.f - air) + atmoOuter * air;

      for (int i = 0; i < 4; ++i) {
        const V3 nozRel =
            ScoutRigLayout::localToRel(t.position, t.orientation, frame.eyeD,
                                       ScoutRigLayout::sFoilNozzleLocal(i, t.sFoilDeploy));
        // Outer volumetric plasma envelope
        drawPlumeCone(nozRel, aftW, 0.38f, baseLen, outerExpand, air, plumeTh * 0.90f, boost,
                      coreCol * 0.75f, outerCol, 0.45f, timeSec + float(i) * 0.17f, sceneDepth,
                      frame.reversedZ);
        // Inner hot core with sharp Mach-diamond shock nodes in atmosphere
        drawPlumeCone(nozRel, aftW, 0.22f, baseLen * 0.72f, innerExpand, air, plumeTh * 1.20f, boost,
                      V3{4.2f, 3.8f, 3.1f}, coreCol, 1.25f, timeSec + float(i) * 0.17f, sceneDepth,
                      frame.reversedZ);
      }
    }

    // 2. Retro-burn forward braking plumes
    if (retroTh > 0.02f) {
      const V3 retroCore{2.8f, 2.4f, 1.9f};
      const V3 retroOuter{0.8f, 1.3f, 2.2f};
      for (int i = 0; i < 2; ++i) {
        const V3 nozRel = ScoutRigLayout::localToRel(t.position, t.orientation, frame.eyeD,
                                                     ScoutRigLayout::retroNozzleLocal(i));
        const V3 dir = unit(fwdW + rightW * (i == 0 ? -0.14f : 0.14f));
        drawPlumeCone(nozRel, dir, 0.24f, 1.6f + 3.2f * retroTh, 1.35f - 0.35f * air, air,
                      retroTh * 0.9f, 0.f, retroCore, retroOuter, 0.5f, timeSec + float(i) * 0.31f,
                      sceneDepth, frame.reversedZ);
      }
    }

    // 3. Ventral VTOL downwash glow cones
    const float vtolPower = vtolDep * std::max(vtolTh, mainTh * 0.35f);
    if (vtolDep > 0.05f && vtolPower > 0.02f) {
      const float tiltAngle = vtolDep * (0.5f * ScoutRigLayout::kPi);
      const V3 vtolDir = unit(aftW * std::cos(tiltAngle) - upW * std::sin(tiltAngle));
      const V3 vtolCore{3.2f, 2.2f, 1.1f};
      const V3 vtolOuter{1.5f, 0.75f, 0.25f};
      for (int i = 0; i < 3; ++i) {
        const float scale = (i == 2) ? 0.68f : 1.0f;
        const V3 nozRel = ScoutRigLayout::localToRel(t.position, t.orientation, frame.eyeD,
                                                     ScoutRigLayout::vtolNozzleLocal(i));
        drawPlumeCone(nozRel, vtolDir, 0.30f * scale, (1.5f + 3.4f * vtolPower) * scale,
                      1.45f - 0.35f * air, air, vtolPower, 0.f, vtolCore, vtolOuter, 0.35f,
                      timeSec + float(i) * 0.23f, sceneDepth, frame.reversedZ);
      }
    }

    // 4. Cold-gas RCS puff cones driven by rcsLinear + rcsAngular
    const auto emitRcs = [&](V3 localPos, V3 localExhaustDir, float demand, float phase) {
      if (demand <= 0.04f)
        return;
      const float d = std::min(demand, 1.2f);
      const V3 posRel = ScoutRigLayout::localToRel(t.position, t.orientation, frame.eyeD, localPos);
      const V3 dirW = t.orientation.rotate({double(localExhaustDir.x), double(localExhaustDir.y),
                                            double(localExhaustDir.z)})
                          .render();
      drawPlumeCone(posRel, dirW, 0.07f, 0.24f + 0.52f * d, 2.15f - 0.55f * air, air, d * 0.45f,
                    0.f, V3{1.5f, 1.9f, 2.3f}, V3{0.45f, 0.65f, 1.0f}, 0.f, timeSec + phase,
                    sceneDepth, frame.reversedZ);
    };

    const V3 lin = t.rcsLinear;  // +X right, +Y up, -Z forward
    const V3 ang = t.rcsAngular; // x=pitch (+nose up), y=yaw (+right), z=roll (+CW right down)
    // Nose pitch/yaw RCS cluster (z = -5.6)
    emitRcs({0.f, -0.45f, -5.6f}, {0.f, -1.f, 0.f}, std::max(0.f, lin.y) + std::max(0.f, ang.x),
            0.1f);
    emitRcs({0.f, 0.45f, -5.6f}, {0.f, 1.f, 0.f}, std::max(0.f, -lin.y) + std::max(0.f, -ang.x),
            0.2f);
    emitRcs({-0.55f, 0.f, -5.6f}, {-1.f, 0.f, 0.f}, std::max(0.f, lin.x) + std::max(0.f, ang.y),
            0.3f);
    emitRcs({0.55f, 0.f, -5.6f}, {1.f, 0.f, 0.f}, std::max(0.f, -lin.x) + std::max(0.f, -ang.y),
            0.4f);
    // Aft lateral pitch/yaw RCS vernier pairs (z = +4.4)
    const float aftDown = std::max(0.f, lin.y) + std::max(0.f, -ang.x);
    emitRcs({-0.88f, -0.52f, 4.4f}, {0.f, -1.f, 0.f}, aftDown, 0.5f);
    emitRcs({0.88f, -0.52f, 4.4f}, {0.f, -1.f, 0.f}, aftDown, 0.55f);
    emitRcs({0.f, 0.55f, 4.4f}, {0.f, 1.f, 0.f}, std::max(0.f, -lin.y) + std::max(0.f, ang.x),
            0.6f);
    emitRcs({-1.15f, 0.f, 4.4f}, {-1.f, 0.f, 0.f}, std::max(0.f, lin.x) + std::max(0.f, -ang.y),
            0.7f);
    emitRcs({1.15f, 0.f, 4.4f}, {1.f, 0.f, 0.f}, std::max(0.f, -lin.x) + std::max(0.f, ang.y),
            0.8f);
    // Wingtip roll RCS thrusters
    const V3 portTip = ScoutRigLayout::sFoilWingtipLocal(0, t.sFoilDeploy);
    const V3 stbdTip = ScoutRigLayout::sFoilWingtipLocal(1, t.sFoilDeploy);
    emitRcs(portTip, {0.f, -1.f, 0.f}, std::max(0.f, ang.z), 0.9f);
    emitRcs(portTip, {0.f, 1.f, 0.f}, std::max(0.f, -ang.z), 1.0f);
    emitRcs(stbdTip, {0.f, 1.f, 0.f}, std::max(0.f, ang.z), 1.1f);
    emitRcs(stbdTip, {0.f, -1.f, 0.f}, std::max(0.f, -ang.z), 1.2f);

    restoreDefaultState();
  }

  // C. Atmospheric Reentry Plasma Bow-Shock Shell around nose & leading wing edges.
  void renderReentryPlasma(const planet::RenderFrame &frame, const ScoutTelemetry &t,
                           GLuint sceneDepth = 0) {
    const float heat = std::clamp(t.reentryHeat, 0.f, 1.25f);
    if (heat <= 0.02f)
      return;
    ensureInitialized();

    const Matrix proj = frameProjection(frame);
    // Align bow-shock into velocity vector (blended smoothly with nose direction).
    V3 flowFwd = t.orientation.forward().render();
    const double velSq = planet::inner(t.velocity, t.velocity);
    if (velSq > 2500.0) {
      const V3 velDir = planet::normalized(t.velocity).render();
      flowFwd = unit(flowFwd * 0.45f + velDir * 0.55f);
    }
    const V3 craftUp = t.orientation.up().render();
    const V3 flowRight = unit(cross(flowFwd, craftUp));
    const V3 flowUp = unit(cross(flowRight, flowFwd));
    const V3 flowBack = flowFwd * -1.f;

    // Position slightly ahead of craft center so nose stagnation sits right at leading tip.
    const V3 originRel =
        ScoutRigLayout::localToRel(t.position, t.orientation, frame.eyeD, {0.f, 0.f, -1.4f});
    const float wingSpanScale = 6.2f + 1.1f * std::clamp(t.sFoilDeploy, 0.f, 1.f);
    const float verticalScale = 3.2f + 1.8f * std::clamp(t.sFoilDeploy, 0.f, 1.f);
    const float lengthScale = 7.8f + 1.6f * heat;

    bindTranslucentDepthState(frame.reversedZ, sceneDepth);
    glBlendFuncSeparate(GL_ONE, GL_ONE, GL_ZERO, GL_ONE_MINUS_SRC_ALPHA);
    glUseProgram(reentryProg_);
    setCameraUniforms(reentryProg_, frame, proj);
    glUniform3f(glGetUniformLocation(reentryProg_, "uOriginRel"), originRel.x, originRel.y,
                originRel.z);
    glUniform3f(glGetUniformLocation(reentryProg_, "uFlowRight"), flowRight.x, flowRight.y,
                flowRight.z);
    glUniform3f(glGetUniformLocation(reentryProg_, "uFlowUp"), flowUp.x, flowUp.y, flowUp.z);
    glUniform3f(glGetUniformLocation(reentryProg_, "uFlowBack"), flowBack.x, flowBack.y,
                flowBack.z);
    glUniform3f(glGetUniformLocation(reentryProg_, "uShellScale"), wingSpanScale, verticalScale,
                lengthScale);
    glUniform1f(glGetUniformLocation(reentryProg_, "uTime"), float(frame.time));
    glUniform1f(glGetUniformLocation(reentryProg_, "uHeat"), heat);
    glUniform1i(glGetUniformLocation(reentryProg_, "uUseSceneDepth"), sceneDepth != 0 ? 1 : 0);
    glUniform1i(glGetUniformLocation(reentryProg_, "uReversedZ"), frame.reversedZ ? 1 : 0);

    glBindVertexArray(bowShockVao_);
    glDrawArrays(GL_TRIANGLES, 0, bowShockVertCount_);
    restoreDefaultState();
  }

  // D. Wingtip contrail ribbons + expanding translucent holographic survey scan wave shell.
  void renderTrailsAndScan(const planet::RenderFrame &frame, const ScoutTelemetry &t,
                           const SurveyScanState &scan, float dt, GLuint sceneDepth = 0) {
    ensureInitialized();
    updateTrails(t, dt);

    const Matrix proj = frameProjection(frame);

    // 1. Wingtip Contrail / Condensation Ribbons (camera-relative double precision)
    ribbonScratch_.clear();
    for (int w = 0; w < 4; ++w) {
      const auto &buf = trails_[std::size_t(w)];
      if (buf.count < 2)
        continue;

      for (std::size_t i = 0; i + 1 < buf.count; ++i) {
        const auto &a = buf.atOldest(i);
        const auto &b = buf.atOldest(i + 1);
        const V3 pa = (a.posD - frame.eyeD).render();
        const V3 pb = (b.posD - frame.eyeD).render();
        const V3 seg = pb - pa;
        const float segLenSq = dot(seg, seg);
        if (segLenSq < 1e-4f || segLenSq > 600.f * 600.f)
          continue;

        const V3 tang = seg * (1.f / std::sqrt(segLenSq));
        const V3 viewA = unit(pa * -1.f);
        const V3 viewB = unit(pb * -1.f);
        const V3 sideA = unit(cross(tang, viewA)) * a.halfWidth;
        const V3 sideB = unit(cross(tang, viewB)) * b.halfWidth;

        const float lifeA = std::clamp(1.f - a.age / std::max(a.maxAge, 0.1f), 0.f, 1.f);
        const float lifeB = std::clamp(1.f - b.age / std::max(b.maxAge, 0.1f), 0.f, 1.f);
        const float alphaA = lifeA * lifeA * a.intensity * 0.52f;
        const float alphaB = lifeB * lifeB * b.intensity * 0.52f;

        const V3 mist{0.92f, 0.96f, 1.02f};
        const V3 ember{2.60f, 0.85f, 0.24f};
        const V3 colA = mist * (1.f - a.heat) + ember * a.heat;
        const V3 colB = mist * (1.f - b.heat) + ember * b.heat;

        const RibbonVertex v0{pa - sideA, colA, alphaA, -1.f};
        const RibbonVertex v1{pa + sideA, colA, alphaA, 1.f};
        const RibbonVertex v2{pb + sideB, colB, alphaB, 1.f};
        const RibbonVertex v3{pb - sideB, colB, alphaB, -1.f};
        ribbonScratch_.push_back(v0);
        ribbonScratch_.push_back(v1);
        ribbonScratch_.push_back(v2);
        ribbonScratch_.push_back(v0);
        ribbonScratch_.push_back(v2);
        ribbonScratch_.push_back(v3);
      }
    }

    if (!ribbonScratch_.empty()) {
      glBindBuffer(GL_ARRAY_BUFFER, ribbonVbo_);
      if (ribbonScratch_.size() > ribbonCapacity_) {
        ribbonCapacity_ = std::max(ribbonScratch_.size(), std::size_t(1024));
        glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(ribbonCapacity_ * sizeof(RibbonVertex)), nullptr,
                     GL_STREAM_DRAW);
      }
      glBufferSubData(GL_ARRAY_BUFFER, 0,
                      GLsizeiptr(ribbonScratch_.size() * sizeof(RibbonVertex)),
                      ribbonScratch_.data());
      glBindBuffer(GL_ARRAY_BUFFER, 0);

      bindTranslucentDepthState(frame.reversedZ, sceneDepth);
      glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE_MINUS_SRC_ALPHA);
      glUseProgram(ribbonProg_);
      setCameraUniforms(ribbonProg_, frame, proj);
      glUniform1i(glGetUniformLocation(ribbonProg_, "uUseSceneDepth"), sceneDepth != 0 ? 1 : 0);
      glUniform1i(glGetUniformLocation(ribbonProg_, "uReversedZ"), frame.reversedZ ? 1 : 0);
      glBindVertexArray(ribbonVao_);
      glDrawArrays(GL_TRIANGLES, 0, GLsizei(ribbonScratch_.size()));
    }

    // 2. Expanding Holographic Survey Scan Pulse Shell
    if (scan.pulseActive && scan.pulseRadiusM > 0.5f && scan.pulseMaxRadiusM > 1.f) {
      const V3 scanOriginRel = (scan.pulseOrigin - frame.eyeD).render();
      const float progress = std::clamp(scan.pulseRadiusM / scan.pulseMaxRadiusM, 0.f, 1.f);

      bindTranslucentDepthState(frame.reversedZ, sceneDepth);
      glBlendFuncSeparate(GL_ONE, GL_ONE, GL_ZERO, GL_ONE_MINUS_SRC_ALPHA);
      glUseProgram(scanProg_);
      setCameraUniforms(scanProg_, frame, proj);
      glUniform3f(glGetUniformLocation(scanProg_, "uOriginRel"), scanOriginRel.x, scanOriginRel.y,
                  scanOriginRel.z);
      glUniform1f(glGetUniformLocation(scanProg_, "uRadius"), scan.pulseRadiusM);
      glUniform1f(glGetUniformLocation(scanProg_, "uNearZ"), frame.nearZ);
      glUniform1f(glGetUniformLocation(scanProg_, "uTime"), float(frame.time));
      glUniform1f(glGetUniformLocation(scanProg_, "uProgress"), progress);
      glUniform1i(glGetUniformLocation(scanProg_, "uUseSceneDepth"), sceneDepth != 0 ? 1 : 0);
      glUniform1i(glGetUniformLocation(scanProg_, "uReversedZ"), frame.reversedZ ? 1 : 0);

      glBindVertexArray(sphereVao_);
      glDrawArrays(GL_TRIANGLES, 0, sphereVertCount_);
    }

    restoreDefaultState();
  }

  // E. Articulated 4-wing X-foil proxy craft hull in slate-blue / bone-white / ochre palette.
  void renderPlaceholderCraft(const planet::RenderFrame &frame, const ScoutTelemetry &t) {
    ensureInitialized();

    auto &v = craftScratch_;
    v.clear();
    v.reserve(2400);

    // Palette
    const V3 bone{0.83f, 0.81f, 0.75f};
    const V3 slate{0.24f, 0.34f, 0.45f};
    const V3 darkSteel{0.14f, 0.16f, 0.19f};
    const V3 ochre{0.88f, 0.54f, 0.16f};
    const V3 canopyCol{0.05f, 0.10f, 0.16f};
    const V3 noEmit{0.f, 0.f, 0.f};
    const V3 engineThroat{1.2f, 2.6f, 4.4f};
    const V3 navPort{4.5f, 0.45f, 0.25f};
    const V3 navStbd{0.35f, 4.2f, 1.1f};
    const V3 sensorGlow{0.4f, 2.2f, 2.8f};

    const V3 matBone{0.38f, 0.16f, 0.f};
    const V3 matSlate{0.34f, 0.44f, 0.f};
    const V3 matDark{0.28f, 0.78f, 0.f};
    const V3 matOchre{0.38f, 0.22f, 0.f};
    const V3 matStrobe{0.18f, 0.10f, 1.f};
    const V3 matCanopy{0.08f, 0.65f, 2.f};
    const V3 matThermal{0.34f, 0.45f, 3.f};

    // 1. Sleek chiseled central fuselage (-7.4 m nose to +4.8 m tail)
    // Tapered nose cone (-7.4 .. -3.2)
    pushTaperedBox(v, {0.f, -0.08f, -7.4f}, {0.22f, 0.16f, 0.f}, {0.f, 0.0f, -3.2f},
                   {0.92f, 0.62f, 0.f}, {1, 0, 0}, {0, 1, 0}, bone, noEmit, matThermal);
    // Mid fuselage core (-3.2 .. +2.4)
    pushBox(v, {0.f, -0.05f, -0.4f}, {1.12f, 0.72f, 2.8f}, slate, noEmit, matSlate);
    // Dorsal bone-white spine fairing & ochre survey band
    pushBox(v, {0.f, 0.76f, 1.3f}, {0.62f, 0.26f, 2.4f}, bone, noEmit, matBone);
    pushBox(v, {0.f, 0.15f, -3.2f}, {0.96f, 0.20f, 0.55f}, ochre, noEmit, matOchre);
    // Aft fuselage taper (+2.4 .. +4.7)
    pushTaperedBox(v, {0.f, -0.04f, 2.4f}, {1.10f, 0.68f, 0.f}, {0.f, 0.0f, 4.7f},
                   {0.72f, 0.48f, 0.f}, {1, 0, 0}, {0, 1, 0}, darkSteel, noEmit, matDark);

    // Bubble/faceted cockpit canopy (-2.6 .. +0.3, dorsal)
    pushTaperedBox(v, {0.f, 0.58f, -2.5f}, {0.42f, 0.20f, 0.f}, {0.f, 0.88f, -0.9f},
                   {0.68f, 0.42f, 0.f}, {1, 0, 0}, {0, 1, 0}, canopyCol, noEmit, matCanopy);
    pushTaperedBox(v, {0.f, 0.88f, -0.9f}, {0.68f, 0.42f, 0.f}, {0.f, 0.72f, 0.55f},
                   {0.52f, 0.22f, 0.f}, {1, 0, 0}, {0, 1, 0}, canopyCol, noEmit, matCanopy);

    // Ventral survey scanner turret under chin
    pushBox(v, {0.f, -0.78f, -4.4f}, {0.34f, 0.22f, 0.62f}, darkSteel, noEmit, matDark);
    pushBox(v, {0.f, -0.82f, -5.04f}, {0.22f, 0.12f, 0.08f}, bone, sensorGlow, matBone);

    // 2. Dorsal vertical tail fin + animated rudder
    pushTaperedBox(v, {0.f, 0.88f, 1.5f}, {0.10f, 0.18f, 0.f}, {0.f, 1.55f, 3.85f},
                   {0.08f, 0.75f, 0.f}, {1, 0, 0}, {0, 1, 0}, slate, noEmit, matSlate);
    const float rudAng = std::clamp(t.rudder, -1.f, 1.f) * 0.42f;
    const V3 rudRight{std::cos(rudAng), 0.f, -std::sin(rudAng)};
    const V3 rudBack{std::sin(rudAng), 0.f, std::cos(rudAng)};
    pushOrientedBox(v, V3{0.f, 1.58f, 3.95f} + rudBack * 0.38f, {0.06f, 0.68f, 0.38f}, rudRight,
                    {0, 1, 0}, rudBack, ochre, noEmit, matOchre);

    // 3. Four articulated S-foil wings + engine nacelles + animated elevons/ailerons
    const float sFoilDeploy = std::clamp(t.sFoilDeploy, 0.f, 1.f);
    const float aileron = std::clamp(t.aileron, -1.f, 1.f);
    const float elevator = std::clamp(t.elevator, -1.f, 1.f);

    for (int i = 0; i < 4; ++i) {
      const float side = ScoutRigLayout::wingSide(i);
      const float vert = ScoutRigLayout::wingVert(i);
      const float theta = side * vert * ScoutRigLayout::sFoilHalfAngleRad(sFoilDeploy);
      const float ct = std::cos(theta);
      const float st = std::sin(theta);

      // Wing local basis vectors in craft frame
      const V3 wRight{ct, st, 0.f};
      const V3 wUp{-st, ct, 0.f};
      const V3 wBack{0.f, 0.f, 1.f};
      const V3 pivot = ScoutRigLayout::wingPivotLocal(i);
      auto wp = [&](V3 off) -> V3 {
        return pivot + wRight * off.x + wUp * off.y + wBack * off.z;
      };

      // Inboard wing root fairing (bone-white)
      pushOrientedBox(v, wp({side * 0.85f, vert * 0.04f, 0.65f}), {0.95f, 0.14f, 1.75f}, wRight,
                      wUp, wBack, bone, noEmit, matBone);

      // Swept main airfoil blade (slate-blue with subtle sweep angle)
      const float sweep = -side * 0.24f;
      const float cs = std::cos(sweep);
      const float ss = std::sin(sweep);
      const V3 bladeX = wRight * cs + wBack * ss;
      const V3 bladeZ = wBack * cs - wRight * ss;
      pushOrientedBox(v, wp({side * 3.10f, 0.f, 1.25f}), {2.25f, 0.085f, 0.92f}, bladeX, wUp,
                      bladeZ, slate, noEmit, matSlate);

      // Thermal-shielded leading edge strip
      pushOrientedBox(v, wp({side * 3.05f, 0.f, 0.30f}), {2.20f, 0.07f, 0.16f}, bladeX, wUp,
                      bladeZ, darkSteel, noEmit, matThermal);

      // Warm ochre wingtip accent + pitot probe + nav light
      pushOrientedBox(v, wp({side * 4.95f, 0.f, 1.78f}), {0.42f, 0.095f, 0.72f}, bladeX, wUp,
                      bladeZ, ochre, noEmit, matOchre);
      pushCylinder(v, wp({side * 5.25f, 0.f, 1.55f}), wp({side * 5.25f, 0.f, -0.25f}), 0.08f,
                   0.03f, 8, darkSteel, noEmit, matDark);
      pushOrientedBox(v, wp({side * 5.32f, 0.f, 1.92f}), {0.11f, 0.08f, 0.14f}, wRight, wUp, wBack,
                      bone, side < 0.f ? navPort : navStbd, matStrobe);

      // Cylindrical X-wing inboard engine nacelle + nozzle
      const V3 nacFore = wp({side * 0.92f, vert * 0.14f, -0.35f});
      const V3 nacMid = wp({side * 0.92f, vert * 0.14f, 3.15f});
      const V3 nacAft = wp({side * 0.92f, vert * 0.14f, 3.85f});
      pushCylinder(v, nacFore, nacMid, 0.44f, 0.46f, 12, bone, noEmit, matBone, true, false);
      pushCylinder(v, nacMid, nacAft, 0.45f, 0.38f, 12, darkSteel, noEmit, matDark, false, true,
                   engineThroat, 4.f);

      // Articulated trailing-edge elevon / aileron flap
      const float flapAng = std::clamp(elevator * 0.55f + side * aileron * 0.65f, -1.f, 1.f) * 0.42f;
      const float cf = std::cos(flapAng);
      const float sf = std::sin(flapAng);
      const V3 flapUp = wUp * cf + bladeZ * sf;
      const V3 flapBack = bladeZ * cf - wUp * sf;
      const V3 hingePos = wp({side * 3.15f, 0.f, 2.22f});
      pushOrientedBox(v, hingePos + flapBack * 0.28f, {1.45f, 0.055f, 0.28f}, bladeX, flapUp,
                      flapBack, bone, noEmit, matBone);
    }

    // 4. Vectored VTOL ventral thruster pods (rotate 0..90 deg downward with vtolDeploy)
    const float vtolAng = std::clamp(t.vtolDeploy, 0.f, 1.f) * (0.5f * ScoutRigLayout::kPi);
    const float cv = std::cos(vtolAng);
    const float sv = std::sin(vtolAng);
    const V3 vtolBack{0.f, -sv, cv};
    const V3 vtolUp{0.f, cv, sv};
    for (float side : {-1.f, 1.f}) {
      const V3 hub{side * 1.32f, -0.58f, 0.25f};
      pushOrientedBox(v, hub + vtolBack * 0.35f, {0.26f, 0.22f, 0.52f}, {1, 0, 0}, vtolUp,
                      vtolBack, darkSteel, noEmit, matDark);
      pushOrientedBox(v, hub + vtolBack * 0.88f, {0.20f, 0.16f, 0.08f}, {1, 0, 0}, vtolUp,
                      vtolBack, ochre, V3{2.4f, 1.3f, 0.35f} * std::clamp(t.vtolThrottle, 0.f, 1.f),
                      matOchre);
    }

    // 5. Articulated Landing Gear Struts + Skids (deploy 0..1, compress 0..1)
    const float gearDep = std::clamp(t.gearDeploy, 0.f, 1.f);
    if (gearDep > 0.02f) {
      const float comp = std::clamp(t.gearCompression, 0.f, 1.f) * 0.32f;
      const float drop = gearDep * 1.25f - comp;

      // Nose gear strut & skid
      const V3 noseTop{0.f, -0.58f, -4.1f};
      const V3 noseBot{0.f, -0.58f - drop, -4.35f};
      pushCylinder(v, noseTop, noseBot, 0.09f, 0.07f, 8, darkSteel, noEmit, matDark);
      pushBox(v, noseBot + V3{0.f, -0.06f, 0.f}, {0.24f, 0.07f, 0.58f}, ochre, noEmit, matOchre);

      // Twin aft main landing struts & skids
      for (float side : {-1.f, 1.f}) {
        const V3 top{side * 1.05f, -0.55f, 1.85f};
        const V3 bot{side * (1.05f + 0.55f * gearDep), -0.55f - drop, 2.05f};
        pushCylinder(v, top, bot, 0.11f, 0.08f, 8, darkSteel, noEmit, matDark);
        pushBox(v, bot + V3{0.f, -0.07f, 0.12f}, {0.28f, 0.08f, 0.85f}, slate, noEmit, matSlate);
      }
    }

    // Upload dynamic proxy craft mesh & render in double-precision camera-relative space.
    glBindBuffer(GL_ARRAY_BUFFER, craftVbo_);
    if (v.size() > craftCapacity_) {
      craftCapacity_ = std::max(v.size(), std::size_t(4096));
      glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(craftCapacity_ * sizeof(SolidVertex)), nullptr,
                   GL_STREAM_DRAW);
    }
    glBufferSubData(GL_ARRAY_BUFFER, 0, GLsizeiptr(v.size() * sizeof(SolidVertex)), v.data());
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    const Matrix proj = frameProjection(frame);
    const V3 originRel = (t.position - frame.eyeD).render();
    const V3 bRight = t.orientation.right().render();
    const V3 bUp = t.orientation.up().render();
    const V3 bBack = (t.orientation.forward() * -1.0).render();
    const V3 planetUp = planet::normalized(t.position).render();
    const float strobe = 0.35f + 0.65f * std::pow(0.5f + 0.5f * std::sin(float(frame.time) * 5.0f), 4.f);
    const float engGlow = 0.25f + 1.6f * std::clamp(t.mainThrottle, 0.f, 1.5f) +
                          (t.boostActive ? 1.2f : 0.f);

    glEnable(GL_DEPTH_TEST);
    glDepthFunc(frame.reversedZ ? GL_GREATER : GL_LESS);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);

    glUseProgram(solidProg_);
    setCameraUniforms(solidProg_, frame, proj);
    glUniform3f(glGetUniformLocation(solidProg_, "uOriginRel"), originRel.x, originRel.y,
                originRel.z);
    glUniform3f(glGetUniformLocation(solidProg_, "uBasisRight"), bRight.x, bRight.y, bRight.z);
    glUniform3f(glGetUniformLocation(solidProg_, "uBasisUp"), bUp.x, bUp.y, bUp.z);
    glUniform3f(glGetUniformLocation(solidProg_, "uBasisBack"), bBack.x, bBack.y, bBack.z);
    glUniform3f(glGetUniformLocation(solidProg_, "uSunDir"), frame.sun.x, frame.sun.y, frame.sun.z);
    glUniform3f(glGetUniformLocation(solidProg_, "uPlanetUp"), planetUp.x, planetUp.y, planetUp.z);
    glUniform1f(glGetUniformLocation(solidProg_, "uTime"), float(frame.time));
    glUniform1f(glGetUniformLocation(solidProg_, "uStrobeGain"), strobe);
    glUniform1f(glGetUniformLocation(solidProg_, "uCanopyTint"), std::clamp(t.canopyTint, 0.f, 1.f));
    glUniform1f(glGetUniformLocation(solidProg_, "uHullTemp"),
                std::max(std::clamp(t.hullTemp, 0.f, 1.5f), std::clamp(t.reentryHeat, 0.f, 1.5f)));
    glUniform1f(glGetUniformLocation(solidProg_, "uEngineGlow"), engGlow);
    glUniform1f(glGetUniformLocation(solidProg_, "uPanelScale"), 0.85f);

    glBindVertexArray(craftVao_);
    glDrawArrays(GL_TRIANGLES, 0, GLsizei(v.size()));

    glDisable(GL_CULL_FACE);
    restoreDefaultState();
  }

  // Convenience grouped calls for Phase 2 (opaque scene) and Phase 3 (translucent/HDR VFX).
  void renderAllOpaque(const planet::RenderFrame &frame, const MothershipState &ship,
                       const ScoutTelemetry &t, bool drawPlaceholderCraft = true) {
    renderMothership(frame, ship, 0);
    if (drawPlaceholderCraft)
      renderPlaceholderCraft(frame, t);
  }

  void renderAllEffects(const planet::RenderFrame &frame, const ScoutTelemetry &t,
                        const SurveyScanState &scan, float dt, GLuint sceneDepth = 0) {
    renderTrailsAndScan(frame, t, scan, dt, sceneDepth);
    renderThrusters(frame, t, sceneDepth);
    renderReentryPlasma(frame, t, sceneDepth);
  }
};

} // namespace orbital_scout
