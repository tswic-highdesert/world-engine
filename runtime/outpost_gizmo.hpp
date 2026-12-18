#pragma once
#include "outpost_editor.hpp"
#include "planet_surface_shaders.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace planet::outpost {

// Display-space, depth-aware 3D transform gizmo and terrain-conformed footprint
// overlay renderer for the Stage 2 Planetary Map & Outpost Editor.
class GizmoRenderer {
  struct Vertex {
    V3 pos;    // eye-relative metres
    V3 normal; // world normal for 3D shading (zero for unlit ribbons)
    float r, g, b, a;
  };

  GLuint vao = 0, vbo = 0;
  size_t capacity = 0;
  std::vector<Vertex> tris;
  std::unique_ptr<Program> program;

  static inline const std::string vertSrc = R"GLSL(#version 460 core
layout(location=0) in vec3 p;
layout(location=1) in vec3 n;
layout(location=2) in vec4 rgba;
uniform mat4 projection;
uniform vec3 rightDir, upDir, forwardDir;
out vec4 vColor;
out vec3 vNormal;
void main() {
  vColor = rgba;
  vNormal = n;
  gl_Position = projection * vec4(dot(p, rightDir), dot(p, upDir),
                                  -dot(p, forwardDir), 1.);
}
)GLSL";

  static inline const std::string fragSrc = R"GLSL(#version 460 core
layout(binding=0) uniform sampler2D sceneDepth;
uniform vec2 inverseDisplaySize;
uniform int reversedZ;
uniform vec3 lightDir, upDir;
in vec4 vColor;
in vec3 vNormal;
layout(location=0) out vec4 color;
void main() {
  ivec2 size = textureSize(sceneDepth, 0);
  ivec2 pixel = clamp(ivec2(gl_FragCoord.xy * inverseDisplaySize * vec2(size)),
                      ivec2(0), size - 1);
  float stored = texelFetch(sceneDepth, pixel, 0).r;
  bool behind = reversedZ != 0 ? gl_FragCoord.z < stored : gl_FragCoord.z > stored;
  float shade = 1.0;
  float nLen = length(vNormal);
  if (nLen > 0.1) {
    vec3 n = vNormal / nLen;
    float key = max(0.0, dot(n, lightDir));
    float hemi = 0.5 + 0.5 * dot(n, upDir);
    shade = 0.48 + 0.42 * key + 0.18 * hemi;
  }
  float alpha = behind ? vColor.a * 0.28 : vColor.a;
  color = vec4(vColor.rgb * shade, alpha);
}
)GLSL";

  void initGL() {
    if (program)
      return;
    program = buildProgram("outpost-gizmo", vertSrc, fragSrc);
    glCreateVertexArrays(1, &vao);
    glCreateBuffers(1, &vbo);
    glEnableVertexArrayAttrib(vao, 0);
    glVertexArrayAttribBinding(vao, 0, 0);
    glVertexArrayAttribFormat(vao, 0, 3, GL_FLOAT, GL_FALSE,
                              offsetof(Vertex, pos));
    glEnableVertexArrayAttrib(vao, 1);
    glVertexArrayAttribBinding(vao, 1, 0);
    glVertexArrayAttribFormat(vao, 1, 3, GL_FLOAT, GL_FALSE,
                              offsetof(Vertex, normal));
    glEnableVertexArrayAttrib(vao, 2);
    glVertexArrayAttribBinding(vao, 2, 0);
    glVertexArrayAttribFormat(vao, 2, 4, GL_FLOAT, GL_FALSE,
                              offsetof(Vertex, r));
  }

  struct Color {
    float r, g, b, a;
  };

  void pushTri(V3 a, V3 b, V3 c, V3 na, V3 nb, V3 nc, Color col) {
    tris.push_back({a, na, col.r, col.g, col.b, col.a});
    tris.push_back({b, nb, col.r, col.g, col.b, col.a});
    tris.push_back({c, nc, col.r, col.g, col.b, col.a});
  }

  void pushQuad(V3 a, V3 b, V3 c, V3 d, V3 n, Color col) {
    pushTri(a, b, c, n, n, n, col);
    pushTri(a, c, d, n, n, n, col);
  }

  // 3D tube segment between eye-relative points a and b.
  void addTube(V3 a, V3 b, float r0, float r1, int segs, Color col) {
    V3 d = b - a;
    float len = std::sqrt(dot(d, d));
    if (len < 1e-6f)
      return;
    V3 y = d * (1.f / len);
    V3 ref = std::abs(y.z) < 0.85f ? V3{0, 0, 1} : V3{1, 0, 0};
    V3 x = unit(cross(y, ref));
    V3 z = cross(x, y);
    for (int i = 0; i < segs; ++i) {
      float t0 = float(2. * pi * i / segs);
      float t1 = float(2. * pi * (i + 1) / segs);
      V3 n0 = x * std::cos(t0) + z * std::sin(t0);
      V3 n1 = x * std::cos(t1) + z * std::sin(t1);
      V3 p00 = a + n0 * r0, p10 = a + n1 * r0;
      V3 p11 = b + n1 * r1, p01 = b + n0 * r1;
      pushTri(p00, p01, p11, n0, n0, n1, col);
      pushTri(p00, p11, p10, n0, n1, n1, col);
    }
  }

  // 3D arrow (shaft + conical head) from origin along dir.
  void addArrow(V3 origin, V3 dir, float length, float shaftR, float headR,
                float headLen, Color col) {
    V3 shaftEnd = origin + dir * (length - headLen);
    V3 tip = origin + dir * length;
    addTube(origin, shaftEnd, shaftR, shaftR, 12, col);
    addTube(shaftEnd, tip, headR, 0.001f, 14, col);
    // Cap base of cone
    V3 ref = std::abs(dir.z) < 0.85f ? V3{0, 0, 1} : V3{1, 0, 0};
    V3 x = unit(cross(dir, ref));
    V3 z = cross(x, dir);
    V3 neg = dir * -1.f;
    for (int i = 0; i < 14; ++i) {
      float t0 = float(2. * pi * i / 14);
      float t1 = float(2. * pi * (i + 1) / 14);
      V3 p0 = shaftEnd + (x * std::cos(t0) + z * std::sin(t0)) * headR;
      V3 p1 = shaftEnd + (x * std::cos(t1) + z * std::sin(t1)) * headR;
      pushTri(shaftEnd, p0, p1, neg, neg, neg, col);
    }
  }

  // 3D ring torus around center with normal axis up.
  void addRing(V3 center, V3 axisU, V3 axisV, float radiusM, float tubeR,
               int segs, Color col, bool dashed = false) {
    for (int i = 0; i < segs; ++i) {
      if (dashed && (i & 1))
        continue;
      float t0 = float(2. * pi * i / segs);
      float t1 = float(2. * pi * (i + 1) / segs);
      V3 p0 = center + (axisU * std::cos(t0) + axisV * std::sin(t0)) * radiusM;
      V3 p1 = center + (axisU * std::cos(t1) + axisV * std::sin(t1)) * radiusM;
      addTube(p0, p1, tubeR, tubeR, 8, col);
    }
  }

  void addOctaSphere(V3 center, float r, Color col) {
    const std::array<V3, 6> p{
        {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}, {0, 0, -1}}};
    const std::array<std::array<int, 3>, 8> f{{{0, 2, 4},
                                               {4, 2, 1},
                                               {1, 2, 5},
                                               {5, 2, 0},
                                               {4, 3, 0},
                                               {1, 3, 4},
                                               {5, 3, 1},
                                               {0, 3, 5}}};
    for (const auto &tri : f) {
      V3 a = p[tri[0]], b = p[tri[1]], c = p[tri[2]];
      pushTri(center + a * r, center + b * r, center + c * r, a, b, c, col);
    }
  }

  // Terrain-conformed geodesic ellipse ring.
  void addFootprintEllipse(const PreparedFootprint &fp, double scaleMul,
                           const NativeGround &ground, Axis eyeD, float tubeR,
                           Color col, bool dashed) {
    constexpr int segs = 64;
    const double a = fp.halfLength * scaleMul;
    const double b = fp.halfWidth * scaleMul;
    std::array<V3, segs> pts{};
    double lift = std::clamp(double(tubeR) * 1.4, 0.08, 6.0);
    for (int i = 0; i < segs; ++i) {
      double theta = 2. * pi * i / segs;
      Axis dir = offset(fp.frame, a * std::cos(theta), b * std::sin(theta));
      double h = ground(dir) + lift;
      pts[i] = (dir * (double(radius) + h) - eyeD).render();
    }
    for (int i = 0; i < segs; ++i) {
      if (dashed && (i & 1))
        continue;
      addTube(pts[i], pts[(i + 1) % segs], tubeR, tubeR, 6, col);
    }
  }

public:
  GizmoRenderer() = default;
  ~GizmoRenderer() {
    if (vao)
      glDeleteVertexArrays(1, &vao);
    if (vbo)
      glDeleteBuffers(1, &vbo);
  }
  GizmoRenderer(const GizmoRenderer &) = delete;
  GizmoRenderer &operator=(const GizmoRenderer &) = delete;

  void draw(const RenderFrame &frame, GLuint sceneDepth, int width, int height,
            const PreparedOverlay *overlay, const std::string &selectedId,
            const GizmoFrame *gizmo, GizmoMode mode, GizmoAxis hoveredAxis,
            GizmoAxis activeAxis, const NativeGround &ground) {
    if (!overlay && !gizmo)
      return;
    tris.clear();

    // 1. Render terrain-conformed footprint ellipses for all placed stamps & structures.
    if (overlay) {
      for (const auto &fp : overlay->footprints) {
        bool sel = fp.id == selectedId;
        Axis fpPos = fp.frame.up * (double(radius) + ground(fp.frame.up));
        double dist = std::sqrt(inner(fpPos - frame.eyeD, fpPos - frame.eyeD));
        float tubeR = float(std::clamp(dist * (sel ? 0.0038 : 0.0022), 0.04, 14.0));
        Color coreCol = sel
                            ? Color{0.18f, 0.94f, 1.0f, 0.95f}
                            : (fp.kind ? Color{0.96f, 0.72f, 0.24f, 0.65f}
                                       : Color{0.30f, 0.85f, 0.95f, 0.70f});
        addFootprintEllipse(fp, 1.0, ground, frame.eyeD, tubeR, coreCol, false);
        if (sel) {
          Color rimCol{1.0f, 0.78f, 0.25f, 0.72f};
          addFootprintEllipse(fp, 1.0 + fp.shoulder, ground, frame.eyeD,
                              tubeR * 0.65f, rimCol, true);
        }
      }
    }

    // 2. Render 3D Transform Gizmo on the active selection.
    if (gizmo) {
      const float s = float(gizmo->scale);
      const V3 o = (gizmo->origin - frame.eyeD).render();
      const V3 rx = gizmo->right.render();
      const V3 ry = gizmo->radialUp.render();
      const V3 rz = gizmo->forward.render();
      const V3 sn = gizmo->surfaceNormal.render();

      auto pickCol = [&](GizmoAxis axis, Color base) -> Color {
        if (activeAxis == axis)
          return {1.0f, 0.98f, 0.55f, 1.0f};
        if (hoveredAxis == axis)
          return {std::min(1.f, base.r + 0.25f), std::min(1.f, base.g + 0.25f),
                  std::min(1.f, base.b + 0.25f), 1.0f};
        return base;
      };

      const float shaftR = s * 0.030f;
      const float headR = s * 0.088f;
      const float headLen = s * 0.24f;
      const float axisLen = s * 1.12f;

      // Central anchor sphere
      addOctaSphere(o, s * 0.085f, {0.96f, 0.97f, 1.0f, 1.0f});

      // Translate arrows (Right=Red, Forward=Blue, Spherical Up=Green)
      float dim = (mode == GizmoMode::Translate) ? 1.0f : 0.45f;
      addArrow(o + rx * (s * 0.10f), rx, axisLen - s * 0.10f, shaftR, headR,
               headLen,
               pickCol(GizmoAxis::Right, {0.98f, 0.28f, 0.28f, dim}));
      addArrow(o + rz * (s * 0.10f), rz, axisLen - s * 0.10f, shaftR, headR,
               headLen,
               pickCol(GizmoAxis::Forward, {0.22f, 0.62f, 1.0f, dim}));
      addArrow(o + ry * (s * 0.10f), ry, axisLen - s * 0.10f, shaftR, headR,
               headLen,
               pickCol(GizmoAxis::Up, {0.22f, 0.90f, 0.44f, dim}));

      // Tangent-plane grab square handle (between Right and Forward)
      if (mode == GizmoMode::Translate) {
        Color sqCol = pickCol(GizmoAxis::TangentPlane,
                              {1.0f, 0.78f, 0.22f, 0.46f});
        Color sqEdge = pickCol(GizmoAxis::TangentPlane,
                               {1.0f, 0.84f, 0.30f, 0.96f});
        V3 p00 = o + (rx * 0.22f + rz * 0.22f) * s;
        V3 p10 = o + (rx * 0.56f + rz * 0.22f) * s;
        V3 p11 = o + (rx * 0.56f + rz * 0.56f) * s;
        V3 p01 = o + (rx * 0.22f + rz * 0.56f) * s;
        pushQuad(p00, p10, p11, p01, ry, sqCol);
        pushQuad(p00, p01, p11, p10, ry * -1.f, sqCol);
        float er = shaftR * 0.65f;
        addTube(p00, p10, er, er, 6, sqEdge);
        addTube(p10, p11, er, er, 6, sqEdge);
        addTube(p11, p01, er, er, 6, sqEdge);
        addTube(p01, p00, er, er, 6, sqEdge);
      }

      // Yaw rotation ring around local spherical up + 15-degree compass ticks
      bool rotPrimary = mode == GizmoMode::Rotate ||
                        activeAxis == GizmoAxis::YawRing ||
                        hoveredAxis == GizmoAxis::YawRing;
      float ringR = (mode == GizmoMode::Rotate ? 1.05f : 0.92f) * s;
      float ringTube = s * (rotPrimary ? 0.032f : 0.018f);
      Color ringCol = pickCol(
          GizmoAxis::YawRing,
          rotPrimary ? Color{1.0f, 0.82f, 0.22f, 0.98f}
                     : Color{0.96f, 0.70f, 0.20f, 0.72f});
      // Tangent orthogonal basis perpendicular to radialUp for the yaw ring
      V3 ringU = unit(rx - ry * dot(rx, ry));
      V3 ringV = unit(cross(ry, ringU));
      addRing(o, ringU, ringV, ringR, ringTube, 48, ringCol, false);
      // 24 compass ticks (15-degree increments) around the yaw ring
      for (int i = 0; i < 24; ++i) {
        float ang = float(2. * pi * i / 24);
        V3 dir = ringU * std::cos(ang) + ringV * std::sin(ang);
        bool major = (i % 6) == 0;
        float tickIn = ringR - s * (major ? 0.11f : 0.055f);
        float tickOut = ringR + s * (major ? 0.04f : 0.02f);
        addTube(o + dir * tickIn, o + dir * tickOut, ringTube * 0.55f,
                ringTube * 0.55f, 6, ringCol);
      }

      // Surface-normal alignment indicator (bright cyan arrow along terrain normal)
      if (gizmo->snapNormal || dot(sn, ry) < 0.998f) {
        Color normCol = gizmo->snapNormal ? Color{0.15f, 0.95f, 1.0f, 0.98f}
                                          : Color{0.45f, 0.85f, 0.92f, 0.60f};
        addArrow(o + sn * (s * 0.12f), sn, s * 0.88f, shaftR * 0.82f,
                 headR * 0.82f, headLen * 0.82f, normCol);
      }
    }

    if (tris.empty())
      return;
    initGL();
    if (tris.size() > capacity) {
      capacity = std::max(tris.size() * 2, size_t(4096));
      glNamedBufferData(vbo, GLsizeiptr(capacity * sizeof(Vertex)), nullptr,
                        GL_STREAM_DRAW);
      glVertexArrayVertexBuffer(vao, 0, vbo, 0, sizeof(Vertex));
    }
    glNamedBufferSubData(vbo, 0, GLsizeiptr(tris.size() * sizeof(Vertex)),
                         tris.data());

    GLboolean blendWas = glIsEnabled(GL_BLEND);
    GLboolean depthWas = glIsEnabled(GL_DEPTH_TEST);
    GLboolean cullWas = glIsEnabled(GL_CULL_FACE);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);

    program->use();
    program->set("projection", sceneProjection(frame));
    program->set("rightDir", frame.right);
    program->set("upDir", frame.up);
    program->set("forwardDir", frame.forward);
    program->set("inverseDisplaySize", 1.f / float(std::max(1, width)),
                 1.f / float(std::max(1, height)));
    program->set("reversedZ", int(frame.reversedZ));
    program->set("lightDir", frame.sun);
    glBindTextureUnit(0, sceneDepth);
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, GLsizei(tris.size()));
    glBindVertexArray(0);

    if (!blendWas)
      glDisable(GL_BLEND);
    if (depthWas)
      glEnable(GL_DEPTH_TEST);
    if (cullWas)
      glEnable(GL_CULL_FACE);
  }
};

} // namespace planet::outpost
