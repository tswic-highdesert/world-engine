#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <vector>
struct V3 {
  float x = 0, y = 0, z = 0;
};
inline V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline V3 operator*(V3 a, float f) { return {a.x * f, a.y * f, a.z * f}; }
inline float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline V3 cross(V3 a, V3 b) {
  return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline V3 unit(V3 a) {
  return a * (1.f / std::max(.00001f, std::sqrt(dot(a, a))));
}
struct Vertex {
  V3 pos, normal;
  float u, v, kind;
};
struct Matrix {
  std::array<float, 16> e;
};
inline bool visibleBox(const Matrix &vp, V3 low, V3 high) {
  // Positive support point of the box against each world-space clip plane.
  for (int axis = 0; axis < 3; ++axis)
    for (int sign : {-1, 1}) {
      auto plane = [&](int col) {
        return vp.e[col * 4 + 3] + sign * vp.e[col * 4 + axis];
      };
      float x = plane(0), y = plane(1), z = plane(2);
      if (plane(3) + x * (x > 0 ? high.x : low.x) +
              y * (y > 0 ? high.y : low.y) + z * (z > 0 ? high.z : low.z) <
          0)
        return false;
    }
  return true;
}
inline Matrix basis(V3 eye, V3 center, float roll = 0.f) {
  V3 f = unit(center - eye), r = unit(cross(f, {0, 1, 0})), u = cross(r, f);
  if (std::abs(roll) > 1e-5f) {
    float c = std::cos(roll), s = std::sin(roll);
    V3 nr = r * c + u * s;
    V3 nu = u * c - r * s;
    r = nr;
    u = nu;
  }
  return {{{r.x, u.x, -f.x, 0, r.y, u.y, -f.y, 0, r.z, u.z, -f.z, 0,
            -dot(r, eye), -dot(u, eye), dot(f, eye), 1}}};
}
inline Matrix perspective(float verticalRadians, float aspect, float n = .08f, float z = 2000.f) {
  const float f = 1 / std::tan(verticalRadians * .5f);
  return {{{f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (z + n) / (n - z), -1, 0, 0,
            2 * z * n / (n - z), 0}}};
}
inline Matrix perspectiveReversedZ(float verticalRadians, float aspect,
                                   float n = .24f, float jitterX = 0.f,
                                   float jitterY = 0.f) {
  const float f = 1 / std::tan(verticalRadians * .5f);
  // Infinite far plane reversed-Z for glClipControl(GL_LOWER_LEFT, GL_ZERO_TO_ONE).
  // Maps z_view = -n to z_ndc = 1.0 and z_view = -inf to z_ndc = 0.0.
  return {{{f / aspect, 0, 0, 0, 0, f, 0, 0, -jitterX, -jitterY, 0, -1, 0, 0, n,
            0}}};
}
inline Matrix lightProjection(float r, float z) {
  constexpr float n = .5f;
  return {{{1 / r, 0, 0, 0, 0, 1 / r, 0, 0, 0, 0, 2 / (n - z), 0, 0, 0,
            (z + n) / (n - z), 1}}};
}
inline Matrix operator*(const Matrix &a, const Matrix &b) {
  Matrix c{};
  for (int col = 0; col < 4; ++col)
    for (int row = 0; row < 4; ++row)
      for (int k = 0; k < 4; ++k)
        c.e[col * 4 + row] += a.e[k * 4 + row] * b.e[col * 4 + k];
  return c;
}
struct Mesh {
  std::vector<Vertex> vertices;
  std::array<std::filesystem::path, 3> albedo;
};
Mesh loadObj(const std::filesystem::path &path);
