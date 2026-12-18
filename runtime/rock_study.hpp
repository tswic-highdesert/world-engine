#pragma once
#include "common.hpp"

// Fit metre-scale OBJs to the inspection camera and its fixed near plane.
// Only this display copy is transformed. World placement uses the baked metres.
struct RockStudy {
  V3 half{};
  V3 center() const { return {0, half.y, 0}; }

  void stage(std::vector<Vertex> &mesh) {
    V3 lo = mesh.front().pos, hi = lo;
    for (const auto &vertex : mesh) {
      auto p = vertex.pos;
      lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
      hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }
    auto span = hi - lo;
    float scale = 5.f / std::max({span.x, span.y, span.z, .000001f});
    half = span * (.5f * scale);
    V3 pivot{(lo.x + hi.x) * .5f, lo.y, (lo.z + hi.z) * .5f};
    for (auto &vertex : mesh)
      vertex.pos = (vertex.pos - pivot) * scale;

    // The rock atlas reserves its upper-right quadrant for neutral ground.
    // Galleries seat their stones around y=0. Individual meshes have a foot pivot.
    float y = std::clamp(-lo.y * scale, half.y * .025f, half.y * .45f);
    for (V3 p : std::array<V3, 6>{{{-80, y, -80},
                                   {-80, y, 80},
                                   {80, y, 80},
                                   {-80, y, -80},
                                   {80, y, 80},
                                   {80, y, -80}}})
      mesh.push_back({p, {0, 1, 0}, .75f, .75f, 0});
  }

  V3 cameraArm(float angle, float zoom, float aspect, float fov) const {
    return fit(half,unit(V3{std::sin(angle), .62f, std::cos(angle)}),zoom,aspect,fov);
  }

  static V3 fit(V3 half,V3 back,float zoom,float aspect,float fov) {
    auto right = unit(cross({0, 1, 0}, back)), up = cross(back, right);
    float distance = 0, tangent = std::tan(fov * .5f);
    for (int x : {-1, 1})
      for (int y : {-1, 1})
        for (int z : {-1, 1}) {
          V3 p{half.x * x, half.y * y, half.z * z};
          float screen =
              std::max(std::abs(dot(p, right)) / aspect, std::abs(dot(p, up)));
          distance =
              std::max(distance, dot(p, back) + 1.08f * screen / tangent);
        }
    return back * (distance * zoom);
  }
};
