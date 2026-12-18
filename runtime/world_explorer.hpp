#pragma once
#include "world_caves.hpp"
#include <string>
#include <utility>

namespace watershed {
struct Site {
  const char *shot;
  const char *name;
  V3 eye, at;
};
inline auto viewpoints(const Terrain &land) {
  auto above = [&](float x, float z, float clearance) {
    return V3{x, land.ground(x, z) + clearance, z};
  };
  V3 coast = {2350, 350, 9900};
  auto fromMouth = [&](const Gallery &c, bool reverse, float insetMetres) {
    for (int i = 0; i < Gallery::steps; ++i) {
      float t = float(reverse ? Gallery::steps - i : i) / Gallery::steps;
      auto eye = c.center(t);
      if (land.ground(eye.x, eye.z) > eye.y + c.at(eye.z).ry + 12) {
        float intoRock = reverse ? -1.f : 1.f;
        auto inside = eye;
        // The portal stays in frame while the ceiling and sidewalls show the
        // scale of the flyable passage. Use distance along the curved
        // centerline.
        while (insetMetres > 0 && t > 0 && t < 1) {
          t = std::clamp(t + intoRock / Gallery::steps, 0.f, 1.f);
          auto next = c.center(t), step = next - inside;
          insetMetres -= std::sqrt(dot(step, step));
          inside = next;
        }
        float look = t - intoRock * .19f;
        return std::pair<V3, V3>{inside, c.center(std::clamp(look, 0.f, 1.f))};
      }
    }
    return std::pair<V3, V3>{c.center(.5f), c.center(.4f)};
  };
  auto gallery = fromMouth(caves[0], false, 32),
       gate = fromMouth(caves[1], true, 17);
  float fallsX = riverX(lowerFall), poolY = level(lowerFall + 48);
  return std::array<Site, 9>{
      {{"world", "Brackwater Reach", coast, {-2700, 740, 1500}},
       {"world-basin", "Sporewater Basin", V3{1350, 520, 2300},
        V3{-5400, 1150, -2650}},
       {"world-falls",
        "Undercut Falls",
        {fallsX + 175, poolY + 200, lowerFall + 390},
        {fallsX, poolY + 88, lowerFall + 34}},
       {"world-cave", "Undercut Galleries", gallery.first, gallery.second},
       {"world-plains", "Eastern floodplain", V3{4800, 450, -1450},
        V3{7900, 190, -3130}},
       {"world-headwaters", "Thawline", above(-6800, -19500, 970),
        V3{-8900, 1760, -21500}},
       {"world-lake",
        "Upper lake",
        above(riverX(-7800) + 1580, -7800, 720),
        {riverX(-10700), level(-10700), -10700}},
       {"world-gate", "Brackwater sea cave", gate.first, gate.second},
       {"world-ice",
        "Blue Ice Gate",
        {riverX(-10950) + 200, level(-10950) + 115, -10950},
        caves[2].center(.50f)}}};
}
inline bool shotName(const std::string &shot) {
  for (auto s :
       {"world", "world-basin", "world-falls", "world-cave", "world-plains",
        "world-headwaters", "world-lake", "world-gate", "world-ice"})
    if (shot == s)
      return true;
  return false;
}
class Explorer {
public:
  V3 eye{};
  float yaw = 0, pitch = 0;
  void visit(const Site &s) {
    eye = s.eye;
    auto d = unit(s.at - eye);
    yaw = std::atan2(d.x, d.z);
    pitch = std::asin(d.y);
  }
  V3 forward() const {
    return {std::sin(yaw) * std::cos(pitch), std::sin(pitch),
            std::cos(yaw) * std::cos(pitch)};
  }
  void move(V3 delta, const Terrain &land) {
    int steps = std::max(1, int(std::ceil(std::sqrt(dot(delta, delta)) / 4)));
    V3 d = delta * (1.f / steps);
    for (int i = 0; i < steps; ++i) {
      V3 q = eye + d;
      q.x = std::clamp(q.x, 1.f - extent, extent - 1.f);
      q.z = std::clamp(q.z, 1.f - extent, extent - 1.f);
      q.y = std::clamp(q.y, -500.f, 12000.f);
      if (clear(land, q))
        eye = q;
      else if (clear(land, {q.x, eye.y, q.z}))
        eye = {q.x, eye.y, q.z};
      else if (clear(land, {eye.x, q.y, eye.z}))
        eye.y = q.y;
    }
  }
};
} // namespace watershed
