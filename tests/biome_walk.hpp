// Shared helpers for tests that walk an observer through the streamed biome
// layers of a real PlanetScene: finding biome spots, stepping along a
// heading, and preparing every scatter layer at an eye position the same way
// PlanetScene::draw does.
#pragma once
#define main outcrop_main
#include "main.cpp"
#undef main

#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace biome_walk {
using namespace planet;

inline void require(bool ok, const std::string &what) {
  if (!ok)
    throw std::runtime_error(what);
}

// Opens a hidden GL 4.6 context, or exits with the CTest skip code.
inline void openHiddenDisplay(Display &display) {
  Options o;
  o.width = o.height = 64;
  o.capture = "hidden";
  try {
    display.open(o);
    if (!GLEW_VERSION_4_6)
      std::exit(77);
  } catch (const std::exception &e) {
    std::printf("skip: %s\n", e.what());
    std::exit(77);
  }
  while (glGetError() != GL_NO_ERROR) {
  }
}

struct Spot {
  std::string name;
  Axis dir;     // Unit direction of the observer.
  Axis heading; // Unit tangent the walk follows.
};

// The free-camera position a proof shot places.
inline Spot shotSpot(PlanetScene &scene, const std::string &shot) {
  scene.visit(shot, 0.);
  return {shot, scene.camera.radial, scene.camera.heading};
}

// A point `metres` along a great circle from `s`.
inline Axis along(const Spot &s, double metres) {
  FlightFrame f;
  f.radial = s.dir;
  f.heading = s.heading;
  f.arc(metres, 0.);
  return f.radial;
}

// The first non-hero riparian site (an estuary with mangroves, or a rocky
// coast with sea stacks) on a coarse global scan.
inline std::optional<Axis> riparianSite(const Geography &land, bool estuary) {
  using namespace riparian_scatter;
  const int stride = 4;
  for (int face = 0; face < 6; ++face)
    for (int y = 2; y < Geography::intervals - 2; y += stride)
      for (int x = 2; x < Geography::intervals - 2; x += stride) {
        double u = 2.0 * double(x) / double(Geography::intervals) - 1.0;
        double v = 2.0 * double(y) / double(Geography::intervals) - 1.0;
        Axis d = cubeAxis(face, u, v);
        if (arcMetres(d, heroEstuaryAxis()) < 15000. ||
            arcMetres(d, heroStrandAxis()) < 15000.)
          continue;
        auto sample = land.sample(d.render());
        if (sample.h < -35.f || sample.h > 35.f)
          continue;
        if (estuary && (sample.wet < 0.25f || sample.dry > 0.45f))
          continue;
        if (!estuary && !land.connectedCoast(d.render()))
          continue;
        // Walk down the local gradient to the waterline.
        Axis cur = d;
        for (int step = 0; step < 14; ++step) {
          float h0 = land.terrain.ground({cur.x, cur.y, cur.z}, 0.f).h;
          if (std::abs(h0 - 0.15f) < 0.45f)
            break;
          Axis ref = std::abs(cur.y) < 0.9 ? Axis{0, 1, 0} : Axis{1, 0, 0};
          Axis e = normalized(wedge(cur, ref)), n = wedge(cur, e);
          Axis pe = cur + e * (15. / radius), pn = cur + n * (15. / radius);
          float hx = land.terrain.ground({pe.x, pe.y, pe.z}, 0.f).h - h0;
          float hz = land.terrain.ground({pn.x, pn.y, pn.z}, 0.f).h - h0;
          float g2 = hx * hx + hz * hz;
          if (g2 < 1e-6f)
            break;
          float dist = std::clamp(-(h0 - 0.15f) * 15.f / std::sqrt(g2), -450.f, 450.f);
          cur = normalized(cur + normalized(e * hx + n * hz) * (double(dist) / radius));
        }
        if (arcMetres(cur, heroEstuaryAxis()) < 15000. ||
            arcMetres(cur, heroStrandAxis()) < 15000.)
          continue;
        auto rs = collectRegion(land, cur);
        int mangroves = 0, stacks = 0;
        for (const auto &p : rs.placements) {
          mangroves += p.kind == PlacementKind::MangroveHeroA ||
                       p.kind == PlacementKind::MangroveHeroB ||
                       p.kind == PlacementKind::MangroveSmall;
          stacks += p.kind == PlacementKind::SeaStackPinnacle;
        }
        if (estuary ? mangroves >= 3 : stacks >= 1)
          return cur;
      }
  return std::nullopt;
}

// Every streamed biome layer, prepared at `eyeD` as PlanetScene::draw does.
struct Layers {
  PlanetScene &scene;
  double time = 0.;

  RenderFrame frameAt(Axis eyeD) const {
    RenderFrame f;
    f.eyeD = eyeD;
    f.eye = eyeD.render();
    f.time = time;
    return f;
  }
  Axis eyeAt(Axis dir, double above = 2.0) const {
    return dir * (double(radius) + double(scene.floorAt(dir.render())) + above);
  }
  void prepare(Axis eyeD) {
    const RenderFrame frame = frameAt(eyeD);
    const Axis obsD = eyeD;
    const V3 obsVel{0, 0, 0};
    const auto &land = scene.land();
    scene.jungleProps.prepare(frame, eyeClearance, land, scene.voxels, scene.props,
                              true, &obsD, &obsVel);
    scene.highlandsProps.prepare(frame, eyeClearance, land, scene.voxels, scene.props,
                                 true, &obsD, &obsVel);
    scene.desertProps.prepare(frame, eyeClearance, land, scene.voxels, scene.props,
                              true, &obsD, &obsVel, 0.f, &scene.shoreTracks);
    auto season = scene.seasonAt(unit(frame.eye));
    scene.woodlandProps.prepare(frame, eyeClearance, land, scene.woodlandGround, season,
                                scene.voxels, scene.props,
                                scene.jungleProps.clearings() != nullptr, &obsD, &obsVel);
    scene.woodlandFoliage.prepare(frame, land, scene.woodlandGround, season);
    shore::Ground ground = [this](Axis d) { return scene.floorAt(d.render()); };
    shore::Ground water = [](Axis d) {
      if (auto st = shore::surveyStage(d))
        return *st;
      return 0.f;
    };
    scene.shoreProps.prepare(frame, eyeClearance, land, scene.props, ground, water,
                             true, &obsD, &obsVel, &scene.shoreTracks);
    scene.riparianFoliage.prepare(frame, eyeClearance, land, ground, water);
  }
};

} // namespace biome_walk
