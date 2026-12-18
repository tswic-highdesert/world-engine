// Re-survey the S1 landmarks against the settled geometry. Frozen shot
// coordinates live in planet_sites.hpp so captures never depend on the cost of
// this search.
#include "planet_runner.hpp"
#include <cstdio>
namespace {
using namespace planet;
bool findSpiderCourse(const RunnerGround &ground) {
  const Geography &geo = ground.worldGeography();
  Axis centre = normalized(axis(jungleRegion())),
       east = normalized(wedge({0, 0, 1}, centre));
  Axis north = wedge(centre, east);
  EcosystemQuery query(geo);
  // Fixed rings around the monsoon bluffs. Query emergent cells first: absent
  // trunks rule out the entire disk without visiting its finer rock layers.
  for (int band = 0; band < 80; ++band)
    for (int row = -band; row <= band; ++row)
      for (int col = -band; col <= band; ++col) {
        if (std::max(std::abs(col), std::abs(row)) != band)
          continue;
        Axis probe = normalized(centre * radius + east * (2500. + 480. * col) +
                                north * (5100. + 480. * row));
        for (const auto &tree : query.obstaclesNear(probe, 345., 1)) {
          if (tree.kind != EcosystemQuery::Kind::Tree)
            continue;
          auto nearby = query.obstaclesNear(normalized(tree.position), 30.);
          for (const auto &rock : nearby) {
            if (rock.species < rocks::BoulderA ||
                rock.species > rocks::BoulderSlab)
              continue;
            Axis d = normalized(rock.position);
            auto base = ground.column(d, 1e7);
            if (base.wet() || rock.heightM < 2 || rock.heightM > 12)
              continue;
            double trunkDistance = std::sqrt(inner(
                tree.position - rock.position, tree.position - rock.position));
            if (trunkDistance > 15.)
              continue;
            bool basalt = false;
            for (const auto &wall : nearby)
              if (wall.species <= rocks::ButtressNarrow) {
                auto delta = (normalized(wall.position) - d) * radius;
                if (std::sqrt(inner(delta, delta)) - wall.radiusM < 10.)
                  basalt = true;
              }
            if (!basalt)
              continue;
            Axis e = normalized(wedge({0, 0, 1}, d)), n = wedge(d, e);
            PlanetRunner::Pose pose{d * (radius + base.solid), e, d, n};
            cliff_flight::ContactMesh mesh;
            std::vector<PlanetRunner::ForestTree> extra;
            runner_obstacles::build(mesh, pose, {}, geo, query, true, &extra);
            auto top = PlanetRunner::raycastContactMesh(&mesh, {0, 5, 0},
                                                        {0, -1, 0}, 5);
            if (!top.found || top.bark || top.point.y < 1.5f || top.point.y > 4)
              continue;
            V3 trunk = pose.local(tree.position - pose.origin);
            for (const auto &face : mesh.faces) {
              if (face.bark || std::abs(face.normal.y) > .32f)
                continue;
              auto c = (face.a + face.b + face.c) * (1.f / 3.f);
              float r = std::hypot(c.x, c.z);
              if (r < rock.radiusM + 1.f || r > 10.f ||
                  cliff_flight::length(trunk - c) > 15.f)
                continue;
              Axis at = pose.point(c, {});
              double h = std::sqrt(inner(at, at)) - radius;
              double above = h - ground.column(normalized(at), h).solid;
              if (above < .5 || above > 2.2)
                continue;
              if (PlanetRunner::raycastContactMesh(
                      &mesh, c + face.normal * .05f, face.normal, 1.2f)
                      .found)
                continue;
              double k = radius / inner(d, centre);
              std::printf("region 0 east %.6f north %.6f base %.4f lip %.4f "
                          "wall %.4f %.4f %.4f "
                          "wall normal %.4f %.4f %.4f trunk %.4f %.4f %.4f\n",
                          k * inner(d, east), k * inner(d, north), base.solid,
                          top.point.y, c.x, c.y, c.z, face.normal.x,
                          face.normal.y, face.normal.z, trunk.x, trunk.y,
                          trunk.z);
              return true;
            }
          }
        }
      }
  return false;
}
} // namespace
int main() {
  massif::load("third_party/teton_relief/relief.pgm");
  watershed::Terrain terrain;
  terrain.bake();
  return findSpiderCourse(RunnerGround(terrain)) ? 0 : 1;
}
