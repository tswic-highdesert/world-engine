// Cliff Runner collides with every solid biome prop class.
//
// At woodland, world-ice, rift-highland, riparian, rocky-coast and desert
// spots the streamed layers publish their solids; the runner's contact mesh
// must stop a ray aimed at each class (with bark on trunks and rock or ice on
// stone), and a galloping runner must never pass through one.
#include "biome_walk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace {
using namespace planet;
using biome_walk::require;
namespace sp = planet::solid_props;

struct Want {
  const char *name;
  sp::Source source;
  sp::Surface surface;
  int kind = -1; // Species or mesh kind, or -1 for any.
  bool required = true;
};

const char *surfaceName(sp::Surface s) {
  return s == sp::Surface::Bark ? "bark" : s == sp::Surface::Ice ? "ice" : "rock";
}

float length(V3 v) { return std::sqrt(dot(v, v)); }

double metres(Axis a, Axis b) {
  Axis d = a - b;
  return std::sqrt(inner(d, d));
}

// A local frame at a planet point, as the runner builds its contact mesh.
runner_obstacles::Pose frameAt(Axis origin) {
  Axis up = normalized(origin), east, north;
  world_grid::tangentFrame(up, east, north);
  return {origin, east, up, north};
}

struct Target {
  const sp::Solid *solid = nullptr;
  Axis aim{};    // A point on the solid's surface.
  Axis origin{}; // Where the approach starts.
  Axis heading{};
};

// Pick a surface point on the side facing the observer, between knee and
// head height, and an approach point a few metres out from it.
std::optional<Target> approach(const sp::Solid &s, Axis eyeDir, PlanetScene &scene) {
  const auto &tris = s.shape->tris;
  if (tris.empty())
    return std::nullopt;
  const Axis up = s.dir;
  Axis toward = eyeDir - s.dir;
  toward = toward - up * inner(toward, up);
  if (inner(toward, toward) < 1e-18) {
    Axis e, n;
    world_grid::tangentFrame(up, e, n);
    toward = e;
  }
  toward = normalized(toward);
  const double ground = double(scene.floorAt(s.dir.render()));
  double best = -1e18;
  Axis aim{};
  for (size_t i = 0; i + 2 < tris.size(); i += 3) {
    V3 c = (tris[i] + tris[i + 1] + tris[i + 2]) * (1.f / 3.f);
    Axis p = s.point(c);
    double alt = std::sqrt(inner(p, p)) - double(radius);
    double rise = alt - ground;
    if (rise < .3 || rise > 3.)
      continue;
    double out = inner(p - s.foot, toward);
    if (out > best) {
      best = out;
      aim = p;
    }
  }
  if (best < -1e17)
    return std::nullopt;
  Target t;
  t.solid = &s;
  t.aim = aim;
  Axis aimDir = normalized(aim);
  Axis startDir = normalized(aimDir + toward * (6. / double(radius)));
  double aimAlt = std::sqrt(inner(aim, aim));
  t.origin = startDir * aimAlt;
  Axis h = aimDir - startDir;
  h = h - startDir * inner(h, startDir);
  t.heading = normalized(h);
  return t;
}

struct Tally {
  int rays = 0, raysHit = 0, runs = 0, crossings = 0;
};

void probeSolid(PlanetScene &scene, EcosystemQuery &query, const Want &want, const Target &t, bool run,
                Tally &tally) {
  const sp::Solid &s = *t.solid;
  auto here = frameAt(t.origin);
  cliff_flight::ContactMesh mesh;
  runner_obstacles::build(mesh, here, V3{0, 0, 0}, scene.land(),
                          query, true, nullptr, nullptr, 34., &scene.voxels);
  V3 aimLocal = here.local(t.aim - t.origin);
  float reach = length(aimLocal);
  auto hit = runner_obstacles::raycastContactMesh(&mesh, V3{0, 0, 0},
                                                  aimLocal * (1.f / reach), reach + .5f);
  ++tally.rays;
  std::printf("    %-18s kind %3d %-4s  approach %.2f m: %s at %.2f m, %s, %zu faces\n",
              want.name, int(s.kind), surfaceName(s.surface), double(reach),
              hit.found ? "hit" : "MISS", double(hit.dist),
              hit.found ? (hit.bark ? "bark" : "solid") : "-", mesh.faces.size());
  require(hit.found && hit.dist <= reach + .05f,
          std::string(want.name) + ": runner contact mesh misses the solid");
  ++tally.raysHit;
  if (hit.dist >= reach - .6f)
    require(hit.bark == (s.surface == sp::Surface::Bark),
            std::string(want.name) + ": wrong surface kind (bark vs rock/ice)");
  if (!run)
    return;

  // Gallop straight at the solid for three seconds. The body may climb,
  // perch, or stop, but its path must never cross a solid face.
  FlightFrame cam;
  cam.radial = normalized(t.origin);
  cam.heading = t.heading;
  cam.arc(-1.6, 0.);
  cam.altitude = double(scene.floorAt(cam.radial.render())) + .5;
  // This solid's faces alone, in the same frame, so crossings of neighbouring
  // props or terrain rocks (which may be stepped onto) never count.
  cliff_flight::ContactMesh own;
  {
    V3 base = here.local(s.foot - t.origin);
    V3 lx = here.local(axis(s.right)) * s.scale, ly = here.local(axis(s.up)) * s.scale,
       lz = here.local(axis(s.back)) * s.scale;
    auto at = [&](V3 p) { return base + lx * p.x + ly * p.y + lz * p.z; };
    const auto &tris = s.shape->tris;
    const bool closed = s.surface != sp::Surface::Bark;
    const size_t flip = closed && (dot(lx, cross(ly, lz)) < 0.f) != (s.shape->volume < 0.f);
    for (size_t i = 0; i + 2 < tris.size(); i += 3)
      runner_obstacles::addObstacleTri(own, at(tris[i]), at(tris[i + 1 + flip]),
                                       at(tris[i + 2 - flip]), !closed, V3{0, 0, 0}, 1e4f, closed);
    // Report how much of a closed solid's shell actually winds outward.
    if (closed) {
      float vol = 0.f;
      for (const auto &f : own.faces)
        vol += dot(f.a, cross(f.b, f.c)) / 6.f;
      std::printf("      shell: %zu faces, local signed volume %.3f m3\n", own.faces.size(),
                  double(vol));
    }
  }
  scene.rider.possess(cam, 0.);
  auto &runner = scene.rider.runner;
  V3 prev = here.local(runner.pose().origin - t.origin);
  float closest = 1e9f;
  int crossings = 0, barkTicks = 0;
  std::vector<std::pair<V3, V3>> entered; // Crossed face point, inward normal.
  const float skin = .15f;
  float deepest = 0.f;
  for (int tick = 0; tick < 360; ++tick) {
    cliff_flight::Input in;
    in.pitch = 1.f;
    runner.step(in, 0.);
    V3 now = here.local(runner.pose().origin - t.origin);
    V3 seg = now - prev;
    float len = length(seg);
    // Every face the body's path crosses opens a half-space. Coming back out
    // closes it; taking the body root more than one body height (the runner
    // stands about 14 cm tall) past it is a pass-through. Paws grazing a
    // boulder's buried base, or the root dipping while climbing a curved
    // rock, stay within that skin.
    if (len > 1e-4f) {
      auto cross = runner_obstacles::raycastContactMesh(&own, prev, seg * (1.f / len), len);
      if (cross.found && cross.dist < len - 1e-3f)
        entered.push_back({cross.point, cross.normal * -1.f});
    }
    for (size_t e = 0; e < entered.size();) {
      float depth = dot(now - entered[e].first, entered[e].second);
      deepest = std::max(deepest, depth);
      if (depth > skin) {
        ++crossings;
        std::printf("      pass-through at tick %d: %.3f m behind a face, contact %d, at "
                    "(%.2f %.2f %.2f), aim (%.2f %.2f %.2f)\n",
                    tick, double(depth), int(runner.state.contact), double(now.x),
                    double(now.y), double(now.z), double(aimLocal.x), double(aimLocal.y),
                    double(aimLocal.z));
        entered.erase(entered.begin() + long(e));
      } else if (depth < 0.f) {
        entered.erase(entered.begin() + long(e));
      } else {
        ++e;
      }
    }
    closest = std::min(closest, length(now - aimLocal));
    barkTicks += runner.state.contact == cliff_flight::Contact::Bark;
    prev = now;
  }
  scene.rider.release();
  ++tally.runs;
  tally.crossings += crossings;
  std::printf("      gallop: closest %.2f m to the face, %d climbing ticks, deepest %.3f m, "
              "%d crossings\n",
              double(closest), barkTicks, double(deepest), crossings);
  require(crossings == 0, std::string(want.name) + ": runner passed through the solid");
}

void checkSpot(PlanetScene &scene, EcosystemQuery &query, biome_walk::Layers &layers, const std::string &spotName,
               Axis dir, const std::vector<Want> &wants, Tally &tally) {
  std::printf("  %s\n", spotName.c_str());
  Axis eye = layers.eyeAt(dir);
  layers.prepare(eye);
  layers.prepare(eye);
  for (const Want &want : wants) {
    std::vector<const sp::Solid *> pool;
    for (const auto &s : sp::registry().all(want.source))
      if (s.surface == want.surface && (want.kind < 0 || s.kind == want.kind) && s.shape &&
          !s.shape->tris.empty() && (s.shape->hi.y - s.shape->lo.y) * s.scale > .8f)
        pool.push_back(&s);
    std::sort(pool.begin(), pool.end(), [&](const sp::Solid *a, const sp::Solid *b) {
      return metres(a->foot, eye) < metres(b->foot, eye);
    });
    int probed = 0;
    for (const sp::Solid *s : pool) {
      if (probed >= 3)
        break;
      auto t = approach(*s, normalized(eye), scene);
      if (!t)
        continue;
      probeSolid(scene, query, want, *t, probed == 0, tally);
      ++probed;
    }
    if (want.required)
      require(probed > 0, std::string("no ") + want.name + " near " + spotName);
    else if (probed == 0)
      std::printf("    %-18s none near this spot\n", want.name);
  }
}

} // namespace

int main() {
  try {
    Display display;
    biome_walk::openHiddenDisplay(display);
    PlanetScene scene;
    scene.offline = true;
    biome_walk::Layers layers{scene};
    EcosystemQuery query(scene.land());
    Tally tally;
    std::printf("runner_biome_collision_test\n");

    auto woodland = biome_walk::shotSpot(scene, "woodland-canopy");
    checkSpot(scene, query, layers, "woodland-canopy", woodland.dir,
              {{"woodland trunk", sp::Source::WoodlandTrees, sp::Surface::Bark},
               {"woodland log", sp::Source::WoodlandProps, sp::Surface::Bark, -1, false},
               {"woodland boulder", sp::Source::WoodlandProps, sp::Surface::Rock, -1, false}},
              tally);

    auto ice = biome_walk::shotSpot(scene, "world-ice");
    checkSpot(scene, query, layers, "world-ice", ice.dir,
              {{"serac", sp::Source::Highlands, sp::Surface::Ice}}, tally);

    auto mountains = biome_walk::shotSpot(scene, "planet-mountains");
    checkSpot(scene, query, layers, "planet-mountains", mountains.dir,
              {{"basalt / rock", sp::Source::Highlands, sp::Surface::Rock},
               {"highland snag", sp::Source::Highlands, sp::Surface::Bark, -1, false}},
              tally);

    auto estuary = biome_walk::riparianSite(scene.land(), true);
    require(estuary.has_value(), "no riparian estuary found");
    checkSpot(scene, query, layers, "riparian estuary", *estuary,
              {{"mangrove trunk", sp::Source::Riparian, sp::Surface::Bark},
               {"driftwood / knees", sp::Source::Shore, sp::Surface::Bark, -1, false}},
              tally);

    auto coast = biome_walk::riparianSite(scene.land(), false);
    require(coast.has_value(), "no rocky coast found");
    checkSpot(scene, query, layers, "rocky coast", *coast,
              {{"sea stack", sp::Source::Shore, sp::Surface::Rock, int(shore::SeaStack)},
               {"coast basalt", sp::Source::Riparian, sp::Surface::Rock, -1, false}},
              tally);

    auto desert = biome_walk::shotSpot(scene, "planet-desert");
    checkSpot(scene, query, layers, "planet-desert", desert.dir,
              {{"desert outcrop", sp::Source::Desert, sp::Surface::Rock},
               {"thorn tree", sp::Source::Desert, sp::Surface::Bark, -1, false}},
              tally);

    std::printf("  rays %d/%d hit, %d gallops, %d crossings\n", tally.raysHit, tally.rays,
                tally.runs, tally.crossings);
    GLenum err = glGetError();
    require(err == GL_NO_ERROR, "GL error " + std::to_string(err));
    std::printf("runner_biome_collision_test PASSED (GL 0x0)\n");
    return 0;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "runner_biome_collision_test FAILED: %s\n", e.what());
    return 1;
  }
}
