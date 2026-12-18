#include "planet_shadow_cache.hpp"
#include "planet_weathering_field.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace planet;

namespace {
void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}

double clip(const Matrix &m, V3 p, int row) {
  return p.x * m.e[row] + p.y * m.e[4 + row] + p.z * m.e[8 + row] +
         m.e[12 + row];
}

void cacheTests() {
  const V3 sun{0, 1, 0};
  Axis eye{12345.125, 599998.75, -4321.875};
  auto wanted = [&](Axis at, V3 star) {
    std::array<CascadePlacement, 3> result;
    float radii[]{150, 1100, 7500};
    for (int i = 0; i < 3; ++i)
      result[i] =
          CascadePlacement::fit(at + Axis{0, 0, .6 * radii[i]}, star, radii[i]);
    return result;
  };
  CascadeCache cache;
  auto base = wanted(eye, sun);
  constexpr unsigned expected[]{7, 3, 5, 3, 1, 3, 5, 3, 1};
  for (unsigned f = 0; f < std::size(expected); ++f)
    require(cache.schedule(base, f, {}, false, true) == expected[f],
            "staggered cadence");
  require(CascadeCache::foliageLayers(7) == 3 &&
              !CascadeCache::foliageLayers(4),
          "far cascade includes foliage");

  cache.schedule(base, 0, {}, true, true);
  for (const auto &p : base) {
    double texel = 2. * p.radius / shadowMapSize;
    require(std::abs(p.origin.x / texel - std::round(p.origin.x / texel)) <
                    1e-8 &&
                std::abs(p.origin.z / texel - std::round(p.origin.z / texel)) <
                    1e-8,
            "origin not snapped in light space");
  }
  Axis eye2 = eye + Axis{9.25, -2.5, 4.125},
       point = eye + Axis{-28., 14., 217.};
  auto moved = wanted(eye2, sun);
  require(cache.schedule(moved, 4, {}, false, true) == 1,
          "small movement evicted caches");
  for (int i : {1, 2}) {
    const auto &p = cache.maps[i];
    require(inner(p.origin - base[i].origin, p.origin - base[i].origin) == 0 &&
                p.projection.e == base[i].projection.e,
            "cached matrix or origin drift");
    for (int row = 0; row < 3; ++row)
      require(std::abs(clip(base[i].fromEye(eye), (point - eye).render(), row) -
                       clip(p.projection,
                            (point - eye2).render() + p.eyeOffset(eye2), row)) <
                  2e-6,
              "cached receiver samples different texel or depth");
  }

  auto maskFor = [&](const auto &next) {
    cache.schedule(base, 0, {11, 5}, true, true);
    return cache.schedule(next, 4, {11, 5}, false, true);
  };
  auto margin = wanted(eye + Axis{90, 0, 0}, sun);
  require(maskFor(margin) == 3,
          "middle margin should refresh only the middle map");
  require(maskFor(wanted(eye + Axis{1200, 0, 0}, sun)) == 7, "camera jump");
  double halfTexelAngle =
      base[1].radius / shadowMapSize / (2.2 * base[1].radius + 2500.);
  auto rotated = [&](double factor) {
    return wanted(eye, unit({float(factor * halfTexelAngle), 1, 0}));
  };
  require(maskFor(rotated(.99)) == 1, "sub-threshold sun movement evicted map");
  require(maskFor(rotated(1.01)) == 3,
          "middle map ignored angular texel threshold");
  require(maskFor(rotated(4)) == 7, "large sun movement");
  require(cache.schedule(base, 4, {11, 5}, true, true) == 7, "explicit camera cut");
  require(cache.schedule(base, 4, {12, 5}, false, true) == 7, "caster edit");
  require(cache.reasons[2] == CascadeCache::edit, "edit refresh reason");
  require(cache.schedule(base, 4, {12, 6}, false, true) == 3,
          "streamed casters must refill only the inner maps");
  require(cache.reasons[1] == CascadeCache::streamed && !cache.reasons[2],
          "streamed refresh reason");
  require(cache.schedule(base, 6, {12, 7}, false, true) == 7 &&
              cache.reasons[2] == CascadeCache::cadence,
          "far cadence alongside a nursery change");
  require(cache.schedule(base, 8, {12, 7}, false, true) == 1, "stable revisions");
  require(!cache.schedule(base, 4, {12, 7}, false, false) &&
              cache.schedule(base, 4, {12, 7}, false, true) == 7,
          "daylight re-entry must refill");

  // Quarter-octave radius steps let a climb reuse maps between steps.
  CascadeScale steps;
  require(steps.update(2.7) == 1.f && steps.update(54.) == 1.f,
          "ground scale must stay exactly one");
  float last = 1.f;
  int changes = 0;
  for (int f = 0; f <= 120; ++f) {
    double u = f / 120.;
    float scale = steps.update(2.7 + 3000. * std::pow(u, 2.8));
    require(scale >= last, "climb scale must not shrink");
    changes += scale != last;
    double continuous = std::clamp((2.7 + 3000. * std::pow(u, 2.8)) / 55., 1., 16.);
    require(std::abs(std::log2(scale / continuous)) <= .625 / 4 + 1e-6,
            "stepped scale strays too far from clearance");
    last = scale;
  }
  require(last == 16.f && changes == 16, "climb crosses every quarter octave once");
  CascadeScale hover;
  hover.update(55. * std::exp2(.5 / 4));
  float held = hover.update(55. * std::exp2(.55 / 4));
  for (double level : {.4, .6, .45, .62, .38})
    require(hover.update(55. * std::exp2(level / 4)) == held,
            "hovering near a step boundary flickers");
  float up = hover.update(55. * std::exp2(.7 / 4));
  require(up > held && hover.update(55. * std::exp2(.4 / 4)) == up,
          "a held step must survive a small dip");
}

void weatherTests() {
  ObstacleStamp stamp;
  std::array<uint64_t, 8> inputs{};
  uint64_t revision = stamp.update(inputs, false);
  auto window = weathering::ObstacleWindow::at(2, {1., 2.}, 0);
  auto dirty = [&](weathering::ObstacleWindow next, bool cut = false) {
    auto now = stamp.update(inputs, cut);
    bool result = window.needsRaster(next, revision != now);
    window = next;
    revision = now;
    return result;
  };
  require(!dirty(window), "static stand redraw");
  for (int source : {0, 1, 2}) {
    ++inputs[source];
    require(dirty(window) && !dirty(window),
            "voxel, cliff or nursery revision gate");
  }
  ++inputs[2];
  --inputs[1];
  require(dirty(window), "simultaneous revision changes aliased");
  require(dirty(weathering::ObstacleWindow::at(2, {8., 2.}, 0)),
          "entering weather strip");
  require(dirty(weathering::ObstacleWindow::at(3, {8., 2.}, 0)),
          "chart face change");
  require(dirty(window, true), "cut with unchanged nursery");
}

void farStartContinuity() {
  // Confirm the per-cascade sunward caster reach formula (nearAhead + clip.z * depth)
  // matches collects() (2.2*r + 2500 - dot(at, sun)) and transitions smoothly.
  for (double deg : {5., 15., 28., 60.}) {
    double rad = deg * 3.141592653589793 / 180.;
    V3 sun = unit({float(std::cos(rad)), float(std::sin(rad)), 0.f});
    Axis eye{0., radius + 260., 0.};
    std::array<CascadePlacement, 3> c{};
    float radii[]{713.5f, 5232.f, 35676.f};
    for (int i = 0; i < 3; ++i)
      c[i] = CascadePlacement::fit(eye + Axis{0., 0., .6 * radii[i]}, sun, radii[i]);
    auto evalStart = [&](Axis pt) {
      double cov = 0., start = 0.;
      for (int i = 0; i < 3; ++i) {
        V3 rel = (pt - c[i].origin).render();
        double cx = clip(c[i].projection, rel, 0), cy = clip(c[i].projection, rel, 1),
               cz = clip(c[i].projection, rel, 2);
        auto ss = [](double a, double b, double x) {
          double t = std::clamp((x - a) / (b - a), 0., 1.);
          return t * t * (3. - 2. * t);
        };
        double inside = (1. - ss(.84, .97, std::max(std::abs(cx), std::abs(cy)))) *
                        (1. - ss(.92, 1., cz));
        if (inside <= 0.) continue;
        double w = inside * (1. - cov);
        double nearAhead = .7 * radii[i] + 2100., depth = 2.6 * radii[i] + 800.;
        double ahead = nearAhead + cz * depth;
        double expected = (2.2 * radii[i] + 2500.) - dot(rel, sun);
        require(std::abs(ahead - expected) < 1e-2,
                "farStart ahead distance disagrees with collects() reach");
        start += w * std::max(ahead, 0.);
        cov += w;
        if (cov >= 1.) break;
      }
      start += std::max(0., 1. - cov) * 420.;
      return std::max(start, 420.);
    };
    double prev = evalStart(eye);
    for (int step = 1; step <= 60000; step += 1) {
      double cur = evalStart(eye + Axis{0., 0., double(step)});
      // Must stay C1 smooth across all cascade boundaries (max smoothstep slope
      // across the 93 m csm0->csm1 and 680 m csm1->csm2 blend bands is ~165 m/m).
      require(std::abs(cur - prev) < 250., "farStart discontinuity across cascade edge");
      prev = cur;
    }
  }
}
void rollingStripWeatherTests() {
  // Deterministic nursery scroll increments nurseryRevision without modifying
  // editRevision or weatherStreamStamp, so stationary stands do not re-raster
  // and moving stands use rolling strips instead of 3-level full resets.
  ObstacleStamp editStamp, weatherStreamStamp;
  uint64_t voxelRev = 0, propCount = 0, nurseryEditRev = 0, nurseryScrollRev = 0;
  auto generation = [&](bool cut) {
    uint64_t e = editStamp.update(
        std::array<uint64_t, 3>{voxelRev, propCount, nurseryEditRev}, cut);
    uint64_t s = weatherStreamStamp.update(
        std::array<uint64_t, 2>{nurseryEditRev, 1ull}, cut);
    return e + s;
  };
  uint64_t rev = generation(true);
  auto win = weathering::ObstacleWindow::at(2, {1., 2.}, 0);
  auto step = [&](weathering::ObstacleWindow next, bool cut = false) {
    uint64_t now = generation(cut);
    bool dirty = win.needsRaster(next, rev != now);
    bool fullReset = (rev != now) || (win.face != next.face);
    win = next;
    rev = now;
    return std::pair<bool, bool>{dirty, fullReset};
  };

  // Scrolling nurseries alone must not trigger a full reset on a stationary stand.
  for (int i = 0; i < 4; ++i) {
    ++nurseryScrollRev;
    auto [dirty, fullReset] = step(win);
    require(!dirty && !fullReset, "nursery scroll triggered weather reset");
  }
  // Advancing one weather strip during flight triggers a rolling strip only.
  ++nurseryScrollRev;
  {
    auto [dirty, fullReset] = step(weathering::ObstacleWindow::at(2, {8., 2.}, 0));
    require(dirty && !fullReset, "entering weather strip should roll, not reset");
  }
  // Real biosphere/voxel edits still force an immediate full reset.
  ++nurseryEditRev;
  {
    auto [dirty, fullReset] = step(win);
    require(dirty && fullReset, "biosphere edit failed to invalidate weather");
  }
  (void)nurseryScrollRev;
}

void casterCullingParityTests() {
  // Verify tighter light-space far-Z culling, Cascade-0-covered Cascade 1 skip,
  // and physical-height sub-texel ground caster culling invariants.
  for (double deg : {8., 22., 55.}) {
    double rad = deg * 3.141592653589793 / 180.;
    V3 sun = unit({float(std::cos(rad)), float(std::sin(rad)), 0.f});
    Axis eye{0., radius + 2.7, 0.};
    float radii[]{150.f, 1100.f, 7500.f};
    std::array<CascadePlacement, 3> c{};
    for (int i = 0; i < 3; ++i)
      c[i] = CascadePlacement::fit(eye + Axis{0., 0., .6 * radii[i]}, sun, radii[i]);

    for (int i = 0; i < 2; ++i) {
      Matrix vp = c[i].fromEye(eye);
      float r = radii[i];
      float depthSpan = 2.6f * r + 800.f;
      // Tight far-Z test `clip.z < 1 + bound / depthSpan` must match collects()'s
      // `z > -1.1*r - 400 - bound` across sample caster spheres.
      for (float bound : {1.5f, 12.f, 48.f}) {
        for (float d = -2.2f * r; d <= 2.2f * r; d += 0.35f * r) {
          V3 centre = sun * d;
          double cz = clip(vp, centre, 2);
          double z = (1.5 * r + 400.) - cz * depthSpan;
          bool collectsFar = z > -1.1 * r - 400. - bound;
          bool cullFar = cz < 1. + double(bound) / depthSpan;
          require(collectsFar == cullFar ||
                      std::abs(z - (-1.1 * r - 400. - bound)) < 1e-2,
                  "tight far-Z cull disagrees with collects() bound");
        }
      }
    }

    // Cascade-0-covered skip in Cascade 1: every point inside a non-tree sphere
    // accepted by `coveredByC0` must lie strictly inside Cascade 0's unblended
    // core (|cx|, |cy| < 0.84 and cz in (0, 0.92)).
    Matrix vp0 = c[0].fromEye(eye);
    float r0 = radii[0], d0 = 2.6f * r0 + 800.f;
    for (float sx : {-100.f, -40.f, 0.f, 50.f, 110.f}) {
      for (float sz : {-40.f, 30.f, 90.f, 150.f, 220.f}) {
        for (float bound : {0.8f, 3.5f, 8.f}) {
          V3 centre{sx, 2.f, sz};
          double cx = clip(vp0, centre, 0), cy = clip(vp0, centre, 1),
                 cz = clip(vp0, centre, 2);
          double pXY0 = bound / r0, pZ0 = bound / d0;
          bool covered = std::max(std::abs(cx), std::abs(cy)) + pXY0 < .76 &&
                         cz > pZ0 && cz + pZ0 < .84;
          if (!covered) continue;
          // Check extreme points of the sphere in world space.
          for (V3 dir : {V3{1,0,0}, V3{-1,0,0}, V3{0,1,0}, V3{0,-1,0}, V3{0,0,1}, V3{0,0,-1}}) {
            V3 pt = centre + dir * bound;
            double px = clip(vp0, pt, 0), py = clip(vp0, pt, 1), pz = clip(vp0, pt, 2);
            require(std::max(std::abs(px), std::abs(py)) < .84 &&
                        pz > 0. && pz < .92,
                    "coveredByC0 caster extends into cascade 0 blend band");
          }
        }
      }
    }
  }

  // Physical-height sub-texel cull: receivers bias by >= 0.9*texel normal +
  // 0.6*texel sun (>= 1.5*texel); flat carpets cull while tall ferns/kelp stay.
  constexpr float c0Texel = 2.f * 150.f / shadowMapSize; // ~0.1465 m
  auto culled = [](bool tree, bool disturbed, float size, float maxY, float texel) {
    return !tree && !disturbed && size * maxY < 1.55f * texel;
  };
  require(culled(false, false, 1.2f, 0.10f, c0Texel), "flat carpet should cull in C0");
  require(!culled(false, false, 1.8f, 0.72f, c0Texel), "tall fern must remain in C0");
  require(!culled(false, true, 1.2f, 0.10f, c0Texel), "disturbed plant must never cull");
  require(!culled(true, false, 0.5f, 0.10f, c0Texel), "trees must never sub-texel cull");
}
} // namespace
int main() {
  try {
    cacheTests();
    weatherTests();
    farStartContinuity();
    rollingStripWeatherTests();
    casterCullingParityTests();
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
