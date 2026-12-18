#include "planet_tide_gate.hpp"
#include <iostream>
#include <stdexcept>

using namespace planet;
namespace {
void check(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}

// Check opposite sides of every cube edge. This exercises elevation, biomes,
// texture addressing and high-frequency terrain at non-polar face junctions.
void continuousFaces(const Geography &surface) {
  for (int face = 0; face < 6; ++face)
    for (int edge = 0; edge < 4; ++edge)
      for (int k = 0; k <= 44; ++k) {
        float t = -1.f + 2.f * k / 44, sign = edge % 2 ? 1.f : -1.f;
        auto dir = [&](float edgeMagnitude) {
          return edge < 2 ? cubeDirection(face, sign * edgeMagnitude, t)
                          : cubeDirection(face, t, sign * edgeMagnitude);
        };
        V3 before = dir(.9999997f), after = dir(1.0000003f);
        auto a = surface.sample(before), b = surface.sample(after);
        check(std::abs(a.h - b.h) < 2 && std::abs(a.wet - b.wet) < .001f &&
                  std::abs(a.dry - b.dry) < .001f,
              "Discontinuous province atlas at cube edge");
        check(std::abs(surface.ground(before) - surface.ground(after)) < 4,
              "Visible elevation step at cube edge");
      }
}
void biomeArea(const Geography &g) {
  constexpr int count = 32000;
  int water = 0, jungle = 0, desert = 0, mountain = 0;
  for (int k = 0; k < count; ++k) {
    double z = 1. - 2. * (k + .5) / count, longitude = k * 2.399963229728653;
    double r = std::sqrt(1. - z * z);
    V3 p{float(r * std::cos(longitude)), float(r * std::sin(longitude)),
         float(z)};
    auto s = g.sample(p);
    if (g.ground(p) < 0)
      ++water;
    else if (s.belt > .5f)
      ++mountain;
    else if (s.wet > .5f)
      ++jungle;
    else if (s.dry > .5f)
      ++desert;
  }
  check(water > count * .27f && water < count * .65f && jungle > mountain &&
            desert > mountain,
        "Floodplains, dunes or oceans lost their share of the planet");
}
void breachedDike(const Geography &surface) {
  TideGate gate(surface.noise);
  auto stratum = gate.interval(-300, 0);
  check(stratum[0] > 200 && stratum[1] > stratum[0] + 55,
        "Dike has no supported roof");
  for (float x : {-300.f, 910.f}) {
    for (int z = -740; z <= 740; z += 4) {
      V3 d = gate.direction(x, float(z));
      double route = std::max(0.f, surface.ground(d)) + 18;
      check(gate.clear(d, route),
            "A monsoon rock window blocks the river route");
    }
  }
  FlightFrame frame;
  V3 d = gate.direction(-300, 0);
  auto floor = [&](V3 p) {
    auto bed = gate.intervalAt(p);
    float base = std::max(0.f, surface.ground(p));
    return bed[1] > bed[0] ? std::max(base, bed[1]) : base;
  };
  auto clear = [&](V3 p, double h) {
    return h >= std::max(0.f, surface.ground(p)) + eyeClearance - .01 &&
           gate.clear(p, h);
  };
  frame.place(d, 110., gate.across, 0.);
  advance(frame, 0., 0., 1900., floor, clear);
  check(frame.altitude > 200 && frame.altitude < stratum[0],
        "Climb penetrated the underside of a dike");
  frame.place(d, 2500., gate.across, 0.);
  for (int i = 0; i < 32; ++i)
    dolly(frame, -.42, floor, clear);
  check(std::abs(frame.altitude - floor(d) - eyeClearance) < .1,
        "Radial descent missed the exposed crest");
}
void preserveSurvey(const Geography &g) {
  for (int z = -15800; z <= 15800; z += 815)
    for (int x = -15800; x <= 15800; x += 1073) {
      float h = g.ground(patchDirection(x, z));
      check(std::abs(h - g.watershed.ground(float(x), float(z))) < .25f,
            "Survey altered under local overlay");
    }
}
// Retain all connected wet intervals on each successive cross section.
// This admits distributaries, gravel bars and lakes without picking a path
// from the generation formula or requiring a straight artificial thalweg.
template <typename Bed>
void traceEstuary(float begin, float end, float lateral, Bed bed) {
  constexpr int count = 1701, stride = 240, first = -290000;
  std::vector<bool> previous(count), current(count);
  int seed = int((lateral - first) / stride);
  for (int i = seed - 8; i <= seed + 8; ++i)
    previous[i] = true;
  float deepest = 0;
  for (float along = begin; along <= end; along += 460) {
    bool reached = false;
    deepest = 0;
    std::fill(current.begin(), current.end(), false);
    for (int i = 1; i < count - 1;) {
      int start = i;
      float depth = 0;
      bool fed = false;
      while (i < count - 1) {
        float h = bed(float(first + stride * i), along);
        if (h >= 0)
          break;
        depth = std::min(depth, h);
        fed = fed || previous[i] || previous[i - 1] || previous[i + 1];
        ++i;
      }
      if (fed) {
        std::fill(current.begin() + start, current.begin() + i, true);
        deepest = std::min(deepest, depth);
        reached = true;
      }
      ++i;
    }
    if (!reached)
      throw std::runtime_error("Tidal outlet blocked at " +
                               std::to_string(along));
    current.swap(previous);
  }
  check(deepest < -650.f, "Estuary ended in a shallow inland basin");
}

// Verify that the northern fjord gulf coastline carries real coast-scale
// headlands and coves rather than a smooth analytic sinusoidal arc.
void gulfBankIsNotAnalytic(const Geography &surface) {
  auto groundAt = [&](double xM, double zM) {
    double x = xM / radius, z = zM / radius;
    return surface.ground({float(std::sin(x)), float(std::cos(x) * std::cos(z)),
                           float(std::cos(x) * std::sin(z))});
  };
  for (int side : {-1, 1}) {
    std::vector<std::pair<double, double>> pts;
    for (double z = 120000.; z <= 300000.; z += 4000.) {
      // Scan outward from the channel centre until crossing sea level.
      double c = 2200. + 12500. * std::sin(z * 0.000033) + 0.085 * z +
                 44000. * geology::ease(138000.f, 349000.f, float(z)) *
                     std::sin(z * 0.000013);
      double prevX = c, prevH = groundAt(c, z);
      if (prevH >= 0.)
        continue;
      for (double off = 1500.; off <= 160000.; off += 1500.) {
        double x = c + side * off;
        double h = groundAt(x, z);
        if (h >= 0.) {
          double t = prevH / (prevH - h);
          pts.push_back({(z - 210000.) / 90000., prevX + t * (x - prevX)});
          break;
        }
        prevX = x;
        prevH = h;
      }
    }
    check(pts.size() >= 25, "Too few gulf shoreline samples");
    // Fit quadratic x(u) = a0 + a1*u + a2*u^2 via normal equations.
    double m[3][4]{};
    for (auto [u, x] : pts) {
      double b[3]{1., u, u * u};
      for (int r = 0; r < 3; ++r) {
        for (int k = 0; k < 3; ++k)
          m[r][k] += b[r] * b[k];
        m[r][3] += b[r] * x;
      }
    }
    for (int i = 0; i < 3; ++i) {
      for (int j = i + 1; j < 3; ++j) {
        double f = m[j][i] / m[i][i];
        for (int k = i; k < 4; ++k)
          m[j][k] -= f * m[i][k];
      }
    }
    double a[3]{};
    for (int i = 2; i >= 0; --i) {
      double s = m[i][3];
      for (int k = i + 1; k < 3; ++k)
        s -= m[i][k] * a[k];
      a[i] = s / m[i][i];
    }
    double sse = 0.;
    for (auto [u, x] : pts) {
      double err = x - (a[0] + a[1] * u + a[2] * u * u);
      sse += err * err;
    }
    double rms = std::sqrt(sse / pts.size());
    check(rms >= 1500., "Gulf bank coastline is too close to an analytic curve");
  }
}
} // namespace
int main(int argc, char **argv) {
  try {
    check(argc == 2, "Missing alpine relief raster");
    massif::load(argv[1]);
    watershed::Terrain survey;
    survey.bake();
    Geography surface(survey);
    continuousFaces(surface);
    biomeArea(surface);
    preserveSurvey(surface);
    breachedDike(surface);
    gulfBankIsNotAnalytic(surface);
    traceEstuary(
        15000, 465000, watershed::riverX(15000), [&](float u, float v) {
          float x = u / radius, z = v / radius;
          return surface.ground({std::sin(x), std::cos(x) * std::cos(z),
                                 std::cos(x) * std::sin(z)});
        });
    V3 c = jungleRegion(), e = unit(cross({0, 0, 1}, c)), n = cross(c, e);
    traceEstuary(0, 425000, 0, [&](float u, float v) {
      u /= radius;
      v /= radius;
      return surface.ground(c * std::sqrt(std::max(0.f, 1 - u * u - v * v)) +
                            e * u + n * v);
    });
    std::cout << "Six continuous cubed-sphere faces, biome acreage, surveyed "
                 "elevations and two ocean outlets\n";
  } catch (const std::exception &ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
