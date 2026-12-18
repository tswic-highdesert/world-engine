#pragma once
#include "planet_tide_gate.hpp"
#include "planet_tides_field.hpp"
#include "planet_weather_model.hpp"
#include <sstream>

namespace planet::tides {
inline const double &gravity = world.seed.surfaceGravity, &spin = world.spin;
struct MoonSpec {
  std::string name;
  double massRatio, radiusM, semiMajorM, eccentricity, inclination,
      ascendingNode, periapsisArg, meanAnomaly0, albedo, roughness;
  uint32_t surfaceSeed;
};
struct ResponseSite {
  Axis direction;
  double radiusM, gain, delayS, asymmetry;
  bool deriveFromTrunk = false, surveySquare = false;
};
struct BasinSpec {
  std::string name = "Tide Gate";
  Axis frameOrigin{}, along{}, across{}; // unit directions in planet frame
  std::array<float, 6> fault = TideGate::fault;
  double seawardSign = 1, regionRadiusM = 15000, sillBlendM = 150,
         riverInflow = 120, inletLength = 420, manning = .030,
         entryExitLoss = 1.5;
  std::vector<float> area, section, radius;
};
struct MoonSystem {
  std::vector<MoonSpec> moons;
  double lagRad = .05, gain = 1, maxAbsLevelM = 12;
  bool removePermanent = true;
  std::vector<ResponseSite> sites;
  std::vector<BasinSpec> basins;
};

inline Axis junglePoint(double u, double v) {
  Axis radial = axis(jungleRegion()),
       east = normalized(wedge({0, 0, 1}, radial));
  return normalized(
      radial * std::sqrt(1 - (u * u + v * v) / (double(radius) * radius)) +
      (east * u + wedge(radial, east) * v) * (1. / radius));
}
inline constexpr std::array<double, 4> trunkNorth{75000, 50000, 26000, 5800};
inline constexpr std::array<double, 4> stockGain{1.05, 1.12, 1.20, 1.25},
    stockDelay{0, 1700, 3300, 4800};
inline double trunkEast(double v) {
  return 3800 * std::sin(v * .000058) + 1700 * std::sin(v * .000141 - .8) +
         480 * std::sin(v * .00037) - .61 * std::max(0., v - 62000.);
}
inline MoonSystem heroMoons() {
  MoonSystem s;
  s.moons = {{"Wane", .012, 110000, 20. * radius, .045, 5.1 * pi / 180, .46,
              .21, .7, .13, .50, 712893},
             {"Ember", .0009, 45000, 9. * radius, .01, 1.5 * pi / 180, 1.7, .80,
              2.1, .19, .54, 991323}};
  if (!world.heroCoast) {
    // Equilibrium tides still use both orbiting bodies. The separate river
    // datum remains in the authored watershed, on every planet.
    s.sites.push_back({{0, 1, 0}, 17384, 0, 0, 0, false, true});
    return s;
  }
  for (int i = 0; i < 4; ++i) {
    double v = trunkNorth[i];
    s.sites.push_back({junglePoint(trunkEast(v), v), i == 3 ? 12000. : 14000.,
                       stockGain[i], stockDelay[i], .06 * i, true});
  }
  // The whole Brackwater survey square has its own river datum.
  s.sites.push_back({{0, 1, 0}, 17384, 0, 0, 0, false, true});
  BasinSpec b;
  Axis radial = axis(jungleRegion()),
       east = normalized(wedge({0, 0, 1}, radial)), north = wedge(radial, east);
  b.frameOrigin = junglePoint(2550, 5760);
  b.along = east * .96 + north * .28;
  b.across = north * .96 - east * .28;
  s.basins.push_back(b);
  return s;
}
inline MoonSystem singleMoon() {
  auto s = heroMoons();
  s.moons.resize(1);
  return s;
}
inline MoonSystem tyrantMoon() {
  auto s = singleMoon();
  s.moons[0] = {"Tyrant", .030, 160000, 12. * radius, .12, 8 * pi / 180,
                .62,      .44,  .7,     .16,          .49, 329511};
  return s;
}
inline MoonSystem noMoons() { return {}; }

inline std::string validate(const MoonSystem &s) {
  if (s.moons.size() > 4 || s.sites.size() > 7 || s.basins.size() > 2)
    return "MoonSystem exceeds GPU capacity";
  auto finite = [](std::initializer_list<double> v) {
    return std::all_of(v.begin(), v.end(),
                       [](double x) { return std::isfinite(x); });
  };
  if (!finite({s.gain, s.lagRad, s.maxAbsLevelM}) || s.gain < 0 ||
      s.maxAbsLevelM <= 0)
    return "Invalid global tide gain or clamp";
  for (const auto &m : s.moons) {
    double peri = m.semiMajorM * (1 - m.eccentricity);
    if (!finite({m.massRatio, m.radiusM, m.semiMajorM, m.eccentricity,
                 m.inclination, m.ascendingNode, m.periapsisArg, m.meanAnomaly0,
                 m.albedo, m.roughness}) ||
        m.massRatio <= 0 || m.eccentricity < 0 || m.eccentricity >= .95 ||
        m.semiMajorM < 4. * radius || peri < 3. * radius || m.radiusM <= 0 ||
        m.radiusM >= .25 * peri || m.albedo < .05 || m.albedo > .5 ||
        m.roughness < 0)
      return "Invalid orbit or surface for moon " + m.name;
  }
  auto unitAxis = [](Axis v) { return std::abs(inner(v, v) - 1) < 1e-5; };
  for (const auto &site : s.sites)
    if (!unitAxis(site.direction) ||
        !finite({site.radiusM, site.gain, site.delayS, site.asymmetry}) ||
        site.radiusM <= 0 ||
        (site.surveySquare &&
         (site.radiusM <= 15384 || site.direction.y < .999999)) ||
        site.gain < 0 || site.delayS < 0 || std::abs(site.asymmetry) > .24)
      return "Invalid coastal response site";
  for (const auto &b : s.basins) {
    if (!unitAxis(b.frameOrigin) || !unitAxis(b.along) || !unitAxis(b.across) ||
        std::abs(inner(b.along, b.across)) > 1e-5 ||
        !finite({b.regionRadiusM, b.sillBlendM, b.riverInflow, b.inletLength,
                 b.manning, b.entryExitLoss, b.seawardSign}) ||
        b.regionRadiusM <= 0 || b.sillBlendM <= 0 ||
        std::abs(b.seawardSign) != 1 || b.riverInflow < 0 ||
        b.inletLength <= 0 || b.entryExitLoss <= 0 || b.manning < 0 ||
        !std::all_of(
            b.fault.begin(), b.fault.end(),
            [](float x) { return std::isfinite(x); }))
      return "Invalid basin " + b.name;
    if (b.area.empty() && b.section.empty() && b.radius.empty())
      continue;
    for (auto table : {&b.area, &b.section, &b.radius})
      if (table->size() != 73 ||
          !std::all_of(table->begin(), table->end(),
                       [](float x) { return x >= 0 && std::isfinite(x); }))
        return "Invalid basin hydraulic table";
    if (*std::min_element(b.area.begin(), b.area.end()) <= 0)
      return "Basin storage must be positive";
  }
  return {};
}
// Informational only: the engine's surface gravity is deliberately high for
// this planet radius. Report densities and the fluid Roche limit in the same
// units as the orbital elements without imposing a realistic-density prior.
inline std::string debugSummary(const MoonSystem &s) {
  constexpr double newtonG = 6.67430e-11;
  double planetDensity = 3 * gravity / (4 * pi * newtonG * radius);
  std::ostringstream out;
  out << "Planet density " << planetDensity << " kg/m3";
  for (const auto &m : s.moons) {
    double density =
        planetDensity * m.massRatio * std::pow(radius / m.radiusM, 3);
    double roche = 2.44 * radius * std::cbrt(planetDensity / density);
    out << " | " << m.name << " density " << density << " kg/m3, periapsis "
        << m.semiMajorM * (1 - m.eccentricity) * .001
        << " km, fluid Roche limit " << roche * .001 << " km";
  }
  return out.str();
}
inline Axis rotateZ(Axis v, double a) {
  double c = std::cos(a), s = std::sin(a);
  return {c * v.x - s * v.y, s * v.x + c * v.y, v.z};
}
inline double meanMotion(const MoonSpec &m) {
  return std::sqrt(gravity * (radius / m.semiMajorM) * (radius / m.semiMajorM) *
                   (1 + m.massRatio) / m.semiMajorM);
}
inline double solveKepler(double mean, double e) {
  double E = e > .8 ? std::copysign(pi, mean) : mean + e * std::sin(mean);
  for (int i = 0; i < 12; ++i) {
    double d = (E - e * std::sin(E) - mean) / (1 - e * std::cos(E));
    E -= d;
    if (std::abs(d) < 1e-14)
      break;
  }
  return E;
}
struct MoonState {
  Axis position, direction;
  double distanceM;
  Axis velocity;
  double phaseAngle, illuminated;
  Axis east, north;
};
struct Orbit {
  const MoonSpec spec;
  double motion, minorRatio;
  Axis x, y, normal;
  double permanent;
  explicit Orbit(const MoonSpec &m)
      : spec(m), motion(meanMotion(m)),
        minorRatio(std::sqrt(1 - m.eccentricity * m.eccentricity)) {
    auto basis = [&](Axis v) {
      Axis p = rotateZ(v, m.periapsisArg);
      p = rotateZ(
          {p.x, p.y * std::cos(m.inclination), p.y * std::sin(m.inclination)},
          m.ascendingNode);
      return Axis{p.x, -p.y, -p.z};
    };
    x = basis({1, 0, 0});
    y = basis({0, 1, 0});
    normal = wedge(x, y);
    permanent = 0;
    for (int k = 0; k < 4096; ++k) {
      double E =
          solveKepler(weatherTau * ((k + .5) / 4096. - .5), m.eccentricity);
      double c = std::cos(E), s = std::sin(E), d = 1 - m.eccentricity * c;
      double z = (x.z * (c - m.eccentricity) + y.z * minorRatio * s) / d;
      permanent += height(m.semiMajorM * d) * (1.5 * z * z - .5) / 4096.;
    }
  }
  double height(double r) const {
    double q = radius / r;
    return spec.massRatio * radius * q * q * q;
  }
  struct Kinematics {
    Axis p, v;
    double r;
  };
  Kinematics evaluate(double t) const {
    double E =
        solveKepler(std::remainder(spec.meanAnomaly0 + motion * t, weatherTau),
                    spec.eccentricity);
    double c = std::cos(E), s = std::sin(E), d = 1 - spec.eccentricity * c,
           a = spec.semiMajorM;
    double phi = std::remainder(t, dayLength) * spin;
    Axis p =
        rotateZ((x * (c - spec.eccentricity) + y * (minorRatio * s)) * a, phi);
    Axis v = rotateZ((y * (minorRatio * c) - x * s) * (a * motion / d), phi) +
             wedge({0, 0, spin}, p);
    return {p, v, a * d};
  }
  MoonState state(double t) const {
    auto k = evaluate(t);
    Axis dir = k.p * (1 / k.r),
         north = rotateZ(normal, std::remainder(t, dayLength) * spin);
    double cs =
        std::clamp(-inner(dir, normalized(axis(sunDirection(t)))), -1., 1.);
    return {k.p,
            dir,
            k.r,
            k.v,
            std::acos(cs),
            .5 * (1 + cs),
            wedge(north, dir * (-1)),
            north};
  }
};
inline double lambertPhase(double phase) {
  return (std::sin(phase) + (pi - phase) * std::cos(phase)) / pi;
}
// Disc-integrated flux of the resolved moon's reflectance (Oren-Nayar and
// Lommel-Seeliger mixed 40:60, with a narrow opposition surge), normalised to
// one at full moon. Scene moonlight uses this law so the light a moon casts
// follows the brightness of the disc drawn in the sky. Without the surge it
// stays within 4% of the Lambert sphere; the surge alone makes a full moon
// 1.35 times brighter than a moon at 20 degrees of phase.
inline double regolithFlux(double phase, double roughness) {
  double variance = roughness * roughness, cosine = std::cos(phase);
  double a = 1 - .5 * variance / (variance + .33), b = .45 * variance / (variance + .09);
  constexpr int rings = 48, spokes = 96;
  double sum = 0;
  for (int r = 0; r < rings; ++r) {
    double rr = (r + .5) / rings, mu = std::sqrt(1 - rr), across = std::sqrt(rr) * std::sin(phase);
    for (int j = 0; j < spokes; ++j) {
      double mu0 = std::max(0., mu * cosine + across * std::cos((j + .5) * 2 * pi / spokes));
      if (mu0 <= 0)
        continue;
      double rough = a + b * std::max(0., cosine - mu * mu0) / std::max(mu, mu0);
      sum += .4 * mu0 * rough + .6 * 2 * mu0 / (mu + mu0);
    }
  }
  return sum / (rings * spokes) * (1 + .35 * std::exp(-phase / .05));
}
inline double regolithPhase(double phase, double roughness) {
  return regolithFlux(phase, roughness) / regolithFlux(0, roughness);
}
inline double planetshineRatio(double distance, double planetPhase) {
  double q = radius / distance;
  return .30 * (2. / 3) * q * q * lambertPhase(planetPhase);
}
struct Tensor {
  double xx = 0, xy = 0, xz = 0, yy = 0, yz = 0;
  void add(const Tensor &b, double k = 1) {
    xx += k * b.xx;
    xy += k * b.xy;
    xz += k * b.xz;
    yy += k * b.yy;
    yz += k * b.yz;
  }
  double level(Axis n) const {
    return shared::tensorLevel(n, shared::Double4{xx, xy, xz, yy}, yz);
  }
  Axis apply(Axis n) const {
    return {xx * n.x + xy * n.y + xz * n.z, xy * n.x + yy * n.y + yz * n.z,
            xz * n.x + yz * n.y - (xx + yy) * n.z};
  }
};
struct TideSignal {
  Tensor q, rate, accel;
};
inline Tensor symmetric(Axis a, Axis b, double tracePart) {
  return {a.x * b.x - tracePart, .5 * (a.x * b.y + b.x * a.y),
          .5 * (a.x * b.z + b.x * a.z), a.y * b.y - tracePart,
          .5 * (a.y * b.z + b.y * a.z)};
}
// Differentiate the traceless dyad twice for the rate of the coastal overtide.
inline TideSignal tideSignal(const Orbit &orbit, double t, double lag,
                             bool removePermanent) {
  auto k = orbit.evaluate(t);
  Axis p = rotateZ(k.p, -lag), v = rotateZ(k.v, -lag), u = p * (1 / k.r),
       omega{0, 0, spin};
  double radial = inner(u, v), f = radial / k.r, H = orbit.height(k.r);
  double ratio = orbit.spec.semiMajorM / k.r;
  Axis acceleration =
      p * (-orbit.motion * orbit.motion * ratio * ratio * ratio) +
      wedge(omega, v) * 2 - wedge(omega, wedge(omega, p));
  Axis du = (v - u * radial) * (1 / k.r);
  double radialAccel = inner(du, v) + inner(u, acceleration);
  Axis ddu = (acceleration - u * radialAccel) * (1 / k.r) - du * (2 * f);
  double dh = -3 * H * f, ddh = H * (12 * f * f - 3 * radialAccel / k.r);
  Tensor shape = symmetric(u, u, 1. / 3), dshape = symmetric(u, du, 0);
  TideSignal out;
  out.q.add(shape, 1.5 * H);
  if (removePermanent)
    out.q.add({-.5, 0, 0, -.5, 0}, -orbit.permanent);
  out.rate.add(shape, 1.5 * dh);
  out.rate.add(dshape, 3 * H);
  out.accel.add(shape, 1.5 * ddh);
  out.accel.add(dshape, 6 * dh);
  out.accel.add(symmetric(du, du, 0), 3 * H);
  out.accel.add(symmetric(u, ddu, 0), 3 * H);
  return out;
}
} // namespace planet::tides
