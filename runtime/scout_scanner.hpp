#pragma once
#include "planet_geography.hpp"
#include "planet_sites.hpp"
#include "scout_types.hpp"
#include "world_caves.hpp"
#include <functional>

namespace orbital_scout {

class SurveyScanner {
  using Axis = planet::Axis;
  SurveyScanState scan;
  std::array<bool, 11> hit{};
  Axis lastCarrier{};
  double age = 0;
  static constexpr double sweepSeconds = 3., highlightSeconds = 18.;

  static double length(Axis v) { return std::sqrt(planet::inner(v, v)); }
  static Axis carrierPosition(const ScoutTelemetry &t) {
    return t.position + planet::axis(unit(t.mothershipDirWorld)) *
                            (1000. * t.mothershipDistKm);
  }

  // Fraction of this step when a moving contact meets the expanding shell.
  // Solve |offset + u * motion| = radius + u * growth in planet-centred metres.
  static double crossing(Axis offset, Axis motion, double radius,
                         double growth) {
    const double a = planet::inner(motion, motion) - growth * growth;
    const double b = 2 * (planet::inner(offset, motion) - radius * growth);
    const double c = planet::inner(offset, offset) - radius * radius;
    if (c == 0)
      return 0;
    if (std::abs(a) < 1e-10)
      return b == 0 ? -1 : -c / b;
    const double d = b * b - 4 * a * c;
    if (d < 0)
      return -1;
    const double q = -.5 * (b + std::copysign(std::sqrt(d), b));
    const double r1 = q / a, r2 = q == 0 ? -1 : c / q;
    if (r1 >= 0 && r1 <= 1 && (r2 < 0 || r1 <= r2))
      return r1;
    return r2;
  }

public:
  // The default ASL values are surveyed against the shipped relief map.
  // A scene may supply its current floorAt for rebaked or edited terrain.
  explicit SurveyScanner(const std::function<double(V3)> &floorAt = {}) {
    auto add = [&](const char *name, const char *biome, V3 dir, double height,
                   int kind) {
      scan.contacts.push_back(
          {name, biome,
           planet::normalized(planet::axis(dir)) * (planet::radius + height),
           float(height), 0, 0, false, std::uint8_t(kind)});
    };
    auto ground = [&](const char *name, const char *biome, V3 dir, float height,
                      int kind) {
      add(name, biome, dir, floorAt ? floorAt(dir) : height, kind);
    };
    // Surface bookmarks from watershed::viewpoints; galleries use their actual
    // passage elevations so the marker stays inside the cave.
    ground("Brackwater Reach", "Brackwater watershed",
           planet::patchDirection(2350, 9900), 230.38f, 2);
    ground("Sporewater Basin", "Brackwater watershed",
           planet::patchDirection(1350, 2300), 31.41f, 2);
    const float lip = watershed::lowerFall;
    add("Undercut Falls", "Brackwater watershed",
        planet::patchDirection(watershed::riverX(lip), lip),
        watershed::level(lip), 2);
    const char *caveNames[] = {"Undercut Galleries", "Brackwater Sea Cave",
                               "Blue Ice Gate"};
    for (std::size_t i = 0; i < watershed::caves.size(); ++i) {
      V3 p = watershed::caves[i].center(.5f);
      add(caveNames[i], "Brackwater watershed",
          planet::patchDirection(p.x, p.z), p.y, 1);
    }
    auto region = [](V3 centre, float x, float z) {
      const V3 east = unit(cross({0, 0, 1}, centre)),
               north = cross(centre, east);
      return unit(centre + east * (x / planet::radius) +
                  north * (z / planet::radius));
    };
    ground("Monsoon Lowlands", "Monsoon lowlands",
           region(planet::jungleRegion(), 2350, 2020), 4.04f, 0);
    ground("Glass Dune Sea", "Arid plateau",
           region(planet::desertRegion(), -300, -2400), 362.04f, 0);
    ground("Rift Highlands", "Mountain belt",
           region(planet::mountainRegion(), 18620, 2220), -204.55f, 0);
    const auto &gate = planet::tideGateRun;
    ground(gate.name, "Monsoon lowlands",
           region(planet::jungleRegion(), gate.east, gate.north), -1.09f, 0);
    add("Orbital Mothership", "Orbit", {0, 1, 0}, 95000, 4);
  }

  void triggerPing(const ScoutTelemetry &t) {
    scan.pulseOrigin = t.position;
    age = 0;
    scan.pulseAge = scan.pulseRadiusM = 0;
    double altitude = std::clamp(t.altitudeASL / 60000., 0., 1.);
    scan.pulseMaxRadiusM =
        float(12000 + 168000 * altitude * altitude * (3 - 2 * altitude));
    scan.pulseActive = true;
    ++scan.pulseSeq;
    hit.fill(false);
    lastCarrier = carrierPosition(t);
  }

  void update(double dt, const ScoutTelemetry &t,
              const std::string &biomeName) {
    dt = std::max(0., dt);
    scan.currentBiome = biomeName;
    const Axis carrier = carrierPosition(t);
    const double startRadius = scan.pulseMaxRadiusM * (age / sweepSeconds);
    const double step = scan.pulseActive ? std::min(dt, sweepSeconds - age) : 0;
    age = std::min(sweepSeconds, age + step);
    const double endRadius = scan.pulseMaxRadiusM * (age / sweepSeconds);
    for (std::size_t i = 0; i < scan.contacts.size(); ++i) {
      auto &c = scan.contacts[i];
      const bool mobile = c.kind == 4;
      if (mobile) {
        c.position = carrier;
        c.elevationM = float(length(carrier) - planet::radius);
      }
      c.distanceM = float(length(c.position - t.position));
      c.signalStrength =
          float(std::max(0., c.signalStrength - dt / highlightSeconds));
      if (!scan.pulseActive || hit[i])
        continue;
      const Axis start = mobile ? lastCarrier : c.position;
      const Axis motion =
          mobile && dt > 0 ? (carrier - start) * (step / dt) : Axis{};
      const double u = crossing(start - scan.pulseOrigin, motion, startRadius,
                                endRadius - startRadius);
      if (u >= 0 && u <= 1) {
        c.discovered = hit[i] = true;
        c.signalStrength =
            float(std::max(0., 1 - (dt - u * step) / highlightSeconds));
      }
    }
    if (scan.pulseActive) {
      scan.pulseRadiusM = float(endRadius);
      scan.pulseAge = float(age);
      scan.pulseActive = age < sweepSeconds;
    }
    lastCarrier = carrier;
  }
  const SurveyScanState &state() const { return scan; }
};

} // namespace orbital_scout
