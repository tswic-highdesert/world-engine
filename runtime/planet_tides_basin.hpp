#pragma once
#include "planet_tides_orbit.hpp"
#include <mutex>
#include <queue>

namespace planet::tides {
// Survey cross-sections normal to the trunk. Hydraulic depth is wetted area
// divided by free-surface width. The centreline can cross a dry mid-channel
// bar; use the nearest wet sounding there.
struct ChannelSection {
  double width, depth;
};
inline ChannelSection trunkSection(const Geography &geo, double north) {
  constexpr double dx = 50;
  double east = trunkEast(north),
         slope = (trunkEast(north + 1) - trunkEast(north - 1)) * .5;
  double ex = 1 / std::hypot(1., slope), nz = -slope * ex;
  auto sounding = [&](double x) {
    return -double(geo.elevation(junglePoint(east + ex * x, north + nz * x)));
  };
  double centre = 0, h = sounding(0);
  for (int i = 1; h <= 0 && i <= 20; ++i) {
    for (int sign : {-1, 1}) {
      centre = i * sign * dx;
      h = sounding(centre);
      if (h > 0)
        break;
    }
  }
  if (h <= 0)
    return {};
  double area = dx * h, width = dx;
  for (int sign : {-1, 1})
    for (int i = 1; i < 600; ++i) {
      double d = sounding(centre + sign * i * dx);
      if (d <= 0)
        break;
      area += dx * d;
      width += dx;
    }
  return {width, area / width};
}
struct TrunkResponse {
  double gain, delay;
};
inline std::array<TrunkResponse, 4> surveyTrunk(const Geography &geo) {
  std::array<TrunkResponse, 4> result{};
  auto mouth = trunkSection(geo, trunkNorth[0]), prev = mouth;
  if (mouth.depth <= 0)
    throw std::runtime_error("No submerged trunk at estuary mouth");
  double v = trunkNorth[0], delay = 0, loss = 0;
  for (size_t i = 0; i < trunkNorth.size(); ++i) {
    while (v > trunkNorth[i]) {
      double next = std::max(v - 1000, trunkNorth[i]);
      auto section = trunkSection(geo, next);
      if (section.depth <= 0)
        section = prev;
      double length = std::hypot(next - v, trunkEast(next) - trunkEast(v));
      double d = .5 * (prev.depth + section.depth),
             dt = length / std::sqrt(gravity * d);
      // Linearised Manning drag for a unit-height incident long wave.
      constexpr double manning = .030;
      double velocity = std::sqrt(gravity / d);
      loss += .5 * gravity * manning * manning * velocity * dt /
              std::pow(d, 4. / 3);
      delay += dt;
      prev = section;
      v = next;
    }
    result[i] = {stockGain[0] * std::sqrt(mouth.width / prev.width) *
                     std::pow(mouth.depth / prev.depth, .25) * std::exp(-loss),
                 delay};
  }
  return result;
}
inline void prepareTrunk(MoonSystem &system, const Geography &geo) {
  for (auto &site : system.sites) {
    if (!site.deriveFromTrunk)
      continue;
    site.deriveFromTrunk = false; // freeze the resolved values in saved seeds
    for (size_t i = 0; i < trunkNorth.size(); ++i) {
      Axis d =
          junglePoint(trunkEast(trunkNorth[i]), trunkNorth[i]) - site.direction;
      if (inner(d, d) > 1e-16)
        continue;
      static const auto stock = std::async(std::launch::async, [&] {
                                  return surveyTrunk(geo);
                                }).get();
      if (site.gain == stockGain[i])
        site.gain = stock[i].gain;
      if (site.delayS == stockDelay[i])
        site.delayS = stock[i].delay;
      break;
    }
  }
}
inline double smoothFraction(double v) {
  double f = std::clamp(v, 0., 1.);
  return f * f * (3 - 2 * f);
}
inline double basinFault(const BasinSpec &b, double x) {
  const auto &f = b.fault;
  return f[0] * std::sin(x * f[1] + f[2]) + f[3] * std::sin(x * f[4]) +
         f[5] * x;
}
inline double basinWeight(const BasinSpec &b, Axis n) {
  Axis p = (n - b.frameOrigin) * radius;
  double distance = std::sqrt(inner(p, p));
  if (distance >= b.regionRadiusM)
    return 0;
  double x = inner(p, b.along), z = inner(p, b.across);
  return smoothFraction((b.regionRadiusM - distance) / 1000) *
         smoothFraction(.5 -
                        b.seawardSign * (z - basinFault(b, x)) / b.sillBlendM);
}
inline double tableAt(const std::vector<float> &table, double level) {
  double u = std::clamp((level + 4) * 4, 0., 72.);
  auto i = std::min(71, int(u));
  return table[i] + (u - i) * (table[i + 1] - table[i]);
}
inline double inletFlux(const BasinSpec &b, double sea, double level) {
  double head = sea - level, hydraulic = tableAt(b.radius, level);
  if (hydraulic <= 0)
    return 0;
  double loss = b.entryExitLoss + 8 * gravity * b.manning * b.manning *
                                      b.inletLength /
                                      (std::cbrt(hydraulic) * hydraulic);
  return tableAt(b.section, level) * std::sqrt(2 * gravity / loss) * head /
         std::sqrt(std::abs(head) + .001);
}
inline double basinRate(const BasinSpec &b, double sea, double level) {
  return (inletFlux(b, sea, level) + b.riverInflow) / tableAt(b.area, level);
}
inline double basinStep(const BasinSpec &b, double level, double dt,
                        double start, double middle, double end) {
  double a = basinRate(b, start, level),
         c = basinRate(b, middle, level + .5 * dt * a),
         d = basinRate(b, middle, level + .5 * dt * c),
         e = basinRate(b, end, level + dt * d);
  return level + (dt / 6) * (a + 2 * c + 2 * d + e);
}
struct BasinTables {
  std::vector<float> area, section, radius;
};
inline BasinTables surveyBasin(const BasinSpec &b, const Geography &geo,
                               const TideGate &gate) {
  // Project through the true radial normal of the gate's tangent plane.
  Axis radial = normalized(wedge(b.along, b.across));
  if (inner(radial, b.frameOrigin) < 0)
    radial = radial * (-1);
  Axis origin = b.frameOrigin - radial * inner(radial, b.frameOrigin);
  auto direction = [&](double x, double z) {
    Axis plane = origin + (b.along * x + b.across * z) * (1. / planet::radius);
    return plane + radial * std::sqrt(std::max(0., 1 - inner(plane, plane)));
  };
  // Priority flood finds the lowest connecting sill for each cell. This
  // excludes disconnected pools at each level, including behind low levees.
  double cell = std::max(100., b.regionRadiusM / 200.);
  int half = int(std::ceil(b.regionRadiusM / cell)), side = 2 * half + 1;
  std::vector<float> beds(side * side, 1000.f), spill(beds);
  using Entry = std::pair<float, int>;
  std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> queue;
  for (int j = -half; j <= half; ++j)
    for (int i = -half; i <= half; ++i) {
      double x = i * cell, z = j * cell,
             dz = b.seawardSign * (z - basinFault(b, x));
      if (x * x + z * z > b.regionRadiusM * b.regionRadiusM || dz > 0)
        continue;
      int k = (j + half) * side + i + half;
      Axis n = direction(x, z);
      auto roof = gate.intervalAt(n.render());
      float h = geo.elevation(n);
      if (roof[1] > roof[0] && roof[0] <= h)
        h = std::max(h, roof[1]);
      if (h >= 14)
        continue;
      beds[k] = h;
      if (dz >= -cell && roof[1] > roof[0] && roof[0] > h) {
        spill[k] = h;
        queue.emplace(h, k);
      }
    }
  while (!queue.empty()) {
    auto [h, k] = queue.top();
    queue.pop();
    if (spill[k] != h)
      continue;
    for (int d : {-1, 1, -side, side}) {
      int q = k + d;
      if (q < 0 || q >= side * side || (d == -1 && k % side == 0) ||
          (d == 1 && q % side == 0))
        continue;
      float next = std::max(h, beds[q]);
      if (next < 14 && next < spill[q]) {
        spill[q] = next;
        queue.emplace(next, q);
      }
    }
  }
  std::sort(spill.begin(), spill.end());
  BasinTables out;
  for (int i = 0; i < 73; ++i) {
    double level = -4 + .25 * i;
    auto wet =
        std::lower_bound(spill.begin(), spill.end(), level) - spill.begin();
    if (!wet)
      throw std::invalid_argument("No connected storage in basin " + b.name);
    out.area.push_back(float(wet * cell * cell));
  }
  out.section.assign(73, 0);
  out.radius.assign(73, 0);
  std::array<double, 73> perimeter{};
  for (float x = -TideGate::halfX + 6; x < TideGate::halfX; x += 12) {
    Axis n = direction(x, basinFault(b, x));
    double bed = geo.elevation(n);
    auto contact = gate.intervalAt(n.render());
    if (contact[1] <= contact[0])
      continue;
    for (int i = 0; i < 73; ++i) {
      double level = -4 + .25 * i,
             depth = std::min(level, double(contact[0])) - bed;
      if (depth <= 0)
        continue;
      out.section[i] += float(depth * 12);
      perimeter[i] += level >= contact[0]
                          ? 24
                          : 12; // include the soffit in pressurised sections
    }
  }
  for (int i = 0; i < 73; ++i)
    if (perimeter[i] > 0)
      out.radius[i] = float(out.section[i] / perimeter[i]);
  return out;
}
inline void prepareBasin(BasinSpec &b, const Geography &geo,
                         const TideGate &gate) {
  if (!b.area.empty())
    return;
  // Gate rock and monsoon terrain use the engine's fixed geography seed.
  // Share the expensive stock survey between systems. Authored basins with
  // different frames or extents are surveyed independently.
  static const auto stockBasins = heroMoons().basins;
  auto same = [](Axis a, Axis c) { return inner(a - c, a - c) < 1e-20; };
  const auto &stock = stockBasins.empty() ? b : stockBasins.front();
  bool standard = !stockBasins.empty() && same(stock.frameOrigin, b.frameOrigin) &&
                  same(stock.along, b.along) && same(stock.across, b.across) &&
                  stock.fault == b.fault &&
                  stock.regionRadiusM == b.regionRadiusM &&
                  stock.seawardSign == b.seawardSign;
  auto build = [&] {
    return std::async(std::launch::async,
                      [&] { return surveyBasin(b, geo, gate); })
        .get();
  };
  BasinTables tables;
  if (standard) {
    static const BasinTables cached = build();
    tables = cached;
  } else
    tables = build();
  b.area = std::move(tables.area);
  b.section = std::move(tables.section);
  b.radius = std::move(tables.radius);
}
struct Stage {
  double level = 0, rate = 0;
};
inline Stage hermite(Stage a, Stage b, double f, double dt) {
  if (dt == 0)
    return a;
  double v = b.level - a.level, p = 3 * v - dt * (2 * a.rate + b.rate),
         q = dt * (a.rate + b.rate) - 2 * v;
  return {a.level + f * (dt * a.rate + f * (p + q * f)),
          a.rate + f * (2 * p + 3 * q * f) / dt};
}
} // namespace planet::tides
