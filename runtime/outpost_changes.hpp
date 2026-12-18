#pragma once
#include "outpost_stamps.hpp"

namespace planet::outpost {

inline bool capOverlap(Axis origin, Axis query, double reachM) {
  Axis delta = (origin - query) * double(radius);
  return inner(delta, delta) <= reachM * reachM;
}

struct Change {
  uint64_t revision;
  Axis centre;
  double radiusM;
  Axis forward{}, right{};
  double lengthM = 0., widthM = 0.; // outer ellipse; zero for a stone's circular skirt

  bool intersects(Axis direction, double reachM) const {
    if (!capOverlap(centre, direction, radiusM + reachM)) return false;
    if (lengthM == 0.) return true;

    // The log chart stretches a transverse geodesic by theta/sin(theta).
    // Bound that stretch along any path from the ellipse to the cell.
    // Some cache callers supply chord radii, so convert the reach to arc.
    double arc = 2. * radius * std::asin(std::min(1., reachM / (2. * radius)));
    double theta = (radiusM + arc) / radius;
    if (theta >= pi) return true;
    double halo = arc * (theta > 1e-7 ? theta / std::sin(theta) : 1.00000000000001);
    Coordinates xy = coordinates({centre, forward, right}, direction);
    double x = std::abs(xy.forward), y = std::abs(xy.right);
    if (x > lengthM + halo || y > widthM + halo) return false;
    double u = x / lengthM, v = y / widthM, r = std::hypot(u, v);
    if (r <= 1.) return true;
    // The tangent at (x/r,y/r) supports this convex ellipse. A cell
    // beyond the tangent by more than its reach cannot sample this edit.
    return r * (r - 1.) <= halo * std::hypot(u / lengthM, v / widthM);
  }
};

struct Changes {
  uint64_t revision = 0;
  std::vector<Change> history;

  // Consumers may skip several edits between frames. Give each one both
  // ends of every intervening move, including the last removal.
  std::vector<Change> difference(const PreparedOverlay &before,
                                 const PreparedOverlay &after) const {
    auto a = before.footprints.begin(), b = after.footprints.begin();
    std::vector<Change> changed;
    auto mark = [&](const PreparedFootprint &p) {
      double outer = 1. + p.shoulder;
      changed.push_back({revision + 1, p.frame.up, p.outerRadius, p.frame.forward,
                         p.frame.right, outer * p.halfLength, outer * p.halfWidth});
    };
    while (a != before.footprints.end() || b != after.footprints.end()) {
      if (b == after.footprints.end() ||
          (a != before.footprints.end() && a->id < b->id)) {
        mark(*a++);
      } else if (a == before.footprints.end() || b->id < a->id) {
        mark(*b++);
      } else {
        if (*a != *b) {
          mark(*a);
          if (a->pose.latitudeDeg != b->pose.latitudeDeg ||
              a->pose.longitudeDeg != b->pose.longitudeDeg ||
              a->pose.headingDeg != b->pose.headingDeg ||
              a->halfLength != b->halfLength || a->halfWidth != b->halfWidth ||
              a->shoulder != b->shoulder)
            mark(*b);
        }
        ++a;
        ++b;
      }
    }
    return changed;
  }
};

struct Ecology {
  bool cleared;
  double drainage, soil, scree;
};

inline bool intersectsFoundation(const PreparedFootprint &p, Axis d,
                                 double reach) {
  if (!capOverlap(p.frame.up, d, std::max(p.halfLength, p.halfWidth) + reach))
    return false;
  auto xy = coordinates(p.frame, d);
  double a = p.halfLength, b = p.halfWidth;
  double x = std::abs(xy.forward), y = std::abs(xy.right);
  if (std::hypot(x / a, y / b) <= 1.)
    return true;
  if (reach <= 0.)
    return false;
  // Find the nearest point on the core ellipse in its geodesic chart.
  // The Lagrange multiplier is nonnegative outside the core.
  double aa = a * a, bb = b * b, lo = 0., hi = a * x + b * y;
  for (int i = 0; i < 48; ++i) {
    double mid = .5 * (hi + lo);
    if (std::hypot(a * x / (aa + mid), b * y / (bb + mid)) > 1.)
      lo = mid;
    else
      hi = mid;
  }
  Axis edge = offset(p.frame, std::copysign(aa * x / (aa + hi), xy.forward),
                     std::copysign(bb * y / (bb + hi), xy.right));
  return capOverlap(edge, d, reach);
}

} // namespace planet::outpost
