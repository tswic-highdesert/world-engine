#pragma once
#include "planet_frame.hpp"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <tuple>

namespace planet::outpost {

// Degrees on the same globe as weather and ocean: +Z north, +X at (0,0),
// increasing longitude toward +Y. Heading increases from north toward east.
struct Pose {
  double latitudeDeg = 0, longitudeDeg = 0, altitudeOffset = 0;
  double headingDeg = 0, scale = 1;
};
struct Ellipse {
  // Core semiaxes in metres before uniform scale. Both grow by the same
  // fraction through the shoulder, giving two concentric similar ellipses.
  double halfLength = 10, halfWidth = 6, shoulder = .35;
};
enum class StampKind { FlattenPad, GradeRamp, CarveTrench };
struct Stamp {
  std::string id;
  StampKind kind = StampKind::FlattenPad;
  Pose pose;
  Ellipse footprint;
  // Pads and ramps target native centre height plus altitudeOffset. A ramp
  // adds grade (rise/run) times signed forward distance in metres. A trench
  // cuts depth * scale - altitudeOffset metres below the incoming surface.
  // Parameters unused by the selected operation must be zero.
  double grade = 0, depth = 0;
};
// A structure clears its foundation and modifies soil around the apron. Pair
// it with a terrain stamp when the design also calls for earthworks.
struct Structure {
  std::string id, asset;
  Pose pose;
  Ellipse footprint;
  bool snapNormal = false;
};
struct Manifest {
  uint32_t version = 1;
  uint64_t seed = 0;
  std::string worldLock;         // Canonical WorldSeed JSON for version 2 layouts.
  std::string stripMineManifest; // Optional hosted StripMineManifest path or ID.
  std::vector<Stamp> stamps;
  std::vector<Structure> structures;
};

inline bool operator==(const Pose &a, const Pose &b) {
  return std::tie(a.latitudeDeg, a.longitudeDeg, a.altitudeOffset, a.headingDeg,
                  a.scale) == std::tie(b.latitudeDeg, b.longitudeDeg,
                                       b.altitudeOffset, b.headingDeg, b.scale);
}
inline bool operator==(const Ellipse &a, const Ellipse &b) {
  return std::tie(a.halfLength, a.halfWidth, a.shoulder) ==
         std::tie(b.halfLength, b.halfWidth, b.shoulder);
}
inline bool operator==(const Stamp &a, const Stamp &b) {
  return std::tie(a.id, a.kind, a.pose, a.footprint, a.grade, a.depth) ==
         std::tie(b.id, b.kind, b.pose, b.footprint, b.grade, b.depth);
}
inline bool operator==(const Structure &a, const Structure &b) {
  return std::tie(a.id, a.asset, a.pose, a.footprint, a.snapNormal) ==
         std::tie(b.id, b.asset, b.pose, b.footprint, b.snapNormal);
}
inline bool operator==(const Manifest &a, const Manifest &b) {
  return std::tie(a.version, a.seed, a.worldLock, a.stripMineManifest,
                  a.stamps, a.structures) ==
         std::tie(b.version, b.seed, b.worldLock, b.stripMineManifest,
                  b.stamps, b.structures);
}

struct Frame {
  Axis up, forward, right;
};
inline Frame frame(const Pose &p) {
  constexpr double radians = pi / 180.;
  double lat = p.latitudeDeg * radians, lon = p.longitudeDeg * radians;
  double h = std::remainder(p.headingDeg, 360.) * radians;
  double cl = std::abs(p.latitudeDeg) == 90. ? 0. : std::cos(lat);
  double sl = std::sin(lat), cx = std::cos(lon), sy = std::sin(lon);
  Axis north{-sl * cx, -sl * sy, cl}, east{-sy, cx, 0};
  return {{cl * cx, cl * sy, sl},
          north * std::cos(h) + east * std::sin(h),
          east * std::cos(h) - north * std::sin(h)};
}
// Nonzero radial vector. At an exact pole choose the Greenwich meridian.
inline Pose location(Axis d) {
  double xy = std::hypot(d.x, d.y);
  return {std::atan2(d.z, xy) * (180. / pi),
          xy == 0. ? 0. : std::atan2(d.y, d.x) * (180. / pi)};
}
inline Axis offset(const Frame &f, double forwardMetres, double rightMetres) {
  double distance = std::hypot(forwardMetres, rightMetres);
  if (distance == 0.)
    return f.up;
  double angle = distance / radius;
  Axis tangent = f.forward * forwardMetres + f.right * rightMetres;
  return normalized(f.up * std::cos(angle) +
                    tangent * (std::sin(angle) / distance));
}
struct Coordinates {
  double forward, right;
};
// Logarithmic map, inverse of offset inside the open antipodal disk.
// Subtract the centre before projection to preserve submillimetre offsets.
inline Coordinates coordinates(const Frame &f, Axis direction) {
  Axis delta = direction - f.up;
  double x = inner(delta, f.forward), y = inner(delta, f.right);
  double sine = std::hypot(x, y);
  if (sine == 0.)
    return {0., 0.};
  double factor = radius * (std::atan2(sine, inner(direction, f.up)) / sine);
  return {x * factor, y * factor};
}

struct PreparedFootprint {
  std::string id, asset;
  std::optional<StampKind> kind; // absent for a structure
  Pose pose;
  Frame frame;
  double halfLength, halfWidth,
      shoulder; // scaled core in metres; shoulder fraction
  double outerRadius,
      outerChord2; // conservative cap in metres and squared unit chord
  double anchorHeight, grade, cutDepth;
  bool snapNormal = false;
};
inline bool operator==(const PreparedFootprint &a, const PreparedFootprint &b) {
  // The frame and bounding cap are deterministic functions of these fields.
  return std::tie(a.id, a.asset, a.kind, a.pose, a.halfLength, a.halfWidth,
                  a.shoulder, a.anchorHeight, a.grade, a.cutDepth,
                  a.snapNormal) ==
         std::tie(b.id, b.asset, b.kind, b.pose, b.halfLength, b.halfWidth,
                  b.shoulder, b.anchorHeight, b.grade, b.cutDepth,
                  b.snapNormal);
}
inline bool operator!=(const PreparedFootprint &a, const PreparedFootprint &b) {
  return !(a == b);
}

struct Effect {
  double height, drainageDelta = 0, soilDepthDelta = 0, screeDelta = 0;
  bool cleared = false;
};
struct PreparedOverlay {
  // prepare() assigns a stable bytewise ID order; later IDs act on the
  // preceding height. Anchors always sample the original seed terrain.
  std::vector<PreparedFootprint> footprints;

  Effect evaluate(Axis unitDirection, double nativeHeight) const {
    Effect effect{nativeHeight};
    for (const PreparedFootprint &p : footprints) {
      Axis delta = unitDirection - p.frame.up;
      if (inner(delta, delta) > p.outerChord2)
        continue;
      Coordinates xy = coordinates(p.frame, unitDirection);
      double r = std::hypot(xy.forward / p.halfLength, xy.right / p.halfWidth);
      if (r >= 1. + p.shoulder)
        continue;
      bool core = r <= 1.;
      double t = core ? 1. : (1. + p.shoulder - r) / p.shoulder;
      double w = t * t * t * (t * (6. * t - 15.) + 10.);
      double rim = 4. * w * (1. - w);
      effect.cleared |= core;
      // Foundations compact the interior soil. Excavated spoil accumulates
      // on the shoulder, which remains available for natural undergrowth.
      effect.soilDepthDelta += -.32 * w + .12 * rim;
      effect.screeDelta += .55 * rim;
      double drainage = -.18;
      if (p.kind == StampKind::CarveTrench) {
        effect.height -= p.cutDepth * w;
        drainage = .35;
      } else if (p.kind) {
        double target = p.anchorHeight + p.grade * xy.forward;
        effect.height =
            core ? target : effect.height + (target - effect.height) * w;
        if (p.kind == StampKind::GradeRamp)
          drainage = -.10;
      }
      effect.drainageDelta += drainage * w + .20 * rim;
    }
    return effect;
  }
};

// Failed operations preserve the caller's previous manifest, overlay or file.
// Save writes a same-directory temporary and atomically replaces the target.
// The file stores author order; evaluation order is independent of storage
// order.
bool matchesWorld(const Manifest &manifest, const WorldSeed &selected);
bool validate(const Manifest &manifest, std::string &error);
// During startup the world may not be locked yet. A missing radius uses
// the world recorded in the layout.
bool load(const std::filesystem::path &path, Manifest &manifest,
          std::string &error, std::optional<double> worldRadius = radius);
bool save(const std::filesystem::path &path, const Manifest &manifest,
          std::string &error);
using NativeGround = std::function<double(Axis)>;
bool prepare(const Manifest &manifest, const NativeGround &nativeGround,
             PreparedOverlay &overlay, std::string &error);

} // namespace planet::outpost
