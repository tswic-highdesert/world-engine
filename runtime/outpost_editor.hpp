#pragma once
#include "outpost_stamps.hpp"
#include <variant>

namespace planet::outpost {

struct SurfacePose {
  Axis position, normal, forward, right;
  double scale;
};

inline SurfacePose snap(const Pose &pose, const NativeGround &ground,
                        double spacing = .5) {
  if (!(spacing > 0.) || !std::isfinite(spacing))
    throw std::invalid_argument("Surface normal spacing must be positive");
  Frame f = frame(pose);
  auto point = [&](Axis up) { return up * (double(radius) + ground(up)); };
  Axis along = point(offset(f, spacing, 0)) - point(offset(f, -spacing, 0));
  Axis across = point(offset(f, 0, spacing)) - point(offset(f, 0, -spacing));
  Axis normal = normalized(wedge(across, along));
  Axis forward = normalized(along);
  return {point(f.up) + f.up * pose.altitudeOffset, normal, forward,
          normalized(wedge(forward, normal)), pose.scale};
}

// Construct a camera ray without narrowing the orbital navigation basis.
inline Axis cameraRay(const FlightFrame &camera, double x, double y,
                      double aspect, double fov, double yaw = 0.,
                      double pitch = 0., double roll = 0.) {
  Axis right = camera.starboard();
  Axis forward = camera.heading * std::cos(camera.pitch) +
                 camera.radial * std::sin(camera.pitch);
  Axis up = normalized(wedge(right, forward));
  if (yaw != 0. || pitch != 0. || roll != 0.) {
    forward = normalized(forward + right * yaw + up * pitch);
    Axis level = normalized(wedge(forward, up)), over = wedge(level, forward);
    right = level * std::cos(roll) - over * std::sin(roll);
    up = over * std::cos(roll) + level * std::sin(roll);
  }
  double tangent = std::tan(.5 * fov);
  return normalized(forward + right * (x * tangent * aspect) +
                    up * (y * tangent));
}

struct GroundHit {
  double distance;
  Axis direction, position;
};

// Bracket the first surface crossing inside the relief envelope, including
// the near limb. probeM sets the smallest resolvable ridge along the ray.
// Only the two thin shell intervals need sampling on a through-planet ray.
inline std::optional<GroundHit> pick(Axis origin, Axis ray,
                                     const NativeGround &ground,
                                     double minHeight, double maxHeight,
                                     double probeM = 2.) {
  const double outer = double(radius) + maxHeight,
               innerR = double(radius) + minHeight;
  double rayLength = std::hypot(ray.x, ray.y, ray.z);
  if (!(rayLength > 0. && std::isfinite(rayLength) && innerR > 0. &&
        outer >= innerR && std::isfinite(outer) && probeM > 0. &&
        std::isfinite(probeM)))
    return {};
  ray = ray * (1. / rayLength);
  double closest = -inner(origin, ray);
  Axis cross = wedge(origin, ray);
  double impact = std::hypot(cross.x, cross.y, cross.z);
  if (!(impact <= outer) || !std::isfinite(closest))
    return {};
  double outerHalf = std::sqrt((outer - impact) * (outer + impact));
  double innerHalf =
      impact < innerR ? std::sqrt((innerR - impact) * (innerR + impact)) : 0.;
  auto probe = [&](double t) {
    Axis pos = origin + ray * t;
    double r = std::sqrt(inner(pos, pos));
    return r - double(radius) - ground(pos * (1. / r));
  };
  auto hit = [&](double t) {
    Axis pos = origin + ray * t;
    return GroundHit{t, normalized(pos), pos};
  };
  auto search = [&](double start, double end) -> std::optional<GroundHit> {
    start = std::max(0., start);
    if (end < start)
      return {};
    double t = start, value = probe(t);
    constexpr double epsilon = 1.e-8;
    if (std::abs(value) <= epsilon)
      return hit(t);
    while (t < end) {
      double next = std::min(t + probeM, end);
      if (next <= t)
        break;
      double sample = probe(next);
      if (std::abs(sample) <= epsilon)
        return hit(next);
      if ((sample < 0.) != (value < 0.)) {
        double lo = t, hi = next;
        for (int i = 0; i < 56 && hi - lo > epsilon; ++i) {
          double mid = lo + .5 * (hi - lo);
          if ((probe(mid) < 0.) == (value < 0.))
            lo = mid;
          else
            hi = mid;
        }
        return hit(.5 * (lo + hi));
      }
      t = next;
      value = sample;
    }
    return {};
  };
  auto near = search(closest - outerHalf, closest - innerHalf);
  return near ? near : search(closest + innerHalf, closest + outerHalf);
}

// Commands keep one record and its authoring index. Applying or replaying a
// command publishes the whole validated diff atomically to its terrain owner.
class Editor {
public:
  using Record = std::variant<Stamp, Structure>;
  using Publish = std::function<bool(const Manifest &, std::string &)>;

private:
  struct Command {
    size_t index;
    std::optional<Record> before, after;
  };
  Manifest current;
  Publish publish;
  std::vector<Command> history;
  size_t cursor = 0;

  std::optional<Command> find(const std::string &id) const {
    for (size_t i = 0; i < current.stamps.size(); ++i)
      if (current.stamps[i].id == id)
        return Command{i, current.stamps[i], {}};
    for (size_t i = 0; i < current.structures.size(); ++i)
      if (current.structures[i].id == id)
        return Command{i, current.structures[i], {}};
    return {};
  }
  bool apply(const Command &cmd, bool reverse, std::string &error) {
    const auto &old = reverse ? cmd.after : cmd.before;
    const auto &next = reverse ? cmd.before : cmd.after;
    Manifest candidate = current;
    auto update = [&](auto &records) {
      using T = typename std::decay_t<decltype(records)>::value_type;
      auto it = records.begin() + cmd.index;
      if (!old)
        records.insert(it, std::get<T>(*next));
      else if (!next)
        records.erase(it);
      else
        *it = std::get<T>(*next);
    };
    if (std::holds_alternative<Stamp>(next ? *next : *old))
      update(candidate.stamps);
    else
      update(candidate.structures);
    if (!validate(candidate, error) || (publish && !publish(candidate, error)))
      return false;
    current = std::move(candidate);
    return true;
  }
  bool execute(Command cmd, std::string &error) {
    history.reserve(cursor + 1);
    if (!apply(cmd, false, error))
      return false;
    history.erase(history.begin() + cursor, history.end());
    history.push_back(std::move(cmd));
    ++cursor;
    return true;
  }
  template <class F>
  bool transform(const std::string &id, F update, std::string &error) {
    auto cmd = find(id);
    if (!cmd) {
      error = "Unknown outpost ID: " + id;
      return false;
    }
    Record changed = cmd->before.value();
    std::visit([&](auto &entry) { update(entry.pose); }, changed);
    if (cmd->before.value() == changed) {
      error.clear();
      return true;
    }
    cmd->after.emplace(std::move(changed));
    return execute(std::move(*cmd), error);
  }

public:
  explicit Editor(Manifest initial, Publish output = {})
      : current(std::move(initial)), publish(std::move(output)) {
    std::string error;
    if (!validate(current, error) || (publish && !publish(current, error)))
      throw std::invalid_argument(error);
  }
  const Manifest &manifest() const { return current; }
  // Return transforms in manifest order; asset identifiers remain owned by
  // the document so headless placement needs no model or GL context.
  std::vector<SurfacePose>
  structureTransforms(const NativeGround &height) const {
    std::vector<SurfacePose> placed;
    placed.reserve(current.structures.size());
    for (const auto &structure : current.structures)
      placed.push_back(snap(structure.pose, height));
    return placed;
  }
  bool place(Record entry, std::string &error) {
    size_t idx = std::holds_alternative<Stamp>(entry)
                     ? current.stamps.size()
                     : current.structures.size();
    return execute({idx, {}, std::move(entry)}, error);
  }
  bool move(const std::string &id, double latitudeDeg, double longitudeDeg,
            double altitudeOffset, std::string &error) {
    return transform(
        id,
        [&](Pose &p) {
          p.latitudeDeg = latitudeDeg;
          p.longitudeDeg = longitudeDeg;
          p.altitudeOffset = altitudeOffset;
        },
        error);
  }
  bool rotate(const std::string &id, double headingDeg, std::string &error) {
    return transform(id, [&](Pose &p) { p.headingDeg = headingDeg; }, error);
  }
  bool setPose(const std::string &id, const Pose &pose, std::string &error,
               bool coalesce = false) {
    if (coalesce && cursor > 0 && cursor == history.size()) {
      auto &prev = history[cursor - 1];
      if (prev.before && prev.after) {
        std::string prevId =
            std::visit([](const auto &r) { return r.id; }, *prev.after);
        if (prevId == id) {
          Record changed = *prev.after;
          std::visit([&](auto &entry) { entry.pose = pose; }, changed);
          if (changed == *prev.after) {
            error.clear();
            return true;
          }
          Command step{prev.index, prev.after, changed};
          if (!apply(step, false, error))
            return false;
          prev.after = std::move(changed);
          return true;
        }
      }
    }
    return transform(id, [&](Pose &p) { p = pose; }, error);
  }
  bool setAltitudeOffset(const std::string &id, double altitudeOffset,
                         std::string &error) {
    return transform(
        id, [&](Pose &p) { p.altitudeOffset = altitudeOffset; }, error);
  }
  bool setSnapNormal(const std::string &id, bool enabled, std::string &error) {
    auto cmd = find(id);
    if (!cmd) {
      error = "Unknown outpost ID: " + id;
      return false;
    }
    if (!std::holds_alternative<Structure>(*cmd->before)) {
      error = "Normal snapping applies only to structures: " + id;
      return false;
    }
    Structure changed = std::get<Structure>(*cmd->before);
    if (changed.snapNormal == enabled) {
      error.clear();
      return true;
    }
    changed.snapNormal = enabled;
    cmd->after.emplace(std::move(changed));
    return execute(std::move(*cmd), error);
  }
  std::optional<Record> findRecord(const std::string &id) const {
    auto cmd = find(id);
    return cmd ? cmd->before : std::nullopt;
  }
  std::string uniqueId(const std::string &prefix) const {
    unsigned suffix = 0;
    std::string candidate;
    do {
      candidate = prefix + "-" + std::to_string(++suffix);
    } while (find(candidate).has_value());
    return candidate;
  }
  bool duplicate(const std::string &id, const std::string &newId,
                 double rightOffsetM, std::string &error) {
    auto cmd = find(id);
    if (!cmd) {
      error = "Unknown outpost ID: " + id;
      return false;
    }
    Record copy = *cmd->before;
    std::visit(
        [&](auto &entry) {
          entry.id = newId;
          if (rightOffsetM != 0.) {
            Frame f = frame(entry.pose);
            Pose shifted = location(offset(f, 0., rightOffsetM));
            entry.pose.latitudeDeg = shifted.latitudeDeg;
            entry.pose.longitudeDeg = shifted.longitudeDeg;
          }
        },
        copy);
    return place(std::move(copy), error);
  }
  bool remove(const std::string &id, std::string &error) {
    auto cmd = find(id);
    if (!cmd) {
      error = "Unknown outpost ID: " + id;
      return false;
    }
    return execute(std::move(*cmd), error);
  }
  bool undo(std::string &error) {
    if (!cursor) {
      error = "Nothing to undo";
      return false;
    }
    if (!apply(history[cursor - 1], true, error))
      return false;
    --cursor;
    return true;
  }
  bool redo(std::string &error) {
    if (cursor == history.size()) {
      error = "Nothing to redo";
      return false;
    }
    if (!apply(history[cursor], false, error))
      return false;
    ++cursor;
    return true;
  }
};

// Resolve a placed structure's world basis: aligned to the terrain surface
// normal when snapNormal is set, or plumb to local spherical radial up.
inline SurfacePose resolveStructurePose(const Structure &s,
                                        const NativeGround &ground,
                                        double spacing = .5) {
  if (s.snapNormal)
    return snap(s.pose, ground, spacing);
  Frame f = frame(s.pose);
  double h = ground(f.up) + s.pose.altitudeOffset;
  return {f.up * (double(radius) + h), f.up, f.forward, f.right, s.pose.scale};
}

// Seamless orbit-to-ground spherical editor camera over double-precision
// coordinates (2 m surface inspection up to orbital altitude).
struct OrbitCamera {
  static constexpr double minDistanceM = 2.0;
  static constexpr double minPitchRad = 0.06;
  static constexpr double maxPitchRad = 1.52;

  Axis targetDir{0., 1., 0.};
  Axis tangentForward{0., 0., 1.};
  double targetHeight = 0.;
  double distance = 120., distanceGoal = 120.;
  double yaw = 0.55, yawGoal = 0.55;
  double pitch = 0.58, pitchGoal = 0.58;
  bool active = false;

  static double maxDistanceM() { return double(radius) * 1.65; }

  Axis tangentRight() const {
    return normalized(wedge(tangentForward, targetDir));
  }
  void orthonormalize() {
    targetDir = normalized(targetDir);
    Axis t = tangentForward - targetDir * inner(tangentForward, targetDir);
    if (inner(t, t) < 1e-12) {
      Axis guess = std::abs(targetDir.z) < .85 ? Axis{0., 0., 1.}
                                               : Axis{0., 1., 0.};
      t = guess - targetDir * inner(guess, targetDir);
    }
    tangentForward = normalized(t);
  }
  void focusOn(Axis dir, double height, double dist, double newYaw,
               double newPitch, bool immediate = false) {
    targetDir = normalized(dir);
    targetHeight = height;
    Axis guess = std::abs(targetDir.z) < .85 ? Axis{0., 0., 1.}
                                             : Axis{0., 1., 0.};
    tangentForward = normalized(guess - targetDir * inner(guess, targetDir));
    distanceGoal = std::clamp(dist, minDistanceM, maxDistanceM());
    yawGoal = newYaw;
    pitchGoal = std::clamp(newPitch, minPitchRad, maxPitchRad);
    if (immediate) {
      distance = distanceGoal;
      yaw = yawGoal;
      pitch = pitchGoal;
    }
  }
  void enterFrom(const FlightFrame &cam, const NativeGround &ground) {
    Axis eye = cam.radial * (double(radius) + cam.altitude);
    Axis forward = cam.heading * std::cos(cam.pitch) +
                   cam.radial * std::sin(cam.pitch);
    auto hit = pick(eye, forward, ground, -12000., 12000., 4.);
    if (hit) {
      targetDir = hit->direction;
      targetHeight = ground(targetDir);
      distance = std::clamp(hit->distance, minDistanceM, maxDistanceM());
    } else {
      targetDir = cam.radial;
      targetHeight = ground(targetDir);
      distance = std::clamp(std::max(minDistanceM, cam.altitude - targetHeight),
                            minDistanceM, maxDistanceM());
    }
    Axis guess = std::abs(targetDir.z) < .85 ? Axis{0., 0., 1.}
                                             : Axis{0., 1., 0.};
    tangentForward = normalized(guess - targetDir * inner(guess, targetDir));
    Axis pivot = targetDir * (double(radius) + targetHeight);
    Axis toEye = eye - pivot;
    double dist = std::sqrt(inner(toEye, toEye));
    if (dist > 1e-6) {
      Axis dirEye = toEye * (1. / dist);
      pitch = std::clamp(std::asin(std::clamp(inner(dirEye, targetDir), -1., 1.)),
                         minPitchRad, maxPitchRad);
      Axis horiz = dirEye - targetDir * inner(dirEye, targetDir);
      if (inner(horiz, horiz) > 1e-12) {
        horiz = normalized(horiz);
        // eyeOffset = (radial * sin(pitch) - horizDir * cos(pitch)) * distance
        Axis negHoriz = horiz * -1.;
        yaw = std::atan2(inner(negHoriz, tangentRight()),
                         inner(negHoriz, tangentForward));
      }
      distance = std::clamp(dist, minDistanceM, maxDistanceM());
    }
    distanceGoal = distance;
    yawGoal = yaw;
    pitchGoal = pitch;
    active = true;
  }
  void zoom(double scrollDelta) {
    double factor = std::exp(std::clamp(-scrollDelta * 0.22, -2.5, 2.5));
    distanceGoal = std::clamp(distanceGoal * factor, minDistanceM, maxDistanceM());
  }
  void orbit(double dx, double dy) {
    yawGoal += dx * 0.0055;
    pitchGoal = std::clamp(pitchGoal + dy * 0.0045, minPitchRad, maxPitchRad);
  }
  // Geodesic pan in local camera-aligned tangent directions with parallel
  // transport so crossing either pole never flips orientation.
  void pan(double forwardMetres, double rightMetres,
           const NativeGround &ground) {
    orthonormalize();
    Axis r = tangentRight();
    Axis viewFwd = tangentForward * std::cos(yaw) + r * std::sin(yaw);
    Axis viewRight = r * std::cos(yaw) - tangentForward * std::sin(yaw);
    double dist = std::hypot(forwardMetres, rightMetres);
    if (dist <= 1e-9)
      return;
    Axis along = (viewFwd * forwardMetres + viewRight * rightMetres) * (1. / dist);
    double angle = dist / double(radius);
    double c = std::cos(angle), s = std::sin(angle);
    Axis newAlong = along * c - targetDir * s;
    tangentForward =
        normalized(tangentForward + (newAlong - along) * inner(tangentForward, along));
    targetDir = normalized(targetDir * c + along * s);
    orthonormalize();
    targetHeight = ground(targetDir);
  }
  void step(double dt, const NativeGround &ground, FlightFrame &outCamera) {
    double blend = dt > 0. ? 1. - std::exp(-12. * std::min(dt, 0.1)) : 1.;
    double logD = std::log(std::max(minDistanceM, distance));
    double logG = std::log(std::max(minDistanceM, distanceGoal));
    distance = std::clamp(std::exp(logD + (logG - logD) * blend),
                          minDistanceM, maxDistanceM());
    yaw += (yawGoal - yaw) * blend;
    pitch += (pitchGoal - pitch) * blend;
    orthonormalize();
    targetHeight = ground(targetDir);
    Axis pivot = targetDir * (double(radius) + targetHeight);
    Axis r = tangentRight();
    Axis horiz = tangentForward * std::cos(yaw) + r * std::sin(yaw);
    // Ease pitch gently toward a planetary overview at high orbital distances
    // while keeping full user pitch control near the surface.
    double orbitBlend = std::clamp((distance - 25000.) / 350000., 0., 1.);
    double effPitch = pitch + (1.35 - pitch) * (0.45 * orbitBlend * orbitBlend);
    Axis eyeOffset =
        (targetDir * std::sin(effPitch) - horiz * std::cos(effPitch)) * distance;
    Axis eyePos = pivot + eyeOffset;
    Axis eyeDir = normalized(eyePos);
    double eyeAlt = std::sqrt(inner(eyePos, eyePos)) - double(radius);
    double minAlt = ground(eyeDir) + 0.75;
    if (eyeAlt < minAlt) {
      eyeAlt = minAlt;
      eyePos = eyeDir * (double(radius) + eyeAlt);
    }
    Axis aim = normalized(pivot - eyePos);
    double camPitch = std::asin(std::clamp(inner(aim, eyeDir), -1., 1.));
    Axis h = aim - eyeDir * inner(aim, eyeDir);
    if (inner(h, h) < 1e-12)
      h = horiz - eyeDir * inner(horiz, eyeDir);
    outCamera.radial = eyeDir;
    outCamera.heading = normalized(h);
    outCamera.altitude = eyeAlt;
    outCamera.pitch = std::clamp(camPitch, -pi * 0.498, pi * 0.495);
  }
};

// Interactive 3D Transform Gizmo math (pure double-precision CPU, testable
// headless without an OpenGL context).
enum class GizmoMode { Translate, Rotate };
enum class GizmoAxis { None, Forward, Right, Up, TangentPlane, YawRing };

struct GizmoFrame {
  Axis origin{};
  Axis radialUp{0., 1., 0.};
  Axis surfaceNormal{0., 1., 0.};
  Axis forward{0., 0., 1.};
  Axis right{1., 0., 0.};
  Axis up{0., 1., 0.};
  double scale = 4.0;
  bool snapNormal = false;
};

inline GizmoFrame makeGizmoFrame(const Pose &pose, bool snapNormal,
                                 const NativeGround &ground, Axis cameraEye,
                                 double minScale = 1.35) {
  Frame f = frame(pose);
  SurfacePose sp = snap(pose, ground);
  Axis origin = f.up * (double(radius) + ground(f.up) + pose.altitudeOffset);
  double camDist = std::sqrt(inner(origin - cameraEye, origin - cameraEye));
  double gizmoScale = std::clamp(camDist * 0.22, minScale, 12000.0);
  GizmoFrame g;
  g.origin = origin;
  g.radialUp = f.up;
  g.surfaceNormal = sp.normal;
  g.snapNormal = snapNormal;
  if (snapNormal) {
    g.up = sp.normal;
    g.forward = sp.forward;
    g.right = sp.right;
  } else {
    g.up = f.up;
    g.forward = f.forward;
    g.right = f.right;
  }
  g.scale = gizmoScale;
  return g;
}

// Closest parameter along line (p0 + d * u) to ray (r0 + r * t), returning
// shortest squared distance.
inline double rayToSegmentDistance(Axis r0, Axis r, Axis p0, Axis p1,
                                   double &outSegParam) {
  Axis u = p1 - p0;
  Axis w = r0 - p0;
  double a = inner(r, r);
  double b = inner(r, u);
  double c = inner(u, u);
  double d = inner(r, w);
  double e = inner(u, w);
  double denom = a * c - b * b;
  double tRay = 0., tSeg = 0.;
  if (denom > 1e-12) {
    tRay = (b * e - c * d) / denom;
    tSeg = (a * e - b * d) / denom;
  }
  tSeg = std::clamp(tSeg, 0., 1.);
  tRay = std::max(0., inner(p0 + u * tSeg - r0, r) / std::max(1e-12, a));
  outSegParam = tSeg;
  Axis diff = (r0 + r * tRay) - (p0 + u * tSeg);
  return std::sqrt(inner(diff, diff));
}

inline std::optional<Axis> intersectPlane(Axis r0, Axis r, Axis planePoint,
                                          Axis planeNormal) {
  double denom = inner(r, planeNormal);
  if (std::abs(denom) < 1e-8)
    return std::nullopt;
  double t = inner(planePoint - r0, planeNormal) / denom;
  if (t < 0.)
    return std::nullopt;
  return r0 + r * t;
}

inline GizmoAxis hitTestGizmo(Axis rayOrigin, Axis rayDir, const GizmoFrame &g,
                              GizmoMode mode) {
  double len = std::sqrt(inner(rayDir, rayDir));
  if (!(len > 0.))
    return GizmoAxis::None;
  Axis r = rayDir * (1. / len);
  const double s = g.scale;
  const double axisTol = 0.14 * s;
  GizmoAxis best = GizmoAxis::None;
  double bestDist = axisTol;

  if (mode == GizmoMode::Translate) {
    double param = 0.;
    // Check tangent-plane grab square first (between right & forward, 0.22..0.58 s)
    if (auto p = intersectPlane(rayOrigin, r, g.origin, g.radialUp)) {
      Axis d = *p - g.origin;
      double xr = inner(d, g.right) / s;
      double xf = inner(d, g.forward) / s;
      if (xr >= 0.18 && xr <= 0.62 && xf >= 0.18 && xf <= 0.62)
        return GizmoAxis::TangentPlane;
    }
    auto checkAxis = [&](Axis dir, GizmoAxis id) {
      double dist =
          rayToSegmentDistance(rayOrigin, r, g.origin + dir * (0.12 * s),
                               g.origin + dir * (1.15 * s), param);
      if (dist < bestDist) {
        bestDist = dist;
        best = id;
      }
    };
    checkAxis(g.right, GizmoAxis::Right);
    checkAxis(g.forward, GizmoAxis::Forward);
    checkAxis(g.radialUp, GizmoAxis::Up);
  }
  // Yaw rotation ring is active in Rotate mode (and also pickable at ring radius
  // in Translate mode if nothing closer was hit).
  if (auto p = intersectPlane(rayOrigin, r, g.origin, g.radialUp)) {
    Axis d = *p - g.origin;
    double ringR = (mode == GizmoMode::Rotate ? 1.05 : 0.92) * s;
    double radial = std::sqrt(inner(d, d));
    double ringTol = (mode == GizmoMode::Rotate ? 0.18 : 0.08) * s;
    if (std::abs(radial - ringR) < ringTol &&
        (mode == GizmoMode::Rotate || best == GizmoAxis::None)) {
      return GizmoAxis::YawRing;
    }
  }
  return best;
}

struct GizmoDragState {
  GizmoAxis axis = GizmoAxis::None;
  std::string targetId;
  Pose startPose{};
  Frame startFrame{};
  Axis startOrigin{};
  double startParam = 0.;
  bool active = false;
};

inline double projectRayOntoAxis(Axis r0, Axis r, Axis origin, Axis axisDir) {
  Axis u = axisDir;
  Axis w = r0 - origin;
  double a = inner(r, r);
  double b = inner(r, u);
  double c = inner(u, u);
  double d = inner(r, w);
  double e = inner(u, w);
  double denom = a * c - b * b;
  if (std::abs(denom) < 1e-10)
    return 0.;
  return (a * e - b * d) / denom;
}

inline GizmoDragState beginGizmoDrag(GizmoAxis axis, const std::string &id,
                                     const Pose &pose, const GizmoFrame &g,
                                     Axis rayOrigin, Axis rayDir) {
  GizmoDragState state;
  state.axis = axis;
  state.targetId = id;
  state.startPose = pose;
  state.startFrame = frame(pose);
  state.startOrigin = g.origin;
  state.active = axis != GizmoAxis::None;
  Axis r = normalized(rayDir);
  if (axis == GizmoAxis::Forward) {
    state.startParam = projectRayOntoAxis(rayOrigin, r, g.origin, state.startFrame.forward);
  } else if (axis == GizmoAxis::Right) {
    state.startParam = projectRayOntoAxis(rayOrigin, r, g.origin, state.startFrame.right);
  } else if (axis == GizmoAxis::Up) {
    state.startParam = projectRayOntoAxis(rayOrigin, r, g.origin, state.startFrame.up);
  } else if (axis == GizmoAxis::YawRing) {
    if (auto p = intersectPlane(rayOrigin, r, g.origin, state.startFrame.up)) {
      Axis d = *p - g.origin;
      state.startParam = std::atan2(inner(d, state.startFrame.right),
                                    inner(d, state.startFrame.forward));
    }
  }
  return state;
}

inline Pose evaluateGizmoDrag(const GizmoDragState &drag, Axis rayOrigin,
                              Axis rayDir, const NativeGround &ground) {
  Pose result = drag.startPose;
  if (!drag.active)
    return result;
  Axis r = normalized(rayDir);
  if (drag.axis == GizmoAxis::Forward) {
    double delta = projectRayOntoAxis(rayOrigin, r, drag.startOrigin,
                                      drag.startFrame.forward) -
                   drag.startParam;
    Pose moved = location(offset(drag.startFrame, delta, 0.));
    result.latitudeDeg = moved.latitudeDeg;
    result.longitudeDeg = moved.longitudeDeg;
  } else if (drag.axis == GizmoAxis::Right) {
    double delta = projectRayOntoAxis(rayOrigin, r, drag.startOrigin,
                                      drag.startFrame.right) -
                   drag.startParam;
    Pose moved = location(offset(drag.startFrame, 0., delta));
    result.latitudeDeg = moved.latitudeDeg;
    result.longitudeDeg = moved.longitudeDeg;
  } else if (drag.axis == GizmoAxis::Up) {
    double delta = projectRayOntoAxis(rayOrigin, r, drag.startOrigin,
                                      drag.startFrame.up) -
                   drag.startParam;
    result.altitudeOffset =
        std::clamp(drag.startPose.altitudeOffset + delta, -50., 250.);
  } else if (drag.axis == GizmoAxis::TangentPlane) {
    if (auto hit = pick(rayOrigin, r, ground, -12000., 12000., 2.)) {
      Pose moved = location(hit->direction);
      result.latitudeDeg = moved.latitudeDeg;
      result.longitudeDeg = moved.longitudeDeg;
    } else if (auto p = intersectPlane(rayOrigin, r, drag.startOrigin,
                                       drag.startFrame.up)) {
      Axis d = *p - drag.startOrigin;
      Pose moved = location(
          offset(drag.startFrame, inner(d, drag.startFrame.forward),
                 inner(d, drag.startFrame.right)));
      result.latitudeDeg = moved.latitudeDeg;
      result.longitudeDeg = moved.longitudeDeg;
    }
  } else if (drag.axis == GizmoAxis::YawRing) {
    if (auto p = intersectPlane(rayOrigin, r, drag.startOrigin,
                                drag.startFrame.up)) {
      Axis d = *p - drag.startOrigin;
      double angle = std::atan2(inner(d, drag.startFrame.right),
                                inner(d, drag.startFrame.forward));
      double deltaDeg = (angle - drag.startParam) * (180. / pi);
      result.headingDeg = std::remainder(drag.startPose.headingDeg + deltaDeg, 360.);
    }
  }
  return result;
}

// Environmental Weathering Inheritance parameters for placed outpost structures.
// Mirrors planet_weathering_field.hpp (windAt, bankHeight, slowWear, runoff)
// so both the GPU structure shader and CPU CTests evaluate the exact same
// biome climate coupling.
struct StructureWeathering {
  Axis windDir{1., 0., 0.};
  float dry = 0.f;
  float wet = 0.f;
  float humidity = 0.f;
  float sandDepthM = 0.f;   // Desert windward bank height in metres
  float dustFactor = 0.f;   // Ambient arid dust coating [0..1]
  float mossFactor = 0.f;   // Humid valley lower-masonry moss intensity [0..1]
  float runoffFactor = 0.f; // Rain runoff streak intensity under eaves/roofs [0..1]
};

struct FaceWeathering {
  float windward = 0.f;
  float sandBank = 0.f;
  float dust = 0.f;
  float moss = 0.f;
  float runoffStreak = 0.f;
};

inline float outpostSmoothstep(float lo, float hi, float x) {
  float t = std::clamp((x - lo) / std::max(1e-6f, hi - lo), 0.f, 1.f);
  return t * t * (3.f - 2.f * t);
}

inline StructureWeathering computeStructureWeathering(Axis up, float wet,
                                                      float dry, V3 windMain,
                                                      V3 windCross) {
  up = normalized(up);
  // Exact match to planet::weathering::math::windAt
  Axis zonal = wedge({0., 0., 1.}, up);
  if (inner(zonal, zonal) < 1e-6)
    zonal = {1., 0., 0.};
  zonal = normalized(zonal);
  Axis wm{windMain.x, windMain.y, windMain.z};
  Axis wc{windCross.x, windCross.y, windCross.z};
  Axis mainT = wm - up * inner(wm, up);
  Axis crossT = wc - up * inner(wc, up);
  double mainLen = std::max(1e-4, std::sqrt(inner(mainT, mainT)));
  double crossLen = std::max(1e-4, std::sqrt(inner(crossT, crossT)));
  Axis desert = mainT * (.82 / mainLen) + crossT * (.18 / crossLen);
  double desertLen = std::max(1e-4, std::sqrt(inner(desert, desert)));
  desert = desert * (1. / desertLen);
  Axis wind = normalized(zonal * (1. - double(dry)) + desert * double(dry) +
                         zonal * 1e-5);

  StructureWeathering sw;
  sw.windDir = wind;
  sw.dry = std::clamp(dry, 0.f, 1.f);
  sw.wet = std::clamp(wet, 0.f, 1.f);
  sw.humidity = std::clamp(.28f + .64f * sw.wet - .46f * sw.dry, 0.f, 1.f);
  // Arid desert structures accumulate windward sand banks up to ~1.05 m high
  // and fine windblown dust along horizontal ledges.
  float aridity = outpostSmoothstep(.30f, .76f, sw.dry) * (1.f - .85f * sw.wet);
  sw.sandDepthM = 1.05f * aridity;
  sw.dustFactor = .72f * aridity + .10f * sw.dry;
  // Humid valley / jungle structures grow shaded moss along lower masonry.
  float humid = outpostSmoothstep(.32f, .78f, sw.wet) * (1.f - .85f * sw.dry);
  sw.mossFactor = std::clamp(humid * (.65f + .35f * sw.humidity), 0.f, 1.f);
  // Rain runoff streaks form on sloped roofs and vertical faces below eaves,
  // strongest in wet monsoon/temperate climates and subtle in dry climates.
  sw.runoffFactor = std::clamp(.16f + .74f * sw.wet + .18f * sw.humidity -
                                   .20f * aridity,
                               .08f, .95f);
  return sw;
}

inline FaceWeathering evaluateFaceWeathering(const StructureWeathering &sw,
                                             Axis faceNormal, Axis up,
                                             float heightAboveGroundM,
                                             float dropBelowEaveM,
                                             float cavity = 0.2f) {
  up = normalized(up);
  faceNormal = normalized(faceNormal);
  Axis nh = faceNormal - up * inner(faceNormal, up);
  double nhLen = std::sqrt(inner(nh, nh));
  if (nhLen > 1e-4)
    nh = nh * (1. / nhLen);
  float cosUp = float(inner(faceNormal, up));
  float plumb = 1.f - outpostSmoothstep(.55f, .90f, std::abs(cosUp));

  FaceWeathering fw;
  fw.windward = nhLen > 1e-4 ? float(std::max(0., -inner(nh, sw.windDir))) : 0.f;
  float hBank = sw.sandDepthM * (.22f + .78f * fw.windward) *
                (1.f + .35f * std::clamp(cavity, 0.f, 1.f));
  if (hBank > 0.005f) {
    fw.sandBank =
        1.f - outpostSmoothstep(.38f * hBank, hBank, std::max(0.f, heightAboveGroundM));
  }
  fw.dust = std::clamp(
      sw.dustFactor * (.28f + .72f * std::max(0.f, cosUp)) *
          (1.f + .45f * cavity),
      0.f, 1.f);
  float baseBand = 1.f - outpostSmoothstep(.20f, 2.6f, std::max(0.f, heightAboveGroundM));
  float ledgeShade = 1.f - .35f * std::max(0.f, cosUp);
  fw.moss = std::clamp(
      sw.mossFactor * (baseBand * .88f + .26f * cavity) * ledgeShade, 0.f, 1.f);
  if (dropBelowEaveM >= 0.f && plumb > 0.1f) {
    fw.runoffStreak = sw.runoffFactor * plumb *
                      std::exp(-std::max(0.f, dropBelowEaveM) * 0.42f);
  } else if (cosUp > 0.25f && cosUp < 0.94f) {
    // Sloped roof panels show subtle downward runoff staining
    fw.runoffStreak = sw.runoffFactor * 0.45f * (1.f - cosUp);
  }
  return fw;
}

} // namespace planet::outpost
