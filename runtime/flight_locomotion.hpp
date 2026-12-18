#pragma once
#include "world_seed.hpp"
#include "flight_state.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

// Quadruped locomotion for the Cliff Runner: walking, running, bark climbing,
// mantling and the forepaws-first bark catch.
//
// Every paw is pinned to the exact point of wood, rock or ground it took hold
// of and stays there until it steps. The torso is a point mass with an
// orientation. It rides on those holds through spring-dampers, takes real
// impulses at each footfall and goes ballistic when no paw is down. Each limb
// is solved back to its pin with an exact two-bone solve every tick, so a
// planted paw never slides with the body.
namespace cliff_flight {
namespace loco {

inline const float &gravity = planet::world.gravity;
constexpr int FL = 0, FR = 1, HL = 2, HR = 3;
constexpr float stretchCap = 1.12f; // furthest the two bones may stretch
constexpr float letGo = 1.09f;      // a planted paw steps gracefully before strain

inline float saturate(float x) { return std::clamp(x, 0.f, 1.f); }
inline float mix(float a, float b, float t) { return a + (b - a) * t; }
inline float ramp(float lo, float hi, float x) {
  return ease((x - lo) / (hi - lo));
}
// Fraction of the way to a target covered in one tick at the given rate.
inline float blend(float rate) { return 1.f - std::exp(-rate * dt); }
inline float frac(float x) { return x - std::floor(x); }
inline float approach(float v, float target, float step) {
  return v < target ? std::min(v + step, target) : std::max(v - step, target);
}
inline bool finite(V3 v) {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}
inline V3 onPlane(V3 v, V3 n) { return v - n * dot(v, n); }

// Unit vector along v within the plane of normal n.
inline V3 tangent(V3 v, V3 n, V3 fallback) {
  V3 t = onPlane(v, n);
  if (dot(t, t) < 1e-8f)
    t = onPlane(fallback, n);
  if (dot(t, t) < 1e-8f)
    t = cross(std::abs(n.y) < .9f ? V3{0, 1, 0} : V3{1, 0, 0}, n);
  return safeUnit(t, {1, 0, 0});
}

// Rotation about n that turns a onto b. Both lie in the plane of n.
inline float signedAngle(V3 a, V3 b, V3 n) {
  return std::atan2(dot(cross(a, b), n), dot(a, b));
}

struct Knot {
  float x, y;
};
template <std::size_t N> inline float curve(const Knot (&k)[N], float x) {
  if (!(x > k[0].x))
    return k[0].y;
  for (std::size_t i = 1; i < N; ++i)
    if (x <= k[i].x)
      return k[i - 1].y +
             (k[i].y - k[i - 1].y) * (x - k[i - 1].x) / (k[i].x - k[i - 1].x);
  return k[N - 1].y;
}

inline BodyFrame makeFrame(V3 forward, V3 up) {
  BodyFrame f;
  f.up = safeUnit(up, {0, 1, 0});
  f.forward = tangent(forward, f.up, {0, 0, -1});
  f.right = safeUnit(cross(f.forward, f.up), {1, 0, 0});
  return f;
}

inline BodyFrame rotateFrame(const BodyFrame &f, V3 axis, float angle) {
  BodyFrame r;
  r.right = rotateAroundAxis(f.right, axis, angle);
  r.up = rotateAroundAxis(f.up, axis, angle);
  r.forward = rotateAroundAxis(f.forward, axis, angle);
  r.orthonormalize();
  return r;
}

// Axis and angle (0..pi) of the rotation that carries frame a onto frame b.
inline void frameDelta(const BodyFrame &a, const BodyFrame &b, V3 &axis,
                       float &angle) {
  V3 v =
      cross(a.right, b.right) + cross(a.up, b.up) + cross(a.forward, b.forward);
  float c = (dot(a.right, b.right) + dot(a.up, b.up) +
             dot(a.forward, b.forward) - 1.f) *
            .5f;
  float s = length(v) * .5f;
  angle = std::atan2(s, c);
  if (s > 1e-5f) {
    axis = v * (.5f / s);
    return;
  }
  if (c > 0) {
    axis = a.right;
    angle = 0;
    return;
  }
  // A half turn has no cross product. The axis is whichever direction the
  // rotation leaves in place.
  axis = a.right + b.right;
  if (dot(axis, axis) < .01f)
    axis = a.up + b.up;
  if (dot(axis, axis) < .01f)
    axis = a.forward + b.forward;
  axis = safeUnit(axis, a.up);
}

struct Angles {
  float yaw, pitch, bank;
};
// Inverse of BodyFrame::fromYawPitchBank.
inline Angles frameAngles(const BodyFrame &f, float fallbackYaw) {
  Angles a{fallbackYaw, std::asin(clampUnit(f.forward.y)), 0.f};
  if (std::hypot(f.forward.x, f.forward.z) > .12f) {
    a.yaw = std::atan2(f.forward.x, -f.forward.z);
    a.bank = std::atan2(-f.right.y, f.up.y);
    return a;
  }
  // Nose straight up or down. The heading comes from the animal's back.
  float sign = f.forward.y > 0 ? -1.f : 1.f;
  V3 h{f.up.x * sign, 0, f.up.z * sign};
  if (dot(h, h) > 1e-6f)
    a.yaw = std::atan2(h.x, -h.z);
  return a;
}

struct SurfaceHit {
  V3 point{}, normal{0, 1, 0};
  float distance = 1e9f;
  SurfaceKind kind = SurfaceKind::None;
  int tree = -1;
  bool found = false;
};

// Bone lengths measured once from the rest pose.
struct Anatomy {
  std::array<float, 4> upper{}, lower{}, chain{};
  Anatomy() {
    for (int i = 0; i < 4; ++i) {
      upper[i] = length(RestRig::mid[i] - RestRig::root[i]);
      lower[i] = length(RestRig::end[i] - RestRig::mid[i]);
      chain[i] = upper[i] + lower[i];
    }
  }
};
inline const Anatomy &anatomy() {
  static const Anatomy a;
  return a;
}

// Exact two-bone solve in body space. The paw target is the contact point
// under the sole. Elbows bend aft and out, knees forward and out, following
// RestRig::pole. Past full extension both bones stretch together up to
// stretchCap, so a limb at the end of its reach never snaps or inverts.
inline void solveTwoBoneIK(int i, V3 target, V3 normal, LimbState &out,
                           V3 socketTravel = {}) {
  const Anatomy &an = anatomy();
  const V3 root = RestRig::root[i] + socketTravel;
  V3 rest = RestRig::end[i] - RestRig::root[i];
  V3 to = target - root;
  if (!finite(to))
    to = rest;
  float d = length(to);
  V3 dir = d > 1e-5f ? to * (1.f / d) : safeUnit(rest, {0, -1, 0});
  float a = an.upper[i], b = an.lower[i], chain = an.chain[i];
  float folded = std::max(std::abs(a - b) + .006f, .16f * chain);
  float reach = std::clamp(d, folded, chain * stretchCap);
  float stretch = std::max(1.f, reach / (chain * .998f));
  a *= stretch;
  b *= stretch;
  float along = (a * a - b * b + reach * reach) / (2.f * reach);
  float out2 = a * a - along * along;
  float outward = out2 > 0 ? std::sqrt(out2) : 0.f;
  V3 pole = RestRig::pole[i];
  V3 bend = pole - dir * dot(pole, dir);
  if (dot(bend, bend) < 1e-3f) {
    V3 other{pole.x, .9f, 0};
    bend = other - dir * dot(other, dir);
  }
  bend = safeUnit(bend, {0, 1, 0});
  out.localRoot = root;
  out.localMid = root + dir * along + bend * outward;
  out.localEnd = root + dir * reach;
  out.localNormal = safeUnit(finite(normal) ? normal : V3{0, 1, 0}, {0, 1, 0});
}

// Which stump owns a piece of wood. Matches the tagging in stepFlight.
inline int perchNear(V3 p, float margin = 1.6f) {
  for (int i = 0; i < 2; ++i) {
    auto c = perch(i);
    if (std::hypot(p.x - c.center.x, p.z - c.center.z) < c.radius + margin)
      return i;
  }
  return -1;
}

// Nearest point on the flat cut of a stump, out to its rim.
inline SurfaceHit perchTop(int i, V3 p) {
  auto c = perch(i);
  SurfaceHit h;
  h.found = true;
  h.tree = i;
  V3 off{p.x - c.center.x, 0, p.z - c.center.z};
  float r = length(off);
  V3 radial = r > 1e-5f ? off * (1.f / r) : V3{1, 0, 0};
  if (p.y < c.center.y && r <= c.radius) {
    // Inside the wood, under the cut.
    h.point = {p.x, c.center.y, p.z};
    h.distance = c.center.y - p.y;
  } else {
    h.point = c.center + radial * std::min(r, c.radius);
    V3 d = p - h.point;
    h.distance = length(d);
    if (h.distance > 1e-5f)
      h.normal = d * (1.f / h.distance);
  }
  h.kind = h.normal.y > .7f ? SurfaceKind::Shelf : SurfaceKind::Bark;
  return h;
}

// Nearest point on the side wall of a stump, up to its rim.
inline SurfaceHit perchSide(int i, V3 p) {
  auto c = perch(i);
  SurfaceHit h;
  h.tree = i;
  h.kind = SurfaceKind::Bark;
  V3 off{p.x - c.center.x, 0, p.z - c.center.z};
  float r = length(off);
  V3 radial = r > 1e-5f ? off * (1.f / r) : V3{1, 0, 0};
  if (r < c.radius && p.y > c.center.y)
    return h; // over the cut: the top is the nearer face
  h.found = true;
  h.point = {c.center.x + radial.x * c.radius, std::min(p.y, c.center.y),
             c.center.z + radial.z * c.radius};
  h.normal = radial;
  if (r < c.radius) {
    h.distance = c.radius - r;
    return h;
  }
  V3 d = p - h.point;
  h.distance = length(d);
  if (h.distance > 1e-5f)
    h.normal = d * (1.f / h.distance);
  if (h.normal.y > .7f)
    h.kind = SurfaceKind::Shelf;
  return h;
}

inline float floorHeight(float x, float z) { return floorAt({x, 0, z}); }

// Finite-difference normal of the meadow and shore.
inline V3 floorNormal(float x, float z) {
  constexpr float e = .14f;
  return safeUnit({floorHeight(x - e, z) - floorHeight(x + e, z), 2 * e,
                   floorHeight(x, z - e) - floorHeight(x, z + e)});
}

// The triangles within reach of the animal, gathered once so that the many
// small queries of one tick do not each walk the whole grid cell.
struct FaceCache {
  struct Entry {
    ContactMesh::Face face;
    V3 lo, hi;
  };
  std::vector<Entry> entries;
  const ContactMesh *mesh = nullptr;
  V3 center{};
  float radius = 0;
  int age = 0;

  void invalidate() {
    mesh = nullptr;
    radius = 0;
    entries.clear();
  }
  bool covers(const ContactMesh *m, V3 p, float r) const {
    return m && m == mesh && std::abs(p.x - center.x) + r <= radius &&
           std::abs(p.y - center.y) + r <= radius &&
           std::abs(p.z - center.z) + r <= radius;
  }
  void refresh(const ContactMesh *m, V3 c, float r) {
    ++age;
    if (m && m == mesh && r <= radius && age < 240 && length(c - center) < .45f)
      return;
    mesh = m;
    center = c;
    radius = r;
    age = 0;
    entries.clear();
    if (!m || !finite(c))
      return;
    int x0 = ContactMesh::cell(c.x - r), x1 = ContactMesh::cell(c.x + r);
    int z0 = ContactMesh::cell(c.z - r), z1 = ContactMesh::cell(c.z + r);
    for (int x = x0; x <= x1; ++x)
      for (int z = z0; z <= z1; ++z) {
        auto it = m->cells.find({x, z});
        if (it == m->cells.end())
          continue;
        for (unsigned index : it->second) {
          const auto &f = m->faces[index];
          V3 lo{std::min({f.a.x, f.b.x, f.c.x}),
                std::min({f.a.y, f.b.y, f.c.y}),
                std::min({f.a.z, f.b.z, f.c.z})};
          V3 hi{std::max({f.a.x, f.b.x, f.c.x}),
                std::max({f.a.y, f.b.y, f.c.y}),
                std::max({f.a.z, f.b.z, f.c.z})};
          if (lo.x > c.x + r || hi.x < c.x - r || lo.y > c.y + r ||
              hi.y < c.y - r || lo.z > c.z + r || hi.z < c.z - r)
            continue;
          // A face is listed in every cell it touches. Take it from the first.
          if (std::max(ContactMesh::cell(lo.x), x0) != x ||
              std::max(ContactMesh::cell(lo.z), z0) != z)
            continue;
          entries.push_back({f, lo, hi});
        }
      }
  }
};

// Footfall pattern for one speed. Phase advances with distance travelled, so
// a paw stands for `duty` of each stride and the stride covers `stride` metres.
struct Gait {
  float duty = .78f, stride = .25f, lift = .04f;
  std::array<float, 4> offset{{.25f, .75f, 0.f, .5f}};
  int minPlanted = 3;
};

inline float lerpPhase(float a, float b, float t) {
  float d = b - a;
  d -= std::round(d);
  return frac(a + d * t);
}

inline float boundBlend(float speed) { return ramp(3.3f, 4.8f, speed); }

// Change rotary lead with the turn while keeping each pair on its own beat.
// Keep stance travel inside the physical zero-slip leg span (~0.19-0.21 m) so
// scheduled lift-offs fire cleanly before `letGo` and walk swings stay unhurried.
inline Gait groundGait(float u, float lead = 1.f) {
  constexpr Knot duty[]{{.9f, .46f},  {1.65f, .25f}, {2.6f, .22f},
                        {3.6f, .20f}, {4.8f, .165f}, {5.9f, .115f}};
  constexpr Knot travel[]{
      {.9f, .165f}, {1.65f, .165f}, {2.6f, .175f}, {3.6f, .195f},
      {4.8f, .255f}, {5.9f, .240f}};
  constexpr float walk[]{.25f, .75f, 0.f, .5f};
  constexpr float trot[]{.52f, .02f, 0.f, .5f};
  float w = .5f + .5f * clampUnit(lead);
  const float bound[]{mix(.815f, .78f, w), mix(.78f, .815f, w),
                      mix(.03f, 0.f, w),   mix(0.f, .03f, w)};
  Gait g;
  g.duty = curve(duty, u);
  g.stride = curve(travel, u) / g.duty;
  g.lift = mix(.034f + .011f * std::min(u, 4.f), .108f, boundBlend(u));
  float toTrot = ramp(1.8f, 2.8f, u), toBound = boundBlend(u);
  for (int i = 0; i < 4; ++i)
    g.offset[i] =
        lerpPhase(lerpPhase(walk[i], trot[i], toTrot), bound[i], toBound);
  g.minPlanted = u < .85f ? 3 : u < 1.25f ? 2 : 0;
  return g;
}

// One paw at a time on a slow or sideways climb. A fast head-first climb
// reaches with both forepaws, then gathers both hind feet beneath them with
// deliberate, athletic reach-and-haul cadence instead of rapid paddling.
inline Gait barkGait(float headFirst) {
  constexpr float sequence[]{0.f, .5f, .75f, .25f};
  constexpr float bound[]{0.f, .08f, .5f, .58f};
  float paired = ramp(.85f, 1.75f, headFirst);
  Gait g;
  g.duty = mix(.42f, .21f, paired);
  g.stride = mix(.185f, .20f, paired) / g.duty;
  g.lift = mix(.034f, .048f, paired);
  for (int i = 0; i < 4; ++i)
    g.offset[i] = lerpPhase(sequence[i], bound[i], paired);
  g.minPlanted = paired < .45f ? 2 : 1;
  return g;
}

} // namespace loco

// The small unforced movements of a living animal: where it looks, what its
// ears follow, how it stands, when it shakes out its coat. Every choice is
// drawn from the animal's own count, so a run replays exactly.
struct Liveliness {
  // The head goes to a new place in one quick turn and holds there, as a
  // coyote's does. gaze is yaw, pitch and tilt in radians.
  V3 gaze{}, gazeFrom{}, gazeTo{};
  float gazeT = 1, gazeSpan = .2f, gazeHold = 1.1f, gazeWait = 0;
  // Each ear turns toward what the eyes will go to next, and flicks.
  std::array<float, 2> earTurn{}, earFlick{}, earDue{{1.7f, 2.9f}};
  // Weight over the left paws or the right, -1..1.
  float lean = 0, leanTo = 0, leanHold = 2.5f;
  // The tip of the tail gives away each change of attention.
  float twitch = 0;
  // A coat shaken dry, every eight to fourteen seconds at a stand.
  float shakeDue = 8.6f, shakeT = -1, shakePhase = 0;
  bool wetShaking = false;
  // Deterministic procedural blink (separate PRNG so dry idle draws never shift).
  float blinkDue = 3.4f, blinkT = -1.f;
  uint32_t blinkDraws = 0x9E3779B9u;
  float settled = 0; // 0 busy, 1 standing at ease
  float clock = 0;
  uint32_t draws = 0x2545F491u;

  float chance() {
    draws = draws * 1664525u + 1013904223u;
    return float(draws >> 8) * (1.f / 16777216.f);
  }
  float blinkChance() {
    blinkDraws = blinkDraws * 1664525u + 1013904223u;
    return float(blinkDraws >> 8) * (1.f / 16777216.f);
  }
  void triggerBlink() {
    if (blinkT < 0.f) {
      blinkT = 0.f;
      blinkDue = 2.8f + 3.4f * blinkChance();
    }
  }
  void tickBlink(RunnerState &s, float shakeStrength) {
    if (blinkT < 0.f) {
      blinkDue -= dt;
      if (blinkDue <= 0.f) {
        blinkT = 0.f;
        blinkDue = 2.8f + 3.4f * blinkChance();
      }
    }
    float b = 0.f;
    if (blinkT >= 0.f) {
      blinkT += dt;
      if (blinkT < .055f)
        b = ease(blinkT / .055f);
      else if (blinkT < .145f)
        b = 1.f - ease((blinkT - .055f) / .090f);
      else
        blinkT = -1.f;
    }
    if (shakeStrength > .18f)
      b = std::max(b, std::clamp(shakeStrength * 1.15f, 0.f, 1.f));
    s.blink = b;
    s.rig.expression.x = b;
  }
  float shake() const {
    return shakeT < 0 ? 0.f : std::pow(std::sin(pi * shakeT), .7f);
  }
  float flick(int ear) const { return std::sin(pi * earFlick[ear]); }

  void look(V3 to, float span, float wait) {
    if (std::abs(to.x - gaze.x) > .45f && blinkT < 0.f && blinkDue < 4.5f)
      triggerBlink();
    gazeFrom = gaze;
    gazeTo = to;
    gazeT = 0;
    gazeSpan = span;
    gazeWait = wait;
  }
  void turnHead() {
    if (gazeT >= 1)
      return;
    if (gazeWait > 0) {
      gazeWait -= dt;
      return;
    }
    gazeT = std::min(1.f, gazeT + dt / gazeSpan);
    // Out fast, a little past, and back.
    float out = 1 - (1 - gazeT) * (1 - gazeT) * (1 - gazeT);
    gaze = lerp(gazeFrom, gazeTo, out * (1 + .07f * std::sin(pi * gazeT)));
  }
  void twitchEars(float wind) {
    for (int i = 0; i < 2; ++i) {
      earTurn[i] *= std::exp(-dt * 1.6f);
      earFlick[i] = std::max(0.f, earFlick[i] - dt / .15f);
      // Moving air sets them off more often.
      earDue[i] -= dt * (1 + .22f * std::min(wind, 9.f));
      if (earDue[i] <= 0) {
        earFlick[i] = 1;
        earDue[i] = chance() < .22f ? .24f : 1.6f + 4.2f * chance();
      }
    }
  }

  // On a surface. `calm` is standing on level ground with nothing asked of
  // the animal, `still` how long that has lasted.
  void ground(RunnerState &s, float still, bool calm) {
    clock += dt;
    bool ease = calm && still > .6f;
    settled += ((ease ? 1.f : 0.f) - settled) * (1 - std::exp(-dt * (ease ? 2.5f : 9.f)));

    // Coat shake. Dry idle shakes preserve the exact 8-14s cadence; a wet coat
    // triggers an eager shake once settled on dry ground and sheds wetness.
    if (shakeT < 0) {
      if (s.wetLevel > .35f && settled > .55f && still > .45f && calm) {
        shakeT = 0;
        shakePhase = 0;
        wetShaking = true;
        s.emitVocal(5);
      } else if (settled > .9f && still > 2.f && (shakeDue -= dt) <= 0) {
        shakeT = 0;
        shakePhase = 0;
        wetShaking = false;
        s.emitVocal(5);
      }
    } else {
      shakeT += dt / 1.25f;
      if (!calm)
        shakeT = std::max(shakeT, .82f);
      shakePhase += dt * 2 * pi * (9.f - 2.5f * shakeT);
      if (s.wetLevel > 0.f)
        s.wetLevel = std::max(0.f, s.wetLevel - dt * .78f);
      if (shakeT >= 1) {
        shakeT = -1;
        if (!wetShaking)
          shakeDue = 8.f + 6.f * chance();
        wetShaking = false;
      }
    }
    if (s.wetLevel > 0.f && shakeT < 0)
      s.wetLevel = std::max(0.f, s.wetLevel - dt * .015f);

    if (ease && shakeT < 0) {
      gazeHold -= dt;
      if (gazeHold <= 0 && gazeT >= 1) {
        float pick = chance();
        V3 to;
        if (pick < .22f)
          to = {0, .03f, 0}; // back to where it is headed
        else if (pick < .36f)
          to = {(chance() < .5f ? -1.f : 1.f) * (.95f + .25f * chance()), -.05f,
                0}; // over a shoulder
        else
          to = {(2 * chance() - 1) * .75f, (chance() - .40f) * .40f, 0};
        // Now and then the curious tilt of a dog that has heard something.
        if (chance() < .28f) {
          to.z = (chance() < .5f ? -1.f : 1.f) * (.16f + .12f * chance());
          s.emitVocal(3);
        }
        earTurn[to.x < gaze.x ? 0 : 1] = 1;
        look(to, .14f + .16f * chance() + .10f * std::abs(to.x - gaze.x),
             .10f + .12f * chance());
        gazeHold = .7f + 2.8f * chance() * chance();
        twitch = 1;
      }
    } else if (!ease && (gazeTo.x != 0 || gazeTo.y != 0 || gazeTo.z != 0)) {
      look({}, .22f, 0);
      gazeHold = .5f + chance();
    }
    turnHead();
    twitchEars(length(s.air));
    tickBlink(s, shake());

    leanHold -= dt;
    if (leanHold <= 0) {
      leanTo = (chance() < .5f ? -1.f : 1.f) * (.45f + .55f * chance());
      leanHold = 3.5f + 5.f * chance();
    }
    lean += ((settled > .5f ? leanTo : 0.f) - lean) * (1 - std::exp(-dt * 1.4f));
    twitch *= std::exp(-dt * 2.2f);
    s.rig.life = {shake(), shakePhase, shake()};
    s.rig.trim = {};
  }

  // In the air: each wing tip trims itself to the air it meets, and on a
  // quiet glide the animal looks about and down.
  void air(RunnerState &s, bool busy) {
    clock += dt;
    settled += (0.f - settled) * (1 - std::exp(-dt * 9.f));
    lean += (0.f - lean) * (1 - std::exp(-dt * 6.f));
    shakeT = -1;
    wetShaking = false;
    twitch *= std::exp(-dt * 2.2f);
    if (s.wetLevel > 0.f)
      s.wetLevel = std::max(0.f, s.wetLevel - dt * .04f);
    float quiet = (1 - std::min(s.effort, 1.f)) * (1 - std::min(s.braking, 1.f));
    float rough = std::clamp(s.rig.wingAero.z, 0.f, 1.f);
    float lift = std::clamp(s.air.y / 4.f, -1.f, 1.f);
    float gust = std::clamp(s.gustRoll, -1.f, 1.f);
    auto tip = [&](float side) {
      return quiet * (.26f * std::sin(.83f * clock + 1.9f * side +
                                      1.1f * std::sin(.29f * clock)) +
                      .14f * std::sin(2.3f * clock + .7f * side)) +
             .5f * side * gust + .35f * lift +
             .5f * rough * std::sin(17.f * clock + 2.f * side);
    };
    V3 trim{std::clamp(tip(-1), -1.f, 1.f), std::clamp(tip(1), -1.f, 1.f), 0};
    s.rig.trim = lerp(s.rig.trim, trim, 1 - std::exp(-dt * 9.f));
    s.rig.life = {};

    if (busy || quiet < .7f) {
      if (gazeTo.x != 0 || gazeTo.y != 0 || gazeTo.z != 0)
        look({}, .25f, 0);
      gazeHold = 1.2f + chance();
    } else if ((gazeHold -= dt) <= 0 && gazeT >= 1) {
      // Over the country below and to either side.
      look({(2 * chance() - 1) * .55f, -.30f * chance(), 0},
           .30f + .25f * chance(), 0);
      gazeHold = 1.4f + 3.f * chance();
    }
    turnHead();
    twitchEars(0);
    tickBlink(s, 0.f);
  }
};

struct LocomotionSolver {
  using SurfaceHit = loco::SurfaceHit;

  // Places all four paws on the surface under a standing or clinging animal.
  // Call once after construction or after moving the animal by hand.
  void resetLimbs(RunnerState &s, const ContactMesh *obstacles) {
    using namespace loco;
    auto storage = std::move(cache.entries);
    *this = LocomotionSolver{};
    cache.entries = std::move(storage);
    cache.invalidate();
    ready = true;
    activeSea = s.seaLevel;
    repair(s);
    lastPos = s.pos;
    s.mantling = false;
    s.coil = 0;
    s.catchStage = 1;
    s.hopping = false;
    s.hopTime = 0.f;
    s.skidAmount = 0.f;
    s.climbSlide = 0.f;
    s.rig.wallFoldBack = 0.f;
    s.rig.climbTail = {};
    s.rig.expression.z = 0.f;
    if (!onSurface(s.contact)) {
      airborne = s.contact == Contact::Air;
      if (s.contact == Contact::Water)
        solveWaterLimbs(s, 0.f);
      else
        poseAir(s, 0, true);
      return;
    }
    s.coyoteTimer = .12f;
    cache.refresh(obstacles, s.pos, cacheRadius);
    bool climb = s.contact == Contact::Bark;
    V3 guess = climb ? safeUnit(s.gripNormal, {0, 0, 1}) : V3{0, 1, 0};
    auto solid = [](const SurfaceHit &h) {
      return h.kind != SurfaceKind::Water;
    };
    SurfaceHit sup = sweepSurface(s.pos + guess * .05f, guess * -1.f, .5f, .12f,
                                  climb, obstacles, solid);
    if (!sup.found)
      sup = nearestSurface(s.pos, .5f, climb, obstacles, solid, guess);
    V3 N = sup.found ? sup.normal : guess;
    climbUp = tangent({0, 1, 0}, N, s.frame.forward);
    aim = climb ? climbUp : tangent(s.forward(), N, s.frame.forward);
    s.frame = makeFrame(aim, N);
    s.surfaceUp = N;
    if (climb)
      s.gripNormal = N;
    s.velocity = {};
    support = sup;
    height = sup.found ? dot(s.pos - sup.point, N) : RestRig::nominalHeight;
    groundPoint = s.pos - N * height;
    moveBlend = climb ? 1.f : 0.f;
    steepSlope = climb ? 1.f : ramp(.68f, .48f, N.y);
    V3 R = cross(aim, N);
    for (int i = 0; i < 4; ++i) {
      LimbState &L = s.limbs[i];
      V3 ideal = footAnchor(i, climb, aim, R);
      SurfaceHit hit = sweepSurface(ideal + N * .12f, N * -1.f, .34f, .06f,
                                    climb, obstacles, solid);
      L.worldGrip = hit.found ? hit.point : ideal;
      L.gripNormal = hit.found ? hit.normal : N;
      L.surface = hit.found ? hit.kind : sup.kind;
      L.swingStart = L.swingTarget = L.worldGrip;
      L.swingNormal = L.gripNormal;
      L.swingT = 1;
      L.planted = true;
      L.gripStrength = 1;
      L.load = .25f;
    }
    solveLimbs(s);
    syncAngles(s);
  }

  // Air to bark. The forepaws take the bark at once. The hind feet are still
  // in the air, and the torso swings in underneath the two pins as a damped
  // pendulum until both hind feet land. catchStage runs from 0 to 1.
  void beginBarkCatch(RunnerState &s, V3 incomingVel, V3 impactPoint,
                      V3 surfaceNormal, int treeIdx,
                      const ContactMesh *obstacles) {
    using namespace loco;
    if (!ready)
      primeAir(s);
    activeSea = s.seaLevel;
    repair(s);
    if (!finite(incomingVel))
      incomingVel = {};
    if (!finite(impactPoint))
      impactPoint = s.pos;
    cache.refresh(obstacles, s.pos, cacheRadius);
    airborne = false;
    mantle.active = false;
    s.hopping = false;
    s.hopTime = 0.f;
    s.coyoteTimer = .12f;
    s.skidAmount = 0.f;
    s.rig.wallFoldBack = 1.f;
    V3 N = safeUnit(finite(surfaceNormal) ? surfaceNormal : s.gripNormal,
                    {0, 0, 1});
    auto wood = [&](const SurfaceHit &h) {
      return h.kind != SurfaceKind::Water && dot(h.normal, N) > .3f;
    };
    SurfaceHit hit =
        nearestSurface(impactPoint + N * .04f, .26f, true, obstacles, wood, N);
    V3 anchor = impactPoint;
    SurfaceKind kind = SurfaceKind::Bark;
    int tree = treeIdx;
    if (hit.found) {
      anchor = hit.point;
      N = hit.normal;
      kind = hit.kind;
      if (hit.tree >= 0)
        tree = hit.tree;
    }
    V3 heading = tangent(s.frame.forward, N, s.frame.up);
    climbUp = onPlane({0, 1, 0}, N);
    climbUp =
        dot(climbUp, climbUp) > .1f ? safeUnit(climbUp, heading) : heading;
    V3 R = cross(climbUp, N);
    aim = climbUp;
    faceSign = 1;
    wrapLatch = wrapping = holdBack = false;
    yawRate = spin = reverseHold = 0;
    omega = {};
    groundBias = climbHold = wallTime = 0;
    swayPos = 0;

    float speed = length(incomingVel);
    float impact = std::clamp(.42f + .055f * speed, 0.f, 1.f);
    V3 pivot{};
    for (int i : {FL, FR}) {
      LimbState &L = s.limbs[i];
      float x = (i == FL ? -1.f : 1.f) * .076f;
      V3 ideal = anchor + climbUp * .175f + R * x;
      SurfaceHit grip =
          nearestSurface(ideal + N * .05f, .2f, true, obstacles, wood, N);
      // The forepaws take the bark they can reach from where the shoulders
      // are at the moment of impact.
      V3 shoulder = s.frame.toWorldPoint(s.pos, RestRig::root[i]);
      float reach = anatomy().chain[i];
      if (!grip.found || length(grip.point - shoulder) > reach) {
        SurfaceHit near = nearestSurface(shoulder + climbUp * .05f, reach, true,
                                         obstacles, wood, N);
        if (!near.found)
          near = nearestSurface(
              shoulder, reach, true, obstacles,
              [](const SurfaceHit &h) { return h.kind != SurfaceKind::Water; },
              N);
        if (near.found)
          grip = near;
      }
      L.worldGrip = grip.found ? grip.point : ideal;
      L.gripNormal = grip.found ? grip.normal : N;
      L.surface = grip.found ? grip.kind : kind;
      L.swingStart = L.swingTarget = L.worldGrip;
      L.swingNormal = L.gripNormal;
      L.swingT = 1;
      L.planted = true;
      L.gripStrength = 1;
      L.load = .5f;
      aux[i] = {};
      aux[i].kind = L.surface;
      pivot = pivot + L.worldGrip * .5f;
      s.emitPawEvent(i, L.worldGrip, L.gripNormal, impact, L.surface, false);
    }
    float hurry = std::clamp(1.26f - .03f * speed, .93f, 1.16f);
    for (int i : {HL, HR}) {
      LimbState &L = s.limbs[i];
      float x = (i == HL ? -1.f : 1.f) * .084f;
      V3 ideal = anchor - climbUp * .135f + R * x;
      SurfaceHit grip =
          nearestSurface(ideal + N * .05f, .24f, true, obstacles, wood, N);
      V3 from = s.frame.toWorldPoint(s.pos, L.localEnd);
      if (!finite(from) || length(from - s.pos) > .6f)
        from = s.frame.toWorldPoint(s.pos, RestRig::end[i]);
      L.worldGrip = from;
      scriptSwing(s, i, grip.found ? grip.point : ideal,
                  grip.found ? grip.normal : N, grip.found ? grip.kind : kind,
                  (i == HL ? .15f : .19f) * hurry, .035f, N);
    }

    grab = {};
    grab.active = true;
    grab.normal = N;
    grab.pivot = pivot;
    grab.from = s.frame;
    grab.to = makeFrame(climbUp, N);
    grab.d0 = s.pos - pivot;
    // Hanging from the pins: forepaws a forelimb's length above the chest.
    grab.d1 = N * (climbHeight - dot(pivot - anchor, N)) - climbUp * .175f;
    frameDelta(grab.from, grab.to, grab.axis, grab.angle);
    grab.rate = std::min(std::clamp(2.4f + .5f * speed, 2.4f, 8.f),
                         9.f / std::max(grab.angle, .5f));
    grab.squashRate = -.16f * std::clamp(-dot(incomingVel, N), 0.f, 9.f);
    grab.impact = impact;
    grab.last = s.pos;

    s.contact = Contact::Bark;
    s.tree = tree;
    s.surfaceKind = kind;
    s.gripNormal = N;
    s.surfaceUp = N;
    s.catchStage = 0;
    s.mantling = false;
    s.coil = 0;
    s.velocity = {};
    s.climbSlide = impact;
    s.emitVocal(2);
    support = hit;
    height = dot(s.pos - anchor, N);
    groundPoint = anchor;
    moveBlend = 1;
    steepSlope = 1.f;
    solveLimbs(s);
    syncAngles(s);
    lastPos = s.pos;
  }

  // Air to shelf, ground or rock. The paws reach down in two beats, the
  // suspension takes the fall and the run carries on with part of the speed.
  void beginLanding(RunnerState &s, V3 incomingVel, SurfaceKind surf,
                    const ContactMesh *obstacles) {
    using namespace loco;
    if (!ready)
      primeAir(s);
    activeSea = s.seaLevel;
    repair(s);
    if (!finite(incomingVel))
      incomingVel = {};
    cache.refresh(obstacles, s.pos, cacheRadius);
    airborne = false;
    grab.active = false;
    mantle.active = false;
    s.hopping = false;
    s.hopTime = 0.f;
    s.coyoteTimer = .12f;
    s.climbSlide = 0.f;
    auto floor = [](const SurfaceHit &h) {
      return h.kind != SurfaceKind::Water && h.normal.y > .5f;
    };
    SurfaceHit sup = sweepSurface(s.pos + V3{0, .05f, 0}, {0, -1, 0}, .5f, .12f,
                                  false, obstacles, floor);
    V3 N = sup.found ? sup.normal : V3{0, 1, 0};
    V3 slide = onPlane(incomingVel, N) * .80f;
    float speed = length(slide);
    if (speed > 8.2f)
      slide = slide * (8.2f / speed);
    float sink = std::clamp(dot(incomingVel, N) * .45f, -2.4f, 0.f);
    s.velocity = slide + N * sink;
    aim = tangent(s.frame.forward, N, s.forward());
    climbUp = aim;
    faceSign = 1;
    wrapLatch = wrapping = holdBack = false;
    yawRate = spin = reverseHold = 0;
    climbHold = wallTime = 0;
    groundBias = .25f;
    swayPos = 0;
    s.surfaceUp = N;
    s.gripNormal = N;
    support = sup;
    height = sup.found ? dot(s.pos - sup.point, N) : RestRig::nominalHeight;
    groundPoint = s.pos - N * height;
    moveBlend = 1;
    steepSlope = ramp(.68f, .48f, N.y);
    stillTime = 0;

    float impact = std::clamp(length(incomingVel) / 11.f, .2f, 1.f);
    landAssist = .16f;
    landPulse = impact;
    s.rig.expression.z = impact;
    if (surf != SurfaceKind::Shelf)
      s.impact = impact;
    s.cameraShake = std::max(s.cameraShake, impact * .5f);
    if (impact > .55f)
      s.emitVocal(4);
    // A flared arrival comes in nose high and the hind feet meet the ground
    // first. A flat or diving one lands on the forepaws.
    bool hindFirst = dot(s.frame.forward, N) > .12f;
    V3 R = cross(aim, N);
    for (int i = 0; i < 4; ++i) {
      LimbState &L = s.limbs[i];
      bool first = (i >= 2) == hindFirst;
      float time = (first ? .05f : .10f) + (i % 2 ? .014f : 0.f);
      V3 ideal = footAnchor(i, false, aim, R) + slide * time;
      V3 from = s.frame.toWorldPoint(s.pos, L.localEnd);
      if (!finite(from) || length(from - s.pos) > .6f)
        from = s.frame.toWorldPoint(s.pos, RestRig::end[i]);
      L.worldGrip = from;
      SurfaceHit hit = sweepSurface(ideal + N * .12f, N * -1.f, .4f, .06f,
                                    false, obstacles, floor);
      scriptSwing(s, i, hit.found ? hit.point : ideal,
                  hit.found ? hit.normal : N,
                  hit.found ? hit.kind : SurfaceKind::Ground, time, .02f, N);
      aux[i].valid = hit.found;
    }
    gaitPhase = hindFirst ? 0.f : .5f;
    s.catchStage = 0;
    s.mantling = false;
    s.coil = 0;
    s.surfaceKind = sup.found ? sup.kind : surf;
    solveLimbs(s);
    syncAngles(s);
    lastPos = s.pos;
  }

  // One 120 Hz tick on shelf, ground or bark. May leave the animal in
  // Contact::Air after a pounce-hop, coiled takeoff or running leap off an edge.
  void stepSurface(RunnerState &s, Input in, float time,
                   const ContactMesh *obstacles, bool launchRequested) {
    using namespace loco;
    in.bank = std::isfinite(in.bank) ? clampUnit(in.bank) : 0.f;
    in.pitch = std::isfinite(in.pitch) ? clampUnit(in.pitch) : 0.f;
    activeSea = s.seaLevel;
    repair(s);
    if (!ready || length(s.pos - lastPos) > 1.2f)
      resetLimbs(s, obstacles);
    if (!onSurface(s.contact)) {
      if (s.contact == Contact::Air)
        solveAirLimbs(s, time);
      else if (s.contact == Contact::Water)
        solveWaterLimbs(s, time);
      else
        holdPose(s);
      lastPos = s.pos;
      return;
    }
    if (airborne) {
      // Touched down without an explicit begin call.
      if (s.contact == Contact::Bark)
        beginBarkCatch(s, s.velocity, s.pos - s.gripNormal * .15f, s.gripNormal,
                       s.tree, obstacles);
      else
        beginLanding(s, s.velocity, s.surfaceKind, obstacles);
    }
    cache.refresh(obstacles, s.pos, cacheRadius);
    ++ticks;

    s.coyoteTimer = .12f;
    s.jumpBuffer = std::max(0.f, s.jumpBuffer - dt);
    bool hopPressed = in.hop && !hopHeld;
    hopHeld = in.hop;

    bool wantsHop =
        hopPressed ||
        (in.cameraRelative && launchRequested &&
         (s.contact == Contact::Ground || s.contact == Contact::Bark));
    bool wantsWingLaunch = !wantsHop && launchRequested;
    if (s.jumpBuffer > 0.f && s.coil <= 0.f && !wantsHop && !wantsWingLaunch) {
      if (bufferedHop)
        wantsHop = true;
      else
        wantsWingLaunch = true;
      s.jumpBuffer = 0.f;
    }

    if (wantsHop && s.coil <= 0.f) {
      s.jumpBuffer = 0.f;
      pounceHop(s, in, time);
      lastPos = s.pos;
      return;
    }

    // A tap commits the spring. The hind feet stay where they are while the
    // rib cage loads, then both push off together.
    if (wantsWingLaunch && s.coil <= 0) {
      s.coil = dt;
      s.jumpBuffer = 0.f;
      runVelocity = onPlane(s.velocity, s.surfaceUp);
      if (grab.active)
        finishCatch(s);
      mantle.active = false;
      s.mantling = false;
      replantAirborne(s, s.contact == Contact::Bark,
                      s.contact == Contact::Bark ? 0.f : .05f, false,
                      obstacles);
    } else if (s.coil > 0) {
      s.coil += dt;
    }
    if (s.coil >= RunnerState::coilTime - .5f * dt) {
      launch(s, in, time);
      lastPos = s.pos;
      return;
    }

    if (grab.active)
      stepCatch(s, in);
    else if (mantle.active)
      stepMantle(s, in);
    else
      stepBody(s, in, obstacles);
    if (s.contact == Contact::Air) {
      lastPos = s.pos;
      return;
    }
    stepLimbs(s, obstacles);
    solveLimbs(s);
    poseRig(s, in, time);
    syncAngles(s);
    lastPos = s.pos;
  }

  // Coyote-time pounce-hop and pre-landing jump buffer while airborne.
  // Returns true if a coyote pounce-hop was triggered on this tick.
  bool handleAirJump(RunnerState &s, Input in, float time,
                     bool launchRequested) {
    using namespace loco;
    activeSea = s.seaLevel;
    bool hopPressed = in.hop && !hopHeld;
    hopHeld = in.hop;
    s.jumpBuffer = std::max(0.f, s.jumpBuffer - dt);
    bool coyoteActive = s.coyoteTimer > 0.f;
    s.coyoteTimer = std::max(0.f, s.coyoteTimer - dt);

    bool coyoteTrigger =
        coyoteActive &&
        (hopPressed ||
         (in.cameraRelative && launchRequested && !s.flapping && !s.hopping));
    if (coyoteTrigger) {
      s.coyoteTimer = 0.f;
      s.jumpBuffer = 0.f;
      s.hopping = true;
      s.hopTime = 0.f;
      s.flapping = false;
      s.spread = .20f;
      s.releaseTime = .24f;
      V3 dir = s.forward();
      if (in.cameraRelative) {
        V3 camFwd{std::sin(in.cameraYaw), 0.f, -std::cos(in.cameraYaw)};
        V3 camRight{std::cos(in.cameraYaw), 0.f, std::sin(in.cameraYaw)};
        V3 raw = camFwd * in.pitch + camRight * in.bank;
        if (dot(raw, raw) > 1e-4f)
          dir = safeUnit(raw, dir);
      }
      V3 horiz{s.velocity.x, 0.f, s.velocity.z};
      float hSpd = length(horiz);
      V3 pop = dir * (hSpd < 4.5f ? 1.1f : .5f);
      s.velocity = horiz + pop + V3{0.f, std::max(s.velocity.y, 4.4f), 0.f};
      s.emitVocal(1);
      (void)time;
      return true;
    }
    if (hopPressed) {
      s.jumpBuffer = .14f;
      bufferedHop = true;
    } else if (launchRequested && !s.hopping && !s.flapping &&
               s.velocity.y < -1.2f && s.landingAnticipation > .25f) {
      s.jumpBuffer = .14f;
      bufferedHop = in.cameraRelative;
    }
    return false;
  }

  // Flight pose (and automatic dispatch to water dog-paddle when afloat).
  // Forelegs tuck under the chest and hind legs trail in cruise, the hind legs
  // kick back through the takeoff burst, and all four reach for the landing as
  // the wings flare. Local joints are valid every tick.
  void solveAirLimbs(RunnerState &s, float time) {
    if (s.contact == Contact::Water) {
      solveWaterLimbs(s, time);
      return;
    }
    bool snap = !ready;
    if (!ready)
      primeAir(s);
    activeSea = s.seaLevel;
    repair(s);
    airborne = true;
    grab.active = false;
    mantle.active = false;
    s.mantling = false;
    lastPos = s.pos;
    poseAir(s, time, snap);
  }

  // Genuine diagonal dog-paddle swimming cycle when afloat in Contact::Water.
  void solveWaterLimbs(RunnerState &s, float time) {
    using namespace loco;
    const Anatomy &an = anatomy();
    bool snap = !ready;
    if (!ready)
      primeAir(s);
    activeSea = s.seaLevel;
    repair(s);
    (void)time;
    airborne = true;
    grab.active = false;
    mantle.active = false;
    s.mantling = false;
    s.hopping = false;
    s.hopTime = 0.f;
    s.coyoteTimer = 0.f;
    s.skidAmount += (0.f - s.skidAmount) * blend(12.f);
    s.climbSlide += (0.f - s.climbSlide) * blend(12.f);
    landPulse *= std::exp(-dt * 8.f);
    airLimbVel = {};
    airAccelLocal = {};
    prevAirVel = s.velocity;
    airTime = 0.f;

    float spd = std::hypot(s.velocity.x, s.velocity.z);
    float freq = 1.85f + 1.95f * saturate(spd / 1.4f);
    swimPhase = std::fmod(swimPhase + dt * 2.f * pi * freq, 2000.f * pi);
    float strokeAmp = .68f + .32f * saturate(spd / 1.1f);
    static constexpr float offsets[4]{0.f, pi, 1.2f * pi, .2f * pi};

    for (int i = 0; i < 4; ++i) {
      LimbState &L = s.limbs[i];
      bool fore = i < 2;
      float side = i % 2 ? 1.f : -1.f;
      float ph = swimPhase + offsets[i];
      float c = std::cos(ph), sn = std::sin(ph);
      V3 root = RestRig::root[i];
      V3 goal;
      if (fore) {
        // Forepaws reach forward (-Z), press down & sweep aft on power stroke.
        goal = root + V3{side * (.016f + .010f * sn),
                         -.108f + .038f * strokeAmp * sn,
                         -.048f + .072f * strokeAmp * c};
      } else {
        // Hindlegs alternate pushing downward and aft (+Z).
        goal = root + V3{side * (.020f + .008f * sn),
                         -.102f + .034f * strokeAmp * sn,
                         .032f - .066f * strokeAmp * c};
      }
      V3 sole = safeUnit(V3{0.f, .6f, fore ? .8f : -.8f}, {0, 1, 0});
      V3 now = L.planted ? s.frame.toLocalPoint(s.pos, L.worldGrip) : L.localEnd;
      if (snap || !finite(now) || length(now - root) > 2.f * an.chain[i])
        now = goal;
      now = lerp(now, goal, snap ? 1.f : blend(20.f));
      solveTwoBoneIK(i, now, sole, L);
      L.planted = false;
      L.swingT = 1;
      L.surface = SurfaceKind::Water;
      L.gripStrength += (0.f - L.gripStrength) * blend(30.f);
      L.load += (0.f - L.load) * blend(30.f);
      L.worldGrip = s.frame.toWorldPoint(s.pos, L.localEnd);
      L.gripNormal = s.frame.toWorldDir(L.localNormal);
      L.swingStart = L.swingTarget = L.worldGrip;
      L.swingNormal = L.gripNormal;
    }

    float yawDelta = std::remainder(s.yaw - s.bodyYaw, 2.f * pi);
    V3 spine{clampUnit(.16f * std::sin(swimPhase) + .35f * yawDelta),
             clampUnit(.14f + .06f * std::cos(2.f * swimPhase)),
             clampUnit(.14f * std::sin(swimPhase))};
    V3 head{clampUnit(.45f * yawDelta), .18f, 0.f};
    V3 ears{.35f, .35f, .28f};

    life.clock += dt;
    life.settled += (0.f - life.settled) * blend(9.f);
    life.shakeT = -1;
    life.wetShaking = false;
    life.tickBlink(s, 0.f);
    s.wetLevel = std::min(1.f, s.wetLevel + dt * 1.4f);
    float exertRate = spd > .2f ? .20f * saturate(spd / 1.2f) : -.10f;
    s.exertion = saturate(s.exertion + exertRate * dt);
    s.rig.expression = {s.blink, s.exertion, 0.f};
    s.rig.climbTail = lerp(s.rig.climbTail, {}, blend(12.f));
    s.rig.wallFoldBack += (0.f - s.rig.wallFoldBack) * blend(12.f);
    s.rig.life = {};
    s.rig.trim = {};

    s.rig.spine = lerp(s.rig.spine, spine, blend(14.f));
    headBase = lerp(headBase, head, blend(10.f));
    earBase = lerp(earBase, ears, blend(9.f));
    s.rig.head = headBase;
    s.rig.ears = earBase;
    TailDrive td;
    td.rootYaw = -.42f * clampUnit(yawDelta);
    td.rootPitch = -.04f;
    td.tipCurlYaw = .22f * std::sin(swimPhase + .9f);
    td.tipCurlPitch = .08f;
    td.roll = .38f * std::cos(swimPhase) + .25f * clampUnit(yawDelta);
    td.waveAmpYaw = .34f + .22f * saturate(spd / 1.5f);
    td.waveAmpPitch = .06f;
    td.wavePhase = swimPhase;
    td.waveLag = 1.12f;
    td.gravityWeight = .15f;
    td.aeroStraighten = .20f * saturate(spd / 2.f);
    td.minPitch = -.45f;
    td.flutter = .12f;
    stepTailChain(s, dt, yawDelta * 2.f, td, dt <= 0.f);
    s.groundSpeed += (0.f - s.groundSpeed) * blend(8.f);
    s.gaitBlend += (0.f - s.gaitBlend) * blend(8.f);
    s.climbing += (0.f - s.climbing) * blend(12.f);
    lastPos = s.pos;
  }

  // What a paw reaching from `origin` along `dir` meets within `radius`:
  // habitat wood and rock, both stump tops and sides, or the ground. A thin
  // branch beside the line of reach counts, which is how paws grab limbs.
  SurfaceHit probeSurface(V3 origin, V3 dir, float radius, bool preferBark,
                          const ContactMesh *obstacles) {
    auto solid = [](const SurfaceHit &h) {
      return h.kind != SurfaceKind::Water;
    };
    if (!loco::finite(origin) || !(radius > 0))
      return {};
    if (!loco::finite(dir) || dot(dir, dir) < 1e-8f)
      return nearestSurface(origin, radius, preferBark, obstacles, solid,
                            {0, 1, 0});
    float thickness = std::clamp(.35f * radius, .05f, .12f);
    return sweepSurface(origin, dir, radius, thickness, preferBark, obstacles,
                        solid);
  }

  static void solveTwoBoneIK(int limb, V3 localTarget, V3 localNormal,
                             LimbState &out) {
    loco::solveTwoBoneIK(limb, localTarget, localNormal, out);
  }

  // A host that re-centres its coordinates in mid-stride moves every position
  // the solver holds by the same `shift`. The caller shifts RunnerState.
  void rebase(V3 shift) {
    lastPos = lastPos + shift;
    groundPoint = groundPoint + shift;
    support.point = support.point + shift;
    cache.center = cache.center + shift;
    for (auto &a : aux) {
      a.liftPos = a.liftPos + shift;
      a.pendTarget = a.pendTarget + shift;
    }
    grab.pivot = grab.pivot + shift;
    grab.last = grab.last + shift;
    for (V3 *p : {&mantle.p0, &mantle.p1, &mantle.p2, &mantle.last})
      *p = *p + shift;
  }

private:
  static constexpr float cacheRadius = 2.f;
  static constexpr float climbHeight = .094f; // torso hugs close to rock/bark
  static constexpr float bellyFloor = .068f;

  struct LimbAux {
    V3 fromNormal{0, 1, 0}, toNormal{0, 1, 0};
    V3 liftPos{}; // torso position when the paw left its hold
    SurfaceKind kind = SurfaceKind::Ground;
    float stanceAge = 1.f;
    bool valid = true;     // the swing target lies on a real surface
    bool scripted = false; // swing set by a catch, landing or mantle
    bool retried = false;  // already re-aimed once at touchdown
    bool refined = false;  // late-swing surface refinement already run
    // A choreographed step that waits its turn.
    bool pending = false;
    float delay = 0, pendTime = 0, pendLift = 0;
    V3 pendTarget{}, pendNormal{0, 1, 0};
    SurfaceKind pendKind = SurfaceKind::Ground;
  };

  // Forepaws pinned, torso swinging in under them.
  struct Catch {
    bool active = false;
    float t = 0, w = 0, rate = 0, angle = 0;
    float squash = 0, squashRate = 0, impact = 0;
    V3 pivot{}, d0{}, d1{}, axis{1, 0, 0}, normal{0, 0, 1}, last{};
    BodyFrame from{}, to{};
  };

  // Hauling over a lip onto a flat top.
  struct Mantle {
    bool active = false;
    float t = 0;
    V3 p0{}, p1{}, p2{}, last{}, wall{0, 0, 1}, top{0, 1, 0}, axis{1, 0, 0};
    float angle = 0, pace = 0;
    BodyFrame from{}, to{};
    int tree = -1;
    SurfaceKind kind = SurfaceKind::Ground;
  };

  bool ready = false, airborne = false;
  V3 lastPos{};
  int ticks = 0;
  loco::FaceCache cache;

  // Steering and facing
  V3 aim{0, 0, -1};    // where the animal means to face, along the surface
  V3 climbUp{0, 1, 0}; // uphill along a steep surface
  float yawRate = 0;   // ground steering, rad/s, positive to the right
  float spin = 0;      // rate of `aim` about the surface normal
  float faceSign = 1;  // +1 head up the bark, -1 head down
  float reverseHold = 0, turnSide = 1;
  bool wrapLatch = false, wrapping = false, holdBack = false;
  bool rebased = false; // a control step replaced surface and velocity
  float wrapTime = 0;

  // Torso
  V3 omega{};       // angular velocity of the torso
  V3 runVelocity{}; // ground velocity stored through the coil
  V3 groundPoint{}; // surface point under the torso
  SurfaceHit support;
  float height = RestRig::nominalHeight;
  float moveBlend = 0, stillTime = 0, swayPos = 0, haul = 0;
  Liveliness life;
  V3 headBase{}, earBase{}; // head and ears before the quick movements
  float groundBias = 0, landAssist = 0, landPulse = 0, supportLost = 0;
  float climbHold = 0; // time left before a fresh climb may level out
  V3 wallNormal{0, 0, 1};
  float wallTime = 0;
  float vault = 0,
        vaultTime = 0; // upward speed owed to a jump, and its cooldown

  // Limbs
  float gaitPhase = 0, lastPace = 0, cruise = 0;
  float activeSea = sea;
  float stalkBlend = 0.f;
  float steepSlope = 0.f;
  float leadSign = 1.f, leadBlend = 1.f;
  float swimPhase = 0.f;
  bool hopHeld = false, bufferedHop = false;
  std::array<float, 4> tailYawVel{}, tailPitchVel{};
  float tailRollVel = 0.f;
  V3 prevTailBodyVel{};
  float prevTailYawRate = 0.f;
  bool tailPrimed = false;
  std::array<V3, 4> airLimbVel{};
  V3 prevAirVel{};
  V3 airAccelLocal{};
  float airTime = 0.f;
  std::array<LimbAux, 4> aux{};
  Catch grab;
  Mantle mantle;

  struct TailDrive {
    float rootYaw = 0.f, rootPitch = 0.f;
    float tipCurlYaw = 0.f, tipCurlPitch = 0.f;
    float roll = 0.f;
    float waveAmpYaw = 0.f, waveAmpPitch = 0.f;
    float wavePhase = 0.f, waveLag = 1.0f;
    float gravityWeight = .65f;
    float aeroStraighten = 0.f;
    float minPitch = -.62f;
    float flutter = 0.f;
    float stiffnessScale = 1.f;
  };

  // 4-station coupled whip-chain tail physics: root muscular drive propagates
  // down three progressively softer segments with parent acceleration coupling,
  // pure traveling S-waves, body inertia, gravity drape, aero tension, and roll.
  void stepTailChain(RunnerState &s, float dt, float yawRate,
                     const TailDrive &d, bool snap = false) {
    using namespace loco;
    static constexpr float kWn[4] = {13.0f, 8.6f, 6.2f, 4.7f};
    static constexpr float kZeta[4] = {.52f, .36f, .28f, .22f};
    static constexpr float kPostureW[4] = {1.f, .76f, .52f, .30f};
    static constexpr float kParentMix[4] = {0.f, .36f, .38f, .36f};
    static constexpr float kWaveGain[4] = {.58f, .96f, 1.32f, 1.65f};
    static constexpr float kCurlW[4] = {0.f, .22f, .58f, 1.f};
    static constexpr float kRestP[4] = {.06f, -.14f, -.06f, .28f};
    static constexpr float kCouple[4] = {0.f, .44f, .54f, .62f};
    static constexpr float kInert[4] = {.24f, .66f, 1.12f, 1.56f};

    float aero = saturate(d.aeroStraighten);
    float stiff = std::clamp(d.stiffnessScale, .65f, 1.6f) * (1.f + .36f * aero);
    float restScale = 1.f - .72f * aero;
    // Project world gravity (0, -1, 0) into body-local axes (+X right, +Y dorsal).
    float gRight = -s.frame.right.y;
    float gUp = -s.frame.up.y;

    float safeDt = std::clamp(dt, 0.f, .025f);
    float accR = 0.f, accU = 0.f, yawAcc = 0.f;
    if (snap || !tailPrimed || safeDt < 1e-5f) {
      prevTailBodyVel = s.velocity;
      prevTailYawRate = yawRate;
      tailPrimed = true;
    } else {
      V3 dv = s.velocity - prevTailBodyVel;
      prevTailBodyVel = s.velocity;
      if (dot(dv, dv) < 64.f) {
        V3 aWorld = dv * (1.f / safeDt);
        accR = std::clamp(dot(aWorld, s.frame.right), -26.f, 26.f);
        accU = std::clamp(dot(aWorld, s.frame.up), -26.f, 26.f);
      }
      yawAcc = std::clamp((yawRate - prevTailYawRate) / safeDt, -28.f, 28.f);
      prevTailYawRate = yawRate;
    }

    auto evalStaticGoal = [&](int j, float parentY, float parentP, float &gY,
                              float &gP) {
      float ph = d.wavePhase - float(j) * d.waveLag;
      float sw = std::sin(ph);
      float cw = std::cos(ph);
      float postY = d.rootYaw * kPostureW[j] + d.tipCurlYaw * kCurlW[j] +
                    d.gravityWeight * (.18f * float(j)) * gRight;
      float postP = d.rootPitch * kPostureW[j] + kRestP[j] * restScale +
                    d.tipCurlPitch * kCurlW[j] +
                    d.gravityWeight * (.15f * float(j)) * gUp;
      float waveY = d.waveAmpYaw * kWaveGain[j] * sw;
      float waveP = d.waveAmpPitch * kWaveGain[j] * cw;
      if (j == 0) {
        gY = postY + waveY;
        gP = postP + waveP;
      } else {
        // Blend gentle parent follow with independent traveling S-wave so base
        // and tip cleanly oppose each other into sinuous whips instead of locking.
        float pm = kParentMix[j] * (1.f - .25f * aero);
        gY = mix(postY, parentY, pm) + waveY;
        gP = mix(postP, parentP, pm) + waveP;
      }
      gY = std::clamp(gY, -1.35f, 1.35f);
      gP = std::clamp(gP, d.minPitch, 1.28f);
    };

    if (snap || safeDt < 1e-5f) {
      for (int j = 0; j < 4; ++j) {
        float gY = 0.f, gP = 0.f;
        evalStaticGoal(j, j > 0 ? s.rig.tailYaw[j - 1] : 0.f,
                       j > 0 ? s.rig.tailPitch[j - 1] : 0.f, gY, gP);
        s.rig.tailYaw[j] = gY;
        s.rig.tailPitch[j] = gP;
        tailYawVel[j] = 0.f;
        tailPitchVel[j] = 0.f;
      }
      s.rig.tailRoll = std::clamp(
          d.roll + .55f * (s.rig.tailYaw[2] - s.rig.tailYaw[0]), -1.25f, 1.25f);
      tailRollVel = 0.f;
      s.rig.tailFlutter = saturate(d.flutter);
      s.rig.tail = {clampUnit(s.rig.tailYaw[1] * .85f),
                    clampUnit(s.rig.tailPitch[1] * .85f),
                    clampUnit((s.rig.tailYaw[3] - s.rig.tailYaw[1]) * 1.1f)};
      return;
    }

    const int steps = safeDt > .010f ? 2 : 1;
    const float h = safeDt / float(steps);
    const float coupleScale = 1.f - .45f * aero;
    for (int step = 0; step < steps; ++step) {
      float parentAccY = 0.f, parentAccP = 0.f;
      for (int j = 0; j < 4; ++j) {
        float gY = 0.f, gP = 0.f;
        evalStaticGoal(j, j > 0 ? s.rig.tailYaw[j - 1] : 0.f,
                       j > 0 ? s.rig.tailPitch[j - 1] : 0.f, gY, gP);
        float wn = kWn[j] * stiff;
        float k = wn * wn;
        float c = 2.f * kZeta[j] * wn;

        // Real physical whip inertia: parent angular acceleration + body motion
        // push distal links in the opposite direction, creating living S-curves.
        float inertY = (-0.34f * accR - 0.42f * yawRate - 0.065f * yawAcc) *
                       kInert[j] * coupleScale;
        float inertP = (-0.30f * accU) * kInert[j] * coupleScale;
        float whipY = -kCouple[j] * coupleScale * parentAccY;
        float whipP = -kCouple[j] * coupleScale * parentAccP;

        float aY = (gY - s.rig.tailYaw[j]) * k - tailYawVel[j] * c +
                   inertY * 15.f + whipY;
        float aP = (gP - s.rig.tailPitch[j]) * k - tailPitchVel[j] * c +
                   inertP * 15.f + whipP;
        aY = std::clamp(aY, -190.f, 190.f);
        aP = std::clamp(aP, -190.f, 190.f);

        tailYawVel[j] = std::clamp(tailYawVel[j] + aY * h, -16.f, 16.f);
        tailPitchVel[j] = std::clamp(tailPitchVel[j] + aP * h, -16.f, 16.f);
        s.rig.tailYaw[j] += tailYawVel[j] * h;
        s.rig.tailPitch[j] += tailPitchVel[j] * h;

        if (s.rig.tailYaw[j] < -1.35f) {
          s.rig.tailYaw[j] = -1.35f;
          if (tailYawVel[j] < 0.f)
            tailYawVel[j] *= -.28f;
        } else if (s.rig.tailYaw[j] > 1.35f) {
          s.rig.tailYaw[j] = 1.35f;
          if (tailYawVel[j] > 0.f)
            tailYawVel[j] *= -.28f;
        }
        if (s.rig.tailPitch[j] < d.minPitch) {
          s.rig.tailPitch[j] = d.minPitch;
          if (tailPitchVel[j] < 0.f)
            tailPitchVel[j] *= -.22f;
        } else if (s.rig.tailPitch[j] > 1.28f) {
          s.rig.tailPitch[j] = 1.28f;
          if (tailPitchVel[j] > 0.f)
            tailPitchVel[j] *= -.28f;
        }
        parentAccY = aY;
        parentAccP = aP;
      }

      // Leaf-vane axial roll banks naturally into tail whip arcs & flight turns.
      float rollGoal = std::clamp(
          d.roll + .62f * (s.rig.tailYaw[2] - s.rig.tailYaw[0]) +
              .32f * std::clamp(tailYawVel[2] * .12f, -1.f, 1.f),
          -1.25f, 1.25f);
      float rollAcc = (rollGoal - s.rig.tailRoll) * 86.f - tailRollVel * 7.2f;
      tailRollVel = std::clamp(tailRollVel + rollAcc * h, -14.f, 14.f);
      s.rig.tailRoll =
          std::clamp(s.rig.tailRoll + tailRollVel * h, -1.25f, 1.25f);
    }

    s.rig.tailFlutter +=
        (saturate(d.flutter) - s.rig.tailFlutter) * (1.f - std::exp(-safeDt * 12.f));
    s.rig.tail = {clampUnit(s.rig.tailYaw[1] * .85f),
                  clampUnit(s.rig.tailPitch[1] * .85f),
                  clampUnit((s.rig.tailYaw[3] - s.rig.tailYaw[1]) * 1.1f)};
  }

  static V3 wallRight(V3 up, V3 N, const Input &in) {
    V3 side = cross(up, N);
    if (!in.cameraRelative)
      return side;
    V3 camRight{std::cos(in.cameraYaw), 0.f, std::sin(in.cameraYaw)};
    V3 proj = loco::onPlane(camRight, N);
    proj = proj - up * dot(proj, up);
    if (dot(proj, proj) > 1e-4f)
      return safeUnit(proj, side);
    return side;
  }

  static bool onSurface(Contact c) {
    return c == Contact::Shelf || c == Contact::Ground || c == Contact::Bark;
  }
  static int plantedCount(const RunnerState &s) {
    int n = 0;
    for (const auto &l : s.limbs)
      n += l.planted;
    return n;
  }

  void repair(RunnerState &s) const {
    using namespace loco;
    if (!finite(s.pos))
      s.pos = finite(lastPos) ? lastPos : V3{};
    if (!finite(s.velocity))
      s.velocity = {};
    if (!std::isfinite(s.yaw))
      s.yaw = 0;
    const BodyFrame &f = s.frame;
    bool sound = finite(f.right) && finite(f.up) && finite(f.forward) &&
                 dot(f.up, f.up) > .25f && dot(f.forward, f.forward) > .25f &&
                 std::abs(dot(unit(f.up), unit(f.forward))) < .98f;
    if (!sound)
      s.frame = BodyFrame::fromYawPitchBank(s.yaw, 0, 0);
    if (!finite(s.surfaceUp) || dot(s.surfaceUp, s.surfaceUp) < .25f)
      s.surfaceUp = {0, 1, 0};
    if (!finite(s.gripNormal) || dot(s.gripNormal, s.gripNormal) < .25f)
      s.gripNormal = {0, 1, 0};
  }

  void primeAir(RunnerState &s) {
    ready = true;
    lastPos = s.pos;
    airLimbVel = {};
    airAccelLocal = {};
    prevAirVel = s.velocity;
    airTime = 0.f;
    for (int i = 0; i < 4; ++i) {
      s.limbs[i].localEnd = RestRig::end[i];
      s.limbs[i].planted = false;
    }
  }

  // Nearest surface of any kind to p. Wood and rock come from the habitat
  // triangles, the two stumps from their solid cylinders and the ground from
  // the terrain height. `accept` filters candidates one by one.
  template <class Accept>
  SurfaceHit nearestSurface(V3 p, float radius, bool preferBark,
                            const ContactMesh *obstacles, Accept &&accept,
                            V3 facing) {
    using namespace loco;
    SurfaceHit best;
    if (!finite(p) || !(radius > 0))
      return best;
    float bestScore = radius;
    auto consider = [&](const SurfaceHit &h, float bias) {
      if (h.found && h.distance + bias < bestScore) {
        best = h;
        bestScore = h.distance + bias;
      }
    };
    SurfaceHit bark, rock;
    if (obstacles) {
      if (cache.covers(obstacles, p, radius)) {
        for (const auto &e : cache.entries) {
          if (p.x + radius < e.lo.x || p.x - radius > e.hi.x ||
              p.y + radius < e.lo.y || p.y - radius > e.hi.y ||
              p.z + radius < e.lo.z || p.z - radius > e.hi.z)
            continue;
          V3 q = ContactMesh::nearest(p, e.face);
          V3 d = p - q;
          float d2 = dot(d, d);
          SurfaceHit &slot = e.face.bark ? bark : rock;
          if (d2 >= radius * radius ||
              (slot.found && d2 >= slot.distance * slot.distance))
            continue;
          SurfaceHit h;
          h.point = q;
          h.distance = std::sqrt(d2);
          h.normal = e.face.closed && dot(d, e.face.normal) < 0.f ? e.face.normal
                     : h.distance > 1e-4f                       ? d * (1.f / h.distance)
                     : dot(e.face.normal, facing) < 0           ? e.face.normal * -1.f
                                                                : e.face.normal;
          h.kind = e.face.bark ? SurfaceKind::Bark : SurfaceKind::Rock;
          h.found = true;
          if (accept(h))
            slot = h;
        }
      } else {
        auto convert = [&](const ContactMesh::Hit &m) {
          SurfaceHit h;
          if (!m.found)
            return h;
          h.point = m.point;
          h.normal = m.normal;
          h.distance = length(p - m.point);
          h.kind = m.bark ? SurfaceKind::Bark : SurfaceKind::Rock;
          h.found = accept(h);
          return h;
        };
        SurfaceHit any = convert(obstacles->query(p, radius, false));
        (any.kind == SurfaceKind::Bark ? bark : rock) = any;
        if (!bark.found && preferBark)
          bark = convert(obstacles->query(p, radius, true));
      }
      if (bark.found)
        bark.tree = perchNear(bark.point);
      consider(bark, preferBark ? -.05f : 0.f);
      consider(rock, 0.f);
    }
    for (int i = 0; i < 2; ++i) {
      auto c = perch(i);
      float reach = c.radius + radius + .05f;
      float hx = p.x - c.center.x, hz = p.z - c.center.z;
      if (hx * hx + hz * hz > reach * reach || p.y > c.center.y + radius + .05f)
        continue;
      SurfaceHit top = perchTop(i, p);
      if (top.distance < radius && accept(top))
        consider(top, 0.f);
      // Where the habitat mesh is loaded, its fluted shell is the skin of the
      // stump. The cylinder wall only stands in where no shell is in reach.
      if (bark.found)
        continue;
      SurfaceHit side = perchSide(i, p);
      if (side.found && side.distance < radius && accept(side))
        consider(side, 0.f);
    }
    float ground = floorHeight(p.x, p.z);
    float gap = p.y - ground;
    if (gap < 2.2f * radius + .1f) {
      V3 n = floorNormal(p.x, p.z);
      float d = gap * n.y;
      if (d < radius) {
        SurfaceHit h;
        h.found = true;
        h.normal = n;
        h.distance = std::max(d, 0.f);
        h.point = p - n * d;
        h.point.y = floorHeight(h.point.x, h.point.z);
        h.kind = h.point.y <= activeSea + 1e-3f ? SurfaceKind::Water
                                                : SurfaceKind::Ground;
        if (accept(h))
          consider(h, 0.f);
      }
    }
    return best;
  }

  // First surface met by a ball of the given thickness travelling from
  // `origin` along `dir`. Hit distance is measured along the path.
  template <class Accept>
  SurfaceHit sweepSurface(V3 origin, V3 dir, float reach, float thickness,
                          bool preferBark, const ContactMesh *obstacles,
                          Accept &&accept) {
    SurfaceHit best;
    if (!loco::finite(origin) || !loco::finite(dir) || !(thickness > 0))
      return best;
    dir = safeUnit(dir, {0, -1, 0});
    // Samples no further apart than the ball is thick, so a surface between
    // two of them is always seen from its outer side first.
    int steps = std::clamp(int(std::ceil(reach / thickness)), 1, 12);
    float bestScore = 1e9f;
    for (int k = 0; k <= steps; ++k) {
      float t = reach * float(k) / float(steps);
      if (t > bestScore)
        break;
      SurfaceHit h = nearestSurface(origin + dir * t, thickness, preferBark,
                                    obstacles, accept, dir * -1.f);
      if (h.found && t + h.distance < bestScore) {
        bestScore = t + h.distance;
        best = h;
        best.distance = bestScore;
      }
    }
    return best;
  }

  // Neutral paw position on the surface beneath the torso. Standing still
  // uses the sculpted rest stance. Moving uses a symmetric stance centred
  // under each shoulder and hip; climbing splays all four paws wide with long
  // fore-reach and tucked spring-loaded hind feet.
  V3 footAnchor(int i, bool climb, V3 F, V3 R) const {
    using namespace loco;
    float side = i % 2 ? 1.f : -1.f;
    bool fore = i < 2;
    float m = climb ? 1.f : moveBlend;
    float splay = climb ? 1.f : steepSlope * .55f;
    float walkX = side * (fore ? .046f : .056f);
    float climbX = side * (fore ? .090f : .094f);
    float x = mix(RestRig::end[i].x, mix(walkX, climbX, splay), m);
    float walkF = fore ? .105f : -.085f;
    float climbF = fore ? .135f : -.065f;
    float f = mix(-RestRig::end[i].z, mix(walkF, climbF, splay), m);
    return groundPoint + R * x + F * f;
  }

  // Pulls a planned landing point in until the limb can stand on it without
  // strain once the torso has arrived over it.
  V3 withinReach(const RunnerState &s, int i, V3 ideal, V3 N,
                 float time) const {
    using namespace loco;
    V3 hip = s.frame.toWorldPoint(s.pos, RestRig::root[i]) +
             onPlane(s.velocity, N) * time;
    V3 to = ideal - hip;
    float drop = dot(to, N);
    V3 flat = to - N * drop;
    float most = 1.04f * anatomy().chain[i];
    float room = most * most - drop * drop;
    float span = room > 0 ? std::sqrt(room) : 0.f;
    float d = length(flat);
    return d > span && d > 1e-5f ? ideal - flat * (1.f - span / d) : ideal;
  }

  // Paws caught in the air by a sudden change of plan come straight down
  // onto the nearest hold under their own hip or shoulder.
  void replantAirborne(RunnerState &s, bool climb, float lead, bool hindOnly,
                       const ContactMesh *obstacles) {
    using namespace loco;
    V3 N = s.surfaceUp, F = tangent(aim, N, s.frame.forward);
    V3 R = cross(F, N);
    for (int i = hindOnly ? 2 : 0; i < 4; ++i) {
      LimbState &L = s.limbs[i];
      if (L.planted)
        continue;
      V3 ideal = footAnchor(i, climb, F, R) + F * lead;
      planFoothold(s, i, withinReach(s, i, ideal, N, .035f), N, climb, .035f,
                   obstacles);
      aux[i].liftPos = s.pos;
      aux[i].scripted = true;
      aux[i].pending = false;
      aux[i].refined = false;
      aux[i].retried = false;
      L.swingStart = L.worldGrip;
      L.swingT = 0;
      L.swingDuration = .035f;
      L.swingLift = .01f;
    }
  }

  // Sets a limb swinging to a chosen hold, outside the gait.
  void scriptSwing(RunnerState &s, int i, V3 target, V3 normal,
                   SurfaceKind kind, float time, float lift, V3 N) {
    LimbState &L = s.limbs[i];
    LimbAux &A = aux[i];
    A.fromNormal = L.planted ? L.gripNormal : N;
    A.liftPos = s.pos;
    A.toNormal = normal;
    A.kind = kind;
    A.valid = true;
    A.scripted = true;
    A.pending = false;
    A.refined = false;
    A.retried = false;
    A.stanceAge = 0;
    L.planted = false;
    L.swingT = 0;
    L.swingStart = L.worldGrip;
    L.swingTarget = target;
    L.swingDuration = std::max(time, .03f);
    L.swingLift = lift;
    L.swingNormal = safeUnit(A.fromNormal + A.toNormal, N);
  }
  void queueSwing(int i, V3 target, V3 normal, SurfaceKind kind, float time,
                  float lift, float delay) {
    LimbAux &A = aux[i];
    A.pending = true;
    A.delay = delay;
    A.pendTarget = target;
    A.pendNormal = normal;
    A.pendKind = kind;
    A.pendTime = time;
    A.pendLift = lift;
  }

  // Where a paw reaching for `ideal` will actually meet the world. With a
  // clear line from the hip the paw lands on the surface at the ideal point.
  // Rising ground in the way is stood on where the reach meets it. A face too
  // steep to stand on is stepped over if it is a low ledge and stopped short
  // of if it is a wall. With nothing under the ideal point the paw takes the
  // nearest thing it can grasp, such as a lip or a twig.
  void planFoothold(RunnerState &s, int i, V3 ideal, V3 N, bool climb,
                    float time, const ContactMesh *obstacles) {
    using namespace loco;
    LimbState &L = s.limbs[i];
    LimbAux &A = aux[i];
    V3 hip = s.frame.toWorldPoint(s.pos, RestRig::root[i]);
    float slope = climb ? .05f : .45f;
    auto solid = [](const SurfaceHit &h) {
      return h.kind != SurfaceKind::Water;
    };
    auto standable = [&](const SurfaceHit &h) {
      return h.kind != SurfaceKind::Water && dot(h.normal, N) > slope;
    };
    auto below = [&](V3 from, float reach) {
      return sweepSurface(from, N * -1.f, reach, .05f, climb, obstacles,
                          standable);
    };
    auto blocked = [&](V3 to) {
      V3 line = to - hip;
      return sweepSurface(hip, line, length(line), .03f, climb, obstacles,
                          solid);
    };
    SurfaceHit hit;
    SurfaceHit wall = blocked(ideal + N * .05f);
    if (!wall.found) {
      hit = below(ideal + N * .10f, .32f);
    } else if (standable(wall)) {
      hit = wall;
    } else {
      V3 over = ideal + N * .30f;
      if (!blocked(over).found)
        hit = below(over, .52f);
      if (!hit.found)
        hit = below(wall.point + wall.normal * .06f + N * .06f, .3f);
    }
    auto graspable = [&](const SurfaceHit &h) {
      return h.kind != SurfaceKind::Water && dot(h.normal, N) > -.35f;
    };
    if (!hit.found)
      hit = nearestSurface(ideal, .2f, climb, obstacles, graspable, N);
    // A hold the limb could not stand on once the torso arrives is no hold.
    // The nearest thing to the hip itself is always within reach.
    V3 arrival = hip + s.velocity * time;
    float most = 1.07f * anatomy().chain[i];
    if (hit.found && length(hit.point - arrival) > most)
      hit = nearestSurface(arrival, most, climb, obstacles, graspable, N);
    A.valid = hit.found;
    L.swingTarget = hit.found ? hit.point : ideal;
    A.toNormal = hit.found ? hit.normal : N;
    A.kind = hit.found ? hit.kind : SurfaceKind::None;
  }

  // Surface under the belly. Looks along the torso's own down first, so a
  // wall beside the animal is not mistaken for the floor, then all around,
  // which is what carries the torso over a lip or round a branch.
  SurfaceHit senseSupport(const RunnerState &s, bool climb,
                          const ContactMesh *obstacles) {
    V3 ref = s.surfaceUp;
    float facing = climb ? 0.f : .2f;
    if (groundBias > 0 && !climb) {
      ref = {0, 1, 0};
      facing = .55f;
    }
    auto under = [&](const SurfaceHit &h) {
      return h.kind != SurfaceKind::Water && dot(h.normal, ref) > facing;
    };
    SurfaceHit hit = sweepSurface(s.pos + ref * .03f, ref * -1.f, .42f, .11f,
                                  climb, obstacles, under);
    if (!hit.found)
      hit = nearestSurface(
          s.pos, .46f, climb, obstacles,
          [&](const SurfaceHit &h) {
            return h.kind != SurfaceKind::Water &&
                   (climb || dot(h.normal, ref) > -.2f);
          },
          ref);
    // On the ground, a bound, a vault or a step off a low ledge is still
    // running: the ground is just further below for a moment.
    if (!hit.found && !climb)
      hit = sweepSurface(s.pos - ref * .36f, ref * -1.f, .62f, .11f, false,
                         obstacles, under);
    return hit;
  }

  float standHeight(const RunnerState &s, bool climb) const {
    using namespace loco;
    float coil = ease(s.coil / RunnerState::coilTime);
    if (climb) {
      float steep = saturate((.68f - s.surfaceUp.y) / .55f);
      float base = mix(.098f, .092f, steep);
      float moving = saturate(s.groundSpeed / .8f);
      float forePull = std::max(pullOf(s, FL), pullOf(s, FR));
      float reachLift =
          .5f * (float(!s.limbs[FL].planted) + float(!s.limbs[FR].planted)) *
          .009f;
      float pulse = (reachLift - .007f * haul - .004f * forePull) * moving;
      float h = std::clamp(base + pulse, .088f, .106f);
      return std::max(bellyFloor + .004f, h - .022f * coil);
    }
    float run = mix(.138f, .122f, ramp(2.5f, 5.f, s.groundSpeed));
    float stalk = .018f * stalkBlend;
    float dip = .022f * saturate(landPulse);
    float base = mix(RestRig::nominalHeight, run, moveBlend) - stalk - dip;
    base = mix(base, .104f, steepSlope * .70f);
    return std::max(bellyFloor + .006f, base - .042f * coil);
  }

  void enterClimb(RunnerState &s, Input in) {
    using namespace loco;
    V3 N = s.surfaceUp;
    s.contact = Contact::Bark;
    V3 up = onPlane({0, 1, 0}, N);
    climbUp = dot(up, up) > .09f ? safeUnit(up, aim) : tangent(aim, N, up);
    faceSign = dot(aim, climbUp) >= -.2f ? 1.f : -1.f;
    wrapLatch = faceSign < 0 && in.pitch > .1f;
    reverseHold = 0;
    yawRate = 0;
    holdBack = false;
    moveBlend = 1;
  }

  void enterWalk(RunnerState &s, Input in) {
    s.contact = s.tree >= 0 ? Contact::Shelf : Contact::Ground;
    faceSign = 1;
    wrapLatch = wrapping = false;
    reverseHold = 0;
    yawRate = 0;
    // Having backed or walked down onto the ground, a held S waits for a
    // fresh press before it means "walk backwards".
    holdBack = in.pitch < -.05f;
  }

  // Walking, running and climbing: one torso on one surface.
  void stepBody(RunnerState &s, Input in, const ContactMesh *obstacles) {
    using namespace loco;
    bool climb = s.contact == Contact::Bark;
    V3 N = safeUnit(s.surfaceUp, {0, 1, 0});
    groundBias = std::max(0.f, groundBias - dt);
    landAssist = std::max(0.f, landAssist - dt);
    climbHold = std::max(0.f, climbHold - dt);
    wallTime = std::max(0.f, wallTime - dt);
    vaultTime = std::max(0.f, vaultTime - dt);
    landPulse *= std::exp(-dt * 6.5f);
    stalkBlend += ((in.walkMod && !climb ? 1.f : 0.f) - stalkBlend) * blend(12.f);

    SurfaceHit sup = senseSupport(s, climb, obstacles);
    int planted = plantedCount(s);
    if (!sup.found) {
      // Nothing under the belly. Claws can carry the torso past a gap in the
      // bark for a moment. Otherwise the animal is in the air.
      supportLost += dt;
      if (!(climb && planted >= 2 && supportLost < .25f && support.found)) {
        takeFlight(s, false);
        return;
      }
      sup = support;
    } else {
      supportLost = 0;
    }
    support = sup;

    // The torso lies on the plane of its four holds, blended with the wood
    // or ground normals under the paws and the belly.
    std::array<V3, 4> hold;
    V3 centroid{};
    V3 surf = sup.normal * 1.2f;
    for (int i = 0; i < 4; ++i) {
      const LimbState &L = s.limbs[i];
      hold[i] = L.planted || aux[i].valid
                    ? (L.planted ? L.worldGrip : L.swingTarget)
                    : groundPoint;
      centroid = centroid + hold[i] * .25f;
      if (L.planted)
        surf = surf + L.gripNormal * (.5f * L.gripStrength);
    }
    surf = safeUnit(surf, sup.normal);
    V3 plane = cross(hold[FR] - hold[HL], hold[FL] - hold[HR]);
    float area = length(plane);
    V3 target = surf;
    if (area > .006f && dot(plane, surf) > .2f * area)
      target = safeUnit(plane * (.6f / area) + surf * .4f, surf);
    if (groundBias > 0 && !climb)
      target = sup.normal;
    // Fresh on a wall with the hind feet still on the ground, the wall is
    // what the torso answers to.
    if (climb && wallTime > 0)
      target = safeUnit(wallNormal + target * (1.f - wallTime / .35f), target);
    V3 before = N;
    N = safeUnit(lerp(N, target, blend(climb ? 20.f : 24.f)), target);
    s.surfaceUp = N;
    // Heading and momentum follow the surface round a bend, so a run at a
    // trunk becomes a run up it.
    V3 bend = cross(before, N);
    float sine = length(bend);
    if (sine > 1e-6f) {
      float angle = std::atan2(sine, dot(before, N));
      bend = bend * (1.f / sine);
      aim = rotateAroundAxis(aim, bend, angle);
      climbUp = rotateAroundAxis(climbUp, bend, angle);
      s.velocity = rotateAroundAxis(s.velocity, bend, angle);
    }
    aim = tangent(aim, N, s.frame.forward);

    float hProbe = dot(s.pos - sup.point, sup.normal);
    float hPaws = dot(s.pos - centroid, N);
    float h = planted >= 2 ? mix(hProbe, hPaws, .5f) : hProbe;
    h = std::clamp(h, hProbe - .06f, hProbe + .06f);
    if (!climb && s.groundSpeed > 1.f) {
      // At a run the chest sees a rise coming and the legs take it early.
      V3 ahead = s.pos + onPlane(s.velocity, N) * .055f;
      SurfaceHit rise = sweepSurface(
          ahead + N * .03f, N * -1.f, .3f, .08f, false, obstacles,
          [&](const SurfaceHit &g) {
            return g.kind != SurfaceKind::Water && dot(g.normal, N) > .45f;
          });
      if (rise.found)
        h = std::min(h, dot(ahead - rise.point, N));
    }
    height = h;
    groundPoint = s.pos - N * h;

    s.tree = sup.kind == SurfaceKind::Bark || sup.kind == SurfaceKind::Shelf
                 ? sup.tree
                 : -1;
    s.surfaceKind = sup.kind;
    if (wrapping) {
      wrapTime += dt;
      if (N.y < .4f || wrapTime > 1.5f)
        wrapping = false;
    }
    if (!climb) {
      if (N.y < .5f && groundBias <= 0) {
        enterClimb(s, in);
        climb = true;
      }
    } else if (N.y > .62f && sup.normal.y > .55f && !wrapping &&
               (climbHold <= 0 || N.y > .86f)) {
      enterWalk(s, in);
      climb = false;
    }
    if (!climb)
      s.contact = s.tree >= 0 ? Contact::Shelf : Contact::Ground;
    s.gripNormal = N;
    float steepTarget = climb ? 1.f : ramp(.68f, .48f, N.y);
    steepSlope += (steepTarget - steepSlope) * blend(12.f);

    float vn = dot(s.velocity, N);
    V3 vt = s.velocity - N * vn;
    bool busy = std::abs(in.pitch) > .02f || std::abs(in.bank) > .02f ||
                length(vt) > .12f || s.coil > 0;
    stillTime = busy ? 0.f : stillTime + dt;
    if (climb || busy)
      moveBlend += (1.f - moveBlend) * blend(14.f);
    else if (stillTime > .3f)
      moveBlend += (0.f - moveBlend) * blend(3.5f);

    if (climb)
      controlClimb(s, in, N, vt, obstacles);
    else
      controlWalk(s, in, N, vt, obstacles);
    if (s.contact == Contact::Air || mantle.active)
      return;
    climb = s.contact == Contact::Bark;
    if (rebased) {
      // A wall grab or a wrap over an edge has turned the surface under the
      // torso. Momentum goes with it.
      rebased = false;
      N = s.surfaceUp;
      vn = dot(s.velocity, N);
      vt = s.velocity - N * vn;
    }

    // Suspension. Legs push the torso to its riding height and no further.
    // With no paw down on the ground the torso is in free flight. On bark the
    // claws hold in both directions.
    float rest = standHeight(s, climb);
    float pull = gravity * std::max(N.y, 0.f);
    if (vault > 0) {
      vn = std::max(vn, vault);
      vault = 0;
    }
    bool carried =
        climb || planted > 0 || landAssist > 0 || hProbe < bellyFloor + .02f;
    if (carried) {
      float runSpring = climb ? 0.f : ramp(1.8f, 4.6f, length(vt));
      float stiff = climb ? 24.f : mix(27.f, 22.f, runSpring);
      float damp = climb ? .8f : mix(.62f, .56f, runSpring);
      float push = stiff * stiff * (rest - h) - 2.f * damp * stiff * vn;
      if (!climb)
        push = std::max(push, -pull);
      if (!climb && s.coil <= 0 && landAssist <= 0 && vaultTime <= 0) {
        float bound = boundBlend(length(vt)) * ramp(.52f, .70f, N.y);
        if (s.limbs[HL].planted || s.limbs[HR].planted) {
          // Extend against the ground until the hips have enough energy for
          // the intended apex. Gravity alone carries the unloaded torso.
          float launch = std::sqrt(2.f * pull * std::max(0.f, rest + .083f - h));
          push = mix(push, std::clamp((launch - vn) / dt, -pull, 105.f), bound);
        } else if (s.limbs[FL].planted || s.limbs[FR].planted) {
          float catchForce = 850.f * (rest - .027f - h) - 39.f * vn;
          push = mix(push, std::max(-pull, catchForce), bound);
        }
      }
      vn += push * dt;
    } else {
      vn -= pull * dt;
      V3 slopeG = onPlane({0, -gravity, 0}, N);
      if (!climb && N.y > .68f)
        slopeG = aim * dot(slopeG, aim);
      vt = vt + slopeG * dt;
    }
    s.velocity = vt + N * vn;
    s.groundSpeed = length(vt);

    // Weight shifts over the paws that are down.
    V3 R = cross(aim, N);
    float shift = 0;
    if (planted > 0 && planted < 4) {
      V3 mean{};
      for (int i = 0; i < 4; ++i)
        if (s.limbs[i].planted)
          mean = mean + s.limbs[i].worldGrip * (1.f / float(planted));
      float cap = climb ? .022f : .018f;
      shift = std::clamp(.4f * dot(mean - groundPoint, R), -cap, cap);
    }
    if (climb) {
      float pullSway =
          .024f * (pullOf(s, FR) - pullOf(s, FL)) +
          .010f * (s.limbs[FR].gripStrength - s.limbs[FL].gripStrength);
      shift = std::clamp(shift + pullSway, -.026f, .026f);
    }
    // At ease the animal stands over one side, then the other.
    shift += .011f * life.lean * life.settled;
    float slide = (shift - swayPos) * blend(climb ? 15.f : 11.f);
    swayPos += slide;
    s.pos = s.pos + s.velocity * dt + R * slide;

    collide(s, sup, obstacles);
    balance(s, in, N, climb);

    static constexpr Knot band[]{{0, 0}, {1.8f, .33f}, {3.8f, .66f}, {6.2f, 1}};
    float gait = climb ? std::min(.33f, .33f * s.groundSpeed / 1.5f)
                       : curve(band, s.groundSpeed);
    s.gaitBlend += (gait - s.gaitBlend) * blend(10.f);
    float effort = climb ? saturate(s.groundSpeed / 1.2f) : 0.f;
    s.climbing += (effort - s.climbing) * blend(12.f);
  }

  // Ground and shelf. W runs up through walk, trot and bound. S brakes, then
  // backs up (or whips 180 degrees in camera-relative mode). A and D steer.
  void controlWalk(RunnerState &s, Input in, V3 N, V3 &vt,
                   const ContactMesh *obstacles) {
    using namespace loco;
    static constexpr Knot turnRate[]{
        {0, 3.8f}, {.6f, 4.6f}, {2.4f, 4.0f}, {6.2f, 3.0f}};
    static constexpr Knot topSpeed[]{
        {0, 0}, {.35f, 1.8f}, {.7f, 3.8f}, {1.f, 5.88f}};
    static constexpr Knot thrust[]{
        {1.6f, 13.5f}, {2.2f, 10.5f}, {3.6f, 10.5f}, {4.2f, 8.2f}};
    auto walkable = [&](const SurfaceHit &h) {
      return h.kind != SurfaceKind::Water && dot(h.normal, N) > .45f;
    };
    float u = length(vt);
    int planted = plantedCount(s);
    float traction = planted >= 2 ? 1.f : planted == 1 ? .78f : .55f;
    float slackFloor = std::max(.80f, slack(s));
    s.climbSlide += (0.f - s.climbSlide) * blend(14.f);

    float pitch = in.pitch;
    if (holdBack && !in.cameraRelative) {
      if (pitch < -.05f)
        pitch = 0;
      else
        holdBack = false;
    } else if (in.cameraRelative) {
      holdBack = false;
    }

    float inputMag = std::min(1.f, std::hypot(in.pitch, in.bank));
    float turnAngle = 0.f;
    float forwardDrive = pitch;
    if (in.cameraRelative) {
      V3 camFwd{std::sin(in.cameraYaw), 0.f, -std::cos(in.cameraYaw)};
      V3 camRight{std::cos(in.cameraYaw), 0.f, std::sin(in.cameraYaw)};
      V3 rawMove = camFwd * in.pitch + camRight * in.bank;
      if (inputMag > .02f && s.coil <= 0.f) {
        V3 desiredDir = tangent(rawMove, N, aim);
        float delta = signedAngle(aim, desiredDir, N);
        if (std::abs(delta) > 2.85f)
          delta = std::abs(delta) * turnSide;
        else if (std::abs(delta) > .15f)
          turnSide = delta > 0.f ? 1.f : -1.f;
        turnAngle = std::abs(delta);
        float sharp = ramp(.45f, 1.8f, turnAngle);
        float maxRate = mix(7.5f, 10.5f, sharp) * slackFloor;
        float wantSpin = std::clamp(delta * 11.f, -maxRate, maxRate);
        float wantYaw = -wantSpin;
        yawRate += (wantYaw - yawRate) * blend(20.f);
        spin = -yawRate;
        float step = spin * dt;
        if (step * delta > 0.f && std::abs(step) > std::abs(delta)) {
          step = delta;
          spin = step / dt;
          yawRate = -spin;
        }
        aim = tangent(rotateAroundAxis(aim, N, step), N, s.frame.forward);
      } else {
        yawRate += (0.f - yawRate) * blend(18.f);
        spin = -yawRate;
        aim = tangent(rotateAroundAxis(aim, N, spin * dt), N, s.frame.forward);
      }
      forwardDrive = inputMag * std::max(0.f, std::cos(turnAngle));
    } else {
      float turn = curve(turnRate, u) * in.bank * slackFloor;
      if (s.coil > 0)
        turn = 0;
      yawRate += (turn - yawRate) * blend(16.f);
      spin = -yawRate;
      aim = tangent(rotateAroundAxis(aim, N, spin * dt), N, s.frame.forward);
    }

    // Turn-aware rotary gallop lead leg selection.
    if (yawRate > .4f)
      leadSign = 1.f;
    else if (yawRate < -.4f)
      leadSign = -1.f;
    leadBlend += (leadSign - leadBlend) * blend(6.f);

    V3 R = cross(aim, N);
    float vf = dot(vt, aim), vl = dot(vt, R);

    float want = 0;
    bool activeBrake = false;
    if (in.cameraRelative) {
      if (inputMag > .02f) {
        float baseTop = curve(topSpeed, inputMag);
        if (in.walkMod)
          baseTop = std::min(baseTop, 1.65f);
        float align = std::max(0.f, std::cos(std::min(turnAngle, pi)));
        want = baseTop * (.30f + .70f * align) * slackFloor;
        activeBrake = turnAngle > 1.45f && u > 1.8f;
      }
    } else {
      if (pitch > .02f) {
        float baseTop =
            curve(topSpeed, pitch) *
            (1.f - .10f * std::abs(in.bank) * ramp(2.5f, 6.f, u));
        if (in.walkMod)
          baseTop = std::min(baseTop, 1.65f);
        want = baseTop;
      } else if (pitch < -.02f) {
        activeBrake = vf > .4f;
        want = vf > .4f ? 0.f : (in.walkMod ? 1.1f : 1.4f) * pitch;
      }
      want *= slackFloor;
    }

    if (want > 3.3f && s.coil <= 0 && !activeBrake) {
      float bound = boundBlend(u) * ramp(.52f, .70f, N.y);
      bool driving = s.limbs[HL].planted || s.limbs[HR].planted;
      bool catching = s.limbs[FL].planted || s.limbs[FR].planted;
      want += bound * (driving ? .30f : catching ? -.36f : .04f);
    }
    // You cannot brake hard while all four paws are airborne in gallop
    // suspension: carry momentum until paws plant, then dig in and skid.
    float brakeAirScale = (activeBrake && planted == 0) ? .25f : 1.f;
    float rate = (activeBrake ? 20.f : 17.f) * brakeAirScale;
    if (s.coil > 0) {
      // Preserve running forward speed smoothly into the takeoff instead of stalling.
      want = std::max(0.f, vf);
      rate = 3.5f;
    } else if (want > vf) {
      rate = vf < 0 ? 19.f : curve(thrust, vf);
    }
    vf = approach(vf, want, rate * dt * traction);
    vl *= std::exp(-dt * mix(18.f, 9.f, ramp(3.f, 6.f, u)) * traction);

    // Gentle longitudinal slope-gravity feel while moving or driven.
    // On runnable ground (N.y > 0.68), keep zero cross-slope lateral drift so
    // running straight across a hill/bench holds a dead-straight line.
    if (u > .35f || forwardDrive > .05f || std::abs(pitch) > .05f) {
      V3 slopeG = onPlane({0, -gravity, 0}, N);
      vf += dot(slopeG, aim) * .22f * dt;
      if (N.y <= .68f)
        vl += dot(slopeG, R) * .12f * dt;
    }

    // Skid telemetry on hard braking, sharp direction reversals, or lateral slide.
    float brakeSkid =
        (vf > 1.2f && want < vf - .8f) ? saturate((vf - want) / 4.f) : 0.f;
    float revSkid =
        (vf < -.35f && want > .4f) ? saturate((-vf + want) / 4.5f) : 0.f;
    float latSkid = u > 1.2f ? saturate((std::abs(vl) - .65f) / 2.2f) : 0.f;
    float skidTarget = std::max({brakeSkid, revSkid, latSkid}) *
                       ramp(1.1f, 3.8f, u) * (planted > 0 ? 1.f : .35f);
    s.skidAmount += (skidTarget - s.skidAmount) *
                    blend(skidTarget > s.skidAmount ? 18.f : 10.f);

    // Ground to stand on along the way: require > 1.35 m clearance before
    // treating a dip as a cliff edge, so minor dips never cause sticky stops.
    auto landing = [&](const SurfaceHit &h) {
      float below = dot(groundPoint - h.point, N);
      return h.kind != SurfaceKind::Water && h.normal.y > .50f &&
             dot(h.normal, N) > (below > .25f ? .55f : .40f);
    };
    auto carriesDepth = [&](V3 dir, float d, float depth) {
      return sweepSurface(groundPoint + dir * d + N * .14f, N * -1.f,
                          depth + .14f, .12f, false, obstacles, landing)
          .found;
    };
    // Distance to the first stretch with > depth drop and nothing to stand on.
    auto dropAhead = [&](V3 dir, float far, float depth) {
      if (carriesDepth(dir, far, depth))
        return 1e9f;
      for (float d = .10f; d < far; d += .07f)
        if (!carriesDepth(dir, d, depth))
          return d;
      return far;
    };

    if (forwardDrive > .12f || vf > .5f) {
      // A trunk or rock face more or less square ahead. A glancing wall is
      // not climbed: the torso just slides along it.
      auto steep = [&](const SurfaceHit &h) {
        return h.kind != SurfaceKind::Water && dot(h.normal, N) < .45f &&
               dot(h.normal, aim) < -.55f;
      };
      V3 chest = s.pos + aim * (.20f + .05f * u) + N * .07f;
      SurfaceHit low =
          nearestSurface(chest, .17f, true, obstacles, steep, aim * -1.f);
      // Tall means the face is still there above chest height.
      SurfaceHit high;
      if (low.found)
        high = nearestSurface(chest + N * .10f, .24f, true, obstacles, steep,
                              aim * -1.f);
      bool tall = high.found && dot(high.point - chest, N) > .04f;
      if (tall && forwardDrive > .15f && s.coil <= 0) {
        s.velocity = aim * vf + R * vl + N * dot(s.velocity, N);
        grabWall(s, in, low, N, obstacles);
        rebased = true;
        return;
      }
      if (low.found && !tall && vaultTime <= 0 && s.coil <= 0 && planted > 0) {
        // A log, root or rock low enough to clear is jumped. The spring is
        // sized to be over its near edge by the time the chest gets there.
        SurfaceHit top =
            sweepSurface(low.point + aim * .06f + N * .5f, N * -1.f, .5f, .06f,
                         false, obstacles, walkable);
        float rise = top.found ? dot(top.point - groundPoint, N) : 0.f;
        if (rise > .07f && rise < .45f) {
          float reach = std::max(.12f, dot(low.point - s.pos, aim));
          float pace = std::max(vf, 1.2f);
          vault =
              std::min(3.8f, std::max(std::sqrt(2 * gravity * (rise + .07f)),
                                      rise * pace / reach +
                                          .5f * gravity * reach / pace));
          vaultTime = .35f;
          vf = pace;
        }
      }
    }
    if (vf > .05f) {
      float far = .31f + .09f * u;
      // Shift at an edge: wrap head-first down any ledge > 0.65m.
      if (in.flare && forwardDrive > .1f && s.coil <= 0) {
        float wrapDrop = dropAhead(aim, far, .65f);
        if (wrapDrop <= .24f) {
          V3 beyond = groundPoint + aim * wrapDrop;
          bool water = floorHeight(beyond.x, beyond.z) <= s.seaLevel + 1e-3f &&
                       beyond.y - s.seaLevel < .6f;
          if (!water) {
            s.velocity =
                aim * std::min(vf, 1.f) + R * vl + N * dot(s.velocity, N);
            beginWrap(s, in);
            rebased = true;
            return;
          }
        }
      }
      // Require > 1.35 m sheer drop before auto-triggering flight or rim-braking.
      float drop = dropAhead(aim, far, 1.35f);
      if (drop < 1e8f) {
        V3 beyond = groundPoint + aim * drop;
        bool water = floorHeight(beyond.x, beyond.z) <= s.seaLevel + 1e-3f &&
                     beyond.y - s.seaLevel < .6f;
        if (forwardDrive > .25f && u > 2.6f && !water && s.coil <= 0) {
          if (drop <= .17f) {
            vt = aim * vf + R * vl;
            s.velocity = vt + N * dot(s.velocity, N);
            takeFlight(s, true);
            return;
          }
        } else if (s.coil > 0 || u <= 1.9f || forwardDrive <= .25f) {
          // Gentle guard when creeping, coasting to a stop, or coiling at a sheer cliff.
          vf = std::min(vf, std::sqrt(36.f * std::max(0.f, drop - .26f)));
        }
      }
    } else if (vf < -.05f) {
      float drop = dropAhead(aim * -1.f, .34f, 1.35f);
      if (drop < 1e8f)
        vf = std::max(vf, -std::sqrt(36.f * std::max(0.f, drop - .30f)));
    }
    vt = aim * vf + R * vl;
  }

  // A run at a wall becomes a run up it. The forepaws take the wall first,
  // the wall becomes the surface the torso answers to, and heading and
  // momentum turn the corner with it. The torso itself pitches up on its
  // spring as the hind feet follow.
  void grabWall(RunnerState &s, Input in, const SurfaceHit &wall, V3 N,
                const ContactMesh *obstacles) {
    using namespace loco;
    V3 wn = wall.normal;
    V3 up = tangent({0, 1, 0}, wn, aim);
    V3 side = cross(up, wn);
    auto face = [&](const SurfaceHit &h) {
      return h.kind != SurfaceKind::Water && dot(h.normal, wn) > .4f;
    };
    V3 bend = cross(N, wn);
    float sine = length(bend);
    if (sine > 1e-5f) {
      float angle = std::atan2(sine, dot(N, wn));
      bend = bend * (1.f / sine);
      aim = rotateAroundAxis(aim, bend, angle);
      s.velocity = rotateAroundAxis(s.velocity, bend, angle);
    }
    // What carried the animal at the wall now carries it up. Most of any
    // sideways slide is lost in the turn.
    float rise = dot(s.velocity, up), across = dot(s.velocity, side);
    s.velocity = up * (.85f * rise) + side * (.35f * across);
    // Soften normal transition instead of a 1-frame 90-degree snap.
    V3 midN = safeUnit(lerp(N, wn, .45f), wn);
    s.surfaceUp = midN;
    s.gripNormal = wn;
    aim = tangent(aim, midN, up);
    enterClimb(s, in);
    climbUp = up;
    faceSign = 1;
    wrapLatch = false;
    climbHold = .18f;
    wallNormal = wn;
    wallTime = .26f;
    if (rise > 2.5f) {
      // At a run every paw simply comes down on the wall under its own
      // shoulder or hip as the torso goes up.
      replantAirborne(s, true, 0.f, false, obstacles);
      return;
    }
    for (int i : {FL, FR}) {
      float x = (i == FL ? -1.f : 1.f) * .082f;
      V3 ideal = wall.point + side * x + up * .10f;
      SurfaceHit hit =
          nearestSurface(ideal + wn * .04f, .16f, true, obstacles, face, wn);
      V3 point = hit.found ? hit.point : ideal;
      V3 normal = hit.found ? hit.normal : wn;
      SurfaceKind kind = hit.found ? hit.kind : wall.kind;
      if (i == FL && s.limbs[i].planted)
        scriptSwing(s, i, point, normal, kind, .085f, .05f, N);
      else
        queueSwing(i, point, normal, kind, .085f, .05f, i == FL ? 0.f : .06f);
    }
    replantAirborne(s, true, 0.f, true, obstacles);
  }

  void beginWrap(RunnerState &s, Input in) {
    s.contact = Contact::Bark;
    climbUp = aim * -1.f;
    faceSign = -1;
    wrapLatch = in.pitch > .1f;
    wrapping = true;
    wrapTime = 0;
    reverseHold = 0;
    yawRate = 0;
    moveBlend = 1;
  }

  // How close the most stretched planted limb is to the end of its reach:
  // 1 with room to spare, 0 at the limit. The torso eases off instead of
  // being brought up short by a paw that has not yet been able to step.
  float slack(const RunnerState &s) const {
    using namespace loco;
    const Anatomy &an = anatomy();
    float strain = 0;
    int planted = 0;
    for (int i = 0; i < 4; ++i)
      if (s.limbs[i].planted) {
        ++planted;
        V3 hip = s.frame.toWorldPoint(s.pos, RestRig::root[i]);
        strain =
            std::max(strain, length(s.limbs[i].worldGrip - hip) / an.chain[i]);
      }
    // With few paws holding there is no other to take over, so the torso
    // starts easing sooner.
    float band = planted <= 1 ? .16f : planted == 2 ? .08f : .05f;
    return saturate((stretchCap - strain) / band);
  }

  // Strength of a planted paw's pull: it rises as the claws bite and fades
  // through the rest of the stance.
  float pullOf(const RunnerState &s, int i) const {
    if (!s.limbs[i].planted)
      return 0.f;
    float x = aux[i].stanceAge / .10f;
    return x * std::exp(1.f - x);
  }

  // Bark. W and S climb up and down, A and D traverse round the trunk. The
  // body turns to face where it is going, and a long descent goes head first.
  void controlClimb(RunnerState &s, Input in, V3 N, V3 &vt,
                    const ContactMesh *obstacles) {
    using namespace loco;
    s.skidAmount += (0.f - s.skidAmount) * blend(14.f);
    V3 up = onPlane({0, 1, 0}, N);
    float steep = length(up);
    V3 kept = tangent(climbUp, N, aim);
    climbUp = kept;
    if (steep > .3f && !wrapping)
      climbUp = tangent(lerp(kept, up * (1.f / steep),
                             blend(12.f) * saturate((steep - .3f) / .3f)),
                        N, kept);
    V3 side = wallRight(climbUp, N, in);

    float rise = in.pitch, across = in.bank;
    if (wrapLatch) {
      if (in.pitch > .1f)
        rise = -in.pitch;
      else
        wrapLatch = false;
    }
    if (s.coil > 0)
      rise = across = 0;

    // Holding against the way the head points turns quickly.
    if (rise * faceSign < -.12f) {
      reverseHold += dt;
      if (reverseHold > .08f) {
        faceSign = -faceSign;
        reverseHold = 0;
      }
    } else {
      reverseHold = 0;
    }
    V3 want = tangent(climbUp * faceSign + side * (across * .62f), N, aim);
    float angle = signedAngle(aim, want, N);
    if (std::abs(across) > .1f) {
      float sgn = dot(cross(climbUp * faceSign, side), N);
      turnSide = (across * sgn) > 0.f ? 1.f : -1.f;
    }
    if (std::abs(angle) > 2.7f)
      angle = std::abs(angle) * turnSide;
    float slackFloor = std::max(.78f, slack(s));
    float quick = 6.5f * dt * slackFloor;
    float step = std::clamp(angle, -quick, quick);
    aim = tangent(rotateAroundAxis(aim, N, step), N, aim);
    spin = step / dt;

    float facing = dot(aim, climbUp);
    bool headFirst = rise * facing > .45f * std::abs(rise);
    float pace =
        rise > 0 ? (headFirst ? 2.95f : 1.70f) : (headFirst ? 2.40f : 1.45f);
    if (in.walkMod)
      pace = std::min(pace, 1.35f);
    if (wrapping)
      pace *= .72f;
    float latPace = in.walkMod ? 1.15f : 1.95f;
    V3 command = climbUp * (rise * pace) + side * (across * latPace);
    // Visceral reach-and-haul surge: every claw bite visibly pulls the torso up
    // while keeping average speed responsive (~3.1 m/s) and never stalling.
    float fore = std::max(pullOf(s, FL), pullOf(s, FR));
    float hind = std::max(pullOf(s, HL), pullOf(s, HR));
    haul += (.62f * fore + .38f * hind - haul) * blend(30.f);
    command = command * (std::clamp(.72f + .60f * haul, .72f, 1.32f) *
                         slackFloor);
    V3 dv = command - vt;
    float gap = length(dv), most = 26.f * dt;
    vt = vt + (gap > most ? dv * (most / gap) : dv);

    float spd = length(vt);
    float slideTarget =
        std::clamp(.10f + .72f * saturate(spd / 3.0f) + .18f * haul, 0.f, 1.f);
    if (spd < .08f)
      slideTarget = .06f;
    s.climbSlide += (slideTarget - s.climbSlide) * blend(14.f);

    if (rise > .25f && faceSign > 0 && facing > .6f && !wrapping &&
        s.coil <= 0 && tryMantle(s, obstacles))
      return;
    if (vt.y < -.05f && climbHold <= 0 && !wrapping &&
        s.pos.y <= floorHeight(s.pos.x, s.pos.z) + .22f &&
        floorHeight(s.pos.x, s.pos.z) > s.seaLevel + 1e-3f) {
      // Feet on the ground again.
      enterWalk(s, in);
      s.contact = Contact::Ground;
      s.tree = -1;
      groundBias = .45f;
    }
  }

  // Keeps belly, chest, rump, shoulders and hips out of wood, rock and
  // ground. A face in the way stops the torso. Ground that rises under it
  // lifts it instead, and the legs keep the pace.
  void collide(RunnerState &s, const SurfaceHit &sup,
               const ContactMesh *obstacles) {
    using namespace loco;
    auto solid = [](const SurfaceHit &) { return true; };
    V3 N = s.surfaceUp;
    auto respond = [&](V3 n, float depth) {
      s.pos = s.pos + n * depth;
      float in = dot(s.velocity, n);
      if (in >= 0)
        return;
      // The legs can throw the torso up a rise only so fast. Whatever the
      // rise still takes from the run after that is lost against it.
      float facing = dot(n, N);
      if (facing > .45f) {
        float lift = std::clamp(4.2f - dot(s.velocity, N), 0.f, -in / facing);
        s.velocity = s.velocity + N * lift;
        in = dot(s.velocity, n);
      }
      if (in < 0)
        s.velocity = s.velocity - n * in;
    };
    float h = dot(s.pos - sup.point, sup.normal);
    if (h < bellyFloor)
      respond(sup.normal, bellyFloor - h);
    V3 F = s.frame.forward;
    const V3 offsets[]{{},
                       F * .13f,
                       F * -.15f,
                       s.frame.toWorldDir(RestRig::root[FL]),
                       s.frame.toWorldDir(RestRig::root[FR]),
                       s.frame.toWorldDir(RestRig::root[HL]),
                       s.frame.toWorldDir(RestRig::root[HR])};
    const float radii[]{.066f, .056f, .056f, .042f, .042f, .042f, .042f};
    for (int k = 0; k < 7; ++k) {
      SurfaceHit hit = nearestSurface(s.pos + offsets[k], radii[k] + .02f,
                                      false, obstacles, solid, N);
      if (hit.found && hit.distance < radii[k])
        respond(hit.normal, radii[k] - hit.distance);
    }
  }

  // Torso attitude: a rotational spring toward the plane of the holds, with
  // lean into a turn and the fore-and-aft rock of the bound.
  void balance(RunnerState &s, Input in, V3 N, bool climb) {
    using namespace loco;
    V3 R = cross(aim, N);
    float lean = 0, rock = 0;
    float coil = ease(s.coil / RunnerState::coilTime);
    if (!climb) {
      float u = s.groundSpeed;
      lean = std::clamp(.62f * std::atan(yawRate * u / gravity) +
                            .05f * in.bank * ramp(.3f, 1.5f, u),
                        -.36f, .36f);
      float fore = .5f * (s.limbs[FL].gripStrength + s.limbs[FR].gripStrength);
      float hind = .5f * (s.limbs[HL].gripStrength + s.limbs[HR].gripStrength);
      float vn = std::clamp(dot(s.velocity, N), -2.5f, 2.5f);
      rock = .28f * ramp(1.6f, 4.4f, u) * (hind - fore) +
             .055f * vn * ramp(2.2f, 4.8f, u) + .12f * coil;
      // Anticipate the rotation so the spring lifts the nose at release
      // and brings the shoulders down into the forefoot catch.
      rock += .32f * boundBlend(u) * std::cos(2.f * pi * (gaitPhase - .04f));
    } else {
      float u = s.groundSpeed;
      float move = saturate(u / .6f);
      float foreGrip =
          .5f * (s.limbs[FL].gripStrength + s.limbs[FR].gripStrength);
      float hindGrip =
          .5f * (s.limbs[HL].gripStrength + s.limbs[HR].gripStrength);
      float forePull = std::max(pullOf(s, FL), pullOf(s, FR));
      float hindPull = std::max(pullOf(s, HL), pullOf(s, HR));
      lean = std::clamp(
          (.09f * (pullOf(s, FR) - pullOf(s, FL)) +
           .06f * (s.limbs[FR].gripStrength - s.limbs[FL].gripStrength)) *
              move,
          -.15f, .15f);
      // Chest hugs closer during reach and rocks gently as fore/hind pull
      // alternates.
      float hugBias = faceSign > 0.f ? -.045f : -.065f;
      rock = hugBias * (1.f - .35f * forePull) +
             move * (.085f * (foreGrip - hindGrip) +
                     .055f * (forePull - hindPull)) -
             .10f * coil;
    }
    // The hip on the loaded side stands a little higher.
    lean += .032f * life.lean * life.settled;
    BodyFrame goal = makeFrame(aim, safeUnit(N + R * std::tan(lean), N));
    if (rock != 0)
      goal = rotateFrame(goal, goal.right, rock);
    turnToward(s, goal, 300.f, 26.f);
  }

  void turnToward(RunnerState &s, const BodyFrame &goal, float stiff,
                  float damp) {
    V3 axis;
    float angle;
    loco::frameDelta(s.frame, goal, axis, angle);
    omega =
        omega + (axis * (std::min(angle, 1.6f) * stiff) - omega * damp) * dt;
    float rate = length(omega);
    if (rate > 16.f) {
      omega = omega * (16.f / rate);
      rate = 16.f;
    }
    if (rate > 1e-5f)
      s.frame = loco::rotateFrame(s.frame, omega * (1.f / rate), rate * dt);
  }

  // Gait and paws. Lifts are scheduled by stride phase, guarded so the
  // animal always keeps enough holds, and each swing lands on a probed point.
  void stepLimbs(RunnerState &s, const ContactMesh *obstacles) {
    using namespace loco;
    const Anatomy &an = anatomy();
    bool climb = s.contact == Contact::Bark;
    V3 N = safeUnit(s.surfaceUp, {0, 1, 0});
    V3 F = tangent(aim, N, s.frame.forward), R = cross(F, N);
    V3 vt = onPlane(s.velocity, N);
    float u = length(vt);
    bool staged = grab.active;
    bool coiling = s.coil > 0;
    Gait gait = climb ? barkGait(std::max(0.f, dot(vt, F)))
                      : groundGait(u, leadBlend);

    float bound = climb || staged || coiling || mantle.active
                      ? 0.f
                      : boundBlend(u) * ramp(.52f, .70f, N.y) *
                            (1.f - ramp(.15f, .45f, s.skidAmount));
    // Each neutral paw position drifts over the surface with the torso's
    // travel and its turning. The fastest of them sets the cadence.
    // Landings are planned for the speed the torso has been holding, so a
    // momentary check in its stride does not leave the next paw short.
    cruise += (u - cruise) * blend(8.f);
    V3 steady = u > .05f ? vt * (std::max(u, cruise) / u) : vt;
    std::array<V3, 4> anchor, drift, plan;
    V3 turning = N * spin;
    float pace = 0;
    for (int i = 0; i < 4; ++i) {
      anchor[i] = footAnchor(i, climb, F, R);
      V3 swing = cross(turning, anchor[i] - groundPoint);
      drift[i] = vt + swing;
      plan[i] = steady + swing;
      pace = std::max(pace, length(drift[i]));
    }
    bool moving = pace > .07f && !staged && !coiling;
    float cycle = pace / gait.stride;
    // Swings are timed for the pace the torso is building toward, so the
    // first steps of a sprint keep up with it.
    float gaining = std::clamp((pace - lastPace) / dt, 0.f, 12.f);
    lastPace = pace;
    float tempo = std::max((pace + .09f * gaining) / gait.stride, 1.0f);
    float stance = gait.duty / tempo;
    if (moving) {
      gaitPhase = frac(gaitPhase + cycle * dt);
      s.climbPhase = std::fmod(s.climbPhase + cycle * dt * 2 * pi, 2000 * pi);
    } else if (!staged && stillTime > .25f) {
      // From a stand the first paw to move is a hind one on the ground and
      // a forepaw on bark.
      gaitPhase = gait.duty - .035f;
    }

    // Standing still, a paw left out of place steps home, one at a time.
    int settle = -1;
    if (!moving && !staged && !coiling && stillTime > .12f &&
        plantedCount(s) == 4) {
      float worst = .038f;
      for (int i = 0; i < 4; ++i) {
        float off = length(onPlane(s.limbs[i].worldGrip - anchor[i], N));
        if (off > worst) {
          worst = off;
          settle = i;
        }
      }
    }

    for (int i = 0; i < 4; ++i) {
      LimbState &L = s.limbs[i];
      LimbAux &A = aux[i];
      V3 hip = s.frame.toWorldPoint(s.pos, RestRig::root[i]);
      if (A.pending) {
        A.delay -= dt;
        if (A.delay <= 0 && (!L.planted || plantedCount(s) > 2))
          scriptSwing(s, i, A.pendTarget, A.pendNormal, A.pendKind, A.pendTime,
                      A.pendLift, N);
      }
      if (L.planted) {
        A.stanceAge += dt;
        float psi = frac(gaitPhase - gait.offset[i]);
        // Out of reach, or folded up against its own shoulder or hip.
        float span = length(L.worldGrip - hip) / an.chain[i];
        bool over = span > letGo || span < .22f;
        bool pinned = (grab.active && i < 2) || (coiling && i >= 2 && u < 1.2f);
        // Never double-lift a paw that landed slightly before phase wrap (psi ~ 1).
        bool due = moving && psi >= gait.duty && psi < .82f &&
                   A.stanceAge >= .45f * stance;
        bool urgent = over && !pinned && A.stanceAge >= .03f;
        if ((due || urgent || i == settle) &&
            mayLift(s, i, gait, climb, urgent)) {
          // The swing lasts until this paw's next turn to stand. A paw that
          // has to let go very early takes a short corrective step instead.
          float time = .12f;
          if (moving) {
            time = (1.f - psi) / tempo;
            if (!due && time > .32f)
              time = (1.f - gait.duty) / tempo;
          }
          time = std::clamp(time, .06f, mix(.34f, .38f, bound));
          // Half a stance ahead of the hip at touchdown, plus the tick or
          // two between the decision and the paw leaving the ground.
          float lead =
              moving ? std::min(time + .5f * stance + 1.5f * dt, .4f) : 0.f;
          A.fromNormal = L.gripNormal;
          A.liftPos = s.pos;
          A.scripted = false;
          A.refined = false;
          A.retried = false;
          A.stanceAge = 0;
          L.planted = false;
          L.swingT = 0;
          L.swingStart = L.worldGrip;
          L.swingDuration = time;
          L.swingLift = gait.lift;
          planFoothold(s, i,
                       withinReach(s, i, anchor[i] + plan[i] * lead, N, time),
                       N, climb, time, obstacles);
          L.swingNormal = safeUnit(A.fromNormal + A.toNormal, N);
          if (!climb && u > 2.2f && plantedCount(s) == 0)
            hop(s, N, 1.f - bound);
        }
        continue;
      }

      if (bound > 0.f && moving && !A.scripted) {
        swingBound(s, i, gait, bound, cycle, F, N, obstacles);
        continue;
      }

      if (!A.valid) {
        // No hold in reach: smoothly hover under the hip while looking.
        L.worldGrip = lerp(L.worldGrip, anchor[i] + N * .035f, blend(18.f));
        L.gripNormal = safeUnit(lerp(L.gripNormal, N, blend(14.f)), N);
        L.swingT = 1;
        if ((ticks + i) % 3 == 0) {
          planFoothold(s, i, anchor[i], N, climb, .07f, obstacles);
          if (A.valid) {
            A.fromNormal = L.gripNormal;
            A.liftPos = s.pos;
            A.scripted = false;
            A.refined = false;
            A.retried = false;
            L.swingT = 0;
            L.swingStart = L.worldGrip;
            L.swingDuration = .07f;
            L.swingLift = .02f;
            L.swingNormal = safeUnit(N + A.toNormal, N);
          }
        }
        continue;
      }

      L.swingT = std::min(1.f, L.swingT + dt / std::max(L.swingDuration, .03f));
      if (!A.scripted && moving && L.swingT < .6f && (ticks + i) % 4 == 0) {
        // The torso may have changed its mind since the paw left the ground.
        float left = (1.f - L.swingT) * L.swingDuration;
        V3 ideal = withinReach(
            s, i,
            anchor[i] +
                plan[i] * std::min(left + .5f * stance + 1.5f * dt, .4f),
            N, left);
        if (length(onPlane(ideal - L.swingTarget, N)) > .06f) {
          V3 target = L.swingTarget, normal = A.toNormal;
          SurfaceKind kind = A.kind;
          planFoothold(s, i, ideal, N, climb, left, obstacles);
          if (!A.valid) {
            // Nothing better: keep the hold it was already going for.
            A.valid = true;
            L.swingTarget = target;
            A.toNormal = normal;
            A.kind = kind;
          }
        }
      }
      // Late-swing surface refinement eliminates 1-frame touchdown snaps.
      if (!A.refined && L.swingT >= .72f) {
        A.refined = true;
        V3 want = A.toNormal;
        SurfaceHit hit = nearestSurface(
            L.swingTarget + want * .02f, .09f, climb, obstacles,
            [&](const SurfaceHit &h) {
              return h.kind != SurfaceKind::Water && dot(h.normal, want) > .2f;
            },
            want);
        if (hit.found && length(hit.point - L.swingTarget) < .10f) {
          L.swingTarget = hit.point;
          A.toNormal = hit.normal;
          A.kind = hit.kind;
        }
      }
      // The swing is shaped relative to the torso: from where the paw left
      // it to where the hold will be when the paw arrives. So the paw keeps
      // up with a fast run and still lands on a fixed point of the world.
      float t = L.swingT, e = t * t * (3.f - 2.f * t);
      V3 arrival = s.pos + s.velocity * ((1.f - t) * L.swingDuration);
      L.worldGrip = s.pos +
                    lerp(L.swingStart - A.liftPos, L.swingTarget - arrival, e) +
                    L.swingNormal * (L.swingLift * 4.f * t * (1.f - t));
      L.gripNormal = safeUnit(lerp(A.fromNormal, A.toNormal, e), N);
      if (L.swingT >= 1)
        touchDown(s, i, N, climb, u, obstacles);
    }

    // Over-stretched paws release gracefully into a recovery step rather than
    // stalling the torso or snapping planted pins.
    for (int i = 0; i < 4 && !staged && !mantle.active; ++i) {
      if (!s.limbs[i].planted)
        continue;
      LimbState &L = s.limbs[i];
      V3 hip = s.frame.toWorldPoint(s.pos, RestRig::root[i]);
      V3 pull = hip - L.worldGrip;
      float d = length(pull), most = an.chain[i] * stretchCap * .995f;
      if (d <= most)
        continue;
      pull = pull * (1.f / d);
      float out = dot(s.velocity, pull);
      bool pinned = coiling && i >= 2 && u < 1.2f;
      if (!pinned && (out > .15f || u > .20f) &&
          (!climb || plantedCount(s) > 1)) {
        float time = std::clamp(.09f / std::max(1.f, u * .35f), .055f, .10f);
        LimbAux &A = aux[i];
        A.fromNormal = L.gripNormal;
        A.liftPos = s.pos;
        A.scripted = false;
        A.refined = false;
        A.retried = false;
        A.stanceAge = 0;
        L.planted = false;
        L.swingT = 0;
        L.swingStart = L.worldGrip;
        L.swingDuration = time;
        L.swingLift = std::min(gait.lift, .045f);
        planFoothold(s, i,
                     withinReach(s, i, anchor[i] + plan[i] * (time + .04f), N,
                                 time),
                     N, climb, time, obstacles);
        L.swingNormal = safeUnit(A.fromNormal + A.toNormal, N);
        continue;
      }
      s.pos = s.pos - pull * std::min(d - most, .008f);
      if (out > 0 && pinned)
        s.velocity = s.velocity - pull * (out * .5f);
    }

    int planted = plantedCount(s);
    for (auto &L : s.limbs) {
      float share = L.planted ? 1.f / float(planted) : 0.f;
      L.load += (share - L.load) * blend(30.f);
      L.gripStrength +=
          (float(L.planted) - L.gripStrength) * blend(L.planted ? 28.f : 45.f);
    }
    if (!grab.active && s.catchStage < 1.f) {
      if (planted == 4 || (s.limbs[HL].planted && s.limbs[HR].planted))
        s.catchStage = 1.f;
      else
        s.catchStage = std::min(1.f, s.catchStage + dt * 8.f);
    }
  }

  // Follow the stride clock through suspension so the paired feet keep their
  // spacing even while speed changes. Blend in from the timed trot swing.
  void swingBound(RunnerState &s, int i, const loco::Gait &gait, float bound,
                  float cycle, V3 F, V3 N, const ContactMesh *obstacles) {
    using namespace loco;
    LimbState &L = s.limbs[i];
    LimbAux &A = aux[i];
    float phase = frac(gaitPhase - gait.offset[i]);
    bool inStance = phase < gait.duty;
    float scheduled = inStance ? 1.f : (phase - gait.duty) / (1.f - gait.duty);
    float timed = std::min(1.f, L.swingT + dt / L.swingDuration);
    float t = mix(timed, scheduled, bound);

    V3 root = s.frame.toWorldPoint(s.pos, RestRig::root[i]);
    V3 floor = root - N * dot(root - groundPoint, N);
    float reach = i < 2 ? .095f : .11f;
    V3 target = floor + F * reach + cross(F, N) * (i % 2 ? .012f : -.012f);
    if (inStance && t > .94f) {
      target = withinReach(s, i, target, N, 0.f);
      planFoothold(s, i, target, N, false, 0.f, obstacles);
      if (A.valid) {
        touchDown(s, i, N, false, s.groundSpeed, obstacles);
        return;
      }
    }
    // The forelegs reach as the hocks kick back, then the hocks pass under
    // the ribs while the forefeet take the load.
    float extension;
    if (i < 2) {
      extension = .195f * ramp(.13f, .43f, t) * (1.f - ramp(.68f, 1.f, t));
    } else {
      float kick = ramp(0.f, .14f, t) * (1.f - ramp(.34f, .72f, t));
      float tuck = ramp(.42f, .75f, t) * (1.f - ramp(.84f, 1.f, t));
      extension = -.13f * kick + .082f * tuck;
    }
    V3 from = L.swingStart - A.liftPos;
    if (A.valid && bound < 1.f) {
      V3 planned = L.swingTarget - s.velocity * ((1.f - t) * L.swingDuration);
      target = lerp(planned, target, bound);
    }
    L.worldGrip = s.pos + lerp(from, target - s.pos, ease(t)) +
                  F * (bound * extension) + N * (gait.lift * std::sin(pi * t));
    L.swingT = t;
    L.swingDuration = mix(L.swingDuration, (1.f - gait.duty) / cycle, bound);
    L.swingNormal = N;
    L.gripNormal = safeUnit(lerp(A.fromNormal, N, t), N);
  }

  // Whether a paw may leave its hold. Scheduled steps keep the gait's rule:
  // on bark one paw at a time, or the two of one girdle in a bounding climb,
  // never a diagonal or a same-side pair. A paw at the very end of its reach
  // has no choice and lets go as long as one other still holds.
  bool mayLift(const RunnerState &s, int i, const loco::Gait &gait, bool climb,
               bool urgent) const {
    int left = plantedCount(s) - 1;
    if (urgent)
      return left >= (climb ? 1 : std::min(gait.minPlanted, 1));
    if (climb) {
      for (int j = 0; j < 4; ++j)
        if (j != i && !s.limbs[j].planted &&
            (gait.minPlanted > 2 || j != (i ^ 1)))
          return false;
      return left >= 2;
    }
    return left >= gait.minPlanted;
  }

  // Leaving the ground for a flight phase of the trot or bound: enough
  // upward speed to carry the torso to the next footfall.
  void hop(RunnerState &s, V3 N, float strength) {
    float air = .2f;
    for (const auto &L : s.limbs)
      air = std::min(air, (1.f - L.swingT) * L.swingDuration);
    float need = .75f * loco::gravity * std::max(N.y, 0.f) * air;
    float vn = dot(s.velocity, N);
    if (vn < need)
      s.velocity = s.velocity + N * ((need - vn) * strength);
  }

  void touchDown(RunnerState &s, int i, V3 N, bool climb, float u,
                 const ContactMesh *obstacles) {
    using namespace loco;
    LimbState &L = s.limbs[i];
    LimbAux &A = aux[i];
    // The torso may not be where the swing was planned for. A hold that has
    // ended up out of reach is given up for the nearest one that is not.
    V3 hip = s.frame.toWorldPoint(s.pos, RestRig::root[i]);
    if (!A.retried &&
        length(L.swingTarget - hip) > 1.10f * anatomy().chain[i]) {
      V3 F = tangent(aim, N, s.frame.forward);
      planFoothold(
          s, i,
          withinReach(s, i, footAnchor(i, climb, F, cross(F, N)), N, .04f), N,
          climb, .04f, obstacles);
      A.retried = true;
      A.refined = false;
      A.liftPos = s.pos;
      L.swingStart = L.worldGrip;
      L.swingT = 0;
      L.swingDuration = .04f;
      L.swingLift = .012f;
      return;
    }
    A.retried = false;
    if (length(L.swingTarget - hip) > stretchCap * anatomy().chain[i]) {
      // Still out of reach: no hold this time. The paw stays up and looks.
      A.valid = false;
      return;
    }
    V3 want = A.toNormal;
    SurfaceHit hit = nearestSurface(
        L.swingTarget + want * .02f, .05f, climb, obstacles,
        [&](const SurfaceHit &h) {
          return h.kind != SurfaceKind::Water && dot(h.normal, want) > .2f;
        },
        want);
    bool closeSnap = hit.found && length(hit.point - L.swingTarget) < .045f;
    L.worldGrip = closeSnap ? hit.point : L.swingTarget;
    L.gripNormal = closeSnap ? hit.normal : want;
    L.surface = closeSnap ? hit.kind : A.kind;
    if (L.surface == SurfaceKind::None)
      L.surface = s.surfaceKind;
    L.planted = true;
    L.swingT = 1;
    A.stanceAge = 0;
    A.scripted = false;

    float impulse = climb ? .34f + .12f * u : .16f + .11f * u;
    if (grab.active)
      impulse = std::max(impulse, grab.impact);
    impulse = std::max(impulse, landPulse);
    s.emitPawEvent(i, L.worldGrip, L.gripNormal, impulse, L.surface, false);

    if (grab.active) {
      if (s.limbs[HL].planted && s.limbs[HR].planted)
        s.catchStage = 1;
      return;
    }
    if (mantle.active)
      return;
    // Weight comes onto the leg: the torso dips toward that corner.
    V3 arm = s.frame.toWorldDir(RestRig::root[i]);
    float weight = climb ? .25f : .35f + .12f * u;
    omega = omega + cross(arm, N * -1.f) * (weight * 9.f);
    if (!climb) {
      // The gallop catch already carries the descending torso's momentum.
      float impact = (.04f + .022f * u) * (1.f - boundBlend(u));
      s.velocity = s.velocity - N * impact;
    }
  }

  // The torso swings in under the two pinned forepaws.
  void stepCatch(RunnerState &s, Input in) {
    using namespace loco;
    Catch &c = grab;
    c.t += dt;
    bool hindDown = s.limbs[HL].planted && s.limbs[HR].planted;
    // A long way round to the hanging pose takes proportionally longer.
    float stiff = 13.f / std::max(1.f, c.angle / 1.2f);
    float damp = hindDown ? 1.1f : .5f;
    c.rate += (stiff * stiff * (1.f - c.w) - 2.f * damp * stiff * c.rate) * dt;
    c.w += c.rate * dt;
    if (c.w > 1.05f) {
      // Hips meet the bark.
      c.w = 1.05f;
      c.rate = std::min(c.rate, 0.f);
    }
    float w = c.w, settle = saturate(w);
    BodyFrame frame = rotateFrame(c.from, c.axis, c.angle * w);
    V3 arm = rotateAroundAxis(c.d0, c.axis, c.angle * w) * (1.f - settle) +
             rotateAroundAxis(c.d1, c.axis, -c.angle * (1.f - w)) * settle;
    // The forelegs fold against the impact and push back out.
    c.squashRate +=
        (-24.f * 24.f * c.squash - 2.f * .5f * 24.f * c.squashRate) * dt;
    c.squash = std::clamp(c.squash + c.squashRate * dt, -.045f, .03f);
    V3 pos = c.pivot + arm + c.normal * c.squash;
    // A catch at the very foot of a trunk hangs clear of the ground.
    pos.y = std::max(pos.y, floorHeight(pos.x, pos.z) + .10f);
    s.velocity = (pos - c.last) * (1.f / dt);
    c.last = pos;
    s.pos = pos;
    s.frame = frame;
    s.surfaceUp = c.normal;
    s.gripNormal = c.normal;
    s.groundSpeed = 0;
    s.climbing += (0.f - s.climbing) * blend(12.f);
    s.gaitBlend += (0.f - s.gaitBlend) * blend(10.f);
    s.climbSlide = std::clamp(c.impact * (1.f - .45f * settle), 0.f, 1.f);
    height = dot(s.pos - c.pivot, c.normal);
    groundPoint = s.pos - c.normal * height;
    if (s.catchStage < 1)
      s.catchStage =
          std::min(.97f, c.t / std::max(.05f, s.limbs[HR].swingDuration));
    bool climbInput = std::abs(in.pitch) > .25f || std::abs(in.bank) > .25f;
    if ((climbInput && c.t > .14f) ||
        (hindDown && c.t > .12f && std::abs(1.f - w) < .05f &&
         std::abs(c.rate) < 1.2f) ||
        c.t > .7f)
      finishCatch(s);
  }

  void finishCatch(RunnerState &s) {
    using namespace loco;
    Catch &c = grab;
    c.active = false;
    omega = c.axis * (c.angle * c.rate);
    V3 N = c.normal;
    aim = tangent(s.frame.forward, N, climbUp);
    for (int i : {HL, HR})
      if (!s.limbs[i].planted && aux[i].valid)
        s.limbs[i].swingDuration = std::min(s.limbs[i].swingDuration, .04f);
    s.velocity = onPlane(s.velocity, N);
    gaitPhase = .3f;
    supportLost = 0;
  }

  // Looks for a flat top just over the lip above the forepaws.
  bool tryMantle(RunnerState &s, const ContactMesh *obstacles) {
    using namespace loco;
    V3 N = s.surfaceUp;
    if (std::abs(N.y) > .62f)
      return false;
    V3 out = safeUnit({N.x, 0, N.z}, N);
    auto top = [](const SurfaceHit &h) {
      return h.kind != SurfaceKind::Water && h.normal.y > .68f;
    };
    auto solid = [](const SurfaceHit &h) {
      return h.kind != SurfaceKind::Water;
    };
    for (float inward : {.10f, .20f, .32f, .44f})
      for (float rise : {.06f, .15f, .24f, .34f, .44f}) {
        // Clear air over the lip, then the first thing below it must be a
        // flat top. Anything else is still wall.
        V3 head = s.pos + V3{0, rise, 0};
        V3 over = head - out * (height + inward);
        if (sweepSurface(head, out * -1.f, height + inward, .04f, false,
                         obstacles, solid)
                .found)
          continue;
        SurfaceHit flat =
            sweepSurface(over, {0, -1, 0}, .42f, .05f, false, obstacles, solid);
        if (!flat.found || !top(flat))
          continue;
        float lift = flat.point.y - s.pos.y;
        if (lift > .34f || lift < -.18f)
          continue;
        // Room to stand, clear of the lip.
        V3 stand{};
        bool room = false;
        for (float in : {.24f, .16f, .08f}) {
          V3 foot = flat.point - out * in;
          SurfaceHit under = sweepSurface(foot + V3{0, .14f, 0}, {0, -1, 0},
                                          .34f, .06f, false, obstacles, top);
          if (!under.found)
            continue;
          stand = under.point + under.normal * RestRig::nominalHeight;
          if (nearestSurface(stand, .08f, false, obstacles, solid, {0, 1, 0})
                  .found)
            continue;
          flat.normal = under.normal;
          room = true;
          break;
        }
        if (!room)
          continue;

        Mantle &m = mantle;
        m = {};
        m.active = true;
        m.wall = N;
        m.top = flat.normal;
        m.kind = flat.kind;
        m.tree =
            flat.kind == SurfaceKind::Shelf || flat.kind == SurfaceKind::Bark
                ? (flat.tree >= 0 ? flat.tree : perchNear(flat.point))
                : -1;
        m.p0 = m.last = s.pos;
        m.pace = std::clamp(length(s.velocity) / 2.2f, .7f, 2.f);
        m.p2 = stand;
        V3 lip = flat.point + out * inward;
        m.p1 = lip + out * .12f + V3{0, .17f, 0};
        m.from = s.frame;
        m.to = makeFrame(out * -1.f, flat.normal);
        frameDelta(m.from, m.to, m.axis, m.angle);
        s.mantling = true;
        // Forepaws hook the lip first; hind feet follow cleanly over the crest.
        V3 side = m.to.right;
        for (int i : {FL, FR}) {
          float x = (i == FL ? -1.f : 1.f) * .048f;
          V3 ideal = lip - out * .05f + side * x;
          SurfaceHit hit = sweepSurface(ideal + V3{0, .12f, 0}, {0, -1, 0},
                                        .28f, .05f, false, obstacles, top);
          queueSwing(i, hit.found ? hit.point : ideal,
                     hit.found ? hit.normal : flat.normal,
                     hit.found ? hit.kind : flat.kind, .08f, .065f,
                     i == FL ? 0.f : .04f);
        }
        V3 standFloor = stand - flat.normal * RestRig::nominalHeight;
        for (int i : {HL, HR}) {
          float x = (i == HL ? -1.f : 1.f) * .056f;
          V3 ideal = standFloor - m.to.forward * .09f + side * x;
          SurfaceHit hit = sweepSurface(ideal + V3{0, .14f, 0}, {0, -1, 0},
                                        .30f, .05f, false, obstacles, top);
          queueSwing(i, hit.found ? hit.point : ideal,
                     hit.found ? hit.normal : flat.normal,
                     hit.found ? hit.kind : flat.kind, .09f, .08f,
                     i == HL ? .11f : .15f);
        }
        return true;
      }
    return false;
  }

  // Forepaws hooked over the lip haul the chest across the crest swiftly and
  // carry exit momentum onto the top.
  void stepMantle(RunnerState &s, Input in) {
    using namespace loco;
    Mantle &m = mantle;
    float fore = std::max(pullOf(s, FL), pullOf(s, FR));
    float pace = (in.pitch > .05f ? 1.05f : .82f) * (.90f + .22f * fore);
    m.pace += (pace - m.pace) * blend(18.f);
    m.t = std::min(1.f, m.t + dt * m.pace / .28f);
    float u = m.t, e = 1.f - (1.f - u) * (1.f - u);
    V3 a = lerp(m.p0, m.p1, e), b = lerp(m.p1, m.p2, e);
    V3 pos = lerp(a, b, e);
    float turn = ramp(.15f, .9f, u);
    s.velocity = (pos - m.last) * (1.f / dt);
    m.last = pos;
    s.pos = pos;
    s.frame = rotateFrame(m.from, m.axis, m.angle * turn);
    V3 N = safeUnit(lerp(m.wall, m.top, turn), m.top);
    s.surfaceUp = N;
    s.gripNormal = N;
    aim = tangent(s.frame.forward, N, m.to.forward);
    climbUp = aim;
    height = mix(climbHeight, RestRig::nominalHeight, turn);
    groundPoint = s.pos - N * height;
    s.groundSpeed = length(s.velocity);
    s.climbing += (.7f - s.climbing) * blend(12.f);
    s.climbSlide += (.35f - s.climbSlide) * blend(12.f);
    omega = {};
    spin = 0;
    if (u >= 1) {
      m.active = false;
      s.mantling = false;
      s.tree = m.tree;
      s.surfaceKind = m.kind;
      s.contact = m.tree >= 0 ? Contact::Shelf : Contact::Ground;
      s.frame = m.to;
      s.surfaceUp = m.top;
      s.gripNormal = m.top;
      aim = m.to.forward;
      float exitSpd = std::max(1.8f, std::max(0.f, in.pitch) * 4.5f);
      if (in.walkMod)
        exitSpd = std::min(exitSpd, 1.65f);
      s.velocity = aim * exitSpd;
      faceSign = 1;
      wrapLatch = wrapping = false;
      groundBias = .3f;
      yawRate = 0;
      stillTime = 0;
    }
  }

  // Nimble terrestrial pounce-hop / directional wall-leap with wings folded.
  void pounceHop(RunnerState &s, Input in, float time) {
    using namespace loco;
    bool bark = s.contact == Contact::Bark;
    if (grab.active)
      finishCatch(s);
    mantle.active = false;
    s.mantling = false;
    for (int i = 0; i < 4; ++i)
      if (s.limbs[i].planted)
        s.emitPawEvent(i, s.limbs[i].worldGrip, s.limbs[i].gripNormal,
                       i >= 2 ? .85f : .45f, s.limbs[i].surface, true);
    Angles pose = frameAngles(s.frame, s.yaw);
    float clear = std::max(0.f, .21f - height);
    if (bark) {
      V3 n = safeUnit(s.gripNormal, s.surfaceUp);
      V3 up = tangent({0, 1, 0}, n, climbUp);
      V3 wRight = wallRight(up, n, in);
      float pushOff =
          3.8f - .9f * std::max(0.f, in.pitch) + .6f * std::max(0.f, -in.pitch);
      float upVel =
          4.4f + 1.4f * std::max(0.f, in.pitch) - .8f * std::max(0.f, -in.pitch);
      V3 vel = n * pushOff + V3{0.f, upVel, 0.f} + wRight * (in.bank * 3.6f);
      s.velocity = vel;
      if (vel.x * vel.x + vel.z * vel.z > .16f)
        s.yaw = std::atan2(vel.x, -vel.z);
      else if (n.x * n.x + n.z * n.z > .0025f)
        s.yaw = std::atan2(n.x, -n.z);
      s.pos = s.pos + n * clear;
    } else {
      V3 dir = aim;
      float inputMag = std::min(1.f, std::hypot(in.pitch, in.bank));
      if (in.cameraRelative && inputMag > .05f) {
        V3 camFwd{std::sin(in.cameraYaw), 0.f, -std::cos(in.cameraYaw)};
        V3 camRight{std::cos(in.cameraYaw), 0.f, std::sin(in.cameraYaw)};
        dir = safeUnit(camFwd * in.pitch + camRight * in.bank, dir);
      }
      V3 horiz{s.velocity.x, 0.f, s.velocity.z};
      float hSpd = length(horiz);
      float pop = hSpd < 4.f ? 1.25f : .65f;
      if (in.walkMod)
        pop *= .55f;
      V3 vel = horiz + dir * pop +
               V3{0.f, 4.4f + std::max(0.f, s.velocity.y * .25f), 0.f};
      s.velocity = vel;
      if (vel.x * vel.x + vel.z * vel.z > .16f)
        s.yaw = std::atan2(vel.x, -vel.z);
      s.pos = s.pos + V3{0.f, clear, 0.f};
    }
    leaveSurface(s, pose);
    s.coyoteTimer = 0.f;
    s.hopping = true;
    s.hopTime = 0.f;
    s.flapping = false;
    s.spread = .20f;
    s.releaseTime = .24f;
    s.emitVocal(1);
    poseAir(s, time, false);
  }

  // Coil released. Ground and shelf add the run to a forward and upward
  // push. Bark pushes out from the trunk and up, biased by player input.
  void launch(RunnerState &s, Input in, float time) {
    using namespace loco;
    bool bark = s.contact == Contact::Bark;
    for (int i = 0; i < 4; ++i)
      if (s.limbs[i].planted)
        s.emitPawEvent(i, s.limbs[i].worldGrip, s.limbs[i].gripNormal,
                       i >= 2 ? .95f : .5f, s.limbs[i].surface, true);
    Angles pose = frameAngles(s.frame, s.yaw);
    float clear = std::max(0.f, .21f - height);
    if (bark) {
      V3 n = safeUnit(s.gripNormal, s.surfaceUp);
      V3 up = tangent({0, 1, 0}, n, climbUp);
      V3 wRight = wallRight(up, n, in);
      float outSpd = 5.8f - 1.0f * std::max(0.f, in.pitch);
      float upSpd = 4.0f + 1.4f * std::max(0.f, in.pitch);
      s.velocity = n * outSpd + V3{0, upSpd, 0} + wRight * (in.bank * 3.0f);
      if (s.velocity.x * s.velocity.x + s.velocity.z * s.velocity.z > .04f)
        s.yaw = std::atan2(s.velocity.x, -s.velocity.z);
      else if (n.x * n.x + n.z * n.z > .0025f)
        s.yaw = std::atan2(n.x, -n.z);
      s.pos = s.pos + n * clear;
    } else {
      V3 fwd = s.forward();
      V3 cur{s.velocity.x, 0, s.velocity.z};
      V3 run{runVelocity.x, 0, runVelocity.z};
      if (dot(cur, fwd) > dot(run, fwd))
        run = cur;
      float along = dot(run, fwd);
      if (along < 0)
        run = run - fwd * along;
      s.velocity = run + fwd * 6.2f + V3{0, 3.5f, 0};
      s.pos = s.pos + V3{0, clear, 0};
    }
    leaveSurface(s, pose);
    s.coyoteTimer = 0.f;
    s.hopping = false;
    s.hopTime = 0.f;
    s.releaseTime = .5f;
    s.phase = 0;
    s.flapping = true;
    s.emitVocal(1);
    poseAir(s, time, false);
  }

  // Off an edge at a run, or no surface left under the animal.
  void takeFlight(RunnerState &s, bool leap) {
    using namespace loco;
    Angles pose = frameAngles(s.frame, s.yaw);
    if (leap) {
      V3 N = s.surfaceUp;
      for (int i : {HL, HR})
        if (s.limbs[i].planted)
          s.emitPawEvent(i, s.limbs[i].worldGrip, s.limbs[i].gripNormal, .7f,
                         s.limbs[i].surface, true);
      s.velocity = s.velocity + N * 1.5f + aim * .6f;
      s.pos = s.pos + N * std::max(0.f, .19f - height);
      s.releaseTime = .5f;
    }
    leaveSurface(s, pose);
    poseAir(s, 0, false);
  }

  // Hands the surface pose to the flight model. bodyYaw, bodyPitch and bank
  // rebuild the same torso frame, and pitch starts along the flight path so
  // the first strokes are not stalled.
  void leaveSurface(RunnerState &s, loco::Angles pose) {
    s.contact = Contact::Air;
    s.coil = 0;
    s.mantling = false;
    s.catchStage = 1;
    s.bodyYaw = pose.yaw;
    s.bodyPitch = pose.pitch;
    s.bank = std::clamp(pose.bank, -1.5f, 1.5f);
    float speed = length(s.velocity);
    s.pitch =
        speed > .5f ? std::asin(clampUnit(s.velocity.y / speed)) + .1f : 0.f;
    s.rollRate = s.pitchRate = s.bodyPitchRate = 0;
    s.groundSpeed = 0;
    for (int i = 0; i < 4; ++i) {
      s.limbs[i].planted = false;
      aux[i] = {};
    }
    grab.active = false;
    mantle.active = false;
    airborne = true;
    yawRate = spin = 0;
    omega = {};
    wrapLatch = wrapping = holdBack = false;
    groundBias = landAssist = climbHold = wallTime = 0;
    steepSlope = 0.f;
    vault = vaultTime = 0;
    airLimbVel = {};
    airAccelLocal = {};
    prevAirVel = s.velocity;
    airTime = 0.f;
  }

  void solveLimbs(RunnerState &s) {
    for (int i = 0; i < 4; ++i) {
      LimbState &L = s.limbs[i];
      V3 target = s.frame.toLocalPoint(s.pos, L.worldGrip);
      // The shoulder blade slides forward with a reaching forepaw. Match the
      // skin socket at the point of the shoulder and its 34 mm protraction.
      V3 socketTravel{};
      if (i < 2 && !L.planted && !aux[i].scripted && s.coil <= 0 &&
          (s.contact == Contact::Ground || s.contact == Contact::Shelf)) {
        float reach = loco::ramp(.14f, .25f, -target.z);
        socketTravel.z = -.054f * reach * loco::boundBlend(s.groundSpeed);
      }
      loco::solveTwoBoneIK(i, target, s.frame.toLocalDir(L.gripNormal), L,
                           socketTravel);
    }
  }

  // Water or the edge of the world: stand as sculpted.
  void holdPose(RunnerState &s) {
    for (int i = 0; i < 4; ++i) {
      LimbState &L = s.limbs[i];
      loco::solveTwoBoneIK(i, RestRig::end[i], {0, 1, 0}, L);
      L.planted = false;
      L.swingT = 1;
      L.worldGrip = s.frame.toWorldPoint(s.pos, L.localEnd);
    }
  }

  // Legacy angles the flight model and chase camera still read.
  void syncAngles(RunnerState &s) {
    using namespace loco;
    Angles a = frameAngles(s.frame, s.yaw);
    if (s.contact == Contact::Bark) {
      // Heading into the surface, as stepFlight leaves it at the catch.
      V3 N = s.surfaceUp;
      s.yaw = N.x * N.x + N.z * N.z > .09f ? std::atan2(-N.x, N.z) : a.yaw;
      s.bank = 0;
    } else {
      if (aim.x * aim.x + aim.z * aim.z > .04f)
        s.yaw = std::atan2(aim.x, -aim.z);
      s.bank = std::clamp(a.bank, -.6f, .6f);
    }
    s.bodyYaw = a.yaw;
    s.bodyPitch = s.pitch = a.pitch;
    s.rollRate = s.pitchRate = s.bodyPitchRate = 0;
  }

  // Spine, head and ears on a surface, all read from what the limbs and the
  // torso are actually doing.
  void poseRig(RunnerState &s, Input in, float time) {
    using namespace loco;
    const auto &l = s.limbs;
    bool climb = s.contact == Contact::Bark;
    float u = s.groundSpeed, run = ramp(2.2f, 4.6f, u);
    float coil = ease(s.coil / RunnerState::coilTime);
    float turn = climb ? clampUnit(-.22f * spin) : clampUnit(yawRate / 3.4f);

    // Each girdle slides toward its standing paw: a lazy S that travels down
    // the back as the diagonal changes, converging into vertical dorsal pump
    // at bounding gallop.
    float foreSplit = l[FL].localEnd.z - l[FR].localEnd.z;
    float hindSplit = l[HL].localEnd.z - l[HR].localEnd.z;
    float bounce = dot(s.velocity, s.surfaceUp);
    float climbMove = climb ? saturate(u / .9f) : 0.f;
    V3 spine;
    if (climb) {
      float pullBend = .45f * (pullOf(s, FR) - pullOf(s, FL)) +
                       .25f * (l[FR].gripStrength - l[FL].gripStrength);
      spine.x = std::clamp(2.6f * (hindSplit - foreSplit) +
                               1.6f * (l[FR].localEnd.z - l[FL].localEnd.z) +
                               pullBend + .65f * turn,
                           -1.35f, 1.35f);
    } else {
      spine.x = std::clamp(mix(3.2f, 1.8f, run) * (hindSplit - foreSplit) +
                               .55f * turn,
                           -1.25f, 1.25f);
    }
    // Gathered paws arch the back, a full stretch hollows it. Centered on
    // RestRig::end so standing rest produces exact 0.0 arch.
    float foreAft =
        .5f * (l[FL].localEnd.z + l[FR].localEnd.z) - RestRig::end[FL].z;
    float hindAft =
        .5f * (l[HL].localEnd.z + l[HR].localEnd.z) - RestRig::end[HL].z;
    float foreGrip = .5f * (l[FL].gripStrength + l[FR].gripStrength);
    float hindGrip = .5f * (l[HL].gripStrength + l[HR].gripStrength);
    float thrustBias =
        !climb ? ramp(1.4f, 4.2f, u) * std::clamp(in.pitch, 0.f, 1.f) : 0.f;
    float arch;
    if (climb) {
      arch = (foreAft - hindAft) * (5.2f + 2.8f * climbMove) +
             .50f * climbMove * (foreGrip - hindGrip) +
             .48f * haul * climbMove + .85f * coil;
    } else {
      arch = (foreAft - hindAft) * (1.8f + 5.8f * run) +
             .45f * run * (foreGrip - hindGrip) -
             .32f * run * std::clamp(bounce, -2.5f, 2.5f) +
             .12f * thrustBias * (foreGrip - hindGrip) + .85f * coil;
    }
    if (!climb) {
      float gather = std::cos(2.f * pi * (gaitPhase - .91f));
      arch = mix(arch, 1.14f * gather + .22f * (foreGrip - hindGrip),
                 boundBlend(u) * (1.f - coil));
    }
    if (mantle.active)
      arch += .7f * std::sin(pi * mantle.t);
    if (grab.active)
      arch += .55f * (1.f - saturate(grab.w)) - 6.f * grab.squash;
    spine.y = std::clamp(arch, climb ? -1.35f : -1.15f, climb ? 1.35f : 1.25f);
    // Chest and pelvis roll against each other as paws lift and stand high.
    float unload = (l[FL].gripStrength - l[FR].gripStrength) +
                   (l[HR].gripStrength - l[HL].gripStrength);
    float step = (l[FL].localEnd.y - l[FR].localEnd.y) +
                 (l[HR].localEnd.y - l[HL].localEnd.y);
    if (climb) {
      float pullTwist = .55f * ((pullOf(s, FL) - pullOf(s, FR)) +
                                (pullOf(s, HR) - pullOf(s, HL)));
      spine.z = std::clamp(1.10f * unload + 6.8f * step + pullTwist,
                           -1.35f, 1.35f);
    } else {
      spine.z = std::clamp(mix(.72f, .42f, run) * unload +
                               mix(5.2f, 3.0f, run) * step,
                           -1.25f, 1.25f);
    }

    // Eyes stay level and look where the animal is going.
    V3 head;
    head.z =
        std::clamp(.72f * std::asin(clampUnit(s.frame.right.y)), -.55f, .55f);
    head.x = .5f * turn;
    if (climb) {
      head.y = faceSign > 0.f ? (.42f + .10f * climbMove - .08f * spine.y)
                              : (.34f + .08f * climbMove);
    } else {
      float pitch = std::asin(clampUnit(s.frame.forward.y));
      head.y = -mix(.45f, .95f, run) * pitch - .35f * run
               + .08f * run * spine.y;
    }
    for (int i : {FL, FR})
      if (climb && !l[i].planted && aux[i].valid) {
        // Next handhold.
        V3 d = s.frame.toLocalDir(l[i].swingTarget - s.pos);
        head.x += .42f *
                  std::clamp(std::atan2(d.x, std::max(-d.z, .05f)), -1.f, 1.f);
        head.y += .20f *
                  std::clamp(std::atan2(d.y, std::hypot(d.x, d.z)), -.35f, .55f);
      }
    head.x = std::clamp(head.x, -.85f, .85f);
    head.y = std::clamp(head.y, -.7f, .7f);

    // What the animal does of its own accord while nothing is asked of it.
    (void)time;
    bool calm = !climb && !grab.active && !mantle.active && s.coil <= 0 &&
                s.surfaceUp.y > .8f;
    life.ground(s, stillTime, calm);
    float at = life.settled, shake = life.shake();
    // Standing over one side bends the back toward it and drops that hip.
    spine.x = std::clamp(spine.x + .22f * at * life.lean, -1.25f, 1.25f);
    spine.z = std::clamp(spine.z + .28f * at * life.lean, -1.25f, 1.25f);

    // The ear on the side of a turn swivels out to it before the body
    // follows. On the ground both pin back at speed and lift for an echo.
    float alert = .25f + .35f * run + (climb ? .25f : 0.f);
    float wind = ramp(3.f, 13.f, length(s.air));
    float earBounce = .08f * run * clampUnit(spine.y - .35f * bounce);
    V3 ears{alert - .95f * std::max(0.f, -in.bank) +
                at * (.22f * std::sin(.53f * life.clock + 1.f) - .10f),
            alert - .95f * std::max(0.f, in.bank) +
                at * (.22f * std::sin(.41f * life.clock + 4.f) - .10f),
            saturate(.36f * run + .22f * wind + earBounce)};
    if (!climb)
      ears.z = mix(ears.z, .80f + .035f * clampUnit(bounce), run);
    ears.x = clampUnit(ears.x);
    ears.y = clampUnit(ears.y);
    float echo = saturate(s.echoPing);
    if (echo > .01f) {
      ears.x = clampUnit(ears.x + .68f * echo);
      ears.y = clampUnit(ears.y + .68f * echo);
      float perk = climb ? .65f * echo : std::max(.65f * echo, .92f * run);
      ears.z *= 1.f - perk;
      head.y = std::clamp(head.y + .08f * echo, -.7f, .7f);
      head.z = std::clamp(head.z + .09f * echo * std::sin(life.clock * 3.1f),
                          -.55f, .55f);
    }

    // Climbing tail droop & wall clearance (also drives outward elbow/knee
    // splay), plus wing balance micro-flare.
    float verticality = saturate((.75f - s.surfaceUp.y) / .65f);
    float climbDroop =
        climb ? verticality * ramp(-.20f, .55f, s.frame.forward.y) : 0.f;
    float climbClear =
        climb ? saturate(.45f + .55f * verticality + (grab.active ? .35f : 0.f))
              : .35f * steepSlope;
    float turnFlare =
        !climb ? ramp(2.2f, 5.5f, std::abs(yawRate)) * ramp(1.4f, 4.5f, u) * .65f
               : 0.f;
    float unevenStep = !climb && u > .4f && plantedCount(s) <= 2
                           ? saturate((1.f - s.surfaceUp.y) * 2.5f) * .45f
                           : 0.f;
    float balanceFlare =
        saturate(std::max({landPulse * .85f, turnFlare, s.skidAmount * .60f,
                           unevenStep}));
    s.rig.climbTail.x += (climbDroop - s.rig.climbTail.x) * blend(10.f);
    s.rig.climbTail.y += (climbClear - s.rig.climbTail.y) * blend(14.f);
    s.rig.climbTail.z += (balanceFlare - s.rig.climbTail.z) * blend(14.f);

    // Wall-normal wing fold-back sweeps braking/folded wings clear of bark/rock
    // without lowering s.spread below 0.75 on catch.
    float wallFoldTarget = 0.f;
    if (climb) {
      if (grab.active)
        wallFoldTarget = 1.f;
      else if (s.lastCatch > 0.f)
        wallFoldTarget = std::max(.65f, ease(s.lastCatch / .45f));
      else
        wallFoldTarget = .50f + .40f * ramp(.60f, .10f, s.surfaceUp.y);
    }
    s.rig.wallFoldBack +=
        (wallFoldTarget - s.rig.wallFoldBack) * blend(climb ? 16.f : 10.f);

    // Exertion breathing builds during gallop & climbing, decays smoothly at idle.
    float exertDelta = 0.f;
    if (climb && u > .3f)
      exertDelta = .30f * saturate(u / 2.8f);
    else if (!climb && u > 3.2f)
      exertDelta = .26f * ramp(3.2f, 6.0f, u);
    else
      exertDelta = -.14f * (s.exertion + .18f);
    s.exertion = saturate(s.exertion + exertDelta * dt);
    s.rig.expression.x = s.blink;
    s.rig.expression.y = s.exertion;
    s.rig.expression.z = saturate(landPulse);

    s.rig.spine =
        lerp(s.rig.spine, spine, blend(climb ? 26.f : mix(18.f, 28.f, run)));
    headBase = lerp(headBase, head, blend(mix(10.f, 18.f, run)));
    earBase = lerp(earBase, ears, blend(mix(9.f, 16.f, run)));

    if (!climb && echo > .01f)
      earBase.z = std::min(earBase.z, ears.z);

    // 4-station flexible whip-chain tail drive: sinuous idle sway, hip-coupled
    // walk/trot pendulum, cheetah-like gallop counterbalance S-wave, turn whip,
    // landing shockwave, and gravity-draped climbing balance sweep.
    TailDrive td;
    if (climb) {
      float clearAmt = std::max(s.rig.climbTail.y, .45f);
      td.rootYaw = -.72f * spine.x - .48f * turn;
      td.rootPitch = .22f + .18f * climbMove + .20f * clearAmt;
      td.tipCurlYaw = -.45f * spine.x + .34f * std::sin(1.45f * life.clock);
      td.tipCurlPitch = .32f + .18f * clearAmt;
      td.roll = .56f * spine.z + .44f * turn +
                .28f * std::cos(s.climbPhase - 1.1f) * climbMove;
      td.waveAmpYaw = .28f + .38f * climbMove;
      td.waveAmpPitch = .16f + .16f * climbMove;
      td.wavePhase = s.climbPhase;
      td.waveLag = 1.14f;
      td.gravityWeight = .92f;
      td.aeroStraighten = .06f;
      td.minPitch = mix(-.38f, .14f, saturate(clearAmt));
      td.flutter = .05f;
      td.stiffnessScale = .92f;
    } else {
      float trot = ramp(.20f, 2.2f, u) * (1.f - run);
      float move = saturate(1.f - at);
      float idleWave = std::sin(.92f * life.clock +
                                1.15f * std::sin(.25f * life.clock));
      float idleCurl =
          .62f * std::sin(1.12f * life.clock + 1.8f) *
              (.45f + .55f * std::sin(.22f * life.clock)) +
          .95f * life.twitch * std::sin(13.f * life.clock);
      float skidSign = yawRate >= 0.f ? 1.f : -1.f;
      td.rootYaw = at * (.44f * idleWave - .36f * life.lean) +
                   move * (-.86f * turn - .36f * spine.x -
                           .72f * s.skidAmount * skidSign);
      td.rootPitch =
          at * (-.14f + .20f * std::sin(.52f * life.clock) + .30f * echo) +
          move * (-.08f + .06f * run - .84f * spine.y -
                  .36f * std::clamp(bounce, -2.5f, 2.5f) + .54f * landPulse -
                  .44f * coil + .22f * s.skidAmount);
      td.tipCurlYaw = at * idleCurl + move * (-.48f * turn);
      td.tipCurlPitch = at * (.24f + .18f * echo) +
                        move * (.24f + .16f * run + .44f * landPulse);
      td.roll = at * (.36f * idleWave) +
                move * (.78f * turn + .44f * spine.z + .45f * s.skidAmount +
                        .32f * run * std::sin(s.climbPhase - 1.2f));
      td.waveAmpYaw = .30f * at + .42f * trot + .28f * run;
      td.waveAmpPitch = .14f * at + .22f * trot + .54f * run;
      td.wavePhase =
          move > .15f ? s.climbPhase : (1.45f * life.clock);
      td.waveLag = mix(1.08f, 1.28f, run);
      td.gravityWeight = mix(.82f, .28f, run);
      td.aeroStraighten = .22f * run;
      td.minPitch = mix(-.58f, -.88f, run);
      td.flutter = .36f * run;
      td.stiffnessScale = mix(.85f, 1.10f, run);
    }
    stepTailChain(s, dt, yawRate, td, false);
    // The quick things ride on top unsmoothed: the turn of the head, the
    // flick of an ear, the shake.
    s.rig.head = headBase + life.gaze * at +
                 V3{0, -.16f * shake,
                    .34f * shake * std::sin(life.shakePhase + 1.3f)};
    s.rig.ears = {clampUnit(earBase.x + .55f * life.earTurn[0] * at -
                            1.15f * life.flick(0) - .5f * shake),
                  clampUnit(earBase.y + .55f * life.earTurn[1] * at -
                            1.15f * life.flick(1) - .5f * shake),
                  earBase.z};
  }

  void poseAir(RunnerState &s, float time, bool snap) {
    using namespace loco;
    const Anatomy &an = anatomy();
    (void)time;
    float kick = ease(s.releaseTime / .5f);
    float reach = saturate(s.landingAnticipation);
    float flare = saturate(std::max(s.braking, reach));
    float dive = saturate(s.wingSweep);
    float stream = ramp(6.5f, 18.f, s.speed);
    float slip = saturate(std::max(stream, dive));
    float beat = s.effort * std::sin(s.phase);
    float beatHind = s.effort * std::sin(s.phase - .50f);
    float leapPose = s.hopping ? 1.f : 0.f;
    float hopRise = clampUnit(s.velocity.y / 4.5f);
    float bankN = clampUnit(s.bank);
    float rollN = clampUnit(s.rollRate / 3.f);
    float gDelta = std::clamp(s.load - 1.f, -.8f, 1.5f);
    float pitchSin = std::sin(std::clamp(s.bodyPitch, -1.4f, 1.4f));
    float rough = saturate(std::abs(s.gustRoll) * .75f + s.separation * 1.1f) *
                  (1.f - leapPose);

    // Smoothed body-local linear acceleration for real inertial lag across
    // takeoff surges, wingbeat heaves, high-G banks, zero-G crests, and gusts.
    V3 rawAccelLocal{};
    if (!snap && airTime > 0.f) {
      V3 dv = s.velocity - prevAirVel;
      if (finite(dv) && length(dv) < 2.5f) {
        V3 aLoc = s.frame.toLocalDir(dv * (1.f / dt));
        rawAccelLocal = {std::clamp(aLoc.x, -35.f, 35.f),
                         std::clamp(aLoc.y, -35.f, 35.f),
                         std::clamp(aLoc.z, -35.f, 35.f)};
      }
    }
    if (snap) {
      airAccelLocal = {};
      airLimbVel = {};
      airTime = 0.f;
    } else {
      airAccelLocal = lerp(airAccelLocal, rawAccelLocal, blend(16.f));
      airTime += dt;
    }
    prevAirVel = s.velocity;

    V3 toTarget{0, -.3f, -1};
    if (reach > .01f)
      toTarget =
          safeUnit(s.frame.toLocalDir(s.landingTarget - s.pos), toTarget);
    if (toTarget.z > -.35f)
      toTarget = safeUnit({toTarget.x, toTarget.y, -.35f}, {0, -.3f, -1});

    static constexpr float lifeFreq[4]{4.9f, 5.7f, 6.4f, 7.1f};
    static constexpr float lifePhi[4]{0.f, 2.15f, 1.10f, 4.05f};
    float beatScale = (1.f - .45f * dive) * (1.f - .65f * flare);
    float bankScale = (1.f - .60f * flare) * (1.f - leapPose);
    float calmW = (1.f - .70f * dive) * (1.f - .55f * flare) * (1.f - leapPose);
    float loadScale = (1.f - leapPose) * (1.f - .50f * flare);

    for (int i = 0; i < 4; ++i) {
      LimbState &L = s.limbs[i];
      bool fore = i < 2;
      float side = i % 2 ? 1.f : -1.f;
      V3 root = RestRig::root[i];
      V3 tuck, kicked, open, sole{0, 1, 0};
      if (fore) {
        // Slow glide: softly bent elbows close to ribs, relaxed paws hanging
        // gracefully down-and-slightly-forward under the chest. Fast cruise &
        // dive: airstream sweeps forearms sleekly back along the lower ribcage.
        V3 slowTuck = root + V3{side * .005f, -.094f, -.024f};
        V3 fastTuck = root + V3{-side * .006f, -.062f, .022f + .018f * dive};
        tuck = lerp(slowTuck, fastTuck, slip);
        kicked = root + V3{side * .004f, -.068f, -.096f};
        V3 dir = safeUnit(lerp(V3{side * .18f, -.45f, -.88f},
                               toTarget + V3{side * .18f, 0, 0}, .65f * reach),
                          {0, -.45f, -.88f});
        // Athletic bent-elbow landing reach with ~1.8 cm L/R stagger (FL leads FR).
        float foreStagger = i == FL ? -.009f : .009f;
        open = root + dir * (an.chain[i] * .78f) +
               V3{0.f, i == FL ? .005f : -.005f, foreStagger};
        // pawFrame(up) maps +up to dorsal paw normal and (0, up.z, -up.y) to
        // toes: negative z gives relaxed downward wrist droop / streamlined sweep.
        V3 slowSole = safeUnit({0.f, .68f, -.73f}, {0, 1, 0});
        V3 fastSole = safeUnit({0.f, .18f, -.98f}, {0, 1, 0});
        V3 tuckSole = safeUnit(lerp(slowSole, fastSole, slip), {0, 1, 0});
        V3 openSole = safeUnit(
            lerp(V3{0.f, .86f, -.18f}, toTarget * -1.f, .8f * reach),
            {0, 1, 0});
        sole = safeUnit(lerp(tuckSole, openSole, flare), {0, 1, 0});
      } else {
        // Tuck high and close together parallel to the tail base, streamlining
        // tighter with airspeed and dive.
        V3 slowTuck = root + V3{-side * .004f, -.042f, .150f};
        V3 fastTuck = root + V3{-side * .008f, -.020f + .014f * dive,
                                .174f + .018f * dive};
        tuck = lerp(slowTuck, fastTuck, slip);
        kicked = root + V3{-side * .004f, -.036f, .172f};
        // Athletic bent-knee landing reach with ~1.5 cm L/R stagger (HL vs HR).
        float hindStagger = i == HL ? -.0075f : .0075f;
        open = root + V3{side * .020f, -.116f + (i == HL ? .004f : -.004f),
                         -.016f + hindStagger};
        V3 slowSole = safeUnit({0.f, -.32f, -.95f}, {0, 1, 0});
        V3 fastSole = safeUnit({0.f, -.46f, -.89f}, {0, 1, 0});
        V3 glideSole = safeUnit(lerp(slowSole, fastSole, slip), {0, 1, 0});
        V3 kickSole = safeUnit({0.f, -.36f, -.93f}, {0, 1, 0});
        V3 openSole = safeUnit({0.f, .86f, -.51f}, {0, 1, 0});
        sole = safeUnit(
            lerp(lerp(glideSole, openSole, flare), kickSole,
                 kick * (1.f - flare)),
            {0, 1, 0});
      }
      V3 goal = lerp(lerp(tuck, open, flare), kicked, kick * (1.f - flare));
      if (leapPose > 0.f) {
        V3 hopGoal =
            fore ? (root + V3{side * .014f, -.102f - .018f * (-hopRise),
                              -.082f + .022f * hopRise})
                 : (root + V3{side * .022f, -.088f - .025f * (-hopRise),
                              .095f * hopRise - .030f * (1.f - hopRise)});
        float hopW = leapPose * (1.f - .65f * reach);
        goal = lerp(goal, hopGoal, hopW);
        if (!fore) {
          V3 hopSole = safeUnit(
              lerp(V3{0.f, .86f, -.51f}, V3{0.f, -.20f, -.98f},
                   saturate(hopRise)),
              {0, 1, 0});
          sole = safeUnit(lerp(sole, hopSole, hopW), {0, 1, 0});
        }
      }

      // Wingbeat heave with head-to-tail phase lag (0.5 rad on hindlegs).
      if (fore) {
        goal.y += .022f * beat * beatScale;
        goal.z += .018f * beat * beatScale;
      } else {
        goal.y += .020f * beatHind * beatScale;
        goal.z += .022f * beatHind * beatScale;
      }

      // Banking & carving asymmetry: inside hindleg tucks higher & tighter,
      // outside hindleg trails lower & wider; forelegs shift subtly into bank.
      float inSide = side * bankN;
      float inside = std::max(0.f, inSide);
      float outside = std::max(0.f, -inSide);
      if (fore) {
        float rollShift = std::clamp(.010f * bankN + .004f * rollN, -.014f, .014f);
        goal.x += rollShift * bankScale;
        goal.y += (.009f * inside - .007f * outside) * bankScale;
      } else {
        goal.x += (-side * .008f * inside + side * .010f * outside) * bankScale;
        goal.y += (.016f * inside - .014f * outside) * bankScale;
        goal.z += (.006f * inside - .006f * outside) * bankScale;
      }

      // G-load & pitch weight: high-G pulls limbs down, zero-G crests float them.
      goal.y -= .022f * gDelta * loadScale;
      goal.z += .008f * pitchSin * loadScale;

      // Deterministic calm-glide asynchronous air-tread / breathing micro-life.
      if (calmW > 1e-3f) {
        float ph = lifeFreq[i] * life.clock + lifePhi[i];
        float microX = .005f * std::sin(lifeFreq[i] * .67f * life.clock + 2.3f * float(i));
        float microY = .011f * std::sin(ph) +
                       .003f * std::sin(lifeFreq[i] * .43f * life.clock + 1.7f * float(i));
        float microZ = .010f * std::cos(lifeFreq[i] * .88f * life.clock + lifePhi[i] + .7f);
        goal = goal + V3{microX, microY, microZ} * calmW;
      }

      // Rough air / stall balance reaction: limbs bob and spread slightly outward.
      if (rough > 1e-3f) {
        float bob = std::sin(13.5f * life.clock + 1.9f * float(i));
        float bob2 = std::cos(9.2f * life.clock + 2.7f * float(i));
        goal.x += side * (.016f + .008f * bob2) * rough;
        goal.y += (-.010f + .014f * bob) * rough;
        goal.z += ((fore ? -.010f : -.014f) + .008f * bob2) * rough;
      }

      // Direct physical acceleration inertia clamped cleanly to +/- 2.8 cm.
      V3 inertia = airAccelLocal * -(fore ? .0022f : .0032f);
      float iLen = length(inertia);
      if (iLen > .028f)
        inertia = inertia * (.028f / iLen);

      float folded = std::max(std::abs(an.upper[i] - an.lower[i]) + .008f,
                              .18f * an.chain[i]);
      float maxR = an.chain[i] * (stretchCap - .01f);
      auto clampReach = [&](V3 pt) {
        V3 to = pt - root;
        if (!finite(to))
          return RestRig::end[i];
        float d = length(to);
        if (d < 1e-5f)
          return root + safeUnit(RestRig::end[i] - root, {0, -1, 0}) * folded;
        if (d < folded)
          return root + to * (folded / d);
        if (d > maxR)
          return root + to * (maxR / d);
        return pt;
      };
      goal = clampReach(goal + inertia);

      V3 now =
          L.planted ? s.frame.toLocalPoint(s.pos, L.worldGrip) : L.localEnd;
      if (snap || !finite(now) || length(now - root) > 2.f * an.chain[i]) {
        now = goal;
        airLimbVel[i] = {};
      } else {
        // Agile 2nd-order slightly-underdamped spring-damper for organic
        // secondary motion and follow-through.
        float wn = (fore ? 15.8f : 13.8f) + 4.5f * kick + 3.2f * flare;
        float zeta = fore ? .67f : .64f;
        V3 acc = (goal - now) * (wn * wn) - airLimbVel[i] * (2.f * zeta * wn);
        airLimbVel[i] = airLimbVel[i] + acc * dt;
        float vLen = length(airLimbVel[i]);
        if (vLen > 3.5f)
          airLimbVel[i] = airLimbVel[i] * (3.5f / vLen);
        now = now + airLimbVel[i] * dt;
        V3 clamped = clampReach(now);
        if (length(clamped - now) > 1e-5f) {
          V3 rad = safeUnit(now - root, {0, -1, 0});
          float vr = dot(airLimbVel[i], rad);
          if ((length(now - root) > length(clamped - root) && vr > 0.f) ||
              (length(now - root) < length(clamped - root) && vr < 0.f))
            airLimbVel[i] = airLimbVel[i] - rad * vr;
          now = clamped;
        }
      }
      V3 soleNow = snap || !finite(L.localNormal)
                       ? sole
                       : safeUnit(lerp(L.localNormal, sole, blend(18.f)), sole);
      solveTwoBoneIK(i, now, soleNow, L);
      L.planted = false;
      L.swingT = 1;
      L.surface = SurfaceKind::None;
      L.gripStrength += (0.f - L.gripStrength) * blend(40.f);
      L.load += (0.f - L.load) * blend(30.f);
      L.worldGrip = s.frame.toWorldPoint(s.pos, L.localEnd);
      L.gripNormal = s.frame.toWorldDir(L.localNormal);
      L.swingStart = L.swingTarget = L.worldGrip;
      L.swingNormal = L.gripNormal;
    }

    // Hollow and stretched off the launch, curled to bring the feet round
    // for the grab, with richer wingbeat chest heave.
    V3 spine{.35f * clampUnit(s.wingTrim),
             clampUnit(-.75f * kick * (1.f - flare) + .40f * flare -
                       .15f * dive + .26f * beat -
                       .30f * leapPose * hopRise),
             clampUnit(.14f * s.rollRate + .12f * bankN)};
    // The head holds the horizon through a bank and locks on to the landing.
    V3 head{.32f * clampUnit(s.wingTrim),
            std::clamp(-.30f * (s.bodyPitch - .05f), -.5f, .5f),
            std::clamp(-.62f * s.bank, -.6f, .6f)};
    V3 local = s.frame.toLocalDir(s.landingTarget - s.pos);
    if (reach > .01f && finite(local)) {
      float yaw = std::atan2(local.x, std::max(-local.z, .05f));
      float pitch = std::atan2(local.y, std::hypot(local.x, local.z));
      head.x = mix(head.x, std::clamp(yaw, -.8f, .8f), reach);
      head.y = mix(head.y, std::clamp(pitch, -.7f, .7f), reach);
    }
    // One ear turns out to a bank before the other. On the approach the ear
    // nearer the landing pricks first, and both lie back at speed.
    float trim = clampUnit(s.wingTrim);
    float nearLeft = local.x < 0 ? 1.f : 0.f;
    float first = ease(2.4f * reach), second = ease(1.5f * reach - .2f);
    float brace = saturate(s.braking);
    V3 ears{mix(.15f - .8f * std::max(0.f, -trim), 1.f,
                std::max(brace, nearLeft > .5f ? first : second)),
            mix(.15f - .8f * std::max(0.f, trim), 1.f,
                std::max(brace, nearLeft > .5f ? second : first)),
            ramp(4.f, 15.f, s.speed) * (1.f - .75f * flare)};
    float k = snap ? 1.f : 0.f;
    life.air(s, reach > .01f || kick > .01f || s.hopping);
    float echo = saturate(s.echoPing);
    if (echo > .01f) {
      ears.x = clampUnit(ears.x + .68f * echo);
      ears.y = clampUnit(ears.y + .68f * echo);
      ears.z *= (1.f - .65f * echo);
      head.y = std::clamp(head.y + .08f * echo, -.7f, .7f);
      head.z = std::clamp(head.z + .09f * echo * std::sin(life.clock * 3.1f),
                          -.6f, .6f);
    }

    // Exertion builds during powered wingbeats and decays smoothly on glide.
    float exertDelta = (s.flapping || s.effort > .25f)
                           ? .34f * std::max(s.effort, .5f)
                           : -.12f * (s.exertion + .12f);
    s.exertion = saturate(s.exertion + exertDelta * dt);
    landPulse *= std::exp(-dt * 8.f);
    s.rig.expression = {s.blink, s.exertion, 0.f};
    s.rig.climbTail = lerp(s.rig.climbTail, {}, std::max(k, blend(12.f)));
    s.rig.wallFoldBack +=
        (0.f - s.rig.wallFoldBack) * std::max(k, blend(12.f));
    s.skidAmount += (0.f - s.skidAmount) * std::max(k, blend(12.f));
    s.climbSlide += (0.f - s.climbSlide) * std::max(k, blend(12.f));

    s.rig.spine = lerp(s.rig.spine, spine, std::max(k, blend(14.f)));
    headBase = lerp(headBase, head, std::max(k, blend(12.f)));
    earBase = lerp(earBase, ears, std::max(k, blend(9.f)));
    s.rig.head = headBase + life.gaze;
    s.rig.ears = earBase;
    // 4-station aerodynamic tail chain: wingbeat wave propagation, banking
    // rudder curve + leaf-vane roll, leap-arc drape, flare airbrake, and dive
    // wake flutter.
    float gustN = clampUnit(s.gustRoll);
    float speedN = ramp(5.f, 20.f, s.speed);
    TailDrive td;
    td.rootYaw = -.88f * bankN - .55f * trim + .58f * gustN +
                 .20f * (1.f - dive) * std::sin(1.15f * life.clock);
    td.rootPitch = -.38f * leapPose * hopRise +
                   .34f * gDelta * (1.f - leapPose) + .64f * s.braking -
                   .30f * beatHind * (1.f - .45f * dive) + .16f * s.spread;
    td.tipCurlYaw = .34f * (1.f - .60f * dive) * std::sin(1.65f * life.clock) +
                    .46f * trim + .40f * gustN + .34f * bankN;
    td.tipCurlPitch = .32f * s.braking + .18f * (1.f - dive) - .26f * leapPose * hopRise;
    td.roll = .88f * bankN + .46f * trim + .42f * gustN +
              .24f * s.effort * std::sin(s.phase - 1.1f);
    td.waveAmpYaw = .24f * (1.f - .55f * dive) + .26f * s.effort;
    td.waveAmpPitch =
        .50f * s.effort * (1.f - .40f * dive) + .16f * (1.f - dive) * (1.f - leapPose);
    td.wavePhase = s.effort > .08f ? s.phase : (2.25f * life.clock);
    td.waveLag = 1.18f;
    td.gravityWeight = mix(.58f, .10f, saturate(speedN * (1.f - leapPose * .5f)));
    td.aeroStraighten =
        saturate(.16f * speedN + .65f * dive) * (1.f - .65f * s.braking);
    td.minPitch = -.96f;
    td.flutter =
        saturate(.26f * speedN + .58f * dive + .38f * s.braking + .24f * s.effort);
    td.stiffnessScale = mix(.90f, 1.24f, dive);
    stepTailChain(s, dt, -s.bank * 1.4f, td, snap);
    s.groundSpeed += (0.f - s.groundSpeed) * blend(8.f);
    s.gaitBlend += (0.f - s.gaitBlend) * blend(8.f);
    s.climbing += (0.f - s.climbing) * blend(12.f);
  }
};

} // namespace cliff_flight
