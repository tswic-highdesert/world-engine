#pragma once
#include "planet_voxel_study.hpp"

namespace planet::mining {
constexpr float tick = 1.f / 60.f;
struct Tool {
  const char *name;
  float gw, radius;
};
constexpr Tool tools[] = {{"SURVEY PULSE", 1.2f, 3.8f},
                          {"STRIP CUT", 4.8f, 7.2f},
                          {"CORE BORE", 12.5f, 12.5f}};
struct ThermalScar {
  Axis a, b;
  float radius, age = 0, peak = 3800;
  float heat() const {
    return .69f * std::exp(-age * .21f) + .31f * std::exp(-age * .026f);
  }
};
struct Particle {
  Axis p, v;
  float age, life, size, seed, wet;
  // Upward acceleration in m/s2, and the growth of a puff per second as a
  // multiple of its initial radius.
  float buoyancy = 5.f, growth = 1.75f;
  double launchAltitude = 0;
};
struct Ring {
  Axis p;
  float age, speed;
};

class Simulation {
  uint32_t seed = 42681;
  unsigned ticks = 0;
  Axis lastCut{};
  int stationary = 0, lastMode = -1;
  unsigned ventTicks = 0;
  float sinceCut = 1;
  bool positioned = false;
  double cutBase = 0.;
  bool wasFiring = false, drainage = false;
  float random() {
    seed = 1664525U * seed + 1013904223U;
    return float(seed >> 8) * (1.f / 16777216.f);
  }
  static double magnitude(Axis a) { return std::sqrt(inner(a, a)); }
  Axis orbitalHit(Axis target) const {
    Axis flight = target - emitter, hit{};
    if (ground.raycast(emitter, normalized(flight).render(),
                       magnitude(flight) + 2., hit))
      return hit;
    return target;
  }
  // A dipping mineral lens in the Brackwater bedrock. Integrate its ore
  // fraction over the same cut samples as the host rock.
  static double oreGrade(Axis p, const PlanetVoxels::Sample &sample) {
    if (sample.depth < 5.5f)
      return 0;
    static const Axis deposit = VoxelStudy::shore(64., 15.);
    Axis q = p - deposit * (radius + VoxelStudy::stage());
    double bed = q.y - .12 * q.x + .09 * q.z - 3.4 * std::sin(.11 * q.z);
    return .7 *
           std::exp(-bed * bed / 13. - q.x * q.x / 940. - q.z * q.z / 620.);
  }
  // Estimate removed solid and its composition by paired, stratified SDF
  // samples.
  void carve(PlanetVoxels &v, Axis a, Axis b, float r) {
    constexpr int side = 8, count = side * side * side;
    std::array<Axis, count> pos;
    std::array<PlanetVoxels::Sample, count> before;
    Axis lo{std::min(a.x, b.x) - r, std::min(a.y, b.y) - r,
            std::min(a.z, b.z) - r};
    Axis span{std::abs(a.x - b.x) + 2 * r, std::abs(a.y - b.y) + 2 * r,
              std::abs(a.z - b.z) + 2 * r};
    double cell = span.x * span.y * span.z / count;
    for (int i = 0; i < count; ++i) {
      pos[i] = lo + Axis{(i % side + .5) * span.x / side,
                         (i / side % side + .5) * span.y / side,
                         (i / (side * side) + .5) * span.z / side};
      before[i] = v.sample(pos[i]);
    }
    v.carveCapsule(normalized(a), v.altitude(a), normalized(b), v.altitude(b),
                   r, r * .075);
    for (int i = 0; i < count; ++i)
      if (before[i].sdf <= 0 && v.sample(pos[i]).sdf > 0) {
        volume += cell;
        double ore = cell * oreGrade(pos[i], before[i]);
        strata[before[i].material] += cell - ore;
        strata.back() += ore;
      }
    if (scars.size() == 64)
      scars.erase(scars.begin());
    scars.push_back({a, b, r});
    ++fractureSequence;
  }
  void eject(std::vector<Particle> &group, int amount, size_t limit, int kind) {
    Axis up = normalized(contact);
    Axis east = normalized(
             wedge(std::abs(up.z) < .9 ? Axis{0, 0, 1} : Axis{1, 0, 0}, up)),
         north = wedge(up, east);
    for (int i = 0; i < amount && group.size() < limit; ++i) {
      float az = random() * 6.2831853f, u = random(),
            speed = 15 + 50 * random();
      Axis radial = east * std::cos(az) + north * std::sin(az);
      float spread = tools[mode].radius;
      float lift = .32f + .63f * random();
      Particle p{contact + up * (1. + spread * .4) +
                     radial * (spread * .64 * u),
                 (radial * std::sqrt(1 - lift * lift) + up * lift) * speed,
                 0,
                 1.4f + random() * 3.8f,
                 .035f + .24f * u * u,
                 random() * 100,
                 steam};
      if (kind == 0 && u > .95f)
        p.size *= 2.9f;
      if (kind == 1) {
        p.launchAltitude = positioned ? ground.altitude(contact) : VoxelStudy::stage();
        p.v = radial * (1.2 + 4.8 * u + 3 * steam) + east * 3.1 +
              up * ((24 + 30 * u) * (1 - .62 * steam) + 4 * steam);
        p.life = 12 + 10 * random();
        p.size = 1.3f + 2.1f * u;
      } else if (kind == 2) {
        p.v = wedge(radial, up) * (4 + 7 * u) + up * (8 + 32 * u);
        p.life = 1.2f + 2.3f * random();
        p.size = .015f + .052f * u;
      }
      group.push_back(p);
    }
  }
  // Flooded glass still above the boiling point flashes river water to
  // steam. Probe one hot scar at a time and let soft wisps rise from it.
  void vent() {
    if (scars.empty() || !waterContact || ++ventTicks % 6)
      return;
    const ThermalScar &s = scars[size_t(ventTicks / 6) % scars.size()];
    float heat = s.heat();
    if (heat < .16f)
      return;
    Axis floor = s.b, up = normalized(floor);
    float wet = std::clamp(waterContact(up), 0.f, 1.f);
    if (wet < .2f)
      return;
    Axis east = normalized(
             wedge(std::abs(up.z) < .9 ? Axis{0, 0, 1} : Axis{1, 0, 0}, up)),
         north = wedge(up, east);
    int count = int(.6f + 2.2f * heat * wet);
    for (int i = 0; i < count && plume.size() < 480; ++i) {
      float az = random() * 6.2831853f, reach = s.radius * std::sqrt(random());
      Axis at = normalized(floor + (east * std::cos(az) + north * std::sin(az)) *
                                       double(reach));
      // Only open water boils: skip glass that stands above the river.
      double level = waterLevel ? waterLevel(at) : VoxelStudy::stage();
      if (ground.sampleColumn(at, level + 40).open > level - .3)
        continue;
      Particle p{ground.point(at, level + .2),
                 (east * std::cos(az) + north * std::sin(az)) * (.6 * random()) +
                     up * (1.2 + 2.4 * random()),
                 0,
                 6.5f + 5 * random(),
                 .5f + .9f * random(),
                 random() * 100,
                 2};
      p.buoyancy = .55f + .5f * heat;
      p.growth = .55f + .45f * random();
      plume.push_back(p);
    }
  }
  void integrate(std::vector<Particle> &group, int kind) {
    for (auto &p : group) {
      p.age += tick;
      Axis up = normalized(p.p);
      if (kind == 0)
        p.v = p.v * (1 - .105 * tick) - up * (planet::world.seed.surfaceGravity * tick);
      else {
        double phase = p.seed + .45 * p.age;
        Axis curl{std::cos(phase), 0, std::sin(phase)};
        if (kind == 1 && p.wet > 1.5f)
          // Wisps relax toward a light breeze; they rise at about the
          // buoyant speed instead of accelerating away.
          p.v = p.v + ((curl * .5 + Axis{1.2, 0, .4} - p.v) * .55 +
                       up * p.buoyancy) *
                          tick;
        else if (kind == 1) {
          // The column entrains air and loses buoyancy as it climbs. Near
          // its neutral level it slows and spreads on the wind.
          double rise = ground.altitude(p.p) - p.launchAltitude,
                 lift = p.buoyancy * std::max(0., 1. - rise / 430.);
          p.v = p.v + ((curl + Axis{1.6, 0, .55}) * .9 + up * lift - p.v * .12) *
                          tick;
        }
        else
          p.v = p.v + (wedge(p.v, up) * 1.9 + up * 1.5) * tick;
      }
      p.p = p.p + p.v * tick;
    }
    group.erase(
        std::remove_if(group.begin(), group.end(),
                       [](const Particle &p) { return p.age >= p.life; }),
        group.end());
  }

public:
  PlanetVoxels &ground;
  using Impulse = std::function<void(Axis, float, float)>;
  using Wetness = std::function<float(Axis)>;
  Impulse waterImpulse;
  Wetness waterContact;
  std::function<double(Axis)> waterLevel;
  int mode = 2;
  float time = 0, beam = 0, lock = 0, steam = 0, shock = 0;
  uint32_t fractureSequence = 0, shockSequence = 0;
  double volume = 0;
  std::array<double, 7> strata{};
  Axis contact{}, emitter{};
  std::vector<ThermalScar> scars;
  std::vector<Particle> ejecta, plume, sparks;
  std::vector<Ring> rings;
  explicit Simulation(PlanetVoxels &v, Impulse pressure = {}, Wetness wet = {})
      : ground(v), waterImpulse(std::move(pressure)),
        waterContact(std::move(wet)) {
    Axis start = site(0);
    contact = v.point(start, v.base(start));
    emitter = v.point(VoxelStudy::shore(428, 183), 1170.);
  }
  static Axis tangentEast(Axis up) {
    return normalized(wedge(std::abs(up.z) < .9 ? Axis{0, 0, 1} : Axis{0, 1, 0}, up));
  }
  void placeEmitterAbove(Axis targetDir, Axis lateralHint) {
    Axis up = normalized(targetDir), east = tangentEast(up), north = wedge(up, east);
    Axis lateral = east * inner(east, lateralHint) + north * inner(north, lateralHint);
    if (inner(lateral, lateral) < 1e-10)
      lateral = east;
    emitter = ground.point(up, ground.base(up) + 1150.) + normalized(lateral) * 360.;
    contact = ground.point(up, ground.sampleColumn(up, ground.base(up) + 100.).open);
    positioned = true;
  }
  static Axis site(double progress) {
    return VoxelStudy::shore(75. - 91. * progress,
                             18. * (1. - progress) +
                                 4. * std::sin(pi * progress));
  }
  float temperature() const {
    return beam > 0        ? 3800
           : scars.empty() ? 293
                           : 293 + 3507 * scars.back().heat();
  }
  void pulse() {
    ++shockSequence;
    if (rings.size() == 16)
      rings.erase(rings.begin());
    rings.push_back({contact, 0, 60 + 80 * random()});
    if (waterImpulse)
      waterImpulse(normalized(contact), 16 + tools[mode].radius, 2.8f);
    shock = 1;
  }
  void step(Axis aim, bool fire, float charging = 0) {
    ++ticks;
    time = ticks * tick;
    sinceCut += tick;
    lock = charging;
    beam = fire ? 1.f : 0.f;
    shock *= .941f;
    for (auto &s : scars)
      s.age += tick;
    for (auto &r : rings)
      r.age += tick;
    rings.erase(std::remove_if(rings.begin(), rings.end(),
                               [](const Ring &r) { return r.age > 2.3f; }),
                rings.end());
    const float r = tools[mode].radius;
    if (fire || charging > 0) {
      double base = ground.base(aim);
      auto impact = [&] {
        Axis target = ground.point(aim, ground.sampleColumn(aim, base + 100).open);
        return positioned ? target : orbitalHit(target);
      };
      contact = impact();
      aim = normalized(contact);
      base = ground.base(aim);
      Axis surface = ground.point(aim, base);
      if (fire) {
        double travel = magnitude(surface - lastCut);
        bool moved = travel > r * .55,
             stationaryBore = sinceCut > .62f && stationary < 3;
        if (!wasFiring || moved || lastMode != mode || stationaryBore) {
          bool sweeping =
              wasFiring && moved && travel < r * 2.4 && lastMode == mode;
          if (moved || !wasFiring || lastMode != mode) {
            stationary = 0;
            cutBase = ground.altitude(contact);
          }
          float cutRadius = r;
          const double top = positioned ? cutBase : base;
          double h = top + .09 * r;
          if (mode == 2) {
            cutRadius = r * (stationary == 0   ? 1.38f
                             : stationary == 1 ? 1.f
                                               : .68f);
            h = top + r * (stationary == 0   ? .62
                            : stationary == 1 ? -.20
                                              : -1.17);
          } else if (!sweeping)
            h -= stationary * r * .48;
          Axis end = ground.point(aim, h);
          Axis begin =
              sweeping
                  ? ground.point(normalized(lastCut),
                                 ground.base(normalized(lastCut)) + (h - base))
                  : end;
          // Cut the scripted drainage grade from the open surface down. Each
          // inclined capsule overlaps the next from lip to thalweg.
          if (drainage && mode == 1)
            end = ground.point(aim,
                               std::min(h, double(VoxelStudy::stage()) + 1.6));
          carve(ground, begin, end, cutRadius);
          if (mode == 2 && stationary == 0 && !sweeping) {
            Axis east = tangentEast(aim),
                 north = wedge(aim, east);
            for (int i = 0; i < 5; ++i) {
              double angle = i * 1.256637 + .25 * random();
              Axis d = normalized(
                  surface + (east * std::cos(angle) + north * std::sin(angle)) *
                                r * 1.24);
              Axis f = normalized(
                  ground.point(d, base) +
                  wedge(d, normalized(surface - ground.point(d, base))) *
                      (3.3 + i * .28));
              ground.addCapsule(d, ground.base(d) - 1.35, f,
                                ground.base(f) - 1.65, 1.65 + random() * 1.4,
                                PlanetVoxels::Basalt, .95);
            }
          }
          lastCut = surface;
          sinceCut = 0;
          lastMode = mode;
          ++stationary;
          contact = impact();
          steam = waterContact ? std::clamp(waterContact(aim), 0.f, 1.f) : 0;
          if (!wasFiring || !sweeping || ticks % 3 == 0)
            pulse();
        }
        eject(ejecta, mode + 2, 1200, 0);
        if (ticks % 3 == 0)
          eject(plume, 2 + (steam > .3f), 480, 1);
        eject(sparks, mode + 1, 900, 2);
      }
    }
    if (!fire) {
      steam *= .99f;
      vent();
    }
    integrate(ejecta, 0);
    integrate(plume, 1);
    integrate(sparks, 2);
    wasFiring = fire;
  }
  // Let the steam over a flooded pit develop without advancing the strike.
  // Stills use it after the river solver has caught up with the cut.
  void simmer(int steps) {
    for (int i = 0; i < steps; ++i) {
      vent();
      integrate(plume, 1);
    }
  }
  void script() {
    float t = time;
    double s = std::clamp((t - 3.5) / 5.3, 0., 1.);
    mode = s > 0 ? 1 : 2;
    drainage = true;
    step(site(s), t >= 1.05f && t < 9.6f,
         t < 1.05f ? .08f + .92f * t / 1.05f : 0.f);
    drainage = false;
  }
};

// March in planet-relative doubles. The height field gives inexpensive steps
// in open air; the signed voxel field resolves rims and tunnel ceilings.
inline Axis lookTarget(const PlanetVoxels &ground, Axis eye, V3 forward, V3 viewRight) {
  Axis ray = normalized(axis(forward)), up = normalized(eye);
  // Skip empty space between an orbital observer and the terrain envelope.
  // March only the forward chord, including shallow rays across the limb.
  const double shell = radius + 8000.;
  double along = -inner(eye, ray);
  Axis closest = eye + ray * along;
  double halfChord = std::sqrt(std::max(0., shell * shell - inner(closest, closest)));
  double distance = std::max(0., along - halfChord);
  double limit = along + halfChord;
  Axis point = eye + ray * distance;
  auto clearance = [&](Axis p) {
    Axis d = normalized(p);
    if (ground.hasColumn(d))
      return double(ground.sample(p).sdf);
    return ground.altitude(p) - ground.base(d);
  };
  double gap = distance < limit ? clearance(point) : 0.;
  while (distance < limit) {
    double stride = std::min(limit - distance, std::clamp(std::abs(gap) * .35, 2., 96.));
    Axis next = eye + ray * (distance + stride);
    double nextGap = clearance(next);
    if ((gap < 0.) != (nextGap < 0.) ||
        (std::abs(gap) < 20. && ground.hasColumn(normalized(point)))) {
      Axis hit;
      if (ground.raycast(point, forward, stride, hit))
        return hit;
    }
    distance += stride;
    point = next;
    gap = nextGap;
  }
  Axis ahead = ray - up * inner(ray, up);
  if (inner(ahead, ahead) < 1e-10)
    ahead = wedge(up, axis(viewRight));
  if (inner(ahead, ahead) < 1e-10)
    ahead = Simulation::tangentEast(up);
  Axis target = normalized(up * radius + normalized(ahead) * 65.);
  return ground.point(target, ground.sampleColumn(target, ground.base(target) + 100.).open);
}

class StrikeControl {
public:
  enum class Phase { Idle, Locking, Boring, Cooling };
  Simulation sim;
  Phase phase = Phase::Idle;
  Axis target{};
  explicit StrikeControl(PlanetVoxels &ground, Simulation::Impulse pressure = {}, Simulation::Wetness wet = {})
      : sim(ground, std::move(pressure), std::move(wet)) {}

  static int nextMode(int mode) { return (mode + 2) % 3; }
  void trigger(Axis hit, Axis lateral, int power) {
    target = normalized(hit);
    sim.placeEmitterAbove(target, lateral);
    sim.mode = power;
    sim.beam = 0.f;
    sim.lock = .08f;
    sim.shock = 0.f;
    phase = Phase::Locking;
    ticksLeft = lockTicks;
    remainder = 0.;
    tracking = false;
    continuousPress = true;
  }
  bool active() const { return phase != Phase::Idle; }
  bool hasScars() const { return !sim.scars.empty(); }
  bool needsAim(bool held) const {
    return held && continuousPress && (phase == Phase::Locking || (phase == Phase::Boring && tracking));
  }
  void advance(double dt, bool held, Axis look) {
    if (!active()) return;
    continuousPress &= held;
    remainder += dt;
    constexpr double step = 1. / 60.;
    while (remainder + 1e-10 >= step && active()) {
      remainder -= step;
      switch (phase) {
      case Phase::Locking:
        sim.step(target, false, 1.f - .92f * (ticksLeft - 1) / (lockTicks - 1));
        if (--ticksLeft == 0) {
          phase = Phase::Boring;
          tracking = continuousPress;
          ticksLeft = boreTicks;
        }
        break;
      case Phase::Boring:
        // A release between the last lock tick and the first cut is a tap.
        if (!sim.beam && !continuousPress) tracking = false;
        if (tracking ? continuousPress : ticksLeft > 0) {
          if (tracking) target = normalized(look);
          sim.step(target, true);
          if (!tracking) --ticksLeft;
          break;
        }
        phase = Phase::Cooling;
        [[fallthrough]];
      case Phase::Cooling:
        sim.step(target, false);
        if (sim.plume.empty() && sim.ejecta.empty() && sim.sparks.empty() &&
            sim.rings.empty() && (!hasScars() || sim.scars.back().heat() < .01f)) {
          phase = Phase::Idle;
          for (auto &scar : sim.scars) scar.age = 1000.f;
        }
        break;
      case Phase::Idle:
        break;
      }
    }
  }
private:
  static constexpr int lockTicks = 63, boreTicks = 270; // 1.05 s lock, 4.5 s bore at 60 Hz.
  double remainder = 0;
  int ticksLeft = 0;
  bool tracking = false, continuousPress = false;
};
} // namespace planet::mining
