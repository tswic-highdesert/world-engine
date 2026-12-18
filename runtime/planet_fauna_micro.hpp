#pragma once
#include "planet_skeleton.hpp"
#include "fauna_audio_cue.hpp"

namespace planet {
enum class AnimalAction {
  Roam,
  Graze,
  Drink,
  Alert,
  Flee,
  Ambush,
  Stalk,
  Chase,
  Strike,
  Feed,
  Circle,
  Descend,
  Recover,
  Shelter
};
struct Animal {
  SpeciesId species{};
  uint32_t cohort = 0, index = 0;
  int count = 1, brushSlot = 0;
  bool juvenile = false;
  float scale = 1, energy = 1, hydration = 1, health = 1;
  Axis base{}, up{}, heading{}, velocity{};
  double clock = 0, phase = 0, inAction = 0, nextMeal = 0, grazeDue = 0,
         wornMetres = 0;
  float bank = 0, lowerHead = 0;
  AnimalAction action = AnimalAction::Roam;
  skeleton::Pose pose{};
};
// Shared by the simulation and the renderer, so a feeder's spacing matches
// the bones it reaches for.
struct RemainsFrame {
  Axis base{}, up{}, forward{}, side{};
  double length = 0;
  Axis tail() const { return base - forward * (.455 * length); }
  Axis skull() const { return base + forward * (.67 * length); }
  double girth() const { return .2 * length; }
};
inline RemainsFrame remainsFrame(const KillSite &r) {
  RemainsFrame f;
  f.up = r.pos;
  f.base = r.pos * (radius + r.altitude);
  f.forward = skeleton::tangent({.3, .8, .6}, f.up);
  f.side = wedge(f.forward, f.up);
  double scale = std::cbrt(
      std::clamp(r.kg / std::max(.001f, r.originalKg), .001f, 1.f));
  f.length = skeleton::rigFor(r.species).bodyLength * scale;
  return f;
}
inline Axis nearestOnSegment(Axis a, Axis b, Axis p) {
  Axis ab = b - a;
  double len2 = inner(ab, ab);
  double t = len2 > 1e-12 ? std::clamp(inner(p - a, ab) / len2, 0., 1.) : 0.;
  return a + ab * t;
}
// Closest points between segments p1q1 and p2q2 (Ericson 5.1.9).
inline std::pair<Axis, Axis> nearestBetween(Axis p1, Axis q1, Axis p2,
                                            Axis q2) {
  Axis d1 = q1 - p1, d2 = q2 - p2, r = p1 - p2;
  double a = inner(d1, d1), e = inner(d2, d2), f = inner(d2, r);
  double s = 0, t = 0;
  if (a <= 1e-12 && e <= 1e-12)
    return {p1, p2};
  if (a <= 1e-12) {
    t = std::clamp(f / e, 0., 1.);
  } else {
    double c = inner(d1, r);
    if (e <= 1e-12) {
      s = std::clamp(-c / a, 0., 1.);
    } else {
      double b = inner(d1, d2), denom = a * e - b * b;
      s = denom > 1e-12 ? std::clamp((b * f - c * e) / denom, 0., 1.) : 0.;
      t = (b * s + f) / e;
      if (t < 0) {
        t = 0;
        s = std::clamp(-c / a, 0., 1.);
      } else if (t > 1) {
        t = 1;
        s = std::clamp((b - c) / a, 0., 1.);
      }
    }
  }
  return {p1 + d1 * s, p2 + d2 * t};
}
struct FaunaSurfaces {
  std::function<double(Axis)> floor; // radial altitude in metres
  std::function<double(Axis)> water;
  std::function<std::optional<skeleton::Hit>(Axis, Axis, double)> obstacle;
  std::function<Axis(Axis)> wind;
  std::function<float(Axis)> dustStorm{}; // [0,1] haboob/sandstorm shelter trigger
};

class MicroHydrator {
  using S = SpeciesId;
  using A = AnimalAction;
  using Hit = skeleton::Hit;
  MacroFaunaSim &macro;
  ClimateFloraGrid &climate;
  std::vector<FaunaCohort> claims;
  std::vector<Animal> animals;
  std::vector<KillSite> carrion;
  uint64_t epoch = 0;
  double carry = 0;
  static uint32_t hash(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
  }
  static double noise(uint32_t seed, int n) {
    return (hash(seed + 0x9e3779b9u * n) >> 8) * (1. / 16777216.);
  }
  static Axis ground(Axis n, const FaunaSurfaces &surface) {
    return n * (radius + surface.floor(n));
  }
  static Hit foothold(Axis p, Axis up, const FaunaSurfaces &surface, bool climb,
                      bool toe = true, Axis anchor = {},
                      bool hasAnchor = false) {
    if (climb && surface.obstacle) {
      if (toe && hasAnchor) {
        // Clip a leading reach against a rising cliff, wall, or bark trunk
        // before probing downward behind the face.
        Axis start = anchor + up * .26;
        Axis span = (p + up * .12) - start;
        double dist = skeleton::magnitude(span);
        if (dist > .05) {
          Axis dir = span * (1. / dist);
          if (auto corner = surface.obstacle(start, dir, dist + .12)) {
            if (inner(corner->normal, up) < .72 &&
                inner(dir, corner->normal) < -.08) {
              double overshoot =
                  std::max(0., -inner(p - corner->point, corner->normal));
              Axis along = skeleton::tangent(up, corner->normal);
              Axis probeFrom = corner->point +
                               along * std::min(.48, overshoot + .14) +
                               corner->normal * .24;
              if (auto wall = surface.obstacle(probeFrom, corner->normal * (-1),
                                               .58))
                return *wall;
              return *corner;
            }
          }
        }
      }
      if (auto hit = surface.obstacle(p + up * .70, up * (-1), 1.65))
        return *hit;
      Axis radial = normalized(p);
      if (toe && std::abs(inner(up, radial)) < .78) {
        // A leading toe can pass the last vertical triangle before the body
        // crests. Probe down behind the rim, then back onto the upper wall.
        if (auto top = surface.obstacle(p - up * .28 + radial * .72,
                                        radial * (-1), 3.4))
          return *top;
        if (auto face =
                surface.obstacle(p + up * .60 - radial * .50, up * (-1), 1.50))
          return *face;
      }
      if (toe && hasAnchor) {
        // Wrap outer toes inward onto curved tree bark or narrow basalt columns
        // when the tangent foothold overhangs empty air.
        Axis inward = skeleton::direction(anchor - p, up * (-1));
        for (double angle : {.52, .96, 1.31}) {
          Axis dir = normalized(up * (-std::cos(angle)) +
                                inward * std::sin(angle));
          if (auto wrap = surface.obstacle(p + up * .35, dir, 1.55))
            return *wrap;
        }
      }
      if (toe && skeleton::magnitude(p - ground(radial, surface)) > .7) {
        // On the cap, trailing toes still reach back onto the vertical face.
        Axis east = skeleton::tangent({1, 0, 0}, radial),
             north = wedge(radial, east);
        for (Axis dir : {east, east * (-1), north, north * (-1)})
          if (auto face = surface.obstacle(p - radial * .20, dir, 1.2))
            return *face;
      }
    }
    Axis n = normalized(p);
    return {ground(n, surface), n, false};
  }
  struct Approach {
    Axis point{};
    double gap = 1e9; // ground distance to a free feeding place
  };
  // Feeders take places around the bones: along both flanks and past each
  // end. The nearest place no other body occupies wins. With none free,
  // the gap stays huge and the animal waits its turn.
  Approach approachOf(const KillSite &r, const Animal &a,
                      const FaunaSurfaces &surfaces) const {
    auto f = remainsFrame(r);
    double own = personalRadius(a.species, a.scale);
    double offset = f.girth() + own + .04;
    std::array<Axis, 12> places{};
    for (int k = 0; k < 5; ++k)
      for (int side = 0; side < 2; ++side)
        places[k * 2 + side] =
            f.tail() + (f.skull() - f.tail()) * (k / 4.) +
            f.side * (side ? offset : -offset);
    places[10] = f.tail() - f.forward * offset;
    places[11] = f.skull() + f.forward * offset;
    Approach best{};
    for (Axis place : places) {
      Axis flat = place - a.base;
      flat = flat - f.up * inner(flat, f.up);
      double gap = skeleton::magnitude(flat);
      if (gap >= best.gap)
        continue;
      BodyShape spot;
      spot.segment[0] = {place, place};
      spot.reach[0] = own;
      spot.segments = 1;
      spot.center = place;
      spot.bound = own;
      bool open = true;
      for (size_t i = 0; i < animals.size() && open; ++i)
        if (animals[i].count && &animals[i] != &a)
          open = overlap(spot, i < shapes.size()
                                   ? shapes[i]
                                   : bodyShape(animals[i], surfaces)) <= .02;
      if (open)
        best = {place, gap};
    }
    return best;
  }
  static void setAction(Animal &a, A act) {
    if (a.action != act) {
      a.action = act;
      a.inAction = 0;
    }
  }
  static BehaviorState behavior(A action) {
    switch (action) {
    case A::Drink:
      return BehaviorState::Drinking;
    case A::Alert:
    case A::Flee:
      return BehaviorState::Fleeing;
    case A::Ambush:
    case A::Stalk:
      return BehaviorState::Stalking;
    case A::Chase:
    case A::Strike:
      return BehaviorState::Hunting;
    case A::Circle:
    case A::Descend:
    case A::Feed:
      return BehaviorState::Scavenging;
    case A::Roam:
      return BehaviorState::Migrating;
    default:
      return BehaviorState::Foraging;
    }
  }
  static void pose(Animal &a, const FaunaSurfaces &surface) {
    skeleton::Motion motion{a.base,    a.up,
                            a.heading, a.velocity,
                            a.phase,   a.clock,
                            a.scale,   a.lowerHead,
                            a.bank,    a.action == A::Circle ? .95f : .44f};
    skeleton::articulate(a.pose, a.species, motion, [&](Axis p, Axis up) {
      return foothold(p, up, surface, a.species == S::CragArachnid, true,
                      a.base, true);
    });
  }
  double habitatAltitude(S s, Axis n, const FaunaSurfaces &surface,
                         double variation) const {
    double floor = surface.floor(n), water = surface.water(n);
    if (traits(s).habitat == Habitat::Marine) {
      double depth = water - floor;
      if (s != S::PelagicLeviathan && depth > 1. && depth <= 120.) {
        // The local bed and current water stage resolve nursery pockets even
        // in mixed shoreline cells. Schools swim above the benthic canopy.
        const auto &g = climate.geographyCells()[macro.cellOf(n)];
        field::Ecology ecology;
        field::vec3 pos{float(n.x), float(n.y), float(n.z)};
        auto m = ecology.evaluateMarine(pos, pos, float(depth), g.slopeMean, 0,
                                        g.foldBelt, 0, g.upwelling,
                                        g.baseWet * g.coastalScore);
        auto reef =
            ecology.evaluateReef(m, float(depth), g.slopeMean, .5f, .5f);
        double cover = reef.seagrass + reef.reef + reef.kelp;
        double clearance = (s == S::TideLancer ? .9 : .34) + 1.45 * variation;
        double bedLane =
            std::min(water - .65, floor + reef.canopyHeight + clearance);
        return (1. - cover) * (water - depth * .35) + cover * bedLane;
      }
      return water - std::clamp(depth * .35, 0.,
                                2.8 + variation * 3.5 +
                                    (s == S::PelagicLeviathan ? 2.5 : 0.));
    }
    if (traits(s).habitat == Habitat::Air)
      return std::max(floor, water) + 7. + variation * 8.;
    return floor;
  }
  void hydrate(const FaunaCohort &h, int budget, const FaunaSurfaces &surface) {
    Axis east = skeleton::tangent({1, 0, 0}, h.pos), north = wedge(h.pos, east);
    Axis course = skeleton::direction(axis(h.vel), north);
    int total = std::min(h.size(), budget);
    int young = h.juveniles == 0 ? 0
                : h.adults == 0
                    ? total
                    : std::clamp(int(std::lround(double(total) * h.juveniles /
                                                 h.size())),
                                 1, total - 1);
    int adults = total - young;
    std::array<bool, capacity> busy{};
    for (const auto &a : animals)
      busy[a.brushSlot] = true;
    int slot = 0;
    for (int i = 0; i < total; ++i) {
      Animal a;
      while (busy[slot])
        ++slot;
      a.brushSlot = slot++;
      a.index = i;
      a.cohort = h.id;
      a.species = h.species;
      a.juvenile = i >= adults;
      int group = a.juvenile ? young : adults,
          n = a.juvenile ? h.juveniles : h.adults;
      int j = a.juvenile ? i - adults : i;
      a.count = n / group + (j < n % group);
      uint32_t seed = hash(h.seed + uint32_t(i) * 0x9e3779b9u);
      double angle = noise(seed, 1) * 2 * pi;
      double spread = i ? std::sqrt(noise(seed, 2)) * std::sqrt(double(total)) *
                              (h.species == S::CragArachnid ? 5.5 : 2.1)
                        : 0.;
      Axis dir = normalized(h.pos * radius +
                            (east * std::cos(angle) + north * std::sin(angle)) *
                                spread);
      a.heading =
          skeleton::tangent(course + east * (noise(seed, 3) - .5) * .9, dir);
      if (!macro.habitatAt(h.species, dir))
        dir = h.pos;
      double bed = surface.floor(dir), water = surface.water(dir);
      auto habitat = traits(h.species).habitat;
      if ((habitat == Habitat::Marine && water - bed < 1.) ||
          ((habitat == Habitat::Land || habitat == Habitat::Litter) &&
           bed < water - .15))
        dir = h.pos;
      if (i && surface.obstacle && h.species != S::CragArachnid &&
          (habitat == Habitat::Land || habitat == Habitat::Litter)) {
        // Never scatter a walker into a trunk or boulder: stop the spread
        // a body length short of the first obstacle on the way out.
        Axis from = ground(h.pos, surface) + h.pos * .5;
        Axis span = ground(dir, surface) + dir * .5 - from;
        double out = skeleton::magnitude(span);
        double margin = personalRadius(h.species, 1.f) +
                        .5 * skeleton::rigFor(h.species).bodyLength;
        if (out > 1e-3)
          if (auto hit = surface.obstacle(from, span * (1. / out), out + margin))
            dir = normalized(
                from + span * (std::max(0., skeleton::magnitude(hit->point - from) -
                                                margin) /
                               out));
      }
      a.up = dir;
      a.scale = float(.89 + .23 * noise(seed, 4)) * (a.juvenile ? .63f : 1.f);
      a.clock = noise(seed, 5) * 24;
      a.phase = noise(seed, 6);
      a.energy = h.energy;
      a.hydration = h.hydration;
      a.health = h.health;
      a.base = dir * (radius +
                      habitatAltitude(h.species, dir, surface, noise(seed, 7)));
      if (h.species == S::CragArachnid && surface.obstacle) {
        // Individuals near a standing face begin attached to its exterior.
        // Others start on the ground and acquire walls as they encounter them.
        double nearest = 2.2 * a.scale;
        std::optional<Hit> grip;
        for (double height : {.88, 1.35, .42})
          for (int ray = 0; ray < 8; ++ray) {
            Axis along = skeleton::tangent(a.heading, dir);
            double turn = ray * pi * .25;
            along = along * std::cos(turn) + wedge(dir, along) * std::sin(turn);
            Axis start = a.base + dir * (height * a.scale);
            auto hit = surface.obstacle(start, along, nearest);
            if (hit && std::abs(inner(hit->normal, dir)) < .65) {
              nearest = skeleton::magnitude(hit->point - start);
              grip = hit;
            }
          }
        if (grip) {
          a.base = grip->point;
          a.up = grip->normal;
          a.heading = skeleton::tangent(dir, a.up);
        }
      }
      a.action = grazer(h.species) &&
                         traits(h.species).habitat == Habitat::Land &&
                         std::fmod(a.clock, 19.) < 7
                     ? A::Graze
                     : A::Roam;
      a.lowerHead = a.action == A::Graze ? 1 : 0;
      pose(a, surface);
      animals.push_back(a);
    }
  }
  FaunaCohort summarize(const FaunaCohort &claim) const {
    auto h = claim;
    h.adults = h.juveniles = 0;
    Axis positions{}, velocities{};
    double energy = 0, hydration = 0, health = 0;
    std::array<int, 9> votes{};
    for (auto &a : animals)
      if (a.cohort == h.id && a.count) {
        (a.juvenile ? h.juveniles : h.adults) += a.count;
        positions = positions + a.base * a.count;
        velocities = velocities + a.velocity * a.count;
        energy += double(a.energy) * a.count;
        hydration += double(a.hydration) * a.count;
        health += double(a.health) * a.count;
        votes[int(behavior(a.action))] += a.count;
      }
    if (h.size()) {
      h.pos = normalized(positions);
      h.vel = (velocities * (1. / h.size())).render();
      h.energy = energy / h.size();
      h.hydration = hydration / h.size();
      h.health = health / h.size();
      h.state = BehaviorState(std::max_element(votes.begin(), votes.end()) -
                              votes.begin());
    }
    return h;
  }
  void release(size_t i) {
    auto h = summarize(claims[i]);
    if (!macro.habitatAt(h.species, h.pos))
      h.pos = claims[i].pos;
    if (!macro.commitDehydration(h, 0.f))
      throw std::logic_error("Lost fauna hydration claim");
    animals.erase(std::remove_if(animals.begin(), animals.end(),
                                 [&](auto &a) { return a.cohort == h.id; }),
                  animals.end());
    claims.erase(claims.begin() + i);
  }
  void resetEpoch() {
    if (epoch == macro.worldEpoch())
      return;
    animals.clear();
    claims.clear();
    carrion.clear();
    carry = 0;
    epoch = macro.worldEpoch();
  }
  void kill(Animal &prey) {
    if (!prey.count)
      return;
    --prey.count;
    float kg = traits(prey.species).bodyKg * (prey.juvenile ? .45f : 1.f);
    Axis n = normalized(prey.base);
    carrion.push_back(
        {n, kg, kg, prey.species, skeleton::magnitude(prey.base) - radius});
    macro.localKill(n);
    if (prey.count)
      setAction(prey, A::Flee);
  }
  // Resolve the body overlap steering leaves behind. Heavier bodies yield
  // less. Carcasses and wall-clinging climbers hold their ground.
  std::vector<size_t> separate(double dt, const FaunaSurfaces &surfaces) {
    using skeleton::magnitude;
    std::vector<size_t> moved;
    const size_t n = animals.size();
    std::vector<BodyShape> bodies(n);
    std::vector<double> give(n, 0.);
    for (size_t i = 0; i < n; ++i) {
      const auto &a = animals[i];
      if (!a.count)
        continue;
      bodies[i] = bodyShape(a, surfaces);
      bool clinging = a.species == S::CragArachnid &&
                      inner(a.up, normalized(a.base)) < .85;
      double kg = traits(a.species).bodyKg * std::pow(double(a.scale), 3.);
      give[i] = clinging ? 0. : 1. / std::max(.01, kg);
    }
    std::vector<BodyShape> bones;
    for (const auto &r : carrion)
      bones.push_back(remainsShape(r));
    // Gauss-Seidel on tentative offsets: each contact sees the moves already
    // made this tick, so a pack converging at a sprint settles in a few
    // sweeps. Terrain and habitat are checked once, on the final move.
    std::vector<Axis> push(n);
    auto shifted = [&](size_t i) {
      BodyShape b = bodies[i];
      for (int s = 0; s < b.segments; ++s)
        for (auto &p : b.segment[s])
          p = p + push[i];
      b.center = b.center + push[i];
      return b;
    };
    auto outward = [&](size_t i, Axis away) {
      if (magnitude(away) < 1e-9)
        away = wedge(normalized(animals[i].base), animals[i].heading);
      return skeleton::direction(away, animals[i].heading);
    };
    for (int sweep = 0; sweep < 6; ++sweep) {
      bool touching = false;
      for (size_t i = 0; i < n; ++i) {
        if (!animals[i].count)
          continue;
        for (size_t k = i + 1; k < n; ++k) {
          if (!animals[k].count || give[i] + give[k] <= 0 ||
              magnitude(bodies[i].center + push[i] - bodies[k].center -
                        push[k]) > bodies[i].bound + bodies[k].bound)
            continue;
          Axis away{};
          double depth = overlap(shifted(i), shifted(k), &away);
          if (depth <= 1e-4)
            continue;
          touching = true;
          away = outward(i, away);
          double total = give[i] + give[k];
          push[i] = push[i] + away * (depth * give[i] / total);
          push[k] = push[k] - away * (depth * give[k] / total);
        }
        if (give[i] <= 0)
          continue;
        for (const auto &shape : bones) {
          Axis away{};
          double depth = overlap(shifted(i), shape, &away);
          if (depth > 1e-4) {
            touching = true;
            push[i] = push[i] + outward(i, away) * depth;
          }
        }
      }
      if (!touching)
        break;
    }
    // Fast enough to separate a pack converging on one prey at a sprint.
    const double cap = std::max(.02, 12. * dt);
    for (size_t i = 0; i < n; ++i) {
      auto &a = animals[i];
      if (!a.count)
        continue;
      auto habitat = traits(a.species).habitat;
      bool fluid = habitat == Habitat::Air || habitat == Habitat::Marine;
      Axis radial = normalized(a.base);
      // Swimmers and flyers may also part vertically.
      double lift = fluid ? inner(push[i], radial) : 0.;
      Axis move = push[i] - radial * inner(push[i], radial);
      double m = magnitude(move), total = std::hypot(m, lift);
      if (total < 1e-6)
        continue;
      if (total > cap) {
        move = move * (cap / total);
        lift *= cap / total;
        m *= cap / total;
      }
      if (!fluid && surfaces.obstacle && m > 1e-6) {
        // Slide along rock or bark rather than through it.
        if (auto hit = surfaces.obstacle(a.base + radial * .4, move * (1. / m),
                                         m + .3)) {
          Axis wall = hit->normal - radial * inner(hit->normal, radial);
          if (magnitude(wall) > 1e-3) {
            wall = normalized(wall);
            move = move - wall * std::min(0., inner(move, wall));
          }
          m = magnitude(move);
          if (m < 1e-6 || surfaces.obstacle(a.base + radial * .4,
                                            move * (1. / m), m + .3))
            continue;
        }
      }
      Axis target = a.base + move, nn = normalized(target);
      if (!macro.habitatAt(a.species, nn))
        continue;
      double alt = magnitude(a.base) - radius + lift;
      Axis next{};
      if (habitat == Habitat::Marine) {
        double bed = surfaces.floor(nn), sea = surfaces.water(nn);
        double margin =
            skeleton::rigFor(a.species).bodyHeight * a.scale + .25;
        if (sea - bed < 2 * margin)
          continue;
        next = nn * (radius + std::clamp(alt, bed + margin, sea - margin));
      } else if (habitat == Habitat::Air) {
        next = nn * (radius + std::max(alt, surfaces.floor(nn) + .2));
      } else if (a.species == S::CragArachnid) {
        next = foothold(target, a.up, surfaces, bool(surfaces.obstacle), false)
                   .point;
        if (magnitude(next - target) > .35)
          continue;
      } else {
        double bed = surfaces.floor(nn);
        if (bed < surfaces.water(nn) - .15)
          continue;
        next = nn * (radius + bed);
      }
      // A jostled animal steps with the shove, so swing feet still land.
      // Keep grounded velocity aligned with facing instead of injecting lateral
      // sliding vectors into debug kinematics.
      double stepDist = magnitude(next - a.base);
      a.phase += stepDist /
                 std::max(.27, double(skeleton::rigFor(a.species).bodyHeight *
                                      a.scale) *
                                   .9);
      if (fluid) {
        a.velocity = a.velocity + (next - a.base) * (1. / dt);
      } else {
        double forwardSpeed = inner(a.velocity, a.heading);
        if (forwardSpeed > .05) {
          Axis tangentVel =
              a.heading * forwardSpeed +
              a.up * inner(a.velocity, a.up);
          a.velocity = tangentVel;
        }
      }
      a.base = next;
      moved.push_back(i);
    }
    return moved;
  }
  void tick(double dt, Axis observer, Axis observerVel,
            const FaunaSurfaces &surfaces) {
    shapes.resize(animals.size());
    for (size_t i = 0; i < animals.size(); ++i)
      shapes[i] = bodyShape(animals[i], surfaces);
    for (auto &a : animals) {
      if (!a.count)
        continue;
      a.clock += dt;
      a.inAction += dt;
      Axis radial = normalized(a.base), steer = a.heading;
      double speed = 1., targetAltitude = 0;
      Habitat habitat = traits(a.species).habitat;
      bool marine = habitat == Habitat::Marine, air = habitat == Habitat::Air;
      Axis cohesion{}, alignment{}, separation{}, personal{};
      int neighbors = 0;
      Animal *prey = nullptr, *danger = nullptr;
      double preyDist = 85, dangerDist = 34;
      const double own = personalRadius(a.species, a.scale);
      for (auto &b : animals) {
        if (!b.count || &b == &a)
          continue;
        Axis delta = b.base - a.base;
        double d = skeleton::magnitude(delta);
        if (b.cohort == a.cohort && d < 22.) {
          cohesion = cohesion + delta;
          alignment = alignment + b.heading;
          ++neighbors;
          if (d < 2.5)
            separation = separation - delta * (1. / std::max(.04, d * d));
        }
        // Give every body, of any species, room before contact. The
        // positional pass after the move resolves what steering misses.
        double room = 1.65 * (own + personalRadius(b.species, b.scale));
        if (d < room)
          personal = personal - skeleton::direction(delta, a.heading) *
                                    ((room - d) / room);
        if (predator(a.species) &&
            MacroFaunaSim::canHunt(a.species, b.species) && d < preyDist) {
          prey = &b;
          preyDist = d;
        }
        if (predator(b.species) &&
            MacroFaunaSim::canHunt(b.species, a.species) &&
            (b.action == A::Chase || b.action == A::Strike ||
             (b.action == A::Stalk && d < 13)) &&
            d < dangerDist) {
          danger = &b;
          dangerDist = d;
        }
      }
      if (neighbors && a.species != S::CragArachnid)
        steer = steer + (cohesion * .09 + alignment * .60) * (1. / neighbors) +
                separation * 1.5;
      KillSite *meal = nullptr;
      double mealDist = 120;
      Approach reach{};
      for (auto &r : carrion) {
        if (r.kg <= .01f)
          continue;
        double d = skeleton::magnitude(r.pos * (radius + r.altitude) - a.base);
        if (d < mealDist) {
          meal = &r;
          mealDist = d;
        }
      }
      if (meal && (predator(a.species) || a.species == S::CarrionKite ||
                   a.species == S::SporeCrawler))
        reach = approachOf(*meal, a, surfaces);
      double floor = surfaces.floor(radial), water = surfaces.water(radial);
      double above = skeleton::magnitude(a.base) - radius;
      targetAltitude = habitatAltitude(a.species, radial, surfaces,
                                       .5 + .5 * std::sin(a.clock * .25));
      Axis toObserver = observer - a.base;
      double observerDist = skeleton::magnitude(toObserver);
      bool approach = observerDist < 48 &&
                      inner(observerVel, toObserver) < -observerDist * 4.5;
      float fire = marine || air ? 0.f : climate.fireIntensity(radial.render());
      float dust = (!marine && !air && surfaces.dustStorm)
                       ? std::clamp(surfaces.dustStorm(radial), 0.f, 1.f)
                       : 0.f;
      if (fire > .055f) {
        // Descend the burn gradient, including when the source lies across a
        // face.
        Axis east = skeleton::tangent({1, 0, 0}, radial),
             north = wedge(radial, east);
        auto slope = [&](Axis axis) {
          return climate.fireIntensity((radial - axis * .008).render()) -
                 climate.fireIntensity((radial + axis * .008).render());
        };
        steer = skeleton::direction(east * slope(east) + north * slope(north),
                                    a.heading);
        setAction(a, A::Flee);
        speed = grazer(a.species) ? 5.6 : 3.2;
      } else if (dust >= .35f &&
                 (a.species == S::DuneShell || grazer(a.species))) {
        // Desert haboob shelter/burrow reflex: hunker low into the leeward sand.
        setAction(a, A::Shelter);
        speed = 0.;
        steer = a.heading;
      } else if (grazer(a.species)) {
        if (danger || approach ||
            ((a.action == A::Flee || a.action == A::Alert) &&
             a.inAction < 1.4)) {
          if (a.action != A::Flee && a.action != A::Alert)
            setAction(a, A::Alert);
          if (a.action == A::Alert && a.inAction > .28)
            setAction(a, A::Flee);
          Axis away = danger     ? a.base - danger->base
                      : approach ? toObserver * (-1)
                                 : a.heading;
          steer = skeleton::direction(away, a.heading) * 3. + separation * .55;
          speed = a.action == A::Alert ? .18 : marine ? 4.4 : 5.;
        } else if (!marine && floor - water < 1.25 && a.hydration < .94f) {
          setAction(a, A::Drink);
          speed = 0;
          a.hydration = std::min(1.f, a.hydration + float(dt * .024));
        } else if (!marine && std::fmod(a.clock, 19.) < 7.) {
          setAction(a, A::Graze);
          speed = 0;
          if (a.clock >= a.grazeDue) {
            float intake =
                climate.applyGrazing(macro.cellOf(radial), .000035f * a.count);
            a.energy = std::min(1.f, a.energy + intake * 22.f / a.count);
            a.grazeDue = a.clock + 2.;
          }
        } else {
          setAction(a, A::Roam);
          speed = marine ? 1.7 : .8;
          if (marine && a.clock >= a.grazeDue) {
            int cell = macro.cellOf(radial);
            const auto &g = climate.geographyCells()[cell];
            if (g.landFraction < .25f) {
              float bite = (.000024f + .000040f * g.nursery) * a.count;
              float intake = climate.applyGrazing(cell, bite);
              a.energy = std::min(1.f, a.energy + intake * 22.f / a.count);
            }
            a.grazeDue = a.clock + 3.;
          }
          if (!marine && a.hydration < .72f && floor - water < 12.) {
            Axis east = skeleton::tangent(a.heading, radial),
                 north = wedge(radial, east);
            for (Axis along : {east, north}) {
              double rise = surfaces.floor(normalized(a.base + along * 3.)) -
                            surfaces.floor(normalized(a.base - along * 3.));
              steer = steer - along * std::clamp(rise, -2., 2.);
            }
          }
        }
      } else if ((a.species == S::CarrionKite ||
                  a.species == S::SporeCrawler) &&
                 meal) {
        Axis to = meal->pos * (radius + meal->altitude) - a.base;
        Axis flat = to - radial * inner(to, radial);
        double d = skeleton::magnitude(flat);
        bool crowded = reach.gap > 1e8; // every feeding place is taken
        if (air && (crowded || (a.action != A::Descend && a.action != A::Feed &&
                                (a.action != A::Circle ||
                                 a.inAction < 5. + a.index * .6)))) {
          setAction(a, A::Circle);
          Axis inward = skeleton::direction(flat, a.heading);
          steer = wedge(radial, inward) +
                  inward * std::clamp((d - 6.) * .45, -2., 2.);
          targetAltitude = meal->altitude + 6.5 + .4 * a.index;
          speed = 4.5;
        } else if (crowded) {
          setAction(a, A::Roam);
          speed = .3;
        } else {
          // Land beside the bones, not on them; each feeder takes the
          // nearest open stretch of the carcass.
          bool landed = !air || above - meal->altitude < 1.2;
          setAction(a, reach.gap < .3 && landed ? A::Feed : A::Descend);
          Axis aim = reach.point - a.base;
          aim = aim - radial * inner(aim, radial);
          steer = reach.gap > .05 ? aim : a.heading;
          targetAltitude = meal->altitude + .35;
          speed = std::clamp(reach.gap * 2.5, 0., std::min(5., d));
        }
      } else if (predator(a.species) && a.action == A::Recover &&
                 a.inAction < 3.) {
        // Post-pursuit recovery trot: decelerate smoothly and regain stamina
        // before resetting into ambush.
        speed = .65;
        steer = a.heading;
      } else if (predator(a.species) && a.clock >= a.nextMeal && prey) {
        Axis toPrey = prey->base - a.base;
        Axis toPreyDir = skeleton::tangent(toPrey, radial);
        if (!air && !marine) {
          if (a.action != A::Ambush && a.action != A::Stalk &&
              a.action != A::Chase && a.action != A::Strike)
            setAction(a, A::Ambush);
          if (a.action == A::Ambush &&
              ((a.inAction >= .45 && inner(a.heading, toPreyDir) > .90) ||
               a.inAction >= 1.5))
            setAction(a, A::Stalk);
          if (a.action == A::Stalk &&
              ((a.inAction > .9 && preyDist < 55) ||
               (prey->action == A::Flee && a.inAction > .35 && preyDist < 38)))
            setAction(a, A::Chase);
        } else {
          if (a.action != A::Stalk && a.action != A::Chase &&
              a.action != A::Strike)
            setAction(a, A::Stalk);
          if (a.action == A::Stalk && a.inAction > 1.2 && preyDist < 55)
            setAction(a, A::Chase);
        }
        if (a.action == A::Chase && preyDist < 1.65 * a.scale)
          setAction(a, A::Strike);
        if (a.action == A::Chase && !air && !marine &&
            (a.inAction > 5.5 || preyDist > 60.)) {
          // Burst exhausted against agile moving prey: break off to recover.
          setAction(a, A::Recover);
          a.nextMeal = a.clock + 3.;
          speed = .65;
          steer = a.heading;
        } else {
          if (a.action == A::Chase || a.action == A::Strike) {
            double leadT = std::clamp(preyDist / 11., 0., .65);
            steer = (prey->base + prey->velocity * leadT) - a.base;
          } else {
            steer = toPrey;
          }
          if (air)
            targetAltitude = skeleton::magnitude(prey->base) - radius + .4;
          speed = a.action == A::Ambush ? 0.
                  : a.action == A::Stalk ? 1.3
                  : marine               ? 8.
                                         : 8.4;
          if (a.action == A::Strike && a.inAction > .12) {
            if (preyDist < 2.4 * a.scale) {
              kill(*prey);
              a.nextMeal = a.clock + 32;
              setAction(a, A::Feed);
              speed = 0;
              meal = &carrion.back();
              mealDist = preyDist;
              reach = approachOf(*meal, a, surfaces);
            } else if (a.inAction > .35) {
              setAction(a, A::Recover);
              a.nextMeal = a.clock + 2.5;
              speed = .65;
            }
          }
        }
      } else if (predator(a.species) && meal && a.clock < a.nextMeal &&
                 reach.gap < 3.) {
        setAction(a, A::Feed);
        speed = reach.gap < .2 ? 0 : std::min(1.2, reach.gap * 2.);
        steer = reach.point - a.base;
      } else {
        setAction(a, a.species == S::CragArachnid && std::fmod(a.clock, 16.) < 3
                         ? A::Ambush
                         : A::Roam);
        speed = a.action == A::Ambush          ? 0.
                : air                          ? 5.
                : marine                       ? 1.9
                : a.species == S::CragArachnid ? .64
                                               : .85;
      }
      if (a.action == A::Feed && meal && reach.gap < .9) {
        float bite = std::min(meal->kg, float(dt * .42));
        meal->kg -= bite;
        a.energy = std::min(1.f, a.energy + bite * .018f);
        if (a.species == S::SporeCrawler)
          climate.addNutrientPulse(radial.render(), bite * .001f);
      }
      if (speed > 0 && skeleton::magnitude(personal) > 1e-9)
        steer = skeleton::direction(steer, a.heading) +
                personal * (a.action == A::Chase || a.action == A::Strike
                                ? .6
                                : 1.75);
      if (air && surfaces.wind) {
        Axis wind = surfaces.wind(a.base);
        steer = steer + wind * .035;
        if (a.action != A::Descend && a.action != A::Feed)
          targetAltitude += inner(wind, radial) * 1.4;
      }
      bool climbing = a.species == S::CragArachnid && bool(surfaces.obstacle);
      // Proactive terrain, slope, waterline, and obstacle avoidance for land
      // walkers so herds curve smoothly around boulders, trunks, and ridges.
      if (!climbing && !air && !marine && speed > 0) {
        Axis baseDir = skeleton::tangent(steer, radial);
        Axis sideDir = wedge(radial, baseDir);
        Axis avoid{};
        double lookahead = std::clamp(1.8 + speed * .5, 2.0, 4.6);
        if (surfaces.obstacle) {
          for (double angle : {0., .56, -.56}) {
            Axis rayDir =
                normalized(baseDir * std::cos(angle) + sideDir * std::sin(angle));
            if (auto hit = surfaces.obstacle(a.base + radial * .45, rayDir,
                                             lookahead)) {
              double dist = skeleton::magnitude(hit->point - (a.base + radial * .45));
              double weight = std::clamp((lookahead - dist) / lookahead, 0., 1.);
              Axis push = skeleton::tangent(hit->normal, radial);
              // Break head-on symmetry consistently toward the clearer flank.
              if (std::abs(angle) < .05) {
                double leftClear =
                    surfaces.obstacle(a.base + radial * .45,
                                      normalized(baseDir * .6 + sideDir * .8),
                                      lookahead)
                        ? 0.
                        : 1.;
                double rightClear =
                    surfaces.obstacle(a.base + radial * .45,
                                      normalized(baseDir * .6 - sideDir * .8),
                                      lookahead)
                        ? 0.
                        : 1.;
                double flank = leftClear >= rightClear ? 1. : -1.;
                push = skeleton::direction(push + sideDir * (flank * 1.4),
                                           sideDir * flank);
              }
              avoid = avoid + push * (weight * (std::abs(angle) < .05 ? 2.4 : 1.3));
            }
          }
        }
        // Sample terrain grade & shoreline 2.4 m ahead and to either side.
        auto probeGrade = [&](Axis dir, double reachM) {
          Axis q = normalized(a.base + dir * reachM);
          double bed = surfaces.floor(q), sea = surfaces.water(q);
          double grade = (bed - floor) / reachM;
          return std::pair{grade, bed < sea - .10};
        };
        auto [frontGrade, frontWet] = probeGrade(baseDir, 2.4);
        if (frontWet || frontGrade > .40) {
          auto [leftGrade, leftWet] =
              probeGrade(normalized(baseDir * .78 + sideDir * .62), 2.4);
          auto [rightGrade, rightWet] =
              probeGrade(normalized(baseDir * .78 - sideDir * .62), 2.4);
          double leftCost = (leftWet ? 10. : 0.) + std::max(0., leftGrade);
          double rightCost = (rightWet ? 10. : 0.) + std::max(0., rightGrade);
          double flank = leftCost <= rightCost ? 1. : -1.;
          double urge = frontWet ? 2.8 : std::clamp((frontGrade - .40) * 4.5, .5, 2.5);
          avoid = avoid + sideDir * (flank * urge);
        }
        if (skeleton::magnitude(avoid) > 1e-6)
          steer = skeleton::direction(steer, a.heading) + avoid;
      }
      Axis normal = a.up, heading = skeleton::tangent(steer, normal);
      Axis next = a.base;
      if (climbing && speed > 0) {
        double lift = .25 * a.scale;
        Axis start = a.base + normal * lift;
        auto wall =
            surfaces.obstacle(start, heading, .44 * a.scale + speed * dt);
        if (wall && inner(wall->normal, heading) < -.25) {
          heading = skeleton::tangent(normal, wall->normal);
          normal = wall->normal;
          next = wall->point;
        }
      }
      double turnRate =
          (a.action == A::Chase || a.action == A::Strike || a.action == A::Flee)
              ? 8.5
              : 5.5;
      Axis turn =
          skeleton::direction(a.heading * (1 - std::min(1., dt * turnRate)) +
                                  heading * std::min(1., dt * turnRate),
                              heading);
      if (climbing && inner(normal, a.up) < .85)
        turn = heading;
      turn = skeleton::tangent(turn, normal);
      if (speed == 0 && a.action != A::Ambush)
        turn = a.heading;
      next = next + turn * (speed * dt);
      Axis n = normalized(next);
      if (!macro.habitatAt(a.species, n)) {
        next = a.base;
        n = radial;
        turn = turn * (-1);
      }
      if (marine || air) {
        double bed = surfaces.floor(n), sea = surfaces.water(n);
        double margin = skeleton::rigFor(a.species).bodyHeight * a.scale + .25;
        if (marine && sea - bed < 2 * margin) {
          n = radial;
          turn = turn * (-1);
          bed = floor;
          sea = water;
        }
        double vertical = marine ? std::max(.32, speed * .28) : 3.;
        double alt = above + std::clamp(targetAltitude - above, -vertical * dt,
                                        vertical * dt);
        if (marine)
          alt = std::clamp(alt, std::min(bed + margin, sea - margin),
                           sea - margin);
        else
          alt = std::max(alt, bed + .2);
        next = n * (radius + alt);
        normal = n;
      } else {
        Hit hit = foothold(next, normal, surfaces, climbing, false);
        if (climbing && inner(normal, radial) < .85 &&
            inner(hit.normal, normal) < .3) {
          // The toes just cleared a convex lip. Reach around it from above.
          auto lip = surfaces.obstacle(next - normal * .34 + turn * .60,
                                       turn * (-1), 1.05);
          if (lip) {
            hit = *lip;
            turn = skeleton::tangent(normal * (-1), hit.normal);
          } else if (skeleton::magnitude(hit.point - next) > .28) {
            hit = {a.base, a.up};
            turn = a.heading * (-1);
          }
        }
        // Keep the snout, not just the hips, out of trunks and boulders.
        double nose = std::max(
            .6, .5 * skeleton::rigFor(a.species).bodyLength * a.scale +
                    speed * dt);
        auto blocked = [&](Axis dir) {
          return surfaces.obstacle &&
                 bool(surfaces.obstacle(a.base + radial * .4, dir, nose));
        };
        if (!climbing && speed > 0 &&
            (skeleton::magnitude(hit.point) - radius - floor >
                 speed * dt * .9 + .08 ||
             skeleton::magnitude(hit.point) - radius < water - .15 ||
             blocked(turn))) {
          turn = skeleton::tangent(wedge(radial, turn), radial);
          hit = foothold(a.base + turn * speed * dt, radial, surfaces, false);
          if (blocked(turn)) {
            // Cornered: hold still this tick and face back out.
            hit = foothold(a.base, radial, surfaces, false);
            turn = skeleton::tangent(wedge(radial, turn), radial);
          }
        }
        next = hit.point;
        normal = hit.normal;
        if (!climbing) {
          Axis ahead = skeleton::tangent(turn, n), side = wedge(n, ahead);
          double rise = surfaces.floor(normalized(next + ahead * .4)) -
                        surfaces.floor(normalized(next - ahead * .4));
          double crossRise = surfaces.floor(normalized(next + side * .4)) -
                             surfaces.floor(normalized(next - side * .4));
          normal =
              normalized(n - ahead * (rise / .8) - side * (crossRise / .8));
        }
      }
      if (habitat == Habitat::Land && grazer(a.species)) {
        a.wornMetres += skeleton::magnitude(next - a.base);
        if (a.wornMetres >= 8.) {
          climate.trample(macro.cellOf(n),
                          float(.00006 * a.count * a.wornMetres));
          a.wornMetres = 0;
        }
      }
      a.velocity = (next - a.base) * (1. / dt);
      a.base = next;
      a.bank = float(std::clamp(inner(wedge(a.heading, turn), radial) / dt * .6,
                                -.75, .75));
      if (air || marine) {
        double pitch =
            std::clamp(inner(a.velocity, normal) / std::max(.1, speed),
                       marine ? -.28 : -.65, marine ? .28 : .65);
        a.heading = skeleton::direction(turn + normal * pitch, turn);
      } else
        a.heading = skeleton::tangent(turn, normal);
      a.up = normal;
      float down =
          (a.action == A::Graze || a.action == A::Drink ||
           a.action == A::Feed || a.action == A::Shelter)
              ? 1.f
          : a.action == A::Ambush  ? .72f
          : a.action == A::Stalk   ? .48f
          : a.action == A::Recover ? .18f
                                   : 0.f;
      a.lowerHead += (down - a.lowerHead) * float(std::min(1., dt * 4.));
      a.energy =
          std::max(0.f, a.energy - float(dt * (.000003 + speed * .000001)));
      a.hydration = std::max(0.f, a.hydration - float(dt * .000002));
    }
    for (auto &a : animals) {
      if (!a.count)
        continue;
      a.phase += skeleton::magnitude(a.velocity) * dt /
                 std::max(.27, double(skeleton::rigFor(a.species).bodyHeight *
                                      a.scale) *
                                   .9);
      pose(a, surfaces);
    }
    // Separate the bodies as posed this tick, so a long tail swinging
    // through a turn counts. Re-pose only the animals that were moved.
    for (size_t i : separate(dt, surfaces))
      pose(animals[i], surfaces);
    for (auto &site : carrion) {
      float decayed = site.kg * float(-std::expm1(-dt / 18000.));
      site.kg -= decayed;
      if (decayed > 0)
        climate.addNutrientPulse(site.pos.render(), decayed * .001f);
    }
  }

public:
  static constexpr int capacity = 224, cohortCap = 24;
  // Horizontal clearance a body needs, including splayed legs, wings or fins.
  static double personalRadius(S s, float scale) {
    const auto &r = skeleton::rigFor(s);
    double reach = r.width * .9;
    auto habitat = traits(s).habitat;
    if (s == S::CragArachnid)
      reach = (r.width * .74 + 1.2 * r.bodyLength) * .62;
    else if (s == S::DuneShell || s == S::SporeCrawler)
      reach = (r.width * .74 + .52 * r.bodyLength) * .75;
    else if (habitat == Habitat::Air)
      reach = std::max(reach, .5 * 1.92 * r.bodyLength);
    else if (habitat == Habitat::Marine)
      reach = std::max(reach, .55 * .5 * r.bodyLength);
    else if (r.legs)
      reach = r.width * 1.1;
    return reach * scale;
  }
  // Capsules for torso, neck, tail and any wings or fins. A body whose feet are down is
  // compared by footprint in the tangent plane, so legs and bellies cannot
  // interleave; swimmers and flyers aloft use their 3D capsules.
  struct BodyShape {
    std::array<std::array<Axis, 2>, 5> segment{};
    std::array<double, 5> reach{};
    int segments = 0;
    Axis center{};
    double bound = 0;
    bool grounded = true;
  };
  static BodyShape bodyShape(const Animal &a, const FaunaSurfaces &surfaces) {
    BodyShape b;
    const auto &rig = skeleton::rigFor(a.species);
    const auto &j = a.pose.joints;
    using J = skeleton::JointId;
    // Joints from the last pose, carried along by any move since then.
    Axis shift = a.base - a.pose.origin;
    auto at = [&](J id) { return j[int(id)].point + shift; };
    b.segment[0] = {at(J::Pelvis), at(J::Chest)};
    b.reach[0] = personalRadius(a.species, a.scale);
    b.segment[1] = {at(J::Chest), at(J::Head)};
    b.reach[1] = rig.width * .6 * a.scale;
    b.segments = 2;
    if (rig.parent[int(J::TailTip)] != -2) {
      b.segment[b.segments] = {at(J::Pelvis), at(J::TailTip)};
      b.reach[b.segments++] = rig.width * .35 * a.scale;
    }
    auto habitat = traits(a.species).habitat;
    if (habitat == Habitat::Air || habitat == Habitat::Marine) {
      // A slender torso, with each wing or fin as its own spar.
      b.reach[0] = rig.width * .9 * a.scale;
      for (auto [root, tip] : {std::pair{J::LeftShoulder, J::LeftTip},
                               std::pair{J::RightShoulder, J::RightTip}}) {
        b.segment[b.segments] = {at(root), at(tip)};
        b.reach[b.segments++] = rig.width * .2 * a.scale;
      }
    }
    b.center = a.base;
    for (int s = 0; s < b.segments; ++s)
      for (Axis p : b.segment[s])
        b.bound = std::max(b.bound, skeleton::magnitude(p - a.base) + b.reach[s]);
    b.grounded = habitat == Habitat::Land || habitat == Habitat::Litter ||
                 (habitat == Habitat::Air &&
                  skeleton::magnitude(a.base) - radius -
                          surfaces.floor(normalized(a.base)) <
                      3.);
    return b;
  }
  static BodyShape remainsShape(const KillSite &r) {
    auto f = remainsFrame(r);
    BodyShape b;
    b.segment[0] = {f.tail(), f.skull()};
    b.reach[0] = f.girth();
    b.segments = 1;
    b.center = f.base;
    b.bound = .7 * f.length + f.girth();
    return b;
  }
private:
  std::vector<BodyShape> shapes; // last tick's bodies, for feeding places

public:
  // Depth of the deepest capsule overlap, and the direction that moves the
  // first body out of the second (along the ground when both stand on it).
  static double overlap(const BodyShape &a, const BodyShape &b,
                        Axis *away = nullptr) {
    using skeleton::magnitude;
    if (magnitude(a.center - b.center) > a.bound + b.bound)
      return 0;
    bool planar = a.grounded && b.grounded;
    Axis up = normalized(a.center + b.center);
    auto flat = [&](Axis p) {
      return planar ? p - up * inner(p - a.center, up) : p;
    };
    double deepest = 0;
    Axis dir{};
    for (int s = 0; s < a.segments; ++s)
      for (int t = 0; t < b.segments; ++t) {
        auto [p, q] = nearestBetween(flat(a.segment[s][0]), flat(a.segment[s][1]),
                                     flat(b.segment[t][0]), flat(b.segment[t][1]));
        double depth = a.reach[s] + b.reach[t] - magnitude(p - q);
        if (depth > deepest) {
          deepest = depth;
          dir = p - q;
        }
      }
    if (away && deepest > 0) {
      if (planar)
        dir = dir - up * inner(dir, up);
      if (magnitude(dir) < 1e-4) {
        Axis between = a.center - b.center;
        dir = planar ? between - up * inner(between, up) : between;
      }
      *away = dir;
    }
    return deepest;
  }

  MicroHydrator(MacroFaunaSim &sim, ClimateFloraGrid &grid)
      : macro(sim), climate(grid) {}
  MicroHydrator(const MicroHydrator &) = delete;
  // A destructor must not throw. Shutdown abandons any claim it cannot return.
  ~MicroHydrator() {
    try {
      flush();
    } catch (...) {
    }
  }
  FaunaAudioCue audioCue(Axis eye, Axis right, double time, bool submerged,
                         double heightAboveGround) const {
    using Cue = FaunaAudioCue;
    Cue cue;
    Axis dir = normalized(eye);
    auto state = climate.sample(dir.render());
    const auto &cell = climate.geographyCells()[macro.cellOf(dir)];
    float daylight = dot(dir.render(), sunDirection(time));
    float warm = geology::ease(4.f, 23.f, state.climate.tempC);
    float habitat = state.climate.soilMoisture * (1.f - cell.baseDry) *
                    (1.f - climate.charScar(dir.render())) * cell.landFraction;
    float chorus =
        submerged || heightAboveGround < -1.
            ? 0.f
            : warm * habitat *
                  (.38f + .62f * (1.f - geology::ease(-.25f, .65f, daylight))) *
                  float(std::exp(-std::max(0., heightAboveGround) / 65.));
    cue.add(Cue::Chorus, chorus, 0);
    for (const auto &a : animals) {
      if (!a.count)
        continue;
      Axis offset = a.base - eye;
      double distance = skeleton::magnitude(offset);
      float reach = a.species == S::PelagicLeviathan ? 600.f : 160.f;
      if (distance >= reach)
        continue;
      float pan = float(inner(offset, right) / std::max(.01, distance));
      float speed = float(skeleton::magnitude(a.velocity));
      if (submerged) {
        if (a.species == S::PelagicLeviathan)
          cue.add(Cue::Leviathan, 1.f, pan, float(distance), reach);
        continue;
      }
      if (traits(a.species).habitat == Habitat::Land && grazer(a.species) &&
          speed > .18f) {
        cue.add(Cue::Steps, std::min(1.f, speed * .45f), pan, float(distance));
        cue.strideRate = std::max(cue.strideRate, std::min(1.f, speed * .18f));
      }
      if (a.species == S::SedgeStrider)
        cue.add(Cue::Strider, a.action == A::Flee ? .85f : .34f, pan, float(distance));
      if (a.species == S::ThornHound &&
          (a.action == A::Chase || a.action == A::Strike))
        cue.add(Cue::Hound, 1.f, pan, float(distance));
      if (a.species == S::CragArachnid && a.action != A::Ambush)
        cue.add(Cue::Chitin, 1.f, pan, float(distance));
      if ((a.species == S::StormRaptor || a.species == S::CarrionKite) &&
          a.action != A::Feed && a.action != A::Descend)
        cue.add(Cue::Raptor, 1.f, pan, float(distance));
    }
    return cue;
  }
  const auto &active() const { return animals; }
  const auto &carcasses() const { return carrion; }
  // Deepest interpenetration between any two live bodies or a body and the
  // bones of a carcass, in metres.
  double worstOverlap(const FaunaSurfaces &surfaces) const {
    double worst = 0;
    for (size_t i = 0; i < animals.size(); ++i) {
      if (!animals[i].count)
        continue;
      auto body = bodyShape(animals[i], surfaces);
      for (size_t k = i + 1; k < animals.size(); ++k)
        if (animals[k].count) {
          double d = overlap(body, bodyShape(animals[k], surfaces));
          worst = std::max(worst, d);
        }
      for (const auto &r : carrion)
        worst = std::max(worst, overlap(body, remainsShape(r)));
    }
    return worst;
  }
  void flush() {
    resetEpoch();
    while (!claims.empty())
      release(claims.size() - 1);
    for (auto &r : carrion)
      macro.depositCarcassAt(r);
    carrion.clear();
    carry = 0;
  }
  void update(Axis eye, Axis forward, Axis observerVel, double dt,
              const FaunaSurfaces &surfaces) {
    resetEpoch();
    for (size_t i = claims.size(); i-- > 0;) {
      auto h = summarize(claims[i]);
      double alt = habitatAltitude(h.species, h.pos, surfaces, .5);
      if (!h.size() || skeleton::magnitude(h.pos * (radius + alt) - eye) > 2200)
        release(i);
      else
        macro.updateHydratedPosition(h);
    }
    for (auto it = carrion.begin(); it != carrion.end();) {
      if (it->kg < .001f ||
          skeleton::magnitude(it->pos * (radius + it->altitude) - eye) > 2200) {
        macro.depositCarcassAt(*it);
        it = carrion.erase(it);
      } else
        ++it;
    }
    for (auto &r : macro.takeRemains(eye, 1500))
      carrion.push_back(r);
    struct Candidate {
      double score;
      uint32_t id;
    };
    std::vector<Candidate> candidates;
    for (auto id : macro.queryCohortsWithin(normalized(eye), 1500)) {
      const auto &h = macro.cohorts()[id % MacroFaunaSim::capacity];
      if (h.hydrated)
        continue;
      double floor = surfaces.floor(h.pos), water = surfaces.water(h.pos);
      auto habitat = traits(h.species).habitat;
      if ((habitat == Habitat::Marine && water - floor < 1.) ||
          ((habitat == Habitat::Land || habitat == Habitat::Litter) &&
           floor < water - .15))
        continue;
      Axis delta =
          h.pos * (radius + habitatAltitude(h.species, h.pos, surfaces, .5)) -
          eye;
      double dist = skeleton::magnitude(delta);
      if (dist <= 1500)
        candidates.push_back(
            {dist * (inner(delta, forward) < 0 ? 1.3 : 1.), id});
    }
    std::sort(candidates.begin(), candidates.end(), [](auto &a, auto &b) {
      return a.score == b.score ? a.id < b.id : a.score < b.score;
    });
    for (auto c : candidates) {
      int free = capacity - int(animals.size());
      if (free < 2) {
        size_t far = claims.size();
        double worst =
            c.score + 150.; // preserve hysteresis across small camera turns
        for (size_t i = 0; i < claims.size(); ++i) {
          const auto &h =
              macro.cohorts()[claims[i].id % MacroFaunaSim::capacity];
          Axis delta = h.pos * (radius + habitatAltitude(h.species, h.pos,
                                                         surfaces, .5)) -
                       eye;
          double score = skeleton::magnitude(delta) *
                         (inner(delta, forward) < 0 ? 1.3 : 1.);
          if (score > worst) {
            worst = score;
            far = i;
          }
        }
        if (far == claims.size())
          break;
        release(far);
        free = capacity - int(animals.size());
        if (free < 2)
          continue;
      }
      if (auto h = macro.beginHydration(c.id)) {
        claims.push_back(*h);
        hydrate(*h, std::min(free, cohortCap), surfaces);
      }
    }
    constexpr double step = 1. / 30;
    carry += std::clamp(dt, 0., .25);
    while (carry + 1e-10 >= step) {
      tick(step, eye, observerVel, surfaces);
      carry -= step;
    }
    animals.erase(std::remove_if(animals.begin(), animals.end(),
                                 [](auto &a) { return !a.count; }),
                  animals.end());
  }
};
} // namespace planet
