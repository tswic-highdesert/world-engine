#pragma once
#include "flight_shader.hpp"

namespace cliff_flight {
// Loose seed down sheds from the banks and collects in the rising air.
// Advection uses the same wind samples as the two flight membranes.
// The same buffer carries what the animal itself disturbs: chips thrown by
// its paws, mist drawn off the wing tips under load, and spray skimmed off
// the water. Every slot keeps its place, so the vertex count never changes.
class SeedDown {
  struct Seed {
    V3 position;
    float age = 0, life = 0, phase = 0;
    unsigned cycle = 0;
  };
  std::array<Seed, 192> seeds{};
  // Bark splinters and duff (kind 76) or pale dust and spray (kind 77).
  struct Splinter {
    V3 position{}, velocity{};
    float age = 1, life = .68f, size = 0, spin = 0, kind = 76;
  };
  std::array<Splinter, 32> chips{};
  std::array<Splinter, 24> droplets{};
  // Tip vortex mist, about a metre of it. Node 0 rides the wing tip; the rest
  // stay where they were shed and drift with the air.
  struct Wisp {
    V3 position{};
    float strength = 0;
  };
  static constexpr int wisps = 16;
  static constexpr float mistWidth = .008f, mistSpacing = .065f;
  std::array<std::array<Wisp, wisps>, 2> ribbons{};
  Contact previous = Contact::Shelf;
  uint32_t seenPawEvents = 0, draws = 0;
  unsigned nextChip = 0, nextDroplet = 0;
  float mist = 0, sprayDue = 0;
  V3 eye{};

  float chance() { return outcrop_terrain::random01(++draws * 2654435761u); }
  // Debris leaves a surface along its normal, fanned across it.
  void fling(V3 point, V3 normal, V3 carry, float force, float kind) {
    normal = safeUnit(normal);
    V3 across = safeUnit(
        cross(normal, std::abs(normal.y) > .9f ? V3{1, 0, 0} : V3{0, 1, 0}),
        {1, 0, 0});
    V3 along = cross(across, normal);
    auto &chip = chips[nextChip++ % chips.size()];
    float turn = 2 * pi * chance(), spread = chance();
    V3 fan = across * std::cos(turn) + along * std::sin(turn);
    chip.position = point + normal * .006f + fan * (.018f * spread);
    chip.velocity = normal * ((.35f + 1.5f * chance()) * force) +
                    fan * ((.25f + .95f * spread) * force) + carry +
                    V3{0, .35f * force, 0};
    chip.age = 0;
    chip.life = .42f + .30f * chance();
    chip.spin = (chance() - .5f) * 26.f;
    chip.size = (.006f + .013f * chance()) * (.65f + .35f * force);
    chip.kind = kind;
  }
  static bool sheds(SurfaceKind surface) {
    return surface == SurfaceKind::Bark || surface == SurfaceKind::Ground ||
           surface == SurfaceKind::Shelf;
  }
  // Wood throws splinters. Ground throws duff with a little pale dust.
  float debris(SurfaceKind surface) {
    return surface == SurfaceKind::Ground && chance() < .35f ? 77.f : 76.f;
  }
  void scatter(const RunnerState &s, bool pushing) {
    auto surface = sheds(s.surfaceKind) ? s.surfaceKind : SurfaceKind::Bark;
    V3 back = s.frame.forward * -1.f;
    for (int i = 0; i < 10; ++i) {
      // Hind feet drive the launch; forepaws take the catch.
      const auto &limb = s.limbs[(pushing ? 2 : 0) + i % 2];
      V3 point = length(limb.worldGrip - s.pos) < .6f
                     ? limb.worldGrip
                     : s.pos - s.frame.up * .15f +
                           s.frame.forward * (pushing ? -.17f : .13f);
      V3 normal = length(limb.gripNormal) > .5f ? limb.gripNormal : s.frame.up;
      fling(point, pushing ? safeUnit(normal + back * .8f) : normal,
            pushing ? back * .5f : V3{}, pushing ? 1.15f : .9f,
            debris(surface));
    }
  }
  void release(Seed &s, unsigned i) {
    unsigned key = 1979 + i * 691 + s.cycle++ * 7817;
    auto r = [&](unsigned j) { return outcrop_terrain::random01(key + j); };
    bool shore = i % 3 == 0;
    auto c = perch(shore ? 0 : 1).center;
    s.position =
        c + V3{-5.2f - 3.f * r(1), -1.f + 4.f * r(2), 13.f * (r(3) - .5f)};
    if (shore)
      s.position.z += 4.f;
    if (i >= 96) {
      // Small drifting pockets along the crossing give the glide near-field
      // parallax.
      float fraction = r(6);
      s.position = perch(0).center + V3{(r(7) - .5f) * 13.f - 4.f,
                                        (r(8) - .5f) * 5.f - 15.f * fraction,
                                        -60.f * fraction};
    }
    s.life = 3.7f + 3.f * r(4);
    s.age = 0;
    s.phase = r(5) * 2 * pi;
  }

public:
  SeedDown() {
    for (unsigned i = 0; i < seeds.size(); ++i) {
      auto &s = seeds[i];
      release(s, i);
      float age = s.life * outcrop_terrain::random01(i + 347);
      // Stagger an established plume at the initial camera position.
      for (float t = -age; t < 0; t += .12f)
        s.position =
            s.position + (windAt(s.position, t, 1) - V3{0, .15f, 0}) * .12f;
      s.age = age;
    }
  }
  void step(float t, float wind, const RunnerState &runner) {
    eye = runner.eye;
    bool flying = runner.contact == Contact::Air;
    if (flying && previous != Contact::Air)
      scatter(runner, true);
    else if (previous == Contact::Air && !flying && runner.lastCatch > 0)
      scatter(runner, false);
    previous = runner.contact;
    // Every paw strike since the last step throws debris where it landed.
    if (runner.pawEventCount < seenPawEvents)
      seenPawEvents = runner.pawEventCount;
    const uint32_t kept = RunnerState::maxEvents;
    if (runner.pawEventCount - seenPawEvents > kept)
      seenPawEvents = runner.pawEventCount - kept;
    while (seenPawEvents < runner.pawEventCount) {
      const auto &ev = runner.pawEvents[seenPawEvents++ % kept];
      if (ev.impulse <= .25f || !sheds(ev.surface))
        continue;
      V3 carry = ev.isRelease ? safeUnit(runner.velocity, {}) * -.7f : V3{};
      for (int i = 0, n = 2 + int(4 * ev.impulse); i < n; ++i)
        fling(ev.worldPos, ev.worldNormal, carry, .45f + .75f * ev.impulse,
              debris(ev.surface));
    }
    for (auto &chip : chips) {
      if (chip.age >= chip.life)
        continue;
      chip.age += dt;
      chip.velocity.y -= 6.5f * dt;
      chip.velocity = chip.velocity * (1 - (chip.kind == 77 ? 3.5f : .6f) * dt);
      chip.position = chip.position + chip.velocity * dt;
    }

    // Wing tips shed mist while the wings carry load, bank hard or brake.
    float target =
        flying ? std::clamp((runner.load - .95f) * .55f + runner.braking * .6f +
                                std::abs(runner.bank) * runner.speed * .025f,
                            0.f, 1.f) *
                     ease((runner.spread - .5f) / .4f)
               : 0.f;
    mist += (target - mist) * (1 - std::exp(-dt * 14.f));
    // Gentle turns leave the air clear. Hard ones draw the full ribbon.
    float drawn = ease((mist - .10f) / .45f);
    // Tips come from the flight step. Before it has run once they are still
    // at the origin, and the pose itself supplies them.
    bool known = dot(runner.wingTipL, runner.wingTipL) +
                     dot(runner.wingTipR, runner.wingTipR) >
                 0;
    std::array<V3, 2> tips{known ? runner.wingTipL : wingTipWorld(runner, -1),
                           known ? runner.wingTipR : wingTipWorld(runner, 1)};
    for (int side = 0; side < 2; ++side) {
      auto &ribbon = ribbons[side];
      V3 tip = tips[side];
      // A reset or a first step leaves no streak across the scene.
      if (length(tip - ribbon[0].position) > 1.5f)
        for (auto &wisp : ribbon)
          wisp = {tip, 0};
      // Wisps are shed at even spacing along the path, so the ribbon keeps
      // its length at any airspeed.
      for (int shed = 0; shed < 6; ++shed) {
        V3 gap = tip - ribbon[1].position;
        if (length(gap) <= mistSpacing)
          break;
        for (int i = wisps - 1; i > 1; --i)
          ribbon[i] = ribbon[i - 1];
        // Each wisp keeps its own density and some are nearly clear, so the
        // ribbon reads as torn mist instead of a drawn line.
        ribbon[1] = {ribbon[1].position + unit(gap) * mistSpacing,
                     drawn * (chance() < .3f ? .2f : .6f + .4f * chance())};
      }
      // Shed mist drifts, sinks and thins, so none is left hanging after a
      // landing.
      for (int i = 1; i < wisps; ++i) {
        ribbon[i].position =
            ribbon[i].position +
            (windAt(ribbon[i].position, t, wind) * .35f - V3{0, .12f, 0}) * dt;
        ribbon[i].strength *= 1 - 4.5f * dt;
      }
      ribbon[0] = {tip, drawn};
    }

    // Skimming the water throws spray from under the body and the low tip.
    sprayDue +=
        runner.skimSpray > .05f ? 70.f * runner.skimSpray * dt : -sprayDue;
    for (; sprayDue >= 1; sprayDue -= 1) {
      float pick = chance();
      V3 source = pick < .5f ? runner.pos : tips[pick < .75f ? 0 : 1];
      float surface = runner.pos.y - sea < 1.5f ? sea : runner.pos.y - .2f;
      if (source.y - surface > .45f)
        source = runner.pos;
      auto &drop = droplets[nextDroplet++ % droplets.size()];
      float lift = .5f + .5f * runner.skimSpray;
      drop.position = {source.x + (chance() - .5f) * .12f, surface + .01f,
                       source.z + (chance() - .5f) * .12f};
      drop.velocity = runner.velocity * (.25f + .30f * chance()) +
                      runner.frame.right * ((chance() - .5f) * 2.6f * lift) +
                      V3{0, (1.1f + 1.9f * chance()) * lift, 0};
      drop.age = 0;
      drop.life = .35f + .40f * chance();
      drop.spin = (chance() - .5f) * 30.f;
      drop.size = .012f + .022f * chance();
      drop.kind = 77;
    }
    for (auto &drop : droplets) {
      if (drop.age >= drop.life)
        continue;
      drop.age += dt;
      drop.velocity.y -= planet::world.gravity * dt;
      drop.velocity = drop.velocity * (1 - 1.2f * dt);
      drop.position = drop.position + drop.velocity * dt;
    }

    for (unsigned i = 0; i < seeds.size(); ++i) {
      auto &s = seeds[i];
      s.age += dt;
      if (s.age > s.life)
        release(s, i);
      auto drift = windAt(s.position, t, wind) - V3{0, .15f, 0};
      auto delta = s.position - runner.pos;
      float influence = std::max(0.f, 1.f - dot(delta, delta) / 3.f);
      drift = drift + (delta - V3{0, 1, 0}) * (influence * runner.stroke * 4.f);
      s.position = s.position + drift * dt;
    }
  }

  static constexpr size_t vertexCount =
      std::tuple_size_v<decltype(seeds)> * 6 +
      (std::tuple_size_v<decltype(chips)> +
       std::tuple_size_v<decltype(droplets)>)*3 +
      std::tuple_size_v<decltype(ribbons)> * (wisps - 1) * 6;
  std::array<Vertex, vertexCount> vertices(float t) const {
    std::array<Vertex, vertexCount> result;
    size_t index = 0;
    for (auto &s : seeds) {
      float a = s.phase + 1.5f * t;
      float size = .024f * ease(s.age / .4f) * ease((s.life - s.age) / .5f);
      V3 along = {size * std::cos(a), size * .62f, size * std::sin(a)};
      V3 wide = {-along.z * .42f, size * .17f, along.x * .42f};
      for (V3 offset :
           {along, wide, along * -.8f, along * -.8f, wide * -1.f, along})
        result[index++] = {s.position + offset, {0, 1, 0}, 0, 0, 77};
    }
    auto shards = [&](const Splinter &chip) {
      float size = chip.size * ease((chip.life - chip.age) / .13f);
      float angle = chip.spin * chip.age;
      V3 blade{size * std::cos(angle), size * .44f, size * std::sin(angle)};
      V3 edge{-blade.z * .45f, size * .35f, blade.x * .45f};
      // Pale dust and spray are lit from above like the seed down.
      auto normal = chip.kind == 77 ? V3{0, 1, 0} : unit(cross(edge, blade));
      for (V3 offset : {blade, edge, blade * -.8f - edge})
        result[index++] = {chip.position + offset, normal, 0, 0, chip.kind};
    };
    for (const auto &chip : chips)
      shards(chip);
    for (const auto &drop : droplets)
      shards(drop);
    for (const auto &ribbon : ribbons) {
      // A ribbon swells just behind the tip and tapers to nothing. It turns
      // its face to the camera, thins out beside the lens and closes to zero
      // width in calm air.
      std::array<V3, wisps> left, right;
      for (int i = 0; i < wisps; ++i) {
        V3 p = ribbon[i].position;
        V3 run = ribbon[std::max(i - 1, 0)].position -
                 ribbon[std::min(i + 1, wisps - 1)].position;
        float along = i / float(wisps - 1);
        float width = mistWidth * ribbon[i].strength * ease(along / .14f) *
                      std::pow(1 - along, .7f) *
                      ease((length(eye - p) - .35f) / .9f);
        V3 half = safeUnit(cross(run, eye - p), {}) * width;
        left[i] = p - half;
        right[i] = p + half;
      }
      for (int i = 0; i + 1 < wisps; ++i)
        for (V3 corner : {left[i], right[i], right[i + 1], left[i],
                          right[i + 1], left[i + 1]})
          result[index++] = {corner, {0, 1, 0}, 0, 0, 77};
    }
    return result;
  }
};
} // namespace cliff_flight
