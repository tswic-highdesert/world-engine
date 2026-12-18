#ifndef WORLD_DATA_DIR
#define WORLD_DATA_DIR (std::filesystem::path(__FILE__).parent_path().parent_path() / "third_party")
#endif
#include "planet_runner.hpp"
#include "runner_night_vision.hpp"
#include <iostream>
#include <stdexcept>

using namespace planet;
using cliff_flight::Contact;
using cliff_flight::Input;

namespace {
void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
double size(Axis a) { return std::sqrt(inner(a, a)); }
bool finite(Axis a) {
  return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z);
}

// Featureless ground at one altitude, optionally under a level sea.
RunnerWorld plain(double ground, double sea = -1e9) {
  RunnerWorld world;
  world.column = [=](Axis, double) {
    GroundColumn c;
    c.solid = ground;
    c.water = sea;
    return c;
  };
  world.breeze = 0;
  return world;
}

// The chart is true to a part in a million, and moving the anchor carries
// the axes without turning them: round a whole great circle, over both
// poles, the frame comes back as it left.
void charts() {
  for (Axis start : {Axis{0, 1, 0}, Axis{0, 0, 1}, Axis{1, 0, 0},
                     normalized({-.4, .56, -.72})})
    for (Axis heading : {Axis{.3, .2, .9}, Axis{.81, .21, -.55}}) {
      RunnerAnchor a = RunnerAnchor::at(start, heading, 0);
      require(std::abs(inner(a.east, a.north)) < 1e-12 &&
                  std::abs(inner(a.east, a.radial)) < 1e-12 &&
                  size(wedge(a.east, a.north) - a.radial) < 1e-12,
              "Anchor axes are not a right-handed frame");
      for (double x : {-1900., -3.5, 0., 840., 1500.})
        for (double z : {-1700., 0., .25, 1999.}) {
          double bx, bz;
          a.locate(a.direction(x, z), bx, bz);
          require(std::abs(bx - x) < 1e-6 && std::abs(bz - z) < 1e-6,
                  "Chart does not invert");
          Axis e, up, n;
          a.frame(x, z, e, up, n);
          require(size(up - a.direction(x, z)) < 1e-12 &&
                      std::abs(inner(e, up)) < 1e-12 &&
                      std::abs(inner(e, n)) < 1e-12 &&
                      size(wedge(e, n) - up) < 1e-12,
                  "Carried axes lost their frame");
          // A metre on the chart is a metre on the ground.
          for (auto [dx, dz] : {std::pair{1., 0.}, {0., 1.}}) {
            double metres = size(a.direction(x + dx, z + dz) -
                                 a.direction(x, z)) *
                            radius;
            require(std::abs(metres - 1) < 2e-5, "Chart stretches the ground");
          }
          RunnerAnchor moved = a;
          moved.move(x, z, 12);
          require(size(moved.radial - up) < 1e-12 &&
                      size(moved.east - e) < 1e-12 &&
                      size(moved.north - n) < 1e-12 && moved.base == 12,
                  "Moving the anchor turned its axes");
        }
      RunnerAnchor lap = a;
      const int moves = 2513;
      double stride = 2 * pi * radius / moves, antipode = 1;
      for (int i = 0; i < moves; ++i) {
        lap.move(.6 * stride, -.8 * stride, 0);
        antipode = std::min(antipode, inner(lap.radial, a.radial));
        require(std::abs(inner(lap.radial, lap.north)) < 1e-12,
                "Axes tilted on the way round");
      }
      require(antipode < -.999999, "Lap missed the antipode");
      require(inner(lap.radial, a.radial) > 1 - 1e-12 &&
                  inner(lap.north, a.north) > 1 - 1e-9 &&
                  inner(lap.east, a.east) > 1 - 1e-9,
              "A lap of the planet did not close");
    }
}

struct Watch {
  Axis position, velocity, heading, eye;
  explicit Watch(const PlanetRunner &r) {
    auto pose = r.pose();
    position = pose.origin;
    velocity = axis(pose.turn(r.state.velocity));
    heading = axis(pose.turn(r.state.forward()));
    eye = pose.point(r.state.eye, r.state.pos);
  }
};

// Half an hour of level flight: the anchor follows without a step in
// position, velocity, heading or camera, local coordinates stay small, and
// hands-off flight in still air is a great circle.
void longFlight(Axis start, Axis heading, double minutes) {
  RunnerWorld world = plain(200);
  PlanetRunner r;
  r.spawn(world, start, heading, 800);
  Watch first(r);
  Axis plane = normalized(wedge(first.position, first.heading));
  Watch last = first;
  // The pole this flight starts beside, if it starts beside one.
  Axis pole = std::abs(start.y) > .99999   ? Axis{0, 1, 0}
              : std::abs(start.z) > .99999 ? Axis{0, 0, 1}
                                           : Axis{0, 0, 0};
  double travelled = 0, offTrack = 0, nearest = 1e9;
  int ticks = int(minutes * 60 * 120);
  for (int i = 0; i < ticks; ++i) {
    Input in;
    in.beat = r.altitude() < 780;
    int anchors = r.anchors();
    r.step(in, 0);
    Watch now(r);
    require(finite(now.position) && finite(now.velocity) && finite(now.eye),
            "Flight left the numbers");
    require(std::abs(r.state.pos.x) < 2000 && std::abs(r.state.pos.z) < 2000 &&
                r.state.pos.y > 100 && r.state.pos.y < 2000,
            "Local coordinates grew");
    Axis moved = now.position - last.position;
    require(size(moved - last.velocity * double(cliff_flight::dt)) < 2e-3,
            "Position stepped");
    require(size(now.velocity - last.velocity) < .6,
            "Velocity stepped");
    require(size(now.heading - last.heading) < .02, "Heading stepped");
    require(size((now.eye - now.position) - (last.eye - last.position)) < .05,
            "Camera stepped");
    if (r.anchors() != anchors) {
      // On the tick the anchor moved, the step is no rougher than any other.
      require(size(moved - last.velocity * double(cliff_flight::dt)) < 2e-3 &&
                  size(now.velocity - last.velocity) < .2,
              "Re-anchoring jolted the animal");
    }
    travelled += size(moved);
    offTrack = std::max(offTrack,
                        std::abs(inner(now.position, plane)));
    nearest = std::min(nearest,
                       size(wedge(normalized(now.position), pole)) * radius);
    last = now;
  }
  require(r.anchors() >= int(travelled / 1600), "Anchor did not follow");
  require(travelled > minutes * 60 * 6, "Flight made no ground");
  require(offTrack < 2, "Level flight left its great circle");
  if (size(pole) > 0)
    require(nearest < 1 && inner(last.position, first.heading) > 500,
            "Flight did not pass over the pole");
}

// A forced move of the anchor in the middle of a gallop: pinned paws stay
// where they are on the planet and the stride carries on.
void groundRun() {
  RunnerWorld world = plain(50);
  PlanetRunner r;
  r.spawn(world, normalized({.5, -.3, .8}), {0, 1, 0}, 50);
  require(r.state.contact == Contact::Ground, "Animal did not start standing");
  for (int i = 0; i < 180; ++i)
    r.step({}, 0);
  for (const auto &limb : r.state.limbs)
    require(limb.planted &&
                std::abs(limb.worldGrip.y - (r.state.pos.y - .16f)) < .004f,
            "Standing paws are not on the ground");
  require(std::abs(r.altitude() - 50.16) < .02, "Standing height is wrong");

  std::array<Axis, 4> pin;
  std::array<bool, 4> held{};
  double drift = 0, speedBefore = 0;
  for (int i = 0; i < 1200; ++i) {
    Input in;
    in.pitch = 1;
    in.bank = i > 600 ? .4f : 0.f;
    bool moveNow = i == 500 || i == 777 || i == 1001;
    if (moveNow)
      speedBefore = r.state.groundSpeed;
    r.step(in, 0);
    if (moveNow) {
      Watch before(r);
      std::array<Axis, 4> grips;
      auto pose = r.pose();
      for (int l = 0; l < 4; ++l)
        grips[l] = pose.point(r.state.limbs[l].worldGrip, r.state.pos);
      int anchors = r.anchors();
      r.recentre();
      require(r.anchors() == anchors + 1 && std::abs(r.state.pos.x) < 1e-6f &&
                  std::abs(r.state.pos.z) < 1e-6f,
              "Recentre left the animal off its anchor");
      Watch after(r);
      pose = r.pose();
      require(size(after.position - before.position) < 1e-6 &&
                  size(after.velocity - before.velocity) < 1e-6 &&
                  size(after.heading - before.heading) < 1e-9 &&
                  size(after.eye - before.eye) < 1e-5,
              "Recentre moved the animal on the planet");
      for (int l = 0; l < 4; ++l)
        require(size(pose.point(r.state.limbs[l].worldGrip, r.state.pos) -
                     grips[l]) < 1e-5,
                "Recentre moved a paw");
    }
    auto pose = r.pose();
    for (int l = 0; l < 4; ++l) {
      const auto &limb = r.state.limbs[l];
      Axis p = pose.point(limb.worldGrip, r.state.pos);
      if (limb.planted && held[l])
        drift = std::max(drift, size(p - pin[l]));
      pin[l] = p;
      held[l] = limb.planted;
    }
    if (i == 505 || i == 782 || i == 1006)
      require(r.state.groundSpeed > speedBefore - .4f,
              "Recentre broke the stride");
  }
  require(drift < 3e-4, "Planted paws slid over the planet");
  require(r.state.contact == Contact::Ground && r.state.groundSpeed > 4.5f &&
              r.anchors() >= 3,
          "Gallop did not carry through re-anchoring");

  // Space coils and launches into powered flight.
  Input jump;
  jump.beat = true;
  int launched = -1;
  for (int i = 0; i < 240 && launched < 0; ++i) {
    r.step(jump, 0);
    if (r.state.contact == Contact::Air)
      launched = i;
  }
  require(launched >= 0 && launched < 40, "Space did not launch from the run");
  for (int i = 0; i < 360; ++i)
    r.step(jump, 0);
  require(r.state.contact == Contact::Air && r.altitude() > 52,
          "Wingbeats did not climb away");

  // Glide down, flare and land on four paws.
  int landed = -1;
  for (int i = 0; i < 120 * 60 && landed < 0; ++i) {
    Input in;
    in.flare = r.around.clearance < 1.6;
    r.step(in, 0);
    if (r.state.contact == Contact::Ground)
      landed = i;
  }
  require(landed > 0, "Glide never came down to land");
  for (int i = 0; i < 360; ++i)
    r.step({}, 0);
  int planted = 0;
  for (const auto &limb : r.state.limbs)
    planted += limb.planted;
  require(planted == 4 && std::abs(r.altitude() - 50.16) < .03 &&
              r.state.spread < .1f,
          "Landing did not settle on four paws with wings folded");
}

// Ground that tilts: the animal stands square to it.
void slope() {
  Axis place = normalized({.2, .6, -.77});
  Axis downhill = normalized(wedge(place, {0, 1, 0}));
  RunnerWorld world;
  world.breeze = 0;
  world.column = [=](Axis d, double) {
    GroundColumn c;
    c.solid = 300 - .32 * inner(d - place, downhill) * radius;
    return c;
  };
  PlanetRunner r;
  r.spawn(world, place, wedge(downhill, place), 0);
  for (int i = 0; i < 360; ++i)
    r.step({}, 0);
  auto pose = r.pose();
  Axis up = axis(pose.turn(r.state.frame.up));
  Axis normal = normalized(place + downhill * .32);
  require(r.state.contact == Contact::Ground && inner(up, normal) > .995,
          "Animal does not stand square to the slope");
  for (int i = 0; i < 480; ++i) {
    Input in;
    in.pitch = .6f;
    r.step(in, 0);
  }
  require(r.state.contact == Contact::Ground && r.state.groundSpeed > 1.5f,
          "Animal cannot walk across a slope");
}

// Skimming, splashdown, floating, paddling ashore, wading back in, and the
// power launch out of the water.
void water(double level) {
  RunnerWorld sea = plain(-40, level);
  PlanetRunner r;
  r.spawn(sea, normalized({-.3, -.2, .93}), {1, 0, 0}, level + 1.5, 11);
  require(r.state.contact == Contact::Air, "Animal did not start in flight");
  // Hold a skim a hand or two above the surface for fifteen seconds.
  float effect = 0, spray = 0;
  int motes = 0;
  double highest = 0;
  for (int i = 0; i < 1800; ++i) {
    Input in;
    double sink = std::clamp((.1 - r.around.clearance) * 2, -1.2, 1.2);
    in.pitch =
        float(std::clamp(.05 + (sink - r.state.velocity.y) * .35, -.5, .8));
    in.beat = r.state.speed < 10.5f;
    r.step(in, 0);
    if (i > 400) {
      effect = std::max(effect, r.state.groundEffect);
      spray = std::max(spray, r.state.skimSpray);
      highest = std::max(highest, r.around.clearance);
    }
  }
  require(highest < .8, "Skim did not hold its height");
  for (const auto &m : r.motes)
    motes += m.age < m.life && m.kind != PlanetRunner::Mote::Dust;
  require(r.state.contact == Contact::Air && effect > .5f && spray > .2f &&
              motes > 4,
          "Low pass over water gave no ground effect or spray");

  // Sit down on it.
  for (int i = 0; i < 1200 && r.state.contact == Contact::Air; ++i) {
    Input in;
    in.flare = true;
    r.step(in, 0);
  }
  require(r.state.contact == Contact::Water, "Flare over water did not splash down");
  for (int i = 0; i < 240; ++i)
    r.step({}, 0);
  require(std::abs(r.altitude() - level - .14) < .03 && size(axis(r.state.velocity)) < .2,
          "Animal does not float at rest");
  Input launch;
  launch.beat = true;
  r.step(launch, 0);
  require(r.state.contact == Contact::Air && r.state.velocity.y > 2,
          "Space on the water did not launch");

  // A beach: paddle in, walk out, walk back until afloat.
  Axis shore = normalized({.1, .9, .4});
  Axis inland = normalized(wedge(shore, {1, 0, 0}));
  RunnerWorld beach;
  beach.breeze = 0;
  beach.column = [=](Axis d, double) {
    GroundColumn c;
    c.solid = level + .08 * inner(d - shore, inland) * radius;
    c.water = level;
    return c;
  };
  PlanetRunner swimmer;
  swimmer.spawn(beach, normalized(shore - inland * (12. / radius)), inland, level);
  require(swimmer.state.contact == Contact::Water, "Animal did not start afloat");
  Input ahead;
  ahead.pitch = 1;
  int ashore = -1;
  for (int i = 0; i < 120 * 30 && ashore < 0; ++i) {
    swimmer.step(ahead, 0);
    require(swimmer.state.contact != Contact::Air, "Paddling took off");
    if (swimmer.state.contact == Contact::Ground)
      ashore = i;
  }
  require(ashore > 0, "Paddling did not reach the beach");
  for (int i = 0; i < 480; ++i)
    swimmer.step(ahead, 0);
  require(swimmer.state.contact == Contact::Ground && swimmer.altitude() > level + .3,
          "Animal did not walk out of the water");
  // Turn round and walk back in.
  Input back;
  back.bank = 1;
  for (int i = 0; i < 240; ++i)
    swimmer.step(back, 0);
  int afloat = -1;
  for (int i = 0; i < 120 * 40 && afloat < 0; ++i) {
    Input in;
    in.pitch = .5f;
    Axis facing = axis(swimmer.pose().turn(swimmer.state.forward()));
    in.bank = inner(facing, inland) > -.9 ? 1.f : 0.f;
    swimmer.step(in, 0);
    if (swimmer.state.contact == Contact::Water)
      afloat = i;
  }
  require(afloat > 0, "Walking into deep water did not float the animal");
}

// Air thins with height: faster trim, a faster dive, and a ceiling.
void thinAir() {
  require(std::abs(PlanetRunner::density(0) - 1) < 1e-6 &&
              std::abs(PlanetRunner::density(6800) - std::exp(-1.)) < 1e-6 &&
              PlanetRunner::density(3000) > PlanetRunner::density(5000) &&
              PlanetRunner::density(40000) == 0,
          "Density does not fall with a 6.8 km scale height");
  RunnerWorld world = plain(0);
  auto trim = [&](double altitude) {
    PlanetRunner r;
    r.spawn(world, {0, 0, 1}, {0, 1, 0}, altitude);
    for (int i = 0; i < 120 * 25; ++i)
      r.step({}, 0);
    return r.state.speed;
  };
  float low = trim(400), high = trim(5400);
  require(low > 6 && low < 11 && high > 1.2f * low,
          "Trim speed does not rise in thin air");

  auto dive = [&](double altitude, float &load) {
    PlanetRunner r;
    r.spawn(world, {0, 0, 1}, {0, 1, 0}, altitude);
    Input down;
    down.pitch = -1;
    float fastest = 0, sweep = 0;
    for (int i = 0; i < 120 * 30 && r.around.clearance > 250; ++i) {
      r.step(down, 0);
      fastest = std::max(fastest, r.state.speed);
      sweep = std::max(sweep, r.state.wingSweep);
    }
    require(sweep > .8f, "Dive did not tuck the wings");
    Input up;
    up.pitch = .75f;
    double lowest = r.altitude();
    load = 0;
    for (int i = 0; i < 360; ++i) {
      r.step(up, 0);
      load = std::max(load, r.state.load);
      lowest = std::min(lowest, r.altitude());
    }
    require(r.state.contact == Contact::Air && r.altitude() > lowest + 8,
            "Pull-out did not zoom");
    return fastest;
  };
  float load;
  float seaDive = dive(1500, load);
  require(seaDive > 33 && seaDive < 42 && load > 2,
          "Sea-level dive is not about 35 m/s with a loaded pull-out");
  float highDive = dive(4200, load);
  require(highDive > seaDive + 3 && highDive < 50,
          "High dive is not faster in thin air");
}

// Lift from the ground and the weather: a ridge in the wind, thermals over
// sunlit dry ground, and a storm.
void lift() {
  // A long scarp facing the wind.
  Axis place = normalized({.6, .5, .62});
  RunnerWorld scarp = plain(0);
  scarp.breeze = 6;
  scarp.wind = normalized(wedge(place, {0, 0, 1}));
  Axis wind = scarp.wind;
  auto rise = [=](Axis d) {
    return 250 * (1 + std::tanh(inner(d - place, wind) * radius / 220));
  };
  scarp.relief = rise;
  scarp.column = [=](Axis d, double) {
    GroundColumn c;
    c.solid = rise(d);
    return c;
  };
  PlanetRunner probe;
  probe.spawn(scarp, place, wedge(wind, place), 250 + 120);
  Axis flow;
  auto face = probe.airAt(place, 370, 120, 0, flow);
  require(face.ridge > 2 && size(flow) > 5,
          "Wind against a scarp gives no ridge lift");
  RunnerWorld lee = scarp;
  lee.wind = wind * -1.;
  PlanetRunner behind;
  behind.spawn(lee, place, wedge(wind, place), 370);
  require(behind.airAt(place, 370, 120, 0, flow).ridge < -1,
          "The lee of a scarp does not sink");
  // Ridge soaring: along the face with no wingbeat, for two minutes.
  PlanetRunner soarer;
  soarer.spawn(scarp, place, wedge(wind, place), 250 + 90);
  double lowest = 1e9, start = soarer.altitude();
  for (int i = 0; i < 120 * 120; ++i) {
    Input in;
    // Crab into the wind enough to hold station over the face.
    double across = inner(soarer.pose().up - place, wind) * radius;
    Axis facing = axis(soarer.pose().turn(soarer.state.forward()));
    double want = std::clamp(-across / 60., -.6, .6) - .75,
           have = inner(facing, wind);
    in.bank = float(std::clamp((have - want) * 2., -.7, .7));
    in.pitch = soarer.state.speed < 8 ? -.2f : 0.f;
    soarer.step(in, 0);
    lowest = std::min(lowest, soarer.altitude());
  }
  require(soarer.state.contact == Contact::Air && lowest > start - 40 &&
              soarer.altitude() > start - 15,
          "Ridge lift does not hold a glider up");

  // Thermals: under a high sun over dry ground there are cores stronger than
  // the animal's sink and sinking air between; at night and over the sea
  // there are none.
  double noon = 4000;
  Axis under = normalized(axis(sunDirection(noon)));
  RunnerWorld desert = plain(300);
  desert.province = [](Axis) { return geology::Sample{300, 0, 1, 0}; };
  PlanetRunner glider;
  glider.spawn(desert, under, {0, 0, 1}, 800);
  Axis east = normalized(wedge({0, 0, 1}, under)), north = wedge(under, east);
  float strongest = -9, weakest = 9, heating = 0;
  Axis core = under;
  for (int j = -30; j <= 30; ++j)
    for (int i = -30; i <= 30; ++i) {
      Axis d = normalized(under + east * (i * 50. / radius) +
                          north * (j * 50. / radius));
      auto a = glider.airAt(d, 800, 500, noon, flow);
      heating = a.heating;
      if (a.thermal > strongest) {
        strongest = a.thermal;
        core = d;
      }
      weakest = std::min(weakest, a.thermal);
    }
  require(heating > .9f && strongest > 2 && weakest < -.1f,
          "No thermals over sunlit dry ground");
  require(glider.airAt(core, 320, 20, noon, flow).thermal < .5f * strongest &&
              glider.airAt(core, 4500, 4200, noon, flow).thermal == 0,
          "Thermals do not grow off the ground and stop at their ceiling");
  auto night = glider.airAt(under * -1., 800, 500, noon, flow);
  require(night.heating == 0 && night.thermal == 0, "Thermals at night");
  RunnerWorld ocean = plain(-200, 0);
  ocean.province = [](Axis) { return geology::Sample{-200, 0, 0, 0}; };
  PlanetRunner gull;
  gull.spawn(ocean, under, {0, 0, 1}, 800);
  require(gull.airAt(core, 800, 800, noon, flow).heating < .1f,
          "Thermals over the sea");
  // A shadow thrown a few centimetres is whole; from high up none is left.
  PlanetRunner stander;
  stander.spawn(desert, under, {0, 0, 1}, 0);
  require(stander.around.shadowThrow < .5f && stander.around.shade > .99f,
          "Standing animal casts no shadow at noon");
  for (int i = 0; i < 240; ++i)
    glider.step({}, noon);
  require(glider.around.shadowThrow > 90 && glider.around.shade < .05f,
          "Shadow does not fade with height");

  // Circling in a core gains height without a wingbeat.
  PlanetRunner climber;
  climber.spawn(desert, core, {0, 0, 1}, 700);
  double from = climber.altitude();
  for (int i = 0; i < 120 * 90; ++i) {
    Input in;
    in.bank = .55f;
    climber.step(in, noon);
  }
  require(climber.altitude() > from + 40, "Circling a thermal did not climb");

  // A storm cell: wind, bursts of lift and a rough ride.
  RunnerWorld squall = plain(0);
  squall.weather = [](Axis, double altitude, double, double) {
    Air air;
    air.density = PlanetRunner::density(altitude);
    air.storm = 1;
    air.rain = .6f;
    return air;
  };
  PlanetRunner flier;
  flier.spawn(squall, {1, 0, 0}, {0, 1, 0}, 900);
  auto inside = flier.airAt({1, 0, 0}, 900, 900, 100, flow);
  require(inside.turbulence > .8f && inside.storm > 2 && size(flow) > 10,
          "A storm is not rough, rising and windy");
  float roll = 0, calm = 0;
  double sum = 0;
  for (int i = 0; i < 120 * 20; ++i) {
    flier.step({}, 100 + i / 120.);
    roll = std::max(roll, std::abs(flier.state.bank));
    sum += flier.around.wind.y;
    require(std::isfinite(flier.state.bank) && std::isfinite(flier.state.speed),
            "Storm broke the flight");
  }
  PlanetRunner still;
  RunnerWorld quiet = plain(0);
  still.spawn(quiet, {1, 0, 0}, {0, 1, 0}, 900);
  for (int i = 0; i < 120 * 20; ++i) {
    still.step({}, 100);
    calm = std::max(calm, std::abs(still.state.bank));
  }
  require(roll > .12f && roll > 5 * calm && sum / (120 * 20) > 2,
          "Storm gusts do not buffet or lift");
}

// Captured on the RX 9070 XT from the production planting compute shader
// and foliageVertex, LOD 0, with zero breeze. Coordinates are planet axes in
// metres relative to the GPU's high/low root. Each pair is one cooked bark
// face and one procedural ridge face. These fixtures also cover sloping land.
void forestContacts(const RunnerWorld &world) {
  struct Fixture {
    Axis root;
    std::array<V3, 6> corners;
  };
  const Fixture trees[]{
      // Face +Y, ring 1 cell (41855,41738), vault-tree-2107.
      {{4042.25257164200, 600640.43343852041, 2708.22974124725},
       {{{.33184004f, 1.63444686f, -.82915401f},
         {.33297616f, 1.75413120f, -.83829969f},
         {.37500155f, 1.74920821f, -.83338338f},
         {-1.27617538f, .24123491f, -2.47241044f},
         {-1.32275319f, .22807331f, -2.66920042f},
         {-1.35818076f, .24463554f, -2.65941358f}}}},
      // Ring 2 cell (12099,12060), vault-tree-4519.
      {{3895.10693708001, 600450.30818029260, 2384.80413110109},
       {{{-.80076265f, 1.35095870f, -.73623866f},
         {-.79567695f, 1.46867478f, -.76362407f},
         {-.77281827f, 1.46926630f, -.81024498f},
         {-2.86354446f, -.57463449f, 1.42908287f},
         {-3.02485704f, -.64267659f, 1.41514325f},
         {-3.02444696f, -.63083071f, 1.45268738f}}}},
      // Ring 3 cell (4031,4018), vault-tree-8873.
      {{3736.88994516701, 600340.46434732713, 2142.08724387181},
       {{{1.79301560f, 3.00987053f, 2.32552910f},
         {1.77115381f, 3.21151376f, 2.30429411f},
         {1.70339024f, 3.20504642f, 2.46483445f},
         {9.71892262f, 1.30235124f, 1.14948261f},
         {10.31963158f, 1.34753370f, 1.32771933f},
         {10.33969593f, 1.36698020f, 1.24563479f}}}}};
  const auto &forms = runner_obstacles::treeForms();
  require(forms.emergent.indices.size() == 3 * 18958,
          "Missing LOD 1 emergent wood");
  // First indexed triangle of the cliff renderer's LOD 1, in its unit-height
  // frame with the lower 20% of the trunk scaled to a 0.19 collar radius.
  const V3 emergentFace[]{{-.03727473f, -.01291886f, -.01571434f},
                          {-.03704768f, -.00071905f, -.01661752f},
                          {-.03478768f, -.00071905f, -.02096927f}};
  for (unsigned k = 0; k < 3; ++k)
    require(cliff_flight::length(
                forms.emergent.vertices[forms.emergent.indices[k]].point -
                emergentFace[k]) < 1.e-6f,
            "Emergent tree differs from the rendered collar scale or pivot");
  size_t expected[]{53186, 50690, 55934};
  for (size_t i = 0; i < 3; ++i) {
    require(forms.wood[i].indices.size() == 3 * expected[i] &&
                forms.roots[i].indices.size() == 3 * 4752,
            "Missing close-up wood or buttress triangles");
    const auto &tree = trees[i];
    for (int j : {0, 3}) {
      const auto *v = tree.corners.data() + j;
      V3 midpoint = (v[0] + v[1] + v[2]) * (1.f / 3.f);
      V3 normal = unit(cross(v[1] - v[0], v[2] - v[0]));
      V3 outward = midpoint - normalized(tree.root).render() *
                                  dot(normalized(tree.root).render(), midpoint);
      if (dot(normal, outward) < 0)
        normal = normal * (-1.f);
      Axis start = tree.root + axis(midpoint + normal * .46f);
      PlanetRunner runner;
      runner.spawn(world, normalized(start), axis(normal) * -1.,
                   size(start) - radius, 5.f);
      const auto pose = runner.pose();
      Axis offset = tree.root - pose.origin;
      V3 target[3];
      for (int k = 0; k < 3; ++k)
        target[k] = runner.state.pos + pose.local(offset + axis(v[k]));
      const cliff_flight::ContactMesh::Face *match = nullptr;
      float error = 1e9f;
      for (const auto &f : runner.localObstacles.faces) {
        if (!f.bark)
          continue;
        float distance = std::max({cliff_flight::length(f.a - target[0]),
                                   cliff_flight::length(f.b - target[1]),
                                   cliff_flight::length(f.c - target[2])});
        if (distance < error) {
          error = distance;
          match = &f;
        }
      }
      // GLSL chart reciprocal/tangent accuracy varies by driver at planetary
      // radius. Bound the world-space discrepancy and separately require both
      // edges of the face to match the rendered shape to a millimetre.
      require(match && error < .020f,
              "Streamed bark face misses the GPU surface");
      float shape = std::max(
          cliff_flight::length((match->b - match->a) - (target[1] - target[0])),
          cliff_flight::length((match->c - match->a) -
                               (target[2] - target[0])));
      require(shape < .001f, "Streamed bark triangle differs from GPU shape");
      std::cout << "ring " << i + 1 << (j ? " buttress" : " trunk")
                << " GPU error " << error * 1000 << " mm, edge error "
                << shape * 1000 << " mm\n";
      if (j == 0 && i == 2) {
        Input in;
        in.flare = true;
        for (int k = 0; k < 40 && runner.state.contact == Contact::Air; ++k)
          runner.step(in, 0);
        require(runner.state.contact == Contact::Bark &&
                    runner.state.surfaceKind == cliff_flight::SurfaceKind::Bark,
                "Flared runner failed to catch the cooked trunk");
        double caught = runner.altitude();
        in = {};
        in.pitch = 1;
        for (int k = 0; k < 120; ++k)
          runner.step(in, 0);
        int planted = 0, gripping = 0;
        for (const auto &paw : runner.state.limbs) {
          if (!paw.planted)
            continue;
          ++planted;
          if (runner.localObstacles.query(paw.worldGrip, .002f, true).found)
            ++gripping;
        }
        std::cout << "Runner climbed " << runner.altitude() - caught << " m, "
                  << gripping << "/" << planted
                  << " planted paws within 2 mm of bark\n";
        require(gripping > 0 && gripping == planted &&
                    runner.state.contact == Contact::Bark &&
                    runner.altitude() > caught + .35,
                "Runner lost contact while climbing the cooked trunk");
      }
    }
  }
}

// The real planet: the drawn mesh under the paws in three biomes, the sea,
// the Brackwater river, the Tide Gate and its window.
void realPlanet(const char *surveyPath) {
  massif::load(surveyPath);
  watershed::Terrain land;
  land.bake();
  RunnerGround ground(land);
  Geography geography(land);
  AirSampler sampler([&](V3 d) {
    auto p = geography.sample(d);
    return surfaceMoisture(p.h, p.wet, p.dry);
  });
  RunnerWorld world;
  world.column = [&](Axis d, double reference) {
    return ground.column(d, reference);
  };
  world.relief = [&](Axis d) { return ground.relief(d); };
  world.province = [&](Axis d) { return ground.province(d); };
  world.weather = [&](Axis d, double altitude, double clearance,
                      double seconds) {
    return sampler.at(d.render(), altitude, clearance, seconds);
  };
  world.wind = ground.prevailingWind();
  auto regional = [](V3 centre, double east, double north) {
    Axis c = normalized(axis(centre));
    Axis e = normalized(wedge({0, 0, 1}, c)), n = wedge(c, e);
    return normalized(c + e * (east / radius) + n * (north / radius));
  };

  // The mesh follows the field it is baked from, and is continuous.
  // Among the basalt stacks of the Rift the mesh ramps where the field
  // jumps, so only open ground is held to centimetres.
  struct Place {
    const char *name;
    Axis direction;
    double tolerance;
  };
  const Place places[] = {
      {"dunes", regional(desertRegion(), -300, -2400), .05},
      {"rift", regional(mountainRegion(), 20400, 2400), 2},
      {"lowlands", regional(jungleRegion(), 2480, 4900), .05}};
  for (const auto &place : places) {
    Axis e = normalized(wedge({0, 0, 1}, place.direction)),
         n = wedge(place.direction, e);
    std::vector<double> gap;
    double step = 0;
    for (int k = 0; k < 400; ++k) {
      double x = 37 * std::cos(k * 2.4) * k / 400., z = 37 * std::sin(k * 2.4) * k / 400.;
      Axis d = normalized(place.direction + e * (x / radius) + n * (z / radius));
      Axis beside = normalized(d + e * (.01 / radius));
      double here = ground.column(d, 1e7).solid;
      gap.push_back(std::abs(here - std::max(0.f, geography.elevation(d))));
      step = std::max(step, std::abs(ground.column(beside, 1e7).solid - here));
    }
    std::sort(gap.begin(), gap.end());
    if (!(gap[gap.size() / 2] < place.tolerance && step < 6)) {
      std::cerr << place.name << ": median gap=" << gap[gap.size() / 2]
                << " m (tol " << place.tolerance << "), max step=" << step << " m\n";
    }
    require(gap[gap.size() / 2] < place.tolerance && step < 6,
            "Drawn mesh strays from the terrain field");

    // Stand, then walk: every planted paw is on the drawn surface.
    PlanetRunner r;
    r.spawn(world, place.direction, n, 0);
    require(r.state.contact == Contact::Ground, "Animal did not stand");
    double worst = 0;
    for (int i = 0; i < 120 * 6; ++i) {
      Input in;
      in.pitch = i > 240 ? .55f : 0.f;
      r.step(in, 0);
      if (r.state.contact != Contact::Ground)
        continue;
      for (const auto &limb : r.state.limbs)
        if (limb.planted && limb.gripStrength > .9f) {
          double under = ground
                             .column(r.anchor.direction(limb.worldGrip.x,
                                                        limb.worldGrip.z),
                                     r.altitude() + .3)
                             .solid;
          worst = std::max(worst, std::abs(r.anchor.base + limb.worldGrip.y -
                                           under));
        }
    }
    require(worst < .012, "Paws are not on the drawn ground");
    // The walk may end on the level, over an edge or on a rock face.
    require(finite(r.pose().origin) && r.state.contact != Contact::Boundary,
            "Walk left the planet");
    std::cout << place.name << ": paws within " << worst * 1000
              << " mm of the mesh, mesh within "
              << gap[gap.size() / 2] * 1000 << " mm (median) of the field\n";

    // Glide over the same country in its real weather.
    PlanetRunner flier;
    flier.spawn(world, place.direction, n,
                ground.column(place.direction, 1e7).surface() + 300);
    for (int i = 0; i < 120 * 20; ++i) {
      flier.step({}, i / 120.);
      require(std::isfinite(flier.state.speed) && flier.state.speed < 40 &&
                  finite(flier.pose().origin),
              "Real weather broke the flight");
    }
  }

  // Density on the Rift's high terraces, and heating by province at one hour
  // of high sun over the dunes.
  double hour = 0;
  float highest = -1;
  Axis dunes = places[0].direction;
  for (double t = 0; t < 19800; t += 300)
    if (float sun = dot(sunDirection(t), dunes.render()); sun > highest) {
      highest = sun;
      hour = t;
    }
  PlanetRunner probe;
  probe.spawn(world, dunes, {0, 0, 1}, 1000);
  Axis flow;
  auto overDunes = probe.airAt(dunes, 700, 300, hour, flow);
  Axis open = normalized({-.2, -.9, -.1});
  for (int k = 0; k < 200 && ground.column(open, 1e7).solid > -50; ++k)
    open = normalized(open + Axis{.01, 0, .013});
  GroundColumn deep = ground.column(open, 1e7);
  require(deep.wet() && deep.water == 0 && deep.solid < -50,
          "Open ocean is not water at the datum");
  for (double level : {-2.5, 2.5}) {
    auto tidal = ground.column(open, 1e7, level);
    require(tidal.wet() && tidal.water == level && tidal.solid == deep.solid,
            "Tidal contact must move the sea surface over a fixed bed");
  }
  auto overSea = probe.airAt(open, 400, 400, hour, flow);
  require(overDunes.heating > .5f && overSea.heating < .1f &&
              overDunes.density > .9f &&
              std::abs(probe.airAt(places[1].direction, 2040, 30, hour, flow)
                           .density -
                       std::exp(-.3)) < .01f,
          "Biomes do not differ in heating or the air in density");
  float thermal = 0;
  Axis e = normalized(wedge({0, 0, 1}, dunes)), n = wedge(dunes, e);
  for (int j = -20; j <= 20; ++j)
    for (int i = -20; i <= 20; ++i)
      thermal = std::max(
          thermal, probe
                       .airAt(normalized(dunes + e * (i * 60. / radius) +
                                         n * (j * 60. / radius)),
                              700, 300, hour, flow)
                       .thermal);
  require(thermal > 1.5f, "No thermal over the Glass Dune Sea at noon");

  // The prevailing wind crosses the Rift from the north-west. It sinks down
  // the wall it comes over and rises up the terraces of the far one, faster
  // than the animal's own sink of a metre a second.
  float rising = 0, sinking = 0;
  for (int k = 0; k < 400; ++k) {
    Axis windward = regional(mountainRegion(), 20200 + 6. * k, 2300 + 2.5 * k),
         lee = regional(mountainRegion(), 17400 + 2.25 * k, 7400 - 1.9 * k);
    rising = std::max(
        rising, probe
                    .airAt(windward, ground.column(windward, 1e7).surface() + 60,
                           60, hour, flow)
                    .ridge);
    sinking = std::min(
        sinking,
        probe.airAt(lee, ground.column(lee, 1e7).surface() + 60, 60, hour, flow)
            .ridge);
  }
  require(rising > 2 && sinking < -.3f, "Rift walls give no ridge lift");

  // A storm's eyewall is rough, windy and rising.
  Axis eyewall = axis(stormDirection(hour));
  auto squall = probe.airAt(eyewall, 900, 900, hour, flow);
  require(squall.weather.storm > .3f && squall.turbulence > .3f &&
              squall.storm > .5f && size(flow) > 6,
          "The storm front is calm");

  // Brackwater: the fjord is water at river level, its banks are not.
  float z = 6000, x = watershed::riverX(z);
  Axis fjord = normalized({x, radius, z});
  GroundColumn river = ground.column(fjord, 1e7);
  require(river.wet() && std::abs(river.water - watershed::level(z)) < 1e-6,
          "Brackwater river is not water");
  Axis bank = normalized({x + 6000., radius, z});
  require(!ground.column(bank, 1e7).wet(), "Brackwater bank is under water");
  PlanetRunner swimmer;
  swimmer.spawn(world, fjord, {1, 0, 0}, river.water);
  require(swimmer.state.contact == Contact::Water, "Animal sank in Brackwater");

  // The Tide Gate: rock to stand on above, a window to fly through below.
  TideGate gate(geography.noise);
  Axis keystone = axis(gate.direction(-300, 0));
  auto sheet = gate.interval(-300, 0);
  GroundColumn above = ground.column(keystone, 1e7),
               below = ground.column(keystone, 100);
  require(std::abs(above.solid - sheet[1]) < .5 && above.ceiling > 1e8 &&
              std::abs(below.ceiling - sheet[0]) < .5 && below.solid < 40,
          "Tide Gate has no roof to stand on or window to fly under");
  PlanetRunner under;
  Axis across = axis(gate.across);
  under.spawn(world, axis(gate.direction(-300, -420)), across, 150, 12);
  double least = 1e9, far = 0;
  for (int i = 0; i < 120 * 70; ++i) {
    Input in;
    in.beat = under.altitude() < 140;
    under.step(in, 0);
    require(under.state.contact == Contact::Air, "Animal struck the Tide Gate");
    least = std::min(least, under.around.ground.ceiling - under.altitude());
    far = inner(under.pose().up - keystone, across) * radius;
  }
  require(least < 400 && least > 20 && far > 250,
          "Flight did not pass under the Tide Gate");
  PlanetRunner perched;
  perched.spawn(world, keystone, across, sheet[1]);
  require(perched.state.contact == Contact::Ground &&
              std::abs(perched.altitude() - sheet[1] - .16) < .05,
          "Animal cannot perch on the Tide Gate");

  // Planet 3D ContactMesh obstacle streaming at Rift (basalt cliffs) and
  // Monsoon (forest) sites, plus dry-highland seaLevel and high-altitude cull.
  RunnerWorld obstacleWorld = world;
  obstacleWorld.geography = &geography;
  forestContacts(obstacleWorld);
  struct ObstacleSite {
    const char *name;
    Axis direction;
  };
  const ObstacleSite obsSites[] = {
      {"Rift", regional(mountainRegion(), 21713, 2726)},
      {"Monsoon", regional(jungleRegion(), 2350, 2020)}};
  for (const auto &site : obsSites) {
    Axis se = normalized(wedge({0, 0, 1}, site.direction)),
         sn = wedge(site.direction, se);
    PlanetRunner r;
    r.spawn(obstacleWorld, site.direction, sn, 0);
    r.step({}, 0);
    require(r.state.hasObstacles && !r.localObstacles.faces.empty() &&
                r.localObstacles.faces.size() < 200000,
            "Planet 3D ContactMesh obstacles must stream near Rift and "
            "Monsoon sites");
    for (const auto &f : r.localObstacles.faces) {
      auto okV = [&](V3 v) {
        return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) &&
               cliff_flight::length(v - r.state.pos) < 400.f;
      };
      float nearDist = std::min({cliff_flight::length(f.a - r.state.pos),
                                 cliff_flight::length(f.b - r.state.pos),
                                 cliff_flight::length(f.c - r.state.pos)});
      require(okV(f.a) && okV(f.b) && okV(f.c) && nearDist < 120.f &&
                  std::isfinite(f.normal.x) && std::isfinite(f.normal.y) &&
                  std::isfinite(f.normal.z) &&
                  std::abs(cliff_flight::length(f.normal) - 1.f) < 1e-3f,
              "Streamed ContactMesh faces must stay finite, unit-normal, and "
              "local");
    }
    if (std::string(site.name) == "Rift")
      require(r.state.seaLevel < -1e8f,
              "Dry Rift highlands must set seaLevel below -1e8");
    std::cout << site.name << ": streamed " << r.localObstacles.faces.size()
              << " obstacle triangles\n";
  }
  {
    Axis riftDir = regional(mountainRegion(), 21713, 2726);
    Axis se = normalized(wedge({0, 0, 1}, riftDir)), sn = wedge(riftDir, se);
    PlanetRunner aloft;
    aloft.spawn(obstacleWorld, riftDir, sn,
                ground.column(riftDir, 1e7).surface() + 260.);
    aloft.step({}, 0);
    require(!aloft.state.hasObstacles && aloft.localObstacles.faces.empty(),
            "High-altitude flight must skip local 3D obstacle streaming");
  }
}

// Steep >70-degree cliff air-catching on the planet: both flared flight and
// terrestrial hopping must latch onto Contact::Bark instead of glancing off,
// emit rock chips, and climb upward.
void steepCliffCatch() {
  Axis place = normalized({.4, .5, -.76});
  Axis ahead = normalized(wedge({0, 1, 0}, place));
  RunnerWorld cliff;
  cliff.breeze = 0;
  cliff.province = [](Axis) { return geology::Sample{200, 0, .2f, .8f}; };
  cliff.column = [=](Axis d, double) {
    GroundColumn c;
    double dist = inner(d - place, ahead) * radius;
    // Slope 4.5 => ~77.5 deg (> 70 deg), normal.y ~= 0.217 < 0.30.
    c.solid = 200. + std::clamp(dist, 0., 30.) * 4.5;
    c.water = -1e9;
    return c;
  };

  auto countMotes = [](const PlanetRunner &r, PlanetRunner::Mote::Kind kind) {
    int n = 0;
    for (const auto &m : r.motes)
      if (m.age < m.life && m.kind == kind)
        ++n;
    return n;
  };

  // (a) Flared flight into a >70-degree cliff face catches onto Contact::Bark.
  // At altitude 230 the slope-4.5 face sits at dist = 30/4.5 = 6.67 m; start
  // 4.0 m out from the face (dist = 2.7 m, 17.8 m above the ground below).
  PlanetRunner flier;
  flier.spawn(cliff, normalized(place + ahead * (2.7 / radius)), ahead, 230.,
              10.5f);
  bool caught = false;
  for (int i = 0; i < 360; ++i) {
    Input in;
    in.flare = true;
    flier.step(in, 0);
    if (flier.state.contact == Contact::Bark) {
      caught = true;
      break;
    }
    require(flier.state.contact == Contact::Air,
            "Flared approach into steep cliff hit unexpected contact");
  }
  require(caught && flier.state.contact == Contact::Bark &&
              flier.state.gripNormal.y < .30f &&
              (flier.state.surfaceKind == cliff_flight::SurfaceKind::Rock ||
               flier.state.surfaceKind == cliff_flight::SurfaceKind::Ground),
          "Flared flight into >70-degree cliff must latch onto Contact::Bark");
  require(countMotes(flier, PlanetRunner::Mote::Chip) > 0,
          "Steep rock cliff catch must spawn Mote::Chip debris");

  // Climb upward on the caught cliff and verify climb-slide chip shedding.
  double catchAlt = flier.altitude();
  int peakClimbChips = 0;
  float peakSlide = 0.f;
  for (int i = 0; i < 180; ++i) {
    Input up;
    up.pitch = 1.f;
    flier.step(up, 0);
    peakClimbChips =
        std::max(peakClimbChips, countMotes(flier, PlanetRunner::Mote::Chip));
    peakSlide = std::max(peakSlide, flier.state.climbSlide);
  }
  require(flier.state.contact == Contact::Bark &&
              flier.altitude() > catchAlt + 1.5 && peakSlide > .15f &&
              peakClimbChips > 0,
          "Caught runner must climb steep cliff face and shed rock chips");

  // (b) Hopping into the same >70-degree cliff face latches onto Contact::Bark.
  PlanetRunner jumper;
  jumper.spawn(cliff, normalized(place - ahead * (.9 / radius)), ahead, 200.);
  require(jumper.state.contact == Contact::Ground,
          "Jumper must start standing at base of steep cliff");
  bool sawHop = false, hopCaught = false;
  for (int i = 0; i < 120; ++i) {
    Input in;
    in.pitch = 1.f;
    in.hop = (i == 0);
    jumper.step(in, 0);
    if (jumper.state.contact == Contact::Air && jumper.state.hopping)
      sawHop = true;
    if (sawHop && jumper.state.contact == Contact::Bark) {
      hopCaught = true;
      break;
    }
  }
  require(sawHop && hopCaught && jumper.state.gripNormal.y < .30f,
          "Hopping into >70-degree cliff face must latch onto Contact::Bark");
}

// Planet hop, rocky landing/skid VFX, wet coat-shake droplets, and dry
// highland seaLevel.
void planetHopShakeAndVfx() {
  auto countMotes = [](const PlanetRunner &r, PlanetRunner::Mote::Kind kind) {
    int n = 0;
    for (const auto &m : r.motes)
      if (m.age < m.life && m.kind == kind)
        ++n;
    return n;
  };

  RunnerWorld highland = plain(500);
  highland.province = [](Axis) { return geology::Sample{500, 0, .5f, .8f}; };

  PlanetRunner r;
  r.spawn(highland, normalized({.3, .7, -.64}), {1, 0, 0}, 500);
  require(r.state.contact == Contact::Ground && r.state.seaLevel < -1e8f,
          "Dry highland spawn must set seaLevel below -1e8");

  // Terrestrial hop on planet stays folded and throws Mote::Chip on rocky landing.
  Input hopIn;
  hopIn.hop = true;
  hopIn.pitch = 1.f;
  r.step(hopIn, 0);
  require(r.state.contact == Contact::Air && r.state.hopping &&
              r.state.spread < .45f,
          "Planet hop must launch with folded wings");
  bool landed = false;
  int landingChips = 0;
  for (int i = 1; i < 180; ++i) {
    r.step({}, 0);
    if (!landed && r.state.contact == Contact::Ground) {
      landed = true;
      landingChips = countMotes(r, PlanetRunner::Mote::Chip);
      break;
    }
  }
  for (int i = 0; i < 10; ++i) {
    r.step({}, 0);
    landingChips =
        std::max(landingChips, countMotes(r, PlanetRunner::Mote::Chip));
  }
  require(landed && landingChips > 0,
          "Rocky landing on planet must spawn Mote::Chip particles");

  // Gallop then slam brake: verify skid VFX spawns Dust and Chip wake motes.
  for (int i = 0; i < 300; ++i) {
    Input run;
    run.pitch = 1.f;
    r.step(run, 0);
  }
  require(r.state.groundSpeed > 4.5f,
          "Runner must reach gallop before skid check");
  float peakSkid = 0.f;
  int peakDust = 0, peakSkidChips = 0;
  for (int i = 0; i < 60; ++i) {
    Input brake;
    brake.pitch = -1.f;
    r.step(brake, 0);
    peakSkid = std::max(peakSkid, r.state.skidAmount);
    peakDust = std::max(peakDust, countMotes(r, PlanetRunner::Mote::Dust));
    peakSkidChips =
        std::max(peakSkidChips, countMotes(r, PlanetRunner::Mote::Chip));
  }
  require(peakSkid > .35f && peakDust > 2 && peakSkidChips > 0,
          "Hard braking skid on rocky highlands must spawn dust and chip motes");

  // Wet coat-shake on dry highlands triggers shake and flings water droplets.
  PlanetRunner wet;
  wet.spawn(highland, normalized({.3, .7, -.64}), {1, 0, 0}, 500);
  wet.state.wetLevel = 1.f;
  float maxShake = 0.f;
  int peakDrops = 0;
  for (int i = 0; i < 360; ++i) {
    wet.step({}, 0);
    maxShake = std::max(maxShake, wet.state.rig.life.x);
    peakDrops =
        std::max(peakDrops, countMotes(wet, PlanetRunner::Mote::Droplet));
  }
  require(maxShake > .4f && peakDrops > 5 && wet.state.wetLevel < .5f,
          "Wet coat-shake on planet must shake dry and fling Mote::Droplet "
          "spray");
}

// Biological night vision kinetics: rhodopsin dark adaptation, cave shelter,
// automatic Pinna-Pulse echolocation, photobleach dazzle, and mode overrides.
void nightVision() {
  using Mode = BioNightVision::Mode;

  // Daylight open sky stays unadapted with no pulses.
  BioNightVision day;
  day.prime(.5f, false, false);
  for (int i = 0; i < 240; ++i)
    day.step(cliff_flight::dt, .5f, false, 6.f, false);
  require(day.adaptation == 0.f && day.pulseSeq == 0 && day.pulseRadius < 0.f,
          "Daylight open sky must keep night vision adaptation at zero");

  // Midnight adapts smoothly over 4 s and fires at least one Pinna-Pulse.
  BioNightVision night;
  night.prime(-.35f, false, false);
  require(night.adaptation == 0.f, "Unadapted midnight prime must start at 0");
  float peakPulseRadius = -1.f, peakPulseStrength = 0.f;
  bool activeMidFlight = false;
  for (int i = 0; i < 480; ++i) {
    night.step(cliff_flight::dt, -.35f, false, 6.f, false);
    peakPulseRadius = std::max(peakPulseRadius, night.pulseRadius);
    peakPulseStrength = std::max(peakPulseStrength, night.pulseStrength);
    if (night.pulseRadius > 0.f && night.pulseStrength > 0.f)
      activeMidFlight = true;
  }
  require(night.adaptation > .85f && night.pupilDilation > .9f &&
              night.pulseSeq >= 1 && activeMidFlight &&
              peakPulseRadius > 0.f && peakPulseStrength > 0.f,
          "Midnight must dark-adapt smoothly and trigger an automatic "
          "Pinna-Pulse");

  // Daylight cave shelter still dark-adapts.
  BioNightVision cave;
  cave.prime(.5f, true, false);
  for (int i = 0; i < 480; ++i)
    cave.step(cliff_flight::dt, .5f, true, 3.f, false);
  require(cave.adaptation > .7f,
          "Daylight cave shelter must trigger dark adaptation");

  // Sudden dark-to-bright sun transition photobleaches rapidly with dazzle.
  BioNightVision bleach;
  bleach.prime(-.35f, false, true);
  require(bleach.adaptation > .95f,
          "Immediately adapted midnight prime must start near 1");
  float peakDazzle = 0.f;
  for (int i = 0; i < 96; ++i) {
    bleach.step(cliff_flight::dt, .5f, false, 6.f, false);
    peakDazzle = std::max(peakDazzle, bleach.dazzle);
  }
  require(bleach.adaptation < .25f && peakDazzle > .25f,
          "Sudden bright sun must rapidly photobleach with momentary dazzle");

  // Mode::Off zeroes adaptation and blocks manual Pinna-Pulse triggers.
  BioNightVision off;
  off.prime(-.35f, false, true);
  off.mode = Mode::Off;
  require(!off.triggerPulse(), "Mode::Off must block triggerPulse()");
  off.prime(-.35f, false, true);
  for (int i = 0; i < 240; ++i)
    off.step(cliff_flight::dt, -.35f, false, 6.f, false);
  require(off.adaptation == 0.f && off.pulseSeq == 0 && !off.triggerPulse(),
          "Mode::Off must zero adaptation and block pulses");

  // Mode::ForcedOn adapts even in bright daylight.
  BioNightVision forced;
  forced.mode = Mode::ForcedOn;
  forced.prime(.5f, false, false);
  for (int i = 0; i < 360; ++i)
    forced.step(cliff_flight::dt, .5f, false, 6.f, false);
  require(forced.adaptation > .9f,
          "Mode::ForcedOn must dark-adapt even in bright daylight");
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "Missing survey path");
    charts();
    longFlight(normalized({-.4, .56, -.72}), {.81, .21, .55}, 30);
    // 700 m short of each pole of the charts the rest of the planet uses.
    longFlight(normalized({0, 1, -700. / radius}), {0, 0, 1}, 4);
    longFlight(normalized({700. / radius, 0, 1}), {-1, 0, 0}, 4);
    groundRun();
    slope();
    for (double level : {-2.5, 0., 2.5})
      water(level);
    thinAir();
    lift();
    steepCliffCatch();
    planetHopShakeAndVfx();
    nightVision();
    realPlanet(argv[1]);
    // The coast must be itself again once the planet lets go of it.
    require(!cliff_flight::terrainHost.floor &&
                cliff_flight::perch(0).radius == 2.25f,
            "Planet runner left the coast hosted");
    std::cout << "Charts close round the planet; anchor follows in flight, "
                 "over the poles and under a gallop; landing, slopes, water, "
                 "thin air, ridge, thermal and storm lift; paws on the drawn "
                 "mesh in three biomes\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
