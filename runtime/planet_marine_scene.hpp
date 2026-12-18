#pragma once
#include "planet_marine_mesh.hpp"
#include "planet_reef.hpp"

namespace planet::marine {
enum class Activity { Inactive, Vessel, Sub, Habitat, Mining };
class MarineScene {
  Axis origin{};
  Basis chart;
  std::unique_ptr<MarineRenderer> renderer;
  School school;
  Sediment sediment;
  Axis ray{}, rayVelocity{}, current{}, habitatOrbital{};
  double habitatDepth = 0;
  struct Bed {
    double h = 0, x = 0, z = 0;
    double operator()(Axis p) const { return h + x * p.x + z * p.z; }
  } bed;
  int64_t ticks = 0;
  double epoch = 0, stroke = 1, pendingBowWake = 0;
  Axis intake{}, wakeImpulse{};
  struct Probe {
    Axis point{};
    Fluid fluid{};
    double time = 0;
  };
  std::array<Probe, 13> probes{};
  bool primed = false, staged = false;
  Axis rayStage{};
  Axis depositAnchor{};
  std::function<double(Axis)> terrain;
  double floorAt(Axis p) const { return terrain(normalized(world(p))); }

public:
  Hull hull;
  Controls controls;
  bool pump = false, demonstrate = false, twilight = false;
  Activity mode = Activity::Inactive;
  bool vessel() const {
    return mode == Activity::Vessel || mode == Activity::Sub;
  }
  Axis world(Axis p) const { return origin + chart.apply(p); }
  Axis local(Axis w) const { return chart.inverse(w - origin); }
  double clock() const { return epoch + ticks * tick; }
  bool beyond(Axis eye, double distance) const {
    return magnitude(local(eye) - school.home) > distance;
  }
  // A surveyed landmark can stage the ribbon swimmer in open water in
  // front of it, clear of the stone, instead of circling the shoal.
  void stage(Axis place) {
    rayStage = local(place);
    staged = true;
    ray = rayStage + Axis{-.6, 0, 0};
    rayVelocity = {.42, 0, 0};
  }
  void reset() {
    mode = Activity::Inactive;
    demonstrate = pump = twilight = false;
  }
  template <class Ground>
  void start(Activity action, Axis up, Axis forward, double time, Ground ground,
             bool demo, bool preRoll = false, double swimHeight = 0.) {
    mode = action;
    demonstrate = demo;
    pump = false;
    origin = up * radius;
    chart.y = up;
    chart.x = normalized(wedge(forward, up));
    chart.z = wedge(chart.x, up);
    terrain = ground;
    auto elevation = [&](Axis p) { return floorAt(p); };
    bed = {elevation({}), (elevation({2, 0, 0}) - elevation({-2, 0, 0})) * .25,
           (elevation({0, 0, 2}) - elevation({0, 0, -2})) * .25};
    hull = {};
    controls = {};
    hull.sub = action == Activity::Sub;
    hull.pos.y = hull.sub ? bed.h + 5.4 : 0.;
    hull.vel.z = hull.sub ? -1.15 : -2.4;
    controls.throttle = hull.sub ? .14 : .45;
    controls.planes = hull.sub ? .035 : 0;
    epoch = time - ((demo || preRoll) ? (mode == Activity::Mining ? 4. : 1.5) : 0);
    wakeImpulse = {};
    pendingBowWake = 0;
    ticks = 0;
    primed = false;
    Axis center{0, std::min(-1., bed.h + 3.1), 0};
    if (mode == Activity::Mining)
      center = center + Axis{-3., 1.9, -5.};
    twilight=swimHeight<0.;
    if(twilight) center.y=swimHeight;
    school.seed(center);
    staged = false;
    ray = center + Axis{-.35, 1.03, 2.25};
    rayVelocity = {.52, 0, 0};
    habitatOrbital = {};
    habitatDepth = std::max(0., -ray.y);
    intake = {0, bed.h, 0};
    if (mode == Activity::Mining &&
        (demo || magnitude(depositAnchor - origin) > .1)) {
      sediment.seed(intake, elevation);
      depositAnchor = origin;
    }
    if (!renderer)
      renderer = std::make_unique<MarineRenderer>();
  }
  std::array<Axis, 2> contacts() const {
    return {world(hull.pos + hull.axes.z * -6.8),
            world(hull.pos + hull.axes.z * 6.2)};
  }
  template <class Water, class Wake>
  void advance(double time, Axis eye, Water water, Wake wake) {
    if (mode == Activity::Inactive)
      return;
    double duration = time - clock();
    if (duration > 5. || duration < -.001) {
      epoch += duration;
      primed = false;
      return;
    }
    auto target = int64_t(std::floor((time - epoch) / tick + 1e-7));
    Axis viewer = local(eye);
    while (ticks < target) {
      double t = clock();
      Axis wind = chart.inverse(axis(surfaceWind(chart.y.render(), t)));
      double depth = std::max(0., vessel() ? -hull.pos.y : -school.home.y);
      // Wind-driven surface drift over the slower shelf return current.
      current = {.26 + .017 * wind.x * std::exp(-depth / 50.), 0,
                 .055 + .017 * wind.z * std::exp(-depth / 50.)};
      if (vessel()) {
        bool refresh = !primed || ticks % 4 == 0;
        int index = 0;
        hull.step(
            [&](Axis p) {
              auto &probe = probes[index++];
              if (refresh) {
                auto sample = water(world(p), t);
                probe = {p,
                         {sample.height, chart.inverse(sample.normal),
                          chart.inverse(sample.velocity) + current},
                         t};
              }
              Fluid f = probe.fluid;
              Axis d = p - probe.point;
              f.height -= (f.normal.x * d.x + f.normal.z * d.z) /
                          std::max(.2, f.normal.y);
              f.height += f.velocity.y * (t - probe.time);
              return f;
            },
            controls);
        primed = true;
        if (!hull.sub) {
          wakeImpulse = wakeImpulse + hull.reaction;
          pendingBowWake = std::max(pendingBowWake, hull.wake);
        }
        if (mode == Activity::Vessel && ticks % 4 == 0) {
          auto pair = contacts();
          wake(pair[0], 1.55f,
               float(std::min(4., pendingBowWake + .16 * magnitude(hull.vel))),
               chart.apply(wakeImpulse * .5));
          wake(pair[1], 2.2f, float(std::min(3., .35 * magnitude(hull.vel))),
               chart.apply(wakeImpulse * .5));
          wakeImpulse = {};
          pendingBowWake = 0;
        }
        double bottom = hull.sub ? floorAt(hull.pos) : -1.e9;
        if (hull.sub && hull.pos.y < bottom + 1.5) {
          hull.pos.y = bottom + 1.5;
          hull.vel.y = std::max(0., hull.vel.y);
        }
      }
      if (mode != Activity::Vessel && ticks % 4 == 0) {
        constexpr double dt = 4. * tick;
        double phase = t - epoch;
        Axis obstacle = hull.sub ? hull.pos : viewer;
        if (ticks % 30 == 0) {
          auto sample = water(world(ray), t);
          habitatOrbital = chart.inverse(sample.velocity);
          habitatDepth = std::max(0., sample.height - ray.y);
        }
        Axis flow = current + habitatOrbital;
        school.step(dt, phase, flow, viewer, obstacle, bed.h);
        double pressure = rho * gravity * habitatDepth;
        double swell = std::clamp(habitatOrbital.y, -2., 2.);
        stroke = std::clamp(1. + .21 * magnitude(current) + .24 * swell -
                                pressure * 1.e-8,
                            .65, 1.55);
        Axis goal =
            staged ? rayStage + Axis{.7 * std::sin(.21 * phase), .25 * swell,
                                     .55 * std::cos(.23 * phase)}
                   : school.home + Axis{2.1 * std::sin(.23 * phase),
                                        .64 + .36 * swell,
                                        1.8 * std::cos(.24 * phase)};
        Axis avoid = ray - obstacle;
        Axis acceleration = (goal - ray) * .27 + (flow - rayVelocity) * .39;
        if (magnitude(avoid) < 3.)
          acceleration = acceleration + avoid * .86;
        rayVelocity = rayVelocity + acceleration * dt;
        ray = ray + rayVelocity * dt;
        ray.y =
            std::clamp(ray.y, bed(ray) + .55, std::max(bed(ray) + .55, -.55));
        if (mode == Activity::Mining && (pump || (demonstrate && phase < 5.)) &&
            ticks % 24 == 0)
          sediment.dredge(intake);
        if (mode == Activity::Mining)
          sediment.step(dt, current + habitatOrbital * .2, bed);
      }
      ++ticks;
    }
  }
  void installCamera(FlightFrame &camera) const {
    Axis subject{}, eye{};
    switch (mode) {
    case Activity::Vessel:
      subject = hull.pos + Axis{0, 1.2, 0};
      eye = hull.pos + Axis{15., 7.9, -12.};
      break;
    case Activity::Sub:
      subject = hull.pos;
      eye = subject + Axis{7.8, 2.5, -6.8};
      break;
    case Activity::Mining:
      subject = intake + Axis{0, .56, 0};
      eye = subject + Axis{1.5, 1.15, 4.7};
      break;
    default:
      subject = school.home + Axis{0, .26, 0};
      eye = subject + Axis{.48, 1.65, 6.35};
      break;
    }
    eye.y = std::max(eye.y, floorAt(eye) + .7);
    Axis w = world(eye), look = normalized(world(subject) - w),
         up = normalized(w);
    camera.place(up.render(), magnitude(w) - radius, look.render(),
                 std::asin(inner(look, up)));
  }
  MarineLight lighting(Axis eye) const {
    MarineLight result;
    if (mode == Activity::Inactive)
      return result;
    if(twilight || hull.sub) {
      auto wake=[&](int i,Axis p,Axis v,float r,float energy) {
        V3 q=(world(p)-eye).render(),flow=chart.apply(v).render();
        result.wakeBody[i]={q.x,q.y,q.z,r};
        result.wakeFlow[i]={flow.x,flow.y,flow.z,energy};
      };
      const Fish &fish=school.fish[school.count/2];
      wake(0,fish.p,fish.v,1.4f,.42f);
      if(hull.sub) wake(1,hull.pos,hull.vel,1.8f,.8f);
      else wake(1,ray,rayVelocity,.76f,.7f);
    }
    if (hull.sub) {
      V3 p = (world(hull.pos + hull.axes.apply({0, .2, -5.9})) - eye).render();
      result.lamp = {p.x, p.y, p.z, 5.f};
      result.beam =
          normalized(chart.apply(hull.axes.apply({0, -.16, -1}))).render();
    }
    if (mode == Activity::Mining)
      for (auto &c : sediment.clouds) {
        if (c.suspended + c.deposit < .001)
          continue;
        int i = result.count++;
        V3 p = (world(c.p) - eye).render();
        result.clouds[i] = {p.x, p.y, p.z, float(c.spread)};
        result.density[i] = float(2.4 * c.suspended / std::pow(c.spread, 3));
        p = (world(c.dustCenter) - eye).render();
        result.dust[i] = {p.x, p.y, p.z,
                          float(3.6 * c.deposit / (c.spread * c.spread))};
      }
    return result;
  }
  // Cooked and fallback fish draw from the same fixed-tick school.
  template<class Emit> void swimmers(Emit emit) const {
    if (twilight || mode==Activity::Inactive || mode==Activity::Vessel || bed.h>=0 || bed.h < -120.)
      return;
    auto place=[&](reef::Species species,Axis p,Axis v,double size,float phase) {
      Basis b=swimHeading(v);
      emit(species,world(p),Basis{chart.apply(b.x),chart.apply(b.y),chart.apply(b.z)},size,phase);
    };
    int i=0;
    for(const auto &fish:school.fish)
      place(reef::Shoal,fish.p+Axis{-1.2,.95,0},fish.v,fish.scale*1.20,float(++i)*2.39996f);
    place(reef::Ribbon,ray,rayVelocity,1.22,1.8f);
    // Hero translucent amber drifters spaced cleanly in the mid-left water column.
    for(int j=0;j<2;++j) {
      double t=(clock()-epoch)*.34+2.32*j;
      Axis p=school.home+Axis{-1.6-2.4*j+.45*std::sin(t),-.55+.65*j+.32*std::sin(t*.73),2.2-1.8*j+.9*std::cos(t)};
      p.y=std::clamp(p.y,bed(p)+.70,std::max(bed(p)+.70,-.6));
      place(reef::Drifter,p,Axis{std::cos(t),.32*std::cos(t*.73),-1.2*std::sin(t)}+current,
            1.28-.38*j,float(t));
    }
  }
  void draw(const RenderFrame &f, const MarineLight &light, bool cookedFish, bool cookedRay, bool twilightRay = false) {
    if (mode == Activity::Inactive ||
        magnitude(local(f.eyeD) - (vessel() ? hull.pos : school.home)) > 200.)
      return;
    std::array<std::vector<Instance>, ModelCount> groups;
    auto instance = [&](Model model, Axis p, Basis basis, double size,
                        float phase) {
      groups[model].push_back({(world(p) - f.eyeD).render(),
                               (chart.apply(basis.x) * size).render(),
                               (chart.apply(basis.y) * size).render(),
                               (chart.apply(basis.z) * size).render(), phase});
    };
    if (vessel())
      instance(hull.sub ? Submersible : Vessel, hull.pos, hull.axes, 1, 0);
    if (mode != Activity::Vessel && bed.h >= -120 && bed.h < 0) {
      int i = 0;
      if (twilight || !cookedFish) for (auto &a : school.fish)
        instance(ShoalFish, a.p, swimHeading(a.v),
                 a.scale * (mode == Activity::Sub ? .34 : .53),
                 float(++i) * 2.39f);
      if (twilight ? !twilightRay : !cookedRay) instance(Ray, ray, swimHeading(rayVelocity), twilight?1.55:.88, 1.8f);
    }
    if (mode == Activity::Mining)
      instance(DredgeHead, intake + Axis{.2, .02, -.15}, {}, 1., 0.f);
    if (mode == Activity::Mining)
      for (auto &n : sediment.nodules)
        if (n.mass > 0)
          instance(NoduleMesh, n.p, {}, std::cbrt(n.mass), 0);
    renderer->draw(f, groups, radius - magnitude(f.eyeD), stroke, light);
  }
};
} // namespace planet::marine
