#include "world_seed_shader.hpp"
#include "planet_tides_shaders.hpp"
#include "planet_tide_high_grid.hpp"
#include <SDL3/SDL.h>
#include <iostream>
#include <numeric>
#include <random>

namespace {
using namespace planet;
using namespace planet::tides;
void check(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}
void near(double a, double b, double error, const std::string &message) {
  if (!(std::abs(a - b) <= error))
    throw std::runtime_error(message + " measured " + std::to_string(a) +
                             " expected " + std::to_string(b));
}
double length(Axis v) { return std::sqrt(inner(v, v)); }
MoonSystem equilibrium() {
  auto s = singleMoon();
  s.sites.clear();
  s.basins.clear();
  s.lagRad = 0;
  s.removePermanent = false;
  return s;
}
void ephemeris(std::mt19937 &rng) {
  std::uniform_real_distribution<double> phase(-pi, pi);
  for (double e : {0., .1, .5, .9, .949})
    for (int i = 0; i < 10000; ++i) {
      double m = phase(rng), E = solveKepler(m, e);
      near(E - e * std::sin(E), m, 1e-13, "Kepler residual");
    }
  auto s = equilibrium();
  Orbit o(s.moons[0]);
  double period = weatherTau / o.motion,
         gm = gravity * double(radius) * radius * (1 + o.spec.massRatio);
  Axis initial = o.evaluate(0).p;
  for (int j = 0; j <= 100; ++j) {
    double t = j * period;
    auto k = o.evaluate(t);
    Axis r = rotateZ(k.p, -std::remainder(t, dayLength) * spin);
    near(length(r - initial) / o.spec.semiMajorM, 0, 1e-6,
         "inertial orbital closure");
    k = o.evaluate(t + .37 * period);
    Axis v = k.v - wedge({0, 0, spin}, k.p);
    near((inner(v, v) / 2 - gm / k.r) / (-gm / (2 * o.spec.semiMajorM)), 1,
         1e-10, "vis-viva energy");
    near(length(wedge(k.p, v)) /
             std::sqrt(gm * o.spec.semiMajorM *
                       (1 - std::pow(o.spec.eccentricity, 2))),
         1, 1e-10, "orbital angular momentum");
  }
  for (int j = 0; j < 10000; ++j) {
    double t = phase(rng) * 1e8,
           a = 1.991 + std::remainder(t, 19800.) * weatherTau / 19800.,
           d = solarDeclination(t);
    V3 old{float(std::cos(a) * std::cos(d)), float(std::sin(a) * std::cos(d)),
           float(std::sin(d))};
    auto current = sunDirection(t);
    check(!std::memcmp(&old, &current, sizeof(old)),
          "seasonal sun changed bits");
  }
  s.moons[0].inclination = 0;
  Orbit flat(s.moons[0]);
  double t = -4481.322;
  auto k = flat.state(t);
  auto q = tideSignal(flat, t, 0, false).q;
  double h = flat.height(k.distanceM);
  near(q.level(k.direction), h, 1e-9, "sublunar tide");
  near(q.level(k.direction * (-1)), h, 1e-9, "antipodal tide");
  near(q.level(k.east), -.5 * h, 1e-9, "orthogonal tide");
  near(inner(k.east, k.north), 0, 1e-12, "body axes");
  auto lag = tideSignal(flat, t, .1, false).q;
  Axis expected = rotateZ(k.direction, -.1);
  near(length(lag.apply(expected) - expected * h), 0, 1e-12,
       "spin-leading bulge");
  auto twin = heroMoons();
  std::vector<Orbit> moons;
  for (auto &m : twin.moons)
    moons.emplace_back(m);
  Tensor total;
  for (auto &m : moons)
    total.add(tideSignal(m, t, twin.lagRad, true).q);
  double mean = 0;
  for (int j = 0; j < 4096; ++j) {
    double z = 1 - 2 * (j + .5) / 4096., u = std::sqrt(1 - z * z),
           phi = j * 2.399963229728653;
    Axis n{u * std::cos(phi), u * std::sin(phi), z};
    double direct = 0;
    for (auto &m : moons) {
      auto state = m.state(t);
      double c = inner(n, rotateZ(state.direction, -twin.lagRad));
      direct += m.height(state.distanceM) * (1.5 * c * c - .5) -
                m.permanent * (1.5 * z * z - .5);
    }
    near(total.level(n), direct, 1e-12, "tensor identity");
    mean += direct / 4096;
  }
  near(mean, 0, 1e-4, "sphere mean");
  near(total.level({1, 0, 0}) + total.level({0, 1, 0}) + total.level({0, 0, 1}),
       0, 1e-14, "trace");
  double synodic = weatherTau / (spin - o.motion);
  for (double lat : {0., pi / 6, pi / 3}) {
    Axis n{std::cos(lat), 0, std::sin(lat)};
    mean = 0;
    for (int j = 0; j < 10000; ++j)
      mean +=
          tideSignal(o, 50 * synodic * (j + .5) / 10000, 0, true).q.level(n) /
          10000;
    near(mean, 0, .01 * o.height(o.spec.semiMajorM), "permanent tide");
  }
}
void beatAndDerivatives() {
  auto s = equilibrium();
  for (bool retro : {false, true}) {
    s.moons[0].inclination = retro ? pi : 0;
    s.moons[0].eccentricity = 0;
    TideField f(s);
    double predicted =
        .5 / (1 / dayLength +
              (retro ? 1 : -1) * meanMotion(s.moons[0]) / weatherTau);
    double last = -1;
    int crossings = 0;
    auto level = [&](double t) { return f.level({1, 0, 0}, t); };
    for (double t = 10; t < 50000; t += 10)
      if (level(t) >= 0 && level(t - 10) < 0) {
        double crossing =
            t - 10 - 10 * level(t - 10) / (level(t) - level(t - 10));
        if (last >= 0)
          near(crossing - last, predicted, .005 * predicted,
               "semidiurnal crossing interval");
        last = crossing;
        ++crossings;
      }
    check(crossings >= 3, "missing semidiurnal crossings");
  }
  auto twin = heroMoons();
  twin.sites.clear();
  twin.basins.clear();
  twin.removePermanent = false;
  twin.lagRad = 0;
  for (auto &m : twin.moons) {
    m.inclination = 0;
    m.eccentricity = 0;
    m.ascendingNode = 0;
    m.periapsisArg = 0;
    m.meanAnomaly0 = 0;
  }
  double beat = pi / (meanMotion(twin.moons[1]) - meanMotion(twin.moons[0]));
  near(beat, 30100, 301, "spring-neap beat");
  TideField f(twin);
  double h1 = Orbit(twin.moons[0]).height(twin.moons[0].semiMajorM),
         h2 = Orbit(twin.moons[1]).height(twin.moons[1].semiMajorM);
  for (bool neap : {false, true}) {
    double t = neap ? beat / 2 : 0;
    Axis d = f.moon(0, t).direction;
    near(std::abs(f.level(d, t) - f.level(wedge({0, 0, 1}, d), t)),
         1.5 * (neap ? std::abs(h1 - h2) : h1 + h2), 1e-9, "equatorial range");
  }
  auto q = tideSignal(Orbit(twin.moons[0]), 3124, .1, true);
  Axis n = normalized({.4, .8, -.17});
  double t = 3124;
  auto o = Orbit(twin.moons[0]);
  near(q.rate.level(n),
       .5 * (tideSignal(o, t + 1, .1, true).q.level(n) -
             tideSignal(o, t - 1, .1, true).q.level(n)),
       1e-9, "analytic tensor rate");
  auto sample = f.tide(n, t);
  near(inner(n, sample.tangentAcceleration), 0, 1e-12, "radial acceleration");
  Axis dir = normalized(wedge(n, {0, 0, 1}));
  double diff = gravity * (f.level(normalized(n + dir * (.5 / radius)), t) -
                           f.level(normalized(n - dir * (.5 / radius)), t));
  near(inner(sample.tangentAcceleration, dir), diff, 1e-8, "physical gradient");
}
void validateAndSerialize() {
  auto s = heroMoons();
  check(debugSummary(s).find("fluid Roche limit") != std::string::npos,
        "missing orbit diagnostics");
  for (int i = 0; i < 9; ++i) {
    auto bad = s;
    if (i == 0) {
      bad.moons[0].semiMajorM = 4 * radius;
      bad.moons[0].eccentricity = .4;
    }
    if (i == 1)
      bad.moons[0].eccentricity = .95;
    if (i == 2)
      bad.moons[0].massRatio = 0;
    if (i == 3)
      bad.moons.resize(5);
    if (i == 4)
      bad.gain = std::nan("");
    if (i == 5)
      bad.sites.resize(8);
    if (i == 6)
      bad.basins.resize(3);
    if (i == 7)
      bad.sites[0].asymmetry = .25;
    if (i == 8)
      bad.moons[0].radiusM = bad.moons[0].semiMajorM;
    check(!validate(bad).empty(), "accepted invalid MoonSystem");
  }
  s.moons[0].name = "Named user moon";
  s.moons[0].surfaceSeed = UINT32_MAX;
  s.sites[2].gain = .887;
  s.sites[2].delayS = 9948;
  json::Ptr root(toJson(s), json_object_put),
      again(toJson(fromJson(root.get())), json_object_put);
  check(json_object_equal(root.get(), again.get()),
        "MoonSystem JSON did not round trip");
  json::add(json::get(root.get(), "moons"), "schema", json_object_new_int(2));
  bool rejected = false;
  try {
    (void)fromJson(root.get());
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  check(rejected, "accepted unsupported seed schema");
}
void coastal() {
  auto s = equilibrium();
  s.sites = {{{1, 0, 0}, 14000, 1.4, 4321, .18},
             {{1, 0, 0}, 9000, .75, 100, 0}};
  TideField field(s);
  for (double arc = 0; arc < 15000; arc += 7) {
    Axis n{std::cos(arc / radius), std::sin(arc / radius), 0};
    auto w = field.weights(n);
    near(std::accumulate(w.site.begin(), w.site.end(), 0.), 1, 1e-12,
         "site partition");
  }
  auto level = [&](double arc, double t) {
    return field.level({std::cos(arc / radius), std::sin(arc / radius), 0}, t);
  };
  double t = 5017;
  for (double x : {.6 * 9000., 9000., .6 * 14000., 14000.}) {
    double c = level(x, t);
    near((level(x + .1, t) - c) * 10, (c - level(x - .1, t)) * 10, 1e-6,
         "C1 site rim");
  }
  Axis n{1, 0, 0};
  auto sample = field.tide(n, t);
  near(sample.rateMps, (field.level(n, t + .05) - field.level(n, t - .05)) / .1,
       1e-9, "delayed asymmetric rate");
  auto h = [&](double x) {
    double l = std::cos(x), r = -std::sin(x);
    return l +
           shared::floodAsymmetry<double, Axis, shared::Double4>(l, r, 1, .18);
  };
  int rises = 0, changes = 0;
  bool last = false;
  for (int j = 0; j < 36000; ++j) {
    bool rising = h((j + 1) * weatherTau / 36000) > h(j * weatherTau / 36000);
    rises += rising;
    changes += j > 0 && rising != last;
    last = rising;
  }
  check(rises < .9 * (36000 - rises) && changes == 2,
        "flood duration and monotonic limbs");
  check(shared::glsl.find(shared::tensorLevelGLSL) != std::string::npos &&
            shared::glsl.find(shared::siteWeightGLSL) != std::string::npos,
        "shared function source");
  near(tensorLevel({.6f, .8f, 0}, {.3f, .8f, 0, -.7f}, 0),
       tensorLevelD({.6, .8, 0}, {.3, .8, 0, -.7}, 0), 2e-7,
       "shared float/double tensor");
}
void basinPhysics() {
  BasinSpec b;
  b.area.assign(73, 2e7);
  b.section.assign(73, 1000);
  b.radius.assign(73, 8);
  b.riverInflow = 0;
  double conductance = inletFlux(b, 1e-12, 0) / 1e-12,
         tau = b.area[0] / conductance;
  double period = 4000, w = weatherTau / period, amp = 1e-7, level = 0,
         cosine = 0, sine = 0, flux = 0;
  auto sea = [&](double t) { return amp * std::cos(w * t); };
  double start = 0;
  for (int i = 0; i < 16000; ++i) {
    double t = i * 5., dt = 5;
    if (i == 15200)
      start = level;
    if (i >= 15200) {
      cosine += 2 * level * std::cos(w * t) / 800;
      sine += 2 * level * std::sin(w * t) / 800;
    }
    double next = basinStep(b, level, dt, sea(t), sea(t + 2.5), sea(t + 5));
    if (i >= 15200)
      flux +=
          2.5 * (inletFlux(b, sea(t), level) + inletFlux(b, sea(t + 5), next));
    level = next;
  }
  near(std::hypot(cosine, sine) / amp, 1 / std::hypot(1., w * tau), .002,
       "linear inlet amplitude");
  near(std::atan2(sine, cosine), std::atan(w * tau), .002, "linear inlet lag");
  near(flux, (level - start) * b.area[0], 1e-6, "inlet flux budget over cycle");
  check(inletFlux(b, -1, 0) < 0 && inletFlux(b, 1, 0) > 0, "signed inlet flow");
}
void phaseCurve() {
  // Integrate Lambert radiance on the observer's projected disc; the
  // Lambert reference drives the seed's phase and planetshine estimates.
  double fullDisc = 0, previous = 2;
  for (int degrees = 0; degrees <= 150; degrees += 10) {
    double g = degrees * pi / 180, cosine = std::cos(g), lambert = 0,
           regolith = 0;
    for (int r = 0; r < 160; ++r)
      for (int j = 0; j < 360; ++j) {
        double rr = (r + .5) / 160, mu = std::sqrt(1 - rr);
        double mu0 = std::max(
            0., mu * cosine + std::sqrt(rr) * std::sin(g) *
                                  std::cos((j + .5) * weatherTau / 360));
        lambert += mu0;
        // The composite uses Oren-Nayar + Lommel-Seeliger and a narrow
        // opposition surge; its resolved phase law differs from Lambert.
        constexpr double variance = .25;
        double rough = 1 - .5 * variance / (variance + .33) +
                       .45 * variance / (variance + .09) *
                           std::max(0., cosine - mu * mu0) / std::max(mu, mu0);
        double ls = 2 * mu0 / (mu + mu0);
        regolith +=
            (.4 * mu0 * rough + .6 * ls) * (1 + .35 * std::exp(-g / .05));
      }
    near(1.5 * lambert / (160 * 360), lambertPhase(g), .004,
         "integrated Lambert phase curve");
    if (degrees == 0)
      fullDisc = regolith;
    double normalized = regolith / fullDisc;
    check(normalized < previous, "integrated resolved moon must wane");
    // Scene moonlight uses the same law as the drawn disc.
    near(regolithPhase(g, .5), normalized, .004, "moonlight follows disc phase law");
    // The opposition surge is the whole gap to Lambert; the geometric part
    // of the composite agrees within the plan's tolerance.
    double geometric = regolithPhase(g, .5) * (1 + .35) / (1 + .35 * std::exp(-g / .05));
    if (degrees <= 90)
      near(geometric, lambertPhase(g), .15 * lambertPhase(g), "regolith geometric phase");
    if (degrees == 20)
      near(normalized, .676, .004, "regolith opposition profile");
    if (degrees == 90)
      near(normalized, .247, .004, "regolith quarter phase");
    if (degrees == 150)
      near(normalized, .025, .002, "regolith crescent");
    previous = normalized;
  }
  near(planetshineRatio(20. * radius, 0), .3 * 2. / 3 / 400, 1e-9,
       "planetshine ratio");
}
void histories(std::mt19937 &rng) {
  auto s = equilibrium();
  s.moons = heroMoons().moons;
  s.sites.push_back({{1, 0, 0}, 23000, 1.25, 4800, .18});
  TideField f(s);
  double now = 18458.31;
  f.advance(now);
  // Independent brute-force reference sampled every second, shared among
  // beds at each direction. Include coast and every longitude/latitude.
  for (int p = 0; p < 25; ++p) {
    double phi = p * 2.399963229728653, z = 1 - 2 * (p + .5) / 25,
           r = std::sqrt(1 - z * z);
    Axis n = p < 4 ? normalized({1., p * .008, .002})
                   : Axis{r * std::cos(phi), r * std::sin(phi), z};
    std::vector<double> levels(19201);
    double max = -99, min = 99;
    for (int i = 0; i <= 19200; ++i) {
      levels[i] = f.level(n, now - i);
      max = std::max(max, levels[i]);
      min = std::min(min, levels[i]);
    }
    for (int i = 0; i < 40; ++i) {
      double bed =
          std::uniform_real_distribution<double>(min - .1, max + .1)(rng);
      auto it = std::find_if(levels.begin(), levels.end(),
                             [&](double h) { return h >= bed; });
      int brute = std::min(19200, int(it - levels.begin()));
      near(f.dryAge(n, bed, now), brute, 20, "dry age versus 1 s replay");
    }
    double peak = -99;
    for (int i = 0; i <= int(f.highMarkSpan()); i += 8)
      peak = std::max(peak, f.level(n, now - i));
    near(f.highMark(n, now), peak, 2e-4, "two-period high mark");
  }
  TideField none(noMoons());
  none.advance(-.5);
  near(none.level({1, 0, 0}, 0), 0, 0, "moonless datum");
  near(none.dryAge({1, 0, 0}, 1, 0), 19200, 0, "moonless dry land");
  check(none.highMark({1, 0, 0}, 0) == 0 &&
            length(none.tide({1, 0, 0}, 0).offshoreCurrent) == 0,
        "moonless high mark/current");
}
void realGate(std::string path) {
  massif::load(path);
  watershed::Terrain survey;
  survey.bake();
  Geography geo(survey);
  TideGate gate(geo.noise);
  auto seed = heroMoons();
  json::Ptr seedJson(toJson(tides::WorldSeed{seed}), json_object_put);
  TideField f(tides::worldSeedFromJson(seedJson.get()).moons, geo, gate);
  const auto &resolved = f.system();
  check(resolved.sites[3].delayS > resolved.sites[2].delayS &&
            resolved.sites[3].delayS != 4800 && resolved.sites[3].gain > 0 &&
            resolved.sites[3].gain != seed.sites[3].gain,
        "terrain-derived channel response");
  const auto &b = resolved.basins[0];
  check(tableAt(b.area, 0) > 1e7 && tableAt(b.area, 0) < 1e8 &&
            tableAt(b.section, 0) > 1000 && tableAt(b.radius, 0) > 1,
        "gate survey geometry");
  check(std::is_sorted(b.area.begin(), b.area.end()) &&
            std::is_sorted(b.section.begin(), b.section.end()),
        "monotonic gate survey");
  Axis land = normalized(axis(gate.direction(-300, -400))),
       sea = normalized(axis(gate.direction(-300, 400)));
  near(basinWeight(b, land), 1, 0, "landward basin");
  near(basinWeight(b, sea), 0, 0, "seaward gate");
  seed.sites[1].gain = .79;
  seed.sites[1].delayS = 8923;
  json::Ptr custom(toJson(tides::WorldSeed{seed}), json_object_put);
  TideField authored(tides::worldSeedFromJson(custom.get()).moons, geo, gate);
  near(authored.system().sites[1].gain, .79, 0, "authored gain");
  near(authored.system().sites[1].delayS, 8923, 0, "authored delay");
  json::Ptr saved(toJson(f.system()), json_object_put);
  TideField fresh(fromJson(saved.get()), geo, gate);
  double at = 21613.1;
  for (double t = at - 180; t <= at; t += 1)
    f.advance(t);
  f.advance(at);
  fresh.advance(at);
  near(f.basinLevel(0, at), fresh.basinLevel(0, at), .001,
       "fresh versus incremental basin");
  near(f.level(land, at), f.basinLevel(0, at), 1e-12, "basin inner stage");
  near(f.level(sea, at), f.seaLevel(sea, at), 1e-12, "seaward stage");
  near(f.level({0, 1, 0}, at), 0, 0, "independent Brackwater datum");
  int waterOwners[3]{};
  for (float z : {-400.f, 400.f})
    for (float x = -1500; x <= 1500; x += 25) {
      Axis n = normalized(axis(gate.direction(x, z)));
      int expected =
          geo.elevation(n) >= resolved.maxAbsLevelM ? 0 : (z < 0 ? 2 : 1);
      check(f.tide(n, at).owner == expected, "gate transect hydraulic owner");
      ++waterOwners[expected];
    }
  check(waterOwners[1] && waterOwners[2] && waterOwners[0],
        "gate transect lacks an owner class");
  double low = 0, high = 0;
  for (int i = 0; i <= 30000; i += 30) {
    double seaLevel = f.seaLevel(b.frameOrigin, i), stage = f.basinLevel(0, i);
    double speed = inletFlux(b, seaLevel, stage) / tableAt(b.section, stage);
    low = std::min(low, speed);
    high = std::max(high, speed);
  }
  check(high > .4 && low < -.4, "gate flux did not reverse over a hero cycle");
  const std::array<double, 6> times = {-45000.,   1130.3,  21601.1,
                                       118906.95, -200.37, at};
  std::array<TideField::Sample, 6> before{};
  for (size_t i = 0; i < times.size(); ++i)
    before[i] = f.tide(land, times[i]);
  for (int i : {4, 0, 5, 2, 3, 1}) {
    fresh.advance(times[i]);
    auto v = fresh.tide(land, times[i]);
    check(v.offsetM == before[i].offsetM && v.rateMps == before[i].rateMps &&
              !std::memcmp(&v.tangentAcceleration,
                           &before[i].tangentAcceleration, sizeof(Axis)) &&
              !std::memcmp(&v.offshoreCurrent, &before[i].offshoreCurrent,
                           sizeof(Axis)),
          "seek purity");
  }
  auto packed = packTideBlock(f, at);
  near(packed.moonPos[0].w, 110, 0, "moon radius in km");
  near(length(axis(
           {packed.moonEast[0].x, packed.moonEast[0].y, packed.moonEast[0].z})),
       1, 1e-6, "GPU body east");
  check(packed.tideInfo.y == 1 && packed.tideInfo.z == 128 &&
            packed.historyHead.x >= 0 && packed.historyHead.x < 150,
        "UBO history metadata");
  std::cout << "Gate at datum: area " << tableAt(b.area, 0) << " m2, inlet "
            << tableAt(b.section, 0) << " m2, travel "
            << resolved.sites[3].delayS << " s, gain " << resolved.sites[3].gain
            << ", flood/ebb " << high << " / " << low << " m/s\n";
}
int gpuParity() {
  if (!SDL_Init(SDL_INIT_VIDEO)) {
    std::cerr << SDL_GetError() << '\n';
    return 77;
  }
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 6);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
  auto *window = SDL_CreateWindow("tide parity", 64, 64,
                                  SDL_WINDOW_OPENGL | SDL_WINDOW_HIDDEN);
  SDL_GLContext context = window ? SDL_GL_CreateContext(window) : nullptr;
  if (!context) {
    std::cerr << SDL_GetError() << '\n';
    return 77;
  }
  glewExperimental = GL_TRUE;
  auto status = glewInit();
  if ((status != GLEW_OK && !glCreateShader) || !GLEW_VERSION_4_6) {
    std::cerr << "OpenGL 4.6 unavailable: " << glGetString(GL_VERSION) << '\n';
    return 77;
  }
  while (glGetError() != GL_NO_ERROR) {
  }
  {
    const std::string shader = "#version 460 core\n" + tideBlockGLSL + R"GLSL(
layout(local_size_x=1) in;
layout(std430,binding=0) buffer Probe {vec4 p[4];};
uniform vec3 point;
uniform float bed;
void main(){
  p[0]=vec4(tideLevel(point),tideRate(point),tideDryAge(point,bed,.1),tideHighMark(point));
  p[1]=vec4(tideCurrent(point,20.),tideInfo.y>0.?tideBasinWeight(point,0):0.);
  p[2]=moonPos[0];p[3]=vec4(moonNorth[0].xyz,moonEast[0].x);

}
)GLSL";
    auto id = glCreateShader(GL_COMPUTE_SHADER);
    auto specialized = worldShaderSource(shader);
    const char *src = specialized.c_str();
    glShaderSource(id, 1, &src, nullptr);
    glCompileShader(id);
    GLint ok;
    glGetShaderiv(id, GL_COMPILE_STATUS, &ok);
    char log[4096]{};
    glGetShaderInfoLog(id, sizeof(log), nullptr, log);
    check(ok && !*log, log);
    auto program = glCreateProgram();
    glAttachShader(program, id);
    glLinkProgram(program);
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    glGetProgramInfoLog(program, sizeof(log), nullptr, log);
    check(ok && !*log, log);
    glUseProgram(program);
    GLint blockBytes = 0;
    auto blockIndex = glGetUniformBlockIndex(program, "TideBlock");
    glGetActiveUniformBlockiv(program, blockIndex, GL_UNIFORM_BLOCK_DATA_SIZE,
                              &blockBytes);
    check(blockBytes == int(sizeof(TideBlockStd140)),
          "driver std140 block size");
    GLuint buffer;
    glCreateBuffers(1, &buffer);
    glNamedBufferData(buffer, 4 * sizeof(vec4), nullptr, GL_STREAM_READ);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buffer);
    auto s = heroMoons();
    auto &b = s.basins[0];
    b.area.assign(73, 2e7);
    b.section.assign(73, 9000);
    b.radius.assign(73, 8);
    TideField field(s);
    TideGpu gpu;
    for (double t : {-.25, 73.8, 112., 149., 151., 21957.125, -482.375}) {
      field.advance(t);
      gpu.update(field, t);
      for (Axis n :
           {normalized({.3, .66, .54}), s.sites[2].direction, b.frameOrigin,
            normalized(b.frameOrigin - b.across * .002),
            normalized(b.frameOrigin + b.across * .002), Axis{0, 1, 0}}) {
        // Use the same float direction on both sides of this precision gate.
        V3 v = n.render();
        n = axis(v);
        float bed = float(field.level(n, t) + .26);
        glUniform3f(glGetUniformLocation(program, "point"), v.x, v.y, v.z);
        glUniform1f(glGetUniformLocation(program, "bed"), bed);
        glDispatchCompute(1, 1, 1);
        glMemoryBarrier(GL_ALL_BARRIER_BITS);
        glFinish(); // Complete this dispatch before reusing its readback range.
        vec4 p[4];
        glGetNamedBufferSubData(buffer, 0, sizeof(p), p);
        auto sample = field.tide(n, t);
        near(p[0].x, sample.offsetM, 5e-4, "GPU level");
        near(p[0].y, sample.rateMps, 2e-6, "GPU rate");
        near(p[0].z, field.dryAge(n, bed, t, .1), 3, "GPU dry age");
        near(p[0].w, field.highMark(n, t), .001, "GPU high mark");
        near(length(Axis{p[1].x, p[1].y, p[1].z} - sample.offshoreCurrent), 0,
             1e-4, "GPU current");
        near(p[1].w, basinWeight(b, n), .0005, "GPU sill");
        auto moon = field.moon(0, t);
        near(length(Axis{p[2].x, p[2].y, p[2].z} - moon.position * .001), 0,
             .002, "GPU moon parallax centre");
        near(length(Axis{p[3].x, p[3].y, p[3].z} - moon.north), 0, 1e-6,
             "GPU moon north");
      }
    }
    // The terrain reads the high-water mark from lattices under the eye. The
    // fill splits each walk of the history into spans, and its marks must
    // equal one unbroken walk on the GPU and the field's own answer.
    {
      auto fillStage = glCreateShader(GL_COMPUTE_SHADER);
      auto fillText = worldShaderSource(tideHighGridComputeSource);
      const char *fillSource = fillText.c_str();
      glShaderSource(fillStage, 1, &fillSource, nullptr);
      glCompileShader(fillStage);
      glGetShaderiv(fillStage, GL_COMPILE_STATUS, &ok);
      glGetShaderInfoLog(fillStage, sizeof(log), nullptr, log);
      check(ok && !*log, log);
      auto fill = glCreateProgram();
      glAttachShader(fill, fillStage);
      glLinkProgram(fill);
      glGetProgramiv(fill, GL_LINK_STATUS, &ok);
      glGetProgramInfoLog(fill, sizeof(log), nullptr, log);
      check(ok && !*log, log);
      TideHighGrid grid(fill);
      size_t compared = 0, open = 0;
      for (double t : {149., 21957.125, -482.375}) {
        field.advance(t);
        gpu.update(field, t);
        for (Axis eye :
             {normalized({.3, .66, .54}), s.sites[2].direction, b.frameOrigin,
              Axis{0, 1, 0}}) {
          grid.update(eye * (radius + 40.));
          auto marks = grid.readMarks();
          for (size_t i = 0; i < marks.filled.size(); ++i) {
            near(marks.filled[i], marks.whole[i], 2e-5,
                 "span fill against one walk at node " + std::to_string(i));
            ++compared;
            if (i % 7)
              continue;
            Axis n = axis(grid.node(int(i)).render());
            if (basinWeight(b, n) > 0)
              continue;
            near(marks.filled[i], field.highMark(n, t), .001,
                 "lattice high mark at node " + std::to_string(i));
            ++open;
          }
        }
      }
      check(compared == 12 * 3 * 33 * 33 && open > 3000,
            "the lattice check must reach the open coast");
      glDeleteProgram(fill);
      glDeleteShader(fillStage);
      glUseProgram(program);
    }
    TideField none(noMoons());
    none.advance(0);
    gpu.update(none, 0);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    glFinish(); // Complete this dispatch before reusing its readback range.
    vec4 zero[4];
    glGetNamedBufferSubData(buffer, 0, sizeof(zero), zero);
    near(zero[0].x, 0, 0, "no-moon GPU");
    check(glGetError() == GL_NO_ERROR, "GL error in tide parity test");
    glDeleteBuffers(1, &buffer);
    glDeleteProgram(program);
    glDeleteShader(id);
  }
  SDL_GL_DestroyContext(context);
  SDL_DestroyWindow(window);
  SDL_Quit();
  return 0;
}
} // namespace
int main(int argc, char **argv) {
  try {
    check(argc == 2, "Expected relief path or --gpu");
    if (std::string(argv[1]) == "--gpu")
      return gpuParity();
    std::mt19937 rng(9791);
    ephemeris(rng);
    beatAndDerivatives();
    validateAndSerialize();
    coastal();
    basinPhysics();
    phaseCurve();
    histories(rng);
    realGate(argv[1]);
    std::cout << "Lunar tide physics passed\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
