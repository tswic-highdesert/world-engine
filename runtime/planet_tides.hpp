#pragma once
#include "planet_tides_basin.hpp"
#include "planet_tides_json.hpp"
#include <atomic>
#include <limits>

namespace planet::tides {
inline Stage siteStage(const TideSignal &s, Axis n, double omega, double beta) {
  double l = s.q.level(n), r = s.rate.level(n);
  if (beta == 0)
    return {l, r};
  double v = r / omega, a2 = l * l + v * v;
  if (a2 <= 1e-16)
    return {l, r};
  double a = std::sqrt(a2), dv = s.accel.level(n) / omega;
  double derivative =
      2 * beta * ((r * v + l * dv) / a - l * v * (l * r + v * dv) / (a2 * a));
  return {l + shared::floodAsymmetry<double, Axis, shared::Double4>(l, r, omega,
                                                                    beta),
          r + derivative};
}
inline double siteWeight(Axis n, const ResponseSite &s) {
  if (s.surveySquare)
    return shared::surveyWeight<double, Axis, shared::Double4>(n, s.radiusM);
  return shared::siteWeight<double, shared::Direction, shared::Double4>(
      n, {s.direction.x, s.direction.y, s.direction.z, s.radiusM});
}
inline Stage capped(Stage s, double limit) {
  return std::abs(s.level) >= limit
             ? Stage{std::clamp(s.level, -limit, limit), 0}
             : s;
}
struct TideFrame {
  std::array<TideSignal, 8> sites{};
  std::array<Stage, 2> basins{};
};
struct TideWeights {
  std::array<double, 8> site{};
  std::array<double, 2> basin{};
};
// Extrema inside a Hermite segment matter when a bed only just floods.
struct HistorySegment {
  double a, b, c, d;
  HistorySegment(Stage newer, Stage older, double dt) {
    d = newer.level;
    c = -dt * newer.rate;
    double span = older.level - newer.level;
    b = 3 * span - 2 * c + dt * older.rate;
    a = -2 * span + c - dt * older.rate;
  }
  double value(double f) const { return ((a * f + b) * f + c) * f + d; }
  std::array<double, 2> turning() const {
    if (std::abs(a) < 1e-15)
      return {b != 0 ? -c / (2 * b) : -1., -1.};
    double disc = b * b - 3 * a * c;
    if (disc <= 0)
      return {-1, -1};
    double root = std::sqrt(disc), x = (-b - root) / (3 * a),
           y = (-b + root) / (3 * a);
    return {std::min(x, y), std::max(x, y)};
  }
  double maximum(double end = 1) const {
    double h = std::max(d, value(end));
    for (double x : turning())
      if (x > 0 && x < end)
        h = std::max(h, value(x));
    return h;
  }
  double crossing(double bed, double end = 1) const {
    if (d >= bed)
      return 0;
    auto ts = turning();
    double lo = 0;
    for (double hi : {ts[0], ts[1], end}) {
      if (hi <= lo || hi > end)
        continue;
      if (value(hi) >= bed) {
        for (int j = 0; j < 14; ++j) {
          double mid = (lo + hi) * .5;
          if (value(mid) >= bed)
            hi = mid;
          else
            lo = mid;
        }
        return hi;
      }
      lo = hi;
    }
    return -1;
  }
};

class TideField {
  inline static std::atomic<uint64_t> nextId{1};
  const uint64_t id = nextId.fetch_add(1, std::memory_order_relaxed);
  MoonSystem specs;
  const Geography *geography = nullptr;
  std::vector<Orbit> orbits;
  double omega = 2 * spin;
  static constexpr int blockSeconds = 21600, stepSeconds = 5,
                       steps = blockSeconds / stepSeconds;
  struct BasinEpoch {
    double start;
    int interval;
    std::array<Stage, 2> forcing{};
    std::array<double, 2> lastLevel{};
    std::array<std::vector<Stage>, 2> levels;
  };
  mutable std::mutex cacheLock;
  mutable std::array<std::shared_ptr<BasinEpoch>, 4> epochCache{};
  mutable size_t nextEpoch = 0;
  double clock = std::numeric_limits<double>::quiet_NaN();
  TideFrame current{};
  Tensor transport{};

public:
  static constexpr int historyCount = 128;
  static constexpr double historySpacing = 150,
                          maxDryAge = historyCount * historySpacing;
  struct Ring {
    std::array<TideFrame, historyCount> samples{};
    TideFrame tail{};
    double newest = std::numeric_limits<double>::quiet_NaN(),
           spacing = historySpacing;
    int head = 0;
    int index(int age) const {
      return (head - age + historyCount) % historyCount;
    }
  };

private:
  std::array<Ring, 2> rings;
  TideField(MoonSystem system, const Geography *geo, const TideGate *gate)
      : specs(std::move(system)), geography(geo) {
    if (auto error = validate(specs); !error.empty())
      throw std::invalid_argument(error);
    if (geo)
      prepareTrunk(specs, *geo);
    double strongest = -1;
    for (const auto &m : specs.moons) {
      orbits.emplace_back(m);
      double h = orbits.back().height(m.semiMajorM);
      if (h > strongest) {
        strongest = h;
        omega = 2 * std::abs(spin - std::copysign(orbits.back().motion,
                                                  std::cos(m.inclination)));
      }
    }
    // At synchronism there is no semidiurnal cycle. Keep the overtide finite.
    omega = std::max(omega, 1e-9);
    for (auto &b : specs.basins)
      if (b.area.empty()) {
        if (!geo || !gate)
          throw std::invalid_argument(
              "Basin survey needs geography and Tide Gate");
        prepareBasin(b, *geo, *gate);
      }
    rings[1].spacing = std::max(historySpacing,
                                std::ceil(highMarkSpan() / (historyCount - 2)));
  }
  TideSignal signal(double t, double gain, Tensor *flow = nullptr) const {
    TideSignal sum;
    for (const auto &orbit : orbits) {
      auto s = tideSignal(orbit, t, specs.lagRad, specs.removePermanent);
      sum.q.add(s.q, gain);
      sum.rate.add(s.rate, gain);
      sum.accel.add(s.accel, gain);
      if (flow) {
        double signedMotion =
            std::copysign(orbit.motion, std::cos(orbit.spec.inclination));
        flow->add(s.q, gain * (spin - signedMotion) * radius);
      }
    }
    return sum;
  }
  TideSignal signalAt(size_t i, double t, Tensor *flow = nullptr) const {
    double gain = specs.gain;
    if (i) {
      auto &s = specs.sites[i - 1];
      gain *= s.gain;
      t -= s.delayS;
    }
    return gain == 0 ? TideSignal{} : signal(t, gain, flow);
  }
  Stage seaAt(Axis n, double t, const TideWeights &w,
              const TideFrame *frame) const {
    Stage out;
    for (size_t i = 0; i <= specs.sites.size(); ++i) {
      if (w.site[i] <= 0)
        continue;
      double beta = i ? specs.sites[i - 1].asymmetry : 0;
      auto v =
          siteStage(frame ? frame->sites[i] : signalAt(i, t), n, omega, beta);
      out.level += w.site[i] * v.level;
      out.rate += w.site[i] * v.rate;
    }
    return capped(out, specs.maxAbsLevelM);
  }
  Stage blended(Axis n, double t, const TideWeights &w,
                const TideFrame *frame) const {
    Stage stage = seaAt(n, t, w, frame);
    for (size_t k = 0; k < specs.basins.size(); ++k)
      if (w.basin[k] > 0) {
        auto v = frame ? frame->basins[k] : basinStage(k, t);
        stage.level += w.basin[k] * (v.level - stage.level);
        stage.rate += w.basin[k] * (v.rate - stage.rate);
      }
    return capped(stage, specs.maxAbsLevelM);
  }
  // Fixed epochs make the same timestamp bit-reproducible after any sequence
  // of cuts. A six-hour warmup precedes each epoch, with 5 s RK4 knots.
  std::shared_ptr<BasinEpoch> epoch(double time) const {
    double start = std::floor(time / blockSeconds) * blockSeconds;
    std::lock_guard<std::mutex> lock(cacheLock);
    std::shared_ptr<BasinEpoch> e;
    for (const auto &cached : epochCache)
      if (cached && cached->start == start) {
        e = cached;
        break;
      }
    bool fresh = !e;
    if (fresh) {
      e = std::make_shared<BasinEpoch>();
      e->start = start;
      e->interval = -blockSeconds / int(historySpacing);
    }
    int end = std::min(blockSeconds / int(historySpacing),
                       1 + int((time - start) / historySpacing));
    if (e->interval >= end)
      return e;
    for (size_t k = 0; k < specs.basins.size(); ++k) {
      const auto &b = specs.basins[k];
      auto w = weights(b.frameOrigin);
      auto forcing = [&](double at) {
        return seaAt(b.frameOrigin, at, w, nullptr);
      };
      double t = start + e->interval * historySpacing;
      auto &levels = e->levels[k];
      if (fresh) {
        levels.resize(steps + 1);
        e->forcing[k] = forcing(t);
        e->lastLevel[k] = e->forcing[k].level;
      }
      auto &left = e->forcing[k];
      double &level = e->lastLevel[k];
      // Append only the newly requested 150 s intervals. Previously
      // published samples are immutable for simultaneous read-only probes.
      for (int interval = e->interval; interval < end; ++interval) {
        auto right = forcing(t + historySpacing);
        constexpr int pieces = int(historySpacing) / stepSeconds;
        for (int j = 0; j < pieces; ++j) {
          auto h = [&](double f) {
            return hermite(left, right, (j + f) / pieces, historySpacing).level;
          };
          double h1 = h(1);
          level = basinStep(b, level, stepSeconds, h(0), h(.5), h1);
          int index = interval * pieces + j + 1;
          if (index >= 0)
            levels[index] = {level, basinRate(b, h1, level)};
        }
        left = right;
        t += historySpacing;
      }
    }
    e->interval = end;
    if (fresh)
      epochCache[nextEpoch++ % epochCache.size()] = e;
    return e;
  }
  TideFrame frameAt(double t, Tensor *flow = nullptr) const {
    TideFrame f;
    for (size_t i = 0; i <= specs.sites.size(); ++i)
      f.sites[i] = signalAt(i, t, i == 0 ? flow : nullptr);
    for (size_t k = 0; k < specs.basins.size(); ++k)
      f.basins[k] = basinStage(k, t);
    return f;
  }
  template <class F>
  void walkHistory(Axis n, double t, double limit, const Ring &ring,
                   F visit) const {
    auto w = weights(n);
    Stage prev = blended(n, t, w, t == clock ? &current : nullptr);
    double prevAge = 0, newest = std::floor(t / ring.spacing) * ring.spacing;
    bool available = ring.newest == newest;
    // Include the final endpoint at the age cap even between ring knots.
    for (int j = 0; j <= historyCount; ++j) {
      double at = newest - j * ring.spacing, age = t - at, dt = age - prevAge;
      if (dt <= 0)
        continue;
      const TideFrame *frame =
          available
              ? (j < historyCount ? &ring.samples[ring.index(j)] : &ring.tail)
              : nullptr;
      Stage older = blended(n, at, w, frame);
      if (visit(HistorySegment(prev, older, dt), prevAge, dt,
                std::min(1., (limit - prevAge) / dt)))
        return;
      if (age >= limit)
        return;
      prevAge = age;
      prev = older;
    }
  }

public:
  explicit TideField(MoonSystem s, const Geography &geo, const TideGate &gate)
      : TideField(std::move(s), &geo, &gate) {}
  explicit TideField(MoonSystem s)
      : TideField(std::move(s), nullptr, nullptr) {}
  const MoonSystem &system() const { return specs; }
  MoonState moon(int j, double t) const { return orbits.at(j).state(t); }
  uint64_t identity() const { return id; }
  double frequency() const { return omega; }
  double highMarkSpan() const { return 2 * weatherTau / omega; }
  const auto &history(int i = 0) const { return rings.at(i); }
  const TideFrame &frame() const { return current; }
  const Tensor &currentTensor() const { return transport; }
  double time() const { return clock; }
  TideWeights weights(Axis n) const {
    TideWeights w;
    double sum = 0;
    for (size_t i = 0; i < specs.sites.size(); ++i)
      sum += (w.site[i + 1] = siteWeight(n, specs.sites[i]));
    w.site[0] = std::max(0., 1 - sum);
    for (double &v : w.site)
      v /= std::max(1., sum);
    for (size_t i = 0; i < specs.basins.size(); ++i)
      w.basin[i] = basinWeight(specs.basins[i], n);
    return w;
  }
  Stage basinStage(size_t k, double t) const {
    if (k >= specs.basins.size())
      throw std::out_of_range("Tide basin index");
    if (orbits.empty() || specs.gain == 0)
      return {};
    auto e = epoch(t);
    double u = (t - e->start) / stepSeconds;
    auto i = std::clamp(int(u), 0, steps - 1);
    const auto &l = e->levels[k];
    return capped(hermite(l[i], l[i + 1], u - i, stepSeconds),
                  specs.maxAbsLevelM);
  }
  double basinLevel(int k, double t) const { return basinStage(k, t).level; }
  double seaLevel(Axis n, double t) const {
    return seaAt(n, t, weights(n), t == clock ? &current : nullptr).level;
  }
  double level(Axis n, double t) const {
    return blended(n, t, weights(n), t == clock ? &current : nullptr).level;
  }
  struct Sample {
    double offsetM, rateMps;
    Axis tangentAcceleration, offshoreCurrent;
    int owner;
  };
  Sample tide(Axis n, double t) const {
    const auto *f = t == clock ? &current : nullptr;
    auto w = weights(n);
    auto s = blended(n, t, w, f);
    Axis acceleration{};
    if (w.site[0] == 1 && w.basin[0] == 0 && w.basin[1] == 0) {
      auto q = f ? f->sites[0].q : signalAt(0, t).q;
      double raw = q.level(n);
      if (std::abs(raw) < specs.maxAbsLevelM)
        acceleration = (q.apply(n) - n * raw) * (2 * gravity / radius);
    } else {
      Axis a = normalized(
               wedge(n, std::abs(n.z) < .9 ? Axis{0, 0, 1} : Axis{1, 0, 0})),
           b = wedge(n, a);
      // Differentiate the complete coastal field, including the sill and
      // spatial response weights, over a 0.5 m centred baseline.
      auto gradient = [&](Axis dir) {
        return (level(normalized(n + dir * (.25 / radius)), t) -
                level(normalized(n - dir * (.25 / radius)), t)) *
               2;
      };
      acceleration = (a * gradient(a) + b * gradient(b)) * gravity;
    }
    Tensor flow{};
    if (f)
      flow = transport;
    else
      signalAt(0, t, &flow);
    double bed = geography ? geography->elevation(n) : -20.;
    Axis velocity = wedge({0, 0, 1}, n) * (flow.level(n) / std::max(20., -bed));
    velocity =
        velocity *
        std::min(1.,
                 2.5 / std::max(1e-20, std::sqrt(inner(velocity, velocity))));
    int owner = 0;
    bool survey = n.y > .99 &&
                  std::max(std::abs(n.x), std::abs(n.z)) * radius < 15384 * n.y;
    if (!survey && bed < specs.maxAbsLevelM && !orbits.empty() &&
        specs.gain > 0) {
      owner = (!geography || geography->connectedCoast(n.render())) ? 1 : 0;
      for (size_t i = 0; i < specs.basins.size(); ++i) {
        const auto &b = specs.basins[i];
        Axis p = (n - b.frameOrigin) * radius;
        if (w.basin[i] > 0)
          owner = int(i) + 2;
        else if (owner == 0 && inner(p, p) < b.regionRadiusM * b.regionRadiusM)
          owner = 1;
      }
    }
    return {s.level, s.rate, acceleration, velocity, owner};
  }
  void advance(double t) {
    if (!std::isfinite(t))
      throw std::invalid_argument("Tide clock must be finite");
    if (t == clock)
      return;
    transport = {};
    current = frameAt(t, &transport);
    for (auto &ring : rings) {
      double next = std::floor(t / ring.spacing) * ring.spacing;
      if (next == ring.newest)
        continue;
      bool rebuild = !std::isfinite(clock) || t < clock || t - clock > 60;
      int append = rebuild ? historyCount
                           : int(std::clamp((next - ring.newest) / ring.spacing,
                                            0., double(historyCount)));
      for (int j = append - 1; j >= 0; --j) {
        ring.head = (ring.head + 1) % historyCount;
        ring.samples[ring.head] = frameAt(next - j * ring.spacing);
      }
      ring.tail = frameAt(next - historyCount * ring.spacing);
      ring.newest = next;
    }
    clock = t;
  }
  double dryAge(Axis n, double bed, double t, double runup = 0) const {
    bed -= std::max(0., runup);
    if (level(n, t) >= bed)
      return 0;
    if (bed > specs.maxAbsLevelM || orbits.empty())
      return maxDryAge;
    double result = maxDryAge;
    walkHistory(n, t, maxDryAge, rings[0],
                [&](HistorySegment seg, double age, double dt, double end) {
                  double x = seg.crossing(bed, end);
                  if (x < 0)
                    return false;
                  result = age + dt * x;
                  return true;
                });
    return result;
  }
  double highMark(Axis n, double t) const {
    double h = level(n, t);
    if (orbits.empty())
      return h;
    walkHistory(n, t, highMarkSpan(), rings[1],
                [&](HistorySegment seg, double, double, double end) {
                  h = std::max(h, seg.maximum(end));
                  return false;
                });
    return std::clamp(h, -specs.maxAbsLevelM, specs.maxAbsLevelM);
  }
};
} // namespace planet::tides
