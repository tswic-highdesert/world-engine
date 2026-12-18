#pragma once
#include "planet_dust.hpp"
#include "planet_weather_model.hpp"
#include "planet_weathering_field.hpp"
#include <json-c/json.h>
#include <map>
#include <memory>
#include <queue>
#include <stdexcept>

namespace planet {
struct alignas(16) WeatherSegment {
  std::array<float, 4> span{}, front{}, wind{};
};
struct alignas(16) WeatherLedgerBlock {
  std::array<WeatherSegment, 64> seg{};
  std::array<int, 4> meta{};
};
static_assert(sizeof(WeatherSegment) == 48 &&
              offsetof(WeatherSegment, wind) == 32);
static_assert(sizeof(WeatherLedgerBlock) == 3088 &&
              offsetof(WeatherLedgerBlock, meta) == 3072);

// Bytes per lattice cell. Per level: event state, open-segment checkpoint,
// signed drift, geometry and terrain/obstacle column. Shared surfaces: reach,
// two JFA/runoff flux images, caster depth/stencil, washed-fines source,
// and closed grime/channel on the two runoff levels. Climate uses its native grid.
inline constexpr size_t weatherResidentBytes =
    weathering::side * weathering::side *
        (weathering::levels * (8 + 8 + 2 + 4 + 4) + 4 + 2 + 2 + 4 + 2 + 2 * 2) +
    96 * 48 * 8 +
    sizeof(WeatherLedgerBlock);

struct WeatherScript {
  struct Event {
    double begin, end;
    float rain, strength, humidity;
  };
  std::vector<Event> events;
  static WeatherScript load(const std::filesystem::path &path) {
    std::unique_ptr<json_object, decltype(&json_object_put)> doc(
        json_object_from_file(path.string().c_str()), json_object_put);
    json_object *rows = nullptr;
    if (!doc || !json_object_object_get_ex(doc.get(), "segments", &rows) ||
        !json_object_is_type(rows, json_type_array))
      throw std::runtime_error("Invalid weather script: " + path.string());
    WeatherScript script;
    for (size_t i = 0; i < json_object_array_length(rows); ++i) {
      auto *row = json_object_array_get_idx(rows, i);
      auto number = [&](const char *key) {
        json_object *v = nullptr;
        if (!json_object_object_get_ex(row, key, &v) ||
            !(json_object_is_type(v, json_type_double) ||
              json_object_is_type(v, json_type_int)) ||
            !std::isfinite(json_object_get_double(v)))
          throw std::runtime_error(std::string("Invalid weather segment ") +
                                   key);
        return json_object_get_double(v);
      };
      Event e{number("begin"), number("end"), float(number("rain")),
              float(number("strength")), float(number("humidity"))};
      if (e.end <= e.begin ||
          (!script.events.empty() && e.begin < script.events.back().end) ||
          e.rain < 0 || e.strength < 0 || e.strength > 1 || e.humidity < 0 ||
          e.humidity > 1)
        throw std::runtime_error(
            "Weather script has overlapping spans or invalid rates");
      script.events.push_back(e);
    }
    return script;
  }
};

inline float weatherHumidity(float wet, float dry, const Forecast &forecast) {
  float vapour = 0.f;
  for (const auto &column : forecast.water)
    vapour += .25f * column.vapour;
  return std::clamp(.25f + .6f * wet - .45f * dry + .3f * vapour, 0.f, 1.f);
}

class WeatherLedger {
  // Absolute sample ticks make seeks and overlapping windows share a forecast.
  std::map<int64_t, Forecast> forecasts;
  static constexpr double
      hour = 3600.,
      dampTime = 55. * hour,
      dampHistory = 720. * hour; // sample hourly, decay over 10 planetary days
  // Ignore the vanishing Gaussian tails outside a forecast rain band.
  static constexpr float traceRain = .001f;
  const Forecast &sample(int64_t tick, const MoistureSource &source) {
    auto [it, fresh] = forecasts.try_emplace(tick);
    if (fresh)
      it->second = forecastAt(tick * 120., source);
    return it->second;
  }
  void buildDamp(double now, V3 eye, const MoistureSource &source,
                 const WeatherScript *script) {
    double first = now - dampHistory, weighted = 0.;
    // Integral of exp(-(now-t)/tau)/tau over one wet interval.
    auto addWet = [&](double a, double b) {
      weighted +=
          std::exp((b - now) / dampTime) * -std::expm1((a - b) / dampTime);
    };
    if (script) {
      for (const auto &e : script->events) {
        if (e.begin >= now)
          break;
        if (e.end > first && e.rain > traceRain)
          addWet(std::max(first, e.begin), std::min(now, e.end));
      }
    } else {
      for (double t = first; t < now;) {
        int64_t h = int64_t(std::floor(t / hour));
        double end = std::min(now, (h + 1) * hour);
        if (localRain(eye, sample(h * 30, source)) > traceRain)
          addWet(t, end);
        t = end;
      }
    }
    recentDamp = float(weighted / -std::expm1(-dampHistory / dampTime));
  }
  static float footprint(const WeatherSegment &s, V3 up) {
    return weathering::math::weatherFootprint(
        {up.x, up.y, up.z}, {s.front[0], s.front[1], s.front[2]},
        {s.wind[0], s.wind[1], s.wind[2]}, s.front[3]);
  }
  static WeatherSegment merge(WeatherSegment a, const WeatherSegment &b,
                              V3 up) {
    float weight = (b.span[1] - b.span[0]) / (b.span[1] - a.span[0]);
    float target = footprint(a, up) * (1 - weight) + footprint(b, up) * weight;
    for (int k = 2; k < 4; k++)
      a.span[k] += (b.span[k] - a.span[k]) * weight;
    float strength = a.front[3] * (1 - weight) + b.front[3] * weight;
    float frontWeight = strength > 0 ? b.front[3] * weight / strength : weight;
    for (int k = 0; k < 3; k++) {
      a.front[k] += (b.front[k] - a.front[k]) * frontWeight;
      a.wind[k] += (b.wind[k] - a.wind[k]) * frontWeight;
    }
    V3 centre = unit({a.front[0], a.front[1], a.front[2]});
    V3 wind{a.wind[0], a.wind[1], a.wind[2]};
    wind = unit(wind - centre * dot(wind, centre));
    a.front = {centre.x, centre.y, centre.z, 1.f};
    a.wind[0] = wind.x;
    a.wind[1] = wind.y;
    a.wind[2] = wind.z;
    float unitFootprint = footprint(a, up);
    a.front[3] = unitFootprint > 1.e-10f ? std::min(1.f, target / unitFootprint)
                                         : strength;
    a.wind[3] += (b.wind[3] - a.wind[3]) * weight;
    a.span[1] = b.span[1];
    return a;
  }

public:
  static constexpr double history = 36. * 3600.;
  WeatherLedgerBlock block{};
  double epoch = 0, time = 0;
  float recentDamp = 0, rainSinceDry = 0; // wet fraction, rain-rate seconds
  float dryingStreak = 0; // residual ledge film after a rain segment ends
  int count = 0, open = 0;
  uint64_t generation = 0;
  const auto &segments() const { return block.seg; }
  void build(double now, Axis centre, const MoistureSource &moisture = {},
             const WeatherScript *script = nullptr, float wet = 0,
             float dry = 0) {
    ++generation;
    time = now;
    epoch = std::floor(now / 600.) * 600.;
    double begin = std::floor(now / 2.) * 2. - history;
    V3 up = normalized(centre).render(), main = windBearing(desertRegion(), 72);
    V3 wind = unit(main - up * dot(up, main));
    if (dot(wind, wind) < .1f)
      wind = unit(cross(up, {0, 1, 0}));
    V3 eye = up * radius;
    buildDamp(now, eye, moisture, script);
    std::vector<WeatherSegment> rows;
    for (double t = begin; t < now;) {
      int64_t tick = int64_t(std::floor(t / 120.));
      double end = std::min(now, double(tick + 1) * 120.);
      float rain = 0, humidity = .28f,
            sun = std::max(0.f, dot(up, sunDirection(tick * 120.)));
      DustFront front{up, wind, 0};
      if (script) {
        end = now;
        for (const auto &e : script->events) {
          if (t < e.begin) {
            end = std::min(end, e.begin);
            break;
          }
          if (t < e.end) {
            end = std::min(end, e.end);
            rain = e.rain;
            humidity = e.humidity;
            front.strength = e.strength;
            break;
          }
        }
        sun = weathering::math::meanSun({up.x, up.y, up.z});
      } else {
        const Forecast &air = sample(tick, moisture);
        rain = localRain(eye, air);
        humidity = weatherHumidity(wet, dry, air);
        front = dustFront(tick * 120.);
      }
      WeatherSegment s{
          {float(t - epoch), float(end - epoch), rain, humidity},
          {front.center.x, front.center.y, front.center.z, front.strength},
          {front.wind.x, front.wind.y, front.wind.z, sun}};
      rows.push_back(s);
      t = end;
    }
    // The event integral resets at the dry boundary itself. An uninterrupted
    // event may extend beyond the 36-hour surface replay.
    double edge = now, rainfall = 0.;
    if (script) {
      auto it = std::upper_bound(
          script->events.begin(), script->events.end(), now,
          [](double t, const WeatherScript::Event &e) { return t < e.begin; });
      if (it != script->events.begin() && std::prev(it)->end > now) {
        while (it != script->events.begin()) {
          const auto &e = *--it;
          if (e.end < edge || e.rain <= traceRain)
            break;
          rainfall += e.rain * (edge - e.begin);
          edge = e.begin;
        }
      }
    } else {
      // Beyond this dose the single-precision ledge response rounds to 1.
      // Bound even a continuous trace drizzle by the climate history window.
      for (int64_t tick = int64_t(std::floor(now / 120.));
           edge > now - dampHistory && rainfall < 5400.; --tick) {
        float rain = localRain(eye, sample(tick, moisture));
        if (rain <= traceRain)
          break;
        rainfall += rain * (edge - tick * 120.);
        edge = tick * 120.;
      }
    }
    rainSinceDry = float(rainfall);
    dryingStreak = 0;
    // Work from uncompressed local forecast intervals. A dry boundary resets
    // the rain counter immediately, but the previous ledge film drains away.
    size_t i = rows.size();
    while (i && rows[i-1].span[2] > traceRain && rainSinceDry > 0)
      --i;
    while (i && rows[i-1].span[2] <= traceRain)
      --i;
    if (i) {
      double dryAge = now - (epoch + rows[i-1].span[1]);
      double dose = 0.;
      while (i && rows[i-1].span[2] > traceRain) {
        const auto &span = rows[--i].span;
        dose += (span[1] - span[0]) * span[2];
      }
      dryingStreak = float(-std::expm1(-dose / 300.) * std::exp(-dryAge / 1800.));
    }
    // Merge the neighbouring intervals with the least local coefficient
    // variation. Cost is weighted by duration, so a long dry span never
    // swallows a short storm. Keep the current forecast tick independent.
    struct Group {
      WeatherSegment segment;
      int prev, next, version = 0;
      float fp;
    };
    struct Candidate {
      float cost;
      int a, b, va, vb;
      bool operator<(const Candidate &rhs) const {
        return cost != rhs.cost ? cost > rhs.cost : a > rhs.a;
      }
    };
    if (rows.size() > 64) {
      std::vector<Group> groups;
      for (int i = 0; i < int(rows.size()); ++i)
        groups.push_back({rows[i], i - 1, i + 1, 0, footprint(rows[i], up)});
      std::priority_queue<Candidate> pairs;
      auto consider = [&](int i) {
        if (i < 0 || groups[i].next >= int(groups.size()) - 1)
          return;
        const auto &a = groups[i], &b = groups[a.next];
        const auto &s = a.segment, &t = b.segment;
        float da = s.span[1] - s.span[0], db = t.span[1] - t.span[0];
        float age = float(begin + history - epoch) - t.span[1];
        float cost =
            da * db / (da + db) *
            (std::abs(a.fp - b.fp) + 2.f * std::abs(s.span[2] - t.span[2]) +
             .002f * std::abs(s.span[3] - t.span[3]) +
             .008f * std::abs(s.wind[3] - t.wind[3])) /
            (1.f + age / 12000.f);
        pairs.push({cost, i, a.next, a.version, b.version});
      };
      for (int i = 0; i < int(groups.size()) - 1; ++i)
        consider(i);
      for (int active = int(groups.size()); active > 64;) {
        auto c = pairs.top();
        pairs.pop();
        auto &a = groups[c.a], &b = groups[c.b];
        if (a.version != c.va || b.version != c.vb || a.next != c.b)
          continue;
        a.segment = merge(a.segment, b.segment, up);
        a.fp = footprint(a.segment, up);
        a.next = b.next;
        groups[b.next].prev = c.a;
        ++a.version;
        ++b.version;
        --active;
        consider(a.prev);
        consider(c.a);
      }
      rows.clear();
      for (int i = 0; i < int(groups.size()); i = groups[i].next)
        rows.push_back(groups[i].segment);
    }
    // Keep the hourly damp samples as well as the higher-cadence event window.
    const int64_t oldestHour =
        int64_t(std::floor((now - dampHistory) / hour)) * 30;
    const int64_t oldestEvent = int64_t(std::floor(begin / 120.));
    forecasts.erase(forecasts.begin(), forecasts.lower_bound(oldestHour));
    for (auto it = forecasts.begin();
         it != forecasts.end() && it->first < oldestEvent;) {
      if (it->first % 30)
        it = forecasts.erase(it);
      else
        ++it;
    }
    forecasts.erase(forecasts.upper_bound(int64_t(std::floor(now / 120.))),
                    forecasts.end());
    block = {};
    count = int(rows.size());
    open = count - 1;
    std::copy(rows.begin(), rows.end(), block.seg.begin());
    block.meta = {count, open, int(int64_t(epoch) & 0xfffff), 0};
  }
};
// Two 30-day windows sample the same deterministic storms as replay. Average
// each event's trajectory, including its dry tail, before averaging across
// days.
struct WeatherClimate {
  static constexpr int steps = 1980;
  struct Sample {
    Forecast forecast;
    DustFront front;
    V3 sun;
  };
  std::vector<Sample> samples;
  explicit WeatherClimate(const MoistureSource &source = {}) {
    samples.reserve(steps);
    for (int i = 0; i < steps; i++) {
      double t = (i + .5) * 600.;
      samples.push_back({forecastAt(t, source), dustFront(t), sunDirection(t)});
    }
  }
  std::array<float, 4> at(V3 up, float wet, float dry) const {
    field::vec3 d{up.x, up.y, up.z}, x{}, total{};
    float humiditySum = 0;
    for (const auto &s : samples) {
      const auto &f = s.front;
      float fp = weathering::math::weatherFootprint(
          d, {f.center.x, f.center.y, f.center.z},
          {f.wind.x, f.wind.y, f.wind.z}, f.strength);
      float rain = localRain(up * radius, s.forecast);
      float humidity = weatherHumidity(wet, dry, s.forecast);
      humiditySum += humidity;
      float speed = geology::mix(4.5f + 5.5f * dry, 9.f + 16.f * fp,
                                 geology::ease(0, .05f, fp));
      auto r = weathering::math::weatherRates(
          fp, rain, humidity, std::max(0.f, dot(up, s.sun)), speed, 0, 0, 1, 0);
      auto next = weathering::math::weatherAdvance(x, r, 600.f);
      total = total + (x + next) * .5f;
      x = next;
    }
    total = total * (1.f / steps);
    return {total.x, total.y, total.z, humiditySum / steps};
  }
};
} // namespace planet
