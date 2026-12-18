#pragma once
#include "planet_ocean_optics.hpp"
#include "planet_weather_model.hpp"
#include "planet_tides.hpp"
#include <complex>
#include <map>
#include <set>
#include <unordered_map>

namespace planet::ocean {
constexpr int side = 256, bands = 4, variants = 3;
constexpr std::array<double, 4> domains{2048., 557., 131., 6.1};
constexpr double chop = .82;
using Complex = std::complex<double>;
struct ModeFilter {
  Complex incrementX{}, incrementY{};
  double step = 1., gain = 1.;
};
struct Mode {
  int band, ix, iy;
  double kx, ky, omega, amplitude, phase;
  std::array<ModeFilter, 2> filter{};
};
// A GPU mip texel averages a block of original FFT samples. A Fourier
// mode averaged over M bins has the Dirichlet-kernel gain below. Evaluating
// those four neighbors and bilinearly interpolating them reproduces the
// linearly filtered GPU field without keeping a CPU texture or reading GL.
struct BandFilter {
  int first = 0;
  double blend = 0.;
};
inline BandFilter bandFilter(int b) {
  double lod = std::max(0., std::log2(.5 * side / domains[b]));
  return {int(lod), lod - std::floor(lod)};
}
inline void prepareFilter(Mode &m) {
  auto lod = bandFilter(m.band);
  double texel = domains[m.band] / side;
  for (int j = 0; j < 2; ++j) {
    int count = 1 << (lod.first + j);
    double step = count * texel;
    auto gain = [&](double k) {
      return k == 0
                 ? 1.
                 : std::sin(.5 * k * step) / (count * std::sin(.5 * k * texel));
    };
    m.filter[j] = {std::polar(1., m.kx * step) - 1.,
                   std::polar(1., m.ky * step) - 1., step,
                   gain(m.kx) * gain(m.ky)};
  }
}
inline double random01(unsigned key) {
  return (geology::hash(key ^ world.detailSeed) + .5) / 4294967296.;
}
inline double taper(double x) {
  return .5 - .5 * std::cos(pi * std::clamp(x, 0., 1.));
}
inline double window(int band, double wavelength) {
  constexpr double low[] = {96, 24, 4, .10}, high[] = {110, 28, 6.1, .14};
  double enter = taper((wavelength - low[band]) / (high[band] - low[band]));
  double leave = band ? taper((wavelength - low[band - 1]) /
                              (high[band - 1] - low[band - 1]))
                      : taper((wavelength - 470.) / 42.);
  return enter * (1. - leave);
}
// Importance-sample the discrete directional JONSWAP density. A compact
// quadrature lets physics evaluate the complete energetic spectrum per chart.
// Each chosen mode retains its signed bin, frequency and Gaussian phase.
inline std::vector<Mode> spectrum(unsigned variant) {
  std::vector<Mode> out;
  constexpr int count[]{38, 38, 26, 26};
  constexpr double peakLength[]{204, 58, 13, 1.65}, hs[]{7.2, 2.9, .70, .085};
  for (int b = 0; b < bands; ++b) {
    struct Candidate {
      Mode mode;
      double rank;
    };
    std::vector<Candidate> candidates;
    double dk = 2 * pi / domains[b],
           peak = std::sqrt(planet::world.seed.surfaceGravity * 2 * pi / peakLength[b]);
    for (int y = -127; y <= 127; ++y)
      for (int x = -127; x <= 127; ++x) {
        if (!x && !y)
          continue;
        double k = dk * std::hypot(x, y), wavelength = 2 * pi / k,
               weight = window(b, wavelength);
        if (weight <= 0)
          continue;
        double kh = k * 100., dispersion = planet::world.seed.surfaceGravity * k + .000072 * k * k * k;
        double th = std::tanh(kh), w = std::sqrt(dispersion * th);
        double dw = ((planet::world.seed.surfaceGravity + .000216 * k * k) * th +
                     100. * dispersion * (1. - th * th)) /
                    (2 * w);
        double r = (w - peak) / (peak * (w < peak ? .07 : .09));
        double heading = std::atan2(y, x) - .27 * b - .18 * variant;
        double spread =
            std::pow(std::abs(std::cos(.5 * heading)), b < 2 ? 12. : 5.);
        double tma =
            th * th / (1. + (kh < 25. ? 2. * kh / std::sinh(2. * kh) : 0.));
        double power = weight * spread * std::pow(w, -5.) *
                       std::exp(-1.25 * std::pow(peak / w, 4.)) *
                       std::pow(3.3, std::exp(-.5 * r * r)) * dw / k * dk * dk *
                       tma;
        unsigned id =
            unsigned((y + 128) * 256 + x + 128 + (b + 4 * variant) * 65536);
        if (power < 1.e-19)
          continue;
        // A rare centimetric wave sampled by height alone would receive
        // the same amplitude as a metre wave and dominate the optical slope.
        // Importance-sample the short bands by slope too and divide out
        // the proposal density before normalizing their height variance.
        double relativeK = k * peakLength[b] / (2 * pi);
        double proposal = b < 2 ? 1. : 1. + relativeK * relativeK;
        double rank = -std::log(random01(id + 19733)) / (power * proposal);
        double magnitude =
            std::sqrt(-2. * std::log(random01(id + 971231)) / proposal);
        candidates.push_back({{b, x, y, dk * x, dk * y, w, magnitude,
                               2 * pi * random01(id + 12437)},
                              rank});
      }
    std::partial_sort(
        candidates.begin(), candidates.begin() + count[b], candidates.end(),
        [](const auto &a, const auto &b) { return a.rank < b.rank; });
    double variance = 0.;
    for (int i = 0; i < count[b]; ++i)
      variance += .5 * std::pow(candidates[i].mode.amplitude, 2);
    for (int i = 0; i < count[b]; ++i) {
      auto m = candidates[i].mode;
      m.amplitude *= hs[b] / (4. * std::sqrt(variance));
      prepareFilter(m);
      out.push_back(m);
    }
  }
  return out;
}
struct Chart {
  std::array<float, 4> center, east, north; // radius, phase origin X/Y in w
};
struct Charts {
  static constexpr int resolution = 96;
  std::vector<Chart> charts;
  std::vector<std::array<int, 2>> bins;
  std::vector<int> ids;
  Charts() {
    constexpr int frequency = 80;
    const double p = (1. + std::sqrt(5.)) * .5;
    Axis v[] = {{-1, p, 0}, {1, p, 0}, {-1, -p, 0}, {1, -p, 0},
                {0, -1, p}, {0, 1, p}, {0, -1, -p}, {0, 1, -p},
                {p, 0, -1}, {p, 0, 1}, {-p, 0, -1}, {-p, 0, 1}};
    for (auto &a : v)
      a = normalized(a);
    std::set<std::array<int, 3>> seen;
    std::vector<std::vector<int>> lists(6 * resolution * resolution);
    for (int a = 0; a < 12; ++a)
      for (int b = a + 1; b < 12; ++b)
        for (int c = b + 1; c < 12; ++c) {
          if (std::min({inner(v[a], v[b]), inner(v[b], v[c]),
                        inner(v[c], v[a])}) < .4)
            continue;
          for (int j = 0; j <= frequency; ++j)
            for (int i = 0; i <= frequency - j; ++i) {
              Axis q = (v[a] * double(frequency - i - j) + v[b] * double(i) +
                        v[c] * double(j)) *
                       (1. / frequency);
              Axis n = normalized(q);
              if (!seen.insert({int(std::round(n.x * 1.e7)),
                                int(std::round(n.y * 1.e7)),
                                int(std::round(n.z * 1.e7))})
                       .second)
                continue;
              int id = int(charts.size());
              double support =
                  radius * 1.05 / (frequency * std::sqrt(inner(q, q)));
              Axis e = normalized(wedge(
                       std::abs(n.z) < .9 ? Axis{0, 0, 1} : Axis{0, 1, 0}, n)),
                   t = wedge(n, e);
              double angle = (random01(id + 7523) - .5) * 1.25;
              Axis ex = e * std::cos(angle) + t * std::sin(angle),
                   ey = wedge(n, ex);
              charts.push_back(
                  {{float(n.x), float(n.y), float(n.z), float(support)},
                   {float(ex.x), float(ex.y), float(ex.z),
                    float(1900. * random01(id + 1673))},
                   {float(ey.x), float(ey.y), float(ey.z),
                    float(1900. * random01(id + 3826))}});
              double z[] = {n.x, -n.x, n.y, -n.y, n.z, -n.z};
              double u[] = {-n.z, n.z, n.x, n.x, n.x, -n.x},
                     w[] = {-n.y, -n.y, n.z, -n.z, -n.y, -n.y};
              for (int f = 0; f < 6; ++f) {
                double margin = support / radius;
                if (z[f] + margin < .57)
                  continue;
                double padding = 2.1 * margin / (z[f] - margin);
                auto idx = [](double x) {
                  return std::clamp(int(std::floor((x + 1) * resolution * .5)),
                                    0, resolution - 1);
                };
                double x = u[f] / z[f], y = w[f] / z[f];
                if (std::max(std::abs(x), std::abs(y)) > 1. + padding)
                  continue;
                for (int by = idx(y - padding); by <= idx(y + padding); ++by)
                  for (int bx = idx(x - padding); bx <= idx(x + padding); ++bx)
                    lists[(f * resolution + by) * resolution + bx].push_back(
                        id);
              }
            }
        }
    for (auto &list : lists) {
      bins.push_back({int(ids.size()), int(list.size())});
      ids.insert(ids.end(), list.begin(), list.end());
    }
  }
  std::array<int, 2> bin(Axis n) const {
    auto uv = cubePoint(n.render());
    auto index = [](double x) {
      return std::clamp(int((x + 1) * resolution * .5), 0, resolution - 1);
    };
    return bins[(uv.face * resolution + index(uv.v)) * resolution +
                index(uv.u)];
  }
};
inline const Charts &atlas() {
  static const Charts a;
  return a;
}
inline const auto &modes() {
  static const std::array<std::vector<Mode>, variants> bank{
      spectrum(0), spectrum(1), spectrum(2)};
  return bank;
}
// Fetch is fixed by the coastline and the wind bearing. Cache the five-ray
// integral per chart and heading sector, including short fetch against land.
class SeaState {
  const Geography &world;
  mutable std::unordered_map<unsigned, float> fetchCache;
  mutable std::vector<std::array<float, 2>> gains;
  mutable double lastTick = -1e30;
  float fetch(int id, int sector, V3 n, V3 e, V3 t) const {
    unsigned key = unsigned(id) * 16u + unsigned(sector & 15);
    auto old = fetchCache.find(key);
    if (old != fetchCache.end())
      return old->second;
    float total = 0;
    for (int ray = -2; ray <= 2; ++ray) {
      double a = (sector & 15) * pi / 8. + ray * (12.5 * pi / 180.);
      V3 upwind = e * float(-std::cos(a)) + t * float(-std::sin(a));
      for (int step = 1; step <= 60; ++step) {
        double d = step * 5000. / radius;
        if (world.sample(n * float(std::cos(d)) + upwind * float(std::sin(d)))
                .h >= 0)
          break;
        total += 1000.f;
      }
    }
    return fetchCache.emplace(key, total).first->second;
  }
  float energy(int id, double at) const {
    const auto &c = atlas().charts[id].center;
    V3 n{c[0], c[1], c[2]}, e = unit(cross({0, 0, 1}, n)), t = cross(n, e);
    // A quadrature of the preceding wind history retains swell energy after
    // the front passes, and is deterministic on arbitrary clock seeks.
    float swell = 2.f + 3.8f * geology::ease(12.f, 200.f, -world.sample(n).h);
    if (planet::world.seed.stormIntensity != 1.f)
      swell *= std::clamp(.55f + .45f * planet::world.seed.stormIntensity, .35f, 1.85f);
    float energy = 0.f;
    for (int j = 0; j < 3; ++j) {
      V3 w = surfaceWind(n, at - 90. * j);
      float u = std::sqrt(dot(w, w)), hs = swell;
      if (u > 9.f) {
        double sector = std::atan2(dot(w, t), dot(w, e)) * 8. / pi;
        int k = int(std::floor(sector));
        float a = fetch(id, k, n, e, t), b = fetch(id, k + 1, n, e, t);
        double x = planet::world.seed.surfaceGravity * (a + (b - a) * (sector - k)) / (u * u);
        double windSea =
            .283 * u * u / planet::world.seed.surfaceGravity * std::tanh(.0125 * std::pow(x, .42));
        double cap = planet::world.seed.stormIntensity != 1.f
                         ? 11.7 * std::clamp(double(planet::world.seed.stormIntensity), 1., 1.85)
                         : 11.7;
        hs = float(std::min(cap, std::hypot(swell, windSea)));
      }
      energy += hs * hs * (j == 0 ? .54f : j == 1 ? .30f : .16f);
    }
    return energy;
  }

public:
  explicit SeaState(const Geography &g)
      : world(g), gains(atlas().charts.size()) {}
  const auto &interval(double time) const {
    double tick = std::floor(time / 30.) * 30.;
    if (tick != lastTick) {
      for (size_t i = 0; i < gains.size(); ++i) {
        float a = tick == lastTick + 30. ? gains[i][1] : energy(int(i), tick);
        gains[i] = {a, energy(int(i), tick + 30.)};
      }
      lastTick = tick;
    }
    return gains;
  }
  float gain(int id, double time) const {
    auto g = interval(time)[id];
    float f = float(time / 30. - std::floor(time / 30.));
    return std::sqrt(g[0] + f * (g[1] - g[0])) / 7.795f;
  }
};

// One localized group travels through a storm quadrant each event. The clock,
// not the camera, chooses its position and phases. Gaussian carriers have
// negligible DC (<1e-50 here); subtract the analytic mean in each mode.
struct Packet {
  static constexpr double proofTime = 2000.;
  Axis origin, along, across;
  float age;
  std::array<field::vec4, 10> modes;
  explicit Packet(double time) {
    double event = std::floor((time - proofTime) / 256. + .5);
    double focus = proofTime + 256. * event;
    age = float(time - focus);
    V3 c = vortexCenter(3, focus), e = unit(cross({0, 0, 1}, c));
    double bearing = 10. * pi / 18. + .4 * std::sin(event * 2.39);
    origin = normalized(axis(c + (e * float(std::cos(bearing)) +
                                  cross(c, e) * float(std::sin(bearing))) *
                                     (.32f * vortices[3].radiusKm / AirColumn::seaRadius)));
    along = normalized(axis(surfaceWind(origin.render(), focus)));
    along = normalized(along - origin * inner(along, origin));
    across = wedge(origin, along);
    for (unsigned i = 0; i < modes.size(); ++i) {
      double turn = (random01(i + 1871) - .5) * .60;
      double k = 2. * pi / (118. + 60. * random01(i + 5192));
      modes[i] = {float(k * std::cos(turn)), float(k * std::sin(turn)),
                  float(std::sqrt(planet::world.seed.surfaceGravity * k)), 1.28f};
    }
  }
};
#define PACKET_MODE_BODY                                                       \
  float dx = x - WORLD_PACKET_SPEED * age;                                     \
  float env = exp(-dx * dx / 115200.f - y * y / 156800.f);                     \
  float life = clamp(1.f - age * age / 2304.f, 0.f, 1.f);                      \
  float w = m.w * env * life * life;                                           \
  float phase = m.x * x + m.y * y - m.z * age;                                 \
  float co = cos(phase), si = sin(phase);                                      \
  float dc = exp(-28800.f * m.x * m.x - 39200.f * m.y * m.y) *                 \
             cos((m.x * WORLD_PACKET_SPEED - m.z) * age);                      \
  float h = w * (co - dc), shift = -.95f * w * si;                             \
  return vec4(h, shift, w * si * m.z, w * co * m.z);
namespace packetMath {
using namespace planet::field;
inline const float &WORLD_PACKET_SPEED = planet::world.packetSpeed;
inline vec4 mode(float x, float y, float age, vec4 m) { PACKET_MODE_BODY }
} // namespace packetMath
#define OCEAN_STRING_INNER(...) #__VA_ARGS__
#define OCEAN_STRING(...) OCEAN_STRING_INNER(__VA_ARGS__)
inline constexpr char packetModeGLSL[] =
    "vec4 packetMode(float x,float y,float age,vec4 m){" OCEAN_STRING(
        PACKET_MODE_BODY) "}";
#undef OCEAN_STRING
#undef OCEAN_STRING_INNER
#undef PACKET_MODE_BODY
struct Field {
  double height = 0;
  Axis offset{}, velocity{};
  // Derivatives of the displaced position relative to the spherical datum.
  Axis du{}, dv{};
};
// Second-tap rotation per band and the blend lattice, shared with the GLSL
// oceanSurface in planet_ocean_shaders.hpp.
constexpr std::array<double, 4> tapAngle{.31, -.37, .43, -.29};
constexpr double tapShiftX = .371, tapShiftY = .613, blendLattice = .71;
inline double latticeValue(int x, int y, unsigned seed) {
  return double(geology::hash(uint32_t(x) * 73856093u ^ uint32_t(y) * 19349663u ^
                              seed * 83492791u) >>
                8u) *
         (1. / 16777216.);
}
// Quintic value noise in [0,1] with its gradient, as blendNoise in GLSL.
inline std::array<double, 3> blendNoise(double px, double py, unsigned seed) {
  double ix = std::floor(px), iy = std::floor(py), fx = px - ix, fy = py - iy;
  auto ease = [](double f) { return f * f * f * (f * (f * 6. - 15.) + 10.); };
  auto slope = [](double f) { return 30. * f * f * (f - 1.) * (f - 1.); };
  double ux = ease(fx), uy = ease(fy);
  int cx = int(ix), cy = int(iy);
  double a = latticeValue(cx, cy, seed), b = latticeValue(cx + 1, cy, seed),
         d = latticeValue(cx, cy + 1, seed),
         e = latticeValue(cx + 1, cy + 1, seed);
  double k = a - b - d + e;
  return {a + (b - a) * ux + (d - a) * uy + k * ux * uy,
          slope(fx) * (b - a + k * uy), slope(fy) * (d - a + k * ux)};
}
// One band of one variant, evaluated like the filtered GPU texture at
// texture coordinates (u, v). Gradients are per metre of (u, v).
struct BandSum {
  double h = 0., ox = 0., oy = 0., vx = 0., vy = 0., vz = 0.;
  double hx = 0., hy = 0., xx = 0., xy = 0., yx = 0., yy = 0.;
};
// Linear orbital profiles at depth below the moving interface. Both ratios
// stay finite in the abyss and vertical velocity vanishes on the shelf bed.
inline std::array<double, 2> orbitalProfile(double k, double depth,
                                            double bedDepth) {
  if (depth <= 0.)
    return {1., 1.};
  const double d = std::max(.01, bedDepth), z = std::min(d, depth);
  double down = std::exp(-k * z), echo = std::exp(-k * (2. * d - z));
  double base = std::exp(-2. * k * d);
  return {(down + echo) / (1. + base),
          (down - echo) / (-std::expm1(-2. * k * d))};
}
inline BandSum bandSum(const std::vector<Mode> &bank, int band, double u,
                       double v, double time, bool derivatives,
                       double depth = 0., double bedDepth = 1.e5) {
  struct Footprint {
    double x, y, fx, fy, weight;
  };
  Footprint footprint[2]{};
  auto lod = bandFilter(band);
  double texel = domains[band] / side;
  for (int j = 0; j < 2; ++j) {
    double step = texel * double(1 << (lod.first + j));
    double ix = (u + .5 * texel) / step - .5, iy = (v + .5 * texel) / step - .5;
    double fx = ix - std::floor(ix), fy = iy - std::floor(iy);
    footprint[j] = {u - fx * step, v - fy * step, fx, fy,
                    j ? lod.blend : 1. - lod.blend};
  }
  BandSum r;
  for (const auto &m : bank) {
    if (m.band != band)
      continue;
    Complex signal{}, gradientX{}, gradientY{};
    for (int j = 0; j < 2; ++j) {
      const auto &fp = footprint[j];
      if (fp.weight == 0.)
        continue;
      const auto &kernel = m.filter[j];
      double phase = m.kx * fp.x + m.ky * fp.y + m.phase - m.omega * time;
      Complex origin =
          std::polar(1., phase) * (m.amplitude * fp.weight * kernel.gain);
      Complex sx = 1. + kernel.incrementX * fp.fx,
              sy = 1. + kernel.incrementY * fp.fy;
      signal += origin * sx * sy;
      if (derivatives) {
        gradientX += origin * kernel.incrementX * sy / kernel.step;
        gradientY += origin * sx * kernel.incrementY / kernel.step;
      }
    }
    double co = signal.real(), si = signal.imag();
    double invK = 1. / std::sqrt(m.kx * m.kx + m.ky * m.ky);
    double sx = m.kx * invK, sy = m.ky * invK;
    r.h += co;
    r.ox -= chop * sx * si;
    r.oy -= chop * sy * si;
    auto profile = orbitalProfile(1. / invK, depth, bedDepth);
    r.vx += sx * co * m.omega * profile[0];
    r.vy += sy * co * m.omega * profile[0];
    r.vz += si * m.omega * profile[1];
    if (derivatives) {
      r.hx += gradientX.real();
      r.hy += gradientY.real();
      r.xx -= chop * sx * gradientX.imag();
      r.xy -= chop * sx * gradientY.imag();
      r.yx -= chop * sy * gradientX.imag();
      r.yy -= chop * sy * gradientY.imag();
    }
  }
  return r;
}
// The two filtered FFT levels are piecewise bilinear on a common half-texel
// lattice. Nearby lens vertices share almost all their spectral evaluations.
class LensBandCache {
  std::map<std::array<int, 4>, BandSum> corners;
  double time;

public:
  explicit LensBandCache(double time) : time(time) {}
  BandSum sample(int variant, int band, double u, double v) {
    double texel = domains[band] / side;
    double step = .5 * texel * (1 << bandFilter(band).first);
    double x = (u + .5 * texel) / step, y = (v + .5 * texel) / step;
    int ix = int(std::floor(x)), iy = int(std::floor(y));
    double fx = x - ix, fy = y - iy;
    BandSum result;
    for (int j = 0; j < 2; ++j)
      for (int i = 0; i < 2; ++i) {
        auto [entry, inserted] =
            corners.try_emplace({variant, band, ix + i, iy + j});
        if (inserted)
          entry->second =
              bandSum(modes()[variant], band, (ix + i) * step - .5 * texel,
                      (iy + j) * step - .5 * texel, time, false);
        const auto &s = entry->second;
        double w = (i ? fx : 1. - fx) * (j ? fy : 1. - fy);
        result.h += s.h * w;
        result.ox += s.ox * w;
        result.oy += s.oy * w;
        result.vx += s.vx * w;
        result.vy += s.vy * w;
        result.vz += s.vz * w;
      }
    return result;
  }
};
inline Field field(Axis n, double time, Axis tangent = {}, Axis bitangent = {},
                   int band = -1, const SeaState *sea = nullptr,
                   const Packet *packet = nullptr,
                   LensBandCache *lensCache = nullptr, Axis shore = {},
                   float shiftM = 0.f, float kRatio = 1.f, double depth = 0.,
                   double bedDepth = 1.e5) {
  Field f;
  const Charts &a = atlas();
  auto bin = a.bin(n);
  bool derivatives = inner(tangent, tangent) > .5;
  double sum = 0., normU = 0., normV = 0., energy = 0.;
  for (int k = bin[0]; k < bin[0] + bin[1]; ++k) {
    int id = a.ids[k];
    auto &c = a.charts[id];
    auto ax = [](const auto &v) { return Axis{v[0], v[1], v[2]}; };
    Axis delta = (n - ax(c.center)) * radius;
    double invR2 = 1. / (double(c.center[3]) * c.center[3]);
    double r2 = inner(delta, delta) * invR2;
    if (r2 >= 1.)
      continue;
    double wt = (1. - r2) * (1. - r2);
    double arc2 = inner(delta, delta) / (radius * double(radius));
    double scale = 1. + arc2 / 6. + arc2 * arc2 / 30.;
    Axis e = ax(c.east), t = ax(c.north);
    double x = inner(delta, e) * scale + c.east[3],
           y = inner(delta, t) * scale + c.north[3];
    double p = .0031 * y + .0007 * x, q = .0037 * x - .0009 * y;
    double u = x + 2.8 * std::sin(p), v = y + 2.3 * std::sin(q);
    Axis dx = e - n * inner(e, n), dy = t - n * inner(t, n);
    BandSum total;
    for (int b = 0; b < bands; ++b) {
      if (band >= 0 && b != band)
        continue;
      double lattice = blendLattice * domains[b];
      auto mixer = blendNoise(u / lattice, v / lattice, unsigned(id * 4 + b));
      double ramp = std::clamp(2. * mixer[0] - .5, 0., 1.);
      double angle = .5 * pi * ramp * ramp * (3. - 2. * ramp),
             rate = .5 * pi * 12. * ramp * (1. - ramp) / lattice;
      double gx = rate * mixer[1], gy = rate * mixer[2];
      for (int tap = 0; tap < 2; ++tap) {
        double turn = tap ? tapAngle[b] : 0., cs = std::cos(turn),
               sn = std::sin(turn);
        // Texture coordinates rot * (u, v) + shift; vectors come back with
        // the transpose.
        double tu = cs * u - sn * v + (tap ? domains[b] * tapShiftX : 0.),
               tv = sn * u + cs * v + (tap ? domains[b] * tapShiftY : 0.);
        double weight = tap ? std::sin(angle) : std::cos(angle);
        double wx = (tap ? std::cos(angle) : -std::sin(angle)) * gx,
               wy = (tap ? std::cos(angle) : -std::sin(angle)) * gy;
        if (std::abs(weight) < 1.e-5 && wx * wx + wy * wy < 1.e-20)
          continue;
        int variant = (id + tap) % variants;
        if (shiftM > 0.f) {
          double bearing = .27 * b + .18 * variant;
          Axis dir = dx * std::cos(bearing - turn) + dy * std::sin(bearing - turn);
          float phase = field::coastalRayPhase(float(inner(dir, shore)), kRatio, shiftM);
          tu += std::cos(bearing) * phase;
          tv += std::sin(bearing) * phase;
        }
        auto s = lensCache && !derivatives
                     ? lensCache->sample(variant, b, tu, tv)
                     : bandSum(modes()[variant], b, tu, tv, time, derivatives,
                               depth, bedDepth);
        auto back = [&](double ax_, double ay_, double &bx, double &by) {
          bx = cs * ax_ + sn * ay_;
          by = -sn * ax_ + cs * ay_;
        };
        double ox, oy, vx, vy, hx, hy;
        back(s.ox, s.oy, ox, oy);
        back(s.vx, s.vy, vx, vy);
        back(s.hx, s.hy, hx, hy);
        total.h += weight * s.h;
        total.ox += weight * ox;
        total.oy += weight * oy;
        total.vx += weight * vx;
        total.vy += weight * vy;
        total.vz += weight * s.vz;
        if (derivatives) {
          total.hx += weight * hx + s.h * wx;
          total.hy += weight * hy + s.h * wy;
          // back * M * rot, with M columns d/dtu and d/dtv of (ox, oy).
          double m00 = s.xx, m01 = s.xy, m10 = s.yx, m11 = s.yy;
          double r00 = cs * m00 + sn * m10, r01 = cs * m01 + sn * m11,
                 r10 = -sn * m00 + cs * m10, r11 = -sn * m01 + cs * m11;
          double xx = r00 * cs + r01 * sn, xy = -r00 * sn + r01 * cs,
                 yx = r10 * cs + r11 * sn, yy = -r10 * sn + r11 * cs;
          total.xx += weight * xx + ox * wx;
          total.xy += weight * xy + ox * wy;
          total.yx += weight * yx + oy * wx;
          total.yy += weight * yy + oy * wy;
        }
      }
    }
    // Sea state scales the blended surface, not the chart weights. A chart
    // that outweighed its neighbours would print its own tile.
    double gain = sea ? sea->gain(id, time) : 1.;
    energy += wt * wt * gain * gain;
    double h = total.h, ox = total.ox, oy = total.oy;
    double hx = total.hx, hy = total.hy, xx = total.xx, xy = total.xy,
           yx = total.yx, yy = total.yy;
    Axis offset = dx * ox + dy * oy;
    f.height += wt * h;
    f.offset = f.offset + offset * wt;
    f.velocity = f.velocity +
                 (dx * total.vx + dy * total.vy + n * total.vz) * wt;
    sum += wt * wt;
    if (derivatives) {
      Axis origin = offset + n * h;
      double bendX = 2.8 * std::cos(p), bendY = 2.3 * std::cos(q);
      auto derivative = [&](Axis along, double &norm) {
        double ds = inner(delta, along) * (1. / 3. + 2. * arc2 / 15.) /
                    (radius * double(radius));
        double a = (inner(e, along) * scale + inner(delta, e) * ds);
        double b = (inner(t, along) * scale + inner(delta, t) * ds);
        double du = a + bendX * (.0031 * b + .0007 * a),
               dv = b + bendY * (.0037 * a - .0009 * b);
        double dw = -4. * (1. - r2) * inner(delta, along) * invR2;
        norm += wt * dw;
        return origin * dw +
               (n * (hx * du + hy * dv) + dx * (xx * du + xy * dv) +
                dy * (yx * du + yy * dv)) *
                   wt;
      };
      f.du = f.du + derivative(tangent, normU);
      f.dv = f.dv + derivative(bitangent, normV);
    }
  }
  double norm = 1. / std::sqrt(std::max(sum, 1.e-20));
  f.height *= norm;
  f.offset = f.offset * norm;
  f.velocity = f.velocity * norm;
  Axis displacement = f.offset + n * f.height;
  if (derivatives) {
    f.du = f.du * norm - displacement * (normU * norm * norm);
    f.dv = f.dv * norm - displacement * (normV * norm * norm);
  }
  if (sea) {
    double scale = std::sqrt(energy) * norm;
    f.height *= scale;
    f.offset = f.offset * scale;
    f.velocity = f.velocity * scale;
    f.du = f.du * scale;
    f.dv = f.dv * scale;
  }
  if (packet && std::abs(packet->age) < 48 &&
      inner(n, packet->origin) > .99999 && band <= 0) {
    Axis delta = (n - packet->origin) * radius;
    float x = float(inner(delta, packet->along)),
          y = float(inner(delta, packet->across));
    auto displaced = [&](float a, float b, Axis *velocity) {
      Axis result{};
      for (auto m : packet->modes) {
        Axis dir = (packet->along * m.x + packet->across * m.y) *
                   (1. / std::hypot(m.x, m.y));
        float phase = shiftM > 0.f
                          ? field::coastalRayPhase(float(inner(dir, shore)), kRatio, shiftM)
                          : 0.f;
        float along = phase / std::hypot(m.x, m.y);
        auto v = packetMath::mode(a + along * m.x, b + along * m.y, packet->age, m);
        result = result + n * v.x + dir * v.y;
        if (velocity) {
          auto profile = orbitalProfile(std::hypot(m.x, m.y), depth, bedDepth);
          *velocity =
              *velocity + n * (v.z * profile[1]) + dir * (v.w * profile[0]);
        }
      }
      return result;
    };
    Axis add = displaced(x, y, &f.velocity);
    double dh = inner(add, n);
    f.height += dh;
    f.offset = f.offset + add - n * dh;
    if (derivatives) {
      auto slope = [&](Axis dir) {
        float a = .125f * float(inner(dir, packet->along)),
              b = .125f * float(inner(dir, packet->across));
        return (displaced(x + a, y + b, nullptr) -
                displaced(x - a, y - b, nullptr)) *
               4.;
      };
      f.du = f.du + slope(tangent);
      f.dv = f.dv + slope(bitangent);
    }
  }
  return f;
}
} // namespace planet::ocean

namespace planet {
// Brackwater draws and simulates its own surveyed reaches. The connected
// coast graph includes adjacent beach cells. A configured inlet also owns
// both sides of its mouth, which the coarse graph can resolve as a lake.
inline bool oceanTidalColumn(Axis up, const Geography &geography,
                             const tides::TideField &field) {
  if (field.system().moons.empty() || field.system().gain == 0)
    return false;
  const auto d = up.render();
  if (d.y > .99f &&
      std::max(std::abs(d.x), std::abs(d.z)) * radius < 15384.f * d.y)
    return false;
  if (geography.connectedCoast(d))
    return true;
  for (const auto &basin : field.system().basins) {
    Axis offset = (up - basin.frameOrigin) * double(radius);
    if (inner(offset, offset) < basin.regionRadiusM * basin.regionRadiusM)
      return true;
  }
  return false;
}

struct OceanSample {
  double height;
  Axis normal, velocity, material;
  double exposure;
  double tideOffset = 0.;
};
inline OceanSample invertOcean(Axis posD, double time, double exposure,
                               const ocean::SeaState *sea = nullptr) {
  const ocean::Packet packet(time);
  Axis target = normalized(posD), q = target;
  Axis e = normalized(
           wedge(std::abs(q.z) < .9 ? Axis{0, 0, 1} : Axis{0, 1, 0}, q)),
       t = wedge(q, e);

  ocean::Field f;
  Axis du{}, dv{};
  for (int iter = 0; iter < 7; ++iter) {
    f = ocean::field(q, time, e, t, -1, sea, sea ? &packet : nullptr);
    du = e + f.du * exposure;
    dv = t + f.dv * exposure;
    Axis error = (q - target) * radius + (q * f.height + f.offset) * exposure;
    double x = inner(error, e), y = inner(error, t);
    if (std::hypot(x, y) < .000005 || iter == 6)
      break;
    double a = inner(du, e), b = inner(dv, e), c = inner(du, t),
           d = inner(dv, t);
    double det = std::max(.14, a * d - b * c);
    Axis correction = (e * (d * x - b * y) + t * (a * y - c * x)) * (1. / det);
    q = normalized(
        q -
        correction *
            (std::min(1., 4. / std::max(.001, std::sqrt(inner(correction,
                                                              correction)))) /
             radius));
  }
  Axis displaced = q * (radius + f.height * exposure) + f.offset * exposure;
  return {inner(displaced - target * radius, target), normalized(wedge(du, dv)),
          f.velocity * exposure, q, exposure};
}
// The two-argument query is the offshore incident field. The scene overload
// applies the same coastal exposure atlas as the rendered carrier.
inline OceanSample sampleOcean(Axis posD, double time) {
  return invertOcean(posD, time, 1.);
}
inline float oceanExposure(V3 n, const Geography &geography,
                           float level = 0.f) {
  auto p = geography.sample(n);
  float river = p.wet * geology::ease(.990f, .998f, dot(n, jungleRegion()));
  float mineral = p.belt * geology::ease(.93f, .99f, dot(n, mountainRegion()));
  return geology::ease(0.f, .5f, level - p.h) *
         (1.f - .95f * std::max(river, mineral));
}
inline OceanSample sampleOcean(Axis posD, double time,
                               const Geography &geography,
                               const ocean::SeaState *sea = nullptr,
                               const tides::TideField *tides = nullptr) {
  Axis up = normalized(posD);
  tides::TideField::Sample lunar{};
  if (tides && oceanTidalColumn(up, geography, *tides))
    lunar = tides->tide(up, time);
  float exposure = oceanExposure(up.render(), geography, float(lunar.offsetM));
  auto sample = invertOcean(posD, time, exposure, sea);

  float depth = float(lunar.offsetM) - geography.elevation(up);
  if (depth < 25.f && exposure > 0. && geography.connectedCoast(up.render())) {
    // Nonresident shelf probe. Sample the terrain gradient in the same
    // metric tangent plane used by the coastal incident chart.
    Axis east = normalized(
        wedge(std::abs(up.z) < .9 ? Axis{0, 0, 1} : Axis{0, 1, 0}, up));
    Axis north = wedge(up, east);
    auto grade = [&](Axis axis) {
      return (geography.elevation(normalized(up + axis * (4. / radius))) -
              geography.elevation(normalized(up - axis * (4. / radius)))) /
             8.f;
    };
    float ex = grade(east), ny = grade(north), slope = std::hypot(ex, ny);
    Axis shore = (east * ex + north * ny) * (1. / std::max(1.e-9f, slope));
    float eta = 0.;
    Axis velocity{};
    const ocean::Packet packet(time);
    constexpr float length[]{204.f, 58.f, 13.f, 1.65f};
    for (int b = 0; b < 4; ++b) {
      float k0 = 2.f * float(pi) / length[b], blend = field::coastBlend(depth);
      float k = geology::mix(k0, field::shelfK(k0, depth), blend);
      float shift = field::shelfPhaseShift(k0, depth, slope) * std::min(1.f, slope/.055f);
      auto wave = ocean::field(up, time, {}, {}, b, sea,
                               b == 0 && sea ? &packet : nullptr, nullptr, shore, shift, k/k0);
      float kd = std::min(10.f, k * std::max(.12f, depth)), t = std::tanh(kd);
      float gain = geology::mix(
          1.f,
          std::clamp(1.f / std::sqrt(std::max(.1f, t + kd * (1.f - t * t))),
                     .65f, 1.65f),
          blend);
      eta += float(wave.height) * gain;
      velocity = velocity + wave.velocity * gain;
    }
    sample.height =
        geology::mix(float(sample.height), field::breakerElevation(eta * exposure, depth),
                     field::coastBlend(depth));
    sample.velocity = sample.velocity * (1. - field::coastBlend(depth)) +
                      velocity * (exposure * field::coastBlend(depth));
  }
  sample.tideOffset = lunar.offsetM;
  sample.height += lunar.offsetM;
  sample.velocity =
      sample.velocity + lunar.offshoreCurrent + up * lunar.rateMps;
  return sample;
}
inline OceanSample sampleOcean(Axis posD, double time,
                               const Geography &geography,
                               const tides::TideField &field,
                               const ocean::SeaState *sea = nullptr) {
  return sampleOcean(posD, time, geography, sea, &field);
}
} // namespace planet
