#include "planet_weather_ledger.hpp"
#include "planet_weathering_archive.hpp"
#include <cstring>
#include <iostream>
#include <random>
using namespace planet;
namespace wm = planet::weathering::math;
using Vec = field::vec3;
static int failures = 0;
static void check(const char *name, bool ok) {
  std::cout << (ok ? "PASS " : "FAIL ") << name << '\n';
  failures += !ok;
}
static double error(Vec a, Vec b) {
  return std::max(
      {std::abs(a.x - b.x) * .01f, std::abs(a.y - b.y), std::abs(a.z - b.z)});
}
struct Site {
  float shelter = .56f, enclosure = .75f, sky = .4f, toward = .9f;
};
static wm::WeatherRates rates(const WeatherSegment &s, V3 up,
                              const Site &site) {
  float fp = wm::weatherFootprint(
      {up.x, up.y, up.z}, {s.front[0], s.front[1], s.front[2]},
      {s.wind[0], s.wind[1], s.wind[2]}, s.front[3]);
  float speed = geology::mix(10.f, 9.f + 16.f * fp, geology::ease(0, .05f, fp));
  return wm::weatherRates(fp, s.span[2], s.span[3], s.wind[3], speed,
                          site.shelter, site.enclosure, site.sky, site.toward);
}
static Vec replay(const WeatherLedger &l, V3 up, const Site &site,
                  float step = 1e9f) {
  Vec x{0, .004f, .02f};
  for (int i = 0; i < l.count; i++) {
    auto &s = l.segments()[i];
    auto r = rates(s, up, site);
    for (float t = s.span[0]; t < s.span[1];) {
      float dt = std::min(step, s.span[1] - t);
      x = wm::weatherAdvance(x, r, dt);
      t += dt;
    }
  }
  return x;
}
// Native forecast samples before ledger merging. Replay the actual trajectory
// independently of both the compressed coefficients and the GPU checkpoint.
static Vec nativeReplay(double now, V3 up, Site site) {
  Vec x{0, .004f, .02f};
  for (double t = std::floor(now / 2.) * 2. - WeatherLedger::history;
       t < now;) {
    double tick = std::floor(t / 120.) * 120.;
    double end = std::min(now, tick + 120.);
    Forecast air = forecastAt(tick);
    DustFront f = dustFront(tick);
    WeatherSegment s{{0, float(end - t), localRain(up * radius, air),
                      weatherHumidity(0, 0, air)},
                     {f.center.x, f.center.y, f.center.z, f.strength},
                     {f.wind.x, f.wind.y, f.wind.z,
                      std::max(0.f, dot(up, sunDirection(tick)))}};
    x = wm::weatherAdvance(x, rates(s, up, site), float(end - t));
    t = end;
  }
  return x;
}
static bool archiveRoundTrip() {
  using namespace weathering;
  PlanetVoxels voxels([](Axis) { return 0.; });
  WeatherChart chart({0, 1, 0});
  voxels.addSphere(chart.n, 0, 2);
  voxels.carveSphere(chart.n * radius + chart.u * 400., 0, 2);
  WeatherArchive archive;
  Rect live{-128, -128, 256, 256}, retained{0, -128, 256, 256};
  using Address = std::array<int, 2>;
  std::map<Address, int> written;
  bool ok = true;
  auto value = [](int x, int y) { return uint16_t((y + 10) * 40 + x + 10); };
  auto read = [&](Rect r, WeatherPixels &p) {
    for (int y = r.y; y < r.y + r.h; ++y)
      for (int x = r.x; x < r.x + r.w; ++x) {
        uint16_t v = value(x, y);
        p.state.push_back({v, 71, 83, 92});
        p.checkpoint.push_back({54, v, 98, 17});
        p.drift.push_back({-107, 33});
        p.runoff.push_back({229, 67});
      }
  };
  auto write = [&](uint64_t, const SavedWeather::Patch &patch) {
    Rect r = patch.cells, storage = patch.storage;
    const auto &p = *patch.pixels;
    for (int y = r.y; y < r.y + r.h; ++y)
      for (int x = r.x; x < r.x + r.w; ++x) {
        size_t n = size_t(y - storage.y) * storage.w + x - storage.x;
        ok &= p.state.at(n) == WeatherPixels::Half4{value(x, y), 71, 83, 92} &&
              p.checkpoint.at(n) ==
                  WeatherPixels::Half4{54, value(x, y), 98, 17} &&
              p.drift.at(n) == WeatherPixels::Drift{-107, 33} &&
              p.runoff.at(n) == std::array<uint8_t, 2>{229, 67};
        ++written[{x, y}];
      }
  };
  // A half-evicted edit on the negative side of the torus. Leave with the
  // other half still live, then revisit only one corner before the next roll.
  archive.remember(voxels.edits(), voxels.revision(), chart, 0, live, retained,
                   100, read);
  archive.restore(chart.face, 0, retained, write);
  archive.remember(voxels.edits(), voxels.revision(), chart, 0, retained, {},
                   100, read);
  archive.restore((chart.face + 1) % 6, 0, live, write);
  archive.restore(chart.face, 1, live, write);
  ok &= written.empty();
  archive.restore(chart.face, 0, {-2, -1, 3, 4}, write);
  ok &= written.size() == 12 && !archive.empty();
  archive.restore(chart.face, 0, live, write);
  // 2 m brush plus the 0.625 m voxel halo covers [-6, 6) on each axis.
  ok &= archive.empty() && written.size() == 144;
  for (int y = -6; y < 6; ++y)
    for (int x = -6; x < 6; ++x)
      ok &= written[{x, y}] == 1;
  archive.remember(voxels.edits(), voxels.revision(), chart, 0, live, retained,
                   100, read);
  archive.remember(voxels.edits(), voxels.revision(), chart, 0, retained, {},
                   120, read);
  archive.rewind(100);
  written.clear();
  archive.restore(chart.face, 0, live, write);
  ok &= written.size() == 72 && archive.empty() && written.count({0, 0}) == 0;
  // Undo while away drops the old stamp without leaking into a new edit.
  archive.remember(voxels.edits(), voxels.revision(), chart, 0, live, {}, 120,
                   read);
  voxels.clearLocal(chart.n * radius, 12.);
  voxels.addSphere(chart.n, 0, 2);
  archive.forgetRemoved(voxels.edits());
  return ok && archive.empty();
}
int main(int argc, char **argv) {
  if (argc != 2)
    return 2;
  std::mt19937 gen(4765);
  std::uniform_real_distribution<float> pick(0, 1);
  bool exact = true;
  for (int i = 0; i < 100; i++) {
    float a = .05f + pick(gen), b = i == 0 ? 0 : pick(gen) * .02f,
          dt = 1 + pick(gen) * 400, x = pick(gen);
    double ref = x, h = dt / 10000.;
    for (int n = 0; n < 10000; n++) {
      double k1 = a - b * ref, k2 = a - b * (ref + h * k1 / 2),
             k3 = a - b * (ref + h * k2 / 2), k4 = a - b * (ref + h * k3);
      ref += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6;
    }
    exact &= std::abs(wm::segmentStep(x, a, b, dt) - ref) <= 1e-5 * ref;
  }
  check("SegmentStepIsExact", exact);
  // Patches captured in one frame share device sheets: every rectangle lies
  // on its sheet, none overlaps another, and no sheet outgrows the device.
  auto packsCleanly = [](const std::vector<weathering::Rect> &rects, int maxSide,
                         int rowWidth, size_t sheets) {
    auto packing = weathering::packSheets(rects, maxSide, rowWidth);
    bool ok = packing.places.size() == rects.size() && packing.sizes.size() == sheets;
    for (auto size : packing.sizes)
      ok &= size[0] > 0 && size[1] > 0 && size[0] <= maxSide && size[1] <= maxSide;
    for (size_t i = 0; ok && i < rects.size(); i++) {
      const auto &a = packing.places[i];
      ok &= a.sheet >= 0 && a.sheet < int(packing.sizes.size()) && a.x >= 0 && a.y >= 0;
      if (!ok)
        break;
      ok &= a.x + rects[i].w <= packing.sizes[size_t(a.sheet)][0] &&
            a.y + rects[i].h <= packing.sizes[size_t(a.sheet)][1];
      for (size_t k = 0; k < i; k++) {
        const auto &b = packing.places[k];
        ok &= a.sheet != b.sheet ||
              weathering::overlap({a.x, a.y, rects[i].w, rects[i].h},
                                  {b.x, b.y, rects[k].w, rects[k].h})
                  .empty();
      }
    }
    return ok;
  };
  std::vector<weathering::Rect> leaving;
  for (int i = 0; i < 78; i++) // the coast's edit footprints at the coarsest level
    leaving.push_back({i * 7, -i * 3, 1 + i % 3, 1 + i % 2});
  std::vector<weathering::Rect> mixed{{0, 0, 1, 1}, {5, 250, 7, 3}, {0, 0, 256, 256},
                                      {-40, 9, 256, 1}, {3, 3, 1, 256}, {0, 0, 200, 90},
                                      {0, 0, 256, 256}, {8, 8, 30, 30}};
  std::vector<weathering::Rect> full(40, weathering::Rect{-128, -128, 256, 256});
  bool packed = weathering::packSheets({}, 16384).sizes.empty() &&
                packsCleanly(leaving, 16384, 1024, 1) &&
                packsCleanly(mixed, 16384, 1024, 1) &&
                packsCleanly(mixed, 256, 1024, 6) && // forced onto several sheets
                packsCleanly(full, 2048, 1024, 2) && // rows of four, eight rows a sheet
                packsCleanly(full, 256, 1024, 40);
  check("DeviceSheetsPackWithoutOverlap", packed);
  // A rectangle that crosses the edge of the wrapping field is copied in
  // pieces: together they cover every cell once and each lies inside the
  // field's texels at the cell's wrapped place.
  bool pieces = true;
  for (weathering::Rect cells : {weathering::Rect{3, 4, 5, 6}, weathering::Rect{250, 251, 12, 9},
                                 weathering::Rect{-7, -300, 20, 80}, weathering::Rect{-128, -128, 256, 256},
                                 weathering::Rect{255, 0, 2, 1}, weathering::Rect{10, 10, 0, 5}}) {
    std::map<std::pair<int, int>, int> seen;
    int count = 0;
    weathering::torusPieces(cells, [&](int x, int y, int tx, int ty, int w, int h) {
      ++count;
      pieces &= w > 0 && h > 0 && tx == weathering::torus(x) && ty == weathering::torus(y) &&
                tx + w <= weathering::side && ty + h <= weathering::side;
      for (int j = 0; j < h; j++)
        for (int i = 0; i < w; i++)
          ++seen[{x + i, y + j}];
    });
    pieces &= seen.size() == size_t(std::max(cells.w, 0)) * size_t(std::max(cells.h, 0)) &&
              count <= 4;
    for (const auto &[cell, times] : seen)
      pieces &= times == 1 && cell.first >= cells.x && cell.first < cells.x + cells.w &&
                cell.second >= cells.y && cell.second < cells.y + cells.h;
  }
  check("TorusPiecesCoverEveryCellOnce", pieces);
  V3 up = desertRegion();
  Axis d = axis(up);
  WeatherLedger live, again;
  live.build(18001.1, d);
  again.build(18001.1, d);
  bool deterministic =
      !std::memcmp(&live.block, &again.block, sizeof(live.block));
  again.build(18001.5, d);
  check("LedgerIsDeterministic",
        deterministic && live.count == again.count && live.count <= 64 &&
            !std::memcmp(&live.block, &again.block,
                         live.open * sizeof(WeatherSegment)));
  auto script = WeatherScript::load(argv[1]);
  WeatherLedger l;
  l.build(9600, d, {}, &script);
  auto bulk = replay(l, up, {});
  auto raw = nativeReplay(live.time, up, {});
  auto compressed = replay(live, up, {});
  std::cout << "native " << raw.x << " " << raw.y << " " << raw.z
            << " compressed " << compressed.x << " " << compressed.y << " "
            << compressed.z << "\n";
  check("ReplayEqualsContinuous",
        std::abs(raw.x - compressed.x) < .5f &&
            std::abs(raw.y - compressed.y) < .002f &&
            std::abs(raw.z - compressed.z) < .002f &&
            error(bulk, replay(l, up, {}, .5f)) < .002 &&
            error(replay(live, up, {}), replay(live, up, {}, .5f)) < .002);
  // Carry the checkpoint beyond the storm, then rebuild from a different chart.
  l.build(7800, d, {}, &script);
  auto resident = replay(l, up, {});
  l.build(9600, d, {}, &script);
  auto r = rates(l.segments()[l.open], up, {});
  resident = wm::weatherAdvance(resident, r, 1800);
  l.build(20000, {0, 0, 1}, {}, &script);
  l.build(9600, d, {}, &script);
  check("RevisitReproducesState", error(resident, replay(l, up, {})) < .001);
  check("WindwardBankBeatsLeeward",
        wm::bankHeight(40, 1, .5f) >= 3 * wm::bankHeight(40, 0, .5f));
  l.build(0, d, {}, &script);
  check("CornerBeatsOpenFace",
        wm::bankHeight(40, 1, .75f) >= 1.4f * wm::bankHeight(40, 1, .5f) &&
            replay(l, up, {.3f, .75f, .4f, .9f}).y >=
                replay(l, up, {.3f, .5f, .75f, .9f}).y);
  float height = wm::bankHeight(35, 1, .65f),
        last = wm::bankCover(height, 0, .2f);
  bool monotonic = last == 1;
  for (int i = 1; i < 200; i++) {
    float cover = wm::bankCover(height, i * .01f, .2f);
    monotonic &= cover <= last;
    last = cover;
  }
  check("BankCoverMonotonic", monotonic && last == 0);
  // The face contact is a granular threshold, not a sprayed gradient: every
  // grain flips inside a narrow band, and ledges or joints lift the front.
  bool crisp = true, ordered = true;
  for (float grain : {0.f, .25f, .5f, .75f, 1.f}) {
    float previous = wm::sandFront(height, 0, 0, grain, 0), rise = 1e9f,
          fall = 0;
    crisp &= previous == 1;
    for (int i = 1; i < 400; i++) {
      float above = i * .005f,
            cover = wm::sandFront(height, above, 0, grain, 0);
      ordered &= cover <= previous;
      if (previous >= .95f && cover < .95f)
        rise = above;
      if (previous > .05f && cover <= .05f)
        fall = above;
      previous = cover;
    }
    crisp &= previous == 0 && fall - rise <= .05f * height + .01f;
  }
  check("SandFrontCrispAndMonotonic", crisp && ordered);
  check("LedgesHoldSandAboveFront",
        wm::sandFront(height, .9f * height, .55f, .5f, 0) > .99f &&
            wm::sandFront(height, .9f * height, 0, .5f, 0) < .01f &&
            wm::sandFront(0, 0, .55f, .5f, 0) == 0);
  check("WetChannelsGlintRidgesStayRough",
        wm::wetRoughness(.8f, 0, 1) == .8f &&
            wm::wetRoughness(.8f, 1, 1) < .2f &&
            wm::wetRoughness(.8f, 1, 0) > 2.5f * wm::wetRoughness(.8f, 1, 1) &&
            wm::wetRoughness(.8f, 1, 0) < .8f &&
            wm::wetRoughness(.8f, .5f, .5f) < wm::wetRoughness(.8f, .2f, .5f));
  auto wetRate = [](float sky) {
    return wm::weatherRates(0, 1, .8f, .25f, 5, 0, 0, sky, 0);
  };
  Vec dusty{0, 1, 0};
  check("RainStripsExposedFirst",
        1 - wm::weatherAdvance(dusty, wetRate(1), 360).y >
            4 * (1 - wm::weatherAdvance(dusty, wetRate(.1f), 360).y));
  check("ShelterDriesSlower", wm::dryingTime(.5f, .4f, 1, .7f, 8) >
                                      2 * wm::dryingTime(.5f, 1, 0, .7f, 8) &&
                                  wm::dryingTime(.5f, 1, 0, .8f, 8) <
                                      wm::dryingTime(.5f, 1, 0, .3f, 8));
  double worst = 0;
  for (int i = 0; i < 200; i++) {
    V3 n = unit({pick(gen) - .5f, pick(gen) - .5f, pick(gen) - .5f});
    double sum = 0;
    constexpr int samples = 120 * 64;
    for (int k = 0; k < samples; k++)
      sum += std::max(0.f, dot(n, sunDirection(k * yearSeconds / samples)));
    worst =
        std::max(worst, std::abs(wm::meanSun({n.x, n.y, n.z}) - sum / samples));
  }
  check("MeanSunClosedForm", worst < 5e-4);
  WeatherClimate climate;
  bool followsGravity = true;
  for (int i = 0; i < 12; ++i) {
    Axis radial =
        i < 2
            ? Axis{0., 0., i == 0 ? 1. : -1.}
            : normalized(Axis{pick(gen) - .5, pick(gen) - .5, pick(gen) - .5});
    Axis reference = std::abs(radial.z) > .9 ? Axis{1, 0, 0} : Axis{0, 0, 1};
    Axis east = normalized(wedge(reference, radial));
    for (Axis side : {east, wedge(radial, east)}) {
      for (double slope : {0., .45, -.6}) {
        Axis normal = normalized(side + radial * slope);
        // Independent cross product construction of the downhill tangent.
        Axis expected = normalized(wedge(wedge(radial, normal), normal));
        auto down = wm::faceDownhill(
            {float(radial.x), float(radial.y), float(radial.z)},
            {float(normal.x), float(normal.y), float(normal.z)});
        Axis mismatch = Axis{down.x, down.y, down.z} - expected;
        followsGravity &= inner(mismatch, mismatch) < 1.e-10;
      }
    }
  }
  check("RunoffFollowsLocalGravity", followsGravity);

  WeatherScript storm{{{0., 14400., 1.6f, .9f, .86f}}};
  WeatherScript clear;
  WeatherLedger dryAir, stormAir;
  dryAir.build(14400, d, {}, &clear);
  stormAir.build(14400, d, {}, &storm);
  // Hold the climate sample fixed while changing the event history. The
  // bounded multiplier may tint established moss, but cannot create it.
  auto exposure = climate.at(jungleRegion(), .9f, .05f);
  auto equilibrium = [&](const WeatherLedger &history) {
    auto base =
        wm::slowWear(.12f, exposure[3], .45f, exposure[2], .5f, .42f, 1);
    return std::array<float, 4>{base.x, base.y, base.z,
                                base.y *
                                    wm::mossHistoryScale(history.recentDamp)};
  };
  auto before = equilibrium(dryAir), after = equilibrium(stormAir);
  float change = stormAir.recentDamp - dryAir.recentDamp;
  double expectedWet = -std::expm1(-4. / 55.) / -std::expm1(-720. / 55.);
  check("SlowWearSurvivesStorm",
        error(replay(dryAir, up, {}), replay(stormAir, up, {})) > .1 &&
            std::abs(before[0] - after[0]) < 1e-6 &&
            std::abs(before[1] - after[1]) < 1e-6 &&
            std::abs(before[2] - after[2]) < 1e-6 && before[1] > .1f &&
            after[3] > before[3] &&
            std::abs(before[3] - after[3]) <= .016f * before[1] &&
            std::abs(change - expectedWet) < 1e-6 && change < .08f &&
            std::abs(wm::mossHistoryScale(0) - .9f) < 1e-6 &&
            std::abs(wm::mossHistoryScale(1) - 1.1f) < 1e-6);
  WeatherScript showers{{{-190000, -60, .5f, 0, .6f},
                         {-60, 120, 1.5f, 0, .8f},
                         {240, 300, .75f, 0, .7f}}};
  l.build(60, d, {}, &showers);
  float firstDamp = l.recentDamp, firstDose = l.rainSinceDry;
  l.build(120, d, {}, &showers);
  float residual = l.dryingStreak;
  bool resets = l.rainSinceDry == 0 && l.recentDamp > 0 && residual > .99f;
  l.build(180, d, {}, &showers);
  resets &= std::abs(l.dryingStreak - residual * std::exp(-60.f/1800.f)) < 1e-6f;
  l.build(250, d, {}, &showers);
  resets &= l.rainSinceDry == 7.5f;
  l.build(60, d, {}, &showers);
  check("RainHistorySurvivesSeekAndResetsAtDryBoundary",
        resets && firstDose == 189940.f * .5f + 120.f * 1.5f &&
            firstDose == l.rainSinceDry && firstDamp == l.recentDamp);
  WeatherScript oldRain{{{-201. * 3600., -200. * 3600., 1.f, 0, .7f}}};
  l.build(0, d, {}, &oldRain);
  double tail =
      std::exp(-200. / 55.) * -std::expm1(-1. / 55.) / -std::expm1(-720. / 55.);
  check("DampHistoryIncludesRain200HoursAgo",
        std::abs(l.recentDamp - tail) < 1e-8);
  l.build(721. * 3600., d, {}, &showers);
  check("DampWindowExpires", l.recentDamp == 0 && l.rainSinceDry == 0);
  WeatherChart chart(d);
  Axis p = d * radius + chart.u * .003;
  auto xy = chart.metres(p);
  bool stable = true;
  for (double dist : {.7, 1024.7, -1024.7}) {
    Axis eye = p + chart.u * dist + chart.n * 4., rel = p - eye;
    auto eyeXY = chart.metres(eye);
    Axis u = chart.u - chart.n * (eyeXY[0] / radius);
    double sample = eyeXY[0] + inner(rel, u) * radius / inner(p, chart.n);
    double origin = std::floor(eye.x / 1024.) * 1024.;
    stable &= std::abs(sample - xy[0]) < 1e-6 &&
              std::abs(origin + (eye.x - origin) + rel.x - p.x) < 1e-6;
  }
  check("RebaseInvariant", stable);
  std::array<int, 256> ring{};
  int start = -687;
  auto value = [](int x) { return int(geology::hash(unsigned(x)) & 65535); };
  for (int i = start; i < start + 256; i++)
    ring[weathering::torus(i)] = value(i);
  bool roll = true;
  for (int shift : {1, -1, 16, -16, 255, -255}) {
    int next = start + shift;
    for (int i = next; i < next + 256; i++)
      if (i < start || i >= start + 256)
        ring[weathering::torus(i)] = value(i);
    for (int i = next; i < next + 256; i++)
      roll &= ring[weathering::torus(i)] == value(i);
    start = next;
  }
  check("ChartRollInvariant", roll);
  check("SavedWeatherRoundTrip", archiveRoundTrip());
  // Compare both humid and dusty provinces against 60 full planetary days
  // of live chronological replay. Integrate within segments at 60 seconds to
  // include saturated dust films and long exponential drying tails.
  auto climateAgrees = [&](V3 up, float wet, float dry) {
    auto expected = climate.at(up, wet, dry);
    WeatherLedger history;
    Vec state{}, total{};
    int samples = 0;
    for (int hour = 0; hour < 330; hour++) {
      history.build((hour + 1) * 3600., axis(up), {}, nullptr, wet, dry);
      for (int i = 0; i < history.count; i++) {
        const auto &seg = history.segments()[i];
        float start =
            std::max(seg.span[0], float(hour * 3600. - history.epoch));
        float fp = wm::weatherFootprint(
            {up.x, up.y, up.z}, {seg.front[0], seg.front[1], seg.front[2]},
            {seg.wind[0], seg.wind[1], seg.wind[2]}, seg.front[3]);
        float speed = geology::mix(4.5f + 5.5f * dry, 9.f + 16.f * fp,
                                   geology::ease(0, .05f, fp));
        auto rate = wm::weatherRates(fp, seg.span[2], seg.span[3], seg.wind[3],
                                     speed, 0, 0, 1, 0);
        while (start < seg.span[1]) {
          float dt = std::min(60.f, seg.span[1] - start);
          auto next = wm::weatherAdvance(state, rate, dt);
          total = total + (state + next) * (.5f * dt);
          state = next;
          start += dt;
        }
      }
      samples += 3600;
    }
    total = total * (1.f / samples);
    std::cout << "climate (sand, dust, wet) " << expected[0] << " "
              << expected[1] << " " << expected[2] << " replay " << total.x
              << " " << total.y << " " << total.z << "\n";
    return std::abs(total.x - expected[0]) <= .1f * total.x + 1.e-6f &&
           std::abs(total.y - expected[1]) <= .1f * total.y + 1.e-6f &&
           std::abs(total.z - expected[2]) <= .1f * total.z + 1.e-6f;
  };
  check("ExpectationMatchesLongRun",
        climateAgrees(jungleRegion(), .8f, .1f) &&
            climateAgrees(desertRegion(), .05f, .9f));
  check("BudgetConstants",
        sizeof(WeatherSegment) == 48 && sizeof(WeatherLedgerBlock) == 3088 &&
            sizeof(weathering::WeatherPixels::Half4) == 8 &&
            sizeof(weathering::WeatherPixels::Drift) == 2 &&
            weathering::levels == 3 && weathering::side == 256 &&
            weathering::stripRows == 32 &&
            weathering::cellSize == std::array<float, 3>{.5f, 4.f, 32.f} &&
            weatherResidentBytes == 6331408);
  return failures ? 1 : 0;
}
