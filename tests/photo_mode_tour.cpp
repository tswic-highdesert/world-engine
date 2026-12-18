#include "planet_photo_mode.hpp"
#include <cmath>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

using namespace planet;

namespace {

void require(bool cond, const std::string &msg) {
  if (!cond)
    throw std::runtime_error("photo_mode_tour_test failed: " + msg);
}

bool near(double a, double b, double eps = 1e-4) {
  return std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= eps;
}

void testPhotoModeOpticalMath() {
  using namespace planet::photo;

  // Focal length <-> vertical FOV on 35mm full-frame (24mm vertical sensor).
  const float fov24 = focalLengthToVerticalFovRad(24.0f);
  const float fov50 = focalLengthToVerticalFovRad(50.0f);
  const float fov105 = focalLengthToVerticalFovRad(105.0f);
  const float fov135 = focalLengthToVerticalFovRad(135.0f);
  require(near(fov24, 2.0 * std::atan(12.0 / 24.0), 1e-5), "24mm FOV mismatch");
  require(near(fov105, 2.0 * std::atan(12.0 / 105.0), 1e-5), "105mm FOV mismatch");
  require(near(fov135, 2.0 * std::atan(12.0 / 135.0), 1e-5), "135mm FOV mismatch");
  require(fov24 > fov50 && fov50 > fov105 && fov105 > fov135,
          "FOV must strictly decrease with focal length");

  // Clamping & round-trip.
  require(near(focalLengthToVerticalFovRad(8.0f), fov24, 1e-6),
          "Below-24mm focal length must clamp");
  require(near(focalLengthToVerticalFovRad(400.0f), fov135, 1e-6),
          "Above-135mm focal length must clamp");
  for (float mm : {24.0f, 35.0f, 50.0f, 85.0f, 105.0f, 135.0f}) {
    float rt = verticalFovRadToFocalLength(focalLengthToVerticalFovRad(mm));
    require(near(rt, mm, 1e-3), "Focal <-> FOV round-trip drift at " + std::to_string(mm));
  }

  // Exposure EV bias (-2.0 to +2.0 stops).
  require(near(exposureBiasToGain(-2.0f), 0.25, 1e-6), "EV -2 gain must be 0.25");
  require(near(exposureBiasToGain(0.0f), 1.0, 1e-6), "EV 0 gain must be 1.0");
  require(near(exposureBiasToGain(2.0f), 4.0, 1e-6), "EV +2 gain must be 4.0");
  require(near(exposureBiasToGain(-5.0f), 0.25, 1e-6), "EV low clamp");
  require(near(exposureBiasToGain(5.0f), 4.0, 1e-6), "EV high clamp");

  // Physical thin-lens DoF CoC math (f/1.4 to f/16).
  const float cocAtFocus = computeSignedCocPx(12.0f, 12.0f, 105.0f, 2.0f, 1080);
  require(near(cocAtFocus, 0.0, 1e-5), "CoC at focus plane must be zero");

  const float cocNear = computeSignedCocPx(4.0f, 12.0f, 105.0f, 2.0f, 1080);
  const float cocFar = computeSignedCocPx(80.0f, 12.0f, 105.0f, 2.0f, 1080);
  const float cocSky = computeSignedCocPx(0.0f, 12.0f, 105.0f, 2.0f, 1080);
  require(cocNear < -1.0f, "Near foreground must produce negative CoC");
  require(cocFar > 1.0f, "Far background must produce positive CoC");
  require(cocSky >= cocFar && std::isfinite(cocSky),
          "Sky (infinity) CoC must be finite and >= far depth CoC");

  const float cocF14 = computeSignedCocPx(60.0f, 12.0f, 105.0f, 1.4f, 1080);
  const float cocF20 = computeSignedCocPx(60.0f, 12.0f, 105.0f, 2.0f, 1080);
  const float cocF16 = computeSignedCocPx(60.0f, 12.0f, 105.0f, 16.0f, 1080);
  require(cocF14 >= cocF20 && cocF20 > cocF16 && cocF16 > 0.0f,
          "Wider aperture must produce strictly larger CoC");

  const float cocWide24 = computeSignedCocPx(60.0f, 12.0f, 24.0f, 2.0f, 1080);
  require(cocF20 > cocWide24 * 5.0f,
          "105mm telephoto must yield much shallower DoF than 24mm wide");

  // Local tangent sun elevation/azimuth round-trip across diverse sites.
  const std::array<Axis, 4> normals{{
      Axis{0., 1., 0.},
      normalized(Axis{0.62, 0.77, -0.12}),
      normalized(Axis{-0.70, 0.56, 0.43}),
      normalized(Axis{0.0, 0.0, 1.0}),
  }};
  for (const auto &n : normals) {
    for (float elev : {-6.0f, 11.0f, 35.0f, 72.0f}) {
      for (float az : {0.0f, 45.0f, 137.5f, 268.0f}) {
        V3 sun = computeSunDirectionLocal(n, elev, az);
        require(near(std::sqrt(dot(sun, sun)), 1.0, 1e-5), "Sun must be unit");
        float outE = 0.f, outA = 0.f;
        extractSunAnglesLocal(n, sun, outE, outA);
        require(near(outE, elev, 0.05), "Sun elevation round-trip drift");
        double azDiff = std::abs(double(outA) - double(az));
        azDiff = std::min(azDiff, 360.0 - azDiff);
        require(azDiff < 0.1, "Sun azimuth round-trip drift");
      }
    }
  }

  // Cloudiness scrub neutrality and polarity.
  require(near(cloudinessToBias(0.5f), 0.0, 1e-6), "Neutral cloudiness must be 0 bias");
  require(cloudinessToBias(0.0f) < -0.4f, "Clear cloudiness must give negative bias");
  require(cloudinessToBias(1.0f) > 0.4f, "Overcast cloudiness must give positive bias");

  // Camera roll orthonormal basis & inactive zero-cost post params.
  PhotoModeState pm;
  require(!pm.toPostParams().dofEnabled && near(pm.toPostParams().exposureBiasEV, 0.0),
          "Inactive PhotoModeState must disable DoF and EV bias");
  FlightFrame cam;
  cam.place(jungleRegion(), 150.0, V3{0.f, 0.f, 1.f}, -0.1);
  pm.enter(cam, 1.0f, 4321.5, V3{0.5f, 0.8f, 0.3f}, "World Falls!", "Undercut Falls");
  require(pm.active && near(pm.frozenTime, 4321.5, 1e-9), "Photo mode must freeze sim time");
  require(pm.biomeSlug == "world-falls", "Slug sanitization failed: " + pm.biomeSlug);
  pm.focalLengthMm = 105.0f;
  pm.rollDeg = 22.5f;
  RenderFrame rf{};
  pm.applyToFrame(rf);
  require(near(std::sqrt(dot(rf.forward, rf.forward)), 1.0, 1e-5), "Forward not unit");
  require(near(std::sqrt(dot(rf.right, rf.right)), 1.0, 1e-5), "Right not unit");
  require(near(std::sqrt(dot(rf.up, rf.up)), 1.0, 1e-5), "Up not unit");
  require(std::abs(dot(rf.forward, rf.right)) < 1e-4f, "Forward/Right not orthogonal");
  require(std::abs(dot(rf.forward, rf.up)) < 1e-4f, "Forward/Up not orthogonal");
  require(std::abs(dot(rf.right, rf.up)) < 1e-4f, "Right/Up not orthogonal");

  // Orbit / dolly / pan must respect terrain floor.
  auto flatFloor = [](V3) { return 100.0f; };
  for (int i = 0; i < 12; ++i)
    pm.drag(15.0, -20.0, false, flatFloor);
  require(pm.camera.altitude >= 100.3, "Photo orbit clipped below terrain");
  pm.dolly(5.0, false, flatFloor);
  require(pm.camera.altitude >= 100.3, "Photo dolly clipped below terrain");
  pm.pan(0.0, 0.0, -10.0, 1.0, true, flatFloor);
  require(pm.camera.altitude >= 100.3, "Photo pan clipped below terrain");

  // Screenshot filename formatting.
  auto shotPath = makeScreenshotPath("screenshots", "Jungle Floor");
  std::string fname = shotPath.filename().string();
  require(shotPath.parent_path().filename() == "screenshots",
          "Screenshot dir mismatch");
  require(fname.find("_jungle-floor.png") != std::string::npos,
          "Screenshot filename missing biome slug: " + fname);
  require(fname.size() >= 25, "Screenshot filename missing timestamp: " + fname);
}

void testPlanetTourSpline(const Geography &surface) {
  using namespace planet::tour;

  PlanetTour tour;
  require(tour.waypoints().size() >= 12, "Tour must cover all 6 hero vistas");
  require(tour.segmentCount() >= 11, "Tour segment count too low");
  require(tour.totalDurationSec() > 60.0, "Tour total duration unexpectedly short");

  auto floorFn = [&](V3 dir) { return double(surface.ground(dir)); };

  std::set<int> vistasSeen;
  constexpr int kSamples = 880;
  TourSample prev{};
  double prevAngleStep = 0.0;
  for (int i = 0; i <= kSamples; ++i) {
    double u = double(i) / double(kSamples);
    TourSample s = tour.evaluate(u, floorFn);
    vistasSeen.insert(s.vistaIndex);

    // Finite checks (zero NaNs/Infs anywhere).
    auto finite3 = [](const Axis &a) {
      return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z);
    };
    auto finiteV = [](const V3 &v) {
      return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
    };
    require(finite3(s.camera.radial), "NaN in tour radial at u=" + std::to_string(u));
    require(finite3(s.camera.heading), "NaN in tour heading at u=" + std::to_string(u));
    require(std::isfinite(s.camera.altitude) && std::isfinite(s.camera.pitch) &&
                std::isfinite(s.fovRad),
            "NaN in tour scalar state at u=" + std::to_string(u));

    // Unit-length and orthogonality checks.
    double radLen = std::sqrt(inner(s.camera.radial, s.camera.radial));
    double headLen = std::sqrt(inner(s.camera.heading, s.camera.heading));
    require(near(radLen, 1.0, 1e-6), "Tour radial not unit at u=" + std::to_string(u));
    require(near(headLen, 1.0, 1e-6), "Tour heading not unit at u=" + std::to_string(u));
    require(std::abs(inner(s.camera.radial, s.camera.heading)) < 1e-6,
            "Tour heading not tangent to sphere at u=" + std::to_string(u));

    V3 fwd = s.camera.forward();
    V3 right = s.camera.right();
    V3 up = s.camera.up();
    require(finiteV(fwd) && finiteV(right) && finiteV(up), "NaN in tour basis");
    require(near(std::sqrt(dot(fwd, fwd)), 1.0, 1e-4), "Tour forward not unit");
    require(near(std::sqrt(dot(right, right)), 1.0, 1e-4), "Tour right not unit");
    require(near(std::sqrt(dot(up, up)), 1.0, 1e-4), "Tour up not unit");
    require(std::abs(dot(fwd, right)) < 1e-4f && std::abs(dot(fwd, up)) < 1e-4f,
            "Tour basis not orthogonal");

    // Zero terrain intersections across ALL segments (including seabed in kelp dive).
    double ground = floorFn(s.camera.radial.render());
    require(s.camera.altitude > ground + 0.5,
            "Tour clipped terrain at u=" + std::to_string(u) +
                " seg=" + std::to_string(s.segmentIndex) +
                " alt=" + std::to_string(s.camera.altitude) +
                " ground=" + std::to_string(ground));

    // Zero water clipping across all non-underwater segments.
    const auto &wA = tour.waypoints()[size_t(s.segmentIndex)];
    const auto &wB = tour.waypoints()[size_t(s.segmentIndex + 1)];
    if (!wA.allowUnderwater && !wB.allowUnderwater) {
      require(s.camera.altitude > 0.5,
              "Aerial tour segment clipped water at u=" + std::to_string(u) +
                  " seg=" + std::to_string(s.segmentIndex) +
                  " alt=" + std::to_string(s.camera.altitude));
    }

    // Spline C0 + smooth-velocity continuity check across adjacent samples.
    if (i > 0) {
      double angleStep =
          std::acos(std::clamp(inner(prev.camera.radial, s.camera.radial), -1.0, 1.0));
      require(angleStep < 0.05,
              "Discontinuous jump on tour sphere at u=" + std::to_string(u) +
                  " angleStep=" + std::to_string(angleStep));
      if (i > 1 && prev.segmentIndex == s.segmentIndex) {
        require(std::abs(angleStep - prevAngleStep) < 0.008,
                "Velocity discontinuity on tour sphere at u=" + std::to_string(u));
      }
      require(std::abs(s.fovRad - prev.fovRad) < 0.03,
              "Discontinuous FOV jump on tour at u=" + std::to_string(u));
      prevAngleStep = angleStep;
    }
    prev = s;
  }

  require(vistasSeen.size() == 6,
          "Tour must visit all 6 hero vistas; saw " + std::to_string(vistasSeen.size()));

  // Verify C0 continuity tightly across every internal knot boundary.
  double tAccum = 0.0;
  for (int seg = 0; seg < tour.segmentCount() - 1; ++seg) {
    tAccum += tour.waypoints()[size_t(seg)].durationSec;
    double uKnot = tAccum / tour.totalDurationSec();
    double eps = 2e-4;
    TourSample before = tour.evaluate(std::max(0.0, uKnot - eps), floorFn);
    TourSample after = tour.evaluate(std::min(1.0, uKnot + eps), floorFn);
    double ang = std::acos(
        std::clamp(inner(before.camera.radial, after.camera.radial), -1.0, 1.0));
    require(ang < 0.01, "Knot boundary position discontinuity at seg " +
                            std::to_string(seg));
    double altDelta = std::abs(before.camera.altitude - after.camera.altitude);
    double altScale = std::max(50.0, 0.05 * std::max(std::abs(before.camera.altitude),
                                                     std::abs(after.camera.altitude)));
    require(altDelta < altScale,
            "Knot boundary altitude discontinuity at seg " + std::to_string(seg) +
                " delta=" + std::to_string(altDelta));
  }

  // Verify desert & highlands mid-spline vista helpers yield scenic aerial vistas.
  double desertU = tour.vistaMidpointProgress("desert-erg");
  TourSample desertMid = tour.evaluate(desertU, floorFn);
  require(desertMid.vistaIndex == 4 && desertMid.clearanceM >= 10.0 &&
              desertMid.clearanceM < 400.0,
          "Desert mid-spline vista should be scenic aerial glide");
  double highU = tour.vistaMidpointProgress("highlands-glacier");
  TourSample highMid = tour.evaluate(highU, floorFn);
  require(highMid.vistaIndex == 5 && highMid.clearanceM >= 20.0,
          "Highlands mid-spline vista should be scenic aerial glide");

  // Verify clean abort on user input.
  tour.start(0.25);
  require(tour.active, "Tour should be active after start()");
  require(tour.abortOnUserInput(), "abortOnUserInput must return true when active");
  require(!tour.active, "Tour must be inactive after abortOnUserInput()");
  require(!tour.abortOnUserInput(), "Second abortOnUserInput must return false");
}

void testTelemetryOverlayFormatting() {
  using namespace planet::telemetry;

  TelemetrySampler sampler;
  require(!sampler.snapshot().valid, "Fresh telemetry snapshot must be invalid");

  for (uint64_t f = 0; f < 10; ++f) {
    gpu_prof::GpuProfiler::FrameSample s;
    s.frameIndex = f;
    s.frameMs = 5.0;
    s.passSumMs = 4.6;
    // Include duplicate scope name ("shadow_maps") to verify per-frame aggregation.
    s.passes = {
        {"terrain_prepare", 0.25},
        {"shadow_maps", 0.40},
        {"shadow_maps", 0.35},
        {"terrain_heightfield", 1.10},
        {"foliage_ground_cover", 0.90},
        {"clouds_atmosphere", 1.35},
        {"post_bloom_tonemap", 0.20},
        {"ocean_water", 0.05},
    };
    sampler.pushSample(s, 0, 1920, 1080, 2048, 32768);
  }

  const auto &snap = sampler.snapshot();
  require(snap.valid, "Telemetry snapshot must be valid after samples");
  require(near(snap.frameMs, 5.0, 1e-3), "EMA frameMs mismatch");
  require(near(snap.fps, 200.0, 0.5), "FPS computation mismatch");
  require(snap.ringStalls == 0, "Expected zero ring stalls");
  require(snap.topPassCount == 5, "Expected top-5 pass breakdown");

  // Verify strict descending ordering & aggregated shadow_maps (0.75 ms).
  require(snap.topPasses[0].name == "clouds_atmosphere",
          "Top pass 0 expected clouds_atmosphere, got " + snap.topPasses[0].name);
  require(snap.topPasses[1].name == "terrain_heightfield",
          "Top pass 1 expected terrain_heightfield, got " + snap.topPasses[1].name);
  require(snap.topPasses[2].name == "foliage_ground_cover",
          "Top pass 2 expected foliage_ground_cover");
  require(snap.topPasses[3].name == "shadow_maps" &&
              near(snap.topPasses[3].ms, 0.75, 1e-3),
          "Duplicate shadow_maps scopes must aggregate to 0.75 ms");
  for (int i = 1; i < snap.topPassCount; ++i) {
    require(snap.topPasses[size_t(i - 1)].ms >= snap.topPasses[size_t(i)].ms,
            "Top passes must be sorted descending");
  }

  // Verify compact formatting strings (numeric readouts & labels only).
  std::string hdr = formatHeader(snap);
  std::string pri = formatPrimaryMetrics(snap);
  std::string row0 = formatPassRow(snap.topPasses[0]);
  std::string ftr = formatFooter(snap);
  require(hdr.find("1920X1080") != std::string::npos, "Header missing resolution: " + hdr);
  require(pri.find("FPS") != std::string::npos && pri.find("5.00 MS") != std::string::npos,
          "Primary metrics malformed: " + pri);
  require(row0.find("CLOUDS_ATMOS") != std::string::npos &&
              row0.find("1.35 MS") != std::string::npos,
          "Pass row malformed: " + row0);
  require(ftr.find("VRAM 2.0/32.0G") != std::string::npos &&
              ftr.find("[F10]") != std::string::npos,
          "Footer malformed: " + ftr);
}

} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "Missing alpine relief raster path argument");
    massif::load(argv[1]);
    watershed::Terrain survey;
    survey.bake();
    Geography surface(survey);

    testPhotoModeOpticalMath();
    testPlanetTourSpline(surface);
    testTelemetryOverlayFormatting();

    std::cout << "photo_mode_tour_test PASSED: optical math, 441-sample spherical "
                 "Catmull-Rom tour continuity & zero-clipping, and GPU telemetry "
                 "snapshot formatting verified\n";
    return 0;
  } catch (const std::exception &ex) {
    std::cerr << ex.what() << '\n';
    return 1;
  }
}
