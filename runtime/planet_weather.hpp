#pragma once
#include "gpu_profiler.hpp"
#include "planet_extreme_weather.hpp"
#include "planet_weather_shaders.hpp"
#include "planet_surface.hpp"
#include "planet_mundane_air.hpp"
#include <limits>
#include <optional>

namespace planet {
class Weather {
  mutable Atmosphere atmosphere;
  Program clouds{weatherQuad, weatherVolumeSource(false).c_str()},
      humidVolumes{weatherQuad, weatherVolumeSource(true).c_str()},
      terrainChart{humidityGround.c_str()},
      motes{mundane::moteVertex.c_str(), mundane::moteFragment.c_str()},
      litter{mundane::litterVertex.c_str(), mundane::litterFragment},
      gliders{mundane::gliderVertex.c_str(), mundane::gliderFragment},
      history{weatherQuad, weatherHistory.c_str()},
      resolve{weatherQuad, weatherResolve.c_str()},
      drops{rainVertex, rainFragment}, chart{weatherMapCompute.c_str()},
      lightningBolts{extreme_weather::lightningBoltVertex,
                     extreme_weather::lightningBoltFragment},
      extremeParticles{extreme_weather::extremeParticlesVertex,
                       extreme_weather::extremeParticlesFragment};
  GLuint triangle = 0, base = 0, detail = 0, jitterTile = 0, weatherMap = 0, columnMap = 0,
         climateAtlas = 0, boltBuffer = 0;
  std::size_t boltCapacity = 0;
  extreme_weather::Controller extremeController;
  float lastExtremeFlash = 0.f;
  struct Layer {
    GLuint fbo = 0, light = 0, moments = 0;
    void resize(int w, int h) {
      clear();
      light = Atmosphere::texture(GL_TEXTURE_2D, GL_RGBA16F, w, h);
      moments = Atmosphere::texture(GL_TEXTURE_2D, GL_RGBA16F, w, h);
      glCreateFramebuffers(1, &fbo);
      glNamedFramebufferTexture(fbo, GL_COLOR_ATTACHMENT0, light, 0);
      glNamedFramebufferTexture(fbo, GL_COLOR_ATTACHMENT1, moments, 0);
      GLenum targets[] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
      glNamedFramebufferDrawBuffers(fbo, 2, targets);
      if (glCheckNamedFramebufferStatus(fbo, GL_DRAW_FRAMEBUFFER) !=
          GL_FRAMEBUFFER_COMPLETE)
        throw std::runtime_error("Incomplete weather framebuffer");
    }
    void clear() {
      GLuint textures[] = {light, moments};
      glDeleteTextures(2, textures);
      glDeleteFramebuffers(1, &fbo);
    }
    ~Layer() { clear(); }
  } sample, accumulated[2];
  int width = 0, height = 0, readIndex = 0;
  int sampleW = 0, sampleH = 0;
  int volumetricQuality = 3; // 0=Off, 1=Low, 2=Medium, 3=High
  bool orbitalResolution = false;
  bool hasHistory = false;
  RenderFrame previous;
  std::array<float, 4> lastFlash{};
  mutable Forecast forecast;
  mutable double forecastTick = std::numeric_limits<double>::infinity();
  double mapTick = std::numeric_limits<double>::infinity();
  mutable bool skyPrepared = false;
  mutable V3 preparedEye{}, preparedSun{};
  mutable float preparedOcclusion = 0.f;
  MoistureSource moisture;
  uint64_t weatherFrame = 0;

  struct GroundChart {
    GLuint texture = 0;
    int face = -1;
    float x = 0, y = 0;
  } groundCharts[2];
  GLuint ridgeSnowline = 0;
  bool wasHumid = false;
  // Mundane-place air for this frame, classified in draw() and drawn by
  // drawMundaneAir() once the weather has resolved into the HDR target.
  mundane::Air air;
  mundane::Flock flock;
  float sporeAir = 0.f, gustLoad = .68f;
  bool airCharts = false;
  float lastCloudBias = 0.f;

  // Reuse stationary texels across camera movement. Both maps are snapped
  // to the cube face, so rebaking the surrounding window preserves overlap.
  void prepareHumidity(const Surface &surface, FacePoint face) {
    if (!ridgeSnowline)
      ridgeSnowline = Atmosphere::texture(GL_TEXTURE_2D, GL_R16F, 128, 128);
    glBindImageTexture(1, ridgeSnowline, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R16F);
    for (int i = 0; i < 2; ++i) {
      GroundChart &map = groundCharts[i];
      float spacing = i ? 96.f : 6.f, snap = spacing * 16.f;
      float x = snap * std::round(face.u * radius / snap);
      float y = snap * std::round(face.v * radius / snap);
      if (map.face != face.face || map.x != x || map.y != y) {
        if (!map.texture)
          map.texture =
              Atmosphere::texture(GL_TEXTURE_2D, GL_RGBA16F, 128, 128);
        surface.bindTerrainField(terrainChart);
        terrainChart.set("chartFace", face.face);
        terrainChart.set("chartCentre", x, y);
        terrainChart.set("spacingM", spacing);
        glBindImageTexture(0, map.texture, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                           GL_RGBA16F);
        Atmosphere::dispatch(16, 16);
        map.face = face.face;
        map.x = x;
        map.y = y;
      }
    }
  }
  // Camera-local uniforms shared by the mote, litter and glider programs.
  void airUniforms(Program &p, const RenderFrame &f, int w, int h,
                   const ShadowBindings &shadows) {
    float ty = std::tan(.5f * f.fov);
    p.use();
    viewUniforms(p, f, f.right, f.up);
    Shadows::bind(p, shadows, f.eyeD, 15);
    p.set("radial", unit(f.eye));
    p.set("projection", 1.f / (ty * f.aspect), 1.f / ty);
    p.set("pixel", 2.f / w, 2.f / h);
  }
  void chartUniforms(Program &p, const RenderFrame &f, const Surface &surface) {
    glBindTextureUnit(9, groundCharts[0].texture);
    p.set("chartFace", groundCharts[0].face);
    p.set("chartCentre", groundCharts[0].x, groundCharts[0].y);
    p.set("eyeM", f.eye);
    // The canopy gust field, as plain uniforms: the foliage pass only
    // uploads its wind block where it draws.
    const auto &terrain = surface.field().terrain;
    auto wave = [&](field::vec3 direction, float frequency, double speed) {
      V3 k{direction.x * frequency, direction.y * frequency, direction.z * frequency};
      p.set(speed > .5 ? "gustFront" : "gustCross", k.x, k.y, k.z,
            float(std::remainder(inner(f.eyeD, axis(k)) - f.time * speed, 2. * pi)));
    };
    wave(terrain.windMain, .135f, 1.06);
    wave(terrain.windCross, .074f, .23);
    p.set("gustClock", V3{float(std::remainder(f.time * 2.8, 2. * pi)),
                          float(std::remainder(f.time * 14.1, 2. * pi)), gustLoad});
  }
  void drawMotes(const RenderFrame &f, int w, int h, const Surface &surface,
                 const ShadowBindings &shadows) {
    airUniforms(motes, f, w, h, shadows);
    chartUniforms(motes, f, surface);
    motes.set("driftPhase", float(std::remainder(f.time * .075, weatherTau)));
    motes.set("eyeWrap",
              V3{float(std::remainder(f.eyeD.x - f.time * .24, 64.)),
                 float(std::remainder(f.eyeD.y - f.time * .09, 64.)),
                 float(std::remainder(f.eyeD.z + f.time * .12, 64.))});
    float monsoon = geology::ease(.998f, .9997f, dot(unit(f.eye), jungleRegion()));
    motes.set("strength", sporeAir);
    motes.set("monsoon", monsoon);
    motes.set("airAmount", air.motes);
    // Without the universal layer only the humid-forest spores remain: the
    // middle shell.
    bool universal = air.motes > 0.f;
    motes.set("sunTint", air.moteSun * mundane::moteGain);
    motes.set("sparkle", air.sparkle);
    motes.set("firstMote", universal ? 0 : mundane::nearMotes);
    motes.set("lens", mundane::moteLens[0], mundane::moteLens[1]);
    glEnable(GL_BLEND);
    glBlendFuncSeparate(GL_ONE, GL_ONE, GL_ZERO, GL_ONE);
    glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4,
                          universal ? mundane::moteCount : mundane::midMotes);
    glDisable(GL_BLEND);
  }
  void drawLitter(const RenderFrame &f, int w, int h, const Surface &surface,
                  const ShadowBindings &shadows) {
    airUniforms(litter, f, w, h, shadows);
    chartUniforms(litter, f, surface);
    const auto &terrain = surface.field().terrain;
    Axis up = normalized(f.eyeD), wind = axis(V3{terrain.windMain.x, terrain.windMain.y,
                                                  terrain.windMain.z});
    wind = wind - up * inner(wind, up);
    double calm = std::sqrt(inner(wind, wind));
    wind = calm > 1.e-6 ? wind * (1. / calm) : Axis{0, 0, 0};
    // Leaves fall as they travel; seed tufts ride nearly level.
    auto wrap = [&](double drift, double fall) {
      Axis at = f.eyeD - (wind * (drift * windScale) - up * fall) * f.time;
      return V3{float(std::remainder(at.x, 32.)), float(std::remainder(at.y, 32.)),
                float(std::remainder(at.z, 32.))};
    };
    litter.set("leafWrap", wrap(.95, .58));
    litter.set("tuftWrap", wrap(.80, .07));
    litter.set("clock", float(std::remainder(f.time, 64. * weatherTau)));
    litter.set("amount", air.litter);
    litter.set("leafShare", air.leafShare);
    litter.set("leafA", air.leafA);
    litter.set("leafB", air.leafB);
    glEnable(GL_BLEND);
    glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO,
                        GL_ONE_MINUS_SRC_ALPHA);
    glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, mundane::litterCount);
    glDisable(GL_BLEND);
  }
  void drawGliders(const RenderFrame &f, int w, int h, const Surface &surface,
                   const ShadowBindings &shadows) {
    std::array<mundane::Glider, mundane::maxGliders> birds;
    int count = flock.gather(f.eyeD, f.time, air.gliders,
                             [&](V3 d) { return surface.ground(d); }, birds);
    if (weatherFrame % 16 == 1 && std::getenv("OUTCROP_WEATHER_STATS")) {
      double nearest = 1.e9;
      for (int i = 0; i < count; ++i) {
        Axis gap = birds[i].position - f.eyeD;
        nearest = std::min(nearest, std::sqrt(inner(gap, gap)));
      }
      std::cerr << "mundane air: motes " << air.motes << " spores " << sporeAir << " shafts "
                << air.shafts << " litter " << air.litter << " gliders " << count
                << " nearest " << nearest << " m\n";
    }
    if (!count)
      return;
    std::array<std::array<float, 4>, mundane::maxGliders> a{}, b{}, c{};
    for (int i = 0; i < count; ++i) {
      V3 rel = (birds[i].position - f.eyeD).render();
      a[i] = {rel.x, rel.y, rel.z, .5f * birds[i].span};
      b[i] = {birds[i].forward.x, birds[i].forward.y, birds[i].forward.z, birds[i].flap};
      c[i] = {birds[i].up.x, birds[i].up.y, birds[i].up.z, birds[i].raptor};
    }
    airUniforms(gliders, f, w, h, shadows);
    glUniform4fv(gliders.loc("gliderA[0]"), count, a[0].data());
    glUniform4fv(gliders.loc("gliderB[0]"), count, b[0].data());
    glUniform4fv(gliders.loc("gliderC[0]"), count, c[0].data());
    glEnable(GL_BLEND);
    glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO,
                        GL_ONE_MINUS_SRC_ALPHA);
    glDrawArraysInstanced(GL_TRIANGLES, 0, mundane::gliderVertices, count);
    glDisable(GL_BLEND);
  }
  static GLuint noiseTexture(GLenum format, int size, int levels) {
    GLuint tex =
        Atmosphere::texture(GL_TEXTURE_3D, format, size, size, size, levels);
    for (auto axis : {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_TEXTURE_WRAP_R})
      glTextureParameteri(tex, axis, GL_REPEAT);
    return tex;
  }
  void makeNoise() {
    Program basisShader(noiseBasisCompute), shapeShader(noiseShapeCompute),
        detailShader(noiseDetailCompute), jitterShader(noiseJitterCompute);
    GLuint basis = noiseTexture(GL_RGBA8, 128, 1);
    base = noiseTexture(GL_RGBA8, 128, 8);
    detail = noiseTexture(GL_RGB8, 32, 6);
    basisShader.use();
    glBindImageTexture(0, basis, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA8);
    Atmosphere::dispatch(32, 32, 32);
    shapeShader.use();
    glBindTextureUnit(4, basis);
    glBindImageTexture(0, base, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA8);
    Atmosphere::dispatch(32, 32, 32);
    GLuint bytes;
    glCreateBuffers(1, &bytes);
    glNamedBufferStorage(bytes, 32 * 32 * 32 * 3, nullptr, 0);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, bytes);
    detailShader.use();
    glDispatchCompute(128, 1, 1);
    glMemoryBarrier(GL_PIXEL_BUFFER_BARRIER_BIT |
                    GL_TEXTURE_UPDATE_BARRIER_BIT);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, bytes);
    glTextureSubImage3D(detail, 0, 0, 0, 0, 32, 32, 32, GL_RGB,
                        GL_UNSIGNED_BYTE, nullptr);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);
    glGenerateTextureMipmap(base);
    glGenerateTextureMipmap(detail);
    jitterTile = Atmosphere::texture(GL_TEXTURE_2D, GL_R8, 64, 64);
    jitterShader.use();
    glBindImageTexture(0, jitterTile, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R8);
    Atmosphere::dispatch(4, 4);
    glDeleteBuffers(1, &bytes);
    glDeleteTextures(1, &basis);
  }
  Forecast activeForecast(double time) const {
    double tick = 30. * std::floor(time / 30.);
    if (tick != forecastTick) {
      forecast = forecastAt(tick, moisture);
      forecastTick = tick;
    }
    Forecast active = forecast;
    for (int i = 0; i < 4; i++) {
      active.centers[i] = vortexCenter(i, time);
      weatherStep(active.water[i], i, tick, float(time - tick), moisture);
    }
    return active;
  }
  void updateMap(double time) {
    double tick = 5. * std::floor(time / 5.);
    double columnTick = std::floor(time);
    bool biasChanged = std::abs(photoCloudBias - lastCloudBias) > 1e-4f;
    if (columnTick == mapTick && !biasChanged)
      return;
    Forecast active = activeForecast(tick);
    GLfloat centers[16], liquid[4], precip[4], spin[4];
    for (int i = 0; i < 4; i++) {
      V3 c = active.centers[i];
      centers[4 * i] = c.x;
      centers[4 * i + 1] = c.y;
      centers[4 * i + 2] = c.z;
      centers[4 * i + 3] = AirColumn::seaRadius / vortices[i].radiusKm;
      liquid[i] = active.water[i].liquid;
      precip[i] = active.water[i].rain;
      spin[i] =
          float(std::remainder(tick * (i % 2 ? .00036 : -.00046), weatherTau) +
                vortices[i].phase);
    }
    chart.use();
    chart.set("itczZ", std::sin(itczLatitude(tick)));
    chart.set("photoCloudBias", photoCloudBias);
    glUniform4fv(chart.loc("storms[0]"), 4, centers);
    glUniform4fv(chart.loc("liquid"), 1, liquid);
    glUniform4fv(chart.loc("rain"), 1, precip);
    glUniform4fv(chart.loc("winding"), 1, spin);
    chart.set("hasClimate", int(climateAtlas != 0));
    chart.set("flow", float(std::cos(cloudFlowAngle(tick))),
              float(std::sin(cloudFlowAngle(tick))));
    glBindImageTexture(0, weatherMap, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                       GL_RGBA16F);
    glBindImageTexture(1, columnMap, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    Atmosphere::dispatch(128, 64);
    mapTick = columnTick;
    lastCloudBias = photoCloudBias;
    if (biasChanged)
      hasHistory = false;
  }
  void prepareSky(V3 eye, V3 sun, float sunOcclusion) const {
    V3 delta = preparedEye - eye, ds = preparedSun - sun;
    if (!skyPrepared || dot(delta, delta) > 0 || dot(ds, ds) > 0 ||
        preparedOcclusion != sunOcclusion) {
      atmosphere.updateSky(eye, sun, sunOcclusion);
      preparedOcclusion = sunOcclusion;
      preparedEye = eye;
      preparedSun = sun;
      skyPrepared = true;
    }
  }
  static void viewUniforms(Program &p, const RenderFrame &f, V3 right, V3 up) {
    p.set("eyeKm", f.eye * .001f);
    p.set("sun", f.sun);
    p.set("forwardDir", f.forward);
    p.set("rightVec", right);
    p.set("upVec", up);
    p.set("cameraJitter", f.jitterX, f.jitterY);
    p.set("reversedZ", int(f.reversedZ));
    p.set("nearM", f.nearZ);
    p.set("farM", f.farZ);
  }
  void rain(const RenderFrame &f, int w, int h, float strength, float flash,
            bool display, GLuint mask, float stormMode = 0.f) {
    if (strength < .012f)
      return;
    V3 n = unit(f.eye), axis = unit({std::round(n.x * 6), std::round(n.y * 6),
                                     std::round(n.z * 6)});
    V3 east =
        unit(cross(std::abs(axis.z) < .95f ? V3{0, 0, 1} : V3{0, 1, 0}, axis));
    V3 wind = surfaceWind(n, f.time);
    if (stormMode > .001f) {
      // Keep supercell downpour slanted at a dramatic windswept ~22-34 deg
      // diagonal instead of blowing horizontally across the lens.
      float wLen = std::sqrt(dot(wind, wind));
      float targetW = std::clamp(wLen * (1.f + .25f * stormMode), 6.5f, 11.5f);
      wind = wLen > 1.e-4f ? (wind * (targetW / wLen)) : (east * targetW);
    }
    V3 fall = unit(axis * (-18.f) + wind),
       north = unit(cross(fall, east));
    east = cross(north, fall);

    drops.use();
    drops.set("hasMedium", int(mask != 0));
    glBindTextureUnit(20, mask);
    viewUniforms(drops, f, f.right, f.up);
    drops.set("latticeEast", east);
    drops.set("latticeNorth", north);
    drops.set("latticeFall", fall);
    drops.set("eyeInLattice",
              V3{dot(f.eye, east), dot(f.eye, north), dot(f.eye, fall)});
    drops.set("invX", 1.f / (std::tan(f.fov * .5f) * f.aspect));
    drops.set("invY", 1.f / std::tan(f.fov * .5f));
    drops.set("stormMode", stormMode);
    // Each layer spans the same local wind field at a different cell size.
    // Split travel before narrowing to float; rain stays smooth on long runs.
    constexpr GLfloat spacingZ[]{1.75f, 4.f, 8.5f};
    glUniform3fv(drops.loc("spacingZ"), 1, spacingZ);
    GLfloat phases[3];
    GLint cells[3];
    const double rainSpeed = 13.5 + 4.5 * double(stormMode);
    for (int i = 0; i < 3; ++i) {
      double travel = std::fmod(f.time * rainSpeed / spacingZ[i], 4194304.);
      cells[i] = int(std::floor(travel));
      phases[i] = float(travel - cells[i]);
    }
    glUniform3fv(drops.loc("fallPhase"), 1, phases);
    glUniform3iv(drops.loc("fallCells"), 1, cells);
    drops.set("strength", strength);
    drops.set("viewport", float(w), float(h));
    float day = std::clamp(dot(n, f.sun) * 1.5f + .11f, .025f, 1.f);
    V3 tint = stormMode > .01f
                  ? V3{.46f, .58f, .76f} * (.08f + .26f * day + .48f * flash)
                  : V3{.52f, .64f, .72f} * (.05f + .70f * day + flash);
    if (display) {
      auto encode = [](float x) {
        x *= .81f;
        return std::pow(
            std::clamp(x * (2.51f * x + .03f) / (x * (2.43f * x + .59f) + .14f),
                       0.f, 1.f),
            1.f / 2.2f);
      };
      tint = {encode(tint.x), encode(tint.y), encode(tint.z)};
    }
    drops.set("tint", tint);
    glEnable(GL_BLEND);
    glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO,
                        GL_ONE_MINUS_SRC_ALPHA);
    glDrawArrays(GL_TRIANGLES, 0, 3 * 18 * 18 * 14 * 6);
    glDisable(GL_BLEND);
  }
  void drawLightningBolts(const RenderFrame &f, int w, int h,
                          const extreme_weather::FrameState &ex,
                          GLuint depth, GLuint mask) {
    if (!ex.hasBolt || ex.eyeRelSegments.empty())
      return;
    const auto &segs = ex.eyeRelSegments;
    if (!boltBuffer)
      glCreateBuffers(1, &boltBuffer);
    if (segs.size() > boltCapacity) {
      boltCapacity = std::max<std::size_t>(segs.size(), 512);
      glNamedBufferData(
          boltBuffer,
          GLsizeiptr(boltCapacity * sizeof(extreme_weather::BoltSegment)),
          nullptr, GL_STREAM_DRAW);
    }
    glNamedBufferSubData(
        boltBuffer, 0,
        GLsizeiptr(segs.size() * sizeof(extreme_weather::BoltSegment)),
        segs.data());
    lightningBolts.use();
    glBindTextureUnit(0, depth);
    glBindTextureUnit(20, mask);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, boltBuffer);
    lightningBolts.set("forwardDir", f.forward);
    lightningBolts.set("rightVec", f.right);
    lightningBolts.set("upVec", f.up);
    lightningBolts.set("cameraJitter", f.jitterX, f.jitterY);
    lightningBolts.set("viewport", float(w), float(h));
    const float ty = std::tan(f.fov * .5f);
    lightningBolts.set("invX", 1.f / (ty * f.aspect));
    lightningBolts.set("invY", 1.f / ty);
    lightningBolts.set("nearM", f.nearZ);
    lightningBolts.set("farM", f.farZ);
    lightningBolts.set("reversedZ", int(f.reversedZ));
    lightningBolts.set("hasMedium", int(mask != 0));
    lightningBolts.set("boltClock", float(std::fmod(f.time, 4096.)));
    glEnable(GL_BLEND);
    glBlendFuncSeparate(GL_ONE, GL_ONE, GL_ZERO, GL_ONE_MINUS_SRC_ALPHA);
    glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, GLsizei(segs.size()));
    glDisable(GL_BLEND);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);
  }
  void drawExtremeParticles(const RenderFrame &f, int w, int h, int mode,
                            float strength, bool display, GLuint depth,
                            GLuint mask, const extreme_weather::FrameState &ex) {
    if (strength <= .005f)
      return;
    V3 n = unit(f.eye);
    V3 axis = unit({std::round(n.x * 6.f), std::round(n.y * 6.f),
                    std::round(n.z * 6.f)});
    V3 east =
        unit(cross(std::abs(axis.z) < .95f ? V3{0, 0, 1} : V3{0, 1, 0}, axis));
    V3 wind = surfaceWind(n, f.time) *
              extreme_weather::windMultiplier(extremeController.config());
    V3 crossView = cross(n, f.forward);
    V3 sideDir = dot(crossView, crossView) > 1.e-4f ? unit(crossView) : east;
    if (mode == 3) {
      // Whip desert sand grain streaks laterally across the camera with slight
      // downwind drift so they never converge into a radial vanishing point.
      V3 haboobBias = ex.hasLocalHaboob ? ex.localHaboob.wind : wind;
      wind = unit(sideDir * 0.88f + haboobBias * 0.28f) * (18.f + 12.f * strength);
    } else if (mode == 2) {
      wind = wind * .40f + sideDir * (12.f + 10.f * strength);
    }
    V3 fall = mode == 2 ? unit(axis * (-5.6f) + wind * .88f)
                        : unit(wind + axis * (-1.1f));
    V3 north = unit(cross(fall, east));
    if (dot(north, north) < 1.e-5f)
      north = unit(cross(fall, axis));
    east = cross(north, fall);

    extremeParticles.use();
    glBindTextureUnit(0, depth);
    glBindTextureUnit(20, mask);
    extremeParticles.set("hasMedium", int(mask != 0));
    extremeParticles.set("mode", mode);
    extremeParticles.set("forwardDir", f.forward);
    extremeParticles.set("rightVec", f.right);
    extremeParticles.set("upVec", f.up);
    extremeParticles.set("eyeUp", n);
    extremeParticles.set("cameraJitter", f.jitterX, f.jitterY);
    extremeParticles.set("reversedZ", int(f.reversedZ));
    extremeParticles.set("nearM", f.nearZ);
    extremeParticles.set("farM", f.farZ);
    extremeParticles.set("latticeEast", east);
    extremeParticles.set("latticeNorth", north);
    extremeParticles.set("latticeFall", fall);
    extremeParticles.set("eyeInLattice",
                         V3{dot(f.eye, east), dot(f.eye, north), dot(f.eye, fall)});
    const float ty = std::tan(f.fov * .5f);
    extremeParticles.set("invX", 1.f / (ty * f.aspect));
    extremeParticles.set("invY", 1.f / ty);
    extremeParticles.set("strength", strength);
    extremeParticles.set("viewport", float(w), float(h));
    extremeParticles.set("clockSec", float(std::fmod(f.time, 4096.)));

    const GLfloat spacingZ[4] = {
        mode == 2 ? 1.25f : 1.35f, mode == 2 ? 2.8f : 3.2f,
        mode == 2 ? 6.4f : 7.4f, mode == 2 ? 14.0f : 15.0f};
    const double speedMps = mode == 2 ? (8.0 + 9.0 * double(strength))
                                      : (16.5 + 11.5 * double(strength));
    GLfloat phases[4];
    GLint cells[4];
    for (int i = 0; i < 4; ++i) {
      double travel = std::fmod(f.time * speedMps / double(spacingZ[i]), 4194304.);
      cells[i] = int(std::floor(travel));
      phases[i] = float(travel - cells[i]);
    }
    glUniform4fv(extremeParticles.loc("spacingZ"), 1, spacingZ);
    glUniform4fv(extremeParticles.loc("fallPhase"), 1, phases);
    glUniform4iv(extremeParticles.loc("fallCells"), 1, cells);

    float day = std::clamp(dot(n, f.sun) * 1.5f + .16f, .05f, 1.f);
    V3 primary = mode == 2 ? V3{.86f, .93f, 1.02f} * (.16f + .84f * day)
                           : V3{.84f, .56f, .27f} * (.14f + .86f * day);
    V3 secondary = mode == 2 ? V3{.64f, .76f, .90f} * (.16f + .82f * day)
                             : V3{.96f, .72f, .40f} * (.14f + .88f * day);
    if (display) {
      auto encode = [](float x) {
        x *= .81f;
        return std::pow(
            std::clamp(x * (2.51f * x + .03f) / (x * (2.43f * x + .59f) + .14f),
                       0.f, 1.f),
            1.f / 2.2f);
      };
      primary = {encode(primary.x), encode(primary.y), encode(primary.z)};
      secondary = {encode(secondary.x), encode(secondary.y), encode(secondary.z)};
    }
    extremeParticles.set("tintPrimary", primary);
    extremeParticles.set("tintSecondary", secondary);
    glEnable(GL_BLEND);
    glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO,
                        GL_ONE_MINUS_SRC_ALPHA);
    glDrawArrays(GL_TRIANGLES, 0, 4 * 16 * 16 * 12 * 6);
    glDisable(GL_BLEND);
  }
  void draw(GLuint scene, GLuint depth, GLuint out, int w, int h,
            const RenderFrame &f, bool display,
            const Surface *surface = nullptr,
            const ShadowBindings *shadows = nullptr, double clearance = 0.,
            GLuint mask = 0, GLuint volume = 0, GLuint column = 0,
            float waterDepth = 0.f, const canopy::Bindings &forest = {}, const std::vector<Axis> &mouths = {}, const MarineLight *marine = nullptr) {
    bool orbit = std::sqrt(dot(f.eye, f.eye)) - radius >
                 (orbitalResolution && !f.historyReset ? 80000.f : 100000.f);
    const int vq = std::clamp(volumetricQuality, 0, 3);
    int hw = vq == 3 ? (orbit ? (3 * w + 3) / 4 : (w + 1) / 2)
           : vq == 2 ? (orbit ? (w + 1) / 2 : std::max(1, (w + 2) / 3))
                     : std::max(1, (w + 3) / 4);
    int hh = vq == 3 ? (orbit ? (3 * h + 3) / 4 : (h + 1) / 2)
           : vq == 2 ? (orbit ? (h + 1) / 2 : std::max(1, (h + 2) / 3))
                     : std::max(1, (h + 3) / 4);
    int rw = hw, rh = hh;
    if (vq > 0 &&
        (w != width || h != height || hw != sampleW || hh != sampleH ||
         orbit != orbitalResolution)) {
      orbitalResolution = orbit;
      sampleW = hw;
      sampleH = hh;
      sample.resize(rw, rh);
      for (auto &layer : accumulated)
        layer.resize(hw, hh);
      width = w;
      height = h;
      hasHistory = false;
    } else if (vq == 0 && (w != width || h != height)) {
      width = w;
      height = h;
      hasHistory = false;
    }
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    glDisable(GL_BLEND);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_FRAMEBUFFER_SRGB);
    glBindVertexArray(triangle);
    float humidity = 0.f, sporeStrength = 0.f, aridity = 0.f;
    V3 radial = unit(f.eye);
    if (waterDepth <= 0.f && surface && shadows && clearance > -1. && clearance < 2100.) {
      auto province = surface->province(radial);
      aridity = geology::ease(.55f, .82f, province.dry) *
                (1.f - geology::ease(1200.f, 2100.f, float(clearance)));
      float reach = radial.y > .99f
                        ? std::max(std::abs(radial.x), std::abs(radial.z)) *
                              radius / radial.y
                        : radius;
      float survey = 1.f - geology::ease(16000.f, 24000.f, reach);
      float forest = std::max(survey, geology::ease(.10f, .35f, province.wet));
      float source = std::max(forest, geology::ease(.10f, .45f, province.belt));
      float wlBand = geology::ease(.42f, .55f, std::abs(radial.z)) *
                     (1.f - geology::ease(.88f, .95f, dot(radial, mountainRegion()))) *
                     (1.f - geology::ease(.92f, .97f, dot(radial, jungleRegion())));
      source = std::max(source, wlBand * .85f);
      humidity = source * (1.f - geology::ease(.18f, .50f, province.dry)) *
                 (1.f - geology::ease(1000.f, 2100.f, float(clearance))) *
                 geology::ease(-1.f, 0.f, float(clearance));
      sporeStrength = humidity * forest *
                      (1.f - geology::ease(30.f, 60.f, float(clearance)));
    }
    const bool exActive = extremeController.active();
    const auto &exState = extremeController.lastFrame();
    const float exKind = exActive ? float(int(extremeController.config().kind)) : 0.f;
    const float exIntensity = exActive ? extremeController.config().clampedIntensity() : 0.f;
    const float exClock = exActive ? float(std::fmod(f.time, 4096.)) : 0.f;
    float mountainAir=0.f;
    if(waterDepth<=0.f && surface && shadows && clearance>=0. && clearance<5500.) {
      float province=geology::ease(.88f,.96f,dot(radial,mountainRegion()));
      float cirque=geology::ease(.9994f,.9998f,dot(radial,unit(V3{-.009f,1.f,-.020f})));
      mountainAir=std::max(province,cirque)*(1.f-geology::ease(3800.f,5500.f,float(clearance)));
      if (exActive && extremeController.config().kind == extreme_weather::Kind::Blizzard)
        mountainAir = std::max(mountainAir, exIntensity * (1.f - geology::ease(3800.f, 5500.f, float(clearance))));
    }
    if (caveEnclosure > .01f) {
      // Enclosed subterranean rock vaults exclude exterior alpine mist, blowing snow,
      // desert haze, and outdoor pollen motes.
      const float openAir = 1.f - geology::ease(.12f, .68f, caveEnclosure);
      humidity *= openAir;
      sporeStrength *= openAir;
      aridity *= openAir;
      mountainAir *= openAir;
    }
    if (const char *humScale = std::getenv("OUTCROP_HUMIDITY_SCALE")) {
      float s = std::strtof(humScale, nullptr);
      if (std::isfinite(s) && s >= 0.f) {
        humidity *= std::clamp(s, 0.f, 4.f);
        sporeStrength *= std::clamp(s, 0.f, 4.f);
      }
    }
    air = {};
    sporeAir = sporeStrength;
    static const bool mundaneAir = [] {
      const char *v = std::getenv("OUTCROP_MUNDANE_AIR");
      return !(v && (!std::strcmp(v, "off") || !std::strcmp(v, "0")));
    }();
    if (mundaneAir && surface && shadows && clearance > -1. && clearance < 1000.) {
      auto province = surface->province(radial);
      mundane::Site site;
      site.wet = province.wet;
      site.dry = province.dry;
      site.mountain = std::max(
          geology::ease(.88f, .96f, dot(radial, mountainRegion())),
          geology::ease(.9994f, .9998f, dot(radial, unit(V3{-.009f, 1.f, -.020f}))));
      site.woodland = geology::ease(.42f, .55f, std::abs(radial.z)) *
                      (1.f - geology::ease(.88f, .95f, dot(radial, mountainRegion()))) *
                      (1.f - geology::ease(.92f, .97f, dot(radial, jungleRegion())));
      site.monsoon = geology::ease(.998f, .9997f, dot(radial, jungleRegion()));
      site.clearanceM = float(clearance);
      site.groundM = float(std::sqrt(inner(f.eyeD, f.eyeD)) - radius - clearance);
      site.waterDepthM = waterDepth;
      site.sunElevation = dot(radial, f.sun);
      site.caveEnclosure = caveEnclosure;
      site.viewEnclosure = caveAhead;
      site.snowpackM = surface->seasonGrid().sample(radial).climate.snowpackM;
      site.rain = localRain(f.eye, activeForecast(f.time)) * rainExposure;
      air = mundane::classify(site);
      gustLoad = (.68f + 1.35f * std::clamp(site.rain, 0.f, 1.f) +
                  1.05f * localDustStrength(dustFront(f.time), radial, 0.f)) * windScale;
    }
    bool humid = vq > 0 && (humidity > 0.f || mountainAir > 0.f || aridity > 0.f || air.shafts > 0.f);
    airCharts = vq >= 2 && (humid || air.motes > 0.f || air.litter > 0.f);
    if (vq > 0 && (humid || airCharts))
      prepareHumidity(*surface, cubePoint(radial));
    glBindTextureUnit(0, depth);
    glBindTextureUnit(3, climateAtlas);
    glBindTextureUnit(4, base);
    glBindTextureUnit(5, detail);
    glBindTextureUnit(6, weatherMap);
    glBindTextureUnit(13, jitterTile);
    updateMap(f.time);
    float ty = std::tan(f.fov * .5f);
    V3 right = f.right * (ty * f.aspect), up = f.up * ty;
    // Deep underwater (well below any wave trough), mediumMask.r == 1 across
    // the entire screen, so weatherResolve replaces sky/clouds/aerial 100%
    // with the underwater medium and rain discards every fragment.
    const bool deepSubmerged =
        mask != 0 && waterDepth > 80.f && ecoOverlayMode == 0;
    float localFlash = 0.f;
    std::array<float, 4> flashes{};
    std::optional<gpu_prof::GpuProfiler::Detail> stage;
    if (!deepSubmerged) {
      stage.emplace("wx.sky_aerial");
      prepareSky(f.eye, f.sun, f.sunOcclusion);
      if (f.moonIrradiance > 0.f)
        atmosphere.updateSky(f.eye, f.moonDirection, 0.f, true);
      atmosphere.bind();
      float cx = float(std::cos(cloudFlowAngle(f.time))),
            cy = float(std::sin(cloudFlowAngle(f.time)));
      if (f.historyReset || !hasHistory)
        weatherFrame = 0;
      double phase =
          std::fmod(double(weatherFrame % 1048576) * .618033988749895, 1.);
      float sx = ((weatherFrame & 1) ? .25f : -.25f) / rw,
            sy = ((weatherFrame & 2) ? .25f : -.25f) / rh;
      auto dust = dustFront(f.time);
      if (exActive && exState.hasLocalHaboob)
        dust = exState.localHaboob;
      float change = exActive ? std::abs(exState.flashStrength - lastExtremeFlash) : 0.f;
      V3 centers[4];
      GLfloat cells[16];
      for (int i = 0; i < 4; i++) {
        flashes[i] = lightningPulse(i, f.time);
        centers[i] = lightningLocation(i, f.time);
        V3 center = vortexCenter(i, f.time);
        cells[4 * i] = center.x;
        cells[4 * i + 1] = center.y;
        cells[4 * i + 2] = center.z;
        cells[4 * i + 3] = AirColumn::seaRadius / vortices[i].radiusKm;
        V3 delta = (radial - centers[i]) * AirColumn::seaRadius;
        localFlash += flashes[i] * std::exp(-dot(delta, delta) * .023f);
        change = std::max(change, std::abs(flashes[i] - lastFlash[i]));
      }
      atmosphere.updateAerial(f, right, up, cx, cy, cells);
      stage.emplace("wx.volumes");
      if (vq > 0) {
      const float stepScale = vq == 3 ? 1.0f : (vq == 2 ? 0.65f : 0.45f);
      Program &volumes = humid ? humidVolumes : clouds;
      volumes.use();
      volumes.set("volumetricStepScale", stepScale);
      if (humid) {
        forest.bind(volumes);
        Shadows::bind(volumes, *shadows, f.eyeD, 15);
        const auto &fine = groundCharts[0], &valley = groundCharts[1];
        glBindTextureUnit(9, fine.texture);
        glBindTextureUnit(10, valley.texture);
        glBindTextureUnit(11, ridgeSnowline);
        volumes.set("chartFace", fine.face);
        volumes.set("chartCentres", fine.x, fine.y, valley.x, valley.y);
        V3 wind=surfaceWind(radial,f.time);
        if (exActive)
          wind = wind * extreme_weather::windMultiplier(extremeController.config());
        float speed=std::sqrt(dot(wind,wind));
        volumes.set("alpineWind",wind.x,wind.y,wind.z,speed);
        // Each texture origin wraps at its own full period. Double precision
        // keeps long-running forecasts continuous across the wrap.
        auto advect=[&](double scale) {
          Axis dir=axis(wind)*(1. / std::max(.01f,speed));
          Axis point=f.eyeD-axis(wind)*f.time;
          point=point-dir*(.81*inner(point,dir));
          return V3{float(std::remainder(point.x/scale,1.)),
                    float(std::remainder(point.y/scale,1.)),
                    float(std::remainder(point.z/scale,1.))};
        };
        volumes.set("driftOrigin",advect(113.));
        volumes.set("streamerOrigin",advect(437.));
        auto climate=surface->seasonGrid().sample(radial).climate;
        float settled=geology::ease(.004f,.052f,climate.snowpackM);
        float line=2350.f+std::clamp(climate.tempC*17.f,-430.f,450.f);
        volumes.set("alpineAir",mountainAir,snowTransportWind,bannerElevation,line+settled*(-520.f-line));
        volumes.set("humidityFade", humidity);
        float frontLoad = localDustStrength(dust, radial, 0.f);
        const auto &terrain = surface->field().terrain;
        bool outback = dot(radial, geology::plates()[4].center) > dot(radial, desertRegion());
        auto prevailing = outback ? terrain.windOutback : terrain.windMain;
        V3 sandWind = V3{prevailing.x, prevailing.y, prevailing.z} * (1.f - frontLoad) +
                      dust.wind * frontLoad;
        volumes.set("sandDirection", unit(sandWind - radial * dot(sandWind, radial)));
        volumes.set("sandLoad", aridity * windScale * (.62f + 1.85f * frontLoad));
        volumes.set("sandTravel", float(std::fmod(f.time * 5. * windScale, 4096.)));
        volumes.set("monsoon", geology::ease(.998f, .9997f, dot(radial, jungleRegion())));
        float wlSnow = geology::ease(.008f, .065f, climate.snowpackM);
        float wlAir = geology::ease(.42f, .55f, std::abs(radial.z)) *
                      (1.f - geology::ease(.88f, .95f, dot(radial, mountainRegion()))) *
                      (1.f - geology::ease(.92f, .97f, dot(radial, jungleRegion()))) *
                      (1.f - wlSnow);
        volumes.set("woodlandAir", wlAir);
        volumes.set("sunbeamAir", vq >= 2 ? air.shafts * 2.2e-4f : 0.f,
                    air.shaftHeightM);
        volumes.set("sunbeamLobe", air.shaftSide, air.shaftForward);
        volumes.set("sunbeamTint", air.moteSun * .52f);
        volumes.set("eyeAltitude",
                    float(std::sqrt(inner(f.eyeD, f.eyeD)) - radius));
        volumes.set("noiseOrigin",
                    V3{float(std::remainder(f.eyeD.x - f.time * .43, 192.)),
                       float(std::remainder(f.eyeD.y + f.time * .16, 192.)),
                       float(std::remainder(f.eyeD.z - f.time * .29, 192.))});
      }
      viewUniforms(volumes, f, right, up);
      float nightW = nightWeightFromSunElev(dot(radial, f.sun));
      volumes.set("moonDirection", f.moonDirection);
      volumes.set("moonIrradiance", f.moonIrradiance);
      volumes.set("nightWeight", nightW);
      volumes.set("sunOcclusion", f.sunOcclusion);
      volumes.set("hasClimate", int(climateAtlas != 0));
      volumes.set("sampleOffset", sx, sy);
      volumes.set("noisePhase", float(phase));
      volumes.set("flow", cx, cy);
      volumes.set("rollTime", float(std::remainder(f.time * .008, weatherTau)));
      volumes.set("dustHead", dust.center.x, dust.center.y, dust.center.z,
                  dust.strength);
      volumes.set("dustWind", dust.wind);
      volumes.set("exposureToRain", rainExposure);
      volumes.set("footprint", 2.f * ty / rh);
      volumes.set("extremeWeather", exKind, exIntensity,
                  exActive ? exState.flashStrength : 0.f, exClock);
      volumes.set("extremeFocusKm", exState.flashCloudKm.x, exState.flashCloudKm.y,
                  exState.flashCloudKm.z, exActive ? exState.icFlashStrength : 0.f);
      volumes.set("extremeStrikeKm", exState.flashGroundKm.x, exState.flashGroundKm.y,
                  exState.flashGroundKm.z, 0.f);
      glUniform4fv(volumes.loc("storms[0]"), 4, cells);
      glUniform3fv(volumes.loc("flashCenter[0]"), 4, &centers[0].x);
      glUniform4fv(volumes.loc("flash"), 1, flashes.data());
      glBindFramebuffer(GL_DRAW_FRAMEBUFFER, sample.fbo);
      glViewport(0, 0, rw, rh);
      glDrawArrays(GL_TRIANGLES, 0, 3);
      stage.emplace("wx.history");
      Layer &read = accumulated[readIndex], &write = accumulated[1 - readIndex];
      glBindTextureUnit(9, sample.light);
      glBindTextureUnit(10, sample.moments);
      glBindTextureUnit(11, read.light);
      glBindTextureUnit(12, read.moments);
      glBindFramebuffer(GL_DRAW_FRAMEBUFFER, write.fbo);
      glViewport(0, 0, hw, hh);
      history.use();
      viewUniforms(history, f, right, up);
      history.set("sampleOffset", sx, sy);
      Axis eyeDelta = f.eyeD - previous.eyeD;
      bool continuous = hasHistory && !f.historyReset && wasHumid == humid &&
                        f.reversedZ == previous.reversedZ &&
                        std::abs(f.time - previous.time) < 3. &&
                        inner(eyeDelta, eyeDelta) < 1e10 &&
                        dot(f.forward, previous.forward) > .72f;
      history.set("useHistory", int(continuous));
      history.set("flashChange", change);
      history.set("eyeDeltaKm", (eyeDelta * .001).render());
      float prevY = std::tan(previous.fov * .5f);
      history.set("prevForward", previous.forward);
      history.set("prevRight",
                  previous.right * (1.f / (prevY * previous.aspect)));
      history.set("prevUp", previous.up * (1.f / prevY));
      history.set("prevJitter", previous.jitterX, previous.jitterY);
      glDrawArrays(GL_TRIANGLES, 0, 3);
      glBindTextureUnit(9, write.light);
      glBindTextureUnit(10, write.moments);
      }
    }
    stage.emplace("wx.resolve");
    glBindTextureUnit(3, scene);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, out);
    glViewport(0, 0, w, h);
    resolve.use();
    if (surface)
      surface->bindSeasons();
    if (ecoOverlayMode >= 2)
      glBindTextureUnit(23, climateAtlas);
    if (ecoOverlayMode >= 4 && surface)
      surface->bindFaunaOverlay();
    float localFire = surface && clearance < 300. && waterDepth <= 0.f
                          ? surface->seasonGrid().fireIntensity(unit(f.eye))
                          : 0.f;
    glBindTextureUnit(21, atmosphere.lunarSkyView());
    float resolveNightW = nightWeightFromSunElev(dot(radial, f.sun));
    resolve.set("moonDirection", f.moonDirection);
    resolve.set("moonIrradiance", f.moonIrradiance);
    resolve.set("moon2Direction", f.moon2Direction);
    resolve.set("moon2Irradiance", f.moon2Irradiance);
    resolve.set("nightWeight", resolveNightW);
    resolve.set("skyClock", float(std::fmod(f.time, 65536.)));
    resolve.set("headlampPosRange", f.headlamp.originRel.x, f.headlamp.originRel.y,
                f.headlamp.originRel.z, f.headlamp.range);
    resolve.set("headlampDirIntensity", f.headlamp.direction.x, f.headlamp.direction.y,
                f.headlamp.direction.z, f.headlamp.intensity * resolveNightW);
    resolve.set("headlampColorCone", f.headlamp.color.x, f.headlamp.color.y,
                f.headlamp.color.z, f.headlamp.outerCos);
    resolve.set("localFire", localFire);
    resolve.set("desertHeat", aridity * (1.f - geology::ease(40.f, 520.f, float(clearance))));
    resolve.set("desertHaze", aridity);
    resolve.set("ashClearance", float(clearance));
    resolve.set("ashClock", float(std::fmod(f.time, 16384.)));
    resolve.set("waterDepth", waterDepth);
    std::array<MarineLight::Vec4, 12> vents{};
    int count = int(std::min(vents.size(), mouths.size()));
    for (int i = 0; i < count; ++i) {
      Axis mouth = mouths[i];
      V3 p = (mouth - f.eyeD).render();
      auto cell = [](double metres) { return uint32_t(int32_t(std::round(metres))); };
      uint32_t seed = geology::hash(cell(mouth.x) ^ geology::hash(cell(mouth.y)) ^
                                    geology::hash(cell(mouth.z) + 137u));
      vents[i] = {p.x, p.y, p.z, float(seed >> 8) / 16777216.f};
    }
    resolve.set("smokerCount", count);
    if (marine && count) marine->bindSpots(resolve);
    if(count) {
      glUniform4fv(resolve.loc("smokerMouth[0]"), count, vents[0].data());
      resolve.set("ventClock",float(f.time));
    }
    if (waterDepth > 0.f)
      glBindTextureUnit(19, columnMap);
    resolve.set("ecoOverlayMode", ecoOverlayMode);
    if (ecoOverlayMode >= 4)
      resolve.set("migrationPhase",
                  float(std::remainder(f.time * .7, weatherTau)));
    viewUniforms(resolve, f, right, up);
    glBindTextureUnit(20, mask);
    glBindTextureUnit(18, volume);
    glBindTextureUnit(19, column ? column : columnMap);
    resolve.set("hasMedium", int(mask != 0));
    resolve.set("volumetricsOn", int(vq > 0));
    resolve.set("displayResolve", int(display));
    if (GLint loc = resolve.loc("moonMineScar[0]"); loc >= 0)
      glUniform4fv(loc, 4, moonMineScar[0].data());
    if (GLint loc = resolve.loc("moonMineMeta[0]"); loc >= 0)
      glUniform4fv(loc, 4, moonMineMeta[0].data());
    resolve.set("moonMineTime", float(f.time));
    resolve.set("extremeWeather", exKind, exIntensity,
                exActive ? exState.flashStrength : 0.f, exClock);
    resolve.set("extremeFocusKm", exState.flashCloudKm.x, exState.flashCloudKm.y,
                exState.flashCloudKm.z, exActive ? exState.icFlashStrength : 0.f);
    resolve.set("extremeStrikeKm", exState.flashGroundKm.x, exState.flashGroundKm.y,
                exState.flashGroundKm.z,
                exActive ? (extreme_weather::blizzardExtinctionPerKm(extremeController.config()) +
                            extreme_weather::sandstormExtinctionPerKm(extremeController.config()))
                         : 0.f);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    stage.emplace("wx.rain_fx");
    wasHumid = humid;
    if (!deepSubmerged && (waterDepth <= 0.f || mask != 0)) {
      float rainStrength = localRain(f.eye, activeForecast(f.time)) * rainExposure;
      float flashGlow = localFlash;
      float stormRainMode = 0.f;
      if (exActive) {
        rainStrength = std::clamp(
            std::max(rainStrength,
                     extreme_weather::rainBoost(extremeController.config()) * rainExposure),
            0.f, 1.f);
        flashGlow += exState.flashStrength * 1.35f;
        if (extremeController.config().kind == extreme_weather::Kind::Lightning)
          stormRainMode = exIntensity;
      }
      rain(f, w, h, rainStrength, flashGlow, display, mask, stormRainMode);
      if (exActive) {
        if (exState.hasBolt && !exState.eyeRelSegments.empty())
          drawLightningBolts(f, w, h, exState, depth, mask);
        if (extremeController.config().kind == extreme_weather::Kind::Blizzard ||
            extremeController.config().kind == extreme_weather::Kind::Sandstorm)
          drawExtremeParticles(f, w, h, int(extremeController.config().kind),
                               exIntensity, display, depth, mask, exState);
      }
    }
    stage.reset();
    if (deepSubmerged || vq == 0) {
      hasHistory = false;
    } else {
      ++weatherFrame;
      readIndex = 1 - readIndex;
      previous = f;
      hasHistory = true;
      lastFlash = flashes;
      lastExtremeFlash = exActive ? exState.flashStrength : 0.f;
    }
    skyPrepared = false;
    glActiveTexture(GL_TEXTURE0);
  }

public:
  int ecoOverlayMode = 0;
  float rainExposure = 1, windScale = 1, caveEnclosure = 0, caveAhead = 0;
  std::array<std::array<float, 4>, 4> moonMineScar{};
  std::array<std::array<float, 4>, 4> moonMineMeta{};
  float photoCloudBias = 0.f;
  Weather() {
    glGenVertexArrays(1, &triangle);
    makeNoise();
    weatherMap = Atmosphere::texture(GL_TEXTURE_2D, GL_RGBA16F, 1024, 512);
    columnMap = Atmosphere::texture(GL_TEXTURE_2D, GL_RGBA16F, 1024, 512);
    glTextureParameteri(columnMap, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTextureParameteri(weatherMap, GL_TEXTURE_WRAP_S, GL_REPEAT);
  }
  ~Weather() {
    glDeleteVertexArrays(1, &triangle);
    if (boltBuffer)
      glDeleteBuffers(1, &boltBuffer);
    GLuint textures[] = {base,
                         detail,
                         jitterTile,
                         weatherMap, columnMap,
                         groundCharts[0].texture,
                         groundCharts[1].texture, ridgeSnowline};
    glDeleteTextures(GLsizei(std::size(textures)), textures);
  }
  void setExtremeWeather(const extreme_weather::Config &cfg) {
    bool wasActive = extremeController.active();
    auto prevKind = extremeController.config().kind;
    extremeController.configure(cfg);
    if (wasActive != extremeController.active() || prevKind != cfg.kind)
      hasHistory = false;
  }
  const extreme_weather::Config &extremeWeatherConfig() const noexcept {
    return extremeController.config();
  }
  const extreme_weather::FrameState &extremeWeatherState() const noexcept {
    return extremeController.lastFrame();
  }
  const extreme_weather::FrameState &advanceExtremeWeather(
      double time, Axis eyeD, V3 forward, V3 right,
      const std::function<double(V3)> &floorAt = {}) {
    return extremeController.update(time, eyeD, forward, right, floorAt);
  }
  void setVolumetricQuality(int q) {
    q = std::clamp(q, 0, 3);
    if (q != volumetricQuality) {
      volumetricQuality = q;
      hasHistory = false;
    }
  }
  int currentVolumetricQuality() const { return volumetricQuality; }
  GLuint cloudShapeTexture() const { return base; }
  GLuint cloudMapTexture() const { return weatherMap; }
  GLuint waterColumnMap(double time) {
    if (std::floor(time) != mapTick) {
      glBindTextureUnit(3, climateAtlas);
      glBindTextureUnit(4, base);
      updateMap(time);
    }
    return columnMap;
  }
  void setClimate(GLuint provinces, MoistureSource evaporation = {}) {
    climateAtlas = provinces;
    moisture = std::move(evaporation);
    forecastTick = mapTick = std::numeric_limits<double>::infinity();
    hasHistory = false;
  }
  SkyProbeBindings currentSkyProbe(V3 eye, double time, float sunOcclusion = 0.f,
                                   const V3 *sunOverride = nullptr) const {
    V3 sun = sunOverride ? *sunOverride : sunDirection(time), n = unit(eye);
    float mu = dot(n, sun);
    float h =
        std::max(0.f, .001f * std::sqrt(dot(eye, eye)) - AirColumn::seaRadius);
    prepareSky(eye, sun, sunOcclusion);
    SkyProbeBindings p;
    p.skyLut = atmosphere.skyView();
    p.zenithColor = atmosphere.probeColor(h, mu, false);
    p.horizonColor = atmosphere.probeColor(h, mu, true);
    p.groundBounce = p.zenithColor * .095f + p.horizonColor * .045f;
    V3 tau = AirColumn::sunlightDepth(h, mu);
    p.sunTransmittance = {std::exp(-tau.x), std::exp(-tau.y), std::exp(-tau.z)};
    p.wetness = std::clamp(localRain(eye, activeForecast(time)) * rainExposure,
                           0.f, 1.f);
    auto dust = dustFront(time);
    p.dustIntensity = localDustStrength(dust, n, h);
    for (int i = 0; i < 4; i++) {
      V3 delta = (n - lightningLocation(i, time)) * AirColumn::seaRadius;
      p.lightningFlash +=
          lightningPulse(i, time) * std::exp(-dot(delta, delta) * .023f);
    }
    if (extremeController.active()) {
      const auto &ex = extremeController.lastFrame();
      const float I = extremeController.config().clampedIntensity();
      switch (extremeController.config().kind) {
      case extreme_weather::Kind::Lightning:
        p.wetness = std::clamp(std::max(p.wetness, .82f * I * rainExposure), 0.f, 1.f);
        p.lightningFlash += ex.flashStrength * .52f + ex.icFlashStrength * .18f;
        break;
      case extreme_weather::Kind::Blizzard:
        p.wetness = std::clamp(std::max(p.wetness, .55f * I), 0.f, 1.f);
        break;
      case extreme_weather::Kind::Sandstorm:
        p.dustIntensity = std::clamp(std::max(p.dustIntensity, .72f * I), 0.f, 1.f);
        break;
      case extreme_weather::Kind::None:
        break;
      }
    }
    return p;
  }
  // Motes, drifting leaves and seeds, and overhead gliders, drawn over the
  // resolved weather. Call after compositeHDR() for the same frame.
  void drawMundaneAir(GLuint sceneDepth, GLuint outHdrFbo, int w, int h,
                      const RenderFrame &f, const Surface *surface,
                      const ShadowBindings *shadows) {
    if (volumetricQuality < 2 || !surface || !shadows)
      return;
    bool spores = airCharts && sporeAir > 0.f;
    if (!spores && air.motes <= 0.f && air.litter <= 0.f && air.gliders <= .01f)
      return;
    glBindFramebuffer(GL_FRAMEBUFFER, outHdrFbo);
    glViewport(0, 0, w, h);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    glBindVertexArray(triangle);
    glBindTextureUnit(0, sceneDepth);
    if (air.gliders > .01f)
      drawGliders(f, w, h, *surface, *shadows);
    if (air.litter > 0.f)
      drawLitter(f, w, h, *surface, *shadows);
    if (spores || air.motes > 0.f)
      drawMotes(f, w, h, *surface, *shadows);
    glActiveTexture(GL_TEXTURE0);
  }
  void compositeHDR(GLuint sceneColor, GLuint sceneDepth, GLuint outHdrFbo,
                    int w, int h, const RenderFrame &frame,
                    const Surface *surface = nullptr,
                    const ShadowBindings *shadows = nullptr,
                    double clearance = 0., GLuint mask = 0, GLuint volume = 0,
                    GLuint column = 0, float waterDepth = 0.f, const canopy::Bindings &forest = {}, const std::vector<Axis> &mouths = {}, const MarineLight *marine = nullptr) {
    draw(sceneColor, sceneDepth, outHdrFbo, w, h, frame, false, surface,
         shadows, clearance, mask, volume, column, waterDepth, forest, mouths, marine);
  }
  void composite(GLuint color, GLuint depth, int w, int h, V3 eye, V3 forward,
                 V3 right, V3 up, float fov, float aspect, float nearZ,
                 float farZ, double time) {
    GLint target;
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &target);
    RenderFrame f;
    f.eye = eye;
    f.eyeD = axis(eye);
    f.forward = forward;
    f.right = right;
    f.up = up;
    f.fov = fov;
    f.aspect = aspect;
    f.nearZ = nearZ;
    f.farZ = farZ;
    f.time = time;
    f.sun = sunDirection(time);
    f.historyReset = !hasHistory;
    f.reversedZ = false;
    draw(color, depth, GLuint(target), w, h, f, true);
  }
};
} // namespace planet
