// Mundane-place air: every sunlit land biome gets motes and sun shafts, both
// follow the cascaded shadow maps, and the shipped shaders keep their flux.
#define main outcrop_main
#include "main.cpp"
#undef main

namespace {
using namespace planet;
void require(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}
float luminance(V3 c) { return .2126f * c.x + .7152f * c.y + .0722f * c.z; }

// Biome-universal activation, on the CPU side that feeds the shaders.
void biomes() {
  auto site = [](float wet, float dry, float mountain, float woodland, float monsoon) {
    mundane::Site s;
    s.wet = wet;
    s.dry = dry;
    s.mountain = mountain;
    s.woodland = woodland;
    s.monsoon = monsoon;
    return s;
  };
  const mundane::Site woodland = site(.22f, .12f, 0, 1, 0), jungle = site(.8f, .02f, 0, 0, 1),
                      riparian = site(.18f, .30f, 0, 0, 0), canyon = site(.02f, .92f, 0, 0, 0),
                      highlands = site(.10f, .25f, 1, 0, 0);
  const mundane::Site lands[] = {woodland, jungle, riparian, canyon, highlands};
  for (const auto &s : lands) {
    mundane::Air a = mundane::classify(s);
    require(a.motes > .3f, "a sunlit land biome has no motes");
    require(a.shafts > .2f, "a sunlit land biome has no sun shafts");
    require(a.gliders > .3f, "a sunlit land biome has no gliders");
    require(a.litter > .1f, "a sunlit land biome has no drifting litter");
    require(luminance(a.moteSun) > 1.5f, "sunlit motes are too dim to read as bokeh");
  }
  // The palette follows the province: warm spores, neutral dust, cold glitter.
  V3 j = mundane::classify(jungle).moteSun, d = mundane::classify(canyon).moteSun,
     h = mundane::classify(highlands).moteSun;
  require(j.x / j.z > d.x / d.z && d.x / d.z > h.x / h.z, "biome mote tints are not ordered");
  require(mundane::classify(canyon).leafShare == 0.f, "leaves fall in the open desert");
  require(mundane::classify(woodland).leafShare > .9f, "woodland sheds no leaves");

  auto off = [&](mundane::Site s, const char *why) {
    mundane::Air a = mundane::classify(s);
    require(a.motes == 0.f && a.shafts == 0.f, why);
  };
  mundane::Site s = woodland;
  s.waterDepthM = 3;
  off(s, "motes drawn under water");
  require(mundane::classify(s).gliders == 0.f && mundane::classify(s).litter == 0.f,
          "litter or gliders drawn under water");
  s = woodland;
  s.groundM = -40;
  off(s, "motes drawn over the open sea");
  s = jungle;
  s.sunElevation = -.3f;
  off(s, "universal motes drawn at night");
  require(mundane::classify(s).gliders == 0.f, "gliders soar at night");
  s = canyon;
  s.clearanceM = 600;
  off(s, "motes drawn in high flight");
  s = canyon;
  s.caveEnclosure = 1;
  require(mundane::classify(s).shafts == 0.f && mundane::classify(s).gliders == 0.f,
          "outdoor shafts or gliders inside a sealed vault");
  require(mundane::classify(s).motes == 0.f, "outdoor motes inside a sealed vault");
  s.caveEnclosure = 0;
  s.viewEnclosure = 1;
  require(mundane::classify(s).motes == 0.f && mundane::classify(s).gliders > 0.f,
          "motes drawn under a vault the eye looks into, or gliders lost outside it");
  s.viewEnclosure = 0;
  s = woodland;
  s.rain = 1;
  require(mundane::classify(s).motes < .3f * mundane::classify(woodland).motes,
          "rain does not settle the motes");
  // Mineral dust thickens under a low sun and scatters wider than spores; the
  // target-locked forests keep one shaft strength all day.
  auto lowSun = [](mundane::Site at) {
    at.sunElevation = .16f;
    return mundane::classify(at);
  };
  require(lowSun(canyon).shafts > 2.5f * mundane::classify(canyon).shafts,
          "desert shafts do not thicken under a low sun");
  require(lowSun(highlands).shafts > 1.5f * mundane::classify(highlands).shafts,
          "highland shafts do not thicken under a low sun");
  require(lowSun(jungle).shafts == mundane::classify(jungle).shafts &&
              lowSun(woodland).shafts == mundane::classify(woodland).shafts,
          "forest shafts change with the sun's height");
  require(mundane::classify(canyon).shaftSide > 2.f * mundane::classify(jungle).shaftSide,
          "dry dust does not scatter wider than forest spores");
  // Classification is continuous across province borders.
  float previous = mundane::classify(site(.2f, 0, 0, 0, 0)).motes;
  for (int i = 1; i <= 200; ++i) {
    float now = mundane::classify(site(.2f, i / 200.f, 0, 0, 0)).motes;
    require(std::abs(now - previous) < .01f, "mote amount jumps across a province border");
    previous = now;
  }
}

// Gliders are a closed-form function of place and time.
void gliders() {
  mundane::Flock flock, again;
  std::array<mundane::Glider, mundane::maxGliders> a, b, c;
  auto ground = [](V3) { return 120.f; };
  Axis eye = normalized(Axis{.31, .82, .47}) * (double(radius) + 122.);
  double time = 4321.5;
  require(flock.gather(eye, time, 0.f, ground, a) == 0, "gliders without activity");
  int count = flock.gather(eye, time, 1.f, ground, a);
  require(count > 0 && count <= mundane::maxGliders, "no gliders over a living biome");
  require(again.gather(eye, time, 1.f, ground, b) == count, "glider count is not deterministic");
  require(flock.gather(eye, time + .05, 1.f, ground, c) == count, "gliders pop between frames");
  int sparse = again.gather(eye, time, .4f, ground, c);
  require(sparse <= count, "less activity drew more gliders");
  flock.gather(eye, time + .05, 1.f, ground, c);
  for (int i = 0; i < count; ++i) {
    Axis gap = a[i].position - b[i].position;
    require(inner(gap, gap) == 0., "glider position is not deterministic");
    double height = std::sqrt(inner(a[i].position, a[i].position)) - radius - 120.;
    require(height > 15. && height < 160., "glider outside its soaring band");
    Axis up = normalized(a[i].position);
    V3 lift = a[i].up, ahead = a[i].forward;
    require(std::abs(dot(lift, lift) - 1.f) < 1.e-3f && std::abs(dot(ahead, ahead) - 1.f) < 1.e-3f,
            "glider frame is not unit length");
    require(dot(lift, up.render()) > .6f, "glider banked past a soaring turn");
    require(std::abs(dot(ahead, up.render())) < .35f, "glider is not flying level");
    require(a[i].span > .5f && a[i].span < 2.8f, "glider span out of range");
    // The nearest bird in the next frame is this bird, one step along.
    double nearest = 1e30;
    for (int k = 0; k < count; ++k) {
      Axis step = c[k].position - a[i].position;
      nearest = std::min(nearest, inner(step, step));
    }
    require(std::sqrt(nearest) < 1.6, "glider teleported between frames");
  }
}

struct Maps {
  GLuint depth = 0, fbo = 0;
  ShadowBindings bindings;
  Maps() {
    glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &depth);
    glTextureStorage3D(depth, 1, GL_DEPTH_COMPONENT32F, 16, 16, 3);
    glTextureParameteri(depth, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
    glTextureParameteri(depth, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteri(depth, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glCreateFramebuffers(1, &fbo);
    glNamedFramebufferDrawBuffer(fbo, GL_NONE);
    glNamedFramebufferReadBuffer(fbo, GL_NONE);
    bindings.csmTexture = depth;
    bindings.valid = true;
  }
  ~Maps() {
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &depth);
  }
  // Fill a cascade through a depth framebuffer, as the renderer does. On
  // NVIDIA a texture clear can leave the comparison sampler reading old depth.
  void fill(int layer, float lit) {
    glNamedFramebufferTextureLayer(fbo, GL_DEPTH_ATTACHMENT, depth, 0, layer);
    glClearNamedFramebufferfv(fbo, GL_DEPTH, 0, &lit);
  }
  // Light-space x = scale * x + shift, y likewise, at a constant mid depth.
  void cascade(int layer, float scale, float shift, Axis origin) {
    auto &m = bindings.lightVP[layer].e;
    m.fill(0.f);
    m[0] = m[5] = scale;
    m[12] = shift;
    m[14] = .5f;
    m[15] = 1.f;
    bindings.cascadeOrigin[layer] = origin;
  }
};

// Sweep the shipped mote GLSL across a shadow edge and a cascade handoff.
void shadowGate(Axis eye) {
  auto p = buildProgram("test-mote-gate.comp",
                        std::string("#version 460 core\n") + mistShadow + mundane::moteGLSL +
                            mundane::moteKernelGLSL + canopy::backlitGLSL + R"GLSL(
    layout(local_size_x=1) in;
    layout(std430,binding=0) writeonly buffer Samples { vec4 result[]; };
    uniform vec3 sunTint;
    void main() {
      uint i=gl_GlobalInvocationID.x;
      vec3 at=vec3(.80+.20*float(i)/100.,0.,0.);
      float visible=moteSun(at), enclosure=moteEnclosure(at,vec3(1,0,0));
      // Flux through the quad for a sweep of depths and grain sizes.
      float depth=.3+.15*float(i), size=mix(.007,.052,float(i%7u)/6.), coverage, defocus;
      vec2 projection=vec2(1.03,1.83), pixel=vec2(2./1920.,2./1080.);
      vec2 footprint=moteDisc(size,depth,vec2(.03,7.5),projection,pixel,coverage,defocus);
      float flux=coverage*coverage*footprint.x*footprint.y/(size*size*projection.x*projection.y);
      if(defocus<0.||defocus>1.) flux=-1.;
      vec3 radiance=moteRadiance(.7,1.,moteBeam(visible,enclosure),sunTint,vec3(.025,.046,.040),
                                 vec2(-1.,1.),motePhase(.8,1.5));
      result[i]=vec4(visible,flux,dot(radiance,vec3(.2126,.7152,.0722)),enclosure);
      if(i==0u){
        // Both mote kernels carry the same flux over the quad.
        float sharp=0.,lens=0.;
        for(int y=0;y<128;++y)for(int k=0;k<128;++k){
          vec2 d=(vec2(k,y)+.5)/64.-1.;
          sharp+=moteSharp(dot(d,d)); lens+=moteLens(dot(d,d));
        }
        result[101]=vec4(sharp,lens,motePhase(-1.,1.5),motePhase(1.,1.5));
        result[102]=vec4(moteReach(18.,1.),moteReach(18.,0.),moteReach(6.,1.),moteReach(27.,1.));
        // A leaf seen straight into the sun: edge-on, face-on, 60 degrees off
        // the sun, and with the sun behind the eye.
        vec3 sun=vec3(0,0,1);
        result[103]=vec4(backlitRim(-sun,vec3(1,0,0),sun),backlitRim(-sun,sun,sun),
                         backlitRim(vec3(.866,0,-.5),vec3(0,1,0),sun),backlitRim(sun,vec3(1,0,0),sun));
      }
    }
  )GLSL");
  Maps maps;
  // Near map misses the sweep, the middle map covers it to x = .97 and the
  // far map covers everything: the same layout as the canopy handoff test.
  // The enclosure taps land 1 to 2.6 m off the sweep, on the far map alone.
  maps.cascade(0, 1.f, 3.f, eye);
  maps.cascade(1, 1.f, 2.125f, eye + Axis{2.125, 0, 0});
  maps.cascade(2, .1f, 1.f, eye + Axis{10, 0, 0});
  GLuint result;
  glCreateBuffers(1, &result);
  std::array<std::array<float, 4>, 104> samples{};
  glNamedBufferData(result, sizeof(samples), nullptr, GL_STREAM_READ);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, result);
  p->use();
  Shadows::bind(*p, maps.bindings, eye, 9);
  const V3 tint = mundane::classify(mundane::Site{}).moteSun;
  p->set("sunTint", tint);
  auto edge = [](float x) {
    float w = std::clamp((x - .84f) / .13f, 0.f, 1.f);
    return w * w * (3 - 2 * w);
  };
  const float shade = luminance(V3{.025f, .046f, .040f}) * .7f;
  float openSun = 0, shaft = 0;
  for (float middle : {0.f, 1.f})
    for (float far : {0.f, 1.f}) {
      maps.fill(1, middle);
      maps.fill(2, far);
      glDispatchCompute(101, 1, 1);
      glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
      glGetNamedBufferSubData(result, 0, sizeof(samples), samples.data());
      for (int i = 0; i <= 100; ++i) {
        float x = .8f + .2f * i / 100;
        // Four taps on a 4.5 cm tetrahedron: two each side of the sample.
        float sun = 0;
        for (float dx : {-.045f, .045f}) {
          float w = edge(x + dx);
          sun += .5f * ((1 - w) * middle + w * far);
        }
        require(std::abs(samples[i][0] - sun) < .0002f,
                "mote sun visibility does not follow the cascaded shadow maps");
        require(std::abs(samples[i][3] - (1.f - far)) < .0002f,
                "mote enclosure does not follow the cascaded shadow maps");
        require(std::abs(samples[i][1] - 1.f) < .001f, "a blurred or sub-pixel mote lost flux");
        float gate = sun * sun * (3 - 2 * sun) * (far > 0.f ? mundane::openSunGate : mundane::shaftGate);
        float expected = .7f * (shade / .7f + gate * luminance(tint) * mundane::phase(.8f, 1.5f));
        require(std::abs(samples[i][2] - expected) < 2.e-4f * (1.f + expected),
                "mote radiance is not gated by the shadow maps");
        if (i > 0) {
          float step = samples[i][0] - samples[i - 1][0];
          require(std::abs(step) < .05f, "mote lighting steps at the cascade fade");
          require(middle <= far ? step >= -1.e-5f : step <= 1.e-5f,
                  "mote lighting is not monotonic across the cascade fade");
        }
      }
      if (middle == 0.f && far == 0.f)
        for (int i = 0; i <= 100; ++i)
          require(samples[i][0] == 0.f && std::abs(samples[i][2] - shade) < 1.e-5f &&
                      samples[i][2] < .04f,
                  "a shadowed mote is not near invisible");
      if (middle == 1.f && far == 1.f)
        openSun = samples[0][2];
      if (middle == 1.f && far == 0.f)
        shaft = samples[0][2];
    }
  require(openSun > 3.f * shade, "a mote in open sun is lost");
  require(shaft > 3.f * openSun && shaft > 25.f * shade, "a mote in a sun shaft does not bloom");
  require(std::abs(samples[101][1] / samples[101][0] - 1.f) < .04f,
          "focused and defocused motes carry different flux");
  require(samples[101][3] > 12.f * samples[101][2], "motes do not scatter forward");
  const auto &reach = samples[102], &rim = samples[103];
  require(reach[0] > 3.f, "mid-ground motes inside a shaft do not hold as glints");
  require(reach[1] == 1.f && reach[2] == 1.f && reach[3] == 1.f,
          "mote reach gain leaks into open air, the near field or past 26 m");
  require(std::abs(rim[0] - canopy::backlitRimGain) < 1.e-5f && rim[1] > 0.f && rim[1] < .5f * rim[0],
          "a sun-backlit leaf edge gets no transmission lift");
  require(rim[2] < .08f * rim[0] && rim[3] == 0.f, "the backlit leaf lift is not tight about the sun");
  glDeleteBuffers(1, &result);
}

// March the shipped sun-shaft GLSL past a shadow block in the cascaded maps.
void shafts(Axis eye) {
  auto p = buildProgram("test-sun-shaft.comp",
                        std::string("#version 460 core\n") + mistShadow + sunShaftGLSL + R"GLSL(
    layout(local_size_x=1) in;
    layout(std430,binding=0) writeonly buffer Samples { vec4 result[]; };
    uniform vec2 air;
    uniform float above;
    // The near band of canopyMist along +x, 2 m above flat ground.
    vec2 march(vec2 dust, float neighbourAbove) {
      const vec3 sun=vec3(0,0,1);
      vec2 column=vec2(0);
      for(int i=0;i<60;++i){
        float d=.5+3.*(float(i)+.5), sunTap, sunShare;
        vec3 q=vec3(d,0,0);
        float w=3.*shaftStep(dust,q,2.,d,sunTap,sunShare);
        if(w<=0.) continue;
        vec3 beside=shaftNeighbour(sun,i);
        if(abs(dot(beside,sun))>1.e-4 || length(beside)<1.99 || length(beside)>10.01) w=-1.e9;
        w*=.5*(shaftShade(q+beside)+shaftShade(q-beside))*shaftClear(neighbourAbove);
        column+=vec2(w,d>34.?w:0.);
      }
      return column;
    }
    void main() {
      result[0]=vec4(march(air,above),march(vec2(2.*air.x,air.y),above).x,march(air,0.).x);
      vec3 tint=vec3(1.4,1.1,.6);
      vec2 lobe=vec2(.35,.25);
      result[1]=vec4(shaftGlow(tint,lobe,1.,0.,.2).g,shaftGlow(tint,lobe,1.,6.,.2).g,
                     shaftGlow(tint,lobe,0.,6.,.2).g,shaftGlow(tint,lobe,1.,50.,1.e4).g);
      result[2]=vec4(shaftDust(air,2.,200.),shaftDust(air,2.,1.),shaftDust(air,2.,40.),
                     shaftDust(air,400.,40.));
    }
  )GLSL");
  Maps maps;
  // The near map covers nothing here. The middle map is a block that ends
  // between 16.8 and 19.4 m from the eye; the far map covers everything.
  maps.cascade(0, 1000.f, 0.f, eye);
  maps.cascade(1, .05f, 0.f, eye);
  maps.cascade(2, 1.e-4f, 0.f, eye);
  maps.fill(0, 1.f);
  GLuint result;
  glCreateBuffers(1, &result);
  std::array<std::array<float, 4>, 3> samples{};
  glNamedBufferData(result, sizeof(samples), nullptr, GL_STREAM_READ);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, result);
  p->use();
  Shadows::bind(*p, maps.bindings, eye, 9);
  p->set("air", 4.4e-3f, 55.f);
  p->set("above", 10.f);
  auto run = [&](float block, float far) {
    maps.fill(1, block);
    maps.fill(2, far);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetNamedBufferSubData(result, 0, sizeof(samples), samples.data());
    return samples[0];
  };
  auto open = run(1.f, 1.f);
  require(open[0] == 0.f, "sun shafts veil open sunlit air");
  auto dark = run(0.f, 0.f);
  require(dark[0] == 0.f, "sun shafts glow in full shadow");
  auto edge = run(0.f, 1.f);
  std::printf("shaft column at a shadow edge %g, beyond it %g\n", edge[0], edge[1]);
  require(edge[0] > .003f, "sunlit dust beside a shadow draws no shaft");
  require(edge[1] == 0.f, "a shaft reaches into open air far from any shadow");
  require(std::abs(edge[2] / edge[0] - 2.f) < 1.e-3f, "shaft column is not linear in the dust");
  require(edge[3] == 0.f, "the inside of the ground counts as shadow beside a shaft");
  const auto &glow = samples[1], &dust = samples[2];
  require(glow[0] > 0.f && glow[1] > 2.f * glow[0], "shafts do not brighten toward the star");
  require(glow[2] == 0.f, "shafts glow without direct sun");
  require(glow[3] < 1.1f * (.35f + 6.f * .25f) + 1.e-3f, "a thick shaft does not saturate");
  require(dust[0] == 0.f && dust[1] == 0.f && dust[2] > 0.f && dust[3] < 1.e-3f * dust[2],
          "shaft dust leaves its band near the ground and the eye");
  glDeleteBuffers(1, &result);
}

// Draw the shipped mote, litter and glider programs into a small HDR target.
void programs(Axis eye) {
  Program motes{mundane::moteVertex.c_str(), mundane::moteFragment.c_str()},
      litter{mundane::litterVertex.c_str(), mundane::litterFragment},
      birds{mundane::gliderVertex.c_str(), mundane::gliderFragment};
  constexpr int big = 256, small = 64;
  GLuint color, sceneDepth, chart, fbo, vao;
  glCreateTextures(GL_TEXTURE_2D, 1, &color);
  glTextureStorage2D(color, 1, GL_RGBA32F, big, big);
  glCreateTextures(GL_TEXTURE_2D, 1, &sceneDepth);
  glTextureStorage2D(sceneDepth, 1, GL_R32F, big, big);
  const float open = 1.e-9f; // reversed depth: nothing in front of the air
  glClearTexImage(sceneDepth, 0, GL_RED, GL_FLOAT, &open);
  glCreateTextures(GL_TEXTURE_2D, 1, &chart);
  glTextureStorage2D(chart, 1, GL_RGBA16F, 128, 128);
  glTextureParameteri(chart, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glCreateFramebuffers(1, &fbo);
  glNamedFramebufferTexture(fbo, GL_COLOR_ATTACHMENT0, color, 0);
  glCreateVertexArrays(1, &vao);
  Maps maps;
  // The near map holds a 4 m wide column of air through the eye; the other
  // two hold the whole 64 m mote cell.
  maps.cascade(0, .5f, 0.f, eye);
  for (int i = 1; i < 3; ++i)
    maps.cascade(i, 1.f / 80.f, 0.f, eye);
  V3 up = normalized(eye).render();
  V3 forward = unit(cross(up, V3{.3f, .1f, -.9f})), right = unit(cross(forward, up));
  V3 sun = unit(up * .62f + forward * .70f + right * .2f);
  auto view = [&](Program &p, int size) {
    p.use();
    Shadows::bind(p, maps.bindings, eye, 15);
    p.set("forwardDir", forward);
    p.set("rightVec", right);
    p.set("upVec", up);
    p.set("sun", sun);
    p.set("radial", up);
    p.set("cameraJitter", 0.f, 0.f);
    p.set("projection", 1.83f, 1.83f);
    p.set("pixel", 2.f / size, 2.f / size);
    p.set("nearM", .24f);
    if (p.loc("chartFace") >= 0) {
      p.set("chartFace", cubePoint(up).face);
      p.set("chartCentre", 0.f, 0.f);
      p.set("eyeM", eye.render());
      p.set("gustFront", .09f, 0.f, .10f, .4f);
      p.set("gustCross", .05f, 0.f, -.05f, 1.1f);
      p.set("gustClock", V3{.7f, 2.1f, .68f});
    }
  };
  double peak = 0;
  auto total = [&](int size) {
    std::vector<float> pixels(size_t(size) * size * 4);
    glReadPixels(0, 0, size, size, GL_RGBA, GL_FLOAT, pixels.data());
    double sum = 0;
    peak = 0;
    for (size_t i = 0; i < pixels.size(); i += 4) {
      require(std::isfinite(pixels[i]) && pixels[i] >= 0.f, "mote layer wrote a bad pixel");
      double y = luminance(V3{pixels[i], pixels[i + 1], pixels[i + 2]});
      sum += y;
      peak = std::max(peak, y);
    }
    return sum / (double(size) * size);
  };
  glBindFramebuffer(GL_FRAMEBUFFER, fbo);
  glBindVertexArray(vao);
  glBindTextureUnit(0, sceneDepth);
  glBindTextureUnit(9, chart);
  glDisable(GL_DEPTH_TEST);
  glDisable(GL_CULL_FACE);
  const mundane::Air canyon = [] {
    mundane::Site s;
    s.dry = .92f;
    return mundane::classify(s);
  }();
  // Mean radiance of the mote layer for one biome, map state and target size.
  auto moteLayer = [&](float airAmount, float spores, float habitat, float lit, int size,
                       float column = -1.f) {
    const float cover[4] = {0, 0, 0, habitat};
    glClearTexImage(chart, 0, GL_RGBA, GL_FLOAT, cover);
    for (int i = 0; i < 3; ++i)
      maps.fill(i, i == 0 && column >= 0.f ? column : lit);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glViewport(0, 0, size, size);
    const float black[4] = {0, 0, 0, 1};
    glClearNamedFramebufferfv(fbo, GL_COLOR, 0, black);
    view(motes, size);
    motes.set("driftPhase", .3f);
    motes.set("eyeWrap", V3{1.f, 2.f, 3.f});
    motes.set("strength", spores);
    motes.set("monsoon", 0.f);
    motes.set("airAmount", airAmount);
    motes.set("sunTint", canyon.moteSun * mundane::moteGain);
    motes.set("sparkle", canyon.sparkle);
    motes.set("lens", mundane::moteLens[0], mundane::moteLens[1]);
    motes.set("firstMote", airAmount > 0.f ? 0 : mundane::nearMotes);
    glEnable(GL_BLEND);
    glBlendFuncSeparate(GL_ONE, GL_ONE, GL_ZERO, GL_ONE);
    glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4,
                          airAmount > 0.f ? mundane::moteCount : mundane::midMotes);
    glDisable(GL_BLEND);
    return total(size);
  };
  // A treeless desert floor, no habitat in the chart: the universal layer
  // alone must light up in sun and all but vanish in shadow.
  double sunlit = moteLayer(canyon.motes, 0.f, 0.f, 1.f, big), openPeak = peak,
         shaded = moteLayer(canyon.motes, 0.f, 0.f, 0.f, big), shadePeak = peak;
  // One shaft through shaded air: its motes bloom well above open-sun ones.
  double beam = moteLayer(canyon.motes, 0.f, 0.f, 0.f, big, 1.f), beamPeak = peak;
  std::cout << "mote layer mean/peak: open sun " << sunlit << '/' << openPeak << ", shade "
            << shaded << '/' << shadePeak << ", lone shaft " << beam << '/' << beamPeak << '\n';
  require(sunlit > 0. && openPeak > .02, "no visible motes in a sunlit treeless biome");
  require(shaded > 0. && sunlit > 3. * shaded, "motes are not gated by the shadow maps");
  // The per-mote gain of a shaft over open sun is checked in shadowGate().
  require(beam > 10. * shaded && beamPeak > 10. * shadePeak,
          "motes in a lone sun shaft do not bloom");
  require(moteLayer(0.f, 0.f, 0.f, 1.f, big) == 0., "motes drawn with the layer switched off");
  // The humid-forest spores still follow their habitat chart.
  require(moteLayer(0.f, 1.f, 1.f, 1.f, big) > 0. && peak > .01,
          "humid-forest spores went missing");
  require(moteLayer(0.f, 1.f, 0.f, 1.f, big) == 0., "spores drawn outside their habitat");
  // Sub-pixel flux conservation: a quarter of the resolution keeps the mean.
  double coarse = moteLayer(canyon.motes, 0.f, 0.f, 1.f, small);
  require(std::abs(coarse / sunlit - 1.) < .30, "mote brightness depends on resolution");

  glViewport(0, 0, big, big);
  for (int i = 0; i < 3; ++i)
    maps.fill(i, 1.f);
  const float forest[4] = {0, 1, 0, 1};
  glClearTexImage(chart, 0, GL_RGBA, GL_FLOAT, forest);
  const float black[4] = {0, 0, 0, 1};
  glEnable(GL_BLEND);
  glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE_MINUS_SRC_ALPHA);
  glClearNamedFramebufferfv(fbo, GL_COLOR, 0, black);
  view(litter, big);
  litter.set("leafWrap", V3{3.f, 5.f, 7.f});
  litter.set("tuftWrap", V3{11.f, 2.f, 9.f});
  litter.set("clock", 12.5f);
  litter.set("amount", 1.f);
  litter.set("leafShare", 1.f);
  litter.set("leafA", V3{.42f, .36f, .07f});
  litter.set("leafB", V3{.62f, .22f, .05f});
  glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, mundane::litterCount);
  require(total(big) > 0., "no drifting leaves under a forest canopy");
  glClearNamedFramebufferfv(fbo, GL_COLOR, 0, black);
  litter.set("amount", 0.f);
  glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, mundane::litterCount);
  require(total(big) == 0., "litter drawn with the layer switched off");

  // One soaring bird 20 m ahead and 8 m up, lit from above.
  const float white[4] = {1, 1, 1, 1};
  glClearNamedFramebufferfv(fbo, GL_COLOR, 0, white);
  view(birds, big);
  V3 at = forward * 20.f + up * 8.f;
  const float a[4] = {at.x, at.y, at.z, 1.2f}, b[4] = {right.x, right.y, right.z, 0.f},
              c[4] = {up.x, up.y, up.z, 1.f};
  glUniform4fv(birds.loc("gliderA[0]"), 1, a);
  glUniform4fv(birds.loc("gliderB[0]"), 1, b);
  glUniform4fv(birds.loc("gliderC[0]"), 1, c);
  glDrawArraysInstanced(GL_TRIANGLES, 0, mundane::gliderVertices, 1);
  double sky = total(big);
  require(sky < .9999 && sky > .95, "an overhead glider is missing or fills the sky");
  glDisable(GL_BLEND);
  glBindFramebuffer(GL_FRAMEBUFFER, 0);
  glDeleteVertexArrays(1, &vao);
  glDeleteFramebuffers(1, &fbo);
  glDeleteTextures(1, &chart);
  glDeleteTextures(1, &sceneDepth);
  glDeleteTextures(1, &color);
}
} // namespace
int main() {
  try {
    biomes();
    gliders();
    // Any compiler or linker remark in the shipped shaders fails the test.
    setenv("OUTCROP_STRICT_SHADER_LOG", "1", 1);
    Display display;
    Options options;
    options.width = options.height = 64;
    options.capture = "hidden";
    display.open(options);
    Axis eye{432107.437, 318761.589, -215000.271};
    shadowGate(eye);
    shafts(eye);
    programs(eye);
    require(glGetError() == GL_NO_ERROR, "mundane air GPU test produced GL error");
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
