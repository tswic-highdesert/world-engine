#pragma once
#include "planet_shadow_cache.hpp"

namespace planet {
inline constexpr char farShadowGLSL[] = R"GLSL(
// farHeight stores the terrain plus the cover-weighted crown height of the
// forest standing on it, so distant forests shade without another lookup.
uniform samplerCube farHeight;
uniform int uFastFarShadow;
float farShadow(vec3 up, float altitude, vec3 sunDir, float start) {
  const float R = WORLD_RADIUS_M;
  // Start on the coarse field itself so it can never shade its own sample.
  float ground = max(textureLod(farHeight, up, 0.).r, 0.);
  vec3 origin = up * (R + max(altitude, ground) + 24.);
  float lit = 1., t = start;
  int maxSteps = uFastFarShadow != 0 ? 5 : 15;
  float stepMul = uFastFarShadow != 0 ? 2.45 : 1.46;
  for (int i = 0; i < maxSteps; ++i) {
    vec3 q = origin + sunDir * t;
    float level = max(textureLod(farHeight, q, log2(max(t * .00012, 1.))).r, 0.);
    float above = length(q) - R;
    lit = min(lit, clamp(.5 + (above - level) / (.034 * t), 0., 1.));
    t *= stepMul;
    // The highest summit stands under 6 km: a ray above 8 is in the clear.
    if (lit < .01 || t > 160000. || above > 8000.) break;
  }
  return lit * lit * (3. - 2. * lit);
}
// Share of the sky a point keeps when valleys a kilometre and more across
// close in around it.
float skyVisibility(vec3 up, float altitude) {
  float near = max(textureLod(farHeight, up, 2.).r, 0.), far = max(textureLod(farHeight, up, 4.).r, 0.);
  return 1. - .30 * smoothstep(0., 700., near - altitude) - .32 * smoothstep(60., 1900., far - altitude);
}
)GLSL";


// Receiver side of the cascades. Every lit shader pastes this in and calls
// csmShadow with a position relative to its own eye.
//
// lightVP maps a point relative to ShadowBindings::cascadeOrigin to clip
// space with x and y in [-1,1] and depth in [0,1], zero nearest the star.
// The maps keep that convention whether or not the scene uses reversed depth.
inline constexpr char shadowGLSL[] = R"GLSL(
uniform sampler2DArrayShadow csmMap;
uniform mat4 csmMatrix[3];
uniform vec4 csmTexel;  // metres per map texel in each cascade; w > 0 while the maps are valid
uniform vec3 csmOffset[3]; // current eye minus each cached map centre
uniform vec3 csmNearAhead; // sunward caster reach from each cascade's near plane (0.7*r + 2100)
uniform vec3 csmDepth;     // depth span of each cascade (2.6*r + 800)
uniform int csmFast;       // 1 = fast 4-tap PCF for Low shadow quality
const vec2 csmDisk[16] = vec2[](
  vec2(-.942, -.399), vec2(.946, -.769), vec2(-.241, .997), vec2(.975, .756),
  vec2(-.916, .458), vec2(-.815, -.879), vec2(-.383, .277), vec2(.345, .294),
  vec2(.443, -.975), vec2(.537, -.474), vec2(-.265, -.418), vec2(.792, .191),
  vec2(-.094, -.929), vec2(-.814, .914), vec2(.200, .786), vec2(.144, -.141));
// Visibility of the star through the cascades. `coverage` is the share of the
// answer the maps supplied; `farStart` is the sunward distance at which the
// answering cascades stop gathering casters, for continuous handoff to farShadow.
float csmShadowAngle(vec3 rel, vec3 normal, vec3 sunDir, float turn, out float coverage, out float volumeShare, out float farStart) {
  volumeShare = 1.;
  coverage = 0.;
  farStart = 420.;
  if (csmTexel.w <= 0.) return 1.;
  float grazing = clamp(1. - dot(normal, sunDir), 0., 1.);
  mat2 spin = mat2(cos(turn), sin(turn), -sin(turn), cos(turn));
  float mapSize = float(textureSize(csmMap, 0).x);
  float lit = 0., farLit = 0.;
  farStart = 0.;
  for (int i = 0; i < 3; ++i) {
    // Step off the surface by a texel's worth before comparing depths.
    vec3 biased = rel + csmOffset[i] + normal * (csmTexel[i] * (.9 + 2.4 * grazing)) + sunDir * (csmTexel[i] * .6);
    vec3 clip = (csmMatrix[i] * vec4(biased, 1.)).xyz;
    float inside = (1. - smoothstep(.84, .97, max(abs(clip.x), abs(clip.y)))) *
                   (1. - smoothstep(.92, 1., clip.z));
    if (inside <= 0.) continue;
    vec2 uv = clip.xy * .5 + .5;
    float spread = 1.7 / mapSize, sum = 0.;
    if (csmFast == 0) {
    if (i == 0) {
      // Terrain kilometres toward a low star is clamped onto the first map's
      // near plane (z = 0), printing as a hard razor-edged cutout. Hand that
      // share smoothly to the second cascade across its solar penumbra span.
      float worldSpan = max(csmTexel.x * mapSize, 1.);
      float wide = min(.022, max(spread * csmTexel.y / max(csmTexel.x, 1e-4), 14. / worldSpan));
      float probe = (1. - texture(csmMap, vec4(uv, 0., 1e-6))) +
                    (1. - texture(csmMap, vec4(uv + vec2(wide, 0.), 0., 1e-6))) +
                    (1. - texture(csmMap, vec4(uv - vec2(wide, 0.), 0., 1e-6))) +
                    (1. - texture(csmMap, vec4(uv + vec2(0., wide), 0., 1e-6))) +
                    (1. - texture(csmMap, vec4(uv - vec2(0., wide), 0., 1e-6)));
      if (probe > .001) {
        float pancake = 0.;
        for (int k = 0; k < 8; ++k)
          pancake += 1. - texture(csmMap, vec4(uv + spin * csmDisk[k * 2] * wide, 0., 1e-6));
        inside *= 1. - smoothstep(0., .9, pancake * .125);
        if (inside <= 0.) continue;
      }
    } else if (csmDepth[i] > 1.) {
      // Distant mountain ridges (1+ km sunward) cast soft solar-disc penumbrae
      // (0.0093 rad ~ 11 m radius at 2.4 km), not razor-sharp shadow-map cutouts.
      float worldSpan = max(csmTexel[i] * mapSize, 1.);
      float penumbra = min(3.4 / mapSize, 14. / worldSpan);
      if (penumbra > spread) {
        float farZ = max(0., clip.z - 1200. / csmDepth[i]);
        float farHit = 0.;
        for (int k = 0; k < 4; ++k)
          farHit += 1. - texture(csmMap, vec4(uv + spin * csmDisk[k] * penumbra, float(i), farZ));
        spread = mix(spread, penumbra, smoothstep(0., 1., farHit * .5));
      }
    }
    }
    // Four taps from the rim of the disk settle a pixel that is wholly lit
    // or wholly shaded; only penumbrae pay for the other twelve.
    for (int k = 0; k < 4; ++k)
      sum += texture(csmMap, vec4(uv + spin * csmDisk[k] * spread, float(i), clip.z));
    if (csmFast == 0 && sum > .001 && sum < 3.999) {
      for (int k = 4; k < 16; ++k)
        sum += texture(csmMap, vec4(uv + spin * csmDisk[k] * spread, float(i), clip.z));
      sum *= .25;
    }
    float weight = inside * (1. - coverage);
    float visible = weight * sum * .25;
    if (i == 2) farLit = visible;
    lit += visible;
    farStart += weight * max(csmNearAhead[i] + clip.z * csmDepth[i], 0.);
    coverage += weight;
    if (coverage >= 1.) break;
  }
  float open = max(0., 1. - coverage);
  lit += open;
  farStart += open * 420.;
  // Only visible light from the treeless layer and beyond passes through
  // the coarse canopy. This preserves sun flecks throughout the overlap.
  volumeShare = (farLit + open) / max(lit, 1.e-8);
  return lit;
}
float csmShadowAngle(vec3 rel, vec3 normal, vec3 sunDir, float turn, out float coverage, out float volumeShare) {
  float farStart;
  return csmShadowAngle(rel,normal,sunDir,turn,coverage,volumeShare,farStart);
}
float csmShadowAngle(vec3 rel, vec3 normal, vec3 sunDir, float turn, out float coverage) {
  float volumeShare, farStart;
  return csmShadowAngle(rel,normal,sunDir,turn,coverage,volumeShare,farStart);
}
#ifndef CSM_COMPUTE
float csmScreenAngle() {
#ifdef VISBUF_COMPUTE
  vec2 sc = visFragCoord;
#else
  vec2 sc = gl_FragCoord.xy;
#endif
  return 6.2831853 * fract(52.9829189 * fract(dot(sc, vec2(.06711056, .00583715))));
}
float csmShadow(vec3 rel, vec3 normal, vec3 sunDir, out float coverage, out float volumeShare, out float farStart) {
  return csmShadowAngle(rel,normal,sunDir,csmScreenAngle(),coverage,volumeShare,farStart);
}
float csmShadow(vec3 rel, vec3 normal, vec3 sunDir, out float coverage, out float volumeShare) {
  float farStart;
  return csmShadowAngle(rel,normal,sunDir,csmScreenAngle(),coverage,volumeShare,farStart);
}
float csmShadow(vec3 rel, vec3 normal, vec3 sunDir, out float coverage) {
  return csmShadowAngle(rel,normal,sunDir,csmScreenAngle(),coverage);
}
#endif
)GLSL";

// Three texel-snapped orthographic depth maps of whatever the scene draws
// into them. For a camera on the ground the first reaches 240 m ahead with
// 15 cm texels, the second 1.8 km and the third 12 km. All three widen with
// height above the terrain, so the first always starts at the nearest ground
// in view with texels close to the size of a pixel there.
class Shadows {
public:
  static constexpr int size = shadowMapSize, cascades = 3;

private:
  GLuint map = 0, framebuffer = 0;
  ShadowBindings state, casterState;
  std::array<CascadePlacement, cascades> wanted{};
  CascadeCache cache;
  CascadeScale scaleSteps;
  unsigned refresh = 0;
  bool refractedNear = false;
  int quality = 2; // 0 = Low, 1 = Medium, 2 = High
  int activeSize = size;

  void allocateMap(int dim) {
    if (map) {
      glDeleteTextures(1, &map);
      map = 0;
    }
    activeSize = dim;
    glGenTextures(1, &map);
    glBindTexture(GL_TEXTURE_2D_ARRAY, map);
    glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_DEPTH_COMPONENT32F, activeSize,
                   activeSize, cascades);
    for (auto key : {GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER})
      glTexParameteri(GL_TEXTURE_2D_ARRAY, key, GL_LINEAR);
    for (auto key : {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T})
      glTexParameteri(GL_TEXTURE_2D_ARRAY, key, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_COMPARE_MODE,
                    GL_COMPARE_REF_TO_TEXTURE);
    glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
    GLint previous = 0;
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &previous);
    if (!framebuffer)
      glGenFramebuffers(1, &framebuffer);
    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, map, 0, 0);
    glDrawBuffer(GL_NONE);
    glReadBuffer(GL_NONE);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
      throw std::runtime_error("Planet shadow framebuffer incomplete");
    glBindFramebuffer(GL_FRAMEBUFFER, GLuint(previous));
    state.csmTexture = map;
    state.mapSize = activeSize;
    casterState.csmTexture = map;
    casterState.mapSize = activeSize;
  }

public:
  Shadows() { allocateMap(size); }
  Shadows(const Shadows &) = delete;
  ~Shadows() {
    glDeleteFramebuffers(1, &framebuffer);
    glDeleteTextures(1, &map);
  }
  const ShadowBindings &bindings() const { return state; }
  const ShadowBindings &casterBindings() const { return casterState; }
  const std::array<unsigned, cascades> &refreshReasons() const { return cache.reasons; }
  void underwaterSun(bool on) { refractedNear=on; }
  void farHandoff(bool on) { state.farHandoff = on; }
  int currentQuality() const { return quality; }
  int currentMapSize() const { return activeSize; }
  void setQuality(int q) {
    q = std::clamp(q, 0, 2);
    if (q == quality)
      return;
    quality = q;
    state.quality = quality;
    casterState.quality = quality;
    const int targetDim = (q == 0) ? 1024 : (q == 1) ? 1536 : size;
    if (targetDim != activeSize)
      allocateMap(targetDim);
    cache.valid = false;
  }

  // Place the cascades for this frame. `clearance` is the height of the eye
  // above the ground beneath it. The maps are skipped at night and from high
  // altitude, where the planet-wide height field carries the shadows alone.
  //
  // With a `focus`, a point relative to the eye, the first map closes to
  // `tight` metres around it. Something the size of an animal then casts a
  // shadow as sharp as itself. The second map keeps the near range and the
  // third stretches to cover what it can of the other two.
  bool fit(const RenderFrame &frame, double clearance,
           const V3 *focus = nullptr, float tight = 16) {
    V3 up = unit(frame.eye);
    casterState.valid = dot(frame.sun, up) > .015f && clearance < 9000.;
    if (!casterState.valid)
      return false;
    float scale = scaleSteps.update(clearance);
    constexpr float baseByQuality[3][3]{
        {85.f, 500.f, 2400.f},   // Low: shorter reach
        {120.f, 820.f, 5200.f},  // Medium
        {150.f, 1100.f, 7500.f}, // High (default)
    };
    constexpr float aroundByQuality[3][3]{
        {0.f, 110.f, 1400.f},
        {0.f, 130.f, 2200.f},
        {0.f, 150.f, 3000.f},
    };
    const int q = std::clamp(quality, 0, 2);
    for (int i = 0; i < cascades; ++i) {
      bool close = focus && i == 0;
      float r = close ? tight
                      : (focus ? aroundByQuality[q][i] : baseByQuality[q][i]) *
                            scale;
      Axis centre = frame.eyeD +
                    (close ? axis(*focus) : axis(frame.forward) * (.6 * r));
      V3 light=frame.sun;
      if(i==0 && refractedNear) {
        V3 tangent=(light-up*dot(light,up))*(1.f/1.333f);
        light=tangent+up*std::sqrt(1.f-dot(tangent,tangent));
      }
      wanted[i] = CascadePlacement::fit(centre, light, r, activeSize);
      casterState.lightVP[i] = wanted[i].fromEye(frame.eyeD);
      casterState.splits[i] = 1.6f * r;
    }
    return true;
  }
  // Whether a sphere, centred relative to the eye, can shade cascade i.
  bool collects(int i, V3 centre, float bound) const {
    const auto &p = wanted[i];
    const auto &m = casterState.lightVP[i].e;
    auto clip = [&](int k) {
      return m[k]*centre.x + m[k+4]*centre.y + m[k+8]*centre.z + m[k+12];
    };
    float r = p.radius, pad = 1 + bound / r;
    float z = (1.5f*r + 400) - clip(2) * (2.6f*r + 800);
    return std::abs(clip(0)) < pad && std::abs(clip(1)) < pad &&
           z > -1.1f*r - 400 - bound && z < 2.2f*r + 2500 + bound;
  }

  unsigned schedule(const RenderFrame &frame, CasterRevisions casters, bool cut) {
    refresh = cache.schedule(wanted, frame.frameIndex, casters, cut,
                             casterState.valid, quality, activeSize);
    state.valid = cache.valid;
    for (int i = 0; i < cascades; ++i) {
      if (!(refresh & (1u << i))) continue;
      state.cascadeOrigin[i] = cache.maps[i].origin;
      state.lightVP[i] = cache.maps[i].projection;
      state.splits[i] = casterState.splits[i];
    }
    return refresh;
  }
  // Clear and draw just the scheduled layers, with current-eye caster matrices.
  template <class Draw> void render(Draw &&draw) {
    if (!state.valid || !refresh)
      return;
    GLint previous, viewport[4], depthFunc, origin, depthMode;
    GLdouble clearDepth;
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &previous);
    glGetIntegerv(GL_VIEWPORT, viewport);
    glGetIntegerv(GL_DEPTH_FUNC, &depthFunc);
    glGetIntegerv(GL_CLIP_ORIGIN, &origin);
    glGetIntegerv(GL_CLIP_DEPTH_MODE, &depthMode);
    glGetDoublev(GL_DEPTH_CLEAR_VALUE, &clearDepth);
    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    glViewport(0, 0, activeSize, activeSize);
    glClipControl(GL_LOWER_LEFT, GL_ZERO_TO_ONE);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);
    glClearDepth(1.);
    glEnable(GL_DEPTH_CLAMP);
    glEnable(GL_POLYGON_OFFSET_FILL);
    glPolygonOffset(1.6f, 3.f);
    glDisable(GL_CULL_FACE);
    glDisable(GL_BLEND);
    for (int i = 0; i < cascades; ++i) {
      if (!(refresh & (1u << i))) continue;
      glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, map, 0, i);
      glClear(GL_DEPTH_BUFFER_BIT);
      draw(i, casterState.lightVP[i]);
    }
    glDisable(GL_POLYGON_OFFSET_FILL);
    glDisable(GL_DEPTH_CLAMP);
    glClipControl(GLenum(origin), GLenum(depthMode));
    glDepthFunc(GLenum(depthFunc));
    glClearDepth(clearDepth);
    glBindFramebuffer(GL_FRAMEBUFFER, GLuint(previous));
    glViewport(viewport[0], viewport[1], viewport[2], viewport[3]);
  }
  // Hand the maps to a receiver program that includes shadowGLSL.
  static void bind(Program &shader, const ShadowBindings &s, Axis eye, int unit) {
    glActiveTexture(GL_TEXTURE0 + unit);
    glBindTexture(GL_TEXTURE_2D_ARRAY, s.csmTexture);
    glUniform1i(shader.loc("csmMap"), unit);
    float texel[4]{0, 0, 0,
                   s.valid && s.csmTexture ? (s.farHandoff ? 2.f : 1.f) : 0.f};
    float nearAhead[3]{0, 0, 0}, depthSpan[3]{0, 0, 0};
    const float mapDim = float(std::max(1, s.mapSize));
    for (int i = 0; texel[3] > 0 && i < cascades; ++i) {
      const auto &m = s.lightVP[i].e;
      texel[i] =
          2 / (mapDim * std::sqrt(m[0] * m[0] + m[4] * m[4] + m[8] * m[8]));
      float r = s.splits[i] / 1.6f;
      nearAhead[i] = .7f * r + 2100.f;
      depthSpan[i] = 2.6f * r + 800.f;
    }
    glUniformMatrix4fv(shader.loc("csmMatrix[0]"), cascades, GL_FALSE,
                       s.lightVP[0].e.data());
    glUniform4fv(shader.loc("csmTexel"), 1, texel);
    glUniform3fv(shader.loc("csmNearAhead"), 1, nearAhead);
    glUniform3fv(shader.loc("csmDepth"), 1, depthSpan);
    std::array<V3, cascades> offsets;
    for (int i = 0; i < cascades; ++i)
      offsets[i] = (eye - s.cascadeOrigin[i]).render();
    glUniform3fv(shader.loc("csmOffset[0]"), cascades, &offsets[0].x);
    if (GLint loc = shader.loc("csmFast"); loc >= 0)
      glUniform1i(loc, int(s.quality == 0));
    if (GLint loc = shader.loc("uFastFarShadow"); loc >= 0)
      glUniform1i(loc, int(s.quality == 0));
  }
};
} // namespace planet
