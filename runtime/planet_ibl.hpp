#pragma once
#include "planet_render_state.hpp"

namespace planet {

// Cook-Torrance terms shared by terrain, the Tide Gate and Brackwater.
// Radiance follows the convention of the weather composite: a white Lambert
// surface facing a light of colour c returns c.
inline constexpr char pbrGLSL[] = R"GLSL(
const float PI = 3.14159265;
float distributionGGX(float NoH, float alpha) {
  float a2 = alpha * alpha, d = (NoH * a2 - NoH) * NoH + 1.;
  return a2 / (PI * d * d);
}
// Height-correlated Smith visibility, the 1/(4 NoL NoV) folded in.
float visibilityGGX(float NoV, float NoL, float alpha) {
  float a2 = alpha * alpha;
  float v = NoL * sqrt(NoV * NoV * (1. - a2) + a2), l = NoV * sqrt(NoL * NoL * (1. - a2) + a2);
  return .5 / max(v + l, 1e-5);
}
vec3 fresnelSchlick(vec3 f0, float VoH) {
  float f = pow(1. - VoH, 5.);
  return f0 + (1. - f0) * f;
}
)GLSL";

// Receiver side of the sky probe.
//
// The probe is a table over directions in the local frame of any point on the
// planet: elevation of the lookup direction, its azimuth from the star, the
// star's own elevation, and roughness. One table therefore serves a pilot at
// noon and the terminator seen from orbit in the same frame. The last slice
// holds cosine-weighted irradiance over pi.
inline constexpr char skyProbeGLSL[] = R"GLSL(
uniform sampler2D iblBRDF;
uniform sampler3D iblSky;
uniform vec3 iblFlash, moonDirection, moonLight;
uniform vec3 moon2Direction, moon2Light, nightAmbient;
uniform float sunOcclusion, nightWeight;
vec3 skyProbe(vec3 dir, vec3 up, vec3 sunDir, float slice) {
  float mu = dot(dir, up), mus = dot(sunDir, up);
  vec3 flatDir = dir - up * mu, flatSun = sunDir - up * mus;
  float span = length(flatDir) * length(flatSun);
  float azimuth = span > 1e-5 ? acos(clamp(dot(flatDir, flatSun) / span, -1., 1.)) / 3.14159265 : .5;
  float u = ((.5 + .5 * sign(mu) * sqrt(abs(mu))) * 31. + .5) / 32.;
  float s = clamp((sign(mus) * sqrt(abs(mus)) + .55) / 1.55, 0., 1.) * 15.;
  float s0 = floor(s), s1 = min(s0 + 1., 15.);
  vec2 vw = vec2((azimuth * 15. + .5) / 16., (slice + .5) / 9.);
  return (1.-sunOcclusion)*mix(textureLod(iblSky, vec3((s0 + u) / 16., vw), 0.).rgb,
             textureLod(iblSky, vec3((s1 + u) / 16., vw), 0.).rgb, s - s0) + iblFlash;
}
vec3 skyIrradiance(vec3 n, vec3 up, vec3 sunDir) {
  vec3 base = skyProbe(n, up, sunDir, 8.) +
              moonLight*max(0.,dot(n,moonDirection))*smoothstep(-.008,.008,dot(up,moonDirection));
  if (nightWeight <= 0.) return base;
  float m1Vis = smoothstep(-.02, .06, dot(up, moonDirection));
  float m2Vis = smoothstep(-.02, .06, dot(up, moon2Direction));
  // Wrapped secondary rim + dual-moon contribution plus hemisphere nocturnal
  // sky bounce (silver-blue lunar scatter + starlight + polar aurora bounce).
  float wrap1 = max(0., (dot(n, moonDirection) + .24) / 1.24) - max(0., dot(n, moonDirection));
  float nl2 = max(0., dot(n, moon2Direction));
  float wrap2 = max(0., (dot(n, moon2Direction) + .24) / 1.24) - nl2;
  float hemi = .36 + .64 * max(0., dot(n, up));
  return base + nightWeight * (
      moonLight * (.22 * wrap1 * m1Vis) +
      moon2Light * ((nl2 + .22 * wrap2) * m2Vis) +
      nightAmbient * hemi);
}
vec3 skyReflection(vec3 r, vec3 up, vec3 sunDir, float roughness) {
  vec3 base = skyProbe(r, up, sunDir, clamp(roughness, 0., 1.) * 7.);
  if (nightWeight <= 0.) return base;
  float gloss = mix(72., 6., clamp(roughness, 0., 1.));
  float m1Vis = smoothstep(-.02, .06, dot(up, moonDirection));
  float m2Vis = smoothstep(-.02, .06, dot(up, moon2Direction));
  float lobe1 = pow(max(0., dot(r, moonDirection)), gloss) * (.18 + .82 * (1. - roughness)) * m1Vis;
  float lobe2 = pow(max(0., dot(r, moon2Direction)), gloss) * (.18 + .82 * (1. - roughness)) * m2Vis;
  float upMask = smoothstep(-.12, .35, dot(r, up));
  return base + nightWeight * (
      moonLight * (2.6 * lobe1) +
      moon2Light * (2.6 * lobe2) +
      nightAmbient * (.95 * upMask));
}
// Split-sum ambient: irradiance for the diffuse lobe, the prefiltered sky and
// the scale and bias of the specular lobe for the rest.
vec3 skyAmbient(vec3 albedo, vec3 f0, float roughness, vec3 n, vec3 view, vec3 up, vec3 sunDir,
                float occlusion) {
  float NoV = clamp(dot(n, view), 1e-4, 1.);
  vec2 dfg = textureLod(iblBRDF, vec2(NoV, roughness), 0.).rg;
  vec3 mirror = f0 * dfg.x + dfg.y;
  // A crevice that sees little sky reflects little of it.
  float specular = clamp(pow(NoV + occlusion, exp2(-16. * roughness - 1.)) - 1. + occlusion, 0., 1.);
  return albedo * (1. - mirror) * skyIrradiance(n, up, sunDir) * occlusion +
         mirror * skyReflection(reflect(-view, n), up, sunDir, roughness) * specular;
}
)GLSL";

inline constexpr char brdfTableSource[] = R"GLSL(#version 460 core
layout(local_size_x = 8, local_size_y = 8) in;
layout(rg16f, binding = 0) uniform writeonly image2D table;
vec2 hammersley(uint i, uint n) {
  return vec2(float(i) / float(n), float(bitfieldReverse(i)) * 2.3283064365386963e-10);
}
void main() {
  ivec2 id = ivec2(gl_GlobalInvocationID.xy), dim = imageSize(table);
  float NoV = (float(id.x) + .5) / float(dim.x), roughness = (float(id.y) + .5) / float(dim.y);
  float a = roughness * roughness, a2 = a * a;
  vec3 v = vec3(sqrt(1. - NoV * NoV), 0., NoV);
  vec2 sum = vec2(0);
  const uint count = 256u;
  for (uint i = 0u; i < count; ++i) {
    vec2 xi = hammersley(i, count);
    float cosT = sqrt((1. - xi.y) / (1. + (a2 - 1.) * xi.y)), sinT = sqrt(1. - cosT * cosT);
    vec3 h = vec3(sinT * cos(6.2831853 * xi.x), sinT * sin(6.2831853 * xi.x), cosT);
    vec3 l = 2. * dot(v, h) * h - v;
    float NoL = clamp(l.z, 0., 1.), NoH = clamp(h.z, 0., 1.), VoH = clamp(dot(v, h), 0., 1.);
    if (NoL > 0.) {
      float vis = .5 / max(NoL * sqrt(NoV * NoV * (1. - a2) + a2) + NoV * sqrt(NoL * NoL * (1. - a2) + a2), 1e-5);
      float g = 4. * vis * VoH * NoL / max(NoH, 1e-4), f = pow(1. - VoH, 5.);
      sum += vec2((1. - f) * g, f * g);
    }
  }
  imageStore(table, id, vec4(sum / float(count), 0, 0));
}
)GLSL";

// Integrates an analytic sky over each lobe. Colours come from
// SkyProbeBindings, so the probe follows whatever the atmosphere reports.
inline constexpr char skyTableSource[] = R"GLSL(#version 460 core
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(rgba16f, binding = 0) uniform writeonly image3D table;
uniform vec3 skyZenith, skyHorizon, skyGround, skySun;
uniform float skyWet, skyDust;
vec2 hammersley(uint i, uint n) {
  return vec2(float(i) / float(n), float(bitfieldReverse(i)) * 2.3283064365386963e-10);
}
// Radiance arriving from `v` with the zenith along +z and the star at `s`.
vec3 sky(vec3 v, vec3 s) {
  float mu = v.z, mus = s.z, toward = dot(v, s);
  float day = smoothstep(-.14, .12, mus);
  // Low sun reddens the horizon on its own side before the light fails.
  float dusk = smoothstep(.36, .02, mus) * smoothstep(-.22, -.03, mus);
  vec3 horizon = mix(skyHorizon, vec3(.62, .30, .14) * dot(skyHorizon, vec3(.3, .5, .2)) * 2.6,
                     dusk * (.35 + .65 * smoothstep(-.3, .9, toward)));
  vec3 zenith = skyZenith * mix(1., .55, dusk);
  vec3 dome = zenith + (horizon - zenith) * exp(-10. * max(mu, 0.));
  // Forward scattering by haze: a tight aureole inside a broad bright side.
  dome += skySun * (.30 * pow(max(toward, 0.), 28.) + .05 * pow(.5 + .5 * toward, 3.)) *
          dot(skyHorizon, vec3(.33)) * (1. + 1.6 * skyDust);
  // Rain cloud and lofted dust flatten the gradient and take the colour out.
  float luma = dot(dome, vec3(.25, .55, .20));
  dome = mix(dome, vec3(luma) * vec3(.88, .97, 1.03) * .82, .78 * skyWet);
  dome = mix(dome, luma * vec3(1.62, 1.05, .56), .80 * skyDust);
  dome = dome * day + vec3(.0006, .0009, .0015);
  // Below the horizon lies sunlit ground seen through the same haze.
  float lit = day * (.22 + .78 * smoothstep(-.02, .35, mus)) * mix(1., .5, skyWet);
  vec3 ground = skyGround * lit * skySun + dome * .12;
  return mix(dome, ground, smoothstep(.0, -.09, mu));
}
void main() {
  ivec3 id = ivec3(gl_GlobalInvocationID);
  if (any(greaterThanEqual(id, imageSize(table)))) return;
  float mu = (float(id.x % 32) / 31.) * 2. - 1.;
  mu = sign(mu) * mu * mu;
  float mus = (float(id.x / 32) / 15.) * 1.55 - .55;
  mus = sign(mus) * mus * mus;
  float azimuth = float(id.y) / 15. * 3.14159265;
  mus = min(mus, 1.);
  vec3 s = vec3(sqrt(max(0., 1. - mus * mus)), 0., mus);
  float rim = sqrt(max(0., 1. - mu * mu));
  vec3 n = vec3(rim * cos(azimuth), rim * sin(azimuth), mu);
  vec3 t = normalize(cross(abs(n.z) < .99 ? vec3(0, 0, 1) : vec3(1, 0, 0), n)), b = cross(n, t);
  vec3 sum = vec3(0);
  float weight = 0.;
  const uint count = 96u;
  if (id.z == 8) {
    for (uint i = 0u; i < count; ++i) {
      vec2 xi = hammersley(i, count);
      float r = sqrt(xi.y), phi = 6.2831853 * xi.x;
      sum += sky(normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(1. - xi.y)), s);
    }
    weight = float(count);
  } else {
    float roughness = max(float(id.z) / 7., .02), a = roughness * roughness, a2 = a * a;
    for (uint i = 0u; i < count; ++i) {
      vec2 xi = hammersley(i, count);
      float cosT = sqrt((1. - xi.y) / (1. + (a2 - 1.) * xi.y)), sinT = sqrt(1. - cosT * cosT);
      vec3 h = t * (sinT * cos(6.2831853 * xi.x)) + b * (sinT * sin(6.2831853 * xi.x)) + n * cosT;
      vec3 l = 2. * dot(n, h) * h - n;
      float NoL = dot(n, l);
      if (NoL > 0.) {
        sum += sky(l, s) * NoL;
        weight += NoL;
      }
    }
  }
  imageStore(table, id, vec4(sum / max(weight, 1e-4), 1));
}
)GLSL";

// Dynamic sky lighting for every surface shader: a split-sum BRDF table and
// a prefiltered probe that is rebuilt whenever the atmosphere's report of the
// sky changes.
class SkyIBL {
  Program brdfTable{brdfTableSource}, skyTable{skyTableSource};
  GLuint brdf = 0, probe = 0;
  SkyProbeBindings baked;
  bool fresh = false;
  static bool same(V3 a, V3 b) {
    return a.x == b.x && a.y == b.y && a.z == b.z;
  }
  static void filter(GLenum target) {
    for (auto key : {GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER})
      glTexParameteri(target, key, GL_LINEAR);
    for (auto key : {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_TEXTURE_WRAP_R})
      glTexParameteri(target, key, GL_CLAMP_TO_EDGE);
  }

public:
  static constexpr int width = 32 * 16, height = 16, depth = 9;
  SkyIBL() {
    glGenTextures(1, &brdf);
    glBindTexture(GL_TEXTURE_2D, brdf);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RG16F, 64, 64);
    filter(GL_TEXTURE_2D);
    glGenTextures(1, &probe);
    glBindTexture(GL_TEXTURE_3D, probe);
    glTexStorage3D(GL_TEXTURE_3D, 1, GL_RGBA16F, width, height, depth);
    filter(GL_TEXTURE_3D);
    brdfTable.use();
    glBindImageTexture(0, brdf, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RG16F);
    glDispatchCompute(8, 8, 1);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
  }
  SkyIBL(const SkyIBL &) = delete;
  ~SkyIBL() {
    glDeleteTextures(1, &brdf);
    glDeleteTextures(1, &probe);
  }
  // Weather drifts continuously. The table is rebuilt when rain or dust has
  // moved by a sixty-fourth, which no eye can tell from every frame.
  void update(SkyProbeBindings sky) {
    sky.wetness = std::round(sky.wetness * 64) / 64;
    sky.dustIntensity = std::round(sky.dustIntensity * 64) / 64;
    if (fresh && same(sky.zenithColor, baked.zenithColor) &&
        same(sky.horizonColor, baked.horizonColor) &&
        same(sky.groundBounce, baked.groundBounce) &&
        same(sky.sunTransmittance, baked.sunTransmittance) &&
        sky.wetness == baked.wetness &&
        sky.dustIntensity == baked.dustIntensity)
      return;
    baked = sky;
    fresh = true;
    skyTable.use();
    skyTable.set("skyZenith", sky.zenithColor);
    skyTable.set("skyHorizon", sky.horizonColor);
    skyTable.set("skyGround", sky.groundBounce);
    skyTable.set("skySun", sky.sunTransmittance);
    skyTable.set("skyWet", sky.wetness);
    skyTable.set("skyDust", sky.dustIntensity);
    glBindImageTexture(0, probe, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    glDispatchCompute(width / 8, height / 8, depth);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
  }
  GLuint brdfTexture() const { return brdf; }
  GLuint probeTexture() const { return probe; }
  // Hand the tables to a receiver program that includes skyProbeGLSL.
  void bind(Program &shader, const SkyProbeBindings &sky, int brdfUnit,
            int probeUnit) const {
    glActiveTexture(GL_TEXTURE0 + brdfUnit);
    glBindTexture(GL_TEXTURE_2D, brdf);
    glActiveTexture(GL_TEXTURE0 + probeUnit);
    glBindTexture(GL_TEXTURE_3D, probe);
    glUniform1i(shader.loc("iblBRDF"), brdfUnit);
    glUniform1i(shader.loc("iblSky"), probeUnit);
    shader.set("iblFlash", V3{.55f, .62f, .80f} * sky.lightningFlash);
  }
};
} // namespace planet
