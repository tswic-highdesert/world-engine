#pragma once
#include "planet_render_state.hpp"
#include "planet_weather_model.hpp"
#include <string>

namespace planet {
// Lengths in km. The transmittance LUT stores rays from a point to the
// top boundary, parameterized by distance to that boundary (Bruneton).
// This keeps the grazing paths resolved even on the small-radius planet.
inline constexpr char airCommon[] = R"GLSL(
const float R = WORLD_RADIUS_KM, top = 42. * WORLD_HEIGHT_RATIO, Rt = R + top, pi = 3.14159265;
const vec3 star = vec3(1.53, 1.48, 1.37);
layout(binding = 1) uniform sampler2D transLut;
layout(binding = 2) uniform sampler2D multiLut;
uniform vec3 eyeKm, sun, forwardDir, rightVec, upVec;
uniform vec2 cameraJitter;
vec3 cameraRay(vec2 uv) {
  vec2 ndc = 2. * uv - 1. - cameraJitter;
  return normalize(forwardDir + rightVec * ndc.x + upVec * ndc.y);
}
vec2 sphere(vec3 p, vec3 d, float r) {
  float b = dot(p, d);
  vec3 perp = p - b * d;
  float k = r * r - dot(perp, perp);
  if (k < 0.)
    return vec2(1e8, -1e8);
  float s = sqrt(k);
  return vec2(-b - s, -b + s);
}
vec2 airInterval(vec3 p, vec3 d) {
  vec2 seg = sphere(p, d, Rt), land = sphere(p, d, R);
  seg.x = max(0., seg.x);
  if (land.x > 0.)
    seg.y = min(seg.y, land.x);
  return seg;
}
float horizonMu(float r) { return -sqrt(max(0., 1. - R * R / (r * r))); }
vec2 texelUV(vec2 uv, vec2 size) { return (.5 + clamp(uv, 0., 1.) * (size - 1.)) / size; }
vec3 sunPass(float r, float mu) {
  r = clamp(r, R + .0001, Rt);
  float H = sqrt(Rt * Rt - R * R), rho = sqrt(max(0., r * r - R * R)), b = r * mu;
  float d = -b + sqrt(max(0., b * b + Rt * Rt - r * r));
  vec2 uv = vec2((d - (Rt - r)) / (rho + H - (Rt - r)), rho / H);
  // Finite angular size of the star softens occultation across the terminator.
  return textureLod(transLut, texelUV(uv, vec2(256, 64)), 0.).rgb *
         smoothstep(horizonMu(r) - .004, horizonMu(r) + .004, mu);
}
vec3 multiLight(float r, float mu) {
  return textureLod(multiLut, texelUV(vec2(mu * .5 + .5, (r - R) / top), vec2(32)), 0.).rgb;
}
void medium(float h, out vec3 gas, out vec3 dust, out vec3 extinction) {
  h = max(0., h) / WORLD_HEIGHT_RATIO;
  // Physical Rayleigh (cobalt-azure zenith) + warm Mie aerosol haze +
  // stratospheric Chappuis ozone band (absorbs green-orange, producing warm
  // amber-peach golden-hour horizons fading smoothly into deep cobalt zenith).
  gas = vec3(.0042, .0102, .0204) * WORLD_RAYLEIGH * exp(-h / 6.8);
  vec3 mieScat = vec3(.0052, .0054, .0057) * WORLD_HAZE * exp(-h / 1.85);
  float oz = (h - 20.0) / 6.2;
  float lo = (h - 9.5) / 4.8;
  extinction = (gas + mieScat * 1.12 + vec3(.0024, .0040, .00028) * exp(-oz * oz) +
                vec3(.00030, .00085, .00135) * exp(-lo * lo)) * WORLD_DENSITY;
  gas *= WORLD_DENSITY;
  dust = mieScat * WORLD_DENSITY * vec3(1.0, .91, .78);
}
float hg(float cosine, float g) {
  return (1. - g * g) * inversesqrt(pow(max(.001, 1. + g * g - 2. * g * cosine), 3.));
}
vec3 airglow(float height, float mu) {
  float h = height / WORLD_HEIGHT_RATIO;
  float layer = (h - 31.) / 3.7;
  float excited = (h - 23.) / 3.9, twilight = (mu + .095) / .092;
  return vec3(.000027, .00028, .00021) * exp(-layer * layer) *
             (1. - smoothstep(-.23, .05, mu)) +
         vec3(.00028, .000075, .00034) * exp(-excited * excited - twilight * twilight);
}
vec3 airStep(vec3 p, vec3 ray, vec3 light, float ds, float visibility, float lightScale,
             float glowScale, inout vec3 L, inout vec3 T) {
  float r = length(p), h = r - R, mu = dot(p, light) / r, a = dot(ray, light);
  vec3 gas, dust, ext;
  medium(h, gas, dust, ext);
  // Dual-lobe Mie phase yields both a crisp solar aureole and a broad warm
  // amber-peach horizon scatter band at golden hour and dawn/dusk.
  float miePhase = .68 * hg(a, .80) + .32 * hg(a, .36);
  vec3 single = lightScale * star * sunPass(r, mu) * (gas * (.75 + .75 * a * a) + dust * miePhase);
  vec3 source = visibility * single + lightScale * star * (gas + dust) * multiLight(r, mu) +
                glowScale * airglow(h, mu);
  vec3 pass = exp(-ext * ds);
  vec3 weight = T * ((1. - pass) / max(ext, vec3(1e-8)));
  L += weight * source;
  T *= pass;
  return weight * single * (1. - visibility);
}
// Local elevation is squared separately on each side of the apparent horizon.
// Each half has its own endpoint texel, so land and space never interpolate.
float skyAltitude(float v, float horizon) {
  float k = v < .5 ? (127. * v - 63.) / 63. : (127. * v - 64.) / 63.;
  return horizon + sign(k) * k * k * (k < 0. ? horizon + .5 * pi : .5 * pi - horizon);
}
vec2 skyUV(vec3 radial, vec3 ray, vec3 light, float r) {
  float horizon = asin(horizonMu(r)), elev = asin(clamp(dot(radial, ray), -1., 1.));
  vec3 a = ray - dot(ray, radial) * radial, b = light - dot(light, radial) * radial;
  float az =
      acos(clamp(dot(a, b) * inversesqrt(max(1e-12, dot(a, a) * dot(b, b))), -1., 1.)) / pi;
  float y =
      elev < horizon
          ? 63. * (1. - sqrt(clamp((horizon - elev) / max(.0001, horizon + .5 * pi), 0., 1.)))
          : 64. + 63. * sqrt(clamp((elev - horizon) / (.5 * pi - horizon), 0., 1.));
  return vec2((.5 + 255. * az) / 256., (.5 + y) / 128.);
}
)GLSL";

inline const std::string transCompute =
    std::string("#version 460 core\n") + airCommon + R"GLSL(
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba16f, binding = 0) writeonly uniform image2D dst;
void main() {
  ivec2 id = ivec2(gl_GlobalInvocationID.xy);
  vec2 uv = vec2(id) / vec2(255, 63);
  float H = sqrt(Rt * Rt - R * R), rho = H * uv.y, r = sqrt(R * R + rho * rho);
  float d = mix(Rt - r, H + rho, uv.x);
  float mu = d > .0001 ? clamp((H * H - rho * rho - d * d) / (2. * r * d), -1., 1.) : 1.;
  vec3 tau = vec3(0);
  for (int i = 0; i < 64; i++) {
    float t = d * (float(i) + .5) / 64.;
    vec3 g, m, e;
    medium(sqrt(r * r + t * (2. * r * mu + t)) - R, g, m, e);
    tau += e * (d / 64.);
  }
  imageStore(dst, id, vec4(exp(-tau), 1));
}
)GLSL";

inline const std::string multiCompute =
    std::string("#version 460 core\n") + airCommon + R"GLSL(
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba16f, binding = 0) writeonly uniform image2D dst;
void main() {
  ivec2 id = ivec2(gl_GlobalInvocationID.xy);
  float mu = 2. * float(id.x) / 31. - 1., r = R + max(.002, top * float(id.y) / 31.);
  vec3 p = vec3(0, 0, r), light = vec3(sqrt(1. - mu * mu), 0, mu);
  vec3 first = vec3(0), feedback = vec3(0);
  // Uniform solid-angle quadrature. Integrate unit isotropic incident light
  // in parallel with first-order light, then sum the higher-order series.
  for (int k = 0; k < 64; k++) {
    float z = 1. - 2. * (float(k) + .5) / 64., phi = float(k) * 2.39996323;
    vec3 d = vec3(sqrt(1. - z * z) * vec2(cos(phi), sin(phi)), z);
    float end = max(0., airInterval(p, d).y), stepKm = end / 20.;
    vec3 T = vec3(1);
    for (int j = 0; j < 20; j++) {
      vec3 q = p + (float(j) + .5) * stepKm * d;
      float qr = length(q);
      vec3 g, m, e;
      medium(qr - R, g, m, e);
      vec3 pass = exp(-e * stepKm), weight = T * (g + m) * (1. - pass) / max(e, vec3(1e-8));
      first += weight * sunPass(qr, dot(q, light) / qr);
      feedback += weight;
      T *= pass;
    }
    if (z < horizonMu(r)) {
      vec3 n = normalize(p + d * end);
      float nu = max(0., dot(n, light));
      vec3 albedo = vec3(.115, .145, .109);
      first += T * albedo * (4. * nu) * sunPass(R, nu);
      feedback += T * albedo;
    }
  }
  imageStore(dst, id, vec4(first / max(vec3(1.), 64. - feedback), 1));
}
)GLSL";

inline const std::string skyCompute =
    std::string("#version 460 core\n") + airCommon + R"GLSL(
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba16f, binding = 0) writeonly uniform image2D dst;
uniform float sunOcclusion;
uniform int lunarPass;
void main() {
  ivec2 id = ivec2(gl_GlobalInvocationID.xy);
  float r = max(R + .002, length(eyeKm)), mu = clamp(dot(normalize(eyeKm), sun), -1., 1.);
  float horizon = asin(horizonMu(r)), elev = skyAltitude(float(id.y) / 127., horizon);
  if (id.y == 63)
    elev = horizon - .000015;
  if (id.y == 64)
    elev = horizon + .000015;
  float phi = pi * float(id.x) / 255.;
  vec3 d = vec3(cos(elev) * vec2(cos(phi), sin(phi)), sin(elev)), p = vec3(0, 0, r);
  vec3 light = vec3(sqrt(max(0., 1. - mu * mu)), 0, mu);
  vec2 seg = airInterval(p, d);
  vec3 L = vec3(0), T = vec3(1);
  // Bias steps toward the dense lower horizon layer when inside the atmosphere
  // so low-sun golden-hour and dusk Mie/Rayleigh gradients stay band-free.
  float bias = r < Rt ? .48 : 0.;
  for (int i = 0; i < 32 && seg.y > seg.x; i++) {
    float u0 = float(i) / 32., u1 = float(i + 1) / 32.;
    float t0 = mix(seg.x, seg.y, mix(u0, u0 * u0, bias));
    float t1 = mix(seg.x, seg.y, mix(u1, u1 * u1, bias));
    airStep(p + d * (.5 * (t0 + t1)), d, light, t1 - t0, 1., 1. - sunOcclusion,
            float(lunarPass == 0), L, T);
  }
  imageStore(dst, id, vec4(L, dot(T, vec3(.27, .56, .17))));
}
)GLSL";

// Froxel distances are logarithmic in ray length from atmospheric entry, not
// camera distance. Long orbital vacuum paths consume no depth slices.
inline constexpr char froxelGrid[] = R"GLSL(
float froxelDistance(float z) { return .045 * (exp2(16. * z) - 1.); }
float froxelCoord(float km) {
  return (.5 + 31. * clamp(log2(1. + max(0., km) / .045) / 16., 0., 1.)) / 32.;
}
vec2 mapUV(vec3 n) {
  return vec2(atan(n.y, n.x) * (.5 / pi) + .5, asin(clamp(n.z, -1., 1.)) / pi + .5);
}
)GLSL";
inline constexpr char cloudSpace[] = R"GLSL(
layout(binding = 4) uniform sampler3D shapeNoise;
uniform vec2 flow;
uniform vec4 storms[4];
vec3 turn(vec3 p, vec2 cs) {
  return vec3(cs.x * p.x - cs.y * p.y, cs.y * p.x + cs.x * p.y, p.z);
}
vec3 coordinates(vec3 p, float h) {
  vec3 n = normalize(p);
  // Differential rotation stretches condensate parcels tangentially in the
  // same circulation that winds the synoptic moisture bands.
  for (int i = 0; i < 4; i++) {
    vec3 axis = storms[i].xyz;
    float d = length(n - axis) * storms[i].w;
    if (d < 1.85) {
      float twist = (1.16 + .0025 * h) * (1. - smoothstep(.10, 1.85, d));
      vec3 center = axis * dot(p, axis), rim = p - center;
      p = center + cos(twist) * rim + sin(twist) * cross(axis, rim);
      break;
    }
  }
  return turn(p, flow) + vec3(p.y, -p.x, 0.) * (.00024 * h);
}
// Use the same parcel shape for view rays, terrain shadows, orbital crest
// lighting and the aerial-perspective froxels. Distances are kilometres.
const mat3 parcelTurn = mat3(.36, .48, -.8, -.8, .6, 0., .48, .64, .6);
const mat3 parcelTurn2 =
    mat3(.290731, .686120, -.666870, .682759, .339513, .646971, .670311, -.643406, -.369747);
void cloudShape(vec3 q, float lod, out vec4 broad, out vec4 bulk) {
  // Multi-octave incommensurate rotated curl domain warp eliminates periodic
  // Worley/Perlin lattice repetition from 0.3 m ground up to 600 km orbit
  // while preserving crisp sculpted cumulus billow contrast.
  vec4 wSample =
      textureLod(shapeNoise, parcelTurn2 * q * .00317 + vec3(.41, .60, .75), lod + 1.15);
  vec3 w = wSample.gba - .48;
  vec3 curlWarp = cross(w, vec3(.57735, -.57735, .57735)) + .45 * w.zxy;
  broad =
      textureLod(shapeNoise, parcelTurn * q * .00893 + .26 * curlWarp + vec3(.17, .31, .53), lod);
  broad.r = clamp(broad.r + .15 * (wSample.r - .48), 0., 1.);
  vec3 fineCurl = .14 * (broad.gba - .48) + .34 * curlWarp.yzx;
  bulk = textureLod(shapeNoise,
                    transpose(parcelTurn2) * q * .02971 + fineCurl + vec3(.63, .19, .41), lod + .45);
}
)GLSL";
inline const std::string aerialCompute =
    std::string("#version 460 core\n") + airCommon + froxelGrid + cloudSpace + R"GLSL(
uniform float sunOcclusion;
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba16f, binding = 0) writeonly uniform image3D dst;
layout(binding = 6) uniform sampler2D weatherMap;
layout(rgba16f, binding = 1) writeonly uniform image2D skyShadow;
float shaftVisibility(vec3 p, float h) {
  float hRef = h / WORLD_HEIGHT_RATIO;
  if (hRef > 8.)
    return 1.;
  vec4 local = textureLod(weatherMap, mapUV(normalize(p)), 0.);
  float mu = max(.12, dot(normalize(p), sun));
  float cloudMid = (local.a + .44 + .90 * local.r + 1.60 * local.g) * WORLD_HEIGHT_RATIO;
  vec3 q = p + sun * max(0., (cloudMid - h) / mu);
  vec4 column = textureLod(weatherMap, mapUV(normalize(q)), 0.);
  q = coordinates(q, length(q) - R);
  vec4 broad, bulk;
  cloudShape(q, .85, broad, bulk);
  float mass = max(0., .49 * broad.r + .38 * bulk.r + .13 * bulk.g - .795 + .585 * column.r);
  float depth = mass * (26. + 32. * column.g) * (1. - smoothstep(5., 8., hRef));
  return exp(-depth / max(.22, mu));
}
void main() {
  ivec2 id = ivec2(gl_GlobalInvocationID.xy);
  vec3 d = cameraRay((vec2(id) + .5) / vec2(imageSize(dst).xy));
  vec2 seg = airInterval(eyeKm, d);
  vec3 L = vec3(0), T = vec3(1);
  vec3 blocked = vec3(0);
  float last = seg.x;
  for (int z = 0; z < 32; z++) {
    float end = min(seg.y, seg.x + froxelDistance(float(z) / 31.));
    if (end > last) {
      float ds = (end - last) * .25;
      for (int i = 0; i < 4; i++) {
        vec3 q = eyeKm + d * (last + (float(i) + .5) * ds);
        blocked += airStep(q, d, sun, ds, shaftVisibility(q, length(q) - R),
                           1.-sunOcclusion, 1., L, T);
      }
      last = end;
    }
    imageStore(dst, ivec3(id, z), vec4(L, dot(T, vec3(.27, .56, .17))));
  }
  // Preserve the angular resolution of skyView while shadowing its single scattering.
  imageStore(skyShadow, id, vec4(vec3(1.) - blocked / max(vec3(.00001), L + blocked), 1));
}
)GLSL";

// Bake the two CPU probe directions from the same scattering solution.
// The small table is read once at startup; querying PBR lighting never waits
// for a frame's sky-view dispatch to complete.
inline const std::string probeCompute =
    std::string("#version 460 core\n") + airCommon + R"GLSL(
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba16f, binding = 0) writeonly uniform image2D dst;
void main() {
  ivec2 id = ivec2(gl_GlobalInvocationID.xy);
  float mu = 2. * float(id.x) / 127. - 1., k = float(id.y % 32) / 31.;
  vec3 p = vec3(0, 0, R + .003 + top * k * k), light = vec3(sqrt(max(0., 1. - mu * mu)), 0, mu);
  vec3 d = id.y < 32 ? vec3(0, 0, 1) : vec3(0, 1, 0);
  vec2 seg = airInterval(p, d);
  vec3 L = vec3(0), T = vec3(1);
  for (int i = 0; i < 32 && seg.y > seg.x; i++)
    airStep(p + d * mix(seg.x, seg.y, (float(i) + .5) / 32.), d, light, (seg.y - seg.x) / 32.,
            1., 1., 1., L, T);
  imageStore(dst, id, vec4(L, 1));
}
)GLSL";
class Atmosphere {
  Program transProgram{transCompute.c_str()},
      multiProgram{multiCompute.c_str()}, skyProgram{skyCompute.c_str()},
      aerialProgram{aerialCompute.c_str()};
  GLuint trans = 0, multi = 0, sky = 0, moonSky = 0, aerial = 0, skyShadow = 0;
  std::array<V3, 128 * 64> probe{};
  static void imageOut(GLuint texture, bool volume = false) {
    glBindImageTexture(0, texture, 0, volume ? GL_TRUE : GL_FALSE, 0,
                       GL_WRITE_ONLY, GL_RGBA16F);
  }

public:
  static GLuint texture(GLenum target, GLenum format, int w, int h,
                        int depth = 1, int levels = 1) {
    GLuint tex;
    glCreateTextures(target, 1, &tex);
    if (target == GL_TEXTURE_3D)
      glTextureStorage3D(tex, levels, format, w, h, depth);
    else
      glTextureStorage2D(tex, levels, format, w, h);
    glTextureParameteri(tex, GL_TEXTURE_MIN_FILTER,
                        levels > 1 ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR);
    glTextureParameteri(tex, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    for (auto wrap : {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_TEXTURE_WRAP_R})
      glTextureParameteri(tex, wrap, GL_CLAMP_TO_EDGE);
    return tex;
  }
  static void dispatch(int x, int y, int z = 1) {
    glDispatchCompute(x, y, z);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                    GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
  }
  Atmosphere() {
    trans = texture(GL_TEXTURE_2D, GL_RGBA16F, 256, 64);
    multi = texture(GL_TEXTURE_2D, GL_RGBA16F, 32, 32);
    sky = texture(GL_TEXTURE_2D, GL_RGBA16F, 256, 128);
    moonSky = texture(GL_TEXTURE_2D, GL_RGBA16F, 256, 128);
    aerial = texture(GL_TEXTURE_3D, GL_RGBA16F, 64, 40, 32);
    skyShadow = texture(GL_TEXTURE_2D, GL_RGBA16F, 64, 40);
    transProgram.use();
    imageOut(trans);
    dispatch(32, 8);
    multiProgram.use();
    glBindTextureUnit(1, trans);
    imageOut(multi);
    dispatch(4, 4);
    Program bake(probeCompute.c_str());
    bake.use();
    GLuint table = texture(GL_TEXTURE_2D, GL_RGBA16F, 128, 64);
    glBindTextureUnit(2, multi);
    imageOut(table);
    dispatch(16, 8);
    glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
    glGetTextureImage(table, 0, GL_RGB, GL_FLOAT, sizeof(probe), probe.data());
    glDeleteTextures(1, &table);
  }
  ~Atmosphere() {
    GLuint ids[] = {trans, multi, sky, moonSky, aerial, skyShadow};
    glDeleteTextures(6, ids);
  }
  void bind() const {
    glBindTextureUnit(1, trans);
    glBindTextureUnit(2, multi);
    glBindTextureUnit(7, sky);
    glBindTextureUnit(8, aerial);
  }
  V3 probeColor(float h, float mu, bool horizon) const {
    float x = std::clamp(.5f + .5f * mu, 0.f, 1.f) * 127.f;
    float y = std::sqrt(std::clamp(h / AirColumn::top, 0.f, 1.f)) * 31.f;
    int i = std::min(126, int(x)), j = std::min(30, int(y));
    float u = x - i, v = y - j;
    int k = (j + (horizon ? 32 : 0)) * 128 + i;
    return (probe[k] * (1 - u) + probe[k + 1] * u) * (1 - v) +
           (probe[k + 128] * (1 - u) + probe[k + 129] * u) * v;
  }
  GLuint skyView() const { return sky; }
  GLuint lunarSkyView() const { return moonSky; }
  void updateSky(V3 eye, V3 light, float sunOcclusion, bool lunarPass = false) {
    bind();
    skyProgram.use();
    skyProgram.set("eyeKm", eye * .001f);
    skyProgram.set("sun", light);
    skyProgram.set("sunOcclusion", sunOcclusion);
    skyProgram.set("lunarPass", int(lunarPass));
    imageOut(lunarPass ? moonSky : sky);
    dispatch(32, 16);
  }
  void updateAerial(const RenderFrame &frame, V3 right, V3 up, float flowX,
                    float flowY, const GLfloat *storms) {
    auto &p = aerialProgram;
    p.use();
    p.set("eyeKm", frame.eye * .001f);
    p.set("sun", frame.sun);
    p.set("sunOcclusion", frame.sunOcclusion);
    p.set("forwardDir", frame.forward);
    p.set("rightVec", right);
    p.set("upVec", up);
    p.set("cameraJitter", frame.jitterX, frame.jitterY);
    p.set("flow", flowX, flowY);
    glUniform4fv(p.loc("storms[0]"), 4, storms);
    imageOut(aerial, true);
    glBindImageTexture(1, skyShadow, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    dispatch(8, 5);
    glBindTextureUnit(14, skyShadow);
  }
};
} // namespace planet
