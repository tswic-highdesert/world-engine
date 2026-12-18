#pragma once
#include "planet_atmosphere.hpp"
#include "planet_dust.hpp"
#include "planet_moon_sky.hpp"
#include "planet_tides_shaders.hpp"
#include "planet_ocean_optics.hpp"
#include "planet_vent_volume.hpp"
#include "planet_surface_shaders.hpp"
#include "planet_tile_cache.hpp"
#include "planet_water_shaders.hpp"

namespace planet {
// Shared with the foliage cull pass. The CPU reduces the world-space phases
// at the double-precision eye. Receivers add only their eye-relative metres.
inline constexpr char canopyWindGLSL[] = R"GLSL(
layout(std140,binding=1) uniform CanopyWind {
  vec4 frontWave, crossWave; // wave vectors in radians/metre, phase at the eye
  vec4 windClock;            // bough phase, flutter phase, weather load
};
float passingGust(vec3 rel) {
  float along=dot(frontWave.xyz,rel)+frontWave.w;
  float across=dot(crossWave.xyz,rel)+crossWave.w;
  float band=.5+.5*cos(along+.86*sin(across));
  return windClock.z*(.075+1.70*band*band*band)*(.84+.16*cos(2.*along-across));
}
vec3 canopyFlow(vec3 up) {
  vec3 along=frontWave.xyz-up*dot(up,frontWave.xyz);
  return along/max(length(along),.02);
}
)GLSL";

inline constexpr char weatherQuad[] = R"GLSL(#version 460 core
out vec2 uv;
void main() {
  uv = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
  gl_Position = vec4(uv * 2. - 1., 0, 1);
}
)GLSL";

// First tabulate a periodic gradient and F1 Worley basis. Higher octaves can
// then reuse it by trilinear lookup rather than repeating the neighbour search.
inline constexpr char noiseBasisCompute[] = R"GLSL(#version 460 core
layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;
layout(rgba8, binding = 0) writeonly uniform image3D dst;
vec3 hashCell(ivec3 cell) {
  uvec3 c = uvec3(cell) & 7u;
  uint h = c.x * 84361u ^ c.y * 18691u ^ c.z * 67741u;
  h ^= h >> 16;
  h *= 2246822519u;
  h ^= h >> 13;
  h *= 3266489917u;
  h ^= h >> 16;
  return vec3(uvec3(h, h >> 10, h >> 20) & 1023u) / 1023.;
}
void main() {
  ivec3 id = ivec3(gl_GlobalInvocationID), c = id / 16;
  vec3 f = fract((vec3(id) + .5) / 16.), w = f * f * f * (f * (f * 6. - 15.) + 10.);
  float dist = 3., gradient = 0.;
  for (int z = -1; z <= 1; z++)
    for (int y = -1; y <= 1; y++)
      for (int x = -1; x <= 1; x++) {
        ivec3 offset = ivec3(x, y, z);
        vec3 delta = f - vec3(offset);
        vec3 h = hashCell(c + offset), v = delta - mix(vec3(.075), vec3(.925), h);
        dist = min(dist, dot(v, v));
        if (min(x, min(y, z)) >= 0) {
          vec3 weights = mix(1. - w, w, vec3(offset));
          gradient += dot(delta, normalize(h - .499)) * weights.x * weights.y * weights.z;
        }
      }
  imageStore(dst, id, vec4(.5 + .70 * gradient, 1. - min(1., sqrt(dist)), 0, 1));
}
)GLSL";
inline constexpr char noiseShapeCompute[] = R"GLSL(#version 460 core
layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;
layout(binding = 4) uniform sampler3D basis;
layout(rgba8, binding = 0) writeonly uniform image3D dst;
void main() {
  ivec3 id = ivec3(gl_GlobalInvocationID);
  vec3 q = (vec3(id) + .5) / 128.;
  vec2 a = textureLod(basis, q, 0.).rg, b = textureLod(basis, q * 2. + .37, 0.).rg;
  vec2 c = textureLod(basis, q * 4. + .61, 0.).rg;
  float billow = a.g * .59 + b.g * .28 + c.g * .13;
  imageStore(dst, id,
             vec4(clamp((.72 * a.r + .28 * b.r) * 1.04 + .40 * (billow - .43), 0., 1.), a.g,
                  b.g, c.g));
}
)GLSL";
// GL image units cannot write RGB8. Pack four RGB texels into three uints
// and upload from the same GPU buffer as a pixel-unpack buffer.
inline constexpr char noiseDetailCompute[] = R"GLSL(#version 460 core
layout(local_size_x = 64) in;
layout(binding = 4) uniform sampler3D basis;
layout(std430, binding = 0) writeonly buffer Pixels { uint packedRGB[]; };
void main() {
  uint group = gl_GlobalInvocationID.x;
  uvec3 rgb[4];
  for (uint i = 0u; i < 4u; i++) {
    uint n = 4u * group + i;
    vec3 p = (vec3(n % 32u, (n / 32u) % 32u, n / 1024u) + .5) / 32.;
    vec3 v = textureLod(basis, p + .21, 0.).rrr;
    vec3 curl =
        vec3(textureLod(basis, p.yzx + .02, 0.).r, textureLod(basis, p.zxy + .19, 0.).r, v.r) -
        .5;
    vec3 q = p + .13 * curl;
    rgb[i] =
        uvec3(255. * vec3(textureLod(basis, q, 0.).g, textureLod(basis, 2. * q + .34, 0.).g,
                          clamp(length(curl) * 2., 0., 1.)) +
              .5);
  }
  packedRGB[3u * group] = (rgb[0].r) | (rgb[0].g << 8) | (rgb[0].b << 16) | (rgb[1].r << 24);
  packedRGB[3u * group + 1u] =
      (rgb[1].g) | (rgb[1].b << 8) | (rgb[2].r << 16) | (rgb[2].g << 24);
  packedRGB[3u * group + 2u] =
      (rgb[2].b) | (rgb[3].r << 8) | (rgb[3].g << 16) | (rgb[3].b << 24);
}
)GLSL";

// High-pass a toroidal white-noise tile, then rank the result to restore
// uniform step offsets. The golden-ratio frame rotation preserves that PDF.
inline constexpr char noiseJitterCompute[] = R"GLSL(#version 460 core
layout(local_size_x = 16, local_size_y = 16) in;
layout(r8, binding = 0) writeonly uniform image2D dst;
shared float values[256];
float white(ivec2 pixel) {
  uvec2 xy = uvec2(pixel) & 63u;
  uint h = (xy.x + 64u * xy.y) * 747796405u + 2891336453u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  return float((h ^ (h >> 22u)) >> 8u) / 16777216.;
}
void main() {
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  float value = white(p);
  for (int y = -1; y <= 1; y++)
    for (int x = -1; x <= 1; x++)
      if (x != 0 || y != 0)
        value -= white(p + ivec2(x, y)) * ((x == 0 || y == 0) ? .19 : .06);
  uint index = gl_LocalInvocationIndex;
  values[index] = value;
  barrier();
  int rank = 0;
  for (uint i = 0u; i < 256u; i++)
    if (values[i] < value || (values[i] == value && i < index))
      rank++;
  imageStore(dst, p, vec4(float(rank) / 255.));
}
)GLSL";

inline constexpr char weatherFields[] = R"GLSL(
layout(binding = 3) uniform sampler2DArray climateAtlas;
layout(binding = 5) uniform sampler3D detailNoise;
layout(binding = 6) uniform sampler2D weatherMap;
uniform int hasClimate;
uniform vec4 liquid, rain, winding;
uniform vec3 moonDirection;
uniform float moonIrradiance, nightWeight;
float field(vec3 p) { return textureLod(shapeNoise, p, 0.).r; }
float smoothBand(float x, float center, float width) {
  float k = (x - center) / width;
  return exp(-k * k);
}
vec4 climate(vec3 n) {
  vec3 a = abs(n);
  int face;
  vec2 s;
  if (a.x >= a.y && a.x >= a.z) {
    face = n.x > 0. ? 0 : 1;
    s = vec2(n.x > 0. ? -n.z : n.z, -n.y) / a.x;
  } else if (a.y >= a.z) {
    face = n.y > 0. ? 2 : 3;
    s = vec2(n.x, n.y > 0. ? n.z : -n.z) / a.y;
  } else {
    face = n.z > 0. ? 4 : 5;
    s = vec2(n.z > 0. ? n.x : -n.x, -n.y) / a.z;
  }
  float size = float(textureSize(climateAtlas, 0).x);
  return textureLod(climateAtlas, vec3(((s * .5 + .5) * (size - 1.) + .5) / size, face), 0.);
}
)GLSL";
inline const std::string weatherMapCompute =
    std::string("#version 460 core\n") + airCommon + cloudSpace + weatherFields + seasonGridGLSL + field::waterColumnGLSL + R"GLSL(
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba16f, binding = 0) writeonly uniform image2D dst;
layout(rgba16f,binding=1) writeonly uniform image2D columnMap;
uniform float itczZ;
uniform float photoCloudBias;
void main() {
  ivec2 id = ivec2(gl_GlobalInvocationID.xy);
  vec2 ll = ((vec2(id) + .5) / vec2(imageSize(dst)) - .5) * vec2(2. * pi, pi);
  vec3 n = vec3(cos(ll.y) * vec2(cos(ll.x), sin(ll.x)), sin(ll.y));
  vec3 q = turn(n, flow);
#ifdef WORLD_CLOUD_OFFSET
  vec3 s = q + WORLD_CLOUD_OFFSET;
#else
  vec3 s = q;
#endif
  vec3 sr = parcelTurn * s, sr2 = parcelTurn2 * s;
  float gyre = field(sr * 1.15 + vec3(.37, .19, .61));
  float synoptic = field(sr2 * .63 + .24 * (gyre - .48) + vec3(.23, .71, .41));
  vec4 land = hasClimate != 0 ? climate(n) : vec4(0, .4, .15, 0);
  float lon = atan(q.y, q.x);
  float lat = n.z + .09 * sin(2. * lon + .36) + .078 * (gyre - .5);
  float itcz = smoothBand(lat, itczZ + .015, .14);
  float jetLat =
      .51 + .15 * sin(2. * lon - .7) + .052 * sin(4. * lon + .5) + .060 * (gyre - .5);
  float front = smoothBand(abs(lat), jetLat, .058 + .044 * synoptic);
  float jet = field(parcelTurn * vec3(s.xy * .75, lat * 2.9) + gyre * .27);
  float streets = field(parcelTurn2 * vec3(s.xy * .66, lat * 3.85) + .18 * gyre);
  float cover = .16 + 1.32 * (synoptic - .49) + itcz * (.28 + .96 * (jet - .5)) +
                front * (.40 + .94 * (streets - .48)) + .13 * land.g - .49 * land.b;
  if (worldMoisture != 1.)
    cover += clamp(.35 * (worldMoisture - 1.), -.35, .18);
  if (WORLD_STORM_INTENSITY != 1.)
    cover += .06 * (WORLD_STORM_INTENSITY - 1.);
  if (photoCloudBias != 0.)
    cover += photoCloudBias;
  float storm = 0., precip = 0.;
  for (int i = 0; i < 4; i++) {
    vec3 c = storms[i].xyz, delta = n - c;
    float r = length(delta) * storms[i].w;
    if (r > 1.95)
      continue;
    vec3 east = normalize(vec3(-c.y, c.x, 0)), north = cross(c, east);
    vec2 xy = vec2(dot(delta, east), dot(delta, north)) * storms[i].w;
    xy += vec2(.14 * (gyre - .5), .19 * (jet - .50)) +
          .12 * r * vec2(sin(2.3 * xy.y), .63 * sin(2.1 * xy.x));
    float a = atan(xy.y, xy.x) + .35 * winding[i];
    float warped = length(xy * vec2(.94, 1.08)) + .085 * (gyre - .5) +
                   .052 * sin(2. * a) * smoothstep(.05, .4, r);
    float windingAngle = a + 3.85 * log(.23 + warped) + .31 * sin(a + .4) * warped;
    float arm = pow(.5 + .5 * cos(2. * windingAngle + .85 * (jet - .5)), 3.4);
    float feeder = pow(.5 + .5 * cos(3. * windingAngle - .7 + 1.6 * (synoptic - .49)), 5.) *
                   smoothstep(.50, 1., r);
    float shield = exp(-1.7 * r * r), edge = 1. - smoothstep(1., 1.9, r);
    float eye = smoothstep(.066, .19, warped);
    float wall = smoothBand(warped, .25 + .025 * sin(3. * a), .135);
    float mass = edge * eye * (.24 * shield + .89 * arm + .53 * wall + .22 * feeder);
    if (WORLD_STORM_INTENSITY != 1.)
      mass = clamp(mass * WORLD_STORM_INTENSITY, 0., 1.35);
    float moist = .22 + mass * (.70 + .29 * liquid[i]) + .60 * (jet - .49);
    cover = mix(cover, max(cover * .54, moist) * eye, edge);
    storm = max(storm, mass);
    float rainRate = edge * (wall + .43 * arm * shield) * rain[i] * 6.3;
    if (WORLD_STORM_INTENSITY != 1.)
      rainRate *= WORLD_STORM_INTENSITY;
    precip = max(precip, rainRate);
  }
  vec4 column=waterColumn(n,-land.r,max(land.g,land.a),storm);
  if(hasClimate!=0 && land.r<0.) {
    SeasonPair marine=sampleSeasonGrid(n);
    column.x+=.46*marine.flora.x; // plankton chlorophyll changes spectral attenuation
    column.w=marine.climate.x;
  }
  imageStore(columnMap, id, column);
  imageStore(dst, id,
             vec4(clamp(cover, 0., 1.), clamp(storm, 0., 1.), clamp(precip, 0., 1.),
                  1.82 + .65 * (gyre - .5) - .58 * storm + .91 * max(0., land.r * .001)));
}
)GLSL";

inline constexpr char weatherDepth[] = R"GLSL(
layout(binding = 0) uniform sampler2D sceneDepth;
uniform float nearM, farM;
uniform int reversedZ;
float depthKm(float raw, vec3 ray) {
  bool sky = reversedZ != 0 ? raw <= 0. : raw >= 1.;
  if (sky)
    return 1e7;
  float z = reversedZ != 0 ? nearM / raw : nearM * farM / (farM * (1. - raw) + nearM * raw);
  return .001 * z / max(.00001, dot(ray, forwardDir));
}
float depthMark(float km) { return km >= 1e7 ? -2. : log2(1. + km * 1000.); }
float markDistKm(float mark) { return mark < 0. ? 1e7 : .001 * max(0., exp2(mark) - 1.); }
// Bilateral depth discontinuity weight for cloud upsampling and history.
// When both endpoints sit strictly behind the cloud layer, or along the
// distant planetary horizon from inside the atmosphere (non-orbital, where
// the 600 km-radius horizon sits ~50-60 km through the full cloud column),
// taper depth rejection cleanly to zero so clouds never crack along the
// horizon line while keeping crisp rejection around foreground ridges and
// the orbital planet limb.
float cloudDepthError(float sampleMark, float targetMark, float cloudMoment) {
  float raw = abs(sampleMark - targetMark);
  float nearDist = min(markDistKm(sampleMark), markDistKm(targetMark));
  float cloudDist = max(0., exp2(cloudMoment) - 1.);
  float behind = smoothstep(cloudDist * 1.10 + 1.5, cloudDist * 1.30 + 6.0, nearDist);
  float eyeAlt = length(eyeKm) - R;
  float inAir = 1. - smoothstep(14., 28., eyeAlt);
  float horizonBlend = inAir * smoothstep(22., 44., nearDist);
  return raw * (1. - max(behind, horizonBlend));
}
)GLSL";

// Two snapped, camera-local height maps keep the terrain field out of the
// pixel march. Store the surface of the water as the floor over a flooded bed.
inline const std::string humidityGround = std::string("#version 460 core\n") +
    cubeDirGLSL + fieldHostGLSL + unfoldGLSL(field::terrainFieldGLSL()) +
    "uniform float cell;\n" + waterPlanetBedGLSL + surveyedBankGLSL + R"GLSL(
layout(binding=35) uniform sampler2D bankStrips;
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba16f, binding = 0) writeonly uniform image2D floorMap;
layout(r16f, binding = 1) writeonly uniform image2D ridgeSnowline;
uniform int chartFace;
uniform vec2 chartCentre;
uniform float spacingM;
void main() {
  ivec2 id = ivec2(gl_GlobalInvocationID.xy);
  vec2 p = (vec2(id) + .5 - .5 * vec2(imageSize(floorMap))) * spacingM + chartCentre;
  dvec3 dir = cubeDirD(chartFace, dvec2(p) / double(planetRadius));
  Ground g = ground(dir, .5 * spacingM);
  float forest = smoothstep(.18, .72, g.zone.x) * (1. - smoothstep(.22, .58, g.zone.y));
  forest *= 1. - smoothstep(8., 100., -g.h);
  float wetland = max(g.trait.z, 1. - smoothstep(12., 180., g.h));
  float lakeshore = g.zone.z * (1. - smoothstep(8., 75., g.h)) *
                    (1. - smoothstep(180., 500., -g.h));
  float bank = max(forest * wetland, .62 * lakeshore);
  float floorM = max(0., g.h);
  // Surf-zone vapour clings to the breaking strip; deeper water clears.
  float shoreVapor=.5*(1.-smoothstep(1.,6.,-g.h))*(1.-smoothstep(-.15,1.2,g.h));
  // Wave-ventilated open sea does not hold the still-air bank of a wooded
  // shore, and a headland within a few hundred metres of it is swept by the
  // same breeze. Thin that veil over the open coast; the surveyed reach
  // below keeps its own estuary mist.
  float openSea=smoothstep(.5,6.,-g.h), seaward=openSea;
  if (seaward<1. && g.h<90.) {
    for (int k=0;k<6;++k) {
      float a=1.0472*float(k)+.4;
      vec2 o=p+vec2(cos(a),sin(a))*240.;
      dvec3 od=cubeDirD(chartFace,dvec2(o)/double(planetRadius));
      seaward=max(seaward,smoothstep(.5,6.,-ground(od,.5*max(spacingM,24.)).h));
    }
  }
  bank*=1.-.85*seaward;
  forest*=1.-.85*seaward;
  if (g.overlay > 0.) {
    vec2 at = planetRadius * vec2(dir.xz / dir.y);
    vec2 channel=surveyedBank(bankStrips,at);
    float margin=channel.x;
    float river = (1. - smoothstep(100., 950., margin)) * g.overlay;
    float level=channel.y;
    float estuary=river*lowerReachWeight(at.y);
    shoreVapor=estuary*(1.-smoothstep(-.2,2.,g.h-level));
    bank = max(bank, river * (1. - smoothstep(25., 240., g.h - level)));
    floorM = max(floorM, level * (1. - smoothstep(20., 110., margin)) * g.overlay);
    // Open water has no canopy shafts. Keep its vapour in the shallow layer.
    float emergent=smoothstep(.1,5.,g.h-level);
    forest = max(forest, g.overlay * (1. - smoothstep(150., 650., g.h - level)) * .68);
    forest *= 1.-estuary*(1.-emergent);
    bank *= 1.-.84*estuary*(1.-emergent);
  }
  float habitat=shoreVapor>.001?-shoreVapor:forest*smoothstep(-.5,1.5,g.h);
  if (g.zone.y > .55 && g.overlay <= 0. && g.h > 4.) {
    // Arid erg dunes encode loose sand cover and downwind crest convexity
    // in negative y/z channels so dune-crest saltation streamers peel cleanly
    // off brinks without affecting humid canopy or alpine mist charts.
    vec3 upDir = vec3(dir);
    vec3 regional = dot(upDir, outbackAxis) > dot(upDir, desertAxis) ? windOutback : windMain;
    vec3 wind = normalize(regional - upDir * dot(regional, upDir));
    double span = double(max(spacingM, 18.)) / double(planetRadius);
    float upwind = ground(normalize(dir - dvec3(wind) * span), spacingM).h;
    float downwind = ground(normalize(dir + dvec3(wind) * span), spacingM).h;
    float crest = clamp((2. * g.h - upwind - downwind) / max(spacingM, 18.), 0., 1.);
    imageStore(floorMap, id, vec4(floorM, -g.cover.x, -crest, 0.));
  } else {
    imageStore(floorMap, id, vec4(floorM, forest, bank, habitat));
  }
  if(spacingM>50.) {
    float offset=0.;
    if(g.h>1000.) {
      dvec3 at=dir*double(planetRadius);
      offset=clamp(525.*fbm(at,140000.,8,.64,spacingM,801u)+160.*fbm(at,1400.,5,.60,spacingM,802u),-800.,800.);
    }
    imageStore(ridgeSnowline,id,vec4(offset));
  }
}
)GLSL";

// Air has no surface normal or self-shadow bias. One hardware-filtered
// comparison per cascade suffices with independent blue-noise ray samples.
inline constexpr char mistShadow[] = R"GLSL(
uniform sampler2DArrayShadow csmMap;
uniform mat4 csmMatrix[3];
uniform vec4 csmTexel;
uniform vec3 csmOffset[3];
// `volumeShare` is the part of the returned light that came from the
// treeless far map or from beyond every map. Only that part still has to
// pass through the forest light volume's canopy.
float mistSun(vec3 relative, out float volumeShare) {
  volumeShare = 1.;
  if (csmTexel.w == 0.) return 0.;
  float visibility = 0., remaining = 1., farLit = 0.;
  for (int i = 0; i < 3; ++i) {
    vec3 q = (csmMatrix[i] * vec4(relative + csmOffset[i], 1.)).xyz;
    float cover = (1. - smoothstep(.84, .97, max(abs(q.x), abs(q.y)))) *
                  smoothstep(0., .02, q.z) * (1. - smoothstep(.95, 1., q.z));
    if (cover > 0.) {
      float visible = remaining * cover * texture(csmMap, vec4(q.xy * .5 + .5, i, q.z));
      if (i == 2) farLit = visible;
      visibility += visible;
      remaining *= 1. - cover;
      if (remaining <= 0.) break;
    }
  }
  visibility += remaining;
  volumeShare = (farLit + remaining) / max(visibility, 1.e-8);
  return visibility;
}
float mistSun(vec3 relative) {
  float volumeShare;
  return mistSun(relative, volumeShare);
}
)GLSL";
// Sun shafts in ordinary air, shared by the volume march and its test. A thin
// aerosol near the ground scatters sunlight only where shadow stands beside
// it: the beam through an arch or a canopy gap and the lit edge of a cleft
// shadow glow, while open sunlit ground and open sky gain no veil.
inline constexpr char sunShaftGLSL[] = R"GLSL(
// Extinction per metre at one march sample. `air` holds the extinction at the
// ground and the scale height; the shafts live between 1.5 and 180 m.
float shaftDust(vec2 air, float agl, float d) {
  return air.x * exp(-max(agl, 0.) / air.y) * smoothstep(1.5, 9., d) * (1. - smoothstep(110., 180., d));
}
// Offset to the neighbour taps of march step `i`: perpendicular to the sun, 2
// to 10 m away, turning by the golden angle from one step to the next. The
// pattern is fixed per step, so neighbouring pixels agree and no grain shows.
vec3 shaftNeighbour(vec3 sun, int i) {
  vec3 a = normalize(cross(sun, vec3(.31, .77, .55))), b = cross(sun, a);
  float turn = 2.39996 * float(i);
  return mix(2., 10., fract(.618034 * float(i))) * (cos(turn) * a + sin(turn) * b);
}
// Sunlit dust at one march sample `q`, per metre of path. Also returns the
// sample's own sun visibility, or -1 where there is no dust.
float shaftStep(vec2 air, vec3 q, float agl, float d, out float sunTap, out float sunShare) {
  sunTap = -1.;
  sunShare = 0.;
  float dust = shaftDust(air, agl, d);
  if (dust <= 1.e-8) return 0.;
  sunTap = mistSun(q, sunShare);
  return dust * sunTap;
}
// The shadow maps also call the inside of the ground dark. A neighbour tap
// counts only where it hangs in the air, `above` metres over the terrain.
float shaftClear(float above) { return smoothstep(.5, 2.5, above); }
// Shadow at `q`, a neighbour of a lit sample.
float shaftShade(vec3 q) { return 1. - mistSun(q); }
// `lobe` holds the side-scatter floor and the forward gain of the grains;
// `column` is the path integral of shaftStep weighted by the shade beside
// each sample, and saturates like any veil.
vec3 shaftGlow(vec3 tint, vec2 lobe, float direct, float phase, float column) {
  return tint * (direct * (lobe.x + lobe.y * min(phase, 6.)) * (1. - exp(-column)));
}
)GLSL";
inline const std::string mistMarch = std::string(faceFrameGLSL) + mistShadow + snowGLSL + canopyWindGLSL + canopy::sampleGLSL + sunShaftGLSL + R"GLSL(
layout(binding = 9) uniform sampler2D fineGround;
layout(binding = 10) uniform sampler2D valleyGround;
layout(binding = 11) uniform sampler2D ridgeSnowline;
uniform vec4 chartCentres;
uniform int chartFace;
uniform float humidityFade, eyeAltitude, monsoon, woodlandAir, sandLoad, sandTravel;
// Thin dry aerosol that every land biome carries near the ground: extinction
// per metre, scale height in metres. It only shows as shafts (sunShaftGLSL).
uniform vec2 sunbeamAir, sunbeamLobe;
uniform vec3 sunbeamTint;
uniform vec3 noiseOrigin, sandDirection;
uniform vec4 alpineWind; // tangent velocity and speed, m/s
uniform vec4 alpineAir;  // activation, snow transport threshold, banner elevation, local snowline
uniform vec3 driftOrigin, streamerOrigin;
// Sample the upwind source on the cached 96 m terrain chart. The source's
// slope and snow decide emission, even when the parcel is over a valley.
float ridgeAerosol(vec3 p, float travel, float height, float plume) {
  vec3 source=p-alpineWind.xyz*travel;
  float divisor=dot(source,faceOrigin(chartFace));
  vec2 st=WORLD_RADIUS_M*vec2(dot(source,faceAxisU(chartFace)),dot(source,faceAxisV(chartFace)))/divisor;
  vec2 uv=.5+(st-chartCentres.zw)/(128.*96.);
  if(any(greaterThan(abs(uv-.5),vec2(.475)))) return 0.;
  vec4 chart=textureLod(valleyGround,uv,0.);
  if(chart.x<1250.) return 0.;
  vec2 dx=vec2(1./128.,0);
  vec2 slope=vec2(textureLod(valleyGround,uv+dx,0.).x-textureLod(valleyGround,uv-dx,0.).x,
                  textureLod(valleyGround,uv+dx.yx,0.).x-textureLod(valleyGround,uv-dx.yx,0.).x)/192.;
  vec3 wind=alpineWind.xyz/max(alpineWind.w,.01);
  vec2 chartWind=vec2(dot(wind,faceAxisU(chartFace)),dot(wind,faceAxisV(chartFace)));
  float rise=dot(slope,chartWind), up=inversesqrt(1.+dot(slope,slope));
  float snow=snowCover(chart.x,alpineAir.w+textureLod(ridgeSnowline,uv,0.).r,up,-rise*up,.4,.60,.75);
  float loose=float(up<.75 && snow>.5 && alpineWind.w>alpineAir.y)*smoothstep(.18,.84,rise);
  float down=textureLod(valleyGround,uv+chartWind*(2.5/128.),0.).x;
  float crest=smoothstep(-42.,65.,chart.x-down);
  float banner=smoothstep(alpineAir.z,alpineAir.z+260.,chart.x)*crest*smoothstep(.03,.55,rise);
  float lift=height-chart.x-travel*(.67+.34*plume);
  float envelope=exp(-abs(lift)/(10.+.83*travel));
  return envelope*(.0028*loose+.0015*banner)*(.44+.56*crest)*plume;
}
vec4 humidityFloor(vec3 p, float distanceM) {
  vec2 st = WORLD_RADIUS_M * vec2(dot(p, faceAxisU(chartFace)), dot(p, faceAxisV(chartFace))) /
            dot(p, faceOrigin(chartFace));
  vec2 wide = (st - chartCentres.zw) / (128. * 96.);
  vec4 g = textureLod(valleyGround, .5 + wide, 0.);
  g.yzw *= 1. - smoothstep(.45, .495, max(abs(wide.x), abs(wide.y)));
  if (distanceM < 380.) {
    vec2 fine = (st - chartCentres.xy) / (128. * 6.);
    float edge = smoothstep(.38, .49, max(abs(fine.x), abs(fine.y)));
    edge = max(edge, smoothstep(260., 380., distanceM));
    g = mix(textureLod(fineGround, .5 + fine, 0.), g, edge);
  }
  return g;
}
void canopyMist(vec3 ray, float stopM, float jitter, inout vec3 L, inout float T,
                inout float weight, inout float moment) {
  vec3 up = normalize(eyeKm);
  float slope = dot(ray, up), mu = dot(sun, up);
  float day = smoothstep(-.09, .22, mu), direct = smoothstep(.012, .14, mu);
  float phase = min(8., hg(dot(ray, sun), .77));
  vec3 sky = mix(vec3(.004, .012, .015), vec3(.043, .093, .090), day);
  vec3 beam = vec3(1.32, 1.01, .60) * direct * (.11 + 1.10 * phase);
  float eyeAGL = eyeAltitude - humidityFloor(eyeKm * 1000., 0.).x;
  float monsoonCanopy = smoothstep(18., 44., eyeAGL);
  // Monsoon floor: deep cathedral emerald-slate shadow mist paired with crisp warm golden-amber shafts;
  // elevated canopy: luminous silver-cream stratified mist ribbons (never milky flat teal wash!).
  vec3 monsoonSkyTint = mix(vec3(.36, .58, .54), vec3(1.18, 1.16, 1.10), monsoonCanopy);
  sky *= mix(vec3(1), monsoonSkyTint, monsoon);
  beam *= mix(vec3(1), mix(vec3(1.44, 1.06, .52), vec3(1.22, 1.05, .74), monsoonCanopy), monsoon);
  // Northern woodland: crisp cool silvery-slate morning ground mist pooling in
  // the creek hollow & behind the birch backdrop, pierced by glowing low-angle
  // golden cathedral sunbeams ONLY along shadow-carved shafts (ZERO open amber haze wall!).
  float wlCanopy = smoothstep(2.0, 8.0, eyeAGL);
  vec3 wlSky = mix(vec3(.008, .016, .026), mix(vec3(.132, .192, .265), vec3(.142, .212, .295), wlCanopy), day);
  float wlFwd = pow(max(0., dot(ray, sun)), mix(2.8, 4.6, wlCanopy));
  float wlPhase = .30 + mix(.82, .56, wlCanopy) * pow(max(0., .5 + .5 * dot(ray, sun)), 2.2) +
                  mix(.68, .44, wlCanopy) * phase + mix(1.30, .64, wlCanopy) * wlFwd;
  vec3 wlBeam = mix(vec3(1.58, 1.22, .64), vec3(1.48, 1.24, .82), wlCanopy) * direct *
                mix(.44 + .96 * wlPhase, .30 + .74 * wlPhase, wlCanopy);
  sky = mix(sky, wlSky, woodlandAir);
  beam = mix(beam, wlBeam, woodlandAir);
  float nearEnd = min(180., stopM), farEnd = min(4100., stopM);
  // The shaft pool hangs between the trunks. Seen from above the crowns it
  // would only veil their tops, so it thins as the eye climbs out of it.
  float immersed = mix(mix(.15, .06, monsoon), 1., 1. - smoothstep(10., 40., eyeAGL));
  // In woodland-floor (eyeAGL < 3m), start cool silver mist & golden shafts right behind the nurse log (4.2m).
  // In woodland-canopy (eyeAGL >= 3m), keep foreground 0..26m crystal-clear & dark-contrasted!
  float wlStartM = mix(4.2, 26.0, wlCanopy);
  // Sample near shafts finely. The coarser, bank-following layer beyond
  // them carries skylight and thickens in low-angle light.
  bool shafts = sunbeamAir.x > 0. && direct > .001;
  float shaftLit = 0., shaftReach = 0.;
  for (int band = 0; band < 2; ++band) {
    float start = band == 0 ? .5 : 180., end = band == 0 ? nearEnd : farEnd;
    if (end <= start) continue;
    float qScale = clamp(volumetricStepScale, 0.25, 1.0);
    int baseSteps = int(clamp(ceil((end - start) / 3. * qScale), 4., 36.));
    int nearMin = max(8, int(round(32. * qScale)));
    int farSteps = max(8, int(round(24. * qScale)));
    int steps = band == 0 ? ((woodlandAir > 0.05 && wlCanopy < 0.5) ? max(baseSteps, nearMin) : baseSteps) : farSteps;
    float ds = (end - start) / float(steps);
    for (int i = 0; i < steps; ++i) {
      float u = (float(i) + jitter) / float(steps);
      float d = start + (end - start) * (band == 0 ? u : u * (.34 + .66 * u));
      float width = ds * (band == 0 ? 1. : .34 + 1.32 * (float(i) + .5) / float(steps));
      vec3 q = ray * d;
      vec4 g = humidityFloor(eyeKm * 1000. + q, d);
      float agl = eyeAltitude + d * slope + d * d * (1. - slope * slope) / (2.*WORLD_RADIUS_M) - g.x;
      float sunTap = -1., sunShare = 0., wlEdgeShade = 0.;
      if (shafts && band == 0 && agl > -.5) {
        float w = T * width * shaftStep(sunbeamAir, q, agl, d, sunTap, sunShare);
        if (w > 0.) {
          // Two opposite neighbours. A dark one must hang in the air to count.
          vec3 beside = shaftNeighbour(sun, i);
          float shade = 0.;
          for (float side = -1.; side < 2.; side += 2.) {
            vec3 at = q + side * beside;
            float dark = shaftShade(at);
            if (dark > 0.)
              shade += dark * shaftClear(agl + g.x + side * dot(beside, up) -
                                         humidityFloor(eyeKm * 1000. + at, d).x);
          }
          wlEdgeShade = clamp(.5 * shade, 0., 1.);
          w *= .5 * shade;
          shaftLit += w;
          shaftReach += w * d;
        }
      }
      if (g.y < 0.) {
        if (sandLoad <= 0. || agl < 0. || agl > 16.) continue;
        vec3 wind = sandDirection, side = cross(up, wind);
        vec3 anchor = eyeKm * 1000. + q;
        vec3 stream = vec3(dot(anchor, wind) / 64. - sandTravel / 64.,
                           dot(anchor, side) / 20., agl / 11.);
        float warp = textureLod(shapeNoise, stream * .28125, .8).g;
        float streak = textureLod(detailNoise, stream + vec3(.14, .56, .22) * warp, .5).r;
        float gust = sandLoad * (.28 + 1.25 * warp * warp);
        float sheet = smoothstep(.16, .55, agl) * (1. - smoothstep(.9, 2.8, agl));
        float fetch = 8. + 16. * warp;
        vec4 sourceBed = humidityFloor(anchor - wind * fetch, d);
        float brink = max(-g.z, -sourceBed.z);
        float lift = 1.0 + 3.0 * warp + clamp(sourceBed.x - g.x, 0., 5.5);
        float ribbon = exp(-abs(agl - lift) / (.60 + .95 * warp)) * max(0., brink);
        // Sunlit blowing golden-amber sand-veil wisps peeling off barchan crests;
        // crisp in immediate foreground while streaming across sunlit dune brinks.
        // An active extreme-weather haboob pulls the veil closer and thickens it.
        float haboobMode = (extremeWeather.y > .0001 && extremeWeather.x > 2.5) ? extremeWeather.y : 0.;
        float distFade = mix(smoothstep(28., 96., d), smoothstep(6., 32., d), haboobMode);
        float density = max(0., -g.y) * distFade * gust *
                        smoothstep(.30, .72, streak + .34 * (warp - .5)) *
                        ((.0045 + .011 * haboobMode) * sheet + (.028 + .030 * haboobMode) * ribbon);
        float w = T * (1. - exp(-min(width, 28.) * density));
        vec3 ochre = mix(vec3(.24, .13, .048), vec3(1.32, .82, .30), day);
        L += w * ochre * (.74 + .54 * min(2.6, phase));
        T -= w;
        weight += w;
        moment += w * d * .001;
        continue;
      }
      float ridgeAir=0.;
      if(alpineAir.x>0. && agl>0. && agl<1300. && g.x+agl>1250.) {
        vec3 wind=alpineWind.xyz/max(.01,alpineWind.w);
        vec3 stretched=q-.81*wind*dot(q,wind);
        vec3 warp=textureLod(shapeNoise,streamerOrigin+stretched/437.,1.).rgb;
        float billow=textureLod(shapeNoise,driftOrigin+stretched/113.+.63*warp,1.).r;
        float plume=smoothstep(.22,.72,.58*billow+.42*warp.g);
        float travel=14.+21.*warp.r;
        ridgeAir=ridgeAerosol(eyeKm*1000.+q,travel,g.x+agl,plume);
        ridgeAir+=.65*ridgeAerosol(eyeKm*1000.+q,travel+36.,g.x+agl,plume);
        ridgeAir*=alpineAir.x*(1.-smoothstep(3100.,4100.,d));
      }
      if (extremeWeather.y > .0001 && extremeWeather.x > 1.5 && extremeWeather.x < 2.5 &&
          agl > -2. && agl < 68.) {
        // Turbulent low-altitude alpine blizzard spindrift plumes blowing off
        // snow cornices, mountain ridges, and glacier slopes (dual-rotated
        // domain warp -> zero repeating patterns, crisp dark basalt gaps between ribbons).
        vec3 wind = alpineWind.xyz / max(.01, alpineWind.w);
        vec3 side = normalize(cross(up, wind));
        vec3 anchor = eyeKm * 1000. + q;
        float alongW = dot(anchor, wind) - extremeWeather.w * 28.;
        float acrossW = dot(anchor, side);
        vec3 uvw1 = vec3(alongW * .0048, acrossW * .0125, max(0., agl) * .030);
        vec3 warpS = textureLod(shapeNoise, parcelTurn * uvw1 * .54 + vec3(.17, .41, .29), .6).rgb;
        vec3 warpS2 = textureLod(shapeNoise, parcelTurn2 * uvw1 * 1.18 + .35 * (warpS - .48), .5).rgb;
        float streakS = textureLod(detailNoise, uvw1 + .46 * (warpS - .5) + .24 * (warpS2 - .5), .35).r;
        float ribbon = smoothstep(.34, .76, streakS + .30 * (warpS.g - .48) + .20 * (warpS2.r - .48));
        float lowHug = exp(-max(0., agl) / (9. + 14. * warpS.r)) * smoothstep(-2., 1.8, agl);
        float crestLift = smoothstep(700., 1800., g.x) * .70 + .30;
        float distFade = smoothstep(8., 44., d) * (1. - smoothstep(1600., 3600., d));
        ridgeAir += extremeWeather.y * distFade * lowHug * crestLift * (.0014 + .022 * ribbon * ribbon * ribbon);
      }
      if ((agl > 220. || agl < -16.) && ridgeAir<=0.) continue;
      float h = max(0., agl);
      float nearMix = 1. - smoothstep(90., 180., d);
      vec3 parcel = (noiseOrigin + q) / 192.;
      if (band == 0) parcel -= canopyFlow(up) * (.070 * passingGust(q));
      float wisp = textureLod(shapeNoise, parcel, .8).r;
      float pool = exp(-h / 28.) * (.45 + 1.12 * smoothstep(.30, .66, wisp));
      float density = immersed * nearMix * g.y * pool * .0042 * (.47 + .53 * exp(-h / 22.));
      float veil = (.00018 * g.y + .00051 * g.z) * exp(-h / 41.) *
                   (.56 + .88 * wisp) * (1.32 - .45 * day * max(0., mu));
      if (woodlandAir > 0.001) {
        // Strictly ZERO fog in foreground (d < wlStartM) so blacks stay deep & crisp!
        float depthGate = smoothstep(wlStartM, wlStartM + mix(2.8, 28.0, wlCanopy), d);
        float valleyPool = exp(-h / mix(22., 11.5, wlCanopy)) *
                           (.54 + .88 * smoothstep(.22, .72, wisp));
        // Gate warm beam aerosol strictly by shadow-edge contrast in canopy view so open sunlit
        // right slopes & peaks stay crystal-clear (ZERO uniform amber haze!), while tree-carved
        // cathedral shafts slice sharply through cool pale silver-blue valley mist!
        float wlShaftGate = mix(.78 + .65 * wlEdgeShade, .025 + 2.15 * wlEdgeShade, wlCanopy);
        float wlDensity = depthGate * nearMix * valleyPool * mix(.0200, .0036, wlCanopy) * wlShaftGate;
        float wlVeil = depthGate * exp(-h / mix(24., 15.0, wlCanopy)) * (.54 + .82 * wisp) *
                       mix(.0030, .00145, wlCanopy);
        density = mix(density, wlDensity, woodlandAir);
        veil = mix(veil, wlVeil, woodlandAir);
      }
      if(monsoon>0.) {
        vec3 land=(eyeKm*1000.+q)*.00074;
        vec2 mistCell=textureLod(shapeNoise,land,.9).gb;
        float broad=mistCell.x, breakup=mistCell.y;
        float lift=2.+14.*broad;
        float ribbon=exp(-abs(h-lift)/4.8)+.55*exp(-abs(h-lift-18.*breakup)/4.2)+
                     .42*exp(-abs(h-30.-14.*broad)/6.0);
        float strata=ribbon*pow(smoothstep(.34,.76,.58*broad+.42*breakup),1.35);
        // Keep open turquoise lagoon water crystal-clear; concentrate mist ribbons
        // over forested canopy hollows (g.x > 1.8) and terraced coastal slopes (g.x > 18.).
        float overLand=smoothstep(.4,4.5,g.x);
        float hillSlope=smoothstep(14.,55.,g.x);
        if(band==1) {
          float ridgeRibbon=hillSlope*exp(-abs(h-(10.+24.*broad))/9.5)*
                            pow(smoothstep(.38,.78,.52*broad+.48*breakup),1.4);
          float canopyMistBand=overLand*(.00058*g.z*strata+.00105*ridgeRibbon);
          veil=mix(veil,.06*veil*overLand+canopyMistBand,monsoon);
        } else {
          // Floor views: keep 0..6m foreground crisp & dark-contrasted, then sculpt localized
          // sunlit shafts without uniform green fog wash over midground trees.
          float floorClear=smoothstep(5.5,16.5,d);
          float floorMode=1.-monsoonCanopy;
          density=mix(density,density*floorClear*(.78+.48*smoothstep(.35,.72,wisp)),monsoon*floorMode);
          veil=mix(veil,veil*floorClear*.42,monsoon*floorMode);
          // Elevated canopy overlooks: wispy silver-white mist threading lower forest valleys,
          // zero flat green fog blanket across foreground crowns or lagoon water!
          float canopyView=monsoonCanopy*smoothstep(38.,120.,d)*overLand;
          float valleyWisp=exp(-h/15.)*pow(smoothstep(.34,.76,wisp),1.35);
          veil=mix(veil,veil*.24*overLand+canopyView*(.00105*max(g.y,g.z)*strata+.00125*valleyWisp),
                   monsoon*monsoonCanopy);
        }
      }
      // Integrate the portion of this step inside the six-metre vapor layer.
      float dh=max(.15,abs(slope)*width);
      float overlap=max(0.,min(6.,agl+.5*dh)-max(0.,agl-.5*dh))/dh;
      float vapor=max(0.,-g.w)*overlap*smoothstep(.25,.74,wisp)*.0024*(1.-.86*monsoon*monsoonCanopy);
      float brackAir=up.y>.99 ? 1.-smoothstep(2200.,4200.,length(up.xz*(600000./max(up.y,.001))-vec2(3600.,-1300.))) : 0.;
      if (brackAir > .01) {
        // Gorge chart metres: x across the river, z upstream from the estuary bank.
        vec3 site = eyeKm * 1000. + q;
        vec2 patchXZ = site.xz * (WORLD_RADIUS_M / site.y) - vec2(3600., -1300.);
        vec2 gorge = vec2(dot(patchXZ, vec2(-.4085, -.9128)), dot(patchXZ, vec2(-.9128, .4085)));
        // Keep the open reach between the walls crisp and clear; a soft low vapour
        // skin hugs the far water while the full-res waterfall plumes sit in weatherResolve
        // so zero low-res mist-buffer stepping appears along the basalt gorge walls.
        float nearClear = smoothstep(75., 185., d);
        float upstream = smoothstep(580., 1180., gorge.y);
        float skin = smoothstep(260., 540., gorge.y) * exp(-h / (3.2 + 4. * wisp)) * (.04 + .96 * smoothstep(.34, .72, wisp));
        float bank = upstream * exp(-h / (18. + 22. * wisp)) * (.40 + .85 * smoothstep(.24, .70, wisp));
        veil = mix(veil, veil * (.18 + .24 * nearClear * upstream) + .00048 * bank, brackAir);
        vapor = mix(vapor, vapor * nearClear * .35 + (.00085 * skin + .00045 * bank) * smoothstep(0., 3.5, h + 1.5), brackAir);
      }
      // Cold high-altitude alpine air (rift gorges & glacial cirques) is crisp
      // and clear — suppress warm lowland jungle/watershed smog while preserving
      // high-altitude blowing summit spindrift (ridgeAir) and distant aerial depth.
      // The Brackwater gorge shares the cirque province: its valley mist plume
      // above is local weather and keeps its full extinction.
      float crispAlpine = 1. - .92 * alpineAir.x * (1. - brackAir);
      float ext = (density + veil + vapor) * humidityFade * crispAlpine * smoothstep(-16., 0., agl) *
                  (1. - smoothstep(2900., 4100., d));
      ext+=ridgeAir;
      if (ext < .000008) continue;
      ForestLight stand=forestSample(q,-ray);
      float volumeShare = sunShare;
      float lit = band != 0 || direct <= .001 ? 0. : sunTap >= 0. ? sunTap : mistSun(q, volumeShare);
      // Sharpen the shafts the maps resolve, capped at full sun as before
      // C3, then pass the far-map and uncovered share through the canopy.
      lit = min(lit * (.77 + .48 * lit), 1.) * mix(1., stand.sunT, volumeShare);
      float litSharp = mix(lit, pow(lit, 1.24), monsoon * (1. - monsoonCanopy));
      litSharp = mix(litSharp, pow(litSharp, mix(1.42, 1.28, wlCanopy)), woodlandAir);
      vec3 source = sky*stand.skyT + stand.bounce + beam * (density / max(.000001, density + veil)) *
                    litSharp;
      // Warm sunlit silver-gold sheen on stratified monsoon hillside & valley mist ribbons.
      if (monsoon > 0. && monsoonCanopy > .05) {
        float ribbonSun = smoothstep(.18, .78, stand.skyT) * direct * (.22 + .38 * phase);
        source += vec3(.22, .20, .16) * monsoon * monsoonCanopy * ribbonSun * (veil / max(.000001, density + veil));
      }
      if (nightWeight > 0.) {
        // Crisp silver-blue moonlight shafts streaming through dark misty nocturnal jungle canopy.
        float moonElev = dot(moonDirection, up);
        float moonAbove = smoothstep(-.02, .06, moonElev);
        float moonScale = nightWeight * moonAbove *
                          min(.22, pow(max(moonIrradiance, 0.) / 5.5e-6, .58) * .085);
        float moonPhase = min(7., hg(dot(ray, moonDirection), .76));
        float shaftRatio = density / max(.000001, density + veil);
        float canopyGap = pow(smoothstep(.16, .88, stand.skyT), 1.8);
        vec3 moonShaft = vec3(.52, .74, 1.12) * moonScale * (.22 + 1.65 * moonPhase) *
                         shaftRatio * (.08 + .92 * canopyGap);
        vec3 nightMistFill = vec3(.0009, .0019, .0042) * nightWeight * (.25 + .75 * stand.skyT);
        source += moonShaft + nightMistFill;
      }
      vec3 veilTint = mix(vec3(.14, .20, .19), vec3(.25, .33, .44), woodlandAir);
      source += day * veilTint * (veil / max(.000001, density + veil));
      source=mix(source,day*vec3(.35,.46,.48)+beam*.12,
                 vapor/max(.000001,density+veil+vapor));
      source=mix(source,vec3(.76,.84,.92)*day+vec3(1.08,1.06,1.02)*direct*(.48+.52*phase),
                 ridgeAir/max(ext,1.e-8));
      float opacity = 1. - exp(-width * ext), w = T * opacity;
      L += w * source;
      T *= 1. - opacity;
      weight += w;
      moment += w * d * .001;
    }
  }
  if (shaftLit > 0.) {
    L += shaftGlow(sunbeamTint, sunbeamLobe, direct, phase, shaftLit);
    float veil = 1. - exp(-shaftLit);
    weight += veil;
    moment += veil * shaftReach / shaftLit * .001;
  }
}
)GLSL";

inline std::string weatherVolumeSource(bool humid) {
  return std::string("#version 460 core\n") + airCommon + froxelGrid + cloudSpace +
         weatherFields + weatherDepth +
         "uniform vec4 extremeWeather;\nuniform vec4 extremeFocusKm;\nuniform vec4 extremeStrikeKm;\nuniform float volumetricStepScale;\n" +
         (humid ? "#define CANOPY\n" + mistMarch : "") + R"GLSL(
in vec2 uv;
layout(location = 0) out vec4 scattering;
layout(location = 1) out vec4 moments;
layout(binding = 13) uniform sampler2D jitterTile;
uniform float noisePhase, exposureToRain, footprint;
uniform vec2 sampleOffset;
uniform vec4 dustHead, flash;
uniform float sunOcclusion;
uniform vec3 dustWind, flashCenter[4];
uniform float rollTime;
)GLSL" + dustFieldGLSL + R"GLSL(
struct Column {
  float cover, storm, rain, base, thick;
};
Column column(vec3 n) {
  vec4 v = textureLod(weatherMap, mapUV(n), 0.);
  // Arid desert erg interiors stay dry and cloud-clear so crisp turquoise skies
  // and haboob sandstorm walls never get obscured by synoptic cumulus decks.
  if (hasClimate != 0) {
    float aridClear = smoothstep(.46, .74, climate(n).b);
    v.rgb *= 1. - aridClear;
  }
  // The active haboob entrains a bone-dry boundary layer across its entire bow.
  if (dustHead.w > .01 && dot(n, dustHead.xyz) > .94) {
    vec2 offset = R * vec2(dot(n, dustWind) / 115., dot(n, cross(dustHead.xyz, dustWind)) / 135.);
    v.rgb *= 1. - dustHead.w * exp(-dot(offset, offset));
  }
  if (extremeWeather.y > .0001) {
    float I = extremeWeather.y;
    float eyeAltRef = max(0., (length(eyeKm) - R) / max(.1, WORLD_HEIGHT_RATIO));
    if (extremeWeather.x < 1.5) {
      // Supercell thunderstorm: brooding sculpted cumulonimbus anvil ceiling
      // kept cleanly above the observer so dramatic cloud bellies & rain shafts frame the bolt.
      v.r = mix(v.r, max(v.r, .86), I);
      v.g = mix(v.g, max(v.g, .96), I);
      v.b = max(v.b, .88 * I);
      float stormBase = max(1.18, eyeAltRef + .32);
      v.a = mix(v.a, clamp(v.a, stormBase, max(stormBase + .35, 1.48)), .72 * I);
    } else if (extremeWeather.x < 2.5) {
      // Alpine blizzard: brooding cold slate-blue/silver overcast ceiling held
      // above the alpine valleys & eye so dark basalt peaks carve bold silhouettes.
      v.r = mix(v.r, max(v.r, .88), I);
      v.g = mix(v.g, max(v.g, .54), I);
      float blizBase = max(2.25, eyeAltRef + .58);
      v.a = mix(v.a, max(v.a, blizBase), .85 * I);
    }
  }
  // High-altitude Rift Highlands stay crisp and bright outside active storms:
  // loft fair-weather cloud ceilings cleanly above jagged peaks so dramatic
  // alpine cloud streamers frame the summits without burying cliffs in fog.
  float riftSky = smoothstep(.90, .97, dot(n, normalize(vec3(.18, .70, -.69))));
  if (riftSky > .01 && extremeWeather.y < .01 && v.g < .42) {
    float lift = riftSky * (1. - smoothstep(.18, .42, v.g));
    v.a = mix(v.a, max(v.a, 2.75), lift);
    v.r = mix(v.r, min(v.r, .56), lift * .72);
    v.g *= 1. - .65 * lift;
  }
  return Column(v.r, v.g, v.b, v.a * WORLD_HEIGHT_RATIO, (1.2 + 2.45 * v.r + 3.7 * v.g) * WORLD_HEIGHT_RATIO);
}
float towerHeight(vec4 broad, vec4 bulk, float storm) {
  float tower = .56 * broad.r + .32 * bulk.r + .12 * bulk.g;
  return .30 + .70 * smoothstep(.27, .72, tower + .08 * storm);
}
float density(vec3 q, float h, Column c, float lod, bool detail) {
  float y = (h - c.base) / c.thick;
  if (y < -.60 || y > 1.60 || c.cover < .06)
    return 0.;
  vec4 broad, bulk;
  cloudShape(q, lod, broad, bulk);
  // Scud and lifted pockets break the normally flat condensation level.
  float scud = bulk.g * .55 + bulk.b * .30 + bulk.a * .15;
  float fragments =
      detail ? textureLod(shapeNoise,
                          transpose(parcelTurn) * q * .09371 + .22 * (bulk.gba - .48) +
                              .08 * (broad.gba - .48),
                          lod + .35)
                   .g
             : scud;
  y += (scud - .48) * (.49 + .30 * c.storm) + (fragments - .45) * (.14 + .18 * c.storm);
  if (y < 0. || y > 1.)
    return 0.;
  float height = towerHeight(broad, bulk, c.storm);
  float profile = smoothstep(0., .16, y) * (1. - smoothstep(height * .66, height, y));
  float body = .44 * broad.r + .35 * bulk.r + .21 * bulk.g + .14 * (fragments - .45) -
               (.802 - .585 * c.cover);
  float erosion = 0.;
  if (detail && lod < 2.3 && body > 0.) {
    // Two mutually rotated lattices, blended at equal mean. Rescale the blend so
    // erosion keeps the carving depth of a single octave and sculpts crisp billows.
    vec3 w = textureLod(detailNoise, parcelTurn * q * .2183 + (bulk.gba - .48) * .28, lod).rgb;
    vec3 folds =
        textureLod(detailNoise, parcelTurn2 * q * .3617 + .25 * (broad.gba - .48) + .16 * w, lod)
            .gbr;
    w = .48 + (mix(w, folds, .40) - .48) * 1.42;
    float edgeMask = smoothstep(.0, .12, body) * (.76 + .48 * smoothstep(.22, .85, y));
    erosion = (.51 - dot(w, vec3(.62, .28, .10))) * .96 * edgeMask * (1. - smoothstep(.45, 2.3, lod));
  }
  float anvil =
      .30 * c.storm * smoothBand(y, .79, .13) * smoothstep(.35, .64, .65 * broad.r + .35 * bulk.g);
  return max(0., (body - .24 * (1. - profile) - erosion) * 4.8) * profile + anvil;
}
// At orbital footprints the filtered crest has a resolvable slope even when
// individual droplets occupy less than one pixel. Measure it along the local
// solar azimuth; that directional derivative is the normal component we need.
float crestLight(vec3 p, vec3 n, vec3 q, Column c, float lod) {
  float mu = dot(n, sun);
  vec3 lateral = sun - mu * n;
  float reach = 2.8;
  vec3 along = coordinates(p + lateral * reach, length(p) - R) - q;
  vec4 b0,v0,b1,v1;
  cloudShape(q-along,lod,b0,v0);
  cloudShape(q+along,lod,b1,v1);
  float relief = c.thick * (towerHeight(b1, v1, c.storm) - towerHeight(b0, v0, c.storm));
  return smoothstep(-.10, .83, mu - relief / (2. * reach));
}
float lightDepth(vec3 p, vec3 q, Column c, float lod) {
  // Rotate the solar path with the parcel. The extended final intervals reach
  // the top of a deep eyewall while shorter intervals resolve its silver edge.
  vec3 solar = coordinates(p + sun, length(p + sun) - R) - q;
  float tau = 0., dist = 0.;
  for (int i = 0; i < 6; i++) {
    float stepKm = .24 + dist * .79;
    float mid = dist + stepKm * .5;
    tau += density(q + solar * mid, length(p + sun * mid) - R, c, lod + .4, false) * stepKm;
    dist += stepKm;
  }
  return tau * (2.55 + 2.2 * c.storm);
}
float lightning(vec3 n) {
  float result = 0.;
  for (int i = 0; i < 4; i++) {
    vec3 delta = (n - flashCenter[i]) * R;
    result += flash[i] * exp(-dot(delta, delta) * .023);
  }
  return result;
}
float cloudShadow(vec3 p, float jitter) {
  float mu = dot(normalize(p), sun);
  if (mu < .005 || length(p) > R + 7. * WORLD_HEIGHT_RATIO)
    return 1.;
  Column c = column(normalize(p));
  float r = length(p), floorH = max(r - R, c.base), depth = c.base + c.thick - floorH;
  if (depth <= 0.)
    return 1.;
  // Soften penumbra at grazing solar elevation to match finite solar disc and
  // forward multiple scattering without grid aliasing.
  float shadowLod = mix(1.05, 1.75, 1. - smoothstep(.10, .65, mu));
  float tau = 0.;
  for (int i = 0; i < 4; i++) {
    float h = floorH + depth * (float(i) + .35 + .30 * jitter) * .25;
    // Exact curved-shell intersection, stable at a grazing sun angle.
    float dh = R + h - r, b = r * mu, cut = dh * (2. * r + dh);
    vec3 q = p + sun * (cut / (sqrt(b * b + cut) + b));
    tau += density(coordinates(q, h), h, column(normalize(q)), shadowLod, false);
  }
  // The diffuse sky still illuminates the receiver inside the projected umbra.
  return .24 + .76 * exp(-.66 * depth * tau / max(.16, mu));
}
void main() {
  vec2 st = uv + sampleOffset;
  vec3 ray = cameraRay(st);
  float t = depthKm(textureLod(sceneDepth, st, 0.).r, ray);
  vec2 deck = sphere(eyeKm, ray, R + 12. * WORLD_HEIGHT_RATIO), land = sphere(eyeKm, ray, R - .9);
  float start = max(0., deck.x), end = min(t, deck.y);
  if (land.x > 0.)
    end = min(end, land.x);
  float jitter = fract(texelFetch(jitterTile, ivec2(gl_FragCoord.xy) & 63, 0).r + noisePhase);
  vec3 L = vec3(0);
  float T = 1., weight = 0., weightedDistance = 0.;
#ifdef CANOPY
  canopyMist(ray, t * 1000., jitter, L, T, weight, weightedDistance);
#endif
  float orbit = smoothstep(25., 800., length(eyeKm) - R);
  bool dusty = dustHead.w > .02 && dot(normalize(eyeKm), dustHead.xyz) > .98 && orbit < .01;
  float angle = dot(ray, sun);
  // Dual-lobe Henyey-Greenstein with crisp silver-lining rim around the sun
  // plus broader secondary scattering lobe for multi-scattering depth.
  float hgFwd = min(14., hg(angle, .84));
  float hgRim = min(24., hg(angle, .92));
  float hgBack = hg(angle, -.32);
  float phasePrimary = .64 * hgFwd + .20 * hgRim + .16 * hgBack;
  float phaseMulti = .72 * hg(angle, .42) + .28 * hg(angle, -.14);
  // Step limits apply to the occupied shell, independent of vacuum distance.
  float qScale = clamp(volumetricStepScale, 0.25, 1.0);
  float steps = max(8., clamp(14. + (end - start) / mix(.22, .87, orbit), 16., dusty ? 104. : 84.) * qScale);
  int count = int(ceil(steps));
  for (int i = 0; i < count && end > start && T > .008; i++) {
    float u0 = float(i) / steps, u1 = min(1., float(i + 1) / steps);
    float bend = orbit > .1 ? 0. : .75;
    float ds = (end - start) * (u1 - u0) * (1. + bend * (u1 + u0 - 1.));
    float dist = start + mix(u0, u0 * u0, bend) * (end - start) + jitter * ds;
    vec3 p = eyeKm + ray * dist;
    float r = length(p), h = r - R;
    vec3 n = p / r;
    Column c = column(n);
    if (dusty)
      c.cover *= .02;
    float yApprox = (h - c.base) / c.thick;
    bool inCloud = (yApprox >= -.62 && yApprox <= 1.62 && c.cover >= .06);
    bool inRain = (c.rain > .035 && h < c.base + 1.5);
    float referenceHeight = h / WORLD_HEIGHT_RATIO;
    bool inCirrus = (referenceHeight > 7.4 && referenceHeight < 11.2);
    vec3 q = (inCloud || inRain || inCirrus) ? coordinates(p, h) : p;
    float grazing = mix(1., max(.20, abs(dot(n, ray))), orbit);
    float lod = max(2.25 * orbit, log2(max(1., dist * footprint * 128. * .031 / grazing)));
    float d = inCloud ? density(q, h, c, lod, true) : 0.;
    // High-altitude wispy cirrus veil sheared along the zonal jet stream.
    float iceVeil = 0.;
    if (inCirrus) {
      vec3 parcel = turn(n, flow);
      float pressure = field(parcelTurn * parcel * .72 + vec3(.13, .56, .81));
      float phi = .92 * parcel.z + .38 * (pressure - .5);
      parcel = turn(parcel, vec2(cos(phi), sin(phi)));
      vec3 filament = vec3(parcel.xy * 1.55, parcel.z * 3.6 + .19 * pressure);
      float macroW = textureLod(shapeNoise, filament, lod).r;
      float streak = 0.;
      if (orbit < .99) {
        vec3 jetDir = normalize(vec3(-n.y, n.x, .0001));
        vec3 qCirrus = q - jetDir * (.68 * dot(q, jetDir));
        vec3 cWarp =
            textureLod(shapeNoise, parcelTurn2 * qCirrus * .0067 + vec3(.29, .71, .17), lod + .5)
                .gba -
            .48;
        float wispA = textureLod(shapeNoise, parcelTurn * qCirrus * .0213 + .38 * cWarp, lod).r;
        float wispB =
            textureLod(shapeNoise,
                       transpose(parcelTurn2) * qCirrus * .0547 + .24 * cWarp.yzx + .16 * wispA,
                       lod + .2)
                .g;
        streak = smoothstep(.40, .75, wispA) * smoothstep(.30, .70, wispB) *
                 (.45 + .55 * smoothstep(.26, .66, macroW));
      }
      if (orbit > .01) {
        float macroStrand =
            textureLod(shapeNoise,
                       parcelTurn * filament * 1.917 + vec3(.24 * macroW, .18 * pressure, .11 * macroW),
                       lod)
                .g;
        float macroWisp = smoothstep(.38, .68, macroW) * smoothstep(.26, .64, macroStrand);
        streak = mix(streak, macroWisp, orbit);
      }
      iceVeil = .140 * smoothBand(referenceHeight, 9.2, .85) * streak *
                (.36 + .95 * c.storm + .32 * c.cover);
      if (hasClimate != 0)
        iceVeil *= 1. - .92 * smoothstep(.46, .74, climate(n).b);
      if (dusty)
        iceVeil *= .05;
    }
    // Wind carries falling water sideways below the condensation level.
    float rainVol = 0., fallLight = 0.;
    if (inRain) {
      vec3 anchor = storms[0].xyz;
      for (int j = 1; j < 4; j++)
        if (dot(storms[j].xyz, n) > dot(anchor, n))
          anchor = storms[j].xyz;
      vec3 wind = normalize(vec3(-anchor.y, anchor.x, 0)), side = cross(anchor, wind);
      // Project onto the storm's tangent plane. The same descending filament
      // crosses many altitudes; wind displaces its foot downwind of its source.
      vec3 offset = p - R * anchor + wind * (1.15 * h);
      vec2 xy = vec2(dot(offset, wind), dot(offset, side));
      vec3 lanes = vec3(xy * vec2(.028, .064), .014 * h);
      lanes.xy+=.38*(textureLod(shapeNoise,parcelTurn*q*.00479,1.).gb-.5);
      float curtain = textureLod(shapeNoise, lanes, 0.).r;
      float threads = textureLod(detailNoise, lanes * vec3(1.8, 2.7, 1.) + curtain * .13, .4).r;
      float fiber = textureLod(detailNoise, vec3(.021 * xy.x, .36 * xy.y + .22 * threads, .024 * h), .3).g;
      float core = smoothstep(.49, .74, curtain + .37 * (threads - .45) + .18 * (fiber - .45));
      fallLight = smoothstep(.34, .70, curtain - .48 * (threads - .45)) * (.5 + .5 * fiber);
      float ground = hasClimate != 0 ? max(0., climate(n).x * .001) : 0.;
      float agl = max(0., h - ground);
      // Sparser tails evaporate before touchdown; heavy cores raise a low spray veil.
      float tail = smoothstep(.04, .70, agl + .70 * core);
      if (extremeWeather.y > .0001 && extremeWeather.x < 1.5) {
        // Supercell aperiodic wind-slanted rain curtains: dual-rotated domain-warped
        // downpour shafts (zero periodic bands) hanging darkly beneath the anvil.
        vec3 stormShear = q + wind * (1.65 * h) - vec3(0., 0., extremeWeather.w * .018);
        vec3 rWarp = textureLod(shapeNoise, parcelTurn * stormShear * .0137 + vec3(.23, .61, .37), .6).rgb - .48;
        float shaftA = textureLod(shapeNoise, parcelTurn2 * vec3(stormShear.xy * .034, h * .018) + .36 * rWarp, .3).r;
        float shaftB = textureLod(detailNoise, parcelTurn * vec3(stormShear.xy * .095, h * .026) + .28 * rWarp, .3).g;
        float aperiodicShaft = smoothstep(.32, .76, .58 * shaftA + .42 * shaftB + .18 * rWarp.b);
        core = mix(core, max(core * .65, aperiodicShaft), .72 * extremeWeather.y);
        fallLight = mix(fallLight, smoothstep(.24, .72, shaftB - .25 * rWarp.r) * (.45 + .55 * shaftA), .65 * extremeWeather.y);
      }
      rainVol = c.rain * exposureToRain *
                ((.012 + 2.85 * core * core * tail * (.66 + .72 * fiber)) * (1. - smoothstep(c.base + .15, c.base + 1.5, h))
                 + (.075 + .23 * core) * exp(-agl / .18));
    }
    float grit = dustDensity(p, h);
    if (extremeWeather.y > .0001 && extremeWeather.x > 2.5)
      grit *= 1. + .35 * extremeWeather.y;
    float ice = 1.72 * d + iceVeil, water = .16 * rainVol, ext = ice + water + grit;
    if (ext < .0003)
      continue;
    float mu = dot(n, sun), high = clamp((h - c.base) / c.thick, 0., 1.);
    vec3 incident = (1.-sunOcclusion)*star;
    vec3 direct = incident * sunPass(r, mu), ambient = incident * multiLight(r, mu);
    vec3 source = vec3(0);
    if (ice > 0. || water > 0.) {
      float tau = d > .006 ? lightDepth(p, q, c, lod) : 0.;
      // Downward sky irradiance is attenuated by the column above this
      // droplet. Holes and tower flanks intercept much more skylight.
      float skyVisibility = 1.;
      if (d > .006) {
        float lift = max(.65, c.base + .72 - h);
        float lid = density(q + n * lift, h + lift, c, lod + .35, false) +
                    density(q + n * (lift + 1.30), h + lift + 1.30, c, lod + .6, false);
        skyVisibility = exp(-2.7 * lid);
      }
      // Beer-powder effect carves crisp bright sunlit billows while yielding
      // to forward silver-lining when looking toward the sun.
      float powder = 1. - exp(-2.15 * tau);
      float backlit = smoothstep(.15, .82, angle);
      float powderTerm = mix(.48 + .64 * powder, 1., backlit);
      float topCrest = .80 + .36 * smoothstep(.22, .85, high);
      float beam = exp(-tau);
      float oct2 = exp(-.34 * tau);
      float oct3 = exp(-.11 * tau);
      float directScatter = beam * (.42 + .27 * phasePrimary) * powderTerm * topCrest +
                            oct2 * (.28 + .10 * phaseMulti) * (.72 + .28 * high) +
                            oct3 * .14 * (.55 + .45 * high);
      float lowSun = smoothstep(.28, .02, mu) * smoothstep(-.07, .015, mu);
      vec3 sunsetTint = mix(vec3(1.), vec3(1.34, .86, .56), lowSun * (1. - .30 * high));
      vec3 skylight = mix(vec3(.24, .40, .64), vec3(1.), max(high * .85, skyVisibility));
      float cirrusShare = iceVeil / max(ice, 1e-5);
      vec3 cirrusScatter = direct * sunsetTint * (.56 + .32 * min(12., hg(angle, .78))) +
                           ambient * mix(vec3(.52, .66, .88), vec3(1.), .55);
      vec3 cloudScatter = direct * sunsetTint * directScatter +
                          ambient * skylight * (.22 + .78 * skyVisibility);
      // Realistic dark rain-laden bases and deep storm anvils, lifted gently
      // by grazing golden-hour under-lighting near sunrise/sunset.
      float rainLoad =
          clamp(c.storm * .85 + c.rain * 1.10 + smoothstep(.52, .94, c.cover) * .25, 0., 1.);
      float baseDepth = (1. - smoothstep(.06, .58, high)) * (1. - .52 * skyVisibility);
      float rainDark = rainLoad * baseDepth * (1. - .30 * beam) * (1. - .35 * lowSun);
      cloudScatter *= mix(vec3(1.), vec3(.14, .21, .31), clamp(rainDark * .82, 0., .82));
      float mantle = smoothstep(.08, .80, c.storm) * (1. - smoothstep(.20, .72, high));
      cloudScatter *= mix(vec3(1.), vec3(.06, .12, .20), mantle * (1. - .28 * beam) *
                          (1. - .17 * skyVisibility));
      vec3 scatter = mix(cloudScatter, cirrusScatter, cirrusShare);
      if (nightWeight > 0.) {
        // Dark indigo nocturnal clouds with delicate silver-lined moonlit rims.
        float moonMu = dot(n, moonDirection);
        float moonAbove = smoothstep(-.02, .08, moonMu);
        float moonGain = nightWeight * moonAbove *
                         min(.055, pow(max(moonIrradiance, 0.) / 5.5e-6, .58) * .022);
        float moonPhase = .75 * hg(dot(ray, moonDirection), .68) + .25 * hg(dot(ray, moonDirection), -.25);
        vec3 moonRim = vec3(.48, .66, 1.08) * moonGain *
                       (exp(-.85 * tau) * (.22 + .38 * moonPhase) + .10 * skyVisibility);
        scatter += moonRim + vec3(.00045, .00080, .00175) * nightWeight * (.20 + .80 * skyVisibility);
      }
      if (orbit > 0. && d > .006) {
        float facing = crestLight(p, n, q, c, lod);
        float sunlit = facing * (.20 + .80 * exp(-.83 * tau));
        vec3 topLight = direct * (.045 + .86 * sunlit) +
                        ambient * mix(vec3(.20, .38, .62), vec3(.96), sunlit);
        scatter = mix(scatter, topLight, orbit * smoothstep(.015, .24, mu));
      }
      float bolt = lightning(n) * smoothBand(high, .36, .28) * (.18 + .32 * skyVisibility);
      vec3 stormRainGlow = vec3(0.);
      if (extremeWeather.y > .0001) {
        if (extremeWeather.x < 1.5) {
          // Brooding dark charcoal-navy supercell cumulonimbus deck with sculpted
          // mammatus/shelf-cloud underside folds so internal sheet-lightning pops sharply.
          float cloudFold = textureLod(shapeNoise, parcelTurn * q * .095 + vec3(.31, .17, .53), lod + .15).g;
          float shelfRib = textureLod(detailNoise, parcelTurn2 * q * .21 + .26 * cloudFold, lod + .15).r;
          float darkLobe = smoothstep(.24, .76, .56 * cloudFold + .44 * shelfRib);
          float stormContrast = (.18 + .82 * exp(-1.35 * tau) + .34 * high) * (.44 + .78 * darkLobe);
          scatter *= mix(vec3(1.), vec3(.075, .105, .165) * stormContrast, extremeWeather.y * .94);
          if (extremeWeather.z > .001 || extremeFocusKm.w > .001) {
            vec3 midBolt = mix(extremeFocusKm.xyz, extremeStrikeKm.xyz, .30);
            float dRoot = length(p - extremeFocusKm.xyz);
            float dMid = length(p - midBolt);
            float underside = 1. - smoothstep(.02, .66, high);
            // High-contrast volumetric internal scattering: thick foreground cloud
            // billows silhouette deep charcoal while inner cloud crevices & cavities
            // ignite incandescently warm-white at the core and electric violet-blue outward.
            float creviceBreak = smoothstep(.30, .74, .54 * cloudFold + .46 * (1. - shelfRib));
            float darkSilhouette = smoothstep(.18, .68, 1. - darkLobe * .55);
            float cavityCarve = smoothstep(.015, .32, d) * (.12 + .88 * exp(-d * 2.25)) *
                                (.14 + .86 * skyVisibility) * (.14 + 1.18 * creviceBreak * darkSilhouette);
            float corePocket = exp(-dRoot * dRoot * 3.80) * (.28 + .72 * underside) * (.26 + .74 * creviceBreak);
            float innerSpread = exp(-dRoot * 1.45) * (.22 + .78 * underside) * cavityCarve;
            float columnScatter = exp(-dMid * 1.55) * (.18 + .82 * underside) * cavityCarve;
            float icPocket = extremeFocusKm.w * exp(-dRoot * .85) * (.24 + .76 * underside) * cavityCarve;
            vec3 warmCore = vec3(3.8, 3.9, 4.5) * corePocket * extremeWeather.z;
            vec3 elecBlue = vec3(.44, .64, 1.82) * (innerSpread * 2.35 * extremeWeather.z +
                                                     columnScatter * .88 * extremeWeather.z +
                                                     icPocket * 1.55);
            source += ice * (warmCore + elecBlue);
            stormRainGlow = (vec3(1.12, 1.30, 2.28) * exp(-dMid * 1.35) +
                             vec3(.38, .52, 1.12) * exp(-dRoot * .92)) *
                            (extremeWeather.z * .78 + extremeFocusKm.w * .32);
          }
        } else if (extremeWeather.x < 2.5) {
          // Sculptural cold slate-blue/silver alpine overcast clouds (keep dark
          // underside contrast rather than flat uniform grey).
          float lumaC = dot(scatter, vec3(.28, .56, .16));
          vec3 coldOvercast = vec3(lumaC) * mix(vec3(.50, .62, .78), vec3(.88, .95, 1.04),
                                                clamp(high * .7 + skyVisibility * .4, 0., 1.));
          scatter = mix(scatter, coldOvercast, .72 * extremeWeather.y);
        }
      }
      vec3 rainLight = ambient * vec3(.14, .24, .34) + direct *
                       (.018 + .28 * fallLight * (.20 + .80 * skyVisibility)) *
                       (.72 + .28 * hg(angle, .52));
      if (extremeWeather.y > .0001 && extremeWeather.x < 1.5)
        rainLight = rainLight * mix(1., .32, extremeWeather.y) + stormRainGlow;
      source += ice * (scatter + bolt * vec3(.48, .62, .92)) +
                water * (rainLight + bolt * vec3(.038, .049, .063));
    }
    if (grit > .0001) {
      bool exSand = (extremeWeather.y > .0001 && extremeWeather.x > 2.5);
      float shadow = 0.;
      if (grit > .022) {
        int sSteps = exSand ? 7 : 5;
        for (int j = 1; j <= sSteps; j++) {
          float sDist = (exSand ? .36 : .45) * float(j) * (1. + .22 * float(j));
          vec3 toward = p + sun * sDist;
          shadow += dustDensity(toward, length(toward) - R) * (exSand ? .48 : .56);
        }
        shadow *= smoothstep(.022, .13, grit);
      }
      // Natural desert dust wall: dramatic sculptural convective contrast, deep
      // burnt-umber shadow folds between luminous sunlit boiling golden-amber
      // cauliflower lobes all the way down to the advancing lower dust front.
      // Extreme-weather haboob: deeper optical extinction and a taller crest ramp
      // for the brooding cinema palette below.
      float edge = exp(-(exSand ? 1.65 : 1.32) * shadow);
      float ground = hasClimate != 0 ? max(0., climate(n).x * .001) : .24;
      float aglH = max(0., h - ground);
      float crest = smoothstep(exSand ? .32 : .18, exSand ? 2.65 : 2.15, aglH);
      vec3 dCoord = exSand
          ? (parcelTurn * vec3(.115 * dot(p, dustWind), .085 * dot(p, cross(dustHead.xyz, dustWind)), .145 * h))
          : vec3(.183 * dot(p, dustWind), .11 * dot(p, cross(dustHead.xyz, dustWind)), .22 * h);
      float curl = textureLod(detailNoise, dCoord + sin(rollTime) * .014, 0.).r;
      // Vertical turbulent convective dust-lobe streaks sculpt the lower wall.
      vec3 cCoord = exSand
          ? (parcelTurn2 * vec3(.075 * dot(p, dustWind), .145 * dot(p, cross(dustHead.xyz, dustWind)), .042 * h))
          : vec3(.078 * dot(p, dustWind), .148 * dot(p, cross(dustHead.xyz, dustWind)), .052 * h);
      float curtain = textureLod(shapeNoise, cCoord, 0.).g;
      float bellyEddy = exSand ? smoothstep(.20, .80, .62 * curtain + .38 * curl)
                               : smoothstep(.16, .78, .58 * curtain + .42 * curl);
      float powderD = 1. - exp(-grit * 2.8);
      if (exSand) {
        // Cinema haboob palette: brooding dark espresso-umber shadowed convective
        // belly, rich warm terracotta-ochre mid-billows, and saturated backlit
        // golden-amber Mie upper cauliflower crests (no bleached pale blowout!).
        float fwdMie = min(3.4, hg(angle, .56));
        float softRim = pow(crest, 1.20) * exp(-.82 * shadow) * (.48 + .52 * max(0., angle));
        vec3 darkBelly = mix(vec3(.036, .017, .007), vec3(.215, .108, .040),
                             bellyEddy * (1. - .38 * crest));
        vec3 terracotta = vec3(.52, .25, .078);
        vec3 goldCrest = vec3(.86, .48, .145);
        vec3 mineral = mix(darkBelly, terracotta, smoothstep(.10, .58, crest));
        mineral = mix(mineral, goldCrest, smoothstep(.46, .98, crest));
        mineral += softRim * vec3(.32, .165, .040);
        float lightMix = (.05 + .95 * edge) * (.58 + .42 * powderD);
        vec3 sunlight = mineral * (.40 + .32 * fwdMie) * direct * lightMix *
                        (.24 + .76 * crest) * (.76 + .40 * mix(bellyEddy, curl, crest));
        vec3 backlitTop = vec3(.90, .52, .17) * direct * exp(-.58 * shadow) *
                          pow(crest, 1.70) * (.16 + .24 * fwdMie) * (.60 + .40 * (1. - powderD));
        vec3 sandBounce = vec3(.14, .072, .024) * (1. - .60 * crest) * (.48 + .78 * bellyEddy) *
                          max(mu, 0.) * (.35 + .65 * edge);
        vec3 warmAmb = vec3(dot(ambient, vec3(.34, .48, .18)));
        vec3 dustAmbient = mix(vec3(.068, .036, .015) * (.55 + .85 * bellyEddy),
                               vec3(.34, .19, .068), crest * (.35 + .65 * edge)) * warmAmb;
        source += grit * (sunlight + backlitTop + sandBounce * direct + dustAmbient);
      } else {
        float lobeSun = clamp(edge * (.50 + .75 * bellyEddy), 0., 1.);
        float rim = (.36 + .64 * crest) * edge * (.45 + .55 * max(0., angle)) * (.50 + .50 * curl);
        // Protruding lower and upper billows catch rich sunlit golden-amber light;
        // deep recessed folds hold dark burnt-bronze/umber volume contrast.
        vec3 foldUmber = vec3(.145, .068, .020);
        vec3 litLowerGold = vec3(1.22, .720, .220);
        vec3 darkBelly = mix(foldUmber, litLowerGold, smoothstep(.16, .82, bellyEddy * (.45 + .55 * edge)));
        vec3 goldCrest = vec3(1.32, .83, .29);
        vec3 mineral = mix(darkBelly, goldCrest, pow(crest, .68) * (.40 + .60 * lobeSun));
        mineral += rim * vec3(.62, .35, .088);
        float forwardGlow = .46 + .44 * min(3.5, hg(angle, .48));
        vec3 sunlight = mineral * forwardGlow * direct * (.15 + .85 * edge) *
                        (.90 + .10 * crest) * (.58 + .72 * mix(bellyEddy, curl, crest));
        vec3 sandBounce = vec3(.38, .195, .054) * (1. - .42 * crest) * (.42 + .92 * bellyEddy) *
                          max(mu, 0.) * (.35 + .65 * edge);
        vec3 warmAmb = vec3(dot(ambient, vec3(.34, .48, .18)));
        vec3 dustAmbient = mix(vec3(.200, .102, .032) * (.48 + .96 * bellyEddy),
                               vec3(.58, .35, .118), (.28 + .72 * crest) * (.35 + .65 * edge)) * warmAmb;
        source += grit * (sunlight + sandBounce * direct + dustAmbient);
      }
    }
    float a = 1. - exp(-ext * ds), w = T * a;
    L += w * source / ext;
    weight += w;
    weightedDistance += w * dist;
    T *= 1. - a;
  }
  float moment = weight > .005 ? weightedDistance / weight : min(t, max(start, 1.) + 2.);
  float shade = t < 1e7 ? cloudShadow(eyeKm + t * ray, jitter) : 1.;
  scattering = vec4(L, T);
  moments = vec4(log2(1. + moment), depthMark(t), shade, 1.);
}
)GLSL";
}

// Read the last completed history only. Reproject the opacity-weighted volume
// position for parallax. Reproject the terrain endpoint independently so a
// nearer ridge cannot inherit old cloud radiance from a previously visible sky.
inline const std::string weatherHistory =
    std::string("#version 460 core\n") + airCommon + weatherDepth + R"GLSL(
in vec2 uv;
layout(location = 0) out vec4 scattering;
layout(location = 1) out vec4 moments;
layout(binding = 9) uniform sampler2D currentLight;
layout(binding = 10) uniform sampler2D currentMoments;
layout(binding = 11) uniform sampler2D historyLight;
layout(binding = 12) uniform sampler2D historyMoments;
uniform vec3 eyeDeltaKm, prevForward, prevRight, prevUp;
uniform vec2 prevJitter, sampleOffset;
uniform int useHistory;
uniform float flashChange;
void main() {
  vec3 ray = cameraRay(uv);
  float t = depthKm(textureLod(sceneDepth, uv, 0.).r, ray);
  float mark = depthMark(t);
  // Rays completely outside the planetary atmosphere carry zero air volume;
  // never inherit stale limb radiance across fast orbital motion.
  vec2 airHit = sphere(eyeKm, ray, R + top + 1.5);
  if (mark < 0. && airHit.y <= max(0., airHit.x)) {
    scattering = vec4(0, 0, 0, 1);
    moments = vec4(log2(1. + t), mark, 1., 1.);
    return;
  }
  vec2 size = vec2(textureSize(currentLight, 0)), pos = (uv - sampleOffset) * size - .5;
  ivec2 cell = ivec2(floor(pos));
  vec2 frac = fract(pos);
  vec4 L = vec4(0), M = vec4(0), bestL = vec4(0, 0, 0, 1), bestM = vec4(0, mark, 1, 1);
  float sum = 0., best = 1e8;
  for (int j = 0; j < 2; j++)
    for (int i = 0; i < 2; i++) {
      ivec2 coord = clamp(cell + ivec2(i, j), ivec2(0), ivec2(size) - 1);
      vec4 l = texelFetch(currentLight, coord, 0), m = texelFetch(currentMoments, coord, 0);
      float err = cloudDepthError(m.y, mark, m.x);
      if (err < best) {
        best = err;
        bestL = l;
        bestM = m;
      }
      float w = (i == 0 ? 1. - frac.x : frac.x) * (j == 0 ? 1. - frac.y : frac.y) *
                exp(-4. * err * err);
      L += l * w;
      M += m * w;
      sum += w;
    }
  L = sum > .0001 ? L / sum : bestL;
  M = sum > .0001 ? M / sum : bestM;
  // If all four rays were behind a foreground silhouette, discard them.
  if (mark >= 0. && best > 1.2) {
    L = vec4(0, 0, 0, 1);
    M = vec4(log2(1. + t), mark, 1, 1);
  }
  float distanceKm = exp2(M.x) - 1.;
  vec3 old = eyeDeltaKm + ray * max(.0005, distanceKm);
  float z = dot(old, prevForward);
  vec2 prevUV =
      .5 + .5 * (vec2(dot(old, prevRight), dot(old, prevUp)) / max(.00001, z) + prevJitter);
  float age = 1.;
  if (useHistory != 0 && z > 0. && all(greaterThan(prevUV, vec2(0))) &&
      all(lessThan(prevUV, vec2(1)))) {
    vec4 prev = textureLod(historyLight, prevUV, 0.);
    vec4 hist = textureLod(historyMoments, prevUV, 0.);
    float oldMark = mark < 0. ? mark : depthMark(length(eyeDeltaKm + t * ray));
    float tolerance = .13 + .32 * (1. - L.a);
    // A rotating or stationary eye maps the entire ray onto the same old
    // pixel. A changing first occupied sample there is integration noise.
    bool parallax = length(eyeDeltaKm) > .0015 * max(.01, distanceKm);
    bool valid = cloudDepthError(hist.y, oldMark, hist.x) < .32 &&
                 (!parallax || abs(hist.x - log2(1. + length(old))) < tolerance);
    if (valid && mark >= 0. && dot(eyeDeltaKm, eyeDeltaKm) > .000001) {
      vec3 endpoint = eyeDeltaKm + t * ray;
      float ez = dot(endpoint, prevForward);
      vec2 euv =
          .5 + .5 * (vec2(dot(endpoint, prevRight), dot(endpoint, prevUp)) / max(.00001, ez) +
                     prevJitter);
      valid = ez > 0. && all(greaterThan(euv, vec2(0))) && all(lessThan(euv, vec2(1))) &&
              cloudDepthError(textureLod(historyMoments, euv, 0.).y, oldMark, hist.x) < .32;
    }
    if (valid) {
      age = min(12., hist.w + 1.);
      float alpha = max(1. / age, .145);
      if (parallax)
        alpha = max(alpha, smoothstep(.10, .55, abs(L.a - prev.a)) * .70);
      alpha = max(alpha, smoothstep(.015, .3, flashChange) *
                             smoothstep(.018, .16, length(L.rgb - prev.rgb)));
      L = mix(prev, L, alpha);
      M.z = mix(hist.z, M.z, alpha);
    }
  }
  scattering = L;
  moments = vec4(M.x, mark, M.z, age);
}
)GLSL";

inline const std::string weatherResolve =
    std::string("#version 460 core\n") + airCommon + froxelGrid + weatherDepth +
    "\n#define FAUNA_OVERLAY\n" + seasonGridGLSL + faunaOverlayGLSL +
    field::opticalShader + field::rovOpticsGLSL + spotLightGLSL + ocean::ventVolumeGLSL +
    field::columnSampler + tides::tideBlockGLSL + moonSkyGLSL +
    nightSkyDomeGLSL + headlampVolumeGLSL + R"GLSL(
uniform int ecoOverlayMode;
uniform float localFire,ashClock,ashClearance,desertHeat,desertHaze;
uniform float waterDepth;
uniform vec4 extremeWeather;  // x=kind(0..3), y=intensity(0..1), z=flash, w=clockMod
uniform vec4 extremeFocusKm;  // xyz=bolt cloud root (km), w=icFlash
uniform vec4 extremeStrikeKm; // xyz=bolt ground hit (km), w=extinctionPerKm
layout(binding=23) uniform sampler2DArray overlayProvinces;

// Ocean water has unit saturation. Exclude that sentinel from the terrestrial
// root-zone average. Otherwise a line of fictitious saturated soil traces the
// coarse marine cell boundaries, independent of the actual coastline.
vec2 landMoisture(SeasonPair cell) {
  float land=(cell.climate.z==1. && cell.climate.w==0. && cell.climate.y==0.)?0.:1.;
  return vec2(cell.climate.z*land,land);
}
float soilOverlay(vec3 dir,float fallback) {
  vec3 p=seasonFace(seasonWarp(dir));
  vec2 uv=(p.xy+1.)*32.-.5;
  ivec2 i=ivec2(floor(uv));
  vec2 f=fract(uv);
  int face=int(p.z);
  vec2 a=mix(landMoisture(seasonTap(face,i.x,i.y,0)),landMoisture(seasonTap(face,i.x+1,i.y,0)),f.x);
  vec2 b=mix(landMoisture(seasonTap(face,i.x,i.y+1,0)),landMoisture(seasonTap(face,i.x+1,i.y+1,0)),f.x);
  vec2 sum=mix(a,b,f.y);
  return mix(fallback,sum.x/max(.0001,sum.y),smoothstep(.0,.18,sum.y));
}
in vec2 uv;
precise out vec4 color;
layout(binding = 3) uniform sampler2D sceneColor;
layout(binding = 7) uniform sampler2D skyView;
layout(binding = 21) uniform sampler2D lunarSkyView;
uniform vec3 moonDirection, moon2Direction;
uniform float moonIrradiance, moon2Irradiance, nightWeight, skyClock;
layout(binding = 8) uniform sampler3D aerial;
layout(binding = 9) uniform sampler2D radiance;
layout(binding = 10) uniform sampler2D momentsTex;
layout(binding = 13) uniform sampler2D jitterTile;
layout(binding = 14) uniform sampler2D skyShadow;
uniform int displayResolve,hasMedium,volumetricsOn;
layout(binding=20) uniform sampler2D mediumMask;
layout(binding=18) uniform sampler3D waterFog;
float hash(vec3 v) {
  v = fract(v * vec3(.1031, .0973, .1099));
  v += dot(v, v.yxz + 33.33);
  return fract((v.x + v.y) * v.z);
}
float stars(vec3 ray, float freq, float threshold) {
  vec3 q = ray * freq, cell = floor(q), f = fract(q) - .5;
  vec3 center = (vec3(hash(cell + 33.), hash(cell + 77.), hash(cell + 101.)) - .5) * .72;
  float sigma = .10 + .13 * hash(cell + 99.);
  vec3 offset = f - center;
  float profile = exp(-dot(offset, offset) / (sigma * sigma));
  // A stellar point stays unresolved through the lunar telephoto lens. Keep
  // its catalogue position and brightness while narrowing the angular PSF.
  float zoom = 1. - smoothstep(.10, .25, length(upVec));
  if (zoom > 0.) {
    float radial = dot(offset, ray);
    vec3 tangent = offset - ray * radial;
    float pixel = 2. * length(upVec) * freq / float(textureSize(sceneColor,0).y);
    float width = max(1.1 * pixel, .008);
    float point = exp(-radial*radial/(sigma*sigma) - dot(tangent,tangent)/(width*width));
    vec3 inset = .5 - abs(f);
    point *= smoothstep(0., 2.*pixel, min(inset.x, min(inset.y, inset.z)));
    profile = mix(profile, point, zoom);
  }
  return step(threshold, hash(cell)) * profile;
}
vec3 nightSky(vec3 ray) {
  float band = dot(ray, normalize(vec3(.39, -.41, .82)));
  float mottling =
      .42 + .24 * sin(13. * ray.x + 4. * sin(6. * ray.z)) + .17 * sin(23. * ray.y + 7. * ray.x);
  float nebula = exp(-band * band * 49.) * mottling;
  float st = stars(ray, 325., .96) + .47 * stars(ray, 660., .946);
  return vec3(.00052, .00074, .00115) + nebula * vec3(.0035, .0029, .0059) +
         st * mix(vec3(.56, .69, .96), vec3(1., .78, .59), hash(floor(ray * 325.)));
}
// Hashed value noise for the storm deck, rays and surf spray: no sampler, no period.
float stormNoise(vec2 p) {
  vec2 i = floor(p), f = p - i;
  f = f * f * (3. - 2. * f);
  vec4 h = fract(sin(vec4(dot(i, vec2(127.1, 311.7)), dot(i + vec2(1, 0), vec2(127.1, 311.7)),
                          dot(i + vec2(0, 1), vec2(127.1, 311.7)), dot(i + vec2(1, 1), vec2(127.1, 311.7)))) * 43758.5453);
  return mix(mix(h.x, h.y, f.x), mix(h.z, h.w, f.x), f.y);
}
void main() {
  vec3 ray = cameraRay(uv);
  vec3 rayDx = dFdx(ray), rayDy = dFdy(ray);
  float t = depthKm(textureLod(sceneDepth, uv, 0.).r, ray);
  bool hit = t < 1e7;
  vec3 base = vec3(0);
  bool oceanPixel = false;
  vec3 hdr = vec3(0);
  vec2 preMask = vec2(0);
  bool fullUnderwater = false;
  if (hasMedium != 0) {
    preMask = texelFetch(mediumMask, ivec2(gl_FragCoord.xy), 0).rg;
    fullUnderwater = preMask.r >= .9999 && ecoOverlayMode == 0;
  }
  if (!fullUnderwater) {
  float mark = depthMark(t);
  vec4 cloud = vec4(0., 0., 0., 1.), mom = vec4(0., 0., 1., 0.);
  if (volumetricsOn != 0) {
  cloud = textureLod(radiance, uv, 0.);
  mom = textureLod(momentsTex, uv, 0.);
  if (cloudDepthError(mom.y, mark, mom.x) > .11) {
    vec2 size = vec2(textureSize(radiance, 0)), pos = uv * size - .5, f = fract(pos);
    ivec2 cell = ivec2(floor(pos));
    vec4 lightSum = vec4(0), momentSum = vec4(0);
    float weight = 0.;
    for (int j = 0; j < 2; j++)
      for (int i = 0; i < 2; i++) {
        ivec2 k = clamp(cell + ivec2(i, j), ivec2(0), ivec2(size) - 1);
        vec4 m = texelFetch(momentsTex, k, 0);
        float error = cloudDepthError(m.y, mark, m.x);
        float w =
            (i == 0 ? 1. - f.x : f.x) * (j == 0 ? 1. - f.y : f.y) * exp(-6. * error * error);
        lightSum += texelFetch(radiance, k, 0) * w;
        momentSum += m * w;
        weight += w;
      }
    if (weight > .0001) {
      cloud = lightSum / weight;
      mom = momentSum / weight;
    } else if (hit) {
      cloud = vec4(0, 0, 0, 1);
      mom.z = 1.;
    }
  }
  }
  float r = max(R + .002, length(eyeKm));
  vec3 upDir = normalize(eyeKm);
  vec4 sky = textureLod(skyView, skyUV(upDir, ray, sun, r), 0.);
  float orbital = smoothstep(28., 160., r - R);
  sky.rgb *= mix(textureLod(skyShadow, uv, 0.).rgb, vec3(1), orbital);
  // Capture solar-only sky luminance before adding scotopic lunar sky glow so
  // bright moonlight never drowns the crisp starfield or Milky Way.
  float solarGlow = dot(sky.rgb, vec3(.3, .55, .15));
  vec3 lunarCorona = vec3(0.);
  if (moonIrradiance > 0.) {
    vec2 lunarUV = skyUV(upDir, ray, moonDirection, r);
    vec3 lSky = textureLod(lunarSkyView, lunarUV, 0.).rgb;
    sky.rgb += moonIrradiance * lSky;
    if (nightWeight > 0.) {
      float m1Gain = min(.014, pow(moonIrradiance / 5.5e-6, .58) * .0055);
      sky.rgb += vec3(.46, .68, 1.12) * lSky * (m1Gain * nightWeight);
      float ang1 = acos(clamp(dot(ray, moonDirection), -1., 1.));
      float m1Above = smoothstep(-.02, .05, dot(upDir, moonDirection));
      lunarCorona += vec3(.72, .85, 1.14) * (exp(-ang1 * 18.0) * .14 + exp(-ang1 * 5.2) * .014) *
                     (m1Gain * 4.2 * nightWeight * m1Above);
    }
  }
  if (nightWeight > 0. && moon2Irradiance > 0.) {
    float m2Gain = min(.012, pow(moon2Irradiance / 5.5e-6, .58) * .0055);
    float ang2 = acos(clamp(dot(ray, moon2Direction), -1., 1.));
    float m2Above = smoothstep(-.02, .05, dot(upDir, moon2Direction));
    lunarCorona += vec3(.78, .86, 1.10) * (exp(-ang2 * 20.0) * .12 + exp(-ang2 * 5.6) * .010) *
                   (m2Gain * 3.8 * nightWeight * m2Above);
  }
  vec2 seg = airInterval(eyeKm, ray);
  float span = max(0., seg.y - seg.x);
  if (span <= 0.)
    sky = vec4(0, 0, 0, 1);
  vec4 air = sky;
  if (hit) {
    float distanceInAir = clamp(t - seg.x, 0., span);
    vec4 fog = textureLod(aerial, vec3(uv, froxelCoord(distanceInAir)), 0.);
    // Froxels resolve local terrain. During orbital approach the analytic
    // sky lookup retains full angular resolution at the atmospheric limb.
    float fraction = span > .0001 ? clamp(distanceInAir / span, 0., 1.) : 0.;
    // Only the lower air column lies in a cloud's projected shadow.
    // Its short path is appreciable against dark oceans seen from space.
    float lowerAir = .50 * (1. - mom.z) *
                     smoothstep(.015, .24, dot(normalize(eyeKm + ray * t), sun));
    air = mix(fog, vec4(sky.rgb * fraction * (1. - lowerAir), mix(1., sky.a, fraction)), orbital);
    // Right at the curved 600 km horizon beneath a non-orbital cloud deck,
    // smoothly merge the coarse froxel fog into the analytic limb sky so the
    // ocean horizon mesh never pokes through dense clouds as jagged teeth.
    float horCloud = (1. - orbital) * smoothstep(34., 54., t) * smoothstep(.08, .55, 1. - cloud.a);
    air = mix(air, sky, horCloud);
  }
  vec3 lunar = vec3(0);
  if (hit) {
    vec4 surface = textureLod(sceneColor, uv, 0.);
    if (desertHeat > 0. && surface.a >= 0.) {
      vec3 up = normalize(eyeKm);
      float heat = desertHeat * smoothstep(.03, .65, dot(up, sun)) *
                   (1. - smoothstep(.04, .24, abs(dot(up, ray)))) * smoothstep(.025, .25, t);
      vec2 px = 1. / vec2(textureSize(sceneColor, 0));
      vec2 field = uv * vec2(93., 55.);
      float bend = sin(field.x + 2.3 * sin(field.y + .83 * ashClock) + ashClock * 2.7) +
                   .48 * sin(.71 * field.x - 1.31 * field.y - 2.14 * ashClock);
      vec2 warped = clamp(uv + vec2(0., .85 * px.y * heat * bend), px * .5, 1. - px * .5);
      float neighbor = depthKm(textureLod(sceneDepth, warped, 0.).r, ray);
      surface.rgb = mix(surface.rgb, textureLod(sceneColor, warped, 0.).rgb,
                        heat * (1. - smoothstep(.01, .12, abs(neighbor - t) / max(t, .02))));
    }
    // The depth-tested ocean pass tags its own visible pixels for Overlay 4.
    // Decode the normal cloud-shadow weight before lighting the surface.
    oceanPixel=surface.a<0.;
    if(oceanPixel) surface.a=-surface.a-1.;
    vec3 p = eyeKm + ray * t, n = normalize(p);
    float mu = dot(n, sun);
    vec3 direct = sunPass(length(p), mu);
    float soften = smoothstep(65., 360., r - R) * smoothstep(2., 15., t);
    if (soften > 0.) {
      vec2 pixel = 1. / vec2(textureSize(sceneColor, 0));
      vec3 filtered = vec3(0);
      float weight = 0.;
      for (int j = -1; j <= 1; j++)
        for (int i = -1; i <= 1; i++) {
          vec2 neighbor = uv + vec2(i, j) * pixel;
          float neighborT = depthKm(textureLod(sceneDepth, neighbor, 0.).r, ray);
          float w = (i == 0 ? 2. : 1.) * (j == 0 ? 2. : 1.) *
                    (1. - smoothstep(.004, .018, abs(t - neighborT) / max(1., t)));
          filtered += textureLod(sceneColor, neighbor, 0.).rgb * w;
          weight += w;
        }
      surface.rgb = mix(surface.rgb, filtered / max(.001, weight), soften);
    }
    float orbitalNight =
        smoothstep(32., 180., length(eyeKm) - R) * (1. - smoothstep(-.20, .04, mu));
    base =
        surface.rgb *
        mix(vec3(1), mom.z * mix(vec3(1), direct, .82 * smoothstep(.002, .14, mu)), surface.a) *
        (1. - .91 * orbitalNight);
  } else {
    // Stars drown once the sky glow outshines them. Seen from inside the
    // air they also redden with airmass and fade into the horizon glow that
    // grows as transmittance falls. The composite below already applies the
    // luminance transmittance air.a.
    float pixelAngle = 2.*length(upVec)/float(textureSize(sceneColor,0).y);
    bool enhancedNight = nightWeight > 0. || orbital > .5;
    vec3 field = enhancedNight
                     ? physicalNightSky(ray, upDir, pixelAngle, skyClock, nightWeight)
                     : nightSky(ray);
    float glow = enhancedNight ? solarGlow : dot(sky.rgb, vec3(.3, .55, .15));
    vec2 drown = vec2(.002, .11);
    if (span > 0. && length(eyeKm) < Rt) {
      field *= sunPass(r, dot(upDir, ray)) / max(sky.a, .001) *
               smoothstep(.12, .55, sky.a);
      drown = vec2(.0006, .025);
    }
    base = field * (1. - smoothstep(drown.x, drown.y, glow)) +
           vec3(95., 82., 63.) * smoothstep(.999969, .999981, dot(ray, sun));
    vec2 solid = sphere(eyeKm, ray, R);
    float planetDepth = solid.y > solid.x && solid.x > 0. ? solid.x : 1e30;
    if (planetDepth < 1e30) base = vec3(0);
    vec4 moons = moonRadiance(eyeKm,ray,rayDx,rayDy,pixelAngle,planetDepth,seg);
    float resJitter = texelFetch(jitterTile, ivec2(gl_FragCoord.xy) & 63, 0).r;
    vec3 aurora = (planetDepth < 1e30 || nightWeight <= 0.)
                      ? vec3(0.)
                      : polarAuroraRadiance(eyeKm, ray, upDir, skyClock, nightWeight, resJitter);
    base = (base + aurora) * (1. - moons.a);
    lunar = moons.rgb + (planetDepth < 1e30 ? vec3(0.) : lunarCorona * (1. - moons.a));
  }
  float cloudDistance = max(0., exp2(mom.x) - 1. - seg.x);
  vec4 front = textureLod(aerial, vec3(uv, froxelCoord(min(cloudDistance, span))), 0.);
  // Light emitted by a cloud only crosses the air between it and the viewer.
  float part = clamp(cloudDistance / max(.001, span), 0., 1.);
  front = mix(front, vec4(sky.rgb * part, mix(1., sky.a, part)), orbital);
  vec3 frontAir = min(front.rgb, air.rgb);
  if (desertHaze > .01 && orbital < .05) {
    // In dry dusty desert air, foreground air in front of an opaque haboob dust
    // wall carries luminous warm golden-ochre dust scatter rather than cool blue
    // Rayleigh fog or muddy dark brown extinction.
    float dustWall = (1. - cloud.a) * desertHaze * smoothstep(.02, .25, dot(normalize(eyeKm), sun));
    float fLum = dot(frontAir, vec3(.28, .54, .18));
    vec3 warmDustAir = vec3(fLum) * vec3(1.12, .76, .34) * .72;
    frontAir = mix(frontAir, warmDustAir, clamp(dustWall * .88, 0., .88));
  }
  hdr = cloud.a * (air.rgb + air.a * base + lunar) + (1. - cloud.a) * frontAir +
        front.a * cloud.rgb;
  // Subtle storm-light crepuscular sunbeams breaking through clouds behind the
  // distant left coastal sea stacks (occluded cleanly by foreground stacks).
  if (orbital < .01) {
    vec3 eyeUp = normalize(eyeKm);
    float coastStorm = smoothstep(.9992, .9999, dot(eyeUp, vec3(.661295438, .749249692, .036238696)));
    if (coastStorm > .01) {
      vec3 cFwd = normalize(vec3(.713907594, -.613910182, -.336823747) - eyeUp * dot(vec3(.713907594, -.613910182, -.336823747), eyeUp));
      vec3 cRight = normalize(cross(cFwd, eyeUp));
      float rFwd = dot(ray, cFwd), rRight = dot(ray, cRight), rUp = dot(ray, eyeUp);
      float lumRef = dot(hdr, vec3(.28, .54, .18));
      // The sun breaks through a narrow horizontal slit low under the dark overhanging
      // storm deck to the left of the twin sea stacks; soft diagonal rays fan down-left.
      vec2 rent = vec2(-.44, .092);
      vec2 fromRent = vec2(rRight - rent.x, rent.y - rUp);
      float slant = (rRight - rent.x) + (rent.y - rUp) * .68;
      float fan = atan(slant, max(fromRent.y + .06, 1.e-3));
      float below = smoothstep(-.018, .035, fromRent.y) * smoothstep(-.008, .028, rUp);
      float rays = smoothstep(.30, .78, .55 * stormNoise(vec2(fan * 5.2, 1.7)) + .30 * stormNoise(vec2(fan * 12.7, 6.2)) +
                                            .15 * stormNoise(vec2(fan * 27., 9.4)));
      float spread = exp(-slant * slant * 9.5) * exp(-max(0., fromRent.y) * 9.5) * smoothstep(-.02, .025, fromRent.y);
      float behindStacks = hit ? smoothstep(1.1, 3.6, t) : 1.;
      float ahead = smoothstep(.48, .82, rFwd);
      float beam = coastStorm * below * spread * (.25 + .75 * rays) * behindStacks * ahead;
      vec2 gapDist = vec2((rRight - rent.x) * 4.6, (rUp - rent.y) * 18.5);
      float gapGlow = coastStorm * exp(-dot(gapDist, gapDist)) * ahead * behindStacks;
      vec3 breakCol = vec3(1.04, .96, .80) * (.60 + .40 * smoothstep(-.05, .14, dot(eyeUp, sun)));
      // Soft, organic, sunlit billowing surf mist clouds rising around the base of
      // the twin sea stacks: a broad cumulus burst on the seaward left flank plus
      // low drifting mist skirts across both stack bases (zero repeating spikes).
      float eyeAltKm = length(eyeKm) - 600.;
      if (hit && eyeAltKm < .12 && t > .18 && t < 2.8) {
        vec3 hitKm = eyeKm + ray * t;
        float hM = (length(hitKm) - 600.) * 1000.;
        if (hM > -3. && hM < 68.) {
          // Anchor mist clouds in horizontal azimuth + altitude around the stack base
          // so clouds billow organically in front of the rock without zebra-stretching
          // across curved stack walls.
          float spanX = rRight * 1000. * clamp(t, .35, 1.35);
          vec2 warpM = vec2(stormNoise(vec2(spanX * .016 + 2.1, hM * .030 + 1.3)),
                            stormNoise(vec2(spanX * .022 - 5.4, hM * .038 + 6.7))) - .5;
          vec2 mPos = vec2(spanX, hM) + warpM * vec2(28., 12.);
          float billowA = stormNoise(mPos * vec2(.024, .044) + vec2(3.7, 1.9));
          float billowB = stormNoise(mPos * vec2(.062, .105) + vec2(9.1, -4.3) + billowA * 1.5);
          float billowC = stormNoise(mPos * vec2(.145, .230) + vec2(-2.7, 7.5) + billowB * 1.1);
          float cloudF = .48 * billowA + .34 * billowB + .18 * billowC;
          // Hero sunlit seaward surf burst billowing off the left flank of the left twin stack!
          float dHero = (rRight + .255) / .085;
          float heroLobe = exp(-dHero * dHero);
          // Secondary softer misty surf clouds drifting across the gap & right stack foot.
          float dMid = (rRight + .060) / .165;
          float midLobe = exp(-dMid * dMid) * .64;
          // Broad low-lying surf mist skirt trailing seaward left into the horizon haze.
          float seaSkirt = smoothstep(-.62, -.24, rRight) * (1. - smoothstep(.10, .26, rRight));
          float baseH = 10. + 14. * smoothstep(.28, .82, billowA) +
                        38. * heroLobe * (.58 + .55 * smoothstep(.22, .78, .65 * billowA + .35 * billowB)) +
                        16. * midLobe * (.52 + .58 * billowB);
          float vRatio = clamp(1. - hM / max(baseH, 4.), 0., 1.);
          float vSoft = smoothstep(-2.5, 2.2, hM) * vRatio * sqrt(vRatio);
          float distEnv = smoothstep(.18, .36, t) * (1. - smoothstep(1.38, 2.50, t));
          float puffMask = smoothstep(.26, .74, cloudF + .34 * vSoft + .20 * heroLobe);
          float mist = coastStorm * vSoft * distEnv * seaSkirt * puffMask * (.56 + .64 * heroLobe + .26 * midLobe);
          // Sunlit warm-ivory cumulus mist crests shading into cool stormy sea-mist depth below.
          float crestLit = smoothstep(.26, .76, cloudF * .72 + smoothstep(4., 32., hM) * .40);
          vec3 mistShadow = vec3(.58, .65, .70);
          vec3 mistBright = vec3(.96, .97, .95);
          vec3 mistCol = mix(mistShadow, mistBright, crestLit) * (.64 + .36 * smoothstep(-.06, .14, dot(eyeUp, sun)));
          hdr = mix(hdr, mistCol * (dot(hdr, vec3(.28, .54, .18)) * .16 + .80), clamp(mist, 0., .82));
        }
      }
      if (!hit) {
        // Deep brooding North-Atlantic storm deck spanning ALL the way from left edge
        // to right edge: dark sculptural charcoal-slate cloud bellies overhead with
        // cool misty rain-light hugging the distant horizon and ONE tight sunbreak slit!
        float lum = dot(hdr, vec3(.28, .54, .18));
        float stormGain = mix(.50, .82, smoothstep(.20, 2.8, lum));
        vec2 deck = vec2(rRight, rFwd) / max(rUp + .045, .055);
        float warp = stormNoise(deck * .24 + vec2(4.1, -1.9)) - .5;
        vec2 wDeck = deck + vec2(warp * 1.6, -warp * 1.2);
        float belly = .48 * stormNoise(wDeck * .36 + 2.3) + .28 * stormNoise(wDeck * .88 - 5.1) +
                      .15 * stormNoise(wDeck * 2.10 + 7.7) + .09 * stormNoise(wDeck * 4.8);
        float torn = smoothstep(.34, .76, belly);
        float ceiling = smoothstep(-.005, .135, rUp);
        float highDark = smoothstep(.08, .34, rUp);
        vec3 darkBelly = mix(vec3(.052, .064, .076), vec3(.032, .040, .050), highDark);
        vec3 silverBreak = mix(vec3(.195, .220, .240), vec3(.110, .130, .150), highDark);
        vec3 deckCol = mix(darkBelly, silverBreak, torn * (.34 + .66 * (1. - ceiling * .44)));
        // Misty silver-slate rain-light hugging the horizon under the overhanging storm clouds.
        deckCol = mix(vec3(.24, .28, .31), deckCol, ceiling);
        vec3 stormSky = vec3(stormGain) * deckCol;
        hdr = mix(hdr, stormSky, coastStorm * .98 * (1. - .52 * clamp(gapGlow, 0., 1.)));
      }
      // Warm golden-ivory sunbreak slit & soft diagonal rays slicing down onto the misty sea.
      float rayGain = mix(.55, .95, smoothstep(.20, 2.4, lumRef));
      hdr += breakCol * rayGain * (beam * (hit ? .65 : .88) + gapGlow * (hit ? .28 : 1.05));
    }
  }
  if (orbital < .01) {
    // Brackwater gorge overcast mood + native full-resolution analytic waterfall mist plumes
    // (evaluated at exact per-pixel depth so ZERO low-res stepped mist edge occurs against walls!).
    vec3 eyeUp = normalize(eyeKm);
    float brackMood = eyeUp.y > .99 ? 1. - smoothstep(2200., 4200., length(eyeUp.xz * (600000. / max(eyeUp.y, .001)) - vec2(3600., -1300.))) : 0.;
    if (brackMood > .01) {
      float dayB = smoothstep(-.08, .22, dot(eyeUp, sun));
      if (!hit) {
        float lum = dot(hdr, vec3(.28, .54, .18));
        float overhead = smoothstep(-.02, .34, dot(ray, eyeUp));
        vec3 slate = vec3(lum) * mix(vec3(.64, .70, .74), vec3(.32, .37, .43), overhead);
        hdr = mix(hdr, slate, brackMood * .82);
      }
      // Native 1080p wind-swept diagonal waterfall mist plumes tucked cleanly behind the gorge walls.
      float stopM = hit ? t * 1000. : 1e7;
      float slopeB = dot(ray, eyeUp);
      float eyeRiverH = max(1.0, (length(eyeKm) - R) * 1000. - 40.3);
      vec3 eyeM = eyeKm * 1000.;
      vec2 eyeXZ = eyeM.xz * (600000. / max(eyeM.y, 1.)) - vec2(3600., -1300.);
      vec2 origin = vec2(dot(eyeXZ, vec2(-.4085, -.9128)), dot(eyeXZ, vec2(-.9128, .4085)));
      vec2 heading = vec2(dot(ray.xz, vec2(-.4085, -.9128)), dot(ray.xz, vec2(-.9128, .4085)));
      float plumeT = 1.;
      vec3 plumeL = vec3(0.);
      for (int k = 0; k < 3; ++k) {
        // Three staggered wind-sheared misty cascades in the far valley gap (leaning gracefully
        // across the distant valley mouth, peaking around mid-sky rather than hitting top frame).
        vec3 seat = k == 0 ? vec3(-6., 890., 1.00) : k == 1 ? vec3(22., 985., .84) : vec3(-32., 1065., .72);
        float lean = k == 0 ? .18 : k == 1 ? .13 : .24;
        vec2 off0 = origin - seat.xy - vec2(lean * eyeRiverH, 0.);
        vec2 offD = heading - vec2(lean * slopeB, 0.);
        float a = dot(offD, offD), b = dot(off0, offD);
        if (a < 1.e-4) continue;
        float reach = -b / a;
        if (reach < 120. || reach > 3200.) continue;
        float depthVis = smoothstep(reach - 36., reach + 42., stopM);
        if (depthVis < .002) continue;
        float rise = eyeRiverH + reach * slopeB + reach * reach / 1200000.;
        if (rise < -4. || rise > 320.) continue;
        vec2 miss = off0 + offD * reach;
        float girth = 12. + .24 * rise;
        vec2 nCoord = vec2(miss.x * .022 - rise * .009, rise * .014) + vec2(float(k) * 7.3, float(k) * 3.1);
        float w1 = stormNoise(nCoord * .95);
        float w2 = stormNoise(nCoord * 2.35 + vec2(w1 * 1.8, -w1 * 1.2));
        float w3 = stormNoise(nCoord * 5.4 + vec2(w2 * 1.4, w1 * 1.1));
        float streamer = smoothstep(.24, .76, .48 * w1 + .34 * w2 + .18 * w3);
        float across = exp(-dot(miss, miss) / (girth * girth)) * 1.7725 * girth / sqrt(a);
        float topFade = exp(-rise / (108. + 52. * w1)) * (1. - smoothstep(175., 295., rise));
        float depth = .018 * seat.z * across * topFade * smoothstep(-3., 14., rise) * (.14 + 1.18 * streamer);
        float op = brackMood * depthVis * (1. - exp(-depth));
        float w = plumeT * op;
        vec3 mistCol = dayB * vec3(.52, .59, .62) * (1.08 - .24 * op);
        plumeL += w * mistCol;
        plumeT *= 1. - op;
      }
      // Soft valley-floor vapour apron right across the far valley bend behind the foreground gorge walls.
      if (slopeB > -.05 && slopeB < .14) {
        float reachLow = 760.;
        float lowVis = smoothstep(reachLow - 45., reachLow + 65., stopM);
        float riseLow = eyeRiverH + reachLow * slopeB + reachLow * reachLow / 1200000.;
        if (lowVis > .002 && riseLow > -4. && riseLow < 48.) {
          float mx = origin.x + heading.x * reachLow;
          float nL = .6 * stormNoise(vec2(mx * .018, riseLow * .045)) + .4 * stormNoise(vec2(mx * .052, riseLow * .11) + 4.7);
          float bandOp = brackMood * lowVis * .38 * exp(-max(0., riseLow) / (11. + 9. * nL)) *
                         smoothstep(-4., 3., riseLow) * (.55 + .65 * nL) * (1. - smoothstep(140., 340., abs(mx)));
          float w = plumeT * bandOp;
          plumeL += w * (dayB * vec3(.50, .57, .60));
          plumeT *= 1. - bandOp;
        }
      }
      hdr = hdr * plumeT + plumeL;
    }
  }
  if (headlampDirIntensity.w > 0. && waterDepth <= 0.) {
    float hlJitter = texelFetch(jitterTile, ivec2(gl_FragCoord.xy) & 63, 0).r;
    hdr += headlampAirCone(ray, hit ? t * 1000. : headlampPosRange.w, hlJitter);
  }
  if (desertHaze > 0.001 && orbital < .05) {
    // Crisp arid turquoise-cerulean high sky fading smoothly to a luminous sunlit
    // cream-sand desert horizon glow + atmospheric perspective on distant ridges.
    vec3 upD = normalize(eyeKm);
    float dayD = smoothstep(.02, .28, dot(upD, sun));
    float elevD = dot(ray, upD);
    if (!hit && cloud.a > .05) {
      // Clear arid high sky: crisp deep desert cerulean-teal contrasting cleanly
      // behind sunlit golden-amber haboob dust turrets.
      float skyClear = desertHaze * dayD * (1. - orbital * 20.) * cloud.a * smoothstep(.005, .18, elevD);
      float sLum = max(.22, dot(hdr, vec3(.25, .55, .20)));
      vec3 aridSky = vec3(sLum) * vec3(.50, 1.04, 1.18);
      hdr = mix(hdr, aridSky, clamp(skyClear * .82, 0., .82));
    }
    float horizonBand = exp(-max(0., elevD + .003) * 15.5) * smoothstep(-.12, .012, elevD);
    float distFactor = hit ? (1. - exp(-t * .13)) : 1.;
    float dustAmt = desertHaze * dayD * (1. - orbital * 20.) *
                    (hit ? (.14 * distFactor + .24 * horizonBand * smoothstep(.45, 3.0, t))
                         : (.50 * horizonBand));
    vec3 desertAirCol = vec3(1.18, 1.08, .88) * (1. + .18 * pow(max(0., dot(ray, sun)), 3.));
    hdr = mix(hdr, desertAirCol, clamp(dustAmt * cloud.a, 0., .54));
  }
  if (extremeWeather.y > .0001 && orbital < .05) {
    float extI = extremeWeather.y * (1. - orbital * 20.);
    vec3 upE = normalize(eyeKm);
    float dayE = smoothstep(-.08, .28, dot(upE, sun));

    // Non-tiling 2-octave rotated 3D value turbulence for atmospheric gust & squall breakup.
    const mat3 gustRot = mat3(.6526, .4879, -.5797, -.2479, .8605, .4451, .7160, -.1468, .6825);
    const mat3 gustRot2 = mat3(-.5190, .7481, .4136, .6612, .0545, .7482, .5418, .6613, -.5189);
    vec3 gp1 = gustRot * (ray * 5.3 + vec3(extremeWeather.w * .09, -extremeWeather.w * .05, .37));
    vec3 gf1 = fract(gp1), gi1 = floor(gp1);
    gf1 = gf1 * gf1 * (3. - 2. * gf1);
    float gA = mix(mix(mix(hash(gi1 + vec3(0,0,0)), hash(gi1 + vec3(1,0,0)), gf1.x),
                       mix(hash(gi1 + vec3(0,1,0)), hash(gi1 + vec3(1,1,0)), gf1.x), gf1.y),
                   mix(mix(hash(gi1 + vec3(0,0,1)), hash(gi1 + vec3(1,0,1)), gf1.x),
                       mix(hash(gi1 + vec3(0,1,1)), hash(gi1 + vec3(1,1,1)), gf1.x), gf1.y), gf1.z);
    vec3 gp2 = gustRot2 * (ray * 11.7 + vec3(-extremeWeather.w * .14, extremeWeather.w * .08, .71) + .65 * gA);
    vec3 gf2 = fract(gp2), gi2 = floor(gp2);
    gf2 = gf2 * gf2 * (3. - 2. * gf2);
    float gB = mix(mix(mix(hash(gi2 + vec3(0,0,0)), hash(gi2 + vec3(1,0,0)), gf2.x),
                       mix(hash(gi2 + vec3(0,1,0)), hash(gi2 + vec3(1,1,0)), gf2.x), gf2.y),
                   mix(mix(hash(gi2 + vec3(0,0,1)), hash(gi2 + vec3(1,0,1)), gf2.x),
                       mix(hash(gi2 + vec3(0,1,1)), hash(gi2 + vec3(1,1,1)), gf2.x), gf2.y), gf2.z);
    float gustNoise = .64 * gA + .36 * gB;

    if (extremeWeather.x < 1.5) {
      // Supercell thunderstorm: brooding dark storm atmosphere & moody desaturated
      // storm sea/canopy so incandescent lightning & wet specular reflections pop dramatically.
      float stormDark = extI * (.32 + .68 * dayE);
      float hdrLuma = dot(hdr, vec3(.26, .58, .16));
      if (hit && oceanPixel) {
        // Deepen bright sunny ocean into brooding dark North-Atlantic slate-teal swells.
        vec3 stormSea = mix(hdr, vec3(hdrLuma) * vec3(.34, .54, .70), .74 * stormDark);
        hdr = stormSea * mix(vec3(1.), vec3(.20, .25, .33), .80 * stormDark);
      } else if (hit) {
        // Dark rain-drenched foliage/terrain/hull preserving crisp dark shadow contrast.
        vec3 stormLand = mix(hdr, vec3(hdrLuma) * vec3(.54, .64, .76), .48 * stormDark);
        hdr = stormLand * mix(vec3(1.), vec3(.18, .22, .30), .82 * stormDark);
      } else {
        // Deep brooding dark slate-indigo storm sky behind clouds.
        vec3 stormSky = mix(hdr, vec3(hdrLuma) * vec3(.42, .52, .70), .60 * stormDark);
        hdr = stormSky * mix(vec3(1.), vec3(.14, .18, .28), .86 * stormDark);
      }

      if (hit && extremeWeather.z > .001) {
        vec3 pHit = eyeKm + ray * t;
        vec3 midLight = mix(extremeFocusKm.xyz, extremeStrikeKm.xyz, .44);
        vec3 toLight = midLight - pHit;
        float lightDist = max(.04, length(toLight));
        vec3 lightDir = toLight / lightDist;
        float dGround = length(pHit - extremeStrikeKm.xyz);
        float dCloud = length(pHit - extremeFocusKm.xyz);

        // Smooth artifact-free directional lighting & wet Fresnel sheen (zero depth-derivative aliasing).
        float ndl = max(0., dot(upE, lightDir));
        vec3 halfV = normalize(lightDir - ray);
        float wetFresnel = pow(1. - clamp(dot(upE, -ray), 0., 1.), 3.0);
        float wetSpec = pow(max(0., dot(upE, halfV)), oceanPixel ? 18. : 10.) * (.35 + .65 * wetFresnel);

        float strikePool = exp(-dGround * dGround * 1.65) +
                           .48 * exp(-dGround * .58) +
                           .22 * exp(-dCloud * .38);
        // Tight intense white-hot pinpoint plasma impact flash where bolt hits ground/sea.
        float impactFlare = exp(-dGround * dGround * 140.0) * 2.5;
        vec3 flashTint = vec3(.72, .85, 1.48) * extremeWeather.z;

        if (oceanPixel) {
          // Smooth broken lightning reflection ribbon & glowing whitecap wave crests across storm swells.
          vec3 toStrike = extremeStrikeKm.xyz - eyeKm;
          vec3 flatRay = normalize(ray - upE * dot(ray, upE) + vec3(1.e-5));
          vec3 flatS = normalize(toStrike - upE * dot(toStrike, upE) + vec3(1.e-5));
          float colAlign = pow(max(0., dot(flatRay, flatS)), 14.);
          float broadAlign = pow(max(0., dot(flatRay, flatS)), 4.0);
          // Smooth world-space wave ripple modulation (zero pixel-quad hatching!).
          vec3 wp = gustRot * (pHit * 26. + vec3(0., extremeWeather.w * .35, 0.));
          vec3 wf = fract(wp), wi = floor(wp);
          wf = wf * wf * (3. - 2. * wf);
          float waveRip = mix(mix(mix(hash(wi + vec3(0,0,0)), hash(wi + vec3(1,0,0)), wf.x),
                                  mix(hash(wi + vec3(0,1,0)), hash(wi + vec3(1,1,0)), wf.x), wf.y),
                              mix(mix(hash(wi + vec3(0,0,1)), hash(wi + vec3(1,0,1)), wf.x),
                                  mix(hash(wi + vec3(0,1,1)), hash(wi + vec3(1,1,1)), wf.x), wf.y), wf.z);
          float crestFoam = smoothstep(.10, .42, dot(base, vec3(.28, .54, .18)));
          float waveGlint = (.28 + .72 * smoothstep(.24, .78, waveRip)) *
                            (.42 + 1.25 * wetSpec + 1.10 * crestFoam);
          float distFade = exp(-abs(t - length(toStrike)) * .28);
          hdr += flashTint * (strikePool * (.38 + .85 * ndl) +
                              (colAlign * 2.3 + broadAlign * .58) * distFade * waveGlint +
                              crestFoam * .36 * (.35 + .65 * broadAlign) +
                              impactFlare * .55);
        } else {
          // Crisp wet canopy/rock/hull flash illumination & smooth glossy wet-sheen lift.
          vec3 surfRef = max(base, vec3(.032, .040, .056));
          float surfLit = smoothstep(.02, .24, dot(base, vec3(.28, .56, .16)));
          hdr += flashTint * surfRef * strikePool * (2.35 * (.32 + .68 * ndl)) +
                 flashTint * vec3(.78, .88, 1.12) * (wetSpec * (.18 + .55 * surfLit) * (.25 + .75 * strikePool) +
                                                     impactFlare * .45);
        }
      }
      // Tight atmospheric scatter halo around the lightning channel in pouring rain.
      if (extremeWeather.z > .001) {
        vec3 midCol = mix(extremeFocusKm.xyz, extremeStrikeKm.xyz, .48) - eyeKm;
        float midLen = max(.05, length(midCol));
        float align = max(0., dot(ray, midCol / midLen));
        float mistHalo = pow(align, 28.) * (.26 + .74 * (1. - exp(-min(t, midLen) * .85)));
        hdr += vec3(.12, .16, .42) * extremeWeather.z * mistHalo * (.70 + .30 * gustNoise);
      }
    } else if (extremeWeather.x < 2.5) {
      // Alpine blizzard: physically plausible cold slate-blue/silver Mie overcast
      // scatter + turbulent wind-sheared snow squall curtains that preserve dramatic
      // dark obsidian basalt peak silhouettes and mountain ridge readability!
      float elevW = clamp(dot(ray, upE), -.35, 1.);
      float hdrLuma = dot(hdr, vec3(.28, .56, .16));
      // Cool desaturated alpine overcast lighting grade preserving dark basalt & snow relief.
      vec3 coldGrade = mix(hdr, vec3(hdrLuma) * vec3(.74, .86, 1.04), .46 * extI);
      hdr = mix(hdr, coldGrade * mix(1., .86, extI * smoothstep(.20, .78, hdrLuma)), extI);

      // Diagonal wind-sheared snow squall curtains (aperiodic rotated FBM).
      vec3 sqP = gustRot * vec3(ray.x * 7.2 + ray.y * 4.6, ray.z * 7.2 - ray.y * 2.8,
                                extremeWeather.w * .14 + ray.y * 2.1);
      vec3 sqF = fract(sqP), sqI = floor(sqP);
      sqF = sqF * sqF * (3. - 2. * sqF);
      float squall = mix(mix(mix(hash(sqI + vec3(0,0,0)), hash(sqI + vec3(1,0,0)), sqF.x),
                             mix(hash(sqI + vec3(0,1,0)), hash(sqI + vec3(1,1,0)), sqF.x), sqF.y),
                         mix(mix(hash(sqI + vec3(0,0,1)), hash(sqI + vec3(1,0,1)), sqF.x),
                             mix(hash(sqI + vec3(0,1,1)), hash(sqI + vec3(1,1,1)), sqF.x), sqF.y), sqF.z);
      float squallBand = smoothstep(.20, .82, .56 * squall + .44 * gustNoise);

      // Silhouette-preserving cold Mie scatter: dark basalt foreground/mid-field
      // cliffs & glacial water keep strong cinema contrast while distant ridges fade into snow squalls.
      float sunFwd = pow(max(0., dot(ray, sun)), 3.2);
      vec3 zenithSlate = vec3(.19, .27, .39);
      vec3 horizonMie = vec3(.56, .67, .80) * (1. + .16 * sunFwd);
      vec3 stormMieCol = mix(horizonMie, zenithSlate, smoothstep(.02, .42, elevW)) *
                         (.18 + .82 * dayE);
      if (hit) {
        float sigma = (0.062 + 0.115 * extI) * (.48 + .96 * squallBand);
        float nearKeep = smoothstep(.48, 2.25, t);
        float valleyFog = 1. - smoothstep(.02, .20, elevW);
        float mist = clamp((1. - exp(-t * sigma * (.72 + .46 * valleyFog))) * nearKeep, 0., .52);
        // Dark obsidian basalt crags retain strong silhouette contrast against cold Mie mist.
        float darkRockKeep = 1. - .46 * (1. - smoothstep(.02, .22, hdrLuma));
        hdr = mix(hdr, stormMieCol * (.90 + .18 * squallBand), mist * darkRockKeep);
      } else {
        // Dramatic brooding cold slate-blue/silver overcast sky framing dark peaks cleanly.
        float skyMix = extI * (.46 + .32 * (1. - smoothstep(.04, .36, elevW))) * (.80 + .28 * squallBand);
        hdr = mix(hdr, stormMieCol * (.94 + .18 * squallBand), clamp(skyMix, 0., .76));
      }
    } else {
      // Desert haboob sandstorm: keep open turquoise sky & towering sculpted haboob
      // wall 100% crisp and vivid (ZERO flat brown mud veil over sky or wall!).
      // Apply only subtle, ground-hugging warm dusty perspective on distant canyon terrain.
      float elevS = dot(ray, upE);
      float sunFwd = pow(max(0., dot(ray, sun)), 3.2);
      if (hit) {
        float lowBand = exp(-max(0., elevS + .02) * 5.2);
        float sigma = (0.07 + 0.14 * extI) * (.76 + .48 * gustNoise);
        float nearKeep = smoothstep(.38, 1.75, t);
        float dustVeil = clamp((1. - exp(-t * sigma)) * nearKeep * (.30 + .70 * lowBand), 0., .30);
        vec3 dustCol = vec3(.78, .50, .24) * (.20 + .80 * dayE) * (1. + .28 * sunFwd);
        hdr = mix(hdr, dustCol, dustVeil);
        hdr *= mix(vec3(1.), vec3(1.05, .97, .87), extI * .22 * dayE);
      } else if (cloud.a > .05) {
        // Crisp arid deep teal-turquoise high sky contrasting starkly with the
        // golden-amber backlit convective haboob turrets!
        float skyOpen = extI * dayE * cloud.a * smoothstep(-.01, .14, elevS);
        float sLum = max(.22, dot(hdr, vec3(.24, .56, .20)));
        vec3 haboobTealSky = vec3(sLum) * mix(vec3(.60, 1.04, 1.12), vec3(.40, .86, 1.00),
                                              smoothstep(.04, .32, elevS));
        hdr = mix(hdr, haboobTealSky, clamp(skyOpen * .64, 0., .64));
      }
    }
  }
  }
  float reactive=0.;
  if(hasMedium!=0){
    ivec2 pixel=ivec2(gl_FragCoord.xy);
    vec2 mask=preMask;
    vec2 stepUV=1./vec2(textureSize(mediumMask,0));
    vec2 g=vec2(textureLod(mediumMask,uv+vec2(stepUV.x,0),0.).g-mask.g,
                textureLod(mediumMask,uv+vec2(0,stepUV.y),0.).g-mask.g);
    float film=1.-smoothstep(1.,3.,abs(mask.g));
    // A fully dry frame skips the indirect fog dispatch. Only submerged
    // samples have a defined fog volume to blend into the air radiance.
    if(mask.r>0.){
      vec2 bent=clamp(uv+stepUV*2.*film*g/max(.001,length(g)),stepUV*.5,1.-stepUV*.5);
      float d=hit?min(256.,1000.*t):256.;
      vec4 optical=columnAt(normalize(eyeKm));
      vec3 through=bandRGB(reefThrough(d,waterDepth,optical));
      float slice=clamp(log2(max(.25,d)*4.)*.1,0.,1.);
      vec4 fog=textureLod(waterFog,vec3(uv,(.5+63.*slice)/64.),0.);
      // In-scattered light is emerald gold toward Snell's window and turns
      // teal sapphire toward the deep, the bed and the edges of the view.
      vec3 upW=normalize(eyeKm), dirW=normalize(ray);
      vec3 sunW=-refract(-sun,upW,1./1.333);
      float window=dot(sunW,sunW)>.25?smoothstep(.60,.985,dot(dirW,normalize(sunW))):0.;
      vec2 frame=(uv-.5)*vec2(stepUV.y/stepUV.x,1.);
      float rim=smoothstep(.28,.92,length(frame));
      // Water that already scatters blue (kelp shade, open shelf) keeps its hue.
      // Never tint deep abyssal (>110 m) ROV floodlight cones with shallow kelp/reef water color.
      float notAbyss=1.-smoothstep(95.,145.,waterDepth);
      float emerald=smoothstep(.55,.95,fog.g/max(fog.b,1e-5));
      float deepWater=clamp(.72*(1.-smoothstep(-.22,.58,dot(dirW,upW)))+.60*rim,0.,1.)*(1.-window)*emerald*notAbyss;
      float canyonMask=canyonShelf(upW);
      float kelpDepth=smoothstep(18.,32.,waterDepth)*(1.-canyonMask)*notAbyss;
      float reefClear=smoothstep(.6,2.8,waterDepth)*(1.-smoothstep(14.,22.,waterDepth))*(1.-canyonMask);
      vec3 windowTint=mix(vec3(1.04,1.08,1.00),vec3(.96,1.06,.86),kelpDepth);
      vec3 shadeTint=mix(vec3(.24,.60,1.22),vec3(.11,.42,.46),kelpDepth);
      fog.rgb*=mix(mix(vec3(1.),shadeTint,deepWater),windowTint,.64*window*notAbyss);
      // Deepen left-side open canyon abyss into natural deep marine teal-cobalt
      // to moody abyssal indigo while keeping near right sandy slope balanced.
      if(canyonMask>.001) {
        float openAbyss=smoothstep(13.,28.,d);
        float downAbyss=1.-smoothstep(-.45,.32,dot(dirW,upW));
        vec3 cobaltGrade=mix(vec3(.24,.64,.88),vec3(.11,.28,.62),downAbyss);
        fog.rgb*=mix(vec3(1.),cobaltGrade,canyonMask*openAbyss);
      }
      // Keep shallow sunlit reef crisp through 18 m so basalt arch & beams hold
      // strong contrast while distant arch portal glows warm sunlit gold to bright aqua.
      float nearClear=1.-smoothstep(10.,24.,d);
      fog.rgb*=mix(1.,mix(.72,.38,nearClear),reefClear);
      if(reefClear>.001) {
        float sunDay=smoothstep(-.08,.28,dot(upW,sun));
        // Deepen left/right peripheral teal water so central crepuscular shafts pop.
        float edgeDeep=smoothstep(.26,.78,abs(uv.x-.52))*(1.-smoothstep(.35,.85,uv.y));
        fog.rgb*=mix(vec3(1.),vec3(.48,.72,.82),edgeDeep*reefClear*.65);
        float farPortal=smoothstep(16.,36.,d)*(1.-smoothstep(.15,.34,abs(uv.x-.55)))*
                        smoothstep(.10,.44,1.-abs(uv.y-.52));
        float warmSide=smoothstep(.58,.46,uv.x);
        vec3 portalGlow=mix(vec3(.04,.42,.44),vec3(.36,.22,.05),warmSide*.80);
        fog.rgb+=portalGlow*farPortal*reefClear*(.14+.86*sunDay);
        // Gentle chromatic adaptation on shallow reef foreground sightlines so
        // golden-cream carbonate sand, amber corals & fish stay sunlit and warm.
        through=mix(through,pow(max(through,vec3(1e-4)),vec3(.74,.88,.97)),reefClear*nearClear*.58);
      }
      // Deepen distant kelp forest water into muted emerald-teal cathedral depth
      // while adding a crisp Snell sun-disc behind the canopy & soft downward shafts
      // (never washing out foreground kelp stipes, and zeroed past ~145 m).
      float kelpFar=smoothstep(6.,16.,d);
      fog.rgb*=mix(vec3(1.),vec3(.44,.70,.60),kelpDepth*kelpFar*(1.-.58*window));
      if(kelpDepth>.001 && dot(sunW,sunW)>.25) {
        vec3 sDir=normalize(sunW);
        float sunCos=max(0.,dot(dirW,sDir));
        float openWater=smoothstep(24.,48.,d);
        float sunDay=smoothstep(-.06,.28,dot(upW,sun));
        // Orthonormal cone basis around refracted sun for broad downward-fanning
        // canopy-dappled cathedral shafts (zero starburst wash over foreground kelp).
        vec3 sEast=normalize(cross(abs(sDir.z)<.9?vec3(0,0,1):vec3(0,1,0),sDir));
        vec3 sNorth=cross(sDir,sEast);
        vec2 ang=vec2(dot(dirW,sEast),dot(dirW,sNorth));
        float theta=atan(ang.y,ang.x);
        float rAngle=length(ang);
        float nRayA=textureLod(shapeNoise,vec3(cos(theta)*.85,sin(theta)*.85,ventClock*.010),0.).r;
        float nRayB=textureLod(shapeNoise,vec3(cos(theta*1.9+1.7)*1.35,sin(theta*1.9+1.7)*1.35,rAngle*.32+ventClock*.012),0.).g;
        float raySpoke=pow(smoothstep(.34,.82,.58*nRayA+.42*nRayB),1.65);
        float downCone=smoothstep(-.08,.36,dot(sDir,upW)-dot(dirW,upW));
        float rayCone=smoothstep(.45,.95,sunCos)*(1.-smoothstep(.95,.998,sunCos))*downCone;
        float sunDisc=pow(sunCos,110.)*.68+pow(sunCos,20.)*.10;
        vec3 discCol=vec3(.96,1.05,.92)*sunDisc*openWater;
        vec3 shaftCol=vec3(.24,.56,.46)*raySpoke*rayCone*smoothstep(12.,30.,d)*.16;
        fog.rgb+=(discCol+shaftCol)*kelpDepth*sunDay;
      }
      vec4 surface=textureLod(sceneColor,bent,0.);
      if(canyonMask>.001) {
        // Calm blown-out glare on the near sunlit right sandy slope so organic
        // caustic webs and dark basalt overhang reliefs hold crisp photographic contrast.
        float nearSlope=canyonMask*(1.-smoothstep(13.,28.,d));
        vec3 toned=surface.rgb/(vec3(1.)+surface.rgb*.56)*vec3(.96,.95,.90);
        surface.rgb=mix(surface.rgb,toned,nearSlope*.78);
      }
      vec3 water=fog.rgb+(hit?surface.rgb*through*fog.a:vec3(0));
      float abyss=smoothstep(120.,200.,waterDepth)*mask.r;
      if(abyss>0.){
        vec2 shimmer; float hotDistance, smokeDistance;
        float jitter=texelFetch(jitterTile,pixel & 63,0).r;
        vec4 smoke=ventColumns(ray,normalize(eyeKm),d,waterFog,uv,shimmer,hotDistance,smokeDistance,jitter);
        vec2 refracted=clamp(uv+shimmer,stepUV*.5,1.-stepUV*.5);
        if(dot(shimmer,shimmer)>0. &&
            depthKm(textureLod(sceneDepth,refracted,0.).r,cameraRay(refracted))*1000.>hotDistance)
          surface=textureLod(sceneColor,refracted,0.);
        vec3 localLight=surface.rgb*rovReturn(d,optical);
        // Sculpt smooth diagonal cool-white volumetric ROV floodlight beams cutting
        // from upper-left & upper-right corners using exponential step spacing and
        // physical front/behind depth splitting against smoker plumes (so distant
        // plumes veil softly inside the foreground beam instead of punching cutouts).
        vec3 rovFront=vec3(0.), rovBack=vec3(0.);
        if(abyssLamp>0.) {
          float marchEnd=min(d,19.5);
          float marchStart=.65;
          if(marchEnd>marchStart) {
            const int kSteps=20;
            float ratio=marchEnd/marchStart;
            for(int k=0;k<kSteps;++k) {
              float r0=marchStart*pow(ratio,float(k)/float(kSteps));
              float r1=marchStart*pow(ratio,float(k+1)/float(kSteps));
              float distM=mix(r0,r1,jitter);
              float ds=r1-r0;
              vec3 pW=ray*distM;
              float turb=.88+.24*textureLod(shapeNoise,pW*.12+vec3(0.,-ventClock*.025,0.),0.).r;
              float fall=exp(-.088*distM);
              vec3 stepScatter=vec3(0.);
              for(int arm=0;arm<2;++arm) {
                vec3 L;
                float E=spotBeam(arm,pW,L);
                if(E<=0.) continue;
                float align=dot(-L,lampAxis[arm]);
                float tight=smoothstep(.84,.988,align);
                float mu=dot(ray,L);
                float hg=.36+.64*(1.-.42*.42)/pow(max(.15,1.+.42*.42-2.*.42*mu),1.5);
                stepScatter+=vec3(.74,.88,.99)*(E*tight*tight*hg*turb*fall*ds*.0036);
              }
              if(distM<smokeDistance) rovFront+=stepScatter;
              else rovBack+=stepScatter;
            }
          }
        }
        // Pitch-black abyssal ink-indigo void behind the ROV floodlight scatter cones.
        vec3 abyssVoid=vec3(.0003,.0007,.0013);
        vec3 abyssScene=fog.rgb*.48+rovBack+(hit?localLight*clamp(fog.a,0.,1.):abyssVoid);
        water=mix(water,rovFront+smoke.rgb+smoke.a*abyssScene,abyss);
        reactive=max(reactive,1.-smoke.a+.25*step(1.e-10,dot(shimmer,shimmer)));
      }
      hdr=mix(hdr,water,mask.r);
    }
    hdr=hdr*(1.-.20*film)+vec3(.018,.028,.030)*film;
    reactive=max(reactive,max(film,step(200.,length(g))));
  } else if (waterDepth > 0.) {
    vec3 radial = normalize(eyeKm);
    vec4 column = columnAt(radial);
    float distM = hit ? min(256., t * 1000.) : 256.;
    float sunLit = mix(.08, 1., smoothstep(-.08, .28, dot(radial, sun)));
    vec3 deep = max(bandRGB(waterInscatter(waterDepth)), vec3(.012, .052, .058)) * sunLit;
    vec3 reach = hit ? bandRGB(transmission(distM, column.x, column.y)) : vec3(0.);
    // Apply Beer-Lambert absorption immediately for submerged tunnels and basins,
    // blending smoothly into teal/emerald water inscatter with sightline distance.
    float subFade = smoothstep(0., .18, waterDepth);
    vec3 absorbed = hdr * mix(vec3(1.), reach * vec3(.72, .94, 1.04), subFade);
    float fogMix = clamp(1. - exp(-distM * (.14 + .06 * column.x)), 0., .96) * subFade;
    hdr = mix(absorbed, deep, fogMix);
  }
  if(localFire>.008 && waterDepth<=0.) {
    // Front-to-back optical depth along the visible, near-ground air column.
    vec3 up=normalize(eyeKm);
    vec3 drift=normalize(cross(abs(up.z)<.98?vec3(0,0,1):vec3(1,0,0),up))*.55+up*1.25;
    float spanM=min(110.,t*1000.), tau=0.;
    for(int i=0;i<8;++i) {
      float along=spanM*(float(i)+.5)/8.;
      vec3 pos=1000.*eyeKm+ray*along;
      float height=ashClearance+dot(ray,up)*along;
      float wisp=fireNoise(pos*.11-drift*(ashClock*.11));
      float plume=smoothstep(.36,.76,fireNoise(pos*.043-drift*(ashClock*.043))+.18*(wisp-.5));
      tau+=(spanM/8.)*.023*localFire*plume*exp(-abs(height)*.045);
    }
    hdr=mix(hdr,vec3(.14,.119,.105)*(.55+.45*max(dot(up,sun),0.)),1.-exp(-tau));
  }
  if(ecoOverlayMode!=0 && hit) {
    vec3 direction=normalize(eyeKm+ray*t);
    SeasonPair s=sampleSeasonGrid(direction);
    vec3 ink; float level, contourMask=1.;
    if(ecoOverlayMode==1) {
      level=s.climate.x/10.;
      ink=mix(vec3(.060,.038,.30),vec3(.034,.50,.69),smoothstep(-32.,-4.,s.climate.x));
      ink=mix(ink,vec3(.045,.49,.22),smoothstep(-4.,15.,s.climate.x));
      ink=mix(ink,vec3(.93,.43,.047),smoothstep(15.,28.,s.climate.x));
      ink=mix(ink,vec3(.73,.067,.026),smoothstep(28.,43.,s.climate.x));
    } else if(ecoOverlayMode==2) {
      vec3 p=seasonFace(direction);
      vec4 province=textureLod(overlayProvinces,vec3(((p.xy*.5+.5)*384.+.5)/385.,p.z),0.);
      float shore=smoothstep(-3.,3.,province.r);
      float root=soilOverlay(direction,.28+.43*province.g-.14*province.b);
      level=root*5.+min(2.,s.climate.y)*2.;
      contourMask=shore;
      ink=mix(vec3(.76,.40,.105),vec3(.025,.43,.38),smoothstep(.1,.64,root));
      ink=mix(ink,vec3(.031,.16,.40),smoothstep(.64,1.,root));
      ink=mix(ink,vec3(.82,.92,.96),smoothstep(.015,.26,s.climate.y));
      ink=mix(vec3(.025,.12,.32),ink,shore);
    } else if(ecoOverlayMode==3) {
      vec3 p=seasonFace(direction);
      vec4 province=textureLod(overlayProvinces,vec3(((p.xy*.5+.5)*384.+.5)/385.,p.z),0.);
      float shore=smoothstep(-3.,3.,province.r);
      level=s.flora.x*6.;
      contourMask=shore;
      vec3 growth=mix(vec3(.49,.75,.075),vec3(.028,.48,.24),smoothstep(.38,.63,s.flora.y));
      growth=mix(growth,vec3(.92,.49,.07),smoothstep(.73,.92,s.flora.y));
      ink=mix(vec3(.040,.047,.062),growth,smoothstep(.025,.68,s.flora.x));
      // Plankton takes a separate marine ramp so the coastline stays legible.
      vec3 plankton=mix(vec3(.022,.055,.20),vec3(.06,.52,.62),smoothstep(.05,.70,s.flora.x));
      ink=mix(plankton,ink,shore);
    } else {
      vec3 p=seasonFace(direction);
      vec4 province=textureLod(overlayProvinces,vec3(((p.xy*.5+.5)*384.+.5)/385.,p.z),0.);
      SeasonPair life=sampleFieldGrid(direction,1);
      float land=ecoOverlayMode==4 ? (oceanPixel?0.:1.) : smoothstep(-3.,3.,province.r);
      ink=faunaInk(direction,life,land,ecoOverlayMode==5);
      level=0.; contourMask=0.;
    }
    if(ecoOverlayMode==3 || ecoOverlayMode==5) {
      vec4 burn=sampleFieldGrid(direction,3).climate;
      // Rotated octaves keep value-noise lattice squares out of the scar edge.
      const mat3 turn=mat3(.6526,.4879,-.5797,-.2479,.8605,.4451,.7160,-.1468,.6825);
      vec3 q=turn*direction;
      float grain=.64*fireNoise(q*762.)+.36*fireNoise(turn*q*1931.+vec3(17.3,-5.1,9.7));
      float scar=smoothstep(.015,.52,burn.y*(.72+.40*grain));
      float regrowth=smoothstep(4.,30.,burn.z)*scar*smoothstep(.03,.30,s.flora.x);
      ink=mix(ink,vec3(.027,.015,.012),scar);
      ink=mix(ink,vec3(.045,.65,.18),regrowth*s.flora.w);
      ink=mix(ink,vec3(1.9,.25,.029),smoothstep(.03,.54,burn.x)*(.63+.34*grain));
    }
    float width=max(.0001,fwidth(level));
    float line=contourMask*smoothstep(.0001,.002,width)*(1.-smoothstep(.3,1.4,abs(fract(level+.5)-.5)/width));
    // Keep slopes, coastline and weather legible beneath each field.
    float relief=.56+.46*sqrt(clamp(dot(base,vec3(.24,.64,.12)),0.,1.));
    hdr=mix(hdr,ink*relief*(1.-.31*line),.79);
  }
  hdr = max(vec3(0), hdr);
  ivec2 pxCoord = ivec2(gl_FragCoord.xy);
  float jA = texelFetch(jitterTile, pxCoord & 63, 0).r;
  float jB = texelFetch(jitterTile, (pxCoord + ivec2(23, 41)) & 63, 0).r;
  float triDither = jA - jB; // Zero-mean triangular blue-noise dither in [-1, 1]
  if (displayResolve != 0) {
    hdr *= .81;
    hdr = pow(clamp(hdr * (2.51 * hdr + .03) / (hdr * (2.43 * hdr + .59) + .14), 0., 1.),
              vec3(1. / 2.2));
    // Triangular blue-noise dither eliminates 8-bit sky gradient banding.
    hdr = clamp(hdr + triDither / 255., 0., 1.);
  } else {
    // Subtle sub-LSB blue-noise dither on open sky prevents 16F gradient banding
    // across smooth golden-hour and dusk horizon-to-zenith transitions.
    if (!hit && !fullUnderwater)
      hdr = max(vec3(0), hdr + max(hdr, vec3(.004)) * (triDither * .0014));
    // Explicit binary16 spacing makes framebuffer conversion identical for
    // the driver's first pipeline and its asynchronously optimized variant.
    hdr = min(hdr, vec3(65504.));
    ivec3 exponent;
    frexp(hdr, exponent);
    vec3 spacing = exp2(vec3(max(exponent - 11, ivec3(-24))));
    hdr = roundEven(hdr / spacing) * spacing;
  }
  color = vec4(hdr, 1.-reactive);
}
)GLSL";
inline constexpr char rainVertex[] = R"GLSL(#version 460 core
uniform vec3 forwardDir, rightVec, upVec;
uniform vec3 latticeEast, latticeNorth, latticeFall, eyeInLattice;
uniform float invX, invY, stormMode;
uniform vec3 spacingZ, fallPhase;
uniform ivec3 fallCells;
uniform vec2 cameraJitter;
out float opacity, eyeDepth;
out vec2 ribbon;
uint scramble(uint s) {
  s ^= s >> 16u;
  s *= 2246822519u;
  s ^= s >> 13u;
  s *= 3266489917u;
  return s ^ (s >> 16u);
}
float random(uint seed) { return float(scramble(seed) >> 8u) / 16777216.; }
void main() {
  int drop = gl_VertexID / 6, i = drop % (18 * 18 * 14), j = gl_VertexID % 6;
  ivec3 offset = ivec3(i % 18 - 9, (i / 18) % 18 - 9, i / 324 - 7);
  int layer = drop / (18 * 18 * 14);
  vec3 spacing = vec3(.66, .66, 1.) * spacingZ[layer];
  float shear = (.11 + .10 * stormMode) * float(layer - 1);
  vec3 fall = latticeFall + shear * latticeEast;
  // The lattice falls with the rain. Recycle integer cell IDs as drops leave
  // the local volume; moving the camera never drags the particles.
  vec3 eye = eyeInLattice;
  eye.x -= shear * eye.z;
  vec3 rel = eye / spacing - vec3(0, 0, fallPhase[layer]);
  ivec3 cell = ivec3(floor(rel)) + offset;
  ivec3 key = cell - ivec3(0, 0, fallCells[layer]);
  uint seed = uint(key.x) * 84361u ^ uint(key.y) * 18691u ^ uint(key.z) * 67741u ^
              uint(layer) * 83141u;
  vec3 local = (vec3(offset) - fract(rel) +
                vec3(random(seed), random(seed + 47u), random(seed + 369u))) *
               spacing;
  vec3 q = latticeEast * local.x + latticeNorth * local.y + fall * local.z;
  float distanceM = length(q), sizeM = spacingZ[layer];
  float len = (.12 + .17 * random(seed + 831u)) * sqrt(sizeM) * (1. + .65 * stormMode);
  if (stormMode > .001)
    len = min(len, .22 * distanceM);
  vec3 side = cross(fall, normalize(q + vec3(.00001)));
  side = side / max(length(side), .0001);
  ribbon =
      vec2((j == 0 || j == 3 || j == 5) ? -1. : 1., (j == 0 || j == 1 || j == 3) ? 0. : 1.);
  float widthM = mix(.0024 + .00058 * distanceM, .0014 + .00034 * distanceM, stormMode);
  q += side * ribbon.x * widthM + fall * (ribbon.y - .5) * len;
  eyeDepth = dot(q, forwardDir);
  float nearStart = mix(.35, 1.15, stormMode), nearEnd = mix(1.8, 2.7, stormMode);
  float nearFade = layer == 0 ? smoothstep(nearStart, nearEnd, distanceM)
                              : smoothstep(.75, 2.3, distanceM / sizeM);
  float gustCurtain = 1.;
  if (stormMode > .001) {
    // Aperiodic 3D gust curtains sweep organic sheets & lulls across supercell downpours.
    float wave = .5 + .5 * sin(dot(vec3(key), vec3(.17, .29, .09)) +
                               1.6 * sin(dot(vec3(key), vec3(.06, -.13, .19))));
    gustCurtain = mix(1., .32 + 1.05 * wave, stormMode);
  }
  opacity = nearFade * (1. - smoothstep(4., 6.4, distanceM / sizeM)) *
            (.42 - .085 * float(layer)) * (.6 + .4 * random(seed + 29u)) *
            gustCurtain * mix(1., .62, stormMode);
  gl_Position = vec4(dot(q, rightVec) * invX, dot(q, upVec) * invY, 0., eyeDepth);
  gl_Position.xy += cameraJitter * eyeDepth;
}
)GLSL";
inline constexpr char rainFragment[] = R"GLSL(#version 460 core
uniform sampler2D sceneDepth;
uniform vec2 viewport;
uniform float nearM, farM, strength, stormMode;
uniform int hasMedium;
layout(binding=20) uniform sampler2D mediumMask;
uniform int reversedZ;
uniform vec3 tint;
in float opacity, eyeDepth;
in vec2 ribbon;
out vec4 color;
void main() {
  float d = texture(sceneDepth, gl_FragCoord.xy / viewport).r;
  float z =
      reversedZ != 0 ? nearM / max(1e-12, d) : nearM * farM / ((1. - d) * farM + d * nearM);
  if ((hasMedium!=0 && texelFetch(mediumMask,ivec2(gl_FragCoord.xy),0).r>.001) || eyeDepth > z)
    discard;
  float across = mix(1. - smoothstep(.2, 1., abs(ribbon.x)),
                     exp(-3.6 * ribbon.x * ribbon.x) * (1. - smoothstep(.35, 1., abs(ribbon.x))),
                     stormMode);
  float alpha = opacity * strength * across *
                smoothstep(0., .22, ribbon.y) * (1. - smoothstep(.72, 1., ribbon.y));
  color = vec4(tint, alpha);
}
)GLSL";
} // namespace planet
