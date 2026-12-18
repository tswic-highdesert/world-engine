#pragma once
#include "planet_render_state.hpp"
#include "planet_weather_model.hpp"
#include <algorithm>
#include <cmath>

namespace planet {

// Smooth Hermite interpolation supporting both ascending and descending edges.
inline float nightSmoothstep(float edge0, float edge1, float x) {
  if (edge0 == edge1)
    return x < edge0 ? 0.f : 1.f;
  float t = std::clamp((x - edge0) / (edge1 - edge0), 0.f, 1.f);
  return t * t * (3.f - 2.f * t);
}

// Strict nocturnal gating factor: identically 0 for sunElevation >= 0.06 so
// daytime frames remain bit-identical to origin/main, rising smoothly to 1 at
// astronomical dusk (sunElevation <= -0.10).
inline float nightWeightFromSunElev(float sunElev) {
  return nightSmoothstep(0.06f, -0.10f, sunElev);
}

// Polar aurora latitude gate: strictly 0 for |latitude| <= 42 deg
// (sin(42 deg) = 0.6691306), ramping smoothly to 1 over Highlands (43.7 deg)
// and Northern Woodland (44.4 deg) through the poles.
inline constexpr float kAuroraMinSinLat = 0.6691306f; // sin(42 deg)

inline float auroraLatitudeGate(float absSinLat) {
  return nightSmoothstep(kAuroraMinSinLat, 0.692f, std::abs(absSinLat));
}

inline float auroraWeight(float sunElev, float absSinLat) {
  return nightWeightFromSunElev(sunElev) * auroraLatitudeGate(absSinLat);
}

// Perceptual rod-adapted (scotopic) gain for physical lunar irradiance so
// full/gibbous moonlight sculpts nocturnal terrain clearly under AgX tone
// mapping while remaining strictly monotonic in ephemeris phase & solid angle.
inline float scotopicMoonGain(float moonIrradiance) {
  if (moonIrradiance <= 0.f)
    return 0.f;
  constexpr float kRefFullMoon = 5.5e-6f;
  float ratio = std::clamp(moonIrradiance / kRefFullMoon, 0.f, 3.0f);
  return 0.074f * std::pow(ratio, 0.58f);
}

// Directional silver-blue moonlight for nocturnal surface shading, strictly
// gated by nightWeight so daytime surfaces receive zero nocturnal boost.
inline V3 scotopicMoonLight(const RenderFrame &frame, V3 moonDir,
                            float moonIrradiance) {
  V3 up = unit(frame.eye);
  float nw = nightWeightFromSunElev(dot(up, frame.sun));
  if (nw <= 0.f || moonIrradiance <= 0.f)
    return {};
  float moonElev = dot(up, moonDir);
  float aboveHorizon = nightSmoothstep(-0.02f, 0.06f, moonElev);
  if (aboveHorizon <= 0.f)
    return {};
  float heightKm =
      std::max(0.f, (std::sqrt(dot(frame.eye, frame.eye)) - radius) * .001f);
  V3 tau = AirColumn::sunlightDepth(heightKm, moonElev);
  // Purkinje-shifted cool silver-blue moonlight; near the horizon atmospheric
  // extinction still dims and warms the beam naturally.
  V3 transmit{std::exp(-tau.x * 0.62f), std::exp(-tau.y * 0.62f),
              std::exp(-tau.z * 0.62f)};
  float gain = scotopicMoonGain(moonIrradiance) * nw * aboveHorizon;
  return V3{0.62f * transmit.x, 0.78f * transmit.y, 1.12f * transmit.z} * gain;
}

// Hemisphere nocturnal sky ambient bounce (starlight + silver-blue lunar sky
// scatter + subtle emerald-violet aurora ground glow at |lat| > 42 deg).
// Strictly zero during daytime (sunElev >= 0.06).
inline V3 nocturnalSkyBounce(const RenderFrame &frame) {
  V3 up = unit(frame.eye);
  float nw = nightWeightFromSunElev(dot(up, frame.sun));
  if (nw <= 0.f)
    return {};
  float moonGain = scotopicMoonGain(frame.moonIrradiance) +
                   scotopicMoonGain(frame.moon2Irradiance);
  float aurora = auroraLatitudeGate(std::abs(up.z));
  // Deep velvety midnight-indigo shadow floor + sculptural moonlit sky scatter
  // so night stays unmistakably dark while preserving clear terrain form.
  V3 starFloor = V3{0.0018f, 0.0032f, 0.0068f};
  V3 lunarSky = V3{0.036f, 0.056f, 0.098f} * moonGain;
  V3 auroraSky = V3{0.0035f, 0.021f, 0.013f} * aurora;
  return (starFloor + lunarSky + auroraSky) * nw;
}

// Survey Bike & Human headlamp / flashlight cone shader library.
// Early-outs at zero cost whenever intensity <= 0 (including all daytime).
inline constexpr char headlampGLSL[] = R"GLSL(
uniform vec4 headlampPosRange;     // xyz = eye-relative origin (m), w = max range (m)
uniform vec4 headlampDirIntensity; // xyz = unit world beam dir, w = intensity (0 in day)
uniform vec4 headlampColorCone;    // rgb = LED tint, w = outerCos

vec3 headlampSurface(vec3 rel, vec3 n, vec3 view, vec3 albedo, float roughness, vec3 f0) {
  float intensity = headlampDirIntensity.w;
  if (intensity <= 0.) return vec3(0.);
  vec3 toLamp = headlampPosRange.xyz - rel;
  float dist = length(toLamp);
  float maxRange = max(headlampPosRange.w, 1.);
  if (dist > maxRange || dist < .05) return vec3(0.);
  vec3 L = toLamp / dist;
  float mu = dot(-L, headlampDirIntensity.xyz);
  float outerCos = headlampColorCone.w;
  if (mu <= outerCos) return vec3(0.);
  float midCos = mix(outerCos, 1., .46);
  float innerCos = mix(outerCos, 1., .86);
  float spill = smoothstep(outerCos, midCos, mu);
  float core = smoothstep(midCos, innerCos, mu);
  float cone = .28 * spill * spill + .92 * core * core;
  float rangeFade = 1. - smoothstep(maxRange * .58, maxRange, dist);
  float atten = intensity * cone * rangeFade * (16.5 / (4.2 + .078 * dist * dist));
  float NoL = max(dot(n, L), 0.);
  float NoV = clamp(dot(n, view), 1e-4, 1.);
  vec3 H = normalize(L + view);
  float NoH = max(dot(n, H), 0.);
  float VoH = max(dot(view, H), 0.);
  float alpha = max(roughness * roughness, .006);
  float a2 = alpha * alpha;
  float denom = (NoH * a2 - NoH) * NoH + 1.;
  float ndf = a2 / max(denom * denom, 1e-5);
  float visV = NoL * sqrt(NoV * NoV * (1. - a2) + a2);
  float visL = NoV * sqrt(NoL * NoL * (1. - a2) + a2);
  float vis = .5 / max(visV + visL, 1e-5);
  vec3 F = f0 + (1. - f0) * pow(1. - VoH, 5.);
  vec3 spec = F * ndf * vis;
  vec3 direct = (albedo * (1. - F) + spec) * NoL;
  // Soft grazing scatter bounce inside the illuminated pool so rocks & foliage
  // keep grounded shadow-edge texture without harsh black cutouts.
  vec3 fill = albedo * (.065 * (.35 + .65 * max(dot(n, L) + .35, 0.)));
  return headlampColorCone.rgb * atten * (direct + fill);
}
)GLSL";

// Volumetric headlamp air-cone & subtle emitter glow for weatherResolve.
inline constexpr char headlampVolumeGLSL[] = R"GLSL(
uniform vec4 headlampPosRange;     // xyz = eye-relative origin (m), w = max range (m)
uniform vec4 headlampDirIntensity; // xyz = unit world beam dir, w = intensity
uniform vec4 headlampColorCone;    // rgb = LED tint, w = outerCos

vec3 headlampAirCone(vec3 ray, float stopM, float jitter) {
  float intensity = headlampDirIntensity.w;
  if (intensity <= 0.) return vec3(0.);
  vec3 origin = headlampPosRange.xyz;
  vec3 dir = headlampDirIntensity.xyz;
  float maxRange = max(headlampPosRange.w, 1.);
  float outerCos = headlampColorCone.w;
  float midCos = mix(outerCos, 1., .52);
  // Bracket the camera ray around the beam volume to concentrate steps where
  // the sightline passes through the cone.
  float proj = dot(origin, ray);
  float marchStart = max(.25, proj - 2.5);
  float marchEnd = min(stopM, max(proj + maxRange * .95, maxRange));
  vec3 L = vec3(0.);
  if (marchEnd > marchStart) {
    const int steps = 16;
    float ds = (marchEnd - marchStart) / float(steps);
    float cosPhase = dot(ray, dir);
    // Forward + gentle side Mie scattering inside dusty/humid night air.
    float phase = .32 + .68 * (.25 + .75 * pow(max(0., .5 + .5 * cosPhase), 2.5));
    for (int i = 0; i < steps; ++i) {
      float t = marchStart + (float(i) + jitter) * ds;
      vec3 p = ray * t;
      vec3 v = p - origin;
      float d = length(v);
      if (d < .15 || d > maxRange) continue;
      float mu = dot(v / d, dir);
      if (mu <= outerCos) continue;
      float radial = smoothstep(outerCos, midCos, mu);
      float core = smoothstep(midCos, mix(outerCos, 1., .90), mu);
      float beam = (.30 * radial * radial + .70 * core * core);
      float atten = (1. - smoothstep(maxRange * .50, maxRange, d)) / (1.8 + .14 * d * d);
      L += headlampColorCone.rgb * (intensity * beam * atten * phase * .068 * ds);
    }
  }
  // Subtle crisp headlamp emitter lens bloom when visible from in front / side.
  if (proj > .2 && proj < stopM + .25) {
    vec3 perp = origin - ray * proj;
    float perpDist = length(perp);
    float facing = smoothstep(-.25, .65, dot(-ray, dir));
    float lensGlow = exp(-perpDist * perpDist / (.018 + .0004 * proj * proj));
    float halo = exp(-perpDist / (.18 + .025 * proj)) * .16;
    L += headlampColorCone.rgb * intensity * (.35 + .65 * facing) * (1.8 * lensGlow + halo) /
         (1. + .04 * proj * proj);
  }
  return L;
}
)GLSL";

// Physical Night Sky Dome: multi-scale rotated non-repeating starfield with
// Planckian O/B/A/F/G/K/M color temperatures + horizon scintillation twinkle,
// tilted domain-warped Milky Way galactic dust band with Great Rift, and
// volumetric high-latitude Polar Aurora Borealis curtains (|lat| > 42 deg).
inline constexpr char nightSkyDomeGLSL[] = R"GLSL(
uint skyHashU(uint x) {
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  return x ^ (x >> 16u);
}
float skyRand3(vec3 p) {
  uvec3 u = uvec3(ivec3(floor(p)));
  uint h = skyHashU(u.x * 73856093u ^ u.y * 19349663u ^ u.z * 83492791u);
  return float(h >> 8u) / 16777216.;
}
vec3 skyRand3v(vec3 p) {
  uvec3 u = uvec3(ivec3(floor(p)));
  uint h0 = skyHashU(u.x * 73856093u ^ u.y * 19349663u ^ u.z * 83492791u);
  uint h1 = skyHashU(h0 ^ 0x9e3779b9u);
  uint h2 = skyHashU(h1 ^ 0x85ebca6bu);
  return vec3(h0 >> 8u, h1 >> 8u, h2 >> 8u) / 16777216.;
}
float skyNoise3(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  f = f * f * (3. - 2. * f);
  float n000 = skyRand3(i + vec3(0, 0, 0));
  float n100 = skyRand3(i + vec3(1, 0, 0));
  float n010 = skyRand3(i + vec3(0, 1, 0));
  float n110 = skyRand3(i + vec3(1, 1, 0));
  float n001 = skyRand3(i + vec3(0, 0, 1));
  float n101 = skyRand3(i + vec3(1, 0, 1));
  float n011 = skyRand3(i + vec3(0, 1, 1));
  float n111 = skyRand3(i + vec3(1, 1, 1));
  return mix(mix(mix(n000, n100, f.x), mix(n010, n110, f.x), f.y),
             mix(mix(n001, n101, f.x), mix(n011, n111, f.x), f.y), f.z);
}
const mat3 skyRotA = mat3( .7418, -.5224,  .4205,
                           .5910,  .7945, -.1396,
                          -.3169,  .3095,  .8965);
const mat3 skyRotB = mat3( .3622,  .8245, -.4348,
                          -.8814,  .4557,  .1243,
                           .3033,  .3381,  .8909);
const mat3 skyRotC = mat3(-.5190,  .6722,  .5280,
                           .7641,  .1125,  .6352,
                           .3832,  .7318, -.5635);
float skyFbm3(vec3 p) {
  float v = 0., a = .52;
  for (int i = 0; i < 4; ++i) {
    v += a * skyNoise3(p);
    p = skyRotA * p * 2.09 + vec3(7.13, -3.71, 5.29);
    a *= .50;
  }
  return v;
}
float skyNoise2(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3. - 2. * f);
  float a = skyRand3(vec3(i, 13.));
  float b = skyRand3(vec3(i + vec2(1., 0.), 13.));
  float c = skyRand3(vec3(i + vec2(0., 1.), 13.));
  float d = skyRand3(vec3(i + vec2(1., 1.), 13.));
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}
const mat2 skyRot2 = mat2(.81915, -.57358, .57358, .81915);
float skyFbm2(vec2 p) {
  float v = 0., a = .52;
  for (int i = 0; i < 4; ++i) {
    v += a * skyNoise2(p);
    p = skyRot2 * p * 2.07 + vec2(11.3, -6.7);
    a *= .50;
  }
  return v;
}

// Realistic stellar spectral color temperature (O/B blue-white -> A/F white ->
// G yellow-white -> K/M warm orange-amber).
vec3 stellarTint(float bv) {
  vec3 cOB = vec3(.58, .77, 1.00);
  vec3 cAF = vec3(.93, .96, 1.00);
  vec3 cG  = vec3(1.00, .92, .76);
  vec3 cKM = vec3(1.00, .64, .38);
  vec3 c = mix(cOB, cAF, smoothstep(.00, .28, bv));
  c = mix(c, cG, smoothstep(.28, .68, bv));
  c = mix(c, cKM, smoothstep(.68, 1.00, bv));
  return c;
}

// Single non-repeating rotated star layer with crisp sub-pixel PSF, power-law
// brightness distribution, and atmospheric horizon twinkle.
vec3 starLayer(vec3 ray, mat3 rot, float freq, float threshold, float fluxScale,
               float pixelAngle, float elev, float clockTime, float haloBoost) {
  vec3 r = rot * ray;
  vec3 q = r * freq;
  vec3 cell = floor(q);
  vec3 f = fract(q) - .5;
  vec3 rnd = skyRand3v(cell + vec3(17., 43., 89.));
  float prob = skyRand3(cell + vec3(5., 11., 23.));
  if (prob < threshold) return vec3(0.);
  vec3 center = (rnd - .5) * .62;
  vec3 offset = f - center;
  // Project into tangent plane perpendicular to ray so spherical PSF is round
  // and invariant to cube-face angle.
  float radial = dot(offset, r);
  vec3 tangent = offset - r * radial;
  float dist2 = dot(tangent, tangent);
  float rad2 = radial * radial;
  // Crisp angular width calibrated to pixel footprint so stars stay sharp at 1080p.
  float cellPixel = max(pixelAngle * freq, .012);
  float coreW = clamp(cellPixel * .82, .022, .16);
  float core = exp(-dist2 / (coreW * coreW) - rad2 / (.14 * .14));
  // Power-law stellar magnitude distribution: most stars faint, few bright jewels.
  float rank = clamp((prob - threshold) / max(1. - threshold, 1e-4), 0., 1.);
  float mag = .14 + .86 * pow(rank, 2.8);
  // Soft halo only for the brightest hero stars.
  float halo = haloBoost * pow(rank, 5.) * exp(-dist2 / (coreW * coreW * 12.) - rad2 / (.18 * .18));
  // Subtle atmospheric scintillation near horizon (higher airmass -> stronger twinkle).
  float airmass = 1. / max(elev + .08, .08);
  float twinkleAmp = clamp((airmass - 1.) * .13, 0., .38) * smoothstep(-.01, .04, elev);
  float phase = clockTime * (2.6 + 3.4 * rnd.x) + rnd.y * 47.1 + rnd.z * 23.7;
  float twinkle = 1. + twinkleAmp * (.65 * sin(phase) + .35 * sin(phase * 1.73 + 2.1));
  vec3 tint = stellarTint(skyRand3(cell + vec3(131., 17., 61.)));
  // Chromatic scintillation nudges red/blue subtly near the horizon.
  tint *= mix(vec3(1.), vec3(1. + .12 * sin(phase + 1.1), 1., 1. - .12 * sin(phase + 1.1)), twinkleAmp);
  return tint * ((core + halo) * mag * fluxScale * twinkle);
}

// Rich nocturnal starfield + soft tilted Milky Way band with dark Great Rift.
vec3 physicalNightSky(vec3 ray, vec3 up, float pixelAngle, float clockTime, float nightW) {
  float elev = dot(ray, up);
  // Tilted galactic plane orthogonal basis.
  const vec3 galN = normalize(vec3(.41, -.36, .84));
  const vec3 galU = normalize(cross(galN, vec3(0., 0., 1.)));
  const vec3 galV = cross(galN, galU);
  float galLat = dot(ray, galN);
  vec3 galDir = vec3(dot(ray, galU), dot(ray, galV), galLat);

  // Domain-warped non-repeating 3D FBM for galactic stellar clouds & Great Rift dust.
  vec3 warp = vec3(skyFbm3(galDir * 2.4 + vec3(1.7, 4.3, -2.1)),
                   skyFbm3(galDir * 2.4 + vec3(-5.1, 2.9, 6.4)),
                   skyFbm3(galDir * 2.4 + vec3(3.3, -4.8, 1.9))) - .5;
  float clouds = skyFbm3(galDir * 4.1 + warp * 1.25);
  float fineNeb = skyFbm3(galDir * 10.5 + warp * 1.8 + vec3(8.2, -3.4, 2.7));
  float riftNoise = skyFbm3(galDir * 5.8 + warp * 1.55 + vec3(-9.1, 4.2, -6.3));

  // Galactic band envelope + longitudinal core bulge.
  float bandBroad = exp(-galLat * galLat * 13.5);
  float bandCore  = exp(-galLat * galLat * 46.0);
  float coreAz = .55 + .45 * smoothstep(-.6, .85, dot(ray, normalize(galU * .72 + galV * .69)));
  float rift = smoothstep(.42, .68, riftNoise) * exp(-galLat * galLat * 95.0);
  float mwDensity = (bandBroad * (.38 + .82 * clouds) + bandCore * (.45 + .85 * fineNeb)) *
                    coreAz * (1. - .76 * rift);

  vec3 mwColor = mix(vec3(.34, .50, .86), vec3(.88, .86, .95), clamp(bandCore * 1.15, 0., 1.));
  mwColor = mix(mwColor, vec3(1.00, .82, .60), bandCore * smoothstep(.52, .95, coreAz) * .48);
  vec3 milkyWay = mwColor * (mwDensity * .030);

  // Three mutually rotated starfield scales (zero grid alignment!).
  // Faint dense star dust clusters naturally along the Milky Way plane.
  float mwBoost = clamp(bandBroad * .042, 0., .042);
  vec3 st = starLayer(ray, skyRotA, 138., .970, 1.95, pixelAngle, elev, clockTime, .20)
          + starLayer(ray, skyRotB, 285., .956 - .5 * mwBoost, .92, pixelAngle, elev, clockTime, .05)
          + starLayer(ray, skyRotC, 540., .940 - mwBoost, .44, pixelAngle, elev, clockTime, .0);

  // Deep velvety midnight-indigo sky dome floor so night reads crisp and dark
  // while stars, Milky Way, and polar aurora shine vividly.
  float zenithGrad = smoothstep(-.04, .62, elev);
  vec3 baseSky = mix(vec3(.0014, .0024, .0054), vec3(.0006, .0011, .0028), zenithGrad);
  return mix(vec3(.00052, .00074, .00115), baseSky, nightW) +
         milkyWay * mix(.35, 1., nightW) +
         st * mix(.65, 1., nightW);
}

// High-latitude volumetric Polar Aurora Borealis curtains (|lat| > 42 deg).
// Raymarched through a curved spherical ionospheric shell with non-repeating
// stereographic polar domain-warped ribbons, field-aligned vertical streamers,
// oxygen-emerald (557.7 nm) lower rims, and violet-magenta (630 nm) upper crowns.
vec3 polarAuroraRadiance(vec3 eyeKm, vec3 ray, vec3 up, float clockTime,
                         float nightW, float jitter) {
  if (nightW <= .001) return vec3(0.);
  float absLatSin = abs(up.z);
  float latGate = smoothstep(.6691306, .692, absLatSin);
  if (latGate <= .001) return vec3(0.);
  float elev = dot(ray, up);
  if (elev < -.01) return vec3(0.);

  // Curved ionospheric shell above the atmosphere (scaled to planet radius).
  float hBase = 18. * WORLD_HEIGHT_RATIO;
  float hTop  = 66. * WORLD_HEIGHT_RATIO;
  vec2 innerHit = sphere(eyeKm, ray, R + hBase);
  vec2 outerHit = sphere(eyeKm, ray, R + hTop);
  if (outerHit.y <= 0.) return vec3(0.);
  float rEye = length(eyeKm);
  float t0 = rEye < R + hBase ? max(0., innerHit.y) : max(0., outerHit.x);
  float t1 = outerHit.y;
  if (rEye > R + hBase && innerHit.x > 0.) t1 = min(t1, innerHit.x);
  if (t1 <= t0) return vec3(0.);
  // Cap extreme horizon paths so step spacing stays crisp and clean.
  t1 = min(t1, t0 + 380. * WORLD_HEIGHT_RATIO);

  const int steps = 24;
  float ds = (t1 - t0) / float(steps);
  float tAnim = clockTime * .045;
  vec3 acc = vec3(0.);

  for (int i = 0; i < steps; ++i) {
    float t = t0 + (float(i) + jitter) * ds;
    vec3 p = eyeKm + ray * t;
    float rP = length(p);
    float alt = clamp((rP - R - hBase) / max(hTop - hBase, 1.), 0., 1.);
    vec3 pn = p / rP;

    // Gate shell points softly by polar auroral oval (strongest from 42 deg to 82 deg).
    float pLatSin = abs(pn.z);
    float oval = smoothstep(.60, .70, pLatSin) * (1. - smoothstep(.96, .998, pLatSin));
    if (oval <= .001) continue;

    // Conformal stereographic projection around the active magnetic pole:
    // completely free of longitude seams, UV wraps, or polar pinching!
    vec2 m = pn.xy / (pLatSin + .36);
    vec2 flowA = vec2(tAnim * .42, -tAnim * .29);
    vec2 flowB = vec2(-tAnim * .31, tAnim * .53);

    // Multi-octave rotated domain warp creates sinuous folded magnetic curtains.
    vec2 q = m * 2.8;
    vec2 warp1 = vec2(skyFbm2(q + flowA + vec2(1.4, -3.2)),
                      skyFbm2(q - flowB + vec2(-4.7, 2.6))) - .5;
    vec2 warp2 = vec2(skyFbm2(q * 1.85 + warp1 * 2.3 + flowB * 1.4),
                      skyFbm2(q * 1.85 + warp1 * 2.3 - flowA * 1.3 + vec2(5.1, -1.9))) - .5;
    vec2 wm = m + warp1 * .36 + warp2 * .15;

    // Two interwoven, razor-sculpted ribbon curtains broken by broad organic
    // envelopes so crisp dark starry Milky Way sky shines between the ribbons
    // and zero repeating rings or grid cells ever appear.
    float env1 = smoothstep(.34, .74, skyFbm2(wm * 2.1 + flowA * .7 + vec2(3.1, -2.4)));
    float env2 = smoothstep(.38, .76, skyFbm2(skyRot2 * wm * 2.6 - flowB * .8 + vec2(-5.2, 4.1)));

    float fold1 = skyFbm2(wm * 3.8 + vec2(tAnim * .55, -tAnim * .42)) - .51;
    float ribbon1 = pow(clamp(1. - abs(fold1) * 9.8, 0., 1.), 2.7) * env1;

    float fold2 = skyFbm2(skyRot2 * wm * 5.0 + warp1 * 1.35 + vec2(-tAnim * .62, tAnim * .48) + vec2(9.3, -4.1)) - .49;
    float ribbon2 = pow(clamp(1. - abs(fold2) * 11.2, 0., 1.), 2.9) * env2;

    // Distinct vertical magnetic-field-aligned shimmer rays streaming upward.
    vec2 rayCoord = wm * 19.0 + vec2(tAnim * 1.2, -tAnim * .85) + alt * .10 * normalize(wm + vec2(1e-4));
    float raysA = skyFbm2(rayCoord * vec2(1.8, 1.1) + warp1 * 2.8);
    float raysB = skyFbm2(skyRot2 * rayCoord * 3.1 - vec2(tAnim * 1.7, tAnim * .9));
    float striations = .16 + 1.45 * pow(smoothstep(.26, .80, .58 * raysA + .42 * raysB), 1.55);

    float curtain = (ribbon1 + .85 * ribbon2) * striations * oval;
    if (curtain <= .002) continue;

    // Vertical profile: razor-crisp lower rim where precipitating electrons stop,
    // tall gossamer upward streamers fading gracefully into the starry crown.
    float bottomEdge = smoothstep(0., .10, alt);
    float upperFade  = pow(1. - alt, .92);
    float density = curtain * bottomEdge * upperFade;

    // Physical auroral emission spectrum:
    //   - Lower rim (alt 0.05..0.28): Oxygen 557.7 nm vibrant emerald-green
    //   - Mid transition (alt 0.25..0.46): Luminous aqua-cyan
    //   - Upper crown (alt 0.36..0.95): Oxygen 630.0 nm rich violet-magenta streamers
    vec3 emerald  = vec3(.06, 1.00, .44);
    vec3 cyanCore = vec3(.14, .92, .76);
    vec3 violet   = vec3(.68, .14, .98);
    vec3 magenta  = vec3(.96, .16, .64);

    float lowerBand = exp(-pow((alt - .13) / .11, 2.));
    float upperBand = smoothstep(.20, .64, alt);
    vec3 spectrum = mix(emerald, cyanCore, smoothstep(.14, .32, alt) * (1. - upperBand));
    spectrum = mix(spectrum, mix(violet, magenta, smoothstep(.42, .86, alt)), upperBand);
    // Crisp bright emerald excitation along the lower fold + luminous violet upper tip.
    spectrum += emerald * (.72 * lowerBand * max(ribbon1, .75 * ribbon2));
    spectrum += magenta * (.38 * upperBand * (1. - alt) * max(ribbon1, ribbon2));

    acc += spectrum * (density * (ds / (115. * WORLD_HEIGHT_RATIO)));
  }

  float horizonFade = smoothstep(.005, .10, elev);
  return acc * (nightW * latGate * horizonFade * 4.4);
}
)GLSL";

} // namespace planet
