#pragma once
#include "planet_frame.hpp"

namespace planet {
// Gust fronts cross the eastern side of the dune sea. Each starts with a
// brief gust, entrains sand for about an hour, then loses its available fines.
// The bearing and source shift between events without moving a live front.
struct DustFront {
  V3 center, wind;
  float strength;
};
inline DustFront dustFront(double seconds) {
  constexpr double cycle = 8700., lifetime = 5200.;
  double event = std::floor((seconds + 2700.) / cycle);
  double age = seconds + 2700. - event * cycle;
  double lon = 2.59 + .12 * std::sin(event * 2.17);
  double lat = .55 + .043 * std::sin(event * 1.49 + .40);
  Axis origin{std::cos(lat) * std::cos(lon), std::cos(lat) * std::sin(lon),
              std::sin(lat)};
  Axis east = normalized(wedge({0, 0, 1}, origin));
  Axis north = wedge(origin, east);
  double bearing = -.25 + .29 * std::cos(event * 1.07 + .51);
  Axis along = east * std::cos(bearing) + north * std::sin(bearing);
  double t = std::min(age, lifetime);
  double angle = (19. * t + 3200. * (1. - std::exp(-t / 900.))) / radius;
  Axis center = origin * std::cos(angle) + along * std::sin(angle);
  Axis wind = along * std::cos(angle) - origin * std::sin(angle);
  double gust = 1. - std::exp(-age / 420.);
  double fallout = std::clamp((lifetime - age) / 1700., 0., 1.);
  return {center.render(), wind.render(),
          float(gust * fallout * fallout * (3. - 2. * fallout))};
}

// Strength of the moving nose at a local site. Used both by surface wind
// loading and by the near-ground grains lifted ahead of the wall.
inline float localDustStrength(const DustFront &front, V3 up, float altitudeKm) {
  if (dot(up, front.center) <= .98f)
    return 0.f;
  const float radiusKm = float(radius * .001);
  float across = dot(up, cross(front.center, front.wind)) * radiusKm;
  float along = dot(up, front.wind) * radiusKm + .0036f * across * across;
  return front.strength *
         std::exp(-across * across / 2400.f - std::abs(along) / 15.f -
                  altitudeKm / 2.8f);
}

// Elliptical rolling cells form the advancing nose. A narrower saltation
// layer runs ahead along the ground, while fines settle in the trailing wake.
inline constexpr char dustFieldGLSL[] = R"GLSL(
float dustDensity(vec3 p, float h) {
  if (dustHead.w < .001 || h > 7.5)
    return 0.;
  vec3 n = normalize(p);
  if (dot(n, dustHead.xyz) < .981)
    return 0.;
  float across = dot(n, cross(dustHead.xyz, dustWind)) * R;
  float span = 1. - smoothstep(42., 67., abs(across));
  float x = 4.4 + dot(n, dustWind) * R + .0036 * across * across - 1.1 * sin(.16 * across);
  if (x > 19. || x < -77. || span <= 0.)
    return 0.;
  vec4 province = hasClimate != 0 ? climate(n) : vec4(240., 0., 1., 0.);
  float z = max(0., h - max(0., province.x * .001));
  if (extremeWeather.y > .0001 && extremeWeather.x > 2.5) {
    // Cinema AAA Haboob convective dust front: zero periodic sine ripples —
    // multi-scale rotated 3D domain-warped Worley/FBM convective cauliflower
    // domes, plush rounded overhanging knuckles, and brooding silt curtains.
    vec3 pLocal = vec3(x * .038, across * .042, z * .078);
    vec3 wWarp = textureLod(shapeNoise, parcelTurn * pLocal * .72 + vec3(.19, .43, .67), .4).rgb - .48;
    vec3 qMacro = parcelTurn * pLocal + .24 * wWarp + vec3(0., 0., -rollTime * .05);
    vec4 macroBillow = textureLod(shapeNoise, qMacro * 1.05, .3);
    vec4 midLobes = textureLod(shapeNoise, parcelTurn2 * pLocal * 1.85 + .18 * (macroBillow.gba - .48), .4);
    vec3 curlV = textureLod(detailNoise, parcelTurn * pLocal * 2.10 + .16 * wWarp + vec3(0., rollTime * .03, 0.), .6).rgb - .48;

    // Towering plush convective cauliflower domes with dramatic deep saddle
    // undulations (cohesive smooth Worley domes so zero detached wispy fragments
    // float above the main billowing haboob crest).
    float domeSwell = smoothstep(.18, .80, .58 * macroBillow.r + .32 * macroBillow.g + .10 * midLobes.g);
    float cauli = smoothstep(.18, .76, .54 * midLobes.g + .28 * midLobes.b + .18 * macroBillow.b + .06 * curlV.y);
    float height = 1.32 + 2.55 * domeSwell + .78 * cauli + .24 * (macroBillow.a - .45);
    float yNorm = clamp(z / max(.45, height), 0., 1.4);

    // Sculpted overhanging density-current nose (plump billowing forward roll
    // at mid-upper head, undercutting gently into churning outflow at ground).
    float noseBulge = 1.48 * sin(min(1., yNorm) * 2.80) * (.62 + .58 * domeSwell);
    float edge = 2.55 + 2.25 * (macroBillow.r - .45) + 1.35 * (midLobes.g - .45) +
                 noseBulge + .65 * cauli * (.42 + .58 * yNorm) + .10 * curlV.x;

    // Cohesive, softly feathered billowing cauliflower silhouette.
    float frontMask = 1. - smoothstep(edge - .68, edge + .32, x);
    float topMask = 1. - smoothstep(height - .64, height + .14, z);
    float bodyCore = frontMask * topMask * exp(-max(0., 2.2 - x) * .11);
    float puff = (.72 + .46 * cauli + .10 * curlV.z) * smoothstep(0., .16, frontMask * topMask);

    // Dense rolling convective wake behind the leading nose.
    float wake = (1. - smoothstep(-1.5, 1.5, x)) *
                 exp(min(0., x) / 30. - z / (.75 + .65 * macroBillow.r));

    // Low-altitude wind-whipped turbulent outflow toe & silt veil ahead of nose.
    float ahead = max(0., x - edge + .55);
    float toe = exp(-ahead / 2.6) * (1. - smoothstep(6.5, 11.5, ahead));
    float silt = textureLod(detailNoise, parcelTurn * vec3(.024 * x, .24 * across, .52 * z) + .22 * wWarp, .3).r;
    float streamer = smoothstep(.26, .72, silt + .34 * (midLobes.b - .45));
    float sand = toe * (.16 + 1.15 * streamer) * exp(-z / (.09 + .22 * streamer));
    float fines = .024 * exp(-ahead / 4.8 - z / .40) * (1. - smoothstep(6.5, 11., ahead));

    return dustHead.w * span * (.66 + .34 * province.b) *
           ((4.15 + 2.95 * domeSwell) * bodyCore * puff + .54 * wake + sand + fines);
  }
  float roll = .5 + .5 * cos(.72 * across + 1.05 * sin(.33 * across) + rollTime);
  vec3 cell = vec3(.056 * x, .064 * across, .112 * z);
  vec3 noise = textureLod(shapeNoise, cell + vec3(.17, .35, .57), 0.).rgb;
  float eddy = textureLod(shapeNoise, cell * 2.45 + .30 * noise + sin(rollTime) * .015, 0.).g;
  vec3 swirl = vec3(.108 * x, .132 * across, .178 * z);
  vec3 curl = textureLod(detailNoise, cell * 1.92 + sin(rollTime) * .017, 0.).rgb - .45;
  vec4 lobes = textureLod(shapeNoise, swirl + .28 * curl + noise.rgb * .15, 0.);
  float fineBillow = textureLod(detailNoise, swirl * 2.15 + .22 * lobes.rgb, 0.).r;
  float turrets = .50 * lobes.g + .28 * lobes.b + .14 * lobes.a + .08 * fineBillow;
  // Convective cauliflower billows tower dramatically behind the canyon walls
  // with deep sculpted lobes and clean contrast against the upper teal sky.
  float billow = smoothstep(.18, .66, turrets + .54 * curl.y + .32 * (fineBillow - .45));
  // A wall one to three kilometres tall leaves open teal sky above its
  // turrets from the canyon floor, with deep sculpted cauliflower lobes along
  // both the advancing lower nose and upper boiling crests.
  float height = .70 * (1.35 + 1.55 * billow + .76 * roll + .82 * (noise.r - .5) + .52 * eddy + 1.05 * turrets);
  float crest = 1.55 + 1.55 * roll + 2.6 * (noise.r - .5);
  float edge = crest + 1.55 * sin(2.85 * z / max(.3, height)) + 2.25 * (eddy - .42) +
               .52 * sin(2.1 * across + 2.7 * z);
  edge += 3.85 * (turrets - .40) + 1.25 * billow * sin(2.8 * z / max(.3, height));
  float head = (1. - smoothstep(edge - .26, edge + .20, x)) *
               (1. - smoothstep(height - .24, height + .06, z)) *
               exp(-max(0., crest - x) * .16);
  float wake =
      (1. - smoothstep(-2., .5, x)) * exp(min(0., x) / 28. - z / (.58 + .52 * noise.r));
  float stripes =
      textureLod(detailNoise, vec3(.019 * x, .34 * across, .8 * z) + sin(rollTime) * .031, 0.)
          .r;
  // The turbulent toe spreads downwind of the nose. Its dense streamers give
  // way to suspended fines that reach the lower slopes of the next mesas.
  float ahead = max(0., x - crest);
  float toe = exp(-ahead / 3.1) * (1. - smoothstep(8., 13., ahead));
  float streamer = smoothstep(.23, .68, stripes + .46 * (eddy - .4));
  float sand = toe * (.20 + 1.45 * streamer) * exp(-z / (.10 + .24 * streamer));
  float fines = .052 * exp(-ahead / 6.2 - z / .55) * (1. - smoothstep(8., 14., ahead));
  return dustHead.w * span * (.52 + .48 * province.b) *
         ((3.20 + 2.60 * noise.g + 1.25 * billow) * head + .48 * wake + sand + fines);
}
)GLSL";
} // namespace planet
