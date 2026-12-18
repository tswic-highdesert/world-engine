#pragma once
#include "stochastic_material.hpp"
#include <string>
namespace watershed {
constexpr char skyVertex[] = R"GLSL(#version 330 core
out vec2 screen;
void main() {
  screen = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2. - 1.;
  gl_Position = vec4(screen, 1., 1.);
}
)GLSL";
constexpr char weatherField[] = R"GLSL(
// Star in the east, up, north frame of the fragment. On the planet the
// injected lighting library supplies `sun` in world space and main() rotates
// it into the patch.
#ifdef SPHERICAL
vec3 sunLocal=vec3(0,1,0);
#else
const vec3 sunLocal = vec3(-.76, .39, .52);
#endif
float heightAt(vec2 x) { return texture(elevation, ((x + 24576.) / 24. + .5) / 2049.).r; }
float hash(vec2 p) {
  vec3 a = fract(p.xyx * .1031);
  a += dot(a, a.yzx + 33.33);
  return fract((a.x + a.y) * a.z);
}
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3. - 2. * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x),
             mix(hash(i + vec2(0, 1)), hash(i + 1.), f.x), f.y);
}
)GLSL";
constexpr char atmosphere[] = R"GLSL(
// Low marine cloud is advected up the drowned valley. Integrate only the part
// of the camera ray inside the bank; grazing views gather more light than
// short overhead views. The upland component hangs in the lee of high ridges.
vec3 valleyAir(vec3 col, vec3 ray, float distance) {
  float lo = 0., hi = min(18000., distance);
  if (abs(ray.y) > .001) {
    float a = (8. - eye.y) / ray.y, b = (4800. - eye.y) / ray.y;
    lo = max(lo, min(a, b));
    hi = min(hi, max(a, b));
  }
  if (hi <= lo)
    return col;
  float stride = (hi - lo) / 11., optical = 0.;
  vec3 scattered = vec3(0);
  for (int i = 0; i < 11; i++) {
    float t = lo + (float(i) + .5) * stride;
    vec3 q = eye + ray * t;
    float floorY = heightAt(q.xz);
    if (q.y < floorY + 2.)
      continue;
    vec2 adv = q.xz + vec2(2.2, -1.1) * time;
    float billow = noise(adv * .00045 + q.y * .00057) + .35 * noise(adv * .0017 + q.y * .0021);
    float layer = (q.y - (72. + 98. * billow)) / max(42., 83. + 45. * billow);
    float marine =
        exp(-layer * layer) * smoothstep(.33, .93, billow) * exp(-max(0., floorY) / 270.);
    float upstream = heightAt(q.xz + vec2(-520, 340));
    float ridge = (q.y - floorY - 75. - 108. * billow) / 135.;
    float scud = exp(-ridge * ridge) * smoothstep(860., 1700., q.y) *
                 smoothstep(.48, 1.01, billow) * smoothstep(0., 360., upstream - floorY);
    float crest = (q.y - upstream - 26. - 96. * billow) / 120.;
    float banner = exp(-crest * crest) * smoothstep(390., 810., upstream - floorY) *
                   smoothstep(1800., 2800., upstream) * smoothstep(.31, .95, billow);
    float density = (marine * .00018 + scud * .00029 + banner * .00066) * stride;
    float lit = smoothstep(-140., 160., q.y + 280. - heightAt(q.xz + sunLocal.xz * 760.));
    vec3 mist =
        mix(vec3(.44, .54, .62),
            vec3(.80, .82, .78) + vec3(.09, .033, 0.) * pow(max(0., dot(ray, sunLocal)), 3.), lit);
    scattered += exp(-optical) * (1. - exp(-density)) * mist;
    optical += density;
  }
  return col * exp(-optical) + scattered;
}
)GLSL";
inline const std::string skyFragment = std::string(R"GLSL(#version 330 core
in vec2 screen;
out vec4 color;
uniform vec3 forwardDir, rightDir, upDir, eye;
uniform sampler2D panorama, elevation;
uniform float time;
)GLSL") + weatherField + atmosphere + R"GLSL(
void main() {
  vec3 d = normalize(forwardDir + rightDir * screen.x + upDir * screen.y);
  vec2 uv = vec2(atan(d.z, d.x) / 6.283185 + .52, .5 + asin(clamp(d.y, 0., 1.)) / 3.14159);
  vec3 sky = textureLod(panorama, uv, 0.).rgb;
  float west = pow(max(0., dot(d, vec3(-.76, .39, .52))), 3.);
  float light = smoothstep(.42, .78, dot(sky, vec3(.23, .58, .19)));
  sky *= mix(vec3(.81, .91, 1.04), vec3(1.12, 1.02, .90), light);
  sky += vec3(.31, .15, .044) * west * (.35 + .65 * light);
  vec3 backdrop = mix(mix(vec3(.58, .67, .74), vec3(.90, .76, .58), west), sky,
                      smoothstep(-.08, .18, d.y) * .95);
  color = vec4(valleyAir(backdrop, d, 18000.), 1);
}
)GLSL";
// Shared by the fine mesh and fragment clipping at the two cave mouths.
constexpr char heightField[] = R"GLSL(
uniform sampler2D elevation, rockDetail;
float vertexHeight(vec2 p) {
  vec2 v = clamp((p + 24576.) / 24., 0., 2048.);
  ivec2 i = min(ivec2(v), ivec2(2047));
  vec2 f = v - vec2(i);
  float a = texelFetch(elevation, i, 0).r, b = texelFetch(elevation, i + ivec2(1, 0), 0).r,
        c = texelFetch(elevation, i + ivec2(0, 1), 0).r,
        d = texelFetch(elevation, i + ivec2(1), 0).r;
  float y = f.x + f.y < 1. ? a + (b - a) * f.x + (c - a) * f.y
                           : d + (c - d) * (1. - f.x) + (b - d) * (1. - f.y);
  vec2 q = vec2(p.x + .29 * p.y + .18 * y, p.y - .23 * p.x - .21 * y) / 3.;
  return y + (1.8 + min(17., .30 * (abs(b - a) + abs(c - a)))) *
                 textureLod(rockDetail, (q + .5) / 512., 0.).r;
}
float surfaceHeight(vec2 p) {
  vec2 grid = floor(p / 6.) * 6., f = (p - grid) / 6.;
  float b = vertexHeight(grid + vec2(6, 0)), c = vertexHeight(grid + vec2(0, 6));
  if (f.x + f.y < 1.) {
    float a = vertexHeight(grid);
    return a + (b - a) * f.x + (c - a) * f.y;
  }
  float d = vertexHeight(grid + vec2(6));
  return d + (c - d) * (1. - f.x) + (b - d) * (1. - f.y);
}
)GLSL";
inline std::string shaderHeader(bool spherical) {
  return spherical ? "#version 460 core\n#define SPHERICAL\n"
                   : "#version 460 core\n";
}
inline std::string terrainVertexSource(bool spherical) {
  return shaderHeader(spherical) + heightField + R"GLSL(
invariant gl_Position;
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 detail;
uniform mat4 vp;
#ifdef SPHERICAL
uniform float globeRadius;
uniform vec3 cameraFromPole;
out vec3 rel;
// Evaluate R*(direction.y-1) without subtracting two planet-sized values.
// At the surface this retains centimetre-scale camera-relative positions.
vec3 relativeToPole(vec3 local) {
  float length2 = dot(local.xz, local.xz);
  float hyp = sqrt(globeRadius * globeRadius + length2);
  vec3 d = vec3(local.x, globeRadius, local.z) / hyp;
  return vec3(d.x * globeRadius,
              -globeRadius * length2 / (hyp * (hyp + globeRadius)),
              d.z * globeRadius) + d * local.y;
}
#endif
uniform vec3 tile;
uniform int kind;
out vec3 p, info;
void main() {
  p = position;
  info = detail;
  if (kind == 0) {
    p.xz = tile.xy + position.xz * tile.z;
    p.y = vertexHeight(p.xz) + position.y;
  }
#ifdef SPHERICAL
  rel = relativeToPole(p) - cameraFromPole;
  gl_Position = vp * vec4(rel, 1.);
#else
  gl_Position = vp * vec4(p, 1);
#endif
}
)GLSL";
}
// Depth-only prepass fragment shader for surveyed terrain and cave galleries
// (`kind == 0` and `kind == 2`). Matches all discard conditions of the color
// shader so the full solid shader can run with early_fragment_tests + GL_EQUAL.
inline std::string terrainDepthFragmentSource(const char *voxelClip) {
  return std::string("#version 460 core\n#define SPHERICAL\n") + voxelClip +
         heightField + R"GLSL(
in vec3 p, info, rel;
uniform sampler2D profiles;
uniform vec3 galleries[3];
uniform int kind;
float galleryClearance(vec3 p) {
  for (int i=0; i<3; ++i) {
    float t = (p.z-galleries[i].x)/galleries[i].y;
    if (t < 0. || t > 1.) continue;
    vec4 r = textureLod(profiles,vec2((t*256.+.5)/257.,(float(i)+.5)/3.),0.);
    vec2 d = (p.xy-r.xy)/r.zw;
    float a=atan(d.y,d.x);
    float radius=1.+.109*cos(3.*a+.7)+.068*sin(5.*a+t*13.)+
                 .040*cos(8.*a-t*21.)+.046*sin(2.*a+t*34.)+
                 .022*abs(sin(7.*a+t*86.));
    return (radius-length(d))*min(r.z,r.w);
  }
  return -1e5;
}
void main() {
  if (voxelCount > 0 && clipSculptGround(rel)) discard;
  if (kind == 2 && p.y > surfaceHeight(p.xz) + .20) discard;
  if (kind == 0 && galleryClearance(p) > 0.) discard;
}
)GLSL";
}
// On the planet `lighting` carries the shared libraries: Cook-Torrance terms,
// the sky probe, cascaded shadows, the sea surface and the seam material.
inline std::string terrainFragmentSource(bool spherical, const char *lighting,
                                         bool earlyZ = false) {
  return shaderHeader(spherical) +
         std::string(earlyZ ? "layout(early_fragment_tests) in;\n#define WATERSHED_EARLY_Z\n"
                            : "") +
         material_texture::stochasticGLSL + lighting + heightField + R"GLSL(
in vec3 p, info;
layout(location=0) out vec4 color;
uniform vec3 eye;
#ifdef SPHERICAL
in vec3 rel;
layout(binding=35) uniform sampler2D bankStrips;
layout(binding=29) uniform sampler2D bankDepth;
layout(binding=30) uniform sampler2D bankColor;
uniform float waterNear;
uniform sampler2D galleryDaylight;
uniform float globeRadius, patchExtent;
#endif
uniform float time;
uniform mat4 vp;
uniform sampler2D stone, panorama, profiles, stoneNormal, runoff, cliffColor, cliffRelief;
uniform vec3 plumes[2];
uniform vec3 galleries[3];
uniform int kind;
)GLSL" + std::string(weatherField) +
         R"GLSL(
#ifdef SPHERICAL
// Project in the same jittered, reversed-Z frame as the opaque snapshot.
bool bankSample(vec3 pos,out vec2 uv,out float gap) {
  vec4 clip=vp*vec4(pos,1.);
  if(clip.w<=waterNear) return false;
  uv=clip.xy/clip.w*.5+.5;
  // Allow a short reach past the left and right edges and read the edge column.
  if(uv.y<0. || uv.y>=1. || uv.x<-.10 || uv.x>=1.10) return false;
  uv.x=clamp(uv.x,.0005,.9995);
  float raw=textureLod(bankDepth,uv,0.).r;
  gap=clip.w-waterNear/max(raw,1.e-10);
  return true;
}
// `clearTo` metres of reflection stay crisp; beyond it hits melt into the
// background at `fade` per metre, since bankColor is pre-atmosphere.
// `skin` is the share of a far, low hit that the vapour lying on the water hides.
vec3 bankMirror(vec3 ray,vec3 radial,vec3 background,float clearTo,float fade,float skin) {
  float lo=0.,hi=.14;
  vec2 uv;
  float gap;
  for(int i=0;i<40;++i) {
    if(!bankSample(rel+radial*.03+ray*hi,uv,gap)) break;
    if(gap>0.) {
      for(int j=0;j<6;++j) {
        float mid=(lo+hi)*.5;
        bankSample(rel+radial*.03+ray*mid,uv,gap);
        if(gap>0.) hi=mid; else lo=mid;
      }
      bankSample(rel+radial*.03+ray*hi,uv,gap);
      float accept=1.-smoothstep(.35+hi*.004,1.35+hi*.024,gap);
      // A wall that runs off the side of the frame keeps mirroring from its last
      // visible column, so only the top and bottom edges fade.
      float edge=min(uv.y,1.-uv.y);
      float distFade=exp(-max(0.,hi-clearTo)*fade)*(1.-skin*smoothstep(170.,460.,hi)*exp(-max(0.,dot(ray,radial))*hi/11.));
      return mix(background,textureLod(bankColor,uv,0.).rgb,accept*smoothstep(0.,.018,edge)*distFade);
    }
    lo=hi; hi=hi*1.24+.18;
  }
  return background;
}
#endif
float ground(vec2 p) {
  vec2 v = clamp((p + 24576.) / 24., 0., 2048.);
  ivec2 i = min(ivec2(v), ivec2(2047));
  vec2 f = v - vec2(i);
  float a = texelFetch(elevation, i, 0).r, b = texelFetch(elevation, i + ivec2(1, 0), 0).r,
        c = texelFetch(elevation, i + ivec2(0, 1), 0).r,
        d = texelFetch(elevation, i + ivec2(1), 0).r;
  return f.x + f.y < 1. ? a + (b - a) * f.x + (c - a) * f.y
                        : d + (c - d) * (1. - f.x) + (b - d) * (1. - f.y);
}
#ifndef SPHERICAL
vec3 sky(vec3 v) {
  return textureLod(
             panorama,
             vec2(atan(v.z, v.x) / 6.283185 + .52, .5 + asin(clamp(v.y, 0., 1.)) / 3.14159), 1.)
      .rgb;
}
#endif
vec3 normalAt(vec2 pos, float spacing) {
  return normalize(vec3(heightAt(pos - vec2(spacing, 0)) - heightAt(pos + vec2(spacing, 0)),
                        2. * spacing,
                        heightAt(pos - vec2(0, spacing)) - heightAt(pos + vec2(0, spacing))));
}
// March through the elevation field in reflected world space. Offscreen cliffs
// and peaks still reflect when the camera flies close to the waterline. The
// result holds the point struck and how far along the ray; w < 0 is open sky.
vec4 reflectedGround(vec3 pt, vec3 ray) {
  float last = 0., stepSize = 15.;
  for (int i = 0; i < 36; i++) {
    vec3 q = pt + ray * stepSize;
    if (q.y < heightAt(q.xz)) {
      float hi = stepSize, lo = last;
      for (int j = 0; j < 5; j++) {
        float mid = (hi + lo) * .5;
        vec3 test = pt + mid * ray;
        if (test.y < heightAt(test.xz))
          hi = mid;
        else
          lo = mid;
      }
      return vec4(pt + hi * ray, hi);
    }
    last = stepSize;
    stepSize = stepSize * 1.20 + 11.;
    if (stepSize > 34000.)
      break;
  }
  return vec4(0, 0, 0, -1);
}
float noise3(vec3 q) {
  vec3 i = floor(q), f = fract(q);
  f = f * f * (3. - 2. * f);
  vec2 lo = i.xy + i.z * vec2(37., 17.), hi = lo + vec2(37., 17.);
  return mix(mix(mix(hash(lo), hash(lo + vec2(1, 0)), f.x), mix(hash(lo + vec2(0, 1)), hash(lo + 1.), f.x), f.y),
             mix(mix(hash(hi), hash(hi + vec2(1, 0)), f.x), mix(hash(hi + vec2(0, 1)), hash(hi + 1.), f.x), f.y), f.z);
}
// Turbulence for the spray. On the planet two slices of the shared grain
// texture stand in for the lattice, at a fraction of its cost per sample.
float mistNoise(vec3 q) {
#ifdef SPHERICAL
  float slice = floor(q.z), f = q.z - slice;
  f = f * f * (3. - 2. * f);
  vec2 uv = q.xy * (1. / 12.) + slice * vec2(.37, .61);
  return mix(textureLod(grain, uv, 0.).r, textureLod(grain, uv + vec2(.37, .61), 0.).r, f);
#else
  return noise3(q);
#endif
}
// Four channels of drifting noise for whitewater. On the planet they come
// from the shared grain texture; the flat viewer builds them on the lattice.
vec4 foamField(vec2 q, vec2 dx, vec2 dy) {
#ifdef SPHERICAL
  // Never finer than three texels: foam is rafts and lace, not speckle.
  const float least = 3. / 256.;
  return textureGrad(grain, q, dx * max(1., least / max(length(dx), 1e-6)), dy * max(1., least / max(length(dy), 1e-6)));
#else
  return vec4(noise(q * 4.), noise(q * 4. + 17.), noise(q * 16. + 5.), noise(q * 64.));
#endif
}
// Spray above a plunge pool, integrated along the view ray. Four bodies
// share the volume: a bank of burst spray lying on the pool where the sheet
// lands, a boiling core on the curved impact line, billows that climb and
// shear downstream as they thin, and flat sheets that drift off the pool at
// the height the air stops lifting them. x is opacity, y the share of it
// that the star reaches through the cloud's own depth.
vec2 spray(vec3 eye, vec3 ray, float farT, vec3 origin, float jitter) {
  vec3 size = vec3(280, 125, 205);
  vec3 v = (eye - origin - vec3(0, 36, 112)) / size, d = ray / size;
  float dd = dot(d, d), middle = -dot(v, d) / dd, near2 = dot(v + d * middle, v + d * middle);
  if (near2 >= 1.)
    return vec2(0);
  float span = sqrt((1. - near2) / dd), lo = max(0., middle - span),
        hi = min(farT, middle + span);
  if (lo >= hi)
    return vec2(0);
  // No finer than the cloud needs: a chord through its edge, or the few
  // metres to a wall beside the eye, takes a few steps.
  int steps = clamp(int((hi - lo) * (1. / 20.)) + 2, 3, 14);
  float stepSize = (hi - lo) / float(steps), density = 0., sunlit = 0.;
  float climb = ray.y * stepSize;
  for (int i = 0; i < steps; i++) {
    vec3 q = eye - origin + ray * (lo + (float(i) + jitter) * stepSize);
    float along = 1. - smoothstep(135., 232., abs(q.x));
    if (along <= 0.)
      continue;
    float impact = 58. + .24 * clamp(q.x, -260., 260.) + 27. * sin(.020 * q.x) +
                   12. * sin(.047 * q.x + .6);
    float rise = max(0., q.y);
    float wake = q.z - impact - .47 * rise;
    // Air drawn down by the sheet turns over at the pool and carries spray up.
    vec3 lift = vec3(q.x - .31 * q.z, q.y - time * 5.2, q.z - time * 2.3 - .5 * q.y);
    float large = mistNoise(lift * .017);
    float curl = mistNoise(lift * .046 + large * 1.9);
    float billow = .62 * large + .38 * curl;
    float width = 17. + .46 * rise + 23. * large;
    float core = exp(-wake * wake / (width * width) - rise * rise / 1900.) * smoothstep(.34, .62, billow);
    float column = exp(-wake * wake / (width * width * 5.) - rise / (46. + 70. * large)) *
                   smoothstep(.44, .68, billow) * smoothstep(-6., 26., rise);
    // Sheets: thin in height, long downstream, torn by the same turbulence.
    float levelA = 30. + 26. * large, levelB = 86. + 38. * curl;
    float sheet = (exp(-pow((q.y - levelA) / 6., 2.)) + .7 * exp(-pow((q.y - levelB) / 10., 2.))) *
                  exp(-max(0., wake - 40.) / 120.) * smoothstep(-25., 30., wake);
    if (sheet > .01)
      sheet *= smoothstep(.46, .66, mistNoise(vec3(q.x * .5 - time * .9, q.z - time * 3.6, q.y * 2.4) * vec3(.021, .011, .05) + curl));
    // The bank: densest on the water and gone a few metres up. A step may
    // be longer than it is deep, so take its mean over the height the step
    // crosses instead of its value at one point.
    float deep = 5. + 9. * large, foot = q.z - impact - 4.;
    float low = max(q.y - .5 * abs(climb), 0.), high = max(q.y + .5 * abs(climb), low + .01);
    float bank = deep * (exp(-low / deep) - exp(-high / deep)) / (high - low) *
                 exp(-foot * foot / (foot < 0. ? 420. : 1900. + 1500. * large)) * (.50 + .50 * curl);
    float local = along * (.078 * core + .013 * column + .0058 * sheet + .072 * bank);
    // Thicker spray on the star's side of the sample dims it.
    float toward = wake - 30. * sunLocal.z - width * .6 * sunLocal.x;
    float shadowed = exp(-max(0., 1.3 - sunLocal.y) * 2.2 * core - .9 * column * smoothstep(60., -20., toward));
    sunlit += exp(-density) * local * stepSize * shadowed;
    density += local * stepSize;
  }
  float opacity = 1. - exp(-density);
  return vec2(opacity, density > 1e-4 ? sunlit / density : 1.);
}
void rockSampleGrad(vec2 uv, vec2 dx, vec2 dy, out vec3 albedo, out vec4 relief) {
  Stamps stamps = materialStamps(uv,vec2(0));
  albedo=stampGrad(cliffColor,stamps,dx,dy,false).rgb;
  relief=stampGrad(cliffRelief,stamps,dx,dy,true);
}
void rockSample(vec2 uv, out vec3 albedo, out vec4 relief) {
  rockSampleGrad(uv, dFdx(uv), dFdy(uv), albedo, relief);
}
)GLSL" + std::string(atmosphere) +
         R"GLSL(
float shadow(vec3 pt) {
  float shade = 1.;
  float stepSize = 48.;
  for (int i = 0; i < 9; i++) {
    vec3 q = pt + sunLocal * stepSize;
    shade = min(shade, smoothstep(-.11, .055, (q.y - heightAt(q.xz)) / stepSize));
    stepSize *= 1.8;
  }
  return shade;
}
float galleryClearance(vec3 p) {
  for (int i=0; i<3; ++i) {
    float t = (p.z-galleries[i].x)/galleries[i].y;
    if (t < 0. || t > 1.) continue;
    vec4 r = textureLod(profiles,vec2((t*256.+.5)/257.,(float(i)+.5)/3.),0.);
    vec2 d = (p.xy-r.xy)/r.zw;
    float a=atan(d.y,d.x);
    float radius=1.+.109*cos(3.*a+.7)+.068*sin(5.*a+t*13.)+
                 .040*cos(8.*a-t*21.)+.046*sin(2.*a+t*34.)+
                 .022*abs(sin(7.*a+t*86.));
    return (radius-length(d))*min(r.z,r.w);
  }
  return -1e5;
}
#ifdef SPHERICAL
float lightThroughMouth(vec3 origin) {
  // Trace the actual rock/void boundary along the stellar direction. A
  // heightmap-only shadow test leaks through a thin ceiling at low sun.
  float t=1.6, visibility=1.;
  for (int j=0;j<52;j++) {
    vec3 q=origin+sunLocal*t;
    float gap=q.y-heightAt(q.xz);
    if(abs(gap)<22.) gap=q.y-surfaceHeight(q.xz);
    // Union of open sky and tunnel. Adaptive sampling follows the two surfaces at
    // their intersection, rather than jumping over the wedge of rock at the lip.
    float openDistance=max(gap,galleryClearance(q));
    float penumbra=.9+.033*t;
    visibility=min(visibility,smoothstep(-penumbra,penumbra,openDistance+.16));
    if(visibility<.005 || t>300.) break;
    t+=clamp(.35*abs(openDistance)+1.,1.,11.);
  }
  return visibility;
}
float caveAperture(vec3 p) {
  for(int i=0;i<3;i++) {
    float t=(p.z-galleries[i].x)/galleries[i].y;
    if(t>=0. && t<=1.)
      return textureLod(galleryDaylight,vec2((t*256.+.5)/257.,(float(i)+.5)/3.),0.).r;
  }
  return 1.;
}
#endif
void main() {
#ifdef SPHERICAL
  vec3 radial = normalize(vec3(p.x, globeRadius, p.z));
#ifndef WATERSHED_EARLY_Z
  if(voxelCount>0 && (kind==1 ? sculptSheet(rel,radial) : clipSculptGround(rel)))discard;
#endif
  vec3 east = normalize(vec3(radial.y, -radial.x, 0.)), north = cross(east, radial);
  mat3 toWorld = mat3(east, radial, north);
  sunLocal = sun * toWorld;
  float dist = length(rel);
  vec3 viewWorld = -rel / max(.00001, dist), view = viewWorld * toWorld;
  float boundary = max(abs(p.x), abs(p.z));
  // Position about the pole, with the pole's own height folded to the period
  // of the shared wave and grain coordinates.
  vec3 detailPos = radial * p.y + vec3(0., 960., 0.);
  detailPos.xz += radial.xz * globeRadius;
  detailPos.y -= dot(p.xz, p.xz) * radial.y * radial.y / (globeRadius * (1. + radial.y));
  float footprint = max(length(dFdx(rel)), length(dFdy(rel)));
  vec3 sunLight = sunColorAt(radial, p.y);
  // Two independently tessellated curved sheets project the same nominal
  // cutoff to slightly different pixels. Give the water one survey row of
  // overlap at sea level, where both shaders use identical brine shading.
#ifndef WATERSHED_EARLY_Z
  if (kind == 1 && (p.z >= patchExtent + 24. || p.z < -23200.))
    discard;
#endif
#else
  vec3 view = normalize(eye - p);
  float dist = length(eye - p);
#endif
  float exposureToSky = 1.;
  vec3 col;
  vec3 n = normalAt(p.xz, 14.);
  float land = kind == 2 ? surfaceHeight(p.xz) : ground(p.xz);
#ifndef WATERSHED_EARLY_Z
#ifdef SPHERICAL
  if (kind == 1 && boundary > patchExtent && land > p.y)
    discard;
#endif
  if (kind == 2 && p.y > land + .20)
    discard;
  if (kind == 0 && galleryClearance(p)>0.)
    discard;
#endif
#ifdef SPHERICAL
  // The cascades resolve what the height-field march smooths over; beyond
  // them the march carries the long shadows of the divide alone. A gallery
  // traces its own rock instead, and nothing is traced after sunset.
  float covered = 0., lit = 0.;
  if (dot(sunLight, vec3(1.)) > 0.) {
    if (kind == 2)
      lit = lightThroughMouth(p + normalize(info) * .46);
    else {
      vec3 facing = kind == 1 ? radial : toWorld * n;
      float csm = csmShadow(rel, facing, sun, covered);
      lit = csm > .001 ? csm * mix(shadow(p), 1., .7 * covered) : 0.;
    }
  }
#else
  float shade = shadow(p);
#endif
  float broad = noise(p.xz * .0013);
  // Speckle follows whichever plane the surface lies in, so a wall is not
  // combed downward by a map drawn from above.
  vec3 w = pow(abs(n), vec3(5));
  w /= max(.001, w.x + w.y + w.z);
  float fine = noise(p.xz * .035) * w.y + noise(p.zy * .035) * w.x + noise(p.xy * .035) * w.z;
#ifdef SPHERICAL
  float cloud = 1.;
#else
  float cloud =
      .57 + .43 * smoothstep(.18, .78,
                             noise(p.xz * .00038 + time * .0007) + .15 * noise(p.xz * .0012));
#endif
#ifndef WATERSHED_EARLY_Z
  if (kind == 1) {
#ifdef SPHERICAL
    storeWater();
#endif
    vec3 face = normalize(cross(dFdx(p), dFdy(p)));
    float fall = max(info.x, 1. - smoothstep(.31, .85, abs(face.y)));
    float edge = noise(vec2(p.x * .62, p.y * .17 + time * 3.));
    if (info.z < .49 + fall * .15 * (edge - .5))
      discard;
    if (info.x > .01) {
      // A notch in the rock detail of a sill can let a thread of the sheet
      // out of the canyon wall beside the fall. Water goes over only where
      // the sill at large stands under the lake.
      vec3 plume = p.z < -10000. ? plumes[0] : plumes[1];
      float u = p.x - plume.x;
      float crest = plume.z - 16. + .24 * clamp(u, -260., 260.) + 27. * sin(u * .020) + 12. * sin(u * .047 + .6);
      if (plume.y + (p.z < -10000. ? 193. : 157.) - heightAt(vec2(p.x, crest)) < 2.)
        discard;
    }
    float depth = max(0., p.y - land);
    float rip = noise(p.xz * vec2(.13, .41) + vec2(.34, -.53) * time);
    // Falling threads advect downwards and break into smaller droplets as
    // they approach the plunge pool.
    vec2 flow = vec2(p.x + .23 * p.z, p.y + time * 24.);
    float sheets = noise(flow * vec2(.076, .018));
    float curl = noise(flow * vec2(.12, .052) + 1.8 * sheets);
    vec2 filament = flow * vec2(1.3, .095) + vec2(2.8 * curl, .83 * sheets);
    float threads = noise(filament) * .56 + noise(filament * 2.35 + curl) * .29 +
                    noise(filament * 5.13) * .15;
    float dropHeight = p.z < -10000. ? 192. : 156.;
    float impactY = p.z < -10000. ? plumes[0].y : plumes[1].y;
    float descent = clamp(1. - (p.y - impactY) / dropHeight, 0., 1.);
    float spindrift = noise(vec2(p.x * .32 + curl, flow.y * .20) + sheets * 2.);
    float aeration = smoothstep(.21, .94, .39 * sheets + .21 * curl + .45 * threads +
                                            descent * (.13 + .29 * spindrift));
    // Lace where the current slides along a bank.
    float lace = 0.;
    if (depth < 2.7) {
      float eddy = noise(p.xz * .076 + time * .23);
      lace = (1. - smoothstep(.018, .125, abs(eddy - rip))) * smoothstep(.25, .75, noise(p.xz * .54 - time * .45));
    }
    float rapids = 0.;
    if (info.y < 0.) {
      vec2 run = vec2(p.x + 3. * noise(p.xz * .045), p.z - time * 6.);
      float train = noise(run * vec2(.19, .047)) + .36 * noise(run * vec2(.53, .11));
      rapids = -info.y * smoothstep(.62, .98, train) * (.26 + .74 * rip);
    }
    // Whitewater of the plunge pool. Air driven under by the sheet comes back
    // up as domes of foam that crowd one another along the impact line. The
    // current carries them off through slow eddies; the domes open into
    // rafts, the rafts fray into lace, and the lace thins to nothing.
    float churn = 0., foamTone = 1.;
    vec2 dpx = dFdx(p.xz), dpy = dFdy(p.xz);
    if (info.y > 0.) {
      float age = 1. - info.y;
      vec2 at = vec2(p.x, p.z - time * 2.6);
      vec4 eddies = foamField(at * (1. / 64.) + vec2(.023, -.013) * time, dpx / 64., dpy / 64.);
      vec2 q = at * (1. / 19.) + 2.4 * (eddies.rg - .5) + vec2(-.031, .047) * time;
      vec4 domes = foamField(q, dpx / 19., dpy / 19.);
      vec2 q2 = q * 3.3 + 1.1 * (domes.gb - .5) - vec2(.13, .07) * time;
      vec4 froth = foamField(q2, dpx * (3.3 / 19.), dpy * (3.3 / 19.));
      float mass = .66 * domes.r + .34 * eddies.b + .16 * (froth.r - .5);
      float open = .20 + .72 * age;
      float raft = smoothstep(open - .05, open + .09, mass);
      float net = smoothstep(.78, .96, 1. - abs(2. * froth.g - 1.)) * smoothstep(open - .27, open - .03, mass);
      churn = max(raft, .72 * net * (1. - .45 * age)) * smoothstep(0., .08, info.y);
      // Domes stand proud and shade the seams between them.
      foamTone = .80 + .26 * froth.b * raft - .10 * (1. - domes.r) * info.y;
    }
    float white = clamp(rapids + .93 * churn + (1. - smoothstep(0., 2.7, depth)) * .20 * lace, 0., .93);
#ifdef SPHERICAL
    // The last reach widens into the planetary sea and takes on its swell.
    float mouth = smoothstep(patchExtent - 2000., patchExtent - 120., p.z);
    float fetch = smoothstep(4., 60., depth);
    Sea sea = seaSurface(detailPos, radial, footprint / max(dot(viewWorld, radial), .12),
                         mix(.55, mix(.20, 1., fetch), mouth) * (.45 + 1.1 * blotch(detailPos, 1. / 64.)),
                         mouth * fetch);
    vec3 wn = sea.normal;
    // The current combs short ripples along its own course.
    float runs = (1. - mouth) * (1. - smoothstep(.05, 1.6, footprint));
    wn = normalize(wn + (east * (rip - .5) * .050 + north * (noise(p.xz * vec2(.075, .25) + vec2(.25, -.49) * time) - .5) * .072) * runs);
    // Where the fluid grid reaches, its stage, its ripples and the sunlight
    // they gather replace the drawn ones. A cataract keeps its own sheet.
    LiveWater live = liveWater(rel);
    live.weight *= (1. - fall) * (1. - smoothstep(.0, .35, abs(info.y)));
    float focus = 1.;
    if (live.weight > 0.) {
      float spread = footprint / max(dot(viewWorld, radial), .12), ruffle = clamp(.8 + .30 * length(live.velocity), .4, 1.9);
      vec3 hessian;
      wn = liveNormal(live, radial, wn, .4, spread, ruffle, hessian);
      if (sunLocal.y > .03) {
        vec3 sunBent = refract(-sun, radial, 1. / 1.333);
        float sunFall = max(-dot(sunBent, radial), .35);
        vec3 entry = (sunBent - radial * dot(sunBent, radial)) * (-depth / sunFall);
        // A caustic filament is a fold of many ripples, so it is broader than
        // the shortest train. Keep only trains several pixels long, and let the
        // sun disc blur the web with depth.
        float lens = mix(1.5, 3.5, (1. - mouth) * (1. - fall)) * footprint + .006 * depth;
        focus = mix(1., liveFocus(live, live.cells + vec2(dot(entry, waterEast), dot(entry, waterNorth)) / waterGrid.z,
                                  max(depth, .02), sunFall, lens, 1.5 * ruffle), live.weight);
      }
    }
    // Above the lower falls the glacier feeds an open mineral lake. Both the
    // sheltered downstream reaches and the high alpine glacial tarn carry calm
    // glossy reflections and fine cat's-paw wind ripples.
    float lowerReach=lowerReachWeight(p.z);
    float alpineTarn=(1.-smoothstep(-9400.,-8600.,p.z))*(1.-mouth)*(1.-fall)*(1.-smoothstep(.02,.48,abs(info.y)));
    float calm=max(lowerReach*(1.-mouth)*(1.-fall)*(1.-smoothstep(.02,.48,abs(info.y))), alpineTarn*.94);
    // Where the focus or the refracting normal changes by a large step per
    // pixel, its pattern can only alias. Keep its mean and drop its contrast.
    float focusStep = fwidth(focus), bendStep = length(fwidth(wn));
    focus = mix(focus, 1. + .25 * (focus - 1.), calm * smoothstep(.30, 1.1, focusStep));
    // A still shoal refracts the bed. Only moving or breaking water has
    // enough entrained air for a visible foam line.
    white*=1.-calm;
    wn=normalize(mix(wn,radial,calm*mix(.78,.88,alpineTarn)));
    if(alpineTarn>.01) {
      // Delicate non-tiling horizontal cat's-paw wind ripples across the dark
      // emerald-teal glacial tarn so the bright glacier reflection shimmers naturally.
      vec2 wqA=mat2(.96,.28,-.28,.96)*p.xz*vec2(.16,.042)+vec2(.14,-.08)*time;
      vec2 wqB=mat2(.92,-.39,.39,.92)*p.xz*vec2(.44,.12)-vec2(.09,.17)*time;
      float wBand=smoothstep(.20,.82,noise(p.xz*vec2(.014,.005)+vec2(3.1,1.7)));
      float rA=noise(wqA)-.5, rB=noise(wqB+1.8*rA)-.5;
      float rFade=alpineTarn*(1.-smoothstep(.45,3.8,footprint))*(.42+.58*wBand);
      wn=normalize(wn+(east*(rA*.030+rB*.022)+north*(rA*.014-rB*.016))*rFade);
    }
    vec3 bendNormal=normalize(mix(wn,radial,calm*smoothstep(.015,.07,bendStep)));
    float NoV = clamp(dot(wn, viewWorld), .001, 1.);
    float fresnel = .02 + .98 * pow(1. - NoV, 5.);
    // On the calm dark emerald-teal glacial tarn, balance luminous dark-teal
    // water body in the foreground with crisp rippled reflections of the glacier & sky.
    fresnel = mix(fresnel, clamp(.26 + .74 * pow(1. - NoV, 2.6), .26, .94), alpineTarn);
    vec3 skyLight = skyIrradiance(radial, radial, sun) * skyVisibility(radial, p.y);
    // Wet gravel under the lakes: the bank carries on below the waterline
    // and the green gathers with depth.
    vec3 bed = mix(mix(vec3(.060, .084, .072), vec3(.156, .152, .116), fine), seaBed(depth), mouth);
    vec3 lakeAbyss = mix(vec3(.0090, .0640, .0560), vec3(.0115, .0860, .0940), alpineTarn);
    vec3 body = seaBody(bed, depth, sqrt(1. - (1. - NoV * NoV) / 1.77), max(sunLocal.y, 0.), sunLight * lit * focus, skyLight,
                        mix(lakeAbyss, vec3(.0085, .0300, .0560), mouth), mix(.60, 1., mouth));
    vec3 rayWorld = reflect(-viewWorld, wn);
    rayWorld = normalize(rayWorld + radial * max(0., .02 - dot(rayWorld, radial)));
    float reflRough = mix(sea.roughness, .048, alpineTarn);
    vec3 mirror = nightMirror(skyReflection(rayWorld, radial, sun, reflRough), radial);
    if(alpineTarn>.01) {
      // Overcast alpine cloud-deck luminosity reflected cleanly across the foreground tarn.
      vec3 overcastSky = skyLight * vec3(1.58, 1.76, 1.86);
      mirror = mix(mirror, max(mirror, overcastSky), alpineTarn * .78);
    }
    if (fall < .98) {
      vec3 ray = rayWorld * toWorld;
      vec4 struck = reflectedGround(p + vec3(0, 2, 0), ray);
      if (struck.w > 0.) {
        vec3 hn = normalAt(struck.xz, 25.);
        float snowy = smoothstep(1190., 1790., struck.y) * smoothstep(.35, .78, hn.y);
        float icy = smoothstep(.08, .55, texture(runoff, ((struck.xz + 24576.) / 24. + .5) / 2049.).g);
        float wallIce = icy * (1. - smoothstep(.38, .76, hn.y));
        float topSnow = icy * smoothstep(.46, .78, hn.y);
        vec3 baseRock = mix(vec3(.105, .110, .098), vec3(.024, .032, .032), max(lowerReach, alpineTarn));
        vec3 glacierRefl = mix(vec3(.42, .74, .88), vec3(.96, .98, 1.0), topSnow);
        vec3 rock = mix(mix(baseRock, glacierRefl, max(icy * .85, wallIce)), vec3(.94, .96, .99), snowy);
        vec3 bank = rock * (sunLight * max(dot(hn, sunLocal), 0.) * shadow(struck.xyz + hn * 6.) +
                            skyIrradiance(toWorld * hn, radial, sun) * (1. + .65 * alpineTarn * max(icy, snowy)));
        float hazeK = mix(.000060, .000022, max(lowerReach, alpineTarn));
        mirror = mix(mix(bank, mirror, 1. - exp(-struck.w * hazeK)), mirror, smoothstep(.30, .55, reflRough));
      }
    }
    if(calm>.01) {
      // Glassy water is never a perfect plane. Cat's-paw patches of capillary
      // ripples tilt the mirror by a fraction of a degree; their scale grows
      // with the pixel so the reflected banks shiver instead of aliasing.
      // The brackish lower reach and the alpine tarn sit in separate valleys,
      // so each keeps its own calibrated ripple field and they blend by mask.
      vec3 glassy=mirror;
      if(alpineTarn<.999) {
        // Glassy brackish mirror water: gentle aperiodic domain-warped horizontal
        // capillary ripples shimmer the cliff, sky, mangrove & wader reflections!
        vec2 paws=p.xz*vec2(.021,.052)+vec2(.011,-.007)*time;
        float catsPaw=smoothstep(.36,.78,.62*noise(paws)+.38*noise(paws*2.7+3.1));
        float rippleScale=max(.42,6.5*footprint);
        vec2 wWarp=vec2(noise(p.xz*.075+vec2(.9,2.1)),noise(p.xz*.075+vec2(4.7,-1.3)))-.5;
        vec2 rCoord=p.xz/rippleScale+wWarp*1.85;
        vec2 jitter=vec2(noise(rCoord*vec2(.55,1.85)+vec2(.23,-.15)*time),
                         noise(rCoord*vec2(1.45,.65)+vec2(5.3,1.9)-vec2(.11,.24)*time))-.5;
        // Lift overcast sky/mist reflection brightness in the open channel so calm
        // brackish water gleams bright pale silver-blue-teal between dark cliff & tree reflections!
        // The sky the river mirrors is a moody overcast: slate cloud bellies with
        // brighter silver breaks, laid out on the cloud deck the reflected ray
        // reaches so the pattern keeps its perspective and never repeats.
        vec3 openSkyRefl=nightMirror(skyReflection(rayWorld,radial,sun,sea.roughness),radial);
        float oLum=max(.30,dot(openSkyRefl,vec3(.28,.54,.18)));
        vec2 deck=(rayWorld*toWorld).xz/max(dot(rayWorld,radial),.05);
        float billow=.56*noise(deck*.42+vec2(1.7,-.6)+.004*time)+.30*noise(deck*1.13-vec2(.8,2.9))+
                     .14*noise(deck*2.9+vec2(4.4,1.2));
        // Toward the far shore the deck outruns the pixel; settle to its mean there.
        float breaks=mix(.52,smoothstep(.34,.72,billow),1.-smoothstep(.25,1.3,length(fwidth(deck))));
        vec3 calmSky=mix(openSkyRefl,vec3(oLum)*mix(vec3(.50,.60,.64),vec3(1.06,1.16,1.18),breaks),.80);
        // Far ridges the heightfield march found stay in the mirror behind the walls.
        float skyLum=dot(mirror,vec3(.28,.54,.18));
        calmSky=mix(mirror*vec3(.80,.96,.97),calmSky,smoothstep(-.10,.06,skyLum-.55*oLum));
        // Subtle aperiodic horizontal mirror-ripple shimmer lines (zero grid repetition!).
        float hStreak=noise(rCoord*vec2(.35,2.4)+vec2(.19,-.11)*time);
        vec3 mirrorRay=normalize(rayWorld+(east*jitter.x*.48+north*(jitter.y+(hStreak-.5)*.45)*1.25)*(.0024+.0095*catsPaw));
        mirrorRay=normalize(mirrorRay+radial*max(0.,.010-dot(mirrorRay,radial)));
        glassy=bankMirror(mirrorRay,radial,calmSky,150.,.0017,.85);
        glassy=mix(glassy,calmSky,.06*catsPaw+.035*(1.-smoothstep(.35,.75,hStreak)));
        // Tannin in the top skin of the river lends every reflection its emerald-teal cast.
        glassy*=vec3(.80,.985,.955);
      }
      if(alpineTarn>.001) {
        // Glassy dark emerald mirror reflection of the steep basalt canyon walls & glacier terminus!
        vec2 paws=p.xz*vec2(.019,.047)+vec2(.011,-.007)*time;
        float catsPaw=smoothstep(.42,.78,.65*noise(paws)+.35*noise(paws*2.7+3.1));
        float rippleScale=max(.45,3.6*footprint);
        vec2 jitter=vec2(noise(p.xz/rippleScale+vec2(.31,-.17)*time),
                         noise(p.xz/rippleScale*vec2(1.7,.6)+vec2(5.3,1.9)-vec2(.13,.29)*time))-.5;
        vec3 mirrorRay=normalize(rayWorld+(east*jitter.x*.9+north*jitter.y*.5)*(.012+.028*catsPaw));
        mirrorRay=normalize(mirrorRay+radial*max(0.,.02-dot(mirrorRay,radial)));
        vec3 tarnGlassy=bankMirror(mirrorRay,radial,mirror,55.,.0058,0.);
        tarnGlassy=mix(tarnGlassy,mirror,.18*catsPaw);
        glassy=mix(glassy,tarnGlassy,alpineTarn);
      }
      mirror=mix(mirror,glassy,calm);
      vec3 bent=refract(-viewWorld,bendNormal,1./1.333);
      float path=depth/max(.15,-dot(bent,radial));
      // Crystal-clear shallow tannin-emerald river water: submerged rounded cobbles
      // and mangrove roots read cleanly through <1.6m shallows while deeper
      // channels turn deep rich mirror-teal; the glacial tarn stays deep emerald-teal.
      vec3 trans=exp(-path*mix(vec3(1.02,.36,.44), vec3(2.10,.76,.74), alpineTarn));
      float shallow=smoothstep(.02,.20,depth)*(1.-smoothstep(.85,1.65,depth))*(1.-alpineTarn);
      if(shallow>0. && live.weight<1. && footprint<.28) {
        vec2 lightBed=p.xz+(bent*toWorld).xz*path;
        vec2 q=lightBed*vec2(.89,1.33)+vec2(-.19,.08)*time;
        float bend=noise(q*.36);
        float fold=.67*noise(q+bend*1.8)+.33*noise(q*2.31-bend);
        float foldB=.6*noise(q*vec2(1.37,1.11)+vec2(4.7,1.3)-bend*1.4)+.4*noise(q*2.9+bend);
        float width=.06+.04*depth+1.6*footprint;
        float webA=1.-smoothstep(0.,width,abs(fold-.52));
        float webB=1.-smoothstep(0.,width*1.25,abs(foldB-.5));
        float caustic=webA*webA*(.7+.3*webB)+.45*webB*webB;
        float fade=shallow*(1.-live.weight)*(1.-smoothstep(.06,.28,footprint));
        focus+=(caustic-.26)*.65*fade;
      }
      vec3 bottom=bed*(skyLight+sunLight*lit*focus*max(sunLocal.y,0.));
      if(depth<2.2 && alpineTarn<.5) {
        vec2 uv; float gap;
        if(bankSample(rel+bent*path,uv,gap) && abs(gap)<.65+path*.34)
          bottom=mix(bottom,textureLod(bankColor,uv,0.).rgb*mix(1.,clamp(focus,.86,1.38),.62),
                     1.-smoothstep(1.25,2.05,depth));
      }
      vec3 tannin=mix(vec3(.0040,.046,.041), vec3(.0115,.084,.092), alpineTarn)*
                  (skyLight*mix(1.,1.68,alpineTarn)+mix(.36,.42,alpineTarn)*sunLight*lit);
      body=mix(body,bottom*trans+tannin*(1.-trans),calm);
    }
    float reflBlend=mix(fresnel,clamp(fresnel*1.36+.12*smoothstep(.25,1.4,depth),0.,.96),calm*(1.-alpineTarn));
    col = mix(body, mirror, reflBlend) + sunLight * lit * seaGlitter(wn, viewWorld, sun, reflRough);
    // Feather the water cleanly into the wet riverbank with zero jagged shoreline step.
    if (calm > .05 && alpineTarn < .5) {
      vec2 buv; float bgap;
      if (bankSample(rel, buv, bgap) && bgap > -.15 && bgap < 2.2) {
        float vDepth = max(0., bgap) * max(.14, abs(dot(viewWorld, radial)));
        float shoreBlend = smoothstep(.003, .14, vDepth + .035 * (fine - .5));
        col = mix(textureLod(bankColor, buv, 0.).rgb, col, shoreBlend);
      }
    }
    // Aerated water scatters like snow: the veil, the rapids and the foam are
    // lit, shadowed surfaces rather than a painted white.
    vec3 froth = sunLight * lit * (.30 + .70 * max(sunLocal.y, 0.)) + skyLight * 1.5;
    vec3 veil = mix(vec3(.060, .160, .170), vec3(.90, .93, .92), aeration);
    // Thin water at the lip lets the light behind it through.
    veil += vec3(.03, .20, .17) * (1. - aeration) * (1. - descent) * pow(max(dot(viewWorld, -sun) * .5 + .5, 0.), 2.);
    col = mix(col, veil * froth, fall);
    col = mix(col, vec3(.86, .90, .88) * foamTone * froth, white);
    float open = mouth > 0. ? seaFoam(detailPos, rel, radial, depth, sea, fetch, 1., footprint, time) * mouth : 0.;
    col = mix(col, vec3(.82, .88, .86) * froth, max(open, liveFroth(live, p.xz, footprint)) * .9);
#else
    vec2 phase = p.xz * vec2(.075, .25) + vec2(.25, -.49) * time;
    float attenuation = mix(1., .17, smoothstep(90., 2400., dist));
    vec3 wn = normalize(vec3((rip - .5) * .042 * attenuation, 1., (noise(phase) - .5) * .061 * attenuation));
    vec3 ray = reflect(-view, wn);
    float fresnel = .085 + .85 * pow(1. - max(0., dot(view, wn)), 4.);
    vec3 reflected = sky(ray);
    vec4 struck = fall > .98 ? vec4(0, 0, 0, -1) : reflectedGround(p + vec3(0, 2, 0), ray);
    if (fall > .98)
      reflected = vec3(.23, .39, .40);
    else if (struck.w > 0.) {
      vec3 hn = normalAt(struck.xz, 25.);
      float snowy = smoothstep(1190., 1790., struck.y) * smoothstep(.35, .78, hn.y);
      vec3 rock = mix(vec3(.23, .23, .21), vec3(.8, .86, .90), snowy) * (.49 + .70 * max(0., dot(hn, sunLocal)));
      reflected = mix(rock, vec3(.58, .67, .72), 1. - exp(-struck.w * .000060));
    }
    vec3 shoal = mix(vec3(.27, .37, .29), vec3(.47, .48, .34), fine);
    vec3 pool = mix(shoal, vec3(.053, .215, .21), 1. - exp(-depth * .087));
    col = mix(pool * mix(.64, 1., shade), reflected, clamp(fresnel + .09, 0., .95));
    col += vec3(1., .79, .51) * pow(max(dot(ray, sunLocal), 0.), 160.) * (.4 + .6 * rip) * shade;
    vec3 veil = mix(vec3(.23, .36, .375), vec3(.92, .946, .936), aeration);
    col = mix(col, veil * (.87 + .13 * shade), fall);
    col = mix(col, vec3(.76, .84, .81), white);
#endif
  } else
#endif
  {
    vec3 dpx = dFdx(p), dpy = dFdy(p);
    vec3 geometric = n;
    if (kind == 2)
      n = normalize(info);
    else if (dist < 2100.) {
      vec3 closeNormal =
          normalize(vec3(vertexHeight(p.xz - vec2(5, 0)) - vertexHeight(p.xz + vec2(5, 0)), 10.,
                         vertexHeight(p.xz - vec2(0, 5)) - vertexHeight(p.xz + vec2(0, 5))));
      n = normalize(mix(n, closeNormal, 1. - smoothstep(950., 2100., dist)));
    }
    w = pow(abs(n), vec3(5));
    w /= max(.001, w.x + w.y + w.z);
    float closeUp = 1. - smoothstep(4., 60., dist);
    vec3 tex = vec3(0), perturb = vec3(0), pitting = vec3(0);
    if (w.x > .001) {
      vec2 uv = p.zy * .078, gx = dpx.zy * .078, gy = dpy.zy * .078;
      Stamps st = materialStamps(uv, vec2(0));
      tex += stampGrad(stone, st, gx, gy, false).rgb * w.x;
      vec2 nx = stampGrad(stoneNormal, st, gx, gy, true).rg * 2. - 1.;
      perturb += vec3(0, nx.y, nx.x) * w.x;
      if (closeUp > .001) {
        vec2 mx = stampGrad(stoneNormal, materialStamps(p.zy * .61, vec2(0)), dpx.zy * .61, dpy.zy * .61, true).rg * 2. - 1.;
        pitting += vec3(0, mx.y, mx.x) * w.x;
      }
    }
    if (w.y > .001) {
      vec2 uv = p.xz * .078, gx = dpx.xz * .078, gy = dpy.xz * .078;
      Stamps st = materialStamps(uv, vec2(0));
      tex += stampGrad(stone, st, gx, gy, false).rgb * w.y;
      vec2 ny = stampGrad(stoneNormal, st, gx, gy, true).rg * 2. - 1.;
      perturb += vec3(ny.x, 0, ny.y) * w.y;
      if (closeUp > .001) {
        vec2 my = stampGrad(stoneNormal, materialStamps(p.xz * .61, vec2(0)), dpx.xz * .61, dpy.xz * .61, true).rg * 2. - 1.;
        pitting += vec3(my.x, 0, my.y) * w.y;
      }
    }
    if (w.z > .001) {
      vec2 uv = p.xy * .078, gx = dpx.xy * .078, gy = dpy.xy * .078;
      Stamps st = materialStamps(uv, vec2(0));
      tex += stampGrad(stone, st, gx, gy, false).rgb * w.z;
      vec2 nz = stampGrad(stoneNormal, st, gx, gy, true).rg * 2. - 1.;
      perturb += vec3(nz.x, nz.y, 0) * w.z;
      if (closeUp > .001) {
        vec2 mz = stampGrad(stoneNormal, materialStamps(p.xy * .61, vec2(0)), dpx.xy * .61, dpy.xy * .61, true).rg * 2. - 1.;
        pitting += vec3(mz.x, mz.y, 0) * w.z;
      }
    }
    // Expose the scan at three scales. At flight distance the broad joints
    // remain legible after the metre-scale surface has reached its last mip.
    float grain = noise3(p * vec3(.016, .013, .016)),
          lithology = noise3(p * vec3(.00083, .0011, .00083));
    vec3 q = p + vec3(67. * broad, 27. * grain + 45. * broad, 79. * lithology);
    vec2 fx = vec2(q.z + .27 * q.x, q.y + .17 * q.z) * vec2(.0065, .010);
    vec2 fz = vec2(q.x - .32 * q.z, q.y - .21 * q.x) * vec2(.0075, .008);
    vec2 fy = mat2(.91, .41, -.41, .91) * q.xz * .0071;
    vec2 dfxx = dFdx(fx), dfxy = dFdy(fx);
    vec2 dfyx = dFdx(fy), dfyy = dFdy(fy);
    vec2 dfzx = dFdx(fz), dfzy = dFdy(fz);
    vec3 facies = vec3(0), joints = vec3(0);
    float relief = 0.;
    if (w.x > .001) {
      vec3 cx; vec4 ax;
      rockSampleGrad(fx, dfxx, dfxy, cx, ax);
      facies += cx * w.x;
      vec2 bx = (ax.rg - .5) * 2.;
      joints += vec3(0, bx.y, bx.x) * w.x;
      relief += ax.a * w.x;
    }
    if (w.y > .001) {
      vec3 cy; vec4 ay;
      rockSampleGrad(fy, dfyx, dfyy, cy, ay);
      facies += cy * w.y;
      vec2 by = (ay.rg - .5) * 2.;
      joints += vec3(by.x, 0, by.y) * w.y;
      relief += ay.a * w.y;
    }
    if (w.z > .001) {
      vec3 cz; vec4 az;
      rockSampleGrad(fz, dfzx, dfzy, cz, az);
      facies += cz * w.z;
      vec2 bz = (az.rg - .5) * 2.;
      joints += vec3(bz.x, bz.y, 0) * w.z;
      relief += az.a * w.z;
    }
    float value = dot(facies, vec3(.32, .53, .15));
    float dry = smoothstep(.29, .72, lithology + .12 * grain);
    vec3 slate =
        mix(vec3(.165, .203, .217), vec3(.49, .49, .45), clamp((value - .13) * 2.4, 0., 1.));
    vec3 sediment = mix(vec3(.222, .238, .222), vec3(.53, .45, .315),
                        clamp(.75 * grain + .40 * dry, 0., 1.));
    float flats = smoothstep(.69, .97, n.y) * (.45 + .52 * grain);
    // Drainage and seepage are mapped from above. They belong to ground that
    // faces the sky; a wall keeps its own bedding instead of their streaks.
    float skyward = smoothstep(.42, .80, geometric.y);
    vec4 deposits = texture(runoff, ((p.xz + 24576.) / 24. + .5) / 2049.);
    float drainage = deposits.r * skyward;
    // Ferruginous silt alternates with blue-green mineral terraces across
    // the lowlands. Darker drainage traces the future wet jungle floor.
    float alluvium = smoothstep(.74, .96, n.y) * (1. - smoothstep(300., 750., p.y));
    vec3 silt = mix(vec3(.118,.175,.153), vec3(.331,.204,.144),
                    smoothstep(.28,.75, lithology + .16*grain - .19*drainage));
    vec3 base = mix(slate, sediment, flats);
    // Coarser deposits lie on the bars; the old channels retain dark silt.
    float channel = (noise(p.xz*.0015)-.5) + .38*(broad-.5);
    float bog = exp(-channel*channel*65.)*(.48+.52*drainage);
    base = mix(base,mix(silt,vec3(.064,.091,.083),bog),alluvium*.85);
    // Bedding planes cross the walls level: darker shale partings and a
    // rusted seam every few tens of metres of the section.
    float bedding = p.y * .031 + 2.6 * lithology + .5 * noise3(p * .0041);
    float parting = (1. - smoothstep(.04, .13, abs(fract(bedding) - .5))) * (1. - smoothstep(.3, 1.4, fwidth(bedding)));
    float seamBand = smoothstep(.80, .86, fract(bedding * .23 + broad)) * (1. - smoothstep(.2, .9, fwidth(bedding * .23)));
    float steep = 1. - smoothstep(.36, .70, geometric.y);
    base = mix(base, base * vec3(.58, .62, .66), steep * parting * .8);
    base = mix(base, vec3(.270, .150, .100), steep * seamBand * .42);
#ifdef SPHERICAL
    // The walls of the Brackwater bend are dark fluted columnar basalt with TWO
    // crisp pale horizontal chalk mineral seams; lush dark moss holds the ledges.
    float brack = kind == 0 ? 1. - smoothstep(5500., 9500., length(p.xz - vec2(3600., -1300.))) : 0.;
    if (brack > 0.) {
      float brackWall = 1. - smoothstep(.80, .96, geometric.y);
      float colFlute = .5 + .5 * sin(p.x * .38 + p.z * .28 + 2.2 * grain);
      vec3 basalt = mix(vec3(.012, .016, .018), vec3(.052, .056, .054), clamp((value - .12) * 2.2, 0., 1.)) * (.68 + .56 * colFlute);
      vec3 sward = mix(vec3(.020, .052, .016), vec3(.072, .108, .036), clamp(grain + .32 * drainage, 0., 1.));
      vec3 cliff = mix(basalt, basalt * vec3(1.42, 1.40, 1.34), brackWall * parting * .65);
      float chalkBandA = 1. - smoothstep(1.8, 4.8, abs(p.y - 32. + 4.5 * sin(p.x * .0045 + p.z * .0032)));
      float chalkBandB = 1. - smoothstep(2.0, 5.2, abs(p.y - 84. - 5.0 * cos(p.x * .0038 - p.z * .0041)));
      float chalk = max(max(chalkBandA, chalkBandB), seamBand * .70) * brackWall;
      cliff = mix(cliff, vec3(.68, .68, .64), chalk * .86);
      float terraceMoss = smoothstep(.80, .94, n.y) * smoothstep(16., 38., p.y) * (1. - smoothstep(140., 280., p.y));
      float lowerMossBand = (1. - smoothstep(4., 14., abs(p.y - 46. + 4. * sin(p.x * .004)))) * (1. - brackWall * .55);
      base = mix(base, mix(cliff, sward, clamp(max(terraceMoss, lowerMossBand) * .92, 0., 1.)), brack * smoothstep(4., 18., p.y));
    }
    if(kind==2) {
      float seam=exp(-16.*abs(2.*relief-1.))*(1.-max(0.,n.y));
      base=mix(slate*vec3(.69,.80,.83),vec3(.255,.205,.162), .31*seam);
    }
#endif
    base *= mix(.62, 1.32, smoothstep(.18, .72, value)) *
            (.64 + .76 * dot(tex, vec3(.30, .55, .15)));
    base *= 1. - .18 * drainage;
    float alpineZone = 1. - smoothstep(-9400., -8600., p.z);
    // In the glacial cirque (world-ice), replace tan alluvial rock with deep
    // dark frost-shattered charcoal-black volcanic basalt and moraine scree.
    vec3 moraineRock = mix(vec3(.020, .024, .030), vec3(.115, .112, .106), smoothstep(.16, .78, value)) *
                       (.62 + .78 * dot(tex, vec3(.30, .55, .15))) * (.76 + .48 * relief);
    float moraineWarm = smoothstep(.52, .86, grain + .22 * lithology) * smoothstep(.55, .92, geometric.y);
    moraineRock = mix(moraineRock, vec3(.145, .118, .082), .28 * moraineWarm);
    base = mix(base, moraineRock, alpineZone);
    float wet = smoothstep(.24, .84, deposits.b + (.5 - relief) * .24) * skyward;
    float salt = (1. - smoothstep(.035, .18, abs(deposits.b - .32 + (.5 - grain) * .15))) * skyward * (1. - alpineZone);
    base = mix(base, base * vec3(.54, .66, .69), wet);
    base = mix(base, vec3(.57, .56, .48), salt * .28);
    // Snow lodges in concave gullies and slides off sunlit, exposed ribs.
    float lee = clamp((heightAt(p.xz + vec2(-86, 35)) - p.y) * .009, -.45, .45);
    float settle = n.y + .19 * drainage + .17 * lee + .11 * grain - .16 * dot(n, sunLocal);
    float ice =
        deposits.a *
        smoothstep(.49, .70, settle + (.48 - relief) * .48);
    if (kind == 2)
      ice = 0.;
    vec3 peakSnow = mix(vec3(.86, .91, .95), vec3(.96, .98, 1.0), alpineZone) * (.94 + .06 * grain);
    base = mix(base, peakSnow, ice);
    float glacial =
        smoothstep(mix(.19, .05, alpineZone), mix(.79, .36, alpineZone), deposits.g) *
        (1. - smoothstep(135., 219., land - p.y));
    float rift = 0., dust = 0., lens = 0., basalSilt = 0.;
    vec3 through = vec3(1.);
    vec3 seracTilt = vec3(0.);
    if (glacial > .001) {
      float strain =
          abs(2. * noise(vec2(p.x * .019 + p.z * .015, p.z * .007 + p.y * .011) + broad * 2.4) - 1.);
      // Purely vertical fluted glacial serac columns & natural vertical ice
      // crevices (tiny p.y frequency -> crisp vertical flutes, ZERO dark squiggly
      // contour loops!). Convex serac ribs glow frosty ice-white/pale-cyan while
      // deep vertical clefts hold rich translucent glacier-sapphire shadow.
      float colCoord = p.z * .062 + p.x * .024;
      float fluteA = noise(vec2(colCoord, p.y * .0028) + vec2(1.1 * broad, .4 * grain));
      float fluteB = noise(vec2(colCoord * 2.15 + 1.4 * fluteA, p.y * .0052) + vec2(3.7, 1.9));
      float fluteC = noise(vec2(colCoord * 4.40 - 1.1 * fluteB, p.y * .0110) + vec2(7.3, 4.1));
      float wallSlope = 1. - smoothstep(.34, .72, geometric.y);
      // Soft vertical cleft recesses (smooth valleys of fluteA/fluteB, never thin loops).
      float cleft = smoothstep(.42, .12, fluteA) * .72 + smoothstep(.38, .10, fluteB) * .48;
      rift = max((1. - smoothstep(.008, .11, strain)) * smoothstep(.30, .78, grain) * .45,
                 clamp(cleft, 0., 1.) * wallSlope);
      // Upper glacier snowfield stays brilliant sunlit wind-packed white snow;
      // snow cornices drape the upper serac lip while fluted vertical walls show frosty ice.
      dust = smoothstep(.36, .62, n.y + .24 * (relief - .5) + .14 * (fluteA - .5)) * (1. - .76 * rift * wallSlope);
      lens = noise(vec2(p.y * .12 + .024 * p.z, p.x * .020) + vec2(2. * lithology, grain));
      float opticalM = mix(1.0, 9.0, smoothstep(.08, .86, .42 * deposits.g + .34 * grain + .24 * lens));
      opticalM *= mix(.46, 1., clamp(n.y + .24, 0., 1.)) * (1. - .38 * rift);
      through = exp(-opticalM * vec3(.40, .11, .046));
      float ribFrost = smoothstep(.42, .82, fluteA * .62 + fluteB * .38) * wallSlope;
      vec3 iceMid = vec3(.22, .56, .74) + through * vec3(.34, .58, .72);
      vec3 blue = mix(iceMid, vec3(.90, .96, .99), .72 * ribFrost);
      float basal = (1. - smoothstep(.20, .88, deposits.g)) * (1. - smoothstep(.40, .87, n.y)) * (1. - alpineZone * .97);
      basalSilt = basal * smoothstep(.45, .72, noise(vec2(p.x * .006, p.y * .076) + vec2(lithology, 2.7 * grain)));

      vec3 firn = mix(blue, vec3(.98, .99, 1.0), dust * (.96 + .04 * grain));
      // Natural vertical sapphire shadows strictly inside deep fluted serac clefts.
      firn = mix(firn, vec3(.045, .205, .345), .78 * rift);
      firn = mix(firn, vec3(.048, .054, .060) * (.7 + .6 * grain), basalSilt);
      base = mix(base, firn, glacial);
      // Perturb vertical calving serac normals across the vertical columns!
      float fSide = (fluteA - .5) * 1.10 + (fluteB - .5) * .85 + (fluteC - .5) * .45;
      seracTilt = vec3((fluteB - .5) * .52, (fluteC - .5) * .22, fSide) * wallSlope * glacial * (1. - .55 * dust);
    }
    // A film of water rounds off what it covers.
    n = normalize(n + (joints * .91 + perturb * .47 + pitting * .30 * closeUp) * (1. - .86 * ice) * (1. - .94 * glacial) * (1. - .65 * wet) + seracTilt);
    // Curved shell fractures break across the stressed face. Use the same
    // height and its surface gradient so fracture lips catch opposing light.
    float pixel=max(length(dpx),length(dpy));
    float shellHeight=0.;
    if (pixel < .86) {
      vec3 chipAt=p*vec3(.76,1.11,.83)+2.*grain;
      float shell=noise3(chipAt)+.32*noise3(chipAt.yzx*.37);
      shellHeight=.093*abs(shell-.61)*(1.-smoothstep(.16,.85,pixel));
    }
    // The survey has its own metre chart and prevailing down-valley wind.
    vec2 along=normalize(vec2(86.,-35.)), across=vec2(-along.y,along.x);
    vec2 windUV=vec2(dot(p.xz,along),dot(p.xz,across));
    float snowPack=mix(ice,dust,glacial);
    float snowHeight=0.;
    if (pixel < .62) {
      float windRib=noise(windUV*vec2(.27,1.67)+2.8*noise(windUV*.057));
      snowHeight=.19*max(0.,windRib-.37)*(1.-smoothstep(.10,.61,pixel));
    }
    vec3 ds=dpx,dt=dpy,s=cross(dt,n),t=cross(n,ds);
    float det=dot(ds,s);
    vec3 fracture=(s*dFdx(shellHeight)+t*dFdy(shellHeight))*sign(det)/max(1.e-7,abs(det));
    vec3 snowSlope=(s*dFdx(snowHeight)+t*dFdy(snowHeight))*sign(det)/max(1.e-7,abs(det));
    n=normalize(n-glacial*(1.-dust)*fracture-snowPack*snowSlope);
    float ambient = max(0., (heightAt(p.xz + vec2(108, 0)) + heightAt(p.xz - vec2(108, 0)) +
                             heightAt(p.xz + vec2(0, 108)) + heightAt(p.xz - vec2(0, 108))) *
                                    .25 -
                                p.y);
    float ao = 1. - .30 * smoothstep(0., 72., ambient);
    float exposure = kind == 2 ? exp(-max(0., land - p.y) / 87.) : 1.;
    exposureToSky = exposure;
#ifdef SPHERICAL
    float opening = kind == 2 ? caveAperture(p) : 1.;
    exposureToSky = opening;
    if(kind==2)
      lit *= smoothstep(.015,.62,opening);
    // Rain and seepage darken the rock and glaze it; bare ice is glassy,
    // snow and frost scatter.
    float bareIce = glacial * (1. - dust);
    float damp = max(wet, rainWetness * (1. - ice) * (1. - glacial));
    vec3 albedo = base * mix(1., .62, rainWetness * (1. - ice) * (1. - glacial));
    float roughness = mix(mix(.86 - .26 * relief, .44 - .08 * relief, damp), mix(.62, mix(.12,.28,clamp(.72*lens+.28*basalSilt,0.,1.)),bareIce), max(ice, glacial));
    float trackAbove = 10., trackMask = 0.;
    if(kind==0) {
      vec2 bank=surveyedBank(bankStrips,p.xz);
      float margin=bank.x;
      float reach=1.-smoothstep(900.,2900.,margin);
      float stage=bank.y;
      float wall=reach*mix(smoothstep(.035,.26,1.-geometric.y),smoothstep(.012,.10,1.-geometric.y),brack)*(1.-max(ice,glacial))*(1.-alpineZone);
      if(wall>.001) coastalBasalt(p.xz,p.y-stage,footprint,wall,vec3(0,1,0),albedo,n);
      albedo*=1.-.72*brack*wall;
      roughness=mix(roughness,max(roughness,.82),brack*wall);
      float above=p.y-stage;
      if(margin<230. && above<4. && glacial<.15 && alpineZone<.5) {
        above-=waterlineOffset(rel);
        float groundCover=(1.-smoothstep(.6,4.,above))*smoothstep(.63,.95,geometric.y)*(1.-glacial);
        bankRippleGain=1.-.85*brack;
        sortedBank(p.xz,above,footprint,groundCover,vec3(0,1,0),vec3(1,0,0),vec3(0,0,1),albedo,n,roughness);
        capillaryFilm(above,1.3,relief,albedo,roughness);
        trackAbove=above;
        trackMask=groundCover;
        if(dist < 6.0 && uMicroPom > .5 && groundCover > .005) {
          float ripWet = clamp(max(damp, 1. - smoothstep(.05, 1.35, above)), 0., 1.);
          applyRiparianMicroPom(p.xz, geometric, view, sunLocal, dist, footprint, groundCover, ripWet,
                                albedo, n, roughness, ao, lit);
        }
      }
    }
    vec3 thermalEmission=vec3(0.);
    if(thermalCount>0) thermalEmission=thermalRock(rel,1.-ao,0.,albedo,roughness);
    vec3 f0 = mix(vec3(.040), vec3(.020), max(damp, max(ice, glacial)));
    vec3 nWorld = toWorld * n;
#ifdef SHORE_TRACKS_ENABLED
    if(shoreTrackCount>0 && trackMask>.005) {
      float trackCavity=1.;
      applyShoreTracks(rel,radial,trackAbove,footprint,trackMask,albedo,nWorld,roughness,trackCavity);
      ao*=trackCavity;
    }
#endif
    vec3 halfway = normalize(viewWorld + sun);
    float NoL = max(dot(nWorld, sun), 0.), NoV = clamp(dot(nWorld, viewWorld), 1e-4, 1.);
    // Relief finer than a pixel widens the highlight instead of glittering.
    vec3 bendX = dFdx(nWorld), bendY = dFdy(nWorld);
    float alpha = sqrt(max(roughness * roughness, .003) * max(roughness * roughness, .003) + min(.5 * (dot(bendX, bendX) + dot(bendY, bendY)), .18));
    vec3 mirrorTerm = fresnelSchlick(f0, max(dot(viewWorld, halfway), 0.));
    vec3 direct = (albedo * (1. - mirrorTerm) + mirrorTerm * PI * distributionGGX(max(dot(nWorld, halfway), 0.), alpha) *
                                                    visibilityGGX(NoV, NoL, alpha)) * NoL;
    // Light enters the glacier and returns from depth as blue. It spreads
    // past the terminator of every sérac, shows through thin fins against
    // the star, and pools in the crevasses where the path is longest.
    float frozen = max(ice, glacial);
    float wrap = max(0., (dot(nWorld, sun) + .55) / 1.55) - NoL;
    float against = pow(max(dot(viewWorld, -sun), 0.), 3.);
    vec3 within = mix(vec3(.62, .84, .96), through*vec3(.54,.81,1.02), bareIce);
    direct += frozen * within * (wrap * mix(.45, .50, bareIce) + against * (1. - NoL) * mix(.10, .32, bareIce));
    if(snowPack>.01 && pixel<.22) {
      // One crystal per cell at its own seat. Lighting the whole cell would
      // flash an 8 cm square at boot distance, in rows along the wind.
      vec2 grains=windUV*12., cell=floor(grains);
      vec2 facets=vec2(hash(cell),hash(cell+vec2(71,93)))-.5;
      vec2 seat=.2+.6*vec2(hash(cell+vec2(13,37)),hash(cell+vec2(59,17)));
      float crystalSize=max(.16,.5*pixel*12.);
      float grain=1.-smoothstep(crystalSize,crystalSize+.12,length(fract(grains)-seat));
      vec3 crystal=normalize(nWorld+toWorld*vec3(facets.x,0,facets.y)*.85);
      direct+=vec3(5.4)*grain*snowPack*NoL*pow(max(dot(crystal,halfway),0.),730.)*(1.-smoothstep(.018,.22,pixel));
    }
    float serac=(1.-smoothstep(.28,.87,geometric.y))*(1.-basalSilt);
    direct+=bareIce*serac*through*vec3(.24,.56,.78)*(against*(1.-NoL)*.88+.26*wrap);
    vec3 deep = vec3(.010, .068, .132) * bareIce * (.26 + .95 * rift) * (.32 + .68 * max(sunLocal.y, 0.));
    float occlusion = ao * mix(1., .78 + .22 * relief, 1. - frozen) * (.08 + .92 * sqrt(opening));
    col = thermalEmission + direct * sunLight * lit +
          surfaceAmbient(albedo, f0, roughness, nWorld, viewWorld, radial, occlusion) +
          deep * sunLight * (.3 + .7 * lit) * (.16 + .84 * opening) +
          headlampSurface(rel, nWorld, viewWorld, albedo, roughness, f0);
    // Crisp high-albedo overcast snowfield & frosted glacial serac sky scatter
    // so upper glacier snowfields stay luminous white and vertical seracs glow frosty blue.
    vec3 skyBounce = skyIrradiance(radial, radial, sun);
    col += snowPack * mix(vec3(.08, .17, .27), vec3(1.18, 1.26, 1.34), alpineZone) * skyBounce * (1. - .48 * NoL * lit) * occlusion;
    col += bareIce * alpineZone * (1. - rift * .72) * vec3(.42, .72, .86) * skyBounce * (.62 + .38 * serac) * occlusion;
    if(kind==2)
      // Daylight from the mouth, turned once off wet rock.
      col += albedo * skyIrradiance(radial, radial, sun) * .55 * sqrt(sqrt(opening)) * (1. - .5 * opening);
    float rim = max(smoothstep(patchExtent - 1800., patchExtent - 180., boundary),
                    smoothstep(65000., 155000., eye.y));
    if (rim > 0.) {
      // Hand the shading over to the same survey-derived surface the globe
      // uses beyond the edge of this mesh.
      vec3 pa, pn; float pr;
      patchSurface(elevation, cliffColor, p.xz, p.y, pa, pn, pr);
      vec3 seam = pa * (max(dot(pn, sunLocal), 0.) * sunLight * lit +
                        skyIrradiance(toWorld * pn, radial, sun) * skyVisibility(radial, max(p.y, 0.)));
      col = mix(col, seam, rim);
      albedo=mix(albedo,pa,rim);
      nWorld=mix(nWorld,toWorld*pn,rim);
    }
    storeMaterial(albedo,nWorld);
#else
    float facing = max(0., dot(n, sunLocal));
    vec3 light = vec3(.55, .63, .72) * (.72 + .28 * max(n.y, 0.)) * ao +
                 vec3(1.36, 1.14, .86) * facing * shade * cloud;
    col = base * light * mix(.67, 1., exposure);
    col += vec3(.24, .24, .21) * wet * shade * pow(max(dot(reflect(-sunLocal, n), view), 0.), 18.);
    col += glacial * vec3(.04, .10, .11) * (1. - dust) * (.3 + .7 * exposure);
    col += max(ice, glacial) * vec3(.18, .16, .13) *
           pow(max(dot(reflect(-sunLocal, n), view), 0.), 11.) * shade;
#endif
  }
#ifndef SPHERICAL
  float heightFalloff = exp(-max(0., min(p.y, eye.y)) / 860.);
  float haze = 1. - exp(-dist * (.000027 + .000042 * heightFalloff));
  float west = pow(max(0., dot(-view, sunLocal)), 4.);
  col = mix(col, mix(vec3(.55, .647, .715), vec3(.86, .726, .55), west), haze);
  col = valleyAir(col, -view, dist);
#endif
  // The dither that hides the march steps takes a new phase with every
  // jittered frame, so the temporal resolve averages it away.
  float dither = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(.06711056, .00583715))) +
                       fract(dot(vp[2].xy, vec2(4099., 9173.))));
  vec2 mistA = spray(eye, -view, dist, plumes[0], dither), mistB = spray(eye, -view, dist, plumes[1], dither);
  // Distant misty waterfall plumes cascading into the Brackwater gorge bend.
  vec2 mistC = vec2(0);
#ifdef SPHERICAL
  if (length(eye.xz - vec2(3600., -1300.)) < 2800.) {
    vec3 gorgeOrigin = vec3(-2860., 10., 1260.);
    vec3 gSize = vec3(1450., 780., 1450.);
    vec3 gv = (eye - gorgeOrigin - vec3(0., 280., 0.)) / gSize, gd = (-view) / gSize;
    float gdd = dot(gd, gd), gmid = -dot(gv, gd) / gdd;
    float gnear2 = dot(gv + gd * gmid, gv + gd * gmid);
    if (gnear2 < 1.) {
      float gspan = sqrt((1. - gnear2) / gdd), glo = max(0., gmid - gspan), ghi = min(dist, gmid + gspan);
      if (glo < ghi) {
        float dens = 0., stepS = (ghi - glo) / 14.;
        for (int k = 0; k < 14; ++k) {
          vec3 gq = eye - gorgeOrigin + (-view) * (glo + (float(k) + dither) * stepS);
          float rise = max(0., gq.y);
          vec3 nq = vec3(gq.x * .0048, gq.y * .0034 - time * .05, gq.z * .0048);
          float warp = mistNoise(nq * .55);
          float veil = .55 * mistNoise(nq + vec3(warp * 1.4)) + .45 * mistNoise(nq * 2.1 + vec3(1.7, 3.1, .9));
          float hEnv = exp(-rise / (320. + 150. * veil)) * smoothstep(-30., 36., gq.y);
          float r2 = dot(gq.xz, gq.xz) / (480. * 480. + rise * rise * 1.25);
          float rEnv = exp(-r2 * (1.20 - .55 * veil)) * smoothstep(1.65, .35, r2 + .45 * (1. - veil));
          float streak = smoothstep(.20, .74, .64 * mistNoise(vec3(gq.x * .016 + warp, gq.y * .0020, gq.z * .016 - warp)) + .36 * veil);
          float floorMist = exp(-rise / 70.) * exp(-dot(gq.xz, gq.xz) / (920. * 920.)) * (.45 + .55 * veil);
          dens += (.0165 * hEnv * rEnv * streak + .0038 * floorMist) * stepS;
        }
        mistC = vec2(clamp(1. - exp(-dens), 0., .82), .88);
      }
    }
  }
  // Wispy wind-sheared white spindrift plumes blowing off the jagged right
  // alpine summit crest above the glacial cirque (world-ice, non-tiling).
  if (eye.z < -9200. && eye.z > -12800.) {
    vec3 spOrigin = vec3(-4650., 1720., -13150.);
    vec3 spSize = vec3(1950., 760., 1950.);
    vec3 sv = (eye - spOrigin) / spSize, sd = (-view) / spSize;
    float sdd = dot(sd, sd), smid = -dot(sv, sd) / sdd;
    float snear2 = dot(sv + sd * smid, sv + sd * smid);
    if (snear2 < 1.) {
      float sspan = sqrt((1. - snear2) / sdd), slo = max(0., smid - sspan), shi = min(dist, smid + sspan);
      if (slo < shi) {
        float dens = 0., stepS = (shi - slo) / 12.;
        for (int k = 0; k < 12; ++k) {
          vec3 sq = eye + (-view) * (slo + (float(k) + dither) * stepS);
          float agl = sq.y - heightAt(sq.xz);
          if (agl < -25. || agl > 420.) continue;
          // Stretch wisps along windward ridge shear (non-tiling multi-octave).
          vec3 wn = vec3(sq.x * .0022 - time * .018, sq.y * .0042, sq.z * .0015 + time * .012);
          float w0 = mistNoise(wn * .72);
          float w1 = mistNoise(wn * 1.85 + vec3(w0 * 1.6, -w0 * .7, w0 * 1.2));
          float w2 = mistNoise(wn * 4.1 + vec3(w1 * 1.3, w0 * .9, -w1 * 1.1));
          float wisps = smoothstep(.34, .80, .52 * w1 + .32 * w2 + .16 * w0);
          float hEnv = smoothstep(-20., 30., agl) * exp(-max(0., agl) / (130. + 110. * w0));
          vec3 relS = (sq - spOrigin) / spSize;
          float rEnv = smoothstep(1.0, .18, length(relS));
          dens += .0115 * wisps * wisps * hEnv * rEnv * stepS;
        }
        mistC = max(mistC, vec2(clamp(1. - exp(-dens), 0., .78), .98));
      }
    }
  }
#endif
  float mist = clamp(mistA.x + mistB.x + mistC.x, 0., .985);
#ifdef SPHERICAL
  // Droplets scatter forward: the cloud brightens toward the star and takes
  // the colour of the sky on its shaded side.
  float reaches = (mistA.x * mistA.y + mistB.x * mistB.y + mistC.x * mistC.y) / max(mistA.x + mistB.x + mistC.x, 1e-4);
  float forward = .55 + .45 * pow(max(dot(-viewWorld, sun), 0.), 3.);
  vec3 droplets = vec3(.92, .95, .96) * (sunColorAt(radial, p.y) * reaches * forward * (.25 + .75 * max(sunLocal.y, 0.)) +
                                         skyIrradiance(radial, radial, sun) * 2.1);
#else
  vec3 droplets = vec3(.80, .85, .84);
#endif
  col = mix(col, droplets, mist);
  color = vec4(col, exposureToSky);
}
)GLSL";
}
} // namespace watershed
