#pragma once
#include "outpost_gpu.hpp"
#include "planet_ecosystem.hpp"
#include "planet_forest_placement.hpp"
#include "planet_render_state.hpp"
#include "planet_tide_gate.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <unordered_map>

namespace planet {

// TerrainField reaches the shader as one line of text. Break it at statement
// ends so a compiler diagnostic points at a statement, and keep a copy of any
// source that fails beside the other temporary files.
inline std::string unfoldGLSL(const std::string &text) {
  std::string lines;
  int depth = 0;
  for (char c : text) {
    lines += c;
    depth += c == '(' ? 1 : c == ')' ? -1 : 0;
    if (depth == 0 && (c == ';' || c == '{' || c == '}'))
      lines += '\n';
  }
  return lines;
}
template <class... Stage>
std::unique_ptr<Program> buildProgram(const char *name, const Stage &...stage) {
  try {
    return std::make_unique<Program>(stage.c_str()...);
  } catch (const std::exception &error) {
    auto path = fs::temp_directory_path() / (std::string("outcrop-") + name);
    std::ofstream file(path);
    for (const std::string *source : {&stage...})
      file << *source << "\n// ----\n";
    throw std::runtime_error(std::string(name) + ": " + error.what() +
                             "\nSource written to " + path.string());
  }
}

inline std::unique_ptr<Program>
buildMeshProgram(const char *name, GLenum taskType, GLenum meshType,
                 const std::string &ts, const std::string &ms,
                 const std::string &fs) {
  try {
    Program::MeshStages stages{taskType, meshType,
                               ts.empty() ? nullptr : ts.c_str(), ms.c_str(),
                               fs.c_str()};
    return std::make_unique<Program>(stages);
  } catch (const std::exception &error) {
    auto path = fs::temp_directory_path() / (std::string("outcrop-") + name);
    std::ofstream file(path);
    if (!ts.empty())
      file << ts << "\n// ----\n";
    file << ms << "\n// ----\n" << fs << "\n// ----\n";
    throw std::runtime_error(std::string(name) + ": " + error.what() +
                             "\nSource written to " + path.string());
  }
}

// Uniform twins of field::FieldHost.
inline const std::string fieldHostGLSL = R"GLSL(
const float planetRadius = WORLD_RADIUS_M;
const int atlasIntervals = 384;
uniform sampler2DArray macroA, macroB;
uniform sampler2D elevation, rockDetail, corridors;
uniform vec3 jungleAxis, jungleEast, jungleNorth, desertAxis, desertEast, desertNorth,
             outbackAxis, mountainAxis, mountainEast, mountainNorth,
             windMain, windCross, windBack, windOutback;
vec4 atlasTexel(int set, int face, ivec2 q) {
  return set == 0 ? texelFetch(macroA, ivec3(q, face), 0) : texelFetch(macroB, ivec3(q, face + (set == 2 ? 6 : 0)), 0);
}
float surveyDetail(vec2 k) {
  vec2 cell = floor(k), f = k - cell;
  ivec2 i = ivec2(cell) & 511, j = (i + 1) & 511;
  float a = texelFetch(rockDetail, i, 0).r, b = texelFetch(rockDetail, ivec2(j.x, i.y), 0).r,
        c = texelFetch(rockDetail, ivec2(i.x, j.y), 0).r, e = texelFetch(rockDetail, j, 0).r;
  return mix(mix(a, b, f.x), mix(c, e, f.x), f.y);
}
float surveyVertex(vec2 p) {
  vec2 v = clamp((p + 24576.) / 24., 0., 2048.);
  ivec2 i = min(ivec2(v), ivec2(2047)); vec2 f = v - vec2(i);
  float a = texelFetch(elevation, i, 0).r, b = texelFetch(elevation, i + ivec2(1, 0), 0).r,
        c = texelFetch(elevation, i + ivec2(0, 1), 0).r, e = texelFetch(elevation, i + ivec2(1), 0).r;
  float y = f.x + f.y < 1. ? a + (b - a) * f.x + (c - a) * f.y : e + (c - e) * (1. - f.x) + (b - e) * (1. - f.y);
  vec2 k = vec2(p.x + .29 * p.y + .18 * y, p.y - .23 * p.x - .21 * y) / 3.;
  return y + (1.8 + min(17., .30 * (abs(b - a) + abs(c - a)))) * surveyDetail(k);
}
float surveyGround(vec2 p) {
  vec2 k = floor(p / 6.) * 6., f = (p - k) / 6.;
  float b = surveyVertex(k + vec2(6, 0)), c = surveyVertex(k + vec2(0, 6));
  if (f.x + f.y < 1.) { float a = surveyVertex(k); return a + (b - a) * f.x + (c - a) * f.y; }
  float a = surveyVertex(k + 6.); return a + (c - a) * (1. - f.x) + (b - a) * (1. - f.y);
}
vec2 corridorAt(vec2 p) {
  vec2 v = (p + 24576.) / 96.;
  ivec2 k = clamp(ivec2(v), ivec2(0), ivec2(511)); vec2 f = v - vec2(k);
  return mix(mix(texelFetch(corridors, k, 0).rg, texelFetch(corridors, k + ivec2(1, 0), 0).rg, f.x),
             mix(texelFetch(corridors, k + ivec2(0, 1), 0).rg, texelFetch(corridors, k + ivec2(1), 0).rg, f.x), f.y);
}
)GLSL";

// Cube-face frame shared by the bake and every shader that reads a tile. A
// normal is stored as its two components along tu and tv.
inline constexpr char faceFrameGLSL[] = R"GLSL(
vec3 faceAxisU(int face) {
  return face == 0 ? vec3(0, 0, -1) : face == 1 ? vec3(0, 0, 1) : face == 5 ? vec3(-1, 0, 0) : vec3(1, 0, 0);
}
vec3 faceAxisV(int face) {
  return face == 2 ? vec3(0, 0, 1) : face == 3 ? vec3(0, 0, -1) : vec3(0, -1, 0);
}
vec3 faceOrigin(int face) {
  return face == 0 ? vec3(1, 0, 0) : face == 1 ? vec3(-1, 0, 0) : face == 2 ? vec3(0, 1, 0)
       : face == 3 ? vec3(0, -1, 0) : face == 4 ? vec3(0, 0, 1) : vec3(0, 0, -1);
}
void faceFrame(int face, vec2 s, out vec3 d, out vec3 tu, out vec3 tv) {
  vec3 eu = faceAxisU(face), ev = faceAxisV(face);
  d = normalize(faceOrigin(face) + eu * s.x + ev * s.y);
  tu = normalize(eu - d * dot(d, eu));
  tv = cross(d, tu);
  if (dot(tv, ev) < 0.) tv = -tv;
}
)GLSL";

// Direction of a point on a cube face, in doubles: the six charts of
// cubeAxis.
inline constexpr char cubeDirGLSL[] = R"GLSL(
dvec3 cubeDirD(int face, dvec2 s) {
  dvec3 q = face == 0 ? dvec3(1, -s.y, -s.x) : face == 1 ? dvec3(-1, -s.y, s.x) : face == 2 ? dvec3(s.x, 1, s.y)
          : face == 3 ? dvec3(s.x, -1, -s.y) : face == 4 ? dvec3(s.x, -s.y, 1) : dvec3(-s.x, -s.y, -1);
  return q * inversesqrt(dot(q, q));
}
)GLSL";
inline const std::string tileJobGLSL = std::string(R"GLSL(
struct TileJob { dvec4 rect; vec4 info; }; // u0, v0, span, face | texel metres, layer, level, 0
layout(std140, binding = 0) uniform Jobs { TileJob job[32]; };
)GLSL") + cubeDirGLSL;

// Pass 1: evaluate the terrain field over a tile and a four-sample margin.
inline std::string tileSynthSource(bool edited = false) {
  const std::string forest =
      edited ? "\n#define forestCanopy outpostNativeCanopy\n" + forestBakeGLSL +
                   R"GLSL(
#undef forestCanopy
vec2 forestCanopy(int face, dvec2 uv, dvec3 dir, float texel) {
  if (outpostEcology(dir).x > 0.) return vec2(0.);
  return outpostNativeCanopy(face,uv,dir,texel);
}
)GLSL"
             : forestBakeGLSL;
  return std::string(R"GLSL(#version 460 core
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(rg8, binding=4) uniform writeonly image2DArray canopyOut;
layout(rg32f, binding = 0) uniform writeonly image2DArray scratchHeight;
layout(rgba16f, binding = 1) uniform writeonly image2DArray scratchCover;
layout(rgba16f, binding = 2) uniform writeonly image2DArray scratchTrait;
layout(rgba16f, binding = 3) uniform writeonly image2DArray scratchZone;
)GLSL") + tileJobGLSL +
         faceFrameGLSL + fieldHostGLSL +
         unfoldGLSL(edited ? outpost::terrainGLSL(true)
                           : field::terrainFieldGLSL()) +
         forest + R"GLSL(
void main() {
  ivec3 id = ivec3(gl_GlobalInvocationID);
  TileJob j = job[id.z];
  dvec2 st = (dvec2(id.xy) - 4.) / 127.;
  Ground g = ground(cubeDirD(int(j.rect.w), j.rect.xy + st * j.rect.z), j.info.x);
  if(all(greaterThanEqual(id.xy,ivec2(4))) && all(lessThan(id.xy,ivec2(132)))) {
    dvec2 uv=j.rect.xy+st*j.rect.z;
    int face=int(j.rect.w);
    vec2 crown=forestCanopy(face,uv,cubeDirD(face,uv),j.info.x);
    if(crown.y>0.) {
      dvec3 site=cubeDirD(face,uv)*double(planetRadius);
      // Stands, groves and crowns. The shell adds the finer clusters, and
      // each band fades once the tile texel cannot resolve it.
      float stands=lnoise(site,520.,j.info.x,6113u);
      float broad=lnoise(site,213.,j.info.x,8321u);
      float fine=lnoise(site+dvec3(19.,-13.,7.)*double(broad),29.,j.info.x,9127u);
      crown.x*=1.+.16*stands+.12*broad+.08*fine;
    }
    imageStore(canopyOut,ivec3(id.xy-4,int(j.info.y)),vec4(crown,0,0));
  }
  imageStore(scratchHeight, id, vec4(g.h, g.overlay, 0, 0));
  imageStore(scratchCover, id, g.cover);
  imageStore(scratchTrait, id, g.trait);
  imageStore(scratchZone, id, g.zone);
}
)GLSL";
}

// Global elevation for shadows and reflections beyond the cascades: one cube
// map of the same field, filtered to its own sample spacing. The first pass
// bakes cover-weighted crown height at a quarter of the resolution. The second
// adds it to every forested texel, so the shadow ray reads ground and canopy
// from one fetch.
inline std::string farFieldSource() {
  return std::string(R"GLSL(#version 460 core
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(r16f, binding = 0) uniform writeonly imageCube farOut;
layout(r8,binding=1) uniform writeonly imageCube farCanopyOut;
layout(binding=11) uniform samplerCube farCanopyIn;
uniform float farTexel;
uniform int crownPass;
)GLSL") + faceFrameGLSL +
         cubeDirGLSL + fieldHostGLSL + unfoldGLSL(field::terrainFieldGLSL()) +
         forestBakeGLSL + R"GLSL(
void main() {
  ivec3 id = ivec3(gl_GlobalInvocationID);
  int face = id.z;
  if(crownPass==1) {
    dvec2 uv=(dvec2(id.xy)+.5)/double(imageSize(farCanopyOut).x)*2.-1.;
    float shrink=pow(float(dot(uv,uv))+1.,-.75);
    vec2 c=forestCanopy(face,uv,cubeDirD(face,uv),4.*farTexel*shrink);
    imageStore(farCanopyOut,id,vec4(c.x*c.y));
    return;
  }
  dvec2 s = (dvec2(id.xy) + .5) / double(imageSize(farOut).x) * 2. - 1.;
  dvec3 q = face == 0 ? dvec3(1, -s.y, -s.x) : face == 1 ? dvec3(-1, -s.y, s.x) : face == 2 ? dvec3(s.x, 1, s.y)
          : face == 3 ? dvec3(s.x, -1, -s.y) : face == 4 ? dvec3(s.x, -s.y, 1) : dvec3(-s.x, -s.y, -1);
  float shrink = pow(float(dot(q, q)), -.75);
  dvec3 dir = q * inversesqrt(dot(q, q));
  float h = ground(dir, farTexel * shrink).h;
  // Crowns stand only on tree sites. Keep bare summits and the sea floor exact
  // where bilinear filtering would spread a neighbouring stand across them.
  if(h >= 4. && h <= 1449.875) h += 64. * textureLod(farCanopyIn, vec3(dir), 0.).r;
  imageStore(farOut, id, vec4(h));
}
)GLSL";
}

// Snow lies above 2,350 m on average. A tile stores the local departure of
// that line in the alpha of its albedo, 800 m either way across the range.
inline constexpr char snowLineGLSL[] = R"GLSL(
const float snowLineMean = 2350., snowLineScale = 1. / 1600.;
)GLSL";

// Pass 2: normal, occlusion and the baked surface description.
inline std::string tileDeriveSource() {
  return std::string(R"GLSL(#version 460 core
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(binding = 5) uniform sampler2DArray scratchHeight;
layout(binding = 6) uniform sampler2DArray scratchCover;
layout(binding = 7) uniform sampler2DArray scratchTrait;
layout(binding = 8) uniform sampler2DArray scratchZone;
layout(r32f, binding = 0) uniform writeonly image2DArray heightOut;
layout(rg16_snorm, binding = 1) uniform writeonly image2DArray normOut;
layout(rgba8, binding = 2) uniform writeonly image2DArray albedoOut;
layout(rgba8, binding = 3) uniform writeonly image2DArray paramOut;
)GLSL") + tileJobGLSL +
         faceFrameGLSL + snowLineGLSL + fieldHostGLSL +
         unfoldGLSL(field::fieldNoiseGLSL) + field::ecologyGLSL + R"GLSL(
float heightAt(ivec3 c, int dx, int dy) { return texelFetch(scratchHeight, c + ivec3(dx, dy, 0), 0).r; }
void main() {
  ivec3 id = ivec3(gl_GlobalInvocationID);
  TileJob j = job[id.z];
  ivec3 c = ivec3(id.xy + 4, id.z);
  int face = int(j.rect.w);
  float texel = j.info.x;
  dvec2 uvD = j.rect.xy + dvec2(id.xy) / 127. * j.rect.z;
  dvec3 dirD = cubeDirD(face, uvD);
  dvec3 p = dirD * double(planetRadius);
  float h = texelFetch(scratchHeight, c, 0).r;
  float hl = heightAt(c, -1, 0), hr = heightAt(c, 1, 0), hd = heightAt(c, 0, -1), hu = heightAt(c, 0, 1);

  // World normal from the height differences along the two face directions.
  vec3 eu = faceAxisU(face), ev = faceAxisV(face);
  vec3 q = faceOrigin(face) + eu * float(uvD.x) + ev * float(uvD.y);
  float len = length(q);
  vec3 d = q / len;
  float span = 2. * float(j.rect.z) / 127.;
  vec3 pu = (eu - d * dot(d, eu)) / len * ((planetRadius + h) * span) + d * (hr - hl);
  vec3 pv = (ev - d * dot(d, ev)) / len * ((planetRadius + h) * span) + d * (hu - hd);
  vec3 n = normalize(cross(pu, pv));
  n *= sign(dot(n, d));
  vec3 fd, tu, tv;
  faceFrame(face, vec2(uvD), fd, tu, tv);

  // Curvature at one and four samples: crevices, column joints and gullies
  // lose sky; arêtes and brinks weather pale.
  float ring = .25 * (hl + hr + hd + hu) - h;
  float wide = .125 * (heightAt(c, -4, 0) + heightAt(c, 4, 0) + heightAt(c, 0, -4) + heightAt(c, 0, 4) +
                       heightAt(c, -3, -3) + heightAt(c, 3, -3) + heightAt(c, -3, 3) + heightAt(c, 3, 3)) - h;
  float crevice = clamp(ring / (.30 * texel), -1., 1.), hollow = clamp(wide / (1.5 * texel), -1., 1.);
  float cavity = clamp(1. - .50 * max(crevice, 0.) - .38 * max(hollow, 0.), 0., 1.);
  float brink = clamp(.6 * max(-crevice, 0.) + .5 * max(-hollow, 0.), 0., 1.);
  vec4 cover = texelFetch(scratchCover, c, 0), trait = texelFetch(scratchTrait, c, 0),
       zone = texelFetch(scratchZone, c, 0);
  float wet = zone.x, dry = zone.y, belt = zone.z;
  float sand = cover.x, cliff = cover.y, salt = cover.z, alluvium = cover.w;
  float talus = trait.x, moisture = trait.z, drainage = trait.w;
  // Tone varies at every scale from a province down to a hillside, so a
  // continent seen from orbit is not a quilt of one patch size.
  float broadTone = 1.25 * fbm(p, 140000., 8, .64, texel, 801u);
  float patchy = fbm(p, 1400., 5, .60, texel, 802u);
  float fleck = fbm(p, 64., 4, .60, texel, 803u);
  float mottle = clamp(.5 + .9 * patchy + .45 * fleck, 0., 1.);

  // Open plains: slate regolith under sage mineral crust, rusted on rises.
  vec3 albedo = mix(vec3(.066, .086, .094), vec3(.172, .214, .150), smoothstep(-.28, .34, broadTone + .45 * patchy));
  albedo = mix(albedo, vec3(.238, .118, .074), .52 * smoothstep(-.05, .50, .8 * patchy - .55 * broadTone + .2 * brink));
  albedo = mix(albedo, vec3(.345, .330, .262), .22 * smoothstep(-.10, .60, .6 * fleck + .5 * patchy));
  albedo = mix(albedo, vec3(.040, .060, .064), .55 * drainage * (1. - dry));
  float roughness = .90, fineness = .58;

  // Monsoon lowlands: olive terraces above silt bars, clay flats with
  // verdigris films where they stay wet, darker ooze in the creeks.
  vec3 soil = mix(vec3(.060, .104, .082), vec3(.168, .190, .098), mottle);
  soil = mix(soil, vec3(.290, .245, .130), .5 * smoothstep(.30, .62, patchy + .6 * broadTone));
  // Mud is baked dry. The moisture channel darkens and glazes it at draw
  // time, where rain can add to it.
  vec3 mud = mix(vec3(.300, .258, .198), vec3(.225, .215, .180), smoothstep(.15, .85, moisture));
  mud = mix(mud, vec3(.130, .300, .210), .50 * smoothstep(.25, .7, moisture) * smoothstep(-.10, .30, patchy));
  mud = mix(mud, vec3(.380, .330, .250), (1. - moisture) * .45 * smoothstep(-.1, .6, fleck + .3 * patchy));
  vec3 lowland = mix(soil, mud, alluvium);
  lowland = mix(lowland, vec3(.110, .130, .125), .6 * drainage * alluvium);
  albedo = mix(albedo, lowland, wet);
  roughness = mix(roughness, mix(.86, .58, alluvium), wet);
  fineness = mix(fineness, mix(.62, .93, alluvium), wet);

  // Dry provinces: desert pavement, rich golden-ochre erg sand with dark
  // basalt-silt/heavy-mineral streaks swept into troughs, and low-basin
  // pale turquoise-ivory evaporite pans (never painting salt crust on elevated
  // mesa terrace treads or steep dune flanks). Bench zero is the pan floor:
  // its low swells (strataMx = trait.y < .8) stay crust, and only the treads
  // above the first riser carry mesa-cap dust.
  float tileGrade = sqrt(max(0., 1. - dot(n, d) * dot(n, d))) / max(.05, dot(n, d));
  float mesaBench = smoothstep(.80, .96, trait.y);
  float flatBasin = 1. - smoothstep(.42, .62, tileGrade);
  float panSalt = salt * (1. - mesaBench) * (1. - smoothstep(.08, .26, cliff)) * flatBasin;
  float ergSand = clamp(sand + salt * (1. - flatBasin) * (1. - mesaBench) * (1. - smoothstep(.08, .26, cliff)), 0., 1.);
  float mesaTread = salt * mesaBench;
  vec3 pavement = mix(vec3(.285, .175, .112), vec3(.495, .325, .195), mottle);
  vec3 mesaCapDust = mix(vec3(.38, .28, .18), vec3(.58, .46, .32), mottle);
  vec3 dune = mix(vec3(.705, .412, .148), vec3(.565, .278, .102), smoothstep(-.24, .32, broadTone));
  dune = mix(dune, vec3(.785, .515, .225), .44 * smoothstep(-.05, .48, patchy) + .30 * brink);
  // Aperiodic dark basalt-silt & heavy-mineral sand lenses in dune troughs.
  float mineralStreak = smoothstep(.24, .88, 1. - cavity) * (.55 + .45 * smoothstep(-.15, .45, -patchy)) +
                        .26 * smoothstep(.16, .62, -fleck) * smoothstep(.05, .55, 1. - brink);
  dune = mix(dune, vec3(.245, .142, .072), clamp(mineralStreak * .40, 0., .44));
  // Bright sunlit chalk-white/ivory evaporite salt crust with subtle icy-aqua brine tint.
  vec3 crust = mix(vec3(.94, .92, .88), vec3(.82, .88, .87), smoothstep(-.15, .42, patchy));
  crust = mix(crust, vec3(.58, .85, .85), .38 * smoothstep(.14, .66, fleck + .5 * patchy) + .32 * drainage);
  // Bright frosty white crystalline efflorescence rim strictly along evaporite margins.
  float saltEdge = smoothstep(.18, .48, panSalt) * (1. - smoothstep(.56, .88, panSalt));
  crust = mix(crust, vec3(.98, .97, .94), .84 * saltEdge);
  vec3 arid = mix(pavement, dune, ergSand);
  arid = mix(arid, mesaCapDust, mesaTread * .85);
  arid = mix(arid, crust, smoothstep(.16, .62, panSalt));
  albedo = mix(albedo, arid, dry);
  roughness = mix(roughness, mix(mix(mix(.84, .74, ergSand), .88, mesaTread), mix(.30, .14, mottle), panSalt), dry);
  fineness = mix(fineness, mix(mix(mix(.50, 1., ergSand), .32, mesaTread), .88, panSalt), dry);

  // Scarps are baked as their mean rock. The bedding itself is drawn per
  // pixel from true elevation, where a wall a few samples wide still shows
  // every flow.
  vec3 rock = mix(vec3(.052, .050, .056), vec3(.420, .300, .236), smoothstep(.25, .75, dry));
  rock = mix(rock, mix(vec3(.050, .062, .060), vec3(.150, .160, .132), mottle), wet * (1. - dry));
  albedo = mix(albedo, rock, cliff);
  roughness = mix(roughness, .55, cliff);
  fineness = mix(fineness, .0, cliff);
  vec3 scree = mix(vec3(.076, .082, .090), vec3(.148, .145, .140), mottle);
  albedo = mix(albedo, scree, talus);
  roughness = mix(roughness, .92, talus);
  fineness = mix(fineness, .26, talus);
  // Bench tops between the scarps: cool dark frost-heaved volcanic charcoal-slate
  // scree (matches rift valley floor & alpine moraine benches, zero beige mud).
  float bench = belt * (1. - cliff) * (1. - talus);
  vec3 benchSoil = mix(vec3(.056, .064, .072), vec3(.118, .122, .126), mottle);
  benchSoil = mix(benchSoil, vec3(.168, .134, .092), .14 * smoothstep(.46, .78, fleck + .3 * patchy) * cavity);
  albedo = mix(albedo, benchSoil, bench * (1. - wet) * (1. - dry));

  // Mineral evaporite brine benches along highland rift lakes: crisp pale
  // chalk-white inner crusts bordered by warm golden-ochre mineral shelves.
  float sinter = salt * (1. - dry);
  vec3 spring = mix(vec3(.500, .310, .110), vec3(.720, .660, .460), smoothstep(.42, .64, salt));
  spring = mix(spring, vec3(.900, .895, .835), smoothstep(.62, .88, salt));
  albedo = mix(albedo, spring, smoothstep(.02, .22, sinter));
  roughness = mix(roughness, .42, sinter);
  fineness = mix(fineness, .85, sinter);
  // Strand and sea bed.
  float beach = (1. - smoothstep(1.5, 9., h)) * (1. - cliff) * (1. - alluvium) * (1. - .8 * belt);
  albedo = mix(albedo, mix(vec3(.335, .322, .214), vec3(.470, .420, .285), mottle), beach * smoothstep(-2., 1.5, h));
  fineness = mix(fineness, .95, beach);
  if (h < 0.) {
    float grade = length(vec2(hr-hl, hu-hd)) / max(.02, 2.*texel);
    EcoMarine habitat = evaluateMarine(d,n,-h,grade,hollow,cover.y,trait.y,trait.w,zone.x);
    EcoReef guild = evaluateReef(habitat,-h,grade,mottle,cover.w);
    vec3 sandBed = mix(vec3(.31,.28,.19), vec3(.62,.58,.39), mottle);
    vec3 sediment = mix(vec3(.078,.077,.069), vec3(.19,.155,.119), mottle);
    vec3 basalt = mix(vec3(.041,.049,.059), vec3(.16,.137,.119), .5+.4*sin(.34*h+3.*patchy));
    vec3 marine = mix(sediment, sandBed, cover.x);
    marine = mix(marine, basalt, clamp(cover.y + .7*grade, 0., 1.));
    marine = mix(marine, vec3(.23,.17,.125), .44*guild.reef);
    marine = mix(marine, vec3(.071,.17,.079), clamp(guild.seagrass+guild.kelp,0.,.72));
    marine = mix(marine, vec3(.038,.048,.046), clamp(guild.vent+guild.nodule*cover.w,0.,1.));
    albedo = mix(albedo, marine, smoothstep(0.,2.,-h));
    roughness = mix(.84,.53,guild.reef + .6*guild.vent);
    fineness = clamp(.93 - .59*guild.nodule - .34*guild.reef - .21*guild.kelp,0.,1.);
    moisture = 1.;
  }
  albedo *= mix(.70, 1., cavity) * (1. + .10 * brink);

  // No snow is baked. A tile is a map seen from above, and a wall has no
  // area in it: whatever lies on the rim would be drawn down the whole face.
  // The tile records only how far the snow line stands from its mean here,
  // a field that varies over a hillside or more. Every pixel then settles
  // its own snow from the height and the facing of the surface it shows.
  float line = 420. * broadTone + 160. * patchy;

  float wetness = clamp(max(moisture, .5 * drainage * (1. - dry)), 0., 1.);
  ivec3 texel3 = ivec3(id.xy, int(j.info.y));
  imageStore(heightOut, texel3, vec4(h));
  imageStore(normOut, texel3, vec4(dot(n, tu), dot(n, tv), 0, 0));
  imageStore(albedoOut, texel3, vec4(sqrt(clamp(albedo, 0., 1.)), clamp(.5 + line * snowLineScale, 0., 1.)));
  // Deep tiles carry vent heat in the otherwise saturated wetness channel.
  imageStore(paramOut, texel3, vec4(roughness, fineness, cavity, h < -120. ? trait.y : wetness));
}
)GLSL";
}

// Pass 3: one mip level of the three arrays. Normals that disagree inside a
// footprint widen the highlight instead of flickering.
inline constexpr char tileReduceSource[] = R"GLSL(#version 460 core
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(binding = 5) uniform sampler2DArray normIn;
layout(binding = 6) uniform sampler2DArray albedoIn;
layout(binding = 7) uniform sampler2DArray paramIn;
layout(rg16_snorm, binding = 0) uniform writeonly image2DArray normOut;
layout(rgba8, binding = 1) uniform writeonly image2DArray albedoOut;
layout(rgba8, binding = 2) uniform writeonly image2DArray paramOut;
layout(binding=8) uniform sampler2DArray canopyIn;
layout(rg8,binding=3) uniform writeonly image2DArray canopyOut;
uniform int sourceLevel;
struct TileJob { dvec4 rect; vec4 info; };
layout(std140, binding = 0) uniform Jobs { TileJob job[32]; };
void main() {
  ivec3 id = ivec3(gl_GlobalInvocationID);
  int layer = int(job[id.z].info.y);
  if (any(greaterThanEqual(id.xy, imageSize(canopyOut).xy))) return;
  float cover=0.,heightMoment=0.,highest=0.;
  for(int k=0;k<4;++k) {
    vec2 c=texelFetch(canopyIn,ivec3(2*id.xy+ivec2(k&1,k>>1),layer),sourceLevel).rg;
    heightMoment+=c.r*c.g; cover+=c.g; highest=max(highest,c.r);
  }
  imageStore(canopyOut,ivec3(id.xy,layer),vec4(cover>0.?heightMoment/cover:highest,.25*cover,0,0));
  if(sourceLevel>=3) return;
  vec4 n = vec4(0), a = vec4(0), q = vec4(0);
  float spread = 0.;
  for (int k = 0; k < 4; ++k) {
    ivec3 s = ivec3(id.xy * 2 + ivec2(k & 1, k >> 1), layer);
    vec4 v = texelFetch(normIn, s, sourceLevel);
    a += texelFetch(albedoIn, s, sourceLevel);
    q += texelFetch(paramIn, s, sourceLevel);
    n += v;
    spread += dot(v.xy, v.xy);
  }
  n *= .25; a *= .25; q *= .25;
  float variance = max(0., .25 * spread - dot(n.xy, n.xy));
  q.x = sqrt(clamp(q.x * q.x + 1.6 * variance, 0., 1.));
  imageStore(normOut, ivec3(id.xy, layer), n);
  imageStore(albedoOut, ivec3(id.xy, layer), a);
  imageStore(paramOut, ivec3(id.xy, layer), q);
}
)GLSL";

// Least-recently-used store of baked terrain tiles. Each slot holds one
// quadtree node at 128 x 128: height in R32F; the normal in the face frame
// as RG16_SNORM; albedo and the local snow line in RGBA8; roughness, grain,
// cavity and moisture in RGBA8. That is 16 bytes a sample. A ground-level
// view with its shadow casters keeps about 1,500 nodes alive.
class TileCache {
public:
  static constexpr int resolution = 128, margin = 4,
                       padded = resolution + 2 * margin, levels = 4, batch = 32,
                       farSide = 2048, canopyLevels = 8;
  struct Request {
    uint64_t key;
    double u, v, span;
    int face, level;
    float texel, priority;
  };

private:
  struct Job {
    double rect[4];
    float info[4];
    float pad[4];
  };
  static_assert(sizeof(Job) == 64);
  struct Slot {
    uint64_t key = ~0ull, used = 0;
    uint64_t bake = 0; // which bake filled the layer; 0 before the first
  };
  uint64_t bakeCount = 0;
  std::unique_ptr<Program> synth, editedSynth, derive, reduce;
  // Baked heights copied to the CPU ahead of need. readHeights() waits for
  // every frame the GPU has queued, 25 ms on a busy GPU. A copy is written by
  // a compute pass into a mapped buffer instead, and its fence tells when the
  // pass has run, so nothing waits.
  struct HeightCopy {
    GLuint buffer = 0, view = 0;
    const float *mapped = nullptr;
    GLsync fence = nullptr;
    int layer = -1;
    uint64_t bake = 0, used = 0;
  };
  std::array<HeightCopy, 16> heightCopies{};
  std::unique_ptr<Program> copyHeights;
  uint64_t copiesUsed = 0, copiesDiffer = 0;
  const Geography &field;
  GLuint footprints = 0;
  GLuint canopy = 0, waterways = 0, climate = 0;
  GLuint arrays[4]{}, scratch[4]{}, jobs = 0, macro[2]{}, far = 0;
  std::array<GLuint, 3> survey;
  std::vector<Slot> slots;
  std::unordered_map<uint64_t, int> resident;
  std::vector<int> spare;

  static void nearest(GLenum target) {
    for (auto key : {GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER})
      glTexParameteri(target, key, GL_NEAREST);
    for (auto key : {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T})
      glTexParameteri(target, key, GL_CLAMP_TO_EDGE);
  }
public:
  // Any program that includes fieldHostGLSL evaluates the terrain field
  // itself. fieldInputs names its samplers and frames once; bindField puts
  // the textures on units zero to four before each use.
  static void fieldInputs(Program &p, const Geography &g) {
    p.use();
    int unit = 0;
    for (auto name :
         {"macroA", "macroB", "elevation", "rockDetail", "corridors"})
      glUniform1i(p.loc(name), unit++);
    auto set = [&](const char *name, field::vec3 v) {
      p.set(name, V3{v.x, v.y, v.z});
    };
    const auto &t = g.terrain;
    set("jungleAxis", t.jungleAxis);
    set("jungleEast", t.jungleEast);
    set("jungleNorth", t.jungleNorth);
    set("desertAxis", t.desertAxis);
    set("desertEast", t.desertEast);
    set("desertNorth", t.desertNorth);
    set("outbackAxis", t.outbackAxis);
    set("mountainAxis", t.mountainAxis);
    set("mountainEast", t.mountainEast);
    set("mountainNorth", t.mountainNorth);
    set("windMain", t.windMain);
    set("windCross", t.windCross);
    set("windBack", t.windBack);
    set("windOutback", t.windOutback);
  }
  void bindField() const {
    for (int i = 0; i < 2; ++i) {
      glActiveTexture(GL_TEXTURE0 + i);
      glBindTexture(GL_TEXTURE_2D_ARRAY, macro[i]);
    }
    for (int i = 0; i < 3; ++i) {
      glActiveTexture(GL_TEXTURE2 + i);
      glBindTexture(GL_TEXTURE_2D, survey[i]);
    }
  }

private:
  static void forestInputs(Program &p) {
    const auto rings = flora::forestRings();
    p.use();
    p.set("cohortCells", V3{float(rings[1].cells), float(rings[2].cells),
                            float(rings[3].cells)});
    p.set("gateExtent", TideGate::halfX + 80, TideGate::halfZ + 80);
  }

  void run(const std::vector<Request> &work, const std::vector<int> &layer,
           bool edited) {
    static constexpr GLenum formats[] = {GL_RG32F, GL_RGBA16F, GL_RGBA16F,
                                         GL_RGBA16F},
                            stored[] = {GL_R32F, GL_RG16_SNORM, GL_RGBA8,
                                        GL_RGBA8};
    for (size_t first = 0; first < work.size(); first += batch) {
      int count = int(std::min<size_t>(batch, work.size() - first));
      std::array<Job, batch> block{};
      for (int i = 0; i < count; ++i) {
        const auto &r = work[first + i];
        block[i] = {{r.u, r.v, r.span, double(r.face)},
                    {r.texel, float(layer[first + i]), float(r.level), 0},
                    {}};
      }
      glBindBuffer(GL_UNIFORM_BUFFER, jobs);
      glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof(Job) * count, block.data());
      glBindBufferBase(GL_UNIFORM_BUFFER, 0, jobs);
      (edited ? editedSynth : synth)->use();
      if (edited)
        bindOutposts();
      glBindTextureUnit(9, climate);
      glBindTextureUnit(10, waterways);
      glBindImageTexture(4, canopy, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RG8);
      bindField();
      for (int i = 0; i < 4; ++i)
        glBindImageTexture(i, scratch[i], 0, GL_TRUE, 0, GL_WRITE_ONLY,
                           formats[i]);
      glDispatchCompute(padded / 8, padded / 8, count);
      glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                      GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
      derive->use();
      for (int i = 0; i < 4; ++i) {
        glActiveTexture(GL_TEXTURE5 + i);
        glBindTexture(GL_TEXTURE_2D_ARRAY, scratch[i]);
      }
      for (int i = 0; i < 4; ++i)
        glBindImageTexture(i, arrays[i], 0, GL_TRUE, 0, GL_WRITE_ONLY,
                           stored[i]);
      glDispatchCompute(resolution / 8, resolution / 8, count);
      reduce->use();
      for (int i = 0; i < 3; ++i) {
        glActiveTexture(GL_TEXTURE5 + i);
        glBindTexture(GL_TEXTURE_2D_ARRAY, arrays[1 + i]);
      }
      glBindTextureUnit(8, canopy);
      for (int level = 1; level < canopyLevels; ++level) {
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                        GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        glUniform1i(reduce->loc("sourceLevel"), level - 1);
        glBindImageTexture(3, canopy, level, GL_TRUE, 0, GL_WRITE_ONLY, GL_RG8);
        for (int i = 0; level < levels && i < 3; ++i)
          glBindImageTexture(i, arrays[1 + i], level, GL_TRUE, 0, GL_WRITE_ONLY,
                             stored[1 + i]);
        int groups = ((resolution >> level) + 7) / 8;
        glDispatchCompute(groups, groups, count);
      }
    }
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                    GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    glActiveTexture(GL_TEXTURE0);
  }

public:
  static uint64_t key(int face, int level, uint32_t ix, uint32_t iy) {
    return uint64_t(face) << 59 | uint64_t(level) << 54 | uint64_t(ix) << 27 |
           iy;
  }
  // The parent of a node, and where the node sits inside it.
  static uint64_t parent(uint64_t k) {
    uint64_t level = k >> 54 & 31, ix = k >> 27 & 0x7ffffff, iy = k & 0x7ffffff;
    return (k >> 59) << 59 | (level - 1) << 54 | (ix >> 1) << 27 | iy >> 1;
  }
  static int levelOf(uint64_t k) { return int(k >> 54 & 31); }

  // A cube tile is the normalized cone over its four corners. A spherical
  // cap enclosing those corners also encloses the whole tile. Include its
  // four scratch texels and the five metres used by canopy slope probes.
  static double tileReach(int face, double u, double v, double span,
                          Axis centre) {
    double half = span * (.5 + double(margin) / (resolution - 1));
    double chord2 = 0.;
    for (double dv : {-half, half})
      for (double du : {-half, half}) {
        Axis delta = cubeAxis(face, u + du, v + dv) - centre;
        chord2 = std::max(chord2, inner(delta, delta));
      }
    return radius * std::sqrt(chord2) + 5.;
  }
  static bool affected(uint64_t key,
                       const std::vector<outpost::Change> &changes,
                       size_t first, bool wholeTile) {
    int face = int(key >> 59);
    double span = std::ldexp(2., -levelOf(key));
    double u = ((key >> 27 & 0x7ffffff) + .5) * span - 1.;
    double v = ((key & 0x7ffffff) + .5) * span - 1.;
    Axis centre = cubeAxis(face, u, v);
    double reach = wholeTile ? tileReach(face, u, v, span, centre) : 0.;
    return std::any_of(
        changes.begin() + first, changes.end(), [&](const auto &c) {
          return c.intersects(centre, reach);
        });
  }

  void invalidateOutposts(const std::vector<outpost::Change> &changes,
                          size_t first) {
    for (auto it = resident.begin(); it != resident.end();) {
      if (affected(it->first, changes, first, true)) {
        int layer = it->second;
        slots[layer] = {};
        spare.push_back(layer);
        it = resident.erase(it);
      } else
        ++it;
    }
  }

  bool uploadOutposts(const outpost::PreparedOverlay &overlay,
                      std::string &error) {
    if (overlay.footprints.empty()) {
      if (footprints)
        glDeleteBuffers(1, &footprints);
      footprints = 0;
      return true;
    }
    if (!editedSynth) {
      try {
        editedSynth =
            buildProgram("tile-synth-outpost.comp", tileSynthSource(true));
      } catch (const std::exception &e) {
        error = e.what();
        return false;
      }
      fieldInputs(*editedSynth, field);
      forestInputs(*editedSynth);
    }
    std::vector<outpost::GPUFootprint> records;
    records.reserve(overlay.footprints.size());
    for (const auto &p : overlay.footprints)
      records.emplace_back(p);
    GLuint next;
    glCreateBuffers(1, &next);
    GLsizeiptr bytes = GLsizeiptr(records.size() * sizeof(records.front()));
    glNamedBufferStorage(next, bytes, records.data(), 0);
    GLint64 size = 0;
    glGetNamedBufferParameteri64v(next, GL_BUFFER_SIZE, &size);
    if (size != bytes) {
      glDeleteBuffers(1, &next);
      error = "Could not allocate the GPU outpost footprint buffer";
      return false;
    }
    if (footprints)
      glDeleteBuffers(1, &footprints);
    footprints = next;
    return true;
  }

  void bindOutposts() const {
    if (footprints)
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, outpost::footprintBinding,
                       footprints);
  }

  TileCache(const Geography &geography, std::array<GLuint, 3> surveyTextures,
            int capacity, GLuint province)
      : field(geography), climate(province), survey(surveyTextures),
        slots(capacity) {
    synth = buildProgram("tile-synth.comp", tileSynthSource());
    derive = buildProgram("tile-derive.comp", tileDeriveSource());
    reduce = buildProgram("tile-reduce.comp", std::string(tileReduceSource));
    auto farField = buildProgram("far-field.comp", farFieldSource());
    waterways = makeForestWaterways();
    glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &canopy);
    glTextureStorage3D(canopy, canopyLevels, GL_RG8, resolution, resolution,
                       capacity);
    glTextureParameteri(canopy, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTextureParameteri(canopy, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    for (auto wrap : {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T})
      glTextureParameteri(canopy, wrap, GL_CLAMP_TO_EDGE);
    glGenTextures(4, arrays);
    static constexpr GLenum stored[] = {GL_R32F, GL_RG16_SNORM, GL_RGBA8,
                                        GL_RGBA8};
    float anisotropy = 1;
    if (GLEW_EXT_texture_filter_anisotropic)
      glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT, &anisotropy);
    for (int i = 0; i < 4; ++i) {
      // Vertices and water depth read the top level of the heights only.
      glBindTexture(GL_TEXTURE_2D_ARRAY, arrays[i]);
      glTexStorage3D(GL_TEXTURE_2D_ARRAY, i ? levels : 1, stored[i], resolution,
                     resolution, capacity);
      glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER,
                      i ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR);
      glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
      for (auto wrap : {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T})
        glTexParameteri(GL_TEXTURE_2D_ARRAY, wrap, GL_CLAMP_TO_EDGE);
      if (i && anisotropy > 1)
        glTexParameterf(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAX_ANISOTROPY_EXT,
                        std::min(16.f, anisotropy));
    }
    glGenTextures(4, scratch);
    static constexpr GLenum formats[] = {GL_RG32F, GL_RGBA16F, GL_RGBA16F,
                                         GL_RGBA16F};
    for (int i = 0; i < 4; ++i) {
      glBindTexture(GL_TEXTURE_2D_ARRAY, scratch[i]);
      glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, formats[i], padded, padded, batch);
      nearest(GL_TEXTURE_2D_ARRAY);
    }
    glGenTextures(2, macro);
    for (int i = 0; i < 2; ++i) {
      glBindTexture(GL_TEXTURE_2D_ARRAY, macro[i]);
      glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA32F, Geography::macroSide,
                   Geography::macroSide, i ? 12 : 6, 0, GL_RGBA, GL_FLOAT, nullptr);
      glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 0, Geography::macroSide,
                      Geography::macroSide, 6, GL_RGBA, GL_FLOAT,
                      (i ? geography.macroB : geography.macroA).data());
      if (i)
        glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 6, Geography::macroSide,
                        Geography::macroSide, 6, GL_RGBA, GL_FLOAT, geography.macroC.data());
      nearest(GL_TEXTURE_2D_ARRAY);
    }
    glGenBuffers(1, &jobs);
    glBindBuffer(GL_UNIFORM_BUFFER, jobs);
    glBufferData(GL_UNIFORM_BUFFER, sizeof(Job) * batch, nullptr,
                 GL_DYNAMIC_DRAW);
    fieldInputs(*synth, geography);
    fieldInputs(*derive, geography);
    fieldInputs(*farField, geography);
    for (int i = capacity - 1; i >= 0; --i)
      spare.push_back(i);

    glGenTextures(1, &far);
    glBindTexture(GL_TEXTURE_CUBE_MAP, far);
    int farLevels = 1;
    for (int side = farSide; side > 1; side >>= 1)
      ++farLevels;
    glTexStorage2D(GL_TEXTURE_CUBE_MAP, farLevels, GL_R16F, farSide, farSide);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER,
                    GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glEnable(GL_TEXTURE_CUBE_MAP_SEAMLESS);
    forestInputs(*synth);
    forestInputs(*farField);
    // The crown pass is transient. Its quarter-resolution result is folded
    // into the height cube and released before the first frame.
    GLuint farCanopy;
    glCreateTextures(GL_TEXTURE_CUBE_MAP, 1, &farCanopy);
    glTextureStorage2D(farCanopy, 1, GL_R8, farSide / 4, farSide / 4);
    glTextureParameteri(farCanopy, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTextureParameteri(farCanopy, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glBindTextureUnit(9, climate);
    glBindTextureUnit(10, waterways);
    farField->use();
    bindField();
    farField->set("farTexel", 2 * radius / farSide);
    glBindImageTexture(0, far, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_R16F);
    glBindImageTexture(1, farCanopy, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_R8);
    farField->set("crownPass", 1);
    glDispatchCompute(farSide / 32, farSide / 32, 6);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
    glBindTextureUnit(11, farCanopy);
    farField->set("crownPass", 0);
    glDispatchCompute(farSide / 8, farSide / 8, 6);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                    GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                    GL_TEXTURE_UPDATE_BARRIER_BIT);
    glBindImageTexture(1, 0, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R8);
    glBindTextureUnit(11, 0);
    glBindTexture(GL_TEXTURE_CUBE_MAP, far);
    glGenerateMipmap(GL_TEXTURE_CUBE_MAP);
  }
  TileCache(const TileCache &) = delete;
  GLuint forestWaterways() const { return waterways; }
  GLuint canopyTexture() const { return canopy; }
  ~TileCache() {
    for (auto &copy : heightCopies) {
      if (copy.fence)
        glDeleteSync(copy.fence);
      if (copy.view)
        glDeleteTextures(1, &copy.view);
      if (copy.buffer) {
        glUnmapNamedBuffer(copy.buffer);
        glDeleteBuffers(1, &copy.buffer);
      }
    }
    if (std::getenv("OUTCROP_VERIFY_HEIGHT_COPIES"))
      std::fprintf(stderr, "height copies: %llu used, %llu differ from the readback\n",
                   static_cast<unsigned long long>(copiesUsed),
                   static_cast<unsigned long long>(copiesDiffer));
    if (footprints)
      glDeleteBuffers(1, &footprints);
    glDeleteTextures(1, &canopy);
    glDeleteTextures(1, &waterways);
    glDeleteTextures(4, arrays);
    glDeleteTextures(4, scratch);
    glDeleteTextures(2, macro);
    glDeleteTextures(1, &far);
    glDeleteBuffers(1, &jobs);
  }
  int capacity() const { return int(slots.size()); }
  GLuint farHeight() const { return far; }
  // Layer holding this node, marking it used for the frame. -1 when absent.
  int find(uint64_t k, uint64_t frame) {
    auto it = resident.find(k);
    if (it == resident.end())
      return -1;
    slots[it->second].used = frame;
    return it->second;
  }
  // Bake the nearest `budget` of the missing nodes into slots nothing used
  // this frame. Returns how many were left for a later frame.
  int bake(std::vector<Request> &missing, uint64_t frame, int budget) {
    std::sort(missing.begin(), missing.end(),
              [](const Request &a, const Request &b) {
                return a.priority < b.priority;
              });
    std::vector<int> idle;
    for (int i = 0; i < capacity(); ++i)
      if (slots[i].key != ~0ull && slots[i].used < frame)
        idle.push_back(i);
    std::sort(idle.begin(), idle.end(),
              [&](int a, int b) { return slots[a].used > slots[b].used; });
    std::array<std::vector<Request>, 2> work;
    std::array<std::vector<int>, 2> layer;
    int baked = 0;
    for (const auto &request : missing) {
      if (baked >= budget)
        break;
      int slot;
      if (!spare.empty()) {
        slot = spare.back();
        spare.pop_back();
      } else if (!idle.empty()) {
        slot = idle.back();
        idle.pop_back();
        resident.erase(slots[slot].key);
      } else
        break;
      slots[slot] = {request.key, frame, ++bakeCount};
      resident[request.key] = slot;
      bool edited = false;
      if (footprints) {
        double u = request.u + .5 * request.span,
               v = request.v + .5 * request.span;
        Axis centre = cubeAxis(request.face, u, v);
        edited = field.outpostNearby(
            centre, tileReach(request.face, u, v, request.span, centre));
      }
      work[edited].push_back(request);
      layer[edited].push_back(slot);
      ++baked;
    }
    for (int i = 0; i < 2; ++i)
      if (!work[i].empty())
        run(work[i], layer[i], i != 0);
    return int(missing.size()) - baked;
  }
  // Changes whenever a layer is baked again, so a copy of its texels can tell
  // that it has gone stale.
  uint64_t bakeOf(int layer) const { return slots[size_t(layer)].bake; }
  // Heights of one resident node, row by row: for checking the bake against
  // the navigation query, and for standing things on the drawn mesh. Takes
  // the copy fetchHeights() made when one of the layer's current bake is
  // ready. Otherwise it reads the layer back, which waits for the GPU.
  std::vector<float> readHeights(int layer) {
    if (const float *copy = fetchedHeights(layer))
      return std::vector<float>(copy, copy + resolution * resolution);
    return readBack(layer);
  }
  // Starts a copy of a layer's heights for readHeights(), unless one of
  // its current bake is made or under way. Call for layers something may soon
  // stand on; `frame` keeps the copies asked for this frame from being reused.
  // Leaves a compute program, texture unit 0 and image unit 0 bound.
  void fetchHeights(int layer, uint64_t frame) {
    const uint64_t bake = slots[size_t(layer)].bake;
    HeightCopy *target = nullptr;
    for (auto &copy : heightCopies) {
      if (copy.layer == layer && copy.bake == bake) {
        copy.used = frame;
        return;
      }
      if (copy.used != frame && (!target || copy.used < target->used))
        target = &copy;
    }
    if (!target)
      return; // every copy is wanted this frame: a readback serves the rest
    constexpr GLsizeiptr bytes = resolution * resolution * sizeof(float);
    if (!target->buffer) {
      constexpr GLbitfield read = GL_MAP_READ_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
      glCreateBuffers(1, &target->buffer);
      glNamedBufferStorage(target->buffer, bytes, nullptr, read | GL_CLIENT_STORAGE_BIT);
      target->mapped =
          static_cast<const float *>(glMapNamedBufferRange(target->buffer, 0, bytes, read));
      glCreateTextures(GL_TEXTURE_BUFFER, 1, &target->view);
      glTextureBuffer(target->view, GL_R32F, target->buffer);
    }
    if (!target->mapped)
      return;
    if (!copyHeights)
      copyHeights = buildProgram("tile-heights.comp", std::string(R"GLSL(#version 460 core
        layout(local_size_x=8,local_size_y=8) in;
        layout(binding=0) uniform sampler2DArray heights;
        layout(r32f,binding=0) uniform writeonly imageBuffer copy;
        uniform int layer;
        void main(){
          ivec2 p=ivec2(gl_GlobalInvocationID.xy);
          imageStore(copy,p.y*textureSize(heights,0).x+p.x,
                     vec4(texelFetch(heights,ivec3(p,layer),0).r));
        }
      )GLSL"));
    if (target->fence)
      glDeleteSync(target->fence);
    target->layer = layer;
    target->bake = bake;
    target->used = frame;
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
    copyHeights->use();
    copyHeights->set("layer", layer);
    glBindTextureUnit(0, arrays[0]);
    glBindImageTexture(0, target->view, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
    glDispatchCompute(resolution / 8, resolution / 8, 1);
    glMemoryBarrier(GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT);
    target->fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
  }

private:
  std::vector<float> readBack(int layer) const {
    std::vector<float> texels(resolution * resolution);
    glGetTextureSubImage(arrays[0], 0, 0, 0, layer, resolution, resolution, 1,
                         GL_RED, GL_FLOAT,
                         GLsizei(texels.size() * sizeof(float)), texels.data());
    return texels;
  }
  // The copy of a layer's heights once the GPU has made it. Null when no copy
  // of its current bake is ready. OUTCROP_VERIFY_HEIGHT_COPIES checks every
  // copy handed out against the readback.
  const float *fetchedHeights(int layer) {
    for (auto &copy : heightCopies) {
      if (copy.layer != layer || copy.bake != slots[size_t(layer)].bake)
        continue;
      if (copy.fence) {
        GLenum status = glClientWaitSync(copy.fence, 0, 0);
        if (status != GL_ALREADY_SIGNALED && status != GL_CONDITION_SATISFIED)
          return nullptr;
        glDeleteSync(copy.fence);
        copy.fence = nullptr;
      }
      static const bool verify = std::getenv("OUTCROP_VERIFY_HEIGHT_COPIES") != nullptr;
      if (verify) {
        ++copiesUsed;
        auto read = readBack(layer);
        copiesDiffer += std::memcmp(read.data(), copy.mapped, read.size() * sizeof(float)) != 0;
      }
      return copy.mapped;
    }
    return nullptr;
  }

public:
  // Height, normal, albedo and parameter arrays on four consecutive units.
  void bind(int unit) const {
    for (int i = 0; i < 4; ++i) {
      glActiveTexture(GL_TEXTURE0 + unit + i);
      glBindTexture(GL_TEXTURE_2D_ARRAY, arrays[i]);
    }
  }
  void bindTerrainField(Program &p, const Geography &g) const {
    fieldInputs(p, g);
    bindField();
    bindOutposts();
  }
};
} // namespace planet
