#pragma once
#include "asset_paths.hpp"
#include "planet_ecosystem.hpp"
#include "planet_hiz.hpp"
#include "planet_surface.hpp"
#include "tree_bundle.hpp"

// Cliffs as geometry. A heightfield holds one height over each point of the
// map, so it cannot stand a wall plumb or hang a ledge over one: the terrain
// keeps its scarps at the angle a mesh can carry, and the rock that stands
// free of them is set here as instanced meshes. Colonnades of jointed basalt
// line the scarps of the fold belts, bedded buttresses the walls of the
// mesas; spires stand out of the dune sea, talus lies at the foot of every
// cliff and sinter rims the brine of the rift lakes.
//
// Where a rock stands is a property of the planet, not of the camera. Each
// node of the terrain quadtree at one of four fixed levels owns sixteen
// candidate sites, hashed from its own address. A compute shader settles a
// node once, from the same terrain field the tiles are baked from, and the
// result stays resident while the node is near. Every frame a second compute
// pass sorts the resident rocks into one draw per mesh and level of detail
// for the view and for each shadow cascade, and the whole set goes down in
// one multi-draw each.
namespace planet {

// One settled rock, 96 bytes. Positions are metres from the centre of the
// node on the datum, so a float holds them to a few microns anywhere on the
// planet; the centre itself is subtracted from the eye in doubles.
inline constexpr char rockRecordGLSL[] = R"GLSL(
struct Rock {
  vec4 place; // offset of the anchor from the node centre; metres to a mesh unit, 0 for no rock
  vec4 turn;  // rotation from the mesh to the world
  vec4 lay;   // altitude of the anchor, collider radius, range it is drawn to, mesh
  vec4 tone;  // evaporite country, wet country, snow line here less the mean, collider height
  vec4 fall;  // rooted: ground at -1, -1/2, 1/2 and 1 of its depth, less the anchor. Else the ground normal and the anchor's height above it
  vec4 side;  // ground at its left and right edge less the anchor; half width and half depth in metres
};
)GLSL";

// Settles the sixteen sites of each queued node.
inline std::string rockScatterSource(bool edited = false) {
  return std::string(R"GLSL(#version 460 core
layout(local_size_x = 16) in;
struct Job { dvec4 rect; ivec4 id; }; // u0, v0, span, face | first record, ring, first cell x, first cell y
layout(std430, binding = 0) readonly buffer Jobs { Job job[]; };
)GLSL") + rockRecordGLSL +
         R"GLSL(
layout(std430, binding = 2) writeonly buffer Rocks { Rock rock[]; };
uniform vec3 gateOrigin, gateAlong, gateAcross;
uniform vec4 form[FORMS]; // half width and half depth in mesh units, material, stance
uniform vec4 reach;       // range of each ring
)GLSL" + cubeDirGLSL +
         fieldHostGLSL +
         unfoldGLSL(edited ? outpost::terrainGLSL()
                           : field::terrainFieldGLSL()) +
         R"GLSL(
// Some drivers evaluate double dot/rsqrt with an approximate intermediate.
 // At planetary radius that is centimetres. One double Newton step recovers
 // a unit direction to the precision of the CPU cube chart.
double ecoInvLength(dvec3 v) {
  precise double squared = v.x*v.x + v.y*v.y + v.z*v.z;
  precise double inv = inversesqrt(squared);
  precise double refined = inv * (1.5lf - .5lf*squared*inv*inv);
  return refined;
}
uniform vec2 collider[FORMS];
)GLSL" + unfoldGLSL(field::ecologyGLSL) +
         unfoldGLSL(field::siteGLSL) + R"GLSL(
layout(std430, binding=6) readonly buffer Substrates { SiteTerrain substrate[]; };
vec4 turnFromAxes(vec3 x, vec3 y, vec3 z) {
  float t = x.x + y.y + z.z;
  if (t > 0.) { float s = sqrt(t + 1.) * 2.; return vec4((y.z - z.y) / s, (z.x - x.z) / s, (x.y - y.x) / s, .25 * s); }
  if (x.x > y.y && x.x > z.z) { float s = sqrt(1. + x.x - y.y - z.z) * 2.; return vec4(.25 * s, (y.x + x.y) / s, (z.x + x.z) / s, (y.z - z.y) / s); }
  if (y.y > z.z) { float s = sqrt(1. + y.y - x.x - z.z) * 2.; return vec4((y.x + x.y) / s, .25 * s, (z.y + y.z) / s, (z.x - x.z) / s); }
  float s = sqrt(1. + z.z - x.x - y.y) * 2.;
  return vec4((z.x + x.z) / s, (z.y + y.z) / s, .25 * s, (x.y - y.x) / s);
}
bool settle(Job j, uint k, out Rock r) {
  int face = int(j.rect.w), ring = j.id.y;
  int cx = j.id.z + int(k & 3u), cy = j.id.w + int(k >> 2u);
  EcoSite site = evaluateSite(face, ring, cx, cy, substrate[gl_WorkGroupID.x * 16u + k]);
  if (site.mesh < 0) return false;
  float size = site.scale, h0 = site.altitude;
  vec3 d = site.radial, t1 = normalize(cross(d, abs(d.y) < .9 ? vec3(0,1,0) : vec3(1,0,0)));
  vec3 t2 = cross(d, t1), back = t1 * cos(site.yaw) + t2 * sin(site.yaw), right = cross(d,back);
  vec4 f = form[site.mesh];
  float halfWidth = f.x * size, halfDepth = f.y * size;
  dvec3 dir = normalize(site.position), p = dir * double(planetRadius);
  r.fall = vec4(site.groundNormal, site.lift);
  r.side = vec4(0., 0., halfWidth, halfDepth);
  if (f.w > 1.5) {
    // A local yaw followed by tumbling about the yawed horizontal axis.
    float tilt = 3.14159265 * siteRoll(site.seed, 12u);
    vec3 up = d*cos(tilt) + back*sin(tilt);
    r.turn = turnFromAxes(right,up,cross(right,up));
  } else {
    r.turn = turnFromAxes(right, d, back);
    if (f.w < .5) {
      r.fall = vec4(heightAt(stepTo(dir, back, -halfDepth)), heightAt(stepTo(dir, back, -.5 * halfDepth)),
                    heightAt(stepTo(dir, back, .5 * halfDepth)), heightAt(stepTo(dir, back, halfDepth))) - h0;
      r.side.xy = vec2(heightAt(stepTo(dir, right, -halfWidth)), heightAt(stepTo(dir, right, halfWidth))) - h0;
    }
  }
  dvec2 middle = j.rect.xy + j.rect.z * double(.5);
  precise dvec3 centre = siteAxis(face,middle.x,middle.y) * double(planetRadius);
  precise dvec3 localAnchor = site.position - centre;
  r.place = vec4(vec3(localAnchor), size);
  const vec4 low = vec4(9.,4.,1.3,.4), high = vec4(14.,8.,4.,2.2);
  r.lay = vec4(h0, site.radiusM, reach[ring] * mix(.5,1.,smoothstep(low[ring],high[ring],size)), float(site.mesh));
  // Where the snow line stands here: the two fields the tiles bake, within
  // the range a tile can store.
  float line = 0.;
  if (h0 > 1300.) line = clamp(525. * fbm(p, 140000., 8, .64, 0., 801u) + 160. * fbm(p, 1400., 5, .60, 0., 802u), -800., 800.);
  float mesa = smoothstep(.25, .75, site.dry);
  r.tone = vec4(mesa, site.wet * (1. - mesa), line, site.heightM);
  return true;
}
void main() {
  Job j = job[gl_WorkGroupID.x];
  uint k = gl_LocalInvocationID.x;
  Rock r;
  r.place = vec4(0); r.turn = vec4(0, 0, 0, 1); r.lay = vec4(0); r.tone = vec4(0); r.fall = vec4(0); r.side = vec4(0, 0, 1, 1);
  if (!settle(j, k, r)) r.place.w = 0.;
  rock[uint(j.id.x) + k] = r;
}
)GLSL";
}

// A node in range. Its centre is held relative to an origin that stays put
// while the eye moves within a few hundred metres of it, so the table is
// written when the eye crosses into new nodes and not once a frame. The eye
// itself arrives as one small offset from that origin.
inline constexpr char rockNodeGLSL[] = R"GLSL(
struct Node {
  vec4 rel;    // centre on the datum relative to the origin; slot
  vec4 up;     // vertical at the centre
};
layout(std430, binding = 1) readonly buffer Nodes { Node node[]; };
uniform vec3 originFromEye;
)GLSL";

// Sorts the resident rocks into draws: counts each bucket, lays the buckets
// end to end, then writes every visible rock into its place.
inline std::string rockCullSource() {
  return std::string(R"GLSL(#version 460 core
layout(local_size_x = 64) in;
)GLSL") + rockRecordGLSL +
         voxelVolumesGLSL + rockNodeGLSL + snowGLSL + "\n#define CULL_CLIMATE\n" + seasonGridGLSL + hiz::testGLSL + hiz::rescueGLSL +
         R"GLSL(
layout(std430, binding = 2) readonly buffer Rocks { Rock rock[]; };
layout(std430, binding = 3) writeonly buffer Seen { uint seen[]; };
struct Draw { uint count, instances, first; int base; uint baseInstance; };
layout(std430, binding = 4) buffer Draws { Draw draw[]; };
layout(std430, binding = 5) buffer Marks { uint mark[]; };
uniform vec2 meshEnvelope[FORMS+2];
uniform int stage, total;
uniform vec3 forwardDir, rightDir, upDir;
uniform vec4 lens;      // tangents and secants of the half angles of the view
uniform mat4 cascade[3];
uniform bool weatherCasters;
uniform int replacedVentCount;
uniform vec3 replacedVent[16];
uniform vec4 cascadeTexel; // metres to a texel of each shadow map; w above zero while they are valid
uniform vec2 extent[FORMS + 2]; // reach of each form above ground and in all, in mesh units
const int buckets = (FORMS + 2) * 3;
// Rooted forms seat each vertex along a sampled ground profile plus a
// quadratic across its width. Bound both terms, including every proxy LOD.
float rockRadius(Rock r,int mesh,float size) {
  vec4 h=abs(r.fall);
  float seating=max(max(h.x,h.y),max(h.z,h.w))+max(abs(r.side.x),abs(r.side.y));
  return .02+1.001*(size*meshEnvelope[mesh].x+seating*meshEnvelope[mesh].y);
}
// Each byte names a pass-specific draw bucket plus one. Zero skips that pass.
void main() {
  uint i = gl_GlobalInvocationID.x;
  if (stage == 1) {
    if (i != 0u) return;
    uint running = 0u;
    for (int k = 0; k < 5 * buckets; ++k) {
      draw[k].baseInstance = running;
      running += draw[k].instances;
      draw[k].instances = 0u;
    }
    return;
  }
  if(stage==3) {
    if(i>=rescueCount) return;
    uint entry=rescueRoots[i];
    uint id=entry>>8;
    int bucket=int(entry&255u);
    Node n=node[id>>4];
    Rock r=rock[uint(n.rel.w)*16u+(id&15u)];
    vec3 rel=n.rel.xyz+originFromEye+r.place.xyz;
    float size=r.place.w*(1.-smoothstep(.72*r.lay.z,r.lay.z,length(rel)));
    if(!hizOccluded(rel,rockRadius(r,bucket/3,size),true)) {
      int at=4*buckets+bucket;
      seen[draw[at].baseInstance+atomicAdd(draw[at].instances,1u)]=id;
      if(countStats) atomicAdd(rescued,1u);
    }
    return;
  }
  if (i >= uint(total)) return;
  if (stage == 2) {
    uint m = mark[i];
    for (int v = 0; v < 4; ++v) {
      int bucket = int((m >> (8 * v)) & 255u) - 1;
      if (bucket < 0) continue;
      int at = v * buckets + bucket;
      seen[draw[at].baseInstance + atomicAdd(draw[at].instances, 1u)] = i;
    }
    return;
  }
  mark[i] = 0u;
  Node n = node[i >> 4];
  Rock r = rock[uint(n.rel.w) * 16u + (i & 15u)];
  if (r.place.w <= 0.) return;
  vec3 rel = n.rel.xyz + originFromEye + r.place.xyz;
  if(int(r.lay.w)==EMERGENT_TREE) {
    vec3 dir=normalize(n.up.xyz*WORLD_RADIUS_M+r.place.xyz);
    if(snowSupply(r.lay.x,standingSnowLine(sampleSeasonGrid(dir).climate))>.35) return;
  }
  if(voxelCount>0 && voxelSkin(rel))return;
  float dist = length(rel);
  // A rock shrinks into the ground over the last quarter of its range: it
  // neither appears nor vanishes at any size a pixel can show.
  float fade = 1. - smoothstep(.72 * r.lay.z, r.lay.z, dist);
  int mesh = int(r.lay.w);
  if (mesh == SINTER_PIPES || mesh == SINTER_CONE || mesh == FISSURE_ARCH)
    for (int j=0; j<replacedVentCount; ++j)
      if (distance(rel,replacedVent[j]) < .35) return;
  float size = r.place.w * fade;
  if ((mesh == SINTER_PIPES || mesh == SINTER_CONE) && r.lay.x < -120.) {
    int shell = mesh == SINTER_PIPES ? FORMS : FORMS + 1;
    if (r.lay.x + extent[shell].y * r.place.w < -120.) mesh = shell;
  }
  float shown = extent[mesh].x * size, bound = extent[mesh].y * size;
  float angle = 2. * shown / max(dist, 1e-3);
  if (angle < .0022) return;
  uint m = 0u;
  int detail = angle > .16 ? 0 : angle > .04 ? 1 : 2;
  float z = dot(rel, forwardDir);
  if (z > -bound && abs(dot(rel, rightDir)) < z * lens.x + bound * lens.z && abs(dot(rel, upDir)) < z * lens.y + bound * lens.w)
  {
    uint bin=uint(mesh*3+detail);
    if(hizValid && hizOccluded(rel,rockRadius(r,mesh,size))) {
      // Reserve only the worst-case rescue count for this mesh. The prefix
      // pass puts its packed references after all scene and shadow bins.
      atomicAdd(draw[4*buckets+bin].instances,1u);
      deferCandidate((i<<8)|bin);
    } else m=bin+1u;
  }
  for (int c = 0; c < 3 && (weatherCasters || cascadeTexel.w > 0.); ++c) {
    // A rock smaller than a texel and a half of a map casts nothing into it,
    // and a map is given no more of a rock than its texels can hold. The
    // coarsest level stands in for several pieces at once, so it may cast
    // only for a rock the eye sees no finer: a rock must not stand in the
    // shadow of its own stand-in.
    float texel = cascadeTexel[c], half_ = texel * 1024.;
    float cell=c==0?.5:c==1?4.:32.;
    bool overhead=weatherCasters && dist<200.*cell+bound && shown>.5*cell;
    if (!overhead && (shown < 1.5 * texel || cascadeTexel.w<=0.)) continue;
    vec3 clip = (cascade[c] * vec4(rel, 1.)).xyz;
    float pad = bound / half_;
    int coarse = size > 12. * texel ? 0 : size > 3. * texel ? 1 : 2;
    if (detail < 2) coarse = min(coarse, 1);
    if (overhead || (abs(clip.x) < 1. + pad && abs(clip.y) < 1. + pad && clip.z < 1. + bound / (2.6 * half_ + 800.) && clip.z > -3.))
      m |= uint(mesh * 3 + coarse + 1) << (8 * (c + 1));
  }
  if (m == 0u) return;
  mark[i] = m;
  for (int v = 0; v < 4; ++v) {
    int bucket = int((m >> (8 * v)) & 255u) - 1;
    if (bucket >= 0) atomicAdd(draw[v * buckets + bucket].instances, 1u);
  }
}
)GLSL";
}

// One corner of a rock relative to the eye. A rooted piece is set down on
// the ground under its own axis; everything else is rigid.
inline const std::string rockVertexBody = std::string(R"GLSL(
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normalIn;
layout(location = 2) in vec3 axisIn;  // x and z of the piece, how far the corner follows the ground
layout(location = 3) in vec4 shadeIn; // sky, wear, tint, feature
)GLSL") + rockRecordGLSL + rockNodeGLSL +
                                          R"GLSL(
layout(std430, binding = 2) readonly buffer Rocks { Rock rock[]; };
layout(std430, binding = 3) readonly buffer Seen { uint seen[]; };
uniform vec4 form[FORMS];
struct RockVertex { vec3 rel, normal, up, metres; float altitude, above, kind, footing; vec4 tone; };
vec3 turned(vec4 q, vec3 v) { return v + 2. * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
// Ground under a point of a rooted rock, in metres above its anchor: the
// profile down its depth and a bow across its width.
float groundUnder(Rock r, vec2 c) {
  float t = clamp(c.y / r.side.w, -1., 1.) * 2. + 2., x = clamp(c.x / r.side.z, -1., 1.);
  float along = t < 1. ? mix(r.fall.x, r.fall.y, t) : t < 2. ? mix(r.fall.y, 0., t - 1.)
              : t < 3. ? mix(0., r.fall.z, t - 2.) : mix(r.fall.z, r.fall.w, t - 3.);
  return along + .5 * (r.side.y - r.side.x) * x + .5 * (r.side.x + r.side.y) * x * x;
}
RockVertex rockVertex() {
  uint i = seen[gl_BaseInstance + gl_InstanceID];
  Node n = node[i >> 4];
  Rock r = rock[uint(n.rel.w) * 16u + (i & 15u)];
  vec3 anchor = n.rel.xyz + originFromEye + r.place.xyz;
  float fade = 1. - smoothstep(.72 * r.lay.z, r.lay.z, length(anchor));
  float size = r.place.w * fade;
  vec4 f = form[int(r.lay.w)];
  bool rooted = f.w < .5;
  float under = rooted ? groundUnder(r, axisIn.xy * size) : 0.;
  vec3 offset = turned(r.turn, vec3(position.x, position.y, position.z) * size + vec3(0., axisIn.z * under, 0.));
  RockVertex v;
  v.rel = anchor + offset;
  v.metres = position * r.place.w;
  v.up = normalize(n.up.xyz * WORLD_RADIUS_M + r.place.xyz);
  v.altitude = r.lay.x + dot(offset, v.up);
  v.normal = turned(r.turn, normalIn);
  v.above = rooted ? position.y * size + (axisIn.z - 1.) * under : dot(offset, r.fall.xyz) + r.fall.w;
  // How level the ground under the rock is: the cosine of its slope.
  vec2 lie = vec2(r.fall.w - r.fall.x, r.side.y - r.side.x) / (2. * r.side.wz);
  v.footing = rooted ? inversesqrt(1. + dot(lie, lie)) : dot(r.fall.xyz, v.up);
  v.kind = f.z;
  v.tone = r.tone;
  return v;
}
)GLSL";

inline const std::string rockVertex =
    "#version 460 core\n" + rockVertexBody + R"GLSL(
uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir;
out vec3 relative, normalW, upW, rockMetres;
out float altitude, above;
out vec4 shade;
flat out vec4 tone;
flat out float kind, footing;
void main() {
  RockVertex v = rockVertex();
  relative = v.rel; normalW = v.normal; upW = v.up; rockMetres = v.metres;
  altitude = v.altitude; above = v.above; shade = shadeIn; tone = v.tone; kind = v.kind; footing = v.footing;
  gl_Position = projection * vec4(dot(v.rel, rightDir), dot(v.rel, upDir), -dot(v.rel, forwardDir), 1.);
}
)GLSL";
inline const std::string rockCasterVertex =
    "#version 460 core\n" + rockVertexBody + R"GLSL(
uniform mat4 lightVP;
void main() { gl_Position = lightVP * vec4(rockVertex().rel, 1.); }
)GLSL";

// Rock lit as the terrain is lit, from the same libraries, and dressed from
// the same world-space material: a bed of ironstone runs from a scarp onto
// the columns that stand in front of it without a break.
inline const std::string rockFragment =
    std::string(R"GLSL(#version 460 core
in vec3 relative, normalW, upW, rockMetres;
in float altitude, above;
in vec4 shade;
flat in vec4 tone;
flat in float kind, footing; // material; cosine of the slope of the ground the rock stands on
layout(location=0) out vec4 color;
uniform sampler2D outcropStone, gateRelief, grain;
uniform vec3 snowWind;
uniform bool depthOnly;
uniform float causticClock;
)GLSL") +
    gbuffer::outputs + pbrGLSL + skyProbeGLSL + shadowGLSL + farShadowGLSL + terrainLightGLSL +
    material_texture::stochasticGLSL + snowGLSL + seasonGridGLSL +
    rockMaterialGLSL + weatheringGLSL + shorelineMaterialGLSL + bankHeightGLSL + waterWindowGLSL + shorelineStageGLSL + field::opticalShader +
    field::columnSampler + field::reefLensGLSL + marineLightGLSL + field::abyssMaterialGLSL + R"GLSL(
void main() {
  // The pass that lays down depth runs this program too, so that both
  // passes place every vertex by the same instructions and their depths
  // agree to the last bit. A vertex shader of its own did not, whatever it
  // declared invariant: one pixel of rock in thirty was left without
  // colour. That pass stops here.
  if (depthOnly) { color = vec4(0.); return; }
  vec3 d = normalize(upW), face = normalize(normalW), normal = face;
  float range = length(relative), footprint = max(length(dFdx(relative)), length(dFdy(relative)));
  vec3 view = -relative / range;
  vec3 materialPos = eyeInMaterial + relative;
  vec3 pixelX = dFdx(relative), pixelY = dFdy(relative);
  vec3 grainPos = materialPos + highlandDrift(materialPos,d,footprint);
  vec3 plumb = grainPos - d * altitude;
  float climb = fwidth(altitude), up = dot(face, d);
  vec2 lens = textureLod(grain, plumb.xz * (1. / 128.) + plumb.y * (1. / 128.), log2(max(footprint * 2., 1.))).rg;
  float mesaRock = tone.x, bankRock = tone.y, tint = shade.z;
  float cavity = mix(.58, 1., shade.x), roughness = .8, relief = 1., gloss = 0.;
  vec3 albedo;
  if (kind < .5) {
    // Jointed basalt: the flows of the scarp behind, bed for bed.
    vec2 sway = textureLod(grain, plumb.xz * (1. / 1024.) + plumb.y * (1. / 1024.), 2.).rg - .5;
    float level = strataLevel(altitude, 0., lens, sway), pace = climb / 133.3, sharp = 1. - smoothstep(.20, .65, pace);
    float shine, glass;
    vec3 strata = basaltStrata(level, pace, lens, shine, glass);
    strata = mix(strata, mix(vec3(.050, .062, .060), vec3(.150, .160, .132), fract(level)), bankRock);
    float rift=highlandRegion(d);
    if(rift>.001) {
      // Deep obsidian-charcoal hexagonal basalt columns with crisp chipped rock
      // micro-grain and subtle narrow horizontal warm rust/ochre strata strictly
      // on the lower columns (matching highlands-basalt-cliff target).
      vec3 darkCol = mix(vec3(.011, .013, .017), vec3(.038, .041, .046), tint * .65 + .35 * lens.x);
      float lowerBand = (1. - smoothstep(502., 516., altitude)) * (1. - smoothstep(.18, .54, up));
      float bedA = 1. - smoothstep(.03, .16, abs(fract(altitude * .042 + lens.x * .14) - .5));
      float bedB = 1. - smoothstep(.025, .14, abs(fract(altitude * .072 - lens.y * .12 + .27) - .5));
      vec3 warmBed = mix(vec3(.17, .074, .032), vec3(.21, .14, .058), smoothstep(.35, .75, lens.y));
      darkCol = mix(darkCol, warmBed * (.68 + .32 * tint), lowerBand * max(bedA * .30, bedB * .22) * smoothstep(.28, .72, lens.y + .2 * tint));
      strata = mix(strata, darkCol, rift);
    }
    // Each prism has weathered its own way and breaks across into drums.
    strata *= mix(.74 + .48 * tint, .80 + .34 * tint, rift);
    strata = mix(strata, strata * vec3(1.42, 1.02, .74), .48 * smoothstep(.70, .94, tint) * (1. - .92 * rift));
    float drums = 1. / (2.4 + 3.6 * tint), drum = altitude * drums + 9. * tint;
    if (rift>.001) {
      drum+=rift*(2.6*reliefNoise(vec2(drum*.31,tint*81.)).x+.47*lens.y);
      shine=mix(shine,.72,rift);
    }
    float ring = (1. - smoothstep(.0, .02 + 1.5 * climb * drums, abs(fract(drum) - .5))) * (1. - smoothstep(.3, 1.4, footprint)) *
                 (1. - smoothstep(.2, .6, up));
    normal = normalize(normal - d * (.35 * ring));
    strata *= 1. - .42 * ring;
    cavity *= 1. - .34 * ring;
    albedo = mix(vec3(.020, .022, .026), strata, sharp);
    roughness = mix(.76, shine, sharp);
    // A column top carries weathered dark charcoal stone, rich olive/ochre
    // crustose alpine lichen, and selective crisp wind-packed white snow caps.
    float top = smoothstep(.55, .9, up);
    vec3 capStone = mix(vec3(.088, .084, .082), vec3(.170, .155, .134), lens.y) * (.8 + .4 * tint);
    if (rift>.001) {
      vec3 darkCap = mix(vec3(.028, .031, .036), vec3(.068, .066, .064), lens.y) * (.82 + .34 * tint);
      float capLichen = smoothstep(.38, .78, lens.x + .28 * tint) * top;
      darkCap = mix(darkCap, mix(vec3(.26, .28, .082), vec3(.42, .26, .078), lens.y), .70 * capLichen);
      capStone = mix(capStone, darkCap, rift);
    }
    albedo = mix(albedo, capStone, .84 * top);
    roughness = mix(roughness, .88, .82 * top);
    relief = .95;
  } else if (kind < 1.5) {
    // Bedded evaporite: the cycles of the mesa walls.
    float level = strataLevel(altitude, 1., lens, vec2(0)), pace = climb * 1.4 / 23., sharp = 1. - smoothstep(.20, .65, pace);
    float fine = 1. - smoothstep(.25, .9, pace * 11.), harder;
    vec4 here = mesaColumn(level, fine, harder);
    albedo = mix(vec3(.540, .440, .345), here.rgb, sharp) * (.90 + .20 * tint);
    roughness = .84 - .08 * here.a;
    albedo = mix(albedo, mix(vec3(.520, .410, .300), vec3(.640, .540, .420), lens.y), .45 * smoothstep(.55, .9, up));
    relief = .5;
  } else if (kind < 2.5) {
    // Loose stone takes the rock of the country it fell in.
    vec3 basalt = mix(vec3(.050, .048, .052), vec3(.132, .114, .098), tint);
    vec3 damp = mix(vec3(.050, .062, .060), vec3(.150, .160, .132), tint);
    vec3 sandstone = mix(vec3(.470, .340, .240), vec3(.640, .520, .380), tint);
    albedo = mix(mix(basalt, damp, bankRock), sandstone, mesaRock);
    // The faces that were joints in the cliff keep their rind of rust.
    float rind = smoothstep(.55, .75, hash13(floor(face * 2.5 + 7. * fract(tone.w * .61803))));
    albedo = mix(albedo, albedo * vec3(1.9, 1.15, .7), .45 * rind * (1. - mesaRock));
    float lichen=highlandRegion(d)*smoothstep(.2,.8,up-.2*dot(face,snowWind))*
                 smoothstep(.44,.70,.63*lens.y+.37*tint);
    albedo=mix(albedo,vec3(.22,.23,.13)*(.74+.38*lens.x),lichen*.71);
    roughness = .86;
  } else if (kind > 3.5) {
    // Pigment and relief follow the cooked blade and bark UVs.
    vec4 fleck = texture(grain,shade.yz);
    float rib = 1.-smoothstep(.01,.07,abs(shade.y-.5));
    vec3 bark = mix(vec3(.054,.032,.018),vec3(.105,.085,.041),fleck.r);
    vec3 leaf = mix(vec3(.025,.055,.028),vec3(.112,.168,.044),fleck.g*.6+.4*rib);
    albedo = mix(bark,leaf,smoothstep(.5,1.,shade.w));
    roughness = mix(.91,.59,shade.w);
    relief = 0.;
  } else {
    // Sinter: silica stained by iron and sulphur, paler the higher it dries.
    float stain = lens.x + .4 * (tint - .5) + .25 * up;
    albedo = mix(vec3(.520, .240, .070), vec3(.560, .520, .180), smoothstep(.18, .36, stain));
    albedo = mix(albedo, vec3(.690, .700, .620), smoothstep(.32, .58, stain));
    roughness = .46;
    relief = .35;
    if (shade.w > 1.5) {
      // The throat of a vent: sulphur at the lip, scorched below.
      albedo = mix(vec3(.050, .044, .034), vec3(.560, .500, .090), smoothstep(.2, .9, shade.x * 3.));
      roughness = .8;
    } else if (shade.w > .5) {
      // A pool of brine, level and bright.
      albedo = mix(vec3(.012, .150, .150), vec3(.030, .300, .270), lens.y);
      roughness = .05;
      normal = d;
      relief = 0.;
      gloss = 1.;
    }
  }
  if (altitude<-.5 && kind>1.5 && kind<2.5) {
    // A scoured boulder holds coralline crust on its light-facing shoulders.
    float growth=smoothstep(.31,.74,lens.y+.22*up+.18*(tint-.5));
    float shallow=1.-smoothstep(17.,25.,-altitude);
    albedo=mix(albedo,mix(vec3(.24,.084,.089),vec3(.47,.29,.22),lens.x),
               shallow*growth*.85);
  } else if (altitude < -25. && altitude >= -120. && kind<2. && footing<.94) {
    float colony=smoothstep(.45,.77,lens.x+.15*tint);
    albedo=mix(albedo,vec3(.32,.13,.087),colony*.71);
  }
  // Spalled edges show paler rock than the weathered faces.
  if(kind<3.5) albedo *= 1. + .20 * shade.y * (1. - gloss);
  // Scanned relief at the scale of a climber and of a cliff band.
  if (relief > 0. && footprint < 24.) {
    vec3 tintA = vec3(.30), bendA = vec3(0), tintB, bendB; float highA = .5, highB;
    float close = 1. - smoothstep(.02, 1.4, footprint), mid = 1. - smoothstep(.3, 14., footprint);
    if (close > 0.) scanRock(materialPos, face, .125, pixelX, pixelY, tintA, bendA, highA);
    scanRock(materialPos, face, 1. / 64., pixelX, pixelY, tintB, bendB, highB);
    vec3 bend = bendA * close * .95 + bendB * mid * .85;
    normal = normalize(normal + relief * (bend - normal * dot(bend, normal)));
    albedo *= mix(1., clamp(dot(mix(tintB, tintA, .5 * close), vec3(.33)) / .30, .45, 1.7), mid);
    cavity *= clamp(mix(1., .62 + .76 * mix(highB, highA, .5 * close), mid), .5, 1.2);
    roughness = clamp(roughness + mid * (.5 - mix(highB, highA, close)) * .20, .08, 1.);
  }
  int weatherKind=kind==4?2:1;
  WeatherSample weather=weatheringAt(SurfaceQuery(relative,normal,d,max(.001,above),
      relative-d*above,weatherKind,1.-cavity,footprint));
  float weatherF0=1.;
  applyWeathering(albedo,roughness,normal,weatherF0,weather,weatherKind);

  float basaltCoast = smoothstep(.9990, .9998, dot(d, vec3(.661295438, .749249692, .036238696)));
  if(kind<.5 && altitude-above<5. && altitude-above> -12.) {
    vec2 chart=(materialOrigin+plumb).xz;
    float wallW=1.-smoothstep(.53,.85,up);
    coastalBasalt(chart,altitude,footprint,wallW,d,albedo,normal);
    if(basaltCoast>.01 && wallW>.01) {
      // Crisp pale chalk-white mineral strata band cutting cleanly across the mid-upper
      // shaft of the fluted twin volcanic sea stacks (~96 m elevation).
      float dipC = bankNoise(chart*.0045, 71u) - .5;
      float erC  = bankNoise(chart*.028, 537u);
      float zC   = altitude + 5.0*dipC + 1.5*(erC - .5);
      float mainBand = 1. - smoothstep(2.4, 4.8 + 1.0*erC, abs(zC - 96.0));
      float chalkW   = mainBand * wallW * basaltCoast;
      // Preserve crisp vertical basalt column shadow joints cutting across the chalk band.
      float colJoint = clamp(cavity * 1.15, .36, 1.);
      vec3 chalkCol  = vec3(.80, .81, .78) * (.82 + .28*erC) * colJoint;
      // Cool dark charcoal-olive volcanic basalt on the twin sea stacks.
      float rLum = dot(albedo, vec3(.28, .54, .18));
      albedo = mix(albedo, vec3(rLum) * vec3(.84, .90, .94), .52 * basaltCoast * wallW);
      albedo = mix(albedo, chalkCol, clamp(chalkW * .94, 0., .94));
      roughness = mix(roughness, .86, chalkW * .65);
    }
  }

  float shoreHeight=bankHeight(materialOrigin+materialPos,altitude);
  if(kind<2.5 && shoreHeight<4. && shoreHeight>-.8)
    capillaryFilm(shoreHeight-waterlineOffset(relative),1.75,lens.y,albedo,roughness);

  // Snow caps whatever faces the sky, and drifts against the foot where the
  // ground itself is under snow.
  vec3 windFlat = snowWind - d * dot(snowWind, d);
  float flurry = texture(grain, grainPos.xz * (1. / 16.) + grainPos.y * (1. / 32.)).b;
  float breakup = .6 * lens.y + .4 * flurry, blur = smoothstep(3., 40., footprint), line = seasonalSnowLine(sampleSeasonGrid(d).climate) + tone.z;
  // The worn edge of a top carries its cap over the brink.
  float snow = snowCover(altitude, line, up + .14 * shade.y * step(.5, up), dot(face, windFlat), 1. - shade.x, breakup, blur);
  float drift = snowCover(altitude - above, line, footing, 0., .5, breakup, blur);
  snow = max(snow, drift * (1. - smoothstep(.0, .35 + .9 * lens.y, above)) * smoothstep(-1.6, -.4, above) * smoothstep(-.35, .25, up)) * (1. - gloss);
  float alpine=highlandRegion(d);
  if(alpine>.001 && kind<.5) {
    // Crisp wind-packed pure-white snow caps cling selectively to sheltered
    // upper column rims & inner recesses (leaving weathered lichen caps open).
    float colCap=alpine*smoothstep(488.,538.,altitude)*smoothstep(.68,.94,up+.10*shade.y)
                *smoothstep(.54,.84,breakup+.22*(tint-.5)+.24*dot(face,windFlat));
    snow=max(snow,colCap*.92);
  }
  vec3 firn=vec3(.92,.95,.98);
  float firnRough=.58;
  if(snow*alpine>.005) {
    float pack=sastrugi(materialPos,d,snowWind,footprint,snow*alpine,normal);
    firn=mix(firn,mix(vec3(.82,.89,.95),vec3(.97,.985,1.0),pack),alpine);
    firnRough=mix(firnRough,mix(.50,.72,pack),alpine);
  }
  albedo=mix(albedo,firn,snow);
  roughness=mix(roughness,firnRough,snow);
  float wetness=weather.wet*(1.-snow);

  float skyVisible = skyVisibility(d, altitude);
  vec3 sunLight = sunColorAt(d, altitude);
  if (basaltCoast > .01) {
    // Under coastal storm clouds keep the columnar sea stacks cool wet charcoal-slate.
    float sLum = dot(sunLight, vec3(.28, .54, .18));
    sunLight = mix(sunLight, vec3(sLum) * vec3(.84, .94, 1.04), .76 * basaltCoast);
  }
  float lit = dot(sunLight, vec3(1.)) > 0. ? terrainShadow(relative, face, d, altitude) : 0.;
  vec3 halfway = normalize(view + sun);
  float NoL = max(dot(normal, sun), 0.), NoV = clamp(dot(normal, view), 1e-4, 1.), alpha = max(roughness * roughness, .003);
  vec3 f0 = weatherF0*mix(vec3(.035), vec3(.022), max(max(wetness, snow), gloss));
  vec3 mirrorTerm = fresnelSchlick(f0, max(dot(view, halfway), 0.));
  vec3 direct = (albedo * (1. - mirrorTerm) +
                 mirrorTerm * PI * distributionGGX(max(dot(normal, halfway), 0.), alpha) * visibilityGGX(NoV, NoL, alpha)) * NoL;
  // Light spreads under the surface of snow.
  float wrap = max(0., (dot(normal, sun) + .45) / 1.45) - NoL;
  direct += snow * (.55 * wrap + .20 * pow(max(dot(view, -sun), 0.), 4.) * (1. - NoL)) * vec3(.42, .78, .96) * albedo;
  float occlusion = clamp(skyVisible * mix(.55, 1., cavity), 0., 1.);
  vec3 radiance = direct * sunLight * lit + surfaceAmbient(albedo, f0, roughness, normal, view, d, occlusion) +
                  headlampSurface(relative, normal, view, albedo, roughness, f0);
  // Sunlit sand throws warm light back at whatever stands in it.
  radiance += albedo * vec3(.39, .17, .02) * sunLight * (mesaRock * max(dot(d, sun), 0.) * .5 * (1. - dot(normal, d)) * occlusion);
  if(altitude<-.5) {
    float subDepth=-altitude;
    if(subDepth<45. && footprint<1.2 && dot(sunLight,vec3(1.))>0.) {
      vec3 refSun=-refract(-sun,d,1./1.333);
      float focus=reefLens(materialOrigin,materialPos,d,refSun,subDepth,causticClock,footprint);
      float sunFace=smoothstep(0.,.45,max(dot(normal,refSun),0.));
      radiance+=direct*sunLight*lit*(focus-1.)*sunFace;
    }
    radiance=underwaterLight(radiance,subDepth,columnAt(d));
    if(abyssLamp>0. && altitude < -120.) {
      // Use metres in the rock frame. Veins stay attached to each shell
      // across camera-origin changes, slope alignment and distance fades.
      vec3 p=rockMetres+vec3(13.,7.,29.)*tint;
      vec3 veinPos=p*vec3(1.04,.57,.92);
      float warp=mineralNoise(veinPos*.65);
      float vein=mineralNoise(veinPos+vec3(1.8*warp,.65*warp,warp));
      float coarse=mineralNoise(p*4.2+warp);
      float crystals=mix(.5,mineralNoise(p.zxy*23.+2.6*coarse),1.-smoothstep(.012,.05,footprint));
      // Brittle plates break along angular joints. Iron oxides and small
      // pyrite crystals interrupt the fracture rather than tracing a loop.
      Joints joint=columnJoints(p*vec3(1.64,.94,1.39)+.25*warp+.105*coarse,vec3(0));
      float seam=(1.-smoothstep(.005,.034+.3*footprint,joint.edge))*
                 (1.-smoothstep(.08,.35,footprint));
      vec3 scan,grainNormal; float scanHeight;
      scanRock(materialPos,face,.63,pixelX,pixelY,scan,grainNormal,scanHeight);
      float grit=clamp(dot(scan,vec3(1.15)),.12,1.7);
      bool chimney=(kind>2.5 && kind<3.5) || (shade.w>=-2. && shade.w<=-1.) || shade.w==2.;
      float growth=clamp(-shade.w-1.,0.,1.), opening=step(1.5,shade.w);
      vec3 rock,N;
      float pyrite,rough;
      if(chimney){
        // Wet iron-charcoal sulfide in fine growth laminae. Only the upper
        // face of each ledge collects brassy pyrite and chalcopyrite beads.
        float laminae=mineralNoise(p*vec3(2.3,7.5,2.3)+vec3(.6*warp));
        rock=mix(vec3(.016,.017,.019),vec3(.058,.050,.044),.55*warp+.45*laminae)*
             (.72+.50*grit);
        float ledge=smoothstep(-.05,.60,up);
        float beads=smoothstep(.55,.80,.55*crystals+.45*coarse);
        float crust=smoothstep(.50,.78,.62*vein+.38*warp+.22*ledge);
        pyrite=beads*crust*(.18+.82*ledge);
        vec3 brass=mix(vec3(.40,.28,.085),vec3(.56,.41,.13),coarse);
        // Metallic sulfide: little diffuse colour, a brass specular glint.
        rock=mix(rock,brass*(.26+.30*grit),pyrite);
        // Cracks stay as fine dark lines, never a bright web.
        rock*=1.-.22*seam*(.4+.6*coarse);
        N=normalize(face+.50*(grainNormal-face*dot(grainNormal,face)));
        N=mineralNormal(N,relative,.020*coarse+.007*laminae+.018*beads*crust*(crystals-.3));
        rough=mix(.46,.22,pyrite);
      } else {
        pyrite=smoothstep(.57,.79,.40*vein+.45*coarse+.28*crystals)*
               smoothstep(.32,.75,crystals+.29*grit);
        rock=mix(vec3(.012,.015,.018),vec3(.052,.048,.044),warp*.7)*
             (.68+.58*grit)*(.70+.40*coarse);
        // Pyrite here is a scatter of small crystals: a brass glint on dark
        // obsidian basalt, not a painted patch.
        pyrite*=smoothstep(.58,.78,crystals);
        rock=mix(rock,vec3(.42,.30,.085)*(.50+.60*grit),pyrite*.55);
        rock*=1.-.38*seam*(.4+.6*coarse);
        // Beggiatoa: delicate fibrous white-gold bacterial threads draped over
        // wet pillow basalt slopes, letting dark glossy obsidian show beneath.
        float colony=smoothstep(.48,.78,.50*warp+.34*coarse+.28*max(0.,up));
        float fibre=mineralNoise(p*vec3(31.,6.,27.)+vec3(4.*coarse,0.,5.*vein));
        float film=colony*(.40+.60*smoothstep(.36,.74,fibre))*smoothstep(.22,.68,shade.x);
        vec3 mat=mix(vec3(.48,.44,.22),vec3(.76,.75,.68),fibre);
        mat=mix(mat,vec3(.56,.44,.14),smoothstep(.60,.86,vein)*.55);
        rock=mix(rock,mat*(.80+.30*grit),film*.62);
        N=normalize(face+.82*(grainNormal-face*dot(grainNormal,face)));
        N=mineralNormal(N,relative,.036*coarse-.018*seam+.006*crystals);
        rough=mix(mix(.34,.24,pyrite),.76,film);
      }
      if(shade.w< -2.5){
        // Parallel chilled basalt flutes cross a crisp pale anhydrite bed.
        // Heights and lateral grain are in the mesh frame, before its world rotation.
        float fault=mineralNoise(rockMetres*.64);
        float strata=rockMetres.y+.19*rockMetres.x+.12*fault;
        float aa=fwidth(strata)+.01;
        float chalk=smoothstep(.15+aa,.15-aa,abs(strata-3.36));
        chalk=max(chalk,.72*smoothstep(.05+aa,.05-aa,abs(strata-1.30)));
        float flutes=mineralNoise(rockMetres*vec3(5.6,.22,5.0)+vec3(.37*fault));
        float groove=smoothstep(.16,.84,flutes);
        rock=mix(vec3(.011,.013,.016),vec3(.042,.045,.048),groove)*
             (.84+.22*grit)*(.78+.24*fault);
        rock=mix(rock,vec3(.48,.47,.42)*(.90+.14*coarse),chalk);
        // Matte powdery golden-amber sulfur crust covers the jagged arch
        // bridge and inner portal shoulders, without chartreuse-green tint.
        float bridge=step(-3.5,shade.w);
        float crest=bridge*smoothstep(.6,3.8,rockMetres.y+.35*warp)*smoothstep(-.45,.35,up+.35*shade.x);
        float lichen=mineralNoise(p*vec3(14.,8.,14.)+2.*warp);
        float speck=mineralNoise(p*41.+3.*coarse);
        float rim=smoothstep(2.0,4.2,rockMetres.y+.35*warp+.35*(lichen-.5));
        float sulfur=crest*max(rim*smoothstep(.26,.54,.45*vein+.35*lichen+.20*coarse),
                               smoothstep(.54,.78,.40*vein+.25*coarse+.35*speck));
        float baseCrust=(1.-bridge)*smoothstep(.56,.82,.48*vein+.32*lichen+.20*coarse)*
                        (1.-smoothstep(1.8,3.6,rockMetres.y));
        float sulfurCover=max(sulfur,baseCrust*.65);
        vec3 brimstone=mix(vec3(.38,.24,.016),vec3(.72,.48,.032),smoothstep(.24,.82,lichen*max(rim,baseCrust)));
        rock=mix(rock,brimstone*(.70+.40*grit)*(.78+.32*speck),sulfurCover*.92);
        // Darken the arch vault ceiling so it frames the fiery portal cleanly
        // without pale grey ROV bounce on the underside.
        float vaultUnder=(1.-smoothstep(-.35,.22,up))*bridge;
        rock*=mix(1.,.28,vaultUnder);
        N=normalize(face+mix(.20,.60,bridge)*(grainNormal-face*dot(grainNormal,face)));
        N=mineralNormal(N,relative,.036*groove+.014*chalk+bridge*(.055*coarse+.020*speck-.018*seam));
        pyrite=0.;
        rough=mix(mix(.58,.78,chalk),.82,sulfurCover);
      }
      vec3 f0=mix(vec3(.034),vec3(.78,.58,.18),pyrite);
      vec3 lamp=spotSurface(relative,N,rock*mix(.68,1.,shade.x),rough,f0);
      vec3 hotDir;
      float hotDistance=orificeDistance(relative,hotDir);
      lamp+=rock*orificeIrradiance(hotDistance,dot(N,hotDir));
      if(shade.w< -2.5) {
        // Razor-thin molten golden-amber fissure veins tracing the golden sulfur
        // arch bridge & inner rim, plus rich warm orange bounce on the arch vault.
        float fineCrack=(1.-smoothstep(.0025,.013+.16*footprint,joint.edge))*
                        (1.-smoothstep(.08,.35,footprint));
        float archCrack=fineCrack*smoothstep(.62,.88,mineralNoise(p*vec3(2.4,1.8,2.4)+1.8*warp));
        float archZone=step(-3.5,shade.w)*smoothstep(2.2,4.4,rockMetres.y);
        float pierSeam=(1.-step(-3.5,shade.w))*smoothstep(.76,.92,mineralNoise(p*vec3(1.8,1.2,1.8)+warp))*
                       (1.-smoothstep(1.2,3.8,rockMetres.y))*.42;
        lamp+=vec3(7.4,2.65,.20)*archCrack*(archZone+pierSeam);
        lamp+=max(rock,vec3(.024,.018,.014))*vec3(5.8,1.75,.16)*exp(-.12*hotDistance)*step(-3.5,shade.w)*(1.-smoothstep(-.65,.45,up));
      }
      if(chimney){
        // Blazing 2200 K volcanic lava spires & glowing fissures behind the trench arch.
        float conduit=mineralNoise(p*vec3(.83,.29,.74)+vec3(.23*warp));
        float feeder=smoothstep(.34,.70,conduit+.28*(coarse-.5));
        float recess=1.-smoothstep(.28,.72,shade.x);
        float throat=exp(-hotDistance*hotDistance/.80);
        float ember=opening*(.85+.90*coarse)*exp(-hotDistance*hotDistance/1.05);
        ember+=throat*seam*(.55+1.85*feeder)*(.35+.65*recess);
        float foot=(1.-opening)*(1.-smoothstep(.02,.32,growth))*smoothstep(-1.1,-.95,shade.w)*step(shade.w,-.5);
        ember+=foot*(.45+1.05*seam)*feeder*(.45+.55*recess)*1.65;
        float glowFlank=smoothstep(.36,.72,feeder)*smoothstep(.06,.62,seam+.48*recess)*exp(-.10*hotDistance);
        ember+=glowFlank*2.10;
        lamp+=ember*vec3(15.0,4.2,.30);
      }
      radiance=mix(radiance,lamp,abyssLamp*smoothstep(120.,150.,-altitude));
    }
  }
  storeMaterial(albedo,normal,roughness);
  color = vec4(radiance, 1.);
}
)GLSL";

// The cooked, rooted vault tree provides all three LODs of the physical
// emergent cohort. Match its low trunk envelope to the shared collider.
inline rocks::Form emergentTreeMesh() {
  tree_bundle::Bundle tree;
  tree.load(fs::path(WORLD_DATA_DIR).parent_path() /
                "assets/trees/vault-tree-2107.bin",
            1, 0);
  if (tree.sites.empty())
    throw std::runtime_error("Missing vault-tree-2107 for emergent canopy");
  const auto &site = tree.sites.front();
  float collar = 0, height = site.high.y;
  for (const auto &v : tree.vertices)
    if (int(v.kind) != 55 && v.pos.y >= 0 && v.pos.y < .2f * height)
      collar = std::max(collar, std::hypot(v.pos.x, v.pos.z));
  if (!(collar > 0 && height > 0))
    throw std::runtime_error("Empty emergent trunk");
  const float horizontal = .19f / collar;
  rocks::Form form;
  form.kind = 4;
  form.stance = 1;
  form.halfWidth = form.halfDepth = .19f;
  for (int level = 0; level < 3; ++level) {
    const auto &draw = site.levels[level];
    int end = level == 2 ? int(tree.vertices.size())
                         : site.levels[level + 1].firstVertex;
    auto &mesh = form.detail[level];
    for (int i = draw.firstVertex; i < end; ++i) {
      const auto &v = tree.vertices[i];
      V3 p{v.pos.x * horizontal, v.pos.y / height, v.pos.z * horizontal};
      V3 n = unit({v.normal.x / horizontal, v.normal.y * height,
                   v.normal.z / horizontal});
      float tissue = int(v.kind) == 55 ? 1.f : int(v.kind) == 32 ? .5f : 0.f;
      mesh.vertices.push_back({p, n, 0, 0, 0,
                               std::clamp(.44f + .48f * p.y, .35f, 1.f), v.u,
                               v.v, tissue});
    }
    mesh.indices.insert(mesh.indices.end(),
                        tree.indices.begin() + draw.firstIndex,
                        tree.indices.begin() + draw.firstIndex + draw.count);
  }
  return form;
}

class Cliffs {
  // A corner of the cube packs five times the nodes of a face centre into
  // the same ground: 15,700 are in range there, and the table leaves room.
  static constexpr int perNode = 16, slotCount = 24576,
                       views = 1 + Shadows::cascades,
                       buckets = (field::obstacleForms + 2) * 3, nodesPerGathering = 128;
  static_assert(buckets <= 255, "A cull mark holds a one-based bucket in each byte");
  // Nodes are gathered this far beyond the range of their ring, and gathered
  // again once the eye has moved that far. The origin their centres are held
  // from moves when the eye is this far from it.
  static constexpr double margin = 24, originReach = 500;
  // Rings of nodes round the eye: quadtree level and reach in metres. Each
  // ring holds rock a few times smaller than the one outside it.
  struct Ring {
    int level;
    float range;
  };
  static constexpr int ringCount = 4;
  static constexpr Ring rings[ringCount] = {
      {10, 9000}, {12, 4500}, {14, 1200}, {16, 300}};

  struct Job {
    double rect[4];
    int32_t id[4], pad[4];
  };
  static_assert(sizeof(Job) == 64);
  struct NodeRecord {
    float rel[4], up[4];
  };
  struct Draw {
    GLuint count, instances, first;
    GLint base;
    GLuint baseInstance;
  };
  struct Slot {
    uint64_t key = ~0ull, used = 0;
    Axis centre{0, 1, 0};
  };
  struct Wanted {
    uint64_t key;
    int face, ring;
    double u, v, span;
    Axis centre;
    float distance;
  };

  const Surface &surface;
  const Geography &geography;
  const TileCache &tiles;
  EcosystemQuery ecosystem;
  std::vector<Axis> replacedVents;
  std::string defines =
      "#define FORMS " + std::to_string(int(field::obstacleForms)) + "\n";
  std::string scatterDefines;
  EcosystemRockShapes scatterShapes;
  std::unique_ptr<Program> scatter, editedScatter, cull, shade, caster;
  GLuint vao = 0, vertexBuffer = 0, indexBuffer = 0, jobBuffer = 0,
         nodeBuffer = 0, substrateBuffer = 0, rockBuffer = 0, seenBuffer = 0, drawBuffer = 0,
         markBuffer = 0, relief = 0, stone = 0;
  hiz::RescueList rescueList;
  bool predict = false;
  std::vector<Draw> blank;
  std::vector<Slot> slots;
  std::unordered_map<uint64_t, int> resident;
  std::vector<int> spare;
  std::vector<Wanted> wanted;
  std::vector<NodeRecord> active;
  int hand = 0;
  size_t changeCursor = 0;
  uint64_t gatherCount = 0;
  size_t settledLast = 0;
  uint64_t casterRevision = 0;
  Axis origin{0, 0, 0}, gatheredAt{0, 0, 0};
  V3 originFromEye{};
  bool gathered = false, pending = false;

  // GPU time of each stage, when profiling: timestamps either side.
  static constexpr int stages = 3 + Shadows::cascades;
  GLuint clock[2 * stages]{};
  std::array<bool, stages> stamped{};
  void stamp(int stage, bool end) {
    if (!profile)
      return;
    glQueryCounter(clock[stage * 2 + end], GL_TIMESTAMP);
    stamped[stage] = end;
  }

  static std::string withDefines(const std::string &source,
                                 const std::string &defines) {
    auto line = source.find('\n');
    return source.substr(0, line + 1) + defines + source.substr(line + 1);
  }
  static GLuint storage(GLsizeiptr bytes, GLenum usage) {
    GLuint id;
    glGenBuffers(1, &id);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, id);
    glBufferData(GL_SHADER_STORAGE_BUFFER, bytes, nullptr, usage);
    return id;
  }
  void meshes(const std::vector<rocks::Form> &forms) {
    std::vector<rocks::Point> vertices;
    std::vector<uint32_t> indices;
    blank.assign((views + 1) * buckets, Draw{});
    for (int f = 0; f < int(forms.size()); ++f)
      for (int detail = 0; detail < 3; ++detail) {
        const auto &s = forms[f].detail[detail];
        Draw d{GLuint(s.indices.size()), 0, GLuint(indices.size()),
               GLint(vertices.size()), 0};
        for (int v = 0; v <= views; ++v)
          blank[v * buckets + f * 3 + detail] = d;
        vertices.insert(vertices.end(), s.vertices.begin(), s.vertices.end());
        indices.insert(indices.end(), s.indices.begin(), s.indices.end());
      }
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vertexBuffer);
    glBindBuffer(GL_ARRAY_BUFFER, vertexBuffer);
    glBufferData(GL_ARRAY_BUFFER,
                 GLsizeiptr(vertices.size() * sizeof(rocks::Point)),
                 vertices.data(), GL_STATIC_DRAW);
    const int sizes[4] = {3, 3, 3, 4}, offsets[4] = {0, 12, 24, 36};
    for (int i = 0; i < 4; ++i) {
      glEnableVertexAttribArray(i);
      glVertexAttribPointer(i, sizes[i], GL_FLOAT, GL_FALSE,
                            sizeof(rocks::Point),
                            reinterpret_cast<void *>(size_t(offsets[i])));
    }
    glGenBuffers(1, &indexBuffer);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBuffer);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER,
                 GLsizeiptr(indices.size() * sizeof(uint32_t)), indices.data(),
                 GL_STATIC_DRAW);
    glBindVertexArray(0);
  }
  // Nodes of one ring within its range of the eye, walking the quadtree.
  void gather(int ring, int face, uint32_t ix, uint32_t iy, int level,
              const Axis &eyeDir) {
    double span = std::ldexp(2., -level), u = ix * span - 1, v = iy * span - 1;
    Axis d = cubeAxis(face, u + span * .5, v + span * .5), apart = d - eyeDir;
    float distance = float(std::sqrt(inner(apart, apart))) * radius,
          bound = float(span) * .708f * radius;
    if (distance - bound > rings[ring].range + float(margin))
      return;
    if (level < rings[ring].level) {
      for (uint32_t j = 0; j < 2; ++j)
        for (uint32_t i = 0; i < 2; ++i)
          gather(ring, face, ix * 2 + i, iy * 2 + j, level + 1, eyeDir);
      return;
    }
    // The surveyed watershed stands no rock of ours.
    if (face == 2 && std::max({std::abs(u), std::abs(u + span), std::abs(v),
                               std::abs(v + span)}) *
                             radius <
                         24600)
      return;
    // Nor do the open plains and the sea floor: every rule of placement
    // asks for a fold belt, a dry province or a wet one. Such a node is
    // never settled, sorted or stored. The broad nodes are held to a
    // closer test, since a province may begin inside one.
    if (!supportsMacroObstacles(geography,d,ring))
      return;
    wanted.push_back({TileCache::key(face, level, ix, iy), face, ring, u, v,
                      span, d, distance});
  }
  void bindStorage() const {
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, nodeBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, rockBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, seenBuffer);
  }
  void view(Program &program, const RenderFrame &frame) {
    program.set("projection", sceneProjection(frame));
    program.set("forwardDir", frame.forward);
    program.set("rightDir", frame.right);
    program.set("upDir", frame.up);
    program.set("originFromEye", originFromEye);
  }
  static double nodeInfluence(int ring) {
    double span = std::ldexp(2., -rings[ring].level);
    return .708 * radius * span + EcosystemQuery::influence(ring);
  }

  // Cached slots can outlive the camera window. Discard both active and
  // inactive affected nodes; an old empty node may gain its first boulder.
  bool invalidate(const GenesisChanges &changes, Axis eye) {
    if (changes.empty())
      return false;
    for (auto it = resident.begin(); it != resident.end();) {
      int slot = it->second;
      int level = int(it->first >> 54 & 31);
      if (changes.intersects(slots[slot].centre,
                             nodeInfluence((level - rings[0].level) / 2))) {
        spare.push_back(slot);
        slots[slot] = {};
        it = resident.erase(it);
      } else {
        ++it;
      }
    }
    return changes.intersects(normalized(eye),
                              rings[0].range + margin + nodeInfluence(0));
  }

  void configureScatter(Program &program) const {
    TileCache::fieldInputs(program, geography);
    const TideGate &gate = surface.tideGate();
    program.set("gateOrigin", gate.origin);
    program.set("gateAlong", gate.along);
    program.set("gateAcross", gate.across);
    program.set("reach", rings[0].range, rings[1].range, rings[2].range,
                rings[3].range);
  }
  // Find the nodes in range, settle the ones that have just come into it
  // and write the table of them all.
  void gatherNodes(const RenderFrame &frame, const GenesisChanges &changes) {
    ++gatherCount;
    gathered = true;
    gatheredAt = frame.eyeD;
    Axis apart = frame.eyeD - origin;
    if (inner(apart, apart) > originReach * originReach)
      origin = frame.eyeD;
    wanted.clear();
    double eyeRadius = std::sqrt(inner(frame.eyeD, frame.eyeD));
    Axis eyeDir = frame.eyeD * (1. / eyeRadius);
    for (int ring = 0; ring < ringCount; ++ring)
      if (eyeRadius - radius < 7000 + rings[ring].range)
        for (int face = 0; face < 6; ++face)
          gather(ring, face, 0, 0, 0, eyeDir);

    std::vector<const Wanted *> missing;
    std::vector<int> present;
    for (const auto &node : wanted) {
      auto it = resident.find(node.key);
      if (it == resident.end())
        missing.push_back(&node);
      else {
        slots[it->second].used = gatherCount;
        present.push_back(it->second);
      }
    }
    // The node deepest into the range of its own ring is settled first: its
    // rocks are the nearest to showing, whatever their size.
    std::sort(missing.begin(), missing.end(),
              [](const Wanted *a, const Wanted *b) {
                return a->distance * rings[b->ring].range <
                       b->distance * rings[a->ring].range;
              });
    // A quarter of a long queue goes at once, so a fast flight never falls
    // far behind the ground it is crossing.
    size_t budget =
        frame.historyReset
            ? missing.size()
            : std::min(missing.size(),
                       std::max<size_t>(nodesPerGathering, missing.size() / 4));
    // Immediately settle every edited node visible this frame, even during
    // streaming or after a move into a formerly empty province.
    if (!changes.empty()) {
      auto rest = std::stable_partition(
          missing.begin(), missing.end(), [&](const Wanted *node) {
            return changes.intersects(node->centre, nodeInfluence(node->ring));
          });
      budget = std::max(budget, size_t(rest - missing.begin()));
    }
    std::vector<Job> jobs;
    for (size_t k = 0; k < budget; ++k) {
      const Wanted &node = *missing[k];
      int slot = -1;
      if (!spare.empty()) {
        slot = spare.back();
        spare.pop_back();
      } else
        for (int tries = 0; tries < slotCount && slot < 0; ++tries) {
          hand = (hand + 1) % slotCount;
          if (slots[hand].used < gatherCount) {
            resident.erase(slots[hand].key);
            slot = hand;
          }
        }
      if (slot < 0)
        break;
      slots[slot] = {node.key, gatherCount, node.centre};
      resident[node.key] = slot;
      present.push_back(slot);
      int cells = 1 << (12 + node.ring * 2);
      jobs.push_back(
          {{node.u, node.v, node.span, double(node.face)},
           {slot * perNode, node.ring, int((node.u + 1) * .5 * cells),
            int((node.v + 1) * .5 * cells)},
           {}});
    }
    pending = jobs.size() < missing.size();
    settledLast = jobs.size();
    if (!jobs.empty() || active.size() != present.size() ||
        std::any_of(active.begin(), active.end(), [&](const NodeRecord &node) {
          return slots[int(node.rel[3])].used != gatherCount;
        }))
      ++casterRevision;
    if (!jobs.empty()) {
      // OUTCROP_CLIFF_STATS logs how many nodes each gathering settles and
      // how long the GPU takes over them.
      static const bool stats = std::getenv("OUTCROP_CLIFF_STATS") != nullptr;
      auto started = std::chrono::steady_clock::now();
      std::vector<EcosystemQuery::SiteTerrain> substrate(jobs.size() * perNode);
      auto fill = [&](size_t first, size_t last) {
        for (size_t i = first; i < last; ++i) {
          const auto &j = jobs[i];
          for (int k = 0; k < perNode; ++k)
            substrate[i * perNode + k] = ecosystem.sampleCell(
                int(j.rect[3]), j.id[1], j.id[2] + k % 4, j.id[3] + k / 4);
        }
      };
      size_t workers = std::min<size_t>(8, (jobs.size() + 127) / 128);
      std::vector<std::future<void>> work;
      for (size_t w = 1; w < workers; ++w)
        work.push_back(std::async(std::launch::async, fill,
                                  jobs.size() * w / workers,
                                  jobs.size() * (w + 1) / workers));
      fill(0, jobs.size() / workers);
      for (auto &done : work)
        done.get();
      glNamedBufferData(substrateBuffer,GLsizeiptr(substrate.size()*sizeof(substrate[0])),substrate.data(),GL_STREAM_DRAW);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER,6,substrateBuffer);
      if (geography.hasOutposts() && !editedScatter) {
        editedScatter =
            buildProgram("rock-scatter-outpost.comp",
                         withDefines(rockScatterSource(true), scatterDefines));
        editedScatter->use();
        glUniform4fv(editedScatter->loc("form[0]"), field::obstacleForms, &scatterShapes.form[0].x);
        glUniform2fv(editedScatter->loc("collider[0]"), field::obstacleForms, &scatterShapes.bounds[0].x);
        configureScatter(*editedScatter);
      }
      if (geography.hasOutposts()) {
        surface.bindTerrainField(*editedScatter);
      } else {
        scatter->use();
        tiles.bindField();
      }
      glBindBuffer(GL_SHADER_STORAGE_BUFFER, jobBuffer);
      glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
                      GLsizeiptr(jobs.size() * sizeof(Job)), jobs.data());
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, jobBuffer);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, rockBuffer);
      glDispatchCompute(GLuint(jobs.size()), 1, 1);
      glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
      glActiveTexture(GL_TEXTURE0);
      if (stats) {
        glFinish();
        std::chrono::duration<double, std::milli> spent =
            std::chrono::steady_clock::now() - started;
        std::cerr << "cliffs settled " << jobs.size() << " of "
                  << missing.size() << " nodes in " << spent.count()
                  << " ms | resident " << present.size() << "\n";
      }
    }
    active.clear();
    for (int slot : present) {
      const Axis &c = slots[slot].centre;
      V3 rel = (c * double(radius) - origin).render();
      active.push_back(
          {{rel.x, rel.y, rel.z, float(slot)},
           {float(c.x), float(c.y), float(c.z), 0}});
    }
    if (!active.empty()) {
      glBindBuffer(GL_SHADER_STORAGE_BUFFER, nodeBuffer);
      glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
                      GLsizeiptr(active.size() * sizeof(NodeRecord)),
                      active.data());
    }
  }
  // The one program of both scene passes, with everything it samples.
  void bind(const RenderFrame &frame, const SurfaceLighting &light,
            bool depthOnly) {
    shade->use();
    view(*shade, frame);
    light.apply(*shade, 9);
    shade->set("causticClock", float(std::fmod(frame.time, 1000.)));
    glBindTextureUnit(19, light.columnMap);
    shade->set("depthOnly", int(depthOnly));
    glActiveTexture(GL_TEXTURE5);
    glBindTexture(GL_TEXTURE_2D, stone);
    glActiveTexture(GL_TEXTURE8);
    glBindTexture(GL_TEXTURE_2D, relief);
  }
  void submit(int which) const {
    bindStorage();
    glBindVertexArray(vao);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, drawBuffer);
    glMultiDrawElementsIndirect(
        GL_TRIANGLES, GL_UNSIGNED_INT,
        reinterpret_cast<void *>(size_t(which) * buckets * sizeof(Draw)),
        buckets, sizeof(Draw));
    glBindVertexArray(0);
  }

public:
  // Records a GPU timestamp either side of each stage.
  bool profile = false;
  // Off, the planet is drawn without them. OUTCROP_NO_CLIFFS starts it off.
  uint64_t obstacleRevision() const { return casterRevision; }
  GLuint stoneRelief() const { return relief; }
  bool enabled = std::getenv("OUTCROP_NO_CLIFFS") == nullptr;

  void sculptVolumes(int n, std::array<float, 4> bounds = {0.f, 0.f, 0.f, 0.f}) {
    voxelCount(*cull, n, bounds);
  }
  explicit Cliffs(const Surface &globe)
      : surface(globe), geography(globe.field()), tiles(globe.tiles()), ecosystem(geography), stone(globe.stone()),
        slots(slotCount) {
    auto forms = rocks::library();
    forms[field::emergentTree] = emergentTreeMesh();
    forms.push_back(rocks::sinterPipes(127, true));
    forms.push_back(rocks::sulfideCone(113));
    meshes(forms);
    std::string names;
    for (const auto &form : rocks::names)
      names += std::string("const int ") + form.name + " = " +
               std::to_string(int(form.index)) + ";\n";
    scatterDefines = defines + names;
    scatter = buildProgram("rock-scatter.comp",
                           withDefines(rockScatterSource(), scatterDefines));
    cull =
        buildProgram("rock-cull.comp", withDefines(rockCullSource(), defines + names));
    shade = buildProgram("rock.vert-frag", withDefines(rockVertex, defines),
                         withDefines(rockFragment, defines));
    caster =
        buildProgram("rock-caster.vert", withDefines(rockCasterVertex, defines),
                     std::string(casterFragment));

    scatterShapes = measureEcosystemRocks(forms);
    std::vector<float> extent(forms.size() * 2);
    for (size_t f = 0; f < forms.size(); ++f) {
      extent[f * 2] = forms[f].seen();
      extent[f * 2 + 1] = forms[f].bound();
    }
    for (Program *p : {scatter.get(), shade.get(), caster.get()}) {
      p->use();
      glUniform4fv(p->loc("form[0]"), field::obstacleForms, &scatterShapes.form[0].x);
    }
    scatter->use();
    glUniform2fv(scatter->loc("collider[0]"), field::obstacleForms, &scatterShapes.bounds[0].x);
    cull->use();
    std::vector<float> envelope(2 * forms.size(), 0.f);
    for (size_t i = 0; i < forms.size(); ++i)
      for (const auto &lod : forms[i].detail)
        for (const auto &v : lod.vertices) {
          envelope[2 * i] =
              std::max(envelope[2 * i], std::sqrt(dot(v.pos, v.pos)));
          if (forms[i].stance == 0)
            envelope[2 * i + 1] =
                std::max(envelope[2 * i + 1], std::abs(v.follow));
        }
    glUniform2fv(cull->loc("meshEnvelope[0]"), GLsizei(forms.size()),
                 envelope.data());
    glUniform2fv(cull->loc("extent[0]"), GLsizei(forms.size()), extent.data());
    configureScatter(*scatter);
    shade->use();
    auto wind = geography.terrain.windMain;
    shade->set("highlandAxis", mountainRegion());
    shade->set("snowWind", V3{wind.x, wind.y, wind.z});
    glUniform1i(shade->loc("outcropStone"), 5);
    glUniform1i(shade->loc("gateRelief"), 8);
    relief =
        texture(fs::path(WORLD_DATA_DIR) / "watershed_cliff/relief.png", true);

    glCreateBuffers(1,&substrateBuffer);
    jobBuffer = storage(sizeof(Job) * slotCount, GL_STREAM_DRAW);
    nodeBuffer = storage(sizeof(NodeRecord) * slotCount, GL_STREAM_DRAW);
    rockBuffer = storage(GLsizeiptr(96) * slotCount * perNode, GL_DYNAMIC_COPY);
    seenBuffer =
        storage(GLsizeiptr(sizeof(GLuint)) * views * slotCount * perNode,
                GL_DYNAMIC_COPY);
    markBuffer = storage(GLsizeiptr(sizeof(GLuint)) * slotCount * perNode,
                         GL_DYNAMIC_COPY);
    drawBuffer =
        storage(GLsizeiptr(sizeof(Draw) * blank.size()), GL_DYNAMIC_COPY);
    for (int i = slotCount - 1; i >= 0; --i)
      spare.push_back(i);
    glGenQueries(GLsizei(std::size(clock)), clock);
  }
  Cliffs(const Cliffs &) = delete;
  ~Cliffs() {
    for (GLuint id : {vertexBuffer, indexBuffer, jobBuffer, nodeBuffer,
                      substrateBuffer, rockBuffer, seenBuffer, drawBuffer, markBuffer})
      glDeleteBuffers(1, &id);
    glDeleteVertexArrays(1, &vao);
    glDeleteTextures(1, &relief);
    glDeleteQueries(GLsizei(std::size(clock)), clock);
  }

  // Settle the nodes that have come into range and sort every resident rock
  // into this frame's draws. After a camera cut every node in range is
  // settled before the frame is drawn. In flight a bounded number are, the
  // most pressing first, each at the edge of its range where its rocks are
  // still too small to see.
  void prepare(const RenderFrame &frame, const ShadowBindings &shadows,
               bool weatherCasters = false,
               const hiz::Pyramid *pyramid = nullptr) {
    predict = pyramid && pyramid->ready();
    stamped.fill(false);
    if (!enabled) {
      if (!active.empty()) ++casterRevision;
      active.clear();
      gathered = false;
      return;
    }
    stamp(0, false);
    Axis moved = frame.eyeD - gatheredAt;
    auto changes = consumeGenesisChanges(geography, changeCursor);
    if (invalidate(changes, frame.eyeD) || !gathered || pending ||
        frame.historyReset || inner(moved, moved) > margin * margin)
      gatherNodes(frame, changes);
    originFromEye = (origin - frame.eyeD).render();
    if (active.empty()) {
      stamp(0, true);
      return;
    }
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, drawBuffer);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0,
                    GLsizeiptr(blank.size() * sizeof(Draw)), blank.data());

    cull->use();
    bindStorage();
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, drawBuffer);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, markBuffer);
    int total = int(active.size()) * perNode;
    rescueList.reset(predict ? total : 0);
    cull->set("hizValid", 0);
    if (pyramid)
      pyramid->bind(*cull, frame);
    cull->set("countStats", int(pyramid && pyramid->stats));
    surface.bindSeasons(26);
    cull->set("total", total);
    std::array<V3,16> replaced{};
    for (size_t j=0;j<replacedVents.size();++j)
      replaced[j]=(replacedVents[j]-frame.eyeD).render();
    cull->set("replacedVentCount",int(replacedVents.size()));
    if (!replacedVents.empty())
      glUniform3fv(cull->loc("replacedVent[0]"),GLsizei(replacedVents.size()),&replaced[0].x);
    cull->set("weatherCasters", int(weatherCasters));
    cull->set("originFromEye", originFromEye);
    cull->set("forwardDir", frame.forward);
    cull->set("rightDir", frame.right);
    cull->set("upDir", frame.up);
    float ty = std::tan(frame.fov * .5f), tx = ty * frame.aspect;
    cull->set("lens", tx, ty, std::sqrt(1 + tx * tx), std::sqrt(1 + ty * ty));
    float texel[4]{0, 0, 0, shadows.valid ? 1.f : 0.f};
    for (int i = 0; i < Shadows::cascades; ++i) {
      const auto &m = shadows.lightVP[i].e;
      texel[i] = 2 / (Shadows::size *
                      std::sqrt(m[0] * m[0] + m[4] * m[4] + m[8] * m[8]));
    }
    glUniformMatrix4fv(cull->loc("cascade[0]"), Shadows::cascades, GL_FALSE,
                       shadows.lightVP[0].e.data());
    glUniform4fv(cull->loc("cascadeTexel"), 1, texel);
    for (int stage = 0; stage < 3; ++stage) {
      cull->set("stage", stage);
      glDispatchCompute(stage == 1 ? 1 : GLuint((total + 63) / 64), 1, 1);
      glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_COMMAND_BARRIER_BIT);
    }
    stamp(0, true);
  }
  // Depth of every rock a cascade can see, into that cascade.
  void drawCasters(const RenderFrame &, int cascade, const Matrix &lightVP) {
    if (active.empty())
      return;
    stamp(3 + cascade, false);
    caster->use();
    caster->set("lightVP", lightVP);
    caster->set("originFromEye", originFromEye);
    submit(1 + cascade);
    stamp(3 + cascade, true);
  }
  // Depth of the rocks in view, ahead of the terrain: ground a rock hides is
  // never shaded, and each pixel of rock is then shaded once.
  void drawDepth(const RenderFrame &frame, const SurfaceLighting &light) {
    if (active.empty())
      return;
    stamp(1, false);
    glEnable(GL_CULL_FACE);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    bind(frame, light, true);
    submit(0);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDisable(GL_CULL_FACE);
    stamp(1, true);
  }
  // Recover cliff depth before GL_EQUAL shading and the foliage ground
  // multiplier. Only the compact previous-frame rejects enter this draw.
  void rescueDepth(const RenderFrame &frame, const SurfaceLighting &light,
                   GLuint sceneDepth) {
    if (active.empty() || !predict)
      return;
    cull->use();
    hiz::Pyramid::bindCamera(*cull, sceneDepth, hiz::viewProj(frame), {},
                             frame.nearZ);
    bindStorage();
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, drawBuffer);
    cull->set("stage", 3);
    rescueList.dispatch();
    glEnable(GL_CULL_FACE);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    bind(frame, light, true);
    submit(4);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDisable(GL_CULL_FACE);
  }
  bool drawing() const { return !active.empty(); }
  void reportOcclusion(const hiz::Pyramid &pyramid) const {
    if (!pyramid.stats || active.empty() || !predict)
      return;
    auto counts = rescueList.counts();
    std::fprintf(stderr, "cliff Hi-Z culled %u rescued %u\n", counts.culled,
                 counts.rescued);
  }
  // Colour, where the depth pass left a rock nearest.
  void draw(const RenderFrame &frame, const SurfaceLighting &light) {
    if (active.empty())
      return;
    stamp(2, false);
    glEnable(GL_CULL_FACE);
    glDepthFunc(GL_EQUAL);
    glDepthMask(GL_FALSE);
    bind(frame, light, false);
    submit(0);
    if (predict)
      submit(4);
    glDepthMask(GL_TRUE);
    glDepthFunc(sceneDepthFunc(frame));
    glDisable(GL_CULL_FACE);
    glActiveTexture(GL_TEXTURE0);
    stamp(2, true);
  }

  // Milliseconds the GPU spent last profiled frame settling and sorting, on
  // shadow casters, on the depth pass and on colour. Waits for the GPU.
  std::array<double, 4> stageMs() const {
    std::array<double, 4> ms{};
    auto span = [&](int stage) {
      if (!stamped[stage])
        return 0.;
      GLuint64 a = 0, b = 0;
      glGetQueryObjectui64v(clock[stage * 2], GL_QUERY_RESULT, &a);
      glGetQueryObjectui64v(clock[stage * 2 + 1], GL_QUERY_RESULT, &b);
      return double(b - a) * 1e-6;
    };
    ms[0] = span(0);
    for (int c = 0; c < Shadows::cascades; ++c)
      ms[1] += span(3 + c);
    ms[2] = span(1);
    ms[3] = span(2);
    return ms;
  }
  auto ventSites(Axis eye, double reach) { return ecosystem.obstaclesNear(eye,reach,2); }
  void replaceVents(const std::vector<Axis> &anchors) {
    replacedVents.assign(anchors.begin(),anchors.begin()+std::min<size_t>(16,anchors.size()));
  }
  std::vector<Axis> smokerMouths(Axis eye, std::vector<Axis> tips = {}) {
    for (auto &rock : ecosystem.obstaclesNear(eye, 55., 2)) {
      if ((rock.species == rocks::SinterPipes ||
           rock.species == rocks::SinterCone || rock.species == rocks::FissureArch) &&
          PlanetVoxels::altitude(rock.position) < -120.) {
        if (std::any_of(replacedVents.begin(),replacedVents.end(),[&](Axis p) {
              Axis delta=p-rock.position; return inner(delta,delta)<.01;
            })) continue;
        Axis up = normalized(rock.position);
        Axis t = normalized(
            wedge(up, std::abs(up.y) < .9 ? Axis{0, 1, 0} : Axis{1, 0, 0}));
        Axis back = t * std::cos(rock.yaw) + wedge(up, t) * std::sin(rock.yaw);
        auto addMouth = [&](V3 top, bool followsBed) {
          top = top * rock.scale;
          Axis lateral = wedge(up, back) * top.x + back * top.z;
          double floorDelta = followsBed
              ? geography.elevation(normalized(rock.position + lateral)) - geography.elevation(up)
              : 0.;
          tips.push_back(rock.position + lateral + up * (top.y + floorDelta - .20));
        };
        if (rock.species == rocks::FissureArch) {
          for (const auto &vent : rocks::fissureVents)
            addMouth({vent.foot.x, vent.height, vent.foot.z}, true);
        } else {
          addMouth(ecosystemRockShapes().peak[rock.species], rock.species == rocks::SinterPipes);
        }
      }
    }
    std::sort(tips.begin(), tips.end(), [&](Axis a, Axis b) {
      return inner(a - eye, a - eye) < inner(b - eye, b - eye);
    });
    if (tips.size() > 12)
      tips.resize(12);
    return tips;
  }
  // Nodes resident round the eye this frame, and how many were settled.
  std::array<size_t, 2> counts() const { return {active.size(), settledLast}; }
  // One settled rock read back from the GPU, for checks and tests.
  struct Settled {
    int mesh;
    float size, altitude, range, radiusM, heightM;
    V3 right; // local X axis from the uploaded mesh quaternion
    Axis position; // from the centre of the planet
  };
  std::vector<Settled> census() const {
    std::vector<Settled> all;
    std::vector<float> records(size_t(perNode) * 24);
    for (const auto &node : active) {
      int slot = int(node.rel[3]);
      glGetNamedBufferSubData(rockBuffer, GLintptr(slot) * perNode * 96,
                              perNode * 96, records.data());
      for (int k = 0; k < perNode; ++k) {
        const float *r = records.data() + k * 24;
        if (r[3] <= 0)
          continue;
        const Axis &c = slots[slot].centre;
        V3 q{r[4],r[5],r[6]}, x{1,0,0};
        V3 right = x+cross(q,cross(q,x)+x*r[7])*2;
        all.push_back({int(r[11]), r[3], r[8], r[10], r[9], r[15], right,
                       c * double(radius) + Axis{r[0], r[1], r[2]}});
      }
    }
    return all;
  }
};
} // namespace planet
