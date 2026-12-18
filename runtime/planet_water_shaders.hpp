#pragma once
#include "planet_render_state.hpp"
#include "planet_tides_shaders.hpp"
#include "planet_voxel_gpu.hpp"
#include <string>

namespace planet {
// What a surface shader needs to read the live fluid grid around the viewer.
// The grid lies on the tangent plane at its anchor. Cells are addressed
// modulo the grid side, so the textures never move while the window rolls.
struct WaterBindings {
  bool live = false;
  GLuint surface = 0, shape = 0, coastalStage = 0, coastalMotion = 0, wetAge = 0, bed = 0;
  V3 east{1, 0, 0}, north{0, 0, 1}; // tangent axes, scaled to the water level
  V3 eye{};                         // eye relative to the anchor on the datum
  float anchorX = 0, anchorZ = 0;   // anchor in cells, modulo the grid side
  float cell = 1, side = 512;
  float centreX = 0, centreZ = 0, halfExtent = 1; // window, metres from anchor
  float time = 0;
  float depth = 0; // metres of water over the eye; zero in air
  float plane = 0; // still water level of the window above the datum
};

// Depth, discharge east and north, and foam share one texel. The bed texel
// holds the bed below the still water plane, the slope that drives the reach
// and whether the solver speaks for the water there.
inline constexpr char waterGridGLSL[] = R"GLSL(
const int SIDE = 512, MASK = SIDE - 1;
const float GRAVITY = WORLD_GRAVITY, WET_FILM = .009, DRY = .00001;
uniform ivec2 gridOrigin; // lattice cell at the corner of the window
uniform float cell, deepest;
)GLSL";

// One bit per cell of the geography wet graph, including the neighbouring
// beach and estuary cells. Shared by receivers, the carrier and the bed.
inline const std::string oceanTideGLSL = tides::tideBlockGLSL + R"GLSL(
layout(std430,binding=13) readonly buffer OceanConnections { uint tideCoastBits[]; };
bool oceanTidalColumn(vec3 d) {
  if (tideInfo.x < .5 || (d.y > .99 && max(abs(d.x),abs(d.z))*WORLD_RADIUS_M < 15384.*d.y))
    return false;
  for(int k=0;k<int(tideInfo.y);++k) {
    vec3 delta=(d-basinFrame[k][0].xyz)*WORLD_RADIUS_M;
    if(dot(delta,delta)<basinFrame[k][0].w*basinFrame[k][0].w) return true;
  }
  vec3 a=abs(d); vec2 uv; int f;
  if(a.x>=a.y && a.x>=a.z){f=d.x>0.?0:1;uv=vec2(d.x>0.?-d.z:d.z,-d.y)/a.x;}
  else if(a.y>=a.z){f=d.y>0.?2:3;uv=vec2(d.x,d.y>0.?d.z:-d.z)/a.y;}
  else {f=d.z>0.?4:5;uv=vec2(d.z>0.?d.x:-d.x,-d.y)/a.z;}
  ivec2 cell=clamp(ivec2((uv+1.)*192.),ivec2(0),ivec2(383));
  int i=(f*384+cell.y)*384+cell.x;
  return (tideCoastBits[i>>5] & (1u<<uint(i&31)))!=0u;
}
float oceanLevel(vec3 d) { return oceanTidalColumn(d) ? tideLevel(d) : 0.; }
// Extinction per metre of fully silty water, red to blue, and the colour it
// scatters back. Murky estuaries see their bed to roughly half a metre.
const vec3 siltExtinction = vec3(1.4, 1.7, 2.3), siltScatter = vec3(.085, .072, .046);
// Fraction of estuarine silt held in suspension in the landward basin behind
// a tidal inlet. The flood stirs fines off the flats, so this water hides its
// bed within a few decimetres and diffuses any caustic net. The basin weight
// is smooth in position; moonless worlds have no basins.
float tideSilt(vec3 d) {
  float silt = 0.;
  for (int k = 0; k < int(tideInfo.y); ++k) silt = max(silt, tideBasinWeight(d, k));
  return silt;
}
)GLSL";

inline constexpr char waterTideTargetGLSL[] = R"GLSL(
uniform ivec2 anchor;
uniform vec3 tideTarget; // sea stage at the anchor, east and north grades
uniform vec2 basinTarget, offshoreVelocity;
uniform vec4 inletVelocity;
uniform float inletFraction;
vec2 reservoirVelocity(int owner) {
  if(owner==1) return offshoreVelocity;
  if(owner==2) return inletVelocity.xy;
  return owner==3 ? inletVelocity.zw : vec2(0);
}
uniform int tidalBoundary;
float waterTarget(float flags, vec2 metres, float basinShare) {
  int owner=int(flags)>>4;
  float sea=tideTarget.x+dot(tideTarget.yz,metres);
  if(owner>=2) return mix(sea,basinTarget[owner-2],basinShare);
  return owner==1 ? sea : 0.;
}
vec2 gridMetres(ivec2 t) {
  return (vec2(gridOrigin-anchor+((t-gridOrigin)&MASK))+.5)*cell;
}
)GLSL";

// One step of the creek's shallow-water scheme, gathered per cell: hydrostatic
// reconstruction against the higher bed at each face, a Rusanov flux, and
// semi-implicit Manning drag, with the stage and velocity sloped inside each
// cell. Entrained air rides the new velocity.
inline const std::string waterStepSource = std::string(R"GLSL(#version 460 core
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0) uniform sampler2D stateIn;
layout(binding = 1) uniform sampler2D bedIn;
layout(rgba32f, binding = 0) uniform writeonly restrict image2D stateOut;
)GLSL") + waterGridGLSL + waterTideTargetGLSL + R"GLSL(
uniform float dt, manning, speedLimit, seconds;
uniform vec2 current, windDrag;
layout(binding=27) uniform sampler2D incidentStage;
layout(binding=28) uniform sampler2D incidentMotion;
layout(binding=9) uniform sampler2D inletBed; // reservoir share and local quadratic form drag
#ifdef WATER_FLUX_AUDIT
layout(rgba32f,binding=3) uniform image2D waterBudget;
#endif
uniform int hasIncident;
uniform vec4 swell[2]; // whole turns across the grid east and north, phase now, forcing slope
struct Fluid { float surface, bed, depth, u, v; };
Fluid fluidAt(ivec2 t) {
  vec4 s = texelFetch(stateIn, t & MASK, 0);
  vec4 ground = texelFetch(bedIn, t & MASK, 0);
  float bed = max(ground.r, -deepest);
  // Gravity acts on eta minus the equilibrium tidal potential. Reconstruct
  // on that effective bed so face pressure and g*h*grad(T) cancel exactly
  // even beside a dry bank. The stored bed and water depth stay physical.
  if ((int(ground.a)>>4)>0) bed -= dot(tideTarget.yz,gridMetres(t));
  float inv = s.r > DRY ? 1. / s.r : 0.;
  return Fluid(bed + s.r, bed, s.r, s.g * inv, s.b * inv);
}
// Slope of the stage and the velocity across cell `b`, limited so that no
// new crest is made. Beside a dry cell the water is taken as level.
vec3 slopeAt(Fluid a, Fluid b, Fluid c) {
  if (min(a.depth, min(b.depth, c.depth)) <= WET_FILM) return vec3(0);
  vec3 back = vec3(b.surface - a.surface, b.u - a.u, b.v - a.v), on = vec3(c.surface - b.surface, c.u - b.u, c.v - b.v);
  return .5 * (sign(back) + sign(on)) * min(abs(back), abs(on));
}
// The cell's water where it meets the next cell up (+1) or down (-1) the axis.
Fluid edge(Fluid c, vec3 slope, float side) {
  c.surface += .5 * side * slope.x; c.u += .5 * side * slope.y; c.v += .5 * side * slope.z;
  c.depth = max(0., c.surface - c.bed);
  return c;
}
// Mass, normal momentum, tangential momentum and the pressure jump across
// the face between `a` and `b`, which lies one cell further along the axis.
vec4 face(Fluid a, Fluid b, bool across) {
  float crest = max(a.bed, b.bed);
  float hL = max(0., a.surface - crest), hR = max(0., b.surface - crest);
  if (hL == 0. && hR == 0.) return vec4(0);
  float uL = across ? a.u : a.v, uR = across ? b.u : b.v;
  float vL = across ? a.v : a.u, vR = across ? b.v : b.u;
  float speed = max(abs(uL) + sqrt(GRAVITY * a.depth), abs(uR) + sqrt(GRAVITY * b.depth));
  float qL = hL * uL, qR = hR * uR;
  return vec4(.5 * (qL + qR - speed * (hR - hL)),
              .5 * (qL * uL + qR * uR - speed * (qR - qL)),
              .5 * (qL * vL + qR * vR - speed * (hR * vR - hL * vL)),
              .25 * GRAVITY * (hR - hL) * (hR + hL));
}
// At an open face keep the outgoing Riemann invariant from the interior.
Fluid openFace(Fluid inner,vec2 normal,vec3 incident) {
  float h=max(0.,incident.x-inner.bed);
  if(h<=DRY || (tidalBoundary==0 && inner.bed>=0.)) return inner;
  vec2 u=vec2(inner.u,inner.v), target=incident.yz/h;
  float un=dot(u,normal),c=sqrt(GRAVITY*inner.depth);
  if(un>=c && c>0.) return inner;
  float incoming=dot(target,normal)-2.*sqrt(GRAVITY*h);
  float outgoing=un+2.*c;
  float faceC=max(0.,.25*(outgoing-incoming));
  float faceH=faceC*faceC/GRAVITY;
  vec2 vel=u+normal*(.5*(outgoing+incoming)-un);
  if(un<=-c && c>0.) {faceH=h;vel=target;}
  return Fluid(inner.bed+faceH,inner.bed,faceH,vel.x,vel.y);
}
float hash21(vec2 p) {
  p = fract(p * vec2(.1031, .1030)); p += dot(p, p.yx + 33.33);
  return fract((p.x + p.y) * p.y);
}
float pockets(vec2 p) {
  vec2 i = floor(p), f = p - i; f = f * f * (3. - 2. * f);
  return mix(mix(hash21(i), hash21(i + vec2(1, 0)), f.x), mix(hash21(i + vec2(0, 1)), hash21(i + 1.), f.x), f.y);
}
void main() {
  ivec2 t = ivec2(gl_GlobalInvocationID.xy), w = (t - gridOrigin) & MASK;
  Fluid here = fluidAt(t);
  // Past the window the water carries on as it is: waves and current leave.
  Fluid west = w.x == 0 ? here : fluidAt(t - ivec2(1, 0)), east = w.x == MASK ? here : fluidAt(t + ivec2(1, 0));
  Fluid south = w.y == 0 ? here : fluidAt(t - ivec2(0, 1)), north = w.y == MASK ? here : fluidAt(t + ivec2(0, 1));
  vec4 old = texelFetch(stateIn, t, 0), ground = texelFetch(bedIn, t, 0);
  int owner=int(ground.a)>>4;
  float bed=max(ground.r,-deepest);
  vec2 inlet=owner>=2 ? texelFetch(inletBed,t,0).rg : vec2(0);
  float target=waterTarget(ground.a,gridMetres(t),inlet.x);
#ifdef WATER_FLUX_AUDIT
  float clipped=0.;
#endif
  float hTarget=max(0.,target-bed);
  vec2 drift=reservoirVelocity(owner);
  vec3 incident=vec3(target,drift*hTarget);
  if(hasIncident!=0) {
    incident=textureLod(incidentStage,(vec2(w)+.5)/float(SIDE),0.).yzw;
  }
  // Shelf charts carry absolute stage. Convert to the potential-referenced
  // coordinate used at faces; the boundary still prescribes physical depth.
  if(hasIncident!=0 || (tidalBoundary!=0 && owner>0)) {
    vec3 boundary=vec3(incident.x + (here.bed-bed), incident.yz);
    if(w.x==0) west=openFace(here,vec2(-1,0),boundary);
    if(w.x==MASK) east=openFace(here,vec2(1,0),boundary);
    if(w.y==0) south=openFace(here,vec2(0,-1),boundary);
    if(w.y==MASK) north=openFace(here,vec2(0,1),boundary);
  }
  Fluid west2 = w.x <= 1 ? west : fluidAt(t - ivec2(2, 0)), east2 = w.x >= MASK - 1 ? east : fluidAt(t + ivec2(2, 0));
  Fluid south2 = w.y <= 1 ? south : fluidAt(t - ivec2(0, 2)), north2 = w.y >= MASK - 1 ? north : fluidAt(t + ivec2(0, 2));
  // Each face is met by the two cells' own sloping water, not their means:
  // a ripple five cells long then crosses the grid instead of dying in it.
  vec3 sx = slopeAt(west, here, east), sz = slopeAt(south, here, north);
  Fluid hereW = edge(here, sx, -1.), hereE = edge(here, sx, 1.), hereS = edge(here, sz, -1.), hereN = edge(here, sz, 1.);
  vec4 fw = face(edge(west, slopeAt(west2, west, here), 1.), hereW, true), fe = face(hereE, edge(east, slopeAt(here, east, east2), -1.), true),
       fs = face(edge(south, slopeAt(south2, south, here), 1.), hereS, false), fn = face(hereN, edge(north, slopeAt(here, north, north2), -1.), false);
  float k = dt / cell;
  float depth = max(0., old.r + k * (fw.x - fe.x + fs.x - fn.x));
  // Slow groundwater exchange below the local table in freshly exposed soil.
  if(hasIncident==0 && mod(ground.a,4.)>1.5) depth+=min(max(0.,target-bed-depth),dt*.035);
  // The last term is the pressure of the cell's own slope, which the faces
  // no longer cancel between them.
  vec2 q = old.gb + k * (vec2(fw.y - fw.w - fe.y - fe.w + fs.z - fn.z, fs.y - fs.w - fn.y - fn.w + fw.z - fe.z) -
                         .5 * GRAVITY * vec2(hereE.depth * hereE.depth - hereW.depth * hereW.depth, hereN.depth * hereN.depth - hereS.depth * hereS.depth));
  int rim = min(min(w.x, MASK - w.x), min(w.y, MASK - w.y));
  float sponge = 1. - smoothstep(0., 30., float(rim));
  float foam = 0.;
  if (depth <= DRY) {
    q = vec2(0);
  } else {
    // The grade of the reach, then swell raised by the far weather: a
    // travelling pressure field that only deep, open water answers to.
    vec2 push = GRAVITY * depth * (current + ground.gb);
    float open = smoothstep(.3, .95, depth / deepest);
    vec2 at = vec2((gridOrigin + w) & MASK);
    for (int i = 0; i < 2; ++i)
      push += GRAVITY * depth * open * swell[i].w * normalize(swell[i].xy) *
              cos(6.2831853 * dot(swell[i].xy, at) / float(SIDE) - swell[i].z);
    float breakerLoss=0.;
    if(hasIncident!=0) {
      breakerLoss=textureLod(incidentMotion,(vec2(w)+.5)/float(SIDE),0.).z;
      vec2 bedSlope=vec2(east.bed-west.bed,north.bed-south.bed)/(2.*cell);
      // Dissipated wave energy drives a bore up the local bed gradient.
      push+=GRAVITY*min(depth,breakerLoss)*bedSlope/max(.08,length(bedSlope));
    }
    q += dt * (push + windDrag);
    float speed = length(q) / depth;
    float drag=GRAVITY*manning*manning/(depth*pow(depth,1./3.));
    q /= 1.+dt*(drag+inlet.y)*speed;
    // A film a few centimetres deep creeps; it does not race up the sand.
    q *= smoothstep(DRY, .04, depth);
    speed = length(q) / depth;
    if (speed > speedLimit) {
      q *= speedLimit / speed;
#ifdef WATER_FLUX_AUDIT
      clipped=1.;
#endif
    }
    if (depth > WET_FILM) {
      vec2 vel = q / depth;
      // Air goes under where the flow runs supercritical over a shoal, where
      // it piles into a jump, and where it shears past rock.
      float froude2 = dot(vel, vel) / (GRAVITY * max(depth, .03)), scale = cell / .7;
      float convergence = (west.u - east.u + south.v - north.v) / (2. * cell) * scale;
      float shear = abs(north.u - south.u - east.v + west.v) / (2. * cell) * scale;
      float entrainment = clamp((froude2 - .45) * .95 + max(0., convergence - .35) * .58, 0., 3.);
      // At this scale a riffle whitens before the whole reach goes critical,
      // and the shear layer peeling off a pier froths for a long way down.
      entrainment = min(3., entrainment + max(0., froude2 - .12) * .35 + max(0., shear - .15) * 1.1);
      if (entrainment > 0.) {
        vec2 lattice = vec2((gridOrigin + w) & 4095);
        entrainment *= smoothstep(.30, .79, pockets(vec2(.19, .17) * lattice + vec2(.31, -.42) * seconds));
      }
      // Dissipated wave height entrains air at the breaker. Carry the film
      // with the resolved discharge as the bore runs up the beach.
      entrainment+=5.*(1.-exp(-2.*breakerLoss))*smoothstep(.03,.2,depth);
      float carried = textureLod(stateIn, (vec2(t) + .5 - vel * dt / cell) / float(SIDE), 0.).a;
      // Froth on open water gathers and thins far more slowly than in a
      // creek pool, so a wake trails for the length of the pier that shed it.
      float pace = dt * .28 / scale;
      foam = clamp(carried * (1. - pace * .36) + pace * entrainment * (1. - carried), 0., 1.) * (1. - sponge);
    }
  }
  // Each reservoir exchanges only through the rim. Landward and seaward
  // targets may differ, allowing the pressure head to drive the gate.
  float beforeSponge=depth;
  depth = mix(depth, max(0., incident.x-bed), sponge * min(1., 2.5 * dt));
  if(tidalBoundary!=0 && owner>0) {
    // Water removed by the reservoir carries its momentum. Incoming water
    // brings the prescribed shelf or inlet discharge. Damping the free
    // depth alone otherwise spins permanent jets along the rim.
    if(depth<beforeSponge) q*=depth/max(beforeSponge,DRY);
    q=mix(q,incident.yz,sponge*min(1.,2.5*dt));
  } else if(hasIncident!=0 && bed<0.) q=mix(q,incident.yz,sponge*min(1.,2.5*dt));
#ifdef WATER_FLUX_AUDIT
  // Only exterior face fluxes and the rim reservoir change total volume.
  float exterior=k*((w.x==0?fw.x:0.)-(w.x==MASK?fe.x:0.)+
                    (w.y==0?fs.x:0.)-(w.y==MASK?fn.x:0.));
  vec4 audit=imageLoad(waterBudget,t)+vec4(exterior,depth-beforeSponge,abs(exterior)+abs(depth-beforeSponge),clipped);
  imageStore(waterBudget,t,audit);
#endif
  imageStore(stateOut, t, vec4(depth, q, foam));
}
)GLSL";

// Initialize only the new ocean strips. Untouched cells retain disturbances,
// and voxel-owned cells retain their wet/dry history.
inline const std::string admitSource=std::string(R"GLSL(#version 460 core
layout(local_size_x=8,local_size_y=8) in;
layout(binding=1) uniform sampler2D physicalBed;
layout(binding=27) uniform sampler2D incidentStage;
layout(rgba32f,binding=0) uniform image2D state;
uniform ivec4 rect;
)GLSL")+waterGridGLSL+R"GLSL(
void main(){
  ivec2 id=ivec2(gl_GlobalInvocationID.xy);
  if(any(greaterThanEqual(id,rect.zw))) return;
  ivec2 w=rect.xy+id,t=(gridOrigin+w)&MASK;
  vec4 bed=texelFetch(physicalBed,t,0);
  if(mod(bed.a,16.)>1.5) return;
  vec4 wave=textureLod(incidentStage,(vec2(w)+.5)/float(SIDE),0.);
  if(bed.r >= (((int(bed.a)>>4)==0) ? 0. : wave.y)) return;
  float depth=max(0.,wave.y-max(bed.r,-deepest));
  vec2 q=wave.zw*min(1.,6.*depth/max(.001,length(wave.zw)));
  imageStore(state,t,vec4(depth,q,0));
}
)GLSL";
// Fills part of the window from `waterBed`, which the owner supplies: still
// water at the reference plane, already moving at the speed its grade holds.
// After a change of cell size the old grid is carried over where it reaches.
inline std::string waterSeedSource(const std::string &provider) {
  return std::string(R"GLSL(#version 460 core
layout(local_size_x = 8, local_size_y = 8) in;
layout(rgba32f, binding = 0) uniform restrict image2D bedOut;
layout(rgba32f, binding = 1) uniform restrict image2D stateOut;
layout(binding = 6) uniform sampler2D oldState;
layout(binding = 7) uniform sampler2D oldBed;
layout(binding = 8) uniform sampler2D oldAge;
layout(r16f, binding = 2) uniform writeonly image2D wetAgeOut;
layout(rg16f,binding=3) uniform writeonly image2D inletBedOut;
)GLSL") + waterGridGLSL + waterTideTargetGLSL +
         R"GLSL(
uniform ivec2 rectOrigin, rectSize, oldOrigin, oldAnchor;
uniform float manning, oldCell;
uniform vec2 current;
uniform int carry, bedOnly;
uniform vec4 changedSegment;uniform float changedRadius;
)GLSL" + provider +
         R"GLSL(
#ifndef PLANET_TIDAL_BED
float seedDryAge(vec2 metres,float bed) {return 19200.;}
vec2 seedInlet(vec2 metres,int owner) {return vec2(owner>=2 ? 1. : 0.,0.);}
float seedStage(vec2 metres, vec4 bed) {return waterTarget(bed.a,metres,1.);}
#endif
void main() {
  if (any(greaterThanEqual(ivec2(gl_GlobalInvocationID.xy), rectSize))) return;
  ivec2 lattice = gridOrigin + rectOrigin + ivec2(gl_GlobalInvocationID.xy), t = lattice & MASK;
  vec2 metres = (vec2(lattice - anchor) + .5) * cell;
  vec2 towardCut=vec2(0);
  if(bedOnly!=0){
    vec2 v=changedSegment.zw-changedSegment.xy,q=metres-changedSegment.xy;
    towardCut=v*clamp(dot(q,v)/max(1e-8,dot(v,v)),0.,1.)-q;
    if(length(towardCut)>changedRadius)return;
  }
  vec4 bed = waterBed(metres);
  imageStore(inletBedOut,t,vec4(seedInlet(metres,int(bed.a)>>4),0,0));
  if(bedOnly!=0){
    float drop=imageLoad(bedOut,t).r-bed.r;
    if(drop>.18){
      vec4 s=imageLoad(stateOut,t);
      // Small pressure release in already wet cells. A dry bank receives
      // water through the ordinary face flux, never from a scripted splash.
      if(s.r>WET_FILM){
        s.gb+=s.r*.09*min(drop,2.)*towardCut/max(1.,length(towardCut));
        imageStore(stateOut,t,s);
      }
    }
    imageStore(bedOut,t,bed);return;
  }
  float base = max(bed.r, -deepest), depth = max(0., seedStage(metres,bed) - base), foam = 0.;
  float age=depth>WET_FILM ? 0. : seedDryAge(metres,bed.r);
  vec2 grade = bed.gb + current, q = vec2(0);
  float fall = length(grade);
  if (fall > 0. && depth > .01) q = grade / fall * depth * min(2.5, pow(depth, 2. / 3.) * sqrt(fall) / manning);
  if(tidalBoundary!=0 && (int(bed.a)>>4)>0)
    q=(1.-inletFraction)*q+depth*reservoirVelocity(int(bed.a)>>4);
  if (carry == 1) {
    vec2 p = metres / oldCell + vec2(oldAnchor) - .5;
    ivec2 first = ivec2(floor(p)), inside = first - oldOrigin;
    vec2 f = p - vec2(first);
    if (all(greaterThanEqual(inside, ivec2(2))) && all(lessThan(inside, ivec2(SIDE - 3)))) {
      age = textureLod(oldAge,(p+.5)/float(SIDE),0.).r;
      float weight = 0., stage = 0., air = 0.;
      vec2 velocity = vec2(0);
      for (int k = 0; k < 4; ++k) {
        ivec2 o = ivec2(k & 1, k >> 1);
        vec4 s = texelFetch(oldState, (first + o) & MASK, 0);
        float share = (o.x == 1 ? f.x : 1. - f.x) * (o.y == 1 ? f.y : 1. - f.y);
        air += share * s.a;
        if (s.r > WET_FILM) {
          weight += share;
          stage += share * (max(texelFetch(oldBed, (first + o) & MASK, 0).r, -deepest) + s.r);
          velocity += share * s.gb / s.r;
        }
      }
      if (weight > 0.) {
        depth = max(0., stage / weight - base);
        q = depth * velocity / weight;
        foam = air;
      }
    }
  }
  imageStore(wetAgeOut,t,vec4(age));
  imageStore(bedOut, t, bed);
  imageStore(stateOut, t, vec4(depth, q, foam));
}
)GLSL";
}

// The planet's own bed: the terrain field the tiles are baked from, the
// Brackwater's stepped lakes and the rock of the Tide Gate where it stands
// in the water. Expects the terrain field ahead of it.
// Distance outside the nearest surveyed water strip, and its local elevation.
// The main channel is indexed by northing, the four side channels by easting.
inline constexpr char surveyedBankGLSL[] = R"GLSL(
// Cross the lower falls at z = -6144 m from the alpine lake into the lower reach.
float lowerReachWeight(float z) { return smoothstep(-6264., -6024., z); }
vec2 surveyedBank(sampler2D strips, vec2 p) {
  vec2 uv=(clamp((p+24576.)/49152.,0.,1.)*4096.+.5)/4097.;
  vec2 bank=vec2(1.e6,0.);
  for(int i=0;i<5;++i) {
    float side=i==0?p.x:p.y;
    vec4 row=textureLod(strips,vec2(i==0?uv.y:uv.x,(float(i)+.5)/8.),0.);
    float margin=max(row.x-side,side-row.y);
    if(row.w>.5 && margin<bank.x) bank=vec2(margin,row.z);
  }
  return bank;
}
)GLSL";
inline const std::string bankHeightGLSL = std::string(surveyedBankGLSL) + R"GLSL(
layout(binding=35) uniform sampler2D bankStrips;
float bankHeight(vec3 position,float altitude) {
  if(position.y>594000.) {
    vec2 p=position.xz*(600000./position.y);
    if(max(abs(p.x),abs(p.y))<24000.) {
      vec2 bank=surveyedBank(bankStrips,p);
      return bank.x<230.?altitude-bank.y:1.e5;
    }
  }
  return altitude;
}
)GLSL";

inline constexpr char watershedCourseGLSL[] = R"GLSL(
float wsRamp(float a, float b, float v) { float t = clamp((v - a) / (b - a), 0., 1.); return t * t * (3. - 2. * t); }
float wsReach(float z, float a, float b) { return clamp(z - a, 0., b - a); }
float wsBell(float t) { return exp(-t * t); }
float wsRiverX(float z) { return 1450. * sin(z * .00029 + .46) + 850. * sin(z * .00053 - .8) + .083 * z; }
float wsLevel(float z) {
  return .041 * wsReach(-z, 17520., 24576.) + .021 * wsReach(-z, 12240., 17520.) + .023 * wsReach(-z, 2256., 7440.) +
         .014 * wsReach(-z, -4704., -1824.) + 192. * (1. - wsRamp(-14784., -14760., z)) + 156. * (1. - wsRamp(-6144., -6120., z));
}
float wsWidth(float z) {
  return 110. + 24. * sin(z * .0013) + 16. * sin(z * .0022 + .9) + 105. * wsBell((z + 6144.) / 180.) + 70. * wsBell((z + 14784.) / 165.) +
         1210. * wsBell((z + 9830.) / 1540.) + 1740. * wsBell((z + 100.) / 1310.) +
         wsRamp(3300., 10500., z) * (2000. + 530. * sin(z * .00048) + 280. * sin(z * .0009));
}
)GLSL";

inline const std::string waterPlanetBedGLSL = voxelVolumesGLSL + oceanTideGLSL + R"GLSL(
#define PLANET_TIDAL_BED 1
float sculptField(vec3 p,float base) {
  for(int i=0;i<voxelCount;++i) {
    Sculpt s=brushLog[i];vec3 q=p-s.a.xyz;int kind=int(s.up.w);
    float d=brushDistance(p,s)-s.a.w;
    if(kind==3) {
      float y=dot(q,s.up.xyz),r=length(q-s.up.xyz*y);
      float w=clamp((s.a.w-r)/max(.001,s.east.w),0.,1.);
      if(abs(y)<=s.halfSize.y)base=mix(base,y,w*w*(3.-2.*w));
    } else {
      if(kind==2) {
        vec3 b=abs(vec3(dot(q,s.east.xyz),dot(q,s.up.xyz),dot(q,cross(s.up.xyz,s.east.xyz))))-s.halfSize.xyz;
        d=length(max(b,vec3(0)))+min(0.,max(b.x,max(b.y,b.z)));
      } else if(kind==4 || kind==5) {
        d=benchDistance(q,s);
      } else if(kind==6) {
        d=rampDistance(p,s);
      } else if(s.east.w>0. && abs(d)<s.east.w+2.) {
        d+=s.east.w*(.55*sin(.89*q.x+.52*q.y)*sin(.68*q.z-.33*q.y)+.3*cos(1.36*q.y+.47*q.z)+.15*sin(2.6*q.x-.92*q.z));
      }
      if(kind==0 || kind==4) {
        float blend=kind==4?.28:.65;
        float overlap=max(0.,blend-abs(base+d));
        base=max(base,-d)+overlap*overlap/(4.*blend);
      }else base=min(base,d);
    }
  }
  return base;
}
// First solid seen from the sky. A roof shields every cavity below it.
float skyBed(vec3 datum,vec3 up,float h) {
  float hi=h+.625,lo=h-.625;
  for(int i=0;i<voxelCount;++i) {
    Sculpt s=brushLog[i];float a=dot(s.a.xyz-datum,up),b=dot(s.b.xyz-datum,up);
    hi=max(hi,max(a,b)+s.b.w+.625);lo=min(lo,min(a,b)-s.b.w-.625);
  }
  float previous=hi;
  for(float y=hi;y>=lo-.5;) {
    float v=sculptField(datum+y*up,y-h);
    if(v<=0.) {
      float a=y,b=previous;
      for(int k=0;k<14;++k){float m=.5*(a+b);if(sculptField(datum+m*up,m-h)<=0.)a=m;else b=m;}
      return .5*(a+b);
    }
    previous=y;y-=clamp(.7*v,.15,4.);
  }
  return h;
}
uniform dvec3 frameAnchor, frameEast, frameNorth;
layout(binding = 5) uniform sampler2D gateBed;
uniform vec3 gateOrigin, gateAlong, gateAcross, gateRadial;
uniform float gateSpacing;
)GLSL" + watershedCourseGLSL + R"GLSL(
dvec3 waterDirection(vec2 metres) {
  dvec3 planar = (frameEast * double(metres.x) + frameNorth * double(metres.y)) / double(planetRadius);
  return frameAnchor * sqrt(max(0.lf, 1.lf - dot(planar, planar))) + planar;
}
uniform float tideRange;
uniform vec2 inletLoss;
vec2 seedInlet(vec2 metres,int owner) {
  if(owner<2) return vec2(0);
  int k=owner-2;
  vec3 dir=vec3(waterDirection(metres));
  float share=tideBasinWeight(dir,k);
  vec3 delta=(dir-basinFrame[k][0].xyz)*WORLD_RADIUS_M;
  float along=abs(dot(delta,basinFrame[k][1].xyz));
  // Spread the inlet entry/exit loss over the contraction. For the cubic
  // sill blend integral(4*w*(1-w),0,1) = 18/35, so its integrated head
  // loss is K*u*abs(u)/(2g) regardless of the raster cell size.
  float throat=1.-smoothstep(1920.,2400.,along);
  throat*=1.-smoothstep(.5*basinFrame[k][0].w,.9*basinFrame[k][0].w,length(delta));
  float drag=throat*inletLoss[k]*(35./18.)*4.*share*(1.-share)/(2.*basinFrame[k][1].w);
  return vec2(share,drag);
}
float seedStage(vec2 metres, vec4 bed) {
  return (int(bed.a)>>4)!=0 ? oceanLevel(vec3(waterDirection(metres))) : 0.;
}
float seedDryAge(vec2 metres,float bed) {
  vec3 dir=vec3(waterDirection(metres));
  return bed<tideRange+2. && oceanTidalColumn(dir) ? tideDryAge(dir, bed) : 19200.;
}
vec4 waterBed(vec2 metres) {
  dvec3 dir = waterDirection(metres);
  float h = ground(dir, cell).h, plane = 0., trust = 1.;
  vec3 d = vec3(dir);
  vec2 grade = vec2(0);
  if (d.y > .99) {
    vec2 at = planetRadius * d.xz / d.y;
    if (max(abs(at.x), abs(at.y)) < 15384. && at.y > -23200. && abs(at.x - wsRiverX(at.y)) < 1.6 * wsWidth(at.y) + 83.) {
      plane = wsLevel(at.y);
      // A reach falls down its own course. A cataract is the Brackwater
      // shader's to draw: the solver stands back from both lips.
      vec2 course = normalize(vec2(wsRiverX(at.y + 12.) - wsRiverX(at.y - 12.), 24.));
      vec3 downstream = vec3(course.x, 0., course.y);
      grade = min((wsLevel(at.y - 12.) - wsLevel(at.y + 12.)) / 24., .0006) *
              vec2(dot(downstream, vec3(frameEast)), dot(downstream, vec3(frameNorth)));
      for (int i = 0; i < 2; ++i) {
        float past = at.y - (i == 0 ? -14784. : -6144.);
        trust *= 1. - smoothstep(-260., -180., past) * (1. - smoothstep(70., 130., past));
      }
    }
  }
  if (dot(d, gateRadial) > .9998) {
    vec3 p = vec3(dir * double(planetRadius) - dvec3(gateOrigin));
    vec2 size = vec2(textureSize(gateBed, 0)), uv = (vec2(dot(p, gateAlong), dot(p, gateAcross)) / gateSpacing + .5 * size) / size;
    if (all(greaterThan(uv, vec2(0))) && all(lessThan(uv, vec2(1)))) {
      vec2 column = textureLod(gateBed, uv, 0.).rg;
      if (column.y > column.x && column.x < plane + .5) h = max(h, column.y);
    }
  }
  bool tidal=plane==0. && oceanTidalColumn(d);
  float waterline=tidal ? tideLevel(d) : plane;
  if(voxelCount>0) {
    vec3 datum=vec3((dir-frameAnchor)*double(planetRadius));
    if(voxelWaterColumn(datum,d)) {
      if(h<waterline)trust+=4.; // native carrier already covers this column
      float edited=skyBed(datum,d,h);
      if(abs(edited-h)>.035)trust+=8.; // changed bed, requires a movable free surface
      if(edited<h-.08 && edited<waterline)trust+=2.;
      h=edited;
    }
  }
  int owner=0;
  if(tidal && h<tideRange) {
    owner=1;
    for(int i=0;i<int(tideInfo.y);++i)
      if(tideBasinWeight(d,i)>0.) owner=2+i;
  }
  return vec4(h - plane, grade, trust+float(16*owner));
}
)GLSL";

// What the surface shaders read: the stage carried across the wet edge, the
// velocity and foam, then the slope and curvature of the stage.
inline const std::string waterPublishSource = std::string(
                                                  R"GLSL(#version 460 core
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0) uniform sampler2D stateIn;
layout(binding = 1) uniform sampler2D bedIn;
layout(rgba16f, binding = 0) uniform writeonly restrict image2D surfaceOut;
layout(rgba16f, binding = 1) uniform writeonly restrict image2D shapeOut;
layout(r16f,binding=2) uniform image2D wetAge;
uniform float ageClock,ageStep;
)GLSL") + waterGridGLSL + R"GLSL(
float stageAt(ivec2 t, out float wet) {
  float depth = texelFetch(stateIn, t & MASK, 0).r;
  wet = depth > WET_FILM ? 1. : 0.;
  return max(texelFetch(bedIn, t & MASK, 0).r, -deepest) + depth;
}
void main() {
  ivec2 t = ivec2(gl_GlobalInvocationID.xy);
  vec4 s = texelFetch(stateIn, t, 0);
  float here, ww, we, ws, wn, trust = texelFetch(bedIn, t, 0).a;
  float stage = stageAt(t, here), w = stageAt(t - ivec2(1, 0), ww), e = stageAt(t + ivec2(1, 0), we),
        so = stageAt(t - ivec2(0, 1), ws), n = stageAt(t + ivec2(0, 1), wn);
  float age=imageLoad(wetAge,t).r;
  // Quantize the clock difference to an FP16 ULP. Adding 1/60 directly
  // would leave dry cells stuck at 64 s forever.
  float quantum=exp2(floor(log2(max(age,.03125)))-10.);
  float elapsed=(floor(ageClock/quantum)-floor((ageClock-ageStep)/quantum))*quantum;
  imageStore(wetAge,t,vec4(here>0. ? 0. : min(19200.,age+elapsed)));
  if (here > 0.) {
    // A dry neighbour is rock or bank: the water meets it level.
    w = mix(stage, w, ww); e = mix(stage, e, we); so = mix(stage, so, ws); n = mix(stage, n, wn);
    vec2 slope = vec2(e - w, n - so) / (vec2(max(ww + we, 1.), max(ws + wn, 1.)) * cell);
    slope *= min(1., .6 / max(length(slope), 1e-4));
    imageStore(surfaceOut, t, vec4(stage, s.gb / s.r, s.a));
    imageStore(shapeOut, t, vec4(slope, clamp((w + e + so + n - 4. * stage) / (cell * cell), -2., 2.), mod(trust,2.) * clamp(s.r / .06, 0., 1.)));
  } else {
    // Sampling the top of a dry rock would pull the water up its face.
    float count = ww + we + ws + wn;
    imageStore(surfaceOut, t, vec4(count > 0. ? (ww * w + we * e + ws * so + wn * n) / count : 0., 0, 0, 0));
    imageStore(shapeOut, t, vec4(0));
  }
}
)GLSL";

// A ring of outward velocity for each contact, as in the creek: none at the
// centre, none at the rim, and no change of volume. It moves the top of the
// column only, so deep water answers like shallow.
inline const std::string waterImpulseSource = std::string(
                                                  R"GLSL(#version 460 core
layout(local_size_x = 16, local_size_y = 16) in;
layout(rgba32f, binding = 0) uniform restrict image2D state;
)GLSL") + waterGridGLSL + R"GLSL(
uniform vec4 impulses[16];
uniform vec2 discharge[16]; // horizontal N s divided by density and cell area
uniform ivec2 strikeOrigin;
uniform int strikeCount;
void main() {
  ivec2 w=strikeOrigin+ivec2(gl_GlobalInvocationID.xy);
  if(any(lessThan(w,ivec2(0))) || any(greaterThan(w,ivec2(MASK))))return;
  ivec2 t=(gridOrigin+w)&MASK;
  vec4 c=imageLoad(state,t);
  if(c.r<=DRY)return;
  // Each cell gathers every overlapping hit. A tent around the four nearest
  // wet-cell centres apportions the directional impulse without adding mass.
  for(int j=0;j<strikeCount;++j){
    vec4 hit=impulses[j];vec2 delta=vec2(w)+.5-hit.xy;
    float r=length(delta)/hit.z;
    if(r>=1.)continue;
    vec2 tent=max(vec2(0.),1.-abs(delta));
    c.gb+=discharge[j]*(tent.x*tent.y)+min(c.r,2.5)*hit.w*6.75*(1.-r)*(1.-r)*delta/hit.z;
    c.a=min(1.,c.a+.45*min(1.,abs(hit.w))*(1.-r)*(1.-r));
  }
  imageStore(state,t,c);
}
)GLSL";

// What a listener hears of the grid: 64 x 64 sites about the ear, summed by
// eights into four channels: rush left and right, riffles left and right.
inline const std::string waterListenSource = std::string(R"GLSL(#version 460 core
layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0) uniform sampler2D stateIn;
layout(binding = 2) uniform sampler2D surfaceIn;
layout(binding = 3) uniform sampler2D shapeIn;
layout(rgba32f, binding = 0) uniform writeonly restrict image2D heard;
)GLSL") + waterGridGLSL + R"GLSL(
uniform vec3 ear;       // window cells east and north, metres above the water
uniform vec2 rightAxis; // the listener's right on the grid
uniform float spacing, reach;
void main() {
  vec4 sum = vec4(0);
  for (int j = 0; j < 8; ++j)
    for (int i = 0; i < 8; ++i) {
      vec2 site = (vec2(gl_GlobalInvocationID.xy * 8u + uvec2(i, j)) - 31.5) * spacing, at = ear.xy + site;
      if (any(lessThan(at, vec2(2))) || any(greaterThan(at, vec2(SIDE - 2)))) continue;
      vec2 uv = (vec2(gridOrigin & MASK) + at) / float(SIDE);
      vec4 shape = textureLod(shapeIn, uv, 0.);
      if (shape.a < .5) continue;
      vec3 offset = vec3(site.x * cell, ear.z, site.y * cell);
      float d2 = dot(offset, offset);
      if (d2 >= reach * reach) continue;
      vec4 surface = textureLod(surfaceIn, uv, 0.);
      float patchArea = spacing * cell * spacing * cell * (1. - d2 / (reach * reach)) / (2.25 + d2);
      float speed2 = dot(surface.gb, surface.gb), froude2 = speed2 / (GRAVITY * max(textureLod(stateIn, uv, 0.).r, .03));
      // Deep water slides by in silence. Shoals, jumps, foam and the lap of
      // short waves are what carry.
      float rush = min(speed2, 5.) * smoothstep(.02, .35, froude2) + .5 * surface.a + 6. * dot(shape.rg, shape.rg);
      float riffles = .85 * clamp(froude2 - .27, 0., 2.) + 1.9 * surface.a;
      float pan = .79 * dot(site * cell, rightAxis) / sqrt(d2 + .25);
      sum += patchArea * vec4(rush * (1. - pan), rush * (1. + pan), riffles * (1. - pan), riffles * (1. + pan));
    }
  imageStore(heard, ivec2(gl_GlobalInvocationID.xy), sum);
}
)GLSL";

// Fragment library for every shader that draws water on the planet. It needs
// `grain` from the sea library ahead of it.
inline constexpr char waterWindowGLSL[] = R"GLSL(
uniform sampler2D waterSurface, waterShape;
layout(binding=29) uniform sampler2D waterWetAge;
uniform vec3 waterEast, waterNorth, waterEye;
uniform vec4 waterGrid;   // anchor cell modulo the side east and north, cell metres, one over the side
uniform vec4 waterWindow; // centre in metres east and north of the anchor, half extent, 1 while live
uniform vec4 waterClock;  // seconds, metres of water over the eye, still level
struct LiveWater { float weight; vec2 cells; float stage; vec2 velocity; float foam; vec2 slope; float curve; float dryAge; float coverage; };
// The solver's water under a point given relative to the eye. The weight
// falls to nothing across the outer fifth of the window and off the wet edge.
LiveWater liveWater(vec3 rel) {
  LiveWater w = LiveWater(0., vec2(0), 0., vec2(0), 0., vec2(0), 0., 19200., 0.);
  if (waterWindow.w < .5) return w;
  vec3 q = rel + waterEye;
  vec2 metres = vec2(dot(q, waterEast), dot(q, waterNorth)), out2 = abs(metres - waterWindow.xy) / waterWindow.z;
  float edge = max(out2.x, out2.y);
  if (edge >= .985) return w;
  w.cells = metres / waterGrid.z + waterGrid.xy;
  vec4 surface = textureLod(waterSurface, w.cells * waterGrid.w, 0.), shape = textureLod(waterShape, w.cells * waterGrid.w, 0.);
  w.coverage=1.-smoothstep(.80,.985,edge);
  w.dryAge=textureLod(waterWetAge,w.cells*waterGrid.w,0.).r;
  w.weight = w.coverage * smoothstep(.0, .8, shape.a);
  w.stage = surface.r; w.velocity = surface.gb; w.foam = surface.a;
  w.slope = shape.rg; w.curve = shape.b;
  return w;
}
)GLSL";

inline constexpr char shorelineStageGLSL[] = R"GLSL(
layout(binding=27) uniform sampler2D coastalStage;
uniform int hasShelf;
float waterlineOffset(vec3 rel) {
  if(waterWindow.w<.5) return 0.;
  LiveWater w=liveWater(rel);
  float stage=w.weight*w.stage;
  if(hasShelf!=0) {
    vec3 q=rel+waterEye;
    vec2 uv=(vec2(dot(q,waterEast),dot(q,waterNorth))-waterWindow.xy)/(2.*waterWindow.z);
    float inside=1.-smoothstep(.40,.49,max(abs(uv.x),abs(uv.y)));
    vec2 wave=textureLod(coastalStage,uv+.5,0.).rg;
    stage+=inside*(wave.x-w.weight*wave.y);
  }
  return stage;
}
)GLSL";
inline const std::string planetWaterGLSL = std::string(waterWindowGLSL) + R"GLSL(
// Capillary-gravity ripples. Each train makes a whole number of turns across
// the grid, so the pattern is continuous while the window rolls. Slope and
// Hessian come from the same trains: one bends the reflection, the other
// focuses sunlight on the bed.
const vec2 rippleTurns[6] = vec2[](vec2(-67., 88.), vec2(151., -64.), vec2(-213., -171.), vec2(389., 302.), vec2(-702., 455.), vec2(980., -890.));
const float rippleSteep[6] = float[](.020, .028, .040, .046, .044, .036);
float rippleVariance(float footprint, float strength) {
  float variance = 0.;
  for (int i = 0; i < 6; ++i) {
    float kn = 6.2831853 * length(rippleTurns[i]) * waterGrid.w / waterGrid.z, steep = strength * rippleSteep[i];
    variance += smoothstep(.10, .34, footprint * kn / 6.2831853) * .5 * steep * steep;
  }
  return variance;
}
void rippleShape(vec2 cells, float footprint, float strength, inout vec2 slope, inout vec3 curve) {
  for (int i = 0; i < 6; ++i) {
    vec2 k = 6.2831853 * rippleTurns[i] * waterGrid.w / waterGrid.z;
    float kn = length(k), seen = 1. - smoothstep(.10, .34, footprint * kn / 6.2831853);
    if (seen <= 0.) continue;
    float phase = 6.2831853 * dot(rippleTurns[i], cells) * waterGrid.w - sqrt(WORLD_GRAVITY * kn + 7.4e-5 * kn * kn * kn) * waterClock.x;
    float steep = strength * seen * rippleSteep[i];
    vec2 dir = k / kn;
    slope += dir * (steep * cos(phase));
    curve -= vec3(dir.x * dir.x, dir.x * dir.y, dir.y * dir.y) * (steep * kn * sin(phase));
  }
}
// The ripples as the current carries them: two copies half a cycle apart,
// each swept downstream and faded out before it has stretched.
#ifdef ORBITAL_THERMAL
float breachChurn(vec2 cells) {
  vec3 origin = scars[thermalCount-1].b.xyz + waterEye;
  vec2 offset = (cells-waterGrid.xy)*waterGrid.z - vec2(dot(origin,waterEast),dot(origin,waterNorth));
  return (1.-smoothstep(30.,135.,length(offset)))*exp(-scars[thermalCount-1].stats.y*.035);
}
// Aerated, boiling inflow where the river pours over the newest glass. It
// covers the join between the river carrier and the water in the cut.
float breachFoam(vec2 cells) {
  vec3 origin = scars[thermalCount-1].b.xyz + waterEye;
  vec2 offset = (cells-waterGrid.xy)*waterGrid.z - vec2(dot(origin,waterEast),dot(origin,waterNorth));
  float reach = scars[thermalCount-1].a.w;
  float torn = textureLod(grain, offset*.021 + vec2(.05,-.03)*waterClock.x, 0.).b;
  float tongues = smoothstep(.30,.70,textureLod(grain, offset*.047 - vec2(.02,.04)*waterClock.x, 0.).g);
  return .65*tongues*(1.-smoothstep(.5*reach,(1.6+1.4*torn)*reach,length(offset)))*exp(-scars[thermalCount-1].stats.y*.25);
}
#endif
void flowRipples(vec2 cells, vec2 velocity, float footprint, float strength, out vec2 slope, out vec3 curve) {
  const float cycle = 2.6;
  float ta = fract(waterClock.x / cycle), tb = fract(ta + .5), second = abs(2. * ta - 1.);
  vec2 drift = velocity * (cycle / waterGrid.z), sa = vec2(0), sb = vec2(0);
  vec3 ca = vec3(0), cb = vec3(0);
  // Gusts bend the crests, so no train combs the water in straight lines.
#ifdef ORBITAL_THERMAL
  if(thermalCount>0) {
    float churn=breachChurn(cells);
    vec2 m=(cells-waterGrid.xy)*waterGrid.z;
    vec2 driftTime=vec2(.32,-.17)*waterClock.x;
    vec2 eddy=textureLod(grain,(m+driftTime)*.027,2.).rg-.5;
    vec2 smaller=textureLod(grain,mat2(.84,.54,-.54,.84)*(m-driftTime+9.*eddy)*.073,2.).gb-.5;
    cells+=churn*(6.1*eddy+2.3*smaller)/waterGrid.z;
  }
#endif
  cells += 2.6 * (textureLod(grain, cells * (5. * waterGrid.w), 0.).rg - .5) + 1.1 * (textureLod(grain, cells * (23. * waterGrid.w), 0.).gb - .5);
  rippleShape(cells - drift * (ta - .5), footprint, strength, sa, ca);
  if (dot(drift, drift) > 1e-4) rippleShape(cells - drift * (tb - .5), footprint, strength, sb, cb);
  else { sb = sa; cb = ca; }
  slope = mix(sa, sb, second); curve = mix(ca, cb, second);
}
// Normal of the live surface. What is left of the far sea's swell rides on
// the solver's own stage, with the ripples on top.
vec3 liveNormal(LiveWater w, vec3 up, vec3 swellNormal, float keep, float footprint, float strength, out vec3 curve) {
  vec2 ripple;
  flowRipples(w.cells, w.velocity, footprint, strength, ripple, curve);
  // A wave the grid carries is a few cells long and has lost some of its
  // steepness to them; give that back.
  vec2 tilt = 1.6 * w.slope * (1. - smoothstep(.6, 3., footprint / waterGrid.z)) + ripple;
  vec3 n = normalize(mix(up, swellNormal, keep) - waterEast * tilt.x - waterNorth * tilt.y);
  return normalize(mix(swellNormal, n, w.weight));
}
// Sunlight gathered on the bed `depth` below the surface point `cells`, from
// the Hessian there. `sunFall` is the cosine of the refracted sun.
float liveFocus(LiveWater w, vec2 cells, float depth, float sunFall, float footprint, float strength) {
  float travel = min(depth, 9.) * (1. - 1. / 1.333) / sunFall;
  vec2 slope; vec3 curve;
  flowRipples(cells, w.velocity, footprint, strength, slope, curve);
  // Light that crossed a slope lands beside the point below it.
  flowRipples(cells - travel * slope / waterGrid.z, w.velocity, footprint, strength, slope, curve);
  curve.xz += .5 * w.curve;
  float determinant = (1. + travel * curve.x) * (1. + travel * curve.z) - travel * travel * curve.y * curve.y;
  float focus = clamp(1. / max(abs(determinant), .16), .42, 4.8);
#ifdef ORBITAL_THERMAL
  // Suspended fines diffuse the sharply focused caustics in the breach.
  if(thermalCount>0) focus=mix(focus,1.,.87*breachChurn(cells));
#endif
  return mix(1., focus, .95 * smoothstep(.04, .45, depth) * exp(-.085 * depth));
}
// Froth from the air the solver entrained. Lace drifts with the current and
// closes over as the air thickens.
float liveFroth(LiveWater w, vec2 metres, float footprint) {
#ifdef ORBITAL_THERMAL
  if (thermalCount > 0) w.foam = max(w.foam, breachFoam(w.cells));
#endif
  if (w.foam <= .004 || w.weight<=0.) return 0.;
  vec2 flow=w.velocity/max(.1,length(w.velocity));
  vec2 q=metres-.27*flow*waterClock.x;
  vec2 bend=localScan(grain,q*.057,false).rg-.5;
  vec2 shear=q-.56*flow*dot(q,flow)+3.4*bend;
  float body=localScan(grain,shear*.29,false).g;
  float strand=localScan(grain,shear*.81+bend+body*.39,false).r;
  float film=smoothstep(.28,.67,.62*body+.38*strand);
  float rope=1.-smoothstep(.018,.12,abs(strand+.24*body-.64));
  float lace=mix(.25*film+.62*rope*film,.29,smoothstep(.24,1.1,footprint));
  return lace*clamp(w.foam*1.35,0.,1.)*w.weight;
}
)GLSL";
} // namespace planet
