#pragma once
#include "planet_geography.hpp"

namespace planet::field {
// The same attenuation ladder lights the visible bottom and the water column.
// Band order is 620, 585, 530 and 470 nm. Input distance is metres.
#define OCEAN_OPTICS(Type, Name, Args, ...)                                    \
  inline Type Name Args { __VA_ARGS__ }                                        \
  inline constexpr char Name##GLSL[] = #Type " " #Name #Args "{" #__VA_ARGS__ "}";

OCEAN_OPTICS(float, waterFresnel, (float cosine, float eta),
             float c = clamp(cosine, 0.f, 1.f);
             float t2 = 1.f - eta * eta * (1.f - c * c);
             if (t2 <= 0.f) return 1.f;
             float t = sqrt(t2), rs = (eta * c - t) / (eta * c + t),
             rp = (c - eta * t) / (c + eta * t);
             return .5f * (rs * rs + rp * rp);)
OCEAN_OPTICS(vec4, transmission, (float metres, float chl, float sediment),
  vec4 k = vec4(.42f,.20f,.075f,.032f) + vec4(.020f,.012f,.018f,.045f)*chl +
           vec4(.05f,.07f,.10f,.16f)*sediment;
  return vec4(exp(-metres*k.x), exp(-metres*k.y), exp(-metres*k.z), exp(-metres*k.w));
)
OCEAN_OPTICS(vec3, bandRGB, (vec4 t),
  return vec3(.75f*t.x+.25f*t.y, .13f*t.y+.87f*t.z, .018f*t.z+.982f*t.w);
)
OCEAN_OPTICS(vec3, underwaterLight, (vec3 incident, float depth, vec4 column),
  return incident * bandRGB(transmission(max(0.0f,depth), column.x, column.y));
)
// Clear reef water has a longer horizontal visibility path than turbid shelf
// water. Keep the same absorption-band ordering for illumination and sight.
OCEAN_OPTICS(vec4, reefThrough, (float metres,float depth,vec4 column),
  float path=max(0.f,metres)*(.24f+.33f*(1.f-exp(-max(0.f,depth)/32.f)));
  return transmission(path,column.x,column.y);
)
OCEAN_OPTICS(vec4, waterInscatter, (float depth),
  float z=max(0.f,depth);
  return vec4(.004f*exp(-z/9.f),.043f*exp(-z/13.f),
              .255f*exp(-z/21.f),.28f*exp(-z/64.f));
)
// The surveyed shelf lip meets twilight water before the rest of this coast.
OCEAN_OPTICS(float, canyonShelf, (vec3 radial),
  vec3 offset=(radial-vec3(.084104404f,.204855037f,-.975172222f))*600000.f;
  return clamp((16384.f-dot(offset,offset))/12288.f,0.f,1.f);
)
// Light scattered out of a refracted beam in a chlorophyll-bearing column.
OCEAN_OPTICS(vec4, twilightScatter, (float depth, float chl),
  float z=max(0.f,depth), bloom=clamp(.58f+chl,0.f,1.35f);
  return vec4(.005f*exp(-z/10.f),.020f*exp(-z/12.f),
              .128f*bloom*exp(-z/20.f),.142f*exp(-z/68.f));
)
OCEAN_OPTICS(float, reefFocusReach, (float depth,float footprint),
  return exp(-max(0.f,depth)*.034f)*(1.f-clamp((depth-25.f)/16.f,0.f,1.f))
       *(1.f-clamp((footprint-.05f)/.55f,0.f,1.f));
)
OCEAN_OPTICS(float, shaftGain, (float fold,float opening,float depth),
  float gain=clamp(.24f+2.85f*opening/max(.48f,abs(fold)),.18f,5.5f);
  return mix(1.f,gain,exp(-max(0.f,depth)/45.f));
)
// Wind-driven surface current and the shorter depth scale of Stokes drift.
OCEAN_OPTICS(vec3, oceanCurrent, (vec3 wind, float depth, float stokes),
             float z = max(0.f, depth);
             return wind *
                    (.014f * exp(-z / 50.f) + .006f * stokes * exp(-z / 4.f));)
OCEAN_OPTICS(vec4, waterColumn, (vec3 radial, float depth, float plume, float storm),
  float shelf = exp(-max(0.0f,depth)/30.0f);
  float edge = exp(-abs(depth-140.0f)/75.0f);
  float chl = 0.055f + 0.10f*abs(radial.z) + 0.42f*edge + 0.5f*plume*shelf;
  float sed = (0.012f + 0.22f*plume + 0.65f*storm*storm)*shelf;
  return vec4(chl, sed, 0.0f, 28.0f-27.0f*abs(radial.z));
)
// Fixed-frequency dispersion on a shelf. k0 is the deep-water wavenumber.
OCEAN_OPTICS(float, shelfK, (float k0, float depth),
  float d=max(.12f,depth), k=max(k0,sqrt(k0/d));
  for(int i=0;i<4;++i){
    float t=tanh(k*d);
    k-=(k*t-k0)/(t+k*d*(1.f-t*t));
  }
  return k;
)
OCEAN_OPTICS(float, coastBlend, (float d),
  float x=clamp((25.f-d)/7.f,0.f,1.f);
  return x*x*(3.f-2.f*x);
)
OCEAN_OPTICS(float, breakerElevation, (float eta,float depth),
  float a=max(0.f,.39f*depth);
  return mix(eta,clamp(eta,-a,a),coastBlend(depth));
)
OCEAN_OPTICS(float, shelfPhaseShift, (float k0,float depth,float grade),
  // Integrate excess slowness back to the 25 m contour on the local slope.
  // Midpoint quadrature keeps phase continuous at the offshore boundary.
  float integral=0.f;
  for(int j=0;j<4;++j) {
    float d=mix(depth,25.f,(float(j)+.5f)*.25f);
    integral+=coastBlend(d)*(shelfK(k0,d)/k0-1.f);
  }
  return min(150.f,.25f*max(0.f,25.f-depth)*integral/max(.065f,grade));
)
// Tangential wavenumber is conserved at a locally straight contour. The
// normal component becomes sign(c)*k0*sqrt(ratio^2-1+c^2). Rationalize
// its difference from k0*c so the offshore limit stays well conditioned.
OCEAN_OPTICS(float, coastalRayPhase, (float c,float ratio,float normalShift),
  float bent=sqrt(max(0.f,ratio*ratio-1.f+c*c));
  float signWeight=clamp(c/.12f,-1.f,1.f);
  return normalShift*signWeight*(ratio+1.f)/max(.12f,bent+abs(c));
)
OCEAN_OPTICS(float, gridAdmission, (float k,float depth,float cell),
  float x=clamp((.80f-k*depth)/.16f,0.f,1.f);
  float y=clamp((6.2831853f/(k*cell)-8.f)/2.f,0.f,1.f);
  return x*x*(3.f-2.f*x)*y*y*(3.f-2.f*y);
)
// Depth integral of the finite-depth horizontal orbital profile, divided by
// the surface velocity. Only the upper computational column drives the grid.
OCEAN_OPTICS(float, transportDepth, (float k,float depth),
  float d=max(0.f,depth), kd=k*d, kc=k*min(d,9.f);
  // Equivalent to [sinh(kd)-sinh(kd-kc)]/[k cosh(kd)], stable offshore.
  float down=exp(-kc), bed=exp(-2.f*kd);
  return (1.f-down)*(1.f+exp(kc-2.f*kd))/(k*(1.f+bed));
)
OCEAN_OPTICS(float, composeStage, (float analytic,float admitted,float grid,float weight),
  return analytic+weight*(grid-admitted);
)
OCEAN_OPTICS(float, orbitalAtBed, (float wavenumber, float depth),
  return exp(-wavenumber*max(0.f,depth));
)
OCEAN_OPTICS(float, canopyTop, (float y,float depth,float surface),
  return min(y,depth+surface-.12f);
)
#undef OCEAN_OPTICS
inline const std::string coastShader = std::string(shelfKGLSL)+coastBlendGLSL+
    breakerElevationGLSL+shelfPhaseShiftGLSL+gridAdmissionGLSL+transportDepthGLSL+composeStageGLSL+orbitalAtBedGLSL;
inline const std::string opticalShader = std::string(waterFresnelGLSL) +
                                         transmissionGLSL + bandRGBGLSL +
                                         underwaterLightGLSL + reefThroughGLSL +
                                         waterInscatterGLSL + canyonShelfGLSL + twilightScatterGLSL + reefFocusReachGLSL + shaftGainGLSL;

// A moving water lens has narrow folds separating broad pools of light.
// Project along the refracted sun onto a stable world plane. Each lens has
// its own hashed centre, with a second warped net crossing the first.
inline constexpr char reefLensGLSL[] = R"GLSL(
#ifndef OCEAN_WAVE_UNIFORMS
#define OCEAN_WAVE_UNIFORMS
uniform vec4 waveVector[12],waveForm[12];
#endif
vec2 lensHash(ivec2 c) {
  uint h=uint(c.x)*0x8da6b343u ^ uint(c.y)*0xd8163841u;
  h^=h>>16u; h*=0x7feb352du; h^=h>>15u; h*=0x846ca68bu; h^=h>>16u;
  return vec2(h&65535u,h>>16u)/65535.;
}
float lensFold(vec2 p,ivec2 origin,float time,float width) {
  ivec2 cell=origin+ivec2(floor(p)); vec2 f=fract(p);
  float nearest=8.,next=8.;
  for(int y=-1;y<=1;++y) for(int x=-1;x<=1;++x) {
    ivec2 offset=ivec2(x,y);
    vec2 seed=lensHash(cell+offset);
    vec2 delta=vec2(offset)+.18+.64*seed+.14*sin(seed*39.+time+vec2(0.,1.57))-f;
    float d=dot(delta,delta);
    next=min(next,max(d,nearest)); nearest=min(nearest,d);
  }
  float gap=max(0.,sqrt(next)-sqrt(nearest));
  // Pair a crisp refracted caustic filament with a softer optical dispersion halo
  // so ridges curve organically instead of reading as sharp polygonal cell walls.
  float core=exp(-gap/width);
  float halo=exp(-gap/(width*3.4));
  return .68*core+.32*halo;
}
float reefLens(vec3 origin,vec3 local,vec3 up,vec3 light,float depth,float time,float footprint) {
  float reach=reefFocusReach(depth,footprint);
  if(reach<.002) return 1.;
  vec3 surface=local+light*(depth/max(.28,dot(light,up)));
  vec3 bend=vec3(0);
  for(int i=1;i<12;i+=3){
    vec3 k=waveVector[i].xyz;
    bend+=waveForm[i].x*k*cos(dot(k,surface)+waveVector[i].w);
  }
  surface+=(bend-up*dot(bend,up))*min(depth*.18,2.2);
  vec3 a=abs(up);
  vec2 anchor=a.x>a.y && a.x>a.z?origin.yz:a.y>a.z?origin.xz:origin.xy;
  vec2 p=a.x>a.y && a.x>a.z?surface.yz:a.y>a.z?surface.xz:surface.xy;
  // Material origins are multiples of 1024 m. Both lattice transforms
  // map an origin to whole cells, keeping sub-centimetre folds local.
  anchor*=51./64.;
  p*=51./64.;
  const mat2 crossingBasis=mat2(1.25,.875,-.875,1.25);
  // Integral angular cycles per origin step keep multi-octave domain warp continuous.
  const float angularUnit=6.28318530718/816.;
  vec2 phaseA=angularUnit*(mat2(67.,47.,-47.,67.)*p);
  vec2 phaseB=angularUnit*(mat2(131.,-89.,89.,131.)*p);
  vec2 warp=.68*sin(phaseA+.14*time)+.38*cos(phaseB-.19*time)+.32*sin(p.yx*(173.*angularUnit)+.21*time);
  p+=warp;
  float width=.044+min(.075,footprint*.36);
  float net=lensFold(p,ivec2(anchor),time*.65,width);
  vec2 p2=crossingBasis*p+.26*sin(phaseB*1.5+.23*time)+37.6;
  float crossing=lensFold(p2,ivec2(crossingBasis*anchor),time*.49,width*1.12);
  float focus=.48+3.15*net+1.75*crossing+1.35*net*crossing;
  return mix(1.,focus,reach);
}
)GLSL";
// Camera response to local broadband emitters. A short-range white balance
// partially restores the red channel. All three bands still decay to black.
inline constexpr char rovOpticsGLSL[] = R"GLSL(
vec3 rovReturn(float metres,vec4 medium) {
  vec3 direct=bandRGB(transmission(metres,medium.x,medium.y));
  return mix(direct,exp(-metres*vec3(.065,.048,.045)),.78);
}
)GLSL";
inline constexpr char abyssMaterialGLSL[] = R"GLSL(
// Value noise in the material frame. Rotate octaves and distort the strata
// before cutting veins, so neither the sediment nor the sulfide has a tile.
float mineralHash(ivec3 i){
  uvec3 v=uvec3(i)*uvec3(73856093,19349663,83492791);
  uint h=v.x^v.y^v.z; h^=h>>16; h*=2246822519u; h^=h>>13;
  return float(h>>8)*(1./16777216.);
}
float mineralNoise(vec3 p,ivec3 origin){
  ivec3 c=origin+ivec3(floor(p)); vec3 f=fract(p); f=f*f*(3.-2.*f);
  const ivec3 u=ivec3(1,0,0);
  return mix(mix(mix(mineralHash(c),mineralHash(c+u),f.x),
                 mix(mineralHash(c+u.yxy),mineralHash(c+u+u.yxy),f.x),f.y),
             mix(mix(mineralHash(c+u.yyx),mineralHash(c+u+u.yyx),f.x),
                 mix(mineralHash(c+ivec3(0,1,1)),mineralHash(c+1),f.x),f.y),f.z);
}
float mineralNoise(vec3 p){ return mineralNoise(p,ivec3(0)); }
vec3 mineralNormal(vec3 n,vec3 pos,float height){
  vec3 a=cross(dFdy(pos),n),b=cross(n,dFdx(pos));
  float det=dot(dFdx(pos),a);
  return normalize(n-sign(det)*(a*dFdx(height)+b*dFdy(height))/max(abs(det),1e-10));
}
)GLSL";
inline constexpr char columnSampler[] = R"GLSL(
layout(binding=19) uniform sampler2D oceanColumnMap;
vec4 columnAt(vec3 n) {
  return textureLod(oceanColumnMap, vec2(atan(n.y,n.x)*.159154943,asin(clamp(n.z,-1.,1.))*.318309886)+.5, 0.);
}
)GLSL";
}
