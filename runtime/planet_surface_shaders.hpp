#pragma once
#include "planet_seasons.hpp"
#include "planet_gbuffer.hpp"
#include "orbital_mining_thermal.hpp"
#include "planet_shore_tracks.hpp"
#include "planet_marine_light.hpp"
#include "planet_ecosystem.hpp"
#include "planet_ibl.hpp"
#include "planet_shadows.hpp"
#include "planet_canopy_shaders.hpp"
#include "planet_tile_cache.hpp"
#include "planet_water_shaders.hpp"
#include "planet_ocean_optics.hpp"
#include "stochastic_material.hpp"
#include "planet_weathering.hpp"
#include "planet_lunar_lighting.hpp"
#include "planet_night_sky.hpp"
#include <string>

namespace planet {
// The atmosphere resolve paints the geodesic field once over the final visible
// surface, including water. Anchor flow arrows in 3D so they span face edges.
inline constexpr char faunaOverlayGLSL[] = R"GLSL(
uniform float migrationPhase;
vec3 faunaSeed(vec3 cell) {
  vec3 h=fract(cell*vec3(.1031,.1030,.0973));
  h+=dot(h,h.yxz+33.33);
  return fract((h.xxy+h.yxx)*h.zyx);
}
float faunaArrows(vec3 n,int source) {
  // A jittered 3D point process on a thin spherical shell. Each anchor has
  // its own phase, size and spacing. No latitude grid or shared face origin.
  const float scale=24.;
  vec3 p=n*scale, cell=floor(p);
  float mark=0.;
  float pixel=length(fwidth(p));
  float size=clamp(pixel*28.,.035,1.);
  float aa=clamp(pixel*.45/size,.012,.085);
  for(int z=-1;z<=1;++z) for(int y=-1;y<=1;++y) for(int x=-1;x<=1;++x) {
    vec3 base=cell+vec3(x,y,z), rnd=faunaSeed(base);
    vec3 point=base+.05+.90*rnd;
    if(abs(length(point)-scale)>.43) continue;
    vec3 anchor=normalize(point);
    vec3 d=(p-anchor*scale)/size;
    if(dot(d,d)>.29) continue;
    // A glyph has one bearing even where adjacent herds diverge.
    SeasonPair sampleAtAnchor=sampleFieldGrid(anchor,source);
    vec3 velocity=source==2?sampleAtAnchor.climate.yzw:sampleAtAnchor.flora.xyz;
    vec3 along=velocity-anchor*dot(anchor,velocity);
    along/=max(.0001,length(along));
    vec3 across=cross(anchor,along);
    float u=dot(d,along)-.11*sin(migrationPhase+6.28*rnd.x);
    float v=abs(dot(d,across)), span=.24+.12*rnd.z;
    float stem=max(abs(u)-span,v-.027);
    float head=max(abs(v-.64*(span-u))-.045,max(u-span,span-.20-u));
    mark=max(mark,(1.-smoothstep(-aa,aa,min(stem,head)))*smoothstep(.075,.75,length(velocity)));
  }
  return mark;
}
vec3 faunaInk(vec3 n,SeasonPair life,float land,bool trophic) {
  vec4 d=life.climate;
  vec3 sea=vec3(.010,.040,.087), ground=vec3(.066,.060,.069);
  vec3 ink=mix(sea,ground,land);
  float herbs=1.-exp(-.070*d.r), hunters=1.-exp(-.61*d.g);
  float shoal=1.-exp(-.045*d.b), kills=1.-exp(-2.8*life.flora.w);
  if(trophic) {
    float carcass=1.-exp(-.18*d.a);
    // Mineralization outlasts the fresh red kill pulse. Kite assembly
    // amplifies the amber halo of an actively scavenged carcass.
    vec4 guild=sampleFieldGrid(n,2).climate;
    float enriched=1.-exp(-19.*guild.x);
    vec3 soil=mix(ground,vec3(.02,.61,.27),enriched);
    soil=mix(soil,vec3(.97,.49,.093),carcass*.85);
    soil=mix(soil,vec3(.94,.040,.15),kills);
    // The field is smoothed across the shore. A separate, deeper marine ramp
    // keeps the coastline crisp where a kill or bloom straddles it.
    vec3 water=mix(sea,vec3(.015,.36,.42),enriched*.85);
    water=mix(water,vec3(.74,.30,.17),carcass*.62);
    water=mix(water,vec3(.80,.035,.30),kills*.80);
    ink=mix(water,soil,land);
    return mix(ink,vec3(.97,.93,.67),.85*faunaArrows(n,2)*smoothstep(.015,.39,length(guild.yzw)));
  }
  ink=mix(ink,vec3(.009,.82,.83),shoal*(1.-land));
  ink=mix(ink,vec3(1.10,.56,.068),herbs*land);
  ink=mix(ink,vec3(.80,.045,.29),hunters*(.4+.6*land));
  bool ocean=land==0.;
  float population=ocean?shoal:max(herbs,hunters);
  return mix(ink,ocean?vec3(.51,1.4,1.55):vec3(.93,1.,.84),faunaArrows(n,ocean?4:1)*smoothstep(.08,.48,population)*.84);
}
)GLSL";
inline constexpr char gateShadowGLSL[] = R"GLSL(
uniform sampler2D gateBed;
uniform vec3 gateOrigin,gateAlong,gateAcross;
uniform float gateRadius,gateSpacing;
vec2 gateColumn(vec2 p) {
  vec2 dim=textureSize(gateBed,0);
  return textureLod(gateBed,(p/gateSpacing+.5*dim)/dim,0.).rg;
}
float insideGate(vec3 p) {
  vec2 column=gateColumn(p.xz);
  return min(p.y-column.x,column.y-p.y);
}
float traceGate(vec2 local,float h,vec3 ray,float bias,out float firstHit) {
  firstHit=-1.;
  if(h>1200. || any(greaterThan(abs(local),vec2(8600.))))return 1.;
  vec2 uvDir=vec2(dot(ray,gateAlong),dot(ray,gateAcross));
  float rise=dot(ray,cross(gateAlong,gateAcross));
  if(rise<=.001)return 1.;
  vec2 halfSpan=.5*(vec2(textureSize(gateBed,0))-1.)*gateSpacing;
  vec2 inv=1./mix(min(vec2(-1e-7),uvDir),max(vec2(1e-7),uvDir),greaterThanEqual(uvDir,vec2(0)));
  vec2 ta=(-halfSpan-local)*inv,tb=(halfSpan-local)*inv;
  vec2 enter=min(ta,tb),exitAt=max(ta,tb);
  float begin=max(bias,max(enter.x,enter.y));
  float end=min(min(exitAt.x,exitAt.y),min(7600.,(1200.-h)/rise));
  if(end<=begin)return 1.;
  float stride=clamp((end-begin)/38.,10.,70.),shade=1.;
  vec3 origin=vec3(local.x,h,local.y),dir=vec3(uvDir.x,rise,uvDir.y);
  for(int i=0;i<64;++i){
    float t=begin+stride*(float(i)+.12);
    if(t>end)break;
    float inside=insideGate(origin+t*dir);
    shade=min(shade,mix(1.,.25,smoothstep(-3.,4.+t*.004,inside)));
    if(firstHit<0. && inside>0.)firstHit=t;
    if(shade<.251)break;
  }
  return shade;
}
float gateShade(vec2 local,float h,vec3 ray,float bias) {
  float unused;
  return traceGate(local,h,ray,bias,unused);
}
)GLSL";

// Albedo, roughness and relief of the dike. Callers light the result.
inline constexpr char gateMaterialGLSL[] = R"GLSL(
uniform sampler2D gateRelief;
uniform vec3 gateRadial;
// Weathered ash bed exposed at the same elevation on the arch and valley walls.
float chalkBed(vec3 p,float erosion) {
  float fold=(p.x+300.+.24*p.z)/690.;
  float height=p.y-344.-74.*exp(-fold*fold)-.012*p.x+.006*p.z-8.*sin(.0017*p.x+.0011*p.z);
  float aa=max(1.,fwidth(height));
  return (1.-smoothstep(7.,12.+aa,abs(height+6.*(erosion-.5))))*
         smoothstep(.15,.62,erosion+.21);
}
// Cooling columns meet on a jittered triangular lattice. Nearest competing
// centres give the joint width and the facing plane on both sides of a seam.
void monsoonDike(vec3 p,vec3 up,vec3 face,inout vec3 n,inout vec3 albedo,inout float rough) {
  float rise=dot(face,up);
  // The eroded face cuts the colonnade obliquely. Its joints persist down
  // the dip, while the exposed ends on the ledges retain compact prisms.
  vec2 strike=vec2(p.x+.13*p.z,.19*p.z-.07*p.x)+vec2(.021,.006)*p.y;
  vec2 q=strike/23.;
  float rind=localScan(outcropStone,p.xz*.0062+p.y*.0008,false).g;
  q+=vec2(.54,-.37)*(rind-.5);
  float best=16.,second=16.;
  vec2 first=vec2(0),other=vec2(0);
  int row=int(floor(q.y/.8660254));
  for(int j=-1;j<=1;++j) {
    int y=row+j;
    float offset=.5*float(y&1);
    int col=int(floor(q.x-offset));
    for(int i=-1;i<=1;++i) {
      ivec2 id=ivec2(col+i,y);
      uint h=stampHash(uvec2(id));
      vec2 jitter=vec2(h & 1023u,(h>>10)&1023u)/1023.-.5;
      vec2 delta=vec2(float(id.x)+offset,.8660254*float(y))+.35*jitter-q;
      float d=dot(delta,delta);
      if(d<best) { second=best; other=first; best=d; first=delta; }
      else if(d<second) { second=d; other=delta; }
    }
  }
  vec2 separation=other-first;
  float gap=(second-best)/max(.01,2.*length(separation));
  float aa=max(fwidth(q.x),fwidth(q.y));
  float joint=(1.-smoothstep(.014,.070+aa,gap))*(1.-smoothstep(.20,.65,aa));
  vec3 facet=normalize(gateAlong*separation.x+gateAcross*separation.y);
  float fluting=(1.-smoothstep(.04,.29,gap))*(1.-smoothstep(.18,.60,aa))*(1.-abs(rise));
  n=normalize(n+.84*fluting*(facet-n*dot(facet,n)));
  // Keep jagged fluted basalt spires crisp dark charcoal-slate with deep vertical fissures.
  albedo*=vec3(.44,.48,.52)*(1.-.68*joint);
  float chalk=chalkBed(p,rind)*(1.-.68*joint);
  albedo=mix(albedo,vec3(.86,.87,.80)*(.78+.38*rind),chalk*.95);
  // Clinging vivid emerald moss carpets draping the arch bridge saddle (especially
  // the central/right span) and lush lower buttress aprons while keeping dark
  // fluted charcoal basalt cleanly visible beneath the chalk band and on upper spires.
  float foldY=344.+74.*exp(-pow((p.x+300.+.24*p.z)/690.,2.));
  float belowChalk=1.-smoothstep(foldY-52.,foldY-8.,p.y);
  float archBridge=exp(-pow((p.x+110.)/410.,2.))*smoothstep(160.,245.,p.y)*(1.-smoothstep(355.,415.,p.y));
  float lowerApron=belowChalk*smoothstep(22.,92.,p.y)*(1.-smoothstep(185.,255.,p.y))*
                   smoothstep(-.04,.34,rise+.58*(rind-.32));
  float ledgeCaps=smoothstep(.48,.82,rise+.26*(rind-.46))*belowChalk;
  float cap=clamp(max(ledgeCaps,max(archBridge*smoothstep(-.12,.30,rise+.64*(rind-.26)),lowerApron)),0.,1.)*
            (1.-.84*chalk)*(1.-.32*joint);
  vec3 archMoss=mix(vec3(.072,.225,.030),vec3(.32,.50,.052),smoothstep(.16,.80,rind+.20*rise));
  albedo=mix(albedo,archMoss*(.84+.52*rind),cap*.96);
  rough=mix(rough,.92,cap);
}
void dikeSurface(vec3 p,inout vec3 n,out vec3 albedo,out float roughness) {
  vec3 weights=abs(vec3(dot(n,gateAlong),dot(n,gateRadial),dot(n,gateAcross)));
  weights=pow(weights,vec3(4));weights/=dot(weights,vec3(1));
  vec2 uv=vec2(p.x*.013+p.z*.007,p.y*.011-p.x*.0014);
  float broad=localScan(outcropStone,uv*.14,false).r;
  float patina=localScan(outcropStone,uv*.052+vec2(.13,.69),false).g;
  float grain=dot(weights,vec3(localScan(outcropStone,p.zy*.041,false).g,localScan(outcropStone,p.xz*.051,false).g,
                                localScan(outcropStone,p.xy*.035,false).g));
  // The joint planes meet the water along their strike. Apply the scanned
  // normals in each projection's own world-space tangent frame.
  vec2 a=localScan(gateRelief,p.zy*.024+vec2(.27,.51)*broad,true).xy*2.-1.;
  vec2 b=localScan(gateRelief,p.xz*.026+vec2(.71,.29)*broad,true).xy*2.-1.;
  vec2 c=localScan(gateRelief,p.xy*.021+vec2(.13,.62)*broad,true).xy*2.-1.;
  vec3 relief=(a.x*gateAcross+a.y*gateRadial)*weights.x+
              (b.x*gateAlong+b.y*gateAcross)*weights.y+
              (c.x*gateAlong+c.y*gateRadial)*weights.z;
  vec2 fa=localScan(gateRelief,p.zy*.19,true).xy*2.-1.,fb=localScan(gateRelief,p.xz*.21,true).xy*2.-1.,
       fc=localScan(gateRelief,p.xy*.17,true).xy*2.-1.;
  relief+=.55*((fa.x*gateAcross+fa.y*gateRadial)*weights.x+(fb.x*gateAlong+fb.y*gateAcross)*weights.y+
               (fc.x*gateAlong+fc.y*gateRadial)*weights.z);
  n=normalize(n+.62*(relief-n*dot(relief,n)));
  float joint=p.x*.044+p.y*.0085+3.*broad+1.4*sin(p.y*.012);
  float vein=(1.-smoothstep(.026,.13,abs(fract(joint)-.5)))*(1.-smoothstep(.05,.8,fwidth(joint)));
  // Black flows part along interbeds that have weathered to dull ironstone.
  // Each thickens, thins and pinches out along the strike like a mineral
  // vein. Verdigris weeps from the joints toward the tide line.
  float bed=fract(p.y*.0105+.35*broad+.08*sin(p.x*.004)+.06*(patina-.5)+.03*(grain-.5));
  float girth=.022+.060*smoothstep(.30,.75,patina);
  float seam=(1.-smoothstep(girth,girth+.03,abs(bed-.72)))*smoothstep(.16,.44,.55*broad+.45*grain);
  vec3 rock=mix(vec3(.040,.046,.054),vec3(.150,.132,.110),smoothstep(.25,.78,.44*grain+.56*broad));
  rock=mix(rock,mix(vec3(.176,.086,.062),vec3(.240,.100,.060),grain),.74*seam);
  rock=mix(rock,vec3(.086,.060,.066),.52*smoothstep(.45,.67,patina+.12*grain));
  rock=mix(rock,vec3(.078,.180,.150),.42*vein*smoothstep(160.,20.,p.y));
  rock*=.66+.41*grain+.25*broad-.14*vein;
  // Dry basalt is matt. Only the band the swell and the tide reach stays
  // dark and glazed, and its upper edge is as ragged as the rock.
  float splash=1.-smoothstep(3.,14.,p.y+7.*(broad-.5)+5.*(grain-.5));
  albedo=mix(rock,rock*vec3(.46,.62,.64),splash);
  roughness=mix(mix(.64,.84,smoothstep(.2,.8,grain+.3*patina)),.18,splash);
}
)GLSL";

// Both meshes dress the ring where the surveyed watershed meets the globe
// from the survey itself, so the seam has one albedo and one normal.
inline constexpr char patchMaterialGLSL[] = R"GLSL(
vec3 patchRockColor(vec2 metres,float h,float slope,float ice) {
  float bed=.5+.5*sin(.012*h+.00031*metres.x-.00023*metres.y+
                      1.1*sin(.0012*metres.y+.00058*metres.x));
  vec3 lo=mix(vec3(.131,.155,.137),vec3(.22,.192,.105),bed);
  vec3 crag=mix(vec3(.083,.104,.108),vec3(.212,.19,.164),bed);
  vec3 rock=mix(lo,crag,smoothstep(.03,.39,slope));
  float snow=smoothstep(1090.,1830.,h+130.*bed-680.*slope);
  return mix(rock,vec3(.61,.75,.79),max(snow,ice*.82));
}
float patchBed(sampler2D survey, vec2 p) {
  return textureLod(survey,((p+24576.)/24.+.5)/2049.,0.).r;
}
// Normal in the local east, up, north frame of the survey.
void patchSurface(sampler2D survey,sampler2D stone,vec2 p,float h,out vec3 albedo,out vec3 n,out float roughness) {
  float dx=patchBed(survey,p-vec2(30,0))-patchBed(survey,p+vec2(30,0));
  float dz=patchBed(survey,p-vec2(0,30))-patchBed(survey,p+vec2(0,30));
  n=normalize(vec3(dx,60.,dz));
  float slope=1.-n.y;
  vec3 weights=pow(abs(n),vec3(3.));weights/=dot(weights,vec3(1.));
  vec3 q=vec3(p.x,h,p.y);
  vec2 warp=vec2(sin(.00057*p.x+.00083*p.y),sin(.00089*p.x-.00026*p.y));
  float detail=dot(weights,vec3(localScan(stone,q.zy*.008+.29*warp,false).g,
                                localScan(stone,q.xz*.008+.29*warp,false).g,
                                localScan(stone,q.xy*.008+.29*warp,false).g));
  float grains=localScan(stone,mat2(.84,-.54,.54,.84)*p*.043+warp,false).g;
  albedo=patchRockColor(p,h,slope,0.)*(1.-.17*slope)*(.84+mix(.10,.47,smoothstep(.02,.25,slope))*detail+.10*grains);
  roughness=mix(.86,.62,smoothstep(1090.,1830.,h-680.*slope));
}
)GLSL";

// Long-range terrain shadow: march the planet-wide height field toward the
// star with a widening cone. Mountain chains shade valleys far beyond the
// cascades, and the same routine lights the globe from orbit.


// Sea surface shared by the globe and the mouth of the Brackwater fjord.
// Twelve swell and wind-wave trains at unrelated headings travel on their own
// dispersion clocks. A train shorter than a few pixels leaves the normal and
// joins the roughness, so distant water glitters without crawling.
inline const std::string oceanGLSL = field::opticalShader + R"GLSL(
#define OCEAN_WAVE_UNIFORMS
uniform vec4 waveVector[12]; // radians per metre along each axis, phase now
uniform vec4 waveForm[12];   // amplitude metres, wavelength metres
uniform sampler2D grain;
struct Sea { vec3 normal; float roughness; float height; float chop; };
Sea seaSurface(vec3 pos, vec3 up, float footprint, float calm, float shelter) {
  vec3 slope = vec3(0);
  float variance = .0011, height = 0., chop = 0.;
  // Dual-scale irrationally rotated gusts shift every phase so no two crests
  // stay parallel and no repeating interference grid forms on tidal channels.
  vec2 gp = pos.xz + vec2(.37, -.53) * pos.y;
  vec2 g1 = texture(grain, (mat2(.848, -.530, .530, .848) * gp) * (1. / 257.)).rg - .5;
  vec2 g2 = texture(grain, (mat2(.391, .920, -.920, .391) * gp) * (1. / 719.) + g1 * .25).rg - .5;
  vec2 gust = .62 * g1 + .38 * g2;
  for (int i = 0; i < 12; ++i) {
    vec3 k = waveVector[i].xyz;
    // Swell needs open water to build; chop rises anywhere the wind reaches.
    float amp = waveForm[i].x * calm * mix(1., shelter, step(30., waveForm[i].y));
    float phase = dot(k, pos) + waveVector[i].w + 5.5 * gust.x * float(1 + i % 3) + 3.1 * gust.y;
    float steep = amp * length(k - up * dot(k, up));
    float seen = 1. - smoothstep(.09, .28, footprint / waveForm[i].y);
    float s = sin(phase), c = cos(phase);
    // Second harmonic sharpens crests and flattens troughs.
    height += seen * amp * (s + .22 * steep * 6. * (c * c - .5));
    slope += seen * k * (amp * (c - .22 * steep * 6. * 2. * s * c));
    variance += (1. - seen) * .5 * steep * steep;
    chop += seen * steep * max(s, 0.);
  }
  slope -= up * dot(slope, up);
  Sea sea;
  sea.normal = normalize(up - slope);
  sea.roughness = clamp(sqrt(sqrt(2. * variance)), .03, .6);
  sea.height = height;
  sea.chop = chop;
  return sea;
}
// Beer-Lambert column over a lit bed: red dies within a few metres, blue
// within tens, and what returns from depth is the green-blue scatter.
// `abyss` is the colour of bottomless water under white light: indigo for
// the brine sea, green for lakes that carry glacial flour. `silt` scales the
// mineral suspended in the shallows.
vec3 seaBody(vec3 bed, float depth, float cosView, float cosSun, vec3 sunLight, vec3 skyLight, vec3 abyss, float silt) {
  float turbidity = .11 * silt * exp(-depth / 20.);
  float path = depth * (1. / max(cosView,.28) + 1. / max(cosSun,.25));
  vec4 bands = transmission(path, .08, turbidity);
  vec3 light = sunLight * max(cosSun,0.) + skyLight;
  vec3 shoal = vec3(.008,.20,.15) * exp(-depth/22.);
  vec3 scatter = (shoal + abyss) * (1.-bandRGB(transmission(depth*2.,.08,turbidity)));
  return (bed * bandRGB(bands) + scatter) * light;
}
// Two scales of the grain texture at unrelated headings. Their product does
// not repeat within sight, which a single lookup visibly does.
float blotch(vec3 pos, float scale) {
  vec2 a = pos.xz * scale + pos.y * scale * .5, b = vec2(pos.x + pos.z, pos.z - pos.x) * scale * .40625 + pos.y * scale;
  return sqrt(texture(grain, a).r * texture(grain, b + .37).g);
}
// The grain texture at one scale, averaged from two headings so that its
// repeat never lines up into a lattice. `scale` is a multiple of 1/8 per
// metre, which keeps both lookups whole across the detail period.
vec4 grains(vec3 pos, float scale) {
  vec2 turned = vec2(pos.x * 1.1171875 + pos.z * .7734375, pos.z * 1.1171875 - pos.x * .7734375);
  return .5 * (texture(grain, pos.xz * scale + pos.y * scale * .5) + texture(grain, turned * scale + pos.y * scale + .37));
}
// Sand and shell in the shallows grade to dark silt on the shelf.
vec3 seaBed(float depth) {
  return mix(mix(vec3(.300, .310, .218), vec3(.110, .135, .112), smoothstep(0., 26., depth)),
             vec3(.040, .058, .060), smoothstep(20., 160., depth));
}
// Sun glitter from the facets a pixel cannot resolve one by one.
vec3 seaGlitter(vec3 wn, vec3 view, vec3 sunDir, float roughness) {
  vec3 halfway = normalize(view + sunDir);
  float NoL = max(dot(wn, sunDir), 0.), NoV = clamp(dot(wn, view), .001, 1.), alpha = roughness * roughness;
  return vec3(NoL * 3.14159265 * distributionGGX(max(dot(wn, halfway), 0.), alpha) * visibilityGGX(NoV, NoL, alpha) *
              (.02 + .98 * pow(1. - max(dot(view, halfway), 0.), 5.)));
}
// Froth where swell spends itself on a strand, and whitecaps where wind sea
// oversteepens. `exposure` is the share of open water within a kilometre: a
// tidal creek or a sheltered flat keeps a clean wet edge. Pass it negative
// to have it measured from the planet-wide bed a kilometre offshore, down
// the gradient of this one. No reach of shore is outlined whole. Broad
// drifting patches decide where froth gathers, the run-up of each swell
// moves it, and two finer fields tear it into lace.
float seaFoam(vec3 pos, vec3 rel, vec3 up, float depth, Sea sea, float fetch, float exposure, float footprint, float time) {
  float caps = smoothstep(.34, .50, sea.chop) * fetch;
  // Metres from the waterline along the surface, whatever the beach slope.
  float grade = max(fwidth(depth) / max(footprint, 1e-4), .004);
  float offshore = (depth - .04 - .30 * sea.height) / grade;
  float seen = 1. - smoothstep(.5, 6., footprint);
  vec3 ex = dFdx(rel), ey = dFdy(rel);
  vec2 slopeAt = vec2(dFdx(depth), dFdy(depth));
  if (seen <= 0. || (caps <= 0. && offshore > 14.)) return 0.;
  if (exposure < 0. && offshore <= 14.) {
    vec3 en = cross(ex, ey), seaward = cross(ey, en) * slopeAt.x + cross(en, ex) * slopeAt.y;
    seaward *= inversesqrt(max(dot(seaward, seaward), 1e-30));
    exposure = smoothstep(1.5, 16., -textureLod(farHeight, up + seaward * .002, 1.).r);
  }
  exposure = max(exposure, 0.);
  if (caps <= 0. && exposure <= 0.) return 0.;
  vec2 at = pos.xz + pos.y * .5;
  float lace = textureLod(grain, at * .109375 + vec2(.013, -.021) * time, log2(max(footprint * 28., 1.))).r *
               textureLod(grain, at * .296875 - vec2(.02, .011) * time, log2(max(footprint * 76., 1.))).g;
  float gather = textureLod(grain, at * (1. / 128.) + vec2(.004, .003) * time, log2(max(footprint * 2., 1.))).r;
  float patches = textureLod(grain, at * (1. / 32.) - vec2(.006, .002) * time, log2(max(footprint * 8., 1.))).b;
  // Width of the swash: a gentle strand spreads it, a patch of calm pinches it out.
  float width = (.5 + 4.5 * exposure) * smoothstep(.34, .72, gather + .35 * (patches - .5));
  float band = smoothstep(-.25, .45, offshore) * (1. - smoothstep(.25 * width, width + .05, offshore));
  float torn = smoothstep(.07, .21, lace + .10 * (patches - .5));
  float froth = band * torn * exposure * (.45 + .55 * smoothstep(.2, .6, patches));
  return clamp(froth + caps * smoothstep(.20, .32, lace), 0., 1.) * seen;
}
)GLSL";

// Snow, settled per pixel. Terrain and every rock that stands on it call
// this with the height of the point they are shading and the cosine `up`
// between its surface and the vertical, so a ledge carries a cap and the wall
// under it carries none, however few samples a tile has across the pair.
inline const std::string snowGLSL = std::string(snowLineGLSL) + R"GLSL(
// Seasonal snowpack buries the ground but not the trees and shrubs that stand
// in it. Vegetation gives way only where the temperature keeps snow lying,
// never to the settled winter pack that lowers the line to sea level.
float standingSnowLine(vec4 climate) {
  return snowLineMean+clamp(climate.x*17.,-430.,450.);
}
// `line` is the local snow line in metres. `lee` runs from -1 on a face the
// prevailing wind scours to 1 in its shelter; `hollow` is how enclosed the
// ground is and `breakup` a noise in [0,1]. `blur` is zero where a pixel can
// tell one drift from the next and one where it cannot.
//
// No snow lies more than 1,350 m below the mean line: the local line stands
// at most 800 m under it, and the cover begins 550 m under that where the
// ground is most sheltered.
float seasonalSnowLine(vec4 climate) {
  float settled=smoothstep(.004,.052,climate.y);
  return mix(standingSnowLine(climate),-520.,settled);
}
// Snow available to settle before slope, wind and microscale redistribution.
float snowSupply(float altitude, float localLine) {
  return smoothstep(-840., -80., altitude-localLine);
}
float snowCover(float altitude, float line, float up, float lee, float hollow, float breakup, float blur) {
  float depth = altitude - line - 900. * (1. - up) + 120. * hollow + 170. * lee;
  float cover = smoothstep(-260., 420., depth);
  // Near its line the snow lies in patches, in the hollows first, and they
  // merge with height. Too far off to tell apart, the patches grey the slope.
  float edge = 1.18 - 1.36 * cover, soft = mix(.14, .5, blur);
  float patches = smoothstep(edge - soft, edge + soft, mix(breakup + .25 * hollow, .5, blur));
  // Packed snow holds on 40 degrees and has slid off by 50. A face too far
  // off to show its ledges still carries the snow that lies on them: there
  // the cover thins with the pitch of the whole face instead of cutting off.
  return patches * smoothstep(.64 - .24 * blur, .76 + .08 * blur, up + .09 * (breakup - .5) * (1. - blur) + .04 * lee);
}
)GLSL";

// Erg sandstone on the desert rock specimens (mesa outcrops, hoodoos and
// yardangs): level beds read from world altitude, so neighbouring forms
// share their bedding, under a dark ironstone caprock over the top of each
// form. The cooked albedo keeps only its light and shade. `alt` is the
// point's altitude in metres, `local` its position in the form in metres,
// `rise` its height in the form from 0 to 1. No samplers.
inline constexpr char desertStrataGLSL[] = R"GLSL(
float ergBedHash(float n) { return fract(sin(n * 12.9898 + 4.1) * 43758.5453); }
vec3 ergBedColour(float pick) {
  return pick < .36 ? vec3(.790, .705, .565) :  // weathered cream sandstone
         pick < .60 ? vec3(.705, .575, .410) :  // warm sunlit buff
         pick < .76 ? vec3(.845, .795, .695) :  // pale travertine / chalk
         pick < .88 ? vec3(.685, .500, .295) :  // golden weathered ochre
         pick < .95 ? vec3(.585, .445, .315) :  // weathered tan-umber
                      vec3(.535, .325, .210);   // subtle muted terracotta-sienna
}
vec3 ergStrata(vec3 albedo, float alt, vec3 local, float rise, float span) {
  float lum = dot(albedo, vec3(.30, .55, .15));
  float shade = mix(1., clamp(lum / .21, .52, 1.38), .78);
  // Multi-scale geological bedding warp and vertical buttress/joint modulation
  // break up uniform horizontal stripes into natural fractured sandstone ledges.
  float fault = 1.6 * sin(.11 * local.x + .9 * sin(.09 * local.z)) +
                .9 * sin(.17 * local.z - .29 * local.x + 1.7) +
                .45 * sin(.43 * local.x + .51 * local.z + 3.1);
  // Varying bed thicknesses (5-10 m) rather than one rigid uniform stripe pitch.
  float zBed = alt + fault;
  float level = zBed / 6.8 + .32 * sin(zBed * .095 + 1.2);
  float cycle = floor(level), f = fract(level);
  vec3 bed = mix(ergBedColour(ergBedHash(cycle + 19.)), ergBedColour(ergBedHash(cycle + 20.)),
                 smoothstep(.78, 1., f));
  // Fine weathered chalk and muted mineral-rust laminae + horizontal step ledges.
  float lam = fract(zBed * .58 + .41 * ergBedHash(cycle + 7.));
  float seen = 1. - smoothstep(.18, .75, span);
  float rustLine = (1. - smoothstep(.03, .085, abs(lam - .24))) * step(.74, ergBedHash(cycle + 3.)) * seen;
  float chalkLine = (1. - smoothstep(.03, .085, abs(lam - .72))) * step(.66, ergBedHash(cycle + 5.)) * seen;
  float ledgeCrevice = (1. - smoothstep(.0, .065, abs(f - .06))) * seen;
  bed = mix(bed, vec3(.510, .285, .175), .48 * rustLine);
  bed = mix(bed, vec3(.865, .825, .740), .52 * chalkLine);
  bed *= 1. - .22 * ledgeCrevice;
  // Vertical fracture joints, columnar ribs and subtle desert-varnish staining.
  float jointA = sin(local.x * 1.15 + .85 * sin(local.z * .73 + 1.4));
  float jointB = sin(local.z * 1.38 - .75 * sin(local.x * .62 + .5));
  float vCrack = (1. - smoothstep(.0, .14, abs(jointA))) * .55 +
                 (1. - smoothstep(.0, .14, abs(jointB))) * .45;
  float ribTone = .90 + .20 * sin(local.x * .47 + local.z * .39 + 1.1 * sin(local.z * .21));
  float varnish = smoothstep(.35, .92, .5 + .5 * sin(local.x * .31 - local.z * .27 + .6 * jointA)) *
                  smoothstep(.25, .85, rise);
  bed *= ribTone * (1. - .24 * vCrack * seen) * mix(vec3(1.), vec3(.78, .69, .60), .24 * varnish);
  // Warm weathered ochre shoulder just beneath the dark basalt caprock.
  float shoulder = smoothstep(.56, .72, rise) * (1. - smoothstep(.73, .82, rise));
  bed = mix(bed, vec3(.695, .495, .285), .32 * shoulder);
  // Crisp vertically-fractured dark ironstone/basalt caprock crowning the rim,
  // broken by weathered ochre/sandstone crevices rather than dipped solid black.
  float capWave = .045 * sin(.27 * local.x + .9) + .035 * sin(.34 * local.z + 2.3) - .030 * vCrack;
  float cap = smoothstep(.74, .81, rise + capWave) * (.68 + .32 * smoothstep(.2, .8, ribTone));
  vec3 iron = mix(vec3(.095, .082, .070), vec3(.255, .205, .155), clamp((shade - .50) * 1.15, 0., 1.));
  iron *= 1. - .26 * vCrack * seen;
  // Dusty windblown talus skirt softening the foot where rock meets sand.
  float talus = (1. - smoothstep(.02, .22, rise)) * (.55 + .45 * smoothstep(-.4, .6, jointA));
  vec3 result = mix(bed * shade, iron, cap);
  result = mix(result, vec3(.56, .42, .27) * shade, .36 * talus);
  return result;
}
)GLSL";

// Rock drawn from where a pixel is in the world, never from a map of it:
// scanned relief along the three axes, bedding from true elevation and the
// joints of a lava pile from the point on the datum beneath. The terrain
// uses it on every face too steep for a tile to describe, and the cliffs
// built as geometry use the same, so the two meet without a seam. Expects
// the samplers outcropStone, gateRelief and grain.
inline constexpr char rockMaterialGLSL[] = R"GLSL(
uniform vec3 materialOrigin, eyeInMaterial;
// A continuous displacement in metres breaks the ancillary grain, bedding and
// ripple phases. Evaluate it in planetary space, including at tile boundaries.
vec3 groundDriftD(dvec3 world, float footprint) {
  // Keep fractional texture phase in double precision before converting to
  // float so planetary coordinates (~600 km) never quantize into 6 cm steps.
  dvec3 q = world * .0017lf;
  vec2 uv1 = vec2(fract(q.xz + q.y * dvec2(.73lf, -.51lf)));
  vec3 broad = textureLod(grain, uv1, log2(max(1., footprint * .6))).rgb - .5;
  vec2 uv2 = vec2(fract(q.zy * 4.31lf + q.x * dvec2(-2.72lf, 1.43lf))) + broad.xy;
  return 38. * broad + 5. * (textureLod(grain, uv2, log2(max(2., footprint * 2.4))).rgb - .5);
}
vec3 groundDrift(vec3 world, float footprint) {
  return groundDriftD(dvec3(world), footprint);
}
float hash13(vec3 p) {
  p = fract(p * .1031); p += dot(p, p.zyx + 31.32);
  return fract((p.x + p.y) * p.z);
}
float hash11(float p) {
  p = fract(p * .1031); p *= p + 33.33; p *= p + p;
  return fract(p);
}
vec3 hash33(vec3 p) {
  uvec3 cell=uvec3(ivec3(p));
  uint h=stampHash(cell.xy ^ uvec2(cell.z*2654435761u));
  return vec3(uvec3(h,h>>10,h>>20)&1023u)/1023.;
}
uniform vec3 highlandAxis;
float highlandRegion(vec3 radial) {
#ifdef GLOBE_NO_HIGHLAND
  return 0.;
#else
  return smoothstep(.88,.96,dot(radial,highlandAxis));
#endif
}
// Anisotropic value noise with independent hashed corners; interpolation and
// its derivative come from the same four samples. No repeated ripple train.
vec3 reliefCell(ivec2 i, vec2 f) {
  vec2 u=f*f*(3.-2.*f);
  uvec2 k=uvec2(i);
  const uint zHash=7u*2654435761u;
  float a=float(stampHash(k ^ uvec2(zHash))&1023u)*(1./1023.);
  float b=float(stampHash((k+uvec2(1u,0u)) ^ uvec2(zHash))&1023u)*(1./1023.);
  float c=float(stampHash((k+uvec2(0u,1u)) ^ uvec2(zHash))&1023u)*(1./1023.);
  float e=float(stampHash((k+uvec2(1u,1u)) ^ uvec2(zHash))&1023u)*(1./1023.);
  return vec3(mix(mix(a,b,u.x),mix(c,e,u.x),u.y),
              6.*f*(1.-f)*vec2(mix(b-a,e-c,u.y),mix(c-a,e-b,u.x)));
}
float reliefValCell(ivec2 i, vec2 f) {
  vec2 u=f*f*(3.-2.*f);
  uvec2 k=uvec2(i);
  const uint zHash=7u*2654435761u;
  float a=float(stampHash(k ^ uvec2(zHash))&1023u)*(1./1023.);
  float b=float(stampHash((k+uvec2(1u,0u)) ^ uvec2(zHash))&1023u)*(1./1023.);
  float c=float(stampHash((k+uvec2(0u,1u)) ^ uvec2(zHash))&1023u)*(1./1023.);
  float e=float(stampHash((k+uvec2(1u,1u)) ^ uvec2(zHash))&1023u)*(1./1023.);
  return mix(mix(a,b,u.x),mix(c,e,u.x),u.y);
}
vec3 reliefNoise(vec2 p) { return reliefCell(ivec2(floor(p)),fract(p)); }
float reliefVal(vec2 p) { return reliefValCell(ivec2(floor(p)),fract(p)); }
// Full-rate FP32 double-float arithmetic (48-bit precision via hardware fma,
// zero 1/64-rate FP64 instructions in fragment shaders).
vec2 dfTwoSum(float a, float b) {
  float s = a + b, v = s - a;
  return vec2(s, (a - (s - v)) + (b - v));
}
vec2 dfDot3(vec3 a, vec3 b) {
  vec3 p = a * b, e = fma(a, b, -p);
  vec2 s1 = dfTwoSum(p.x, p.y);
  vec2 s2 = dfTwoSum(s1.x, p.z);
  return vec2(s2.x, s2.y + s1.y + e.x + e.y + e.z);
}
void dfMul2(vec2 aHi, vec2 aLo, vec2 s, out vec2 pHi, out vec2 pLo) {
  pHi = aHi * s;
  pLo = fma(aHi, s, -pHi) + aLo * s;
}
vec3 reliefNoiseDF(vec2 oHi, vec2 oLo, vec2 localScaled) {
  ivec2 oi = ivec2(floor(oHi));
  vec2 p = localScaled + (fract(oHi) + oLo);
  return reliefCell(oi + ivec2(floor(p)), fract(p));
}
float reliefValDF(vec2 oHi, vec2 oLo, vec2 localScaled) {
  ivec2 oi = ivec2(floor(oHi));
  vec2 p = localScaled + (fract(oHi) + oLo);
  return reliefValCell(oi + ivec2(floor(p)), fract(p));
}
// Warp the highland grain continuously in metre space using full-rate FP32
// double-float splits for the planetary origin.
vec3 highlandDrift(vec3 at, vec3 radial, float pixel) {
#ifdef GLOBE_NO_HIGHLAND
  return groundDriftD(dvec3(materialOrigin)+dvec3(at),pixel);
#else
  float alpine=highlandRegion(radial);
  if(alpine<=0.) return groundDriftD(dvec3(materialOrigin)+dvec3(at),pixel);
  vec2 ox=dfDot3(materialOrigin,vec3(1.,.73,0.));
  vec2 oy=dfDot3(materialOrigin,vec3(0.,-.51,1.));
  vec2 ouvHi=vec2(ox.x,oy.x), ouvLo=vec2(ox.y,oy.y);
  vec2 luv=vec2(at.x+.73*at.y,at.z-.51*at.y);
  vec2 b0Hi,b0Lo,b1Hi,b1Lo,b2Hi,b2Lo,fHi,fLo;
  dfMul2(ouvHi,ouvLo,vec2(.008),b0Hi,b0Lo);
  dfMul2(ouvHi.yx,ouvLo.yx,vec2(.006),b1Hi,b1Lo);
  dfMul2(ouvHi,ouvLo,vec2(.009),b2Hi,b2Lo);
  vec3 broad=vec3(reliefValDF(b0Hi,b0Lo,luv*.008),
                  reliefValDF(b1Hi+29.,b1Lo,luv.yx*.006),
                  reliefValDF(b2Hi+73.,b2Lo,luv*.009))-.5;
  dfMul2(ouvHi,ouvLo,vec2(.051),fHi,fLo);
  vec2 lfold=luv*.051+1.8*broad.xy;
  vec3 fine=vec3(reliefValDF(fHi,fLo,lfold),
                 reliefValDF(fHi.yx+53.,fLo.yx,lfold.yx),
                 reliefValDF(fHi+19.,fLo,lfold))-.5;
  vec3 drift=32.*broad+3.4*fine;
  if(alpine>=1.) return drift;
  return mix(groundDriftD(dvec3(materialOrigin)+dvec3(at),pixel),drift,alpine);
#endif
}
vec3 snowRibs(vec2 opHi, vec2 opLo, vec2 lp, float pixel) {
  vec2 dHi,dLo;
  dfMul2(opHi,opLo,vec2(.019,.071),dHi,dLo);
  float driftX=reliefValDF(dHi,dLo,lp*vec2(.019,.071));
#ifdef GLOBE_ORBIT
  return vec3(driftX,0,0);
#else
  if(pixel>=.55) return vec3(driftX,0,0);
  vec2 oqHi,oqLo,cHi,cLo;
  dfMul2(opHi,opLo,vec2(.26,1.85),oqHi,oqLo);
  vec2 lq=lp*vec2(.26,1.85)+3.2*driftX;
  vec3 rib=reliefNoiseDF(oqHi,oqLo,lq);
  dfMul2(oqHi.yx,oqLo.yx,vec2(3.7),cHi,cLo);
  vec3 chip=reliefNoiseDF(cHi,cLo,3.7*lq.yx+rib.x);
  float cut=clamp(3.3*(rib.x-.41),0.,1.);
  vec2 slope=cut*rib.yz*vec2(.055,.46)*(1.-smoothstep(.06,.47,pixel));
  slope+=chip.zy*vec2(.038,.15)*(1.-smoothstep(.014,.095,pixel));
  // Fine granular relief survives between the larger ribs. Rotate the
  // centimetre-scale field away from their axes and filter before minification.
  float powder=0.;
  if(pixel<.038) {
    const mat2 turn=mat2(.8,.6,-.6,.8);
    vec2 gx=dfDot3(vec3(opHi.x,opHi.y,opLo.x*.8-opLo.y*.6),vec3(.8,-.6,1.));
    vec2 gy=dfDot3(vec3(opHi.x,opHi.y,opLo.x*.6+opLo.y*.8),vec3(.6,.8,1.));
    vec2 gHi,gLo;
    dfMul2(vec2(gx.x,gy.x),vec2(gx.y,gy.y),vec2(24.),gHi,gLo);
    vec3 grain=reliefNoiseDF(gHi,gLo,(turn*lp)*24.+2.4*chip.x);
    float resolved=1.-smoothstep(.009,.038,pixel);
    slope+=.135*resolved*(transpose(turn)*grain.yz);
    powder=.16*resolved*(grain.x-.5);
  }
  return vec3(mix(driftX,.56*driftX+.44*cut,1.-smoothstep(.1,.55,pixel))+powder,slope);
#endif
}
float sastrugi(vec3 at, vec3 up, vec3 prevailing, float pixel, float snow, inout vec3 n) {
  // Fixed world projections keep the sample moving across the surface.
  // A radial position dotted with its own tangent would always give zero.
  vec3 along=normalize(prevailing);
  vec3 across=normalize(cross(along,abs(along.y)<.9?vec3(0,1,0):vec3(1,0,0)));
  vec3 third=cross(along,across);
  vec2 ocX=dfDot3(materialOrigin,along), ocY=dfDot3(materialOrigin,across), ocZ=dfDot3(materialOrigin,third);
  vec3 lCoords=transpose(mat3(along,across,third))*at;
  vec3 side=cross(up,along);
  vec2 weights=pow(abs(vec2(dot(side,across),dot(side,third))),vec2(4.));
  float blend=weights.y/max(1.e-8,weights.x+weights.y);
  // Each side of the blend costs a full rib stack; skip the one with no weight.
  vec3 a=vec3(0), b=vec3(0);
  if(blend<.999) a=snowRibs(vec2(ocX.x,ocY.x),vec2(ocX.y,ocY.y),lCoords.xy,pixel);
  if(blend>.001) b=snowRibs(vec2(ocX.x+37.,ocZ.x+83.),vec2(ocX.y,ocZ.y),lCoords.xz,pixel);
  vec3 bend=mix(a.y*along+a.z*across,b.y*along+b.z*third,blend);
  n=normalize(n-snow*(bend-n*dot(n,bend)));
  return mix(a.x,b.x,blend);
}
// A finite mineral seam inside a fractured flow. Both ends pinch out before
// the cell boundary, and each piece has its own strike, dip and thickness.
float mineralLens(vec3 bed, float pixel, float salt) {
  vec3 cell=floor(bed), f=fract(bed)-.5;
  vec3 seed=hash33(cell+salt), shape=hash33(cell+salt+29.);
  f-=vec3(.22,.64,.22)*(seed-.5);
  vec2 axis=normalize(shape.xy-.5+vec2(.0001,0));
  vec2 uv=vec2(dot(f.xz,axis),dot(f.xz,vec2(-axis.y,axis.x)));
  vec2 extent=uv*mix(vec2(2.65,3.2),vec2(4.7,8.1),shape.zx);
  float radius2=dot(extent,extent);
  float taper=max(0.,1.-radius2);
  float path=f.y+dot(uv,vec2(.68*seed.x-.34,.94*shape.z-.47))
               +.12*uv.x*uv.x+.065*reliefVal(7.*uv+seed.xy);
  float thick=(.016+.029*seed.z)*taper;
  return smoothstep(.18,.51,shape.y)*taper*
         (1.-smoothstep(thick,thick+.014+pixel,abs(path)));
}
vec3 riftBasalt(vec3 p, float altitude, float pixel, float windward, float up) {
  vec3 world=materialOrigin+p;
  vec3 east=normalize(cross(vec3(0,1,0),highlandAxis)), north=cross(highlandAxis,east);
  vec2 strike=vec2(dot(world,east),dot(world,north));
  float fold=reliefVal(.0016*strike);
  float warp2=reliefVal(.0047*strike.yx+vec2(17.3,41.7)+1.8*fold);
  vec2 displaced=strike+vec2(108.,-68.)*fold+vec2(28.,34.)*warp2;
  float joint=reliefVal(displaced*.014+altitude*vec2(.003,-.004));
  float rise=altitude+58.*(fold-.5)+22.*(warp2-.5)+14.*(joint-.5);
  // Dramatic stepped dark charcoal flood-basalt with two prominent weathered
  // pale chalk-white mineral strata bands (matching sporewater-basin & rift vista)
  // plus aperiodic pinching mineral lenses at finer scales.
  vec3 bed=vec3(displaced.x/310.,rise/123.,displaced.y/246.);
  float chalk=mineralLens(bed,min(.13,pixel/123.),11.);
  bed.xz=mat2(.80,.60,-.60,.80)*bed.xz;
  chalk=max(chalk,.72*mineralLens(bed*2.37,min(.13,pixel/52.),93.));
  // Two primary weathered pale chalk-white volcanic tuff/evaporite strata
  // horizons across the lower-mid rift scarps (195 m & 355 m): bold, crisp,
  // geologically fractured bands (monumental on planet-mountains, clean in runner-rift).
  float strataRough = smoothstep(.14, .68, .54 * fold + .46 * joint);
  float bandA = (1. - smoothstep(6., 18. + pixel * .65, abs(rise - 195.))) * (.76 + .24 * strataRough);
  float bandB = (1. - smoothstep(5., 16. + pixel * .65, abs(rise - 355.))) * (.72 + .28 * strataRough);
  float strataMask = max(bandA, bandB) * (1. - smoothstep(.32, .64, up));
  chalk = max(chalk * smoothstep(.28, .68, .64 * fold + .36 * joint), strataMask);
  // Subtle warm iron-ochre/rust mineral oxidation near lower basalt column seams.
  float rustSeam = (1. - smoothstep(10., 28. + pixel, abs(rise - 145.))) * smoothstep(.38, .76, warp2) * (1. - up);
  vec3 rock = mix(vec3(.014, .017, .022), vec3(.048, .052, .058), .55 * fold + .45 * joint);
  rock = mix(rock, vec3(.14, .076, .038), .30 * rustSeam);
  rock = mix(rock, vec3(.96, .95, .89) * (.86 + .14 * joint), chalk * (1. - smoothstep(64., 180., pixel)));
  float crust = smoothstep(.50, .86, up + .15 * windward) * smoothstep(.58, .80, .55 * fold + .45 * joint);
  return mix(rock, vec3(.14, .16, .07), .38 * crust);
}
// Scanned rock applied along the three world axes, weighted by the facing.
// Each projection perturbs the normal inside its own plane, so a wall, a
// ledge and an overhang all carry relief at the scale it was photographed.
void scanRock(vec3 pos, vec3 n, float scale, vec3 pixelX, vec3 pixelY, out vec3 tint, out vec3 bend, out float height) {
  vec3 w = max(pow(abs(n), vec3(4.))-.003,vec3(0)); w /= dot(w, vec3(1.));
  // Pixel gradients arrive from outside material branches so a skipped
  // projection cannot disturb the filtering of its neighbour.
  vec3 q = pos * scale, gx = pixelX * scale, gy = pixelY * scale;
  tint = vec3(0); bend = vec3(0); height = 0.;
  if (w.x > 0.) {
    Stamps stamps = materialStamps(q.zy, materialOrigin.zy*scale);
    vec4 r = stampGrad(gateRelief, stamps, gx.zy, gy.zy, true);
    tint += stampGrad(outcropStone, stamps, gx.zy, gy.zy, false).rgb * w.x;
    bend += vec3(0, r.y * 2. - 1., r.x * 2. - 1.) * w.x; height += r.a * w.x;
  }
  if (w.y > 0.) {
    Stamps stamps = materialStamps(q.xz, materialOrigin.xz*scale);
    vec4 r = stampGrad(gateRelief, stamps, gx.xz, gy.xz, true);
    tint += stampGrad(outcropStone, stamps, gx.xz, gy.xz, false).rgb * w.y;
    bend += vec3(r.x * 2. - 1., 0, r.y * 2. - 1.) * w.y; height += r.a * w.y;
  }
  if (w.z > 0.) {
    Stamps stamps = materialStamps(q.xy, materialOrigin.xy*scale);
    vec4 r = stampGrad(gateRelief, stamps, gx.xy, gy.xy, true);
    tint += stampGrad(outcropStone, stamps, gx.xy, gy.xy, false).rgb * w.z;
    bend += vec3(r.x * 2. - 1., r.y * 2. - 1., 0) * w.z; height += r.a * w.z;
  }
}
// One column through the evaporite basin: every 23 m a cycle of warm sunlit
// sandstone, burnt terracotta mudstone, ochre ironstone, dark shale and
// resistant pale gypsum/basalt cap beds. No two cycles match in thickness or
// tint, and each is finely laminated.
vec4 mesaColumn(float level, float fine, out float lip) {
  float cycle = floor(level), a = hash11(cycle), b = hash11(cycle + 57.), c = hash11(cycle + 131.);
  float lamina = level * 11., tone = hash11(floor(lamina) + 7.);
  vec2 band = level - cycle + vec2(0., .012), grainAt = fract(lamina + vec2(0., .132));
  vec2 rust = smoothstep(.14, .18, band) * (1. - smoothstep(.28 + .14 * a, .32 + .14 * a, band)) * step(.16, b);
  vec2 ochre = smoothstep(.40, .44, band) * (1. - smoothstep(.52, .56, band));
  vec2 shale = smoothstep(.58, .63, band) * (1. - smoothstep(.70 + .14 * b, .74 + .14 * b, band));
  vec2 chalk = smoothstep(.76, .79, band) * (1. - smoothstep(.85 + .06 * c, .89 + .06 * c, band));
  vec2 cap = smoothstep(.90, .93, band) * (1. - step(1., band));
  vec2 parting = smoothstep(.39, .5, abs(grainAt - .5)) * step(.42, tone);
  // Weathered buff/cream/golden-ochre sedimentary sandstone base with subtle
  // muted terracotta/sienna mineral seams (no oversaturated painted red stripes).
  vec3 rock = mix(mix(vec3(.800, .680, .510), vec3(.705, .520, .345), a),
                  vec3(.855, .795, .675), .52 * smoothstep(.56, .94, b));
  rock = mix(rock, mix(vec3(.535, .285, .165), vec3(.630, .375, .210), c), .62 * rust.x);
  rock = mix(rock, vec3(.735, .505, .245), .72 * ochre.x);
  rock = mix(rock, vec3(.555, .385, .250), .68 * shale.x);
  rock = mix(rock, vec3(.890, .845, .760), .88 * chalk.x);
  // Dark weathered overhanging basaltic/ironstone cap ledges.
  vec3 darkCap = mix(vec3(.078, .066, .058), vec3(.165, .118, .082), c);
  rock = mix(rock, mix(vec3(.775, .730, .645), darkCap, smoothstep(.28, .68, b)), cap.x);
  rock *= mix(1., (.82 + .34 * tone) * (1. - .28 * parting.x), fine);
  vec2 hard = .5 + .62 * cap + .42 * rust + .30 * ochre + .24 * chalk - .52 * shale +
              fine * (.54 * (tone - .5) - .40 * parting);
  lip = hard.y - hard.x;
  return vec4(rock, hard.x);
}
// Where a point at `altitude` metres stands in the pile: one unit to a lava
// flow in the fold belts, one to a 23 m cycle on a mesa. `lens` and `sway`
// are noise read at the point on the datum beneath, so a bed thickens, thins
// and rolls along the strike and still lies level across any face.
float strataLevel(float altitude, float mesaRock, vec2 lens, vec2 sway) {
  float level = mix(altitude / 133.3, altitude / 23., mesaRock) + .22 * sway.x + mix(.012, .05, mesaRock) * (lens.x - .5);
  // Cycles of an evaporite basin thicken and thin up the section.
  return level + mesaRock * (.30 * sin(level * 1.7) + .20 * sin(level * .83 + 1.3));
}
// A flow from the top down: rubble baked to ironstone by the next flow, a
// skin of ochre ash, the dense glassy core and a pale sole. Ironstone and
// ash lens out along the strike, and thinner flow units part the pile
// between them. `pace` is how many flows a pixel spans. `shine` returns the
// roughness of the bed and `glass` the weight of the dense core.
vec3 basaltStrata(float level, float pace, vec2 lens, out float shine, out float glass) {
  float band = fract(level), lensing = smoothstep(.28, .52, lens.y);
  // A bed thinner than a pixel is not drawn as a line that comes and goes
  // from one pixel to the next: it leaves the picture, the thinnest first.
  float rust = smoothstep(.30, .325, band) * (1. - smoothstep(.39, .415, band)) * (.35 + .65 * lensing) * (1. - smoothstep(.035, .11, pace));
  float ochre = smoothstep(.44, .455, band) * (1. - smoothstep(.475, .49, band)) * (1. - .6 * lensing) * (1. - smoothstep(.014, .045, pace));
  glass = smoothstep(.60, .64, band) * (1. - smoothstep(.86, .90, band)) * (1. - smoothstep(.10, .30, pace));
  float pale = smoothstep(.93, .95, band) * (1. - smoothstep(.025, .08, pace));
  float unit = level * 4.7 + .3 * sin(level * 2.3), part = fract(unit), seenUnit = 1. - smoothstep(.2, .6, pace * 4.7);
  float joint = (1. - smoothstep(.035, .075, abs(part - .06))) * seenUnit;
  float oxide = smoothstep(.42, .48, part) * (1. - smoothstep(.60, .68, part)) * step(.45, hash11(floor(unit))) * seenUnit;
  vec3 strata = mix(vec3(.050, .052, .058), vec3(.110, .078, .060), .8 * oxide);
  strata = mix(strata, vec3(.215, .096, .060), rust);
  strata = mix(strata, vec3(.262, .196, .098), ochre);
  strata = mix(strata, vec3(.024, .025, .030), max(glass, .6 * joint));
  strata = mix(strata, vec3(.158, .158, .144), .7 * pale);
  // A rind of desert varnish browns the faces the weather reaches.
  strata *= mix(vec3(.86, .92, 1.), vec3(1.22, 1.04, .86), lens.x);
  // Dry basalt scatters: only its glassy cores keep any sheen.
  shine = mix(mix(.78, .68, glass), .86, max(rust, ochre));
  return strata;
}
// Cooling joints part a flow into prisms. A lattice of seeds, one to a
// column, is laid out in space and read at `q`, the point on the datum under
// the pixel in column widths: every joint then runs plumb, and a column is
// the same column from whichever side a face cuts it. `facet` points across the
// nearest joint, `edge` is the distance to it and `id` is random per column.
struct Joints { vec3 facet; float edge; float id; };
Joints columnJoints(vec3 q, vec3 origin) {
  // Seeds stand near the corners of the cell the point is in, so the two
  // nearest are always among those eight.
  vec3 cell = origin + floor(q - .5), f = fract(q - .5), near = vec3(0), next = vec3(0), nearId = vec3(0);
  float best = 9., second = 9.;
  for (int k = 0; k <= 1; ++k)
    for (int j = 0; j <= 1; ++j)
      for (int i = 0; i <= 1; ++i) {
        vec3 g = vec3(i, j, k), id = cell + g;
        vec3 o = g + .56 * (hash33(id) - .5) - f;
        float dist = dot(o, o);
        if (dist < best) { second = best; next = near; best = dist; near = o; nearId = id; }
        else if (dist < second) { second = dist; next = o; }
      }
  Joints r;
  vec3 across = next - near;
  float span = max(length(across), 1e-4);
  r.facet = across / span;
  r.edge = (second - best) / (2. * span);
  r.id = hash33(nearId + 7.).x;
  return r;
}
// Jointed basalt on a face of the terrain. Each prism shows the flat sides
// it parted along, a dark seam where two meet and the cross joints that cut
// it into drums. `width` is the prism size in metres, `up` the vertical and
// `climb` the height a pixel spans.
void basaltJoints(vec3 plumb, vec3 up, float altitude, float climb, float footprint, float width, float weight,
                  inout vec3 normal, inout vec3 rock, inout float cavity) {
  float seen = weight * (1. - smoothstep(.12 * width, .55 * width, footprint));
  if (seen <= .003) return;
  Joints c = columnJoints(plumb / width, round(materialOrigin / width));
  vec3 facet = c.facet - up * dot(c.facet, up);
  float level = length(facet);
  // Metres to the joint along the ground, whichever way its plane leans.
  float gap = c.edge * width / max(level, .3);
  float seam = 1. - smoothstep(.0, .035 * width + 1.3 * footprint, gap);
  float turned = 1. - smoothstep(.04 * width, .34 * width, gap);
  facet *= sign(dot(facet, normal) + 1e-5) / max(level, .05);
  normal = normalize(normal + seen * (.85 * turned) * (facet - normal * dot(facet, normal)));
  // Drums: each prism breaks across at its own spacing.
  float drums = 1. / (width * (1.3 + 1.9 * c.id)), drum = altitude * drums + 9. * c.id;
  float rift=highlandRegion(up);
  if(rift>.001) drum+=rift*2.6*reliefNoise(vec2(drum*.31,c.id*81.)).x;
  float ring = (1. - smoothstep(.0, .02 + 1.5 * climb * drums, abs(fract(drum) - .5))) * (1. - smoothstep(.1 * width, .5 * width, footprint));
  normal = normalize(normal - up * (.35 * seen * ring));
  rock *= mix(1., (.80 + .40 * c.id) * (1. - .55 * seam) * (1. - .30 * ring), seen);
  rock = mix(rock, rock * vec3(1.45, 1.05, .78), seen * .5 * smoothstep(.72, .95, c.id));
  cavity *= 1. - seen * (.55 * seam + .20 * ring);
}
)GLSL";

// Position of one grid vertex relative to the eye. The tile centre arrives
// already subtracted from the eye in double precision; everything added to
// it here is small, so a vertex beside the camera resolves to micrometres
// instead of the six centimetres of a float at this radius.
inline const std::string globeVertexBody = std::string(R"GLSL(
layout(location=0) in vec3 grid;   // xy in [0,1], z marks skirt vertices
layout(location=1) in vec4 tile;   // lower-left, span, cube face
layout(location=2) in vec4 centre; // tile centre on the datum relative to the eye, cache layer
layout(location=3) in vec4 cube;   // cube-space centre, skirt depth
layout(location=4) in vec4 window; // offset and scale into the cache layer
layout(location=5) in vec4 anchor; // tile centre modulo the detail period
uniform sampler2DArray tileHeight;
uniform float globeR, meshStep;
)GLSL") + faceFrameGLSL + R"GLSL(
struct TileVertex { vec3 rel; vec3 fromCentre; vec2 faceUV; vec3 lookup; float bed; float height; };
vec3 tileLookup(vec2 st) {
  return vec3((window.xy + st * window.z) * (127. / 128.) + .5 / 128., centre.w);
}
// A tile stores several height samples for every mesh interval. Averaging
// the samples a vertex stands for lets a cliff cross the grid at any angle as
// a straight ramp; picking one sample cuts it into teeth. Along a tile edge
// the average runs only along that edge, so neighbours still meet exactly.
float meshHeight() {
  vec2 reach = vec2(greaterThan(grid.xy, vec2(.001))) * vec2(lessThan(grid.xy, vec2(.999))) * (.75 * meshStep);
  float sum = 0.;
  for (int j = -1; j <= 1; ++j)
    for (int i = -1; i <= 1; ++i)
      sum += float((2 - abs(i)) * (2 - abs(j))) * textureLod(tileHeight, tileLookup(grid.xy + vec2(i, j) * reach), 0.).r;
  return sum * (1. / 16.);
}
TileVertex tileVertex() {
  int face = int(tile.w + .5);
  vec3 q = cube.xyz;
  precise vec3 delta = (faceAxisU(face) * (grid.x - .5) + faceAxisV(face) * (grid.y - .5)) * tile.z;
  precise float l2 = dot(q, q), grow = 2. * dot(q, delta) + dot(delta, delta);
  precise float l = sqrt(l2), lp = sqrt(l2 + grow);
  precise vec3 dir = (q + delta) / lp;
  precise vec3 turn = delta / lp - q * (grow / (l * lp * (l + lp)));
  TileVertex v;
  v.faceUV = tile.xy + grid.xy * tile.z;
  v.lookup = tileLookup(grid.xy);
  v.bed = meshHeight();
  precise float y = v.bed;
  if (face == 2) {
    // The surveyed watershed draws its own mesh inside this square.
    vec2 local = v.faceUV * globeR;
    y -= 8. * (1. - smoothstep(15360., 15420., max(abs(local.x), abs(local.y))));
  }
  // A radial skirt covers T-junctions between adjacent quadtree levels.
  precise float h = y - grid.z * cube.w;
  precise vec3 fromCentre = turn * globeR + dir * h;
  precise vec3 rel = centre.xyz + fromCentre;
  v.height = h;
  v.fromCentre = fromCentre;
  v.rel = rel;
  return v;
}
)GLSL";

inline const std::string shellTransitionGLSL =
    unfoldGLSL(field::canopyRangeGLSL) + R"GLSL(
float shellDice(vec2 pixel) {
  return fract(52.9829189*fract(dot(pixel,vec2(.06711056,.00583715))));
}
)GLSL";

inline const std::string globeDepthVertex =
    "#version 460 core\n" + globeVertexBody + R"GLSL(
invariant gl_Position;
uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir;
out vec3 relative;
out vec2 faceUV;
flat out int face;
void main() {
  TileVertex v = tileVertex();
  face = int(tile.w + .5);
  faceUV = v.faceUV;
  relative = v.rel;
  precise vec4 viewPos = vec4(dot(v.rel, rightDir), dot(v.rel, upDir), -dot(v.rel, forwardDir), 1.);
  precise vec4 clipPos = projection * viewPos;
  gl_Position = clipPos;
}
)GLSL";

inline const std::string globeDepthFragment =
    std::string(R"GLSL(#version 460 core
in vec3 relative;
in vec2 faceUV;
flat in int face;
uniform float globeR;
)GLSL") +
    voxelVolumesGLSL + voxelCollarGLSL + R"GLSL(
void main() {
  if (face == 2 && max(abs(faceUV.x), abs(faceUV.y)) * globeR < 15120.) discard;
  if (voxelCount > 0 && clipSculptGround(relative)) discard;
}
)GLSL";

inline const std::string globeVertex =
    "#version 460 core\n" + globeVertexBody + unfoldGLSL(field::fieldNoiseGLSL) + R"GLSL(
invariant gl_Position;
uniform mat4 projection;
uniform vec3 forwardDir, rightDir, upDir;
out vec3 relative, detailPos, lookup;
out vec2 faceUV, ecoSeeds;
out float meshAltitude, meshBed, skirt;
flat out int face;
flat out float lookupPerMetre, lookupPerCell;
void main() {
  TileVertex v = tileVertex();
  face = int(tile.w + .5);
  skirt = grid.z;
  lookupPerMetre = window.z / (128. * window.w);
  lookupPerCell = meshStep * window.z * (127. / 128.);
  meshBed = v.bed;
  faceUV = v.faceUV;
  float spacing = meshStep * tile.z * globeR;
  ecoSeeds = vec2(.5);
  if (spacing < 70. && v.bed > -3. && v.bed < 1600.) {
    vec3 dir = normalize(faceOrigin(face) + faceAxisU(face)*faceUV.x + faceAxisV(face)*faceUV.y);
    dvec3 groundPos = dvec3(dir)*double(globeR);
    ecoSeeds += .5*vec2(lnoise(groundPos,167.,spacing,771u),lnoise(groundPos,54.,spacing,1367u));
  }
  lookup = v.lookup;
  meshAltitude = v.height;
  relative = v.rel;
  detailPos = anchor.xyz + v.fromCentre;
  precise vec4 viewPos = vec4(dot(v.rel, rightDir), dot(v.rel, upDir), -dot(v.rel, forwardDir), 1.);
  precise vec4 clipPos = projection * viewPos;
  gl_Position = clipPos;
}
)GLSL";

inline constexpr char sunColorGLSL[] = R"GLSL(
vec3 sunColorAt(vec3 up, float altitude) {
  float cosine = dot(up, sun), horizon = -sqrt(max(0., 2. * max(0., altitude) / WORLD_RADIUS_M));
  return mix(vec3(.94, .50, .29), vec3(1.22, 1.12, .96), smoothstep(-.01, .27, cosine)) * sunTint *
         smoothstep(horizon - .007, horizon + .007, cosine);
}
)GLSL";

// Two light intervals per 12-cell draw block. Shared edges include both
// endpoints.
inline const std::string shellLightSource = std::string(R"GLSL(#version 460 core
layout(local_size_x=9,local_size_y=9) in;
struct Tile {vec4 rect,centre,cube,window,anchor;};
layout(std430,binding=5) readonly buffer Tiles {Tile tiles[];};
layout(binding=0) uniform sampler2DArray tileHeight;
layout(binding=1) uniform sampler2DArray canopyMap;
layout(rgba16f,binding=0) uniform writeonly image2D lightOut;
layout(std430,binding=4) buffer Count {uint count;};
layout(std430,binding=6) readonly buffer Spans {uvec2 span[];};
struct Draw {uint elements,instances,first,base,instance;};
layout(std430,binding=7) writeonly buffer Commands {Draw draws[];};
uniform vec3 rightDir,upDir,forwardDir;
uniform vec2 viewTangent;
// Eye horizon plus the horizon of the highest crown, both over a sphere 200 m
// below sea level.
uniform float horizonReach;
shared uint visibleBlocks;
uniform vec3 sun;
)GLSL") + faceFrameGLSL + skyProbeGLSL + farShadowGLSL +
                                            canopy::sampleGLSL + R"GLSL(
// Include bilinear support in both the child and its displayed ancestor.
bool blockHasCrowns(vec4 region, ivec2 block) {
  vec2 lo=(region.xy+vec2(block)*.25*region.z)*8.;
  vec2 hi=lo+2.*region.z;
  ivec2 a=clamp(ivec2(floor(lo-.5)),ivec2(0),ivec2(7));
  ivec2 b=clamp(ivec2(ceil(hi-.5)),ivec2(0),ivec2(7));
  for(int y=a.y;y<=b.y;++y) for(int x=a.x;x<=b.x;++x)
    if(texelFetch(canopyMap,ivec3(x,y,int(region.w)),4).r>0.) return true;
  return false;
}
void main(){
  int key=int(gl_WorkGroupID.x);
  Tile tile=tiles[key];
  if(tile.window.w==0. && texelFetch(canopyMap,ivec3(0,0,int(tile.centre.w)),7).r==0.) return;
  ivec2 cell=ivec2(gl_LocalInvocationID.xy);
  if(gl_LocalInvocationIndex==0u) visibleBlocks=0u;
  barrier();
  if(all(lessThan(cell,ivec2(4)))) {
    int face=int(tile.rect.w);
    vec2 st=(vec2(cell)+.5)*.25;
    vec2 chart=tile.rect.xy+st*tile.rect.z;
    vec3 up=normalize(faceOrigin(face)+faceAxisU(face)*chart.x+faceAxisV(face)*chart.y);
    // The nursery lives between 4 and 1450 m plus a 64 m crown. The chord
    // overestimates the planar block in all six normalized cube charts.
    vec3 rel=tile.centre.xyz+(up-normalize(tile.cube.xyz))*WORLD_RADIUS_M+up*760.;
    float bound=tile.rect.z*(.708/4.)*601520.+770.;
    float z=dot(rel,forwardDir);
    vec2 side=abs(vec2(dot(rel,rightDir),dot(rel,upDir)));
    float range=length(rel);
    bool visible=range+bound>=7000. && range-bound<=horizonReach && z+bound>0. &&
                 all(lessThanEqual(side,z*viewTangent+bound*sqrt(1.+viewTangent*viewTangent)));
    if(visible && (blockHasCrowns(vec4(tile.window.xyz,tile.centre.w),cell) ||
                   (tile.window.w>0. && blockHasCrowns(tile.anchor,cell))))
      atomicOr(visibleBlocks,1u<<uint(4*cell.y+cell.x));
  }
  barrier();
  // Adjacent retained blocks occupy consecutive index spans. Eight disjoint
  // runs are the worst case, and a completely visible tile needs one draw.
  uint block=gl_LocalInvocationIndex;
  uint starts=visibleBlocks & ~(visibleBlocks<<1u);
  if(block<16u && ((starts>>block)&1u)!=0u) {
    uint end=block;
    while(end<15u && ((visibleBlocks>>(end+1u))&1u)!=0u) ++end;
    uint first=span[block].x, elements=span[end].x+span[end].y-first;
    draws[atomicAdd(count,1u)]=Draw(elements,1u,first,0u,uint(key));
  }
  // A shared corner may belong to any of four retained blocks.
  ivec2 lo=max((cell-1)/2,0), hi=min(cell/2,3);
  uint needed=(1u<<uint(lo.y*4+lo.x))|(1u<<uint(hi.y*4+lo.x))|
              (1u<<uint(lo.y*4+hi.x))|(1u<<uint(hi.y*4+hi.x));
  if((needed & visibleBlocks)==0u) return;
  vec2 st=vec2(cell)/8.;
  vec3 uv=vec3((tile.window.xy+st*tile.window.z)*(127./128.)+.5/128.,tile.centre.w);
  int face=int(tile.rect.w);
  vec2 chart=tile.rect.xy+st*tile.rect.z;
  vec3 up=normalize(faceOrigin(face)+faceAxisU(face)*chart.x+faceAxisV(face)*chart.y);
  float top=textureLod(canopyMap,uv,2.).r;
  if(tile.window.w>0.) {
    vec3 parent=vec3((tile.anchor.xy+st*tile.anchor.z)*(127./128.)+.5/128.,tile.anchor.w);
    top=mix(top,textureLod(canopyMap,parent,1.).r,tile.window.w);
  }
  float h=textureLod(tileHeight,uv,0.).r+top*64.;
  vec3 rel=tile.centre.xyz+(up-normalize(tile.cube.xyz))*WORLD_RADIUS_M+up*h;
  ForestLight stand=forestSampleFrom(rel,up,3);
  vec3 sky=skyIrradiance(up,up,sun)*stand.skyT+stand.bounce;
  float direct=stand.sunT;
  if(dot(up,sun)>-.1) direct*=farShadow(up,h,sun,420.);
  imageStore(lightOut,ivec2(key%32,key/32)*9+cell,vec4(sky,direct));
}
)GLSL";

inline const std::string tileCrownGLSL=R"GLSL(
layout(std430,binding=15) readonly buffer CrownTilePages {uint tileVoxels[];};
layout(std430,binding=16) readonly buffer CrownTileTable {int pageAt[];};
uniform bool tileLive;
uniform ivec2 tileMin;
uniform vec4 tileEast,tileNorth;
// The shell is one instance-free draw per terrain tile. Filter neighboring
// columns across page seams and fade back to the shell outside the chart.
vec4 tileColumn(ivec2 cell) {
  ivec2 tile=cell>>3;
  if(any(lessThan(tile*8,tileMin)) || any(greaterThan(tile*8+8,tileMin+128))) return vec4(0);
  int page=pageAt[(tile.x&15)+16*(tile.y&15)];
  if(page<0) return vec4(0);
  return unpackUnorm4x8(tileVoxels[page*2048+31*64+(cell.y&7)*8+(cell.x&7)]);
}
vec4 tileCrown(vec3 rel){
  if(!tileLive) return vec4(0);
  vec2 xy=(vec2(dot(tileEast.xyz,rel)+tileEast.w,dot(tileNorth.xyz,rel)+tileNorth.w))/128.-.5;
  ivec2 cell=ivec2(floor(xy)); vec2 f=fract(xy);
  return mix(mix(tileColumn(cell),tileColumn(cell+ivec2(1,0)),f.x),
             mix(tileColumn(cell+ivec2(0,1)),tileColumn(cell+ivec2(1)),f.x),f.y);
}
)GLSL";
inline const std::string shellVertex = "#version 460 core\n" + tileCrownGLSL + globeVertexBody + snowGLSL + seasonGridGLSL +
                                       R"GLSL(
layout(binding=1) uniform sampler2DArray canopyMap;
layout(binding=2) uniform sampler2D shellLight;
uniform mat4 projection;
uniform vec3 forwardDir,rightDir,upDir,sun,sunTint;
out vec3 rel,up,lookup,skyLight,sunLight,site;
out float crownHeight;
out vec3 parentUV;
flat out float parentShare;
)GLSL" + std::string(sunColorGLSL) + R"GLSL(
void main() {
  // The terrain filters nine height samples per vertex. Crowns stand on
  // gentle ground and cover any difference, so the skin reads one.
  int face=int(tile.w+.5);
  vec3 q=cube.xyz;
  vec3 delta=(faceAxisU(face)*(grid.x-.5)+faceAxisV(face)*(grid.y-.5))*tile.z;
  float l2=dot(q,q), grow=2.*dot(q,delta)+dot(delta,delta);
  float l=sqrt(l2), lp=sqrt(l2+grow);
  vec3 dir=(q+delta)/lp;
  vec3 turn=delta/lp-q*(grow/(l*lp*(l+lp)));
  vec2 faceUV=tile.xy+grid.xy*tile.z;
  up=normalize(faceOrigin(face)+faceAxisU(face)*faceUV.x+faceAxisV(face)*faceUV.y);
  lookup=tileLookup(grid.xy);
  float bed=textureLod(tileHeight,lookup,0.).r;
  // Planet-fixed position for the crown relief. It depends only on the tile
  // grid, so the pattern stays put as the eye moves.
  site=up*globeR;
  crownHeight=textureLod(canopyMap,lookup,max(0.,log2(meshStep*127.*window.z))).r*64.;
  parentShare=window.w;
  parentUV=vec3((anchor.xy+grid.xy*anchor.z)*(127./128.)+.5/128.,anchor.w);
  if(parentShare>0.) {
    float height=textureLod(canopyMap,parentUV,max(0.,log2(meshStep*127.*anchor.z))).r*64.;
    crownHeight=mix(crownHeight,height,parentShare);
  }
  // Survey floor uses its original height inside the globe mesh inset.
  vec3 baseRel=centre.xyz+turn*globeR+dir*(bed-grid.z*cube.w);
  vec4 proxy=tileCrown(baseRel);
  crownHeight=mix(crownHeight,64.*proxy.r,proxy.g*proxy.a);
  if(snowSupply(bed,standingSnowLine(sampleSeasonGrid(up).climate))>.35) crownHeight=0.;
  float top=bed+crownHeight;
  rel=centre.xyz+turn*globeR+dir*(top-grid.z*cube.w);
  vec2 uv=vec2(gl_BaseInstance%32,gl_BaseInstance/32)*9.+grid.xy*8.+.5;
  vec4 light=textureLod(shellLight,uv/vec2(textureSize(shellLight,0)),0.);
  skyLight=light.rgb;
  sunLight=sunColorAt(up,top)*light.a;
  gl_Position=projection*vec4(dot(rel,rightDir),dot(rel,upDir),-dot(rel,forwardDir),1);
}
)GLSL";

inline const std::string globeCasterVertex =
    "#version 460 core\n" + globeVertexBody + R"GLSL(
uniform mat4 lightVP;
out vec3 rel;void main() { rel=tileVertex().rel;gl_Position = lightVP * vec4(rel, 1.); }
)GLSL";
inline const std::string globeCasterVertexFast =
    "#version 460 core\n" + globeVertexBody + R"GLSL(
uniform mat4 lightVP;
void main() { gl_Position = lightVP * vec4(tileVertex().rel, 1.); }
)GLSL";
inline const std::string cutCasterFragment =
    std::string("#version 460 core\n") + voxelVolumesGLSL +
    "in vec3 rel;void main(){if(voxelCount>0 && voxelSkin(rel))discard;}";
inline constexpr char casterFragment[] = "#version 460 core\nvoid main(){}\n";

// Sun colour, terminator and the three shadow sources for one surface point.
inline const std::string terrainLightGLSL = canopy::sampleGLSL + R"GLSL(
uniform vec3 sun, sunTint;
uniform float cascadeReach;
// Light returned by sunlit leaves around an opening. Sample neighbouring
// receivers in the near cascade to keep this broader than direct sun flecks.
float canopyOpening(vec3 rel,vec3 up,vec3 lightDir) {
  if(csmTexel.w<=0.) return 0.;
  vec3 tangent=normalize(cross(up,abs(up.z)<.9?vec3(0,0,1):vec3(1,0,0)));
  vec3 across=cross(up,tangent);
  vec3 receiver=rel+csmOffset[0]+up*csmTexel.x*2.+lightDir*csmTexel.x*.6;
  float opening=0.;
  for(int k=0;k<6;++k) {
    vec2 offset=csmDisk[k]*2.4;
    vec3 clip=(csmMatrix[0]*vec4(receiver+tangent*offset.x+across*offset.y,1)).xyz;
    if(max(abs(clip.x),abs(clip.y))<.98)
      opening+=texture(csmMap,vec4(.5*clip.xy+.5,0,clip.z));
  }
  return opening/6.;
}
)GLSL" + std::string(sunColorGLSL) + R"GLSL(
// The sky probe keeps a floor of starlight, so ground on the night side is
// never quite black. A mirror must not hand that floor back as if the whole
// sky glowed: between the stars it is dark. Mirror light from the sky fades
// out with the dusk and returns only with lightning.
vec3 nightMirror(vec3 reflected, vec3 up) {
  vec3 base = mix(iblFlash, reflected, smoothstep(-.16, -.08, dot(up, sun)));
  if (nightWeight <= 0.) return base;
  return mix(base, reflected, nightWeight);
}
)GLSL" + std::string(headlampGLSL) + R"GLSL(
// skyAmbient with its mirror share held to what the night sky can give.
vec3 surfaceAmbient(vec3 albedo, vec3 f0, float roughness, vec3 n, vec3 view, vec3 up, float occlusion) {
  float NoV = clamp(dot(n, view), 1e-4, 1.);
  vec2 dfg = textureLod(iblBRDF, vec2(NoV, roughness), 0.).rg;
  vec3 mirror = f0 * dfg.x + dfg.y;
  float specular = clamp(pow(NoV + occlusion, exp2(-16. * roughness - 1.)) - 1. + occlusion, 0., 1.);
  return albedo * (1. - mirror) * skyIrradiance(n, up, sun) * occlusion +
         mirror * nightMirror(skyReflection(reflect(-view, n), up, sun, roughness), up) * specular;
}
float terrainShadow(vec3 rel, vec3 normal, vec3 up, float altitude, out float volumeShare) {
  float covered, start;
  float lit = csmShadow(rel, normal, sun, covered, volumeShare, start);
  // Past the casters each cascade gathered, the height field takes over.
  return lit > .001 ? lit * farShadow(up, altitude, sun, max(start, 420.)) : 0.;
}
float terrainShadow(vec3 rel, vec3 normal, vec3 up, float altitude) {
  float volumeShare;
  float lit = terrainShadow(rel, normal, up, altitude, volumeShare);
  if (volumeShare > 0. && lit > 0.)
    lit *= mix(1., forestSample(rel, normal).sunT, volumeShare);
  return lit;
}
)GLSL";

// Column joints run vertically through the pile. Intersections with an
// irregular Voronoi prism field keep their width on vertical faces. Ramps,
// ledges and the gallery roof cut the prisms obliquely; there the cell
// outline would read as a tiled pavement, so those faces show fractured,
// pitted rock at three unrelated scales instead. The chalk stratum is a
// constant-elevation bed and only shows where a cliff exposes it edge-on.
inline constexpr char shelfBasaltGLSL[] = R"GLSL(
vec2 shelfSeed(ivec2 cell) {
  uvec2 h=uvec2(cell)*uvec2(2246822519u,3266489917u);
  uint a=h.x^h.y; a=(a^(a>>16))*2246822519u;
  a=(a^(a>>13))*3266489917u; a^=a>>16;
  return vec2(a&65535u,a>>16)/65535.;
}
void shelfBasalt(sampler2D grit,sampler2D stoneScan,vec3 origin,vec3 local,float elevation,vec3 up,vec3 dx,vec3 dy,
                 float plumb,float scan,float weight,inout vec3 pigment,inout vec3 n) {
  // Freeze the local vertical across the pixel. Projecting the spherical
  // position on its own tangent would collapse the two coordinates to zero.
  vec3 level=local-up*elevation;
  // Near-vertical faces keep the column joints and the chalk bed. Judge
  // them on the unperturbed surface (plumb is |geometric normal . up|) so
  // bumps on a ramp cannot expose the bed in specks.
  float cliff=1.-smoothstep(.30,.62,plumb);
  // Binary-exact axes put a 1024 m origin on integer cell boundaries.
  const vec3 u=vec3(.875,.375,.3125),v=vec3(-.25,.8125,-.50);
  vec2 base=vec2(dot(origin,u),dot(origin,v));
  vec2 q=vec2(dot(level,u),dot(level,v));
  vec2 drift=mod(base.yx*.023,6.2831853)+q.yx*.023;
  q+=.49*sin(drift*3.+sin(drift))+.028*elevation*vec2(.43,.17);
  vec2 f=fract(q); ivec2 cell=ivec2(base)+ivec2(floor(q));
  float nearD=8.,nextD=8.,shade=.5;
  for(int y=-1;y<=1;++y) for(int x=-1;x<=1;++x) {
    ivec2 k=ivec2(x,y); vec2 seed=shelfSeed(cell+k);
    vec2 delta=vec2(k)+.1+.8*seed-f; float dist=dot(delta,delta);
    if(dist<nearD) {nextD=nearD; nearD=dist; shade=seed.y;}
    else nextD=min(nextD,dist);
  }
  float edge=sqrt(nextD)-sqrt(nearD), flute=(1.-smoothstep(.018,.22,edge))*cliff;
  float filterWeight=1.-smoothstep(.08,.48,max(length(dx),length(dy)));
  float crest=.5+.5*sin(mod(dot(origin,vec3(.39,.67,.21)),6.2831853)+dot(local,vec3(.39,.67,.21)));
  // Keep deep shelf chalk band while avoiding a redundant stripe behind sculpted
  // canyon overhangs around -14 m.
  float seam=abs(elevation+34.5+.07*crest);
  vec2 chart=vec2(q.x+.3125*q.y,.625*q.y+elevation);
  vec2 anchor=vec2(base.x+.3125*base.y,.625*base.y);
  vec2 coarse=chart*.125+fract(anchor*.125);
  vec3 rind=texture(grit,coarse).rgb;
  vec2 splinter=vec2(.75*chart.x+.50*chart.y,-.50*chart.x+.75*chart.y);
  vec2 s0=vec2(.75*anchor.x+.50*anchor.y,-.50*anchor.x+.75*anchor.y);
  vec3 chips=texture(grit,splinter*.53+fract(s0*.53)+.22*rind.rg).rgb;
  float mineral=smoothstep(.24,.66,.38*rind.r+.62*chips.g);
  float chalk=(1.-smoothstep(.14,.25,seam+.13*(.5-mineral)))*(.68+.32*mineral)*smoothstep(.50,.90,cliff);
  float chalkEdge=smoothstep(.16,.24,seam)*(1.-smoothstep(.24,.34,seam))*smoothstep(.50,.90,cliff);
  // Fractures on oblique faces: iso-lines of warped grit at incommensurate
  // scales, projected along the face's own dominant axes so a ramp keeps
  // square texels. Their periods share no lattice, so no cell repeats.
  vec3 wt=pow(abs(n),vec3(4.)); wt/=dot(wt,vec3(1.));
  vec3 sheet=vec3(0.),frA=vec3(0.),frB=vec3(0.);
  for(int i=0;i<3;++i) {
    vec2 pl=i==0?local.yz:i==1?local.zx:local.xy, po=i==0?origin.yz:i==1?origin.zx:origin.xy;
    pl=vec2(.60*pl.x-.80*pl.y,.80*pl.x+.60*pl.y); po=vec2(.60*po.x-.80*po.y,.80*po.x+.60*po.y);
    vec3 sh=texture(grit,pl*.047+fract(po*.047)).rgb;
    vec3 fa=texture(grit,pl*.23+fract(po*.23)+.55*sh.rg).rgb;
    vec3 fb=texture(grit,pl.yx*.71+fract(po.yx*.71)+.31*fa.gb+.4*sh.br).rgb;
    sheet+=wt[i]*sh; frA+=wt[i]*fa; frB+=wt[i]*fb;
  }
  float lineA=1.-smoothstep(.012,.075,abs(frA.g-.5)), lineB=1.-smoothstep(.010,.05,abs(frB.r-.5));
  float pits=smoothstep(.62,.80,chips.b)*smoothstep(.3,.7,frB.g);
  float crevice=max(lineA*smoothstep(.35,.65,sheet.b),.45*lineB*smoothstep(.4,.6,frA.r))*filterWeight*(1.-cliff);
  // Cells tint whole columns on a cliff; oblique faces take a broken tone.
  shade=mix(.18+.64*smoothstep(.2,.8,.55*sheet.g+.45*frA.b),shade,cliff);
  vec3 rock=mix(vec3(.009,.013,.014),vec3(.062,.058,.049),shade)*(.52+.88*scan);
  vec2 cracks=splinter*1.71+fract(s0*1.71)+.36*rind.gb;
  float gritTone=dot(texture(stoneScan,cracks).rgb,vec3(.25,.55,.20));
  float patina=clamp(.25+3.2*gritTone,.30,mix(1.15,1.75,cliff));
  rock*=mix(.36,1.54,mineral)*(.77+.42*rind.b)*patina;
  rock*=(1.-.72*crevice)*(1.-.45*pits*(1.-cliff))*mix(.62,1.,cliff);
  rock*=(1.-.48*chalkEdge);
  rock=mix(rock,vec3(.82,.80,.73)*(.66+.48*mineral),chalk);
  pigment=mix(pigment,rock*(1.-.68*flute*filterWeight),weight);
  float h=weight*filterWeight*(-.14*flute+.025*scan+.031*rind.r+.013*chips.g+.007*patina+.018*chalk
                               -.05*crevice-.018*pits*(1.-cliff)+.03*sheet.r*(1.-cliff));
  vec3 r1=cross(dy,n),r2=cross(n,dx); float det=dot(dx,r1);
  if(abs(det)>1.e-9) n=normalize(abs(det)*n-sign(det)*(dFdx(h)*r1+dFdy(h)*r2));
}
)GLSL";

inline std::string globeFragmentSource(const char *defines = "") {
  return std::string("#version 460 core\n#define WEATHER_USE_SHARED_GRAIN\n#define WEATHER_GROUND_ONLY\n") + defines + R"GLSL(
layout(early_fragment_tests) in;
in vec3 relative, detailPos, lookup;
in vec2 faceUV, ecoSeeds;
in float meshAltitude; // height of the mesh itself: level across a wall the tile samples cannot resolve
in float meshBed;      // the same before the sea and the skirt clip it
in float skirt;        // above zero on the curtain that hangs below a tile edge
flat in int face;
flat in float lookupPerMetre; // distance in the tile's own texture, per metre of ground
flat in float lookupPerCell;  // and per interval of the mesh
layout(location=0) out vec4 color;
uniform float time, globeR, rainWetness, eyeAltitude, uMicroOptics, uMicroPom;
uniform sampler2DArray tileHeight, tileNorm, tileAlbedo, tileParam, provinces;
uniform sampler2D outcropStone, elevation;
uniform vec3 jungleAxis, rippleVector, grovePoolRel;
uniform vec3 ergDivide, ergAlong[2], ergAcross[2];
)GLSL" +
    voxelVolumesGLSL + voxelCollarGLSL + orbitalThermalGLSL + shore_tracks::shoreTracksGLSL + faceFrameGLSL +
    gbuffer::outputs + pbrGLSL + skyProbeGLSL + shadowGLSL + farShadowGLSL +
    terrainLightGLSL +
    material_texture::stochasticGLSL + patchMaterialGLSL + gateShadowGLSL +
    gateMaterialGLSL + oceanGLSL + field::reefLensGLSL + marineLightGLSL + field::abyssMaterialGLSL +
    field::columnSampler + snowGLSL + rockMaterialGLSL + shelfBasaltGLSL + weatheringGLSL +
    shorelineMaterialGLSL + planetWaterGLSL + shorelineStageGLSL + oceanTideGLSL + tides::tideHighGridGLSL + voxelSheetGLSL + seasonGridGLSL +
    shellTransitionGLSL + unfoldGLSL(field::ecologyGLSL) + R"GLSL(
// Curvature is the change of downhill grade over a neighbourhood, positive
// at the foot of a scarp. Fix its physical scale until the tile gets coarser.
float soilCurvature(vec3 at, float uvPerMetre) {
  float stepUV = clamp(10. * uvPerMetre, 1./128., 4./128.);
  vec2 stepX = vec2(stepUV, 0.), stepY = stepX.yx;
  float dx = textureLod(tileNorm, at - vec3(stepX,0), 0.).x - textureLod(tileNorm, at + vec3(stepX,0), 0.).x;
  float dy = textureLod(tileNorm, at - vec3(stepY,0), 0.).y - textureLod(tileNorm, at + vec3(stepY,0), 0.).y;
  return clamp((dx + dy) * min(1., 10. * uvPerMetre / stepUV), -1., 1.);
}
// All registered floor layers use the same random stamp in metre space.
layout(binding=6) uniform sampler2DArray groundScans;
layout(binding=17) uniform sampler2DArray litterRelief;
uniform bool hasLitterRelief;
uniform vec2 reserveExtent;
const float litterScale=.796875, mossScale=1.53125, rockScale=.5;
struct ReliefChart {
  vec3 u,v; vec4 weights;
  vec2 origin,wind;
  float lod,depth,mud,moss;
};
vec4 floorScan(sampler2DArray tex, float layer, Stamps stamps, float scale,
               vec2 dx, vec2 dy, bool normals, bool packedAG) {
  vec4 total=vec4(0);
  for(int i=0;i<3;++i) {
    if(stamps.w[i]<=1e-4) continue;
    Stamp s=stamps.s[i];
    vec4 v=textureGrad(tex,vec3(s.local*scale+s.offset,layer),stampTurn(s.axis,dx*scale),stampTurn(s.axis,dy*scale));
    if(packedAG) v.xy=v.ag;
    total+=stamps.w[i]*stampValue(v,s.axis,normals);
  }
  vec4 mean=textureLod(tex,vec3(.5,.5,layer),16.);
  if(normals) mean.xy=vec2(.5);
  return stampContrast(total,mean,stamps.w);
}
// Sand crests live in wind-aligned patches. Local direction, spacing and
// phase vary. Where two trains meet, crests taper and fork. Return profile
// and windward slope from the same field for parallax and lighting.
float sandHeight(vec2 uv, float lod) {
  vec3 grains=textureLod(grain,uv,lod).rgb;
  return smoothstep(.25,.74,grains.r+.18*(grains.b-.5));
}
// Grain-scale sand relief in the chart plane. Stamped, rotated samples hide
// the tile, and explicit gradients keep the mip continuous across stamps and
// mesh triangles.
vec4 sandGrain(vec2 metres, vec2 origin, float scale, vec2 dx, vec2 dy) {
  Stamps st=materialStamps(metres*scale,origin*scale);
  vec4 sum=vec4(0);
  for(int i=0;i<3;++i) {
    if(st.w[i]<=1e-4) continue;
    Stamp s=st.s[i];
    sum+=st.w[i]*textureGrad(grain,s.local+s.offset,stampTurn(s.axis,dx*scale),stampTurn(s.axis,dy*scale));
  }
  return stampContrast(sum,textureLod(grain,vec2(.5),16.),st.w);
}
vec2 sandCrests(vec2 metres, vec2 origin, vec2 wind, float scale, float lod) {
  Stamps stamps=materialStamps(metres*scale,origin*scale);
  vec2 shape=vec2(0);
  for(int i=0;i<3;++i) {
    if(stamps.w[i]<=1e-4) continue;
    Stamp s=stamps.s[i];
    vec2 crosswind=vec2(-wind.y,wind.x);
    vec2 dir=normalize(wind+.47*s.axis.y*crosswind);
    // Undo the stamp rotation for the prevailing wind. The random origin,
    // heading and wavelength still belong to this patch.
    vec2 p=stampTurn(vec2(s.axis.x,-s.axis.y),s.local+s.offset);
    vec2 uv=vec2(dot(dir,p)*(2.15+.73*s.axis.x),dot(vec2(-dir.y,dir.x),p)*.64);
    float h=sandHeight(uv,lod);
    shape+=stamps.w[i]*vec2(h,(sandHeight(uv+vec2(.025,0),lod)-h)*3.2);
  }
  return shape;
}
// Anti-tiling stochastic wind-aligned erg wave trains. Local phase bends and
// forks within each overlapping patch so ripples stay crisp from 0.3 m to 3 km
// with zero periodic grid repetition.
vec2 ergSandCrests(vec2 metres, vec2 origin, vec2 wind, float wavelength, float footprint) {
  float invPatch = 1. / (18. * wavelength);
  Stamps st = materialStamps(metres * invPatch, origin * invPatch);
  vec2 profile = vec2(0.);
  for (int i = 0; i < 3; ++i) {
    float sw = st.w[i];
    if (sw <= .0001) continue;
    Stamp patchSeed = st.s[i];
    float freq = .76 + .48 * patchSeed.offset.x;
    float resolved = 1. - smoothstep(.11, .34, footprint * freq / wavelength);
    if (resolved <= 0.) continue;
    vec2 p = stampTurn(vec2(patchSeed.axis.x, -patchSeed.axis.y), patchSeed.local) * 18.;
    vec2 dir = normalize(wind + vec2(-wind.y, wind.x) * (.44 * patchSeed.axis.y));
    vec2 dirB = normalize(wind + vec2(-wind.y, wind.x) * (.32 * (patchSeed.offset.x - .5) - .24 * patchSeed.axis.y));
    vec2 warpAt = p * .105 + patchSeed.offset * 81.;
    vec3 warp = growthField(warpAt);
    float crossWarp = growthVal(p * .23 + warpAt.yx + 13.7);
    // Gentle organic domain warping (monotonic along wind so ripples curve naturally
    // without closed marbled swirl loops) + dual incommensurate wave packets.
    float phaseA = 6.2831853 * (dot(p, dir) * freq + .58 * warp.x +
                                .20 * crossWarp + patchSeed.offset.y);
    float phaseB = 6.2831853 * (dot(p, dirB) * (freq * 1.37) + .46 * crossWarp +
                                .22 * warp.y + patchSeed.offset.x * 3.1);
    float sA = sin(phaseA), cA = cos(phaseA);
    float waveA = .5 + .5 * sin(phaseA + .52 * sA);
    float dWaveA = (1. + .52 * cA) * cos(phaseA + .52 * sA);
    float sB = sin(phaseB), cB = cos(phaseB);
    float waveB = .5 + .5 * sin(phaseB + .46 * sB);
    float dWaveB = (1. + .46 * cB) * cos(phaseB + .46 * sB);
    float mixAB = smoothstep(.28, .72, warp.z);
    float wave = mix(waveA, waveB, .42 * mixAB);
    float dWave = mix(dWaveA, dWaveB, .42 * mixAB);
    float packet = smoothstep(.22, .78, .55 * warp.y + .45 * crossWarp);
    profile += sw * resolved * packet * vec2(wave * wave - .375, wave * dWave);
  }
  return profile;
}
// Two nearest independently jittered nuclei define each evaporite polygon seam.
// Returns (edgeDistanceM, outwardNormal.xy, cellMineralHash).
vec4 haliteCell(vec2 metres, vec2 origin, float scale) {
  vec2 base = origin * scale, local = metres * scale + fract(base);
  ivec2 id = ivec2(floor(base)) + ivec2(floor(local));
  vec2 f = fract(local), nearV = vec2(0), nextV = vec2(0);
  float nearest = 8., runnerUp = 9., mineral = 0.;
  for (int j = -1; j <= 1; ++j)
    for (int i = -1; i <= 1; ++i) {
      ivec2 k = ivec2(i, j);
      vec2 seed = shelfSeed(id + k);
      vec2 v = vec2(k) + .14 + .72 * seed - f;
      float dd = dot(v, v);
      if (dd < nearest) {
        runnerUp = nearest;
        nextV = nearV;
        nearest = dd;
        nearV = v;
        mineral = seed.x;
      } else if (dd < runnerUp) {
        runnerUp = dd;
        nextV = v;
      }
    }
  vec2 axis = nearV - nextV;
  float invLen = 1. / max(.001, length(axis));
  return vec4(.5 * (runnerUp - nearest) * invLen / scale, axis * invLen, mineral);
}
vec2 reliefCoords(ReliefChart c, vec3 p) {
  return vec2(dot(p,c.u),dot(p,c.v));
}
float reliefHeight(ReliefChart c, vec2 uv) {
  // Fixed ray footprint: gradients inside a divergent height march are
  // undefined. Keep the physical height field a few mips softer than pigment.
  float sand=0.;
  if(c.weights.z>.001) {
    sand=.12+.79*sandCrests(uv.xy,c.origin,c.wind,.75,c.lod+2.8).x;
  }
  if(c.weights.z>.999) return sand;
  Stamps stamps=materialStamps(uv.xy,c.origin);
  vec4 bed=vec4(0);
  float humus=0., basalt=0.;
  for(int i=0;i<3;++i) {
    float w=stamps.w[i];
    if(w<=.0001) continue;
    Stamp s=stamps.s[i];
    if(c.weights.x>.001) bed+=w*textureLod(grain,s.local*.25+s.offset,c.lod);
    if(c.weights.y>.001) {
      float soft=max(c.lod,-1.);
      if(c.moss<1.) {
        vec3 uvLeaf=vec3(s.local*litterScale+s.offset,0);
        float leaf=textureLod(groundScans,uvLeaf,soft+3.7).a;
        if(hasLitterRelief) leaf=mix(leaf,textureLod(litterRelief,vec3(uvLeaf.xy,1),soft+4.7).r,.68);
        humus+=w*(1.-c.moss)*leaf;
      }
      if(c.moss>0.) {
        float tuft=textureLod(groundScans,vec3(s.local*mossScale+s.offset,1),soft+4.6).a;
        humus+=w*c.moss*(.28+.70*tuft);
      }
    }
    if(c.weights.w>.001) basalt+=w*textureLod(groundScans,vec3(s.local*rockScale+s.offset,2),c.lod+3.).a;
  }
  if(c.weights.y>.999) return humus;
  bed=stampContrast(bed,vec4(.5),stamps.w);
  float pebble=smoothstep(.43,.71,bed.b);
  float root=1.-smoothstep(.018,.11,abs(bed.r-.49));
  float cushion=smoothstep(.31,.69,bed.g);
  float earth=.12+.28*cushion+.38*pebble+.12*root;
  float rut=smoothstep(.015,.14,abs(bed.g-.5));
  earth=mix(earth,.06+.42*rut+.24*cushion+.19*pebble,c.mud);
  return dot(c.weights,vec4(earth,humus,sand,basalt));
}
// March from the top of the layer to the first occupied sample, refine the
// crossing, then march back out toward the sun. Depth is physical metres.
vec3 groundRelief(vec3 position, vec3 base, vec3 view, float range, float footprint,
                  float strength, vec4 weights, float bankDepth, float mud, float mossShare, vec2 wind, inout vec3 normal, inout float lit,
                  out float ridge) {
  ReliefChart c;
  c.u=faceAxisU(face)+.5*faceOrigin(face);
  c.v=faceAxisV(face)-.25*faceOrigin(face);
  c.origin=vec2(dot(materialOrigin,c.u),dot(materialOrigin,c.v));
  c.wind=wind; c.weights=weights;
  c.mud=mud; c.moss=mossShare;
  c.lod=log2(max(.0002,footprint)*64.);
  c.depth=dot(weights,vec4(.085,.070,.036,.065))*strength + min(.12,bankDepth);
  vec2 uv=reliefCoords(c,position);
  float nv=max(0.,dot(view,base));
  vec3 travel=-(view-base*nv)*(c.depth*smoothstep(.035,.25,nv)/max(.25,nv));
  vec2 duv=reliefCoords(c,travel);
  int steps=int(mix(19.,6.,smoothstep(4.,45.,range)));
  float lo=0., hi=0., hHi=0.;
  for(int i=1;i<=steps;++i) {
    hi=float(i)/float(steps);
    hHi=reliefHeight(c,uv+hi*duv);
    if(1.-hi<=hHi) break;
    lo=hi;
  }
  for(int i=0;i<3;++i) {
    float mid=.5*(lo+hi);
    float hm=reliefHeight(c,uv+mid*duv);
    if(1.-mid>hm) lo=mid; else { hi=mid; hHi=hm; }
  }
  vec2 hit=uv+hi*duv;
  float h=hHi;
  ridge=strength*(2.*h-1.);
  vec3 tx=normalize(cross(base,abs(base.z)<.85?vec3(0,0,1):vec3(1,0,0)));
  vec3 ty=cross(base,tx);
  float stepM=clamp(footprint,.003,.045);
  float hx=reliefHeight(c,hit+reliefCoords(c,tx*stepM))-h;
  float hy=reliefHeight(c,hit+reliefCoords(c,ty*stepM))-h;
  normal=normalize(normal-(tx*hx+ty*hy)*(c.depth/stepM));
  float nl=dot(base,sun);
  if(nl>.018 && lit>.001) {
    float dz=(1.-h)/6., rise=dz*c.depth;
    vec2 stride=reliefCoords(c,(sun-base*nl)*(rise/max(nl,.10)));
    float blocker=0.;
    for(int i=1;i<=6;++i)
      blocker=max(blocker,reliefHeight(c,hit+float(i)*stride)-(h+float(i)*dz));
    lit*=1.-.86*strength*smoothstep(.022,.087,blocker);
  }
  return travel*hi;
}
// One shed leaf or fork of woody litter per jittered cell, including its
// folded blade, tapered midrib and contact shadow. Fade before subpixel.
void forestFloor(vec2 uv, vec2 origin, float footprint, float moss, inout vec3 tint,
                 inout vec2 bend, inout float rough) {
  vec2 grid = uv * 4.;
  ivec2 cell = ivec2(floor(grid)) + ivec2(origin*4.);
  uint h=stampHash(uvec2(cell));
  if((h&3u)==0u) return;
  vec3 random=vec3(uvec3(h>>2,h>>12,h>>22)&1023u)/1023.;
  vec2 center = .36 + .28 * random.xy;
  vec2 p = fract(grid) - center;
  float yaw = random.z * 6.2831853;
  vec2 axis = vec2(cos(yaw),sin(yaw)), across = vec2(-axis.y,axis.x);
  float u = dot(p,axis), v = dot(p,across) + .16*u*u;
  float width = max(0.,1.-abs(u)*3.) * (.07 + .07*random.x);
  float aa = clamp(footprint*2.,.012,.16);
  float leaf = (1.-smoothstep(-aa,aa,abs(v)-width)) * (1.-smoothstep(.28,.34,abs(u)));
  float twig = (1.-smoothstep(.009,.018+aa,abs(v+.038*sin(9.*u)))) * (1.-smoothstep(.28,.38,abs(u)));
  float resolved = 1.-smoothstep(.02,.13,footprint);
  float blade = leaf*resolved*(1.-.62*moss);
  float vein = 1.-smoothstep(.004,.014+aa,abs(v));
  tint = mix(tint,mix(vec3(.095,.044,.014),vec3(.36,.206,.068),random.y) *
             (.83+.19*vein+.19*smoothstep(-.02,.025,v)),blade);
  tint = mix(tint,vec3(.108,.058,.024),twig*resolved*.76);
  bend += across * blade * (.24*sign(v) + .13*vein);
  rough = mix(rough,.66+.22*random.x,blade);
}
// Height through a cubic B-spline of the tile's samples. Contours drawn from
// it, such as a shoreline or a bedding plane on a wall, run smooth where a
// bilinear patch would kink at every sample.
float smoothBed(vec3 at) {
  vec2 size = vec2(textureSize(tileHeight, 0).xy), tc = at.xy * size - .5, f = fract(tc);
  tc -= f;
  vec2 f2 = f * f, f3 = f2 * f;
  vec2 w0 = (1. - 3. * f + 3. * f2 - f3) / 6., w1 = (4. - 6. * f2 + 3. * f3) / 6.,
       w2 = (1. + 3. * f + 3. * f2 - 3. * f3) / 6., w3 = f3 / 6.;
  vec2 s0 = w0 + w1, s1 = w2 + w3;
  vec2 lo = (tc - .5 + w1 / s0) / size, hi = (tc + 1.5 + w3 / s1) / size;
  return mix(mix(textureLod(tileHeight, vec3(hi.x, hi.y, at.z), 0.).r, textureLod(tileHeight, vec3(lo.x, hi.y, at.z), 0.).r, s0.x),
             mix(textureLod(tileHeight, vec3(hi.x, lo.y, at.z), 0.).r, textureLod(tileHeight, vec3(lo.x, lo.y, at.z), 0.).r, s0.x), s0.y);
}
// Mirror facets of sand grains and snow crystals. Each cell holds one grain
// at its own random seat; it lights when its random tilt lines the facet up
// between the eye and the star. A lit grain is a point, never the whole cell:
// whole cells read as a lattice of identical parallelograms at grazing view.
float glints(vec3 pos, vec3 n, vec3 halfway, float pixel) {
  // Irrational orthonormal basis breaks world-axis alignment and double
  // precision keeps the rotated lattice stable across 1024 m origins.
  const dmat3 rot=dmat3(
      0.730772180lf, 0.510750461lf, -0.452886285lf,
     -0.112688817lf, 0.744612310lf,  0.657916209lf,
      0.673255710lf,-0.429751643lf,  0.601697826lf);
  dvec3 rotOrigin=rot*dvec3(materialOrigin);
  vec3 rotPos=vec3(rot*dvec3(pos));
  vec3 rotN=vec3(rot*dvec3(n));
  float level=log2(max(1.,pixel*512.));
  float cell=exp2(floor(level))/512.;
  float blend=smoothstep(0.,1.,fract(level)), sum=0.;
  for (int octave=0;octave<2;++octave) {
    dvec3 total=(rotOrigin+dvec3(rotPos))/double(cell);
    dvec3 fl=floor(total);
    ivec3 id=ivec3(mod(fl,65536.lf));
    vec3 frac=vec3(total-fl);
    uint h=stampHash(uvec2(id.xy)^uvec2(uint(id.z)*2654435761u));
    vec3 tilt=vec3(uvec3(h,h>>10,h>>20)&1023u)/1023.-.5;
    uint g=stampHash(uvec2(h,h^0x9e3779b9u));
    // Keep the grain seat inside [0.30, 0.70] and radius <= 0.28 so the
    // lit disc never clips against a cube cell wall.
    vec3 seat=.30+.40*vec3(uvec3(g,g>>10,g>>20)&1023u)/1023.;
    vec3 offset=frac-seat;
    offset-=rotN*dot(offset,rotN);
    float grain=1.-smoothstep(.16,.28,length(offset));
    float aim=dot(normalize(n+.55*tilt),halfway);
    sum+=(octave==0 ? 1.-blend : blend)*grain*smoothstep(.9966,.9996,aim)*step(.12,tilt.z);
    cell*=2.;
  }
  return 3.4*sum;
}
// Close-range (< 3.8 m) band-limited micro-glints for sunlit quartz sand,
// crystalline halite salt, snow needles, and wet mica flecks on damp rock/mud.
// Pure FP32 irrational orthonormal basis wrapped on 256 m power-of-2 tiles
// (seamless across 1024 m material origins, zero FP64 stall, zero moire).
vec3 microGlintRGB(vec3 pos, vec3 n, vec3 halfway, float pixel, float saltMask, float wetMica) {
  const mat3 rot2=mat3(
      -0.4832194,  0.7618421,  0.4314100,
       0.8419284,  0.2951039,  0.4517412,
       0.2169459,  0.5781924, -0.7865291);
  vec3 wrapped=mod(materialOrigin,256.)+pos;
  vec3 rotPos=rot2*wrapped;
  vec3 rotN=rot2*n;
  float cell=exp2(floor(log2(max(1.,pixel*960.))))/960.;
  vec3 total=rotPos/cell;
  vec3 fl=floor(total);
  ivec3 id=ivec3(fl);
  vec3 frac=total-fl;
  uint h=stampHash(uvec2(id.xy)^uvec2(uint(id.z)*2246822519u+0x9e3779b9u));
  vec3 tilt=vec3(uvec3(h,h>>10,h>>20)&1023u)/1023.-.5;
  uint g=stampHash(uvec2(h^0x85ebca6bu,h*3266489917u));
  vec3 seat=.28+.44*vec3(uvec3(g,g>>10,g>>20)&1023u)/1023.;
  vec3 offset=frac-seat;
  offset-=rotN*dot(offset,rotN);
  float grain=1.-smoothstep(.12,.25,length(offset));
  float aim=dot(normalize(n+.62*tilt),halfway);
  float hit=grain*smoothstep(.9950,.9993,aim)*step(.14,tilt.z);
  float hue=float((g>>24)&255u)/255.;
  vec3 prism=mix(vec3(1.08,.96,.84),vec3(.88,1.00,1.14),hue);
  vec3 chroma=mix(vec3(1.),prism,clamp(.45*saltMask+.65*wetMica+.25,0.,1.));
  return 3.1*hit*chroma;
}
// Estevez & Kulla (2017) Charlie sheen NDF for close-range velvet moss & bark fuzz.
float microCharlieD(float rough, float NoH) {
  float invR=1./max(rough,.08);
  float sin2h=max(1.-NoH*NoH,.0078125);
  return (2.+invR)*pow(sin2h,invR*.5)/(2.*PI);
}
// Aperiodic close-range micro-meniscus value noise for wet thin-film roughness breakup.
float microMeniscus(vec3 pos, float footprint) {
  float band=1.-smoothstep(.003,.032,footprint);
  if (band<=.005) return .5;
  const mat3 rM=mat3(.78,-.46,.42,.58,.72,-.38,-.12,.52,.84);
  vec3 q=(rM*pos)*19.;
  float n1=reliefVal(vec2(q.x+q.z*.63,q.y-q.x*.47));
  float n2=reliefVal(vec2(q.z*2.3-q.y*.71,q.x*1.9+q.z*.55)+13.7);
  return mix(.5,.62*n1+.38*n2,band);
}
#ifndef GLOBE_ORBIT
// Stage 2A: Close-range (< 6.0 m) pure-ALU Procedural Parallax Occlusion Mapping
// (POM) & micro-relief (+0 extra fragment samplers, zero tiling).
// Smoothly fades out across 3.5 m - 6.0 m and early-outs completely beyond 6.0 m.
const float kPmFadeStart = 3.5;
const float kPmFadeEnd   = 6.0;
const mat2 kPmRot1 = mat2(.81915, -.57358, .57358, .81915);
const mat2 kPmRot2 = mat2(.42262,  .90631, -.90631, .42262);

float microPomFade(float distM) {
  return 1. - smoothstep(kPmFadeStart, kPmFadeEnd, distM);
}

vec2 pmHash2(ivec2 cell) {
  uint h = stampHash(uvec2(cell) ^ uvec2(0x632be59bu, 0x9e3779b9u));
  return vec2(float(h & 1023u), float((h >> 10u) & 1023u)) * (1. / 1023.);
}

// Fast C1 value noise for raymarch/shadow height taps; C2 quintic for micro-normals.
float pmValC1(ivec2 oCell, vec2 p) {
  vec2 fl = floor(p);
  ivec2 i = oCell + ivec2(fl);
  vec2 f = p - fl;
  vec2 u = f * f * (3. - 2. * f);
  const uint zH = 0x51a7c391u;
  float a = float(stampHash(uvec2(i) ^ uvec2(zH)) & 1023u) * (1. / 1023.);
  float b = float(stampHash(uvec2(i + ivec2(1, 0)) ^ uvec2(zH)) & 1023u) * (1. / 1023.);
  float c = float(stampHash(uvec2(i + ivec2(0, 1)) ^ uvec2(zH)) & 1023u) * (1. / 1023.);
  float e = float(stampHash(uvec2(i + ivec2(1, 1)) ^ uvec2(zH)) & 1023u) * (1. / 1023.);
  return mix(mix(a, b, u.x), mix(c, e, u.x), u.y);
}

// Quintic C2 value noise with integer origin split (full-rate FP32, sub-mm stable).
float pmVal(ivec2 oCell, vec2 p) {
  vec2 fl = floor(p);
  ivec2 i = oCell + ivec2(fl);
  vec2 f = p - fl;
  vec2 u = f * f * f * (f * (f * 6. - 15.) + 10.);
  const uint zH = 0x51a7c391u;
  float a = float(stampHash(uvec2(i) ^ uvec2(zH)) & 1023u) * (1. / 1023.);
  float b = float(stampHash(uvec2(i + ivec2(1, 0)) ^ uvec2(zH)) & 1023u) * (1. / 1023.);
  float c = float(stampHash(uvec2(i + ivec2(0, 1)) ^ uvec2(zH)) & 1023u) * (1. / 1023.);
  float e = float(stampHash(uvec2(i + ivec2(1, 1)) ^ uvec2(zH)) & 1023u) * (1. / 1023.);
  return mix(mix(a, b, u.x), mix(c, e, u.x), u.y);
}

// Irregular jittered Voronoi distance for evaporite mud-cracks & river pebbles.
// Single-hash per cell for minimal register & ALU overhead.
vec3 pmVoronoi(ivec2 oCell, vec2 p) {
  vec2 fl = floor(p);
  ivec2 base = oCell + ivec2(fl);
  vec2 f = p - fl;
  float nearest = 8., runnerUp = 9., hMin = .5;
  vec2 nearV = vec2(0.), nextV = vec2(0.);
  for (int j = -1; j <= 1; ++j) {
    for (int i = -1; i <= 1; ++i) {
      ivec2 k = ivec2(i, j);
      vec2 jh = pmHash2(base + k);
      vec2 v = vec2(k) + .12 + .76 * jh - f;
      float dd = dot(v, v);
      if (dd < nearest) {
        runnerUp = nearest;
        nextV = nearV;
        nearest = dd;
        nearV = v;
        hMin = jh.x;
      } else if (dd < runnerUp) {
        runnerUp = dd;
        nextV = v;
      }
    }
  }
  vec2 axis = nearV - nextV;
  float invL = 1. / max(.001, length(axis));
  return vec3(.5 * (runnerUp - nearest) * invL, sqrt(nearest), hMin);
}

// 48-bit FP32 double-float split for rotated world coordinates across 1024 m origins.
void pmSplitRot(vec2 originM, vec2 localM, mat2 R, float scale, out ivec2 oCell, out vec2 lPos) {
  vec2 r0 = vec2(R[0][0], R[1][0]) * scale;
  vec2 r1 = vec2(R[0][1], R[1][1]) * scale;
  vec2 p0 = originM * r0, e0 = fma(originM, r0, -p0);
  vec2 s0 = dfTwoSum(p0.x, p0.y);
  vec2 p1 = originM * r1, e1 = fma(originM, r1, -p1);
  vec2 s1 = dfTwoSum(p1.x, p1.y);
  vec2 oHi = vec2(s0.x, s1.x);
  vec2 oLo = vec2(s0.y + e0.x + e0.y, s1.y + e1.x + e1.y);
  oCell = ivec2(floor(oHi));
  lPos = (R * localM) * scale + (fract(oHi) + oLo);
}

struct PmCtx {
  vec4 weights; // x=sand, y=salt, z=riparian, w=forest
  vec2 wind2D;
  float mossAmt, wetness, wMid, wFine, wMicro;
  ivec2 oR1, oR2, oW;
  vec2 lR1, lR2, lW;
  // Pre-evaluated slow domain warps & packets (constant across the ~2 cm POM shift!).
  vec2 warp1, warp2;
  float pkt, forkMix, sandBend, saltWarp3x, saltWarp3y, pocket, hummock;
  // Northern woodland share of the forest floor, and how much of its crumb
  // and fibre relief a pixel of this size can still show.
  float humus, wCrumb, wFibre;
};

struct PmSample {
  float h, ao, fissure, rim, meniscus, peb, pebHash, crest, mossMicro, grainFine;
};

// Woodland humus from a hand's height: round soil crumbs with damp shade between
// them, a crumbly grain on them, and needles and leaf stalks lying across. Every part
// is hashed from integer cells of the split world coordinate, so nothing
// repeats, and none of it reads a texture.
struct PmHumus {
  float mm;      // relief above the duff, millimetres
  vec2 slope;    // its slope along the POM axes, metres per metre
  float crevice; // 1 in the gap between crumbs
  float crumb;   // 1 on top of a crumb
  float fibre;   // 1 on a needle or stalk
  float tone;    // hash of the crumb or fibre under the pixel
};

// Rounded crumbs, one to a hashed cell, each its own size and shape, a fifth of the
// cells left bare. x: 1 on the crown of the crumb over the point, 0 at its rim
// and negative beyond it, yz: its gradient per cell, w: the hash of the crumb.
vec4 pmCrumb(ivec2 oCell, vec2 p) {
  vec2 fl = floor(p);
  ivec2 base = oCell + ivec2(fl);
  vec2 f = p - fl;
  vec4 best = vec4(-8., 0., 0., .5);
  for (int j = -1; j <= 1; ++j) {
    for (int i = -1; i <= 1; ++i) {
      ivec2 k = ivec2(i, j);
      vec2 jh = pmHash2(base + k);
      float pick = fract(jh.x * 5.37 + jh.y * 9.13);
      if (pick < .2) continue;
      float inv = 1. / (.30 + .30 * fract(pick * 7.31));
      inv *= inv;
      // Longer one way than the other, at its own angle.
      vec2 along = normalize(vec2(fract(pick * 13.7), fract(pick * 29.3)) - .4993);
      float squash = 1. / (.58 + .42 * fract(pick * 23.1));
      vec2 v = f - vec2(k) - (.10 + .80 * jh);
      vec2 q = vec2(dot(v, along), (v.y * along.x - v.x * along.y) * squash);
      float m = 1. - dot(q, q) * inv;
      if (m > best.x)
        best = vec4(m, -2. * inv * (along * q.x + vec2(-along.y, along.x) * (q.y * squash)), pick);
    }
  }
  return best;
}

// One straight piece per hashed cell, at any angle, a share `keep` of the
// cells filled. x: 1 on the spine falling to 0 at half a width, yz: its
// gradient per cell, w: the hash of the piece.
vec4 pmNeedles(ivec2 oCell, vec2 p, float halfWidth, float keep) {
  vec2 fl = floor(p);
  ivec2 base = oCell + ivec2(fl);
  vec2 f = p - fl;
  float inv = 1. / (halfWidth * halfWidth);
  vec4 best = vec4(0.);
  for (int j = -1; j <= 1; ++j) {
    for (int i = -1; i <= 1; ++i) {
      ivec2 k = ivec2(i, j);
      uint h = stampHash(uvec2(base + k) ^ uvec2(0x2f6b1d35u, 0x7a3c9e11u));
      vec3 r = vec3(float(h & 1023u), float((h >> 10u) & 1023u), float((h >> 20u) & 1023u)) * (1. / 1023.);
      if (r.z > keep) continue;
      uint h2 = h * 0x9e3779b1u;
      vec2 dir = normalize(vec2(float(h2 >> 22u), float((h2 >> 12u) & 1023u)) * (1. / 1023.) - .4993);
      float halfLen = .40 + .55 * r.z / keep;
      vec2 pa = f - vec2(k) - r.xy;
      vec2 q = pa - dir * clamp(dot(pa, dir), -halfLen, halfLen);
      float m = 1. - dot(q, q) * inv;
      if (m > best.x) best = vec4(m, -2. * inv * q, fract(r.x * 5.3 + r.y * 3.7));
    }
  }
  return best;
}

PmHumus pmHumus(PmCtx ctx, vec2 r1, vec2 r2) {
  PmHumus s = PmHumus(0., vec2(0.), 0., 0., 0., .5);
  vec2 g1 = vec2(0.), g2 = vec2(0.);
  if (ctx.wCrumb > .003) {
    // Crumbs 4-10 mm across. The slow warps shear the cells so no row shows.
    vec4 c = pmCrumb(ctx.oR1 * 118, r1 * 118. + vec2(9.5 * ctx.warp2.y, -7.5 * ctx.warp1.y));
    // A dome as tall as a quarter of its width, 0.7-2.4 mm.
    float tall = 3.2 * (.30 + .30 * fract(c.w * 7.31)) * (.75 + .5 * fract(c.w * 3.17)) * ctx.wCrumb;
    s.mm += tall * max(c.x, 0.);
    if (c.x > 0.) g1 += (tall * 118. * .001) * c.yz;
    // Damp shade in the gaps between crumbs, lifting again on open duff.
    s.crevice = (1. - smoothstep(-.05, .12, c.x)) * (1. - smoothstep(.25, 1.8, -c.x)) * ctx.wCrumb;
    s.crumb = smoothstep(.04, .34, c.x) * ctx.wCrumb;
    s.tone = fract(c.w * 11.3);
  }
  if (ctx.wFibre > .003) {
    // Crumbly grain, 3 mm.
    vec2 pG = r2 * 340.;
    vec2 flG = floor(pG);
    vec3 n = reliefCell(ctx.oR2 * 340 + ivec2(flG), pG - flG);
    float t = n.x * 2. - 1.;
    s.mm += .42 * ctx.wFibre * (1. - abs(t));
    g2 -= (.42 * ctx.wFibre * sign(t) * 2. * 340. * .001) * n.yz;
    // Needles 1 mm wide and 2-4 cm long; stalks 1.6 mm wide and 3-7 cm long.
    vec4 nA = pmNeedles(ctx.oR1 * 45, r1 * 45. + vec2(3.1, 7.7), .024, .78);
    vec4 nB = pmNeedles(ctx.oR2 * 28, r2 * 28. + vec2(-5.4, 2.9), .023, .55);
    s.mm += ctx.wFibre * (.45 * nA.x + .80 * nB.x);
    g1 += (ctx.wFibre * .45 * 45. * .001) * nA.yz;
    g2 += (ctx.wFibre * .80 * 28. * .001) * nB.yz;
    float lying = max(nA.x, nB.x);
    s.fibre = ctx.wFibre * smoothstep(0., .30, lying);
    if (lying > 0.) s.tone = nB.x > nA.x ? .5 + .5 * nB.w : .5 * nA.w;
    s.crevice *= 1. - s.fibre;
    s.crumb *= 1. - s.fibre;
  }
  s.slope = transpose(kPmRot1) * g1 + transpose(kPmRot2) * g2;
  return s;
}

// Organic bifurcating aeolian sand ripples via complex-phasor superposition of two
// sinuous, wind-meandering wave trains (smooth Y-junction forks & pinch-outs, zero corduroy).
vec2 pmSandRipple(PmCtx ctx, vec2 duv) {
  vec2 wPos = ctx.lW + duv;
  // Multi-scale sinuous crest meander + organic wobble (constant tile-anchored coords, zero moire).
  float bendA = 1.05 * ctx.sandBend + .44 * ctx.warp1.x + .14 * ctx.warp2.x;
  float bendB = -.88 * ctx.sandBend + .38 * ctx.warp1.y - .15 * ctx.warp2.y;
  // Integer wavevectors (3,9) & (-2,11) (~10.5 cm & ~8.9 cm, ~29 deg spread) stay seamless across 1024 m origins.
  float phA = 6.2831853 * (3. * wPos.x + 9. * wPos.y + bendA);
  float phB = 6.2831853 * (-2. * wPos.x + 11. * wPos.y + bendB);
  float wA = .22 + .78 * ctx.forkMix;
  float wB = .22 + .78 * (1. - ctx.forkMix);
  vec2 z = wA * vec2(cos(phA), sin(phA)) + wB * vec2(cos(phB), sin(phB));
  float amp = length(z);
  vec2 uz = z / max(amp, 1e-4);
  // Smooth asymmetric stoss/lee profile with zero atan branch cut: sin(ph + 0.52*sin(ph)).
  float skew = .52 * uz.y;
  float asym = uz.y * cos(skew) + uz.x * sin(skew);
  float env = smoothstep(.16, .82, amp) * ctx.pkt;
  return vec2(.5 + .5 * asym * env, clamp((.5 + .5 * asym) * env, 0., 1.));
}

// Ultra-lean height-only evaluator for POM linear march, binary refine & shadow taps.
// Zero fine grain octaves and zero redundant slow-warp recomputation -> <= 0.35 ms 1080p!
float pmHeightFast(PmCtx ctx, vec2 duv) {
  vec2 r1 = ctx.lR1 + kPmRot1 * duv;
  vec2 r2 = ctx.lR2 + kPmRot2 * duv;
  float totalH = 0.;
#ifndef GLOBE_NO_DESERT
  if (ctx.weights.x > .001) {
    float rip = pmSandRipple(ctx, duv).x;
    totalH += ctx.weights.x * clamp(.14 + .74 * rip, 0., 1.);
  }

  if (ctx.weights.y > .001) {
    vec2 saltWarp = .088 * ctx.warp1 + .028 * ctx.warp2 + .011 * vec2(ctx.saltWarp3x, ctx.saltWarp3y);
    vec3 v1 = pmVoronoi(ctx.oR1 * 6, (r1 + saltWarp) * 6.);
    float crack1 = 1. - smoothstep(.014, .112, v1.x);
    float rim1 = smoothstep(.062, .165, v1.x) * (1. - smoothstep(.165, .36, v1.x));
    float subRidge = abs(pmValC1(ctx.oR2 * 13, (r2 + .038 * ctx.warp2) * 13.) - .5) * 2.;
    float crack2 = (1. - smoothstep(.018, .095, subRidge)) * .44 * ctx.wMid * smoothstep(.20, .65, v1.z);
    float fiss = max(crack1, crack2);
    float rim = clamp(rim1 * (1. - fiss), 0., 1.);
    float plateH = .50 + .12 * v1.z + .24 * rim + .09;
    totalH += ctx.weights.y * clamp(mix(plateH, .06, fiss), 0., 1.);
  }
#endif
#ifndef GLOBE_PURE_DESERT
  if (ctx.weights.z > .001) {
    float siltPh = 6.2831853 * ((r1.x + .09 * ctx.warp1.x + .03 * ctx.warp2.x) * 8.);
    float silt = .5 + .5 * sin(siltPh + .35 * sin(siltPh));
    float peb = smoothstep(.52, .85, pmValC1(ctx.oR1 * 24, (r1 + .008 * ctx.warp2.yx) * 24.));
    totalH += ctx.weights.z * clamp(.14 + .46 * silt + .34 * peb * (.32 + .68 * ctx.pocket), 0., 1.);
  }

  if (ctx.weights.w > .001) {
    float c1 = pmValC1(ctx.oR1 * 24, r1 * 24. + vec2(.8 * ctx.warp2.x, -.6 * ctx.warp1.x));
    float ridge = 1. - abs(c1 * 2. - 1.);
    float mW = clamp(ctx.mossAmt + .35 * smoothstep(.45, .80, ctx.hummock), 0., 1.);
    // Woodland humus keeps a shallower swell: its relief is in the crumbs.
    totalH += ctx.weights.w * clamp(.08 + .38 * ctx.hummock + mix(.48, .20, ctx.humus) * mix(ridge * ridge, c1, mW), 0., 1.);
  }
#endif
  return totalH;
}

PmSample pmEval(PmCtx ctx, vec2 duv) {
  PmSample s;
  s.h = 0.; s.ao = 0.; s.fissure = 0.; s.rim = 0.;
  s.meniscus = 0.; s.peb = 0.; s.pebHash = .5; s.crest = 0.;
  s.mossMicro = 0.; s.grainFine = .5;
  vec2 r1 = ctx.lR1 + kPmRot1 * duv;
  vec2 r2 = ctx.lR2 + kPmRot2 * duv;
#ifndef GLOBE_NO_DESERT
  // 1. Desert sand: organic sinuous wind-blown ripples with Y-junctions + tactile quartz grains.
  if (ctx.weights.x > .001) {
    vec2 rPair = pmSandRipple(ctx, duv);
    float gMid = ctx.wMid > 0. ? pmVal(ctx.oR1 * 48, r1 * 48.) : .5;
    float gFine = ctx.wFine > 0. ? pmVal(ctx.oR2 * 140, r2 * 140.) : .5;
    float gMicro = ctx.wMicro > 0. ? pmValC1(ctx.oR1 * 320, r1 * 320. + vec2(3.7, 9.1)) : .5;
    float h = clamp(.12 + .76 * rPair.x +
                    .046 * (gMid - .5) * ctx.wMid + .024 * (gFine - .5) * ctx.wFine +
                    .012 * (gMicro - .5) * ctx.wMicro, 0., 1.);
    s.h += ctx.weights.x * h;
    s.ao += ctx.weights.x * clamp(.70 + .34 * h, .68, 1.06);
    s.crest += ctx.weights.x * rPair.y;
    s.grainFine = mix(s.grainFine, .40 * gMid + .38 * gFine + .22 * gMicro, ctx.weights.x);
  }

  // 2. Desert salt flat: deeply fissured polygonal evaporite mud-cracks + rough crystal crust.
  if (ctx.weights.y > .001) {
    vec2 saltWarp = .088 * ctx.warp1 + .028 * ctx.warp2 + .011 * vec2(ctx.saltWarp3x, ctx.saltWarp3y);
    vec3 v1 = pmVoronoi(ctx.oR1 * 6, (r1 + saltWarp) * 6.);
    float crack1 = 1. - smoothstep(.014, .112, v1.x);
    float rim1 = smoothstep(.062, .165, v1.x) * (1. - smoothstep(.165, .36, v1.x));
    float subRidge = abs(pmVal(ctx.oR2 * 13, (r2 + .038 * ctx.warp2) * 13.) - .5) * 2.;
    float crack2 = (1. - smoothstep(.018, .095, subRidge)) * .44 * ctx.wMid * smoothstep(.20, .65, v1.z);
    float fiss = max(crack1, crack2);
    float rim = clamp(rim1 * (1. - fiss), 0., 1.);
    float cr1 = ctx.wMid > 0. ? abs(pmVal(ctx.oR1 * 42, r1 * 42.) - .5) * 2. : .5;
    float cr2 = ctx.wFine > 0. ? abs(pmVal(ctx.oR2 * 124, r2 * 124.) - .5) * 2. : .5;
    float cr3 = ctx.wMicro > 0. ? pmValC1(ctx.oR1 * 310, r1 * 310.) : .5;
    float plateH = .50 + .12 * v1.z + .24 * rim + .13 * mix(.5, cr1, ctx.wMid) +
                   .065 * mix(.5, cr2, ctx.wFine) + .025 * (cr3 - .5) * ctx.wMicro;
    float h = clamp(mix(plateH, .05 + .06 * cr2, fiss), 0., 1.);
    s.h += ctx.weights.y * h;
    s.ao += ctx.weights.y * clamp(1. - .76 * fiss + .07 * rim - .14 * (1. - cr1) * ctx.wMid, .20, 1.08);
    s.fissure += ctx.weights.y * fiss;
    s.rim += ctx.weights.y * rim;
    s.grainFine = mix(s.grainFine, .45 * cr1 + .35 * cr2 + .20 * cr3, ctx.weights.y);
  }
#endif
#ifndef GLOBE_PURE_DESERT
  // 3. Riparian / Shore: damp silt ripples + recessed wet gravel pockets + glossy meniscus.
  if (ctx.weights.z > .001) {
    float siltPh = 6.2831853 * ((r1.x + .09 * ctx.warp1.x + .03 * ctx.warp2.x) * 8.);
    float silt = .5 + .5 * sin(siltPh + .35 * sin(siltPh));
    float peb = smoothstep(.52, .85, pmValC1(ctx.oR1 * 24, (r1 + .008 * ctx.warp2.yx) * 24.));
    float grit = ctx.wFine > 0. ? pmValC1(ctx.oR2 * 96, r2 * 96.) : .5;
    float h = clamp(.14 + .46 * silt + .34 * peb * (.32 + .68 * ctx.pocket) +
                    .06 * mix(.5, grit, ctx.wFine), 0., 1.);
    float waterThresh = mix(.28, .44, clamp(ctx.wetness, 0., 1.));
    float men = 1. - smoothstep(waterThresh - .08, waterThresh + .05, h);
    s.h += ctx.weights.z * h;
    s.ao += ctx.weights.z * clamp(.56 + .48 * h, .34, 1.06);
    s.meniscus += ctx.weights.z * men;
    s.peb += ctx.weights.z * clamp(peb * (.35 + .65 * ctx.pocket), 0., 1.);
    s.pebHash = mix(s.pebHash, grit, ctx.weights.z);
    s.grainFine = mix(s.grainFine, grit, ctx.weights.z);
  }

  // 4. Woodland / Jungle floor: tangled leaf-humus duff, soil crumbs, rootlets, damp moss relief.
  if (ctx.weights.w > .001) {
    float c1 = pmValC1(ctx.oR1 * 24, r1 * 24. + vec2(.8 * ctx.warp2.x, -.6 * ctx.warp1.x));
    float ridge = 1. - abs(c1 * 2. - 1.);
    float strand = ridge * ridge;
    float mossTuft = pmValC1(ctx.oR2 * 18, r2 * 18.);
    float fineCrumb = ctx.wMid > 0. ? pmValC1(ctx.oR2 * 78, r2 * 78.) : .5;
    float mW = clamp(ctx.mossAmt + .35 * smoothstep(.45, .80, ctx.hummock), 0., 1.);
    float h = clamp(.08 + .34 * ctx.hummock +
                    mix(.36, .15, ctx.humus) * mix(strand, .55 * mossTuft + .45 * c1, mW) +
                    .18 * mix(.5, fineCrumb, ctx.wMid), 0., 1.);
    s.h += ctx.weights.w * h;
    s.ao += ctx.weights.w * clamp(.34 + .74 * smoothstep(.12, .78, h), .32, 1.08);
    s.crest += ctx.weights.w * strand;
    s.mossMicro += ctx.weights.w * mW * smoothstep(.34, .74, mossTuft);
    s.grainFine = mix(s.grainFine, .52 * c1 + .48 * fineCrumb, ctx.weights.w);
  }
#endif
  return s;
}
#endif
void main() {
  vec3 d, tu, tv;
  faceFrame(face, faceUV, d, tu, tv);
  vec2 local = faceUV * globeR;
#ifdef GLOBE_NO_SURVEY
  float patchEdge = 1e9;
#else
  float patchEdge = face == 2 ? max(abs(local.x), abs(local.y)) : 1e9;
#endif
#ifdef GLOBE_NO_COAST
  float bed = patchEdge > 19600. ? meshBed : smoothBed(lookup);
  vec3 pixelX = dFdx(relative), pixelY = dFdy(relative);
  bool tidal = false;
  float tide = 0.;
#else
  // Well clear of the sea the height of the mesh stands in for the tile's.
  // Only a shore, and the seam with the survey, need the smooth contour.
  float bed = meshBed > 30. && patchEdge > 19600. ? meshBed : smoothBed(lookup);
  vec3 pixelX = dFdx(relative), pixelY = dFdy(relative);
  bool tidal = oceanTidalColumn(d);
  float tide = tidal ? tideLevel(d) : 0.;
#endif
#ifdef GLOBE_SEABED_PASS
  if (!(bed < tide)) discard;
#endif
#ifdef GLOBE_LAND_PASS
  if (bed < tide) discard;
#endif
  vec2 lean = texture(tileNorm, lookup).xy;
  vec4 paint = texture(tileAlbedo, lookup), param = texture(tileParam, lookup);
  vec3 normal = normalize(tu * lean.x + tv * lean.y + d * sqrt(max(.02, 1. - dot(lean, lean))));
  vec3 albedo = paint.rgb * paint.rgb;
  float roughness = param.x, fineness = param.y, cavity = param.z, moisture = param.w;
  float range = length(relative);
  vec3 view = -relative / range;
  // Project screen-space view-ray derivatives onto the smooth tile-normal
  // plane so pixel footprints and textureGrad axes stay C0-continuous across
  // coarse terrain triangle edges at grazing close-up range.
  vec3 smoothN = normal;
  vec3 vx = dFdx(view), vy = dFdy(view);
  float vDotN = dot(view, smoothN);
  float smoothCos = (vDotN < 0. ? -1. : 1.) * max(abs(vDotN), .05);
  vec3 smoothPx = range * (view * (dot(vx, smoothN) / smoothCos) - vx);
  vec3 smoothPy = range * (view * (dot(vy, smoothN) / smoothCos) - vy);
  float footprint = max(length(smoothPx), length(smoothPy));
  vec3 position = d * globeR;
  // A tile is a map seen from above. Across a wall it holds one sample at
  // the rim and one at the foot, and the mesh between them is those two
  // stretched down the face. How steep the ground under a pixel really is
  // comes from the mesh itself: the plane of the triangle the pixel shows.
  vec3 faceNormal = cross(pixelX, pixelY);
  float faceArea = dot(faceNormal, faceNormal);
  faceNormal = faceArea > 0. && skirt <= 0. ? faceNormal * inversesqrt(faceArea) : normal;
  if (dot(faceNormal, d) < 0.) faceNormal = -faceNormal;
  float upTile = dot(normal, d), upFace = dot(faceNormal, d), missed = 0.;
  if (upTile - upFace > .10) {
    // A triangle that crosses the brink or the foot of a scarp is steep
    // although the ground at one end of it is level. The tile knows that:
    // one interval of the mesh up or down the fall line its own normal has
    // turned as steep as the triangle. There the tile has resolved the
    // scarp and its normal is the better of the two. It turns smoothly
    // where the mesh is faceted, and it draws the brink as a line, not as
    // the teeth of the triangles along it. Where the tile stays level all
    // along a steep triangle it has missed a wall, and the triangle is
    // right; and a triangle that stands like a wall is always shown as one.
    vec2 fall = vec2(dot(faceNormal, tu), dot(faceNormal, tv));
    fall *= lookupPerCell / max(length(fall), 1e-3);
    vec2 below = textureLod(tileNorm, vec3(lookup.xy + fall, lookup.z), 0.).xy, above = textureLod(tileNorm, vec3(lookup.xy - fall, lookup.z), 0.).xy;
    float upNear = sqrt(max(0., 1. - max(dot(below, below), dot(above, above))));
    missed = max(smoothstep(.10, .30, min(upTile, upNear) - upFace), (1. - smoothstep(.25, .45, upFace)) * smoothstep(.10, .30, upTile - upFace));
    missed *= 1. - .85 * smoothstep(.85, .98, fineness) * smoothstep(.55, .80, upFace);
  }
  float upTrue = mix(upTile, upFace, missed);
  // Loose ground rests at 35 degrees or less. A face that stands steeper
  // than 40 is rock in place, whatever the tile recorded beside it. Only
  // blown sand is given the benefit of the doubt, up to the pitch of the
  // steepest slip face: a dune must not show rock through one triangle.
  float crag = smoothstep(.20, .30, 1. - upTrue - .28 * smoothstep(.80, .96, fineness));
  normal = normalize(mix(normal, faceNormal, missed));
#ifndef GLOBE_LAND_PASS
  if (bed < tide && (tide - bed) > 700. && abyssLamp <= 0. && range > 1000.) {
    storeMaterial(albedo, normal, roughness);
    color = vec4(0., 0., 0., 1.);
    return;
  }
#endif
  float altitude = max(bed, tide);
  float skyVisible = skyVisibility(d, altitude);
  vec3 sunLight = sunColorAt(d, altitude);
  float coastDistM = length(d - vec3(.661295438, .749249692, .036238696)) * 600000.;
  float basaltCoastLight = 1. - smoothstep(2600., 4600., coastDistM);
  if (basaltCoastLight > .01) {
    float sLum = dot(sunLight, vec3(.28, .54, .18));
    sunLight = mix(sunLight, vec3(sLum) * vec3(.84, .94, 1.04), .78 * basaltCoastLight);
  }
  float volumeShare = 0.;
  float lit = dot(sunLight, vec3(1.)) > 0. ? terrainShadow(relative, bed < tide ? d : normal, d, altitude, volumeShare) : 0.;
  vec2 gateLocal = vec2(0);
#ifdef GLOBE_NO_GATE
  bool nearGate = false;
#else
  bool nearGate = dot(d, jungleAxis) > .9995;
  if (nearGate) {
    vec3 offset = position - gateOrigin;
    gateLocal = vec2(dot(offset, gateAlong), dot(offset, gateAcross));
    if (lit > .001)
      lit *= mix(1., smoothstep(.25, 1., gateShade(gateLocal, altitude + 1., sun, 0.)), smoothstep(.0, .06, dot(d, sun)));
  }
#endif

#ifndef GLOBE_LAND_PASS
  if (bed < tide) {
    float lightDepth = tide-bed;
    vec3 stone, bend;
    float relief;
    scanRock(eyeInMaterial + relative, normal, .19, smoothPx, smoothPy, stone, bend, relief);
    float exposed=smoothstep(.015,.34,1.-dot(normal,d));
    vec4 grainsBed=grains(detailPos,.125);
    albedo*=mix(vec3(.72)+.64*grainsBed.rgb, .28+2.3*stone, .24+.72*exposed);
    normal=normalize(normal+(.13+.42*exposed)*bend);
    // The tile resolves the shelf only every few metres. Give the bed the
    // patch, ripple and ledge structure a diver or a pilot sees through
    // clear water: drifting sand sheets and darker rubble or weed between
    // them on the flats, wave-built ripples that fade below the swell
    // base, and bedding ledges and scree where the slope steepens.
    // Scales off the 1/8 lattice break across tile anchors in the detail
    // frame, so they sample the material frame instead.
    vec3 mpos=eyeInMaterial+relative;
    vec4 broad=grains(mpos,1./97.), patchy2=grains(mpos,1./23.);
    float sheets=smoothstep(.36,.64,broad.r*.62+patchy2.g*.38);
    float level=1.-exposed;
    albedo*=mix(1.,mix(.5,1.45,sheets),level*.9)*mix(.8,1.15,patchy2.b);
    // Fine carbonate sand settles between reef heads on the photic shelf.
    float carbonate=level*(1.-smoothstep(22.,34.,lightDepth))*smoothstep(.45,2.,lightDepth);
    vec3 sand=vec3(.53,.43,.27)*(.75+.42*patchy2.g+.17*broad.b);
    albedo=mix(albedo,sand,carbonate*(.40+.47*sheets));
    sheets=max(sheets,.59*carbonate);
    // Ripple crests run across the dominant swell. Noise bends and breaks
    // them so no two trains line up.
#ifndef GLOBE_ORBIT
    float rippleFade=(1.-smoothstep(.06,.28,footprint))*level*(1.-smoothstep(25.,70.,lightDepth))*sheets;
    float megaFade=(1.-smoothstep(.6,2.4,footprint))*level*(1.-smoothstep(40.,140.,lightDepth))*
                   smoothstep(.42,.68,patchy2.r)*sheets;
    if(rippleFade+megaFade>.001) {
      // Phase runs on the material frame, which is continuous across tiles.
      // The detail frame wraps at each tile's anchor, and a heading that
      // varies with noise times its kilometre-scale coordinate drew moire
      // contours over the whole bed. A fixed heading bent by a domain warp
      // in metres keeps the crests sinuous without either artefact.
      vec4 warp=grains(mpos,1./11.), drift=grains(mpos,1./53.);
      // Gentle warps keep the trains directional: long crests that bend,
      // fork and die out rather than knotting into marbled contours.
      // Only the smooth grain channels warp the trains; the speckle channel
      // would jitter the phase into marbled contours.
      vec2 flat2m=vec2(dot(mpos,tu),dot(mpos,tv))+.85*(warp.rg-.5)+7.*(drift.rg-.5);
      vec2 across=normalize(vec2(.83,.56));
      float phase=dot(flat2m,across)*(6.2831853/.85)+3.*drift.b+1.2*warp.r;
      // Wave-built ripples: a long gentle stoss face and a short, steep lee
      // face with a sharp crest line. Crest height wanders with the warp so
      // trains break and fork instead of repeating.
      float skewed=phase+.78*sin(phase);
      float crest=sin(skewed);
      float slope=cos(skewed)*(1.+.78*cos(phase));
      float sharp=pow(.5+.5*crest,3.);
      float height=.45+.55*smoothstep(.3,.7,warp.g);
      // A shorter secondary train crosses at an angle in the troughs.
      vec2 cross2=normalize(vec2(-.38,.93));
      float phase2=dot(flat2m,cross2)*(6.2831853/.31)+13.*drift.r+5.*warp.g;
      float trough=.5-.5*crest;
      float slope2=cos(phase2)*trough*(1.-smoothstep(.02,.09,footprint));
      float mphase=dot(flat2m,vec2(.62,.78))*(6.2831853/7.3)+16.*drift.g+3.*drift.r;
      float mslope=cos(mphase);
      vec2 tilt=across*slope*.60*rippleFade*height+cross2*slope2*.10*rippleFade+
                vec2(.62,.78)*mslope*.07*megaFade;
      normal=normalize(normal-(tu*tilt.x+tv*tilt.y));
      // Lighter, sorted sand on the crests; finer, darker grains in the troughs.
      albedo*=1.+(.44*sharp-.16)*rippleFade*height+.05*sin(mphase)*megaFade;
    }
#endif
    // Strata step down a submerged wall: pale ledges over dark undercuts,
    // with fallen blocks stippled below them.
    if(exposed>.02) {
      vec4 macro=grains(mpos,1./37.);
      float strata=sin(bed*(6.2831853/5.5)+6.*macro.r+2.*macro.g);
      float ledge=smoothstep(.35,.95,strata), undercut=smoothstep(-.2,-.9,strata);
      albedo*=mix(1.,(1.+.38*ledge)*(1.-.45*undercut)*(.78+.44*macro.b),exposed);
      normal=normalize(normal+d*.35*ledge*exposed-(tu*(macro.g-.5)+tv*(macro.a-.5))*.5*exposed);
    }
    float coldLip=canyonShelf(d);
    // Keep vertical faces as fluted shelf basalt while letting the sunlit
    // carbonate sand apron on the canyon slope retain pale sediment & caustics.
    float slopeWall=mix(smoothstep(.12,.43,1.-upTrue),smoothstep(.54,.78,1.-upTrue),coldLip);
    float wall=slopeWall*smoothstep(5.,10.,lightDepth)*(1.-smoothstep(110.,145.,lightDepth));
    wall*=max(coldLip,smoothstep(24.,36.,lightDepth));
#ifndef GLOBE_ORBIT
    if(wall>.001)
      shelfBasalt(grain,outcropStone,materialOrigin,mpos,meshBed,d,pixelX,pixelY,abs(upTrue),relief,wall,albedo,normal);
#endif
    float canyonSand=coldLip*(1.-wall)*smoothstep(2.,7.,lightDepth)*(1.-smoothstep(16.,24.,lightDepth));
    if(canyonSand>.001) {
      vec4 cGrain=grains(mpos,1./5.5);
      float cRip=.5+.5*sin(dot(mpos,tu)*3.8+dot(mpos,tv)*1.4+3.2*cGrain.r);
      vec3 sandTone=mix(vec3(.135,.175,.165),vec3(.248,.288,.268),clamp(.45*relief+.35*cGrain.g+.20*cRip,0.,1.));
      albedo=mix(albedo,sandTone,canyonSand*.90);
    }
    // Brighten shallow sunlit carbonate reef sand into luminous golden-cream
    // rippled seabed so curved caustic webs read cleanly instead of murky navy.
    float reefSand=(1.-coldLip)*(1.-wall)*(1.-basaltCoastLight)*(1.-smoothstep(17.,27.,lightDepth))*smoothstep(.5,2.2,lightDepth);
    if(reefSand>.001) {
      vec3 warmSand=vec3(.68,.62,.44)*(.84+.28*patchy2.g+.14*broad.b);
      albedo=mix(albedo,warmSand,reefSand*.76);
    }
    // The swash band is saturated sand: as dark as the wet strand above it,
    // so the still waterline leaves no seam between the two shadings.
    if (basaltCoastLight > .01) {
      float lumB = dot(albedo, vec3(.2126, .7152, .0722));
      vec3 slateBed = mix(vec3(.072, .084, .092), vec3(.155, .170, .182), clamp(lumB * 2.0, 0., 1.));
      float shallowBed = 1. - smoothstep(10., 24., lightDepth);
      albedo = mix(albedo, slateBed, basaltCoastLight * shallowBed * .96);
    }
    albedo *= mix(.46, 1., smoothstep(.02, .45, lightDepth));
    vec4 column = columnAt(d);
    vec3 light=-refract(-sun,d,1./1.333);
    float diffuse = max(dot(normal,light),0.);
    float focus=1.;
#ifndef GLOBE_ORBIT
    if(lightDepth<45. && footprint<1.2) {
      // The intertidal film has too little focal depth for reef-scale folds.
      // Its two drifting grain samples form the softer reviewed shore caustic.
      float reefShare=tidal?smoothstep(1.5,3.,lightDepth):1.;
      if(reefShare>0.)
        focus=reefLens(materialOrigin,mpos,d,light,lightDepth,time,footprint);
      if(reefShare<1.) {
        vec2 net=vec2(dot(detailPos,tu),dot(detailPos,tv))*(.234375/(1.+lightDepth*.045));
        float crossFold=abs(texture(grain,net+vec2(.021,.013)*time).r-
                            texture(grain,net*1.5-vec2(.017,.024)*time+.4).g);
        float threads=pow(max(0.,1.-7.*crossFold),3.);
        float reach=exp(-lightDepth*.065)*(1.-smoothstep(.25,1.2,footprint));
        focus=mix(mix(1.,.72+1.9*threads,reach),focus,reefShare);
      }
      LiveWater live=liveWater(relative);
      if(live.weight>.01)
        focus*=mix(1.,liveFocus(live,live.cells,lightDepth,max(.3,dot(sun,d)),footprint,1.),live.weight*.44);
    }
#endif
    focus=mix(focus,1.,wall*mix(.68,1.,smoothstep(23.,35.,lightDepth)));
#ifndef GLOBE_ORBIT
    if(canyonSand>.001) {
      // Organic curved sunlit caustic ribbons across the canyon shelf sand slope.
      float crispFocus=reefLens(materialOrigin,mpos,d,light,min(lightDepth,12.),time,min(footprint,.06));
      float web=mix(.38,pow(max(crispFocus,0.),1.48)*.96,.84);
      focus=mix(focus,web,canyonSand*.92);
    }
#endif
    // On a tidal shore the waterline moves across the flats, so the bed at
    // the edge is often under a film only centimetres deep. A film that thin
    // has no focal reach and only shimmers; the net forms below about half a
    // metre. Estuarine silt then scatters the focused light within a few
    // decimetres, leaving the faint, broad shimmer of murky water.
    float silt=0.;
    if(tidal) {
      silt=tideSilt(d);
      // Caustic contrast is the share of the bed light that arrives direct.
      float direct=dot(sunLight*lit,vec3(1))*max(dot(light,d),0.);
      direct/=max(direct+dot(skyIrradiance(d,d,sun),vec3(1))*skyVisible,1e-5);
      float shoal=smoothstep(.04,.60,lightDepth)*mix(1.,.10,silt)*exp(-3.*silt*lightDepth)*direct;
      focus=mix(1.,focus,shoal);
    }
    albedo=smothered(albedo,relative,max(0.,dot(normal,d)));
    vec3 bottom = albedo * (sunLight * lit * diffuse * focus + skyIrradiance(normal,d,sun)*skyVisible);
    // A shadow on a shallow bed is still lit by the bright water around it:
    // forward-scattered sun and the dancing light bounced off nearby sand.
    float photic=1.-smoothstep(18.,45.,lightDepth);
    vec3 shadowBounce=mix(vec3(.32,.48,.44),vec3(.46,.62,.54),reefSand);
    bottom += albedo*sunLight*(1.-lit)*photic*max(dot(normal,d),0.)*
              shadowBounce*(.70+.30*sqrt(max(focus,0.)));
    vec3 radiance = bottom * bandRGB(reefThrough(lightDepth,lightDepth,column));
    if(reefSand>.001) {
      // Shallow tropical carbonate reef chromatic adaptation: recover warm
      // golden-cream sand reflectance and sunlit golden-turquoise caustic crests
      // through clear photic water.
      float causticCrest=clamp((focus-1.10)*.48,0.,1.);
      vec3 warmLift=mix(vec3(2.42,1.38,.92),vec3(2.96,1.66,1.04),causticCrest);
      radiance*=mix(vec3(1.),warmLift,reefSand*(1.-smoothstep(15.,25.,lightDepth)));
    }
    // Suspended clay absorbs blue first. Sunlight reaching the bed crosses
    // the silt along the refracted path; the carrier above veils the view.
    if(silt>0.)
      radiance*=exp(-silt*siltExtinction*lightDepth/max(dot(light,d),.25));
    radiance += albedo*vec3(.86,.98,1.)*workLight(relative);
    radiance += smoothstep(80.,150.,lightDepth)*albedo*(.23+1.3*max(dot(normal,view),0.))/(1.+.012*range*range);
    // A diver's soft fill returns colour within arm's reach, as on the reef.
    float eyeDepth=lightDepth+dot(relative,d);
    radiance += smoothstep(.3,2.,eyeDepth)*(1.-smoothstep(80.,150.,lightDepth))*.68*albedo*vec3(1.,.93,.86)*
                (.30+.70*max(dot(normal,view),0.))/(1.+.018*range*range);
#if !defined(GLOBE_ORBIT) && !defined(GLOBE_NO_ABYSS)
    if (abyssLamp>0. && lightDepth>120.) {
      // Slow fields live in world space. Keep the sub-metre coordinates
      // split at the integer material origin so the plate edges stay put.
      vec3 province=(materialOrigin+mpos)*.09375;
      float sheet=mineralNoise(province);
      vec3 drift=vec3(sheet,mineralNoise(province.yzx+17.),mineralNoise(province.zxy-9.))-.5;
      float gravel=mineralNoise(province*3.+drift);
      vec3 q=mpos+drift*2.4;
      Joints plates=columnJoints(q*.5,materialOrigin*.5);
      // Pelagic fines bury the pillow contacts on level, cool ground.
      float pillow=smoothstep(.55,.85,sheet+.17*gravel)*
                   smoothstep(.21,.67,.65*param.w+.72*exposed+.24*gravel);
      float joint=(1.-smoothstep(.007,.045+.36*footprint,plates.edge))*
                  (1.-smoothstep(.12,.65,footprint));
      float shoulder=smoothstep(.012,.24,plates.edge);
      vec4 flecks=grains(mpos+drift*1.8,.125);
      ivec3 origin=ivec3(materialOrigin);
      float siltClump=mineralNoise(q*4.+.52*drift,origin*4);
      float grainsFine=mix(.5,mineralNoise(q*44.+1.7*siltClump,origin*44),
                           1.-smoothstep(.009,.029,footprint));
      float grainy=clamp(.25*relief+.23*flecks.r+.32*siltClump+.20*grainsFine,0.,1.);
      // Patchy fines collect between darker manganese grains and fecal pellets.
      float pellets=smoothstep(.58,.77,grainsFine+.23*(siltClump-.5));
      vec3 ooze=mix(vec3(.011,.013,.016),vec3(.038,.040,.042),grainy)*
                (.72+.54*siltClump)*mix(1.,.38,pellets);
      vec3 basalt=mix(vec3(.014,.017,.020),vec3(.048,.046,.044),
                      .46*plates.id+.54*grainy)*(.30+.70*shoulder)*(1.-.86*joint);

      // Bacterial felt colonises the warm plate margins. Stretched grain
      // and amber sulphur show through between the ivory colonies.
      vec4 felt=grains(vec3(q.x*4.,q.y,q.z*.5)+3.*flecks.bgr,.25);
      float margin=1.-smoothstep(.045,.32,plates.edge);
      float coverage=.50*gravel+.27*sheet+.16*margin+.17*felt.r;
      float fibre=mineralNoise(q*vec3(5.,42.,36.)+3.1*felt.brg,origin*ivec3(5,42,36));
      float slope=clamp(dot(normal,d),0.,1.);
      float stream=mineralNoise(q*vec3(21.,3.,30.)+vec3(2.2*siltClump,.0,3.*gravel),
                                origin*ivec3(21,3,30));
      float mat=smoothstep(.18,.74,param.w)*smoothstep(.50,.74,coverage+.19*(stream-.5))*
                smoothstep(.40,.90,slope+.29*(gravel-.5));
      float strands=smoothstep(.46,.70,.75*fibre+.25*stream);
      mat*=.45+.55*strands;
      vec3 biofilm=mix(vec3(.38,.26,.065),vec3(.64,.62,.52),
                       smoothstep(.30,.68,.52*fibre+.24*felt.g+.24*gravel));
      vec3 floorPaint=smothered(mix(mix(ooze,basalt,pillow),biofilm,mat),relative,max(0.,dot(normal,d)));
      float height=pillow*(.09*shoulder-.028*joint)+.024*siltClump+.0022*pellets+.0024*grainsFine+.016*mat*strands;
      vec3 N=mineralNormal(normal,relative,height);
      float rough=mix(mix(.72,.34,pillow),.76,mat);
      radiance=mix(radiance,spotSurface(relative,N,floorPaint,rough,vec3(.046)),abyssLamp*smoothstep(120.,150.,lightDepth));
    }
#endif
    storeMaterial(albedo,normal,roughness);
    color = vec4(radiance, 1.);
    return;
  }
#endif

#if defined(GLOBE_ABYSS) || defined(GLOBE_SEABED_PASS)
  storeMaterial(albedo, normal, roughness);
  color = vec4(0., 0., 0., 1.);
  return;
}
#else
  // ---- Land -----------------------------------------------------------
  // The point on the datum below the fragment: anything laid out on it runs
  // plumb up a wall. It and the climb of the mesh across a pixel are taken
  // here, ahead of the branches that use them.
  vec3 materialPos = eyeInMaterial + relative;
  // Drifted sand and level fines far below any snow need none of what
  // follows, and pay for none of it.
  vec4 zone = texture(provinces, vec3((faceUV * .5 + .5) * (384. / 385.) + .5 / 385., float(face)));
#ifdef GLOBE_NO_DESERT
  bool desertDuneSand = false;
#else
  if (zone.b > .55)
    crag = smoothstep(.20, .30, 1. - upTrue - .36 * smoothstep(.78, .96, fineness));
  bool desertDuneSand = zone.b > .55 && crag <= 0. &&
                        (fineness > .82 || (fineness > .52 && albedo.r > albedo.b * 1.42));
#endif
  bool rocky = !desertDuneSand && (crag > 0. || ((fineness < .30 || upTrue < .95) && fineness < .985));
#ifdef GLOBE_PURE_DESERT
  bool hasDrift = rocky || footprint < .03 || (fineness < .999 && footprint < 6.);
  vec3 driftM = hasDrift ? highlandDrift(materialPos, d, footprint) : vec3(0.);
#else
  vec3 driftM = highlandDrift(materialPos,d,footprint);
#endif
  vec3 grainPos = materialPos + driftM;
  vec3 plumb = grainPos - d * meshAltitude;
  float climb = fwidth(meshAltitude);
  SeasonPair season=sampleSeasonGrid(d);
  float localLine=seasonalSnowLine(season.climate);
#ifdef GLOBE_NO_SNOW
  bool snowy = false;
#else
  bool snowy = meshBed > localLine - 1350. || (highlandRegion(d) > .001 && meshBed > 560.);
#endif
  float mesaRock = 0., bankRock = 0., mesaGlow = 0., snow = 0.;
  vec2 lens = vec2(.5);
  if (rocky || snowy) lens = textureLod(grain, plumb.xz * (1. / 128.) + plumb.y * (1. / 128.), log2(max(footprint * 2., 1.))).rg;
  if (rocky) {
#ifdef GLOBE_NO_DESERT
    mesaRock = 0.;
    bankRock = zone.g;
#elif defined(GLOBE_PURE_DESERT)
    mesaRock = 1.;
    bankRock = 0.;
#else
    mesaRock = smoothstep(.25, .75, zone.b);
    bankRock = zone.g * (1. - mesaRock);
#endif
    // On a crag nothing the tile baked is used: not its colour, its shade,
    // its grain nor its damp. Those belong to the ground at the rim and at
    // the foot. The rock is drawn from where the pixel stands.
    vec3 country = mix(vec3(.052, .050, .056), vec3(.420, .300, .236), mesaRock);
    country = mix(country, mix(vec3(.050, .062, .060), vec3(.150, .160, .132), lens.x), bankRock);
    albedo = mix(albedo, country, crag);
    roughness = mix(roughness, .55, crag);
    fineness *= 1. - crag;
    cavity = mix(cavity, 1., crag);
    moisture *= 1. - crag;
  }
#ifndef GLOBE_NO_SNOW
  if (snowy) {
    // Snow is settled here, pixel by pixel, and never read from the tile.
    // It lies where the surface under the pixel is level enough to hold it
    // and high enough to keep it. A wall the tile missed is steep by its
    // own triangle, so a cap stops dead at the rim it sits on and nothing
    // white runs down the face below.
    vec3 windFlat = normalize(rippleVector);
    windFlat -= d * dot(windFlat, d);
    float flurry = texture(grain, grainPos.xz * (1. / 16.) + grainPos.y * (1. / 32.)).b;
    snow = snowCover(meshBed, localLine + (paint.a - .5) / snowLineScale, upTrue, dot(normal, windFlat),
                     (1. - param.z) * (1. - crag), .6 * lens.y + .4 * flurry, smoothstep(3., 40., footprint));
    float lee = dot(normal,windFlat);
    float alpine=highlandRegion(d);
    if(alpine>.001) {
      // Exposed spurs lose their snow downwind into adjacent gullies.
      // Vary the retaining slope across a hillside, even far above the firn line.
      vec3 world=materialOrigin+materialPos;
      vec2 hill=vec2(dot(world,vec3(.69,-.58,.43)),dot(world,vec3(-.25,.38,.89)));
      float basin=reliefVal(hill*.0031);
      float fetch=reliefVal(hill*.011+2.4*basin);
      float scour=smoothstep(.32,.79,.57*basin+.43*fetch-.33*lee);
      // Wind strips whole patches to the ground; level fields keep a full
      // cover. Thinning the cover everywhere instead greys the snowfield and
      // shades the pebbles and grit under every pixel of it.
      float exposed=alpine*scour*(1.-.85*smoothstep(.63,.99,upTrue));
      float tatter=reliefVal(hill*.083+5.3*fetch);
      snow*=1.-smoothstep(.40,.52,exposed+.42*(tatter-.5));
      // Wind-packed snowdrifts bank onto upper rift terrace rims, high alpine
      // bowls above 540 m, and sheltered scree crevices beside high basalt columns.
      float terraceDrift=alpine*smoothstep(540.,860.,meshBed+105.*(basin-.5))
                        *smoothstep(.42,.76,upTrue+.18*max(lee,0.))
                        *smoothstep(.24,.66,.58*basin+.42*fetch+.28*(tatter-.5));
      // Sheltered white snowdrifts tucked in talus hollows on steep 470-620 m flanks.
      float creviceDrift=alpine*smoothstep(470.,518.,meshBed)*(1.-smoothstep(605.,670.,meshBed))
                        *smoothstep(.16,.56,(1.-param.z)+.34*(tatter-.5))
                        *smoothstep(.36,.68,.48*fetch+.52*tatter)*smoothstep(.10,.52,upTrue);
      snow=max(snow,max(terraceDrift*.97,creviceDrift*.96));
    }
    snow = min(max(snowSupply(meshBed,localLine),alpine*smoothstep(465.,840.,meshBed)),snow + .32*max(lee,0.)*snow*(1.-snow));
    float pack = 0.;
    if (snow > .005 || season.climate.y > .006) {
      float wlShelter = smoothstep(.42, .55, abs(d.z)) *
                        (1. - smoothstep(.88, .95, dot(d, highlandAxis)) * smoothstep(.10, .24, zone.a)) *
                        (1. - smoothstep(.46, .62, zone.b)) * smoothstep(6., 22., meshBed) *
                        (1. - smoothstep(1220., 1460., meshBed));
      // Sheltered northern forest floor holds a clean continuous soft winter snow blanket
      // without wind-scoured mud patches or harsh zebra sastrugi streaks (climate.y = snowpackM!).
      float wlBlanket = smoothstep(.006, .038, season.climate.y) * smoothstep(.34, .66, upTrue) * (1. - crag);
      snow = mix(snow, max(snow, wlBlanket * .97), wlShelter);
      if (snow > .005) {
        // Planetary phase of the two rotated drift planes in FP32 double-float:
        // the origin carries the 48-bit part, the local metres stay single.
        const vec3 s1u = vec3(.82, -.34, .46), s1v = vec3(-.41, .28, .87);
        const vec3 s2u = vec3(-.36, .79, .49), s2v = vec3(.85, .44, -.28);
        vec2 o1u = dfDot3(materialOrigin, s1u), o1v = dfDot3(materialOrigin, s1v);
        vec2 o2u = dfDot3(materialOrigin, s2u), o2v = dfDot3(materialOrigin, s2v);
        vec2 sp1Hi, sp1Lo, sp2Hi, sp2Lo;
        dfMul2(vec2(o1u.x, o1v.x), vec2(o1u.y, o1v.y), vec2(.045), sp1Hi, sp1Lo);
        dfMul2(vec2(o2u.x, o2v.x), vec2(o2u.y, o2v.y), vec2(.135), sp2Hi, sp2Lo);
        vec2 l1 = vec2(dot(materialPos, s1u), dot(materialPos, s1v));
        vec2 l2 = vec2(dot(materialPos, s2u), dot(materialPos, s2v));
        float softDrift = .58 + .20 * reliefValDF(sp1Hi, sp1Lo, l1 * .045) +
                          .12 * reliefValDF(sp2Hi, sp2Lo, l2 * .135);
        if (wlShelter < .35) {
          pack = sastrugi(materialPos, d, rippleVector, footprint, snow * (1. - .82 * wlShelter), normal);
          pack = mix(pack, softDrift, wlShelter);
        } else {
          pack = softDrift;
        }
      }
    }
    vec3 snowCol = mix(vec3(.78,.86,.93),vec3(.96,.98,1.0),clamp(pack*1.15,0.,1.));
    // Hanging cobalt-sapphire glacial ice on steep high-altitude alpine bowls (>1100 m).
    float cirqueIce = alpine * smoothstep(1100.,1460.,meshBed) * smoothstep(.22,.64,1.-upTrue)
                    * smoothstep(.22,.68,lens.x+.28*snow);
    snowCol = mix(snowCol, vec3(.20,.64,.88), cirqueIce * .78);
    albedo = mix(albedo, snowCol, snow);
    roughness = mix(roughness, mix(mix(.52,.76,pack), .22, cirqueIce), snow);
    fineness = mix(fineness, 1., snow);
    moisture *= 1. - snow;
  }
#endif
  int weatherKind=fineness>.93?0:1;
  WeatherSample weather=weatheringAt(SurfaceQuery(relative,normal,d,0.,relative,weatherKind,1.-cavity,footprint));
  float deposition=weather.dust;
  float seasonalWet=moisture*(.55+.85*season.climate.z)+.12*season.climate.z*(1.-snow);
  float wetness=clamp(max(max(seasonalWet,weather.wet),rainWetness)*(1.-snow),0.,1.);
  float grit = 1. - smoothstep(.08, .46, fineness);
  float grade = sqrt(max(0., 1.-upTrue*upTrue)) / max(.05,upTrue);
  vec3 soilNormal = normalize(mix(tu*lean.x + tv*lean.y + d*upTile,faceNormal,missed));
  EcoSoil soil = evaluateSoil(d,soilNormal,bed,grade,soilCurvature(lookup,lookupPerMetre),
                             zone.g,zone.b,zone.a,-bed);
  // The canopy and the flora nursery use the same two dispersal wavelengths.
  // Each octave approaches its mean as soon as a pixel covers its seeds.
  float grove = ecoSeeds.x, pockets = ecoSeeds.y;
  soil.moisture=mix(soil.moisture,season.climate.z,.32);
  soil.nutrients=mix(soil.nutrients,season.flora.w,.32);
  EcoBiome eco = evaluateBiome(soil,bed,grade,-bed,zone.b,grove,pockets);
  vec3 surfacePoint=materialPos;
  float ridge=0.;
  bool reserve=patchEdge<19600. || (nearGate && all(lessThan(abs(gateLocal),reserveExtent)));
#ifdef GLOBE_PURE_DESERT
  float forest=0.;
#else
  float forest=reserve?0.:smoothstep(.31,.61,max(zone.g,eco.litter))*
               (1.-smoothstep(.48,.65,zone.b))*smoothstep(3.,9.,bed)*
               (1.-smoothstep(720.,1450.,bed))*smoothstep(.78,.96,upTrue);
#endif
  vec3 chartU=faceAxisU(face)+.5*faceOrigin(face), chartV=faceAxisV(face)-.25*faceOrigin(face);
  vec2 sandWind=normalize(vec2(dot(rippleVector,faceAxisU(face)),dot(rippleVector,faceAxisV(face)))+vec2(.001,0));
  vec2 chartOrigin=vec2(dot(materialOrigin,chartU),dot(materialOrigin,chartV));
  vec3 mossPosition=materialPos+.025*driftM;
  vec2 floorUV=vec2(dot(mossPosition,chartU),dot(mossPosition,chartV));
  vec2 chartDx=vec2(dot(smoothPx,chartU),dot(smoothPx,chartV));
  vec2 chartDy=vec2(dot(smoothPy,chartU),dot(smoothPy,chartV));
#ifdef GLOBE_NO_GATE
  float monsoon=0.;
#else
  float monsoon=smoothstep(.998,.9997,dot(d,jungleAxis))*smoothstep(.30,.55,zone.g)*(1.-snow);
#endif
#ifdef GLOBE_NO_DESERT
  float desert=0., halite=0.;
#else
  float desert=smoothstep(.55,.80,zone.b)*smoothstep(4.,12.,bed)*(1.-snow);
  // Evaporite salt pans carry low baked roughness (.14-.32) and high fineness
  // (.88) on flat interdune troughs (allow 0.28-grade macro salt curbs while
  // blocking steep mesa scarps so straight curb seams never interrupt the crust).
  // Judge the grade on the tile's broad normal. Pressure ridges a few
  // samples wide are steep on the full-resolution normal, and gating on it
  // left thin lenses of dune sand painted across the crust.
  vec2 panLean = textureLod(tileNorm, lookup, 2.5).xy;
  float panUp = sqrt(max(.02, 1. - dot(panLean, panLean)));
  float panGrade = min(grade, sqrt(max(0., 1. - panUp * panUp)) / max(.05, panUp));
  float halite=desert*(1.-smoothstep(.36,.64,param.x))*smoothstep(.64,.85,param.y)*
               (1.-smoothstep(.34,.58,panGrade));
  // A sliver of the bake a metre wide inside an open pan is a pressure
  // ridge, not a sand bank: the crust a few samples around decides.
  vec4 panParam = textureLod(tileParam, lookup, 3.);
  float panInterior = smoothstep(.45, .80, (1.-smoothstep(.36,.64,panParam.x))*smoothstep(.64,.85,panParam.y));
  halite = max(halite, desert*panInterior*(1.-smoothstep(.34,.58,panGrade)));
#endif
  float windward=1.-smoothstep(.34,.48,grade);
  int ergIdx=dot(d,ergDivide)<0.?1:0;
  vec3 ergU=ergAlong[ergIdx], ergV=ergAcross[ergIdx];
  vec2 ergOrigin=vec2(dot(materialOrigin,ergU),dot(materialOrigin,ergV));
  vec2 ergDx=vec2(dot(smoothPx,ergU),dot(smoothPx,ergV));
  vec2 ergDy=vec2(dot(smoothPy,ergU),dot(smoothPy,ergV));
  float mossShare=0., scanStone=0., scanWeight=0.;
#if !defined(GLOBE_ORBIT) && !defined(GLOBE_NO_RELIEF)
  if(range<55. && skirt<=0. && snow<.999) {
    float strength=(1.-smoothstep(38.,55.,range))*(1.-smoothstep(.06,.22,footprint))*
                   (1.-snow)*smoothstep(.05,.5,bed)*smoothstep(.52,.83,upTrue)*
                   (1.-desert);
    if(strength>.001) {
      float sand=smoothstep(.93,1.,fineness)*(1.-forest), stone=(1.-forest)*(1.-sand)*max(crag,soil.bedrock);
      float earth=1.-sand-stone, humus=earth*max(forest,smoothstep(.04,.50,eco.litter));
      float mossPocket=textureLod(grain,floorUV*.046875,0.).g;
      mossShare=forest*smoothstep(.47,.68,mossPocket+.055*deposition+.045*eco.moss);
      scanStone=stone; scanWeight=strength;
      vec4 layers=vec4(earth-humus,humus,sand,stone);
      float mud=smoothstep(.48,.86,soil.moisture+.35*weather.wet)*(1.-soil.scree);
      vec3 shift=groundRelief(materialPos,soilNormal,view,range,footprint,strength,layers,weather.height,mud,mossShare,sandWind,normal,lit,ridge);
      surfacePoint+=shift;
      plumb+=shift;
      grainPos+=shift;
    }
  }
#endif
  // Bedding on bare scarps, read from the height of the mesh itself so that a
  // flow lies level across a wall only a few samples wide: charcoal basalt
  // parted by ironstone in the fold belts, banded evaporite on the mesas.
  float slope = 1. - upTrue, bare = (1. - smoothstep(.02, .30, fineness)) * (1. - snow);
  float wall = 0., mesaWall = 0.;
  if (rocky && (bare > .01 || slope > .05) && snow < .98 && fineness < .985) {
    mesaGlow = mesaRock;
    vec2 sway = vec2(0);
    if (mesaRock < .99) sway = textureLod(grain, plumb.xz * (1. / 1024.) + plumb.y * (1. / 1024.), 2.).rg - .5;
    else sway = (textureLod(grain, plumb.xz * (1. / 640.) + plumb.y * (1. / 640.), 1.5).rg - .5) * .65;
    float level = strataLevel(meshAltitude, mesaRock, lens, sway);
    float pace = climb * mix(1. / 133.3, 1.4 / 23., mesaRock), sharp = 1. - smoothstep(.20, .65, pace), band = fract(level);
    float fine = 1. - smoothstep(.25, .9, pace * 11.);
    vec4 here = vec4(.5);
    float harder = 0.;
#ifndef GLOBE_NO_DESERT
    if (mesaRock > .01 && slope > .08) {
      // A canyon wall descends through its benches faster than a tile can
      // sample them. On a mesa the steepness of the face at large decides
      // what is rock, and a resistant bed holds a wall up to its top.
      vec2 broadLean = textureLod(tileNorm, lookup, 1.5).xy;
      vec3 broad = normalize(tu * broadLean.x + tv * broadLean.y + d * sqrt(max(.02, 1. - dot(broadLean, broadLean))));
      here = mesaColumn(level, fine, harder);
      float steep = mix(1. - dot(broad, d), 1. - upFace, missed);
      mesaWall = mesaRock * smoothstep(.07, .28, steep + .12 * (here.a - .5) * sharp) * (1. - snow) * (1. - smoothstep(.42, .68, fineness));
      normal = normalize(mix(normal, broad, .85 * mesaWall * (1. - missed)));
      slope = mix(slope, steep, mesaRock);
    }
#endif
    wall = max(bare * smoothstep(.10, .42, slope) * (1. - mesaRock), mesaWall);
#ifndef GLOBE_NO_COAST
    if (coastDistM < 1080. && meshAltitude > 1.5 && slope > .10) {
      vec3 cO = vec3(.661295438, .749249692, .036238696);
      vec3 cF = normalize(vec3(.713907594, -.613910182, -.336823747) - cO * dot(vec3(.713907594, -.613910182, -.336823747), cO));
      vec3 cR = normalize(cross(cF, cO));
      float aM = dot(d - cO, cF) * 600000., rM = dot(d - cO, cR) * 600000.;
      float coastRock = (1. - smoothstep(720., 1080., coastDistM)) * (1. - smoothstep(460., 680., aM)) *
                        smoothstep(14., 52., rM) * smoothstep(.10, .32, slope) * (1. - mesaRock);
      wall = max(wall, coastRock * .92);
    }
#endif
    if (wall > .01) {
      float shine, glass;
#ifdef GLOBE_PURE_DESERT
      vec3 strata = vec3(.565, .445, .325);
      shine = .86;
      glass = 0.;
#else
      vec3 strata = basaltStrata(level, pace, lens, shine, glass);
      strata = mix(strata, mix(vec3(.050, .062, .060), vec3(.150, .160, .132), band), bankRock);
#ifndef GLOBE_NO_COAST
      // Sample neighbouring terrain across a kilometre to identify sea-facing
      // basalt bluffs. Inland fold belts retain their own stratigraphy.
      if(meshAltitude<420. && mesaRock<.35) {
        vec3 at=vec3((faceUV*.5+.5)*(384./385.)+.5/385.,float(face));
        float coastBed=min(min(textureOffset(provinces,at,ivec2(1,0)).r,textureOffset(provinces,at,ivec2(-1,0)).r),
                           min(textureOffset(provinces,at,ivec2(0,1)).r,textureOffset(provinces,at,ivec2(0,-1)).r));
        float bluff=(1.-smoothstep(-2.,12.,coastBed))*(1.-smoothstep(280.,420.,meshAltitude));
        if(bluff>.01) coastalBasalt(local,meshAltitude,footprint,bluff,d,strata,normal);
        if(coastDistM < 6500.) {
          // Offshore twin sea stacks, far-left stack, and rear coastal headland ahead of
          // ocean-coast-surf (>400 m forward): cool dark fluted coastal basalt + crisp pale
          // chalk strata bands (NEVER painting stripes on the near-right foreground cliff!).
          vec3 cOrig = vec3(.661295438, .749249692, .036238696);
          vec3 cFwd  = normalize(vec3(.713907594, -.613910182, -.336823747) - cOrig * dot(vec3(.713907594, -.613910182, -.336823747), cOrig));
          float aheadM = dot(d - cOrig, cFwd) * 600000.;
          // Near-right rocky coastal headland beside ocean-coast-surf (rightM > 18 m, aheadM < 680 m):
          // stratified dark volcanic basalt rock ledges & craggy fracture outcrops
          // interleaved with sunlit olive-gold coastal grass bench pockets (no pale stripe!).
          vec3 cRight = normalize(cross(cFwd, cOrig));
          float rightM = dot(d - cOrig, cRight) * 600000.;
          float nearHeadland = (1. - smoothstep(720., 1080., coastDistM)) *
                               (1. - smoothstep(460., 680., aheadM)) *
                               smoothstep(14., 52., rightM) *
                               smoothstep(1.5, 6.0, meshAltitude);
          if(nearHeadland > .01) {
            float wBroad = bankNoise(local * .022 + vec2(3.1, 7.4), 211u) - .5;
            float wMid   = bankNoise(local * .072 + vec2(11.7, 2.9) + wBroad * 1.8, 389u) - .5;
            float wFine  = bankNoise(local * .240 + vec2(5.3, 14.1) + wMid * 1.4, 643u) - .5;
            // Bold tilted irregular volcanic basalt strata steps (3-5 m beds with deep dark undercuts).
            float bedCoord = meshAltitude * .26 + rightM * .075 + 1.95 * wBroad + .75 * wMid;
            float bedFrac  = fract(bedCoord);
            float bedId    = bankNoise(vec2(floor(bedCoord) * 1.37 + wBroad * 2.0, rightM * .038), 733u);
            float ledgeRim = smoothstep(.56, .90, bedFrac) * (1. - smoothstep(.90, 1.0, bedFrac));
            float undercut = (1. - smoothstep(.0, .28, bedFrac)) * smoothstep(.18, .65, .5 + wMid);
            // Vertical/diagonal cooling fractures cutting across the basalt beds.
            float jointN = bankNoise(vec2(rightM * .14 + aheadM * .11 + wBroad * 1.6, meshAltitude * .042), 919u);
            float jointCr = 1. - smoothstep(.0, .13, abs(jointN - .5));
            float microCr = 1. - smoothstep(.0, .16, abs(bankNoise(local * .36 + vec2(wMid, wFine), 521u) - .5));
            // Richly contrasted stratified dark charcoal-slate volcanic basalt with bright weathered bevels
            // so rock ledges read crisp and 3D even on the shaded steep right headland face!
            vec3 darkBasalt = mix(vec3(.024, .026, .028), vec3(.245, .232, .205),
                                  clamp(.24 + .48 * bedId + .28 * wFine + .44 * ledgeRim, 0., 1.));
            darkBasalt *= 1. - .72 * undercut - .62 * jointCr - .28 * microCr;
            // Interleaved sunlit olive-gold coastal grass & turf shelves perched on stepped rock ledges!
            float turfPatch = smoothstep(.26, .64, bankNoise(local * .048 + vec2(8.2, 4.7) + wBroad * 1.5, 827u) +
                                                   .42 * ledgeRim - .34 * jointCr);
            float turfZone = turfPatch * smoothstep(2.0, 12., meshAltitude) * (1. - smoothstep(64., 108., meshAltitude));
            vec3 coastalTurf = mix(vec3(.095, .102, .034), vec3(.345, .300, .102),
                                   clamp(.42 + .58 * wFine + .35 * ledgeRim, 0., 1.));
            vec3 cliffMix = mix(darkBasalt, coastalTurf, turfZone * .74);
            strata = mix(strata, cliffMix, nearHeadland * .96);
            sharp = mix(sharp, 1., nearHeadland);
            shine = mix(shine, mix(.72, .90, turfZone), nearHeadland);
            // Strong stepped rock-ledge & vertical fracture normal relief on the near headland.
            float reliefFade = nearHeadland * (1. - smoothstep(1.4, 12.0, footprint));
            vec3 alongCliff = normalize(cross(d, normal) + 1e-5 * tu);
            float stepSlope = (ledgeRim * 1.15 - undercut * 1.45) * .78 + wFine * .32;
            float crackSlope = sign(jointN - .5) * jointCr * .62 + wMid * .38;
            normal = normalize(normal + reliefFade * (d * stepSlope + alongCliff * crackSlope));
          }
          float basaltHeadland = (1. - smoothstep(4800., 6500., coastDistM)) * smoothstep(380., 620., aheadM);
          if(basaltHeadland > .01) {
            float dipH = bankNoise(local*.0028, 71u) - .5;
            float erH  = bankNoise(local*.022, 537u);
            float zH   = meshAltitude + 5.2*dipH + 1.5*(erH - .5);
            float farHeadland = smoothstep(1150., 1550., aheadM);
            // Twin stacks (~500..1300 m ahead) get ONE bold mid-upper chalk band (~96 m);
            // rear headland & far-left stacks (>1300 m ahead) get TWO crisp bands (~62 m & ~124 m)!
            float stackBand = (1. - smoothstep(2.4, 4.8 + 1.0*erH, abs(zH - 96.0))) * (1. - farHeadland);
            float headLo = (1. - smoothstep(2.2, 4.4 + .9*erH, abs(zH - 62.0))) * farHeadland;
            float headHi = (1. - smoothstep(2.4, 4.8 + .9*erH, abs(zH - 124.0))) * farHeadland;
            float chalkH = max(stackBand, max(headLo, headHi)) * basaltHeadland * (1. - smoothstep(.42, .74, upFace));
            float sLumH  = dot(strata, vec3(.28, .54, .18));
            vec3 coolCliff = mix(strata, vec3(sLumH) * vec3(.78, .88, .90) * .68, .82 * basaltHeadland);
            strata = mix(coolCliff, vec3(.82, .84, .81) * (.84 + .24*erH), clamp(chalkH * .94, 0., .94));
          }
        }
      }
#endif
#endif
      // The shade a tile bakes is the shade of the rim and of the foot.
      float shade = mix(.72 + .56 * param.z, 1., crag);
#ifndef GLOBE_NO_DESERT
      if (mesaWall > .01) {
        // A resistant bed stands proud of the shale under it: its underside
        // turns from the sky, its top catches the light.
        float lip = clamp(harder * 3.4, -1., 1.) * sharp;
        // Craggy vertical erosional clefts, fractured columnar buttresses, and
        // stepped horizontal strata faults break up planar cliff walls cleanly.
        float bedOf = floor(level) * 4. + step(.17, band) + step(.44, band) + step(.60, band);
        vec2 jointAt = plumb.xz * .055 + plumb.y * .055, turn = vec2(.61, .27) * bedOf;
        float seenCleft = 1. - smoothstep(4.5, 36., footprint);
        float seenButtress = 1. - smoothstep(2.2, 20., footprint);
        float seenFlute = 1. - smoothstep(.7, 8.5, footprint), seenCrack = 1. - smoothstep(.15, 2.0, footprint);
        vec2 jointX = dFdx(jointAt), jointY = dFdy(jointAt);
        vec4 crack = vec4(.5, .5, 0., .5);
        if (seenCrack > 0.) crack = textureGrad(grain, jointAt * 4. + turn.yx, jointX * 4., jointY * 4.);
        vec4 flute = textureGrad(grain, jointAt + turn, jointX, jointY);
        vec4 buttress = textureGrad(grain, jointAt * .24 + vec2(.17, .43), jointX * .24, jointY * .24);
        vec4 megaCleft = textureGrad(grain, jointAt * .085 + vec2(.53, .19), jointX * .085, jointY * .085);
        // Per-buttress bedding fault warp breaks ruler-straight horizontal wallpaper stripes.
        float warpedLevel = level + .14 * (megaCleft.r - .5) + .08 * (buttress.r - .5) + .04 * (flute.g - .5);
        float faultLip = 0.;
        vec4 brokenBed = mesaColumn(warpedLevel, fine, faultLip);
        lip = clamp((harder * .45 + faultLip * .55) * 3.4, -1., 1.) * sharp;
        float rib = (buttress.r - .5) * seenButtress + 1.15 * (megaCleft.r - .5) * seenCleft;
        float groove = flute.r - .5;
        float fissure = (1. - smoothstep(.0, .072, abs(crack.b - .5))) * seenCrack * step(.26, flute.g);
        float verticalChimney = (1. - smoothstep(.0, .14, abs(buttress.g - .5))) * seenButtress;
        float deepCleft = (1. - smoothstep(.0, .16, abs(megaCleft.g - .5))) * seenCleft;
        vec3 along = normalize(cross(d, normal) + 1e-5 * tu);
        normal = normalize(normal + mesaWall * (along * (.85 * (lens.x - .5) + 1.85 * rib + 1.45 * groove * seenFlute + .95 * (crack.r - .5) * seenCrack) -
                                                d * (.72 * lip + .36 * fissure + .34 * verticalChimney + .34 * deepCleft)));
        // Cohesive warm golden-buff / pale cream-sandstone / travertine mesa strata
        // broken into blocky craggy buttresses (no candy-cane red/white barcode stripes!).
        // The column's own terracotta, ochre and chalk beds carry most of the
        // tone so the wall reads as warm stratified sandstone, not grey buff.
        vec3 buffSandstone = mix(vec3(.66, .43, .24), vec3(.86, .72, .53), smoothstep(.15, .85, brokenBed.r));
        vec3 warmBed = mix(brokenBed.rgb * vec3(1.06, .98, .90), buffSandstone, .12);
        strata = mix(vec3(.70, .50, .32), warmBed, sharp);
        // Subtle weathered pale limestone/chalk shelves & dusty ochre lenses, strongly fault-warped.
        float altW = meshAltitude + 38. * (megaCleft.b - .5) + 16. * (buttress.b - .5);
        float chalkLens = (1. - smoothstep(5., 18. + climb, abs(altW - 322.))) * smoothstep(.22, .74, buttress.r) +
                          .80 * (1. - smoothstep(5., 16. + climb, abs(altW - 368.))) * smoothstep(.18, .72, megaCleft.r);
        float ochreLens = (1. - smoothstep(6., 20. + climb, abs(altW - 344.))) * smoothstep(.26, .78, buttress.g);
        strata = mix(strata, vec3(.86, .82, .74) * (.90 + .16 * flute.b), clamp(chalkLens, 0., 1.) * .52);
        strata = mix(strata, vec3(.58, .38, .22) * (.86 + .22 * buttress.r), ochreLens * .36);
        // Weathered dark volcanic basalt caprock crowning the highest upper mesa rims.
        // The tread a few metres back from the face stands at the rim, so
        // its height less this point's is the depth below the caprock.
        vec2 faceLean = textureLod(tileNorm, lookup, 1.5).xy;
        vec2 inward = -faceLean / max(length(faceLean), 1e-3);
        float reach = max(lookupPerMetre, .25 / 128.);
        float rimH = max(textureLod(tileHeight, vec3(lookup.xy + inward * 5. * reach, lookup.z), 0.).r,
                     max(textureLod(tileHeight, vec3(lookup.xy + inward * 10. * reach, lookup.z), 0.).r,
                         textureLod(tileHeight, vec3(lookup.xy + inward * 18. * reach, lookup.z), 0.).r));
        float belowRim = max(0., rimH - meshAltitude) + 5. * (megaCleft.b - .5) + 3. * (buttress.b - .5);
        float rimBand = (1. - smoothstep(12., 15.5, belowRim)) * smoothstep(.08, .44, slope);
        vec3 basaltCap = mix(vec3(.040, .036, .033), vec3(.150, .122, .098), .55 * buttress.r + .45 * flute.r);
        strata = mix(strata, basaltCap, .90 * rimBand);
        // Vertical columnar fracture dark streaks inside the basalt caprock.
        float capFlute = rimBand * (1. - smoothstep(.0, .15, abs(flute.g - .5))) * seenFlute;
        // Subtle warm-umber desert varnish staining streaks down vertical sandstone ribs.
        float varnish = smoothstep(.56, .90, buttress.b) * smoothstep(.20, .56, slope);
        strata *= mix(vec3(1.), vec3(.74, .64, .55), .12 * varnish);
        strata *= (1. - .18 * fissure - .12 * verticalChimney - .16 * deepCleft - .30 * capFlute) *
                  (1. + .24 * groove * seenFlute + .22 * rib) * (1. - .22 * max(lip, 0.));
        shine = mix(.88 - .08 * brokenBed.a, .74, rimBand);
        // The baked shade varies from column to column with the cover.
        shade = 1.;
        cavity = mix(cavity, clamp(1. - .30 * max(lip, 0.) - .26 * fissure - .24 * verticalChimney - .28 * deepCleft, .30, 1.), mesaWall);
        sharp = 1.;
        grit = max(grit, mesaWall);
      }
#endif
#ifndef GLOBE_NO_HIGHLAND
      float rift=highlandRegion(d)*(1.-mesaRock);
      if (rift>.001) {
        strata=mix(strata,riftBasalt(plumb,meshAltitude,footprint,-dot(normal,normalize(rippleVector)),upTrue),rift);
        glass*=1.-rift;
        shine=mix(shine,.78,rift);
        sharp=mix(sharp,1.,rift);
      }
#else
      float rift = 0.;
#endif
      // The colonnade of each flow stands in prisms six metres through; the
      // glassy entablature above it in a hackly mass a quarter the size.
      float jointed = max(crag,rift*(1.-smoothstep(.45,.68,upTrue))) * (1. - mesaRock);
#if !defined(GLOBE_ORBIT) && !defined(GLOBE_PURE_DESERT)
      if (jointed > .01) {
        if (rift > .01)
          basaltJoints(plumb, d, meshAltitude, climb, footprint, 16.5, jointed * rift * .86, normal, strata, cavity);
        basaltJoints(plumb, d, meshAltitude, climb, footprint, 6.4, jointed * (1. - .75 * glass), normal, strata, cavity);
        basaltJoints(plumb, d, meshAltitude, climb, footprint, 1.6, jointed * (.35 + .65 * glass), normal, strata, cavity);
      }
#endif
#ifndef GLOBE_NO_GATE
      float chalkRaw = chalkBed(vec3(gateLocal.x, meshAltitude, gateLocal.y), lens.x);
      float gateFade = nearGate ? (1. - smoothstep(1200., 2500., length(gateLocal))) : 0.;
      float gateRock = monsoon * jointed * gateFade;
      if (gateRock > .005) {
#ifndef GLOBE_ORBIT
        basaltJoints(plumb, d, meshAltitude, climb, footprint, 32., gateRock, normal, strata, cavity);
#endif
        float chalkLens = chalkRaw * smoothstep(.24, .66, lens.y + .22 * lens.x);
        float chalkWeight = chalkLens * gateRock;
        strata = mix(strata, vec3(.47, .49, .43) * (.68 + .52 * lens.x), chalkWeight);
        strata = mix(strata, mix(vec3(.032,.10,.037),vec3(.19,.28,.044),lens.y),
                     gateRock * smoothstep(.61, .92, upTrue + .18 * (lens.x - .5)) * (1. - chalkLens));
      }
#endif
      albedo = mix(albedo, mix(albedo, strata, sharp) * shade, wall);
      roughness = mix(roughness, mix(.78, shine, sharp), wall);
    }
    // Dust and frost-shattered rubble settle wherever a scarp offers a
    // ledge: the tops of columns, the treads between flows.
    float ledge = bare * (1. - mesaRock) * (1. - smoothstep(.03, .15, slope)) * smoothstep(.30, .62, lens.x + .35 * (cavity - .5));
    albedo = mix(albedo, mix(vec3(.140, .126, .108), vec3(.250, .214, .168), lens.y), .62 * ledge);
    roughness = mix(roughness, .92, ledge);
    grit *= 1. - .55 * ledge;
    fineness = mix(fineness, .34, ledge);
#ifndef GLOBE_NO_DESERT
    if (mesaRock > .01 && slope > .05) {
      // Scree fans out below each scarp at its angle of repose.
      float rest = 1. - smoothstep(.15, .27, slope), open = mesaRock * (1. - smoothstep(.93, 1., fineness));
      float apron = open * (1. - mesaWall) * smoothstep(.05, .12, slope) * rest;
      albedo = mix(albedo, mix(vec3(.300, .215, .160), vec3(.520, .410, .300), lens.y) * (.8 + .4 * cavity), .65 * apron);
      fineness = mix(fineness, .26, .8 * apron);
      // Sand blown off the dune sea banks against the foot of a mesa. Look a
      // few strides down the slope, or a few samples where they are coarser:
      // where that ground is sand, it climbs from there as high as the wind
      // and the grade let it lie.
      vec3 foot = vec3(lookup.xy + lean * (max(7. * lookupPerMetre, 2.5 / 128.) / max(length(lean), 1e-3)), lookup.z);
      vec3 below = textureLod(tileAlbedo, foot, 0.).rgb;
      float sandBelow = smoothstep(1.45, 1.90, below.r / max(below.b, .02));
      if (sandBelow > 0.) {
        float rise = meshAltitude - textureLod(tileHeight, foot, 0.).r;
        float reach = (4. + 22. * lens.x * lens.x + 8. * (1. - cavity)) * mix(1., .75, smoothstep(.22, .62, slope));
        float drift = open * sandBelow * (1. - smoothstep(.35 * reach, reach, rise + 4. * (lens.y - .5)));
        albedo = mix(albedo, below * below * (.92 + .16 * lens.y), drift);
        roughness = mix(roughness, .52, drift);
        fineness = mix(fineness, 1., drift);
        cavity = mix(cavity, 1., drift);
        grit *= 1. - drift;
        mesaWall *= 1. - drift;
      }
    }
#endif
  }
  float sandy = smoothstep(.93, 1., fineness) * (1. - snow);
  float grainRough = 0.;
  vec3 halfway = normalize(view + sun);
  // Scanned strata at the scale of a climber, a cliff band and a whole face.
#ifndef GLOBE_ORBIT
  if (grit > .01 && footprint < 14.) {
    vec3 tintA = vec3(.30), bendA = vec3(0), tintB, bendB; float highA = .5, highB;
    float close = 1. - smoothstep(.02, 1.4, footprint), mid = 1. - smoothstep(.3, 14., footprint);
    // Keep crisp scanned rock relief on mesa faces so cliffs look deeply craggy and fractured.
    if (close > 0. && (mesaWall < .5 || footprint < 1.1)) scanRock(surfacePoint, normal, .125, smoothPx, smoothPy, tintA, bendA, highA);
    scanRock(surfacePoint, normal, 1. / 64., smoothPx, smoothPy, tintB, bendB, highB);
    vec3 bend = (bendA * close * .95 + bendB * mid * .95) * (1. - .22 * mesaWall);
    normal = normalize(normal + grit * (bend - normal * dot(bend, normal)));
    float tone = dot(mix(tintB, tintA, .5 * close), vec3(.33)) / .30;
    albedo *= mix(1., clamp(tone, .45, 1.7), grit * mid * (1. - .55 * mesaWall));
    float pit = mix(1., .62 + .76 * mix(highB, highA, .5 * close), grit * mid);
    cavity *= clamp(pit, .5, 1.2);
    // Pits hold dust and stay matt; rubbed high points take a little polish.
    roughness = clamp(roughness + grit * mid * (.5 - mix(highB, highA, close)) * .20, .08, 1.);
  }
  // Clods, pebbles, grit and dust on everything that is not bare rock or
  // drifted sand. Each size leaves the picture as it shrinks below a pixel.
  float loose = (1. - grit) * (1. - sandy) * (1. - snow * highlandRegion(d));
  if (loose > .01 && footprint < 5.) {
    float seenClod = 1. - smoothstep(.5, 5., footprint), seenStone = 1. - smoothstep(.15, 1.6, footprint),
          seenGrit = 1. - smoothstep(.03, .3, footprint), seenDust = 1. - smoothstep(.008, .07, footprint);
    vec4 clod = grains(grainPos, .125), stone = vec4(.5), grit2 = vec4(.5), dust = vec4(.5);
    if (seenStone > 0.) stone = grains(grainPos, .375);
    if (seenGrit > 0.) grit2 = grains(grainPos, 2.);
    if (seenDust > 0.) dust = grains(grainPos, 8.);
    vec2 lump = (clod.rg - .5) * 1.1 * seenClod + (stone.rg - .5) * 1.5 * seenStone +
                (grit2.ba - .5) * 1.4 * seenGrit + (dust.rg - .5) * seenDust;
    normal = normalize(normal + (tu * lump.x + tv * lump.y) * loose * mix(.80, .22, snow) * (1. - .6 * wetness));
    albedo *= 1. + loose * ((clod.b - .5) * .50 * seenClod + (stone.b - .5) * .55 * seenStone +
                            (grit2.r - .5) * .50 * seenGrit + (dust.a - .5) * .30 * seenDust);
    // Stones stand proud of the fines and shade the gaps between them.
    float pebble = smoothstep(.54, .62, stone.g) * seenStone + .7 * smoothstep(.55, .64, grit2.g) * seenGrit;
    cavity *= 1. - .30 * loose * (1. - snow) * (1. - pebble) * max(seenStone, seenGrit) * smoothstep(.40, .52, stone.g);
    roughness = clamp(roughness + loose * (pebble - .3) * .12, .05, 1.);
  }
  vec2 ergMetres = vec2(dot(surfacePoint, ergU), dot(surfacePoint, ergV));
#ifndef GLOBE_NO_DESERT
  float desertSand = smoothstep(.82, .94, fineness) * (1. - smoothstep(.18, .54, halite));
  float ergCover = max(sandy, desertSand) * desert;
  if (ergCover > .01) {
    // Wind-sculpted barchan dunes: aperiodic dark basalt-silt/heavy-mineral
    // streaks in troughs, razor-crisp sunlit wind-ripple micro-normals on
    // windward backs (with patchy amplitude modulation — zero corduroy tiling!),
    // and velvety smooth high-contrast avalanche slip faces.
    float cover = ergCover;
    vec3 along = normalize(ergU - d * dot(ergU, d) + 1e-6);
    vec2 ergWorld = ergOrigin + ergMetres;
    // Multi-scale aperiodic mineral sand variegation (dark volcanic silt swept
    // into dune troughs and lower wind-scoured patches vs bright golden quartz crests).
    float varBroad = growthField(ergWorld * .0095).x;
    float varMid = growthField(ergWorld * .031 + vec2(17.3, 41.9) + 1.8 * varBroad).x;
    float varStreak = growthField(vec2(ergWorld.x * .014, ergWorld.y * .058) + 2.4 * vec2(varBroad, varMid)).x;
    float darkSilt = smoothstep(.54, .88, .48 * varBroad + .34 * varStreak + .32 * (1. - cavity)) *
                     windward * (1. - smoothstep(.55, .95, param.z));
    vec3 basaltSilt = vec3(.245, .148, .078);
    vec3 brightQuartz = vec3(.80, .50, .195);
    albedo = mix(albedo, brightQuartz, cover * .32 * smoothstep(.48, .84, varMid) * smoothstep(.32, .85, param.z));
    albedo = mix(albedo, basaltSilt, cover * .14 * darkSilt);
    // Erg quartz carries an iron-oxide coat: golden orange, not grey tan.
    albedo = mix(albedo, albedo * vec3(1.05, .90, .72), cover * .70);

    // Wind-deflected local ripple heading curves organically over every dune
    // contour; localized wind-scour patches transition cleanly to silky smooth
    // wind-packed sand sheets so ZERO periodic corduroy stripes appear at any range!
    vec2 slopeWind = vec2(dot(normal, ergU), dot(normal, ergV));
    vec2 localWind = normalize(vec2(1., 0.) + .85 * slopeWind + .38 * vec2(varBroad - .5, varMid - .5));
    vec3 alongLocal = normalize(ergU * localWind.x + ergV * localWind.y - d * dot(ergU * localWind.x + ergV * localWind.y, d) + 1e-6);
    float tilt = 0., lee = 0., crestShade = 0.;
    if (windward > .005) {
      float scourA = growthVal(ergWorld * .024 + vec2(9.1, 27.4));
      float scourB = growthVal(ergWorld * .071 + vec2(43.2, 11.8) + 2.2 * scourA);
      // Smooth wind-scoured patches drop ripple amplitude cleanly to 0.0 so
      // windward dune backs show crisp organic ripple trains with ZERO tiling!
      float ripplePatch = smoothstep(.18, .70, .54 * scourA + .46 * scourB);
      // Use a balanced anisotropic footprint so grazing foreground dunes
      // (haboob canyon / erg-mesa) keep crisp aeolian wind ripples without aliasing.
      float isoFoot = sqrt(max(1e-8, length(smoothPx) * length(smoothPy)));
      float rFoot = mix(isoFoot, footprint, .48);
      vec2 fine  = rFoot < .18 ? ergSandCrests(ergMetres, ergOrigin, localWind, .24, rFoot) : vec2(0.);
      vec2 mid   = rFoot < .68 ? ergSandCrests(ergMetres, ergOrigin, localWind, .62, rFoot) : vec2(0.);
      vec2 vista = (rFoot > .12 && rFoot < 1.35)
                       ? ergSandCrests(ergMetres, ergOrigin, localWind, 1.32, rFoot) : vec2(0.);
      vec2 broad = (rFoot > .24 && rFoot < 2.40)
                       ? ergSandCrests(ergMetres, ergOrigin, localWind, 2.65, rFoot) : vec2(0.);
      float wFine  = (1. - smoothstep(.03, .18, rFoot)) * (.30 + .70 * ripplePatch);
      float wMid   = (1. - smoothstep(.14, .68, rFoot)) * (.24 + .76 * ripplePatch);
      float wVista = smoothstep(.12, .26, rFoot) * (1. - smoothstep(.65, 1.35, rFoot)) *
                     (.18 + .82 * ripplePatch);
      float wBroad = smoothstep(.24, .48, rFoot) * (1. - smoothstep(1.15, 2.40, rFoot)) *
                     smoothstep(.24, .76, ripplePatch);
      // Subtle aperiodic broad wind-drift surface undulation at mid-range (zero periodic sine waves!).
      vec3 macroDrift = footprint < 5.5 ? growthField(ergWorld * .085 + 1.6 * vec2(varBroad, varStreak)) : vec3(.5, 0., 0.);
      float wMacro = (1. - smoothstep(.7, 5.5, footprint)) * windward;
      tilt = windward * (.68 * fine.y * wFine + .68 * mid.y * wMid + .64 * vista.y * wVista + .52 * broad.y * wBroad);
      lee  = windward * (.22 * smoothstep(-.08, .50, fine.x) * wFine +
                         .22 * smoothstep(-.08, .50, mid.x) * wMid +
                         .20 * smoothstep(-.08, .50, vista.x) * wVista +
                         .15 * smoothstep(-.08, .50, broad.x) * wBroad);
      crestShade = windward * (.30 * fine.x * wFine + .28 * mid.x * wMid + .24 * vista.x * wVista +
                               .18 * broad.x * wBroad + .12 * (macroDrift.x - .5) * wMacro);
      normal = normalize(normal + (ergU * macroDrift.y + ergV * macroDrift.z) * (.060 * wMacro * cover));
    }
    // Steep avalanche slip faces: silky smooth gradient with subtle fall-line
    // gravity rills and rich deep-amber tone for razor-sharp brink contrast.
    float slip = (1. - windward);
    if (slip > .005) {
      albedo *= mix(1., .81, slip * cover);
      if (footprint < 1.8) {
        float slipSeen = slip * (1. - smoothstep(.05, 1.8, footprint));
        vec3 fallLine = normalize(normal - d * dot(normal, d) + 1e-6);
        vec3 crossFall = normalize(cross(d, fallLine));
        vec2 rillUV = vec2(dot(surfacePoint, crossFall), dot(surfacePoint, fallLine));
        float r1 = growthVal(rillUV * vec2(1.45, .14)) - .5;
        float r2 = growthVal(rillUV * vec2(4.2, .42) + 7.3) - .5;
        normal = normalize(normal + crossFall * (slipSeen * cover * (.14 * r1 + .08 * r2)));
        albedo *= 1. + slipSeen * cover * (.07 * r1 + .04 * r2);
      }
    }
    normal = normalize(normal + alongLocal * (tilt * cover));
    albedo *= 1. - lee * cover;
    albedo *= 1. + .20 * crestShade * cover;
    cavity = clamp(cavity * (1. - .26 * lee * cover), .22, 1.15);
    // Isotropic mineral sand grains at close player distance (zero parallax stretch).
    if (footprint < .14) {
      vec4 gNear = sandGrain(ergMetres, ergOrigin, 2.8, ergDx, ergDy);
      vec4 gWide = sandGrain(ergMetres, ergOrigin, .72, ergDx, ergDy);
      float gw = cover * (1. - smoothstep(.008, .14, footprint));
      normal = normalize(normal + .38 * gw * (((gNear.r - .5) + .55 * (gWide.r - .5)) * tu +
                                              ((gNear.b - .5) + .55 * (gWide.b - .5)) * tv));
      albedo *= 1. + gw * (.26 * (gNear.g - .5) + .14 * (gWide.g - .5));
      grainRough = gw * .18 * (gNear.a - .5);
    }
  }
#endif
#ifndef GLOBE_PURE_DESERT
  if (sandy > .01 && desert < .999) {
    float coastal = sandy * (1. - desert);
    // Wind ripples a hand apart ride the megaripples baked into the tile.
    float seen = 1. - smoothstep(.015, .11, footprint);
    vec2 metres=vec2(dot(surfacePoint,chartU),dot(surfacePoint,chartV));
    vec3 along = normalize(rippleVector - d * dot(rippleVector, d) + 1e-6);
    float tilt = 0., lee = 0.;
    if (seen > 0.) {
      vec2 crest=sandCrests(metres,chartOrigin,sandWind,.75,log2(max(1.,footprint*450.)));
      tilt=.31*crest.y*seen;
      lee=.10*seen*smoothstep(.50,.95,crest.x);
    }
    float seenMega = 1. - smoothstep(.45, 1.75, footprint);
    if (seenMega > 0.) {
      float seenStride = 1. - smoothstep(.11, .44, footprint);
      float field = smoothstep(.52, .80, cavity + .9 * (paint.g - paint.r * .62));
      vec2 stride=sandCrests(metres,chartOrigin,sandWind,.09375,log2(max(1.,footprint*56.)));
      vec2 mega=sandCrests(metres,chartOrigin,sandWind,.0234375,log2(max(1.,footprint*14.)));
      tilt+=field*(.15*stride.y*seenStride+.14*mega.y*seenMega);
      lee+=field*(.06*stride.x*seenStride+.05*mega.x*seenMega);
    }
    // Grain clusters and rain pits keep the near sand granular, wet or dry.
    float seenGrain = 1. - smoothstep(.004, .05, footprint);
    if (seenGrain > 0.) {
      // Speckle a few millimetres across on a mottle of clumps and pits. Read
      // it on the mesh: relief parallax at a grazing view would smear grains.
      vec2 meshMetres = vec2(dot(materialPos, chartU), dot(materialPos, chartV));
      vec4 near = sandGrain(meshMetres, chartOrigin, 3.1, chartDx, chartDy), wide = sandGrain(meshMetres, chartOrigin, .83, chartDx, chartDy);
      vec2 lump = (vec2(near.a, wide.a) - .5) * 1.3 + (vec2(near.b, wide.b) - .5) * .9;
      normal = normalize(normal + (tu * lump.x + tv * lump.y) * coastal * seenGrain * .70 * (1. - .30 * wetness));
      albedo *= 1. + .14 * (near.b - .5) * coastal * seenGrain;
      // Shaded sand reads granular only through the light lost in its pits.
      cavity *= 1. + coastal * seenGrain * (.45 * (near.b - .5) + .40 * (near.a - .5));
      // Crests dry first and scatter; water lingers in the pits between them.
      grainRough = seenGrain * (.15 * (near.b - .5) + .45 * (near.a - .5));
    }
    normal = normalize(normal + along * tilt * coastal);
    albedo *= 1. - lee * coastal;
    if (footprint < .03)
      albedo *= 1. + .10 * (texture(grain, grainPos.xz * 6.125).a - .5) * (1. - smoothstep(.002, .03, footprint)) * coastal;
  }
#endif
#endif
  // Rain and ground water darken porous ground and glaze it. Hollows fill.
  float tidalWet=0., sheen=0., wrack=0.;
#ifndef GLOBE_NO_COAST
  if(tidal && bed < tideLimits.y+4.) {
    float exposure=1.-.95*max(zone.g*smoothstep(.990,.998,dot(d,jungleAxis)),zone.a);
    float variance=0.;
    for(int i=0;i<12;++i) variance+=.5*waveForm[i].x*waveForm[i].x;
    float runup=.3*4.*sqrt(variance)*exposure;
    if(bed<tideLocalHighBound(d)+max(.8,runup)) {
      float high=tideHighMarkNear(d,relative);
      if(bed<high+max(.8,runup)) {
        LiveWater live=liveWater(relative);
        float age=(live.coverage>=1. || bed>high+runup)
                      ? live.dryAge
                      : mix(tideDryAge(d,bed,runup),live.dryAge,live.coverage);
        float drain=mix(900.,7200.,soil.alluvium)*mix(1.,.25,soil.bedrock);
        tidalWet=exp(-age/drain)*step(bed,high+runup)*float(age<19200.);
        float hollow=smoothstep(.12,.53,-ridge)*
                     smoothstep(.55,.78,blotch(grainPos,.03125)+.3*(1.-cavity));
        float pool=(1.-live.coverage)*hollow*exp(-.15*age/drain)*step(bed,high);
        sheen=max(tidalWet*exp(-age/150.)*(1.-.5*sandy),max(pool,live.weight));
        wetness=max(wetness,max(tidalWet,pool));
        float debris=grains(grainPos,1./23.).r;
        wrack=(1.-smoothstep(.15,.40,abs(bed-high+.1)))*smoothstep(.45,.68,debris);
      }
    }
  }
#endif
  float porous = mix(.30, 1., fineness) * (1. - snow);
  albedo *= mix(1., mix(.72, .50, porous), wetness);
  // Damp sand holds its water between the grains and stays satin. Only a
  // level hollow ponds a film smooth enough to mirror the sky. Elevated dry
  // slopes broaden into macro-rough soil and vegetation at viewing distance.
  float pool = wetness * smoothstep(.990, .999, upTrue) * smoothstep(.40, .70, 1. - cavity);
  float wetGloss = mix(mix(.32, .20, fineness), mix(.62, .48, wetness), sandy);
  float distantSlope = smoothstep(3., 16., bed) * smoothstep(.10, .55, footprint);
  wetGloss = mix(wetGloss, max(wetGloss, .78), distantSlope);
  roughness = mix(roughness, mix(wetGloss, .10, pool), wetness * (.55 + .45 * porous));
  // The intertidal film already shades both sides of zero elevation. Let
  // submerged silt grade into mud, then litter as the root zone drains.
  float land = (1.-snow)*smoothstep(.08,3.5,bed);
  float organic = land * smoothstep(1.5,10.,bed) * smoothstep(.035,.52,eco.litter);
  organic=clamp(organic+ridge*.82*sqrt(organic),0.,1.);
  float scree = clamp(land*soil.scree*(1.+.85*ridge),0.,1.);
  float rock = land * soil.bedrock * (1.-wall) * (1.-sandy);
  // Mineral soil keeps the local sand and silt pigments from the tile.
  // Scoured rock exposes the same folded beds used on the wall above it.
  albedo = mix(albedo, mix(vec3(.061,.058,.064),vec3(.35,.25,.19),mesaRock),.42*rock);
  albedo = mix(albedo,mix(vec3(.096,.091,.084),vec3(.37,.26,.17),zone.b)*(.76+.48*lens.y),.66*scree);
  roughness = mix(roughness,.91,scree);
  float mud = land * (1.-soil.bedrock) * (1.-soil.scree) *
              smoothstep(.88,.98,upTrue) *
              (1.-smoothstep(3.,14.,bed)*(1.-weather.channel)) *
              smoothstep(.48,.86,soil.moisture + .35*weather.wet) *
              clamp(.32 + soil.alluvium + .24*weather.wet,0.,1.);
  mud=max(tidalWet*soil.alluvium,clamp(mud-ridge*1.65*sqrt(mud),0.,1.));
  albedo = mix(albedo,albedo*vec3(.64,.59,.52),mud);
  roughness = mix(roughness,mix(.35,.18,max(weather.wet,soil.moisture)),mud);
  vec3 duff = mix(vec3(.055,.035,.019),vec3(.109,.084,.043),grove);
  vec2 bend = vec2(0);
  float duffRough = .89;
  float moss = clamp(eco.moss*(1.+1.4*ridge),0.,1.);
#ifndef GLOBE_ORBIT
  if ((organic+scree) > .005 && footprint < 1.5) {
#ifdef GLOBE_PURE_DESERT
    if (!hasDrift) {
      driftM = highlandDrift(materialPos, d, footprint);
      grainPos = materialPos + driftM;
      hasDrift = true;
    }
#endif
    vec4 debris = grains(grainPos, .5), felt = grains(grainPos,2.);
    float resolved = 1.-smoothstep(.18,1.5,footprint);
    moss *= smoothstep(.26,.63,debris.g+.25*(felt.a-.5));
    vec3 nearDuff = mix(duff*(.71+.64*debris.r),vec3(.055,.092,.036)*(.76+.60*felt.g),moss);
    duff = mix(duff,nearDuff,resolved);
    bend = ((debris.rg-.5)*1.6 + (felt.ba-.5)*.94)*resolved;
    if (organic > .005 && footprint < .13) {
      vec3 under=surfacePoint-d*meshAltitude+.13*driftM;
      vec2 uv=vec2(dot(under,faceAxisU(face)),dot(under,faceAxisV(face)));
      vec2 origin=vec2(dot(materialOrigin,faceAxisU(face)),dot(materialOrigin,faceAxisV(face)));
      forestFloor(uv,origin,footprint,moss,duff,bend,duffRough);
    }
    normal = normalize(normal + (tu*bend.x + tv*bend.y)*(organic*.72 + scree*.84));
    cavity *= 1.-resolved*(organic+scree)*.22*(1.-debris.b);
  }
#endif
  albedo = mix(albedo,duff,organic*.90);
  roughness = mix(roughness,duffRough,organic);
#if !defined(GLOBE_ORBIT) && !defined(GLOBE_NO_RELIEF)
  if(scanWeight>.001 && !reserve && (forest+scanStone)>.001) {
    vec2 metres=vec2(dot(surfacePoint,chartU),dot(surfacePoint,chartV));
    Stamps stamps=materialStamps(metres,chartOrigin);
    vec2 relief=vec2(0);
    if(scanStone>.001) {
      vec4 stone=floorScan(groundScans,2.,stamps,rockScale,chartDx,chartDy,false,false);
      vec4 rockN=floorScan(groundScans,4.,stamps,rockScale,chartDx,chartDy,true,false);
      relief=scanStone*(rockN.rg*2.-1.);
      albedo=mix(albedo,pow(stone.rgb,vec3(2.18)),scanWeight*scanStone);
      roughness=mix(roughness,rockN.a,scanWeight*scanStone);
    }
    if(forest>.001) {
      vec4 leaves=floorScan(groundScans,0.,stamps,litterScale,chartDx,chartDy,false,false);
      vec4 mossScan=floorScan(groundScans,1.,stamps,mossScale,chartDx,chartDy,false,false);
      float cushion=smoothstep(.27,.68,mossShare+.49*(mossScan.a-leaves.a));
      vec3 duffScan=mix(pow(leaves.rgb,vec3(2.18)),pow(mossScan.rgb,vec3(2.08)),cushion);
      float tannin=smoothstep(.035,.24,leaves.r-leaves.g);
      duffScan*=mix(vec3(1),mix(vec3(.48,.47,.41),vec3(1.34,.61,.28),tannin*(1.-cushion)),monsoon);
      vec2 leafN=vec2(0), mossN=vec2(0);
      if(hasLitterRelief && cushion<1.)
        leafN=floorScan(litterRelief,1.,stamps,litterScale,chartDx,chartDy,true,true).xy*2.-1.;
      if(cushion>0.) mossN=floorScan(groundScans,3.,stamps,mossScale,chartDx,chartDy,true,false).xy*2.-1.;
      relief+=mix(leafN,mossN,cushion)*forest;
      albedo=mix(albedo,duffScan,scanWeight*forest);
      roughness=mix(roughness,mix(.77,.97,cushion),scanWeight*forest);
    }
    vec3 perturb=chartU*relief.x+chartV*relief.y;
    normal=normalize(normal+scanWeight*.81*(perturb-soilNormal*dot(perturb,soilNormal)));
    cavity*=1.-(.42+.35*monsoon)*forest*scanWeight*smoothstep(.03,.68,-ridge);
  }
#endif
  // On level ground the water surface bridges the fine relief in a hollow.
  // Apply the film after the dry leaf and stone roughness layers.
  float monsoonPool=0.;
#ifndef GLOBE_NO_RELIEF
  if (ridge < -.12) {
    float film=smoothstep(.12,.53,-ridge)*smoothstep(.95,.992,upTrue)*
               smoothstep(.50,.86,soil.moisture+.45*weather.wet)*(1.-sandy);
    monsoonPool=monsoon*forest*smoothstep(.10,.38,-ridge)*smoothstep(.92,.99,upTrue)*
                smoothstep(.40,.72,soil.moisture+.45*weather.wet);
    film=max(film,monsoonPool);
    roughness=mix(roughness,mix(.065,.032,monsoonPool),film);
    normal=normalize(mix(normal,soilNormal,mix(.86,.94,monsoonPool)*film));
    albedo*=mix(vec3(1),mix(vec3(.54,.62,.64),vec3(.38,.44,.46),monsoonPool),film);
  }
#endif
  // The survey point is the waterline. Intersect the viewing ray with its
  // level plane and expose wet mud wherever the litter relief breaks through.
  vec3 poolDelta=relative-grovePoolRel;
  float clearingPool=0.;
#if !defined(GLOBE_ORBIT) && !defined(GLOBE_NO_GATE)
  if(dot(poolDelta,poolDelta)<18. && monsoon>0. && skirt<=0.) {
    float bedHeight=dot(poolDelta,d);
    vec3 hit=poolDelta-view*(bedHeight/max(.08,dot(view,d)));
    vec2 across=vec2(dot(hit,gateAlong),dot(hit,gateAcross));
    float bank=length(across*vec2(.40,.72))+.24*ridge+
               .18*(textureLod(grain,across*.34,0.).g-.5);
    float depth=.13*(1.-bank*bank)-bedHeight-.050*ridge;
    float wetRim=1.-smoothstep(.95,1.35,bank);
    clearingPool=wetRim*smoothstep(-.014,.014,depth);
    albedo=mix(albedo,albedo*vec3(.35,.31,.23),wetRim);
    monsoonPool=max(monsoonPool,clearingPool);
  }
#endif
  // Crowns fade into the terrain over the distance of the vegetation rings.
  float distant = smoothstep(650.,4700.,range);
  float crowns = land * distant * eco.canopyCover * (1.-shellShare(range));
  albedo = mix(albedo,vec3(.038,.067,.044)*(.80+.40*grove),.53*crowns);
  roughness = mix(roughness,.83,crowns);
  float crownScatter=0., distantCanopy=0.;
#ifndef GLOBE_NO_GATE
  if(monsoon*distant>.01) {
    // Sub-canopy foliage beyond the last crown mesh: three irrationally rotated,
    // domain-warped octaves each footprint-filtered toward its mean so distant
    // monsoon ridges stay organic with zero polka-dot stipple or contour stripes.
    vec2 p=vec2(dot(position,gateAlong),dot(position,gateAcross));
    const mat2 cRot1=mat2(.8387,-.5446,.5446,.8387);
    const mat2 cRot2=mat2(.4384,.8988,-.8988,.4384);
    const mat2 cRot3=mat2(-.7431,.6691,-.6691,-.7431);
    vec3 groveRaw=growthField((cRot1*p)*(1./215.));
    vec3 midRaw=growthField((cRot2*p)*(1./61.)+1.85*groveRaw.xy);
    vec3 fineRaw=growthField((cRot3*p)*(1./19.)+1.35*midRaw.xy+.95*groveRaw.yz);
    float wGrove=1.-smoothstep(45.,140.,footprint);
    float wMid=1.-smoothstep(12.,42.,footprint);
    float wFine=1.-smoothstep(3.5,14.,footprint);
    float groveVal=mix(.5,groveRaw.x,wGrove);
    float midVal=mix(.5,midRaw.x,wMid);
    float fineVal=mix(.5,fineRaw.x,wFine);
    float benchRaw=growthField(vec2(meshAltitude/115.+2.6*groveRaw.x+1.1*midRaw.x,
                                    groveRaw.y*2.4+midRaw.z*1.7)).x;
    float bench=mix(.5,benchRaw,wGrove);
    float cover=land*monsoon*distant*(1.-mesaRock)*smoothstep(.28,.68,upTrue);
    distantCanopy=cover;
    float canopy=smoothstep(.23,.78,.36*fineVal+.30*midVal+.22*groveVal+.12*bench);
    vec3 bank=mix(vec3(.018,.048,.032),vec3(.17,.31,.085),canopy);
    // Dramatic stepped fluted basalt cliff walls alternating with lush terraced
    // jungle canopy benches on coastal monsoon headlands (zero smooth green lumps!).
    float coastalSteep=land*monsoon*distant*(1.-mesaRock)*smoothstep(.90,.54,upTrue)*smoothstep(2.,28.,meshAltitude);
    if(coastalSteep>.01) {
      float stepAlt=meshAltitude/68.+1.15*(groveVal-.5)+.45*(midVal-.5);
      float stepFrac=fract(stepAlt);
      float ledgeCrown=smoothstep(.64,.88,stepFrac)*(1.-smoothstep(.92,1.,stepFrac));
      float cliffBand=coastalSteep*(1.-.78*ledgeCrown);
      float colPhase=(dot(p,vec2(.78,.62))+28.*(groveRaw.x-.5)+9.*(midRaw.x-.5))/14.5;
      float colRib=.5+.5*cos(colPhase*6.2831853);
      float colJoint=1.-smoothstep(.08,.30,colRib);
      float colFilter=1.-smoothstep(4.,22.,footprint);
      vec3 darkBasalt=mix(vec3(.026,.033,.036),vec3(.078,.088,.082),smoothstep(.20,.82,fineVal))*(1.-.55*colJoint*colFilter);
      vec3 ledgeMoss=mix(vec3(.048,.135,.030),vec3(.19,.34,.065),canopy);
      vec3 terraceCol=mix(darkBasalt,ledgeMoss,ledgeCrown*.92);
      bank=mix(bank,terraceCol,cliffBand*.88);
      cover=max(cover,coastalSteep*.82);
      vec3 fluteAxis=normalize(gateAlong*.62-gateAcross*.78);
      normal=normalize(normal+fluteAxis*(sin(colPhase*6.2831853)*.38*cliffBand*colFilter));
    }
    albedo=mix(albedo,bank,cover*.93);
    roughness=mix(roughness,.92,smoothstep(0.,.45,cover));
    // Light transmitted through the tops of crowns reaches the shaded
    // hillside. Drainage gaps and deep terrace faces stay dark.
    crownScatter=cover*(.065+.49*canopy)*(.45+.55*max(0.,dot(normal,sun)));
    vec2 slope2=(transpose(cRot3)*fineRaw.yz)*(.72*wFine)+(transpose(cRot2)*midRaw.yz)*(.38*wMid);
    vec3 slopeDetail=gateAlong*slope2.x+gateAcross*slope2.y;
    vec3 crownNormal=normalize(d-1.05*slopeDetail);
    normal=normalize(mix(normal,crownNormal,.73*distantCanopy));
  }
#endif

  float growthCover=land*smoothstep(.70,.96,upTrue)*clamp(.18+forest+.65*season.flora.x-.52*sandy,0.,1.);
  albedo=mix(albedo,seasonPigment(albedo,season,d,meshBed),growthCover);
  float wlMask = 0.;
#if !defined(GLOBE_PURE_DESERT) && !defined(GLOBE_NO_WOODLAND)
  // Northern woodland forest-floor base: rich dark-shadowed humus, deep moss pockets,
  // seamless multi-scale anti-tiled autumn duff, and dark wet cobble creek bed beneath
  // our 3D instanced leaves, pine needles, twigs, moss cushions, and 3D creek surface.
  {
    float wlNorth = smoothstep(.42, .55, abs(d.z));
    float wlMontane = max(smoothstep(760., 960., meshBed) * smoothstep(.42, .62, zone.g),
                          smoothstep(900., 1040., meshBed) * (1. - smoothstep(.15, .40, zone.b)));
    float wlAlpine = smoothstep(.88, .95, dot(d, highlandAxis)) * smoothstep(.10, .24, zone.a);
    float wlJungle = smoothstep(.92, .97, dot(d, jungleAxis));
    float wlWeight = max(wlNorth, wlMontane) * (1. - wlAlpine) * (1. - wlJungle) *
                     (1. - smoothstep(.46, .62, zone.b)) * smoothstep(6., 22., meshBed) *
                     (1. - smoothstep(1220., 1460., meshBed)) * smoothstep(.62, .92, upTrue) *
                     land * (1. - snow);
    wlMask = wlWeight;
    if (wlWeight > .004) {
      // Seamless 3D rotated sphere-field octaves (zero tiling or UV streaks at any scale).
      vec3 sp = materialPos;
      const mat3 rotA = mat3(.80, -.48, .36, .60, .64, -.48, .00, .60, .80);
      vec3 p0 = (rotA * rotA * sp) * .042;
      vec3 p1 = sp * .09, p2 = (rotA * sp) * .37, p3 = (rotA * rotA * sp) * 1.65, p4 = sp * 6.8;
      // Smooth 3D value noise using reliefVal on three rotated planes (pure FP32).
      float macroPatch = .48 * reliefVal(vec2(p1.x + p1.z * .7, p1.y - p1.z * .6)) +
                         .34 * reliefVal(vec2(p2.x - p2.y * .5, p2.z + p2.y * .8)) +
                         .18 * reliefVal(vec2(p0.x - p0.z * .6, p0.y + p0.x * .7));
      float midFlecks = reliefVal(vec2(p3.x + p3.y * .6, p3.z - p3.x * .4));
      float fineDuff = reliefVal(vec2(p4.x - p4.z * .7, p4.y + p4.x * .5));
      // Close-range granular dark humus micro-texture (zero blurry mud between 3D pine needles!).
      float closeMask = 1. - smoothstep(2.5, 11.0, range);
      float microGrit = 0.5, microGrit2 = 0.5;
      if (closeMask > 0.) {
        vec3 p5 = (rotA * sp) * 26.0;
        microGrit = reliefVal(vec2(p5.x + p5.z * .6, p5.y - p5.x * .5));
        microGrit2 = reliefVal(vec2(p5.z * 2.1 - p5.x * 1.4, p5.x * 1.8 + p5.y * 1.6));
      }
      float autPhase = smoothstep(.66, .80, season.flora.y) * (1. - smoothstep(.94, 1., season.flora.y));

      // Deep dark-shadowed damp woodland humus soil so 3D fallen leaves & pine needles pop with rich cinema contrast!
      vec3 darkHumus = mix(vec3(.009, .006, .004), vec3(.028, .017, .009), midFlecks * .55 + fineDuff * .45);
      // Deep velvety dark-emerald moss pockets interwoven across the hillside.
      vec3 darkMoss = mix(vec3(.014, .036, .007), vec3(.052, .092, .015), midFlecks * .6 + fineDuff * .4);
      // Rich burnt-sienna/copper fallen leaf duff bed (zero bare tan dirt on distant hills!).
      vec3 copperDuff = mix(vec3(.028, .014, .006), vec3(.145, .068, .015),
                            smoothstep(.34, .80, fineDuff * .65 + midFlecks * .35));
      float mossPool = smoothstep(.46, .74, macroPatch);
      float leafBed = smoothstep(.22, .66, 1. - macroPatch) * (.48 + .52 * autPhase);
      vec3 wlFloor = mix(darkHumus, copperDuff, leafBed * .82);
      wlFloor = mix(wlFloor, darkMoss, mossPool * .80);
      // Keep deep crevice cavity contrast + crisp close-up soil grit!
      float microCrev = smoothstep(.14, .68, fineDuff * .5 + midFlecks * .5);
      float closeGrain = mix(1.0, 0.48 + 0.78 * microGrit * (0.62 + 0.58 * microGrit2), closeMask);
      wlFloor *= (.52 + .56 * microCrev) * closeGrain;
      // Add crisp micro-normal relief on close-up soil humus.
      if (closeMask > 0.01) {
        vec3 gritN = normalize(vec3((microGrit - 0.5) * 0.48, 1.0, (microGrit2 - 0.5) * 0.48));
        normal = normalize(mix(normal, normalize(normal + (tu * gritN.x + tv * gritN.z) * 0.72), closeMask * wlWeight));
      }

      // Darken & wetten the sculpted creek trough terrain underneath our real 3D creek surface!
      vec3 gladeUp = normalize(vec3(-.1968445, .6864782, .7000000));
      if (dot(d, gladeUp) > .999999) {
        vec3 gEast = normalize(cross(vec3(0, 0, 1), gladeUp));
        vec3 gNorth = cross(gladeUp, gEast);
        vec3 gAhead = normalize(gNorth * cos(.78) + gEast * sin(.78));
        vec3 gRight = normalize(cross(gAhead, gladeUp));
        vec3 deltaM = (d - gladeUp) * WORLD_RADIUS_M;
        float gx = dot(deltaM, gRight), gz = dot(deltaM, gAhead);
        if (gz > 11. && gz < 156.) {
          float ct = clamp((gz - 14.) / 138., 0., 1.);
          float cx = 15.6 - 15.4 * pow(ct, .68) + 3.1 * sin(gz * .098 + .55) + 1.35 * cos(gz * .21 - .45);
          float hw = 4.45 * pow(1. - .64 * ct, 1.12) + .55 * sin(gz * .16 + .9);
          float bankMask = 1. - smoothstep(hw * .86, hw + 2.2, abs(gx - cx));
          vec3 wetCobble = mix(vec3(.012, .016, .018), vec3(.036, .042, .038), fineDuff);
          wlFloor = mix(wlFloor, wetCobble, bankMask * .92);
          roughness = mix(roughness, .22, bankMask * wlWeight);
        }
      }
      albedo = mix(albedo, wlFloor, wlWeight * .92);
      roughness = mix(roughness, mix(.93, .97, mossPool), wlWeight * .92);
      cavity *= mix(1., .64 + .36 * microCrev, wlWeight * .78);
    }
  }
#endif
  vec4 disturbance=sampleFieldGrid(d,3).climate;
  vec2 fire=fireSurface(materialOrigin,materialPos,disturbance,footprint)*land*(1.-snow);
  float traffic=land*disturbance.w*(1.-snow)*(1.-wetness)*smoothstep(.68,.96,upTrue);
  weather.dust=clamp(weather.dust+.70*traffic,0.,1.);
  albedo=mix(albedo,vec3(.17,.108,.061),traffic*.48);
  float weatherF0=1.;
  // Distant forest canopy traps light across multiple leaf layers and must
  // not inherit bare-rock wet film gloss from weathering runoff.
  float canopyMask=max(crowns,distantCanopy);
  weather.sand*=land*(1.-canopyMask);weather.dust*=land*(1.-canopyMask);
  weather.wet*=land*(1.-canopyMask);weather.channel*=1.-canopyMask;
  float exposedGround=land*(1.-snow)*(1.-canopyMask);
  applyWeathering(albedo,roughness,normal,weatherF0,weather,weatherKind);
  // Storm fines settle on the bank as well as bare rock. Apply them after
  // the earlier sand layer, retaining the wet specular response in channels.
  float fines=weather.grime*exposedGround;
  albedo*=mix(1.,.62,fines);
  roughness=mix(roughness,.82,fines*(1.-weather.wet)*.45);
  float channelFilm=exposedGround*weather.channel*weather.wet;
  albedo*=mix(1.,.72,channelFilm);
  // The weather film glazes rock. Granular sand away from ponds keeps the
  // satin floor set above, and grain crests stand out of a runoff sheet.
  float granular=sandy*(1.-pool)*(1.-channelFilm*(1.-smoothstep(.02,.22,grainRough)));
  roughness=mix(roughness,clamp(max(roughness,mix(.62,.48,wetness))+grainRough,.30,.85),granular);
  if(monsoonPool>0.) {
    roughness=mix(roughness,.032,monsoonPool);
    normal=normalize(mix(normal,d,monsoonPool*.95));
  }
  roughness=mix(roughness,.045,sheen);
  if(sheen>0.) normal=normalize(mix(normal,soilNormal,.8*sheen));
  albedo*=1.-.30*wrack;
#ifndef GLOBE_NO_COAST
  if(bed> -14. && bed<8. && patchEdge>15384.) {
    float above=bed-waterlineOffset(relative);
    float wrack=(1.-smoothstep(1.,5.,above))*smoothstep(.56,.94,upTrue)*(1.-snow);
    float strand=smoothstep(-3.,-.7,bed);
    sortedBank(local,above,footprint,wrack*strand,d,tu,tv,albedo,normal,roughness);
    // Volcanic basalt coasts carry cool charcoal-slate sand & shingle with a
    // glassy wet swash mirror film reflecting the stormy sky and coastal waders!
    if(basaltCoastLight>.01) {
      float lum=dot(albedo,vec3(.2126,.7152,.0722));
      vec3 slateSand=mix(vec3(.195,.216,.230),vec3(.345,.368,.384),clamp(lum*2.35,0.,1.));
      float shallowMask=(1.-smoothstep(3.5,8.5,bed))*smoothstep(-14.,-8.,bed);
      albedo=mix(albedo,slateSand,basaltCoastLight*shallowMask*.94);
    }
    vec3 wet=albedo;
    float sheen=roughness;
    capillaryFilm(above,1.9,lens.x,wet,sheen);
    if(basaltCoastLight>.01) {
      float swashMirror=(1.-smoothstep(.05,2.8,above))*smoothstep(-.35,.05,above)*smoothstep(.76,.95,upTrue);
      sheen=mix(sheen,min(sheen,.085),basaltCoastLight*swashMirror*.94);
      wet=mix(wet,wet*1.42,basaltCoastLight*swashMirror*.55);
    }
    albedo=mix(albedo,wet,strand);
    roughness=mix(roughness,sheen,strand);
#ifdef SHORE_TRACKS_ENABLED
    if(shoreTrackCount>0)
      applyShoreTracks(relative,d,above,footprint,wrack*strand,albedo,normal,roughness,cavity);
#endif
  }
#endif
#ifndef GLOBE_NO_DESERT
#ifdef SHORE_TRACKS_ENABLED
  if(shoreTrackCount>0 && desert>.005 && footprint<.55) {
    float desertSandMask=max(sandy,smoothstep(.60,.94,fineness)*(1.-halite*.72))*
                         desert*smoothstep(.45,.85,upTrue)*(1.-snow);
    if(desertSandMask>.01)
      applyShoreTracks(relative,d,max(bed,25.),footprint,desertSandMask,albedo,normal,roughness,cavity);
  }
#endif
#endif
#ifndef GLOBE_NO_HIGHLAND
  float riftLand=highlandRegion(d)*(1.-snow);
  if (riftLand>.005 && bed>0.) {
    float bench=riftLand*(1.-smoothstep(85.,168.,bed))*smoothstep(.50,.86,upTrue);
    float apron=riftLand*clamp(eco.talus+scree+smoothstep(.50,.88,upTrue)*.65,0.,1.);
#ifndef GLOBE_ORBIT
    bool needApron=apron>.005 && footprint<16.;
#else
    bool needApron=false;
#endif
    if (bench>.005 || needApron) {
      vec3 east=normalize(cross(vec3(0,1,0),highlandAxis)), north=cross(highlandAxis,east);
      vec2 osX=dfDot3(materialOrigin,east), osY=dfDot3(materialOrigin,north);
      vec2 oShoreHi=vec2(osX.x,osY.x), oShoreLo=vec2(osX.y,osY.y);
      vec2 lShore=vec2(dot(materialPos,east),dot(materialPos,north));
      vec2 bHi,bLo; dfMul2(oShoreHi,oShoreLo,vec2(.010),bHi,bLo);
      float body=reliefValDF(bHi,bLo,lShore*.010);
      if(bench>.005) {
        vec2 rHi,rLo; dfMul2(oShoreHi,oShoreLo,vec2(.044),rHi,rLo);
        float ripple=reliefValDF(rHi,rLo,lShore*.044+2.3*body);
        float datum=bed+10.5*(body-.5)+3.2*(ripple-.5);
        // Bold terraced scalloped pale chalk-white & warm golden-ochre mineral
        // brine benches winding along the glacial rift shoreline (matching target).
        float whiteBand=max(exp(-abs(datum-12.0)*.065), .96*exp(-abs(datum-38.0)*.058));
        float ochreBand=exp(-abs(datum-78.0)*.038)*.96;
        float salt=bench*clamp(.42+1.15*whiteBand+.90*ochreBand,0.,1.)*smoothstep(.02,.36,body+.34*lens.y+.24*ripple);
        vec3 brineCol=mix(vec3(.64,.42,.15),vec3(.96,.95,.89),smoothstep(.10,.48,whiteBand*1.36+.24*body));
        albedo=mix(albedo,brineCol,salt);
        roughness=mix(roughness,.40,salt*.68);
        float brine=bench*(1.-smoothstep(.25,6.5,datum))*(.58+.42*body);
        albedo*=1.-.28*brine;
        roughness=mix(roughness,.05,brine);
        normal=normalize(mix(normal,d,.68*brine));
      }
#ifndef GLOBE_ORBIT
      if(needApron) {
        // Multi-scale angular volcanic basalt scree & slate-rubble breakup from
        // boot distance (0.3 m) through valley overlooks (500 m, footprint ~1-4 m)
        // so rift valley benches never look like smooth beige mud.
        vec2 oMacHi,oMacLo,oMChipHi,oMChipLo;
        dfMul2(oShoreHi,oShoreLo,vec2(.28),oMacHi,oMacLo);
        vec2 lMacro=lShore*.28+1.9*body;
        vec3 mFacet=reliefNoiseDF(oMacHi,oMacLo,lMacro);
        dfMul2(oMacHi.yx,oMacLo.yx,vec2(2.17),oMChipHi,oMChipLo);
        vec3 mChip=reliefNoiseDF(oMChipHi,oMChipLo,2.17*lMacro.yx+mFacet.x);
        float seenMacro=apron*(1.-smoothstep(3.2,16.,footprint));
        vec2 mTilt=sign(mFacet.x-.49)*mFacet.yz*.48+sign(mChip.x-.50)*mChip.zy*.28;
        vec3 mBend=east*mTilt.x+north*mTilt.y;
        normal=normalize(normal+.48*seenMacro*(mBend-normal*dot(mBend,normal)));
        vec3 slateScree=mix(vec3(.044,.050,.058),vec3(.138,.140,.138),mChip.x*.62+mFacet.x*.38);
        float screeMask=seenMacro*(1.-bench*.72);
        albedo=mix(albedo,slateScree,.52*screeMask);
        cavity*=1.-.28*seenMacro*(1.-smoothstep(.03,.18,abs(mFacet.x-.49)));
        if(footprint<.65) {
          vec2 oRubHi,oRubLo,oChipHi,oChipLo;
          dfMul2(oShoreHi,oShoreLo,vec2(3.7),oRubHi,oRubLo);
          vec2 lRubble=lShore*3.7+2.4*body;
          vec3 facet=reliefNoiseDF(oRubHi,oRubLo,lRubble);
          dfMul2(oRubHi.yx,oRubLo.yx,vec2(2.39),oChipHi,oChipLo);
          vec3 chip=reliefNoiseDF(oChipHi,oChipLo,2.39*lRubble.yx+facet.x);
          vec2 tilt=sign(facet.x-.48)*facet.yz+.32*sign(chip.x-.51)*chip.zy;
          float resolved=apron*(1.-smoothstep(.06,.65,footprint));
          vec3 bend=east*tilt.x+north*tilt.y;
          normal=normalize(normal+.62*resolved*(bend-normal*dot(bend,normal)));
          cavity*=1.-.42*resolved*(1.-smoothstep(.02,.13,abs(facet.x-.48)));
          albedo=mix(albedo,mix(vec3(.032,.038,.044),vec3(.155,.152,.142),chip.x),.68*resolved*(1.-bench*.55));
        }
      }
#endif
    }
  }
#endif
  float haliteBrine = 0.;
#if !defined(GLOBE_ORBIT) && !defined(GLOBE_NO_DESERT)
  // Polygonal evaporite salt-crust plates with organic ragged crystalline
  // pressure ridges, micro-crevice shadows, granular crystal pitting, pale
  // turquoise brine hollows, and frosted shoreline efflorescence (0.3 m - vista).
  if (halite > .001 && footprint < 24.) {
    float seenMid   = 1. - smoothstep(.65, 6.5, footprint);
    float seenSub   = 1. - smoothstep(.20, 2.2, footprint);
    float seenFine  = 1. - smoothstep(.025, .32, footprint);
    float seenGrain = 1. - smoothstep(.018, .35, footprint);
    float seenMicro = 1. - smoothstep(.003, .055, footprint);
    vec2 crustUV = ergOrigin + ergMetres;
    vec2 drift = vec2(growthVal(crustUV * .031),
                      growthVal(crustUV * .043 + 32.)) - .5;
    vec2 warpMid = vec2(growthVal(crustUV * .13 + 11.3 + 2.2 * drift),
                        growthVal(crustUV * .17 + 47.1 - 2.0 * drift)) - .5;
    vec2 wrinkles = vec2(growthVal(crustUV * .52 + 1.4 * warpMid),
                         growthVal(crustUV * .69 + 7. - 1.3 * warpMid)) - .5;
    vec2 crinkle = (seenMid > 0. || seenSub > 0. || seenFine > 0.)
                       ? vec2(growthVal(crustUV * 2.6 + 19.),
                              growthVal(crustUV * 3.3 + 43.)) - .5
                       : vec2(0.);
    // Shattered multi-scale irregular evaporite crust slabs floating over luminous
    // pale-turquoise shallow brine channels & pools — ZERO regular Voronoi honeycomb!
    // Each fracture layer uses an irrational rotation, anisotropic stretch, and strong
    // multi-octave domain warping so plate sizes vary wildly (1-15 m) with broken edges.
    mat2 rotA = mat2(.82, -.57, .57, .82);
    mat2 rotB = mat2(.36, .93, -.93, .36);
    vec2 pMacro = (rotA * (ergMetres + 5.4 * drift + 2.1 * warpMid + .55 * wrinkles)) * vec2(1.0, 1.46);
    vec2 oMacro = (rotA * ergOrigin) * vec2(1.0, 1.46);
    vec2 pSub   = (rotB * (ergMetres + 2.6 * drift + 1.35 * warpMid + .42 * wrinkles)) * vec2(1.36, .82);
    vec2 oSub   = (rotB * ergOrigin) * vec2(1.36, .82);
    vec2 pChip  = (ergMetres + 1.15 * warpMid + .30 * wrinkles + .08 * crinkle) * vec2(.88, 1.24);
    vec2 oChip  = ergOrigin * vec2(.88, 1.24);
    vec4 plate    = haliteCell(pMacro, oMacro, .078);
    vec4 subPlate = haliteCell(pSub + vec2(4.3, -2.7), oSub, .23);
    vec4 shard    = seenSub > 0. ? haliteCell(pChip + vec2(-1.9, 3.1), oChip, .62)
                                 : vec4(1., 0., 0., .5);
    vec4 crystal = (seenMid > 0. || seenGrain > 0.) ? sandGrain(ergMetres, ergOrigin, 1.45, ergDx, ergDy) : vec4(.5);
    vec4 microSalt = seenMicro > 0. ? sandGrain(ergMetres, ergOrigin, 5.2, ergDx, ergDy) : vec4(.5);
    vec4 powder = sandGrain(ergMetres, ergOrigin, .052, ergDx, ergDy);
    // Smooth cell-hash weights across Voronoi boundaries so adjacent salt
    // plates never show a razor-sharp 1-pixel albedo/roughness step edge.
    float plateHash = mix(.5, plate.w, smoothstep(.0, .18, plate.x));
    float subHash = mix(.5, subPlate.w, smoothstep(.0, .09, subPlate.x));
    // Organic FBM shatter/lagoon field carves wide pale-turquoise brine pools & irregular
    // eroded gaps between large solid crust sheets and small shattered white chips.
    float lagoonA = growthField(crustUV * .044 + 1.9 * drift).x;
    float lagoonB = growthField(crustUV * .115 + 1.5 * warpMid + vec2(19.4, 7.2)).x;
    float shatter = smoothstep(.22, .84, .58 * lagoonA + .42 * lagoonB);
    float erodedEdge = .45 + 1.15 * crystal.r + .48 * wrinkles.x + .22 * crinkle.x;
    // Narrow, crisp turquoise brine fissures between thick chalk-white plates
    // up close (kept bit-exact with CPU evaporiteBrineMask at vistaW == 0),
    // transitioning smoothly at aerial footprints (128 m overlook) into bold,
    // thick chalk-white upturned mud-crack slabs over dark brine-cracked fissures.
    float vistaW = smoothstep(.08, .55, footprint);
    float aerialW = smoothstep(.09, .34, footprint) * (1. - smoothstep(2.4, 9.5, footprint));
    float macroSlabVar = growthVal(crustUV * .018 + vec2(31.7, 13.4));
    float gapA = ((.035 + .13 * shatter) + .17 * vistaW) * erodedEdge * (.48 + .52 * smoothstep(.20, .78, powder.r + .4 * plateHash));
    float gapB = ((.028 + .14 * shatter) + .12 * vistaW) * erodedEdge * smoothstep(.28, .80, lagoonB + .40 * (1. - plateHash));
    float gapC = (.020 + .10 * shatter) * erodedEdge * smoothstep(.46, .88, shatter + .32 * subHash);
    // Brine fills each gap to a crisp waterline at the crust lip, softened
    // only by the pixel so the edge stays clean from 0.3 m to the vista.
    float lipAA = max(.012, 1.35 * footprint);
    float brineA = (1. - smoothstep(max(.025, gapA) - lipAA, max(.025, gapA) + lipAA, plate.x)) * seenMid;
    float brineB = (1. - smoothstep(max(.018, gapB) - lipAA, max(.018, gapB) + lipAA, subPlate.x)) * seenMid * smoothstep(.28, .78, lagoonB + .34 * (1. - plateHash));
    float brineC = (1. - smoothstep(max(.010, gapC) - lipAA, max(.010, gapC) + lipAA, shard.x)) * seenSub * smoothstep(.44, .84, shatter + .28 * subHash);
    // Open shallow turquoise brine lagoons where eroded crust breaks apart completely.
    float innerBasin = smoothstep(.32, .80, halite);
    float openPool = smoothstep(.82, .86, .55 * lagoonA + .45 * lagoonB + .20 * (1. - plateHash) - .18 * crystal.r) * innerBasin;
    float brineMask = clamp(max(max(brineA, .84 * brineB), max(.68 * brineC, openPool)), 0., 1.);
    // Crisp, narrow upturned 3D salt pressure ridges (inner steep bevel + gentle
    // outer saucer dish) — never a wide 70-degree cliff that shadows the plate!
    float rOutA = max(.08, (.26 + .34 * vistaW) * erodedEdge);
    float bevelA = smoothstep(max(.02, gapA), gapA + (.07 + .12 * vistaW) * erodedEdge, plate.x) *
                   (1. - smoothstep(gapA + (.05 + .10 * vistaW) * erodedEdge, gapA + (.14 + .24 * vistaW) * erodedEdge, plate.x)) * seenMid;
    float rimA = smoothstep(max(.03, gapA * .8), gapA + (.10 + .16 * vistaW) * erodedEdge, plate.x) *
                 (1. - smoothstep(gapA + (.10 + .16 * vistaW) * erodedEdge, gapA + rOutA, plate.x)) * seenMid;
    float dishA = (1. - smoothstep(gapA + rOutA * .6, gapA + rOutA * 2.2, plate.x)) *
                  smoothstep(gapA + .06 * erodedEdge, gapA + .14 * erodedEdge, plate.x) * seenMid;
    float rOutB = max(.06, (.18 + .22 * vistaW) * erodedEdge);
    float bevelB = smoothstep(max(.015, gapB), gapB + (.05 + .08 * vistaW) * erodedEdge, subPlate.x) *
                   (1. - smoothstep(gapB + (.04 + .06 * vistaW) * erodedEdge, gapB + (.10 + .16 * vistaW) * erodedEdge, subPlate.x)) * seenMid *
                   smoothstep(.28, .78, lagoonB + .34 * (1. - plateHash));
    float rimB = smoothstep(max(.02, gapB * .8), gapB + (.07 + .10 * vistaW) * erodedEdge, subPlate.x) *
                 (1. - smoothstep(gapB + (.07 + .10 * vistaW) * erodedEdge, gapB + rOutB, subPlate.x)) * seenMid *
                 smoothstep(.28, .78, lagoonB + .34 * (1. - plateHash));
    // Aerial (128 m overlook) bold upturned mud-crack slab relief: thick curled
    // chalk-white pressure-ridge flanges cupping warm cream-ivory & pale-mint
    // saucer bowls and casting crisp directional overhang shadows into dark
    // warm-umber brine-cracked fissures (strictly gated on aerialW so 0.3 m
    // close-ups and CPU evaporiteBrineMask parity stay 100% untouched).
    float aerialGapA = (.24 + .32 * shatter) * (.68 + .52 * macroSlabVar) * (.64 + .54 * crystal.r + .32 * wrinkles.x);
    float aerialGapB = (.14 + .18 * shatter) * (.62 + .52 * crystal.r + .28 * wrinkles.y);
    // Keep bold primary ~13 m slabs dominant; only occasional deep fractures split them.
    float bAerialGate = smoothstep(.62, .92, lagoonB + .32 * (1. - plateHash));
    float aerialCrackA = (1. - smoothstep(max(.10, aerialGapA) - lipAA, max(.10, aerialGapA) + lipAA, plate.x)) * seenMid;
    float aerialCrackB = (1. - smoothstep(max(.06, aerialGapB) - lipAA, max(.06, aerialGapB) + lipAA, subPlate.x)) * seenMid * bAerialGate;
    float aerialFissure = clamp(max(aerialCrackA, .70 * aerialCrackB), 0., 1.) * aerialW;
    float aLipW = .44 + .28 * erodedEdge;
    float aCurlW = 1.85 + 1.15 * erodedEdge;
    float aOuterA = smoothstep(aerialGapA * .80, aerialGapA + .32 * aLipW, plate.x) *
                    (1. - smoothstep(aerialGapA + .38 * aLipW, aerialGapA + aLipW, plate.x)) * seenMid;
    float aCurlA  = smoothstep(aerialGapA + .24 * aLipW, aerialGapA + .95 * aLipW, plate.x) *
                    (1. - smoothstep(aerialGapA + .95 * aLipW, aerialGapA + aLipW + aCurlW, plate.x)) * seenMid;
    float aBowlA  = smoothstep(aerialGapA + .75 * aLipW, aerialGapA + aLipW + 1.35 * aCurlW, plate.x) * seenMid;
    float aLipWB  = .28 + .20 * erodedEdge;
    float aCurlWB = .95 + .60 * erodedEdge;
    float aOuterB = smoothstep(aerialGapB * .80, aerialGapB + .32 * aLipWB, subPlate.x) *
                    (1. - smoothstep(aerialGapB + .38 * aLipWB, aerialGapB + aLipWB, subPlate.x)) * seenMid * bAerialGate;
    float aCurlB  = smoothstep(aerialGapB + .24 * aLipWB, aerialGapB + .95 * aLipWB, subPlate.x) *
                    (1. - smoothstep(aerialGapB + .95 * aLipWB, aerialGapB + aLipWB + aCurlWB, subPlate.x)) * seenMid * bAerialGate;
    float aerialRim = clamp(max(aOuterA + .92 * aCurlA, .72 * (aOuterB + .86 * aCurlB)), 0., 1.) * aerialW * (1. - aerialFissure);
    // Close up the crust shatters into organic 1-2 m polygonal salt plates
    // (strongly domain-warped — zero ruler-straight Voronoi lines!). Each plate
    // curls up at its rim into a crisp 3D white crystalline pressure ridge
    // dropping steeply into narrow recessed turquoise brine cracks.
    float seenTile = 1. - smoothstep(.045, .60, footprint);
    vec4 tile = vec4(1., 0., 0., .5);
    mat2 rotC = mat2(.57, .82, -.82, .57);
    if (seenTile > 0.) {
      vec2 tileWarp = .75 * warpMid + .32 * wrinkles + .14 * crinkle + .045 * (crystal.rg - .5);
      tile = haliteCell(rotC * (ergMetres + tileWarp), rotC * ergOrigin, .78);
    }
    float tileLipAA = max(.008, 1.2 * footprint);
    float tileW = .018 + .020 * crystal.r;
    float tileCrack = (1. - smoothstep(tileW - tileLipAA, tileW + tileLipAA, tile.x)) * seenTile * (1. - brineMask);
    float tileBevel = smoothstep(tileW, tileW + .035, tile.x) * (1. - smoothstep(tileW + .028, tileW + .085, tile.x)) * seenTile * (1. - brineMask);
    float tileRidge = smoothstep(tileW + .015, tileW + .055, tile.x) * (1. - smoothstep(tileW + .065, tileW + .20, tile.x)) * seenTile * (1. - brineMask);
    float tileDish  = (1. - smoothstep(tileW + .06, tileW + .36, tile.x)) *
                      smoothstep(tileW + .04, tileW + .10, tile.x) * seenTile * (1. - brineMask);
    float totalRidge = clamp(max(max(max(rimA, .82 * rimB), .95 * tileRidge) * (1. - brineMask), aerialRim), 0., 1.);
    // Balanced 3D upturned ridge normals: crisp bevel right at the crack lip,
    // gentle saucer curl behind the crest, and fine crystalline salt grit —
    // capped so away-facing rims never turn into broad dark-grey cliff blotches.
    vec2 gradA = transpose(rotA) * plate.yz;
    vec2 gradB = transpose(rotB) * subPlate.yz;
    vec2 gradC = transpose(rotC) * tile.yz;
    vec3 gradWorldA = normalize(ergU * gradA.x + ergV * gradA.y + 1e-5 * tu);
    vec3 gradWorldB = normalize(ergU * gradB.x + ergV * gradB.y + 1e-5 * tu);
    float sunInA = dot(gradWorldA, sun);
    float sunInB = dot(gradWorldB, sun);
    float curlLit = clamp(max(aCurlA * smoothstep(-.15, .68, sunInA),
                              .70 * aCurlB * smoothstep(-.15, .68, sunInB)), 0., 1.) * aerialW;
    float curlShade = clamp(max(aCurlA * smoothstep(.05, .75, -sunInA),
                                .65 * aCurlB * smoothstep(.05, .75, -sunInB)), 0., 1.) * aerialW;
    float lipOverhangShadow = clamp(max(
        smoothstep(aerialGapA - .12, aerialGapA + .46 * aLipW, plate.x) *
        (1. - smoothstep(aerialGapA + .38 * aLipW, aerialGapA + 1.35 * aLipW, plate.x)) *
        smoothstep(-.12, .58, -sunInA) * seenMid,
        .68 * smoothstep(aerialGapB - .08, aerialGapB + .40 * aLipWB, subPlate.x) *
        (1. - smoothstep(aerialGapB + .32 * aLipWB, aerialGapB + 1.15 * aLipWB, subPlate.x)) *
        smoothstep(-.12, .58, -sunInB) * seenMid * bAerialGate), 0., 1.) * aerialW;
    vec2 closeGrad = (gradA * (.72 * bevelA - .22 * dishA) +
                      gradB * (.55 * bevelB - .16 * rimB) +
                      (crystal.rg - .5) * (.58 * seenGrain) +
                      (microSalt.rg - .5) * (.52 * seenMicro) +
                      gradC * (.88 * tileBevel - .24 * tileDish - .45 * tileCrack)) * (1. - .92 * brineMask);
    // Aerial slab curl: outer edge drops steeply into crack (-gradA), wide inner
    // upturned flange curls smoothly down into the dished saucer bowl (+gradA).
    vec2 aerialGrad = (gradA * (-.74 * aOuterA + .58 * aCurlA) +
                       gradB * (-.50 * aOuterB + .38 * aCurlB) +
                       (crystal.rg - .5) * (.22 * seenMid)) * (1. - .88 * aerialFissure);
    vec2 ridgeGrad = mix(closeGrad, aerialGrad, aerialW);
    float gLen = length(ridgeGrad);
    float gCap = mix(.95, .78, aerialW);
    if (gLen > gCap) ridgeGrad *= gCap / gLen;
    vec3 ridgeNormal = normalize(d + (ergU * ridgeGrad.x + ergV * ridgeGrad.y));
    normal = normalize(mix(normal, ridgeNormal, halite * .92));
    // Bright sunlit warm-cream/chalk-white crystalline crust slabs contrasting cleanly
    // against recessed dark warm-umber brine-cracked fissures (aerial) and luminous
    // turquoise brine (close).
    float plateTone = .55 * plateHash + .45 * subHash;
    vec3 closeWhite = mix(vec3(.99, .965, .905), vec3(.86, .835, .765), plateTone * .54 + .30 * crystal.g + .16 * tile.w);
    vec3 aerialBowlCol = mix(vec3(.92, .855, .745), vec3(.78, .725, .625), plateTone * .62 + .38 * crystal.g);
    vec3 crustWhite = mix(closeWhite, mix(vec3(.96, .92, .84), aerialBowlCol, .68 * aBowlA), aerialW);
    vec3 brineShallow = mix(vec3(.48, .85, .86), vec3(.26, .72, .77), smoothstep(.20, .82, lagoonA * .6 + powder.g * .4));
    vec3 brineDeep = mix(vec3(.16, .54, .60), vec3(.32, .74, .77), crystal.b);
    float brineDepth = clamp(smoothstep(.25, .92, brineMask) * (.55 + .45 * (1. - plate.x / max(.08, gapA))), 0., 1.);
    vec3 brineCol = mix(brineShallow, brineDeep, .55 * brineDepth);
    // Faint pale icy-turquoise/mint mineral blush inside depressed crust bowls.
    float mintBowl = innerBasin * smoothstep(.38, .84, powder.r + .28 * (1. - plateHash));
    vec3 mintBlush = mix(brineShallow, vec3(.60, .82, .79), aerialW);
    vec3 plateColor = mix(crustWhite, mintBlush, mix(.12, .26 * (.35 + .65 * aBowlA), aerialW) * mintBowl);
    plateColor *= 1. + seenGrain * (.15 * (crystal.b - .5)) + seenMicro * (.18 * (microSalt.b - .5));
    // Raised curled 3D salt crust pressure ridges glow crisp frosty chalk-white!
    vec3 ridgeSalt = vec3(1.00, .985, .94) * (.96 + .10 * crystal.b);
    plateColor = mix(plateColor, ridgeSalt, .94 * totalRidge);
    plateColor = mix(plateColor, vec3(1.00, .995, .965), .68 * curlLit);
    // Gentle warm taupe-cream shading on the shadowed inner curl so 3D cup depth reads cleanly without grey blotches.
    plateColor *= 1. - .16 * curlShade;
    // Close-up turquoise brine channels vs deep dark warm-umber brine-cracked fissures at 128 m.
    float closeBrineW = smoothstep(.18, .72, brineMask) * (1. - .92 * aerialW);
    plateColor = mix(plateColor, brineCol, closeBrineW);
    // Subtle pale aqua mineral sheen inside wide open brine pools at aerial scale.
    plateColor = mix(plateColor, mix(brineCol, vec3(.52, .78, .76), .60), openPool * aerialW * .65);
    // Deep warm-umber & dark brine-mud fissures carving bold 3D polygonal slabs at 128 m!
    vec3 aerialCrackCol = mix(vec3(.20, .17, .135), vec3(.14, .24, .23), .30 * innerBasin * smoothstep(.35, .82, lagoonA));
    plateColor = mix(plateColor, aerialCrackCol, .92 * aerialFissure * (1. - .55 * openPool));
    vec3 crackBrine = mix(vec3(.22, .62, .66), brineShallow, .52);
    plateColor = mix(plateColor, crackBrine, .92 * tileCrack);
    // Thick bright crusty white efflorescence collar right along the dune bank shoreline.
    float rimHalo = smoothstep(.18, .44, halite) * (1. - smoothstep(.52, .82, halite));
    float frothNoise = .68 + .64 * crystal.r;
    plateColor = mix(plateColor, vec3(.99, .98, .95), clamp(.90 * rimHalo * frothNoise, 0., .96));
    // Crisp crevice shadow strictly inside recessed brine cracks & directional overhang lips.
    float crackAO = clamp(1. - .38 * tileCrack - (.28 + .14 * vistaW) * brineMask * (1. - openPool) * (1. - .72 * aerialW)
                             - .48 * aerialFissure * (1. - openPool) - .46 * lipOverhangShadow, .34, 1.);
    plateColor *= crackAO;
    float panMask = smoothstep(.14, .54, halite);
    albedo = mix(albedo, plateColor, panMask);
    // Glossy specular brine in recessed cracks/pools vs rough chalky white salt crust.
    float plateRough = mix(mix(.74, .88, plateTone), .93, totalRidge);
    plateRough = mix(plateRough, .09, max(smoothstep(.22, .75, brineMask) * (1. - .75 * aerialW), .85 * tileCrack));
    plateRough = mix(plateRough, .32, aerialFissure * (1. - openPool));
    plateRough = mix(plateRough, .12, openPool * aerialW);
    plateRough = mix(plateRough, .88, clamp(rimHalo * 1.1, 0., 1.));
    plateRough = clamp(plateRough + .10 * (crystal.a - .5) * seenGrain + .08 * (microSalt.a - .5) * seenMicro, .08, .95);
    roughness = mix(roughness, plateRough, panMask);
    cavity = mix(cavity, clamp(crackAO * (.94 + .20 * totalRidge + .14 * curlLit + .08 * (crystal.g - .5) * seenGrain), .36, 1.20), panMask);
    haliteBrine = max(brineMask * (1. - .75 * aerialW), max(aerialFissure, openPool));
  }
#endif
#ifndef GLOBE_ORBIT
  // Stage 2A: Close-range (< 6.0 m) pure-ALU Procedural POM & Macro Ground Relief.
  // Strictly early-outs beyond 6.0 m (0.000 ms vista cost, zero vista pixel drift).
  if (range < kPmFadeEnd && uMicroPom > .5 && skirt <= 0. && snow < .995) {
    float pmFade = microPomFade(range);
    float pmNv = max(dot(view, soilNormal), 0.);
    float pmGraze = smoothstep(.04, .24, pmNv);
    float pmSalt = smoothstep(.16, .52, halite) * (1. - smoothstep(.22, .72, haliteBrine));
    float pmSand = desert * max(sandy, smoothstep(.80, .94, fineness)) *
                   (1. - smoothstep(.14, .48, halite)) * (1. - mesaWall);
    float pmShoreNear = (1. - desert) * (1. - snow) *
                        (1. - smoothstep(1.2, 4.2, bed)) * smoothstep(-.6, .02, bed) *
                        (1. - smoothstep(.25, .60, forest));
    float pmRip = max(max(mud, tidalWet),
                      max(pmShoreNear, smoothstep(.48, .85, wetness) * (1. - forest) * (1. - desert))) *
                  (1. - halite) * (1. - desert) * (1. - snow);
    float pmFor = max(max(forest, organic),
                      max(monsoon * smoothstep(.52, .88, upTrue), wlMask)) *
                  (1. - desert) * (1. - snow) * (1. - clearingPool) * (1. - pmRip * .85);
    vec4 pmW = vec4(pmSand, pmSalt, pmRip, pmFor);
    float pmSum = pmW.x + pmW.y + pmW.z + pmW.w;
    if (pmSum > .01 && pmFade * pmGraze > .005) {
      pmW /= max(pmSum, 1e-4);
      float pmStrength = min(pmSum, 1.) * pmFade * pmGraze * (1. - snow);
      // Exact orthonormal tangent coordinate frame (constant per tile, zero cube-corner shear!):
      // Desert uses the quantized dune-wind basis (ergU, ergV); other biomes use an
      // orthonormal frame tangent to the tile's radial normal (normalize(materialOrigin)).
      vec3 cU, cV;
      if (pmW.x + pmW.y > .5) {
        cU = ergU;
        cV = ergV;
      } else {
        vec3 tileUp = normalize(materialOrigin + vec3(0., 1e-4, 0.));
        vec3 axRef = abs(tileUp.z) < .85 ? vec3(0., 0., 1.) : vec3(1., 0., 0.);
        cU = normalize(cross(axRef, tileUp));
        cV = cross(tileUp, cU);
      }
      vec3 pmU = normalize(cU - soilNormal * dot(cU, soilNormal));
      vec3 pmV = normalize(cV - soilNormal * dot(cV, soilNormal));
      vec2 baseOriginM = vec2(dot(materialOrigin, cU), dot(materialOrigin, cV));
      vec2 baseLocalM  = vec2(dot(surfacePoint, cU), dot(surfacePoint, cV));

      PmCtx ctx;
      ctx.weights = pmW;
      ctx.wind2D = vec2(1., 0.);
      ctx.mossAmt = clamp(max(moss, mossShare), 0., 1.);
      ctx.wetness = clamp(max(wetness, max(tidalWet, mud)), 0., 1.);
      ctx.wMid   = 1. - smoothstep(.008, .045, footprint);
      ctx.wFine  = 1. - smoothstep(.0022, .016, footprint);
      ctx.wMicro = 1. - smoothstep(.0008, .0065, footprint);
      // Skip unused splits per biome to keep register pressure low in full globe shaders.
      pmSplitRot(baseOriginM, baseLocalM, kPmRot1, 1., ctx.oR1, ctx.lR1);
      pmSplitRot(baseOriginM, baseLocalM, kPmRot2, 1., ctx.oR2, ctx.lR2);
      // Use constant quantized (ergU, ergV) coordinates directly (never rotate a 500 km origin per-pixel!).
      ctx.oW = ivec2(round(baseOriginM));
      ctx.lW = baseLocalM;
      // Pre-evaluate slow domain warps & biome packets ONCE per pixel (constant across 2 cm shift!).
      ctx.warp1 = vec2(pmValC1(ctx.oR1 * 2, ctx.lR1 * 2.) - .5,
                       pmValC1(ctx.oR1 * 2, ctx.lR1 * 2. + vec2(17.1, -9.3)) - .5);
      ctx.warp2 = vec2(pmValC1(ctx.oR2 * 7, ctx.lR2 * 7. + vec2(11.3, -4.7)) - .5,
                       pmValC1(ctx.oR2 * 7, ctx.lR2 * 7. + vec2(-13.7, 21.4)) - .5);
      ctx.pkt = pmW.x > .001 ? (.26 + .74 * smoothstep(.18, .82, pmValC1(ctx.oR2 * 2, ctx.lR2 * 2. + .95 * ctx.warp1))) : 1.;
      ctx.forkMix = pmW.x > .001 ? smoothstep(.14, .86, pmValC1(ctx.oR1 * 2, ctx.lR1 * 2. + vec2(7.2, -3.9) + .85 * ctx.warp1)) : 0.;
      ctx.sandBend = pmW.x > .001 ? (pmValC1(ctx.oR1, ctx.lR1 + vec2(-11.4, 5.8)) - .5) : 0.;
      ctx.saltWarp3x = pmW.y > .001 ? (pmValC1(ctx.oR1 * 19, ctx.lR1 * 19. + vec2(4.2, 8.7)) - .5) : 0.;
      ctx.saltWarp3y = pmW.y > .001 ? (pmValC1(ctx.oR1 * 19, ctx.lR1 * 19. + vec2(-9.1, 3.4)) - .5) : 0.;
      ctx.pocket = pmW.z > .001 ? smoothstep(.30, .76, pmValC1(ctx.oR2 * 3, ctx.lR2 * 3.)) : 0.;
      ctx.hummock = pmW.w > .001 ? pmValC1(ctx.oR1 * 6, ctx.lR1 * 6. + .6 * vec2(ctx.warp1.x, ctx.warp2.x)) : .5;
      ctx.humus = pmW.w > .001 ? clamp(wlMask, 0., 1.) : 0.;
      ctx.wCrumb = 1. - smoothstep(.0018, .0065, footprint);
      ctx.wFibre = 1. - smoothstep(.0009, .0034, footprint);

      float pmDepth = dot(pmW, vec4(.017, .019, .020, .025)) * pmStrength;
      // Clamped view-ray tangent travel prevents grazing-angle stepping or stretch.
      vec3 travel3D = -(view - soilNormal * pmNv) * (pmDepth / max(pmNv, .36));
      vec2 maxDuv = vec2(dot(travel3D, cU), dot(travel3D, cV));

      // Ultra-fast adaptive linear march + secant crossing (forest uses 3-step + 2-tap analytic normal!).
      bool pureForestPom = pmW.w > .95;
      int steps = pureForestPom ? int(mix(3., 2., smoothstep(1.2, 5.5, range)))
                                : int(mix(7., 3., smoothstep(1.2, 5.5, range)));
      float lo = 0., hi = 1., hLo = 0., hHi = 0.;
      for (int i = 1; i <= steps; ++i) {
        hi = float(i) / float(steps);
        hHi = pmHeightFast(ctx, hi * maxDuv);
        if (1. - hi <= hHi) break;
        lo = hi; hLo = hHi;
      }
      if (!pureForestPom) {
        float mid = .5 * (lo + hi);
        float hm = pmHeightFast(ctx, mid * maxDuv);
        if (1. - mid > hm) { lo = mid; hLo = hm; }
        else { hi = mid; hHi = hm; }
      }
      // Smooth sub-step linear crossing eliminates stepping with zero extra taps.
      float dLo = (1. - lo) - hLo;
      float dHi = (1. - hi) - hHi;
      float tHit = (dLo > 0. && dHi <= 0.) ? mix(lo, hi, clamp(dLo / max(dLo - dHi, 1e-4), 0., 1.)) : hi;
      tHit = clamp(tHit, 0., 1.);
      vec2 hitDuv = tHit * maxDuv;
      PmSample hit;
      vec2 pmGrad;
      if (pureForestPom) {
        // Exact 2-tap single-pass analytic gradients via reliefCell -> <= 0.45 ms at 1080p!
        vec2 r1 = ctx.lR1 + kPmRot1 * hitDuv;
        vec2 r2 = ctx.lR2 + kPmRot2 * hitDuv;
        vec2 pC = r1 * 24. + vec2(.8 * ctx.warp2.x, -.6 * ctx.warp1.x);
        vec2 flC = floor(pC);
        vec3 c1 = reliefCell(ctx.oR1 * 24 + ivec2(flC), pC - flC);
        vec3 fC = vec3(.5, 0., 0.);
        if (ctx.wMid > 0.) {
          vec2 pF = r2 * 78.;
          vec2 flF = floor(pF);
          fC = reliefCell(ctx.oR2 * 78 + ivec2(flF), pF - flF);
        }
        float rSign = c1.x < .5 ? 1. : -1.;
        float ridge = 1. - abs(c1.x * 2. - 1.);
        float strand = ridge * ridge;
        vec2 dStrandR1 = (4. * ridge * rSign) * c1.yz * 24.;
        float mW = clamp(ctx.mossAmt + .35 * smoothstep(.45, .80, ctx.hummock), 0., 1.);
        float mossTuft = .55 * ctx.hummock + .45 * c1.x;
        float lobe = mix(.36, .15, ctx.humus);
        float h = clamp(.08 + .34 * ctx.hummock +
                        lobe * mix(strand, mossTuft, mW) +
                        .18 * mix(.5, fC.x, ctx.wMid), 0., 1.);
        vec2 gradR1 = lobe * mix(dStrandR1, .65 * c1.yz * 24., mW);
        vec2 gradR2 = .18 * ctx.wMid * fC.yz * 78.;
        pmGrad = transpose(kPmRot1) * gradR1 + transpose(kPmRot2) * gradR2;
        hit.h = h;
        hit.ao = clamp(.34 + .74 * smoothstep(.12, .78, h), .32, 1.08);
        hit.fissure = 0.; hit.rim = 0.; hit.meniscus = 0.; hit.peb = 0.; hit.pebHash = .5;
        hit.crest = strand;
        hit.mossMicro = mW * smoothstep(.34, .74, mossTuft);
        hit.grainFine = .52 * c1.x + .48 * fC.x;
      } else {
        hit = pmEval(ctx, hitDuv);
        float eps = clamp(footprint * .85, .0010, .011);
        float hX = pmEval(ctx, hitDuv + vec2(eps, 0.)).h;
        float hY = pmEval(ctx, hitDuv + vec2(0., eps)).h;
        pmGrad = vec2(hX - hit.h, hY - hit.h) / eps;
      }
      // Woodland humus: crumbs, crevices and fibres at their true slope, under
      // the moss rather than through it.
      PmHumus hum = PmHumus(0., vec2(0.), 0., 0., 0., .5);
      float humW = ctx.humus * pmW.w * (1. - .85 * hit.mossMicro);
#if !defined(GLOBE_PURE_DESERT) && !defined(GLOBE_NO_WOODLAND)
      if (humW > .01 && ctx.wCrumb > .003) {
        hum = pmHumus(ctx, ctx.lR1 + kPmRot1 * hitDuv, ctx.lR2 + kPmRot2 * hitDuv);
        hit.h = clamp(hit.h + humW * (hum.mm - 1.1) * .04, 0., 1.);
        hit.ao *= 1. - .30 * humW * hum.crevice;
      }
#endif
      float normalGain = dot(pmW, vec4(1.62, 1.35, 1.35, 1.75));
      vec3 pomNormal = normalize(normal - (pmU * pmGrad.x + pmV * pmGrad.y) * (pmDepth * normalGain) -
                                 (pmU * hum.slope.x + pmV * hum.slope.y) * (humW * pmStrength));

      // Riparian glossy water-meniscus pooling flattens normals inside recessed hollows.
      if (hit.meniscus > .01)
        pomNormal = normalize(mix(pomNormal, soilNormal, .82 * hit.meniscus * pmStrength));
      normal = normalize(mix(normal, pomNormal, pmStrength));

      // Crisp POM micro-self-shadowing toward sun (forest derives micro-occlusion from hit.ao + normal).
      float pmNl = dot(soilNormal, sun);
      if (!pureForestPom && pmNl > .03 && lit > .005) {
        vec3 sunTravel3D = (sun - soilNormal * pmNl) * (pmDepth / max(pmNl, .22));
        vec2 sunDuv = vec2(dot(sunTravel3D, cU), dot(sunTravel3D, cV));
        float dz = max(.04, (1. - hit.h) * .5);
        float b1 = pmHeightFast(ctx, hitDuv + sunDuv * .55) - (hit.h + dz * 1.0);
        float b2 = pmHeightFast(ctx, hitDuv + sunDuv) - (hit.h + dz * 2.0);
        float blocker = max(0., max(b1, b2));
        float shGain = dot(pmW, vec4(.60, .76, .56, .72));
        lit *= 1. - shGain * pmStrength * smoothstep(.022, .20, blocker);
      } else if (pureForestPom) {
        lit *= mix(1., clamp(.55 + .55 * hit.h, .48, 1.), pmStrength * .72);
      }

      // Biome-tuned micro-albedo, cavity AO & roughness calibration.
      cavity = clamp(cavity * mix(1., hit.ao, pmStrength * .88), .18, 1.18);

      // Desert sand: sunlit golden quartz crests, soft warm troughs, tactile sand grains.
      if (pmW.x > .01) {
        float w = pmW.x * pmStrength;
        float crestTone = mix(.87, 1.09, smoothstep(.16, .84, hit.crest));
        float grainMod = .91 + .19 * hit.grainFine;
        albedo *= mix(1., crestTone * grainMod, w);
        roughness = mix(roughness, clamp(roughness + .14 * (.5 - hit.grainFine) - .05 * hit.crest, .34, .88), w);
      }
      // Desert salt flat: deep dark-brine mud-crack seams + rough matte crystalline salt crust.
      if (pmW.y > .01) {
        float w = pmW.y * pmStrength;
        vec3 brineSeam = vec3(.075, .125, .122);
        vec3 frostyRim = vec3(.98, .97, .94) * (.92 + .16 * hit.grainFine);
        albedo *= mix(1., .84 + .28 * hit.grainFine, w * (1. - hit.fissure));
        albedo = mix(albedo, frostyRim, w * hit.rim * .68);
        albedo = mix(albedo, brineSeam, w * smoothstep(.20, .82, hit.fissure) * .90);
        // Keep crystalline salt plates and raised lips crisp chalky-matte (no glossy plastic bevel!).
        float saltCrustR = mix(.86, .96, clamp(.5 * hit.rim + .5 * hit.grainFine, 0., 1.));
        roughness = mix(roughness, saltCrustR, w * (1. - hit.fissure) * .88);
        roughness = mix(roughness, .15, w * smoothstep(.28, .84, hit.fissure) * .90);
      }
      // Riparian shore: wet mineral gravel pebbles + glossy sky-mirroring water meniscus.
      if (pmW.z > .01) {
        float w = pmW.z * pmStrength;
        vec3 pebTone = mix(vec3(.075, .072, .068), vec3(.28, .22, .15), hit.pebHash);
        albedo = mix(albedo, pebTone * (.85 + .30 * hit.grainFine), w * hit.peb * .55);
        albedo *= mix(1., .70, w * hit.meniscus);
        roughness = mix(roughness, mix(.42, .22, hit.peb), w * (1. - hit.meniscus) * .65);
        roughness = mix(roughness, .048, w * hit.meniscus * .92);
      }
      // Woodland & jungle floor: dark humus crumbs, warm russet duff flecks, velvety moss relief.
      if (pmW.w > .01) {
        float w = pmW.w * pmStrength;
        vec3 darkCrumb = vec3(.014, .009, .006);
        vec3 russetDuff = vec3(.105, .054, .019);
        vec3 mossTint = mix(vec3(.024, .068, .013), vec3(.065, .135, .022), hit.grainFine);
        float troughM = 1. - smoothstep(.14, .56, hit.h);
        albedo = mix(albedo, darkCrumb, w * troughM * .62);
        albedo = mix(albedo, russetDuff, w * hit.crest * (1. - hit.mossMicro) * .48);
        albedo = mix(albedo, mossTint, w * hit.mossMicro * .62);
        albedo *= mix(1., .80 + .40 * hit.grainFine, w * .55);
        float dampFloorR = mix(mix(.62, .28, monsoon * ctx.wetness), .84, ctx.humus);
        roughness = mix(roughness, mix(dampFloorR, .93, max(hit.mossMicro, hit.crest * .6)), w * .70);
        if (humW > .01) {
          float hw = humW * pmStrength;
          // Crumb tops dry matte and each its own brown; crevices stay damp
          // and near black; needles russet, stalks straw.
          albedo *= mix(1., .74 + .52 * hum.tone, hw * hum.crumb * .75);
          albedo = mix(albedo, vec3(.010, .007, .005), hw * hum.crevice * .34);
          vec3 fibreTone = hum.tone < .5 ? mix(vec3(.105, .050, .018), vec3(.21, .115, .045), hum.tone * 2.)
                                         : mix(vec3(.17, .12, .065), vec3(.30, .23, .13), hum.tone * 2. - 1.);
          albedo = mix(albedo, fibreTone, hw * hum.fibre * .82);
          roughness = mix(roughness, .90 + .07 * hum.tone, hw * hum.crumb * .85);
          roughness = mix(roughness, .44, hw * hum.crevice * .60);
          roughness = mix(roughness, .58, hw * hum.fibre * .75);
        }
      }
    }
  }
#endif
  // Normal detail finer than a pixel widens the lobe instead of aliasing
  // into streaks at grazing view (Kaplanyan-Hoffman filtering).
  vec3 dnx = dFdx(normal), dny = dFdy(normal);
  roughness = sqrt(roughness * roughness + min(.5 * (dot(dnx, dnx) + dot(dny, dny)), .18));
  // Distant dry rocky and forested slopes are macro-rough: they do not hold
  // a coherent dielectric mirror lobe at grazing angles toward a low sun.
  roughness = mix(roughness, max(roughness, .86), distantSlope * (1. - snow) * land);
  float NoL = max(dot(normal, sun), 0.), NoV = clamp(dot(normal, view), 1e-4, 1.);
  vec3 thermalEmission=vec3(0.);
  if(thermalCount>0) thermalEmission=thermalRock(relative,1.-cavity,0.,albedo,roughness);
  float alpha = max(roughness * roughness, .003);
  vec3 f0 = weatherF0*mix(vec3(.035), vec3(.022), max(wetness, snow));
  float canopySpec = max(crowns, smoothstep(0., .35, distantCanopy));
  float roughMirror = 1. - smoothstep(.55, .90, roughness) * smoothstep(.08, .45, footprint) * (1. - snow) * land;
  vec3 mirrorTerm = (NoL > 0. && lit > .0001) ? fresnelSchlick(f0, max(dot(view, halfway), 0.)) : f0;
  mirrorTerm = mix(f0, mirrorTerm, roughMirror) * (1. - .88 * canopySpec);
  vec3 direct = (NoL > 0. && lit > .0001)
      ? (albedo * (1. - mirrorTerm) +
         mirrorTerm * PI * distributionGGX(max(dot(normal, halfway), 0.), alpha) * visibilityGGX(NoV, NoL, alpha)) * NoL
      : vec3(0.);
  // Light spreads under the surface of snow, ice, crystalline salt and sand:
  // keep dune slip faces rich and deeply contrasted while sunlit windward crests
  // carry a warm backlit silica rim sheen and upturned salt ridges glow luminous ivory.
  float saltSSS = .50 * halite * smoothstep(.35, .75, roughness);
  float scatter = max(max(snow, .26 * sandy), saltSSS);
  if ((scatter > 0. || (sandy * desert > 0. && NoL > .02)) && lit > .0001) {
    float wrap = max(0., (dot(normal, sun) + .36) / 1.36) - NoL;
    vec3 glow = mix(mix(vec3(1.05, .60, .26), vec3(.98, .96, .90), smoothstep(.05, .35, saltSSS)),
                    vec3(.42, .78, .96), snow) * albedo;
    float silicaRim = sandy * desert * pow(1. - NoV, 3.2) * (.35 + .65 * pow(max(dot(view, -sun), 0.), 2.2)) * smoothstep(.02, .35, NoL);
    direct += scatter * (.46 * wrap + .22 * pow(max(dot(view, -sun), 0.), 4.) * (1. - NoL)) * glow +
              silicaRim * vec3(.42, .28, .12) * albedo;
  }
#ifndef GLOBE_ORBIT
  float sparkle = max(max(sandy * (1. - wetness), snow), .85 * halite) * (1. - smoothstep(.01, .85, footprint));
  if (sparkle > .01 && NoL > 0. && lit > .0001) {
    // Size grains by the geometric mean of the pixel axes. At grazing view the
    // long axis alone would stretch each grain across several pixels.
    float grainsLit=glints(materialPos,normal,halfway,sqrt(length(smoothPx)*length(smoothPy)));
    if(sandy>.5 && footprint<.013) {
      vec2 uv=vec2(dot(surfacePoint,chartU),dot(surfacePoint,chartV));
      uv+=driftM.xy;
      // Sample grain speckle at sub-millimetre scales so individual 256x256
      // white-noise texels are never magnified into screen-space squares at 0.3 m.
      float lod1=max(0.,log2(max(1.,footprint*3584.)));
      float lod2=max(0.,log2(max(1.,footprint*7424.)));
      vec2 uv1=mat2(.8387,-.5446,.5446,.8387)*uv;
      vec2 uv2=mat2(.3907,.9205,-.9205,.3907)*uv;
      float coarse=textureLod(grain,uv1*14.,lod1).g;
      float fine=textureLod(grain,uv1*14.,lod1).a;
      float quartz=textureLod(grain,uv2*29.,lod2).a;
      float grainsResolved=1.-smoothstep(.002,.013,footprint);
      direct*=1.+grainsResolved*(.14*(coarse-.5)+.14*(fine-.5)+.12*(quartz-.5));
      grainsLit=mix(grainsLit,grainsLit*.45+smoothstep(.92,.996,quartz)*.20,grainsResolved);
    }
    vec3 glintTint = mix(mix(vec3(1.9), vec3(3.1, 2.1, .92), sandy), vec3(2.8, 3.0, 3.1), halite);
    direct+=grainsLit*sparkle*glintTint*NoL;
  }
#endif
  float occlusion = clamp(skyVisible * mix(.55, 1., cavity), 0., 1.);
  ForestLight stand=forestSample(relative,normal);
  lit*=mix(1.,stand.sunT,volumeShare);
  skyVisible*=stand.skyT;
  float alpineLift = highlandRegion(d);
  vec3 snowBounce=snow>0.?snow*mix(vec3(.10,.23,.39),vec3(.68,.76,.84),alpineLift)*skyIrradiance(d,d,sun)*(1.-.60*lit*NoL)*occlusion:vec3(0);
  // Crisp bright neutral alpine skylight bounce on shaded rift chalk strata &
  // shoreline evaporite brine terraces so white geological features stay crisp.
  float brightMineral = alpineLift * (1. - snow) * smoothstep(.36, .74, dot(albedo, vec3(.3, .55, .15)));
  snowBounce += brightMineral * albedo * skyIrradiance(d, d, sun) * (.98 * (1. - .55 * lit * NoL) * occlusion);
  // Several leaf layers stand between a monsoon floor and the sky. Diffuse
  // light there is a few percent of the open field; sun flecks stay bright.
  float understory=monsoon*(1.-distant)*(1.-stand.skyT*stand.skyT);
  vec3 radiance = snowBounce + direct * sunLight * lit + (1.-.45*understory)*(albedo*stand.bounce*occlusion +
                  surfaceAmbient(albedo, f0, roughness, normal, view, d, occlusion*stand.skyT));
  radiance+=albedo*sunLight*crownScatter;
#ifndef GLOBE_ORBIT
  // Stage 2: Close-range (< 3.8 m) micro-optical surface shading (band-limited
  // grain/salt/wet-mica micro-glints, velvet Charlie-sheen rim fuzz on moss &
  // organic duff/bark, and wet thin-film clearcoat micro-specular sheen).
  // Strictly zero beyond 3.8 m so vistas and distant flight stay untouched.
  if (range < 3.8 && uMicroOptics > .5) {
    float closeOptics = 1. - smoothstep(1.8, 3.8, range);
    float microPx = sqrt(length(smoothPx) * length(smoothPy));
    float NoH = max(dot(normal, halfway), 0.);
    float VoH = max(dot(view, halfway), 0.);

    // 1. Band-limited sunlit grain & wet mica micro-glints (sand, salt, snow, damp stone/mud).
    float wetMicaMask = clamp(max(wetness, max(mud, tidalWet)) * (1. - snow) * (.55 + .45 * max(grit, loose)), 0., 1.);
    float closeGlintMask = max(max(max(sandy, halite * 1.15), snow), wetMicaMask * .82) *
                           (1. - smoothstep(.003, .035, microPx)) * closeOptics;
    if (closeGlintMask > .01 && NoL > 0. && lit > .0001) {
      vec3 mg = microGlintRGB(materialPos, normal, halfway, microPx, halite, wetMicaMask);
      vec3 gCol = mix(mix(vec3(2.2, 1.85, 1.35), vec3(2.9, 2.2, 1.1), sandy),
                      vec3(2.8, 3.1, 3.3), max(halite, wetMicaMask * .65));
      radiance += mg * closeGlintMask * gCol * sunLight * lit * NoL * .55;
    }

    // 2. Velvet grazing rim fuzz (Charlie sheen) on moss, forest humus & organic bark,
    //    plus subtle Oren-Nayar back-scatter micro-contrast on porous close-up soil/sand.
    float velvetMask = clamp(max(max(moss, mossShare), (forest * .58 + organic * .42) * (1. - sandy)) *
                             (1. - wetness * .52) * (1. - snow), 0., 1.) * closeOptics;
    if (velvetMask > .01) {
      float cD = microCharlieD(.44, NoH);
      float graze = pow(1. - NoV, 2.7);
      float wrapL = max(0., (dot(normal, sun) + .36) / 1.36);
      vec3 fuzzCol = mix(albedo * vec3(1.15, 1.28, .95) + vec3(.025, .042, .012),
                         vec3(.12, .24, .038), clamp(max(moss, mossShare) * 1.25, 0., 1.));
      radiance += fuzzCol * velvetMask *
                  (sunLight * lit * (.24 * cD * wrapL + .30 * graze * wrapL) +
                   skyIrradiance(d, d, sun) * graze * .52 * occlusion * stand.skyT);
    }
    if (NoL > 0. && lit > .0001) {
      // Oren-Nayar micro-roughness back-scatter on dry porous close-up ground/sand/salt.
      float onMask = smoothstep(.52, .92, roughness) * (1. - wetness * .7) * closeOptics;
      if (onMask > .01) {
        float s2 = roughness * roughness;
        float A = 1. - .5 * (s2 / (s2 + .33));
        float B = .45 * (s2 / (s2 + .09));
        vec3 vProj = normalize(view - normal * NoV + 1e-5);
        vec3 lProj = normalize(sun - normal * NoL + 1e-5);
        float cosPhi = max(0., dot(vProj, lProj));
        float sinA = sqrt(max(0., 1. - min(NoV, NoL) * min(NoV, NoL)));
        float tanB = sqrt(max(0., 1. - max(NoV, NoL) * max(NoV, NoL))) / max(max(NoV, NoL), .05);
        float onFactor = clamp(A + B * cosPhi * sinA * tanB, .78, 1.28);
        radiance += albedo * (onFactor - 1.) * sunLight * lit * NoL * onMask * .55;
      }
    }

    // 3. Wet thin-film micro-specular sheen on damp stones, mud & shoreline edges.
    float wetFilm = clamp(max(max(wetness, mud), max(tidalWet, sheen)) * (1. - snow), 0., 1.) * closeOptics;
    if (wetFilm > .02) {
      float men = microMeniscus(materialPos, microPx);
      float filmPatch = smoothstep(.24, .76, men + .32 * wetFilm);
      float coatRough = mix(.22, .052, wetFilm * filmPatch);
      float coatAlpha = coatRough * coatRough;
      float fCoat = .022 + .978 * pow(1. - NoV, 5.);
      vec3 coatDirect = (NoL > 0. && lit > .0001)
          ? vec3(.022 + .978 * pow(1. - VoH, 5.)) * PI *
                distributionGGX(NoH, coatAlpha) * visibilityGGX(NoV, NoL, coatAlpha) * NoL * sunLight * lit
          : vec3(0.);
      vec3 refl = reflect(-view, normal);
      vec3 coatSky = skyIrradiance(refl, d, sun) * fCoat * occlusion * stand.skyT * 1.35;
      float iridMask = smoothstep(.70, .98, 1. - NoV) * max(mud, tidalWet) * .10;
      vec3 thinTint = mix(vec3(1.), vec3(.94, 1.05, 1.10), iridMask);
      radiance += (coatDirect * .78 + coatSky * .42) * thinTint * wetFilm * filmPatch;
    }
  }
#endif
#if !defined(GLOBE_ORBIT) && !defined(GLOBE_NO_GATE)
  if(clearingPool>0.) {
    vec2 across=vec2(dot(poolDelta,gateAlong),dot(poolDelta,gateAcross));
    // Two rotated, drifting lattices so no cell of either reads on the film.
    vec2 r1=mat2(.80,-.60,.60,.80)*across*vec2(2.3,4.1)+vec2(.11,.17)*time;
    vec2 r2=mat2(.28,.96,-.96,.28)*across*vec2(5.7,3.3)-vec2(.19,.07)*time;
    vec2 ripple=mat2(.80,.60,-.60,.80)*growthField(r1).yz*vec2(2.3,4.1)+
                .45*mat2(.28,-.96,.96,.28)*growthField(r2).yz*vec2(5.7,3.3);
    vec3 filmNormal=normalize(d-.0012*(ripple.x*gateAlong+ripple.y*gateAcross));
    normal=normalize(mix(normal,filmNormal,clearingPool));
    roughness=mix(roughness,.022,clearingPool);
    vec3 reflection=reflect(-view,filmNormal);
    vec3 sky=nightMirror(skyReflection(reflection,d,sun,.022),d);
    // Project the reflected ray into the near canopy. Neighbouring points
    // on the water look through different gaps in the sunlit crown; the
    // rest of the mirror holds the dark underside of the leaves.
    vec3 crown=relative+reflection*(8./max(.22,dot(reflection,d)));
    float opening=canopyOpening(crown,d,sun);
    float gap=smoothstep(.02,.42,opening)*mix(.62,1.,stand.skyT);
    vec3 leaves=sunLight*vec3(.020,.038,.020)*(.38+.62*opening);
    vec3 skyMirror=sky*1.65+sunLight*vec3(1.12,1.06,.88)*(.42+.58*opening);
    sky=mix(leaves,skyMirror,gap);
    float fresnel=.18+.82*pow(1.-max(.0,dot(view,filmNormal)),3.4);
    // Shallow dark-tannin creek water mirrors the luminous sky opening cleanly.
    vec3 body=albedo*.44*(stand.bounce+.26*sunLight*lit)*(1.-fresnel);
    radiance=mix(radiance,body+sky*fresnel,clearingPool);
  }
#endif
  // Sunlit sand throws warm light back at whatever stands in it, beyond the
  // grey ground the sky probe assumes. Both shadowed mesa walls and shaded
  // barchan dune slip faces glow warm ochre-sienna instead of turning olive-blue.
  float sunUpDesert = max(dot(d, sun), 0.);
  radiance += albedo * vec3(.39, .17, .02) * sunLight * (mesaGlow * sunUpDesert * .5 * (1. - dot(normal, d)) * occlusion);
  float desertShadow = desert * (1. - lit * smoothstep(.02, .22, NoL)) * sunUpDesert;
  float sandMask = desert * (1. - smoothstep(.14, .52, halite)) * (1. - mesaWall);
  float sandShadow = sandMask * (1. - lit * smoothstep(.02, .22, NoL)) * sunUpDesert;
  radiance += albedo * vec3(.16, .065, .011) * sunLight * sandShadow * occlusion;
  if (sandMask > .05) {
    // Neutralize cool cyan sky-dome tint across ALL shaded desert sand & dune-pan
    // slopes so shadowed slip faces read as velvety warm amber-chocolate, never teal-green.
    float lumS = dot(radiance, vec3(.28, .54, .18));
    vec3 warmShadow = vec3(lumS) * vec3(1.32, .86, .48);
    radiance = mix(radiance, warmShadow, clamp(sandShadow * .64, 0., .64));
  }
  float saltDry = halite * (1. - smoothstep(.18, .65, haliteBrine));
  if (saltDry > .02) {
    // Translucent crystalline halite subsurface wrap scattering lifts sunlit
    // chalk-white slabs & upturned rims cleanly under low raking sun while
    // keeping recessed dark brine fissures deeply shadowed.
    float wrapSalt = max(0., (dot(normal, sun) + .45) / 1.45);
    float saltSSS = saltDry * lit * wrapSalt * (.26 + .20 * (1. - smoothstep(.05, .38, NoL)));
    radiance += albedo * vec3(1.03, .98, .90) * sunLight * saltSSS * occlusion;
  }
  if (halite > .05 && desertShadow > .01) {
    // Neutralize excessive cyan-teal sky IBL on shadowed white evaporite salt crust
    // so shaded white salt reads as natural cool-ivory/pale-slate shadow, never blue water!
    radiance += albedo * vec3(.22, .16, .10) * sunLight * halite * desertShadow * occlusion;
    float lumH = dot(radiance, vec3(.28, .54, .18));
    vec3 ivoryShadow = vec3(lumH) * vec3(.98, .99, 1.00);
    radiance = mix(radiance, ivoryShadow, clamp(halite * desertShadow * .78, 0., .78));
  }
  radiance += headlampSurface(relative, normal, view, albedo, roughness, f0);
#ifndef GLOBE_ORBIT
  if (nightWeight > 0. && monsoon > .25 && distant < .95) {
    // Subtle, non-repeating nocturnal bioluminescent mycelium & spore flecks
    // nestled in damp monsoon forest humus and shaded roots.
    vec3 mp = materialPos * 1.15;
    float hA = fract(sin(dot(floor(mp * 3.7), vec3(127.1, 311.7, 74.7))) * 43758.5453);
    vec3 fA = fract(mp * 3.7) - .5;
    float dotA = smoothstep(.24, .04, length(fA - (vec3(hA, fract(hA * 17.3), fract(hA * 41.7)) - .5) * .55));
    float patchM = smoothstep(.78, .96, hA) * dotA;
    float damp = smoothstep(.25, .75, monsoon) * (1. - smoothstep(18., 85., length(relative))) * (1. - distant);
    float pulse = .72 + .28 * sin(time * 1.35 + hA * 31.4);
    vec3 bioTint = mix(vec3(.07, .82, .64), vec3(.22, .95, .52), fract(hA * 13.7));
    radiance += bioTint * (nightWeight * damp * patchM * pulse * .22);
  }
#endif

#ifndef GLOBE_NO_SURVEY
  if (patchEdge < 19600.) {
    // Hand the shading over to the survey before the meshes meet.
    float reach = 1. - smoothstep(16000., 19600., patchEdge);
    vec3 east = normalize(vec3(d.y, -d.x, 0.)), north = cross(east, d);
    vec3 pa, pn; float pr;
    patchSurface(elevation, outcropStone, local, bed, pa, pn, pr);
    pn = normalize(east * pn.x + d * pn.y + north * pn.z);
    float pl = max(dot(pn, sun), 0.);
    vec3 seam = pa * (pl * sunLight * lit + skyIrradiance(pn, d, sun) * skyVisible);
    radiance = mix(radiance, seam, reach);
    albedo=mix(albedo,pa,reach);
    normal=mix(normal,pn,reach);
  }
#endif
  radiance=mix(radiance,radiance*vec3(.051,.049,.047),smoothstep(.02,.74,fire.x));
  radiance+=vec3(2.5,.28,.018)*fire.y;
  storeMaterial(mix(albedo,albedo*vec3(.051,.049,.047),smoothstep(.02,.74,fire.x)),normal,roughness);
  color = vec4(radiance + thermalEmission, 1.);
}
#endif
)GLSL";
}
inline const std::string globeFragment = globeFragmentSource();

// Everything a lit surface shader needs beyond its own material: the star,
// the cascades, the sky probe, the planet-wide height field and the sea
// state. Terrain, the Tide Gate and Brackwater all apply the same bundle.
struct SurfaceLighting {
  const RenderFrame &frame;
  const ShadowBindings &shadows;
  const SkyProbeBindings &sky;
  const SkyIBL &ibl;
  GLuint farHeight, grain;
  // Twelve wave trains: direction and phase, then amplitude and wavelength.
  const std::array<float, 48> &waveVectors, &waveForms;
  // The fluid grid around the viewer, for the shaders that draw water.
  const WaterBindings *water = nullptr;
  GLuint columnMap = 0;
  const WeatheringBindings *weathering = nullptr;
  MarineLight marine{};
  canopy::Bindings forest{};
  float nightW = nightWeightFromSunElev(dot(unit(frame.eye), frame.sun));
  V3 moonLight = surfaceMoonLight(frame) +
                 scotopicMoonLight(frame, frame.moonDirection, frame.moonIrradiance);
  V3 moon2Light = scotopicMoonLight(frame, frame.moon2Direction, frame.moon2Irradiance);
  V3 nightAmbient = nocturnalSkyBounce(frame);
  float microDetailScale = 1.f;
  // Takes five texture units starting at `unit`.
  void apply(Program &shader, int unit) const {
    if (weathering) weathering->bind(shader,grain);
    else shader.set("weatherLive",0.f);
    forest.bind(shader);
    marine.bind(shader);
    if (columnMap) glBindTextureUnit(19, columnMap);
    shader.set("sun", frame.sun);
    shader.set("sunTint", sky.sunTransmittance * (1.f - frame.sunOcclusion));
    shader.set("sunOcclusion", frame.sunOcclusion);
    shader.set("moonDirection", frame.moonDirection);
    shader.set("moonLight", moonLight);
    shader.set("moon2Direction", frame.moon2Direction);
    shader.set("moon2Light", moon2Light);
    shader.set("nightAmbient", nightAmbient);
    shader.set("nightWeight", nightW);
    shader.set("headlampPosRange", frame.headlamp.originRel.x, frame.headlamp.originRel.y,
               frame.headlamp.originRel.z, frame.headlamp.range);
    shader.set("headlampDirIntensity", frame.headlamp.direction.x, frame.headlamp.direction.y,
               frame.headlamp.direction.z, frame.headlamp.intensity * nightW);
    shader.set("headlampColorCone", frame.headlamp.color.x, frame.headlamp.color.y,
               frame.headlamp.color.z, frame.headlamp.outerCos);
    Shadows::bind(shader, shadows, frame.eyeD, unit);
    ibl.bind(shader, sky, unit + 1, unit + 2);
    glActiveTexture(GL_TEXTURE0 + unit + 3);
    glBindTexture(GL_TEXTURE_CUBE_MAP, farHeight);
    glUniform1i(shader.loc("farHeight"), unit + 3);
    // The nearest cascade gathers casters this far toward the star.
    shader.set("cascadeReach", 2.2f * shadows.splits[0] / 1.6f + 2500);
    glActiveTexture(GL_TEXTURE0 + unit + 4);
    glBindTexture(GL_TEXTURE_2D, grain);
    glUniform1i(shader.loc("grain"), unit + 4);
    glUniform4fv(shader.loc("waveVector[0]"), 12, waveVectors.data());
    glUniform4fv(shader.loc("waveForm[0]"), 12, waveForms.data());
    if (shader.loc("materialOrigin") >= 0) {
      const Axis eye = frame.eyeD;
      Axis origin{std::floor(eye.x/1024.)*1024., std::floor(eye.y/1024.)*1024.,
                  std::floor(eye.z/1024.)*1024.};
      shader.set("materialOrigin", origin.render());
      shader.set("eyeInMaterial", (eye-origin).render());
    }
    shader.set("rainWetness", sky.wetness);
    static const float microOpticsEnabled =
        std::getenv("OUTCROP_NO_MICRO_DETAIL") == nullptr ? 1.f : 0.f;
    shader.set("uMicroOptics", microDetailScale >= .75f ? microOpticsEnabled : 0.f);
    static const float microPomEnabled =
        std::getenv("OUTCROP_NO_MICRO_POM") == nullptr ? 1.f : 0.f;
    shader.set("uMicroPom", microDetailScale >= .75f ? microPomEnabled : 0.f);
    shader.set("sculptPhase",
               float(std::fmod(.6180339887498949 * double(frame.frameIndex), 1.)));
    bindWater(shader);
  }
  void bindWater(Program &shader) const {
    if (shader.loc("waterWindow") < 0)
      return;
    // Samplers of two kinds may not share a unit, live or not.
    glUniform1i(shader.loc("waterSurface"), 15);
    glUniform1i(shader.loc("waterShape"), 16);
    bool live = water && water->live;
    shader.set("hasShelf",int(live && water->coastalStage));
    if(live && water->coastalStage) {
      glBindTextureUnit(27,water->coastalStage);
      glBindTextureUnit(28,water->coastalMotion);
    }
    shader.set("waterWindow", live ? water->centreX : 0.f, live ? water->centreZ : 0.f, live ? water->halfExtent : 1.f,
               live ? 1.f : 0.f);
    if (!live)
      return;
    shader.set("waterEast", water->east);
    shader.set("waterNorth", water->north);
    shader.set("waterEye", water->eye);
    shader.set("waterGrid", water->anchorX, water->anchorZ, water->cell, 1.f / water->side);
    shader.set("waterClock", water->time, water->depth, water->plane, 0.f);
    glBindTextureUnit(15, water->surface);
    glBindTextureUnit(16, water->shape);
    if(shader.loc("voxelBed")>=0) glBindTextureUnit(18,water->bed);
    if(shader.loc("waterWetAge")>=0)
      glBindTextureUnit(29,water->wetAge);
  }
};
// The atmosphere resolve reads shell depth along with every other opaque
// surface. Match the additional short-range haze in the far-crown shader at the
// handoff.
inline std::string shellFragmentSource(bool withVoxels) {
  return std::string("#version 460 core\n") +
         (withVoxels ? "" : "#define SHELL_NO_VOXEL\n") +
         tileCrownGLSL + (withVoxels ? voxelVolumesGLSL : "") +
         shellTransitionGLSL + R"GLSL(
#ifdef SHELL_NO_VOXEL
layout(early_fragment_tests) in;
#endif
// Pixels the skin hands to other passes stay transparent instead of
// discarding. Only columns over a voxel excavation discard, so the cut floor
// stays visible through the shell.
layout(binding=1) uniform sampler2DArray canopyMap;
uniform vec3 sun;
uniform float rainWetness;
in vec3 rel,up,lookup,skyLight,sunLight,site;
in float crownHeight;
in vec3 parentUV;
flat in float parentShare;
out vec4 color;
// Simplex noise with its gradient, hashed per lattice point so it never
// repeats. Four corners and full-rate float hashing keep it cheap.
vec3 latticeGradient(vec3 c) {
  vec3 p=fract(c*vec3(.1031,.1030,.0973));
  p+=dot(p,p.yxz+33.33);
  return fract((p.xxy+p.yxx)*p.zyx)*2.-1.;
}
vec4 simplexNoise(vec3 x) {
  vec3 s=floor(x+dot(x,vec3(1./3.)));
  vec3 x0=x-s+dot(s,vec3(1./6.));
  vec3 e=step(vec3(0),x0-x0.yzx);
  vec3 i1=e*(1.-e.zxy), i2=1.-e.zxy*(1.-e);
  vec3 x1=x0-i1+1./6., x2=x0-i2+1./3., x3=x0-.5;
  vec4 w=max(.6-vec4(dot(x0,x0),dot(x1,x1),dot(x2,x2),dot(x3,x3)),0.);
  vec3 g0=latticeGradient(s), g1=latticeGradient(s+i1),
       g2=latticeGradient(s+i2), g3=latticeGradient(s+1.);
  vec4 d=vec4(dot(g0,x0),dot(g1,x1),dot(g2,x2),dot(g3,x3));
  vec4 w2=w*w, w4=w2*w2, t=-8.*w2*w*d;
  return 32.*vec4(dot(w4,d),t.x*x0+t.y*x1+t.z*x2+t.w*x3+
                            w4.x*g0+w4.y*g1+w4.z*g2+w4.w*g3);
}
// Rounded crowns meet in sharp crevices. Adds one octave of planet-fixed
// noise and returns nothing once the octave has faded out.
struct Crowns { vec3 slope; float gap; };
void crownOctave(inout Crowns c, vec3 at, mat3 turn, float wave, float lift, float fade) {
  // An unresolved octave still darkens the canopy by its mean gap share.
  if(fade<=0.) { c.gap+=.53*lift; return; }
  vec4 n=simplexNoise(turn*at/wave);
  float billow=sqrt(n.x*n.x+.02);
  float gap=1.-smoothstep(.14,.40,billow);
  c.slope+=fade*lift*(n.x/billow/wave)*(transpose(turn)*n.yzw);
  c.gap+=mix(.53,gap,fade)*lift;
}
void main() {
#ifndef SHELL_NO_VOXEL
  // Transparent shell fragments also write depth. Open the column above
  // lost roots so the original canopy cannot cover a carved floor.
  if(voxelCount>0 && voxelSkin(rel-normalize(up)*crownHeight)) discard;
#endif
  float range=length(rel);
  vec2 crown=texture(canopyMap,lookup).rg;
  if(parentShare>0.) crown=mix(crown,texture(canopyMap,parentUV).rg,parentShare);
  // The stored height is conditional on cover. Thinning stands step down to
  // the ground, so stand edges shade as walls.
  float stand=crown.r*64.*min(1.,crown.g*2.5);
  float relief=stand-crownHeight;
  vec3 dx=dFdx(rel)+up*dFdx(relief),dy=dFdy(rel)+up*dFdy(relief);
  // Area footprint of the pixel on the canopy. Each octave fades out before it
  // drops below two pixels along the shorter axis of a grazing view.
  float footprint=sqrt(length(dFdx(rel))*length(dFdy(rel)));
  if(crownHeight<=0. || crown.g<.002 || shellDice(gl_FragCoord.xy)>=shellShare(range)) {
    color=vec4(0);
    return;
  }
  // An edge-on quad has no area. Fall back on the local vertical.
  vec3 n=cross(dx,dy);
  n=normalize((dot(n,up)<0.?-n:n)+up*1e-6);
  // The tile bake carries stands and groves. Crown clusters and single crowns
  // follow here.
  const mat3 turnA=mat3(.00,.80,.60,-.80,.36,-.48,-.60,-.48,.64);
  const mat3 turnB=turnA*turnA;
  Crowns c=Crowns(vec3(0),0.);
  crownOctave(c,site,turnA,150.,16.,1.-smoothstep(37.,90.,footprint));
  crownOctave(c,site+vec3(23.,59.,-41.),turnB,55.,10.,1.-smoothstep(14.,33.,footprint));
  float cover=min(1.,crown.g*1.6);
  vec3 slope=c.slope-up*dot(c.slope,up);
  n=normalize(n-slope*cover);
  // Crevices between crowns lose sky and sun. The mean gap share is .53 at
  // every distance, so the average tone holds as octaves fade.
  float gap=c.gap/26.;
  float occlusion=mix(1.,(1.-.78*gap)/(1.-.78*.53),cover);
  // Taller stands carry lighter, yellower crowns.
  vec3 albedo=mix(vec3(.050,.090,.047),vec3(.066,.091,.034),smoothstep(.25,.6,crown.r))*
              (.83+.37*crown.r);
  vec4 proxy=tileCrown(rel);
  albedo=mix(albedo,vec3(.045,.055+proxy.b*.18,.033),proxy.g*proxy.a);
  float sunFacing=max(0.,dot(n,sun));
  vec3 radiance=albedo*occlusion*(skyLight*(.55+.45*dot(n,up))+
                                  sunLight*(.13+.87*sunFacing)*mix(1.,.55+.45*occlusion,.6));
  float haze=(1.-exp(-range*.00034))*(.45+.45*rainWetness)*(1.-smoothstep(12000.,18000.,range));
  color=vec4(mix(radiance,skyLight*vec3(.70,.85,.86),haze),crown.g);
}
)GLSL";
}
inline const std::string shellFragment = shellFragmentSource(true);
inline const std::string shellFragmentFast = shellFragmentSource(false);
// Projection for the scene pass of a frame, in either depth convention.
inline Matrix sceneProjection(const RenderFrame &frame) {
  if (frame.reversedZ)
    return perspectiveReversedZ(frame.fov, frame.aspect, frame.nearZ,
                                frame.jitterX, frame.jitterY);
  Matrix m = perspective(frame.fov, frame.aspect, frame.nearZ, frame.farZ);
  m.e[8] = -frame.jitterX;
  m.e[9] = -frame.jitterY;
  return m;
}
inline GLenum sceneDepthFunc(const RenderFrame &frame) {
  return frame.reversedZ ? GL_GREATER : GL_LESS;
}
// Rewrites a reversed scene depth buffer in the conventional mapping, for a
// pass that has not moved to reversed depth yet. Infinite reversed depth holds
// near / z, and conventional depth is linear in that.
class ConventionalDepth {
  Program convert{R"GLSL(#version 460 core
void main() { gl_Position = vec4(vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2. - 1., 0., 1.); }
)GLSL",
                  R"GLSL(#version 460 core
uniform sampler2D reversed;
uniform float scale;
void main() { gl_FragDepth = min(1., (1. - texelFetch(reversed, ivec2(gl_FragCoord.xy), 0).r) * scale); }
)GLSL"};
  GLuint framebuffer = 0, vao = 0, depth = 0;
  int width = 0, height = 0;

public:
  ConventionalDepth() {
    glGenFramebuffers(1, &framebuffer);
    glGenTextures(1, &depth);
    glGenVertexArrays(1, &vao);
  }
  ConventionalDepth(const ConventionalDepth &) = delete;
  ~ConventionalDepth() {
    glDeleteFramebuffers(1, &framebuffer);
    glDeleteTextures(1, &depth);
    glDeleteVertexArrays(1, &vao);
  }
  // Leaves its own framebuffer bound and the depth test at GL_LESS.
  GLuint from(GLuint reversed, int w, int h, const RenderFrame &frame) {
    glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
    if (w != width || h != height) {
      width = w;
      height = h;
      glBindTexture(GL_TEXTURE_2D, depth);
      glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, w, h, 0,
                   GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
      for (auto key : {GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER})
        glTexParameteri(GL_TEXTURE_2D, key, GL_NEAREST);
      for (auto key : {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T})
        glTexParameteri(GL_TEXTURE_2D, key, GL_CLAMP_TO_EDGE);
      glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D,
                             depth, 0);
      glDrawBuffer(GL_NONE);
      glReadBuffer(GL_NONE);
    }
    glViewport(0, 0, w, h);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_ALWAYS);
    glDepthMask(GL_TRUE);
    convert.use();
    convert.set("scale", frame.farZ / (frame.farZ - frame.nearZ));
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, reversed);
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glDepthFunc(GL_LESS);
    return depth;
  }
};
} // namespace planet
