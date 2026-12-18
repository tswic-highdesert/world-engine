#pragma once
#include "planet_vent_shrimp.hpp"

namespace planet::ocean {
// The rolling textures are addressed in metres from a snapped tangent-plane
// origin. Sampling outside their footprint falls back to the offshore field.
inline constexpr char localCoordinates[] = R"GLSL(
uniform dvec3 gridOrigin;
uniform vec3 gridEast,gridNorth,wind10;
uniform ivec2 gridKey;
vec2 gridXY(dvec3 p) {
  vec3 d=vec3(p-gridOrigin);
  return vec2(dot(d,gridEast),dot(d,gridNorth));
}
)GLSL";

inline const std::string breakingCompute =
    std::string("#version 460 core\n") + chartSampling + localCoordinates +
    oceanTideGLSL + field::oceanCurrentGLSL + R"GLSL(
layout(local_size_x=8,local_size_y=8) in;
layout(rg16f,binding=0) writeonly uniform image2D newFoam;
layout(rgba16f,binding=1) writeonly uniform image2D sunDeflection;
layout(binding=7) uniform sampler2D oldFoam;
layout(binding=5) uniform sampler2DArray provinces;
layout(binding=22) uniform usampler2D previousImpact;
uniform vec3 oldEast,oldNorth,sun;
uniform dvec3 oldOrigin;
uniform float deltaTime,historyValid,clockTime;
uniform int emitSlot,coldStart,hasShelf;
layout(binding=27) uniform sampler2D coastalStage;
layout(binding=28) uniform sampler2D coastalMotion;
uniform vec3 waterEye,waterEast,waterNorth;
uniform vec4 waterWindow;
uniform dvec3 sprayEye;
uniform float shoreExposure,hullWake;
uniform vec2 hullTip[2];
struct Spray {vec4 place,flight,ridge;};
layout(std430,binding=6) buffer SprayStore {Spray spray[];};
layout(std430,binding=7) buffer Commands {uvec4 command[];};
void main() {
  ivec2 id=ivec2(gl_GlobalInvocationID.xy);
  vec2 xy=vec2(id)+.5-256.;
  dvec3 n=normalize(gridOrigin+dvec3(gridEast*xy.x+gridNorth*xy.y));
  vec3 offset,lean,orbital;
  float h,compression;
  oceanField(n,.5,offset,lean,h,compression,orbital);
  h*=shoreExposure;offset*=shoreExposure;orbital*=shoreExposure;compression*=shoreExposure;
  vec3 up=vec3(n),normal=normalize(up-lean*shoreExposure);
  float wind=length(wind10);
  // Stokes drift follows the travelling crest; surface current and wind slip
  // carry the residual independently of the short-lived wind-blown spray.
  bool tidal=oceanTidalColumn(up);
  float level=tidal ? tideLevel(up) : 0.;
  vec3 coast=oceanFace(up);
  float bed=textureLod(provinces,vec3((coast.xy*.5+.5)*(384./385.)+.5/385.,coast.z),0.).r;
  vec3 drift=(tidal ? tideCurrent(up,-bed) : vec3(0))+oceanCurrent(wind10,0.,1.)+.004*wind10+.07*(orbital-up*dot(orbital,up));
  vec3 back=vec3(n*WORLD_RADIUS_D-oldOrigin)-drift*deltaTime;
  vec2 oldUV=.5+vec2(dot(back,oldEast),dot(back,oldNorth))/512.;
  vec2 old=textureLod(oldFoam,oldUV,0.).rg;
  old.y=max(old.y,float(textureLod(previousImpact,oldUV,0.).r)/255.);
  if(historyValid<.5 || any(lessThan(oldUV,vec2(0))) || any(greaterThan(oldUV,vec2(1)))) old=vec2(0);
  float fold=smoothstep(.39,.83,compression)*smoothstep(.8,4.,h);
  float breaker=0.;
  if(hasShelf!=0 && waterWindow.w>.5) {
    vec3 q=vec3(n*600000.lf-sprayEye)+waterEye;
    vec2 m=vec2(dot(q,waterEast),dot(q,waterNorth));
    vec2 uv=.5+(m-waterWindow.xy)/(2.*waterWindow.z);
    if(all(lessThan(abs(uv-.5),vec2(.48)))) {
      vec4 flow=textureLod(coastalMotion,uv,0.);
      breaker=smoothstep(.14,.92,flow.z)*smoothstep(.22,1.3,flow.w)*(1.-smoothstep(8.,18.,flow.w));
      if(breaker>.0) h=textureLod(coastalStage,uv,0.).x;
    }
  }
  float fresh=max(old.x*exp2(-deltaTime/3.),max(fold,breaker));
  float residual=max(old.y*exp2(-deltaTime/16.),fresh*(.48+.25*smoothstep(12.,32.,wind)));
  for(int tip=0;tip<2;++tip){
    vec2 r=xy-hullTip[tip];
    float turbulence=exp(-dot(r,r)/(tip==0?3.:7.))*hullWake;
    residual=max(residual,turbulence);
    fresh=max(fresh,turbulence*.8);
  }
  imageStore(newFoam,id,vec4(fresh,residual,0,0));
  vec3 down=refract(-sun,normal,1./1.333);
  imageStore(sunDeflection,id,vec4(vec2(dot(down,gridEast),dot(down,gridNorth))/max(.24,-dot(down,up)),h+level,fresh));
  fold=max(fold*smoothstep(12.,18.,wind),breaker*.78);
  if(emitSlot<0 || fold<.065) return;
  ivec2 cell=id+gridKey;
  uint seed=oceanHash(uint(cell.x)*73856093u^uint(cell.y)*19349663u^uint(floor(clockTime*8.)));
  if(float(seed>>8u)/16777216.>fold*.18) return;
  uint k=atomicAdd(command[emitSlot].y,0u);
  for(;;) {
    if(k>=1024u)return;
    uint prev=atomicCompSwap(command[emitSlot].y,k,k+1u);
    if(prev==k)break;
    k=prev;
  }
  float jitter=float(oceanHash(seed)>>8u)/16777216.;
  vec3 ridge=cross(up,lean);
  if(dot(ridge,ridge)<.01) ridge=cross(up,wind10);
  ridge=normalize(ridge);
  float age=coldStart!=0?1.4*jitter:0.;
  vec3 pos=vec3(n*WORLD_RADIUS_D)+offset+up*(h+level+.18);
  vec3 launch=orbital*.48+wind10*(.12+.12*jitter)+up*(4.+4.*jitter);
  spray[emitSlot*1024+int(k)]=Spray(vec4(pos,clockTime-age),vec4(launch,jitter),vec4(ridge,fold));
}
)GLSL";

// These are the same inner clipmap vertices as the surface draw. Store their
// displaced positions in an eye-relative tangent frame. Reconstructing the
// triangulated patch avoids a second, slightly different near-plane crossing.
inline constexpr char lensGridGLSL[] = R"GLSL(
layout(std430,binding=8) readonly buffer LensVertices {vec4 physicsPositions[];};
uniform int lensActive;
// Halve spacing under the near plane, where a single FFT interpolation
// corner can move a 2 cm triangle by several screen pixels. Rejoin the
// regular 2 cm mesh continuously outside the aperture.
dvec2 lensGrid(dvec2 xy) {
  if(lensActive==0)return xy;
  dvec2 a=abs(xy);
  return sign(xy)*(a-.5lf*clamp(a,0.lf,.24lf)+.5lf*clamp(a-.24lf,0.lf,.24lf));
}
vec3 lensPosition(vec2 xy,vec3 rendered){
  float edge=max(abs(xy.x),abs(xy.y));
  if(lensActive==0 || edge>=.12)return rendered;
  ivec2 ij=ivec2(round(xy*100.))+12;
  return mix(physicsPositions[ij.y*25+ij.x].xyz,rendered,smoothstep(.10,.12,edge));
}
dvec3 gridDirection(dvec3 center,dvec3 east,dvec3 north,dvec2 xy){
  const double R=WORLD_RADIUS_M;
  double r2=dot(xy,xy)/(4.*R*R);
  return (center*(1.-r2)+(east*xy.x+north*xy.y)/R)/(1.+r2);
}
)GLSL";
inline const std::string shelfBandGLSL = field::coastShader + R"GLSL(
const vec4 shelfK0=6.2831853/vec4(204.,58.,13.,1.65);
float shelfBandAt(dvec3 n,dvec3 shore,float depth,float grade,int b,float spacing,
                  out vec3 velocity,out float k,out float gain) {
  float k0=shelfK0[b],blend=coastBlend(depth);
  k=mix(k0,shelfK(k0,depth),blend);
  float shiftM=blend>0. ? shelfPhaseShift(k0,depth,grade)*min(1.,grade/.055) : 0.;
  vec3 shoreNormal=vec3(shore/max(length(shore),1.e-9lf));
  vec4 band=vec4(0); band[b]=1.;
  vec3 shift,tilt;float eta,compression,lost;
  oceanBands(n,spacing,spacing,vec4(1),band,false,shoreNormal,vec2(shiftM,k/k0),shift,tilt,eta,compression,velocity,lost);
  float kd=min(10.,k*max(.12,depth)),t=tanh(kd);
  gain=mix(1.,clamp(inversesqrt(max(.1,t+kd*(1.-t*t))),.65,1.65),blend);
  return eta*gain;
}
)GLSL";
inline const std::string coastalVertexGLSL =
    shelfBandGLSL + oceanTideGLSL + R"GLSL(
uniform vec3 jungleAxis,mountainAxis;
layout(binding=5) uniform sampler2DArray provinces;
layout(binding=15) uniform sampler2D waterSurface;
layout(binding=16) uniform sampler2D waterShape;
layout(binding=18) uniform sampler2D voxelBed;
uniform vec4 waterWindow,waterGrid;
uniform vec3 waterEast,waterNorth,waterEye;
layout(binding=27) uniform sampler2D coastalStage;
layout(binding=28) uniform sampler2D coastalMotion;
uniform int hasShelf;
uniform float clockTime;
vec4 provinceAt(vec3 dir) {
  vec3 face=oceanFace(dir);
  return textureLod(provinces,vec3((face.xy*.5+.5)*(384./385.)+.5/385.,face.z),0.);
}
// Asymmetric shoaling breaking wave on the coastal shelf. Returns
// (vertical lift, shoreward curl push, wave-face steepness, lip foam).
vec4 coastalBreaker(dvec3 n, vec2 coastUV, float depth, float time, out vec3 shore3) {
  shore3=waterEast;
  if(hasShelf==0 || depth<=.30 || depth>=11.5) return vec4(0);
  vec2 dt=vec2(2./128.,0.);
  float dR=textureLod(coastalMotion,coastUV+dt.xy,0.).w;
  float dL=textureLod(coastalMotion,coastUV-dt.xy,0.).w;
  float dU=textureLod(coastalMotion,coastUV+dt.yx,0.).w;
  float dD=textureLod(coastalMotion,coastUV-dt.yx,0.).w;
  vec2 gradD=vec2(dR-dL,dU-dD);
  float gLen=length(gradD);
  vec2 shore2=gLen>.015 ? -gradD/gLen : vec2(1.,0.);
  shore3=normalize(waterEast*shore2.x+waterNorth*shore2.y);
  vec3 up=vec3(n), fc=oceanFace(up);
  int cf=int(fc.z);
  vec3 cE=cf==0?vec3(0,0,-1):cf==1?vec3(0,0,1):cf==5?vec3(-1,0,0):vec3(1,0,0);
  vec3 cN=cf==2?vec3(0,0,1):cf==3?vec3(0,0,-1):vec3(0,-1,0);
  dvec3 dat=n*WORLD_RADIUS_D;
  vec2 wxy=vec2(mod(dot(dat,dvec3(cE)),2048.lf),mod(dot(dat,dvec3(cN)),2048.lf));
  float warpA=blendNoise(wxy*.019+vec2(3.7,1.9),911u).x-.5;
  float warpB=blendNoise(wxy*.053+vec2(11.3,5.1)+warpA*2.1,419u).x-.5;
  float warpC=blendNoise(wxy*.135+vec2(7.1,16.4)+warpB*1.5,227u).x-.5;
  float alongA=blendNoise(wxy*.024+vec2(19.4,8.2),733u).x;
  float alongB=blendNoise(wxy*.071+vec2(5.8,14.9),571u).x;
  float along=clamp(.58*alongA+.42*alongB,0.,1.);
  float oblique=sin(wxy.x*.018+wxy.y*.014)*.24;
  float phase=depth*.22+.88*warpA+.34*warpB+.11*warpC+oblique-time*.048+.24;
  float s=fract(phase);
  // s increases seaward (larger depth) and decreases shoreward: put the steep
  // concave breaking face on the SHOREWARD side (s = 0.18..0.42) and the long
  // dark swell back slope on the SEAWARD side (s = 0.42..0.88)!
  float frontRise=smoothstep(.18,.42,s);
  float backDrop=1.-smoothstep(.42,.88,s);
  float peak=pow(frontRise,.76)*pow(backDrop,1.80);
  float trough=smoothstep(.02,.14,s)*(1.-smoothstep(.14,.28,s));
  float shoalEnv=smoothstep(.65,1.65,depth)*(1.-smoothstep(4.2,8.4,depth));
  float modH=.70+.80*smoothstep(.14,.84,along);
  float lift=(1.82*peak-.32*trough)*shoalEnv*modH;
  float curl=1.18*pow(peak,1.50)*smoothstep(.26,.44,s)*(1.-smoothstep(.46,.62,s))*shoalEnv*modH;
  float wall=smoothstep(.22,.40,s)*(1.-smoothstep(.48,.66,s))*shoalEnv*(.65+.70*along);
  // Crisp narrow spilling crest lip right on the upper breaking ridge (never flooding the wave back!).
  float lip=pow(peak,1.65)*smoothstep(.34,.42,s)*(1.-smoothstep(.44,.50,s))*smoothstep(.75,1.60,depth)*(1.-smoothstep(5.2,7.8,depth))*(.45+.55*smoothstep(.22,.78,along));
  return vec4(lift,curl,wall,lip);
}
// The breaker patch reads the gain carrierPoint applied and replaces the
// cosmetic shoreward push with its own curl geometry.
float gBrkGain=0.,gCurlKeep=1.;
vec3 carrierPoint(vec2 xy,dvec3 n,float spacing,vec3 rest,vec3 offset,inout float crest,
                  out float shelter,out float seaDepth,out float roller,out vec2 habitat) {
  vec3 up=vec3(n);
  vec4 province=provinceAt(up);
  float level=oceanLevel(up), depth=level-province.r;
  habitat=province.ga*vec2(smoothstep(.990,.998,dot(up,jungleAxis)),
                           smoothstep(.93,.99,dot(up,mountainAxis)));
  shelter=smoothstep(0.,.5,depth)*(1.-.95*max(habitat.x,habitat.y));
  seaDepth=depth;
  vec3 q=rest+waterEye;
  vec2 m=vec2(dot(q,waterEast),dot(q,waterNorth));
  vec2 edge=abs(m-waterWindow.xy)/max(1.,waterWindow.z);
  float live=waterWindow.w>0.?1.-smoothstep(.8,.985,max(edge.x,edge.y)):0.;
  // Outside the hydraulic footprint the coarse bed supplies the same
  // dispersion and breaking law. The resident chart takes over at the rim.
  if(depth>0. && depth<25. && (hasShelf==0 || live<1.) && resolveWaves>0.) {
    vec3 e=normalize(cross(abs(up.z)<.9?vec3(0,0,1):vec3(0,1,0),up)),t=cross(up,e);
    vec3 de=e*(64./WORLD_RADIUS_M),dt=t*(64./WORLD_RADIUS_M);
    vec2 slope=vec2(provinceAt(up+de).r-provinceAt(up-de).r,
                    provinceAt(up+dt).r-provinceAt(up-dt).r)/128.;
    float grade=length(slope),total=0.;
    dvec3 shore=dvec3((e*slope.x+t*slope.y)/max(.055,grade));
    for(int b=0;b<4;++b) {
      vec3 v;float k,gain;
      total+=shelfBandAt(n,shore,depth,grade,b,spacing,v,k,gain);
    }
    crest=mix(crest,total,coastBlend(depth));
  }
  crest*=shelter;
  float limited=clamp(crest,-.39*max(0.,depth),.39*max(0.,depth));
  roller=(1.-smoothstep(18.,25.,depth))*abs(limited-crest);
  crest=mix(limited,crest,smoothstep(18.,25.,depth));
  crest+=level;
  vec3 precisePoint=lensPosition(xy,rest+up*crest+offset*shelter);
  if(waterWindow.w>0.) {
    vec2 uv=(m/waterGrid.z+waterGrid.xy)*waterGrid.w;
    float wet=smoothstep(.04,.85,textureLod(waterShape,uv,0.).a);
    vec2 coastUV=.5+(m-waterWindow.xy)/(2.*waterWindow.z);
    if(hasShelf!=0 && live>0.) {
      vec4 state=textureLod(coastalStage,coastUV,0.);
      vec4 flow=textureLod(coastalMotion,coastUV,0.);
      float authority=wet*(1.-smoothstep(6.,9.,flow.w));
      float grid=textureLod(waterSurface,uv,0.).r;
      float deltaStage=clamp(grid-state.y,-.45,.45);
      float local=state.x+authority*deltaStage;
      float shelf=1.-smoothstep(18.,25.,flow.w);
      vec3 shore3;
      vec4 brk=coastalBreaker(n,coastUV,flow.w,clockTime,shore3);
      float brkGain=live*shelf*(1.-max(habitat.x,habitat.y));
      gBrkGain=brkGain;
      // Preserve full-resolution offshore detail through the outer shelf.
      if(live*shelf>.0001) {
        vec3 analytic=precisePoint-rest;
        float radial=dot(analytic,up);
        crest=mix(radial,local,live*shelf)+brk.x*brkGain;
        seaDepth=mix(depth,flow.w,live);
        roller=max(mix(roller,flow.z,live),brk.w*brkGain*1.4);
        vec3 horiz=(analytic-up*radial)*(1.-live*authority)+shore3*(brk.y*brkGain*gCurlKeep);
        return rest+up*crest+horiz;
      }
      seaDepth=mix(depth,flow.w,live);
      roller=mix(roller,flow.z,live);
      live*=authority;
    } else if(tideInfo.x>0. && live>0.) {
      float localDepth=max(0.,level-textureLod(voxelBed,uv,0.).r);
      seaDepth=mix(depth,localDepth,live*wet);
      live*=wet*(1.-smoothstep(12.,35.,localDepth));
      vec3 analytic=precisePoint-rest;
      float radial=dot(analytic,up);
      crest=mix(radial,textureLod(waterSurface,uv,0.).r,live);
      return rest+up*crest+(analytic-up*radial)*(1.-live);
    } else {
      live*=wet*(1.-smoothstep(12.,35.,depth));
      crest=mix(crest,textureLod(waterSurface,uv,0.).r,live);
    }
    offset*=1.-live;
  }
  return lensPosition(xy,rest+up*crest+offset*shelter);
}
)GLSL";
inline const std::string lensCompute = std::string("#version 460 core\n") +
                                       chartSampling + lensGridGLSL +
                                       coastalVertexGLSL + R"GLSL(
layout(local_size_x=8,local_size_y=8) in;
layout(rgba32f,binding=0) writeonly uniform image2D lensMesh;
uniform dvec3 eyeD,material,east,north;
uniform float lensExposure;
void main(){
  ivec2 id=ivec2(gl_GlobalInvocationID.xy); if(any(greaterThan(id,ivec2(64)))) return;
  dvec2 xy=lensGrid(dvec2(id-32)*double(.02));
  dvec3 n=gridDirection(material,east,north,xy);
  vec3 offset,lean,vel;float h,fold;
  oceanField(n,.5,offset,lean,h,fold,vel);
  float exposure,depth,roller;vec2 habitat;
  vec3 rest=vec3(WORLD_RADIUS_D*n-eyeD);
  vec3 rel=(hasShelf!=0 || (tideInfo.x>0. && waterWindow.w>0.)) ? carrierPoint(vec2(xy),n,.5,rest,offset,h,exposure,depth,roller,habitat)
                       : lensPosition(vec2(xy),rest+vec3(n)*(h*lensExposure+oceanLevel(vec3(n)))+offset*lensExposure);
  imageStore(lensMesh,id,vec4(dot(rel,vec3(east)),dot(rel,vec3(north)),dot(rel,vec3(material)),1.));
}
)GLSL";

inline constexpr char maskCompute[] = R"GLSL(#version 460 core
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform sampler2D lens;
layout(binding=1) uniform sampler2D faces;
layout(rg16f,binding=0) uniform writeonly image2D mediumMask;
layout(std430,binding=7) buffer FogDispatch {uint gx,gy,gz;};
uniform vec3 forwardDir,rightSpan,upSpan,patchEast,patchNorth,patchUp;
uniform vec2 jitter;
uniform float nearZ,clearance;
vec3 tangent(vec3 v){return vec3(dot(v,patchEast),dot(v,patchNorth),dot(v,patchUp));}
vec3 vertex(ivec2 ij){return texelFetch(lens,ij,0).xyz;}
float classifyPixel(){
  ivec2 p=ivec2(gl_GlobalInvocationID.xy), size=imageSize(mediumMask);
  if(any(greaterThanEqual(p,size)))return 0.;
  float distancePx=sign(clearance)*1000.;
  if(abs(clearance)<2.) {
    vec2 uv=(vec2(p)+.5)/vec2(size)*2.-1.-jitter;
    vec3 point=tangent(nearZ*(forwardDir+rightSpan*uv.x+upSpan*uv.y));
    ivec2 ij=clamp(ivec2(floor((point.xy-vertex(ivec2(32)).xy)*100.))+32,0,63);
    for(int i=0;i<6;++i){
      vec3 a=vertex(ij),b=vertex(ij+ivec2(1,0)),c=vertex(ij+1),d=vertex(ij+ivec2(0,1));
      vec2 diagonal=c.xy-a.xy, r=point.xy-a.xy;
      bool upper=diagonal.x*r.y-diagonal.y*r.x>0.;
      vec3 ex=upper?c-d:b-a,ey=upper?d-a:c-b;
      mat2 basis=mat2(ex.xy,ey.xy);
      if(abs(determinant(basis))<1.e-7)break;
      vec2 st=inverse(basis)*r;
      ivec2 move=ivec2(floor(clamp(st,vec2(-16),vec2(16))));
      ivec2 next=clamp(ij+move,0,63);
      if(ij==next || i==5){
        vec3 normal=cross(ex,ey);
        float gap=dot(normal,point-a);
        vec2 gradient=2.*nearZ*vec2(dot(normal,tangent(rightSpan)),dot(normal,tangent(upSpan)))/vec2(size);
        distancePx=clamp(gap/max(length(gradient),1.e-12),-1000.,1000.);
        break;
      }
      ij=next;
    }
  }
  float face=texelFetch(faces,p,0).r;
  if(face!=0.)distancePx=sign(face)*abs(distancePx);
  float wet=1.-smoothstep(-1.5,1.5,distancePx);
  imageStore(mediumMask,p,vec4(wet,distancePx,0,0));
  return wet;
}
shared uint anyWet;
void main(){
  if(gl_LocalInvocationIndex==0u)anyWet=0u;
  barrier();
  if(classifyPixel()>0.)atomicOr(anyWet,1u);
  barrier();
  if(gl_LocalInvocationIndex==0u && anyWet!=0u)atomicOr(gz,1u);
}
)GLSL";

// Deposit each returning spray parcel once. Integer max combines concurrent
// landings in a texel. The rolling foam pass consumes the stamps next tick.
inline const std::string impactCompute =
    std::string("#version 460 core\n") + localCoordinates + R"GLSL(
layout(local_size_x=64) in;
layout(binding=7) uniform sampler2D waterSurface;
layout(r32ui,binding=0) uniform uimage2D impact;
struct Spray {vec4 place,flight,ridge;};
layout(std430,binding=6) buffer SprayStore {Spray spray[];};
layout(std430,binding=7) readonly buffer Commands {uvec4 command[];};
uniform float clockTime;
void main(){
  int id=int(gl_GlobalInvocationID.x);
  if(uint(id%1024)>=command[id/1024].y)return;
  Spray s=spray[id];float age=clockTime-s.place.w;
  if(age<.28 || age>2. || s.flight.w<0.)return;
  vec3 up=normalize(s.place.xyz);
  dvec3 p=dvec3(s.place.xyz)+dvec3(s.flight.xyz*age+(wind10*.20-up*4.9)*age*age);
  vec2 uv=.5+gridXY(p)/512.;
  if(any(lessThan(uv,vec2(0))) || any(greaterThanEqual(uv,vec2(1))))return;
  if(float(length(p)-WORLD_RADIUS_D)>textureLod(waterSurface,uv,0.).b)return;
  imageAtomicMax(impact,ivec2(uv*512.),uint(180.*s.ridge.w));
  spray[id].flight.w=-1.;
}
)GLSL";
inline const std::string volumeCompute =
    std::string("#version 460 core\n#define CSM_COMPUTE\n") + shadowGLSL + field::opticalShader +
    field::columnSampler + marineLightGLSL + localCoordinates + R"GLSL(
layout(local_size_x=8,local_size_y=8) in;
layout(rgba16f,binding=0) writeonly uniform image3D volume;
layout(binding=7) uniform sampler2D deflection;
uniform dvec3 eyeD;
uniform vec3 forwardDir,rightSpan,upSpan,sun;
uniform float clearance,smokerTime;
uniform float twilight;
// Integer-hashed value noise. It has no period within any cloud, and the
// hash is exact on every GL 4.6 driver, unlike sine hashes.
uvec3 pcg3(uvec3 v){
  v=v*1664525u+1013904223u;
  v.x+=v.y*v.z; v.y+=v.z*v.x; v.z+=v.x*v.y; v^=v>>16u;
  v.x+=v.y*v.z; v.y+=v.z*v.x; v.z+=v.x*v.y;
  return v;
}
vec3 lattice(ivec3 c){return vec3(pcg3(uvec3(c)))*(1./4294967295.);}
vec3 noise3(vec3 x){
  ivec3 c=ivec3(floor(x)); vec3 f=fract(x), u=f*f*f*(f*(f*6.-15.)+10.);
  return mix(mix(mix(lattice(c),lattice(c+ivec3(1,0,0)),u.x),
                 mix(lattice(c+ivec3(0,1,0)),lattice(c+ivec3(1,1,0)),u.x),u.y),
             mix(mix(lattice(c+ivec3(0,0,1)),lattice(c+ivec3(1,0,1)),u.x),
                 mix(lattice(c+ivec3(0,1,1)),lattice(c+ivec3(1,1,1)),u.x),u.y),u.z);
}
// Each octave turns and scales by an irrational step, so no lattice axis or
// cell survives into the sum.
const mat3 octaveTurn=mat3(0.,.80,.60,-.80,.36,-.48,-.60,-.48,.64)*2.03;
float billow(vec3 x){
  float sum=0.,amp=.5;
  for(int o=0;o<4;++o){
    float n=noise3(x).x;
    sum+=amp*mix(n,1.-abs(2.*n-1.),.55); // ridges draw the wisps
    x=octaveTurn*x; amp*=.5;
  }
  return sum/.9375;
}
// A disturbed cloud of seabed silt. The unit envelope is warped by
// low-frequency noise, then eroded by turbulent octaves so its edge
// frays into filaments. Returns density and how sunlit the sample is.
vec2 siltSample(vec3 q,vec3 upn,float seed,float age){
  vec3 drift=vec3(seed*17.31,seed*5.17,seed*11.7)+vec3(.0,-.21,.0)*age;
  vec3 w=noise3(q*1.35+drift)-.5;
  w+=.5*(noise3(q*2.9+w*1.6+drift.zxy+age*.07)-.5);
  vec3 qw=q+.85*w;
  float envelope=exp(-1.15*dot(qw,qw));
  float turb=billow(qw*2.4+drift+upn*age*.18);
  float density=max(0.,envelope-.50*(1.-turb))*4.2;
  float top=smoothstep(-1.4,1.2,dot(qw,upn)+.6*(turb-.5));
  return vec2(density,top);
}
void main(){
  ivec2 p=ivec2(gl_GlobalInvocationID.xy), size=imageSize(volume).xy;
  if(any(greaterThanEqual(p,size))) return;
  vec2 xy=(vec2(p)+.5)/vec2(size)*2.-1.;
  vec3 ray=normalize(forwardDir+rightSpan*xy.x+upSpan*xy.y), up=normalize(vec3(eyeD));
  vec4 medium=columnAt(up), integral=vec4(0), through=vec4(1);
  vec3 light=-refract(-sun,up,1./1.333);
  float mu=dot(ray,light),day=smoothstep(-.08,.22,dot(sun,up));
  // Henyey-Greenstein forward scattering, normalized to the isotropic
  // phase. The broad component represents multiple scattering in seawater.
  const float g=.72;
  float phase=.18+.82*(1.-g*g)/pow(1.+g*g-2.*g*mu,1.5);
  // Project each finite emitter onto this ray. Integrating the short
  // near-source scatter over the slice avoids rings as its width falls
  // below the logarithmic froxel spacing.
  vec2 armAlong=vec2(0),armCore=vec2(0),armSpread=vec2(0);
  if(abyssLamp>0.) for(int j=0;j<2;++j){
    // Distance in the elongated near field of the reflector. Its long
    // axis points down the shaft even when the sub turns past the camera.
    vec3 axis=lampAxis[j], centre=lampOrigin[j]+axis*.72;
    vec3 metricRay=ray-axis*(.80*dot(ray,axis));
    vec3 metricCentre=centre-axis*(.80*dot(centre,axis));
    float invLength=inversesqrt(dot(metricRay,metricRay));
    armAlong[j]=dot(metricRay,metricCentre)*invLength*invLength;
    vec3 separation=metricCentre-metricRay*armAlong[j];
    float run=max(0.,dot(ray*armAlong[j]-lampOrigin[j],axis));
    armCore[j]=abyssLamp*1.42*exp(-dot(separation,separation)/.058-1.65*run-.05*length(centre));
    armSpread[j]=.38*invLength;
  }
  float previous=0.,mineralTrans=1.;
  for(int i=0;i<64;++i){
    float farM=.25*exp2(float(i)*10./63.),d=.5*(previous+farM),stepM=farM-previous;
    dvec3 pos=eyeD+dvec3(ray*d);
    float surfaceHeight=clearance<-600.?0.:textureLod(deflection,.5+gridXY(pos)/512.,1.).b;
    float signedDepth=surfaceHeight-float(length(pos)-WORLD_RADIUS_D);
    float depth=max(0.,signedDepth);
    // Only the submerged portion of a slice scatters, including rays that
    // cross the running surface before an opaque screen-space hit.
    float rise=max(.02,stepM*abs(dot(up,ray)));
    stepM*=clamp(.5+signedDepth/rise,0.,1.);
    if(stepM<=0.) {
      imageStore(volume,ivec3(p,i),vec4(bandRGB(integral),mineralTrans));
      previous=farM;
      continue;
    }
    vec4 beam=reefThrough(depth/max(.2,dot(light,up)),depth,medium);
    vec4 ds=reefThrough(stepM,max(0.,-clearance),medium);
    float opening=0., visible=1., shaft=0., crestFoam=0.;
    if(day>.001 && (beam.w>1e-6 || twilight>0. || depth<40.)) {
      vec2 st=.5+gridXY(pos+dvec3(light*depth/max(.2,dot(up,light))))/512.;
      vec2 slope=textureLod(deflection,st,0.).rg;
      vec2 coord=st-(slope-vec2(dot(-light,gridEast),dot(-light,gridNorth))/max(.2,dot(light,up)))*min(12.,depth)/512.;
      float lod=clamp(log2(max(1.,depth/8.)),.75,5.);
      vec2 dx=(textureLodOffset(deflection,coord,lod,ivec2(1,0)).rg-textureLodOffset(deflection,coord,lod,ivec2(-1,0)).rg)*(.5/exp2(lod));
      vec2 dy=(textureLodOffset(deflection,coord,lod,ivec2(0,1)).rg-textureLodOffset(deflection,coord,lod,ivec2(0,-1)).rg)*(.5/exp2(lod));
      float J=determinant(mat2(1.)+8.*mat2(dx,dy));
      crestFoam=textureLod(deflection,coord,lod).a;
      // Trace refracted light back to its opening in the moving surface.
      // Broad coherent openings survive froxel filtering at grazing angles.
      vec2 surfaceXY=(st-.5)*512.+vec2(gridKey);
      const mat2 turn=mat2(.82,.572,-.572,.82);
      vec2 drift=vec2(.11,.06)*smokerTime;
      vec2 q=turn*surfaceXY;
      vec3 warp=noise3(vec3(q*.089,smokerTime*.028));
      // Elongated facets shift their bearing with the longer swell. Average
      // narrow openings over the march interval before they can alias.
      q+=3.6*warp.xy+depth*.12*slope;
      vec2 travel=vec2(dot(ray,gridEast),dot(ray,gridNorth))-
                  vec2(dot(light,gridEast),dot(light,gridNorth))*dot(ray,up)/max(.2,dot(light,up));
      float filterWidth=length(travel)*stepM+d/float(size.y);
      // Fine caustic filaments ride inside the broad openings: domain-warped
      // ridged lattice noise, so the curtains never settle into regular spokes.
      float fineFade=1.-smoothstep(.45,2.6,filterWidth);
      // Within one subpixel of projected motion all three openings coincide.
      int taps=twilight>0. && filterWidth<.38?1:3;
      for(int k=0;k<taps;++k){
        vec2 uv=q+turn*travel*(stepM*(float(k)-.5*float(taps-1))*.33);
        float crest=sin(.86*uv.x+.31*uv.y+2.8*sin(.19*uv.x-.22*uv.y+drift.x)+drift.y)
                  +.65*sin(.34*uv.x-.83*uv.y+3.7*warp.z-drift.x)
                  +.31*sin(1.26*uv.x+.52*uv.y+3.1*warp.y);
        float broad=exp(-5.5*crest*crest);
        float web=0.;
        if(fineFade>0.){
          vec2 f=mat2(.6,-.8,.8,.6)*uv*1.9+1.7*warp.xy;
          vec3 a=noise3(vec3(f,smokerTime*.07));
          vec3 b=noise3(vec3(f*2.13+1.6*a.yz+5.2,smokerTime*.11));
          web=(pow(1.-abs(2.*a.x-1.),7.)+.7*pow(1.-abs(2.*b.y-1.),9.))*fineFade;
        }
        // Up close the filaments carry most of the structure and the broad
        // swell openings only modulate them; far away the broad openings stay.
        opening+=mix(broad,.14+broad*(.22+.50*web)+.42*web,fineFade)/float(taps);
      }
      opening=mix(opening,.32,smoothstep(1.7,9.,filterWidth));
      float coverage;
      if(depth<mix(65.,120.,twilight) && stepM>0.)
        visible=csmShadowAngle(ray*d,up,sun,.73,coverage);
      shaft=shaftGain(J,opening*1.40,depth)*exp(-2.4*crestFoam)*visible;
    }
    float shallowReefBeam=1.-smoothstep(12.,22.,depth);
    vec4 ambient=waterInscatter(depth)*(.12+.88*day)*mix(.44,1.,smoothstep(12.,24.,depth));
    float reefShaft=mix(pow(max(shaft-.18,0.),1.65)*1.75,shaft,smoothstep(12.,24.,depth));
    vec4 directHue=mix(vec4(.038,.122,.32,.17),vec4(.115,.225,.35,.16),shallowReefBeam);
    vec4 direct=directHue*day*(.14+phase/(1.+phase*.22))*reefShaft;
    if(twilight>0.) {
      // The near depth cascade is rendered along the refracted sun with
      // the actual canopy, ledge and cave mouths as occluders.
      float gap=smoothstep(.12,.82,visible);
      float shelf=canyonShelf(up);
      // Sharpen kelp cathedral shafts while keeping canyon beams clean & sweeping
      // across the deep royal cobalt-indigo abyssal drop-off.
      float slit=pow(smoothstep(mix(.26,.14,shelf),mix(.78,.72,shelf),opening),mix(2.25,1.25,shelf));
      float alignment=smoothstep(mix(.32,.05,shelf),.985,mu);
      float crown=gap*(mix(.002,.012,shelf)+mix(5.2,4.4,shelf)*slit)*
                  mix(mix(.020,.24,shelf),1.,pow(alignment,mix(1.55,1.02,shelf)));
      vec4 scatter=twilightScatter(depth,medium.x);
      // Canyon open water runs deep natural cobalt-indigo; kelp runs rich emerald-slate.
      scatter*=mix(vec4(.54,.82,.94,.78),vec4(.18,.38,.56,1.65),shelf);
      // Grazing and descending rays see little of the bright upper
      // hemisphere. Keep the abyssal depths moody dark between sunlit shafts,
      // while allowing diagonal canyon beams to cut cleanly through the drop-off.
      float skyView=smoothstep(mix(-.25,-.58,shelf),.78,dot(ray,up));
      ambient=mix(ambient,scatter*(.07+.93*day)*mix(.08,.40,gap)*mix(mix(.14,.22,shelf),1.,skyView),twilight);
      vec4 rayHue=mix(vec4(.18,.44,.58,.36),vec4(.11,.26,.48,.86),shelf);
      direct=mix(direct,rayHue*day*(.16+phase/(1.+.13*phase))*crown,twilight);
    }
    vec4 source=(ambient+beam*direct)*(1.-smoothstep(100.,160.,depth));
    float bubbles=crestFoam*exp(-depth/2.4);
    source+=vec4(.07,.13,.15,.14)*bubbles*day;
    // Lamp scattering is integrated along the eye ray in the same slices
    // as silt. From behind a forward-facing lamp we see its backscatter.
    vec3 lampScatter=vec3(0);
    if(abyssLamp>0.){
      for(int j=0;j<2;++j) {
        vec3 L; float energy=spotBeam(j,ray*d,L);
        float mu=dot(ray,L);
        vec2 g=vec2(.92,.30);
        vec2 hg=(1.-g*g)/pow(1.+g*g-2.*g*mu,vec2(1.5));
        // Tight, crisp cool ice-white dual ROV volumetric floodlight cones cutting
        // diagonally from top-left & top-right corners while upper-center stays ink-black.
        float core=smoothstep(.90,.994,dot(-L,lampAxis[j]));
        float front=armAlong[j]-armSpread[j], back=armAlong[j]+armSpread[j];
        float nearScatter=armCore[j]*(smoothstep(front,back,farM)-smoothstep(front,back,previous));
        lampScatter+=vec3(.78,.90,1.0)*nearScatter;
        float fleck=.78+.44*noise3((ray*d+up*smokerTime*.06)*.71).x;
        lampScatter+=energy*fleck*dot(hg,vec2(.76,.24))*mix(.0006,1.,core)
                    *vec3(.76,.89,1.0)*.0092*stepM;
      }
    }
    // Silt is sampled three times across the slice, because a far slice
    // is thicker than the filaments the cloud frays into.
    float sediment=0.,siltLit=0.;
    for(int j=0;j<siltCount;++j){
      vec3 q=(ray*d-siltCloud[j].xyz)/siltCloud[j].w;
      float reach=stepM*.5/siltCloud[j].w;
      if(dot(q,q)>(3.2+reach)*(3.2+reach))continue;
      float seed=float(j)*2.39996+.5, age=smokerTime*.23;
      for(int k=-1;k<=1;++k){
        vec2 s=siltSample(q+ray*(float(k)*stepM*.333/siltCloud[j].w),up,seed,age);
        float rho=siltDensity[j]*s.x*(1./3.);
        sediment+=rho; siltLit+=rho*s.y;
      }
    }
    float siltTrans=exp(-sediment*stepM);
    // Mud scatters the light that reaches it: the attenuated daylight from
    // above, brighter on the cloud's crown, and the work lamp.
    float crown=siltLit/max(sediment,1e-6);
    vec4 siltLight=beam*(ambient*2.4+vec4(.09,.17,.24,.21)*day*shaft*(.30+.70*crown))*(.45+.55*crown)
                  +workLight(ray*d)*vec4(.17,.16,.14,.12)+vec4(.020,.016,.011,.008)*(.4+.6*crown);
    integral+=through*mineralTrans*((1.-siltTrans)*vec4(.92,.74,.50,.30)*siltLight*1.45
                  +(1.-ds)*workLight(ray*d)*vec4(.14,.19,.22,.21));
    mineralTrans*=siltTrans;
    integral+=through*mineralTrans*(1.-ds)*source;
    integral+=mineralTrans*vec4(lampScatter.r,lampScatter.r,lampScatter.g,lampScatter.b)*exp(-.125*d);
    through*=ds;
    imageStore(volume,ivec3(p,i),vec4(bandRGB(integral),mineralTrans*mix(1.,shaft,day*exp(-depth/36.))));
    previous=farM;
  }
}
)GLSL";
// The two moving volumes leave short trails. Age is time since the animal
// passed the sample, giving the stimulated plankton a half-second lifetime.
inline constexpr char twilightWakeCompute[] = R"GLSL(#version 460 core
layout(local_size_x=4,local_size_y=4,local_size_z=4) in;
layout(r8,binding=0) writeonly uniform image3D wake;
uniform vec4 wakeBody[2],wakeFlow[2];
void main() {
  ivec3 cell=ivec3(gl_GlobalInvocationID);
  vec3 p=(vec3(cell)+.5-32.)*.75;
  float intensity=0.;
  for(int i=0;i<2;++i) {
    vec3 delta=p-wakeBody[i].xyz,v=wakeFlow[i].xyz;
    float age=clamp(-dot(delta,v)/max(.01,dot(v,v)),0.,2.5);
    vec3 offset=delta+v*age;
    float r=max(.1,wakeBody[i].w);
    intensity=max(intensity,wakeFlow[i].w*exp(-dot(offset,offset)/(r*r)-1.3863*age));
  }
  imageStore(wake,cell,vec4(intensity));
}
)GLSL";
// Eye-local source capsules, measured in metres. Their footprints are baked
// into world-aligned voxels so a turning camera cannot drag a wake with it.
struct WakeSources {
  Axis eye;
  int count = 0;
  std::array<std::array<float, 4>, 64> starts, ends;
  std::array<float, 64> strengths;
  explicit WakeSources(Axis centre) : eye(centre) {}
  void add(Axis a, Axis b, float fromRadius, float toRadius, float strength) {
    if (count == int(starts.size()) || strength <= .02f)
      return;
    V3 from = (a - eye).render(), to = (b - eye).render();
    float reach = 25.f + std::max(fromRadius, toRadius);
    auto outside = [reach](float x, float y) {
      return std::min(x, y) > reach || std::max(x, y) < -reach;
    };
    if (outside(from.x, to.x) || outside(from.y, to.y) || outside(from.z, to.z))
      return;
    starts[count] = {from.x, from.y, from.z, fromRadius};
    ends[count] = {to.x, to.y, to.z, toRadius};
    strengths[count++] = std::min(1.f, strength);
  }
};

inline constexpr char wakeCompute[] = R"GLSL(#version 460 core
layout(local_size_x=4,local_size_y=4,local_size_z=4) in;
layout(binding=0) uniform sampler3D previousWake;
layout(r16f,binding=0) writeonly uniform image3D nextWake;
uniform ivec3 cellShift;
uniform vec3 eyeFromCentre;
uniform float decay;
uniform int sourceCount;
uniform vec4 sourceStart[64],sourceEnd[64];
uniform float strength[64];
shared uint activeCount;
shared uint activeSource[64];
void main(){
  ivec3 cell=ivec3(gl_GlobalInvocationID);
  vec3 point=(vec3(cell)+.5-32.)*.75-eyeFromCentre;
  uint id=gl_LocalInvocationIndex;
  if(id==0u) activeCount=0u;
  barrier();
  if(id<uint(sourceCount)){
    vec4 a=sourceStart[id], b=sourceEnd[id];
    vec3 tileMin=(vec3(gl_WorkGroupID)*4.-32.)*.75-eyeFromCentre;
    float r=max(a.w,b.w);
    if(all(greaterThanEqual(max(a.xyz,b.xyz)+r,tileMin)) &&
       all(lessThanEqual(min(a.xyz,b.xyz)-r,tileMin+3.)))
      activeSource[atomicAdd(activeCount,1u)]=id;
  }
  barrier();
  ivec3 prior=cell+cellShift;
  float value=0.;
  if(decay>0. && all(greaterThanEqual(prior,ivec3(0))) && all(lessThan(prior,ivec3(64))))
    value=texelFetch(previousWake,prior,0).r*decay;
  for(uint j=0u;j<activeCount;++j){
    uint i=activeSource[j];
    vec4 a=sourceStart[i], b=sourceEnd[i];
    vec3 line=b.xyz-a.xyz, delta=point-a.xyz;
    float t=clamp(dot(delta,line)/max(.00001,dot(line,line)),0.,1.);
    vec3 off=delta-line*t;
    float r=mix(a.w,b.w,t);
    value=max(value,strength[i]*(1.-smoothstep(0.,r*r,dot(off,off))));
  }
  imageStore(nextWake,cell,vec4(value));
}
)GLSL";
inline const std::string particlesVertex = std::string("#version 460 core\n") +
                                           field::oceanCurrentGLSL +
                                           field::columnSampler + R"GLSL(
struct Spray {vec4 place,flight,ridge;};
layout(std430,binding=6) readonly buffer SprayStore {Spray spray[];};
uniform dvec3 eyeD;
uniform vec3 rightDir,upDir,forwardDir,wind10;
uniform mat4 projection;
uniform float clockTime;
uniform int snow,lip;
uniform float lensDepth;
uniform vec3 sun;
uniform float twilight;
layout(binding=25) uniform sampler3D disturbance;
uniform vec3 smokerMouth[12];
out vec2 shape;
out float opacity,eyeDepth,variant,heat,spark;
flat out vec3 centre;
layout(binding=18) uniform sampler3D wakeField;
uniform vec3 eyeFromWakeCentre;
uniform int wakeActive;
uint hash(uint x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);}
float rand(uint x){return float(hash(x)>>8u)/16777216.;}
void main(){
  const vec2 corners[6]=vec2[](vec2(-1,0),vec2(1,0),vec2(1,1),vec2(-1,0),vec2(1,1),vec2(-1,1));
  shape=corners[gl_VertexID%6];vec3 up=normalize(vec3(eyeD)),p;
  heat=0.;spark=0.;centre=vec3(0);
  if(snow==4) {
    uint id=uint(gl_InstanceID%64),stream=uint(gl_InstanceID/64);
    vec3 mouth=smokerMouth[stream];
    uint key=hash(id+9397u*stream);
    float life=7.+11.*rand(key+5u),age=fract(clockTime/life+rand(key+9u));
    variant=rand(key); float sizeSeed=rand(key+13u), swirlSeed=rand(key+29u);
    float rise=life*age*(.24+.22*variant);
    vec3 east=normalize(cross(abs(up.z)<.9?vec3(0,0,1):vec3(0,1,0),up)),north=cross(up,east);
    vec3 flow=oceanCurrent(wind10,lensDepth,.3);
    // Natural helical wander & plume dispersion so rising bubbles scatter organically
    // instead of forming rigid vertical dotted chains.
    float spread=(.14+.095*rise)*(.35+.65*swirlSeed);
    float theta=6.2831853*swirlSeed+rise*(1.4+1.6*variant);
    p=mouth+up*rise+flow*life*age*.36+
      spread*(east*cos(theta)+north*sin(theta))+
      (.045+.025*rise)*(east*sin(3.7*rise+variant*5.1)+north*cos(3.1*rise+sizeSeed*6.3));
    float distance=length(p);
    float r=max((.0045+.016*pow(sizeSeed,2.3))*(1.+.042*rise),.0013*distance);
    opacity=.58*(.45+.55*sizeSeed)*(1.-smoothstep(14.,30.,distance))*smoothstep(0.,.07,age)*(1.-smoothstep(.76,1.,age))
           *smoothstep(.02,.32,lensDepth-dot(p,up));
    p+=r*(rightDir*shape.x+upDir*(2.*shape.y-1.));
  } else if(snow==2) {
    // A buoyant jet: fast and narrow at the throat, slowing as it entrains
    // water and spreads into a billowing column that the current leans.
    uint i=uint(gl_InstanceID%96);
    vec3 mouth=smokerMouth[gl_InstanceID/96];
    ivec3 site=ivec3(floor(eyeD+dvec3(mouth)+.5lf));
    uint siteKey=uint(site.x)*73856093u^uint(site.y)*19349663u^uint(site.z)*83492791u;
    uint flake=hash(siteKey+i);
    float cycle=clockTime*mix(.065,.10,rand(flake))+rand(flake+1u), age=fract(cycle);
    uint seed=hash(flake+uint(int(floor(cycle))));
    variant=rand(seed);
    float height=(10.+4.*variant)*(1.-pow(1.-age,1.7)),r=.20+.16*height;
    vec3 east=normalize(cross(abs(up.z)<.9?vec3(0,0,1):vec3(0,1,0),up));
    vec3 north=cross(up,east);
    float eddy=6.283*rand(seed+1u)+age*(2.+3.*variant);
    float shell=r*(.68+.62*rand(seed+2u));
    p=mouth+up*height+shell*(east*cos(eddy)+north*sin(eddy))+
      oceanCurrent(wind10,lensDepth,.3)*(age*9.);
    centre=p;
    r=(.008+.020*variant)*max(1.,length(p)*.068);
    p+=r*(rightDir*shape.x+upDir*(2.*shape.y-1.)*(.7+.4*variant));
    opacity=(.82-.38*age)*smoothstep(0.,.025,age)*(1.-smoothstep(.70,1.,age));
    heat=exp(-.95*height-2.5*shell)*.55;
  } else if(snow==3) {
    // Each world cell owns its flake and its life cycle. A cell entering the
    // draw cube has the same position and phase as before the eye moved.
    // Three flakes share each cell so a beam core holds a dense drift.
    const double spacing=.76lf;
    int i=gl_InstanceID%8000;
    uint layer=uint(gl_InstanceID/8000);
    dvec3 eye=eyeD/spacing;
    ivec3 cell=ivec3(floor(eye))+ivec3(i%20-10,(i/20)%20-10,i/400-10);
    uint key=(uint(cell.x)*73856093u^uint(cell.y)*19349663u^uint(cell.z)*83492791u)+layer*2654435769u;
    float cycle=clockTime/20.+rand(key+9u), age=fract(cycle);
    key=hash(key+uint(int(floor(cycle))));
    variant=rand(key+7u);
    p=vec3((dvec3(cell)-eye+dvec3(rand(key),rand(key+1u),rand(key+2u)))*spacing)+
      (oceanCurrent(wind10,lensDepth,.3)-up*.054)*(20.*(age-.5));
    centre=p;
    float d=length(p);
    float wake=wakeActive!=0 ? textureLod(wakeField,.5+(p+eyeFromWakeCentre)/48.,0.).r : 0.;
    float pulse=.5+.5*cos(6.283*(clockTime*(.9+1.7*variant)+rand(key+4u)));
    spark=wake*smoothstep(.18,.68,variant)*(.22+.78*pulse*pulse*pulse);
    // Motes in front of the focus plane open into soft discs. The lens
    // spreads the same light over the disc, so each one dims as it grows.
    float blur=1.-smoothstep(.35,1.65,d);
    heat=blur;
    float r=(.0028+.0076*variant*variant+.014*spark)*max(1.,d*.16)*(1.+2.1*blur);
    opacity=exp(-d*.13)*(1.-smoothstep(6.0,15.0,d))*smoothstep(.18,.52,d)*(.42+.58*variant)*
      smoothstep(0.,.07,age)*(1.-smoothstep(.92,1.,age))*(.82+.45*columnAt(up).x)/
      (1.+2.8*blur);
    p+=r*(rightDir*shape.x+upDir*(2.*shape.y-1.));
  } else if(snow!=0) {
    float cycle=clockTime/25.+(twilight>0.?0.:float(gl_InstanceID%3)/3.);
    float age=fract(cycle);
    vec3 drift=oceanCurrent(wind10,lensDepth,.3)-up*.054;
    dvec3 eye=(eyeD-dvec3(twilight>0.?vec3(0):drift*(25.*age)))/1.8lf;
    int i=gl_InstanceID;
    ivec3 cell=ivec3(floor(eye))+ivec3(i%20-10,(i/20)%20-10,i/400-10);
    // Twilight flakes keep their phase as the eye crosses cell boundaries.
    float stagger=twilight>0.?rand(uint(cell.x)*1664525u^uint(cell.y)*1013904223u^uint(cell.z)):0.;
    age=fract(cycle+stagger);
    uint key=uint(cell.x)*73856093u^uint(cell.y)*19349663u^uint(cell.z)*83492791u^uint(int(floor(cycle+stagger)));
    variant=rand(key+7u);
    p=vec3(dvec3(cell)-eye+dvec3(rand(key),rand(key+1u),rand(key+2u)))*1.8;
    if(twilight>0.) p+=drift*(25.*(age-.5));
    float d=length(p),r=max((.0018+.005*variant)*max(1.,d*.20),.0016*d);
    opacity=(1.-smoothstep(7.,17.,d))*(.12+.32*variant)*smoothstep(.15,.55,d);
    opacity*=smoothstep(0.,.08,age)*(1.-smoothstep(.91,1.,age))*(.75+.45*columnAt(up).x);
    if(twilight>0.) {
      vec3 refracted=-refract(-sun,up,1./1.333);
      float mu=dot(p/max(d,.001),refracted);
      const float g=.79;
      float phase=(1.-g*g)/pow(max(.04,1.+g*g-2.*g*mu),1.5);
      opacity*=mix(.68,2.4,clamp(phase*.29,0.,1.))*smoothstep(0.,.25,lensDepth-dot(p,up));
      heat=textureLod(disturbance,.5+p/48.,0.).r;
      r*=mix(.52,1.18,variant);
    }
    p+=rightDir*r*shape.x+upDir*r*(2.*shape.y-1.);
  } else {
    shape.x=(shape.x+1.+2.*float(gl_VertexID/6))*.25-1.;
    Spray s=spray[gl_InstanceID+gl_BaseInstance];
    float age=clockTime-s.place.w;
    variant=s.flight.w;
    float life=1.+.75*variant;
    float winding=sin(shape.x*3.4+variant*21.);
    vec3 travel=s.flight.xyz*age+(wind10*.20-up*4.9)*age*age;
    p=vec3(dvec3(s.place.xyz)-eyeD)+travel;
    float width=(.32+1.25*variant)*(1.+.35*age);
    p+=s.ridge.xyz*(width*shape.x)+up*(shape.y*(.38+1.15*age)*(1.+.32*winding)) +
       wind10*(shape.y*age*(.10+.04*winding));
    float nearKeep=smoothstep(28.,56.,length(p));
    opacity=s.ridge.w*(1.-smoothstep(.20*life,life,age))*smoothstep(-.04,.10,age)*
            exp(-length(p)*.0018)*(.26+.28*variant)*nearKeep;
    if(lip!=0) {
      float curl=clamp(age/.42,0.,1.),arc=3.14*shape.y;
      vec3 dir=wind10/max(1.,length(wind10));
      p=vec3(dvec3(s.place.xyz)-eyeD)+s.ridge.xyz*(width*.85*shape.x)+
        dir*(age*3.+shape.y*(.35+.50*curl))+up*(.16+.30*sin(arc)-.45*curl*shape.y);
      opacity=s.ridge.w*(1.-smoothstep(.08,.42,age))*.50*nearKeep;
    }
    if(age<0. || age>life || s.flight.w<0.)opacity=0.;
  }
  eyeDepth=dot(p,forwardDir);
  gl_Position=projection*vec4(dot(p,rightDir),dot(p,upDir),-eyeDepth,1.);
}
)GLSL";
inline const std::string particlesFragment =
    std::string("#version 460 core\n") + marineLightGLSL + R"GLSL(
layout(binding=0) uniform sampler2D sceneDepth;
layout(binding=20) uniform sampler2D mediumMask;
layout(binding=21) uniform sampler3D waterFog;
uniform int snow,hasMedium;
uniform float nearZ,day,lensDepth;
uniform float sprayBacklight;
in vec2 shape;
in float opacity,eyeDepth,variant,heat,spark;
flat in vec3 centre;
out vec4 color;
float smokeHash(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
float smokeNoise(vec2 p){
  vec2 i=floor(p),f=p-i;f=f*f*(3.-2.*f);
  return mix(mix(smokeHash(i),smokeHash(i+vec2(1,0)),f.x),mix(smokeHash(i+vec2(0,1)),smokeHash(i+vec2(1,1)),f.x),f.y);
}
float smokeBillow(vec2 p){
  const mat2 turn=mat2(.8,.6,-.6,.8);
  float a=.5*smokeNoise(p);p=turn*p*2.03+1.7;
  a+=.25*smokeNoise(p);p=turn*p*2.01+4.1;
  a+=.125*smokeNoise(p);
  return a/.875;
}
void main(){
  ivec2 p=ivec2(gl_FragCoord.xy);
  float wet=hasMedium!=0?texelFetch(mediumMask,p,0).r:0.;
  float mask=snow!=0?wet:1.-wet;
  if(mask<=0. || opacity<=0.) discard;
  float z=nearZ/max(1.e-9,texelFetch(sceneDepth,p,0).r);
  vec2 uv=vec2(shape.x,shape.y*2.-1.);
  float soft=exp(-2.6*dot(uv,uv))*(1.-smoothstep(.42,1.,length(uv)));
  if(snow==3) soft=mix(soft,.62*(1.-smoothstep(.62,1.,length(uv))),heat);
  float wisps=.68+.32*sin(13.*shape.x+variant*40.+3.*shape.y+sin(7.*shape.x-3.*shape.y));
  wisps*=.76+.24*cos(21.*shape.x+6.*shape.y+variant*57.);
  float a=mask*opacity*soft*smoothstep(0.,snow!=0?.08:1.3,z-eyeDepth)*wisps;
  vec3 tint=snow!=0?vec3(.30,.62,.66):vec3(.70,.81,.82);
  if(snow==1 || snow==4) {
    float slice=clamp(log2(max(.25,eyeDepth)*4.)*.1,0.,1.);
    vec3 scatter=textureLod(waterFog,vec3(gl_FragCoord.xy/vec2(textureSize(sceneDepth,0)),(.5+63.*slice)/64.),0.).rgb;
    float sunlit=smoothstep(.003,.082,dot(scatter,vec3(.24,.64,.12)));
    tint=mix(vec3(.29,.53,.60),vec3(1.25,1.10,.74),sunlit);
    if(snow==4) {
      // A silvered rim and a sun glint: the bubble mirrors the bright window.
      float rim=exp(-14.*abs(length(uv)-.68));
      float gleam=exp(-11.*dot(uv-vec2(-.29,.47),uv-vec2(-.29,.47)));
      a=mask*opacity*smoothstep(0.,.09,z-eyeDepth)*min(1.,.85*rim+1.2*gleam);
      tint=mix(vec3(.62,.86,.90),vec3(1.45,1.36,1.08),sunlit)*1.5;
    } else {
      a*=.95+1.55*sunlit+1.7*heat;
      tint+=heat*vec3(.04,.97,1.3);
    }
  }
  if(snow==0) {
    a*=smoothstep(.12,.72,smokeBillow(uv*2.4+variant*17.));
    tint=mix(tint,vec3(1.27,1.18,.96),sprayBacklight);
  }
  float deep=smoothstep(120.,200.,lensDepth);
  if(snow==2 || snow==3) {
    vec3 L;
    float lamp=0.;
    if(snow==2) lamp=spotBeam(0,centre,L)+spotBeam(1,centre,L);
    else for(int j=0;j<2;++j){
      // Marine snow shows only where a beam core crosses it, like the
      // scattering in the water around it, and brightest when the camera
      // looks back up the beam toward the lamp.
      float e=spotBeam(j,centre,L);
      float core=smoothstep(.80,.980,dot(-L,lampAxis[j]));
      float cosine=dot(-L,-normalize(centre));
      float hg=.32/pow(1.36-1.2*cosine,1.5);
      lamp+=4.8*e*mix(.001,1.,core)*(.62+.38*hg);
    }
    vec3 scatter=snow==2 ? mix(vec3(.07,.075,.085),vec3(.24,.23,.22),variant) :
                          vec3(.96,.98,1.0);
    tint=snow==2 ? scatter*(.004+lamp*.65) : scatter*(.00008+lamp/(1.+.10*lamp));
    tint+=snow==2 ? heat*vec3(1.55,.36,.04) : spark*vec3(.10,2.6,8.0);
    tint*=exp(-length(centre)*vec3(.072,.054,.046));
    a*=deep;
    color=vec4(a*tint,a);
  } else {
    if(snow==1) a*=1.-deep;
    color=vec4(a*tint*mix(.08+.92*day,1.,float(snow==1)*deep),a);
  }
}
)GLSL";

class OceanEffects {
  Program impacts{impactCompute.c_str()}, breaking{breakingCompute.c_str()},
      lens{lensCompute.c_str()}, classify{maskCompute},
      fog{volumeCompute.c_str()},
      particles{particlesVertex.c_str(), particlesFragment.c_str()},
      wake{wakeCompute}, twilightWake{twilightWakeCompute};
  VentShrimpSwarm shrimpSwarm;
  GLuint disturbance=0;
  GLuint foam[2]{}, deflection = 0, lensSamples = 0, face = 0, mask = 0,
                    volume = 0, ssbo = 0, commands = 0, dispatch = 0;
  GLuint lastMask = 0, lensVertices = 0, stamps = 0;
  GLuint wakeField[2]{};
  int wakeFront = 0;
  Axis wakeCentre{};
  double wakeTime = 0., lastWakeSource = 0.;
  bool wakeValid = false;
  bool lensActive = false;
  bool hadMask = false, maskWasActive = false;
  int w = 0, h = 0, latest = 0, gridX = 0, gridY = 0;
  int froxelWidth = 0, froxelHeight = 0;
  float lensDepth = 0.;
  double lastTime = -1e30;
  Axis origin{}, east{}, north{}, patchUp{}, patchEast{}, patchNorth{};
  V3 wind{};
  bool local = false, submerged = false;
  static GLuint texture(GLenum format, int width, int height, int levels = 1) {
    GLuint id;
    glCreateTextures(GL_TEXTURE_2D, 1, &id);
    glTextureStorage2D(id, levels, format, width, height);
    glTextureParameteri(id, GL_TEXTURE_MIN_FILTER,
                        levels > 1 ? GL_LINEAR_MIPMAP_LINEAR : GL_LINEAR);
    glTextureParameteri(id, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTextureParameteri(id, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(id, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return id;
  }
  void updateWake(const RenderFrame &f, const WakeSources &sources) {
    // Nearest-cell history reads are exact on this world-aligned 75 cm grid.
    // Only the particle lookup interpolates. Repeated scrolling never blurs it.
    constexpr double spacing = .75;
    Axis centre{std::floor(f.eyeD.x / spacing) * spacing,
                std::floor(f.eyeD.y / spacing) * spacing,
                std::floor(f.eyeD.z / spacing) * spacing};
    Axis shift = (centre - wakeCentre) * (1. / spacing);
    double elapsed = f.time - wakeTime;
    bool reset = !wakeValid || f.historyReset || elapsed < 0. || elapsed > 4. ||
                 std::max({std::abs(shift.x), std::abs(shift.y),
                           std::abs(shift.z)}) >= 64.;
    if (sources.count)
      lastWakeSource = f.time;
    else if (reset || f.time - lastWakeSource > 4.) {
      wakeValid = false;
      return;
    }
    if (!reset && elapsed < 1. / 30. && inner(shift, shift) < 16.)
      return;
    if (!wakeField[0]) {
      glCreateTextures(GL_TEXTURE_3D, 2, wakeField);
      for (GLuint tex : wakeField) {
        glTextureStorage3D(tex, 1, GL_R16F, 64, 64, 64);
        glTextureParameteri(tex, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTextureParameteri(tex, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        for (GLenum axis :
             {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_TEXTURE_WRAP_R})
          glTextureParameteri(tex, axis, GL_CLAMP_TO_BORDER);
      }
    }
    wake.use();
    wake.set("eyeFromCentre", (f.eyeD - centre).render());
    wake.set("decay", reset ? 0.f : float(std::exp(-elapsed / .5)));
    glUniform3i(wake.loc("cellShift"), int(shift.x), int(shift.y),
                int(shift.z));
    wake.set("sourceCount", sources.count);
    if (sources.count) {
      glUniform4fv(wake.loc("sourceStart[0]"), sources.count,
                   sources.starts.front().data());
      glUniform4fv(wake.loc("sourceEnd[0]"), sources.count,
                   sources.ends.front().data());
      glUniform1fv(wake.loc("strength[0]"), sources.count,
                   sources.strengths.data());
    }
    glBindTextureUnit(0, wakeField[wakeFront]);
    wakeFront = 1 - wakeFront;
    glBindImageTexture(0, wakeField[wakeFront], 0, GL_TRUE, 0, GL_WRITE_ONLY,
                       GL_R16F);
    glDispatchCompute(16, 16, 16);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                    GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    wakeCentre = centre;
    wakeTime = f.time;
    wakeValid = true;
  }
  void resize(int width, int height) {
    if (width != w || height != h) {
      w = width;
      h = height;
      glDeleteTextures(1, &face);
      glDeleteTextures(1, &mask);
      glDeleteTextures(1, &lastMask);
      face = texture(GL_R8_SNORM, w, h);
      mask = texture(GL_RG16F, w, h);
      lastMask = texture(GL_RG16F, w, h);
      hadMask = false;
    }
    // Broad deep-water shafts need fewer columns than caustics in the surf.
    const int tile = twilight > 0.f ? 12 : 8;
    int columns = (w + tile - 1) / tile, rows = (h + tile - 1) / tile;
    if (columns == froxelWidth && rows == froxelHeight) return;
    froxelWidth = columns;
    froxelHeight = rows;
    glDeleteTextures(1, &volume);
    glCreateTextures(GL_TEXTURE_3D, 1, &volume);
    glTextureStorage3D(volume, 1, GL_RGBA16F, columns, rows, 64);
    for (GLenum axis :
         {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T, GL_TEXTURE_WRAP_R})
      glTextureParameteri(volume, axis, GL_CLAMP_TO_EDGE);
    glTextureParameteri(volume, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTextureParameteri(volume, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  }
  static void axisUniform(Program &p, const char *name, Axis v) {
    glUniform3d(p.loc(name), v.x, v.y, v.z);
  }
  void grid(Program &p) const {
    axisUniform(p, "gridOrigin", origin);
    p.set("gridEast", east.render());
    p.set("gridNorth", north.render());
    p.set("wind10", local ? wind : V3{});
    glUniform2i(p.loc("gridKey"), gridX, gridY);
  }
  static void camera(Program &p, const RenderFrame &f) {
    axisUniform(p, "eyeD", f.eyeD);
    p.set("forwardDir", f.forward);
    float scale = std::tan(.5f * f.fov);
    p.set("rightSpan", f.right * (scale * f.aspect));
    p.set("upSpan", f.up * scale);
    p.set("jitter", f.jitterX, f.jitterY);
    p.set("nearZ", f.nearZ);
  }

public:
  ~OceanEffects() {
    glDeleteTextures(2, foam);
    glDeleteTextures(2, wakeField);
    for (GLuint id :
         {deflection, lensSamples, face, mask, lastMask, volume, stamps, disturbance})
      glDeleteTextures(1, &id);
    glDeleteBuffers(1, &ssbo);
    glDeleteBuffers(1, &commands);
    glDeleteBuffers(1, &dispatch);
    glDeleteBuffers(1, &lensVertices);
  }
  GLuint waterMask() const { return submerged ? mask : 0; }
  GLuint previousMask() const { return hadMask ? lastMask : 0; }
  float twilight=0;
  MarineLight marine{};
  std::array<Axis, 2> hullContacts{};
  float hullWake = 0;
  GLuint fogVolume() const { return volume; }
  GLuint faceTexture() const { return submerged ? face : 0; }
  double firstHistoryTick(const RenderFrame &f) const {
    Axis d = normalized(f.eyeD) * radius - origin;
    if (!local || f.time < lastTime || f.time - lastTime > 2. ||
        inner(d, d) > 256. * 256.)
      return std::floor(f.time * 8.) / 8. - 6.;
    return (std::floor(lastTime * 8.) + 1.) / 8.;
  }
  template <class Bind>
  void prepare(const RenderFrame &f, int width, int height, float clearance,
               float exposure, Axis material, bool offshore, Bind bind,
               const SeaState *sea, bool historyOnly = false,
               double tideOffset = 0.) {
    bool wasLocal = local;
    lensDepth = std::max(0.f, -clearance);
    lensActive = offshore && std::abs(clearance) < 2.;
    local = offshore && clearance < 450.;
    submerged = local && clearance < 2.;
    if (!historyOnly) {
      hadMask = maskWasActive;
      maskWasActive = submerged;
      if (submerged || hadMask)
        std::swap(mask, lastMask);
    }
    if (!local)
      return;
    if (!foam[0]) {
      for (auto &tex : foam)
        tex = texture(GL_RG16F, 512, 512);
      stamps = texture(GL_R32UI, 512, 512);
      glTextureParameteri(stamps, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
      glTextureParameteri(stamps, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
      deflection = texture(GL_RGBA16F, 512, 512, 10);
      lensSamples = texture(GL_RGBA32F, 65, 65);
      glCreateBuffers(1, &lensVertices);
      glNamedBufferData(lensVertices, 25 * 25 * 16, nullptr, GL_DYNAMIC_DRAW);
      glCreateBuffers(1, &dispatch);
      glNamedBufferData(dispatch, 12, nullptr, GL_DYNAMIC_DRAW);
      glCreateBuffers(1, &ssbo);
      glNamedBufferData(ssbo, 16384 * 48, nullptr, GL_DYNAMIC_DRAW);
      glCreateBuffers(1, &commands);
      glNamedBufferData(commands, 16 * 16, nullptr, GL_DYNAMIC_DRAW);
    }
    Axis n = normalized(f.eyeD);
    auto uv = cubePoint(n.render());
    Axis base = cubeAxis(uv.face, std::round(uv.u * 256.) / 256.,
                         std::round(uv.v * 256.) / 256.);
    Axis e = normalized(wedge(
             std::abs(base.z) < .95 ? Axis{0, 0, 1} : Axis{0, 1, 0}, base)),
         t = wedge(base, e);
    Axis delta = (n - base) * radius;
    int x = int(std::round(inner(delta, e))),
        y = int(std::round(inner(delta, t)));
    Axis anchor = normalized(base + (e * x + t * y) * (1. / radius)) * radius;
    double dt = f.time - lastTime;
    bool reset = !wasLocal || dt < 0 || dt > 1. ||
                 inner(anchor - origin, anchor - origin) > 512. * 512.;
    // Deep in the abyssal zone (>600 m below sea level), the 256 m froxel
    // volume never approaches the surface, surface spray is out of sight, and
    // refracted sunlight is attenuated to zero; skip surface foam/deflection.
    if (clearance < -600.f) {
      origin = anchor;
      east = e;
      north = t;
      gridX = x;
      gridY = y;
      wind = surfaceWind(n.render(), f.time);
      if (reset) {
        std::array<float, 4> zeros{};
        for (auto tex : foam)
          glClearTexImage(tex, 0, GL_RG, GL_FLOAT, zeros.data());
        glClearTexImage(deflection, 0, GL_RGBA, GL_FLOAT, zeros.data());
        std::array<std::array<unsigned, 4>, 16> empty{};
        for (unsigned i = 0; i < 16; ++i)
          empty[i] = {24, 0, 0, i * 1024};
        glNamedBufferSubData(commands, 0, sizeof(empty), empty.data());
      }
      lastTime = f.time;
      if (historyOnly)
        return;
      resize(width, height);
      float zero = 0;
      glClearTexImage(face, 0, GL_RED, GL_FLOAT, &zero);
      return;
    }
    // Above water the rolling foam advances at the 8 Hz emission clock; its
    // drift over one tick is a few centimetres of a one-metre texel. The
    // light field under the surface needs every frame.
    if (!historyOnly && !reset && !submerged &&
        std::floor(f.time * 8.) == std::floor(lastTime * 8.))
      return;
    breaking.use();
    bind(breaking);
    axisUniform(breaking, "oldOrigin", reset ? anchor : origin);
    breaking.set("oldEast", east.render());
    breaking.set("oldNorth", north.render());
    origin = anchor;
    east = e;
    north = t;
    gridX = x;
    gridY = y;
    wind = surfaceWind(n.render(), f.time);
    grid(breaking);
    breaking.set("sun", f.sun);
    breaking.set("historyValid", float(!reset));
    breaking.set("deltaTime", float(reset ? 0. : dt));
    breaking.set("clockTime", float(f.time));
    breaking.set("resolveWaves", 1.f);
    breaking.set("shoreExposure", exposure);
    breaking.set("hullWake", hullWake);
    for (int i = 0; i < 2; ++i) {
      Axis d = hullContacts[i] - origin;
      breaking.set(i ? "hullTip[1]" : "hullTip[0]", float(inner(d, east)),
                   float(inner(d, north)));
    }
    int slot = int(std::fmod(std::floor(f.time * 8.), 16.) + 16.) % 16;
    if (reset) {
      std::array<std::array<unsigned, 4>, 16> empty{};
      for (unsigned i = 0; i < 16; ++i)
        empty[i] = {24, 0, 0, i * 1024};
      glNamedBufferSubData(commands, 0, sizeof(empty), empty.data());
    }
    bool emit = reset || std::floor(f.time * 8.) != std::floor(lastTime * 8.);
    if (emit) {
      unsigned zero = 0;
      glNamedBufferSubData(commands, slot * 16 + 4, 4, &zero);
    }
    breaking.set("emitSlot", emit ? slot : -1);
    breaking.set("coldStart", int(reset));
    axisUniform(breaking, "sprayEye", f.eyeD);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, ssbo);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, commands);
    glBindTextureUnit(7, foam[latest]);
    glBindTextureUnit(22, stamps);
    glBindImageTexture(0, foam[1 - latest], 0, GL_FALSE, 0, GL_WRITE_ONLY,
                       GL_RG16F);
    glBindImageTexture(1, deflection, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                       GL_RGBA16F);
    glDispatchCompute(64, 64, 1);
    latest = 1 - latest;
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                    GL_TEXTURE_UPDATE_BARRIER_BIT |
                    GL_SHADER_STORAGE_BARRIER_BIT | GL_COMMAND_BARRIER_BIT |
                    GL_BUFFER_UPDATE_BARRIER_BIT);
    unsigned clear = 0;
    glClearTexImage(stamps, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, &clear);
    impacts.use();
    grid(impacts);
    impacts.set("clockTime", float(f.time));
    glBindTextureUnit(7, deflection);
    glBindImageTexture(0, stamps, 0, GL_FALSE, 0, GL_READ_WRITE, GL_R32UI);
    glDispatchCompute(256, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT |
                    GL_TEXTURE_FETCH_BARRIER_BIT |
                    GL_TEXTURE_UPDATE_BARRIER_BIT);
    lastTime = f.time;
    if (!submerged || historyOnly)
      return;
    resize(width, height);
    float zero = 0;
    glClearTexImage(face, 0, GL_RED, GL_FLOAT, &zero);
    if (std::abs(clearance) < 2.) {
      patchUp = material;
      patchEast = normalized(
          wedge(std::abs(material.z) < .95 ? Axis{0, 0, 1} : Axis{0, 1, 0},
                material));
      patchNorth = wedge(material, patchEast);
      // An FP16 displacement error of even 1 mm spans many pixels at the
      // near plane. Publish the exact physics vertices under the aperture;
      // the rest of the continuously stitched grid uses the GPU FFT.
      std::array<field::vec4, 25 * 25> positions;
      Packet packet(f.time);
      LensBandCache lensCache(f.time);
      for (int i = 0; i < 25 * 25; ++i) {
        Axis q = normalized(material + (patchEast * ((i % 25 - 12) * .01) +
                                        patchNorth * ((i / 25 - 12) * .01)) *
                                           (1. / radius));
        auto wave = ocean::field(q, f.time, {}, {}, -1, sea,
                                 sea ? &packet : nullptr, &lensCache);
        Axis rel = q * (radius + tideOffset) - f.eyeD +
                   (q * wave.height + wave.offset) * exposure;
        positions[i] = {float(rel.x), float(rel.y), float(rel.z), 0};
      }
      glNamedBufferSubData(lensVertices, 0, sizeof(positions),
                           positions.data());
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 8, lensVertices);
      lens.use();
      bind(lens);
      lens.set("lensActive", 1);
      lens.set("preciseLens", 1);
      lens.set("clockTime", float(f.time));
      lens.set("lensExposure", exposure);
      camera(lens, f);
      axisUniform(lens, "material", material);
      axisUniform(lens, "east", patchEast);
      axisUniform(lens, "north", patchNorth);
      lens.set("resolveWaves", 1.f);
      glBindImageTexture(0, lensSamples, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                         GL_RGBA32F);
      glDispatchCompute(9, 9, 1);
      glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
    }
    glGenerateTextureMipmap(deflection);
  }
  void bindSurface(Program &p, const RenderFrame &f) const {
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 8, lensVertices);
    p.set("lensActive", int(lensActive));
    p.set("preciseLens", int(lensActive));
    grid(p);
    p.set("foamActive", int(local));
    p.set("clockTime", float(f.time));
    glBindTextureUnit(7, foam[latest]);
  }
  static GLsizei bindSmokers(Program &program, const RenderFrame &frame,
                             const std::vector<Axis> &mouths) {
    std::array<V3, 12> offsets{};
    auto count = std::min(mouths.size(), offsets.size());
    for (size_t i = 0; i < count; ++i)
      offsets[i] = (mouths[i] - frame.eyeD).render();
    glUniform3fv(program.loc("smokerMouth[0]"), GLsizei(count),
                 &offsets.front().x);
    return GLsizei(count);
  }
  void finishMask(GLuint fbo, float clearance, const RenderFrame &f,
                  const ShadowBindings &shadows) {
    if (!submerged)
      return;
    glNamedFramebufferDrawBuffer(fbo, GL_COLOR_ATTACHMENT0);
    glNamedFramebufferTexture(fbo, GL_COLOR_ATTACHMENT1, 0, 0);
    classify.use();
    classify.set("clearance", clearance);
    camera(classify, f);
    classify.set("patchUp", patchUp.render());
    classify.set("patchEast", patchEast.render());
    classify.set("patchNorth", patchNorth.render());
    std::array<GLuint, 3> groups{GLuint((froxelWidth + 7) / 8),
                                 GLuint((froxelHeight + 7) / 8), 0};
    glNamedBufferSubData(dispatch, 0, sizeof(groups), groups.data());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, dispatch);
    glBindTextureUnit(0, lensSamples);
    glBindTextureUnit(1, face);
    glBindImageTexture(0, mask, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RG16F);
    glDispatchCompute((w + 7) / 8, (h + 7) / 8, 1);
    glMemoryBarrier(GL_COMMAND_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT |
                    GL_BUFFER_UPDATE_BARRIER_BIT);
    fog.use();
    camera(fog, f);
    Shadows::bind(fog, shadows, f.eyeD, 4);
    grid(fog);
    marine.bind(fog);
    fog.set("twilight",twilight);
    fog.set("smokerTime", float(f.time));
    fog.set("sun", f.sun);
    fog.set("clearance", clearance);
    glBindTextureUnit(7, deflection);
    glBindImageTexture(0, volume, 0, GL_TRUE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, dispatch);
    glDispatchComputeIndirect(0);
    glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, 0);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
  }
  void drawParticles(const RenderFrame &f, GLuint depth, GLuint vao,
                     const std::vector<Axis> &mouths, const std::vector<Axis> &seeps,
                     const WakeSources &sources,
                     const std::vector<WarmRimAnchor> &warmRims = {}) {
    bool deep = submerged && lensDepth > 120.f;
    if (deep)
      updateWake(f, sources);
    else
      wakeValid = false;
    if (!local)
      return;
    if (deep) {
      std::vector<WarmRimAnchor> activeRims = warmRims;
      if (activeRims.empty() && !mouths.empty()) {
        for (size_t i = 0; i < mouths.size() && activeRims.size() < size_t(kMaxVentShrimpRims); ++i) {
          Axis up = normalized(mouths[i]);
          activeRims.push_back({mouths[i] - up * 0.65, up, 1.05f, 0.95f});
        }
      }
      if (!activeRims.empty())
        shrimpSwarm.draw(f, marine, depth, waterMask(), volume, lensDepth,
                         submerged, activeRims);
    }
    if(submerged && twilight) {
      if(!disturbance) {
        glCreateTextures(GL_TEXTURE_3D,1,&disturbance);
        glTextureStorage3D(disturbance,1,GL_R8,64,64,64);
        glTextureParameteri(disturbance,GL_TEXTURE_MIN_FILTER,GL_LINEAR);
        glTextureParameteri(disturbance,GL_TEXTURE_MAG_FILTER,GL_LINEAR);
      }
      twilightWake.use();
      glUniform4fv(twilightWake.loc("wakeBody"),2,marine.wakeBody[0].data());
      glUniform4fv(twilightWake.loc("wakeFlow"),2,marine.wakeFlow[0].data());
      glBindImageTexture(0,disturbance,0,GL_TRUE,0,GL_WRITE_ONLY,GL_R8);
      glDispatchCompute(16,16,16);
      glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
      glBindTextureUnit(25,disturbance);
    }
    particles.use();
    camera(particles, f);
    particles.set("rightDir", f.right);
    particles.set("upDir", f.up);
    particles.set("projection", sceneProjection(f));
    particles.set("clockTime", float(f.time));
    particles.set("sprayBacklight", geology::ease(.12f, .93f, dot(f.forward, f.sun)));
    particles.set(
        "day",
        geology::ease(-.08f, .25f, dot(normalized(f.eyeD).render(), f.sun)));
    particles.set("sun",f.sun);
    particles.set("twilight",twilight);
    particles.set("lensDepth", lensDepth);
    particles.set("wind10", wind);
    particles.set("hasMedium", int(submerged));
    if (deep) {
      marine.bind(particles);
      particles.set("wakeActive", int(wakeValid));
      if (wakeValid) {
        glBindTextureUnit(18, wakeField[wakeFront]);
        particles.set("eyeFromWakeCentre", (f.eyeD - wakeCentre).render());
      }
    }
    glBindTextureUnit(0, depth);
    glBindTextureUnit(20, waterMask());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, ssbo);
    glBindVertexArray(vao);
    glDisable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFuncSeparate(GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO,
                        GL_ONE_MINUS_SRC_ALPHA);
    if (!submerged || lensDepth <= 600.f) {
      particles.set("snow", 0);
      particles.set("lip", 1);
      glBindBuffer(GL_DRAW_INDIRECT_BUFFER, commands);
      glMultiDrawArraysIndirect(GL_TRIANGLES, nullptr, 16, 0);
      particles.set("lip", 0);
      glMultiDrawArraysIndirect(GL_TRIANGLES, nullptr, 16, 0);
      glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
    }
    if (submerged) {
      if (deep && !mouths.empty()) {
        GLsizei count = bindSmokers(particles, f, mouths);
        particles.set("snow", 2);
        glDrawArraysInstanced(GL_TRIANGLES, 0, 6, 96 * count);
      }
      glBindTextureUnit(21,volume);
      if (!seeps.empty()) {
        GLsizei count=bindSmokers(particles,f,seeps);
        particles.set("snow",4);
        glDrawArraysInstanced(GL_TRIANGLES,0,6,64*count);
      }
      if (lensDepth < 200.f) {
        particles.set("snow", 1);
        glDrawArraysInstanced(GL_TRIANGLES, 0, 6, 8000);
      }
      if (deep) {
        particles.set("snow", 3);
        glDrawArraysInstanced(GL_TRIANGLES, 0, 6, 5 * 8000);
      }
    }
    glDisable(GL_BLEND);
  }
};
} // namespace planet::ocean
