#pragma once
#include "gpu_profiler.hpp"
#include "planet_canopy_shaders.hpp"
#include "planet_gbuffer.hpp"
#include "planet_ibl.hpp"
#include "planet_ssr.hpp"
#include "world_terrain.hpp"
#include <array>
#include <optional>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

namespace planet::screen_light {

// All positions here are metres in camera space, with positive Z forward.
// Geometry keeps linear Z in float32. Zero marks sky or a protected surface.
inline constexpr char common[] = R"GLSL(#version 460 core
layout(local_size_x=8, local_size_y=8) in;
layout(binding=0) uniform sampler2D depthMap;
layout(binding=1) uniform sampler2D geometry;
layout(binding=2) uniform sampler2D noiseTile;
layout(binding=3) uniform sampler2D scene;
layout(binding=8) uniform sampler2D diffuseMap;
layout(binding=9) uniform sampler2D worldNormals;
layout(binding=10) uniform sampler2D linearDepth;
uniform bool exactMaterial;
uniform vec2 tangent, jitter;
uniform ivec2 screenSize;
uniform vec2 projScale, projBias, screenScale, screenBias;
uniform float fpScale;
uniform int phase;
const float pi=3.14159265359;
const float invPi=0.31830988618;
ivec2 size(){return screenSize;}
bool inside(ivec2 p, ivec2 s){return all(greaterThanEqual(p,ivec2(0))) && all(lessThan(p,s));}
vec3 position(ivec2 p,float z){
  return vec3(fma(vec2(p),projScale,projBias),1.)*z;
}
vec2 project(vec3 p){return fma(p.xy/p.z,screenScale,screenBias);}
float noise(ivec2 p){return texelFetch(noiseTile,(p+phase*ivec2(29,47))&63,0).r;}
vec4 surface(ivec2 p){return texelFetch(geometry,p,0);}
float depthLin(ivec2 p){return texelFetch(linearDepth,p,0).r;}
ivec2 halfSite(ivec2 p){return min(2*p+1,screenSize-1);}
float footprint(float z){return fpScale*z;}
float edgeWeightFast(vec3 pos,vec3 n,ivec2 q,vec4 other,float invPlane,float invLen){
  if(other.w<=0.)return 0.;
  vec3 offset=position(q,other.w)-pos;
  float nd=max(dot(n,other.xyz),0.);
  float nd2=nd*nd; float nd4=nd2*nd2;
  return (nd4*nd4)*exp2(-abs(dot(n,offset))*invPlane-length(offset)*invLen);
}
float edgeWeight(vec3 pos,vec3 n,ivec2 q,vec4 other){
  float scale=max(.012,footprint(pos.z));
  return edgeWeightFast(pos,n,q,other,1./(.012+.75*scale),1./(12.*scale));
}
)GLSL";

inline constexpr char depthGeometry[] = R"GLSL(
uniform float nearZ;
float linearZ(ivec2 p){
  float d=texelFetch(depthMap,clamp(p,ivec2(0),screenSize-1),0).r;
  return d>0.?nearZ/max(d,1e-30):0.;
}
vec3 derivative(ivec2 p,ivec2 axis,vec3 centre){
  ivec2 lo=p-axis,hi=p+axis;
  float a=linearZ(lo),b=linearZ(hi);
  // Pick a one-sided derivative on the centre surface at a silhouette.
  bool left=inside(lo,screenSize) && a>0. &&
            (!inside(hi,screenSize) || b<=0. || abs(a-centre.z)<abs(b-centre.z));
  if(left)return centre-position(lo,a);
  return b>0. && inside(hi,screenSize) ? position(hi,b)-centre : vec3(0);
}
// Intersections follow the rasterized surface. A normal map can tilt the
// lighting hemisphere without adding any geometry above that plane.
vec3 planeNormal(ivec2 p,vec3 pos){
  vec3 n=cross(derivative(p,ivec2(1,0),pos),derivative(p,ivec2(0,1),pos));
  n=dot(n,n)>1e-16 ? normalize(n) : normalize(-pos);
  return dot(n,pos)>0.?-n:n;
}
)GLSL";

inline const std::string geometryPass = std::string(depthGeometry) + R"GLSL(
layout(rgba32f,binding=0) uniform writeonly image2D result;
layout(r32f,binding=1) uniform writeonly image2D depthOut;
layout(binding=4) uniform sampler2D waterCourses;
uniform float eyeAltitude, globeRadius, minDepth250;
uniform vec3 radial,eyeWorld,worldRight,worldUp,worldForward;
shared uint tileActive;
bool water(vec3 pos){
  vec3 offset=worldRight*pos.x+worldUp*pos.y+worldForward*pos.z;
  float along=dot(offset,radial);
  // Local expansion of radial height avoids subtracting two globe radii.
  float height=eyeAltitude+along+(dot(offset,offset)-along*along)/(2.*globeRadius);
  float tolerance=.14+min(.25,footprint(pos.z));
  if(abs(height)<tolerance)return true;
  if(eyeWorld.y<.99*globeRadius)return false;
  vec3 world=eyeWorld+offset;
  vec2 xz=globeRadius*world.xz/world.y;
  if(max(abs(xz.x),abs(xz.y))>25000.)return false;
  // The survey rivers are triangle strips. The lookup uses their actual
  // course, level and widths, including the secondary braid.
  for(int i=0;i<4;++i){
    float coordinate=i==0?xz.y:xz.x;
    float u=((coordinate+24576.)/24.+.5)/2049.;
    vec4 course=textureLod(waterCourses,vec2(u,(float(i)+.5)/4.),0.);
    float across=i==0?xz.x:xz.y;
    if(course.z<=0. || min(abs(across-course.x),abs(across-course.w))>course.z)continue;
    if(abs(height-course.y)<tolerance+.15)return true;
    if(i==0 && (abs(xz.y+14784.)<160. || abs(xz.y+6144.)<160.)){
      // At a cataract the distinct strands cross several survey rows.
      float top=textureLod(waterCourses,vec2(u-8./2049.,.125),0.).y;
      float base=textureLod(waterCourses,vec2(u+8./2049.,.125),0.).y;
      if(height>=base-tolerance && height<=top+tolerance)return true;
    }
  }
  return false;
}
void main(){
  ivec2 p=ivec2(gl_GlobalInvocationID.xy);
  bool inBounds=inside(p,screenSize);
  if(gl_LocalInvocationIndex==0u) tileActive=0u;
  barrier();
  float rawD=inBounds?texelFetch(depthMap,p,0).r:0.;
  bool valid=rawD>minDepth250;
  if(valid) atomicOr(tileActive,1u);
  barrier();
  if(!inBounds)return;
  if(tileActive==0u || !valid){
    imageStore(result,p,vec4(0));
    imageStore(depthOut,p,vec4(0));
    return;
  }
  float z=nearZ/rawD;
  vec4 g=vec4(0);
  if(z<250.){
    vec3 pos=position(p,z);
    float coverage=exactMaterial?texelFetch(diffuseMap,p,0).a:0.;
    if(hasOpaqueMaterial(coverage)){
      vec3 world=decodeMaterialNormal(texelFetch(worldNormals,p,0).rg);
      vec3 n=vec3(dot(world,worldRight),dot(world,worldUp),dot(world,worldForward));
      vec3 v=normalize(-pos);
      g=vec4(n-2.*min(dot(n,v),0.)*v,z);
    } else if(coverage==0. && !water(pos)){
      g=vec4(planeNormal(p,pos),z);
    }
  }
  imageStore(result,p,g);
  imageStore(depthOut,p,vec4(g.w,0.,0.,0.));
}
)GLSL";

inline const std::string sectorGLSL = R"GLSL(
// A depth tap subtends a finite angular interval. Union these intervals so
// leaves can occlude a slice while light still passes between them (SSILVB).
uint sectorMask(float lo,float hi){
  int a=clamp(int(floor(32.*lo+.5)),0,32),b=clamp(int(floor(32.*hi+.5)),0,32);
  if(b<=a) return 0u;
  return (0xffffffffu>>uint(32-(b-a)))<<uint(a);
}
// Fast 4-term minimax atan2(y, x) / pi (max error < 0.003 deg, < 0.05% of one sector).
float fastAtan2InvPi(float y,float x){
  float ax=abs(x),ay=abs(y);
  float mn=min(ax,ay),mx=max(ax,ay);
  float t=mn/max(mx,1e-30);
  float t2=t*t;
  float r=t*(0.3182530+t2*(-0.1021242+t2*(0.0457913-t2*0.0119201)));
  if(ay>ax) r=0.5-r;
  if(x<0.) r=1.-r;
  return y<0.?-r:r;
}
)GLSL";
inline const std::string horizonPass = sectorGLSL + R"GLSL(
layout(rgba16f,binding=0) uniform writeonly image2D result;
shared uint tileActive;
shared float tileZ[256]; // 16x16 LDS linearDepth cache (8x8 block + 4-px halo, 1 KB)
const float cosQuad[8]=float[](0.19509032,0.55557023,0.83146961,0.98078528,
                               0.98078528,0.83146961,0.55557023,0.19509032);
const float stepCos=0.92387953, stepSin=0.38268343;
const float c45=0.70710678;
void main(){
  ivec2 p=ivec2(gl_GlobalInvocationID.xy);
  ivec2 wgBase=ivec2(gl_WorkGroupID.xy)*8-4;
  ivec2 lid=ivec2(gl_LocalInvocationID.xy);
  bool inBounds=inside(p,screenSize);
  if(gl_LocalInvocationIndex==0u) tileActive=0u;
  barrier();
  float gz=inBounds?depthLin(p):0.;
  tileZ[(lid.y+4)*16+(lid.x+4)]=gz;
  if(gz>0.) atomicOr(tileActive,1u);
  barrier();
  if(tileActive==0u){
    if(inBounds) imageStore(result,p,vec4(0.,0.,-1.,1.));
    return;
  }
  for(uint idx=gl_LocalInvocationIndex;idx<256u;idx+=64u){
    int tx=int(idx&15u), ty=int(idx>>4);
    if(tx>=4 && tx<12 && ty>=4 && ty<12) continue;
    ivec2 gp=wgBase+ivec2(tx,ty);
    tileZ[idx]=inside(gp,screenSize)?depthLin(gp):0.;
  }
  barrier();
  if(!inBounds)return;
  if(gz<=0.){
    imageStore(result,p,vec4(0.,0.,-1.,1.));
    return;
  }
  vec3 n=surface(p).xyz;
  vec2 xy=fma(vec2(p),projScale,projBias);
  vec3 pos=vec3(xy,1.)*gz, v=normalize(-pos);
  float radius=mix(.35,1.8,smoothstep(.7,22.,gz));
  float r2=radius*radius;
  float invFp=1./footprint(gz);
  float nv=max(dot(n,v),1e-6);
  vec3 axisX=normalize(vec3(1,0,0)-v*v.x),axisY=cross(axisX,v);
  float rotation=noise(p),offset=noise(p+ivec2(23,17));
  float phi0=rotation*(pi*.25);
  float cPhi=cos(phi0),sPhi=sin(phi0);
  float visibility=0.;
  vec3 bent=vec3(0);
  for(int slice=0;slice<4;++slice){
    vec3 d=axisX*cPhi+axisY*sPhi;
    float ncPhi=(cPhi-sPhi)*c45;
    sPhi=(sPhi+cPhi)*c45;
    cPhi=ncPhi;
    vec2 screenAxis=d.xy-xy*d.z;
    float axisLen=length(screenAxis);
    vec2 stepDir=screenAxis/axisLen;
    float pixels=radius*axisLen*invFp;
    float nd=dot(n,d);
    float normalAngle=atan(nd,nv);
    float normalBias=.5-normalAngle*invPi;
    uint blocked=0u;
    ivec2 prevStride=ivec2(0);
    for(int k=0;k<8;++k){
      float t=(float(k)+.55+.45*offset)*.125;
      ivec2 stride=ivec2(round(stepDir*max(1.,pixels*t*t)));
      if(stride==prevStride)continue;
      prevStride=stride;
      vec2 stepXY=vec2(stride)*projScale;
      for(int side=0;side<2;++side){
        ivec2 q=p+(side==0?-stride:stride);
        if(!inside(q,screenSize))continue;
        ivec2 lq=q-wgBase;
        float z=(uint(lq.x)<16u && uint(lq.y)<16u)?tileZ[(lq.y<<4)|lq.x]:depthLin(q);
        if(z<=0.)continue;
        vec2 qxy=side==0?(xy-stepXY):(xy+stepXY);
        vec3 delta=vec3(qxy,1.)*z-pos;
        float dist2=dot(delta,delta);
        if(dist2>=r2 || dist2<=1e-10) continue;
        float lateral=dot(delta,d);
        if(abs(lateral)<1e-5) continue;
        float dist=sqrt(dist2);
        float front=dot(delta,v);
        float thickness=max(.035,min(.24,.065*dist+2.*footprint(z)));
        float nearNorm=fastAtan2InvPi(lateral,front);
        float farNorm=fastAtan2InvPi(lateral,front-thickness);
        float lo=min(nearNorm,farNorm),hi=max(nearNorm,farNorm);
        hi=mix(hi,lo,smoothstep(.45*radius,radius,dist));
        blocked|=sectorMask(normalBias+lo,normalBias+hi);
      }
    }
    if(blocked==0u){
      visibility+=1.;
      bent+=n;
    } else {
      float mass=0.,openMass=0.;
      vec3 removed=vec3(0);
      float a0=normalAngle-0.4375*pi;
      float ca=cos(a0),sa=sin(a0);
      for(int j=0;j<8;++j){
        float w=abs(sa)*cosQuad[j];
        uint nibble=(blocked>>uint(4*j))&15u;
        mass+=w;
        if(nibble==0u){
          openMass+=w;
        } else {
          float closed=.25*float(bitCount(nibble));
          openMass+=w*(1.-closed);
          removed+=w*closed*(v*ca+d*sa);
        }
        float nca=ca*stepCos-sa*stepSin;
        sa=sa*stepCos+ca*stepSin;
        ca=nca;
      }
      float invMass=1./max(mass,1e-5);
      visibility+=openMass*invMass;
      bent+=n-removed*invMass;
    }
  }
  visibility=clamp(.25*visibility,0.,1.);
  bent=length(bent)>.001?normalize(bent):n;
  imageStore(result,p,vec4(bent,visibility));
}
)GLSL";

inline const std::string contactPass = std::string(depthGeometry) + R"GLSL(
layout(r16f,binding=0) uniform writeonly image2D result;
layout(binding=7) uniform sampler2D heroDepth;
uniform int hasHeroDepth;
uniform vec3 sunView;
shared uint tileActive;
void main(){
  ivec2 p=ivec2(gl_GlobalInvocationID.xy),s=size();
  bool inBounds=inside(p,s);
  if(gl_LocalInvocationIndex==0u) tileActive=0u;
  barrier();
  vec4 g=inBounds?surface(p):vec4(0);
  bool activePx=g.w>0. && dot(g.xyz,sunView)>.015;
  if(activePx) atomicOr(tileActive,1u);
  barrier();
  if(!inBounds)return;
  if(tileActive==0u || !activePx){
    imageStore(result,p,vec4(0.));
    return;
  }
  float strength=1.;
  if(hasHeroDepth!=0 && g.w<3.){
    float depth=texelFetch(heroDepth,p,0).r;
    if(depth>0. && depth>=texelFetch(depthMap,p,0).r)
      strength=smoothstep(1.5,3.,g.w);
  }
  float shadow=0.;
  if(strength>0.){
    vec3 pos=position(p,g.w);
    float bias=max(.003,footprint(g.w)*.45);
    vec3 plane=exactMaterial?planeNormal(p,pos):g.xyz;
    vec3 origin=pos+plane*bias;
    float reach=mix(.38,1.25,smoothstep(2.,25.,g.w));
    float offset=noise(p);
    float invN=1./24.;
    vec3 rayStep=sunView*(reach*invN);
    vec3 ray=origin+sunView*(reach*(.5+.5*offset)*invN);
    vec2 rayScaled=ray.xy*screenScale;
    vec2 stepScaled=rayStep.xy*screenScale;
    vec2 fSize=vec2(s);
    for(int i=0;i<24;++i){
      float t=(float(i)+.5+.5*offset)*invN;
      float fadeT=1.-smoothstep(.60,1.,t);
      if(shadow>=fadeT || ray.z<=0.)break;
      vec2 at=fma(rayScaled,vec2(1./ray.z),screenBias);
      if(any(lessThan(at,vec2(0))) || any(greaterThanEqual(at,fSize)))break;
      ivec2 q=ivec2(at);
      float blockerZ=depthLin(q);
      if(blockerZ>0. && !all(equal(q,p))){
        vec3 hit=position(q,blockerZ);
        float gap=ray.z-hit.z,thickness=.025+.09*t+min(.06,footprint(hit.z));
        float above=dot(hit-pos,plane);
        float cover=smoothstep(bias,2.*bias,above)*smoothstep(.0,bias,gap)*
                    (1.-smoothstep(.45*thickness,thickness,gap));
        if(cover<.99 && above>bias){
          vec4 blocker=surface(q);
          vec3 hitNormal=exactMaterial?planeNormal(q,hit):blocker.xyz;
          float incidence=dot(sunView,hitNormal);
          if(abs(incidence)>.025){
            float distance=dot(hit-origin,hitNormal)/incidence;
            if(distance>bias && abs(distance-reach*t)<reach*invN){
              vec3 crossing=origin+sunView*distance;
              ivec2 pixel=ivec2(floor(project(crossing)));
              if(crossing.z>0. && inside(pixel,s)){
                vec4 check=surface(pixel);
                float planeError=abs(dot(position(pixel,check.w)-crossing,hitNormal));
                if(check.w>0. && dot(check.xyz,blocker.xyz)>.9 && planeError<2.*bias)
                  cover=max(cover,smoothstep(bias,2.*bias,dot(crossing-pos,plane)));
              }
            }
          }
        }
        vec2 edgePx=min(at,fSize-at)/max(vec2(1.),.035*fSize);
        float screenFade=smoothstep(0.,1.,min(edgePx.x,edgePx.y));
        shadow=max(shadow,cover*screenFade*fadeT);
      }
      ray+=rayStep;
      rayScaled+=stepScaled;
    }
  }
  imageStore(result,p,vec4(shadow*strength));
}
)GLSL";

// Later bounces come from the last frame. This pass carries its composited
// radiance onto the current half-resolution lattice and keeps the part the
// current scene lacks, so each frame gathers one more bounce without tracing
// another ray. rgb is that residual, a the history support in [0, 1].
inline constexpr float multiBounceGain = .9f;
inline constexpr char reprojectBeautyPass[] = R"GLSL(
layout(binding=6) uniform sampler2D historyGeometry;
layout(binding=11) uniform sampler2D prevLitScene;
layout(rgba16f,binding=0) uniform writeonly image2D result;
uniform mat3 toPastView;
uniform vec3 eyeDelta;
uniform vec2 pastScreenScale,pastScreenBias;
uniform float feedbackGain;
shared uint tileActive;
vec3 finiteRadiance(vec3 c){
  return any(isnan(c)) || any(isinf(c)) ? vec3(0) : clamp(c,0.,64.);
}
// History pixel (xy) and past depth (z) of the surface under a current
// pixel. Zero depth marks sky or a point behind the past camera.
vec3 pastSite(ivec2 q){
  float z=inside(q,screenSize)?depthLin(q):0.;
  if(z<=0.) return vec3(0);
  vec3 prior=toPastView*position(q,z)+eyeDelta;
  if(prior.z<=0.) return vec3(0);
  return vec3(fma(prior.xy/prior.z,pastScreenScale,pastScreenBias),prior.z);
}
// One pixel step along a screen axis, in history pixels and past depth,
// taken on the flatter side so it never straddles a silhouette. w holds the
// second difference of depth, or -1 where the surface has no clean step.
vec4 flatStep(ivec2 site,ivec2 axis,vec3 centre,float steepest){
  vec3 lo=pastSite(site-axis),hi=pastSite(site+axis);
  vec3 back=centre-lo,ahead=hi-centre;
  bool hasLo=lo.z>0. && abs(back.z)<steepest;
  bool hasHi=hi.z>0. && abs(ahead.z)<steepest;
  if(!hasLo && !hasHi) return vec4(vec2(axis),0.,-1.);
  if(!hasLo) return vec4(ahead,-1.);
  if(!hasHi) return vec4(back,-1.);
  return vec4(abs(back.z)<abs(ahead.z)?back:ahead,abs(ahead.z-back.z));
}
void main(){
  ivec2 p=ivec2(gl_GlobalInvocationID.xy),s=imageSize(result);
  bool inBounds=inside(p,s);
  if(gl_LocalInvocationIndex==0u) tileActive=0u;
  barrier();
  ivec2 site=halfSite(p);
  float gz=inBounds?depthLin(site):0.;
  if(gz>0.) atomicOr(tileActive,1u);
  barrier();
  if(!inBounds)return;
  vec3 centre=tileActive!=0u && gz>0.?pastSite(site):vec3(0);
  if(centre.z<=0. || any(lessThan(centre.xy,vec2(0))) ||
     any(greaterThanEqual(centre.xy,vec2(screenSize)))){
    imageStore(result,p,vec4(0));
    return;
  }
  float fp=footprint(centre.z);
  vec4 dx=flatStep(site,ivec2(1,0),centre,16.*fp);
  vec4 dy=flatStep(site,ivec2(0,1),centre,16.*fp);
  // Depth gradient per history pixel. The two steps span the history
  // lattice even when the camera rolled or zoomed between the frames.
  float det=dx.x*dy.y-dx.y*dy.x;
  vec2 slope=abs(det)>1e-4?vec2(dx.z*dy.y-dy.z*dx.y,dy.z*dx.x-dx.z*dy.x)/det:vec2(0);
  // On a plane the slope predicts every tap, so the tolerance stays tight.
  // Curvature widens it, up to three footprints at a crease or silhouette.
  float tight=max(.004,.75*fp),wide=max(.004,3.*fp);
  float tolerance=dx.w<0. || dy.w<0.?wide:min(tight+dx.w+dy.w,wide);
  vec2 pix=centre.xy-.5,f=fract(pix);
  ivec2 base=ivec2(floor(pix));
  vec3 old=vec3(0);
  float support=0.;
  for(int y=0;y<=1;++y)for(int x=0;x<=1;++x){
    ivec2 q=base+ivec2(x,y);
    if(!inside(q,screenSize))continue;
    float tapZ=texelFetch(historyGeometry,q,0).w;
    float expected=centre.z+dot(slope,vec2(x,y)-f);
    if(tapZ<=0. || abs(tapZ-expected)>tolerance)continue;
    float w=(x==0?1.-f.x:f.x)*(y==0?1.-f.y:f.y);
    old+=w*finiteRadiance(texelFetch(prevLitScene,q,0).rgb);support+=w;
  }
  if(support<=.05){
    imageStore(result,p,vec4(0));
    return;
  }
  // The gain below one and the cap against the current scene bound the
  // feedback, so the bounce series converges and a firefly cannot grow.
  vec3 now=finiteRadiance(texelFetch(scene,site,0).rgb);
  vec3 residual=clamp(old/support-now,-now,1.2*now+.35);
  support=min(support,1.);
  imageStore(result,p,vec4(residual*(support*feedbackGain),support));
}
)GLSL";

inline const std::string bouncePass = canopy::sampleGLSL + R"GLSL(
uniform mat3 toWorld;
uniform int feedbackOn;
const float bleedWeight=1./.52;
layout(binding=11) uniform sampler2D bounceFeedback;
layout(rgba16f,binding=0) uniform writeonly image2D result;
shared uint tileActive;
void main(){
  ivec2 p=ivec2(gl_GlobalInvocationID.xy), resSize=imageSize(result);
  bool inBounds=inside(p,resSize);
  if(gl_LocalInvocationIndex==0u) tileActive=0u;
  barrier();
  ivec2 site=halfSite(p);
  float gz=inBounds?depthLin(site):0.;
  if(gz>0.) atomicOr(tileActive,1u);
  barrier();
  if(!inBounds)return;
  if(tileActive==0u || gz<=0.){
    imageStore(result,p,vec4(0.,0.,0.,1.));
    return;
  }
  vec3 n=surface(site).xyz;
  vec3 pos=position(site,gz);
  vec3 x=normalize(cross(abs(n.y)<.9?vec3(0,1,0):vec3(1,0,0),n)),y=cross(n,x);
  vec3 worldPos=toWorld*pos;
  float rotation=noise(site),offset=noise(site+ivec2(17,41));
  float bias=max(.012,footprint(pos.z)*.65);
  vec3 origin=pos+n*bias;
  vec2 oScaled=origin.xy*screenScale;
  vec2 fSize=vec2(screenSize);
  vec3 incoming=vec3(0);
  // Steps start one pixel footprint long, at least 32 mm, and each is a third
  // longer than the last. Eighteen of them span 16 m beside the eye and
  // farther out where a pixel covers more ground.
  float stride0=max(.032,footprint(pos.z)),span=stride0*(1./.032);
  bool haveForest=false;
  ForestBounceCache fCache=ForestBounceCache(vec3(0),vec3(0),vec3(0),vec3(0),0);
  for(int i=0;i<6;++i){
    float r=sqrt((float(i)+offset)*(1./6.));
    float phi=2.*pi*fract(rotation+.618033989*float(i));
    vec3 dir=n*sqrt(1.-r*r)+r*(x*cos(phi)+y*sin(phi));
    vec2 dScaled=dir.xy*screenScale;
    float stride=stride0,t=stride*(.5+fract(offset+.37*float(i))),previous=0.;
    ivec2 lastQ=site;
    float lastZ=gz;
    for(int j=0;j<18;++j){
      if(previous>=16.*span)break;
      float rayZ=origin.z+dir.z*t;
      if(rayZ<=0.)break;
      vec2 at=fma(oScaled+dScaled*t,vec2(1./rayZ),screenBias);
      if(any(lessThan(at,vec2(0))) || any(greaterThanEqual(at,fSize)))break;
      ivec2 q=ivec2(at);
      float donorZ;
      if(all(equal(q,lastQ))){
        donorZ=lastZ;
      } else {
        donorZ=depthLin(q);
        lastQ=q; lastZ=donorZ;
      }
      if(donorZ>0. && rayZ>donorZ && !all(equal(q,site))){
        float lo=previous,hi=t;
        for(int k=0;k<3;++k){
          float m=.5*(lo+hi);
          float midZ=origin.z+dir.z*m;
          vec2 midAt=fma(oScaled+dScaled*m,vec2(1./midZ),screenBias);
          ivec2 nearQ=clamp(ivec2(midAt),ivec2(0),screenSize-1);
          float nearZVal=depthLin(nearQ);
          if(nearZVal>0. && midZ>nearZVal){hi=m;q=nearQ;donorZ=nearZVal;}
          else lo=m;
        }
        vec3 hit=position(q,donorZ);
        float tolerance=.065+.06*hi+min(.10,footprint(donorZ));
        float confidence=1.-smoothstep(tolerance*.35,tolerance,length(hit-origin-dir*hi));
        if(dot(hit-pos,n)>bias && confidence>0.){
          vec3 donorN=surface(q).xyz;
          float facing=smoothstep(.0,.45,dot(donorN,-dir));
          if(facing>0.){
            vec3 radiance=max(texelFetch(scene,q,0).rgb,0.);
            if(feedbackOn!=0){
              // The residual belongs to the donor only where its
              // half-resolution site lies on the donor's surface.
              ivec2 cell=q>>1;
              if(abs(depthLin(halfSite(cell))-donorZ)<tolerance)
                radiance=max(radiance+texelFetch(bounceFeedback,cell,0).rgb,0.);
            }
            if(exactMaterial){
              vec4 donorMaterial=texelFetch(diffuseMap,q,0);
              if(hasOpaqueMaterial(donorMaterial.a)) radiance=min(radiance,4.*donorMaterial.rgb);
            }
            float peak=max(radiance.r,max(radiance.g,radiance.b));
            if(!haveForest){ fCache=forestBouncePrepare(worldPos); haveForest=true; }
            vec3 fallback=forestBounceEval(fCache,toWorld*dir);
            vec2 edgePx=min(at,fSize-at)/max(vec2(1.),.06*fSize);
            float screenFade=smoothstep(0.,1.,min(edgePx.x,edgePx.y));
            // A donor darker than the forest's estimate corrects it, and the
            // composite keeps that correction gentle. Light a donor adds
            // beyond the estimate is new, so it keeps its full diffuse weight.
            vec3 excess=radiance/max(1.,peak/1.5)-fallback;
            if(dot(excess,vec3(.2126,.7152,.0722))>0.) excess*=bleedWeight;
            incoming+=excess*confidence*facing*screenFade*
                      (1.-smoothstep(8.*span,16.*span,hi));
          }
          break;
        }
      }
      previous=t;
      stride*=1.33;
      t+=stride;
    }
  }
  imageStore(result,p,vec4(incoming*(1./6.),1.));
}
)GLSL";

inline constexpr char denoisePass[] = R"GLSL(
layout(binding=4) uniform sampler2D currentGI;
layout(binding=5) uniform sampler2D historyGI;
layout(binding=6) uniform sampler2D historyGeometry;
layout(rgba16f,binding=0) uniform writeonly image2D result;
uniform int stride,reuse;
uniform mat3 toPastView;
uniform vec3 eyeDelta;
uniform vec2 pastScreenScale,pastScreenBias;
shared uint tileActive;
void main(){
  ivec2 p=ivec2(gl_GlobalInvocationID.xy),s=imageSize(result);
  bool inBounds=inside(p,s);
  if(gl_LocalInvocationIndex==0u) tileActive=0u;
  barrier();
  ivec2 site=halfSite(p);
  vec4 g=inBounds?surface(site):vec4(0);
  if(g.w>0.) atomicOr(tileActive,1u);
  barrier();
  if(!inBounds)return;
  if(tileActive==0u || g.w<=0.){
    imageStore(result,p,vec4(0.,0.,0.,1.));
    return;
  }
  vec3 pos=position(site,g.w);
  vec3 c0=texelFetch(currentGI,p,0).rgb;
  vec3 sum=4.*c0, low=c0, high=c0;
  float scale=max(.012,footprint(pos.z));
  float invPlane=1./(.012+.75*scale), invLen=1./(12.*scale);
  float weight=4.,age=1.;
  for(int y=-1;y<=1;++y)for(int x=-1;x<=1;++x){
    if(x==0 && y==0) continue;
    ivec2 q=p+ivec2(x,y)*stride;
    if(!inside(q,s))continue;
    ivec2 neighbour=halfSite(q);
    float w=float((2-abs(x))*(2-abs(y)))*edgeWeightFast(pos,g.xyz,neighbour,surface(neighbour),invPlane,invLen);
    vec3 c=texelFetch(currentGI,q,0).rgb;
    sum+=c*w;weight+=w;
    if(w>.04){low=min(low,c);high=max(high,c);}
  }
  sum/=max(weight,.001);
  if(reuse!=0){
    vec3 prior=toPastView*pos+eyeDelta;
    if(prior.z>0.){
      vec2 at=fma(prior.xy/prior.z,pastScreenScale,pastScreenBias);
      vec2 cell=(at-1.5)*.5;
      ivec2 base=ivec2(floor(cell));
      vec2 f=fract(cell);
      vec3 old=vec3(0),priorNormal=toPastView*g.xyz;
      float mass=0.,count=0.;
      float tol=.018+2.*footprint(prior.z);
      for(int y=0;y<=1;++y)for(int x=0;x<=1;++x){
        ivec2 q=base+ivec2(x,y);
        if(!inside(q,s))continue;
        vec4 h=texelFetch(historyGeometry,halfSite(q),0);
        if(h.w<=0. || abs(h.w-prior.z)>tol || dot(h.xyz,priorNormal)<.85)continue;
        float w=(x==0?1.-f.x:f.x)*(y==0?1.-f.y:f.y);
        vec4 sampleGI=texelFetch(historyGI,q,0);
        old+=w*sampleGI.rgb;count+=w*sampleGI.a;mass+=w;
      }
      if(mass>.05){
        vec3 margin=.002+.25*(high-low);
        age=1.+min(11.,count/mass)*mass;
        sum=mix(clamp(old/mass,low-margin,high+margin),sum,1./age);
      }
    }
  }
  imageStore(result,p,vec4(sum,age));
}
)GLSL";

// The composite reads the sky probe through fixed units so it can never
// alias a sampler of another type on unit 0.
inline std::string boundSkyProbe() {
  std::string source = skyProbeGLSL;
  for (auto [from, to] :
       {std::pair<const char *, const char *>{
            "uniform sampler2D iblBRDF;",
            "layout(binding=13) uniform sampler2D iblBRDF;"},
        {"uniform sampler3D iblSky;",
         "layout(binding=14) uniform sampler3D iblSky;"}}) {
    auto at = source.find(from);
    if (at == std::string::npos)
      throw std::runtime_error("Sky probe declaration moved");
    source.replace(at, std::string(from).size(), to);
  }
  return source;
}

inline const std::string compositePass = std::string(R"GLSL(
layout(binding=4) uniform sampler2D horizons;
layout(binding=5) uniform sampler2D contacts;
layout(binding=6) uniform sampler2D bounce;
layout(rgba16f,binding=0) uniform image2D sceneOut;
uniform int aoOn,contactOn,bounceOn,ambientOnly;
uniform float altitudeWeight,daylight,eyeAltitude;
uniform vec3 sunView,radialView;
shared uint tileActive;
)GLSL") + ssrFormulas + boundSkyProbe() + ssrCompositeGLSL + R"GLSL(
vec3 multiBounce(float v,vec3 albedo){
  vec3 a=2.0404*albedo-.3324,b=-4.7951*albedo+.6417,c=2.7552*albedo+.6903;
  return clamp(max(vec3(v),((v*a+b)*v+c)*v),0.,1.);
}
// Diffuse sky light a surface receives, without the moons' direct beams.
vec3 ambientIrradiance(vec3 n){
  vec3 e=skyProbe(n,radialView,sunView,8.);
  if(nightWeight>0.) e+=nightWeight*nightAmbient*(.36+.64*max(0.,dot(n,radialView)));
  return e;
}
void main(){
  ivec2 p=ivec2(gl_GlobalInvocationID.xy),sz=size();
  bool inBounds=inside(p,sz);
  if(gl_LocalInvocationIndex==0u) tileActive=0u;
  barrier();
  vec4 g=inBounds?surface(p):vec4(0);
  if(g.w>0.) atomicOr(tileActive,1u);
  barrier();
  if(tileActive==0u || !inBounds || g.w<=0.)return;
  vec3 pos=position(p,g.w);
  float fade=altitudeWeight*(1.-smoothstep(65.,245.,length(pos)));
  vec4 material=exactMaterial?texelFetch(diffuseMap,p,0):vec4(0);
  bool glossy=ssrOn!=0 && hasOpaqueMaterial(material.a) && material.a<ssrMaxRoughness();
  if(fade<=0. && !glossy)return;
  vec4 source=imageLoad(sceneOut,p);
  vec3 c=max(source.rgb,0.);
  float peak=max(c.r,max(c.g,c.b));
  vec3 reflectance=hasOpaqueMaterial(material.a)?material.rgb:clamp((c+.015)/(.19+peak),.05,.82);
  float diffuse=1./(1.+1.4*peak*peak);
  float sun=daylight*smoothstep(.0,.75,dot(g.xyz,sunView));
  float scale=max(.012,footprint(pos.z));
  float invPlane=1./(.012+.75*scale), invLen=1./(12.*scale);
  float visibility=1.;
  vec3 attenuation=vec3(1),skyOcclusion=vec3(1);
  float sunReach=1.;
  if(aoOn!=0){
    vec4 filtered=4.*texelFetch(horizons,p,0);
    float total=4.;
    for(int y=-1;y<=1;++y)for(int x=-1;x<=1;++x){
      if(x==0 && y==0) continue;
      ivec2 q=clamp(p+ivec2(x,y),ivec2(0),sz-1);
      float w=float((2-abs(x))*(2-abs(y)))*edgeWeightFast(pos,g.xyz,q,surface(q),invPlane,invLen);
      filtered+=w*texelFetch(horizons,q,0);total+=w;
    }
    visibility=filtered.a/max(.001,total);
    vec3 bent=filtered.xyz/max(length(filtered.xyz),1e-5);
    if(ambientOnly!=0){
      // A pocket tighter than the ground around it also hides the sun once
      // the sun leaves the pocket's cone. Broad occlusion, which the ring
      // three to five pixels out shares, leaves sunlight to the shadow maps.
      // The cone is two-sided, so a backlit leaf keeps its transmitted sun.
      const vec2 ring[4]=vec2[](vec2(.92,.38),vec2(-.38,.92),vec2(-.92,-.38),vec2(.38,-.92));
      float reach=clamp(.06/scale,3.,5.),around=0.;
      for(int k=0;k<4;++k){
        ivec2 q=clamp(p+ivec2(round(reach*ring[k])),ivec2(0),sz-1);
        around+=texelFetch(horizons,q,0).a;
      }
      float opening=clamp(visibility/max(.05,.23*around),0.,1.);
      float cone=clamp(abs(dot(bent,sunView))+2.*opening*opening-1.,0.,1.);
      sunReach=mix(1.,cone,.45*daylight);
    }
    float skyOpening=dot(bent-g.xyz,radialView);
    visibility=clamp(visibility+.12*skyOpening*(1.-visibility),0.,1.);
    float depth=-eyeAltitude-dot(pos,radialView);
    float pocket=smoothstep(7.,25.,depth)*(1.-smoothstep(105.,145.,depth))
                *(1.-smoothstep(.05,.63,dot(g.xyz,radialView)));
    visibility*=1.-.51*pocket*(1.-visibility);
    skyOcclusion=multiBounce(visibility,reflectance);
    attenuation=mix(vec3(1),skyOcclusion,.90-.55*sun);
  }
  // Exchange sky for traced radiance before occlusion and bounce, so both
  // act on the reflection exactly as they did on the sky it replaces.
  if(glossy) c=ssrExchange(c,p,pos,g.xyz,material.a,visibility,radialView,invPlane,invLen);
  if(fade<=0.){
    imageStore(sceneOut,p,vec4(c,source.a));
    return;
  }
  float contact=contactOn!=0?texelFetch(contacts,p,0).r:0.;
  vec3 indirect=vec3(0);
  if(bounceOn!=0){
    vec2 cell=(vec2(p)-1.)*.5,f=fract(cell);
    ivec2 base=ivec2(floor(cell)),s=textureSize(bounce,0);
    float total=0.;
    for(int y=0;y<=1;++y)for(int x=0;x<=1;++x){
      ivec2 q=clamp(base+ivec2(x,y),ivec2(0),s-1),site=halfSite(q);
      float w=(x==0?1.-f.x:f.x)*(y==0?1.-f.y:f.y)*edgeWeightFast(pos,g.xyz,site,surface(site),invPlane,invLen);
      indirect+=w*texelFetch(bounce,q,0).rgb;total+=w;
    }
    indirect*=.52*reflectance/max(.08,total);
  }
  if(ambientOnly!=0){
    // Horizon occlusion hides sky, so it dims the sky's share of the pixel
    // alone. The rest is sunlight, which only the contact shadow and a tight
    // pocket may take. The split is one scalar, so no term shifts the hue.
    const vec3 luma=vec3(.2126,.7152,.0722);
    float seen=max(dot(c,luma),1e-5);
    float skyShare=clamp(dot(reflectance*ambientIrradiance(g.xyz),luma)/seen,0.,1.);
    // A diffuse surface returns at most four albedos of sunlight. Anything
    // above that is emission or a highlight, which no shadow removes.
    float sunlit=min((1.-skyShare)*seen,4.*dot(reflectance,luma))/seen;
    float sunKept=sunReach*(1.-.85*sun*contact);
    vec3 kept=vec3(1.-skyShare-sunlit*(1.-sunKept))+skyShare*skyOcclusion;
    imageStore(sceneOut,p,vec4(mix(c,max(vec3(0),c*kept+indirect),fade),source.a));
    return;
  }
  attenuation-=vec3(.55*sun*contact);
  vec3 lit=max(vec3(0),c*clamp(attenuation,0.,1.)+indirect);
  imageStore(sceneOut,p,vec4(mix(c,lit,fade*diffuse),source.a));
}
)GLSL";

// The sky probe tables and night terms the surface shaders read, so the
// composite can rebuild the mirror term it exchanges for traced radiance.
struct SpecularProbe {
  GLuint brdf = 0, sky = 0;
  V3 flash{}, moonDirection{}, moonLight{}, moon2Direction{}, moon2Light{},
      nightAmbient{};
  float sunOcclusion = 0, nightWeight = 0;
};

// Use the viewer's existing GL program owner. Keeping it a template also
// lets this header be included independently of the viewer's translation unit.
template <typename GpuProgram> class Lighting {
  static std::string shader(const std::string &body) {
    return std::string(common) + gbuffer::octGLSL + body;
  }
  GpuProgram prepare{shader(geometryPass).c_str()},
      horizon{shader(horizonPass).c_str()},
      contact{shader(contactPass).c_str()},
      reproject{shader(reprojectBeautyPass).c_str()},
      gather{shader(bouncePass).c_str()},
      filter{shader(denoisePass).c_str()},
      composite{shader(compositePass).c_str()},
      ssrDepthReduce{shader(ssrDepthPass).c_str()},
      ssrTrace{shader(ssrFormulas + ssrTracePass).c_str()},
      ssrBlur{shader(ssrBlurPass).c_str()};
  enum Slot {
    geometry0,
    geometry1,
    linearDepth,
    ao,
    shadows,
    litHistory,
    rawGI,
    filteredGI,
    gi0,
    gi1,
    feedback,
    count
  };
  std::array<GLuint, count> textures{};
  static constexpr int clockCount = 7;
  GLuint courses = 0, clocks[clockCount]{}, ssrDepth = 0, ssrChain = 0;
  int ssrBaseW = 0, ssrBaseH = 0;
  int width = 0, height = 0, current = 0;
  bool giValid = false, litValid = false, feedbackLive = false;
  float oldJitterX = 0, oldJitterY = 0;
  const bool exact = std::getenv("OUTCROP_GI_FORWARD_REFERENCE") == nullptr;
  const bool ssrAllowed = std::getenv("OUTCROP_NO_SSR") == nullptr;
  // A/B switches: single-bounce gather, and the older composite that let
  // horizon occlusion dim sunlight.
  const bool multiBounceAllowed =
      std::getenv("OUTCROP_NO_MULTIBOUNCE_SSGI") == nullptr;
  const bool ambientOnlyAllowed =
      std::getenv("OUTCROP_NO_AMBIENT_ONLY_AO") == nullptr;
  bool profiling = std::getenv("OUTCROP_SCREEN_LIGHT_STATS") != nullptr;

  // Sample the same metre-scale cross sections used to mesh the surveyed
  // water. Each row holds the main course or one tributary.
  void makeCourses() {
    constexpr int side = watershed::cells + 1;
    std::vector<std::array<float, 4>> profile(4 * side);
    for (int i = 0; i < side; ++i) {
      float at = float(i * watershed::spacing - watershed::extent);
      float x = watershed::riverX(at);
      float w =
          std::max(watershed::bankWidth(at, -1), watershed::bankWidth(at, 1));
      profile[i] = {x, watershed::level(at),
                    at < -23200 || at >= 15384 ? 0.f : 1.12f * w + 72, x};
      for (int j = 0; j < 3; ++j) {
        const auto &s = watershed::streams[j];
        float d = (at - watershed::riverX(s.join)) * s.side;
        if (d < 0 || d > s.length + 480)
          continue;
        float z = watershed::creekZ(s, d);
        profile[(j + 1) * side + i] = {
            z, watershed::creekLevel(s, d), 1.5f * watershed::creekWidth(s, d),
            s.side > 0 ? z + watershed::braidOffset(d) : z};
      }
    }
    glCreateTextures(GL_TEXTURE_2D, 1, &courses);
    glTextureStorage2D(courses, 1, GL_RGBA32F, side, 4);
    glTextureSubImage2D(courses, 0, 0, 0, side, 4, GL_RGBA, GL_FLOAT,
                        profile.data());
    glTextureParameteri(courses, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTextureParameteri(courses, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTextureParameteri(courses, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  }
  void resize(int w, int h) {
    if (w == width && h == height)
      return;
    width = w;
    height = h;
    giValid = litValid = false;
    glDeleteTextures(count, textures.data());
    glCreateTextures(GL_TEXTURE_2D, count, textures.data());
    // Pad the depth pyramid base so each of its levels halves exactly.
    constexpr int top = 1 << (ssrDepthLevels - 1);
    ssrBaseW = ((w + 1) / 2 + top - 1) / top * top;
    ssrBaseH = ((h + 1) / 2 + top - 1) / top * top;
    glDeleteTextures(1, &ssrDepth);
    glDeleteTextures(1, &ssrChain);
    glCreateTextures(GL_TEXTURE_2D, 1, &ssrDepth);
    glTextureStorage2D(ssrDepth, ssrDepthLevels, GL_R32F, ssrBaseW, ssrBaseH);
    glTextureParameteri(ssrDepth, GL_TEXTURE_MIN_FILTER,
                        GL_NEAREST_MIPMAP_NEAREST);
    glTextureParameteri(ssrDepth, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glCreateTextures(GL_TEXTURE_2D, 1, &ssrChain);
    glTextureStorage2D(ssrChain, ssrRadianceLevels, GL_RGBA16F, (w + 1) / 2,
                       (h + 1) / 2);
    glTextureParameteri(ssrChain, GL_TEXTURE_MIN_FILTER,
                        GL_LINEAR_MIPMAP_LINEAR);
    glTextureParameteri(ssrChain, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTextureParameteri(ssrChain, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(ssrChain, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    for (int i = 0; i < count; ++i) {
      GLenum format = i <= geometry1     ? GL_RGBA32F
                      : i == linearDepth ? GL_R32F
                      : i == shadows     ? GL_R16F
                                         : GL_RGBA16F;
      glTextureStorage2D(textures[i], 1, format, i < rawGI ? w : (w + 1) / 2,
                         i < rawGI ? h : (h + 1) / 2);
      glTextureParameteri(textures[i], GL_TEXTURE_MIN_FILTER, GL_NEAREST);
      glTextureParameteri(textures[i], GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    }
  }
  static void dispatch(GLuint dest, GLenum format, int w, int h,
                       GLenum access = GL_WRITE_ONLY) {
    glBindImageTexture(0, dest, 0, GL_FALSE, 0, access, format);
    glDispatchCompute((w + 7) / 8, (h + 7) / 8, 1);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                    GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
  }
  void mark(int i) {
    if (profiling)
      glQueryCounter(clocks[i], GL_TIMESTAMP);
  }

public:
  Lighting() {
    if (profiling)
      glGenQueries(clockCount, clocks);
  }
  // Half-resolution premultiplied reflections, mips 0..4 (tests, debug).
  GLuint reflections() const { return ssrChain; }
  // Half-resolution multi-bounce residual with its history support in
  // alpha, and whether the last frame gathered through it (tests, debug).
  GLuint bounceFeedback() const { return textures[feedback]; }
  bool bounceFeedbackLive() const { return feedbackLive; }
  ~Lighting() {
    glDeleteTextures(count, textures.data());
    glDeleteTextures(1, &courses);
    glDeleteTextures(1, &ssrDepth);
    glDeleteTextures(1, &ssrChain);
    if (profiling)
      glDeleteQueries(clockCount, clocks);
  }
  void apply(int w, int h, GLuint depth, GLuint color, GLuint albedo, GLuint normal, GLuint noise,
             const RenderFrame &frame, float altitude, float clearance,
             const SkyProbeBindings &sky, V3 pastRight, V3 pastUp,
             V3 pastForward, Axis pastEye, float pastFov, float pastAspect,
             bool temporal, bool aoOn, bool contactOn, bool bounceOn, GLuint heroDepth = 0,
             const canopy::Bindings &forest = {}, bool ssrOn = false,
             const SpecularProbe &probe = {}) {
    ssrOn = ssrOn && ssrAllowed && exact && probe.brdf && probe.sky;
    const bool haveProbe = probe.brdf && probe.sky;
    if ((!aoOn && !contactOn && !bounceOn && !ssrOn) || clearance >= 1500.f) {
      giValid = litValid = feedbackLive = false;
      return;
    }
    resize(w, h);
    if (!courses)
      makeCourses();
    int halfW = (w + 1) / 2, halfH = (h + 1) / 2, previous = 1 - current;
    float tanY = std::tan(frame.fov * .5f);
    float tanX = tanY * frame.aspect;
    float fw = float(w), fh = float(h);
    float invW = 1.f / fw, invH = 1.f / fh;
    auto view = [&](V3 v) {
      return V3{dot(v, frame.right), dot(v, frame.up), dot(v, frame.forward)};
    };
    auto pastView = [&](V3 v) {
      return V3{dot(v, pastRight), dot(v, pastUp), dot(v, pastForward)};
    };
    V3 up = normalized(frame.eyeD).render();
    auto start = [&](GpuProgram &p) -> GpuProgram & {
      p.use();
      p.set("tangent", tanX, tanY);
      p.set("jitter", frame.jitterX, frame.jitterY);
      glUniform2i(p.loc("screenSize"), w, h);
      p.set("projScale", 2.f * tanX * invW, 2.f * tanY * invH);
      p.set("projBias", (invW - 1.f - frame.jitterX) * tanX,
            (invH - 1.f - frame.jitterY) * tanY);
      p.set("screenScale", .5f * fw / tanX, .5f * fh / tanY);
      p.set("screenBias", .5f * (1.f + frame.jitterX) * fw,
            .5f * (1.f + frame.jitterY) * fh);
      p.set("fpScale", 2.f * tanY * invH);
      p.set("exactMaterial", int(exact));
      p.set("phase", temporal ? int(frame.frameIndex % 64) : 0);
      return p;
    };
    mark(0);
    std::optional<gpu_prof::GpuProfiler::Detail> stage;
    stage.emplace("sl.geometry");
    glBindTextureUnit(8, albedo);
    glBindTextureUnit(9, normal);
    glBindTextureUnit(0, depth);
    glBindTextureUnit(2, noise);
    glBindTextureUnit(3, color);
    glBindTextureUnit(4, courses);
    auto &g = start(prepare);
    g.set("nearZ", frame.nearZ);
    g.set("minDepth250", frame.nearZ / 250.f);
    g.set("eyeAltitude", altitude);
    g.set("globeRadius", radius);
    g.set("radial", up);
    g.set("eyeWorld", frame.eyeD.render());
    g.set("worldRight", frame.right);
    g.set("worldUp", frame.up);
    g.set("worldForward", frame.forward);
    glBindImageTexture(1, textures[linearDepth], 0, GL_FALSE, 0, GL_WRITE_ONLY,
                       GL_R32F);
    dispatch(textures[geometry0 + current], GL_RGBA32F, w, h);
    glBindImageTexture(1, 0, 0, GL_FALSE, 0, GL_READ_ONLY, GL_R8);
    glBindTextureUnit(1, textures[geometry0 + current]);
    glBindTextureUnit(10, textures[linearDepth]);
    mark(1);
    stage.emplace("sl.gtao");
    if (aoOn) {
      start(horizon);
      dispatch(textures[ao], GL_RGBA16F, w, h);
    }
    float daylight = std::clamp(dot(up, frame.sun) * 10.f, 0.f, 1.f);
    float daylightScale =
        daylight * std::clamp(dot(sky.sunTransmittance,
                                  V3{.2126f, .7152f, .0722f}),
                              0.f, 1.f);
    const bool runContact = contactOn && daylightScale > 0.f;
    mark(2);
    stage.emplace("sl.contact");
    if (runContact) {
      start(contact).set("sunView", view(frame.sun));
      contact.set("nearZ", frame.nearZ);
      contact.set("hasHeroDepth", int(heroDepth != 0));
      glBindTextureUnit(7, heroDepth);
      dispatch(textures[shadows], GL_R16F, w, h);
    }
    mark(3);
    stage.emplace("sl.ssgi");
    const bool history = temporal && !frame.historyReset;
    feedbackLive = bounceOn && multiBounceAllowed && history && litValid;
    if (bounceOn) {
      // Both history passes map a current surface into the last frame.
      auto intoPast = [&](GpuProgram &p) {
        float oldTan = std::tan(.5f * pastFov);
        float oldTanX = oldTan * pastAspect;
        p.set("pastScreenScale", .5f * fw / oldTanX, .5f * fh / oldTan);
        p.set("pastScreenBias", .5f * (1.f + oldJitterX) * fw,
              .5f * (1.f + oldJitterY) * fh);
        p.set("eyeDelta", pastView((frame.eyeD - pastEye).render()));
        std::array<V3, 3> rotation{pastView(frame.right), pastView(frame.up),
                                   pastView(frame.forward)};
        glUniformMatrix3fv(p.loc("toPastView"), 1, GL_FALSE, &rotation[0].x);
      };
      glBindTextureUnit(6, textures[geometry0 + previous]);
      if (feedbackLive) {
        auto &r = start(reproject);
        intoPast(r);
        r.set("feedbackGain", multiBounceGain);
        glBindTextureUnit(11, textures[litHistory]);
        dispatch(textures[feedback], GL_RGBA16F, halfW, halfH);
      }
      start(gather);
      forest.bind(gather);
      gather.set("feedbackOn", int(feedbackLive));
      glBindTextureUnit(11, textures[feedback]);
      std::array<V3,3> basis{frame.right,frame.up,frame.forward};
      glUniformMatrix3fv(gather.loc("toWorld"),1,GL_FALSE,&basis[0].x);
      dispatch(textures[rawGI], GL_RGBA16F, halfW, halfH);
      auto &f = start(filter);
      intoPast(f);
      glBindTextureUnit(5, textures[gi0 + previous]);
      for (int step = 1; step <= 2; ++step) {
        f.set("stride", step);
        f.set("reuse", int(step == 2 && history && giValid));
        glBindTextureUnit(4, textures[step == 1 ? rawGI : filteredGI]);
        dispatch(textures[step == 1 ? int(filteredGI) : gi0 + current],
                 GL_RGBA16F, halfW, halfH);
      }
    }
    mark(4);
    stage.emplace("sl.ssr");
    if (ssrOn) {
      // Nearest-surface pyramid from the full-resolution reversed depth.
      start(ssrDepthReduce);
      glBindTextureUnit(11, ssrDepth);
      for (int level = 0; level < ssrDepthLevels; ++level) {
        ssrDepthReduce.set("sourceLevel", level - 1);
        glBindImageTexture(0, ssrDepth, level, GL_FALSE, 0, GL_WRITE_ONLY,
                           GL_R32F);
        glDispatchCompute(((ssrBaseW >> level) + 7) / 8,
                          ((ssrBaseH >> level) + 7) / 8, 1);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
      }
      auto &t = start(ssrTrace);
      t.set("nearZ", frame.nearZ);
      t.set("ssrReach", 150.f);
      t.set("ssrLevels", ssrDepthLevels);
      dispatch(ssrChain, GL_RGBA16F, halfW, halfH);
      start(ssrBlur);
      glBindTextureUnit(12, ssrChain);
      for (int level = 1; level < ssrRadianceLevels; ++level) {
        ssrBlur.set("sourceLevel", level - 1);
        glBindImageTexture(0, ssrChain, level, GL_FALSE, 0, GL_WRITE_ONLY,
                           GL_RGBA16F);
        glDispatchCompute((std::max(1, halfW >> level) + 7) / 8,
                          (std::max(1, halfH >> level) + 7) / 8, 1);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                        GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
      }
    }
    mark(5);
    stage.emplace("sl.composite");
    auto &c = start(composite);
    c.set("eyeAltitude",altitude);
    c.set("aoOn", int(aoOn));
    c.set("contactOn", int(runContact));
    c.set("bounceOn", int(bounceOn));
    c.set("sunView", view(frame.sun));
    c.set("radialView", view(up));
    float altitudeFade = std::clamp((1500.f - clearance) / 550.f, 0.f, 1.f);
    c.set("altitudeWeight",
          altitudeFade * altitudeFade * (3.f - 2.f * altitudeFade));
    c.set("daylight", daylightScale);
    c.set("ssrOn", int(ssrOn));
    c.set("ambientOnly", int(ambientOnlyAllowed && haveProbe));
    if (ssrOn)
      glBindTextureUnit(12, ssrChain);
    if (haveProbe) {
      glBindTextureUnit(13, probe.brdf);
      glBindTextureUnit(14, probe.sky);
      c.set("iblFlash", probe.flash);
      c.set("moonDirection", view(probe.moonDirection));
      c.set("moonLight", probe.moonLight);
      c.set("moon2Direction", view(probe.moon2Direction));
      c.set("moon2Light", probe.moon2Light);
      c.set("nightAmbient", probe.nightAmbient);
      c.set("sunOcclusion", probe.sunOcclusion);
      c.set("nightWeight", probe.nightWeight);
    }
    glBindTextureUnit(3, 0);
    glBindTextureUnit(4, textures[ao]);
    glBindTextureUnit(5, textures[shadows]);
    glBindTextureUnit(6, textures[gi0 + current]);
    dispatch(color, GL_RGBA16F, w, h, GL_READ_WRITE);
    glMemoryBarrier(GL_FRAMEBUFFER_BARRIER_BIT);
    glBindImageTexture(0, 0, 0, GL_FALSE, 0, GL_READ_ONLY, GL_R8);
    // The next frame's gather reads this composite for its later bounces.
    litValid = bounceOn && multiBounceAllowed && temporal;
    if (litValid) {
      glMemoryBarrier(GL_TEXTURE_UPDATE_BARRIER_BIT);
      glCopyImageSubData(color, GL_TEXTURE_2D, 0, 0, 0, 0,
                         textures[litHistory], GL_TEXTURE_2D, 0, 0, 0, 0, w, h,
                         1);
    }
    stage.reset();
    mark(6);
    if (profiling) {
      GLuint64 t[clockCount]{};
      for (int i = 0; i < clockCount; ++i)
        glGetQueryObjectui64v(clocks[i], GL_QUERY_RESULT, &t[i]);
      std::fprintf(stderr,
                   "screen light GPU ms: geometry %.3f GTAO %.3f contact %.3f "
                   "SSGI %.3f SSR %.3f composite %.3f\n",
                   (t[1] - t[0]) * 1e-6, (t[2] - t[1]) * 1e-6,
                   (t[3] - t[2]) * 1e-6, (t[4] - t[3]) * 1e-6,
                   (t[5] - t[4]) * 1e-6, (t[6] - t[5]) * 1e-6);
    }
    oldJitterX = frame.jitterX;
    oldJitterY = frame.jitterY;
    giValid = bounceOn && temporal;
    current = previous;
  }
};
} // namespace planet::screen_light
