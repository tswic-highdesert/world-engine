#pragma once
// Screen-space specular reflections for the opaque screen-lighting chain.
//
// The trace runs at half resolution against a closest-surface (maximum
// reversed-Z) depth pyramid and stores premultiplied reflected radiance in
// .rgb and hit coverage in .a. Fresnel, metal tint and the split-sum DFG are
// never applied here: the composite swaps the covered fraction of the sky
// probe's mirror term for this radiance, so the BRDF is evaluated once.
// Four Kawase downsamples of that premultiplied buffer form the roughness
// pyramid. Blurring radiance and coverage together keeps misses from
// darkening their neighbours.
#include <string>

namespace planet::screen_light {

// One definition serves the GLSL passes and the CPU checks in the tests.
#define SSR_FORMULAS(FN)                                                       \
  FN float ssrSaturate(float x) { return x < 0. ? 0. : x > 1. ? 1. : x; }     \
  FN float ssrMaxRoughness() { return .65; }                                   \
  FN float ssrTopLevel() { return 4.; }                                        \
  FN float ssrLod(float roughness) {                                           \
    float a = ssrSaturate(roughness / ssrMaxRoughness());                      \
    return ssrTopLevel() * a * a;                                              \
  }                                                                            \
  FN float ssrRoughnessFade(float roughness) {                                 \
    float t = ssrSaturate((roughness - .5) / (ssrMaxRoughness() - .5));        \
    return 1. - t * t * (3. - 2. * t);                                         \
  }
#define SSR_STRING_INNER(x) #x
#define SSR_STRING(x) SSR_STRING_INNER(x)
inline namespace ssr_math {
SSR_FORMULAS(inline)
}
inline const std::string ssrFormulas =
    std::string(SSR_STRING(SSR_FORMULAS())) + "\n";
#undef SSR_STRING
#undef SSR_STRING_INNER
#undef SSR_FORMULAS

// Radiance mips 0..4 and the depth pyramid's levels (cell of 32 half pixels).
inline constexpr int ssrRadianceLevels = 5, ssrDepthLevels = 6;

// Level 0 holds the nearest of each 2x2 block of full-resolution depth. The
// base is padded to a multiple of the top cell so every level halves exactly;
// padding reads as sky (zero) and never blocks a ray.
inline constexpr char ssrDepthPass[] = R"GLSL(
layout(r32f,binding=0) uniform writeonly image2D result;
layout(binding=11) uniform sampler2D ssrDepth;
uniform int sourceLevel;
void main(){
  ivec2 p=ivec2(gl_GlobalInvocationID.xy);
  if(any(greaterThanEqual(p,imageSize(result))))return;
  float d=0.;
  for(int y=0;y<2;++y)for(int x=0;x<2;++x){
    ivec2 q=2*p+ivec2(x,y);
    if(sourceLevel<0)
      d=max(d,inside(q,screenSize)?texelFetch(depthMap,q,0).r:0.);
    else
      d=max(d,texelFetch(ssrDepth,q,sourceLevel).r);
  }
  imageStore(result,p,vec4(d));
}
)GLSL";

inline constexpr char ssrTracePass[] = R"GLSL(
layout(rgba16f,binding=0) uniform writeonly image2D result;
layout(binding=11) uniform sampler2D ssrDepth;
uniform float nearZ,ssrReach;
uniform int ssrLevels;
shared uint tileActive;
const int ssrSteps=64;
void main(){
  ivec2 p=ivec2(gl_GlobalInvocationID.xy),rs=imageSize(result);
  bool inBounds=inside(p,rs);
  if(gl_LocalInvocationIndex==0u) tileActive=0u;
  barrier();
  ivec2 site=halfSite(p);
  vec4 g=inBounds?surface(site):vec4(0);
  float rough=1.;
  if(g.w>0. && exactMaterial){
    float a=texelFetch(diffuseMap,site,0).a;
    if(hasOpaqueMaterial(a)) rough=a;
  }
  bool traced=g.w>0. && rough<ssrMaxRoughness();
  if(traced) atomicOr(tileActive,1u);
  barrier();
  if(!inBounds)return;
  if(tileActive==0u || !traced){
    imageStore(result,p,vec4(0));
    return;
  }
  vec3 pos=position(site,g.w),n=g.xyz,v=normalize(-pos);
  vec3 r=reflect(-v,n);
  // Leave the reflector along its normal so the first cell is not itself.
  vec3 origin=pos+n*max(.008,1.5*footprint(g.w));
  float reach=ssrReach,closest=max(1.5*nearZ,.05);
  if(r.z<0.) reach=min(reach,(origin.z-closest)/-r.z);
  if(origin.z<=closest || reach<=.05){
    imageStore(result,p,vec4(0));
    return;
  }
  vec3 tip=origin+r*reach;
  // Reversed depth nearZ/z is affine in screen space, so the ray is a line.
  vec3 s0=vec3(.5*project(origin),nearZ/origin.z);
  vec3 s1=vec3(.5*project(tip),nearZ/tip.z);
  vec3 dir=s1-s0;
  vec2 extent=.5*vec2(screenSize);
  vec3 safe=vec3(abs(dir.x)<1e-7?1e-7:dir.x,abs(dir.y)<1e-7?1e-7:dir.y,
                 abs(dir.z)<1e-12?-1e-12:dir.z);
  vec3 inv=1./safe;
  // Leave the screen rectangle and the ray is lost.
  vec2 wall=mix(vec2(0),extent,greaterThanEqual(safe.xy,vec2(0)));
  vec2 exits=(wall-s0.xy)*inv.xy;
  float tEnd=min(1.,min(exits.x,exits.y));
  vec2 floorOffset=vec2(greaterThanEqual(safe.xy,vec2(0)));
  vec2 nudge=mix(vec2(-.005),vec2(.005),floorOffset);
  vec2 firstWall=floor(s0.xy)+floorOffset+nudge;
  vec2 firstT=(firstWall-s0.xy)*inv.xy;
  float t=min(firstT.x,firstT.y);
  vec3 ray=s0+t*dir;
  int level=0,steps=0;
  bool lost=false;
  // Hierarchical march: skip whole cells the ray passes in front of, refine
  // where it reaches the nearest surface of a cell.
  while(level>=0 && steps<ssrSteps){
    if(t>tEnd){lost=true;break;}
    float cellSize=exp2(float(level));
    vec2 cell=max(floor(ray.xy/cellSize),vec2(0));
    float nearest=texelFetch(ssrDepth,ivec2(cell),level).r;
    vec2 walls=(cell+floorOffset)*cellSize+nudge;
    vec3 crossing=(vec3(walls,nearest)-s0)*inv;
    crossing.z=dir.z<0.?crossing.z:1e30;
    float next=min(min(crossing.x,crossing.y),crossing.z);
    bool above=nearest<ray.z;
    bool skipped=above && next!=crossing.z;
    if(above) t=next;
    ray=s0+t*dir;
    level=skipped?min(level+1,ssrLevels-1):level-1;
    ++steps;
  }
  if(lost || level>=0 || t>tEnd || all(lessThan(abs(ray.xy-s0.xy),vec2(1.)))){
    imageStore(result,p,vec4(0));
    return;
  }
  // The hit cell's depth came from its nearest full-resolution pixel.
  ivec2 block=2*ivec2(ray.xy),q=ivec2(-1);
  float best=0.;
  for(int y=0;y<2;++y)for(int x=0;x<2;++x){
    ivec2 c=min(block+ivec2(x,y),screenSize-1);
    float d=texelFetch(depthMap,c,0).r;
    if(d>best){best=d;q=c;}
  }
  if(best<=0.){
    imageStore(result,p,vec4(0));
    return;
  }
  float surfaceZ=nearZ/best,rayZ=nearZ/max(ray.z,1e-30);
  // A ray that passes behind a thin object is not a hit on its front face.
  float thickness=.08+.035*surfaceZ;
  float confidence=1.-smoothstep(.45*thickness,thickness,abs(rayZ-surfaceZ));
  vec4 hitGeometry=surface(q);
  // Front faces only; a surface seen from behind has no radiance on screen.
  float facing=hitGeometry.w>0.?smoothstep(0.,.18,-dot(hitGeometry.xyz,r)):1.;
  vec4 hitMaterial=exactMaterial?texelFetch(diffuseMap,q,0):vec4(0);
  // Water is shaded after this pass; its pixels still hold the bed.
  if(hitMaterial.a>.5/255. && !hasOpaqueMaterial(hitMaterial.a)) confidence=0.;
  vec2 at=2.*ray.xy;
  vec2 edge=min(at,vec2(screenSize)-at)/(.08*float(screenSize.y));
  float screenFade=smoothstep(0.,1.,min(edge.x,edge.y));
  // Rays aimed back at the eye mostly leave the frame; fade them out early.
  float aimFade=smoothstep(-.65,-.2,r.z);
  float reachFade=1.-smoothstep(.7,1.,t);
  float coverage=clamp(confidence*facing*screenFade*aimFade*reachFade*
                       ssrRoughnessFade(rough),0.,1.);
  vec3 radiance=max(texelFetch(scene,q,0).rgb,vec3(0));
  float peak=max(radiance.r,max(radiance.g,radiance.b));
  // Keep sun glints from turning into single bright half-res sparkles.
  radiance/=max(1.,peak/12.);
  if(any(isnan(radiance)) || any(isinf(radiance))) coverage=0.;
  imageStore(result,p,coverage>0.?vec4(radiance*coverage,coverage):vec4(0));
}
)GLSL";

// Dual-Kawase downsample: five bilinear taps cover a 4x4 tent of the finer
// level, so each mip roughly doubles the blur radius of the one before.
inline constexpr char ssrBlurPass[] = R"GLSL(
layout(rgba16f,binding=0) uniform writeonly image2D result;
layout(binding=12) uniform sampler2D ssrChain;
uniform int sourceLevel;
void main(){
  ivec2 p=ivec2(gl_GlobalInvocationID.xy);
  if(any(greaterThanEqual(p,imageSize(result))))return;
  vec2 texel=1./vec2(textureSize(ssrChain,sourceLevel));
  vec2 uv=(2.*vec2(p)+1.)*texel;
  float l=float(sourceLevel);
  vec4 sum=4.*textureLod(ssrChain,uv,l)+
           textureLod(ssrChain,uv+vec2(-texel.x,-texel.y),l)+
           textureLod(ssrChain,uv+vec2(texel.x,-texel.y),l)+
           textureLod(ssrChain,uv+vec2(-texel.x,texel.y),l)+
           textureLod(ssrChain,uv+vec2(texel.x,texel.y),l);
  vec4 c=sum*.125;
  c.a=clamp(c.a,0.,1.);
  imageStore(result,p,c);
}
)GLSL";

// Composite helpers, placed after the composite's own uniforms (sunView).
// The sky probe's mirror term is already in the radiance
// on screen; the covered fraction of it is exchanged for traced radiance
// under the same split-sum scale and specular occlusion.
inline constexpr char ssrCompositeGLSL[] = R"GLSL(
layout(binding=12) uniform sampler2D ssrChain;
uniform int ssrOn;
vec3 ssrNightMirror(vec3 reflected,vec3 up){
  vec3 base=mix(iblFlash,reflected,smoothstep(-.16,-.08,dot(up,sunView)));
  if(nightWeight<=0.) return base;
  return mix(base,reflected,nightWeight);
}
vec4 ssrFetch(ivec2 p,vec3 pos,vec3 n,float rough,float invPlane,float invLen){
  ivec2 halfSize=textureSize(ssrChain,0);
  float lod=ssrLod(rough);
  vec2 uv=vec2(p)*.5/vec2(halfSize);
  vec4 coarse=textureLod(ssrChain,uv,max(lod,1.));
  if(lod>=1.) return coarse;
  // The mirror level is upsampled across depth edges only where the
  // half-resolution site lies on the same surface.
  vec2 cell=(vec2(p)-1.)*.5,f=fract(cell);
  ivec2 base=ivec2(floor(cell));
  vec4 sharp=vec4(0);
  float total=0.;
  for(int y=0;y<=1;++y)for(int x=0;x<=1;++x){
    ivec2 q=clamp(base+ivec2(x,y),ivec2(0),halfSize-1),site=halfSite(q);
    float w=(x==0?1.-f.x:f.x)*(y==0?1.-f.y:f.y)*
            edgeWeightFast(pos,n,site,surface(site),invPlane,invLen);
    sharp+=w*texelFetch(ssrChain,q,0);total+=w;
  }
  sharp=total>1e-3?sharp/total:textureLod(ssrChain,uv,0.);
  return mix(sharp,coarse,lod);
}
vec3 ssrExchange(vec3 c,ivec2 p,vec3 pos,vec3 n,float rough,float visibility,
                 vec3 radialView,float invPlane,float invLen){
  vec4 ssr=ssrFetch(p,pos,n,rough,invPlane,invLen);
  ssr.a=clamp(ssr.a,0.,1.)*(1.-smoothstep(200.,245.,length(pos)));
  ssr.rgb=max(ssr.rgb,vec3(0))*(1.-smoothstep(200.,245.,length(pos)));
  if(ssr.a<=1e-3) return c;
  vec3 v=normalize(-pos);
  float NoV=clamp(dot(n,v),1e-4,1.);
  vec2 dfg=textureLod(iblBRDF,vec2(NoV,rough),0.).rg;
  float mirror=.04*dfg.x+dfg.y;
  float specOcc=clamp(pow(NoV+visibility,exp2(-16.*rough-1.))-1.+visibility,0.,1.);
  vec3 sky=ssrNightMirror(skyReflection(reflect(-v,n),radialView,sunView,rough),radialView);
  // Premultiplied: sky*(1-a)+rgb replaces sky in the mirror term. Removal is
  // capped because surface shaders may already occlude the sky term harder
  // than the GTAO-based specOcc estimate here.
  vec3 delta=mirror*specOcc*(ssr.rgb-sky*ssr.a);
  return max(vec3(0),c+max(delta,-.35*c));
}
)GLSL";

} // namespace planet::screen_light
