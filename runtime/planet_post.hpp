#pragma once
// Planet frames are shaded as linear radiance and finished here. The scene
// renders into an infinite reversed-Z target; atmosphere and weather follow in
// a second HDR target. A temporal resolve, a metered exposure, bloom and the
// display transform then carry the frame to the screen.
#ifndef PLANET_POST_CPU_ONLY
#include "planet_gtao.hpp"
#include "runner_night_vision.hpp"
#endif
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace planet {

// Automatic close-focus macro depth-of-field activation weight in [0, 1].
// Strictly 0.0 for focusDistM >= 0.85 m (and guaranteed 0.0 at >= 1.0 m) so
// normal standing, walking, and flying never incur blur or macro DoF GPU cost.
inline constexpr float kMacroDofThresholdM = 0.85f;
inline constexpr float kMacroDofFullM = 0.24f;
inline constexpr int kThinLensTileSize = 8;
inline constexpr int kThinLensInnerTapCount = 21;

inline float macroDofActivation(float focusDistM) {
  if (!(focusDistM > 0.f) || focusDistM >= kMacroDofThresholdM)
    return 0.f;
  float t = std::clamp(
      (kMacroDofThresholdM - focusDistM) / (kMacroDofThresholdM - kMacroDofFullM),
      0.f, 1.f);
  return t * t * (3.f - 2.f * t);
}

#ifndef PLANET_POST_CPU_ONLY

inline float radicalInverse(uint32_t index, uint32_t base) {
  float scale = 1, value = 0;
  for (; index; index /= base) {
    scale /= base;
    value += scale * (index % base);
  }
  return value;
}

// Void-and-cluster ranks on a torus (Ulichney 1993). Thresholding the tile at
// any level leaves evenly spaced points, so the dither has no low frequencies
// for the eye to read as grain or banding.
inline std::vector<uint16_t> blueNoiseTile(int side) {
  const int count = side * side, reach = 7;
  std::vector<float> falloff((2 * reach + 1) * (2 * reach + 1));
  for (int y = -reach; y <= reach; ++y)
    for (int x = -reach; x <= reach; ++x)
      falloff[(y + reach) * (2 * reach + 1) + x + reach] =
          std::exp(-(x * x + y * y) / (2 * 1.9f * 1.9f));
  std::vector<float> energy(count);
  std::vector<uint8_t> set(count);
  auto splat = [&](int at, float sign) {
    int ax = at % side, ay = at / side;
    for (int y = -reach; y <= reach; ++y)
      for (int x = -reach; x <= reach; ++x)
        energy[((ay + y + side) % side) * side + (ax + x + side) % side] +=
            sign * falloff[(y + reach) * (2 * reach + 1) + x + reach];
  };
  auto place = [&](int at, bool value) {
    set[at] = value;
    splat(at, value ? 1.f : -1.f);
  };
  // The tightest cluster is the set cell with most energy; the largest void
  // is the clear cell with least.
  auto extreme = [&](bool among, bool highest) {
    int best = -1;
    for (int i = 0; i < count; ++i)
      if (bool(set[i]) == among &&
          (best < 0 || (highest ? energy[i] > energy[best]
                                : energy[i] < energy[best])))
        best = i;
    return best;
  };
  std::minstd_rand random(4099);
  int seeds = count / 10;
  for (int placed = 0; placed < seeds;) {
    int at = int(random() % count);
    if (!set[at]) {
      place(at, true);
      ++placed;
    }
  }
  for (;;) {
    int cluster = extreme(true, true);
    place(cluster, false);
    int gap = extreme(false, false);
    place(gap, true);
    if (gap == cluster)
      break;
  }
  std::vector<uint16_t> rank(count);
  auto stored = [&](int order) {
    return uint16_t(order * 65535ll / (count - 1));
  };
  auto start = set;
  auto startEnergy = energy;
  for (int order = seeds - 1; order >= 0; --order) {
    int cluster = extreme(true, true);
    place(cluster, false);
    rank[cluster] = stored(order);
  }
  set = start;
  energy = startEnergy;
  int order = seeds;
  for (; order < count / 2; ++order) {
    int gap = extreme(false, false);
    place(gap, true);
    rank[gap] = stored(order);
  }
  // Past half coverage the clear cells are the minority. Fill their tightest
  // clusters first.
  std::fill(energy.begin(), energy.end(), 0.f);
  for (int i = 0; i < count; ++i)
    if (!set[i])
      splat(i, 1.f);
  for (; order < count; ++order) {
    int cluster = extreme(false, true);
    set[cluster] = 1;
    splat(cluster, -1.f);
    rank[cluster] = stored(order);
  }
  return rank;
}

inline constexpr char postTriangle[] = R"GLSL(#version 460 core
out vec2 uv;
void main() {
  uv=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
  gl_Position=vec4(uv*2.-1.,0.,1.);
}
)GLSL";

inline constexpr char upscaleFragment[] = R"GLSL(#version 460 core
in vec2 uv;
out vec4 color;
layout(binding=0) uniform sampler2D source;
void main() {
  color=vec4(textureLod(source,uv,0.).rgb,1.);
}
)GLSL";

// Resolved radiance is stored as c/(1+max(c)). Bounded values resample without
// ringing around the sun, and blending them weights each sample by the
// inverse of its luminance, which keeps a single glint from flickering.
inline constexpr char postEncoding[] = R"GLSL(
vec3 squash(vec3 c){return c/(1.+max(c.r,max(c.g,c.b)));}
vec3 expand(vec3 c){return c/max(1.-max(c.r,max(c.g,c.b)),1e-4);}
float luminance(vec3 c){return dot(c,vec3(.2126,.7152,.0722));}
)GLSL";

inline const std::string temporalFragment = std::string(R"GLSL(#version 460 core
in vec2 uv;
out vec4 resolved;
layout(binding=20) uniform sampler2D waterMask;
layout(binding=21) uniform sampler2D previousWaterMask;
uniform int currentMedium,previousMedium,hasForeground;
layout(binding=3) uniform sampler2D foregroundDepth;
layout(binding=0) uniform sampler2D frameColor; // linear radiance; alpha below one marks transient cover
layout(binding=1) uniform sampler2D frameDepth; // reversed-Z, zero is open sky
layout(binding=2) uniform sampler2D history;    // squashed radiance; alpha counts accumulated samples
uniform vec2 pixel;
uniform vec3 viewForward,viewRight,viewUp;      // unjittered ray basis, scaled by the view tangents
uniform vec3 pastForward,pastRight,pastUp;      // previous unit basis
uniform vec2 pastScale;                         // previous cotangents
uniform vec3 eyeDelta;                          // eye minus previous eye in metres
uniform float nearZ,historyValid,skyRigid;
uniform vec4 sampleLimit;                       // accumulated samples at rest and in motion; pixels a frame that count as motion; resampling sharpness
uniform float tapWeight[9];
uniform vec4 shell;                             // eye in km and the outer radius of the air
)GLSL") + postEncoding + R"GLSL(
vec3 toYCoCg(vec3 c){return vec3(dot(c,vec3(.25,.5,.25)),dot(c,vec3(.5,0,-.5)),dot(c,vec3(-.25,.5,-.25)));}
vec3 toRGB(vec3 c){return vec3(c.x+c.y-c.z,c.x+c.z,c.x-c.y-c.z);}
// Catmull-Rom from five bilinear taps. The four corner taps carry little
// weight and are folded into the normalisation.
vec4 pastSample(vec2 at){
  vec2 pos=at/pixel,base=floor(pos-.5)+.5,f=pos-base;
  vec2 w0=f*(-.5+f*(1.-.5*f)),w1=1.+f*f*(-2.5+1.5*f),w2=f*(.5+f*(2.-1.5*f)),w3=f*f*(-.5+.5*f);
  vec2 w12=w1+w2,t0=(base-1.)*pixel,t3=(base+2.)*pixel,t12=(base+w2/w12)*pixel;
  vec4 sum=textureLod(history,vec2(t12.x,t0.y),0.)*(w12.x*w0.y)+
           textureLod(history,vec2(t0.x,t12.y),0.)*(w0.x*w12.y)+
           textureLod(history,t12,0.)*(w12.x*w12.y)+
           textureLod(history,vec2(t3.x,t12.y),0.)*(w3.x*w12.y)+
           textureLod(history,vec2(t12.x,t3.y),0.)*(w12.x*w3.y);
  sum/=w12.x*w0.y+w0.x*w12.y+w12.x*w12.y+w3.x*w12.y+w12.x*w3.y;
  // Each resampling still softens the history a little. Push it away from
  // the plain bilinear value by part of that amount again. The two agree at
  // pixel centres, so a view at rest is untouched. Holding the result inside
  // its four nearest texels keeps the feedback from ringing.
  sum.rgb+=sampleLimit.w*(sum.rgb-textureLod(history,at,0.).rgb);
  ivec2 corner=ivec2(base),last=textureSize(history,0)-1;
  vec3 a=texelFetch(history,clamp(corner,ivec2(0),last),0).rgb,
       b=texelFetch(history,clamp(corner+ivec2(1,0),ivec2(0),last),0).rgb,
       c=texelFetch(history,clamp(corner+ivec2(0,1),ivec2(0),last),0).rgb,
       d=texelFetch(history,clamp(corner+ivec2(1),ivec2(0),last),0).rgb;
  sum.rgb=clamp(sum.rgb,min(min(a,b),min(c,d)),max(max(a,b),max(c,d)));
  return sum;
}
// One for a sightline that leaves the eye cleanly clear of the air shell.
float clearOfAir(vec3 eye,vec3 ray){
  float along=dot(eye,ray),height2=dot(eye,eye);
  if(height2<=(shell.w+8.)*(shell.w+8.))return 0.;
  if(along>=0.)return 1.;
  return smoothstep(shell.w+8.,shell.w+18.,sqrt(max(0.,height2-along*along)));
}
void main(){
  ivec2 size=textureSize(frameColor,0),p=ivec2(gl_FragCoord.xy);
  vec3 sum=vec3(0),square=vec3(0),low=vec3(1e9),high=vec3(-1e9),present=vec3(0),centre=vec3(0);
  float closest=-1.,transient=0.,brightest=0.;
  ivec2 nearest=ivec2(0);
  bool moving=false;
  for(int j=-1,k=0;j<=1;++j)for(int i=-1;i<=1;++i,++k){
    ivec2 q=clamp(p+ivec2(i,j),ivec2(0),size-1);
    vec4 texel=texelFetch(frameColor,q,0);
    // One bad pixel would otherwise survive in the history indefinitely.
    if(any(isnan(texel.rgb))||any(isinf(texel.rgb)))texel.rgb=vec3(0);
    texel.rgb=max(texel.rgb,0.);
    brightest=max(brightest,max(texel.r,max(texel.g,texel.b)));
    vec3 c=toYCoCg(squash(texel.rgb));
    sum+=c;square+=c*c;low=min(low,c);high=max(high,c);
    present+=c*tapWeight[k];
    float depth=texelFetch(frameDepth,q,0).r;
    if(hasForeground!=0){
      // Reversed depth rejects masked fragments subsequently covered by foliage,
      // rock or water. A nearer translucent prop need not own scene depth.
      float fg=texelFetch(foregroundDepth,q,0).r;
      moving=moving||(fg>0. && fg>=depth);
    }
    // The nearest surface in the neighbourhood owns the motion. Silhouettes
    // then carry their own history instead of the background's.
    if(depth>closest){closest=depth;nearest=ivec2(i,j);}
    transient=max(transient,1.-texel.a);
    if(k==4)centre=texel.rgb;
  }
  if(moving){
    // One-pixel guard around the silhouette. Zero sample count also rejects
    // this frame when the limb moves away and reveals the background.
    resolved=vec4(clamp(mix(squash(centre),toRGB(sum/9.),.12),0.,.9999),0.);
    return;
  }
  vec2 at=(vec2(p+nearest)+.5)*pixel*2.-1.;
  vec3 ray=viewForward+viewRight*at.x+viewUp*at.y;
  // Positions stay relative to the eye. The eye's own displacement arrives
  // already differenced, so no planet-sized coordinate enters float math.
  // Open sky has no parallax and only turns with the view.
  vec3 point=closest>0.?ray*(nearZ/closest)+eyeDelta:ray;
  vec3 seen=vec3(dot(point,pastRight),dot(point,pastUp),dot(point,pastForward));
  vec2 motion=.5*(seen.xy*pastScale/max(seen.z,1e-20)-at);
  vec2 source=uv+motion;
  bool usable=historyValid>.5&&seen.z>0.&&source==clamp(source,vec2(0),vec2(1));
  float speed=length(motion/pixel);

  vec3 mean=sum/9.,spread=sqrt(max(square/9.-mean*mean,vec3(0)));
  float width=mix(1.75,1.,clamp(speed,0.,1.));
  vec3 lowest=max(low,mean-width*spread),highest=min(high,mean+width*spread);
  vec4 past=usable?pastSample(source):vec4(0);
  vec3 old=toYCoCg(clamp(past.rgb,0.,1.));
  // Clip toward the centre of the colour box; clamping each axis on its own
  // would shift the hue of what remains.
  vec3 middle=.5*(highest+lowest),reach=.5*(highest-lowest)+1e-5,offset=old-middle;
  vec3 ratio=abs(offset)/reach;
  float excess=max(ratio.x,max(ratio.y,ratio.z));
  vec3 clipped=excess>1.?middle+offset/excess:old;
  // A star is smaller than a pixel: most frames miss it, and clipping to
  // those frames would erase it. Where sky reprojection is exact the history
  // is the better estimate. That holds beyond the air, where only fixed
  // stars remain. Inside the air it holds while the eye rests, and there
  // only a point that stands clear of the history around it is kept, so
  // lightning, cloud edges and streaks still clip.
  float open=0.,deep=0.,pointStar=0.;
  if(closest<=0.&&usable){
    vec3 dir=normalize(viewForward+viewRight*(uv.x*2.-1.)+viewUp*(uv.y*2.-1.));
    deep=min(clearOfAir(shell.xyz,dir),clearOfAir(shell.xyz-eyeDelta*.001,dir));
    // Only isolated point-like stars bypass variance clipping; broad bright
    // limb glow or streaks must clip so fast orbital pans never leave rings.
    vec3 ring=.25*(textureLod(history,source+vec2(2,0)*pixel,0.).rgb+textureLod(history,source-vec2(2,0)*pixel,0.).rgb+
                   textureLod(history,source+vec2(0,2)*pixel,0.).rgb+textureLod(history,source-vec2(0,2)*pixel,0.).rgb);
    float here=max(past.r,max(past.g,past.b)),around=max(ring.r,max(ring.g,ring.b));
    pointStar=clamp((here-1.6*around)/max(here,1e-5)*2.,0.,1.);
    open=max(deep,skyRigid)*pointStar;
  }
  old=mix(clipped,old,open);
  // Resampling smears a star across its neighbours, so deep space keeps
  // only a short history while the view turns.
  float count=usable?clamp(past.a,0.,mix(sampleLimit.x,mix(sampleLimit.y,2.,deep),clamp(speed/sampleLimit.z,0.,1.))):0.;
  // Rain and other blended streaks have no depth to reproject. Show them as
  // drawn, and keep them out of the history so nothing trails behind.
  float streak=clamp(transient*16.,0.,1.);
  if(currentMedium!=0 || previousMedium!=0) {
    float wet=currentMedium!=0?texelFetch(waterMask,p,0).r:0.;
    float pastWet=previousMedium!=0?textureLod(previousWaterMask,clamp(source,0.,1.),0.).r:0.;
    streak=max(streak,smoothstep(.01,.15,abs(wet-pastWet)));
  }
  count*=1.-streak;
  vec3 blend=toRGB(mix(old,present,1./(count+1.)));
  // Luminance weighting would halve a star each time a frame misses it. In
  // deep space, average the plain samples in linear light so a point of
  // light keeps its energy. The sun's disc is far brighter and keeps the
  // weighted path, which gives it a smooth edge.
  vec3 pastLight=expand(clamp(toRGB(old),0.,.9999));
  float starry=deep*pointStar*(1.-smoothstep(2.,6.,max(brightest,max(pastLight.r,max(pastLight.g,pastLight.b)))));
  if(starry>0.)blend=mix(blend,squash(mix(pastLight,centre,1./(count+1.))),starry);
  resolved=vec4(clamp(blend,0.,.9999),(count+1.)*(1.-streak));
}
)GLSL";

// Bin zero collects pixels too dark to meter, such as open space. The rest
// span a fixed range of stops. Work groups count in shared memory and publish
// once, so the global bins see little contention.
inline const std::string meterBinsCompute =
    std::string(R"GLSL(#version 460 core
layout(local_size_x=16,local_size_y=16) in;
layout(binding=0) uniform sampler2D resolved;
layout(std430,binding=0) buffer Meter { uint bins[64]; vec4 report; };
uniform vec2 logRange; // lowest metered log2 luminance, bins per stop
shared uint tally[64];
)GLSL") +
    postEncoding + R"GLSL(
void main(){
  uint id=gl_LocalInvocationIndex;
  if(id<64u)tally[id]=0u;
  memoryBarrierShared();barrier();
  ivec2 size=textureSize(resolved,0),cell=ivec2(gl_GlobalInvocationID.xy)*2;
  if(all(lessThan(cell,size))){
    // One bilinear tap between four pixels: every pixel is metered once.
    vec2 at=min(vec2(cell)+1.,vec2(size)-.5)/vec2(size);
    float l=luminance(expand(textureLod(resolved,at,0.).rgb));
    float stop=(log2(max(l,1e-12))-logRange.x)*logRange.y;
    // Weight the centre of the view three times as much as its corners.
    vec2 c=at*2.-1.;
    uint weight=uint(12.5-8.*smoothstep(.2,1.5,dot(c,c)));
    atomicAdd(tally[stop<0.?0u:uint(min(stop+1.,63.))],weight);
  }
  memoryBarrierShared();barrier();
  if(id<64u&&tally[id]!=0u)atomicAdd(bins[id],tally[id]);
}
)GLSL";

// The reading is a log average over what is lit. Night and deep shade fade
// out of it below a floor, so a crescent is exposed for its day side and a
// dark sky is never lifted to grey. The eye then adapts only part of the way,
// and the brightest surfaces cap the gain so they keep their detail.
inline constexpr char meterAverageCompute[] = R"GLSL(#version 460 core
layout(local_size_x=1) in;
layout(std430,binding=0) buffer Meter { uint bins[64]; vec4 report; };
layout(r32f,binding=0) uniform image2D exposure;
uniform vec2 logRange;  // lowest binned log2 luminance, bins per stop
uniform vec4 window;    // metering fades in between these stops; highlight percentile; highlight ceiling
uniform vec4 response;  // reference stops, adaptation strength, EV at the reference, EV in darkness
uniform vec3 evRange;
uniform vec3 pace;      // seconds elapsed, seconds to brighten, seconds to darken; negative elapsed jumps
float stopsOf(float bin){return logRange.x+(bin-.5)/logRange.y;}
float metered(int bin){return float(bins[bin])*smoothstep(window.x,window.y,stopsOf(float(bin)));}
void main(){
  float all=float(bins[0]),lit=0.,sum=0.;
  for(int i=1;i<64;++i){
    float part=metered(i);
    all+=float(bins[i]);lit+=part;sum+=part*stopsOf(float(i));
  }
  float average=response.x,target=response.w;
  if(lit>0.){
    average=sum/lit;
    float peak=stopsOf(63.),seen=0.;
    for(int i=1;i<64;++i){
      float part=metered(i);
      if(seen+part>=lit*window.z){
        // Interpolate inside the bin so the cap moves without steps.
        peak=stopsOf(float(i)+(lit*window.z-seen)/max(part,1e-6)-.5);
        break;
      }
      seen+=part;
    }
    float reading=min(response.z-response.y*(average-response.x),log2(window.w)-peak);
    // With almost nothing lit in view the eye rests at its dark adaptation.
    target=mix(response.w,reading,smoothstep(.002,.03,lit/max(all,1.)));
  }
  target=clamp(target,evRange.x,evRange.y);
  float ev=log2(max(imageLoad(exposure,ivec2(0)).r,1e-6));
  if(pace.x<0.)ev=target;
  else ev+=(target-ev)*(1.-exp(-pace.x/(target>ev?pace.y:pace.z)));
  if(evRange.z>0.) ev=min(ev,evRange.y);
  imageStore(exposure,ivec2(0),vec4(exp2(ev)));
  report=vec4(average,target,ev,lit/max(all,1.));
  for(int i=0;i<64;++i)bins[i]=0u;
}
)GLSL";

// Thirteen taps form five overlapping boxes (Jimenez 2014). On the first
// level each box is weighted by the inverse of its luminance.
inline const std::string bloomDownFragment =
    std::string(R"GLSL(#version 460 core
in vec2 uv;
out vec4 color;
layout(binding=0) uniform sampler2D source;
layout(binding=1) uniform sampler2D exposureMap;
uniform vec2 texel;
uniform vec3 prefilter; // threshold and knee in exposed units; one on the first level
uniform float photoGain;
)GLSL") +
    postEncoding + R"GLSL(
vec3 tap(float x,float y){
  vec3 c=textureLod(source,uv+vec2(x,y)*texel,0.).rgb;
  return prefilter.z>0.?expand(c):c;
}
vec3 bright(vec3 c){
  float peak=max(c.r,max(c.g,c.b)),soft=clamp(peak-prefilter.x+prefilter.y,0.,2.*prefilter.y);
  soft=soft*soft/(4.*prefilter.y+1e-5);
  return c*max(soft,peak-prefilter.x)/max(peak,1e-5);
}
void main(){
  vec3 a=tap(-2,2),b=tap(0,2),c=tap(2,2),d=tap(-2,0),e=tap(0,0),f=tap(2,0),
       g=tap(-2,-2),h=tap(0,-2),i=tap(2,-2),j=tap(-1,1),k=tap(1,1),l=tap(-1,-1),m=tap(1,-1);
  vec3 box[5]=vec3[5]((j+k+l+m)*.25,(a+b+d+e)*.25,(b+c+e+f)*.25,(d+e+g+h)*.25,(e+f+h+i)*.25);
  const float share[5]=float[5](.5,.125,.125,.125,.125);
  if(prefilter.z>0.){
    float gain=texelFetch(exposureMap,ivec2(0),0).r*photoGain;
    vec4 total=vec4(0);
    for(int n=0;n<5;++n){
      vec3 lit=bright(box[n]*gain);
      float w=share[n]/(1.+luminance(lit));
      total+=vec4(lit*w,w);
    }
    color=vec4(total.rgb/total.a,1);
  }else color=vec4(box[0]*.5+(box[1]+box[2]+box[3]+box[4])*.125,1);
}
)GLSL";

// Photo Mode optical depth-of-field: 48-tap Golden-Angle Vogel spiral disc
// bokeh in linear HDR radiance with thin-lens signed CoC and depth-aware
// near/far weighting. Compiled and run strictly when Photo Mode DoF is active.
inline const std::string dofGatherFragment =
    std::string(R"GLSL(#version 460 core
in vec2 uv;
out vec4 color;
layout(binding=0) uniform sampler2D resolved;
layout(binding=1) uniform sampler2D sceneDepth;
layout(binding=2) uniform sampler2D blueNoise;
uniform vec4 uDof;      // focusDistanceM, focalLengthMm, fStop, maxRadiusPx
uniform vec2 uDofDepth; // nearZ, viewportHeightPx
uniform vec2 pixel;
)GLSL") +
    postEncoding + R"GLSL(
float signedCocPx(float rawDepth){
  float f=uDof.y*.001;
  float s1=max(f+.05,uDof.x);
  float N=max(1.4,uDof.z);
  float factor=(f*f)/(N*(s1-f));
  float rel=1.;
  if(rawDepth>1e-7){
    float s2=uDofDepth.x/rawDepth;
    rel=(s2-s1)/max(s2,.05);
  }
  float rPx=.5*(factor*rel*1000./24.)*uDofDepth.y;
  return clamp(rPx,-uDof.w,uDof.w);
}
void main(){
  ivec2 size=textureSize(resolved,0),p=ivec2(gl_FragCoord.xy);
  vec4 centerTex=texelFetch(resolved,p,0);
  float cDepth=texelFetch(sceneDepth,p,0).r;
  float cCoc=signedCocPx(cDepth);
  float cAbs=abs(cCoc);
  // Compute a fast neighborhood near-CoC estimate so foreground bokeh can
  // cleanly bleed across sharp background edges.
  float gatherR=max(cAbs,1.25);
  float rot=texelFetch(blueNoise,p&63,0).r*6.2831853;
  const int kProbe=8;
  for(int i=0;i<kProbe;++i){
    float a=rot+float(i)*.78539816;
    vec2 off=vec2(cos(a),sin(a))*uDof.w*pixel;
    float pDepth=textureLod(sceneDepth,clamp(uv+off,vec2(0.),vec2(1.)),0.).r;
    float pCoc=signedCocPx(pDepth);
    if(pCoc<0.)gatherR=max(gatherR,-pCoc);
  }
  if(gatherR<.35){
    color=vec4(centerTex.rgb,0.);
    return;
  }
  vec3 cLin=expand(clamp(centerTex.rgb,0.,.9999));
  float cW=1./(cAbs*cAbs+1.);
  vec3 bgAcc=cLin*cW;
  float bgW=cW;
  vec3 fgAcc=vec3(0.);
  float fgW=0.;
  float maxFgCoc=0.;
  const int kTaps=48;
  const float kGolden=2.39996323;
  for(int i=0;i<kTaps;++i){
    float rNorm=sqrt((float(i)+.5)/float(kTaps));
    float theta=float(i)*kGolden+rot;
    float tapPx=rNorm*gatherR;
    vec2 sUv=clamp(uv+vec2(cos(theta),sin(theta))*tapPx*pixel,vec2(0.),vec2(1.));
    vec3 sLin=expand(clamp(textureLod(resolved,sUv,0.).rgb,0.,.9999));
    float sDepth=textureLod(sceneDepth,sUv,0.).r;
    float sCoc=signedCocPx(sDepth);
    if(sCoc<0.&&sDepth>=cDepth-1e-6){
      float sAbs=-sCoc;
      float cover=smoothstep(tapPx-1.25,tapPx+1.25,sAbs);
      float w=cover/(sAbs*sAbs+1.);
      fgAcc+=sLin*w;
      fgW+=w;
      if(cover>.1)maxFgCoc=max(maxFgCoc,sAbs);
    }else if(cCoc>-.75){
      // Prevent far blurred background from leaking onto a sharp foreground object.
      float depthOk=(sDepth<=cDepth+1e-6||cAbs>1.25)?1.:0.;
      float effCoc=min(sCoc,cAbs+1.5);
      float cover=smoothstep(tapPx-1.25,tapPx+1.25,effCoc)*depthOk;
      float w=cover/(sCoc*sCoc+1.);
      bgAcc+=sLin*w;
      bgW+=w;
    }
  }
  vec3 bgCol=bgAcc/max(bgW,1e-5);
  float fgAlpha=clamp(fgW*(gatherR*gatherR+1.)/float(kTaps)*1.35,0.,1.);
  vec3 fgCol=fgW>1e-5?fgAcc/fgW:bgCol;
  vec3 outLin=mix(bgCol,fgCol,fgAlpha);
  float outCoc=max(cAbs,maxFgCoc*fgAlpha);
  color=vec4(clamp(squash(outLin),0.,.9999),clamp(outCoc/max(uDof.w,1.),0.,1.));
}
)GLSL";

// Silky 3x3 tent smoothing strictly weighted by normalized CoC so sharp
// in-focus pixels remain bit-exact while large bokeh discs stay grain-free.
inline const std::string dofSmoothFragment =
    std::string(R"GLSL(#version 460 core
in vec2 uv;
out vec4 color;
layout(binding=0) uniform sampler2D dofIn;
)GLSL") +
    postEncoding + R"GLSL(
void main(){
  ivec2 size=textureSize(dofIn,0),p=ivec2(gl_FragCoord.xy);
  vec4 c=texelFetch(dofIn,p,0);
  float blurMask=smoothstep(.04,.22,c.a);
  if(blurMask<=1e-4){
    color=c;
    return;
  }
  vec3 acc=vec3(0.);
  float wSum=0.;
  for(int j=-1;j<=1;++j){
    for(int i=-1;i<=1;++i){
      ivec2 q=clamp(p+ivec2(i,j),ivec2(0),size-1);
      vec4 s=texelFetch(dofIn,q,0);
      float k=(i==0&&j==0)?4.:((i==0||j==0)?2.:1.);
      float cocMatch=1.-smoothstep(.08,.32,abs(s.a-c.a));
      float w=k*(.15+.85*cocMatch);
      acc+=expand(clamp(s.rgb,0.,.9999))*w;
      wSum+=w;
    }
  }
  vec3 filtered=clamp(squash(acc/max(wSum,1e-5)),0.,.9999);
  color=vec4(mix(c.rgb,filtered,blurMask),c.a);
}
)GLSL";

// Stage 2: Single-workgroup GPU close-focus meter for automatic macro optics.
// Samples reversed-Z sceneDepth in the central-to-lower-center inspection ROI,
// computes the 25th-percentile foreground distance, and sets all indirect
// dispatch commands to (0, 0, 0) whenever focusDist >= 0.85 m (0.000 ms cost
// during normal standing, walking, or flight!).
inline constexpr char macroFocusCompute[] = R"GLSL(#version 460 core
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform sampler2D sceneDepth;
layout(std430,binding=0) buffer MacroDofBuf {
  uvec4 dispatchFull;   // offset  0: full-res (compose / legacy macroDof)
  vec4 state;           // offset 16: focusDistM, weight, maxRadiusFullPx, rawFocusM
  uvec4 dispatchHalf;   // offset 32: half-res (prepare, gather, smooth)
  uvec4 dispatchReach;  // offset 48: 1 WG per 8x8 half-res tile (reach)
  uvec4 dispatchSpread; // offset 64: tile-res / 8 (spread)
};
uniform float nearZ;
uniform ivec2 targetSize;
uniform vec2 paceReset; // (dt, resetFlag)
uniform int enabled;
shared float sDepths[64];

float macroActivation(float d){
  if(!(d>0.)||d>=.85)return 0.;
  float t=clamp((.85-d)/(.85-.24),0.,1.);
  return t*t*(3.-2.*t);
}

void main(){
  uint idx=gl_LocalInvocationIndex;
  vec2 f=(vec2(gl_LocalInvocationID.xy)+.5)/8.;
  vec2 suv=vec2(.30+.40*f.x,.20+.44*f.y);
  ivec2 p=clamp(ivec2(suv*vec2(targetSize)),ivec2(0),targetSize-ivec2(1));
  float rawD=texelFetch(sceneDepth,p,0).r;
  float z=rawD>1e-7?nearZ/rawD:100.;
  sDepths[idx]=clamp(z,.04,100.);
  memoryBarrierShared();barrier();

  if(idx==0u){
    // Insertion sort 64 samples to extract the robust 25th-percentile foreground depth.
    for(int i=1;i<64;++i){
      float key=sDepths[i];
      int j=i-1;
      while(j>=0&&sDepths[j]>key){
        sDepths[j+1]=sDepths[j];
        --j;
      }
      sDepths[j+1]=key;
    }
    float rawFocus=sDepths[16];
    float prevFocus=state.x>0.?state.x:rawFocus;
    float focus=paceReset.y>.5?rawFocus:mix(prevFocus,rawFocus,1.-exp(-max(paceReset.x,0.)/.09));
    float weight=enabled!=0?macroActivation(focus):0.;
    float maxRad=weight*10.5*(float(targetSize.y)/1080.);
    state=vec4(focus,weight,maxRad,rawFocus);
    if(weight>1e-4){
      int hw=(targetSize.x+1)/2;
      int hh=(targetSize.y+1)/2;
      int tw=(hw+7)/8;
      int th=(hh+7)/8;
      dispatchFull=uvec4(uint((targetSize.x+7)/8),uint((targetSize.y+7)/8),1u,1u);
      dispatchHalf=uvec4(uint((hw+7)/8),uint((hh+7)/8),1u,1u);
      dispatchReach=uvec4(uint(tw),uint(th),1u,1u);
      dispatchSpread=uvec4(uint((tw+7)/8),uint((th+7)/8),1u,1u);
    }else{
      dispatchFull=uvec4(0u);
      dispatchHalf=uvec4(0u);
      dispatchReach=uvec4(0u);
      dispatchSpread=uvec4(0u);
    }
  }
}
)GLSL";

// Shared physical thin-lens signed CoC helper in half-resolution pixels.
// disc < 0: foreground (closer than focus), disc > 0: background (farther),
// disc == 0: tack-sharp in-focus plane.
inline constexpr char thinLensDofCocHelper[] = R"GLSL(
float thinLensMaxRadHalf(){
  return (uDofMode==0)?uPhotoDof.w:(0.5*state.z);
}
float signedCocHalf(float rawDepth){
  float maxRadHalf=thinLensMaxRadHalf();
  if(maxRadHalf<=1e-5)return 0.0;
  if(uDofMode==0){
    float f=uPhotoDof.y*0.001;
    float s1=max(f+0.05,uPhotoDof.x);
    float N=max(1.4,uPhotoDof.z);
    float factor=(f*f)/(N*(s1-f));
    float rel=1.0;
    if(rawDepth>1e-7){
      float s2=nearZ/rawDepth;
      rel=(s2-s1)/max(s2,0.05);
    }
    float rHalf=0.25*(factor*rel*1000.0/24.0)*float(fullSize.y);
    return clamp(rHalf,-maxRadHalf,maxRadHalf);
  }else{
    float weight=state.y;
    if(weight<=1e-4)return 0.0;
    float f=0.050;
    float N=mix(5.2,2.6,weight);
    float focus=max(f+0.04,state.x);
    float factor=(f*f)/(N*(focus-f));
    float s2=rawDepth>1e-7?(nearZ/rawDepth):500.0;
    float rel=(s2-focus)/max(s2,0.04);
    float err=abs(s2-focus)/max(focus,0.08);
    float band=smoothstep(0.10,0.26,err);
    float rHalf=0.25*(factor*rel*1000.0/24.0)*float(fullSize.y)*band*weight;
    return clamp(rHalf,-maxRadHalf,maxRadHalf);
  }
}
)GLSL";

// Thin-lens DoF Stage 1 (prepare, half-res RGBA16F):
// Evaluates signed CoC for each 2x2 full-res block, selects nearest = min(d0..d3),
// and weights linear HDR colors by clamp(1.5 - abs(d_i - nearest), 0, 1) so sharp
// foregrounds never average with blurred backgrounds.
inline const std::string dofPrepareCompute =
    std::string(R"GLSL(#version 460 core
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform sampler2D resolved;
layout(binding=1) uniform sampler2D sceneDepth;
layout(rgba16f,binding=0) uniform writeonly image2D preparedOut;
layout(std430,binding=1) readonly buffer MacroDofBuf {
  uvec4 dispatchFull;
  vec4 state;
  uvec4 dispatchHalf;
  uvec4 dispatchReach;
  uvec4 dispatchSpread;
};
uniform float nearZ;
uniform ivec2 fullSize;
uniform ivec2 halfSize;
uniform int uDofMode;
uniform vec4 uPhotoDof; // focusDistanceM, focalLengthMm, fStop, maxRadiusHalfPx
)GLSL") +
    postEncoding + thinLensDofCocHelper + R"GLSL(
void main(){
  ivec2 hp=ivec2(gl_GlobalInvocationID.xy);
  if(any(greaterThanEqual(hp,halfSize)))return;
  ivec2 base=hp*2;
  ivec2 last=fullSize-ivec2(1);
  ivec2 q0=clamp(base+ivec2(0,0),ivec2(0),last);
  ivec2 q1=clamp(base+ivec2(1,0),ivec2(0),last);
  ivec2 q2=clamp(base+ivec2(0,1),ivec2(0),last);
  ivec2 q3=clamp(base+ivec2(1,1),ivec2(0),last);

  float d0=signedCocHalf(texelFetch(sceneDepth,q0,0).r);
  float d1=signedCocHalf(texelFetch(sceneDepth,q1,0).r);
  float d2=signedCocHalf(texelFetch(sceneDepth,q2,0).r);
  float d3=signedCocHalf(texelFetch(sceneDepth,q3,0).r);

  float nearest=min(min(d0,d1),min(d2,d3));
  float w0=clamp(1.5-abs(d0-nearest),0.0,1.0);
  float w1=clamp(1.5-abs(d1-nearest),0.0,1.0);
  float w2=clamp(1.5-abs(d2-nearest),0.0,1.0);
  float w3=clamp(1.5-abs(d3-nearest),0.0,1.0);
  float wSum=w0+w1+w2+w3;

  vec3 c0=expand(clamp(texelFetch(resolved,q0,0).rgb,0.0,0.9999));
  vec3 c1=expand(clamp(texelFetch(resolved,q1,0).rgb,0.0,0.9999));
  vec3 c2=expand(clamp(texelFetch(resolved,q2,0).rgb,0.0,0.9999));
  vec3 c3=expand(clamp(texelFetch(resolved,q3,0).rgb,0.0,0.9999));

  vec3 col=(c0*w0+c1*w1+c2*w2+c3*w3)/max(wSum,1e-6);
  imageStore(preparedOut,hp,vec4(col,nearest));
}
)GLSL";

// Thin-lens DoF Stage 2a (reach, ceil(w/16) x ceil(h/16) R16F):
// Computes exact max foreground blur radius max(-disc, 0) per 8x8 half-res tile
// via workgroup shared-memory reduction so 1-pixel thin twigs/grass blades never clip.
inline constexpr char dofReachCompute[] = R"GLSL(#version 460 core
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform sampler2D preparedHalf;
layout(r16f,binding=0) uniform writeonly image2D tileReachOut;
uniform ivec2 halfSize;
shared float sMax[64];

void main(){
  ivec2 tile=ivec2(gl_WorkGroupID.xy);
  ivec2 hp=tile*8+ivec2(gl_LocalInvocationID.xy);
  float fgR=0.0;
  if(all(lessThan(hp,halfSize))){
    float disc=texelFetch(preparedHalf,hp,0).a;
    fgR=max(-disc,0.0);
  }
  uint lid=gl_LocalInvocationIndex;
  sMax[lid]=fgR;
  memoryBarrierShared();barrier();
  for(uint stride=32u;stride>0u;stride>>=1u){
    if(lid<stride)sMax[lid]=max(sMax[lid],sMax[lid+stride]);
    memoryBarrierShared();barrier();
  }
  if(lid==0u){
    imageStore(tileReachOut,tile,vec4(sMax[0],0.0,0.0,0.0));
  }
}
)GLSL";

// Thin-lens DoF Stage 2b (spread, tile-res R16F):
// Dilates foreground reach across [-D, D] neighbor tiles where D = ceil(maxRadHalf / 8),
// using exact conservative minimum tile-edge distance to avoid over-inflating gather radius.
inline constexpr char dofSpreadCompute[] = R"GLSL(#version 460 core
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform sampler2D tileReach;
layout(r16f,binding=0) uniform writeonly image2D tileSpreadOut;
layout(std430,binding=1) readonly buffer MacroDofBuf {
  uvec4 dispatchFull;
  vec4 state;
  uvec4 dispatchHalf;
  uvec4 dispatchReach;
  uvec4 dispatchSpread;
};
uniform ivec2 tileSize;
uniform int uDofMode;
uniform vec4 uPhotoDof;

void main(){
  ivec2 t=ivec2(gl_GlobalInvocationID.xy);
  if(any(greaterThanEqual(t,tileSize)))return;
  float maxRadHalf=(uDofMode==0)?uPhotoDof.w:(0.5*state.z);
  int D=clamp(int(ceil(maxRadHalf/8.0)),1,4);
  float maxR=0.0;
  ivec2 last=tileSize-ivec2(1);
  for(int dy=-D;dy<=D;++dy){
    for(int dx=-D;dx<=D;++dx){
      ivec2 q=clamp(t+ivec2(dx,dy),ivec2(0),last);
      float r=texelFetch(tileReach,q,0).r;
      float ex=float(max(abs(dx)-1,0))*8.0;
      float ey=float(max(abs(dy)-1,0))*8.0;
      float minDist=length(vec2(ex,ey));
      if(r>minDist)maxR=max(maxR,r);
    }
  }
  imageStore(tileSpreadOut,t,vec4(min(maxR,maxRadHalf),0.0,0.0,0.0));
}
)GLSL";

// Thin-lens DoF Stage 3 (gather, half-res dual RGBA16F back + premultiplied front):
// Exact full 21-texel inner disc (r <= 2.5) + golden-angle outer spiral ring with
// exact energy-conserving 3-layer (ahead, level, behind) physical coverage resolution.
inline constexpr char dofGatherCompute[] = R"GLSL(#version 460 core
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform sampler2D preparedHalf;
layout(binding=1) uniform sampler2D tileSpread;
layout(binding=2) uniform sampler2D blueNoise;
layout(rgba16f,binding=0) uniform writeonly image2D backOut;
layout(rgba16f,binding=1) uniform writeonly image2D frontOut;
layout(std430,binding=1) readonly buffer MacroDofBuf {
  uvec4 dispatchFull;
  vec4 state;
  uvec4 dispatchHalf;
  uvec4 dispatchReach;
  uvec4 dispatchSpread;
};
uniform ivec2 halfSize;
uniform ivec2 tileSize;
uniform int uDofMode;
uniform vec4 uPhotoDof;

const float kPi=3.14159265359;
const float kInvPi=0.31830988618;
const float kGoldenAngle=2.39996322973;

void takeTap(ivec2 q,float d,float share,float own,
             inout vec3 ahead,inout float aheadW,
             inout vec3 level,inout float levelW,
             inout vec3 behind,inout float behindW){
  vec4 tap=texelFetch(preparedHalf,q,0);
  float disc=tap.a;
  float sz=max(abs(disc),0.5);
  float light=(share/(sz*sz))*clamp(sz-d+0.5,0.0,1.0);
  float inFront=clamp(own-disc-1.0,0.0,1.0);
  float farther=clamp(disc-own-1.0,0.0,1.0);
  float a=light*inFront;
  float l=light*(1.0-inFront-farther);
  // When viewing through a translucent out-of-focus foreground pixel (own < 0),
  // a sharp background behind it (sz < -own) is visible through the foreground's
  // aperture; using szB = max(sz, max(-own, 0)) keeps continuity across thin stems
  // while leaving all non-foreground pixels (own >= 0) algebraically identical.
  float szB=max(sz,max(-own,0.0));
  float lightB=(own<0.0)?((share/(szB*szB))*clamp(szB-d+0.5,0.0,1.0)):light;
  float b=lightB*farther;
  ahead+=tap.rgb*a; aheadW+=a;
  behind+=tap.rgb*b; behindW+=b;
  level+=tap.rgb*l; levelW+=l;
}

void main(){
  ivec2 hp=ivec2(gl_GlobalInvocationID.xy);
  if(any(greaterThanEqual(hp,halfSize)))return;
  vec4 center=texelFetch(preparedHalf,hp,0);
  float own=center.a;
  ivec2 tc=clamp(hp>>3,ivec2(0),tileSize-ivec2(1));
  float reach=texelFetch(tileSpread,tc,0).r;
  float maxRadHalf=(uDofMode==0)?uPhotoDof.w:(0.5*state.z);
  float R=min(max(abs(own),reach),maxRadHalf);

  if(R<0.5){
    imageStore(backOut,hp,vec4(center.rgb,own));
    imageStore(frontOut,hp,vec4(0.0));
    return;
  }

  vec3 ahead=vec3(0.0),level=vec3(0.0),behind=vec3(0.0);
  float aheadW=0.0,levelW=0.0,behindW=0.0;
  ivec2 last=halfSize-ivec2(1);

  // Exact full 21-texel inner disc (dx^2 + dy^2 <= 6, r <= 2.5) with area share 1 / PI.
  for(int dy=-2;dy<=2;++dy){
    for(int dx=-2;dx<=2;++dx){
      int d2=dx*dx+dy*dy;
      if(d2>6)continue;
      ivec2 q=clamp(hp+ivec2(dx,dy),ivec2(0),last);
      takeTap(q,sqrt(float(d2)),kInvPi,own,
              ahead,aheadW,level,levelW,behind,behindW);
    }
  }

  // Golden-angle outer spiral ring for R > 2.5.
  if(R>2.5){
    const float kSpacing=2.2;
    float outerArea=R*R-6.25;
    int N=clamp(int(ceil(outerArea*kPi/(kSpacing*kSpacing))),1,64);
    float share=outerArea/float(N);
    float rot=texelFetch(blueNoise,hp&63,0).r*6.28318530718;
    for(int i=0;i<N;++i){
      float u=(float(i)+0.5)/float(N);
      float r=sqrt(6.25+outerArea*u);
      float theta=float(i)*kGoldenAngle+rot;
      vec2 off=vec2(cos(theta),sin(theta))*r;
      ivec2 q=clamp(hp+ivec2(round(off)),ivec2(0),last);
      takeTap(q,r,share,own,
              ahead,aheadW,level,levelW,behind,behindW);
    }
  }

  // Exact physical coverage resolution (zero empirical magic constants).
  float covered=min(levelW,1.0);
  vec3 levelCol=level/max(levelW,1e-6);
  vec3 behindCol=(behind+levelCol*1e-5)/(behindW+1e-5);
  vec3 backCol=mix(behindCol,levelCol,covered);
  float frontAlpha=min(aheadW,1.0);
  vec3 frontCol=(aheadW>1e-6)?(ahead*(frontAlpha/aheadW)):vec3(0.0);

  imageStore(backOut,hp,vec4(backCol,own));
  imageStore(frontOut,hp,vec4(frontCol,frontAlpha));
}
)GLSL";

// Thin-lens DoF Stage 4 (smooth, half-res 3x3 CoC-aware tent):
// CoC-weighted 3x3 tent on back (strictly gated by smoothstep(1, 2, |own|)) +
// unconditional 3x3 tent filter on premultiplied front to eliminate spiral grain.
inline constexpr char dofSmoothCompute[] = R"GLSL(#version 460 core
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform sampler2D backIn;
layout(binding=1) uniform sampler2D frontIn;
layout(rgba16f,binding=0) uniform writeonly image2D backOut;
layout(rgba16f,binding=1) uniform writeonly image2D frontOut;
uniform ivec2 halfSize;

void main(){
  ivec2 hp=ivec2(gl_GlobalInvocationID.xy);
  if(any(greaterThanEqual(hp,halfSize)))return;
  ivec2 last=halfSize-ivec2(1);
  vec4 centerBack=texelFetch(backIn,hp,0);
  float own=centerBack.a;
  float smoothAmt=smoothstep(1.0,2.0,abs(own));
  float denom=abs(own)*0.25+1.0;

  vec3 backAcc=vec3(0.0);
  float backW=0.0;
  vec4 frontAcc=vec4(0.0);

  for(int j=-1;j<=1;++j){
    for(int i=-1;i<=1;++i){
      ivec2 q=clamp(hp+ivec2(i,j),ivec2(0),last);
      float k=(i==0&&j==0)?4.0:((i==0||j==0)?2.0:1.0);
      frontAcc+=texelFetch(frontIn,q,0)*k;
      if(smoothAmt>1e-5){
        vec4 g=texelFetch(backIn,q,0);
        float cocW=clamp(1.0-abs(g.a-own)/denom,0.0,1.0);
        float w=k*cocW;
        backAcc+=g.rgb*w;
        backW+=w;
      }
    }
  }

  vec3 backCol=(smoothAmt>1e-5&&backW>1e-6)
                   ? mix(centerBack.rgb,backAcc/backW,smoothAmt)
                   : centerBack.rgb;
  imageStore(backOut,hp,vec4(backCol,own));
  imageStore(frontOut,hp,frontAcc*(1.0/16.0));
}
)GLSL";

// Thin-lens DoF Stage 5 (compose, full-res):
// Depth/CoC-aware 2x2 upsample of back blended with sharp full-res color over
// smoothstep(0.25, 1.0, |own|), with premultiplied front composited over both.
inline const std::string dofComposeCompute =
    std::string(R"GLSL(#version 460 core
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform sampler2D resolved;
layout(binding=1) uniform sampler2D sceneDepth;
layout(binding=2) uniform sampler2D backSmooth;
layout(binding=3) uniform sampler2D frontSmooth;
layout(rgba16f,binding=0) uniform writeonly image2D dofOut;
layout(std430,binding=1) readonly buffer MacroDofBuf {
  uvec4 dispatchFull;
  vec4 state;
  uvec4 dispatchHalf;
  uvec4 dispatchReach;
  uvec4 dispatchSpread;
};
uniform float nearZ;
uniform ivec2 fullSize;
uniform ivec2 halfSize;
uniform int uDofMode;
uniform vec4 uPhotoDof;
)GLSL") +
    postEncoding + thinLensDofCocHelper + R"GLSL(
void main(){
  ivec2 p=ivec2(gl_GlobalInvocationID.xy);
  if(any(greaterThanEqual(p,fullSize)))return;
  vec4 centerSquashed=texelFetch(resolved,p,0);
  float own=signedCocHalf(texelFetch(sceneDepth,p,0).r);
  float backBlend=smoothstep(0.25,1.0,abs(own));
  vec2 frontUv=(vec2(p)+0.5)*0.5/vec2(halfSize);
  vec4 front=textureLod(frontSmooth,frontUv,0.0);
  front.a=clamp(front.a,0.0,1.0);
  front.rgb=max(front.rgb,vec3(0.0));

  if(backBlend<=1e-5&&front.a<=1e-5){
    imageStore(dofOut,p,vec4(centerSquashed.rgb,0.0));
    return;
  }

  vec3 sharpLin=expand(clamp(centerSquashed.rgb,0.0,0.9999));
  vec3 blurred=sharpLin;
  if(backBlend>1e-5){
    vec2 hPos=(vec2(p)+0.5)*0.5-0.5;
    ivec2 hBase=ivec2(floor(hPos));
    vec2 f=fract(hPos);
    ivec2 hLast=halfSize-ivec2(1);
    vec3 acc=vec3(0.0);
    float wSum=0.0;
    for(int j=0;j<=1;++j){
      float wy=(j==0)?(1.0-f.y):f.y;
      for(int i=0;i<=1;++i){
        float wx=(i==0)?(1.0-f.x):f.x;
        ivec2 q=clamp(hBase+ivec2(i,j),ivec2(0),hLast);
        vec4 g=texelFetch(backSmooth,q,0);
        float depthOk=max(clamp(1.0-abs(g.a-own),0.0,1.0),
                          clamp(abs(g.a)-0.5,0.0,1.0));
        float w=wx*wy*depthOk;
        acc+=g.rgb*w;
        wSum+=w;
      }
    }
    vec3 backCol=(wSum>1e-5)?(acc/wSum):sharpLin;
    blurred=mix(sharpLin,backCol,backBlend);
  }

  vec3 outLin=max(blurred*(1.0-front.a)+front.rgb,vec3(0.0));
  float maxRadHalf=thinLensMaxRadHalf();
  float outCoc=max(abs(own),front.a*maxRadHalf);
  float normCoc=clamp(outCoc/max(maxRadHalf,1.0),0.0,1.0);
  imageStore(dofOut,p,vec4(clamp(squash(outLin),0.0,0.9999),normCoc));
}
)GLSL";

// Legacy full-res Macro DoF compute pass (kill-switch OUTCROP_LEGACY_DOF=1 only).
inline const std::string macroDofCompute =
    std::string(R"GLSL(#version 460 core
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform sampler2D resolved;
layout(binding=1) uniform sampler2D sceneDepth;
layout(binding=2) uniform sampler2D blueNoise;
layout(rgba16f,binding=0) uniform writeonly image2D macroOut;
layout(std430,binding=1) readonly buffer MacroDofBuf {
  uvec4 dispatchCmd;
  vec4 state; // focusDistM, weight, maxRadiusPx, rawFocusM
};
uniform float nearZ;
uniform ivec2 targetSize;
)GLSL") +
    postEncoding + R"GLSL(
float macroSignedCocPx(float rawDepth,float s1,float weight,float maxRad){
  float f=.050; // 50 mm macro lens
  float N=mix(5.2,2.6,weight);
  float focus=max(f+.04,s1);
  float factor=(f*f)/(N*(focus-f));
  float s2=rawDepth>1e-7?(nearZ/rawDepth):500.;
  float rel=(s2-focus)/max(s2,.04);
  // Keep a clean +-12% sharp focal band around the inspected micro subject.
  float err=abs(s2-focus)/max(focus,.08);
  float band=smoothstep(.10,.26,err);
  float rPx=.5*(factor*rel*1000./24.)*float(targetSize.y)*band*weight;
  return clamp(rPx,-maxRad,maxRad);
}
void main(){
  ivec2 p=ivec2(gl_GlobalInvocationID.xy);
  if(any(greaterThanEqual(p,targetSize)))return;
  vec4 centerTex=texelFetch(resolved,p,0);
  float focus=state.x,weight=state.y,maxRad=state.z;
  float cDepth=texelFetch(sceneDepth,p,0).r;
  float cCoc=macroSignedCocPx(cDepth,focus,weight,maxRad);
  float cAbs=abs(cCoc);
  vec2 pixel=1./vec2(targetSize);
  vec2 uv=(vec2(p)+.5)*pixel;
  float rot=texelFetch(blueNoise,p&63,0).r*6.2831853;
  float gatherR=cAbs;
  // 4-direction fast probe for nearby blurred foreground edges.
  for(int i=0;i<4;++i){
    float a=rot+float(i)*1.5707963;
    vec2 off=vec2(cos(a),sin(a))*maxRad*pixel;
    float pDepth=textureLod(sceneDepth,clamp(uv+off,vec2(0.),vec2(1.)),0.).r;
    float pCoc=macroSignedCocPx(pDepth,focus,weight,maxRad);
    if(pCoc<0.)gatherR=max(gatherR,-pCoc);
  }
  if(gatherR<.35){
    imageStore(macroOut,p,vec4(centerTex.rgb,0.));
    return;
  }
  vec3 cLin=expand(clamp(centerTex.rgb,0.,.9999));
  float cW=1./(cAbs*cAbs+1.);
  vec3 bgAcc=cLin*cW;
  float bgW=cW;
  vec3 fgAcc=vec3(0.);
  float fgW=0.;
  float maxFgCoc=0.;
  const int kTaps=24;
  const float kGolden=2.39996323;
  for(int i=0;i<kTaps;++i){
    float rNorm=sqrt((float(i)+.5)/float(kTaps));
    float theta=float(i)*kGolden+rot;
    float tapPx=rNorm*gatherR;
    vec2 sUv=clamp(uv+vec2(cos(theta),sin(theta))*tapPx*pixel,vec2(0.),vec2(1.));
    vec3 sLin=expand(clamp(textureLod(resolved,sUv,0.).rgb,0.,.9999));
    float sDepth=textureLod(sceneDepth,sUv,0.).r;
    float sCoc=macroSignedCocPx(sDepth,focus,weight,maxRad);
    if(sCoc<0.&&sDepth>=cDepth-1e-6){
      float sAbs=-sCoc;
      float cover=smoothstep(tapPx-1.2,tapPx+1.2,sAbs);
      float w=cover/(sAbs*sAbs+1.);
      fgAcc+=sLin*w;
      fgW+=w;
      if(cover>.1)maxFgCoc=max(maxFgCoc,sAbs);
    }else if(cCoc>-.75){
      float depthOk=(sDepth<=cDepth+1e-6||cAbs>1.25)?1.:0.;
      float effCoc=min(sCoc,cAbs+1.5);
      float cover=smoothstep(tapPx-1.2,tapPx+1.2,effCoc)*depthOk;
      float w=cover/(sCoc*sCoc+1.);
      bgAcc+=sLin*w;
      bgW+=w;
    }
  }
  vec3 bgCol=bgAcc/max(bgW,1e-5);
  float fgAlpha=clamp(fgW*(gatherR*gatherR+1.)/float(kTaps)*1.3,0.,1.);
  vec3 fgCol=fgW>1e-5?fgAcc/fgW:bgCol;
  vec3 outLin=mix(bgCol,fgCol,fgAlpha);
  float outCoc=max(cAbs,maxFgCoc*fgAlpha);
  imageStore(macroOut,p,vec4(clamp(squash(outLin),0.,.9999),clamp(outCoc/max(maxRad,1.),0.,1.)));
}
)GLSL";

inline constexpr char bloomUpFragment[] = R"GLSL(#version 460 core
in vec2 uv;
out vec4 color;
layout(binding=0) uniform sampler2D source;
uniform vec2 reach;
vec3 tap(float x,float y){return textureLod(source,uv+vec2(x,y)*reach,0.).rgb;}
void main(){
  vec3 sum=4.*tap(0,0)+2.*(tap(1,0)+tap(-1,0)+tap(0,1)+tap(0,-1))+
           tap(1,1)+tap(-1,1)+tap(1,-1)+tap(-1,-1);
  color=vec4(sum/16.,1);
}
)GLSL";

// AgX after Sobotka, in the Rec.2020 form Blender, Filament and three.js share:
// inset, log2 shaper, sigmoid, look, outset. Highlights desaturate toward
// white along their own hue instead of clipping a channel at a time.
inline const std::string displayFragment =
    std::string(R"GLSL(#version 460 core
in vec2 uv;
out vec4 color;
layout(binding=0) uniform sampler2D resolved;
layout(binding=1) uniform sampler2D bloom;
layout(binding=2) uniform sampler2D exposureMap;
layout(binding=3) uniform sampler2D blueNoise;
layout(binding=4) uniform sampler2D sceneDepth;
layout(binding=5) uniform sampler2D macroDofTex;
layout(std430,binding=1) readonly buffer MacroDofState {
  uvec4 macroDispatch;
  vec4 macroState;
};
uniform vec4 look;      // contrast, saturation, sharpening, vignette depth
uniform vec2 glow;      // bloom strength, view aspect
uniform ivec2 grain;    // per-frame offset into the noise tile
uniform float photoGain;
uniform int dofActive;
uniform int macroDofActive;
uniform vec4 uBioNV;    // adaptation, dazzle, pulseRadius, pulseStrength
uniform vec4 uBioOrigin;// pulseOriginFromEye.xyz, nearZ
uniform vec3 uBioUp;    // local planet up unit vector (world axes)
uniform vec3 uBioForward,uBioRight,uBioViewUp; // unjittered ray basis (world axes)
)GLSL") +
    postEncoding + R"GLSL(
const mat3 toRec2020=mat3(.6274,.0691,.0164,.3293,.9195,.0880,.0433,.0113,.8956);
const mat3 fromRec2020=mat3(1.6605,-.1246,-.0182,-.5876,1.1329,-.1006,-.0728,-.0083,1.1187);
const mat3 inset=mat3(.856627153315983,.137318972929847,.11189821299995,
                      .0951212405381588,.761241990602591,.0767994186031903,
                      .0482516061458583,.101439036467562,.811302368396859);
const mat3 outset=mat3(1.1271005818144368,-.1413297634984383,-.14132976349843826,
                       -.11060664309660323,1.157823702216272,-.11060664309660294,
                       -.016493938717834573,-.016493938717834257,1.2519364065950405);
vec3 display(vec3 c){
  c=inset*(toRec2020*max(c,0.));
  // Sixteen and a half stops, with middle grey at .606.
  c=(log2(max(c,1e-10))+12.47393)/16.499999;
  // The look turns contrast about middle grey while the values are still
  // logarithmic, then restores colourfulness after the curve.
  c=clamp((c-.606)*look.x+.606,0.,1.);
  vec3 c2=c*c,c4=c2*c2;
  c=max(15.5*c4*c2-40.14*c4*c+31.96*c4-6.868*c2*c+.4298*c2+.1191*c-.00232,0.);
  float l=dot(c,vec3(.2627,.6780,.0593));
  c=outset*(l+look.y*(c-l));
  // The curve's output is already encoded for an sRGB display with a 2.2
  // power response. Only the change of primaries needs linear light.
  c=clamp(fromRec2020*pow(max(c,0.),vec3(2.2)),0.,1.);
  return pow(c,vec3(1./2.2));
}
float triangular(float u){return u<.5?sqrt(2.*u)-1.:1.-sqrt(2.-2.*u);}
float bioDepthZ(ivec2 q,ivec2 size){
  float s=texelFetch(sceneDepth,clamp(q,ivec2(0),size-1),0).r;
  return s>1e-7?uBioOrigin.w/s:0.;
}
vec3 bioPosAt(ivec2 q,float d,ivec2 size){
  vec2 ndc=(vec2(q)+.5)/vec2(size)*2.-1.;
  return (uBioForward+uBioRight*ndc.x+uBioViewUp*ndc.y)*d;
}
vec3 bioDeriv(ivec2 p,ivec2 axis,vec3 P,float dC,ivec2 size){
  ivec2 lo=p-axis,hi=p+axis;
  bool okLo=all(greaterThanEqual(lo,ivec2(0)))&&all(lessThan(lo,size));
  bool okHi=all(greaterThanEqual(hi,ivec2(0)))&&all(lessThan(hi,size));
  float dLo=okLo?bioDepthZ(lo,size):0.;
  float dHi=okHi?bioDepthZ(hi,size):0.;
  bool useLo=dLo>0.&&(dHi<=0.||abs(dLo-dC)<abs(dHi-dC));
  if(useLo)return P-bioPosAt(lo,dLo,size);
  return dHi>0.?bioPosAt(hi,dHi,size)-P:vec3(0.);
}
vec3 bioNormalAt(ivec2 p,vec3 P,float dC,ivec2 size){
  vec3 n=cross(bioDeriv(p,ivec2(1,0),P,dC,size),bioDeriv(p,ivec2(0,1),P,dC,size));
  float l2=dot(n,n);
  n=l2>1e-16?n*inversesqrt(l2):normalize(-P);
  return dot(n,P)>0.?-n:n;
}
float bioHash3(vec3 p){
  p=fract(p*vec3(.1031,.1030,.0973));
  p+=dot(p,p.yxz+33.33);
  return fract((p.x+p.y)*p.z);
}
float bioNoise3(vec3 p){
  vec3 i=floor(p),f=fract(p);
  f=f*f*(3.-2.*f);
  return mix(
    mix(mix(bioHash3(i+vec3(0.,0.,0.)),bioHash3(i+vec3(1.,0.,0.)),f.x),
        mix(bioHash3(i+vec3(0.,1.,0.)),bioHash3(i+vec3(1.,1.,0.)),f.x),f.y),
    mix(mix(bioHash3(i+vec3(0.,0.,1.)),bioHash3(i+vec3(1.,0.,1.)),f.x),
        mix(bioHash3(i+vec3(0.,1.,1.)),bioHash3(i+vec3(1.,1.,1.)),f.x),f.y),
    f.z);
}
)GLSL" + R"GLSL(
void main(){
  ivec2 size=textureSize(resolved,0),p=ivec2(gl_FragCoord.xy);
  bool useMacro=(macroDofActive!=0)&&(macroState.y>1e-4);
  float gain=texelFetch(exposureMap,ivec2(0),0).r*photoGain;
  vec3 haze=glow.x*textureLod(bloom,uv,0.).rgb;
  // Light falls off slightly toward the corners of the lens.
  vec2 lens=(uv*2.-1.)*vec2(glow.y,1.)/length(vec2(glow.y,1.));
  float r2=dot(lens,lens),shade=1.-look.w*r2*r2;
#define FETCH_SRC(q) (useMacro ? texelFetch(macroDofTex,clamp((q),ivec2(0),size-1),0) : texelFetch(resolved,clamp((q),ivec2(0),size-1),0))
#define SEEN(dx,dy) display((expand(FETCH_SRC(p+ivec2(dx,dy)).rgb)*gain+haze)*shade)
  vec3 eBase=SEEN(0,0);
  vec3 e=eBase;
  // A pixel resolved from a single sample is still aliased, and sharpening
  // it would only harden the stair-steps. Sharpen as samples accumulate.
  float resA=FETCH_SRC(p).a;
  float crisp=(dofActive!=0||useMacro)
                  ? look.z*(1.-smoothstep(.02,.18,resA))
                  : look.z*clamp(.25*resA-.1,.3,1.);
  if(crisp>0.){
    // Contrast-adaptive sharpening after FidelityFX RCAS, on display values.
    // The lobe is limited so no channel can leave the range of its ring.
    vec3 b=SEEN(0,-1),d=SEEN(-1,0),f=SEEN(1,0),h=SEEN(0,1);
    vec3 lowest=min(min(b,d),min(f,h)),highest=max(max(b,d),max(f,h));
    vec3 toFloor=min(lowest,e)/max(4.*highest,1e-5);
    vec3 toCeiling=(1.-max(highest,e))/min(4.*lowest-4.,-1e-5);
    vec3 limit=max(-toFloor,toCeiling);
    float lobe=max(-.1875,min(max(limit.r,max(limit.g,limit.b)),0.))*crisp;
    // Sharpen less where the centre is an outlier in a flat ring: that is
    // noise, not an edge.
    float bl=luminance(b),dl=luminance(d),el=luminance(e),fl=luminance(f),hl=luminance(h);
    float range=max(max(max(bl,dl),max(fl,hl)),el)-min(min(min(bl,dl),min(fl,hl)),el);
    lobe*=1.-.5*clamp(abs(.25*(bl+dl+fl+hl)-el)/max(range,1e-5),0.,1.);
    e=(lobe*(b+d+f+h)+e)/(4.*lobe+1.);
  }
  // Triangular blue noise spanning two code values removes 8-bit banding
  // from sky gradients without a visible pattern.
  vec3 u=vec3(texelFetch(blueNoise,(p+grain)&63,0).r,
              texelFetch(blueNoise,(p+grain+ivec2(23,41))&63,0).r,
              texelFetch(blueNoise,(p+grain+ivec2(47,13))&63,0).r);
  vec3 tri=vec3(triangular(u.r),triangular(u.g),triangular(u.b));
  // Fast-path guarantee: execute exact existing display pipeline when inactive.
  if(uBioNV.x<=1e-4&&uBioNV.y<=1e-4&&uBioNV.w<=1e-4){
    color=vec4(e+tri/255.,1);
    return;
  }

  vec3 rcasDelta=e-eBase;
  float adapt=clamp(uBioNV.x,0.,1.);
  float dazzle=clamp(uBioNV.y,0.,1.);
  float pulseR=uBioNV.z;
  float pulseStr=clamp(uBioNV.w,0.,1.);

  vec3 raw=max(expand(FETCH_SRC(p).rgb)*gain,vec3(0.));
  float baseLum=luminance(raw);
  float darkMask=1.-smoothstep(.015,.14,baseLum);

  // Adaptive tapetum lucidum photon amplification: strictly monotonic dark lift
  // rolling off smoothly on bright twilight, moon, stars and highlights.
  float tapetalGain=1.+adapt*280./(1.+420.*baseLum);
  vec3 lit=raw*tapetalGain+haze*(1.+.45*adapt);

  float dC=bioDepthZ(p,size);
  vec3 P=vec3(0.),N=uBioUp;
  float foot=0.;
  if(dC>0.){
    P=bioPosAt(p,dC,size);
    N=bioNormalAt(p,P,dC,size);
    foot=max(.012,dC*length(uBioViewUp)*2./float(size.y));

    // Depth-reconstructed moonlit/starlit relief for pitch-black shadows & caves.
    // Keep flat horizontal ground deep nocturnal indigo while carving crisp
    // lunar rims and facet contrast on basalt columns, ridges, and silhouettes.
    if(adapt>1e-4&&darkMask>1e-4){
      vec3 V=normalize(-P);
      float hemi=.09+.44*max(0.,dot(N,uBioUp));
      vec3 refAxis=abs(uBioUp.y)<.9?vec3(0.,1.,0.):vec3(1.,0.,0.);
      vec3 moonHoriz=normalize(cross(uBioUp,refAxis));
      vec3 moonDir=normalize(uBioUp*.52+moonHoriz*.85);
      float lunarKey=pow(max(0.,dot(N,moonDir)),1.35);
      float fresnel=pow(1.-abs(dot(N,V)),2.6);

      float curvSum=0.,wSum=0.;
      const ivec2 taps[8]=ivec2[8](
        ivec2(1,0),ivec2(-1,0),ivec2(0,1),ivec2(0,-1),
        ivec2(2,2),ivec2(-2,2),ivec2(2,-2),ivec2(-2,-2)
      );
      float reach=max(.22,foot*5.5);
      for(int i=0;i<8;++i){
        ivec2 q=clamp(p+taps[i],ivec2(0),size-1);
        float dQ=bioDepthZ(q,size);
        if(dQ>0.){
          vec3 delta=bioPosAt(q,dQ,size)-P;
          float len=length(delta);
          float w=exp(-len/reach);
          curvSum+=w*(-dot(delta,N)/max(len,foot));
          wSum+=w;
        }
      }
      float curv=wSum>1e-4?curvSum/wSum:0.;
      float curvatureRelief=clamp(1.+curv*1.15,.45,1.75);

      float reliefShade=(hemi*.62+.46*lunarKey+.68*fresnel)*curvatureRelief;
      vec3 reliefCol=vec3(.40,.62,.98)*(.078*reliefShade);
      vec3 horizonMist=vec3(.009,.017,.036);
      float mist=exp(-dC*.0020);
      lit+=mix(horizonMist,reliefCol,mist)*(darkMask*adapt);
    }
  }else if(adapt>1e-4&&darkMask>1e-4){
    // Subtle nocturnal horizon airglow for open midnight sky, deepening to zenith.
    vec2 ndc=(vec2(p)+.5)/vec2(size)*2.-1.;
    vec3 rayDir=normalize(uBioForward+uBioRight*ndc.x+uBioViewUp*ndc.y);
    float horiz=pow(1.-abs(dot(rayDir,uBioUp)),2.6);
    lit+=vec3(.011,.021,.044)*(horiz*darkMask*adapt);
  }
)GLSL" + R"GLSL(
  // Purkinje shift: 498 nm cool lunar silver / slate-indigo in rod-dominated
  // shadows, preserving warm amber-gold chroma in highlights and eyeshine.
  if(adapt>1e-4){
    float litLum=luminance(lit);
    float warmth=smoothstep(.04,.40,(lit.r+.5*lit.g-1.35*lit.b)/max(litLum,1e-4));
    float coneKeep=clamp(smoothstep(.05,.40,baseLum)+.82*warmth*smoothstep(.004,.07,litLum),0.,1.);
    float rodWeight=adapt*(1.-coneKeep);
    float rodLum=dot(lit,vec3(.10,.60,.30));
    vec3 scotopic=vec3(.56,.78,1.08)*rodLum;
    lit=mix(lit,mix(scotopic,lit*vec3(.68,.86,1.10),.22),rodWeight*.86);
  }

  // Slight peripheral rod-sensitivity lift in adapted scotopic vision.
  float bioShade=mix(shade,1.+.14*smoothstep(.08,.78,r2)*darkMask,adapt*.75);
  lit*=bioShade;

  // Organic Pinna-Pulse acoustic echolocation wavefront.
  if(pulseStr>1e-4&&pulseR>0.&&dC>0.){
    vec3 fromHead=P-uBioOrigin.xyz;
    float dist=length(fromHead);
    float bodySkip=smoothstep(.95,1.85,dist);
    float rangeMask=1.-smoothstep(62.,84.,dist);
    float waveMask=pulseStr*bodySkip*rangeMask;
    if(waveMask>1e-4&&dist<pulseR+2.5&&dist>pulseR-13.){
      float n1=bioNoise3(fromHead*.18);
      float n2=bioNoise3(fromHead*.43+vec3(17.3,9.1,23.7));
      float organicWarp=(n1-.5)*1.1+(n2-.5)*.45;
      float behind=pulseR-(dist+organicWarp);
      float aheadCut=smoothstep(-.9,.12,behind);
      float trail=aheadCut*exp(-max(behind,0.)/5.5)*(1.-smoothstep(8.0,12.2,behind));
      float leadRipple=exp(-pow(behind/.80,2.))*aheadCut;
      if(trail>1e-4||leadRipple>1e-4){
        float maxStep=0.,maxNDiff=0.;
        float stepDenom=.055+foot*2.6;
        const ivec2 eTaps[4]=ivec2[4](ivec2(1,0),ivec2(-1,0),ivec2(0,1),ivec2(0,-1));
        for(int i=0;i<4;++i){
          ivec2 q1=clamp(p+eTaps[i],ivec2(0),size-1);
          float d1=bioDepthZ(q1,size);
          if(d1<=0.){
            maxStep=max(maxStep,2.5);
          }else{
            vec3 P1=bioPosAt(q1,d1,size);
            maxStep=max(maxStep,abs(dot(P1-P,N))/stepDenom);
          }
          ivec2 q2=clamp(p+eTaps[i]*2,ivec2(0),size-1);
          float d2=bioDepthZ(q2,size);
          if(d2<=0.){
            maxStep=max(maxStep,1.5);
          }else{
            vec3 P2=bioPosAt(q2,d2,size);
            maxStep=max(maxStep,abs(dot(P2-P,N))/(stepDenom*1.6));
            if(abs(d2-dC)<max(.35,dC*.08)){
              vec3 N2=bioNormalAt(q2,P2,d2,size);
              maxNDiff=max(maxNDiff,1.-dot(N,N2));
            }
          }
        }
        float depthEdge=smoothstep(.55,2.1,maxStep);
        float normalEdge=smoothstep(.12,.45,maxNDiff);
        float verticality=1.-abs(dot(N,uBioUp));
        float climbBoost=1.+.55*smoothstep(.30,.85,verticality);
        float edgeStr=clamp(max(depthEdge,normalEdge*.95)*climbBoost,0.,1.35);
        float neuralMod=.72+.44*mix(n1,n2,.38);
        vec3 contourGlow=vec3(1.12,.76,.34)*(edgeStr*trail*waveMask*neuralMod*.68);
        vec3 rippleGlow=vec3(.36,.74,.96)*(.16*leadRipple*waveMask*(.60+.40*verticality)*(.8+.4*n2));
        lit+=contourGlow+rippleGlow;
      }
    }
  }

  // Subtle warm-gold photobleach dazzle wash on sudden bright exposure.
  if(dazzle>1e-3){
    float centerGlow=1.-.35*clamp(r2,0.,1.);
    lit=mix(lit,lit*1.18+vec3(1.12,.94,.68)*(.42*centerGlow),dazzle*.55);
  }

  vec3 bioDisp=display(lit);
  bioDisp=clamp(bioDisp+rcasDelta*(1.-darkMask*adapt),0.,1.);
  // Subtle organic triangular blue-noise rod-photon grain in darkest tones.
  float rodGrain=adapt*(1.-smoothstep(.05,.42,luminance(bioDisp)));
  vec3 grainDelta=tri/255.+mix(vec3(tri.r),tri,.25)*(rodGrain*.014);
  color=vec4(bioDisp+grainDelta,1);
}
)GLSL";

struct PostTuning {
  // Temporal resolve: history length at rest and in motion, and the falloff
  // of the Gaussian that reconstructs the current frame. 4.5 is a third of a
  // pixel wide: tighter than the usual Blackman-Harris fit and less soft.
  float samplesAtRest = 16, samplesInMotion = 4, motionPixels = .25f,
        historySharpening = .75f, filterFalloff = 4.5f;
  // Exposure: the histogram bins span these stops of scene luminance.
  float meterFloor = -10, meterCeiling = 6;
  // Metering fades in between these stops: sunlit rock sits near -3, cave
  // walls near -6 and the night side below -8.
  float meterFrom = -8, meterTo = -6;
  float highlightAt = .97f, highlightCeiling = 1.6f;
  // Half adaptation around a daylight reference. The ceiling is kept low so
  // night stays dark: caves open up by about a stop, unlit ground does not.
  float reference = -2.84f, adaptation = .5f, referenceEV = .2f, darkEV = 1;
  float minEV = -1, maxEV = 1.25f;
  float secondsToBrighten = 1.2f, secondsToDarken = .6f;
  float fixedExposure = 1.15f;
  // The knee starts at black, so light enters the bloom progressively and
  // only the brightest surfaces contribute in full.
  float bloomThreshold = .5f, bloomKnee = .5f, bloomScatter = .65f,
        bloomStrength = .1f;
  float contrast = 1.3f, saturation = 1.2f, sharpening = .7f,
        vignette = .065f;
};

class PlanetPostPipeline {
  struct Level {
    GLuint texture = 0, framebuffer = 0;
    int width = 0, height = 0;
  };
  screen_light::Lighting<Program> screenLight;
  Program temporal{postTriangle, temporalFragment.c_str()},
      bloomDown{postTriangle, bloomDownFragment.c_str()},
      bloomUp{postTriangle, bloomUpFragment},
      display{postTriangle, displayFragment.c_str()},
      upscale{postTriangle, upscaleFragment},
      meterBins{meterBinsCompute.c_str()}, meterAverage{meterAverageCompute},
      macroFocus{macroFocusCompute};
  std::unique_ptr<Program> dofGather, dofSmooth, legacyMacroDof;
  std::unique_ptr<Program> dofPrepareProg, dofReachProg, dofSpreadProg,
      dofGatherProg, dofSmoothProg, dofComposeProg;
  GLuint triangle = 0, historyTexture[2]{}, historyFramebuffer[2]{},
         displayColor = 0, displayFbo = 0,
         dofTexture[2]{}, dofFramebuffer[2]{},
         dofPrepared = 0, dofTileReach = 0, dofTileSpread = 0,
         dofBack[2]{}, dofFront[2]{},
         macroDofTexture = 0, macroDofBuffer = 0,
         exposureTexture = 0, meterBuffer = 0, noiseTexture = 0;
  int dofWidth = 0, dofHeight = 0;
  int thinDofW = 0, thinDofH = 0, thinHalfW = 0, thinHalfH = 0,
      thinTileW = 0, thinTileH = 0;
  std::array<Level, 6> bloom{};
  int width = 0, height = 0, latest = 0, bloomLevels = 0;
  uint64_t sequence = 0;
  bool pendingReset = true, historyValid = false, foregroundActive = false;
  GLuint foregroundDepth = 0;
  float jitter[2]{};
  Axis pastEye{0, radius, 0};
  V3 pastForward{0, 0, 1}, pastRight{1, 0, 0}, pastUp{0, 1, 0};
  float pastFov = 1, pastAspect = 1;
  double pastTime = 0;
  static constexpr int stages = 6;
  GLuint clock[stages + 1]{};
  static constexpr int dofProfSlots = 4;
  GLuint dofProfBegin[dofProfSlots]{}, dofProfEnd[dofProfSlots]{};
  bool dofProfPending[dofProfSlots]{};
  int dofProfWrite = 0, dofProfRead = 0;
  std::vector<double> dofProfSamplesMs;

  static bool envEnabled(const char *name) {
    const char *v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
  }

  static GLuint target(GLenum format, int w, int h, GLint filter) {
    GLuint id;
    glCreateTextures(GL_TEXTURE_2D, 1, &id);
    glTextureStorage2D(id, 1, format, w, h);
    glTextureParameteri(id, GL_TEXTURE_MIN_FILTER, filter);
    glTextureParameteri(id, GL_TEXTURE_MAG_FILTER, filter);
    glTextureParameteri(id, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTextureParameteri(id, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return id;
  }
  static GLuint framebuffer(GLuint color, GLuint depth = 0) {
    GLuint id;
    glCreateFramebuffers(1, &id);
    glNamedFramebufferTexture(id, GL_COLOR_ATTACHMENT0, color, 0);
    if (depth)
      glNamedFramebufferTexture(id, GL_DEPTH_ATTACHMENT, depth, 0);
    if (glCheckNamedFramebufferStatus(id, GL_FRAMEBUFFER) !=
        GL_FRAMEBUFFER_COMPLETE)
      throw std::runtime_error("Planet framebuffer incomplete");
    return id;
  }
  void releaseDof() {
    glDeleteFramebuffers(2, dofFramebuffer);
    glDeleteTextures(2, dofTexture);
    dofFramebuffer[0] = dofFramebuffer[1] = 0;
    dofTexture[0] = dofTexture[1] = 0;
    dofWidth = dofHeight = 0;
  }
  void ensureDof(int w, int h) {
    if (!dofGather) {
      dofGather = std::make_unique<Program>(postTriangle, dofGatherFragment.c_str());
      dofSmooth = std::make_unique<Program>(postTriangle, dofSmoothFragment.c_str());
    }
    if (dofWidth != w || dofHeight != h || !dofTexture[0]) {
      releaseDof();
      for (int i = 0; i < 2; ++i) {
        dofTexture[i] = target(GL_RGBA16F, w, h, GL_LINEAR);
        dofFramebuffer[i] = framebuffer(dofTexture[i]);
      }
      dofWidth = w;
      dofHeight = h;
    }
  }
  void releaseThinLensDof() {
    glDeleteTextures(1, &dofPrepared);
    glDeleteTextures(1, &dofTileReach);
    glDeleteTextures(1, &dofTileSpread);
    glDeleteTextures(2, dofBack);
    glDeleteTextures(2, dofFront);
    dofPrepared = dofTileReach = dofTileSpread = 0;
    dofBack[0] = dofBack[1] = 0;
    dofFront[0] = dofFront[1] = 0;
    thinDofW = thinDofH = thinHalfW = thinHalfH = thinTileW = thinTileH = 0;
  }
  void ensureThinLensDof(int w, int h) {
    if (!dofPrepareProg) {
      dofPrepareProg = std::make_unique<Program>(dofPrepareCompute.c_str());
      dofReachProg = std::make_unique<Program>(dofReachCompute);
      dofSpreadProg = std::make_unique<Program>(dofSpreadCompute);
      dofGatherProg = std::make_unique<Program>(dofGatherCompute);
      dofSmoothProg = std::make_unique<Program>(dofSmoothCompute);
      dofComposeProg = std::make_unique<Program>(dofComposeCompute.c_str());
    }
    if (thinDofW != w || thinDofH != h || !dofPrepared) {
      releaseThinLensDof();
      thinDofW = w;
      thinDofH = h;
      thinHalfW = (w + 1) / 2;
      thinHalfH = (h + 1) / 2;
      thinTileW = (thinHalfW + kThinLensTileSize - 1) / kThinLensTileSize;
      thinTileH = (thinHalfH + kThinLensTileSize - 1) / kThinLensTileSize;
      dofPrepared = target(GL_RGBA16F, thinHalfW, thinHalfH, GL_LINEAR);
      dofTileReach = target(GL_R16F, thinTileW, thinTileH, GL_NEAREST);
      dofTileSpread = target(GL_R16F, thinTileW, thinTileH, GL_NEAREST);
      for (int i = 0; i < 2; ++i) {
        dofBack[i] = target(GL_RGBA16F, thinHalfW, thinHalfH, GL_LINEAR);
        dofFront[i] = target(GL_RGBA16F, thinHalfW, thinHalfH, GL_LINEAR);
      }
    }
  }
  void runThinLensDof(int w, int h, float nearZ, GLuint srcColor, GLuint outTex,
                      bool indirectMacro, const std::array<float, 4> &photoDof) {
    ensureThinLensDof(w, h);
    const int dofMode = indirectMacro ? 1 : 0;
    const GLuint fullGx = GLuint((w + 7) / 8);
    const GLuint fullGy = GLuint((h + 7) / 8);
    const GLuint halfGx = GLuint((thinHalfW + 7) / 8);
    const GLuint halfGy = GLuint((thinHalfH + 7) / 8);
    const GLuint spreadGx = GLuint((thinTileW + 7) / 8);
    const GLuint spreadGy = GLuint((thinTileH + 7) / 8);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, macroDofBuffer);
    if (indirectMacro)
      glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, macroDofBuffer);

    auto dispatch = [&](GLintptr indirectOffset, GLuint gx, GLuint gy) {
      if (indirectMacro)
        glDispatchComputeIndirect(indirectOffset);
      else
        glDispatchCompute(gx, gy, 1u);
    };

    // Stage 1: prepare (half-res 2x2 nearest-CoC weighted downsample)
    dofPrepareProg->use();
    glBindTextureUnit(0, srcColor);
    glBindTextureUnit(1, sceneDepth);
    glBindImageTexture(0, dofPrepared, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    dofPrepareProg->set("nearZ", nearZ);
    glUniform2i(dofPrepareProg->loc("fullSize"), w, h);
    glUniform2i(dofPrepareProg->loc("halfSize"), thinHalfW, thinHalfH);
    dofPrepareProg->set("uDofMode", dofMode);
    dofPrepareProg->set("uPhotoDof", photoDof[0], photoDof[1], photoDof[2], photoDof[3]);
    dispatch(GLintptr(32), halfGx, halfGy);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);

    // Stage 2a: reach (exact max foreground CoC per 8x8 half-res tile)
    dofReachProg->use();
    glBindTextureUnit(0, dofPrepared);
    glBindImageTexture(0, dofTileReach, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R16F);
    glUniform2i(dofReachProg->loc("halfSize"), thinHalfW, thinHalfH);
    dispatch(GLintptr(48), GLuint(thinTileW), GLuint(thinTileH));
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);

    // Stage 2b: spread ([-D, D] neighbor tile foreground reach dilation)
    dofSpreadProg->use();
    glBindTextureUnit(0, dofTileReach);
    glBindImageTexture(0, dofTileSpread, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R16F);
    glUniform2i(dofSpreadProg->loc("tileSize"), thinTileW, thinTileH);
    dofSpreadProg->set("uDofMode", dofMode);
    dofSpreadProg->set("uPhotoDof", photoDof[0], photoDof[1], photoDof[2], photoDof[3]);
    dispatch(GLintptr(64), spreadGx, spreadGy);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);

    // Stage 3: gather (half-res exact 21-texel inner disc + golden-angle outer ring, 3-layer)
    dofGatherProg->use();
    glBindTextureUnit(0, dofPrepared);
    glBindTextureUnit(1, dofTileSpread);
    glBindTextureUnit(2, noiseTexture);
    glBindImageTexture(0, dofBack[0], 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    glBindImageTexture(1, dofFront[0], 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    glUniform2i(dofGatherProg->loc("halfSize"), thinHalfW, thinHalfH);
    glUniform2i(dofGatherProg->loc("tileSize"), thinTileW, thinTileH);
    dofGatherProg->set("uDofMode", dofMode);
    dofGatherProg->set("uPhotoDof", photoDof[0], photoDof[1], photoDof[2], photoDof[3]);
    dispatch(GLintptr(32), halfGx, halfGy);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);

    // Stage 4: smooth (half-res 3x3 CoC-aware tent on back + 3x3 tent on front)
    dofSmoothProg->use();
    glBindTextureUnit(0, dofBack[0]);
    glBindTextureUnit(1, dofFront[0]);
    glBindImageTexture(0, dofBack[1], 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    glBindImageTexture(1, dofFront[1], 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    glUniform2i(dofSmoothProg->loc("halfSize"), thinHalfW, thinHalfH);
    dispatch(GLintptr(32), halfGx, halfGy);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);

    // Stage 5: compose (full-res depth/CoC-aware 2x2 back upsample + premultiplied front over)
    dofComposeProg->use();
    glBindTextureUnit(0, srcColor);
    glBindTextureUnit(1, sceneDepth);
    glBindTextureUnit(2, dofBack[1]);
    glBindTextureUnit(3, dofFront[1]);
    glBindImageTexture(0, outTex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    dofComposeProg->set("nearZ", nearZ);
    glUniform2i(dofComposeProg->loc("fullSize"), w, h);
    glUniform2i(dofComposeProg->loc("halfSize"), thinHalfW, thinHalfH);
    dofComposeProg->set("uDofMode", dofMode);
    dofComposeProg->set("uPhotoDof", photoDof[0], photoDof[1], photoDof[2], photoDof[3]);
    dispatch(GLintptr(0), fullGx, fullGy);

    if (indirectMacro)
      glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, 0);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                    GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                    GL_SHADER_STORAGE_BARRIER_BIT);
  }
  void harvestDofProfile(bool flushAll) {
    if (!dofProfile)
      return;
    while (dofProfRead < dofProfWrite) {
      int slot = dofProfRead % dofProfSlots;
      if (!dofProfPending[slot]) {
        ++dofProfRead;
        continue;
      }
      if (!flushAll) {
        GLuint avail = GL_FALSE;
        glGetQueryObjectuiv(dofProfEnd[slot], GL_QUERY_RESULT_AVAILABLE, &avail);
        if (avail == GL_FALSE)
          break;
      }
      GLuint64 t0 = 0, t1 = 0;
      glGetQueryObjectui64v(dofProfBegin[slot], GL_QUERY_RESULT, &t0);
      glGetQueryObjectui64v(dofProfEnd[slot], GL_QUERY_RESULT, &t1);
      if (t1 >= t0)
        dofProfSamplesMs.push_back(double(t1 - t0) * 1e-6);
      dofProfPending[slot] = false;
      ++dofProfRead;
    }
  }
  void release() {
    glDeleteFramebuffers(1, &sceneFbo);
    glDeleteFramebuffers(1, &hdrFbo);
    glDeleteFramebuffers(2, historyFramebuffer);
    glDeleteFramebuffers(1, &displayFbo);
    displayFbo = 0;
    releaseDof();
    releaseThinLensDof();
    glDeleteTextures(1, &sceneColor);
    glDeleteTextures(1, &sceneDepth);
    glDeleteTextures(1, &sceneAlbedo);
    glDeleteTextures(1, &sceneNormal);
    glDeleteTextures(1, &foregroundDepth);
    foregroundDepth = 0;
    glDeleteTextures(1, &hdrColor);
    glDeleteTextures(2, historyTexture);
    glDeleteTextures(1, &displayColor);
    displayColor = 0;
    glDeleteTextures(1, &macroDofTexture);
    macroDofTexture = 0;
    for (auto &level : bloom) {
      glDeleteFramebuffers(1, &level.framebuffer);
      glDeleteTextures(1, &level.texture);
      level = {};
    }
  }
  void ensureDisplayTarget() {
    if (!displayColor) {
      displayColor = target(GL_RGBA8, width, height, GL_LINEAR);
      displayFbo = framebuffer(displayColor);
    }
  }
  void resize(int w, int h) {
    if (w == width && h == height)
      return;
    release();
    width = w;
    height = h;
    sceneColor = target(GL_RGBA16F, w, h, GL_NEAREST);
    sceneDepth = target(GL_DEPTH_COMPONENT32F, w, h, GL_NEAREST);
    hdrColor = target(GL_RGBA16F, w, h, GL_NEAREST);
    sceneFbo = framebuffer(sceneColor, sceneDepth);
    sceneAlbedo = target(gbuffer::albedoFormat, w, h, GL_NEAREST);
    sceneNormal = target(gbuffer::normalFormat, w, h, GL_NEAREST);
    glNamedFramebufferTexture(sceneFbo, GL_COLOR_ATTACHMENT2, sceneAlbedo, 0);
    glNamedFramebufferTexture(sceneFbo, GL_COLOR_ATTACHMENT3, sceneNormal, 0);
    hdrFbo = framebuffer(hdrColor);
    for (int i = 0; i < 2; ++i) {
      historyTexture[i] = target(GL_RGBA16F, w, h, GL_LINEAR);
      historyFramebuffer[i] = framebuffer(historyTexture[i]);
    }
    macroDofTexture = target(GL_RGBA16F, w, h, GL_LINEAR);
    bloomLevels = 0;
    for (auto &level : bloom) {
      if (std::min(w, h) < 4)
        break;
      w = (w + 1) / 2;
      h = (h + 1) / 2;
      level = {target(GL_RGBA16F, w, h, GL_LINEAR), 0, w, h};
      level.framebuffer = framebuffer(level.texture);
      ++bloomLevels;
    }
    pendingReset = true;
    historyValid = false;
  }
  void mark(int stage) {
    if (profile)
      glQueryCounter(clock[stage], GL_TIMESTAMP);
  }
  void pass() { glDrawArrays(GL_TRIANGLES, 0, 3); }

public:
  // Debug switches for the interactive viewer.
  bool temporalOn = true, bloomOn = true, autoExposureOn = true;
  bool gtaoOn = std::getenv("OUTCROP_NO_GTAO") == nullptr;
  bool contactShadowsOn = std::getenv("OUTCROP_NO_CONTACT_SHADOWS") == nullptr;
  bool ssgiOn = std::getenv("OUTCROP_NO_SSGI") == nullptr;
  bool ssrOn = std::getenv("OUTCROP_NO_SSR") == nullptr;
  bool macroDofOn = std::getenv("OUTCROP_NO_MICRO_DETAIL") == nullptr;
  bool legacyDof = envEnabled("OUTCROP_LEGACY_DOF");
  bool dofProfile = envEnabled("OUTCROP_DOF_PROFILE");
  // Records a GPU timestamp after each stage of the frame.
  bool profile = false;
  PostTuning tuning;
  // Beyond this radius a sightline that misses the planet shows only stars.
  float skyShellKm = world.radiusKm + world.airTopKm;
  // Phase targets. Geometry writes radiance and reversed depth to sceneFbo.
  // Atmosphere and weather read both and write linear radiance to hdrFbo,
  // leaving alpha at one except under blended streaks such as rain.
  GLuint sceneFbo = 0, hdrFbo = 0, sceneColor = 0, sceneDepth = 0, hdrColor = 0;
  GLuint sceneAlbedo = 0, sceneNormal = 0;
  GLuint outputFbo = 0;

  PlanetPostPipeline() {
    if (!GLEW_VERSION_4_6)
      throw std::runtime_error("The planet renderer needs OpenGL 4.6");
    glGenVertexArrays(1, &triangle);
    glGenQueries(stages + 1, clock);
    if (dofProfile) {
      glGenQueries(dofProfSlots, dofProfBegin);
      glGenQueries(dofProfSlots, dofProfEnd);
    }
    if (const char *fixedExp = std::getenv("OUTCROP_FIXED_EXPOSURE")) {
      float v = std::strtof(fixedExp, nullptr);
      if (std::isfinite(v) && v > 0.f) {
        autoExposureOn = false;
        tuning.fixedExposure = std::clamp(v, 0.01f, 64.f);
      }
    }
    exposureTexture = target(GL_R32F, 1, 1, GL_NEAREST);
    glClearTexImage(exposureTexture, 0, GL_RED, GL_FLOAT,
                    &tuning.fixedExposure);
    glCreateBuffers(1, &meterBuffer);
    glNamedBufferData(meterBuffer, 64 * sizeof(GLuint) + 4 * sizeof(float),
                      nullptr, GL_DYNAMIC_COPY);
    glClearNamedBufferData(meterBuffer, GL_R32UI, GL_RED_INTEGER,
                           GL_UNSIGNED_INT, nullptr);
    glCreateBuffers(1, &macroDofBuffer);
    const std::array<uint32_t, 20> macroInit{};
    glNamedBufferData(macroDofBuffer, GLsizeiptr(macroInit.size() * sizeof(uint32_t)),
                      macroInit.data(), GL_DYNAMIC_COPY);
    auto noise = blueNoiseTile(64);
    glCreateTextures(GL_TEXTURE_2D, 1, &noiseTexture);
    glTextureStorage2D(noiseTexture, 1, GL_R16, 64, 64);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTextureSubImage2D(noiseTexture, 0, 0, 0, 64, 64, GL_RED,
                        GL_UNSIGNED_SHORT, noise.data());
    glTextureParameteri(noiseTexture, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTextureParameteri(noiseTexture, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  }
  PlanetPostPipeline(const PlanetPostPipeline &) = delete;
  ~PlanetPostPipeline() {
    if (dofProfile) {
      harvestDofProfile(true);
      if (!dofProfSamplesMs.empty()) {
        std::vector<double> s = dofProfSamplesMs;
        if (s.size() > 8)
          s.erase(s.begin(), s.begin() + 4); // drop cold warmup frames
        std::sort(s.begin(), s.end());
        double sum = 0.0;
        for (double v : s) sum += v;
        auto pct = [&](double p) {
          size_t idx = size_t(std::ceil(p * double(s.size())));
          if (idx > 0) --idx;
          return s[std::min(idx, s.size() - 1)];
        };
        std::fprintf(stderr,
                     "dof_profile: mode=%s samples=%zu min=%.4f mean=%.4f p50=%.4f p95=%.4f max=%.4f ms\n",
                     legacyDof ? "legacy" : "thin_lens", s.size(), s.front(),
                     sum / double(s.size()), pct(0.50), pct(0.95), s.back());
      }
      glDeleteQueries(dofProfSlots, dofProfBegin);
      glDeleteQueries(dofProfSlots, dofProfEnd);
    }
    release();
    glDeleteTextures(1, &exposureTexture);
    glDeleteTextures(1, &noiseTexture);
    glDeleteBuffers(1, &meterBuffer);
    glDeleteBuffers(1, &macroDofBuffer);
    glDeleteQueries(stages + 1, clock);
    glDeleteVertexArrays(1, &triangle);
  }

  // The next frame starts a fresh history, renders without jitter and meters
  // its exposure in one step. Call after a camera cut.
  void resetHistory() { pendingReset = true; }
  int renderWidth() const noexcept { return width; }
  int renderHeight() const noexcept { return height; }

  // Phase 1: size the targets and give the frame its index and subpixel
  // offset. Sixteen Halton (2,3) points cover the pixel between resets.
  void beginFrame(RenderFrame &frame, int w, int h) {
    resize(w, h);
    if (pendingReset)
      sequence = 0;
    frame.frameIndex = sequence;
    frame.historyReset = pendingReset;
    frame.reversedZ = true;
    jitter[0] = jitter[1] = 0;
    if (temporalOn && sequence) {
      uint32_t point = uint32_t((sequence - 1) % 16) + 1;
      jitter[0] = radicalInverse(point, 2) - .5f;
      jitter[1] = radicalInverse(point, 3) - .5f;
    }
    frame.jitterX = 2 * jitter[0] / w;
    frame.jitterY = 2 * jitter[1] / h;
    mark(0);
  }

  // Phase 2: reversed depth keeps float precision even at the horizon. Near
  // maps to one, the far plane sits at infinity and clears to zero.
  bool prepareForeground(bool present, bool heroShadows = false) {
    foregroundActive = present && (temporalOn || (contactShadowsOn && heroShadows));
    if (foregroundActive) {
      if (!foregroundDepth) {
        foregroundDepth = target(GL_R32F, width, height, GL_NEAREST);
      }
      // The previous ocean pass may have detached its temporary face mask.
      glNamedFramebufferTexture(sceneFbo, GL_COLOR_ATTACHMENT1, foregroundDepth, 0);
      const float empty = 0.f;
      glClearTexImage(foregroundDepth, 0, GL_RED, GL_FLOAT, &empty);
    }
    return foregroundActive;
  }

  void beginScene() {
    glBindFramebuffer(GL_FRAMEBUFFER, sceneFbo);
    glViewport(0, 0, width, height);
    glClipControl(GL_LOWER_LEFT, GL_ZERO_TO_ONE);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_GREATER);
    glDepthMask(GL_TRUE);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDisable(GL_SCISSOR_TEST);
    gbuffer::drawTargets(true);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glClearColor(0, 0, 0, 0);
    glClearDepth(0.);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  }
  // Other scenes share this context and expect the conventional depth range.
  static void endScene() {
    glClipControl(GL_LOWER_LEFT, GL_NEGATIVE_ONE_TO_ONE);
    glDepthFunc(GL_LESS);
    glClearDepth(1.);
  }

  void illuminateScene(const RenderFrame &frame, float altitude, float clearance,
                       const SkyProbeBindings &sky, bool heroShadows = false,
                       const canopy::Bindings &forest = {},
                       const screen_light::SpecularProbe &probe = {}) {
    screenLight.apply(width, height, sceneDepth, sceneColor, sceneAlbedo, sceneNormal, noiseTexture, frame,
                      altitude, clearance, sky, pastRight, pastUp, pastForward,
                      pastEye, pastFov, pastAspect, temporalOn, gtaoOn,
                      contactShadowsOn, ssgiOn, heroShadows && foregroundActive ? foregroundDepth : 0, forest,
                      ssrOn, probe);
  }

  // Phase 3.
  void beginHdr() {
    mark(1);
    glBindFramebuffer(GL_FRAMEBUFFER, hdrFbo);
    glViewport(0, 0, width, height);
  }

  // Phase 4: temporal resolve, exposure, optional gated Photo DoF, bloom and display.
  // `outW, outH` are the final output window dimensions; internal passes run at
  // the scaled scene size (`width, height`), then cleanly upscale to `outW, outH`.
  void resolveToScreen(int outW, int outH, const RenderFrame &frame, double dt,
                       GLuint mask = 0, GLuint oldMask = 0,
                       const NightVisionRender *nightVision = nullptr,
                       const PhotoPostParams *photo = nullptr) {
    mark(2);
    const int w = width, h = height;
    const auto &t = tuning;
    float eyeDepth = float(radius - std::sqrt(inner(frame.eyeD, frame.eyeD)));
    float abyss = mask ? geology::ease(120.f, 200.f, eyeDepth) : 0.f;
    float evCap = geology::mix(t.maxEV, -.18f, abyss);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_FRAMEBUFFER_SRGB);
    glBindVertexArray(triangle);
    glViewport(0, 0, w, h);

    float tanY = std::tan(frame.fov * .5f), tanX = tanY * frame.aspect;
    float pastTanY = std::tan(pastFov * .5f), pastTanX = pastTanY * pastAspect;
    bool reuse = temporalOn && historyValid && !frame.historyReset;
    V3 eyeDelta = reuse ? (frame.eyeD - pastEye).render() : V3{};
    // A sample rendered at pixel centre c came from c - jitter in the
    // unjittered image. Weight the neighbourhood by distance to this pixel.
    float weights[9]{}, total = 0;
    for (int j = -1, k = 0; j <= 1; ++j)
      for (int i = -1; i <= 1; ++i, ++k) {
        float x = i - jitter[0], y = j - jitter[1];
        weights[k] = temporalOn ? std::exp(-t.filterFalloff * (x * x + y * y))
                                : float(k == 4);
        total += weights[k];
      }
    for (float &weight : weights)
      weight /= total;
    // Sky history is exact only while the eye stays in place and the weather
    // barely advances: a turning view has no parallax. Any step of the eye
    // can uncover sky from behind nearby rock, and that history must clip.
    double pause =
        std::clamp((std::abs(frame.time - pastTime) - .03) / .17, 0., 1.);
    float skyRigid = dot(eyeDelta, eyeDelta) > 0
                         ? 0.f
                         : float(1 - pause * pause * (3 - 2 * pause));

    int next = 1 - latest;
    std::optional<gpu_prof::GpuProfiler::Detail> stage;
    stage.emplace("post.temporal");
    glBindFramebuffer(GL_FRAMEBUFFER, historyFramebuffer[next]);
    temporal.use();
    temporal.set("hasForeground", int(foregroundActive));
    glBindTextureUnit(3, foregroundActive ? foregroundDepth : 0);
    temporal.set("currentMedium", int(mask != 0));
    temporal.set("previousMedium", int(oldMask != 0));
    glBindTextureUnit(20, mask);
    glBindTextureUnit(21, oldMask);
    glBindTextureUnit(0, hdrColor);
    glBindTextureUnit(1, sceneDepth);
    glBindTextureUnit(2, historyTexture[latest]);
    temporal.set("pixel", 1.f / w, 1.f / h);
    temporal.set("viewForward", frame.forward);
    temporal.set("viewRight", frame.right * tanX);
    temporal.set("viewUp", frame.up * tanY);
    temporal.set("pastForward", pastForward);
    temporal.set("pastRight", pastRight);
    temporal.set("pastUp", pastUp);
    temporal.set("pastScale", 1 / pastTanX, 1 / pastTanY);
    temporal.set("eyeDelta", eyeDelta);
    temporal.set("nearZ", frame.nearZ);
    temporal.set("historyValid", float(reuse));
    temporal.set("skyRigid", skyRigid);
    temporal.set("sampleLimit", t.samplesAtRest, t.samplesInMotion,
                 t.motionPixels, t.historySharpening);
    glUniform1fv(temporal.loc("tapWeight[0]"), 9, weights);
    temporal.set("shell", frame.eye.x * .001f, frame.eye.y * .001f,
                 frame.eye.z * .001f, skyShellKm);
    pass();
    latest = next;
    mark(3);
    stage.emplace("post.exposure");

    if (autoExposureOn) {
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, meterBuffer);
      float binsPerStop = 63 / (t.meterCeiling - t.meterFloor);
      meterBins.use();
      glBindTextureUnit(0, historyTexture[latest]);
      meterBins.set("logRange", t.meterFloor, binsPerStop);
      glDispatchCompute((w / 2 + 16) / 16, (h / 2 + 16) / 16, 1);
      glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
      meterAverage.use();
      glBindImageTexture(0, exposureTexture, 0, GL_FALSE, 0, GL_READ_WRITE,
                         GL_R32F);
      meterAverage.set("logRange", t.meterFloor, binsPerStop);
      meterAverage.set("window", t.meterFrom, t.meterTo, t.highlightAt,
                       t.highlightCeiling);
      meterAverage.set("response", t.reference, t.adaptation, t.referenceEV,
                       t.darkEV);
      // EV here is log2(gain). Limit gain as daylight vanishes.
      meterAverage.set("evRange", V3{t.minEV, evCap, abyss});
      meterAverage.set("pace",
                       V3{frame.historyReset ? -1.f : float(dt),
                          t.secondsToBrighten, t.secondsToDarken});
      glDispatchCompute(1, 1, 1);
      glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                      GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                      GL_SHADER_STORAGE_BARRIER_BIT);
    } else {
      float gain = abyss > 0.f ? std::min(t.fixedExposure, std::exp2(evCap)) : t.fixedExposure;
      glClearTexImage(exposureTexture, 0, GL_RED, GL_FLOAT, &gain);
    }
    mark(4);
    stage.emplace("post.dof");

    const float photoGain =
        (photo && std::abs(photo->exposureBiasEV) > 1e-4f)
            ? std::exp2(std::clamp(photo->exposureBiasEV, -2.f, 2.f))
            : 1.f;
    const bool runDof = photo && photo->dofEnabled;
    const bool runMacroDof = !runDof && macroDofOn && (mask == 0);
    GLuint colorSource = historyTexture[latest];
    int dofProfSlot = -1;
    if (dofProfile && (runDof || (runMacroDof && macroDofTexture))) {
      harvestDofProfile(false);
      if (dofProfWrite - dofProfRead >= dofProfSlots)
        harvestDofProfile(true);
      dofProfSlot = dofProfWrite % dofProfSlots;
      glQueryCounter(dofProfBegin[dofProfSlot], GL_TIMESTAMP);
    }
    if (runDof) {
      const float maxRadiusPx =
          std::clamp(photo->maxBokehPx, 2.f, 28.f) * (float(h) / 1080.f);
      if (legacyDof) {
        ensureDof(w, h);
        glBindFramebuffer(GL_FRAMEBUFFER, dofFramebuffer[0]);
        glViewport(0, 0, w, h);
        dofGather->use();
        glBindTextureUnit(0, historyTexture[latest]);
        glBindTextureUnit(1, sceneDepth);
        glBindTextureUnit(2, noiseTexture);
        dofGather->set("uDof",
                       std::clamp(photo->focusDistanceM, .5f, 5000.f),
                       std::clamp(photo->focalLengthMm, 24.f, 135.f),
                       std::clamp(photo->fStop, 1.4f, 16.f), maxRadiusPx);
        dofGather->set("uDofDepth", frame.nearZ, float(h));
        dofGather->set("pixel", 1.f / w, 1.f / h);
        pass();

        glBindFramebuffer(GL_FRAMEBUFFER, dofFramebuffer[1]);
        glViewport(0, 0, w, h);
        dofSmooth->use();
        glBindTextureUnit(0, dofTexture[0]);
        pass();
        colorSource = dofTexture[1];
      } else if (macroDofTexture) {
        const std::array<float, 4> photoDof{
            std::clamp(photo->focusDistanceM, .5f, 5000.f),
            std::clamp(photo->focalLengthMm, 24.f, 135.f),
            std::clamp(photo->fStop, 1.4f, 16.f),
            0.5f * maxRadiusPx,
        };
        runThinLensDof(w, h, frame.nearZ, historyTexture[latest],
                       macroDofTexture, false, photoDof);
        colorSource = macroDofTexture;
      }
    }
    if (runMacroDof && macroDofTexture) {
      macroFocus.use();
      glBindTextureUnit(0, sceneDepth);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, macroDofBuffer);
      macroFocus.set("nearZ", frame.nearZ);
      glUniform2i(macroFocus.loc("targetSize"), w, h);
      macroFocus.set("paceReset", float(dt), frame.historyReset ? 1.f : 0.f);
      macroFocus.set("enabled", 1);
      glDispatchCompute(1, 1, 1);
      glMemoryBarrier(GL_COMMAND_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);

      if (legacyDof) {
        if (!legacyMacroDof)
          legacyMacroDof = std::make_unique<Program>(macroDofCompute.c_str());
        legacyMacroDof->use();
        glBindTextureUnit(0, colorSource);
        glBindTextureUnit(1, sceneDepth);
        glBindTextureUnit(2, noiseTexture);
        glBindImageTexture(0, macroDofTexture, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                           GL_RGBA16F);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, macroDofBuffer);
        legacyMacroDof->set("nearZ", frame.nearZ);
        glUniform2i(legacyMacroDof->loc("targetSize"), w, h);
        glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, macroDofBuffer);
        glDispatchComputeIndirect(0);
        glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, 0);
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                        GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                        GL_SHADER_STORAGE_BARRIER_BIT);
      } else {
        runThinLensDof(w, h, frame.nearZ, colorSource, macroDofTexture, true,
                       std::array<float, 4>{});
      }
    }
    if (dofProfSlot >= 0) {
      glQueryCounter(dofProfEnd[dofProfSlot], GL_TIMESTAMP);
      dofProfPending[dofProfSlot] = true;
      ++dofProfWrite;
    }

    stage.emplace("post.bloom");
    if (bloomOn && bloomLevels) {
      bloomDown.use();
      bloomDown.set("photoGain", photoGain);
      glBindTextureUnit(1, exposureTexture);
      for (int i = 0; i < bloomLevels; ++i) {
        glBindFramebuffer(GL_FRAMEBUFFER, bloom[i].framebuffer);
        glViewport(0, 0, bloom[i].width, bloom[i].height);
        glBindTextureUnit(0, i ? bloom[i - 1].texture : colorSource);
        bloomDown.set("texel", 1.f / (i ? bloom[i - 1].width : w),
                      1.f / (i ? bloom[i - 1].height : h));
        bloomDown.set("prefilter",
                      V3{t.bloomThreshold*(1.f-.66f*abyss), t.bloomKnee*(1.f-.7f*abyss), float(i == 0)});
        pass();
      }
      // Each wider level is blended into the next sharper one, so the sum
      // keeps the energy of the light that entered it.
      glEnable(GL_BLEND);
      glBlendColor(0, 0, 0, t.bloomScatter);
      glBlendFunc(GL_CONSTANT_ALPHA, GL_ONE_MINUS_CONSTANT_ALPHA);
      bloomUp.use();
      for (int i = bloomLevels - 2; i >= 0; --i) {
        glBindFramebuffer(GL_FRAMEBUFFER, bloom[i].framebuffer);
        glViewport(0, 0, bloom[i].width, bloom[i].height);
        glBindTextureUnit(0, bloom[i + 1].texture);
        bloomUp.set("reach", 1.f / bloom[i + 1].width,
                    1.f / bloom[i + 1].height);
        pass();
      }
      glDisable(GL_BLEND);
    }
    mark(5);
    stage.emplace("post.display");

    const bool scaledOutput = (outW != w || outH != h);
    if (scaledOutput) {
      ensureDisplayTarget();
      glBindFramebuffer(GL_FRAMEBUFFER, displayFbo);
      glViewport(0, 0, w, h);
    } else {
      glBindFramebuffer(GL_FRAMEBUFFER, outputFbo);
      glViewport(0, 0, outW, outH);
    }
    display.use();
    glBindTextureUnit(0, colorSource);
    glBindTextureUnit(1, bloom[0].texture);
    glBindTextureUnit(2, exposureTexture);
    glBindTextureUnit(3, noiseTexture);
    glBindTextureUnit(4, sceneDepth);
    glBindTextureUnit(5, macroDofTexture ? macroDofTexture : colorSource);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, macroDofBuffer);
    display.set("look", t.contrast, t.saturation, t.sharpening, t.vignette);
    display.set("glow", bloomOn && bloomLevels ? t.bloomStrength : 0.f,
                frame.aspect);
    display.set("photoGain", photoGain);
    display.set("dofActive", int(runDof));
    display.set("macroDofActive", int(runMacroDof));
    if (nightVision) {
      display.set("uBioNV", nightVision->adaptation, nightVision->dazzle,
                  nightVision->pulseRadius, nightVision->pulseStrength);
      display.set("uBioOrigin", nightVision->pulseOriginFromEye.x,
                  nightVision->pulseOriginFromEye.y,
                  nightVision->pulseOriginFromEye.z, frame.nearZ);
      float upLen2 = dot(nightVision->planetUp, nightVision->planetUp);
      V3 bioUp = upLen2 > 1e-8f
                     ? nightVision->planetUp * (1.f / std::sqrt(upLen2))
                     : V3{0.f, 1.f, 0.f};
      display.set("uBioUp", bioUp);
    } else {
      display.set("uBioNV", 0.f, 0.f, -1.f, 0.f);
      display.set("uBioOrigin", 0.f, 0.f, 0.f, frame.nearZ);
      display.set("uBioUp", V3{0.f, 1.f, 0.f});
    }
    display.set("uBioForward", frame.forward);
    display.set("uBioRight", frame.right * tanX);
    display.set("uBioViewUp", frame.up * tanY);
    // Each frame shifts the tile by a different odd step.
    glUniform2i(display.loc("grain"), int(sequence * 29 % 64),
                int(sequence * 47 % 64));
    pass();
    if (scaledOutput) {
      glBindFramebuffer(GL_FRAMEBUFFER, outputFbo);
      glViewport(0, 0, outW, outH);
      upscale.use();
      glBindTextureUnit(0, displayColor);
      pass();
    }
    stage.reset();
    mark(6);
    glActiveTexture(GL_TEXTURE0);

    pastEye = frame.eyeD;
    pastForward = frame.forward;
    pastRight = frame.right;
    pastUp = frame.up;
    pastFov = frame.fov;
    pastAspect = frame.aspect;
    pastTime = frame.time;
    historyValid = temporalOn;
    pendingReset = false;
    ++sequence;
  }

  // Milliseconds for geometry, weather, temporal resolve, exposure, bloom
  // and display in the last profiled frame. Waits for the GPU.
  std::array<double, stages> stageMs() const {
    std::array<double, stages> ms{};
    GLuint64 before = 0;
    glGetQueryObjectui64v(clock[0], GL_QUERY_RESULT, &before);
    for (int i = 0; i < stages; ++i) {
      GLuint64 after = 0;
      glGetQueryObjectui64v(clock[i + 1], GL_QUERY_RESULT, &after);
      ms[i] = double(after - before) * 1e-6;
      before = after;
    }
    return ms;
  }
  // Metered average stops, target EV, adapted EV and the lit share of the
  // view. Waits for the GPU.
  std::array<float, 4> meterReport() const {
    std::array<float, 4> report{};
    glGetNamedBufferSubData(meterBuffer, 64 * sizeof(GLuint), sizeof(report),
                            report.data());
    return report;
  }
  GLuint resolvedTexture() const { return historyTexture[latest]; }
};

#endif // PLANET_POST_CPU_ONLY
} // namespace planet
