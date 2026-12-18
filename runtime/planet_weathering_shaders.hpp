#pragma once
#include "planet_shadows.hpp"
#include "planet_weathering_field.hpp"
#include <string>

namespace planet {
inline const std::string weatherCompute =
    "#version 460 core\nlayout(local_size_x=8,local_size_y=8) in;\n";
inline const std::string weatherClimateUV = R"GLSL(
vec2 weatherLatLon(vec3 up) {
  return vec2(atan(up.y,up.x)*.159154943+.5,asin(clamp(up.z,-1.,1.))*.318309886+.5);
}
)GLSL";

// Bare terrain uses the empty obstacle payload for sub-millimetre grades.
// Rounding every donor to 1/16 m would turn a shallow plane into a regular
// staircase of artificial sinks. Occupied columns keep their 12-bit top.
inline const std::string weatherColumnGLSL = R"GLSL(
float weatherBed(uint word){
  float fine=(word>>30)==0u?float((word>>18)&63u)/1024.:0.;
  return float(word&262143u)/16.-8192.+fine;
}
uint weatherObstacle(uint word){return (word>>30)==0u?0u:(word>>18)&4095u;}
)GLSL";

// One local, unwrapped window for horizon tracing. The resident outputs use
// world addresses. Neighbouring samples at opposite window edges never meet.
inline const std::string weatherHeightSource = weatherCompute + weatherColumnGLSL + R"GLSL(
layout(binding=0) uniform sampler2D depthMap;
layout(binding=1) uniform usampler2D kindMap;
layout(r32ui,binding=0) uniform uimage2DArray heights;
uniform ivec2 offset,extent,firstCell;
uniform int level,terrain;
uniform float datum;
void main(){
  ivec2 i=ivec2(gl_GlobalInvocationID.xy);if(any(greaterThanEqual(i,extent)))return;
  ivec2 pixel=offset+i;ivec3 p=ivec3((firstCell+pixel)&255,level);
  float depth=texelFetch(depthMap,pixel,0).r;
  float altitude=datum+(.5-depth)*8192.;
  if(terrain!=0){
    uint fine=uint(clamp(round((altitude+8192.)*1024.),0.,16777215.));
    imageStore(heights,p,uvec4((fine>>6)|((fine&63u)<<18)));
  }else if(depth<1.){
    float base=weatherBed(imageLoad(heights,p).x);
    uint land=uint(clamp(round((base+8192.)*16.),0.,262143.));
    uint h=uint(clamp(round((altitude-base)*8.),0.,4095.));
    uint kind=texelFetch(kindMap,pixel,0).r;
    imageStore(heights,p,uvec4(land|(h<<18)|(kind<<30)));
  }
}
)GLSL";
inline const std::string weatherGeometrySource =
    weatherCompute + farShadowGLSL + weatherColumnGLSL + R"GLSL(
layout(binding=0) uniform usampler2DArray heights;
layout(rgba8,binding=0) writeonly uniform image2DArray geometry;
layout(r16ui,binding=1) writeonly uniform uimage2D seeds;
uniform ivec2 firstCell;
uniform int level;
uniform vec2 wind,metres;
uniform vec3 faceN,faceU,faceV;
uniform float cell,datum;
uint column(ivec2 p){return texelFetch(heights,ivec3((firstCell+clamp(p,ivec2(0),ivec2(255)))&255,level),0).x;}
float ground(uint bits){return weatherBed(bits);}
float obstacle(uint bits){return float(weatherObstacle(bits))/8.;}
float top(ivec2 p) {
  uint bits=column(p);return ground(bits)+obstacle(bits)*((bits>>30)==2u?.4:1.);
}
shared float farSolar;
void main() {
  ivec2 p=ivec2(gl_GlobalInvocationID.xy);
  uint bits=column(p);
  float z=ground(bits),height=obstacle(bits);
  bool solid=height>.25;
  if(level==0) imageStore(seeds,p,uvec4(solid?min(uint(p.x+256*p.y),65534u):65535u));
  float winstral=-.05,enclosed=0.,occlusion=0.,topOcclusion=0.;
  for(int i=0;i<7;i++) {
    float d=exp2(float(i)); ivec2 o=ivec2(round(-wind*d/metres));
    winstral=max(winstral,(top(p+o)-z)/d);
  }
  for(int i=0;i<16;i++) {
    float a=float(i)*.392699082;vec2 dir=vec2(cos(a),sin(a));
    float horizon=0.,nearHorizon=0.,topHorizon=0.;
    for(int j=0;j<6;j++) {
      float d=(level==0?.75:6.)*exp2(float(j));
      ivec2 o=ivec2(round(dir*d/metres));
      if(any(notEqual(o,ivec2(0)))) {
        float rise=top(p+o)-z,invDistance=1./length(vec2(o)*metres);
        horizon=max(horizon,rise*invDistance);
        if(solid) topHorizon=max(topHorizon,(rise-height)*invDistance);
      }
      if(j==3) nearHorizon=horizon;
    }
    enclosed+=smoothstep(.40,.53,nearHorizon);
    occlusion+=1.-1./(1.+horizon*horizon);
    topOcclusion+=1.-1./(1.+topHorizon*topHorizon);
  }
  // The far-height cube has kilometre-scale texels. Share the four solar
  // rays across this workgroup; the local horizons above are per cell.
  if(gl_LocalInvocationIndex==0u){
    vec3 up=normalize(faceN+(faceU*(float(firstCell.x+p.x)+4.)+faceV*(float(firstCell.y+p.y)+4.))*cell/WORLD_RADIUS_M);
    float noon=atan(up.y,up.x),visible=0.,lightSum=0.;
    for(int k=0;k<4;k++){
      float angle=noon+(float(k)-1.5)*.785398;
      vec3 sun=normalize(vec3(cos(angle),sin(angle),-.225));
      float weight=max(0.,dot(sun,up));
      visible+=weight*farShadow(up,z,sun,800.);lightSum+=weight;
    }
    farSolar=lightSum>.001?visible/lightSum:0.;
  }
  barrier();
  float sky=1.-occlusion/16.,solar=farSolar;
  // A solid column intercepts direct rain at its top. Foliage transmits
  // part of it. The horizon measured from the roof is independent of both.
  if(solid) sky*=(bits>>30)==2u?.45:0.;
  imageStore(geometry,ivec3((firstCell+p)&255,level),vec4(smoothstep(-.05,.55,winstral),enclosed/16.,sky,solid?1.-topOcclusion/16.:solar));
}
)GLSL";

inline const std::string weatherJumpFloodSource = weatherCompute + R"GLSL(
layout(r16ui,binding=0) readonly uniform uimage2D src;
layout(r16ui,binding=1) writeonly uniform uimage2D dst;
uniform int stride;
uniform vec2 metres;
void main() {
  ivec2 p=ivec2(gl_GlobalInvocationID.xy),best=ivec2(-512);
  float closest=1e20;
  for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++){
    ivec2 q=p+ivec2(x,y)*stride;
    if(any(lessThan(q,ivec2(0))) || any(greaterThan(q,ivec2(255)))) continue;
    uint code=imageLoad(src,q).x;ivec2 seed=ivec2(code&255u,code>>8);
    vec2 delta=vec2(seed-p)*metres; float d=dot(delta,delta);
    if(code<65535u && d<closest){closest=d;best=seed;}
  }
  imageStore(dst,p,uvec4(best.x<0?65535u:uint(best.x+256*best.y)));

}
)GLSL";

// Differentiate a filtered distance, so diagonal walls have one normal on
// both sides of a texel boundary. Keep the unblurred distance to their foot.
inline const std::string weatherReachSource = weatherCompute + R"GLSL(
layout(r16ui,binding=0) readonly uniform uimage2D nearestSeed;
layout(rg16f,binding=1) writeonly uniform image2D reach;
uniform ivec2 firstCell;uniform vec2 metres;
float distanceAt(ivec2 q){
  q=clamp(q,ivec2(0),ivec2(255));
  uint code=imageLoad(nearestSeed,q).x;
  return code==65535u?256.:length(vec2(q-ivec2(code&255u,code>>8))*metres);
}
void main(){
  ivec2 p=ivec2(gl_GlobalInvocationID.xy);
  float d=distanceAt(p);
  vec2 gradient=vec2(0);
  for(int i=-2;i<=2;i++){
    float w=3.-abs(float(i));
    gradient+=w*vec2(distanceAt(p+ivec2(3,i))-distanceAt(p+ivec2(-3,i)),
                      distanceAt(p+ivec2(i,3))-distanceAt(p+ivec2(i,-3)))/metres;
  }
  vec2 dir=gradient/max(.001,length(gradient));
  imageStore(reach,(firstCell+p)&255,vec4(d>=255.?vec2(256.):dir*max(.04,d-.3*min(metres.x,metres.y)),0,0));
}
)GLSL";
inline const std::string weatherSegmentGLSL = R"GLSL(
struct WeatherSegment { vec4 span,front,wind; };
layout(std140,binding=7) uniform WeatherLedgerBlock { WeatherSegment seg[64];ivec4 meta; };
)GLSL";
inline const std::string weatherIntegrateSource =
    weatherCompute + weathering::weatherMathGLSL + weatherSegmentGLSL +
    weatherClimateUV + weatherColumnGLSL + R"GLSL(
layout(binding=0) uniform sampler2DArray geom;
layout(binding=1) uniform sampler2D reach;
layout(binding=2) uniform sampler2D climate;
layout(rgba16f,binding=0) uniform image2DArray state;
layout(rg8_snorm,binding=1) uniform image2DArray drift;
layout(rgba16f,binding=2) uniform image2DArray checkpoint;

layout(binding=3) uniform usampler2DArray columns;
layout(rg8,binding=3) writeonly uniform image2D runoffSource;
layout(rg8,binding=4) uniform image2DArray drainage;
uniform int level,reseed,rainEvent,keepGrime;
// Modes 2 and 4 replay a dated voxel snapshot, mode 3 advances its partial
// open segment from the corrected checkpoint. Mode 4 continues a long visit gap.
uniform float resumeFrom;
uniform ivec2 windowMin;
uniform vec3 metric; // squared tangent distances xx, yy, and cross term xy
uint packedColumn(ivec2 world){
  return texelFetch(columns,ivec3(clamp(world,windowMin,windowMin+255)&255,level),0).r;
}
float groundAt(ivec2 world){return weatherBed(packedColumn(world));}
uniform ivec2 firstCell,extent;
uniform vec3 faceN,faceU,faceV,prevailing;
uniform float cell,dry,now;
void main() {
  ivec2 i=ivec2(gl_GlobalInvocationID.xy);
  if(any(greaterThanEqual(i,extent))) return;
  ivec2 world=firstCell+i;ivec3 p=ivec3(world&255,level);
  if(reseed==-1){
    vec4 resident=imageLoad(state,p);resident.w=0.;imageStore(state,p,resident);return;
  }
  vec3 up=normalize(faceN+(faceU*(float(world.x)+.5)+faceV*(float(world.y)+.5))*cell/WORLD_RADIUS_M);
  vec4 g=texelFetch(geom,p,0);
  vec2 delta=level==0?texelFetch(reach,p.xy,0).xy:vec2(256.);
  vec3 u=normalize(faceU-up*dot(faceU,up)),v=normalize(faceV-up*dot(faceV,up));
  // On source replay, route the fines on the exposed top of a caster.
  // The resident state under the same column keeps its own ground exposure.
  bool source=rainEvent>=0;
  bool covered=weatherObstacle(packedColumn(world))>2u;
  float exposure=source && covered?g.w:g.z;
  float solar=covered && !source?g.z:g.w;
  float grade=0.;
  if(level<2 && (reseed!=0 || source || seg[meta.y].span.z>0.)){
    vec2 dz=.5*vec2(groundAt(world+ivec2(1,0))-groundAt(world-ivec2(1,0)),
                     groundAt(world+ivec2(0,1))-groundAt(world-ivec2(0,1)));
    grade=sqrt(max(0.,dot(dz,vec2(metric.y*dz.x-metric.z*dz.y,
                                   metric.x*dz.y-metric.z*dz.x))/
                        (metric.x*metric.y-metric.z*metric.z)));
  }
  vec3 x;vec2 history;
  bool resume=reseed>=2 && !source;
  vec4 initial=vec4(0);
  if(resume && reseed!=3) {
    initial=reseed==2?imageLoad(checkpoint,p):imageLoad(state,p);
    x=initial.xyz;history=imageLoad(drift,p).xy;
  } else if(reseed==1 || source) {x=textureLod(climate,weatherLatLon(up),0.).xyz;history=vec2(dot(prevailing,u),dot(prevailing,v));}
  else {vec4 saved=imageLoad(checkpoint,p);x=saved.xyz;history=vec2(cos(saved.w),sin(saved.w));}
  for(int s=((reseed!=0 && reseed!=3) || source)?0:meta.y;s<(source?rainEvent+1:meta.x);s++) {
    if(resume && s<meta.y && seg[s].span.y<=resumeFrom) continue;
    if(s==meta.y && reseed!=0 && reseed!=3 && !source) {
      imageStore(checkpoint,p,vec4(x,atan(history.y,history.x)));
    }
    WeatherSegment w=seg[s];
    float fp=weatherFootprint(up,w.front.xyz,w.wind.xyz,w.front.w);
    vec3 wind=fp>.0001?w.wind.xyz:prevailing;
    vec2 dir=vec2(dot(wind,u),dot(wind,v));dir/=max(.001,length(dir));
    float dist=length(delta);
    float toward=max(0.,-dot(delta/max(.04,dist),dir))*exp(-dist/4.);
    float speed=mix(4.5+5.5*dry,9.+16.*fp,smoothstep(0.,.05,fp));
    WeatherRates r=weatherRates(fp,w.span.z,w.span.w,w.wind.w*solar,speed,g.x,g.y,exposure,toward);
    float wash=.0009*w.span.z*exposure;
    float extraWash=wash*2.*grade;
    r.loss.y+=extraWash;
    float start=resume?max(w.span.x,resumeFrom):w.span.x;
    float dt=max(0.,(s==meta.y?now:w.span.y)-start);
    vec3 next=weatherAdvance(x,r,dt);
    if(source && s==rainEvent){
      // Integrate the rain share of dust loss, including dust delivered during
      // a mixed rain/front interval. Saturated films cannot supply excess fines.
      float available=min(x.y+r.gain.y*dt,1.+r.loss.y*dt);
      float washed=max(0.,available-next.y)*(wash+extraWash)/max(1e-9,r.loss.y);
      imageStore(runoffSource,i,vec4(x.x/400.,sqrt(washed/(1.+washed)),0,0));
      return;
    }
    float fresh=1.-exp(-dt*(r.gain.x*.06+r.gain.y));
    history=mix(history,dir,fresh);x=next;
  }
  // A dry resident can hold an archived edit's stain. Newly seeded dry
  // cells start clean, including storage recycled from an edited region.
  bool drySeed=reseed==1 && keepGrime==0;
  if(level<2 && drySeed) imageStore(drainage,p,vec4(0));
  float grime=level<2 && !drySeed?imageLoad(state,p).w:0.;
  if(resume) {
    grime=max(initial.w,imageLoad(state,p).w);
    // A stain present before the new open segment is already part of closed
    // history. Keep the channel mask produced by the most recent runoff.
    if(level<2 && reseed!=3 && resumeFrom<seg[meta.y].span.x) {
      vec4 closed=imageLoad(drainage,p);
      imageStore(drainage,p,vec4(max(closed.r,initial.w),closed.g,0,0));
    }
  }
  imageStore(state,p,vec4(x,grime));imageStore(drift,p,vec4(history,0,0));
}
)GLSL";

// Eight Jacobi steps fit in a workgroup's shared halo. Three dispatches
// advance 24 cells without atomics or 24 round trips to device memory.
inline const std::string weatherRunoffSource = R"GLSL(#version 460 core
layout(local_size_x=16,local_size_y=16) in;
)GLSL" + weatherColumnGLSL + R"GLSL(
layout(binding=0) uniform usampler2DArray columns;
layout(binding=1) uniform sampler2DArray geometry;
layout(binding=2) uniform sampler2D sourceMap; // normalized sand depth, encoded stripped fines
layout(r16ui,binding=0) uniform uimage2D firstFlux;
layout(r16ui,binding=1) uniform uimage2D secondFlux;

layout(rgba16f,binding=3) uniform image2DArray state;
layout(rg8,binding=4) uniform image2DArray closedGrime;
uniform int level,phase,closedEvent,firstEvent;
uniform ivec2 firstCell;
uniform vec3 metric;
const ivec2 offsets[8]=ivec2[8](ivec2(1,0),ivec2(1,1),ivec2(0,1),ivec2(-1,1),
                                ivec2(-1,0),ivec2(-1,-1),ivec2(0,-1),ivec2(1,-1));
const int stride[8]=int[8](1,33,32,31,-1,-33,-32,-31);
const int haloStride[8]=int[8](1,35,34,33,-1,-35,-34,-33);
shared uint bed[34*34]; // positive elevation in metres; high bit denotes roof
shared uvec2 weights[32*32];
shared uint supply[32*32],flowA[32*32],flowB[32*32];
shared float retention[32*32]; // negative values mark a wall foot
bool inside(ivec2 p){return all(greaterThanEqual(p,ivec2(0))) && all(lessThan(p,ivec2(256)));}
float elevation(uint b){return uintBitsToFloat(b&0x7fffffffu);}
void main(){
  int lane=int(gl_LocalInvocationIndex);
  ivec2 tile=ivec2(gl_WorkGroupID.xy)*16-8;
  for(int i=lane;i<34*34;i+=256){
    ivec2 p=tile+ivec2(i%34,i/34)-1;
    // Outside the physical chart is a closed boundary, independent of torus wrap.
    uint word=0x7f800000u;
    if(inside(p)){
      uint bits=texelFetch(columns,ivec3((firstCell+p)&255,level),0).r;
      uint obstacle=weatherObstacle(bits);
      float z=8192.+weatherBed(bits)+float(obstacle)/8.+.40*texelFetch(sourceMap,p,0).r;
      word=floatBitsToUint(z)|(obstacle>2u?0x80000000u:0u);
    }
    bed[i]=word;
  }
  barrier();
  for(int i=lane;i<32*32;i+=256){
    ivec2 local=ivec2(i%32,i/32),p=tile+local;
    ivec3 address=ivec3((firstCell+p)&255,level);
    int k=(local.y+1)*34+local.x+1;
    uint w=bed[k];
    float z=elevation(w),sum=0.;
    float share[8],grade[8];bool drip=false;
    for(int d=0;d<8;d++){
      uint other=bed[k+haloStride[d]];
      vec2 o=vec2(offsets[d]);
      float invLength=inversesqrt(dot(o*o,metric.xy)+2.*metric.z*o.x*o.y);
      float slope=inside(p) && other!=0x7f800000u?(z-elevation(other))*invLength:0.;
      grade[d]=slope;
      drip=drip || (slope<0. && (other>>31)!=0u && (w>>31)==0u);
      share[d]=pow(max(0.,slope),1.1); sum+=share[d];
    }
    float inv=1./max(1e-12,sum);
    weights[i]=uvec2(packUnorm4x8(vec4(share[0],share[1],share[2],share[3])*inv),
                     packUnorm4x8(vec4(share[4],share[5],share[6],share[7])*inv));
    // Compare grades along the outgoing paths. The steep sides of a valley
    // supply water without trapping sediment travelling along its floor.
    float deceleration=sum>0.?0.:1.;
    for(int d=0;d<8;d++){
      float previous=max(0.,-grade[(d+4)%8]);
      deceleration+=share[d]*inv*smoothstep(.04,.60,(previous-grade[d])/max(.08,previous));
    }
    retention[i]=(w>>31)!=0u?0.:(drip?-.65:deceleration);
    vec2 source=vec2(0);
    if(inside(p)){
      vec4 g=texelFetch(geometry,address,0);
      float mass=texelFetch(sourceMap,p,0).g;mass*=mass;
      source=vec2((w>>31)!=0u?g.w:g.z,mass/max(1./255.,1.-mass));
    }
    supply[i]=packHalf2x16(source);
    uint previous=supply[i];
    if(inside(p) && phase>0){
      uint bits=phase==1?imageLoad(firstFlux,p).r:imageLoad(secondFlux,p).r;
      vec2 encoded=vec2(bits&255u,bits>>8);
      previous=packHalf2x16((exp2(encoded/vec2(22.,15.))-1.)/vec2(1.,32.));
    }
    flowA[i]=previous;
  }
  barrier();
  for(int step=1;step<=8;step++){
    int side=32-2*step;
    for(int j=lane;j<side*side;j+=256){
      ivec2 local=ivec2(j%side,j/side)+step;
      int i=local.y*32+local.x;
      vec2 total=unpackHalf2x16(supply[i]);
      for(int d=0;d<8;d++){
        int donor=i-stride[d];
        uint weight=weights[donor][d/4]>>((d%4)*8);
        uint flux=(step%2==1)?flowA[donor]:flowB[donor];
        total+=unpackHalf2x16(flux)*(float(weight&255u)/255.);
      }
      float channel=smoothstep(8.,22.,total.x);
      float trap=retention[i];
      float retained=trap<0.?-trap:channel*trap*.65;
      float deposit=total.y*retained;
      uint flux=packHalf2x16(vec2(total.x,total.y-deposit));
      if(step%2==1)flowB[i]=flux;else flowA[i]=flux;
      if(step==8){
        ivec2 p=tile+local;
        if(phase<2){
          vec2 encoded=log2(1.+vec2(total.x,(total.y-deposit)*32.))*vec2(22.,15.);
          uvec2 bytes=uvec2(clamp(round(encoded),0.,255.));
          uvec4 bits=uvec4(bytes.x|(bytes.y<<8));
          if(phase==0) imageStore(firstFlux,p,bits);else imageStore(secondFlux,p,bits);
        }else{
          ivec3 address=ivec3((firstCell+p)&255,level);
          float history=firstEvent!=0?0.:imageLoad(closedGrime,address).r;
          float grime=clamp(history+deposit,0.,1.);
          // A uniform sheet on a planar slope has up to 25 source cells.
          // A channel either concentrates more water or slows at a break in grade.
          float line=max(smoothstep(25.,50.,total.x),channel*max(0.,trap));
          // A narrow roof can shed a visible stream before it drains three
          // whole cells. Use the transported fines caught at the wall foot
          // as a second measure of that stream's footprint.
          if(trap<0.) line=max(line,max(smoothstep(1.,3.,total.x),1.-exp(-6.*deposit)));
          if((bed[(local.y+1)*34+local.x+1]>>31)!=0u) line=0.;
          imageStore(closedGrime,address,vec4(closedEvent!=0?grime:history,line,0,0));
          vec4 resident=imageLoad(state,address);
          resident.w=grime;imageStore(state,address,resident);
        }
      }
    }
    barrier();
  }
}
)GLSL";

// A small filtered copy keeps the outgoing face visible during the eight seed
// frames.
inline const std::string weatherSeamSource = weatherCompute + R"GLSL(
layout(binding=0) uniform sampler2DArray state;
layout(binding=1) uniform sampler2DArray geometry;
layout(binding=2) uniform sampler2DArray drift;
layout(binding=3) uniform sampler2D reach;
layout(binding=4) uniform sampler2DArray drainage;
layout(rgba16f,binding=0) writeonly uniform image2DArray snapshot;
void main(){
  ivec3 p=ivec3(gl_GlobalInvocationID);
  vec3 uv=vec3((vec2(p.xy)+.5)/64.,p.z);
  imageStore(snapshot,p,textureLod(state,uv,0.));
  imageStore(snapshot,p+ivec3(0,0,3),textureLod(geometry,uv,0.));
  imageStore(snapshot,p+ivec3(0,0,6),vec4(textureLod(drift,uv,0.).xy,
             p.z==0?textureLod(reach,uv.xy,0.).xy:
             p.z==1?vec2(textureLod(drainage,vec3(uv.xy,0),0.).g,
                         textureLod(drainage,vec3(uv.xy,1),0.).g):vec2(0)));
}
)GLSL";
inline constexpr char shorelineMaterialGLSL[] = R"GLSL(
void capillaryFilm(float height, float runup, float grit, inout vec3 pigment, inout float rough) {
  float wet=1.-smoothstep(.04,runup,height+.16*(grit-.5));
  pigment*=mix(1.,mix(.38,.55,grit),wet);
  rough=mix(rough,mix(.06,.14,grit),wet);
}
// Smooth non-repeating beds and drainage bars. Keep metre-scale structure
// when the fine scan has already filtered to its mean.
float bankNoise(vec2 p, uint seed) {
  ivec2 cell=ivec2(floor(p));
  vec2 f=fract(p); f=f*f*(3.-2.*f);
  uvec2 k=uvec2(cell)+uvec2(seed,seed*137u);
  const float inv=1./16777216.;
  vec2 a=vec2(stampHash(k)>>8,stampHash(k+uvec2(1,0))>>8)*inv;
  vec2 b=vec2(stampHash(k+uvec2(0,1))>>8,stampHash(k+uvec2(1,1))>>8)*inv;
  return mix(mix(a.x,a.y,f.x),mix(b.x,b.y,f.x),f.y);
}
// Cooling joints run through a flow, while thin mineral beds follow elevation.
// The two exposed beds pinch out independently across the dipping rock face.
void coastalBasalt(vec2 ground, float height, float footprint, float weight,
                  vec3 up, inout vec3 pigment, inout vec3 normal) {
  float dip=bankNoise(ground*.0017,71u);
  float dip2=bankNoise(mat2(.766,-.643,.643,.766)*ground*.0063+vec2(dip*1.9,-dip*1.3),313u);
  float pinch=bankNoise(mat2(.423,.906,-.906,.423)*ground*.0039+vec2(3.7,1.9),829u);
  float erosion=bankNoise(ground*.014,537u);
  vec2 strike=vec2(.61,.79);
  vec2 p=vec2(dot(ground,strike)*.13,dot(ground,vec2(-strike.y,strike.x))*.022);
  p+=vec2(erosion,dip)*1.18;
  float fracture=.78*bankNoise(p,1927u)+.22*bankNoise(p*2.21,379u);
  float groove=abs(fracture-.5);
  float flute=smoothstep(.016,.24,groove);
  float z=height+30.*(dip-.5)+11.*(dip2-.5)+4.*(erosion-.5);
  float band=max((1.-smoothstep(.8,2.1+2.*erosion,abs(z-34.)))*smoothstep(.26,.72,pinch+.22*erosion),
                 (1.-smoothstep(1.2,3.8,abs(z-132.-9.*dip)))*smoothstep(.20,.68,1.-pinch+.20*dip2));
  float weathered=smoothstep(.12,.53,erosion+.18*flute);
  vec3 basalt=mix(vec3(.022,.028,.029),vec3(.094,.090,.076),flute);
  basalt=mix(basalt,vec3(.59,.56,.47)*(.65+.52*erosion),band*weathered);
  pigment=mix(pigment,basalt,weight);
  vec3 side=cross(up,normal);
  float shoulder=sign(fracture-.5)*(1.-smoothstep(.03,.26,groove));
  normal=normalize(normal+side*shoulder*.33*weight*(1.-smoothstep(1.2,9.,footprint)));
}
// Callers may calm the current ripples on sheltered, peaty reaches.
float bankRippleGain=1.;
void sortedBank(vec2 p,float height,float footprint,float weight,vec3 up,vec3 along,vec3 across,
                inout vec3 pigment,inout vec3 normal,inout float rough) {
  vec2 drift=vec2(bankNoise(p*.088,73u),bankNoise(p*.139,521u));
  vec2 bar=p+drift*1.8;
  float ripplePhase=bar.y*34.+bar.x*9.+3.5*bankNoise(p*.93,191u);
  float ripples=.5+.5*cos(ripplePhase)*smoothstep(.12,.76,drift.r);
  vec4 gravel=localScan(grain,bar*2.7,false);
  float gravelBar=smoothstep(.22,.72,drift.g+.18*height);
  float fine=1.-smoothstep(.035,.32,footprint);
  // The drainage ripples are 18 cm long. Fade them out before the pixel
  // reaches a third of that, where they would beat against the raster.
  float rippleFine=(1.-smoothstep(.018,.058,footprint))*bankRippleGain;
  vec3 silt=mix(vec3(.064,.050,.037),vec3(.17,.134,.094),drift.r);
  vec3 pebbles=mix(vec3(.033,.039,.040),vec3(.21,.198,.166),gravel.b);
  pigment=mix(pigment,mix(silt,pebbles,gravelBar),weight*.85);
  normal=normalize(normal+weight*fine*(along*(gravel.r-.5)*gravelBar+
                   across*((ripples-.5)*.43*rippleFine+(gravel.g-.5)*gravelBar)));
  float pool=(1.-smoothstep(.25,.38,drift.r+.16*gravelBar))*weight*smoothstep(.88,.98,dot(normal,up));
  normal=normalize(mix(normal,up,pool*.96));
  rough=mix(rough,.065,pool);
  pigment*=1.-.48*pool;
}
)GLSL";

inline const std::string weatheringGLSL =
    std::string(weathering::weatherMathGLSL) + weatherClimateUV + weatherColumnGLSL + R"GLSL(
layout(binding=20) uniform sampler2DArray weatherState;
layout(binding=21) uniform sampler2DArray weatherDrift;
layout(binding=22) uniform sampler2DArray weatherGeom;
layout(binding=23) uniform sampler2D weatherReach;
layout(binding=24) uniform sampler2D weatherExpect;
#ifndef WEATHER_USE_SHARED_GRAIN
layout(binding=25) uniform sampler2D weatherGrain;
#else
#define weatherGrain grain
#endif
layout(binding=26) uniform sampler2DArray weatherSeam;
layout(binding=32) uniform usampler2DArray weatherColumns;
uniform float weatherRecentDamp,weatherRainSinceDry,weatherDryingStreak;
layout(binding=33) uniform sampler2DArray weatherDrainage;
uniform vec4 oldCell[3],oldBounds[3];
uniform ivec2 weatherOrigin[3];
uniform vec3 oldU,oldV,oldN;
uniform float oldDepth,seamFade;
uniform vec4 weatherCell[3]; // eye offset (cells), modulo origin (cells)
uniform vec4 weatherBounds[3]; // valid world cells relative to snapped origin
uniform vec3 weatherU,weatherV,weatherN,weatherEyeUp;
uniform float weatherDepth,weatherLive;
uniform vec2 weatherClimateCentre;
uniform vec3 weatherClimateJac;

struct SurfaceQuery { vec3 rel,n,up;float above;vec3 footRel;int kind;float cavity,footprint; };
struct WeatherSample { float sand,dust,wet,grime,bleach,moss,lichen,height; vec3 bankNormal;float grain;
  vec3 bump,plumb;float perch,channel,fillet,streakDarkening,meanSunSheltered,humidity; };
// Screen gradients come from the caller's uniform control flow.
vec4 weatherStamp(vec2 local,vec2 origin,int period,vec2 dx,vec2 dy) {
  vec2 whole=floor(origin/float(period));
  float scale=10./float(period);
  vec2 uv=(local+(origin-whole*period))*scale;
  return stampGrad(weatherGrain,materialStamps(uv,whole*10.),dx*scale,dy*scale,false);
}
// Runoff keeps each stamp's random offset but drops its random turn, so the
// channels all run down the plumb line and still never repeat.
vec2 weatherRunoff(vec2 local,vec2 origin,vec2 down,vec2 dx,vec2 dy) {
  const float period=12.,scale=10./period;
  vec2 whole=floor(origin/period);
  Stamps t=materialStamps((local+(origin-whole*period))*scale,whole*10.);
  vec2 across=vec2(-down.y,down.x),stretch=vec2(3.4,.10);
  vec2 gx=stretch*vec2(dot(dx,across),dot(dx,down)),gy=stretch*vec2(dot(dy,across),dot(dy,down));
  vec2 sum=vec2(0);
  for(int i=0;i<3;i++){
    if(t.w[i]<=1e-4) continue;
    Stamp s=t.s[i];
    vec2 m=stampTurn(vec2(s.axis.x,-s.axis.y),s.local)/scale;
    // x: plumb streaks, y: the damp patches they drain.
    sum.x+=t.w[i]*textureGrad(weatherGrain,s.offset+stretch*vec2(dot(m,across),dot(m,down)),gx,gy).r;
    sum.y+=t.w[i]*textureGrad(weatherGrain,s.offset.yx+.45*m,.45*dx,.45*dy).g;
  }
  return clamp(.5+(sum-.5)*inversesqrt(dot(t.w,t.w)),0.,1.);
}
// Fast macro-pattern-only helper when neither bank, wet runoff, nor close humid
// moss relief is active (avoids triplanar weatherStamp inlining and fetches).
float weatherMacroPattern(vec2 uv,vec2 origin,float footprint){
  vec2 coarse=floor(origin/43.)*43.;
  Stamps macro=materialStamps((uv+(origin-coarse))*(10./43.),(coarse/43.)*10.);
  vec3 offsets=vec3(macro.s[0].offset.x,macro.s[1].offset.x,macro.s[2].offset.x);
  return mix(dot(offsets,macro.w),.5,smoothstep(.4,1.,footprint));
}
// x: macro drift pattern, y: grain tone, z: grain relief (metres), w: runoff.
// rag: centimetre clumps that break the sand contact. pore: decimetre
// pitting between rag and the macro drift, where grains lodge above the front.
vec4 weatherGrainPlane(vec2 uv,vec2 origin,vec2 dx,vec2 dy,vec2 down,bool bank,bool wet,bool humid,float footprint,out float rag,out float pore){
  // Split integer wavelengths before projecting local coordinates.
  vec2 coarse=floor(origin/43.)*43.;
  Stamps macro=materialStamps((uv+(origin-coarse))*(10./43.),(coarse/43.)*10.);
  vec3 offsets=vec3(macro.s[0].offset.x,macro.s[1].offset.x,macro.s[2].offset.x);
  float pattern=mix(dot(offsets,macro.w),.5,smoothstep(.4,1.,footprint));
  vec4 r=vec4(pattern,.5,0,.5);rag=.5;pore=.5;
  if(bank){
    vec4 fine=weatherStamp(uv,origin,7,dx,dy);
    r.y=.58*fine.a+.24*fine.b+.18*pattern;
    rag=.50*fine.g+.32*fine.b+.18*fine.a;
    vec4 broad=weatherStamp(uv,origin,23,dx,dy);
    pore=.55*broad.g+.45*broad.b;
    // Sub-millimetre grains only where a pixel can resolve them.
    float close=1.-smoothstep(.002,.012,footprint);
    float micro=close>0.?weatherStamp(uv,origin,1,dx,dy).a:.5;
    r.z=.0035*fine.b+.0011*fine.a+close*.00045*micro;
  }
  if(humid && !bank && footprint<.7){
    rag=mix(.5,.65*weatherStamp(uv,origin,7,dx,dy).g+.35*weatherStamp(uv,origin,1,dx,dy).a,
            1.-smoothstep(.1,.7,footprint));
  }
#ifndef WEATHER_GROUND_ONLY
  float plumb=length(down);
  if(wet && plumb>.05){
    vec2 runoff=weatherRunoff(uv,origin,down/plumb,dx,dy);
    r.w=smoothstep(.50,.78,runoff.x)*smoothstep(.28,.66,runoff.y);
  }
#endif
  return r;
}
// Vary the margins along a streak while its centre follows local gravity.
float weatherColumnGrain(uint column,float distance){
  uint cell=uint(floor(distance));
  float a=float(stampHash(uvec2(column,cell))&1023u);
  float b=float(stampHash(uvec2(column,cell+1u))&1023u);
  return mix(a,b,smoothstep(0.,1.,fract(distance)))/1023.;
}
// The upstream intercept stays fixed along a downhill ray. Project it into
// the face plane from nearby world lattice points to retain centimetres at
// planetary distances. The blend only spans the last two metres of a block.
float weatherStreakColumns(vec3 atLedge,vec3 across,float drop,float footprint) {
  vec3 local=eyeInMaterial+atLedge;
  ivec3 block=ivec3(materialOrigin/64.)+ivec3(floor(local/64.));
  vec3 p=local-64.*floor(local/64.);
  vec3 fade=smoothstep(vec3(62.),vec3(64.),p);
  float streak=0.;
  for(int z=0;z<=int(ceil(fade.z));++z)
  for(int y=0;y<=int(ceil(fade.y));++y)
  for(int x=0;x<=int(ceil(fade.x));++x){
    ivec3 k=ivec3(x,y,z),id=block+k;
    vec3 weights=mix(1.-fade,fade,vec3(k));
    float s=dot(p-64.*vec3(k),across)/.42;
    uint h=stampHash(uvec2(stampHash(uvec2(id.xy)),uint(id.z)) ^ uvec2(int(floor(s)),0));
    vec3 random=vec3(h&1023u,(h>>10)&1023u,h>>20)/vec3(1023.,1023.,4095.);
    float fine=weatherColumnGrain(h,drop/.7),coarse=weatherColumnGrain(h^917u,drop/4.3);
    float halfWidth=mix(.03,.11,random.x),centre=mix(halfWidth,.42-halfWidth,random.y);
    halfWidth*=.48+.32*fine+.20*coarse;
    float edge=abs(fract(s)*.42-centre);
    float aa=max(.007,footprint*.5);
    float mask=1.-smoothstep(halfWidth-aa,halfWidth+aa,edge);
    streak+=weights.x*weights.y*weights.z*mask*(.65+.35*fine)*exp(-drop/mix(.8,3.,random.z));
  }
  return streak;
}
// The dike has its own upper contact, including columns taller than the
// compact obstacle raster can encode. Other faces read the raster ledge.
WeatherSample weatheringAt(SurfaceQuery q,float knownDrop) {
  WeatherSample w=WeatherSample(0.,0.,0.,0.,0.,0.,0.,0.,q.up,.5,vec3(0),q.up,0.,.5,0.,0.,0.,0.);
  if(weatherLive==0.) return w;
#ifdef VISBUF_COMPUTE
  vec3 dpdx=visRelDx,dpdy=visRelDy;
#else
  vec3 dpdx=dFdx(q.rel),dpdy=dFdy(q.rel);
#endif
  // Climate atlas texels span kilometres. Its local linear projection avoids
  // evaluating longitude and latitude for every fragment in the near field.
  vec2 climateUV;
  if(dot(q.rel,q.rel)<4096.*4096. && abs(weatherEyeUp.z)<.98){
    vec3 dp=q.up-weatherEyeUp;
    climateUV=weatherClimateCentre+vec2(dot(dp.xy,weatherClimateJac.xy),dp.z*weatherClimateJac.z);
  }else climateUV=weatherLatLon(q.up);
  vec4 climate=textureLod(weatherExpect,climateUV,0.);
  float chartWeight=0.;
  vec4 x=vec4(climate.xyz,0);float flowChannel=0.;vec4 g=vec4(0,0,1,1);vec2 drift=vec2(0),delta=vec2(256.);
#ifdef WEATHER_GROUND_ONLY
  vec3 rel=q.footRel;
#else
  vec3 nh=q.n-q.up*dot(q.up,q.n);nh/=max(.001,length(nh));
  vec3 rel=q.footRel+(q.above>0.?nh*.35:vec3(0));
#endif
  float depth=weatherDepth+dot(rel,weatherN);
  if(depth>100. && dot(q.up,weatherEyeUp)>.7) {
    vec2 local=vec2(dot(rel,weatherU),dot(rel,weatherV))*(WORLD_RADIUS_M/depth);
    vec2 nearOffset=2.*local+weatherCell[0].xy;
    vec2 nearMargin=min(nearOffset-weatherBounds[0].xy,weatherBounds[0].zw-nearOffset);
    bool interior=min(nearMargin.x,nearMargin.y)>=22.;
    if(interior){
      chartWeight=1.;
      vec2 uv=(nearOffset+weatherCell[0].zw)/256.;
      uint h=stampHash(uvec2(ivec2(floor(nearOffset))+weatherOrigin[0]));
      vec2 jitter=(.35/256.)*(vec2(h&255u,(h>>8)&255u)/255.-.5);
      x=.5*(textureLod(weatherState,vec3(uv+jitter,0),0.)+
            textureLod(weatherState,vec3(uv-jitter,0),0.));
      if(q.above<=0.) flowChannel=textureLod(weatherDrainage,vec3(uv,0),0.).g;
      g=textureLod(weatherGeom,vec3(uv,0),0.);
      if(q.above<1.6){
        delta=textureLod(weatherReach,uv,0.).xy;
#ifdef WEATHER_GROUND_ONLY
        if(dot(delta,delta)<64. || seamFade>0.)
          drift=textureLod(weatherDrift,vec3(uv,0),0.).xy;
#else
        drift=textureLod(weatherDrift,vec3(uv,0),0.).xy;
        if(q.above>0. && dot(delta,delta)<9.){
          vec3 edge=cross(q.up,nh);
          vec2 t=vec2(dot(edge,weatherU),dot(edge,weatherV))*(WORLD_RADIUS_M/depth)*(.96/256.);
          x.x=.48*x.x+.26*(textureLod(weatherState,vec3(uv+t,0),0.).x+textureLod(weatherState,vec3(uv-t,0),0.).x);
        }
#endif
      }
    }else{
    float remaining=1.;
    for(int l=0;l<3;l++) {
      float cell=l==0?.5:l==1?4.:32.;
      vec2 offset=local/cell+weatherCell[l].xy;
      vec2 margin=min(offset-weatherBounds[l].xy,weatherBounds[l].zw-offset);
      float blend=smoothstep(0.,22.,min(margin.x,margin.y));
      if(blend<=0.) continue;
      vec2 p=offset+weatherCell[l].zw;
      uint h=stampHash(uvec2(ivec2(floor(offset))+weatherOrigin[l]));
      vec2 jitter=.35*(vec2(h&255u,(h>>8)&255u)/255.-.5);
      vec3 a=vec3((p+jitter)/256.,l),b=vec3((p-jitter)/256.,l);
      float weight=blend*remaining;
      chartWeight+=weight;
      x+=weight*(.5*(textureLod(weatherState,a,0.)+textureLod(weatherState,b,0.))-vec4(climate.xyz,0));
      if(l<2 && q.above<=0.) flowChannel+=weight*textureLod(weatherDrainage,(a+b)*.5,0.).g;
      g+=weight*(textureLod(weatherGeom,(a+b)*.5,0.)-vec4(0,0,1,1));
      if(l==0) {
        delta=mix(delta,textureLod(weatherReach,p/256.,0.).xy,weight);
#ifndef WEATHER_GROUND_ONLY
        if(q.above>0. && q.above<1.6 && length(delta)<3.) {
          // A face receives the deposit along its supporting edge. Integrate
          // that footprint instead of exposing individual half-metre cells.
          vec3 edge=cross(q.up,nh);
          vec2 tangent=vec2(dot(edge,weatherU),dot(edge,weatherV))*(WORLD_RADIUS_M/depth)/cell;
          vec2 uv=p/256.,t=tangent*(.48/256.);
          float bank=.48*textureLod(weatherState,vec3(uv,0),0.).x+
              .26*(textureLod(weatherState,vec3(uv+t,0),0.).x+
                   textureLod(weatherState,vec3(uv-t,0),0.).x);
          x.x=mix(x.x,bank,weight);
        }
#endif
      }
#ifdef WEATHER_GROUND_ONLY
      if(dot(delta,delta)<64. || seamFade>0.)
        drift+=weight*textureLod(weatherDrift,(a+b)*.5,0.).xy;
#else
      drift+=weight*textureLod(weatherDrift,(a+b)*.5,0.).xy;
#endif
      remaining*=1.-blend;
      if(remaining<.001)break;
    }
    }
  }
  float ledgeStreak=0.,dripGrime=0.;
#ifndef WEATHER_GROUND_ONLY
  if(q.above>0. && q.footprint<.24 && depth>100. && dot(q.up,weatherEyeUp)>.7){
    // Use the geometric face. A normal-map groove must not steer gravity.
    vec3 face=cross(dpdx,dpdy);
    face*=inversesqrt(max(dot(face,face),1e-32));
    if(dot(face,q.n)<0.)face=-face;
    float vertical=1.-smoothstep(.55,.90,abs(dot(face,q.up)));
    vec3 horizontal=face-q.up*dot(face,q.up);
    horizontal/=max(.001,length(horizontal));
    vec3 inside=q.footRel-.30*horizontal;
    vec2 col=weatherCell[0].xy+vec2(dot(inside,weatherU),dot(inside,weatherV))*
             ((2.*WORLD_RADIUS_M)/max(1.,weatherDepth+dot(inside,weatherN)));
    vec2 margin=min(col-weatherBounds[0].xy,weatherBounds[0].zw-col);
    float valid=smoothstep(1.,22.,min(margin.x,margin.y));
    if(vertical*valid>0.){
      ivec3 tc=ivec3((ivec2(floor(col))+weatherOrigin[0])&255,0);
      float top=float(weatherObstacle(texelFetch(weatherColumns,tc,0).r))/8.;
      float drop=knownDrop>=0.?knownDrop:max(0.,top-q.above);
      if(top>.25 && drop<18. && (knownDrop>=0. || q.above<=top+.35)){
        vec3 down=faceDownhill(q.up,face),across=normalize(cross(face,down));
        vec3 ledge=q.rel-down*(drop/max(.1,-dot(down,q.up)));
        vec2 footUV=(weatherCell[0].xy+weatherCell[0].zw+
            vec2(dot(rel,weatherU),dot(rel,weatherV))*((2.*WORLD_RADIUS_M)/depth))/256.;
        dripGrime=textureLod(weatherState,vec3(footUV,0),0.).a;
        if(dripGrime>.001 || weatherRainSinceDry>0. || weatherDryingStreak>.001){
          float exposure=texelFetch(weatherGeom,tc,0).w;
          ledgeStreak=valid*vertical*(1.-smoothstep(.08,.24,q.footprint))*exposure*
                      weatherStreakColumns(ledge,across,drop,q.footprint);
        }
      }
    }
  }
#endif
  if(seamFade>0.){
    float depth=oldDepth+dot(rel,oldN);
    vec2 local=vec2(dot(rel,oldU),dot(rel,oldV))*(WORLD_RADIUS_M/max(depth,1.));
    float left=seamFade;
    for(int l=0;l<3;l++){
      vec2 offset=local/(l==0?.5:l==1?4.:32.)+oldCell[l].xy;
      vec2 edge=min(offset-oldBounds[l].xy,oldBounds[l].zw-offset);
      float weight=smoothstep(0.,22.,min(edge.x,edge.y))*left;
      if(weight<=0.)continue;
      vec2 uv=(offset+oldCell[l].zw)/256.;
      vec4 oldState=textureLod(weatherSeam,vec3(uv,l),0.);
      x=mix(x,oldState,weight);
      if(q.above<=0.){
        float oldFlow=l<2?textureLod(weatherSeam,vec3(uv,7),0.)[2+l]:0.;
        flowChannel=mix(flowChannel,oldFlow,weight);
      }
      g=mix(g,textureLod(weatherSeam,vec3(uv,l+3),0.),weight);
      vec4 v=textureLod(weatherSeam,vec3(uv,l+6),0.);
      vec3 east=normalize(oldU-q.up*dot(oldU,q.up)),north=normalize(oldV-q.up*dot(oldV,q.up));
      vec3 world=east*v.x+north*v.y;
      drift=mix(drift,vec2(dot(world,normalize(weatherU)),dot(world,normalize(weatherV))),weight);
      if(l==0){world=east*v.z+north*v.w;delta=mix(delta,vec2(dot(world,normalize(weatherU)),dot(world,normalize(weatherV))),weight);}
      left-=weight;if(left<.001)break;
    }
  }
  float cosUp=dot(q.n,q.up);
#ifdef WEATHER_GROUND_ONLY
  const bool ground=true;
  float dist2=dot(delta,delta), dist=256., h=0., fillet=0., reachFade=0.;
  vec3 outDir=q.up;
  if(dist2<64.){
    dist=sqrt(dist2);
    vec3 tx=normalize(weatherU-q.up*dot(weatherU,q.up)+vec3(1e-8));
    vec3 ty=normalize(weatherV-q.up*dot(weatherV,q.up)+vec3(1e-8));
    outDir=normalize(tx*delta.x+ty*delta.y+vec3(.00001));
    vec3 wind=normalize(tx*drift.x+ty*drift.y+vec3(.00001));
    h=bankHeight(x.x,max(0.,-dot(outDir,wind)),g.y);
    fillet=(1.-smoothstep(0.,.18*h+.05,dist-.15))*step(.001,h);
    w.height=max(0.,h-.6494*dist);
    reachFade=1.-smoothstep(4.,8.,dist);
    w.bankNormal=normalize(.83867*q.up+.54464*outDir);
  }
#else
  float dist=length(delta);
  vec3 tx=normalize(weatherU-q.up*dot(weatherU,q.up)+vec3(1e-8));
  vec3 ty=normalize(weatherV-q.up*dot(weatherV,q.up)+vec3(1e-8));
  vec3 outDir=normalize(tx*delta.x+ty*delta.y+vec3(.00001));
  vec3 wind=normalize(tx*drift.x+ty*drift.y+vec3(.00001));
  bool ground=q.above<=0.;
  float h=bankHeight(x.x,max(0.,-dot(ground?outDir:nh,wind)),g.y);
  // Both sides of the foot share the bank normal. Near the contact both also
  // fade toward the same grain tone, so wall and ground sand meet as one
  // fillet instead of two textures folded at 90 degrees.
  float fillet=(1.-smoothstep(0.,.18*h+.05,ground?dist-.15:q.above))*step(.001,h);
#endif
  float pattern=.5,relief=0.,runoff=.5,rag=.5,pore=.5;
  if(q.footprint<1. && (x.y>.005 || x.z>.01 || climate.a>.42 || h>.001 || (ground && flowChannel>.03))){
    vec3 p=eyeInMaterial+q.rel,down=-q.up;
    // Drop insignificant projections smoothly so planar walls need one stamp
    // and rounded forms retain continuity across projection boundaries.
    vec3 axes=abs(q.n);
    axes=smoothstep(vec3(.70),vec3(1.),axes/max(max(axes.x,axes.y),axes.z));
    axes/=dot(axes,vec3(1));
    bool bank=(dist<8. && h>.001) || (ground && flowChannel>.03);
    bool wet=!ground && x.z>.01;
    bool humid=climate.a>.42;
    if(!bank && !wet && !(humid && q.footprint<.7)){
      float pat=0.;
      if(axes.x>0.) pat+=axes.x*weatherMacroPattern(p.zy,materialOrigin.zy,q.footprint);
      if(axes.y>0.) pat+=axes.y*weatherMacroPattern(p.xz,materialOrigin.xz,q.footprint);
      if(axes.z>0.) pat+=axes.z*weatherMacroPattern(p.xy,materialOrigin.xy,q.footprint);
      pattern=pat;
    }else{
      vec4 material=vec4(0);float plane=.5,pit=.5;
      if(axes.x>0.){material+=axes.x*weatherGrainPlane(p.zy,materialOrigin.zy,dpdx.zy,dpdy.zy,down.zy,bank,wet,humid,q.footprint,plane,pit);rag+=axes.x*(plane-.5);pore+=axes.x*(pit-.5);}
      if(axes.y>0.){material+=axes.y*weatherGrainPlane(p.xz,materialOrigin.xz,dpdx.xz,dpdy.xz,down.xz,bank,wet,humid,q.footprint,plane,pit);rag+=axes.y*(plane-.5);pore+=axes.y*(pit-.5);}
      if(axes.z>0.){material+=axes.z*weatherGrainPlane(p.xy,materialOrigin.xy,dpdx.xy,dpdy.xy,down.xy,bank,wet,humid,q.footprint,plane,pit);rag+=axes.z*(plane-.5);pore+=axes.z*(pit-.5);}
      pattern=material.x;w.grain=material.y;relief=material.z;runoff=material.w;
    }
  }
#ifdef WEATHER_GROUND_ONLY
  if(reachFade>0. && h>.001) w.sand=bankCover(h,dist*.6494,2.*w.grain-1.)*reachFade;
#else
  w.height=max(0.,h-.6494*dist);
  float reachFade=1.-smoothstep(4.,8.,dist);
  // Faces hold sand above the windward bank only where grains can rest:
  // up-facing ledges, joints turned away from the open air and crevices.
  float ledge=smoothstep(.15,.65,cosUp);
  float tuck=(1.-clamp(dot(nh,outDir),0.,1.))*(1.-smoothstep(1.,2.5,dist));
  float hold=.30*tuck+.40*smoothstep(.08,.40,q.cavity)-.35*smoothstep(.2,.7,-cosUp);
  float soft=q.footprint/(.16*h+.02);
  if(ground) w.sand=bankCover(h,dist*.6494,2.*w.grain-1.)*reachFade;
  else{
    float drift=.16*(2.*pattern-1.)+.06*(2.*w.grain-1.);
    // Small grain clusters sit a few centimetres above or below the mean
    // contact even on a thin deposit. Keep the saturated bank solid below it.
    float edge=q.above+smoothstep(.003,.06,h)*(.19*(rag-.5)+.075*(pattern-.5));
    float lift=drift+hold+.55*ledge;
    // Only a deep bank packs solid against the face. A thin deposit is all
    // taper: clumps and veneer with the stone still showing between them.
    w.sand=sandFront(h,edge,lift-.18-.22*(1.-smoothstep(.08,.50,h)),rag,soft)*reachFade*smoothstep(.06,.32,h);
    // Above the solid front the deposit thins into the stone instead of
    // stopping at one line: grains lodge first in joints and pores, on
    // up-facing micro-ledges and in clumps, so the cover tapers with height.
    // Each pixel still flips at its own granular threshold.
    if(h>.001){
      float rise=(edge-h*(.62+lift))/(.50*h+.10);
      float pocket=.40+3.4*(.55*(pore-.5)+.45*(rag-.5))+.15*(pattern-.5)+
                   .30*(smoothstep(.10,.60,q.cavity)-.5)+.30*(smoothstep(-.10,.45,cosUp)-.2);
      float aa=min(.10,.02+.5*soft);
      // Clumps lodged in pores and joints, over a thin veneer that lets the
      // stone show through as the deposit runs out.
      float clumps=smoothstep(rise-aa,rise+aa,pocket);
      float veneer=(1.-smoothstep(-.15,.70,rise))*(.30+.45*smoothstep(.15,.75,pocket));
      w.sand=max(w.sand,max(clumps,veneer)*reachFade*smoothstep(.001,.03,h));
    }
    // Wind-blown grains that cling just above the contact, not a sprayed haze.
    w.perch=sandFront(h,edge,drift+hold+.90,rag,soft)*reachFade;
    float spray=sandFront(h,edge,drift+hold+.22,rag,soft)*reachFade;
    w.dust=max(w.dust,.60*smoothstep(.52,.80,rag)*(spray-w.sand));
  }
  w.bankNormal=normalize(.83867*q.up+.54464*(ground?outDir:nh));
#endif
  // The fillet also shades one shallow concave groove in applyWeathering.
  w.grain=mix(w.grain,.5,(ground?.45:.40)*fillet*fillet);
  w.fillet=fillet;
  // Screen-space surface gradient (Mikkelsen) of the grain relief.
#ifndef VISBUF_COMPUTE
  vec2 dRelief=vec2(dFdx(relief),dFdy(relief));
  if(dot(dRelief,dRelief)>0.){
    vec3 r1=cross(dpdy,q.n),r2=cross(q.n,dpdx);
    float det=dot(dpdx,r1);
    vec3 grad=(dRelief.x*r1+dRelief.y*r2)/(abs(det)>1e-14?det:1e-14);
    w.bump=(1.-.6*fillet)*grad*min(1.,.9/max(.001,length(grad)));
  }
#endif
  w.dust=max(w.dust,clamp(x.y*(.25+.75*max(0.,cosUp))*(1.+.8*q.cavity),0.,1.));
  w.wet=clamp(x.z*(1.+.6*q.cavity)*(1.+.8*max(0.,1.-q.above/.4)),0.,1.);
  // Water gathers in plumb runoff channels and crevices; ridges shed it.
  float crevice=smoothstep(.12,.42,q.cavity);
  float plumbFace=1.-smoothstep(.55,.9,abs(cosUp));
  w.channel=mix(.5,max(runoff,crevice),plumbFace);
  float wetStreak=ledgeStreak*max(1.-exp(-weatherRainSinceDry/300.),weatherDryingStreak);
  w.wet=max(w.wet,wetStreak);
  w.channel=max(w.channel,wetStreak);
  w.streakDarkening=max(.45*wetStreak,.60*dripGrime*ledgeStreak);
  if(ground){
    // The flow field locates each channel. Independent material stamps vary
    // its banks at subcell scale and average out at distance.
    float bank=.30*(w.grain-.5)+.10*(pattern-.5);
    w.channel=smoothstep(.10+bank,.75+bank,flowChannel);
    w.grime=clamp(x.w*(.80+.40*pattern),0.,1.);
    // Damp grains keep their relief; a running film fills it.
    w.bump*=1.-.75*w.channel*w.wet;
  }
  w.plumb=q.up;
  w.meanSunSheltered=meanSun(q.n)*(.25+.75*g.z)*g.w;w.humidity=climate.a;
  vec3 wear=slowWear(w.meanSunSheltered,w.humidity,g.z,climate.z,q.cavity,cosUp,q.kind);
  float mossScale=mix(1.,mossHistoryScale(weatherRecentDamp),chartWeight);
  w.dust=clamp(w.dust*(.90+.20*pattern),0.,1.);
  w.bleach=wear.x;
  w.moss=clamp(wear.y*(.72+.56*pattern)*mossScale,0.,1.)*
         smoothstep(.20,.65,rag+.16*(wear.y-.5));
  w.lichen=wear.z*(1.24-.48*pattern);
  // In a humid valley a wall that sees the sun dries between storms: moss
  // retreats into its joints and the stone between them bleaches warm. A
  // wall that never sees it keeps a full carpet, densest in the crevices.
  float sunDry=smoothstep(.55,.85,w.humidity)*smoothstep(.03,.11,w.meanSunSheltered)*plumbFace;
  float joint=smoothstep(.06,.40,q.cavity);
  w.moss*=1.-sunDry*(.88-.62*joint);
  w.moss=min(1.,w.moss*(1.+.35*joint*(1.-sunDry)*plumbFace));
  w.lichen*=1.-.5*sunDry;
  w.bleach=max(w.bleach,.75*sunDry*(1.-w.moss));
  return w;
}
WeatherSample weatheringAt(SurfaceQuery q){return weatheringAt(q,-1.);}
// Fast wetness-only query for foliage leaves/cards that only consume w.wet.
// Produces identical wetness to weatheringAt(q).wet while skipping triplanar
// grain, sand bank, Mikkelsen bump, and slowWear texture/ALU work.
float weatheringWetOnly(SurfaceQuery q,vec3 dpdx,vec3 dpdy) {
  if(weatherLive==0.) return 0.;
  vec2 climateUV;
  if(dot(q.rel,q.rel)<4096.*4096. && abs(weatherEyeUp.z)<.98){
    vec3 dp=q.up-weatherEyeUp;
    climateUV=weatherClimateCentre+vec2(dot(dp.xy,weatherClimateJac.xy),dp.z*weatherClimateJac.z);
  }else climateUV=weatherLatLon(q.up);
  float climateZ=textureLod(weatherExpect,climateUV,0.).z;
  float xz=climateZ;
  vec3 nh=q.n-q.up*dot(q.up,q.n);nh/=max(.001,length(nh));
  vec3 rel=q.footRel+(q.above>0.?nh*.35:vec3(0));
  float depth=weatherDepth+dot(rel,weatherN);
  if(depth>100. && dot(q.up,weatherEyeUp)>.7) {
    vec2 local=vec2(dot(rel,weatherU),dot(rel,weatherV))*(WORLD_RADIUS_M/depth);
    vec2 nearOffset=2.*local+weatherCell[0].xy;
    vec2 nearMargin=min(nearOffset-weatherBounds[0].xy,weatherBounds[0].zw-nearOffset);
    if(min(nearMargin.x,nearMargin.y)>=22.){
      vec2 uv=(nearOffset+weatherCell[0].zw)/256.;
      uint h=stampHash(uvec2(ivec2(floor(nearOffset))+weatherOrigin[0]));
      vec2 jitter=(.35/256.)*(vec2(h&255u,(h>>8)&255u)/255.-.5);
      xz=.5*(textureLod(weatherState,vec3(uv+jitter,0),0.).z+
             textureLod(weatherState,vec3(uv-jitter,0),0.).z);
    }else{
      float remaining=1.;
      for(int l=0;l<3;l++){
        float cell=l==0?.5:l==1?4.:32.;
        vec2 offset=local/cell+weatherCell[l].xy;
        vec2 margin=min(offset-weatherBounds[l].xy,weatherBounds[l].zw-offset);
        float blend=smoothstep(0.,22.,min(margin.x,margin.y));
        if(blend<=0.) continue;
        vec2 p=offset+weatherCell[l].zw;
        uint h=stampHash(uvec2(ivec2(floor(offset))+weatherOrigin[l]));
        vec2 jitter=.35*(vec2(h&255u,(h>>8)&255u)/255.-.5);
        vec3 a=vec3((p+jitter)/256.,l),b=vec3((p-jitter)/256.,l);
        float weight=blend*remaining;
        xz+=weight*(.5*(textureLod(weatherState,a,0.).z+textureLod(weatherState,b,0.).z)-climateZ);
        remaining*=1.-blend;
        if(remaining<.001)break;
      }
    }
  }
  float wetStreak=0.;
#ifndef WEATHER_GROUND_ONLY
  float streakGain=max(1.-exp(-weatherRainSinceDry/300.),weatherDryingStreak);
  if(streakGain>0. && q.above>0. && q.footprint<.24 && depth>100. && dot(q.up,weatherEyeUp)>.7){
    vec3 face=cross(dpdx,dpdy);
    face*=inversesqrt(max(dot(face,face),1e-32));
    if(dot(face,q.n)<0.)face=-face;
    float vertical=1.-smoothstep(.55,.90,abs(dot(face,q.up)));
    vec3 horizontal=face-q.up*dot(face,q.up);
    horizontal/=max(.001,length(horizontal));
    vec3 inside=q.footRel-.30*horizontal;
    vec2 col=weatherCell[0].xy+vec2(dot(inside,weatherU),dot(inside,weatherV))*
             ((2.*WORLD_RADIUS_M)/max(1.,weatherDepth+dot(inside,weatherN)));
    vec2 margin=min(col-weatherBounds[0].xy,weatherBounds[0].zw-col);
    float valid=smoothstep(1.,22.,min(margin.x,margin.y));
    if(vertical*valid>0.){
      ivec3 tc=ivec3((ivec2(floor(col))+weatherOrigin[0])&255,0);
      float top=float(weatherObstacle(texelFetch(weatherColumns,tc,0).r))/8.;
      float drop=max(0.,top-q.above);
      if(top>.25 && drop<18. && q.above<=top+.35){
        vec3 down=faceDownhill(q.up,face),across=normalize(cross(face,down));
        vec3 ledge=q.rel-down*(drop/max(.1,-dot(down,q.up)));
        float exposure=texelFetch(weatherGeom,tc,0).w;
        float ledgeStreak=valid*vertical*(1.-smoothstep(.08,.24,q.footprint))*exposure*
                          weatherStreakColumns(ledge,across,drop,q.footprint);
        wetStreak=ledgeStreak*streakGain;
      }
    }
  }
#endif
  if(seamFade>0.){
    float sDepth=oldDepth+dot(rel,oldN);
    vec2 sLocal=vec2(dot(rel,oldU),dot(rel,oldV))*(WORLD_RADIUS_M/max(sDepth,1.));
    float left=seamFade;
    for(int l=0;l<3;l++){
      vec2 offset=sLocal/(l==0?.5:l==1?4.:32.)+oldCell[l].xy;
      vec2 edge=min(offset-oldBounds[l].xy,oldBounds[l].zw-offset);
      float weight=smoothstep(0.,22.,min(edge.x,edge.y))*left;
      if(weight<=0.)continue;
      vec2 uv=(offset+oldCell[l].zw)/256.;
      xz=mix(xz,textureLod(weatherSeam,vec3(uv,l),0.).z,weight);
      left-=weight;if(left<.001)break;
    }
  }
  float wet=clamp(xz*(1.+.6*q.cavity)*(1.+.8*max(0.,1.-q.above/.4)),0.,1.);
  return max(wet,wetStreak);
}
void applyWeathering(inout vec3 albedo,inout float rough,inout vec3 n,inout float f0,WeatherSample w,int kind) {
  albedo=mix(albedo,albedo*vec3(1.17,1.13,1.06),w.bleach);
  albedo=mix(albedo,vec3(.14,.145,.092),.25*w.lichen);
  albedo=mix(albedo,vec3(.080,.157,.035)*(.76+.48*w.moss),.84*w.moss);
  albedo*=1.-w.streakDarkening;
  vec3 sand=vec3(.43,.268,.132)*(.55+.90*w.grain)*(1.-.30*w.wet);
  // Micro-ledges in the shaded relief catch grains just above the front.
  float sandCover=max(w.sand,w.perch*smoothstep(.20,.55,dot(n,w.plumb)));
  albedo=mix(albedo,sand,.45*w.dust);
  albedo=mix(albedo,sand,sandCover);
  albedo*=1.-.10*w.fillet*sandCover;
  // A bank on level ground keeps the ripples and grain relief of the sand
  // beneath it; only its tilt comes from the bank.
  vec3 detail=(n-w.plumb*dot(n,w.plumb))*smoothstep(.85,.97,dot(n,w.plumb));
  n=normalize(mix(n,w.bankNormal,sandCover)+sandCover*(detail-w.bump));
  rough=mix(rough,.92,max(sandCover,.5*w.moss));
  rough=wetRoughness(rough,w.wet,w.channel);
  // Water between grains leaves their crests rough above the channel film.
  rough+=.18*sandCover*w.wet*(1.-w.channel)*(.45+w.grain);
  albedo*=1.-(kind==2?.38:.45)*w.wet*(.90+.16*w.channel); f0*=1.+.60*w.wet;
}
)GLSL";
} // namespace planet
