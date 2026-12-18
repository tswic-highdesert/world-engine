#pragma once
#include "planet_ocean.hpp"
#include "planet_surface_shaders.hpp"

namespace planet::ocean {
inline constexpr char lineFFT[] = R"GLSL(#version 460 core
layout(local_size_x=128) in;
layout(std430,binding=0) readonly buffer Lookup { int binMode[]; };
layout(std430,binding=1) readonly buffer Clock { vec4 coeff[]; };
layout(rgba32f,binding=0) uniform image2DArray abIn;
layout(rg32f,binding=1) uniform image2DArray cIn;
layout(rgba32f,binding=2) uniform writeonly image2DArray abOut;
layout(rg32f,binding=3) uniform writeonly image2DArray cOut;
uniform int axisPass;
struct Triple { vec2 a,b,c; };
shared Triple scratch[2][256];
vec2 timesI(vec2 z) { return vec2(-z.y,z.x); }
vec2 twiddle(vec2 z, vec2 t) { return z*t.x+timesI(z)*t.y; }
Triple traveling(ivec3 p, bool opposite) {
  int index=binMode[(p.z*256+p.y)*256+p.x];
  Triple z=Triple(vec2(0),vec2(0),vec2(0));
  if(index<0) return z;
  vec4 h=coeff[index]; // N²/2 times the phased complex amplitude, omega
  // Decode signed FFT frequencies componentwise, including the Nyquist bin.
  vec2 k=normalize(vec2(p.x<128?p.x:p.x-256,p.y<128?p.y:p.y-256));
  vec2 eta=opposite?vec2(h.x,-h.y):h.xy;
  vec2 shift=timesI(eta)*(opposite?-0.82:0.82);
  vec2 u=eta*h.z, w=timesI(u)*(opposite?1.:-1.);
  // Pack each real-field pair as A + iB. Explicit components keep the
  // conjugate bins correct on NVIDIA when both fields share an operand.
  z.a=vec2(eta.x-shift.y*k.x,eta.y+shift.x*k.x);
  z.b=vec2(shift.x*k.y-u.y*k.x,shift.y*k.y+u.x*k.x);
  z.c=vec2(u.x*k.y-w.y,u.y*k.y+w.x);
  return z;
}
Triple inputAt(ivec3 p) {
  if(axisPass!=0) {
    vec4 ab=imageLoad(abIn,p);
    return Triple(ab.xy,ab.zw,imageLoad(cIn,p).xy);
  }
  Triple a=traveling(p,false), b=traveling(ivec3((-p.xy)&255,p.z),true);
  return Triple(a.a+b.a,a.b+b.b,a.c+b.c);
}
void main() {
  int i=int(gl_LocalInvocationID.x), line=int(gl_WorkGroupID.x), layer=int(gl_WorkGroupID.y);
  scratch[0][i]=inputAt(ivec3(i,line,layer));
  scratch[0][i+128]=inputAt(ivec3(i+128,line,layer));
  barrier();
  for(int s=0;s<8;++s) {
    int halfSize=1<<s, j=i&(halfSize-1), dst=2*(i-j)+j;
    float angle=3.14159265359*float(j)/float(halfSize);
    vec2 t=vec2(cos(angle),sin(angle));
    Triple a=scratch[s&1][i], b=scratch[s&1][i+128];
    b=Triple(twiddle(b.a,t),twiddle(b.b,t),twiddle(b.c,t));
    scratch[(s+1)&1][dst]=Triple(a.a+b.a,a.b+b.b,a.c+b.c);
    scratch[(s+1)&1][dst+halfSize]=Triple(a.a-b.a,a.b-b.b,a.c-b.c);
    barrier();
  }
  for(int x=i;x<256;x+=128) {
    Triple v=scratch[0][x]; ivec3 dst=ivec3(line,x,layer);
    float scale=axisPass==0?1.:1./65536.;
    imageStore(abOut,dst,vec4(v.a,v.b)*scale);
    imageStore(cOut,dst,vec4(v.c,0,0)*scale);
  }
}
)GLSL";
inline constexpr char unpackFFT[] = R"GLSL(#version 460 core
layout(local_size_x=8,local_size_y=8) in;
layout(rgba32f,binding=0) uniform readonly image2DArray ab;
layout(rg32f,binding=1) uniform readonly image2DArray c;
// A lunar world retains FP32 displacement through mip generation. The image
// format is supplied at bind time, including the original FP16 moonless sea.
layout(binding=2) uniform writeonly image2DArray shape;
layout(rgba16f,binding=3) uniform writeonly image2DArray motion;
layout(rgba16f,binding=4) uniform writeonly image2DArray gradient;
layout(rg16f,binding=5) uniform writeonly image2DArray shear;
const float periods[]=float[](2048.,557.,131.,6.1);
vec3 sampleShape(ivec3 p,ivec2 offset) {return imageLoad(ab,ivec3((p.xy+offset)&255,p.z)).yxz;}
void main(){
  ivec3 p=ivec3(gl_GlobalInvocationID);
  float inv=.5*256./periods[p.z%4];
  vec3 dx=(sampleShape(p,ivec2(1,0))-sampleShape(p,ivec2(-1,0)))*inv;
  vec3 dy=(sampleShape(p,ivec2(0,1))-sampleShape(p,ivec2(0,-1)))*inv;
  float J=(1.+dx.x)*(1.+dy.z)-dy.x*dx.z;
  vec4 v=imageLoad(ab,p); vec2 vel=imageLoad(c,p).xy;
  imageStore(shape,p,vec4(v.yxz,J));
  imageStore(motion,p,vec4(v.w,vel.y,vel.x,1.-smoothstep(.1,.6,J)));
  imageStore(gradient,p,vec4(dx.y,dy.y,dx.x,dy.z));
  imageStore(shear,p,vec4(dx.z,dy.x,0,0));
}
)GLSL";
// Batched 2x2 box-filter mipmap generator for all 4 FFT field texture arrays
// (12 layers each), replacing 4x glGenerateTextureMipmap driver blit loops.
inline constexpr char mipmapFFT[] = R"GLSL(#version 460 core
layout(local_size_x=8,local_size_y=8,local_size_z=1) in;
layout(binding=0) uniform sampler2DArray src0;
layout(binding=1) uniform sampler2DArray src1;
layout(binding=2) uniform sampler2DArray src2;
layout(binding=3) uniform sampler2DArray src3;
layout(binding=0) writeonly uniform image2DArray dst0;
layout(binding=1) writeonly uniform image2DArray dst1;
layout(binding=2) writeonly uniform image2DArray dst2;
layout(binding=3) writeonly uniform image2DArray dst3;
uniform int srcMip, dstSize;
vec4 box4(sampler2DArray s, ivec2 base, int layer) {
  return .25 * (texelFetch(s, ivec3(base, layer), srcMip) +
                texelFetch(s, ivec3(base + ivec2(1, 0), layer), srcMip) +
                texelFetch(s, ivec3(base + ivec2(0, 1), layer), srcMip) +
                texelFetch(s, ivec3(base + ivec2(1, 1), layer), srcMip));
}
void main() {
  ivec3 p = ivec3(gl_GlobalInvocationID);
  if (p.x >= dstSize || p.y >= dstSize) return;
  ivec2 b = p.xy * 2;
  imageStore(dst0, p, box4(src0, b, p.z));
  imageStore(dst1, p, box4(src1, b, p.z));
  imageStore(dst2, p, box4(src2, b, p.z));
  imageStore(dst3, p, box4(src3, b, p.z));
}
)GLSL";
inline const std::string chartSampling = std::string(packetModeGLSL) + field::coastalRayPhaseGLSL + R"GLSL(
struct Chart { vec4 center,east,north; };
layout(std430,binding=2) readonly buffer ChartList {Chart chart[];};
layout(std430,binding=3) readonly buffer Bins {ivec2 ranges[];};
layout(std430,binding=4) readonly buffer Ids {int ids[];};
layout(binding=0) uniform sampler2DArray shape;
layout(binding=1) uniform sampler2DArray gradient;
layout(binding=4) uniform sampler2DArray shear;
layout(binding=6) uniform sampler2DArray motionField;
uniform float resolveWaves;
layout(std430,binding=5) readonly buffer StormEnergies {vec2 waveEnergy[];};
uniform int hasSeaState;
uniform float energyBlend, packetAge;
uniform dvec3 packetOrigin;
uniform vec3 packetAlong,packetAcross;
uniform vec4 packetModes[10];
// Mean-square slope each band carries, for moving filtered normals into
// roughness. Only the carrier fragment reads it.
uniform vec4 bandSlope;
const float periods[]=float[](2048.,557.,131.,6.1);
// Matches geology::hash on the CPU bit for bit.
uint oceanHash(uint n) {
  n^=n>>16u; n*=0x7feb352du; n^=n>>15u; n*=0x846ca68bu; return n^(n>>16u);
}
float latticeValue(ivec2 c,uint seed) {
  return float(oceanHash(uint(c.x)*73856093u^uint(c.y)*19349663u^seed*83492791u)>>8u)*(1./16777216.);
}
// Quintic value noise in [0,1] and its gradient per unit of p.
vec3 blendCell(ivec2 c,vec2 f,uint seed) {
  vec2 u=f*f*f*(f*(f*6.-15.)+10.), du=30.*f*f*(f-1.)*(f-1.);
  float a=latticeValue(c,seed), b=latticeValue(c+ivec2(1,0),seed),
        d=latticeValue(c+ivec2(0,1),seed), e=latticeValue(c+ivec2(1,1),seed);
  float k=a-b-d+e;
  return vec3(a+(b-a)*u.x+(d-a)*u.y+k*u.x*u.y,du*vec2(b-a+k*u.y,d-a+k*u.x));
}
vec3 blendNoise(vec2 p,uint seed) { return blendCell(ivec2(floor(p)),fract(p),seed); }
vec3 blendNoiseD(dvec2 p,uint seed) { return blendCell(ivec2(floor(p)),vec2(fract(p)),seed); }
vec3 oceanFace(vec3 d) {
  vec3 a=abs(d); int f; vec2 uv;
  if(a.x>=a.y && a.x>=a.z){f=d.x>0.?0:1;uv=vec2(d.x>0.?-d.z:d.z,-d.y)/a.x;}
  else if(a.y>=a.z){f=d.y>0.?2:3;uv=vec2(d.x,d.y>0.?d.z:-d.z)/a.y;}
  else {f=d.z>0.?4:5;uv=vec2(d.z>0.?d.x:-d.x,-d.y)/a.z;}
  return vec3(uv,f);
}
ivec2 chartBin(vec3 d) {
  vec3 face=oceanFace(d);
  int f=int(face.z);
  ivec2 q=clamp(ivec2((face.xy+1.)*48.),0,95);
  return ranges[(f*96+q.y)*96+q.x];
}
// Each band is read twice per chart: from its own variant, and from the next
// variant turned and shifted. Noise on a lattice shorter than the band's
// domain blends the two with cos/sin weights, which keeps the variance and
// leaves no translation that maps the field onto itself. The CPU mirror in
// planet_ocean.hpp applies the same taps. `filtered` lets the carrier fade
// a band's slope once its whole domain covers only a few pixels, and returns
// the slope variance it removed so the material roughens instead.
const float tapAngle[]=float[](.31,-.37,.43,-.29);
uniform int preciseLens, preciseDisplacement;
vec4 bilinearShape(vec3 st,int mip){
  ivec2 size=textureSize(shape,mip).xy;
  vec2 p=st.xy*vec2(size)-.5, f=fract(p);
  ivec2 ij=ivec2(floor(p)), mask=size-1;int z=int(st.z);
  return mix(mix(texelFetch(shape,ivec3(ij&mask,z),mip),texelFetch(shape,ivec3((ij+ivec2(1,0))&mask,z),mip),f.x),
             mix(texelFetch(shape,ivec3((ij+ivec2(0,1))&mask,z),mip),texelFetch(shape,ivec3((ij+1)&mask,z),mip),f.x),f.y);
}
void oceanBands(dvec3 n,float spacing,float across,vec4 exposure,vec4 bands,bool filtered,vec3 shore,vec2 shelf,out vec3 offset,out vec3 lean,out float crest,
                  out float compression,out vec3 velocity,out float lost) {
  const double R=WORLD_RADIUS_M;
  vec3 up=vec3(n);
  offset=vec3(0); lean=vec3(0); crest=0.; compression=0.; velocity=vec3(0);
  float fullLost=filtered?dot(bandSlope*exposure*exposure,vec4(1.)):0.;
  lost=fullLost;
  float resolve=resolveWaves*(1.-smoothstep(240.,360.,spacing));
  if(resolve>0.) {
    vec3 tx=normalize(cross(abs(up.z)<.9?vec3(0,0,1):vec3(0,1,0),up)),ty=cross(up,tx);
    mat2 derivative=mat2(0.),breakDerivative=mat2(0.);
    vec2 slopeSum=vec2(0), normGradient=vec2(0);
    ivec2 bin=chartBin(up); float sum=0.;
    vec4 removed=vec4(0); float gainSum=0.;
    for(int i=0;i<bin.y;++i) {
      int id=ids[bin.x+i]; Chart c=chart[id];
      vec3 delta=vec3((n-dvec3(c.center.xyz))*R);
      float dist=length(delta), r=dist/c.center.w;
      if(r>=1.) continue;
      float w=(1.-r*r)*(1.-r*r); sum+=w*w;
      // theta/sin(theta) to fourth order over the < 0.017 rad chart.
      float t2=dist*dist/(WORLD_RADIUS_M*WORLD_RADIUS_M);
      vec2 q=vec2(dot(delta,c.east.xyz),dot(delta,c.north.xyz))*(1.+t2/6.+t2*t2/30.)+
             vec2(c.east.w,c.north.w);
      vec2 phase=vec2(.0031*q.y+.0007*q.x,.0037*q.x-.0009*q.y);
      q+=vec2(2.8,2.3)*sin(phase);
      vec2 bend=vec2(2.8,2.3)*cos(phase);
      vec3 ex=c.east.xyz-up*dot(c.east.xyz,up), ey=c.north.xyz-up*dot(c.north.xyz,up);
      mat2 basis=mat2(dot(ex,tx),dot(ex,ty),dot(ey,tx),dot(ey,ty));
      mat2 warp=mat2(1.+bend.x*.0007,bend.y*.0037,bend.x*.0031,1.-bend.y*.0009);
      mat2 coords=warp*transpose(basis);
      vec2 dw=-4.*(1.-r*r)*vec2(dot(delta,tx),dot(delta,ty))/(c.center.w*c.center.w);
      normGradient+=w*dw;
      if(hasSeaState!=0) {
        float gain=sqrt(max(0.,mix(waveEnergy[id].x,waveEnergy[id].y,clamp(energyBlend,0.,1.))))/7.795;
        gainSum+=w*w*gain*gain;
      }
      for(int b=0;b<4;++b) {
        if(bands[b]==0.) continue;
        float lod=max(0.,log2(spacing*256./periods[b]));
        float filterWeight=1.-smoothstep(5.,8.,lod);
        if(filterWeight<=0.) {removed[b]+=w*w;continue;}
        // A band whose whole domain spans too few pixels reads as a tiled
        // print, especially foreshortened along the view ray. Transfer its
        // slope to roughness before periodic repetition becomes visible,
        // keeping low-altitude waves crisp while clearing 500 m - 3 km grids.
        float tileMetric=filtered?mix(across,sqrt(max(across,1.e-4)*max(spacing,across)),.35):across;
        float tiles=log2(tileMetric*256./periods[b]);
        float fadeStart=b==0?2.4:b==1?2.1:b==2?1.85:2.15;
        float fade=filtered?1.-smoothstep(fadeStart,fadeStart+1.35,tiles):1.;
        float slopeWeight=fade*exposure[b];
        removed[b]+=w*w*(1.-fade*fade);
        // Chop and ripple heights are centimetres; once their slopes have
        // gone to roughness the carrier skips their lookups.
        if(filtered && b>=2 && slopeWeight<=0.) continue;
        float lattice=.71*periods[b];
        float angle;
        vec2 gradAngle;
        if(filtered) {
          // Rotate the mixer lattice per band and keep both FFT variants active
          // so no patch collapses to a single bare periodic tile, and fade the
          // blend-weight gradient before the mixer lattice aliases.
          float mixTurn=.47*float(b)+.29*float(id%5)+.38;
          mat2 mixRot=mat2(cos(mixTurn),sin(mixTurn),-sin(mixTurn),cos(mixTurn));
          vec3 mixer=blendNoise((mixRot*q)/lattice,uint(id*4+b+17));
          float u=mixer.x;
          float s=u*u*(3.-2.*u);
          angle=.34+.89*s;
          float gradKeep=fade*(1.-smoothstep(1.2,3.2,lod));
          gradAngle=(.89*6.*u*(1.-u)*gradKeep/lattice)*(transpose(mixRot)*mixer.yz);
        } else {
          vec3 mixer=blendNoise(q/lattice,uint(id*4+b));
          // Each tap owns a share of the lattice outright, which halves the
          // lookups there; the blend between shares stays smooth.
          float ramp=clamp(2.*mixer.x-.5,0.,1.);
          angle=1.57079633*ramp*ramp*(3.-2.*ramp);
          gradAngle=1.57079633*12.*ramp*(1.-ramp)*mixer.yz/lattice;
        }
        // Gentle aperiodic macro domain warp on optical bands breaks residual
        // multi-tile translational symmetry while keeping !filtered physics
        // bit-identical to the CPU mirror.
        vec2 qBand=q;
        if(filtered && b>=1) {
          float warpScale=periods[b]*(b==1?1.37:b==2?1.61:2.13);
          float wTurn=.63*float(b)+.41;
          mat2 wRot=mat2(cos(wTurn),sin(wTurn),-sin(wTurn),cos(wTurn));
          vec2 wp=(wRot*q)/warpScale;
          vec2 drift=vec2(blendNoise(wp,uint(id*7+b+31)).x,
                          blendNoise(wp.yx+vec2(4.7,2.9),uint(id*7+b+59)).x)-.5;
          qBand+=drift*(periods[b]*(b==1?.14:b==2?.18:.22));
        }
        for(int tap=0;tap<2;++tap) {
          float turn=filtered
              ?(tap==0?(b==0?0.:b==1?.17:b==2?-.23:.31)
                      :(b==0?.52:b==1?-.71:b==2?.89:-1.07))
              :(tap==0?0.:tapAngle[b]);
          mat2 rot=mat2(cos(turn),sin(turn),-sin(turn),cos(turn)), back=transpose(rot);
          vec2 at=rot*qBand+(tap==0?vec2(0):periods[b]*vec2(.371,.613));
          float tapWeight=tap==0?cos(angle):sin(angle);
          vec2 tapGradient=(tap==0?-sin(angle):cos(angle))*gradAngle;
          if(abs(tapWeight)<1.e-5 && dot(tapGradient,tapGradient)<1.e-20) continue;
          if(shelf.x>0.) {
            // Each rotated FFT tap has its own incident spectral bearing.
            float a=.27*float(b)+.18*float((id+tap)%3);
            vec2 bearing=vec2(cos(a),sin(a)), local=back*bearing;
            float c=dot(ex*local.x+ey*local.y,shore);
            at+=bearing*coastalRayPhase(c,shelf.y,shelf.x);
          }
          vec3 st=vec3(at/periods[b]+.5/256.,((id+tap)%3)*4+b);
          vec4 s;
          if((preciseLens!=0 || preciseDisplacement!=0) && spacing<=.5 && !filtered) {
            int mip=int(lod);s=bilinearShape(st,mip);
            if(fract(lod)>.0001)s=mix(s,bilinearShape(st,mip+1),fract(lod));
          } else s=textureLod(shape,st,lod);
          vec4 g=textureLod(gradient,st,lod);
          vec2 xy=textureLod(shear,st,lod).rg;
          vec2 shift=back*s.xz;
          float weight=w*filterWeight*tapWeight*bands[b];
          offset+=weight*(ex*shift.x+ey*shift.y); crest+=weight*s.y;
          if(!filtered) {
            vec3 orbital=textureLod(motionField,st,lod).xyz;
            vec2 flow=back*orbital.xz;
            velocity+=weight*(ex*flow.x+up*orbital.y+ey*flow.y);
          }
          // Gradients in chart coordinates, including the moving tap weight.
          vec2 slopeQ=tapWeight*(back*g.xy)+s.y*tapGradient;
          mat2 strainQ=tapWeight*(back*mat2(g.z,xy.x,xy.y,g.w)*rot)+outerProduct(shift,tapGradient);
          slopeSum+=filterWeight*slopeWeight*(w*transpose(coords)*slopeQ+tapWeight*s.y*dw);
          mat2 change=filterWeight*slopeWeight*(w*basis*strainQ*coords+
                      outerProduct(basis*(tapWeight*shift),dw));
          derivative+=change;
          // Only resolved gravity crests break into white water. Capillary
          // roughness contributes to the optical normal.
          breakDerivative+=change*(b<2?1.:b==2?.64:.12);
        }
      }
    }
    float inv=inversesqrt(max(sum,1.e-10));
    // Sea state scales the blended surface, not the chart weights. A chart
    // that outweighed its neighbours would print its own tile.
    if(hasSeaState!=0) {
      float G=sqrt(gainSum)*inv;
      crest*=G; offset*=G; velocity*=G; derivative*=G; slopeSum*=G; breakDerivative*=G; removed*=G*G;
    }
    crest*=inv; offset*=inv; velocity*=inv;
    normGradient*=inv*inv;
    mat2 grad=mat2(1.)+derivative*inv-outerProduct(vec2(dot(offset,tx),dot(offset,ty)),normGradient);
    vec2 gradH=slopeSum*inv-crest*normGradient;
    if(bands.x>0. && hasSeaState!=0 && abs(packetAge)<48. && dot(n,packetOrigin)>.99999lf) {
      vec3 d=vec3((n-packetOrigin)*R);
      vec2 xy=vec2(dot(d,packetAlong),dot(d,packetAcross));
      mat2 basis=mat2(dot(packetAlong,tx),dot(packetAlong,ty),dot(packetAcross,tx),dot(packetAcross,ty));
      vec2 envSlope=-vec2((xy.x-7.6*packetAge)/57600.,xy.y/78400.);
      for(int i=0;i<10;++i) {
        vec4 m=packetModes[i];
        vec2 heading=normalize(m.xy);
        vec3 dir=packetAlong*heading.x+packetAcross*heading.y;
        vec2 at=xy;
        if(shelf.x>0.) at+=heading*coastalRayPhase(dot(dir,shore),shelf.y,shelf.x);
        vec4 v=packetMode(at.x,at.y,packetAge,m);
        float dh=dot(dir,up)*v.y+v.x;
        offset+=(dir-up*dot(dir,up))*v.y; crest+=dh;
        velocity+=up*v.z+dir*v.w;
        vec2 dhdq=v.x*envSlope+v.y*m.xy/.95;
        vec2 dsdq=v.y*envSlope-.95*v.x*m.xy;
        mat2 strain=outerProduct(basis*heading,basis*dsdq);
        grad+=strain*exposure.x;
        breakDerivative+=strain/inv*exposure.x;
        gradH+=basis*(dhdq+dsdq*dot(dir,up))*exposure.x;
      }
    }
    float J=determinant(grad);
    vec2 slope=mat2(grad[1].y,-grad[1].x,-grad[0].y,grad[0].x)*gradH/max(.13,J);
    offset*=resolve; crest*=resolve; velocity*=resolve;
    lean=(tx*slope.x+ty*slope.y)*resolve;
    compression=(1.-determinant(mat2(1.)+breakDerivative*inv))*resolve;
    if(filtered) {
      float resolvedLost=dot(bandSlope*exposure*exposure,removed*inv*inv);
      lost=mix(fullLost,resolvedLost,resolve);
    }
  }
}
void oceanSurface(dvec3 n,float spacing,float across,vec4 exposure,bool filtered,out vec3 offset,out vec3 lean,out float crest,
                  out float compression,out vec3 velocity,out float lost) {
  oceanBands(n,spacing,across,exposure,vec4(1),filtered,vec3(0),vec2(0,1),offset,lean,crest,compression,velocity,lost);
}
void oceanField(dvec3 n,float spacing,out vec3 offset,out vec3 lean,out float crest,out float compression,out vec3 velocity) {
  float lost;
  oceanSurface(n,spacing,spacing,vec4(1),false,offset,lean,crest,compression,velocity,lost);
}
)GLSL";
} // namespace planet::ocean
#include "planet_ocean_effects.hpp"
namespace planet::ocean {
// Co-registered stage, discharge, and bed motion. The chart follows the
// solver window and reads its real (unclipped) bed, including fresh edits.
inline const std::string shelfCompute = std::string("#version 460 core\n") +
                                        chartSampling + shelfBandGLSL + oceanTideGLSL +
                                        R"GLSL(
layout(local_size_x=8,local_size_y=8) in;
layout(binding=7) uniform sampler2D physicalBed;
layout(rgba16f,binding=0) writeonly uniform image2D stages;
layout(rgba16f,binding=1) writeonly uniform image2D motion;
uniform dvec3 anchor,east,north;
uniform ivec2 corner;
uniform float cell;
float bedAt(ivec2 cellID){return texelFetch(physicalBed,(corner+clamp(cellID,ivec2(0),ivec2(511)))&511,0).r;}
void main(){
  ivec2 pixel=ivec2(gl_GlobalInvocationID.xy), id=pixel*4+2;
  vec2 m=(vec2(pixel)*4.+2.-256.)*cell;
  dvec3 n=normalize(anchor+(east*double(m.x)+north*double(m.y))/WORLD_RADIUS_D);
  bool tidal=oceanTidalColumn(vec3(n));
  float level=tidal ? tideLevel(vec3(n)) : 0.;
  float depth=max(0.,level-bedAt(id));
  vec2 slope=vec2(bedAt(id+ivec2(6,0))-bedAt(id-ivec2(6,0)),
                  bedAt(id+ivec2(0,6))-bedAt(id-ivec2(0,6)))/(12.*cell);
  float grade=length(slope);
  dvec3 shore=(east*double(slope.x)+north*double(slope.y))/double(max(.055,grade));
  float total=0.,admitted=0.; vec2 discharge=vec2(0),flow=vec2(0);
  for(int b=0;b<4;++b){
    vec3 v;float k,fluxGain;
    float eta=shelfBandAt(n,shore,depth,grade,b,.5,v,k,fluxGain);
    total+=eta;
    float resolved=gridAdmission(k,depth,cell);
    admitted+=eta*resolved;
    vec2 horizontal=vec2(dot(v,vec3(east)),dot(v,vec3(north)));
    discharge+=resolved*horizontal*fluxGain*transportDepth(k,depth);
    flow+=horizontal*orbitalAtBed(shelfK0[b],depth);
  }
  float eta=breakerElevation(total,depth);
  float fraction=abs(total)>.00001?eta/total:1.;
  float roller=abs(total-eta);
  vec3 current=tidal ? tideCurrent(vec3(n),depth) : vec3(0);
  vec2 drift=vec2(dot(current,vec3(east)),dot(current,vec3(north)));
  imageStore(stages,pixel,vec4(eta+level,admitted*fraction+level,
                               discharge*fraction+drift*min(9.+level,depth)));
  imageStore(motion,pixel,vec4(flow+drift,roller,depth));
}
)GLSL";
// A dense polar patch in front of a shore observer carries the plunging
// curl of the coastal breaker. Its cross-section is a Catmull-Rom profile in
// units of breaker height, blended from a spilling to a plunging shape.
inline constexpr char breakerPatchGLSL[] = R"GLSL(
uniform vec4 patchPolar;   // inner radius, log(outer/inner), half angle, curl fade radius
uniform ivec2 patchDim;    // radial and angular vertex counts
uniform vec2 patchFwd;     // view heading in the clipmap's east/north chart
out vec4 curlInfo;         // profile parameter, plunge, whitewater, thin sheet
out vec3 curlNrm, curlOff;
out float curlW;
const vec2 curlSpill[12]=vec2[](vec2(0,1),vec2(.20,.99),vec2(.38,.96),vec2(.50,.92),vec2(.56,.88),vec2(.60,.84),
                                vec2(.66,.78),vec2(.80,.66),vec2(1.05,.48),vec2(1.50,.25),vec2(2.20,.08),vec2(3.20,0));
const vec2 curlPlunge[12]=vec2[](vec2(0,1),vec2(.40,1.07),vec2(.78,1.00),vec2(1.00,.80),vec2(.96,.64),vec2(.70,.76),
                                 vec2(.40,.76),vec2(.24,.60),vec2(.30,.36),vec2(.70,.15),vec2(1.60,.03),vec2(3.20,0));
vec2 curlPoint(int i,float plunge){return mix(curlSpill[clamp(i,0,11)],curlPlunge[clamp(i,0,11)],plunge);}
vec2 curlCurve(float t,float plunge){
  float u=clamp(t,0.,1.)*11.;
  int i=min(int(u),10);
  float f=u-float(i);
  vec2 p0=curlPoint(i-1,plunge),p1=curlPoint(i,plunge),p2=curlPoint(i+1,plunge),p3=curlPoint(i+2,plunge);
  return .5*(2.*p1+(p2-p0)*f+(2.*p0-5.*p1+4.*p2-p3)*f*f+(3.*p1-p0-3.*p2+p3)*f*f*f);
}
// Same phase law as coastalBreaker.
float patchPhase(vec2 coastUV,vec2 wxy,float time,out float depth,out float along){
  depth=textureLod(coastalMotion,coastUV,0.).w;
  float warpA=blendNoise(wxy*.019+vec2(3.7,1.9),911u).x-.5;
  float warpB=blendNoise(wxy*.053+vec2(11.3,5.1)+warpA*2.1,419u).x-.5;
  float warpC=blendNoise(wxy*.135+vec2(7.1,16.4)+warpB*1.5,227u).x-.5;
  float alongA=blendNoise(wxy*.024+vec2(19.4,8.2),733u).x;
  float alongB=blendNoise(wxy*.071+vec2(5.8,14.9),571u).x;
  along=clamp(.58*alongA+.42*alongB,0.,1.);
  float oblique=sin(wxy.x*.018+wxy.y*.014)*.24;
  return depth*.22+.88*warpA+.34*warpB+.11*warpC+oblique-time*.048+.24;
}
float breakerLift(float s,float depth,float along){
  float peak=pow(smoothstep(.18,.42,s),.76)*pow(1.-smoothstep(.42,.88,s),1.80);
  float trough=smoothstep(.02,.14,s)*(1.-smoothstep(.14,.28,s));
  float shoalEnv=smoothstep(.65,1.65,depth)*(1.-smoothstep(4.2,8.4,depth));
  return (1.82*peak-.32*trough)*shoalEnv*(.70+.80*smoothstep(.14,.84,along));
}
// Shoreward and vertical displacement of the curl relative to the smooth
// breaker, its profile parameter and whitewater cover. `lift` is the smooth
// breaker height the vertex already carries.
// Crests that reach the inner bar have already collapsed into whitewater.
float gForceBroken=0.;
float gCurlH=0.,gCrestH=0.;
vec4 curlShape(float ph,float depth,float along,float g,vec2 wxy,float time,
               out float lift,out float plunge,out float thin,out float width){
  const float sc=.42;
  float s=fract(ph);
  lift=breakerLift(s,depth,along);
  float crestH=breakerLift(sc,depth,along);
  float H0=crestH-breakerLift(.18,depth,along);
  width=min(3.2*H0,(sc-.07)/max(g,1.e-3));
  float trough=breakerLift(sc-width*g,depth,along);
  float H=crestH-trough;
  float t=(sc-s)/max(width*g,1.e-4);
  gCurlH=H; gCrestH=crestH;
  float breakZone=smoothstep(.75,1.55,depth)*(1.-smoothstep(5.2,7.8,depth));
  float rag=blendNoise(wxy*.29+vec2(4.1,7.3),283u).x;
  float crestUndul=.58*blendNoise(wxy*.068+vec2(13.2,4.7),461u).x+.42*blendNoise(wxy*.165+vec2(2.8,11.9),523u).x;
  // Sections of the crest on the center & right-center shoulder collapse into
  // voluminous churning whitewater; the left swell remains a deep backlit
  // emerald-jade curling wave with organic peak-and-dip undulation (zero pipe!).
  float breakNoise=.10*(blendNoise(wxy*.035+vec2(9.7,2.2),347u).x-.5)+.06*(crestUndul-.5)+.04*(rag-.5);
  float broken=max(gForceBroken,1.-smoothstep(.58,.66,along+breakNoise));
  plunge=breakZone*smoothstep(.38,.74,along)*(1.-broken)*(.52+.32*crestUndul+.10*rag);
  thin=0.;
  float amp=breakZone*smoothstep(.30,.85,H);
  if(t<=0. || t>=1. || amp<=0.) return vec4(0,0,t,0);
  vec2 c=curlCurve(t,plunge);
  float k=width/3.2;
  float dh=k*(c.x-3.2*t), dv=trough+H*c.y-lift;
  // Organic along-crest peak-and-dip relief breaks cylindrical pipe uniformity.
  float crestBell=smoothstep(0.,.22,t)*(1.-smoothstep(.55,.95,t));
  dv+=(crestUndul-.46)*H*.44*crestBell*(1.-broken*.45);
  // Active outer-bar break builds a voluminous tumbling heap of sunlit whitewater
  // billows; inner-bar broken bores stay flat so they never inflate a second mound
  // across the near emerald trough!
  vec2 q=wxy+vec2(.31,-.22)*time;
  float b1=blendNoise(q*.58+vec2(1.3,5.9),613u).x;
  float b2=blendNoise(q*1.45+vec2(b1*1.7,3.3),547u).x;
  float b3=blendNoise(q*3.4+vec2(b2*1.4,8.8),419u).x;
  float heap=.48*b1+.34*b2+.18*b3;
  float white=broken*breakZone*smoothstep(-.04,.04,t)*(1.-smoothstep(mix(.74,.38,gForceBroken),mix(1.00,.68,gForceBroken),t));
  float outerWhite=white*(1.-gForceBroken);
  float innerWhite=white*gForceBroken;
  dv+=outerWhite*H*(.18+.56*smoothstep(.16,.76,heap))+innerWhite*H*(.01+.04*heap);
  dh+=outerWhite*k*.58*(heap-.28)+innerWhite*k*.08*(heap-.45);
  // The thrown lip tears into irregular frothy tongues along the crest.
  float lipZone=smoothstep(.05,.18,t)*(1.-smoothstep(.32,.46,t));
  dh+=plunge*lipZone*k*.30*(rag-.45);
  // Light passes only where the water is thin just below the upper crest
  // (avoid lighting the whole front wall into a flat bright-green ribbon!).
  float spillThin=smoothstep(.04,.16,t)*(1.-smoothstep(.30,.52,t));
  float plungeThin=smoothstep(.10,.24,t)*(1.-smoothstep(.38,.54,t))+
                   .42*smoothstep(.50,.62,t)*(1.-smoothstep(.72,.88,t));
  thin=mix(spillThin,plungeThin,plunge)*(1.-white);
  return vec4(dh*amp,dv*amp,t,white*amp);
}
// Position on the curved sea of a point of the polar lattice, in fine
// lattice units.
dvec2 patchPoint(vec2 lat,out float r,out float v){
  float u=lat.x/float(patchDim.x-1);
  v=lat.y/float(patchDim.y-1)*2.-1.;
  r=patchPolar.x*exp(patchPolar.y*u);
  float a=v*patchPolar.z;
  vec2 dir=patchFwd*cos(a)+vec2(-patchFwd.y,patchFwd.x)*sin(a);
  return dvec2(dir*r);
}
float patchFade(float r,float v){
  return smoothstep(patchPolar.x,patchPolar.x+4.,r)*(1.-smoothstep(patchPolar.w,patchPolar.w*1.4,r))*
         (1.-smoothstep(.80,.95,abs(v)));
}
// Chart coordinates of the breaker noise and the window axes in that chart.
vec2 patchChart(dvec3 n,vec3 up,out vec2 chartE,out vec2 chartN){
  int cf=int(oceanFace(up).z);
  vec3 cE=cf==0?vec3(0,0,-1):cf==1?vec3(0,0,1):cf==5?vec3(-1,0,0):vec3(1,0,0);
  vec3 cN=cf==2?vec3(0,0,1):cf==3?vec3(0,0,-1):vec3(0,-1,0);
  dvec3 dat=n*WORLD_RADIUS_D;
  chartE=vec2(dot(waterEast,cE),dot(waterEast,cN));
  chartN=vec2(dot(waterNorth,cE),dot(waterNorth,cN));
  return vec2(mod(dot(dat,dvec3(cE)),2048.lf),mod(dot(dat,dvec3(cN)),2048.lf));
}
// Phase gradient of the breaker train: the shoreward direction and the
// phase change per metre.
vec2 patchShore(vec2 coastUV,vec2 wxy,vec2 chartE,vec2 chartN,float uvPerM,out float g){
  // A wide central difference keeps the crest frame continuous across the
  // bilinear depth texels.
  const float D=1.6;
  float dd,aa;
  float pE1=patchPhase(coastUV+vec2(D*uvPerM,0),wxy+D*chartE,clockTime,dd,aa);
  float pE0=patchPhase(coastUV-vec2(D*uvPerM,0),wxy-D*chartE,clockTime,dd,aa);
  float pN1=patchPhase(coastUV+vec2(0,D*uvPerM),wxy+D*chartN,clockTime,dd,aa);
  float pN0=patchPhase(coastUV-vec2(0,D*uvPerM),wxy-D*chartN,clockTime,dd,aa);
  vec2 grad=vec2(pE1-pE0,pN1-pN0)/(2.*D);
  g=length(grad);
  return g>1.e-4?-grad/g:vec2(1,0);
}
// Whether the curl can move the lattice near this point. Only those quads
// are refined; the rest of the patch stays at the coarse spacing.
float patchFlag(vec2 lat,out vec3 restP){
  float r,v;
  dvec2 xy=patchPoint(lat,r,v);
  dvec3 n=gridDirection(radial,east,north,xy);
  vec3 up=vec3(n);
  restP=vec3(WORLD_RADIUS_M*n-eyeD);
  if(patchFade(r,v)<=.001 || hasShelf==0 || waterWindow.w<=0.) return 0.;
  vec3 q=restP+waterEye;
  vec2 m=vec2(dot(q,waterEast),dot(q,waterNorth));
  vec2 edge=abs(m-waterWindow.xy)/max(1.,waterWindow.z);
  if(max(edge.x,edge.y)>=.985) return 0.;
  vec2 coastUV=.5+(m-waterWindow.xy)/(2.*waterWindow.z);
  float uvPerM=1./(2.*waterWindow.z);
  vec2 chartE,chartN;
  vec2 wxy=patchChart(n,up,chartE,chartN);
  float g;
  vec2 shore2=patchShore(coastUV,wxy,chartE,chartN,uvPerM,g);
  float depth0,along0,lift0,plunge,thin,width;
  float p0=patchPhase(coastUV,wxy,clockTime,depth0,along0);
  gForceBroken=0.;
  vec4 c0=curlShape(p0,depth0,along0,g,wxy,clockTime,lift0,plunge,thin,width);
  float crestDepth=textureLod(coastalMotion,coastUV-shore2*(max(c0.z,0.)*width*uvPerM),0.).w;
  // Extend active break into the right-center shoal (2.05..2.55 m) while gating r > 18 m
  // so no stray foreground lump ever forms in the near bottom-left trough!
  float outer=smoothstep(2.05,2.55,crestDepth)*(1.-smoothstep(5.8,6.8,crestDepth))*smoothstep(1.85,2.35,depth0)*smoothstep(16.,24.,r);
  return outer>.001 && c0.z>-.3 && c0.z<1.35 ? 1. : 0.;
}
void patchVertex(vec2 lat){
  const double R=WORLD_RADIUS_M;
  float r,v;
  dvec2 xy=patchPoint(lat,r,v);
  vec2 dir=vec2(xy)/r;
  // Filter the wave field as the clipmap level under this point does.
  float cheb=max(abs(dir.x),abs(dir.y))*r/innerSpacing;
  float spacing=max(.5,innerSpacing*exp2(max(0.,ceil(log2(max(cheb,1.)/64.)))));
  dvec3 n=gridDirection(radial,east,north,xy);
  vec3 up=vec3(n),offset,lean,velocity;
  float compression;
  oceanField(n,spacing,offset,lean,crest,compression,velocity);
  rest=vec3(R*n-eyeD);
  gCurlKeep=0.;
  rel=carrierPoint(vec2(xy),n,spacing,rest,offset,crest,shelter,seaDepth,roller,habitat);
  curlInfo=vec4(-1,0,0,0); curlNrm=up; curlOff=vec3(0); curlW=0.;
  float fade=patchFade(r,v);
  float gain=gBrkGain*fade;
  if(gain>.001) {
    vec3 q=rest+waterEye;
    vec2 m=vec2(dot(q,waterEast),dot(q,waterNorth));
    vec2 coastUV=.5+(m-waterWindow.xy)/(2.*waterWindow.z);
    float uvPerM=1./(2.*waterWindow.z);
    vec2 chartE,chartN;
    vec2 wxy=patchChart(n,up,chartE,chartN);
    const float d=.12;
    float depth0,along0,depthE,alongE,depthN,alongN,g;
    vec2 shore2=patchShore(coastUV,wxy,chartE,chartN,uvPerM,g);
    vec3 shore3=normalize(waterEast*shore2.x+waterNorth*shore2.y);
    float p0=patchPhase(coastUV,wxy,clockTime,depth0,along0);
    float pE=patchPhase(coastUV+vec2(d*uvPerM,0),wxy+d*chartE,clockTime,depthE,alongE);
    float pN=patchPhase(coastUV+vec2(0,d*uvPerM),wxy+d*chartN,clockTime,depthN,alongN);
    float lift0,liftE,liftN,plunge,thin,pl,th,width,wd;
    vec4 c0=curlShape(p0,depth0,along0,g,wxy,clockTime,lift0,plunge,thin,width);
    // Only the outer bar throws a curl; crests already over the inner bar
    // roll on as whitewater. Judge by the depth under the crest, so the whole
    // profile behind one crest shares the same fate.
    float crestDepth=textureLod(coastalMotion,coastUV-shore2*(max(c0.z,0.)*width*uvPerM),0.).w;
    // Extend active whitewater break across the shallower right-center shoulder while
    // gating r > 18 m so the near foreground seagrass trough stays 100% clean!
    float outer=smoothstep(2.05,2.55,crestDepth)*(1.-smoothstep(5.8,6.8,crestDepth))*smoothstep(1.85,2.35,depth0)*smoothstep(16.,24.,r);
    gForceBroken=1.-smoothstep(2.35,2.85,crestDepth);
    if(gForceBroken>0.) c0=curlShape(p0,depth0,along0,g,wxy,clockTime,lift0,plunge,thin,width);
#ifdef SPRAY_VEIL
    float veilT=outer<.01?-9.:c0.z, veilH=gCurlH, veilRise=(gCrestH-lift0)*gBrkGain, veilPl=plunge*outer;
#endif
    vec4 cEs=curlShape(pE,depthE,alongE,g,wxy+d*chartE,clockTime,liftE,pl,th,wd);
    vec4 cNs=curlShape(pN,depthN,alongN,g,wxy+d*chartN,clockTime,liftN,pl,th,wd);
    // Keep inner-bar broken bores clean so they never paint a white lump in the near trough.
    c0.xy*=outer*(1.-.82*gForceBroken);
    c0.w*=outer*(1.-gForceBroken);
    cEs.xy*=outer*(1.-.82*gForceBroken);
    cNs.xy*=outer*(1.-.82*gForceBroken);
    // Inside the inner bar the swell crest is a narrow cusp. Its full slope
    // draws a hard glassy seam across the near water at eye height, so only
    // the outer bar's curl carries it into the normal.
    liftE=mix(lift0,liftE,outer); liftN=mix(lift0,liftN,outer);
    // Outside the outer bar the profile parameter is reported as -9.
    c0.z=outer<.01?-9.:max(c0.z,-1.);
    plunge*=outer; thin*=outer;
    curlOff=(shore3*c0.x+up*c0.y)*gain;
    rel+=curlOff;
    vec3 tE=waterEast*d+(shore3*(cEs.x-c0.x)+up*(liftE+cEs.y-lift0-c0.y))*gain;
    vec3 tN=waterNorth*d+(shore3*(cNs.x-c0.x)+up*(liftN+cNs.y-lift0-c0.y))*gain;
    vec3 fd=cross(tE,tN)*sign(dot(cross(waterEast,waterNorth),up));
    curlNrm=normalize(mix(up,normalize(fd),fade));
    curlInfo=vec4(c0.z,plunge*fade,c0.w*fade,thin*fade);
    curlW=fade;
#ifdef SPRAY_VEIL
    // Spray torn off the lip: the strip seaward of the crest is folded up into
    // a curtain standing on the crest line and sheared back over the swell by
    // the offshore wind.
    const float T=.55;
    float k=clamp(-veilT/T,0.,1.);
    float rag=blendNoise(wxy*.11+vec2(clockTime*.06,2.7),811u).x;
    float puff=blendNoise(wxy*.038+vec2(5.3,clockTime*.03),823u).x;
    float energy=outer*fade*smoothstep(.40,1.15,veilH)*max(.85*veilPl,max(gForceBroken*.90,.28))*smoothstep(.28,.64,puff+.16*veilPl);
    if(veilT>-T-.2 && veilT<.2 && energy>.01) {
      // Subtle wind-feathered spindrift blown back off the breaking crest (zero tall repeating spikes).
      float plumeH=veilH*(.46+.74*veilPl)*(.46+.76*rag);
      vec3 seaward=-shore3;
      vec3 lipTop=rel-curlOff+shore3*(-veilT*width+.42*veilPl*width)+up*(veilRise+.04*veilH);
      vec3 p=lipTop+up*(k*plumeH*(1.-.34*k))+seaward*(plumeH*(.58+.82*rag)*pow(k,1.25))+
             shore3*(.12*plumeH*sin(6.2831*(rag+k)));
      veilRel=p;
      veilUp=up;
      veilUV=vec2(dot(vec2(xy),vec2(-shore2.y,shore2.x)),k*plumeH);
      veilAlpha=energy*smoothstep(0.,.08,k)*(1.-smoothstep(.26,.96,k))*(.85+.45*(1.-smoothstep(.05,.35,k)))*(1.-smoothstep(.0,.18,veilT));
      gl_Position=projection*vec4(dot(p,rightDir),dot(p,upDir),-dot(p,forwardDir),1.);
      return;
    }
#endif
  }
#ifdef SPRAY_VEIL
  veilAlpha=0.; veilRel=rel; veilUp=up; veilUV=vec2(0);
  gl_Position=vec4(0,0,-2,1);
  return;
#endif
  gl_Position=projection*vec4(dot(rel,rightDir),dot(rel,upDir),-dot(rel,forwardDir),1.);
}
uniform ivec2 latticeDim;   // vertex counts of the drawn lattice
uniform float latticeStride; // its spacing in fine lattice units
#if defined(PATCH_EVAL)
in vec2 latC[];
void main(){
  vec2 t=gl_TessCoord.xy;
  patchVertex(mix(mix(latC[0],latC[1],t.x),mix(latC[3],latC[2],t.x),t.y));
}
#elif defined(PATCH_POINTS)
// Coarse control lattice: where the curl is and which frustum planes the
// undisplaced point lies beyond, with room for the waves.
out vec2 latV;
out float flagV;
out vec4 sideV;
void main(){
  int i=gl_VertexID/latticeDim.y, j=gl_VertexID-i*latticeDim.y;
  latV=vec2(i,j)*latticeStride;
  vec3 p;
  flagV=patchFlag(latV,p);
  float x=dot(p,rightDir), y=dot(p,upDir), f=dot(p,forwardDir);
  float P0=projection[0][0], P1=projection[1][1];
  const float S=10.;
  sideV=vec4(step(S*(1.+P0),abs(x)*P0-f)*sign(x),step(S*(1.+P1),abs(y)*P1-f)*sign(y),step(S,-f),0.);
  gl_Position=vec4(0,0,0,1);
}
#else
void main(){
  int i=gl_VertexID/latticeDim.y, j=gl_VertexID-i*latticeDim.y;
  patchVertex(vec2(i,j)*latticeStride);
}
#endif
)GLSL";
// Refines the quads of the coarse lattice that carry the curl and drops
// those wholly outside the view.
inline constexpr char breakerPatchControl[] = R"GLSL(#version 460 core
layout(vertices=4) out;
in vec2 latV[];
in float flagV[];
in vec4 sideV[];
out vec2 latC[];
uniform float tessLevel;
// An edge is refined when either end carries the curl, so both quads that
// share it split it alike.
float edgeLevel(int a,int b){
  return max(flagV[a],flagV[b])>.5?tessLevel:1.;
}
void main(){
  latC[gl_InvocationID]=latV[gl_InvocationID];
  if(gl_InvocationID!=0) return;
  // A plane culls the quad when all four corners lie beyond it on one side.
  vec2 lo=min(min(sideV[0].xy,sideV[1].xy),min(sideV[2].xy,sideV[3].xy));
  vec2 hi=max(max(sideV[0].xy,sideV[1].xy),max(sideV[2].xy,sideV[3].xy));
  float behind=min(min(sideV[0].z,sideV[1].z),min(sideV[2].z,sideV[3].z));
  if(lo.x>.5 || hi.x<-.5 || lo.y>.5 || hi.y<-.5 || behind>.5) {
    gl_TessLevelOuter[0]=0.; gl_TessLevelOuter[1]=0.; gl_TessLevelOuter[2]=0.; gl_TessLevelOuter[3]=0.;
    gl_TessLevelInner[0]=0.; gl_TessLevelInner[1]=0.;
    return;
  }
  vec4 e=vec4(edgeLevel(0,3),edgeLevel(0,1),edgeLevel(1,2),edgeLevel(3,2));
  gl_TessLevelOuter[0]=e.x;
  gl_TessLevelOuter[1]=e.y;
  gl_TessLevelOuter[2]=e.z;
  gl_TessLevelOuter[3]=e.w;
  float m=max(max(e.x,e.y),max(e.z,e.w));
  gl_TessLevelInner[0]=m;
  gl_TessLevelInner[1]=m;
}
)GLSL";
// Spray veil off the breaker lip: wind-sheared translucent mist with no
// texture lookups, lit from behind when the camera faces the sun.
inline constexpr char sprayVeilFragment[] = R"GLSL(#version 460 core
uniform vec3 sun;
uniform float clockTime;
in vec3 veilRel,veilUp;
in vec2 veilUV;
in float veilAlpha;
layout(location=0) out vec4 color;
float vh(vec2 p){p=fract(p*vec2(.1031,.1030));p+=dot(p,p.yx+33.33);return fract((p.x+p.y)*p.x);}
float vn(vec2 p){vec2 i=floor(p),f=p-i;f=f*f*(3.-2.*f);
  return mix(mix(vh(i),vh(i+vec2(1,0)),f.x),mix(vh(i+vec2(0,1)),vh(i+vec2(1,1)),f.x),f.y);}
void main(){
  if(veilAlpha<=.002) discard;
  // Streaks run up and back along the shear; finer droplet clouds tear them.
  vec2 q=veilUV*vec2(.55,.75)+vec2(0,-clockTime*1.6);
  float w=.50*vn(q)+.28*vn(q*2.3+vec2(7.1,-clockTime*.9))+.14*vn(q*5.1+3.3)+.08*vn(q*11.+1.7);
  float streak=vn(vec2(veilUV.x*1.4,veilUV.y*.5-clockTime*.8));
  // Plumes have crisp, feathered edges; inside them droplet streaks run up
  // and back along the shear.
  float blot=vn(veilUV*vec2(1.6,1.2)+vec2(4.7+.8*w,-clockTime*.9));
  float plume=smoothstep(.44,.70,w*(.70+.36*streak)+.26*(blot-.5));
  float drops=vn(vec2(veilUV.x*5.2+2.4*w+1.5*blot,veilUV.y*2.4-clockTime*2.4));
  float fineDrops=vn(vec2(veilUV.x*15.+4.*drops,veilUV.y*6.5-clockTime*3.1));
  float a=veilAlpha*plume*(.58+.42*smoothstep(.25,.75,drops))*(.76+.24*fineDrops);
  if(a<=.002) discard;
  vec3 ray=normalize(veilRel);
  float day=smoothstep(-.08,.20,dot(veilUp,sun));
  float back=pow(max(0.,dot(ray,sun)),3.)*day;
  vec3 tint=(vec3(1.02,1.06,1.08)*(.22+.92*day)+back*vec3(1.25,1.12,.86))*(.90+.22*w);
  a=min(a*.84,.78);
  color=vec4(tint*a,a);
}
)GLSL";
enum class PatchStage { None, Points, Eval, Veil };
inline std::string carrierVertexSource(PatchStage stage) {
  std::string head = std::string("#version 460 core\n") +
                     (stage == PatchStage::Eval ? "layout(quads,equal_spacing,ccw) in;\n#define PATCH_EVAL\n"
                      : stage == PatchStage::Points ? "#define PATCH_POINTS\n"
                      : stage == PatchStage::None ? "layout(location=0) in vec3 grid;\n" : "") +
                     R"GLSL(
uniform mat4 projection;
uniform dvec3 eyeD, radial, east, north;
uniform vec3 forwardDir,rightDir,upDir;
uniform float innerSpacing;
out vec3 rel,rest;
out float crest, shelter, seaDepth, roller;
out vec2 habitat;
)GLSL";
  head += chartSampling + lensGridGLSL + coastalVertexGLSL;
  if (stage == PatchStage::Veil)
    return head +
           "#define SPRAY_VEIL\nout vec3 veilRel,veilUp;\nout vec2 veilUV;\nout float veilAlpha;\n" +
           breakerPatchGLSL;
  if (stage != PatchStage::None)
    return head + breakerPatchGLSL;
  return head + R"GLSL(
// The breaker patch covers this ring sector; sink the coarse sea under it.
uniform vec4 patchCut;     // inner radius, outer radius, half angle, enabled
uniform vec2 patchFwd;
void main(){
  const double R=WORLD_RADIUS_M;
  dvec2 xy=lensGrid(dvec2(grid.xy)*double(innerSpacing));
  dvec3 n=gridDirection(radial,east,north,xy);
  vec3 up=vec3(n), offset, lean,velocity;
  float compression;
  oceanField(n,max(.5,grid.z*innerSpacing),offset,lean,crest,compression,velocity);
  rest=vec3(R*n-eyeD);
  rel=carrierPoint(vec2(xy),n,max(.5,grid.z*innerSpacing),rest,offset,crest,shelter,seaDepth,roller,habitat);
  if(patchCut.w>0.) {
    vec2 p=vec2(xy);
    float r=length(p), cell=2.*max(.5,grid.z*innerSpacing);
    float a=abs(atan(dot(p,vec2(-patchFwd.y,patchFwd.x)),dot(p,patchFwd)));
    if(r>patchCut.x+cell && r<patchCut.y-cell && a*r<patchCut.z*r-cell) rel-=up*6.;
  }
  gl_Position=projection*vec4(dot(rel,rightDir),dot(rel,upDir),-dot(rel,forwardDir),1.);
}
)GLSL";
}
inline const std::string carrierVertex = carrierVertexSource(PatchStage::None);
inline std::string carrierFragmentSource(bool earlyZ = false,
                                         bool patch = false) {
  return std::string("#version 460 core\n") +
         (earlyZ ? "layout(early_fragment_tests) in;\n#define OCEAN_EARLY_Z\n"
                 : "") +
         (patch ? "#define BREAKER_PATCH\n" : "") +
         R"GLSL(
#ifdef BREAKER_PATCH
in vec4 curlInfo;
in vec3 curlNrm, curlOff;
in float curlW;
// The folded curl turns its winding over; every face of it is seen from air.
#define FRONT_FACING true
#else
#define FRONT_FACING gl_FrontFacing
#endif
in vec3 rel,rest;
in float crest,shelter,seaDepth,roller;
in vec2 habitat;
uniform dvec3 eyeD;
layout(location=0) out vec4 color;
layout(location=1) out float faceTag;
layout(binding=7) uniform sampler2D foamHistory;
uniform int foamActive;
uniform bool tagFaunaWater;
uniform float clockTime,rainWetness;
layout(binding=2) uniform sampler2D opaqueDepth;
layout(binding=3) uniform sampler2D opaqueColor;
uniform vec3 forwardDir,rightDir,upDir;
uniform mat4 projection;
uniform float nearZ, eyeAltitude, eyeClearance;
// The eye modulo 65,536 m per axis. With `rest` it gives a precise,
// world-anchored coordinate for foam detail.
uniform vec3 eyeCell;
 )GLSL" +
    chartSampling + localCoordinates + cloudSpace + pbrGLSL + skyProbeGLSL +
    shadowGLSL + farShadowGLSL + terrainLightGLSL + oceanGLSL +
    field::columnSampler + material_texture::stochasticGLSL + planetWaterGLSL + oceanTideGLSL +
    voxelVolumesGLSL + voxelSheetGLSL +
    R"GLSL(
layout(binding=27) uniform sampler2D coastalStage;
layout(binding=28) uniform sampler2D coastalMotion;
uniform int hasShelf;
// Crest energy of the last breaker sample; low stretches have spilled.
float gBrkAlong=1.;
vec4 fragBreaker(dvec3 n, vec2 coastUV, float depth, float time, out vec3 shore3, out float thin) {
  shore3=waterEast;
  thin=0.;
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
  gBrkAlong=along;
  // Match coastalBreaker: clean backlit translucent emerald-jade breaking wall on the
  // curling face (s = 0.22..0.60), crowned by a NARROW wind-torn pure-white spilling
  // crest lip (s = 0.35..0.47) that breaks into billowing whitewater toward center-right
  // while leaving the left wave face & outer dark swells (depth > 4.8 m) clean and glassy!
  float frontRise=smoothstep(.18,.42,s);
  float backDrop=1.-smoothstep(.42,.88,s);
  float peak=pow(frontRise,.76)*pow(backDrop,1.80);
  float shoalEnv=smoothstep(.65,1.65,depth)*(1.-smoothstep(4.2,8.4,depth));
  float breakZone=smoothstep(.75,1.55,depth)*(1.-smoothstep(5.2,7.8,depth));
  float modH=.70+.80*smoothstep(.14,.84,along);
  // Translucent backlit emerald window sits strictly on the concave FRONT face facing
  // the camera (s = 0.22..0.44) and cuts off cleanly at the crest (s = 0.46) so ZERO
  // bright green stripe ever leaks onto the dark slate back slope (s > 0.46)!
  float wall=smoothstep(.20,.37,s)*(1.-smoothstep(.42,.47,s))*breakZone*(.70+.60*along);
  float spillA=blendNoise(wxy*.38+vec2(1.4,6.3)+warpB*2.4,857u).x;
  float spillB=blendNoise(wxy*.96+vec2(9.2,2.8)+spillA*1.6,401u).x;
  float spillC=blendNoise(wxy*2.35+vec2(4.7,11.1)+spillB*1.4,619u).x;
  float raggedN=.46*spillA+.34*spillB+.20*spillC;
  float billow=smoothstep(.24,.78,raggedN);
  // Perturb phase s directly with multi-scale wind-torn turbulence so the curling crest
  // breaks into jagged frothy sea-spray fingers instead of a smooth painted stripe!
  float sJagged=s+(spillA-.5)*.072+(spillB-.5)*.042+(spillC-.5)*.024;
  float ridgeThin=smoothstep(.402,.426,sJagged)*(1.-smoothstep(.430,.450,sJagged));
  float lip=pow(peak,1.05)*ridgeThin*breakZone*(.40+.88*billow)*smoothstep(.22,.70,along+.34*(spillA-.5));
  // Localized billowing whitewater plunges spilling down the concave face in active breaking zones!
  float activePitch=smoothstep(.42,.78,along)*(1.-smoothstep(4.4,6.4,depth));
  // Whitewater spilling down the face drains in gravity streaks: fine across the
  // crest, long down the face, so the cascade reads as torn ribbons, not a sheet.
  vec2 shoreC=vec2(dot(shore3,cE),dot(shore3,cN));
  shoreC=dot(shoreC,shoreC)>1.e-6?normalize(shoreC):vec2(1.,0.);
  vec2 shoreT=vec2(-shoreC.y,shoreC.x);
  float streakN=blendNoise(vec2(dot(wxy,shoreT)*1.35,dot(wxy,shoreC)*.11)+vec2(spillA*1.7,3.1),547u).x;
  float streakF=blendNoise(vec2(dot(wxy,shoreT)*2.3,dot(wxy,shoreC)*.32)+vec2(streakN*1.3,7.7),389u).x;
  float streak=smoothstep(.50,.78,.62*streakN+.38*streakF);
  float spillCascade=smoothstep(.30,.40,sJagged)*(1.-smoothstep(.425,.448,sJagged))*breakZone*activePitch*smoothstep(.20,.66,raggedN);
  spillCascade*=mix(streak,1.,smoothstep(.385,.415,sJagged+.04*(streakN-.5)));
  // Where the wave is breaking, the top of the face carries a thick tumbling
  // whitewater mass; the cascade below it stays sparse torn ribbons.
  float massTop=smoothstep(.448,.478,sJagged-.03*(billow-.5));
  float mass=smoothstep(.350,.402,sJagged+.06*(spillB-.5))*(1.-massTop)*breakZone*activePitch*smoothstep(.34,.60,raggedN+.25*(along-.5));
  lip=clamp(max(max(lip*1.28,spillCascade*.95),mass),0.,1.);
  wall*=1.-.85*mass;
  // Modulate backlit wall translucency with wave-face turbulence for natural liquid glass depth.
  wall*=smoothstep(.24,.42,s)*(0.74+0.52*spillB);
  float bore=smoothstep(.06,.13,sJagged)*(1.-smoothstep(.15,.22,sJagged))*smoothstep(.22,1.10,depth)*(1.-smoothstep(1.6,2.8,depth))*modH*(.28+.72*spillA)*(.18+.82*smoothstep(.40,.80,along));
  // How thin the face is: zero in the thick trough, highest just under the lip.
  thin=pow(smoothstep(.25,.43,sJagged)*(1.-smoothstep(.43,.47,sJagged)),1.4)*breakZone*(.70+.45*along);
  return vec4(peak*shoalEnv*modH,wall,lip,bore);
}
vec2 shelfSlope(vec2 uv, float authority) {
  vec2 texel=1./vec2(textureSize(coastalStage,0));
  vec2 x=textureLod(coastalStage,uv+vec2(texel.x,0),0.).rg-
         textureLod(coastalStage,uv-vec2(texel.x,0),0.).rg;
  vec2 y=textureLod(coastalStage,uv+vec2(0,texel.y),0.).rg-
         textureLod(coastalStage,uv-vec2(0,texel.y),0.).rg;
  return (vec2(x.x,y.x)-authority*vec2(x.y,y.y))/(8.*waterGrid.z);
}
// Value noise on a lattice that wraps every 65,536 m, so `eyeCell` can jump
// by that period without moving the pattern.
float foamLattice(ivec3 c,int wrap) {
  c&=ivec3(wrap-1);
  return float(oceanHash(uint(c.x)*73856093u^uint(c.y)*19349663u^uint(c.z)*83492791u)>>8u)*(1./16777216.);
}
float foamValue(vec3 p,int wrap) {
  vec3 i=floor(p), f=p-i, u=f*f*(3.-2.*f);
  ivec3 c=ivec3(i);
  float a=mix(mix(foamLattice(c,wrap),foamLattice(c+ivec3(1,0,0),wrap),u.x),
              mix(foamLattice(c+ivec3(0,1,0),wrap),foamLattice(c+ivec3(1,1,0),wrap),u.x),u.y);
  float b=mix(mix(foamLattice(c+ivec3(0,0,1),wrap),foamLattice(c+ivec3(1,0,1),wrap),u.x),
              mix(foamLattice(c+ivec3(0,1,1),wrap),foamLattice(c+ivec3(1,1,1),wrap),u.x),u.y);
  return mix(a,b,u.z);
}
// Torn foam film from 16 m patches down to quarter-metre lace. An octave
// finer than about two pixels is replaced by its mean, and `contrast`
// reports how much variation survives the pixel footprint.
float foamTear(vec3 p,float footprint,out float contrast) {
  // Warp the lattice by its own coarse octave so no cell edge stays straight.
  p+=4.*vec3(foamValue(p*(1./16.)+vec3(.3,.7,.1),4096),foamValue(p*(1./16.)+vec3(.9,.2,.6),4096),
             foamValue(p*(1./16.)+vec3(.5,.4,.8),4096))-2.;
  float sum=0., norm=0., spread=0., scale=16., amp=1.;
  int wrap=4096;
  for(int i=0;i<7;++i) {
    float keep=1.-smoothstep(.3,.8,footprint/scale);
    sum+=amp*mix(.5,foamValue(p/scale+float(i)*vec3(.31,.17,.59),wrap),keep);
    spread+=amp*amp*keep*keep; norm+=amp;
    amp*=.62; scale*=.5; wrap*=2;
  }
  contrast=sqrt(spread)/norm*1.6;
  return clamp(.5+(sum/norm-.5)*1.9,0.,1.);
}
layout(binding=25) uniform sampler2D skyWeather;
layout(binding=26) uniform sampler2D atmosphereSky;
vec3 windowSky(vec3 ray,vec3 up){
  float mu=max(.001,dot(ray,up)), elev=asin(min(1.,mu));
  vec3 a=ray-up*mu,b=sun-up*dot(up,sun);
  float az=acos(clamp(dot(a,b)/max(.00001,length(a)*length(b)),-1.,1.))/3.14159265;
  vec2 at=vec2((.5+255.*az)/256.,(64.5+63.*sqrt(elev/1.57079633))/128.);
  vec3 clear=textureLod(atmosphereSky,at,0.).rgb;
  vec3 q=up*WORLD_RADIUS_KM+ray*(2.2/max(.06,mu)), dir=normalize(q);
  vec4 chart=textureLod(skyWeather,vec2(atan(dir.y,dir.x)*.15915494,asin(dir.z)*.31830989)+.5,0.);
  vec4 broad,bulk;cloudShape(coordinates(q,2.2),.65,broad,bulk);
  float mass=.45*broad.r+.36*bulk.r+.19*bulk.g-(.793-.585*chart.r);
  float cover=smoothstep(-.06,.15,mass);
  float day=smoothstep(-.10,.20,dot(up,sun));
  vec3 cloud=mix(vec3(.085,.125,.14),vec3(.48,.55,.52),(1.-smoothstep(-.06,.18,mass)))*day;
  return mix(clear+vec3(4.,3.6,2.8)*pow(max(0.,dot(ray,sun)),2200.)*day,cloud,cover);
}
// A thinning foam sheet breaks along isotropic curved shear filaments.
// Every octave is irrationally rotated and near-isotropic so grazing views
// from 2 m eye height never comb swash foam into diagonal streaks.
float foamLace(vec2 p,vec2 wind,float footprint) {
  vec2 side=vec2(-wind.y,wind.x);
  vec2 windChart=vec2(dot(p,wind),dot(p,side));
  vec2 broad=vec2(blendNoise(p*.063,173u).x,blendNoise(p*.079,391u).x)-.5;
  vec2 q=windChart+broad*4.2;
  vec3 foldField=blendNoise(q*.72,557u);
  float fold=foldField.x;
  vec2 swirl=vec2(-foldField.z,foldField.y);
  vec2 q1=mat2(.80,-.60,.60,.80)*q;
  vec2 q2=mat2(.36,.933,-.933,.36)*q;
  float thread=blendNoise(q1*1.65+vec2(fold,1.-fold)*1.1+swirl*.72,619u).x;
  float fringe=blendNoise(q2*3.55+vec2(thread,-fold)*1.55,433u).x;
  // Centimetre-scale air pockets perforate the film even where the roller
  // saturates. Filter the holes to their fractional area before minification.
  vec2 torn=q*8.6+vec2(thread,fringe)*2.7;
  float pores=blendNoise(torn,719u).x;
  float grain=blendNoise(mat2(.60,.80,-.80,.60)*torn*2.65+pores*.88,359u).x;
  // Raft margins fray through their own pores instead of ending on a contour.
  float mass=.52*fold+.30*thread+.18*fringe+.15*(pores-.5)+.07*(grain-.5);
  float raft=smoothstep(.46,.82,mass);
  float ridge=abs(.63*fringe+.37*pores-.49);
  float seam=(1.-smoothstep(.016,.10,ridge))*smoothstep(.24,.60,grain);
  vec2 webQ=mat2(.80,-.60,.60,.80)*q*1.18+vec2(fold,thread)*2.2;
  vec3 cellField=blendNoise(webQ*1.85,313u);
  float cellA=cellField.x;
  float cellB=blendNoise(mat2(.52,-.854,.854,.52)*webQ*3.75+vec2(cellA,-cellA)*.8+vec2(-cellField.z,cellField.y)*.55,677u).x;
  float webLine=(1.-smoothstep(.014,.095,abs(.62*cellA+.38*cellB-.50)))*smoothstep(.26,.64,pores+.25*grain);
  float holes=smoothstep(.28,.70,.62*pores+.38*grain);
  float froth=mix(.20+.80*holes,.64,smoothstep(.016,.10,footprint));
  float lace=raft*froth+max(seam*(.26+.65*thread),webLine*(.44+.55*fold))*(1.-raft*.76);
  if(footprint<.045) {
    vec2 bubbles=q*108.+vec2(grain,pores)*3.7;
    float air=blendNoise(bubbles,491u).x;
    float speck=blendNoise(bubbles*2.16+air,883u).x;
    float film=smoothstep(.22,.71,.66*air+.34*speck);
    lace*=mix(.27+1.03*film,.82,smoothstep(.0025,.045,footprint));
  }
  return mix(clamp(lace,0.,1.),.31,smoothstep(.20,1.4,footprint));
}
// A spent swash sheet opens into wide clear-water pools (1.5-3 m wide) framed
// by crisp, isotropic bright-white lacy foam strands so grazing 2 m views read
// as authentic coastal foam webs over glassy water rather than grey streaks.
vec2 foamNet(vec2 p,float footprint) {
  vec2 q=mat2(.866,-.5,.5,.866)*p;
  vec3 drift=blendNoise(q*.095+vec2(2.7,9.1),859u);
  vec3 cells=blendNoise(q*.28+vec2(-drift.z,drift.y)*1.25+drift.x*vec2(1.4,-.9),941u);
  vec3 lobes=blendNoise(mat2(.60,.80,-.80,.60)*q*.66+vec2(-cells.z,cells.y)*.70+vec2(3.1,7.4),263u);
  float field=.60*cells.x+.40*lobes.x;
  float seen=1.-smoothstep(.45,1.8,footprint);
  // Keep 75%+ of spent swash as open glassy dark-emerald water windows!
  float sheet=smoothstep(.60,.80,field);
  float rimA=1.-smoothstep(.014,.068+.042*footprint,abs(field-.46));
  float rimB=(1.-smoothstep(.012,.054+.036*footprint,abs(lobes.x-.48)))*smoothstep(.34,.66,cells.x);
  float rim=max(rimA,rimB*.78);
  return mix(vec2(.52,0.),vec2(sheet,rim),seen);
}
// Isotropic micro-bubble field from 16 mm clusters down to 1.3 mm bubbles,
// in double precision on the chart. Each octave relaxes to its mean before
// the pixel spans it. Returns the field in [0,1] and the fine speckle.
vec2 microFroth(dvec2 at,float footprint) {
  const float freq[4]=float[](61.,143.,331.,757.);
  const float amp[4]=float[](.42,.28,.18,.12);
  float field=0., speck=0.;
  dvec2 q=at;
  for(int i=0;i<4;++i) {
    float seen=1.-smoothstep(.14,.42,footprint*freq[i]);
    float v=.5;
    if(seen>0.) v=mix(.5,blendNoiseD(q*double(freq[i])+dvec2(.37*float(i),.71*float(i)),541u+uint(i)*97u).x,seen);
    field+=amp[i]*v;
    if(i>=2) speck+=(v-.5)*(i==2?.6:.4);
  }
  return vec2(clamp(.5+(field-.5)*2.4,0.,1.),speck);
}
// Read either side of the interface from the opaque snapshot. A miss
// leaves the sky probe or the deep-water radiance as the boundary condition.
vec3 traceBoundary(vec3 dir,vec3 fallback){
  float distance=.24,previous=.1;
  for(int i=0;i<16;++i){
    vec3 p=rel+dir*distance;
    float f=dot(p,forwardDir);
    if(f<nearZ)break;
    vec4 clip=projection*vec4(dot(p,rightDir),dot(p,upDir),-f,1.);
    vec2 uv=clip.xy/clip.w*.5+.5;
    if(any(lessThan(uv,vec2(0))) || any(greaterThanEqual(uv,vec2(1)))) break;
    float z=textureLod(opaqueDepth,uv,0.).r;
    float error=f-nearZ/max(z,1.e-10);
    if(error>=0.){
      float hit=1.-smoothstep(.24,max(.25,distance-previous),error);
      return mix(fallback,textureLod(opaqueColor,uv,0.).rgb,hit);
    }
    previous=distance;distance=distance*1.46+.24;
  }
  return fallback;
}
vec2 rainSlope(vec2 p,float t) {
  vec2 cell=floor(p),f=fract(p),gradient=vec2(0);
  for(int y=-1;y<=1;++y)for(int x=-1;x<=1;++x) {
    ivec2 id=ivec2(cell)+ivec2(x,y);
    float cycle=t*2.3+latticeValue(id,731u);
    uint event=uint(int(floor(cycle)));
    vec2 drop=vec2(latticeValue(id,event+17u),latticeValue(id,event+93u));
    vec2 v=f-vec2(x,y)-drop;
    float r=length(v),age=fract(cycle),front=r-age*.78;
    gradient+=v/max(.025,r)*cos(front*48.)*exp(-120.*front*front)*(1.-age);
  }
  return gradient;
}
void main() {
#ifndef OCEAN_EARLY_Z
  // The shader may discard, so the hardware tests depth only after shading.
  // A fragment behind the opaque snapshot fails the GREATER test against a
  // buffer that only grows from it; skip its shading.
  if(gl_FragCoord.z<=texelFetch(opaqueDepth,ivec2(gl_FragCoord.xy),0).r) discard;
#endif
  dvec3 n=normalize(dvec3(rest)+eyeD);
  vec3 radial=vec3(n);
#ifndef OCEAN_EARLY_Z
  if(radial.y>.99 && max(abs(radial.x),abs(radial.z))*WORLD_RADIUS_M<15360.*radial.y) discard;
  if(voxelCount>0 && sculptSheet(rel,radial)) discard;
#endif
  // A folded wave lip or stepped shoreline quad viewed from air must never
  // enter the underwater Snell's window path or tag the underwater fog mask.
  bool undersideView=!FRONT_FACING && (eyeClearance<.08 || dot(rel,radial)>.02);
  faceTag=undersideView?-1.:1.;
  vec3 view=normalize(-rel);
  // Pixel footprint on the undisplaced sea, along its long axis. Screen
  // derivatives of the displaced mesh are constant per triangle and would
  // print the mesh into every filtered lookup.
  float pixelAngle=2./(projection[1][1]*float(textureSize(opaqueDepth,0).y));
  float across=length(rel)*pixelAngle, footprint=across/max(abs(dot(view,radial)),.03);
  vec3 offset,lean,velocity;
  float h,compression,lost;
  // Short-wave slopes survive into shallower water than swell. The resolved
  // shoaled surface supplies the geometric normal at a breaking crest.
  float inland=1.-.95*max(habitat.x,habitat.y);
  vec4 exposure=smoothstep(vec4(0),vec4(36.,18.,4.,.6),vec4(seaDepth))*inland;
  // Filter along the long axis of the footprint; judge visible tiling by
  // the pixel spacing across it.
  oceanSurface(n,max(.035,footprint*.8),max(.035,across),exposure,true,offset,lean,h,compression,velocity,lost);
  // Slope the pixel can no longer resolve widens the highlight instead.
  float slopeVariance=.0013+lost;
  float roughness=pow(2.*slopeVariance,.25);
#ifdef BREAKER_PATCH
  LiveWater live=liveWater(rel-curlOff);
#else
  LiveWater live=liveWater(rel);
#endif
  // As in the vertex stage, the simulated window replaces only shallow sea.
  // Offshore its ripples add to the waves instead of masking rain and chop.
  float replaced=live.weight*(1.-smoothstep(12.,35.,seaDepth));
  vec3 normal=normalize(radial-lean-live.weight*(waterEast*live.slope.x+waterNorth*live.slope.y));
  vec4 brk=vec4(0);
  float brkThin=0.;
  vec3 brkShore=waterEast;
  if(hasShelf!=0 && seaDepth<25. && live.weight>.001) {
    vec2 metres=(live.cells-waterGrid.xy)*waterGrid.z;
    vec2 uv=.5+(metres-waterWindow.xy)/(2.*waterWindow.z);
    float authority=1.-smoothstep(6.,9.,seaDepth);
    vec2 slope=shelfSlope(uv,authority)+authority*live.slope;
    float chopKeep=mix(.52,.92,smoothstep(1.2,8.5,seaDepth));
    vec3 coastNormal=normalize(radial-waterEast*slope.x-waterNorth*slope.y-chopKeep*lean);
    float shelfW=live.weight*(1.-smoothstep(18.,25.,seaDepth));
    float brkW=shelfW*(1.-max(habitat.x,habitat.y));
    brk=fragBreaker(n,uv,seaDepth,clockTime,brkShore,brkThin)*brkW;
    brkThin*=brkW;
#ifdef BREAKER_PATCH
    // The patch carries the breaker's real slope in curlNrm.
    coastNormal=normalize(coastNormal+brkShore*(brk.y*1.42+brk.z*.96)*(1.-curlW));
#else
    coastNormal=normalize(coastNormal+brkShore*(brk.y*1.42+brk.z*.96));
#endif
    normal=normalize(mix(normal,coastNormal,shelfW));
  }
  float local=max(smoothstep(.35,.86,habitat.x),smoothstep(.15,.6,habitat.y));
  float lakeLocal=smoothstep(.15,.6,habitat.y);
  if(local>.01) {
    Sea wind=seaSurface(vec3(n*WORLD_RADIUS_M),radial,footprint/max(abs(dot(view,radial)),.1),.70,.4);
    vec3 localNormal=normalize(mix(normal,wind.normal-live.weight*(waterEast*live.slope.x+waterNorth*live.slope.y),local*.88));
    // Sheltered alpine rift lakes carry glassy sky & basalt-cliff mirror reflections
    // broken only by delicate aperiodic cat's-paw wind ripple streaks.
    if(lakeLocal>.01) {
      vec3 calmLake=normalize(mix(localNormal,radial,.68*lakeLocal));
      localNormal=mix(localNormal,calmLake,lakeLocal);
    }
    normal=localNormal;
    roughness=mix(roughness,mix(.224,.042,lakeLocal),local);
  }
  vec2 localXY=gridXY(n*WORLD_RADIUS_D);
  // Shore observers can see the carrier outside the rolling spray grid.
  // Keep foam and capillary slopes anchored even when that grid is asleep.
  vec3 chart=oceanFace(radial);
  int face=int(chart.z);
  vec3 chartEast=face==0?vec3(0,0,-1):face==1?vec3(0,0,1):face==5?vec3(-1,0,0):vec3(1,0,0);
  vec3 chartNorth=face==2?vec3(0,0,1):face==3?vec3(0,0,-1):vec3(0,-1,0);
  dvec3 datum=n*WORLD_RADIUS_D;
  dvec2 absoluteXY=dvec2(dot(datum,dvec3(chartEast)),dot(datum,dvec3(chartNorth)));
  vec2 shoreXY=vec2(absoluteXY);
  vec2 wind=vec2(dot(wind10,chartEast),dot(wind10,chartNorth));
  wind=length(wind)>.01?normalize(wind):vec2(.8,.6);
  // Capillaries persist seaward of the first breaker. At a coarse chart's
  // dry edge the depth-tested water surface still catches the breeze.
  float shoreWind=(1.-smoothstep(35.,95.,max(0.,seaDepth)))*(.65+.35*smoothstep(.08,1.4,seaDepth));
  if(shoreWind>.01 && footprint<1.8) {
    vec2 crosswind=vec2(-wind.y,wind.x);
    dvec2 windFrame=dvec2(dot(absoluteXY,dvec2(wind)),dot(absoluteXY,dvec2(crosswind)));
    windFrame.x-=.38lf*double(clockTime);
    const mat2 sR0=mat2(.9397,.3420,-.3420,.9397);
    const mat2 sR1=mat2(.7431,-.6691,.6691,.7431);
    const mat2 sR2=mat2(.4067,.9135,-.9135,.4067);
    const dmat2 sdR0=dmat2(.9397lf,.3420lf,-.3420lf,.9397lf);
    const dmat2 sdR1=dmat2(.7431lf,-.6691lf,.6691lf,.7431lf);
    const dmat2 sdR2=dmat2(.4067lf,.9135lf,-.9135lf,.4067lf);
    float bend=.65*blendNoise(sR1*(shoreXY*.12),727u).x+.35*blendNoise(sR2*(shoreXY*.037)+vec2(3.1,1.7),733u).x;
    // On the open coast shelf the ripples are short, near-isotropic cells; the
    // stretched wind streaks of sheltered water read as bands from eye height.
    double iso=double(hasShelf!=0 && !undersideView?live.weight*(1.-max(habitat.x,habitat.y)):0.);
    vec3 midChop=blendNoiseD(sdR2*(windFrame*mix(dvec2(.28,.56),dvec2(.62,.50),iso))+dvec2(bend*.85,-bend*.55),613u);
    vec3 ruffle=blendNoiseD(sdR1*(windFrame*mix(dvec2(.81,1.7),dvec2(1.9,1.6),iso))+dvec2(bend*1.1+midChop.x*.9,midChop.x*.7),347u);
    vec3 waves=blendNoiseD(sdR0*(windFrame*mix(dvec2(2.8,5.3),dvec2(5.6,5.0),iso))+dvec2(bend*2.2+ruffle.x*.85,-ruffle.x*.65),977u);
    vec2 gW=transpose(sR0)*waves.yz, gR=transpose(sR1)*ruffle.yz, gM=transpose(sR2)*midChop.yz;
    vec2 slope=((wind*gW.x*.105+crosswind*gW.y*.165)*(1.-smoothstep(.036,.28,footprint))+
                (wind*gR.x*.115+crosswind*gR.y*.155)*(1.-smoothstep(.16,.85,footprint))+
                (wind*gM.x*.095+crosswind*gM.y*.135)*(1.-smoothstep(.45,1.65,footprint))*(1.-.55*float(iso)))*shoreWind;
    normal=normalize(normal-chartEast*slope.x-chartNorth*slope.y);
  }
  float chopWind=foamActive!=0?smoothstep(10.,26.,length(wind10))*shelter*(1.-replaced):0.;
  if(foamActive!=0 && rainWetness>.01 && footprint<.14) {
    vec2 pock=rainSlope((localXY+vec2(gridKey))*2.6,clockTime);
    normal=normalize(normal-(gridEast*pock.x+gridNorth*pock.y)*(.085*rainWetness*(1.-smoothstep(.025,.14,footprint))*(1.-replaced)*(1.-.45*chopWind)));
  }
  // Wind chop finer than the ripple band resolves near the eye: crests
  // stretched across the wind, drifting downwind at their deep-water phase
  // speed. Each octave uses an irrationally rotated lattice and domain warp
  // so no square value-noise pillows ever print into the sun glint.
  if(chopWind>0. && footprint<.5) {
    vec2 plane=localXY+vec2(gridKey);
    vec2 downwind=vec2(dot(wind10,gridEast),dot(wind10,gridNorth));
    downwind/=max(.001,length(downwind));
    vec2 side=vec2(-downwind.y,downwind.x), chop=vec2(0);
    const mat2 chopRot[3]=mat2[](
        mat2(.9759,.2181,-.2181,.9759),
        mat2(.8387,-.5446,.5446,.8387),
        mat2(.6157,.7880,-.7880,.6157));
    float wavelength=1.2;
    vec2 warp=vec2(0);
    for(int o=0;o<3;++o) {
      float fade=1.-smoothstep(.1,.4,footprint/wavelength);
      if(fade<=0.) break;
      vec2 q=plane-downwind*(sqrt(1.56*(WORLD_GRAVITY/9.81)*wavelength)*clockTime);
      vec2 u=vec2(dot(q,downwind),.45*dot(q,side))/wavelength;
      vec3 nz=blendNoise(chopRot[o]*u+warp+vec2(5.3,1.7)*float(o),811u+uint(o));
      vec2 g=transpose(chopRot[o])*nz.yz;
      chop+=(downwind*g.x+side*(.45*g.y))*(.15*fade);
      warp=vec2(nz.x-.5,g.x*.25)*.85;
      wavelength*=.45;
    }
    normal=normalize(normal-(gridEast*chop.x+gridNorth*chop.y)*chopWind);
  }
  // Aperiodic wind-gust slicks and band-limited macro swell groups keep
  // mid/high-altitude open ocean (300 m - 5 km) richly organic once shorter
  // periodic FFT bands transfer their slope variance into roughness.
  float macroSea=inland*smoothstep(22.,120.,seaDepth)*smoothstep(.25,1.2,footprint)*(1.-smoothstep(180.,480.,footprint));
  if(macroSea>.005) {
    vec2 crosswind=vec2(-wind.y,wind.x);
    vec2 wPos=vec2(dot(shoreXY,wind),dot(shoreXY,crosswind));
    const mat2 mR0=mat2(.9205,.3907,-.3907,.9205);
    const mat2 mR1=mat2(.6293,-.7771,.7771,.6293);
    const mat2 mR2=mat2(.3256,.9455,-.9455,.3256);
    float w2=1.-smoothstep(.14,.42,footprint/2200.);
    float w1=1.-smoothstep(.14,.42,footprint/680.);
    float w0=1.-smoothstep(.14,.42,footprint/195.);
    vec3 m2=blendNoise(mR2*(wPos*vec2(1./2200.,1./1350.)),1301u);
    vec3 m1=blendNoise(mR1*(wPos*vec2(1./680.,1./420.))+vec2(m2.x*1.4,-m2.x*.9),1307u);
    vec3 m0=blendNoise(mR0*(wPos*vec2(1./195.,1./125.))+vec2(m1.x*1.3,m2.x*.8),1319u);
    float slick=(m2.x-.5)*.45*w2+(m1.x-.5)*.38*w1+(m0.x-.5)*.28*w0;
    roughness=clamp(roughness*(1.+macroSea*slick*.46),.025,.65);
    vec2 g2=(transpose(mR2)*m2.yz)*(.010*w2);
    vec2 g1=(transpose(mR1)*m1.yz)*(.015*w1);
    vec2 g0=(transpose(mR0)*m0.yz)*(.018*w0);
    vec2 gTot=(g2+g1+g0)*macroSea;
    vec2 slopeM=wind*gTot.x+crosswind*gTot.y;
    normal=normalize(normal-chartEast*slopeM.x-chartNorth*slopeM.y);
  }
#ifdef BREAKER_PATCH
  // Carry the ripples and swell slopes onto the curl's geometric frame.
  float curlT=curlInfo.x, curlPl=curlInfo.y;
  float onBar=curlW*step(-1.5,curlT);
  float inCurl=onBar*step(0.,curlT)*step(curlT,1.);
  // Along the crest in metres, for texture that rides the curl.
  vec2 crestC=vec2(dot(brkShore,chartEast),dot(brkShore,chartNorth));
  crestC=dot(crestC,crestC)>1.e-6?normalize(crestC):vec2(1,0);
  float alongM=dot(shoreXY,vec2(-crestC.y,crestC.x));
  {
    vec3 cn=normalize(curlNrm);
    vec3 detail=normal-radial*dot(normal,radial);
    // Ripples are anchored to the rest surface, so they stretch into streaks
    // up a steep face; damp them there and give the face its own chop.
    float steep=onBar*smoothstep(.20,.70,1.-dot(cn,radial));
    normal=normalize(cn+(detail-cn*dot(detail,cn))*(1.-.45*inCurl*curlPl)*(1.-.75*steep));
    float face=onBar*smoothstep(-.10,.02,curlT)*(1.-smoothstep(1.2,1.5,curlT));
    if(face>0. && across<.30) {
      vec2 fq=vec2(alongM*.85,curlT*4.2-clockTime*.30);
      vec3 c1=blendNoise(fq+vec2(3.1,7.7),733u);
      vec3 c2=blendNoise(mat2(.8,-.6,.6,.8)*(fq*2.4)+c1.x*1.3,587u);
      vec3 c3=blendNoise(mat2(.36,.93,-.93,.36)*(fq*5.3)+c2.x*1.1,661u);
      vec2 grad=c1.yz*.55+mat2(.8,.6,-.6,.8)*c2.yz*.30*(1.-smoothstep(.08,.25,across))+
                mat2(.36,-.93,.93,.36)*c3.yz*.15*(1.-smoothstep(.04,.12,across));
      vec3 t1=cross(cn,brkShore);
      t1=dot(t1,t1)>1.e-6?normalize(t1):normalize(cross(cn,radial+vec3(.01,0,0)));
      vec3 t2=cross(t1,cn);
      normal=normalize(normal+(t1*grad.x+t2*grad.y)*.26*face);
    }
  }
  // Over a plunging or collapsed section the curl decides where the water is
  // white: a torn fringe along the thrown lip, a clear barrel beneath it.
  // On the outer bar the curl owns the whitewater: a torn fringe along the
  // thrown lip, a thin spill along an unbroken crest, solid billows where the
  // section has collapsed. The back of the swell stays clean.
  // Crisp, ragged wind-torn frothy crest tips along the upper breaking lip
  // (curlT ~ 0.04..0.24), leaving the deep backlit emerald wall below clean!
  float lipFringe=curlPl*smoothstep(.08,.16,curlT)*(1.-smoothstep(.20,.28,curlT));
  float spillFringe=(1.-smoothstep(.018,.075,abs(curlT-.03)))*(1.-.45*curlPl);
  float fringe=max(lipFringe*.88,spillFringe*.82);
  brk.z=mix(brk.z,max(curlInfo.z,fringe*.72),onBar);
  // Broken, organic frothy foam crowns & lacy spill tongues along the upper lip
  // (domain-warped and irregular — zero uniform parallel yarn stripes, zero flat green ribbon!).
  float lipRib=0.;
  if(onBar>0. && across<.40) {
    float lipWarp=blendNoise(vec2(alongM*.44,curlT*2.4)+vec2(5.1,2.2),271u).x-.5;
    float tJit=curlT+lipWarp*.14;
    float lipBand=smoothstep(.02,.08,tJit)*(1.-smoothstep(.16,.28,tJit));
    float tuftA=blendNoise(vec2(alongM*.95+lipWarp*2.8,curlT*2.6-clockTime*.10),383u).x;
    float tuftB=blendNoise(vec2(alongM*2.8+tuftA*2.2,curlT*5.2-clockTime*.16),397u).x;
    float tuft=smoothstep(.42,.74,.54*tuftA+.46*tuftB);
    float density=mix(.45,.90,curlPl)*(1.-smoothstep(.20,.40,across));
    lipRib=tuft*lipBand*onBar*density;
  }
  brkThin=mix(brkThin,curlInfo.w,onBar);
  float barrel=inCurl*curlPl*smoothstep(.30,.42,curlT)*(1.-smoothstep(.62,.80,curlT));
#endif
  float Nv=abs(dot(view,normal)), Ns=max(dot(normal,sun),0.);
  float daylight=smoothstep(-.09,.32,dot(radial,sun));
  ivec2 pixel=ivec2(gl_FragCoord.xy);
  float surfaceForward=dot(rel,forwardDir);
  float z=texelFetch(opaqueDepth,pixel,0).r;
  float column=z>0.?max(0.,nearZ/z-surfaceForward)/max(.05,-dot(view,forwardDir)):1.e5;
  vec3 bed=texelFetch(opaqueColor,pixel,0).rgb;
  if(FRONT_FACING && column<60.) {
    // The tilted surface bends the view of the bed. Shift the lookup by the
    // refracted reach and keep it only where that pixel is still below water.
    vec3 tilt=normal-radial*dot(normal,radial);
    // Over the coast shelf the bed stays legible through the ripples.
    float bedSmear=hasShelf!=0?mix(1.,.38,live.weight*(1.-max(habitat.x,habitat.y))):1.;
    vec2 shift=vec2(dot(tilt,rightDir),dot(tilt,upDir))*min(column,8.)*.25*bedSmear/max(across,1.e-3);
    shift=clamp(shift,vec2(-40.),vec2(40.));
    ivec2 bent=clamp(pixel+ivec2(shift),ivec2(0),textureSize(opaqueDepth,0)-1);
    float zb=texelFetch(opaqueDepth,bent,0).r;
    if(zb>0. && nearZ/zb>surfaceForward+.05) bed=texelFetch(opaqueColor,bent,0).rgb;
  }
  vec4 medium=columnAt(radial);
  vec4 trans=transmission(column,medium.x,medium.y);
  vec3 T=bandRGB(trans);
  vec3 scatter=mix(vec3(.008,.2,.17),vec3(.003,.038,.15),smoothstep(6.,82.,column));
  float river=smoothstep(.35,.86,habitat.x), lake=smoothstep(.15,.6,habitat.y);
  scatter=mix(scatter,vec3(.025,.30,.23),river);
  scatter=mix(scatter,vec3(.0045,.068,.076),lake);
  // Coastal shelf water carries dissolved organics and phytoplankton that absorb
  // blue and some red, so shallow surf reads emerald rather than open-ocean cyan.
  float coastGreen=hasShelf!=0?live.weight*(1.-max(river,lake)):0.;
  T*=mix(vec3(1.),exp(-min(column,30.)*vec3(.035,0.,.075)),coastGreen);
  scatter=mix(scatter,vec3(.010,.17,.11),coastGreen*.7);
  // Behind a tidal inlet the flood keeps clay in suspension: the column
  // turns olive-brown and opaque within a metre or two.
  float silt=tideSilt(radial);
  if(silt>0.) {
    T*=exp(-silt*siltExtinction*column);
    // Shallow flats keep their clay. In the deeper monsoon channel, the
    // suspended mineral column scatters green-blue light under the sky.
    float channel=river*smoothstep(.18,2.8,column*max(.04,abs(dot(view,radial))));
    scatter=mix(scatter,mix(siltScatter,vec3(.018,.37,.31),channel),silt);
  }
  float lit=terrainShadow(rel,normal,radial,crest);
  // The body colour is light scattered back from the whole column under the
  // pixel. A point at depth z is lit through the surface where its refracted
  // sun ray enters, so a cliff's shadow edge spreads with depth into a soft
  // volumetric gradient instead of printing the caster's outline on the sea.
  // Strata of equal scattered weight along the refracted view ray, jittered
  // within each stratum, integrate that column.
  float bodyLit=lit;
  if(tideInfo.x>.5 && FRONT_FACING && daylight>0.) {
    vec3 down=refract(-view,normal,1./1.333);
    vec3 sunIn=-refract(-sun,radial,1./1.333);
    float cosDown=max(.08,-dot(down,radial)), cosSun=max(.2,dot(sunIn,radial));
    float reach=min(column,60.);
    float jitter=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
    vec3 side=normalize(cross(radial,abs(radial.x)<.9?vec3(1,0,0):vec3(0,1,0))), front=cross(radial,side);
    float sum=0.;
    for(int i=0;i<8;++i) {
      // Inverse of the scattered-light CDF 1-exp(-c s), truncated at the bed.
      float u=(float(i)+jitter)/8.*(1.-exp(-.08*reach));
      float s=-log(1.-u)/.08, z=s*cosDown;
      // Multiple scattering also spreads light sideways about as far as it
      // has travelled down, so each stratum samples a disc around its ray.
      float turn=2.39996*(float(i)+jitter);
      vec3 spread=(side*cos(turn)+front*sin(turn))*.45*z*sqrt(fract(.618034*float(i)+jitter));
      vec3 surfacePoint=rel+down*s+sunIn*(z/cosSun)+spread;
      surfacePoint-=radial*dot(surfacePoint-rel,radial);
      sum+=terrainShadow(surfacePoint,radial,radial,crest);
    }
    bodyLit=sum/8.;
  }
  vec3 sunlight=sunColorAt(radial,crest);
  // Refraction limits the angle of sunlight inside water. After several
  // scattering lengths the column receives light from surrounding facets.
  float entry=1.-waterFresnel(max(.001,dot(normal,sun)),1./1.333);
  float diffuseEntry=mix(entry,.93,1.-exp(-column*.045));
  vec3 lighting=sunlight*bodyLit*max(.08,dot(radial,sun))*diffuseEntry+skyIrradiance(radial,radial,sun);
  // Facets tilted toward the sun intercept more of it per unit of sea, so
  // the light scattered back up carries the wave pattern even with no glint.
  float facing=clamp(max(dot(normal,sun),0.)/max(dot(radial,sun),.15),.45,1.7);
  // Beyond the first scattering length light arrives through many surface
  // facets. A single FFT texel must not cast its pattern down the column.
  float directFraction=exp(-column*.17);
  lighting*=mix(1.,facing,.55*daylight*directFraction);
  // Patchy suspended sediment follows the shelf. Its large eddies break up
  // the homogeneous return without modulating sun glitter or sky reflections.
  vec3 shelfCoord=eyeCell+rest;
  float eddy=foamValue(shelfCoord/64.,1024);
  float plume=foamValue(shelfCoord/16.+vec3(2.3,-1.8,3.2)*eddy,4096);
  float suspended=(eddy-.5)*.32+(plume-.5)*.16;
  scatter*=1.+suspended*(1.-smoothstep(45.,150.,column));
  // In the sediment-rich jungle channel, lateral in-scattering also
  // arrives from the sunlit surface outside the cast shadow of a bank.
  vec3 lateral=river*silt*daylight*(.30+.27*eddy)*sunlight*vec3(.009,.60,.49);
  vec3 body=bed*T+(scatter*lighting+lateral)*(1.-T);
  float fresnel=.021+.979*pow(1.-Nv,5.);
  // Filter grazing incidence over the unresolved wave slopes: a footprint
  // on the far river sees both reflective and transmitting facets.
  if(river>0.) {
    float slopeWidth=river*smoothstep(.28,2.5,footprint)*roughness;
    fresnel=.021+.979*pow(1.-min(1.,sqrt(Nv*Nv+slopeWidth*slopeWidth)),5.);
  }
  float riftLake=lake*smoothstep(.88,.96,dot(radial,normalize(vec3(.18,.70,-.69))));
  if(lake>0.) {
    // Glossy cold glacial rift lake: deep glacial-teal water body in foreground
    // transitioning smoothly to luminous sky & dark stepped cliff reflections!
    fresnel=mix(fresnel,clamp(mix(.12,.24,riftLake)+mix(.88,.76,riftLake)*pow(1.-Nv,mix(3.2,2.6,riftLake)),.12,.96),lake);
  }
  vec3 reflection=reflect(-view,normal);
  vec3 sky=skyReflection(reflection,radial,sun,mix(.8,.24,lake)*roughness);
  if(riftLake>.01) {
    // Reflect the bright sunlit alpine cloud deck cleanly down the central rift channel
    // while keeping glacial-teal richness along both lake banks.
    float elevR=clamp(dot(reflection,radial),0.,1.);
    vec3 alpineCloudRefl=(skyIrradiance(radial,radial,sun)*1.65+sunlight*.14)*mix(vec3(.88,1.06,1.18),vec3(.50,.78,.98),smoothstep(.04,.45,elevR));
    sky=mix(sky,max(sky,alpineCloudRefl),riftLake*.80);
  }
  // Open coastal swells under overcast skies catch a bright cool silver-slate
  // horizon sheen instead of reading dark oily brown-black in the troughs.
  if(max(river,lake)<.05 && daylight>.02) {
    float openSurf=smoothstep(.9992,.9999,dot(radial,vec3(.661295438,.749249692,.036238696)));
#ifdef BREAKER_PATCH
    // A plunging wall is lit through its own water; the horizon sheen would
    // lay a flat grey smear down it.
    openSurf*=1.-.75*smoothstep(.05,.45,curlInfo.y);
#endif
    if(openSurf>.01) {
      float sL=max(.22,dot(sky,vec3(.28,.54,.18)));
      vec3 coolSky=vec3(sL)*vec3(.74,.88,.94)*1.16;
      sky=mix(sky,coolSky*vec3(.92,1.,.96),openSurf*.38);
      // Moderate cool slate-teal grazing Fresnel on distant swells without washing
      // out the foreground trough into a flat grey sheet.
      float farBoost=smoothstep(18.,65.,length(rel));
      fresnel=mix(fresnel,clamp(fresnel+.065*farBoost*smoothstep(.28,.92,1.-Nv),0.,.96),openSurf);
    }
  }
  // The opaque snapshot also contains the Tide Gate and steep far banks.
  // March the reflected ray in view space and retain the first depth crossing.
  if(max(river,lake)>.05 && dot(radial,view)>0.) {
    float before=1.,distance=2.;
    bool lastStep=false;
    int maxSteps=lake>.2?29:23;
    for(int i=0;i<maxSteps;++i) {
      vec3 probe=rel+reflection*distance+radial*.24;
      float forward=dot(probe,forwardDir);
      if(forward<nearZ) break;
      vec4 clip=projection*vec4(dot(probe,rightDir),dot(probe,upDir),-forward,1.);
      vec2 uv=clip.xy/clip.w*.5+.5;
      if(any(lessThan(uv,vec2(0))) || any(greaterThanEqual(uv,vec2(1)))) {
        // The growing step can leap from mid-screen past its edge. Test the
        // last point still on screen too, so neighbouring rays that leave
        // just inside and just outside the frame meet at the edge fade
        // instead of splitting the water along a seam.
        if(tideInfo.x<.5 || lastStep) break;
        float lo=before,hi=distance;
        for(int j=0;j<10;++j) {
          float mid=.5*(lo+hi);
          vec3 pos=rel+reflection*mid+radial*.24;
          float viewDepth=dot(pos,forwardDir);
          vec4 projected=projection*vec4(dot(pos,rightDir),dot(pos,upDir),-viewDepth,1.);
          vec2 st=projected.xy/projected.w*.5+.5;
          if(viewDepth>=nearZ && all(greaterThanEqual(st,vec2(0))) && all(lessThan(st,vec2(1)))) lo=mid; else hi=mid;
        }
        distance=lo; lastStep=true;
        probe=rel+reflection*distance+radial*.24;
        forward=dot(probe,forwardDir);
        clip=projection*vec4(dot(probe,rightDir),dot(probe,upDir),-forward,1.);
        uv=clamp(clip.xy/clip.w*.5+.5,vec2(0),vec2(.99999));
      }
      float raw=textureLod(opaqueDepth,uv,0.).r;
      if(raw>0. && nearZ/raw<forward && dot(radial,reflection)>.005) {
        // A long march step can cross many metres of the arch. Refine the
        // bracket before sampling its reflection, or each step repeats a
        // separate strip of the cliff across the water.
        if (tideInfo.x>0.) {
          float lo=before,hi=distance;
          for(int j=0;j<9;++j) {
            float mid=.5*(lo+hi);
            vec3 pos=rel+reflection*mid+radial*.24;
            float viewDepth=dot(pos,forwardDir);
            vec4 projected=projection*vec4(dot(pos,rightDir),dot(pos,upDir),-viewDepth,1.);
            vec2 st=projected.xy/projected.w*.5+.5;
            float z=textureLod(opaqueDepth,st,0.).r;
            if(z>0. && nearZ/z<viewDepth) {
              hi=mid; uv=st; raw=z; forward=viewDepth;
            } else lo=mid;
          }
          float clearance=hi*dot(reflection,radial)+.24;
          float thickness=1.-smoothstep(.6,3.,forward-nearZ/raw);
          // The cliff continues past the frame where the snapshot cannot
          // follow it. Fade over a wide margin so its reflection thins out
          // instead of ending on a line parallel to the screen edge.
          vec2 margin=min(uv,1.-uv);
          float confidence=smoothstep(.3,1.,clearance)*thickness*
                           smoothstep(0.,.16,margin.x)*smoothstep(0.,.05,margin.y);
          sky=mix(sky,textureLod(opaqueColor,uv,0.).rgb,.68*confidence);
          break;
        }
        float above=dot(probe-rel,radial);
        if(above>1.) {
          // Refine the bracket on glacial rift lakes so stepped basalt cliffs reflect cleanly without banding.
          if(lake>.2) {
            float lo=before,hi=distance;
            for(int j=0;j<6;++j) {
              float mid=.5*(lo+hi);
              vec3 pos=rel+reflection*mid+radial*.24;
              float viewDepth=dot(pos,forwardDir);
              vec4 projected=projection*vec4(dot(pos,rightDir),dot(pos,upDir),-viewDepth,1.);
              vec2 st=projected.xy/projected.w*.5+.5;
              if(all(greaterThanEqual(st,vec2(0))) && all(lessThan(st,vec2(1)))) {
                float z=textureLod(opaqueDepth,st,0.).r;
                if(z>0. && nearZ/z<viewDepth) { hi=mid; uv=st; raw=z; forward=viewDepth; }
                else lo=mid;
              } else break;
            }
          }
          // Reject silhouette misses whose depth jumped in front of the ray.
          float accepted=1.-smoothstep(4.,max(5.,2.*(distance-before)),forward-nearZ/raw);
          vec2 edgeM=min(uv,1.-uv);
          float edgeFade=lake>.2 ? smoothstep(0.,.06,edgeM.x)*smoothstep(0.,.03,edgeM.y) : 1.;
          sky=mix(sky,textureLod(opaqueColor,uv,0.).rgb,mix(.68,.92,lake)*accepted*edgeFade);
        }
        break;
      }
      if(lastStep) break;
      before=distance;
      distance=distance*1.42+1.;
    }
  }
  vec3 glint=vec3(.76,.675,.516)*seaGlitter(normal,view,sun,roughness)*daylight*lit;
  if(nightWeight>0.) {
    // Crisp silver-blue dual-moon glitter path across dark nocturnal ocean swells.
    float m1Vis=smoothstep(-.02,.06,dot(radial,moonDirection));
    float m2Vis=smoothstep(-.02,.06,dot(radial,moon2Direction));
    float mRough=max(roughness,.026);
    if(m1Vis>0.)
      glint+=moonLight*vec3(1.16,1.24,1.38)*seaGlitter(normal,view,moonDirection,mRough)*(nightWeight*m1Vis*3.1);
    if(m2Vis>0.)
      glint+=moon2Light*vec3(1.16,1.24,1.38)*seaGlitter(normal,view,moon2Direction,mRough)*(nightWeight*m2Vis*3.1);
    // Subtle deep midnight-indigo & polar aurora sky reflection on open water.
    float aurLat=smoothstep(.6691306,.692,abs(radial.z));
    if(aurLat>0.) {
      vec3 aurRefl=mix(vec3(.05,.44,.26),vec3(.24,.09,.42),smoothstep(.05,.55,dot(reflection,radial)));
      sky+=aurRefl*(nightWeight*aurLat*.085*smoothstep(0.,.32,dot(reflection,radial)));
    }
    glint+=headlampSurface(rel,normal,view,vec3(.02,.04,.05),max(roughness,.08),vec3(.021));
  }
  // Whitecaps start where the resolved Jacobian folds, on the upper part of
  // a crest. The source is soft; torn film noise decides which part of it
  // is white, so no FFT texel edge survives. When the pixel is wider than
  // the lace, the noise loses contrast and foam becomes fractional cover.
  // At flight height the province atlas can place a coarse shelf across
  // open water. Use the opaque bed below this pixel for distant breakers.
  float film=column*abs(dot(view,radial));
  float distant=smoothstep(140.,520.,length(rel));
  float shoal=1.-smoothstep(2.,12.,film);
  float breaker=(1.-exp(-3.1*roller))*mix(1.,shoal,distant);
  float windCap=smoothstep(.16,.52,compression*shelter)*smoothstep(-.5,1.6,h);
  float windSea=mix(1.,smoothstep(9.,19.,length(wind10)),distant);
  float source=max(windCap*windSea,breaker*(.38+.62*smoothstep(-.14,.12,crest)));
  vec3 anchor=eyeCell+rest;
  float trail=windSea*smoothstep(.12,.48,compression*shelter)*smoothstep(-1.2,1.4,h);
  vec2 foamUV=.5+localXY/512.;
  float interior=1.-smoothstep(.40,.49,max(abs(foamUV.x-.5),abs(foamUV.y-.5)));
  if(foamActive!=0 && interior>0.) {
    vec2 previous=textureLod(foamHistory,foamUV,0.).rg*interior*shelter;
    source=max(source,previous.x*.86);trail=max(trail,previous.y);
  }
  float contrast=0., tear=.5, foam=0.;
  const mat3 foamRot=mat3(.7308,.5108,-.4529,-.1127,.7446,.6579,.6733,-.4298,.6017);
  vec3 rotAnchor=foamRot*anchor;
  float washBreak=foamValue(rotAnchor/41.,1511)*.62+foamValue(anchor/13.+vec3(1.9,-2.3,1.4),3571)*.38;
  float washDepth=mix(seaDepth,film,distant);
  float wash=(1.-smoothstep(.18,mix(.95,1.85,washBreak),washDepth))*smoothstep(.02,.18,washDepth);
  wash*=(1.-max(river,lake))*shelter*(.16+.84*smoothstep(.26,.78,washBreak));
  // Tidal swash supplies air to the same lace and micro-bubble field as breakers.
  float tidalSwash=0.;
  vec2 tidalDrift=vec2(0);
  if(seaDepth>=0. && seaDepth<2. && footprint<6. && oceanTidalColumn(radial)) {
    Sea shore=seaSurface(anchor,radial,footprint,.70,inland);
    vec3 current=tideCurrent(radial,seaDepth);
    tidalDrift=vec2(dot(current,gridEast),dot(current,gridNorth));
    tidalSwash=seaFoam(anchor,rel,radial,seaDepth,shore,shelter,inland,footprint,clockTime);
  }
  // Keep deeper foreground trough water crystal clear over seagrass and keep the
  // outer dark swells & sleek emerald curling wave face clean of blanket white sheets;
  // concentrate frothy pure-white foam strictly on the curling spilling crest (brk.z),
  // surf bore (brk.w), and organic open-window shallow swash!
  float troughClear=1.-.82*smoothstep(.65,1.80,seaDepth)*(1.-smoothstep(.04,.30,max(brk.z,brk.w)));
  float outerClean=1.-.90*smoothstep(2.6,4.4,seaDepth)*(1.-smoothstep(.05,.30,brk.z));
  float backClean=1.-.94*clamp(max(brk.x,brk.y)*(1.-brk.z*1.65),0.,1.);
  float shelfGate=hasShelf!=0 ? (troughClear*outerClean*backClean) : 1.;
  float gateW=live.weight*(1.-max(river,lake));
  source=max(windCap*windSea*mix(1.,shelfGate,gateW),source*mix(1.,shelfGate,gateW));
  float coastAir=clamp(max(max(tidalSwash*.70,max(breaker*.42,live.foam*live.weight*.58))*shelfGate,max(brk.z*1.25,brk.w*.70))+wash*.30,0.,1.);
  coastAir*=1.-.86*clamp(brk.y*(1.-brk.z*1.55),0.,1.);
  float air=max(source,coastAir);
  if(distant>0.) {
    float macroBank=foamValue(rotAnchor/190.,1024);
    float banks=foamValue(rotAnchor/64.+vec3(2.1,-1.7,1.3)*macroBank,1024);
    float burst=foamValue(anchor/18.+vec3(3.1,-2.4,5.7)*banks,4096);
    // Exposure to the incoming swell. Probe the opaque snapshot in a ring
    // around this pixel: land on most sides marks a sheltered cove, open
    // water upwind marks a headland taking the full fetch. Off-screen probes
    // count as half open so the frame edge leaves no seam.
    vec3 east=normalize(chartEast-radial*dot(chartEast,radial)), north=cross(radial,east);
    vec2 upwind=-wind;
    float open=0., total=0.;
    bool surfZone=film>.03 && film<7.2 && max(river,lake)<1.;
    for(int k=0;k<12 && surfZone;++k) {
      float a=.5236*float(k)+.26;
      vec2 c=vec2(cos(a),sin(a));
      // Three probe rings (38 m, 135 m, 360 m) so narrow sheltered coves and
      // tidal necks detect flanking headlands instead of probing past them.
      float reach=(k%3)==0?38.:(k%3)==1?135.:360.;
      vec3 probe=rel+(east*c.x+north*c.y)*reach;
      float forward=dot(probe,forwardDir), w=.55+.45*dot(c,upwind), seen=.5;
      if(forward>nearZ) {
        vec4 clip=projection*vec4(dot(probe,rightDir),dot(probe,upDir),-forward,1.);
        vec2 uv=clip.xy/clip.w*.5+.5;
        if(all(greaterThanEqual(uv,vec2(0))) && all(lessThan(uv,vec2(1)))) {
          float raw=textureLod(opaqueDepth,uv,0.).r;
          seen=raw>0.?smoothstep(-3.,6.,nearZ/raw-forward):1.;
        }
      }
      open+=w*seen;total+=w;
    }
    float exposure=surfZone?smoothstep(.28,.84,open/max(total,1.e-3)):1.;
    float surfEdge=mix(.9,mix(2.2,7.2,exposure),.45+.55*banks);
    float breaking=(1.-smoothstep(.45,surfEdge,film))*smoothstep(.03,.42,film);
    float patchy=smoothstep(.26,.82,banks*.55+burst*.30+macroBank*.15);
    float shoreFoam=breaking*(.10+.88*patchy)*mix(.04,1.18,exposure)*(1.-max(river,lake));
    // Attenuate sheltered inner-cove swash/wash outlines at flight altitude so
    // narrow calm channels never carry a uniform white pinstripe.
    float coveDamp=mix(1.,mix(.08,1.,exposure),smoothstep(.05,.45,distant));
    air=mix(max(source,coastAir*coveDamp),max(windCap*windSea,shoreFoam),distant);
    trail*=1.-distant*(1.-shoal);
  }
  float foamLaceVal=0., capCore=0.;
  if(hasShelf!=0 && !undersideView) {
    float offshore=smoothstep(3.8,6.5,seaDepth)*(1.-max(river,lake))*(1.-smoothstep(.04,.30,brk.z));
    if(offshore>0.) {
      // Aperiodic, domain-warped wind-aligned whitecap crests across distant swells
      // (irrationally rotated multi-scale warp so zero tiling ever prints).
      vec2 wq=vec2(mod(absoluteXY,4096.lf))-wind*clockTime*.9;
      vec2 cw=vec2(-wind.y,wind.x);
      vec2 wf=vec2(dot(wq,wind),dot(wq,cw));
      float wMacro=blendNoise(mat2(.93,-.37,.37,.93)*(wf*.0095)+vec2(4.1,9.3),743u).x;
      float wA=blendNoise(wf*vec2(.048,.017)+vec2(wMacro*2.8,-wMacro*1.6)+vec2(2.3,8.1),661u).x;
      float wB=blendNoise(mat2(.82,.57,-.57,.82)*(wf*vec2(.135,.052))+vec2(wA*2.2,-wA*1.5)+vec2(7.7,3.3),557u).x;
      float wC=blendNoise(mat2(.44,-.90,.90,.44)*(wf*.34)+vec2(wB*1.6,wB)+vec2(1.9,5.2),457u).x;
      float capN=.44*wA+.36*wB+.20*wC;
      float onCrest=mix(smoothstep(-.12,.38,crest),1.,smoothstep(35.,110.,length(rel)));
      float distFade=1.-smoothstep(450.,1450.,length(rel));
      float patchGate=smoothstep(.28,.68,wMacro+.25*wA);
      air=max(air,smoothstep(.54,.70,capN)*onCrest*offshore*patchGate*distFade);
      // Crisp bright whitecap crests read cleanly through distant sea haze without tiling.
      capCore=smoothstep(.565,.605,capN+.08*(wC-.5))*onCrest*offshore*patchGate*distFade;
    }
  }
  if(air>.001 || trail>.001) {
    tear=foamTear(anchor,footprint,contrast);
    float broad=mix(.34,smoothstep(.19,.81,tear),clamp(contrast,0.,1.));
    float lace=broad;
    if(footprint<1.4) {
      // Keep the fractional metre through the rotation into the wind frame.
      // Offset neighbouring 256 m tiles and crossfade their overlap.
      vec2 pos=vec2(mod(absoluteXY,256.lf));
      ivec2 tile=ivec2(floor(absoluteXY/256.lf));
      vec2 flow=mix(tidalDrift,live.velocity,live.weight);
      vec2 shifted=pos-wind*clockTime*.24-.16*clamp(flow,vec2(-2.),vec2(2.))*sin(.56*waterClock.x);
      vec2 edge=1.-smoothstep(vec2(0),vec2(8.),pos);
      lace=0.;
      for(int y=0;y<2;++y) for(int x=0;x<2;++x) {
        vec2 w=mix(1.-edge,edge,vec2(x,y));
        if(w.x*w.y<=0.) continue;
        ivec2 cell=tile-ivec2(x,y);
        vec2 offset=vec2(latticeValue(cell,827u),latticeValue(cell,853u))*512.;
        lace+=w.x*w.y*foamLace(shifted+vec2(x,y)*256.+offset,wind,footprint);
      }
    }
    foamLaceVal=lace;
    float fresh=smoothstep(.01,.76,air);
    foam=fresh*lace*(.56+.81*broad);
    if(footprint<1.6 && max(river,lake)<.5) {
      // Dense fresh breaking crests stay solid frothy white; spent swash opens
      // into broad clear glassy water windows framed by crisp organic lace filaments!
      vec2 net=foamNet(vec2(mod(absoluteXY,16384.lf))-wind*clockTime*.24,footprint);
      float spent=(1.-smoothstep(.62,.98,max(air,brk.z*1.15)))*(1.-max(river,lake)*2.);
      float netFoam=max(foam*mix(.02,1.,net.x),fresh*net.y*(.68+.42*lace));
      foam=mix(foam,netFoam,spent*.94);
    }
    foam=max(foam,.56*trail*lace*smoothstep(.21,.68,tear));
    foam=max(foam,capCore*(.80+.20*smoothstep(.3,.7,tear)));
    foam=clamp(foam,0.,1.);
  }
  // Within arm's reach foam is a population of bubbles, not a sheet. Express
  // fractional cover as how many bubbles survive: thin margins dissolve into
  // lace and specks, dense cores keep only a few pinholes.
  float closeFroth=1.-smoothstep(.006,.035,footprint);
  vec2 bubbles=vec2(.5,0.);
  if(closeFroth>0.) bubbles=microFroth(absoluteXY-dvec2(wind*clockTime*.24),footprint);
  if(closeFroth>0. && foam>.002) {
    // Thin margins open between bubble clusters; dense cores stay sheets.
    float margin=1.-smoothstep(.45,.92,foam);
    float survive=smoothstep(.18,.82,bubbles.x+.9*(foam-.45));
    float dissolved=foam*mix(1.,survive,.85*margin)*(1.+.7*bubbles.y);
    // Pinholes where single bubbles burst in the sheet.
    dissolved*=1.-.35*(1.-margin)*smoothstep(.70,.92,1.-bubbles.x);
    foam=mix(foam,clamp(dissolved,0.,1.),closeFroth);
  }
  vec3 L=mix(body,sky,fresnel)+glint;
#ifdef BREAKER_PATCH
  // The hollow under the lip sees little of the sky.
  L*=1.-.45*barrel;
#endif
  // Thin crests glow when seen edge-on against a low sun, not from above.
  float stormWind=smoothstep(14.,30.,length(wind10))*shelter;
  vec3 skylit=vec3(.013,.084,.11)*(.28+.72*daylight);
  L+=skylit*stormWind*(.18+.65*smoothstep(-4.,7.,crest))*(1.-fresnel);
  float edgeOn=1.-abs(dot(view,radial));
  float lip=smoothstep(1.,7.,crest)*smoothstep(.09,.5,compression)*edgeOn;
  float back=pow(max(0.,dot(-view,sun)),2.)*smoothstep(-.02,.16,dot(radial,sun))*lit;
  vec3 transmitted=bandRGB(transmission(mix(5.,1.4,lip),medium.x,medium.y));
  float scatterWeight=.42*lip*back*(1.-.45*rainWetness);
  L=L*(1.-.24*scatterWeight)+transmitted*vec3(.016,.64,.27)*scatterWeight;
  // Under cloud the steep, thin upper face of an incoming swell still passes
  // diffuse skylight: a deep translucent emerald-jade window below the white lip.
  float faceOn=smoothstep(.02,.22,dot(normal,view)-dot(radial,view));
  float slab=smoothstep(.35,2.6,crest)*faceOn*smoothstep(.04,.30,compression+.2*smoothstep(.8,3.,crest));
  slab*=(1.-max(river,lake))*(1.-fresnel)*smoothstep(.6,6.,seaDepth);
  // The breaking face is thick, dark slate-green water near the trough. Light
  // only passes through where the face thins toward the lip, so the jade glow
  // follows `brkThin` (peaking just under the crest) instead of filling the wall.
  float faceT=clamp(brk.y,0.,1.);
  float curlGlow=clamp(brkThin,0.,1.)*(1.-fresnel*.55);
  vec3 skyBehind=skyIrradiance(radial,radial,sun)+vec3(dot(sunlight,vec3(.28,.54,.18)))*lit*.36;
  vec3 jadeTone=mix(vec3(.003,.046,.042),vec3(.022,.23,.125),curlGlow);
  vec3 jadeCore=bandRGB(transmission(mix(3.6,1.2,max(slab,curlGlow)),medium.x,medium.y))*jadeTone*skyBehind;
  float faceMix=max(slab,faceT);
  L=L*(1.-.30*faceMix-.20*curlGlow)+jadeCore*(.32*slab+.36*faceT+.72*curlGlow);
  // Crisp wind-torn frothy white spilling crest foam modulated by fine aerated lace!
  float lipBillow=smoothstep(.16,.66,tear*.44+foamLaceVal*.88);
  float laceHi=smoothstep(.30,.64,foamLaceVal*.78+tear*.34);
  float crestCore=smoothstep(.18,.50,brk.z)*smoothstep(.10,.40,lipBillow);
  float crestCap=smoothstep(.04,.24,brk.z)*mix(laceHi*.95,1.,crestCore);
#ifdef BREAKER_PATCH
  // Collapsed whitewater is a frothy, aerated churning billow mass (NOT smooth snow!):
  // combine multi-scale cauliflower grain with torn foam lace along outer edges.
  float heapAO=1.;
  if(onBar>0.) {
    float cauliA=foamValue(anchor*1.6+vec3(.3,clockTime*.35,.6),131072);
    float cauliB=foamValue(anchor*4.4+vec3(1.1,clockTime*.6,.2)+vec3(cauliA*.8),262144);
    float cauliC=foamValue(anchor*10.5+vec3(.7,clockTime*.9,.4)+vec3(cauliB*.5),524288);
    float cauli=.48*cauliA+.34*cauliB+.18*cauliC;
    float edgeFray=smoothstep(.05,.38,curlInfo.z)*smoothstep(.20,.58,cauli*.66+foamLaceVal*.44+.26*curlInfo.z);
    float coreMass=smoothstep(.30,.64,curlInfo.z)*smoothstep(.10,.40,cauli+.35*curlInfo.z);
    float solid=max(edgeFray,coreMass);
    float torn=fringe*smoothstep(.36,.68,laceHi*.35+cauli*.82);
    crestCap=mix(crestCap,max(max(solid,torn),lipRib),onBar);
    heapAO=mix(1.,(.42+.84*smoothstep(.16,.80,cauli))*(.78+.34*cauliC),onBar*smoothstep(.12,.52,curlInfo.z));
  }
#endif
#ifdef BREAKER_PATCH
  // Roller and swash foam would blanket the whole bar; there the curl decides.
  foam*=1.-.92*onBar;
#endif
  foam=clamp(max(foam,crestCap),0.,1.);
  if(hasShelf!=0 && !undersideView && brk.w>.015) {
    vec2 bq=vec2(mod(absoluteXY,4096.lf))-wind*clockTime*.18;
    float bA=blendNoise(bq*.22+vec2(5.3,1.2),883u).x;
    float bB=blendNoise(bq*.62+vec2(bA*1.8,-bA*1.3)+vec2(2.2,9.6),709u).x;
    float bC=blendNoise(bq*1.65+vec2(bB*1.4,bB*.8)+vec2(6.1,4.4),617u).x;
    float bf=.52*bB+.30*bA+.18*bC;
    // Marbled frothy whitewater filaments spilling shoreward from the breaking right shoulder.
    float m=bf*3.4+.9*bC;
    float lineW=.045+1.2*fwidth(m);
    float rim=(1.-smoothstep(lineW,lineW+.065,abs(fract(m)-.5)))*(1.-smoothstep(.24,.64,lineW));
    float sheet=smoothstep(.64,.82,.6*bA+.4*bC);
    float torn=smoothstep(.26,.58,blendNoise(bq*.85+vec2(3.3,8.8),331u).x);
    // Keep the near-left seagrass trough glassy; rich bore foam webs spill from midground out.
    float boreFoam=smoothstep(.012,.16,brk.w)*max(rim*torn*.96,sheet*.82)*(1.-max(river,lake))*smoothstep(14.,32.,length(rel));
    foam=max(foam,boreFoam);
  }
#ifdef BREAKER_PATCH
  // Rich frothy lacy foam webs & turbulent whitewater channels spilling from the
  // collapsing right-center shoulder across dark shoals toward the rocks & shorebirds,
  // while keeping the deeper left foreground seagrass trough crystal clear!
  if(hasShelf!=0 && !undersideView && footprint<1.8) {
    float shoalWebMask=smoothstep(.22,.75,seaDepth)*(1.-smoothstep(3.1,4.1,seaDepth))*
                       (1.-max(river,lake))*(1.-onBar*step(0.,curlT));
    // Stronger on the broken right-center shoulder & shallow rock-edge swash channels;
    // suppressed in the deep left seagrass trough (high gBrkAlong & deeper near water).
    float shoulderBias=mix(1.0,.28,smoothstep(.58,.76,gBrkAlong)*smoothstep(1.1,2.2,seaDepth));
    float nearKeep=smoothstep(6.5,14.5,length(rel));
    float spent=shoalWebMask*shoulderBias*nearKeep;
    if(spent>.01) {
      vec2 wp=vec2(mod(absoluteXY,16384.lf))-wind*clockTime*.20;
      vec2 n1=foamNet(wp*1.15,footprint);
      vec2 n2=foamNet(mat2(.6,-.8,.8,.6)*wp*2.35+vec2(13.1,4.7),footprint*1.8);
      float patchMask=smoothstep(.18,.52,blendNoise(wp*.075+vec2(8.3,1.9),367u).x+.22*(1.-smoothstep(.4,2.0,seaDepth)));
      float thickRib=smoothstep(.16,.62,max(n1.y*1.25,.82*n2.y));
      float coreSwirl=smoothstep(.52,.84,n1.x*.65+n2.x*.35)*smoothstep(.35,.72,tear);
      float web=max(thickRib,coreSwirl*.78);
      foam=max(foam,spent*patchMask*web*(.88+.22*tear));
    }
  }
#endif
  // Near the eye, shelf foam frays into filaments with open water between them;
  // only dense cores and the breaking lip stay solid.
  if(hasShelf!=0) {
    float shelfFoam=clamp(live.weight*(1.-max(river,lake)),0.,1.)*(1.-smoothstep(.6,2.2,footprint));
    float dense=smoothstep(.55,.95,foam);
    float fil=smoothstep(.36,.68,foamLaceVal+.28*(tear-.5));
    foam=mix(foam,foam*mix(fil,1.,max(dense*.65,smoothstep(.04,.24,brk.z))),shelfFoam*.75);
    // Keep shallow swash right beside rocks crisp lacy white; suppress hazy streaks over deep seagrass!
    float shallowWeb=shelfFoam*(1.-smoothstep(.75,1.85,seaDepth))*smoothstep(.20,.65,air);
    float web=smoothstep(.48,.76,foamLaceVal+.24*(tear-.5))*smoothstep(.34,.72,tear);
    foam=max(foam,shallowWeb*web*.48);
  }
  if(undersideView) {
    // Crisp multi-scale aperiodic capillary refraction ripples on the underside
    // so Snell's window and close waterline TIR surfaces shimmer like liquid glass.
    vec3 uN=normal;
    if(footprint<2.6) {
      vec2 cw=vec2(-wind.y,wind.x);
      dvec2 wf=dvec2(dot(absoluteXY,dvec2(wind)),dot(absoluteXY,dvec2(cw)));
      wf.x-=.44lf*double(clockTime);
      float wBend=blendNoise(shoreXY*.15+vec2(4.3,1.7),641u).x;
      vec3 rA=blendNoiseD(wf*dvec2(1.45,2.65)+double(wBend*2.2),823u);
      vec3 rB=blendNoiseD(wf*dvec2(.42,.82)+double(wBend*1.3),509u);
      vec2 rSlope=((wind*rA.y*.14+cw*rA.z*.21)*(1.-smoothstep(.08,.95,footprint))+
                   (wind*rB.y*.12+cw*rB.z*.18)*(1.-smoothstep(.35,2.60,footprint)));
      if(footprint<.22) {
        vec3 rC=blendNoiseD(wf*dvec2(8.5,14.5)+double(wBend*3.1),919u);
        vec3 rD=blendNoiseD(wf*dvec2(21.,33.)-double(wBend*2.4),389u);
        rSlope+=(wind*rC.y*.22+cw*rC.z*.30)*(1.-smoothstep(.02,.22,footprint))+
                (wind*rD.y*.16+cw*rD.z*.22)*(1.-smoothstep(.006,.07,footprint));
      }
      float deepKelpCalm=smoothstep(14.,28.,-eyeAltitude)*(1.-canyonShelf(radial));
      rSlope*=mix(1.,.52,deepKelpCalm);
      uN=normalize(uN-chartEast*rSlope.x-chartNorth*rSlope.y);
    }
    vec3 inc=-view, N=dot(inc,uN)>0.?-uN:uN;
    float ci=max(0.,-dot(inc,N)),F=waterFresnel(ci,1.333);
    vec3 reflected=reflect(inc,N);
    // Full-hemisphere reflection response with glossy liquid-mercury wave facet
    // contrast so grazing waterline undersides ripple organically (never a flat bar).
    float reflElev=clamp(.5+.5*dot(reflected,radial),0.,1.);
    vec3 refrSun=-refract(-sun,radial,1./1.333);
    float tirGlint=pow(max(0.,dot(reflected,normalize(refrSun))),5.)*.55;
    float facetTilt=clamp(1.-abs(dot(uN,radial)),0.,1.);
    float rippleRelief=mix(.38,1.52,pow(reflElev,1.55))+tirGlint+.35*facetTilt*(.4+.6*reflElev);
    vec3 deep=bandRGB(waterInscatter(max(0.,-eyeAltitude)))*(.12+.88*daylight)*rippleRelief;
    float deepKelp=smoothstep(14.,28.,-eyeAltitude)*(1.-canyonShelf(radial));
    float shallowReef=smoothstep(.6,2.8,-eyeAltitude)*(1.-smoothstep(12.,22.,-eyeAltitude))*(1.-canyonShelf(radial));
    // Deepen glossy total-internal-reflection wave troughs flanking Snell's window.
    deep*=mix(vec3(1.),vec3(.11,.31,.40),deepKelp);
    deep*=mix(vec3(1.),vec3(.22,.56,.88),shallowReef);
    vec3 mirror=traceBoundary(reflected,deep);
    const vec4 eta=vec4(1.331,1.335,1.338,1.343);
    vec4 bands=vec4(0);
    vec3 meanRay=refract(inc,N,1.333);
    vec3 base=vec3(0), meanSky=vec3(0);
    if(F<1.){base=traceBoundary(meanRay,windowSky(meanRay,radial));meanSky=skyReflection(meanRay,radial,sun,.11);}
    vec3 windowTone=mix(vec3(1.),vec3(.22,.52,.52),deepKelp);
    windowTone*=mix(vec3(1.),vec3(.90,1.06,1.12),shallowReef);
    for(int i=0;i<4;++i) {
      vec3 ray=refract(inc,N,eta[i]);
      if(dot(ray,ray)==0.)continue;
      float sunAlign=max(0.,dot(ray,sun));
      vec3 burst=sunlight*(pow(sunAlign,2100.)*2.6+
                 deepKelp*(pow(sunAlign,340.)*16.5+pow(sunAlign,48.)*1.08*vec3(.92,1.04,1.00))+
                 shallowReef*(pow(sunAlign,240.)*6.8*vec3(1.16,1.08,.92)+pow(sunAlign,26.)*.74*vec3(1.06,1.08,1.02)));
      vec3 light=skyReflection(ray,radial,sun,.11)*windowTone;
      if(F<1.)light=base*windowTone+.22*(light-meanSky*windowTone);
      light+=burst;
      bands[i]=(i==0?light.r:i==1?mix(light.r,light.g,.38):i==2?light.g:light.b)*
               (1.-waterFresnel(ci,eta[i]))*eta[i]*eta[i];
    }
    vec3 underside=F*mirror+bandRGB(bands);
    color=vec4(mix(underside,vec3(.39,.52,.48)*(.06+.74*daylight),foam),0.);
    return;
  }
  // Aerated white foam reflects the bright overcast sky dome cleanly even at
  // low storm-light sun angles, reading as crisp white aerated surf & lacy swash.
  float foamDay=smoothstep(-.08,.05,dot(radial,sun));
  float skyLum=dot(skyIrradiance(radial,radial,sun),vec3(.28,.54,.18));
  float sunLum=dot(sunlight,vec3(.28,.54,.18))*lit;
  float foamLum=max(.74,skyLum*2.55+sunLum*(.28+.72*Ns));
  vec3 foamLight=mix(vec3(.82,.88,.90),vec3(1.14,1.16,1.18),.26*Ns+.74*tear)*foamLum*(.12*(1.-.5*nightWeight)+.88*foamDay);
  // Thick crest whitewater is a heap of billows: lit tops, grey pockets between.
#ifdef BREAKER_PATCH
  foamLight*=mix(mix(1.,.58+.60*smoothstep(.12,.86,lipBillow),smoothstep(.30,.85,brk.z)),heapAO*(.78+.44*Ns),onBar);
  // Shaded pockets between sunlit whitewater billows take the cool blue-teal of the water within.
  foamLight*=mix(vec3(1),vec3(.68,.86,.92),onBar*(1.-smoothstep(.52,1.02,heapAO)));
#else
  foamLight*=mix(1.,.56+.58*smoothstep(.12,.86,lipBillow),smoothstep(.30,.85,brk.z));
#endif
  if(nightWeight>0.) {
    // Silver-blue moonlit surf foam & delicate sky bounce so nocturnal breakers read cleanly.
    float mLit1=max(0.,dot(normal,moonDirection))*smoothstep(-.02,.06,dot(radial,moonDirection));
    float mLit2=max(0.,dot(normal,moon2Direction))*smoothstep(-.02,.06,dot(radial,moon2Direction));
    foamLight+=nightWeight*(moonLight*(.45+.95*mLit1)+moon2Light*(.45+.95*mLit2)+nightAmbient*1.45);
    foamLight+=headlampSurface(rel,normal,view,vec3(.55,.62,.66),.45,vec3(.025));
  }
  // The swash thins to a film over the wet bed. Foam frays out first, then
  // the surface gives way to the ground it covers, so the waterline is a
  // ragged wet margin instead of a drawn edge.
  float fray=foamValue(anchor*2.+vec3(.41,.17,.93),131072);
  // Near the eye the run-up ends in a thin bubble line at the tip of a glassy
  // film. From far off the line widens back into the soft wash it averages to.
  float nearSwash=(1.-smoothstep(.12,1.1,footprint))*(1.-max(river,lake));
  float soft=(1.-smoothstep(.035,.13,abs(film-.095-.095*fray)))*smoothstep(.20,.68,fray)*.65;
  float beads=mix(.5,foamValue(anchor*8.+vec3(.13,.57,.29),1<<19),1.-smoothstep(.03,.10,footprint));
  float tip=.008+.018*fray+.010*(beads-.5), tipWidth=.010+.045*footprint;
  float leading=1.-smoothstep(tipWidth*.3,tipWidth*1.5,abs(film-tip));
  leading*=mix(.25+.75*smoothstep(.22,.55,beads),smoothstep(.25,.62,bubbles.x),closeFroth);
  // Spent foam lies in a broken trail behind the line as the film drains.
  float trailing=(1.-smoothstep(.03,.22,film-tip))*smoothstep(tip-.004,tip+.004,film)*smoothstep(.52,.78,beads)*.6;
  // Every run-up carries some air to its tip, even between breakers.
  float runUp=max(coastAir,.6*(1.-max(river,lake)));
  float swash=mix(coastAir*soft,runUp*max(leading,trailing),nearSwash);
  foam=max(foam,swash)*smoothstep(0.,mix(.055+.09*fray,.003+.004*fray,nearSwash),film);
  float shoreline=smoothstep(0.,mix(.02+.06*fray,.002+.004*fray,nearSwash),film+.004*(beads-.5)*nearSwash);
#ifdef BREAKER_PATCH
#endif
  vec3 waterOut=mix(L,foamLight,foam);
  if(nightWeight>0. && max(river,lake)<.85) {
    // Nocturnal coastal & kelp-shelf bioluminescent phytoplankton flashes
    // localized tightly to breaking wave crests, active foam lace, and surf shear.
    float coastShelf=1.-smoothstep(6.,38.,max(0.,seaDepth));
    float surfEdge=smoothstep(.10,.76,max(breaker*1.25,foam*.95));
    float swashTip=smoothstep(.16,.78,swash)*smoothstep(.04,.45,foam);
    float agitation=pow(clamp(max(surfEdge,swashTip)+smoothstep(.18,.52,compression)*.42,0.,1.),1.55);
    float bioMask=nightWeight*(1.-max(river,lake))*coastShelf*agitation;
    if(bioMask>.002) {
      // Non-repeating rotated dual-scale patch modulation (zero grid cells).
      const mat3 bioRot=mat3(.7418,-.5224,.4205,.5910,.7945,-.1396,-.3169,.3095,.8965);
      vec3 driftPos=anchor-vec3(wind.x,0.,wind.y)*clockTime*.35;
      float patchA=foamValue(bioRot*driftPos*.16+vec3(0.,clockTime*.04,0.),4096);
      float patchB=foamValue(transpose(bioRot)*driftPos*.42-vec3(clockTime*.05,0.,0.),8192);
      float bloom=pow(smoothstep(.34,.82,.58*patchA+.42*patchB),1.65);
      // Localized electric-sapphire & cyan bioluminescence tracing active surf lace.
      vec3 surfGlow=mix(vec3(.015,.22,.92),vec3(.06,.86,1.0),clamp(foam*.85+breaker*.5,0.,1.));
      waterOut+=surfGlow*(bioMask*bloom*.26);
      // Crisp tiny starry phytoplankton glint sparks across breaking night surf.
      float nearSpark=1.-smoothstep(.05,.65,footprint);
      if(nearSpark>.01) {
        vec3 sp1=bioRot*driftPos*4.6;
        vec3 c1=floor(sp1), f1=fract(sp1)-.5;
        vec3 h1=fract(sin(vec3(dot(c1,vec3(127.1,311.7,74.7)),
                               dot(c1,vec3(269.5,183.3,246.1)),
                               dot(c1,vec3(113.5,271.9,124.6))))*43758.5453);
        float s1=smoothstep(.13,.02,length(f1-(h1-.5)*.64))*smoothstep(.60,.96,h1.x);
        float t1=.45+.55*sin(clockTime*(3.6+4.4*h1.y)+h1.z*41.2);
        vec3 sp2=transpose(bioRot)*driftPos*9.2+vec3(11.7,-5.3,8.1);
        vec3 c2=floor(sp2), f2=fract(sp2)-.5;
        vec3 h2=fract(sin(vec3(dot(c2,vec3(127.1,311.7,74.7)),
                               dot(c2,vec3(269.5,183.3,246.1)),
                               dot(c2,vec3(113.5,271.9,124.6))))*43758.5453);
        float s2=smoothstep(.14,.02,length(f2-(h2-.5)*.64))*smoothstep(.72,.97,h2.x);
        float t2=.45+.55*sin(clockTime*(4.8+3.9*h2.y)+h2.z*29.7);
        waterOut+=vec3(.24,.94,1.0)*(bioMask*nearSpark*(s1*t1*1.15+s2*t2*.90));
      }
    }
  }
  color=vec4(mix(bed,waterOut,shoreline),tagFaunaWater ? -(2.-.72*stormWind) : 1.-.72*stormWind);
}
)GLSL";
}
inline const std::string carrierFragment = carrierFragmentSource(false);

inline constexpr char copyOpaqueCompute[] = R"GLSL(#version 460 core
layout(local_size_x=16,local_size_y=16) in;
layout(binding=0) uniform sampler2D srcDepth;
layout(binding=1) uniform sampler2D srcColor;
layout(r32f,binding=0) writeonly uniform image2D dstDepth;
layout(rgba16f,binding=1) writeonly uniform image2D dstColor;
void main() {
  ivec2 p=ivec2(gl_GlobalInvocationID.xy), sz=imageSize(dstDepth);
  if(any(greaterThanEqual(p,sz))) return;
  imageStore(dstDepth,p,vec4(texelFetch(srcDepth,p,0).r,0.,0.,0.));
  imageStore(dstColor,p,texelFetch(srcColor,p,0));
}
)GLSL";

inline const std::string oceanCullCompute =
    std::string("#version 460 core\n") + oceanTideGLSL + R"GLSL(
layout(local_size_x=64) in;
struct OceanBlock { vec4 bounds; uvec4 meta; };
struct DrawCmd { uint count, instanceCount, firstIndex, baseVertex, baseInstance; };
layout(std430,binding=0) readonly buffer BlockTable { OceanBlock blocks[]; };
layout(std430,binding=1) writeonly buffer DrawCommands { DrawCmd commands[]; };
layout(std430,binding=2) buffer OceanCounters { uint drawCount, copyX, copyY, copyZ; };
layout(binding=5) uniform sampler2DArray provinces;
layout(binding=30) uniform sampler2D hizDepth;
uniform dvec3 eyeD, radial, east, north;
uniform mat4 projection;
uniform vec3 rightDir, upDir, forwardDir, jungleAxis, mountainAxis;
uniform float nearZ, innerSpacing, minWaveH, maxWaveH, eyeClearance;
uniform double globeRadius;
uniform uint blockCount, maxLevel;
uniform ivec2 copyDim;
uniform int useHiZ, checkSurvey;
dvec3 blockDir(dvec2 xy) {
  double R=globeRadius;
  double r2=dot(xy,xy)/(4.lf*R*R);
  return (radial*(1.lf-r2)+(east*xy.x+north*xy.y)/R)/(1.lf+r2);
}
vec4 provinceSample(vec3 dir) {
  vec3 a=abs(dir);
  int f=a.x>=a.y && a.x>=a.z ? (dir.x>0.?0:1) : (a.y>=a.z ? (dir.y>0.?2:3) : (dir.z>0.?4:5));
  vec2 uv=f==0?vec2(-dir.z,-dir.y)/a.x : f==1?vec2(dir.z,-dir.y)/a.x :
          f==2?vec2(dir.x,dir.z)/a.y   : f==3?vec2(dir.x,-dir.z)/a.y :
          f==4?vec2(dir.x,-dir.y)/a.z  : vec2(-dir.x,-dir.y)/a.z;
  return textureLod(provinces,vec3((uv*.5+.5)*(384./385.)+.5/385.,float(f)),0.);
}
void main() {
  uint id=gl_GlobalInvocationID.x;
  if(id>=blockCount) return;
  OceanBlock b=blocks[id];
  if(b.meta.z>maxLevel) return;
  double x0=double(b.bounds.x)*double(innerSpacing);
  double y0=double(b.bounds.y)*double(innerSpacing);
  double x1=double(b.bounds.z)*double(innerSpacing);
  double y1=double(b.bounds.w)*double(innerSpacing);
  double span=max(x1-x0,y1-y0);
  double R=globeRadius;
  if(checkSurvey!=0 && span<15000.lf) {
    bool allInside=true;
    for(int cy=0;cy<2;++cy) for(int cx=0;cx<2;++cx) {
      dvec3 n=blockDir(dvec2(cx==0?x0:x1,cy==0?y0:y1));
      if(!(n.y>.991lf && max(abs(n.x),abs(n.z))*R<15300.lf*n.y))
        allInside=false;
    }
    if(allInside) return;
  }
  double padXY=24.lf;
  double ax0=x0-padXY, ay0=y0-padXY, ax1=x1+padXY, ay1=y1+padXY;
  dvec3 dirs[9];
  float blockLo=minWaveH, blockHi=maxWaveH;
  bool refineH=span<12000.lf;
  if(refineH) { blockLo=1e9; blockHi=-1e9; }
  for(int j=0;j<3;++j) {
    double py=mix(ay0,ay1,0.5lf*double(j));
    for(int i=0;i<3;++i) {
      double px=mix(ax0,ax1,0.5lf*double(i));
      dvec3 n=blockDir(dvec2(px,py));
      dirs[j*3+i]=n;
      if(refineH) {
        vec3 up=vec3(n);
        vec4 prov=provinceSample(up);
        float bed=prov.r;
        if(bed>maxWaveH) {
          blockLo=min(blockLo,-1.);
          blockHi=max(blockHi,1.);
        } else {
          float level=oceanTidalColumn(up)?tideLevel(up):0.;
          float depth=level-bed;
          vec2 hab=prov.ga*vec2(smoothstep(.990,.998,dot(up,jungleAxis)),
                                smoothstep(.93,.99,dot(up,mountainAxis)));
          float damp=1.-.90*max(hab.x,hab.y);
          float amp=depth<=0. ? 0.5 : (depth<25. ? min(28.,0.45*depth+2.5) : 28.)*damp;
          blockLo=min(blockLo,level-amp-0.5);
          blockHi=max(blockHi,level+amp+0.5);
        }
      }
    }
  }
  double sag=min(4000.lf,(span*span)/(16.lf*R));
  double loR=R+double(blockLo)-sag, hiR=R+double(blockHi)+sag;
  bool allBehind=true, anyNearOrBehind=false;
  bool allLeft=true, allRight=true, allBottom=true, allTop=true;
  vec2 ndcMin=vec2(1e30), ndcMax=vec2(-1e30);
  float maxNearestZ=0.;
  for(int idx=0;idx<9;++idx) {
    dvec3 n=dirs[idx];
    for(int k=0;k<2;++k) {
      double rad=(k==0)?loR:hiR;
      vec3 rel=vec3(n*rad-eyeD);
      float vx=dot(rel,rightDir), vy=dot(rel,upDir), vz=dot(rel,forwardDir);
      vec4 clip=projection*vec4(vx,vy,-vz,1.);
      if(vz>nearZ) {
        allBehind=false;
        vec2 ndc=clip.xy/clip.w;
        ndcMin=min(ndcMin,ndc);
        ndcMax=max(ndcMax,ndc);
        maxNearestZ=max(maxNearestZ,nearZ/vz);
      } else {
        anyNearOrBehind=true;
      }
      if(clip.x+clip.w>=0.) allLeft=false;
      if(clip.x-clip.w<=0.) allRight=false;
      if(clip.y+clip.w>=0.) allBottom=false;
      if(clip.y-clip.w<=0.) allTop=false;
    }
  }
  if(span<250000.lf && (allBehind || allLeft || allRight || allBottom || allTop))
    return;
  if(useHiZ!=0 && !anyNearOrBehind && span<250000.lf &&
     (b.meta.z>0u || abs(eyeClearance)>=4.)) {
    vec2 lo=max(ndcMin,vec2(-1.)), hi=min(ndcMax,vec2(1.));
    if(lo.x>hi.x || lo.y>hi.y) return;
    ivec2 sz=textureSize(hizDepth,0);
    ivec2 a=max(ivec2(0),ivec2(floor((.5*lo+.5)*vec2(sz)))-2);
    ivec2 c=min(sz-1,ivec2(floor((.5*hi+.5)*vec2(sz)))+2);
    ivec2 dspan=c-a;
    int top=textureQueryLevels(hizDepth)-1;
    int mip=min(top,max(0,findMSB(max(1,max(dspan.x,dspan.y)))-1));
    ivec2 t0=ivec2(0),t1=ivec2(0);
    for(;;) {
      ivec2 last=textureSize(hizDepth,mip)-1;
      t0=min(a>>mip,last); t1=min(c>>mip,last);
      if(all(lessThanEqual(t1-t0,ivec2(3))) || mip>=top) break;
      ++mip;
    }
    float testZ=maxNearestZ*1.002+1.e-6;
    bool occluded=true;
    for(int y=t0.y;y<=t1.y && occluded;++y)
      for(int x=t0.x;x<=t1.x;++x)
        if(texelFetch(hizDepth,ivec2(x,y),mip).r<=testZ) { occluded=false; break; }
    if(occluded) return;
  }
  uint slot=atomicAdd(drawCount,1u);
  commands[slot]=DrawCmd(b.meta.y,1u,b.meta.x,0u,0u);
  if(slot==0u) {
    copyX=uint(copyDim.x);
    copyY=uint(copyDim.y);
    copyZ=1u;
  }
}
)GLSL";
} // namespace planet::ocean

namespace planet {
class PlanetOcean {
  ocean::OceanEffects effects;
  Program transform{ocean::lineFFT}, unpack{ocean::unpackFFT},
      mipmap{ocean::mipmapFFT};
  Program shelf{ocean::shelfCompute.c_str()},
      copyOpaqueProg{ocean::copyOpaqueCompute},
      cullBlocks{ocean::oceanCullCompute.c_str()};
  GLuint shelfMaps[2]{}, sculptBuffer = 0;
  int activeSculptCount = 0;
  Program surface{ocean::carrierVertex.c_str(), ocean::carrierFragment.c_str()},
      surfaceEarlyZ{ocean::carrierVertex.c_str(),
                    ocean::carrierFragmentSource(true).c_str()},
      breakerPatch{Program::TessStages{
          ocean::carrierVertexSource(ocean::PatchStage::Points).c_str(),
          ocean::breakerPatchControl,
          ocean::carrierVertexSource(ocean::PatchStage::Eval).c_str(),
          ocean::carrierFragmentSource(true, true).c_str()}},
      sprayVeil{ocean::carrierVertexSource(ocean::PatchStage::Veil).c_str(),
                ocean::sprayVeilFragment};
  // Polar breaker patch, generated from the vertex id. A coarse control
  // lattice is tessellated to the fine one only where the curl stands, so
  // flat water away from the breaker never rasterizes sub-pixel triangles.
  static constexpr int patchStride = 2;
  static constexpr int coarseRings = 130, coarseSpokes = 105;
  static constexpr int patchRings = (coarseRings - 1) * patchStride + 1,
                       patchSpokes = (coarseSpokes - 1) * patchStride + 1;
  // The spray veil samples the fine lattice every 1.5 rings and spokes.
  static constexpr float veilStride = 1.5f;
  static constexpr int veilRings = int((patchRings - 1) / veilStride) + 1,
                       veilSpokes = int((patchSpokes - 1) / veilStride) + 1;
  static constexpr float patchInner = 3.f, patchOuter = 180.f,
                         patchHalfAngle = 1.05f, patchCurlFade = 115.f;
  GLuint patchVao = 0, patchIndices = 0, veilVao = 0, veilIndices = 0;
  GLsizei patchIndexCount = 0, veilIndexCount = 0;
  void buildPatch() {
    std::vector<unsigned> idx;
    // One four-corner patch per coarse quad: (i,j), (i+1,j), (i+1,j+1), (i,j+1).
    idx.reserve(size_t(coarseRings - 1) * (coarseSpokes - 1) * 4);
    for (int i = 0; i + 1 < coarseRings; ++i)
      for (int j = 0; j + 1 < coarseSpokes; ++j) {
        unsigned a = unsigned(i * coarseSpokes + j), b = a + coarseSpokes;
        idx.insert(idx.end(), {a, b, b + 1, a + 1});
      }
    glCreateBuffers(1, &patchIndices);
    glNamedBufferStorage(patchIndices, GLsizeiptr(idx.size() * sizeof(unsigned)),
                         idx.data(), 0);
    glCreateVertexArrays(1, &patchVao);
    glVertexArrayElementBuffer(patchVao, patchIndices);
    patchIndexCount = GLsizei(idx.size());
    std::vector<unsigned> veil;
    for (int i = 0; i + 1 < veilRings; ++i)
      for (int j = 0; j + 1 < veilSpokes; ++j) {
        unsigned a = unsigned(i * veilSpokes + j), b = a + 1,
                 c = a + veilSpokes, d = c + 1;
        veil.insert(veil.end(), {a, c, b, b, c, d});
      }
    glCreateBuffers(1, &veilIndices);
    glNamedBufferStorage(veilIndices, GLsizeiptr(veil.size() * sizeof(unsigned)),
                         veil.data(), 0);
    glCreateVertexArrays(1, &veilVao);
    glVertexArrayElementBuffer(veilVao, veilIndices);
    veilIndexCount = GLsizei(veil.size());
  }
  enum {
    BinMode,
    Coefficients,
    ChartData,
    ChartBins,
    ChartIds,
    Vertices,
    Indices,
    StormEnergies,
    BlockTable,
    DrawCommands,
    CullCounters,
    IndirectParams,
    BufferCount
  };
  struct OceanBlock {
    float x0, y0, x1, y1;
    uint32_t firstIndex, indexCount, level, pad;
  };
  GLuint buffers[BufferCount]{}, vao = 0;
  uint32_t blockCount = 0;
  // Two FP32 work sets followed by shape/J, orbital velocity and gradients.
  GLuint fieldTextures[8]{}, copies[2]{};
  int width = 0, height = 0;
  std::vector<ocean::Mode> allModes;
  std::vector<std::array<float, 4>> coeffBuf;
  std::array<int, 19> indexEnds{};
  // Mean-square slope per band, averaged over the variants.
  std::array<float, 4> slopeVariance{};
  const GLenum displacementFormat;
  const ocean::SeaState *seaState = nullptr;
  double energyTick = -1e30, waveTime = 0.;

public:
  void forcing(Program &p) const {
    p.set("preciseDisplacement", int(displacementFormat == GL_RGBA32F));
    p.set("hasSeaState", int(seaState != nullptr));
    if (!seaState)
      return;
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, buffers[StormEnergies]);
    ocean::Packet packet(waveTime);
    glUniform3d(p.loc("packetOrigin"), packet.origin.x, packet.origin.y,
                packet.origin.z);
    p.set("packetAlong", packet.along.render());
    p.set("packetAcross", packet.across.render());
    p.set("packetAge", packet.age);
    glUniform4fv(p.loc("packetModes"), 10, &packet.modes[0].x);
    p.set("energyBlend", std::clamp(float((waveTime - energyTick) / 30.), 0.f, 1.f));
  }

private:
  static GLuint arrayTexture(GLenum format, int levels) {
    GLuint tex;
    glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &tex);
    glTextureStorage3D(tex, levels, format, 256, 256, 4 * ocean::variants);
    glTextureParameteri(tex, GL_TEXTURE_MIN_FILTER,
                        levels > 1 ? GL_LINEAR_MIPMAP_LINEAR : GL_NEAREST);
    glTextureParameteri(tex, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    return tex;
  }
  template <class T> void store(int index, const std::vector<T> &data) {
    glNamedBufferData(buffers[index], GLsizeiptr(data.size() * sizeof(T)),
                      data.data(), GL_STATIC_DRAW);
  }
  void buildGrid() {
    std::vector<V3> verts;
    std::vector<unsigned> indices;
    std::vector<OceanBlock> blocks;
    std::array<unsigned, 129 * 129> finer{}, current{};
    for (size_t level = 0; level < indexEnds.size(); ++level) {
      int scale = 1 << level;
      for (int y = -64; y <= 64; ++y)
        for (int x = -64; x <= 64; ++x) {
          int distance = std::max(std::abs(x), std::abs(y));
          if (level && distance < 32)
            continue;
          unsigned &index = current[(y + 64) * 129 + x + 64];
          if (level && distance == 32) {
            index = finer[(2 * y + 64) * 129 + 2 * x + 64];
            continue;
          }
          // Ease the last two rows onto the next dyadic lattice. At the join
          // both meshes reference the very same perimeter vertex and LOD.
          float edge = geology::ease(62, 64, float(distance));
          index = unsigned(verts.size());
          verts.push_back({(x - edge * (x & 1)) * scale,
                           (y - edge * (y & 1)) * scale, scale * (1.f + edge)});
        }
      // The first seven levels form the 0.5–32 m near clipmap. Each outer
      // annulus then adds twelve quadtree leaves on the same spherical chart.
      // Their inner edges reuse the coarsest clipmap before continuing to
      // the horizon. A single indexed draw owns both sides of the join.
      for (int by = 0; by < 4; ++by)
        for (int bx = 0; bx < 4; ++bx) {
          if (level && bx >= 1 && bx <= 2 && by >= 1 && by <= 2)
            continue;
          uint32_t firstIndex = uint32_t(indices.size());
          for (int y = by * 32; y < (by + 1) * 32; ++y)
            for (int x = bx * 32; x < (bx + 1) * 32; ++x) {
              size_t i = size_t(y) * 129 + x;
              indices.insert(indices.end(),
                             {current[i], current[i + 1], current[i + 130],
                              current[i], current[i + 130], current[i + 129]});
            }
          float x0 = float((bx * 32 - 64) * scale),
                y0 = float((by * 32 - 64) * scale),
                x1 = float(((bx + 1) * 32 - 64) * scale),
                y1 = float(((by + 1) * 32 - 64) * scale);
          blocks.push_back({x0, y0, x1, y1, firstIndex,
                            uint32_t(indices.size()) - firstIndex,
                            uint32_t(level), 0u});
        }
      current.swap(finer);
      indexEnds[level] = int(indices.size());
    }
    store(Vertices, verts);
    store(Indices, indices);
    blockCount = uint32_t(blocks.size());
    store(BlockTable, blocks);
    glNamedBufferData(buffers[DrawCommands],
                      GLsizeiptr(blocks.size() * 5 * sizeof(GLuint)), nullptr,
                      GL_DYNAMIC_DRAW);
    glNamedBufferData(buffers[CullCounters], 4 * sizeof(GLuint), nullptr,
                      GL_DYNAMIC_DRAW);
    glNamedBufferData(buffers[IndirectParams], 4 * sizeof(GLuint), nullptr,
                      GL_DYNAMIC_DRAW);
    glCreateVertexArrays(1, &vao);
    glVertexArrayVertexBuffer(vao, 0, buffers[Vertices], 0, sizeof(V3));
    glVertexArrayElementBuffer(vao, buffers[Indices]);
    glEnableVertexArrayAttrib(vao, 0);
    glVertexArrayAttribFormat(vao, 0, 3, GL_FLOAT, GL_FALSE, 0);
    glVertexArrayAttribBinding(vao, 0, 0);
  }
  void ensureCopies(int w, int h) {
    if (w == width && h == height)
      return;
    glDeleteTextures(2, copies);
    glCreateTextures(GL_TEXTURE_2D, 2, copies);
    for (int i = 0; i < 2; ++i) {
      glTextureStorage2D(copies[i], 1, i == 0 ? GL_R32F : GL_RGBA16F, w, h);
      glTextureParameteri(copies[i], GL_TEXTURE_MIN_FILTER, GL_NEAREST);
      glTextureParameteri(copies[i], GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    }
    width = w;
    height = h;
  }
public:
  std::array<GLuint, 2> copyOpaque(GLuint depth, GLuint color, int w, int h) {
    ensureCopies(w, h);
    copyOpaqueProg.use();
    glBindTextureUnit(0, depth);
    glBindTextureUnit(1, color);
    glBindImageTexture(0, copies[0], 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
    glBindImageTexture(1, copies[1], 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA16F);
    glDispatchCompute((w + 15) / 16, (h + 15) / 16, 1);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                    GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    return {copies[0], copies[1]};
  }

public:
  explicit PlanetOcean(const std::vector<ocean::Mode> *oracle = nullptr, bool highPrecision = true)
      : displacementFormat(highPrecision ? GL_RGBA32F : GL_RGBA16F) {
    glCreateBuffers(BufferCount, buffers);
    std::vector<int> lookup(12 * 256 * 256, -1);
    for (int v = 0; v < ocean::variants; ++v) {
      for (auto &m : oracle ? *oracle : ocean::modes()[v]) {
        lookup[(((v * 4 + m.band) * 256 + (m.iy & 255)) * 256) + (m.ix & 255)] =
            int(allModes.size());
        allModes.push_back(m);
        slopeVariance[m.band] += float(.5 * m.amplitude * m.amplitude *
                                       (m.kx * m.kx + m.ky * m.ky) /
                                       ocean::variants);
      }
    }
    store(BinMode, lookup);
    coeffBuf.resize(allModes.size());
    glNamedBufferData(buffers[Coefficients],
                      GLsizeiptr(coeffBuf.size() * sizeof(coeffBuf[0])),
                      nullptr, GL_STREAM_DRAW);
    auto &a = ocean::atlas();
    store(ChartData, a.charts);
    store(ChartBins, a.bins);
    store(ChartIds, a.ids);
    for (int i = 0; i < 8; ++i)
      fieldTextures[i] = arrayTexture(i == 1 || i == 3 ? GL_RG32F
                                      : i < 4          ? GL_RGBA32F
                                      : i == 4         ? displacementFormat
                                      : i == 7         ? GL_RG16F
                                                       : GL_RGBA16F,
                                      i < 4 ? 1 : 9);
    glCreateTextures(GL_TEXTURE_2D, 2, shelfMaps);
    for (GLuint tex : shelfMaps) {
      glTextureStorage2D(tex, 1, GL_RGBA16F, 128, 128);
      for (auto name : {GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER})
        glTextureParameteri(tex, name, GL_LINEAR);
      for (auto name : {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T})
        glTextureParameteri(tex, name, GL_CLAMP_TO_EDGE);
    }
    buildGrid();
  }
  PlanetOcean(const PlanetOcean &) = delete;
  ~PlanetOcean() {
    glDeleteTextures(2, shelfMaps);
    glDeleteTextures(2, copies);
    glDeleteTextures(8, fieldTextures);
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(BufferCount, buffers);
    if (patchVao) {
      glDeleteVertexArrays(1, &patchVao);
      glDeleteBuffers(1, &patchIndices);
      glDeleteVertexArrays(1, &veilVao);
      glDeleteBuffers(1, &veilIndices);
    }
  }
  void sculptVolumes(int count, GLuint buffer,
                     std::array<float, 4> bounds = {0.f, 0.f, 0.f, 0.f}) {
    activeSculptCount = count;
    voxelCount(surface, count, bounds);
    sculptBuffer = buffer;
  }
  void twilightWater(float weight) { effects.twilight=weight; }
  void hullWake(std::array<Axis, 2> tips, float strength) {
    effects.hullContacts = tips;
    effects.hullWake = strength;
  }
  GLuint shape() const { return fieldTextures[4]; }
  GLuint motion() const { return fieldTextures[5]; }
  GLuint transformed() const { return fieldTextures[0]; }
  void bindField() const {
    glBindTextureUnit(0, shape());
    glBindTextureUnit(1, fieldTextures[6]);
    glBindTextureUnit(4, fieldTextures[7]);
    glBindTextureUnit(6, motion());
    for (int i = ChartData; i <= ChartIds; ++i)
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, i, buffers[i]);
  }
  std::array<GLuint, 2> prepareShelf(GLuint bed, Axis anchor, Axis east,
                                     Axis north, int x, int y, float cell) {
    shelf.use();
    bindField();
    forcing(shelf);
    shelf.set("resolveWaves", 1.f);
    shelf.set("cell", cell);
    glUniform2i(shelf.loc("corner"), x, y);
    auto set = [&](const char *name, Axis d) {
      glUniform3d(shelf.loc(name), d.x, d.y, d.z);
    };
    set("anchor", anchor);
    set("east", east);
    set("north", north);
    glBindTextureUnit(7, bed);
    for (int i = 0; i < 2; ++i)
      glBindImageTexture(i, shelfMaps[i], 0, GL_FALSE, 0, GL_WRITE_ONLY,
                         GL_RGBA16F);
    glDispatchCompute(16, 16, 1);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
    return {shelfMaps[0], shelfMaps[1]};
  }
  void evolve(double time, const ocean::SeaState *state = nullptr) {
    waveTime = time;
    double tick = std::floor(time / 30.) * 30.;
    if (state && (state != seaState || tick != energyTick)) {
      store(StormEnergies, state->interval(time));
      energyTick = tick;
    }
    seaState = state;
    for (size_t i = 0; i < allModes.size(); ++i) {
      const auto &m = allModes[i];
      double phase = std::remainder(m.phase - time * m.omega, 2 * pi),
             amp = 32768. * m.amplitude;
      coeffBuf[i] = {float(amp * std::cos(phase)), float(amp * std::sin(phase)),
                     float(m.omega), 0};
    }
    glNamedBufferSubData(buffers[Coefficients], 0,
                         GLsizeiptr(coeffBuf.size() * sizeof(coeffBuf[0])),
                         coeffBuf.data());
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buffers[BinMode]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, buffers[Coefficients]);
    transform.use();
    for (int pass = 0; pass < 2; ++pass) {
      transform.set("axisPass", pass);
      for (int i = 0; i < 4; ++i)
        glBindImageTexture(i, fieldTextures[(i + 2 * pass) % 4], 0, GL_TRUE, 0,
                           i < 2 ? GL_READ_ONLY : GL_WRITE_ONLY,
                           i % 2 ? GL_RG32F : GL_RGBA32F);
      glDispatchCompute(256, 12, 1);
      glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    }
    unpack.use();
    for (int i = 0; i < 6; ++i)
      glBindImageTexture(i, fieldTextures[i < 2 ? i : i + 2], 0, GL_TRUE, 0,
                         i < 2 ? GL_READ_ONLY : GL_WRITE_ONLY,
                         i == 0   ? GL_RGBA32F
                         : i == 1 ? GL_RG32F
                         : i == 2 ? displacementFormat
                         : i == 5 ? GL_RG16F
                                  : GL_RGBA16F);
    glDispatchCompute(32, 32, 12);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                    GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    mipmap.use();
    for (int i = 0; i < 4; ++i)
      glBindTextureUnit(i, fieldTextures[4 + i]);
    for (int mip = 1, sz = 128; mip < 9; ++mip, sz >>= 1) {
      mipmap.set("srcMip", mip - 1);
      mipmap.set("dstSize", sz);
      for (int i = 0; i < 4; ++i)
        glBindImageTexture(i, fieldTextures[4 + i], mip, GL_TRUE, 0,
                           GL_WRITE_ONLY,
                           i == 0   ? displacementFormat
                           : i == 3 ? GL_RG16F
                                    : GL_RGBA16F);
      GLuint groups = GLuint((sz + 7) / 8);
      glDispatchCompute(groups, groups, 12);
      glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                      GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    }
  }
  void draw(const RenderFrame &f, const SurfaceLighting &light,
            GLuint provinces, GLuint sceneFbo, GLuint depth, GLuint color,
            int w, int h, float clearance, const OceanSample &eyeWater,
            bool offshore, GLuint cloudShapeTex, GLuint cloudChart,
            const std::vector<Axis> & = {}, bool tagFaunaWater = false,
            GLuint hizDepth = 0, float maxTide = 0.f) {
    effects.marine = light.marine;
    double alt = std::sqrt(inner(f.eyeD, f.eyeD)) - radius;
    Axis eyeDir = normalized(f.eyeD);
    Axis n = offshore && std::abs(clearance) < 2. ? eyeWater.material : eyeDir,
         e = normalized(
             wedge(std::abs(n.z) < .95 ? Axis{0, 0, 1} : Axis{0, 1, 0}, n));
    Axis north = wedge(n, e);
    Matrix proj = sceneProjection(f);
    float spacing = float(std::max(.5, std::abs(alt) * .0012));
    if (offshore && std::abs(clearance) < 2.)
      spacing = .02f;
    double horizon = radius * std::sqrt(2. * std::max(0., alt + 30.) / radius);
    int level = std::clamp(
        int(std::ceil(std::log2((horizon * 1.5 + 10000.) / (64. * spacing)))),
        0, int(indexEnds.size()) - 1);
    const bool useCull = alt < 50000. && blockCount > 0;
    if (useCull) {
      const GLuint zeros[4]{0u, 0u, 0u, 0u};
      glNamedBufferSubData(buffers[CullCounters], 0, sizeof(zeros), zeros);
      cullBlocks.use();
      glUniform3d(cullBlocks.loc("eyeD"), f.eyeD.x, f.eyeD.y, f.eyeD.z);
      glUniform3d(cullBlocks.loc("radial"), n.x, n.y, n.z);
      glUniform3d(cullBlocks.loc("east"), e.x, e.y, e.z);
      glUniform3d(cullBlocks.loc("north"), north.x, north.y, north.z);
      cullBlocks.set("projection", proj);
      cullBlocks.set("rightDir", f.right);
      cullBlocks.set("upDir", f.up);
      cullBlocks.set("forwardDir", f.forward);
      cullBlocks.set("jungleAxis", jungleRegion());
      cullBlocks.set("mountainAxis", mountainRegion());
      cullBlocks.set("nearZ", f.nearZ);
      cullBlocks.set("innerSpacing", spacing);
      float wavePad = std::max(22.f, maxTide + 18.f);
      cullBlocks.set("minWaveH", -wavePad);
      cullBlocks.set("maxWaveH", wavePad);
      cullBlocks.set("eyeClearance", clearance);
      glUniform1d(cullBlocks.loc("globeRadius"), double(radius));
      glUniform1ui(cullBlocks.loc("blockCount"), blockCount);
      glUniform1ui(cullBlocks.loc("maxLevel"), GLuint(level));
      glUniform2i(cullBlocks.loc("copyDim"), (w + 15) / 16, (h + 15) / 16);
      cullBlocks.set("useHiZ", int(hizDepth != 0));
      cullBlocks.set("checkSurvey", int(eyeDir.y > .90 && alt < 20000.));
      glBindTextureUnit(5, provinces);
      if (hizDepth)
        glBindTextureUnit(30, hizDepth);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buffers[BlockTable]);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, buffers[DrawCommands]);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, buffers[CullCounters]);
      glDispatchCompute((blockCount + 63u) / 64u, 1, 1);
      glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT |
                      GL_BUFFER_UPDATE_BARRIER_BIT);
      glCopyNamedBufferSubData(buffers[CullCounters], buffers[IndirectParams], 0,
                               0, 4 * sizeof(GLuint));
      glMemoryBarrier(GL_COMMAND_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
      ensureCopies(w, h);
      copyOpaqueProg.use();
      glBindTextureUnit(0, depth);
      glBindTextureUnit(1, color);
      glBindImageTexture(0, copies[0], 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_R32F);
      glBindImageTexture(1, copies[1], 0, GL_FALSE, 0, GL_WRITE_ONLY,
                         GL_RGBA16F);
      glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, buffers[IndirectParams]);
      glDispatchComputeIndirect(sizeof(GLuint));
      glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, 0);
      glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                      GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    } else {
      copyOpaque(depth, color, w, h);
    }
    glBindTextureUnit(19, light.columnMap);
    auto bindWaves = [&](Program &p) {
      bindField();
      forcing(p);
      glBindTextureUnit(5, provinces);
      if (p.loc("waterWindow") >= 0) {
        light.bindWater(p);
        p.set("jungleAxis", jungleRegion());
        p.set("mountainAxis", mountainRegion());
      }
    };
    if (offshore && clearance < 450.) {
      // Replay only the ticks a frame skipped. The pass below advances the
      // foam across the last one, so a steady frame rate never runs the
      // spectrum twice.
      double start = effects.firstHistoryTick(f), last = f.time - .125;
      if (start < last + 1.e-6) {
        RenderFrame tick = f;
        for (tick.time = start; tick.time < last + 1.e-6; tick.time += .125) {
          evolve(tick.time, seaState);
          effects.prepare(tick, w, h, clearance, float(eyeWater.exposure),
                          eyeWater.material, true, bindWaves, seaState, true, eyeWater.tideOffset);
        }
        evolve(f.time, seaState);
      }
    }
    effects.prepare(f, w, h, clearance, float(eyeWater.exposure),
                    eyeWater.material, offshore, bindWaves, seaState, false, eyeWater.tideOffset);
    glBindFramebuffer(GL_FRAMEBUFFER, sceneFbo);
    if (auto face = effects.faceTexture()) {
      glNamedFramebufferTexture(sceneFbo, GL_COLOR_ATTACHMENT1, face, 0);
      const GLenum targets[]{GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
      glNamedFramebufferDrawBuffers(sceneFbo, 2, targets);
    }
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_GREATER);
    glDepthMask(GL_TRUE);
    const bool useEarlyZ = activeSculptCount == 0 && alt < 20000. && eyeDir.y < .90;
    auto setup = [&](Program &surf) {
    surf.use();
    surf.set("tagFaunaWater", int(tagFaunaWater));
    if (sculptBuffer && !useEarlyZ)
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, sculptVolumeBinding, sculptBuffer);
    light.apply(surf, 8);
    forcing(surf);
    effects.bindSurface(surf, f);
    surf.set("wind10", surfaceWind(eyeDir.render(), f.time));
    surf.set("shapeNoise", 24);
    glBindTextureUnit(24, cloudShapeTex);
    glBindTextureUnit(25, cloudChart);
    glBindTextureUnit(26, light.sky.skyLut);
    float centers[16]{};
    for (int i = 0; i < 4; ++i) {
      auto c = vortexCenter(i, f.time);
      centers[4 * i] = c.x;
      centers[4 * i + 1] = c.y;
      centers[4 * i + 2] = c.z;
      centers[4 * i + 3] = AirColumn::seaRadius / vortices[i].radiusKm;
    }
    glUniform4fv(surf.loc("storms"), 4, centers);
    surf.set("flow", float(std::cos(cloudFlowAngle(f.time))),
             float(std::sin(cloudFlowAngle(f.time))));
    bindField();
    glBindTextureUnit(2, copies[0]);
    glBindTextureUnit(3, copies[1]);
    glBindTextureUnit(5, provinces);
    auto bindAxis = [&](const char *key, Axis a) {
      glUniform3d(surf.loc(key), a.x, a.y, a.z);
    };
    bindAxis("eyeD", f.eyeD);
    bindAxis("radial", n);
    bindAxis("east", e);
    bindAxis("north", north);
    surf.set("jungleAxis", jungleRegion());
    surf.set("mountainAxis", mountainRegion());
    surf.set("projection", proj);
    surf.set("forwardDir", f.forward);
    surf.set("rightDir", f.right);
    surf.set("upDir", f.up);
    float resolveAlt = 1.f - geology::ease(250000.f, 300000.f, float(std::abs(alt)));
    surf.set("resolveWaves", resolveAlt);
    surf.set("innerSpacing", spacing);
    surf.set("eyeAltitude", float(alt));
    surf.set("eyeClearance", clearance);
    surf.set("bandSlope", slopeVariance[0], slopeVariance[1],
             slopeVariance[2], slopeVariance[3]);
    auto wrapped = [](double v) {
      return float(v - 65536. * std::floor(v / 65536.));
    };
    surf.set("eyeCell", V3{wrapped(f.eyeD.x), wrapped(f.eyeD.y),
                           wrapped(f.eyeD.z)});
    surf.set("nearZ", f.nearZ);
    };
    // A shore observer above a live coastal shelf sees the breaker through a
    // dense polar patch that can fold into a plunging curl.
    const bool coastPatch = useEarlyZ && light.water && light.water->live &&
                            light.water->coastalStage && clearance > .5f &&
                            alt < 2000. && !std::getenv("OUTCROP_NO_BREAKER_PATCH");
    float fwdE = float(f.forward.x * e.x + f.forward.y * e.y + f.forward.z * e.z),
          fwdN = float(f.forward.x * north.x + f.forward.y * north.y +
                       f.forward.z * north.z);
    float fwdLen = std::max(1.e-4f, std::sqrt(fwdE * fwdE + fwdN * fwdN));
    fwdE /= fwdLen;
    fwdN /= fwdLen;
    if (coastPatch) {
      if (!patchVao)
        buildPatch();
      setup(breakerPatch);
      breakerPatch.set("patchPolar", patchInner, std::log(patchOuter / patchInner),
                       patchHalfAngle, patchCurlFade);
      glUniform2i(breakerPatch.loc("patchDim"), patchRings, patchSpokes);
      glUniform2i(breakerPatch.loc("latticeDim"), coarseRings, coarseSpokes);
      breakerPatch.set("latticeStride", float(patchStride));
      breakerPatch.set("tessLevel", float(patchStride));
      breakerPatch.set("patchFwd", fwdE, fwdN);
      glBindVertexArray(patchVao);
      glPatchParameteri(GL_PATCH_VERTICES, 4);
      glDrawElements(GL_PATCHES, patchIndexCount, GL_UNSIGNED_INT, nullptr);
    }
    Program &surf = useEarlyZ ? surfaceEarlyZ : surface;
    setup(surf);
    surf.set("patchCut", patchInner, patchOuter, patchHalfAngle, coastPatch ? 1.f : 0.f);
    surf.set("patchFwd", fwdE, fwdN);
    glBindVertexArray(vao);
    if (useCull) {
      glBindBuffer(GL_DRAW_INDIRECT_BUFFER, buffers[DrawCommands]);
      glBindBuffer(GL_PARAMETER_BUFFER, buffers[IndirectParams]);
      glMultiDrawElementsIndirectCount(GL_TRIANGLES, GL_UNSIGNED_INT, nullptr,
                                       0, GLsizei(blockCount), 0);
      glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
      glBindBuffer(GL_PARAMETER_BUFFER, 0);
    } else {
      glDrawElements(GL_TRIANGLES, indexEnds[level], GL_UNSIGNED_INT, nullptr);
    }
    if (coastPatch) {
      // Spray over the finished water: depth tested, never written, and kept
      // out of the face tag and the scene alpha.
      setup(sprayVeil);
      sprayVeil.set("patchPolar", patchInner, std::log(patchOuter / patchInner),
                    patchHalfAngle, patchCurlFade);
      glUniform2i(sprayVeil.loc("patchDim"), patchRings, patchSpokes);
      glUniform2i(sprayVeil.loc("latticeDim"), veilRings, veilSpokes);
      sprayVeil.set("latticeStride", veilStride);
      sprayVeil.set("patchFwd", fwdE, fwdN);
      glDepthMask(GL_FALSE);
      glEnable(GL_BLEND);
      glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
      glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_FALSE);
      glColorMaski(1, GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
      glBindVertexArray(veilVao);
      glDrawElements(GL_TRIANGLES, veilIndexCount, GL_UNSIGNED_INT, nullptr);
      glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
      glColorMaski(1, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
      glDisable(GL_BLEND);
      glDepthMask(GL_TRUE);
      glBindVertexArray(vao);
    }
    effects.finishMask(sceneFbo, clearance, f, light.shadows);
  }
  GLuint mask() const { return effects.waterMask(); }
  GLuint previousMask() const { return effects.previousMask(); }
  GLuint volume() const { return effects.fogVolume(); }
  void drawParticles(const RenderFrame &f, GLuint depth,
                     const std::vector<Axis> &mouths, const std::vector<Axis> &seeps,
                     const ocean::WakeSources &sources,
                     const std::vector<ocean::WarmRimAnchor> &warmRims = {}) {
    effects.drawParticles(f, depth, vao, mouths, seeps, sources, warmRims);
  }
};
class OceanProfile {
  struct Slot {
    std::array<GLuint, 6> query{};
    bool pending = false;
  };
  std::array<Slot, 12> slots{};
  std::array<std::vector<double>, 3> times;
  size_t next = 0;
  Slot *active = nullptr;
  void collect(Slot &slot) {
    GLuint64 t[6]{};
    for (int i = 0; i < 6; ++i)
      glGetQueryObjectui64v(slot.query[i], GL_QUERY_RESULT, &t[i]);
    times[0].push_back((t[2] - t[1]) * 1.e-6);
    times[1].push_back((t[3] - t[5]) * 1.e-6);
    times[2].push_back((t[4] - t[0]) * 1.e-6);
    slot.pending = false;
  }

public:
  int frames = 0;
  OceanProfile() {
    if (const char *n = std::getenv("OUTCROP_OCEAN_PROFILE"))
      frames = std::clamp(std::atoi(n), 1, 18000);
  }
  ~OceanProfile() {
    for (auto &s : slots)
      if (s.query[0])
        glDeleteQueries(6, s.query.data());
  }
  void begin() {
    auto &s = slots[next++ % slots.size()];
    // Offline benchmark only. Drain the oldest completed frame before its
    // slot is reused so GPU-heavy frames have the same sampling probability.
    if (s.pending)
      collect(s);
    if (!s.query[0])
      glGenQueries(6, s.query.data());
    active = &s;
    mark(0);
  }
  void mark(int i) {
    if (!active)
      return;
    glQueryCounter(active->query[i], GL_TIMESTAMP);
    if (i == 4) {
      active->pending = true;
      active = nullptr;
    }
  }
  void report(int w, int h) {
    for (auto &s : slots)
      if (s.pending)
        collect(s);
    if (times[0].empty())
      return;
    std::printf(
        "Ocean GPU %dx%d, %zu frames, milliseconds (median / p95 / p99)\n", w,
        h, times[0].size());
    const char *names[] = {"FFT", "carrier", "frame"};
    for (int i = 0; i < 3; ++i) {
      auto &v = times[i];
      std::sort(v.begin(), v.end());
      auto p = [&](double fraction) {
        return v[size_t(std::ceil(fraction * v.size())) - 1];
      };
      std::printf("%s %.6f / %.6f / %.6f\n", names[i], p(.5), p(.95), p(.99));
    }
    GLenum error = glGetError();
    std::printf("GL 0x%x\n", error);
    if (error != GL_NO_ERROR)
      throw std::runtime_error("OpenGL error during ocean capture");
  }
};

} // namespace planet
