#pragma once
#include "planet_tides.hpp"
#include <GL/glew.h>
#include <array>
#include <cstddef>
#include <cstring>

namespace planet::tides {
struct alignas(16) TideSiteStd140 {
  vec4 centre, q0, q1, q2;
};
struct alignas(16) TideBlockStd140 {
  vec4 tideInfo;
  std::array<TideSiteStd140, 8> tideSites;
  vec4 basinFrame[2][3], basinFault[2][2], basinLevel[2];
  vec4 tideHistory[128][3], historyHead;
  vec4 moonPos[4], moonLook[4], moonEast[4], moonNorth[4];
  vec4 siteAccel[8][2], transport[2], tideLimits, longHistory;
};
static_assert(sizeof(vec4) == 16 && sizeof(TideSiteStd140) == 64);
static_assert(offsetof(TideSiteStd140, centre) == 0 &&
              offsetof(TideSiteStd140, q0) == 16 &&
              offsetof(TideSiteStd140, q1) == 32 &&
              offsetof(TideSiteStd140, q2) == 48);
#define TIDE_OFFSET(name, slot)                                                \
  static_assert(offsetof(TideBlockStd140, name) == 16 * (slot))
TIDE_OFFSET(tideInfo, 0);
TIDE_OFFSET(tideSites, 1);
TIDE_OFFSET(basinFrame, 33);
TIDE_OFFSET(basinFault, 39);
TIDE_OFFSET(basinLevel, 43);
TIDE_OFFSET(tideHistory, 45);
TIDE_OFFSET(historyHead, 429);
TIDE_OFFSET(moonPos, 430);
TIDE_OFFSET(moonLook, 434);
TIDE_OFFSET(moonEast, 438);
TIDE_OFFSET(moonNorth, 442);
TIDE_OFFSET(siteAccel, 446);
TIDE_OFFSET(transport, 462);
TIDE_OFFSET(tideLimits, 464);
TIDE_OFFSET(longHistory, 465);
#undef TIDE_OFFSET
static_assert(sizeof(TideBlockStd140) == 466 * 16 &&
              sizeof(TideBlockStd140) <= 16384);

inline vec4 packed(Axis v, double w) {
  return {float(v.x), float(v.y), float(v.z), float(w)};
}
inline vec4 packed(const Tensor &q) {
  return {float(q.xx), float(q.xy), float(q.xz), float(q.yy)};
}
struct alignas(16) HistoryTensor {
  vec4 q0, q1, q2, q3;
  explicit HistoryTensor(const TideSignal &s = {})
      : q0(packed(s.q)),
        q1(float(s.q.yz), float(s.rate.xx), float(s.rate.xy), float(s.rate.xz)),
        q2(float(s.rate.yy), float(s.rate.yz), float(s.accel.xx),
           float(s.accel.xy)),
        q3(float(s.accel.xz), float(s.accel.yy), float(s.accel.yz), 0) {}
};
struct alignas(16) HistoryKnot {
  HistoryTensor site[8];
  vec4 basin;
};
static_assert(sizeof(HistoryKnot) == 33 * 16);
inline HistoryKnot packKnot(const TideFrame &f) {
  HistoryKnot knot;
  for (size_t i = 0; i < 8; ++i)
    knot.site[i] = HistoryTensor(f.sites[i]);
  knot.basin = {float(f.basins[0].level), float(f.basins[1].level),
                float(f.basins[0].rate), float(f.basins[1].rate)};
  return knot;
}
inline TideBlockStd140 packTideBlock(const TideField &field, double time) {
  if (time != field.time())
    throw std::logic_error("Advance TideField before GPU upload");
  const auto &s = field.system();
  const auto &frame = field.frame();
  auto &ring = field.history();
  auto &coarse = field.history(1);
  TideBlockStd140 out{};
  out.tideInfo = {s.moons.empty() || s.gain == 0 ? 0.f
                                                 : float(1 + s.sites.size()),
                  float(s.basins.size()), 128, float(ring.spacing)};
  out.historyHead = {float(time - ring.newest), float(ring.head), 0, 0};
  out.longHistory = {float(time - coarse.newest), float(coarse.head),
                     float(coarse.spacing), float(field.highMarkSpan())};
  // Tight conservative upper bounds for GPU tidal history rejection.
  // Basin high marks use the exact same Hermite cubic turning-point scan as the shader.
  auto basinMaxOver = [&](size_t k, const auto &hist, double limit) {
    auto cap = [&](double v, double r) {
      return std::abs(v) >= s.maxAbsLevelM
                 ? std::pair<double, double>{std::clamp(v, -s.maxAbsLevelM,
                                                        s.maxAbsLevelM),
                                             0.}
                 : std::pair<double, double>{v, r};
    };
    auto prev = cap(frame.basins[k].level, frame.basins[k].rate);
    double top = prev.first, prevAge = 0.;
    double offset = time - hist.newest, spacing = hist.spacing;
    int head = hist.head;
    for (int j = 0; j <= TideField::historyCount; ++j) {
      double age = offset + double(j) * spacing, dt = age - prevAge;
      if (dt <= 0.)
        continue;
      const auto &f =
          j == TideField::historyCount
              ? hist.tail
              : hist.samples[(head - j + TideField::historyCount) %
                             TideField::historyCount];
      auto older = cap(f.basins[k].level, f.basins[k].rate);
      double span = older.first - prev.first, c = -dt * prev.second,
             e = -dt * older.second;
      double px = -2. * span + c + e, py = 3. * span - 2. * c - e, pz = c,
             pw = prev.first;
      double end = std::min(1., (limit - prevAge) / dt);
      double t0 = -1., t1 = -1.;
      if (std::abs(px) < 1e-12) {
        if (py != 0.)
          t0 = -.5 * pz / py;
      } else {
        double disc = py * py - 3. * px * pz;
        if (disc > 0.) {
          double sdisc = std::sqrt(disc);
          double r0 = (-py - sdisc) / (3. * px),
                 r1 = (-py + sdisc) / (3. * px);
          t0 = std::min(r0, r1);
          t1 = std::max(r0, r1);
        }
      }
      auto poly = [&](double x) { return ((px * x + py) * x + pz) * x + pw; };
      for (double hi : {t0, t1, end})
        if (hi > 0. && hi <= end)
          top = std::max(top, poly(hi));
      if (age >= limit)
        break;
      prev = older;
      prevAge = age;
    }
    return float(std::clamp(top, -s.maxAbsLevelM, s.maxAbsLevelM));
  };
  auto tensorFrob = [](const Tensor &q) {
    double zz = -(q.xx + q.yy);
    return std::sqrt(q.xx * q.xx + q.yy * q.yy + zz * zz +
                     2. * (q.xy * q.xy + q.xz * q.xz + q.yz * q.yz));
  };
  const double omega = std::max(field.frequency(), 1e-12);
  auto siteBoundOver = [&](size_t i, const auto &hist, double limit) {
    double beta = i ? std::abs(s.sites[i - 1].asymmetry) : 0.;
    auto boundSig = [&](const TideSignal &sig) {
      double l = tensorFrob(sig.q), r = tensorFrob(sig.rate),
             a = tensorFrob(sig.accel);
      double vMax = l + beta * std::sqrt(l * l + (r / omega) * (r / omega));
      double rMax = r + 2. * beta * (r + a / omega);
      return std::pair<double, double>{std::min(s.maxAbsLevelM, vMax), rMax};
    };
    auto prev = boundSig(frame.sites[i]);
    double top = prev.first, prevAge = 0.;
    double offset = time - hist.newest, spacing = hist.spacing;
    int head = hist.head;
    for (int j = 0; j <= TideField::historyCount; ++j) {
      double age = offset + double(j) * spacing, dt = age - prevAge;
      if (dt <= 0.)
        continue;
      const auto &f =
          j == TideField::historyCount
              ? hist.tail
              : hist.samples[(head - j + TideField::historyCount) %
                             TideField::historyCount];
      auto older = boundSig(f.sites[i]);
      double segMax = std::max(prev.first, older.first) +
                      .20 * dt * (prev.second + older.second);
      top = std::max(top, segMax);
      if (age >= limit)
        break;
      prev = older;
      prevAge = age;
    }
    return float(std::min(s.maxAbsLevelM, top + .01));
  };
  float globalCoarseMax = 0.f, globalRingMax = 0.f;
  for (size_t i = 0; i <= s.sites.size(); ++i) {
    HistoryTensor h(frame.sites[i]);
    auto &site = out.tideSites[i];
    site.q0 = h.q0;
    site.q1 = h.q1;
    site.q2 = {h.q2.x, h.q2.y, i ? float(s.sites[i - 1].asymmetry) : 0,
               float(field.frequency())};
    if (i)
      site.centre = packed(s.sites[i - 1].direction, s.sites[i - 1].radiusM);
    out.siteAccel[i][0] = packed(frame.sites[i].accel);
    out.siteAccel[i][1].x = float(frame.sites[i].accel.yz);
    out.siteAccel[i][1].y = i && s.sites[i - 1].surveySquare ? 1.f : 0.f;
    float cMax =
        out.tideInfo.x > 0.f ? siteBoundOver(i, coarse, field.highMarkSpan()) : 0.f;
    float rMax = out.tideInfo.x > 0.f ? siteBoundOver(i, ring, 19200.) : 0.f;
    out.siteAccel[i][1].z = cMax;
    out.siteAccel[i][1].w = rMax;
    globalCoarseMax = std::max(globalCoarseMax, cMax);
    globalRingMax = std::max(globalRingMax, rMax);
  }
  double maxBasinRate = 0.;
  for (size_t i = 0; i < s.basins.size(); ++i) {
    const auto &b = s.basins[i];
    out.basinFrame[i][0] = packed(b.frameOrigin, b.regionRadiusM);
    out.basinFrame[i][1] = packed(b.along, b.sillBlendM);
    out.basinFrame[i][2] = packed(b.across, b.seawardSign);
    out.basinFault[i][0] = {b.fault[0], b.fault[1], b.fault[2], b.fault[3]};
    out.basinFault[i][1] = {b.fault[4], b.fault[5], 0, 0};
    float highCoarse = basinMaxOver(i, coarse, field.highMarkSpan());
    float highRing = basinMaxOver(i, ring, 19200.);
    out.basinLevel[i] = {float(frame.basins[i].level),
                         float(frame.basins[i].rate), highCoarse, highRing};
    globalCoarseMax = std::max(globalCoarseMax, highCoarse);
    globalRingMax = std::max(globalRingMax, highRing);
    maxBasinRate = std::max(maxBasinRate, std::abs(frame.basins[i].rate));
    for (const auto &f : ring.samples)
      maxBasinRate = std::max(maxBasinRate, std::abs(f.basins[i].rate));
    maxBasinRate = std::max(maxBasinRate, std::abs(ring.tail.basins[i].rate));
  }
  out.tideLimits = {
      float(s.maxAbsLevelM),
      float(std::min(s.maxAbsLevelM, double(globalCoarseMax) + .02)),
      float(std::min(s.maxAbsLevelM, double(globalRingMax) + .02)),
      float(maxBasinRate)};
  for (int j = 0; j < TideField::historyCount; ++j) {
    const auto &f = ring.samples[j];
    HistoryTensor h(f.sites[0]);
    out.tideHistory[j][0] = h.q0;
    out.tideHistory[j][1] = h.q1;
    out.tideHistory[j][2] = {h.q2.x, h.q2.y, float(f.basins[0].level),
                             float(f.basins[1].level)};
  }
  for (size_t i = 0; i < s.moons.size(); ++i) {
    auto m = field.moon(int(i), time);
    const auto &spec = s.moons[i];
    out.moonPos[i] = packed(m.position * .001, spec.radiusM * .001);
    float bits;
    std::memcpy(&bits, &spec.surfaceSeed, sizeof(bits));
    out.moonLook[i] = {
        float(spec.albedo), float(spec.roughness), bits,
        float(.30 * (2. / 3) * std::pow(radius / m.distanceM, 2))};
    out.moonEast[i] = packed(m.east, 0);
    out.moonNorth[i] = packed(m.north, 0);
  }
  out.transport[0] = packed(field.currentTensor());
  out.transport[1].x = float(field.currentTensor().yz);
  return out;
}

inline const std::string tideBlockGLSL = shared::glsl + R"GLSL(
struct TideSite { vec4 centre,q0,q1,q2; };
layout(std140,binding=4) uniform TideBlock {
  vec4 tideInfo;
  TideSite tideSites[8];
  vec4 basinFrame[2][3],basinFault[2][2],basinLevel[2];
  vec4 tideHistory[128][3],historyHead;
  vec4 moonPos[4],moonLook[4],moonEast[4],moonNorth[4];
  vec4 siteAccel[8][2],tideTransport[2],tideLimits,longHistory;
};
struct TideHistoryTensor { vec4 q0,q1,q2,q3; };
struct TideHistoryKnot { TideHistoryTensor site[8]; vec4 basin; };
layout(std430,binding=12) readonly buffer TideCoastalHistory { TideHistoryKnot tideKnots[]; };
float tideBasinWeight(vec3 n,int k) {
  vec3 p=(n-basinFrame[k][0].xyz)*WORLD_RADIUS_M;
  float distanceM=length(p),radiusM=basinFrame[k][0].w;
  if(distanceM>=radiusM)return 0.;
  float x=dot(p,basinFrame[k][1].xyz),z=dot(p,basinFrame[k][2].xyz);
  vec4 f=basinFault[k][0];vec2 g=basinFault[k][1].xy;
  float fault=f.x*sin(f.y*x+f.z)+f.w*sin(g.x*x)+g.y*x;
  return smoothstep(0.,1000.,radiusM-distanceM)*
    smoothstep(0.,1.,.5-basinFrame[k][2].w*(z-fault)/basinFrame[k][1].w);
}
// Site weights live in two vectors, not a float[8]: an array indexed at run
// time goes to scratch memory, and on NVIDIA its mere presence in the terrain
// program cost about 3 ms a frame at 1080p even where no pixel ran it.
struct TideWeightsGL {vec4 s0,s1;vec2 basin;};
float tideW(TideWeightsGL w,int i){
  vec4 v=i<4?w.s0:w.s1;int j=i&3;
  return j==0?v.x:j==1?v.y:j==2?v.z:v.w;
}
// Bit i is set when site i has weight, the sites tideStageCompact() visits.
uint tideActive(TideWeightsGL w){
  uint m=0u;
  for(int i=0;i<int(tideInfo.x);++i)if(tideW(w,i)>0.)m|=1u<<uint(i);
  return m;
}
TideWeightsGL tideWeights(vec3 n) {
  TideWeightsGL w;
  w.s0=vec4(0);w.s1=vec4(0);
  float total=0.;
  for(int i=1;i<int(tideInfo.x);++i){
    float r=siteAccel[i][1].y>0.?surveyWeight(n,tideSites[i].centre.w):siteWeight(n,tideSites[i].centre);
    w.s0=mix(w.s0,vec4(r),equal(ivec4(0,1,2,3),ivec4(i)));
    w.s1=mix(w.s1,vec4(r),equal(ivec4(4,5,6,7),ivec4(i)));
    total+=r;
  }
  w.s0.x=max(0.,1.-total);
  w.s0.yzw/=max(1.,total);w.s1/=max(1.,total);
  w.basin=vec2(0);
  for(int k=0;k<int(tideInfo.y);++k)w.basin[k]=tideBasinWeight(n,k);
  return w;
}
vec2 tideOvertide(vec2 stage,float accel,float omega,float beta) {
  if(beta==0.)return stage;
  float l=stage.x,r=stage.y,v=r/omega,a2=l*l+v*v;
  if(a2<=1e-16)return stage;
  float a=sqrt(a2),dv=accel/omega;
  return stage+vec2(floodAsymmetry(l,r,omega,beta),2.*beta*((r*v+l*dv)/a-l*v*(l*r+v*dv)/(a2*a)));
}
vec2 tideCap(vec2 value){
  return abs(value.x)>=tideLimits.x?vec2(clamp(value.x,-tideLimits.x,tideLimits.x),0):value;
}
int tidePureBasin(vec2 basinW) {
  int nb=int(tideInfo.y), pure=-1;
  for(int k=0;k<nb;++k){
    if(basinW[k]>=1.) pure=k;
    else if(basinW[k]>0.) pure=-1;
  }
  return pure;
}
vec2 tideStageCompact(vec3 n,TideWeightsGL w,uint siteMask,vec2 basinW,int knot){
  vec2 sum=vec2(0);
  for(uint m=siteMask;m!=0u;m&=m-1u){
    int i=findLSB(m);
    TideSite site=tideSites[i];
    vec4 q=site.q0,r=vec4(site.q1.yzw,site.q2.x),a=siteAccel[i][0];
    float yz=site.q1.x,ryz=site.q2.y,ayz=siteAccel[i][1].x;
    if(knot>=0){
      if(i==0 && knot<128){
        q=tideHistory[knot][0];vec4 mid=tideHistory[knot][1];
        vec4 rest=tideHistory[knot][2];yz=mid.x;r=vec4(mid.yzw,rest.x);ryz=rest.y;
      }else{
        TideHistoryTensor h=tideKnots[knot].site[i];
        q=h.q0;yz=h.q1.x;r=vec4(h.q1.yzw,h.q2.x);ryz=h.q2.y;
        a=vec4(h.q2.zw,h.q3.xy);ayz=h.q3.z;
      }
    }
    vec2 s=vec2(tensorLevel(n,q,yz),tensorLevel(n,r,ryz));
    sum+=tideW(w,i)*tideOvertide(s,tensorLevel(n,a,ayz),site.q2.w,site.q2.z);
  }
  sum=tideCap(sum);
  for(int k=0;k<int(tideInfo.y);++k)if(basinW[k]>0.){
    vec2 stage=basinLevel[k].xy;
    if(knot>=0){vec4 b=tideKnots[knot].basin;stage=vec2(b[k],b[k+2]);}
    sum=mix(sum,stage,basinW[k]);
  }
  return tideCap(sum);
}
vec2 tideStageAt(vec3 n,TideWeightsGL w,int knot){
  int pure=tidePureBasin(w.basin);
  if(pure>=0){
    vec2 stage=basinLevel[pure].xy;
    if(knot>=0){vec4 b=tideKnots[knot].basin;stage=vec2(b[pure],b[pure+2]);}
    return tideCap(stage);
  }
  return tideStageCompact(n,w,tideActive(w),w.basin,knot);
}
float tideLevel(vec3 n){
  if(tideInfo.x==0.)return 0.;
  TideWeightsGL w=tideWeights(n);
  int pure=tidePureBasin(w.basin);
  if(pure>=0) return clamp(basinLevel[pure].x,-tideLimits.x,tideLimits.x);
  float sum=0.;
  for(int i=0;i<int(tideInfo.x);++i){
    if(tideW(w,i)==0.)continue;
    TideSite s=tideSites[i];float l=tensorLevel(n,s.q0,s.q1.x);
    if(s.q2.z!=0.)l+=floodAsymmetry(l,tensorLevel(n,vec4(s.q1.yzw,s.q2.x),s.q2.y),s.q2.w,s.q2.z);
    sum+=tideW(w,i)*l;
  }
  sum=clamp(sum,-tideLimits.x,tideLimits.x);
  for(int k=0;k<int(tideInfo.y);++k)sum=mix(sum,basinLevel[k].x,w.basin[k]);
  return sum;
}
float tideLocalHighBound(vec3 n){
  if(tideInfo.x==0.)return 0.;
  TideWeightsGL w=tideWeights(n);
  int pure=tidePureBasin(w.basin);
  if(pure>=0) return clamp(basinLevel[pure].z,-tideLimits.x,tideLimits.x);
  float sum=0.;
  for(int i=0;i<int(tideInfo.x);++i)if(tideW(w,i)>0.) sum+=tideW(w,i)*siteAccel[i][1].z;
  sum=min(sum,tideLimits.x);
  for(int k=0;k<int(tideInfo.y);++k)if(w.basin[k]>0.) sum=mix(sum,basinLevel[k].z,w.basin[k]);
  return sum;
}
float tideRate(vec3 n){return tideInfo.x==0.?0.:tideStageAt(n,tideWeights(n),-1).y;}
vec3 tideCurrent(vec3 n,float depthM){
  vec3 v=vec3(-n.y,n.x,0.)*tensorLevel(n,tideTransport[0],tideTransport[1].x)/max(20.,depthM);
  return v*min(1.,2.5/max(1e-20,length(v)));
}
vec3 tideCurrent(vec3 n){return tideCurrent(n,20.);}
float tidePolynomial(vec4 p,float f){return ((p.x*f+p.y)*f+p.z)*f+p.w;}
// `open` leaves the basins out: the answer is then the smooth open-coast
// stage, which is also the exact answer wherever no basin has any weight.
float tideHistoryQuery(vec3 n,float bed,bool high,bool open){
  TideWeightsGL w=tideWeights(n);
  if(open)w.basin=vec2(0);
  int pure=tidePureBasin(w.basin);
  if(pure>=0){
    if(high) return clamp(basinLevel[pure].z,-tideLimits.x,tideLimits.x);
    if(bed>basinLevel[pure].w+1e-4) return 19200.;
    vec2 prev=tideCap(basinLevel[pure].xy);
    if(prev.x>=bed) return 0.;
    float limit=19200.,prevAge=0.,offset=historyHead.x,spacing=tideInfo.w;
    int head=int(historyHead.y), prevKnot=-1;
    bool prevHasRate=true;
    for(int j=0;j<=128;++j){
      float age=offset+float(j)*spacing,dt=age-prevAge;
      if(dt<=0.)continue;
      int knot=(j==128?128:((head-j+128)%128));
      float end=min(1.,(limit-prevAge)/dt);
      if(j<128 && end>=1.){
        float rawX=tideHistory[knot][2][2+pure];
        float ox=clamp(rawX,-tideLimits.x,tideLimits.x);
        if(max(prev.x,ox)+.5*dt*tideLimits.w<bed){
          if(age>=limit)break;
          prev.x=ox; prevHasRate=false; prevKnot=knot; prevAge=age; continue;
        }
      }
      if(!prevHasRate){
        vec4 pb=tideKnots[prevKnot].basin;
        prev=tideCap(vec2(pb[pure],pb[pure+2]));
        prevHasRate=true;
      }
      vec4 b=tideKnots[knot].basin;
      vec2 older=tideCap(vec2(b[pure],b[pure+2]));
      if(end>=1. && max(prev.x,older.x)+.25*dt*(abs(prev.y)+abs(older.y))<bed){
        if(age>=limit)break;
        prev=older; prevKnot=knot; prevAge=age; continue;
      }
      float span=older.x-prev.x,c=-dt*prev.y,e=-dt*older.y;
      vec4 p=vec4(-2.*span+c+e,3.*span-2.*c-e,c,prev.x);
      vec2 turns=vec2(-1);
      if(abs(p.x)<1e-12){if(p.y!=0.)turns.x=-.5*p.z/p.y;}
      else{
        float disc=p.y*p.y-3.*p.x*p.z;
        if(disc>0.){vec2 roots=(-p.y+vec2(-1,1)*sqrt(disc))/(3.*p.x);
                    turns=vec2(min(roots.x,roots.y),max(roots.x,roots.y));}
      }
      float lo=0.;
      for(int i=0;i<3;++i){
        float hi=i==2?end:turns[min(i,1)];
        if(hi<=lo || hi>end)continue;
        float level=tidePolynomial(p,hi);
        if(level>=bed){
          for(int k=0;k<14;++k){
            float mid=.5*(lo+hi);
            if(tidePolynomial(p,mid)>=bed)hi=mid;else lo=mid;
          }
          return prevAge+dt*hi;
        }
        lo=hi;
      }
      if(age>=limit)break;
      prev=older; prevKnot=knot; prevAge=age;
    }
    return limit;
  }
  uint siteMask=tideActive(w);
  float bound=0.;
  for(int i=0;i<int(tideInfo.x);++i)if(tideW(w,i)>0.)
    bound+=tideW(w,i)*(high?siteAccel[i][1].z:siteAccel[i][1].w);
  bound=min(bound,tideLimits.x);
  for(int k=0;k<int(tideInfo.y);++k)if(w.basin[k]>0.)
    bound=mix(bound,high?basinLevel[k].z:basinLevel[k].w,w.basin[k]);
  if(!high && bed>bound+1e-4) return 19200.;
  vec2 prev=tideStageCompact(n,w,siteMask,w.basin,-1);
  float limit=high?longHistory.w:19200.,top=prev.x,prevAge=0.;
  if(!high && prev.x>=bed)return 0.;
  float offset=high?longHistory.x:historyHead.x,spacing=high?longHistory.z:tideInfo.w;
  int head=int(high?longHistory.y:historyHead.y),base=high?129:0;
  for(int j=0;j<=128;++j){
    float age=offset+float(j)*spacing,dt=age-prevAge;
    if(dt<=0.)continue;
    int knot=base+(j==128?128:((head-j+128)%128));
    vec2 older=tideStageCompact(n,w,siteMask,w.basin,knot);
    float end=min(1.,(limit-prevAge)/dt);
    float segBound=max(prev.x,older.x)+.25*dt*(abs(prev.y)+abs(older.y));
    if(end>=1. && (high ? segBound<=top : segBound<bed)){
      if(age>=limit)break;
      prev=older;prevAge=age;continue;
    }
    float span=older.x-prev.x,c=-dt*prev.y,e=-dt*older.y;
    vec4 p=vec4(-2.*span+c+e,3.*span-2.*c-e,c,prev.x);
    vec2 turns=vec2(-1);
    if(abs(p.x)<1e-12){if(p.y!=0.)turns.x=-.5*p.z/p.y;}
    else{
      float disc=p.y*p.y-3.*p.x*p.z;
      if(disc>0.){vec2 roots=(-p.y+vec2(-1,1)*sqrt(disc))/(3.*p.x);
                  turns=vec2(min(roots.x,roots.y),max(roots.x,roots.y));}
    }
    float lo=0.;
    for(int i=0;i<3;++i){
      float hi=i==2?end:turns[min(i,1)];
      if(hi<=lo || hi>end)continue;
      float level=tidePolynomial(p,hi);top=max(top,level);
      if(!high && level>=bed){
        for(int k=0;k<14;++k){
          float mid=.5*(lo+hi);
          if(tidePolynomial(p,mid)>=bed)hi=mid;else lo=mid;
        }
        return prevAge+dt*hi;
      }
      lo=hi;
    }
    if(age>=limit)break;
    prev=older;prevAge=age;
  }
  return high?clamp(top,-tideLimits.x,tideLimits.x):limit;
}
float tideDryAge(vec3 n,float bed,float runup){
  bed-=max(0.,runup);
  if(tideInfo.x==0.)return bed<=0.?0.:19200.;
  if(bed>tideLimits.z)return 19200.;
  return tideHistoryQuery(n,bed,false,false);
}
float tideDryAge(vec3 n,float bed){return tideDryAge(n,bed,0.);}
float tideHighMark(vec3 n){return tideInfo.x==0.?0.:tideHistoryQuery(n,0.,true,false);}
)GLSL";

// The high-water mark walks the whole long history, far too much for every
// shore pixel. It depends on direction alone and, away from the basins, it
// varies over kilometres. A compute pass therefore evaluates it on three
// nested lattices laid on the plane tangent to the globe under the eye, and
// the terrain interpolates. Each two-by-two block of cells also records
// whether the interpolation reproduces its own midpoints. Where it does not,
// and beyond the lattices, the terrain still runs the full query.
inline constexpr GLuint tideHighGridBinding = 21;
inline constexpr int tideHighGridLevels = 3, tideHighGridCells = 32;
inline constexpr int tideHighGridNodes = tideHighGridCells + 1;
inline constexpr int tideHighGridBlocks = tideHighGridCells / 2;
// The fill splits each node's walk over the 129 history knots into this many
// spans, so that no one GPU thread has to walk them all in sequence.
inline constexpr int tideHighGridSpans = 16;
// Node spacing of each level in metres on the datum.
inline constexpr std::array<float, tideHighGridLevels> tideHighGridSpacing{
    32.f, 512.f, 8192.f};
inline std::string tideHighGridBlockGLSL(const char *access) {
  return "\n#define TIDE_GRID_LEVELS " + std::to_string(tideHighGridLevels) +
         "\n#define TIDE_GRID_CELLS " + std::to_string(tideHighGridCells) +
         "\n#define TIDE_GRID_NODES " + std::to_string(tideHighGridNodes) +
         "\n#define TIDE_GRID_BLOCKS " + std::to_string(tideHighGridBlocks) +
         "\n#define TIDE_GRID_SPANS " + std::to_string(tideHighGridSpans) +
         "\nlayout(std430,binding=" + std::to_string(tideHighGridBinding) + ") " +
         access + R"GLSL( buffer TideHighGrid {
  // East and north span the tangent plane and up is the eye's direction.
  // east.w marks a filled grid, up.w is the eye's distance from the centre,
  // and scale holds the nodes per unit of tangent for each level.
  vec4 tideGridEast,tideGridNorth,tideGridUp,tideGridScale;
  float tideGridMark[TIDE_GRID_LEVELS*TIDE_GRID_NODES*TIDE_GRID_NODES];
  float tideGridSmooth[TIDE_GRID_LEVELS*TIDE_GRID_BLOCKS*TIDE_GRID_BLOCKS];
};
)GLSL";
}
// tideHighMark() for a ground point `rel` from the eye in direction n.
inline const std::string tideHighGridGLSL =
    tideHighGridBlockGLSL("readonly") + R"GLSL(
float tideHighMarkNear(vec3 n,vec3 rel){
  if(tideInfo.x==0.)return 0.;
  // A basin holds its own stage behind a sharp fault line.
  bool exact=false;
  for(int k=0;k<int(tideInfo.y);++k)if(tideBasinWeight(n,k)>0.)exact=true;
  float along=tideGridUp.w+dot(rel,tideGridUp.xyz),mark=0.;
  if(tideGridEast.w<=0. || along<=0.)exact=true;
  if(!exact){
    exact=true;
    vec2 t=vec2(dot(rel,tideGridEast.xyz),dot(rel,tideGridNorth.xyz))/along;
    for(int l=0;l<TIDE_GRID_LEVELS;++l){
      vec2 c=t*tideGridScale[l]+float(TIDE_GRID_CELLS/2);
      if(min(c.x,c.y)<0. || max(c.x,c.y)>=float(TIDE_GRID_CELLS))continue;
      ivec2 cell=ivec2(c);
      if(tideGridSmooth[(l*TIDE_GRID_BLOCKS+(cell.y>>1))*TIDE_GRID_BLOCKS+(cell.x>>1)]>=.5){
        vec2 f=c-vec2(cell);
        int at=(l*TIDE_GRID_NODES+cell.y)*TIDE_GRID_NODES+cell.x;
        mark=mix(mix(tideGridMark[at],tideGridMark[at+1],f.x),
                 mix(tideGridMark[at+TIDE_GRID_NODES],tideGridMark[at+TIDE_GRID_NODES+1],f.x),f.y);
        exact=false;
      }
      break;
    }
  }
  // The one call site keeps the history scan from being inlined twice.
  if(exact)mark=tideHistoryQuery(n,0.,true,false);
  return mark;
}
)GLSL";
inline const std::string tideHighGridComputeSource =
    "#version 460 core\nlayout(local_size_x=64) in;\n" + tideBlockGLSL +
    tideHighGridBlockGLSL("") + R"GLSL(
// One highest level for each span of each node, then the reference marks.
layout(std430,binding=22) buffer TideHighSpans { float tideGridSpan[]; };
uniform int stage;
// Metres by which the interpolated mark may miss a midpoint of its block.
const float tolerance=.0005;
// The open-coast high-water walk of tideHistoryQuery(), over the history
// knots first..last alone. The highest result of all the spans of a node is
// that query's answer before its final clamp: a span starts from the knot
// that the whole walk would carry into it, and a segment the whole walk skips
// cannot exceed the level that lets it skip.
float tideHighSpan(vec3 n,int first,int last){
  TideWeightsGL w=tideWeights(n);
  w.basin=vec2(0);
  uint siteMask=tideActive(w);
  float limit=longHistory.w,offset=longHistory.x,spacing=longHistory.z,prevAge=0.;
  int head=int(longHistory.y),prevKnot=-1;
  if(first>0){
    float age=offset+float(first-1)*spacing;
    // The whole walk stops at the first knot past the limit.
    if(age>=limit)return -1e30;
    if(age>0.){prevAge=age;prevKnot=129+(head-(first-1)+128)%128;}
  }
  vec2 prev=tideStageCompact(n,w,siteMask,w.basin,prevKnot);
  float top=prev.x;
  for(int j=first;j<=last;++j){
    float age=offset+float(j)*spacing,dt=age-prevAge;
    if(dt<=0.)continue;
    int knot=129+(j==128?128:((head-j+128)%128));
    vec2 older=tideStageCompact(n,w,siteMask,w.basin,knot);
    float end=min(1.,(limit-prevAge)/dt);
    float segBound=max(prev.x,older.x)+.25*dt*(abs(prev.y)+abs(older.y));
    if(end>=1. && segBound<=top){
      if(age>=limit)break;
      prev=older;prevAge=age;continue;
    }
    float span=older.x-prev.x,c=-dt*prev.y,e=-dt*older.y;
    vec4 p=vec4(-2.*span+c+e,3.*span-2.*c-e,c,prev.x);
    vec2 turns=vec2(-1);
    if(abs(p.x)<1e-12){if(p.y!=0.)turns.x=-.5*p.z/p.y;}
    else{
      float disc=p.y*p.y-3.*p.x*p.z;
      if(disc>0.){vec2 roots=(-p.y+vec2(-1,1)*sqrt(disc))/(3.*p.x);
                  turns=vec2(min(roots.x,roots.y),max(roots.x,roots.y));}
    }
    float lo=0.;
    for(int i=0;i<3;++i){
      float hi=i==2?end:turns[min(i,1)];
      if(hi<=lo || hi>end)continue;
      top=max(top,tidePolynomial(p,hi));
      lo=hi;
    }
    if(age>=limit)break;
    prev=older;prevAge=age;
  }
  return top;
}
vec3 tideGridNormal(int id){
  const int perLevel=TIDE_GRID_NODES*TIDE_GRID_NODES;
  int l=id/perLevel,r=id-l*perLevel;
  vec2 t=(vec2(r%TIDE_GRID_NODES,r/TIDE_GRID_NODES)-float(TIDE_GRID_CELLS/2))/tideGridScale[l];
  return normalize(tideGridUp.xyz+t.x*tideGridEast.xyz+t.y*tideGridNorth.xyz);
}
void main(){
  int id=int(gl_GlobalInvocationID.x);
  const int nodes=TIDE_GRID_LEVELS*TIDE_GRID_NODES*TIDE_GRID_NODES;
  if(stage==0){
    // One span of one node.
    if(id>=nodes*TIDE_GRID_SPANS)return;
    int node=id/TIDE_GRID_SPANS,part=id-node*TIDE_GRID_SPANS,knots=128/TIDE_GRID_SPANS;
    tideGridSpan[id]=tideInfo.x==0.?0.:tideHighSpan(tideGridNormal(node),part*knots,
        part==TIDE_GRID_SPANS-1?128:(part+1)*knots-1);
    return;
  }
  if(stage==1){
    // The highest span of each node.
    if(id>=nodes)return;
    float top=tideGridSpan[id*TIDE_GRID_SPANS];
    for(int i=1;i<TIDE_GRID_SPANS;++i)top=max(top,tideGridSpan[id*TIDE_GRID_SPANS+i]);
    tideGridMark[id]=tideInfo.x==0.?0.:clamp(top,-tideLimits.x,tideLimits.x);
    return;
  }
  if(stage==3){
    // The whole walk in one thread. Only the tests ask for it.
    if(id>=nodes)return;
    tideGridSpan[nodes*TIDE_GRID_SPANS+id]=
        tideInfo.x==0.?0.:tideHistoryQuery(tideGridNormal(id),0.,true,true);
    return;
  }
  const int perLevel=TIDE_GRID_BLOCKS*TIDE_GRID_BLOCKS;
  if(id>=TIDE_GRID_LEVELS*perLevel)return;
  int l=id/perLevel,r=id-l*perLevel;
  int at=(l*TIDE_GRID_NODES+2*(r/TIDE_GRID_BLOCKS))*TIDE_GRID_NODES+2*(r%TIDE_GRID_BLOCKS);
  float m[9];
  for(int j=0;j<3;++j)for(int i=0;i<3;++i)m[3*j+i]=tideGridMark[at+j*TIDE_GRID_NODES+i];
  float miss=max(max(abs(m[1]-.5*(m[0]+m[2])),abs(m[7]-.5*(m[6]+m[8]))),
                 max(abs(m[3]-.5*(m[0]+m[6])),abs(m[5]-.5*(m[2]+m[8]))));
  miss=max(miss,abs(m[4]-.25*(m[0]+m[2]+m[6]+m[8])));
  tideGridSmooth[id]=miss<=tolerance?1.:0.;
}
)GLSL";

class TideGpu {
  GLuint block = 0, historyBuffer = 0;
  uint64_t source = 0;
  std::array<double, 2> newest{};
  std::array<int, 2> heads{};

public:
  TideGpu() = default;
  TideGpu(const TideGpu &) = delete;
  TideGpu &operator=(const TideGpu &) = delete;
  ~TideGpu() {
    if (block)
      glDeleteBuffers(1, &block);
    if (historyBuffer)
      glDeleteBuffers(1, &historyBuffer);
  }
  void update(const TideField &f, double t) {
    auto data = packTideBlock(f, t);
    if (!block) {
      glCreateBuffers(1, &block);
      glNamedBufferData(block, sizeof(data), nullptr, GL_DYNAMIC_DRAW);
      glCreateBuffers(1, &historyBuffer);
      glNamedBufferData(historyBuffer, 2 * 129 * sizeof(HistoryKnot), nullptr,
                        GL_DYNAMIC_DRAW);
    }
    glNamedBufferSubData(block, 0, sizeof(data), &data);
    for (int r = 0; r < 2; ++r) {
      const auto &ring = f.history(r);
      if (source == f.identity() && newest[r] == ring.newest &&
          heads[r] == ring.head)
        continue;
      // Live play appends one record. Cuts can change every slot.
      bool single = source == f.identity() &&
                    ring.newest == newest[r] + ring.spacing &&
                    ring.head == (heads[r] + 1) % TideField::historyCount;
      auto write = [&](int index, const TideFrame &frame) {
        auto knot = packKnot(frame);
        glNamedBufferSubData(historyBuffer, (r * 129 + index) * sizeof(knot),
                             sizeof(knot), &knot);
      };
      if (single) {
        write(ring.head, ring.samples[ring.head]);
        write(128, ring.tail);
      } else {
        std::vector<HistoryKnot> packedRing;
        packedRing.reserve(129);
        for (auto &sample : ring.samples)
          packedRing.push_back(packKnot(sample));
        packedRing.push_back(packKnot(ring.tail));
        glNamedBufferSubData(historyBuffer, r * 129 * sizeof(HistoryKnot),
                             129 * sizeof(HistoryKnot), packedRing.data());
      }
      newest[r] = ring.newest;
      heads[r] = ring.head;
    }
    source = f.identity();
    glBindBufferBase(GL_UNIFORM_BUFFER, 4, block);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 12, historyBuffer);
  }
};
} // namespace planet::tides
