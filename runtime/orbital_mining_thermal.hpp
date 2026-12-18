#pragma once
#include "orbital_mining_sim.hpp"

namespace planet {
inline const std::string orbitalThermalGLSL = R"GLSL(
#define ORBITAL_THERMAL
struct Scar { vec4 a,b,stats; };
layout(std430,binding=10) readonly buffer ThermalScars { Scar scars[]; };
uniform int thermalCount;
float scarHash(vec3 p){
  p=fract(p*vec3(.1031,.11369,.13787));p+=dot(p,p.yxz+19.19);return fract((p.x+p.y)*p.z);
}
vec3 scarHash3(vec3 p){
  p=fract(p*vec3(.1031,.1030,.0973));p+=dot(p,p.yxz+33.33);return fract((p.xxy+p.yxx)*p.zyx);
}
float scarValue(vec3 p){
  vec3 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);vec2 o=vec2(0,1);
  return mix(mix(mix(scarHash(i),scarHash(i+o.yxx),f.x),mix(scarHash(i+o.xyx),scarHash(i+o.yyx),f.x),f.y),
             mix(mix(scarHash(i+o.xxy),scarHash(i+o.yxy),f.x),mix(scarHash(i+o.xyy),scarHash(i+o.yyy),f.x),f.y),f.z);
}
// Four rotated octaves, so no axis-aligned lattice survives into the rock.
float scarFbm(vec3 p){
  const mat3 turn=mat3(.00,.80,.60,-.80,.36,-.48,-.60,-.48,.64);
  float sum=0.,a=.5;
  for(int i=0;i<4;++i){sum+=a*scarValue(p);p=turn*p*2.03+1.7;a*=.5;}
  return sum/.9375;
}
// Distance to the nearest boundary between jittered 3D cells, and a hash of
// the cell that holds the point. Solid rock breaks along these boundaries.
vec2 scarCells(vec3 p){
  vec3 id=floor(p),f=fract(p);float first=9.,second=9.,cell=0.;
  for(int k=-1;k<=1;++k)for(int j=-1;j<=1;++j)for(int i=-1;i<=1;++i){
    vec3 o=vec3(i,j,k),h=scarHash3(id+o),d=o+.08+.84*h-f;float r=dot(d,d);
    if(r<first){second=first;first=r;cell=h.z;}else second=min(second,r);
  }
  return vec2(sqrt(second)-sqrt(first),cell);
}
vec3 moltenSpectrum(float k){
  // Relative linear Planck radiance sampled at red, green and blue wavelengths.
  vec3 nm=vec3(680.,550.,455.);
  vec3 intensity=pow(vec3(680.)/nm,vec3(5.))*exp((1./680.-1./nm)*14388000./k);
  return intensity;
}
// Volcanic glass and slag where a strike melted the ground. `seam` marks
// structural crevices and `basin` the hot crater floor. Both carry weight only
// inside the cut: across the rounded lip the procedural ground and the voxel
// collar both receive the same char, so their dithered handover disappears.
// Radial falloff of the scorch, torn by two octaves of warped noise so the
// burn reaches out in tongues and leaves islands of unburnt ground.
float scarApron(vec3 q,float halo){
  float tongue=scarFbm(q*.031+vec3(5.,1.,3.)),tear=scarFbm(q*.12+9.*tongue);
  return halo*(.55+.9*tongue)+.30*(tear-.5);
}
// Share of the ground near a strike hidden under soot or slag. Screen-space
// strike lighting uses it to stand in for the darkened albedo.
float scarChar(vec3 rel){
  float halo=0.,scorch=0.;
  for(int i=0;i<thermalCount;++i){
    Scar s=scars[i];vec3 q=rel-s.a.xyz,v=s.b.xyz-s.a.xyz;
    float d=length(q-v*clamp(dot(q,v)/max(dot(v,v),1e-6),0.,1.));
    scorch=max(scorch,1.-smoothstep(.84*s.a.w,s.stats.x,d));
    halo=max(halo,1.-smoothstep(.9*s.a.w,2.3*s.a.w,d));
  }
  if(halo<.001)return 0.;
  float apron=scarApron(rel-scars[0].a.xyz,halo);
  return max(smoothstep(.40,.80,apron),min(1.,scorch*1.12));
}
vec3 thermalRock(vec3 rel,float seam,float basin,inout vec3 albedo,inout float rough){
  float heat=0.,scorch=0.,halo=0.,outside=1e9;
  for(int i=0;i<thermalCount;++i){
    Scar s=scars[i];vec3 q=rel-s.a.xyz,v=s.b.xyz-s.a.xyz;
    float d=length(q-v*clamp(dot(q,v)/max(dot(v,v),1e-6),0.,1.));
    float skin=1.-smoothstep(.84*s.a.w,s.stats.x,d);
    scorch=max(scorch,skin);heat=max(heat,skin*s.b.w);
    halo=max(halo,1.-smoothstep(.9*s.a.w,2.3*s.a.w,d));
    outside=min(outside,d-s.a.w);
  }
  if(halo<.001)return vec3(0.);
  vec3 q=rel-scars[0].a.xyz;
  float fine=scarFbm(q*1.9);
  // Soot near the lip, a ragged apron of ash beyond it.
  float apron=scarApron(q,halo)+.08*(fine-.5);
  float soot=smoothstep(.40,.80,apron),ash=smoothstep(.06,.46,apron)*(1.-soot);
  albedo=mix(albedo,vec3(.15,.145,.138)*(.72+.56*fine),ash*.62);
  albedo=mix(albedo,vec3(.021,.019,.018)*(.62+.76*fine),soot);
  rough=mix(mix(rough,.93,ash*.6),.86,soot);
  if(scorch<.001)return vec3(0.);
  // One low-frequency warp bends plates, fissures and glass alike.
  vec3 w=q+9.*vec3(scarFbm(q*.041),scarFbm(q*.041+7.3),scarFbm(q*.041+13.1))-4.5;
  float lip=smoothstep(-.45,.30,outside);
  seam*=1.-lip;basin*=1.-lip;
  float zone=scarFbm(w*.058+3.1),hot=heat*(.35+.65*heat);
  // Plates shrink toward the hot floor, so the network changes scale across
  // the crater instead of repeating one cell size.
  float grain=mix(.20,.46,smoothstep(.3,.8,scarFbm(w*.031+23.)+.35*basin));
  vec2 plates=scarCells(w*grain),chips=scarCells(w*(2.9*grain)+17.);
  // Fracture width follows the domain-warped field. Whole chunks of solid
  // rock carry no fissure at all, and fissures pinch out along their length
  // instead of closing into cells. The hottest ground opens the widest gaps.
  float open=smoothstep(.44,.62,zone+.16*basin);
  float reach=smoothstep(.34,.58,scarFbm(w*.47+31.)+.25*basin);
  float gap=(.012+.10*hot)*open*reach*(.35+1.3*scarFbm(w*.37+11.));
  float crack=1.-smoothstep(.35*gap,gap+1e-4,plates.x);
  float twig=(.004+.04*hot)*open*smoothstep(.55,.80,zone)*smoothstep(.45,.7,scarValue(w*1.3));
  float branch=1.-smoothstep(.3*twig,twig+1e-4,chips.x);
  // Molten pools on the crater floor and in deep crevices. Crusted floes ride
  // on them, parted by bright seams.
  float pool=smoothstep(.42,.78,heat*(1.05*basin+.55*seam)+.30*(zone-.5));
  float floe=smoothstep(.05,.16,plates.x)*step(.28,plates.y)*(.55+.45*smoothstep(.2,.6,chips.x));
  float molten=pool*(1.-.88*floe);
  // Radiant rock either side of a live fissure.
  float aura=exp(-plates.x/max(.02,2.8*gap))*open*reach*.22;
  float vein=max(max(crack,.62*branch),max(molten,aura));
  // Cooled scoria: charred and vesicular, with oxidised patches and only
  // occasional veins of vitrified obsidian.
  float vesicle=scarFbm(w*3.7+2.);
  float glass=smoothstep(.62,.70,scarFbm(w*.27+29.))*(1.-.7*open)*(1.-pool);
  vec3 scoria=vec3(.034,.030,.027)*(.55+.9*vesicle)+vec3(.030,.011,.004)*smoothstep(.55,.8,scarFbm(w*.19+41.));
  vec3 rock=mix(scoria,vec3(.011,.011,.012),glass);
  float cover=min(1.,scorch*1.12);
  albedo=mix(albedo,rock,cover);
  rough=mix(rough,mix(mix(.52,.82,vesicle),.24,glass),cover);
  rough=mix(rough,.40,molten*cover);
  float melt=heat*(.06+.94*vein);
  float k=850.+2950.*melt;
  return moltenSpectrum(k)*min(32.,32.*pow(melt,2.6));
}
)GLSL";
class ThermalBuffer {
  GLuint buffer = 0;
  struct Stamp {
    std::array<float, 4> a, b, stats;
  };
  static_assert(sizeof(Stamp) == 48);

public:
  ~ThermalBuffer() { glDeleteBuffers(1, &buffer); }
  void bind(const std::vector<mining::ThermalScar> &scars, Axis eye) {
    if (scars.empty())
      return;
    if (!buffer)
      glCreateBuffers(1, &buffer);
    std::array<Stamp, 64> packed;
    for (size_t i = 0; i < scars.size(); ++i) {
      const auto &s = scars[i];
      V3 a = (s.a - eye).render(), b = (s.b - eye).render();
      packed[i] = {{a.x, a.y, a.z, s.radius},
                   {b.x, b.y, b.z, s.heat()},
                   {s.radius * 1.43f, s.age, s.peak, 0}};
    }
    glNamedBufferData(buffer, GLsizeiptr(scars.size() * sizeof(Stamp)),
                      packed.data(), GL_STREAM_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 10, buffer);
  }
};
} // namespace planet
