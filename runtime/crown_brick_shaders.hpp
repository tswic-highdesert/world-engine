#pragma once
#include <string>
namespace planet::crown {
inline const std::string seedGLSL = R"GLSL(
uint scramble(uint x) {
  x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16);
}
uint cellSeed(ivec2 p,int cohort) {
  return scramble(uint(p.x)*0x9e3779b9u ^ uint(p.y)*0x85ebca6bu ^ uint(face+6*cohort+1)*0xc2b2ae35u ^ worldDetailSeed);
}
uint seedAt(ivec2 p) { return cellSeed(p,ring); }
float pick(uint seed, uint stream) { return float(scramble(seed+stream)>>8)*(1./16777216.); }
)GLSL";
// Directory offsets are relative to the species base. Inactive bricks cost
// one zero directory word. No texture units are consumed by the decoder.
inline const std::string sampleGLSL = R"GLSL(
layout(std430,binding=11) readonly buffer SpeciesBricks {uint crownWords[];};
uniform ivec3 crownBase;
uniform vec3 crownExtent[3]; // half width, bottom and top in specimen units
uniform bool useCrownBricks,debugCrowns;
struct CrownVoxel {vec3 dye,n; float opacity,leaf,anisotropy;};
CrownVoxel crownAt(int species,vec3 p){
  CrownVoxel v=CrownVoxel(vec3(0),vec3(0,1,0),0.,0.,0.);
  vec3 e=crownExtent[species];
  vec3 coord=vec3(.5+.5*p.x/e.x,(p.y-e.y)/(e.z-e.y),.5+.5*p.z/e.x);
  if(any(lessThan(coord,vec3(0)))||any(greaterThanEqual(coord,vec3(1)))) return v;
  ivec3 cell=ivec3(coord*32.), brick=cell>>2, sub=cell&3;
  int id=sub.x+4*sub.y+16*sub.z;
  int base=crownBase[species];
  uint off=crownWords[base+brick.x+8*brick.y+64*brick.z];
  if(off==0u) return v;
  off+=uint(base);
  if((crownWords[off+uint(id>>5)]&(1u<<uint(id&31)))==0u) return v;
  uint packedColor=crownWords[off+2u+uint(id)];
  uint medium=crownWords[off+66u+uint(id>>1)]>>uint(16*(id&1));
  v.dye=vec3(packedColor&31u,(packedColor>>5)&63u,(packedColor>>11)&31u)/vec3(31,63,31);
  vec2 oct=vec2((packedColor>>16)&255u,packedColor>>24)/127.5-1.;
  v.n=vec3(oct,1.-abs(oct.x)-abs(oct.y));
  if(v.n.z<0.) v.n.xy=(1.-abs(v.n.yx))*mix(vec2(-1),vec2(1),greaterThanEqual(v.n.xy,vec2(0)));
  v.n=normalize(v.n);
  v.opacity=float(medium&255u)/255.;
  v.leaf=float((medium>>8)&15u)/15.;
  v.anisotropy=float((medium>>12)&15u)/15.;
  return v;
}
)GLSL";
} // namespace planet::crown
