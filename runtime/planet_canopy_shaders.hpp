#pragma once
#include "planet_render_state.hpp"
#include <string>

namespace planet::canopy {
struct Bindings {
  GLuint atlas = 0, tileArena = 0, tileTable = 0;
  template <class GpuProgram> void bindTiles(GpuProgram &p) const {
    p.set("tileLive", int(atlas && tileArena));
    if (!atlas || !tileArena)
      return;
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 15, tileArena);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 16, tileTable);
    p.set("tileEast", axes[0].x, axes[0].y, axes[0].z, eye.x);
    p.set("tileNorth", axes[1].x, axes[1].y, axes[1].z, eye.y);
    glUniform2i(p.loc("tileMin"), origin[3][0], origin[3][1]);
  }
  std::array<V3, 3> axes{};
  V3 eye{};
  std::array<std::array<int, 2>, 4> origin{};
  template <class GpuProgram> void bind(GpuProgram &p) const {
    if (p.loc("forestLive") < 0)
      return;
    p.set("forestLive", int(atlas != 0));
    if (!atlas)
      return;
    glBindTextureUnit(34, atlas);
    const char *names[] = {"forestEast", "forestNorth", "forestUp"};
    const float position[] = {eye.x, eye.y, eye.z};
    for (int i = 0; i < 3; ++i)
      p.set(names[i], axes[i].x, axes[i].y, axes[i].z, position[i]);
    glUniform2iv(p.loc("forestMin[0]"), 4, origin[0].data());
  }
};

// Sun-backlit leaf rim. A thin blade held against the star scatters forward
// through its margin: a tight lobe about the sun, strongest where the blade
// turns edge-on to the eye. The weight scales the leaf's own transmitted
// colour, so it is zero in shade and away from the star.
constexpr float backlitRimGain = .9f;
inline const std::string backlitGLSL =
    "\n#define BACKLIT_RIM_GAIN " + std::to_string(backlitRimGain) + R"GLSL(
const vec3 backlitRimTint = vec3(1.16, 1.08, .40);
float backlitRim(vec3 view, vec3 normal, vec3 sun) {
  float forward = pow(max(dot(-view, sun), 0.), 4.);
  float edge = 1. - abs(dot(normal, view));
  return BACKLIT_RIM_GAIN * forward * (.30 + .70 * edge * edge);
}
)GLSL";

// One sampler for both RGBA16F coefficients and the column floor. Horizontal
// filtering wraps naturally across the torus. Clamp Z inside each atlas band.
inline const std::string sampleGLSL = R"GLSL(
layout(binding=34) uniform sampler3D forestAtlas;
uniform bool forestLive;
uniform vec4 forestEast,forestNorth,forestUp;
uniform ivec2 forestMin[4];
struct ForestLight { vec3 bounce; float sunT,skyT; };
ForestLight openForest(){ return ForestLight(vec3(0),1.,1.); }
vec3 forestProject(vec3 v){
  return vec3(dot(v,forestEast.xyz),dot(v,forestNorth.xyz),dot(v,forestUp.xyz));
}
vec4 forestTex(vec2 xy,float slice){
  return textureLod(forestAtlas,vec3(xy/128.,(slice+.5)/260.),0.);
}
ForestLight forestSampleFrom(vec3 rel,vec3 normal,int firstLevel){
  if(!forestLive) return openForest();
  vec3 p=forestProject(rel)+vec3(forestEast.w,forestNorth.w,forestUp.w);
  vec3 n=forestProject(normal);
  vec3 bounce=vec3(0);
  float sunLoss=0.,skyLoss=0.,remaining=1.;
  for(int l=firstLevel;l<4 && remaining>.0001;++l){
    vec2 xy=p.xy/float(2<<(2*l));
    vec2 edge=min(xy-vec2(forestMin[l]),vec2(forestMin[l]+128)-xy);
    vec2 distanceCells=abs(xy-vec2(forestEast.w,forestNorth.w)/float(2<<(2*l)));
    float share=(1.-smoothstep(43.,54.,max(distanceCells.x,distanceCells.y)))*
                smoothstep(1.,3.,min(edge.x,edge.y));
    if(share<=0.) continue;
    float base=float(l*65),agl=p.z-forestTex(xy,base+64.).x;
    float w=remaining*share*(1.-smoothstep(58.,64.,agl))*smoothstep(-8.,-1.,agl);
    remaining*=1.-share;
    if(w<=0.) continue;
    float z=base+clamp(.5*agl-.5,0.,31.);
    vec4 dc=forestTex(xy,z),l1=forestTex(xy,z+32.);
    float lum=dot(dc.rgb,vec3(.2126,.7152,.0722));
    bounce+=w*dc.rgb*max(0.,1.+dot(l1.xyz,n)/max(lum,1e-5));
    sunLoss+=w*(1.-dc.a);
    skyLoss+=w*(1.-l1.a);
  }
  return ForestLight(bounce,1.-sunLoss,1.-skyLoss);
}
ForestLight forestSample(vec3 rel,vec3 normal){
  return forestSampleFrom(rel,normal,0);
}
struct ForestBounceCache {
  vec3 dc0, l1_0, dc1, l1_1;
  int count;
};
ForestBounceCache forestBouncePrepare(vec3 rel){
  ForestBounceCache c=ForestBounceCache(vec3(0),vec3(0),vec3(0),vec3(0),0);
  if(!forestLive) return c;
  vec3 p=forestProject(rel)+vec3(forestEast.w,forestNorth.w,forestUp.w);
  float remaining=1.;
  for(int l=0;l<4 && remaining>.0001;++l){
    vec2 xy=p.xy/float(2<<(2*l));
    vec2 edge=min(xy-vec2(forestMin[l]),vec2(forestMin[l]+128)-xy);
    vec2 distanceCells=abs(xy-vec2(forestEast.w,forestNorth.w)/float(2<<(2*l)));
    float share=(1.-smoothstep(43.,54.,max(distanceCells.x,distanceCells.y)))*
                smoothstep(1.,3.,min(edge.x,edge.y));
    if(share<=0.) continue;
    float base=float(l*65),agl=p.z-forestTex(xy,base+64.).x;
    float w=remaining*share*(1.-smoothstep(58.,64.,agl))*smoothstep(-8.,-1.,agl);
    remaining*=1.-share;
    if(w<=0.) continue;
    float z=base+clamp(.5*agl-.5,0.,31.);
    vec4 dc=forestTex(xy,z),l1=forestTex(xy,z+32.);
    float invLum=1./max(dot(dc.rgb,vec3(.2126,.7152,.0722)),1e-5);
    if(c.count==0){ c.dc0=w*dc.rgb; c.l1_0=l1.xyz*invLum; c.count=1; }
    else { c.dc1=w*dc.rgb; c.l1_1=l1.xyz*invLum; c.count=2; break; }
  }
  return c;
}
vec3 forestBounceEval(ForestBounceCache c,vec3 normal){
  if(c.count==0) return vec3(0);
  vec3 n=forestProject(normal);
  vec3 b=c.dc0*max(0.,1.+dot(c.l1_0,n));
  if(c.count>1) b+=c.dc1*max(0.,1.+dot(c.l1_1,n));
  return b;
}
)GLSL";
} // namespace planet::canopy
