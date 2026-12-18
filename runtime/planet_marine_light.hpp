#pragma once
#include "planet_render_state.hpp"
namespace planet {
struct MarineLight {
  using Vec4 = std::array<float, 4>;
  std::array<Vec4, 12> clouds{}, dust{};
  std::array<float, 12> density{};
  std::array<Vec4,2> wakeBody{},wakeFlow{};
  Vec4 lamp{};
  V3 beam{};
  int count = 0;
  float abyss = 0.f;
  GLuint spotMap = 0;
  std::array<V3, 12> orifices{};
  int orificeCount = 0;
  std::array<V3, 2> origins{}, axes{};
  std::array<Matrix, 2> spotVP{};
  void bindSpots(Program &p) const {
    p.set("abyssLamp", abyss);
    if (abyss > 0.f) {
      glBindTextureUnit(36, spotMap);
      glUniform3fv(p.loc("lampOrigin[0]"), 2, &origins[0].x);
      glUniform3fv(p.loc("lampAxis[0]"), 2, &axes[0].x);
      glUniformMatrix4fv(p.loc("spotVP[0]"), 2, GL_FALSE, spotVP[0].e.data());
    }
  }
  void bind(Program &p) const {
    bindSpots(p);
    p.set("orificeCount", orificeCount);
    if (orificeCount)
      glUniform3fv(p.loc("orifices[0]"), orificeCount, &orifices[0].x);
    p.set("siltCount", count);
    if (count) {
      glUniform4fv(p.loc("siltCloud"), count, clouds[0].data());
      glUniform4fv(p.loc("bedDust"), count, dust[0].data());
      glUniform1fv(p.loc("siltDensity"), count, density.data());
    }
    glUniform4fv(p.loc("subLamp"), 1, lamp.data());
    p.set("subBeam", beam);
  }
};
// The near weather-caster lists cover the seabed and obstacles around the eye
// even at night, when there are no sun cascades. Reuse them for both arms.
class RovShadowMaps {
  GLuint depth = 0, fbo = 0;
public:
  RovShadowMaps() = default;
  RovShadowMaps(const RovShadowMaps &) = delete;
  ~RovShadowMaps() {
    glDeleteFramebuffers(1, &fbo);
    glDeleteTextures(1, &depth);
  }
  template<class Draw>
  void render(MarineLight &m, const RenderFrame &f, Draw draw) {
    if (!depth) {
      glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, &depth);
      glTextureStorage3D(depth, 1, GL_DEPTH_COMPONENT24, 512, 512, 2);
      for (GLenum key : {GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER})
        glTextureParameteri(depth, key, GL_LINEAR);
      for (GLenum key : {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T})
        glTextureParameteri(depth, key, GL_CLAMP_TO_EDGE);
      glTextureParameteri(depth, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
      glCreateFramebuffers(1, &fbo);
      glNamedFramebufferDrawBuffer(fbo, GL_NONE);
      glNamedFramebufferReadBuffer(fbo, GL_NONE);
    }
    m.spotMap = depth;
    bool sub = m.lamp[3] > 0.f;
    V3 centre = sub ? V3{m.lamp[0], m.lamp[1], m.lamp[2]} : f.up * 1.26f + f.forward * .92f;
    V3 forward = sub ? m.beam : f.forward;
    V3 right = sub ? unit(cross(forward, unit(f.eye))) : f.right;
    V3 mountUp = sub ? unit(cross(right, forward)) : f.up;
    GLint previous, viewport[4];
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &previous);
    glGetIntegerv(GL_VIEWPORT, viewport);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo);
    glViewport(0,0,512,512);
    glEnable(GL_DEPTH_TEST);
    glDepthMask(GL_TRUE);
    glDepthFunc(GL_LESS);
    glDisable(GL_CULL_FACE);
    glEnable(GL_POLYGON_OFFSET_FILL);
    glPolygonOffset(1.5f,2.f);
    for (int i=0; i<2; ++i) {
      float side = float(2*i-1);
      V3 p = centre + right*(side*2.18f);
      V3 axis = unit(forward - right*(side*.18f) - mountUp*.22f);
      V3 x = unit(cross(axis, mountUp)), y = cross(x,axis);
      Matrix view{{x.x,y.x,-axis.x,0,x.y,y.y,-axis.y,0,x.z,y.z,-axis.z,0,
                   -dot(x,p),-dot(y,p),dot(axis,p),1}};
      m.origins[i]=p; m.axes[i]=axis;
      m.spotVP[i]=perspective(1.90f,1.f,.25f,80.f)*view;
      glNamedFramebufferTextureLayer(fbo,GL_DEPTH_ATTACHMENT,depth,0,i);
      const float farDepth=1.f;
      glClearBufferfv(GL_DEPTH,0,&farDepth);
      draw(m.spotVP[i]);
    }
    glDisable(GL_POLYGON_OFFSET_FILL);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER,GLuint(previous));
    glViewport(viewport[0],viewport[1],viewport[2],viewport[3]);
  }
};
inline constexpr char spotLightGLSL[] = R"GLSL(
uniform float abyssLamp;
uniform vec3 lampOrigin[2],lampAxis[2];
uniform mat4 spotVP[2];
layout(binding=36) uniform sampler2DArrayShadow spotDepth;
// Radiant intensity along the beam. The diffuser broadens the hotspot and
// the finite reflector prevents a singularity right beside the housing.
float spotBeam(int i,vec3 p,out vec3 L){
  vec3 v=lampOrigin[i]-p;
  float d=max(.01,length(v)); L=v/d;
  float mu=dot(-L,lampAxis[i]);
  float spill=.24*smoothstep(.48,.88,mu);
  float cone=spill+.92*smoothstep(.86,.992,mu);
  if(cone<=0. || d>75.) return 0.;
  vec4 clip=spotVP[i]*vec4(p,1.);
  vec3 uvz=.5+.5*clip.xyz/clip.w;
  // Convert a one-centimetre receiver offset to perspective depth.
  float bias=.00251/max(.0625,clip.w*clip.w);
  float shadow=textureGrad(spotDepth,vec4(uvz.xy,float(i),uvz.z-bias),vec2(0),vec2(0));
  return abyssLamp*cone*shadow*exp(-.024*d)*330./(9.+d*d);
}
vec3 spotSurface(vec3 p,vec3 n,vec3 albedo,float rough,vec3 f0){
  vec3 total=vec3(0),V=normalize(-p);
  for(int i=0;i<2;++i){
    vec3 L; float E=spotBeam(i,p+n*.022,L), nl=max(0.,dot(n,L));
    vec3 H=normalize(L+V);
    float power=mix(260.,14.,rough*rough);
    vec3 spec=f0*((power+2.)*.125)*pow(max(0.,dot(H,n)),power);
    // Crisp 6000 K cool-white ROV LED beam with wet specular relief.
    total+=E*nl*(albedo+spec)*vec3(.97,.98,1.0);
    // Subtle dark-abyssal indirect bounce preserving high-contrast ROV shadows.
    float distanceM=length(lampOrigin[i]-p);
    total+=albedo*vec3(.16,.21,.26)*abyssLamp*(.30+.70*nl)/(7.5+.32*distanceM*distanceM);
  }
  return total;
}
)GLSL";
inline const std::string marineLightGLSL = std::string(spotLightGLSL) + R"GLSL(
uniform int orificeCount;
uniform vec3 orifices[12];
float orificeDistance(vec3 p,out vec3 toward) {
  vec3 nearest=vec3(1000.);
  for(int i=0;i<orificeCount;++i){
    vec3 v=orifices[i]-p;
    if(dot(v,v)<dot(nearest,nearest)) nearest=v;
  }
  float d=max(.001,length(nearest)); toward=nearest/d;
  return d;
}
vec3 orificeIrradiance(float d,float cosine) {
  // 2200 K molten-amber glow from active hydrothermal throats onto nearby basalt & arch vaults.
  return vec3(9.6,2.35,.22)*exp(-.23*d)*(.24+.76*max(0.,cosine))/(.30+d*d);
}
uniform int siltCount;
uniform vec4 siltCloud[12],bedDust[12],subLamp;
uniform vec3 subBeam;
uniform float siltDensity[12];
float workLight(vec3 pos) {
  // A bright core inside a wide soft penumbra, dimmed by inverse square and
  // by the water it crosses.
  vec3 r=pos-subLamp.xyz; float d=max(.1,length(r));
  float cone=dot(r/d,subBeam), halo=smoothstep(.68,.95,cone), core=smoothstep(.92,.99,cone);
  return subLamp.w*(.62*halo*halo+.38*core)*exp(-.05*d)/(1.+.08*d*d);
}
vec3 smothered(vec3 material,vec3 pos, float facing) {
  float dust=0.;
  for(int i=0;i<siltCount;++i) {
    vec3 r=pos-bedDust[i].xyz;
    dust+=bedDust[i].w*exp(-dot(r,r)/(1.+siltCloud[i].w*siltCloud[i].w));
  }
  return mix(material,vec3(.31,.23,.15),clamp(dust*(.28+.72*facing),0.,.92));
}
)GLSL";
} // namespace planet
