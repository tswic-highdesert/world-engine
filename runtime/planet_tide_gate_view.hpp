#pragma once
#include "asset_paths.hpp"
#include "planet_surface_shaders.hpp"
#include "planet_tide_gate.hpp"

namespace planet {
// The dike's own anchor point is subtracted from the eye in double precision.
// A vertex adds its small offset on the curved datum to that difference.
inline const std::string gateVertexBody = std::string(R"GLSL(
uniform vec3 gateRadial, gateAnchor;
)GLSL") + gateShadowGLSL + R"GLSL(
struct GateVertex { vec3 rel, local, normal, up; float thickness; };
GateVertex gateVertex() {
  ivec2 dim=textureSize(gateBed,0);
  ivec2 cell=ivec2(gl_VertexID%dim.x,gl_VertexID/dim.x);
  vec2 xz=(vec2(cell)-.5*vec2(dim-1))*gateSpacing;
  int side=gl_InstanceID;
  vec2 height=texelFetch(gateBed,cell,0).rg;
  float dx=texelFetch(gateBed,clamp(cell+ivec2(1,0),ivec2(0),dim-1),0)[side]
          -texelFetch(gateBed,clamp(cell-ivec2(1,0),ivec2(0),dim-1),0)[side];
  float dz=texelFetch(gateBed,clamp(cell+ivec2(0,1),ivec2(0),dim-1),0)[side]
          -texelFetch(gateBed,clamp(cell-ivec2(0,1),ivec2(0),dim-1),0)[side];
  vec3 planar=gateOrigin+gateAlong*xz.x+gateAcross*xz.y;
  float s2=dot(planar,planar)/(gateRadius*gateRadius),root=sqrt(max(0.,1.-s2));
  GateVertex v;
  v.up=gateRadial*root+planar/gateRadius;
  v.local=vec3(xz.x,height[side],xz.y);
  v.normal=normalize(v.up-(gateAlong*dx+gateAcross*dz)/(2.*gateSpacing))*(side==1?1.:-1.);
  v.thickness=height.y-height.x;
  v.rel=gateAnchor-gateRadial*(gateRadius*s2/(1.+root))+planar+v.up*height[side];
  return v;
}
)GLSL";

inline const std::string gateVertex =
    "#version 460 core\n" + gateVertexBody + R"GLSL(
uniform mat4 projection;
uniform vec3 forwardDir,rightDir,upDir;
out vec3 position,normal,relative,radial;
out float thickness;
void main(){
  GateVertex v=gateVertex();
  position=v.local;normal=v.normal;relative=v.rel;radial=v.up;thickness=v.thickness;
  gl_Position=projection*vec4(dot(v.rel,rightDir),dot(v.rel,upDir),-dot(v.rel,forwardDir),1.);
}
)GLSL";

inline const std::string gateCasterVertex =
    "#version 460 core\n" + gateVertexBody + R"GLSL(
uniform mat4 lightVP;
out float thickness;
void main(){
  GateVertex v=gateVertex();
  thickness=v.thickness;
  gl_Position=lightVP*vec4(v.rel,1.);
}
)GLSL";
inline constexpr char gateCasterFragment[] = R"GLSL(#version 460 core
in float thickness;
void main(){ if(thickness<=0.)discard; }
)GLSL";

inline const std::string gateFragment = std::string(R"GLSL(#version 460 core
uniform sampler2D outcropStone;
uniform vec3 materialOrigin,eyeInMaterial;
in vec3 position,normal,relative,radial;
in float thickness;
layout(location=0) out vec4 color;
)GLSL") + gbuffer::outputs + pbrGLSL + skyProbeGLSL + shadowGLSL +
                                        farShadowGLSL + terrainLightGLSL +
                                        material_texture::stochasticGLSL + gateShadowGLSL + gateMaterialGLSL + weatheringGLSL +
                                        R"GLSL(
void main() {
  if(thickness<=0.)discard;
  vec3 up=normalize(radial),flatNormal=normalize(normal),n=flatNormal,p=position;
  vec3 albedo;float roughness;
  dikeSurface(p,n,albedo,roughness);
  monsoonDike(p,up,flatNormal,n,albedo,roughness);
  vec2 column=gateColumn(p.xz);
  float above=max(.001,p.y-column.x),f0Scale=1.;
  vec3 horizontal=flatNormal-up*dot(flatNormal,up);
  horizontal/=max(.001,length(horizontal));
  vec2 inside=p.xz-.30*vec2(dot(horizontal,gateAlong),dot(horizontal,gateAcross));
  float drop=max(0.,gateColumn(inside).y-p.y);
  WeatherSample w=weatheringAt(SurfaceQuery(relative,flatNormal,up,above,relative-up*above,
      4,0.,max(length(dFdx(relative)),length(dFdy(relative)))),drop);
  // Keep the submerged rock and intertidal glaze through the splash line.
  vec3 dryAlbedo=albedo,dryNormal=n;float dryRoughness=roughness;
  applyWeathering(albedo,roughness,n,f0Scale,w,4);
  float land=smoothstep(14.,18.,p.y);
  albedo=mix(dryAlbedo,albedo,land);roughness=mix(dryRoughness,roughness,land);
  n=normalize(mix(dryNormal,n,land));f0Scale=mix(1.,f0Scale,land);
  vec3 view=normalize(-relative),halfway=normalize(view+sun);
  float NoL=max(dot(n,sun),0.),NoV=clamp(dot(n,view),1e-4,1.),alpha=max(roughness*roughness,.003);
  vec3 f0=vec3(.045*f0Scale),mirror=fresnelSchlick(f0,max(dot(view,halfway),0.));
  vec3 direct=(albedo*(1.-mirror)+mirror*PI*distributionGGX(max(dot(n,halfway),0.),alpha)*visibilityGGX(NoV,NoL,alpha))*NoL;
  float lit=terrainShadow(relative,flatNormal,up,p.y)*smoothstep(.25,1.,gateShade(p.xz,p.y+4.,sun,18.));
  // Soffits and joints see the water and the far bank, not the sky.
  float open=.55+.45*max(dot(flatNormal,up),0.);
  storeMaterial(albedo,n);
  color=vec4(direct*sunColorAt(up,p.y)*lit+surfaceAmbient(albedo,f0,roughness,n,view,up,open),1.);
}
)GLSL";

class TideGateView {
  Program program{gateVertex.c_str(), gateFragment.c_str()},
      caster{gateCasterVertex.c_str(), gateCasterFragment};
  GLuint vao = 0, indices = 0, bed = 0, relief = 0;
  std::array<GLsizei, 2> counts{};
  static void bindGate(Program &shader, const TideGate &gate) {
    shader.use();
    shader.set("gateRadial", jungleRegion());
    shader.set("gateAlong", gate.along);
    shader.set("gateAcross", gate.across);
    shader.set("gateOrigin", gate.origin);
    shader.set("gateRadius", radius);
    shader.set("gateSpacing", gate.spacing());
    glUniform1i(shader.loc("gateBed"), 7);
    glUniform1i(shader.loc("gateRelief"), 8);
  }
  // Datum point under the dike's origin, relative to the eye.
  static V3 anchor(const RenderFrame &frame) {
    return (axis(jungleRegion()) * double(radius) - frame.eyeD).render();
  }
  bool inRange(const RenderFrame &frame, const TideGate &gate) const {
    return world.heroCoast && dot(jungleRegion(), frame.eye) > radius - 32000 &&
           dot(gate.direction(0, 0), unit(frame.eye)) > .995f;
  }
  void mesh(int lod) const {
    glBindVertexArray(vao);
    glDrawElementsInstanced(
        GL_TRIANGLES, counts[lod], GL_UNSIGNED_INT,
        reinterpret_cast<void *>(lod ? counts[0] * sizeof(unsigned) : 0), 2);
  }

public:
  explicit TideGateView(const TideGate &gate) {
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &indices);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indices);
    std::vector<unsigned> triangles;
    for (int lod = 0; lod < 2; ++lod) {
      int stride = lod ? 4 : 1;
      auto start = triangles.size();
      for (int j = 0; j < gate.height() - 1; j += stride)
        for (int i = 0; i < gate.width() - 1; i += stride) {
          unsigned a = j * gate.width() + i, b = a + stride,
                   c = a + stride * gate.width(), d = c + stride;
          triangles.insert(triangles.end(), {a, b, c, c, b, d});
        }
      counts[lod] = GLsizei(triangles.size() - start);
    }
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, triangles.size() * sizeof(unsigned),
                 triangles.data(), GL_STATIC_DRAW);
    glGenTextures(1, &bed);
    glBindTexture(GL_TEXTURE_2D, bed);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RG32F, gate.width(), gate.height(), 0,
                 GL_RG, GL_FLOAT, gate.grid().data());
    for (auto key : {GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER})
      glTexParameteri(GL_TEXTURE_2D, key, GL_LINEAR);
    for (auto key : {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T})
      glTexParameteri(GL_TEXTURE_2D, key, GL_CLAMP_TO_EDGE);
    bindGate(program, gate);
    bindGate(caster, gate);
    program.use();
    glUniform1i(program.loc("outcropStone"), 5);
    relief =
        texture(fs::path(WORLD_DATA_DIR) / "watershed_cliff/relief.png", true);
  }
  TideGateView(const TideGateView &) = delete;
  ~TideGateView() {
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &indices);
    glDeleteTextures(1, &bed);
    glDeleteTextures(1, &relief);
  }
  void configureReceiver(Program &shader, const TideGate &gate) const {
    bindGate(shader, gate);
  }
  void bind() const {
    glActiveTexture(GL_TEXTURE7);
    glBindTexture(GL_TEXTURE_2D, bed);
    glActiveTexture(GL_TEXTURE8);
    glBindTexture(GL_TEXTURE_2D, relief);
  }
  void drawCasters(const RenderFrame &frame, const Matrix &lightVP,
                   const TideGate &gate) {
    if (!inRange(frame, gate))
      return;
    bind();
    caster.use();
    caster.set("lightVP", lightVP);
    caster.set("gateAnchor", anchor(frame));
    mesh(0);
  }
  // Expects the terrain's stone and gate textures on units 5, 7 and 8.
  void draw(const RenderFrame &frame, const TideGate &gate,
            const SurfaceLighting &light) {
    V3 delta = gate.direction(0, 0) * radius - frame.eye;
    if (dot(delta, frame.forward) < -3200 || !inRange(frame, gate))
      return;
    int lod = dot(delta, delta) > 30000.f * 30000.f;
    program.use();
    light.apply(program, 9);
    program.set("forwardDir", frame.forward);
    program.set("rightDir", frame.right);
    program.set("upDir", frame.up);
    program.set("projection", sceneProjection(frame));
    program.set("gateAnchor", anchor(frame));
    mesh(lod);
  }
};
} // namespace planet
