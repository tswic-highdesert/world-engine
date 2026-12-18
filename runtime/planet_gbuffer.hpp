#pragma once
#include <GL/glew.h>
#include <cstddef>
#include <string>

namespace planet::gbuffer {
// Location 1 is reserved for the foreground depth / ocean face mask.
inline void drawTargets(bool material, bool foreground = false) {
  const GLenum targets[]{GL_COLOR_ATTACHMENT0,
                         foreground ? GLenum(GL_COLOR_ATTACHMENT1)
                                    : GLenum(GL_NONE),
                         GL_COLOR_ATTACHMENT2, GL_COLOR_ATTACHMENT3};
  glDrawBuffers(material ? 4 : foreground ? 2 : 1, targets);
}
// Opaque extension shaders clear validity on the pixels they own.
inline void fallbackTargets() {
  constexpr GLenum targets[]{GL_COLOR_ATTACHMENT0, GL_NONE,
                             GL_COLOR_ATTACHMENT2};
  glDrawBuffers(3, targets);
}
inline constexpr GLenum albedoFormat = GL_RGBA8, normalFormat = GL_RG16_SNORM;
inline constexpr std::size_t bytesPerPixel = 4 + 4;
inline constexpr char octGLSL[] = R"GLSL(
// The albedo alpha byte doubles as roughness. 0 is unknown, 1 is water,
// and 2..255 are opaque UNORM8 roughness (all authored lobes exceed .008).
bool hasOpaqueMaterial(float a) { return a>1.5/255.; }
vec2 materialFold(vec2 v) {
  return (1.-abs(v.yx))*mix(vec2(-1),vec2(1),greaterThanEqual(v,vec2(0)));
}
vec2 encodeMaterialNormal(vec3 n) {
  n/=max(dot(abs(n),vec3(1)),1e-20);
  return n.z<0.?materialFold(n.xy):n.xy;
}
vec3 decodeMaterialNormal(vec2 v) {
  vec3 n=vec3(v,1.-dot(abs(v),vec2(1)));
  if(n.z<0.) n.xy=materialFold(n.xy);
  return normalize(n);
}
)GLSL";
inline const std::string outputs = std::string(octGLSL) + R"GLSL(
layout(location=2) out vec4 materialAlbedo;
layout(location=3) out vec2 materialNormal;
void storeMaterial(vec3 diffuse,vec3 worldNormal,float roughness) {
  materialAlbedo=vec4(diffuse,max(2./255.,roughness));
  materialNormal=encodeMaterialNormal(worldNormal);
}
void storeMaterial(vec3 diffuse,vec3 worldNormal) {
  storeMaterial(diffuse,worldNormal,1.);
}
// Water has a depth but does not participate in opaque screen lighting.
void storeWater() {
  materialAlbedo=vec4(0.,0.,0.,1./255.);
  materialNormal=vec2(0.);
}
)GLSL";
} // namespace planet::gbuffer
