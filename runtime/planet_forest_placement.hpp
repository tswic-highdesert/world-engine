#pragma once
#include "planet_geography.hpp"
#include <cstdlib>
#include <string_view>

namespace planet::flora {
struct Ring {
  int cells;
  float reach;
};
// Additive, independent age cohorts. A pilot moving between ranges keeps the
// exact same mature trees. The shorter-lived cohorts thin out gradually.
constexpr std::array<Ring, 6> defaultRings{{{308000, 125},
                                            {83000, 1750},
                                            {24000, 4350},
                                            {8000, 12000},
                                            {895000, 55},
                                            {1320000, 30}}};
inline std::array<Ring, 6> forestRings() {
  auto rings = defaultRings;
  const char *density = std::getenv("OUTCROP_FOREST_DOUBLE_DENSITY");
  if (density && std::string_view(density) == "1")
    for (int k : {1, 2})
      rings[k].cells = int(std::lround(rings[k].cells * std::sqrt(2.)));
  return rings;
}
} // namespace planet::flora

namespace planet {
// Each strip matches a water mesh cross-section. The galleries include their
// full curved footprint so exposure at either portal stays clear.
inline GLuint makeForestWaterways() {
  constexpr int width = 4097;
  std::vector<std::array<float, 4>> samples(width * 8);
  for (int i = 0; i < width; ++i) {
    float coord = float(i * 12 - watershed::extent),
          x = watershed::riverX(coord);
    samples[i] = {x - 1.12f * watershed::bankWidth(coord, -1) - 82,
                  x + 1.12f * watershed::bankWidth(coord, 1) + 82,
                  watershed::level(coord), 1};
    for (int j = 0; j < 4; ++j) {
      const auto &s = watershed::streams[j % 3];
      float d = (coord - watershed::riverX(s.join)) * s.side;
      float mid = watershed::creekZ(s, d),
            widthM = 1.5f * watershed::creekWidth(s, d) + 8;
      bool inside = d >= -12 && d < s.length + 500;
      if (j == 3) {
        inside = d >= 3170 && d <= 10535;
        mid += watershed::braidOffset(d);
        widthM = 1.03f * watershed::creekWidth(s, d) + 8;
      }
      samples[(j + 1) * width + i] = {mid - widthM, mid + widthM,
                                      watershed::creekLevel(s, d),
                                      float(inside)};
    }
    for (int j = 0; j < 3; ++j) {
      const auto &c = watershed::caves[j];
      auto section = c.at(coord);
      float pad = section.rx * 1.55f + 36.f;
      samples[(j + 5) * width + i] = {
          section.x - pad, section.x + pad, 0,
          float(coord > c.start - 130 && coord < c.start + c.length + 130)};
    }
  }
  GLuint tex;
  glCreateTextures(GL_TEXTURE_2D, 1, &tex);
  glTextureStorage2D(tex, 1, GL_RGBA32F, width, 8);
  glTextureSubImage2D(tex, 0, 0, 0, width, 8, GL_RGBA, GL_FLOAT,
                      samples.data());
  for (auto key : {GL_TEXTURE_MAG_FILTER, GL_TEXTURE_MIN_FILTER})
    glTextureParameteri(tex, key, GL_LINEAR);
  return tex;
}

inline const std::string waterwayGLSL = R"GLSL(
// Brackwater's main river is indexed by z, its tributaries by x. The
// water geometry can stand hundreds of metres above planetary sea level.
bool protectedWaterway(vec2 p) {
  vec2 uv = (p+24576.)/49152.;
  for(int i=0;i<8;++i) {
    bool crossValley=i>=1 && i<=4;
    float k=crossValley?uv.x:uv.y, v=crossValley?p.y:p.x;
    vec4 row=textureLod(waterways,vec2((clamp(k,0.,1.)*4096.+.5)/4097.,(float(i)+.5)/8.),0.);
    if(row.w>.001 && v>row.x && v<row.y) return true;
  }
  return false;
}
)GLSL";

inline const std::string frozenSurveyGLSL = R"GLSL(
bool frozenSurvey(vec2 p) {
  return textureLod(elevation,((p+24576.)/24.+.5)/2049.,0.).g>.35;
}
)GLSL";
inline const std::string forestReserveGLSL = frozenSurveyGLSL + R"GLSL(
bool forestReserve(int face,dvec2 st,dvec3 d) {
  vec2 local=vec2(st)*planetRadius;
  vec3 up=vec3(d);
  if(dot(up,jungleAxis)>.9995) {
    vec2 p=vec2(dot(d,dvec3(jungleEast)),dot(d,dvec3(jungleNorth)))*planetRadius-vec2(2550.,5760.);
    if(all(lessThan(abs(vec2(dot(p,vec2(.96,.28)),dot(p,vec2(-.28,.96)))),gateExtent))) return true;
  }
  if(face==2 && max(abs(local.x),abs(local.y))<24000. &&
     (protectedWaterway(local) || frozenSurvey(local) ||
      (local.x>-4200. && local.x<-1200. && local.y>-12800. && local.y<-9500.))) return true;
  return false;
}
)GLSL";
// Sample a fixed 2 m terrain footprint, including the nursery's four 5 m
// slope probes. The conditional crown height is independent of bare area.
inline const std::string forestBakeGLSL = std::string(R"GLSL(
layout(binding=9) uniform sampler2DArray forestClimate;
layout(binding=10) uniform sampler2D waterways;
uniform vec2 gateExtent;
uniform vec3 cohortCells;
)GLSL") + waterwayGLSL + forestReserveGLSL +
                                          R"GLSL(
vec2 forestCanopy(int face,dvec2 st,dvec3 d,float texel) {
  bool survey=face==2 && max(abs(st.x),abs(st.y))*planetRadius<24000.;
  vec3 climate=textureLod(forestClimate,vec3((vec2(st)*.5+.5)*(384./385.)+.5/385.,face),0.).gba;
  if((!survey && climate.y>.60) || forestReserve(face,st,d)) return vec2(0);
  vec3 up=vec3(d), east=normalize(faceAxisU(face)-up*dot(up,faceAxisU(face)));
  vec3 north=cross(up,east);
  float h=0., overlay=0.;
  vec2 slopes=vec2(0);
  // One field call site keeps the terrain program small on GPU drivers.
  for(int i=-1;i<4;++i) {
    vec3 axis=i<2?east:north;
    dvec3 at=i<0?d:normalize(d+dvec3(axis)*((i%2==0?5.lf:-5.lf)/WORLD_RADIUS_D));
    Ground sampleLand=ground(at,2.);
    if(i<0) {
      h=sampleLand.h; overlay=sampleLand.overlay;
      if(highlandStand(dot(up,mountainAxis),climate.z,h) || !treeSite(h,0.,climate.y,survey)) return vec2(0);
    } else slopes[i/2]=max(slopes[i/2],abs(sampleLand.h-h)*.2);
  }
  if(!treeSite(h,length(slopes),climate.y,survey)) return vec2(0);
  dvec3 site=d*double(planetRadius);
  float pockets=.5+.5*lnoise(site,54.,texel,1367u);
  float grove=smoothstep(.30,.62,.72*(.5+.5*lnoise(site,167.,texel,771u))+.28*pockets);
  float jungle=forestJungle(climate.x,h,overlay), monsoon=monsoonStand(dot(up,jungleAxis),jungle);
  float density=forestDensity(forestTemperate(climate.y,climate.z,up.y,overlay),jungle,grove,h);
  float area=0., moment=0.;
  for(int ring=1;ring<=3;++ring) {
    float primary=cohortDensity(density,jungle,pockets,ring);
    float occupied=treeOccupancy(primary,pockets,grove,monsoon,ring);
    float juvenile=1.-primary/max(occupied,.00001);
    float height=mix(forestTreeHeight(jungle,grove,.70,monsoon,false,ring),
                     forestTreeHeight(jungle,grove,.70,monsoon,true,ring),juvenile);
    // Equiangular cohort cell area at this cube-chart location.
    float cells=cohortCells[ring-1];
    vec2 slope=vec2(st);
    float cell=942477.8/cells;
    float jacobian=(1.+slope.x*slope.x)*(1.+slope.y*slope.y)*pow(1.+dot(slope,slope),-1.5);
    float crowns=occupied*smoothstep(3.,13.,h)*3.14159*pow(.44*height,2.)/(cell*cell*jacobian);
    moment+=crowns*height; area+=crowns;
  }
  return vec2(moment/max(.00001,area)/64.,1.-exp(-area));
}
)GLSL";

} // namespace planet
