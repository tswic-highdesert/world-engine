#pragma once
#include "planet_voxels.hpp"

namespace planet {
// The brush log stays live through canopy culling, terrain, foliage and water.
// Keep its slot separate from the transient indirect-command buffers.
inline constexpr GLuint sculptVolumeBinding = 17;
inline const std::string voxelVolumesGLSL =
    "\n#define SCULPT_BINDING " + std::to_string(sculptVolumeBinding) + R"GLSL(
struct Sculpt { vec4 a, b, up, east, halfSize; };
layout(std430,binding=SCULPT_BINDING) readonly buffer SculptVolumes { Sculpt brushLog[]; };
uniform int voxelCount;
uniform vec4 voxelBounds;
// Golden-ratio sequence by frame, identical in every pass. Thresholds of a
// dithered handover then cover the interval evenly in a short history.
uniform float sculptPhase;
float sculptDither(vec2 pixel) {
  return fract(52.9829189*fract(dot(pixel,vec2(.06711056,.00583715)))+sculptPhase);
}
float segmentT(vec3 q,vec3 v) {return clamp(dot(q,v)/max(dot(v,v),1e-12),0.,1.);}
float brushDistance(vec3 p,Sculpt s) {
  vec3 v=s.b.xyz-s.a.xyz,q=p-s.a.xyz;
  return length(q-v*segmentT(q,v));
}
float benchDistance(vec3 q,Sculpt s) {
  vec3 u=s.up.xyz, x=s.east.xyz, z=cross(u,x);
  float y=dot(q,u), lx=dot(q,x), lz=dot(q,z);
  float aspect=s.halfSize.z>.01?s.halfSize.z:1.;
  float rho=length(vec2(lx,lz/aspect));
  float h=max(.01,s.halfSize.y);
  float slope=(s.halfSize.x-s.a.w)/h;
  float rAtY=s.a.w+slope*clamp(y,0.,h);
  float dSide=(rho-rAtY)*min(1.,aspect)/sqrt(1.+slope*slope);
  if(s.east.w>0. && abs(dSide)<s.east.w+2.) {
    dSide+=s.east.w*(.55*sin(.42*lx+.38*y)*sin(.37*lz-.29*y)+
                     .30*cos(.85*y+.31*lz)+.15*sin(1.45*lx-.72*lz));
  }
  return max(max(-y,y-h),dSide);
}
float rampDistance(vec3 p,Sculpt s) {
  vec3 u=s.up.xyz, v=s.b.xyz-s.a.xyz, q=p-s.a.xyz;
  vec3 vh=v-u*dot(v,u);
  float vh2=dot(vh,vh);
  float t=vh2>1e-10?clamp(dot(q,vh)/vh2,0.,1.):0.;
  vec3 c=s.a.xyz+v*t;
  vec3 along=vh2>1e-10?vh*inversesqrt(vh2):s.east.xyz;
  vec3 side=cross(u,along);
  vec3 rq=p-c;
  float y=dot(rq,u), lat=abs(dot(rq,side)), endOver=abs(dot(rq,along));
  float batter=max(0.,s.halfSize.x);
  float wAtY=s.a.w+max(0.,-y)*batter;
  float dSide=(lat-wAtY)*inversesqrt(1.+batter*batter);
  return max(max(y,-y-max(.5,s.halfSize.y)),max(dSide,endOver-.35*s.a.w));
}
float skinDistance(vec3 p) {
  if(voxelBounds.w>0.){
    vec3 bd=p-voxelBounds.xyz;
    if(dot(bd,bd)>voxelBounds.w) return 1e20;
  }
  float nearest=1e20;
  for(int i=0;i<voxelCount;++i) {
    Sculpt s=brushLog[i];int kind=int(s.up.w);vec3 q=p-s.a.xyz;
    float d=brushDistance(p,s)-s.a.w;
    if(kind==2){
      vec3 b=abs(vec3(dot(q,s.east.xyz),dot(q,s.up.xyz),dot(q,cross(s.up.xyz,s.east.xyz))))-s.halfSize.xyz;
      d=length(max(b,vec3(0)))+min(0.,max(b.x,max(b.y,b.z)));
    }else if(kind==3){
      float y=dot(q,s.up.xyz);d=max(length(q-s.up.xyz*y)-s.a.w,abs(y)-s.halfSize.y);
    }else if(kind==4 || kind==5){
      d=benchDistance(q,s);
    }else if(kind==6){
      d=rampDistance(p,s);
    }else if(s.east.w>0. && d-s.east.w<nearest){
      d+=s.east.w*(.55*sin(.89*q.x+.52*q.y)*sin(.68*q.z-.33*q.y)+.3*cos(1.36*q.y+.47*q.z)+.15*sin(2.6*q.x-.92*q.z));
    }
    nearest=min(nearest,d);
  }
  return nearest;
}
bool voxelSkin(vec3 p){return skinDistance(p)<.66;}
bool voxelWaterColumn(vec3 p,vec3 up,float margin) {
  for(int i=0;i<voxelCount;++i) {
    Sculpt s=brushLog[i]; vec3 q=p-s.a.xyz,v=s.b.xyz-s.a.xyz;
    q-=dot(q,up)*up; v-=dot(v,up)*up;
    if(length(q-v*segmentT(q,v))<s.b.w+margin) return true;
  }
  return false;
}
bool voxelWaterColumn(vec3 p,vec3 up){return voxelWaterColumn(p,up,.75);}
)GLSL";
// Where the rounded lip meets the procedural surface, let a growing
// proportion of native-material pixels survive. The overlapping mesh collar
// lies behind them. Temporal resolve integrates the subpixel coverage.
inline const std::string voxelCollarGLSL = R"(
bool clipSculptGround(vec3 rel) {
  return sculptDither(gl_FragCoord.xy)>=smoothstep(.24,1.15,skinDistance(rel));
}
)";
// The existing river/sea carrier keeps its shader and fine shoreline wherever
// the old bed was wet and the simulated stage still coincides with it.
inline const std::string voxelSheetGLSL = R"(
layout(binding=18) uniform sampler2D voxelBed;
// A geometrical brush also projects across unchanged river cells. Retain
// their native carrier, including the sub-cell shoreline.
float sheetCell(ivec2 t) {
  t&=ivec2(511);
  float flags=mod(texelFetch(voxelBed,t,0).a,16.);
  if(flags<7.5)return 0.;
  if(mod(flags,8.)<4. || texelFetch(waterShape,t,0).a<.02) return 1.;
  return smoothstep(.05,.24,abs(texelFetch(waterSurface,t,0).r));
}
bool sculptSheet(vec3 rel,vec3 radial) {
  if(waterWindow.w<.5)return false;
  // Decide at the point where the view ray meets the still plane. The
  // native carrier and the moving sheet stand at different stages, so a
  // test at each surface's own point leaves a crack along the cell edges
  // where neither of them is drawn.
  vec3 up=normalize(cross(waterEast,waterNorth));
  float rise=dot(rel,up),reach=(waterClock.z-dot(waterEye,up))/rise;
  if(abs(rise)>1e-6 && reach>0.)rel*=reach;
  if(!voxelWaterColumn(rel,radial,.75+1.5*waterGrid.z))return false;
  vec3 q=rel+waterEye;
  vec2 m=vec2(dot(q,waterEast),dot(q,waterNorth));
  if(any(greaterThan(abs(m),vec2(waterWindow.z-2.*waterGrid.z))))return false;
  // Blend the cell mask bilinearly and dither the handover. Both carriers
  // read the same threshold for a pixel, so one of them always draws it and
  // the temporal resolve turns the stepped cell outline into a soft edge.
  vec2 at=m/waterGrid.z+waterGrid.xy-.5,f=fract(at);
  ivec2 t=ivec2(floor(at));
  float w=mix(mix(sheetCell(t),sheetCell(t+ivec2(1,0)),f.x),
              mix(sheetCell(t+ivec2(0,1)),sheetCell(t+ivec2(1,1)),f.x),f.y);
  if(w<=0. || w>=1.)return w>=1.;
  return sculptDither(gl_FragCoord.xy)<w;
}
)";
inline void voxelCount(Program &p, int count,
                       std::array<float, 4> bounds = {0.f, 0.f, 0.f, 0.f}) {
  glProgramUniform1i(p.id, p.loc("voxelCount"), count);
  GLint loc = p.loc("voxelBounds");
  if (loc >= 0) {
    if (count <= 0)
      glProgramUniform4f(p.id, loc, 0.f, 0.f, 0.f, 0.f);
    else
      glProgramUniform4f(p.id, loc, bounds[0], bounds[1], bounds[2], bounds[3]);
  }
}
class VoxelVolumes {
  struct Brush {
    std::array<float, 4> a, b, up, east, half;
  };
  GLuint buffer = 0;
  std::array<float, 4> allBounds_{0.f, 0.f, 0.f, 0.f};
  std::array<float, 4> camBounds_{0.f, 0.f, 0.f, 0.f};
  int camCount_ = 0;

  static std::array<float, 4> computeBounds(const std::vector<Brush> &list,
                                            size_t count) {
    if (count == 0)
      return {0.f, 0.f, 0.f, 0.f};
    float minX = 1e30f, minY = 1e30f, minZ = 1e30f;
    float maxX = -1e30f, maxY = -1e30f, maxZ = -1e30f;
    for (size_t i = 0; i < count; ++i) {
      const auto &br = list[i];
      float r = br.b[3] + 2.f;
      for (const auto &pt : {br.a, br.b}) {
        minX = std::min(minX, pt[0] - r);
        minY = std::min(minY, pt[1] - r);
        minZ = std::min(minZ, pt[2] - r);
        maxX = std::max(maxX, pt[0] + r);
        maxY = std::max(maxY, pt[1] + r);
        maxZ = std::max(maxZ, pt[2] + r);
      }
    }
    float cx = .5f * (minX + maxX), cy = .5f * (minY + maxY),
          cz = .5f * (minZ + maxZ);
    float hx = .5f * (maxX - minX), hy = .5f * (maxY - minY),
          hz = .5f * (maxZ - minZ);
    float R = std::sqrt(hx * hx + hy * hy + hz * hz) + 2.f;
    return {cx, cy, cz, R * R};
  }

public:
  GLuint handle() const { return buffer; }
  int cameraCount() const { return camCount_; }
  std::array<float, 4> bounds() const { return allBounds_; }
  std::array<float, 4> cameraBounds() const { return camBounds_; }
  ~VoxelVolumes() {
    if (buffer)
      glDeleteBuffers(1, &buffer);
  }
  int bind(const PlanetVoxels &layer, Axis origin, double range) {
    return bindVisible(layer, origin, [&](const PlanetVoxels::Edit &e) {
      return PlanetVoxels::distanceToSegment(origin, e.a, e.b) <= range + e.reach();
    });
  }
  template<class Include, class CameraInclude>
  int bindPartitioned(const PlanetVoxels &layer, Axis origin, Include include,
                      CameraInclude cameraInclude) {
    std::vector<Brush> camList, shadowOnly;
    auto row = [](Axis a, double w) {
      return std::array<float, 4>{float(a.x), float(a.y), float(a.z), float(w)};
    };
    for (auto &e : layer.edits()) {
      bool inCam = cameraInclude(e);
      if (!inCam && !include(e))
        continue;
      Brush b{row(e.a - origin, e.brush), row(e.b - origin, e.reach()),
              row(e.up(), e.kind), row(e.east(), e.rough),
              row(e.half, e.material)};
      if (inCam)
        camList.push_back(b);
      else
        shadowOnly.push_back(b);
    }
    camCount_ = int(camList.size());
    camBounds_ = computeBounds(camList, camList.size());
    camList.insert(camList.end(), shadowOnly.begin(), shadowOnly.end());
    allBounds_ = computeBounds(camList, camList.size());
    if (!camList.empty()) {
      if (!buffer)
        glCreateBuffers(1, &buffer);
      glNamedBufferData(buffer, camList.size() * sizeof(Brush), camList.data(),
                        GL_STREAM_DRAW);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, sculptVolumeBinding, buffer);
    }
    return int(camList.size());
  }
  template<class Include>
  int bindVisible(const PlanetVoxels &layer, Axis origin, Include include) {
    return bindPartitioned(layer, origin, include, include);
  }
};
} // namespace planet
