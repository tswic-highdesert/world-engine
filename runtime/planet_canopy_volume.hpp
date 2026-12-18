#pragma once
#include "planet_canopy_shaders.hpp"
#include "planet_hiz.hpp"
#include "crown_brick_shaders.hpp"
#include "crown_species.hpp"
#include "crown_tiles.hpp"
#include "planet_tile_cache.hpp"

namespace planet::canopy {
constexpr int side = 128;
struct Slab {
  int x, y, w, h;
};
inline std::array<Slab, 2> entering(int x, int y, int ox, int oy, bool reset) {
  int dx = std::abs(x - ox), dy = std::abs(y - oy);
  if (reset || dx >= side || dy >= side)
    return {{{x, y, side, side}, {}}};
  return {{{x < ox ? x : ox + side, y, dx, side},
           {std::max(x, ox), y < oy ? y : oy + side, side - dx, dy}}};
}

inline const std::string grid = R"GLSL(#version 460 core
layout(local_size_x=8,local_size_y=8) in;
uniform int level;
uniform float cellSize;
uniform ivec2 gridMin;
uniform ivec4 slab;
uniform vec3 east,north,up;
uniform dvec3 anchor;
ivec3 densityID(ivec2 xy,int z){return ivec3(xy&127,32*level+z);}
ivec3 lightID(ivec2 xy,int z){return ivec3(xy&127,65*level+z);}
)GLSL";

// The density allocation has two compatible 32-bit texture views. Integer
// image atomics merge overlapping crowns, normalized sampling filters them.
inline std::string canopyClearSource(bool edited) {
  return grid + fieldHostGLSL +
         unfoldGLSL(edited ? outpost::terrainGLSL()
                           : field::terrainFieldGLSL()) +
         R"GLSL(
layout(r32ui,binding=0) uniform writeonly uimage3D extinction;
layout(rgba16f,binding=1) uniform writeonly image3D lightField;
void main(){
  ivec2 k=ivec2(gl_GlobalInvocationID.xy);
  if(any(greaterThanEqual(k,slab.zw))) return;
  ivec2 id=slab.xy+k;
  vec2 xy=(vec2(id)+.5)*cellSize;
  dvec3 lateral=dvec3(east)*double(xy.x)+dvec3(north)*double(xy.y);
  dvec3 radial=normalize(anchor);
  dvec3 d=normalize(lateral+radial*sqrt(max(1.lf,dot(anchor,anchor)-dot(lateral,lateral))));
  float h=ground(d,2.).h;
  float floorZ=float(dot(d*(double(planetRadius)+double(h))-anchor,radial));
  imageStore(lightField,lightID(id,64),vec4(floorZ));
  for(int z=0;z<32;++z) imageStore(extinction,densityID(id,z),uvec4(0));
}
)GLSL";
}
inline const std::string clearSource = canopyClearSource(false);
inline const std::string splatSource = grid + "\nuniform int face,ring;\n" + crown::seedGLSL + crown::sampleGLSL + R"GLSL(
struct Plant { vec4 highSize,lowType,gradient; };
layout(std430,binding=0) readonly buffer Nursery { Plant plants[]; };
layout(r32ui,binding=0) uniform coherent uimage3D extinction;
layout(rgba16f,binding=1) uniform readonly image3D lightField;
uniform ivec4 nurseryWindow;
uniform vec3 crownDensityScale[3];
uniform int mask;
uniform vec4 clearing;
void main(){
  // At two metres a single crown can cover hundreds of columns. Split
  // those columns across one work group per plant on the finest level.
  bool splitCrown=level==0;
  ivec2 k=ivec2(splitCrown?gl_WorkGroupID.xy:gl_GlobalInvocationID.xy);
  if(any(greaterThanEqual(k,nurseryWindow.zw))) return;
  ivec2 slot=(k+nurseryWindow.xy)&mask;
  Plant p=plants[slot.y*(mask+1)+slot.x];
  float height=p.highSize.w;
  if(height<=0. || p.lowType.w>2.) return;
  vec3 delta=vec3(dvec3(p.highSize.xyz)-anchor)+p.lowType.xyz;
  if(clearing.w>0. && distance(delta,clearing.xyz)<clearing.w) return;
  vec3 root=vec3(dot(delta,east),dot(delta,north),dot(delta,up));
  float radius=height*(p.lowType.w==1.?.54:.40);
  int species=int(p.lowType.w);
  float width=1.;
  vec3 axisX=vec3(1,0,0),axisZ=vec3(0,0,1);
  if(useCrownBricks){
    vec3 radial=normalize(p.highSize.xyz);
    vec3 side=normalize(abs(radial.z)<.95?cross(radial,vec3(0,0,1)):cross(radial,vec3(1,0,0)));
    uint seed=seedAt(k+nurseryWindow.xy);
    float yaw=pick(seed,11u)*6.2831853;
    axisX=side*cos(yaw)+cross(side,radial)*sin(yaw);
    axisZ=cross(axisX,radial);
    width=mix(.85,1.17,pick(seed,12u));
    radius=1.415*crownExtent[species].x*width*height;
  }
  float footprint=radius+.5*cellSize;
  ivec2 lo=max(slab.xy,ivec2(floor((root.xy-footprint)/cellSize)));
  ivec2 hi=min(slab.xy+slab.zw-1,ivec2(floor((root.xy+footprint)/cellSize)));
  float coverage=min(1.,3.14159*radius*radius/(cellSize*cellSize));
  if(splitCrown) lo+=ivec2(gl_LocalInvocationID.xy);
  int stride=splitCrown?8:1;
  for(int y=lo.y;y<=hi.y;y+=stride) for(int x=lo.x;x<=hi.x;x+=stride){
    ivec2 xy=ivec2(x,y);
    vec2 offset=abs((vec2(xy)+.5)*cellSize-root.xy);
    float r=length(max(offset-.30*cellSize,0.))/radius;
    if(!useCrownBricks && r>=1.) continue;
    // Brick samples depend on height only through t. Resolve each column's
    // horizontal specimen coordinates once and skip columns whose samples
    // all fall outside the rotated crown box (their voxels are all empty).
    vec2 brickXZ[4]=vec2[4](vec2(0),vec2(0),vec2(0),vec2(0));
    if(useCrownBricks){
      float e=crownExtent[species].x,scale=height*width,across=2.*e*scale;
      vec2 deltaXY=(vec2(xy)+.5)*cellSize-root.xy;
      if(cellSize>=across){
        vec2 overlap=min(deltaXY+.5*cellSize,vec2(.5*across))-
                     max(deltaXY-.5*cellSize,vec2(-.5*across));
        if(any(lessThanEqual(overlap,vec2(0)))) continue;
      }else{
        bool inside=false;
        for(int q=0;q<4;++q){
          vec2 xySample=deltaXY+(vec2(q&1,q>>1)-.5)*.5*cellSize;
          vec3 d=(xySample.x*east+xySample.y*north)/scale;
          brickXZ[q]=vec2(dot(d,axisX),dot(d,axisZ));
          inside=inside||all(lessThanEqual(abs(brickXZ[q]),vec2(1.001*e)));
        }
        if(!inside) continue;
      }
    }
    float floorZ=imageLoad(lightField,lightID(xy,64)).x;
    float base=root.z-floorZ;
    int first=max(0,int(floor(base*.5))),last=min(31,int(floor((base+height)*.5)));
    for(int z=first;z<=last;++z){
      float t=(float(z*2+1)-base)/height;
      float crownZ=(t-.69)/.32;
      float leaf=coverage*max(0.,1.-r*r-crownZ*crownZ);
      float wood=coverage*(1.-smoothstep(.0,.12,r))*(1.-smoothstep(.52,.78,t));
      uint tint=uint(105.+48.*p.lowType.w);
      if(useCrownBricks){
        vec3 e=crownExtent[species];
        vec2 deltaXY=(vec2(xy)+.5)*cellSize-root.xy;
        float scale=height*width;
        float across=2.*e.x*scale;
        if(cellSize>=across){
          vec2 overlap=max(vec2(0), min(deltaXY+.5*cellSize,vec2(.5*across))-
                                          max(deltaXY-.5*cellSize,vec2(-.5*across)));
          int layer=clamp(int((t-e.y)*32./(e.z-e.y)),0,31);
          uint profile=crownWords[crownBase[species]-32+layer];
          float share=overlap.x*overlap.y/(cellSize*cellSize);
          leaf=float(profile&4095u)*(share/4095.);
          wood=float((profile>>12)&4095u)*(share/4095.);
          tint=profile>>24;
        }else{
          leaf=0.; wood=0.; float dye=0.;
          for(int q=0;q<4;++q){
            CrownVoxel v=crownAt(species,vec3(brickXZ[q].x,t,brickXZ[q].y));
            leaf+=.25*v.opacity*v.leaf;
            wood+=.25*v.opacity*(1.-v.leaf);
            dye+=.25*v.opacity*v.dye.g;
          }
          tint=uint(255.*dye/max(leaf+wood,1e-8));
        }
        leaf=min(1.,leaf*crownDensityScale[species].x);
        wood=min(1.,wood*crownDensityScale[species].y);
      }
      if(max(leaf,wood)<=.001) continue;
      ivec3 id=densityID(xy,z);
      uvec4 add=uvec4(round(255.*vec4(leaf,wood,0.,max(leaf,wood))));
      uint old=imageAtomicAdd(extinction,id,0u);
      for(;;){
        uvec4 a=uvec4(round(unpackUnorm4x8(old)*255.));
        uvec4 b=min(uvec4(255),a+add);
        b.z=max(a.z,tint);
        uint next=packUnorm4x8(vec4(b)/255.);
        if(next==old) break;
        uint prior=imageAtomicCompSwap(extinction,id,old,next);
        if(prior==old) break;
        old=prior;
      }
    }
  }
}
)GLSL";

inline const std::string trace = grid + R"GLSL(
layout(binding=0) uniform sampler3D densityMap;
layout(binding=1) uniform sampler3D floors;
float floorAt(vec2 cell){
  return textureLod(floors,vec3(cell/128.,(float(65*level+64)+.5)/260.),0.).x;
}
vec4 medium(vec3 q){
  vec2 cell=q.xy/cellSize;
  if(any(lessThan(cell,vec2(gridMin)+.5)) || any(greaterThan(cell,vec2(gridMin)+127.5)))return vec4(0);
  float z=(q.z-floorAt(cell))*.5;
  if(z<0. || z>=32.)return vec4(0);
  return textureLod(densityMap,vec3(cell/128.,(float(32*level)+clamp(z,.5,31.5))/128.),0.);
}
float extinction(vec4 d){return .115*d.r+.52*d.g;}
)GLSL";
inline const std::string injectSource = trace + R"GLSL(
layout(rgba16f,binding=0) uniform writeonly image3D probes;
uniform vec3 sunDir;
// March sixteen equal segments from the probe to the top of the volume.
// Stepping across 2 m cell boundaries stopped some 8 m above a floor probe,
// below a canopy that spans 12-40 m, so the floor read as almost unshaded.
float sunPath(vec3 p){
  float top=64.-(p.z-floorAt(p.xy/cellSize));
  float span=min(top/max(sunDir.z,.02),256.)/16.,tau=0.;
  for(int i=0;i<16;++i)
    tau+=span*extinction(medium(p+sunDir*(span*(float(i)+.5))));
  return exp(-tau);
}
void main(){
  ivec3 k=ivec3(gl_GlobalInvocationID);
  ivec2 xy=gridMin+4*k.xy+2;
  vec3 p=vec3(vec2(xy)*cellSize,floorAt(xy)+float(8*k.z+4));
  float sunT=sunPath(p),skyT=0.;
  for(int i=0;i<6;++i){
    float angle=6.2831853*(float(i)+.5)/6.;
    vec3 dir=vec3(.76*cos(angle),.76*sin(angle),.65);
    float tau=0.;
    // Three widening cone footprints, quadrature across either side.
    vec3 across=vec3(-dir.y,dir.x,0.);
    for(int j=0;j<3;++j){
      float ds=4.*exp2(float(j));
      vec3 q=p+dir*(1.5*ds-4.);
      tau+=.5*ds*(extinction(medium(q+across*.22*ds))+extinction(medium(q-across*.22*ds)));
    }
    skyT+=exp(-tau)/6.;
  }
  // Store leaf extinction rather than emitted flux. The gather composites
  // donors front to back, so a dense crown hides the crowns behind it.
  vec4 d=medium(p);
  float leaf=.115*d.r;
  imageStore(probes,ivec3((xy>>2)&31,k.z+8*level),vec4(leaf,leaf*d.b,sunT,skyT));
}
)GLSL";

inline const std::string gatherSource = grid + R"GLSL(
layout(binding=0) uniform sampler3D probes;
layout(binding=1) uniform sampler3D floors;
layout(rgba16f,binding=1) uniform writeonly image3D lightField;
uniform float skyPower,sunPower,feedback;
float floorAt(vec2 xy){
  return textureLod(floors,vec3(xy/128.,(float(65*level+64)+.5)/260.),0.).r;
}
vec4 probe(vec2 xy,float h){
  return textureLod(probes,vec3(xy/128.,(float(8*level)+clamp(h/8.,.5,7.5))/32.),0.);
}
// Mean radiance the previous update resolved at this point. Scattering it
// again converges over successive updates to the multiple-bounce field.
vec3 settled(vec2 xy,float h){
  float z=float(65*level)+clamp(.5*h-.5,0.,31.);
  return feedback*textureLod(floors,vec3(xy/128.,(z+.5)/260.),0.).rgb;
}
void main(){
  ivec3 id=ivec3(gl_GlobalInvocationID);
  ivec2 xy=gridMin+4*id.xy+2;
  ivec3 slot=ivec3((xy>>2)&31,id.z);
  float floorZ=floorAt(vec2(xy));
  float height=floorZ+float(8*id.z+4);
  vec3 dc=vec3(0),l1=vec3(0);
  float sky=0.;
  // Icosahedron vertices: twelve equal solid angles whose second moment is
  // exactly I/3, so the mean and first moment give unbiased L0 and L1. The
  // upper six span the canopy above a floor receiver, the lower six the soil.
  for(int i=0;i<12;++i){
    float z=i==0?1.:i==11?-1.:i<6?.4472136:-.4472136;
    float a=6.2831853*float(i)/5.+(i<6?0.:.6283185);
    vec3 dir=i==0||i==11?vec3(0,0,z):vec3(.8944272*cos(a),.8944272*sin(a),z);
    vec3 radiance=vec3(0);
    float through=1.;
    for(int step=0;step<4;++step){
      float ds=4.*exp2(float(step)),reach=1.5*ds-4.;
      // Donors beyond the chart repeat its edge column. Wrapping would read
      // the opposite edge, and treating them as empty would darken receivers
      // near the border where the sampler hands over to the coarser level.
      vec2 at=clamp(vec2(xy)+dir.xy*reach/cellSize,vec2(gridMin)+2.,vec2(gridMin)+126.);
      float h=height+dir.z*reach-floorAt(at);
      if(h>=64.) break;
      if(h<0.){
        // The ray reaches the floor. Litter, moss and the unsplatted ferns
        // below the first probe return the sun flecks, skylight and bounce
        // that reach it, mostly onto trunks and undersides.
        vec4 ground=probe(at,4.);
        radiance+=through*vec3(.11,.17,.07)*(sunPower*ground.b+skyPower*ground.a+settled(at,0.));
        through=0.;
        break;
      }
      vec4 donor=probe(at,h);
      float opacity=1.-exp(-donor.r*ds);
      vec3 dye=mix(vec3(.19,.38,.09),vec3(.36,.49,.16),donor.g/max(1e-5,donor.r));
      radiance+=through*opacity*dye*(skyPower*donor.a+sunPower*donor.b+settled(at,h));
      through*=1.-opacity;
    }
    dc+=radiance/12.;
    // E(n)/pi = L0 + 2 mean(L w).n for a linear radiance field.
    l1+=dir*(2./12.)*dot(radiance,vec3(.2126,.7152,.0722));
    sky+=max(dir.z,0.)*through;
  }
  vec4 direct=texelFetch(probes,slot+ivec3(0,0,8*level),0);
  // Sky visibility is the cosine-weighted share of upper rays that escape
  // the same leaves that emit the bounce, so neither term double counts.
  imageStore(lightField,slot,vec4(dc,direct.b));
  imageStore(lightField,slot+ivec3(0,0,8),vec4(l1,sky/3.236068));
}
)GLSL";

// Reconstruct both coefficients throughout the full voxel lattice. A separate
// dispatch lets adjacent work groups share all the expensive donor integrals.
inline const std::string resolveSource = grid + R"GLSL(
layout(binding=0) uniform sampler3D gathered;
layout(rgba16f,binding=1) uniform writeonly image3D lightField;
void main(){
  ivec3 id=ivec3(gl_GlobalInvocationID);
  ivec2 xy=gridMin+id.xy;
  vec2 uv=clamp(vec2(xy)+.5,vec2(gridMin)+2.,vec2(gridMin)+126.)/128.;
  float z=clamp((float(id.z)+.5)/4.,.5,7.5)/16.;
  imageStore(lightField,lightID(xy,id.z),textureLod(gathered,vec3(uv,z),0.));
  imageStore(lightField,lightID(xy,id.z+32),textureLod(gathered,vec3(uv,z+.5),0.));
}
)GLSL";

class PlanetCanopyVolume {
  std::unique_ptr<Program> clear =
      buildProgram("forest-clear.comp", clearSource);
  std::unique_ptr<Program> editedClear;
  std::unique_ptr<Program> splat =
      buildProgram("forest-splat.comp", splatSource);
  std::unique_ptr<Program> inject =
      buildProgram("forest-inject.comp", injectSource);
  std::unique_ptr<Program> gather =
      buildProgram("forest-gather.comp", gatherSource);
  std::unique_ptr<Program> resolve =
      buildProgram("forest-resolve.comp", resolveSource);
  GLuint density = 0, atomicView = 0, light = 0, probes = 0, gathered = 0,
         timer[2]{};
  std::unique_ptr<crown::Species> species;
  std::unique_ptr<crown::Tiles> tiles;
  Bindings state;
  Axis anchor{};
  unsigned tick = 0;
  bool valid = false, filled = false;
  const bool profile = std::getenv("OUTCROP_BIOSPHERE_PROFILE") != nullptr;
  static GLuint texture3D(GLenum format, int width, int layers) {
    GLuint name;
    glCreateTextures(GL_TEXTURE_3D, 1, &name);
    glTextureStorage3D(name, 1, format, width, width, layers);
    for (auto key : {GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER})
      glTextureParameteri(name, key, GL_LINEAR);
    glTextureParameteri(name, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
    return name;
  }
  static void image(int slot, GLuint tex, GLenum access, GLenum format) {
    glBindImageTexture(slot, tex, 0, GL_TRUE, 0, access, format);
  }
  static void setSlab(Program &p, Slab s) {
    glUniform4i(p.loc("slab"), s.x, s.y, s.w, s.h);
  }

public:
  // 8 MiB density + 32 MiB SH, 0.5 MiB floor slices, 0.375 MiB probes.
  // The R32UI view shares density storage with the normalized sampler.
  PlanetCanopyVolume() {
    if (hiz::flag("OUTCROP_VOXEL_CROWNS")) {
      species = std::make_unique<crown::Species>();
      tiles = std::make_unique<crown::Tiles>();
      state.tileArena = tiles->arena();
      state.tileTable = tiles->table();
    }
    density = texture3D(GL_RGBA8, 128, 128);
    glGenTextures(1, &atomicView);
    glTextureView(atomicView, GL_TEXTURE_3D, density, GL_R32UI, 0, 1, 0, 1);
    light = texture3D(GL_RGBA16F, 128, 260);
    probes = texture3D(GL_RGBA16F, 32, 32);
    gathered = texture3D(GL_RGBA16F, 32, 16);
    // Gathering feeds back the resolved field, so it must never read the
    // undefined contents of fresh storage.
    const float zero[4]{};
    for (GLuint t : {light, probes, gathered})
      glClearTexImage(t, 0, GL_RGBA, GL_FLOAT, zero);
    if (profile)
      glGenQueries(2, timer);
  }
  // Owns raw GL names: a copy would delete them twice.
  PlanetCanopyVolume(const PlanetCanopyVolume &) = delete;
  PlanetCanopyVolume &operator=(const PlanetCanopyVolume &) = delete;
  ~PlanetCanopyVolume() {
    GLuint names[] = {density, atomicView, light, probes, gathered};
    glDeleteTextures(5, names);
    if (profile)
      glDeleteQueries(2, timer);
  }
  bool hasBricks() const { return bool(species); }
  void bindBricks(Program &p) const {
    if (species)
      species->bind(p);
  }
  const Bindings &bindings() const { return state; }
  void suspend() {
    valid = false;
    state.atlas = 0;
  }
  template <class Surface, class VisitNurseries>
  void update(const RenderFrame &frame, const SkyProbeBindings &sky,
              const Surface &surface, VisitNurseries visitNurseries,
              V3 clearCenter, float clearRadius,
              const GenesisChanges &changes) {
    Axis radial = normalized(frame.eyeD);
    bool reset = !valid || inner(radial, anchor) < radius * .99995;
    if (reset) {
      anchor = radial * double(radius);
      state.axes[2] = radial.render();
      state.axes[0] = unit(cross(
          state.axes[2], std::abs(radial.z) < .9 ? V3{0, 0, 1} : V3{1, 0, 0}));
      state.axes[1] = cross(state.axes[2], state.axes[0]);
    }
    Axis offset = frame.eyeD - anchor;
    state.eye = {float(inner(offset, axis(state.axes[0]))),
                 float(inner(offset, axis(state.axes[1]))),
                 float(inner(offset, axis(state.axes[2])))};
    // Within a chart epoch the eye moves at most 6 km from the anchor. The
    // outer clipmap extends another 12 km from a former eye position.
    bool chartEdited = changes.intersects(normalized(anchor), 18000.);
    if (profile)
      glQueryCounter(timer[0], GL_TIMESTAMP);
    for (int l = 0; l < 4; ++l) {
      if (!reset && !chartEdited && l && (tick & 3u) != unsigned(l))
        continue;
      int cell = 2 << (2 * l);
      // Batch strips in multiples of the four-cell probe spacing. Sampling
      // fades to the parent inside the eight-cell guard at either edge.
      // The outer square must fit within the 12 km giant-tree nursery at
      // its corners, including the displacement to the snapped centre.
      const int batch = l == 3 ? 4 : 16;
      int x = batch * int(std::round(state.eye.x / (batch * cell))) - 64;
      int y = batch * int(std::round(state.eye.y / (batch * cell))) - 64;
      auto &old = state.origin[l];
      auto strips = entering(x, y, old[0], old[1], reset);
      old = {x, y};
      auto setup = [&](Program &p) {
        p.use();
        p.set("level", l);
        p.set("cellSize", float(cell));
        glUniform2i(p.loc("gridMin"), x, y);
      };
      auto chart = [&](Program &p) {
        p.set("east", state.axes[0]);
        p.set("north", state.axes[1]);
        p.set("up", state.axes[2]);
        glUniform3d(p.loc("anchor"), anchor.x, anchor.y, anchor.z);
      };
      std::vector<Slab> dirty;
      if (!reset && chartEdited)
        for (const auto &change : changes) {
          if (!change.intersects(normalized(anchor), 18000.))
            continue;
          Axis offsetM = change.centre * double(radius) - anchor;
          double cx = inner(offsetM, axis(state.axes[0])),
                 cy = inner(offsetM, axis(state.axes[1]));
          // Include the crown overhang and the slope stencil used by
          // recruitment.
          double reach = change.radiusM + 104.;
          int left = int(std::floor((cx - reach) / cell)),
              right = int(std::ceil((cx + reach) / cell));
          int top = int(std::floor((cy - reach) / cell)),
              bottom = int(std::ceil((cy + reach) / cell));
          if (l == 3 && tiles)
            tiles->invalidate(left, top, right, bottom);
          left = std::max(x, left);
          right = std::min(x + side, right);
          top = std::max(y, top);
          bottom = std::min(y + side, bottom);
          if (left < right && top < bottom)
            dirty.push_back({left, top, right - left, bottom - top});
        }
      auto refresh = [&](Slab s) {
        if (!s.w || !s.h)
          return;
        if (surface.field().hasOutposts() && !editedClear)
          editedClear = buildProgram("forest-clear-outpost.comp",
                                     canopyClearSource(true));
        Program &floor = surface.field().hasOutposts() ? *editedClear : *clear;
        setup(floor);
        chart(floor);
        setSlab(floor, s);
        surface.bindTerrainField(floor);
        image(0, atomicView, GL_WRITE_ONLY, GL_R32UI);
        image(1, light, GL_WRITE_ONLY, GL_RGBA16F);
        glDispatchCompute((s.w + 7) / 8, (s.h + 7) / 8, 1);
        glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
        setup(*splat);
        bindBricks(*splat);
        chart(*splat);
        setSlab(*splat, s);
        V3 center = offset.render() + clearCenter;
        splat->set("clearing", center.x, center.y, center.z, clearRadius);
        image(0, atomicView, GL_READ_WRITE, GL_R32UI);
        image(1, light, GL_READ_ONLY, GL_RGBA16F);
        // Cull nursery work by a spherical cap enclosing the entire slab,
        // including overhanging crowns. This bound is independent of the
        // viewing frustum and crosses cube-face seams.
        Axis middle = anchor + axis(state.axes[0]) * ((s.x + .5 * s.w) * cell) +
                      axis(state.axes[1]) * ((s.y + .5 * s.h) * cell);
        // 64 m covers the widest tree. At the outermost chart corner the
        // altitude and curvature corrections can displace its root by 40 m.
        double reach = 1.01 * .5 * cell * std::hypot(s.w, s.h) + 104.;
        visitNurseries(
            l, middle, reach,
            [&](GLuint buffer, int mask, auto rect, int ring, int face) {
              splat->set("ring", ring);
              splat->set("face", face);
              glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buffer);
              splat->set("mask", mask);
              glUniform4i(splat->loc("nurseryWindow"), rect.x, rect.y, rect.w,
                          rect.h);
              int plantsPerGroup = l == 0 ? 1 : 8;
              glDispatchCompute((rect.w + plantsPerGroup - 1) / plantsPerGroup,
                                (rect.h + plantsPerGroup - 1) / plantsPerGroup, 1);
              glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
            });
        glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                        GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
      };
      for (Slab s : strips)
        refresh(s);
      for (Slab s : dirty)
        refresh(s);
      if (l == 3 && tiles && (strips[0].w || strips[1].h || !dirty.empty()))
        tiles->update(density, x, y, reset);
      setup(*inject);
      V3 sun{dot(frame.sun, state.axes[0]), dot(frame.sun, state.axes[1]),
             dot(frame.sun, state.axes[2])};
      inject->set("sunDir", sun);
      // Match the luminance of sunColorAt and the mean sky the shaders apply.
      const V3 luma{.2126f, .7152f, .0722f};
      float noon = std::clamp((sun.z + .01f) / .28f, 0.f, 1.f);
      noon *= noon * (3.f - 2.f * noon);
      V3 tint = V3{.94f, .50f, .29f} * (1.f - noon) + V3{1.22f, 1.12f, .96f} * noon;
      float sunPower = std::max(sun.z, 0.f) *
                       dot(V3{tint.x * sky.sunTransmittance.x, tint.y * sky.sunTransmittance.y,
                              tint.z * sky.sunTransmittance.z}, luma);
      float skyPower = dot((sky.zenithColor + sky.horizonColor) * .5f, luma);
      glBindTextureUnit(0, density);
      glBindTextureUnit(1, light);
      image(0, probes, GL_WRITE_ONLY, GL_RGBA16F);
      glDispatchCompute(4, 4, 8);
      glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
      setup(*gather);
      gather->set("sunPower", sunPower);
      gather->set("skyPower", skyPower);
      gather->set("feedback", reset ? 0.f : 1.f);
      glBindTextureUnit(1, light);
      glBindTextureUnit(0, probes);
      image(1, gathered, GL_WRITE_ONLY, GL_RGBA16F);
      glDispatchCompute(4, 4, 8);
      glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                      GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
      setup(*resolve);
      glBindTextureUnit(0, gathered);
      image(1, light, GL_WRITE_ONLY, GL_RGBA16F);
      glDispatchCompute(16, 16, 32);
      glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT |
                      GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    }
    valid = true;
    state.atlas = light;
    ++tick;
    if (profile) {
      glQueryCounter(timer[1], GL_TIMESTAMP);
      filled = reset;
    }
  }
  void report() const {
    if (profile && valid) {
      GLuint64 a, b;
      glGetQueryObjectui64v(timer[0], GL_QUERY_RESULT, &a);
      glGetQueryObjectui64v(timer[1], GL_QUERY_RESULT, &b);
      std::fprintf(stderr, "forest volume GPU %.4f ms%s\n", (b - a) * 1e-6,
                   filled ? " (fill)" : "");
    }
  }
};
} // namespace planet::canopy
