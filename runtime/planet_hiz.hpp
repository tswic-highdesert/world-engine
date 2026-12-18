#pragma once
#include "planet_surface_shaders.hpp"

namespace planet::hiz {
// Compile the scalar projection bounds for both the CPU oracle and GLSL.
// For an interval wholly to one side of the optical axis, its outside edge
// uses the near denominator and its inside edge uses the far denominator.
#define HIZ_FORMULAS(FN)                                                       \
  FN float lowerEdge(float clip, float pad, float w, float r) {                \
    float edge = clip - pad;                                                   \
    return edge / (edge < 0 ? w - r : w + r);                                  \
  }                                                                            \
  FN float upperEdge(float clip, float pad, float w, float r) {                \
    float edge = clip + pad;                                                   \
    return edge / (edge > 0 ? w - r : w + r);                                  \
  }                                                                            \
  FN bool canProject(float w, float r, float nearZ) { return w - r > nearZ; }  \
  FN bool hidden(float nearest, float minimumDepth) {                          \
    return nearest * 1.0001 + 0.00000001 < minimumDepth;                       \
  }                                                                            \
  FN float crownPixels(float height, float focalPixels, float z) {             \
    return height * focalPixels / (z > 0.001 ? z : 0.001);                     \
  }                                                                            \
  FN int edgeEnd(int cell, int outputSize, int inputSize) {                    \
    return cell + 1 == outputSize ? inputSize : 2 * cell + 2;                  \
  }
#define HIZ_STRING_INNER(x) #x
#define HIZ_STRING(x) HIZ_STRING_INNER(x)
inline namespace math {
HIZ_FORMULAS(inline)
}
inline const std::string formulas = HIZ_STRING(HIZ_FORMULAS());
#undef HIZ_STRING
#undef HIZ_STRING_INNER
#undef HIZ_FORMULAS

inline Matrix viewProj(const RenderFrame &f) {
  auto r = f.right, u = f.up, d = f.forward;
  Matrix rotation{
      {r.x, u.x, -d.x, 0, r.y, u.y, -d.y, 0, r.z, u.z, -d.z, 0, 0, 0, 0, 1}};
  return sceneProjection(f) * rotation;
}
inline bool cameraContinuous(const RenderFrame &old, const RenderFrame &now,
                             bool cut, bool sameSize) {
  Axis d = now.eyeD - old.eyeD;
  return sameSize && !cut && !now.historyReset && old.reversedZ &&
         now.reversedZ && dot(old.forward, now.forward) > .65f &&
         dot(old.up, now.up) > .65f && inner(d, d) < 512. * 512.;
}
inline const std::string testGLSL = formulas + R"GLSL(
layout(binding=30) uniform sampler2D hizDepth;
uniform mat4 hizVP;
uniform vec2 hizRowLength;
uniform vec3 hizEyeDelta;
uniform float hizNear;
uniform bool hizValid;
bool hizOccluded(vec3 center,float radius,bool sourceDepth) {
  vec4 c=hizVP*vec4(center+hizEyeDelta,1.);
  if(!canProject(c.w,radius,hizNear)) return false;
  vec2 pad=radius*hizRowLength;
  vec2 lo=vec2(lowerEdge(c.x,pad.x,c.w,radius),lowerEdge(c.y,pad.y,c.w,radius));
  vec2 hi=vec2(upperEdge(c.x,pad.x,c.w,radius),upperEdge(c.y,pad.y,c.w,radius));
  if(any(lessThan(lo,vec2(-1))) || any(greaterThan(hi,vec2(1)))) return false;
  ivec2 size=textureSize(hizDepth,0);
  // Include a guard pixel for rasterization and eye-relative rounding.
  ivec2 a=ivec2(floor((.5*lo+.5)*size))-1, b=ivec2(floor((.5*hi+.5)*size))+1;
  if(any(lessThan(a,ivec2(0))) || any(greaterThanEqual(b,size))) return false;
  // Integer ancestry matches the reduction's extra final child on odd axes.
  ivec2 span=b-a;
  float nearest=hizNear/(c.w-radius);
  if(sourceDepth) {
    // Cliff rescue must precede the GL_EQUAL color pass. Reduce only the
    // candidate's current-frame pixels here. Large rectangles fail open.
    if(max(span.x,span.y)>=16) return false;
    for(int y=a.y;y<=b.y;++y) for(int x=a.x;x<=b.x;++x)
      if(!hidden(nearest,texelFetch(hizDepth,ivec2(x,y),0).r)) return false;
    return true;
  }
  // Start one level finer than a 2x2 footprint and coarsen until the
  // rectangle covers at most 4x4 texels. Reject on the first visible texel.
  int top=textureQueryLevels(hizDepth)-1;
  int level=min(top,max(0,findMSB(max(1,max(span.x,span.y)))-1));
  ivec2 t0,t1;
  for(;;) {
    ivec2 last=textureSize(hizDepth,level)-1;
    t0=min(a>>level,last); t1=min(b>>level,last);
    if(all(lessThanEqual(t1-t0,ivec2(3))) || level>=top) break;
    ++level;
  }
  for(int y=t0.y;y<=t1.y;++y) for(int x=t0.x;x<=t1.x;++x)
    if(!hidden(nearest,texelFetch(hizDepth,ivec2(x,y),level).r)) return false;
  return true;
}
bool hizOccluded(vec3 center,float radius) {
  return hizOccluded(center,radius,false);
}
)GLSL";

inline const std::string reduceSource =
    "#version 460 core\n" + formulas + R"GLSL(
layout(local_size_x=16,local_size_y=16) in;
layout(binding=0) uniform sampler2D source;
layout(r32f,binding=0) writeonly uniform image2D dst;
uniform int sourceLevel;
void main() {
  ivec2 p=ivec2(gl_GlobalInvocationID.xy), size=imageSize(dst);
  if(any(greaterThanEqual(p,size))) return;
  float d;
  if(sourceLevel<0) d=texelFetch(source,p,0).r;
  else {
    ivec2 src=textureSize(source,sourceLevel);
    ivec2 end=ivec2(edgeEnd(p.x,size.x,src.x),edgeEnd(p.y,size.y,src.y));
    d=1.;
    for(int y=2*p.y;y<end.y;++y) for(int x=2*p.x;x<end.x;++x)
      d=min(d,texelFetch(source,ivec2(x,y),sourceLevel).r);
  }
  imageStore(dst,p,vec4(d));
}
)GLSL";

inline const std::string rescueGLSL = R"GLSL(
layout(std430,binding=8) buffer RescueQueue {
  uint groupsX,groupsY,groupsZ,rescueCount,rescued,farCrowns,visibleTrees,
       visibleGround,culledGround;
  uint rescueRoots[];
};
uniform bool countStats;
void deferCandidate(uint id) {
  uint dest=atomicAdd(rescueCount,1u);
  rescueRoots[dest]=id;
  if((dest&63u)==0u) atomicAdd(groupsX,1u);
}
)GLSL";

class RescueList {
  GLuint buffer = 0, command = 0;
  unsigned capacity = 0;

public:
  struct Header {
    GLuint groups[3] = {0, 1, 1}, culled = 0, rescued = 0, farCrowns = 0,
           visibleTrees = 0, visibleGround = 0, culledGround = 0;
  };
  static_assert(sizeof(Header) == 9 * sizeof(GLuint));
  RescueList() {
    glCreateBuffers(1, &buffer);
    glCreateBuffers(1, &command);
    glNamedBufferStorage(command, 3 * sizeof(GLuint), nullptr, 0);
  }
  RescueList(const RescueList &) = delete;
  ~RescueList() {
    glDeleteBuffers(1, &buffer);
    glDeleteBuffers(1, &command);
  }
  void reset(unsigned candidates) {
    unsigned words = candidates + sizeof(Header) / sizeof(GLuint);
    if (words > capacity) {
      capacity = (words + 4095u) & ~4095u;
      glNamedBufferData(buffer, GLsizeiptr(capacity) * sizeof(GLuint), nullptr,
                        GL_DYNAMIC_COPY);
    }
    Header header;
    glNamedBufferSubData(buffer, 0, sizeof(header), &header);
    bind();
  }
  void bind() const { glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 8, buffer); }
  void dispatch() const {
    // Keep the indirect command separate from the SSBO the rescue shader
    // writes. On NVIDIA dispatching directly from the counter's cache line
    // can execute zero groups even with a command barrier.
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT |
                    GL_SHADER_STORAGE_BARRIER_BIT);
    glCopyNamedBufferSubData(buffer, command, 0, 0, 3 * sizeof(GLuint));
    bind();
    glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, command);
    glDispatchComputeIndirect(0);
    glMemoryBarrier(GL_COMMAND_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT |
                    GL_BUFFER_UPDATE_BARRIER_BIT);
  }
  Header counts() const {
    Header header;
    glGetNamedBufferSubData(buffer, 0, sizeof(header), &header);
    return header;
  }
};

inline bool flag(const char *name) {
  auto value = std::getenv(name);
  return value && std::string_view(value) == "1";
}
class Pyramid {
  std::unique_ptr<Program> reduce =
      buildProgram("planet-hiz.comp", reduceSource);
  GLuint texture = 0, queries[2]{};
  int width = 0, height = 0, levels = 0;
  RenderFrame previous;
  Matrix previousVP{};
  bool valid = false, built = false;

public:
  const bool enabled, stats = flag("OUTCROP_HIZ_STATS");
  explicit Pyramid(bool useDepth = !flag("OUTCROP_HIZ_DISABLE"))
      : enabled(useDepth) {
    if (stats)
      glGenQueries(2, queries);
  }
  Pyramid(const Pyramid &) = delete;
  ~Pyramid() {
    glDeleteTextures(1, &texture);
    glDeleteQueries(2, queries);
  }
  bool ready() const { return valid; }
  bool builtThisFrame() const { return built; }
  GLuint textureId() const { return texture; }
  void begin(const RenderFrame &f, int w, int h, bool cut) {
    valid =
        built && cameraContinuous(previous, f, cut, w == width && h == height);
    built = false;
    if (!enabled || (w == width && h == height))
      return;
    width = w;
    height = h;
    levels = 1;
    for (int n = std::max(w, h); n > 1; n /= 2)
      ++levels;
    glDeleteTextures(1, &texture);
    glCreateTextures(GL_TEXTURE_2D, 1, &texture);
    glTextureStorage2D(texture, levels, GL_R32F, w, h);
    glTextureParameteri(texture, GL_TEXTURE_MIN_FILTER,
                        GL_NEAREST_MIPMAP_NEAREST);
    glTextureParameteri(texture, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  }
  void bind(Program &p, const RenderFrame &f) const {
    p.set("hizValid", int(valid));
    if (!valid)
      return;
    bindCamera(p, texture, previousVP, (f.eyeD - previous.eyeD).render(),
               previous.nearZ);
  }
  static void bindCamera(Program &p, GLuint depth, const Matrix &vp, V3 delta,
                         float nearZ) {
    glBindTextureUnit(30, depth);
    p.set("hizVP", vp);
    p.set("hizEyeDelta", delta);
    const auto &m = vp.e;
    p.set("hizRowLength", std::hypot(m[0], m[4], m[8]),
          std::hypot(m[1], m[5], m[9]));
    p.set("hizNear", nearZ);
  }
  // All previous-frame reads have been submitted. Reuse the same 10.55 MiB
  // allocation for current-frame rescue and the next frame's prediction.
  void build(const RenderFrame &frame, GLuint depth) {
    if (stats)
      glQueryCounter(queries[0], GL_TIMESTAMP);
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    reduce->use();
    glBindTextureUnit(0, depth);
    for (int level = 0; level < levels; ++level) {
      if (level == 1)
        glBindTextureUnit(0, texture);
      reduce->set("sourceLevel", level - 1);
      glBindImageTexture(0, texture, level, GL_FALSE, 0, GL_WRITE_ONLY,
                         GL_R32F);
      glDispatchCompute((std::max(1, width >> level) + 15) / 16,
                        (std::max(1, height >> level) + 15) / 16, 1);
      glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
    }
    if (stats)
      glQueryCounter(queries[1], GL_TIMESTAMP);
    previous = frame;
    previousVP = viewProj(frame);
    valid = true;
    built = true;
  }
  double milliseconds() const {
    GLuint64 a, b;
    glGetQueryObjectui64v(queries[0], GL_QUERY_RESULT, &a);
    glGetQueryObjectui64v(queries[1], GL_QUERY_RESULT, &b);
    return (b - a) * 1.e-6;
  }
};
} // namespace planet::hiz
