#pragma once
#include "voxel_crown.hpp"

namespace planet::crown {
// The outer forest clipmap already bins all resident trees, even behind the
// camera. Copy completed 1 km tiles to standalone pages while their density
// is hot. Consumers address these pages without any plant references.
inline const std::string packSource = R"GLSL(#version 460 core
layout(local_size_x=8,local_size_y=8) in;
layout(binding=0) uniform sampler3D densityMap;
layout(std430,binding=15) writeonly buffer TilePages {uint voxels[];};
layout(std430,binding=16) readonly buffer TileJobs {ivec4 jobs[];};
void main(){
  ivec4 job=jobs[gl_WorkGroupID.x];
  ivec2 k=ivec2(gl_LocalInvocationID.xy), cell=(job.xy*8+k)&127;
  int column=job.z*2048+k.y*8+k.x;
  float highest=0.,sum=0.,tint=0.;
  vec4 last=vec4(0.);
  for(int z=0;z<32;++z){
    vec4 v=texelFetch(densityMap,ivec3(cell,96+z),0);
    if(v.a>0.) highest=float(z+1)/32.;
    sum+=v.r;
    tint+=v.r*v.b;
    if(z==30) last=v;
    if(z<30) voxels[column+z*64]=packUnorm4x8(v);
    if(z==31) voxels[column+30*64]=packUnorm4x8(max(v,last));
  }
  // Coalesce the two highest layers and reserve the last word for a
  // vertical ray through this column (top height, opacity, pigment).
  voxels[column+31*64]=packUnorm4x8(vec4(highest,1.-exp(-sum),tint/max(sum,.00001),1.));
}
)GLSL";
class Tiles {
  PageCache cache;
  GLuint buffer[3]{};
  std::unique_ptr<Program> pack =
      buildProgram("crown-tile-pack.comp", packSource);

public:
  Tiles() {
    glCreateBuffers(3, buffer);
    glNamedBufferStorage(buffer[0], PageCache::budget, nullptr, 0);
  }
  Tiles(const Tiles &) = delete;
  ~Tiles() { glDeleteBuffers(3, buffer); }
  GLuint arena() const { return buffer[0]; }
  GLuint table() const { return buffer[1]; }
  void invalidate(int x, int y, int right, int bottom) {
    cache.invalidate([&](uint64_t key) {
      int tx = int32_t(key >> 32) * 8, ty = int32_t(key) * 8;
      return tx < right && tx + 8 > x && ty < bottom && ty + 8 > y;
    });
  }
  void update(GLuint density, int x, int y, bool reset) {
    if (reset)
      cache.reset();
    std::array<int, 256> map;
    map.fill(-1);
    std::vector<std::array<int, 4>> jobs;
    // Only completely populated tiles can enter the directory. Their
    // contents stay valid throughout a chart epoch.
    int firstX = int(std::ceil(x / 8.)), firstY = int(std::ceil(y / 8.));
    for (int ty = firstY; ty * 8 + 8 <= y + 128; ++ty)
      for (int tx = firstX; tx * 8 + 8 <= x + 128; ++tx) {
        uint64_t key = (uint64_t(uint32_t(tx)) << 32) | uint32_t(ty);
        auto page = cache.touch(key);
        map[(tx & 15) + 16 * (ty & 15)] = page.slot;
        if (page.fresh)
          jobs.push_back({tx, ty, page.slot, 0});
      }
    glNamedBufferData(buffer[1], sizeof(map), map.data(), GL_STREAM_DRAW);
    if (!jobs.empty()) {
      glNamedBufferData(buffer[2], GLsizeiptr(jobs.size() * sizeof(jobs[0])),
                        jobs.data(), GL_STREAM_DRAW);
      pack->use();
      glBindTextureUnit(0, density);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 15, buffer[0]);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 16, buffer[2]);
      glDispatchCompute(GLuint(jobs.size()), 1, 1);
      glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    }
    if (std::getenv("OUTCROP_CANOPY_PROFILE"))
      std::fprintf(stderr,
                   "crown pages %zu resident, %zu uploaded, %u evictions, %d "
                   "arena bytes\n",
                   cache.size(), jobs.size(), cache.evictions,
                   PageCache::budget);
  }
};
} // namespace planet::crown
