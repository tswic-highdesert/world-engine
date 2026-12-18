#pragma once
#include <cstring>

namespace planet {
// Gather the coastal carrier on a cell-centred patch around the listener.
// Each slot owns its coordinates and clock until the GPU signals completion.
class CoastalProbes {
  static constexpr int side = 64;
  using Pixel = std::array<float, 8>;
  using Patch = std::array<Pixel, side * side>;
  struct Stamp {
    int x = 0, z = 0;
    unsigned epoch = 0;
    double time = -1e30;
  };
  struct Slot {
    Stamp stamp;
    GLsync fence = nullptr;
    GLuint buffer = 0;
    const void *mapped = nullptr;
    ~Slot() {
      if (fence)
        glDeleteSync(fence);
      glDeleteBuffers(1, &buffer);
    }
  };
  std::array<Slot, 3> slots{};
  Stamp latest;
  Patch data{};
  unsigned epoch = 1;
  Program gather{R"GLSL(#version 460 core
    layout(local_size_x=8,local_size_y=8) in;
    layout(binding=0) uniform sampler2D stageMap;
    layout(binding=1) uniform sampler2D motionMap;
    layout(binding=2) uniform sampler2D surfaceMap;
    layout(binding=3) uniform sampler2D shapeMap;
    layout(std430,binding=0) writeonly buffer Samples {vec4 cells[];};
    uniform ivec2 origin,corner;
    uniform float plane;
    uniform bool hydraulicOnly;
    void main(){
      ivec2 p=ivec2(gl_GlobalInvocationID.xy), at=origin+p;
      vec2 uv=(vec2(at)+.5)/512.;
      vec4 flow=texelFetch(surfaceMap,(at+corner)&511,0);
      float wet=texelFetch(shapeMap,(at+corner)&511,0).a;
      float rim=1.-smoothstep(.80,.985,2.*max(abs(uv.x-.5),abs(uv.y-.5)));
      int index=2*(p.x+64*p.y);
      if(hydraulicOnly) {
        float depth=plane-texelFetch(stageMap,(at+corner)&511,0).r;
        float weight=(1.-smoothstep(12.,35.,depth))*smoothstep(0.,.8,wet)*rim;
        cells[index]=vec4(flow.r,flow.gb,weight);
        cells[index+1]=vec4(1,0,0,0);
        return;
      }
      vec4 wave=textureLod(stageMap,uv,0.), bed=textureLod(motionMap,uv,0.);
      float trust=(1.-smoothstep(6.,9.,bed.a))*smoothstep(0.,.8,wet);
      float weight=(1.-smoothstep(18.,25.,bed.a))*rim;
      cells[index]=vec4(wave.r+trust*(flow.r+plane-wave.g),flow.gb,weight);
      cells[index+1]=vec4(trust,0,0,0);
    }
  )GLSL"};

public:
  CoastalProbes() {
    constexpr GLbitfield read =
        GL_MAP_READ_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
    for (auto &s : slots) {
      glCreateBuffers(1, &s.buffer);
      glNamedBufferStorage(s.buffer, sizeof(Patch), nullptr,
                           read | GL_CLIENT_STORAGE_BIT);
      s.mapped = glMapNamedBufferRange(s.buffer, 0, sizeof(Patch), read);
      if (!s.mapped)
        throw std::runtime_error("Cannot map the coastal probe buffer");
    }
  }
  CoastalProbes(const CoastalProbes &) = delete;
  CoastalProbes &operator=(const CoastalProbes &) = delete;
  void invalidate() {
    ++epoch;
    latest = {};
  }
  void update(int x, int z, int cornerX, int cornerZ, float plane, double time,
              std::array<GLuint, 4> textures, bool hydraulicOnly = false) {
    Slot *free = nullptr;
    for (auto &s : slots) {
      if (s.fence) {
        GLenum status = glClientWaitSync(s.fence, 0, 0);
        if (status != GL_ALREADY_SIGNALED && status != GL_CONDITION_SATISFIED)
          continue;
        glDeleteSync(s.fence);
        s.fence = nullptr;
        if (s.stamp.epoch == epoch && s.stamp.time >= latest.time) {
          std::memcpy(data.data(), s.mapped, sizeof(data));
          latest = s.stamp;
        }
      }
      free = &s;
    }
    if (!free)
      return;
    free->stamp = {x - side / 2, z - side / 2, epoch, time};
    gather.use();
    glUniform2i(gather.loc("origin"), free->stamp.x, free->stamp.z);
    glUniform2i(gather.loc("corner"), cornerX, cornerZ);
    gather.set("plane", plane);
    gather.set("hydraulicOnly", int(hydraulicOnly));
    for (unsigned i = 0; i < textures.size(); ++i)
      glBindTextureUnit(i, textures[i]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, free->buffer);
    glDispatchCompute(side / 8, side / 8, 1);
    glMemoryBarrier(GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT);
    free->fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
  }
  bool sample(double x, double z, double time, double cell, Axis up, Axis east,
              Axis north, double &height, Axis &normal, Axis &velocity) const {
    x -= latest.x + .5;
    z -= latest.z + .5;
    double age = time - latest.time;
    if (latest.epoch != epoch || age < -.00001 || age >= .1 || x < 0 || z < 0 ||
        x >= side - 1 || z >= side - 1)
      return false;
    int i = int(z) * side + int(x);
    double fx = x - int(x), fz = z - int(z);
    auto interp = [&](int c, double u, double v) {
      return (1 - v) * ((1 - u) * data[i][c] + u * data[i + 1][c]) +
             v * ((1 - u) * data[i + side][c] + u * data[i + side + 1][c]);
    };
    double w = interp(3, fx, fz) * (1. - geology::ease(.033f, .1f, float(age)));
    if (w <= 0)
      return false;
    double dx = (interp(0, 1, fz) - interp(0, 0, fz)) / cell;
    double dz = (interp(0, fx, 1) - interp(0, fx, 0)) / cell;
    height += (interp(0, fx, fz) - height) * w;
    normal = normalized(normal * (1 - w) +
                        normalized(up - east * dx - north * dz) * w);
    double flowWeight = w * interp(4, fx, fz);
    velocity =
        velocity * (1 - flowWeight) +
        (east * interp(1, fx, fz) + north * interp(2, fx, fz)) * flowWeight;
    return true;
  }
};
} // namespace planet
