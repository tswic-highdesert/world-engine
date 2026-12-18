#pragma once

#include "common.hpp"

#include <cstdint>

// Static grove light probes. World axes keep their order in the GL 3D texture.
namespace canopy_light {
constexpr int nx = 64, ny = 32, nz = 88;
constexpr float cell = 2.f;
constexpr V3 origin{-32, -8, -144};
constexpr int probeCount = nx * ny * nz;

struct Volume {
  std::vector<uint8_t> rgba;
};

inline int index(int x, int y, int z) { return (z * ny + y) * nx + x; }

inline float transmissionDensity(int kind) {
  switch (kind) {
  case 6: // bark, trunks, limbs and logs
  case 7: // exposed wood
    return 1.8f;
  case 8:  // flexible fronds
  case 10: // native cup foliage
  case 59: // tree-fern pinnae
  case 61: // unfolding fern blades
  case 12: // mature fern blades
    return .92f;
  case 13: // dry leaf tissue
    return .65f;
  default:
    return 0.f;
  }
}

// Splat projected triangle area into the cell containing its centroid. Bisect
// long triangles first, so a narrow five-metre limb stays continuous. Area
// weighting makes a heavily tessellated frond cast the same shade as a coarse
// one.
inline void deposit(std::vector<V3> &area, V3 a, V3 b, V3 c, float density) {
  V3 ab = b - a, bc = c - b, ca = a - c;
  float lengths[] = {dot(ab, ab), dot(bc, bc), dot(ca, ca)};
  int side = int(std::max_element(lengths, lengths + 3) - lengths);
  if (lengths[side] > cell * cell) {
    V3 vertices[] = {a, b, c};
    V3 start = vertices[side], end = vertices[(side + 1) % 3],
       other = vertices[(side + 2) % 3];
    V3 middle = (start + end) * .5f;
    deposit(area, start, middle, other, density);
    deposit(area, middle, end, other, density);
    return;
  }
  V3 local = ((a + b + c) * (1.f / 3.f) - origin) * (1.f / cell);
  int x = int(std::floor(local.x)), y = int(std::floor(local.y)),
      z = int(std::floor(local.z));
  if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz)
    return;
  V3 projected = cross(ab, c - a) * (.5f * density / (cell * cell));
  V3 &value = area[index(x, y, z)];
  value.x += std::abs(projected.x);
  value.y += std::abs(projected.y);
  value.z += std::abs(projected.z);
}

struct Incoming {
  V3 direction{};
  float flux = 0.f;
};

// Advect visibility from the open top and sides through horizontal layers.
// An optical depth based on projected surface area attenuates each direction.
// Only two slices of the directional field are resident at any one time.
inline void gatherDirection(const std::vector<V3> &area,
                            std::vector<Incoming> &light, V3 ray) {
  float dx = ray.x / ray.y, dz = ray.z / ray.y;
  int ix = int(std::floor(dx)), iz = int(std::floor(dz));
  float fx = dx - ix, fz = dz - iz;
  V3 distance{std::abs(dx), 1.f, std::abs(dz)};
  std::vector<float> above(nx * nz, 1.f), below(nx * nz);
  auto source = [&](int x, int z) {
    return x < 0 || x >= nx || z < 0 || z >= nz ? 1.f : above[z * nx + x];
  };
  for (int y = ny - 1; y >= 0; --y) {
    for (int z = 0; z < nz; ++z)
      for (int x = 0; x < nx; ++x) {
        int sx = x + ix, sz = z + iz, i = index(x, y, z);
        float near = source(sx, sz) * (1.f - fx) + source(sx + 1, sz) * fx;
        float far =
            source(sx, sz + 1) * (1.f - fx) + source(sx + 1, sz + 1) * fx;
        float incoming = near * (1.f - fz) + far * fz;
        float depth = dot(distance, area[i]);
        float half = depth > 0.f ? std::exp(-.5f * depth) : 1.f;
        float atProbe = incoming * half;
        below[z * nx + x] = atProbe * half;
        // Integrate cosine-weighted skylight over equal-solid-angle directions.
        float contribution = atProbe * ray.y;
        light[i].flux += contribution;
        light[i].direction = light[i].direction + ray * contribution;
      }
    above.swap(below);
  }
}

inline Volume bake(const std::vector<Vertex> &triangles) {
  std::vector<V3> area(probeCount);
  bool any = false;
  for (size_t i = 0; i + 2 < triangles.size(); i += 3) {
    float density = transmissionDensity(int(triangles[i].kind));
    if (density == 0.f)
      continue;
    deposit(area, triangles[i].pos, triangles[i + 1].pos, triangles[i + 2].pos,
            density);
    any = true;
  }
  Volume result{std::vector<uint8_t>(size_t(probeCount) * 4)};
  std::vector<Incoming> light(probeCount);
  float totalWeight = 0.f;
  if (any) {
    constexpr int rings = 3, azimuths = 8;
    for (int ring = 0; ring < rings; ++ring) {
      float y = (ring + .5f) / rings, horizontal = std::sqrt(1.f - y * y);
      for (int j = 0; j < azimuths; ++j) {
        float phi = 6.2831853f * (j + .381966f * ring) / azimuths;
        V3 ray{horizontal * std::cos(phi), y, horizontal * std::sin(phi)};
        gatherDirection(area, light, ray);
        totalWeight += y;
      }
    }
  }
  for (int i = 0; i < probeCount; ++i) {
    float visibility = any ? light[i].flux / totalWeight : 1.f;
    V3 bent =
        any && light[i].flux > 1e-5f ? unit(light[i].direction) : V3{0, 1, 0};
    auto encode = [](float d) {
      return uint8_t(std::lround(128.f + 127.f * std::clamp(d, -1.f, 1.f)));
    };
    result.rgba[4 * i] = encode(bent.x);
    result.rgba[4 * i + 1] = encode(bent.y);
    result.rgba[4 * i + 2] = encode(bent.z);
    result.rgba[4 * i + 3] =
        uint8_t(std::lround(255.f * std::clamp(visibility, 0.f, 1.f)));
  }
  return result;
}

inline constexpr const char *shader = R"GLSL(
uniform sampler3D uCanopyLight;
vec4 localSkylight(vec3 worldPoint) {
  vec3 dims=vec3(textureSize(uCanopyLight,0));
  vec3 grid=(worldPoint-vec3(-32.,-8.,-144.))*.5;
  vec3 edge=min(grid,dims-grid);
  float fade=smoothstep(0.,2.,min(edge.x,min(edge.y,edge.z)));
  if(fade<=0.) return vec4(0.,1.,0.,1.);
  vec4 probe=texture(uCanopyLight,grid/dims);
  vec3 bent=(255.*probe.xyz-128.)/127.;
  return vec4(normalize(mix(vec3(0.,1.,0.),bent,fade)),mix(1.,probe.w,fade));
}
float directionalSkyResponse(vec3 normal, vec3 bent) {
  return clamp(.5+.5*dot(normal,bent),0.,1.);
}
)GLSL";
} // namespace canopy_light
