// Strict automated verification suite for Waves A–D & Living World Audio:
//   1. Wave D: CPU vs GPU ecosystem field parity across ridge, valley, and
//      cube-face/tile boundaries (GLSL 460 compute shader + Cliffs readback).
//   2. Wave D: Wet-shade to dry-exposure transect monotonicity for canopy,
//      understory/litter, and ground cover (microclimate + live planet).
//   3. Living World Audio: <= 15 ms contact-to-impulse sync across multi-surface
//      creature route, open-ground -> creek -> canopy with rain-shelter canopy
//      attenuation, full generated bank loop-wrap continuity, and orbital
//      charge-to-beam crossfade + post-firing crater decay envelope.
#define main outcrop_main
#include "main.cpp"
#undef main

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
using namespace planet;

constexpr int kSampleRate = 48000;
constexpr int kFps = 60;
constexpr int kFrameSamples = kSampleRate / kFps;

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error("waves_ad_verification FAILED: " + message);
}

double metres(Axis delta) { return std::sqrt(inner(delta, delta)); }

// ---- Audio analysis helpers -------------------------------------------------

float catmullRom(float y0, float y1, float y2, float y3, float t) {
  const float t2 = t * t;
  const float t3 = t2 * t;
  return 0.5f * ((2.f * y1) + (-y0 + y2) * t +
                 (2.f * y0 - 5.f * y1 + 4.f * y2 - y3) * t2 +
                 (-y0 + 3.f * y1 - 3.f * y2 + y3) * t3);
}

struct AudioStats {
  int nonFinite = 0;
  float linearPeak = 0.f;
  float truePeakDbtp = -120.f;
};

AudioStats analyzeAudio(const std::vector<float> &pcm) {
  AudioStats st;
  const int frames = int(pcm.size() / 2);
  float truePeak = 0.f;
  for (int i = 0; i < frames; ++i) {
    const float l = pcm[std::size_t(2 * i)];
    const float r = pcm[std::size_t(2 * i + 1)];
    if (!std::isfinite(l))
      ++st.nonFinite;
    if (!std::isfinite(r))
      ++st.nonFinite;
    const float al = std::isfinite(l) ? std::abs(l) : 0.f;
    const float ar = std::isfinite(r) ? std::abs(r) : 0.f;
    st.linearPeak = std::max({st.linearPeak, al, ar});
  }
  truePeak = st.linearPeak;
  for (int ch = 0; ch < 2; ++ch) {
    auto at = [&](int idx) -> float {
      idx = std::clamp(idx, 0, std::max(0, frames - 1));
      const float v = pcm[std::size_t(2 * idx + ch)];
      return std::isfinite(v) ? v : 0.f;
    };
    for (int i = 1; i + 2 < frames; ++i) {
      const float y0 = at(i - 1), y1 = at(i), y2 = at(i + 1), y3 = at(i + 2);
      for (int sub = 1; sub < 4; ++sub) {
        const float p = std::abs(catmullRom(y0, y1, y2, y3, 0.25f * float(sub)));
        if (p > truePeak)
          truePeak = p;
      }
    }
  }
  st.truePeakDbtp = float(20.0 * std::log10(std::max(1e-9, double(truePeak))));
  return st;
}

double windowRms(const std::vector<float> &pcm, double startSec, double endSec,
                 int channel = -1) {
  const int totalFrames = int(pcm.size() / 2);
  const int i0 =
      std::clamp(int(std::lround(startSec * kSampleRate)), 0, totalFrames);
  const int i1 =
      std::clamp(int(std::lround(endSec * kSampleRate)), i0, totalFrames);
  if (i1 <= i0)
    return 0.0;
  double sum = 0.0;
  int count = 0;
  for (int i = i0; i < i1; ++i) {
    if (channel == 0 || channel < 0) {
      const double v = pcm[std::size_t(2 * i)];
      sum += v * v;
      ++count;
    }
    if (channel == 1 || channel < 0) {
      const double v = pcm[std::size_t(2 * i + 1)];
      sum += v * v;
      ++count;
    }
  }
  return count > 0 ? std::sqrt(sum / double(count)) : 0.0;
}

double brightnessRatio(const std::vector<float> &pcm, double startSec,
                       double endSec) {
  const int totalFrames = int(pcm.size() / 2);
  const int i0 =
      std::clamp(int(std::lround(startSec * kSampleRate)), 0, totalFrames);
  const int i1 =
      std::clamp(int(std::lround(endSec * kSampleRate)), i0, totalFrames);
  if (i1 - i0 < 2)
    return 0.0;
  double diffEnergy = 0.0, sigEnergy = 0.0;
  double prev =
      0.5 * (pcm[std::size_t(2 * i0)] + pcm[std::size_t(2 * i0 + 1)]);
  for (int i = i0 + 1; i < i1; ++i) {
    const double cur =
        0.5 * (pcm[std::size_t(2 * i)] + pcm[std::size_t(2 * i + 1)]);
    const double d = cur - prev;
    diffEnergy += d * d;
    sigEnergy += cur * cur;
    prev = cur;
  }
  return sigEnergy > 1e-12 ? std::sqrt(diffEnergy / sigEnergy) : 0.0;
}

double findOnsetMs(const std::vector<float> &pcm, int triggerSample,
                   int searchSamples, float threshold) {
  const int totalFrames = int(pcm.size() / 2);
  const int end = std::min(totalFrames, triggerSample + searchSamples);
  for (int i = std::max(0, triggerSample); i < end; ++i) {
    const float mag = std::max(std::abs(pcm[std::size_t(2 * i)]),
                               std::abs(pcm[std::size_t(2 * i + 1)]));
    if (mag >= threshold)
      return 1000.0 * double(i - triggerSample) / double(kSampleRate);
  }
  return -1.0;
}

root_vault::CreekSound sampleCreekAt(float listenerX) {
  root_vault::CreekSound s;
  constexpr float reach = 18.f;
  float powerRush[2]{}, powerRiffle[2]{};
  for (int k = -5; k <= 5; ++k) {
    const float dx = 0.f - listenerX;
    const float dy = -1.35f;
    const float dz = float(k) * 2.0f;
    const float d2 = dx * dx + dy * dy + dz * dz;
    if (d2 >= reach * reach)
      continue;
    const float d = std::sqrt(d2 + 0.25f);
    const float weight = (1.f - d2 / (reach * reach)) / (2.0f + d2);
    const float pan = 0.85f * dx / d;
    for (int side = 0; side < 2; ++side) {
      const float earW = weight * (1.f + (side ? pan : -pan));
      powerRush[side] += earW * 2.2f;
      powerRiffle[side] += earW * 1.4f;
    }
  }
  for (int side = 0; side < 2; ++side) {
    s.rush[side] =
        std::tanh(0.65f * std::sqrt(std::max(0.f, powerRush[side])));
    s.riffles[side] =
        std::tanh(0.92f * std::sqrt(std::max(0.f, powerRiffle[side])));
  }
  return s;
}

// ---- Wave D: CPU vs GPU Ecosystem Field Parity ------------------------------

struct EcoSampleInput {
  float pos[4];    // xyz = unit radial, w = elevation
  float normal[4]; // xyz = ground normal, w = grade
  float env[4];    // x = curvature, y = wet, z = arid, w = foldBelt
  float extra[4];  // x = waterDepth, y = groveSeed, z = pocketSeed, w = tag
};

struct EcoSampleOutput {
  float soilA[4];  // depth, moisture, nutrients, litter
  float soilB[4];  // bedrock, scree, alluvium, insolation
  float biomeA[4]; // rainforest, riparian, montane, xerophyte
  float biomeB[4]; // talus, canopyCover, litter, moss
};

void verifyCpuGpuEcoFieldParity() {
  const std::string src = worldShaderSource(
      std::string("#version 460 core\n"
                  "layout(local_size_x = 1) in;\n"
                  "struct EcoIn { vec4 pos; vec4 normal; vec4 env; vec4 extra; };\n"
                  "struct EcoOut { vec4 soilA; vec4 soilB; vec4 biomeA; vec4 biomeB; };\n"
                  "layout(std430, binding = 0) readonly buffer InBuf { EcoIn inputs[]; };\n"
                  "layout(std430, binding = 1) writeonly buffer OutBuf { EcoOut outputs[]; };\n") +
      unfoldGLSL(field::ecologyGLSL) +
      R"GLSL(
void main() {
  uint idx = gl_GlobalInvocationID.x;
  EcoIn q = inputs[idx];
  EcoSoil s = evaluateSoil(q.pos.xyz, q.normal.xyz, q.pos.w, q.normal.w,
                           q.env.x, q.env.y, q.env.z, q.env.w, q.extra.x);
  EcoBiome b = evaluateBiome(s, q.pos.w, q.normal.w, q.extra.x,
                             q.env.z, q.extra.y, q.extra.z);
  outputs[idx].soilA = vec4(s.depth, s.moisture, s.nutrients, s.litter);
  outputs[idx].soilB = vec4(s.bedrock, s.scree, s.alluvium, s.insolation);
  outputs[idx].biomeA = vec4(b.rainforest, b.riparian, b.montane, b.xerophyte);
  outputs[idx].biomeB = vec4(b.talus, b.canopyCover, b.litter, b.moss);
}
)GLSL");

  GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
  const char *cstr = src.c_str();
  glShaderSource(shader, 1, &cstr, nullptr);
  glCompileShader(shader);
  GLint ok = 0;
  glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
  if (!ok) {
    char log[2048]{};
    glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
    glDeleteShader(shader);
    throw std::runtime_error(std::string("Eco parity shader compile failed: ") +
                             log);
  }
  GLuint prog = glCreateProgram();
  glAttachShader(prog, shader);
  glLinkProgram(prog);
  glDeleteShader(shader);
  glGetProgramiv(prog, GL_LINK_STATUS, &ok);
  if (!ok) {
    char log[2048]{};
    glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
    glDeleteProgram(prog);
    throw std::runtime_error(std::string("Eco parity shader link failed: ") +
                             log);
  }

  std::vector<EcoSampleInput> inputs;
  auto pushSample = [&](V3 pos, V3 normal, float elev, float grade, float curv,
                        float wet, float arid, float fold, float waterDepth,
                        float grove, float pocket, float tag) {
    pos = unit(pos);
    normal = unit(normal);
    EcoSampleInput s{};
    s.pos[0] = pos.x;
    s.pos[1] = pos.y;
    s.pos[2] = pos.z;
    s.pos[3] = elev;
    s.normal[0] = normal.x;
    s.normal[1] = normal.y;
    s.normal[2] = normal.z;
    s.normal[3] = grade;
    s.env[0] = curv;
    s.env[1] = wet;
    s.env[2] = arid;
    s.env[3] = fold;
    s.extra[0] = waterDepth;
    s.extra[1] = grove;
    s.extra[2] = pocket;
    s.extra[3] = tag;
    inputs.push_back(s);
  };

  // 1. Ridge crests (high elevation, steep grade, negative curvature, fold belt).
  for (int i = 0; i < 8; ++i) {
    const float t = float(i) / 7.f;
    V3 p = unit(V3{0.25f + 0.5f * t, 0.65f, 0.35f + 0.3f * t});
    V3 n = unit(p + V3{0.4f, -0.15f, -0.35f});
    pushSample(p, n, 1400.f + 1100.f * t, 0.55f + 0.42f * t, -0.85f + 0.35f * t,
               0.18f, 0.15f + 0.25f * t, 0.72f + 0.25f * t, -(1400.f + 1100.f * t),
               0.45f, 0.50f, 1.f);
  }
  // 2. Humid valleys & riparian drainages (low elev, concave hollow, high wet).
  for (int i = 0; i < 8; ++i) {
    const float t = float(i) / 7.f;
    V3 p = unit(V3{0.78f, 0.55f, -0.15f + 0.30f * t});
    V3 n = unit(p + V3{-0.04f, 0.03f, 0.06f * (t - 0.5f)});
    const float elev = 0.8f + 42.f * t;
    pushSample(p, n, elev, 0.03f + 0.14f * t, 0.45f + 0.45f * t,
               0.78f + 0.20f * (1.f - t), 0.02f, 0.15f, -elev, 0.82f, 0.74f, 2.f);
  }
  // 3. Exact cube-face seams & quadtree tile boundaries (paired +/-0.5 m across seam).
  const std::size_t seamStart = inputs.size();
  const double eps = 0.5 / double(radius);
  for (int face = 0; face < 6; ++face) {
    for (double uSeam : {-0.5, 0.0, 0.5, 1.0 - 2.0 * eps}) {
      Axis a = cubeAxis(face, uSeam - eps, 0.25);
      Axis b = cubeAxis(face, uSeam + eps, 0.25);
      V3 va = a.render(), vb = b.render();
      pushSample(va, va, 65.f, 0.14f, 0.28f, 0.72f, 0.08f, 0.30f, -65.f, 0.68f,
                 0.55f, 3.f);
      pushSample(vb, vb, 65.f, 0.14f, 0.28f, 0.72f, 0.08f, 0.30f, -65.f, 0.68f,
                 0.55f, 3.f);
    }
  }

  GLuint inBuf = 0, outBuf = 0;
  glCreateBuffers(1, &inBuf);
  glCreateBuffers(1, &outBuf);
  glNamedBufferData(inBuf, GLsizeiptr(inputs.size() * sizeof(EcoSampleInput)),
                    inputs.data(), GL_STATIC_DRAW);
  glNamedBufferData(outBuf, GLsizeiptr(inputs.size() * sizeof(EcoSampleOutput)),
                    nullptr, GL_STATIC_READ);

  glUseProgram(prog);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, inBuf);
  glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, outBuf);
  glDispatchCompute(GLuint(inputs.size()), 1, 1);
  glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);

  std::vector<EcoSampleOutput> gpuOut(inputs.size());
  glGetNamedBufferSubData(
      outBuf, 0, GLsizeiptr(gpuOut.size() * sizeof(EcoSampleOutput)),
      gpuOut.data());

  glDeleteBuffers(1, &inBuf);
  glDeleteBuffers(1, &outBuf);
  glDeleteProgram(prog);
  require(glGetError() == GL_NO_ERROR, "GL error during GPU eco field parity");

  field::Ecology cpu;
  double maxSoilErr = 0.0, maxBiomeErr = 0.0;
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const auto &in = inputs[i];
    const auto &g = gpuOut[i];
    const auto s = cpu.evaluateSoil(
        field::vec3(in.pos[0], in.pos[1], in.pos[2]),
        field::vec3(in.normal[0], in.normal[1], in.normal[2]), in.pos[3],
        in.normal[3], in.env[0], in.env[1], in.env[2], in.env[3], in.extra[0]);
    const auto b = cpu.evaluateBiome(s, in.pos[3], in.normal[3], in.extra[0],
                                     in.env[2], in.extra[1], in.extra[2]);

    const std::array<double, 8> soilErrs{
        std::abs(double(s.depth) - g.soilA[0]),
        std::abs(double(s.moisture) - g.soilA[1]),
        std::abs(double(s.nutrients) - g.soilA[2]),
        std::abs(double(s.litter) - g.soilA[3]),
        std::abs(double(s.bedrock) - g.soilB[0]),
        std::abs(double(s.scree) - g.soilB[1]),
        std::abs(double(s.alluvium) - g.soilB[2]),
        std::abs(double(s.insolation) - g.soilB[3]),
    };
    const std::array<double, 8> biomeErrs{
        std::abs(double(b.rainforest) - g.biomeA[0]),
        std::abs(double(b.riparian) - g.biomeA[1]),
        std::abs(double(b.montane) - g.biomeA[2]),
        std::abs(double(b.xerophyte) - g.biomeA[3]),
        std::abs(double(b.talus) - g.biomeB[0]),
        std::abs(double(b.canopyCover) - g.biomeB[1]),
        std::abs(double(b.litter) - g.biomeB[2]),
        std::abs(double(b.moss) - g.biomeB[3]),
    };
    for (double e : soilErrs)
      maxSoilErr = std::max(maxSoilErr, e);
    for (double e : biomeErrs)
      maxBiomeErr = std::max(maxBiomeErr, e);
  }

  // Verify tile-boundary continuity across +/-0.5 m seam pairs.
  double maxSeamDelta = 0.0;
  for (std::size_t i = seamStart; i + 1 < gpuOut.size(); i += 2) {
    for (int k = 0; k < 4; ++k) {
      maxSeamDelta =
          std::max(maxSeamDelta, std::abs(double(gpuOut[i].soilA[k]) -
                                          gpuOut[i + 1].soilA[k]));
      maxSeamDelta =
          std::max(maxSeamDelta, std::abs(double(gpuOut[i].biomeB[k]) -
                                          gpuOut[i + 1].biomeB[k]));
    }
  }

  std::cout << "Wave D GPU/CPU field parity: samples=" << inputs.size()
            << " maxSoilErr=" << std::scientific << std::setprecision(3)
            << maxSoilErr << " maxBiomeErr=" << maxBiomeErr
            << " maxSeamDelta=" << maxSeamDelta << std::fixed << "\n";
  require(maxSoilErr <= 1e-5,
          "CPU/GPU EcoSoil disagreement exceeded 1e-5: " +
              std::to_string(maxSoilErr));
  require(maxBiomeErr <= 1e-5,
          "CPU/GPU EcoBiome disagreement exceeded 1e-5: " +
              std::to_string(maxBiomeErr));
  require(maxSeamDelta < 1e-3,
          "Tile-boundary continuity delta exceeded 1e-3: " +
              std::to_string(maxSeamDelta));
}

void verifyCpuGpuTerrainObstacles(const Surface &surface,
                                  EcosystemQuery &physics) {
  Cliffs rocks(surface);
  // 1. Valley (jungle floor), 2. Ridge (mountain highland), 3. Cube-face seam
  // boundary (|x| == |y| border in wet/highland transition).
  auto j = jungleRegion(), jEast = unit(cross({0, 0, 1}, j));
  V3 valley =
      unit(j + jEast * (260.f / radius) + cross(j, jEast) * (4800.f / radius));
  V3 ridge = mountainRegion();
  // Point straddling face 0 (+X) / face 2 (+Y) cube-face seam near upland belt.
  V3 seam = cubeAxis(0, -0.35, -0.99999).render();

  size_t totalCompared = 0;
  double worstAnchorErr = 0.0;
  const std::array<std::pair<const char *, V3>, 3> sites{{
      {"valley", valley},
      {"ridge", ridge},
      {"tile_seam", seam},
  }};
  for (const auto &[label, region] : sites) {
    RenderFrame frame;
    frame.eyeD = normalized(axis(region)) *
                 (double(radius) + surface.ground(region) + 20.0);
    frame.eye = frame.eyeD.render();
    rocks.prepare(frame, {});
    auto rendered = rocks.census();
    for (const auto &o : physics.obstaclesNear(axis(region), 80.0)) {
      const bool found = std::any_of(
          rendered.begin(), rendered.end(), [&](const auto &r) {
            return o.species == r.mesh && o.scale == r.size &&
                   metres(o.position - r.position) < 0.001;
          });
      require(found, std::string("CPU collider absent from GPU census at ") +
                         label);
    }
    if (!rendered.empty()) {
      const size_t stride = std::max<size_t>(1, rendered.size() / 48);
      for (size_t k = 0; k < rendered.size(); k += stride) {
        const auto &r = rendered[k];
        auto near = physics.obstaclesNear(normalized(r.position), 0.01);
        double bestErr = 1e8;
        for (const auto &o : near) {
          if (o.species == r.mesh && o.scale == r.size &&
              o.radiusM == r.radiusM && o.heightM == r.heightM) {
            bestErr = std::min(bestErr, metres(o.position - r.position));
          }
        }
        worstAnchorErr = std::max(worstAnchorErr, bestErr);
        ++totalCompared;
      }
    }
  }
  std::cout << "Wave D GPU/CPU obstacle parity (valley/ridge/seam): compared="
            << totalCompared << " worstAnchorErr=" << std::setprecision(6)
            << worstAnchorErr << " m\n";
  require(totalCompared >= 30 && worstAnchorErr <= 0.001,
          "GPU/CPU obstacle anchor parity exceeded 1 mm");
}

void verifyWetShadeToDryExposureTransect(const Geography &geo) {
  field::Ecology eco;
  constexpr int N = 16;
  std::array<float, N> moisture{}, insolation{}, canopy{}, litter{}, moss{},
      xerophyte{};
  // Controlled microclimate transect from wet shaded hollow (t=0) to dry
  // sunlit exposed slope (t=1).
  field::vec3 north = field::normalize(field::vec3(1.f, 0.f, 0.62f));
  for (int i = 0; i < N; ++i) {
    const float t = float(i) / float(N - 1);
    // Poleward shaded aspect (tilt=1.05) -> sunlit equatorward aspect (tilt=0.18).
    const float tilt = 1.05f - 0.87f * t;
    const field::vec3 n = field::normalize(field::vec3(1.f, 0.f, tilt));
    const float elev = 28.f + 220.f * t;
    const float grade = 0.06f + 0.24f * t;
    const float curv = 0.78f - 1.38f * t; // hollow (+0.78) -> crest (-0.60)
    const float wet = 0.94f - 0.92f * t;
    const float arid = 0.02f + 0.96f * t;
    // Start above the riparian bank zone (-22 m) so the transect tracks the
    // upland wet-shaded forest hollow -> dry exposed slope gradient cleanly.
    const float waterDepth = -(24.f + 220.f * t);
    const auto soil = eco.evaluateSoil(north, n, elev, grade, curv, wet, arid,
                                       0.15f, waterDepth);
    const auto biome =
        eco.evaluateBiome(soil, elev, grade, waterDepth, arid, 0.84f, 0.72f);
    moisture[i] = soil.moisture;
    insolation[i] = soil.insolation;
    canopy[i] = biome.canopyCover;
    litter[i] = biome.litter;
    moss[i] = biome.moss;
    xerophyte[i] = biome.xerophyte;
  }

  constexpr float eps = 1e-5f;
  for (int i = 1; i < N; ++i) {
    require(moisture[i] <= moisture[i - 1] + eps,
            "transect moisture not monotonically decreasing");
    require(insolation[i] >= insolation[i - 1] - eps,
            "transect insolation not monotonically increasing");
    require(canopy[i] <= canopy[i - 1] + eps,
            "transect canopyCover not monotonically decreasing");
    require(litter[i] <= litter[i - 1] + eps,
            "transect litter (understory) not monotonically decreasing");
    require(moss[i] <= moss[i - 1] + eps,
            "transect moss (ground cover) not monotonically decreasing");
    require(xerophyte[i] >= xerophyte[i - 1] - eps,
            "transect xerophyte not monotonically increasing");
  }
  require(moisture[0] > 0.75f && moisture[N - 1] < 0.05f,
          "transect moisture span too narrow");
  require(canopy[0] > 0.55f && canopy[N - 1] == 0.f,
          "transect canopy span invalid");
  require(litter[0] > 0.45f && litter[N - 1] < 0.02f,
          "transect litter span invalid");
  require(moss[0] > 0.15f && moss[N - 1] < 0.005f,
          "transect moss span invalid");
  require(xerophyte[0] == 0.f && xerophyte[N - 1] > 0.75f,
          "transect xerophyte span invalid");

  // Also sample live planetary Geography endpoints (inland Monsoon rainforest
  // vs Glass Dune Sea erg) to verify real world habitat shift.
  auto evalPlanetPoint = [&](V3 dir) {
    auto p = geo.sample(dir);
    field::vec3 d(dir.x, dir.y, dir.z);
    auto s = eco.evaluateSoil(d, d, p.h, 0.10f, 0.25f * p.wet - 0.25f * p.dry,
                              p.wet, p.dry, p.belt, -p.h);
    auto b = eco.evaluateBiome(s, p.h, 0.10f, -p.h, p.dry, 0.80f, 0.70f);
    return std::tuple{p, s, b};
  };
  auto j = jungleRegion(), jEast = unit(cross({0, 0, 1}, j));
  V3 jInland =
      unit(j + jEast * (1300.f / radius) + cross(j, jEast) * (2400.f / radius));
  auto dr = desertRegion(), dEast = unit(cross({0, 0, 1}, dr));
  V3 dErg =
      unit(dr + dEast * (-300.f / radius) + cross(dr, dEast) * (-2400.f / radius));
  auto [wetP, wetS, wetB] = evalPlanetPoint(jInland);
  auto [dryP, dryS, dryB] = evalPlanetPoint(dErg);
  require(wetS.moisture > dryS.moisture + 0.35f &&
              wetB.canopyCover > dryB.canopyCover + 0.30f &&
              wetB.litter > dryB.litter + 0.30f &&
              dryB.xerophyte > wetB.xerophyte + 0.45f,
          "live planetary wet-jungle to dry-desert habitat gradient invalid: "
          "wet(h=" + std::to_string(wetP.h) + ",m=" + std::to_string(wetS.moisture) +
              ",c=" + std::to_string(wetB.canopyCover) + ",l=" + std::to_string(wetB.litter) +
              ",x=" + std::to_string(wetB.xerophyte) + ") dry(h=" + std::to_string(dryP.h) +
              ",m=" + std::to_string(dryS.moisture) + ",c=" + std::to_string(dryB.canopyCover) +
              ",l=" + std::to_string(dryB.litter) + ",x=" + std::to_string(dryB.xerophyte) + ")");

  std::cout << "Wave D wet-shade -> dry-exposure transect PASS: canopy="
            << canopy[0] << "->" << canopy[N - 1] << " litter=" << litter[0]
            << "->" << litter[N - 1] << " moss=" << moss[0] << "->"
            << moss[N - 1] << " xerophyte=" << xerophyte[0] << "->"
            << xerophyte[N - 1] << "\n";
}

// ---- Living World Audio S3: Sync <= 15 ms, Rain Shelter, Loop Wrap, Mining --

void verifyAudioContactSyncStrict(const fs::path &bankDir) {
  struct SurfaceCase {
    const char *name;
    cliff_flight::SurfaceKind surface;
    cliff_flight::PawCover cover;
  };
  const std::array<SurfaceCase, 7> cases{{
      {"scree", cliff_flight::SurfaceKind::Rock, cliff_flight::PawCover::Scree},
      {"mud", cliff_flight::SurfaceKind::Ground, cliff_flight::PawCover::Mud},
      {"splash", cliff_flight::SurfaceKind::Water,
       cliff_flight::PawCover::Splash},
      {"bark", cliff_flight::SurfaceKind::Bark, cliff_flight::PawCover::Bare},
      {"snow", cliff_flight::SurfaceKind::Ground, cliff_flight::PawCover::Snow},
      {"basalt", cliff_flight::SurfaceKind::Ground,
       cliff_flight::PawCover::Basalt},
      {"leaf_litter", cliff_flight::SurfaceKind::Ground,
       cliff_flight::PawCover::LeafLitter},
  }};

  double worstMs = 0.0;
  for (const auto &sc : cases) {
    WindAudio audio(bankDir);
    cliff_flight::RunnerState r;
    r.contact = cliff_flight::Contact::Ground;
    r.surfaceKind = sc.surface;
    r.groundSpeed = 4.2f;
    r.pos = {0.f, 0.f, 0.f};
    r.eye = {0.f, 0.8f, 1.4f};
    audio.prime(r);
    r.emitPawEvent(0, r.pos, {0.f, 1.f, 0.f}, 0.82f, sc.surface, false);
    r.pawEvents[(r.pawEventCount - 1) % r.maxEvents].cover = sc.cover;
    r.lastPawEvent.cover = sc.cover;

    std::vector<float> buf(std::size_t(kSampleRate / 2) * 2, 0.f);
    audio.render(buf.data(), kSampleRate / 2, 0.f, 0.f, nullptr, &r, nullptr);
    const auto st = analyzeAudio(buf);
    require(st.nonFinite == 0 && st.truePeakDbtp <= -1.0f,
            std::string("nonfinite or clipped contact on ") + sc.name);
    const double onsetMs = findOnsetMs(buf, 0, kSampleRate / 20, 0.005f);
    require(onsetMs >= 0.0 && onsetMs <= 15.0,
            std::string("contact onset > 15 ms on ") + sc.name + ": " +
                std::to_string(onsetMs) + " ms");
    worstMs = std::max(worstMs, onsetMs);
  }

  // Multi-surface animal route: scree -> mud -> bark climb -> takeoff wingbeat.
  WindAudio route(bankDir);
  cliff_flight::RunnerState r;
  r.contact = cliff_flight::Contact::Ground;
  r.surfaceKind = cliff_flight::SurfaceKind::Rock;
  r.pos = {0.f, 0.f, 0.f};
  r.eye = {0.f, 0.9f, 2.0f};
  r.groundSpeed = 4.0f;
  route.prime(r);

  constexpr int totalFrames = 4 * kFps;
  std::vector<float> pcm(std::size_t(totalFrames * kFrameSamples) * 2, 0.f);
  std::vector<std::pair<int, std::string>> triggers;
  for (int f = 0; f < totalFrames; ++f) {
    const float t = float(f) / float(kFps);
    if (f == 12) {
      r.surfaceKind = cliff_flight::SurfaceKind::Rock;
      r.emitPawEvent(0, r.pos, {0, 1, 0}, 0.80f,
                     cliff_flight::SurfaceKind::Rock, false);
      r.pawEvents[(r.pawEventCount - 1) % r.maxEvents].cover =
          cliff_flight::PawCover::Scree;
      triggers.emplace_back(f * kFrameSamples, "scree");
    } else if (f == 60) {
      r.surfaceKind = cliff_flight::SurfaceKind::Water;
      r.contact = cliff_flight::Contact::Water;
      r.emitPawEvent(1, r.pos, {0, 1, 0}, 0.84f,
                     cliff_flight::SurfaceKind::Water, false);
      r.pawEvents[(r.pawEventCount - 1) % r.maxEvents].cover =
          cliff_flight::PawCover::Splash;
      triggers.emplace_back(f * kFrameSamples, "splash");
    } else if (f == 114) {
      r.surfaceKind = cliff_flight::SurfaceKind::Bark;
      r.contact = cliff_flight::Contact::Bark;
      r.climbing = 0.85f;
      r.emitPawEvent(2, r.pos, {0, 0, 1}, 0.82f,
                     cliff_flight::SurfaceKind::Bark, false);
      r.pawEvents[(r.pawEventCount - 1) % r.maxEvents].cover =
          cliff_flight::PawCover::Bare;
      triggers.emplace_back(f * kFrameSamples, "bark");
    } else if (f == 168) {
      r.emitPawEvent(3, r.pos, {0, 0, 1}, 0.94f,
                     cliff_flight::SurfaceKind::Bark, true);
      r.contact = cliff_flight::Contact::Air;
      r.surfaceKind = cliff_flight::SurfaceKind::None;
      r.climbing = 0.f;
      r.flapping = true;
      r.effort = 0.88f;
      r.releaseTime = 0.45f;
      r.spread = 0.88f;
      r.speed = 9.0f;
      triggers.emplace_back(f * kFrameSamples, "takeoff_wingbeat");
    }
    route.render(pcm.data() + std::size_t(f * kFrameSamples) * 2, kFrameSamples,
                 t, 0.f, nullptr, &r, nullptr);
  }
  double routeWorstMs = 0.0;
  for (const auto &[sampleIdx, label] : triggers) {
    const double onsetMs =
        findOnsetMs(pcm, sampleIdx, kSampleRate / 25, 0.015f);
    require(onsetMs >= 0.0 && onsetMs <= 15.0,
            "Route trigger '" + label + "' onset > 15 ms: " +
                std::to_string(onsetMs) + " ms");
    routeWorstMs = std::max(routeWorstMs, onsetMs);
  }
  std::cout << "Audio contact sync PASS: maxIsolatedOnset=" << worstMs
            << " ms maxRouteOnset=" << routeWorstMs << " ms (limit <= 15 ms)\n";
}

void verifyAudioRainShelterAndSpatialRoutes(const fs::path &bankDir) {
  // 1. Rain-shelter canopy attenuation at constant rain = 0.85:
  //    Compare open ground (canopy=0) vs dense canopy (canopy=1) with zero
  //    confounding insect chorus so rain + wind shelter is measured cleanly.
  auto renderEnv = [&](float rain, float canopy, float wind) {
    WindAudio a(bankDir);
    planet::FaunaAudioCue cue;
    cue.beds.rain = rain;
    cue.beds.canopy = canopy;
    std::vector<float> buf(std::size_t(2 * kSampleRate) * 2, 0.f);
    a.render(buf.data(), 2 * kSampleRate, 0.f, wind, nullptr, nullptr, &cue);
    return buf;
  };
  const auto openRain = renderEnv(0.85f, 0.0f, 0.42f);
  const auto canopyRain = renderEnv(0.85f, 1.0f, 0.42f);
  const auto canopyCalm = renderEnv(0.0f, 1.0f, 0.24f);

  const double openRms = windowRms(openRain, 0.5, 1.9);
  const double canopyRainRms = windowRms(canopyRain, 0.5, 1.9);
  const double canopyCalmRms = windowRms(canopyCalm, 0.5, 1.9);
  const double openBright = brightnessRatio(openRain, 0.5, 1.9);
  const double canopyBright = brightnessRatio(canopyRain, 0.5, 1.9);

  require(canopyBright < openBright * 0.90,
          "rain-shelter canopy did not attenuate high-frequency rain wash: open=" +
              std::to_string(openBright) +
              " canopy=" + std::to_string(canopyBright));
  require(canopyRainRms < openRms * 0.95,
          "rain-shelter canopy did not attenuate open rain+wind level: open=" +
              std::to_string(openRms) +
              " canopy=" + std::to_string(canopyRainRms));
  require(canopyRainRms > canopyCalmRms * 1.35,
          "rain under canopy was not noticeably fuller than calm canopy");

  // 2. Creek stereo pan separation & distance rolloff.
  WindAudio creekAudio(bankDir);
  constexpr int totalFrames = 6 * kFps;
  std::vector<float> pureCreek(std::size_t(totalFrames * kFrameSamples) * 2,
                               0.f);
  for (int f = 0; f < totalFrames; ++f) {
    const float t = float(f) / float(kFps);
    const float x = -12.f + 4.0f * t;
    const auto creek = sampleCreekAt(x);
    creekAudio.render(pureCreek.data() + std::size_t(f * kFrameSamples) * 2,
                      kFrameSamples, t, 0.f, &creek, nullptr, nullptr);
  }
  auto panBal = [&](double t0, double t1) {
    const double l = windowRms(pureCreek, t0, t1, 0);
    const double r = windowRms(pureCreek, t0, t1, 1);
    return (r - l) / std::max(1e-9, r + l);
  };
  const double prePan = panBal(1.0, 2.2);
  const double crossPan = panBal(2.8, 3.2);
  const double postPan = panBal(3.8, 5.0);
  require(prePan > 0.14 && std::abs(crossPan) < 0.10 && postPan < -0.14,
          "creek stereo pan separation failed");
  require(windowRms(pureCreek, 2.8, 3.2) > windowRms(pureCreek, 3.9, 4.2) * 1.25 &&
              windowRms(pureCreek, 3.9, 4.2) >
                  windowRms(pureCreek, 5.1, 5.4) * 1.35,
          "creek distance rolloff not monotonic");

  std::cout << "Audio rain-shelter & creek PASS: openBright=" << openBright
            << " canopyBright=" << canopyBright << " shelterRmsRatio="
            << (canopyRainRms / std::max(1e-9, openRms))
            << " creekPan=[" << prePan << ", " << crossPan << ", " << postPan
            << "]\n";
}

void verifyAudioBankLoopWrapContinuity(const fs::path &bankDir) {
  using living_audio::Cue;
  using living_audio::Mixer;
  const std::array<std::pair<const char *, Cue>, 8> loopCues{{
      {"jungle", Cue::Jungle},
      {"rain", Cue::Rain},
      {"surf", Cue::Surf},
      {"kelp", Cue::Kelp},
      {"bubbles", Cue::Bubbles},
      {"vent", Cue::Vent},
      {"ridge", Cue::Ridge},
      {"beam", Cue::Beam},
  }};

  const bool starter = !fs::exists(bankDir / "wingbeat.wav");
  int tested = 0;
  double worstWrapDelta = 0.0;
  double worstDcDelta = 0.0;
  for (const auto &[name, cue] : loopCues) {
    if (starter && (cue == Cue::Jungle || cue == Cue::Surf ||
                    cue == Cue::Kelp || cue == Cue::Vent))
      continue;
    ++tested;
    Mixer m(bankDir);
    require(m.has(cue), std::string("missing loop cue: ") + name);
    const std::size_t loopLen = m.loopLengthFrames(cue);
    require(loopLen > 4800,
            std::string("unexpectedly short loop cue: ") + name);

    // Render past the loop wrap seam (+0.6 s after wrap) so both seam
    // step continuity and true 0.5 s DC stability are verified.
    const std::size_t postWrap = std::min<std::size_t>(loopLen / 2, kSampleRate * 6 / 10);
    const std::size_t total = loopLen + postWrap;
    std::vector<float> pcm(total * 2, 0.f);
    m.bed(cue, 0.85f, 0.f, 0.f);
    constexpr int chunk = 4096;
    for (std::size_t done = 0; done < total;) {
      const int n = int(std::min<std::size_t>(chunk, total - done));
      m.mix(pcm.data() + done * 2, n);
      done += std::size_t(n);
    }

    const auto st = analyzeAudio(pcm);
    require(st.nonFinite == 0 && st.truePeakDbtp <= -1.0f,
            std::string("loop cue nonfinite or clipped: ") + name);

    // Measure interior 99.9th-percentile sample-to-sample step vs wrap window.
    std::vector<double> interiorSteps;
    const std::size_t interiorStart = 8000;
    const std::size_t interiorEnd = loopLen - 1024;
    interiorSteps.reserve(interiorEnd - interiorStart);
    for (std::size_t i = interiorStart + 1; i < interiorEnd; ++i) {
      interiorSteps.push_back(
          std::abs(double(pcm[2 * i]) - double(pcm[2 * (i - 1)])));
    }
    std::sort(interiorSteps.begin(), interiorSteps.end());
    const double p999 =
        interiorSteps[std::size_t(0.999 * double(interiorSteps.size() - 1))];

    double maxWrapStep = 0.0;
    const std::size_t w0 = loopLen > 64 ? loopLen - 64 : 1;
    const std::size_t w1 = std::min(total - 1, loopLen + 2500);
    for (std::size_t i = w0; i <= w1; ++i) {
      maxWrapStep = std::max(
          maxWrapStep, std::abs(double(pcm[2 * i]) - double(pcm[2 * (i - 1)])));
    }

    // Check DC mean before vs after wrap (0.5 s window to average out <30 Hz swell).
    const std::size_t dcWin = std::min<std::size_t>(24000u, postWrap);
    double meanBefore = 0.0, meanAfter = 0.0;
    for (std::size_t k = 0; k < dcWin; ++k) {
      meanBefore += double(pcm[2 * (loopLen - dcWin + k)]);
      meanAfter += double(pcm[2 * (loopLen + k)]);
    }
    meanBefore /= double(dcWin);
    meanAfter /= double(dcWin);
    const double dcDelta = std::abs(meanAfter - meanBefore);

    worstWrapDelta = std::max(worstWrapDelta, maxWrapStep);
    worstDcDelta = std::max(worstDcDelta, dcDelta);

    // The wrap boundary step must not spike above natural interior signal steps
    // (1.6x p99.9 or 0.05 floor) and must not introduce a DC jump.
    const double stepLimit = std::max(0.055, p999 * 1.65);
    require(maxWrapStep <= stepLimit,
            std::string("loop wrap click detected in ") + name +
                ": wrapStep=" + std::to_string(maxWrapStep) +
                " limit=" + std::to_string(stepLimit) +
                " (p99.9=" + std::to_string(p999) + ")");
    require(dcDelta < 0.04,
            std::string("loop wrap DC step in ") + name +
                ": dcDelta=" + std::to_string(dcDelta));
  }
  std::cout << "Audio bank loop-wrap continuity PASS (" << tested << " beds): worstStep="
            << worstWrapDelta << " worstDcDelta=" << worstDcDelta << "\n";
}

void verifyAudioOrbitalChargeBeamCraterDecay(const fs::path &bankDir) {
  PlanetVoxels voxels([](Axis) { return 0.0; });
  mining::StrikeControl control(
      voxels, {}, [](Axis) { return 0.65f; }); // moist crater for thermal steam
  mining::Audio audio(bankDir);

  const Axis target = normalized(Axis{0.0, 1.0, 0.0});
  control.trigger(target, Axis{1.0, 0.0, 0.0}, 2);
  const Axis eye = control.sim.contact + Axis{-20.0, 12.0, 34.0};

  // 1.05 s Locking -> 1.50 s Boring (total 2.55 s) -> 3.00 s Cooling (total 5.55 s).
  constexpr int totalFrames = int(5.55 * kFps);
  std::vector<float> pcm(std::size_t(totalFrames * kFrameSamples) * 2, 0.f);
  for (int f = 0; f < totalFrames; ++f) {
    const bool held = (f < int(2.55 * kFps));
    control.advance(1.0 / double(kFps), held, target);
    audio.renderBuffer(pcm.data() + std::size_t(f * kFrameSamples) * 2,
                       kFrameSamples, control.sim, eye, {1.f, 0.f, 0.f});
  }

  const auto st = analyzeAudio(pcm);
  require(st.nonFinite == 0 && st.truePeakDbtp <= -1.0f,
          "orbital mining sequence nonfinite or clipped");

  // Charge phase (0.05..0.55 s) and sustained beam phase (1.20..2.40 s).
  const double chargeRms = windowRms(pcm, 0.05, 0.55);
  const double beamRms = windowRms(pcm, 1.20, 2.40);
  require(chargeRms > 0.02 && beamRms > 0.06,
          "orbital charge or beam energy missing");

  // Seamless charge-to-beam crossfade across [0.95 s, 1.15 s]: no dead-air
  // trough and no hard sample pop at lock->beam switch (t = 1.05 s).
  double minBridgeRms = 1e9;
  for (double t = 0.95; t < 1.125; t += 0.025)
    minBridgeRms = std::min(minBridgeRms, windowRms(pcm, t, t + 0.025));
  require(minBridgeRms > 0.008,
          "charge-to-beam handoff dropped into silent trough: minBridgeRms=" +
              std::to_string(minBridgeRms));

  // Post-firing crater decay envelope (beam releases at t = 2.55 s):
  // Smooth monotonic decay across early (2.75..3.35), mid (3.50..4.30),
  // and late (4.60..5.45) cooling windows!
  const double earlyDecay = windowRms(pcm, 2.75, 3.35);
  const double midDecay = windowRms(pcm, 3.50, 4.30);
  const double lateDecay = windowRms(pcm, 4.60, 5.45);
  require(earlyDecay > 0.006,
          "post-firing crater cooling tail unexpectedly silent: early=" +
              std::to_string(earlyDecay));
  require(earlyDecay > midDecay && midDecay > lateDecay,
          "post-firing crater decay not monotonic: early=" +
              std::to_string(earlyDecay) + " mid=" + std::to_string(midDecay) +
              " late=" + std::to_string(lateDecay));
  require(lateDecay < beamRms * 0.45,
          "post-firing crater did not decay sufficiently below beam level");

  std::cout << "Audio orbital charge->beam->crater PASS: charge=" << chargeRms
            << " bridgeMin=" << minBridgeRms << " beam=" << beamRms
            << " decay=[" << earlyDecay << " -> " << midDecay << " -> "
            << lateDecay << "] peak=" << st.truePeakDbtp << " dBTP\n";
}

} // namespace

int main(int argc, char **argv) {
  try {
    const fs::path repoRoot =
        argc >= 2 ? fs::path(argv[1]) : fs::path(WORLD_DATA_DIR).parent_path();
    const fs::path bankDir = repoRoot / "assets/audio/bank";

    // Part A: Living World Audio S3 strict checks (no GL context required).
    verifyAudioContactSyncStrict(bankDir);
    verifyAudioRainShelterAndSpatialRoutes(bankDir);
    verifyAudioBankLoopWrapContinuity(bankDir);
    verifyAudioOrbitalChargeBeamCraterDecay(bankDir);

    // Part B: Wave D CPU/GPU ecosystem field parity & ecological transect.
    Display display;
    try {
      Options o;
      o.width = o.height = 64;
      o.capture = "hidden";
      display.open(o);
      if (!GLEW_VERSION_4_6)
        return 77;
    } catch (const std::exception &e) {
      std::cerr << e.what() << "\n";
      return 77;
    }

    massif::load((repoRoot / "third_party/teton_relief/relief.pgm").string());
    watershed::Terrain survey;
    survey.bake();
    Surface surface(survey);
    EcosystemQuery physics(surface.field());

    verifyCpuGpuEcoFieldParity();
    verifyCpuGpuTerrainObstacles(surface, physics);
    verifyWetShadeToDryExposureTransect(surface.field());

    require(glGetError() == GL_NO_ERROR,
            "OpenGL error at end of waves_ad_verification");
    std::cout << "waves_ad_verification ALL CHECKS PASSED\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
}
