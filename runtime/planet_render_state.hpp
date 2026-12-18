#pragma once
#include "planet_frame.hpp"
#include <GL/glew.h>
#include <cstdint>

namespace planet {

// Shared per-frame rendering contract across terrain, shadows, atmosphere, and post-FX.
struct RenderFrame {
  Axis eyeD{0, radius, 0};
  V3 eye{0, radius, 0};
  V3 forward{0, 0, 1};
  V3 right{1, 0, 0};
  V3 up{0, 1, 0};
  float fov = 1.f;
  float aspect = 16.f / 9.f;
  float nearZ = .24f;
  float farZ = radius * 3.f;
  float jitterX = 0.f; // NDC subpixel offset in [-1/w, +1/w]
  float jitterY = 0.f; // NDC subpixel offset in [-1/h, +1/h]
  double time = 0.;
  V3 sun{0, 1, 0};
  uint64_t frameIndex = 0;
  bool historyReset = true;
  bool reversedZ = true;
  float sunOcclusion = 0.f;       // Fraction of stellar disc occulted at the eye
  V3 moonDirection{0, 1, 0};      // Topocentric direction of the brightest visible moon
  float moonIrradiance = 0.f;     // Above atmosphere, relative to solar irradiance
  V3 moon2Direction{0, 1, 0};     // Topocentric direction of the secondary visible moon
  float moon2Irradiance = 0.f;    // Above atmosphere, relative to solar irradiance
  float moonPhase = 0.f;          // Illuminated fraction [0,1] of brightest visible moon
  float nightWeight = 0.f;        // Strict nocturnal gate smoothstep(0.06, -0.10, sunElev)
  struct Headlamp {
    V3 originRel{0, 0, 0};        // Eye-relative emitter position in metres
    V3 direction{0, 0, 1};        // Unit beam direction in world space
    float intensity = 0.f;        // Peak intensity (0 when inactive or sunlit)
    float outerCos = 0.76f;       // Outer spill cone cosine
    float range = 55.f;           // Maximum effective throw in metres
    V3 color{1.0f, 0.96f, 0.86f}; // Warm-white LED tint
  } headlamp{};
};

// Optional cascaded shadow map state bound by terrain/watershed renderers.
struct ShadowBindings {
  GLuint csmTexture = 0; // GL_TEXTURE_2D_ARRAY depth map (3 cascades)
  std::array<Matrix, 3> lightVP{};
  std::array<float, 3> splits{220.f, 1600.f, 11000.f};
  std::array<Axis, 3> cascadeOrigin{}; // Last rendered, texel-snapped centre of each layer
  int mapSize = 2048;
  int quality = 2; // 0 = Low, 1 = Medium, 2 = High
  bool valid = false;
  // Receivers pass occluders that the first map flattened onto its near
  // plane to the second map, which holds them at their true depth.
  bool farHandoff = false;
};

// Sky/weather coupling passed from atmosphere/weather to surface PBR shading.
struct SkyProbeBindings {
  GLuint skyLut = 0;       // Optional sky-view LUT (2D)
  GLuint irradianceTex = 0; // Optional dynamic sky cubemap/2D irradiance
  V3 zenithColor{.09f, .24f, .27f};
  V3 horizonColor{.38f, .52f, .50f};
  V3 groundBounce{.11f, .10f, .08f};
  V3 sunTransmittance{1.f, 1.f, 1.f};
  float wetness = 0.f;      // [0,1] local rain wetness for PBR darkening/gloss
  float dustIntensity = 0.f; // [0,1] local airborne dust
  float lightningFlash = 0.f;
};

// Optional Photo Mode post-process parameters (strictly gated; zero cost when off).
struct PhotoPostParams {
  float exposureBiasEV = 0.f;
  bool dofEnabled = false;
  float focusDistanceM = 18.f;
  float focalLengthMm = 50.f;
  float fStop = 5.6f;
  float maxBokehPx = 18.f;
};

} // namespace planet
