#pragma once
// Mundane-place atmosphere, stage 1.
//
// Three camera-local layers make an ordinary patch of ground read as lit air:
//   * bokeh motes that only glow where the cascaded shadow maps let the star
//     through, in every land biome;
//   * a thin sun-shaft aerosol in the near volume march (planet_weather_shaders);
//   * detached leaves and seeds on the wind, and gliders circling overhead.
// Everything is a pure function of world position, biome and time: no state
// is kept between frames and nothing is stored per square metre of planet.
#include "planet_weather_shaders.hpp"
#include <array>
#include <cstdint>
#include <unordered_map>

namespace planet::mundane {
// Three nested shells of motes wrap around a point ahead of the eye: dense
// out-of-focus foreground within 7 m, slightly larger grains to 14 m, and the
// sparse 32 m shell that also carries the humid-forest spores.
constexpr int nearMotes = 1024, midMotes = 1536, farMotes = 1440,
              moteCount = nearMotes + midMotes + farMotes;
// A mote in open sun keeps this share of its light; one in a lone shaft
// through shaded air gains the second factor.
constexpr float openSunGate = .06f, shaftGate = 1.6f, phaseFloor = .10f;
// Sunlit mote radiance over the biome tint: a grain is a far brighter
// scatterer than the haze behind it.
constexpr float moteGain = 4.f;
// Inside a shaft the mid-ground grains hold as glints: gain on the lit term
// between 15 and 22 m, gone by 26 m.
constexpr float beamReach = 8.f;
constexpr int litterCount = 384;
constexpr int maxGliders = 12, gliderVertices = 39;
// Mote bokeh: aperture scale in metres and focus distance in metres.
constexpr float moteLens[2] = {.03f, 7.5f};

// What the camera stands in. Every field is already known to the weather pass.
struct Site {
  float wet = 0, dry = 0;    // geology province
  float mountain = 0;        // rift highlands weight
  float woodland = 0;        // northern woodland band weight
  float monsoon = 0;         // monsoon jungle core weight
  float clearanceM = 2;      // eye above the ground
  float groundM = 10;        // ground above the sea
  float waterDepthM = 0;     // eye below the water surface when positive
  float sunElevation = .5f;  // dot(up, sun)
  float caveEnclosure = 0;
  float viewEnclosure = 0; // deepest rock vault within 16 m along the view
  float snowpackM = 0;
  float rain = 0;
};

// Per-frame art direction for the three layers. Zero strength skips a layer.
struct Air {
  float motes = 0;                // universal sunlit mote amount
  V3 moteSun{2.9f, 1.86f, .66f};  // radiance of a mote in direct sun
  float sparkle = 0;              // extra gain looking into the star
  float shafts = 0;               // sun-shaft aerosol, extinction per metre
  float shaftHeightM = 40;        // its scale height above the ground
  float shaftSide = .10f;         // its side-scatter floor
  float shaftForward = .55f;      // and the gain of its forward lobe
  float litter = 0;               // detached leaves and seeds
  float leafShare = 0;            // leaves against seed tufts
  V3 leafA{.10f, .26f, .05f}, leafB{.62f, .48f, .08f};
  float gliders = 0;              // overhead soaring activity
  float day = 0;
};

inline float ease(float lo, float hi, float value) {
  float x = std::clamp((value - lo) / (hi - lo), 0.f, 1.f);
  return x * x * (3 - 2 * x);
}

// motePhase() of the mote shader, for the layer's test.
inline float phase(float cosine, float sparkle) {
  float wide = .5f + .5f * cosine;
  wide *= wide;
  return phaseFloor + .55f * wide * wide + sparkle * std::pow(std::max(cosine, 0.f), 5.f);
}

inline Air classify(const Site &s) {
  Air air;
  air.day = ease(.012f, .14f, s.sunElevation);
  if (s.waterDepthM > 0.f)
    return air;
  const float land = ease(-1.5f, .6f, s.groundM);
  const float grounded = ease(-1.f, 0.f, s.clearanceM);
  const float dryAir = 1.f - .75f * ease(.15f, .70f, s.rain);
  const float snow = ease(.008f, .065f, s.snowpackM);

  // Each province takes its share of what the drier, higher ones left.
  float rest = 1.f;
  const float desert = ease(.50f, .80f, s.dry);
  rest -= desert;
  const float alpine = std::clamp(s.mountain, 0.f, 1.f) * rest;
  rest -= alpine;
  const float jungle = std::max(s.monsoon, ease(.30f, .62f, s.wet)) * rest;
  rest -= jungle;
  const float wood = std::clamp(s.woodland, 0.f, 1.f) * rest;
  rest -= wood;
  const float open = rest; // riparian meadow, steppe and shore

  struct Look {
    V3 sun;
    float motes, sparkle, shafts, height, litter, leaves, gliders;
    V3 leafA, leafB;
    // Mineral dust hangs thicker under a low sun and scatters wider than
    // spores: extra shaft aerosol at the horizon, and the side-scatter floor.
    float lowSun, side, forward;
  };
  // Chaff and mineral dust, ice glitter, spores, pollen, seed fluff.
  static constexpr Look looks[5] = {
      {{2.75f, 2.05f, 1.22f}, .36f, .45f, 7.00f, 55.f, .35f, 0.f, .75f,
       {.62f, .50f, .30f}, {.80f, .72f, .52f}, 6.f, .35f, .25f},
      {{2.25f, 2.30f, 2.38f}, .50f, 2.2f, 3.00f, 60.f, .30f, 0.f, .65f,
       {.85f, .86f, .84f}, {.70f, .66f, .52f}, 2.f, .30f, .30f},
      {{2.90f, 1.86f, .66f}, 1.00f, 1.2f, .45f, 30.f, 1.00f, 1.f, 1.00f,
       {.10f, .26f, .05f}, {.62f, .48f, .08f}, 0.f, .10f, .55f},
      {{2.95f, 2.02f, .80f}, .90f, 1.5f, .40f, 30.f, 1.00f, 1.f, .85f,
       {.42f, .36f, .07f}, {.62f, .22f, .05f}, 0.f, .10f, .55f},
      {{2.75f, 2.15f, 1.10f}, .70f, 1.6f, 2.00f, 40.f, .60f, .5f, .70f,
       {.30f, .36f, .10f}, {.66f, .58f, .30f}, 1.f, .18f, .45f}};
  const float weight[5] = {desert, alpine, jungle, wood, open};
  Look mixed{};
  for (int i = 0; i < 5; ++i) {
    const Look &l = looks[i];
    const float w = weight[i];
    mixed.sun = mixed.sun + l.sun * w;
    mixed.leafA = mixed.leafA + l.leafA * w;
    mixed.leafB = mixed.leafB + l.leafB * w;
    mixed.motes += l.motes * w;
    mixed.sparkle += l.sparkle * w;
    mixed.shafts += l.shafts * w;
    mixed.height += l.height * w;
    mixed.litter += l.litter * w;
    mixed.leaves += l.leaves * w;
    mixed.gliders += l.gliders * w;
    mixed.lowSun += l.lowSun * w;
    mixed.side += l.side * w;
    mixed.forward += l.forward * w;
  }
  // Snow cover turns pollen into ice glitter and grounds the leaf fall.
  const V3 ice{2.25f, 2.30f, 2.38f};
  air.moteSun = mixed.sun * (1.f - snow) + ice * snow;
  air.sparkle = mixed.sparkle;
  // Rock vaults are not in the shadow maps, so outdoor air stops at the mouth.
  const float outdoors = 1.f - ease(.12f, .68f, s.caveEnclosure);
  // Looking into a cave mouth from outside puts the motes under the vault.
  const float openView = 1.f - ease(.12f, .68f, std::max(s.caveEnclosure, s.viewEnclosure));
  air.motes = land * grounded * dryAir * openView * mixed.motes *
              (1.f - .35f * snow) * (1.f - ease(35.f, 70.f, s.clearanceM)) *
              ease(-.06f, .08f, s.sunElevation);
  air.shafts = land * grounded * dryAir * outdoors * air.day * mixed.shafts *
               (1.f + mixed.lowSun * (1.f - ease(.18f, .55f, s.sunElevation))) *
               (1.f - ease(150.f, 420.f, s.clearanceM));
  air.shaftSide = mixed.side;
  air.shaftForward = mixed.forward;
  air.shaftHeightM = mixed.height;
  air.litter = land * grounded * outdoors * mixed.litter *
               (1.f - .8f * snow) * ease(-.05f, .05f, s.sunElevation) *
               (1.f - ease(40.f, 90.f, s.clearanceM));
  air.leafShare = mixed.leaves * (1.f - snow);
  air.leafA = mixed.leafA;
  air.leafB = mixed.leafB;
  air.gliders = land * dryAir * outdoors * mixed.gliders *
                ease(.02f, .16f, s.sunElevation) * ease(-1.f, 0.f, s.clearanceM) *
                (1.f - ease(500.f, 900.f, s.clearanceM));
  return air;
}

// ---------------------------------------------------------------------------
// Gliders. Each 180 m cell of the cube-face chart may hold a thermal; birds
// circle it on a closed-form orbit, so any time can be evaluated directly.
struct Glider {
  Axis position{};     // planet-centred metres
  V3 forward{}, up{};  // unit flight frame, banked into the turn
  float span = 1.5f;   // wingtip to wingtip, metres
  float flap = 0;      // wing stroke angle, radians
  float raptor = 1;    // 1 broad fingered soaring wings, 0 pointed wings
};

constexpr double gliderCellM = 180.;

inline uint32_t gliderHash(int face, int i, int j, uint32_t salt) {
  uint32_t h = uint32_t(i) * 0x9E3779B1u ^ uint32_t(j) * 0x85EBCA77u ^
               uint32_t(face) * 0xC2B2AE3Du ^ salt * 0x27D4EB2Fu;
  h ^= h >> 15;
  h *= 0x2C1B3C6Du;
  h ^= h >> 12;
  h *= 0x297A2D39u;
  return h ^ (h >> 15);
}
inline double gliderUnit(uint32_t h) { return double(h >> 8) / 16777216.; }

struct GliderOrbit {
  bool present = false;
  int birds = 0;
  double centreU = 0, centreV = 0; // chart metres
  double radiusM = 50, speed = 11, turn = 1, phase = 0;
  double heightM = 110;
  float span = 1.6f, raptor = 1;
  uint32_t seed = 0;
};

inline GliderOrbit gliderOrbit(int face, int i, int j, float activity) {
  GliderOrbit o;
  o.seed = gliderHash(face, i, j, 1);
  if (gliderUnit(o.seed) >= .62 * double(activity))
    return o;
  o.present = true;
  auto pick = [&](uint32_t salt) { return gliderUnit(gliderHash(face, i, j, salt)); };
  double pair = pick(2);
  o.birds = pair < .68 ? 1 : pair < .94 ? 2 : 3;
  o.raptor = pick(3) < .62 ? 1.f : 0.f;
  o.centreU = (i + .2 + .6 * pick(4)) * gliderCellM;
  o.centreV = (j + .2 + .6 * pick(5)) * gliderCellM;
  o.radiusM = o.raptor > .5f ? 30. + 34. * pick(6) : 42. + 40. * pick(6);
  o.speed = o.raptor > .5f ? 9. + 3.5 * pick(7) : 12. + 5. * pick(7);
  o.turn = pick(8) < .5 ? -1. : 1.;
  o.phase = 2. * pi * pick(9);
  o.heightM = o.raptor > .5f ? 45. + 85. * pick(10) : 30. + 45. * pick(10);
  o.span = o.raptor > .5f ? float(1.7 + 1.0 * pick(11)) : float(.8 + .5 * pick(11));
  return o;
}

// Chart metres of one bird at `time`. Slow Lissajous wander keeps the circle
// from tracing the same ring; all periods are fixed per thermal.
inline void gliderTrack(const GliderOrbit &o, int bird, double time, double &u,
                        double &v, double &climbM, double *hubU = nullptr,
                        double *hubV = nullptr) {
  double lag = 2. * pi * bird / std::max(1, o.birds) + .37 * bird;
  double s = double(o.seed & 1023u) / 1023.;
  double theta = o.phase + lag + o.turn * time * o.speed / o.radiusM;
  double wanderA = time * (.021 + .011 * s) + 6.283 * s,
         wanderB = time * (.017 + .009 * (1. - s)) + 2.1 + lag;
  double breathe = 1. + .18 * std::sin(time * .043 + 5.1 * s + lag);
  double cu = o.centreU + 32. * std::sin(wanderA), cv = o.centreV + 32. * std::sin(wanderB);
  u = cu + o.radiusM * breathe * std::cos(theta);
  v = cv + o.radiusM * breathe * std::sin(theta);
  if (hubU)
    *hubU = cu;
  if (hubV)
    *hubV = cv;
  climbM = 12. * std::sin(time * .031 + 4.4 * s + .8 * bird);
}

class Flock {
  std::unordered_map<uint64_t, float> floors;

public:
  // Fill `out` with the gliders nearest the eye. `groundAt(V3 direction)`
  // returns the terrain height; it is called once per newly seen thermal.
  template <class GroundAt>
  int gather(Axis eyeD, double time, float activity, const GroundAt &groundAt,
             std::array<Glider, maxGliders> &out) {
    if (activity <= .01f)
      return 0;
    Axis up = normalized(eyeD);
    FacePoint at = cubePoint(up.render());
    // Gnomonic chart metres in doubles. Cells continue past a face edge, so
    // the flock only reshuffles when the eye itself crosses onto a new face.
    Axis origin = cubeAxis(at.face, 0., 0.);
    Axis probeU = cubeAxis(at.face, 1., 0.), probeV = cubeAxis(at.face, 0., 1.);
    // cubeAxis normalises origin + U*u + V*v, so the unnormalised axes are
    // recovered from the two unit probes.
    Axis axisU = probeU * std::sqrt(2.) - origin, axisV = probeV * std::sqrt(2.) - origin;
    double along = inner(up, origin);
    double eu = radius * inner(up, axisU) / along, ev = radius * inner(up, axisV) / along;
    int ci = int(std::floor(eu / gliderCellM)), cj = int(std::floor(ev / gliderCellM));
    if (floors.size() > 2048)
      floors.clear();
    struct Seen {
      Glider g;
      double range2;
    };
    std::array<Seen, maxGliders> best;
    int count = 0;
    auto place = [&](const GliderOrbit &o, int bird, double t, double floorM) {
      double u, v, climb;
      gliderTrack(o, bird, t, u, v, climb);
      return cubeAxis(at.face, u / radius, v / radius) *
             (double(radius) + floorM + o.heightM + climb);
    };
    for (int dj = -4; dj <= 4; ++dj)
      for (int di = -4; di <= 4; ++di) {
        int i = ci + di, j = cj + dj;
        GliderOrbit o = gliderOrbit(at.face, i, j, activity);
        if (!o.present)
          continue;
        uint64_t key = (uint64_t(uint32_t(i)) << 32) ^ uint64_t(uint32_t(j)) ^
                       (uint64_t(at.face) << 61);
        auto found = floors.find(key);
        if (found == floors.end()) {
          Axis centre = cubeAxis(at.face, o.centreU / radius, o.centreV / radius);
          found = floors.emplace(key, std::max(0.f, groundAt(centre.render()))).first;
        }
        for (int bird = 0; bird < o.birds; ++bird) {
          Glider g;
          g.position = place(o, bird, time, found->second);
          Axis delta = g.position - eyeD;
          double range2 = inner(delta, delta);
          if (range2 > 800. * 800.)
            continue;
          Axis ahead = place(o, bird, time + .05, found->second),
               behind = place(o, bird, time - .05, found->second);
          Axis radial = normalized(g.position);
          Axis course = ahead - behind;
          course = course - radial * (.6 * inner(course, radial));
          g.forward = normalized(course).render();
          // Coordinated turn: lean the lift vector toward the orbit centre.
          double bank = std::atan(o.speed * o.speed / (9.81 * o.radiusM));
          double u, v, climb, hubU, hubV;
          gliderTrack(o, bird, time, u, v, climb, &hubU, &hubV);
          Axis hub = cubeAxis(at.face, hubU / radius, hubV / radius) - radial;
          Axis inward = normalized(hub - radial * inner(hub, radial));
          g.up = normalized(radial * std::cos(bank) + inward * std::sin(bank)).render();
          g.span = o.span;
          g.raptor = o.raptor;
          // Soaring birds stroke in short bursts; pointed-wing birds flap and glide.
          double cycle = o.raptor > .5f ? 15. + 8. * gliderUnit(gliderHash(at.face, i, j, 20 + bird))
                                        : 2.6 + 1.2 * gliderUnit(gliderHash(at.face, i, j, 20 + bird));
          double burst = o.raptor > .5f ? 1.5 : 1.1;
          double tau = std::fmod(time + 3.7 * bird + 9. * gliderUnit(o.seed), cycle);
          double window = tau < burst ? std::sin(pi * tau / burst) : 0.;
          double beats = o.raptor > .5f ? 2.4 : 6.5;
          g.flap = float(window * window * std::sin(2. * pi * beats * tau) *
                         (o.raptor > .5f ? .42 : .62));
          Seen entry{g, range2};
          int slot = count < maxGliders ? count++ : -1;
          if (slot < 0) {
            int worst = 0;
            for (int k = 1; k < maxGliders; ++k)
              if (best[k].range2 > best[worst].range2)
                worst = k;
            if (best[worst].range2 <= range2)
              continue;
            slot = worst;
          }
          best[slot] = entry;
        }
      }
    for (int k = 0; k < count; ++k)
      out[k] = best[k].g;
    return count;
  }
};

// ---------------------------------------------------------------------------
// GLSL shared by the mote vertex shader and its test.
//
// moteSun        visibility of the star at an eye-relative point, softened
//                over a 9 cm tetrahedron so a drifting mote crosses a shadow
//                edge over several frames instead of one shadow texel.
// moteEnclosure  share of the air 2.6 m around the point that lies in shadow:
//                1 inside a lone shaft, 0 on open sunlit ground.
// moteBeam       the gate itself. Dust shows against shade, so a mote in a
//                shaft blooms and the same mote in open sun stays faint.
// motePhase      forward scattering: bright looking up the beam.
// moteDisc       screen half-size in clip units and the share of it the mote
//                itself fills. Radiance scales by coverage squared, so a mote
//                spread over a blur disc or clamped to a pixel keeps its flux.
inline const std::string moteGLSL =
    "\n#define OPEN_SUN_GATE " + std::to_string(openSunGate) + "\n#define SHAFT_GATE " +
    std::to_string(shaftGate) + "\n#define PHASE_FLOOR " + std::to_string(phaseFloor) +
    "\n#define BEAM_REACH " + std::to_string(beamReach) + R"GLSL(
float moteSun(vec3 relative) {
  const float r = .045;
  return .25 * (mistSun(relative + r * vec3(1, 1, 1)) + mistSun(relative + r * vec3(1, -1, -1)) +
                mistSun(relative + r * vec3(-1, 1, -1)) + mistSun(relative + r * vec3(-1, -1, 1)));
}
float moteEnclosure(vec3 relative, vec3 sun) {
  vec3 a = normalize(cross(sun, vec3(.31, .77, .55))), b = cross(sun, a);
  const float r = 2.6;
  return 1. - (mistSun(relative + r * a) + mistSun(relative + r * (-.5 * a + .866 * b)) +
               mistSun(relative + r * (-.5 * a - .866 * b))) / 3.;
}
float moteBeam(float visibility, float enclosure) {
  return visibility * visibility * (3. - 2. * visibility) *
         mix(OPEN_SUN_GATE, SHAFT_GATE, smoothstep(0., .67, enclosure));
}
// Mid-ground grains blur away in open air. Inside a shaft, where `enclosure`
// finds shadow beside the grain, they hold as glints out to about 24 m.
float moteReach(float range, float enclosure) {
  return 1. + BEAM_REACH * smoothstep(0., .67, enclosure) * smoothstep(9., 15., range) *
                  (1. - smoothstep(22., 26., range));
}
float motePhase(float cosine, float sparkle) {
  float wide = .5 + .5 * cosine;
  wide *= wide;
  return PHASE_FLOOR + .55 * wide * wide + sparkle * pow(max(cosine, 0.), 5.);
}
// Thin lens: blur radius in metres at the mote's own depth. `lens` holds the
// aperture scale in metres and the focus distance.
// The blur circle is capped at a fixed angle so a grain brushing the lens
// never fills the frame with one disc.
float moteBlur(float depth, vec2 lens) {
  return min(lens.x * min(abs(1. - depth / lens.y), 1.5), .018 * depth);
}
vec2 moteDisc(float size, float depth, vec2 lens, vec2 projection, vec2 pixel, out float coverage,
              out float defocus) {
  float blur = moteBlur(depth, lens);
  vec2 footprint = max(projection * (size + blur), pixel * (.82 * depth));
  coverage = clamp(size * projection.y / max(footprint.y, 1.e-6), 0., 1.);
  defocus = smoothstep(.6, 2.2, blur / size);
  return footprint;
}
// Radiance of one mote. `amount` already carries biome, habitat and range.
vec3 moteRadiance(float amount, float coverage, float lit, vec3 sunTint, vec3 shade, vec2 gain,
                  float forward) {
  return amount * coverage * coverage * (shade + lit * sunTint * (1. + gain.x + gain.y * forward));
}
)GLSL";

// The gust field of the canopy, fed by plain uniforms so the layer also runs
// where no foliage pass has bound the CanopyWind block.
inline constexpr char windGLSL[] = R"GLSL(
uniform vec4 gustFront, gustCross; // wave vectors in radians/metre, phase at the eye
uniform vec3 gustClock;            // bough phase, flutter phase, weather load
float passingGust(vec3 rel) {
  float along = dot(gustFront.xyz, rel) + gustFront.w;
  float across = dot(gustCross.xyz, rel) + gustCross.w;
  float band = .5 + .5 * cos(along + .86 * sin(across));
  return gustClock.z * (.075 + 1.70 * band * band * band) * (.84 + .16 * cos(2. * along - across));
}
vec3 windFlow(vec3 up) {
  vec3 along = gustFront.xyz - up * dot(up, gustFront.xyz);
  return along / max(length(along), .02);
}
)GLSL";

inline constexpr char hashGLSL[] = R"GLSL(
uint scramble(uint s) {
  s ^= s >> 16u;
  s *= 2246822519u;
  s ^= s >> 13u;
  s *= 3266489917u;
  return s ^ (s >> 16u);
}
float random(uint s) { return float(scramble(s) >> 8u) / 16777216.; }
)GLSL";

inline const std::string moteVertex =
    std::string("#version 460 core\n#define NEAR_MOTES ") + std::to_string(nearMotes) +
    "\n#define MID_MOTES " + std::to_string(midMotes) + "\n" + faceFrameGLSL + mistShadow +
    moteGLSL + windGLSL + hashGLSL + R"GLSL(
layout(binding = 9) uniform sampler2D fineGround;
uniform int chartFace;
uniform vec2 chartCentre;
uniform vec3 eyeM;
uniform vec3 forwardDir, rightVec, upVec, eyeWrap, sun, radial;
uniform vec2 cameraJitter, projection, pixel;
uniform float driftPhase, strength, monsoon, airAmount, sparkle;
uniform int firstMote;
uniform vec3 sunTint;
uniform vec2 lens;
out vec2 disc;
flat out float viewDepth, defocus;
flat out vec3 radiance;
void main() {
  int instance = gl_InstanceID + firstMote;
  uint id = uint(instance);
  int shell = instance < NEAR_MOTES ? 0 : instance < NEAR_MOTES + MID_MOTES ? 1 : 2;
  float span = shell == 0 ? 8. : shell == 1 ? 32. : 16.;
  vec3 seed = vec3(random(id), random(id + 1947u), random(id + 7213u));
  vec3 drift = .56 * sin(driftPhase * vec3(5, 3, 4) + seed.yzx * 6.283);
  // Motes sit on a fixed world lattice that wraps around a point ahead of
  // the eye, so most of each shell lies in view. They are visible inside the
  // sphere that just fits the wrap cell, and fade out before its faces.
  vec3 centre = forwardDir * (.5 * span - 1.);
  vec3 q = mod(span * seed + drift - eyeWrap - centre + .5 * span, span) - .5 * span + centre;
  float reach = length(q - centre) / span;
  float gust = passingGust(q);
  vec3 along = windFlow(radial), across = cross(radial, along);
  q += gust * (along * .85 + across * (.28 * sin(gustClock.x + seed.z * 6.283))
                          + radial * (.18 * cos(gustClock.x + seed.z * 6.283)));
  float range = length(q);
  viewDepth = dot(q, forwardDir);
  vec2 corners[4] = vec2[](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,1));
  disc = corners[gl_VertexID];
  // Monsoon-core spores swell with the humidity (they are the middle shell).
  float size = (shell == 0 ? 1. : 1.5) * mix(.007, .020, random(id + 123u)) *
               (shell == 1 ? 1. + .35 * monsoon : 1.);
  float coverage;
  vec2 footprint = moteDisc(size, viewDepth, lens, projection, pixel, coverage, defocus);
  gl_Position = vec4(vec2(dot(q, rightVec), dot(q, upVec)) * projection +
                     cameraJitter * viewDepth + disc * footprint, 0., viewDepth);
  float mu = dot(radial, sun);
  float nightW = smoothstep(.06, -.10, mu);
  float direct = smoothstep(.012, .14, mu);
  float enclosure = direct > 0. ? moteEnclosure(q, sun) : 0.;
  float lit = direct > 0. ? direct * moteBeam(moteSun(q), enclosure) : 0.;
  vec3 shade = mix(vec3(.018, .10, .11), vec3(.025, .046, .040), smoothstep(-.07, .18, mu));
  vec3 p = eyeM + q;
  vec2 st = WORLD_RADIUS_M * vec2(dot(p, faceAxisU(chartFace)), dot(p, faceAxisV(chartFace))) /
            dot(p, faceOrigin(chartFace));
  float habitat = max(0., textureLod(fineGround, .5 + (st - chartCentre) / (128. * 6.), 0.).a);
  float window = (1. - smoothstep(.34, .48, reach)) *
                 (shell == 0 ? smoothstep(.45, 1.3, range)
                             : shell == 1 ? smoothstep(.4, 1.9, range) : smoothstep(2., 5., range));
  // The spores of the humid forest are the middle shell alone.
  float spores = shell == 1 ? strength * habitat : 0.;
  float cosine = dot(q / max(.001, range), sun);
  float forward = pow(max(cosine, 0.), 5.);
  // A tumbling grain catches the star unevenly: slow, per-mote, never per-frame.
  float tumble = .66 + .34 * sin(driftPhase * (19. + 23. * seed.y) + seed.x * 41.);
  // Humid-forest spores follow their habitat chart; the dry aerosol of every
  // other land biome is everywhere and shows by forward scattering.
  radiance = (moteRadiance(spores * window, coverage, lit, vec3(3.45, 2.28, .78), shade,
                           monsoon * vec2(.78, 3.2), forward) *
                  (.45 + .55 * seed.x) +
              moteRadiance(airAmount * window, coverage, lit * moteReach(range, enclosure), sunTint,
                           shade, vec2(-1., 1.),
                           motePhase(cosine, sparkle)) *
                  (.42 + .58 * seed.x)) *
             tumble;
  if (nightW > 0. && shell == 1) {
    // Tasteful, softly pulsing nocturnal bioluminescent spores drifting in the
    // humid jungle understory, strictly gated by nightW (zero in daytime).
    float pick = random(id + 551u);
    float glowShare = smoothstep(.46, .92, pick);
    float pulse = .42 + .58 * (.5 + .5 * sin(driftPhase * 11. + seed.x * 37.7 + seed.y * 19.3));
    vec3 bioTint = mix(vec3(.08, .98, .76), vec3(.52, 1.00, .34), random(id + 883u));
    float nightFade = strength * habitat * smoothstep(.35, 1.5, range) *
                      (1. - smoothstep(.34, .48, reach));
    radiance += bioTint * (nightW * nightFade * coverage * coverage * glowShare * pulse *
                           (.85 + 1.55 * monsoon));
  }
}
)GLSL";

// Focused motes are Gaussian dots; out-of-focus ones are flat discs with a
// faint bright rim. Both integrate to the same flux over the quad.
inline constexpr char moteKernelGLSL[] = R"GLSL(
float moteSharp(float r2) { return exp(-3.5 * r2) * (1. - smoothstep(.65, 1., r2)); }
float moteLens(float r2) {
  return .324 * (1. - smoothstep(.80, 1., r2)) * (.82 + .30 * smoothstep(.35, .9, r2));
}
)GLSL";

inline const std::string moteFragment = std::string("#version 460 core\n") + moteKernelGLSL + R"GLSL(
layout(binding = 0) uniform sampler2D sceneDepth;
uniform float nearM;
in vec2 disc;
flat in float viewDepth, defocus;
flat in vec3 radiance;
out vec4 color;
void main() {
  float r2 = dot(disc, disc);
  float raw = texelFetch(sceneDepth, ivec2(gl_FragCoord.xy), 0).r;
  float behind = nearM / max(1e-12, raw);
  // Against open sky a lit grain has nothing dark to show on.
  float backdrop = 1. - .85 * smoothstep(600., 3000., behind);
  color = vec4(radiance * (backdrop * smoothstep(0., .32, behind - viewDepth) *
                           mix(moteSharp(r2), moteLens(r2), defocus)), 0.);
}
)GLSL";

// Detached leaves and seed tufts. Two populations share one draw: leaves
// fall and rock, tufts hang on the wind. Each wraps in a 32 m cell around
// the eye and takes its own shadow-map sample.
inline const std::string litterVertex =
    std::string("#version 460 core\n") + faceFrameGLSL + mistShadow + windGLSL + hashGLSL + R"GLSL(
layout(binding = 9) uniform sampler2D fineGround;
uniform int chartFace;
uniform vec2 chartCentre;
uniform vec3 eyeM;
uniform vec3 forwardDir, rightVec, upVec, sun, radial;
uniform vec3 leafWrap, tuftWrap;
uniform vec2 cameraJitter, projection, pixel;
uniform float clock, amount, leafShare;
uniform vec3 leafA, leafB;
out vec2 card;
flat out float viewDepth, opacity, leaf, tone;
flat out vec3 lightFront, lightBack, tint;
void main() {
  uint id = uint(gl_InstanceID) * 2654435761u + 977u;
  vec3 seed = vec3(random(id), random(id + 1947u), random(id + 7213u));
  float kind = random(id + 311u);
  leaf = float(kind < leafShare);
  const float span = 32.;
  vec3 q = mod(span * seed - (leaf > .5 ? leafWrap : tuftWrap) + .5 * span, span) - .5 * span;
  vec3 along = windFlow(radial), across = cross(radial, along);
  float gust = passingGust(q);
  float beat = clock * mix(1.3, 2.4, seed.x) + 6.283 * seed.y;
  // A falling leaf rocks side to side as it sheds lift; a tuft bobs.
  float rock = sin(beat);
  q += along * (gust * 1.6) + across * (mix(.10, .34, leaf) * rock) +
       radial * (mix(.12, .05, leaf) * cos(2. * beat + seed.z * 6.283));
  float range = length(q);
  viewDepth = dot(q, forwardDir);
  // Tumbling frame: a fixed random spin axis, rocked by the same beat.
  vec3 spin = normalize(vec3(seed.z, seed.x, seed.y) * 2. - 1. + .001);
  vec3 a = normalize(cross(spin, radial + .31 * spin.yzx));
  vec3 b = cross(spin, a);
  float roll = mix(.9, 1.5, leaf) * rock + clock * mix(.5, .22, leaf) * (seed.y - .5) * 6. + 6.283 * seed.z;
  vec3 lengthwise = spin, widthwise = a * cos(roll) + b * sin(roll);
  vec3 normal = cross(lengthwise, widthwise);
  float size = leaf > .5 ? mix(.055, .12, random(id + 123u)) : mix(.018, .034, random(id + 123u));
  vec2 extent = leaf > .5 ? vec2(size, size * .46) : vec2(size);
  // Hold at least 1.1 pixels and thin the opacity instead of flickering.
  float minM = 1.1 * pixel.y * max(viewDepth, .05) / projection.y;
  float cover = min(1., extent.y / minM);
  extent = max(extent, vec2(minM));
  vec2 corners[4] = vec2[](vec2(-1,-1), vec2(1,-1), vec2(-1,1), vec2(1,1));
  card = corners[gl_VertexID];
  vec3 pos = q + lengthwise * (card.x * extent.x) + widthwise * (card.y * extent.y);
  float depth = dot(pos, forwardDir);
  gl_Position = vec4(vec2(dot(pos, rightVec), dot(pos, upVec)) * projection + cameraJitter * depth,
                     0., depth);
  vec3 p = eyeM + q;
  vec2 st = WORLD_RADIUS_M * vec2(dot(p, faceAxisU(chartFace)), dot(p, faceAxisV(chartFace))) /
            dot(p, faceOrigin(chartFace));
  float habitat = max(0., textureLod(fineGround, .5 + (st - chartCentre) / (128. * 6.), 0.).a);
  // Leaves need a tree nearby; seed tufts travel anywhere.
  float present = leaf > .5 ? smoothstep(.12, .45, habitat) : 1.;
  // Thin the population by biome without moving the survivors.
  present *= step(random(id + 59u), amount);
  opacity = present * cover * smoothstep(.5, 1.6, range) * (1. - smoothstep(10., 15.5, range));
  float mu = dot(radial, sun);
  float lit = smoothstep(.012, .14, mu) * mistSun(q);
  vec3 sunCol = mix(vec3(.94, .50, .29), vec3(1.22, 1.12, .96), smoothstep(-.01, .27, mu)) * lit;
  vec3 sky = mix(vec3(.010, .016, .026), vec3(.15, .21, .25), smoothstep(-.09, .22, mu));
  float facing = dot(normal, sun);
  // The side that faces the star reflects it; the other side glows through.
  lightFront = sunCol * max(facing, 0.) + sky;
  lightBack = sunCol * max(-facing, 0.) + sky;
  // Front is the +normal side as seen by the eye.
  if (dot(normal, q) > 0.) { vec3 swap = lightFront; lightFront = lightBack; lightBack = swap; }
  tone = random(id + 401u);
  tint = leaf > .5 ? mix(leafA, leafB, smoothstep(.15, .85, tone)) : mix(leafB, vec3(.86, .84, .78), .55);
}
)GLSL";

inline constexpr char litterFragment[] = R"GLSL(#version 460 core
layout(binding = 0) uniform sampler2D sceneDepth;
uniform float nearM;
in vec2 card;
flat in float viewDepth, opacity, leaf, tone;
flat in vec3 lightFront, lightBack, tint;
out vec4 color;
void main() {
  float raw = texelFetch(sceneDepth, ivec2(gl_FragCoord.xy), 0).r;
  float gap = nearM / max(1e-12, raw) - viewDepth;
  if (opacity <= 0. || gap <= 0.) discard;
  float alpha, vein = 0.;
  if (leaf > .5) {
    // Pointed blade with a short stalk: width swells behind the middle.
    float along = card.x * .5 + .5;
    float width = sin(3.14159 * pow(along, .72)) * (.96 - .22 * along);
    float edge = fwidth(card.y) + .02;
    alpha = smoothstep(width + edge, width - edge, abs(card.y)) * step(.02, along);
    vein = (1. - smoothstep(0., .10 + edge, abs(card.y))) * .35;
  } else {
    // Seed tuft: a soft radial pappus around a dark grain.
    float r = length(card);
    float rays = .55 + .45 * cos(9. * atan(card.y, card.x) + 6.283 * tone);
    alpha = (1. - smoothstep(.25, 1., r)) * rays * .8 + (1. - smoothstep(.10, .22, r));
    vein = (1. - smoothstep(.10, .22, r)) * .6;
  }
  alpha = clamp(alpha, 0., 1.) * opacity * smoothstep(0., .15, gap);
  if (alpha < .004) discard;
  vec3 albedo = tint * (1. - vein);
  // Thin tissue passes about half of the far side's light, tinted warm.
  vec3 through = pow(max(tint, vec3(.004)), vec3(.6)) * vec3(1.05, .90, .50) * mix(.30, .46, leaf);
  vec3 lit = albedo * lightFront + through * lightBack * (1. - vein);
  color = vec4(lit, alpha);
}
)GLSL";

// Overhead gliders: a 13-triangle plate bird per instance. Wing joints fold
// with the stroke; feather slots and translucent trailing edges are drawn in
// the fragment stage and fade out with pixel footprint.
inline const std::string gliderVertex =
    std::string("#version 460 core\n#define MAX_GLIDERS ") + std::to_string(maxGliders) + "\n" +
    mistShadow + R"GLSL(
uniform vec4 gliderA[MAX_GLIDERS]; // eye-relative metres, half span
uniform vec4 gliderB[MAX_GLIDERS]; // forward, stroke angle
uniform vec4 gliderC[MAX_GLIDERS]; // up, raptor share
uniform vec3 forwardDir, rightVec, upVec, sun, radial;
uniform vec2 cameraJitter, projection, pixel;
out vec3 wing;        // span 0..1, chord 0 leading..1 trailing, part: 0 wing, 1 body, 2 tail
flat out float viewDepth, fade, raptor;
flat out vec3 lightTop, lightUnder, glow;
// Plan view, right half: x outboard, y forward, in half spans.
const vec2 rootLead = vec2(.05, .17), rootTrail = vec2(.05, -.21);
const vec2 wristLead = vec2(.46, .22), wristTrail = vec2(.46, -.15);
const vec2 tipLead = vec2(1., .05), tipTrail = vec2(.97, -.11);
void main() {
  vec4 A = gliderA[gl_InstanceID], B = gliderB[gl_InstanceID], C = gliderC[gl_InstanceID];
  raptor = C.w;
  int v = gl_VertexID;
  vec2 plan;
  vec3 uvw;
  if (v < 24) {
    int k = v % 12;
    float side = v < 12 ? 1. : -1.;
    // Pointed wings sweep the hand back and narrow the tip.
    vec2 tl = mix(vec2(1., -.16), tipLead, raptor), tt = mix(vec2(.99, -.21), tipTrail, raptor);
    vec2 wl = mix(vec2(.40, .20), wristLead, raptor), wt = mix(vec2(.40, -.10), wristTrail, raptor);
    vec2 pts[6] = vec2[](rootLead, rootTrail, wl, wt, tl, tt);
    const int order[12] = int[](0, 1, 2, 2, 1, 3, 2, 3, 4, 4, 3, 5);
    int corner = order[k];
    plan = pts[corner] * vec2(side, 1.);
    uvw = vec3(corner < 2 ? 0. : corner < 4 ? .46 : 1., float(corner & 1), 0.);
  } else if (v < 36) {
    vec2 pts[6] = vec2[](vec2(0., .38), vec2(-.058, .13), vec2(.058, .13),
                         vec2(-.050, -.19), vec2(.050, -.19), vec2(0., -.25));
    const int order[12] = int[](0, 1, 2, 1, 3, 2, 2, 3, 4, 3, 5, 4);
    plan = pts[order[v - 24]];
    uvw = vec3(0., 0., 1.);
  } else {
    vec2 spread = mix(vec2(.10, -.44), vec2(.15, -.52), raptor);
    vec2 pts[3] = vec2[](vec2(0., -.15), vec2(-spread.x, spread.y), vec2(spread.x, spread.y));
    plan = pts[v - 36];
    uvw = vec3(abs(plan.x) / spread.x, v == 36 ? 0. : 1., 2.);
  }
  // Soaring dihedral plus the stroke; the hand lags and overshoots the arm.
  float arm = .10 + B.w, hand = .16 + 1.7 * B.w - .10;
  float x = abs(plan.x);
  float lift = uvw.z > .5 ? 0. : (x <= .46 ? x * arm : .46 * arm + (x - .46) * hand);
  vec3 side = cross(B.xyz, C.xyz);
  vec3 pos = A.xyz + A.w * (side * plan.x + B.xyz * plan.y + C.xyz * lift);
  float range = length(A.xyz);
  viewDepth = dot(pos, forwardDir);
  gl_Position = vec4(vec2(dot(pos, rightVec), dot(pos, upVec)) * projection +
                     cameraJitter * viewDepth, 0., viewDepth);
  wing = uvw;
  // Below about three pixels of span a bird dissolves instead of sparkling.
  float spanPx = 2. * A.w * projection.y / (max(dot(A.xyz, forwardDir), 1.) * pixel.y);
  fade = smoothstep(1.4, 3.2, spanPx) * (1. - smoothstep(600., 800., range)) * exp(-range / 2600.);
  float mu = dot(radial, sun);
  float lit = smoothstep(.012, .14, mu) * mistSun(A.xyz);
  vec3 sunCol = mix(vec3(.94, .50, .29), vec3(1.22, 1.12, .96), smoothstep(-.01, .27, mu)) * lit;
  vec3 sky = mix(vec3(.010, .016, .026), vec3(.15, .21, .25), smoothstep(-.09, .22, mu));
  float above = dot(C.xyz, sun);
  lightTop = sunCol * max(above, 0.) + sky;
  lightUnder = sunCol * max(-above, 0.) + sky * .55;
  // Star behind the wing as seen by the eye: flight feathers pass warm light.
  vec3 toEye = -A.xyz / max(range, 1.);
  float behind = max(above, 0.) * max(-dot(C.xyz, toEye), 0.);
  float halo = pow(max(dot(-toEye, sun), 0.), 4.);
  glow = sunCol * vec3(1.0, .64, .30) * (.55 * behind + .9 * halo * max(above, 0.));
  // The eye below the wing sees the underside.
  if (dot(C.xyz, toEye) > 0.) { lightUnder = lightTop; glow = vec3(0.); }
}
)GLSL";

inline constexpr char gliderFragment[] = R"GLSL(#version 460 core
layout(binding = 0) uniform sampler2D sceneDepth;
uniform float nearM;
in vec3 wing;
flat in float viewDepth, fade, raptor;
flat in vec3 lightTop, lightUnder, glow;
out vec4 color;
void main() {
  float raw = texelFetch(sceneDepth, ivec2(gl_FragCoord.xy), 0).r;
  float gap = nearM / max(1e-12, raw) - viewDepth;
  if (fade <= 0. || gap <= 0.) discard;
  float alpha = 1., thin = 0.;
  if (wing.z < .5) {
    float span = wing.x, chord = wing.y;
    float grain = fwidth(span) + fwidth(chord);
    // Scalloped trailing edge of the secondaries.
    float scallop = .5 + .5 * cos(span * 56.);
    float trailing = 1. - .10 * scallop * (1. - smoothstep(.02, .10, grain));
    alpha = smoothstep(trailing + grain, trailing - grain, chord);
    // Primary feather slots open the outer quarter of a soaring wing.
    float slots = smoothstep(.76, .92, span) * raptor;
    float finger = smoothstep(.30, .46, abs(fract(chord * 5.2 + .15) - .5) * 2.);
    float resolved = 1. - smoothstep(.05, .16, fwidth(chord) * 5.2);
    alpha *= mix(1., mix(.62, finger, resolved), slots);
    thin = smoothstep(.42, 1., chord) * (.35 + .65 * span);
  } else if (wing.z > 1.5) {
    float grain = fwidth(wing.y);
    alpha = smoothstep(1. + grain, 1. - grain, wing.y + .06 * cos(wing.x * 9.));
    thin = smoothstep(.45, 1., wing.y) * .8;
  }
  alpha *= fade * smoothstep(0., .6, gap);
  if (alpha < .004) discard;
  vec3 plumage = mix(vec3(.060, .052, .046), vec3(.034, .028, .024), raptor);
  color = vec4(plumage * lightUnder + glow * thin * .42, alpha);
}
)GLSL";
} // namespace planet::mundane
