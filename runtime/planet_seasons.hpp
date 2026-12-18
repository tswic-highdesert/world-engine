#pragma once
#include "planet_ecosystem.hpp"
#include "planet_weather_model.hpp"

namespace planet {
struct ClimateCell {
  Axis center;
  float elevationM, landFraction, coastalScore, slopeMean;
  float baseWet, baseDry, foldBelt, baseNutrients, oceanProximity;
  float nursery = 0, upwelling = 0, vent = 0;
};
struct SeasonalClimate {
  float tempC, snowpackM, soilMoisture, droughtFire;
};
struct SeasonalFlora {
  float forageBiomass, phenology, canopyVitality, nutrientFlux;
};
// Second bank of climate texture layers, interpolated independently of drought.
struct Disturbance {
  float burnIntensity = 0, charScar = 0, successionAge = 0, grazingWear = 0;
};
static_assert(sizeof(Disturbance) == 4 * sizeof(float));
struct SeasonState {
  SeasonalClimate climate;
  SeasonalFlora flora;
};
static_assert(sizeof(SeasonalClimate) == 4 * sizeof(float) &&
              sizeof(SeasonalFlora) == 4 * sizeof(float));

// The same coordinate warp, border taps and interpolation weights run on the
// CPU and in all draw passes. The missing diagonal at a cube corner belongs
// equally to the three faces that meet there.
namespace field {
struct SeasonPair {
  vec4 climate, flora;
};
struct SeasonHost {
  const std::vector<SeasonalClimate> &climate;
  const std::vector<SeasonalFlora> &flora;
  const std::vector<Disturbance> &disturbance;
  SeasonPair seasonFetch(int face, int x, int y, int source) const {
    int i = (face * 64 + y) * 64 + x;
    if (source == 3) {
      auto d = disturbance[i];
      return {{d.burnIntensity, d.charScar, d.successionAge, d.grazingWear}, {}};
    }
    auto c = climate[i];
    auto f = flora[i];
    return {{c.tempC, c.snowpackM, c.soilMoisture, c.droughtFire},
            {f.forageBiomass, f.phenology, f.canopyVitality, f.nutrientFlux}};
  }
};
#define SEASON_SAMPLING(...)                                                   \
  struct SeasonSampler : SeasonHost {                                          \
    __VA_ARGS__                                                                \
  };                                                                           \
  inline constexpr char seasonSamplingSource[] = #__VA_ARGS__;
SEASON_SAMPLING(
    vec3 seasonWarp(vec3 d) {
      d = normalize(d);
      vec3 p = vec3(d.y, d.z, d.x);
      vec3 bend = vec3(sin(29.7f*p.x + 1.8f*sin(53.1f*d.z)),
                       sin(33.1f*p.y + 1.6f*sin(47.3f*d.x)),
                       sin(26.9f*p.z + 1.7f*sin(51.7f*d.y)));
      vec3 fine = vec3(sin(142.f*p.x+2.1f*bend.z),sin(165.f*p.y+1.8f*bend.x),
                       sin(127.f*p.z+2.3f*bend.y));
      return d + bend*.0043f + fine*.0019f;
    } vec3 seasonFace(vec3 d) {
      float x = abs(d.x), y = abs(d.y), z = abs(d.z);
      if (x >= y && x >= z)
        return d.x > 0.f ? vec3(-d.z / x, -d.y / x, 0.f)
                         : vec3(d.z / x, -d.y / x, 1.f);
      if (y >= z)
        return d.y > 0.f ? vec3(d.x / y, d.z / y, 2.f)
                         : vec3(d.x / y, -d.z / y, 3.f);
      return d.z > 0.f ? vec3(d.x / z, -d.y / z, 4.f)
                       : vec3(-d.x / z, -d.y / z, 5.f);
    } vec3 seasonDirection(int f, float u, float v) {
      if (f == 0)
        return vec3(1.f, -v, -u);
      if (f == 1)
        return vec3(-1.f, -v, u);
      if (f == 2)
        return vec3(u, 1.f, v);
      if (f == 3)
        return vec3(u, -1.f, -v);
      return f == 4 ? vec3(u, -v, 1.f) : vec3(-u, -v, -1.f);
    } SeasonPair seasonMix(SeasonPair a, SeasonPair b, float t) {
      SeasonPair s;
      s.climate = mix(a.climate, b.climate, t);
      s.flora = mix(a.flora, b.flora, t);
      return s;
    } SeasonPair seasonEdge(int f, int x, int y, int source) {
      vec3 p = seasonFace(seasonDirection(f, (float(x) + .5f) / 32.f - 1.f,
                                          (float(y) + .5f) / 32.f - 1.f));
      return seasonFetch(int(p.z), int(clamp((p.x + 1.f) * 32.f, 0.f, 63.f)),
                         int(clamp((p.y + 1.f) * 32.f, 0.f, 63.f)), source);
    } SeasonPair seasonTap(int f, int x, int y, int source) {
      bool edgeX = x < 0 || x >= 64, edgeY = y < 0 || y >= 64;
      if (!edgeX && !edgeY)
        return seasonFetch(f, x, y, source);
      if (edgeX && edgeY) {
        int i = int(clamp(float(x), 0.f, 63.f)),
            j = int(clamp(float(y), 0.f, 63.f));
        return seasonMix(seasonMix(seasonEdge(f, x, j, source),
                                   seasonEdge(f, i, y, source), .5f),
                         seasonFetch(f, i, j, source), 1.f / 3.f);
      }
      return seasonEdge(f, x, y, source);
    } SeasonPair sampleFieldGrid(vec3 direction, int source) {
      vec3 p = seasonFace(seasonWarp(direction));
      float u = (p.x + 1.f) * 32.f - .5f, v = (p.y + 1.f) * 32.f - .5f;
      int f = int(p.z), x = int(floor(u)), y = int(floor(v));
      return seasonMix(seasonMix(seasonTap(f, x, y, source),
                                 seasonTap(f, x + 1, y, source), u - float(x)),
                       seasonMix(seasonTap(f, x, y + 1, source),
                                 seasonTap(f, x + 1, y + 1, source),
                                 u - float(x)),
                       v - float(y));
    } SeasonPair sampleSeasonGrid(vec3 direction) {
      return sampleFieldGrid(direction, 0);
    })
#undef SEASON_SAMPLING
} // namespace field
inline const std::string seasonGridGLSL = std::string(R"GLSL(
#ifdef CULL_CLIMATE
layout(binding=26) uniform sampler2DArray climateGridTex; // Hi-Z occupies 30 during culling
#else
layout(binding=30) uniform sampler2DArray climateGridTex;
#endif
layout(binding=31) uniform sampler2DArray floraGridTex;
struct SeasonPair { vec4 climate, flora; };
#ifdef FAUNA_OVERLAY
layout(binding=24) uniform sampler2DArray faunaDensityTex;
layout(binding=25) uniform sampler2DArray faunaFlowTex;
// Only the weather resolve declares this buffer. Independent of density and
// bulk velocity, these are the nutrient surplus and the kites' own flight.
layout(std430,binding=8) readonly buffer ScavengingField { vec4 scavenging[]; };
vec3 seasonDirection(int f,float u,float v);
#endif
SeasonPair seasonFetch(int face, int x, int y,int source) {
  ivec3 p=ivec3(x,y,face);
  if(source==3)
    return SeasonPair(texelFetch(climateGridTex,p+ivec3(0,0,6),0),vec4(0));
#ifdef FAUNA_OVERLAY
  if(source==4)
    return SeasonPair(vec4(0),scavenging[24576+(face*64+y)*64+x]);
  if(source==2)
    return SeasonPair(scavenging[(face*64+y)*64+x],vec4(0));
  if(source==1) {
    vec4 flow=texelFetch(faunaFlowTex,p,0);
    vec2 uv=(vec2(x,y)+.5)/32.-1.;
    vec3 n=normalize(seasonDirection(face,uv.x,uv.y));
    vec3 u=face==0?vec3(0,0,-1):face==1?vec3(0,0,1):face==5?vec3(-1,0,0):vec3(1,0,0);
    vec3 east=normalize(u-n*dot(u,n)),north=cross(n,east);
    vec3 world=(east*flow.x+north*flow.y)*(flow.z/max(.00001,length(flow.xy)));
    return SeasonPair(texelFetch(faunaDensityTex,p,0),vec4(world,flow.w));
  }
#endif
  return SeasonPair(texelFetch(climateGridTex,p,0),texelFetch(floraGridTex,p,0));
}
)GLSL") + field::seasonSamplingSource + R"GLSL(
// Smooth value noise in world metres. The char boundary crosses mesh, plant
// and cubemap edges in one coordinate system.
float fireHash(vec3 p) {
  vec3 h=fract(p*vec3(.1031,.11369,.13787));
  h+=dot(h,h.yzx+27.17);
  return fract((h.x+h.y)*h.z);
}
float fireNoise(vec3 p) {
  vec3 i=floor(p), f=fract(p);
  f=f*f*(3.-2.*f);
  vec4 a=vec4(fireHash(i),fireHash(i+vec3(0,1,0)),fireHash(i+vec3(0,0,1)),fireHash(i+vec3(0,1,1)));
  i.x+=1.;
  vec4 b=vec4(fireHash(i),fireHash(i+vec3(0,1,0)),fireHash(i+vec3(0,0,1)),fireHash(i+vec3(0,1,1)));
  a=mix(a,b,f.x);
  return mix(mix(a.x,a.y,f.y),mix(a.z,a.w,f.y),f.z);
}
// Fine fire detail at centimetre scale. Six hundred kilometres from the
// planet centre a float resolves only ~4 cm, so a single world coordinate
// quantizes these octaves into blocks. Split the point into a 1024 m aligned
// origin and a small local offset. With frequencies in 1/1024 steps the
// origin lands exactly on the lattice; the lattice repeats every 4096 cells.
float fireNoiseSplit(vec3 origin,vec3 local,float frequency) {
  vec3 p=mod(origin*frequency,4096.)+local*frequency;
  vec3 i=floor(p), f=fract(p);
  f=f*f*(3.-2.*f);
  vec3 j=mod(i+vec3(1),4096.);
  i=mod(i,4096.);
  vec4 a=vec4(fireHash(i),fireHash(vec3(i.x,j.y,i.z)),fireHash(vec3(i.x,i.y,j.z)),fireHash(vec3(i.x,j.yz)));
  vec4 b=vec4(fireHash(vec3(j.x,i.yz)),fireHash(vec3(j.xy,i.z)),fireHash(vec3(j.x,i.y,j.z)),fireHash(j));
  a=mix(a,b,f.x);
  return mix(mix(a.x,a.y,f.y),mix(a.z,a.w,f.y),f.z);
}
// origin: a multiple of 1024 m; origin + local: the world point in metres.
vec2 fireSurface(vec3 origin,vec3 local,vec4 disturbance,float footprint) {
  if(max(disturbance.x,disturbance.y)<.002) return vec2(0);
  vec3 metres=origin+local;
  float broad=fireNoise(metres*.063);
  float vein=mix(fireNoiseSplit(origin,local,1.3125),.5,smoothstep(.2,1.1,footprint));
  float margin=.62*broad+.26*vein+.12*fireNoise(metres*.0097)-.47;
  float scar=disturbance.y*smoothstep(-.18,.08,margin);
  float coals=mix(fireNoiseSplit(origin,local,7.3125),.5,smoothstep(.04,.26,footprint));
  // Glowing coals break up along the front instead of tracing every contour.
  float ember=(1.-smoothstep(.003,.026,abs(margin)))*smoothstep(.42,.74,vein)
              *smoothstep(.40,.78,coals);
  return vec2(scar,disturbance.x*ember*(1.-smoothstep(.4,2.,footprint)));
}
vec3 seasonPigment(vec3 color,SeasonPair s,vec3 dir,float height) {
  float deciduous=smoothstep(.10,.54,abs(dir.z)+max(0.,height)*.00011);
  float phase=s.flora.y;
  float spring=smoothstep(.22,.32,phase)*(1.-smoothstep(.43,.54,phase));
  float autumn=smoothstep(.72,.85,phase)*(1.-smoothstep(.94,1.,phase));
  float dormant=(1.-smoothstep(.16,.32,phase))+smoothstep(.94,1.,phase);
  float value=dot(color,vec3(.27,.61,.12));
  vec3 fresh=color*mix(vec3(.78,1.12,.77),vec3(1.22,1.44,.67),spring);
  vec3 rust=value*mix(vec3(1.70,.70,.22),vec3(2.28,.98,.27),s.flora.x);
  vec3 straw=value*vec3(1.37,1.06,.68);
  return mix(mix(mix(color,fresh,.42+.58*s.flora.x),rust,deciduous*autumn),
             straw,clamp(deciduous*dormant*.75+s.climate.w,0.,1.));
}
)GLSL";

namespace seasons_model {
inline float sat(float x) { return std::clamp(x, 0.f, 1.f); }
inline float insolation(float z, float decl) {
  float a = z * std::sin(decl),
        b = std::sqrt(std::max(0.f, 1.f - z * z)) * std::cos(decl);
  float h = std::acos(std::clamp(-a / std::max(.000001f, b), -1.f, 1.f));
  return std::max(0.f, float((h * a + b * std::sin(h)) / pi));
}
struct Forcing {
  std::array<float, 129> light;
  double seconds;
  float phase, itcz;
  V3 afternoon;
  Forecast storms;
  Forcing(double seconds, const MoistureSource &moisture)
      : seconds(seconds), phase(float(seasonPhase(seconds))),
        itcz(std::sin(itczLatitude(seconds))),
        afternoon(sunDirection(seconds - daySeconds / 12)),
        storms(forecastAt(seconds, moisture)) {
    float decl = solarDeclination(seconds);
    for (int i = 0; i <= 128; ++i)
      light[i] = insolation(float(i) / 64 - 1, decl);
  }
};
// Partition water equivalent per step. Melt cannot exceed stored water.
inline float liquidWater(float &snow, float temp, float precip, float light) {
  float frozen = precip * (1 - geology::ease(-1.5f, 2.5f, temp));
  snow += frozen;
  float melt =
      std::min(snow, .0018f * std::max(0.f, temp - .5f) * (.6f + .8f * light));
  snow -= melt;
  // Permanent ice below the four-metre active layer leaves the seasonal budget.
  snow = std::min(snow, 4.f);
  return precip - frozen + melt;
}
inline SeasonState initial(const ClimateCell &cell) {
  return {{8.f, 0, .45f, 0}, {.30f, .5f, .6f, cell.baseNutrients}};
}
inline float droughtStress(const SeasonalClimate &w) {
  return .7f * geology::ease(6.f, 40.f, w.tempC) *
         sat(1.05f - 1.6f * w.soilMoisture);
}
inline void step(const ClimateCell &c, const Forcing &f, SeasonalClimate &w,
                 SeasonalFlora &v) {
  V3 n = c.center.render();
  float band = std::clamp((n.z + 1) * 64.f, 0.f, 128.f);
  int j = std::min(int(band), 127);
  float light = geology::mix(f.light[j], f.light[j + 1], band - j);
  float eq = -17.f + 138.f * light - .0065f * std::max(0.f, c.elevationM) +
             c.baseDry * (light - .25f) * 24.f - 2.f * sat(w.snowpackM * 4) +
             3.f * (1 - c.oceanProximity) * dot(n, f.afternoon);
  eq += world.seed.climateTempBiasC;
  w.tempC +=
      (.25f / geology::mix(2.5f, 14.f, c.oceanProximity)) * (eq - w.tempC);
  v.nutrientFlux += .013f * (c.baseNutrients - v.nutrientFlux);
  float phase = f.phase + (n.z < 0 ? .5f : 0.f);
  phase -= std::floor(phase);
  // Equinox begins green-up, solstice begins summer. Equatorial wet
  // forest retains foliage across the hemispheric phase reversal.
  float local = phase + .25f;
  local -= std::floor(local);
  float deciduous = geology::ease(
      .08f, .48f, std::abs(n.z) + std::max(0.f, c.elevationM) * .00009f);
  v.phenology = geology::mix(.60f, local, deciduous);
  if (c.landFraction < .25f) {
    float bloom = sat((light - .04f) * 2.9f) *
                  (.35f + .45f * c.coastalScore + .20f * v.nutrientFlux);
    bloom = sat(bloom + light * (.65f * c.nursery + .72f * c.upwelling) +
                .18f * c.vent);
    v.forageBiomass += .060f * (bloom - v.forageBiomass);
    w.soilMoisture = 1;
    w.snowpackM = 0;
    w.droughtFire = 0;
    v.canopyVitality = v.forageBiomass;
    return;
  }
  float rain = 0;
  for (int i = 0; i < 4; ++i) {
    // Angular footprint in squared chord distance, sampled from the same
    // advected, water-bearing vortices that generate the weather map.
    float reach = vortices[i].radiusKm / AirColumn::seaRadius;
    float footprint =
        sat(1.f - (2.f - 2.f * dot(n, f.storms.centers[i])) / (reach * reach));
    rain += footprint * footprint * f.storms.water[i].rain;
  }
  float monsoon = sat(1.f - std::abs(n.z - f.itcz) * 4.f);
  float precip = (.0008f + .0055f * c.baseWet + .0018f * c.foldBelt +
                  .0035f * monsoon + .048f * rain) *
                 (1 - .68f * c.baseDry);
  float water = liquidWater(w.snowpackM, w.tempC, precip * world.seed.climateMoistureScale, light);
  float thaw = geology::ease(-2.f, 2.f, w.tempC);
  float evap =
      .002f + .00066f * std::max(0.f, w.tempC) * (.45f + light + c.baseDry);
  w.soilMoisture = sat(w.soilMoisture + 4.f * water * (1 - w.soilMoisture) -
                       thaw * (evap + .018f * c.slopeMean) * w.soilMoisture);
  w.droughtFire = droughtStress(w);
  float growth = geology::ease(2.f, 19.f, w.tempC) *
                 (1 - geology::ease(29.f, 45.f, w.tempC));
  float k = growth * sat(w.soilMoisture * 2.3f) * (.6f + .4f * v.nutrientFlux) *
            (1 - .48f * c.baseDry);
  float b = v.forageBiomass;
  v.forageBiomass =
      sat(b + .065f * b * (1 - b / std::max(.045f, k)) + .004f * k -
          (.018f * (1 - growth) + .026f * w.droughtFire) * b);
  float retain = geology::mix(
      .91f, .16f + .84f * geology::ease(-4.f, 14.f, w.tempC), deciduous);
  v.canopyVitality +=
      .048f * (retain * (1 - .67f * w.droughtFire) - v.canopyVitality);
}
// Quarter-day fuel and mineral budget. Succession age is in solar days.
inline bool combustible(const ClimateCell &c, const SeasonalClimate &w,
                        const SeasonalFlora &v, float rain) {
  return c.landFraction >= .75f && c.elevationM > 0 && w.snowpackM < .015f &&
         rain < .16f && w.soilMoisture < .49f && v.forageBiomass > .026f;
}
inline bool ignite(const ClimateCell &c, const SeasonalClimate &w,
                   const SeasonalFlora &v, Disturbance &d, float rain) {
  // During spread the destination may already carry this tick's scar code.
  float stress = w.droughtFire > .7f ? droughtStress(w) : w.droughtFire;
  if (stress < .14f || d.charScar > .48f || d.burnIntensity > 0 ||
      !combustible(c, w, v, rain))
    return false;
  d.burnIntensity = .68f;
  return true;
}
inline void burnStep(const ClimateCell &c, SeasonalClimate &w, SeasonalFlora &v,
                     Disturbance &d, float rain) {
  d.grazingWear *= .987f;
  if (!combustible(c, w, v, rain))
    d.burnIntensity = 0;
  if (d.burnIntensity > 0) {
    float consumed = std::min(v.forageBiomass, .022f + .17f * d.burnIntensity);
    v.forageBiomass -= consumed;
    v.canopyVitality *= 1.f - .46f * d.burnIntensity;
    v.nutrientFlux = sat(v.nutrientFlux + 1.35f * consumed);
    d.charScar = sat(d.charScar + 2.8f * consumed);
    d.successionAge = 0;
    d.burnIntensity =
        v.forageBiomass > .026f ? sat(d.burnIntensity + .12f) : 0.f;
  } else if (d.charScar > 0) {
    d.successionAge += .25f;
    float growth = geology::ease(0.f, 17.f, w.tempC) * w.soilMoisture;
    d.charScar *= .997f - .007f * growth;
    if (d.charScar < .002f)
      d.charScar = 0;
    v.forageBiomass =
        sat(v.forageBiomass + .020f * growth * d.charScar * v.nutrientFlux);
    // Saplings cannot immediately recover mature crown cover.
    v.canopyVitality = std::min(
        v.canopyVitality,
        1.f - d.charScar * (1.f - geology::ease(8.f, 95.f, d.successionAge)));
  }
  float signal = std::max(d.burnIntensity, d.charScar);
  if (signal > 0)
    w.droughtFire = .7f + .3f * signal;
}
} // namespace seasons_model

class ClimateFloraGrid {
public:
  static constexpr int side = 64, faceSize = side * side, count = 6 * faceSize;
  inline static const double &stepSeconds = world.seasonStep;

private:
  static constexpr int warmSteps = 720;
  const Geography &terrain;
  std::vector<ClimateCell> cells;
  struct Layer {
    std::vector<SeasonalClimate> climate = std::vector<SeasonalClimate>(count);
    std::vector<SeasonalFlora> flora = std::vector<SeasonalFlora>(count);
  } living;
  std::vector<Disturbance> disturbance = std::vector<Disturbance>(count);
  std::vector<int> spotFires;
  // Organic surplus above soluble capacity mineralizes over the next season.
  std::vector<float> nutrientReserve = std::vector<float>(count);
  std::function<void()> seedFauna;
  std::function<void(const seasons_model::Forcing &)> stepFauna;
  int64_t tick = 0, epoch = 0;
  bool ready = false;
  MoistureSource evaporation;
  uint64_t revision_ = 0, wearRevision_ = 0;

  void reset(Layer &layer) {
    for (int i = 0; i < count; ++i) {
      disturbance[i] = {};
      nutrientReserve[i] = 0;
      auto s = seasons_model::initial(cells[i]);
      layer.climate[i] = s.climate;
      layer.flora[i] = s.flora;
    }
  }
  void warmClimate(int64_t first, int steps) {
    std::vector<seasons_model::Forcing> weather;
    weather.reserve(steps);
    for (int i = 0; i < steps; ++i)
      weather.emplace_back((first + i) * stepSeconds, evaporation);
    auto run = [&](int face) {
      for (auto &w : weather)
        for (int i = face * faceSize; i < (face + 1) * faceSize; ++i) {
          seasons_model::step(cells[i], w, living.climate[i], living.flora[i]);
        }
    };
    if (steps < 5) {
      for (int f = 0; f < 6; ++f)
        run(f);
    } else {
      std::array<std::future<void>, 6> jobs;
      for (int f = 0; f < 6; ++f)
        jobs[f] = std::async(std::launch::async, run, f);
      for (auto &job : jobs)
        job.get();
    }
  }
  int nearest(V3 d) const {
    field::SeasonSampler sampler{{living.climate, living.flora, disturbance}};
    auto p = sampler.seasonFace(sampler.seasonWarp({d.x, d.y, d.z}));
    return (int(p.z) * side + std::clamp(int((p.y + 1) * 32), 0, 63)) * side +
           std::clamp(int((p.x + 1) * 32), 0, 63);
  }

public:
  explicit ClimateFloraGrid(const Geography &g)
      : terrain(g), cells(count), evaporation([&g](V3 d) {
          auto p = g.sample(d);
          return surfaceMoisture(p.h, p.wet, p.dry);
        }) {
    field::Ecology ecology;
    for (int f = 0; f < 6; ++f)
      for (int y = 0; y < side; ++y)
        for (int x = 0; x < side; ++x) {
          auto &c = cells[(f * side + y) * side + x];
          float u = (x + .5f) / 32 - 1, v = (y + .5f) / 32 - 1;
          c.center = cubeAxis(f, u, v);
          std::array<float, 4> h{};
          for (int k = 0; k < 4; ++k) {
            auto p =
                g.sample(cubeDirection(f, u + ((k & 1) ? .25f : -.25f) / 32,
                                       v + ((k & 2) ? .25f : -.25f) / 32));
            h[k] = p.h;
            c.elevationM += .25f * p.h;
            c.landFraction += p.h >= 0 ? .25f : 0.f;
            c.baseWet += .25f * p.wet;
            c.baseDry += .25f * p.dry;
            c.foldBelt += .25f * p.belt;
          }
          V3 n = c.center.render();
          float span = radius / 64.f / std::sqrt(1 + u * u + v * v);
          c.slopeMean = (std::abs(h[1] - h[0]) + std::abs(h[2] - h[0]) +
                         std::abs(h[3] - h[1]) + std::abs(h[3] - h[2])) /
                        (4 * span);
          int mx = 1 + (x * 2 + 1) * Geography::intervals / (2 * side),
              my = 1 + (y * 2 + 1) * Geography::intervals / (2 * side);
          float shoreKm = std::abs(
              g.macroC[(f * Geography::macroSide + my) * Geography::macroSide +
                       mx][0]);
          c.coastalScore = std::max(std::exp(-shoreKm / 32.f),
                                    4 * c.landFraction * (1 - c.landFraction));
          c.oceanProximity =
              1 - c.landFraction * (1 - std::exp(-shoreKm / 64.f));
          field::vec3 pos{n.x, n.y, n.z};
          auto soil = ecology.evaluateSoil(pos, pos, c.elevationM, c.slopeMean,
                                           0, c.baseWet, c.baseDry, c.foldBelt,
                                           -c.elevationM);
          c.baseNutrients = soil.nutrients;
          if (c.landFraction < 1.f) {
            // Sample submerged quadrants individually. A shallow reef can share
            // its 13 km climate cell with a continental slope.
            float nutrients = 0;
            int wet = 0;
            for (int k = 0; k < 4; ++k) {
              Axis q = cubeAxis(f, u + ((k & 1) ? .25 : -.25) / 32,
                                v + ((k & 2) ? .25 : -.25) / 32);
              auto bed = g.terrain.ground({q.x, q.y, q.z}, 18.f);
              if (bed.h >= 0)
                continue;
              float depth = -bed.h;
              float shelf = geology::ease(60.f, 170.f, depth) *
                            (1.f - geology::ease(260.f, 820.f, depth));
              auto m = ecology.evaluateMarine(pos, pos, depth, c.slopeMean, 0,
                                              bed.cover.y, bed.cover.z, shelf,
                                              c.baseWet * c.coastalScore);
              auto reef = ecology.evaluateReef(m, depth, c.slopeMean, .5f, .5f);
              c.nursery +=
                  .25f * (reef.reef + reef.kelp + .45f * reef.seagrass);
              c.vent += .25f * reef.vent;
              c.upwelling += .25f * shelf;
              nutrients += m.nutrient;
              ++wet;
            }
            if (wet && c.landFraction < .25f)
              c.baseNutrients = nutrients / wet;
          }
        }
  }
  float bedAt(Axis dir) const { return terrain.elevation(dir); }
  uint64_t wearRevision() const { return wearRevision_; }
  uint64_t revision() const { return revision_; }
  const auto &climateData() const { return living.climate; }
  const auto &floraData() const { return living.flora; }
  void seek(double seconds) { integrateTo(seconds, true); }
  void advanceTo(double seconds) { integrateTo(seconds, false); }

private:
  void stepFires(const seasons_model::Forcing &weather) {
    // Strike from the preceding interval. Rain at the advancing storm front
    // and at its trailing dry lightning footprint can differ.
    for (int storm = 0; storm < 4; ++storm) {
      V3 strike = lightningLocation(storm, weather.seconds - stepSeconds * .5);
      int i = nearest(strike);
      seasons_model::ignite(cells[i], living.climate[i], living.flora[i],
                            disturbance[i],
                            localRain(strike * radius, weather.storms));
    }
    spotFires.clear();
    for (int i = 0; i < count; ++i) {
      auto &d = disturbance[i];
      float &reserve = nutrientReserve[i];
      if (reserve > 0.f) {
        float release =
            std::min(1.f - living.flora[i].nutrientFlux, .012f * reserve);
        living.flora[i].nutrientFlux += release;
        reserve = std::max(0.f, .998f * reserve - release);
        if (reserve < 1.e-6f)
          reserve = 0;
      }
      if (!(d.burnIntensity || d.charScar || d.grazingWear))
        continue;
      V3 n = cells[i].center.render();
      float rain = d.burnIntensity ? localRain(n * radius, weather.storms) : 0;
      seasons_model::burnStep(cells[i], living.climate[i], living.flora[i], d,
                              rain);
      if (d.burnIntensity > .5f) {
        V3 wind = unit(surfaceWind(n, weather.seconds));
        int j = downwindCell(i, wind);
        spotFires.push_back(j);
      }
    }
    for (int j : spotFires) {
      if (seasons_model::ignite(
              cells[j], living.climate[j], living.flora[j], disturbance[j],
              localRain(cells[j].center.render() * radius, weather.storms)))
        living.climate[j].droughtFire =
            .7f + .3f * disturbance[j].burnIntensity;
    }
  }
  void integrateTo(double seconds, bool directSeek) {
    double step = std::floor(seconds / stepSeconds);
    if (!(std::abs(step) < double(INT64_MAX)/2))
      throw std::out_of_range("Season time exceeds the fixed-step calendar");
    int64_t target = int64_t(step);
    // A seek reconstructs from the start of its own epoch, so its result
    // depends only on the target date. A running world always keeps its own
    // trajectory across epoch boundaries, including local animal edits.
    // Bound cold-start cost for remote calendar dates (four-year epochs).
    constexpr int epochSteps = 4 * 120 * 4;
    int offset = int((target % epochSteps + epochSteps) % epochSteps);
    bool sameEpoch = target - offset == epoch;
    if (ready && target == tick && (sameEpoch || !directSeek))
      return;
    if (!ready || target < tick || (directSeek && !sameEpoch)) {
      epoch = target - offset;
      tick = epoch - 80;
      reset(living);
      warmClimate(tick - warmSteps + 1, warmSteps);
      if (seedFauna)
        seedFauna();
      ready = true;
    }
    while (tick < target) {
      seasons_model::Forcing weather(++tick * stepSeconds, evaporation);
      for (int i = 0; i < count; ++i)
        seasons_model::step(cells[i], weather, living.climate[i],
                            living.flora[i]);
      stepFires(weather);
      if (stepFauna)
        stepFauna(weather);
    }
    ++revision_;
  }

public:
  SeasonState sample(V3 dir) const {
    field::SeasonSampler sampler{{living.climate, living.flora, disturbance}};
    auto s = sampler.sampleSeasonGrid({dir.x, dir.y, dir.z});
    return {{s.climate.x, s.climate.y, s.climate.z, s.climate.w},
            {s.flora.x, s.flora.y, s.flora.z, s.flora.w}};
  }
  int downwindCell(int i, V3 wind) const {
    int face = i / faceSize, x = i % side, y = i / side % side;
    Axis origin = cells[i].center;
    int best = i;
    double alignment = -2;
    for (int dy = -1; dy <= 1; ++dy)
      for (int dx = -1; dx <= 1; ++dx) {
        if (dx == 0 && dy == 0)
          continue;
        auto p = cubePoint(cubeDirection(face, (x + .5f + dx) / 32 - 1,
                                         (y + .5f + dy) / 32 - 1));
        int j =
            (p.face * side + std::clamp(int((p.v + 1) * 32), 0, 63)) * side +
            std::clamp(int((p.u + 1) * 32), 0, 63);
        Axis toward = cells[j].center - origin;
        if (j == i)
          continue;
        double score = inner(normalized(toward), axis(wind));
        if (score > alignment) {
          alignment = score;
          best = j;
        }
      }
    return best;
  }
  const auto &disturbanceData() const { return disturbance; }
  field::vec4 disturbanceAt(V3 dir) const {
    field::SeasonSampler sampler{{living.climate, living.flora, disturbance}};
    return sampler.sampleFieldGrid({dir.x, dir.y, dir.z}, 3).climate;
  }
  float fireIntensity(V3 dir) const { return disturbanceAt(dir).x; }
  float charScar(V3 dir) const { return disturbanceAt(dir).y; }
  bool showcaseIgnition(V3 dir, bool includeHistory = false) {
    int front = nearest(dir);
    auto dryFuel = [&](int i) {
      if (cells[i].landFraction < .75f || cells[i].elevationM <= 0)
        return false;
      auto &w = living.climate[i];
      auto &v = living.flora[i];
      w.snowpackM = 0;
      w.soilMoisture = .18f;
      w.droughtFire = .61f;
      v.forageBiomass = std::max(.83f, v.forageBiomass);
      disturbance[i] = {};
      return seasons_model::ignite(cells[i], w, v, disturbance[i], 0);
    };
    auto burn = [&](int i) {
      seasons_model::burnStep(cells[i], living.climate[i], living.flora[i],
                              disturbance[i], 0);
    };
    if (!dryFuel(front))
      return false;
    burn(front);
    burn(front);
    if (includeHistory) {
      // Reconstruct the upwind flank with the same fuel budget and regrowth
      // laws as playback. Its oldest pasture has had a growing season.
      int i = front;
      double now = tick * stepSeconds;
      for (int flank = 1; flank <= 2; ++flank) {
        i = downwindCell(i, surfaceWind(cells[i].center.render(), now) * -1.f);
        if (!dryFuel(i))
          break;
        while (disturbance[i].burnIntensity > 0)
          burn(i);
        int steps = flank == 1 ? 4 : 120;
        for (int k = 1; k <= steps; ++k) {
          seasons_model::Forcing weather(now + (k - steps) * stepSeconds,
                                         evaporation);
          auto &w = living.climate[i];
          auto &v = living.flora[i];
          seasons_model::step(cells[i], weather, w, v);
          seasons_model::burnStep(cells[i], w, v, disturbance[i], 0);
        }
      }
    }
    ++revision_;
    return true;
  }
  void trample(int i, float amount) {
    auto &wear = disturbance[i].grazingWear;
    wear += (1.f - wear) * std::clamp(amount, 0.f, 1.f);
    ++wearRevision_;
  }
  const auto &geographyCells() const { return cells; }
  void coupleFauna(std::function<void()> resetFauna,
                   std::function<void(const seasons_model::Forcing &)> step) {
    seedFauna = std::move(resetFauna);
    stepFauna = std::move(step);
    ready = false;
  }
  float applyGrazing(int i, float amount) {
    auto &biomass = living.flora[i].forageBiomass;
    float consumed = std::clamp(amount, 0.f, biomass);
    biomass -= consumed;
    if (cells[i].landFraction >= .5f)
      trample(i, 1.7f * consumed);
    ++revision_;
    return consumed;
  }
  void applyGrazing(V3 dir, float amount) {
    applyGrazing(nearest(dir), amount);
  }
  void addNutrientPulse(int i, float amount) {
    auto &flux = living.flora[i].nutrientFlux;
    float deposit = std::max(0.f, amount);
    float soluble = std::min(1.f - flux, deposit);
    flux += soluble;
    nutrientReserve[i] += deposit - soluble;
    ++revision_;
  }
  void addNutrientPulse(V3 dir, float amount) {
    addNutrientPulse(nearest(dir), amount);
  }
};
} // namespace planet
