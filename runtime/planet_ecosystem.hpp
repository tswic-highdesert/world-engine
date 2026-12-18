#pragma once
#include "planet_geography.hpp"
#include "planet_rock_forms.hpp"
#include <functional>
#include <unordered_map>

namespace planet::field {
// As in TerrainField, the shader source is the stringification of the C++
// function bodies. The material block needs no atlas or noise sampler.
#define PLANET_ECO_FIELD(Type, Base, Source, ...)                              \
  struct Type : Base {                                                         \
    __VA_ARGS__                                                                \
  };                                                                           \
  inline constexpr char Source[] = #__VA_ARGS__;

// clang-format off
PLANET_ECO_FIELD(Ecology, TerrainField, ecologyGLSL,
struct EcoSoil {
  float depth, moisture, nutrients, litter, bedrock, scree, alluvium, insolation;
};
struct EcoBiome {
  float rainforest, riparian, montane, xerophyte, talus;
  float canopyCover, litter, moss;
};
float ecoSat(float x) { return clamp(x, 0.0f, 1.0f); }
float ecoRamp(float a, float b, float x) {
  float t = ecoSat((x - a) / (b - a));
  return t * t * (3.0f - 2.0f * t);
}
// pos is the radial unit direction, grade is rise/run, curvature is signed
// change in grade across the footprint (+ in hollows). Water depth is the
// signed water surface minus terrain, in metres, including on dry ground.
EcoSoil evaluateSoil(vec3 pos, vec3 normal, float elevation, float grade,
                     float curvature, float wet, float arid, float foldBelt,
                     float waterDepth) {
  EcoSoil s;
  float hollow = ecoSat(curvature), crest = ecoSat(-curvature);
  float pole = pos.z >= 0.0f ? 1.0f : -1.0f;
  float aspect = (pos.z * dot(normal, pos) - normal.z) * pole;
  s.insolation = ecoSat(0.62f - 0.30f * abs(pos.z) + 0.65f * aspect +
                        0.18f * crest - 0.23f * hollow);
  float table = ecoRamp(-38.0f, -0.5f, waterDepth);
  float effGrade = worldReposeScale == 1.0f ? grade : grade / worldReposeScale;
  float level = 1.0f - ecoRamp(0.10f, 0.62f, effGrade);
  float shedding = ecoRamp(0.625f, 1.04f, effGrade);
  s.alluvium = level * ecoSat(0.58f * hollow + 0.52f * table + 0.24f * wet);
  float repose = ecoRamp(0.30f, 0.42f, effGrade) * (1.0f - ecoRamp(0.59f, 0.74f, effGrade));
  s.scree = repose * ecoSat(0.14f * foldBelt + 1.28f * hollow);
  s.bedrock = ecoSat(0.80f * crest + shedding + 0.17f * foldBelt) * (1.0f - s.scree);
  s.depth = (0.06f + 0.72f * level + 0.53f * wet + 0.16f * wet * (1.0f - s.insolation) + 2.85f * s.alluvium) *
            (1.0f - 0.96f * s.bedrock) * (1.0f - 0.76f * s.scree);
  s.moisture = ecoSat(0.06f + 0.78f * wet + 0.65f * table + 0.25f * hollow -
                      0.25f * s.insolation - 0.33f * arid - 0.24f * shedding);
  s.moisture = ecoSat(s.moisture * worldMoisture);
  s.nutrients = ecoSat(0.10f + 0.25f * s.depth + 0.40f * s.alluvium +
                       0.21f * s.moisture - 0.22f * arid);
  s.litter = s.nutrients * s.moisture * (1.0f - s.bedrock) *
             (1.0f - ecoRamp(1350.0f, 2500.0f, elevation));
  return s;
}
float ecoWeight(float viability) {
  float square = viability * viability;
  return square * square;
}
// Seed supply changes continuously across patches. A guild with zero
// viability cannot gain a foothold through competition alone.
struct EcoMarine {
  float light, energy, hard, heat, nutrient, temperature, attenuation;
};
struct EcoReef {
  float seagrass, reef, kelp, sponge, ooze, vent, nodule, cover, canopyHeight;
};
vec3 marineBands() { return vec3(25.0f, 120.0f, 2500.0f); }
EcoMarine evaluateMarine(vec3 pos, vec3 normal, float depth, float grade,
                         float curvature, float hard, float heat, float shelfBreak, float plume) {
  EcoMarine m;
  float turbidity = ecoSat(plume) * exp(-depth / 30.0f);
  float irradiance = ecoSat((0.94f - 0.38f*abs(pos.z)) * dot(pos,normal));
  m.attenuation = 0.04f + 0.25f*turbidity;
  m.light = irradiance * exp(-m.attenuation*depth);
  m.energy = (0.37f + 0.38f*abs(pos.z))*exp(-depth/62.0f);
  m.hard = ecoSat(hard + 0.65f*grade - 0.12f*curvature);
  m.heat = ecoSat(heat);
  m.nutrient = ecoSat(0.32f + 0.52f*shelfBreak + 0.34f*turbidity + heat);
  m.temperature = (28.0f-23.0f*abs(pos.z))*exp(-depth/150.0f) + 2.0f + worldTempBias;
  return m;
}
EcoReef evaluateReef(EcoMarine m, float depth, float grade, float seedA, float seedB) {
  EcoReef r;
  float sunlit = depth > 0.0f && depth <= marineBands().x ? 1.0f : 0.0f;
  float twilight = depth > marineBands().x && depth <= marineBands().y ? 1.0f : 0.0f;
  float deep = depth > marineBands().y ? 1.0f : 0.0f;
  float levelness = 1.0f-ecoRamp(0.12f,0.85f,grade);
  r.seagrass = sunlit*ecoWeight((1.0f-m.hard)*levelness*sqrt(m.light)*(1.0f-0.6f*m.energy));
  r.reef = sunlit*ecoWeight(m.hard*ecoSat(1.8f*sqrt(m.light))*ecoRamp(3.0f,18.0f,m.temperature));
  float stipe = clamp(depth - mix(15.0f,30.0f,seedA),8.0f,60.0f);
  float canopyLight = exp(-m.attenuation*max(0.0f,depth-stipe));
  r.kelp = twilight*ecoWeight((0.25f+0.75f*m.hard)*ecoSat(3.0f*sqrt(canopyLight))*(0.63f+0.37f*m.nutrient));
  r.sponge = twilight*ecoWeight(m.hard*(1.0f-levelness)*(1.0f-m.light));
  r.vent = deep*ecoWeight(m.heat);
  r.ooze = deep*ecoWeight((1.0f-m.hard)*(1.0f-m.heat)*levelness);
  r.nodule = (depth > marineBands().z ? 1.0f : 0.0f)*ecoWeight((1.0f-m.heat)*levelness*ecoSat(seedB));
  float sum = 0.014f+r.seagrass+r.reef+r.kelp+r.sponge+r.vent+r.ooze+r.nodule;
  r.seagrass/=sum; r.reef/=sum; r.kelp/=sum; r.sponge/=sum;
  r.vent/=sum; r.ooze/=sum; r.nodule/=sum;
  r.cover = 1.0f-0.014f/sum;
  r.canopyHeight = twilight*stipe + sunlit*(0.3f+0.6f*seedA);
  return r;
}
EcoBiome evaluateBiome(EcoSoil s, float elevation, float grade, float waterDepth,
                       float arid, float groveSeed, float pocketSeed) {
  EcoBiome b;
  float warm = 1.0f - ecoRamp(580.0f, 1450.0f, elevation - worldTempBias / 0.0065f);
  float forest = ecoRamp(0.26f, 0.65f, s.moisture) * ecoRamp(0.42f, 1.5f, s.depth) *
                 s.nutrients * warm * (1.0f - ecoRamp(0.28f, 0.65f, grade));
  float dryFoot = 1.0f - ecoRamp(-3.0f, 0.2f, waterDepth);
  float shore = ecoRamp(-22.0f, -0.6f, waterDepth) * (1.0f - ecoRamp(0.35f, 2.0f, waterDepth));
  float land = 1.0f - ecoRamp(0.0f, 2.0f, waterDepth);
  float seed = ecoSat(0.72f * groveSeed + 0.28f * pocketSeed);
  float canopy = ecoSat(forest * dryFoot * (0.52f + 0.77f * seed));
  float bank = shore * s.moisture * (0.55f + 0.45f * warm);
  float alpine = land * (1.0f - warm) * (0.3f + 0.7f * ecoSat(s.bedrock + 0.35f / (s.depth + 0.5f))) *
                 (0.55f + 0.45f * (1.0f - s.insolation));
  float xeric = land * arid * (1.0f - s.moisture) * (0.72f + 0.28f * pocketSeed);
  float apron = land * s.scree;
  float sum = 0.014f + ecoWeight(canopy) + ecoWeight(bank) + ecoWeight(alpine) +
              ecoWeight(xeric) + ecoWeight(apron);
  b.rainforest = ecoWeight(canopy) / sum;
  b.riparian = ecoWeight(bank) / sum;
  b.montane = ecoWeight(alpine) / sum;
  b.xerophyte = ecoWeight(xeric) / sum;
  b.talus = ecoWeight(apron) / sum;
  b.canopyCover = ecoSat(b.rainforest * canopy + 0.44f * b.riparian * bank);
  b.litter = land * ecoSat(s.litter * (0.12f + 0.88f * b.canopyCover) + 0.44f * b.canopyCover);
  b.moss = land * s.moisture * (1.0f - s.insolation) * ecoSat(b.canopyCover + 0.65f * b.montane);
  return b;
}
)
// clang-format on

inline constexpr int emergentTree = rocks::EmergentTree;
inline constexpr int obstacleForms = rocks::FormCount;
struct SiteHost : Ecology {
  static constexpr int EMERGENT_TREE = emergentTree;
  vec3 gateOrigin, gateAlong, gateAcross;
  std::array<vec4, obstacleForms> form{};
  std::array<vec2, obstacleForms> collider{};
  static double ecoInvLength(dvec3 v) { return 1.0 / std::sqrt(dot(v, v)); }
  static constexpr int FISSURE_ARCH = rocks::FissureArch;
  static constexpr int BASALT_TIERS = rocks::BasaltTiers;
  static constexpr int BASALT_WALL = rocks::BasaltWall;
  static constexpr int BASALT_PROW = rocks::BasaltProw;
  static constexpr int BASALT_PILLARS = rocks::BasaltPillars;
  static constexpr int BASALT_PAVEMENT = rocks::BasaltPavement;
  static constexpr int BUTTRESS_BROAD = rocks::ButtressBroad;
  static constexpr int BUTTRESS_NARROW = rocks::ButtressNarrow;
  static constexpr int SPIRE_TALL = rocks::SpireTall;
  static constexpr int SPIRE_CAPPED = rocks::SpireCapped;
  static constexpr int BOULDER_A = rocks::BoulderA;
  static constexpr int BOULDER_B = rocks::BoulderB;
  static constexpr int BOULDER_C = rocks::BoulderC;
  static constexpr int BOULDER_SLAB = rocks::BoulderSlab;
  static constexpr int SCREE_A = rocks::ScreeA;
  static constexpr int SCREE_B = rocks::ScreeB;
  static constexpr int SINTER_MOUND = rocks::SinterMound;
  static constexpr int SINTER_CONE = rocks::SinterCone;
  static constexpr int SINTER_PIPES = rocks::SinterPipes;
};

// clang-format off
PLANET_ECO_FIELD(SiteField, SiteHost, siteGLSL,
struct EcoSite {
  dvec3 position;
  vec3 radial, groundNormal;
  float scale, yaw, radiusM, heightM, altitude, lift;
  float wet, dry;
  int mesh;
  uint seed;
};
// Each operand is a binary32 value. Interpolate in doubles and round once
// so CPU/GPU FMA contraction cannot change the published size by one ulp.
float siteMix(float a, float b, float t) {
  return float(double(a) + (double(b) - double(a)) * double(t));
}
float ecoFract(float x) { return x - floor(x); }
float siteRoll(uint seed, uint stream) { return hash01(hashU(seed + stream * 0x9e3779b9u)); }
dvec3 stepTo(dvec3 dir, vec3 along, float metres) {
  dvec3 q = dir + dvec3(along) * double(metres / planetRadius);
  return q * ecoInvLength(q);
}
float heightAt(dvec3 dir) { return ground(dir, 0.0f).h; }
dvec3 siteAxis(int face, double u, double v) {
  dvec3 q = face == 0 ? dvec3(1,-v,-u) : face == 1 ? dvec3(-1,-v,u) :
            face == 2 ? dvec3(u,1,v) : face == 3 ? dvec3(u,-1,-v) :
            face == 4 ? dvec3(u,-v,1) : dvec3(-u,-v,-1);
  return q * ecoInvLength(q);
}
// Four cells per node axis. Each cell has independent random streams:
// adding a rule never changes another site's address, yaw or size.
struct SiteTerrain {
  vec4 land;  // elevation, wetness, aridity, fold belt
  vec4 cover; // sand, cliff, salt, talus
  vec4 grade; // tangent gradients, signed curvature, cliff behind the apron
  vec4 seed;  // coarse/fine dispersal, basalt bedding, resistant cap
  vec4 aspect; // measured ground normal and azimuth of the uphill tangent
};
struct SiteCell { dvec3 dir; uint hash; };
SiteCell siteCell(int face, int ring, int cx, int cy) {
  SiteCell cell;
  cell.hash = hashCell(cx, cy, face, uint(ring + 203));
  double cellSpan = double(2) / double(1 << (12 + 2 * ring));
  double u = (double(cx) + double(siteRoll(cell.hash, 7u))) * cellSpan - double(1);
  double v = (double(cy) + double(siteRoll(cell.hash, 8u))) * cellSpan - double(1);
  cell.dir = siteAxis(face, u, v);
  return cell;
}
bool candidateCell(SiteCell cell, int ring) {
  float pick = siteRoll(cell.hash,1u);
  if (pick > (ring==0 ? 0.8f : ring==1 ? 0.85f : ring==2 ? 0.8f : 0.62f)) return false;
  double ax = abs(cell.dir.x), ay = abs(cell.dir.y), az = abs(cell.dir.z);
  double cosFace = ax > ay ? ax : ay;
  if (az > cosFace) cosFace = az;
  return double(siteRoll(cell.hash,9u)) <= cosFace*cosFace*cosFace;
}
EcoSite evaluateSite(int face, int ring, int cx, int cy, SiteTerrain terrain) {
  EcoSite site;
  site.mesh = -1;
  if (terrain.land.x < -10000.0f) return site;
  SiteCell cell = siteCell(face, ring, cx, cy);
  if (!candidateCell(cell,ring)) return site;
  uint h = cell.hash;
  dvec3 dir = cell.dir;
  vec3 d = vec3(float(dir.x),float(dir.y),float(dir.z));
  // The surveyed watershed keeps its own rock, its caves and its falls.
  if (d.y > .99f) {
    vec2 at = vec2(d.x, d.z) * (planetRadius / d.y);
    if (max(abs(at.x), abs(at.y)) < 24600.0f) return site;
  }
  // Nothing stands in the Tide Gate or across the water that runs through
  // its windows, and nothing taller than a boulder near it.
  bool gateShore = false;
  if (dot(d, jungleAxis) > .9998f) {
    vec3 from = d * planetRadius - gateOrigin;
    vec2 gate = vec2(dot(from, gateAlong), dot(from, gateAcross));
    if (abs(gate.x) < 2150.0f && abs(gate.y) < 1100.0f) return site;
    gateShore = length(gate) < 4800.0f;
    if (gateShore && ring < 3) return site;
  }
  float h0 = terrain.land.x;
  // Rock stands on dry land. Only a boulder may sit in the shallows.
  if (h0 >= -.5f && h0 < (ring == 3 ? -.9f : .6f)) return site;
  float wet = terrain.land.y, dry = terrain.land.z, belt = terrain.land.w;
  float sand = terrain.cover.x, cliff = terrain.cover.y, salt = terrain.cover.z, talus = terrain.cover.w;
  float pick = siteRoll(h, 1u), vary = siteRoll(h, 2u), grow = siteRoll(h, 3u);
  bool brine = salt * belt > .12f && dry < .35f && h0 < 44.0f;
  bool strand = h0 < 3.2f && (belt > .2f || wet > .25f || gateShore);

  float gx = terrain.grade.x, gy = terrain.grade.y;
  float grade = length(vec2(gx, gy));
  // Evaporite pan floors stay bare crust: no loose blocks on the brine flats.
  if (dry > .5f && salt > .5f && sand < .3f && cliff < .3f && h0 > .5f) return site;
  vec3 groundNormal = vec3(terrain.aspect.x, terrain.aspect.y, terrain.aspect.z);
  EcoSoil soil = evaluateSoil(d, groundNormal, h0, grade, terrain.grade.z, wet, dry, belt, -h0);
  float grove = terrain.seed.x, pocket = terrain.seed.y;
  EcoBiome biome = evaluateBiome(soil, h0, grade, -h0, dry, grove, pocket);
  talus = max(talus * .54f, soil.scree * (.72f + .28f * biome.talus));
  float bankBlocks = soil.alluvium * wet * (1.0f - biome.canopyCover) * .13f;

  // What stands here, if anything, and how large.
  // A flow cools into a colonnade below and a glassy, hackly entablature
  // above. Columns stand free only out of the lower part of each flow, so a
  // tall face carries them in tiers with bare rock between.
  bool colonnade = terrain.seed.z < .56f;
  int mesh = -1;
  float size = 0.0f;
  bool stoneHere = false, sinterHere = false;
  bool sinter = brine && grade < .5f;
  // The foot of a wall: steep ground close behind and gentle ground in
  // front. A fin of the wall stands there, or the blocks it has shed.
  bool wallFoot = terrain.grade.w > 0.5f;
  // Loose rock comes to rest on anything gentler than its angle of repose.
  bool resting = grade < .95f;
  if (h0 < -.5f) {
    EcoMarine marine = evaluateMarine(d,groundNormal,-h0,grade,terrain.grade.z,cliff,salt,belt,wet);
    EcoReef guild = evaluateReef(marine,-h0,grade,grove,pocket);
    if (ring == 2 && pick < .27f * guild.vent) {
      mesh = vary < .67f ? SINTER_PIPES : SINTER_CONE;
      float top=collider[mesh].y-(form[mesh].w<.5f?2.0f*form[mesh].y:0.0f);
      size = siteMix(3.0f,20.0f,grow*grow) / max(.01f,top);
    } else if (ring == 2 && h0 < -marineBands().z && grade < .18f &&
               cliff > .08f && cliff < .87f && marine.heat < .32f &&
               pick < .13f * guild.ooze) {
      // Remnants of jointed crust exposed along a quiet sediment terrace.
      mesh = FISSURE_ARCH;
      size = siteMix(.78f,1.26f,grow);
    } else if (ring == 3 && h0 < -marineBands().z && grade < .34f &&
               marine.heat < .32f && pick < .032f * cliff) {
      stoneHere = true;
      size = siteMix(.31f,1.25f,grow*grow);
    } else if (ring == 2 && pick < .18f * guild.sponge) {
      mesh = SPIRE_CAPPED;
      size = siteMix(1.2f,3.8f,grow);
    } else if (ring == 3 && -h0 <= marineBands().x &&
               pick < .11f*guild.reef + .035f*marine.energy) {
      stoneHere = true;
      size = siteMix(.35f,2.2f,grow*grow);
    }
  } else if (ring == 0) {
    // The great colonnades: columns as thick as a house, in ranks two
    // hundred metres long. A range across a valley shows its scarps by
    // them, and under one they stand over the eye like the wall of a keep.
    if (cliff > .2f && belt > .08f && grade > .8f && colonnade && pick < .8f) {
      mesh = vary < .45f ? BASALT_TIERS : vary < .82f ? BASALT_WALL : BASALT_PROW;
      size = siteMix(9.0f, 14.0f, grow);
    }
  } else if (ring == 1) {
    if (cliff > .2f && belt > .08f && grade > .8f && colonnade && pick < .85f) {
      // Lesser colonnades between the great ones, and the pillars a
      // retreating scarp leaves standing in front of it.
      mesh = vary < .30f ? BASALT_TIERS : vary < .58f ? BASALT_WALL : vary < .86f ? BASALT_PROW : BASALT_PILLARS;
      size = siteMix(4.0f, 8.0f, grow);
    } else if (h0 > 5.0f && !highlandStand(dot(d,mountainAxis),belt,h0) && grade < .4f && pick < .12f * biome.canopyCover) {
      // Mature emergents occupy the wettest, deepest parts of a stand.
      mesh = EMERGENT_TREE;
      size = siteMix(25.0f, 42.0f, grow);
    } else if (cliff * wet > .2f && grade > .7f && pick < .55f) {
      mesh = vary < .5f ? BASALT_TIERS : BASALT_PROW;
      size = siteMix(3.2f, 5.4f, grow);
    } else if (wallFoot && dry > .4f && pick < .8f) {
      mesh = vary < .55f ? BUTTRESS_BROAD : BUTTRESS_NARROW;
      size = siteMix(2.0f, 3.2f, grow);
    } else if (dry > .5f && grade < .5f && sand < .75f && pick < .09f && terrain.seed.w > .22f) {
      // Spires stand in companies where a harder bed once capped the plain.
      mesh = vary < .5f ? SPIRE_TALL : SPIRE_CAPPED;
      size = siteMix(2.2f, 4.6f, grow * grow);
    }
  } else if (ring == 2) {
    if (cliff > .2f && belt > .08f && grade > .7f && colonnade && pick < .5f) {
      mesh = vary < .3f ? BASALT_TIERS : vary < .55f ? BASALT_WALL : vary < .8f ? BASALT_PROW : BASALT_PILLARS;
      size = siteMix(1.3f, 2.5f, grow);
    } else if (cliff * belt > .45f && grade < .45f && pick < .12f) {
      mesh = vary < .8f ? BASALT_PAVEMENT : BASALT_PILLARS;
      size = siteMix(1.1f, 2.3f, grow);
    } else if (wallFoot && dry > .4f && pick < .7f) {
      mesh = vary < .55f ? BUTTRESS_BROAD : BUTTRESS_NARROW;
      size = siteMix(1.1f, 1.9f, grow);
    } else if (wallFoot && belt > .08f && pick < .5f) {
      // Blocks the size of a hut, where they came to rest under the scarp.
      stoneHere = true;
      vary *= .82f;
      size = siteMix(2.5f, 7.5f, grow * grow);
    } else if (talus > .25f && resting && pick < .30f * talus + .05f) {
      stoneHere = true;
      size = vary < .82f ? siteMix(2.2f, 6.5f, grow * grow * grow) : siteMix(4.0f, 8.0f, grow);
    } else if (dry > .4f && sand < .5f && grade > .2f && resting && pick < .10f) {
      stoneHere = true;
      vary *= .82f;
      size = siteMix(1.6f, 4.5f, grow * grow);
    } else if (sinter && pick < .42f) {
      sinterHere = true;
      size = siteMix(1.3f, 3.2f, grow * grow);
    } else if (cliff * wet > .15f && resting && pick < .14f) {
      stoneHere = true;
      vary *= .82f;
      size = siteMix(2.0f, 5.0f, grow * grow);
    }
  } else {
    if (h0 > .5f && talus > .12f && resting && pick < .55f * talus) {
      stoneHere = true;
      size = vary < .82f ? siteMix(.45f, 2.2f, grow * grow * grow) : siteMix(1.6f, 3.6f, grow);
    } else if (h0 > .5f && belt > .3f && grade > .12f && resting && pick < .10f) {
      stoneHere = true;
      vary *= .82f;
      size = siteMix(.35f, 1.5f, grow * grow);
    } else if (h0 > .5f && resting && pick < bankBlocks) {
      stoneHere = true;
      size = siteMix(.55f, 1.8f, grow);
    } else if (strand && pick < (gateShore ? .34f : .20f)) {
      // Boulders the sea has not yet moved, half in the water.
      stoneHere = true;
      vary *= .82f;
      size = siteMix(.45f, 1.9f, grow * grow);
    } else if (h0 > .5f && sinter && pick < .30f) {
      sinterHere = true;
      size = siteMix(.45f, 1.2f, grow);
    } else if (h0 > .5f && dry > .4f && cliff > .08f && sand < .6f && resting && pick < .16f) {
      stoneHere = true;
      vary *= .82f;
      size = siteMix(.4f, 1.6f, grow * grow);
    }
  }
  if (stoneHere)
    mesh = vary < .26f ? BOULDER_A : vary < .50f ? BOULDER_B : vary < .70f ? BOULDER_C : vary < .82f ? BOULDER_SLAB : vary < .91f ? SCREE_A : SCREE_B;
  if (sinterHere) mesh = vary < .5f ? SINTER_MOUND : vary < .78f ? SINTER_CONE : SINTER_PIPES;
  if (mesh < 0) return site;

  vec4 shape = form[mesh];
  site.lift = shape.w > 1.5f ? size * siteMix(0.08f, 0.42f, siteRoll(h, 10u)) : 0.0f;
  float alt = float(double(h0) + double(site.lift) * double(dot(groundNormal, d)));
  if (shape.w > 1.5f)
    dir = stepTo(dir, groundNormal - d * dot(groundNormal, d), site.lift);
  if (shape.w > 0.5f && shape.w < 1.5f) {
    float front = h0 - (grade > 0.15f ? grade * shape.y * size : 0.0f);
    alt = mesh == EMERGENT_TREE ? h0 : min(h0, front) - 0.12f * size;
    site.lift = alt - h0;
  }
  site.position = dir * (double(planetRadius) + double(alt));
  site.radial = d;
  site.groundNormal = groundNormal;
  site.altitude = alt;
  site.wet = wet;
  site.dry = dry;
  site.seed = h;
  site.mesh = mesh;
  site.scale = size;
  // Yaw is relative to the same t1/t2 tangent frame used by the mesh.
  bool faces = shape.z < 1.5f && grade > 0.2f && mesh != BASALT_PAVEMENT &&
               mesh != SPIRE_TALL && mesh != SPIRE_CAPPED;
  site.yaw = faces ? float(double(terrain.aspect.w) + double(0.5f * (siteRoll(h,13u)-0.5f))) :
                    6.2831853f * siteRoll(h, 11u);
  site.radiusM = size * collider[mesh].x;
  site.heightM = size * collider[mesh].y;
  return site;
}
)
// clang-format on
#undef PLANET_ECO_FIELD
} // namespace planet::field

namespace planet {
using EcoSoil = field::Ecology::EcoSoil;
using EcoBiome = field::Ecology::EcoBiome;

// Each consumer owns a cursor: physics queries, rock streaming and foliage can
// run at different rates or stay dormant across several edits.
struct GenesisChanges {
  using Iterator = std::vector<outpost::Change>::const_iterator;
  Iterator first, last;
  Iterator begin() const { return first; }
  Iterator end() const { return last; }
  bool empty() const { return first == last; }
  bool intersects(Axis direction, double reach) const {
    return std::any_of(first, last, [&](const auto &c) {
      return c.intersects(direction, reach);
    });
  }
};
inline GenesisChanges consumeGenesisChanges(const Geography &g,
                                            size_t &cursor) {
  const auto &history = g.outpostChanges().history;
  auto first = history.begin() + cursor;
  cursor = history.size();
  return {first, history.end()};
}

inline bool nativeRockProvince(const Geography &g, Axis centre, int ring) {
  auto p = g.sample(centre.render());
  return (ring >= 2 && p.h < 25.f) ||
         std::max({p.wet, p.dry, p.belt}) >= (ring < 2 ? .004f : .02f);
}
inline bool supportsMacroObstacles(const Geography &g, Axis centre, int ring) {
  if (nativeRockProvince(g, centre, ring))
    return true;
  // A graded shoulder can supply scree in an otherwise bare province.
  double nodeSpan = std::ldexp(2., -(10 + 2 * ring));
  return ring >= 2 && g.hasOutposts() &&
         g.outpostNearby(centre, .708 * radius * nodeSpan);
}
struct EcosystemRockShapes {
  std::array<field::vec4, field::obstacleForms> form;
  std::array<field::vec2, field::obstacleForms> bounds;
  std::array<float, 4> maxRadius;
  std::array<V3, rocks::FormCount> peak{};
};
// Measure the actual generated meshes. Tumbled forms use a bounding sphere;
// rooted forms include the allowance for ground-following used by rock culling.
inline EcosystemRockShapes
measureEcosystemRocks(const std::vector<rocks::Form> &forms) {
  EcosystemRockShapes result;
  for (int i = 0; i < rocks::FormCount; ++i) {
    const auto &f = forms[i];
    result.form[i] = {f.halfWidth, f.halfDepth, float(f.kind), float(f.stance)};
    float reach = 0, top = 0;
    for (const auto &lod : f.detail)
      for (const auto &v : lod.vertices) {
        reach = std::max(reach, std::hypot(v.pos.x, v.pos.z));
        top = std::max(top, v.pos.y);
      }
    for (const auto &v : f.detail[0].vertices)
      if (v.pos.y > result.peak[i].y)
        result.peak[i] = {v.axisX, v.pos.y, v.axisZ};
    result.bounds[i] =
        f.stance == 2
            ? field::vec2(f.bound(), 2 * f.bound())
            : field::vec2(reach, top + (f.stance == 0 ? 2 * f.halfDepth : 0));
  }
  // The cooked emergent has unit height and a 0.19-unit trunk collider.
  result.form[field::emergentTree] = {.19f, .19f, 4, 1};
  result.bounds[field::emergentTree] = {.19f, 1};
  auto widest = [&](int lo, int hi) {
    float width = 0;
    for (int i = lo; i <= hi; ++i)
      width = std::max(width, result.bounds[i].x);
    return width;
  };
  float columns = widest(rocks::BasaltTiers, rocks::BasaltPavement);
  float piers = widest(rocks::ButtressBroad, rocks::ButtressNarrow);
  float loose = widest(rocks::BoulderA, rocks::ScreeB);
  float sinter = widest(rocks::SinterMound, rocks::SinterPipes);
  result.maxRadius = {
      14 * columns,
      std::max({8 * columns, 3.2f * piers,
                4.6f * widest(rocks::SpireTall, rocks::SpireCapped),
                42 * .19f}),
      std::max({2.5f * columns, 1.9f * piers, 8 * loose, 3.2f * sinter,
                1.26f * result.bounds[rocks::FissureArch].x,
                20.f * result.bounds[rocks::SinterPipes].x /
                    result.peak[rocks::SinterPipes].y,
                20.f * result.bounds[rocks::SinterCone].x /
                    result.bounds[rocks::SinterCone].y,
                3.8f * result.bounds[rocks::SpireCapped].x}),
      std::max(3.6f * loose, 1.2f * sinter)};
  return result;
}
inline const EcosystemRockShapes &ecosystemRockShapes() {
  static const auto shapes = measureEcosystemRocks(rocks::library());
  return shapes;
}

class EcosystemQuery {
public:
  enum class Kind { Rock, Tree };
  struct Obstacle {
    Kind kind;
    int species;   // mesh index in the macro-obstacle library
    Axis position; // mesh anchor in planet-centred metres
    float scale, yaw, radiusM, heightM;
  };

private:
  const Geography &geography;
  // TerrainField has sampler methods without const qualifiers, but sampling
  // reads only the immutable atlas, including during parallel node gathering.
  mutable field::SiteField field;
  // Thousands of adjacent frames normally visit just a few new cells. Cache
  // absences too, and bound memory during long flights.
  struct Entry {
    Obstacle obstacle{};
    bool occupied = false;
  };
  std::unordered_map<uint64_t, Entry> cache;
  size_t changeCursor = 0;
  static constexpr std::array<float, 4> slopeSpan{{20.f, 14.f, 5.f, 1.5f}};

public:
  // Includes ground samples used for slope, lifted rock anchors and the
  // farthest edge of a collider, even for an empty cached candidate.
  static double influence(int ring) {
    return std::max(double(slopeSpan[ring]),
                    ecosystemRockShapes().maxRadius[ring] + 4.);
  }

private:
  void invalidate(const GenesisChanges &changes) {
    if (changes.empty())
      return;
    for (auto it = cache.begin(); it != cache.end();) {
      uint64_t key = it->first;
      int ring = int(key >> 40) / 6, face = int(key >> 40) % 6;
      auto d = field
                   .siteCell(face, ring, int((key >> 20) & 0xfffff),
                             int(key & 0xfffff))
                   .dir;
      if (changes.intersects({d.x, d.y, d.z}, influence(ring)))
        it = cache.erase(it);
      else
        ++it;
    }
  }
  static Axis nodeCentre(int face, int ring, int x, int y) {
    double span = 2.0 / double(1 << (10 + 2 * ring));
    return cubeAxis(face, (x / 4 + .5) * span - 1, (y / 4 + .5) * span - 1);
  }

public:
  using SiteTerrain = field::SiteField::SiteTerrain;
  static_assert(sizeof(SiteTerrain) == 80, "five std430 vec4s per candidate");
  // CPU and GPU terrain math can differ by centimetres at a steep scarp.
  // Send immutable terrain samples when a node enters the GPU cache. Both
  // consumers independently resolve guild, mesh, pose and bounds from them.
  SiteTerrain sampleCell(int face, int ring, int x, int y) const {
    SiteTerrain t{};
    t.land.x = -20000;
    auto cell = field.siteCell(face, ring, x, y);
    auto dir = cell.dir;
    if (!field.candidateCell(cell, ring))
      return t;
    Axis root{dir.x, dir.y, dir.z};
    bool edited = geography.hasOutposts() &&
                  geography.outpostNearby(root, influence(ring));
    const auto e = edited ? geography.outpostEcology(root) : outpost::Ecology{};
    if (e.cleared)
      return t;
    // The node may have entered a bare province solely for a graded shoulder.
    // Its other fifteen sites still need their own source of loose material.
    if (geography.hasOutposts() && e.scree <= 0. &&
        !nativeRockProvince(geography, nodeCentre(face, ring, x, y), ring))
      return t;
    auto g = field.ground(dir, 0);
    if (edited) {
      g.h = geography.elevation(root);
      // Water retained at a graded shoulder and a deeper growing layer
      // increase seed viability. Loose fill feeds the talus guild directly.
      g.zone.x =
          std::clamp(float(g.zone.x + e.drainage + .25 * e.soil), 0.f, 1.f);
      g.trait.x = std::clamp(float(g.trait.x + e.scree), 0.f, 1.f);
    }
    bool marine = g.h < -.5f;
    if (g.overlay > 0 || (marine ? ring < 2 : g.h < (ring == 3 ? -.9f : .6f)))
      return t;
    // Reject impossible sites before looking up a neighbourhood. A concave
    // apron can still receive talus where the coarse talus atlas has none.
    if (ring == 0 && !(g.cover.y > .2f && g.zone.z > .08f))
      return t;
    if (ring == 1 && g.cover.y < .08f && g.zone.x < .20f && g.zone.y < .4f)
      return t;
    t.land = {g.h, g.zone.x, g.zone.y, g.zone.z};
    t.cover = {g.cover.x, g.cover.y, marine ? g.trait.y : g.cover.z, g.trait.x};
    field::vec3 d(float(dir.x), float(dir.y), float(dir.z));
    auto tx = field::normalize(field::cross(
        d, std::abs(d.y) < .9f ? field::vec3(0, 1, 0) : field::vec3(1, 0, 0)));
    auto ty = field::cross(d, tx);
    float span = slopeSpan[ring];
    auto height = [&](field::dvec3 p) {
      return edited ? geography.elevation({p.x, p.y, p.z}) : field.heightAt(p);
    };
    float ex = height(field.stepTo(dir, tx, span)) - g.h;
    float ey = height(field.stepTo(dir, ty, span)) - g.h;
    float west = height(field.stepTo(dir, tx, -span)) - g.h;
    float south = height(field.stepTo(dir, ty, -span)) - g.h;
    float gx = (ex - west) / (2 * span), gy = (ey - south) / (2 * span);
    float steep = std::max({ex, ey, west, south}) / span;
    float bend = (ex + ey + west + south) / span;
    t.grade = {gx, gy, bend, float(steep > 1.3f && bend > .8f)};
    auto normal = field::normalize(d - tx * gx - ty * gy);
    t.aspect = {normal.x, normal.y, normal.z, std::atan2(gy, gx)};
    auto p = dir * double(radius);
    t.seed = {
        .5f + .5f * field.snoise1(p, 167, 771u),
        .5f + .5f * field.snoise1(p, 54, 1367u),
        field.ecoFract(g.h / 133.3f + .10f * field.snoise1(p, 900, 9401u)),
        field.snoise1(p, 3100, 9301u)};
    if (edited) {
      auto site = field.evaluateSite(face, ring, x, y, t);
      if (site.mesh >= 0 &&
          geography.outpostClearance(
              normalized({site.position.x, site.position.y, site.position.z}),
              site.radiusM))
        t.land.x = -20000;
    }
    return t;
  }

  explicit EcosystemQuery(const Geography &g) : geography(g) {
    static_cast<field::TerrainField &>(field) = g.terrain;
    auto e = g.terrain.jungleEast, n = g.terrain.jungleNorth;
    field.gateOrigin = e * 2550 + n * 5760;
    field.gateAlong = e * .96f + n * .28f;
    field.gateAcross = n * .96f - e * .28f;
    field.form = ecosystemRockShapes().form;
    field.collider = ecosystemRockShapes().bounds;
  }
  // Horizontal disk vs collider footprints. Check all intersected cube
  // charts, including both sides of a seam. Altitude is a caller-side test.
  std::vector<Obstacle> obstaclesNear(Axis dir, double radiusM,
                                      int layerOnly = -1) {
    std::vector<Obstacle> result;
    double norm2 = inner(dir, dir);
    if (!(norm2 > 0 && std::isfinite(norm2) && radiusM >= 0 &&
          std::isfinite(radiusM)))
      return result;
    dir = normalized(dir);
    invalidate(consumeGenesisChanges(geography, changeCursor));
    if (cache.size() > 65536)
      cache.clear();
    double a[] = {dir.x, -dir.x, dir.y, -dir.y, dir.z, -dir.z};
    double u[] = {-dir.z, dir.z, dir.x, dir.x, dir.x, -dir.x};
    double v[] = {-dir.y, -dir.y, dir.z, -dir.z, -dir.y, -dir.y};
    const auto &rockReach = ecosystemRockShapes().maxRadius;
    for (int layer = 0; layer < 4; ++layer) {
      if (layerOnly >= 0 && layer != layerOnly)
        continue;
      int cells = 1 << (12 + 2 * layer);
      double reach = radiusM + (rockReach[layer] + 4.);
      double chord = std::min(2., reach / double(radius));
      for (int f = 0; f < 6; ++f) {
        if (a[f] + chord < 1 / std::sqrt(3.))
          continue;
        auto interval = [&](double b) {
          // Project a bounding box of the spherical cap into the chart.
          double lo = -1, hi = 1;
          if (a[f] > chord) {
            lo = (b - chord) / (b - chord < 0 ? a[f] - chord : a[f] + chord);
            hi = (b + chord) / (b + chord > 0 ? a[f] - chord : a[f] + chord);
          }
          auto index = [&](double t) {
            t = std::clamp(t, -1., 1.);
            return (t + 1) * .5 * cells;
          };
          return std::array<int, 2>{int(std::floor(index(lo))),
                                    int(std::ceil(index(hi)))};
        };
        auto xs = interval(u[f]), ys = interval(v[f]);
        for (int y = ys[0]; y < ys[1]; ++y)
          for (int x = xs[0]; x < xs[1]; ++x) {
            uint64_t key = (uint64_t(layer * 6 + f) << 40) |
                           (uint64_t(x) << 20) | uint64_t(y);
            auto [it, fresh] = cache.try_emplace(key);
            if (fresh) {
              if (supportsMacroObstacles(geography, nodeCentre(f, layer, x, y),
                                         layer)) {
                auto site = field.evaluateSite(f, layer, x, y,
                                               sampleCell(f, layer, x, y));
                if (site.mesh >= 0)
                  it->second = {
                      {site.mesh == field::emergentTree ? Kind::Tree
                                                        : Kind::Rock,
                       site.mesh,
                       {site.position.x, site.position.y, site.position.z},
                       site.scale,
                       site.yaw,
                       site.radiusM,
                       site.heightM},
                      true};
              }
            }
            if (!it->second.occupied)
              continue;
            auto &o = it->second.obstacle;
            auto delta = (normalized(o.position) - dir) * double(radius);
            double overlap = radiusM + o.radiusM;
            if (inner(delta, delta) <= overlap * overlap)
              result.push_back(o);
          }
      }
    }
    return result;
  }
};

// Global planetary EcoBiome::riparian and coastal strand scatter rules.
// Deterministic and WorldSeed-coupled across all 6 cube faces of the 600 km
// planet so every calm river estuary/delta and exposed rocky coastline spawns
// grounded mangroves, pneumatophore knees, sedges/lotus, fractured basalt
// rockpool shelves with anemones/barnacles/kelp, and offshore fluted sea stacks.
namespace riparian_scatter {

struct SeedKey {
  uint64_t masterSeed = world.seed.masterSeed;
  uint64_t tectonicSeed = world.seed.tectonicSeed;
  uint32_t detailSeed = world.detailSeed;
  uint32_t plateSeed = world.plateSeed;

  static SeedKey fromWorldSeed(const WorldSeed &s) {
    return {s.masterSeed, s.tectonicSeed, seedStream(s.masterSeed),
            seedStream(s.tectonicSeed)};
  }
  uint32_t mix() const {
    uint64_t m = masterSeed ^ (tectonicSeed * UINT64_C(0x9e3779b97f4a7c15));
    uint32_t folded = uint32_t(m ^ (m >> 32));
    return detailSeed ^ (plateSeed * 0x85ebca6bu) ^ folded ^ 0x51a7e2c9u;
  }
};

inline uint32_t cellHash(int face, int tier, int cx, int cy,
                         const SeedKey &key = {}) {
  uint32_t s = key.mix() ^ (uint32_t(tier) * 0x9e3779b9u);
  return geology::hash(
      uint32_t(cx) ^
      geology::hash(uint32_t(cy) ^ geology::hash(uint32_t(face) ^ s)));
}

inline float roll01(uint32_t h, uint32_t stream) {
  return float(geology::hash(h ^ (stream * 0x9e3779b9u)) >> 8) *
         (1.f / 16777216.f);
}

inline double arcMetres(Axis a, Axis b) {
  Axis d = normalized(a) - normalized(b);
  return std::sqrt(inner(d, d)) * double(radius);
}

inline Axis heroEstuaryAxis() {
  return normalized(axis(patchDirection(3600.f, -1300.f)));
}

inline Axis heroStrandAxis() {
  return normalized(Axis{.661295438, .749249692, .036238696});
}

// Keep curated hero showcase foregrounds/midgrounds bit-exact on canonical worlds.
inline bool inHeroExclusion(Axis dir, double extraMarginM = 0.) {
  if (!world.heroCoast)
    return false;
  return arcMetres(dir, heroEstuaryAxis()) < 360. + extraMarginM ||
         arcMetres(dir, heroStrandAxis()) < 360. + extraMarginM;
}

struct HabitatSample {
  float groundH = 0.f;
  float waterH = 0.f;
  float relElev = 0.f;      // groundH - waterH (m)
  float grade = 0.f;        // rise/run
  float wet = 0.f, dry = 0.f, belt = 0.f, cliff = 0.f, sand = 0.f,
        alluvium = 0.f;
  float waveExposure = 0.f; // 0 = calm sheltered estuary, 1 = open surf
  float estuaryWeight = 0.f;
  float strandWeight = 0.f;
  float shoalWeight = 0.f;
  bool connectedOcean = false;
  bool survey = false;
  EcoSoil soil{};
  EcoBiome biome{};
  V3 normal{0, 1, 0};
};

inline HabitatSample evaluateHabitat(
    const Geography &land, Axis dir,
    const std::function<float(Axis)> &groundFn = {},
    const std::function<float(Axis)> &waterFn = {}) {
  HabitatSample out{};
  dir = normalized(dir);
  const auto g = land.terrain.ground({dir.x, dir.y, dir.z}, 0.f);
  out.survey = g.overlay > 0.25f;
  out.groundH = groundFn ? groundFn(dir) : g.h;
  out.waterH = waterFn ? waterFn(dir) : 0.f;
  out.relElev = out.groundH - out.waterH;
  out.wet = out.survey ? 0.85f : g.zone.x;
  out.dry = out.survey ? 0.05f : g.zone.y;
  out.belt = out.survey ? 0.08f : g.zone.z;
  out.sand = g.cover.x;
  out.cliff = g.cover.y;
  out.alluvium = out.survey ? 0.72f : g.cover.w;
  out.connectedOcean = !out.survey && land.connectedCoast(dir.render());

  // Local tangent basis for slope, normal, and 180 m coastal fetch probes.
  Axis ref = std::abs(dir.y) < 0.9 ? Axis{0, 1, 0} : Axis{1, 0, 0};
  Axis east = normalized(wedge(dir, ref));
  Axis north = wedge(dir, east);
  auto sampleH = [&](Axis p, float texel) {
    if (groundFn && texel <= 4.f)
      return groundFn(p);
    return land.terrain.ground({p.x, p.y, p.z}, texel).h;
  };
  constexpr float span = 3.0f;
  float hxP = sampleH(normalized(dir + east * (double(span) / radius)), 0.f);
  float hxM = sampleH(normalized(dir - east * (double(span) / radius)), 0.f);
  float hzP = sampleH(normalized(dir + north * (double(span) / radius)), 0.f);
  float hzM = sampleH(normalized(dir - north * (double(span) / radius)), 0.f);
  float gx = (hxP - hxM) / (2.f * span);
  float gz = (hzP - hzM) / (2.f * span);
  out.grade = std::hypot(gx, gz);
  float curvature = (hxP + hxM + hzP + hzM - 4.f * out.groundH) / span;
  V3 nrm = unit(dir.render() - east.render() * gx - north.render() * gz);
  out.normal = nrm;

  field::Ecology eco;
  field::vec3 fd{float(dir.x), float(dir.y), float(dir.z)};
  field::vec3 fn{nrm.x, nrm.y, nrm.z};
  out.soil = eco.evaluateSoil(fd, fn, out.groundH, out.grade, curvature,
                              out.wet, out.dry, out.belt, -out.relElev);
  auto p = field::dvec3(dir.x, dir.y, dir.z) * double(radius);
  float grove = 0.5f + 0.5f * land.terrain.snoise1(p, 167.f, 771u);
  float pocket = 0.5f + 0.5f * land.terrain.snoise1(p, 54.f, 1367u);
  out.biome = eco.evaluateBiome(out.soil, out.groundH, out.grade, -out.relElev,
                                out.dry, grove, pocket);

  // Estimate wave exposure from connected-ocean fetch vs land shelter at 180 m.
  int deepProbes = 0, landProbes = 0;
  if (out.survey) {
    out.waveExposure = 0.08f;
  } else if (!out.connectedOcean) {
    out.waveExposure = 0.14f;
  } else {
    const std::array<Axis, 4> probes{
        normalized(dir + east * (180. / radius)),
        normalized(dir - east * (180. / radius)),
        normalized(dir + north * (180. / radius)),
        normalized(dir - north * (180. / radius))};
    for (Axis q : probes) {
      float ph = land.terrain.ground({q.x, q.y, q.z}, 36.f).h;
      if (ph < out.waterH - 3.5f)
        ++deepProbes;
      if (ph > out.waterH + 1.5f)
        ++landProbes;
    }
    float deepFrac = float(deepProbes) * 0.25f;
    float landFrac = float(landProbes) * 0.25f;
    float openOcean =
        std::clamp(0.32f + 0.56f * deepFrac - 0.30f * landFrac, 0.f, 1.f);
    float rocky = std::clamp(
        0.55f * out.belt + 0.48f * out.cliff + 0.24f * (1.f - out.alluvium),
        0.f, 1.f);
    float deltaShelter = std::clamp(
        out.alluvium * 1.25f +
            out.wet * 0.45f * (1.f - out.belt) * (1.f - out.cliff) *
                (landProbes >= 2 ? 1.f : 0.45f),
        0.f, 1.f);
    out.waveExposure =
        std::clamp(openOcean * (0.50f + 0.50f * rocky) *
                           (1.f - 0.65f * deltaShelter) +
                       0.28f * out.belt + 0.20f * out.cliff,
                   0.06f, 1.f);
  }

  // Warmth gate (exclude polar/alpine freeze).
  float warm =
      1.f - geology::ease(580.f, 1450.f,
                          out.groundH - world.seed.climateTempBiasC / 0.0065f);
  float polar = 1.f - geology::ease(0.76f, 0.90f, float(std::abs(dir.z)));
  float thermal = warm * (0.25f + 0.75f * polar);

  // Calm estuary / mangrove / mudflat suitability (strictly sheltered, low surf).
  float ripZone = geology::ease(-1.4f, -0.35f, out.relElev) *
                  (1.f - geology::ease(1.5f, 4.5f, out.relElev));
  float calm = 1.f - geology::ease(0.24f, 0.44f, out.waveExposure);
  float estuaryShelf =
      (out.survey || !out.connectedOcean || out.alluvium > 0.04f ||
       (out.wet >= 0.32f && out.belt < 0.22f && out.cliff < 0.22f))
          ? 1.f
          : 0.f;
  float humid = std::clamp(
      std::max(out.biome.riparian * 1.25f,
               out.wet * 0.85f + out.alluvium * 0.70f +
                   (out.survey ? 0.85f : 0.f)),
      0.f, 1.f);
  out.estuaryWeight = ripZone * calm * estuaryShelf * humid *
                      (1.f - geology::ease(0.18f, 0.38f, out.belt)) *
                      (1.f - geology::ease(0.18f, 0.40f, out.cliff)) *
                      (1.f - geology::ease(0.35f, 0.62f, out.dry)) *
                      (1.f - geology::ease(0.35f, 0.65f, out.grade)) * thermal;

  // Exposed rocky coastal strand suitability (mutually exclusive with calm mangrove flats).
  float strandZone = geology::ease(-4.0f, -0.5f, out.relElev) *
                     (1.f - geology::ease(16.0f, 34.0f, out.relElev));
  float exposed = geology::ease(0.30f, 0.54f, out.waveExposure);
  float rockSubstrate = std::clamp(
      0.34f + 0.66f * std::max({out.belt, out.cliff, 1.f - out.alluvium}) *
                  (1.f - 0.55f * out.sand),
      0.f, 1.f);
  out.strandWeight = (out.connectedOcean ? 1.f : 0.f) * strandZone * exposed *
                     rockSubstrate * (1.f - geology::ease(0.08f, 0.26f, out.estuaryWeight));

  // Offshore wave-cut basalt shoal suitability for fluted sea-stack pinnacles.
  float shoalDepth = geology::ease(-18.0f, -12.0f, out.relElev) *
                     (1.f - geology::ease(-1.6f, -0.8f, out.relElev));
  float shoalRock = std::clamp(
      0.26f + 0.74f * std::max({out.belt, out.cliff, 0.40f * exposed}), 0.f,
      1.f);
  out.shoalWeight = (out.connectedOcean ? 1.f : 0.f) * shoalDepth * shoalRock *
                    (1.f - geology::ease(0.45f, 0.72f, out.grade));

  return out;
}

enum class PlacementKind {
  // Real-foliage riparian & intertidal geometry (consumed by planet_riparian_foliage)
  MangroveHeroA = 0,
  MangroveHeroB,
  MangroveSmall,
  PalmateSapling,
  RiparianSedgeClump,
  RiparianReedClump,
  AngularRiverStone,
  MarshNodulePatch,
  BasaltShelfSlabA,
  BasaltShelfSlabB,
  BasaltSteppedLedge,
  AnemoneCrimson,
  AnemoneTeal,
  GlossyPoolDome,
  DrapedKelpRibbon,
  BarnacleCrustPatch,
  MusselBedCluster,
  CoastalTussock,
  AngularCoastBoulder,
  SubmergedKelp,
  // Cooked .pbrbin solid shore specimens & sea stacks (consumed by planet_shore_props)
  ShoreKnees,
  ShoreLotus,
  ShorePitcher,
  ShoreMossSnag,
  ShoreDriftwood,
  ShoreBoulder,
  ShoreLedge,
  ShoreCrab,
  ShoreWader,
  ShoreOtter,
  SeaStackPinnacle,
  Count
};

inline bool isShorePropKind(PlacementKind k) {
  return int(k) >= int(PlacementKind::ShoreKnees);
}

struct Placement {
  PlacementKind kind = PlacementKind::RiparianSedgeClump;
  Axis dir{};         // unit sphere direction
  double footAlt = 0.; // metres above planet datum
  float groundH = 0.f;
  float waterH = 0.f;
  float relElev = 0.f; // groundH - waterH
  float minFootGround = 0.f;
  float scale = 1.f;
  float yaw = 0.f;
  float follow = 0.f;
  float damp = 0.3f;
  float wetLine = 0.f;
  float shadeBias = 1.f;
  float coastFlag = 0.f;
  float reach = 240.f;
  float aspectY = 1.f;
  uint32_t seed = 0;
  std::array<float, 4> tint{1.f, 1.f, 1.f, 0.f};
};

struct TidepoolSurface {
  Axis centerDir{};
  double waterAlt = 0.;
  float rx = 1.92f;
  float rz = 1.50f;
  float yaw = 0.f;
};

struct RegionScatter {
  std::vector<Placement> placements;
  std::vector<TidepoolSurface> pools;
};

struct FaceWindow {
  int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
};

inline int tierCells(double spacingM) {
  return std::max(64, int(std::round(0.5 * pi * double(radius) / spacingM)));
}

inline FaceWindow capWindow(Axis center, int face, int cells, double metres) {
  Axis d = normalized(center);
  double n[] = {d.x, -d.x, d.y, -d.y, d.z, -d.z};
  double u[] = {-d.z, d.z, d.x, d.x, d.x, -d.x};
  double v[] = {-d.y, -d.y, d.z, -d.z, -d.y, -d.y};
  double a = n[face], s = std::min(.1, metres / (double(radius) - 500.));
  if (a < .54)
    return {};
  auto interval = [&](double b) {
    double den = a * a - s * s;
    double c = a * b / den;
    double r = s * std::sqrt(std::max(0., a * a + b * b - s * s)) / den;
    auto cell = [&](double t) {
      return (std::atan(t) * (2. / pi) + .5) * cells;
    };
    return std::array<int, 2>{
        std::clamp(int(std::floor(cell(c - r))), 0, cells),
        std::clamp(int(std::ceil(cell(c + r))), 0, cells)};
  };
  auto x = interval(u[face]), y = interval(v[face]);
  return {x[0], y[0], x[1], y[1]};
}

inline Axis cellDirection(int face, int cells, int cx, int cy, uint32_t h) {
  double jx = 0.12 + 0.76 * double(roll01(h, 1u));
  double jy = 0.12 + 0.76 * double(roll01(h, 2u));
  double u = ((double(cx) + jx) / double(cells) - 0.5) * 2.0;
  double v = ((double(cy) + jy) / double(cells) - 0.5) * 2.0;
  return cubeAxis(face, std::tan(u * (0.25 * pi)), std::tan(v * (0.25 * pi)));
}

inline float minFootprintGround(const Geography &land, Axis dir, float spanM,
                                float centerH,
                                const std::function<float(Axis)> &groundFn) {
  Axis ref = std::abs(dir.y) < 0.9 ? Axis{0, 1, 0} : Axis{1, 0, 0};
  Axis east = normalized(wedge(dir, ref));
  Axis north = wedge(dir, east);
  float low = centerH;
  auto sample = [&](Axis q) {
    return groundFn ? groundFn(q) : land.terrain.ground({q.x, q.y, q.z}, 0.f).h;
  };
  for (Axis off : {east * (double(spanM) / radius),
                   east * (-double(spanM) / radius),
                   north * (double(spanM) / radius),
                   north * (-double(spanM) / radius)}) {
    low = std::min(low, sample(normalized(dir + off)));
  }
  return low;
}

// Quick coarse check so inland mountains/deserts/deep ocean skip scatter work.
inline bool regionHasHabitat(const Geography &land, Axis eyeDir,
                             const std::function<float(Axis)> &groundFn = {},
                             const std::function<float(Axis)> &waterFn = {}) {
  eyeDir = normalized(eyeDir);
  auto checkDir = [&](Axis d) {
    float gH = groundFn ? groundFn(d) : land.terrain.ground({d.x, d.y, d.z}, 24.f).h;
    float wH = waterFn ? waterFn(d) : 0.f;
    float rel = gH - wH;
    return rel >= -24.f && rel <= 38.f;
  };
  if (checkDir(eyeDir))
    return true;
  Axis ref = std::abs(eyeDir.y) < 0.9 ? Axis{0, 1, 0} : Axis{1, 0, 0};
  Axis east = normalized(wedge(eyeDir, ref));
  Axis north = wedge(eyeDir, east);
  for (double r : {140., 360., 780.}) {
    for (int i = 0; i < 8; ++i) {
      double a = double(i) * (0.25 * pi);
      Axis q = normalized(eyeDir + (east * std::cos(a) + north * std::sin(a)) *
                                       (r / double(radius)));
      if (checkDir(q))
        return true;
    }
  }
  return false;
}

// Collect deterministic planetary riparian & coastal strand placements around
// `centerDir` across all 4 cell tiers. Respects hero stand exclusion on
// canonical worlds unless `ignoreHeroExclusion` is set.
inline RegionScatter collectRegion(
    const Geography &land, Axis centerDir,
    const std::function<float(Axis)> &groundFn = {},
    const std::function<float(Axis)> &waterFn = {},
    const SeedKey &key = {}, bool ignoreHeroExclusion = false,
    double reachScale = 1.0) {
  RegionScatter result;
  centerDir = normalized(centerDir);
  if (!regionHasHabitat(land, centerDir, groundFn, waterFn))
    return result;

  auto tangentFrame = [](Axis d, Axis &east, Axis &north) {
    Axis ref = std::abs(d.y) < 0.9 ? Axis{0, 1, 0} : Axis{1, 0, 0};
    east = normalized(wedge(d, ref));
    north = wedge(d, east);
  };
  auto offsetDir = [&](Axis base, double dx, double dz) {
    Axis e, n;
    tangentFrame(base, e, n);
    return normalized(base + (e * dx + n * dz) * (1. / double(radius)));
  };

  auto emitLocal = [&](PlacementKind kind, Axis d, double footAlt, float gH,
                       float wH, float minFootG, float scale, float yaw,
                       float follow, float damp, float wetLine, float shadeBias,
                       float coastFlag, float reach, uint32_t seed,
                       float aspectY = 1.f,
                       std::array<float, 4> tint = {1.f, 1.f, 1.f, 0.f}) {
    result.placements.push_back({kind, d, footAlt, gH, wH, gH - wH, minFootG,
                                 scale, yaw, follow, damp, wetLine, shadeBias,
                                 coastFlag, reach, aspectY, seed, tint});
  };

  // --- Tier 0: Offshore Fluted Chalk-Banded Sea-Stack Pinnacles (~210 m grid) ---
  {
    const double reach = 1350. * reachScale;
    const int cells = tierCells(210.0);
    for (int f = 0; f < 6; ++f) {
      FaceWindow w = capWindow(centerDir, f, cells, reach);
      for (int cy = w.y0; cy < w.y1; ++cy) {
        for (int cx = w.x0; cx < w.x1; ++cx) {
          uint32_t h = cellHash(f, 0, cx, cy, key);
          if (roll01(h, 3u) > 0.28f)
            continue;
          Axis d = cellDirection(f, cells, cx, cy, h);
          if (arcMetres(d, centerDir) > reach)
            continue;
          if (!ignoreHeroExclusion && inHeroExclusion(d, 1100.))
            continue;
          float coarseH =
              groundFn ? groundFn(d) : land.terrain.ground({d.x, d.y, d.z}, 0.f).h;
          float wH = waterFn ? waterFn(d) : 0.f;
          float rel = coarseH - wH;
          if (rel < -16.0f || rel > -1.20f)
            continue;
          HabitatSample hs = evaluateHabitat(land, d, groundFn, waterFn);
          if (!hs.connectedOcean || hs.shoalWeight < 0.22f || hs.grade > 0.65f)
            continue;
          if (roll01(h, 4u) > 0.22f + 0.56f * hs.shoalWeight)
            continue;
          // Choose pinnacle scale so it rises 14..34 m above waterline while
          // embedding its ENTIRE footprint >= 1.8 m below the seabed.
          float desiredCrest = 14.f + 20.f * roll01(h, 5u);
          float prelimScale = std::clamp(
              (desiredCrest - hs.relElev + 2.5f) / 36.f, 0.55f, 1.75f);
          float footSpan = std::clamp(10.5f * prelimScale, 5.5f, 18.f);
          float minBed = minFootprintGround(land, d, footSpan, hs.groundH, groundFn);
          float bury = std::max(1.8f, 0.08f * 36.f * prelimScale);
          double footAlt = double(minBed) - double(bury);
          float finalScale = std::clamp(
              float((double(hs.waterH) + double(desiredCrest) - footAlt) / 36.0),
              0.55f, 1.85f);
          // Re-check with final scale so footprint is strictly embedded.
          footSpan = std::clamp(10.5f * finalScale, 5.5f, 18.f);
          minBed = minFootprintGround(land, d, footSpan, hs.groundH, groundFn);
          bury = std::max(1.8f, 0.08f * 36.f * finalScale);
          footAlt = double(minBed) - double(bury);
          if (footAlt + 36.0 * double(finalScale) < double(hs.waterH) + 8.0)
            continue;
          float yaw = roll01(h, 6u) * 6.2831853f;
          float wetLine = float(double(hs.waterH) - footAlt) + 2.1f;
          emitLocal(PlacementKind::SeaStackPinnacle, d, footAlt, hs.groundH,
                    hs.waterH, minBed, finalScale, yaw, 0.f, 0.55f, wetLine,
                    1.f, 1.f, 1800.f, h, 1.f, {1.f, 1.f, 1.f, 0.f});
        }
      }
    }
  }

  // --- Tier 1: Stilted Real-Foliage Mangroves & Basalt Rockpool Shelves (~22 m grid) ---
  {
    const double reach = 420. * reachScale;
    const int cells = tierCells(22.0);
    for (int f = 0; f < 6; ++f) {
      FaceWindow w = capWindow(centerDir, f, cells, reach);
      for (int cy = w.y0; cy < w.y1; ++cy) {
        for (int cx = w.x0; cx < w.x1; ++cx) {
          uint32_t h = cellHash(f, 1, cx, cy, key);
          if (roll01(h, 3u) > 0.54f)
            continue;
          Axis d = cellDirection(f, cells, cx, cy, h);
          double distM = arcMetres(d, centerDir);
          if (distM > reach)
            continue;
          if (!ignoreHeroExclusion && inHeroExclusion(d))
            continue;
          float coarseH =
              groundFn ? groundFn(d) : land.terrain.ground({d.x, d.y, d.z}, 0.f).h;
          float wH = waterFn ? waterFn(d) : 0.f;
          float rel = coarseH - wH;
          if (rel < -0.85f || rel > 1.35f)
            continue;
          HabitatSample hs = evaluateHabitat(land, d, groundFn, waterFn);
          // Organic macro-patch clustering leaves open glassy lagoons & sightlines.
          auto dp = field::dvec3(d.x, d.y, d.z) * double(radius);
          float grovePatch =
              0.5f + 0.5f * land.terrain.snoise1(dp, 62.f, 4129u ^ key.mix());
          // 1A. Calm estuary stilted real-foliage mangroves (-0.8 m .. +1.2 m).
          if (hs.estuaryWeight >= 0.24f && hs.waveExposure < 0.55f &&
              hs.relElev >= -0.80f && hs.relElev <= 1.20f && hs.grade <= 0.42f &&
              hs.dry <= 0.55f) {
            float clusterGate = 0.16f + 0.72f * geology::ease(0.28f, 0.72f, grovePatch);
            if (roll01(h, 4u) <= (0.24f + 0.58f * hs.estuaryWeight) * clusterGate) {
              float kindRoll = roll01(h, 5u);
              PlacementKind mk = kindRoll < 0.34f   ? PlacementKind::MangroveHeroA
                                 : kindRoll < 0.68f ? PlacementKind::MangroveHeroB
                                                    : PlacementKind::MangroveSmall;
              float sc = (mk == PlacementKind::MangroveSmall ? 0.85f : 0.90f) +
                         0.32f * roll01(h, 6u);
              float yaw = roll01(h, 7u) * 6.2831853f;
              float minG = minFootprintGround(land, d, 1.8f * sc, hs.groundH, groundFn);
              // Stilt roots descend to -1.05 * sc below pivot: clamp pivot so
              // roots ALWAYS embed >= 0.20 * sc below bed while wading into water!
              double surfPivot = double(std::max(hs.groundH, hs.waterH)) + 0.02;
              double maxRooted = double(minG) + 0.85 * double(sc);
              double footAlt = std::min(surfPivot, maxRooted);
              float wetLine = float(double(hs.waterH) - footAlt) + 0.26f;
              emitLocal(mk, d, footAlt, hs.groundH, hs.waterH, minG, sc, yaw,
                        0.06f, 0.36f, wetLine, 0.98f, 0.f, 480.f, h);

              // Companion fresh jade palmate sapling on slightly drier bank edge.
              if (hs.relElev >= 0.05f && roll01(h, 8u) < 0.44f) {
                float sa = roll01(h, 9u) * 6.2831853f;
                Axis sd = offsetDir(d, std::cos(sa) * 2.4, std::sin(sa) * 2.4);
                float sg = groundFn ? groundFn(sd)
                                    : land.terrain.ground({sd.x, sd.y, sd.z}, 0.f).h;
                float sw = waterFn ? waterFn(sd) : hs.waterH;
                if (sg - sw >= -0.05f && sg - sw <= 1.35f) {
                  float psc = 0.95f + 0.35f * roll01(h, 10u);
                  float pMin = minFootprintGround(land, sd, 0.6f, sg, groundFn);
                  emitLocal(PlacementKind::PalmateSapling, sd, double(pMin) - 0.05,
                            sg, sw, pMin, psc, roll01(h, 11u) * 6.2831853f,
                            0.12f, 0.28f, float(sw - pMin) + 0.22f, 1.08f, 0.f,
                            240.f, h + 17u);
                }
              }

              // Companion pneumatophore breathing-knee clusters within near/midground (<= 115 m).
              if (distM <= 115. * reachScale) {
                int knees = 1 + int(roll01(h, 12u) * 2.f);
                for (int ki = 0; ki < knees; ++ki) {
                  uint32_t kh = geology::hash(h ^ (uint32_t(ki + 1) * 0x27d4eb2du));
                  float ka = roll01(kh, 1u) * 6.2831853f;
                  double kr = 1.6 + 2.5 * double(roll01(kh, 2u));
                  Axis kd = offsetDir(d, std::cos(ka) * kr, std::sin(ka) * kr);
                  float kg = groundFn ? groundFn(kd)
                                      : land.terrain.ground({kd.x, kd.y, kd.z}, 0.f).h;
                  float kw = waterFn ? waterFn(kd) : hs.waterH;
                  float kRel = kg - kw;
                  if (kRel >= -0.25f && kRel <= 0.85f) {
                    float ksc = 0.70f + 0.28f * roll01(kh, 3u);
                    float kMin = minFootprintGround(land, kd, 0.45f * ksc, kg, groundFn);
                    double kFoot = double(kMin) - 0.06 * double(ksc);
                    emitLocal(PlacementKind::ShoreKnees, kd, kFoot, kg, kw, kMin,
                              ksc, roll01(kh, 4u) * 6.2831853f, 0.40f, 0.42f,
                              float(double(kw) - kFoot) + 0.16f, 1.f, 0.f, 130.f,
                              kh);
                  }
                }
              }
              continue;
            }
          }

          // 1B. Exposed rocky coastal strand fractured basalt rockpool shelves.
          if (hs.strandWeight >= 0.22f && hs.relElev >= -0.15f &&
              hs.relElev <= 1.20f && hs.grade <= 0.34f &&
              distM <= 185. * reachScale) {
            if (roll01(h, 14u) <= 0.34f + 0.54f * hs.strandWeight) {
              float sc = 0.85f + 0.32f * roll01(h, 15u);
              float yaw = roll01(h, 16u) * 6.2831853f;
              float minG = minFootprintGround(land, d, 2.5f * sc, hs.groundH, groundFn);
              // BasaltShelfSlabA skirt drops to -1.18 * sc: anchor so skirt embeds
              // >= 0.30 * sc below lowest perimeter ground (ZERO floating edges!)
              // while the sculpted basalt rim stands proud above receding surf!
              double desiredWaterAlt =
                  double(std::max(hs.groundH, hs.waterH + 0.34f)) + 0.38;
              double maxGroundedAlt = double(minG) + 0.85 * double(sc);
              double poolWaterAlt = std::min(desiredWaterAlt, maxGroundedAlt);
              double poolFloorAlt = poolWaterAlt - 0.24 * double(sc);
              float wetLine = float(double(hs.waterH) - poolWaterAlt) + 0.45f;

              emitLocal(PlacementKind::BasaltShelfSlabA, d, poolWaterAlt,
                        hs.groundH, hs.waterH, minG, sc, yaw, 0.f, 0.84f,
                        wetLine, 0.96f, 1.f, 220.f, h);
              result.pools.push_back(
                  {d, poolWaterAlt, 1.92f * sc, 1.50f * sc, yaw});

              // Populate cohesive intertidal life inside the carved basalt basin & rim!
              auto localPoolDir = [&](double lx, double lz) {
                double ca = std::cos(double(yaw)), sa = std::sin(double(yaw));
                double rx = (-lx * ca + lz * sa) * double(sc);
                double rz = (lx * sa + lz * ca) * double(sc);
                return offsetDir(d, rx, rz);
              };
              struct PoolSpec {
                PlacementKind kind;
                double lx, lz;
                float scMul, lift;
              };
              constexpr PoolSpec basinLife[] = {
                  {PlacementKind::AnemoneCrimson, -0.48, -0.36, 2.15f, 0.01f},
                  {PlacementKind::AnemoneTeal, 0.42, -0.32, 2.30f, 0.01f},
                  {PlacementKind::AnemoneCrimson, 0.55, 0.28, 1.85f, 0.01f},
                  {PlacementKind::AnemoneTeal, -0.30, 0.42, 1.95f, 0.01f},
                  {PlacementKind::GlossyPoolDome, -0.68, 0.05, 2.10f, 0.09f},
                  {PlacementKind::GlossyPoolDome, 0.16, 0.06, 2.20f, 0.09f},
              };
              int bi = 0;
              for (const auto &bl : basinLife) {
                uint32_t bh = geology::hash(h ^ (uint32_t(++bi) * 0x9e3779b9u));
                Axis bd = localPoolDir(bl.lx, bl.lz);
                emitLocal(bl.kind, bd, poolFloorAlt + double(bl.lift * sc),
                          hs.groundH, hs.waterH, minG, bl.scMul * sc,
                          roll01(bh, 1u) * 6.2831853f, 0.f, 0.94f, 0.35f,
                          1.20f, 1.f, 140.f, bh);
              }
              // Draped wet kelp, chalky barnacles & glossy blue-black mussels hugging the basalt rim.
              emitLocal(PlacementKind::DrapedKelpRibbon, localPoolDir(-1.54, -0.22),
                        poolWaterAlt + 0.08 * double(sc), hs.groundH, hs.waterH,
                        minG, 1.95f * sc, yaw + 2.9f, 0.f, 0.88f, 0.45f, 1.14f,
                        1.f, 160.f, h + 101u);
              emitLocal(PlacementKind::DrapedKelpRibbon, localPoolDir(1.36, 1.14),
                        poolWaterAlt + 0.10 * double(sc), hs.groundH, hs.waterH,
                        minG, 1.85f * sc, yaw + 1.6f, 0.f, 0.84f, 0.45f, 1.12f,
                        1.f, 160.f, h + 102u);
              emitLocal(PlacementKind::BarnacleCrustPatch, localPoolDir(0.12, 1.48),
                        poolWaterAlt + 0.11 * double(sc), hs.groundH, hs.waterH,
                        minG, 2.00f * sc, yaw + 0.3f, 0.f, 0.35f, 0.45f, 1.14f,
                        1.f, 160.f, h + 103u);
              emitLocal(PlacementKind::MusselBedCluster, localPoolDir(1.48, -1.04),
                        poolWaterAlt + 0.04 * double(sc), hs.groundH, hs.waterH,
                        minG, 1.95f * sc, yaw + 0.8f, 0.f, 0.70f, 0.45f, 1.16f,
                        1.f, 160.f, h + 104u);
            }
          }
        }
      }
    }
  }

  // --- Tier 2: Estuarine Mudflat Props & Intertidal Encrusted Boulders (~12 m grid) ---
  {
    const double reach = 145. * reachScale;
    const int cells = tierCells(12.0);
    for (int f = 0; f < 6; ++f) {
      FaceWindow w = capWindow(centerDir, f, cells, reach);
      for (int cy = w.y0; cy < w.y1; ++cy) {
        for (int cx = w.x0; cx < w.x1; ++cx) {
          uint32_t h = cellHash(f, 2, cx, cy, key);
          if (roll01(h, 3u) > 0.46f)
            continue;
          Axis d = cellDirection(f, cells, cx, cy, h);
          if (arcMetres(d, centerDir) > reach)
            continue;
          if (!ignoreHeroExclusion && inHeroExclusion(d))
            continue;
          float coarseH =
              groundFn ? groundFn(d) : land.terrain.ground({d.x, d.y, d.z}, 0.f).h;
          float wH = waterFn ? waterFn(d) : 0.f;
          float rel = coarseH - wH;
          if (rel < -0.65f || rel > 3.1f)
            continue;
          HabitatSample hs = evaluateHabitat(land, d, groundFn, waterFn);
          float yaw = roll01(h, 5u) * 6.2831853f;
          float pick = roll01(h, 6u);

          // 2A. Calm estuary mudflat knees, cup lotus, pitcher tufts, mossy snags, waders.
          if (hs.estuaryWeight >= 0.20f && hs.waveExposure < 0.55f &&
              hs.grade <= 0.45f && hs.relElev >= -0.35f && hs.relElev <= 1.80f) {
            if (roll01(h, 4u) <= 0.26f + 0.50f * hs.estuaryWeight) {
              PlacementKind pk = PlacementKind::ShoreLotus;
              float sc = 1.0f, span = 0.6f, bury = 0.06f, damp = 0.32f,
                    follow = 0.42f;
              std::array<float, 4> tint{1.f, 1.f, 1.f, 0.f};
              if (hs.relElev >= -0.25f && hs.relElev <= 0.85f && pick < 0.28f) {
                pk = PlacementKind::ShoreKnees;
                sc = 0.72f + 0.32f * roll01(h, 7u);
                span = 0.45f * sc;
                bury = 0.07f * sc;
                damp = 0.42f;
              } else if (hs.relElev >= -0.20f && hs.relElev <= 0.95f &&
                         pick < 0.62f) {
                pk = PlacementKind::ShoreLotus;
                sc = 1.08f + 0.48f * roll01(h, 7u);
                span = 0.55f * sc;
                bury = 0.05f * sc;
              } else if (hs.relElev >= -0.05f && hs.relElev <= 1.15f &&
                         pick < 0.74f) {
                pk = PlacementKind::ShorePitcher;
                sc = 0.78f + 0.28f * roll01(h, 7u);
                span = 0.40f * sc;
                bury = 0.05f * sc;
              } else if (hs.relElev >= -0.35f && hs.relElev <= 0.45f &&
                         pick < 0.88f) {
                pk = PlacementKind::ShoreMossSnag;
                sc = 0.95f + 0.45f * roll01(h, 7u);
                span = 0.90f * sc;
                bury = 0.14f * sc;
                damp = 0.50f;
              } else if (hs.relElev >= 0.30f && pick < 0.95f) {
                pk = PlacementKind::ShoreDriftwood;
                sc = 1.10f + 0.55f * roll01(h, 7u);
                span = 0.95f * sc;
                bury = 0.10f * sc;
                damp = 0.22f;
                tint = {.86f, .88f, .86f, .82f};
              } else if (hs.relElev >= -0.26f && hs.relElev <= -0.02f) {
                pk = PlacementKind::ShoreWader;
                sc = 1.25f + 0.22f * roll01(h, 7u);
                span = 0.25f;
                bury = 0.01f;
                follow = 0.05f;
                damp = 0.38f;
                tint = {.94f, .95f, .93f, .32f};
              } else {
                continue;
              }
              float minG = minFootprintGround(land, d, span, hs.groundH, groundFn);
              double footAlt = double(minG) - double(bury);
              emitLocal(pk, d, footAlt, hs.groundH, hs.waterH, minG, sc, yaw,
                        follow, damp, float(double(hs.waterH) - footAlt) + 0.14f,
                        1.f, 0.f, 220.f, h, 1.f, tint);
              continue;
            }
          }

          // 2B. Exposed rocky coastal strand encrusted boulders, wave-cut ledges & driftwood.
          if (hs.strandWeight >= 0.20f && hs.grade <= 0.62f &&
              hs.relElev >= -0.55f && hs.relElev <= 2.90f) {
            if (roll01(h, 8u) <= 0.34f + 0.56f * hs.strandWeight) {
              PlacementKind pk = PlacementKind::ShoreBoulder;
              float sc = 1.0f, span = 0.8f, bury = 0.14f, damp = 0.62f,
                    follow = 0.35f, aspectY = 1.f;
              std::array<float, 4> tint{1.f, 1.f, 1.f, 0.f};
              if (hs.relElev <= 1.85f && pick < 0.34f) {
                pk = PlacementKind::ShoreBoulder;
                sc = 0.78f + 0.48f * roll01(h, 9u);
                span = 0.75f * sc;
                bury = 0.16f * sc;
                aspectY = 0.52f + 0.16f * roll01(h, 10u);
              } else if (hs.relElev <= 1.65f && pick < 0.58f) {
                pk = PlacementKind::ShoreLedge;
                sc = 1.15f + 0.65f * roll01(h, 9u);
                span = 1.10f * sc;
                bury = 0.18f * sc;
                aspectY = 0.42f + 0.12f * roll01(h, 10u);
                tint = {.36f, .40f, .46f, .78f};
              } else if (hs.relElev >= 0.15f && pick < 0.80f) {
                pk = PlacementKind::AngularCoastBoulder;
                sc = 0.95f + 1.15f * roll01(h, 9u);
                span = 0.95f * sc;
                bury = 0.28f * sc;
                damp = 0.55f;
              } else if (hs.relElev <= 1.15f && pick < 0.90f) {
                pk = PlacementKind::BasaltSteppedLedge;
                sc = 0.95f + 0.55f * roll01(h, 9u);
                span = 1.25f * sc;
                bury = 0.24f * sc;
                damp = 0.68f;
              } else if (hs.relElev >= 0.50f && hs.grade <= 0.45f) {
                pk = PlacementKind::ShoreDriftwood;
                sc = 0.62f + 0.42f * roll01(h, 9u);
                span = 0.75f * sc;
                bury = 0.08f * sc;
                damp = 0.16f;
                tint = {.90f, .92f, .94f, .95f};
              } else {
                continue;
              }
              float minG = minFootprintGround(land, d, span, hs.groundH, groundFn);
              double footAlt = double(minG) - double(bury);
              emitLocal(pk, d, footAlt, hs.groundH, hs.waterH, minG, sc, yaw,
                        follow, damp, float(double(hs.waterH) - footAlt) + 0.55f,
                        pk == PlacementKind::AngularCoastBoulder ? 0.76f : 1.f,
                        1.f, 260.f, h, aspectY, tint);
            }
          }
        }
      }
    }
  }

  // --- Tier 3: Dense Riparian Sedge/Reed Ribbons, River Stones & Coastal Tussocks (~5.5 m grid) ---
  {
    const double reach = 135. * reachScale;
    const int cells = tierCells(5.5);
    for (int f = 0; f < 6; ++f) {
      FaceWindow w = capWindow(centerDir, f, cells, reach);
      for (int cy = w.y0; cy < w.y1; ++cy) {
        for (int cx = w.x0; cx < w.x1; ++cx) {
          uint32_t h = cellHash(f, 3, cx, cy, key);
          if (roll01(h, 3u) > 0.58f)
            continue;
          Axis d = cellDirection(f, cells, cx, cy, h);
          if (arcMetres(d, centerDir) > reach)
            continue;
          if (!ignoreHeroExclusion && inHeroExclusion(d))
            continue;
          float coarseH =
              groundFn ? groundFn(d) : land.terrain.ground({d.x, d.y, d.z}, 0.f).h;
          float wH = waterFn ? waterFn(d) : 0.f;
          float rel = coarseH - wH;
          if (rel < -3.5f || rel > 26.0f)
            continue;
          HabitatSample hs = evaluateHabitat(land, d, groundFn, waterFn);
          float yaw = roll01(h, 5u) * 6.2831853f;
          float pick = roll01(h, 6u);

          // 3A. Calm estuary dense sedges, reeds & wet river stones.
          if (hs.estuaryWeight >= 0.18f && hs.waveExposure < 0.55f &&
              hs.grade <= 0.48f && hs.relElev >= -0.75f && hs.relElev <= 2.20f) {
            if (roll01(h, 4u) <= 0.34f + 0.58f * hs.estuaryWeight) {
              PlacementKind pk = PlacementKind::RiparianSedgeClump;
              float sc = 0.85f + 0.50f * roll01(h, 7u), bury = 0.06f,
                    follow = 0.35f, damp = 0.28f;
              if (hs.relElev < -0.18f) {
                pk = PlacementKind::AngularRiverStone;
                sc = 0.45f + 0.50f * roll01(h, 7u);
                bury = 0.14f * sc;
                follow = 0.60f;
                damp = 0.72f;
              } else if (pick < 0.45f) {
                pk = PlacementKind::RiparianSedgeClump;
              } else if (pick < 0.82f) {
                pk = PlacementKind::RiparianReedClump;
                sc = 0.92f + 0.55f * roll01(h, 7u);
              } else {
                pk = PlacementKind::AngularRiverStone;
                sc = 0.55f + 0.45f * roll01(h, 7u);
                bury = 0.12f * sc;
                follow = 0.55f;
                damp = 0.60f;
              }
              float minG = minFootprintGround(land, d, 0.45f * sc, hs.groundH, groundFn);
              double footAlt = double(minG) - double(bury);
              emitLocal(pk, d, footAlt, hs.groundH, hs.waterH, minG, sc, yaw,
                        follow, damp, float(double(hs.waterH) - footAlt) + 0.18f,
                        1.f, 0.f, 165.f, h);
              continue;
            }
          }

          // 3B. Coastal tussock grass on dry upper rocky strand & submerged kelp nearshore.
          if (hs.strandWeight >= 0.16f && hs.grade <= 0.72f) {
            if (hs.relElev >= 1.05f && hs.relElev <= 25.0f &&
                roll01(h, 8u) <= 0.32f + 0.45f * hs.strandWeight) {
              float sc = 1.65f + 1.45f * roll01(h, 9u);
              float minG = minFootprintGround(land, d, 0.55f, hs.groundH, groundFn);
              emitLocal(PlacementKind::CoastalTussock, d, double(minG) - 0.14,
                        hs.groundH, hs.waterH, minG, sc, yaw, 0.45f, 0.16f,
                        float(hs.waterH - minG) + 0.45f, 1.28f, 1.f, 260.f, h);
            } else if (hs.relElev >= -3.5f && hs.relElev <= -0.95f &&
                       roll01(h, 8u) <= 0.25f + 0.40f * hs.strandWeight) {
              float sc = 0.58f + 0.38f * roll01(h, 9u);
              float minG = minFootprintGround(land, d, 0.50f, hs.groundH, groundFn);
              emitLocal(PlacementKind::SubmergedKelp, d, double(minG) - 0.28,
                        hs.groundH, hs.waterH, minG, sc, yaw, 0.25f, 0.95f,
                        float(hs.waterH - minG) + 0.55f, 0.86f, 1.f, 90.f, h);
            }
          }
        }
      }
    }
  }

  return result;
}

} // namespace riparian_scatter
} // namespace planet
