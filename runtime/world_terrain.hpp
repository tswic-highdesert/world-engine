#pragma once

#include "landscape.hpp"
#include "world_detail.hpp"
#include "world_erosion.hpp"

// Metres, +z downstream. One fixed geography shared by navigation and
// rendering.
namespace watershed {
using outcrop_terrain::noise;
using outcrop_terrain::smooth;
constexpr int extent = 24576, spacing = 24, cells = 2 * extent / spacing;
inline float ramp(float a, float b, float v) {
  return smooth((v - a) / (b - a));
}
inline float bell(float t) { return std::exp(-t * t); }
inline float reach(float z, float a, float b) {
  return std::clamp(z - a, 0.f, b - a);
}

inline float riverX(float z) {
  return 1450 * std::sin(z * .00029f + .46f) +
         850 * std::sin(z * .00053f - .8f) + .083f * z;
}
// Level lake reaches and two bedrock sills. Both lips lie on terrain grid rows.
constexpr float upperFall = -14784, lowerFall = -6144;
inline float level(float z) {
  return .041f * reach(-z, 17520, extent) + .021f * reach(-z, 12240, 17520) +
         .023f * reach(-z, 2256, 7440) + .014f * reach(-z, -4704, -1824) +
         192 * (1 - ramp(upperFall, upperFall + spacing, z)) +
         156 * (1 - ramp(lowerFall, lowerFall + spacing, z));
}
// Oblique fracture across each sill. Water projects beyond this line before
// gravity turns the sheet down into the plunge pool.
inline float lipOffset(float lip, float x) {
  float u = x - riverX(lip);
  return .24f * std::clamp(u, -260.f, 260.f) + 27 * std::sin(u * .020f) +
         12 * std::sin(u * .047f + .6f);
}
inline float sillHeight(float x, float z) {
  float y = level(z);
  for (float lip : {upperFall, lowerFall})
    if (std::abs(z - lip) < 140) {
      float offset = lipOffset(lip, x);
      y += (lip == upperFall ? 192 : 156) *
           (ramp(lip, lip + spacing, z) -
            ramp(lip + offset, lip + offset + spacing, z));
    }
  return y;
}
inline float width(float z) {
  float inlet = ramp(3300, 10500, z);
  return 110 + 24 * std::sin(z * .0013f) + 16 * std::sin(z * .0022f + .9f) +
         105 * bell((z - lowerFall) / 180) + 70 * bell((z - upperFall) / 165) +
         1210 * bell((z + 9830) / 1540) + 1740 * bell((z + 100) / 1310) +
         inlet *
             (2000 + 530 * std::sin(z * .00048f) + 280 * std::sin(z * .0009f));
}
// Bedrock headlands and coves nibble each shore independently. Narrow streams
// change course at a different scale from the drowned glacial trough.
inline float bankWidth(float z, float side) {
  float w = width(z), key = side * 13.87f;
  float coast = noise(z * .00068f, key) - .48f,
        cove = noise(z * .0021f, key + 7) - .48f;
  return w * (1 + .55f * coast + .25f * cove) +
         20 * (noise(z * .006f, key + 5) - .5f);
}
struct Tributary {
  float join, side, length, grade;
};
constexpr Tributary streams[] = {{-600, 1, 19300, .0065f},
                                 {-9520, -1, 16300, .051f},
                                 {2750, -1, 12200, .027f}};
inline float creekZ(const Tributary &s, float d) {
  float phase = s.join * .00081f;
  float meander = 535 * (std::sin(d * .00066f + phase) - std::sin(phase)) +
                  228 * (std::sin(d * .00129f - phase) + std::sin(phase));
  float bend =
      515 * (noise(d * .00048f, s.join * .011f) - noise(0, s.join * .011f)) +
      83 * (noise(d * .0023f, phase) - noise(0, phase));
  return s.join - .32f * d + meander + bend;
}
inline float creekWidth(const Tributary &s, float d) {
  // The lower eastern stream fans into a drowned, braided reach. Both the
  // water mesh and the bank survey use this cross-section.
  float fan = s.side > 0 ? 166.f * ramp(900, 3400, d) * (1 - ramp(4900, 8600, d)) : 0.f;
  return (90 + fan + 17 * std::sin(d * .0014f)) *
         (1 - .67f * ramp(s.length - 3300, s.length, d));
}
inline float braidOffset(float d) {
  float fan = ramp(3200, 4550, d) * (1 - ramp(8300, 10500, d));
  return fan *
         (390 + 260 * noise(d * .00076f, 11) + 170 * std::sin(d * .0021f));
}
inline float mouthDistance(const Tributary &s) {
  // The mouth is the intersection with the actual, asymmetric lake shore.
  static const auto mouths = []() {
    std::array<float, 3> result{};
    int i = 0;
    for (auto &v : streams) {
      float d = 0;
      while (d < v.length) {
        float z = creekZ(v, d), x = riverX(v.join) + d * v.side;
        if ((x - riverX(z)) * v.side >= bankWidth(z, v.side))
          break;
        d += 6;
      }
      result[i++] = d;
    }
    return result;
  }();
  for (unsigned i = 0; i < mouths.size(); ++i)
    if (s.join == streams[i].join)
      return mouths[i];
  return 0;
}
inline float creekLevel(const Tributary &s, float d) {
  float mouth = mouthDistance(s);
  if (d <= mouth)
    return level(creekZ(s, d));
  float headwater =
      s.side < 0 ? .14f * std::max(0.f, d - s.length + 3350) : 0.f;
  return level(creekZ(s, mouth)) + s.grade * (d - mouth) + headwater;
}

// Keep the surveyed bed and both banks of streams that continue out through
// the transition into planetary terrain. The estuary opens into global ocean.
inline float planetCorridorWeight(float x, float z) {
  float edge = std::max(std::abs(x), std::abs(z));
  if (edge < 15500 || edge > 24000)
    return 0;
  float rx = riverX(z);
  float margin = std::abs(x - rx) - bankWidth(z, x < rx ? -1.f : 1.f);
  float preserve = (1 - ramp(220, 880, margin)) * (1 - ramp(13600, 15600, z));
  for (const auto &s : streams) {
    float d = (x - riverX(s.join)) * s.side;
    if (d <= 0 || d >= s.length + 1400)
      continue;
    float bank = std::abs(z - creekZ(s, d)) - creekWidth(s, d);
    preserve =
        std::max(preserve, (1 - ramp(200, 810, bank)) *
                               (1 - ramp(s.length + 550, s.length + 1400, d)));
  }
  return preserve * ramp(15500, 15900, edge) * (1 - ramp(23200, 24000, edge));
}
inline float planetSpringRise(float x, float z) {
  if (z > -22000 || z < -24000)
    return 0;
  return 160 * ramp(22000, 23200, -z) * (1 - ramp(23400, 24000, -z)) *
         (1 - ramp(240, 750, std::abs(x - riverX(z))));
}

// Fold the survey at its borders, then sample in rotated ranges so adjacent
// foothills and ridge crests remain continuous over the full watershed.
inline float surveyed(float x, float z) {
  auto axis = [](float a) {
    float m = std::fmod(std::abs(a), 2.f * (massif::side - 1));
    return std::min(m, 2.f * (massif::side - 1) - m);
  };
  float u = axis(419 + x * .046f + z * .017f),
        v = axis(476 + z * .043f - x * .021f);
  int i = std::min(int(u), massif::side - 2),
      j = std::min(int(v), massif::side - 2);
  const auto *p = massif::elevations.data() + j * massif::side + i;
  float top = p[0] + (p[1] - p[0]) * (u - i),
        low =
            p[massif::side] + (p[massif::side + 1] - p[massif::side]) * (u - i);
  return std::max(0.f, top + (low - top) * (v - j) - 2052.f);
}
// Resistant basalt caps stand above wave-cut platforms in the drowned reach.
// The skewed, faceted cross section and common bedding make the stacks read
// as remnants of the same headland even after the sea breaches their saddles.
struct Stack {
  float x, z, radius, depth, height, lean;
};
constexpr Stack stacks[] = {
    {-1260, 5530, 410, 610, 650, .19f},  {-850, 5240, 255, 350, 485, -.28f},
    {-1465, 4990, 160, 210, 304, .33f},  {-580, 4800, 130, 190, 250, -.16f},
    {1380, 7350, 510, 700, 790, -.19f},  {1750, 6950, 208, 374, 440, -.32f},
    {530, -900, 270, 450, 365, .25f},    {960, -1400, 145, 240, 210, -.11f},
    {-1250, -10500, 270, 535, 390, .11f}};
inline float seaStacks(float x, float z, float water, float ground, float fold,
                       float grit) {
  float top = ground;
  for (auto s : stacks) {
    float dz = (z - s.z) / s.depth, dx = (x - s.x) / s.radius - dz * s.lean;
    if (std::abs(dx) > 1.6f || std::abs(dz) > 1.6f)
      continue;
    float d = std::max({std::abs(dx) * .93f + .23f * std::abs(dz),
                        std::abs(dz) + .13f * std::abs(dx),
                        std::abs(.68f * dx + .75f * dz)});
    float ribs = noise(dx * 7 + dz * 2.4f + fold, dz * 5 + grit);
    float fracture = std::abs(std::sin(6.7f * dx - 7.3f * dz + 2.7f * fold));
    d += (fold - .5f) * .44f + (grit - .5f) * .22f + (ribs - .5f) * .21f +
         .13f * (1 - fracture);
    float platform = (1 - ramp(.72f, 1.45f, d)) * (50 + 35 * grit);
    float face = std::max(0.f, 1.f - d);
    float crest =
        std::pow(face, .51f) * (.60f + .31f * fold + .16f * ribs - .24f * dz);
    crest +=
        .18f * (1 - ramp(.42f, .52f, d)) + .11f * (1 - ramp(.65f, .73f, d));
    float flutes = (1 - ramp(.41f, .80f, d)) *
                   (.13f * std::abs(std::sin(dx * 8.4f + dz * 4.1f + fold)));
    top = std::max(top,
                   ground + (1 - ramp(1.05f, 1.45f, d)) *
                                std::max(0.f, water - 58 + platform +
                                                  s.height * (crest + flutes) -
                                                  ground));
  }
  return top;
}
// Three horns share a sweeping arête. The asymmetrical faces break on a
// diagonal fault and descend into a hanging glacial cirque above the fjord.
inline float crown(float x, float z, float fold, float grit) {
  float dx = x + 6000, dz = z + 2550;
  if (std::abs(dx) > 6200 || std::abs(dz) > 6800)
    return 0;
  float warp = 180 * (fold - .5f) + 58 * (grit - .5f);
  float crest = std::max(
      {outcrop_terrain::summit(dx + warp, dz, 0, 0, 3350, 2400, 4300, .47f),
       outcrop_terrain::summit(dx + warp, dz, -1480, 950, 2590, 1870, 2350,
                               -.24f),
       outcrop_terrain::summit(dx + warp, dz, 1230, -1070, 2910, 1840, 3000,
                               .22f)});
  float along = (dx - .43f * dz) * .0019f;
  float spurs = noise(along + fold * .85f,
                      dz * .00061f + noise(dx * .00043f, dz * .00043f));
  float ribs =
      std::abs(2 * noise(along * 2.8f + spurs, dz * .0011f + grit * .15f) - 1);
  return crest * (.78f + .22f * spurs + .085f * ribs + .025f * grit);
}
struct IceTongue {
  float cover, thickness, bed;
};
inline IceTongue iceTongue(float x, float z) {
  if (z > -9600 || z < -15300 || x > 0 || x < -11500)
    return {};
  float inland = riverX(z) - bankWidth(z, -1) - x;
  if (inland < -270 || inland > 7900)
    return {};
  float axis = -11350 - .31f * inland + 124 * std::sin(inland * .00092f);
  float wide =
      475 + 188 * ramp(50, 2700, inland) + 94 * std::sin(inland * .0013f);
  float side = std::abs(z - axis) / wide;
  if (side > 1.32f)
    return {};
  float lobes = noise(x * .0031f, z * .0028f), toes = noise(z * .006f, 65);
  float front = inland + 143 - 240 * side * side + 79 * toes;
  float cap = ramp(-30, 57, front) *
              (1 - ramp(.83f, 1.22f, side + .15f * (lobes - .5f))) *
              (1 - ramp(6490, 7820, inland));
  float medial = noise(inland * .00092f, (z - axis) * .002f);
  float rift = std::abs(std::sin(inland * .024f + side * side * 2.8f +
                                 lobes * 3.5f + 5 * medial));
  float shear = std::abs(2 * noise(x * .008f + 1.5f * lobes, z * .0047f) - 1);
  float serac = (1 - ramp(.06f, .53f, rift)) * (27 + 46 * medial) +
                (1 - ramp(.02f, .20f, shear)) * 26;
  float bed =
      level(-11350) + 10 +
      std::max(0.f, inland) * (.12f + .000012f * std::max(0.f, inland)) +
      60 * side * side;
  return {cap, cap * (118 + 58 * lobes + 68 * ramp(0, 2500, inland) - serac),
          bed};
}
struct Terrain {
  std::vector<float> heights;
  std::vector<uint8_t> runoff;
  RockDetail detail;
  std::vector<uint8_t> ice, shore, snow;
  static float elevation(float x, float z) {
    float rx = riverX(z), dx = x - rx, w = bankWidth(z, dx < 0 ? -1 : 1),
          bank = std::abs(dx) - w, water = sillHeight(x, z);
    float broad = noise(x * .00029f, z * .00029f),
          fold = noise(x * .0015f, z * .0015f),
          grit = noise(x * .006f, z * .006f);
    float plains =
        ramp(600, 5700, dx) * (1 - ramp(4500, 13000, std::abs(z + 1500)));
    // The alpine divide is confined to the northwest. East and south, a
    // curving break of slope opens into an extensive alluvial foreland. Keep
    // resistant headlands along the inner fjord, including the sea cave.
    float front = z + .49f * dx + (broad - .5f) * 4800;
    float piedmont =
        ramp(-5200, 3500, front) * ramp(1350, 4500, bank) *
        (1 - .42f * bell((x + 6000) / 3500) * bell((z + 2500) / 4100));
    plains = std::max(plains, piedmont);
    float relief = surveyed(x + 850 * broad, z + 510 * fold);
    float flank = ramp(-80, 3000 + 1700 * broad, bank);
    float high = (.21f + 1.48f * relief / 2100) * relief + 210 * broad +
                 72 * fold + 19 * grit;
    // Shallow abandoned channels and their paired levees break up the broad
    // plain without filling it with hills. Their scale suits future jungle.
    float channel = (fold - .5f) + .38f * (broad - .5f) + .065f * (grit - .5f);
    float levees = 8 * bell((std::abs(channel) - .13f) / .055f);
    float floodBed =
        35 + 29 * broad + 14 * fold + levees - 14 * bell(channel / .08f);
    float h = water + flank * (high * (1 - .986f * plains) + floodBed * plains +
                               crown(x, z, fold, grit) * (1 - plains));
    // The sill breaks across the gorge, then grades into the regional upland.
    // Its elevation must never impose a straight cliff across distant ranges.
    for (float lip : {upperFall, lowerFall}) {
      float drop = lip == upperFall ? 192 : 156;
      float offset = (broad - .5f) * 1700 + dx * .19f;
      float sill = lip + lipOffset(lip, x);
      h += drop *
           (ramp(sill, sill + spacing, z) -
            ramp(lip - 1700 + offset, lip + 1700 + offset, z)) *
           ramp(70, 1250, bank);
    }
    // Broken escarpments and mineral terraces along the fjord and upland lakes.
    float cliffRegion = .34f + .66f * ramp(-3400, 7500, z);
    float wallNoise = noise(x * .00062f + 13, z * .00062f - 4);
    float buttress = noise(x * .0029f, z * .0029f);
    float edge = 110 + 950 * broad + 310 * fold + 85 * grit;
    float escarpment = ramp(edge, edge + 37 + 170 * fold, bank);
    h += cliffRegion * (80 + 880 * wallNoise) * ramp(.32f, .72f, wallNoise) *
         escarpment * (1 - .94f * plains);
    // Differential erosion exposes rock ribs and buries their toes in talus.
    float talus = ramp(-125, 460, bank);
    h += talus *
         ((fold - .36f) * 114 + (grit - .40f) * 41 + (buttress - .4f) * 53) *
         (1 - .80f * plains);
    float shore = ramp(-w * .68f, 0, bank);
    h += shore * (9 + 18 * fold) -
         (1 - ramp(-w * .70f, 45, bank)) * (23 + .07f * width(z));
    // Shoals and partly submerged shelves break up the expanse of lake water.
    float lake = ramp(300, 1200, w);
    h += lake * (1 - ramp(20, 350, bank)) * (60 + 90 * broad) *
         ramp(.52f, .81f, fold + .25f * grit);
    // Detached basalt benches interrupt the older, eroded ranges inland.
    float beds = broad + .18f * fold + .045f * grit;
    h += flank * (1 - plains) * ramp(.60f, .75f, beds) * (100 + 245 * fold);
    float scree = noise((x + z * .27f) * .0052f, z * .0042f),
          cracks = noise(x * .011f, z * .012f);
    float rugged = ramp(25, 420, h - water) * (1 - .82f * plains);
    h += rugged * ((scree - .47f) * (65 + 75 * fold) + (cracks - .44f) * 32);
    // Two resistant headlands were notched by the ancestral river. Their
    // galleries meet steep scarps at the water's edge. A shallow intersection
    // with the floodplain would instead slice a long open trench in the turf.
    float reachSill = z - lowerFall;
    float spur =
        dx < 0 ? ramp(-210, 160, reachSill) * (1 - ramp(1610, 2140, reachSill))
               : ramp(8510, 9090, z) * (1 - ramp(10980, 11640, z));
    if (spur > 0 && bank > -20 && bank < 1900) {
      float toe = 34 + 43 * std::sin(z * .006f + 2 * fold) + 19 * grit;
      float cap = ramp(toe, toe + 48 + 13 * fold, bank);
      float taper = 1 - ramp(570, 1880, bank);
      // Floods scour the plunge-pool apron below the lower lip of the cave.
      // Its opening cuts through the wall, never a long slot in the flat bank.
      float scour = dx < 0 ? spur * (1 - cap) * (1 - ramp(210, 440, bank)) : 0;
      h -= scour * std::max(0.f, h - (water + 2 + 4 * fold));
      h += spur * cap * taper * (99 + 74 * fold + 21 * grit);
    }
    for (float lip : {upperFall, lowerFall})
      if (std::abs(z - lip) < 260) {
        float u = x - riverX(lip), d = z - lip - lipOffset(lip, x);
        float ledge = bell((u + 32) / 23) * bell((d + 4) / 78) +
                      .82f * bell((u - 68) / 21) * bell((d - 15) / 63);
        h += (52 + 38 * grit) * ledge;
      }
    h = seaStacks(x, z, water, h, fold, grit);
    for (const auto &s : streams) {
      float d = (x - riverX(s.join)) * s.side;
      if (d < 0 || d > s.length + 1300)
        continue;
      float transverse = z - creekZ(s, d), cw = creekWidth(s, d);
      float off = std::abs(transverse);
      if (s.side > 0 && d > 3200 && d < 10500)
        off = std::min(off, std::abs(transverse - braidOffset(d)) * 1.48f);
      if (off > 2900)
        continue;
      float margin = 1800 + 890 * noise(x * .0008f, z * .0008f),
            flood = ramp(cw, margin, off);
      // Bend the headwall around the spring and lift it into the surrounding
      // cirque.
      float cirque = d + off * off / 1350.f;
      float end = ramp(s.length - 100, s.length + 1050, cirque);
      float head = 1 - ramp(s.length + 580, s.length + 1300, cirque);
      float mouth = ramp(-160, 470, d);
      float bed = creekLevel(s, d) - 13 + 26 * ramp(.45f * cw, 1.5f * cw, off) +
                  std::max(0.f, off - cw) * (.10f + .17f * broad);
      // On the lower eastern tributary, fine sediment settles into a broad
      // bench. Resistant flows rise behind it in two irregular steps.
      float estuary = s.side > 0 ? ramp(650, 2300, d) * (1 - ramp(7500, 10800, d)) : 0.f;
      if (estuary > 0) {
        float shore = off - cw;
        float toe = 270 + 155 * fold + 76 * grit;
        float ledge = ramp(toe, toe + 48 + 34 * grit, shore);
        float rim = ramp(toe + 190, toe + 280, shore);
        float bench = creekLevel(s, d) - 8 + 8.35f * ramp(-.95f * cw, 5, shore)
                      + .005f * std::max(0.f, shore) + 1.3f * (grit - .5f);
        float bluff = ledge * (60 + 54 * broad) + rim * (68 + 87 * fold);
        float shape = estuary * (1 - ramp(660, 1120, shore));
        bed += shape * (bench + bluff - bed);
        flood *= 1.f - shape;
      }
      float cut = bed + flood * (330 + 600 * fold);
      h -= mouth * (1 - end) * (1 - ramp(430, margin, off)) *
           std::max(0.f, h - cut);
      // Close the opposite bank even where the stream crosses a low plain.
      float floodplain =
          (1 - ramp(cw * 1.6f, 2500, off)) * ramp(-40, 230, bank);
      h += head * mouth * floodplain * std::max(0.f, bed + end * 65 - h);
    }
    return h;
  }
  void bake() {
    if (massif::elevations.size() != massif::side * massif::side)
      throw std::logic_error(
          "Load the terrain survey before baking the watershed");
    heights.resize(size_t(cells + 1) * (cells + 1));
    std::vector<uint8_t> erodibility(heights.size());
    ice.resize(heights.size());
    shore.resize(heights.size());
    for (int j = 0; j <= cells; ++j) {
      float z = float(j * spacing - extent), rx = riverX(z), water = level(z);
      for (int i = 0; i <= cells; ++i) {
        float x = float(i * spacing - extent);
        auto k = j * (cells + 1) + i;
        auto glacier = iceTongue(x, z);
        float bedrock = elevation(x, z);
        heights[k] = bedrock -
                     glacier.cover * std::max(0.f, bedrock - glacier.bed) +
                     glacier.thickness;
        ice[k] = uint8_t(255 * glacier.cover);
        float resistance = ramp(20, 200, heights[k] - water);
        float bank = std::abs(x - rx) - bankWidth(z, x < rx ? -1 : 1);
        float wet =
            (1 - ramp(2, 22, heights[k] - water)) * (1 - ramp(0, 145, bank));
        for (auto &s : streams) {
          float d = (x - riverX(s.join)) * s.side;
          if (d > 0 && d < s.length + 1400) {
            float offset = z - creekZ(s, d), w = creekWidth(s, d);
            float off = std::abs(offset);
            if (s.side > 0)
              off = std::min(off, 1.48f * std::abs(offset - braidOffset(d)));
            resistance *= ramp(1.6f * w, 480, off);
            wet =
                std::max(wet, (1 - ramp(2, 22, heights[k] - creekLevel(s, d))) *
                                  (1 - ramp(w, 1.7f * w, off)));
          }
        }
        shore[k] = uint8_t(255 * wet);
        erodibility[k] = uint8_t(
            255 * (1 - glacier.cover) * resistance *
            ramp(80, 430, std::abs(x - rx) - bankWidth(z, x < rx ? -1 : 1)));
      }
    }
    runoff = erodeWatershed(heights, cells + 1, spacing, erodibility);
    snow.resize(heights.size());
    for (int z = 0; z <= cells; ++z)
      for (int x = 0; x <= cells; ++x) {
        size_t k = size_t(z) * (cells + 1) + x;
        float lee = noise(x * .027f, z * .027f);
        snow[k] = uint8_t(255 * ramp(1180, 1660, heights[k] + 390 * lee +
                                      .36f * runoff[k]));
      }
    detail.bake();
  }
  float frozenCover(size_t cell) const {
    return std::max(2.f * ice[cell], float(snow[cell])) / 255.f;
  }
  // Match linear filtering of the GPU survey mask at a tree contact.
  float frozenCoverAt(float x, float z) const {
    float u = std::clamp((x + extent) / spacing, 0.f, float(cells));
    float v = std::clamp((z + extent) / spacing, 0.f, float(cells));
    int i = std::min(int(u), cells - 1), j = std::min(int(v), cells - 1);
    size_t k = size_t(j) * (cells + 1) + i;
    auto row = [&](size_t cell) {
      return frozenCover(cell) + (u - i) * (frozenCover(cell + 1) - frozenCover(cell));
    };
    return row(k) + (v - j) * (row(k + cells + 1) - row(k));
  }
  // Match the two triangles of the finest visible terrain grid, including
  // sills.
  float coarse(float x, float z, float *amplitude = nullptr) const {
    float u = std::clamp((x + extent) / spacing, 0.f, float(cells)),
          v = std::clamp((z + extent) / spacing, 0.f, float(cells));
    int i = std::min(int(u), cells - 1), j = std::min(int(v), cells - 1);
    u -= i;
    v -= j;
    const float *p = heights.data() + j * (cells + 1) + i;
    if (amplitude) {
      float dx = p[1] - p[0], dz = p[cells + 1] - p[0];
      *amplitude = 1.8f + std::min(17.f, (std::abs(dx) + std::abs(dz)) * .30f);
    }
    if (u + v < 1)
      return p[0] + u * (p[1] - p[0]) + v * (p[cells + 1] - p[0]);
    return p[cells + 2] + (1 - u) * (p[cells + 1] - p[cells + 2]) +
           (1 - v) * (p[1] - p[cells + 2]);
  }
  float vertexHeight(float x, float z) const {
    float amplitude;
    float y = coarse(x, z, &amplitude);
    return y + amplitude * detail.sample(x, z, y);
  }
  float ground(float x, float z) const {
    constexpr float step = 6;
    float gx = std::floor(x / step) * step, gz = std::floor(z / step) * step,
          u = (x - gx) / step, v = (z - gz) / step;
    float b = vertexHeight(gx + step, gz), c = vertexHeight(gx, gz + step);
    if (u + v < 1) {
      float a = vertexHeight(gx, gz);
      return a + (b - a) * u + (c - a) * v;
    }
    float d = vertexHeight(gx + step, gz + step);
    return d + (c - d) * (1 - u) + (b - d) * (1 - v);
  }
};
} // namespace watershed
