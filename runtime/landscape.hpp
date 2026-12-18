#pragma once

#include "common.hpp"
#include "massif.hpp"
#include <cstdint>

namespace outcrop_terrain {
inline uint32_t hash(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  return x ^ (x >> 16);
}

inline float random01(uint32_t key) {
  return float(hash(key) >> 8) / 16777216.f;
}

inline float smooth(float t) {
  t = std::clamp(t, 0.f, 1.f);
  return t * t * (3.f - 2.f * t);
}

inline float noise(float x, float z) {
  int ix = int(std::floor(x)), iz = int(std::floor(z));
  float u = smooth(x - ix), v = smooth(z - iz);
  auto sample = [](int i, int j) {
    return random01(uint32_t(i) * 887u + uint32_t(j) * 65537u);
  };
  float a = sample(ix, iz), b = sample(ix, iz + 1);
  return (a + u * (sample(ix + 1, iz) - a)) * (1 - v) +
         (b + u * (sample(ix + 1, iz + 1) - b)) * v;
}

constexpr float seaLevel = -2.8f;

inline float nearShore(float x) {
  return -64.f + 13.f * std::sin(x * .046f + 1.4f) +
         16.f * std::sin(x * .018f - .5f) +
         6.f * (noise(x * .108f, 5.8f) - .5f);
}

inline float farShore(float x) {
  return -170.f + 18.f * std::sin(x * .027f + .6f) +
         15.f * std::sin(x * .011f + 2.2f) +
         7.f * (noise(x * .084f, 3.f) - .5f);
}

// Rock spurs with a knife edge, a broad back and a much steeper fractured
// front.
inline float summit(float x, float z, float px, float pz, float elevation,
                    float width, float depth, float rake) {
  float dz = (z - pz) / depth;
  float dx = (x - px - rake * (z - pz)) / width;
  float front = std::max(dz, 0.f);
  float flank = std::max(-.93f * dx, 1.22f * dx);
  float face =
      std::max({flank + .26f * std::abs(dz), .78f * front + .46f * flank,
                -.69f * dz + .28f * flank, 1.13f * front - .19f * dx});
  return elevation * std::max(0.f, 1.f - face);
}

inline float mountains(float x, float z) {
  float foot = smooth((farShore(x) - z) / 46.f);
  float breakage = noise(.055f * x + 30.f, .064f * z);
  float broad = noise(.013f * x, .017f * z + 18.f);
  float toe = 8.f + 22.f * broad + 4.f * breakage;
  // The horn, its broken east arete and a separate rear range have different
  // profiles.
  float warpX = x + 6.f * std::sin(z * .035f) + 6.f * (breakage - .5f);
  float warpZ = z + 7.f * std::sin(x * .032f + .4f);
  float crest =
      std::max({summit(warpX, warpZ, -56.f, -339.f, 83.f, 128.f, 163.f, -.34f),
                summit(warpX, warpZ, -58.f, -339.f, 112.f, 48.f, 126.f, -.37f),
                summit(warpX, warpZ, -80.f, -338.f, 87.f, 38.f, 88.f, -.42f),
                summit(warpX, warpZ, -30.f, -326.f, 74.f, 65.f, 123.f, -.23f),
                summit(warpX, warpZ, -106.f, -306.f, 62.f, 76.f, 112.f, .04f),
                summit(warpX, warpZ, 63.f, -359.f, 74.f, 128.f, 116.f, .38f),
                summit(warpX, warpZ, 93.f, -386.f, 85.f, 102.f, 157.f, .42f),
                summit(warpX, warpZ, 130.f, -352.f, 68.f, 96.f, 121.f, .16f),
                summit(warpX, warpZ, -195.f, -393.f, 79.f, 158.f, 162.f, .34f),
                summit(warpX, warpZ, 245.f, -426.f, 116.f, 148.f, 168.f, -.24f),
                summit(warpX, warpZ, -295.f, -486.f, 112.f, 162.f, 195.f, .16f),
                summit(warpX, warpZ, 7.f, -480.f, 60.f, 148.f, 92.f, .22f)});
  // Oblique drainage channels break up the faces; stepped beds show through at
  // the toe.
  float line = std::abs(
      std::sin(x * .126f + z * .072f + 2.5f * broad + .64f * breakage));
  float scar =
      (3.4f + .055f * crest) * (1.f - line * line) * (1.f - line * line);
  float step = std::floor((z + x * .22f + 8.f * broad) * .12f);
  float terraces = 2.0f * std::sin(step + 1.4f * broad);
  float shoulder = toe + crest + terraces - scar;
  // The surveyed granite massif supplies the central skyline. Outside the
  // survey its foothills join the surrounding ranges and turn down into the
  // fjord.
  float measured = massif::relief(x, z);
  float join = smooth((315.f - std::abs(x)) / 67.f) *
               smooth((-z - 158.f) / 56.f) * smooth((z + 515.f) / 54.f);
  if (massif::elevations.empty())
    join = 0.f;
  float apron = std::min(5.f, measured * .11f);
  float exposed = std::max(0.f, measured + 2.5f + .19f * terraces -
                                    apron * .37f * (1.f - line * line));
  // A drowned western pass lets the weather come in off the water. The
  // northern range gains height gradually along the leeward side of the pass.
  float notch = x + 167.f + .19f * (z + 297.f);
  float throat = smooth(std::abs(notch) / 125.f);
  float headland = .15f + .85f * throat;
  return seaLevel - 2.5f +
         headland * foot * (shoulder * (1.f - join) + exposed * join);
}

inline float swaleDistance(float x, float z) {
  float center = -12.f + 5.8f * std::sin(.078f * z + 1.2f) + .050f * z;
  return std::abs(x - center);
}

inline float height(float x, float z) {
  float south = nearShore(x), north = farShore(x);
  if (z < north)
    return mountains(x, z);
  if (z < south - 8.f) {
    float offshore = std::min(south - 8.f - z, z - north);
    float slope = smooth(offshore / 36.f);
    float channels = noise(x * .064f, z * .058f);
    float rubble = noise(x * .43f, z * .36f);
    return seaLevel - 2.5f - slope * (8.3f + 6.2f * channels + 1.35f * rubble);
  }
  float r = std::hypot(x, z);
  float hummocks = .48f * (noise(x * .40f + 4.2f, z * .28f) - .45f) +
                   1.5f * (noise(x * .089f, z * .074f + 9.2f) - .43f) +
                   3.4f * (noise(x * .036f, z * .031f + 2.5f) - .45f);
  float corridor = -12.f + 7.f * std::sin(.061f * z + .3f);
  float side = smooth((std::abs(x - corridor) - 10.f) / 29.f);
  float meadow =
      -.12f + smooth((r - 2.8f) / 6.f) *
                  (hummocks - .035f * (18.f - z) +
                   side * (1.2f + 2.0f * noise(.042f * x + 8.2f, z * .031f)));
  float runnel = (1.f - smooth(swaleDistance(x, z) / 4.2f));
  meadow -= runnel * (.45f + .50f * noise(x * .095f, z * .072f));
  float shore = seaLevel - 2.5f;
  return shore + smooth((z - south + 8.f) / 18.f) * (meadow - shore);
}

inline void addBoulder(std::vector<Vertex> &mesh, float x, float z, float scale,
                       uint32_t seed) {
  constexpr int sides = 12;
  std::array<V3, sides> foot, shoulder, top;
  float y = height(x, z), aspect = .52f + .52f * random01(seed),
        twist = random01(seed + 13) * 6.28f;
  float rise = scale * (.23f + .50f * random01(seed + 16));
  for (int j = 0; j < sides; ++j) {
    float angle =
        twist + (float(j) + .19f * random01(seed + j + 34)) * 6.283185f / sides;
    float dx = scale * std::cos(angle) * (.76f + .3f * random01(seed + j + 9));
    float dz = scale * aspect * std::sin(angle);
    foot[j] = {x + dx, y - .38f * rise, z + dz};
    shoulder[j] = {x + dx * 1.02f,
                   y + rise * (.38f + .19f * random01(seed + j + 11)), z + dz};
    float topScale = .61f + .21f * random01(seed + j + 21);
    top[j] = {x + dx * topScale + .11f * scale,
              y + rise * (.8f + .2f * random01(seed + j + 5)),
              z + dz * topScale};
  }
  auto face = [&](V3 a, V3 b, V3 c) {
    V3 n = unit(cross(b - a, c - a));
    for (V3 p : {a, b, c}) {
      V3 worn = unit(
          {(p.x - x) / scale, (p.y - y) / rise, (p.z - z) / (scale * aspect)});
      mesh.push_back({p, unit(n * .58f + worn * .42f), p.x, p.z, 11.f});
    }
  };
  for (int j = 0; j < sides; ++j) {
    int k = (j + 1) % sides;
    face(foot[j], shoulder[j], foot[k]);
    face(foot[k], shoulder[j], shoulder[k]);
    face(shoulder[j], top[j], shoulder[k]);
    face(shoulder[k], top[j], top[k]);
    face(top[j], {x + .10f * scale, y + rise, z}, top[k]);
  }
}

inline float across(int i) {
  float t = std::abs(i) / 160.f;
  return std::copysign(.78f * float(std::abs(i)) + 504.f * std::pow(t, 2.8f),
                       float(i));
}

// Eroded talus has rounded crowns and bedding parallel to the local slope.
// The first ring lies under the sediment, hiding the open underside.
inline void addShoalStone(std::vector<Vertex> &mesh, float x, float z,
                          float size, uint32_t seed) {
  constexpr int sides = 13;
  float angle = .48f + .80f * (random01(seed) - .5f);
  V3 along{std::cos(angle), 0, std::sin(angle)}, across{-along.z, 0, along.x};
  float heightScale = size * (.28f + .36f * random01(seed + 1));
  float width = size * (.43f + .51f * random01(seed + 2));
  float y = height(x, z) - heightScale * .23f;
  float tiltX = .5f * (height(x + 1, z) - height(x - 1, z));
  float tiltZ = .5f * (height(x, z + 1) - height(x, z - 1));
  float phase = 6.28f * random01(seed + 3);
  auto point = [&](float a, float lat) {
    float form = 1.f + .10f * std::sin(3 * a + phase) +
                 .065f * std::cos(5 * a - phase + .6f * lat);
    float ring = std::max(0.f, std::cos(lat)) * form;
    V3 d = along * (size * ring * std::cos(a)) +
           across * (width * ring * std::sin(a));
    float rise =
        heightScale * (std::sin(lat) + .10f * ring * std::cos(a - phase));
    return V3{x + d.x, y + rise + .75f * (d.x * tiltX + d.z * tiltZ), z + d.z};
  };
  std::array<Vertex, sides> prev{}, row{};
  for (int band = 0; band < 5; ++band) {
    float lat = -.32f + .40f * band;
    for (int j = 0; j < sides; ++j) {
      float a = j * (6.2831853f / sides);
      V3 p = point(a, lat);
      V3 n = unit(cross(point(a, lat + .015f) - point(a, lat - .015f),
                        point(a + .012f, lat) - point(a - .012f, lat)));
      row[j] = {p, n, p.x, p.z, 11.f};
    }
    if (band)
      for (int j = 0; j < sides; ++j) {
        int k = (j + 1) % sides;
        mesh.insert(mesh.end(),
                    {prev[j], row[j], prev[k], prev[k], row[j], row[k]});
      }
    prev = row;
  }
  V3 tip = point(0, 1.5707963f);
  Vertex cap{tip, unit({-tiltX, 1, -tiltZ}), tip.x, tip.z, 11.f};
  for (int j = 0; j < sides; ++j)
    mesh.insert(mesh.end(), {row[j], cap, row[(j + 1) % sides]});
}

inline void addLand(std::vector<Vertex> &mesh) {
  // Explicitly sample the distant ridgelines as well as the foreground
  // hummocks.
  constexpr int width = 321;
  std::vector<float> rows;
  for (float z = -640.f; z < -160.f; z += 2.7f)
    rows.push_back(z);
  for (float z = -160.f; z <= 90.f; z += 1.f)
    rows.push_back(z);
  std::vector<Vertex> grid;
  grid.reserve(width * rows.size());
  for (float z : rows)
    for (int i = -160; i <= 160; ++i) {
      float x = across(i);
      grid.push_back({{x, height(x, z), z},
                      {0, 1, 0},
                      x / 2.7f,
                      z / 2.7f,
                      z < farShore(x) + 3.f ? 4.f : 3.f});
    }
  int count = static_cast<int>(rows.size());
  for (int j = 0; j < count; ++j)
    for (int i = 0; i < width; ++i) {
      const V3 &a = grid[j * width + std::max(0, i - 1)].pos;
      const V3 &b = grid[j * width + std::min(width - 1, i + 1)].pos;
      const V3 &c = grid[std::max(0, j - 1) * width + i].pos;
      const V3 &d = grid[std::min(count - 1, j + 1) * width + i].pos;
      grid[j * width + i].normal = unit(cross(d - c, b - a));
    }
  for (int j = 0; j < count - 1; ++j)
    for (int i = 0; i < width - 1; ++i) {
      int a = j * width + i;
      for (int k : {a, a + width, a + 1, a + 1, a + width, a + width + 1})
        mesh.push_back(grid[k]);
    }
  // The banks clip a quiet tidal sheet. Geometry remains continuous around
  // every point.
  auto water = [](float x, float z) -> Vertex {
    return {{x, seaLevel, z}, {0, 1, 0}, x * .10f, z * .10f, 9.f};
  };
  for (int i = 0; i < 160; ++i) {
    float x = -640.f + 8.f * i, x2 = x + 8.f;
    Vertex a = water(x, nearShore(x) + 9.f), b = water(x2, nearShore(x2) + 9.f);
    Vertex c = water(x, farShore(x) - 18.f), d = water(x2, farShore(x2) - 18.f);
    mesh.insert(mesh.end(), {a, b, c, c, b, d});
  }
}

// The meadow lies on the one-metre rows of the coast mesh. Place the sheath
// on the rendered triangle, including the steep sides of the drainage runnels.
inline float meadowGround(float x, float z) {
  static const auto columns = [] {
    std::array<float, 321> result{};
    for (int i = 0; i < 321; ++i)
      result[i] = across(i - 160);
    return result;
  }();
  auto right = std::upper_bound(columns.begin(), columns.end(), x);
  if (right == columns.begin() || right == columns.end() || z < -160.f ||
      z >= 90.f)
    return height(x, z);
  float x0 = right[-1], x1 = *right, z0 = std::floor(z);
  float u = (x - x0) / (x1 - x0), v = z - z0;
  float a = height(x0, z0 + 1), b = height(x1, z0);
  if (u + v <= 1)
    return (1 - u - v) * height(x0, z0) + u * b + v * a;
  return (1 - u) * a + (1 - v) * b + (u + v - 1) * height(x1, z0 + 1);
}

// Last season's detached blades settle in the lee of a tussock. Their ends
// touch the sediment while residual folds keep short spans off the ground.
inline void sedgeWrack(std::vector<Vertex> &mesh, float cx, float cz,
                       float size, uint32_t seed,
                       float (*ground)(float, float) = meadowGround) {
  float lay = random01(seed) * 6.283185f;
  for (int i = 0; i < 4; ++i) {
    uint32_t key = hash(seed + i * 181u);
    float a = lay + 1.20f * (random01(key + 1) - .5f);
    V3 d{std::cos(a), 0, std::sin(a)}, side{-d.z, 0, d.x};
    float run = size * (.36f + .58f * random01(key + 2)),
          bend = .29f * (random01(key + 3) - .5f);
    V3 start = V3{cx, 0, cz} + side * ((random01(key + 4) - .5f) * size * .62f);
    Vertex lastL{}, lastR{};
    for (int row = 0; row <= 4; ++row) {
      float t = row * .25f, bow = std::sin(3.14159f * t);
      V3 p = start + d * (run * t) + side * (size * bend * t * t);
      float width = size * (.012f - .0085f * t);
      V3 l = p - side * width, r = p + side * width;
      float lift = .004f + size * .04f * bow * bow;
      l.y = ground(l.x, l.z) + lift;
      r.y = ground(r.x, r.z) + lift + width * .28f * bow;
      V3 n = unit(V3{0, 1, 0} + side * (-.28f * bow));
      Vertex left{l, n, 14.f, 0.f, 5.f + .25f * t},
          right{r, n, 15.f, 0.f, 5.f + .25f * t};
      if (row)
        mesh.insert(mesh.end(), {lastL, left, right, lastL, right, lastR});
      lastL = left;
      lastR = right;
    }
  }
}

// Three-ranked sedge leaves emerge from a shared sheath. Exposed older leaves
// arch out of the tussock while the protected center remains narrow and erect.
inline void addSedge(std::vector<Vertex> &mesh, float cx, float cz, float size,
                     uint32_t seed, int blades,
                     float (*ground)(float, float) = meadowGround) {
  constexpr float tau = 6.2831853f;
  float y = ground(cx, cz) - .035f;
  float yaw = random01(seed + 9) * tau;
  bool near = std::abs(cx) < 14.f && cz > -10.f && cz < 24.f;
  for (int j = 0; j < blades; ++j) {
    uint32_t key = hash(seed + uint32_t(j) * 47u);
    float maturity = (j + .6f * random01(key)) / blades;
    float a = yaw + j * (tau / 3) + .54f * (random01(key + 7) - .5f);
    V3 radial{std::cos(a), 0, std::sin(a)}, side{-radial.z, 0, radial.x};
    float rise = size * (.70f + .46f * random01(key + 1) - .21f * maturity);
    float spread = .12f + .73f * maturity;
    V3 root{cx + .075f * size * radial.x, y, cz + .075f * size * radial.z};
    auto spine = [&](float t) {
      float arch = t * t * (1.10f - .1f * t);
      return root + radial * (rise * spread * arch) +
             V3{rise * .21f * arch, rise * t * (1.21f - maturity * .98f * arch),
                0};
    };
    float width = rise * (.017f + .013f * random01(key + 6));
    float twist = .55f * (random01(key + 8) - .5f);
    // Integer chart offsets distinguish fresh and straw blades. Local U stays
    // centered on the keel and V drives both attachment and native wind.
    float chart = maturity + .28f * random01(key + 20) > .85f ? 2.f : 0.f;
    bool keeled = near && (j == 0 || (blades == 6 && j % 2 == 0));
    std::array<Vertex, 3> previous{};
    int strips = near ? 3 : 1;
    for (int row = 0; row <= strips; ++row) {
      float t = .76f * row / strips;
      V3 p = spine(t);
      V3 across = unit(side + radial * (twist * t));
      V3 tangent = unit(spine(t + .01f) - p);
      V3 face = unit(cross(tangent, across));
      float half = width * (1.0f + .35f * std::sin(3.14159f * t) - .53f * t);
      V3 keel = p - face * (.48f * half);
      Vertex left{p - across * half, unit(face + across * .38f), chart, t, 5};
      Vertex rib{keel, face, chart + .5f, t, 5};
      Vertex right{p + across * half, unit(face - across * .38f), chart + 1.f,
                   t, 5};
      if (row) {
        if (keeled) {
          mesh.insert(mesh.end(), {previous[0], left, rib, previous[0], rib,
                                   previous[1], previous[1], rib, right,
                                   previous[1], right, previous[2]});
        } else {
          mesh.insert(mesh.end(), {previous[0], left, right, previous[0], right,
                                   previous[2]});
        }
      }
      previous = {left, rib, right};
    }
    Vertex tip{spine(1.f), unit(previous[1].normal + V3{0, .32f, 0}),
               chart + .5f, 1, 5};
    if (keeled)
      mesh.insert(mesh.end(), {previous[0], tip, previous[1], previous[1], tip,
                               previous[2]});
    else
      mesh.insert(mesh.end(), {previous[0], tip, previous[2]});
  }

  if (near && (seed & 3u) == 0u)
    sedgeWrack(mesh, cx, cz, size, seed + 418u, ground);
  if ((seed & 7u) != 0u)
    return;
  // One slender terminal spike and two sessile pistillate spikes below it.
  // Each fruiting spike tapers at both ends and nods away from the culm.
  V3 root{cx, y, cz}, radial{std::cos(yaw), 0, std::sin(yaw)},
      side{-radial.z, 0, radial.x};
  auto culm = [&](float t) {
    return root + V3{0, 1.27f * t, 0} * size + radial * (size * .29f * t * t);
  };
  int count = near ? 3 : 2;
  V3 thin = side * (size * .009f);
  Vertex left{root - thin, radial, 4.f, 0, 5},
      right{root + thin, radial, 5.f, 0, 5};
  for (int ear = count - 1; ear >= 0; --ear) {
    float t = 1.f - .135f * ear;
    V3 joint = culm(t), half = thin * (1.f - .50f * t);
    Vertex nextL{joint - half, radial, 4.f, t, 5},
        nextR{joint + half, radial, 5.f, t, 5};
    mesh.insert(mesh.end(), {left, right, nextL, right, nextR, nextL});
    left = nextL;
    right = nextR;
  }
  for (int ear = 0; ear < count; ++ear) {
    bool terminal = ear == 0;
    float t = 1.f - .135f * ear;
    V3 origin = culm(t), hand = ear == 2 ? side * -1.f : side;
    V3 axis = unit(terminal ? radial * .20f + V3{0, 1, 0}
                            : hand * .64f + V3{0, .78f, 0});
    V3 u = unit(cross(axis, radial)), v = unit(cross(axis, u));
    float length = size * (terminal ? .21f : .19f),
          radius = size * (terminal ? .018f : .032f);
    float chart = terminal ? 6.f : 8.f;
    Vertex foot{origin, axis * -1.f, chart + .5f, t, 5};
    Vertex tip{origin + axis * length, axis, chart + .5f, 1.f, 5.25f};
    if (!near) {
      Vertex l{origin + axis * (length * .49f) - u * radius, radial, chart,
               t + (1.f - t) * .49f, 5.1225f};
      Vertex r{origin + axis * (length * .49f) + u * radius, radial,
               chart + 1.f, t + (1.f - t) * .49f, 5.1225f};
      mesh.insert(mesh.end(), {foot, l, r, l, tip, r});
      continue;
    }
    // Glumes overlap in staggered ranks. Their lighter beaks project above
    // the fertile spike and break its silhouette at player distance.
    constexpr int sides = 7;
    auto surface = [&](float around, float along, float shell, float texU,
                       float faceV) {
      V3 n = u * std::cos(around) + v * std::sin(around);
      float taper = std::pow(std::max(0.f, std::sin(3.14159f * along)), .56f);
      return Vertex{origin + axis * (length * along) +
                        n * (radius * taper * shell),
                    n, texU, t + (1.f - t) * along, 5.f + .25f * faceV};
    };
    for (int k = 0; k < sides; ++k) {
      float u0 = float(k) / sides, u1 = float(k + 1) / sides;
      Vertex l = surface(tau * u0, .24f, 1.f, chart + u0, .24f);
      Vertex r = surface(tau * u1, .24f, 1.f, chart + u1, .24f);
      Vertex tl = surface(tau * u0, .73f, 1.f, chart + u0, .73f);
      Vertex tr = surface(tau * u1, .73f, 1.f, chart + u1, .73f);
      mesh.insert(mesh.end(), {foot, r, l, l, r, tr, l, tr, tl, tl, tr, tip});
    }
    uint32_t phaseKey = hash(seed + ear * 193);
    float phase = tau * random01(phaseKey);
    int scales = terminal ? 15 : 19;
    for (int k = 0; k < scales; ++k) {
      float along =
          .07f + .78f * (k + .27f * random01(phaseKey + k + 1)) / scales;
      float a = phase + 2.39996f * k;
      float span = terminal ? .52f : .71f;
      float chartBase = terminal ? 10.f : 12.f;
      Vertex heel = surface(a, along, 1.f, chartBase + .5f, 0.f);
      Vertex l = surface(a - span, along + .068f, 1.05f, chartBase, .36f);
      Vertex r = surface(a + span, along + .068f, 1.05f, chartBase + 1.f, .36f);
      Vertex rib = surface(a, along + .10f, 1.26f, chartBase + .5f, .58f);
      Vertex beak =
          surface(a + .085f, along + .148f, 1.40f, chartBase + .5f, 1.f);
      mesh.insert(mesh.end(),
                  {heel, l, rib, heel, rib, r, l, beak, rib, rib, beak, r});
    }
  }
}

inline void addMeadow(std::vector<Vertex> &mesh) {
  // Broad tussocks in the swales, short salt-burnt plants along the shore.
  for (uint32_t i = 0; i < 31000; ++i) {
    uint32_t k = hash(i + 881u);
    float cx = (random01(k) - .54f) * 116.f,
          cz = (random01(k + 1) - .70f) * 119.f;
    if (cz < nearShore(cx) + 6.f || cx * cx / 8.f + cz * cz / 3.f < 1.f)
      continue;
    float patches = noise(cx * .077f + 2.f, cz * .062f);
    float heath = noise(cx * .37f + 4.4f, cz * .21f);
    float margin = smooth((swaleDistance(cx, cz) - .60f) / 2.6f);
    float tuftDensity =
        .13f + .82f * smooth((patches + .21f * heath - .32f) / .73f);
    if (random01(k + 2) > tuftDensity * (.12f + .88f * margin))
      continue;
    float height = (.15f + .59f * patches + .30f * random01(k + 3)) *
                   (.25f + .75f * margin);
    addSedge(mesh, cx, cz, height, k, 5);
  }
  // At close range, seeded tillers sit together on individual raised tussocks.
  for (uint32_t i = 0; i < 3300; ++i) {
    uint32_t k = hash(i + 448123u);
    float x = -1.f + (random01(k) - .5f) * 63.f,
          z = (random01(k + 1) - .53f) * 72.f;
    if (x * x / 12.f + z * z / 6.f < 1.f)
      continue;
    if (random01(k + 4) >
        .08f + .92f * smooth((swaleDistance(x, z) - .5f) / 2.f))
      continue;
    float size = .35f + .49f * noise(x * .094f, z * .078f);
    for (uint32_t j = 0; j < 3; ++j) {
      uint32_t q = hash(k + j * 47u);
      addSedge(mesh, x + .34f * (random01(q) - .5f),
               z + .34f * (random01(q + 1) - .5f), size, q, 6);
    }
  }
}

inline std::vector<Vertex> build() {
  std::vector<Vertex> mesh;
  mesh.reserve(2200000);
  addLand(mesh);
  // Only a few erratics interrupt the meadow. Wave-cut shelves cluster on the
  // coast.
  for (uint32_t i = 0; i < 600; ++i) {
    uint32_t k = hash(i + 37);
    float x = (random01(k) - .5f) * 260.f,
          z = nearShore(x) + 2.f + (random01(k + 1) - .40f) * 14.f;
    float scale = .18f + 2.6f * std::pow(random01(k + 2), 3.f);
    addBoulder(mesh, x, z, scale, k);
  }
  // Rock ribs shed talus down the shelf into the inlet.
  for (uint32_t i = 0; i < 1850; ++i) {
    uint32_t k = hash(52357u + i);
    float x = -27.f + 84.f * (random01(k) - .5f);
    float z = nearShore(x) - 3.f - 38.f * random01(k + 1);
    float seam = noise(x * .19f + z * .10f, z * .085f);
    if (seam < .27f)
      continue;
    float scale = .11f + (1.3f + 1.8f * seam) * std::pow(random01(k + 2), 3.3f);
    addShoalStone(mesh, x, z, scale, k);
  }
  for (uint32_t i = 0; i < 113; ++i) {
    uint32_t k = hash(i + 2472);
    float x = (random01(k) - .56f) * 155.f,
          z = (random01(k + 1) - .48f) * 109.f;
    if (z < nearShore(x) || x * x / 36.f + z * z / 14.f < 1.f)
      continue;
    addBoulder(mesh, x, z, .11f + 1.12f * std::pow(random01(k + 2), 3.f), k);
  }
  addMeadow(mesh);
  return mesh;
}
} // namespace outcrop_terrain

inline std::vector<Vertex> makeLandscape() { return outcrop_terrain::build(); }
