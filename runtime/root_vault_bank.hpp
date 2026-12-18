#pragma once

#include "creek_grass.hpp"

namespace root_vault_bank {
using root_vault::Buffer;
using root_vault::hash;
using root_vault::height;
using root_vault::quad;
using root_vault::random01;
using root_vault::tau;

inline V3 soil(float x, float z) { return {x, height(x, z) - .018f, z}; }
inline V3 nectarAnchor() { return {5.45f, -.51f, 9.f}; }

template <size_t N>
inline void stalk(Buffer &out, const std::array<V3, N> &path,
                  const std::array<float, N> &radii) {
  size_t start = out.size();
  outcrop_forest::limb(out, path, radii, 0, 6);
  const float circumference = radii.front() * tau * .64f;
  for (size_t i = start; i < out.size(); i++) {
    out[i].kind = 21;
    out[i].u /= circumference;
  }
}

// Each waxy shield grows from an off-centre petiole. Ribs cross its umbrella
// from the dimple to individual scallops and droop under the membrane's weight.
inline void shield(Buffer &out, V3 top, float size, float heading, float pitch,
                   uint32_t seed, bool detailed, float roll = 0.f) {
  V3 forward{std::cos(heading), 0, std::sin(heading)},
      side{-forward.z, 0, forward.x};
  int ribs = 9 + int(4 * random01(seed));
  int around = ribs * (roll != 0.f ? 20 : detailed ? 10 : 4);
  int rings = roll != 0.f ? 18 : detailed ? 6 : 4;
  float phase = random01(seed + 1) * tau,
        skew = .27f * (random01(seed + 2) - .5f);
  // A few margins split back toward the petiole as older blades unfold.
  float age = random01(seed + 19);
  float fresh = age < .21f && size < 1.35f ? 1.f : 0.f;
  float worn = age > .62f ? 1.f : 0.f;
  float splitAngle = tau * random01(seed + 4),
        splitDepth = .08f + .14f * random01(seed + 5);
  auto surface = [&](float t, float a) {
    float c = std::cos(a), s = std::sin(a);
    float vein = a * ribs + .28f * std::sin(2 * a + phase);
    float rib = .5f + .5f * std::cos(vein);
    float span = (.68f + .34f * c) * (1.f + .045f * std::sin(3 * a + phase) +
                                      .035f * std::cos(5 * a - phase));
    float torn = std::max(
        0.f, 1.f - std::abs(std::remainder(a - splitAngle, tau)) / .32f);
    float lobe = .15f * std::pow(1.f - rib, 3.f);
    float tooth = (.018f + .016f * worn) * (.5f + .5f * std::cos(vein * 4 + std::sin(3*a + phase)));
    float hem = 1.f - (lobe + tooth) * t * t -
                splitDepth * torn * torn * (.55f + .45f * t);
    float u = t * span * hem * c, v = t * span * hem * s;
    float y = .19f * std::sin(t * 2.7f) - .22f * t * t * t + pitch * u + roll * v +
              .105f * (rib - .45f) * t +
              .045f * t * s * std::sin(2 * a + phase);
    y += fresh * (.32f * std::abs(v) + .16f * t*t);
    y -= worn * (.10f + .11f * std::sin(3*a + phase)) * t*t*t;
    if (roll != 0.f) {
      y += .045f * t * std::cos(2.f * vein + 1.25f * t) +
           .05f * t * t * std::sin(5.f * a + t * 2.7f + phase);
    }
    return top + forward * (size * (u + skew * v)) + side * (size * (.93f - .33f * fresh) * v) +
           V3{0, size * y, 0};
  };
  std::vector<Vertex> old(around + 1), row(around + 1);
  for (int j = 0; j <= rings; j++) {
    float t = float(j) / rings;
    for (int k = 0; k <= around; k++) {
      float a = tau * k / around;
      V3 across = surface(std::max(.012f, t), a + .012f) -
                  surface(std::max(.012f, t), a - .012f);
      V3 radial = surface(std::min(1.f, t + .012f), a) -
                  surface(std::max(0.f, t - .012f), a);
      row[k] = {surface(t, a), unit(cross(across, radial)),
                (a * ribs + .28f * std::sin(2 * a + phase)) / tau + 1.f +
                32.f * fresh + 64.f * worn, t, 20};
    }
    if (j == 1) {
      for (int k = 0; k < around; k++)
        out.insert(out.end(), {old[k], row[k + 1], row[k]});
    } else if (j > 1) {
      for (int k = 0; k < around; k++)
        quad(out, old[k], old[k + 1], row[k + 1], row[k]);
    }
    row.swap(old);
  }
}

inline void shieldColony(Buffer &out, V3 base, float size, int leaves,
                         uint32_t seed, bool detailed) {
  float phase = tau * random01(seed);
  for (int i = 0; i < leaves; i++) {
    uint32_t k = hash(seed + 37 * i);
    float angle = phase + 2.39996f * i + .52f * (random01(k) - .5f);
    V3 d{std::cos(angle), 0, std::sin(angle)};
    float h = size * (.73f + .66f * random01(k + 1)),
          reach = size * (.29f + .46f * random01(k + 2));
    V3 tip = base + d * reach + V3{0, h, 0};
    stalk(
        out,
        std::array<V3, 4>{base, base + d * (.14f * reach) + V3{0, h * .33f, 0},
                          base + d * (reach * .66f) + V3{0, h * .79f, 0}, tip},
        std::array<float, 4>{size * .021f, size * .018f, size * .013f,
                             size * .009f});
    shield(out, tip, size * (.43f + .27f * random01(k + 3)), angle,
           -.26f - .65f * random01(k + 4), k, detailed);
  }
}

// The tube meets at its base; independent lobes bend back at the mouth.
// A second whorl sits inside the open bell. Young buds keep their sutures shut.
inline void nectarBell(Buffer &out, V3 lip, float size, float phase, float opening) {
  auto whorl = [&](bool inner) {
    const int count = inner ? 5 : 6;
    int rows = inner ? 6 : 10;
    float twist = inner ? -.21f : .27f;
    for (int lobe = 0; lobe < count; ++lobe) {
      float center = tau * lobe / count - phase / 6.f + (inner ? .48f : 0.f);
      float variation = .91f + .12f * std::sin(phase + 1.7f*lobe);
      auto surface = [&](float u, float t) {
        float loose = std::clamp((t - .52f) / .48f, 0.f, 1.f);
        float taper = inner ? .30f : .76f;
        float width = 1.f - taper * loose * loose * opening;
        float a = center + (tau * .5f / count) * u * width + twist * t;
        float radius = .064f + .237f * std::sin(2.83f * t) +
                       (.038f + .23f * opening) * t*t;
        radius *= 1.f - .15f * u*u;
        if (inner) radius *= .63f + .09f*std::sin(t*3.14159f);
        if (opening < .4f) radius *= 1.f - .94f * t*t*t;
        float sag = (inner ? .15f : .34f) * loose*loose * (1.f - .77f*u*u) * variation;
        float lift = inner ? .27f*(1.f - t) : 0.f;
        return lip + V3{size * (.21f * (1.f - t*t) + radius*std::cos(a)),
                        size * (1.f - t - sag - lift), size * radius*std::sin(a)};
      };
      std::array<Vertex, 7> prev{}, row{};
      for (int j = 0; j <= rows; ++j) {
        float t = float(j) / rows;
        for (int i = 0; i < 7; ++i) {
          float u = i / 3.f - 1.f;
          V3 da = surface(u + .009f,t) - surface(u - .009f,t);
          V3 dt = surface(u,t + .003f) - surface(u,t - .003f);
          float band = inner ? 8.f : (opening < .4f ? 16.f : 0.f);
          row[i] = {surface(u,t), unit(cross(da,dt)), band + .5f + u*.495f, t, 22};
        }
        if (j)
          for (int i = 0; i < 6; ++i)
            quad(out,prev[i],prev[i + 1],row[i + 1],row[i]);
        prev = row;
      }
    }
  };
  whorl(false);
  if (opening < .4f) return;
  whorl(true);
  for (int i = 0; i < 4; ++i) {
    float a = phase + tau * i / 4.f;
    V3 d{std::cos(a), 0, std::sin(a)};
    V3 tip = lip + d * (.17f * size) + V3{0, (-.34f - .056f * i) * size, 0};
    std::array<V3, 4> path = {lip + d * (.065f * size) + V3{0, .29f * size, 0},
                              lip + d * (.15f * size),
                              tip + V3{0, .085f * size, 0}, tip};
    size_t first = out.size();
    stalk(out, path, std::array<float, 4>{.011f*size,.012f*size,.034f*size,.016f*size});
    for (size_t k = first; k < out.size(); ++k) {
      out[k].kind = 22;
      out[k].u = 24.f + std::clamp((lip.y - out[k].pos.y)/size + .27f,0.f,1.f);
      out[k].v = .88f;
    }
  }
}

inline void hangingBells(Buffer &out) {
  V3 lip = nectarAnchor(), p = soil(lip.x + 2.f, lip.z - .47f);
  V3 end = lip + V3{.107f, .51f, 0};
  auto stem = [&](float t) {
    float s = 1.f - t;
    return p * (s*s*s) + (p + V3{-.09f, 1.49f, -.21f}) * (3.f*s*s*t)
         + (end + V3{.36f, 1.04f, -.12f}) * (3.f*s*t*t) + end * (t*t*t);
  };
  std::array<V3, 16> path;
  std::array<float, 16> radii;
  for (int i = 0; i < 16; ++i) {
    float t = i / 15.f;
    path[i] = stem(t);
    radii[i] = .007f + .032f * (1.f-t);
  }
  stalk(out, path, radii);
  nectarBell(out, lip, .51f, .8f, 1.f);
  V3 fork = stem(.63f), other = lip + V3{.56f, .29f, -.15f};
  V3 end2 = other + V3{.076f, .36f, 0};
  stalk(out,
        std::array<V3, 4>{fork, fork + V3{-.11f, .02f, .03f},
                          end2 + V3{.035f, .16f, 0}, end2},
        std::array<float, 4>{.012f, .010f, .008f, .006f});
  nectarBell(out, other, .36f, 2.8f, .66f);
  V3 bud = end2 + V3{.20f, -.06f, -.09f};
  V3 budTop = bud + V3{.039f, .185f, 0};
  stalk(out, std::array<V3, 3>{fork, budTop + V3{.07f,.10f,0}, budTop},
        std::array<float, 3>{.010f,.007f,.0037f});
  nectarBell(out, bud, .185f, 1.33f, .08f);
  shield(out, stem(.39f), .55f, 2.3f, -.65f, 761, true);
}

inline void mossPad(Buffer &out, V3 p, float width, float depth,
                    uint32_t seed) {
  constexpr int sides = 19, rings = 4;
  std::array<Vertex, sides + 1> last{}, ring{};
  float phase = random01(seed) * tau;
  for (int j = 0; j <= rings; j++) {
    float t = float(j) / rings;
    for (int k = 0; k <= sides; k++) {
      float a = tau * k / sides;
      float outline = .90f + .13f * std::sin(3 * a + phase) +
                      .09f * std::sin(7 * a - phase) +
                      .072f * std::sin(5 * a + phase * .37f);
      float x = p.x + width * t * outline * std::cos(a),
            z = p.z + depth * t * outline * std::sin(a);
      float h =
          height(x, z) + .045f + .087f * (1.f - t * t) - .11f * t * t * t * t;
      V3 n = unit({height(x - .055f, z) - height(x + .055f, z), .11f,
                   height(x, z - .055f) - height(x, z + .055f)});
      ring[k] = {{x, h, z},
                 n,
                 -1.f - t,
                 .55f + .4f * random01(seed + (k % sides) * 7 + j),
                 19};
    }
    if (j == 1) {
      for (int k = 0; k < sides; ++k)
        out.insert(out.end(), {last[k], ring[k + 1], ring[k]});
    } else if (j > 1) {
      for (int k = 0; k < sides; ++k)
        quad(out, last[k], last[k + 1], ring[k + 1], ring[k]);
    }
    ring.swap(last);
  }
  // Small cushions carry star-shaped shoots. Occasional reddish setae lift a
  // capsule above the mat where the creek cameras can resolve its silhouette.
  if (p.z < -12.f) return;
  for (int patch = 0; patch < 3; ++patch) {
    uint32_t group = hash(seed + patch * 53);
    float a = tau * random01(group), r = .14f + .47f * random01(group + 1);
    V3 at = p + V3{width * r * std::cos(a), 0, depth * r * std::sin(a)};
    for (int j = 0; j < 7; ++j) {
      uint32_t shoot = hash(group + j * 73);
      float turn = tau * random01(shoot);
      float reach = .13f * std::sqrt(random01(shoot + 2));
      V3 foot = at + V3{reach*std::cos(turn), 0, reach*std::sin(turn)};
      float dx = (foot.x-p.x)/width, dz = (foot.z-p.z)/depth;
      float rr = dx*dx + dz*dz;
      foot.y = height(foot.x,foot.z) + .045f + .087f*(1.f-rr) - .11f*rr*rr;
      float h = .013f + .032f * random01(shoot + 3);
      V3 center = foot + V3{0,h*.42f,0};
      for (int leaf = 0; leaf < 5; ++leaf) {
        float theta = turn + tau * leaf / 5.f;
        V3 d{std::cos(theta),0,std::sin(theta)}, lateral{-d.z,0,d.x};
        V3 mid = center + d * (.44f*h), tip = foot + d * (.81f*h) + V3{0,h,0};
        V3 n = unit(V3{0,.51f,0} - d);
        Vertex basal{foot,n,2.1f,0,19}, left{mid-lateral*(.18f*h),n,2.4f,.45f,19},
               right{mid+lateral*(.18f*h),n,2.6f,.45f,19}, apex{tip,n,2.5f,1,19};
        quad(out,basal,left,apex,right);
      }
      if (j != 0 || random01(shoot + 4) < .38f) continue;
      V3 dir{std::cos(turn),0,std::sin(turn)};
      float stemHeight = .047f + .068f * random01(shoot + 5);
      V3 top = foot + V3{0,stemHeight,0} + dir * (.22f*stemHeight);
      std::array<V3, 5> path{foot,foot + V3{0,.69f*stemHeight,0},top,
                             top+dir*.012f+V3{0,.003f,0},top+dir*.027f};
      size_t first=out.size();
      outcrop_forest::limb(out,path,std::array<float,5>{.0016f,.0017f,.0036f,.0057f,.0015f},0,5);
      for (size_t i = first; i < out.size(); ++i) {
        out[i].kind=19;
        out[i].u=3.2f;
        out[i].v=std::clamp((out[i].pos.y-foot.y)/stemHeight,0.f,1.f);
      }
    }
  }

}

// A wiry, alternating rachis carries stalked fan-shaped pinnae. The veins in
// each fan fork towards a cleft outer margin, as in a maidenhair fern.
inline void dividedFronds(Buffer &out, V3 p, float size, uint32_t seed) {
  float phase = random01(seed) * tau;
  bool close = p.z > -14.f && std::abs(p.x - root_vault::streamCenter(p.z)) <
                                root_vault::streamWidth(p.z) + 2.6f;
  for (int j = 0; j < 4; ++j) {
    uint32_t k = hash(seed + j);
    float young = j == 3 ? .82f : .06f + .21f * random01(k + 9);
    float old = j == 0 && random01(k + 7) > .49f ? 1.f : 0.f;
    float length = size * (.64f + .49f * random01(k)) * (1.f - .46f * young);
    float angle = phase + j * 2.39996f;
    V3 forward{std::cos(angle), 0, std::sin(angle)}, side{-forward.z, 0, forward.x};
    auto axis = [&](float t) {
      return p + forward * (length * t * (1.f - .47f * young)) +
             side * (length * .085f * t * t * std::sin(phase + j)) +
             V3{0, length * ((.72f + .59f * young) * std::sin(1.89f * t) -
                             (.35f + .22f * old) * t * t), 0};
    };
    auto stemVertex = [&](float t, float hand) {
      V3 at = axis(t) + side * (length * (.0068f - .0057f * t) * hand);
      return Vertex{at, {0, 1, 0}, 12.f, t, 23.f + .25f * t};
    };
    int pairs = young > .5f ? 5 : (close ? 8 : 6);
    for (int i = 0; i < pairs; ++i) {
      float a = float(i) / pairs, b = float(i + 1) / pairs;
      quad(out, stemVertex(a, -1), stemVertex(a, 1), stemVertex(b, 1), stemVertex(b, -1));
      for (int hand : {-1, 1}) {
        float t = .12f + .79f * i / float(pairs - 1) + hand * .021f;
        uint32_t leafSeed = hash(k + 89 * i + 7 * hand);
        if (old > .5f && t < .55f && random01(leafSeed) < .23f) continue;
        float fan = length * (.074f + .112f * std::sin(3.14159f * t)) *
                    (.80f + .30f * random01(leafSeed + 1));
        V3 outwards = unit(side * float(hand) + forward * (.22f + .62f * t));
        V3 across = unit(forward - outwards * dot(forward, outwards));
        float spread = fan * (.80f - .31f * young);
        float cant = -.14f + .51f * (random01(leafSeed + 5) - .5f);

        auto pinna = [&](float u, float v) {
          float curl = v * v * (-.31f - .34f * old + .52f * young);
          V3 q = axis(t) + outwards * (fan * v) + across * (spread * u * v);
          q.y += fan * (.23f * std::sin(3.14159f * v) + curl +
                        u * v * cant + .16f * std::abs(u) * v * v);
          V3 along = outwards + across * (u * spread / fan) +
                     V3{0, .72f * std::cos(3.14159f * v) + 2 * curl / std::max(v,.01f) +
                           u * cant + .32f * std::abs(u) * v, 0};
          V3 lateral = across + V3{0, (cant + .16f * v * (u < 0 ? -1.f : 1.f)) * fan / spread, 0};
          V3 n = unit(cross(lateral, along));
          if (n.y < 0) n = n * -1.f;
          // Separate chart bands preserve maturity while keeping radial coordinates local.
          float band = old > .5f ? 16.f : (young > .5f ? 8.f : 0.f);
          return Vertex{q, n, band + .5f + .48f * u, v,
                        23.f + .25f * (t + .16f * v * (1.f - t))};
        };
        Vertex base = pinna(0, 0), joint = pinna(0, .34f), throat = pinna(0, .65f);
        Vertex stalkL = joint, stalkR = joint;
        stalkL.pos = stalkL.pos - across * (fan * .026f);
        stalkR.pos = stalkR.pos + across * (fan * .026f);
        out.insert(out.end(), {base, stalkR, stalkL});
        // The upper outline is a fan with three rounded lobes and two notches.
        constexpr float width[] = {-1.f,-.83f,-.48f,-.24f,.12f,.38f,.73f,1.f};
        constexpr float extent[] = {.56f,.87f,.98f,.81f,1.04f,.84f,.91f,.62f};
        Vertex previous = stalkL;
        constexpr int coarse[] = {0,2,3,4,6,7};
        for (int sample = 0; sample < (close ? 8 : 6); ++sample) {
          int l = close ? sample : coarse[sample];
          Vertex edge = pinna(width[l], extent[l] * (.95f + .05f * random01(leafSeed + l)));
          out.insert(out.end(), {throat, previous, edge});
          previous = edge;
        }
        out.insert(out.end(), {throat, previous, stalkR, throat, stalkR, stalkL});
      }
    }
  }
}

// Leaves that hang out over open water grow on long, bent petioles. Their
// nearly edge-on blades show both the dark red underside and the waxy rim.
inline void overhangingShield(Buffer &out, V3 foot, V3 reach, float size,
                              float heading, float pitch, float roll, uint32_t seed) {
  V3 top = foot + reach;
  stalk(out, std::array<V3, 5>{foot,
            foot + V3{reach.x * .12f, reach.y * .41f, reach.z * .20f},
            foot + V3{reach.x * .42f, reach.y * .87f, reach.z * .54f},
            top + V3{-.21f * reach.x, .09f * size, -.22f * reach.z}, top},
        std::array<float, 5>{size * .029f, size * .024f, size * .018f,
                             size * .014f, size * .010f});
  shield(out, top, size, heading, pitch, seed, true, roll);
}

// The long pinnae over the pool curl in two directions. Each blade grows from
// the central rib and folds along its own midrib before its tip hangs free.
inline void poolFrond(Buffer &out, V3 foot, float heading, float length,
                      float rise, float sag, uint32_t seed) {
  V3 axis{std::cos(heading), 0, std::sin(heading)}, side{-axis.z, 0, axis.x};
  auto midrib = [&](float t) {
    return foot + axis * (length * t) + side * (.11f * length * t * t) +
           V3{0, rise * std::sin(1.9f * t) - sag * t * t, 0};
  };
  std::array<V3, 12> spine;
  std::array<float, 12> radii;
  for (int i = 0; i < 12; ++i) {
    float t = i / 11.f;
    spine[i] = midrib(t);
    radii[i] = length * (.009f - .008f * t);
  }
  size_t stemStart = out.size();
  stalk(out, spine, radii);
  float stemLength = 0;
  for (size_t i = 1; i < spine.size(); ++i) {
    V3 segment = spine[i] - spine[i-1];
    stemLength += std::sqrt(dot(segment,segment));
  }
  for (size_t i = stemStart; i < out.size(); ++i) {
    float along = out[i].v / (.48f * stemLength);
    out[i].u = 12.f;
    out[i].kind = 23.f + .25f*along;
  }
  for (int i = 0; i < 13; ++i) {
    for (int hand : {-1, 1}) {
      uint32_t k = hash(seed + 41 * i + hand);
      float t = .12f + .066f * i + .018f * hand;
      float span = length * (.13f + .22f * std::sin(3.14159f * t)) *
                   (1.05f - t * .56f) * (.9f + .2f * random01(k));
      float twist = (.16f + .33f * random01(k + 1)) * hand;
      bool aged = t < .55f && random01(k + 2) > .53f;
      bool fertile = t < .77f && random01(seed + 3) > .33f;
      float tearAt = .35f + .41f * random01(k + 4);
      if (aged && random01(k + 5) > .89f) continue;
      auto blade = [&](float v, float u) {
        float spanwise = std::sin(3.14159f * v);
        float tooth = .078f * std::cos(35.f*v + .9f*hand + 1.8f*u);
        float tear = aged && u > 0 ? .51f * std::max(0.f,1.f - std::abs(v-tearAt)/.14f) : 0.f;
        float breadth = span * (.010f + .19f * spanwise) * u *
                        (1.f + (tooth-tear)*std::abs(u));
        float curl = aged ? -.27f*v*v*v + .16f*u*v*v : 0.f;
        return midrib(t) + side * (hand * span * v) +
               axis * (span * v * (.16f + .55f * v) + breadth) +
               V3{0, span * (.25f * spanwise - .40f * v * v + curl) +
                     breadth * twist - .32f * std::abs(breadth), 0};
      };
      std::array<Vertex, 5> prev{}, row{};
      for (int j = 0; j <= 15; ++j) {
        float v = j / 15.f;
        for (int b = 0; b < 5; ++b) {
          float u = (b - 2) * .5f;
          V3 n = unit(cross(blade(v, u + .01f) - blade(v, u - .01f),
                            blade(v + .003f, u) - blade(v - .003f, u)));
          if (n.y < 0.f) n = n * -1.f;
          float band = fertile ? 32.f : 0.f;
          if (aged) band += 64.f;
          row[b] = {blade(v, u), n, band + 4.f + u, v,
                    23.f + .25f * (t + .19f * v * (1.f - t))};
        }
        if (j)
          for (int b = 0; b < 4; ++b)
            quad(out, prev[b], prev[b + 1], row[b + 1], row[b]);
        prev = row;
      }
    }
  }
}

inline void append(Buffer &out, uint32_t stoneSeed = 0) {
  // Low drifts expose the creek between groups. Boulders in the current sit
  // low enough for their upstream shoulders to break the water intermittently.
  for (int bank : {-1, 1}) {
    for (int i = 0; i < 118; i++) {
      uint32_t k = hash(1081 + 241 * i + bank);
      float z = 11.f - 62.f * random01(k);
      float edge = -.20f + 4.9f * random01(k + 1);
      float x = root_vault::streamCenter(z) +
                bank * (root_vault::streamWidth(z) + edge);
      V3 p = soil(x, z);
      if (i % 3 == 0 || edge < .50f) {
        float r = .15f + .61f * random01(k + 2) * random01(k + 3);
        creek_stone::append(out, p,
                {r, r * (.45f + .30f * random01(k + 5)),
                 r * (.70f + .49f * random01(k + 6))},
                tau * random01(k + 9), k ^ stoneSeed);
      }
      if (edge > .06f && i % 3 != 0) {
        mossPad(out, p, .48f + 1.16f * random01(k + 2),
                .55f + 1.19f * random01(k + 3), k);
        if (z > -31.f)
          dividedFronds(out, p + V3{0, .045f, 0}, .31f + .55f * random01(k + 7),
                        k);
      }
    }
  }
  for (int i = 0; i < 19; i++) {
    uint32_t k = hash(1503 + i);
    float z = 9.8f - 35.f * random01(k);
    int side = (i % 2 ? 1 : -1);
    float x =
        root_vault::streamCenter(z) +
        side * (root_vault::streamWidth(z) - .35f - 1.0f * random01(k + 2));
    V3 p = soil(x, z);
    float r = .28f + .48f * random01(k + 3);
    creek_stone::append(out, p, {r, r * .55f, r * .73f}, tau * random01(k + 9), k ^ stoneSeed);
  }

  // Fern rhizomes spread into overlapping colonies along damp terraces.
  for (int patch = 0; patch < 25; patch++) {
    uint32_t k = hash(887 + patch * 43);
    float z = 8.0f - 26.f * random01(k);
    int bank = (patch % 5 == 0 ? -1 : 1);
    float x =
        root_vault::streamCenter(z) +
        bank * (root_vault::streamWidth(z) + .55f + 2.65f * random01(k + 1));
    for (int i = 0; i < 3; i++) {
      uint32_t q = hash(k + i * 71);
      float dx = 1.21f * (random01(q) - .5f),
            dz = 1.89f * (random01(q + 1) - .5f);
      V3 foot = soil(x + dx, z + dz);
      foot.y += .085f;
      dividedFronds(out, foot, .48f + .62f * random01(q + 3), q);
    }
  }
  // Colonial ground ferns occupy sheltered pockets above the flood line.
  // Exposed gravel bars and the paths between root flares remain visible.
  for (int i = 0; i < 180; ++i) {
    uint32_t k = hash(9128u + 277u * i);
    float z = 11.f - 28.f * random01(k);
    float bank = i % 3 ? -1.f : 1.f;
    float shelf = .38f + 3.18f * random01(k + 1);
    float x = root_vault::streamCenter(z) + bank * (root_vault::streamWidth(z) + shelf);
    float colony = root_vault::noise(x * .74f, z * .41f);
    if (colony < .41f) continue;
    float size = .34f + .83f * colony * random01(k + 2);
    dividedFronds(out, soil(x,z), size, k);
  }
  // Foreground leaves enter from the outer edges and keep the nectar visitor's
  // approach clear. The taller specimens climb the outside of the hero root.
  struct Group {
    float x, z, size;
    int leaves;
  };
  constexpr Group groups[] = {
      {-4.89f, 8.98f, .77f, 3},   {-4.70f, 6.40f, .74f, 3},
      {-4.42f, 3.46f, 1.04f, 4},  {-4.75f, -.48f, 1.41f, 3},
      {-4.18f, -3.50f, 1.49f, 4}, {-4.33f, -5.38f, 1.29f, 5},
      {5.83f, 9.58f, .74f, 3},    {6.35f, 8.86f, .54f, 3},
      {6.96f, 4.15f, .85f, 4},    {7.36f, .28f, 1.01f, 4},
      {6.08f, -2.69f, 1.17f, 4},  {4.87f, -4.11f, .83f, 4}};
  for (int i = 0; i < int(std::size(groups)); i++) {
    auto a = groups[i];
    shieldColony(out, soil(a.x, a.z), a.size, a.leaves, hash(23437 + i), true);
  }
  V3 left = soil(-4.73f, 12.1f);
  overhangingShield(out, left, {1.75f, 1.71f, -.04f}, 1.76f, -.16f, -.15f, .64f, 18931);
  overhangingShield(out, left, {3.92f, .98f, .40f}, 1.92f, .13f, -.18f, .46f, 18947);
  overhangingShield(out, left, {.44f, 2.13f, -.69f}, 1.09f, -.52f, -.44f, .53f, 18959);
  V3 shelf = soil(-5.7f, .52f);
  overhangingShield(out, shelf, {1.62f, 2.66f, .31f}, 1.61f, .30f, -.15f, .11f, 18971);
  overhangingShield(out, shelf, {.98f, 3.48f, -.24f}, 1.64f, .16f, -.20f, .18f, 18973);
  V3 right = soil(6.22f, 12.16f);
  for (int i = 0; i < 7; ++i) {
    uint32_t k = hash(321u + i * 73u);
    float len = 1.36f + .91f * random01(k);
    poolFrond(out, right, 1.78f + .43f * i, len,
              .82f + .19f * i, .79f + .63f * random01(k + 1), k);
  }
  shieldColony(out, root_vault::heroRootTop(1, .64f), .82f, 3, 32014, true);
  shieldColony(out, root_vault::heroRootTop(0, .67f), .62f, 3, 42139, true);
  for (int i = 0; i < 38; i++) {
    uint32_t k = hash(4537 + i * 37);
    float z = 1.f - 39.f * random01(k);
    float x = root_vault::streamCenter(z) +
              (i % 2 ? 1.f : -1.f) *
                  (root_vault::streamWidth(z) + 1.0f + 2.8f * random01(k + 1));
    if (z > -7.f && x > 0.f)
      continue;
    shieldColony(out, soil(x, z), .46f + .85f * random01(k + 2),
                 2 + int(2.3f * random01(k + 3)), k, false);
  }
  for (int i = 0; i < 15; i++) {
    uint32_t k = hash(134 + i);
    V3 p = root_vault::bridgeTop(.08f + .84f * random01(k));
    dividedFronds(out, p, .22f + .43f * random01(k + 1), k);
  }
  for (int i = 0; i < 20; i++) {
    uint32_t k = hash(i + 913);
    V3 p = root_vault::heroRootTop(i % 9, .18f + .65f * random01(k));
    dividedFronds(out, p, .25f + .48f * random01(k + 1), k);
  }
  hangingBells(out);
  creek_grass::append(out);
}
} // namespace root_vault_bank
