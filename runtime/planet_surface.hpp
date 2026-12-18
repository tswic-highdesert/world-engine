#pragma once
#include "asset_paths.hpp"
#include "planet_drawn_ground.hpp"
#include "planet_fauna_macro.hpp"
#include "planet_sculpt_footprint.hpp"
#include "planet_tide_high_grid.hpp"
#include "planet_tide_gate_view.hpp"
#include "planet_tile_cache.hpp"
#include <unordered_set>

namespace planet {
class Surface {
  static constexpr int cells = 48, tileSlots = 1280, tilesPerFrame = 32;
  // Wrapped coordinates keep the water wave phases precise between tiles.
  static constexpr double detailPeriod = 1024.;
  Geography geography;
  ClimateFloraGrid seasons{geography};
  MacroFaunaSim fauna;
  GLuint faunaDensityTex = 0, faunaFlowTex = 0, scavengingBuffer = 0;
  uint64_t uploadedFauna = 0;
  std::vector<MacroFaunaSim::Texel> densityPixels, flowPixels, scavengingPixels,
      marinePixels;
  GLuint climateGridTex = 0, floraGridTex = 0;
  uint64_t uploadedSeason = 0, uploadedWear = 0;
  Program depthPrepass{globeDepthVertex.c_str(), globeDepthFragment.c_str()},
      depthPrepassFast{globeDepthVertex.c_str(),
                       "#version 460 core\nvoid main(){}\n"},
      casters{globeCasterVertex.c_str(), cutCasterFragment.c_str()},
      castersFast{globeCasterVertexFast.c_str(), casterFragment};
  std::unordered_map<uint32_t, std::unique_ptr<Program>> globePrograms;
  int activeSculptCount = 0, activeThermalCount = 0, activeShoreTrackCount = 0;
  std::array<float, 4> activeSculptBounds{0.f, 0.f, 0.f, 0.f};
  V3 cachedRippleVector{};
  V3 cachedErgDivide{}, cachedErgAlong[2]{}, cachedErgAcross[2]{};
  size_t instanceCapacity = 0;
  TideGate gate{geography.noise};
  Axis grovePool; // Rain hollow beside the nurse log in the monsoon grove.
  TideGateView gateView{gate};
  GLuint vao = 0, gridBuffer = 0, indexBuffer = 0, instanceBuffer = 0,
         textures[6]{}, groundScans = 0, litterRelief = 0;
  GLsizei indexCount = 0;
  std::unique_ptr<TileCache> cache;
  struct Instance {
    float tile[4], centre[4], cube[4], window[4], anchor[4];
  };
  struct Leaf {
    uint64_t key;
    int face, level;
    double u, v, span;
    float texel, range, parentShare;
    unsigned draws; // bit 0 terrain, 1-3 shadow cascades, 4-6 weather levels, 7
                    // canopy
  };
  std::vector<Leaf> leaves;
  Program canopySkin{shellVertex.c_str(), shellFragment.c_str()},
      canopySkinFast{shellVertex.c_str(), shellFragmentFast.c_str()};
  std::unique_ptr<Program> canopyLight =
      buildProgram("canopy-skin-light.comp", shellLightSource);
  GLuint canopyLightMap = 0, canopyIndices = 0, canopyBlocks = 0,
         canopyCommands = 0, canopyCount = 0, canopyInstances = 0;
  int canopyLightRows = 0;
  struct VisibleEntry {
    Instance inst;
    uint64_t key;
    int face;
    double u, v, span;
    float range;
  };
  std::vector<VisibleEntry> visibleEntries;
  // Meshes of the few leaves something was last stood on, rebuilt from their
  // baked heights. A copy is good for as long as the same bake fills its layer.
  struct DrawnLeaf {
    uint64_t key = 0, bake = 0, seen = 0;
    int layer = -1;
    drawn_ground::Window window;
    drawn_ground::Patch patch;
  };
  std::vector<DrawnLeaf> drawnLeaves;
  size_t drawnRecent = 0;
  static constexpr size_t drawnLeafLimit = 16;
  // Leaves this near the eye, in metres of the cube face, have their heights
  // copied to the CPU: the 4.75 m anything stands within, and the ground the
  // eye covers while the copy is made.
  static constexpr double drawnFetchReachM = 24.;
  std::vector<Instance> visible, seabedVisible, canopyTiles;
  // Remember the actual ancestor shown while a streamed leaf waits for a slot.
  struct BorrowedCanopy {
    uint64_t source, start;
  };
  std::unordered_map<uint64_t, BorrowedCanopy> borrowedCanopy;
  std::array<std::vector<Instance>, Shadows::cascades> shade, weatherShade;
  // The leaf each caster tile was built from, and whether an edit can reach
  // that leaf (-1 until a caster pass asks).
  std::array<std::vector<uint32_t>, Shadows::cascades> shadeLeaf, weatherShadeLeaf;
  std::vector<int8_t> leafSculpted;
  std::vector<Instance> cutTiles, plainTiles;
  SculptFootprints sculptFootprints;
  std::unique_ptr<Program> tideHighFill =
      buildProgram("tide-high-grid.comp", tides::tideHighGridComputeSource);
  tides::TideHighGrid tideHighGrid{tideHighFill->id};
  std::unordered_map<uint64_t, float> heights;
  std::array<float, 48> waveVectors{}, waveForms{};
  uint64_t frameCount = 0;
  struct View {
    Axis eyeD;
    V3 eye, forward, right, up;
    float tanX, tanY, secX, secY, horizon;
    const Shadows *shadows;
    // A cascade takes a node whole once its map could not resolve the children.
    std::array<float, Shadows::cascades> coarsest;
  };
  static float length(V3 p) { return std::sqrt(dot(p, p)); }
  static void filters(GLenum target, GLint wrap) {
    for (auto key : {GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER})
      glTexParameteri(target, key, GL_LINEAR);
    for (auto key : {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T})
      glTexParameteri(target, key, wrap);
  }
  void grid() {
    // Reuse one stitched, skirted grid across all six quadtrees. Adjacent tiles
    // on different faces share their border directions exactly.
    constexpr unsigned row = cells + 1;
    std::vector<V3> verts;
    std::vector<unsigned> idx;
    auto quad = [&](unsigned a, unsigned b, unsigned c, unsigned d) {
      idx.insert(idx.end(), {a, b, c, b, d, c});
    };
    // Alternate the diagonal from quad to quad. A scarp crossing the grid
    // then meets as many edges that run with it as against it.
    for (unsigned j = 0; j <= cells; ++j)
      for (unsigned i = 0; i <= cells; ++i) {
        verts.push_back({float(i) / cells, float(j) / cells, 0});
        unsigned a = j * row + i;
        if (i < cells && j < cells) {
          if ((i + j) & 1)
            quad(a, a + 1, a + row, a + row + 1);
          else
            idx.insert(idx.end(),
                       {a, a + 1, a + row + 1, a, a + row + 1, a + row});
        }
      }
    for (int edge = 0; edge < 4; ++edge) {
      unsigned last = 0;
      for (unsigned i = 0; i <= cells; ++i) {
        unsigned src = edge == 0   ? i
                       : edge == 1 ? cells * row + i
                       : edge == 2 ? i * row
                                   : i * row + cells;
        auto pos = verts[src];
        pos.z = 1;
        unsigned dst = unsigned(verts.size());
        verts.push_back(pos);
        if (i)
          quad(last, src, dst - 1, dst);
        last = src;
      }
    }
    // The canopy skin rides 10 to 40 m above the ground on a mesh of half the
    // density, with skirts on its even border vertices. Group its triangles
    // into 12-cell squares. The light dispatch emits draws only for squares
    // open to this view.
    std::vector<unsigned> skin;
    for (unsigned j = 0; j < cells; j += 2)
      for (unsigned i = 0; i < cells; i += 2) {
        unsigned a = j * row + i, b = a + 2, c = a + 2 * row, d = c + 2;
        if ((i + j) & 2)
          skin.insert(skin.end(), {a, b, c, b, d, c});
        else
          skin.insert(skin.end(), {a, b, d, a, d, c});
      }
    for (unsigned edge = 0; edge < 4; ++edge)
      for (unsigned i = 2; i <= cells; i += 2) {
        auto source = [&](unsigned k) {
          return edge == 0   ? k
                 : edge == 1 ? cells * row + k
                 : edge == 2 ? k * row
                             : k * row + cells;
        };
        unsigned a = source(i - 2), b = source(i),
                 c = row * row + edge * row + i - 2, d = c + 2;
        skin.insert(skin.end(), {a, b, c, b, d, c});
      }
    std::array<std::vector<unsigned>, 16> blocks;
    for (size_t i = 0; i < skin.size(); i += 3) {
      V3 middle =
          (verts[skin[i]] + verts[skin[i + 1]] + verts[skin[i + 2]]) * (1.f / 3);
      int x = std::min(3, int(4 * middle.x)),
          y = std::min(3, int(4 * middle.y));
      blocks[y * 4 + x].insert(blocks[y * 4 + x].end(), skin.begin() + i,
                               skin.begin() + i + 3);
    }
    std::array<std::array<unsigned, 2>, 16> spans;
    std::vector<unsigned> ordered;
    for (size_t i = 0; i < blocks.size(); ++i) {
      spans[i] = {unsigned(ordered.size()), unsigned(blocks[i].size())};
      ordered.insert(ordered.end(), blocks[i].begin(), blocks[i].end());
    }
    glCreateBuffers(1, &canopyIndices);
    glNamedBufferStorage(canopyIndices, ordered.size() * sizeof(unsigned),
                         ordered.data(), 0);
    glCreateBuffers(1, &canopyBlocks);
    glNamedBufferStorage(canopyBlocks, sizeof(spans), spans.data(), 0);
    glCreateBuffers(1, &canopyCount);
    glNamedBufferStorage(canopyCount, sizeof(unsigned), nullptr,
                         GL_DYNAMIC_STORAGE_BIT);
    glCreateBuffers(1, &canopyCommands);
    glCreateBuffers(1, &canopyInstances);
    indexCount = GLsizei(idx.size());
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &gridBuffer);
    glBindBuffer(GL_ARRAY_BUFFER, gridBuffer);
    glBufferData(GL_ARRAY_BUFFER, verts.size() * sizeof(V3), verts.data(),
                 GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(V3), nullptr);
    glGenBuffers(1, &indexBuffer);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBuffer);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx.size() * sizeof(unsigned),
                 idx.data(), GL_STATIC_DRAW);
    glGenBuffers(1, &instanceBuffer);
    glBindVertexBuffer(1, instanceBuffer, 0, sizeof(Instance));
    glVertexBindingDivisor(1, 1);
    for (unsigned i = 0; i < 5; ++i) {
      glEnableVertexAttribArray(1 + i);
      glVertexAttribFormat(1 + i, 4, GL_FLOAT, GL_FALSE, i * 4 * sizeof(float));
      glVertexAttribBinding(1 + i, 1);
    }
  }
  // Four channels of noise that repeat across one texture: two smooth
  // fields, a mottled one and a fine speckle. Shaders use it for everything
  // smaller than a tile sample.
  static GLuint grainTexture() {
    constexpr int side = 256;
    auto lattice = [](int x, int y, int period, uint32_t seed) {
      uint32_t h =
          geology::hash(uint32_t((x % period + period) % period) * 73856093u ^
                        uint32_t((y % period + period) % period) * 19349663u ^
                        seed * 83492791u);
      float a = float(h & 0xffff) * (6.2831853f / 65536.f);
      return std::array<float, 2>{std::cos(a), std::sin(a)};
    };
    auto gradient = [&](float x, float y, int period, uint32_t seed) {
      float fx = std::floor(x), fy = std::floor(y), tx = x - fx, ty = y - fy;
      auto corner = [&](int i, int j) {
        auto g = lattice(int(fx) + i, int(fy) + j, period, seed);
        return g[0] * (tx - i) + g[1] * (ty - j);
      };
      auto fade = [](float t) { return t * t * t * (t * (6 * t - 15) + 10); };
      float sx = fade(tx), sy = fade(ty);
      return geology::mix(geology::mix(corner(0, 0), corner(1, 0), sx),
                          geology::mix(corner(0, 1), corner(1, 1), sx), sy);
    };
    std::vector<uint8_t> texels(side * side * 4);
    for (int y = 0; y < side; ++y)
      for (int x = 0; x < side; ++x)
        for (int c = 0; c < 4; ++c) {
          float value = 0, weight = 0, amp = 1;
          int first = c == 2 ? 16 : c == 3 ? 64 : 4;
          for (int period = first; period <= 128; period *= 2) {
            value += amp * gradient(x * float(period) / side,
                                    y * float(period) / side, period,
                                    uint32_t(c * 97 + period));
            weight += amp;
            amp *= c == 3 ? .9f : .55f;
          }
          // The last channel is plain speckle: grains, not a lattice.
          texels[(y * side + x) * 4 + c] =
              c == 3
                  ? uint8_t(
                        geology::hash(uint32_t(y * side + x) * 2654435761u) >>
                        24)
                  : uint8_t(std::clamp(.5f + 1.25f * value / weight, 0.f, 1.f) *
                            255);
        }
    GLuint id;
    glGenTextures(1, &id);
    glBindTexture(GL_TEXTURE_2D, id);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, side, side, 0, GL_RGBA,
                 GL_UNSIGNED_BYTE, texels.data());
    glGenerateMipmap(GL_TEXTURE_2D);
    material_texture::filter(GL_TEXTURE_2D);
    return id;
  }
  // Pack each scan’s luminance height into its color lookup.
  // Normal layers use unmodified OpenGL tangent normals and linear roughness.
  void loadGroundScans() {
    auto root = fs::path(WORLD_DATA_DIR);
    constexpr const char *paths[]{
        "forest_litter/albedo.png", "root_vault_bank/moss.png",
        "rock_face_03/albedo.png", "root_vault_bank/moss_normal.png",
        "rock_face_03/normal.png"};
    auto rough = readPixels(root / "rock_face_03/roughness.png");
    constexpr int side = 1024;
    glGenTextures(1, &groundScans);
    glBindTexture(GL_TEXTURE_2D_ARRAY, groundScans);
    glTexStorage3D(GL_TEXTURE_2D_ARRAY, 11, GL_RGBA8, side, side, 5);
    for (int layer = 0; layer < 5; ++layer) {
      auto pixels = readPixels(root / paths[layer], true);
      if (pixels.width != side || pixels.height != side ||
          rough.width != side || rough.height != side)
        throw std::runtime_error("Ground scans must be registered 1K maps");
      for (int i = 0; i < side * side; ++i) {
        auto *v = pixels.rgb.data() + i * 4;
        if (layer < 3)
          v[3] = uint8_t(std::clamp(
              (.26f * v[0] + .59f * v[1] + .15f * v[2] - 24.f) * 1.48f, 0.f,
              255.f));
        else
          v[3] = layer == 3 ? 239 : rough.rgb[3 * i];
      }
      glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, layer, side, side, 1,
                      GL_RGBA, GL_UNSIGNED_BYTE, pixels.rgb.data());
    }
    glGenerateMipmap(GL_TEXTURE_2D_ARRAY);
    material_texture::filter(GL_TEXTURE_2D_ARRAY);
    litterRelief =
        material_texture::pack(root / "forest_litter/creek_litter.ktx");
  }
  // Metres between the samples of a baked tile at this place on a face.
  static float texelSize(double u, double v, double span) {
    return float(span * radius / (TileCache::resolution - 1) *
                 std::pow(1 + u * u + v * v, -.75));
  }
  float heightOf(uint64_t key, Axis d, float texel) {
    auto it = heights.find(key);
    if (it != heights.end())
      return it->second;
    if (heights.size() > 300000)
      heights.clear();
    return heights[key] = geography.elevation(d, texel);
  }
  void select(int face, uint32_t ix, uint32_t iy, int level, const View &cam,
              unsigned open, float parentShare = 0) {
    double span = std::ldexp(2., -level), u = ix * span - 1, v = iy * span - 1,
           uc = u + span * .5, vc = v + span * .5;
    // The surveyed watershed covers the middle of its face with its own mesh.
    bool surveyFloor =
        face == 2 && std::max({std::abs(u), std::abs(u + span), std::abs(v),
                               std::abs(v + span)}) *
                             radius <
                         15000;
    Axis d = cubeAxis(face, uc, vc);
    V3 df = d.render();
    // Chord bound is conservative since this chart projection is 1-Lipschitz.
    float chord = float(span) * .708f, wide = chord * radius;
    float texel = texelSize(uc, vc, span);
    uint64_t key = TileCache::key(face, level, ix, iy);
    float height = heightOf(key, d, texel);
    V3 arm = (d * double(radius + height) - cam.eyeD).render();
    float dist = length(arm), z = dot(arm, cam.forward);
    float envelope = wide + std::min(6600.f, 120.f + wide * 1.25f);
    bool seen =
        dot(df, cam.eye) / length(cam.eye) + chord >= cam.horizon &&
        z >= -envelope &&
        std::abs(dot(arm, cam.right)) <=
            z * cam.tanX + envelope * (1 + cam.tanX) &&
        std::abs(dot(arm, cam.up)) <= z * cam.tanY + envelope * (1 + cam.tanY);
    unsigned casts = 0;
    for (int i = 0; i < Shadows::cascades; ++i) {
      if ((open & (1u << i)) && cam.shadows->collects(i, arm, envelope))
        casts |= 1u << i;
      if ((open & (8u << i)) && dist < wide + float(100 << (3 * i)) + 20.f)
        casts |= 8u << i;
    }
    bool shell = seen && dist + envelope > 7000;
    if (surveyFloor) {
      if (!shell)
        return;
      casts = 0;
    }
    if (!seen && !casts)
      return;
    // Full detail goes to ground that lies inside the view by its own
    // footprint. The wider envelope above still draws a peak that leans in
    // from outside, one level coarser.
    float bound = wide * 1.2f + 40;
    bool focus =
        seen && z >= -bound &&
        std::abs(dot(arm, cam.right)) <= z * cam.tanX + bound * cam.secX &&
        std::abs(dot(arm, cam.up)) <= z * cam.tanY + bound * cam.secY;
    // Match real metre-scale relief near the viewer; scale triangles by their
    // projected screen footprint at orbital altitudes. Always resolve the
    // embedded survey silhouette where the regional mesh takes over.
    bool aroundSurvey = face == 2 && std::abs(uc) < .043 + span * .5 &&
                        std::abs(vc) < .043 + span * .5;
    // Everything else keeps one level less: enough to cast shadows, and the
    // fallback a turning camera refines from. Sizes are true metres: a face
    // unit shrinks to 0.44 of its central length toward a cube corner.
    float metres = texel * (TileCache::resolution - 1);
    float threshold = std::max(focus ? 32.f : 64.f,
                               (dist - wide * .72f) * (focus ? .36f : .72f));
    bool split = metres > threshold;
    if (aroundSurvey && metres > 7600) {
      split = true;
      threshold = std::min(threshold, 7600.f);
    }
    split = split && level < 16;
    unsigned taken = 0;
    for (int i = 0; i < Shadows::cascades; ++i) {
      if ((casts & (1u << i)) && (!split || metres <= cam.coarsest[i]))
        taken |= 1u << i;
      if ((casts & (8u << i)) && (!split || metres <= float(32 << (3 * i))))
        taken |= 8u << i;
    }
    if (!split || taken)
      leaves.push_back({key, face, level, u, v, span, texel, dist, parentShare,
                        unsigned(seen && !surveyFloor && !split) | taken << 1 |
                            (unsigned(shell && !split) << 7)});
    if (split) {
      // Both directions of travel use the parent's original field at the split.
      float t = std::clamp(5.f * (metres / threshold - 1.f), 0.f, 1.f);
      float share = 1.f - t * t * (3.f - 2.f * t);
      for (uint32_t j = 0; j < 2; ++j)
        for (uint32_t i = 0; i < 2; ++i)
          select(face, ix * 2 + i, iy * 2 + j, level + 1, cam, open & ~taken,
                 share);
    }
  }
  Instance instance(const Leaf &leaf, const Axis &eyeD, int layer,
                    uint64_t source) const {
    double uc = leaf.u + leaf.span * .5, vc = leaf.v + leaf.span * .5;
    Axis d = cubeAxis(leaf.face, uc, vc);
    V3 rel = (d * double(radius) - eyeD).render();
    // The same six charts as cubeDirection, before normalisation.
    Axis q = leaf.face == 0   ? Axis{1, -vc, -uc}
             : leaf.face == 1 ? Axis{-1, -vc, uc}
             : leaf.face == 2 ? Axis{uc, 1, vc}
             : leaf.face == 3 ? Axis{uc, -1, -vc}
             : leaf.face == 4 ? Axis{uc, -vc, 1}
                              : Axis{-uc, -vc, -1};
    auto wrap = [](double a) {
      return float(a - std::floor(a / detailPeriod) * detailPeriod);
    };
    // A tile waiting for its own bake samples a corner of an ancestor.
    int up = leaf.level - TileCache::levelOf(source);
    double part = std::ldexp(1., -up);
    uint32_t mask = (1u << up) - 1, ix = uint32_t(leaf.key >> 27 & 0x7ffffff),
             iy = uint32_t(leaf.key & 0x7ffffff);
    float metres = float(leaf.span * radius);
    return {{float(leaf.u), float(leaf.v), float(leaf.span), float(leaf.face)},
            {rel.x, rel.y, rel.z, float(layer)},
            {float(q.x), float(q.y), float(q.z),
             std::clamp(metres * .032f, 4.f, 6000.f)},
            {float((ix & mask) * part), float((iy & mask) * part), float(part),
             leaf.texel},
            {wrap(d.x * radius), wrap(d.y * radius), wrap(d.z * radius), 0}};
  }
  // How many nodes each pass uses, and how far the baked heights stand from
  // the navigation query at the same points. The two run the same field, so
  // they differ by rounding alone except on a sample that lands exactly on a
  // column joint.
  void report(size_t wanted, int left) {
    size_t seen = 0, cast = 0;
    for (auto &leaf : leaves) {
      seen += leaf.draws & 1;
      cast += (leaf.draws & 126u) != 0;
    }
    std::vector<float> errors;
    for (size_t k = 0; k < leaves.size(); k += 23) {
      const auto &leaf = leaves[k];
      int layer = cache->find(leaf.key, frameCount);
      if (layer < 0)
        continue;
      auto baked = cache->readHeights(layer);
      for (int j = 0; j < TileCache::resolution; j += 9)
        for (int i = 0; i < TileCache::resolution; i += 9) {
          Axis d = cubeAxis(leaf.face, leaf.u + leaf.span * i / 127.,
                            leaf.v + leaf.span * j / 127.);
          errors.push_back(std::abs(baked[j * TileCache::resolution + i] -
                                    geography.elevation(d, leaf.texel)));
        }
    }
    std::sort(errors.begin(), errors.end());
    std::cerr << "tiles " << leaves.size() << " seen " << seen << " casting "
              << cast << " missing " << wanted << " unbaked " << left;
    if (!errors.empty())
      std::cerr << " | bake against query, metres: median "
                << errors[errors.size() / 2] << " p99 "
                << errors[errors.size() * 99 / 100] << " max " << errors.back()
                << " over " << errors.size() << " samples";
    std::cerr << "\n";
  }
  void upload(const std::vector<Instance> &list) {
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, instanceBuffer);
    if (list.size() > instanceCapacity) {
      instanceCapacity = std::max(list.size(), instanceCapacity * 2);
      glBufferData(GL_ARRAY_BUFFER,
                   GLsizeiptr(instanceCapacity * sizeof(Instance)), nullptr,
                   GL_STREAM_DRAW);
    }
    if (!list.empty()) {
      // Several passes of a frame fill this buffer in turn. Without new
      // storage each fill waits until the GPU has drawn the pass before it:
      // 9 to 25 ms a frame on Mesa while tiles stream in.
      glInvalidateBufferData(instanceBuffer);
      glBufferSubData(GL_ARRAY_BUFFER, 0,
                      GLsizeiptr(list.size() * sizeof(Instance)), list.data());
    }
  }
  // Wave trains come in mutually perpendicular triples, so every place on
  // the globe sees the same total steepness whichever way its surface faces.
  // Each wave vector is a whole number of cycles across the detail period.
  void waves(double time) {
    constexpr int count = 12;
    constexpr float length[count] = {173, 131,  97,   53,   37,   23,
                                     11,  7.1f, 4.3f, 2.1f, 1.2f, .61f};
    constexpr float steepness[count] = {.030f, .034f, .040f, .058f,
                                        .064f, .070f, .078f, .082f,
                                        .084f, .080f, .074f, .066f};
    auto &vectors = waveVectors;
    auto &forms = waveForms;
    for (int i = 0; i < count; ++i) {
      int band = i / 3, member = i % 3;
      // Rotate the triad of each band about a different axis.
      float a = 1.1f + 2.3f * band, b = .7f + 1.9f * band;
      V3 x{std::cos(a), std::sin(a) * std::cos(b), std::sin(a) * std::sin(b)};
      V3 y = unit(cross(x, {std::sin(b), .3f, std::cos(b)}));
      V3 axes[3] = {x, y, cross(x, y)};
      V3 dir = axes[member];
      double cycles[3] = {std::round(dir.x * detailPeriod / length[i]),
                          std::round(dir.y * detailPeriod / length[i]),
                          std::round(dir.z * detailPeriod / length[i])};
      double k[3], magnitude = 0;
      for (int c = 0; c < 3; ++c) {
        k[c] = 2 * pi * cycles[c] / detailPeriod;
        magnitude += k[c] * k[c];
      }
      magnitude = std::sqrt(magnitude);
      double omega = std::sqrt(world.seed.surfaceGravity * magnitude);
      vectors[i * 4] = float(k[0]);
      vectors[i * 4 + 1] = float(k[1]);
      vectors[i * 4 + 2] = float(k[2]);
      vectors[i * 4 + 3] = float(std::fmod(omega * time, 2 * pi));
      forms[i * 4] = float(steepness[i] / magnitude);
      forms[i * 4 + 1] = float(2 * pi / magnitude);
      forms[i * 4 + 2] = forms[i * 4 + 3] = 0;
    }
  }

  void configureGlobeProgram(Program &p) const {
    p.use();
    int unit = 0;
    for (auto name : {"tileHeight", "tileNorm", "tileAlbedo", "tileParam",
                      "elevation", "outcropStone"})
      glUniform1i(p.loc(name), unit++);
    glUniform1i(p.loc("provinces"), 14);
    p.set("globeR", radius);
    p.set("meshStep", 1.f / cells);
    p.set("hasLitterRelief", int(litterRelief != 0));
    p.set("reserveExtent", TideGate::halfX + 80, TideGate::halfZ + 80);
    p.set("highlandAxis", mountainRegion());
    p.set("jungleAxis", jungleRegion());
    p.set("rippleVector", cachedRippleVector);
    p.set("ergDivide", cachedErgDivide);
    p.set("ergAlong[0]", cachedErgAlong[0]);
    p.set("ergAcross[0]", cachedErgAcross[0]);
    p.set("ergAlong[1]", cachedErgAlong[1]);
    p.set("ergAcross[1]", cachedErgAcross[1]);
    gateView.configureReceiver(p, gate);
    voxelCount(p, activeSculptCount, activeSculptBounds);
    glProgramUniform1i(p.id, p.loc("thermalCount"), activeThermalCount);
    glProgramUniform1i(p.id, p.loc("shoreTrackCount"), activeShoreTrackCount);
  }
  enum GlobeFlag : uint32_t {
    kGlobeOrbit = 1u << 0,
    kGlobeAbyss = 1u << 1,
    kGlobeNoAbyss = 1u << 2,
    kGlobeNoHighland = 1u << 3,
    kGlobeNoGate = 1u << 4,
    kGlobeNoSurvey = 1u << 5,
    kGlobeNoSnow = 1u << 6,
    kGlobeSeabedPass = 1u << 7,
    kGlobeLandPass = 1u << 8,
    kGlobeNoDesert = 1u << 9,
    kGlobeNoRelief = 1u << 10,
    kGlobeNoCoast = 1u << 11,
    kGlobePureDesert = 1u << 12,
    kGlobeNoWoodland = 1u << 13,
  };
  struct AtlasBounds {
    float minH = 1e9f, maxH = -1e9f, minDry = 1.f, maxDry = 0.f, maxWet = 0.f;
  };
  static constexpr int atlasBlockGrid = 16,
                       atlasBlockStep = Geography::intervals / atlasBlockGrid;
  std::array<AtlasBounds, 6 * atlasBlockGrid * atlasBlockGrid> atlasBlocks{};
  void buildAtlasSummary() {
    for (int f = 0; f < 6; ++f)
      for (int by = 0; by < atlasBlockGrid; ++by)
        for (int bx = 0; bx < atlasBlockGrid; ++bx) {
          AtlasBounds b;
          int y0 = by * atlasBlockStep,
              y1 = std::min(Geography::intervals, (by + 1) * atlasBlockStep);
          int x0 = bx * atlasBlockStep,
              x1 = std::min(Geography::intervals, (bx + 1) * atlasBlockStep);
          for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x) {
              const auto &s =
                  geography.atlas[(f * Geography::side + y) * Geography::side + x];
              b.minH = std::min(b.minH, s.h);
              b.maxH = std::max(b.maxH, s.h);
              b.minDry = std::min(b.minDry, s.dry);
              b.maxDry = std::max(b.maxDry, s.dry);
              b.maxWet = std::max(b.maxWet, s.wet);
            }
          atlasBlocks[(f * atlasBlockGrid + by) * atlasBlockGrid + bx] = b;
        }
  }
  AtlasBounds queryAtlasBounds(int face, double u, double v, double span) const {
    int x0 = std::max(0, int(std::floor((u * .5 + .5) * Geography::intervals)) - 1);
    int x1 = std::min(Geography::intervals,
                      int(std::ceil(((u + span) * .5 + .5) * Geography::intervals)) + 1);
    int y0 = std::max(0, int(std::floor((v * .5 + .5) * Geography::intervals)) - 1);
    int y1 = std::min(Geography::intervals,
                      int(std::ceil(((v + span) * .5 + .5) * Geography::intervals)) + 1);
    AtlasBounds out;
    if (x1 - x0 <= 12 && y1 - y0 <= 12) {
      for (int y = y0; y <= y1; ++y)
        for (int x = x0; x <= x1; ++x) {
          const auto &s =
              geography.atlas[(face * Geography::side + y) * Geography::side + x];
          out.minH = std::min(out.minH, s.h);
          out.maxH = std::max(out.maxH, s.h);
          out.minDry = std::min(out.minDry, s.dry);
          out.maxDry = std::max(out.maxDry, s.dry);
          out.maxWet = std::max(out.maxWet, s.wet);
        }
      return out;
    }
    int bx0 = x0 / atlasBlockStep, bx1 = std::min(atlasBlockGrid - 1, x1 / atlasBlockStep);
    int by0 = y0 / atlasBlockStep, by1 = std::min(atlasBlockGrid - 1, y1 / atlasBlockStep);
    for (int by = by0; by <= by1; ++by)
      for (int bx = bx0; bx <= bx1; ++bx) {
        const auto &b = atlasBlocks[(face * atlasBlockGrid + by) * atlasBlockGrid + bx];
        out.minH = std::min(out.minH, b.minH);
        out.maxH = std::max(out.maxH, b.maxH);
        out.minDry = std::min(out.minDry, b.minDry);
        out.maxDry = std::max(out.maxDry, b.maxDry);
        out.maxWet = std::max(out.maxWet, b.maxWet);
      }
    return out;
  }
  Program &getGlobeProgram(uint32_t flags) {
    auto it = globePrograms.find(flags);
    if (it != globePrograms.end())
      return *it->second;
    std::string defs;
    if (flags & kGlobeOrbit) defs += "#define GLOBE_ORBIT\n";
    if (flags & kGlobeAbyss) defs += "#define GLOBE_ABYSS\n";
    if (flags & kGlobeNoAbyss) defs += "#define GLOBE_NO_ABYSS\n";
    if (flags & kGlobeNoHighland) defs += "#define GLOBE_NO_HIGHLAND\n";
    if (flags & kGlobeNoGate) defs += "#define GLOBE_NO_GATE\n";
    if (flags & kGlobeNoSurvey) defs += "#define GLOBE_NO_SURVEY\n";
    if (flags & kGlobeNoSnow) defs += "#define GLOBE_NO_SNOW\n";
    if (flags & kGlobeSeabedPass) defs += "#define GLOBE_SEABED_PASS\n";
    if (flags & kGlobeLandPass) defs += "#define GLOBE_LAND_PASS\n";
    if (flags & kGlobeNoDesert) defs += "#define GLOBE_NO_DESERT\n";
    if (flags & kGlobeNoRelief) defs += "#define GLOBE_NO_RELIEF\n";
    if (flags & kGlobeNoCoast) defs += "#define GLOBE_NO_COAST\n";
    if (flags & kGlobePureDesert) defs += "#define GLOBE_PURE_DESERT\n";
    if (flags & kGlobeNoWoodland) defs += "#define GLOBE_NO_WOODLAND\n";
    auto src = globeFragmentSource(defs.c_str());
    auto prog = std::make_unique<Program>(globeVertex.c_str(), src.c_str());
    configureGlobeProgram(*prog);
    Program &ref = *prog;
    globePrograms.emplace(flags, std::move(prog));
    return ref;
  }

public:
  void thermalScars(int n) {
    activeThermalCount = n;
    for (auto &kv : globePrograms)
      glProgramUniform1i(kv.second->id, kv.second->loc("thermalCount"), n);
  }
  void shoreTracks(int n) {
    activeShoreTrackCount = n;
    for (auto &kv : globePrograms)
      glProgramUniform1i(kv.second->id, kv.second->loc("shoreTrackCount"), n);
  }
  void sculptVolumes(int camCount, int casterCount = -1,
                     std::array<float, 4> camBounds = {0.f, 0.f, 0.f, 0.f},
                     std::array<float, 4> casterBounds = {0.f, 0.f, 0.f, 0.f}) {
    activeSculptCount = camCount;
    activeSculptBounds = camBounds;
    for (auto &kv : globePrograms)
      voxelCount(*kv.second, camCount, camBounds);
    voxelCount(depthPrepass, camCount, camBounds);
    voxelCount(casters, casterCount >= 0 ? casterCount : camCount,
               casterCount >= 0 ? casterBounds : camBounds);
    voxelCount(canopySkin, camCount, camBounds);
  }
  // Lets the caster passes skip the brush log on tiles that no edit reaches.
  // Without this call every caster tile runs the full test, as before.
  void sculptFootprint(const PlanetVoxels &voxels) {
    if (sculptFootprints.sync(voxels.edits()))
      std::fill(leafSculpted.begin(), leafSculpted.end(), int8_t(-1));
  }
  bool leafMeetsSculpt(uint32_t index) {
    int8_t &state = leafSculpted[index];
    if (state < 0) {
      const Leaf &leaf = leaves[index];
      state = sculptFootprints.touches(
          tileCap(leaf.face, leaf.u, leaf.v, leaf.span));
    }
    return state > 0;
  }
  explicit Surface(const watershed::Terrain &survey, uint64_t seed = 0)
      : geography(survey, seed), fauna(seasons, seedStream(seed)) {
    for (auto tex :
         {&climateGridTex, &floraGridTex, &faunaDensityTex, &faunaFlowTex}) {
      glCreateTextures(GL_TEXTURE_2D_ARRAY, 1, tex);
      glTextureStorage3D(*tex, 1, GL_RGBA16F, ClimateFloraGrid::side,
                         ClimateFloraGrid::side,
                         tex == &climateGridTex ? 12 : 6);
      glTextureParameteri(*tex, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
      glTextureParameteri(*tex, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
      glTextureParameteri(*tex, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
      glTextureParameteri(*tex, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    }
    glCreateBuffers(1, &scavengingBuffer);
    glNamedBufferStorage(scavengingBuffer,
                         2 * ClimateFloraGrid::count *
                             sizeof(MacroFaunaSim::Texel),
                         nullptr, GL_DYNAMIC_STORAGE_BIT);
    grid();
    buildAtlasSummary();
    glGenTextures(4, textures);
    glBindTexture(GL_TEXTURE_2D_ARRAY, textures[0]);
    glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA32F, Geography::side,
                 Geography::side, 6, 0, GL_RGBA, GL_FLOAT,
                 geography.atlas.data());
    filters(GL_TEXTURE_2D_ARRAY, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, textures[1]);
    // Linear filtering must match the runoff map in the watershed material.
    // Its ice starts at .19 and its per-pixel snow cannot exceed survey.snow.
    std::vector<std::array<float,2>> heightCover(survey.heights.size());
    for (size_t i = 0; i < heightCover.size(); ++i)
      heightCover[i] = {survey.heights[i],
                        survey.frozenCover(i)};
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RG32F, watershed::cells + 1,
                 watershed::cells + 1, 0, GL_RG, GL_FLOAT, heightCover.data());
    filters(GL_TEXTURE_2D, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, textures[2]);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, watershed::RockDetail::side,
                 watershed::RockDetail::side, 0, GL_RED, GL_FLOAT,
                 survey.detail.texels.data());
    filters(GL_TEXTURE_2D, GL_REPEAT);
    glBindTexture(GL_TEXTURE_2D, textures[3]);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RG32F, Geography::corridorSide,
                 Geography::corridorSide, 0, GL_RG, GL_FLOAT,
                 geography.corridors.data());
    filters(GL_TEXTURE_2D, GL_CLAMP_TO_EDGE);
    textures[4] =
        texture(fs::path(WORLD_DATA_DIR) / "watershed_cliff/cliff.png");
    textures[5] = grainTexture();
    loadGroundScans();
    cache = std::make_unique<TileCache>(
        geography, std::array<GLuint, 3>{textures[1], textures[2], textures[3]},
        tileSlots, textures[0]);
    Axis basin = junglePoolAxis();
    grovePool = basin * (radius + geography.elevation(basin) + .055);
    // Sand ripples a hand apart, square to the prevailing wind.
    auto wind = geography.terrain.windMain;
    // Quantized axes project each 1024 m material origin to whole metres so
    // desert ripples and salt-crust polygons stay jitter-free at grain scale.
    auto chartAxis = [](V3 v) {
      return V3{std::round(v.x * 1024.f), std::round(v.y * 1024.f),
                std::round(v.z * 1024.f)} * (1.f / 1024.f);
    };
    V3 outback = geology::plates()[4].center;
    auto back = geography.terrain.windOutback;
    V3 mainWind{wind.x, wind.y, wind.z}, backWind{back.x, back.y, back.z};
    cachedErgDivide = desertRegion() - outback;
    cachedErgAlong[0] = chartAxis(mainWind);
    cachedErgAcross[0] = chartAxis(cross(desertRegion(), mainWind));
    cachedErgAlong[1] = chartAxis(backWind);
    cachedErgAcross[1] = chartAxis(cross(outback, backWind));
    constexpr double ripple = .135;
    cachedRippleVector =
        V3{float(2 * pi * std::round(wind.x * detailPeriod / ripple) /
                 detailPeriod),
           float(2 * pi * std::round(wind.y * detailPeriod / ripple) /
                 detailPeriod),
           float(2 * pi * std::round(wind.z * detailPeriod / ripple) /
                 detailPeriod)};
    depthPrepass.use();
    glUniform1i(depthPrepass.loc("tileHeight"), 0);
    depthPrepass.set("globeR", radius);
    depthPrepass.set("meshStep", 1.f / cells);
    depthPrepassFast.use();
    glUniform1i(depthPrepassFast.loc("tileHeight"), 0);
    depthPrepassFast.set("globeR", radius);
    depthPrepassFast.set("meshStep", 1.f / cells);
    for (Program *cp : {&casters, &castersFast}) {
      cp->use();
      glUniform1i(cp->loc("tileHeight"), 0);
      cp->set("globeR", radius);
      cp->set("meshStep", 1.f / cells);
    }
  }
  const ClimateFloraGrid &seasonGrid() const { return seasons; }
  ClimateFloraGrid &seasonGrid() { return seasons; }
  MacroFaunaSim &faunaSim() { return fauna; }
  void bindSeasons(GLuint climateUnit = 30) const {
    glBindTextureUnit(climateUnit, climateGridTex);
    glBindTextureUnit(31, floraGridTex);
  }
  void bindFaunaOverlay() const {
    bindSeasons();
    glBindTextureUnit(24, faunaDensityTex);
    glBindTextureUnit(25, faunaFlowTex);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 8, scavengingBuffer);
  }
  void updateSeasons(double time) {
    if (uploadedSeason)
      seasons.advanceTo(time);
    else
      seasons.seek(time);
    auto upload = [](GLuint tex, const void *data) {
      glTextureSubImage3D(tex, 0, 0, 0, 0, ClimateFloraGrid::side,
                          ClimateFloraGrid::side, 6, GL_RGBA, GL_FLOAT, data);
    };
    if (uploadedFauna != fauna.revision() ||
        uploadedSeason != seasons.revision()) {
      fauna.textureData(densityPixels, flowPixels, scavengingPixels,
                        &marinePixels);
      auto bankBytes =
          GLsizeiptr(marinePixels.size() * sizeof(marinePixels[0]));
      glNamedBufferSubData(scavengingBuffer, bankBytes, bankBytes,
                           marinePixels.data());
      glNamedBufferSubData(scavengingBuffer, 0,
                           scavengingPixels.size() *
                               sizeof(scavengingPixels[0]),
                           scavengingPixels.data());
      upload(faunaDensityTex, densityPixels.data());
      upload(faunaFlowTex, flowPixels.data());
      uploadedFauna = fauna.revision();
    }
    if (uploadedSeason != seasons.revision() ||
        uploadedWear != seasons.wearRevision()) {
      glTextureSubImage3D(climateGridTex, 0, 0, 0, 6, ClimateFloraGrid::side,
                          ClimateFloraGrid::side, 6, GL_RGBA, GL_FLOAT,
                          seasons.disturbanceData().data());
      uploadedWear = seasons.wearRevision();
    }
    if (uploadedSeason == seasons.revision())
      return;
    upload(climateGridTex, seasons.climateData().data());
    upload(floraGridTex, seasons.floraData().data());
    uploadedSeason = seasons.revision();
  }
  geology::Sample province(V3 d) const { return geography.sample(d); }
  void bindTerrainField(Program &p) const { cache->bindTerrainField(p, geography); }
  void bindOutposts() const { cache->bindOutposts(); }
  bool setOutposts(const outpost::Manifest &manifest, std::string &error) {
    const auto &changes = geography.outpostChanges().history;
    size_t first = changes.size();
    if (!geography.setOutposts(manifest, error,
                               [&](const outpost::PreparedOverlay &next) {
                                 return cache->uploadOutposts(next, error);
                               }))
      return false;
    if (first == changes.size())
      return true;
    cache->invalidateOutposts(changes, first);
    for (auto it = heights.begin(); it != heights.end();) {
      if (TileCache::affected(it->first, changes, first, false))
        it = heights.erase(it);
      else
        ++it;
    }
    return true;
  }
  GLuint surveyElevation() const { return textures[1]; }
  GLuint provinceTexture() const { return textures[0]; }
  // What a renderer that stands geometry on the globe needs of it: the
  // field the ground is made from, the dike it must keep clear of and the
  // scanned stone all rock shares.
  const Geography &field() const { return geography; }
  // Dune-wind chart the desert material is laid in: the plane dividing the two
  // ergs and each erg's along-wind and cross-wind axes.
  V3 ergDivide() const { return cachedErgDivide; }
  V3 ergAlong(int erg) const { return cachedErgAlong[erg]; }
  V3 ergAcross(int erg) const { return cachedErgAcross[erg]; }
  const TileCache &tiles() const { return *cache; }
  const TideGate &tideGate() const { return gate; }
  GLuint groundMaterials() const { return groundScans; }
  GLuint stone() const { return textures[4]; }
  // Lighting shared with the other surface renderers for this frame.
  SurfaceLighting lighting(const RenderFrame &frame,
                           const ShadowBindings &shadows,
                           const SkyProbeBindings &sky, const SkyIBL &ibl) {
    waves(frame.time);
    return {frame,       shadows,     sky,      ibl, cache->farHeight(),
            textures[5], waveVectors, waveForms};
  }
  Surface(const Surface &) = delete;
  ~Surface() {
    glDeleteTextures(1, &canopyLightMap);
    for (auto buffer : {canopyIndices, canopyBlocks, canopyCommands,
                        canopyCount, canopyInstances})
      glDeleteBuffers(1, &buffer);
    glDeleteTextures(1, &climateGridTex);
    glDeleteTextures(1, &floraGridTex);
    glDeleteTextures(1, &faunaDensityTex);
    glDeleteTextures(1, &faunaFlowTex);
    glDeleteBuffers(1, &scavengingBuffer);
    glDeleteTextures(6, textures);
    glDeleteTextures(1, &groundScans);
    glDeleteTextures(1, &litterRelief);
    glDeleteBuffers(1, &instanceBuffer);
    glDeleteBuffers(1, &indexBuffer);
    glDeleteBuffers(1, &gridBuffer);
    glDeleteVertexArrays(1, &vao);
  }
  int finestVisibleLevel() const {
    int level = 0;
    for (const Leaf &leaf : leaves)
      if (leaf.draws & 1u) level = std::max(level, leaf.level);
    return level;
  }
  float seabedAt(Axis dir) const { return geography.elevation(dir); }
  float seabedAt(V3 dir) const { return geography.ground(dir); }
  bool canOccupy(V3 dir, double h) const {
    return h >= seabedAt(dir) + eyeClearance - .01 &&
           gate.clear(dir, h);
  }
  float floorAt(Axis dir) const {
    float bed = seabedAt(dir);
    auto ridge = gate.intervalAt(dir.render());
    return ridge[1] > ridge[0] ? std::max(bed, ridge[1]) : bed;
  }
  float floorAt(V3 dir) const { return floorAt(axis(dir)); }
  float ground(V3 dir) const { return geography.ground(dir); }

private:
  // Inverse of cubeAxis().
  static void cubeChart(Axis d, int &face, double &u, double &v) {
    double ax = std::abs(d.x), ay = std::abs(d.y), az = std::abs(d.z);
    if (ax >= ay && ax >= az) {
      face = d.x >= 0 ? 0 : 1;
      u = (d.x >= 0 ? -d.z : d.z) / ax;
      v = -d.y / ax;
    } else if (ay >= az) {
      face = d.y >= 0 ? 2 : 3;
      u = d.x / ay;
      v = (d.y >= 0 ? d.z : -d.z) / ay;
    } else {
      face = d.z >= 0 ? 4 : 5;
      u = (d.z >= 0 ? d.x : -d.x) / az;
      v = -d.y / az;
    }
  }
  // The mesh of the visible leaf over one point of a face, read back from
  // the tile cache the first time a frame asks for it.
  const DrawnLeaf *drawnLeaf(int face, double u, double v) {
    if (drawnRecent < drawnLeaves.size()) {
      const DrawnLeaf &last = drawnLeaves[drawnRecent];
      if (last.seen == frameCount && last.patch.contains(face, u, v))
        return &last;
    }
    for (size_t i = 0; i < drawnLeaves.size(); ++i)
      if (drawnLeaves[i].seen == frameCount && drawnLeaves[i].patch.contains(face, u, v)) {
        drawnRecent = i;
        return &drawnLeaves[i];
      }
    for (const auto &e : visibleEntries) {
      if (e.face != face || u < e.u || u > e.u + e.span || v < e.v || v > e.v + e.span)
        continue;
      int layer = int(e.inst.centre[3]);
      uint64_t bake = cache->bakeOf(layer);
      drawn_ground::Window window{e.inst.window[0], e.inst.window[1], e.inst.window[2]};
      size_t slot = drawnLeaves.size();
      for (size_t i = 0; i < drawnLeaves.size(); ++i) {
        const DrawnLeaf &held = drawnLeaves[i];
        if (held.key == e.key && held.layer == layer && held.bake == bake &&
            held.window.x == window.x && held.window.y == window.y &&
            held.window.scale == window.scale) {
          drawnLeaves[i].seen = frameCount;
          drawnRecent = i;
          return &drawnLeaves[i];
        }
        if (slot == drawnLeaves.size() ? drawnLeaves.size() >= drawnLeafLimit
                                       : held.seen < drawnLeaves[slot].seen)
          slot = i;
      }
      if (slot == drawnLeaves.size())
        drawnLeaves.emplace_back();
      DrawnLeaf &fresh = drawnLeaves[slot];
      fresh.key = e.key;
      fresh.bake = bake;
      fresh.seen = frameCount;
      fresh.layer = layer;
      fresh.window = window;
      fresh.patch.build(e.face, e.u, e.v, e.span, cache->readHeights(layer).data(), window);
      drawnRecent = slot;
      return &fresh;
    }
    return nullptr;
  }

public:
  struct DrawnGround {
    float height = 0.f; // metres above the datum
    V3 normal{};        // of the drawn triangle, pointing up
    uint64_t mesh = 0;  // changes when another leaf or another bake draws here
  };
  // The terrain triangle the current frame draws under `dir`. floorAt() asks
  // the field for every octave of relief; the mesh carries only what its
  // tile resolves, so the two stand centimetres apart at the eye. Call after
  // prepare(). False where this pass draws no ground to stand on: inside the
  // surveyed watershed, on the dike of the tide gate, and before any tile
  // holds the place.
  bool drawnGround(Axis dir, DrawnGround &out) {
    dir = normalized(dir);
    int face;
    double u, v;
    cubeChart(dir, face, u, v);
    // The globe mesh sinks out of sight under the survey from here inward.
    if (face == 2 && std::max(std::abs(u), std::abs(v)) * radius < 15420.)
      return false;
    auto ridge = gate.intervalAt(dir.render());
    if (ridge[1] > ridge[0])
      return false;
    const DrawnLeaf *leaf = drawnLeaf(face, u, v);
    if (!leaf)
      return false;
    auto at = leaf->patch.sample(u, v);
    auto normal = leaf->patch.normal(at, u, v, double(radius), [face](double a, double b) {
      return cubeAxis(face, a, b);
    });
    out.height = at.height;
    out.normal = {normal.x, normal.y, normal.z};
    out.mesh = (leaf->key * 0x9e3779b97f4a7c15ull) ^ (leaf->bake << 20) ^ uint64_t(leaf->layer + 1);
    return true;
  }

  // Choose the tiles this frame draws and casts shadows with, and bake the
  // ones the cache lacks. After a camera cut every tile is baked before the
  // frame is drawn; in flight a bounded number are, nearest first, and the
  // rest borrow an ancestor until their turn.
  void prepare(const RenderFrame &frame, const Shadows *shadows,
               bool weatherCasters = false) {
    ++frameCount;
    float ty = std::tan(frame.fov * .5f);
    float horizon = std::cos(
        std::acos(std::clamp(radius / length(frame.eye), 0.f, 1.f)) + .17f);
    bool shaded = shadows && shadows->casterBindings().valid;
    float tx = ty * frame.aspect;
    View cam{frame.eyeD,
             frame.eye,
             frame.forward,
             frame.right,
             frame.up,
             tx,
             ty,
             std::sqrt(1 + tx * tx),
             std::sqrt(1 + ty * ty),
             horizon,
             shadows,
             {}};
    for (int i = 0; shaded && i < Shadows::cascades; ++i)
      cam.coarsest[i] = shadows->casterBindings().splits[i] / 1.6f / 64;

    leaves.clear();
    for (int f = 0; f < 6; ++f)
      select(f, 0, 0, 0, cam, (shaded ? 7u : 0u) | (weatherCasters ? 56u : 0u));
    std::vector<TileCache::Request> missing;
    std::unordered_set<uint64_t> requested;
    auto request = [&](uint64_t key, int face, int level, double u, double v,
                       double span, float texel, float range) {
      if (cache->find(key, frameCount) < 0 && requested.insert(key).second)
        missing.push_back({key, u, v, span, face, level, texel, range});
    };
    // The six roots always stay resident as the last fallback.
    for (int f = 0; f < 6; ++f)
      request(TileCache::key(f, 0, 0, 0), f, 0, -1, -1, 2, texelSize(0, 0, 2),
              0);
    for (const auto &leaf : leaves) {
      request(leaf.key, leaf.face, leaf.level, leaf.u, leaf.v, leaf.span,
              leaf.texel, leaf.range);
      if (leaf.level > 0) {
        uint64_t parent = TileCache::parent(leaf.key);
        if ((leaf.draws & 128u) && leaf.parentShare > 0) {
          double span = leaf.span * 2.;
          double u = double((parent >> 27) & 0x7ffffff) * span - 1.;
          double v = double(parent & 0x7ffffff) * span - 1.;
          request(parent, leaf.face, leaf.level - 1, u, v, span,
                  texelSize(u + .5 * span, v + .5 * span, span),
                  leaf.range - 1);
        } else
          cache->find(parent, frameCount);
      }
    }
    bool cut = frame.historyReset || missing.size() * 3 > leaves.size();
    if (frame.historyReset)
      borrowedCanopy.clear();
    for (const auto &entry : borrowedCanopy)
      cache->find(entry.second.source, frameCount);
    size_t wanted = missing.size();
    // OUTCROP_TILE_STATS logs each frame's node counts, bake time and how
    // closely the baked heights follow the navigation query.
    static const bool stats = std::getenv("OUTCROP_TILE_STATS") != nullptr;
    auto started = std::chrono::steady_clock::now();
    int left = cache->bake(missing, frameCount,
                           cut ? cache->capacity() : tilesPerFrame);
    if (stats) {
      glFinish();
      std::chrono::duration<double, std::milli> spent =
          std::chrono::steady_clock::now() - started;
      std::cerr << "baked " << wanted - left << " in " << spent.count()
                << " ms | ";
      report(wanted, left);
    }
    visibleEntries.clear();
    visible.clear();
    canopyTiles.clear();
    decltype(borrowedCanopy) nextBorrowed;
    for (auto &list : shade)
      list.clear();
    for (auto &list : weatherShade)
      list.clear();
    for (auto &list : shadeLeaf)
      list.clear();
    for (auto &list : weatherShadeLeaf)
      list.clear();
    leafSculpted.assign(leaves.size(), int8_t(-1));
    for (const auto &leaf : leaves) {
      uint64_t source = leaf.key;
      int layer = cache->find(source, frameCount);
      while (layer < 0 && TileCache::levelOf(source) > 0) {
        source = TileCache::parent(source);
        layer = cache->find(source, frameCount);
      }
      if (layer < 0)
        continue;
      auto tile = instance(leaf, frame.eyeD, layer, source);
      if (leaf.draws & 1) {
        visibleEntries.push_back(
            {tile, leaf.key, leaf.face, leaf.u, leaf.v, leaf.span, leaf.range});
        visible.push_back(tile);
      }
      if (leaf.draws & 128u) {
        // The canopy pass reuses the terrain instance layout. Its anchor holds
        // the parent lookup window and its otherwise unused texel size is the
        // mix.
        Instance skin = tile;
        skin.window[3] = 0;
        skin.anchor[3] = skin.centre[3];
        float share = source == leaf.key ? leaf.parentShare : 0.f;
        uint64_t donor = leaf.level ? TileCache::parent(leaf.key) : source;
        if (source != leaf.key) {
          nextBorrowed.emplace(leaf.key,
                               BorrowedCanopy{source, frameCount + 1});
        } else if (auto previous = borrowedCanopy.find(leaf.key);
                   previous != borrowedCanopy.end()) {
          auto held = previous->second;
          if (frameCount < held.start + 8) {
            float t = float(frameCount - held.start) / 8.f;
            float retained = 1.f - t * t * (3.f - 2.f * t);
            if (retained > share) {
              share = retained;
              donor = held.source;
            }
            nextBorrowed.emplace(leaf.key, held);
          }
        }
        if (share > 0 && donor != source) {
          int slot = cache->find(donor, frameCount);
          if (slot >= 0) {
            auto ancestor = instance(leaf, frame.eyeD, slot, donor);
            std::copy_n(ancestor.window, 3, skin.anchor);
            skin.anchor[3] = float(slot);
            skin.window[3] = share;
          }
        }
        canopyTiles.push_back(skin);
      }
      for (int i = 0; i < Shadows::cascades; ++i) {
        if (leaf.draws & (2u << i)) {
          shade[i].push_back(tile);
          shadeLeaf[i].push_back(uint32_t(&leaf - leaves.data()));
        }
        if (leaf.draws & (16u << i)) {
          weatherShade[i].push_back(tile);
          weatherShadeLeaf[i].push_back(uint32_t(&leaf - leaves.data()));
        }
      }
    }
    borrowedCanopy.swap(nextBorrowed);
    // Things stand on the drawn mesh within a few metres of the eye
    // (drawnGround). Copy the heights of every leaf the eye is coming up to,
    // so readHeights() has them on the CPU by the time something stands on
    // the leaf. One that streams in under the eye is still read back.
    int eyeFace;
    double eyeU, eyeV;
    cubeChart(normalized(frame.eyeD), eyeFace, eyeU, eyeV);
    for (const auto &e : visibleEntries) {
      if (e.face != eyeFace)
        continue;
      double away = std::max({e.u - eyeU, eyeU - e.u - e.span, e.v - eyeV, eyeV - e.v - e.span});
      if (away * radius < drawnFetchReachM)
        cache->fetchHeights(int(e.inst.centre[3]), frameCount);
    }
  }
  void drawCasters(const RenderFrame &frame, int cascade, const Matrix &lightVP,
                   bool withGate = true) {
    const auto &tiles = withGate ? shade[cascade] : weatherShade[cascade];
    if (!tiles.empty()) {
      cache->bind(0);
      auto draw = [&](Program &cp, const std::vector<Instance> &list) {
        if (list.empty())
          return;
        cp.use();
        cp.set("lightVP", lightVP);
        upload(list);
        glDrawElementsInstanced(GL_TRIANGLES, indexCount, GL_UNSIGNED_INT,
                                nullptr, GLsizei(list.size()));
      };
      if (activeSculptCount <= 0) {
        draw(castersFast, tiles);
      } else if (!sculptFootprints.ready()) {
        draw(casters, tiles);
      } else {
        // Only a tile an edit can reach pays for the per-fragment brush test.
        const auto &owners = withGate ? shadeLeaf[cascade] : weatherShadeLeaf[cascade];
        cutTiles.clear();
        plainTiles.clear();
        for (size_t i = 0; i < tiles.size(); ++i)
          (leafMeetsSculpt(owners[i]) ? cutTiles : plainTiles).push_back(tiles[i]);
        draw(castersFast, plainTiles);
        draw(casters, cutTiles);
      }
    }
    if (withGate)
      gateView.drawCasters(frame, lightVP, gate);
  }
  void drawGateCaster(const RenderFrame &frame, const Matrix &vp) {
    gateView.drawCasters(frame, vp, gate);
  }
  // Queue light and visibility alongside other compute passes so the terrain
  // and surveyed watershed can render between dispatch and indirect draw.
  void prepareCanopy(const RenderFrame &frame, const SurfaceLighting &light) {
    if (canopyTiles.empty())
      return;
    int rows = (int(canopyTiles.size()) + 31) / 32;
    if (rows > canopyLightRows) {
      canopyLightRows = std::max(rows, 2 * canopyLightRows);
      glDeleteTextures(1, &canopyLightMap);
      glNamedBufferData(canopyCommands,
                        32 * canopyLightRows * 8 * 5 * sizeof(unsigned),
                        nullptr, GL_STREAM_DRAW);
      glCreateTextures(GL_TEXTURE_2D, 1, &canopyLightMap);
      glTextureStorage2D(canopyLightMap, 1, GL_RGBA16F, 32 * 9,
                         canopyLightRows * 9);
      glTextureParameteri(canopyLightMap, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
      glTextureParameteri(canopyLightMap, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    }
    glNamedBufferData(canopyInstances,
                      GLsizeiptr(canopyTiles.size() * sizeof(Instance)),
                      canopyTiles.data(), GL_STREAM_DRAW);
    const unsigned zero = 0;
    glNamedBufferSubData(canopyCount, 0, sizeof(zero), &zero);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 4, canopyCount);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, canopyInstances);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, canopyBlocks);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, canopyCommands);
    cache->bind(0);
    glBindTextureUnit(1, cache->canopyTexture());
    canopyLight->use();
    light.forest.bind(*canopyLight);
    light.ibl.bind(*canopyLight, light.sky, 10, 11);
    glBindTextureUnit(12, light.farHeight);
    canopyLight->set("farHeight", 12);
    canopyLight->set("sun", frame.sun);
    canopyLight->set("rightDir", frame.right);
    canopyLight->set("upDir", frame.up);
    canopyLight->set("forwardDir", frame.forward);
    float tanY = std::tan(frame.fov * .5f);
    canopyLight->set("viewTangent", tanY * frame.aspect, tanY);
    // A crown at most 1,514 m above sea level can rise over the horizon only
    // within the sum of both tangent distances to the occluding sphere.
    double eye = std::sqrt(inner(frame.eyeD, frame.eyeD)),
           floor = double(radius) - 200.;
    double crown = std::sqrt(std::pow(double(radius) + 1514., 2) - floor * floor);
    canopyLight->set("horizonReach",
                     float(std::sqrt(std::max(0., eye * eye - floor * floor)) +
                           crown));
    glBindImageTexture(0, canopyLightMap, 0, GL_FALSE, 0, GL_WRITE_ONLY,
                       GL_RGBA16F);
    glDispatchCompute(GLuint(canopyTiles.size()), 1, 1);
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_COMMAND_BARRIER_BIT |
                    GL_BUFFER_UPDATE_BARRIER_BIT |
                    GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
  }
  size_t canopyTileCount() const { return canopyTiles.size(); }
  // Conservative visibility predicate for the planetary ocean sphere: returns
  // false only when every frustum-intersecting terrain tile outside the survey
  // cutout lies strictly above `seaCeilingM` (with conservative atlas margin)
  // and the camera itself is well above sea level and below orbital altitude.
  bool hasCoastVisible(const RenderFrame &frame, float eyeAlt,
                       float seaCeilingM = 35.f) const {
    if (eyeAlt > 20000.f || eyeAlt < seaCeilingM + 5.f)
      return true;
    if (visibleEntries.empty())
      return true;
    const float cutUV = 15250.f / radius;
    const float tanY = std::tan(frame.fov * .5f), tanX = tanY * frame.aspect;
    const float secX = std::sqrt(1.f + tanX * tanX),
                secY = std::sqrt(1.f + tanY * tanY);
    for (const auto &e : visibleEntries) {
      if (e.face == 2 && e.u > -cutUV && e.u + e.span < cutUV &&
          e.v > -cutUV && e.v + e.span < cutUV)
        continue;
      float chord = float(e.span) * .708f, wide = chord * radius;
      // Reject tiles whose sea-level sphere patch lies outside the camera
      // frustum (Surface::select keeps coarse tiles up to 6.6 km behind the
      // frustum for tall mountain silhouettes, which never applies to sea level).
      Axis d = cubeAxis(e.face, e.u + e.span * .5, e.v + e.span * .5);
      V3 arm = (d * double(radius + seaCeilingM) - frame.eyeD).render();
      float z = dot(arm, frame.forward);
      float oceanEnv = wide + 160.f;
      if (z < -oceanEnv ||
          std::abs(dot(arm, frame.right)) > z * tanX + oceanEnv * secX ||
          std::abs(dot(arm, frame.up)) > z * tanY + oceanEnv * secY)
        continue;
      AtlasBounds ab = queryAtlasBounds(e.face, e.u, e.v, e.span);
      auto hit = heights.find(e.key);
      float leafH = hit != heights.end() ? hit->second : ab.maxH;
      float margin = (ab.minDry > .50f && ab.minH > 140.f)
                         ? 100.f
                         : std::min(800.f, 120.f + wide * .55f);
      float leafMinH = std::min(ab.minH, leafH) - margin;
      if (leafMinH < seaCeilingM)
        return true;
    }
    return false;
  }
  void drawCanopy(const RenderFrame &frame, const SurfaceLighting &light) {
    if (canopyTiles.empty())
      return;
    glBindVertexArray(vao);
    glBindVertexBuffer(1, canopyInstances, 0, sizeof(Instance));
    cache->bind(0);
    glBindTextureUnit(1, cache->canopyTexture());
    bindSeasons();
    Program &skinProg = activeSculptCount > 0 ? canopySkin : canopySkinFast;
    skinProg.use();
    light.forest.bindTiles(skinProg);
    skinProg.set("tileHeight", 0);
    skinProg.set("globeR", radius);
    skinProg.set("meshStep", 2.f / cells);
    skinProg.set("projection", sceneProjection(frame));
    skinProg.set("forwardDir", frame.forward);
    skinProg.set("rightDir", frame.right);
    skinProg.set("upDir", frame.up);
    skinProg.set("sun", frame.sun);
    skinProg.set("sunTint", light.sky.sunTransmittance);
    skinProg.set("rainWetness", light.sky.wetness);
    glBindTextureUnit(2, canopyLightMap);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(sceneDepthFunc(frame));
    glDepthMask(GL_TRUE);
    glEnable(GL_BLEND);
    glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, canopyIndices);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, canopyCommands);
    glBindBuffer(GL_PARAMETER_BUFFER, canopyCount);
    glMultiDrawElementsIndirectCount(GL_TRIANGLES, GL_UNSIGNED_INT, nullptr, 0,
                                     GLsizei(8 * canopyTiles.size()), 0);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, 0);
    glBindBuffer(GL_PARAMETER_BUFFER, 0);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indexBuffer);
    glBindVertexBuffer(1, instanceBuffer, 0, sizeof(Instance));
    glDisable(GL_BLEND);
  }
  void drawDepth(const RenderFrame &frame) {
    if (visibleEntries.empty())
      return;
    std::sort(visibleEntries.begin(), visibleEntries.end(),
              [](const VisibleEntry &a, const VisibleEntry &b) {
                float da = a.inst.centre[0] * a.inst.centre[0] +
                           a.inst.centre[1] * a.inst.centre[1] +
                           a.inst.centre[2] * a.inst.centre[2];
                float db = b.inst.centre[0] * b.inst.centre[0] +
                           b.inst.centre[1] * b.inst.centre[1] +
                           b.inst.centre[2] * b.inst.centre[2];
                return da < db;
              });
    visible.resize(visibleEntries.size());
    for (size_t i = 0; i < visibleEntries.size(); ++i)
      visible[i] = visibleEntries[i].inst;
    Matrix proj = sceneProjection(frame);
    cache->bind(0);
    upload(visible);
    // Depth prepass establishes exact terrain Z (including survey cutout and
    // voxel excavation discards) so opaque props can occlude terrain before
    // the full terrain shader runs with early_fragment_tests and GL_EQUAL.
    bool needDiscard = activeSculptCount > 0;
    if (!needDiscard) {
      const float cutUV = 15120.f / radius;
      for (const auto &inst : visible) {
        if (int(inst.tile[3] + .5f) == 2 &&
            inst.tile[0] < cutUV && inst.tile[0] + inst.tile[2] > -cutUV &&
            inst.tile[1] < cutUV && inst.tile[1] + inst.tile[2] > -cutUV) {
          needDiscard = true;
          break;
        }
      }
    }
    glDisable(GL_CULL_FACE);
    glDisable(GL_BLEND);
    glEnable(GL_DEPTH_TEST);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glDepthMask(GL_TRUE);
    glDepthFunc(sceneDepthFunc(frame));
    Program &dp = needDiscard ? depthPrepass : depthPrepassFast;
    dp.use();
    dp.set("projection", proj);
    dp.set("forwardDir", frame.forward);
    dp.set("rightDir", frame.right);
    dp.set("upDir", frame.up);
    if (needDiscard)
      dp.set("sculptPhase",
             float(std::fmod(.6180339887498949 * double(frame.frameIndex), 1.)));
    glDrawElementsInstanced(GL_TRIANGLES, indexCount, GL_UNSIGNED_INT, nullptr,
                            GLsizei(visible.size()));
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
  }
  void drawColor(const RenderFrame &frame, const SurfaceLighting &light) {
    if (!visibleEntries.empty()) {
      Matrix proj = sceneProjection(frame);
      glBindVertexArray(vao);
      glDisable(GL_CULL_FACE);
      glDisable(GL_BLEND);
      glEnable(GL_DEPTH_TEST);
      glDepthMask(GL_FALSE);
      glDepthFunc(GL_EQUAL);
      float eyeAlt =
          float(std::sqrt(inner(frame.eyeD, frame.eyeD)) - radius);
      uint32_t globalFlags = 0;
      if (light.marine.abyss <= 0.f)
        globalFlags |= kGlobeNoAbyss;
      if (light.marine.abyss <= 0.f && eyeAlt > 50000.f) {
        float minFootprint = 2.f * (eyeAlt - 6500.f) *
                             std::tan(frame.fov * .5f) / 4096.f;
        if (minFootprint > 30.f)
          globalFlags |= kGlobeOrbit;
      }

      bindSeasons();
      cache->bind(0);
      for (int i = 0; i < 2; ++i) {
        glActiveTexture(GL_TEXTURE4 + i);
        glBindTexture(GL_TEXTURE_2D, textures[i == 0 ? 1 : 4]);
      }
      glActiveTexture(GL_TEXTURE14);
      glBindTexture(GL_TEXTURE_2D_ARRAY, textures[0]);
      glBindTextureUnit(6, groundScans);
      glBindTextureUnit(17, litterRelief);
      gateView.bind();

      auto submitRange = [&](Program &prog, GLsizei count, GLuint baseInst) {
        if (count <= 0)
          return;
        prog.use();
        prog.set("projection", proj);
        prog.set("forwardDir", frame.forward);
        prog.set("rightDir", frame.right);
        prog.set("upDir", frame.up);
        // Every drift rate in the sea shader is a whole number of cycles in this.
        prog.set("time", float(std::fmod(frame.time, 1000.)));
        prog.set("eyeAltitude", eyeAlt);
        prog.set("grovePoolRel", (grovePool - frame.eyeD).render());
        light.apply(prog, 9);
        glDrawElementsInstancedBaseInstance(GL_TRIANGLES, indexCount,
                                            GL_UNSIGNED_INT, nullptr, count,
                                            baseInst);
      };

      if (light.marine.abyss > 0.f && eyeAlt < -250.f) {
        bool nearSurvey = false, anyGate = false;
        const float surveyUV = 20000.f / radius;
        const V3 jngAxis = jungleRegion();
        for (const auto &e : visibleEntries) {
          if (e.face == 2 && e.u < surveyUV && e.u + e.span > -surveyUV &&
              e.v < surveyUV && e.v + e.span > -surveyUV)
            nearSurvey = true;
          double uc = e.u + e.span * .5, vc = e.v + e.span * .5;
          if (dot(cubeAxis(e.face, uc, vc).render(), jngAxis) +
                  float(e.span) * .708f >= .985f)
            anyGate = true;
        }
        uint32_t f = kGlobeAbyss | (nearSurvey ? 0u : kGlobeNoSurvey) |
                     (anyGate ? 0u : kGlobeNoGate);
        submitRange(getGlobeProgram(f), GLsizei(visible.size()), 0);
      } else {
        // Group visible land tiles by their exact conservative biome/feature bitmask
        // (up to 8 active buckets per frame) so highland, woodland, riparian, desert,
        // and distant horizon tiles never force foreground tiles onto a heavier shader.
        const float surveyUV = 20000.f / radius;
        const V3 mtnAxis = mountainRegion(), jngAxis = jungleRegion();
        const auto &climateData = seasons.climateData();

        constexpr int maxBuckets = 8;
        struct LandBucket {
          uint32_t flags = 0;
          std::vector<const VisibleEntry *> entries;
        };
        std::array<LandBucket, maxBuckets> buckets{};
        int bucketCount = 0;
        seabedVisible.clear();
        uint32_t seabedFlags = kGlobeNoGate | kGlobeNoSurvey;

        for (const auto &e : visibleEntries) {
          double uc = e.u + e.span * .5, vc = e.v + e.span * .5;
          V3 df = cubeAxis(e.face, uc, vc).render();
          float chord = float(e.span) * .708f, wide = chord * radius;
          bool hasSurvey = e.face == 2 && e.u < surveyUV &&
                           e.u + e.span > -surveyUV && e.v < surveyUV &&
                           e.v + e.span > -surveyUV;
          bool hasHighland = dot(df, mtnAxis) + chord >= .875f;
          bool hasGate = dot(df, jngAxis) + chord >= .9975f;
          AtlasBounds ab = queryAtlasBounds(e.face, e.u, e.v, e.span);
          bool hasDesert = ab.maxDry > .24f;
          bool hasNonDesert = ab.minDry < .81f;
          auto hit = heights.find(e.key);
          float leafH = hit != heights.end() ? hit->second : ab.maxH;
          float margin = std::min(800.f, 120.f + wide * .55f);
          float leafMinH = std::min(ab.minH, leafH) - margin;
          float leafMaxH = std::max(ab.maxH, leafH) + margin;
          bool hasCoast = eyeAlt > 20000.f || leafMinH < 25.f;
          bool hasLand = eyeAlt > 20000.f || leafMaxH >= -25.f;
          bool hasSnow = hasHighland;
          if (!hasSnow && hasLand) {
            int cx0 = int(std::floor((e.u * .5 + .5) * ClimateFloraGrid::side)) - 2;
            int cx1 = int(std::ceil(((e.u + e.span) * .5 + .5) * ClimateFloraGrid::side)) + 2;
            int cy0 = int(std::floor((e.v * .5 + .5) * ClimateFloraGrid::side)) - 2;
            int cy1 = int(std::ceil(((e.v + e.span) * .5 + .5) * ClimateFloraGrid::side)) + 2;
            if (cx0 < 0 || cx1 >= ClimateFloraGrid::side || cy0 < 0 ||
                cy1 >= ClimateFloraGrid::side) {
              for (double su : {e.u, uc, e.u + e.span})
                for (double sv : {e.v, vc, e.v + e.span}) {
                  auto cl = seasons.sample(cubeAxis(e.face, su, sv).render()).climate;
                  float line = 2350.f + std::clamp(cl.tempC * 17.f, -430.f, 450.f) - 1350.f;
                  if (cl.snowpackM >= .003f || leafMaxH > line - 120.f) {
                    hasSnow = true;
                    break;
                  }
                }
            } else {
              float minTemp = 1e9f, maxPack = 0.f;
              for (int cy = cy0; cy <= cy1; ++cy)
                for (int cx = cx0; cx <= cx1; ++cx) {
                  const auto &cl =
                      climateData[(e.face * ClimateFloraGrid::side + cy) *
                                      ClimateFloraGrid::side +
                                  cx];
                  minTemp = std::min(minTemp, cl.tempC);
                  maxPack = std::max(maxPack, cl.snowpackM);
                }
              float line = 2350.f + std::clamp(minTemp * 17.f, -430.f, 450.f) - 1350.f;
              if (maxPack >= .003f || leafMaxH > line - 120.f)
                hasSnow = true;
            }
          }
          if (hasCoast) {
            seabedVisible.push_back(e.inst);
            if (hasGate) seabedFlags &= ~kGlobeNoGate;
            if (hasSurvey) seabedFlags &= ~kGlobeNoSurvey;
          }
          if (!hasLand)
            continue;
          float rangeMargin = std::min(800.f, 16.f + wide * 1.25f);
          bool hasRelief = !(globalFlags & kGlobeOrbit) &&
                           (light.microDetailScale >= .75f) &&
                           (e.range - wide - rangeMargin <= 60.f) &&
                           (hasNonDesert || leafMinH < 15.f || hasSnow);
          bool pureDesert = !hasNonDesert && !hasSnow && !hasCoast &&
                            !hasGate && !hasHighland && !hasSurvey;
          bool hasWoodland = !pureDesert &&
                             (std::abs(df.z) + chord >= .40f || leafMaxH >= 740.f) &&
                             (dot(df, jngAxis) - chord < .975f);
          uint32_t tf = 0;
          if (!hasHighland) tf |= kGlobeNoHighland;
          if (!hasGate) tf |= kGlobeNoGate;
          if (!hasSurvey) tf |= kGlobeNoSurvey;
          if (!hasSnow) tf |= kGlobeNoSnow;
          if (!hasDesert) tf |= kGlobeNoDesert;
          if (!hasRelief) tf |= kGlobeNoRelief;
          if (!hasCoast) tf |= kGlobeNoCoast;
          if (pureDesert) tf |= kGlobePureDesert;
          if (!hasWoodland) tf |= kGlobeNoWoodland;

          int target = -1;
          for (int b = 0; b < bucketCount; ++b) {
            if (buckets[b].flags == tf) {
              target = b;
              break;
            }
          }
          if (target < 0) {
            if (bucketCount < maxBuckets) {
              target = bucketCount++;
              buckets[target].flags = tf;
            } else {
              // Merge into the bucket sharing the most disabled-feature flags.
              int bestScore = -1;
              for (int b = 0; b < bucketCount; ++b) {
                uint32_t common = buckets[b].flags & tf;
                int score = 0;
                for (uint32_t m = common; m; m &= m - 1) ++score;
                if (score > bestScore) {
                  bestScore = score;
                  target = b;
                }
              }
              buckets[target].flags &= tf;
            }
          }
          buckets[target].entries.push_back(&e);
        }

        if (!seabedVisible.empty()) {
          upload(seabedVisible);
          uint32_t sf = kGlobeSeabedPass |
                        (globalFlags & (kGlobeOrbit | kGlobeNoAbyss)) |
                        seabedFlags;
          submitRange(getGlobeProgram(sf), GLsizei(seabedVisible.size()), 0);
        }

        // Pack all active land buckets into one contiguous instance upload.
        visible.clear();
        std::array<GLuint, maxBuckets> baseIdx{};
        for (int b = 0; b < bucketCount; ++b) {
          baseIdx[b] = GLuint(visible.size());
          for (const VisibleEntry *ep : buckets[b].entries)
            visible.push_back(ep->inst);
        }
        upload(visible);
        // Only the land programs with a shore read the high-water lattices.
        for (int b = 0; b < bucketCount; ++b)
          if (!buckets[b].entries.empty() &&
              !(buckets[b].flags & kGlobeNoCoast)) {
            tideHighGrid.update(frame.eyeD);
            break;
          }
        for (int b = 0; b < bucketCount; ++b) {
          if (buckets[b].entries.empty())
            continue;
          uint32_t lf = kGlobeLandPass | (globalFlags & kGlobeOrbit) |
                        buckets[b].flags;
          submitRange(getGlobeProgram(lf), GLsizei(buckets[b].entries.size()),
                      baseIdx[b]);
        }
      }
      glDepthMask(GL_TRUE);
      glDepthFunc(sceneDepthFunc(frame));
    }
    gateView.draw(frame, gate, light);
  }
  void draw(const RenderFrame &frame, const SurfaceLighting &light) {
    drawDepth(frame);
    drawColor(frame, light);
  }
};
} // namespace planet
