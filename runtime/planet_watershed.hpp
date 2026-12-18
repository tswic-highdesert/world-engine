#pragma once
#include "planet_frame.hpp"
#include "planet_surface_shaders.hpp"
#include "world_view.hpp"

namespace planet {
// Lighting libraries pasted ahead of the Brackwater fragment shader.
inline const std::string watershedRiparianPomGLSL = R"GLSL(
uniform float uMicroPom;
uint ripPmHash(uvec2 k) {
  k = (k ^ (k >> 16u)) * 0x7feb352du;
  uint h = k.x ^ (k.y * 0x85ebca6bu + 0x9e3779b9u);
  h ^= h >> 15u; h *= 0x846ca68bu; h ^= h >> 16u;
  return h;
}
vec2 ripPmHash2(ivec2 cell) {
  uint h = ripPmHash(uvec2(cell) ^ uvec2(0x632be59bu, 0x9e3779b9u));
  return vec2(float(h & 1023u), float((h >> 10u) & 1023u)) * (1. / 1023.);
}
float ripPmVal(vec2 p) {
  vec2 fl = floor(p);
  ivec2 i = ivec2(fl);
  vec2 f = p - fl;
  vec2 u = f * f * f * (f * (f * 6. - 15.) + 10.);
  float a = float(ripPmHash(uvec2(i)) & 1023u) * (1. / 1023.);
  float b = float(ripPmHash(uvec2(i + ivec2(1, 0))) & 1023u) * (1. / 1023.);
  float c = float(ripPmHash(uvec2(i + ivec2(0, 1))) & 1023u) * (1. / 1023.);
  float e = float(ripPmHash(uvec2(i + ivec2(1, 1))) & 1023u) * (1. / 1023.);
  return mix(mix(a, b, u.x), mix(c, e, u.x), u.y);
}
vec3 ripPmVoronoi(vec2 p) {
  vec2 fl = floor(p);
  ivec2 base = ivec2(fl);
  vec2 f = p - fl;
  float nearest = 8., runnerUp = 9., hMin = .5;
  vec2 nearV = vec2(0.), nextV = vec2(0.);
  for (int j = -1; j <= 1; ++j) {
    for (int i = -1; i <= 1; ++i) {
      ivec2 k = ivec2(i, j);
      vec2 jh = ripPmHash2(base + k);
      vec2 v = vec2(k) + .12 + .76 * jh - f;
      float dd = dot(v, v);
      if (dd < nearest) {
        runnerUp = nearest; nextV = nearV;
        nearest = dd; nearV = v; hMin = jh.x;
      } else if (dd < runnerUp) {
        runnerUp = dd; nextV = v;
      }
    }
  }
  vec2 axis = nearV - nextV;
  float invL = 1. / max(.001, length(axis));
  return vec3(.5 * (runnerUp - nearest) * invL, sqrt(nearest), hMin);
}
struct RipPmSample {
  float h, ao, meniscus, peb, pebHash, grit;
};
RipPmSample ripPmEval(vec2 posXZ, float footprint, float wetness, bool fullDetail) {
  const mat2 r1M = mat2(.81915, -.57358, .57358, .81915);
  const mat2 r2M = mat2(.42262,  .90631, -.90631, .42262);
  vec2 r1 = r1M * posXZ;
  vec2 r2 = r2M * posXZ;
  float wMid  = 1. - smoothstep(.008, .045, footprint);
  float wFine = 1. - smoothstep(.002, .016, footprint);
  // Sleek wave-washed damp estuarine silt ripples & gentle mud drainage rills.
  float wa = ripPmVal(r1 * 2.2) - .5;
  float wb = ripPmVal(r2 * 5.4 + vec2(7.4, -5.1)) - .5;
  float rill = ripPmVal(vec2(r1.x * 2.8 + .9 * wa, r1.y * 1.4 + .6 * wb));
  float mudUndul = ripPmVal(r2 * 3.4 + vec2(-2.1, 4.7));
  // Two ripple trains of different heading and spacing share the bank. Each
  // patch belongs to one of them, so crests meander, fork where the trains
  // meet and die out on smooth mud instead of running on as parallel bands.
  float bend = .30 * wa + .09 * wb;
  float phA = 6.2831853 * ((r1.y * .86 + r1.x * .51 + bend) * 6.5);
  float phB = 6.2831853 * ((r1.y * .97 - r1.x * .24 - .8 * bend + .11 * wb) * 8.3);
  float train = smoothstep(.32, .68, mudUndul);
  float crest = mix(.5 + .5 * sin(phA + .46 * sin(phA)), .5 + .5 * sin(phB + .46 * sin(phB)), train);
  float packet = smoothstep(.20, .58, rill) * (1. - .55 * smoothstep(.35, .5, train) * (1. - smoothstep(.5, .65, train)));
  float silt = pow(mix(.42, crest, packet), 1.25);
  // Localized recessed wet gravel & river pebble pockets (strictly clustered in hollows, never uniform!).
  float pocket = smoothstep(.52, .86, ripPmVal(r2 * 1.9 + vec2(3.1, -6.2)) + .22 * (1. - silt));
  vec3 pv = ripPmVoronoi((r1 + .012 * vec2(wb, wa)) * 18.);
  float pebMask = smoothstep(.38, .72, pv.z) * pocket;
  float peb = smoothstep(.38, .12, pv.y) * pebMask;
  float pebCrev = (1. - smoothstep(.02, .10, pv.x)) * pebMask;
  float pebFine = fullDetail && wMid > 0. ? smoothstep(.62, .88, ripPmVal(r2 * 52.)) * pocket * wMid : 0.;
  float grit = fullDetail && wFine > 0. ? ripPmVal(r2 * 120.) : .5;
  float h = clamp(.08 + .54 * silt * (.58 + .42 * rill) + .14 * mudUndul +
                  .24 * peb + .06 * pebFine - .10 * pebCrev +
                  .022 * (grit - .5) * wFine, 0., 1.);
  // Glossy surface-tension water meniscus fills the ripple troughs & recessed gravel pockets!
  float waterThresh = mix(.26, .46, clamp(wetness, 0., 1.));
  float men = 1. - smoothstep(waterThresh - .08, waterThresh + .05, h);
  RipPmSample s;
  s.h = h;
  s.ao = clamp(.50 + .54 * h - .22 * pebCrev, .32, 1.08);
  s.meniscus = men;
  s.peb = clamp(peb + .65 * pebFine, 0., 1.);
  s.pebHash = pv.z;
  s.grit = grit;
  return s;
}
void applyRiparianMicroPom(vec2 posXZ, vec3 baseN, vec3 viewLocal, vec3 sunLocalDir,
                           float distM, float footprint, float mask, float wetness,
                           inout vec3 albedo, inout vec3 n, inout float roughness,
                           inout float ao, inout float lit) {
  if (distM >= 6.0 || uMicroPom <= .5 || mask <= .005) return;
  float fade = 1. - smoothstep(3.5, 6.0, distM);
  float nv = max(dot(viewLocal, baseN), 0.);
  float graze = smoothstep(.04, .24, nv);
  float strength = mask * fade * graze;
  if (strength <= .005) return;
  float depth = .021 * strength;
  vec3 travel = -(viewLocal - baseN * nv) * (depth / max(nv, .35));
  vec2 maxDuv = travel.xz;
  int steps = int(mix(8., 4., smoothstep(1.2, 5.5, distM)));
  float lo = 0., hi = 1., hLo = 0., hHi = 0.;
  for (int i = 1; i <= steps; ++i) {
    hi = float(i) / float(steps);
    hHi = ripPmEval(posXZ + hi * maxDuv, footprint, wetness, false).h;
    if (1. - hi <= hHi) break;
    lo = hi; hLo = hHi;
  }
  for (int i = 0; i < 2; ++i) {
    float mid = .5 * (lo + hi);
    float hm = ripPmEval(posXZ + mid * maxDuv, footprint, wetness, false).h;
    if (1. - mid > hm) { lo = mid; hLo = hm; }
    else { hi = mid; hHi = hm; }
  }
  float dLo = (1. - lo) - hLo, dHi = (1. - hi) - hHi;
  float tHit = (dLo > 0. && dHi <= 0.) ? mix(lo, hi, clamp(dLo / max(dLo - dHi, 1e-4), 0., 1.)) : hi;
  tHit = clamp(tHit, 0., 1.);
  vec2 hitXZ = posXZ + tHit * maxDuv;
  RipPmSample hit = ripPmEval(hitXZ, footprint, wetness, true);
  float eps = clamp(footprint * .85, .0010, .011);
  float hX = ripPmEval(hitXZ + vec2(eps, 0.), footprint, wetness, true).h;
  float hY = ripPmEval(hitXZ + vec2(0., eps), footprint, wetness, true).h;
  vec2 grad = vec2(hX - hit.h, hY - hit.h) / eps;
  vec3 pomN = normalize(n - vec3(grad.x, 0., grad.y) * (depth * 1.55));
  // Glossy surface-tension water meniscus flattens normals inside recessed silt hollows.
  if (hit.meniscus > .01)
    pomN = normalize(mix(pomN, baseN, .84 * hit.meniscus * strength));
  n = normalize(mix(n, pomN, strength));
  float nl = dot(baseN, sunLocalDir);
  if (nl > .03 && lit > .005) {
    vec2 sunDuv = (sunLocalDir - baseN * nl).xz * (depth / max(nl, .22));
    float dz = max(.04, (1. - hit.h) * .5);
    float b1 = ripPmEval(hitXZ + sunDuv * .45, footprint, wetness, false).h - (hit.h + dz * .9);
    float b2 = ripPmEval(hitXZ + sunDuv, footprint, wetness, false).h - (hit.h + dz * 2.0);
    float blocker = max(0., max(b1, b2));
    lit *= 1. - .60 * strength * smoothstep(.025, .22, blocker);
  }
  ao *= mix(1., hit.ao, strength * .88);
  vec3 pebTone = mix(vec3(.058, .056, .054), vec3(.24, .19, .135), hit.pebHash);
  albedo = mix(albedo, pebTone * (.84 + .32 * hit.grit), strength * hit.peb * .62);
  albedo *= mix(1., .72, strength * hit.meniscus);
  albedo *= mix(1., .88 + .24 * hit.grit, strength * (1. - hit.meniscus) * .55);
  roughness = mix(roughness, mix(.44, .18, hit.peb), strength * (1. - hit.meniscus) * .72);
  roughness = mix(roughness, .042, strength * hit.meniscus * .94);
}
)GLSL";

inline const std::string watershedLightingGLSL =
    std::string("uniform float rainWetness;\n") + watershedRiparianPomGLSL + gbuffer::outputs + voxelVolumesGLSL + voxelCollarGLSL + orbitalThermalGLSL + shore_tracks::shoreTracksGLSL + pbrGLSL +
    skyProbeGLSL + shadowGLSL + farShadowGLSL + terrainLightGLSL + oceanGLSL +
    planetWaterGLSL + shorelineStageGLSL + surveyedBankGLSL + shorelineMaterialGLSL + voxelSheetGLSL + patchMaterialGLSL;

// The adaptive global mesh leaves an opening on its +Y face for the surveyed
// region. The inner tiles use the original, metre-scale triangulation and cave
// profiles. Both meshes project their samples onto the same radial surface.
class Watershed {
  static constexpr int halfWidth = 15360;
  static_assert(halfWidth % watershed::tileSize == 0);
  watershed::WorldRenderer region{true, watershedLightingGLSL.c_str()};
  Program landDepth{
      watershed::terrainVertexSource(true).c_str(),
      watershed::terrainDepthFragmentSource(
          (std::string(voxelVolumesGLSL) + voxelCollarGLSL).c_str())
          .c_str()};
  Program landSolid{
      watershed::terrainVertexSource(true).c_str(),
      watershed::terrainFragmentSource(true, watershedLightingGLSL.c_str(), true)
          .c_str()};
  Program casters{watershed::terrainVertexSource(true).c_str(),
                  cutCasterFragment.c_str()};
  std::unique_ptr<Program> editedLand, editedSolid, editedDepth, editedCasters;
  bool editing = false;
  Program &landProgram() { return editing ? *editedLand : region.land; }
  Program &solidProgram() { return editing ? *editedSolid : landSolid; }
  Program &depthProgram() { return editing ? *editedDepth : landDepth; }
  Program &casterProgram() { return editing ? *editedCasters : casters; }
  static void configureDepth(Program &depth) {
    depth.use();
    glUniform1i(depth.loc("elevation"), 0);
    glUniform1i(depth.loc("profiles"), 3);
    glUniform1i(depth.loc("rockDetail"), 8);
    depth.set("globeRadius", radius);
    for (unsigned j = 0; j < watershed::caves.size(); ++j)
      depth.set(("galleries[" + std::to_string(j) + "]").c_str(),
                V3{watershed::caves[j].start, watershed::caves[j].length, 0});
  }
  static void configureCasters(Program &casters) {
    casters.use();
    glUniform1i(casters.loc("elevation"), 0);
    glUniform1i(casters.loc("rockDetail"), 8);
    casters.set("globeRadius", radius);
    glUniform1i(casters.loc("kind"), 0);
  }
  struct Tile {
    int x, z;
    V3 low, high;
  };
  struct DrawTile {
    const Tile *tile;
    int lod;
    float d2;
  };
  std::vector<Tile> tiles;
  std::vector<DrawTile> visibleTiles;

public:
  void prepareOutpostPrograms() {
    if (editedLand) return;
    // Keep the original vertex path intact, including gallery and water meshes.
    auto src = watershed::terrainVertexSource(true);
    src.insert(src.find('\n')+1, "#define main surveyVertexMain\n");
    src += "\n#undef main\n";
    src += outpost::effectGLSL;
    src += R"GLSL(
void main() {
  surveyVertexMain();
  if (kind == 0) {
    dvec3 dir = normalize(dvec3(p.x, globeRadius, p.z));
    p.y = float(outpostHeight(dir, double(vertexHeight(p.xz)))) + position.y;
    rel = relativeToPole(p) - cameraFromPole;
    gl_Position = vp * vec4(rel, 1.);
  }
}
)GLSL";
    auto land = buildProgram("survey-outpost-land",
        src, watershed::terrainFragmentSource(true, watershedLightingGLSL.c_str()));
    auto solid = buildProgram("survey-outpost-solid",
        src, watershed::terrainFragmentSource(true, watershedLightingGLSL.c_str(), true));
    auto depth = buildProgram(
        "survey-outpost-depth", src,
        watershed::terrainDepthFragmentSource(
            (std::string(voxelVolumesGLSL) + voxelCollarGLSL).c_str()));
    auto shadow = buildProgram("survey-outpost-shadow", src, std::string(cutCasterFragment));
    region.configureLand(*land);
    region.configureLand(*solid);
    configureDepth(*depth);
    configureCasters(*shadow);
    editedLand = std::move(land);
    editedSolid = std::move(solid);
    editedDepth = std::move(depth);
    editedCasters = std::move(shadow);
  }
  void useOutposts(bool active) { editing = active; }
  void thermalScars(int n) {
    auto &land = landProgram();
    glProgramUniform1i(land.id, land.loc("thermalCount"), n);
    auto &solid = solidProgram();
    glProgramUniform1i(solid.id, solid.loc("thermalCount"), n);
  }
  void shoreTracks(int n) {
    auto &land = landProgram();
    glProgramUniform1i(land.id, land.loc("shoreTrackCount"), n);
    auto &solid = solidProgram();
    glProgramUniform1i(solid.id, solid.loc("shoreTrackCount"), n);
  }
  void sculptVolumes(int camCount, int casterCount = -1,
                     std::array<float, 4> camBounds = {0.f, 0.f, 0.f, 0.f},
                     std::array<float, 4> casterBounds = {0.f, 0.f, 0.f, 0.f}) {
    voxelCount(landProgram(), camCount, camBounds);
    voxelCount(solidProgram(), camCount, camBounds);
    voxelCount(depthProgram(), camCount, camBounds);
    voxelCount(casterProgram(), casterCount >= 0 ? casterCount : camCount,
               casterCount >= 0 ? casterBounds : camBounds);
  }
  Watershed() {
    region.configureLand(landSolid);
    configureDepth(landDepth);
    configureCasters(casters);
    for (const auto &t : region.bounds) {
      if (t.x < -halfWidth || t.x >= halfWidth || t.z < -halfWidth ||
          t.z >= halfWidth)
        continue;
      // Bound the curved tile and its skirt in Cartesian space. The maximum
      // spherical sagitta across one tile is below one metre at this radius.
      V3 low{1e8f, 1e8f, 1e8f}, high{-1e8f, -1e8f, -1e8f};
      for (float h : {t.low - 348, t.high + 24})
        for (int dx : {0, watershed::tileSize})
          for (int dz : {0, watershed::tileSize}) {
            auto q = projectedPoint({float(t.x + dx), h, float(t.z + dz)});
            low = {std::min(low.x, q.x), std::min(low.y, q.y),
                   std::min(low.z, q.z)};
            high = {std::max(high.x, q.x), std::max(high.y, q.y),
                    std::max(high.z, q.z)};
          }
      V3 pad{2, 2, 2};
      tiles.push_back({t.x, t.z, low - pad, high + pad});
    }
  }
  const watershed::Terrain &terrain() const { return region.terrain; }

private:
  // Tiles and their detail level for one eye. The curved tile boxes are
  // tested against a conventional frustum whatever depth mapping is in use.
  template <class Visit>
  void visit(const RenderFrame &frame, const Matrix *frustum, Visit &&each) {
    V3 eye = frame.eye;
    for (const auto &tile : tiles) {
      if (frustum && !visibleBox(*frustum, tile.low - eye, tile.high - eye))
        continue;
      auto nearest = V3{std::clamp(eye.x, tile.low.x, tile.high.x),
                        std::clamp(eye.y, tile.low.y, tile.high.y),
                        std::clamp(eye.z, tile.low.z, tile.high.z)};
      float d2 = dot(eye - nearest, eye - nearest);
      int lod = d2 < 1550.f * 1550     ? 0
                : d2 < 5000.f * 5000   ? 1
                : d2 < 13000.f * 13000 ? 2
                                       : 3;
      each(tile, lod);
    }
  }
  bool inView(const RenderFrame &frame, Matrix &frustum) const {
    V3 eye = frame.eye;
    float distance = std::sqrt(dot(eye, eye));
    // Conservative horizon culling includes the tallest peak and the headwater
    // extensions outside the inner tiles. It also works when inside a cave.
    float base = radius - 500.f;
    float horizon = std::acos(std::min(1.f, base / distance)) +
                    std::acos(base / (radius + 6500.f)) + .060f;
    if (eye.y < distance * std::cos(horizon))
      return false;
    frustum = perspective(frame.fov, frame.aspect, frame.nearZ, frame.farZ) *
              rotation(frame);
    return visibleBox(frustum, V3{-25200, radius - 2500, -25200} - eye,
                      V3{25200, radius + 6500, 25200} - eye);
  }
  static Matrix rotation(const RenderFrame &f) {
    return {{f.right.x, f.up.x, -f.forward.x, 0, f.right.y, f.up.y,
             -f.forward.y, 0, f.right.z, f.up.z, -f.forward.z, 0, 0, 0, 0, 1}};
  }
  // The eye relative to the pole of the patch, without losing the metres of
  // altitude in a float the size of the planet.
  static V3 fromPole(const RenderFrame &frame) {
    return (frame.eyeD - Axis{0, radius, 0}).render();
  }

public:
  // Depth of the surveyed terrain into one shadow cascade.
  void drawCasters(const RenderFrame &frame, const Shadows &shadows,
                   int cascade, const Matrix &lightVP, bool overhead = false) {
    if (frame.eye.y < radius * .9f)
      return;
    auto &casters = casterProgram();
    bool any = false;
    visit(frame, nullptr, [&](const Tile &tile, int lod) {
      V3 centre = (tile.low + tile.high) * .5f - frame.eye,
         half = (tile.high - tile.low) * .5f;
      if (overhead
              ? !visibleBox(lightVP, centre - half, centre + half)
              : !shadows.collects(cascade, centre, std::sqrt(dot(half, half))))
        return;
      if (!any) {
        casters.use();
        casters.set("vp", lightVP);
        casters.set("cameraFromPole", fromPole(frame));
        region.bindTextures();
        any = true;
      }
      casters.set("tile", V3{float(tile.x), float(tile.z),
                             float(region.meshSteps[lod])});
      region.tiles[lod].draw();
    });
  }
  bool drawLand(const RenderFrame &frame, const SurfaceLighting &light) {
    Matrix frustum;
    if (!inView(frame, frustum))
      return false;
    visibleTiles.clear();
    V3 eye = frame.eye;
    for (const auto &tile : tiles) {
      if (!visibleBox(frustum, tile.low - eye, tile.high - eye))
        continue;
      auto nearest = V3{std::clamp(eye.x, tile.low.x, tile.high.x),
                        std::clamp(eye.y, tile.low.y, tile.high.y),
                        std::clamp(eye.z, tile.low.z, tile.high.z)};
      float d2 = dot(eye - nearest, eye - nearest);
      int lod = d2 < 1550.f * 1550     ? 0
                : d2 < 5000.f * 5000   ? 1
                : d2 < 13000.f * 13000 ? 2
                                       : 3;
      visibleTiles.push_back({&tile, lod, d2});
    }
    std::sort(visibleTiles.begin(), visibleTiles.end(),
              [](const DrawTile &a, const DrawTile &b) { return a.d2 < b.d2; });

    Matrix vp = sceneProjection(frame) * rotation(frame);
    V3 pole = fromPole(frame);
    glEnable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    region.bindTextures();

    // Depth prepass establishes exact terrain + gallery Z (including cave mouth
    // and voxel discards) so the full shader runs with early_fragment_tests and
    // zero self-overdraw across overlapping fjord canyon walls.
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glDepthMask(GL_TRUE);
    glDepthFunc(sceneDepthFunc(frame));
    auto &depth = depthProgram();
    depth.use();
    depth.set("vp", vp);
    depth.set("cameraFromPole", pole);
    depth.set("sculptPhase",
              float(std::fmod(.6180339887498949 * double(frame.frameIndex), 1.)));
    glUniform1i(depth.loc("kind"), 0);
    for (const auto &dt : visibleTiles) {
      depth.set("tile", V3{float(dt.tile->x), float(dt.tile->z),
                           float(region.meshSteps[dt.lod])});
      region.tiles[dt.lod].draw();
    }
    glUniform1i(depth.loc("kind"), 2);
    region.cave.draw();

    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_FALSE);
    glDepthFunc(GL_EQUAL);
    auto &solid = solidProgram();
    bindSurface(solid, frame, light, vp, pole);
    glUniform1i(solid.loc("kind"), 0);
    for (const auto &dt : visibleTiles) {
      solid.set("tile", V3{float(dt.tile->x), float(dt.tile->z),
                           float(region.meshSteps[dt.lod])});
      region.tiles[dt.lod].draw();
    }
    glUniform1i(solid.loc("kind"), 2);
    region.cave.draw();
    glDepthMask(GL_TRUE);
    glDepthFunc(sceneDepthFunc(frame));
    return true;
  }
private:
  void bindSurface(Program &land, const RenderFrame &frame,
                   const SurfaceLighting &light, const Matrix &vp,
                   const V3 &pole) {
    land.use();
    land.set("vp", vp);
    land.set("cameraFromPole", pole);
    land.set("globeRadius", radius);
    land.set("patchExtent", float(halfWidth));
    land.set("time", float(std::fmod(frame.time, 4096.)));
    light.apply(land, 10);
    // Local eye is used only for metre-scale spray at the two cataracts.
    double y = std::max(1., frame.eyeD.y);
    land.set("eye", V3{float(radius * frame.eyeD.x / y),
                       float(std::sqrt(inner(frame.eyeD, frame.eyeD)) - radius),
                       float(radius * frame.eyeD.z / y)});
  }
public:
  void drawWater(const RenderFrame &frame, const SurfaceLighting &light,
                 const std::array<GLuint, 2> &opaque) {
    glEnable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    glDepthFunc(sceneDepthFunc(frame));
    region.bindTextures();
    auto &land = landProgram();
    bindSurface(land, frame, light, sceneProjection(frame) * rotation(frame),
                fromPole(frame));
    land.set("waterNear", frame.nearZ);
    glBindTextureUnit(29, opaque[0]);
    glBindTextureUnit(30, opaque[1]);
    glUniform1i(land.loc("kind"), 1);
    region.water.draw();
  }
};

} // namespace planet
