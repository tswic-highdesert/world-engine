#pragma once

// This mode shares the native viewer's GL context, shader compiler, texture
// loader and capture path. Terrain mode loads only its survey, sky and ground
// materials.
#include "asset_paths.hpp"
#include "world_explorer.hpp"
#include "world_shaders.hpp"

namespace watershed {
struct Point {
  V3 pos, detail;
};
struct Surface {
  GLuint vao = 0, vbo = 0, ebo = 0;
  GLsizei count = 0;
  Surface() = default;
  Surface(const Surface &) = delete;
  ~Surface() {
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vbo);
    glDeleteBuffers(1, &ebo);
  }
  void upload(const std::vector<Point> &points,
              const std::vector<unsigned> &indices) {
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, points.size() * sizeof(Point), points.data(),
                 GL_STATIC_DRAW);
    for (unsigned i = 0; i < 2; ++i) {
      glEnableVertexAttribArray(i);
      glVertexAttribPointer(i, 3, GL_FLOAT, GL_FALSE, sizeof(Point),
                            reinterpret_cast<void *>(i * sizeof(V3)));
    }
    glGenBuffers(1, &ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.size() * sizeof(unsigned),
                 indices.data(), GL_STATIC_DRAW);
    count = GLsizei(indices.size());
  }
  void draw() const {
    glBindVertexArray(vao);
    glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_INT, nullptr);
  }
};
inline void quad(std::vector<unsigned> &faces, unsigned a, unsigned b,
                 unsigned c, unsigned d) {
  faces.insert(faces.end(), {a, c, b, b, c, d});
}
constexpr int tileSize = 1536;
inline void grid(Surface &surface, int step) {
  std::vector<Point> pts;
  std::vector<unsigned> idx;
  int n = tileSize / step, row = n + 1;
  for (int z = 0; z <= n; ++z)
    for (int x = 0; x <= n; ++x) {
      pts.push_back({{float(x), 0, float(z)}, {}});
      if (x < n && z < n) {
        unsigned i = z * row + x;
        quad(idx, i, i + 1, i + row, i + row + 1);
      }
    }
  // Downward skirts cover sub-grid height differences at LOD boundaries.
  for (int side = 0; side < 4; ++side) {
    unsigned prev = 0;
    for (int k = 0; k <= n; ++k) {
      unsigned i = side == 0   ? k
                   : side == 1 ? n * row + k
                   : side == 2 ? k * row
                               : k * row + n;
      auto p = pts[i];
      p.pos.y = -320;
      unsigned below = pts.size();
      pts.push_back(p);
      if (k)
        quad(idx, prev, i, below - 1, below);
      prev = i;
    }
  }
  surface.upload(pts, idx);
}
inline void waterMesh(Surface &surface, const Terrain &terrain,
                      bool spherical = false) {
  std::vector<Point> pts;
  std::vector<unsigned> idx;
  auto strip = [&](V3 a, V3 b, float fall, float foam, bool join) {
    unsigned i = pts.size();
    pts.push_back({a, {fall, foam, 1}});
    pts.push_back({b, {fall, foam, 1}});
    if (join)
      quad(idx, i - 2, i - 1, i, i + 1);
  };
  int previousColumns = 0;
  unsigned previousRow = 0;
  // Use narrow strips across each cascade. An uneven rock lip splits the
  // curtain into several veils and the flow rejoins in the pool below.
  for (int z = -extent; z <= extent;) {
    bool cascade =
        std::min(std::abs(z - upperFall), std::abs(z - lowerFall)) <= 384;
    // Wide fjord rows also follow the curvature of the sea surface.
    int columns = cascade ? 160 : (spherical ? 32 : 1);
    float x = riverX(z), left = 1.12f * bankWidth(z, -1) + 72,
          right = 1.12f * bankWidth(z, 1) + 72;
    unsigned row = pts.size();
    for (int j = 0; j <= columns; ++j) {
      float u = float(j) / columns, px = x - left + (left + right) * u;
      float pz = float(z), y = level(z), fall = 0, foam = 0, coverage = 1;
      for (float lip : {upperFall, lowerFall})
        if (std::abs(z - lip) < 384) {
          float d = z - lip;
          float slip = 6 + 9 * noise(px * .057f, lip * .001f);
          // Offset whole cross sections along the lip. Every strand reaches
          // the pool on a shared row, preventing stair steps along its foot.
          pz += lipOffset(lip, px) * (1 - ramp(130, 384, std::abs(d))) +
                slip * ramp(0, 32, d) * (1 - ramp(56, 170, d));
          float plunge = std::clamp((d - 18) / 36, 0.f, 1.f);
          float drop = lip == upperFall ? 192 : 156;
          y = level(pz) +
              drop * (ramp(lip, lip + spacing, pz) - plunge * plunge);
          // Only water that clears the sill can join the airborne sheet.
          float crestZ = lip + lipOffset(lip, px) - 16;
          float feed = ramp(-5, 15, level(lip) - terrain.ground(px, crestZ));
          float lipZone = ramp(-44, -6, d) * (1 - ramp(51, 100, d));
          coverage = 1 - lipZone * (1 - feed);
          fall = ramp(4, 33, d) * (1 - ramp(49, 64, d));
          foam = ramp(38, 54, d) * (1 - ramp(74, 245, d)) *
                 (.76f + .24f * noise(px * .055f, pz * .022f));
          // Negative values carry approaching whitewater, positive values
          // carry spreading foam in the plunge pool.
          foam -= ramp(-155, -35, d) * (1 - ramp(2, 35, d)) * feed;
        }
      pts.push_back({{px, y, pz}, {fall, foam, coverage}});
    }
    if (previousColumns == columns) {
      for (int j = 0; j < columns; ++j)
        quad(idx, previousRow + j, previousRow + j + 1, row + j, row + j + 1);
    } else if (previousColumns > 0) {
      // Join unequal cross-sections in order along the bank. A single fan
      // would leave a kilometre-wide flat chord across the curved estuary.
      int a = 0, b = 0;
      while (a < previousColumns || b < columns) {
        unsigned i = previousRow + a, j = row + b;
        if (b < columns && (a == previousColumns ||
                            (b + 1) * previousColumns <= (a + 1) * columns)) {
          idx.insert(idx.end(), {i, j, j + 1});
          ++b;
        } else {
          idx.insert(idx.end(), {i, j, i + 1});
          ++a;
        }
      }
    }
    previousColumns = columns;
    previousRow = row;
    z += cascade ? 3 : 12;
  }
  for (const auto &s : streams)
    for (int i = 0; i <= int(s.length + 480); i += 12) {
      float d = float(i), x = riverX(s.join) + s.side * d, z = creekZ(s, d),
            y = creekLevel(s, d), w = creekWidth(s, d) * 1.5f;
      strip({x, y, z - w}, {x, y, z + w}, 0, 0, i != 0);
    }
  auto &east = streams[0];
  for (int i = 3192; i <= 10512; i += 12) {
    float d = float(i), x = riverX(east.join) + d;
    float channel = creekZ(east, d), width = creekWidth(east, d);
    float mid = channel + braidOffset(d), w = 1.03f * width;
    // Both arms share the same stage. Clip the braid to the primary strip
    // at their shared row so the two water sheets never fight for depth.
    float join = channel + 1.5f * width, y = creekLevel(east, d);
    strip({x, y, std::max(join, mid - w)}, {x, y, std::max(join, mid + w)},
          0, 0, i != 3192);
  }
  surface.upload(pts, idx);
}
inline void galleriesMesh(Surface &surface) {
  std::vector<Point> pts;
  std::vector<unsigned> idx;
  constexpr unsigned sides = 96;
  for (const auto &cave : caves) {
    unsigned base = pts.size();
    for (int i = 0; i <= Gallery::steps; i++) {
      float z = cave.start + cave.length * i / Gallery::steps;
      auto r = cave.rings[i];
      auto next = cave.rings[std::min(i + 1, Gallery::steps)],
           prev = cave.rings[std::max(0, i - 1)];
      for (unsigned j = 0; j < sides; j++) {
        float a = j * (6.2831853f / sides), cs = std::cos(a), sn = std::sin(a);
        V3 along = {next.x - prev.x + (next.rx - prev.rx) * cs,
                    next.y - prev.y + (next.ry - prev.ry) * sn,
                    cave.length / Gallery::steps *
                        (i == 0 || i == Gallery::steps ? 1 : 2)};
        float t = float(i) / Gallery::steps, radius = Gallery::section(a, t);
        float da =
            (Gallery::section(a + .005f, t) - Gallery::section(a - .005f, t)) /
            .01f;
        V3 normal = unit(cross(along, {r.rx * (da * cs - radius * sn),
                                       r.ry * (da * sn + radius * cs), 0}));
        pts.push_back(
            {{r.x + r.rx * cs * radius, r.y + r.ry * sn * radius, z}, normal});
        if (i < Gallery::steps) {
          unsigned b = base + i * sides, k = (j + 1) % sides;
          quad(idx, b + j, b + k, b + sides + j, b + sides + k);
        }
      }
    }
  }
  surface.upload(pts, idx);
}
struct WorldRenderer {
  Terrain terrain;
  Program land;
  std::unique_ptr<Program> sky;
  static constexpr int meshSteps[] = {6, 24, 48, 96};
  Surface tiles[4], water, cave;
  GLuint textures[10]{};
  struct Tile {
    int x, z;
    float low, high;
  };
  std::vector<Tile> bounds;
  explicit WorldRenderer(bool spherical = false,
                         const char *boundaryMaterial = "")
      : land(terrainVertexSource(spherical).c_str(),
             terrainFragmentSource(spherical, boundaryMaterial).c_str()) {
    if (!spherical)
      sky = std::make_unique<Program>(skyVertex, skyFragment.c_str());
    fs::path dir = WORLD_DATA_DIR;
    massif::load(dir / "teton_relief/relief.pgm");
    terrain.bake();
    for (int i = 0; i < 4; ++i)
      grid(tiles[i], meshSteps[i]);
    waterMesh(water, terrain, spherical);
    galleriesMesh(cave);
    for (int z = 0; z < cells; z += 64)
      for (int x = 0; x < cells; x += 64) {
        float low = 1e5f, high = -1e5f;
        for (int j = z; j <= z + 64; ++j)
          for (int i = x; i <= x + 64; ++i) {
            float h = terrain.heights[j * (cells + 1) + i];
            low = std::min(low, h);
            high = std::max(high, h);
          }
        bounds.push_back(
            {x * spacing - extent, z * spacing - extent, low, high});
      }
    glGenTextures(1, &textures[0]);
    glBindTexture(GL_TEXTURE_2D, textures[0]);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, cells + 1, cells + 1, 0, GL_RED,
                 GL_FLOAT, terrain.heights.data());
    linearClamp();
    textures[1] = texture(dir / "rock_face_03/albedo.png");
    if (!spherical)
      textures[2] = texture(dir / "quarry_sky/sky.png");
    std::vector<Gallery::Ring> rings;
    for (auto &c : caves)
      rings.insert(rings.end(), c.rings.begin(), c.rings.end());
    glGenTextures(1, &textures[3]);
    glBindTexture(GL_TEXTURE_2D, textures[3]);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, Gallery::steps + 1, caves.size(),
                 0, GL_RGBA, GL_FLOAT, rings.data());
    linearClamp();
    textures[4] = texture(dir / "rock_face_03/normal.png");
    glGenTextures(1, &textures[5]);
    glBindTexture(GL_TEXTURE_2D, textures[5]);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    std::vector<uint8_t> deposits(4 * terrain.heights.size());
    for (size_t k = 0; k < terrain.heights.size(); ++k) {
      deposits[4 * k] = terrain.runoff[k];
      deposits[4 * k + 1] = terrain.ice[k];
      deposits[4 * k + 3] = terrain.snow[k];
      deposits[4 * k + 2] = terrain.shore[k];
    }
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, cells + 1, cells + 1, 0, GL_RGBA,
                 GL_UNSIGNED_BYTE, deposits.data());
    linearClamp();
    if (spherical) {
      // Diffuse skylight travels in from exposed sections and dies away along
      // the galleries. Measure arc distance, so bends and chambers retain
      // their own daylight falloff independently of the depth of the roof.
      std::vector<float> aperture;
      for (const auto &c : caves) {
        std::array<float, Gallery::steps + 1> light{}, transmit{};
        for (int j = 0; j <= Gallery::steps; ++j) {
          V3 p = c.center(float(j) / Gallery::steps);
          auto r = c.rings[j];
          light[j] =
              ramp(-.25f * r.ry, 1.3f * r.ry, p.y - terrain.ground(p.x, p.z));
          if (j) {
            auto arm = p - c.center(float(j - 1) / Gallery::steps);
            transmit[j] = std::exp(-std::sqrt(dot(arm, arm)) / (1.14f * r.ry));
            light[j] = std::max(light[j], light[j - 1] * transmit[j]);
          }
        }
        for (int j = Gallery::steps - 1; j >= 0; --j)
          light[j] = std::max(light[j], light[j + 1] * transmit[j + 1]);
        aperture.insert(aperture.end(), light.begin(), light.end());
      }
      glGenTextures(1, &textures[9]);
      glBindTexture(GL_TEXTURE_2D, textures[9]);
      glTexImage2D(GL_TEXTURE_2D, 0, GL_R16F, Gallery::steps + 1, caves.size(),
                   0, GL_RED, GL_FLOAT, aperture.data());
      linearClamp();
    }
    textures[6] = texture(dir / "watershed_cliff/cliff.png");
    textures[7] = texture(dir / "watershed_cliff/relief.png", true);
    glGenTextures(1, &textures[8]);
    glBindTexture(GL_TEXTURE_2D, textures[8]);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R32F, RockDetail::side, RockDetail::side,
                 0, GL_RED, GL_FLOAT, terrain.detail.texels.data());
    for (auto param : {GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER})
      glTexParameteri(GL_TEXTURE_2D, param, GL_LINEAR);
    bindTextures();
    if (sky) {
      sky->use();
      glUniform1i(sky->loc("panorama"), 2);
      glUniform1i(sky->loc("elevation"), 0);
    }
    configureLand(land);
  }
  static void configureLand(Program &land) {
    land.use();
    int i = 0;
    for (auto sampler :
         {"elevation", "stone", "panorama", "profiles", "stoneNormal", "runoff",
          "cliffColor", "cliffRelief", "rockDetail", "galleryDaylight"})
      glUniform1i(land.loc(sampler), i++);
    land.set("plumes[0]", V3{riverX(upperFall), level(upperFall + 60), upperFall});
    land.set("plumes[1]", V3{riverX(lowerFall), level(lowerFall + 60), lowerFall});
    for (unsigned j = 0; j < caves.size(); ++j)
      land.set(("galleries[" + std::to_string(j) + "]").c_str(),
               V3{caves[j].start, caves[j].length, 0});
  }
  void bindTextures() const {
    for (int i = 0; i < 10; ++i) {
      glActiveTexture(GL_TEXTURE0 + i);
      glBindTexture(GL_TEXTURE_2D, textures[i]);
    }
  }
  ~WorldRenderer() { glDeleteTextures(10, textures); }
  static void linearClamp() {
    for (auto p : {GL_TEXTURE_MIN_FILTER, GL_TEXTURE_MAG_FILTER})
      glTexParameteri(GL_TEXTURE_2D, p, GL_LINEAR);
    for (auto p : {GL_TEXTURE_WRAP_S, GL_TEXTURE_WRAP_T})
      glTexParameteri(GL_TEXTURE_2D, p, GL_CLAMP_TO_EDGE);
  }
  void draw(const Explorer &cam, int w, int h, float time) {
    float aspect = float(w) / h, fov = 1.00f;
    auto forward = cam.forward(), right = unit(cross(forward, {0, 1, 0})),
         up = cross(right, forward);
    glViewport(0, 0, w, h);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_DEPTH_TEST);
    Matrix proj = perspective(fov, aspect, .65f, 84000.f);
    auto vp = proj * basis(cam.eye, cam.eye + forward);
    land.use();
    land.set("vp", vp);
    land.set("eye", cam.eye);
    land.set("time", time);
    glUniform1i(land.loc("kind"), 0);
    for (auto t : bounds) {
      float x = t.x, z = t.z;
      if (!visibleBox(vp, {x, t.low - 340, z},
                      {x + tileSize, t.high + 20, z + tileSize}))
        continue;
      float dx = cam.eye.x - std::clamp(cam.eye.x, x, x + tileSize),
            dz = cam.eye.z - std::clamp(cam.eye.z, z, z + tileSize),
            dist2 = dx * dx + dz * dz;
      int lod = dist2 < 1550.f * 1550     ? 0
                : dist2 < 5000.f * 5000   ? 1
                : dist2 < 13000.f * 13000 ? 2
                                          : 3;
      land.set("tile", V3{x, z, float(meshSteps[lod])});
      tiles[lod].draw();
    }
    glUniform1i(land.loc("kind"), 2);
    cave.draw();
    glUniform1i(land.loc("kind"), 1);
    water.draw();
    // Integrate the sky only in pixels still open after drawing the terrain.
    glDepthFunc(GL_LEQUAL);
    sky->use();
    sky->set("eye", cam.eye);
    sky->set("time", time);
    sky->set("forwardDir", forward);
    sky->set("rightDir", right * (aspect * std::tan(fov * .5f)));
    sky->set("upDir", up * std::tan(fov * .5f));
    glBindVertexArray(tiles[0].vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glDepthFunc(GL_LESS);
  }
};
inline int explore(Options o, Display &display) {
  WorldRenderer scene;
  auto sites = viewpoints(scene.terrain);
  Explorer camera;
  int current = 0;
  auto visit = [&](int i) {
    current = i;
    camera.visit(sites[i]);
    std::string title = std::string(sites[i].name) +
                        "  |  WASD move   Drag look   Q/E height  "
                        " Shift fast   Ctrl slow   1–9 regions";
    SDL_SetWindowTitle(display.win, title.c_str());
  };
  for (unsigned i = 0; i < sites.size(); ++i)
    if (o.shot == sites[i].shot)
      visit(i);
  if (!o.capture.empty())
    fs::create_directories(o.capture);
  Uint64 last = SDL_GetTicksNS();
  float time = o.start;
  int frame = 0;
  while (true) {
    SDL_Event ev;
    while (SDL_PollEvent(&ev)) {
      if (ev.type == SDL_EVENT_QUIT ||
          (ev.type == SDL_EVENT_KEY_DOWN && ev.key.key == SDLK_ESCAPE))
        return 0;
      if (ev.type == SDL_EVENT_KEY_DOWN && ev.key.key >= SDLK_1 &&
          ev.key.key <= SDLK_9)
        visit(ev.key.key - SDLK_1);
      if (ev.type == SDL_EVENT_KEY_DOWN && ev.key.key == SDLK_R)
        visit(current);
      if (ev.type == SDL_EVENT_MOUSE_MOTION &&
          (ev.motion.state & SDL_BUTTON_LMASK)) {
        camera.yaw -= ev.motion.xrel * .003f;
        camera.pitch =
            std::clamp(camera.pitch - ev.motion.yrel * .003f, -1.54f, 1.54f);
      }
    }
    Uint64 now = SDL_GetTicksNS();
    float dt = std::min(.1f, float(now - last) * 1e-9f);
    last = now;
    if (o.capture.empty()) {
      auto k = SDL_GetKeyboardState(nullptr);
      V3 forward = camera.forward(), right = unit(cross(forward, {0, 1, 0}));
      V3 move = forward * float(k[SDL_SCANCODE_W] - k[SDL_SCANCODE_S]) +
                right * float(k[SDL_SCANCODE_D] - k[SDL_SCANCODE_A]) +
                V3{0, float(k[SDL_SCANCODE_E] - k[SDL_SCANCODE_Q]), 0};
      float speed = k[SDL_SCANCODE_LCTRL]    ? 14
                    : k[SDL_SCANCODE_LSHIFT] ? 1800
                                             : 175;
      camera.move(unit(move) * (speed * dt), scene.terrain);
      time += dt;
    } else
      time = o.start + float(frame) / o.fps;
    int w, h;
    SDL_GetWindowSizeInPixels(display.win, &w, &h);
    if (w <= 0 || h <= 0) {
      SDL_Delay(20);
      continue;
    }
    scene.draw(camera, w, h, time);
    if (!o.capture.empty())
      capturePng(o.capture, frame, w, h);
    SDL_GL_SwapWindow(display.win);
    if (!o.capture.empty() && ++frame >= o.frames)
      return 0;
  }
}
} // namespace watershed
