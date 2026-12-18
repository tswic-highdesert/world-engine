#pragma once
#include "scout_camera.hpp"
#include <GL/glew.h>
#include <cstddef>
#include <cstdio>
#include <stdexcept>
#include <string_view>

namespace orbital_scout {

struct ScoutHudInput {
  CameraMode cameraMode = CameraMode::Chase;
  float stickX = 0, stickY = 0; // Normalized, positive right/up.
  float speedLimiter = .65f;    // Normalized ScoutInput limiter setting.
  float waterDepth = 0; // PlanetEnvironmentSample at the landing footprint.
  double time = 0;      // Simulation seconds for the thermal warning.
};

class ScoutHudRenderer {
  struct Point {
    float x, y;
  };
  struct Color {
    float r, g, b, a;
  };
  struct Ink {
    Point p;
    Color c;
    float edge;
  };
  struct Box {
    float x, y, w, h;
  };
  static constexpr Color teal{.30f, .94f, .85f, .96f},
      bone{.91f, .91f, .81f, .89f}, amber{1, .66f, .24f, .98f},
      gold{.92f, .76f, .42f, .94f}, dim{.57f, .73f, .70f, .78f},
      glass{.018f, .046f, .050f, .78f};
  static Color fade(Color c, float factor) {
    c.a *= factor;
    return c;
  }
  static float sat(float v) { return std::clamp(v, 0.f, 1.f); }
  static constexpr float rad = float(planet::pi / 180.);
  std::vector<Ink> ink;
  std::vector<Box> labels;
  GLuint program = 0, vao = 0, buffer = 0;
  bool struts = true;
  float w = 960, h = 540, cx = 480, cy = 270, focal = 400, pixel = 1;

  // A single draw renders solid glyph cells, panels and antialiased strokes.
  static GLuint shader(GLenum type, const char *source) {
    GLuint id = glCreateShader(type);
    glShaderSource(id, 1, &source, nullptr);
    glCompileShader(id);
    GLint ok = 0;
    glGetShaderiv(id, GL_COMPILE_STATUS, &ok);
    if (!ok) {
      char log[2048]{};
      glGetShaderInfoLog(id, sizeof(log), nullptr, log);
      glDeleteShader(id);
      throw std::runtime_error(std::string("Scout HUD shader: ") + log);
    }
    return id;
  }
  void initialize() {
    static constexpr char vertex[] = R"(#version 460 core
layout(location=0) in vec2 point;
layout(location=1) in vec4 color;
layout(location=2) in float edge;
layout(location=0) uniform vec2 size;
out vec4 tint;
noperspective out float distanceToEdge;
void main(){
  gl_Position=vec4(point/size*vec2(2.,-2.)+vec2(-1.,1.),0.,1.);
  tint=color;
  distanceToEdge=edge;
})";
    static constexpr char fragment[] = R"(#version 460 core
in vec4 tint;
noperspective in float distanceToEdge;
layout(location=0) out vec4 color;
void main(){color=vec4(tint.rgb,tint.a*clamp(1.5-abs(distanceToEdge),0.,1.));})";
    GLuint vs = shader(GL_VERTEX_SHADER, vertex), fs = 0, linked = 0;
    try {
      fs = shader(GL_FRAGMENT_SHADER, fragment);
      linked = glCreateProgram();
      glAttachShader(linked, vs);
      glAttachShader(linked, fs);
      glLinkProgram(linked);
      GLint ok = 0;
      glGetProgramiv(linked, GL_LINK_STATUS, &ok);
      if (!ok) {
        char log[2048]{};
        glGetProgramInfoLog(linked, sizeof(log), nullptr, log);
        throw std::runtime_error(std::string("Scout HUD link: ") + log);
      }
    } catch (...) {
      glDeleteShader(vs);
      if (fs)
        glDeleteShader(fs);
      if (linked)
        glDeleteProgram(linked);
      throw;
    }
    glDeleteShader(vs);
    glDeleteShader(fs);
    program = linked;
    glCreateVertexArrays(1, &vao);
    glCreateBuffers(1, &buffer);
    glVertexArrayVertexBuffer(vao, 0, buffer, 0, sizeof(Ink));
    for (GLuint i = 0; i < 3; ++i) {
      glEnableVertexArrayAttrib(vao, i);
      glVertexArrayAttribBinding(vao, i, 0);
    }
    glVertexArrayAttribFormat(vao, 0, 2, GL_FLOAT, GL_FALSE, offsetof(Ink, p));
    glVertexArrayAttribFormat(vao, 1, 4, GL_FLOAT, GL_FALSE, offsetof(Ink, c));
    glVertexArrayAttribFormat(vao, 2, 1, GL_FLOAT, GL_FALSE,
                              offsetof(Ink, edge));
  }

  void quad(Point a, Point b, Point c, Point d, Color col, float top = 0,
            float bottom = 0) {
    ink.insert(ink.end(), {{a, col, top},
                           {b, col, top},
                           {c, col, bottom},
                           {a, col, top},
                           {c, col, bottom},
                           {d, col, bottom}});
  }
  void rect(float x, float y, float width, float height, Color c) {
    quad({x, y}, {x + width, y}, {x + width, y + height}, {x, y + height}, c);
  }
  void line(float x, float y, float xx, float yy, Color c,
            float width = 1.25f) {
    float dx = xx - x, dy = yy - y, len = std::hypot(dx, dy);
    if (len < .001f)
      return;
    // A one-pixel feather on each side, independent of framebuffer DPI.
    float nx = -dy / len, ny = dx / len;
    float half = width * .5f, core = std::max(0.f, half - .5f * pixel),
          outer = half + .5f * pixel;
    auto strip = [&](float a, float b, float ea, float eb) {
      quad({x + nx * a, y + ny * a}, {xx + nx * a, yy + ny * a},
           {xx + nx * b, yy + ny * b}, {x + nx * b, y + ny * b}, c, ea, eb);
    };
    strip(-outer, -core, 1.5f, .5f);
    if (core > 0)
      strip(-core, core, 0, 0);
    strip(core, outer, .5f, 1.5f);
  }
  void ring(float x, float y, float radius, Color c) {
    float px = x + radius, py = y;
    for (int i = 1; i <= 32; ++i) {
      const float a = i * float(2 * planet::pi / 32),
                  nx = x + radius * std::cos(a), ny = y + radius * std::sin(a);
      line(px, py, nx, ny, c);
      px = nx;
      py = ny;
    }
  }

  // Five columns per glyph, low bit at the top. Adjacent lit cells in a
  // column share a quad. Align cell boundaries to the physical pixel grid.
  static const unsigned char *glyph(char ch) {
    static constexpr unsigned char alphabet[][5] = {
        {126, 9, 9, 9, 126},   {127, 73, 73, 73, 54},  {62, 65, 65, 65, 34},
        {127, 65, 65, 34, 28}, {127, 73, 73, 73, 65},  {127, 9, 9, 9, 1},
        {62, 65, 73, 73, 122}, {127, 8, 8, 8, 127},    {0, 65, 127, 65, 0},
        {32, 64, 65, 63, 1},   {127, 8, 20, 34, 65},   {127, 64, 64, 64, 64},
        {127, 2, 12, 2, 127},  {127, 4, 8, 16, 127},   {62, 65, 65, 65, 62},
        {127, 9, 9, 9, 6},     {62, 65, 81, 33, 94},   {127, 9, 25, 41, 70},
        {38, 73, 73, 73, 50},  {1, 1, 127, 1, 1},      {63, 64, 64, 64, 63},
        {31, 32, 64, 32, 31},  {127, 32, 24, 32, 127}, {99, 20, 8, 20, 99},
        {3, 4, 120, 4, 3},     {97, 81, 73, 69, 67}};
    static constexpr unsigned char digits[][5] = {
        {62, 81, 73, 69, 62}, {0, 66, 127, 64, 0},   {66, 97, 81, 73, 70},
        {33, 65, 69, 75, 49}, {24, 20, 18, 127, 16}, {39, 69, 69, 69, 57},
        {60, 74, 73, 73, 48}, {1, 113, 9, 5, 3},     {54, 73, 73, 73, 54},
        {6, 73, 73, 41, 30}};
    static constexpr unsigned char signs[][5] = {
        {8, 8, 62, 8, 8},  {8, 8, 8, 8, 8},  {0, 0, 96, 0, 0},
        {32, 16, 8, 4, 2}, {0, 0, 54, 0, 0}, {99, 19, 8, 100, 99},
        {0, 0, 0, 0, 0}};
    if (ch >= 'a' && ch <= 'z')
      ch = char(ch - 'a' + 'A');
    if (ch >= 'A' && ch <= 'Z')
      return alphabet[ch - 'A'];
    if (ch >= '0' && ch <= '9')
      return digits[ch - '0'];
    auto i = std::string_view("+-./:%").find(ch);
    return signs[i == std::string_view::npos ? 6 : i];
  }
  static float textWidth(std::string_view s, float cell) {
    return s.empty() ? 0 : (6 * s.size() - 1) * cell;
  }
  void text(float x, float y, std::string_view s, float cell, Color col) {
    auto snap = [&](float v) { return std::round(v / pixel) * pixel; };
    for (char ch : s) {
      const auto *g = glyph(ch);
      for (int i = 0; i < 5; ++i) {
        for (int j = 0; j < 7;) {
          if (!(g[i] & (1 << j))) {
            ++j;
            continue;
          }
          int start = j;
          while (j < 7 && (g[i] & (1 << j)))
            ++j;
          float l = snap(x + i * cell), r = snap(x + (i + 1) * cell);
          float t = snap(y + start * cell), b = snap(y + j * cell);
          rect(l, t, r - l, b - t, col);
        }
      }
      x += 6 * cell;
    }
  }
  void centered(float x, float y, std::string_view s, float cell, Color c) {
    text(x - .5f * textWidth(s, cell), y, s, cell, c);
  }
  static std::string number(double n, int digits = 0) {
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%.*f", digits, n);
    return buf;
  }
  static std::string distance(float m) {
    return m >= 1000 ? number(m * .001, 1) + " KM" : number(m) + " M";
  }
  void bar(float x, float y, float width, float amount, Color color) {
    rect(x, y, width, 3, fade(dim, .32f));
    rect(x, y, width * sat(amount), 3, color);
  }
  static const char *regime(FlightRegime r) {
    switch (r) {
    case FlightRegime::Docked:
      return "DOCKED";
    case FlightRegime::Orbital:
      return "ORBIT";
    case FlightRegime::Reentry:
      return "REENTRY";
    case FlightRegime::Atmospheric:
      return "ATMO";
    case FlightRegime::HoverVTOL:
      return "VTOL";
    case FlightRegime::Landed:
      return "LANDED";
    }
    return "";
  }

  Point bearing(V3 direction, const CameraPose &p) const {
    return {dot(direction, p.right), -dot(direction, p.up)};
  }
  bool project(V3 direction, const CameraPose &p, Point &at) const {
    const float depth = dot(direction, p.forward);
    if (depth <= .00001f)
      return false;
    const Point b = bearing(direction, p);
    at = {cx + focal * b.x / depth, cy + focal * b.y / depth};
    return at.x >= 9 && at.x < w - 9 && at.y >= 9 && at.y < h - 9;
  }
  void ladder(const ScoutTelemetry &t, const CameraPose &p) {
    float visible = sat((60000 - t.altitudeASL) / 18000);
    if (visible <= 0)
      return;
    Color col = fade(bone, .68f * visible * visible * (3 - 2 * visible));
    V3 radial = planet::normalized(t.position).render();
    // In eye space, equal-elevation ticks lie along the screen tangent to
    // the projected radial. Use tan(delta) for exact centreline projection.
    float sx = dot(radial, p.right), sy = -dot(radial, p.up),
          len = std::hypot(sx, sy);
    if (len < .0001f) {
      sx = 0;
      sy = -1;
    } else {
      sx /= len;
      sy /= len;
    }
    float pitch =
        std::asin(std::clamp(dot(radial, p.forward), -1.f, 1.f)) / rad;
    for (int tilt = -90; tilt <= 90; tilt += 5) {
      if (std::abs(tilt - pitch) > 24)
        continue;
      float d = focal * std::tan((tilt - pitch) * rad);
      if (std::abs(d) > h * .245f)
        continue;
      Point origin{cx + sx * d, cy + sy * d};
      float extent = tilt == 0 ? 69 : tilt % 10 == 0 ? 41 : 24;
      for (int side : {-1, 1}) {
        auto pos = [&](float along, float rise) {
          return Point{origin.x + side * (-sy) * along + sx * rise,
                       origin.y + side * sx * along + sy * rise};
        };
        auto tick = [&](float a, float b) {
          Point l = pos(a, 0), r = pos(b, 0);
          line(l.x, l.y, r.x, r.y, col);
        };
        if (tilt < 0) {
          tick(11, extent * .6f);
          tick(extent * .73f, extent);
        } else
          tick(11, extent);
        Point end = pos(extent, 0), hook = pos(extent, tilt < 0 ? 3.f : -3.f);
        line(end.x, end.y, hook.x, hook.y, col);
        if (side == 1 && tilt % 10 == 0) {
          Point label = pos(extent + 13, 0);
          centered(label.x, label.y - 3, number(tilt), 1, col);
        }
      }
    }
  }
  void flightSymbols(const ScoutTelemetry &t, const CameraPose &p,
                     const ScoutHudInput &in) {
    Point a{};
    if (project(t.orientation.forward().render(), p, a)) {
      line(a.x - 13, a.y, a.x - 5, a.y, teal, 1.8f);
      line(a.x + 5, a.y, a.x + 13, a.y, teal, 1.8f);
      line(a.x - 4, a.y + 1, a.x, a.y + 4, teal);
      line(a.x, a.y + 4, a.x + 4, a.y + 1, teal);
    }
    if (std::hypot(in.stickX, in.stickY) > .025f) {
      float x = cx + std::clamp(in.stickX, -1.f, 1.f) * 57,
            y = cy - std::clamp(in.stickY, -1.f, 1.f) * 57;
      ring(x, y, 3, teal);
    }
    if (planet::inner(t.velocity, t.velocity) < .25)
      return;
    V3 v = planet::normalized(t.velocity).render();
    for (int sign : {1, -1}) {
      if (!project(v * float(sign), p, a))
        continue;
      Color col = sign > 0 ? teal : amber;
      ring(a.x, a.y, 7, col);
      if (sign > 0) {
        line(a.x, a.y - 7, a.x, a.y - 14, col);
        for (int s : {-1, 1})
          line(a.x + s * 7, a.y, a.x + s * 15, a.y, col);
      } else {
        for (int s : {-1, 1})
          line(a.x - 5, a.y + s * 5, a.x + 5, a.y - s * 5, col);
      }
    }
  }

  void tape(float spine, int side, float value, float interval) {
    float top = cy - 62, bottom = cy + 62;
    line(spine, top, spine, bottom, fade(bone, .60f));
    float base = std::floor(value / interval);
    for (int offset = -4; offset <= 4; ++offset) {
      float n = base + offset, y = cy + (value / interval - n) * 16;
      if (y < top || y > bottom || n < 0)
        continue;
      bool major = std::fmod(n, 2.f) == 0;
      float x = spine + side * (major ? 9 : 5);
      line(spine, y, x, y, fade(bone, major ? .85f : .55f));
      if (major && std::abs(y - cy) > 10) {
        auto s = number(n * interval, interval < 1.f ? 1 : 0);
        text(side > 0 ? x + 4 : x - 4 - textWidth(s, 1), y - 3, s, 1, dim);
      }
    }
    line(spine - side * 5, cy - 3, spine, cy, teal);
    line(spine, cy, spine - side * 5, cy + 3, teal);
  }
  void instruments(const ScoutTelemetry &t, const ScoutHudInput &in) {
    const float spread = std::min(cx - 164, 228.f), left = cx - spread,
                right = cx + spread;
    const float x = left - 149, y = cy - 70, rx = right + 54;
    const bool low = t.altitudeAGL < 5000, fast = t.speed >= 1000;
    const float alt = low ? t.altitudeAGL : t.altitudeASL * .001f;
    tape(left, -1, fast ? t.speed * .001f : t.speed,
         fast ? .25f : t.speed < 180 ? 10.f : 50.f);
    tape(right, 1, alt, low ? (alt < 150 ? 10 : alt < 1000 ? 50 : 250) : 5);
    rect(x - 6, y - 5, 91, 149, fade(glass, .70f));
    rect(rx - 6, y - 5, 103, 149, fade(glass, .70f));
    text(x, y, "SPEED", 1.25f, dim);
    text(x, y + 15,
         t.speed < 1000 ? number(t.speed) : number(t.speed * .001, 2), 2.6f,
         teal);
    text(x, y + 39, t.speed < 1000 ? "M/S" : "KM/S", 1.25f, bone);
    if (t.airDensity > .0001f)
      text(x, y + 55, "MACH " + number(t.machNumber, 2), 1.15f, bone);
    text(x, y + 76, t.coupled ? "CPL" : "DECPL", 1.3f,
         t.coupled ? teal : amber);
    text(x, y + 94, "LIM " + number(100 * sat(in.speedLimiter)) + "%", 1.1f,
         dim);
    bar(x, y + 106, 76, in.speedLimiter, dim);
    float caret = x + 76 * sat(in.speedLimiter);
    line(caret - 3, y + 113, caret, y + 109, teal);
    line(caret, y + 109, caret + 3, y + 113, teal);
    text(x, y + 122, "BOOST", 1.1f, bone);
    bar(x, y + 135, 76, t.boostFuel, t.boostActive ? amber : teal);

    text(rx, y, low ? "ALT / AGL" : "ALT / ASL", 1.25f, dim);
    text(rx, y + 15, number(alt, low ? 0 : 1), 2.6f, teal);
    text(rx, y + 39, low ? "M" : "KM", 1.25f, bone);
    const float arrowY = y + 60, d = t.verticalSpeed >= 0 ? -1.f : 1.f;
    line(rx + 3, arrowY - 4 * d, rx + 3, arrowY + 4 * d, bone);
    line(rx, arrowY + d, rx + 3, arrowY + 4 * d, bone);
    line(rx + 3, arrowY + 4 * d, rx + 6, arrowY + d, bone);
    text(rx + 11, y + 56, number(std::abs(t.verticalSpeed)) + " M/S", 1.15f,
         bone);
    text(rx, y + 82, "AIR " + number(100 * sat(t.airDensity)) + "%", 1.1f, dim);
    bar(rx, y + 95, 84, t.airDensity, teal);
    float heat = std::max(t.hullTemp, t.reentryHeat);
    float flash = .5f + .5f * float(std::sin(in.time * 7));
    Color thermal =
        heat > .64f ? Color{1, .25f + .39f * flash, .15f, .95f} : amber;
    text(rx, y + 119, "HEAT " + number(sat(heat) * 100) + "%", 1.1f, thermal);
    bar(rx, y + 133, 84, heat, thermal);
    labels.push_back({x - 6, y - 5, left - x + 12, 149});
    labels.push_back({right - 6, y - 5, rx - right + 103, 149});
  }

  void landing(const ScoutTelemetry &t, const ScoutHudInput &in) {
    if (t.altitudeAGL >= 150 && !t.gearTarget && !t.vtolTarget &&
        t.gearDeploy < .05f && t.vtolDeploy < .05f)
      return;
    const float x = cx - 104, y = h - 105;
    rect(x, y, 208, 46, glass);
    const char *state = in.waterDepth > 0          ? "WATER"
                        : t.safeToLand             ? "SAFE LAND"
                        : t.groundSlope > 10 * rad ? "UNEVEN"
                                                   : "HOLD";
    Color col = t.safeToLand && in.waterDepth <= 0 ? teal : amber;
    text(x + 8, y + 7, "RADAR ALT", 1.1f, dim);
    text(x + 8, y + 21, number(t.altitudeAGL) + " M", 1.4f, bone);
    bar(x + 8, y + 37, 77, t.altitudeAGL / 150, col);
    // Terrain telemetry supplies slope magnitude, without an aspect bearing.
    float slope = std::clamp(t.groundSlope, 0.f, 1.45f);
    float dx = 12 * std::cos(slope), dy = 12 * std::sin(slope);
    line(cx - 13, y + 19, cx + 13, y + 19, fade(dim, .45f));
    line(cx - dx, y + 19 + dy, cx + dx, y + 19 - dy, col, 2);
    text(cx + 22, y + 9, state, 1.2f, col);
    text(cx + 22, y + 28, number(slope / rad) + " DEG", 1.1f, bone);
    labels.push_back({x, y, 208, 46});
  }

  void status(const ScoutTelemetry &t, const SurveyScanState &scan) {
    const float y = h - 30;
    std::array<std::string, 5> pill{
        t.sFoilsTarget ? "S-FOILS X" : "S-FOILS STW", "VTOL", "GEAR", "BRK",
        std::string("REGIME / ") + regime(t.regime)};
    std::array<Color, 5> colors{
        t.sFoilsTarget ? teal : bone, t.vtolTarget ? amber : dim,
        t.gearTarget ? teal : dim, t.spacebrakeActive ? amber : dim,
        t.regime == FlightRegime::Reentry ? amber : teal};
    float total = -4;
    for (const auto &s : pill)
      total += textWidth(s, 1.24f) + 20;
    float x = cx - total / 2;
    for (std::size_t i = 0; i < pill.size(); ++i) {
      float width = textWidth(pill[i], 1.24f) + 16;
      rect(x, y, width, 17, glass);
      rect(x, y + 16, width, 1, fade(colors[i], .74f));
      text(x + 8, y + 4, pill[i], 1.24f, colors[i]);
      x += width + 4;
    }
    if (!scan.currentBiome.empty()) {
      float width = textWidth(scan.currentBiome, 1.16f) + 16;
      rect(cx - width * .5f, y - 21, width, 15, fade(glass, .68f));
      centered(cx, y - 17, scan.currentBiome, 1.16f, bone);
    }
    labels.push_back({cx - total / 2, y - 22, total, 40});
  }
  void canopy() {
    Color c{.014f, .023f, .027f, .89f};
    for (int s : {-1, 1}) {
      float edge = cx + s * cx;
      quad({cx + s * cx * .66f, 0}, {cx + s * cx * .70f, 0}, {edge, h * .48f},
           {edge, h * .51f}, c);
      quad({edge, h * .86f}, {edge, h * .89f}, {cx + s * cx * .51f, h},
           {cx + s * cx * .47f, h}, c);
    }
  }

  static bool overlaps(Box a, Box b) {
    return a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h &&
           a.y + a.h > b.y;
  }
  void contacts(const CameraPose &p, const SurveyScanState &scan) {
    for (const auto &c : scan.contacts) {
      if (!c.discovered || c.signalStrength < .015f || c.kind == 4)
        continue;
      Point a{};
      if (!project((c.position - p.eyeD).render(), p, a))
        continue;
      Color col = fade(gold, sat(c.signalStrength));
      for (int s : {-1, 1}) {
        line(a.x + s * 7, a.y - 6, a.x + s * 7, a.y + 6, col);
        line(a.x + s * 7, a.y - 6, a.x + s * 3, a.y - 6, col);
        line(a.x + s * 7, a.y + 6, a.x + s * 3, a.y + 6, col);
      }
      std::string info =
          distance(c.distanceM) + " / " + number(c.elevationM) + " M ASL";
      float width =
          std::max(textWidth(c.name, 1.18f), textWidth(info, 1.f)) + 10;
      // Offset clustered watershed labels while keeping their anchors fixed.
      for (int row : {0, -1, 1, -2, 2, -3, 3, -4, 4}) {
        Box box{std::clamp(a.x + 13, 3.f, w - width - 3),
                std::clamp(a.y - 9 + row * 26, 3.f, h - 25), width, 22};
        if (std::any_of(labels.begin(), labels.end(),
                        [&](Box b) { return overlaps(b, box); }))
          continue;
        labels.push_back(box);
        line(a.x + 7, a.y, box.x, box.y + 9, fade(col, .58f));
        rect(box.x, box.y, box.w, box.h, fade(glass, .72f * c.signalStrength));
        text(box.x + 5, box.y + 2, c.name, 1.18f, col);
        text(box.x + 5, box.y + 13, info, 1.f, fade(bone, c.signalStrength));
        break;
      }
    }
  }
  void beacon(const ScoutTelemetry &t, const CameraPose &p) {
    auto pos = t.position + planet::axis(unit(t.mothershipDirWorld)) *
                                (t.mothershipDistKm * 1000.);
    V3 dir = (pos - p.eyeD).render();
    Point a{};
    const float mx = cx - 24, my = cy - 20;
    if (project(dir, p, a) && std::abs(a.x - cx) < mx &&
        std::abs(a.y - cy) < my) {
      for (int s : {-1, 1}) {
        line(a.x, a.y - 7, a.x + s * 7, a.y, gold);
        line(a.x + s * 7, a.y, a.x, a.y + 7, gold);
      }
    } else {
      Point b = bearing(dir, p);
      float len = std::hypot(b.x, b.y);
      if (len < .0001f) {
        b = {0, 1};
        len = 1;
      }
      b.x /= len;
      b.y /= len;
      float edge = 1 / std::max(std::abs(b.x) / mx, std::abs(b.y) / my);
      a = {cx + b.x * edge, cy + b.y * edge};
      for (int s : {-1, 1})
        line(a.x - b.x * 9 - s * b.y * 5, a.y - b.y * 9 + s * b.x * 5, a.x, a.y,
             gold, 2);
    }
    std::string label =
        "CARRIER " +
        number(t.mothershipDistKm, t.mothershipDistKm < 10 ? 2 : 1) + " KM";
    float width = textWidth(label, 1.16f) + 10;
    float x = std::clamp(a.x - width / 2, 3.f, w - width - 3),
          y = a.y > h - 47 ? a.y - 24 : a.y + 10;
    rect(x, y, width, 15, glass);
    centered(x + width / 2, y + 3, label, 1.16f, gold);
    labels.push_back({x, y, width, 15});
  }

  void flush() {
    GLint oldProgram, oldVao, srcRGB, dstRGB, srcA, dstA, eqRGB, eqA;
    glGetIntegerv(GL_CURRENT_PROGRAM, &oldProgram);
    glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &oldVao);
    glGetIntegeri_v(GL_BLEND_SRC_RGB, 0, &srcRGB);
    glGetIntegeri_v(GL_BLEND_DST_RGB, 0, &dstRGB);
    glGetIntegeri_v(GL_BLEND_SRC_ALPHA, 0, &srcA);
    glGetIntegeri_v(GL_BLEND_DST_ALPHA, 0, &dstA);
    glGetIntegeri_v(GL_BLEND_EQUATION_RGB, 0, &eqRGB);
    glGetIntegeri_v(GL_BLEND_EQUATION_ALPHA, 0, &eqA);
    GLboolean blend = glIsEnabledi(GL_BLEND, 0),
              depth = glIsEnabled(GL_DEPTH_TEST),
              cull = glIsEnabled(GL_CULL_FACE);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_CULL_FACE);
    glEnablei(GL_BLEND, 0);
    glBlendEquationi(0, GL_FUNC_ADD);
    glBlendFuncSeparatei(0, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE,
                         GL_ONE_MINUS_SRC_ALPHA);
    glNamedBufferData(buffer, GLsizeiptr(ink.size() * sizeof(Ink)), ink.data(),
                      GL_STREAM_DRAW);
    glUseProgram(program);
    glProgramUniform2f(program, 0, w, h);
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, GLsizei(ink.size()));
    glBindVertexArray(GLuint(oldVao));
    glUseProgram(GLuint(oldProgram));
    glBlendFuncSeparatei(0, srcRGB, dstRGB, srcA, dstA);
    glBlendEquationSeparatei(0, eqRGB, eqA);
    if (!blend)
      glDisablei(GL_BLEND, 0);
    if (depth)
      glEnable(GL_DEPTH_TEST);
    if (cull)
      glEnable(GL_CULL_FACE);
  }

public:
  ScoutHudRenderer() = default; // Lazy GL allocation on the first draw.
  ScoutHudRenderer(const ScoutHudRenderer &) = delete;
  ScoutHudRenderer &operator=(const ScoutHudRenderer &) = delete;
  ~ScoutHudRenderer() {
    if (buffer)
      glDeleteBuffers(1, &buffer);
    if (vao)
      glDeleteVertexArrays(1, &vao);
    if (program)
      glDeleteProgram(program);
  }
  void telemetryPanel(int width,int height,float aimX,float aimY,
                      const std::array<std::string,5> &rows) {
    if(width<=0 || height<=0) return;
    if(!program) initialize();
    const float scale=std::min(width/840.f,height/540.f);
    w=width/scale; h=height/scale; pixel=1.f/scale;
    ink.clear();
    float x=aimX*w, y=aimY*h;
    for(int sign:{-1,1}) {
      line(x+sign*5,y,x+sign*12,y,bone);
      line(x,y+sign*5,x,y+sign*12,bone);
    }
    float widthPx=0;
    for(auto &row:rows)widthPx=std::max(widthPx,textWidth(row,1.1f));
    rect(23,h-99,widthPx+20,77,glass);
    for(size_t i=0;i<rows.size();++i)
      text(33,h-90+i*13,rows[i],1.1f,i==0?gold:bone);
    flush();
  }
  // Compact single-row context pill for active gameplay/editor modes (zero clutter).
  void modeContextPill(int width, int height, std::string_view badge,
                       std::string_view metrics, std::string_view hints,
                       int accent = 0) {
    if (width <= 0 || height <= 0 || badge.empty())
      return;
    if (!program)
      initialize();
    const float scale = std::min(width / 840.f, height / 540.f);
    w = width / scale;
    h = height / scale;
    pixel = 1.f / scale;
    ink.clear();

    const Color accentCol = accent == 1 ? amber : accent == 2 ? gold : teal;
    const float cell = 1.05f;
    const float padX = 9.f;
    const float sepGap = 11.f;
    const float badgeW = textWidth(badge, cell);
    const float metricsW = metrics.empty() ? 0.f : textWidth(metrics, cell);
    const float hintsW = hints.empty() ? 0.f : textWidth(hints, cell * 0.94f);

    float totalW = 3.f + padX + badgeW + padX;
    if (metricsW > 0.f)
      totalW += sepGap + metricsW + sepGap * 0.5f;
    if (hintsW > 0.f)
      totalW += sepGap + hintsW + sepGap * 0.5f;

    const float x = 16.f;
    const float y = 14.f;
    const float pillH = 21.f;
    const Color border = fade(dim, .34f);

    rect(x, y, totalW, pillH, glass);
    rect(x, y, 2.5f, pillH, accentCol);
    rect(x, y, totalW, pixel, border);
    rect(x, y + pillH - pixel, totalW, pixel, border);
    rect(x + totalW - pixel, y, pixel, pillH, border);

    float cursor = x + 3.f + padX;
    const float textY = y + (pillH - 7.f * cell) * 0.5f;
    text(cursor, textY, badge, cell, accentCol);
    cursor += badgeW;

    if (metricsW > 0.f) {
      const float sepX = cursor + sepGap * 0.55f;
      rect(sepX, y + 4.f, pixel, pillH - 8.f, fade(dim, .45f));
      cursor = sepX + sepGap * 0.55f;
      text(cursor, textY, metrics, cell, bone);
      cursor += metricsW;
    }
    if (hintsW > 0.f) {
      const float sepX = cursor + sepGap * 0.55f;
      rect(sepX, y + 4.f, pixel, pillH - 8.f, fade(dim, .38f));
      cursor = sepX + sepGap * 0.55f;
      const float hintY = y + (pillH - 7.f * cell * 0.94f) * 0.5f;
      text(cursor, hintY, hints, cell * 0.94f, fade(bone, .76f));
    }

    flush();
  }
  void cockpitFrameOverlay(bool enabled) { struts = enabled; }
  bool cockpitFrameOverlay() const { return struts; }

  // Draw after the display transform, with the resolved framebuffer and its
  // viewport bound. Destroy the renderer before releasing the GL context.
  void draw(int width, int height, const ScoutTelemetry &t, const CameraPose &p,
            const SurveyScanState &scan, const ScoutHudInput &in = {}) {
    if (width <= 0 || height <= 0)
      return;
    if (!program)
      initialize();
    const float scale = std::min(width / 840.f, height / 540.f);
    w = width / scale;
    h = height / scale;
    cx = w * .5f;
    cy = h * .5f;
    pixel = 1 / scale;
    focal = cy / std::tan(.5f * p.fovRad);
    ink.clear();
    labels.clear();
    if (struts && in.cameraMode == CameraMode::Cockpit)
      canopy();
    ladder(t, p);
    instruments(t, in);
    landing(t, in);
    status(t, scan);
    beacon(t, p);
    contacts(p, scan);
    flightSymbols(t, p, in);

    flush();
  }
};

} // namespace orbital_scout
