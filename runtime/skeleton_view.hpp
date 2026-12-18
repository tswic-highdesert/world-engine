#pragma once
#include "planet_surface_shaders.hpp"
#include "point_skeleton.hpp"
#include <functional>
#include <map>

namespace creature {
enum class OverlayMode { Off, On, Xray };
// The drive can supply its planned chart-space trajectory at an arbitrary
// swing phase. A replay containing only the ABI pose reconstructs the arc.
using SwingPreview = std::function<V3(int limb, float phase)>;

namespace skeleton_view {
enum Shape : uint32_t { Capsule, Sphere, Arrow, Ring, Cross, ShapeCount };

// std430: a scalar fills the fourth word after each vec3.
struct alignas(16) Instance {
  V3 a;
  float radius;
  V3 b;
  uint32_t rgba8;
  uint32_t kind, flags;
  float pad[2];
};
static_assert(sizeof(Instance) == 48 && offsetof(Instance, radius) == 12 &&
              offsetof(Instance, b) == 16 && offsetof(Instance, rgba8) == 28 &&
              offsetof(Instance, kind) == 32);

struct Vertex {
  V3 offset;
  float along; // centre on the instance segment, independent of its radius
};
struct Range {
  GLint base;
  size_t first;
  GLsizei count;
};
struct Geometry {
  std::vector<Vertex> vertices;
  std::vector<uint16_t> indices;
  std::array<Range, ShapeCount> ranges{};
  size_t base = 0;

  uint16_t vertex(V3 p, float along = 0) {
    vertices.push_back({p, along});
    return uint16_t(vertices.size() - base - 1);
  }
  void triangle(uint16_t a, uint16_t b, uint16_t c) {
    indices.insert(indices.end(), {a, b, c});
  }
  void sphere() {
    constexpr float phi = 1.61803399f;
    for (V3 p : std::array<V3, 12>{{{-1, phi, 0},
                                    {1, phi, 0},
                                    {-1, -phi, 0},
                                    {1, -phi, 0},
                                    {0, -1, phi},
                                    {0, 1, phi},
                                    {0, -1, -phi},
                                    {0, 1, -phi},
                                    {phi, 0, -1},
                                    {phi, 0, 1},
                                    {-phi, 0, -1},
                                    {-phi, 0, 1}}})
      vertex(unit(p));
    using Face = std::array<uint16_t, 3>;
    std::vector<Face> faces{{0, 11, 5},  {0, 5, 1},  {0, 1, 7},  {0, 7, 10},
                            {0, 10, 11}, {1, 5, 9},  {5, 11, 4}, {11, 10, 2},
                            {10, 7, 6},  {7, 1, 8},  {3, 9, 4},  {3, 4, 2},
                            {3, 2, 6},   {3, 6, 8},  {3, 8, 9},  {4, 9, 5},
                            {2, 4, 11},  {6, 2, 10}, {8, 6, 7},  {9, 8, 1}};
    for (int pass = 0; pass < 2; ++pass) {
      std::map<std::pair<uint16_t, uint16_t>, uint16_t> edges;
      auto midpoint = [&](uint16_t a, uint16_t b) {
        auto [it, fresh] = edges.emplace(std::minmax(a, b), 0);
        if (fresh)
          it->second = vertex(
              unit(vertices[base + a].offset + vertices[base + b].offset));
        return it->second;
      };
      std::vector<Face> next;
      for (auto [a, b, c] : faces) {
        auto ab = midpoint(a, b), bc = midpoint(b, c), ca = midpoint(c, a);
        next.insert(next.end(),
                    {{a, ab, ca}, {ab, b, bc}, {ca, bc, c}, {ab, bc, ca}});
      }
      faces.swap(next);
    }
    for (auto [a, b, c] : faces)
      triangle(a, b, c);
  }
  // Join consecutive circles into a surface of revolution. The y offset is
  // in radii, while 'along' scales with the endpoint distance.
  void circle(int sides, float radius, float y, float along, bool join) {
    uint16_t start = uint16_t(vertices.size() - base);
    for (int i = 0; i < sides; ++i) {
      float a = float(2 * planet::pi * i / sides);
      vertex({radius * std::cos(a), y, radius * std::sin(a)}, along);
      if (join) {
        uint16_t j = start + i, k = start + (i + 1) % sides;
        triangle(j - sides, j, k - sides);
        triangle(k - sides, j, k);
      }
    }
  }
  void capsule() {
    for (int end = 0; end < 2; ++end)
      for (int band = 0; band <= 3; ++band) {
        float a = float((end - 1. + band / 3.) * planet::pi * .5);
        circle(12, std::cos(a), std::sin(a), float(end), end || band);
      }
  }
  void arrow() {
    circle(12, 0, 0, 0, false);
    circle(12, 1, 0, 0, true);
    circle(12, 1, 0, .69f, true);
    circle(12, 2.8f, 0, .69f, true);
    circle(12, 0, 0, 1, true);
  }
  void ring() {
    circle(24, .73f, 0, 0, false);
    circle(24, 1.f, 0, 0, true);
  }
  void crossMark() {
    for (float sign : {-1.f, 1.f}) {
      V3 spoke{.71f, 0, sign * .71f}, edge{-.14f * sign, 0, .14f};
      auto a = vertex(edge - spoke);
      vertex((spoke + edge) * -1);
      vertex(spoke + edge);
      vertex(spoke - edge);
      triangle(a, a + 1, a + 2);
      triangle(a + 2, a + 1, a + 3);
    }
  }
  Geometry() {
    using Builder = void (Geometry::*)();
    constexpr Builder builders[] = {&Geometry::capsule, &Geometry::sphere,
                                    &Geometry::arrow, &Geometry::ring,
                                    &Geometry::crossMark};
    for (size_t i = 0; i < ShapeCount; ++i) {
      base = vertices.size();
      size_t first = indices.size();
      (this->*builders[i])();
      ranges[i] = {GLint(base), first, GLsizei(indices.size() - first)};
    }
  }
};

inline constexpr char vertexShader[] = R"GLSL(#version 460 core
layout(location=0) in vec4 shape;
struct Instance { vec3 a; float radius; vec3 b; uint rgba8; uint kind; uint flags; vec2 pad; };
layout(std430,binding=18) readonly buffer Instances { Instance marks[]; };
uniform mat4 projection;
uniform vec3 rightDir, upDir, forwardDir;
uniform int firstInstance;
flat out vec4 tint;
out float shade;
void main() {
  Instance m = marks[firstInstance + gl_InstanceID];
  vec3 delta = m.b - m.a;
  vec3 y = dot(delta,delta)>1.e-12 ? normalize(delta) : vec3(0,1,0);
  vec3 x = normalize(cross(y,abs(y.z)<.9 ? vec3(0,0,1) : vec3(1,0,0)));
  vec3 z = cross(x,y);
  vec3 offset = x*shape.x + y*shape.y + z*shape.z;
  vec3 p = m.a + delta*shape.w + offset*m.radius;
  shade = m.kind<=1u ? .84 + .16*dot(offset,upDir) : 1.;
  tint = unpackUnorm4x8(m.rgba8);
  gl_Position = projection*vec4(dot(p,rightDir),dot(p,upDir),-dot(p,forwardDir),1);
}
)GLSL";
inline constexpr char fragmentShader[] = R"GLSL(#version 460 core
layout(binding=0) uniform sampler2D sceneDepth;
uniform vec2 inverseDisplaySize;
uniform int reversedZ, showThrough;
flat in vec4 tint;
in float shade;
layout(location=0) out vec4 color;
void main() {
  if (showThrough==0) {
    ivec2 size = textureSize(sceneDepth,0);
    ivec2 pixel = clamp(ivec2(gl_FragCoord.xy*inverseDisplaySize*vec2(size)),ivec2(0),size-1);
    float stored = texelFetch(sceneDepth,pixel,0).r;
    bool behind = reversedZ!=0 ? gl_FragCoord.z<stored : gl_FragCoord.z>stored;
    // Five opaque samples per 4x4 display pixels give 31% coverage.
    const int bayer[16] = int[16](0,8,2,10,12,4,14,6,3,11,1,9,15,7,13,5);
    ivec2 cell = ivec2(gl_FragCoord.xy) & 3;
    if (behind && bayer[cell.y*4+cell.x]>=5) discard;
  }
  color = vec4(tint.rgb*shade,tint.a);
}
)GLSL";

// Display-space RGB swatches. With the overlay after resolve these values never
// pass through the scene exposure, LUT or bloom.
constexpr uint32_t grey = 0xc6c7c9, warm = 0xf0ab7a, cool = 0x94bef6,
                   bone = 0xaeb4ba, cyan = 0x29e2ef, green = 0x36e46e,
                   yellow = 0xffdf46, white = 0xffffff, red = 0xff4141,
                   orange = 0xff922c, blue = 0x478dff, magenta = 0xfb4dd8;
constexpr uint32_t rgba(uint32_t rgb) {
  return 0xff000000u | ((rgb & 255u) << 16) | (rgb & 0xff00u) | (rgb >> 16);
}
inline uint32_t mixColor(uint32_t a, uint32_t b, float t) {
  uint32_t result = 0;
  t = std::clamp(t, 0.f, 1.f);
  for (int shift : {0, 8, 16}) {
    float lo = float((a >> shift) & 255), hi = float((b >> shift) & 255);
    result |= uint32_t(std::lround(lo + (hi - lo) * t)) << shift;
  }
  return result;
}
} // namespace skeleton_view

class SkeletonView {
  using Shape = skeleton_view::Shape;
  using Instance = skeleton_view::Instance;
  static constexpr size_t maxInstances = 8192;
  struct FootHistory {
    std::array<Axis, 6> pins{};
    int head = 0, count = 0;
    uint32_t seq = 0;
    bool missed = false, hasMiss = false;
    uint64_t missTick = 0;
    Axis miss{}, missNormalEnd{};
  };
  std::array<FootHistory, maxLimbs> history{};
  uint64_t lastTick = 0;
  bool observed = false;
  std::array<std::vector<Instance>, skeleton_view::ShapeCount> groups;
  std::vector<Instance> packed;
  std::array<skeleton_view::Range, skeleton_view::ShapeCount> ranges;
  Program program{skeleton_view::vertexShader, skeleton_view::fragmentShader};
  GLuint vao = 0, vertexBuffer = 0, indexBuffer = 0, instanceBuffer = 0;
  size_t count = 0;
  std::array<GLuint, 2> timestamps{};
  bool timing = false, pending = false;
  double lastMs = -1;
  Axis eye{};
  ChartKey chart{};

  void markWorld(Shape kind, Axis a, Axis b, float radius, uint32_t rgb) {
    if (count >= maxInstances || radius <= 0)
      return;
    groups[kind].push_back({(a - eye).render(),
                            radius,
                            (b - eye).render(),
                            skeleton_view::rgba(rgb),
                            kind,
                            0,
                            {0, 0}});
    ++count;
  }
  void mark(Shape kind, V3 a, V3 b, float radius, uint32_t color) {
    markWorld(kind, chart.point(a), chart.point(b), radius, color);
  }
  void dotAt(V3 p, float radius, uint32_t color) {
    Axis world = chart.point(p);
    markWorld(Shape::Sphere, world, world, radius, color);
  }
  void line(V3 a, V3 b, float radius, uint32_t color) {
    mark(Shape::Capsule, a, b, radius, color);
  }
  void arrow(V3 a, V3 delta, float radius, uint32_t color) {
    if (dot(delta, delta) > 1.e-10f)
      mark(Shape::Arrow, a, a + delta, radius, color);
  }
  void drawBody(const SkeletonDef &def, const CreatureFrame &pose,
                float scale) {
    using namespace skeleton_view;
    int joints =
        std::min({int(pose.jointCount), int(def.joints.size()), maxJoints});
    for (int i = 0; i < joints; ++i) {
      const auto &j = def.joints[i];
      uint32_t tint = grey;
      if (j.limb >= 0 && size_t(j.limb) < def.limbs.size()) {
        auto side = def.limbs[j.limb].side;
        tint = side == 0 ? warm : side == 1 ? cool : grey;
      }
      dotAt(pose.joint[i], j.radius, tint);
      if (j.parent >= 0 && j.parent < i)
        line(pose.joint[j.parent], pose.joint[i], .35f * j.radius, bone);
    }
    const auto &body = pose.body;
    V3 up = safeUnit(body.gravityUp);
    V3 levelVelocity = body.velocity - up * dot(body.velocity, up);
    V3 forward = unit(body.facing - up * dot(body.facing, up));
    // The intended heading follows a wall-climber up the wall. Crab angle
    // compares only the two components tangent to radial gravity.
    arrow(body.position, unit(body.facing) * (.68f * scale), .016f * scale,
          blue);
    // Full velocity, so a wall climb still shows its travel up the face.
    auto velocity = overlay::velocityArrow(body.position, body.velocity, scale);
    arrow(velocity.start, velocity.delta, velocity.radius, magenta);
    float speed = length(levelVelocity);
    if (speed < .001f || dot(forward, forward) < .99f)
      return;
    float angle = crabAngle(body);
    if (angle < .005f)
      return;
    V3 lateral = cross(up, forward);
    if (dot(levelVelocity, lateral) < 0)
      lateral = lateral * -1.f;
    int steps = std::max(1, int(std::ceil(angle / (planet::pi / 18))));
    uint32_t tint =
        angle > float(planet::pi / 12) && speed > .3f ? red : yellow;
    float radius = .26f * scale;
    V3 previous = body.position + forward * radius;
    for (int i = 1; i <= steps; ++i) {
      float a = angle * i / steps;
      V3 p = body.position +
             (forward * std::cos(a) + lateral * std::sin(a)) * radius;
      line(previous, p, .008f * scale, tint);
      previous = p;
    }
  }
  void swingDots(const FootState &foot, int limb, V3 tip, float reach,
                 float size, const SwingPreview &preview) {
    using namespace skeleton_view;
    // The ABI records the solved foot, endpoints and phase. Recover the height
    // of the cubic lift from the current pose; the spider starts at 6 cm.
    float t = std::clamp(foot.swingT, 0.f, 1.f);
    float liftWeight = 4 * t * (1 - t);
    V3 n = safeUnit(foot.contactNormal + foot.targetNormal, foot.targetNormal);
    auto base = [&](float u) {
      return cliff_flight::lerp(foot.contact, foot.target, u * u * (3 - 2 * u));
    };
    float lift =
        liftWeight > .01f
            ? std::clamp(dot(tip - base(t), n) / liftWeight, 0.f, reach)
            : std::min(.06f, reach);
    for (int i = 1; i <= 8; ++i) {
      float u = t + (1.f - t) * (i / 9.f);
      dotAt(preview ? preview(limb, u) : base(u) + n * (4 * u * (1 - u) * lift),
            size, white);
    }
  }
  void drawFeet(const SkeletonDef &def, const CreatureFrame &pose, float scale,
                const SwingPreview &preview) {
    using namespace skeleton_view;
    int feet = std::min({int(pose.footCount), int(def.limbs.size()), maxLimbs});
    float weight = std::max(.001f, def.mass * 9.81f);
    for (int i = 0; i < feet; ++i) {
      const auto &limb = def.limbs[i];
      if (!limb.count || limb.count > maxChain)
        continue;
      int joint = limb.joints[limb.count - 1];
      if (joint < 0 || joint >= std::min(int(pose.jointCount), maxJoints) ||
          size_t(joint) >= def.joints.size())
        continue;
      V3 tip = pose.joint[joint];
      const auto &f = pose.feet[i];
      const auto &h = history[i];
      float pin = std::max(def.joints[joint].radius * 1.15f, .025f * scale);
      bool swing =
          f.state == FootPhase::Swinging || f.state == FootPhase::Lifting;
      bool reaching = f.state == FootPhase::Reaching;
      // Flat marks sit just off their face. Coplanar fragments would
      // otherwise fail the depth test at random and stipple.
      V3 targetNormal = safeUnit(f.targetNormal);
      V3 ring = f.target + targetNormal * (.25f * pin);
      mark(Shape::Ring, ring, ring + targetNormal, pin * 2.35f,
           swing || reaching ? white : cyan);
      if (f.state == FootPhase::Planted) {
        float share = std::abs(f.load) / weight;
        float relativeLoad = 2.f * share;
        uint32_t tint = relativeLoad < 1
                            ? mixColor(green, yellow, relativeLoad)
                            : mixColor(yellow, white, relativeLoad - 1);
        dotAt(f.contact, pin, tint);
        auto load = overlay::loadArrow(f.contact, f.contactNormal, f.load,
                                       weight, scale, pin);
        arrow(load.start, load.delta, load.radius, tint);
      } else if (swing) {
        swingDots(f, i, tip, limb.reach, pin * .45f, preview);
      } else if (reaching) {
        // The foot presses toward its hold; the gap is the missing reach.
        line(tip, ring, pin * .2f, white);
      } else if (f.state == FootPhase::Slipping) {
        dotAt(f.contact, pin, orange);
        for (int k = 1; k < h.count; ++k) {
          int j = (h.head + 6 - k) % 6;
          markWorld(Shape::Capsule, h.pins[(j + 5) % 6], h.pins[j], pin * .40f,
                    orange);
        }
      }
      // A miss stays marked for half a second at the target the foot failed
      // to reach. The tether to the toe lasts only while that foot is still
      // missing, so a re-planned swing never points back at a stale hold.
      bool missing = f.state == FootPhase::Missed;
      if (h.hasMiss && pose.tick >= h.missTick &&
          pose.tick - h.missTick < 60) {
        float age = float(pose.tick - h.missTick) / 60.f;
        float phase = age * 2.f; // two pulses at 120 ticks/s
        uint32_t pulse = mixColor(
            0xa81313, red, .5f + .5f * std::cos(float(2 * planet::pi) * phase));
        Axis lift = (h.missNormalEnd - h.miss) * double(.25f * pin);
        markWorld(Shape::Cross, h.miss + lift, h.missNormalEnd + lift,
                  pin * (3.f - 1.2f * age), pulse);
        if (missing)
          markWorld(Shape::Capsule, chart.point(tip), h.miss, pin * .33f,
                    pulse);
      } else if (missing) {
        V3 cross = f.target + targetNormal * (.25f * pin);
        mark(Shape::Cross, cross, cross + targetNormal, pin * 3, red);
        line(tip, f.target, pin * .33f, red);
      }
    }
  }
  void drawSupport(const SkeletonDef &def, const CreatureFrame &pose,
                   V3 viewRight, float scale) {
    using namespace skeleton_view;
    int feet = std::min({int(pose.footCount), int(def.limbs.size()), maxLimbs});
    std::array<V3, maxLimbs> pins{};
    int n = 0;
    V3 centre{};
    float capacity = 0, span = 0;
    bool adhesive = false;
    for (int i = 0; i < feet; ++i) {
      adhesive |= def.limbs[i].adhesionN > 0;
      if (pose.feet[i].state != FootPhase::Planted)
        continue;
      V3 p = pose.feet[i].contact;
      for (int j = 0; j < n; ++j)
        span = std::max(span, length(p - pins[j]));
      pins[n++] = p;
      centre = centre + p;
      capacity += def.limbs[i].adhesionN;
    }
    const auto &body = pose.body;
    V3 normal = safeUnit(body.surfaceUp), up = safeUnit(body.gravityUp);
    if (n) {
      centre = centre * (1.f / n);
      auto hull = supportPolygon(pins.data(), n, body.position, normal, up);
      auto onPlane = [&](int i) {
        V3 p = pins[hull.indices[i]];
        return p - normal * dot(p - centre, normal);
      };
      int edges = hull.count >= 3 ? hull.count : hull.count - 1;
      for (int i = 0; i < edges; ++i) {
        line(onPlane(i), onPlane((i + 1) % hull.count), .006f * scale, yellow);
      }
      if (overlay::showsBalance(normal, up)) {
        uint32_t tint = hull.margin >= 0 ? green : red;
        dotAt(hull.projectedCom, .023f * scale, tint);
        line(body.position, hull.projectedCom, .003f * scale, tint);
      }
    }
    if (!adhesive)
      return;
    float cosine = std::clamp(dot(normal, up), -1.f, 1.f);
    float required = def.mass * 9.81f *
                     (std::max(0.f, -cosine) +
                      def.standHeight * std::sqrt(1 - cosine * cosine) /
                          std::max(.01f, span));
    float ratio = capacity / std::max(.001f, required);
    uint32_t tint = ratio >= 1.5f ? green : ratio >= 1.f ? yellow : red;
    // A fixed track shows the reserve at a glance; its right end denotes 2x.
    Axis mid = chart.point(body.position + normal * (scale * .6f));
    Axis across = planet::axis(viewRight) * (.27f * scale);
    markWorld(Shape::Capsule, mid - across, mid + across, scale * .014f,
              0x505258);
    // Draw the fill after the track; both stay legible with the camera edge-on.
    markWorld(Shape::Capsule, mid - across,
              mid - across + across * std::min(2.f, ratio), scale * .022f,
              tint);
  }

public:
  SkeletonView() {
    using namespace skeleton_view;
    const Geometry shape;
    ranges = shape.ranges;
    glCreateVertexArrays(1, &vao);
    glCreateBuffers(1, &vertexBuffer);
    glCreateBuffers(1, &indexBuffer);
    glCreateBuffers(1, &instanceBuffer);
    glNamedBufferStorage(
        vertexBuffer,
        GLsizeiptr(shape.vertices.size() * sizeof(skeleton_view::Vertex)),
        shape.vertices.data(), 0);
    glNamedBufferStorage(indexBuffer,
                         GLsizeiptr(shape.indices.size() * sizeof(uint16_t)),
                         shape.indices.data(), 0);
    glVertexArrayElementBuffer(vao, indexBuffer);
    glVertexArrayVertexBuffer(vao, 0, vertexBuffer, 0,
                              sizeof(skeleton_view::Vertex));
    glEnableVertexArrayAttrib(vao, 0);
    glVertexArrayAttribFormat(vao, 0, 4, GL_FLOAT, GL_FALSE, 0);
    glVertexArrayAttribBinding(vao, 0, 0);
  }
  ~SkeletonView() {
    glDeleteBuffers(1, &vertexBuffer);
    glDeleteBuffers(1, &indexBuffer);
    glDeleteBuffers(1, &instanceBuffer);
    glDeleteVertexArrays(1, &vao);
    glDeleteQueries(2, timestamps.data());
  }
  SkeletonView(const SkeletonView &) = delete;
  SkeletonView &operator=(const SkeletonView &) = delete;

  // One view follows one creature. Staging another clears transient markers.
  void resetHistory() {
    history = {};
    observed = false;
  }
  void observe(const CreatureFrame &pose, const ChartKey &key) {
    if (observed && pose.tick < lastTick)
      resetHistory();
    if (observed && pose.tick == lastTick)
      return;
    for (int i = 0; i < std::min(int(pose.footCount), maxLimbs); ++i) {
      auto &h = history[i];
      const auto &foot = pose.feet[i];
      if (h.seq != foot.contactSeq)
        h.count = 0;
      h.seq = foot.contactSeq;
      if (foot.state == FootPhase::Planted ||
          foot.state == FootPhase::Slipping) {
        h.pins[h.head] = key.point(foot.contact);
        h.head = (h.head + 1) % 6;
        h.count = std::min(6, h.count + 1);
      } else {
        h.count = 0;
      }
      bool miss = foot.state == FootPhase::Missed;
      if (miss) {
        if (!h.missed) {
          h.hasMiss = true;
          h.missTick = pose.tick;
        }
        h.miss = key.point(foot.target);
        h.missNormalEnd = key.point(foot.target + foot.targetNormal);
      }
      h.missed = miss;
    }
    lastTick = pose.tick;
    observed = true;
  }

  size_t instanceCount() const { return count; }
  void setTiming(bool enable) {
    timing = enable;
    if (enable && !timestamps[0])
      glGenQueries(2, timestamps.data());
  }
  // Last completed GPU sample, in milliseconds (-1 until available). A proof
  // capture can wait on the final draw; interactive polling never stalls.
  double gpuMilliseconds(bool wait = false) {
    if (pending) {
      GLint ready = GL_FALSE;
      if (!wait)
        glGetQueryObjectiv(timestamps[1], GL_QUERY_RESULT_AVAILABLE, &ready);
      if (ready || wait) {
        GLuint64 start = 0, end = 0;
        glGetQueryObjectui64v(timestamps[0], GL_QUERY_RESULT, &start);
        glGetQueryObjectui64v(timestamps[1], GL_QUERY_RESULT, &end);
        lastMs = double(end - start) * 1.e-6;
        pending = false;
      }
    }
    return lastMs;
  }

  void draw(const planet::RenderFrame &frame, GLuint sceneDepth, int width,
            int height, OverlayMode mode, const SkeletonDef &def,
            const CreatureFrame &pose, const ChartKey &key,
            const SwingPreview &preview = {}) {
    count = 0;
    if (mode == OverlayMode::Off || width <= 0 || height <= 0)
      return;
    chart = key;
    eye = frame.eyeD;
    observe(pose, key);
    for (auto &group : groups)
      group.clear();
    float scale = std::max(.01f, def.bodyLength);
    drawBody(def, pose, scale);
    drawFeet(def, pose, scale, preview);
    drawSupport(def, pose, frame.right, scale);
    if (!count)
      return;
    packed.clear();
    packed.reserve(count);
    for (const auto &group : groups)
      packed.insert(packed.end(), group.begin(), group.end());
    if (timing)
      gpuMilliseconds();
    bool measure = timing && !pending;
    if (measure)
      glQueryCounter(timestamps[0], GL_TIMESTAMP);
    glNamedBufferData(instanceBuffer, GLsizeiptr(count * sizeof(Instance)),
                      packed.data(), GL_STREAM_DRAW);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 18, instanceBuffer);
    glBindTextureUnit(0, sceneDepth);
    glBindVertexArray(vao);
    // The display pass leaves the scene clip convention in effect through
    // onDrawOverlay and already disables depth, blending and face culling.
    program.use();
    auto stable = frame;
    stable.jitterX = stable.jitterY = 0;
    program.set("projection", planet::sceneProjection(stable));
    program.set("rightDir", frame.right);
    program.set("upDir", frame.up);
    program.set("forwardDir", frame.forward);
    program.set("reversedZ", int(frame.reversedZ));
    program.set("showThrough", int(mode == OverlayMode::Xray || !sceneDepth));
    program.set("inverseDisplaySize", 1.f / width, 1.f / height);
    int first = 0;
    for (size_t i = 0; i < groups.size(); ++i) {
      GLsizei instances = GLsizei(groups[i].size());
      if (!instances)
        continue;
      const auto &r = ranges[i];
      program.set("firstInstance", first);
      glDrawElementsInstancedBaseVertex(
          GL_TRIANGLES, r.count, GL_UNSIGNED_SHORT,
          reinterpret_cast<const void *>(r.first * sizeof(uint16_t)), instances,
          r.base);
      first += instances;
    }
    if (measure) {
      glQueryCounter(timestamps[1], GL_TIMESTAMP);
      pending = true;
    }
    // Leave no overlay bindings behind for the HUD hooks or the next frame.
    glUseProgram(0);
    glBindVertexArray(0);
    glBindTextureUnit(0, 0);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 18, 0);
  }
};
} // namespace creature
