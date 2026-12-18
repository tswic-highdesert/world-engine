#pragma once
#include "planet_fauna_micro.hpp"
#include "planet_surface.hpp"

namespace planet {
class SkeletonRenderer {
  struct Vertex {
    V3 normal;
    float t;
  };
  struct Instance {
    V3 a;
    float ra;
    V3 b;
    float rb;
    V3 tint;
    float marker;
  };
  GLuint vao = 0, mesh = 0, indices = 0, instances = 0;
  size_t solid = 0, total = 0;
  GLsizei corners = 0;
  std::vector<Instance> batch;
  Axis eye{};
  static std::string vertex(bool depth) {
    std::string src = R"(#version 460 core
layout(location=0) in vec4 shape;
layout(location=1) in vec4 start;
layout(location=2) in vec4 finish;
layout(location=3) in vec4 tint;
out vec3 relative,normalW;
flat out vec4 pigment;
uniform mat4 projection,lightVP;
uniform float minAngularRadius;
uniform vec3 forwardDir,rightDir,upDir;
void main() {
 vec3 delta=finish.xyz-start.xyz;
 float d=length(delta);
 vec3 y=d>1e-6?delta/d:vec3(0,1,0);
 vec3 x=normalize(cross(y,abs(y.z)<.9?vec3(0,0,1):vec3(1,0,0)));
 vec3 z=cross(x,y);
 vec3 n=shape.x*x+shape.y*y+shape.z*z;
 float r=mix(start.w,finish.w,shape.w);
 normalW=normalize(n+y*((start.w-finish.w)/max(d,.001))*(1.-abs(shape.y)));
 vec3 center=mix(start.xyz,finish.xyz,shape.w);
 // Preserve subpixel limbs in the color pass. The shadow program keeps
 // minAngularRadius at zero and uses the anatomical radius.
 r=max(r, min(.19, max(0.,dot(center,forwardDir))*minAngularRadius));
 relative=center+r*n;
 pigment=tint;
)";
    return src + (depth
                      ? "gl_Position=lightVP*vec4(relative,1.);}"
                      : "gl_Position=projection*vec4(dot(relative,rightDir),"
                        "dot(relative,upDir),-dot(relative,forwardDir),1.);}");
  }
  std::unique_ptr<Program> shade =
      buildProgram("fauna-skeleton.glsl", vertex(false),
                   std::string(R"(#version 460 core
in vec3 relative,normalW;
flat in vec4 pigment;
uniform vec3 radial;
uniform float altitude;
layout(location=0) out vec4 color;
)") + gbuffer::outputs + pbrGLSL + skyProbeGLSL +
                       shadowGLSL + farShadowGLSL + terrainLightGLSL +
                       field::opticalShader + field::columnSampler + R"(
void main(){
 vec3 n=normalize(normalW), v=normalize(-relative), h=normalize(v+sun);
 vec3 albedo=pigment.rgb;
 float nl=max(dot(n,sun),0.),nv=max(dot(n,v),.001),nh=max(dot(n,h),0.);
 vec3 f=fresnelSchlick(vec3(.042),max(dot(v,h),0.));
 vec3 spec=PI*f*distributionGGX(nh,.34)*visibilityGGX(nv,nl,.34);
 vec3 direct=(albedo*(1.-f)+spec)*nl*sunColorAt(radial,altitude)*terrainShadow(relative,n,radial,altitude);
 vec3 lit=direct+surfaceAmbient(albedo,vec3(.042),.58,n,v,radial,.91);
 float depth=-altitude-dot(relative,radial);
 if(depth>0.) {
   vec4 column=columnAt(radial);
   lit=underwaterLight(lit,depth,column);
   if(altitude<0.) lit=mix(underwaterLight(vec3(.008,.105,.18),-altitude,column),
                           lit,bandRGB(transmission(length(relative),column.x,column.y)));
 }
 storeMaterial(albedo,n);
 color=vec4(mix(lit,albedo,pigment.a),1.);
})");
  std::unique_ptr<Program> caster = buildProgram(
      "fauna-caster.glsl", vertex(true), std::string(casterFragment));
  void capsule(Axis a, Axis b, float ra, float rb, V3 color,
               bool marker = false) {
    batch.push_back(
        {(a - eye).render(), ra, (b - eye).render(), rb, color, float(marker)});
  }
  void orb(Axis p, float r, V3 tint, bool marker = false) {
    capsule(p, p, r, r, tint, marker);
  }
  void arrow(Axis start, Axis delta, Axis up, float r, V3 color) {
    double len = skeleton::magnitude(delta);
    if (len < r * 1.5) {
      orb(start, r * 1.3f, color, true);
      return;
    }
    Axis dir = delta * (1. / len);
    Axis end = start + delta;
    capsule(start, end, r, r, color, true);
    double headLen = std::min(len * .38, double(5.5 * r));
    Axis back = end - dir * headLen;
    Axis wing = normalized(wedge(dir, skeleton::tangent(up, dir))) * (headLen * .48);
    capsule(back + wing, end, r * 1.25f, r * .45f, color, true);
    capsule(back - wing, end, r * 1.25f, r * .45f, color, true);
  }
  void creature(const Animal &a) {
    const auto &r = skeleton::rigFor(a.species);
    auto &j = a.pose.joints;
    for (int i = 0; i < skeleton::slots; ++i) {
      int parent = r.parent[i];
      if (parent == -2)
        continue;
      V3 tint = r.color;
      if (i == 4 || i == 5 || i == 9 || i == 10)
        tint = tint * .72f + V3{.32f, .20f, .075f};
      if (i >= skeleton::legSlot(0) && i < int(skeleton::JointId::LeftDigit1)) {
        int seg = (i - skeleton::legSlot(0)) % 3;
        tint = seg == 2   ? V3{.18f, .13f, .08f}
               : seg == 1 ? tint * .72f + V3{.15f, .12f, .085f}
                          : tint;
      }
      V3 jointTint = tint * .70f + V3{.22f, .19f, .13f};
      if (i == 5 || i == 8)
        jointTint = tint * .56f;
      orb(j[i].point, j[i].radius, jointTint);
      if (parent >= 0) {
        float thickness = i >= skeleton::legSlot(0) ? .50f : .67f;
        capsule(j[parent].point, j[i].point,
                std::min(j[parent].radius * thickness, j[i].radius * 1.55f),
                j[i].radius * .68f, tint * .74f);
      }
    }
  }
  void remains(const KillSite &r) {
    auto frame = remainsFrame(r);
    Axis up = frame.up, base = frame.base, f = frame.forward, side = frame.side;
    double len = frame.length;
    V3 bone{.73f, .64f, .44f};
    for (int k = 0; k < 8; ++k) {
      Axis p = base + f * ((k - 3.5) * .13 * len) + up * (.12 * len);
      orb(p, float(.052 * len), bone);
      capsule(p, p + f * (.14 * len), .036 * len, .032 * len, bone);
      if (k >= 2 && k <= 6)
        for (int sign : {-1, 1}) {
          Axis arch = p + side * (sign * .17 * len) + up * (.08 * len);
          capsule(p, arch, .022 * len, .018 * len, bone);
          capsule(arch, arch - up * (.16 * len) + side * (sign * .045 * len),
                  .018 * len, .009 * len, bone);
        }
    }
    orb(base + f * (.67 * len) + up * (.09 * len), .11 * len, bone);
  }

public:
  SkeletonRenderer() {
    std::vector<Vertex> vertices;
    std::vector<unsigned short> elements;
    constexpr int sides = 12, bands = 4;
    for (int end = 0; end < 2; ++end)
      for (int k = 0; k <= bands; ++k) {
        double angle = (end - 1. + double(k) / bands) * pi * .5;
        for (int s = 0; s < sides; ++s) {
          double lon = 2 * pi * s / sides;
          vertices.push_back(
              {{float(std::cos(angle) * std::cos(lon)), float(std::sin(angle)),
                float(std::cos(angle) * std::sin(lon))},
               float(end)});
          int row = end * (bands + 1) + k;
          if (!row)
            continue;
          unsigned short a = (row - 1) * sides + s,
                         b = (row - 1) * sides + (s + 1) % sides;
          unsigned short c = a + sides, d = b + sides;
          elements.insert(elements.end(), {a, c, b, b, c, d});
        }
      }
    corners = GLsizei(elements.size());
    glCreateVertexArrays(1, &vao);
    glCreateBuffers(1, &mesh);
    glCreateBuffers(1, &indices);
    glCreateBuffers(1, &instances);
    glNamedBufferData(mesh, vertices.size() * sizeof(Vertex), vertices.data(),
                      GL_STATIC_DRAW);
    glNamedBufferData(indices, elements.size() * sizeof(elements[0]),
                      elements.data(), GL_STATIC_DRAW);
    glVertexArrayElementBuffer(vao, indices);
    glVertexArrayVertexBuffer(vao, 0, mesh, 0, sizeof(Vertex));
    glVertexArrayVertexBuffer(vao, 1, instances, 0, sizeof(Instance));
    for (int i = 0; i < 4; ++i) {
      glEnableVertexArrayAttrib(vao, i);
      glVertexArrayAttribFormat(vao, i, 4, GL_FLOAT, GL_FALSE,
                                i ? 16 * (i - 1) : 0);
      glVertexArrayAttribBinding(vao, i, i ? 1 : 0);
    }
    glVertexArrayBindingDivisor(vao, 1, 1);
  }
  ~SkeletonRenderer() {
    glDeleteBuffers(1, &mesh);
    glDeleteBuffers(1, &indices);
    glDeleteBuffers(1, &instances);
    glDeleteVertexArrays(1, &vao);
  }
  void prepare(const MicroHydrator &local, Axis origin, bool debug) {
    batch.clear();
    eye = origin;
    for (auto &a : local.active())
      creature(a);
    for (auto &r : local.carcasses())
      remains(r);
    solid = batch.size();
    if (debug)
      for (auto &a : local.active()) {
        auto &rig = skeleton::rigFor(a.species);
        double scale = a.scale * rig.bodyLength;
        Axis f = a.pose.facing, up = a.pose.normal;
        for (int i = 0; i < rig.legs; ++i) {
          auto &foot = a.pose.feet[i];
          if (!foot.initialized)
            continue;
          Axis fn = skeleton::direction(foot.desired.normal, up);
          Axis ft1 = skeleton::tangent(f, fn), ft2 = wedge(fn, ft1);
          Axis p = foot.desired.point + fn * (.035 * scale);
          capsule(p - ft1 * (.075 * scale), p + ft1 * (.075 * scale),
                  float(.016 * scale), float(.016 * scale), {1.f, .24f, .02f},
                  true);
          capsule(p - ft2 * (.075 * scale), p + ft2 * (.075 * scale),
                  float(.016 * scale), float(.016 * scale), {1.f, .24f, .02f},
                  true);
          if (a.pose.planted(i)) {
            Axis pn = skeleton::direction(foot.planted.normal, up);
            orb(foot.planted.point + pn * (.033 * scale), float(.041 * scale),
                {.02f, .95f, .81f}, true);
          }
        }
        Axis start =
            a.pose.joints[2].point + up * (rig.width * a.scale + .12 * scale);
        arrow(start, f * (.72 * scale), up, float(.018 * scale),
              {1.f, .68f, .02f});
        double spd = skeleton::magnitude(a.velocity);
        double vCap = .95 * scale;
        double vLen = spd > .03 ? vCap * std::tanh((spd * .28) / vCap) : 0.;
        Axis vDelta = vLen > 0. ? a.velocity * (vLen / spd) : Axis{};
        arrow(start + up * (.17 * scale), vDelta, up, float(.018 * scale),
              {.06f, .51f, 1.f});
      }
    total = batch.size();
    if (total)
      glNamedBufferData(instances, total * sizeof(Instance), batch.data(),
                        GL_STREAM_DRAW);
  }
  void drawCasters(const Matrix &vp) {
    if (!solid)
      return;
    caster->use();
    caster->set("lightVP", vp);
    glBindVertexArray(vao);
    glDrawElementsInstanced(GL_TRIANGLES, corners, GL_UNSIGNED_SHORT, nullptr,
                            GLsizei(solid));
    glBindVertexArray(0);
  }
  void draw(const RenderFrame &frame, const SurfaceLighting &light, int height) {
    if (!total)
      return;
    shade->use();
    shade->set("projection", sceneProjection(frame));
    shade->set("minAngularRadius", .85f * std::tan(frame.fov * .5f) / std::max(1, height));
    shade->set("rightDir", frame.right);
    shade->set("upDir", frame.up);
    shade->set("forwardDir", frame.forward);
    shade->set("radial", normalized(eye).render());
    shade->set("altitude", float(skeleton::magnitude(eye) - radius));
    light.apply(*shade, 9);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(sceneDepthFunc(frame));
    glDepthMask(GL_TRUE);
    glDisable(GL_CULL_FACE);
    glBindVertexArray(vao);
    glDrawElementsInstanced(GL_TRIANGLES, corners, GL_UNSIGNED_SHORT, nullptr,
                            GLsizei(total));
    glBindVertexArray(0);
  }
};
} // namespace planet
