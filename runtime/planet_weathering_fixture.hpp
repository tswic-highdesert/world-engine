#pragma once
#include "planet_cliffs.hpp"

namespace planet {
// Temporary scene geometry for the weather studies, never a manifest instance.
class WeatherFixture {
  struct Point {
    V3 p, n;
    float above, kind, tissue, cavity;
  };
  GLuint vao = 0, vertices = 0;
  GLsizei count = 0;
  Axis origin{}, x{}, up{}, z{};
  bool valley = false;
  GLuint wearStats = 0;
  Program solid{R"GLSL(#version 460 core
layout(location=0) in vec3 p;
invariant gl_Position;
uniform mat4 vp;uniform vec3 anchor,axisX,axisY,axisZ;
void main(){gl_Position=vp*vec4(anchor+mat3(axisX,axisY,axisZ)*p,1.);}
)GLSL",
                R"GLSL(#version 460 core
void main(){}
)GLSL"};
  static inline const std::string fragment =
      std::string(R"GLSL(#version 460 core
layout(early_fragment_tests) in;
layout(std430,binding=7) buffer FaceStats { uint count,sunSum,humiditySum,mossSum,bleachSum,wetSum; };
uniform int measureWear;
in vec3 rel,normal,point;in float above,tissue,cavity;flat in int kind;layout(location=0) out vec4 color;
uniform vec3 gateAlong,gateAcross,materialOrigin,eyeInMaterial;
uniform sampler2D outcropStone;
)GLSL") +
      gbuffer::outputs + pbrGLSL + skyProbeGLSL + shadowGLSL + farShadowGLSL + terrainLightGLSL +
      material_texture::stochasticGLSL + gateMaterialGLSL + weatheringGLSL +
      R"GLSL(
void main(){
  vec3 n=normalize(normal),up=gateRadial,albedo;float rough=.8;
  WeatherSample w=weatheringAt(SurfaceQuery(rel,normalize(normal),up,max(.001,above),rel-up*above,kind,cavity,
                            max(length(dFdx(rel)),length(dFdy(rel)))));
  // Integrate the visible masonry face; 10-bit fixed point fits the SSBO
  // sums even when this study fills the whole 1080p viewport.
  if(measureWear!=0 && kind==3 && dot(n,gateAlong)>.99 &&
     point.z>1. && point.z<4.8 && above>.6 && above<3.4){
    atomicAdd(count,1u);
    atomicAdd(sunSum,uint(round(1023.*w.meanSunSheltered)));
    atomicAdd(humiditySum,uint(round(1023.*w.humidity)));
    atomicAdd(mossSum,uint(round(1023.*w.moss)));
    atomicAdd(bleachSum,uint(round(1023.*w.bleach)));
    atomicAdd(wetSum,uint(round(1023.*w.wet)));
  }
  albedo=vec3(0.);
  if(w.sand<1. && kind!=2) dikeSurface(point+vec3(0,240,0),n,albedo,rough);
  if(w.sand<1. && kind==2){
    vec2 uv=point.xy*vec2(1.6,.21);
    float fiber=localScan(outcropStone,uv,false).r;
    albedo=tissue>.9?vec3(.064,.088,.044):mix(vec3(.075,.046,.026),vec3(.19,.119,.064),fiber);
  }
  float f0=1.;applyWeathering(albedo,rough,n,f0,w,kind);
  vec3 view=normalize(-rel),h=normalize(view+sun);
  float nl=max(0.,dot(n,sun)),nv=max(.001,dot(n,view)),a=rough*rough;
  vec3 fresnel=fresnelSchlick(vec3(.035*f0),max(0.,dot(h,view)));
  vec3 direct=(albedo*(1.-fresnel)+fresnel*PI*distributionGGX(max(dot(n,h),0.),a)*visibilityGGX(nv,nl,a))*nl;
  vec3 light=sunColorAt(up,240.);
  vec3 radiance=direct*light*terrainShadow(rel,n,up,240.)+
    surfaceAmbient(albedo,vec3(.035*f0),rough,n,view,up,.86);
  if(w.humidity>.75){
    // Humid forest floor returns diffuse daylight to vertical surfaces.
    // Use the same canopy opening that shades nearby terrain and foliage.
    float opening=canopyOpening(rel,up,sun);
    float groundView=.5*(1.-dot(n,up));
    radiance+=albedo*vec3(.22,.29,.12)*groundView*smoothstep(.75,.95,w.humidity)*
              (skyIrradiance(up,up,sun)+light*max(0.,dot(up,sun))*opening);
  }
  storeMaterial(albedo,n);
  color=vec4(radiance,1.);
}
)GLSL";
  Program shade{R"GLSL(#version 460 core
layout(location=0) in vec3 p;layout(location=1) in vec3 n;layout(location=2) in vec3 data;
layout(location=3) in float occluded;
invariant gl_Position;
uniform mat4 vp;uniform vec3 anchor,axisX,axisY,axisZ;
out vec3 rel,normal,point;out float above,tissue,cavity;flat out int kind;
void main(){mat3 basis=mat3(axisX,axisY,axisZ);rel=anchor+basis*p;point=p;normal=basis*n;
  above=data.x;tissue=data.z;cavity=occluded;kind=int(data.y);gl_Position=vp*vec4(rel,1.);}
)GLSL",
                fragment.c_str()};
  void draw(Program &p, const RenderFrame &f, const Matrix &vp) const {
    p.set("vp", vp);
    p.set("anchor", (origin - f.eyeD).render());
    p.set("axisX", x.render());
    p.set("axisY", up.render());
    p.set("axisZ", z.render());
    glDisable(GL_CULL_FACE);
    glBindVertexArray(vao);
    glDrawArrays(GL_TRIANGLES, 0, count);
    glBindVertexArray(0);
  }

public:
  static constexpr bool testFixture = true;
  WeatherFixture(const Surface &surface, const std::string &shot) {
    valley = shot == "weather-valley-sun" || shot == "weather-valley-shade";
    if (valley) {
      // Opposing surveyed banks of a monsoon gully, 300 m apart.
      Axis centre = normalized(axis(jungleRegion()));
      Axis east = normalized(wedge({0, 0, 1}, centre));
      Axis north = wedge(centre, east);
      double side = shot == "weather-valley-sun" ? 1. : -1.;
      up = normalized(centre * radius + east * (-2720.) +
                      north * (-1020. + side * 150.));
      origin = up * (radius + surface.field().elevation(up));
      x = normalized(north - up * inner(north, up)) * -side;
      z = normalized(wedge(x, up));
    } else {
      Axis desert = normalized(axis(desertRegion()));
      Axis east = normalized(wedge({0, 0, 1}, desert)),
           north = wedge(desert, east);
      double best = 1e30;
      for (int i = -4; i <= 4; i++)
        for (int j = -4; j <= 4; j++) {
          Axis d = normalized(desert * radius + east * (-300. + i * 20) +
                              north * (-2400. + j * 20));
          double height = surface.field().elevation(d), grade = 0;
          for (double dx : {-5., 5.})
            for (double dz : {-5., 5.})
              grade = std::max(
                  grade, std::abs(surface.field().elevation(normalized(
                                      d * radius + east * dx + north * dz)) -
                                  height));
          if (height > 8 && grade < best) {
            up = d;
            origin = d * (radius + height);
            best = grade;
          }
        }
      if (best == 1e30)
        throw std::runtime_error("No dry site for weather fixture");
      Axis w = axis(windBearing(desertRegion(), 72));
      w = normalized(w - up * inner(up, w));
      Axis side = normalized(wedge(w, up));
      x = normalized(side - w);
      z = normalized((side + w) * -1);
    }
    auto sampleBed = [&](float u, float v) {
      return float(
          surface.field().elevation(normalized(origin + x * u + z * v)) -
          (std::sqrt(inner(origin, origin)) - radius));
    };
    float gx = (sampleBed(4, 0) - sampleBed(-4, 0)) * .125f,
          gz = (sampleBed(0, 4) - sampleBed(0, -4)) * .125f;
    auto bed = [&](float u, float v) { return u * gx + v * gz; };
    std::vector<Point> mesh;
    // Cavity follows the cliff and prop shaders: one minus baked sky.
    auto emit = [&](V3 p, V3 n, float kind, float tissue = 0,
                    float cavity = .08f) {
      float above = p.y;
      p.y += bed(p.x, p.z);
      mesh.push_back({p, n, above, kind, tissue, cavity});
    };
    auto box = [&](V3 lo, V3 hi) {
      for (int axis = 0; axis < 3; axis++)
        for (int side = 0; side < 2; side++) {
          V3 n{};
          float sign = side ? 1.f : -1.f;
          if (axis == 0)
            n.x = sign;
          else if (axis == 1)
            n.y = sign;
          else
            n.z = sign;
          for (int k : {0, 1, 3, 0, 3, 2}) {
            std::array<int, 3> corner{};
            corner[axis] = side;
            corner[(axis + 1) % 3] = k & 1;
            corner[(axis + 2) % 3] = k >> 1;
            emit({corner[0] ? hi.x : lo.x, corner[1] ? hi.y : lo.y,
                  corner[2] ? hi.z : lo.z},
                 n, 3);
          }
        }
    };
    if (valley) {
      box({-.65f, -.25f, -.9f}, {0, 3.75f, 6});
    } else {
      box({-.6f, -.15f, -.6f}, {5.4f, 8.85f, 0});
      box({-.6f, -.15f, 0}, {0, 8.85f, 6});
    }
    if (!valley &&
        (shot.rfind("weather-seq-", 0) == 0 || shot == "weather-lod"))
      box({2.85f, 2.35f, -.10f}, {5.15f, 2.70f, 1.5f});
    auto append = [&](const rocks::Form &form, V3 pos, float scale, int kind) {
      const auto &mesh = form.detail[0];
      // Root each complete object once; retain its original sculpted
      // silhouette.
      float root = bed(pos.x, pos.z);
      for (auto i : mesh.indices) {
        auto &v = mesh.vertices[i];
        V3 p = pos + v.pos * scale;
        p.y += root - bed(p.x, p.z);
        emit(p, v.normal, float(kind), v.feature,
             kind == 1 ? std::clamp(1.f - v.sky, 0.f, 1.f) : .08f);
      }
    };
    Axis west = normalized(wedge(up, {0, 0, 1}));
    append(rocks::basalt(rocks::Colonnade::Prow, 37),
           valley ? V3{.85f, -.10f, 5.5f}
                  : V3{float(4 * inner(west, x)), -.10f,
                       float(4 * inner(west, z))},
           .22f, 1);
    append(emergentTreeMesh(),
           valley ? V3{.8f, -.05f, -.65f} : V3{1.45f, -.05f, 2.25f},
           valley ? 4.f : 5.4f, 2);
    if (valley) {
      glCreateBuffers(1, &wearStats);
      glNamedBufferStorage(wearStats, 6 * sizeof(GLuint), nullptr,
                           GL_DYNAMIC_STORAGE_BIT);
    }
    count = GLsizei(mesh.size());
    glCreateVertexArrays(1, &vao);
    glCreateBuffers(1, &vertices);
    glNamedBufferStorage(vertices, GLsizeiptr(mesh.size() * sizeof(Point)),
                         mesh.data(), 0);
    glVertexArrayVertexBuffer(vao, 0, vertices, 0, sizeof(Point));
    for (int i = 0; i < 3; i++) {
      glEnableVertexArrayAttrib(vao, i);
      glVertexArrayAttribBinding(vao, i, 0);
      glVertexArrayAttribFormat(vao, i, 3, GL_FLOAT, GL_FALSE, i * sizeof(V3));
    }
    glEnableVertexArrayAttrib(vao, 3);
    glVertexArrayAttribBinding(vao, 3, 0);
    glVertexArrayAttribFormat(vao, 3, 1, GL_FLOAT, GL_FALSE, 3 * sizeof(V3));
  }
  ~WeatherFixture() {
    glDeleteVertexArrays(1, &vao);
    glDeleteBuffers(1, &vertices);
    glDeleteBuffers(1, &wearStats);
  }
  Axis site(float u, float v) const {
    return normalized(origin + x * u + z * v);
  }
  void reportWear() const {
    if (!wearStats)
      return;
    std::array<GLuint, 6> sums{};
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glGetNamedBufferSubData(wearStats, 0, sizeof(sums), sums.data());
    double scale = 1. / (1023. * std::max(1u, sums[0]));
    std::cerr << "weather valley samples=" << sums[0]
              << " meanSunSheltered=" << sums[1] * scale
              << " humidity=" << sums[2] * scale << " moss=" << sums[3] * scale
              << " bleach=" << sums[4] * scale << " wet=" << sums[5] * scale
              << '\n';
  }
  Axis normalAlongX() const { return x; }
  Axis normalAlongZ() const { return z; }
  bool isValley() const { return valley; }
  void place(FlightFrame &camera, const std::string &shot) const {
    Axis focus = origin + x * 1.1 + z * .9 + up * 1.4;
    Axis eye = origin + x * 7.2 + z * 5.4 + up * 1.7;
    if (valley) {
      focus = origin + z * 2.3 + up * 1.8;
      eye = origin + x * 8.6 + z * 4.5 + up * 3.3;
    }
    if (shot == "weather-corner-close") {
      eye = origin + x * .20 + z * .15 + up * .16;
      focus = eye + x * 1.8 - z * .07 + up * .31;
    }
    if (shot == "weather-corner-60m" || shot == "weather-corner-800m" ||
        shot == "weather-corner-3km") {
      double range = shot == "weather-corner-60m" ? 60. :
                     shot == "weather-corner-800m" ? 800. : 3000.;
      eye = focus + normalized(x * .6 + z * .6 + up * .53) * range;
    }
    Axis d = normalized(eye), aim = normalized(focus - eye);
    camera.place(d.render(), std::sqrt(inner(eye, eye)) - radius, aim.render(),
                 std::asin(inner(aim, d)));
  }
  void caster(const RenderFrame &f, const Matrix &vp) {
    solid.use();
    draw(solid, f, vp);
  }
  static Matrix viewProjection(const RenderFrame &f) {
    auto r = f.right, u = f.up, v = f.forward;
    Matrix view{
        {r.x, u.x, -v.x, 0, r.y, u.y, -v.y, 0, r.z, u.z, -v.z, 0, 0, 0, 0, 1}};
    return sceneProjection(f) * view;
  }
  void depth(const RenderFrame &f) {
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    caster(f, viewProjection(f));
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
  }
  void render(const RenderFrame &f, const SurfaceLighting &light, GLuint stone,
              GLuint relief) {
    shade.use();
    light.apply(shade, 9);
    shade.set("gateAlong", x.render());
    shade.set("gateAcross", z.render());
    shade.set("gateRadial", up.render());
    shade.set("measureWear", int(valley));
    if (valley) {
      GLuint zero = 0;
      glClearNamedBufferData(wearStats, GL_R32UI, GL_RED_INTEGER,
                             GL_UNSIGNED_INT, &zero);
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, wearStats);
    }
    shade.set("outcropStone", 5);
    shade.set("gateRelief", 8);
    glBindTextureUnit(5, stone);
    glBindTextureUnit(8, relief);
    glDepthFunc(GL_EQUAL);
    glDepthMask(GL_FALSE);
    draw(shade, f, viewProjection(f));
    if (valley)
      glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, 0);
    glDepthMask(GL_TRUE);
    glDepthFunc(sceneDepthFunc(f));
  }
};
} // namespace planet
