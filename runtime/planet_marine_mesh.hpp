#pragma once
#include "planet_marine_physics.hpp"
#include "planet_marine_light.hpp"
#include "planet_ocean_optics.hpp"
#include <vector>
namespace planet::marine {
enum Model {
  Vessel,
  Submersible,
  ShoalFish,
  Ray,
  NoduleMesh,
  DredgeHead,
  ModelCount
};
struct MarineVertex {
  V3 p, n, c;
};
struct MarineMesh {
  std::vector<MarineVertex> vertices;
  void tri(V3 a, V3 b, V3 c, V3 color) {
    V3 n = cross(b - a, c - a);
    if (dot(n, n) < 1.e-14f)
      return;
    n = unit(n);
    for (V3 p : {a, b, c})
      vertices.push_back({p, n, color});
  }
  void quad(V3 a, V3 b, V3 c, V3 d, V3 color) {
    tri(a, b, c, color);
    tri(a, c, d, color);
  }
  void box(V3 c, V3 r, V3 color) {
    V3 v[8];
    for (int i = 0; i < 8; i++)
      v[i] = c + V3{(i & 1) ? r.x : -r.x, (i & 2) ? r.y : -r.y,
                    (i & 4) ? r.z : -r.z};
    for (auto f : std::array<std::array<int, 4>, 6>{{{0, 1, 3, 2},
                                                     {4, 6, 7, 5},
                                                     {0, 4, 5, 1},
                                                     {2, 3, 7, 6},
                                                     {0, 2, 6, 4},
                                                     {1, 5, 7, 3}}})
      quad(v[f[0]], v[f[1]], v[f[2]], v[f[3]], color);
  }
  void tube(V3 a, V3 b, float radius, V3 col, int sides = 8) {
    V3 n = unit(b - a),
       u = unit(cross(n, std::abs(n.y) < .85f ? V3{0, 1, 0} : V3{1, 0, 0})),
       v = cross(n, u);
    for (int i = 0; i < sides; i++) {
      auto ring = [&](int j) {
        float t = float(2 * pi * j / sides);
        return (u * std::cos(t) + v * std::sin(t)) * radius;
      };
      V3 x = ring(i), y = ring(i + 1);
      quad(a + x, a + y, b + y, b + x, col);
      tri(b, b + x, b + y, col);
    }
  }
  // Longitudinal sections carry separate dorsal, flank and belly colours.
  template <class Surface> void skin(int rows, int around, Surface surface) {
    for (int i = 0; i < rows; ++i)
      for (int j = 0; j < around; ++j) {
        auto a = surface(double(i) / rows, 2 * pi * j / around);
        auto b = surface(double(i + 1) / rows, 2 * pi * j / around);
        auto c = surface(double(i + 1) / rows, 2 * pi * (j + 1) / around);
        auto d = surface(double(i) / rows, 2 * pi * (j + 1) / around);
        for (auto k : {a, d, c, a, c, b})
          vertices.push_back(k);
      }
  }
  void pod(V3 c, V3 r, V3 back, V3 side, V3 belly, int rows = 24,
           int around = 24) {
    skin(rows, around, [&](double u, double a) {
      double phi = pi * u, s = std::sin(phi), h = std::sin(a), w = std::cos(a);
      V3 p{float(s * w), float(s * h), float(-std::cos(phi))};
      V3 color = h > .28 ? back : h < -.34 ? belly : side;
      return MarineVertex{c + V3{p.x * r.x, p.y * r.y, p.z * r.z},
                          unit({p.x / r.x, p.y / r.y, p.z / r.z}), color};
    });
  }
  void vessel() {
    const V3 iron{.08, .10, .11}, ivory{.69, .63, .49}, red{.54, .105, .044},
        glass{.045, .12, .15};
    auto section = [](double u) {
      float z = float(-9. + 17. * u),
            w = float(2.6 * std::min(1., std::sqrt(u) * 2.12) * (1. - .16 * u));
      float fore = std::exp(-float(u) * 11.f), aft = std::pow(float(u), 7.f);
      float keel = -1.55f + .98f * fore + .54f * aft,
            foot = z + 1.15f * fore - .45f * aft;
      float deck = 1.66f + float(.82 * std::exp(-7. * u));
      return std::array<V3, 8>{{{-w, deck, z},
                                {-w * .98f, .35f, z},
                                {-w * .88f, keel * .59f, foot},
                                {-w * .33f, keel, foot + .34f * fore},
                                {w * .33f, keel, foot + .34f * fore},
                                {w * .88f, keel * .59f, foot},
                                {w * .98f, .35f, z},
                                {w, deck, z}}};
    };
    for (int i = 0; i < 32; i++) {
      auto a = section(i / 32.), b = section((i + 1) / 32.);
      for (int j = 0; j < 8; j++)
        quad(a[j], a[(j + 1) % 8], b[(j + 1) % 8], b[j],
             j == 7               ? iron
             : (j == 0 || j == 6) ? red
                                  : V3{.104, .083, .077});
    }
    auto end = section(1.);
    for (int j = 1; j < 7; j++)
      tri(end[0], end[j], end[j + 1], red);
    box({0, 2.32f, -.8f}, {1.94f, .75f, 2.65f}, ivory);
    box({0, 3.53f, -1.26f}, {1.79f, .55f, 1.78f}, ivory);
    box({0, 4.14f, -1.26f}, {1.94f, .11f, 1.91f}, red);
    for (int j = -2; j <= 2; j++)
      box({j * .65f, 3.64f, -3.057f}, {.265f, .32f, .026f}, glass);
    for (float s : {-1.f, 1.f})
      for (int j = 0; j < 4; j++)
        box({s * 1.80f, 3.64f, -2.57f + j * .85f}, {.035f, .32f, .34f}, glass);
    tube({0, 4.2f, .1f}, {0, 7.12f, .1f}, .086f, ivory);
    tube({-1.35f, 5.87f, .1f}, {1.35f, 5.87f, .1f}, .066f, iron);
    box({0, 6.76f, .1f}, {.82f, .11f, .15f}, ivory);
    for (float s : {-1.f, 1.f}) {
      V3 prev{};
      for (int j = 0; j <= 14; j++) {
        auto corner = section(.045 + .94 * j / 14.)[s < 0 ? 0 : 7];
        V3 top = corner + V3{0, .82f, 0};
        tube(corner, top, .044f, ivory);
        if (j)
          tube(prev, top, .048f, ivory);
        prev = top;
      }
      pod({s * 1.7f, 2.05f, 3.5f}, {.32f, .34f, 1.15f}, ivory, ivory, iron);
      tube({s * 1.4f, 1.7f, 4.7f}, {s * 1.4f, 4.5f, 5.8f}, .13f, red);
    }
    // Companionway doors, opening ports, rubbing strakes, lifebelts and
    // the working-deck trawl winch are all modelled at metre scale.
    for (float side : {-1.f, 1.f}) {
      for (int j = 0; j < 5; j++)
        pod({side * 1.945f, 2.45f, -2.65f + j * .73f}, {.035f, .16f, .20f},
            glass, glass, glass, 12, 12);
      box({side * 1.96f, 2.25f, 1.37f}, {.035f, .58f, .32f}, iron);
      box({side * 2.01f, 2.45f, 1.37f}, {.028f, .18f, .20f}, glass);
      for (int j = 0; j < 16; j++) {
        float a = float(2 * pi * j / 16), b = float(2 * pi * (j + 1) / 16);
        tube({side * 1.99f, 2.59f + .32f * std::cos(a),
              -.9f + .32f * std::sin(a)},
             {side * 1.99f, 2.59f + .32f * std::cos(b),
              -.9f + .32f * std::sin(b)},
             .091f, (j / 2) % 2 ? red : ivory);
      }
      for (int j = 1; j < 32; j++) {
        auto a = section((j - 1) / 32.)[side < 0 ? 0 : 7],
             b = section(j / 32.)[side < 0 ? 0 : 7];
        tube(a - V3{0, .26f, 0}, b - V3{0, .26f, 0}, .086f, iron);
      }
      for (float z : {-6.f, 3.f, 6.f})
        box({side * 1.85f, 1.95f, z}, {.105f, .11f, .24f}, iron);
    }
    tube({-.86f, 2.41f, 4.25f}, {.86f, 2.41f, 4.25f}, .41f, iron, 20);
    for (int i = 0; i < 13; i++)
      tube({-.75f + .115f * i, 2.41f, 4.25f}, {-.71f + .115f * i, 2.41f, 4.25f},
           .43f, ivory, 18);
    for (float side : {-1.f, 1.f})
      tube({0, 6.68f, 0}, {side * 1.5f, 3.1f, 1.57f}, .022f, iron);
    tube({-1.4f, 4.5f, 5.8f}, {1.4f, 4.5f, 5.8f}, .14f, red);
    box({0, 2.1f, 4.25f}, {.85f, .38f, .62f}, iron);
  }
  void submarine() {
    V3 oxide{.55, .24, .048}, graphite{.067, .093, .102}, glass{.055, .23, .26},
        ivory{.62, .61, .48};
    pod({0, 0, 0}, {1.48f, 1.39f, 7.2f}, oxide, ivory, graphite, 38, 32);
    pod({0, 1.3f, -1.38f}, {.58f, .93f, 1.72f}, oxide, oxide, graphite);
    for (float s : {-1.f, 1.f}) {
      pod({s * .66f, .62f, -5.30f}, {.47f, .41f, .88f}, glass, glass, graphite);
      pod({s * .82f, -.12f, -5.48f}, {.21f, .19f, .25f}, {1.9f, 2.f, 1.8f},
          {1.4f, 1.5f, 1.3f}, ivory);
      for (float z : {-2.4f, 4.95f}) {
        V3 a{s * .55f, 0, z - .70f}, b{s * 3.0f, -.1f, z + .16f},
            c{s * 2.7f, -.14f, z + .72f}, d{s * .6f, 0, z + .7f};
        quad(a, b, c, d, oxide);
        quad(a + V3{0, -.13f, 0}, b, c, d + V3{0, -.13f, 0}, graphite);
      }
      tube({s * .40f, 1.9f, -1.2f}, {s * .40f, 2.9f, -1.2f}, .068f, graphite);
    }
    // Pressure-hull bands and bolted inspection ports follow the ellipsoid.
    for (float z : {-3.7f, -.6f, 2.15f, 4.2f}) {
      float taper = std::sqrt(1.f - z * z / (7.2f * 7.2f));
      for (int i = 0; i < 32; i++) {
        auto ring = [&](int k) {
          float a = float(2 * pi * k / 32);
          return V3{1.49f * taper * std::cos(a), 1.40f * taper * std::sin(a),
                    z};
        };
        tube(ring(i), ring(i + 1), .043f, graphite);
      }
    }
    for (float side : {-1.f, 1.f}) {
      for (float z : {-2.85f, -1.85f, 0.9f}) {
        float x = side * 1.45f * std::sqrt(1.f - z * z / (7.2f * 7.2f));
        tube({x * .96f, .22f, z}, {x * 1.028f, .22f, z}, .247f, graphite, 20);
        tube({x * 1.028f, .22f, z}, {x * 1.04f, .22f, z}, .178f, glass, 20);
      }
      pod({side * 1.33f, -.39f, 2.5f}, {.39f, .38f, 1.56f}, oxide, graphite,
          graphite);
      tube({side * 1.02f, .86f, -3.1f}, {side * 1.02f, 1.40f, -2.92f}, .056f,
           ivory);
      tube({side * 1.02f, 1.40f, -2.92f}, {side * 1.08f, 1.42f, .8f}, .064f,
           ivory);
      tube({side * 1.08f, 1.42f, .8f}, {side * 1.08f, .84f, 1.f}, .056f, ivory);
    }
    tube({0, 2.f, -1.45f}, {0, 2.17f, -1.45f}, .47f, graphite, 20);
    tri({0, 0, 4.4f}, {0, 2.5f, 6.2f}, {0, 0, 6.8f}, oxide);
    for (int j = 0; j < 5; j++) {
      float a = float(2 * pi * j / 5);
      tri({0, 0, 6.83f}, {std::cos(a) * 1.06f, std::sin(a) * 1.06f, 7.26f},
          {std::cos(a + .6f) * .61f, std::sin(a + .6f) * .61f, 6.89f},
          graphite);
    }
  }
  void fish() {
    V3 dorsal{.045, .21, .25}, silver{.48, .71, .64}, gold{.73, .46, .09};
    pod({0, 0, -.06f}, {.085f, .14f, .40f}, dorsal, silver, {.64, .65, .48});
    for (float s : {-1.f, 1.f}) {
      tri({0, 0, .26f}, {0, s * .20f, .55f}, {0, s * .02f, .43f}, gold);
      tri({s * .07f, 0, -.14f}, {s * .24f, -.07f, .03f},
          {s * .06f, -.038f, .07f}, dorsal);
      pod({s * .064f, .042f, -.298f}, {.018f, .022f, .024f}, {.018, .025, .021},
          {.012, .013, .01}, {.025, .025, .025}, 8, 8);
    }
    tri({0, .1f, -.15f}, {0, .23f, -.075f}, {0, .09f, .19f}, gold);
  }
  void ray() {
    V3 back{.095, .16, .18}, belly{.63, .60, .48};
    pod({0, 0, 0}, {.48f, .21f, 1.15f}, back, back, belly);
    for (float s : {-1.f, 1.f}) {
      auto wing = [&](double u, double v) {
        return V3{
            float(s * (.17 + 2.07 * u)),
            float(.1 * std::sin(pi * v) * (1. - u)),
            float(-.97 + 1.48 * u + v * (1. - u * .96) * (1.96 - .5 * u))};
      };
      for (int i = 0; i < 18; i++)
        for (int j = 0; j < 9; j++)
          quad(wing(i / 18., j / 9.), wing((i + 1) / 18., j / 9.),
               wing((i + 1) / 18., (j + 1) / 9.), wing(i / 18., (j + 1) / 9.),
               back * (.87f + .13f * std::cos(float(i + j) * .73f)));
      pod({s * .22f, .088f, -.84f}, {.12f, .105f, .48f}, back, back, belly);
    }
    for (int i = 0; i < 12; i++)
      tube({0, 0, .72f + i * .18f}, {0, 0, .90f + i * .18f},
           .086f * (1. - i / 13.f), back);
  }
  void dredge() {
    V3 steel{.16, .18, .17}, ochre{.46, .24, .07}, rubber{.054, .064, .06};
    box({0, .17f, 0}, {.73f, .12f, .38f}, ochre);
    for (int i = -4; i <= 4; i++)
      tube({.145f * i, .15f, -.34f}, {.145f * i, .035f, -.62f}, .044f, steel);
    for (float s : {-1.f, 1.f}) {
      tube({s * .68f, .12f, -.49f}, {s * .68f, .08f, .51f}, .075f, steel);
      tube({s * .52f, .23f, 0}, {s * .22f, .65f, .5f}, .056f, steel);
    }
    auto pipe = [](float t) {
      return V3{.10f + 4.2f * t, .36f + 1.6f * t * t,
                .21f + 1.3f * t - 3.6f * t * t};
    };
    for (int i = 0; i < 22; i++)
      tube(pipe(i / 22.f), pipe((i + 1) / 22.f), i % 3 ? .18f : .20f,
           i % 3 ? rubber : steel, 14);
  }
  void nodule() {
    skin(10, 16, [&](double u, double a) {
      V3 n{float(std::sin(pi * u) * std::cos(a)), float(std::cos(pi * u)),
           float(std::sin(pi * u) * std::sin(a))};
      float r =
          .26f + .039f * std::sin(4 * n.x + 5 * n.z) * std::cos(8 * n.y - n.x);
      float c = .65f + .28f * std::cos(7 * n.y + 3 * n.z);
      return MarineVertex{{n.x * r * 1.25f, n.y * r * .74f, n.z * r},
                          n,
                          V3{.145f, .095f, .067f} * c};
    });
  }
};
struct Instance {
  V3 p, x, y, z;
  float phase;
};
inline constexpr char swimSkinGLSL[] = R"GLSL(
    // Seven spinal joints. The caudal joint trails the head by one cycle.
    vec2 joint(float k,float t) {float w=k/6.;return vec2(w*w*sin(t-k*.66),w*w*cos(t-k*.66));}
    void swimSkin(inout vec3 p,inout vec3 n,int model,float clockTime,float phase,float stroke){
      if(model==2 || model==3) {
        bool ray=model==3;float t=clockTime*(ray?2.4:8.7)+phase;
        float j=clamp(ray?(p.z+1.2)*1.43:(p.z+.46)*5.8,0.,5.999);
        vec2 bend=mix(joint(floor(j),t),joint(floor(j)+1.,t),fract(j));
        p.x+=bend.x*(ray?.37:.13)*stroke;
        if(ray){
          float span=abs(p.x)/2.25;
          p.y+=.62*span*span*sin(t-1.6*span-p.z*.63);
          n.x-=sign(p.x)*.51*span*sin(t-1.6*span-p.z*.63);
        }else n.z-=.20*bend.y*n.x;
      }
    }
)GLSL";
class MarineRenderer {
  const std::string vertexSource = std::string(R"GLSL(#version 460 core
    layout(location=0) in vec3 vertex;
    layout(location=1) in vec3 normal;
    layout(location=2) in vec3 color;
    layout(location=3) in vec3 at;
    layout(location=4) in vec3 axisX;
    layout(location=5) in vec3 axisY;
    layout(location=6) in vec3 axisZ;
    layout(location=7) in float phase;
    uniform mat4 projection;
    uniform vec3 forwardDir,upDir,rightDir;
    uniform int model; uniform float clockTime,stroke;
    out vec3 pigment,worldN,rel,local;flat out int kind;flat out float variety;
  )GLSL") + swimSkinGLSL + R"GLSL(
    void main(){
      vec3 p=vertex,n=normal;local=p;kind=model;variety=fract(phase*.381);
      swimSkin(p,n,model,clockTime,phase,stroke);
      mat3 basis=mat3(axisX,axisY,axisZ);
      rel=at+basis*p;worldN=normalize(basis*n);pigment=color;
      gl_Position=projection*vec4(dot(rel,rightDir),dot(rel,upDir),-dot(rel,forwardDir),1);
    }
  )GLSL";
  const std::string fragmentSource =
      std::string("#version 460 core\n") + gbuffer::outputs + field::transmissionGLSL +
      field::bandRGBGLSL + marineLightGLSL + R"GLSL(
    in vec3 worldN,pigment,rel,local;flat in int kind;flat in float variety;
    uniform vec3 sun,radial;uniform float eyeDepth,clockTime;
    layout(location=0) out vec4 color;
    // Integer-hashed value noise: no period on a hull and exact on every
    // GL 4.6 driver.
    uvec3 pcg3(uvec3 v){
      v=v*1664525u+1013904223u;
      v.x+=v.y*v.z; v.y+=v.z*v.x; v.z+=v.x*v.y; v^=v>>16u;
      v.x+=v.y*v.z; v.y+=v.z*v.x; v.z+=v.x*v.y;
      return v;
    }
    float lattice(ivec3 c){return float(pcg3(uvec3(c)).x)*(1./4294967295.);}
    float noise(vec3 x){
      ivec3 c=ivec3(floor(x)); vec3 f=fract(x), u=f*f*f*(f*(f*6.-15.)+10.);
      return mix(mix(mix(lattice(c),lattice(c+ivec3(1,0,0)),u.x),
                     mix(lattice(c+ivec3(0,1,0)),lattice(c+ivec3(1,1,0)),u.x),u.y),
                 mix(mix(lattice(c+ivec3(0,0,1)),lattice(c+ivec3(1,0,1)),u.x),
                     mix(lattice(c+ivec3(0,1,1)),lattice(c+ivec3(1,1,1)),u.x),u.y),u.z);
    }
    const mat3 octaveTurn=mat3(0.,.80,.60,-.80,.36,-.48,-.60,-.48,.64)*2.03;
    float fbm(vec3 x){
      float sum=0.,amp=.5;
      for(int o=0;o<4;++o){sum+=amp*noise(x);x=octaveTurn*x;amp*=.5;}
      return sum/.9375;
    }
    float ggx(float NoH,float a){float a2=a*a,d=NoH*NoH*(a2-1.)+1.;return a2/(3.14159265*d*d);}
    float smith(float NoV,float NoL,float a){float k=.5*a;return .25/((NoV*(1.-k)+k)*(NoL*(1.-k)+k));}
    // Painted steel, glass and manganese crust. Kinds 0 vessel, 1
    // submersible, 4 nodule, 5 dredge crawler.
    vec3 hull(vec3 n,vec3 v,vec3 c,float caustic){
      const float waterline=.82;
      bool glass=c.g>2.*c.r && c.b>2.*c.r;
      float size=kind==5?5.:kind==4?7.:1.;
      vec3 wp=local*size+variety*37.1;
      float broad=fbm(wp*.55),fine=fbm(wp*3.1+5.3);
      // Run-off streaks fall down the vessel and crawler and stream aft
      // along the submersible.
      vec3 sp=kind==1?vec3(local.x*5.,local.y*5.,local.z*.3):vec3(local.x*5.,local.y*.45,local.z*5.)*size;
      float grime=smoothstep(.48,.86,fbm(sp+variety*11.));
      float chip=smoothstep(.66,.73,.7*fbm(wp*1.9+17.)+.3*fine);
      float metal=glass||kind==0||kind==4?0.:chip*(kind==5?.9:.7);
      vec3 base=c*(.80+.32*broad)*(.88+.18*fine)*(1.-.28*grime);
      if(kind==0){
        // Antifouling below the boot-top, salt dried onto the topsides.
        base=mix(base,vec3(.045,.065,.066),.65*(1.-smoothstep(-.7,.38,local.y)));
        base+=vec3(.20,.18,.14)*exp(-abs(local.y-1.02)*22.)*(.7+.3*fine);
        float salt=smoothstep(.56,.82,fbm(wp*1.3+3.))*smoothstep(1.1,1.7,local.y)*(1.-smoothstep(2.4,3.6,local.y));
        base=mix(base,vec3(.50,.48,.44)*(.8+.3*fine),.32*salt);
      }
      if(kind==4) base=c*(.85+.95*broad)*(.80+.35*fine);
      float rough=mix(.40,.80,.6*broad+.4*fine)+.16*grime;
      vec3 bare=kind==1?vec3(.46,.44,.41):vec3(.40,.34,.27);
      if(glass){base=c;rough=.07;grime=0.;}
      if(kind==4) rough=.88;
      rough=mix(rough,.28+.18*fine,metal);
      vec3 albedo=base*(1.-metal);
      vec3 F0=mix(vec3(.04),bare,metal);
      float below=kind==0?waterline-local.y:eyeDepth-dot(rel,radial);
      float wet=1.;
      if(kind==0){
        // Spray soaks the topsides, heaviest at the wash line and the bow.
        float wash=exp(-max(0.,local.y-waterline)*.9);
        float bow=smoothstep(-1.5,-7.5,local.z);
        wet=clamp(.55+.45*wash+.35*bow*smoothstep(3.2,1.,local.y),0.,1.);
      }
      if(!glass){
        albedo*=1.-.30*wet;
        rough=mix(rough,.10+.12*fine,.80*wet*(1.-.6*metal));
      }
      if(kind==4 || kind==5){
        // Settled silt dusts the upward faces, tying them into the bed.
        float dust=smoothstep(.30,.92,dot(n,radial))*(.35+.65*fine)*(kind==4?.75:.40);
        albedo=mix(albedo,vec3(.30,.29,.22),dust);
        rough=mix(rough,.95,dust);
        F0=mix(F0,vec3(.04),dust);
      }
      float a=max(rough*rough,.004);
      float NoV=max(dot(n,v),1e-3),NoL=max(dot(n,sun),0.);
      vec3 h=normalize(v+sun);
      vec3 F=F0+(1.-F0)*pow(1.-max(dot(v,h),0.),5.);
      vec3 Fenv=F0+(max(vec3(1.-rough),F0)-F0)*pow(1.-NoV,5.);
      float facing=max(0.,dot(n,radial));
      vec3 sunAir=vec3(.98,.90,.79),skyAir=vec3(.18,.20,.23);
      vec3 r=reflect(-v,n);
      float up=dot(r,radial);
      vec3 env=mix(skyAir*.45,skyAir*2.6,smoothstep(-.18,.35,up));
      vec3 air=albedo*(1.-F)*(skyAir*(.65+.35*facing)+sunAir*(.32+.81*NoL))+
               sunAir*ggx(max(dot(n,h),0.),a)*smith(NoV,NoL,a)*F*NoL*1.6+
               env*Fenv*(1.-.75*rough);
      // Below the surface, daylight reaching the hull has crossed the water
      // above it, band by band. The vessel works in storm-churned water.
      vec4 column=kind==0?vec4(.25,.55,0.,0.):vec4(.10,.03,0.,0.);
      float sunPath=max(0.,below)/max(.35,dot(sun,radial));
      vec3 downSun=bandRGB(transmission(sunPath,column.x,column.y));
      vec3 downSky=bandRGB(transmission(max(0.,below)*1.2,column.x,column.y));
      // Deep hulls take the seabed's light level; the vessel's keel stays
      // dark under churned water.
      float surfaceLoss=kind==0?.62:2.3;
      vec3 sea=albedo*surfaceLoss*(sunAir*downSun*(.25+.75*NoL)*caustic+skyAir*1.5*downSky*(.55+.45*facing))+
               surfaceLoss*sunAir*downSun*ggx(max(dot(n,h),0.),a*1.6+.02)*smith(NoV,NoL,a)*F*NoL*.6;
      vec3 L=mix(air,sea,smoothstep(-.05,.30,below));
      if(kind==0){
        // Whitewater climbs the hull at the wash line and is thrown up the
        // bow. Broken by drifting noise so it never bands.
        float t=clockTime;
        float bowness=smoothstep(-2.,-8.,local.z);
        float surge=fbm(vec3(local.z*.45-t*.35,t*.21,local.x*.45));
        float reach=(.22+1.35*bowness)*(.45+1.1*surge);
        float churn=fbm(vec3(local.z*1.6-t*1.1,local.y*2.4+t*.7,local.x*1.6+t*.3));
        float lace=fbm(vec3(local.z*5.3+t*.6,local.y*6.,local.x*5.3-t*.8));
        float lift=local.y-waterline;
        float band=1.-smoothstep(0.,reach,abs(lift-.3*reach));
        float foam=smoothstep(.52,.80,band*(.30+.95*churn)+.45*(lace-.5));
        // Droplets flung above the sheet, thickest at the stem.
        float droplets=smoothstep(.84,.93,noise(local*vec3(26.,34.,26.)+vec3(0.,-t*5.,t)))*
                       (1.-smoothstep(0.,.35+1.6*bowness,lift-reach*.5))*step(0.,lift)*(.25+.75*bowness);
        foam=max(foam,droplets*.8);
        L=mix(L,(skyAir*1.9+sunAir*(.2+.5*NoL))*vec3(.86,.92,.94),foam*.85);
      }
      if(eyeDepth>0.){
        // The diver's fill returns colour within reach, as on the seabed.
        float range=length(rel);
        // The lamp's light is absorbed band by band on its way out, so a
        // distant hull keeps only a dim blue-green trace of it.
        // Seabed props keep the bed's own fill so they match it exactly.
        vec3 outPath=kind>=4?vec3(1.):bandRGB(transmission(range,column.x,column.y));
        L+=smoothstep(.3,2.,eyeDepth)*(1.-smoothstep(80.,150.,below))*.62*albedo*vec3(1.,.93,.86)*outPath*
           (.30+.70*NoV)/(1.+.030*range*range);
        L+=albedo*vec3(.86,.98,1.)*workLight(rel);
        if(abyssLamp>0. && below>120.)
          L=mix(L,spotSurface(rel,n,albedo,rough,F0),abyssLamp*smoothstep(120.,150.,below));
      }
      storeMaterial(albedo,n);
      return L;
    }
    void main(){
      vec3 n=normalize(worldN),v=normalize(-rel);
      if(dot(v,n)<0.)n=-n;
      float facing=max(0.,dot(n,radial)),light=max(0.,dot(n,sun));
      vec3 c=pigment;
      float water=smoothstep(.1,1.5,eyeDepth);
      float caustic=.8+.2*cos(4.*local.z+sin(3.*local.x+clockTime)+clockTime);
      if(max(c.r,max(c.g,c.b))>1.){
        // Lamp lenses glow rather than reflect.
        storeMaterial(vec3(0),n);
        color=vec4(c*.5,1.);
        return;
      }
      if(kind==0 || kind==1 || kind==4 || kind==5){
        color=vec4(hull(n,v,c,caustic),1.);
        return;
      }
      if(kind==2) {
        float band=.5+.5*cos(local.z*52.+.6*sin(local.y*23.)+variety);
        c*=mix(vec3(.48,.66,.78),vec3(.95,.89,.62),variety);
        c*=.68+.32*smoothstep(.13,.7,band);
        c+=vec3(.07,.16,.14)*exp(-abs(local.y+.012)*76.);
      }
      if(kind==3)c*=.86+.14*smoothstep(.3,.84,sin(local.x*15.+local.z*4.)*cos(local.z*24.-local.x*3.));
      vec3 direct=mix(vec3(.98,.90,.79),vec3(.38,.72,.78)*caustic,water);
      vec3 ambient=mix(vec3(.18,.20,.23),vec3(.17,.31,.34),water);
      float spec=pow(max(0.,dot(reflect(-sun,n),v)),kind==2?28.:46.);
      vec3 L=c*(ambient*(.65+.35*facing)+direct*(.32+.81*light))+
             vec3(.75,.86,.89)*(.16*spec+.08*pow(1.-max(0.,dot(n,v)),4.));
      if(eyeDepth>0.){
        float deep=smoothstep(3.,46.,eyeDepth);
        float headlamp=1./(1.+.052*dot(rel,rel));
        L*=mix(vec3(.79,.90,.91),vec3(.14,.26,.29),deep);
        L+=c*headlamp*vec3(.72,.61,.44);
      }
      if(kind==2 && eyeDepth>6.) {
        vec3 lightW=-refract(-sun,radial,1./1.333);
        float flash=pow(max(0.,dot(reflect(-lightW,n),v)),22.);
        float flank=pow(1.-abs(dot(n,radial)),2.);
        L+=vec3(.42,.75,.73)*flank*(.05+.9*flash)*smoothstep(.0,.32,dot(sun,radial));
      }
      storeMaterial(c,n);
      color=vec4(L,1.);
    }
  )GLSL";
  Program shader{vertexSource.c_str(), fragmentSource.c_str()};
  GLuint vao = 0, buffers[2]{};
  std::array<GLint, ModelCount + 1> starts{};

public:
  MarineRenderer() {
    MarineMesh mesh;
    mesh.vessel();
    starts[1] = int(mesh.vertices.size());
    mesh.submarine();
    starts[2] = int(mesh.vertices.size());
    mesh.fish();
    starts[3] = int(mesh.vertices.size());
    mesh.ray();
    starts[4] = int(mesh.vertices.size());
    mesh.nodule();
    starts[5] = int(mesh.vertices.size());
    mesh.dredge();
    starts[6] = int(mesh.vertices.size());
    glCreateVertexArrays(1, &vao);
    glCreateBuffers(2, buffers);
    glNamedBufferStorage(buffers[0],
                         mesh.vertices.size() * sizeof(MarineVertex),
                         mesh.vertices.data(), 0);
    glVertexArrayVertexBuffer(vao, 0, buffers[0], 0, sizeof(MarineVertex));
    glVertexArrayVertexBuffer(vao, 1, buffers[1], 0, sizeof(Instance));
    for (GLuint i = 0; i < 8; i++) {
      glEnableVertexArrayAttrib(vao, i);
      glVertexArrayAttribFormat(vao, i, i == 7 ? 1 : 3, GL_FLOAT, GL_FALSE,
                                GLuint((i < 3 ? i : i - 3) * sizeof(V3)));
      glVertexArrayAttribBinding(vao, i, i < 3 ? 0 : 1);
    }
    glVertexArrayBindingDivisor(vao, 1, 1);
  }
  ~MarineRenderer() {
    glDeleteBuffers(2, buffers);
    glDeleteVertexArrays(1, &vao);
  }
  void draw(const RenderFrame &f,
            const std::array<std::vector<Instance>, ModelCount> &groups,
            double depth, double stroke, const MarineLight &light) {
    shader.use();
    light.bind(shader);
    shader.set("projection", sceneProjection(f));
    shader.set("radial", normalized(f.eyeD).render());
    shader.set("forwardDir", f.forward);
    shader.set("upDir", f.up);
    shader.set("rightDir", f.right);
    shader.set("clockTime", float(std::fmod(f.time, 1800.)));
    shader.set("sun", f.sun);
    shader.set("eyeDepth", float(depth));
    shader.set("stroke", float(stroke));
    GLboolean culling = glIsEnabled(GL_CULL_FACE);
    glDisable(GL_CULL_FACE);
    glBindVertexArray(vao);
    for (int i = 0; i < ModelCount; ++i) {
      if (groups[i].empty())
        continue;
      shader.set("model", i);
      glNamedBufferData(buffers[1], groups[i].size() * sizeof(Instance),
                        groups[i].data(), GL_STREAM_DRAW);
      glDrawArraysInstanced(GL_TRIANGLES, starts[i], starts[i + 1] - starts[i],
                            GLsizei(groups[i].size()));
    }
    glBindVertexArray(0);
    if (culling)
      glEnable(GL_CULL_FACE);
  }
};
} // namespace planet::marine
