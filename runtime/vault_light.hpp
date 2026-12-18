#pragma once
#include "canopy_light.hpp"

// Single diffuse bounce from the actual vault mesh. A one-metre-scale field
// resolves rock, vegetation and gaps while shadow maps resolve direct sunlight.
namespace vault_light {
using canopy_light::index;
using canopy_light::nx;
using canopy_light::ny;
using canopy_light::nz;
using canopy_light::Volume;
constexpr V3 origin{-35, -8, -78};
constexpr float pitch = 1.25f;
inline V3 sunDirection() { return unit({.19f, .72f, .45f}); }

struct Voxel {
  V3 projected{}, color{};
  float area = 0;
};

inline V3 surfaceColor(int kind) {
  switch (kind) {
  case 30:
  case 6:
    return {.17f, .098f, .052f};
  case 31:
  case 32:
  case 7:
    return {.26f, .15f, .075f};
  case 17:
    return {.56f, .47f, .34f};
  case 19:
    return {.115f, .21f, .047f};
  case 5:
    return {.10f, .15f, .052f};
  case 55:
  case 20:
  case 21:
  case 23:
  case 8:
  case 12:
    return {.07f, .18f, .038f};
  case 22:
    return {.38f, .21f, .045f};
  default:
    return {.21f, .22f, .18f};
  }
}
inline void deposit(std::vector<Voxel> &cells, V3 a, V3 b, V3 c, V3 color,
                    float opacity) {
  if (std::max({a.x, b.x, c.x}) < 0 || std::max({a.y, b.y, c.y}) < 0 ||
      std::max({a.z, b.z, c.z}) < 0 || std::min({a.x, b.x, c.x}) >= nx ||
      std::min({a.y, b.y, c.y}) >= ny || std::min({a.z, b.z, c.z}) >= nz)
    return;
  V3 ab = b - a, bc = c - b, ca = a - c;
  float sq[] = {dot(ab, ab), dot(bc, bc), dot(ca, ca)};
  int longest = int(std::max_element(sq, sq + 3) - sq);
  if (sq[longest] > 1.65f) {
    V3 corners[] = {a, b, c};
    V3 u = corners[longest], v = corners[(longest + 1) % 3],
       w = corners[(longest + 2) % 3], m = (u + v) * .5f;
    deposit(cells, u, m, w, color, opacity);
    deposit(cells, m, v, w, color, opacity);
    return;
  }
  V3 p = (a + b + c) * (1.f / 3.f);
  int x = int(std::floor(p.x)), y = int(std::floor(p.y)),
      z = int(std::floor(p.z));
  if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz)
    return;
  V3 n = cross(ab, c - a) * (.5f * opacity);
  auto &cell = cells[index(x, y, z)];
  float area = std::sqrt(dot(n, n));
  cell.projected =
      cell.projected + V3{std::abs(n.x), std::abs(n.y), std::abs(n.z)};
  cell.color = cell.color + color * area;
  cell.area += area;
}

// Trace premultiplied diffuse radiance from the far boundary towards each
// probe. March along the dominant axis so an oblique ray advances at most
// one cell sideways per slice. Empty cells transmit radiance without loss.
inline void gatherBounce(const std::vector<V3> &area, const std::vector<V3> &emission,
                         V3 ray, std::vector<V3> &received) {
  const float dir[] = {ray.x, ray.y, ray.z};
  const int dims[] = {nx, ny, nz};
  int axis = 0;
  for (int i = 1; i < 3; ++i)
    if (std::abs(dir[i]) > std::abs(dir[axis])) axis = i;
  int a = (axis + 1) % 3, b = (axis + 2) % 3;
  float step = 1.f / std::abs(dir[axis]);
  float da = dir[a] * step, db = dir[b] * step;
  int ia = int(std::floor(da)), ib = int(std::floor(db));
  float fa = da - ia, fb = db - ib;
  V3 distance{std::abs(ray.x) * step, std::abs(ray.y) * step, std::abs(ray.z) * step};
  std::vector<V3> prev(dims[a] * dims[b]), next(prev.size());
  auto sample = [&](int j, int k) -> V3 {
    if (j < 0 || j >= dims[a] || k < 0 || k >= dims[b]) return {};
    return prev[k * dims[a] + j];
  };
  for (int n = 0; n < dims[axis]; ++n) {
    int xyz[3];
    xyz[axis] = dir[axis] > 0 ? dims[axis] - 1 - n : n;
    for (int k = 0; k < dims[b]; ++k)
      for (int j = 0; j < dims[a]; ++j) {
        xyz[a] = j;
        xyz[b] = k;
        int i = index(xyz[0], xyz[1], xyz[2]);
        int u = j + ia, v = k + ib;
        V3 front = sample(u, v) * (1.f - fa) + sample(u + 1, v) * fa;
        V3 back = sample(u, v + 1) * (1.f - fa) + sample(u + 1, v + 1) * fa;
        received[i] = front * (1.f - fb) + back * fb;
        float opacity = -std::expm1(-dot(distance, area[i]));
        next[k * dims[a] + j] = received[i] + (emission[i] - received[i]) * opacity;
      }
    prev.swap(next);
  }
}

inline Volume bake(const std::vector<Vertex> &mesh) {
  const int size = nx * ny * nz;
  std::vector<Voxel> cells(size);
  auto grid = [](V3 world) { return (world - origin) * (1.f / pitch); };
  for (size_t i = 0; i + 2 < mesh.size(); i += 3) {
    int kind = int(mesh[i].kind);
    if (kind == 9 || kind == 15)
      continue;
    bool leaf = kind == 5 || kind == 8 || kind == 12 || kind == 13 || kind == 20 ||
                kind == 22 || kind == 23 || kind == 55;
    deposit(cells, grid(mesh[i].pos), grid(mesh[i + 1].pos),
            grid(mesh[i + 2].pos), surfaceColor(kind), leaf ? .63f : 1.85f);
  }
  // Each probe carries the irradiance of six oriented diffuse receivers.
  // Ribbons of visible sky between trunks can light one side of a root while
  // its other side receives only reflected light from the mud.
  using FaceLight = std::array<float, 6>;
  std::vector<FaceLight> skylight(size);
  std::vector<V3> area(size), emission(size);
  for (int i = 0; i < size; ++i) area[i] = cells[i].projected;
  std::vector<canopy_light::Incoming> incoming(size);
  constexpr int rings = 4, azimuths = 8;
  constexpr float weight = 2.f / (rings * azimuths); // solid angle / pi
  for (int ring = 0; ring < rings; ++ring) {
    float y = (ring + .5f) / rings, h = std::sqrt(1.f - y * y);
    for (int a = 0; a < azimuths; ++a) {
      float phi = (a + .381966f * ring) * 6.2831853f / azimuths;
      V3 ray{h * std::cos(phi), y, h * std::sin(phi)};
      std::fill(incoming.begin(), incoming.end(), canopy_light::Incoming{});
      canopy_light::gatherDirection(area, incoming, ray);
      float cosine[] = {ray.x, -ray.x, ray.y, -ray.y, ray.z, -ray.z};
      for (int i = 0; i < size; ++i) {
        float visibility = incoming[i].flux * weight / y;
        for (int face = 0; face < 6; ++face)
          skylight[i][face] += visibility * std::max(0.f, cosine[face]);
      }
    }
  }
  std::fill(incoming.begin(), incoming.end(), canopy_light::Incoming{});
  V3 sun = sunDirection();
  // A humid sky spreads a fraction of the direct beam around the solar
  // disc. Integrate that wider source separately from the crisp core.
  std::vector<float> aureole(size);
  V3 side = unit(cross(sun, {0, 1, 0})), up = cross(side, sun);
  for (int j = 0; j < 8; ++j) {
    float angle = 2.39996323f * j;
    float radius = .15f * std::sqrt((j + .5f) / 8.f);
    V3 ray = unit(sun + side * (radius * std::cos(angle)) + up * (radius * std::sin(angle)));
    std::fill(incoming.begin(), incoming.end(), canopy_light::Incoming{});
    canopy_light::gatherDirection(area, incoming, ray);
    for (int i = 0; i < size; ++i) aureole[i] += incoming[i].flux / (8.f * ray.y);
  }
  std::fill(incoming.begin(), incoming.end(), canopy_light::Incoming{});
  canopy_light::gatherDirection(area, incoming, sun);
  for (int i = 0; i < size; ++i) {
    if (cells[i].area == 0) continue;
    V3 reflectance = cells[i].color * (1.f / cells[i].area);
    V3 projected = area[i] * (1.f / cells[i].area);
    float sky = .5f * (projected.x * (skylight[i][0] + skylight[i][1]) +
                       projected.z * (skylight[i][4] + skylight[i][5])) +
                projected.y * skylight[i][2];
    V3 sunAxis{std::abs(sun.x), sun.y, std::abs(sun.z)};
    float direct = (.69f * incoming[i].flux / sun.y + .31f * aureole[i]) *
                   std::min(1.f, dot(projected, sunAxis));
    emission[i] = {reflectance.x * (.90f * sky + 3.65f * direct),
                   reflectance.y * (1.10f * sky + 3.22f * direct),
                   reflectance.z * (1.34f * sky + 2.60f * direct)};
  }

  // Tile 0 holds ambient fill, 1–6 hold the oriented receivers, and 7
  // holds solar, sky and circumsolar visibility for mist and soft daylight.
  Volume volume{std::vector<uint8_t>(size_t(size) * 4 * 8)};
  auto encode = [](float value) {
    return uint8_t(std::lround(255.f * std::clamp(value, 0.f, 1.f)));
  };
  auto store = [&](int layer, int i, V3 energy, float sky) {
    int x = i % nx + (layer & 1) * nx;
    int y = (i / nx) % ny + ((layer >> 1) & 1) * ny;
    int z = i / (nx * ny) + (layer >> 2) * nz;
    auto p = volume.rgba.data() + 4 * ((z * 2 * ny + y) * 2 * nx + x);
    p[0] = encode(std::sqrt(energy.x)); p[1] = encode(std::sqrt(energy.y));
    p[2] = encode(std::sqrt(energy.z)); p[3] = encode(sky);
  };
  // Integrate one diffuse bounce over the sphere. The six cosine-weighted
  // lobes let a surface turn from cool open sky towards warm reflected bark.
  constexpr int samples = 32;
  std::vector<std::array<V3, 6>> bounce(size);
  std::vector<V3> received(size);
  for (int j = 0; j < samples; ++j) {
    float y = 1.f - 2.f * (j + .5f) / samples;
    float r = std::sqrt(1.f - y * y);
    V3 ray{r * std::cos(j * 2.39996323f), y, r * std::sin(j * 2.39996323f)};
    gatherBounce(area, emission, ray, received);
    const float direction[] = {ray.x, ray.y, ray.z};
    for (int axis = 0; axis < 3; ++axis) {
      int face = 2 * axis + (direction[axis] < 0.f);
      float weight = (4.f / samples) * std::abs(direction[axis]);
      for (int i = 0; i < size; ++i)
        bounce[i][face] = bounce[i][face] + received[i] * weight;
    }
  }
  for (int i = 0; i < size; ++i) {
    V3 average{};
    for (int face = 0; face < 6; ++face) {
      store(1 + face, i, bounce[i][face], skylight[i][face]);
      average = average + bounce[i][face] * (1.f / 6.f);
    }
    store(0, i, average, skylight[i][2]);
    store(7, i, {incoming[i].flux / sun.y, skylight[i][2], aureole[i]}, 0.f);
  }
  return volume;
}
} // namespace vault_light

inline constexpr char creekGridSampling[] = R"GLSL(
// In the vault the coast roughness slot carries a linearly sampled hydraulic
// grid. R is world elevation, GB is current in m/s, and A is foam or -1 on land.
uniform sampler2D rockRough;
uniform vec4 uCreekGrid;
vec2 creekUV(vec2 world) { return (world-uCreekGrid.xy)*uCreekGrid.zw; }
bool creekContains(vec2 uv) {
    return all(greaterThan(uCreekGrid.zw,vec2(0.))) &&
           all(greaterThanEqual(uv,vec2(0.))) && all(lessThanEqual(uv,vec2(1.)));
}
vec4 creekState(vec2 uv) { return textureLod(rockRough,uv,0.); }
)GLSL";

inline constexpr char vaultAtmosphere[] = R"GLSL(
uniform float uVault,uVaultClay,uCreekCameraStage,uTreeStudy;
uniform mat4 uLight;
vec4 vaultLobe(vec3 p,int layer) {
    vec3 dims=.5*vec3(textureSize(uCanopyLight,0));
    vec3 cell=(p-vec3(-35.,-8.,-78.))/1.25;
    if(any(lessThan(cell,vec3(0.))) || any(greaterThan(cell,dims))) {
        if(layer==7)return vec4(1.,1.,1.,0.);
        float sky=layer==0 || layer==3?1.:layer==4?0.:.5;
        return vec4(0.,0.,0.,sky);
    }
    vec3 uv=clamp(cell,vec3(.5),dims-.5)/dims;
    uv=.5*(uv+vec3(layer&1,(layer>>1)&1,layer>>2));
    vec4 light=texture(uCanopyLight,uv);
    light.rgb*=light.rgb;
    return light;
}
vec4 vaultProbe(vec3 p) { return vaultLobe(p,0); }
vec4 vaultIrradiance(vec3 p,vec3 n) {
    vec3 w=n*n;
    return w.x*vaultLobe(p,n.x>=0.?1:2)+w.y*vaultLobe(p,n.y>=0.?3:4)
          +w.z*vaultLobe(p,n.z>=0.?5:6);
}
float vaultFillShadow(vec3 p) {
    vec3 q=(uLight*vec4(p,1.)).xyz*.5+.5;
    if(any(lessThan(q,vec3(.001)))||any(greaterThan(q,vec3(.999))))return 1.;
    vec2 coord=q.xy*vec2(textureSize(shadowMap,0))-.5;
    ivec2 base=ivec2(floor(coord));vec2 f=fract(coord);
    vec4 depths=vec4(texelFetch(shadowMap,base,0).r,texelFetch(shadowMap,base+ivec2(1,0),0).r,
                     texelFetch(shadowMap,base+ivec2(0,1),0).r,texelFetch(shadowMap,base+ivec2(1,1),0).r);
    vec4 vis=step(vec4(q.z-.00040),depths);
    return mix(mix(vis.x,vis.y,f.x),mix(vis.z,vis.w,f.x),f.y);
}
float vaultAperture(vec3 p,vec3 aperture,vec2 radius,float reach) {
    float travel=dot(aperture-p,uSun);
    vec3 relative=(p+uSun*travel)-aperture;
    vec3 side=normalize(cross(uSun,vec3(0.,1.,0.)));
    vec2 offset=vec2(dot(relative,side),dot(relative,cross(side,uSun)))/radius;
    return exp(-1.8*dot(offset,offset))*smoothstep(-3.,1.4,travel)*(1.-smoothstep(reach*.7,reach,travel));
}
float vaultAirTransmission=1.;
vec3 vaultAir(vec3 target,vec3 radiance) {
    vec3 delta=target-uEye;float distance=length(delta);vec3 ray=delta/max(.001,distance);
    vec3 safeRay=mix(vec3(.00001),ray,greaterThan(abs(ray),vec3(.00001)));
    vec3 lo=(vec3(-26.,-3.,-79.)-uEye)/safeRay, hi=(vec3(28.,22.,25.)-uEye)/safeRay;
    vec3 front=min(lo,hi),back=max(lo,hi);
    float start=max(0.,max(front.x,max(front.y,front.z))),end=min(distance,min(back.x,min(back.y,back.z)));
    // Reflection/transmission auxiliaries represent the path beyond the interface.
    // Foreground air is applied once, at the camera-facing water surface.
    if(uWaterPass>.5 && uEye.y<uCreekCameraStage && ray.y>.001)start=max(start,(uCreekCameraStage-uEye.y)/ray.y);
    if(end<=start) return radiance;
    const int steps=16;float stepSize=(end-start)/float(steps);
    float T=1.;vec3 scatter=vec3(0.);
    float cosine=dot(ray,uSun);
    const float g=.56;
    float phase=(1.-g*g)/pow(1.+g*g-2.*g*cosine,1.5);
    for(int i=0;i<steps;++i) {
        vec3 p=uEye+ray*(start+(float(i)+.5)*stepSize);
        float low=exp(-.11*max(0.,p.y+1.));
        float noise=airNoise(p*vec3(.14,.21,.12)-vec3(.024,0.,.041)*uTime);
        float density=(.0017+.0040*low)*(.56+.74*noise)*mix(1.,.53,uVaultClay);
        // Moist air collects in the headwater cut. Its longer optical path
        // separates the distant trees behind the broken leader.
        vec2 valley=(p.xy-vec2(4.-.10*p.z,5.))/vec2(12.,13.);
        float upstreamMist=smoothstep(10.,42.,-p.z)*exp(-dot(valley,valley));
        density*=1.+4.0*upstreamMist;
        float slot=vaultAperture(p,vec3(10.,9.2,-48.),vec2(5.7,5.8),42.);
        // The open crown above the fallen tree admits a narrower pencil of sun.
        float gap=vaultAperture(p,vec3(4.6,15.2,-2.4),vec2(4.1,3.8),32.);
        float passage=max(slot,gap);
        // Filter solar visibility in world space. Sampling a hard shadow map at
        // sixteen isolated points painted bands across distant tree silhouettes.
        vec3 visibility=vaultLobe(p,7).rgb;
        float direct=mix(visibility.x,visibility.z,.31)*(.28+.72*passage);
        // The narrow far portal admits broad skylight even where the sun
        // misses the river. The roof and colonnade occlude this daylight.
        float inlet=smoothstep(37.,61.,-p.z)*exp(-dot((p.xy-vec2(10.,5.))/vec2(7.6,9.),(p.xy-vec2(10.,5.))/vec2(7.6,9.)));
        float skyAccess=visibility.y;
        float daylight=(inlet+.43*upstreamMist)*(.29+.71*skyAccess);
        vec3 source=vec3(.023,.032,.041)+skyAccess*vec3(.19,.27,.38)+direct*vec3(4.10,3.38,2.42)*phase+
                    daylight*vec3(.98,1.43,1.76);
        float alpha=1.-exp(-density*stepSize);
        scatter+=T*alpha*source;
        T*=1.-alpha;
    }
    vaultAirTransmission=T;
    return radiance*T+scatter;
}
vec3 vaultAirSky(vec3 ray) {
    float g=pow(max(dot(ray,uSun),0.),12.);
    vec3 sky=uHasSky>.5?pow(photoSky(ray,0.),vec3(2.2)):vec3(.48,.62,.77);
    vec3 linear=sky*2.2+vec3(.64,.51,.37)*g;
    if(ray.z<-.12 && uEye.z>-58.) {
        vec2 cut=(uEye+ray*((-58.-uEye.z)/ray.z)).xy-vec2(11.5,6.);
        float bright=exp(-dot(cut/vec2(10.,14.),cut/vec2(10.,14.)));
        linear+=vec3(1.85,2.15,2.32)*bright;
    }
    linear+=vec3(8.,6.6,4.4)*smoothstep(.9997,.99994,dot(ray,uSun));
    return vaultAir(uEye+ray*180.,linear);
}
vec3 vaultSky(vec3 ray) {
    if(uTreeStudy>.5) return vec3(.055,.067,.071);
    if(!targetContainsWater()) return vaultAirSky(ray);
    vec3 scatter=waterScatter(ray,5.);
    // A few centimetres around the crossing lie inside the near clip plane.
    float depth=max(0.,uCreekCameraStage-uEye.y);
    if(uWaterPass<.5 && depth<.15 && ray.y>.02) {
        vec3 escape=refract(ray,vec3(0.,-1.,0.),waterIndex);
        if(dot(escape,escape)>.001) {
            float f=interfaceFresnel(ray.y,waterIndex,1.);
            return mix(vaultAirSky(escape),scatter,f);
        }
    }
    return scatter;
}
)GLSL";

inline constexpr char vaultSurface[] = R"GLSL(
uniform float uCreekEscapeTan;
const vec3 creekExtinction=vec3(1.06,.96,.94);
vec3 creekTravel(vec3 light,float distance,vec3 direction,float openness) {
    vec3 transmittance=exp(-creekExtinction*max(0.,distance));
    vec3 scatter=waterScatter(direction,1.)*(.36+.64*openness);
    return light*transmittance+scatter*(1.-transmittance);
}

// A pixel near the horizon covers several crests. Average the slope over its
// projected footprint before using it to displace the reflection.
float creekCrest(float phase) {
    vec2 span=vec2(dFdx(phase),dFdy(phase));
    return cos(phase)*exp(-dot(span,span)/24.);
}
vec3 creekNormal(vec2 p) {
    float strength=clamp(uWind,0.,2.5);
    float t=uTime*sqrt(strength);
    float eddy=airNoise(vec3(p*.92+vec2(.031,-.074)*t,4.6))-.5;
    float bend=.45*sin(p.y*.37)+.25*sin(p.x*.89+p.y*.24)+.68*eddy;
    float run=p.y+.48*p.x+bend;
    float crossRun=p.y-.76*p.x+.32*sin(.67*p.x-.59*p.y);
    float roughBand=.15+.85*smoothstep(-.27,.28,eddy);
    vec2 slope=vec2(.48,1.)*.046*creekCrest(4.7*run-2.3*t)
              +vec2(-.76,1.)*.038*creekCrest(10.3*crossRun-4.1*t)
              +vec2(.17,1.)*.056*roughBand*creekCrest(27.*(p.y+.17*p.x+.2*bend)-8.5*t);
    slope*=min(strength,1.6);
    return normalize(vec3(-slope.x,1.,-slope.y));
}
vec2 creekSurfaceSlope(vec2 uv,vec4 state) {
    vec2 texel=1./vec2(textureSize(rockRough,0));
    vec2 metres=texel/uCreekGrid.zw;
    vec4 l=creekState(uv-vec2(texel.x,0.)), r=creekState(uv+vec2(texel.x,0.));
    vec4 b=creekState(uv-vec2(0.,texel.y)), f=creekState(uv+vec2(0.,texel.y));
    // One-sided slope at a wet/dry boundary. A bank's elevation is not
    // part of the adjacent water face.
    vec2 low=step(vec2(-.5),vec2(l.a,b.a)), high=step(vec2(-.5),vec2(r.a,f.a));
    return (high*(vec2(r.r,f.r)-state.r)+low*(state.r-vec2(l.r,b.r)))/
           (metres*max(vec2(1.),low+high));
}
vec2 creekRippleSlope(vec2 p) {
    float bend=.54*sin(.74*p.x+.39*p.y)+.15*sin(1.80*p.x-.82*p.y);
    return vec2(.36,1.)*.047*creekCrest(9.8*(p.y+.36*p.x+bend))
          +vec2(-.72,1.)*.025*creekCrest(19.4*(p.y-.72*p.x+.34*bend));
}
float creekFoamGrain(vec2 p,float footprint) {
    float twist=airNoise(vec3(p*1.8,7.4));
    float filaments=airNoise(vec3(12.*p.x+3.1*twist,4.1*p.y,4.6));
    float bubbles=mix(airNoise(vec3(p*34.,1.3)),.5,smoothstep(.012,.056,footprint));
    return .74*filaments+.26*bubbles;
}
// Fade distortion into the undistorted bed at the edge of the captured view.
// Clamping an off-screen ray repeats one row of gravel across the whole margin.
vec2 creekSampleUV(vec2 screen,vec2 offset) {
    vec2 room=mix(screen,1.-screen,step(vec2(0.),offset));
    return screen+offset/(1.+abs(offset)/max(.67*room,vec2(.0001)));
}
vec3 creekReflection(vec2 sampleUV,vec2 surfaceXZ,float nv) {
    // At a grazing angle one screen pixel can span several reflected tree
    // edges. Integrate that footprint in the half-resolution mirror target.
    vec2 mirrorPixel=1./vec2(textureSize(waterReflection,0));
    vec2 dx=dFdx(sampleUV), dy=dFdy(sampleUV);
    float footprint=max(length(dFdx(surfaceXZ)),length(dFdy(surfaceXZ)));
    float spread=smoothstep(.032,.34,footprint)*(1.-clamp(nv,0.,1.));
    dx=clamp(dx,vec2(-.030),vec2(.030))*.36+vec2(mirrorPixel.x,0.)*spread;
    dy=clamp(dy,vec2(-.030),vec2(.030))*.36+vec2(0.,mirrorPixel.y)*spread*1.7;
    vec3 light=.36*texture(waterReflection,sampleUV).rgb;
    light+=.16*(texture(waterReflection,sampleUV+dx+dy).rgb+
                texture(waterReflection,sampleUV-dx-dy).rgb+
                texture(waterReflection,sampleUV+dx-dy).rgb+
                texture(waterReflection,sampleUV-dx+dy).rgb);
    return light;
}
vec3 vaultCreek(vec3 p,vec3 V,vec2 slope,vec4 state,bool simulated) {
    vec3 windNormal=creekNormal(p.xz);
    float footprint=max(length(dFdx(p.xz)),length(dFdy(p.xz)));
    float foam=0.;
    if(simulated) {
        vec2 current=state.gb;
        float speed=length(current);
        // Cross-fade two short backtraces. Their resets have zero weight,
        // so shear can stretch each patch without smearing it indefinitely.
        const float period=1.65;
        float phase=fract(uTime/period+.23*sin(.51*p.x+.29*p.z));
        vec2 a=p.xz-current*((phase-.5)*period);
        vec2 b=p.xz-current*((fract(phase+.5)-.5)*period);
        float blend=abs(2.*phase-1.);
        vec2 ripple=mix(creekRippleSlope(a),creekRippleSlope(b),blend);
        slope+=ripple*smoothstep(.05,1.7,speed);
        if(state.a>0.) {
            float grain=mix(creekFoamGrain(a,footprint),creekFoamGrain(b,footprint),blend);
            float coverage=clamp(state.a,0.,1.);
            // Thin streaks at the edge of a rapid carry only a few percent
            // air coverage. They still scatter daylight against a dark pool.
            float film=smoothstep(.035,.69,.86*sqrt(coverage)+1.12*(grain-.51));
            float gaps=smoothstep(.30,.55,grain+.06*coverage);
            foam=film*(.31+.62*gaps)*smoothstep(0.,.14,coverage);
        }
    }
    vec3 n=normalize(vec3(-slope.x,1.,-slope.y)+vec3(windNormal.x,0.,windNormal.z)/windNormal.y);
    float fresnel=interfaceFresnel(dot(n,V),1.,waterIndex);
    vec2 screen=gl_FragCoord.xy/max(uViewport,vec2(1.));
    vec3 reflectionRay=reflect(-V,n);
    // Mirror view reverses world Y. Project the distorted ray into that
    // camera and keep nearby reflected occluders attached to their banks.
    vec3 mirroredRay=reflectionRay*vec3(1.,-1.,1.);
    vec2 deflection=waterProject(mirroredRay)-screen;
    if(!viewFromWater()) {
        // A low facet can aim its reflected ray back into the creek. The
        // next crest masks that direction; in the planar target it sees the
        // cleared sky beneath clipped geometry. Use the level reflection as
        // the unresolved neighbouring surface instead.
        float visibility=smoothstep(0.,max(.025,.62*V.y),reflectionRay.y);
        deflection*=visibility;
    }
    vec2 mirrorUV=creekSampleUV(screen,clamp(deflection,vec2(-.11),vec2(.11))*.61);
    vec3 reflected=creekReflection(mirrorUV,p.xz,abs(dot(n,V)));
    if(viewFromWater()) {
        // Outside the critical angle the air contributes zero radiance. The
        // reflected target there holds the real bed on this side of the pool.
        vec3 escape=refract(-V,-n,waterIndex);
        float F=interfaceFresnel(dot(-n,V),waterIndex,1.);
        vec3 radiance=reflected;
        if(dot(escape,escape)>.001) {
            vec3 right=normalize(vec3(uRight.x,0.,uRight.z));
            vec3 skyUp=cross(right,vec3(0.,1.,0.));
            vec3 offset=p-uEye+escape*24.;
            vec2 airUV=.5+.5*vec2(dot(offset,right)/uAspect,dot(offset,skyUp))/
                                   (uCreekEscapeTan*max(.002,offset.y));
            // At the horizon the escaping ray approaches the low bank. Keep
            // its bearing when sampling the last visible canopy texel.
            vec2 radial=airUV-.5;
            airUV=.5+radial/max(1.,max(abs(radial.x),abs(radial.y))/.498);
            vec3 air=texture(waterTransmission,airUV).rgb;
            radiance=mix(air,reflected,F);
        }
        vec4 probe=vaultProbe(p);
        radiance=mix(radiance,vec3(.42,.46,.43)*(.09+.91*probe.a),foam);
        return creekTravel(radiance,length(p-uEye),-V,probe.a);
    }
    vec3 refracted=refract(-V,n,1./waterIndex);
    float straight=transmissionDistance(screen)/max(.001,dot(-V,uForward));
    float firstDepth=clamp((straight-length(p-uEye))*V.y,.02,8.);
    vec2 bedRay=waterProject(p-uEye+refracted*firstDepth/max(.15,-refracted.y));
    vec2 bedUV=creekSampleUV(screen,bedRay-screen);
    vec3 bottom=texture(waterTransmission,bedUV).rgb;
    float bottomDepth=transmissionDistance(bedUV);
    vec2 ndc=bedUV*2.-1.;
    vec3 bed=uEye+bottomDepth*(uForward+uRight*(uTan*uAspect*ndc.x)+uUp*(uTan*ndc.y));
    float depth=clamp(p.y-bed.y,.02,8.);
    // Extinction acts on both legs through the water. Sky and trees reflected
    // at the surface keep their full spectrum.
    vec3 T=exp(-creekExtinction*depth/max(.21,-refracted.y));
    vec3 water=mix(vec3(.006,.012,.014)*(.35+.65*vaultProbe(p).a),bottom,T);
    float shine=pow(max(0.,dot(reflectionRay,uSun)),360.)*vaultFillShadow(p);
    vec3 radiance=mix(water,reflected,fresnel)+vec3(4.1,3.58,2.77)*shine;
    if(foam>0.) {
        vec4 light=vaultProbe(p+n*.22);
        float direct=vaultFillShadow(p)*max(0.,dot(n,uSun));
        vec3 irradiance=vec3(.028,.036,.041)+light.rgb*2.4+
                        vec3(.50,.68,.79)*light.a+vec3(2.4,2.16,1.81)*direct;
        radiance=mix(radiance,vec3(.76,.81,.79)*irradiance,foam);
    }
    return vaultAir(p,radiance);
}
float contactShare=0.;
vec3 vaultShade(vec3 p,vec3 n,vec3 v,vec3 albedo,float rough,float transmission) {
    vec4 probe=vaultProbe(p+n*.54);
    float open=probe.a;
    // The visible sky openings also form broad highlights on wet materials.
    vec3 nearOpening=vec3(7.,9.,17.)-p, farOpening=vec3(10.8,8.5,-51.)-p;
    float nearAngle=320./(320.+dot(nearOpening,nearOpening));
    float farAngle=340./(340.+dot(farOpening,farOpening));
    float wrap=pow(open,.73);
    vec4 incident=vaultIrradiance(p+n*.32,n);
    vec3 sky=vec3(.90,1.10,1.34)*incident.a;
    vec3 indirect=incident.rgb+sky+vec3(.010,.014,.018);
    if(uVaultClay>.5)indirect=mix(vec3(dot(indirect,vec3(.21,.72,.07))),indirect,.45)+.095;
    float nl=max(0.,dot(n,uSun)),nv=max(.001,dot(n,v));
    vec3 h=normalize(v+uSun);float nh=max(.0001,dot(n,h)),vh=max(.001,dot(v,h));
    float alpha=pow(clamp(rough,.06,.95),4.),k=pow(rough+1.,2.)*.125;
    float d=alpha/(3.14159*pow(nh*nh*(alpha-1.)+1.,2.));
    float geometry=.25/((nv*(1.-k)+k)*(nl*(1.-k)+k));
    float fresnel=.034+.966*pow(1.-vh,5.);
    vec3 sun=vec3(3.65,3.22,2.60);
    float aureole=vaultLobe(p+n*.23,7).b;
    float sunVisibility=mix(shadow(n),aureole,.31);
    if(kind==32 && uVaultClay<.5) indirect*=1.-.80*reliefWeight;
    vec3 lit=albedo*indirect+(albedo+min(4.,d*geometry)*fresnel)*sun*nl*sunVisibility;
    float translucent=transmission*(.33+.67*max(dot(v,-uSun),0.))*max(0.,dot(-n,uSun));
    lit+=albedo*translucent*sun*mix(.025,1.,sunVisibility);
    if(transmission>.01) {
        vec4 back=vaultIrradiance(p-n*.27,-n);
        lit+=albedo*transmission*.48*(back.rgb+vec3(.75,.92,1.10)*back.a);
    }
    if(uVaultClay<.5) {
        vec3 reflected=reflect(-v,n);
        float gloss=pow(1.-nv,5.)*.60+.026;
        // A wet stone can reflect the sky above the creek while its face
        // points into the bank. Broader lobes approach the diffuse response.
        vec4 reflectionLight=vaultIrradiance(p+n*.32,reflected);
        vec3 environment=reflectionLight.rgb+vec3(.90,1.10,1.34)*reflectionLight.a;
        lit+=gloss*(1.-rough)*(1.-rough)*mix(environment,sky+incident.rgb,rough*rough);
        bool wetBank=kind==20 || kind==23 || kind==24;
        if(wetBank || (kind>=30 && kind<=32)) {
            // Integrate the two patches of bright sky over the rough specular
            // lobe. The same openings illuminate the diffuse surface above.
            float spread=.38*rough*rough;
            float nearWidth=.14*nearAngle, farWidth=.12*farAngle;
            float nearLobe=nearWidth/(nearWidth+spread)*
                exp((dot(reflected,normalize(nearOpening))-1.)/(nearWidth+spread));
            float farLobe=farWidth/(farWidth+spread)*
                exp((dot(reflected,normalize(farOpening))-1.)/(farWidth+spread));
            float visibility=.12+.88*wrap;
            if(kind==32) visibility*=1.-.85*reliefWeight;
            if(kind==30) visibility*=reliefWeight;
            lit+=gloss*visibility*(nearLobe*vec3(2.0,2.27,2.52)+farLobe*vec3(2.5,2.81,3.10));
            if(wetBank && uHasSky>.5) {
                float upper=smoothstep(-.06,.56,reflected.y);
                vec3 overhead=pow(photoSky(reflected,2.+5.*rough),vec3(2.2));
                lit+=gloss*open*upper*overhead*(1.4-1.05*rough);
            }
        }
    }
    float localDepth=waterDepth(p);
    vec2 wetUV=creekUV(p.xz);
    if(uVaultClay<.5 && creekContains(wetUV)) {
        vec4 field=creekState(wetUV);
        localDepth=field.a<-.5?0.:max(0.,field.r-p.y);
    }
    if(localDepth>0. && uVaultClay<.5) {
        vec3 down=refract(-uSun,vec3(0.,1.,0.),1./waterIndex);
        float travel=localDepth/max(.35,-down.y);
        // Water fills the air gaps between sediment grains. With less light
        // scattered back on the first encounter, the wet bed darkens.
        lit*=.55*exp(-creekExtinction*travel);
        if(viewFromWater() && uWaterPass<1.5) {
            float metres=length(p-uEye);
            if(uWaterPass>.5) metres*=clamp(localDepth/max(.001,uEye.y-p.y),0.,1.);
            lit=creekTravel(lit,metres,-v,open);
        }
        return lit;
    }
    if(viewFromWater() && uWaterPass<.5 && uVaultClay<.5) {
        // An exposed rock face on a dry bank may be hit before the ray exits
        // the water. Its incoming light is dry, its camera path is immersed.
        float distance=length(p-uEye);
        float waterPath=clamp((uCreekCameraStage-uEye.y)/max(.001,-v.y),0.,distance);
        return creekTravel(lit,waterPath,-v,open);
    }
    if(uTreeStudy>.5) return lit;
    vec3 result=vaultAir(p,lit);
    const vec3 luma=vec3(.2126,.7152,.0722);
    // The contact pass may only remove the ambient diffuse contribution.
    contactShare=clamp(vaultAirTransmission*dot(albedo*indirect,luma)/max(.0001,dot(result,luma)),0.,1.);
    return result;
}
)GLSL";
