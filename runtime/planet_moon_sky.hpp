#pragma once

namespace planet {
// Requires airCommon and the ephemeris TideBlock. Radiance is premultiplied by
// geometric coverage so even the unlit hemisphere occults background stars.
inline constexpr char moonSkyGLSL[] = R"GLSL(
uniform vec4 moonMineScar[4]; // xyz = moon-local (face, east, north), w = angular radius (rad)
uniform vec4 moonMineMeta[4]; // x = depthRatio, y = albedoDarken, z = beaconIntensity, w = benches
uniform float moonMineTime;
uint lunarHash(uint h) {
  h ^= h >> 16u; h *= 0x7feb352du;
  h ^= h >> 15u; h *= 0x846ca68bu;
  return h ^ (h >> 16u);
}
float lunarRand(uint h) { return float(lunarHash(h) >> 8u) / 16777216.; }
float lunarNoise(vec3 p, uint seed) {
  uvec3 cell = uvec3(ivec3(floor(p)));
  vec3 t = fract(p);
  t = t*t*(3.-2.*t);
  float value = 0.;
  for (uint i = 0u; i < 8u; ++i) {
    uvec3 offset = (uvec3(i) >> uvec3(0,1,2)) & 1u;
    vec3 w = mix(1.-t,t,vec3(offset));
    uvec3 key = (cell + offset) * uvec3(73856093u,19349663u,83492791u);
    value += w.x*w.y*w.z*lunarRand(seed ^ key.x ^ key.y ^ key.z);
  }
  return value;
}
// Simple-crater relief after Pike: a parabolic bowl 0.34 crater radii deep,
// a rim 0.06 radii high, and an ejecta blanket falling off as 1/d^3. Returns
// height and its radial derivative, both in units of the crater radius.
vec2 lunarProfile(float d) {
  const float rim = .06, bowl = .34;
  if (d < 1.) return vec2((rim+bowl)*d*d-bowl, 2.*(rim+bowl)*d);
  float fall = 1./(d*d*d);
  return vec2(rim*fall, -3.*rim*fall/d);
}
// Relief in units of the moon radius. The slope is the tangent-plane height
// gradient; lit is the cast-shadow visibility of the sun.
struct LunarRelief { float albedo, height, lit, rough; vec3 slope; };
// Select and subdivide one spherical icosahedron face. The jittered crater
// and its rim fit inside that triangle, so no neighbouring cells are needed.
// The slope is returned in the rotated frame of n.
float lunarOcclusion(vec3 q, float h, vec3 centre, vec3 ray, float pixels) {
  float up = dot(ray,centre);
  vec3 run = ray-centre*up;
  float runLength = length(run);
  if (runLength < 1e-4) return up > 0. ? 1. : 0.;
  vec3 toward = run/runLength;
  float block = -1e3;
  for (int i=1; i<=7; ++i) {
    float s = .32*float(i);
    block = max(block,(lunarProfile(length(q+toward*s)).x-h)/s);
  }
  float penumbra = max(.04,1./pixels);
  return 1.-smoothstep(-penumbra,penumbra,block-up/runLength);
}
void lunarCrater(vec3 n, vec3 light, vec3 view, uint seed, int divisions, float footprint,
                 float weight, inout LunarRelief relief, out vec3 slope) {
  slope = vec3(0);
  const float g = 1.618034;
  const vec3 v[12] = vec3[](vec3(-1,g,0), vec3(1,g,0), vec3(-1,-g,0), vec3(1,-g,0),
      vec3(0,-1,g), vec3(0,1,g), vec3(0,-1,-g), vec3(0,1,-g),
      vec3(g,0,-1), vec3(g,0,1), vec3(-g,0,-1), vec3(-g,0,1));
  const ivec3 faces[20] = ivec3[](
      ivec3(0,11,5),ivec3(0,5,1),ivec3(0,1,7),ivec3(0,7,10),ivec3(0,10,11),
      ivec3(1,5,9),ivec3(5,11,4),ivec3(11,10,2),ivec3(10,7,6),ivec3(7,1,8),
      ivec3(3,9,4),ivec3(3,4,2),ivec3(3,2,6),ivec3(3,6,8),ivec3(3,8,9),
      ivec3(4,9,5),ivec3(2,4,11),ivec3(6,2,10),ivec3(8,6,7),ivec3(9,8,1));
  int face = 0;
  float best = -10.;
  for (int i=0; i<20; ++i) {
    ivec3 f = faces[i];
    float projection = dot(n,v[f.x]+v[f.y]+v[f.z]);
    if (projection > best) { best = projection; face = i; }
  }
  ivec3 f = faces[face];
  vec3 a = normalize(v[f.x]), b = normalize(v[f.y]), c = normalize(v[f.z]);
  uint cell = uint(face);
  for (int level=0; level<divisions; ++level) {
    vec3 ab = normalize(a+b), bc = normalize(b+c), ca = normalize(c+a);
    cell *= 4u;
    if (dot(cross(ab,ca),n) >= 0.) { b=ab; c=ca; }
    else if (dot(cross(bc,ab),n) >= 0.) { a=ab; c=bc; cell+=1u; }
    else if (dot(cross(ca,bc),n) >= 0.) { a=ca; b=bc; cell+=2u; }
    else { a=ab; b=bc; c=ca; cell+=3u; }
  }
  uint key = lunarHash(cell ^ seed);
  vec3 centre = normalize(a*(.65+lunarRand(key)) + b*(.65+lunarRand(key+1u)) +
                          c*(.65+lunarRand(key+2u)));
  float clearance = min(dot(centre,normalize(cross(a,b))),
                    min(dot(centre,normalize(cross(b,c))),dot(centre,normalize(cross(c,a)))));
  // Inverse-CDF sample of a truncated power law. Small impacts predominate.
  float size = clearance * .76 / (1.+2.8*lunarRand(key+3u));
  float pixels = size/footprint;
  float resolved = weight*smoothstep(.65,2.5,pixels);
  if (resolved <= 0.) return;
  vec3 across = n-centre*dot(n,centre);
  float d = length(across)/max(size,1e-6);
  float aa = clamp(.5/pixels,.05,.4);
  float floorMask = 1.-smoothstep(.68-aa,.68+aa,d);
  float rim = 1.-smoothstep(.06,.12+aa,abs(d-.89));
  // Fresh ejecta is brighter than the mature floor.
  relief.albedo += resolved*(.14*rim-.06*floorMask);
  // Steep walls alias while a crater spans few pixels; its relief fades in
  // after its albedo, so shading replaces the albedo ring smoothly.
  float shaped = weight*smoothstep(1.5,5.,pixels);
  if (shaped <= 0. || d > 3.) return;
  vec2 h = lunarProfile(d);
  vec3 outward = across/max(length(across),1e-9);
  slope = shaped*h.y*outward;
  relief.height += shaped*size*h.x;
  if (d > 1.2) return;
  // Cast shadow: march sunward over the profile and compare the steepest
  // obstruction with the sun's elevation above this crater's plane. A shadow
  // only shows where the wall in front of it does not hide it from the
  // viewer, so shadows vanish toward full moon even at the limb.
  vec3 q = across/size;
  float sunlit = lunarOcclusion(q,h.x,centre,light,pixels);
  float seen = lunarOcclusion(q,h.x,centre,view,pixels);
  relief.lit *= mix(1.,1.-(1.-sunlit)*seen,shaped);
}
// Young ray craters throw bright streaks of fresh ejecta several crater
// radii across older terrain. Ray azimuths wrap on an integer spoke lattice,
// so the pattern has no seam.
float lunarRays(vec3 n, uint seed, float footprint) {
  float bright = 0.;
  for (uint k=0u; k<3u; ++k) {
    uint key = lunarHash(seed ^ (0x9e3779b9u*(k+1u)));
    vec3 centre = normalize(vec3(lunarRand(key),lunarRand(key+1u),lunarRand(key+2u))-.5);
    float c = dot(n,centre);
    if (c < .05) continue;
    float arc = acos(min(c,1.)), crater = .014+.018*lunarRand(key+3u);
    bright += .18*exp(-arc*arc/(crater*crater*5.));
    vec3 e1 = normalize(cross(centre,abs(centre.z)<.9?vec3(0,0,1):vec3(1,0,0)));
    vec3 e2 = cross(centre,e1);
    const float spokes = 23.;
    float x = (atan(dot(n,e2),dot(n,e1))/6.2831853+.5)*spokes;
    float cellArc = max(sin(arc),1e-4)*6.2831853/spokes;
    float streak = 0.;
    for (int o=-1; o<=1; ++o) {
      float id = floor(x)+float(o);
      uint ray = lunarHash(key ^ uint(mod(id,spokes))*0x2c1b3c6du);
      if (lunarRand(ray) < .45) continue;
      float offset = (x-id-.15-.7*lunarRand(ray+1u))*cellArc;
      float reach = crater*(5.+13.*lunarRand(ray+2u));
      float width = crater*(.35+.6*lunarRand(ray+3u))*(1.+arc/reach);
      // A streak narrower than a pixel keeps its integrated brightness.
      float blur = max(width,.7*footprint);
      streak += (width/blur)*exp(-offset*offset/(blur*blur))*exp(-arc/reach);
    }
    float breakup = mix(.5,smoothstep(.25,.85,lunarNoise(n*55.+float(k)*17.,seed)),
                        1.-smoothstep(.3,.8,55.*footprint));
    bright += .34*streak*breakup*smoothstep(crater,2.2*crater,arc);
  }
  return bright;
}
LunarRelief lunarTerrain(vec3 n, vec3 light, vec3 view, uint seed, float footprint) {
  const mat3 turn = mat3(.36,.48,-.8, -.8,.6,0., .48,.64,.6);
  vec3 p = turn*n*2.6;
  float maria = .5;
  float frequency = 2.6, weight = .62;
  for (int i=0; i<3; ++i) {
    maria += weight*(1.-smoothstep(.35,1.,frequency*footprint))*(lunarNoise(p,seed)-.5);
    p = turn*p*2.17 + vec3(1.3,-5.7,3.1);
    frequency *= 2.17;
    weight *= .55;
  }
  float highland = smoothstep(.28,.66,maria);
  LunarRelief relief = LunarRelief(mix(.60,1.28,highland),0.,1.,mix(.75,1.15,highland),vec3(0));
  // Maria are younger flood basalts and carry fewer, shallower craters.
  float density = mix(.55,1.,highland);
  vec3 slope;
  mat3 frame = turn;
  if (footprint < .18) {
    lunarCrater(frame*n,frame*light,frame*view,seed,1,footprint,density,relief,slope);
    relief.slope += transpose(frame)*slope;
  }
  frame = turn*frame;
  if (footprint < .052) {
    lunarCrater(frame*n,frame*light,frame*view,seed^0x517cc1b7u,3,footprint,density,relief,slope);
    relief.slope += transpose(frame)*slope;
  }
  frame = turn*frame;
  if (footprint < .014) {
    lunarCrater(frame*n,frame*light,frame*view,seed^0x2545f491u,5,footprint,density,relief,slope);
    relief.slope += transpose(frame)*slope;
  }
  relief.albedo += lunarRays(n,seed^0x68e31da4u,footprint);
  // Hummocky regolith below the crater scales, rougher on the highlands.
  // Forward differences of the same value noise give its gradient.
  float bumps = mix(.05,.15,highland);
  for (int i=0; i<2; ++i) {
    float scale = i == 0 ? 90. : 230.;
    float fade = 1.-smoothstep(.25,.7,scale*footprint);
    if (fade <= 0.) break;
    vec3 q = frame*n*scale + float(i)*vec3(11.3,-7.1,4.9);
    uint salt = seed^(0x1b873593u+uint(i));
    float centre = lunarNoise(q,salt);
    vec3 gradient = vec3(lunarNoise(q+vec3(.3,0,0),salt),lunarNoise(q+vec3(0,.3,0),salt),
                         lunarNoise(q+vec3(0,0,.3),salt))-centre;
    relief.slope += transpose(frame)*(gradient*(fade*bumps/.3));
  }
  return relief;
}
float lunarPhase(float cosine) {
  float g = acos(clamp(cosine,-1.,1.));
  return max(0.,(sin(g)+(pi-g)*cos(g))/pi);
}
// Mean radiance across the disc of the composite regolith law (Oren-Nayar
// sigma 0.5 and Lommel-Seeliger, 40:60) per unit albedo and irradiance. Its
// geometric part is fitted by 0.727 Lambert + 0.273 Lommel-Seeliger sphere;
// the opposition surge is carried exactly.
float lunarDiscRadiance(float cosine) {
  float g = min(acos(clamp(cosine,-1.,1.)),3.1), w = .5*g;
  float seeliger = g < 1e-4 ? 1. : 1.-sin(w)*tan(w)*log(1./tan(.5*w));
  float geometric = .727*lunarPhase(cosine) + .273*max(0.,seeliger);
  return (1.1818/pi)*geometric*(1.+.35*exp(-g/.05))/1.35;
}
vec3 lunarShadow(vec3 surface, vec3 light) {
  float d = -dot(surface,light);
  if (d <= 0.) return vec3(1.);
  float rho = length(surface+d*light);
  float halfWidth = max(.001,d*.00707);
  float direct = smoothstep(R-halfWidth,R+halfWidth,rho);
  return mix(.02*vec3(1.,.38,.16),vec3(1.),direct);
}
float lunarRegolith(vec3 n, vec3 view, vec3 light, float sigma) {
  float mu0 = max(0.,dot(n,light)), mu = max(0.,dot(n,view));
  float cosine = clamp(dot(view,light),-1.,1.);
  float variance = sigma*sigma;
  float a = 1.-.5*variance/(variance+.33);
  float b = .45*variance/(variance+.09);
  // cos(delta azimuth)*sin(alpha)*tan(beta) simplifies to the
  // tangent-plane dot product divided by the larger incidence cosine.
  float rough = a + b*max(0.,cosine-mu0*mu)/max(1e-5,max(mu,mu0));
  float ls = 2.*mu0/max(1e-5,mu+mu0);
  return mix(mu0*rough,ls,.6)*(1.+.35*exp(-acos(cosine)/.05))/pi;
}
// Signed area swept between an oriented pixel edge and the disc centre.
// Outside the circle use sectors; inside use the ordinary triangle area.
float lunarCross(vec2 a, vec2 b) { return a.x*b.y-a.y*b.x; }
float lunarSector(vec2 a, vec2 b, float radiusSq) {
  if (dot(a,a)*dot(b,b) < 1e-24) return 0.;
  return .5*radiusSq*atan(lunarCross(a,b),dot(a,b));
}
float lunarEdgeArea(vec2 a, vec2 b, float radiusSq) {
  vec2 e = b-a;
  float ee = dot(e,e);
  float midpoint = -dot(a,e)/ee;
  vec2 closest = a+midpoint*e;
  float halfChordSq = radiusSq-dot(closest,closest);
  if (halfChordSq <= 0.) return lunarSector(a,b,radiusSq);
  float halfChord = sqrt(halfChordSq/ee);
  vec2 p = a+e*clamp(midpoint-halfChord,0.,1.);
  vec2 q = a+e*clamp(midpoint+halfChord,0.,1.);
  return lunarSector(a,p,radiusSq)+.5*lunarCross(p,q)+lunarSector(q,b,radiusSq);
}
// Derivatives are taken before the terrain/sky branch. Their parallelogram
// accounts for the smaller, oblique pixels at the edge of a perspective view.
float lunarCoverage(vec3 offset, float alpha, vec3 dx, vec3 dy, float pixelAngle) {
  float dist = length(offset);
  if (dist+pixelAngle < alpha) return 1.;
  if (dist > alpha+pixelAngle) return 0.;
  if (alpha > 2.*pixelAngle) {
    vec3 edge = offset/max(dist,1e-10);
    float width = max(1e-9,abs(dot(edge,dx))+abs(dot(edge,dy)));
    return 1.-smoothstep(-.5,.5,(dist-alpha)/width);
  }
  // Exact circle/pixel intersection preserves the flux of a subpixel moon
  // even when its centre falls between four pixels. Work in pixel units.
  vec3 u = normalize(dx), v = normalize(dy-u*dot(dy,u));
  vec2 x = vec2(length(dx),0.)/pixelAngle;
  vec2 y = vec2(dot(dy,u),dot(dy,v))/pixelAngle;
  vec2 a = -vec2(dot(offset,u),dot(offset,v))/pixelAngle-.5*(x+y);
  float r2 = (alpha/pixelAngle)*(alpha/pixelAngle);
  float area = lunarEdgeArea(a,a+x,r2)+lunarEdgeArea(a+x,a+x+y,r2) +
               lunarEdgeArea(a+x+y,a+y,r2)+lunarEdgeArea(a+y,a,r2);
  return clamp(area/lunarCross(x,y),0.,1.);
}
vec4 moonRadiance(vec3 eye, vec3 ray, vec3 dx, vec3 dy, float pixelAngle,
                  float planetDepth, vec2 airSegment) {
  vec4 layers[4];
  float distances[4];
  int count = 0;
  for (int j=0; j<4; ++j) {
    vec4 body = moonPos[j];
    if (body.w <= 0.) continue;
    vec3 delta = body.xyz-eye;
    float along = dot(delta,ray);
    if (along <= 0.) continue;
    float distanceKm = length(delta);
    // Perpendicular impact distance avoids catastrophic cancellation at
    // opposition and for distant moons whose cosine rounds to one.
    vec3 side = cross(ray,delta);
    float impact = length(side);
    float pixelKm = distanceKm*pixelAngle;
    if (impact > body.w + pixelKm) continue;
    float alpha = asin(min(1.,body.w/distanceKm));
    float radiusPx = alpha/pixelAngle;
    vec3 offset = cross(side,ray)*(atan(impact,along)/max(impact,1e-10));
    float cover = lunarCoverage(offset,alpha,dx,dy,pixelAngle);
    if (cover <= 0.) continue;
    float depth = along-sqrt(max(0.,(body.w-impact)*(body.w+impact)));
    if (depth >= planetDepth) continue;
    vec3 view = -ray;
    float radiusFraction = min(impact/body.w,1.);
    // The fringe samples the interior of the part of the disc it covers.
    radiusFraction = min(radiusFraction, max(0.,1.-.24/max(radiusPx,.24)));
    vec3 n = cross(ray,side)*(radiusFraction/max(impact,1e-10)) +
             view*sqrt(max(0.,1.-radiusFraction*radiusFraction));
    vec3 face = -normalize(body.xyz);
    vec3 local = vec3(dot(n,face),dot(n,moonEast[j].xyz),dot(n,moonNorth[j].xyz));
    float footprint = 1./max(.01,radiusPx*max(dot(n,view),.12));
    vec4 look = moonLook[j];
    vec3 east = moonEast[j].xyz, north = moonNorth[j].xyz;
    vec3 sunLocal = vec3(dot(sun,face),dot(sun,east),dot(sun,north));
    vec3 viewLocal = vec3(dot(view,face),dot(view,east),dot(view,north));
    LunarRelief relief = lunarTerrain(local,sunLocal,viewLocal,floatBitsToUint(look.z),footprint);
    vec3 mineEmissive = vec3(0);
    if (moonMineScar[j].w > 0.) {
      vec3 sc = normalize(moonMineScar[j].xyz);
      float scarRad = moonMineScar[j].w;
      float depthRatio = moonMineMeta[j].x;
      float darken = clamp(moonMineMeta[j].y, 0., .92);
      float beacon = clamp(moonMineMeta[j].z, 0., 1.);
      float benches = max(3., moonMineMeta[j].w);
      vec3 tA = normalize(cross(sc, abs(sc.z) < .85 ? vec3(0,0,1) : vec3(0,1,0)));
      vec3 tB = cross(sc, tA);
      vec3 across = local - sc * dot(local, sc);
      float acrossLen = length(across);
      vec3 outward = across / max(acrossLen, 1e-6);
      float az = atan(dot(across, tB), dot(across, tA));
      uint mineSeed = floatBitsToUint(look.z) ^ 0x91e10da5u;
      float contour = 1. + .065 * sin(az * 6. + .5) + .035 * cos(az * 3. - 1.1)
                         + .045 * (lunarNoise(local * 18., mineSeed) - .5);
      float arc = acos(clamp(dot(local, sc), -1., 1.));
      float u = arc / max(scarRad * contour, 1e-5);
      if (u < 1.65) {
        float aa = clamp(footprint / max(scarRad, 1e-5), .004, .08);
        float tex = lunarNoise(local * 72., mineSeed ^ 0x3c6ef372u);
        float fine = lunarNoise(local * 190., mineSeed ^ 0x517cc1b7u);
        if (u < 1.05) {
          float inside = 1. - smoothstep(1. - aa, 1.02 + aa, u);
          float wallT = clamp((1. - u) / .74, 0., 1.);
          float scaled = wallT * benches;
          float idx = floor(scaled);
          float frac = fract(scaled);
          float riser = smoothstep(.04, .32, frac);
          float stepH = u < .26 ? 1. : (idx + riser) / benches;
          float riserSlope = (u >= .26 && u < .99) ? (1. - abs(frac - .18) / .18) : 0.;
          riserSlope = max(0., riserSlope);
          float slopeMag = depthRatio * (6.5 + 14. * riserSlope);
          relief.slope += outward * slopeMag * inside;
          relief.height -= depthRatio * stepH * inside;
          // Deep stepped wall shadowing from grazing solar incidence across the basin.
          float sunSide = dot(outward, sunLocal);
          float wallDepth = clamp((1. - u) * 1.4, 0., 1.);
          float pitShadow = smoothstep(-.55, .38, sunSide + .18 - .42 * wallDepth);
          relief.lit *= mix(1., mix(.24, 1., pitShadow), inside * .92);
          // Dark exposed basaltic-metallic strata & crushed regolith benches.
          float benchBand = .86 + .28 * riserSlope;
          float floorDark = mix(1., (1. - darken) * (.72 + .36 * tex) * benchBand, inside);
          relief.albedo *= floorDark;
          relief.rough = mix(relief.rough, .38 + .25 * fine, inside * .65);
          // Subtle warm industrial cutter/smelter glow specks on the active bench floor.
          float activeRing = exp(-pow((u - .46) / .14, 2.)) + .65 * exp(-pow((u - .20) / .10, 2.));
          float speck = smoothstep(.80, .96, lunarNoise(local * 165., mineSeed ^ 0x6a09e667u));
          float thermal = beacon * inside * activeRing * speck;
          mineEmissive += vec3(3.4, 1.15, .28) * thermal * .45;
        }
        // Darkened haulage/spoil dust apron surrounding the excavation rim.
        float apron = smoothstep(.92, 1.06, u) * (1. - smoothstep(1.08, 1.58, u));
        relief.albedo *= 1. - darken * .42 * apron * (.65 + .55 * tex);
        relief.slope -= outward * (depthRatio * 1.8 * apron);
      }
      // Orbital mining station & transponder beacon glint hovering above the rim.
      if (beacon > .01) {
        float discFootprint = 1. / max(.01, radiusPx);
        vec3 rigDir = normalize(sc + normalize(tA * .78 + tB * .62) * (scarRad * .84));
        float frontSide = smoothstep(.1, .5, dot(local, rigDir));
        vec3 bVec = local - rigDir;
        vec2 bPlane = vec2(dot(bVec, tA), dot(bVec, tB)) / max(discFootprint, 1e-5);
        float bPx = length(bPlane);
        float pulse = .86 + .14 * sin(moonMineTime * 3.2);
        float core = exp(-(bPx * bPx) / 4.2);
        float halo = exp(-bPx / 6.0) * .42;
        float spikeA = exp(-abs(bPlane.x) / 1.1) * exp(-abs(bPlane.y) / 15.0);
        float spikeB = exp(-abs(bPlane.y) / 1.1) * exp(-abs(bPlane.x) / 15.0);
        mineEmissive += frontSide * beacon * pulse * (vec3(3.2, 5.2, 7.0) * core +
                        vec3(.45, 1.55, 2.8) * (halo + .75 * (spikeA + spikeB)));
        // Secondary warm amber transfer-pad beacon on the opposite pit rim.
        vec3 padDir = normalize(sc - normalize(tA * .55 - tB * .83) * (scarRad * .74));
        float pFront = smoothstep(.1, .5, dot(local, padDir));
        float pPx = length(local - padDir) / max(discFootprint, 1e-5);
        float pCore = exp(-(pPx * pPx) / 2.8) + .35 * exp(-pPx / 4.0);
        mineEmissive += pFront * beacon * (.78 + .22 * sin(moonMineTime * 5.1 + 1.4)) *
                        vec3(3.4, 1.65, .42) * pCore * .90;
      }
    }
    vec3 slope = face*relief.slope.x + east*relief.slope.y + north*relief.slope.z;
    vec3 bumped = normalize(n-(slope-n*dot(slope,n)));
    float albedo = look.x*relief.albedo;
    // From the planet, the moon lies along -face. A new moon sees a full planet.
    float shine = look.w*lunarPhase(dot(-face,sun));
    // Raised rims see the sun past the smooth terminator: a point at height
    // h on the unit sphere sees sqrt(2h) below its tangent plane.
    float horizon = smoothstep(-.004,.004,dot(n,sun)+sqrt(2.*max(relief.height,0.)));
    float regolith = lunarRegolith(bumped,view,sun,look.y*relief.rough)*relief.lit*horizon;
    // A wholly unresolved disc must still show the integrated crescent with
    // the same mean radiance and phase law as the resolved disc.
    float resolved = smoothstep(.45,1.5,radiusPx);
    regolith = mix(lunarDiscRadiance(dot(-normalize(delta),sun)),regolith,resolved);
    vec3 light = regolith*lunarShadow(body.xyz+body.w*n,sun) +
                 vec3(shine*max(0.,dot(bumped,face))/pi);
    vec3 pass = vec3(1.);
    if (airSegment.y > airSegment.x && depth > airSegment.x) {
      vec3 entry = eye + airSegment.x*ray;
      pass = sunPass(length(entry),dot(normalize(entry),ray));
    }
    vec4 layer = vec4(pass*(star*albedo*light + mineEmissive)*cover,cover);
    int k = count;
    while (k > 0 && distances[k-1] < depth) {
      layers[k]=layers[k-1]; distances[k]=distances[k-1]; --k;
    }
    layers[k]=layer; distances[k]=depth; ++count;
  }
  vec4 result = vec4(0);
  for (int k=0; k<count; ++k) result = layers[k]+(1.-layers[k].a)*result;
  return result;
}
)GLSL";
} // namespace planet
